# Programmatic fetchers for Hipparcos IAD (van Leeuwen 2007 / 2014 Java Tool
# re-distribution) and Gaia GOST scanning-law predictions. Both ESA tools
# distribute their data without a public REST API — the IAD ships as a
# single 350 MB zip bundle, and GOST runs through a JSP form that we
# replay by hand (session GET → form POST → async result poll → CSV
# export). These fetchers wrap both and cache the results locally so
# subsequent fetches are instant.
#
# Cache layout (default `~/.nereus/`):
#   ~/.nereus/IAD/ResRec_JavaTool_2014.zip           — full 350 MB bundle
#   ~/.nereus/IAD/ResRec_JavaTool_2014/Hxxx/Hxxxyyy.d — extracted per-HIP file
#   ~/.nereus/GOST/<query-hash>.csv                   — per-query CSV
#
# The bundle fetchers download through `Downloads` (libcurl) with
# `_download_resumable` -- a `.part` file, `Range` resume where the server
# supports it, retries with backoff, and an atomic rename on completion -- and
# extract zip members in-process with the `p7zip_jll` binary that ships with
# Julia (no system `unzip`). GOST still replays its web form with system
# `curl` (session cookies).

using Downloads
using p7zip_jll
using SHA
using Dates

export fetch_hip_iad, fetch_gost, fetch_hgca


# =====================================================================
# Shared download / extraction helpers
# =====================================================================

_hdr(resp, name) = begin
    for (k, v) in resp.headers
        lowercase(k) == name && return String(v)
    end
    return nothing
end

"""Response of a `HEAD` request (optionally with a `Range`), or `nothing` on failure."""
function _head(url, headers, timeout)
    r = Downloads.request(url; method = "HEAD", headers = headers,
                          timeout = timeout, throw = false)
    return r isa Downloads.Response ? r : nothing
end

# libcurl option ids (LibCURL is not a dependency): CURLOPT_LOW_SPEED_LIMIT = 19,
# CURLOPT_LOW_SPEED_TIME = 20.
const _CURLOPT_LOW_SPEED_LIMIT = 19
const _CURLOPT_LOW_SPEED_TIME  = 20
const _STALL_MIN_RATE = 1000   # bytes/s below which a transfer counts as stalled

# One attempt: leaves whatever it received in `part` so the next attempt can
# continue from it.
function _download_attempt(url::AbstractString, part::AbstractString,
                           stall_timeout::Real, probe_timeout::Real)
    timeout = probe_timeout
    r0 = _head(url, Pair{String,String}[], timeout)
    total = nothing
    if r0 !== nothing && 200 <= r0.status < 300
        cl = _hdr(r0, "content-length")
        cl === nothing || (total = tryparse(Int, cl))
    end
    have = isfile(part) ? Int(filesize(part)) : 0
    if total !== nothing && have == total
        return nothing                       # a previous attempt got everything
    end
    resume = false
    if have > 0 && total !== nothing && have < total
        r = _head(url, ["Range" => "bytes=$have-"], timeout)
        resume = r !== nothing && r.status == 206 &&
                 (cr = _hdr(r, "content-range")) !== nothing &&
                 startswith(cr, "bytes $have-")
    end
    resume || (have = 0)                     # server cannot continue: start over
    headers = resume ? ["Range" => "bytes=$have-"] : Pair{String,String}[]
    # No cap on total time: curl aborts only when the rate stays under
    # `_STALL_MIN_RATE` bytes/s for `stall_timeout` seconds.
    dl = Downloads.Downloader()
    dl.easy_hook = (easy, info) -> begin
        Downloads.Curl.setopt(easy, _CURLOPT_LOW_SPEED_LIMIT, _STALL_MIN_RATE)
        Downloads.Curl.setopt(easy, _CURLOPT_LOW_SPEED_TIME, max(1, ceil(Int, stall_timeout)))
    end
    open(part, resume ? "a" : "w") do io
        resp = Downloads.request(url; output = io, headers = headers,
                                 downloader = dl, throw = false)
        resp isa Downloads.Response || throw(resp)
        resp.status == (resume ? 206 : 200) || error(
            "HTTP $(resp.status) from $url" * (resume ? " on a resumed request" : ""))
    end
    got = Int(filesize(part))
    if total !== nothing && got != total
        error("incomplete download of $url: $got of $total bytes")
    end
    return nothing
end

"""
    _download_resumable(url, dest; stall_timeout = 60.0, probe_timeout = 30.0,
                        attempts = 4, backoff = 2.0, verbose = false) -> dest

Download `url` to `dest` through `dest * ".part"`, renamed to `dest` only once
the size matches the server's `Content-Length`, so `dest` is never a truncated
file. An interrupted download is continued from the bytes already in the
`.part` file with a `Range: bytes=N-` request when the server answers `206`;
otherwise (or if the server reports no length) it restarts from zero. Transient
failures are retried `attempts` times with exponential `backoff` (seconds).

There is no limit on total transfer time, so a slow link still completes: an
attempt is aborted only when the transfer runs below 1 kB/s for `stall_timeout`
seconds. The `HEAD` probes use `probe_timeout`.
"""
function _download_resumable(url::AbstractString, dest::AbstractString;
                             stall_timeout::Real = 60.0, probe_timeout::Real = 30.0,
                             attempts::Integer = 4, backoff::Real = 2.0,
                             verbose::Bool = false)
    mkpath(dirname(abspath(dest)))
    part = dest * ".part"
    err = nothing
    for attempt in 1:attempts
        try
            _download_attempt(url, part, stall_timeout, probe_timeout)
            mv(part, dest; force = true)
            return dest
        catch e
            e isa InterruptException && rethrow()
            err = e
            if attempt < attempts
                delay = backoff * 2.0^(attempt - 1)
                verbose && @warn "Download of $url failed; retrying in $(delay)s" attempt exception = e
                sleep(delay)
            end
        end
    end
    throw(ErrorException("download of $url failed after $attempts attempts: " *
                         sprint(showerror, err)))
end

"""
    _download_verified(urls, dest; sha256, verbose = false, kw...) -> dest

Download `dest` from the first of `urls` that delivers a file whose SHA-256 is
`sha256` (lower-case hex), trying them in order. Each URL goes through
[`_download_resumable`](@ref) (`kw` are passed on); a failed download or a
checksum mismatch moves on to the next URL, and a mismatching file is deleted.
Throws with every URL's failure when none succeeds.
"""
function _download_verified(urls, dest::AbstractString; sha256::AbstractString,
                            verbose::Bool = false, kw...)
    errs = String[]
    for url in urls
        try
            _download_resumable(url, dest; verbose = verbose, kw...)
            got = bytes2hex(open(SHA.sha256, dest))
            got == lowercase(sha256) && return dest
            rm(dest; force = true)
            push!(errs, "$url: SHA-256 $got, expected $(lowercase(sha256))")
        catch e
            e isa InterruptException && rethrow()
            push!(errs, "$url: " * sprint(showerror, e))
        end
        verbose && @warn "Download from $url failed; trying the next source" reason = last(errs)
    end
    throw(ErrorException("could not download $(basename(dest)) from any source:\n  " *
                         join(errs, "\n  ")))
end

"""
    _unzip_member(zip_path, member, out_dir) -> Bool

Extract the single archive member `member` from `zip_path` into `out_dir`
(keeping its internal path), with the `p7zip_jll` binary bundled with Julia,
so no system `unzip` is needed. Overwrites; returns whether 7z succeeded.
"""
function _unzip_member(zip_path::AbstractString, member::AbstractString,
                       out_dir::AbstractString)
    mkpath(out_dir)
    cmd = `$(p7zip_jll.p7zip()) x -y -bso0 -bsp0 -bse0 -o$(out_dir) $zip_path $member`
    return success(cmd)
end

# ESA's own copy is the original, but its server does not honour `Range` and
# drops long transfers, so a 350 MB download can fail on every attempt. The
# same file, unmodified, is attached to a Nereus GitHub release (which serves
# ranges); it is tried first and ESA second, and either copy is accepted only
# if its SHA-256 matches.
const HIP_IAD_BUNDLE_URL_ESA =
    "https://www.cosmos.esa.int/documents/532822/6470227/ResRec_JavaTool_2014.zip/" *
    "a58ad12e-cffb-f959-0ed5-2ae26899f61a?t=1631109433177&download=true"
const HIP_IAD_BUNDLE_URL_MIRROR =
    "https://github.com/jvines/Nereus.jl/releases/download/data-hipparcos2-iad/" *
    "ResRec_JavaTool_2014.zip"
const HIP_IAD_BUNDLE_URLS = (HIP_IAD_BUNDLE_URL_MIRROR, HIP_IAD_BUNDLE_URL_ESA)
const HIP_IAD_BUNDLE_SHA256 =
    "db850403b396ebfa493a5f457530edfac2c2fab33ad2c8795eb70c0e5a828b59"

const HIP_IAD_BUNDLE_SIZE_MB = 350  # rough — for user-facing messages

# Brandt 2021 HGCA (eDR3) — the canonical Hipparcos-Gaia 3-PM catalog that
# orvara / orbitize! / Octofitter all consume. A single ~20 MB FITS table.
const HGCA_EDR3_URL      = "https://physics.ucsb.edu/~tbrandt/HGCA_vEDR3.fits"
const HGCA_EDR3_SIZE_MB  = 20

const GOST_BASE_URL = "https://gaia.esac.esa.int/gost"

# Current GOST queryable interval (UTC ISO, TCB scale). This range
# advances with each Gaia data release; the fetcher detects out-of-range
# errors at POST time and reports the server's authoritative bounds.
const GOST_DEFAULT_FROM = "2014-07-26T00:00:00"
const GOST_DEFAULT_TO   = "2025-01-15T00:00:00"


"""
    nereus_cache_dir(subdir::AbstractString = "") -> String

Resolve the Nereus local cache directory. Falls back to
`~/.nereus` when `\$NEREUS_DATA_CACHE` is unset. Creates the
directory if it doesn't exist.
"""
function nereus_cache_dir(subdir::AbstractString = "")
    base = get(ENV, "NEREUS_DATA_CACHE",
                joinpath(homedir(), ".nereus"))
    dir = isempty(subdir) ? base : joinpath(base, subdir)
    mkpath(dir)
    return dir
end


# =====================================================================
# Hipparcos IAD bundle fetcher
# =====================================================================

"""
    fetch_hip_iad(hip_id::Integer;
                   reduction = "2007",
                   iad_1997_path = nothing,
                   cache_dir = nereus_cache_dir("IAD"),
                   force_redownload = false,
                   verbose = true) -> IADData

Fetch Hipparcos IAD for a specific HIP source (`reduction="2007"`,
`"1997"` or `"composite"`) and
return the parsed `IADData` ready to drop into
`Data(; iad = ...)`.

The 1997 option fetches ESA's per-star HTML record and caches it under
`ESA1997/H<hip>.html`; correlated FAST/NDAC pairs are merged. Only 5/X
solutions are supported. `iad_1997_path` reads a local ESA record instead.
The service omits the DMSA terms needed to
restore other solution types. Composite uses `L_1997^0.6 L_2007^0.4` with
shared proper motion and separate position origins. This fractional
likelihood approximates HGCA's catalogue average; it does not implement
HGCA's arithmetic parameter/covariance mixture (Brandt 2021 §IV.3, §V).

The first call downloads the full 350 MB ResRec_JavaTool_2014 bundle
(a GitHub copy of ESA's file first, ESA second, SHA-256 checked) to
`cache_dir/ResRec_JavaTool_2014.zip` and extracts
the requested HIP file. Subsequent calls hit the local cache (instant).
The bundle is frozen 2014 vintage of the 2007 reduction — no need to
refresh; the cached version is permanent.

# Arguments
- `hip_id` — Hipparcos source ID (1..120 416).
- `cache_dir` — where to land the bundle. Defaults to
  `\$NEREUS_DATA_CACHE/IAD` or `~/.nereus/IAD`.
- `force_redownload` — re-fetch the bundle even if cached.

# Disk cost
- 350 MB for the full bundle (one-time)
- ~5 KB per extracted source

The catalogue reference solution (position, parallax, proper motion and
solution type) is read from the file's own header — see
`_parse_van_leeuwen_iad`. It used to be a caller's responsibility, which
is why this docstring once advertised `catalogue_pos` / `catalogue_pm` /
`parallax_mas` keywords that the method never accepted.

To free disk space after extracting only a handful of sources, you
can safely `rm -rf cache_dir/ResRec_JavaTool_2014/` and re-fetch on
demand.
"""
function fetch_hip_iad(hip_id::Integer;
                       reduction = "2007",
                       iad_1997_path::Union{Nothing,AbstractString} = nothing,
                       cache_dir::AbstractString = nereus_cache_dir("IAD"),
                       force_redownload::Bool = false,
                       verbose::Bool = true)
    hip_id_int = Int(hip_id)
    1 <= hip_id_int <= 120_416 || throw(ArgumentError(
        "hip_id out of valid Hipparcos range [1, 120_416]: $hip_id_int"))
    reduction = String(reduction)
    reduction in ("2007", "1997", "composite") || throw(ArgumentError(
        "hip_reduction must be 2007, 1997 or composite"))
    if reduction == "1997"
        iad_1997_path === nothing || return _parse_esa1997_iad(iad_1997_path; hip_id=hip_id_int)
        path = joinpath(cache_dir, "ESA1997", "H$(hip_id_int).html")
        if !isfile(path) || force_redownload
            mkpath(dirname(path))
            url = "https://hipparcos-tools.cosmos.esa.int/cgi-bin/HIPcatalogueSearch.pl?hipiId=$hip_id_int"
            # Validate before committing the cache: an HTML service error is
            # not a successful IAD download.
            tmp = path * ".part"
            try
                _download_resumable(url, tmp; verbose)
                _parse_esa1997_iad(tmp; hip_id=hip_id_int)
                mv(tmp, path; force=true)
            finally
                isfile(tmp) && rm(tmp)
            end
        end
        return _parse_esa1997_iad(path; hip_id=hip_id_int)
    elseif reduction == "composite"
        d2 = fetch_hip_iad(hip_id; reduction="2007", cache_dir, force_redownload, verbose)
        d1 = fetch_hip_iad(hip_id; reduction="1997", iad_1997_path, cache_dir, force_redownload, verbose)
        # Requested IAD approximation: 60% original / 40% re-reduction.
        # Whole conditional likelihood powers precede shared marginalization.
        return merge_iad(_with_fields(d2, :likelihood_weight => [0.4]),
                         _with_fields(d1, :likelihood_weight => [0.6]))
    end

    # File path inside the extracted bundle: HXXX/HXXXYYY.d where
    # XXX = first three digits of the zero-padded 6-digit HIP ID.
    hipstr  = lpad(hip_id_int, 6, '0')
    subdir  = "H" * hipstr[1:3]
    fname   = "H" * hipstr * ".d"
    extract_root = joinpath(cache_dir, "ResRec_JavaTool_2014")
    target_path  = joinpath(extract_root, subdir, fname)

    if !isfile(target_path) || force_redownload
        zip_path = joinpath(cache_dir, "ResRec_JavaTool_2014.zip")
        if !isfile(zip_path) || force_redownload
            verbose && @info "Downloading the Hipparcos IAD bundle (~$(HIP_IAD_BUNDLE_SIZE_MB) MB, " *
                              "once) to $zip_path"
            _download_verified(HIP_IAD_BUNDLE_URLS, zip_path;
                               sha256 = HIP_IAD_BUNDLE_SHA256, verbose = verbose)
        end
        member_path = "ResRec_JavaTool_2014/$subdir/$fname"
        verbose && @info "Extracting $member_path from local bundle"
        ok = _unzip_member(zip_path, member_path, cache_dir)
        ok && isfile(target_path) || throw(ErrorException(
            "Failed to extract $member_path from $zip_path; " *
            "check that hip_id=$hip_id_int is in the catalogue."))
    end

    return _with_fields(_parse_van_leeuwen_iad(target_path),
                        :hip_id => [hip_id_int], :hip_reduction => [:vanleeuwen2007])
end


"""
    _parse_van_leeuwen_iad(path) -> IADData

Parse the ESA Hipparcos van Leeuwen 2007 IAD ASCII format directly.
This is the format ESA distributes via the ResRec_JavaTool zip; it
differs from `load_hip_iad`'s default 6-column synthetic format and
needs its own parser.

Column layout (whitespace-separated, lines starting with `#` are
header / comments):
    IORB  EPOCH  PARF  CPSI  SPSI  RES  SRES

- `IORB`  : satellite orbit number (informational, not used).
- `EPOCH` : time relative to 1991.25 in Julian years.
- `PARF`  : along-scan parallax factor.
- `CPSI`, `SPSI` : cos / sin of the along-scan position angle.
- `RES`   : along-scan abscissa residual (mas).
- `SRES`  : 1-sigma uncertainty on the residual (mas).

The returned `IADData` carries `psi = atan2(CPSI, SPSI)` (= htof's
scan angle θ, so the along-scan unit vector is (sin ψ, cos ψ) =
(CPSI, SPSI)) derived on-the-fly, `pm_factor = EPOCH` (Nereus
convention: time baseline
in years from epoch_ref), and time converted from years-since-1991.25
to MJD via `jyear_to_mjd(1991.25 + EPOCH)`.

# The catalogue reference solution (header line 11)

`RES` is O−C **against the catalogue solution tabulated in the file's
third header line**, not a full abscissa. The likelihood samples the
parallax and marginalises only the zero point and proper motion, so it
must know that solution: the model's parallax term is `ϖ − Plx`, and a
combined fit puts these abscissae on the same footing as a mission whose
abscissae ARE full (Gaia `centroid_pos_al`). So the parser reads that line
and stores `ref_params = [(0.0, 0.0, Plx, pm_RA, pm_DE)]` with
`abscissa_kind = [:residual]`. The position is `(0, 0)` by construction:
the residuals are measured from `(RAdeg, DEdeg)`, so that IS this
instrument's frame origin, and how far it sits from another mission's is
exactly what the per-instrument zero point absorbs.

**Solution types** (`isol_n mod 10`, README "Line 11"):

- **5** and **1** (stochastic): `RES` is against the five-parameter sky
  path. A stochastic solution's cosmic dispersion `var` is not read: across
  the bundle it is 0.18 mas at the median (1.09 at most) against a median
  `SRES` of 4.3 mas, and the IAD jitter, on by default, fits any excess.
- **7** and **9**: `RES` is against the full solution, whose higher-order
  terms are on line 11 — `dpmRA`, `dpmDE` (mas/yr²) and, for 9, `ddpmRA`,
  `ddpmDE` (mas/yr³). In the Taylor convention of the catalogue (and of
  htof and [`astrom_design`](@ref)), the sky path is
  `α* + μα*·t + gα*·t²/2 + ġα*·t³/6` with `t = EPOCH`. The parser adds
  those terms back along scan,

      RES + (gα*·t²/2 + ġα*·t³/6)·sin ψ + (gδ·t²/2 + ġδ·t³/6)·cos ψ,

  so every source's abscissae are O−C against its five-parameter sky path.
  For a 7p or 9p source that curvature is the companion's reflex. Left
  subtracted, an orbit fit would see data with it removed, and the
  likelihood marginalises no acceleration to take it back out.
- **3** (VIM): `RES` is against the five-parameter path plus the
  variability-induced photocentre motion (`upsRA`, `upsDE`). That term
  scales with each transit's brightness, which the record does not carry,
  so it stays removed. It is photometric, not orbital, and no Nereus
  model includes it.

A record without line 11 cannot be read at all: its residuals would be
taken against a zero solution, and the catalogue parallax, already
subtracted from `RES`, would be subtracted again by the model.
"""
function _parse_van_leeuwen_iad(path::AbstractString)
    isfile(path) || throw(ArgumentError("IAD file not found: $path"))

    t        = Float64[]
    pxf      = Float64[]
    pmf      = Float64[]
    abscissa = Float64[]
    abs_err  = Float64[]
    psi_vec  = Float64[]

    # Header state. The reference solution and the solution type both live
    # on comment lines, each one row below its own label row, so match on
    # the label and take the next comment line. Values are LEFT-justified
    # inside their declared fields in the real files (Plx `35.25` sits at
    # columns 29-33 of a declared 29-36 field), so split on whitespace
    # rather than slicing bytes. Unused fields are the literal `---`, never
    # blank, so the token count is stable (23 on every record of the
    # bundle).
    ref_toks  = nothing
    isol_n    = nothing
    want_ref  = false
    want_isol = false

    for line in eachline(path)
        s = strip(line)
        isempty(s) && continue
        if startswith(s, "#")
            toks = split(strip(lstrip(s, '#')))
            if want_ref
                want_ref = false
                ref_toks = toks
            elseif want_isol
                want_isol = false
                length(toks) >= 5 && (isol_n = tryparse(Int, toks[5]))
            end
            !isempty(toks) && toks[1] == "RAdeg" && (want_ref = true)
            length(toks) >= 5 && toks[1] == "HIP" && toks[5] == "isol_n" && (want_isol = true)
            continue
        end
        toks = split(s)
        # Need exactly 7 columns per the van Leeuwen 2007 format
        length(toks) >= 7 || continue
        try
            epoch  = parse(Float64, toks[2])
            parf   = parse(Float64, toks[3])
            cpsi   = parse(Float64, toks[4])
            spsi   = parse(Float64, toks[5])
            res    = parse(Float64, toks[6])
            sres   = parse(Float64, toks[7])
            # van Leeuwen 2007 convention: SRES < 0 marks scans that
            # were rejected during the catalogue reduction. Skip them.
            sres > 0 || continue
            push!(t,        jyear_to_mjd(1991.25 + epoch))
            push!(pxf,      parf)
            push!(pmf,      epoch)             # time baseline in years
            push!(abscissa, res)
            push!(abs_err,  sres)
            # Scan angle θ such that the along-scan unit vector in
            # (RA*, Dec) is (sin θ, cos θ) = (CPSI, SPSI). Verified against
            # htof (special_parse.to_along_scan_basis + the parser comment
            # `CPSI = sin θ`, `SPSI = cos θ`): θ = atan2(CPSI, SPSI). The
            # along-scan projection Δη = Δra·sin θ + Δdec·cos θ then maps
            # RA→CPSI, Dec→SPSI. Using atan2(SPSI, CPSI) here (= π/2 − θ)
            # silently swaps RA↔Dec in the reflex projection — invisible to
            # self-consistent forward-model tests but biases IAD masses low.
            push!(psi_vec,  atan(cpsi, spsi))
        catch
            continue   # skip malformed lines silently
        end
    end
    isempty(t) && throw(ArgumentError(
        "No IAD records parsed from $path — file format may not be " *
        "van Leeuwen 2007 (expected 7 whitespace columns: IORB EPOCH " *
        "PARF CPSI SPSI RES SRES)."))

    name = basename(path)
    isol_n === nothing && throw(ArgumentError(
        "$name: no solution type (header line 7, `isol_n`). These are " *
        "Hipparcos-2 residual records as the 2014 Java tool exports them, " *
        "which is what `fetch_hip_iad` reads."))
    # Line 11, by position: RAdeg DEdeg Plx pmRA pmDE, five errors, then
    # dpmRA dpmDE (11, 12) and ddpmRA ddpmDE (15, 16). `---` marks a field
    # this solution type does not have.
    field(i) = ref_toks !== nothing && i <= length(ref_toks) ?
               tryparse(Float64, ref_toks[i]) : nothing
    plx, pmra, pmdec = field(3), field(4), field(5)
    (plx === nothing || pmra === nothing || pmdec === nothing) && throw(ArgumentError(
        "$name: no catalogue reference solution (header line 11: Plx, " *
        "pmRA, pmDE). RES is O−C against that solution, and without it the " *
        "catalogue parallax would be subtracted twice. These are Hipparcos-2 " *
        "residual records as the 2014 Java tool exports them, which is what " *
        "`fetch_hip_iad` reads."))

    sol_kind = isol_n % 10
    sol_kind in (1, 3, 5, 7, 9) || throw(ArgumentError(
        "$name: isol_n = $isol_n is not a Hipparcos-2 solution type (its " *
        "last digit is 5, 7, 9, 3 for VIM or 1 for stochastic)."))

    # 7p and 9p: RES is against the full solution. Add its higher-order terms
    # back along scan so the abscissae are O−C against the five-parameter sky
    # path, the reference stored below. Projected with sincos(ψ), as the
    # likelihood and `astrom_design` project: CPSI and SPSI are printed to
    # four decimals and are not exactly a unit vector.
    if sol_kind in (7, 9)
        gα, gδ = field(11), field(12)
        jα, jδ = sol_kind == 9 ? (field(15), field(16)) : (0.0, 0.0)
        any(isnothing, (gα, gδ, jα, jδ)) && throw(ArgumentError(
            "$name: isol_n = $isol_n is a $(sol_kind)-parameter solution, but " *
            "header line 11 does not give its " *
            (sol_kind == 9 ? "dpmRA, dpmDE, ddpmRA and ddpmDE" : "dpmRA and dpmDE") *
            ", which RES is measured against."))
        @inbounds for j in eachindex(abscissa)
            τ = pmf[j]
            h2, h3 = τ^2 / 2, τ^3 / 6
            s, c = sincos(psi_vec[j])
            abscissa[j] += (gα * h2 + jα * h3) * s + (gδ * h2 + jδ * h3) * c
        end
    end

    return IADData(;
        t              = t,
        abscissa       = abscissa,
        abscissa_err   = abs_err,
        psi            = psi_vec,
        parallax_factor = pxf,
        pm_factor      = pmf,
        ref_params     = [(0.0, 0.0, plx, pmra, pmdec)],
        abscissa_kind  = :residual,
    )
end

# ---------------------------------------------------------------------
# HGCA (Brandt 2021 eDR3) — Hipparcos-Gaia 3-PM catalog fetcher
# ---------------------------------------------------------------------

"""
    fetch_hgca(hip_id; cache_dir = nereus_cache_dir("HGCA"),
               force_redownload = false, verbose = true) -> HGCAData

Fetch the Brandt 2021 HGCA (eDR3) three-epoch proper-motion row for a
Hipparcos source and return an `HGCAData` ready to drop into
`Data(; hgca = ...)`. This is the VALIDATED Hipparcos–Gaia astrometry
path (`hgca_log_likelihood`); pair it with `fetch_gost` to upgrade the
Gaia epoch to the GOST-window-averaged Mode B (Brandt 2018 §4), which
matters when the orbital period is comparable to Gaia's ~3-yr window.

Downloads and caches the full `HGCA_vEDR3.fits` (~$(HGCA_EDR3_SIZE_MB) MB —
the same file orvara / orbitize! / Octofitter consume) on first call;
subsequent fetches read the row straight from the cached table.

# Cache
    \$NEREUS_DATA_CACHE/HGCA/HGCA_vEDR3.fits   (or ~/.nereus/HGCA/…)

# Example
```julia
hgca = fetch_hgca(85653)                       # HD 159062 (HIP 85653)
gost = fetch_gost(263.0908, 8.9083)            # Mode-B Gaia epoch
data = Data(; t_rv=…, rv=…, rv_err=…, hgca=hgca, gost=gost)
```
"""
function fetch_hgca(hip_id::Integer;
                    cache_dir::AbstractString = nereus_cache_dir("HGCA"),
                    force_redownload::Bool = false,
                    verbose::Bool = true)
    hip_id_int = Int(hip_id)
    1 <= hip_id_int <= 120_416 || throw(ArgumentError(
        "hip_id out of valid Hipparcos range [1, 120_416]: $hip_id_int"))

    mkpath(cache_dir)
    fits_path = joinpath(cache_dir, "HGCA_vEDR3.fits")
    if !isfile(fits_path) || force_redownload
        verbose && @info "Downloading HGCA eDR3 catalog (~$(HGCA_EDR3_SIZE_MB) MB) " *
                          "from $HGCA_EDR3_URL to $fits_path"
        _download_resumable(HGCA_EDR3_URL, fits_path; verbose = verbose)
    end
    return load_hgca_row(fits_path, hip_id_int)
end


# =====================================================================
# Gaia GOST fetcher
# =====================================================================

"""
    fetch_gost(name_or_ra::Union{AbstractString, Real},
               dec::Union{Real, Nothing} = nothing;
               from = "$GOST_DEFAULT_FROM",
               to   = "$GOST_DEFAULT_TO",
               epoch_ref = 2016.0,
               cache_dir = nereus_cache_dir("GOST"),
               force_refetch = false,
               verbose = true) -> GOSTData

Fetch Gaia Observation Forecast Tool (GOST) per-scan predictions for a
target and return the parsed `GOSTData` ready to drop into
`Data(; gost = ...)`.

There are two query modes:
1. **By name** (Simbad-resolved): `fetch_gost("eps Eri")` — pass a
   single string argument; the name is sent to GOST's Simbad resolver.
2. **By coordinates** (decimal degrees): `fetch_gost(53.232665, -9.458250)`
   — pass two `Real` arguments.

# Arguments
- `name_or_ra`, `dec` — target identifier or RA/Dec (deg, ICRS).
- `from`, `to` — UTC ISO strings bounding the prediction range. Must
  fall within GOST's queryable window (currently
  `[2014-07-25T10:31:26, 2025-01-15T06:16:32]` — bounds advance each
  data release). On out-of-range request, GOST returns an error that
  this fetcher surfaces.
- `epoch_ref` — reference epoch for the constructed `GOSTData` (default
  J2016.0, the Gaia DR3 reference epoch).
- `cache_dir` — per-query CSVs are stored here keyed by SHA1 of the
  query parameters.
- `force_refetch` — re-fetch even if cached.

# Cost
- One HTTP session per query (~5-15 seconds wall): GET index, POST
  form, poll async job, download CSV.
- Cached CSV: ~30 KB per target × decade.

# Implementation note
This is **not** a stable API — GOST is a JSP form, not a REST
service. If ESA changes the form fields or async job protocol, this
fetcher will need updating. The fall-back path is the interactive web
tool at https://gaia.esac.esa.int/gost/.
"""
function fetch_gost(name_or_ra::Union{AbstractString, Real},
                    dec::Union{Real, Nothing} = nothing;
                    from::AbstractString = GOST_DEFAULT_FROM,
                    to::AbstractString = GOST_DEFAULT_TO,
                    cache_dir::AbstractString = nereus_cache_dir("GOST"),
                    force_refetch::Bool = false,
                    verbose::Bool = true)
    # Build a stable cache key
    if dec === nothing
        # Name mode — name_or_ra must be string
        name_or_ra isa AbstractString || throw(ArgumentError(
            "Single-argument fetch_gost requires a name string; pass " *
            "(ra, dec) as two Reals for coordinate mode."))
        key_input = "name=$(String(name_or_ra))|from=$from|to=$to"
        target_label = String(name_or_ra)
    else
        ra_deg = Float64(name_or_ra)
        dec_deg = Float64(dec)
        key_input = "ra=$ra_deg|dec=$dec_deg|from=$from|to=$to"
        target_label = "coords_$(ra_deg)_$(dec_deg)"
    end
    key = bytes2hex(sha1(key_input))[1:16]
    csv_path = joinpath(cache_dir, "gost_$(key).csv")

    if isfile(csv_path) && !force_refetch
        verbose && @info "GOST cache hit: $csv_path"
        return load_gost(csv_path)
    end

    # JSP form replay: session GET → POST → poll → CSV export.
    cookie_path = tempname() * ".cookies"
    index_path  = tempname() * ".html"
    submit_path = tempname() * ".html"
    result_path = tempname() * ".html"

    try
        # 1. Session GET
        verbose && @info "GOST: querying for $target_label"
        run(pipeline(`curl -sS -c $cookie_path -o $index_path
                      $GOST_BASE_URL/index.jsp`,
                      stderr = devnull))

        # 2. Form POST
        post_args = String[
            "-sS", "-b", cookie_path, "-c", cookie_path, "-X", "POST",
            "-o", submit_path,
            "-F", "csvfilename=",
            "-F", "serviceCode=1",
            "-F", "from=$from",
            "-F", "to=$to",
        ]
        if dec === nothing
            push!(post_args, "-F", "inputmode=resolver")
            push!(post_args, "-F", "srcname=$(target_label)")
        else
            push!(post_args, "-F", "inputmode=single")
            push!(post_args, "-F", "srcname=")
            push!(post_args, "-F", "srcra=$(Float64(name_or_ra))")
            push!(post_args, "-F", "srcdec=$(Float64(dec))")
        end
        push!(post_args, "$GOST_BASE_URL/GostServlet")
        run(pipeline(`curl $post_args`, stderr = devnull))

        submit_text = read(submit_path, String)
        # Server-side error?
        if occursin("error occured", lowercase(submit_text)) ||
           occursin("error occurred", lowercase(submit_text))
            throw(ErrorException(
                "GOST returned an error on submit:\n$(strip(submit_text))"))
        end
        m = match(r"Submitted with id (\d+)", submit_text)
        m === nothing && throw(ErrorException(
            "Could not extract job ID from GOST submit response:\n" *
            "$(strip(submit_text))"))
        job_id = m.captures[1]

        # 3. Poll result.jsp for the export link
        max_polls = 30
        result_ready = false
        for poll in 1:max_polls
            sleep(poll == 1 ? 4 : 2)
            run(pipeline(`curl -sS -b $cookie_path -c $cookie_path
                          -o $result_path $GOST_BASE_URL/result.jsp`,
                          stderr = devnull))
            txt = read(result_path, String)
            if occursin("export.jsp?id=", txt) &&
               occursin("&format=csv", txt)
                result_ready = true
                break
            end
        end
        result_ready || throw(ErrorException(
            "GOST job $job_id did not complete within " *
            "$(max_polls * 2 + 2) s; try the web tool at $GOST_BASE_URL"))

        # 4. Extract the session ID from cookie file (lazy parse; JSESSIONID line)
        sid_line = ""
        for ln in eachline(cookie_path)
            if occursin("JSESSIONID", ln)
                sid_line = ln; break
            end
        end
        # Netscape cookie format: cols are domain, flag, path, secure, expires, name, value
        sid = split(strip(sid_line), '\t')[end]

        # 5. Download CSV
        export_url = "$GOST_BASE_URL/export.jsp?id=$(sid)/$(job_id)&format=csv"
        run(pipeline(`curl -sS -b $cookie_path -o $csv_path $export_url`,
                      stderr = devnull))
        isfile(csv_path) && filesize(csv_path) > 200 || throw(ErrorException(
            "GOST CSV download produced empty/missing file at $csv_path"))
        verbose && @info "GOST: wrote $(filesize(csv_path)) bytes to $csv_path"
    finally
        for p in (cookie_path, index_path, submit_path, result_path)
            isfile(p) && rm(p; force = true)
        end
    end

    return load_gost(csv_path)
end
