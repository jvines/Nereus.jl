# Loaders for external observational data — TESS / Kepler photometry,
# Vizier-published RV time series.
#
# These keep the Julia side thin: the Python sidecar
# (`scripts/fetch_tess_lcs.py`) downloads the .fits files and writes
# normalized CSVs alongside; Nereus just ingests the CSVs. Per spec
# decision D5, the package never touches MAST / lightkurve / astroquery
# directly.

using DelimitedFiles
using Printf
using Statistics: median
using FITSIO
# Narrow import: a bare `using NCDatasets` also pulls in its `bounds`, which
# collides with the `bounds` accessor/kwarg used elsewhere in Nereus. `import`
# keeps the module binding available for qualified `NCDatasets.Dataset(...)`
# calls; the `using` line brings in only the helpers used unqualified.
import NCDatasets
using NCDatasets: defDim, defVar, dimnames

export fetch_2mass_photometry

"""
    fetch_2mass_photometry(; gaia_id, name, hip_id, ra_deg, dec_deg,
                            offline=false, force_refetch=false, cache_dir, http_get)

Fetch the target's measured 2MASS J and Ks magnitudes through Gaia DR3's
published best-neighbour crossmatch. Identity precedence is Gaia DR3 ID,
name, HIP, then a unique Gaia source within 1 arcsec of ICRS J2016 coordinates.
Reuses the Gaia TAP transport, Simbad name resolver and JSON cache. Missing
bands and upper limits return `nothing`; ambiguous matches throw. `offline`
uses cached resolutions and photometry only. The science-output layer catches
lookup errors, warns once and preserves user-supplied magnitudes.
"""
function fetch_2mass_photometry(; gaia_id=nothing, name=nothing, hip_id=nothing,
                                ra_deg=nothing, dec_deg=nothing,
                                offline::Bool=_gaia_offline_default(), force_refetch::Bool=false,
                                cache_dir::AbstractString=nereus_cache_dir("gaia"),
                                http_get=nothing)
    mkpath(cache_dir)
    # Optional post-processing must not inherit the parallax prior's long
    # retry policy. Bound all name-resolution and catalogue requests together.
    started = time()
    get_http = function (url, query)
        offline && error("2MASS cache miss in offline mode")
        http_get !== nothing && return http_get(url, query)
        remaining = 120.0 - (time() - started)
        remaining > 0 || error("2MASS lookup timed out")
        return _tap_get(url, query; timeout=min(60.0, remaining), retries=1)
    end
    sid = if gaia_id !== nothing
        _parse_gaia_id(gaia_id)
    elseif name !== nothing || hip_id !== nothing
        nm = name === nothing ? "HIP $(Int(hip_id))" : String(name)
        if occursin(r"^\s*(?:Gaia\s+DR3\s+)?\d+\s*$"i, nm)
            _parse_gaia_id(nm)
        else
            _gaia_name_to_id(nm, cache_dir, force_refetch, get_http, false)
        end
    elseif ra_deg !== nothing && dec_deg !== nothing
        ra, dec = Float64(ra_deg), Float64(dec_deg)
        (isfinite(ra) && isfinite(dec) && 0 <= ra < 360 && -90 <= dec <= 90) ||
            error("2MASS coordinates require 0 <= ra_deg < 360 and -90 <= dec_deg <= 90")
        key = bytes2hex(sha1("icrs2016=$ra,$dec"))[1:16]
        path = joinpath(cache_dir, "coords_$(key).json")
        if isfile(path) && !force_refetch
            Int(JSON3.read(read(path, String))[:source_id])
        else
            q = "SELECT TOP 2 source_id FROM gaiadr3.gaia_source WHERE " *
                "1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', $ra, $dec, $(1/3600)))"
            rows = _tap_rows(get_http(GAIA_TAP_URL, q))
            length(rows) == 1 || error("coordinates have no unique Gaia DR3 match within 1 arcsec")
            id = _parse_gaia_id(only(rows)[1])
            write(path, JSON3.write((; source_id=id, ra_deg=ra, dec_deg=dec)))
            id
        end
    else
        error("target identity missing; supply gaia_id, name, hip_id or ra_deg/dec_deg")
    end
    path = joinpath(cache_dir, "tmass_dr3_$(sid).json")
    result(d) = (; source_id=Int(d[:source_id]), designation=String(d[:designation]),
        J_mag=d[:J_mag] === nothing ? nothing : Float64(d[:J_mag]),
        K_mag=d[:K_mag] === nothing ? nothing : Float64(d[:K_mag]))
    if isfile(path) && !force_refetch
        return result(JSON3.read(read(path, String)))
    end
    q = "SELECT x.source_id, t.designation, t.j_m, t.ks_m, t.j_msigcom, t.ks_msigcom " *
        "FROM gaiadr3.tmass_psc_xsc_best_neighbour AS x " *
        "JOIN gaiadr3.tmass_psc_xsc_join AS j " *
        "ON x.clean_tmass_psc_xsc_oid = j.clean_tmass_psc_xsc_oid " *
        "JOIN gaiadr1.tmass_original_valid AS t ON j.original_psc_source_id = t.designation " *
        "WHERE x.source_id = $sid"
    rows = _tap_rows(get_http(GAIA_TAP_URL, q))
    length(rows) == 1 || error("Gaia DR3 $sid has no unique 2MASS point-source match")
    r = only(rows)
    length(r) == 6 && _parse_gaia_id(r[1]) == sid || error("invalid 2MASS response")
    # A null uncertainty marks an upper limit, not a measured magnitude.
    mag(v, e) = v isa Real && isfinite(v) && e isa Real && isfinite(e) && e > 0 ? Float64(v) : nothing
    p = (; source_id=sid, designation=String(r[2]),
          J_mag=mag(r[3], r[5]), K_mag=mag(r[4], r[6]))
    write(path, JSON3.write(p))
    return p
end

function _resolve_metric_photometry(J_mag, K_mag; gaia_id=nothing, name=nothing,
                                    hip_id=nothing, ra_deg=nothing, dec_deg=nothing,
                                    data=nothing, specs=(), kw...)
    provenance = Dict{String,Any}()
    for (key, value) in (("J_mag", J_mag), ("K_mag", K_mag))
        value === nothing || (provenance[key] = Dict("value"=>value, "source"=>"user"))
    end
    if J_mag === nothing || K_mag === nothing
        try
            # Inference and its conversions are optional too. Keep them in
            # the same fail-soft boundary as network/cache access, and never
            # inspect optional target metadata when both bands are supplied.
            identity = _metric_identity(; gaia_id, name, hip_id, ra_deg, dec_deg, data, specs)
            p = fetch_2mass_photometry(; identity..., kw...)
            for (key, band, value) in (("J_mag", "J", p.J_mag), ("K_mag", "Ks", p.K_mag))
                if !haskey(provenance, key) && value !== nothing
                    provenance[key] = Dict("value"=>value, "source"=>"2MASS", "band"=>band,
                        "source_id"=>p.source_id, "designation"=>p.designation)
                end
            end
            all(k -> haskey(provenance, k), ("J_mag", "K_mag")) ||
                error("2MASS has no measured magnitude in a required band")
        catch err
            err isa InterruptException && rethrow()
            reason = sprint(showerror, err)
            provenance["lookup_error"] = reason
            @warn "TSM/ESM: 2MASS photometry unavailable; skipping metrics with missing magnitudes. Supply star.J_mag / star.K_mag to override. $reason"
        end
    end
    value(key) = haskey(provenance, key) ? Float64(provenance[key]["value"]) : nothing
    return (; J_mag=value("J_mag"), K_mag=value("K_mag"), provenance)
end

function _metric_identity(; gaia_id=nothing, name=nothing, hip_id=nothing,
                           ra_deg=nothing, dec_deg=nothing, data=nothing, specs=())
    # Reuse a target identity already carried by astrometric catalogue data.
    if gaia_id === nothing && name === nothing && hip_id === nothing &&
       ra_deg === nothing && dec_deg === nothing && data !== nothing
        for key in (:hgca, :g23h)
            d = hasproperty(data, key) ? getproperty(data, key) : nothing
            if d !== nothing && hasproperty(d, :hip_id) && d.hip_id > 0
                hip_id = d.hip_id
                break
            end
        end
    end
    # Raw catalogue references carry identifiers that the parsed scan arrays
    # intentionally do not. These are photometry fallbacks only: inferred
    # identities must not start selecting a different parallax prior.
    if gaia_id === nothing && name === nothing && hip_id === nothing &&
       ra_deg === nothing && dec_deg === nothing
        ids, hips, coords = Set{Int}(), Set{Int}(), Set{Tuple{Float64,Float64}}()
        function visit(x)
            if x isa AbstractVector || x isa Tuple
                foreach(visit, x)
            elseif x isa AbstractDict
                id = _get(x, :dr3_source_id; default=nothing)
                id === nothing || push!(ids, _parse_gaia_id(id))
                h = _get(x, :hip_id; default=_get(x, :hip; default=nothing))
                h === nothing || push!(hips, Int(h))
                ra, dec = _get(x, :ra_deg), _get(x, :dec_deg)
                (ra === nothing || dec === nothing) || push!(coords, (Float64(ra), Float64(dec)))
                for key in (:gaia_dr4, :iad, :hgca, :g23h, :gost, :hip_scans)
                    visit(_get(x, key; default=nothing))
                end
            end
        end
        visit(specs)
        # Never choose one arbitrarily from conflicting catalogue references.
        if length(ids) == 1
            gaia_id = only(ids)
        elseif isempty(ids) && length(hips) == 1
            hip_id = only(hips)
        elseif isempty(ids) && isempty(hips) && length(coords) == 1
            ra_deg, dec_deg = only(coords)
        end
    end
    return (; gaia_id, name, hip_id, ra_deg, dec_deg)
end

"""
    load_tess_lc(csv_path; trim_window=nothing) -> NamedTuple

Read a TESS LC CSV produced by `scripts/fetch_tess_lcs.py`. Columns:
`bjd_tdb,pdcsap_flux_norm,pdcsap_flux_err_norm` (NaN-stripped, median-
normalized to 1).

Returns `(t, flux, flux_err)` ready to drop into a `Data(...)`
photometry block as `(t_phot, flux, flux_err)`.

# Optional trimming

- `trim_window::Union{Nothing, NTuple{2, Real}}=nothing`  — `(t_lo,
  t_hi)` BJD bounds; only points within the window are returned. Useful
  to pick a contiguous slab when a sector spans a downlink gap.
"""
function load_tess_lc(csv_path::AbstractString;
                      trim_window::Union{Nothing, NTuple{2, <:Real}} = nothing)
    isfile(csv_path) || throw(ArgumentError("LC CSV not found: $csv_path"))
    # `comments=true` skips `# key = value` metadata blocks emitted by
    # `save_lightcurve`'s CSV writer, so cleaned LCs round-trip cleanly.
    raw = readdlm(csv_path, ',', Any, '\n';
                   header = true, comments = true, comment_char = '#')
    rows = raw[1]
    t        = Float64.(rows[:, 1])
    flux     = Float64.(rows[:, 2])
    flux_err = Float64.(rows[:, 3])

    if trim_window !== nothing
        lo, hi = Float64(trim_window[1]), Float64(trim_window[2])
        keep = (t .>= lo) .& (t .<= hi)
        t        = t[keep]
        flux     = flux[keep]
        flux_err = flux_err[keep]
    end

    return (t = t, flux = flux, flux_err = flux_err)
end

"""
    load_vizier_rv(csv_path; t_col=:bjd, rv_col=:rv, err_col=:rv_err,
                   inst_col=:inst) -> NamedTuple

Read an RV CSV (from Vizier or a paper data release). Default column
names are `bjd, rv, rv_err, inst` (instrument string). Returns
`(t, rv, rv_err, rv_inst)` with `rv_inst` as 1-based integers (sorted
unique instrument strings define the ordering).

Pass column-name overrides as `Symbol` kwargs when the source uses
different headers.

# Example

    rv = load_vizier_rv("data/HD209458/HD209458_rv.csv")
    target = build_target(M_pri = 1.148, planets = (b = (...),),
                          rv = (HARPS = (data = rv, sigma = ...),))

If the file has a single instrument (no `inst_col`), pass
`inst_col = nothing`; all rows get instrument index 1.
"""
function load_vizier_rv(csv_path::AbstractString;
                        t_col::Symbol  = :bjd,
                        rv_col::Symbol = :rv,
                        err_col::Symbol = :rv_err,
                        inst_col::Union{Symbol, Nothing} = :inst)
    isfile(csv_path) || throw(ArgumentError("RV CSV not found: $csv_path"))
    raw = readdlm(csv_path, ',', Any, '\n'; header = true)
    rows = raw[1]
    headers = Symbol.(strip.(string.(vec(raw[2]))))

    function col_idx(s::Symbol)
        idx = findfirst(==(s), headers)
        idx === nothing &&
            throw(ArgumentError("RV CSV $csv_path missing column `$s`; " *
                                "headers are $(headers)"))
        return idx
    end

    t      = Float64.(rows[:, col_idx(t_col)])
    rv     = Float64.(rows[:, col_idx(rv_col)])
    rv_err = Float64.(rows[:, col_idx(err_col)])

    if inst_col === nothing
        rv_inst = ones(Int, length(t))
        inst_names = ["INST"]
    else
        inst_strs = String.(strip.(string.(rows[:, col_idx(inst_col)])))
        inst_names = sort!(unique(inst_strs))
        inst_to_idx = Dict(name => i for (i, name) in enumerate(inst_names))
        rv_inst = [inst_to_idx[s] for s in inst_strs]
    end

    return (t = t, rv = rv, rv_err = rv_err, rv_inst = rv_inst,
            instruments = inst_names)
end

# =====================================================================
# Light curve saving — multi-format
# =====================================================================

"""
    export_lightcurve(path, t, flux, flux_err; metadata=Dict(), format=:auto,
                      time_col=:bjd_tdb, flux_col=:flux, flux_err_col=:flux_err,
                      overwrite=true)

Write a (cleaned) light curve to disk in CSV, NetCDF, or FITS format, for
handing to another tool.

Distinct from [`save_lightcurve`](@ref), which writes Nereus's own NetCDF
product (detrended flux, trend, mask, sector ids, segments, attributes) for
round-tripping back into `load_lightcurve`. This one is an INTERCHANGE writer:
three formats, arbitrary `metadata`, no Nereus-specific arrays.

(The two used to share the name `save_lightcurve`. Because `String` is more
specific than `AbstractString`, the NetCDF method won every call made with a
normal string path and this one was unreachable — passing `metadata=` raised a
MethodError.)
Format is auto-detected from the file extension when `format=:auto`:
`.csv` → `:csv`, `.nc` → `:nc`, `.fits` → `:fits`. Pass an explicit
`format` symbol to override.

# Format details

- **CSV**: header `bjd_tdb,flux,flux_err` (configurable via column-name
  kwargs), one row per cadence. Metadata is written as a leading
  comment-line block (`# key = value`) before the header.
- **NetCDF**: a single dataset with `time`, `flux`, `flux_err` variables
  along the `cadence` dimension. `metadata` becomes attributes (string,
  numeric, or vector). Compatible with `xarray.open_dataset`.
- **FITS**: primary HDU with metadata as header keywords, plus a
  `LIGHTCURVE` binary table HDU with three columns
  (`TIME`, `FLUX`, `FLUX_ERR`).

`metadata` accepts string, numeric, or vector values. NetCDF and FITS
formats preserve types; CSV serialises everything to text.
"""
function export_lightcurve(path::AbstractString,
                          t::AbstractVector{<:Real},
                          flux::AbstractVector{<:Real},
                          flux_err::AbstractVector{<:Real};
                          metadata::AbstractDict = Dict{String, Any}(),
                          format::Symbol = :auto,
                          time_col::Symbol = :bjd_tdb,
                          flux_col::Symbol = :flux,
                          flux_err_col::Symbol = :flux_err,
                          overwrite::Bool = true)
    n = length(t)
    n == length(flux) == length(flux_err) ||
        throw(ArgumentError("t, flux, flux_err must have the same length"))

    fmt = format === :auto ? _detect_lc_format(path) : format
    !overwrite && isfile(path) && throw(ArgumentError(
        "$path exists and overwrite=false"))
    overwrite && isfile(path) && rm(path)
    mkpath(dirname(abspath(path)))

    tt = collect(Float64, t)
    ff = collect(Float64, flux)
    ee = collect(Float64, flux_err)
    meta_str = Dict{String, Any}(string(k) => v for (k, v) in metadata)

    if fmt === :csv
        _save_lc_csv(path, tt, ff, ee, meta_str,
                     time_col, flux_col, flux_err_col)
    elseif fmt === :nc
        _save_lc_nc(path, tt, ff, ee, meta_str)
    elseif fmt === :fits
        _save_lc_fits(path, tt, ff, ee, meta_str)
    else
        throw(ArgumentError("save_lightcurve: unknown format `:$fmt` " *
                             "(supported: :csv, :nc, :fits, or :auto)"))
    end
    return path
end

function _detect_lc_format(path::AbstractString)
    ext = lowercase(splitext(path)[2])
    ext == ".csv" && return :csv
    ext == ".nc"  && return :nc
    (ext == ".fits" || ext == ".fit") && return :fits
    throw(ArgumentError(
        "save_lightcurve: cannot infer format from extension `$ext` " *
        "(supported: .csv, .nc, .fits) — pass `format=` explicitly"))
end

function _save_lc_csv(path, t, flux, flux_err, meta,
                       tc::Symbol, fc::Symbol, fec::Symbol)
    open(path, "w") do io
        for k in sort(collect(keys(meta)))
            v = meta[k]
            v_str = v isa AbstractVector ? join(v, ";") : string(v)
            write(io, "# $k = $v_str\n")
        end
        write(io, "$(string(tc)),$(string(fc)),$(string(fec))\n")
        for i in eachindex(t)
            @printf(io, "%.10f,%.8e,%.8e\n", t[i], flux[i], flux_err[i])
        end
    end
end

function _save_lc_nc(path, t, flux, flux_err, meta)
    NCDatasets.Dataset(path, "c") do ds
        defDim(ds, "cadence", length(t))
        v_t = defVar(ds, "time", Float64, ("cadence",))
        v_f = defVar(ds, "flux", Float64, ("cadence",))
        v_e = defVar(ds, "flux_err", Float64, ("cadence",))
        v_t[:] = t
        v_f[:] = flux
        v_e[:] = flux_err
        v_t.attrib["units"] = "days"
        v_t.attrib["description"] = "Barycentric Julian Date (TDB)"
        v_f.attrib["description"] = "Cleaned/normalised flux"
        v_e.attrib["description"] = "Per-cadence flux uncertainty"
        for (k, v) in meta
            ds.attrib[k] = v isa AbstractVector ? collect(v) : v
        end
    end
end

function _save_lc_fits(path, t, flux, flux_err, meta)
    # Build a header with metadata keywords. FITS keywords are limited
    # to 8-char names + ≤70-char string values; long values are
    # truncated. For the primary HDU we write a 1-element zero array
    # (FITSIO requires at least one element) and attach the header.
    hdr_keys = String[]
    hdr_vals = Any[]
    hdr_cmts = String[]
    for k in sort(collect(keys(meta)))
        push!(hdr_keys, _fits_keyword(k))
        push!(hdr_vals, _fits_value(meta[k]))
        push!(hdr_cmts, "")
    end
    header = FITSHeader(hdr_keys, hdr_vals, hdr_cmts)

    f = FITS(path, "w")
    try
        write(f, [0.0]; header = header)   # primary HDU placeholder
        cols = Dict("TIME" => t, "FLUX" => flux, "FLUX_ERR" => flux_err)
        write(f, cols; hdutype = TableHDU, name = "LIGHTCURVE")
    finally
        close(f)
    end
end

"""Sanitize a metadata key for use as a FITS keyword (≤ 8 ASCII chars)."""
function _fits_keyword(k::AbstractString)
    s = uppercase(replace(k, r"[^A-Za-z0-9_]" => ""))
    isempty(s) && (s = "META")
    length(s) > 8 ? s[1:8] : s
end

"""FITS header values must be a primitive type or short string. Vectors
get joined with ';' separators and truncated to fit the FITS limit."""
_fits_value(v::AbstractVector) = first_72_chars(join(v, ";"))
_fits_value(v::AbstractString) = first_72_chars(v)
_fits_value(v) = v
first_72_chars(s::AbstractString) = length(s) > 70 ? s[1:70] : String(s)
