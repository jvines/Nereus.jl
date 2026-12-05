# Gaia epoch astrometry (DR4 format) — reader + IADData adapter.
#
# Gaia DR4 (2 Dec 2026) publishes per-CCD along-scan (AL) epoch astrometry: for
# each field-of-view transit, the AL centroid position `centroid_pos_al` (mas)
# of the image relative to a reference point (ra0, dec0), together with the scan
# position angle θ and the AL parallax factor. The AL abscissa model is
#
#     w_i = Δα*·sinθ_i + Δδ·cosθ_i + ϖ·p_AL,i
#           + μα*·sinθ_i·Δt_i + μδ·cosθ_i·Δt_i        (+ photocenter orbit)
#
# with Δt_i the time relative to the DR4 reference epoch J2017.5 in Julian
# years. This is *identical* in structure to the Hipparcos IAD abscissa model
# that `IADData` + `iad_log_likelihood` already implement (design vector
# `(sinψ, cosψ, plx_factor, sinψ·pm_factor, cosψ·pm_factor)`, 5 linear nuisance
# parameters marginalised analytically). So a Gaia epoch source drops straight
# into the existing likelihood by mapping ψ → deg2rad(scan_pos_angle),
# parallax_factor → parallax_factor_al, pm_factor → Δt[yr], abscissa →
# centroid_pos_al. No new likelihood is required.
#
# The data is distributed as a VOTable with a BINARY2 (base64) payload and
# per-CCD arrays (variable-length in the pre-release, fixed [10] in the DR4 data
# model). `read_votable` (votable.jl) decodes it column by column from the
# FIELD declarations, so either layout reads the same. The reader is validated against ESA's `gaiasupdate`
# reference fit to machine precision (test/validation/validate_gaia_dr4_epoch.jl).
#
# Reference epochs (ESA gaiasupdate/constants.py):
#   TCB time origin  = 2010-01-01T00:00:00 TCB  (JD 2455197.5 = MJD 55197.0)
#   DR4 ref epoch    = J2017.5 (TCB)
#
# Pre-release (June 2026): epoch astrometry for 12 illustrative sources,
# https://www.cosmos.esa.int/web/gaia/dr4-prerelease

using Base64
using Downloads

export GaiaEpochSource, read_gaia_epoch_votable, fetch_gaia_dr4_prerelease

# time constants
const _GEP_NS_TO_YR  = 1e-9 / (365.25 * 86400.0)   # nanoseconds → Julian years
const _GEP_NS_TO_DAY = 1e-9 / 86400.0              # nanoseconds → days
const _GEP_MJD_ORIGIN = 55197.0                    # MJD of 2010-01-01.0 TCB
const _GEP_TCB_ORIGIN_JYEAR = 2010.0               # jyear of the TCB origin
const _GEP_DR4_REF_JYEAR    = 2017.5               # DR4 reference epoch

"""
    GaiaEpochSource

One source's Gaia epoch astrometry, parsed from the DR4 (pre-release) VOTable.

- `source_id`  : Gaia DR3/DR4 source identifier.
- `ra0`,`dec0` : reference point (deg) that the AL centroids are measured from.
- `g_mag`      : representative G magnitude.
- `iad`        : [`IADData`](@ref) holding the per-CCD along-scan abscissae
                 (`used_by_agis_al == true` only), ready for
                 [`iad_log_likelihood`](@ref). `psi = deg2rad(scan_pos_angle)`,
                 `parallax_factor = parallax_factor_al`, `pm_factor = Δt[yr]`
                 relative to J2017.5 (TCB, Gaia's own model), `t` in
                 MJD on TDB (barycentric-corrected, TCB -> TDB); `Data`
                 puts it on full BJD_TDB.
- `transit_id` : the archive `transit_id` of every abscissa in `iad`, in the
                 same order (empty when not known). What `exclude_transits`
                 matches against.
"""
struct GaiaEpochSource
    source_id::Int64
    ra0::Float64
    dec0::Float64
    g_mag::Float64
    iad::IADData
    transit_id::Vector{Int64}
end
GaiaEpochSource(sid, ra0, dec0, g, iad::IADData) = GaiaEpochSource(sid, ra0, dec0, g, iad, Int64[])
GaiaEpochSource(sid, ra0, dec0, g, (iad, tid)::Tuple{IADData, Vector{Int64}}) =
    GaiaEpochSource(sid, ra0, dec0, g, iad, tid)

function Base.show(io::IO, s::GaiaEpochSource)
    print(io, "GaiaEpochSource(source_id=", s.source_id, ", N_ccd=", length(s.iad.t),
          ", G=", round(s.g_mag, digits=2), ")")
end

# --- decode --------------------------------------------------------------------
#
# Columns are read by name from the VOTable's own FIELD declarations
# (`read_votable`), so the variable-length arrays of the pre-release and the
# fixed `[10]` arrays of the DR4 data model decode alike, as do TABLEDATA and
# BINARY serialisations. A file without these columns is not epoch astrometry.
const _GEP_REQUIRED = (:source_id, :transit_id, :ra0, :dec0, :obs_time_tcb,
                       :obs_time_bary_corr, :scan_pos_angle, :parallax_factor_al,
                       :centroid_pos_al, :centroid_pos_error_al, :used_by_agis_al)

# The released DR4 DataLink product (one source per file) carries the per-source
# constants source_id, solution_id, ra0 and dec0 as <PARAM>s of the TABLE, not as
# columns (the pre-release had them as columns). Promote such a PARAM to a
# constant column when no column of that name exists, so both layouts read alike.
const _GEP_PARAM_COLS = (:source_id => Int64, :solution_id => Int64,
                         :ra0 => Float64, :dec0 => Float64)

function _gep_promote_params!(cols::Dict{Symbol, Vector{Any}}, t)
    pv = Dict(Symbol(lowercase(k)) => v for (k, v) in t.params)
    for (k, T) in _GEP_PARAM_COLS
        (haskey(cols, k) || !haskey(pv, k)) && continue
        x = tryparse(T, strip(pv[k]))
        x === nothing && throw(ArgumentError("epoch-astrometry PARAM $k = $(repr(pv[k])) " *
                                             "is not a $T"))
        cols[k] = Any[x for _ in 1:t.nrows]
    end
    return cols
end

# decode all rows into a column-oriented Dict (Symbol => Vector), from a file
# path or the raw bytes of a product (VOTable, ECSV or CSV; plain, gzip or ZIP)
function _decode_gaia_epoch(src)
    bytes = src isa AbstractString ? read(src) : Vector{UInt8}(src)
    # every epoch-astrometry table of the product: a DataLink VOTable, a ZIP of
    # them, or an ESA bulk ECSV/CSV (plain or gzipped) -- see `_gaia_tables`
    tables = filter(t -> haskey(t, "centroid_pos_al"), _gaia_tables(bytes))
    isempty(tables) && throw(ArgumentError(
        "no epoch-astrometry table (no centroid_pos_al column) in " *
        (src isa AbstractString ? src : "the product")))
    lc(t) = _gep_promote_params!(
        Dict{Symbol, Vector{Any}}(Symbol(lowercase(k)) => v for (k, v) in t.columns), t)
    cols = lc(tables[1]); nrows = tables[1].nrows
    for t in tables[2:end]                  # several tables: keep the shared columns
        c = lc(t)
        for k in collect(keys(cols))
            haskey(c, k) ? append!(cols[k], c[k]) : delete!(cols, k)
        end
        nrows += t.nrows
    end
    missing_cols = [c for c in _GEP_REQUIRED if !haskey(cols, c)]
    isempty(missing_cols) || throw(ArgumentError(
        "epoch-astrometry table lacks column(s) $(join(missing_cols, ", "))"))
    haskey(cols, :g_mag) || (cols[:g_mag] = Any[NaN for _ in 1:nrows])
    return cols, nrows
end

# a CCD is used when its flag is true: a decoded Bool, or the raw T/t/1 byte
_gep_isT(b::Bool) = b
_gep_isT(::Missing) = false
_gep_isT(b) = (b == UInt8('T') || b == UInt8('t') || b == UInt8('1'))

_gep_f(x) = x === missing ? NaN : Float64(x)

# assemble one source's IADData from the exploded per-CCD transits
function _gep_build_source(cols, rows_idx; transit_ids::Bool = false)
    # Guard against duplicated transit blocks (cf. the Octofitter G23H audit —
    # a user catalog with repeated per-target scan blocks double-counts data).
    # A repeated transit block would double-count that transit's abscissae; keep
    # the first occurrence and warn. A block is keyed by its transit_id and first
    # CCD time, so a serialisation with one row per CCD (same transit_id, other
    # times) is not mistaken for duplication.
    tids = cols[:transit_id]
    seen = Set{Tuple{Int64, Any}}(); kept = Int[]; n_dup = 0
    for r in rows_idx
        tt = cols[:obs_time_tcb][r]
        tid = (Int64(tids[r]), tt isa AbstractVector ? (isempty(tt) ? nothing : first(tt)) : tt)
        if tid in seen
            n_dup += 1
        else
            push!(seen, tid); push!(kept, r)
        end
    end
    n_dup > 0 && @warn "read_gaia_epoch_votable: dropped $n_dup duplicate transit " *
                       "block(s) (repeated transit_id) — double-counting guard."
    rows_idx = kept

    t_mjd = Float64[]; abscissa = Float64[]; abscissa_err = Float64[]
    psi = Float64[]; plx_fac = Float64[]; pm_fac = Float64[]
    tid_out = Int64[]
    n_bad = 0                      # usable abscissa, but a non-finite epoch/angle/parallax factor
    for r in rows_idx
        times = cols[:obs_time_tcb][r]
        times === missing && continue                       # NULL scalar time: no epoch
        n = length(times)
        bc  = _gep_f(cols[:obs_time_bary_corr][r])             # per-transit scalar (ns)
        pAL = _gep_f(cols[:parallax_factor_al][r])             # per-transit scalar
        θs  = cols[:scan_pos_angle][r]
        ws  = cols[:centroid_pos_al][r]
        σs  = cols[:centroid_pos_error_al][r]
        us  = cols[:used_by_agis_al][r]
        @inbounds for j in 1:n
            _gep_isT(us[j]) || continue
            w = Float64(ws[j]); σ = Float64(σs[j])
            (isfinite(w) && isfinite(σ) && σ > 0) || continue
            # EVERY quantity that reaches IADData must be finite, not just the
            # abscissa and its error. `bc` (obs_time_bary_corr) and `pAL`
            # (parallax_factor_al) are per-transit scalars and `θs[j]` is
            # per-CCD; any of them NULL in the VOTable arrives here as NaN. A
            # usable abscissa sitting alongside a NULL barycentric correction
            # would previously push NaN into IADData.t AND pm_factor, and the
            # constructor only checked abscissa_err > 0 — so the NaN would
            # surface much later as a silently non-finite log-likelihood.
            #
            # In the DR4_RC3 pre-release this never fires: all 97 rows with a
            # NaN barycentric correction also have NaN abscissae, so the check
            # above already rejects them. That is a property of these 12
            # illustrative sources, not a guarantee about the December release.
            tns = Float64(times[j]) + bc                       # barycentric-corrected ns since 2010.0
            θ   = Float64(θs[j])
            (isfinite(tns) && isfinite(θ) && isfinite(pAL)) || (n_bad += 1; continue)
            push!(t_mjd,        tcb_to_tdb(_GEP_MJD_ORIGIN + tns * _GEP_NS_TO_DAY))   # orbit time: TDB
            push!(pm_fac,       _GEP_TCB_ORIGIN_JYEAR + tns * _GEP_NS_TO_YR - _GEP_DR4_REF_JYEAR)
            push!(psi,          deg2rad(θ))
            push!(plx_fac,      pAL)
            push!(abscissa,     w)
            push!(abscissa_err, σ)
            push!(tid_out,      Int64(tids[r]))
        end
    end
    n_bad > 0 && @warn "read_gaia_epoch_votable: dropped $n_bad CCD transit(s) with a " *
                       "usable along-scan abscissa but a non-finite epoch, scan angle or " *
                       "parallax factor (NULL obs_time_bary_corr / scan_pos_angle / " *
                       "parallax_factor_al)."
    iad = IADData(; t = t_mjd, abscissa = abscissa, abscissa_err = abscissa_err,
                  psi = psi, parallax_factor = plx_fac, pm_factor = pm_fac, dr4 = true)
    return transit_ids ? (iad, tid_out) : iad
end

"""
    read_gaia_epoch_votable(path) -> Dict{Int64, GaiaEpochSource}
    read_gaia_epoch_votable(path, source_id) -> GaiaEpochSource

Parse a Gaia DR4-format epoch-astrometry VOTable (BINARY2). With no `source_id`,
returns every source keyed by identifier; with one, returns just that source.

Only CCD transits flagged `used_by_agis_al == true` (and with finite, positive
error) are retained. The resulting [`IADData`](@ref) plugs directly into
[`iad_log_likelihood`](@ref) — the star's 5 astrometric parameters are treated
as marginalised nuisances and any planetary/binary photocentre orbit is the
signal.
"""
function read_gaia_epoch_votable(path::Union{AbstractString, AbstractVector{UInt8}})
    cols, _ = _decode_gaia_epoch(path)
    sids = cols[:source_id]
    out = Dict{Int64, GaiaEpochSource}()
    for sid in unique(sids)
        idx = findall(==(sid), sids)
        out[Int64(sid)] = GaiaEpochSource(Int64(sid),
            Float64(cols[:ra0][idx[1]]), Float64(cols[:dec0][idx[1]]),
            Float64(cols[:g_mag][idx[1]]), _gep_build_source(cols, idx; transit_ids = true))
    end
    return out
end

function read_gaia_epoch_votable(path::Union{AbstractString, AbstractVector{UInt8}},
                                 source_id::Integer)
    cols, _ = _decode_gaia_epoch(path)
    idx = findall(==(Int64(source_id)), cols[:source_id])
    isempty(idx) && throw(ArgumentError("source_id $source_id not found in " *
                                    (path isa AbstractString ? path : "the VOTable")))
    return GaiaEpochSource(Int64(source_id),
        Float64(cols[:ra0][idx[1]]), Float64(cols[:dec0][idx[1]]),
        Float64(cols[:g_mag][idx[1]]), _gep_build_source(cols, idx; transit_ids = true))
end

# --- pre-release downloader --------------------------------------------------

const GAIA_DR4_PRERELEASE_URL =
    "https://anonftp.cosmos.esa.int/pub/GAIA_PUBLIC_DATA/Gaia_DR4/dr4-prerelease/" *
    "gaia-dr4-prerelease-epoch-astrometry_2026-06-26.zip"
const GAIA_DR4_PRERELEASE_XML = "GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml"

"""
    fetch_gaia_dr4_prerelease(; cache_dir = nereus_cache_dir("GaiaDR4"), force = false)
        -> String

Download and extract the June-2026 Gaia DR4 pre-release epoch-astrometry bundle
(12 illustrative sources, incl. the orbital systems HD 114762, Gaia-4, Gaia BH3)
and return the path to the extracted VOTable. Cached; pass `force=true` to
re-download. Feed the result to [`read_gaia_epoch_votable`](@ref).
"""
function fetch_gaia_dr4_prerelease(; cache_dir::AbstractString = nereus_cache_dir("GaiaDR4"),
                                    force::Bool = false)
    mkpath(cache_dir)
    xml_path = joinpath(cache_dir, GAIA_DR4_PRERELEASE_XML)
    (!force && isfile(xml_path)) && return xml_path
    zip_path = joinpath(cache_dir, basename(GAIA_DR4_PRERELEASE_URL))
    if force || !isfile(zip_path)
        @info "Downloading Gaia DR4 pre-release epoch astrometry" url = GAIA_DR4_PRERELEASE_URL
        _download_resumable(GAIA_DR4_PRERELEASE_URL, zip_path)
    end
    _unzip_member(zip_path, GAIA_DR4_PRERELEASE_XML, cache_dir) ||
        throw(ErrorException("failed to extract $zip_path"))
    isfile(xml_path) || throw(ErrorException("$GAIA_DR4_PRERELEASE_XML not found after extraction"))
    return xml_path
end
