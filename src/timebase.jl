# One time format in Nereus: full BJD_TDB.
#
# Every time that enters a fit -- RV epochs, photometric cadences, transit
# times, tomography and CCF epochs, the astrometric epochs, activity
# indicators (on the RV epochs) and the time priors -- is full BJD_TDB, or is
# converted to it here, on read, from a unit that is declared (`time_format`,
# a FITS header, a declared mission) or fixed by the data product's own
# definition (the astrometric containers, MJD by construction). A time whose
# base cannot be told is refused, never guessed: MJD and RJD differ by half a
# day, BTJD and BKJD overlap entirely, and a relative time has no zero point.

import Dates
using Dates: julian2datetime, year, month, day, hour, minute, second, millisecond
import AstroTime
import AstroLib

"""
Below this a time is not a full (B)JD. Full JDs of any modern observation are
~2.44e6-2.47e6; every reduced base (MJD, RJD, BTJD, BKJD, ...) is below 1e5.
"""
const FULL_JD_MIN = 2.0e6
"""Above this a time is not a Julian date of any observation (year ~3500)."""
const FULL_JD_MAX = 3.0e6

"""
    TIME_FORMATS

The time formats Nereus converts on read, and what is added to reach full
BJD_TDB: `bjd` (`bjd_tdb`) as is; `mjd` (BJD - 2400000.5, the MJD-style
barycentric time of the astrometric products); `rjd` (BJD - 2400000); `btjd`
(TESS, BJD - 2457000); `bkjd` (Kepler/K2, BJD - 2454833). `hjd_utc` and
`hjd_tdb` (full heliocentric JD) need the target's RA/Dec and go through
[`hjd_to_bjd`](@ref).
"""
const TIME_FORMATS = Dict{String, Float64}(
    "bjd" => 0.0, "bjd_tdb" => 0.0,
    "mjd" => 2_400_000.5, "bmjd" => 2_400_000.5,
    "rjd" => 2_400_000.0,
    "btjd" => 2_457_000.0,
    "bkjd" => 2_454_833.0,
)
const HJD_FORMATS = ("hjd_utc", "hjd_tdb")

"""Missions whose products use a reduced barycentric time, and that time."""
const MISSION_TIME_FORMATS = Dict{String, String}(
    "tess" => "btjd", "kepler" => "bkjd", "k2" => "bkjd")

_time_formats_list() = join(sort!(vcat(collect(keys(TIME_FORMATS)), collect(HJD_FORMATS))), ", ")

function _refuse_time_base(t, what)
    ft = filter(isfinite, Float64[x for x in (t isa Real ? (t,) : t)])
    m = isempty(ft) ? NaN : sort(ft)[cld(length(ft), 2)]
    throw(ArgumentError(
        "$what: times (median $(round(m; digits = 4))) are not full BJD_TDB, and their " *
        "base cannot be told from the values (MJD and RJD differ by half a day, BTJD and " *
        "BKJD overlap, a relative time has no zero point). Nereus takes full BJD_TDB; " *
        "declare the format with `time_format` (one of $(_time_formats_list())), or " *
        "the mission with `source` (TESS, Kepler, K2)."))
end

"""
    is_full_bjd(t) -> Bool

Every finite time in `t` is a full (B)JD (above $(FULL_JD_MIN)).
"""
is_full_bjd(t::Real) = !isfinite(t) || FULL_JD_MIN < t < FULL_JD_MAX
is_full_bjd(t::AbstractVector{<:Real}) = all(is_full_bjd, t)

"""
    to_bjd(t, time_format = nothing; source = nothing, ra = nothing, dec = nothing,
           what = "times") -> Vector{Float64}

`t` on full BJD_TDB. `time_format` names the unit (see [`TIME_FORMATS`](@ref);
`hjd_utc`/`hjd_tdb` need `ra`, `dec` in degrees). Undeclared, `t` must already
be full BJD, or `source` must name a mission whose reduced time the values are
in (TESS: BTJD, values in (0, 1e4); Kepler/K2: BKJD). Anything else is refused
with an `ArgumentError` naming `what`. The result is checked to be full BJD.
"""
function to_bjd(t, time_format = nothing; source = nothing, ra = nothing, dec = nothing,
                what::AbstractString = "times")
    tv = collect(Float64, t)
    fmt = time_format === nothing ? nothing : lowercase(strip(String(time_format)))
    if fmt === nothing
        is_full_bjd(tv) && return tv
        src = source === nothing ? nothing : lowercase(strip(String(source)))
        mf = src === nothing ? nothing : get(MISSION_TIME_FORMATS, src, nothing)
        (mf !== nothing && all(x -> !isfinite(x) || 0.0 < x < 1.0e4, tv)) ||
            _refuse_time_base(tv, what)
        fmt = mf
    end
    out = if fmt in HJD_FORMATS
        (ra === nothing || dec === nothing) && throw(ArgumentError(
            "$what: time_format = \"$fmt\" needs the target's RA and Dec (degrees, " *
            "ICRS) to undo the heliocentric correction; give `ra` and `dec` " *
            "(a job config's `star` block)."))
        hjd_to_bjd(tv, Float64(ra), Float64(dec); scale = fmt == "hjd_utc" ? :utc : :tdb)
    else
        off = get(TIME_FORMATS, fmt, nothing)
        off === nothing && throw(ArgumentError(
            "$what: unknown time_format \"$fmt\"; Nereus reads $(_time_formats_list())."))
        tv .+ off
    end
    is_full_bjd(out) || throw(ArgumentError(
        "$what: converted from \"$fmt\" the times (first $(first(out))) are still not " *
        "full BJD_TDB; the declared format does not match the values."))
    return out
end

"""
    require_bjd(t; what = "times") -> t

Refuse (`ArgumentError`) unless every finite time in `t` is full BJD.
"""
function require_bjd(t; what::AbstractString = "times")
    is_full_bjd(t) || _refuse_time_base(t, what)
    return t
end

"""
    mjd_to_bjd(t) -> t + 2400000.5

The astrometric products' MJD-style barycentric time (Hipparcos IAD, Gaia epoch
astrometry, GOST, HGCA/G23H epochs, relative astrometry) on full BJD. A value
already full BJD is returned as it is; anything that is neither is refused.
"""
function mjd_to_bjd(t::Real; what::AbstractString = "astrometric epoch")
    isfinite(t) || return Float64(t)
    t > FULL_JD_MIN && return Float64(t)
    1.0e4 < t < 1.0e5 && return Float64(t) + 2_400_000.5
    throw(ArgumentError("$what $t is neither MJD nor full BJD; the astrometric " *
                        "products are MJD (BJD - 2400000.5) by definition."))
end

"""
    tcb_to_tdb(jd_tcb) -> jd_tdb

A barycentric time on TCB put on TDB (both full JD or both MJD-style: the
offset is the same). IAU 2006 Resolution B3 defines the relation exactly:
TDB = TCB - L_B (JD_TCB - T_0) 86400 s + TDB_0, with L_B = 1.550519768e-8,
T_0 = 2443144.5003725 and TDB_0 = -6.55e-5 s. TCB runs ~20 s ahead of TDB
at the Gaia epochs. Gaia (epoch astrometry, GOST) times are TCB.
"""
function tcb_to_tdb(t::Real)
    jd = t > FULL_JD_MIN ? Float64(t) : Float64(t) + 2_400_000.5
    return Float64(t) - 1.550519768e-8 * (jd - 2_443_144.5003725) - 6.55e-5 / 86400.0
end

# ---------------------------------------------------------------------
# HJD -> BJD_TDB
# ---------------------------------------------------------------------
#
# HJD = t_geo + (r_E,helio . n)/c and BJD = t_geo + (r_E,bary . n)/c, so
# BJD - HJD = (r_sun,bary . n)/c: the Sun's offset from the barycentre (up to
# ~0.01 AU, ~±4 s) projected on the target direction. r_sun,bary comes from the
# planets' heliocentric positions (AstroLib.helio: JPL mean elements, J2000
# ecliptic) weighted by their IAU mass ratios. HJD_UTC also changes scale:
# UTC -> TDB through AstroTime (leap seconds, TT - TDB).

# Sun / planet mass ratios (IAU 2009 / DE430), Mercury .. Neptune; Earth is the
# Earth-Moon barycentre.
const _SUN_OVER_PLANET = (6023597.4, 408523.72, 328900.56, 3098703.6,
                          1047.348644, 3497.9018, 22902.98, 19412.26)
const _OBLIQUITY_J2000 = deg2rad(23.439279444)   # IAU 2006, J2000 ecliptic -> ICRS
const _AU_LIGHT_DAYS = 499.004783836 / 86400.0

function _sun_bary_au(jd::Float64)
    x = 0.0; y = 0.0; z = 0.0; mtot = 1.0
    for k in 1:8
        r, l, b = AstroLib.helio(jd, k, true)
        μ = 1.0 / _SUN_OVER_PLANET[k]
        xe = r * cos(b) * cos(l); ye = r * cos(b) * sin(l); ze = r * sin(b)
        x += μ * xe; y += μ * ye; z += μ * ze; mtot += μ
    end
    # barycentre relative to the Sun, so the Sun relative to the barycentre is -that
    x, y, z = -x / mtot, -y / mtot, -z / mtot
    ce, se = cos(_OBLIQUITY_J2000), sin(_OBLIQUITY_J2000)
    return (x, ce * y - se * z, se * y + ce * z)          # ecliptic -> equatorial
end

"""TDB - UTC (days) at the UTC Julian date `jd_utc` (AstroTime: leap seconds, TT - TDB)."""
function _tdb_minus_utc(jd_utc::Float64)
    dt = julian2datetime(jd_utc)
    sec = second(dt) + millisecond(dt) / 1000 +
          (jd_utc - Dates.datetime2julian(dt)) * 86400.0
    e = AstroTime.from_utc(year(dt), month(dt), day(dt), hour(dt), minute(dt), sec;
                           scale = AstroTime.TDB)
    return AstroTime.value(AstroTime.julian(e)) - jd_utc
end

"""
    hjd_to_bjd(hjd, ra, dec; scale = :utc) -> Vector{Float64}

Full heliocentric Julian dates of a target at `ra`, `dec` (degrees, ICRS) on
full BJD_TDB. `scale = :utc` for HJD_UTC (the usual HJD: the time scale goes
UTC -> TDB too, +~69 s today), `:tdb` for an HJD already on TDB.
"""
function hjd_to_bjd(hjd::AbstractVector{<:Real}, ra::Real, dec::Real; scale::Symbol = :utc)
    scale in (:utc, :tdb) || throw(ArgumentError("scale must be :utc or :tdb"))
    α, δ = deg2rad(ra), deg2rad(dec)
    n = (cos(δ) * cos(α), cos(δ) * sin(α), sin(δ))
    out = similar(hjd, Float64)
    for i in eachindex(hjd)
        h = Float64(hjd[i])
        isfinite(h) || (out[i] = h; continue)
        h > FULL_JD_MIN || throw(ArgumentError(
            "HJD $h is not a full Julian date; give full HJD"))
        s = _sun_bary_au(h)
        b = h + (s[1] * n[1] + s[2] * n[2] + s[3] * n[3]) * _AU_LIGHT_DAYS
        out[i] = scale === :utc ? b + _tdb_minus_utc(h) : b
    end
    return out
end
hjd_to_bjd(hjd::Real, ra::Real, dec::Real; kw...) = only(hjd_to_bjd([hjd], ra, dec; kw...))

# ---------------------------------------------------------------------
# FITS light curves
# ---------------------------------------------------------------------

"""
    fits_time_format(header) -> (time_format, offset) or nothing

The time base a FITS table header declares: `TIMEREF` (`SOLARSYSTEM` ->
barycentric, `HELIOCEN` -> heliocentric), `TIMESYS` (`TDB`, `UTC`) and the
reference `BJDREFI + BJDREFF` (TESS 2457000, Kepler 2454833; `HJDREF*` /
`MJDREF*` read alike). `nothing` when the header does not say.
"""
function fits_time_format(hdr)
    has(k) = haskey(hdr, k)
    get_s(k) = has(k) ? uppercase(strip(string(hdr[k]))) : ""
    ref = get_s("TIMEREF"); sys = get_s("TIMESYS")
    num(k) = has(k) ? Float64(hdr[k]) : 0.0
    off = if has("BJDREFI") || has("BJDREFF")
        num("BJDREFI") + num("BJDREFF")
    elseif has("HJDREFI") || has("HJDREFF")
        num("HJDREFI") + num("HJDREFF")
    elseif has("MJDREFI") || has("MJDREFF") || has("MJDREF")
        num("MJDREFI") + num("MJDREFF") + num("MJDREF") + 2_400_000.5
    else
        nothing
    end
    if ref == "HELIOCEN" || has("HJDREFI") || has("HJDREFF")
        return (sys == "TDB" ? "hjd_tdb" : "hjd_utc", off === nothing ? 0.0 : off)
    end
    (ref == "SOLARSYSTEM" || has("BJDREFI") || has("BJDREFF")) || return nothing
    (sys == "" || sys == "TDB") || throw(ArgumentError(
        "FITS header: barycentric time on TIMESYS = $sys; Nereus reads BJD on TDB only"))
    return ("bjd", off === nothing ? 0.0 : off)
end

"""
    load_lightcurve_fits(path; hdu = 2, time_col = "TIME", flux_col = "PDCSAP_FLUX",
                         err_col = "PDCSAP_FLUX_ERR", time_format = nothing,
                         source = nothing, ra = nothing, dec = nothing,
                         normalize = true) -> (t, flux, flux_err)

A light curve from a FITS table (TESS SPOC/QLP/TGLC/eleanor, Kepler/K2, NGTS,
...) with its times on full BJD_TDB. The time base comes from the table header
(`TIMEREF`, `TIMESYS`, `BJDREFI + BJDREFF`, see [`fits_time_format`](@ref)),
else from `time_format` / `source`, else the file is refused. A heliocentric
header needs the target position: `ra`, `dec`, else the header's `RA_OBJ`,
`DEC_OBJ`. Non-finite rows are dropped; `normalize` divides by the median flux.
"""
function load_lightcurve_fits(path::AbstractString; hdu = 2, time_col = "TIME",
                              flux_col = "PDCSAP_FLUX", err_col = "PDCSAP_FLUX_ERR",
                              time_format = nothing, source = nothing,
                              ra = nothing, dec = nothing, normalize::Bool = true)
    isfile(path) || throw(ArgumentError("light curve not found: $path"))
    f = FITS(path)
    try
        h = f[hdu]
        hdr = read_header(h)
        t = Float64.(read(h, time_col))
        fl = Float64.(read(h, flux_col))
        er = Float64.(read(h, err_col))
        hfmt = fits_time_format(hdr)
        if time_format === nothing && hfmt !== nothing
            fmt, off = hfmt
            t = t .+ off
            ra === nothing && haskey(hdr, "RA_OBJ") && (ra = Float64(hdr["RA_OBJ"]))
            dec === nothing && haskey(hdr, "DEC_OBJ") && (dec = Float64(hdr["DEC_OBJ"]))
            t = to_bjd(t, fmt; ra = ra, dec = dec, what = "light curve $path")
        else
            t = to_bjd(t, time_format; source = source, ra = ra, dec = dec,
                       what = "light curve $path")
        end
        keep = isfinite.(t) .& isfinite.(fl) .& isfinite.(er)
        t, fl, er = t[keep], fl[keep], er[keep]
        if normalize
            m = median(fl); fl = fl ./ m; er = er ./ m
        end
        return (t = t, flux = fl, flux_err = er)
    finally
        close(f)
    end
end
