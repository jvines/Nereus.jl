# Derived physical parameters from posterior samples.
#
# All functions operate on scalars or arrays and are vectorized via
# broadcasting. They are post-processing — not part of the likelihood.
#
# Conventions:
#   - M_s, M_p in solar/Jupiter masses
#   - R_s, R_p in solar/Jupiter radii
#   - P in days, K in m/s, a in AU or R_s
#   - T_eff in K, rho in g/cm³ or solar units

# Aliases to constants.jl (avoids name collisions with exports)
const _MS  = M_SUN_G        # g
const _RS  = R_SUN_CM       # cm
const _MJ  = M_JUP_G        # g
const _RJ  = R_JUP_CM       # cm
const _ME  = M_EARTH_KG * 1e3  # g (constants.jl has kg)
const _RE  = R_EARTH_M * 1e2   # cm (constants.jl has m)
const _DS  = DAY_SECONDS     # s
const _SB  = SIGMA_SB_CGS   # erg cm⁻² s⁻¹ K⁻⁴

# =====================================================================
# Mass functions
# =====================================================================

"""
    msini(M_s, K, P, e) -> M_p sin(i) [M_Jup]

Minimum companion mass (i = 90°) from the RV semi-amplitude, from the EXACT
mass function

    (M_p sin i)^3 / (M_s + M_p)^2 = f(K, P, e)

solved for M_p through [`msec_from_K`](@ref), the same inversion the model uses
for `planet_M_sec`. There is no `M_p << M_s` approximation: for a brown dwarf
(0.08 M_sun about 0.5 M_sun) the old closed form was 14 % off. M_s in solar
masses, K in m/s, P in days. NaN on unphysical input (inactive trans-dim slots).
"""
function msini(M_s::Real, K::Real, P::Real, e::Real)
    # NaN (not throw) on unphysical inputs: trans-dim chains carry garbage
    # draws in INACTIVE planet slots (P<0 etc.), and compute_derived
    # broadcasts over the full chain.
    (e < 0 || e >= 1 || !(P > 0) || !(M_s > 0)) && return NaN
    return _msec_min(M_s, K, P, e) * (_MS / _MJ)
end

# Exact minimum companion mass in M_sun (i = 90 deg); NaN on unphysical input.
@inline function _msec_min(M_s::Real, K::Real, P::Real, e::Real)
    (e < 0 || e >= 1 || !(P > 0) || !(M_s > 0)) && return NaN
    return msec_from_K(K, P, e, 1.0, M_s)
end

"""
    planet_mass(M_s, K, P, e, inc_deg) -> M_p [M_Jup]

True mass from RV + inclination (degrees): the exact mass function solved at
`sin i` with [`msec_from_K`](@ref), so `planet_mass(...) ≥ msini(...)` and the
two agree with the model's `planet_M_sec`. No `M_p << M_s` approximation.
"""
function planet_mass(M_s::Real, K::Real, P::Real, e::Real, inc_deg::Real)
    (e < 0 || e >= 1 || !(P > 0) || !(M_s > 0)) && return NaN
    return msec_from_K(K, P, e, sind(inc_deg), M_s) * (_MS / _MJ)
end

"""
    stellar_mass_from_density(rho_s, R_s) -> M_s [M_sun]

Stellar mass from density (g/cm³) and radius (R_sun).
"""
function stellar_mass_from_density(rho_s::Real, R_s::Real)
    vol = 4π / 3 * (R_s * _RS)^3
    return rho_s * vol / _MS
end

# =====================================================================
# Radius and geometry
# =====================================================================

"""
    planet_radius(R_s, rr) -> R_p [R_Jup]

Planet radius from stellar radius (R_sun) and radius ratio.
"""
planet_radius(R_s::Real, rr::Real) = rr * R_s * _RS / _RJ

"""
    planet_radius_earth(R_s, rr) -> R_p [R_Earth]

Planet radius in Earth radii.
"""
planet_radius_earth(R_s::Real, rr::Real) = rr * R_s * _RS / _RE

"""
    inclination_deg(b, a_Rs, e = 0, sinw = 0) -> i [degrees]

Orbital inclination from impact parameter and a/R*, as the likelihood has it
(`planet_geometry`): cos i = b (1 + e sin ω) / ((a/R*) (1 − e²)), clamped to
[-1, 1], so a draw with b beyond what a/R* allows reads i = 0 instead of
throwing.
"""
inclination_deg(b::Real, a_Rs::Real, e::Real = 0, sinw::Real = 0) =
    acosd(clamp(b * (1 + e * sinw) / (a_Rs * (1 - e^2)), -1, 1))

"""
    semimajor_axis_au(P, M_s, M_p = 0) -> a [AU]

Semi-major axis of the relative orbit from Kepler's third law with the TOTAL
mass, `a³ = G (M_s + M_p) P² / 4π²`. P in days, M_s and M_p in solar masses.
`M_p` defaults to 0, the test-particle limit; the derived table always passes
the companion mass (the true mass where an inclination exists, else the exact
minimum mass), so it carries no `M_p << M_s` approximation.
"""
function semimajor_axis_au(P::Real, M_s::Real, M_p::Real = 0.0)
    # Same inactive-slot guard as msini — cbrt would silently return a
    # negative semi-major axis instead of throwing.
    (!(P > 0) || !(M_s > 0) || isnan(M_p)) && return NaN
    P_s = P * _DS
    a_cm = cbrt(GM_SUN_CGS * (M_s + M_p) * P_s^2 / (4π^2))
    return a_cm / AU_CM
end

"""
    semimajor_axis_from_rho(rho_s, P, R_s, q = 0) -> a [AU]

Semi-major axis from stellar density, period, and stellar radius.
rho_s in SOLAR units (ρ/ρ_sun, ρ_sun = `RHO_SUN_CGS` ≈ 1.4098 g/cm³) — same convention as
`rho_s_to_a_Rs`, which this delegates to. P in days, R_s in solar radii.
`q = M_p/M_s` puts the companion in Kepler III (`M_s + M_p`); the default 0 is
what a transit alone can give (it measures `ρ★(1+q)`).

Note the asymmetry with the reported derived quantity `rho_star_transit`,
which is in g/cm³: feeding a g/cm³ value in here inflates a/R★ by
1.4098^(1/3) ≈ 1.12.
"""
function semimajor_axis_from_rho(rho_s::Real, P::Real, R_s::Real, q::Real = 0)
    a_Rs = rho_s_to_a_Rs(rho_s, P, q)
    return a_Rs * R_s * _RS / AU_CM
end

# =====================================================================
# Density
# =====================================================================

"""
    planet_density(M_p_jup, R_p_jup) -> ρ_p [g/cm³]

Planet bulk density from mass (M_Jup) and radius (R_Jup).
"""
function planet_density(M_p_jup::Real, R_p_jup::Real)
    M_g = M_p_jup * _MJ
    R_cm = R_p_jup * _RJ
    return M_g / (4π / 3 * R_cm^3)
end

"""
    planet_density_earth(M_p_earth, R_p_earth) -> ρ_p [g/cm³]

Planet bulk density from mass (M_Earth) and radius (R_Earth).
"""
function planet_density_earth(M_p_earth::Real, R_p_earth::Real)
    M_g = M_p_earth * _ME
    R_cm = R_p_earth * _RE
    return M_g / (4π / 3 * R_cm^3)
end

# =====================================================================
# Temperature and insolation
# =====================================================================

"""
    equilibrium_temperature(T_eff, a_Rs; Ab=0.0) -> T_eq [K]

Planetary equilibrium temperature. a_Rs = a/R* (dimensionless).
Ab = Bond albedo (default 0, black body).
"""
function equilibrium_temperature(T_eff::Real, a_Rs::Real; Ab::Real=0.0)
    return T_eff * sqrt(1 / (2 * a_Rs)) * (1 - Ab)^(1/4)
end

"""
    incident_flux(T_eff, a_Rs) -> S [W/m²]

Incident stellar flux at the planet's orbit. a_Rs = a/R*.
Uses Stefan-Boltzmann: S = σ T⁴ / (a/R*)².
"""
function incident_flux(T_eff::Real, a_Rs::Real)
    return _SB * T_eff^4 / a_Rs^2 * 1e-3  # erg/s/cm² → W/m²
end

"""
    incident_flux_earth(L_s, a_au) -> S [S_Earth]

Insolation in Earth units. L_s in solar luminosities, a in AU.
"""
incident_flux_earth(L_s::Real, a_au::Real) = L_s / a_au^2

# =====================================================================
# Transmission/Emission Spectroscopy Metrics
# =====================================================================

"""
    tsm(R_p_earth, M_p_earth, R_s, T_eq, J_mag) -> TSM

Transmission Spectroscopy Metric (Kempton+ 2018, PASP, 130, 114401).
Scale factor depends on R_p range (Table 1); the 1.15 factor is extended
above 10 Earth radii. `T_eq` must use zero albedo and full redistribution.
"""
function tsm(R_p_earth::Real, M_p_earth::Real, R_s::Real,
             T_eq::Real, J_mag::Real)
    # Scale factors from Kempton+ 2018 Table 1
    if R_p_earth < 1.5
        sf = 0.190
    elseif R_p_earth < 2.75
        sf = 1.26
    elseif R_p_earth < 4.0
        sf = 1.28
    else
        sf = 1.15
    end
    return sf * R_p_earth^3 * T_eq / (M_p_earth * R_s^2) * 10^(-J_mag / 5)
end

"""
    esm(T_day, T_eff, R_p_jup, R_s, K_mag; epsilon=1.0) -> ESM

Emission Spectroscopy Metric (Kempton+ 2018).
Supply T_day = 1.10 times the zero-albedo, full-redistribution T_eq (K).
"""
function esm(T_day::Real, T_eff::Real, R_p_jup::Real, R_s::Real,
             K_mag::Real; epsilon::Real=1.0)
    # The wavelength-dependent prefactor cancels. Exact SI constants and
    # expm1 retain precision in the Rayleigh-Jeans limit.
    hc_over_lambda_k = 6.62607015e-34 * 299792458 / (7.5e-6 * 1.380649e-23)
    planck_ratio = expm1(hc_over_lambda_k / T_eff) / expm1(hc_over_lambda_k / T_day)
    R_p_cm = R_p_jup * _RJ
    R_s_cm = R_s * _RS
    return 4.29e6 * epsilon * planck_ratio * (R_p_cm / R_s_cm)^2 *
           10^(-K_mag / 5)
end

function _spectroscopy_metrics!(derived, rs, teff, J_mag, K_mag)
    (teff === nothing || rs === nothing || !haskey(derived, "a_Rs") ||
     !haskey(derived, "radius_jup") || (J_mag === nothing && K_mag === nothing)) && return derived
    # Kempton's temperature is independent of the albedo used for the
    # separately reported Teq. Recompute per draw, preserving stellar errors.
    teq0 = equilibrium_temperature.(teff, derived["a_Rs"]; Ab=0.0)
    if J_mag !== nothing && haskey(derived, "radius_earth") && haskey(derived, "mass_earth")
        derived["TSM"] = tsm.(derived["radius_earth"], derived["mass_earth"], rs, teq0, J_mag)
    end
    if K_mag !== nothing && haskey(derived, "radius_jup")
        derived["ESM"] = esm.(1.10 .* teq0, teff, derived["radius_jup"], rs, K_mag)
    end
    return derived
end

# =====================================================================
# AMD Stability (Laskar & Petit 2017)
# =====================================================================

"""
    is_amd_stable(periods, masses_jup, eccentricities, M_s) -> Bool

Check Hill stability under the AMD framework for a multi-planet system.
Planets must be sorted by period. Masses are Msini (RV) or true mass.
"""
function is_amd_stable(periods, masses_jup, eccentricities, M_s::Real)
    n = length(periods)
    n >= 2 || return true
    for k in 1:(n - 1)
        m1 = masses_jup[k]
        m2 = masses_jup[k + 1]
        # Kepler III with the total mass M_s + m of each planet.
        a1 = semimajor_axis_au(periods[k], M_s, m1 * (_MJ / _MS))
        a2 = semimajor_axis_au(periods[k + 1], M_s, m2 * (_MJ / _MS))
        alpha = a1 / a2
        gamma = m1 / m2
        eps = (m1 + m2) * _MJ / (M_s * _MS)
        e1 = eccentricities[k]
        e2 = eccentricities[k + 1]

        # AMD criterion (Laskar & Petit 2017 eq. 29)
        amd_val = gamma * sqrt(alpha) * (1 - sqrt(1 - e1^2)) +
                  (1 - sqrt(1 - e2^2))

        # Hill criterion (Petit, Laskar & Boué 2018 eq. 30)
        gp1 = 1 + gamma
        hill = gamma * sqrt(alpha) + 1 -
               gp1^1.5 * sqrt(alpha / (gamma + alpha) *
                              (1 + 3^(4/3) * eps^(2/3) * gamma / gp1^2))

        if amd_val >= hill
            return false
        end
    end
    return true
end

# =====================================================================
# Gladman Hill Stability (Gladman 1993 / Marchal 1982)
# As implemented in EMPEROR I (Peña+ 2025, Eq. 13)
# =====================================================================

"""
    is_gladman_stable(periods, masses_jup, eccentricities, M_s) -> Bool

Check Hill stability using the Gladman 1993 / Marchal 1982 criterion
(as in EMPEROR I, Peña+ 2025, Eq. 13).

Planets must be sorted by period. Masses are Msini (RV) or true mass.

Key differences from AMD-Hill:
  - γⱼ = √(1 - eⱼ)      (NOT √(1 - eⱼ²))
  - δ = √(a₂/a₁)         (NOT a₂/a₁)
  - Angular momentum term is a SUM (not difference)
"""
function is_gladman_stable(periods, masses_jup, eccentricities, M_s::Real)
    n = length(periods)
    n >= 2 || return true

    # Masses and semi-major axes (already sorted by period)
    sma = [semimajor_axis_au(periods[k], M_s, masses_jup[k] * (_MJ / _MS)) for k in 1:n]
    for k in 1:n
        (sma[k] <= 0 || masses_jup[k] <= 0) && return false
    end

    # Total mass in Jupiter masses (star + all planets)
    M_s_mjup = M_s * _MS / _MJ
    M_total = M_s_mjup + sum(masses_jup)
    mu = masses_jup ./ M_total

    # gamma_j = sqrt(1 - e_j) — NOT sqrt(1 - e_j^2)
    gamma = sqrt.(1.0 .- eccentricities)

    for k in 1:(n - 1)
        alpha = mu[k] + mu[k + 1]
        delta = sqrt(sma[k + 1] / sma[k])

        lhs = alpha^(-3) *
              (mu[k] + mu[k + 1] / delta^2) *
              (mu[k] * gamma[k] + mu[k + 1] * gamma[k + 1] * delta)^2
        rhs = 1.0 + (3.0 / alpha)^(4/3) * mu[k] * mu[k + 1]

        if lhs <= rhs
            return false
        end
    end
    return true
end

# =====================================================================
# Unified stability dispatcher (for use in likelihood hot path)
# =====================================================================

# =====================================================================
# Near-MMR detection and non-crossing orbit constraint
# =====================================================================

# Low-order MMR period ratios to check (outer/inner).
# Tolerance in fractional period ratio — 5% covers libration widths
# for giant planets (Deck+ 2013).
const MMR_RATIOS = (2//1, 3//2, 4//3, 5//3, 5//4, 3//1)
const MMR_TOLERANCE = 0.05

"""
    _is_near_mmr(P_inner, P_outer) -> Bool

Check if a planet pair is near a low-order mean-motion resonance.
"""
function _is_near_mmr(P_inner::Real, P_outer::Real)
    ratio = P_outer / P_inner
    for r in MMR_RATIOS
        if abs(ratio - Float64(r)) / Float64(r) < MMR_TOLERANCE
            return true
        end
    end
    return false
end

"""
    _orbits_non_crossing(a1, e1, a2, e2) -> Bool

Check that two orbits don't cross: apoapsis of inner < periapsis of outer.
"""
function _orbits_non_crossing(a1::Real, e1::Real, a2::Real, e2::Real)
    return a1 * (1 + e1) < a2 * (1 - e2)
end

"""
    check_stability(Ps, Ks, es, M_s, mode) -> Bool

Check orbital stability from RV observables. Computes the exact minimum masses
(`msini`, from the full mass function) and the semi-major axes from Kepler III
with `M_s + M_p` (the minimum mass, as no inclination is available here) internally,
sorts by period, and dispatches to the selected criterion.

For planet pairs near low-order mean-motion resonances (2:1, 3:2, 4:3,
5:3, 5:4, 3:1), the AMD/Gladman criterion is skipped and replaced with
a non-crossing orbit constraint. This avoids rejecting resonance-
protected configurations like GJ 876 b+c (Deck+ 2013).

# Arguments
- `Ps`   : orbital periods (days)
- `Ks`   : RV semi-amplitudes (m/s)
- `es`   : eccentricities
- `M_s`  : stellar mass (M_sun)
- `mode` : `:amd` or `:gladman`

`:mardling_aarseth` cannot be evaluated from RV observables alone and is
refused here. Configure that prior on `Params` to use sampled true masses,
inclinations and nodes at the likelihood gate.

Returns `true` if stable (or if n < 2).
"""
function check_stability(Ps, Ks, es, M_s::Real, mode::Symbol)
    mode === :mardling_aarseth && throw(ArgumentError(
        "mardling_aarseth requires sampled true masses and orbital geometry; " *
        "configure model.stability on the fit instead of the RV-only check_stability API"))
    n = length(Ps)
    n >= 2 || return true

    # Sort by period
    order = sortperm(Ps)
    periods_sorted = Ps[order]
    masses_sorted  = [msini(M_s, Ks[i], Ps[i], es[i]) for i in order]
    ecc_sorted     = es[order]
    sma_sorted     = [semimajor_axis_au(periods_sorted[k], M_s, masses_sorted[k] * (_MJ / _MS))
                      for k in 1:n]

    # Check each adjacent pair
    for k in 1:(n - 1)
        if _is_near_mmr(periods_sorted[k], periods_sorted[k + 1])
            # Near MMR: skip AMD/Gladman, apply non-crossing orbit constraint
            if !_orbits_non_crossing(sma_sorted[k], ecc_sorted[k],
                                      sma_sorted[k + 1], ecc_sorted[k + 1])
                return false
            end
        else
            # Non-resonant: apply full stability criterion to this pair
            pair_P = [periods_sorted[k], periods_sorted[k + 1]]
            pair_m = [masses_sorted[k], masses_sorted[k + 1]]
            pair_e = [ecc_sorted[k], ecc_sorted[k + 1]]
            if mode === :amd
                is_amd_stable(pair_P, pair_m, pair_e, M_s) || return false
            elseif mode === :gladman
                is_gladman_stable(pair_P, pair_m, pair_e, M_s) || return false
            end
        end
    end
    return true
end

"""
    check_stability(Ps, Ks, es, M_s, mode, order_buf, masses_buf, sma_buf) -> Bool

Workspace-aware stability check that reuses pre-allocated buffers
instead of allocating sortperm/masses/sma arrays. Functionally
identical to the allocating method.
"""
function check_stability(Ps, Ks, es, M_s::Real, mode::Symbol,
                         order_buf::AbstractVector{Int},
                         masses_buf::AbstractVector{Float64},
                         sma_buf::AbstractVector{Float64})
    mode === :mardling_aarseth && throw(ArgumentError(
        "mardling_aarseth requires sampled true masses and orbital geometry; " *
        "configure model.stability on the fit instead of the RV-only check_stability API"))
    n = length(Ps)
    n >= 2 || return true

    # Fill order buffer and sort in-place
    @inbounds for i in 1:n
        order_buf[i] = i
    end
    sort!(@view(order_buf[1:n]); by=i -> Ps[i])

    # Fill masses and sma using sorted order
    @inbounds for k in 1:n
        i = order_buf[k]
        masses_buf[k] = msini(M_s, Ks[i], Ps[i], es[i])
        sma_buf[k] = semimajor_axis_au(Ps[i], M_s, masses_buf[k] * (_MJ / _MS))
    end

    # Check each adjacent pair
    for k in 1:(n - 1)
        P_k   = Ps[order_buf[k]]
        P_k1  = Ps[order_buf[k + 1]]
        ecc_k = es[order_buf[k]]
        ecc_k1 = es[order_buf[k + 1]]

        if _is_near_mmr(P_k, P_k1)
            if !_orbits_non_crossing(sma_buf[k], ecc_k,
                                      sma_buf[k + 1], ecc_k1)
                return false
            end
        else
            pair_P = [P_k, P_k1]
            pair_m = [masses_buf[k], masses_buf[k + 1]]
            pair_e = [ecc_k, ecc_k1]
            if mode === :amd
                is_amd_stable(pair_P, pair_m, pair_e, M_s) || return false
            elseif mode === :gladman
                is_gladman_stable(pair_P, pair_m, pair_e, M_s) || return false
            end
        end
    end
    return true
end

# =====================================================================
# Convenience: compute all derived params from chains
# =====================================================================

"""
    DerivedParams

Container for derived physical parameters of one planet.
"""
struct DerivedParams
    name::String
    values::Dict{String, Vector{Float64}}
end

# Angle draws in radians -> degrees, relabelled into the one-period window whose
# seam sits in the emptiest arc of the `active` draws, median in
# [lo_ref, lo_ref + 360). See `circular_contiguous` (src/circular.jl).
_contiguous_deg(x_rad, active, lo_ref = -180.0) =
    circular_contiguous(rad2deg.(x_rad); period = 360.0, lo_ref = lo_ref,
                        mask = active)

# Per-draw evaluation of the model's own accessors on a chain.
#
# Quantities that are not chain columns under some parametrizations (K under
# :a_driven / :M_sec_driven, the companion mass under :K_driven) are read off
# the same `planet_*` accessors the likelihood uses, so every parametrization
# is consistent with the fit. ONE `Theta{Float64}` is reused for the whole walk:
# fixed parameters already sit at their fixed values in a fresh Theta, and only
# the unfrozen slots the accessors read are overwritten per draw (planet k's
# own `*_k<k>` names, plus M_pri, plx, a sampled global stellar density `rho_s` (`use_rho_s`, which a
# transiting planet's a/R★, inclination and so its mass read) and the anchor's density coordinates).
# A draw that throws, or whose value is not finite, comes back NaN (an inactive
# trans-dim slot holds junk).
# `f(theta)` must return an `NTuple{N, Float64}`; nothing is allocated per draw.
function _per_draw(f::F, chains, params::Params, k::Int, ::Val{N}) where {F, N}
    layout = params.layout
    chain_syms = Set(names(chains, :parameters))
    suffix = "_k$k"
    slots = Int[]
    cols = Vector{Vector{Float64}}()
    # ρ★ under the photo-eccentric reparametrization's :anchor mode is read off
    # the anchor planet's ρ_circ and e-coordinates (src/density.jl).
    shared = density_shared_names(params)
    for nm in layout.unfrozen_names
        (endswith(nm, suffix) || nm == "M_pri" || nm == "plx" || nm == "rho_s" || nm in shared) || continue
        Symbol(nm) in chain_syms || continue
        push!(slots, layout.name_to_idx[nm])
        push!(cols, _draws(chains, Symbol(nm)))
    end
    n = size(chains, 1) * size(chains, 3)
    out = ntuple(_ -> Vector{Float64}(undef, n), Val(N))
    nan = ntuple(_ -> NaN, Val(N))
    theta = Theta{Float64}(params)
    vals = theta.values
    @inbounds for i in 1:n
        for j in eachindex(slots)
            vals[slots[j]] = cols[j][i]
        end
        r = try
            f(theta)
        catch
            nan
        end
        for m in 1:N
            v = r[m]
            out[m][i] = isfinite(v) ? v : NaN
        end
    end
    return out
end

# (K [m/s], a_mas, alpha_star_uas, a [AU], M_sec [M_sun]) of planet k for one
# draw. The caller asks only for what applies to the block; the rest is NaN, so
# the closure stays type-stable.
function _k_and_angular(want_K::Bool, want_ang::Bool, k::Int)
    return function (theta)
        K = want_K ? Float64(planet_K(theta, k)) : NaN
        if want_ang
            a = planet_a(theta, k)
            ms = planet_M_sec(theta, k)
            mp = astrom_M_pri(theta)
            plx = astrom_plx(theta)
            a_mas = a * plx
            alpha = a * ms / (mp + ms) * plx * 1000
            return (K, Float64(a_mas), Float64(alpha), Float64(a), Float64(ms))
        end
        return (K, NaN, NaN, NaN, NaN)
    end
end

# (beta_G, dG [mag], alpha_phot [mas]) of planet k for one draw: the companion's
# light fraction in G under the model's `companion_light` (`companion_beta`, the
# likelihood's own), the magnitude difference behind it, and the semi-major
# axis of the PHOTOCENTRE orbit, a ϖ (B − β), the angle comparable with the a0
# of Gaia and Hipparcos.
function _photocentre(k::Int)
    return function (theta)
        a = planet_a(theta, k)
        ms = planet_M_sec(theta, k)
        mp = astrom_M_pri(theta)
        plx = astrom_plx(theta)
        β = companion_beta(theta, k, mp, ms)
        dG = companion_dG(theta, k, mp, ms)
        return (Float64(β), Float64(dG), Float64(a * plx * (ms / (mp + ms) - β)))
    end
end

# Sky separation [mas] of planet k's companion relative to its host at
# `t_sep`, for one draw (a one-element tuple for `_per_draw`).
function _companion_separation(k::Int, t_ref::Float64, t_sep::Float64)
    return function (theta)
        orb, _ = _planet_orbit(theta, k, astrom_M_pri(theta), astrom_plx(theta), t_ref)
        dra, ddec = relastrom_offset(orb, t_sep)
        return (Float64(hypot(dra, ddec)),)
    end
end

"""
    compute_derived(chains, params; M_s=nothing, R_s=nothing,
                     T_eff=nothing, J_mag=nothing, K_mag=nothing, Ab=0.0,
                     t_ref=nothing)

Compute all derived parameters from posterior chains.
Returns a vector of `DerivedParams`, one per planet.

Beyond the physical quantities (`ecc`, `omega_deg`, `a_au`, `msini_*`, `mass_*`,
radii, temperatures, transit observables) a planet reports:

- `P_days` when its period is not sampled (`:a_driven`, where it follows from
  Kepler's third law with the per-draw masses). A sampled `P_kN` is a fitted
  parameter and is not repeated.
- `K` (m/s) when the RV semi-amplitude is derived from the mass
  (`:a_driven`, `:M_sec_driven`), through `planet_K`. Under `:K_driven` it is the
  fitted `K_kN` and is not added. It lives in the derived table only, so the
  `K_kN` label of the derived and the fitted tables never meet.
- under the transit-phase anchor (`time = :phic`, the default), the orbital
  epochs the other anchors sample, per draw: `Tc` and `Tp` (BJD, each one
  contiguous copy, every draw through its own P, e and ω), and `Mo_deg`, the
  mean anomaly at `t_ref` (the data's `data.t_ref`, the epoch the `:Mo` anchor
  uses) in degrees, median in [0, 360) like a sampled `Mo_k` on U(0, 2π).
  `Mo_deg` needs `t_ref` and is left out without it. The other anchors report
  the epochs they do not sample the same way: `time = :Tc` gives `Tp` and
  `Mo_deg`, `:Tp` gives `Tc` and `Mo_deg`, `:Mo` gives `Tp` and `Tc` (with
  `t_ref`, the epoch Mo is measured at). The sampled anchor is not repeated.
- `Tsec` (BJD) for a transiting planet: the secondary conjunction after `Tc`
  (true anomaly 3π/2 − ω; the occultation's mid-time at i = 90°).
- `g_p` (m/s²), the planet's surface gravity G·M_p/R_p², wherever its mass and
  radius are; `mass_ratio` (M_p/M★) where the transit geometry determined it;
  `p_transit`, the geometric transit probability (R★/a)(1 + e sin ω)/(1 − e²),
  for a planet with no transit in the model and a known a/R★.
- for an astrometric planet, `mass_jup`/`mass_earth` from the model's own mass
  whether or not it has RVs, and (without a transit) `a_Rs` from its `a_au`.
- for an SB2 binary, besides `mass_ratio_q`, `M_A_sini3`, `M_B_sini3` (and
  `M_A`, `M_B`, `inc_deg` with astrometry): `omega_deg`, the projected relative
  semi-major axis `a_sini_au` = (K_A + K_B) P √(1 − e²)/2π, and `a_au` with the
  inclination.
- `omega_deg` is the star's argument of periastron (the RV convention, as in
  orvara and Exo-Striker); the companion's is ω + 180° and is not reported.
- `sep_mas` (mas): the companion's sky separation at `separation_epoch` (same
  time system as the data; default `t_ref`, the data's reference epoch), for
  planets whose block carries astrometry. Evaluated with the relative-astrometry
  model's own orbit.
- `a_mas` (mas) and `alpha_star_uas` (μas) for planets whose block carries
  absolute astrometry: the relative orbit's semi-major axis as an angle,
  `a·ϖ`, and the host's reflex orbit, `a·ϖ·M_sec/(M_pri+M_sec)`, the
  astrometric signature. Evaluated per draw with `planet_a`, `planet_M_sec`
  (which inverts the mass function under `:K_driven`), `astrom_M_pri` and
  `astrom_plx`, so all parametrizations agree with the likelihood.
- `alpha_rel` and `alpha_star` (mas) for the same planets: the relative orbit
  `a·ϖ` (= `a_mas`) and the host star's reflex orbit `a·ϖ·M_sec/(M_pri+M_sec)`
  (= `alpha_star_uas`/1000). `alpha_star` is the STAR's orbit, the quantity
  comparable with the a0 of Gaia and Hipparcos for a dark companion, not the
  photocentre's.
- `a_star_sini` (AU) = K P √(1 − e²)/2π and, when the model has a parallax,
  `alpha_star_sini` (mas) = `a_star_sini`·ϖ, for an RV planet without
  astrometry (no inclination). Left out without a parallax.

Stellar parameters (M_s, R_s, T_eff) can be scalars or distributions
(vectors of samples matching the chain length).
`planets` limits the work to those planet slots (all by default): at millions
of draws each slot holds some 25 vectors the length of the chain, so a caller
that only summarises them can take one slot at a time.

The angles `omega_deg` and `lambda_deg` come back as ONE contiguous interval
per planet (seam in the emptiest arc), so they may run past the ends of their
window; `lambda_abs_deg` is folded into [0, 180] and never does. The median
sits in [-180, 180), except for an angle that is itself a sampled circular
parameter (`w_k` under `:ew`, `lambda_k`): that one keeps the prior window the
user wrote, as the fitted table does.
"""
function compute_derived(chains, params::Params;
                          M_s = nothing, R_s = nothing,
                          T_eff = nothing, J_mag = nothing,
                          K_mag = nothing, Ab = 0.0,
                          planets = 1:params.config.max_kplanet,
                          t_ref = nothing, separation_epoch = nothing)
    config = params.config
    parametrization = config.parametrization
    # `chains` may be 2-D (n_iter, n_param) for legacy samplers or 3-D
    # (n_iter, n_param, n_chain) for pt_emcee's per-walker reshape.
    # `_draws(chains, sym)` always flattens across every chain
    # dimension, so n_samples must match that length — not size(_, 1). (Read
    # off the shape: copying a column to measure it cost a column.)
    n_samples = size(chains, 1) * size(chains, 3)
    results = DerivedParams[]

    # Broadcast stellar params to sample arrays
    _to_vec(x::Nothing, n) = nothing
    _to_vec(x::Real, n) = fill(Float64(x), n)
    _to_vec(x::AbstractVector, n) = Float64.(x)

    ms = _to_vec(M_s, n_samples)
    rs = _to_vec(R_s, n_samples)
    teff = _to_vec(T_eff, n_samples)

    # Physical limb-darkening (u1, u2) per PHOTOMETRIC LD group, mapped from
    # the sampled Kipping (q1, q2) via the SAME kipping_q_to_u the likelihood
    # uses.  These are per-INSTRUMENT (LD group), NOT per-planet, but the only
    # structural carrier here is the per-planet `derived` dict, so the same
    # u1_<label>/u2_<label> vectors are injected into each transiting planet's
    # dict below (identical values; harmless, dimensionless).
    chain_param_syms = Set(names(chains, :parameters))
    ld_u = Dict{String, Vector{Float64}}()   # "u1_<label>"/"u2_<label>" → draws
    for sym in chain_param_syms
        ssym = String(sym)
        startswith(ssym, "q1_") || continue
        label = ssym[4:end]                  # strip "q1_"
        q2sym = Symbol("q2_" * label)
        q2sym in chain_param_syms || continue
        q1v = _draws(chains, sym)
        q2v = _draws(chains, q2sym)
        uu = kipping_q_to_u.(q1v, q2v)        # Vector of (u1, u2) tuples
        ld_u["u1_" * label] = first.(uu)
        ld_u["u2_" * label] = last.(uu)
    end

    # The data measure the stellar spin axis but not its sense (gravity
    # darkening alone): ψ is folded to the axis angle below.
    spin_axis_only = spin_flip(params) !== nothing

    # Where a derived angle's degrees window starts. One that IS a sampled
    # circular parameter takes the user's own window, like the fitted table:
    # U(0, 2π) reads ~350°, not ~-10°. An atan-derived ω (sesinw/secosw,
    # esinw/ecosw) has no window of its own and is reported in [-180, 180).
    circ = circular_names(params)
    _circ_ref(name) = circular_ref_lo(params,
        findfirst(==(name), params.layout.unfrozen_names))
    _deg_lo_ref(name) = name in circ && Symbol(name) in chain_param_syms ?
                        rad2deg(_circ_ref(name)) : -180.0

    for k in planets
        block = params.layout.planet_blocks[k]
        derived = Dict{String, Vector{Float64}}()

        chain_syms = Set(names(chains, :parameters))

        # --- SB2 binary: mass ratio, minimum masses, absolute masses ---
        # From the two amplitudes:  q = M_B/M_A = K_A/K_B;
        #   M_A sin³i = F·(K_A+K_B)²·K_B·P·(1−e²)^1.5   (M_sun)
        #   M_B sin³i = F·(K_A+K_B)²·K_A·P·(1−e²)^1.5
        # with F = _F_M_FACTOR (= 1/(2πG) in Nereus units). Absolute masses
        # follow when the binary has astrometry (inc sampled). Post-hoc from
        # the chains — never sampled.
        if block isa SB2Block
            draws(nm) = Symbol(nm) in chain_syms ?
                        _draws(chains, Symbol(nm)) :
                        fill(get_param(Theta{Float64}(params), nm), n_samples)
            KA = draws("K_A_k$k"); KB = draws("K_B_k$k"); Pv = draws("P_k$k")
            ev, wv = if parametrization.ew === :sesinw
                se = draws("sesinw_k$k"); sc = draws("secosw_k$k")
                se.^2 .+ sc.^2, atan.(se, sc)
            elseif parametrization.ew === :esinw
                es = draws("esinw_k$k"); ec = draws("ecosw_k$k")
                sqrt.(es.^2 .+ ec.^2), atan.(es, ec)
            else
                draws("ecc_k$k"), draws("w_k$k")
            end
            omE = max.(1 .- ev.^2, 0.0).^(3/2)
            Ksum = KA .+ KB
            MA_sini3 = _F_M_FACTOR .* Ksum.^2 .* KB .* Pv .* omE
            MB_sini3 = _F_M_FACTOR .* Ksum.^2 .* KA .* Pv .* omE
            derived["mass_ratio_q"] = KA ./ KB           # q = M_B/M_A
            derived["M_A_sini3"]    = MA_sini3           # M_sun (minimum)
            derived["M_B_sini3"]    = MB_sini3
            derived["P_days"]       = Pv
            derived["ecc"]          = ev
            # ω of the primary's orbit, one contiguous interval like a planet's
            sb_active = (s = Symbol("planet_active_$k"); s in chain_syms ?
                         _draws(chains, s) .> 0.5 : nothing)
            derived["omega_deg"] = _contiguous_deg(wv, sb_active, _deg_lo_ref("w_k$k"))
            # Projected relative semi-major axis, a sin i = (K_A + K_B) P √(1−e²)/2π
            asini = Ksum .* (Pv .* _DS) .* sqrt.(max.(1 .- ev.^2, 0.0)) ./ (2π) ./ AU_M
            derived["a_sini_au"] = asini
            if Symbol("inc_k$k") in chain_syms           # astrometric SB2 → absolute
                inc = fold_inclination.(_draws(chains, Symbol("inc_k$k")))
                # (folded: a cyclic inclination; src/circular.jl)
                s3  = max.(sin.(inc), 1e-6).^3
                derived["M_A"]     = MA_sini3 ./ s3
                derived["M_B"]     = MB_sini3 ./ s3
                derived["inc_deg"] = rad2deg.(inc)
                derived["a_au"]    = asini ./ max.(sin.(inc), 1e-6)
            end
            push!(results, DerivedParams("binary_$k", derived))
            continue
        end
        # Period (days). Under :a_driven (orvara-style) the orbital slot is a_k
        # (AU) and there is no P_k — derive the period from Kepler's 3rd law,
        # P_yr² = a³ / (M_pri + M_sec).
        # A parameter held FIXED (FixedPrior) is not a chain column: its draws
        # are its value, repeated. An obliquity fit fixes P, b and a/R★ routinely.
        _col(nm) = Symbol(nm) in chain_syms ? _draws(chains, Symbol(nm)) :
                   fill(Float64(get_param(Theta{Float64}(params), nm)), n_samples)
        if Symbol("P_k$k") in chain_syms ||
           haskey(params.layout.name_to_idx, "P_k$k")
            P = _col("P_k$k")
        else
            a_au_s = _draws(chains, Symbol("a_k$k"))
            msec_s = Symbol("M_sec_k$k") in chain_syms ?
                     _draws(chains, Symbol("M_sec_k$k")) : zeros(length(a_au_s))
            mpri_s = :M_pri in chain_syms ? _draws(chains, :M_pri) :
                     fill(isnan(config.M_s) ? 1.0 : Float64(config.M_s), length(a_au_s))
            P = sqrt.(a_au_s .^ 3 ./ max.(mpri_s .+ msec_s, 1e-6)) .* KEPLER_YEAR_DAYS
            # P is derived here, never sampled: report it (days).
            derived["P_days"] = P
        end

        # Draws where planet k exists. Only these vote on where the seam of a
        # derived angle goes: an inactive slot's ω/λ is stale junk.
        pa_sym = Symbol("planet_active_$k")
        active = pa_sym in chain_syms ? _draws(chains, pa_sym) .> 0.5 : nothing

        # Eccentricity + omega (derived from parametrization)
        # Handle frozen eccentricity params (not in chains)
        if parametrization.ew === :sesinw
            se_sym = Symbol("sesinw_k$k")
            sc_sym = Symbol("secosw_k$k")
            se = se_sym in chain_syms ? _draws(chains, se_sym) :
                 fill(get_param(Theta{Float64}(params), "sesinw_k$k"), n_samples)
            sc = sc_sym in chain_syms ? _draws(chains, sc_sym) :
                 fill(get_param(Theta{Float64}(params), "secosw_k$k"), n_samples)
            e = se.^2 .+ sc.^2
            w = atan.(se, sc)
        elseif parametrization.ew === :esinw
            es_sym = Symbol("esinw_k$k")
            ec_sym = Symbol("ecosw_k$k")
            es = es_sym in chain_syms ? _draws(chains, es_sym) :
                 fill(get_param(Theta{Float64}(params), "esinw_k$k"), n_samples)
            ec = ec_sym in chain_syms ? _draws(chains, ec_sym) :
                 fill(get_param(Theta{Float64}(params), "ecosw_k$k"), n_samples)
            e = sqrt.(es.^2 .+ ec.^2)
            w = atan.(es, ec)
        else
            e_sym = Symbol("ecc_k$k")
            w_sym = Symbol("w_k$k")
            e = e_sym in chain_syms ? _draws(chains, e_sym) :
                fill(get_param(Theta{Float64}(params), "ecc_k$k"), n_samples)
            w = w_sym in chain_syms ? _draws(chains, w_sym) :
                fill(get_param(Theta{Float64}(params), "w_k$k"), n_samples)
        end
        derived["ecc"] = e
        # atan puts ω in (-180, 180], so an ω near ±180 came back as two lobes
        # at opposite ends of the range -- the split the sampled Mo had at 0/2π
        # -- and its median and quantiles were meaningless. Under :ew the chain
        # ω may also sit in a window the samplers moved (src/circular.jl).
        # Relabel into one interval at the source, so the science tables, the
        # summary and reporting all read the same contiguous draws. `w` itself
        # stays in radians for the transit durations below (sin ω is periodic).
        derived["omega_deg"] = _contiguous_deg(w, active, _deg_lo_ref("w_k$k"))

        # Under :phic the sampled anchor is the transit phase at t_ref_c, and the
        # epochs the other anchors sample are reported instead. Each draw maps
        # through its own P, so Tc carries its covariance with P exactly. The
        # phase is made contiguous first, so every draw lands in the same copy
        # of the orbit.
        # The other anchors report the same epochs: under :Tc the periastron
        # time and Mo, under :Tp the transit time and Mo, under :Mo (which needs
        # the data's t_ref) both times. The sampled anchor is never repeated.
        # M_c, the mean anomaly of the conjunction, is made contiguous for the
        # same reason in every branch: at low e, where ω is free, it covers the
        # circle, and read in (−π, π] it would put the derived epoch in two
        # copies a period apart. Made contiguous, it is one copy next to the
        # sampled one.
        tanchor = parametrization.time
        Tc_vec = nothing                     # conjunction time, for Tsec below
        _mc_contig(Mc) = circular_contiguous(Mc; period = 2π, lo_ref = -π,
                                             mask = active)
        if tanchor === :phic || tanchor === :Tc
            if tanchor === :phic
                nm = "phic_k$k"
                ph = _col(nm)
                nm in circ && (ph = circular_contiguous(ph; period = 2π,
                                                        lo_ref = _circ_ref(nm),
                                                        mask = active))
                Tc = phic_to_tc.(ph, P, parametrization.t_ref_c)
                derived["Tc"] = Tc
            else
                Tc = _col("Tc_k$k")
            end
            # Tp = Tc − P·M_c/2π (`tc_to_tp`)
            Mc = _mc_contig((Tc .- tc_to_tp.(Tc, P, e, w)) .* (2π) ./ P)
            Tp = Tc .- P .* Mc ./ (2π)
            derived["Tp"] = Tp
            Tc_vec = Tc
        elseif tanchor === :Tp || (tanchor === :Mo && t_ref !== nothing)
            if tanchor === :Tp
                Tp = _col("Tp_k$k")
            else
                nm = "Mo_k$k"
                Mo = _col(nm)
                nm in circ && (Mo = circular_contiguous(Mo; period = 2π,
                                                        lo_ref = _circ_ref(nm),
                                                        mask = active))
                Tp = mo_to_tp.(Mo, P, Float64(t_ref))
                derived["Tp"] = Tp
            end
            # Tc = Tp + P·M_c/2π (`tp_to_tc`)
            Mc = _mc_contig((tp_to_tc.(Tp, P, e, w) .- Tp) .* (2π) ./ P)
            Tc = Tp .+ P .* Mc ./ (2π)
            derived["Tc"] = Tc
            Tc_vec = Tc
        else
            Tp = nothing
        end
        # Mo, the mean anomaly at the data's t_ref, as the :Mo anchor reads it:
        # Tp = t_ref − Mo·P/2π. In the [0, 360) window of its U(0, 2π).
        if tanchor !== :Mo && t_ref !== nothing && Tp !== nothing
            derived["Mo_deg"] = _contiguous_deg(tp_to_mo.(Tp, P, Float64(t_ref)),
                                                active, 0.0)
        end

        # Semi-amplitude (RV planets). Under :a_driven / :M_sec_driven the RV
        # amplitude is DERIVED from the sampled mass, so there is no K_k slot —
        # guard on the chain actually carrying K_k (else msini-from-K is skipped;
        # the companion mass is the fitted M_sec_k directly).
        has_rv = has_K(block) && Symbol("K_k$k") in chain_syms
        if has_rv
            K = _draws(chains, Symbol("K_k$k"))
        end

        # K and the angular size of the orbit, per draw from the model's own
        # accessors. K is reported only when it is derived (not :K_driven, where
        # K_k is the fitted column and the key would only repeat it); the
        # angular quantities need a block that carries astrometry.
        a_model = msec_model = nothing
        want_K = has_K(block) && parametrization.mass !== :K_driven
        want_ang = has_AS(block)
        if want_K || want_ang
            Kd, a_mas, alpha_uas, a_model, msec_model =
                _per_draw(_k_and_angular(want_K, want_ang, k), chains, params, k, Val(5))
            want_K && (derived["K"] = Kd)
            if want_ang
                derived["a_mas"] = a_mas
                derived["alpha_star_uas"] = alpha_uas
                # The same angles in mas under the table's `alpha_*` names:
                # alpha_rel is the relative orbit, alpha_star the host's reflex
                # orbit (a_star = a M_sec/(M_pri+M_sec) times the parallax).
                derived["alpha_rel"] = a_mas
                derived["alpha_star"] = alpha_uas ./ 1000
            end
        end

        # Luminous single-lined companion (`CompanionLight`, not :dark): the
        # light fraction β in G the likelihood used, the magnitude difference
        # ΔG behind it, and the photocentre orbit a ϖ (B − β). Reported only
        # when some draw has β > 0, so planets and brown dwarfs under the
        # default `:ms` add nothing.
        cls = config.companion_light
        if want_ang && !(block isa SB2Block) && k <= length(cls) && cls[k].mode !== :dark
            beta_v, dG_v, aphot_v = _per_draw(_photocentre(k), chains, params, k, Val(3))
            if any(b -> isfinite(b) && b > 0, beta_v)
                derived["beta_G"] = beta_v
                derived["dG"] = dG_v
                derived["alpha_phot"] = aphot_v
            end
        end

        # Without an inclination (RV only) the star's orbit is known projected:
        # a_star sin i = K P sqrt(1 - e^2)/2pi (AU), and times the parallax,
        # when the model has one (sampled or frozen), the angle alpha_star sin i
        # (mas). Skipped without a parallax.
        K_star = has_rv ? K : get(derived, "K", nothing)
        if !want_ang && K_star !== nothing
            asini_star = K_star .* (P .* _DS) .* sqrt.(max.(1 .- e .^ 2, 0.0)) ./
                         (2π) ./ AU_M
            derived["a_star_sini"] = asini_star
            if haskey(params.layout.name_to_idx, "plx")
                plx_vec = :plx in chain_syms ? _draws(chains, :plx) :
                          fill(get_param(Theta{Float64}(params), "plx"), n_samples)
                derived["alpha_star_sini"] = asini_star .* plx_vec
            end
        end

        # Companion separation on the sky at the separation
        # epoch (default: the data's reference epoch `t_ref`), from the SAME
        # orbit and projection the relative-astrometry likelihood uses
        # (`_planet_orbit`, `relastrom_offset`). Needs a block with astrometry
        # (inclination, Ω, parallax); skipped silently otherwise.
        t_sep = separation_epoch === nothing ? t_ref : separation_epoch
        if want_ang && t_sep !== nothing && t_ref !== nothing
            sep_mas, = _per_draw(_companion_separation(k, Float64(t_ref), Float64(t_sep)),
                                chains, params, k, Val(1))
            if any(isfinite, sep_mas)
                derived["sep_mas"] = sep_mas
            end
        end

        # Exact minimum companion mass (M_sun), i = 90 deg, from the exact mass
        # function with this table's per-draw stellar mass (no M_p << M_s).
        msec_min = (has_rv && ms !== nothing) ?
                   _msec_min.(ms, K, P, e) : nothing

        # Transit geometry (b, rr), decoded before a/R★: the companion's mass
        # enters a/R★ and needs sin i, which comes from b.
        has_geom = has_geometry(block)
        b_samp = rr_samp = nothing
        if has_geom
            if parametrization.geom === :b_rr
                b_samp = _col("b_k$k")
                rr_samp = _col("rr_k$k")
            else  # :r1r2
                r1 = _col("r1_k$k")
                r2 = _col("r2_k$k")
                rr_samp = r1 .* (1 .+ r2) ./ 2
                b_samp = r1 .* (1 .- r2) ./ 2
            end
        end

        # Companion mass ratio q = M_p/M_star for the transit's a/R★, the way
        # the likelihood has it (`planet_geometry`): Kepler III with M★ + M_p, and
        # sin i from b, solved together with the exact mass function (K sampled)
        # or taken from the sampled M_sec. M★ is this table's per-draw stellar
        # mass, else the sampled M_pri, else the config's.
        has_msec = Symbol("M_sec_k$k") in chain_syms
        mstar = ms !== nothing ? ms :
                (:M_pri in chain_syms ? _draws(chains, :M_pri) :
                 (isnan(config.M_s) ? nothing :
                  fill(Float64(config.M_s), n_samples)))
        want_q = has_geom && mstar !== nothing && (has_rv || has_msec)
        q_vec = nothing                      # per-draw q when determinable
        # (a/R★ for q = 0, is the value `a_Rs_q0` below; scale = false when a/R★
        # is itself the sampled quantity)
        a_Rs_q0 = nothing
        scale_a = true
        if haskey(params.layout.name_to_idx, "a_Rs_k$k")
            a_Rs_q0 = _col("a_Rs_k$k"); scale_a = false
        elseif haskey(params.layout.name_to_idx, "rho_s")
            a_Rs_q0 = rho_s_to_a_Rs.(_col("rho_s"), P)
        elseif ms !== nothing && rs !== nothing
            a_Rs_q0 = cbrt.(GM_SUN_CGS .* ms .* (P .* _DS) .^ 2 ./ (4π^2)) ./
                      (rs .* R_SUN_CM)
        end
        if want_q && a_Rs_q0 !== nothing
            nq = length(a_Rs_q0)
            q_vec = Vector{Float64}(undef, nq)
            a_new = Vector{Float64}(undef, nq)
            msec_col = has_rv ? nothing : _col("M_sec_k$k")
            @inbounds for j in 1:nq
                if has_rv
                    a_new[j], q_vec[j], _ = coupled_geometry(
                        a_Rs_q0[j], b_samp[j], e[j], sin(w[j]),
                        mass_function(K[j], P[j], e[j]), mstar[j]; scale_a)
                else
                    q_vec[j] = msec_col[j] / mstar[j]
                    a_new[j] = scale_a ? a_Rs_q0[j] * cbrt(1 + q_vec[j]) : a_Rs_q0[j]
                end
            end
        end

        # a/R* and a(AU)
        has_rho = haskey(params.layout.name_to_idx, "rho_s")
        if q_vec !== nothing
            # a/R★ with the companion's mass in Kepler III (M★ + M_p)
            derived["a_Rs"] = a_new
            rs !== nothing && (derived["a_au"] = a_new .* rs .* _RS ./ AU_CM)
        elseif haskey(params.layout.name_to_idx, "a_Rs_k$k")
            # a/R★ sampled directly (`sample_a_Rs`)
            a_Rs_samples = _col("a_Rs_k$k")
            derived["a_Rs"] = a_Rs_samples
            if rs !== nothing
                derived["a_au"] = a_Rs_samples .* rs .* _RS ./ AU_CM
            end
        elseif has_rho
            rho_samples = _col("rho_s")
            a_Rs_samples = rho_s_to_a_Rs.(rho_samples, P)
            derived["a_Rs"] = a_Rs_samples
            if rs !== nothing
                a_au = a_Rs_samples .* rs .* _RS ./ AU_CM
                derived["a_au"] = a_au
            end
        elseif Symbol("a_k$k") in chain_syms
            # :a_driven (orvara-style) — the semi-major axis is sampled directly
            # in AU (the relative orbit, total mass already in Kepler III).
            derived["a_au"] = _draws(chains, Symbol("a_k$k"))
        elseif ms !== nothing
            # Kepler III with the total mass: the exact minimum companion mass
            # when K is known (no inclination in this branch: it comes from
            # a/R*), else the test-particle limit.
            a_au = msec_min === nothing ? semimajor_axis_au.(P, ms) :
                                          semimajor_axis_au.(P, ms, msec_min)
            derived["a_au"] = a_au
            # When `use_rho_s=false`, compute a/R* from a_au and R_s so
            # downstream derived quantities (Teq, S_earth, TSM, ESM)
            # that require a/R* still get filled in.
            if rs !== nothing
                a_Rs_samples = a_au .* AU_CM ./ (rs .* _RS)
                derived["a_Rs"] = a_Rs_samples
            end
        end

        # An astrometric planet's a_au is the model's own `planet_a` (total mass,
        # per draw), so a_au * plx == a_mas exactly. Without a transit its a/R★
        # follows from that a and R★, not from the minimum-mass a above, so
        # T_eq and the insolation read the same orbit as a_au.
        if want_ang
            derived["a_au"] = a_model
            !has_geom && rs !== nothing &&
                (derived["a_Rs"] = a_model .* AU_CM ./ (rs .* _RS))
        end

        # Inclination (transit planets)
        if has_geom
            derived["rr"] = rr_samp
            derived["b"] = b_samp

            if haskey(derived, "a_Rs")
                inc = inclination_deg.(b_samp, derived["a_Rs"], e, sin.(w))
                derived["inc_deg"] = inc
            end
        end

        # Msini (RV planets + stellar mass)
        if has_rv && ms !== nothing
            msi = msec_min .* (_MS / _MJ)         # exact mass function
            derived["msini_jup"] = msi
            derived["msini_earth"] = msi .* (_MJ / _ME)
        end

        # True mass (RV + transit + stellar mass + inclination)
        if has_rv && q_vec !== nothing
            # q is the exact mass ratio at the transit's own sin i (the
            # likelihood's `planet_M_sec`), with the table's stellar mass.
            m_jup = q_vec .* mstar .* (_MS / _MJ)
            derived["mass_jup"] = m_jup
            derived["mass_earth"] = m_jup .* (_MJ / _ME)
        elseif has_rv && has_geom && ms !== nothing && haskey(derived, "inc_deg")
            m_jup = planet_mass.(ms, K, P, e, derived["inc_deg"])
            derived["mass_jup"] = m_jup
            derived["mass_earth"] = m_jup .* (_MJ / _ME)
        end
        # Astrometric planets with a sampled K (:K_driven): the true mass is the
        # model's own `planet_M_sec` (mass function inverted at the sampled
        # inclination), per draw, so it is the likelihood's mass.
        # Astrometry without RVs samples the mass itself (M_sec_k, M_sun), and
        # the table only ever showed it there: the same model mass in M_jup and
        # M_earth, like every other planet.
        if want_ang
            m_jup = msec_model .* (_MS / _MJ)
            derived["mass_jup"] = m_jup
            derived["mass_earth"] = m_jup .* (_MJ / _ME)
        end
        # The companion-to-star mass ratio the transit geometry used (q above).
        q_vec === nothing || (derived["mass_ratio"] = q_vec)

        # Planet radius (transit + stellar radius)
        if has_geom && rs !== nothing
            rp_jup = planet_radius.(rs, rr_samp)
            rp_earth = planet_radius_earth.(rs, rr_samp)
            derived["radius_jup"] = rp_jup
            derived["radius_earth"] = rp_earth
        end

        # ----- Transit-geometry observables -----------------------------
        # Only for planets with transit geometry (rr/b present) and a known
        # a/R* — mirrors the gate that fills inc_deg above.  Computed per
        # draw from the SAME (e, ω, a/R*, b, i, rr, P) the loop already uses
        # so they inherit proper posterior CIs from the summarizer.
        if has_geom && haskey(derived, "a_Rs")
            a_Rs_d = derived["a_Rs"]
            inc_d  = derived["inc_deg"]            # degrees
            ns_k   = length(P)

            # Geometric transit depth (rr² in ppm) — the standard quoted depth.
            derived["depth_ppm"] = (rr_samp .^ 2) .* 1.0e6

            # ----- Spin-orbit angles ------------------------------------
            # lambda (sky-projected) is fitted whenever a planet has :RM* or
            # :GD; i_star only under :GD. When both exist the TRUE obliquity
            # follows per draw:
            #     cos psi = cos i* cos i_p + sin i* sin i_p cos lambda
            # Computed here rather than by hand afterwards so it inherits the
            # posterior CI from the same summariser as everything else, and so
            # the lambda-i_star-i_p correlations are carried rather than
            # propagated by quadrature.
            lam_sym = Symbol("lambda_k$k")
            if lam_sym in chain_param_syms
                lam = _draws(chains, lam_sym)
                # One interval, like omega_deg: a retrograde λ ≈ ±180 was split.
                derived["lambda_deg"] = _contiguous_deg(lam, active,
                                                        _deg_lo_ref("lambda_k$k"))
                # |lambda| > 90 deg is a retrograde orbit; report the folded
                # angle too since that is what population studies compare.
                # Folded, not periodic, so never made contiguous: it is taken
                # from λ wrapped into [-π, π], because the chain value may sit
                # in a moved window where a bare abs() reads 200° for -160°.
                derived["lambda_abs_deg"] = abs.(rad2deg.(rem2pi.(lam, RoundNearest)))
                if :i_star in chain_param_syms
                    # Folded: i★ is a polar angle sampled on its circle, and
                    # the raw draw may sit in the mirror representative -x,
                    # where sin flips sign and ψ would read wrong.
                    ist = fold_inclination.(_draws(chains, :i_star))
                    n_psi = min(length(lam), length(ist), length(inc_d))
                    psi = Vector{Float64}(undef, n_psi)
                    @inbounds for j in 1:n_psi
                        ip_r = deg2rad(inc_d[j])
                        c = cos(ist[j]) * cos(ip_r) +
                            sin(ist[j]) * sin(ip_r) * cos(lam[j])
                        psi[j] = rad2deg(acos(clamp(c, -1.0, 1.0)))
                    end
                    # Gravity darkening alone measures the spin AXIS, not
                    # its sense: (i★, λ) and (π - i★, λ + π) fit the data
                    # alike and send ψ to 180° - ψ (`spin_flip`). i★ and λ
                    # stay in the representative the sampler kept; ψ is the
                    # axis's angle to the orbit normal, folded to [0°, 90°]
                    # (SPIN_SENSE_NOTE). With RM or Doppler tomography the
                    # sense is measured and nothing folds.
                    spin_axis_only && (psi .= min.(psi, 180.0 .- psi))
                    derived["i_star_deg"] = rad2deg.(ist[1:n_psi])
                    derived["psi_deg"] = psi
                end
            end

            # Grazing fraction: P(b + rr > 1 | planet) over this slot's draws.
            # ParamStats reports the MEDIAN, which would collapse a 0/1
            # indicator to 0 or 1 and lose the fraction — so emit a CONSTANT
            # per-draw vector equal to the mean indicator, making median = mean
            # = the grazing fraction (CI collapses to [frac, frac]).
            graz_frac = sum((b_samp .+ rr_samp) .> 1.0) / ns_k
            derived["grazing_frac"] = fill(graz_frac, ns_k)

            # Winn 2010 (arXiv:1001.2010) eqs 14–15 transit durations, in HOURS.
            #   ecc_factor = sqrt(1-e²)/(1 + e sin ω)
            #   T14 = (P/π) asin[ (1/aR*) sqrt((1+rr)² − b²)/sin i ] · ecc_factor
            #   T23 = (P/π) asin[ (1/aR*) sqrt((1−rr)² − b²)/sin i ] · ecc_factor
            # `w` here is in RADIANS (the loop stores rad2deg(w) into omega_deg).
            # sin i uses the ECCENTRIC inclination cos i = b(1+e sinω)/((a/R*)(1−e²))
            # — the same relation `sky_separation` uses (transit_likelihood.jl) —
            # NOT the circular cos i = b/(a/R*) of `inc_deg`. Mixing the circular
            # i with the eccentric ecc_factor is internally inconsistent and
            # biases T14/T23 by up to ~0.7% at high e·b; the two agree at e=0.
            T14 = Vector{Float64}(undef, ns_k)
            T23 = Vector{Float64}(undef, ns_k)
            @inbounds for j in 1:ns_k
                ecc_factor = sqrt(max(1.0 - e[j]^2, 0.0)) / (1.0 + e[j] * sin(w[j]))
                cos_i = b_samp[j] * (1.0 + e[j] * sin(w[j])) /
                        ((1.0 - e[j]^2) * a_Rs_d[j])
                sin_i = sqrt(max(1.0 - cos_i^2, 0.0))
                pref  = P[j] / π
                # T14: (1+rr)² − b² is > 0 for any transiting geometry; clamp
                # defensively. Guard the asin argument to [-1, 1].
                arg14 = sin_i == 0.0 ? 2.0 :
                        (1.0 / a_Rs_d[j]) * sqrt(max((1.0 + rr_samp[j])^2 - b_samp[j]^2, 0.0)) / sin_i
                T14[j] = pref * asin(clamp(arg14, -1.0, 1.0)) * ecc_factor * 24.0
                # T23: (1−rr)² − b² goes negative for grazing (b > 1−rr); the
                # full phase then does not exist → T23 = 0.
                rad23 = (1.0 - rr_samp[j])^2 - b_samp[j]^2
                if rad23 <= 0.0 || sin_i == 0.0
                    T23[j] = 0.0
                else
                    arg23 = (1.0 / a_Rs_d[j]) * sqrt(rad23) / sin_i
                    T23[j] = pref * asin(clamp(arg23, -1.0, 1.0)) * ecc_factor * 24.0
                end
            end
            derived["T14"] = T14
            derived["T23"] = T23

            # Secondary conjunction (the occultation's mid-time at i = 90°), the
            # first one after Tc: the true anomaly goes from π/2 − ω at the
            # transit (the convention of `tc_to_tp`) to 3π/2 − ω, and
            # Tsec = Tc + P·(M_s − M_c)/2π with M_s − M_c taken in [0, 2π).
            # At e = 0 it is Tc + P/2.
            if Tc_vec !== nothing
                Tsec = Vector{Float64}(undef, ns_k)
                @inbounds for j in 1:ns_k
                    ec = clamp(e[j], 0.0, 1.0 - eps())
                    fac = sqrt((1 - ec) / (1 + ec))
                    Ec = 2 * atan(tan((π / 2 - w[j]) / 2) * fac)
                    Es = 2 * atan(tan((3π / 2 - w[j]) / 2) * fac)
                    dM = mod((Es - ec * sin(Es)) - (Ec - ec * sin(Ec)), 2π)
                    Tsec[j] = Tc_vec[j] + P[j] * dM / (2π)
                end
                derived["Tsec"] = Tsec
            end

            # Transit-derived stellar density (photoeccentric cross-check):
            # invert rho_s_to_a_Rs.  That map is, with ρ in SOLAR units (ρ_sun
            # = RHO_SUN_CGS), G_CGS, P_sec = P·86400:
            #   a/R* = cbrt( G_CGS · (ρ·RHO_SUN_CGS) · P_sec² (1+q) / (3π) )
            # ⇒ ρ_cgs[g/cm³] = 3π · (a/R*)³ / (G_cgs · P_sec² (1+q)).
            # With q = M_p/M★ where the mass is determinable (K or M_sec); with no
            # mass information (transit-only) q = 0 and this is ρ★(1+q), the
            # density the light curve actually measures.
            G_cgs = G_CGS
            rho_star_cgs = similar(a_Rs_d)
            @inbounds for j in eachindex(a_Rs_d)
                P_sec = P[j] * 86400.0
                qj = q_vec === nothing ? 0.0 : q_vec[j]
                rho_star_cgs[j] = 3π * a_Rs_d[j]^3 / (G_cgs * P_sec^2 * (1 + qj))
            end
            derived["rho_star_transit"] = rho_star_cgs

            # Per-instrument physical LD coefficients (same for every transiting
            # planet — emitted on each so they survive the per-planet table).
            for (uk, uv) in ld_u
                derived[uk] = uv
            end
        end

        # Planet density (mass + radius)
        if haskey(derived, "mass_jup") && haskey(derived, "radius_jup")
            rho_p = planet_density.(derived["mass_jup"], derived["radius_jup"])
            derived["density_gcc"] = rho_p
            # Surface gravity g_p = G M_p / R_p², same mass and radius (m/s²)
            derived["g_p"] = G_SI .* (derived["mass_jup"] .* M_JUP_KG) ./
                             (derived["radius_jup"] .* R_JUP_M) .^ 2
        end

        # Geometric transit probability of a planet the model has no transit
        # for (Winn 2010 eq. 9, at the conjunction f = π/2 − ω of `tc_to_tp`):
        #   p = (R★/a) (1 + e sin ω) / (1 − e²)
        # R★/a only; the planet's own radius is unknown without a transit.
        if !has_geom && haskey(derived, "a_Rs")
            derived["p_transit"] = (1 .+ e .* sin.(w)) ./
                                   (derived["a_Rs"] .* max.(1 .- e .^ 2, eps()))
        end

        # Equilibrium temperature
        if teff !== nothing && haskey(derived, "a_Rs")
            teq = equilibrium_temperature.(teff, derived["a_Rs"]; Ab=Ab)
            derived["Teq"] = teq
        end

        # Incident flux
        if teff !== nothing && haskey(derived, "a_Rs")
            s_flux = incident_flux.(teff, derived["a_Rs"])
            derived["S_Wm2"] = s_flux
        end
        if haskey(derived, "a_au") && ms !== nothing && rs !== nothing
            # Rough L_s from Teff and Rs
            if teff !== nothing
                L_s = (rs ./ 1.0).^2 .* (teff ./ 5778.0).^4
                derived["S_earth"] = incident_flux_earth.(L_s, derived["a_au"])
            end
        end

        _spectroscopy_metrics!(derived, rs, teff, J_mag, K_mag)

        push!(results, DerivedParams("planet_$k", derived))
    end

    return results
end

# =====================================================================
# System-level derived rows (RV trend bounds, stellar mass and log g)
# =====================================================================

# ρ★ [g/cm³] of the first transiting planet in `derived_vec` that has one.
function _first_rho_transit(derived_vec)
    for dp in derived_vec
        haskey(dp.values, "rho_star_transit") && return dp.values["rho_star_transit"]
    end
    return nothing
end

"""
    compute_derived_system(chains, params; M_s, R_s, data, distance_pc,
                           trend_sep_arcsec, rho_star) -> Dict{String, Vector{Float64}}

Derived rows that belong to the system or the star, not to one planet; keys
carry no `_k<n>` suffix. A row is left out when its inputs are missing.

RV trend (the fit has `trend_order >= 1`, `data` gives the RV epochs). For an
unseen companion with `P >= T`, `T = max(t_rv) - min(t_rv)`, the trend obeys
`|dv/dt| <= 2πK/P`, so:

- `trend_P_min` (d): `T`.
- `trend_K_min` (m/s): `|dv/dt| T / 2π`.
- `trend_Msini_min` (M_Jup): minimum `M sin i` at `P = T`, circular, from the
  exact mass function with the stellar mass (`M_s`, else the sampled `M_pri`,
  else the config's).
- `trend_Mc_min_torres` (M_Jup): Torres (1999), needs `distance_pc` and
  `trend_sep_arcsec`: `M_c >= 0.0145 M_J (d/pc)^2 (rho/arcsec)^2 |dv/dt|`, with
  `dv/dt` in m/s/yr.

Star (needs R★ in `R_s`, or in the config, and ρ★: the sampled `rho_s`, else
`rho_star`, the first transiting planet's `rho_star_transit` in g/cm³):

- `M_s_rho` (M_sun) = (4π/3) ρ★ R★³.
- `logg_s` (cgs dex) = log10(G M★ / R★²).
"""
function compute_derived_system(chains, params::Params;
                                M_s = nothing, R_s = nothing, data = nothing,
                                distance_pc = nothing, trend_sep_arcsec = nothing,
                                rho_star = nothing)
    config = params.config
    out = Dict{String, Vector{Float64}}()
    n = size(chains, 1) * size(chains, 3)
    syms = Set(names(chains, :parameters))
    tovec(x::Nothing) = nothing
    tovec(x::Real) = fill(Float64(x), n)
    tovec(x::AbstractVector) = Float64.(x)
    col(nm) = Symbol(nm) in syms ? _draws(chains, Symbol(nm)) :
              fill(Float64(get_param(Theta{Float64}(params), nm)), n)

    if config.stability === :mardling_aarseth
        for (key, draws) in _ma_draws(chains, params)
            out[key] = draws.ratio
        end
    end

    # --- RV trend ---------------------------------------------------
    if config.trend_order >= 1 && haskey(params.layout.name_to_idx, "dvdt") &&
       data !== nothing && length(data.t_rv) >= 2
        T = Float64(maximum(data.t_rv) - minimum(data.t_rv))
        if T > 0
            adv = abs.(col("dvdt"))                  # m/s/day
            Kmin = adv .* T ./ (2π)
            out["trend_P_min"] = fill(T, n)
            out["trend_K_min"] = Kmin
            ms = tovec(M_s)
            ms === nothing && :M_pri in syms && (ms = _draws(chains, :M_pri))
            ms === nothing && !isnan(config.M_s) && (ms = fill(Float64(config.M_s), n))
            ms === nothing || (out["trend_Msini_min"] =
                [msini(ms[i], Kmin[i], T, 0.0) for i in 1:n])
            d = tovec(distance_pc); rho = tovec(trend_sep_arcsec)
            if d !== nothing && rho !== nothing
                # Torres (1999): γ̇ in m/s/yr
                out["trend_Mc_min_torres"] =
                    0.0145 .* d .^ 2 .* rho .^ 2 .* adv .* 365.25
            end
        end
    end

    # --- stellar mass and surface gravity from ρ★ and R★ -------------
    rs = tovec(R_s)
    rs === nothing && hasproperty(config, :R_s) && !isnan(config.R_s) &&
        (rs = fill(Float64(config.R_s), n))
    rho = if haskey(params.layout.name_to_idx, "rho_s")
        col("rho_s") .* RHO_SUN_CGS
    else
        rho_star === nothing ? nothing : Float64.(rho_star)
    end
    if rs !== nothing && rho !== nothing && length(rho) == length(rs)
        m = stellar_mass_from_density.(rho, rs)
        out["M_s_rho"] = m
        out["logg_s"] = log10.(G_CGS .* m .* M_SUN_G ./ (rs .* R_SUN_CM) .^ 2)
    end

    # --- ActivityDecorrelation(phase=true): amplitude and phase of the term ----
    # The chain holds (a, b) = (C cos φ, C sin φ); C = hypot(a, b) and
    # φ = atan(b, a) are reported per (indicator, instrument). φ is a circular
    # quantity: relabelled into the one-period window whose seam sits in the
    # emptiest arc of its draws, so its median is meaningful.
    for nm in config.noise_models
        nm isa ActivityDecorrelation && nm.phase || continue
        for pn in noise_param_names(nm, config.instruments)
            startswith(pn, "Ccos_") || continue
            tail = pn[6:end]
            sn = "Csin_" * tail
            (Symbol(pn) in syms && Symbol(sn) in syms) || continue
            a = _draws(chains, Symbol(pn)); b = _draws(chains, Symbol(sn))
            out["Camp_" * tail] = hypot.(a, b)
            out["phi_deg_" * tail] = circular_contiguous(rad2deg.(atan.(b, a));
                                                         period = 360.0, lo_ref = -180.0)
        end
    end
    return out
end

# =====================================================================
# Conditional γ point estimate (γ-marginalized RV likelihood)
# =====================================================================

"""
    conditional_gamma(theta, data) -> Dict{Int, Float64}

Per-instrument-group conditional (MAP) estimate of the RV systemic
offset γ, for the γ-marginalized likelihood path
(`parametrization.marginalize_gamma=true`). Returns a `Dict` mapping
each γ layout-slot index to its conditional point estimate

    γ̂_g = (Σ_i w_i (rv_i − μ_i)) / (Σ_i w_i),   w_i = 1/(σ_obs,i² + σ_g²)

where `μ_i` is the γ-free mean model (Keplerian + trend + RM) at the
current `theta`, evaluated via `rv_predictions` (the frozen γ slot
contributes 0, so the prediction already equals μ_i under
marginalization). This is the posterior-conditional value the analytic
marginalization integrates over — report it post-hoc so γ is not lost
to the user even though it is not sampled.

The keys are γ layout slots (`theta.params.layout.systemic.rv_gamma`);
map back to instrument names via that vector if a per-name report is
needed. Slots are shared when `:gamma` instrument-sharing is active.
"""
function conditional_gamma(theta::Theta, data::Data)
    predictions, variances = rv_predictions(theta, data)
    rv_gamma_slots = theta.params.layout.systemic.rv_gamma
    n_obs = length(data.t_rv)

    A = Dict{Int, Float64}()   # Σ w_i
    B = Dict{Int, Float64}()   # Σ w_i (rv_i − μ_i)
    @inbounds for i in 1:n_obs
        w = 1.0 / Float64(variances[i])
        d = Float64(data.rv[i] - predictions[i])
        g = rv_gamma_slots[data.rv_inst[i]]
        A[g] = get(A, g, 0.0) + w
        B[g] = get(B, g, 0.0) + w * d
    end

    γ̂ = Dict{Int, Float64}()
    for (g, Ag) in A
        γ̂[g] = B[g] / Ag
    end
    return γ̂
end
