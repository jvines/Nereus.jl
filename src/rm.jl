# Rossiter-McLaughlin effect — flux-weighted (subtracted-light) model.
#
# ATTRIBUTION: this is Ohta, Taruya & Suto (2005), ApJ 622 1118, in its
# leading-order form. It was previously labelled "Hirano+ 2011" throughout this
# file, which is WRONG and cost real time on a real analysis: Hirano+ 2011
# (ApJ 742 69) is a DIFFERENT model that accounts for how a CCF responds to
# line-profile distortion, and is not implemented here. See rm_signal_arome for
# the CCF-matched alternative (Boue+ 2013).
#
# Computes the RV anomaly induced by a transiting planet occulting parts
# of the rotating stellar disk. The subtracted-light treatment of
# Ohta+ 2005 gives, to leading order,
#
#   ΔRV_RM(t) = -Δflux(t) · v_p(t)
#
# captures the essential physics, where:
#   - Δflux(t) is the transit flux deficit (≥ 0 in transit, 0 outside)
#   - v_p(t) is the line-of-sight stellar velocity at the planet's
#     sky-plane position, in units consistent with Δflux being a
#     fraction (so Δflux ≤ 1).
#
# The line-of-sight velocity at the occulted region depends on the
# stellar projected rotation `V·sin(i_*)` and the sky-projected
# stellar obliquity `λ`:
#
#   v_p(t) = V·sin(i_*) · x_p(t)
#
# where x_p is the planet's position perpendicular to the projected
# stellar spin axis, in units of stellar radius:
#
#   x_p(t) =  x_sky(t) · cos(λ) − y_sky(t) · sin(λ)
#
# (x_sky, y_sky) are the planet's sky-plane offsets from the stellar
# centre, with x_sky along the orbital motion direction and y_sky the
# impact-parameter axis. For near-circular orbits during transit:
#
#   x_sky(t) ≈ (a/R_*) · (2π/P) · (t − T_c)
#   y_sky(t) ≈ b                                  [impact parameter]
#
# The full Ohta+ 2005 correction including limb darkening multiplies
# v_p by a factor f(b, p, u₁, u₂) close to unity for typical
# transiting systems; we omit it in the leading-order form because
# the Δflux already encodes the LD profile via the underlying transit
# model (Transits.jl QuadLimbDark).
#
# Sign convention: when the planet occults the blue-shifted limb
# (approaching half of the rotating disk), ΔRV_RM is *positive* —
# the unobstructed flux-weighted mean shifts redward. With our
# (x_sky cos λ − y_sky sin λ) ordering and λ measured from the orbit
# normal to the stellar spin axis, the formula
# below produces the correct sign.

using LinearAlgebra: norm

"""
    rm_signal(x_sky, y_sky, Δflux, v_sini, λ) -> ΔRV_RM [m/s]

Leading-order flux-weighted (subtracted-light) RM anomaly, Ohta+ 2005.

# Arguments
- `x_sky`, `y_sky` — planet sky-plane offsets from the stellar centre,
  in units of stellar radii. `x_sky` along the orbital motion, `y_sky`
  the impact-parameter direction.
- `Δflux` — fractional flux deficit at this time (`0 ≤ Δflux ≤ 1`).
  Zero outside transit; nonzero only when the planet occults the disk.
- `v_sini` — stellar projected rotation `V·sin(i_*)`, m/s.
- `λ` — sky-projected obliquity, radians.

Returns ΔRV in m/s, to be added to the orbit-only RV prediction.
"""
@inline function rm_signal(x_sky::Real, y_sky::Real, Δflux::Real,
                            v_sini::Real, λ::Real)
    Δflux > 0 || return zero(promote_type(typeof(x_sky), typeof(v_sini)))
    s, c = sincos(λ)
    x_p = x_sky * c - y_sky * s
    return -Δflux * v_sini * x_p
end

"""
    rm_signal_arome(x_sky, y_sky, Δflux, v_sini, λ, σ0, βp) -> ΔRV_RM [m/s]

Rossiter-McLaughlin anomaly as measured by **fitting a Gaussian to a CCF** —
Boué et al. 2013 (A&A 550, A53), Eq. 15 — the formulation implemented by ARoME:

    v_CCF = −(2σ₀²/(σ₀²+β_p²))^{3/2} · f · v_p · exp(−v_p²/[2(σ₀²+β_p²)])

with `f = Δflux` the occulted flux fraction and `v_p = v_sini · x_*` the mean
line-of-sight velocity of the occulted region.

This matters because a Gaussian fit to a CCF does **not** return the
flux-weighted mean subtracted velocity that [`rm_signal`](@ref) computes. When
the planet occults a patch far out in the line wings (|v_p| ≫ σ₀) the notch
barely moves the fitted centroid, and the leading-order form over-predicts;
near line centre it under-predicts. `rm_signal` is the σ₀ ≫ v_p limit of this.

- `σ0` — dispersion of the Gaussian fitted to the OUT-OF-TRANSIT CCF [m/s].
  Measure it from the data; do NOT derive it from `v_sini`. Boué+2013 quote a
  validity limit of v·sin i ≲ 20 km/s, but that limit comes from *approximating*
  σ₀, not from Eq. 15: validated against direct CCF simulation, feeding a
  measured σ₀ holds the expression to ~10% at v·sin i = 40 km/s, versus a factor
  0.41–1.70 shape error for the flux-weighted form at the same rotation.
- `βp` — dispersion of the sub-planet (local) line profile [m/s]: the intrinsic
  stellar line width convolved with the instrumental profile.

Use [`rm_signal`](@ref) only for slow rotators (v·sin i ≲ β_p), where the three
formulations agree to ~10%.
"""
@inline function rm_signal_arome(x_sky::Real, y_sky::Real, Δflux::Real,
                                   v_sini::Real, λ::Real, σ0::Real, βp::Real)
    TT = promote_type(typeof(x_sky), typeof(v_sini), typeof(σ0))
    Δflux > 0 || return zero(TT)
    s, c = sincos(λ)
    v_p = v_sini * (x_sky * c - y_sky * s)
    w2 = σ0 * σ0 + βp * βp
    w2 > 0 || return -TT(Δflux) * TT(v_p)      # degenerate: fall back to Ohta/Winn
    pref = (2 * σ0 * σ0 / w2)^TT(1.5)
    return -TT(Δflux) * TT(v_p) * pref * exp(-v_p * v_p / (2 * w2))
end

"""
    rm_signal_hirano(x_sky, y_sky, Δflux, v_sini, λ, βs, βp) -> ΔRV_RM [m/s]

Rossiter-McLaughlin anomaly as measured by **cross-correlation / forward-model
(iodine-technique) RV pipelines** — Hirano et al. 2011 (ApJ 742, 69), Eq. 27,
the Gaussian analytic form (derived in Hirano et al. 2010, ApJ 709, 458, §2.3):

    Δv = −f · v_p · {2β_*²/(β_*²+β_p²)}^{3/2} · [1 − κ + κ²/2],
    κ  = v_p²/(β_*²+β_p²)

with `f = Δflux` the occulted flux fraction and `v_p = v_sini · x_*` the mean
line-of-sight velocity of the occulted region. Derived by maximizing the
cross-correlation of the in-transit spectrum against the out-of-transit
template — the estimator used by iodine-cell reductions (HIRES, HDS, PFS) —
with every broadening kernel approximated as a Gaussian, to first order in `f`.
The bracket is exp(−κ) truncated at O(κ²): Hirano+2010 expand in κ and keep
through the quintic velocity term, which is the form Eq. 27 prints and the one
the community fits as "the Hirano model".

- `βs` — Gaussian width of the OUT-OF-TRANSIT stellar template line [m/s],
  INCLUDING rotation, macroturbulence and the instrumental profile. Measure it
  from the template; lacking that, Hirano+2010 (appendix) give
  `βs² ≈ βp² + (v·sin i / 1.31)²` (Gaussian LSQ fit to the rotation kernel,
  quadratic limb darkening).
- `βp` — Gaussian width of the sub-planet (local) line profile [m/s]: thermal +
  microturbulent + instrumental; Hirano+2011 (§4) fold macroturbulence in via
  `βp = sqrt(β² + ζ²)`.

WIDTH CONVENTION — NOT the same as [`rm_signal_arome`](@ref): Hirano's
Gaussians are `exp(−v²/β²)`, so `βs`, `βp` here are 1/e HALF-WIDTHS, i.e.
`√2 ×` the dispersions `σ0`, `βp` that `rm_signal_arome` takes
(`σ0 = βs/√2`). Feeding dispersions to this kernel under-widths the line and
inflates the wing signal.

Regimes: preferred over [`rm_signal`](@ref) for iodine-technique RVs of
moderate rotators, where the CCF-shape response matters and the flux-weighted
form mis-scales the amplitude (the v_p³ term here is what the Winn+2005
empirical calibrations were fitting). It reduces to `rm_signal` (−f·v_p) when
`v_sini ≪ βp` (βs → βp, prefactor → 1, κ → 0) — there all three kernels agree
to ~10%. Because the bracket truncates exp(−κ), keep κ ≲ 0.6 (few-% truncation
error): beyond that the bracket turns back up (min 0.5 at κ = 1) instead of
decaying, over-predicting the signal when a rapid rotator's limb is occulted.
In that regime use `rm_signal_arome` — same first-order-in-f Gaussian theory
with the exponential kept resummed (identical modulo the √2 convention) — or
Hirano+2011's full Fourier formula (their Eq. 16, not implemented here).
"""
@inline function rm_signal_hirano(x_sky::Real, y_sky::Real, Δflux::Real,
                                    v_sini::Real, λ::Real, βs::Real, βp::Real)
    TT = promote_type(typeof(x_sky), typeof(v_sini), typeof(βs))
    Δflux > 0 || return zero(TT)
    s, c = sincos(λ)
    v_p = v_sini * (x_sky * c - y_sky * s)
    w2 = βs * βs + βp * βp
    w2 > 0 || return -TT(Δflux) * TT(v_p)      # degenerate: fall back to Ohta/Winn
    pref = (2 * βs * βs / w2)^TT(1.5)
    κ = v_p * v_p / w2
    return -TT(Δflux) * TT(v_p) * pref * (1 - κ + κ * κ / 2)
end

"""
    planet_sky_position(t, P, e, ω, Tp, b, a_Rs) -> (x_sky, y_sky, z_los)

Planet's sky-plane offset from the stellar centre at time `t`, in
units of stellar radius. Returns `(x_sky, y_sky, z_los)` where `x_sky` is
along the orbital motion direction, `y_sky` is the impact-parameter
axis (constant at `b` for circular orbits at mid-transit), and `z_los`
is the line-of-sight coordinate — positive when the planet is in FRONT
of the star (transit), negative when behind it (occultation).

`z_los` is required to distinguish the two conjunctions: `x_sky` and
`y_sky` alone are identical at inferior and superior conjunction, so a
sky-separation test cannot tell a transit from an occultation.

For circular orbits this reduces to
    `x_sky(t) = (a/R_*) sin(M), y_sky(t) = b · cos(M)` where
M is the mean anomaly relative to mid-transit. For eccentric orbits
we use the true anomaly and the standard sky-projection formulae
(Winn 2010 Eq. 53–55).
"""
function planet_sky_position(t::Real, P::Real, e::Real, ω::Real,
                              Tp::Real, b::Real, a_Rs::Real)
    cosf, cosfw, sinfw = _sky_phase(t, P, e, ω, Tp)
    return _sky_from_phase(cosf, cosfw, sinfw, e, ω, b, a_Rs)
end

# `planet_sky_position` in two parts. The orbital phase -- Kepler's equation,
# the true anomaly f and the trigonometry of f and f + ω -- depends on the
# time and the orbit only, so with P, the transit time, e and ω fixed it is
# the same at every evaluation and can be kept (see `RVOrbitWork`); the
# projection depends on b and a/R★ as well.
@inline function _sky_phase(t::Real, P::Real, e::Real, ω::Real, Tp::Real)
    M = 2π * (t - Tp) / P
    E = kepler_solve(M, e)
    f = true_anomaly(E, e)
    fw = f + ω
    return cos(f), cos(fw), sin(fw)
end

@inline function _sky_from_phase(cosf, cosfw, sinfw, e::Real, ω::Real, b::Real,
                                 a_Rs::Real)
    # Distance from star (in stellar radii), accounting for eccentricity.
    r = a_Rs * (1 - e * e) / (1 + e * cosf)
    # Sky-plane components (Winn 2010 Eq. 53–55).
    # Use the impact parameter to recover sin(i): b = (a_Rs)(1-e²)/(1+e sin ω) · cos(i)
    # We approximate cos(i) ≈ b / a_Rs · (1+e sin ω)/(1-e²) ; in practice we just
    # decompose along the projected orbit axis with the same b-driven scaling.
    one_minus_e2 = 1 - e * e
    cosi = b * (1 + e * sin(ω)) / max(a_Rs * one_minus_e2, eps())
    cosi = clamp(cosi, -1.0, 1.0)
    sini = sqrt(max(1 - cosi * cosi, zero(cosi)))
    x_sky = r * (-cosfw)             # along orbital motion
    # SIGN: +b at mid-transit, matching this function's own docstring and
    # `shadow_track` in tomography.jl. It returned -b until 2026-08-10, which
    # silently mirrored the lambda axis of every RV-RM fit relative to every
    # tomographic one: v_p^RM(lambda) == v_p^tomo(-lambda). Nothing pinned the
    # sign, because the only test on it took abs(). For the RM kernels a flip is
    # a pure relabelling lambda -> -lambda, but `gd_brightness` is NOT symmetric
    # under (y, lambda) -> (-y, -lambda), so gravity-darkened fits were affected
    # in substance: ~55 ppm peak at a hot-Jupiter-on-A-star geometry, growing
    # with rotation.
    y_sky = r * (sinfw * cosi)       # impact-parameter axis
    z_los = r * (sinfw * sini)       # line of sight: > 0 ⇒ planet in front
    return (x_sky, y_sky, z_los)
end

"""
    rm_signal_at_time(t, P, e, ω, Tp, b, a_Rs, Δflux, v_sini, λ) -> ΔRV [m/s]

Convenience wrapper: compute the RM contribution at time `t` given the
full orbit + transit-window flux deficit. Returns 0 when `Δflux ≤ 0`.
"""
@inline function rm_signal_at_time(t::Real, P::Real, e::Real, ω::Real,
                                     Tp::Real, b::Real, a_Rs::Real,
                                     Δflux::Real, v_sini::Real, λ::Real)
    Δflux > 0 || return zero(promote_type(typeof(t), typeof(v_sini)))
    x_sky, y_sky, z_los = planet_sky_position(t, P, e, ω, Tp, b, a_Rs)
    # Only a transit produces an RM anomaly; behind the star there is none.
    z_los > 0 || return zero(promote_type(typeof(t), typeof(v_sini)))
    return rm_signal(x_sky, y_sky, Δflux, v_sini, λ)
end

"""
    _decode_rm_state(theta, p_idx, Ps) -> (n_rm, rm_state) | (0, nothing)

Internal helper for the RV likelihoods. Pre-decodes everything needed
to evaluate the Rossiter-McLaughlin contribution at each RV epoch.

Returns `(0, nothing)` when no active planet has `:RM` in its
`PlanetDataSources`. Otherwise returns `(n_rm, state)` where `state`
is a named tuple of pre-computed per-RM-planet caches:

- `j_active::Vector{Int}` — index `j ∈ 1..n_rv_planets` of the RM
  planet inside the existing `Ps/es/ws/Tps` arrays
- `λ::Vector{T}` — sky-projected obliquity
- `b::Vector{T}`, `rr::Vector{T}` — transit geometry
- `a_Rs::Vector{T}` — semi-major axis in stellar radii
- `v_sini::T` — system-level V·sin(i_*)
- `u1::T`, `u2::T` — limb-darkening coefficients (Kipping-decoded
  from first PM instrument; q1=q2=0 → uniform-disk fast path)

Returns `n_rm = -1` (sentinel) if a required quantity is missing
(e.g. M_s and rho_s both unset). The caller treats that as a fit
failure and returns -Inf log-likelihood.
"""
function _decode_rm_state(theta::Theta{T}, p_idx,
                           Ps::AbstractVector{T};
                           t_ref::Union{Nothing,Real} = nothing) where {T}
    config  = theta.params.config
    layout  = theta.params.layout
    modes   = config.planet_modes

    # Count RM-enabled active planets (flux-weighted OR Reloaded OR ARoME)
    n_rm = 0
    j = 0
    for k in p_idx
        block = layout.planet_blocks[k]
        has_rv(modes[k]) || continue
        j += 1
        has_any_rm(modes[k]) && (n_rm += 1)
    end
    n_rm == 0 && return (0, nothing)

    j_active    = Vector{Int}(undef, n_rm)
    λs          = Vector{T}(undef, n_rm)
    bs          = Vector{T}(undef, n_rm)
    rrs         = Vector{T}(undef, n_rm)
    a_Rs        = Vector{T}(undef, n_rm)
    is_reloaded = Vector{Bool}(undef, n_rm)
    is_arome    = Vector{Bool}(undef, n_rm)
    # Transit-relative phase: the reference transit time Tc0 and the mean
    # anomaly at transit M_tr of each RM planet (see `rm_contribution`).
    Tc0s        = Vector{T}(undef, n_rm)
    Mtrs        = Vector{T}(undef, n_rm)
    tm_kind     = config.parametrization.time


    r = 0
    j = 0
    for k in p_idx
        block = layout.planet_blocks[k]
        has_rv(modes[k]) || continue
        j += 1
        has_any_rm(modes[k]) || continue
        r += 1
        j_active[r]    = j
        is_reloaded[r] = has_rm_r(modes[k])
        is_arome[r]    = has_rm_a(modes[k])

        # λ from explicit layout slot
        λs[r] = planet_lambda(theta, k)

        if t_ref !== nothing
            e_k, ω_k = planet_e_w(theta, k)
            ta = planet_time_anchor(theta, k)
            Tc0s[r] = anchor_to_tc(tm_kind, ta, Ps[j], e_k, ω_k, t_ref,
                                   config.parametrization.t_ref_c)
            ec = clamp(e_k, zero(e_k), oftype(e_k, 1) - eps(oftype(e_k, 1)))
            E_tr = 2 * atan(tan((T(π) / 2 - ω_k) / 2) * sqrt((1 - ec) / (1 + ec)))
            Mtrs[r] = E_tr - ec * sin(E_tr)
        end

        # b, rr from transit geometry (planet must have PM mode — RM
        # requires PM by construction; we keep the gate cheap and just
        # decode b_rr).
        b_raw, rr_raw = planet_b_rr(theta, k)
        if config.parametrization.geom === :r1r2
            # b_raw, rr_raw came back as r1, r2 — convert to (b, rr).
            r1, r2 = b_raw, rr_raw
            rr_for_rm = r1 * r2
            b_for_rm  = r1 * (1 - rr_for_rm) / 2
            bs[r], rrs[r] = b_for_rm, rr_for_rm
        else
            bs[r], rrs[r] = b_raw, rr_raw
        end

        # a_Rs: sampled slot, else rho_s, else M_s+R_s, with the companion's
        # mass in Kepler III (M_star + M_p): see `planet_geometry`.
        a_Rs[r] = planet_a_Rs(theta, k, Ps[j])
        isnan(a_Rs[r]) && return (-1, nothing)
    end

    v_sini = system_vsini(theta)

    # Limb darkening: the spectroscopic pair when allocated, else the first PM
    # instrument's (q1, q2), else a uniform disc.
    u1, u2 = spectroscopic_ld(theta)
    isfinite(u1) || return (-1, nothing)

    # ARoME line widths (zero unless some planet uses :RM_A). With measured
    # per-night σ0 (`ObliquityConfig.sigma0`) each RV instrument gets its own
    # (σ0, β_p), β_p derived from v sin i; otherwise one free pair for all.
    obl = config.obliquity
    σ0 = zero(T); βp = zero(T)
    per_inst = !isempty(obl.sigma0)
    n_inst = length(config.instruments.rv_names)
    σ0s = per_inst ? Vector{T}(undef, n_inst) : T[]
    βps = per_inst ? Vector{T}(undef, n_inst) : T[]
    if per_inst
        for (i, nm) in enumerate(config.instruments.rv_names)
            σ0s[i] = T(obl.sigma0[nm])
            βps[i] = arome_beta_p(σ0s[i], v_sini, obl.beta_p_floor)
        end
        σ0, βp = σ0s[1], βps[1]
    elseif layout.systemic.rm_sigma_ccf > 0
        σ0 = theta.values[layout.systemic.rm_sigma_ccf]
        βp = theta.values[layout.systemic.rm_beta_p]
    end
    point = obl.occultation === :point
    # The limb-darkening law of the disc occultation, built once here rather
    # than by `transit_flux(z, p, u1, u2)` at every in-transit epoch (a
    # QuadLimbDark is immutable and `compute` reads it only). Built even for
    # a uniform disc, which does not read it, so the state has one type.
    ld = QuadLimbDark([u1, u2])
    ld_uniform = iszero(u1) && iszero(u2)

    rel = t_ref !== nothing
    return (n_rm, (; j_active, λs, bs, rrs, a_Rs, v_sini, u1, u2,
                     is_reloaded, is_arome, σ0, βp, per_inst, σ0s, βps, point,
                     rel, Tc0s, Mtrs, ld, ld_uniform))
end

# `transit_flux(z, p, u1, u2)` with the law `_decode_rm_state` built from
# (u1, u2), and its test for a uniform disc. `_quad_flux`, not `compute`, which
# throws a DomainError one ulp inside the second and third contacts.
_rm_disc_flux(uniform::Bool, ld::QuadLimbDark, z, p) =
    uniform ? transit_flux_uniform(z, p) : _quad_flux(ld, z, p)

"""
    AROME_ROT_SIGMA = 0.5503

Dispersion, in units of v sin i, of the Gaussian that best fits a rotationally
broadened line profile: the factor in `β_p² = σ₀² − (0.5503 v sin i)²`, which
recovers the sub-planet line width from the measured out-of-transit CCF width.
"""
const AROME_ROT_SIGMA = 0.5503

"""
    arome_beta_p(σ0, v_sini, floor = 0) -> β_p

Sub-planet line width (m/s) implied by the measured out-of-transit CCF
dispersion `σ0` and the projected rotation `v_sini` (both m/s):
`β_p = sqrt(max(σ0² − (0.5503 v sin i)², floor²))`. A rotationally broadened
profile fitted by a Gaussian has σ ≈ 0.5503 v sin i convolved with the local
line, which is what this inverts. `floor` (m/s) keeps β_p physical when
v sin i approaches σ0/0.5503; with `floor = 0` the width there is 0.
"""
@inline function arome_beta_p(σ0, v_sini, floor::Real = 0.0)
    d  = σ0 * σ0 - (AROME_ROT_SIGMA * v_sini)^2
    f2 = floor * floor
    # Branches rather than sqrt(max(d, f2)): the same value, but sqrt at an exact
    # 0 has an infinite derivative, and ForwardDiff would turn the floor's zero
    # partials into NaN. `floor` is a constant, so the floored branch has none.
    d > f2 && return sqrt(d)
    return f2 > 0 ? oftype(d, floor) : zero(d)
end

"""
    spectroscopic_ld(theta) -> (u1, u2)

Quadratic limb darkening read by the RM anomaly and the Doppler shadow: the
spectroscopic pair `u1_spec`/`u2_spec` when `ObliquityConfig.spec_ld`
allocated it, else the first photometric instrument's Kipping (q1, q2), else
a uniform disc (0, 0). `(NaN, NaN)` for an unphysical spectroscopic pair
(intensity negative somewhere on the disc, or u1 < 0).
"""
function spectroscopic_ld(theta::Theta{T}) where {T}
    S = theta.params.layout.systemic
    if S.ld_u1_spec > 0
        u1 = theta.values[S.ld_u1_spec]; u2 = theta.values[S.ld_u2_spec]
        # I(μ) = 1 − u1(1−μ) − u2(1−μ)² ≥ 0 on [0, 1] and decreasing to the limb.
        (u1 >= 0 && u1 + u2 <= 1 && u1 + 2u2 >= 0) ||
            return (convert(T, NaN), convert(T, NaN))
        return (u1, u2)
    end
    if length(S.ld_q1) > 0 && S.ld_q1[1] > 0
        return kipping_q_to_u(theta.values[S.ld_q1[1]], theta.values[S.ld_q2[1]])
    end
    return (zero(T), zero(T))
end

# Gauss-Legendre nodes and weights on [-1, 1], by Newton iteration on P_n.
function _gauss_legendre(n::Int)
    x = zeros(n); w = zeros(n)
    for i in 1:n
        z = cos(π * (i - 0.25) / (n + 0.5))
        for _ in 1:100
            p0, p1 = 1.0, z
            for k in 2:n
                p0, p1 = p1, ((2k - 1) * z * p1 - (k - 1) * p0) / k
            end
            dp = n * (z * p1 - p0) / (z * z - 1)
            dz = p1 / dp
            z -= dz
            abs(dz) < 1e-15 && break
        end
        p0, p1 = 1.0, z
        for k in 2:n
            p0, p1 = p1, ((2k - 1) * z * p1 - (k - 1) * p0) / k
        end
        dp = n * (z * p1 - p0) / (z * z - 1)
        x[i] = z; w[i] = 2 / ((1 - z * z) * dp * dp)
    end
    return x, w
end

const _OCC_GL_R = _gauss_legendre(12)     # radial nodes per ring segment
const _OCC_GL_A = _gauss_legendre(24)     # angular nodes on a clipped arc
const _OCC_N_FULL = 24                    # trapezoid nodes on a whole ring

"""
    occulted_moments(x, y, rr, u1, u2) -> (f, xc, yc)

The occulted part of a quadratically limb-darkened star under a planet of
radius `rr` (stellar radii) centred at sky position `(x, y)`: the occulted flux
fraction `f = ∫ I dA / ∫_star I dA` over the overlap of the two discs, and the
intensity-weighted centroid `(xc, yc)` of that overlap. Nonzero from first to
fourth contact, so ingress and egress carry the anomaly of the part of the
planet that is on the star; with the planet wholly on the disc `(xc, yc)` is
the planet centre shifted by the limb-darkening gradient across it.

Integrated in polar rings about the planet centre: on each ring the arc inside
the star is found exactly (circle-circle intersection) and integrated by
Gauss-Legendre, and the radial integral is split where rings start to cross
the limb, so every piece is smooth. Generic in the number type (ForwardDiff).
"""
@inline function occulted_moments(x::Real, y::Real, rr::Real, u1::Real, u2::Real)
    TT = promote_type(typeof(x), typeof(y), typeof(rr), typeof(u1), typeof(u2), Float64)
    X, Y, R = TT(x), TT(y), TT(rr)
    d = sqrt(X * X + Y * Y)
    z0 = zero(TT)
    (R > 0 && d < 1 + R) || return (z0, X, Y)
    ex, ey = d > 1e-12 ? (X / d, Y / d) : (one(TT), z0)
    F = z0; Fx = z0; Fy = z0
    # Rings of radius s < |1 - d| are wholly on (d < 1) or wholly off (d > 1)
    # the star; beyond that each ring crosses the limb.
    s1 = min(abs(1 - d), R)
    rxs, rws = _OCC_GL_R
    axs, aws = _OCC_GL_A
    if d < 1 && s1 > 0
        h = s1 / 2
        @inbounds for (u, wu) in zip(rxs, rws)
            sr = h * (1 + u)
            for m in 1:_OCC_N_FULL
                ψ = 2 * TT(π) * (m - 1) / _OCC_N_FULL
                sψ, cψ = sincos(ψ)
                px = X + sr * (cψ * ex - sψ * ey)
                py = Y + sr * (cψ * ey + sψ * ex)
                I = _occ_intensity(px, py, u1, u2)
                wgt = wu * h * sr * (2 * TT(π) / _OCC_N_FULL) * I
                F += wgt; Fx += wgt * px; Fy += wgt * py
            end
        end
    end
    if s1 < R
        h = (R - s1) / 2
        @inbounds for (u, wu) in zip(rxs, rws)
            sr = s1 + h * (1 + u)
            # inside the star where cos ψ < k (ψ from the direction of the centre)
            k = (1 - d * d - sr * sr) / (2 * d * sr)
            k >= 1 && (k = one(TT) - eps(Float64))
            k <= -1 && continue
            α = TT(π) - acos(k)            # half-width of the arc about ψ = π
            for (v, wv) in zip(axs, aws)
                ψ = TT(π) + α * v
                sψ, cψ = sincos(ψ)
                px = X + sr * (cψ * ex - sψ * ey)
                py = Y + sr * (cψ * ey + sψ * ex)
                I = _occ_intensity(px, py, u1, u2)
                wgt = wu * h * sr * wv * α * I
                F += wgt; Fx += wgt * px; Fy += wgt * py
            end
        end
    end
    F > 0 || return (z0, X, Y)
    norm = TT(π) * (1 - TT(u1) / 3 - TT(u2) / 6)
    return (F / norm, Fx / F, Fy / F)
end

@inline function _occ_intensity(px, py, u1, u2)
    μ = sqrt(max(1 - px * px - py * py, zero(px)))
    return 1 - u1 * (1 - μ) - u2 * (1 - μ)^2
end

"""
    point_occulted_flux(x, y, rr, u1, u2) -> f

Occulted flux fraction of a POINT planet at sky position `(x, y)` (stellar
radii): `rr² I(μ)/⟨I⟩` with quadratic limb darkening, zero unless the planet's
centre is on the disc, so ingress and egress carry no anomaly. Only for
`ObliquityConfig(occultation = :point)`; the default is the disc overlap
([`occulted_moments`](@ref)).
"""
@inline function point_occulted_flux(x, y, rr, u1, u2)
    (hypot(x, y) < 1) || return zero(promote_type(typeof(x), typeof(rr), typeof(u1)))
    μ = sqrt(max(1 - x^2 - y^2, zero(x)))
    norm = 1 - u1 / 3 - u2 / 6
    return rr^2 * (1 - u1 * (1 - μ) - u2 * (1 - μ)^2) / norm
end

"""
    rm_contribution(t, n_rm, state, Ps, es, ws, Tps) -> ΔRV [m/s]

Per-observation RM contribution for the RV likelihood inner loop.
Sums the in-transit RM anomalies from all RM-enabled planets at time
`t`. Returns 0 when no planet is currently in transit.
"""
@inline function rm_contribution(t::Real, n_rm::Int, state,
                                   Ps::AbstractVector{T},
                                   es::AbstractVector{T},
                                   ws::AbstractVector{T},
                                   Tps::AbstractVector{T},
                                   ins_idx::Int = 0) where {T}
    n_rm == 0 && return zero(T)
    Δ = zero(T)
    # The ARoME widths of THIS observation's night when they are per
    # instrument; `ins_idx = 0` (a model curve with no instrument) takes the
    # first instrument's.
    σ0, βp = (state.per_inst && ins_idx > 0) ?
        (state.σ0s[ins_idx], state.βps[ins_idx]) : (state.σ0, state.βp)
    @inbounds for r in 1:n_rm
        j = state.j_active[r]
        cosf, cosfw, sinfw = _rm_phase(t, r, j, state, Ps, es, ws, Tps)
        x_sky, y_sky, z_los = _sky_from_phase(cosf, cosfw, sinfw, es[j], ws[j],
                                              state.bs[r], state.a_Rs[r])
        Δ = _rm_add(Δ, x_sky, y_sky, z_los, r, state, σ0, βp)
    end
    return Δ
end

# The orbital phase of RM planet r at time t, as `rm_contribution` places it.
@inline function _rm_phase(t, r, j, state, Ps, es, ws, Tps)
    if state.rel
        # Phase measured from the transit of the model ephemeris nearest
        # t, Tc_n = Tc0 + E·P, as a small time difference: an absolute
        # periastron time in BJD carries ~2e-10 d of rounding, which moved
        # the anomaly by 1e-6 m/s. Same orbit, same positions.
        E   = round((_val(t) - _val(state.Tc0s[r])) / _val(Ps[j]))
        Tcn = state.Tc0s[r] + E * Ps[j]
        return _sky_phase(t - Tcn, Ps[j], es[j], ws[j],
                          -Ps[j] * state.Mtrs[r] / (2 * oftype(Ps[j], π)))
    else
        return _sky_phase(t, Ps[j], es[j], ws[j], Tps[j])
    end
end

# Δ plus the anomaly of RM planet r at sky position (x, y, z).
@inline function _rm_add(Δ, x_sky, y_sky, z_los, r, state, σ0, βp)
    # Reject superior conjunction: the sky-separation test below is satisfied
    # at BOTH conjunctions, so without this the occultation would produce a
    # mirrored RM anomaly of equal magnitude.
    z_los > 0 || return Δ
    @inbounds Δflux = if state.point
        point_occulted_flux(x_sky, y_sky, state.rrs[r], state.u1, state.u2)
    else
        z2 = x_sky * x_sky + y_sky * y_sky
        limit = 1 + state.rrs[r]
        z2 > limit * limit && return Δ
        f = 1 - _rm_disc_flux(state.ld_uniform, state.ld, sqrt(z2), state.rrs[r])
        # The occulted light moves at the velocity of the part of the star
        # under the planet: its intensity-weighted centroid, not the planet's
        # centre, which lies off the disc during ingress and egress.
        f > 0 && ((_, x_sky, y_sky) = occulted_moments(x_sky, y_sky, state.rrs[r],
                                                        state.u1, state.u2))
        f
    end
    Δflux > 0 || return Δ
    @inbounds return Δ + if state.is_arome[r]
        rm_signal_arome(x_sky, y_sky, Δflux, state.v_sini, state.λs[r],
                         σ0, βp)
    elseif state.is_reloaded[r]
        rm_reloaded_signal(x_sky, y_sky, state.rrs[r],
                            state.u1, state.u2,
                            state.v_sini, state.λs[r], Δflux)
    else
        rm_signal(x_sky, y_sky, Δflux, state.v_sini, state.λs[r])
    end
end

"""
    _rm_contribution_cached(ow, i, n_rm, state, es, ws, ins_idx) -> ΔRV

`rm_contribution` at the RV epoch `i`, with each RM planet's orbital phase
read from `ow` (filled by `_refresh_orbits!`). Same arithmetic, same bits.
"""
@inline function _rm_contribution_cached(ow::RVOrbitWork, i::Int, n_rm::Int, state,
                                         es::AbstractVector{Float64},
                                         ws::AbstractVector{Float64}, ins_idx::Int)
    n_rm == 0 && return 0.0
    Δ = 0.0
    σ0, βp = (state.per_inst && ins_idx > 0) ?
        (state.σ0s[ins_idx], state.βps[ins_idx]) : (state.σ0, state.βp)
    @inbounds for r in 1:n_rm
        j = state.j_active[r]
        x_sky, y_sky, z_los = _sky_from_phase(ow.rm_cosf[r, i], ow.rm_cosfw[r, i],
                                              ow.rm_sinfw[r, i], es[j], ws[j],
                                              state.bs[r], state.a_Rs[r])
        Δ = _rm_add(Δ, x_sky, y_sky, z_los, r, state, σ0, βp)
    end
    return Δ
end

_val(x::Real) = x
_val(x::ForwardDiff.Dual) = _val(ForwardDiff.value(x))

"""
    rm_reloaded_signal(x_p, y_p, rr, u1, u2, v_sini, λ, Δflux;
                        N_grid = 21) -> ΔRV [m/s]

Reloaded RM contribution (Cegla+ 2016). Integrates the intensity-
weighted line-of-sight velocity over the planet's sky-projected disk,
then multiplies by `−Δflux`:

    ΔRV = −Δflux · ⟨v_los⟩_planet-disk

`⟨v_los⟩` uses the same quadratic-LD intensity `I(μ) = 1 − u₁(1−μ) −
u₂(1−μ)²` and solid-body rotation `v_los = V·sin(i_*)·(x·cos λ −
y·sin λ)` as the flux-weighted form. In the small-rr limit it reduces to it
formula (the disk-mean velocity → the velocity at the planet centre).

`N_grid` is the per-axis Cartesian sub-cell count over the bounding
box `[-rr, +rr]²`. Cegla+ 2016 used 51×51; 21×21 (≈260 cells) is
sub-percent for rr ≲ 0.1.

Limitations of this v1: solid-body rotation only (no differential
rotation), no convective blueshift, no granulation noise. Add those as
optional terms in a follow-up.
"""
@inline function rm_reloaded_signal(x_p::Real, y_p::Real, rr::Real,
                                      u1::Real, u2::Real,
                                      v_sini::Real, λ::Real,
                                      Δflux::Real;
                                      N_grid::Int = 21)
    TT = promote_type(typeof(x_p), typeof(v_sini), typeof(Δflux))
    Δflux > 0 || return zero(TT)
    sin_λ, cos_λ = sincos(λ)
    step  = (2 * TT(rr)) / N_grid
    rr2   = TT(rr) * TT(rr)
    sum_F  = zero(TT)
    sum_FV = zero(TT)
    @inbounds for ix in 1:N_grid
        dx = -TT(rr) + (ix - TT(0.5)) * step
        for iy in 1:N_grid
            dy = -TT(rr) + (iy - TT(0.5)) * step
            (dx * dx + dy * dy) > rr2 && continue
            x = TT(x_p) + dx
            y = TT(y_p) + dy
            r2 = x * x + y * y
            r2 >= one(TT) && continue   # outside stellar disk
            μ = sqrt(one(TT) - r2)
            one_minus_μ = one(TT) - μ
            I = one(TT) - u1 * one_minus_μ - u2 * one_minus_μ * one_minus_μ
            I > 0 || continue
            v_los = TT(v_sini) * (x * cos_λ - y * sin_λ)
            sum_F  += I
            sum_FV += I * v_los
        end
    end
    sum_F > 0 || return zero(TT)
    v_mean = sum_FV / sum_F
    return -TT(Δflux) * v_mean
end
