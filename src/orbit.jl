# Keplerian orbit primitives: true anomaly, RV model, parametrization
# conversions. All functions are generic over element type so autodiff
# frameworks can trace through them.
#
# Conventions follow Murray & Dermott (1999) and Perryman "Exoplanet
# Handbook" (2018):
# - ω (omega): argument of periastron, radians. Measured from ascending
#   node to periastron in the direction of motion.
# - f: true anomaly, radians. Measured from periastron.
# - M: mean anomaly at time t, `M(t) = M0 + 2π (t - t_ref) / P` where
#   `M0` is the mean anomaly at reference epoch `t_ref`.
# - K: RV semi-amplitude, m/s.
# - P: orbital period, days (or whatever unit t is in — must match).

# ---------------------------------------------------------------------
# True anomaly from eccentric anomaly
# ---------------------------------------------------------------------

"""
    true_anomaly(E, e) -> f

Compute the true anomaly `f` from eccentric anomaly `E` and eccentricity
`e`. Uses the atan2-form to stay well-conditioned and single-valued over
`E ∈ [-π, π]`.

    f = 2 atan2( √(1+e) sin(E/2),  √(1-e) cos(E/2) )

For `e = 0`, `f = E` (modulo branch). For `e → 1`, behaves correctly as
long as `E ≠ π`.

`e` is taken as given on `[0, 1)` and moved to the nearer end outside it
(`_anomaly_e`), so the square roots exist for any input. Every likelihood
rejects `e ∉ [0, 1)` before it computes an orbit, so there the true anomaly
is always that of the `e` the rest of the model uses.
"""
@inline function true_anomaly(E::Real, e::Real)
    e_safe = _anomaly_e(e)
    sqrt_one_plus  = sqrt(1 + e_safe)
    sqrt_one_minus = sqrt(1 - e_safe)
    sinE2, cosE2 = sincos(E / 2)
    return 2 * atan(sqrt_one_plus * sinE2, sqrt_one_minus * cosE2)
end

# The eccentricity `true_anomaly` uses: e itself on [0, 1), the nearer end
# outside it (the largest Float64 below 1 above it). A sampler can transiently
# propose e < 0 or e >= 1 (sesinw and secosw are mapped independently, and
# nothing enforces s² + c² < 1), and post-fit consumers iterate stale trans-dim
# slots; this keeps the square roots real for them, and finite, so that a
# constant e there gives zero partials rather than 0 × Inf.
#
# The upper end was 0.9999. The likelihoods accept any e < 1, so above 0.9999
# the true anomaly came from another e than Kepler's equation and r/a did, and
# the methods that compute cos f and sin f from E with the e they are given
# (the workspace photometry, and the workspace RV of a fit with no noise
# models) computed a different model from the ones that call `true_anomaly`.
#
# `clamp`, not `min(max(e, 0), ...)`: Base's `max` returns its second argument
# on a tie, so at e = 0 `max(e, zero(e))` was the constant zero and a
# ForwardDiff (or traced) ∂/∂e was lost there. `clamp` returns e itself
# whenever it lies inside the interval or on its ends, partials included.
# NaN stays NaN.
@inline _anomaly_e(e::Real) = clamp(e, zero(e), oftype(e, prevfloat(1.0)))

# ---------------------------------------------------------------------
# RV Keplerian model (Mo parametrization)
# ---------------------------------------------------------------------

"""
    rv_keplerian(t, P, K, e, ω, M0, t_ref) -> rv

Single-planet radial velocity at time `t`:

    rv(t) = K · [ cos(f + ω) + e cos(ω) ]

where the true anomaly `f` is computed from the mean anomaly

    M(t) = M0 + 2π (t - t_ref) / P

via Kepler's equation. The reference epoch `t_ref` sets the zero of
`M0`; conventionally this is `median(t_rv)` for numerical conditioning.

For `e = 0` reduces to `K cos(M + ω)`.

Broadcast-friendly: pass a vector for `t` to get a vector of rv values
(`rv_keplerian.(t, P, K, e, ω, M0, t_ref)`).
"""
function rv_keplerian(t::Real, P::Real, K::Real, e::Real, ω::Real,
                       M0::Real, t_ref::Real)
    M = M0 + TWO_PI * (t - t_ref) / P
    E = kepler_solve(M, e)
    f = true_anomaly(E, e)
    return K * (cos(f + ω) + e * cos(ω))
end

"""
    rv_keplerian_sum(t, params, t_ref) -> rv

Sum of RV contributions from multiple Keplerian orbits. `params` is an
iterable of `(P, K, e, ω, M0)` tuples (or any collection supporting
unpacking of 5 elements).

Returns the total radial velocity at time `t`.
"""
function rv_keplerian_sum(t::Real, params, t_ref::Real)
    rv = zero(t)
    for (P, K, e, ω, M0) in params
        rv += rv_keplerian(t, P, K, e, ω, M0, t_ref)
    end
    return rv
end

# ---------------------------------------------------------------------
# Parametrization conversions: e, ω ↔ (sesinw, secosw) ↔ (esinw, ecosw)
# ---------------------------------------------------------------------
#
# Why bother? Sampling directly in (e, ω) is problematic because at low
# e, ω is unconstrained. sesinw/secosw (Eastman+ 2013) and esinw/ecosw
# parameterizations flatten the geometry and handle this cleanly.

"""
    sesinw_to_ew(sesinw, secosw) -> (e, ω)

Convert `(√e sin ω, √e cos ω)` → `(e, ω)`. The inverse map is
`ew_to_sesinw`. `ω` is returned in `(-π, π]`.
"""
function sesinw_to_ew(sesinw::Real, secosw::Real)
    e = sesinw^2 + secosw^2
    return e, _omega_of(sesinw, secosw)
end

# ω = atan(y, x), except at the origin, where ω is undefined and returned as 0.
# Under ForwardDiff, atan(0, 0) has derivative x/(x²+y²) = 0/0 = NaN, and that
# NaN multiplies even the ZERO partials of a FIXED circular orbit
# (sesinw = secosw = 0, FixedPrior): the gradient of every parameter came back
# NaN, so NUTS and pt_hmc failed on any circular fit. `==` compares values, so
# this branch is taken exactly when the orbit is circular.
# The test is on the primal value: with ForwardDiff >= 1, `==` on a Dual also
# compares the partials, so Dual(0, ∂) == 0 is false and the guard never fired.
@inline _primal(x::ForwardDiff.Dual) = _primal(ForwardDiff.value(x))
@inline _primal(x::Real) = x
@inline _omega_of(y::Real, x::Real) =
    (iszero(_primal(y)) && iszero(_primal(x))) ? zero(float(y) * float(x)) : atan(y, x)

"""
    esinw_to_ew(esinw, ecosw) -> (e, ω)

Convert `(e sin ω, e cos ω)` → `(e, ω)`. The inverse map is
`ew_to_esinw`. `ω` is returned in `(-π, π]`.
"""
function esinw_to_ew(esinw::Real, ecosw::Real)
    # sqrt'(0) is Inf: a fixed circular orbit would turn every partial into
    # NaN (0 × Inf). e = 0 there, and its derivative is taken as 0.
    s2 = esinw^2 + ecosw^2
    e = iszero(_primal(s2)) ? zero(s2) : sqrt(s2)
    return e, _omega_of(esinw, ecosw)
end

"""
    ew_to_sesinw(e, ω) -> (sesinw, secosw)

Inverse of `sesinw_to_ew`.
"""
function ew_to_sesinw(e::Real, ω::Real)
    sqrt_e = sqrt(e)
    sinω, cosω = sincos(ω)
    return sqrt_e * sinω, sqrt_e * cosω
end

"""
    ew_to_esinw(e, ω) -> (esinw, ecosw)

Inverse of `esinw_to_ew`.
"""
function ew_to_esinw(e::Real, ω::Real)
    sinω, cosω = sincos(ω)
    return e * sinω, e * cosω
end

# ---------------------------------------------------------------------
# Time anchor conversions: Mo, Tp, Tc
# ---------------------------------------------------------------------
#
# Mo = mean anomaly at reference epoch t_ref
# Tp = time of periastron passage
# Tc = time of inferior conjunction (transit center)
#
# Conventions follow EMPEROR (Hou et al. 2012):
#   M(t) = 2π (t - Tp) / P
#   At t = t_ref: Mo = 2π (t_ref - Tp) / P
#   At transit:   f = π/2 - ω

"""
    mo_to_tp(Mo, P, t_ref) -> Tp

Convert mean anomaly at epoch to time of periastron passage.
"""
function mo_to_tp(Mo::Real, P::Real, t_ref::Real)
    return t_ref - Mo * P / oftype(Mo, 2π)
end

"""
    tp_to_mo(Tp, P, t_ref) -> Mo

Convert time of periastron passage to mean anomaly at epoch.
"""
function tp_to_mo(Tp::Real, P::Real, t_ref::Real)
    return oftype(Tp, 2π) * (t_ref - Tp) / P
end

"""
    tc_to_tp(Tc, P, e, ω) -> Tp

Convert time of transit center to time of periastron passage.
Transit occurs at true anomaly `f = π/2 - ω` (inferior conjunction).
"""
function tc_to_tp(Tc::Real, P::Real, e::Real, ω::Real)
    f_tr = oftype(ω, π) / 2 - ω
    # Guard e ≥ 1: active planets always have e < 1 (the likelihood rejects
    # e ≥ 1), but INACTIVE trans-dim slots carry stale unbounded junk (e > 1),
    # and post-fit consumers (PPC, predictions) iterate all slots. The result
    # for such a slot is unused (its K is masked out), but sqrt((1-e)/(1+e))
    # must not crash. No-op for the physical e < 1 range.
    ec = clamp(e, zero(e), oftype(e, 1) - eps(oftype(e, 1)))
    E_tr = 2 * atan(tan(f_tr / 2) * sqrt((1 - ec) / (1 + ec)))
    return Tc - P / oftype(Tc, 2π) * (E_tr - ec * sin(E_tr))
end

"""
    tp_to_tc(Tp, P, e, ω) -> Tc

Convert time of periastron passage to time of transit center.
"""
function tp_to_tc(Tp::Real, P::Real, e::Real, ω::Real)
    f_tr = oftype(ω, π) / 2 - ω
    # Guard e ≥ 1 (see tc_to_tp): inactive trans-dim slots carry stale junk
    # (e > 1) that post-fit consumers iterate; sqrt((1-e)/(1+e)) must not crash.
    ec = clamp(e, zero(e), oftype(e, 1) - eps(oftype(e, 1)))
    E_tr = 2 * atan(tan(f_tr / 2) * sqrt((1 - ec) / (1 + ec)))
    return Tp + P / oftype(Tp, 2π) * (E_tr - ec * sin(E_tr))
end

# ---------------------------------------------------------------------
# Transit phase φ_c (time = :phic)
# ---------------------------------------------------------------------
#
# φ_c = 2π (Tc − t_ref_c) / P is the transit time measured in phase from the
# epoch t_ref_c, the middle of the photometry. It carries Tc's information (no
# e or ω in it, so the transit pins it directly) on a circle, so the window is
# one period at every P: Tc ∈ [t_ref_c − P/2, t_ref_c + P/2) for φ_c ∈ [−π, π).
# A Tc window is fixed in days and holds baseline/P copies of the orbit. A
# uniform φ_c is uniform transit phase, p(Tc | P) = 1/P.

@noinline _phic_epoch_unset() = throw(ArgumentError(
    "time = :phic has no epoch to measure the transit phase from: the Params " *
    "was built without data. Build the NereusTarget with data, or set " *
    "`t_ref_c` in the ParametrizationConfig."))

"""
    phic_to_tc(phic, P, t_ref_c) -> Tc

Transit time from the transit phase `phic` = 2π (Tc − t_ref_c) / P.
"""
function phic_to_tc(phic::Real, P::Real, t_ref_c::Real)
    isnan(t_ref_c) && _phic_epoch_unset()
    return t_ref_c + phic * P / oftype(phic, 2π)
end

"""
    tc_to_phic(Tc, P, t_ref_c) -> phic

Inverse of `phic_to_tc`. Not wrapped: the result is `2π (Tc − t_ref_c) / P`.
"""
function tc_to_phic(Tc::Real, P::Real, t_ref_c::Real)
    isnan(t_ref_c) && _phic_epoch_unset()
    return oftype(Tc, 2π) * (Tc - t_ref_c) / P
end

"""
    anchor_to_tp(time, ta, P, e, ω, t_ref, t_ref_c) -> Tp

Time of periastron passage from the time-anchor value `ta` under the time
parametrization `time` (`:Mo`, `:Tp`, `:Tc` or `:phic`). `t_ref` is the
epoch `Mo` is measured at (`data.t_ref`), `t_ref_c` the one `phic` is
(`parametrization.t_ref_c`); each is read only by its own anchor.
"""
@inline function anchor_to_tp(time::Symbol, ta::Real, P::Real, e::Real, ω::Real,
                              t_ref::Real, t_ref_c::Real)
    time === :Mo   && return mo_to_tp(ta, P, t_ref)
    time === :Tp   && return ta
    time === :Tc   && return tc_to_tp(ta, P, e, ω)
    time === :phic && return tc_to_tp(phic_to_tc(ta, P, t_ref_c), P, e, ω)
    throw(ArgumentError("unknown time anchor :$time"))
end

"""
    anchor_to_tp_rel(time, ta, P, e, ω, t_ref, t_ref_c) -> Tp - t_ref

The periastron time measured from the epoch `t_ref`, computed without passing
through the absolute `Tp`. Times are full BJD_TDB (~2.46e6 d), where one ulp is
~5e-10 d: `t - Tp` with `Tp = t_ref - Mo P/2π` rounds at that scale, and
ForwardDiff and ReverseDiff then differ by a few ulp in the gradient, enough to
split two NUTS trajectories from the same seed. The mean anomaly is
`2π ((t - t_ref) - anchor_to_tp_rel(...)) / P`: `t - t_ref` is exact
(Sterbenz) and every other term is of the size of the data span.
"""
@inline function anchor_to_tp_rel(time::Symbol, ta::Real, P::Real, e::Real, ω::Real,
                                  t_ref::Real, t_ref_c::Real)
    time === :Mo   && return -ta * P / oftype(ta, 2π)
    time === :Tp   && return ta - t_ref
    time === :Tc   && return tc_to_tp(ta - t_ref, P, e, ω)
    if time === :phic
        isnan(t_ref_c) && _phic_epoch_unset()
        return tc_to_tp((t_ref_c - t_ref) + ta * P / oftype(ta, 2π), P, e, ω)
    end
    throw(ArgumentError("unknown time anchor :$time"))
end

"""
    anchor_to_tc(time, ta, P, e, ω, t_ref, t_ref_c) -> Tc

Time of inferior conjunction (transit centre) from the time-anchor value; see
`anchor_to_tp`. Exact for `:Tc` and `:phic`, through Kepler's equation for the
others.
"""
@inline function anchor_to_tc(time::Symbol, ta::Real, P::Real, e::Real, ω::Real,
                              t_ref::Real, t_ref_c::Real)
    time === :Tc   && return ta
    time === :phic && return phic_to_tc(ta, P, t_ref_c)
    return tp_to_tc(anchor_to_tp(time, ta, P, e, ω, t_ref, t_ref_c), P, e, ω)
end
