# Likelihood functions.
#
# Architecture — 3-stage pipeline:
#   Stage 1: Build mean prediction (Keplerian + gamma + trend + activity)
#   Stage 2: Apply sequential noise (MA/AR) to residuals
#   Stage 3: Evaluate log-likelihood (white noise or GP covariance)
#
# Planets decoded ONCE, Kepler solve per-planet per-obs.
# All time anchors (Mo/Tp/Tc) unified to Tp in decode-once.

"""
    _comp_rv(geom, comp, KA, cB) -> contribution

Per-observation RV contribution of ONE decoded orbital block to a point
of stellar component `comp` (1 = primary A, 2 = secondary B), where
`geom = cos(f + ω) + e·cos(ω)` is the unit-amplitude Keplerian factor.

- `KA` — amplitude seen by the primary (component A): the planet's `K`
  for a circumprimary planet, or the binary's `K_A` for the SB2 orbit.
- `cB` — coefficient for the secondary (component B): `0` for a
  circumprimary planet (invisible in the secondary's deblended lines),
  or `−K_B` for the SB2 binary orbit (the secondary's anti-phase reflex).

THE single source of truth for the SB2 two-channel gating. Every RV
summation site (all `_rv_ll_*` variants, `rv_predictions`, and the
plotting model grid) funnels the per-block reflex through this so the
component physics can never drift between loops.

For a normal single-star fit every point has `comp == 1` and every
block has `cB == 0`, so this reduces to `KA * geom` — a bit-for-bit
no-op relative to the pre-SB2 code path.
"""
@inline _comp_rv(geom, comp::Integer, KA, cB) = (comp == 1 ? KA : cB) * geom

# A block subject to the planet-only hard priors — period ordering,
# dynamical stability, the per-planet eccentricity prior. The SB2 binary
# is EXCLUDED: a stellar companion is not label-interchangeable with the
# circumprimary planets, doesn't obey a planet ecc prior, and its
# planet–planet "stability" is not the relevant regime. It also has no
# single `K` (planet_K throws), so these gates must skip it.
@inline _is_ordered_planet(block::PlanetBlock) = has_K(block) && !is_sb2(block)

"""
    _external_prior_lp(theta, p_idx) -> T

The external priors (`config.external_priors`: per-planet eccentricity, K₁ and
mass-ratio priors, a stellar-density prior) that `rv_log_likelihood` adds to its value. They are
priors, not data: `model_stats` subtracts them to report the likelihood alone.
`-Inf` as soon as one is not finite.
"""
# A `JointNormalPrior`'s term: the Gaussian's log-density at the listed
# parameters, minus their own marginal log-priors, so that the Gaussian replaces
# those priors (see its docstring). The marginals are read from the layout's
# CURRENT priors, whose windows a re-chart may have moved; a wrapped angle's
# residual is the same in any window.
function _joint_normal_lp(jp::JointNormalPrior, theta::Theta{T}) where {T}
    L = theta.params.layout
    d = length(jp.names)
    q = zero(T)
    lm = zero(T)
    @inbounds for i in 1:d
        vi = L.name_to_idx[jp.names[i]]
        xi = theta.values[vi]
        u = findfirst(==(vi), L.unfrozen_idx)
        lm += logpdf(L.unfrozen_priors[u], xi)
        ri = _joint_resid(xi, jp.mean[i], jp.wrap[i])
        q += ri * jp.prec[i, i] * ri
        for j in (i + 1):d
            rj = _joint_resid(theta.values[L.name_to_idx[jp.names[j]]],
                              jp.mean[j], jp.wrap[j])
            q += 2 * ri * jp.prec[i, j] * rj
        end
    end
    isfinite(lm) || return convert(T, -Inf)
    return jp.lognorm - q / 2 - lm
end

@inline _joint_resid(x, μ, wrap::Bool) = wrap ? rem2pi(x - μ, RoundNearest) : x - μ

# K₁ (m/s) or q = M₂/M₁ of planet `k` for an external prior; `nothing` for a
# block without either (a PM-only planet).
function _external_K_q(theta::Theta, k::Int, quantity::Symbol)
    block = theta.params.layout.planet_blocks[k]
    if is_sb2(block)
        quantity === :q && return planet_K_A(theta, k) / planet_K_B(theta, k)
        return nothing                      # K_A is sampled: refused at build
    end
    has_K(block) || return nothing
    quantity === :K && return planet_K(theta, k)
    return planet_M_sec(theta, k) / astrom_M_pri(theta)
end

function _external_prior_lp(theta::Theta{T}, p_idx) where {T}
    lp_ext = zero(T)
    for ep in theta.params.config.external_priors
        if (ep.quantity === :K || ep.quantity === :q) && ep.per_planet
            for k in p_idx
                ep.planet == 0 || ep.planet == k || continue
                v = _external_K_q(theta, k, ep.quantity)
                v === nothing || (lp_ext += logpdf(ep.prior, v))
            end
        elseif ep.quantity === :ecc && ep.per_planet
            for k in p_idx
                ep.planet == 0 || ep.planet == k || continue
                _is_ordered_planet(theta.params.layout.planet_blocks[k]) || continue
                e, _ = planet_e_w(theta, k)
                lp_ext += logpdf(ep.prior, e)
            end
        elseif ep.quantity === :rho_s && !ep.per_planet
            lp_ext += logpdf(ep.prior, rho_s(theta))
        elseif ep.quantity === :joint_normal
            lp_ext += _joint_normal_lp(ep.prior, theta)
        end
        isfinite(lp_ext) || return convert(T, -Inf)
    end
    return lp_ext
end

"""
    rv_log_likelihood(theta::Theta{T}, data::Data) -> T

Gaussian log-likelihood of RV observations with composable noise models.
Includes stability check and external priors (not Enzyme-safe).
"""
function rv_log_likelihood(theta::Theta{T}, data::Data) where {T}
    ll = _rv_log_likelihood_core(theta, data)
    isfinite(ll) || return ll

    # --- Period ordering hard prior (canonical labeling) -------------
    # Fixed-dim: global P_k1 < P_k2 < ... (Brewer & Donovan 2015, Faria+
    # 2018 KIMA). Trans-dim: per MODE-GROUP over ACTIVE slots, paired
    # with `_sort_group_periods!` insertion births — see the ws-variant
    # for the full rationale.
    p_idx = planet_indices(theta)
    # Planet-only gates count/iterate real planets — the SB2 binary is
    # excluded via `_is_ordered_planet`.
    n_rv_planets = count(k -> _is_ordered_planet(theta.params.layout.planet_blocks[k]), p_idx)
    if theta.td === nothing
        if n_rv_planets >= 2
            prev_P = -Inf
            for k in p_idx
                _is_ordered_planet(theta.params.layout.planet_blocks[k]) || continue
                P_k = planet_P(theta, k)
                P_k > prev_P || return convert(T, -Inf)
                prev_P = P_k
            end
        end
    elseif theta.td.n_planets_active >= 2
        modes = theta.params.config.planet_modes
        for (ii, k) in enumerate(p_idx)
            _is_ordered_planet(theta.params.layout.planet_blocks[k]) || continue
            P_k = planet_P(theta, k)
            for jj in 1:(ii - 1)
                j = p_idx[jj]
                _is_ordered_planet(theta.params.layout.planet_blocks[j]) || continue
                modes[j] == modes[k] || continue
                planet_P(theta, j) < P_k || return convert(T, -Inf)
            end
        end
    end

    # --- Stability hard prior (uses sortperm — not Enzyme-safe) ------
    stab = theta.params.config.stability
    if stab === :mardling_aarseth
        _ma_stable(theta) || return convert(T, -Inf)
    elseif n_rv_planets >= 2 && stab !== :none && !isnan(theta.params.config.M_s)
        Ps = [planet_P(theta, k) for k in p_idx if _is_ordered_planet(theta.params.layout.planet_blocks[k])]
        Ks = [planet_K(theta, k) for k in p_idx if _is_ordered_planet(theta.params.layout.planet_blocks[k])]
        # `T[]` (not `Float64[]`) so `push!` accepts ForwardDiff.Dual
        # values when the chain is being differentiated by Pathfinder /
        # NUTS. With T = Float64 in the trans-dim PT path this is the
        # same shape as before.
        es_arr = T[]
        for k in p_idx
            _is_ordered_planet(theta.params.layout.planet_blocks[k]) || continue
            e, _ = planet_e_w(theta, k)
            push!(es_arr, e)
        end
        if !check_stability(Ps, Ks, es_arr, theta.params.config.M_s, stab)
            return convert(T, -Inf)
        end
    end

    # --- External priors (dynamic dispatch — not Enzyme-safe) --------
    lp_ext = _external_prior_lp(theta, p_idx)
    isfinite(lp_ext) || return convert(T, -Inf)

    # --- Astrometry log-likelihoods (relative + HGCA) ----------------
    # No-op when data.relastrom and data.hgca are both nothing.
    ll_astrom = astrom_log_likelihood(theta, data)
    isfinite(ll_astrom) || return convert(T, -Inf)

    # Indicator floor: zero unless an IndicatorFloor noise model is active
    # (it is in every fixed-dim HD 18599 config, not only trans-dim runs).
    ll_ifloor = indicator_floor_log_likelihood(theta, data)
    isfinite(ll_ifloor) || return convert(T, -Inf)

    # Measured mid-transit times (src/transit_times_likelihood.jl). Exactly
    # zero without `data.transit_times`. Here, beside the astrometry, so every
    # engine that reads this function gets it.
    ll_tt = transit_times_log_likelihood(theta, data)
    isfinite(ll_tt) || return convert(T, -Inf)

    # CCF line profiles (src/ccf_likelihood.jl); exactly zero without them.
    ll_ccf = ccf_log_likelihood(theta, data)
    isfinite(ll_ccf) || return convert(T, -Inf)

    return ll + lp_ext + ll_astrom + ll_ifloor + ll_tt + ll_ccf
end

"""
    _rv_log_likelihood_core(theta::Theta{T}, data::Data) -> T

Core RV log-likelihood (Enzyme-safe). No stability check, no external priors.
Called directly by `_logdensity_for_enzyme`.
"""
# Enzyme-safe entry: checks for noise models, dispatches accordingly.
#
# The γ marginalization lives only in the no-noise path. Params refuses it
# with any RV-channel noise model, so under it every noise model there is is a
# photometry one, which the RV likelihood does not read: such a fit takes the
# no-noise path too, or γ would be held at its frozen slot instead of
# marginalized.
function _rv_log_likelihood_core(theta::Theta{T}, data::Data) where {T}
    nm = theta.params.config.noise_models
    if isempty(nm) || theta.params.config.parametrization.marginalize_gamma
        return _rv_ll_no_noise(theta, data)
    else
        return _rv_ll_with_noise(theta, data, nm)
    end
end

# RV log-likelihood without noise models. Enzyme-safe: no abstract iteration.
function _rv_ll_no_noise(theta::Theta{T}, data::Data) where {T}
    parametrization = theta.params.config.parametrization
    kplanet = n_p(theta)
    t_ref   = data.t_ref
    n_obs   = length(data.t_rv)
    two_pi  = T(2π)

    # --- L6: Decode all planets ONCE ---------------------------------
    p_idx = planet_indices(theta)
    n_rv_planets = 0
    for k in p_idx
        if has_rv(theta.params.config.planet_modes[k])
            n_rv_planets += 1
        end
    end

    Ps  = Vector{T}(undef, n_rv_planets)
    Ks  = Vector{T}(undef, n_rv_planets)   # amplitude seen by component A (K, or K_A)
    cBs = Vector{T}(undef, n_rv_planets)   # component-B coefficient (0, or −K_B)
    es  = Vector{T}(undef, n_rv_planets)
    ws  = Vector{T}(undef, n_rv_planets)
    Tps = Vector{T}(undef, n_rv_planets)
    Tprs = Vector{T}(undef, n_rv_planets)   # Tp - t_ref (anchor_to_tp_rel)

    j = 0
    for k in p_idx
        block = theta.params.layout.planet_blocks[k]
        has_rv(theta.params.config.planet_modes[k]) || continue
        j += 1
        Ps[j]  = planet_P(theta, k)
        if block isa SB2Block
            Ks[j]  = planet_K_A(theta, k)
            cBs[j] = -planet_K_B(theta, k)
        else
            Ks[j]  = planet_K(theta, k)
            cBs[j] = zero(T)
        end
        e, w   = planet_e_w(theta, k)
        (e < 0 || e >= 1) && return convert(T, -Inf)
        es[j]  = e
        ws[j]  = w
        ta = planet_time_anchor(theta, k)
        Tps[j] = anchor_to_tp(parametrization.time, ta, Ps[j], e, w, t_ref,
                              parametrization.t_ref_c)
        Tprs[j] = anchor_to_tp_rel(parametrization.time, ta, Ps[j], e, w, t_ref,
                                    parametrization.t_ref_c)
    end

    # --- Decode trend (once) -----------------------------------------
    trend_dvdt, trend_curv = rv_trend_coeffs(theta)

    # --- Decode Rossiter-McLaughlin state (once) ---------------------
    n_rm, rm_state = _decode_rm_state(theta, p_idx, Ps; t_ref = t_ref)
    n_rm == -1 && return convert(T, -Inf)   # RM enabled but M_s/R_s missing

    # --- Stage 1: Build predictions + variances -----------------------
    # When γ-marginalization is on, the systemic offset γ is integrated
    # analytically (see `_rv_ll_gamma_marginalized`), so it is OMITTED
    # from the per-point mean here.
    marg_γ = parametrization.marginalize_gamma
    predictions = Vector{T}(undef, n_obs)
    variances   = Vector{T}(undef, n_obs)

    @inbounds for i in 1:n_obs
        t       = data.t_rv[i]
        obs_err = data.rv_err[i]
        ins_idx = data.rv_inst[i]

        dt_i  = t - t_ref
        pred  = _rv_trend_term(zero(T), trend_dvdt, trend_curv, dt_i)
        marg_γ || (pred += rv_gamma(theta, ins_idx))

        # No noise models in this path — skip activity decorrelation

        # Keplerian contributions (SB2-gated via _comp_rv: primary sees
        # K_A / planet K; secondary sees −K_B / nothing)
        comp = data.rv_comp[i]
        for j in 1:n_rv_planets
            M = two_pi * (dt_i - Tprs[j]) / Ps[j]
            E = kepler_solve(M, es[j])
            f = true_anomaly(E, es[j])
            geom = cos(f + ws[j]) + es[j] * cos(ws[j])
            pred += _comp_rv(geom, comp, Ks[j], cBs[j])
        end

        # Rossiter-McLaughlin during in-transit windows — component A only
        # (the RM anomaly lives in the primary's deblended lines)
        (n_rm > 0 && comp == 1) && (pred += rm_contribution(t, n_rm, rm_state,
                                                Ps, es, ws, Tps, ins_idx))

        sigma = rv_sigma(theta, ins_idx)
        predictions[i] = pred
        var_i = obs_err * obs_err + sigma * sigma

        # No noise models — no activity jitter

        variances[i] = var_i
    end

    # No noise: straight to white-noise likelihood
    residuals = Vector{T}(undef, n_obs)
    @inbounds for i in 1:n_obs
        residuals[i] = data.rv[i] - predictions[i]
    end

    if marg_γ
        return _rv_ll_gamma_marginalized(residuals, variances, data.rv_inst,
                                          theta.params.layout.systemic.rv_gamma,
                                          n_obs, two_pi)
    end

    return _white_noise_ll(residuals, variances, two_pi)
end

# =====================================================================
# Workspace-aware paths (zero-allocation for PT hot loop)
# =====================================================================

# Forward-declare the workspace type (defined in samplers/rjmcmc.jl,
# included after this file).  We only need the name for dispatch; the
# struct fields are accessed generically.
# NOTE: PTWorkspace is defined later in the include order.  Julia
# allows adding methods to a function after the struct is defined as
# long as the method is called after both are loaded.  We therefore
# gate these methods behind `@eval` at module init time — but that is
# ugly.  Instead, we just forward-reference the struct: the method
# bodies will be compiled when first called, at which point the struct
# is fully defined.

"""
    _rv_ll_no_noise(theta, data, ws::PTWorkspace) -> T

Workspace-aware RV log-likelihood without noise models.  Reuses
pre-allocated buffers from `ws` instead of heap-allocating per call.
Functionally identical to `_rv_ll_no_noise(theta, data)`.
"""
function _rv_ll_no_noise(theta::Theta{T}, data::Data, ws) where {T}
    parametrization = theta.params.config.parametrization
    t_ref   = data.t_ref
    n_obs   = length(data.t_rv)
    two_pi  = T(2π)

    # --- Decode all planets ONCE (into pre-allocated buffers) --------
    p_idx = planet_indices(theta)
    n_rv_planets = 0
    for k in p_idx
        if has_rv(theta.params.config.planet_modes[k])
            n_rv_planets += 1
        end
    end

    Ps  = ws.planet_Ps
    Ks  = ws.planet_Ks
    cBs = ws.planet_cBs   # component-B coefficient (0, or −K_B for SB2)
    es  = ws.planet_es
    ws_buf = ws.planet_ws
    Tps = ws.planet_Tps
    Tprs = ws.planet_Tprs

    j = 0
    for k in p_idx
        block = theta.params.layout.planet_blocks[k]
        has_rv(theta.params.config.planet_modes[k]) || continue
        j += 1
        Ps[j]  = planet_P(theta, k)
        if block isa SB2Block
            Ks[j]  = planet_K_A(theta, k)
            cBs[j] = -planet_K_B(theta, k)
        else
            Ks[j]  = planet_K(theta, k)
            cBs[j] = zero(T)
        end
        e, w   = planet_e_w(theta, k)
        (e < 0 || e >= 1) && return convert(T, -Inf)
        es[j]  = e
        ws_buf[j] = w
        ta = planet_time_anchor(theta, k)
        Tps[j] = anchor_to_tp(parametrization.time, ta, Ps[j], e, w, t_ref,
                              parametrization.t_ref_c)
        Tprs[j] = anchor_to_tp_rel(parametrization.time, ta, Ps[j], e, w, t_ref,
                                    parametrization.t_ref_c)
    end

    # --- Per-planet RV-velocity cache. ------------------------------
    # Refresh stale rows only. For each planet, hoist the orbit-
    # constant precomputes (sin/cos(ω), e·cos(ω), 2π/P, √(1-e²)) out of
    # the per-time loop, and use the half-angle identity to skip the
    # atan in true_anomaly + the second cos(f+ω) call:
    #   cos(f+ω) = cos f · cos ω − sin f · sin ω,
    #   cos f = (cos E − e) / (1 − e cos E),
    #   sin f = √(1−e²) · sin E / (1 − e cos E).
    # Saves ~70 ns/point/planet on cache miss; 100% saved on cache hit.
    rv_cache = ws.rv_vel_cache
    rv_hash  = ws.rv_vel_hash
    @inbounds for j in 1:n_rv_planets
        Pj, Kj, ej, ωj, Tprj = Ps[j], Ks[j], es[j], ws_buf[j], Tprs[j]
        cBj = cBs[j]
        # cBj MUST enter the hash: for an SB2 block the cached per-point
        # contribution depends on K_B (via cBj = −K_B), so a K_B-only move
        # has to invalidate the row. `data.rv_comp` is a fixed data
        # property (never changes between calls) so it stays out of the key.
        h = hash(Pj, hash(Kj, hash(cBj, hash(ej, hash(ωj, hash(Tprj))))))
        if rv_hash[j] != h
            one_minus_e2  = 1 - ej * ej
            sqrt_1_me2    = sqrt(one_minus_e2)
            sinω, cosω    = sincos(ωj)
            e_cos_ω       = ej * cosω
            two_pi_over_P = two_pi / Pj
            for i in 1:n_obs
                t = data.t_rv[i]
                M = two_pi_over_P * ((t - t_ref) - Tprj)
                E = kepler_solve(M, ej)
                sinE, cosE = sincos(E)
                denom = 1 - ej * cosE
                cosf  = (cosE - ej) / denom
                sinf  = sqrt_1_me2 * sinE / denom
                cos_fpω = cosf * cosω - sinf * sinω
                # Bake the component sign/amplitude into the cache HERE — the
                # accumulation loop below just sums rows, so the physics must
                # be resolved at fill time.
                rv_cache[j, i] = _comp_rv(cos_fpω + e_cos_ω, data.rv_comp[i], Kj, cBj)
            end
            rv_hash[j] = h
        end
    end

    # --- Decode trend (once) -----------------------------------------
    trend_dvdt, trend_curv = rv_trend_coeffs(theta)

    # --- Decode RM state (once) --------------------------------------
    n_rm, rm_state = _decode_rm_state(theta, p_idx, Ps; t_ref = t_ref)
    n_rm == -1 && return convert(T, -Inf)
    ow = n_rm > 0 ? _rv_orbit_work!(ws, data) : nothing
    n_rm > 0 && _refresh_rm_phase!(ow, n_rm, rm_state, Ps, es, ws_buf, Tps)

    # --- Stage 1: Build predictions + variances (reuse buffers) ------
    # γ-marginalization: omit the systemic offset from the per-point
    # mean (integrated analytically in `_rv_ll_gamma_marginalized`).
    marg_γ = parametrization.marginalize_gamma
    predictions = ws.predictions
    variances   = ws.variances

    @inbounds for i in 1:n_obs
        t       = data.t_rv[i]
        obs_err = data.rv_err[i]
        ins_idx = data.rv_inst[i]

        dt_i  = t - t_ref
        pred  = _rv_trend_term(zero(T), trend_dvdt, trend_curv, dt_i)
        marg_γ || (pred += rv_gamma(theta, ins_idx))

        # Cache rows already carry the SB2 component gating (baked at fill).
        for j in 1:n_rv_planets
            pred += rv_cache[j, i]
        end

        # RM — component A only.
        (n_rm > 0 && data.rv_comp[i] == 1) &&
            (pred += _rm_contribution_cached(ow, i, n_rm, rm_state, es,
                                             view(ws_buf, 1:n_rv_planets), ins_idx))

        sigma = rv_sigma(theta, ins_idx)
        predictions[i] = pred
        var_i = obs_err * obs_err + sigma * sigma
        variances[i] = var_i
    end

    # No noise: straight to white-noise likelihood (reuse residuals buffer)
    residuals = ws.residuals
    @inbounds for i in 1:n_obs
        residuals[i] = data.rv[i] - predictions[i]
    end

    if marg_γ
        return _rv_ll_gamma_marginalized(view(residuals, 1:n_obs),
                                          view(variances, 1:n_obs),
                                          data.rv_inst,
                                          theta.params.layout.systemic.rv_gamma,
                                          n_obs, two_pi)
    end

    return _white_noise_ll_views(residuals, variances, n_obs, two_pi)
end

"""
    _rv_ll_with_noise(theta, data, noise_models, ws) -> T

Workspace-aware RV log-likelihood WITH noise models.  Reuses
pre-allocated buffers from `ws`.
"""
function _rv_ll_with_noise(theta::Theta{T}, data::Data,
                            noise_models::Vector{<:NoiseModel}, ws) where {T}
    parametrization = theta.params.config.parametrization
    t_ref = data.t_ref
    n_obs = length(data.t_rv)
    two_pi = T(2π)

    p_idx = planet_indices(theta)
    n_rv_planets = 0
    for k in p_idx
        has_rv(theta.params.config.planet_modes[k]) && (n_rv_planets += 1)
    end

    Ps  = ws.planet_Ps
    Ks  = ws.planet_Ks
    cBs = ws.planet_cBs   # component-B coefficient (0, or −K_B for SB2)
    es  = ws.planet_es
    ws_buf = ws.planet_ws
    Tps = ws.planet_Tps
    Tprs = ws.planet_Tprs

    j = 0
    for k in p_idx
        block = theta.params.layout.planet_blocks[k]
        has_rv(theta.params.config.planet_modes[k]) || continue
        j += 1
        Ps[j] = planet_P(theta, k)
        if block isa SB2Block
            Ks[j] = planet_K_A(theta, k); cBs[j] = -planet_K_B(theta, k)
        else
            Ks[j] = planet_K(theta, k); cBs[j] = zero(T)
        end
        e, w = planet_e_w(theta, k)
        (e < 0 || e >= 1) && return convert(T, -Inf)
        es[j] = e; ws_buf[j] = w
        ta = planet_time_anchor(theta, k)
        Tps[j] = anchor_to_tp(parametrization.time, ta, Ps[j], e, w, t_ref,
                              parametrization.t_ref_c)
        Tprs[j] = anchor_to_tp_rel(parametrization.time, ta, Ps[j], e, w, t_ref,
                                    parametrization.t_ref_c)
    end

    trend_dvdt, trend_curv = rv_trend_coeffs(theta)

    # --- RM state (once) ---------------------------------------------
    n_rm, rm_state = _decode_rm_state(theta, p_idx, Ps; t_ref = t_ref)
    n_rm == -1 && return convert(T, -Inf)

    # --- Orbital phases, kept across calls (see RVOrbitWork) ---------
    ow = _rv_orbit_work!(ws, data)
    _refresh_kepler!(ow, n_rv_planets, Ps, es, ws_buf, Tprs, t_ref, two_pi)
    n_rm > 0 && _refresh_rm_phase!(ow, n_rm, rm_state, Ps, es, ws_buf, Tps)

    predictions = ws.predictions
    variances = ws.variances
    # ActivityDecorrelation / ActivityJitter / ErrorScale slots, resolved once.
    sl = _modifier_slots!(ws.rv_noise.mods, theta, data, noise_models)

    @inbounds for i in 1:n_obs
        t = data.t_rv[i]; obs_err = data.rv_err[i]; ins_idx = data.rv_inst[i]
        gamma = rv_gamma(theta, ins_idx)
        dt_i = t - t_ref
        pred = _rv_trend_term(gamma, trend_dvdt, trend_curv, dt_i)

        for (nm_idx, nm) in enumerate(noise_models)
            is_noise_model_active(theta, nm_idx) || continue
            if nm isa ActivityDecorrelation
                pred = _ad_term(pred, theta, data, nm, sl, nm_idx, ins_idx, i)
            end
        end

        comp = data.rv_comp[i]
        for jj in 1:n_rv_planets
            pred += _comp_rv(ow.kep_geom[jj, i], comp, Ks[jj], cBs[jj])
        end

        (n_rm > 0 && comp == 1) &&
            (pred += _rm_contribution_cached(ow, i, n_rm, rm_state, es,
                                             view(ws_buf, 1:n_rv_planets), ins_idx))

        sigma = rv_sigma(theta, ins_idx)
        predictions[i] = pred
        var_i = obs_err * obs_err + sigma * sigma

        for (nm_idx, nm) in enumerate(noise_models)
            is_noise_model_active(theta, nm_idx) || continue
            if nm isa ActivityJitter
                var_i = _aj_variance(obs_err * obs_err, theta, data, nm, sl, nm_idx, ins_idx, i)
            elseif nm isa ErrorScale && sl.es_cov[nm_idx][ins_idx]
                # Multiplicative error-scale REPLACES additive jitter: f²·σ_formal²
                # (whenever it covers this instrument — independent of the drawn f).
                var_i = _es_variance(obs_err, theta, nm, sl, nm_idx, ins_idx)
            end
        end
        variances[i] = var_i
    end

    # Compute residuals in-place
    residuals = ws.residuals
    @inbounds for i in 1:n_obs
        residuals[i] = data.rv[i] - predictions[i]
    end

    return _apply_noise_and_eval(theta, data, predictions, residuals,
                                  variances, noise_models, two_pi, ws)
end

"""
    _rv_log_likelihood_core(theta, data, ws) -> T

Workspace-aware core RV log-likelihood dispatcher.
"""
function _rv_log_likelihood_core(theta::Theta{T}, data::Data, ws) where {T}
    nm = theta.params.config.noise_models
    # γ marginalization: the no-noise path, as in the method above.
    if isempty(nm) || theta.params.config.parametrization.marginalize_gamma
        return _rv_ll_no_noise(theta, data, ws)
    else
        return _rv_ll_with_noise(theta, data, nm, ws)
    end
end

"""
    rv_log_likelihood(theta, data, ws) -> T

Workspace-aware top-level RV log-likelihood.  Includes stability
check and external priors, using pre-allocated buffers from `ws`.
"""
function rv_log_likelihood(theta::Theta{T}, data::Data, ws) where {T}
    ll = _rv_log_likelihood_core(theta, data, ws)
    isfinite(ll) || return ll

    # --- Period ordering hard prior (canonical labeling) -------------
    # Fixed-dim: global P_k1 < P_k2 < ... over RV planets (label-switching
    # breaker). Trans-dim: per MODE-GROUP ordering over ACTIVE slots —
    # births insert into period order (`_sort_group_periods!`), deaths
    # can't disorder, and this gate rejects within-model moves that
    # would, so the chain stays on one canonical labeling and the k!
    # permutation degeneracy is broken without inflating the evidence.
    # A naive global slot-order gate under trans-dim hard-rejected any
    # short-period planet born after longer ones (WASP-47 e after b+d:
    # every birth was -Inf regardless of fit; Np=4 pinned at 0.00).
    p_idx = planet_indices(theta)
    # `n_rv_buf` counts every RV-emitting block — it matches the length of the
    # decode buffers filled by the core (SB2 binary INCLUDED). `n_planet_gate`
    # counts real planets only (SB2 excluded) and drives the planet-only
    # hard priors below.
    n_rv_buf = count(k -> has_rv(theta.params.config.planet_modes[k]), p_idx)
    n_planet_gate = count(k -> _is_ordered_planet(theta.params.layout.planet_blocks[k]), p_idx)
    if theta.td === nothing
        if n_planet_gate >= 2
            prev_P = -Inf
            for k in p_idx
                _is_ordered_planet(theta.params.layout.planet_blocks[k]) || continue
                P_k = planet_P(theta, k)
                P_k > prev_P || return convert(T, -Inf)
                prev_P = P_k
            end
        end
    elseif theta.td.n_planets_active >= 2
        modes = theta.params.config.planet_modes
        for (ii, k) in enumerate(p_idx)
            _is_ordered_planet(theta.params.layout.planet_blocks[k]) || continue
            P_k = planet_P(theta, k)
            for jj in 1:(ii - 1)
                j = p_idx[jj]
                _is_ordered_planet(theta.params.layout.planet_blocks[j]) || continue
                modes[j] == modes[k] || continue
                planet_P(theta, j) < P_k || return convert(T, -Inf)
            end
        end
    end

    # --- Stability hard prior (workspace-aware) ----------------------
    stab = theta.params.config.stability
    if stab === :mardling_aarseth
        _ma_stable(theta) || return convert(T, -Inf)
    elseif n_planet_gate >= 2 && stab !== :none && !isnan(theta.params.config.M_s)
        if n_planet_gate == n_rv_buf &&
           all(k -> has_rv(theta.params.config.planet_modes[k]), p_idx)
            # Fast path: the pre-filled buffers are all planets, with no
            # AS_ONLY companion omitted from the RV decode.
            Ps_v  = @view ws.planet_Ps[1:n_rv_buf]
            Ks_v  = @view ws.planet_Ks[1:n_rv_buf]
            es_v  = @view ws.planet_es[1:n_rv_buf]
            ord_v = @view ws.stab_order[1:n_rv_buf]
            mas_v = @view ws.stab_masses[1:n_rv_buf]
            sma_v = @view ws.stab_sma[1:n_rv_buf]
            if !check_stability(Ps_v, Ks_v, es_v, theta.params.config.M_s, stab,
                                ord_v, mas_v, sma_v)
                return convert(T, -Inf)
            end
        else
            # SB2 or AS_ONLY present: the RV buffers are not the planet-only
            # stability inputs. Decode all real planets, including AS_ONLY.
            Ps_s = [planet_P(theta, k) for k in p_idx if _is_ordered_planet(theta.params.layout.planet_blocks[k])]
            Ks_s = [planet_K(theta, k) for k in p_idx if _is_ordered_planet(theta.params.layout.planet_blocks[k])]
            es_s = T[]
            for k in p_idx
                _is_ordered_planet(theta.params.layout.planet_blocks[k]) || continue
                e, _ = planet_e_w(theta, k)
                push!(es_s, e)
            end
            if !check_stability(Ps_s, Ks_s, es_s, theta.params.config.M_s, stab)
                return convert(T, -Inf)
            end
        end
    end

    # --- External priors (dynamic dispatch) --------------------------
    lp_ext = _external_prior_lp(theta, p_idx)
    isfinite(lp_ext) || return convert(T, -Inf)

    # --- Astrometry log-likelihoods (relative + HGCA) ----------------
    # No-op when data.relastrom and data.hgca are both nothing. The IAD
    # residual vector comes from the workspace.
    ll_astrom = astrom_log_likelihood(theta, data; iad_r = ws.iad_r)
    isfinite(ll_astrom) || return convert(T, -Inf)

    # Indicator floor: zero unless an IndicatorFloor noise model is active.
    # It is active in every fixed-dim HD 18599 config, not only in trans-dim
    # selections, so this path uses the workspace method (no allocation;
    # agrees with the generic method to ≲ 1e-12 in the kernel, see there).
    ll_ifloor = indicator_floor_log_likelihood(theta, data, ws)
    isfinite(ll_ifloor) || return convert(T, -Inf)

    # Measured mid-transit times; exactly zero without them (see the method
    # above).
    ll_tt = transit_times_log_likelihood(theta, data)
    isfinite(ll_tt) || return convert(T, -Inf)

    # CCF line profiles (src/ccf_likelihood.jl); exactly zero without them.
    ll_ccf = ccf_log_likelihood(theta, data)
    isfinite(ll_ccf) || return convert(T, -Inf)

    return ll + lp_ext + ll_astrom + ll_ifloor + ll_tt + ll_ccf
end

"""
    _white_noise_ll_views(residuals, variances, n, two_pi) -> T

White-noise log-likelihood operating on views/sub-arrays.
Uses an explicit length `n` rather than `eachindex`.
"""
function _white_noise_ll_views(residuals, variances, n::Int, two_pi)
    total = zero(eltype(residuals))
    @inbounds for i in 1:n
        total += -(log(two_pi * variances[i]) + residuals[i]^2 / variances[i]) / 2
    end
    return total
end


# RV log-likelihood WITH noise models. Not Enzyme-safe.
function _rv_ll_with_noise(theta::Theta{T}, data::Data,
                            noise_models::Vector{<:NoiseModel}) where {T}
    parametrization = theta.params.config.parametrization
    t_ref = data.t_ref
    n_obs = length(data.t_rv)
    two_pi = T(2π)

    p_idx = planet_indices(theta)
    n_rv_planets = 0
    for k in p_idx
        has_rv(theta.params.config.planet_modes[k]) && (n_rv_planets += 1)
    end

    Ps  = Vector{T}(undef, n_rv_planets)
    Ks  = Vector{T}(undef, n_rv_planets)
    cBs = Vector{T}(undef, n_rv_planets)   # component-B coefficient (0, or −K_B for SB2)
    es  = Vector{T}(undef, n_rv_planets)
    ws  = Vector{T}(undef, n_rv_planets)
    Tps = Vector{T}(undef, n_rv_planets)
    Tprs = Vector{T}(undef, n_rv_planets)   # Tp - t_ref (anchor_to_tp_rel)

    j = 0
    for k in p_idx
        block = theta.params.layout.planet_blocks[k]
        has_rv(theta.params.config.planet_modes[k]) || continue
        j += 1
        Ps[j] = planet_P(theta, k)
        if block isa SB2Block
            Ks[j] = planet_K_A(theta, k); cBs[j] = -planet_K_B(theta, k)
        else
            Ks[j] = planet_K(theta, k); cBs[j] = zero(T)
        end
        e, w = planet_e_w(theta, k)
        (e < 0 || e >= 1) && return convert(T, -Inf)
        es[j] = e; ws[j] = w
        ta = planet_time_anchor(theta, k)
        Tps[j] = anchor_to_tp(parametrization.time, ta, Ps[j], e, w, t_ref,
                              parametrization.t_ref_c)
        Tprs[j] = anchor_to_tp_rel(parametrization.time, ta, Ps[j], e, w, t_ref,
                                    parametrization.t_ref_c)
    end

    trend_dvdt, trend_curv = rv_trend_coeffs(theta)

    # --- RM state (once) ---------------------------------------------
    n_rm, rm_state = _decode_rm_state(theta, p_idx, Ps; t_ref = t_ref)
    n_rm == -1 && return convert(T, -Inf)

    predictions = Vector{T}(undef, n_obs)
    variances = Vector{T}(undef, n_obs)
    # ActivityDecorrelation / ActivityJitter / ErrorScale slots, once per call.
    sl = _modifier_slots!(RVModifierSlots(), theta, data, noise_models)

    @inbounds for i in 1:n_obs
        t = data.t_rv[i]; obs_err = data.rv_err[i]; ins_idx = data.rv_inst[i]
        gamma = rv_gamma(theta, ins_idx)
        dt_i = t - t_ref
        pred = _rv_trend_term(gamma, trend_dvdt, trend_curv, dt_i)

        for (nm_idx, nm) in enumerate(noise_models)
            is_noise_model_active(theta, nm_idx) || continue
            if nm isa ActivityDecorrelation
                pred = _ad_term(pred, theta, data, nm, sl, nm_idx, ins_idx, i)
            end
        end

        comp = data.rv_comp[i]
        for jj in 1:n_rv_planets
            M = two_pi * (dt_i - Tprs[jj]) / Ps[jj]
            E = kepler_solve(M, es[jj])
            f = true_anomaly(E, es[jj])
            geom = cos(f + ws[jj]) + es[jj] * cos(ws[jj])
            pred += _comp_rv(geom, comp, Ks[jj], cBs[jj])
        end

        (n_rm > 0 && comp == 1) && (pred += rm_contribution(t, n_rm, rm_state,
                                                Ps, es, ws, Tps, ins_idx))

        sigma = rv_sigma(theta, ins_idx)
        predictions[i] = pred
        var_i = obs_err * obs_err + sigma * sigma

        for (nm_idx, nm) in enumerate(noise_models)
            is_noise_model_active(theta, nm_idx) || continue
            if nm isa ActivityJitter
                var_i = _aj_variance(obs_err * obs_err, theta, data, nm, sl, nm_idx, ins_idx, i)
            elseif nm isa ErrorScale && sl.es_cov[nm_idx][ins_idx]
                # Multiplicative error-scale REPLACES additive jitter: f²·σ_formal²
                # (whenever it covers this instrument — independent of the drawn f).
                var_i = _es_variance(obs_err, theta, nm, sl, nm_idx, ins_idx)
            end
        end
        variances[i] = var_i
    end

    return _apply_noise_and_eval(theta, data, predictions, residuals_from(data, predictions),
                                  variances, noise_models, two_pi)
end

function residuals_from(data::Data, predictions::Vector{T}) where {T}
    r = Vector{T}(undef, length(predictions))
    @inbounds for i in eachindex(r)
        r[i] = data.rv[i] - predictions[i]
    end
    return r
end

# Apply noise models and evaluate likelihood.
# RV channel only — phot-channel noise models (AR/MA/GP) are routed
# through `transit_log_likelihood`. AR/MA dispatch on `noise_channel`,
# so we only apply the `:rv`-channel ones here. GP routing (global vs
# per-instrument) is handled by `_eval_channel_likelihood`.
#
# When an `ActivityGP` (multivariate Rajpaul) is active, we route the
# RV+indicator joint covariance through a separate path that produces
# one joint Gaussian log-likelihood over all channels at once. The
# AR step (Stage-1 prediction adjustment) still runs in that case;
# MA / single-channel GP do not (composition rule documented in
# `validate_noise_models`).
#
# `ws` is the caller's PTWorkspace on the sampler path (nothing otherwise).
# It lends scratch to the RV-channel GP, and the ActivityGP solver takes its
# buffers from it.
function _apply_noise_and_eval(theta::Theta{T}, data, predictions, residuals,
                                variances, noise_models, two_pi,
                                ws = nothing) where {T}
    for (nm_idx, nm) in enumerate(noise_models)
        is_noise_model_active(theta, nm_idx) || continue
        if nm isa ARModel && noise_channel(nm) === :rv
            apply_ar!(predictions, data.t_rv, data.rv_inst, theta, nm)
        end
    end

    @inbounds for i in eachindex(residuals)
        residuals[i] = data.rv[i] - predictions[i]
    end

    # Multivariate-GP (Rajpaul) routing. Two cases supported:
    #
    # (1) One active ActivityGP with `instruments = []` (global) →
    #     joint LL over ALL RV + the configured indicators.
    # (2) Any number of active ActivityGPs with non-empty, pairwise-
    #     disjoint `instruments` lists → per-instrument-group joint LL,
    #     summed. RV instruments NOT covered by any AGP fall back to
    #     the standard white-noise / celerite path.
    # (No active ActivityGP -- every fit without one -- reads a shared empty
    # list instead of allocating one; neither list is ever mutated.)
    agp_list = _active_activity_gp(theta, noise_models) === nothing ? _NO_ACTIVITY_GPS :
               _active_activity_gps(theta, noise_models)
    # indicators_only AGPs score ONLY the indicator block log p(y_I|θ);
    # the RV path continues below (white noise / celerite) as if no GP
    # were registered, and the indicator term is ADDED to whichever
    # branch returns. Used for the chain-rule evidence
    # log Z_cond = log Z(joint) − log Z(indicators_only).
    ind_only_ll = zero(T)
    if !isempty(agp_list)
        kept = ActivityGP[]
        for agp in agp_list
            if agp.indicators_only
                lli = _activity_gp_joint_ll(theta, data, predictions,
                                              variances, agp, ws)
                isfinite(lli) || return convert(T, -Inf)
                ind_only_ll += lli
            else
                push!(kept, agp)
            end
        end
        agp_list = kept
    end
    if !isempty(agp_list)
        # The ActivityGP joint path does not compose with AdditiveCovariance
        # (NightlyOffset / HarmonicBlock) — those terms would be silently
        # dropped. Fail loud instead (−Inf) so no state is silently wrong; the
        # default menu excludes this combo, so it only bites hand-built configs.
        for (j, nm2) in enumerate(noise_models)
            nm2 isa AdditiveCovariance && is_noise_model_active(theta, j) &&
                return convert(T, -Inf)
        end
        # Detect mode.
        global_agp = nothing
        scoped_agps = ActivityGP[]
        for agp in agp_list
            if isempty(agp.instruments)
                global_agp = agp
            else
                push!(scoped_agps, agp)
            end
        end
        if global_agp !== nothing && isempty(scoped_agps)
            return ind_only_ll +
                   _activity_gp_joint_ll(theta, data, predictions,
                                            variances, global_agp, ws)
        elseif global_agp === nothing && !isempty(scoped_agps)
            return ind_only_ll +
                   _activity_gp_scoped_ll(theta, data, predictions,
                                            residuals, variances, scoped_agps,
                                            noise_models, two_pi)
        else
            # Both global AND scoped AGP active — composition rule
            # already rejected by `validate_noise_models`, but be safe.
            return convert(T, -Inf)
        end
    end

    for (nm_idx, nm) in enumerate(noise_models)
        is_noise_model_active(theta, nm_idx) || continue
        if nm isa MAModel && noise_channel(nm) === :rv
            apply_ma!(residuals, data.t_rv, data.rv_inst, theta, nm)
        end
    end

    # With a sampler workspace the channel is scored in its scratch (see
    # `_eval_channel_likelihood(..., ws)`): the instrument-restricted GPs in
    # the workspace's channel scratch, a global GP in its RV-noise scratch;
    # same arithmetic.
    ch_ll = ws === nothing ?
        _eval_channel_likelihood(theta, residuals, variances, data.t_rv,
                                 data.rv_inst, :rv, two_pi) :
        _eval_channel_likelihood(theta, residuals, variances, data.t_rv,
                                 data.rv_inst, :rv, two_pi, ws)
    return ind_only_ll + ch_ll
end

const _NO_ACTIVITY_GPS = ActivityGP[]

# ---------------------------------------------------------------------
# Orbital phases of the RV epochs, kept across calls
# ---------------------------------------------------------------------
#
# The Keplerian and the RM anomaly both start from Kepler's equation and the
# true anomaly at every RV epoch, every call -- 45% of the NGTS-33 velocity
# term, though P, the transit time, e and ω are fixed there and those
# numbers never change. The workspace keeps, per planet, cos(f + ω) + e cos ω
# for the Keplerian and (cos f, cos(f + ω), sin(f + ω)) for the RM, keyed on
# the exact bits of the orbit elements they were computed from, and
# recomputes a planet's row only when one of those changes. The values are
# the same expressions on the same inputs, so the same bits.

"""Orbital-phase scratch of the workspace RV likelihood; see `_refresh_kepler!`."""
mutable struct RVOrbitWork
    t::Vector{Float64}                  # the epochs (data.t_rv, by identity)
    comp::Vector{Int}                   # their components (data.rv_comp, by identity)
    kep_key::Vector{NTuple{4,UInt64}}   # per planet: bits of (P, e, ω, Tp - t_ref)
    kep_ok::Vector{Bool}
    kep_geom::Matrix{Float64}           # planet x epoch: cos(f + ω) + e cos ω
    rm_key::Vector{NTuple{6,UInt64}}    # per RM planet: bits of its phase inputs
    rm_ok::Vector{Bool}
    rm_cosf::Matrix{Float64}            # RM planet x epoch
    rm_cosfw::Matrix{Float64}
    rm_sinfw::Matrix{Float64}
end

function RVOrbitWork(t::Vector{Float64}, comp::Vector{Int}, nk::Int)
    n = length(t)
    z4 = (UInt64(0), UInt64(0), UInt64(0), UInt64(0))
    z6 = (UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0), UInt64(0))
    return RVOrbitWork(t, comp, fill(z4, nk), fill(false, nk), zeros(nk, n),
                       fill(z6, nk), fill(false, nk), zeros(nk, n), zeros(nk, n),
                       zeros(nk, n))
end

_bits(x::Float64) = reinterpret(UInt64, x)

# The Keplerian geometry of every epoch for planets 1:n, as the RV loop
# computes it, refreshed where a planet's (P, e, ω, Tp - t_ref) changed. `Tprs` are
# the periastron times from `t_ref` (anchor_to_tp_rel).
function _refresh_kepler!(ow::RVOrbitWork, n::Int, Ps, es, ωs, Tprs, t_ref::Float64,
                          two_pi::Float64)
    t = ow.t
    @inbounds for jj in 1:n
        key = (_bits(Ps[jj]), _bits(es[jj]), _bits(ωs[jj]), _bits(Tprs[jj]))
        (ow.kep_ok[jj] && ow.kep_key[jj] == key) && continue
        for i in eachindex(t)
            M = two_pi * ((t[i] - t_ref) - Tprs[jj]) / Ps[jj]
            E = kepler_solve(M, es[jj])
            f = true_anomaly(E, es[jj])
            ow.kep_geom[jj, i] = cos(f + ωs[jj]) + es[jj] * cos(ωs[jj])
        end
        ow.kep_key[jj] = key
        ow.kep_ok[jj] = true
    end
    return ow
end

# The RM phase of every component-A epoch for RM planets 1:n_rm, as
# `rm_contribution` computes it, refreshed where its inputs changed.
function _refresh_rm_phase!(ow::RVOrbitWork, n_rm::Int, state, Ps, es, ωs, Tps)
    t = ow.t
    @inbounds for r in 1:n_rm
        j = state.j_active[r]
        key = state.rel ?
            (_bits(state.Tc0s[r]), _bits(Ps[j]), _bits(es[j]), _bits(ωs[j]),
             _bits(state.Mtrs[r]), UInt64(1)) :
            (_bits(Ps[j]), _bits(es[j]), _bits(ωs[j]), _bits(Tps[j]), UInt64(0), UInt64(2))
        (ow.rm_ok[r] && ow.rm_key[r] == key) && continue
        for i in eachindex(t)
            ow.comp[i] == 1 || continue
            c, cw, sw = _rm_phase(t[i], r, j, state, Ps, es, ωs, Tps)
            ow.rm_cosf[r, i] = c
            ow.rm_cosfw[r, i] = cw
            ow.rm_sinfw[r, i] = sw
        end
        ow.rm_key[r] = key
        ow.rm_ok[r] = true
    end
    return ow
end

# Return the first active `ActivityGP` in `noise_models`, or `nothing`.
@inline function _active_activity_gp(theta::Theta, noise_models)
    for (nm_idx, nm) in enumerate(noise_models)
        nm isa ActivityGP || continue
        is_noise_model_active(theta, nm_idx) || continue
        return nm
    end
    return nothing
end

# All active ActivityGPs.
function _active_activity_gps(theta::Theta, noise_models)
    out = ActivityGP[]
    for (nm_idx, nm) in enumerate(noise_models)
        nm isa ActivityGP || continue
        is_noise_model_active(theta, nm_idx) || continue
        push!(out, nm)
    end
    return out
end

# Indicator-floor likelihood (see the IndicatorFloor docstring). Scores each
# floor channel on its own — iid N(0, σ_floor² + err²) for `kernel = :white`,
# a quasi-periodic GP for `kernel = :qp` — SKIPPING channels already covered
# by an active joint ActivityGP (the AGP scores those). With `kernel = :qp` it
# returns -Inf first when ind_floor_period, lambda_e or lambda_p is not
# positive (outside the prior support). Otherwise it returns 0 when no
# IndicatorFloor is active, and also when every floor channel is skipped:
# covered by an active ActivityGP, without indicator data, or without its
# amplitude/jitter parameters. Every fixed-dim HD 18599 config carries an
# active :qp floor; where no ActivityGP covers its channels it is a large
# share of each RV evaluation. The PTWorkspace path uses
# `indicator_floor_log_likelihood(theta, data, ws)` below, which does not
# allocate and agrees with this one to ≲ 1e-12 in the kernel.
#
# Quasi-periodic GP log-likelihood for ONE indicator channel (dense Cholesky,
# mirrors ActivityGP's k_GG block — VALUE term only, no derivative coupling).
#   k(τ) = amp²·exp(−τ²/2λe² − sin²(πτ/P)/2λp²),  diag += err² + jit²
# y must be ~zero-mean (indicators are standardized upstream). Generic over T.
function _qp_floor_channel_loglike(t::Vector{Float64}, y::AbstractVector{T},
                                    errs, amp::T, jit::T,
                                    P::T, λ_e::T, λ_p::T) where {T}
    n = length(t)
    amp2     = amp * amp
    inv_2λe2 = 1 / (2 * λ_e * λ_e)
    inv_2λp2 = 1 / (2 * λ_p * λ_p)
    π_P      = T(π) / P
    Σ = Matrix{T}(undef, n, n)
    @inbounds for j in 1:n
        tj = t[j]
        for i in 1:j
            τ = t[i] - tj
            s = sin(π_P * τ)
            val = amp2 * exp(-τ * τ * inv_2λe2 - s * s * inv_2λp2)
            Σ[i, j] = val
            i == j || (Σ[j, i] = val)
        end
    end
    jit2 = jit * jit
    @inbounds for i in 1:n
        e2 = errs === nothing ? zero(T) : convert(T, errs[i])^2
        Σ[i, i] += e2 + jit2
    end
    F = cholesky(Symmetric(Σ); check = false)
    issuccess(F) || return convert(T, -Inf)
    α = F \ y
    return -0.5 * (dot(y, α) + logdet(F) + n * log(2π))
end

function indicator_floor_log_likelihood(theta::Theta{T}, data::Data) where {T}
    nm_list = theta.params.config.noise_models
    floor = nothing
    @inbounds for i in eachindex(nm_list)
        nm = nm_list[i]
        nm isa IndicatorFloor || continue
        is_noise_model_active(theta, i) || continue
        floor = nm; break
    end
    floor === nothing && return zero(T)
    covered = Set{Symbol}()
    @inbounds for i in eachindex(nm_list)
        nm = nm_list[i]
        nm isa ActivityGP || continue
        nm.indicators_only && continue
        is_noise_model_active(theta, i) || continue
        for ch in nm.channels
            ch === :rv || push!(covered, ch)
        end
    end
    layout = theta.params.layout
    total = zero(T)

    if floor.kernel === :qp
        # Quasi-periodic GP floor: shared kernel hyperparams + per-channel
        # amplitude/jitter. Gives the floor the same correlation-capturing
        # power as AGP's indicator block (see IndicatorFloor docstring).
        P   = theta.values[get(layout.name_to_idx, "ind_floor_period", 0)]
        λ_e = theta.values[get(layout.name_to_idx, "ind_floor_lambda_e", 0)]
        λ_p = theta.values[get(layout.name_to_idx, "ind_floor_lambda_p", 0)]
        (P > 0 && λ_e > 0 && λ_p > 0) || return convert(T, -Inf)
        t = data.t_rv isa Vector{Float64} ? data.t_rv : Float64.(data.t_rv)
        for ch in floor.channels
            ch in covered && continue
            name = String(ch)
            haskey(data.indicators, name) || continue
            ai = get(layout.name_to_idx, "ind_floor_$(ch)_amp", 0)
            ji = get(layout.name_to_idx, "ind_floor_$(ch)_jit", 0)
            (ai == 0 || ji == 0) && continue
            amp = theta.values[ai]; jit = theta.values[ji]
            (amp > 0 && jit > 0) || return convert(T, -Inf)
            errs = get(data.indicator_errs, name, nothing)
            vals = data.indicators[name]
            if all(isfinite, vals)
                yv = T[convert(T, v) for v in vals]
                ll = _qp_floor_channel_loglike(t, yv, errs, amp, jit, P, λ_e, λ_p)
            else
                # Missing entries (non-finite) are dropped from the channel:
                # the GP marginal of the entries that exist.
                keep = findall(isfinite, vals)
                yv = T[convert(T, vals[k]) for k in keep]
                ll = _qp_floor_channel_loglike(t[keep], yv,
                                               errs === nothing ? nothing : errs[keep],
                                               amp, jit, P, λ_e, λ_p)
            end
            isfinite(ll) || return convert(T, -Inf)
            total += ll
        end
        return total
    end

    for ch in floor.channels
        ch in covered && continue
        name = String(ch)
        haskey(data.indicators, name) || continue
        vals = data.indicators[name]
        errs = get(data.indicator_errs, name, nothing)
        idx = get(layout.name_to_idx, "ind_floor_$(ch)", 0)
        idx == 0 && continue
        σf = theta.values[idx]
        σf > 0 || return convert(T, -Inf)
        σf2 = σf * σf
        @inbounds for k in eachindex(vals)
            isfinite(vals[k]) || continue   # missing entry: not scored
            e2 = errs === nothing ? zero(T) : convert(T, errs[k])^2
            v2 = σf2 + e2
            total += -0.5 * (convert(T, vals[k])^2 / v2 + log(2π * v2))
        end
    end
    return total
end

# ---------------------------------------------------------------------
# IndicatorFloor on the PTWorkspace path
# ---------------------------------------------------------------------
"""
    RVNoiseScratch

Scratch for the RV-side noise terms, one per `PTWorkspace` (so one per
sampler slot, and never shared between tasks). Nothing in it is chain
state: every buffer is overwritten before it is read, and the resolved
layout slots are rebuilt whenever the layout or the noise model they were
resolved for changes. Checkpoints leave it out.
"""
mutable struct RVNoiseScratch
    # IndicatorFloor (:qp) — layout slots, resolved once per (layout, floor)
    floor_key::Any                  # the layout.name_to_idx they come from
    floor_model::Any                # the IndicatorFloor they belong to
    floor_names::Vector{String}     # String(ch), per floor channel
    floor_amp::Vector{Int}          # slot of ind_floor_<ch>_amp, 0 if absent
    floor_jit::Vector{Int}          # slot of ind_floor_<ch>_jit, 0 if absent
    floor_P::Int                    # slots of ind_floor_period / _lambda_e /
    floor_le::Int                   # _lambda_p, 0 if absent
    floor_lp::Int
    # IndicatorFloor (:qp) — buffers, n_rv × n_rv
    floor_K0::Matrix{Float64}       # kernel shape shared by every channel (upper)
    floor_Σ::Matrix{Float64}        # one channel's covariance, factored in place
    floor_α::Vector{Float64}        # Σ⁻¹ y
    floor_s::Vector{Float64}        # sin(π(t_i − t_mid)/P), n_rv
    floor_c::Vector{Float64}        # cos(π(t_i − t_mid)/P), n_rv
    floor_y::Vector{Float64}        # a channel with missing entries: its
    floor_keep::Vector{Int}         # finite values and their epochs (first m)
    # ActivityDecorrelation / ActivityJitter / ErrorScale slots (noise/activity.jl)
    mods::RVModifierSlots
    # CeleriteRotation coefficients, solver arrays and slots (noise/gp.jl)
    cel::CeleriteWork
end

RVNoiseScratch() = RVNoiseScratch(nothing, nothing, String[], Int[], Int[], 0, 0, 0,
                                  Matrix{Float64}(undef, 0, 0),
                                  Matrix{Float64}(undef, 0, 0), Float64[],
                                  Float64[], Float64[],
                                  Float64[], Int[],
                                  RVModifierSlots(), CeleriteWork())

# Resolve the floor's layout slots once; later calls only compare two keys.
function _floor_slots!(sc::RVNoiseScratch, layout, floor::IndicatorFloor)
    idx = layout.name_to_idx
    (sc.floor_key === idx && sc.floor_model === floor) && return sc
    nc = length(floor.channels)
    names = Vector{String}(undef, nc)
    amp = zeros(Int, nc)
    jit = zeros(Int, nc)
    for (c, ch) in enumerate(floor.channels)
        names[c] = String(ch)
        amp[c] = get(idx, "ind_floor_$(ch)_amp", 0)
        jit[c] = get(idx, "ind_floor_$(ch)_jit", 0)
    end
    sc.floor_names = names
    sc.floor_amp = amp
    sc.floor_jit = jit
    sc.floor_P  = get(idx, "ind_floor_period", 0)
    sc.floor_le = get(idx, "ind_floor_lambda_e", 0)
    sc.floor_lp = get(idx, "ind_floor_lambda_p", 0)
    sc.floor_key = idx
    sc.floor_model = floor
    return sc
end

"""
    indicator_floor_log_likelihood(theta, data, ws) -> T

`indicator_floor_log_likelihood(theta, data)` for the PTWorkspace path.
For a `Float64` theta and the `:qp` kernel it does not allocate: the
kernel shape exp(−τ²/2λe² − sin²(πτ/P)/2λp²) depends only on the shared
(P, λe, λp) and the RV epochs, so it is built once per call rather than
once per channel, and each channel's Σ = amp²·K0 + diag(err² + jit²) is
factored in place (`potrf!('U')`, then `potrs!`, the calls
`cholesky(Symmetric(Σ)) \\ y` makes) in buffers held by `ws.rv_noise`.

The kernel's sin(π(tᵢ − tⱼ)/P) come from the angle-difference identity
(n `sincos` calls instead of n(n+1)/2 `sin` calls), so the result is not
bit-identical to the generic method: ≲ 1e-12 in the kernel entries
(1e-13 at P ~ 10 d), which log L inherits times the conditioning of Σ:
≲ 1e-10 in ln L near the HD 18599 posterior, up to ~1e-10 relative over its
prior, more where Σ is near singular. Everything else in Σ and the solve
is computed as in the generic method. Any other case (ForwardDiff duals,
the `:white` kernel) goes to the generic method.
"""
function indicator_floor_log_likelihood(theta::Theta{Float64}, data::Data, ws)
    nm_list = theta.params.config.noise_models
    floor = nothing
    @inbounds for i in eachindex(nm_list)
        nm = nm_list[i]
        nm isa IndicatorFloor || continue
        is_noise_model_active(theta, i) || continue
        floor = nm; break
    end
    floor === nothing && return 0.0
    floor.kernel === :qp || return indicator_floor_log_likelihood(theta, data)
    return _qp_floor_ll_ws(theta, data, floor, ws.rv_noise)
end

indicator_floor_log_likelihood(theta::Theta, data::Data, ws) =
    indicator_floor_log_likelihood(theta, data)

# Is floor channel `ch` scored by an active joint ActivityGP (so the floor
# skips it)? The `covered` set of the generic method, without building it.
@inline function _floor_channel_covered(theta::Theta, nm_list, ch::Symbol)
    ch === :rv && return false
    @inbounds for i in eachindex(nm_list)
        nm = nm_list[i]
        nm isa ActivityGP || continue
        nm.indicators_only && continue
        is_noise_model_active(theta, i) || continue
        ch in nm.channels && return true
    end
    return false
end

function _qp_floor_ll_ws(theta::Theta{Float64}, data::Data, floor::IndicatorFloor,
                         sc::RVNoiseScratch)
    T = Float64
    nm_list = theta.params.config.noise_models
    _floor_slots!(sc, theta.params.layout, floor)
    vals = theta.values
    P   = vals[sc.floor_P]
    λ_e = vals[sc.floor_le]
    λ_p = vals[sc.floor_lp]
    (P > 0 && λ_e > 0 && λ_p > 0) || return convert(T, -Inf)
    t = data.t_rv
    n = length(t)
    if size(sc.floor_Σ, 1) != n
        sc.floor_K0 = Matrix{Float64}(undef, n, n)
        sc.floor_Σ  = Matrix{Float64}(undef, n, n)
        sc.floor_α  = Vector{Float64}(undef, n)
        sc.floor_s  = Vector{Float64}(undef, n)
        sc.floor_c  = Vector{Float64}(undef, n)
        sc.floor_y  = Vector{Float64}(undef, n)
        sc.floor_keep = Vector{Int}(undef, n)
    end
    K0 = sc.floor_K0
    Σ  = sc.floor_Σ
    α  = sc.floor_α
    total = zero(T)
    shape_done = false
    for c in eachindex(floor.channels)
        _floor_channel_covered(theta, nm_list, floor.channels[c]) && continue
        name = sc.floor_names[c]
        y = get(data.indicators, name, nothing)
        y === nothing && continue
        ai = sc.floor_amp[c]
        ji = sc.floor_jit[c]
        (ai == 0 || ji == 0) && continue
        amp = vals[ai]; jit = vals[ji]
        (amp > 0 && jit > 0) || return convert(T, -Inf)
        # A channel not parallel to the RV epochs is an error in the generic
        # method (`F \ y`); let it raise there.
        length(y) == n || return indicator_floor_log_likelihood(theta, data)
        errs = get(data.indicator_errs, name, nothing)
        if !shape_done
            inv_2λe2 = 1 / (2 * λ_e * λ_e)
            inv_2λp2 = 1 / (2 * λ_p * λ_p)
            π_P      = T(π) / P
            # sin(π(tᵢ − tⱼ)/P) by the angle-difference identity from n
            # sincos calls instead of n(n+1)/2 sin calls, angles measured from
            # the middle of the RV baseline to keep them small. Not
            # bit-identical to the generic method: ≲ 1e-12 in the kernel; in
            # log L that is ≲ 1e-10 near the HD 18599 posterior and up to
            # ~1e-10 relative over its prior, more where Σ is near singular.
            sa = sc.floor_s
            ca = sc.floor_c
            tlo, thi = extrema(t)
            t_mid = (tlo + thi) / 2
            @inbounds for i in 1:n
                sa[i], ca[i] = sincos(π_P * (t[i] - t_mid))
            end
            @inbounds for j in 1:n
                tj = t[j]; sj = sa[j]; cj = ca[j]
                for i in 1:j
                    τ = t[i] - tj
                    s = sa[i] * cj - ca[i] * sj
                    K0[i, j] = exp(-τ * τ * inv_2λe2 - s * s * inv_2λp2)
                end
            end
            shape_done = true
        end
        amp2 = amp * amp
        jit2 = jit * jit
        m = 0
        @inbounds for i in 1:n
            isfinite(y[i]) && (m += 1)
        end
        if m < n
            # Missing entries (non-finite values) are dropped from the
            # channel: the leading m×m block of the buffers holds the
            # covariance of the entries that exist, built from the same
            # kernel shape, so nothing is allocated.
            ll = m == 0 ? zero(T) :
                 _qp_floor_masked_ll!(sc, K0, y, errs, amp2, jit2, n, m)
            isfinite(ll) || return convert(T, -Inf)
            total += ll
            continue
        end
        # Upper triangle only: potrf!('U') / potrs!('U') read nothing else.
        @inbounds for j in 1:n, i in 1:j
            Σ[i, j] = amp2 * K0[i, j]
        end
        @inbounds for i in 1:n
            e2 = errs === nothing ? zero(T) : convert(T, errs[i])^2
            Σ[i, i] += e2 + jit2
        end
        _, info = LinearAlgebra.LAPACK.potrf!('U', Σ)
        F = Cholesky(Σ, 'U', info)
        issuccess(F) || return convert(T, -Inf)
        copyto!(α, y)
        ldiv!(F, α)
        ll = -0.5 * (dot(y, α) + logdet(F) + n * log(2π))
        isfinite(ll) || return convert(T, -Inf)
        total += ll
    end
    return total
end

# One floor channel with missing entries on the workspace path: the m finite
# values y[keep] and their covariance amp²·K0[keep, keep] + diag(err² + jit²)
# in the leading m×m block of the scratch buffers (strided views, factored in
# place as the full channel is). `K0` holds the upper triangle, and keep is
# increasing, so K0[keep[i], keep[j]] for i ≤ j reads only that triangle.
function _qp_floor_masked_ll!(sc::RVNoiseScratch, K0::Matrix{Float64},
                              y::AbstractVector, errs, amp2::Float64, jit2::Float64,
                              n::Int, m::Int)
    keep = sc.floor_keep
    yk = sc.floor_y
    c = 0
    @inbounds for i in 1:n
        if isfinite(y[i])
            c += 1
            keep[c] = i
            yk[c] = y[i]
        end
    end
    Σ = view(sc.floor_Σ, 1:m, 1:m)
    @inbounds for j in 1:m
        kj = keep[j]
        for i in 1:j
            Σ[i, j] = amp2 * K0[keep[i], kj]
        end
        e2 = errs === nothing ? 0.0 : Float64(errs[kj])^2
        Σ[j, j] += e2 + jit2
    end
    _, info = LinearAlgebra.LAPACK.potrf!('U', Σ)
    F = Cholesky(Σ, 'U', info)
    issuccess(F) || return -Inf
    yv = view(yk, 1:m)
    α = view(sc.floor_α, 1:m)
    copyto!(α, yv)
    ldiv!(F, α)
    return -0.5 * (dot(yv, α) + logdet(F) + m * log(2π))
end

# Per-instrument-scoped ActivityGP path. Each AGP covers an instrument
# subset; remaining RV obs go through the standard channel-likelihood
# (white noise / celerite). Total log L is the sum.
function _activity_gp_scoped_ll(theta::Theta{T}, data::Data,
                                  predictions::Vector{T},
                                  residuals::Vector{T},
                                  variances::Vector{T},
                                  agps::Vector{ActivityGP},
                                  noise_models, two_pi) where {T}
    inst_names = theta.params.config.instruments.rv_names
    n_rv_obs = length(data.t_rv)

    total = zero(T)
    covered = falses(n_rv_obs)

    for agp in agps
        # Map instrument names → integer ids.
        inst_ids = Int[]
        for name in agp.instruments
            k = findfirst(==(name), inst_names)
            k === nothing && continue
            push!(inst_ids, k)
        end
        isempty(inst_ids) && continue

        # Build the masked subset of RV observations.
        mask = falses(n_rv_obs)
        @inbounds for i in 1:n_rv_obs
            if data.rv_inst[i] in inst_ids
                mask[i] = true
                covered[i] && return convert(T, -Inf)  # overlap not allowed
                covered[i] = true
            end
        end
        any(mask) || continue

        ll = _activity_gp_joint_ll_scoped(theta, data, predictions,
                                            variances, agp, mask)
        isfinite(ll) || return convert(T, -Inf)
        total += ll
    end

    # Uncovered RV obs → standard channel likelihood. MA still applies
    # to those residuals, celerite GP routing is handled inside
    # `_eval_channel_likelihood` (and any global GP is already
    # forbidden when scoped AGPs are present, so MA is the only Stage-2
    # noise that could be active here).
    if !all(covered)
        for (nm_idx, nm) in enumerate(noise_models)
            is_noise_model_active(theta, nm_idx) || continue
            if nm isa MAModel && noise_channel(nm) === :rv
                apply_ma!(residuals, data.t_rv, data.rv_inst, theta, nm)
            end
        end
        uncov_idx = findall(.!covered)
        total += _eval_channel_likelihood(theta,
                                            view(residuals, uncov_idx),
                                            view(variances, uncov_idx),
                                            view(data.t_rv, uncov_idx),
                                            view(data.rv_inst, uncov_idx),
                                            :rv, two_pi)
    end

    return total
end

# Joint Rajpaul log-LL over a SUBSET of RV obs (defined by `mask`) +
# the corresponding indicator subset (indicators are stored per-RV-
# time so the mask transfers directly). Mirrors `_activity_gp_joint_ll`
# but allocates the joint matrices on the masked subset only.
function _activity_gp_joint_ll_scoped(theta::Theta{T}, data::Data,
                                        predictions::Vector{T},
                                        variances::Vector{T},
                                        agp::ActivityGP,
                                        mask::AbstractVector{Bool}) where {T}
    layout = theta.params.layout
    s = _gp_suffix(agp)
    # Unit-variance G(t) (Rajpaul+ 2015): amp ≡ 1; the guarded lookup
    # only serves legacy layouts/chains that still carry gp_act_amp.
    amp_idx = get(layout.name_to_idx, "gp_act_amp$s", 0)
    amp = amp_idx == 0 ? one(T) : theta.values[amp_idx]
    P   = theta.values[layout.name_to_idx["gp_act_period$s"]]
    λe  = theta.values[layout.name_to_idx["gp_act_lambda_e$s"]]
    λp  = theta.values[layout.name_to_idx["gp_act_lambda_p$s"]]
    (amp > 0 && P > 0 && λe > 0 && λp > 0) || return convert(T, -Inf)

    # Derivative couplings are SAMPLED as amplitudes in the channel's
    # data units (unit-variance G ⇒ the G coefficient already is); the
    # physical Ġ coefficient is amplitude / std(Ġ). Sampling raw Ġ
    # coefficients rides the unpenalized (λe, λp, Vr) ridge: Var(Ġ)→0
    # as λ_p rails, Vr→∞ compensating at fixed RV power.
    inv_sdG = 1 / sqrt(1 / (λe * λe) + π * π / (P * P * λp * λp))

    Vc = theta.values[layout.name_to_idx["Vc$s"]]
    Vr = agp.use_derivative ?
         theta.values[layout.name_to_idx["Vr$s"]] * inv_sdG : zero(T)

    rv_idx = findall(mask)
    n_rv_obs = length(rv_idx)

    ind_meta = Tuple{Symbol, Vector{Float64}, Vector{Float64}, T, T, T}[]
    n_obs_total = n_rv_obs
    for ch in agp.channels
        ch === :rv && continue
        name = String(ch)
        haskey(data.indicators, name) || throw(ArgumentError(
            "ActivityGP requires data.indicators[\"$name\"] for channel :$ch"))
        haskey(data.indicator_errs, name) || throw(ArgumentError(
            "ActivityGP requires data.indicator_errs[\"$name\"] for channel :$ch"))
        vals = data.indicators[name]; errs = data.indicator_errs[name]
        # Data-model invariant: indicators are parallel to the RV data (one
        # value per RV epoch, Rajpaul-standard same-spectra measurement). The
        # `vals[rv_idx]` slice below — and the shared-epoch covariance — are
        # only valid then. Fail clearly instead of OOB / silently-wrong LL.
        length(vals) == length(data.rv) && length(errs) == length(data.rv) ||
            throw(ArgumentError(
                "ActivityGP indicator :$ch has $(length(vals)) values (errs " *
                "$(length(errs))) but there are $(length(data.rv)) RV " *
                "observations — indicators must be parallel to the RV data " *
                "(one value per RV epoch)."))
        cg, cd = _ACTIVITY_GP_COEFFS[ch]
        a_coef = theta.values[layout.name_to_idx[string(cg, s)]]
        b_coef = (cd === nothing || !agp.use_derivative) ? zero(T) :
                  theta.values[layout.name_to_idx[string(cd, s)]] * inv_sdG
        # Fitted per-channel jitter floor on Σ_II's diagonal (guarded
        # lookup: legacy layouts without jit params evaluate at 0).
        jit_idx = get(layout.name_to_idx, "gp_act_jit_$(ch)$s", 0)
        jit² = jit_idx == 0 ? zero(T) : theta.values[jit_idx]^2
        push!(ind_meta, (ch, vals[rv_idx], errs[rv_idx], a_coef, b_coef, jit²))
        n_obs_total += n_rv_obs
    end

    # Only y / σ² are needed downstream (the solve + diagonal noise); the
    # covariance comes from the block-factored builder, not a flat per-point
    # array, so t/a/b/channel flats are no longer built here.
    y_flat  = Vector{T}(undef, n_obs_total)
    σ²_flat = Vector{T}(undef, n_obs_total)
    @inbounds for (k, i) in enumerate(rv_idx)
        y_flat[k]  = data.rv[i] - predictions[i]
        σ²_flat[k] = variances[i]
    end
    offset = n_rv_obs
    for (ch, vals, errs, a_coef, b_coef, jit²) in ind_meta
        @inbounds for k in 1:n_rv_obs
            # Missing entry (non-finite): y = 0, variance Inf, dropped below.
            y_flat[offset + k]  = _agp_obs(vals[k], T)
            σ²_flat[offset + k] = _agp_var(vals[k], errs[k], jit², T)
        end
        offset += n_rv_obs
    end

    # Block-factored assembly: every channel shares the RV epochs (the
    # conditional path places indicators at data.t_rv[rv_idx]) and has a
    # per-channel-constant (a, b), so the kernel transcendentals are evaluated
    # once on the N×N epoch grid instead of C²× over the flat (N·C)² pairs.
    # Numerically identical to the dense builder (machine precision).
    chan_a = T[Vc, (m[4] for m in ind_meta)...]
    chan_b = T[Vr, (m[5] for m in ind_meta)...]
    Σ = activity_gp_covariance_blocked(view(data.t_rv, rv_idx),
                                        chan_a, chan_b, amp, P, λe, λp)
    @inbounds for i in 1:n_obs_total
        Σ[i, i] += σ²_flat[i]
    end
    Σ, y_flat = _agp_drop_missing(Σ, y_flat)   # missing indicator entries out
    # Solved through the triangular factors (`_agp_conditional_logpdf`,
    # `_agp_chol_logpdf`): `F \ y` lost the Hessian at couplings that are 0.
    if agp.marginalize_indicators && length(y_flat) > n_rv_obs
        return convert(T, _agp_conditional_logpdf(Σ, y_flat, n_rv_obs))
    end
    F = cholesky(Symmetric(Σ); check = false)
    issuccess(F) || return convert(T, -Inf)
    return convert(T, _agp_chol_logpdf(F, y_flat))
end

# Joint Rajpaul-GP log-likelihood across RV and the indicator channels
# declared by `agp.channels`. RV residuals come from the caller
# (already AR-corrected); indicator residuals are taken to be the
# indicator values themselves (Rajpaul-standard: indicators are
# centred per-instrument upstream of the fit). Variances are the
# per-point measurement uncertainties from `data.rv_err` / instrument
# jitter (RV) and `data.indicator_errs` (indicators).
function _activity_gp_joint_ll(theta::Theta{T}, data::Data,
                                 predictions::Vector{T},
                                 variances::Vector{T},
                                 agp::ActivityGP, ws = nothing) where {T}
    # Parameter indices and indicator data, resolved by name: once per
    # workspace on the sampler path (again if an indicator vector is replaced
    # or resized), on every call otherwise. Validates that each indicator
    # channel is present and parallel to the RVs.
    name_to_idx = theta.params.layout.name_to_idx
    ix = ws === nothing ? _agp_index(name_to_idx, data, agp) :
                          _agp_index!(ws.agp, name_to_idx, data, agp)
    # Buffers come from the workspace on the (Float64) sampler path.
    use_ws = ws !== nothing && T === Float64

    # Unit-variance G(t) (Rajpaul+ 2015); guarded lookup for legacy chains.
    amp = ix.amp == 0 ? one(T) : theta.values[ix.amp]
    P   = theta.values[ix.P]
    λe  = theta.values[ix.λe]
    λp  = theta.values[ix.λp]
    (amp > 0 && P > 0 && λe > 0 && λp > 0) || return convert(T, -Inf)

    # Derivative couplings sampled as amplitudes (see the scoped twin):
    # physical Ġ coefficient = amplitude / std(Ġ).
    inv_sdG = 1 / sqrt(1 / (λe * λe) + π * π / (P * P * λp * λp))

    # indicators_only mode scores no RV channel — couplings absent.
    Vc = ix.Vc == 0 ? zero(T) : theta.values[ix.Vc]
    Vr = ix.Vr == 0 ? zero(T) : theta.values[ix.Vr] * inv_sdG

    n_rv_obs = length(data.rv)

    # Per-channel couplings (RV first, then the indicators in agp.channels
    # order) and indicator jitter².
    n_ind = length(ix.a)
    C = n_ind + 1
    chan_a, chan_b, jit2 = use_ws ? _agp_coef_buffers!(ws.agp, C) :
                           (Vector{T}(undef, C), Vector{T}(undef, C), Vector{T}(undef, C))
    chan_a[1] = Vc; chan_b[1] = Vr; jit2[1] = zero(T)
    n_total = n_rv_obs
    @inbounds for k in 1:n_ind
        chan_a[k + 1] = theta.values[ix.a[k]]
        chan_b[k + 1] = ix.b[k] == 0 ? zero(T) : theta.values[ix.b[k]] * inv_sdG
        jit2[k + 1]   = ix.jit[k] == 0 ? zero(T) : theta.values[ix.jit[k]]^2
        n_total += length(ix.vals[k])
    end

    if agp.indicators_only
        # Score ONLY the indicator block: log p(y_I | θ) under the
        # latent-G Rajpaul covariance over the indicator channels. The
        # caller continues the standard RV path (white noise / celerite)
        # and ADDS this term — see the routing in rv_log_likelihood.
        # This is the second term of the chain-rule evidence
        #   log Z_cond = log Z(joint) − log Z(indicators_only),
        # the honest p(y_R | y_I) score for model comparison.
        n_ind_total = n_total - n_rv_obs
        n_ind_total > 0 || return zero(T)
        y_I  = Vector{T}(undef, n_ind_total)
        σ²_I = Vector{T}(undef, n_ind_total)
        off = 0
        for k in 1:n_ind
            vals = ix.vals[k]; errs = ix.errs[k]; jit² = jit2[k + 1]
            @inbounds for i in 1:length(vals)
                y_I[off + i]  = _agp_obs(vals[i], T)   # missing: dropped below
                σ²_I[off + i] = _agp_var(vals[i], errs[i], jit², T)
            end
            off += length(vals)
        end
        chan_aI = chan_a[2:C]
        chan_bI = chan_b[2:C]
        Σ_I = activity_gp_covariance_blocked(view(data.t_rv, 1:n_rv_obs),
                                              chan_aI, chan_bI,
                                              amp, P, λe, λp)
        @inbounds for i in 1:n_ind_total
            Σ_I[i, i] += σ²_I[i]
        end
        Σ_I, y_I = _agp_drop_missing(Σ_I, y_I)
        isempty(y_I) && return zero(T)
        F_I = cholesky(Symmetric(Σ_I); check = false)
        issuccess(F_I) || return convert(T, -Inf)
        # Not `F_I \ y_I`, which lost the Hessian where every coupling is 0
        # (see `_agp_chol_logpdf`).
        return convert(T, _agp_chol_logpdf(F_I, y_I))
    end

    # Channel-stacked residuals and variances: RV block, then each indicator.
    y_flat, σ²_flat = use_ws ? _agp_flat_buffers!(ws.agp, n_total) :
                      (Vector{T}(undef, n_total), Vector{T}(undef, n_total))
    @inbounds for i in 1:n_rv_obs
        y_flat[i]  = data.rv[i] - predictions[i]
        σ²_flat[i] = variances[i]
    end
    offset = n_rv_obs
    for k in 1:n_ind
        vals = ix.vals[k]; errs = ix.errs[k]; jit² = jit2[k + 1]
        n_ch = length(vals)
        @inbounds for i in 1:n_ch
            # Missing entry (non-finite): y = 0 with variance Inf, which the
            # low-rank solve skips and the other routes drop.
            y_flat[offset + i]  = _agp_obs(vals[i], T)
            σ²_flat[offset + i] = _agp_var(vals[i], errs[i], jit², T)
        end
        offset += n_ch
    end

    # Opt-in O(N·r²) SEMISEPARABLE latent kernel (Matérn-3/2 / SHO / ES / MEP /
    # ESP). The default `:qp_dense` leaves the dense/low-rank QP path below
    # untouched. Same Rajpaul layout — every channel observes aⱼ·G + bⱼ·Ġ of the
    # shared latent — but the joint marginal is factored in linear time via the
    # S+LEAF LDLᵀ solver (src/noise/multiseries_gp.jl), the only tractable route
    # at decade baselines with 10³⁺ epochs. Scores the JOINT only; the
    # marginalize/conditional diagnostic keeps the explicit dense partition.
    if agp.latent_kernel !== :qp_dense && !agp.marginalize_indicators
        kern = _ss_latent_kernel(agp.latent_kernel, amp, P, λe, λp)
        t_flat    = Vector{Float64}(undef, n_total)
        series_id = Vector{Int}(undef, n_total)
        @inbounds for i in 1:n_rv_obs
            t_flat[i]    = data.t_rv[i]
            series_id[i] = 1
        end
        soff = n_rv_obs
        for k in 1:n_ind
            n_ch = length(ix.vals[k])
            @inbounds for i in 1:n_ch
                t_flat[soff + i]    = data.t_rv[i]
                series_id[soff + i] = k + 1
            end
            soff += n_ch
        end
        α_ss = chan_a[1:C]
        β_ss = chan_b[1:C]
        # σ²_flat already carries the per-channel measurement variance + jitter.
        if any(isinf, σ²_flat)   # missing indicator entries out
            keep = findall(!isinf, σ²_flat)
            t_flat = t_flat[keep]; series_id = series_id[keep]
            y_flat = y_flat[keep]; σ²_flat = σ²_flat[keep]
        end
        return multiseries_loglike(t_flat, y_flat, σ²_flat, series_id,
                                    α_ss, β_ss, kern)
    end

    # LOW-RANK joint: the C channels observe linear combos of a 2N latent
    # (G, Ġ), so Σ = M·K_g·Mᵀ + D and the one factorization is a (2N)²
    # Cholesky instead of the dense (C·N)² (exact up to rounding; see
    # activity_gp_joint_logpdf_lowrank). It is faster than the dense build
    # from C = 2 on, since it also skips the C² block assembly. Used whenever
    # we score the joint (the marginalize/conditional path needs the explicit
    # block partition, so it keeps the dense build).
    if !agp.marginalize_indicators && n_total > n_rv_obs
        ep = view(data.t_rv, 1:n_rv_obs)
        # With no Ġ coupling at all (use_derivative = false) the solver must
        # see constants there, or derivatives take its fallback for singular
        # blocks at every point. A zero of a number type that cannot show it
        # carries no derivative (ReverseDiff's tracked reals) is passed as a
        # Float64 zero.
        if !_agp_zero_is_constant(T) && ix.Vr == 0 && all(iszero, ix.b)
            return activity_gp_joint_logpdf_lowrank(ep, chan_a, zeros(C),
                amp, P, λe, λp, y_flat, σ²_flat)
        end
        return ws === nothing ?
            activity_gp_joint_logpdf_lowrank(ep, chan_a, chan_b,
                amp, P, λe, λp, y_flat, σ²_flat) :
            activity_gp_joint_logpdf_lowrank!(ws.agp, ep, chan_a, chan_b,
                amp, P, λe, λp, y_flat, σ²_flat)
    end

    # Dense covariance + diagonal measurement noise, assembled by blocks:
    # every channel shares the RV epochs (_agp_index refuses indicators that
    # are not parallel to the RVs) and has per-channel-constant (a, b), so
    # the transcendentals are evaluated C²× fewer times than pair by pair.
    Σ = activity_gp_covariance_blocked(view(data.t_rv, 1:n_rv_obs),
                                        chan_a, chan_b, amp, P, λe, λp)
    @inbounds for i in 1:n_total
        Σ[i, i] += σ²_flat[i]
    end
    Σ, y_flat = _agp_drop_missing(Σ, y_flat)   # missing indicator entries out

    if agp.marginalize_indicators && length(y_flat) > n_rv_obs
        # Conditional Gaussian: log p(RV | indicators) — marginalises
        # the indicator block out of the joint Rajpaul Gaussian.
        #
        # Partition Σ = [Σ_RR Σ_RI; Σ_IR Σ_II], with indicator block I
        # spanning rows (n_rv+1):n_total. The conditional is
        #   μ_R|I = Σ_RI · Σ_II⁻¹ · (y_I − μ_I)     (μ_I = 0 here)
        #   Σ_R|I = Σ_RR − Σ_RI · Σ_II⁻¹ · Σ_IR
        # and the log-density of (y_R − μ_R|I) under N(0, Σ_R|I)
        # gives `log p(RV | I, θ)` directly comparable to AD's log L.
        #
        # Formed through the triangular factor of Σ_II, not `F_II \ ...`,
        # which lost the Hessian where every coupling is 0 (see
        # `_agp_conditional_logpdf`).
        return convert(T, _agp_conditional_logpdf(Σ, y_flat, n_rv_obs))
    end

    # Joint Gaussian log p(RV, indicators).
    F = cholesky(Symmetric(Σ); check = false)
    issuccess(F) || return convert(T, -Inf)
    return convert(T, _agp_chol_logpdf(F, y_flat))
end


"""
    rv_predictions(theta::Theta, data::Data) -> (predictions, variances)

Compute RV mean model predictions and per-observation variances.
Returns Stage 1 output (Keplerian + gamma + trend + activity) without
sequential noise (AR/MA) or GP covariance.

The mean model behind the residuals of PPC and `compute_model_stats`
(`_rv_fit_residuals`).
"""
function rv_predictions(theta::Theta{T}, data::Data) where {T}
    parametrization = theta.params.config.parametrization
    t_ref   = data.t_ref
    n_obs   = length(data.t_rv)
    two_pi  = T(2π)
    noise_models = theta.params.config.noise_models

    # Decode planets
    p_idx = planet_indices(theta)
    n_rv_planets = 0
    for k in p_idx
        if has_rv(theta.params.config.planet_modes[k])
            n_rv_planets += 1
        end
    end

    Ps  = Vector{T}(undef, n_rv_planets)
    Ks  = Vector{T}(undef, n_rv_planets)
    cBs = Vector{T}(undef, n_rv_planets)   # component-B coefficient (0, or −K_B for SB2)
    es  = Vector{T}(undef, n_rv_planets)
    ws  = Vector{T}(undef, n_rv_planets)
    Tps = Vector{T}(undef, n_rv_planets)
    Tprs = Vector{T}(undef, n_rv_planets)   # Tp - t_ref (anchor_to_tp_rel)

    j = 0
    for k in p_idx
        block = theta.params.layout.planet_blocks[k]
        has_rv(theta.params.config.planet_modes[k]) || continue
        j += 1
        Ps[j]  = planet_P(theta, k)
        if block isa SB2Block
            Ks[j]  = planet_K_A(theta, k)
            cBs[j] = -planet_K_B(theta, k)
        else
            Ks[j]  = planet_K(theta, k)
            cBs[j] = zero(T)
        end
        e, w   = planet_e_w(theta, k)
        es[j]  = e
        ws[j]  = w
        ta = planet_time_anchor(theta, k)
        Tps[j] = anchor_to_tp(parametrization.time, ta, Ps[j], e, w, t_ref,
                              parametrization.t_ref_c)
        Tprs[j] = anchor_to_tp_rel(parametrization.time, ta, Ps[j], e, w, t_ref,
                                    parametrization.t_ref_c)
    end

    # Decode trend
    trend_dvdt, trend_curv = rv_trend_coeffs(theta)

    # Decode Rossiter-McLaughlin state (mirrors the likelihood) so the predicted
    # RV — used by PPC, residuals, fit-health and all RV plots — includes the
    # in-transit RM anomaly. No-op for non-RM fits (n_rm == 0); a missing M_s/R_s
    # (n_rm == -1) simply skips RM here rather than poisoning predictions.
    n_rm, rm_state = _decode_rm_state(theta, p_idx, Ps; t_ref = t_ref)
    n_rm == -1 && (n_rm = 0)

    # Build predictions + variances
    predictions = Vector{T}(undef, n_obs)
    variances   = Vector{T}(undef, n_obs)
    # ActivityDecorrelation / ActivityJitter / ErrorScale slots, once per call.
    sl = _modifier_slots!(RVModifierSlots(), theta, data, noise_models)

    @inbounds for i in 1:n_obs
        t       = data.t_rv[i]
        obs_err = data.rv_err[i]
        ins_idx = data.rv_inst[i]

        gamma = rv_gamma(theta, ins_idx)
        dt_i  = t - t_ref
        pred  = _rv_trend_term(gamma, trend_dvdt, trend_curv, dt_i)

        for (nm_idx, nm) in enumerate(noise_models)
            is_noise_model_active(theta, nm_idx) || continue
            if nm isa ActivityDecorrelation
                pred = _ad_term(pred, theta, data, nm, sl, nm_idx, ins_idx, i)
            end
        end

        comp = data.rv_comp[i]
        for j in 1:n_rv_planets
            M = two_pi * (dt_i - Tprs[j]) / Ps[j]
            E = kepler_solve(M, es[j])
            f = true_anomaly(E, es[j])
            geom = cos(f + ws[j]) + es[j] * cos(ws[j])
            pred += _comp_rv(geom, comp, Ks[j], cBs[j])
        end

        (n_rm > 0 && comp == 1) &&
            (pred += rm_contribution(t, n_rm, rm_state, Ps, es, ws, Tps, ins_idx))

        sigma = rv_sigma(theta, ins_idx)
        predictions[i] = pred
        var_i = obs_err * obs_err + sigma * sigma

        for (nm_idx, nm) in enumerate(noise_models)
            is_noise_model_active(theta, nm_idx) || continue
            if nm isa ActivityJitter
                var_i = _aj_variance(obs_err * obs_err, theta, data, nm, sl, nm_idx, ins_idx, i)
            elseif nm isa ErrorScale && sl.es_cov[nm_idx][ins_idx]
                # Multiplicative error-scale REPLACES additive jitter: f²·σ_formal²
                # (whenever it covers this instrument — independent of the drawn f).
                var_i = _es_variance(obs_err, theta, nm, sl, nm_idx, ins_idx)
            end
        end
        variances[i] = var_i
    end

    return predictions, variances
end


"""
    _white_noise_ll(residuals, variances, two_pi) -> T

Diagonal Gaussian log-likelihood.
"""
function _white_noise_ll(residuals::Vector{T}, variances::Vector{T},
                          two_pi::T) where {T}
    total = zero(T)
    @inbounds for i in eachindex(residuals)
        total += -(log(two_pi * variances[i]) + residuals[i]^2 / variances[i]) / 2
    end
    return total
end

# =====================================================================
# Analytic γ-marginalized white-noise RV log-likelihood
# =====================================================================
#
# The per-instrument RV systemic offset γ_g enters the model LINEARLY:
#
#     pred_i = γ_{g(i)} + μ_i          (μ_i = Keplerian + trend + RM)
#
# so, conditional on the orbit and the (sampled) jitter σ, the
# white-noise Gaussian likelihood is Gaussian in each γ_g and can be
# integrated in closed form under a FLAT (improper) prior — orvara's
# approach. This mirrors the linear-parameter marginalization in
# `iad_log_likelihood` (χ²_min = rᵀWr − vᵀA⁻¹v with a −½ log det A
# Jacobian); here each instrument group is a scalar linear parameter so
# the 5×5 normal equations collapse to per-group scalars.
#
# For group g define d_i = rv_i − μ_i, w_i = 1/v_i (v_i = obs_err_i² +
# σ_g², σ_g the sampled jitter for the group's instruments) and
#
#     A_g = Σ_i w_i,  B_g = Σ_i w_i d_i,  C_g = Σ_i w_i d_i².
#
# Then Σ_i w_i (d_i − γ)² = A_g γ² − 2 B_g γ + C_g, and
#
#     ∫ exp(−½(A_g γ² − 2 B_g γ + C_g)) dγ
#       = exp(−½ (C_g − B_g²/A_g)) · √(2π / A_g).
#
# The γ-marginalized log-likelihood for the group is therefore
#
#     ln L_g = −½ Σ_i log(2π v_i)              # per-point Gaussian norm
#              −½ (C_g − B_g²/A_g)             # χ²_min after profiling γ
#              +½ log(2π / A_g)                # Gaussian-integral Jacobian
#
# The conditional MAP point estimate is γ̂_g = B_g / A_g (reported via
# `conditional_gamma`).
#
# KEY SUBTLETY: jitter σ makes v_i (hence w_i) depend on σ, so γ is
# marginalized at FIXED σ — σ stays a sampled parameter. The γ-marginal
# is Gaussian only conditional on σ, which is exactly what this does.

"""
    _rv_ll_gamma_marginalized(residuals_no_gamma, variances, rv_inst,
                              gamma_slot, n_obs, two_pi) -> T

White-noise RV log-likelihood with the per-instrument-group systemic
offset γ analytically marginalized (flat prior). `residuals_no_gamma[i]
= rv_i − μ_i` are the data minus the γ-free mean model; `variances[i]`
are the per-point variances (formal error² + jitter²). `gamma_slot[i]`
is the shared γ layout-slot index for observation `i` — observations
that share a slot (the standard per-instrument case, or a `:gamma`
sharing group) are pooled into one Gaussian integral.

Accumulates the per-group sufficient statistics (A, B, C) in a single
pass, then adds the closed-form marginal. Allocation is one small
`Dict` keyed by γ-slot (number of distinct RV instrument groups, ≪
n_obs); the hot per-point loop is allocation-free.
"""
function _rv_ll_gamma_marginalized(residuals_no_gamma::AbstractVector{T},
                                    variances::AbstractVector{T},
                                    rv_inst::AbstractVector{<:Integer},
                                    gamma_slot::Vector{Int},
                                    n_obs::Int, two_pi::T) where {T}
    # Per-point Gaussian normalization Σ −½ log(2π v_i), plus per-group
    # accumulation of (A_g, B_g, C_g) keyed by the shared γ slot.
    log_norm = zero(T)
    # Group sufficient statistics. Distinct γ slots are few (one per RV
    # instrument group), so a Dict keyed by slot is cheap and robust to
    # non-contiguous / shared slot indices.
    A = Dict{Int, T}()
    B = Dict{Int, T}()
    C = Dict{Int, T}()

    @inbounds for i in 1:n_obs
        v = variances[i]
        w = inv(v)
        d = residuals_no_gamma[i]
        log_norm += -0.5 * log(two_pi * v)
        g = gamma_slot[rv_inst[i]]
        A[g] = get(A, g, zero(T)) + w
        B[g] = get(B, g, zero(T)) + w * d
        C[g] = get(C, g, zero(T)) + w * d * d
    end

    # Per-group marginal:  −½ (C − B²/A) + ½ log(2π / A).
    marg = zero(T)
    for (g, Ag) in A
        Bg = B[g]
        Cg = C[g]
        # A_g > 0 whenever the group has ≥1 finite-variance observation.
        chi2_min = Cg - Bg * Bg / Ag
        marg += -0.5 * chi2_min + 0.5 * log(two_pi / Ag)
    end

    return log_norm + marg
end
