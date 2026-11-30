# Fit-quality statistics of a run: the maximum log-likelihood, the number of
# free parameters and of data points, BIC and AIC, χ² and reduced χ² per data
# channel and in total, and the evidence beside them.
#
# The residuals behind every χ² here are the ones PPC reads
# (`_rv_fit_residuals`, `_phot_fit_residuals`): the residual a channel's
# Gaussian likelihood scores, with the variances it uses (formal errors and
# fitted jitter), after any AR/MA transform, and with the conditional mean of a
# correlated-noise model (a GP, an additive covariance) taken out -- the
# GP-detrended residual. The astrometric, transit-time, CCF and tomography χ²
# come from the likelihood terms themselves (their `sink` keyword), so each
# number is computed one way.

using LinearAlgebra: Diagonal, Symmetric, cholesky, issuccess

# At most this many draws of the winning model are scored for ln L_max. Half
# are the highest-lp draws, half spread evenly over the rest.
const _MS_MAX_DRAWS = 2000

# A correlated-noise channel is detrended with a dense solve up to this many
# points; past it its χ² is skipped with a reason.
const _MS_MAX_DENSE = 4000

const _MS_NOT_GAUSSIAN =
    "Student-t likelihood: not Gaussian, so χ² is not its goodness-of-fit statistic"

# =====================================================================
# The χ² convention (PPC, the IAD and transit-time summaries, model_stats)
# =====================================================================

"""
    _chi2_dof(kind, n) -> Real

The degrees of freedom a per-channel reduced χ² divides by: `n − 2` per RV
instrument (its γ and σ), `n − 3` per photometric instrument, `n` for every
other channel (the IAD, transit-time, astrometric, CCF and tomography χ²/N),
never below 1. The one rule PPC, `_iad_fit_summary`, the transit-time summary
and `model_stats` share.
"""
_chi2_dof(kind::Symbol, n::Real) =
    kind === :rv ? max(1, n - 2) : kind === :phot ? max(1, n - 3) : max(1, n)

# One channel's record: n, χ², its dof and χ²/dof, or the reason there is no χ².
function _chi2_entry(kind::Symbol, n::Real, chi2; n_marginalized::Integer = 0,
                     reason::Union{Nothing, AbstractString} = nothing)
    d = Dict{String, Any}("kind" => String(kind), "n" => n,
                          "n_marginalized" => Int(n_marginalized))
    if reason === nothing && chi2 isa Real && isfinite(chi2)
        dof = _chi2_dof(kind, n)
        d["chi2"] = Float64(chi2)
        d["dof"] = dof
        d["red_chi2"] = Float64(chi2) / dof
    else
        d["chi2"] = nothing
        d["red_chi2"] = nothing
        d["reason"] = reason === nothing ?
            "the likelihood term is not finite at this draw" : String(reason)
    end
    return d
end

# Σ r²/v per instrument: index => (χ², n).
function _chi2_by_inst(resid::AbstractVector, vars::AbstractVector,
                       inst::AbstractVector{<:Integer})
    out = Dict{Int, Tuple{Float64, Int}}()
    @inbounds for i in eachindex(resid)
        c, m = get(out, inst[i], (0.0, 0))
        out[inst[i]] = (c + resid[i]^2 / vars[i], m + 1)
    end
    return out
end

# =====================================================================
# The residuals a Gaussian channel scores
# =====================================================================

"""
    _rv_fit_residuals(theta, data) -> (resid, vars, reasons)

The RV residuals the likelihood scores at `theta`, and their variances (formal
error² + jitter², or what an ActivityJitter / ErrorScale model makes of them):
the mean model of `rv_predictions` with the AR models applied to it, the
conditional γ̂ taken out under `marginalize_gamma`, the MA models applied to
the residual, and the conditional mean of every correlated-noise model
removed (`_detrend_channel`). `reasons` maps an instrument index to why its χ²
is not a goodness-of-fit statistic (a Student-t likelihood, an
instrument-scoped activity GP). Used by PPC and `model_stats`.
"""
function _rv_fit_residuals(theta::Theta, data::Data)
    preds, vars = rv_predictions(theta, data)
    preds = collect(Float64, preds); vars = collect(Float64, vars)
    nms = theta.params.config.noise_models
    agp = false
    for (i, nm) in enumerate(nms)
        is_noise_model_active(theta, i) || continue
        if nm isa ARModel && noise_channel(nm) === :rv
            apply_ar!(preds, data.t_rv, data.rv_inst, theta, nm)
        elseif nm isa ActivityGP && !nm.indicators_only
            agp = true
        end
    end
    resid = Float64.(data.rv) .- preds
    if theta.params.config.parametrization.marginalize_gamma && !isempty(resid)
        # γ is integrated out of the likelihood; its conditional value is the
        # offset the residual is measured from (`conditional_gamma`).
        γ̂ = conditional_gamma(theta, data)
        slots = theta.params.layout.systemic.rv_gamma
        @inbounds for i in eachindex(resid)
            resid[i] -= γ̂[slots[data.rv_inst[i]]]
        end
    end
    if !agp            # the activity-GP path scores the residual without MA
        for (i, nm) in enumerate(nms)
            is_noise_model_active(theta, i) || continue
            nm isa MAModel && noise_channel(nm) === :rv &&
                apply_ma!(resid, data.t_rv, data.rv_inst, theta, nm)
        end
    end
    resid, reasons = _detrend_safe(theta, data, resid, vars, :rv, data.rv_inst)
    return resid, vars, reasons
end

"""
    _phot_fit_residuals(theta, data) -> (resid, vars, reasons)

`_rv_fit_residuals` for the photometry: `phot_predictions` with the
photometric AR models, the MA models on the residual, the correlated noise
removed.
"""
function _phot_fit_residuals(theta::Theta, data::Data)
    preds, vars = phot_predictions(theta, data)
    preds = collect(Float64, preds); vars = collect(Float64, vars)
    nms = theta.params.config.noise_models
    for (i, nm) in enumerate(nms)
        is_noise_model_active(theta, i) || continue
        nm isa ARModel && noise_channel(nm) === :phot &&
            apply_ar!(preds, data.t_phot, data.phot_inst, theta, nm)
    end
    resid = Float64.(data.flux) .- preds
    for (i, nm) in enumerate(nms)
        is_noise_model_active(theta, i) || continue
        nm isa MAModel && noise_channel(nm) === :phot &&
            apply_ma!(resid, data.t_phot, data.phot_inst, theta, nm)
    end
    resid, reasons = _detrend_safe(theta, data, resid, vars, :phot, data.phot_inst)
    return resid, vars, reasons
end

# `_detrend_channel`, with a failure turned into a reason on every instrument.
function _detrend_safe(theta, data, resid, vars, ch::Symbol, inst)
    try
        return _detrend_channel(theta, data, resid, vars, ch)
    catch e
        msg = "the correlated noise could not be detrended: " * sprint(showerror, e)
        return resid, Dict{Int, String}(k => msg for k in unique(inst))
    end
end

"""
    _detrend_channel(theta, data, resid, vars, channel) -> (resid, reasons)

The residual with the conditional mean of the channel's correlated noise
removed, `r − C (C + D)⁻¹ r` for the correlated covariance `C` (every active
GP, restricted ones on their own points, plus `F Fᵀ` of the additive models)
and `D = diag(vars)`; the Rajpaul activity GP's inferred RV activity on the RV
channel. A χ² of the raw residual would score the GP's signal as white
scatter (HD 18599 with an activity GP read χ²/dof ≈ 4.7). A single global
celerite GP is solved in O(N); anything else densely, up to `_MS_MAX_DENSE`
points. `reasons` maps an instrument index to why its χ² is not reported.
"""
function _detrend_channel(theta::Theta, data::Data, resid::Vector{Float64},
                          vars::Vector{Float64}, ch::Symbol)
    cfg = theta.params.config
    t, inst, names = ch === :rv ?
        (Float64.(data.t_rv), data.rv_inst, cfg.instruments.rv_names) :
        (Float64.(data.t_phot), data.phot_inst, cfg.instruments.pm_names)
    reasons = Dict{Int, String}()
    allr(msg) = (for k in unique(inst); reasons[k] = msg; end; reasons)
    isempty(resid) && return resid, reasons
    _active_studentt(theta, cfg.noise_models, ch) === nothing ||
        return resid, allr(_MS_NOT_GAUSSIAN)
    gps = NoiseModel[]; add = AdditiveCovariance[]; agps = ActivityGP[]
    for (i, nm) in enumerate(cfg.noise_models)
        is_noise_model_active(theta, i) || continue
        if nm isa ActivityGP
            ch === :rv && !nm.indicators_only && push!(agps, nm)
        elseif nm isa CovarianceNoise && noise_channel(nm) === ch
            push!(gps, nm)
        elseif nm isa AdditiveCovariance && noise_channel(nm) === ch
            push!(add, nm)
        end
    end
    out = copy(resid)
    for agp in agps
        if isempty(agp.instruments)
            g = try
                _activity_gp_rv_mean_at_theta(theta, data, t, agp)
            catch
                nothing
            end
            g === nothing && return resid, allr(
                "the activity-GP conditional mean could not be computed at this draw")
            out .-= g
        else
            for name in agp.instruments
                k = findfirst(==(name), names)
                k === nothing || (reasons[k] = "instrument-scoped activity GP: its " *
                    "conditional mean is not computed, so there is no GP-detrended χ²")
            end
        end
    end
    (isempty(gps) && isempty(add)) && return out, reasons
    n = length(out)
    sels = [_gp_points(nm, inst, names) for nm in gps]
    # One global celerite GP and nothing else: the O(N) celerite mean, which
    # photometry-sized channels need.
    if isempty(add) && length(gps) == 1 && sels[1] === nothing && !(gps[1] isa MaternGP)
        g = try
            gp_mean_at(out, vars, t, t, theta, gps[1])
        catch
            nothing
        end
        g === nothing && return resid, allr(
            "the GP conditional mean could not be computed at this draw")
        return out .- g, reasons
    end
    # Restricted GPs only: one small block per GP.
    if isempty(add) && all(s -> s !== nothing, sels)
        for (nm, sel) in zip(gps, sels)
            isempty(sel) && continue
            length(sel) > _MS_MAX_DENSE && return resid, allr(
                "correlated noise over more than $(_MS_MAX_DENSE) points: not detrended")
            C = zeros(length(sel), length(sel))
            _add_gp_cov!(C, theta, nm, t[sel])
            Σ = C + Diagonal(vars[sel])
            F = cholesky(Symmetric(Σ); check = false)
            issuccess(F) || return resid, allr(
                "the noise covariance is not positive definite at this draw")
            out[sel] .-= C * (F \ out[sel])
        end
        return out, reasons
    end
    n > _MS_MAX_DENSE && return resid, allr(
        "correlated noise over more than $(_MS_MAX_DENSE) points: not detrended")
    C = zeros(n, n)
    for (nm, sel) in zip(gps, sels)
        if sel === nothing
            _add_gp_cov!(C, theta, nm, t)
        else
            Cs = zeros(length(sel), length(sel))
            _add_gp_cov!(Cs, theta, nm, t[sel])
            C[sel, sel] .+= Cs
        end
    end
    if !isempty(add)
        Fa = Matrix(_additive_factor(add, theta, t, inst, names))
        C .+= Fa * Fa'
    end
    F = cholesky(Symmetric(C + Diagonal(vars)); check = false)
    issuccess(F) || return resid, allr(
        "the noise covariance is not positive definite at this draw")
    return out .- C * (F \ out), reasons
end

# =====================================================================
# The likelihood, without the priors that ride on it
# =====================================================================

"""
    model_log_likelihood(theta, data) -> Float64

ln L at `theta`: the sum of every data term the samplers score
(`rv_log_likelihood` + `transit_log_likelihood` + `tomogram_log_likelihood`)
less the priors `rv_log_likelihood` carries for convenience (the external
priors, and O'Neil's observation-based prior when it is on). Linear nuisance
parameters the likelihood integrates out analytically (γ under
`marginalize_gamma`, the HGCA/G23H barycentric proper motion, the IAD
reference astrometry) stay integrated out: this is the likelihood of the
sampled parameters. `-Inf` where any term is.
"""
function model_log_likelihood(theta::Theta, data::Data)
    ll = rv_log_likelihood(theta, data)
    isfinite(ll) || return -Inf
    ll -= _external_prior_lp(theta, planet_indices(theta))
    theta.params.config.parametrization.obs_prior && data.relastrom !== nothing &&
        (ll -= obs_based_log_prior(theta, data))
    lt = transit_log_likelihood(theta, data)
    isfinite(lt) || return -Inf
    lto = tomogram_log_likelihood(theta, data)
    isfinite(lto) || return -Inf
    return Float64(ll + lt + lto)
end

# =====================================================================
# Channels: n, χ² and the reason where there is none
# =====================================================================

_ms_label(names, k) = _inst_label(names, k)

# Every data channel of the likelihood at `theta`, name => record.
function _model_channels(theta::Theta, data::Data)
    params = theta.params
    cfg = params.config
    ch = Dict{String, Any}()

    # --- RV, per instrument ---------------------------------------------
    if n_rv(data) > 0
        resid, vars, reasons = _rv_fit_residuals(theta, data)
        by = _chi2_by_inst(resid, vars, data.rv_inst)
        # γ integrated out: one profiled offset per γ group, counted once.
        marg = Dict{Int, Int}()
        if cfg.parametrization.marginalize_gamma
            seen = Set{Int}()
            slots = params.layout.systemic.rv_gamma
            for k in sort!(collect(keys(by)))
                slots[k] in seen && continue
                push!(seen, slots[k]); marg[k] = 1
            end
        end
        for (k, (c, m)) in by
            ch["rv/" * _ms_label(cfg.instruments.rv_names, k)] =
                _chi2_entry(:rv, m, c; n_marginalized = get(marg, k, 0),
                            reason = get(reasons, k, nothing))
        end
    end

    # --- activity indicators scored by the likelihood -------------------
    for (name, m) in _indicator_counts(theta, data)
        ch["indicator/" * name] = _chi2_entry(:indicator, m, nothing; reason =
            "an indicator series enters through a GP covariance (activity GP or " *
            "indicator floor), not as residuals about a mean model: no χ²")
    end

    # --- photometry, per instrument -------------------------------------
    if n_phot(data) > 0
        resid, vars, reasons = _phot_fit_residuals(theta, data)
        for (k, (c, m)) in _chi2_by_inst(resid, vars, data.phot_inst)
            ch["phot/" * _ms_label(cfg.instruments.pm_names, k)] =
                _chi2_entry(:phot, m, c; reason = get(reasons, k, nothing))
        end
    end

    # --- astrometry: each term's own χ² ---------------------------------
    # relAST: two coordinates per epoch; HGCA: (μα*, μδ) at its three epochs;
    # G23H: (μα*, μδ) at its five. HGCA and G23H profile the barycentric
    # proper motion (2 linear parameters) out of their χ².
    for (key, f, n0, m0) in
            (("relastrom", relastrom_log_likelihood,
              data.relastrom === nothing ? 0 : 2 * n_relast(data.relastrom), 0),
             ("hgca", hgca_log_likelihood, data.hgca === nothing ? 0 : 6, 2),
             ("g23h", g23h_log_likelihood, data.g23h === nothing ? 0 : 10, 2))
        n0 > 0 || continue
        s = Dict{String, Any}()
        f(theta, data; sink = s)
        ch[key] = _chi2_entry(Symbol(key), get(s, "n", n0), get(s, "chi2", nothing);
                              n_marginalized = get(s, "n_marginalized", m0))
    end
    if data.iad !== nothing && n_iad(data.iad) > 0
        s = Dict{String, Any}()
        iad_log_likelihood(theta, data; sink = s)
        joint = data.gaia_dr3 !== nothing && data.gost !== nothing
        key = joint ? "iad+gaia_dr3" : "iad"
        e = haskey(s, "n") ?
            _chi2_entry(:iad, s["n"], s["chi2"]; n_marginalized = s["n_marginalized"]) :
            _chi2_entry(:iad, n_iad(data.iad), nothing; reason =
                "the IAD design is not determined (no more transits than catalogue " *
                "parameters), so the IAD term is not in the likelihood")
        if !joint && haskey(s, "n")
            per = _iad_chi2_per_inst(theta, data, params)
            per === nothing || (e["per_instrument"] = Dict{String, Any}(
                lbl => _chi2_entry(:iad, m, c) for (lbl, (c, m)) in per))
        end
        ch[key] = e
    end

    # --- transit times, per set -----------------------------------------
    if !isempty(data.transit_times)
        mods = transit_times_model(theta, data)
        for (s, md) in zip(data.transit_times, mods)
            u = s.used
            isempty(u) && continue
            c = sum(abs2, md.residual[u] ./ md.sigma[u])
            nm = isempty(s.name) ? "k$(s.planet)" : s.name
            ch["transit_times/" * nm] = _chi2_entry(:transit_times, length(u), c)
        end
    end

    # --- CCF line profiles, per set (N_eff pixels under :neff) ----------
    if !isempty(data.ccf)
        S = params.layout.systemic
        for (si, (s, md)) in enumerate(zip(data.ccf, ccf_model(theta, data)))
            w = S.ccf[si].weight
            c = 0.0; m = 0.0
            for e in eachindex(s.t)
                c += w[e] * sum(abs2, md.residual[e] ./ md.sigma[e])
                m += w[e] * length(s.v[e])
            end
            m = isinteger(m) ? Int(m) : m
            ch["ccf/" * s.tag] = _chi2_entry(:ccf, m, c)
        end
    end

    # --- Doppler tomography, per night ----------------------------------
    if !isempty(data.tomo)
        sink = NamedTuple[]
        tomogram_log_likelihood(theta, data; sink)
        for r in sink
            ch["tomography/" * r.tag] = _chi2_entry(:tomography, r.n, r.chi2; reason =
                r.chi2 === nothing ? "temporally correlated map (a noise-menu GP on " *
                "the tomogram): no white-residual χ²" : nothing)
        end
    end
    return ch
end

# The indicator points the likelihood scores: those of a joint activity GP's
# channels (not when it conditions on them, `marginalize_indicators`), and the
# indicator floor's channels no activity GP covers. Finite values only.
function _indicator_counts(theta::Theta, data::Data)
    out = Dict{String, Int}()
    isempty(data.indicators) && return out
    nms = theta.params.config.noise_models
    covered = Set{Symbol}()
    count_ch(c) = (nm = String(c); haskey(data.indicators, nm) &&
                   (out[nm] = count(isfinite, data.indicators[nm])))
    for (i, nm) in enumerate(nms)
        (nm isa ActivityGP && is_noise_model_active(theta, i)) || continue
        nm.marginalize_indicators && !nm.indicators_only && continue
        for c in nm.channels
            c === :rv && continue
            nm.indicators_only || push!(covered, c)
            count_ch(c)
        end
    end
    for (i, nm) in enumerate(nms)
        (nm isa IndicatorFloor && is_noise_model_active(theta, i)) || continue
        for c in nm.channels
            c in covered || count_ch(c)
        end
    end
    return out
end

# =====================================================================
# The draw, k, and the block
# =====================================================================

"""
    _ml_draw(chains, params, data; max_draws) -> NamedTuple or nothing

The maximum-likelihood draw of the winning model (`_winning_draw_idx`: the
modal planet count, its live slots and noise configuration). The chains carry
no per-draw likelihood (`lp` is the log-posterior), so `model_log_likelihood`
is evaluated over the winning draws, or over at most `max_draws` of them when
there are more: the `max_draws ÷ 2` highest-lp draws and the rest spread
evenly over the remainder.
"""
function _ml_draw(chains, params::Params, data::Data; max_draws::Int = _MS_MAX_DRAWS)
    flat, _ = _flatten_chains(chains)
    pool = _winning_draw_idx(chains, params)
    isempty(pool) && return nothing
    cand, how = if length(pool) <= max_draws
        pool, "every draw of the winning model"
    else
        h = max_draws ÷ 2
        ord = haskey(flat, :lp) ?
            sort(pool; by = i -> (v = flat[:lp][i]; isfinite(v) ? -v : Inf)) : pool
        top = haskey(flat, :lp) ? ord[1:h] : Int[]
        rest = haskey(flat, :lp) ? ord[(h + 1):end] : ord
        m = max_draws - length(top)
        thin = rest[unique(round.(Int, range(1, length(rest); length = m)))]
        vcat(top, thin), haskey(flat, :lp) ?
            "the $(length(top)) highest-lp draws of the winning model and " *
            "$(length(thin)) spread over the rest" :
            "$(length(thin)) draws spread over the winning model"
    end
    tdc = _td_cols(flat, params)
    best = 0; best_ll = -Inf
    for i in cand
        th = _theta_from_row(flat, i, params; tdc)
        ll = try
            model_log_likelihood(th, data)
        catch
            -Inf
        end
        (isfinite(ll) && ll > best_ll) && (best = i; best_ll = ll)
    end
    best == 0 && return nothing
    lp = haskey(flat, :lp) ? Float64(flat[:lp][best]) : nothing
    return (; index = best, ln_L = best_ll, theta = _theta_from_row(flat, best, params; tdc),
            n_evaluated = length(cand), n_pool = length(pool), selection = how, lp)
end

"""
    _free_parameters(theta) -> Vector{String}

The free parameters of the model `theta` is in: the unfrozen parameters (not
fixed, not derived) less those its trans-dim state switches off
(`_inactive_td_slots`: inactive planet slots and noise models).
"""
function _free_parameters(theta::Theta)
    L = theta.params.layout
    skip = _inactive_td_slots(theta)
    return [nm for (nm, s) in zip(L.unfrozen_names, L.unfrozen_idx) if !(s in skip)]
end

"""
    compute_model_stats(chains, data, params; log_evidence=nothing,
                        log_evidence_err=nothing, evidence_reliable=nothing,
                        evidence_method=nothing, evidence_reason=nothing,
                        max_draws=2000) -> Dict{String, Any}

Fit-quality statistics of a posterior, written to `summary.json` as
`model_stats` (and `run_info.model_stats`) by every engine's run:

- `ln_L_max` -- the log-likelihood (not the posterior) at the maximum-likelihood
  draw of the winning model (`model_log_likelihood`); `draw` says which draw
  and how it was found.
- `k` -- the free parameters of the winning model (`free_parameters` lists
  them): unfrozen, and active in its trans-dim state.
- `n` -- the data points in the likelihood, summed over `channels`.
- `BIC = k ln n − 2 ln L_max`, `AIC = 2k − 2 ln L_max`.
- `chi2`, `red_chi2` -- the total over the channels that have one, at the same
  draw, `red_chi2 = chi2 / dof` with `dof = n_χ² − k − m` (`n_χ²` the points of
  those channels, `m` the linear nuisance parameters profiled in their χ²).
- `channels` -- per channel (`rv/<instrument>`, `phot/<instrument>`,
  `indicator/<name>`, `relastrom`, `hgca`, `g23h`, `iad` or `iad+gaia_dr3`,
  `transit_times/<set>`, `ccf/<set>`, `tomography/<night>`): `n`, `chi2`, `dof`,
  `red_chi2` (dof as PPC reports it, `_chi2_dof`), `n_marginalized`, or a
  `reason` there is no χ².
- `ln_Z`, `ln_Z_err`, `evidence_reliable` -- the run's evidence when the engine
  produced one. `evidence_reason` is the `reasons["ln_Z"]` entry when it did not.
- `reasons` -- why a quantity is absent (`ln_L_max`, `BIC`, `AIC`, `chi2`,
  `ln_Z`).

docs/src/diagnostics.md gives the n and k conventions and the caveats.
"""
function compute_model_stats(chains, data::Data, params::Params;
                             log_evidence = nothing, log_evidence_err = nothing,
                             evidence_reliable = nothing, evidence_method = nothing,
                             evidence_reason = nothing,
                             max_draws::Int = _MS_MAX_DRAWS)
    ms = Dict{String, Any}()
    reasons = Dict{String, String}()
    ms["reasons"] = reasons

    # --- evidence (the engine's, referenced, never recomputed) ----------
    lz = log_evidence isa Real && isfinite(log_evidence) ? Float64(log_evidence) : nothing
    if lz === nothing
        ms["ln_Z"] = nothing
        reasons["ln_Z"] = evidence_reason isa AbstractString ? String(evidence_reason) :
                          "no evidence was given (log_evidence)"
    else
        ms["ln_Z"] = lz
        ms["ln_Z_err"] = log_evidence_err isa Real && isfinite(log_evidence_err) ?
                         Float64(log_evidence_err) : nothing
        ms["ln_Z_err"] === nothing && (reasons["ln_Z_err"] =
            "the reported estimator carries no uncertainty")
        ms["ln_Z_method"] = evidence_method
        ms["evidence_reliable"] = evidence_reliable
        :n_planets in names(chains, :parameters) && (ms["ln_Z_scope"] =
            "the trans-dimensional run's evidence, marginalised over the planet " *
            "count; the other statistics are of the winning model")
    end

    nodata = "the data carry no likelihood term"
    best = _ml_draw(chains, params, data; max_draws)
    if best === nothing
        for q in ("ln_L_max", "BIC", "AIC", "chi2", "red_chi2")
            reasons[q] = "no draw of the winning model has a finite likelihood"
            ms[q] = nothing
        end
        return ms
    end
    theta = best.theta
    ms["draw"] = Dict{String, Any}("index" => best.index, "lp" => best.lp,
        "rule" => "maximum ln L over the evaluated draws",
        "evaluated" => best.selection, "n_evaluated" => best.n_evaluated,
        "n_winning_draws" => best.n_pool)

    free = _free_parameters(theta)
    k = length(free)
    ms["k"] = k
    ms["free_parameters"] = free
    if theta.td !== nothing
        td = theta.td
        nms = params.config.noise_models
        ms["winning_model"] = Dict{String, Any}(
            "n_planets" => count(td.planet_active),
            "planet_slots" => findall(td.planet_active),
            "noise_models" => [_noise_model_label(nms[j]) for j in eachindex(nms)
                               if is_noise_model_active(theta, j)])
    end

    channels = _model_channels(theta, data)
    ms["channels"] = channels
    n = isempty(channels) ? 0 : sum(c["n"] for c in values(channels))
    ms["n"] = isinteger(n) ? Int(n) : n

    if n > 0
        lL = best.ln_L
        ms["ln_L_max"] = lL
        ms["BIC"] = k * log(n) - 2lL
        ms["AIC"] = 2k - 2lL
    else
        ms["ln_L_max"] = nothing; ms["BIC"] = nothing; ms["AIC"] = nothing
        reasons["ln_L_max"] = nodata; reasons["BIC"] = nodata; reasons["AIC"] = nodata
    end

    with = [c for c in values(channels) if c["chi2"] !== nothing]
    without = sort!([nm for (nm, c) in channels if c["chi2"] === nothing])
    if isempty(with)
        ms["chi2"] = nothing; ms["red_chi2"] = nothing
        reasons["chi2"] = isempty(channels) ? nodata :
            "no channel has a χ² (see the channels' reasons)"
    else
        c2 = sum(c["chi2"] for c in with)
        nc = sum(c["n"] for c in with)
        m = sum(c["n_marginalized"] for c in with)
        dof = nc - k - m
        ms["chi2"] = c2
        ms["chi2_n"] = isinteger(nc) ? Int(nc) : nc
        ms["dof"] = isinteger(dof) ? Int(dof) : dof
        ms["red_chi2"] = dof > 0 ? c2 / dof : nothing
        dof > 0 || (reasons["red_chi2"] =
            "n − k − m = $(dof) ≤ 0: more free parameters than data points")
        isempty(without) || (ms["chi2_omits"] = without)
    end
    return ms
end

# =====================================================================
# Run wiring
# =====================================================================

# Why a run has no ln Z to quote: the trans-dim report's reason when there is
# one, else whether the engine ran an estimator at all.
function _no_evidence_reason(summary::AbstractDict)
    ri = get(summary, "run_info", nothing)
    td = ri isa AbstractDict ? get(ri, "transdim", nothing) : nothing
    me = td isa AbstractDict ? get(td, "mixture_evidence", nothing) : nothing
    me isa AbstractDict && get(me, "reason", nothing) isa AbstractString &&
        return String(me["reason"])
    ev = get(summary, "evidence", nothing)
    ev isa AbstractDict && !isempty(ev) &&
        return "the run's evidence estimators gave no quotable value"
    return "this engine produced no evidence estimate"
end

# The evidence the run reports and its uncertainty: summary["log_z"], and the
# `se` of the estimator `evidence.reported` names when it carries one.
function _summary_evidence(summary::AbstractDict)
    lz = get(summary, "log_z", nothing)
    ev = get(summary, "evidence", nothing)
    rep = ev isa AbstractDict ? get(ev, "reported", nothing) : nothing
    err = nothing
    if rep isa AbstractString && ev isa AbstractDict
        v = get(ev, rep, nothing)
        v isa AbstractDict && (err = get(v, "se", nothing))
    end
    return (lz, err, rep isa AbstractString ? String(rep) : nothing)
end

"""
    _model_stats!(summary, chains, params, data; out_dir=nothing, max_draws)

`compute_model_stats` for a finished run, with the run's evidence and its
`evidence_reliable` flag (set by `_evidence_reliability!`, read here, not
re-derived): into `summary["model_stats"]` and `run_info["model_stats"]`, a
one-line `@info`, and `model_stats.dat` in `out_dir`. Fail-soft.
"""
function _model_stats!(summary::AbstractDict, chains, params, data;
                       out_dir = nothing, max_draws::Int = _MS_MAX_DRAWS)
    (chains isa MCMCChains.Chains && params isa Params && data isa Data) || return summary
    ms = try
        lz, err, rep = _summary_evidence(summary)
        compute_model_stats(chains, data, params; log_evidence = lz,
                            log_evidence_err = err, evidence_method = rep,
                            evidence_reliable = get(summary, "evidence_reliable", nothing),
                            evidence_reason = _no_evidence_reason(summary),
                            max_draws)
    catch e
        @warn "model_stats failed (continuing)" exception = (e, catch_backtrace())
        Dict{String, Any}("status" => "failed", "error" => sprint(showerror, e))
    end
    summary["model_stats"] = ms
    ri = get!(() -> Dict{String, Any}(), summary, "run_info")
    ri isa AbstractDict && (ri["model_stats"] = ms)
    haskey(ms, "error") && return summary
    @info "Nereus model stats: " * _model_stats_line(ms)
    if out_dir !== nothing && isdir(out_dir)
        try
            _save_run_stats_file(joinpath(out_dir, "model_stats.dat"), ms)
        catch e
            @warn "model_stats.dat not written" exception = e
        end
    end
    return summary
end

_ms_fmt(x; digits = 2) = x === nothing ? "n/a" :
    x isa Integer ? string(x) : string(round(Float64(x); digits))

# One line: what the console prints after a run.
function _model_stats_line(ms::AbstractDict)
    s = "ln L_max = $(_ms_fmt(get(ms, "ln_L_max", nothing))), " *
        "k = $(_ms_fmt(get(ms, "k", nothing))), n = $(_ms_fmt(get(ms, "n", nothing))), " *
        "BIC = $(_ms_fmt(get(ms, "BIC", nothing))), AIC = $(_ms_fmt(get(ms, "AIC", nothing))), " *
        "χ² = $(_ms_fmt(get(ms, "chi2", nothing))), " *
        "χ²_red = $(_ms_fmt(get(ms, "red_chi2", nothing); digits = 3))"
    lz = get(ms, "ln_Z", nothing)
    if lz === nothing
        s *= ", ln Z: none"
    else
        e = get(ms, "ln_Z_err", nothing)
        s *= ", ln Z = $(_ms_fmt(lz))" * (e === nothing ? "" : " ± $(_ms_fmt(e))")
        get(ms, "evidence_reliable", nothing) === false && (s *= " (UNRELIABLE)")
    end
    return s
end

"""
    _iad_chi2_per_inst(theta, data, params) -> Dict{String, Tuple{Float64, Int}} or nothing

The IAD χ² per instrument at `theta`, `label => (χ², n)`: Σ (O−C/σ)² of
`_iad_oc` (the abscissae less the orbit and the profiled catalogue
correction, σ with the instrument's jitter), which sums to the χ²_min of
`iad_log_likelihood`. An instrument is labelled by its jitter name when it has
one, else `IAD` (one instrument) or `IAD<index>`. `nothing` without IAD. Used
by `_iad_fit_summary` (PPC) and `model_stats`.
"""
function _iad_chi2_per_inst(theta, data::Data, params::Params)
    data.iad === nothing && return nothing
    fit = _iad_oc(theta, data)
    fit === nothing && return nothing
    z2 = (fit.oc ./ fit.σ) .^ 2
    inst = data.iad.inst
    names = params.config.instruments.iad_names
    ms = sort(unique(inst))
    per = Dict{String, Tuple{Float64, Int}}()
    for m in ms
        sel = inst .== m
        label = m <= length(names) && !isempty(names[m]) ? names[m] :
                length(ms) == 1 ? "IAD" : "IAD$m"
        per[label] = (sum(z2[sel]), count(sel))
    end
    return per
end

# `output.model_stats_max_draws` of a run config, else `_MS_MAX_DRAWS`.
function _model_stats_max_draws(cfg)
    cfg isa AbstractDict || return _MS_MAX_DRAWS
    out = _get(cfg, :output; default = nothing)
    out isa AbstractDict || return _MS_MAX_DRAWS
    v = _get(out, :model_stats_max_draws; default = nothing)
    return v isa Integer && v > 0 ? Int(v) : _MS_MAX_DRAWS
end
