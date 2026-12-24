# Model averaging over fits that differ only in their noise model: Bayesian
# model averaging (BMA) by the evidences and stacking of predictive
# distributions (Yao et al. 2018, Bayesian Analysis 13, 917) by the PSIS-LOO
# predictive densities of the RV points.
#
#   bma_weights        w_k ∝ π_k Z_k, the ln Z errors carried by resampling ln Z
#   stacking_weights   argmax_w Σ_i log Σ_k w_k p(y_i | y_{-i}, M_k) on the simplex,
#                      uncertainty by the Bayesian bootstrap over the points
#   loo_refit          exact leave-one-out for the points whose Pareto k̂ is too
#                      high for PSIS (a refit of the posterior without the point)
#   kfold_lpd          K-fold cross-validated densities, one refit per fold, used
#                      by model_average when a fit has too many high-k̂ points
#   model_average      the whole pass over finished run_job fits: loads each fit,
#                      replays its chain through compute_loo (RV points), refits
#                      the high-k̂ points, weighs the fits both ways and resamples
#                      the planet parameters into the two mixture posteriors
#
# The PSIS-LOO terms are those of `compute_loo`: log p(y_i | y_{-i}, θ) is the
# exact Gaussian leave-one-out of the covariance each draw scores, so a GP model
# is compared on the same footing as a white one.

using LogExpFunctions: logsumexp
using Random: AbstractRNG, MersenneTwister, randn, rand, randexp, randperm
using Statistics: mean, std, median, quantile
using DelimitedFiles: writedlm
using LaTeXStrings: @L_str

# =====================================================================
# Pointwise LOO files
# =====================================================================

"""
    write_loo_pointwise(dir, res::LooResult, data; inst_names = nothing)

Write `loo_pointwise.csv` (one row per scored point: channel, instrument, time,
observed value, `elpd_i`, Pareto k̂) and `loo_loglik.csv` (the pointwise
log-likelihood matrix, one row per point and one column per replayed draw,
headed by the chain row of each draw) into `dir`.
"""
function write_loo_pointwise(dir::AbstractString, res::LooResult, data::Data;
                             inst_names = nothing)
    mkpath(dir)
    nrv = n_rv(data)
    lab(k) = inst_names === nothing ? string(k) : _inst_label(inst_names, k)
    rows = Any[["channel" "instrument" "t" "y" "elpd_loo" "pareto_k"]]
    for i in 1:res.n_obs
        if i <= nrv
            push!(rows, ["rv" lab(data.rv_inst[i]) data.t_rv[i] data.rv[i] res.elpd_i[i] res.pareto_k[i]])
        else
            j = i - nrv
            push!(rows, ["phot" string(data.phot_inst[j]) data.t_phot[j] data.flux[j] res.elpd_i[i] res.pareto_k[i]])
        end
    end
    open(joinpath(dir, "loo_pointwise.csv"), "w") do io
        writedlm(io, reduce(vcat, rows), ',')
    end
    open(joinpath(dir, "loo_loglik.csv"), "w") do io
        writedlm(io, reshape(res.draw_idx, 1, :), ',')
        writedlm(io, res.log_lik, ',')
    end
    return dir
end

# =====================================================================
# Weights
# =====================================================================

"""
    bma_weights(log_z, log_z_se; prior = nothing, n_draws = 4000,
                rng = MersenneTwister(1)) -> NamedTuple

Posterior model probabilities w_k ∝ π_k Z_k of `K` models from their log
evidences. `w` uses the quoted ln Z; the errors enter by drawing
ln Z_k ~ N(log_z[k], log_z_se[k]) `n_draws` times, and `w_mean`, `w_sd`,
`w_lo`, `w_hi` (16th and 84th percentiles) and the `draws` (K × n_draws) of the
weights are returned with it. `prior` (default uniform) need not be normalised.
"""
function bma_weights(log_z::AbstractVector{<:Real}, log_z_se::AbstractVector{<:Real};
                     prior = nothing, n_draws::Int = 4000,
                     rng::AbstractRNG = MersenneTwister(1))
    K = length(log_z)
    K == length(log_z_se) || throw(ArgumentError("bma_weights: log_z and log_z_se differ in length"))
    K > 0 || throw(ArgumentError("bma_weights: no models"))
    all(isfinite, log_z) || throw(ArgumentError("bma_weights: a log evidence is not finite"))
    all(x -> isfinite(x) && x >= 0, log_z_se) ||
        throw(ArgumentError("bma_weights: log_z_se must be finite and >= 0"))
    lp = prior === nothing ? zeros(K) : log.(Float64.(prior))
    length(lp) == K || throw(ArgumentError("bma_weights: prior has $(length(lp)) entries for $K models"))
    soft(v) = (m = v .+ lp; exp.(m .- logsumexp(m)))
    w = soft(Float64.(log_z))
    D = Matrix{Float64}(undef, K, n_draws)
    for d in 1:n_draws
        D[:, d] = soft(Float64.(log_z) .+ Float64.(log_z_se) .* randn(rng, K))
    end
    q(f) = [quantile(view(D, k, :), f) for k in 1:K]
    return (; w, w_mean = vec(mean(D; dims = 2)), w_sd = vec(std(D; dims = 2)),
            w_lo = q(0.16), w_hi = q(0.84), draws = D)
end

# EM for the weights of a mixture of fixed densities: the stacking objective
# Σ_i a_i log Σ_k w_k p_ik is concave in w, and this fixed point increases it
# monotonically to the maximum on the simplex. `lpd` is n × K (log densities),
# `a` the point weights (sum 1).
function _stack_em(lpd::AbstractMatrix{Float64}, a::AbstractVector{Float64};
                   tol::Float64 = 1e-10, maxiter::Int = 100_000)
    n, K = size(lpd)
    m = vec(maximum(lpd; dims = 2))
    P = exp.(lpd .- m)                       # p_ik up to a per-point factor
    w = fill(1.0 / K, K)
    obj_old = -Inf
    for _ in 1:maxiter
        mix = P * w
        w = w .* (P' * (a ./ mix))
        w ./= sum(w)
        obj = sum(a .* (log.(P * w) .+ m))
        abs(obj - obj_old) < tol && break
        obj_old = obj
    end
    return w, sum(a .* (log.(P * w) .+ m))
end

"""
    stacking_weights(lpd; n_bb = 2000, rng = MersenneTwister(1)) -> NamedTuple

Stacking weights of `K` predictive distributions (Yao et al. 2018): the `w` on
the simplex that maximises Σ_i log Σ_k w_k p(y_i | y_{-i}, M_k), where
`lpd[i, k]` is the leave-one-out log predictive density of point `i` under
model `k`. Returns `w`, the objective at it (`elpd_stack`), and the Bayesian
bootstrap over the points (Dirichlet(1, …, 1) point weights, `n_bb`
replicates): `w_mean`, `w_sd`, `w_lo`, `w_hi` (16th and 84th percentiles) and
the `draws` (K × n_bb).
"""
function stacking_weights(lpd::AbstractMatrix{<:Real}; n_bb::Int = 2000,
                          rng::AbstractRNG = MersenneTwister(1))
    L = Float64.(lpd)
    n, K = size(L)
    (n > 0 && K > 0) || throw(ArgumentError("stacking_weights: empty lpd matrix"))
    all(isfinite, L) || throw(ArgumentError("stacking_weights: a log predictive density is not finite"))
    w, obj = _stack_em(L, fill(1.0 / n, n))
    D = Matrix{Float64}(undef, K, n_bb)
    for b in 1:n_bb
        g = randexp(rng, n); a = g ./ sum(g)
        D[:, b] = _stack_em(L, a)[1]
    end
    q(f) = [quantile(view(D, k, :), f) for k in 1:K]
    return (; w, elpd_stack = obj * n, w_mean = vec(mean(D; dims = 2)),
            w_sd = vec(std(D; dims = 2)), w_lo = q(0.16), w_hi = q(0.84), draws = D)
end

"""
    mixture_indices(n_draws, w, n; rng) -> Vector{Tuple{Int,Int}}

`n` (model, draw) pairs of a mixture posterior with weights `w`: the model of
each pair is drawn from `w`, and the draw uniformly from that model's
`n_draws[k]` posterior draws, so each model's joint draws stay joint.
"""
function mixture_indices(n_draws::AbstractVector{<:Integer}, w::AbstractVector{<:Real}, n::Int;
                         rng::AbstractRNG = MersenneTwister(1))
    length(n_draws) == length(w) || throw(ArgumentError("mixture_indices: one weight per model"))
    all(>=(0), w) && sum(w) > 0 || throw(ArgumentError("mixture_indices: weights must be >= 0, not all 0"))
    c = cumsum(Float64.(w)) ./ sum(w)
    out = Vector{Tuple{Int,Int}}(undef, n)
    for j in 1:n
        k = something(findfirst(>=(rand(rng)), c), length(c))
        out[j] = (k, rand(rng, 1:n_draws[k]))
    end
    return out
end

# =====================================================================
# Exact leave-one-out refits
# =====================================================================

# `data` with the RV error of point `i` scaled by `inflate`: the point keeps its
# place (every per-point array, indicator and instrument stays aligned) and
# carries no information on θ, so the posterior is p(θ | y_{-i}) up to a factor
# that does not depend on θ to within 1/inflate².
function _inflate_rv_point(data::Data, i::Int, inflate::Float64)
    err = copy(data.rv_err); err[i] *= inflate
    return Data((f === :rv_err ? err : getfield(data, f) for f in fieldnames(Data))...)
end

# Affine-invariant stretch moves (Goodman & Weare 2010) on the bounded-space
# posterior, walkers started from posterior draws. Returns the positions after
# `n_steps` steps, every `thin` steps after `n_burn`.
function _stretch_sample(logp, X0::Matrix{Float64}, n_steps::Int, n_burn::Int, thin::Int,
                         rng::AbstractRNG; a::Float64 = 2.0)
    d, nw = size(X0)
    X = copy(X0); lp = [logp(view(X, :, w)) for w in 1:nw]
    out = Vector{Vector{Float64}}()
    half = [1:2:nw, 2:2:nw]
    for s in 1:n_steps
        for h in 1:2
            act, oth = half[h], half[3 - h]
            zs = [((a - 1) * rand(rng) + 1)^2 / a for _ in act]
            js = [oth[rand(rng, 1:length(oth))] for _ in act]
            props = [X[:, js[q]] .+ zs[q] .* (X[:, w] .- X[:, js[q]]) for (q, w) in enumerate(act)]
            lps = Vector{Float64}(undef, length(act))
            Threads.@threads for q in eachindex(act)
                lps[q] = logp(props[q])
            end
            for (q, w) in enumerate(act)
                if log(rand(rng)) < (d - 1) * log(zs[q]) + lps[q] - lp[w]
                    X[:, w] = props[q]; lp[w] = lps[q]
                end
            end
        end
        if s > n_burn && (s - n_burn) % thin == 0
            for w in 1:nw
                push!(out, X[:, w])
            end
        end
    end
    return out
end

"""
    loo_refit(chains, params, data, points; n_steps = 3000, n_burn = 1500,
              n_keep = 600, n_walkers = nothing, inflate = 1e6,
              agp_conditional = false, max_dense_obs = 2000,
              rng = MersenneTwister(1)) -> Vector{Float64}

Exact leave-one-out log predictive density, log p(y_i | y_{-i}), of each RV
point in `points`, for the points where PSIS-LOO is unreliable (Pareto k̂ > 0.7).
For each point the posterior is sampled again without it: its error is scaled by
`inflate`, which removes its information on θ and keeps every per-point array
aligned, and an affine-invariant ensemble (`n_walkers`, default
max(2d + 2, 64)) started from draws of the full posterior runs `n_steps` steps
in bounded space, of which the last `n_steps - n_burn` are kept (about
`n_keep` draws). The predictive is the average over those draws of the same
pointwise term `compute_loo` uses, log p(y_i | y_{-i}, θ) from the original
data: log (1/S) Σ_s p(y_i | y_{-i}, θ_s).
"""
function loo_refit(chains, params::Params, data::Data, points::AbstractVector{<:Integer};
                   kwargs...)
    return [only(_heldout_lpd(chains, params, data, [Int(i)]; kwargs...)) for i in points]
end

"""
    kfold_lpd(chains, params, data, folds; n_steps = 3000, n_burn = 1500, ...)
        -> Vector{Float64}

Cross-validated log predictive density of every RV point: for each fold (a
vector of RV point indices; the folds partition the points) the posterior is
sampled again with the errors of all its points scaled by `inflate`, and each
held-out point i gets log (1/S) Σ_s p(y_i | y_{-i}, θ_s) over those draws, the
pointwise term of `compute_loo`. θ is fitted without the whole fold, so the
estimate is slightly pessimistic against exact leave-one-out; it costs one
refit per fold instead of one per point. Keyword arguments as
[`loo_refit`](@ref).
"""
function kfold_lpd(chains, params::Params, data::Data, folds::AbstractVector; kwargs...)
    out = fill(NaN, n_rv(data))
    for f in folds
        out[f] = _heldout_lpd(chains, params, data, collect(Int, f); kwargs...)
    end
    any(isnan, out) && throw(ArgumentError("kfold_lpd: the folds do not cover every RV point"))
    return out
end

"""
    kfold_folds(n, k; rng = MersenneTwister(1)) -> Vector{Vector{Int}}

A random partition of the points 1:n into `k` folds of near-equal size.
"""
function kfold_folds(n::Integer, k::Integer; rng::AbstractRNG = MersenneTwister(1))
    1 <= k <= n || throw(ArgumentError("kfold_folds: need 1 <= k <= n"))
    p = randperm(rng, n)
    return [sort(p[j:k:n]) for j in 1:k]
end

# How the predictive densities of `model_average` are scored, from the points
# above the k̂ threshold in each fit: plain PSIS-LOO, PSIS with exact refits of
# those points, or K-fold for every fit once one has more than `max_refits`.
function _lpd_plan(bad::AbstractVector, refit::Bool, max_refits::Integer)
    refit || return "psis"
    all(isempty, bad) && return "psis"
    return maximum(length, bad) > max_refits ? "kfold" : "psis+refit"
end

# log p(y_i | y_{-i}, θ) averaged over a posterior sampled without the points in
# `group` (their errors scaled by `inflate`), for each i in `group`.
function _heldout_lpd(chains, params::Params, data::Data, group::Vector{Int};
                      n_steps::Int = 3000, n_burn::Int = 1500, n_keep::Int = 600,
                      n_walkers::Union{Nothing,Int} = nothing, inflate::Real = 1e6,
                      agp_conditional::Bool = false, max_dense_obs::Int = 2000,
                      rng::AbstractRNG = MersenneTwister(1))
    n_burn < n_steps || throw(ArgumentError("loo_refit: n_burn must be below n_steps"))
    for i in group
        1 <= i <= n_rv(data) || throw(ArgumentError("loo_refit: point $i is not an RV point"))
    end
    flat, n_total = _flatten_chains(chains)
    tdc = _td_cols(flat, params)
    d = length(params.layout.unfrozen_names)
    nw = n_walkers === nothing ? max(2d + 2, 64) : n_walkers
    iseven(nw) || (nw += 1)
    thin = max(1, ((n_steps - n_burn) * nw) ÷ max(n_keep, 1))
    dat_g = data
    for i in group
        dat_g = _inflate_rv_point(dat_g, i, Float64(inflate))
    end
    tgt = NereusTarget(params, dat_g; unconstrained = false)
    logp = x -> LogDensityProblems.logdensity(tgt, x)
    X0 = Matrix{Float64}(undef, d, nw)
    for w in 1:nw
        th = _theta_from_row(flat, rand(rng, 1:n_total), params; tdc = tdc)
        X0[:, w] = unfrozen_values(th)
    end
    draws = _stretch_sample(logp, X0, n_steps, n_burn, thin, rng)
    vals = [Float64[] for _ in group]
    for x in draws
        th = Theta{Float64}(params)
        set_unfrozen!(th, x)
        v = try
            _pointwise_loo_rv(th, data, max_dense_obs; agp_conditional = agp_conditional)
        catch err
            (err isa ArgumentError && startswith(err.msg, _NONFINITE_PREFIX)) || rethrow()
            nothing
        end
        v === nothing && continue
        for (j, i) in enumerate(group)
            isfinite(v[i]) && push!(vals[j], v[i])
        end
    end
    out = Float64[]
    for (j, i) in enumerate(group)
        isempty(vals[j]) && throw(ArgumentError("loo_refit: no finite predictive draw for point $i"))
        push!(out, logsumexp(vals[j]) - log(length(vals[j])))
    end
    return out
end

# =====================================================================
# A finished run_job fit
# =====================================================================

"""
    load_fit(config_path; chains_path) -> (; chains, params, data, cfg, summary)

The chains and the rebuilt model of a finished `run_job` fit: the job config it
ran (`config_path`, JSON) and its `chains.nc`. `summary` is the fit's
`summary.json` when it sits next to the chains, else `nothing`.
"""
function load_fit(config_path::AbstractString;
                  chains_path::AbstractString = joinpath(dirname(config_path), "out", "chains.nc"))
    isfile(config_path) || throw(ArgumentError("load_fit: no config at $config_path"))
    isfile(chains_path) || throw(ArgumentError("load_fit: no chains at $chains_path"))
    cfg = _plain(JSON3.read(read(config_path, String); allow_inf = true))
    chains, _ = load_chains(String(chains_path))
    data, irv, ipm, ias, iiad, _ = _build_data(_get(cfg, :data; default = Dict());
                                       astrometry = _get(cfg, :astrometry; default=Dict()),
                                       star = _get(cfg, :star; default = nothing),
                                               obliquity = _obliquity_cfg(cfg),
                                               pm_planets = _cfg_pm_planets(cfg))
    star = _build_star(_get(cfg, :star; default = Dict()))
    gaia = _resolve_gaia_plx(cfg, star)
    params, _, _ = _build_model(cfg, data, star, irv, ipm, ias, iiad; gaia_plx = gaia)
    if density_active(params) && _job_sampler_name(cfg) in _DENSITY_FREE_ENGINES
        params = without_density_reparam(params, data)
    end
    sp = joinpath(dirname(chains_path), "summary.json")
    summary = isfile(sp) ? _plain(JSON3.read(read(sp, String); allow_inf = true)) : nothing
    return (; chains, params, data, cfg, summary, star)
end

# ln Z and its error from a fit's summary. `:tempered` is the tempered value the
# run quotes (H+, else TI+, SS+, plain TI; `_TEMPERED_QUOTE_ORDER`); a key
# (`"bridge"`, `"ss_plus"`, ...) takes that estimator.
function _fit_log_z(summary, which)
    summary === nothing && throw(ArgumentError("model_average: a fit has no summary.json"))
    ev = get(summary, "evidence", nothing)
    ev isa AbstractDict || throw(ArgumentError("model_average: a fit has no evidence block"))
    keys_ = which === :tempered ? collect(_TEMPERED_QUOTE_ORDER) : [String(which)]
    for k in keys_
        e = get(ev, k, nothing)
        if e isa AbstractDict && get(e, "log_z", nothing) isa Real && isfinite(e["log_z"])
            se = get(e, "se", 0.0)
            return (Float64(e["log_z"]), se isa Real && isfinite(se) ? Float64(se) : 0.0, k)
        end
    end
    throw(ArgumentError("model_average: no $(which) evidence in the fit's summary"))
end

# Per-draw planet quantities of a fit: K (m/s), the mass (M⊕; the true mass
# where the inclination is known, else M sin i), e and Tc (BJD), per planet.
# The stellar mass is drawn per sample from the star block (M_s, sigma_M_s).
function _planet_draws(fit; rng::AbstractRNG)
    flat, n = _flatten_chains(fit.chains)
    st = fit.star
    Ms = st.M_s === nothing ? nothing :
         (st.sigma_M_s === nothing ? Float64(st.M_s) :
          Float64(st.M_s) .+ Float64(st.sigma_M_s) .* randn(rng, n))
    der = compute_derived(fit.chains, fit.params; M_s = Ms, R_s = st.R_s,
                          T_eff = st.T_eff, t_ref = fit.data.t_ref)
    out = Dict{String, Vector{Float64}}()
    for (k, dp) in enumerate(der)
        v = dp.values
        Kk = haskey(flat, Symbol("K_k$k")) ? Vector{Float64}(flat[Symbol("K_k$k")]) : get(v, "K", nothing)
        Kk === nothing || (out["K_k$k"] = Kk)
        m = get(v, "mass_earth", get(v, "msini_earth", nothing))
        m === nothing || (out["Mp_k$k"] = m)
        haskey(v, "ecc") && (out["e_k$k"] = v["ecc"])
        haskey(v, "Tc") && (out["Tc_k$k"] = v["Tc"])
    end
    return out, n
end

"""
    ModelAverageResult

Output of [`model_average`](@ref): the `labels` of the fits, their `log_z`,
`log_z_se` and the estimator used, `bma` and `stacking` (the NamedTuples of
[`bma_weights`](@ref) and [`stacking_weights`](@ref)), the RV leave-one-out
predictive densities `lpd` (points × fits, PSIS-LOO with exact refits where
k̂ > `k_threshold`, or K-fold cross-validation; `lpd_method`), the Pareto
`pareto_k` (points × fits), the points above the k̂ threshold per fit
(`refit_points`), the per-fit planet `draws`, and the `bma_draws` and
`stack_draws` mixture posteriors (quantity => draws).
"""
struct ModelAverageResult
    labels::Vector{String}
    log_z::Vector{Float64}
    log_z_se::Vector{Float64}
    evidence::Vector{String}
    bma::NamedTuple
    stacking::NamedTuple
    lpd::Matrix{Float64}
    pareto_k::Matrix{Float64}
    refit_points::Vector{Vector{Int}}
    lpd_method::String
    draws::Vector{Dict{String, Vector{Float64}}}
    bma_draws::Dict{String, Vector{Float64}}
    stack_draws::Dict{String, Vector{Float64}}
end

"""
    model_average(configs; labels, chains_paths = nothing, evidence = :tempered,
                  prior = nothing, loo_n_draws = 1000, k_threshold = 0.7,
                  refit = true, refit_kwargs = (;), max_refits = 20, n_folds = 10, n_mix = 20000,
                  n_lnz = 4000, n_bb = 2000, rng = MersenneTwister(1),
                  output_dir = nothing) -> ModelAverageResult

Bayesian model averaging and stacking over `K` finished `run_job` fits of the
same data that differ only in their noise model (`configs`: the job configs;
the chains default to `<config dir>/out/chains.nc`).

- BMA weights w_k ∝ π_k Z_k from each fit's ln Z (`evidence = :tempered`, the
  tempered estimate the fit quotes; or an estimator key such as `"bridge"`),
  with the ln Z errors carried by resampling ln Z (`n_lnz` draws).
  `log_z_offset[k]` is added to fit k's ln Z first: a fit that scores more data
  than the others (an `ActivityGP` scoring the indicators with the RVs) is put
  on their data by subtracting the evidence of its extra data.
- Stacking weights from the PSIS-LOO predictive densities of the RV points
  (`compute_loo` with `channels = :rv` on `loo_n_draws` draws of each chain; a
  joint `ActivityGP` is scored by its RV predictive conditional on the
  indicators). Photometry is not scored: it carries the same model in every fit.
  Points with Pareto k̂ > `k_threshold` get the exact leave-one-out density from
  [`loo_refit`](@ref) when `refit` is true. When any fit has more than
  `max_refits` such points, every fit is scored instead by `n_folds`-fold
  cross-validation on the same folds ([`kfold_lpd`](@ref)): one refit per fold
  rather than per point. `lpd_method` records which ("psis", "psis+refit",
  "kfold"). Uncertainties by the Bayesian
  bootstrap over the points (`n_bb` replicates).
- The two mixture posteriors of K, the planet mass, e and Tc of every planet,
  `n_mix` draws each (each model's draws kept joint).

With `output_dir`, `model_average.json` (weights, ln Z, k̂ summary, refits),
`model_average_lpd.csv` and the mixture draws (`mixture_bma.csv`,
`mixture_stacking.csv`) are written there.
"""
function model_average(configs::AbstractVector{<:AbstractString};
                       labels::AbstractVector{<:AbstractString} = [basename(dirname(c)) for c in configs],
                       chains_paths = nothing, evidence = :tempered, prior = nothing,
                       log_z_offset = nothing, loo_n_draws::Int = 1000, k_threshold::Real = 0.7,
                       refit::Bool = true, refit_kwargs = (;), max_refits::Int = 20,
                       n_folds::Int = 10, n_mix::Int = 20000,
                       n_lnz::Int = 4000, n_bb::Int = 2000,
                       rng::AbstractRNG = MersenneTwister(1),
                       output_dir::Union{Nothing,AbstractString} = nothing)
    K = length(configs)
    K >= 2 || throw(ArgumentError("model_average: needs at least two fits"))
    length(labels) == K || throw(ArgumentError("model_average: one label per fit"))
    lz = Float64[]; lzse = Float64[]; evk = String[]
    lpd_cols = Vector{Vector{Float64}}(); kcols = Vector{Vector{Float64}}()
    refits = Vector{Vector{Int}}(); draws = Dict{String, Vector{Float64}}[]; ndr = Int[]
    fits = NamedTuple[]
    t_ref = nothing; y_ref = nothing
    for (j, c) in enumerate(configs)
        cp = chains_paths === nothing ? joinpath(dirname(c), "out", "chains.nc") : chains_paths[j]
        fit = load_fit(c; chains_path = cp)
        # the same RV points in every fit
        if y_ref === nothing
            t_ref, y_ref = copy(fit.data.t_rv), copy(fit.data.rv)
        elseif fit.data.t_rv != t_ref || fit.data.rv != y_ref
            throw(ArgumentError("model_average: fit $(labels[j]) has different RV data"))
        end
        z, se, k = _fit_log_z(fit.summary, evidence)
        push!(lz, z); push!(lzse, se); push!(evk, k)
        res = compute_loo(fit.chains, fit.params, fit.data; n_draws = loo_n_draws,
                          rng = rng, channels = :rv, agp_conditional = true)
        push!(lpd_cols, copy(res.elpd_i)); push!(kcols, res.pareto_k)
        push!(refits, refit ? findall(>(k_threshold), res.pareto_k) : Int[])
        dr, n = _planet_draws(fit; rng = rng)
        push!(draws, dr); push!(ndr, n)
        push!(fits, (; chains = fit.chains, params = fit.params, data = fit.data))
        output_dir === nothing || write_loo_pointwise(joinpath(output_dir, "loo_" * labels[j]), res, fit.data)
    end
    # Exact refits per bad point while they are few; past `max_refits` in any fit
    # (a joint activity GP can leave most points above the threshold), every fit
    # is scored by `n_folds`-fold cross-validation on the same folds instead, so
    # the stacking compares like with like.
    method = _lpd_plan(refits, refit, max_refits)
    if method == "kfold"
        folds = kfold_folds(length(y_ref), n_folds; rng = rng)
        for (j, f) in enumerate(fits)
            @info "model_average: $(labels[j]): $(n_folds)-fold cross-validation ($(length(refits[j])) points above k̂ = $k_threshold)"
            lpd_cols[j] = kfold_lpd(f.chains, f.params, f.data, folds;
                                    agp_conditional = true, rng = rng, refit_kwargs...)
        end
    elseif method == "psis+refit"
        for (j, f) in enumerate(fits)
            isempty(refits[j]) && continue
            @info "model_average: $(labels[j]): exact refits of $(length(refits[j])) points"
            lpd_cols[j][refits[j]] = loo_refit(f.chains, f.params, f.data, refits[j];
                                               agp_conditional = true, rng = rng, refit_kwargs...)
        end
    end
    lpd = reduce(hcat, lpd_cols); kmat = reduce(hcat, kcols)
    if log_z_offset !== nothing
        length(log_z_offset) == K || throw(ArgumentError("model_average: one log_z_offset per fit"))
        lz .+= Float64.(log_z_offset)
    end
    bma = bma_weights(lz, lzse; prior = prior, n_draws = n_lnz, rng = rng)
    stk = stacking_weights(lpd; n_bb = n_bb, rng = rng)
    q = intersect((keys(d) for d in draws)...)
    mix(w) = begin
        idx = mixture_indices(ndr, w, n_mix; rng = rng)
        Dict{String, Vector{Float64}}(p => [draws[k][p][i] for (k, i) in idx] for p in q)
    end
    r = ModelAverageResult(collect(String.(labels)), lz, lzse, evk, bma, stk, lpd, kmat,
                           refits, method, draws, mix(bma.w), mix(stk.w))
    output_dir === nothing || _write_model_average(output_dir, r)
    return r
end

# JSON has no NaN or Inf: non-finite numbers are written as null
_json_finite(x::AbstractFloat) = isfinite(x) ? x : nothing
_json_finite(x::AbstractDict) = Dict{String,Any}(String(k) => _json_finite(v) for (k, v) in x)
_json_finite(x::AbstractArray) = map(_json_finite, x)
_json_finite(x) = x

function _write_model_average(dir::AbstractString, r::ModelAverageResult)
    mkpath(dir)
    nt(x) = Dict(String(k) => v for (k, v) in pairs(x) if k != :draws)
    js = Dict{String,Any}(
        "labels" => r.labels, "log_z" => r.log_z, "log_z_se" => r.log_z_se, "evidence" => r.evidence,
        "bma" => nt(r.bma), "stacking" => nt(r.stacking),
        # a NaN k̂ (the PSIS tail fit degenerated) is an unreliable point: it counts
        # above 0.7, and the column maximum is then unknown (null)
        "pareto_k_max" => vec(maximum(r.pareto_k; dims = 1)),
        "pareto_k_gt_0p7" => vec(count(k -> !(k <= 0.7), r.pareto_k; dims = 1)),
        "pareto_k_nan" => vec(count(isnan, r.pareto_k; dims = 1)),
        "refit_points" => r.refit_points, "lpd_method" => r.lpd_method, "n_points" => size(r.lpd, 1),
        "elpd_loo" => vec(sum(r.lpd; dims = 1)))
    open(joinpath(dir, "model_average.json"), "w") do io
        JSON3.pretty(io, _json_finite(js))
    end
    open(joinpath(dir, "model_average_lpd.csv"), "w") do io
        writedlm(io, reshape(r.labels, 1, :), ','); writedlm(io, r.lpd, ',')
    end
    for (nm, d) in (("bma", r.bma_draws), ("stacking", r.stack_draws))
        ks = sort(collect(keys(d)))
        open(joinpath(dir, "mixture_$nm.csv"), "w") do io
            writedlm(io, reshape(ks, 1, :), ','); writedlm(io, reduce(hcat, [d[k] for k in ks]), ',')
        end
    end
    return dir
end

"""
    fit_planet_draws(config_path; chains_path, rng) -> Dict{String, Vector{Float64}}

Per-draw K, planet mass (M⊕), e and Tc of every planet of a finished fit, as
`model_average` takes them (keys `K_k1`, `Mp_k1`, `e_k1`, `Tc_k1`, ...). Used
for the trans-dimensional menu run whose marginal `plot_model_average` adds.
"""
function fit_planet_draws(config_path::AbstractString;
                          chains_path::AbstractString = joinpath(dirname(config_path), "out", "chains.nc"),
                          rng::AbstractRNG = MersenneTwister(1))
    return first(_planet_draws(load_fit(config_path; chains_path = chains_path); rng = rng))
end

const _MA_QUANTITIES = (("K", L"K\;(\mathrm{m\,s^{-1}})"), ("Mp", L"M_\mathrm{p}\;(M_\oplus)"), ("e", L"e"),
                        ("Tc", L"T_\mathrm{c} - T_0\;(\mathrm{min})"))

"""
    plot_model_average(r::ModelAverageResult; menu = nothing, file = nothing,
                       save_pdf = false, planet_names = nothing) -> Figure

Posterior of K, the planet mass, e and Tc of every planet (one row per planet)
under each noise model, the BMA mixture, the stacking mixture and, with `menu`
(the draws of [`fit_planet_draws`](@ref) for a trans-dimensional noise-menu
run), the menu marginal. Each entry shows the median with its 68% (thick) and
95% (thin) intervals, the label carrying the model weight. Tc is in minutes from
the stacking median.
"""
@fontsizes function plot_model_average(r::ModelAverageResult; menu = nothing,
                            file::Union{Nothing,AbstractString} = nothing,
                            save_pdf::Bool = false, planet_names = nothing)
    planets = sort(unique(parse(Int, split(k, "_k")[2]) for k in keys(r.bma_draws)))
    entries = Tuple{String, Dict{String,Vector{Float64}}}[]
    for (j, l) in enumerate(r.labels)
        push!(entries, (string(l, "  (", round(r.bma.w[j]; digits = 2), ", ",
                               round(r.stacking.w[j]; digits = 2), ")"), r.draws[j]))
    end
    push!(entries, ("BMA", r.bma_draws)); push!(entries, ("Stacking", r.stack_draws))
    menu === nothing || push!(entries, ("Menu", menu))
    ne = length(entries)
    cols = [get(cgrad(NEREUS_CMAP), x) for x in range(0.0, 1.0; length = ne)]
    fig = with_theme(nereus_theme()) do
        f = Figure(size = (360 * length(_MA_QUANTITIES), 70 + 34 * ne * length(planets)))
        for (row, k) in enumerate(planets), (c, (q, lab)) in enumerate(_MA_QUANTITIES)
            key = "$(q)_k$k"
            haskey(r.stack_draws, key) || continue
            ref = q == "Tc" ? median(r.stack_draws[key]) : 0.0
            scale = q == "Tc" ? 1440.0 : 1.0
            pn = planet_names === nothing ? "planet $k" : planet_names[k]
            ax = Axis(f[row, c]; xlabel = lab, title = c == 1 ? pn : "",
                      yticks = (1:ne, [e[1] for e in reverse(entries)]),
                      yticklabelsvisible = c == 1, yminorticksvisible = false)
            for (j, (name, d)) in enumerate(reverse(entries))
                haskey(d, key) || continue
                x = (d[key] .- ref) .* scale
                x = x[isfinite.(x)]
                isempty(x) && continue
                q2 = quantile(x, (0.025, 0.16, 0.5, 0.84, 0.975))
                col = cols[ne + 1 - j]
                lines!(ax, [q2[1], q2[5]], [j, j]; color = col, linewidth = 1.5)
                lines!(ax, [q2[2], q2[4]], [j, j]; color = col, linewidth = 5)
                scatter!(ax, [q2[3]], [j]; color = :black, markersize = 9)
            end
            ylims!(ax, 0.4, ne + 0.6)
        end
        f
    end
    file === nothing || _save_plot(file, fig; save_pdf = save_pdf)
    return fig
end
