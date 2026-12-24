# Parallel-tempered affine-invariant ensemble MCMC (pt_emcee).
#
# Vousden, Farr & Mandel 2016 (arXiv:1501.05823): tempered Goodman-Weare
# ensemble sampler. `n_temps` temperatures × `n_walkers` walkers per
# temperature; stretch moves within each temp + adjacent-temp swaps.
# Successor to emcee 2.x's `PTSampler` (removed in emcee 3.x because the
# affine-invariance argument fails under tempering); the algorithm
# Vines+ 2023 used for HD 18599.
#
# Why alongside `sample_pt`: single-walker Pigeons PT is mathematically
# clean but brittle on multimodal posteriors. The ensemble-per-temp
# structure lets pt_emcee exit local modes single-walker cold chains get
# stuck in — targeted fix for cases like HD 18599's
# Keplerian/activity/eccentricity degeneracy.
#
# This implementation:
# - **Walkers live in BOUNDED parameter space** — exactly matching
#   emcee 2.x's PTSampler. Proposals outside the prior support
#   (`log_prior(theta) = -Inf`) get auto-rejected by the M-H ratio,
#   no Jacobian, no transform. An earlier version of this file used
#   unconstrained space, which introduced a Jacobian gradient that
#   acted as a soft wall near prior edges; the stretch move overshot
#   into the smooth-but-penalized tail, killing acceptance. emcee
#   does it the simple way.
#   A LogUniform / ModJeffreys parameter moves in log(x + s), where its
#   prior is exactly flat: still a hard-walled box, and the Jacobian
#   cancels the prior's 1/(x + s), so there is no gradient to act as a
#   wall (see the note in `sample_pt_emcee`).
#   The exception is a full-circle angle (Mo, Ω, λ, ω under `:ew`; see
#   src/circular.jl), whose window is a chart and not a wall: its seam
#   is moved to the emptiest arc of the cold ensemble halfway through
#   burn-in, with every pruning pass and at the end of burn-in
#   (`_pt_ensemble_recut!`, `_pt_recut_due`), so the chart is fixed for
#   every recorded step.
# - **Node flip** for astrometry-only planets: a tempered M-H move to the
#   mirror (Ω + π, ω + π), the exactly degenerate solution the stretch move
#   cannot reach (src/samplers/node_flip.jl).
# - **Flat parallelism** across (temperature, half-ensemble walker)
#   pairs in each half-step — n_temps × n_walkers/2 independent tasks.
# - **Per-thread Theta, RNG, and proposal buffers** — race-free, no
#   per-step allocation.
# - **reddemcee evidence stack**: feeds EvidenceAccumulator for
#   TI+ / SS+ / H+ in addition to vanilla trapezoidal TI.
# - **Progress bar**: Nereus's `ProgressBar` with acceptance, the ladder's
#   swap rates, the cold log-posterior, R-hat/ESS naming the worst science
#   parameter (over a rolling window during burn-in) and ETA; and an optional
#   JSON-lines progress log of the same, one line per check.
#
# Caveat: affine-invariance of the stretch move is broken under
# tempering. Cite Vousden+ 2016 (the `ptemcee` package), not emcee.

using Random

# Deterministic per-walker stream seed. Mixed arithmetically (not via
# `hash`) so it is stable across Julia versions.
@inline function _walker_seed(seed::Integer, half::Integer, i::Integer)
    s = reinterpret(UInt64, Int64(seed))
    s * 0x9e3779b97f4a7c15 + UInt64(half) * 0x517cc1b727220a95 + UInt64(i)
end
using MCMCChains
using Statistics: cov, quantile, median, std
using LinearAlgebra: cholesky, logdet, Symmetric, norm, I, issuccess, ldiv!
import Dates, JSON3

# Loaded here before all three PT ensemble samplers (see src/Nereus.jl).
include("draws_finalize.jl")

export sample_pt_emcee, PTemceeResult, mode_laplace_evidence

"""
    PTemceeResult

Container for a `sample_pt_emcee` run.

# Fields
- `chains::MCMCChains.Chains` — β=1 walkers, post-burnin, flattened, in bounded space
  (circular angles in the window re-charted at the end of burn-in, so contiguous).
- `log_evidence::Float64` — evidence to USE: `log_evidence_bridge` when it is
  usable; otherwise the tempered value (H+) when its ladder can carry it (the
  positive-temperature head is included and the inputs are usable) and it agrees with the mode-Laplace cross-check within
  `laplace_switch_tol`; otherwise `log_evidence_laplace`, with a warning (the
  tempered estimators fail catastrophically on phase-transition / signal-locked
  posteriors; mode-Laplace does not). `NaN`, with a warning, only when none of
  them is available. Under `untemper_transit` with photometry the tempered value
  is relative and mode-Laplace absolute, so there is no switch. See
  [`mode_laplace_evidence`](@ref).
- `log_evidence_laplace::Float64` — mode-anchored Laplace evidence from the cold
  chain, a Gaussian approximation at the mode; phase-transition-immune. NaN if
  not computable. On 51 Peg (unimodal, tightly determined), converged, it sits
  Δln Z = 5.5 above bridge and reference-path, which agree with each other to
  0.07 and are validated against exact truth on a curved 15-D target; on an
  RV + Hipparcos-IAD companion within 0.25 of bridge. A warning says when it
  is more than `bridge_warn_tol` from bridge in ln Z, where a single Gaussian
  reference may be missing modes.
- `log_evidence_bridge::Float64` — bridge-sampling evidence from the same cold
  chain (Meng & Wong optimal bridge). This is the HEADLINE when it is usable:
  it never touches the prior end and makes no Gaussianity assumption. Usable
  means `_bridge_guard` passes: the chain has converged (worst R-hat ≤ 1.1)
  and the least ESS is at least `q`'s d + d(d+1)/2 parameters; otherwise it
  is biased low, and the value here is NaN with a warning saying which. It costs
  `bridge_n` likelihood evaluations: the posterior at the kept draws is read
  off their `:lp`, after a check against a full evaluation at a few of them
  (`bridge_evidence`). NaN if not computable.
- `evidence::EvidenceReport` — full TI / TI+ / SS+ / H+ tempered stack (raw,
  whether or not it is quotable; summary.json carries the values only when it
  is).
- `acceptance_within::Vector{Float64}` — within-temp stretch acceptance per temp.
- `acceptance_swap::Vector{Float64}` — swap acceptance between (k, k+1). A tiny
  `minimum(acceptance_swap)` (≪0.1) that won't rise with more temps signals a
  phase transition; below `swap_min` the tempered evidence is not quotable.
- `betas::Vector{Float64}` — β ladder used.
- `n_evals::Int` — total likelihood evaluations.
- `stray_resets::Int` — walker states re-seeded by the burn-in fixed-gap reset.
- `ladder::LadderHistory` — the ladder, the swap acceptance and the swap mean
  distance at every step, and `⟨log L⟩` per rung: what [`plot_ladder_rates`](@ref)
  and [`plot_beta_ladder`](@ref) draw. See [`LadderHistory`](@ref).
- `stop::NamedTuple` — how the run ended: `(; stopped, step, n_steps, n_draws,
  stop_file)`. `stopped` is `"steps"` (ran to `n_steps`), `"converged"` (the
  `convergence_stop` gate), `"interrupted"` (Ctrl-C after burn-in),
  `"requested"` (the stop file appeared), `"max_seconds"` or `"max_evals"`;
  `step` is the last step recorded and `n_draws` the rows kept (walkers × kept
  steps).
- `acceptance_de::Vector{Float64}` — within-temp acceptance of the
  differential-evolution move per temp (`de_move`); NaN where none was proposed.
- `drift` — the collective-drift check of the β=1 ensemble
  ([`ensemble_drift`](@ref)): a `Dict` with each parameter's z for a trend of
  the walkers' mean through the recorded steps and the parameters over the
  threshold -- a drift every walker shares, which R-hat and ESS cannot see --
  or `nothing` when the run was too short to test.
- `n_burnin_used::Int` — the steps before the recording began: `n_burnin`, or
  more when `extend_burnin` ran burn-in on while the β = 1 rung was split
  between modes, plus the steps `trim_burnin` dropped. The chain holds the
  steps from `n_burnin_used + 1` to the last, thinned.
- `n_trimmed::Int` — the recorded (thinned) steps `trim_burnin` dropped; 0
  when it is off or found nothing to drop.
- `burnin_trim::NamedTuple` — the test for walkers still settling into the
  main mode during the recorded run, run whether or not `trim_burnin` is on:
  `(; applied, verdict, cut_step, n_recorded, n_walkers, n_walkers_settling,
  delta_lnp, n_trimmed, status, message)`. `verdict` is `"settling"`,
  `"short_tail"`, `"split"`, `"clean"` or `"not_assessed"`; `cut_step` is the
  last recorded step (of `n_recorded`, counted before any trim) before the last
  walker to arrive first reached the main mode; `delta_lnp` how far below it,
  in ln p, those draws sat. See `trim_burnin`.
"""
struct PTemceeResult
    chains::MCMCChains.Chains
    log_evidence::Float64
    log_evidence_laplace::Float64
    log_evidence_bridge::Float64
    evidence::EvidenceReport
    acceptance_within::Vector{Float64}
    acceptance_de::Vector{Float64}
    acceptance_swap::Vector{Float64}
    betas::Vector{Float64}
    n_evals::Int
    ladder::LadderHistory
    stop::NamedTuple
    drift::Union{Nothing, Dict{String, Any}}
    n_burnin_used::Int
    n_trimmed::Int
    burnin_trim::NamedTuple
    stray_resets::Int
end

"""
    mode_laplace_evidence(target, chains; mode_frac=0.3, mixture=true) -> Float64

Laplace log-evidence anchored on the posterior MODE, computed from a PT run's own
cold chain — a fast estimator that is **immune to the phase-transition bias** that
makes tempered estimators (TI/SS/H+) fail on high-SNR / signal-locked posteriors
(it never tempers), and **robust to railed MAPs** (uses the sample covariance in
unconstrained space, not the Hessian, which goes singular at a rail).

`logZ ≈ logq(mode) + d/2·log2π + ½·logdet(Σ_local)`, all in the unconstrained
space: `logq` is the log posterior density THERE, the bounded one plus the
log-Jacobian of the map, the mode is the max-`logq` cold sample (NOT the mean —
a multimodal mean sits in a density valley), and `Σ_local` is the covariance of
the closest `mode_frac` of samples to the mode (excludes multimodal spread),
divided by the factor a Gaussian's covariance shrinks by when cut to that
inner fraction. Carries a non-Gaussian bias of ~O(100) in ln Z on pathological
posteriors — negligible for strong detections, cross-check nested for marginal
ones. Returns `NaN` if not computable (bounded target, or too few samples).

When bridge's Gaussian fit has distinct density maxima, only draws from the
dominant modal group enter the mode and local covariance calculation. Gaussian
mean shift groups soft EM components reaching the same strict maximum, so a
multi-Gaussian approximation to one skewed mode keeps all draws. This keeps a
small, high-density alias from anchoring the cross-check. With one mode, the
original calculation is unchanged. `mixture=false` skips component selection.
The density keeps its global normalization: this remains the local mode's
evidence, without rescaling by the component fraction.

The chain's `:lp` is read as the log posterior in the bounded space (pt_emcee,
pt, pt_whitening) or in the unconstrained one (pt_hmc, NUTS), whichever it
matches at a few draws against a full evaluation (`_laplace_logq`); without
`:lp`, or matching neither, the density is evaluated at every draw. Both
corrections were missing: pt_emcee's `:lp`, read as `logq`, lacked the
log-Jacobian, and the cut-down covariance was used as it came. On an RV +
Hipparcos-IAD companion that put pt_emcee's value about Δln Z = 1.1 above bridge
and pt_hmc's 2.6 to 3.1 below.
"""
function mode_laplace_evidence(target::NereusTarget, chains::MCMCChains.Chains;
                               mode_frac::Real = 0.3, mixture::Bool = true)
    try
        target.transform === nothing && return NaN
        nms = target.params.layout.unfrozen_names
        d = length(nms)
        d >= 1 || return NaN
        # Read the backing array directly, including non-Float64 chains: the
        # general _draws_view fallback would copy those parameter columns.
        data = chains.value.data
        cnames = names(chains)
        idx = indexin(Symbol.(nms), cnames)
        any(isnothing, idx) && return NaN
        cols = [vec(view(data, :, j::Int, :)) for j in idx]
        N = length(cols[1])
        N >= 2d + 2 || return NaN
        jlp = findfirst(==(:lp), cnames)
        lp = jlp === nothing ? nothing : vec(view(data, :, jlp, :))
        if mixture
            D = _BridgeDraws(chains, nms, target.transform;
                             cinc = cyclic_inclination_indices(target.params),
                             sc = spin_canon(target.params))
            mix = _bridge_mixture(D, _bridge_moments(D))
            if mix !== nothing
                selected = _bridge_dominant_draws(mix)
                if selected !== nothing
                    cols = [view(col, selected) for col in cols]
                    lp = lp === nothing ? nothing : view(lp, selected)
                end
            end
        end
        return _mode_laplace_streaming(target, cols, lp, mode_frac)
    catch
        return NaN
    end
end

@inline _laplace_lp(::Nothing, i) = NaN
@inline _laplace_lp(lp, i) = Float64(lp[i])

# Exactly the former column preparation, with reusable bounded/unconstrained
# buffers. The direct inclination loop avoids even a selectdim wrapper.
function _laplace_draw!(xi, yi, cols, i, pt, cinc, sc)
    @inbounds for j in eachindex(xi)
        xi[j] = cols[j][i]
    end
    @inbounds for j in cinc
        xi[j] = fold_inclination(xi[j])
    end
    spin_canon!(xi, sc)
    transform_forward!(yi, xi, pt)
    return yi
end

# Welford's symmetric rank-one update. Only the upper triangle is accumulated;
# (n-1)/n * δδ' is the same update as δ(y - new_mean)', without asymmetry.
function _laplace_cov_update!(mu, M2, delta, y, n)
    @inbounds for j in eachindex(mu)
        delta[j] = y[j] - mu[j]
        mu[j] += delta[j] / n
    end
    w = (n - 1) / n
    @inbounds for j in eachindex(mu), k in 1:j
        M2[k, j] += w * delta[k] * delta[j]
    end
    return nothing
end

# Unbiased sample covariance, with the same diagonal regularisation as before.
function _laplace_cov_finish!(M2, n)
    @inbounds for j in axes(M2, 2), k in 1:j
        v = M2[k, j] / (n - 1)
        M2[k, j] = M2[j, k] = v
    end
    @inbounds for j in axes(M2, 1)
        M2[j, j] += 1e-8
    end
    return M2
end

# Function barrier keeps the concrete column-view and optional lp types in the
# hot loops. Apart from md (and quantile's copy), storage is O(d²).
function _mode_laplace_streaming(target, cols, lp, mode_frac)
    pt = target.transform
    d, N = length(cols), length(cols[1])
    cinc = cyclic_inclination_indices(target.params)
    sc = spin_canon(target.params)
    xi, yi = zeros(d), zeros(d)
    md = Vector{Float64}(undef, N)
    filter_lp = lp !== nothing && any(isfinite, lp)

    # Preflight: count the old `good` draws before choosing the eight probes.
    # Reuse the eventual distance buffer as validity flags, with no N-bit mask.
    Nk = 0
    @inbounds for i in 1:N
        _laplace_draw!(xi, yi, cols, i, pt, cinc, sc)
        good = all(isfinite, yi) && (!filter_lp || isfinite(_laplace_lp(lp, i)))
        md[i] = good ? 0.0 : NaN
        Nk += good
    end
    Nk >= 2d + 2 || return NaN
    k = unique(round.(Int, range(1, Nk; length = min(Nk, 8))))
    Yk, lpk = Matrix{Float64}(undef, d, length(k)), zeros(length(k))
    rank, probe = 0, 1
    @inbounds for i in 1:N
        isnan(md[i]) && continue
        rank += 1
        rank == k[probe] || continue
        _laplace_draw!(xi, yi, cols, i, pt, cinc, sc)
        Yk[:, probe] = yi
        lpk[probe] = _laplace_lp(lp, i)
        probe += 1
        probe > length(k) && break
    end
    ev = _BridgeEvaluator(target)
    convention = _laplace_lp_convention(ev, Yk, lpk)

    # Pass 1: global covariance and the first argmax of logq (including argmax's
    # ordering of NaNs), without retaining any transformed draws or densities.
    mu, delta, mode = zeros(d), zeros(d), zeros(d)
    Σ = zeros(d, d)
    n, mode_logq, finite_q = 0, -Inf, false
    @inbounds for i in 1:N
        isnan(md[i]) && continue
        _laplace_draw!(xi, yi, cols, i, pt, cinc, sc)
        q = _laplace_logq_draw(ev, yi, _laplace_lp(lp, i), convention, xi)
        n += 1
        _laplace_cov_update!(mu, Σ, delta, yi, n)
        if n == 1 || isless(mode_logq, q)
            mode_logq = q
            copyto!(mode, yi)
        end
        finite_q |= isfinite(q)
    end
    convention === :evaluate && !finite_q && return NaN
    _laplace_cov_finish!(Σ, Nk)
    Lc = cholesky(Symmetric(Σ)).L

    # Pass 2: compact the flags into distances. Writes are always at or behind
    # the read position, so unvisited flags remain intact.
    n = 0
    @inbounds for i in 1:N
        isnan(md[i]) && continue
        _laplace_draw!(xi, yi, cols, i, pt, cinc, sc)
        for j in 1:d
            delta[j] = yi[j] - mode[j]
        end
        ldiv!(Lc, delta)
        n += 1
        md[n] = norm(delta)
    end
    resize!(md, Nk)
    cutoff = quantile(md, mode_frac)
    nsel = count(v -> v < cutoff, md)
    # The draws within a Mahalanobis radius √q of a Gaussian's centre have
    # covariance c·Σ, c = F_{d+2}(q) / F_d(q) (F_k the χ²_k CDF): for d = 7
    # and the inner 30%, c = 0.46 and ½·logdet is short by 2.7 in ln Z. Undo it.
    local_ = nsel >= 2d + 2
    Sc = Σ
    shrink = 0.0
    if local_
        # Pass 3: recompute the same good predicate, then use distances in
        # their original order (quantile is deliberately non-mutating).
        Sc = zeros(d, d)
        fill!(mu, 0.0)
        rank, n = 0, 0
        @inbounds for i in 1:N
            _laplace_draw!(xi, yi, cols, i, pt, cinc, sc)
            all(isfinite, yi) || continue
            filter_lp && !isfinite(_laplace_lp(lp, i)) && continue
            rank += 1
            md[rank] < cutoff || continue
            n += 1
            _laplace_cov_update!(mu, Sc, delta, yi, n)
        end
        _laplace_cov_finish!(Sc, nsel)
        f = nsel / Nk
        c = cdf(Chisq(d + 2), quantile(Chisq(d), f)) / f
        shrink = d * log(c)
    end
    lz = mode_logq + 0.5 * d * log(2π) + 0.5 * (logdet(Symmetric(Sc)) - shrink)
    nf = n_folds(sc, cinc)
    return nf == 0 ? lz : lz + nf * log(2.0)
end

# The log posterior density in the unconstrained space at each column of `Y`
# (folded draws mapped forward), from the chain's `:lp` when it is one of the
# two conventions Nereus chains carry: the bounded log posterior (pt_emcee, pt,
# pt_whitening), to which the map's log-Jacobian is added, or the unconstrained
# one (pt_hmc, NUTS), taken as it is. Which one is checked at a few draws
# against a full evaluation; with neither (or no `:lp`) every draw is
# evaluated. `nothing` if that leaves no finite value.
function _laplace_logq(target::NereusTarget, Y::AbstractMatrix, lp::AbstractVector)
    N = size(Y, 2)
    ev = _BridgeEvaluator(target)
    k = unique(round.(Int, range(1, N; length = min(N, 8))))
    convention = _laplace_lp_convention(ev, view(Y, :, k), view(lp, k))
    xi = zeros(size(Y, 1))
    q = [_laplace_logq_draw(ev, view(Y, :, i), lp[i], convention, xi) for i in 1:N]
    return convention !== :evaluate || any(isfinite, q) ? q : nothing
end

# Y/lp here contain only the convention probes, already chosen from good draws.
function _laplace_lp_convention(ev, Y, lp)
    lj = [Float64(transform_logabsdetjac_inv(view(Y, :, i), ev.target.transform))
          for i in axes(Y, 2)]
    fk = [_bridge_logdensity!(ev, view(Y, :, i)) for i in axes(Y, 2)]
    tol(v) = 1e-6 + 1e-10 * abs(v)
    if all(isfinite, lp) && all(isfinite, fk)
        all(abs(lp[i] + lj[i] - fk[i]) <= tol(fk[i]) for i in eachindex(lp)) && return :bounded
        all(abs(lp[i] - fk[i]) <= tol(fk[i]) for i in eachindex(lp)) && return :unconstrained
    end
    return :evaluate
end

@inline function _laplace_logq_draw(ev, y, lp, convention, xi)
    if convention === :bounded
        return Float64(lp) + Float64(transform_logabsdetjac_inv(y, ev.target.transform))
    elseif convention === :unconstrained
        return Float64(lp)
    end
    return _bridge_logdensity!(ev, y, xi)
end

# ------------------------------------------------------------------
# Periodic convergence diagnostic on the β=1 ensemble (walkers = chains).
# Returns, over the `science_cols` columns of the flat `samples` buffer, the
# per-parameter split R-hat, bulk ESS and tail ESS (NaN where undefined) and
# their summaries: mean/max R-hat, mean bulk ESS and min tail ESS over the
# finite values, with the position in `science_cols` of the worst R-hat and of
# the worst tail ESS (0 when none is finite). `nothing` when there are too few
# post-burnin steps. Steps are thinned to ≤ `cap` for the live readout only.
# This science-only diagnostic is NOT the convergence_stop verdict; that uses
# `_stop_fit_convergence` on every fit-health reporting parameter and draw.
# `canon` (an `AngleCanon`, src/circular.jl) reads every angle in its reported
# representative: cyclic inclinations folded to [0, π] (a walker that passed
# through π sits in the mirror representative, the same inclination), the
# stellar spin flipped by the layout's axis, and each full-circle angle
# relabelled into the window with its seam in the emptiest arc -- walkers one
# representative apart must not count as separate modes. `fold` alone folds
# those columns and nothing else.
# ------------------------------------------------------------------
function _pt_convergence(samples::AbstractMatrix, keep_idx::Int,
                          n_walkers::Int, science_cols::Vector{Int};
                          cap::Int = 2000, fold::AbstractVector{Int} = Int[],
                          canon::Union{Nothing, AngleCanon} = nothing)
    ac = canon === nothing ? AngleCanon(collect(Int, fold), nothing, Float64[], Int[]) : canon
    (n_walkers < 2 || keep_idx < 4 * n_walkers) && return nothing
    keep_idx % n_walkers == 0 || return nothing
    n_step = keep_idx ÷ n_walkers
    n_step < 4 && return nothing
    ns = length(science_cols)
    ns == 0 && return nothing
    stride = max(1, n_step ÷ cap)
    kept = 1:stride:n_step
    nk = length(kept)
    cube = Array{Float64,3}(undef, nk, ns, n_walkers)
    @inbounds for w in 1:n_walkers
        for (si, s) in enumerate(kept)
            base = (s - 1) * n_walkers + w
            flip = canon_row_flips(ac, samples, base)
            for (ci, c) in enumerate(science_cols)
                cube[si, ci, w] = canon_value(ac, samples, base, c, flip)
            end
        end
    end
    for (ci, c) in enumerate(science_cols)
        c in ac.circ && unwrap_circular!(view(cube, :, ci, :))
    end
    return _pt_cube_diag(cube)
end

# The diagnostics of a (step, parameter, walker) cube; see `_pt_convergence`.
function _pt_cube_diag(cube::Array{Float64,3})
    local rh, bess, tess
    try
        ch = MCMCChains.Chains(cube)
        er = _diag_by_param(MCMCChains.ess_rhat, ch)
        rh = er[:, :rhat]; bess = er[:, :ess]
        tess = try _diag_by_param(MCMCChains.ess, ch; kind = :tail)[:, :ess] catch; bess end
    catch
        return nothing
    end
    # MCMCChains returns a SCALAR (not a 1-element vector) when there is exactly
    # one science column — which happens whenever most parameters are held at
    # FixedPrior (e.g. an RM-only fit). Normalise to a vector before filtering.
    _asvec(x) = Float64[isfinite(v) ? v : NaN for v in (x isa AbstractArray ? vec(x) : [x])]
    rh, bess, tess = _asvec(rh), _asvec(bess), _asvec(tess)
    # Worst = max R-hat / min tail ESS over the finite values; NaN never wins.
    i_r = 0; i_t = 0
    for i in eachindex(rh)
        isfinite(rh[i]) && (i_r == 0 || rh[i] > rh[i_r]) && (i_r = i)
        isfinite(tess[i]) && (i_t == 0 || tess[i] < tess[i_t]) && (i_t = i)
    end
    i_r == 0 && return nothing
    bf = filter(isfinite, bess)
    return (; rhat = rh, bulk_ess = bess, tail_ess = tess,
              mean_rhat = mean(filter(isfinite, rh)), max_rhat = rh[i_r], worst_rhat = i_r,
              mean_bulk = isempty(bf) ? 0.0 : mean(bf),
              min_tail = i_t == 0 ? 0.0 : tess[i_t], worst_tail = i_t)
end

# The same over the burn-in window (see sample_pt_emcee), a ring of
# (row, parameter, walker) with `count` rows filled and, once it is full, the
# oldest at `next`; in time order, as split R-hat compares the two halves.
function _pt_ring_diag(ring::Array{Float64,3}, next::Int, count::Int,
                       circ_pos::Vector{Int} = Int[])
    count < 4 && return nothing
    n = size(ring, 1)
    order = count < n ? (1:count) : vcat(next:n, 1:(next - 1))
    cube = ring[order, :, :]
    # full-circle angles unwrapped, as for the kept draws (`_pt_convergence`)
    for ci in circ_pos
        unwrap_circular!(view(cube, :, ci, :))
    end
    return _pt_cube_diag(cube)
end

# The readout of a diagnostic: "mean/worst(name)" for R-hat and
# "mean bulk/worst tail(name)" for ESS, e.g. 1.004/1.031(K_k2) and 8100/950(P_k1).
function _pt_diag_strings(diag, names::AbstractVector{<:AbstractString})
    rn = diag.worst_rhat > 0 ? "(" * names[diag.worst_rhat] * ")" : ""
    tn = diag.worst_tail > 0 ? "(" * names[diag.worst_tail] * ")" : ""
    return (@sprintf("%.3f/%.3f%s", diag.mean_rhat, diag.max_rhat, rn),
            string(round(Int, diag.mean_bulk), "/", round(Int, diag.min_tail), tn))
end

# The ladder's swap acceptance so far: per adjacent pair, mean and min over the
# pairs, and the colder rung of the worst pair (0 with one rung, which has no
# swaps).
function _pt_swap_summary(accept_swap::Vector{Float64}, propose_swap::Vector{Int})
    rates = accept_swap ./ max.(propose_swap, 1)
    isempty(rates) && return (; rates, mean = NaN, min = NaN, worst = 0)
    k = argmin(rates)
    return (; rates, mean = mean(rates), min = rates[k], worst = k)
end

# Median and max over the walkers of the cold (β = 1) log-posterior, on the
# scale the draws are recorded on (the :lp column).
function _pt_cold_lp(state::Array{Float64,3}, logπ_arr::Matrix{Float64},
                     logL_arr::Matrix{Float64},
                     flat_shift::Vector{Union{Nothing,Float64}})
    n_w = size(state, 2)
    lp = Vector{Float64}(undef, n_w)
    @inbounds for w in 1:n_w
        log_jac = 0.0
        for d in eachindex(flat_shift)
            flat_shift[d] === nothing || (log_jac += state[1, w, d])
        end
        lp[w] = logπ_arr[1, w] - log_jac + logL_arr[1, w]
    end
    return (median(lp), maximum(lp))
end

# Compact readouts for the progress line.
_pt_lp_str(x::Real) = !isfinite(x) ? string(x) :
                      abs(x) >= 1e4 ? @sprintf("%.0f", x) : @sprintf("%.1f", x)
_pt_count_str(n::Integer) = n < 10_000 ? string(n) :
                            n < 10^6 ? @sprintf("%.1fk", n / 1e3) :
                            n < 10^9 ? @sprintf("%.1fM", n / 1e6) : @sprintf("%.2fG", n / 1e9)
_pt_swap_str(s) = s.worst == 0 ? "—" :
                  @sprintf("%.3f/%.3f(%d-%d)", s.mean, s.min, s.worst, s.worst + 1)

# ------------------------------------------------------------------
# The progress log (`progress_log` in sample_pt_emcee): one JSON object per
# line, per diagnostic check and one at the end, so a long run leaves a
# history that can be read back while it runs. Each line goes out as one
# append of the whole line, so a reader polling the file never sees half of
# one. Logging must never cost the run: any failure warns once and the run
# carries on.
# ------------------------------------------------------------------
function _pt_log_warn(path::String, err, warned::Base.RefValue{Bool})
    warned[] || @warn "sample_pt_emcee: cannot write the progress log; the run " *
                      "continues without it" path exception = err
    warned[] = true
    return nothing
end

# A fresh run starts the file over. A resumed one keeps the lines up to the
# step it resumes from, dropping any that a killed run wrote after its last
# checkpoint (and a torn last line), so the steps in the file only increase.
function _pt_log_start!(path::String, resume::Bool, step0::Int,
                        warned::Base.RefValue{Bool})
    try
        mkpath(dirname(abspath(path)))
        tmp = path * ".tmp"
        open(tmp, "w") do io
            if resume && isfile(path)
                for ln in eachline(path)
                    rec = try JSON3.read(ln) catch; nothing end
                    rec isa JSON3.Object && get(rec, :step, typemax(Int)) <= step0 &&
                        println(io, ln)
                end
            end
        end
        mv(tmp, path; force = true)
    catch err
        _pt_log_warn(path, err, warned)
    end
    return nothing
end

# The [first, last] step the burn-in window covers at `step`.
function _pt_burn_window(step::Int, stride::Int, count::Int)
    count == 0 && return nothing
    hi = (step ÷ stride) * stride
    return [hi - (count - 1) * stride, hi]
end

# Builds the line from `kw` (see `_pt_progress_record`) inside the guard too.
function _pt_log_line(path::String, warned::Base.RefValue{Bool}; kw...)
    try
        line = JSON3.write(_pt_progress_record(; kw...)) * "\n"
        open(io -> write(io, line), path, "a")
    catch err
        _pt_log_warn(path, err, warned)
    end
    return nothing
end

# One line of the log. `diag` is a `_pt_cube_diag` result or `nothing`, and
# `window` the [first, last] step it covers: the burn-in window during burn-in,
# every kept draw after it. Non-finite numbers are written as null.
function _pt_progress_record(; step::Int, n_steps::Int, n_burnin::Int, final::Bool,
                             elapsed::Float64, rate::Float64, n_evals::Int,
                             accept_within, propose_within, swap_counts,
                             lp::NTuple{2,Float64}, diag, window,
                             names::AbstractVector{<:AbstractString}, stray_resets::Int = 0)
    r(x, d) = isfinite(x) ? round(x; digits = d) : nothing
    per(f, d) = diag === nothing ? nothing :
        NamedTuple{Tuple(Symbol.(names))}(Tuple(r(x, d) for x in getfield(diag, f)))
    sumd(f, d) = diag === nothing ? nothing : r(getfield(diag, f), d)
    worst(f) = diag === nothing || getfield(diag, f) == 0 ? nothing :
               names[getfield(diag, f)]
    sw = _pt_swap_summary(swap_counts...)
    n_prop = sum(propose_within)
    return (; time = Dates.format(Dates.now(Dates.UTC), "yyyy-mm-ddTHH:MM:SS") * "Z",
              step, n_steps, n_burnin, phase = step <= n_burnin ? "burn" : "sample",
              final, elapsed_s = r(elapsed, 1),
              eta_s = final ? 0.0 : rate > 0 ? r((n_steps - step) / rate, 1) : nothing,
              steps_per_s = r(rate, 4), n_evals, stray_resets,
              acc = n_prop > 0 ? r(sum(accept_within) / n_prop, 4) : nothing,
              beta1_acc = r(accept_within[1] / max(propose_within[1], 1), 4),
              swap_acc = [r(x, 4) for x in sw.rates],
              swap_mean = r(sw.mean, 4), swap_min = r(sw.min, 4),
              swap_worst_pair = sw.worst == 0 ? nothing : [sw.worst, sw.worst + 1],
              lp_median = r(lp[1], 3), lp_max = r(lp[2], 3),
              diag_window = window,
              rhat_mean = sumd(:mean_rhat, 5), rhat_max = sumd(:max_rhat, 5),
              rhat_worst = worst(:worst_rhat),
              bulk_ess_mean = sumd(:mean_bulk, 1), tail_ess_min = sumd(:min_tail, 1),
              tail_ess_worst = worst(:worst_tail),
              rhat = per(:rhat, 5), bulk_ess = per(:bulk_ess, 1),
              tail_ess = per(:tail_ess, 1))
end

# ------------------------------------------------------------------
# Circular re-cut of a tempered ensemble (see src/circular.jl).
#
# Walkers live in bounded space, so a full-circle angle's prior window acts as
# a wall: a posterior centred on 0 ≡ 2π burns in as two lobes at opposite ends
# of the window, the stretch move between them proposes through the empty
# interior and is rejected, and no rung can help -- the seam is the same wall
# at every β. The window is only a chart, so move it: `recut_circular_param!`
# picks the seam from the COLD walkers and moves the layout + packed priors +
# `transforms`, then every walker at every rung is relabelled into the new
# window. Serial, between steps, no randomness.
#
# The cached logπ / logL stay valid: the prior is still uniform over one
# period (same density; only rounding in hi - lo) and the likelihood is
# periodic in these angles (`is_circular` excludes Mo when TTVs are modelled),
# so each walker's physical state and log-density are unchanged, up to
# rounding in sin/cos of the shifted representative.
#
# Returns the unfrozen positions whose window moved, so a caller holding more
# copies of the positions (pt_whitening's ring buffer) can relabel those too.
# Records each new window in `moved` (name => (lo, hi)) for the run's report.
# ------------------------------------------------------------------
function _pt_ensemble_recut!(state::Array{Float64,3}, params::Params,
                             circ::Vector{Int}, transforms,
                             moved::Dict{String,NTuple{2,Float64}})
    n_t, n_w = size(state, 1), size(state, 2)
    dims = Int[]
    for d in circ
        win = recut_circular_param!(params, d, view(state, 1, :, d);
                                    transforms = transforms)
        win === nothing && continue
        lo, hi = win
        @inbounds for w in 1:n_w, t in 1:n_t
            state[t, w, d] = circular_relabel(state[t, w, d], lo, hi)
        end
        moved[params.layout.unfrozen_names[d]] = (Float64(lo), Float64(hi))
        push!(dims, d)
    end
    return dims
end

# When to re-cut: halfway through burn-in, with every pruning pass (every 50
# steps through 3/4 of it) and at its end. The seam has to follow the mass,
# and the mass still jumps after the halfway cut: a mode found late (pruning
# moves a rung onto it, swaps carry it down) lands wherever the old seam
# happens to be. Gaia-4 b (seed 6 of 21) reached its cold rung at step 910 of
# 1500 from the far side of the seam, Mo rising through 6.1 towards 0.6 + 2π:
# the rung piled up against the wall at 2π (median 6.27, max 6.2830) for 550
# steps, and only the end-of-burn-in cut released it, so it relaxed into the
# recorded chain (R-hat 1.09, log Z 526.9 against 537.6). On this schedule the
# seam moves within 50 steps of such a pile-up, and the last cut that answers
# a jump comes n_burnin/4 before the recording starts: the same time the
# walkers moved by the last prune get to settle. A cut costs no evaluation
# and keeps the seam unless it sits in a dense arc, so it is a no-op for an
# ensemble already clear of it.
_pt_recut_due(step::Integer, n_burnin::Integer) =
    step == n_burnin ÷ 2 || step == n_burnin ||
    (step % 50 == 0 && step <= (3 * n_burnin) ÷ 4)

# ------------------------------------------------------------------
# Stranded walkers (burn-in only).
#
# A stretch move proposes along the line through two walkers and never less
# than halfway from the partner: y = x_p + z(x_w - x_p), z in [1/a, a]. A walker
# on the no-signal plateau cannot land in a narrow mode by moving, and a walker
# in the mode cannot copy itself over. Swaps only permute states between rungs.
# So a rung holds as many in-mode states as the ladder has happened to find,
# and pads the rest of its slots with plateau states that stay there.
# Measured on an easy single-planet RV target (P = 12.3 d, K = 12 m/s, 60 RVs,
# LogUniform(0.1, 3000) period prior, default 2000/1000 steps): the cold rung
# filled at ~5 walkers per 100 steps, 30-50% of the recorded draws sat on the
# plateau Δln p = 70 down, and R-hat was 1.4-2.3.
#
# So during burn-in, move walkers that cannot matter onto walkers that do, as
# Hou et al. 2012 (ApJ 745, 198) do by clustering walkers on likelihood. What
# makes it safe to do by default is a mass bound. Per rung, A = the walkers
# within a Gaussian-tail allowance of the best tempered density, and
#     Z_A        ≈  best density · √det(2π Σ_A)             (Laplace over A)
#     Z_{L^β<c}  =  ∫_{L^β<c} π L^β  ≤  c · ∫ π  =  c       (π is normalised)
# so with log c = log Z_A - `tau`, the whole region of parameter space where
# the tempered likelihood is below c weighs under e^-tau of A, however large
# it is. Every walker in it is moved onto a random member of A. A plateau that
# COULD carry mass -- a weak signal, where K ≈ 0 over the whole prior really
# is most of the posterior -- has a likelihood within the Occam factor of the
# peak, above c, and is left alone. So are the tails of the mode itself.
# `state` is on the flat scale (see sample_pt_emcee), so Laplace is too: on
# raw P a log-uniform prior's tail alone would inflate Σ_A by ~8 in ln Z. A
# full-circle angle enters Σ_A as its offset from the best walker on the
# circle: a mode across the seam would otherwise span the whole window and
# overstate Z_A.
#
# Σ_A needs d + 2 walkers in A. The mode a rung has just found has one to
# three: Gaia-4 b, joint RVs + DR4 (d = 14, 24 rungs), kept 97 of its 100 cold
# walkers in a local mode Δln p ~ 200 below the 1-3 that had found the real one
# at every prune of burn-in, moved none of them, and recorded 46% of its draws
# 60+ in ln p below the mode (R-hat 1.59). With too few walkers in A, or a
# singular Σ_A (copies left by an earlier prune), the volume comes from the
# density itself instead: the drop of ℓ along each axis about the best walker
# gives a width σ_j no larger than the conditional one, 1/√H_jj (see
# `_pt_axis_widths`). By Hadamard's inequality det H ≤ ∏ H_jj, so
# ∏ √(2π) σ_j is at most the Gaussian volume √det(2πΣ); and away from the mode
# the dropped gradient term exp(½ gᵀH⁻¹g) is ≥ 1. The estimate can only
# understate Z_A, which only lowers the cut: the guarantee above holds as it
# is.
#
# The best walker is measured at the top of its mode, not where it landed. A
# walker that has just found a mode sits on its flank, where the estimate is
# weakest twice over: its density is below the peak, and the drops along each
# axis are steep with the gradient, so the widths come out small. Gaia-4 b's
# lone cold walkers sat Δln p = 235-280 below the peak with Σ log σ_j ≈ -57 (-30
# at the top), and the cut stayed below a plateau the mode outweighs by
# e^200+: seeds 14 and 16 (of 21) recorded it, R-hat 1.65 and 2.10, log Z 198
# and 191 against 537.6. So the best walker first climbs (`_pt_climb`) and the
# widths are measured where it stops. Any point of the mode gives an
# understatement of Z_A by the argument above, so the guarantee is unchanged;
# the cut only lands where the mode actually is.
#
# That path waits for the rung to stop climbing. Early in burn-in the walkers
# are still rising from the prior and the best of them is no mode, only the
# fastest climber. Without a check, HD 114762 with an IAD jitter moved 97 of
# its 100 cold walkers (791 across the ladder) at step 200 of 4000 onto a
# leader at log p = -2709, and Gaia-4 b 39 at step 50. So it runs only once the
# rung's median log-likelihood, tempered at the current β, rose by less than
# d/2 (the depth of its typical set) since the previous prune: Gaia-4 b's
# stranded group moved by -1.5 to +1.9 in ln p per 50 steps, a climbing rung by
# ~50-100.
#
# Bounding the region by one of its walkers instead (sup over the group) does
# not work: the group below any density cut always holds some tail walker of
# the mode, Δln p = 20 down, and the bound never clears the plateau of 70 in ln p.
#
# The cut says where a walker is, not that it is stranded there. A rung can
# sit below it whole and still not be stuck, and the median's rise does not
# show it. A transit-only fit (450 points, e free, stellar density fixed, step
# 100 of 2000): the β = 0.54 rung spread over 90 in ln p with its median up 1.2
# in ln p in 50 steps, its best walker's climb gained 466 in ln p and stopped on the
# photo-eccentric ridge at e = 0.59, and all 100 walkers of the rung were
# drawn about that one point with its conditional widths, 1/100 to 1/5000 of
# the rung's spread. Two hotter rungs did the same over the next 100 steps.
# Swaps carried them down: by step 150, 98 of the 100 cold walkers sat at
# e > 0.5, and at step 1500 still 11; the recorded share of e > 0.5 came out
# anywhere from 2 to 16 % with the seed, against 7-9 % from nested sampling.
# Meanwhile the cold rung had been climbing 300-650 in ln p per 50 steps on its
# own. So a walker is moved only if it is stranded at two passes running: it
# sat outside its rung's allowance (more than `allow` below the best walker)
# at the previous pass and does now. One below the cut stays if it climbs fast
# enough to clear it by the next pass, its tempered log L risen again by as
# much as since the last: it gets there by itself. One climbing slower may
# never. Sparing every walker that rose more than d/2 between passes left
# ensemble walkers of an RV + IAD fit (i = 89.5°) Δln p = 33,000-40,000 down,
# rising 7-260 in ln p a pass, through the whole burn-in; one stayed, at e = 0.79,
# for the whole run and broke its bridge. The best walker and every walker
# within its allowance never move: they are in the mode the cut is measured
# from, however far down its flank.
#
# And they are moved onto survivors, never onto one point, and never more of
# them than survive. Each is drawn about a survivor picked at random -- a
# walker in the upper half of A, or the top the best walker climbed to -- with
# the mode's conditional widths (the axis widths at the top, or 1/√(Σ_A⁻¹)_jj),
# redrawn until it lands above the cut, and evaluated: copies would keep the
# rung in the affine hull of the survivors, which no stretch move leaves. A
# pass moves at most as many walkers as A holds (one more for the top), the
# lowest first, so the mode's population at most doubles per pass, the moved
# walkers never outnumber those they were drawn about, and no pass moves more
# than half a rung. 97 stranded walkers, as Gaia-4 b's, leave in seven passes
# after the one that first sees them: 400 of the 1500 steps the pruning runs
# for at the default burn-in.
#
# A separate mode the cut keeps. The bound gives a walker's likelihood the
# whole prior to fill, so a narrow local mode within tau plus A's Occam factor
# of the peak passes it however little it weighs. An eccentric RV planet
# (e = 0.3, 60 RVs) has a circular-orbit mode, e ≈ 0.005 and jitter 5.5
# against 3 m/s, about Δln p = 30 down: its walkers sat Δln p = 2-7 above a cut 23.5
# below the best (A's Occam factor 13.6 of it), and 1-4 of 32 ensemble walkers
# stayed there for the whole run at 8 of 10 seeds (stretch) and 4 of 10 (with
# the DE move). So, once per rung per pass, one of the walkers the cut keeps
# (stranded at two passes, picked at random) is followed to the top of its own
# mode, whose mass is measured there (`_pt_mode_mass`); if that is under
# e^-tau of A, it is moved, and the walkers of that set which sat inside the
# mode at this pass and the last with it. (The walker followed is in the mode
# by its own climb: on the same planet, charted through the logit after a
# re-cut, one sat Δln p = 5 below its mode's top yet outside the quadratic shape
# measured there, the mode curving along ω + M₀ as e → 0.) The mode's mass is
# a Laplace estimate, not a bound, and is taken large: each axis at its full
# width against a support edge, and the volume measured from the density along
# each principal axis, so a ridge or a flat direction counts at its real extent
# (up to the support). A mode the other walkers leave between passes -- a
# ridge they travel along, a plateau the ensemble crosses -- is not one they
# stayed inside, and keeps them.
#
# The walker followed can also climb into A's own mode: it sits on that mode's
# flank, outside the mode as measured at its top and outside A's allowance,
# where a walker of that mode is a one-in-a-million event. On the same RV
# planet one walker sat there, Δln p = 33-38 below the best walker and 2-6 above
# the cut, through the burn-in and the whole recorded run at one seed in ten:
# its climb reached A's top at every pass, but the ensemble's moves, all drawn
# from the other 31 walkers, never took it there. That walker moves too,
# unless it is climbing fast enough to reach the allowance by the next pass.
#
# Burn-in only, so every recorded step is ordinary MCMC. Returns the number of
# walkers moved at each rung. Serial, draws from `rng`. `evalf(y)` returns
# (log π, log L) on the flat scale, as `logπ_arr`/`logL_arr` hold them; without
# it a rung with too few walkers in A is left alone, no walker is followed to
# its own mode, and the walkers moved are copies of survivors. `circ` lists the
# full-circle angles. `memory` (`PruneMemory`) is the record of the previous
# pass, updated in place; without one, or on its first pass, nothing moves.
# `held` lists coordinates every walker shares while `burnin_hold` holds them
# (src/samplers/burnin_hold.jl): they carry no volume, so the bound runs over
# the other d - h, the climb leaves them where they are, and a walker drawn
# about a survivor keeps the held value. The bound is then on the posterior
# given the held values, whose prior mass is 1 over the other coordinates, so
# the held coordinates' own log prior density on this scale (`held_logπ`, the
# same in every walker's log π) comes out of the best walker's density: left
# in, a held value where its prior is dense would raise the cut by as much.
# `rungs` lists the rungs the pass works on (all of them by default); the
# record is still taken at every rung, so `rungs = 1:0` only records. The
# extended burn-in (`extend_burnin`, src/samplers/burnin_extend.jl) runs the
# pass at the β = 1 rung alone, on copies, to test whether that rung is split.
# ------------------------------------------------------------------
"""
    PruneMemory(n_temps, n_walkers, n_dim)

The stranded-walker pruning's record of its previous pass: each rung's median
log L, and each walker slot's log L, position, model (trans-dim) and whether it
sat outside its rung's allowance; and the transform's bounds the positions were
recorded under (`lo`, `hi`; the unconstrained ensemble's, see
`_prune_rechart!`). `seen` is false before the first pass and after anything
that moves every walker at once (the end of `burnin_hold`).
"""
mutable struct PruneMemory
    seen::Bool
    med::Vector{Float64}
    lL::Matrix{Float64}
    x::Array{Float64,3}
    out::Matrix{Bool}
    key::Matrix{UInt}
    lo::Vector{Float64}
    hi::Vector{Float64}
end
PruneMemory(n_t::Integer, n_w::Integer, nd::Integer) =
    PruneMemory(false, fill(NaN, n_t), fill(NaN, n_t, n_w), fill(NaN, n_t, n_w, nd),
                fill(false, n_t, n_w), zeros(UInt, n_t, n_w), fill(NaN, nd), fill(NaN, nd))

# Start the record over: the next pass only records.
_prune_forget!(m::PruneMemory) = (m.seen = false; fill!(m.med, NaN); m)

function _prune_record!(m::PruneMemory, state::Array{Float64,3}, lL::Matrix{Float64},
                        out::Matrix{Bool}; key = nothing)
    for t in axes(lL, 1)
        m.med[t] = _pt_finite_median(view(lL, t, :))
    end
    copyto!(m.lL, lL); copyto!(m.x, state); copyto!(m.out, out)
    key === nothing || copyto!(m.key, key)
    m.seen = true
    return m
end

# The record as a checkpoint holds it: plain arrays, not the struct, so a
# checkpoint does not depend on its layout.
_prune_saved(m::PruneMemory) = (seen = m.seen, med = m.med, lL = m.lL, x = m.x,
                                out = m.out, key = m.key, lo = m.lo, hi = m.hi)

# `src`'s record into `dst`, in place (an extended burn-in's check in
# `sample_ensemble` takes the pass it ran on a copy).
function _prune_copy!(dst::PruneMemory, src::PruneMemory)
    dst.seen = src.seen
    foreach(copyto!, (dst.med, dst.lL, dst.x, dst.out, dst.key, dst.lo, dst.hi),
            (src.med, src.lL, src.x, src.out, src.key, src.lo, src.hi))
    return dst
end

# From a checkpoint, in place. One written before the record existed has only
# the medians: the record starts over.
function _prune_restore!(m::PruneMemory, ck)
    if hasproperty(ck, :prune_mem)
        c = ck.prune_mem
        m.seen = c.seen
        foreach(copyto!, (m.med, m.lL, m.x, m.out, m.key, m.lo, m.hi),
                (c.med, c.lL, c.x, c.out, c.key, c.lo, c.hi))
    else
        _prune_forget!(m)
    end
    return m
end

# How far below a rung's best walker a walker may sit and still count as in
# its mode, over `d` coordinates: the 1 - 1e-6 quantile of the drop of a
# d-dimensional Gaussian's log density from its peak.
_prune_allow(d::Integer) = quantile(Chisq(d), 1 - 1e-6) / 2

# Rung `t`'s tempered densities at β into `ℓ`, -Inf where not finite.
function _pt_tempered!(ℓ::Vector{Float64}, logπ_arr::Matrix{Float64},
                       logL_arr::Matrix{Float64}, t::Int, β::Float64)
    @inbounds for w in eachindex(ℓ)
        v = logπ_arr[t, w] + β * logL_arr[t, w]
        ℓ[w] = isfinite(v) ? v : -Inf
    end
    return ℓ
end

# Serial burn-in reset, using the sampler's master RNG. Positions and widths
# are frozen for each pass so newly seeded walkers never become donors.
_pt_stray_due(step, n_burnin, every) =
    step > 0 && step <= (4 * n_burnin) ÷ 5 && step % every == 0

function _pt_reset_strays!(state, logπ_arr, logL_arr, βs, rng;
                           dlnp, evalf, flat_shift, held = Int[])
    nt, nw, nd = size(state)
    moved, failed = 0, 0
    scores = zeros(nw)
    y = zeros(nd)
    for t in 1:nt
        for w in 1:nw
            jac = sum((state[t, w, j] for j in 1:nd
                       if flat_shift[j] !== nothing); init = 0.0)
            # At beta=0 the likelihood drops out, including non-finite caches.
            v = logπ_arr[t, w] - jac + (βs[t] == 0 ? 0.0 : βs[t] * logL_arr[t, w])
            scores[w] = isfinite(v) ? v : -Inf
        end
        best = maximum(scores)
        isfinite(best) || continue
        good = findall(>=(best - dlnp), scores)
        bad = findall(<(best - dlnp), scores)
        isempty(bad) && continue
        donors = copy(state[t, good, :])
        widths = [max(0.1 * std(view(donors, :, j); corrected = false), 1e-12)
                  for j in 1:nd]
        for w in bad
            accepted = false
            for attempt in 1:200
                donor = rand(rng, axes(donors, 1))
                for j in 1:nd
                    y[j] = j in held ? state[t, w, j] :
                           donors[donor, j] + widths[j] * randn(rng)
                end
                all(isfinite, y) || continue
                lp, ll = evalf(y)
                (isfinite(lp) && isfinite(ll)) || continue
                state[t, w, :] .= y
                logπ_arr[t, w], logL_arr[t, w] = lp, ll
                moved += 1
                accepted = true
                break
            end
            failed += !accepted
        end
    end
    failed > 0 && @warn "pt_emcee: stray reset exhausted support retries" failed
    return moved
end

function _pt_prune_stranded!(state::Array{Float64,3}, logπ_arr::Matrix{Float64},
                             logL_arr::Matrix{Float64}, βs::Vector{Float64}, rng;
                             tau::Float64 = 10.0, evalf = nothing,
                             circ::AbstractVector{Int} = Int[],
                             memory::Union{Nothing,PruneMemory} = nothing,
                             held::AbstractVector{Int} = Int[], held_logπ::Float64 = 0.0,
                             rungs = 1:size(state, 1))
    n_t, n_w, nd = size(state)
    moved = zeros(Int, n_t)
    free = Int[j for j in 1:nd if !(j in held)]
    d = length(free)
    d >= 1 || return moved
    allow = _prune_allow(d)
    mem = memory
    known = mem !== nothing && mem.seen
    # How far each rung climbed since the last pass, at today's β (the ladder
    # adapts in between); NaN without a record, which compares false.
    rise = known ?
           [βs[t] * (_pt_finite_median(view(logL_arr, t, :)) - mem.med[t]) for t in 1:n_t] :
           fill(NaN, n_t)
    ℓ = Vector{Float64}(undef, n_w)
    y = Vector{Float64}(undef, nd)
    for t in rungs
        known || break
        β = βs[t]
        _pt_tempered!(ℓ, logπ_arr, logL_arr, t, β)
        b = argmax(ℓ)
        best = ℓ[b]
        isfinite(best) || continue
        # Stranded at this pass and the last.
        cand = [w for w in 1:n_w if ℓ[w] < best - allow && mem.out[t, w]]
        isempty(cand) && continue
        A = findall(>=(best - allow), ℓ)
        yb = state[t, b, :]
        lpb, llb = logπ_arr[t, b], logL_arr[t, b]
        cv = length(A) >= d + 2 ? _pt_cov_volume(state, t, A, yb, circ, free) : nothing
        ℓat = x -> (r = evalf(x); v = r[1] + β * r[2]; isfinite(v) ? v : -Inf)
        h0 = evalf === nothing ? Float64[] :
             [0.1 * _pt_spread(view(state, t, :, j), yb[j], j in circ) for j in free]
        top = false        # whether the climbed top is a survivor
        if cv === nothing
            (evalf === nothing || !(rise[t] < d / 2)) && continue
            # A cost gate, not a bound: the whole rung's spread as the volume. A
            # rung that could not prune even then is not worth 2d+ evaluations.
            gate = _pt_half_logdet_cov(state, t, findall(isfinite, ℓ), yb, circ, free)
            gate === nothing && continue
            cg = (best - held_logπ) + 0.5 * d * log(2π) + gate - tau
            any(w -> β * logL_arr[t, w] < cg, cand) || continue
            σ = _pt_axis_widths(ℓat, yb, best, h0; dims = free)
            σ === nothing && continue
            # From where the best walker landed to the top of its mode.
            yc, ℓc = _pt_climb(ℓat, yb, best, σ; dims = free)
            σc = ℓc > best ? _pt_axis_widths(ℓat, yc, ℓc, h0; dims = free) : nothing
            if σc !== nothing
                yb, best, σ = yc, ℓc, σc
                lpb, llb = evalf(yb)
                top = true
                A = findall(>=(best - allow), ℓ)
            end
            cv = (sum(log, σ), σ)
        end
        lv, s = cv
        cut = (best - held_logπ) + 0.5 * d * log(2π) + lv - tau
        # Below the cut, and not climbing fast enough to clear it by the next pass.
        S = [w for w in cand if !(β * logL_arr[t, w] >= cut) &&
             !(β * (2 * logL_arr[t, w] - mem.lL[t, w]) >= cut)]
        # The walkers the cut keeps: one followed to its own mode per pass.
        U = [w for w in cand if β * logL_arr[t, w] >= cut]
        if !isempty(U) && evalf !== nothing && rise[t] < d / 2
            w0 = U[rand(rng, 1:length(U))]
            m = _pt_mode_mass(ℓat, state[t, w0, :], ℓ[w0], h0; dims = free)
            if m === nothing
            elseif m.logz < best + 0.5 * d * log(2π) + lv - tau
                # A separate mode that weighs next to nothing: the walker that
                # climbed to it, and those inside it at both passes.
                push!(S, w0)
                for w in U
                    w != w0 && _pt_in_mode(m, view(state, t, w, :), circ, allow) &&
                        _pt_in_mode(m, view(mem.x, t, w, :), circ, allow) && push!(S, w)
                end
            elseif _pt_in_mode(m, view(state, t, b, :), circ, allow) &&
                   !_pt_in_mode(m, view(state, t, w0, :), circ, allow) &&
                   !(ℓ[w0] + β * (logL_arr[t, w0] - mem.lL[t, w0]) >= best - allow)
                # A's own mode, far down whose flank it sits.
                push!(S, w0)
            end
        end
        isempty(S) && continue
        # Survivors: the upper half of A (its lower edge sits `allow` down, ~20
        # in ln p at d = 7, far outside a d-dim typical set), and the climbed top.
        anchors = isempty(A) ? Int[] : A[ℓ[A] .>= median(ℓ[A])]
        cap = length(A) + top
        if length(S) > cap
            sort!(S; by = w -> ℓ[w])
            resize!(S, cap)
        end
        for w in S
            k = rand(rng, 1:(length(anchors) + top))
            a = k <= length(anchors) ? anchors[k] : 0
            y0, lp0, ll0 = a > 0 ? (state[t, a, :], logπ_arr[t, a], logL_arr[t, a]) :
                                   (yb, lpb, llb)
            lp, ll = evalf === nothing ? (-Inf, -Inf) :
                     _pt_scatter!(y, evalf, y0, s, rng; dims = free,
                                  ok = (lp, ll) -> β * ll >= cut)
            if !(isfinite(lp) && isfinite(ll))
                y .= y0; lp, ll = lp0, ll0
            end
            @inbounds for j in 1:nd
                state[t, w, j] = y[j]
            end
            logπ_arr[t, w] = lp
            logL_arr[t, w] = ll
        end
        moved[t] = length(S)
    end
    if mem !== nothing
        out = fill(false, n_t, n_w)
        for t in 1:n_t
            _pt_tempered!(ℓ, logπ_arr, logL_arr, t, βs[t])
            top = maximum(ℓ)
            isfinite(top) || continue
            for w in 1:n_w
                out[t, w] = ℓ[w] < top - allow
            end
        end
        _prune_record!(mem, state, logL_arr, out)
    end
    return moved
end

_pt_finite_median(x) = (v = filter(isfinite, x); isempty(v) ? NaN : median(v))

# ½ log det of the covariance of walkers `ws` at rung `t` over coordinates
# `dims`, and the conditional widths 1/√(Σ⁻¹)_jj; a full-circle angle (`circ`)
# as its offset from `yb` on the circle. `nothing` if singular.
function _pt_cov_volume(state::Array{Float64,3}, t::Int, ws, yb::AbstractVector,
                        circ::AbstractVector{Int}, dims = 1:size(state, 3))
    Y = Matrix{Float64}(undef, length(ws), length(dims))
    @inbounds for (i, w) in enumerate(ws), (k, j) in enumerate(dims)
        Y[i, k] = j in circ ? rem2pi(state[t, w, j] - yb[j], RoundNearest) :
                              state[t, w, j]
    end
    C = cholesky(Symmetric(cov(Y; dims = 1)); check = false)
    issuccess(C) || return nothing
    return (0.5 * logdet(C), 1 ./ sqrt.(diag(inv(C))))
end

# The ½ log det alone.
function _pt_half_logdet_cov(state::Array{Float64,3}, t::Int, ws, yb::AbstractVector,
                             circ::AbstractVector{Int}, dims = 1:size(state, 3))
    r = _pt_cov_volume(state, t, ws, yb, circ, dims)
    return r === nothing ? nothing : r[1]
end

# Standard deviation of `x` (offsets from `x0` on the circle when `circular`),
# floored so a collapsed column still gives the width search a start.
function _pt_spread(x::AbstractVector, x0::Real, circular::Bool)
    s = circular ? std(rem2pi.(x .- x0, RoundNearest)) : std(x)
    return max(isfinite(s) ? s : 0.0, 1e-6 * max(1.0, abs(x0)))
end

# Widths of the tempered density `ℓat` about `y0` (where it is `ℓ0`), one axis
# at a time, from the drop to the steeper side:
#     D(h) = ℓ0 - min(ℓ(y0 + h e_j), ℓ(y0 - h e_j)),    σ_j = h / √(2D)
# with h rescaled by 4 from `h0` until D lies in [1/8, 2] in ln p, the quadratic
# core clear of rounding; once an h below and one above the window are known,
# bisected geometrically between them (a wall or support edge makes D jump by
# more than the factor 16 a ×4 step allows), and if none lands in it, taken at
# the narrowest h that overshot (a smaller σ). At the mode of a Gaussian that is the conditional
# width 1/√H_jj. Away from it the gradient g_j steepens one side,
# D = |g_j| h + ½ H_jj h², so σ_j only comes out smaller: a walker still
# climbing (Gaia-4 b's had its jitters 15 in ln p per m/s uphill) gets a smaller
# volume, never a larger one. A side outside the support leaves the other, at
# half the width (half a Gaussian; the full width with `half = false`).
# `nothing` if an axis never settles. Only the axes `dims` (h0 and the widths
# returned are theirs, in that order).
function _pt_axis_widths(ℓat, y0::AbstractVector{Float64}, ℓ0::Float64,
                         h0::AbstractVector{Float64}; max_iter::Int = 24,
                         dims = eachindex(y0), half::Bool = true)
    σ = Vector{Float64}(undef, length(dims))
    y = collect(Float64, y0)
    for (i, j) in enumerate(dims)
        s = _pt_line_width(ℓ0, h0[i]; max_iter, half) do h
            y[j] = y0[j] + h
            v = ℓat(y)
            y[j] = y0[j]
            return v
        end
        s === nothing && return nothing
        σ[i] = s
    end
    return σ
end

# The width search of `_pt_axis_widths` along one line: `f(h)` is the density
# h along it (in the line's own units) from the point where it is `ℓ0`.
function _pt_line_width(f, ℓ0::Float64, h::Float64; max_iter::Int = 24,
                        half::Bool = true)
    lo = 0.0          # the widest h seen with the drop under 1/8 in ln p
    hi = Inf          # the narrowest h seen with the drop over 2 in ln p (or off the support)
    up = nothing      # σ read at `hi`, when its drop was finite
    for _ in 1:max_iter
        ℓp = f(h)
        ℓm = f(-h)
        if !isfinite(ℓp) && !isfinite(ℓm)
            hi = min(hi, h)
            h = lo > 0 ? sqrt(lo * hi) : h / 4
            continue
        end
        hf = !half || (isfinite(ℓp) && isfinite(ℓm)) ? 1.0 : 0.5
        drop = ℓ0 - min(isfinite(ℓp) ? ℓp : Inf, isfinite(ℓm) ? ℓm : Inf)
        if drop > 2
            # Too steep. The drop need not grow as h²: a wall (a support
            # edge, a prior that diverges) makes it jump by more than the
            # factor 16 a ×4 step allows, so once a flat h is known, bisect
            # between the two instead of stepping back and forth.
            if h < hi
                hi = h
                up = hf * h / sqrt(2 * drop)
            end
            h = lo > 0 ? sqrt(lo * hi) : h / 4
        elseif drop >= 0.125
            return hf * h / sqrt(2 * drop)
        else
            lo = max(lo, h)
            h = isfinite(hi) ? sqrt(lo * hi) : h * 4   # flat, or uphill both ways
        end
        # The bracket has closed on a jump: no h gives a drop in the window.
        if lo > 0 && hi < Inf && hi <= lo * (1 + 1e-6)
            break
        end
    end
    # No h put the drop in the window: the width at the narrowest h that
    # overshot it. A larger drop gives a smaller σ, so this only underestimates.
    return up
end

# From the best walker `y0` (tempered density `ℓ0`) to the top of its mode:
# BFGS in u, y = y0 + σ ⊙ u, so the axis widths `σ` set the scale, with
# finite-difference gradients. Outside the support counts as a finite cliff,
# so the line search backs off it instead of failing. A lone walker that has
# just found a mode sits on its flank, where the bound it feeds is weakest:
# Gaia-4 b's sat Δln p = 235-280 below the peak (cold rung), still climbing.
# At most `max_evals` evaluations; stops when an iteration gains less than
# `f_tol`. Deterministic. Returns (y, ℓ), or (y0, ℓ0) if nothing was better.
# Only the axes `dims` move (σ is theirs, in that order): a coordinate
# `burnin_hold` holds stays at y0's value, which every walker shares.
function _pt_climb(ℓat, y0::AbstractVector{Float64}, ℓ0::Float64,
                   σ::Vector{Float64}; dims = eachindex(y0),
                   max_evals::Int = 500 * length(dims), f_tol::Float64 = 1e-2)
    n = Ref(0)
    cliff = 1e8 - ℓ0
    function at(u)
        y = collect(Float64, y0)
        @inbounds for (i, j) in enumerate(dims)
            y[j] = y0[j] + σ[i] * u[i]
        end
        return y
    end
    f = u -> (n[] += 1; v = ℓat(at(u)); isfinite(v) ? -v : cliff)
    res = Optim.optimize(f, zeros(length(dims)), Optim.BFGS(),
                         Optim.Options(iterations = 10_000, f_abstol = f_tol,
                                       callback = _ -> n[] >= max_evals))
    yc = at(Optim.minimizer(res))
    ℓc = ℓat(yc)
    return isfinite(ℓc) && ℓc > ℓ0 ? (yc, ℓc) : (collect(Float64, y0), ℓ0)
end

# One draw y = yb + σ ⊙ z, z ~ N(0, I), redrawn (up to 20 times) until it is in
# the support and `ok(log π, log L)`. Returns `evalf(y)`; (-Inf, -Inf) if no
# draw was. Only the axes `dims` move (σ is theirs, in that order); the rest
# stay at yb.
function _pt_scatter!(y::Vector{Float64}, evalf, yb::AbstractVector{Float64},
                      σ::Vector{Float64}, rng; dims = eachindex(y), ok = (lp, ll) -> true)
    copyto!(y, yb)
    for _ in 1:20
        @inbounds for (i, j) in enumerate(dims)
            y[j] = yb[j] + σ[i] * randn(rng)
        end
        lp, ll = evalf(y)
        isfinite(lp) && isfinite(ll) && ok(lp, ll) && return (lp, ll)
    end
    return (-Inf, -Inf)
end

# The mass of the mode a walker sits in, as a Laplace estimate taken large:
# from `y0` (density `ℓ0`) to the top of its mode (`_pt_climb`), the axis widths
# there at their full width against a support edge (`half = false`), the
# correlations between axes from second differences at those widths (one at a
# time, in units of them; zero for a pair whose four points are not all in the
# support), and then the width along each principal axis of those correlations
# measured from the density itself (`_pt_line_width`), not from the
# correlations' eigenvalues: a ridge or a flat direction, where the
# differences show nothing, counts at the extent the density actually has, up
# to the support. log Z = ℓ_top + ½ d log 2π + Σ log σ_j + Σ log w_i.
# `nothing` when a width never settles. Only the axes `dims` (h0 is theirs).
# Returns the top `y`, the widths `σ`, the principal axes `V` (columns, in units
# of σ) and their widths `w`, `logz`, and `dims`.
function _pt_mode_mass(ℓat, y0::AbstractVector{Float64}, ℓ0::Float64,
                       h0::AbstractVector{Float64}; dims = eachindex(y0))
    σ = _pt_axis_widths(ℓat, y0, ℓ0, h0; dims)
    σ === nothing && return nothing
    yc, ℓc = _pt_climb(ℓat, y0, ℓ0, σ; dims)
    σc = _pt_axis_widths(ℓat, yc, ℓc, h0; dims, half = false)
    σc === nothing && return nothing
    m = length(dims)
    y = collect(Float64, yc)
    function at(u)
        @inbounds for (i, j) in enumerate(dims)
            y[j] = yc[j] + σc[i] * u[i]
        end
        return ℓat(y)
    end
    R = Matrix{Float64}(I, m, m)
    u = zeros(m)
    for i in 1:m, k in (i + 1):m
        f = 0.0
        for (a, c) in ((1, 1), (1, -1), (-1, 1), (-1, -1))
            u[i], u[k] = a, c
            v = at(u)
            isfinite(v) || (f = NaN; break)
            f += a * c * v
        end
        u[i], u[k] = 0.0, 0.0
        isfinite(f) && (R[i, k] = R[k, i] = -f / 4)
    end
    E = eigen(Symmetric(R))
    w = Vector{Float64}(undef, m)
    for i in 1:m
        v = E.vectors[:, i]
        wi = _pt_line_width(h -> at(h .* v), ℓc, 1 / sqrt(max(E.values[i], 1e-2));
                            half = false)
        wi === nothing && return nothing
        w[i] = wi
    end
    logz = ℓc + 0.5 * m * log(2π) + sum(log, σc) + sum(log, w)
    return (y = yc, σ = σc, V = E.vectors, w = w, logz = logz, dims = collect(dims))
end

# Whether `x` lies inside the mode `m` (`_pt_mode_mass`): its quadratic drop
# from the top, in the mode's principal axes and widths, is within `allow`. A
# full-circle angle (`circ`) counts by its offset on the circle; a position not
# recorded (NaN) is outside.
function _pt_in_mode(m, x::AbstractVector, circ::AbstractVector{Int}, allow::Float64)
    u = [(j in circ ? rem2pi(x[j] - m.y[j], RoundNearest) : x[j] - m.y[j]) / m.σ[i]
         for (i, j) in enumerate(m.dims)]
    all(isfinite, u) || return false
    return sum(abs2, (m.V' * u) ./ m.w) <= 2 * allow
end

# One line per run, after the progress bar: which angles were re-charted and
# where their windows ended up. A silent move would leave the reader of a trace
# plot wondering why Mo now spans [-3.05, 3.23) when they wrote U(0, 2π).
function _pt_recut_info(sampler::AbstractString,
                        moved::Dict{String,NTuple{2,Float64}})
    isempty(moved) && return nothing
    r(x) = round(x; digits = 2)
    nms = sort!(collect(keys(moved)))
    msg = if length(nms) == 1
        lo, hi = moved[only(nms)]
        "moved the seam of $(only(nms)) to the emptiest arc of its posterior; " *
        "window now [$(r(lo)), $(r(hi)))"
    else
        "moved the seams of $(join(nms, ", ", " and ")) to the emptiest arc of " *
        "each posterior; windows now " *
        join(("$nm [$(r(moved[nm][1])), $(r(moved[nm][2])))" for nm in nms), ", ")
    end
    @info "$sampler: $msg. Still one full period under the same uniform prior, " *
          "so this relabels the circle and changes neither the posterior nor " *
          "the evidence."
    return nothing
end

# Initialization uses a temporary physical-coordinate model. Replacing its
# priors by FixedPrior removes those dimensions from the optimizer only.
function _pt_map_values(values, params, option)
    values === nothing && return Dict{String,Float64}()
    values isa AbstractDict || throw(ArgumentError("$option must be a parameter => value dict"))
    out = Dict{String,Float64}()
    for (key, value) in pairs(values)
        nm = String(key)
        j = findfirst(==(nm), params.layout.unfrozen_names)
        j === nothing && throw(ArgumentError("$option: $nm is not a free physical parameter"))
        v = Float64(value)
        isfinite(v) && isfinite(logpdf(params.layout.unfrozen_priors[j], v)) ||
            throw(ArgumentError("$option: $nm = $v is outside its prior support"))
        out[nm] = v
    end
    return out
end

function _pt_map_center(target; map_init = nothing, map_fixed = nothing,
                         pf_n_runs = 2, seed = 1)
    # sample_map also optimizes in rho_star coordinates. Take the same route
    # before applying named constraints, then map the complete center back.
    p0 = without_density_reparam(deepcopy(target.params), target.data)
    starts = _pt_map_values(map_init, p0, "map_init")
    fixed = _pt_map_values(map_fixed, p0, "map_fixed")
    c = deepcopy(p0.config)
    for (nm, v) in fixed
        c.priors[nm] = FixedPrior(v)
    end
    pm = Params(c, _build_layout(c; data = target.data))
    tm = NereusTarget(pm, target.data; unconstrained = true)
    values = copy(fixed)
    if !isempty(pm.layout.unfrozen_names)
        x = _draw_from_prior(tm, MersenneTwister(seed))
        for (j, nm) in enumerate(pm.layout.unfrozen_names)
            haskey(starts, nm) && (x[j] = starts[nm])
        end
        r = sample_map(tm; init = transform_forward(x, tm.transform),
            method = :LBFGS, maxiter = 500, g_tol = 1e-6,
            n_starts = max(2, pf_n_runs), seed)
        merge!(values, Dict(zip(pm.layout.unfrozen_names, r.x_map)))
    end
    x0 = circular_relabel_point!([values[nm] for nm in p0.layout.unfrozen_names], p0)
    center = density_active(target.params) ? density_new_x(x0, p0, target.params) : x0
    circular_relabel_point!(center, target.params)
    isfinite(logdensity_bounded(target, center)) || throw(ArgumentError(
        "conditional MAP initialization produced a non-finite full-model posterior"))
    return center
end

"""
    sample_pt_emcee(target, data; kwargs...) -> PTemceeResult

Parallel-tempered affine-invariant ensemble MCMC (Vousden+ 2016).
Walkers operate in bounded space; a proposal outside the prior support is
rejected. Full-circle angles are the exception: their window is re-charted
during burn-in so the seam sits in the emptiest arc of the posterior (see
src/circular.jl), which moves `target.params.layout` and `target.transform`
in place.

# Keywords
- `n_temps::Int=16` — temperature levels. Was 5, which is slower AND worse:
  on the HD 114762 joint target 5 temps gave min swap acceptance 0.003 in
  5.1 min, 16 gave 0.014 in 2.0 min, 24 gave 0.019 in 2.5 min. Better mixing
  reaches the convergence checks sooner, so a denser ladder pays for itself.
  Joint astrometry targets want 24 — at 16 with one seed the eccentricity
  collapsed to 0.002 against a published 0.335, silently.
- `n_walkers::Int=100` — walkers per temperature (≥ `2·n_dim + 2`, even).
- `n_steps::Int=3000` — steps per walker.
- `convergence_stop::Bool=false` — end production once the post-run fit-health
  convergence screen passes for `n_converged_checks` consecutive diagnostics,
  no earlier than `min_steps`. It uses every reporting parameter (including
  nuisance and derived columns), circular reporting representatives, the same
  trans-dim masks, and all retained draws after thinning and any `trim_burnin`.
  The screen requires R-hat ≤ min(1.05, `rhat_threshold`) and bulk ESS ≥
  max(200, `tail_ess_threshold`); the latter keyword keeps its historical name.
  `run_job` applies these same limits in fit health when the gate is enabled.
  The gate also requires the final science-convergence and planet-count
  occupancy checks to pass, using the same final run-verdict rule.
  The live science-only Rhat / tail-ESS readout is independent of this screen.
  Diagnostics run every `diag_every` steps (default `max(200, n_steps ÷ 40)`).
  The draws kept so far are the result; `stop.stopped` is `"converged"`.
  On a ladder reaching β = 0 the gate also waits for the tempered evidence
  halves to agree within `TEMPERED_SETTLE_TOL` (1 in ln Z).
- `rhat_threshold::Real=1.01`, `tail_ess_threshold::Real=1000`,
  `n_converged_checks::Int=3`, `min_steps::Int=0`, `diag_every::Int=0` — the
  gate's settings, see `convergence_stop`.
- `max_seconds::Real=Inf`, `max_evals::Real=Inf` — end production gracefully
  once this much wall-clock time has passed since the sampler started, or this
  many likelihood evaluations have been made. Reached during burn-in, the run
  fails with an error (there is nothing to keep yet).
- `stop_file=nothing` — path of a file whose appearance asks the run to stop.
  Looked for about every 5 s of wall clock (and at every diagnostic), never per
  step. Once burn-in is over the run ends at the last recorded step and
  finishes normally with `stop.stopped == "requested"`; before that it fails
  with an error. The file is never deleted. `run_job` watches
  `<output_dir>/STOP` unless the job's `stop_file` says otherwise.
- An `InterruptException` (Ctrl-C) after burn-in ends production the same way,
  with `stop.stopped == "interrupted"`; the row being written when it arrives
  is dropped. During burn-in, or a second interrupt while the run is being
  wound up, it aborts as before.
- `n_burnin::Int=2000` — burn-in discarded from posterior + evidence. Longer
  when `extend_burnin` runs it on (`result.n_burnin_used`).
  Circular angles are re-charted at steps `n_burnin ÷ 2` and `n_burnin`, and
  every 50 steps through 3/4 of burn-in with the pruning (`_pt_recut_due`).
  Was 2000/1000, which is too short to find a well-measured period on a
  wide log-uniform prior and settle on it: on an easy 12.3 d RV target over
  LogUniform(0.1, 3000), 1 of 8 seed/data combinations failed R-hat at
  2000/1000 and several sat near 1.04; at 3000/2000 all 8 passed with
  worst R-hat ≤ 1.010 and ESS ≥ 17k.
- `betas::Union{Nothing,Vector{Float64}}=nothing` — explicit β ladder
  (descending β[1]=1). Default: geometric from 1 down to `beta_min`.
- `adapt_ladder::Union{Nothing,Bool}=nothing` — move the rungs during burn-in
  to equalise swap acceptance. The default adapts the built geometric ladder
  and leaves an explicit `betas` as given; `true` or `false` overrides either.
  Until 0.9.21 the default was a fixed ladder: on an easy 12.3 d RV target
  (8 rungs, `beta_min = 1e-7`) one pair of rungs swapped at 0.0 after burn-in
  and the hybrid ln Z carried ±24.5; adapted, every pair swapped at 0.59-0.63
  and ln Z ±0.5. The adaptation holds β = 1 and the hottest rung, and holding β = 1 and the hottest rung; the ladder is frozen from
  `n_burnin` on. Every `ladder_adapt_window` (50) steps the swaps counted over
  the window move the rungs: `ladder_adapt_method = :barrier` (default) puts
  them at equal steps of the cumulative swap rejection (Syed+ 2022);
  `:vousden` is the Vousden+ 2016 update with gain
  `ladder_adapt_K / (t / window + ladder_adapt_ν0)`. Until 0.9.20 pt_emcee ran
  the Vousden update on the acceptance of the window's last step alone: on a
  24-rung TIC 275647095 fit the hottest pair swapped at 0.003 through burn-in
  and sampling while the rest reached 0.1. At the end of burn-in a pair still
  below 0.2 gets the same warning as in `transdim_pt_emcee`.
- `stretch_a::Float64=2.0` — Goodman-Weare stretch parameter.
- `de_move::Real=DE_MOVE_DEFAULT` (0.5) — per walker and step, the probability
  of a differential-evolution move, x' = x + γ(x_j − x_k) + ε with j ≠ k from
  the half the stretch partner comes from, in place of the stretch move (ter
  Braak 2006; src/samplers/de_move.jl). The proposal is symmetric, so it is
  accepted on the tempered posterior ratio alone. γ is 2.38/√(2m) for the m
  coordinates moved, jittered by 10 %, and 1 (a jump between modes) one time in
  ten. The stretch move proposes along the chord through two walkers, which
  leaves a thin curved ridge almost always, so a share of walkers that burn-in
  leaves on such a ridge stays there: on the default transit-only fit one seed
  in six kept 47 % of its draws at e > 0.5 on the constant-duration ridge where
  nested sampling puts 7-9 %, with R-hat 1.0002; four of the other five kept
  0.6-1.1 % there. `0` is the stretch-only kernel, and draws exactly what it
  did.
- `init::Union{Nothing,Vector{Float64}}=nothing` — bounded-space walker
  init point (Gaussian scatter around it).
- `bridge_n::Int=20_000`, `bridge_proposal=:student` — bridge proposal draws
  and reference family (`:student` or `:gaussian`; strings also accepted).
  Both are post-processing options and may change when resuming a checkpoint.
- `init_strategy::Symbol=:prior` — how walkers are initialized when
  `init === nothing`:
    - `:prior` (default, astroEMPEROR-style) — every walker at every
      temperature draws independently from the prior. Lots of dispersion
      means some walkers reliably land near the high-likelihood region;
      stretch moves on the ensemble + swap-down from hot chains bring
      that information to the cold β=1 chain. The robust choice on
      multimodal / wide-prior targets.
    - `:pathfinder` — `pathfinder_init` + per-walker draws. Tight
      cloud near a single basin. Fast but collapses ensemble diversity
      when the Pathfinder MVN approximation poorly matches the
      posterior (Pareto k > 1), so acceptance can die.
    - `:map_scatter` — `sample_map` MAP point + small Gaussian
      scatter. Even tighter than Pathfinder; only safe when the
      posterior is approximately Gaussian around the MAP.
  Anything else is an `ArgumentError`. Ignored when `init` is given.
- `map_init=nothing` — physical parameter => value dict seeding the first
  `sample_map` start under `:map_scatter`; other starts explore the prior.
- `map_fixed=nothing` — physical parameter => value dict held fixed during
  that MAP only. All original priors and free parameters are restored for
  sampling. Both dicts use physical names (rho_s, sesinw/secosw even when
  sampling rho_circ/eta), with angles in radians; values must be in support.
  Fixed values take precedence over the corresponding `map_init` entries.
- `map_scatter_scale::Real=1.0` — positive multiplier of the MAP ball's
  per-parameter width (1% of a finite prior span, otherwise
  `max(0.01*abs(MAP), 1e-4)`). For log-scale priors, use 1% of the log-span
  linearized at the MAP. Smaller values preserve tight ephemerides.
  Unsupported or non-finite points are drawn again, independently per walker.
  MAP options only initialize fresh runs; checkpoint resumes use saved states.
- `pf_n_runs::Int=2` — Pathfinder L-BFGS basins or MAP multistarts (at least 2).
- `seed::Int=1`
- `thin::Int=1` — thinning factor on β=1 posterior output.
- `show_progress::Bool=true` — display the per-step progress bar. After the
  bar: `acc` (stretch acceptance, all rungs) and `β1_acc` (cold rung);
  `swap=mean/min(k-(k+1))`, the adjacent-pair swap acceptance over the ladder
  and the pair with the lowest; `lp=median/max`, the cold rung's log-posterior
  over the walkers; `Rhat=mean/worst(name)` and `ESS=mean bulk/worst
  tail(name)` over the science parameters (`science_params`; default the
  planet parameters and rho_s) from the kept draws, every `diag_every` steps
  (default `max(200, n_steps ÷ 40)`). Until the first such check they come from
  a rolling window of the last `diag_every` burn-in steps of the cold rung and
  read `Rhat(burn)=` / `ESS(burn)=`: whether the walkers agree with each other
  now, not a statement about the posterior, and never used by
  `convergence_stop`.
- `swap_min::Real=0.05` — the adjacent-rung swap acceptance warning threshold
  for the tempered evidence diagnostics (including the hottest-rung head).
  Low overlap is flagged without suppressing SS. See
  `log_evidence` under [`PTemceeResult`](@ref).
- `laplace_switch_tol::Real=50.0` — the Laplace non-Gaussian bias, in ln Z: a
  quotable tempered value further than this from mode-Laplace is broken, and
  mode-Laplace takes over.
- `evidence_postfit::Bool=false` — the caller chooses the evidence again after
  the fit, on an unconstrained target (`run_job` does: its target is bounded,
  so bridge and mode-Laplace cannot run here). On a bounded target the
  warnings about the estimates this run cannot make are then left to that
  choice, which warns on its own if it finds nothing quotable.
- `stray_reset::Bool=true`, `stray_dlnp::Real=20.0`, `stray_every::Int=100` —
  every `stray_every` steps through 80% of nominal `n_burnin`, re-seed walkers
  more than `stray_dlnp` below their rung's best physical tempered log posterior.
  A donor is chosen uniformly among the in-mode walkers, with independent
  Gaussian noise of 0.1 times their per-coordinate standard deviation on the
  move scale (absolute floor 1e-12). Held coordinates stay fixed. Non-finite or
  out-of-support proposals are retried up to 200 times; an exhausted walker is
  left in place with a warning. No reset runs during recorded sampling or an
  extended burn-in. `stray_resets` counts successful resets in the result,
  progress log and summary. To resume a checkpoint predating this option, set
  `stray_reset=false`; disabled resets add no fingerprint fields.
- `prune_stranded::Bool=true` — every 50 steps through the first three quarters
  of burn-in, move walkers stranded far below their rung's mode onto walkers in
  it. A walker counts as stranded only at the second pass running that finds
  it far below the rung's best walker, and only where the mode cannot need it:
  either its likelihood is so low that the whole region below it weighs under
  e⁻¹⁰ of the mode (bounded by that likelihood times the normalised prior), so
  a plateau that could carry real mass — a weak signal — is left alone, and it
  is not climbing fast enough to clear that bound by the next pass; or it is
  in a separate mode whose own Laplace mass is under e⁻¹⁰ of it (the walker
  followed to that mode's top, and the others inside it at both passes); or it
  sits on the mode's own flank, outside it as measured at its top, and is not
  climbing back. The mode's mass is the Laplace volume of the
  walkers in it; while fewer than `n_dim + 2` have found it, and once the rung
  has stopped climbing, a smaller volume measured from the density along each
  axis at the top of the mode, which the best walker first climbs to (BFGS, at
  most 500 evaluations per dimension). Each walker moved is drawn about a
  survivor picked at random (a walker in the mode, or that top) with the
  mode's conditional widths, never copied, and a pass moves at most as many
  walkers as the mode holds, so no pass moves more than half a rung. The
  stretch move cannot bring stranded walkers back itself, so without this a
  narrow mode (any well-measured period on a wide prior) fills its cold rung at
  the rate the ladder happens to rediscover it. Burn-in only: the recorded
  chain is ordinary MCMC. `false` restores the old behaviour.
- `extend_burnin::Bool=false` — opt-in. At step `n_burnin`, test whether the
  β = 1 rung is still split between modes, and while it is, run burn-in on in
  50-step passes of the stranded-walker pruning; recording starts at the step
  after the first check that finds the rung in one mode. The rung counts as
  split only if the pruning's own pass at that rung would move one of its
  walkers (more than its allowance below the best walker at this pass and the
  last, and below the mass bound or in a separate mode of negligible mass, as
  under `prune_stranded`), so a healthy posterior's tail or a separate mode the
  bound keeps never extends anything; a run whose rung is in one mode at
  `n_burnin` draws exactly what it does without the option. Each pass moves at
  most as many walkers as the best mode holds, so the mode about doubles per
  pass: 149 walkers stranded in a 2P alias against one at P need about eight
  passes. `n_steps` stays the total, so every step of the extension is one
  recorded step fewer; `result.n_burnin_used` says where recording started.
  The circular re-cut runs with every check, as with every nominal pass, and the
  last one fixes the chart for the recorded steps; the ladder adaptation and
  `burnin_hold` stay keyed to `n_burnin`. Needs `prune_stranded` (on by
  default); with it off this throws. See src/samplers/burnin_extend.jl.
- `max_burnin::Union{Nothing,Integer}=nothing` — the last step the extended
  burn-in may run to. By default `n_burnin + (n_steps - n_burnin) ÷ 2`: the
  extension takes at most half of the steps the run was going to record, so at
  least half of them are kept, and it scales with the run (`n_steps ÷ 2` alone
  would leave no room at all at the default 3000/2000). Still split at the cap,
  the run records anyway and warns with the split it measured: how many β = 1
  walkers sit outside the best walker's mode and how far below it, and the
  parameter that separates the two groups most against their own spread, with
  what to do (narrow that prior, or raise `n_burnin`). `max_burnin = n_burnin`
  extends nothing and only warns. It is not cut at `n_steps`: a run that ends
  inside its extension records nothing, warns, and carries the extension on
  when resumed with more steps.
- `trim_burnin::Bool=false` — opt-in. At the end of the run, drop the recorded
  steps during which β = 1 walkers were still settling into the main mode, so
  that the returned result is the run as if recording had started there: the
  draws and `:lp`, the derived columns, R-hat and ESS, the drift check, and the
  evidence (bridge and mode-Laplace from the kept draws, the tempered stack
  from the rungs' log L over the same steps). `n_burnin_used` counts the
  dropped steps and `n_trimmed` says how many recorded steps went.
  The test runs on every run, with or without the option, and only warns when
  it is off. On the log densities as the stranded-walker pruning measures them
  (on the flat scale), each walker's level at a recorded step is the median of
  a centred window of its draws (51 in a long run, fewer in a short one, so a
  brief dip into a tail does not count); the reference is the best walker's
  median over the last tenth of the run; a walker is in the main band when its
  level is within the pruning's allowance of the reference (the 1 - 1e-6
  quantile of a Gaussian's drop over the free dimensions). A walker is settling
  from the start of recording until its first recorded step in the band; the
  cut is the last settling step of any walker, rounded up to a block of 50
  steps. Time below the band after a walker's first entry, however long and
  however late, is posterior mass and never sets the cut; modes of comparable
  height are within the allowance of each other. Nothing is dropped, and a
  warning says why, when walkers never in the band are below it at the end of
  the run (the run ends split), or when the cut would leave fewer than a
  quarter of the recorded steps. With the option off,
  a run whose walkers settled during recording gets one warning: how many, until
  which recorded step, how far below in ln p, and the n_burnin that would have
  covered it. Composes with `extend_burnin` (the trim runs on what was
  recorded) and with checkpoints (the checkpoint keeps every recorded step, and
  a resumed run trims at its end). `result.burnin_trim` holds the finding. See
  src/samplers/burnin_trim.jl.
- `node_flip::Real=0.1` — per walker and step, the probability of proposing
  the mirror (Ω, ω) → (Ω + π, ω + π) of each astrometry-only planet, accepted
  with the tempered Metropolis-Hastings ratio (see src/samplers/node_flip.jl).
  The stretch move cannot cross between those two exactly degenerate
  solutions, and swaps alone left Gaia-4 at 61/39 where the symmetry demands
  50/50, with R-hat 1.003. Costs one likelihood evaluation per proposal; never
  offered to a planet with RV, transit or any other data. `0` disables it.
- `circular_wrap::Real=0.1` — per walker and step, the probability of
  proposing x_d → x_d + δ (mod 2π) for one full-circle angle d (Mo, φ_c, Ω, λ,
  ω under :ew), chosen uniformly, accepted with the tempered Metropolis ratio
  (src/samplers/circular_wrap.jl). The burn-in re-cuts fix each angle's chart
  for the recorded run, and the stretch and DE moves cannot cross its seam; a
  mode that reaches the seam later burned in as two lobes that only swaps
  connected (LTT 9779: phic_k2 with 7.3% of its draws at the seam). Costs one
  likelihood evaluation per proposal; `0` disables it.
- `circular_wrap_sigma::Real=0.3` — the scale (rad) of the local half of the
  wrap's δ; the other half is uniform over the circle.
- `informed_init::Bool=false` — opt-in. Each walker of every rung places each
  planet from its residual periodogram instead of the prior, as an informed
  trans-dim birth proposes one (src/samplers/period_jump.jl): the residual
  after the per-instrument medians is searched greedily for one signal per
  planet, and planet k's period is drawn from a mixture over the peaks of the
  residual after the OTHER planets' signals and the yearly / daily aliases of
  the strongest three (weights flattened halfway to uniform, so walkers spread
  over them), plus a uniform-in-log P floor; K and the time anchor are centred
  on the drawn peak's least-squares sinusoid, the eccentricity vector near
  zero, the rest from the prior. Needs `init = nothing` and
  `init_strategy = :prior`; planets without a sampled period, an RV amplitude
  or RV data, and the `:a_driven` parametrization, keep their prior draws.
  Walkers spread over several peaks start the ensemble multimodal, where the
  stretch and DE moves stall, so use it with `period_jump_prob`. Off draws
  exactly what it did.
- `transit_init::Bool=false` — opt-in. The planets with transit geometry
  slots and a sampled period (`:phic` or `:Tc` anchor) start every walker of
  every rung at the box least-squares solution of the photometry within their
  period prior (src/samplers/transit_init.jl): P, the time anchor and (with
  `geom = :b_rr`) Rp/R★ = √depth, scattered by the search's resolution; the
  rest from the prior. For a period prior wide against what the light curve
  measures, where prior draws start outside the transit basin and settle in
  local modes (transits in the gaps, a period that lines up part of them).
  Applies to the prior starts (`init = nothing`, `init_strategy = :prior`);
  the prior and the posterior are unchanged.
- `period_jump_prob::Real=0.0` — opt-in. Per walker, step and eligible planet
  (as for `informed_init`), the probability of a period jump: with probability
  3/4 the planet's (P, K, time anchor) are redrawn from the mixture over its
  residual periodogram's peaks and their aliases (the residual after the other
  planets, at the cold rung's best walker; refreshed every 50 steps of burn-in
  and at its end, then fixed for the recorded steps), an independence proposal
  accepted with β·Δln L + Δln p + ln q(old) − ln q(new); otherwise its period
  is multiplied by a ratio from `ALIAS_RATIOS` (2, 1/2, 3, 1/3, 3/2, 2/3),
  accepted with β·Δln L + Δln p + ln r. Both are reversible at every rung, so
  the chain keeps its posterior; they let a planet cross between a period and
  its alias or harmonic, which local moves cannot. Costs one likelihood
  evaluation per proposal. `0` (default) draws exactly what it did.
- `burnin_hold=nothing` — parameters held at a fixed value, the same for every
  walker of every rung, for at least the first `burnin_hold_frac` of burn-in
  and until the β = 1 rung stops climbing (3/4 of burn-in at the latest), and
  then drawn from their priors walker by walker. `nothing` (or `true`) holds every
  IAD jitter `sigma_iad_<instrument>` at 0 (`Nereus.default_burnin_hold`):
  from the prior, inflating the jitter until the reflex stops mattering is the
  cheapest way up the likelihood, and on HD 114762 RV + Gaia DR4 every run
  ended there, Δln p = 470-970 below an orbit no walker ever found. At 0 the
  likelihood is the unjittered one, so the held phase is the fit without the
  jitter, which finds the orbit. `false` holds nothing; a dictionary
  `name => value` holds those instead. Burn-in only: the recorded chain is
  ordinary MCMC. See src/samplers/burnin_hold.jl.
- `burnin_hold_frac::Real=0.5` — the fraction of `n_burnin` the hold lasts at
  least. From then on it ends at the first 50-step pass at which the β = 1
  rung's median log L rose by less than d/2 (the prune's test for a rung that
  has stopped climbing), and at 3/4 of burn-in whatever it does: released while
  the fit without the jitter still climbs, the jitter takes up the misfit and
  the orbit is lost again (`_burnin_hold_due!`).
- `checkpoint=nothing` — path of a state file. The sampler writes its whole
  state there (every rung's walkers, the ladder, every RNG stream, the counters,
  the ladder history, the evidence accumulators and the kept draws) at the end
  of the run and every `checkpoint_interval` seconds during it, replacing the
  file atomically. `run_job` sets it to `pt_emcee_state.jls` in `output_dir`
  unless the job gives one.
- `checkpoint_interval::Real=900` — seconds between checkpoints during the run.
- `resume::Bool=false` — continue from `checkpoint` instead of initialising:
  a run that was killed, or a finished one that needs more steps. `n_steps` is
  the new TOTAL, counted from the start of the original run; the draws already
  kept stay, and the new ones are appended. The continuation is bit-identical to
  an uninterrupted run of `n_steps`, at any thread count. Refused, with the
  differences listed, if the checkpoint came from different data, priors,
  parameters, walkers, rungs, burn-in, thinning, seed or move settings.
  `extend_burnin` and `max_burnin` are not among them: like `n_steps` they set
  how long the run goes. A run resumed after its recording began keeps
  recording; one resumed during an extension continues it under the settings
  it is given, from its last pass (with a larger `n_steps` the default cap
  grows with it, so a run that had already hit its cap is not what an
  uninterrupted run of the new length would have drawn). `trim_burnin` is not
  among them either: it changes nothing the run draws, so a finished run can be
  resumed at the same `n_steps` with it on to have its result trimmed.
- `progress_log=nothing` — path of a progress log, so a long run leaves a
  history that can be read while it runs (the progress line is overwritten in
  place). One JSON object per line, at every diagnostic check of the readout
  above (burn-in included) and one at the end (`"final": true`), with `step`,
  `n_steps`, `n_burnin`, `phase` (`"burn"`/`"sample"`), `time` (UTC),
  `elapsed_s`, `eta_s`, `steps_per_s`, `n_evals`, `acc`, `beta1_acc`,
  `swap_acc` (per adjacent pair, cold first), `swap_mean`, `swap_min`,
  `swap_worst_pair`, `lp_median`, `lp_max`, and per science parameter `rhat`,
  `bulk_ess` and `tail_ess` (name => value) with `rhat_mean`, `rhat_max`,
  `rhat_worst`, `bulk_ess_mean`, `tail_ess_min` and `tail_ess_worst`.
  `diag_window` is the [first, last] step those cover: the rolling window
  during burn-in, every kept draw after it. Non-finite values are null; the
  timings count from this call, so they restart on a resume. A fresh run
  starts the file over; a resumed one keeps the lines up to the step it
  resumes from and appends. Each line is one append, so a reader never sees
  half of one, and a failure to write warns once and never stops the run.
  Neither this nor `show_progress` changes the chain. `run_job` sets it to
  `progress.jsonl` in `output_dir` unless the job gives one (`null` turns it
  off).
"""
@checkpoint_signals function sample_pt_emcee(
    target::NereusTarget,
    data::Data;
    n_temps::Int = 16,
    n_walkers::Int = 100,
    n_steps::Int = 3000,
    n_burnin::Int = 2000,
    betas::Union{Nothing,AbstractVector} = nothing,
    beta_min::Real = 1e-4,
    stretch_a::Real = 2.0,
    de_move::Real = DE_MOVE_DEFAULT,
    init = nothing,
    init_strategy::Symbol = :prior,
    map_init = nothing,
    map_fixed = nothing,
    map_scatter_scale::Real = 1.0,
    pf_n_runs::Int = 2,
    seed::Int = 1,
    thin::Int = 1,
    show_progress::Bool = true,
    diag_every::Int = 0,
    convergence_stop::Bool = false,
    science_params::Union{Nothing,Vector{String}} = nothing,
    rhat_threshold::Real = 1.01,
    tail_ess_threshold::Real = 1000,
    n_converged_checks::Int = 3,
    min_steps::Int = 0,
    max_seconds::Real = Inf,
    max_evals::Real = Inf,
    stop_file::Union{Nothing,AbstractString} = nothing,
    adapt_ladder::Union{Nothing,Bool} = nothing,
    ladder_adapt_window::Int = 50,
    ladder_adapt_ν0::Real = 10.0,
    ladder_adapt_K::Real = 1.0,
    ladder_adapt_method::Symbol = :barrier,
    laplace_switch_tol::Real = 50.0,
    swap_min::Real = 0.05,
    bridge_headline::Bool = true,
    bridge_n::Int = 20_000,
    bridge_proposal::Union{Symbol,AbstractString} = :student,
    bridge_warn_tol::Real = 20.0,
    evidence_postfit::Bool = false,
    untemper_transit::Bool = false,
    stray_reset::Bool = true,
    stray_dlnp::Real = 20.0,
    stray_every::Int = 100,
    prune_stranded::Bool = true,
    extend_burnin::Bool = false,
    max_burnin::Union{Nothing,Real} = nothing,
    trim_burnin::Bool = false,
    node_flip::Real = 0.1,
    circular_wrap::Real = 0.1,
    circular_wrap_sigma::Real = 0.3,
    informed_init::Bool = false,
    transit_init::Bool = false,
    period_jump_prob::Real = 0.0,
    burnin_hold = nothing,
    burnin_hold_frac::Real = 0.5,
    checkpoint::Union{Nothing,AbstractString,Symbol} = nothing,
    checkpoint_interval::Real = 900.0,
    resume::Bool = false,
    progress_log::Union{Nothing,AbstractString,Symbol} = nothing,
)
    init = _prepare_init(init, target; seed, matrix = true)
    _check_burnin("pt_emcee", n_steps, n_burnin; thin, checkpoint)
    isfinite(stray_dlnp) && stray_dlnp > 0 || throw(ArgumentError(
        "stray_dlnp must be finite and positive"))
    stray_every > 0 || throw(ArgumentError("stray_every must be positive"))
    bridge_proposal = Symbol(bridge_proposal)
    bridge_proposal in (:student, :gaussian) || throw(ArgumentError(
        "bridge_proposal must be :student or :gaussian; got :$bridge_proposal"))
    # JSON delivers floats-as-Int and arrays-as-JSON3.Array; normalize.
    stretch_a       = Float64(stretch_a)
    # The DE share (src/samplers/de_move.jl).
    p_de            = _de_check(de_move)
    node_flip       = Float64(node_flip)
    0 <= node_flip <= 1 || throw(ArgumentError(
        "node_flip is a probability; got $node_flip"))
    # The circular wrap (src/samplers/circular_wrap.jl).
    circular_wrap       = Float64(circular_wrap)
    0 <= circular_wrap <= 1 || throw(ArgumentError(
        "circular_wrap is a probability; got $circular_wrap"))
    circular_wrap_sigma = Float64(circular_wrap_sigma)
    circular_wrap_sigma > 0 || throw(ArgumentError(
        "circular_wrap_sigma must be positive; got $circular_wrap_sigma"))
    # Informed starts and the period jump (src/samplers/period_jump.jl).
    p_pj = _period_jump_check(period_jump_prob)
    informed_init && (init !== nothing || init_strategy !== :prior) && throw(ArgumentError(
        "informed_init places the walkers itself; it needs init = nothing and " *
        "init_strategy = :prior"))
    # Any other Symbol used to fall through to the prior draw without a word:
    # `init_strategy = "map"` from Python ran exactly the `:prior` fit.
    init_strategy in (:prior, :pathfinder, :map_scatter) || throw(ArgumentError(
        "init_strategy must be :prior (default), :pathfinder or :map_scatter; " *
        "got :$init_strategy"))
    isfinite(map_scatter_scale) && map_scatter_scale > 0 || throw(ArgumentError(
        "map_scatter_scale must be finite and positive"))
    (map_init !== nothing || map_fixed !== nothing) &&
        (init !== nothing || init_strategy !== :map_scatter) && throw(ArgumentError(
            "map_init and map_fixed require init_strategy = :map_scatter and init = nothing"))
    ladder_adapt_ν0 = Float64(ladder_adapt_ν0)
    ladder_adapt_K  = Float64(ladder_adapt_K)
    ladder_adapt_method in _LADDER_ADAPT_METHODS || throw(ArgumentError(
        "sample_pt_emcee: ladder_adapt_method must be one of $(_LADDER_ADAPT_METHODS)"))
    ck_path = checkpoint === nothing ? nothing : String(checkpoint)
    resume && ck_path === nothing && throw(ArgumentError(
        "resume = true needs `checkpoint`, the state file to continue from"))
    plog = progress_log === nothing ? nothing : String(progress_log)
    plog_warned = Ref(false)
    # UNTEMPERED TRANSIT: hold the transit term in the reference measure so the
    # ladder only has to bridge the RV likelihood. The 16k-point transit dominates
    # σ(logL) — hence Δβ·σ — while carrying no information that differs between
    # rungs, so tempering it costs swap acceptance and buys nothing. β=1 is still
    # the exact joint posterior; nothing is frozen or pre-fit.
    if untemper_transit
        if isempty(data.t_phot)
            @warn "untemper_transit=true but no photometry present — no effect."
        else
            @info "untemper_transit: π_β ∝ prior·L_transit·L_RV^β (transit at full " *
                  "strength in every rung; β=1 unchanged). NOTE: thermodynamic-" *
                  "integration logZ is now RELATIVE to the transit-conditioned " *
                  "reference — add the transit-only evidence for absolute logZ."
        end
    end
    # Adapt the ladder Nereus builds; an explicit `betas` is the caller's ladder.
    adapt_ladder = something(adapt_ladder, betas === nothing)
    betas = betas === nothing ? nothing : collect(Float64, betas)
    params = target.params
    layout = params.layout
    n_dim = length(layout.unfrozen_idx)
    unfrozen_idx = layout.unfrozen_idx

    # Convergence-diagnostic setup. Science params (the gating set) default to
    # the planet block (`*_k<n>`) plus rho_s; everything else (jitter, gammas,
    # offsets, GP/AD noise params, LD) is monitored but non-gating. Live
    # readout cadence: every `diag_cadence` steps (during burn-in, over a
    # rolling window; see `burn_ring` below).
    _sci_names = science_params === nothing ?
        String[nm for nm in layout.unfrozen_names if occursin(r"_k\d+$", nm) || nm == "rho_s"] :
        science_params
    science_cols = Int[i for (i, nm) in enumerate(layout.unfrozen_names) if nm in _sci_names]
    isempty(science_cols) && (science_cols = collect(1:n_dim))   # fallback: gate on all
    sci_names = layout.unfrozen_names[science_cols]   # for the readout
    diag_cadence = diag_every > 0 ? diag_every : max(200, n_steps ÷ 40)
    # Walkers live in BOUNDED space — no transform used in the move
    # loop. The transform is irrelevant for pt_emcee: M-H acceptance
    # only cares about target density ratios in whatever space the
    # walkers live, and bounded space gives clean auto-reject behavior
    # via log_prior(theta) = -Inf outside support.
    #
    # Bounded, but on the scale each prior is flat on: a LogUniform or
    # ModJeffreys parameter moves as y = log(x + s) (`log_scale_shift`). The
    # Jacobian |dx/dy| = x + s cancels the prior's 1/(x + s) exactly, so inside
    # the box the prior is as flat as a Uniform's and the box is still a hard
    # wall -- none of the soft-wall gradient the logit transform had. What it
    # buys: a log-uniform period prior over 0.1-3000 d scatters walkers over
    # 4.5 decades, and a linear stretch between walkers at 12 d and 1500 d
    # throws the short one out to hundreds of days. On an easy 12.3 d RV target
    # the cold rung had not found the period by the end of the default burn-in.
    # `logπ_arr` holds the prior density on this scale (log p(x) + Σ y_j over
    # the log dimensions); draws and :lp are mapped back to x when recorded.
    #
    # Full-circle and polar angles are the exception: re-charted during
    # burn-in by `_pt_ensemble_recut!`, on `_pt_recut_due`'s schedule. `seam`
    # (both kinds) and `circ` (full-circle, which the pruning measures on the
    # circle) are computed once; `recut_moved` collects the final windows for
    # the single end-of-run report.
    circ        = circular_indices(params)
    seam        = seam_indices(params)
    recut_moved = Dict{String,NTuple{2,Float64}}()
    # Cyclic inclinations: also folded to [0, π] on the same schedule.
    cinc        = cyclic_inclination_indices(params)
    # The move scale per dimension (see above), and the pruning tally per rung.
    flat_shift = Union{Nothing,Float64}[log_scale_shift(ps)
                                        for ps in layout.unfrozen_priors]
    pruned = zeros(Int, n_temps)
    stray_resets = 0
    # Astrometry-only planets get the (Ω, ω) → (Ω + π, ω + π) move
    # (src/samplers/node_flip.jl); empty, and never drawn for, anything else.
    flips = node_flip > 0 ? node_flips(params, data; flat_shift) : NodeFlip[]
    # Full-circle angles get the wrap around the circle, which crosses the seam
    # the burn-in re-cuts leave fixed for the recorded run
    # (src/samplers/circular_wrap.jl); empty when off or when there are none.
    cw_dims = circular_wrap > 0 ? circular_wraps(params; flat_shift) : Int[]
    # The period jump's planets (src/samplers/period_jump.jl); `nothing` when off.
    pj_plan = p_pj > 0 ? period_jump_plan(params, data) : nothing
    if pj_plan !== nothing && isempty(pj_plan.planets)
        @warn "pt_emcee: period_jump_prob = $p_pj but no planet can take the jump " *
              "(it needs a sampled period, an RV amplitude and RV data, and not the " *
              ":a_driven parametrization); it is off."
        pj_plan = nothing
    end
    # Coordinates held early in burn-in (src/samplers/burnin_hold.jl). While
    # held, `held_x` pins them in `eval_bounded!` at their exact value: on the
    # flat scale exp(log(x + s)) - s need not round back to x, and a jitter
    # held at 0 must take the unjittered path. Emptied at the release.
    hold = _burnin_hold(params, burnin_hold, burnin_hold_frac, n_burnin;
                        forbid = vcat(reduce(vcat, (vcat(f.shift, f.negate) for f in flips);
                                             init = Int[]), cw_dims,
                                      pj_plan === nothing ? Int[] : _period_jump_dims(pj_plan)))
    held_x = Tuple{Int,Float64}[(unfrozen_idx[j], v) for (j, v) in zip(hold.dims, hold.values)]
    held_y = Float64[flat_shift[j] === nothing ? v : log(v + flat_shift[j])
                     for (j, v) in zip(hold.dims, hold.values)]
    held_lp = _burnin_hold_logπ(hold, params; flat_shift)
    hold_med = Ref(NaN)                 # the β = 1 median log L at the last pass

    # Goodman-Weare: each half ≥ n_dim+1 walkers, total even.
    # One assignment: the half-step closures capture it, and a variable
    # assigned twice is boxed there, so every walker's partner range was
    # typed Any.
    n_walkers_eff = let nw = max(n_walkers, 2 * n_dim + 2)
        nw + isodd(nw)
    end
    init isa AbstractMatrix && size(init, 1) != n_walkers_eff && throw(ArgumentError(
        "init matrix has $(size(init, 1)) walkers; expected $n_walkers_eff walkers"))
    # The pruning's record of its last pass (`_pt_prune_stranded!`).
    prune_mem = PruneMemory(n_temps, n_walkers_eff, n_dim)

    # Geometric ladder across [beta_min, 1], matching sample_transdim_pt_emcee.
    #
    # This used to be hardcoded (1/sqrt(5))^i with no beta_min, which puts the
    # hottest rung at 5^(-(n_temps-1)/2) — 0.04 at the default 5 temps. TI and
    # TI+ integrate <logL> only over [beta_min, 1] and ss_plus telescopes
    # Z(beta_min)->Z(1); before the cumulant correction the [0, beta_min] head was
    # silently dropped. Measured on the HD 18599 joint fit it is worth ~715 in ln Z
    # between 5 and 10 rungs — an evidence error far larger than any model
    # comparison it would be used for.
    #
    # sample_transdim_pt_emcee already took beta_min and built the ladder this
    # way; the fixed-dim sampler did not even accept the argument, so the two
    # returned incomparable evidences for the same problem.
    βs = betas === nothing ?
         Float64[Float64(beta_min)^(i / max(1, n_temps - 1)) for i in 0:(n_temps - 1)] :
         copy(betas)
    length(βs) == n_temps || throw(ArgumentError(
        "Provided `betas` has length $(length(βs)), expected $n_temps"))

    # --- Checkpoint / resume (src/checkpoint.jl) ------------------------
    # The fingerprint takes the ladder as built, before any adaptation. On resume
    # the saved state replaces initialisation below and is put back just before
    # the main loop, which then carries on from step `step0 + 1`.
    # `de_move` enters only when non-zero: a checkpoint written before the move
    # existed ran the stretch-only kernel, which is `de_move = 0`.
    ck_fp = run_fingerprint(params, data; n_temps, n_walkers = n_walkers_eff,
        n_burnin, thin, seed, stretch_a, ladder = copy(βs), adapt_ladder,
        ladder_adapt_window, ladder_adapt_ν0, ladder_adapt_K, untemper_transit,
        # the window-summed update replaced the last-step one: an adapted run's
        # checkpoint from before it ran another kernel
        (adapt_ladder ? (; ladder_adapt_method = String(ladder_adapt_method)) : (;))...,
        prune_stranded, node_flip, _burnin_hold_fp(hold, params)...,
        (stray_reset ? (; stray_reset = true, stray_dlnp = Float64(stray_dlnp), stray_every) : (;))...,
        _de_fp(p_de)..., _period_jump_fp(pj_plan === nothing ? 0.0 : p_pj)...,
        _circular_wrap_fp(cw_dims, circular_wrap, circular_wrap_sigma)...)
    ck = resume ? read_checkpoint(ck_path, "pt_emcee", ck_fp;
        cold_capacity = _pt_cold_capacity(n_steps, n_burnin, thin, n_walkers_eff)) : nothing
    step0 = ck === nothing ? 0 : ck.step::Int
    step0 <= n_steps || throw(ArgumentError(
        "the checkpoint is at step $step0; n_steps = $n_steps would end before it"))

    # --- Per-slot mutable state -----------------------------------------
    # Keyed by CHUNK, never by `Threads.threadid()`: the id spans every
    # threadpool while `Threads.nthreads()` counts only the default one, so
    # `thread_theta[threadid()]` overran this vector on stock Julia >= 1.12
    # (see src/threading.jl).
    n_slots = _nthread_chunks()
    thread_theta    = [Theta{Float64}(params) for _ in 1:n_slots]
    # Per-slot PTWorkspace → ws-aware likelihood: no per-call Vector allocs
    # (the ~27.7 MB/eval GC thrash on data-rich fits) + per-planet flux cache +
    # total phot-ll cache. pt_emcee is the workhorse recoverer, so this speeds up
    # the whole fixed-dim menu. One ws per slot, indexed by the chunk index.
    thread_ws       = [PTWorkspace(params, params.config.max_kplanet,
                                   length(params.config.noise_models);
                                   n_obs = length(data.t_rv), n_phot = length(data.t_phot))
                       for _ in 1:n_slots]
    thread_xb       = [Vector{Float64}(undef, n_dim) for _ in 1:n_slots]
    thread_proposal = [Vector{Float64}(undef, n_dim) for _ in 1:n_slots]
    rng_master      = MersenneTwister(seed)

    # Evaluate (log_prior_bounded, log_like) at a BOUNDED-space point
    # `x` using the slot's own Theta. Returns (-Inf, -Inf) if x is
    # outside the prior support — caller treats this as an automatic
    # M-H reject. log_like includes external priors (eccentricity,
    # rho_s) per Nereus convention, so these get tempered too —
    # matches the in-house PT path's convention.
    @inline function eval_bounded!(y::AbstractVector{Float64}, slot::Int)
        theta = thread_theta[slot]
        wb = thread_ws[slot]
        log_jac = 0.0
        @inbounds for (j, idx) in enumerate(unfrozen_idx)
            s = flat_shift[j]
            if s === nothing
                theta.values[idx] = y[j]
            else
                theta.values[idx] = exp(y[j]) - s
                log_jac += y[j]
            end
        end
        @inbounds for (idx, v) in held_x
            theta.values[idx] = v
        end
        lp = log_prior(theta) + log_jac
        isfinite(lp) || return (-Inf, -Inf)
        # The residual maps (Doppler tomography) are data: tempered with the RV.
        ll_rv = rv_log_likelihood(theta, data, wb) + tomogram_log_likelihood(theta, data, wb)
        ll_tr = transit_log_likelihood(theta, data, wb)
        # UNTEMPERED TRANSIT (see `untemper_transit`): π_β ∝ prior·L_transit·L_RV^β.
        # Folding the transit into `lp` makes the within-chain acceptance
        # (β·Δll + Δlp), the swap ratio (Δβ·Δll) and the TI accumulator over `ll`
        # all consistent with the sampled targets by construction. Patching the
        # swap ratio alone would break detailed balance.
        return untemper_transit ? (lp + ll_tr, ll_rv) : (lp, ll_rv + ll_tr)
    end

    # --- Pathfinder warm-start (recommended for ensemble PT) ----------
    # Walkers initialized broadly across a high-d posterior cannot
    # bootstrap a coherent stretch ensemble — acceptance collapses.
    # Pathfinder gives us a multivariate-normal posterior approximation
    # at one or more L-BFGS basins; draws from this mixture are already
    # concentrated near plausible modes. Each walker gets a fresh draw.
    # Pre-built init draws for :pathfinder and :map_scatter strategies.
    # `:prior` builds draws per-walker inside the parallel loop below.
    pf_draws = if ck === nothing && init === nothing && init_strategy === :pathfinder
        n_pf_draws = n_temps * n_walkers_eff
        try
            pf = pathfinder_init(target;
                                  n_runs  = pf_n_runs,
                                  n_draws = n_pf_draws,
                                  seed    = seed,
                                  quiet   = true)
            avail = size(pf.draws, 2)
            avail > 0 ? pf.draws : nothing
        catch e
            @warn "Pathfinder warm-start failed; falling back to prior draws" exception=(e, catch_backtrace())
            nothing
        end
    elseif ck === nothing && init === nothing && init_strategy === :map_scatter
        # MAP point in BOUNDED space + per-parameter scatter sized to
        # 1% of the prior range, linearized about the MAP for log-scale
        # priors, times map_scatter_scale. This keeps walkers in a tight cluster
        # around the MAP — stretch moves between near-neighbors stay
        # in-box, acceptance is high.
        x_map = _pt_map_center(target; map_init, map_fixed, pf_n_runs, seed)
        scatter_per_dim = Vector{Float64}(undef, n_dim)
        @inbounds for j in 1:n_dim
            ps = layout.unfrozen_priors[j]
            shift = log_scale_shift(ps)
            if shift !== nothing && isfinite(ps.lo) && isfinite(ps.hi)
                # A linear fraction of rho_circ's many-decade prior would
                # throw every draw out of physical support. Linearize the
                # log-span at the MAP to retain a small Gaussian ball in x.
                scatter_per_dim[j] = 0.01 * (x_map[j] + shift) *
                    (log(ps.hi + shift) - log(ps.lo + shift))
            elseif isfinite(ps.lo) && isfinite(ps.hi)
                scatter_per_dim[j] = 0.01 * (ps.hi - ps.lo)
            else
                scatter_per_dim[j] = max(0.01 * abs(x_map[j]), 1e-4)
            end
        end
        scatter_per_dim .*= map_scatter_scale
        # MAP center and widths. Each walker draws afresh on every support
        # retry below, from its own deterministically seeded stream.
        hcat(x_map, scatter_per_dim)
    else
        nothing
    end

    # --- Initialize walkers in BOUNDED space (threaded) --------------
    # Default `:prior` strategy draws each walker independently from
    # the prior — matches astroEMPEROR. Pathfinder/MAP strategies are
    # available but `:prior` is the most robust on multimodal / high-d
    # targets (see earlier collapse failure modes with concentrated
    # init).
    state    = Array{Float64,3}(undef, n_temps, n_walkers_eff, n_dim)
    logL_arr = fill(-Inf, n_temps, n_walkers_eff)
    logπ_arr = fill(-Inf, n_temps, n_walkers_eff)
    # A caller's `init` is written in the user's window; a target reused after
    # a fit carries moved circular windows, where Mo = 6.2 can sit outside
    # [-3.05, 3.23) and fail every retry below. Relabel a copy into them.
    x_init = if init isa AbstractMatrix
        points = copy(init)
        for w in axes(points, 1)
            circular_relabel_point!(view(points, w, :), params)
        end
        points
    else
        init === nothing ? nothing : circular_relabel_point!(copy(init), params)
    end
    init_seeds = rand(rng_master, UInt64, n_temps * n_walkers_eff)
    # Informed starts (`informed_init`, src/samplers/period_jump.jl): the
    # setups each walker's planets are drawn from, built once from the data.
    init_plan = informed_init && ck === nothing ? informed_init_plan(params, data) : nothing
    if init_plan !== nothing && all(S -> S === nothing, init_plan.setups)
        @warn "pt_emcee: informed_init found no residual-periodogram peak for any " *
              "planet (it needs a sampled period, an RV amplitude and RV data, and " *
              "not the :a_driven parametrization); walkers start from the prior."
        init_plan = nothing
    end
    # Transit-informed starts (`transit_init`, src/samplers/transit_init.jl).
    tinit_plan = transit_init && ck === nothing && init === nothing &&
                 init_strategy === :prior ? transit_init_plan(target.params, data) : nothing
    tinit_plan !== nothing && isempty(tinit_plan) && (tinit_plan = nothing)
    # Buffers are keyed by CHUNK, never by `Threads.threadid()` (see
    # src/threading.jl); `:static` keeps the 1:1 chunk-to-thread mapping, but
    # the buffers no longer depend on it.
    # On resume no walker is drawn: the loop gets no chunks, and the saved
    # walkers and rng_master (whose draw of `init_seeds` above is undone by the
    # restore) are put back before the main loop.
    init_chunks = _chunk_ranges(ck === nothing ? n_temps * n_walkers_eff : 0, n_slots)
    _sigint_deferred() do   # an interrupt lands after the threads, not inside @threads' wait
    Threads.@threads :static for slot in 1:length(init_chunks)
        for task_idx in init_chunks[slot]
            t = (task_idx - 1) ÷ n_walkers_eff + 1
            w = (task_idx - 1) % n_walkers_eff + 1
            rng = MersenneTwister(init_seeds[task_idx])
            for _ in 1:200
                if pf_draws !== nothing
                    col = mod1(task_idx, size(pf_draws, 2))
                    if init_strategy === :pathfinder
                        # Pathfinder draws are in unconstrained space.
                        y_uc = Vector{Float64}(undef, n_dim)
                        @inbounds for d in 1:n_dim
                            y_uc[d] = pf_draws[d, col] + 1e-4 * randn(rng)
                        end
                        x_b = target.transform === nothing ? y_uc :
                              transform_inverse(y_uc, target.transform)
                        @inbounds for d in 1:n_dim
                            state[t, w, d] = x_b[d]
                        end
                    else
                        # :map_scatter — fresh bounded-space Gaussian ball.
                        @inbounds for d in 1:n_dim
                            state[t, w, d] = pf_draws[d, 1] + pf_draws[d, 2] * randn(rng)
                        end
                        circular_relabel_point!(view(state, t, w, :), params)
                    end
                elseif x_init !== nothing
                    @inbounds for d in 1:n_dim
                        center = x_init isa AbstractMatrix ? x_init[w, d] : x_init[d]
                        state[t, w, d] = center + 1e-3 * randn(rng)
                    end
                else
                    x_b = _draw_from_prior(target, rng; transit_jitter_start = true)
                    if init_plan !== nothing
                        # The planets from their residual periodograms.
                        th = thread_theta[slot]
                        @inbounds for (d, idx) in enumerate(unfrozen_idx)
                            th.values[idx] = x_b[d]
                        end
                        _informed_init_draw!(th, init_plan, data, rng)
                        @inbounds for (d, idx) in enumerate(unfrozen_idx)
                            x_b[d] = th.values[idx]
                        end
                    end
                    tinit_plan === nothing ||
                        _transit_init_draw!(x_b, tinit_plan, target.params.layout.unfrozen_priors, rng)
                    @inbounds for d in 1:n_dim
                        state[t, w, d] = x_b[d]
                    end
                end
                # Every branch above fills x; walkers move on the flat scale.
                @inbounds for d in 1:n_dim
                    s = flat_shift[d]
                    s === nothing && continue
                    x = state[t, w, d]
                    state[t, w, d] = x + s > 0 ? log(x + s) : -Inf
                end
                # Every walker of every rung starts at the held value.
                @inbounds for (d, yv) in zip(hold.dims, held_y)
                    state[t, w, d] = yv
                end
                lp, ll = eval_bounded!(@view(state[t, w, :]), slot)
                if isfinite(lp) && isfinite(ll)
                    logπ_arr[t, w] = lp
                    logL_arr[t, w] = ll
                    break
                end
            end
        end
    end
    end   # _sigint_deferred
    if ck === nothing && params.config.stability === :mardling_aarseth &&
       !(all(isfinite, logπ_arr) && all(isfinite, logL_arr))
        throw(ArgumentError("mardling_aarseth: could not initialize finite stable PT walkers; " *
                            "check the prior support or provide a stable init."))
    end
    # Started walkers that sit on a circular seam (transit_init puts every walker
    # at one transit phase, and a phase at ±π is where a reference epoch half a
    # period from a transit puts it) are re-charted before the first step: the
    # first pruning pass otherwise measures that cluster as spanning the window
    # and seeds walkers between its two halves, off the transit, 750 in ln p
    # below it on the test light curve. A no-op for prior starts, whose
    # angles fill the circle (circular_cut keeps a seam unless an arc is
    # clearly emptier).
    if ck === nothing && tinit_plan !== nothing && !isempty(seam)
        _pt_ensemble_recut!(state, params, seam, (target.transform,), recut_moved)
    end

    # --- Sample storage (β=1, post-burnin, thinned; bounded space) ---
    n_keep_per_walker = max(0, cld(n_steps - n_burnin, thin))
    n_keep_total      = n_keep_per_walker * n_walkers_eff
    samples = _pt_cold_buffer(ck === nothing ? nothing : ck.samples,
                              max(n_keep_total, 1), n_dim)::Matrix{Float64}
    lp_samples = _pt_cold_buffer(ck === nothing ? nothing : ck.lp_samples,
                                 max(n_keep_total, 1))::Vector{Float64}
    keep_idx = 0

    # reddemcee TI+/SS+/H+ accumulators (one per pair of adjacent
    # temperatures; cf evidence.jl). We feed the FULL ensemble of
    # walkers at each (β_k, β_{k+1}) pair every post-burnin step.
    evidence_acc = EvidenceAccumulator(length(βs); keep_blocks = false)
    # Threshold round for evidence accumulation matches reddemcee:
    # start streaming once burn-in is past so the leading transient
    # doesn't bias <logL>_β.
    # The same sums in blocks of recorded steps, for the evidence of the steps a
    # burn-in trim keeps (`trim_burnin`, src/samplers/burnin_trim.jl).
    ev_blocks = DiskEvidenceBlocks(thin; checkpoint = ck_path)

    accept_within  = zeros(Float64, n_temps)
    propose_within = zeros(Int, n_temps)
    accept_swap    = zeros(Float64, n_temps - 1)
    propose_swap   = zeros(Int, n_temps - 1)
    # The same, counted over the kept draws only (steps after burn-in). The
    # ladder they report on is the one the draws were taken with; the counts
    # above include burn-in, an adapted ladder's earlier rungs among them.
    accept_swap_s  = zeros(Float64, n_temps - 1)
    propose_swap_s = zeros(Int, n_temps - 1)
    lad_acc  = zeros(Int, n_temps - 1)   # swap counts since the last ladder update
    lad_prop = zeros(Int, n_temps - 1)
    # The DE move's own tally per rung (`de_move`); the two above count the
    # stretch move alone, as they always have.
    de_proposed    = zeros(Int, n_temps)
    de_accepted    = zeros(Int, n_temps)
    de_prop_temp   = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    de_acc_temp    = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    # ε's scale along each coordinate, per rung: the spread of the half the
    # partners come from, refreshed before each half-step (src/samplers/de_move.jl).
    de_scale       = zeros(n_temps, n_dim)
    is_held_dim    = falses(n_dim)
    is_held_dim[hold.dims] .= true
    no_held_dim    = falses(n_dim)
    # Ladder history (src/samplers/ladder_history.jl): the ladder, the swap
    # acceptance and the swap mean distance at every step, where the two
    # counters above only keep the run totals.
    β_hist    = DiskHistoryMatrix(n_steps, n_temps; checkpoint = ck_path)
    swap_hist = DiskHistoryMatrix(n_steps, n_temps - 1; checkpoint = ck_path)
    smd_hist  = DiskHistoryMatrix(n_steps, n_temps - 1; checkpoint = ck_path)
    smd_scale = _swap_distance_scale(layout.unfrozen_priors, flat_shift)
    n_done    = 0
    n_evals_atomic = Threads.Atomic{Int}(n_temps * n_walkers_eff)
    accept_temp    = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    propose_temp   = [Threads.Atomic{Int}(0) for _ in 1:n_temps]

    half = n_walkers_eff ÷ 2
    n_active_per_temp = half
    tasks_h1 = Vector{Tuple{Int,Int}}(undef, n_temps * n_active_per_temp)
    tasks_h2 = Vector{Tuple{Int,Int}}(undef, n_temps * n_active_per_temp)
    let i1 = 0, i2 = 0
        for t in 1:n_temps
            for w in 1:half;                  i1 += 1; tasks_h1[i1] = (t, w); end
            for w in (half + 1):n_walkers_eff; i2 += 1; tasks_h2[i2] = (t, w); end
        end
    end
    # Chunk ranges for the half-step loops below, computed once since
    # `tasks_h1`/`tasks_h2` are fixed for the whole run (not a per-step
    # allocation). Keyed by CHUNK, never by `Threads.threadid()` — same
    # reasoning as the init loop above (see src/threading.jl).
    chunks_h1 = _chunk_ranges(length(tasks_h1), n_slots)
    chunks_h2 = _chunk_ranges(length(tasks_h2), n_slots)
    # The half-step uses the chunk count only, for its number of slots; the
    # walkers themselves are handed out through this counter.
    next_task = Threads.Atomic{Int}(1)

    # One RNG per WALKER SLOT, not per thread. Task->thread assignment
    # changes with `-t`, so drawing from a per-thread stream makes the
    # chain depend on the thread count at fixed seed (measured: K differs
    # in the 4th decimal between -t 2 and -t 4). Keying the stream on
    # task_idx makes a run bit-identical across thread counts. A stretch
    # update consumes three draws (partner, stretch u, accept), a DE update
    # its own fixed sequence, and the choice between them one more (none at
    # `de_move` = 0); all from the walker's stream, so reusing the object
    # across sweeps stays deterministic.
    rngs_h1 = [MersenneTwister(_walker_seed(seed, 1, i)) for i in 1:length(tasks_h1)]
    rngs_h2 = [MersenneTwister(_walker_seed(seed, 2, i)) for i in 1:length(tasks_h2)]
    # Node flip: one stream per (rung, walker), same reasoning. Built only when
    # a planet has the move, so every other fit draws exactly what it did.
    rngs_flip = isempty(flips) ? MersenneTwister[] :
        [MersenneTwister(_walker_seed(seed, 5, i)) for i in 1:(n_temps * n_walkers_eff)]
    flip_prop_temp = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    flip_acc_temp  = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    flip_proposed  = zeros(Int, n_temps)
    flip_accepted  = zeros(Int, n_temps)
    flip_eval(buf, t, w, slot) = eval_bounded!(buf, slot)
    # Circular wrap: one stream per (rung, walker), built only when on, so a fit
    # without full-circle angles draws exactly what it did.
    rngs_cw = isempty(cw_dims) ? MersenneTwister[] :
        [MersenneTwister(_walker_seed(seed, 7, i)) for i in 1:(n_temps * n_walkers_eff)]
    cw_prop_temp = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    cw_acc_temp  = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    cw_proposed  = zeros(Int, n_temps)
    cw_accepted  = zeros(Int, n_temps)
    # Period jump (`period_jump_prob`): one stream per (rung, walker), a scratch
    # Theta per chunk slot for the proposal, and the setups' reference state.
    # Built only when on, so every other fit draws exactly what it did.
    rngs_pj = pj_plan === nothing ? MersenneTwister[] :
        [MersenneTwister(_walker_seed(seed, 6, i)) for i in 1:(n_temps * n_walkers_eff)]
    pj_thetas = pj_plan === nothing ? Theta{Float64}[] :
        [Theta{Float64}(params) for _ in 1:n_slots]
    pj_ref = Theta{Float64}(params)
    pj_prop_temp = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    pj_acc_temp  = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    pj_proposed  = zeros(Int, n_temps)
    pj_accepted  = zeros(Int, n_temps)
    # The pruning's own evaluations (`_pt_prune_stranded!`), counted.
    prune_eval(y) = (Threads.atomic_add!(n_evals_atomic, 1); eval_bounded!(y, 1))

    function do_half_step!(tasks::Vector{Tuple{Int,Int}}, active_half::Symbol)
        partner_lo = active_half === :h1 ? half + 1 : 1
        partner_hi = active_half === :h1 ? n_walkers_eff : half
        task_rngs  = active_half === :h1 ? rngs_h1 : rngs_h2
        chunks     = active_half === :h1 ? chunks_h1 : chunks_h2
        # Every thread has a slot of walkers: the likelihood's own threaded
        # loops would only queue tasks behind the other slots (src/threading.jl).
        fills_threads = length(chunks) >= Threads.nthreads()
        n_tasks = length(tasks)
        next_task[] = 1
        # The dimensions the stretch scales: a held coordinate is shared by the
        # whole ensemble, so the move leaves it and the Jacobian is z^(m - 1).
        n_move = n_dim - length(held_x)
        held_dims = isempty(held_x) ? no_held_dim : is_held_dim
        p_de > 0 && _de_spread!(de_scale, state, partner_lo, partner_hi)
        _sigint_deferred() do   # an interrupt lands after the threads, not inside @threads' wait
        Threads.@threads :static for slot in 1:length(chunks)
            fills_threads && _serial_inner_loops!()
            # Each slot takes the next walker as it frees up, not a fixed block:
            # `tasks` runs cold to hot and a walker's cost differs between rungs,
            # so fixed blocks left threads idle at the end of every half-step
            # (NGTS-33, 90 threads: threads 1-12 0.9 busy, the last 50 0.45). The
            # chain stays bit-identical: a walker's draws come from its own RNG,
            # and it reads only the other half, which no task writes this pass.
            while true
                task_idx = Threads.atomic_add!(next_task, 1)
                task_idx > n_tasks && break
                t, w = tasks[task_idx]
                β = βs[t]
                trng = task_rngs[task_idx]
                buf  = thread_proposal[slot]

                if _de_chosen(trng, p_de)
                    # Differential evolution (src/samplers/de_move.jl): on the
                    # same flat-scale, charted coordinates as the stretch, and
                    # leaving the held ones as it does. Symmetric given the
                    # other half: no Jacobian.
                    j, k = _de_pair(trng, partner_lo, partner_hi)
                    γ = _de_gamma(trng, _de_gamma0(n_move))
                    _de_fill!(buf, state, t, w, j, k, γ, de_scale, held_dims, trng)
                    lp_prop, ll_prop = eval_bounded!(buf, slot)
                    log_ratio = β * (ll_prop - logL_arr[t, w]) +
                                (lp_prop - logπ_arr[t, w])
                    Threads.atomic_add!(de_prop_temp[t], 1)
                    if log(rand(trng)) < log_ratio
                        @inbounds for d in 1:n_dim
                            state[t, w, d] = buf[d]
                        end
                        logπ_arr[t, w] = lp_prop
                        logL_arr[t, w] = ll_prop
                        Threads.atomic_add!(de_acc_temp[t], 1)
                    end
                    continue
                end

                w_partner = rand(trng, partner_lo:partner_hi)
                u = rand(trng)
                z = ((stretch_a - 1) * u + 1)^2 / stretch_a

                @inbounds for d in 1:n_dim
                    buf[d] = state[t, w_partner, d] +
                             z * (state[t, w, d] - state[t, w_partner, d])
                end

                lp_prop, ll_prop = eval_bounded!(buf, slot)
                log_ratio = (n_move - 1) * log(z) +
                            β * (ll_prop - logL_arr[t, w]) +
                            (lp_prop - logπ_arr[t, w])
                Threads.atomic_add!(propose_temp[t], 1)
                if log(rand(trng)) < log_ratio
                    @inbounds for d in 1:n_dim
                        state[t, w, d] = buf[d]
                    end
                    logπ_arr[t, w] = lp_prop
                    logL_arr[t, w] = ll_prop
                    Threads.atomic_add!(accept_temp[t], 1)
                end
            end
        end
        end   # _sigint_deferred
        Threads.atomic_add!(n_evals_atomic, length(tasks))
    end

    # The end of `burnin_hold` (src/samplers/burnin_hold.jl): every walker of
    # every rung draws its held coordinates from their priors and is evaluated
    # there. A walker none of 100 draws gives a finite density for keeps the
    # held value. Threaded like the init; each walker's stream is seeded from
    # rng_master, so the run does not depend on the thread count. The prune's
    # climbing record restarts: the release moves every rung's log L at once.
    function release_hold!()
        empty!(held_x)
        n_tot = n_temps * n_walkers_eff
        rel_seeds = rand(rng_master, UInt64, n_tot)
        rel_chunks = _chunk_ranges(n_tot, n_slots)
        _sigint_deferred() do   # an interrupt lands after the threads, not inside @threads' wait
        Threads.@threads :static for slot in 1:length(rel_chunks)
            buf = thread_proposal[slot]
            for task_idx in rel_chunks[slot]
                t = (task_idx - 1) ÷ n_walkers_eff + 1
                w = (task_idx - 1) % n_walkers_eff + 1
                rng = MersenneTwister(rel_seeds[task_idx])
                for _ in 1:100
                    @inbounds for d in 1:n_dim
                        buf[d] = state[t, w, d]
                    end
                    _burnin_hold_draw!(buf, hold, layout.unfrozen_priors, rng; flat_shift)
                    lp, ll = eval_bounded!(buf, slot)
                    Threads.atomic_add!(n_evals_atomic, 1)
                    if isfinite(lp) && isfinite(ll)
                        @inbounds for d in hold.dims
                            state[t, w, d] = buf[d]
                        end
                        logπ_arr[t, w] = lp
                        logL_arr[t, w] = ll
                        break
                    end
                end
            end
        end
        end   # _sigint_deferred
        _prune_forget!(prune_mem)
        return nothing
    end

    # --- Progress bar (per-step accept rate + ETA) --------------------
    # A short bar: the readout after it is long, and a line wider than the
    # terminal wraps and defeats the in-place refresh.
    pb = ProgressBar("pt_emcee"; total = n_steps, enabled = show_progress,
                     start = step0, width = 12)

    # --- Live convergence readout + optional run-until-converged ------
    rhat_str = "—"; ess_str = "—"      # cached "mean/worst" displays
    conv_run = 0; converged_at = 0     # consecutive passing checks; stop step
    sc = StopControl(; max_seconds, max_evals, stop_file)
    stop_reason = "steps"; stop_step = 0   # how the loop ended; last step kept
    cur_step = 0; step_keep0 = 0           # the step in flight; keep_idx before it
    # The extended burn-in (`extend_burnin`, src/samplers/burnin_extend.jl): the
    # steps up to `b_end` are burn-in. It starts at n_burnin and moves only at a
    # check (step == b_end) that finds the β = 1 rung split; `b_last` is the step
    # of the last pass an extension took and `b_passes` their count.
    ext_on = _burnin_ext_on("pt_emcee", extend_burnin, prune_stranded)
    b_cap = _burnin_cap(n_burnin, n_steps, max_burnin)
    b_end = n_burnin; b_last = 0; b_passes = 0

    # Burn-in diagnostics, for the readout only. The post-burn-in R-hat needs
    # kept draws, so for the whole burn-in -- an hour of a long fit -- nothing
    # said whether the cold rung was settling. During burn-in the same split
    # R-hat and ESS are taken every `diag_cadence` steps (and at its last step)
    # over a rolling window: the cold rung's science parameters at the last
    # `diag_cadence` steps, every `burn_stride`-th one so the window holds at
    # most 500 rows. Memory and cost are flat in the run length. A window says
    # whether the walkers agree NOW; it is not the gate, which reads only the
    # kept draws. Not checkpointed: after a resume the window refills.
    burn_on     = n_burnin > 0 && (show_progress || plog !== nothing)
    burn_stride = max(1, cld(diag_cadence, 500))
    burn_ring   = Array{Float64,3}(undef, burn_on ? max(4, diag_cadence ÷ burn_stride) : 0,
                                   length(science_cols), n_walkers_eff)
    burn_next   = 1; burn_count = 0   # slot written next; slots filled
    burn_row    = Matrix{Float64}(undef, burn_on ? n_walkers_eff : 0, n_dim)
    circ_pos    = Int[j for (j, c) in enumerate(science_cols) if c in circ]
    burn_rhat_str = "—"; burn_ess_str = "—"

    # --- Resume: put the saved run back exactly as it stopped ----------
    # In place throughout: the closures above captured these arrays, and
    # rebinding a captured variable would box it. A checkpoint that stopped on
    # the convergence gate starts with the gate open again (`converged_at` = 0):
    # resuming means more steps were asked for.
    if ck !== nothing
        state .= ck.state; logπ_arr .= ck.logπ; logL_arr .= ck.logL; βs .= ck.betas
        copy!(rng_master, ck.rng_master)
        foreach(copy!, rngs_h1, ck.rngs_h1); foreach(copy!, rngs_h2, ck.rngs_h2)
        foreach(copy!, rngs_flip, ck.rngs_flip)
        if !isempty(cw_dims)
            foreach(copy!, rngs_cw, ck.rngs_cw)
            cw_proposed .= ck.cw_proposed; cw_accepted .= ck.cw_accepted
        end
        if pj_plan !== nothing
            foreach(copy!, rngs_pj, ck.rngs_pj)
            pj_plan.setups .= ck.pj_setups
            pj_proposed .= ck.pj_proposed; pj_accepted .= ck.pj_accepted
        end
        accept_within .= ck.accept_within; propose_within .= ck.propose_within
        accept_swap .= ck.accept_swap; propose_swap .= ck.propose_swap
        flip_proposed .= ck.flip_proposed; flip_accepted .= ck.flip_accepted
        hasproperty(ck, :de_proposed) && (de_proposed .= ck.de_proposed;
                                          de_accepted .= ck.de_accepted)
        stray_resets = get(ck, :stray_resets, 0)::Int
        pruned .= ck.pruned
        _prune_restore!(prune_mem, ck)
        n_evals_atomic[] = ck.n_evals::Int
        _history_restore!(β_hist, ck.β_hist, step0)
        _history_restore!(swap_hist, ck.swap_hist, step0)
        # swap counts of the ladder window in progress (absent in older checkpoints)
        hasproperty(ck, :lad_acc) && (lad_acc .= ck.lad_acc; lad_prop .= ck.lad_prop)
        _history_restore!(smd_hist, ck.smd_hist, step0)
        keep_idx = ck.keep_idx::Int
        for f in fieldnames(EvidenceAccumulator)
            setfield!(evidence_acc, f, getfield(ck.evidence, f))
        end
        # Legacy science-only passes cannot count toward the health screen.
        conv_run = convergence_stop ?
            _stop_fit_resume(ck, rhat_threshold, tail_ess_threshold) : ck.conv_run::Int
        rhat_str = ck.rhat_str::String
        ess_str = ck.ess_str::String
        burn_rhat_str = get(ck, :burn_rhat_str, "—")::String
        burn_ess_str  = get(ck, :burn_ess_str, "—")::String
        # Windows the saved walkers live in (moved by the burn-in re-cut).
        _restore_windows!(params, ck.windows, (target.transform,))
        merge!(recut_moved, ck.recut_moved)
        b_end, b_last, b_passes = _burnin_resume(ck, step0, n_burnin, b_cap, ext_on)
        _swap_kept_restore!(accept_swap_s, propose_swap_s, ck, swap_hist, b_end, step0,
                            n_walkers_eff)
        _evidence_blocks_restore!(ev_blocks, ck, evidence_acc, b_end)
        # The spin-flip axis the saved walkers were canonicalised by (src/circular.jl).
        hasproperty(ck, :spin_axis) && (params.layout.spin_axis .= ck.spin_axis)
        n_done = step0
        # Past the release, the saved walkers carry their own values.
        if hasproperty(ck, :hold_on)
            ck.hold_on || empty!(held_x)
            hold_med[] = ck.hold_med
        else
            step0 >= hold.step && empty!(held_x)
        end
    end
    # All resume fields have been restored. Release the checkpoint's draw
    # buffers before sampling and finalisation allocate further arrays.
    ck = nothing
    resume && GC.gc()   # the restored draws are the size of the run; free them before it allocates more
    last_ck = time()
    show_progress && !isempty(held_x) &&
        _burnin_hold_info("pt_emcee", hold, params, n_burnin)
    plog === nothing || _pt_log_start!(plog, resume, step0, plog_warned)
    t_loop = time()

    # --- Main loop ----------------------------------------------------
    # An InterruptException after burn-in ends production at the last step that
    # was fully recorded; the step it landed in is dropped whole (`keep_idx`
    # goes back to its value at the top of that step). Before burn-in is over,
    # or with nothing recorded, it propagates and the run aborts.
    try
    for step in (step0 + 1):n_steps
        held = _sigint_hold()   # an interrupt is thrown when the step ends
        try
        cur_step = step; step_keep0 = keep_idx
        # The period jump's setups: refreshed from the cold rung's best walker
        # through burn-in, then fixed for the recorded steps.
        if pj_plan !== nothing && _period_jump_refresh_due(step, b_end)
            _period_jump_refresh!(pj_plan, _pj_best_cold!(pj_ref, state, logπ_arr,
                                  logL_arr, unfrozen_idx, flat_shift), data)
        end
        do_half_step!(tasks_h1, :h1)
        do_half_step!(tasks_h2, :h2)

        @inbounds for t in 1:n_temps
            propose_within[t] += Threads.atomic_xchg!(propose_temp[t], 0)
            accept_within[t]  += Threads.atomic_xchg!(accept_temp[t],  0)
            de_proposed[t]    += Threads.atomic_xchg!(de_prop_temp[t], 0)
            de_accepted[t]    += Threads.atomic_xchg!(de_acc_temp[t],  0)
        end

        # ---- Node flip (threaded; astrometry-only planets) -----------
        if !isempty(flips)
            Threads.atomic_add!(n_evals_atomic,
                _node_flip_sweep!(flip_eval, state, logπ_arr, logL_arr, βs, flips,
                                  params, node_flip, rngs_flip, thread_proposal,
                                  flip_prop_temp, flip_acc_temp))
            @inbounds for t in 1:n_temps
                flip_proposed[t] += Threads.atomic_xchg!(flip_prop_temp[t], 0)
                flip_accepted[t] += Threads.atomic_xchg!(flip_acc_temp[t],  0)
            end
        end

        # ---- Circular wrap (threaded; full-circle angles) -------------
        if !isempty(cw_dims)
            Threads.atomic_add!(n_evals_atomic,
                _circular_wrap_sweep!(flip_eval, state, logπ_arr, logL_arr, βs, cw_dims,
                                      params, circular_wrap, circular_wrap_sigma,
                                      rngs_cw, thread_proposal, cw_prop_temp, cw_acc_temp))
            @inbounds for t in 1:n_temps
                cw_proposed[t] += Threads.atomic_xchg!(cw_prop_temp[t], 0)
                cw_accepted[t] += Threads.atomic_xchg!(cw_acc_temp[t],  0)
            end
        end

        # ---- Period jump (threaded; src/samplers/period_jump.jl) -------
        if pj_plan !== nothing
            Threads.atomic_add!(n_evals_atomic,
                _period_jump_sweep!(flip_eval, state, logπ_arr, logL_arr, βs, pj_plan,
                                    data, p_pj, rngs_pj, thread_proposal, pj_thetas,
                                    unfrozen_idx, flat_shift, pj_prop_temp, pj_acc_temp))
            @inbounds for t in 1:n_temps
                pj_proposed[t] += Threads.atomic_xchg!(pj_prop_temp[t], 0)
                pj_accepted[t] += Threads.atomic_xchg!(pj_acc_temp[t],  0)
            end
        end

        # ---- Swap moves (serial; cheap, no likelihood evals) ---------
        window_accs   = zeros(Int, n_temps - 1)
        window_props  = zeros(Int, n_temps - 1)
        @inbounds for t in 1:(n_temps - 1)
            smd_hist[step, t] = 0.0
            Δβ = βs[t] - βs[t + 1]
            for w in 1:n_walkers_eff
                w2 = rand(rng_master, 1:n_walkers_eff)
                ll1 = logL_arr[t, w]
                ll2 = logL_arr[t + 1, w2]
                log_ratio = Δβ * (ll2 - ll1)
                propose_swap[t] += 1
                window_props[t] += 1
                step > b_end && (propose_swap_s[t] += 1)
                if log(rand(rng_master)) < log_ratio
                    smd_hist[step, t] += _swap_distance(state, t, w, w2, smd_scale)
                    for d in 1:n_dim
                        tmp = state[t, w, d]
                        state[t, w, d]      = state[t + 1, w2, d]
                        state[t + 1, w2, d] = tmp
                    end
                    lp_t                  = logπ_arr[t, w]
                    logπ_arr[t, w]        = logπ_arr[t + 1, w2]
                    logπ_arr[t + 1, w2]   = lp_t
                    logL_arr[t, w]        = ll2
                    logL_arr[t + 1, w2]   = ll1
                    accept_swap[t] += 1
                    window_accs[t] += 1
                    step > b_end && (accept_swap_s[t] += 1)
                end
            end
            # A rejected proposal moved nothing: it counts as zero distance.
            swap_hist[step, t]  = window_accs[t] / window_props[t]
            smd_hist[step, t]  /= window_props[t]
        end

        # Adaptive ladder, burn-in only (src/samplers/ladder_adapt.jl), as in
        # transdim_pt_emcee. The acceptances are counted over the whole
        # adaptation window: until 0.9.20 this read the window's last step alone
        # (one step's swaps) through the Vousden update, and on a 24-rung joint
        # fit the hottest pair sat at 0.003 for all of burn-in. `:barrier`
        # (default) puts the rungs at equal steps of the cumulative rejection;
        # `:vousden` keeps the Vousden+ 2016 update.
        if adapt_ladder && n_temps >= 3 && step <= n_burnin
            lad_acc  .+= window_accs
            lad_prop .+= window_props
            if step % ladder_adapt_window == 0 || step == n_burnin
                α = [lad_prop[i] > 0 ? lad_acc[i] / lad_prop[i] : 0.0 for i in 1:(n_temps - 1)]
                if step == n_burnin
                    msg = _ladder_end_message(βs, α, n_temps)
                    msg === nothing || @warn "sample_pt_emcee: " * msg
                end
                βs .= ladder_adapt_method === :barrier ? _ladder_barrier(βs, α) :
                      _ladder_vousden(βs, α, ladder_adapt_K /
                                      ((step / ladder_adapt_window) + ladder_adapt_ν0))
                fill!(lad_acc, 0); fill!(lad_prop, 0)
            end
        end
        β_hist[step, :] .= βs
        n_done = step

        # ---- Cyclic inclinations (serial; burn-in only) -------------
        # The walkers are folded back to [0, π] (src/circular.jl), every
        # walker at every rung, on the re-cut schedule, so the stretch moves
        # pair walkers in one representative; the re-cut below then moves the
        # chart's seam clear of the folded draws and their mirror images.
        # Before the pruning, which measures each rung's spread. Exact for the
        # cached logπ / logL, as the re-cut is.
        # Under the stellar spin flip (`spin_flip`) the walkers are also put in
        # one representative of the spin, the axis chosen from the cold rung;
        # before the re-cut, which then cuts λ's seam from the moved draws.
        # A check of the extended burn-in (`extend_burnin`) is due: it folds and
        # re-cuts as a nominal pass does (src/samplers/burnin_extend.jl).
        b_check = ext_on && step == b_end && step >= n_burnin
        recut_now = b_check || _pt_recut_due(step, n_burnin)
        !isempty(cinc) && recut_now &&
            fold_cyclic_inclinations!(state, params; idx = cinc,
                                      decide_from = view(state, 1, :, :))

        # Fixed-gap reset ends on the nominal schedule even if the burn-in
        # guard extends burn-in. Held dimensions keep their exact values.
        if stray_reset && _pt_stray_due(step, n_burnin, stray_every)
            moved = _pt_reset_strays!(state, logπ_arr, logL_arr, βs, rng_master;
                dlnp = stray_dlnp, evalf = prune_eval, flat_shift,
                held = isempty(held_x) ? Int[] : hold.dims)
            stray_resets += moved
            moved > 0 && _prune_forget!(prune_mem)
        end

        # ---- Stranded walkers (serial; burn-in only) -----------------
        # See `_pt_prune_stranded!`. Stops at 3/4 of burn-in so the moved
        # walkers decorrelate from the ones they were copied onto, and runs
        # before the re-cut so the seam is chosen from the cleaned cold rung.
        # Its evaluations run here, between steps, on slot 1's buffers.
        if prune_stranded && step % 50 == 0 && step <= (3 * n_burnin) ÷ 4
            pruned .+= _pt_prune_stranded!(state, logπ_arr, logL_arr, βs,
                                           rng_master; evalf = prune_eval, circ,
                                           memory = prune_mem,
                                           held = isempty(held_x) ? Int[] : hold.dims,
                                           held_logπ = isempty(held_x) ? 0.0 : held_lp)
        end
        # The extended burn-in (`extend_burnin`, src/samplers/burnin_extend.jl).
        # 50 steps before n_burnin the pruning's record is taken (nothing moves,
        # nothing is drawn), so the check at n_burnin compares with one pass back.
        # At a check, the pass at the β = 1 rung runs on copies: if it moves no
        # walker there, burn-in ends at this step and nothing has changed; if it
        # does, the pass is taken at every rung and burn-in runs 50 steps more, or
        # at the cap the run records anyway and says so.
        if ext_on && step == n_burnin - 50 &&
           !(prune_stranded && step % 50 == 0 && step <= (3 * n_burnin) ÷ 4)
            _pt_prune_stranded!(state, logπ_arr, logL_arr, βs, rng_master;
                                memory = prune_mem, rungs = 1:0,
                                held = isempty(held_x) ? Int[] : hold.dims)
        end
        if b_check
            pass! = (s, lp, ll, r, m, rg) -> _pt_prune_stranded!(s, lp, ll, βs, r;
                evalf = prune_eval, circ, memory = m, rungs = rg,
                held = isempty(held_x) ? Int[] : hold.dims,
                held_logπ = isempty(held_x) ? 0.0 : held_lp)
            mv = _burnin_split_pass!(pass!, (state, logπ_arr, logL_arr), rng_master,
                                     prune_mem, n_temps; commit = step < b_cap)
            if mv[1] > 0 && step < b_cap
                pruned .+= mv
                b_last = step; b_passes += 1
                b_end = min(step + 50, b_cap)
            elseif mv[1] > 0
                _pt_split_warn(state, logπ_arr, logL_arr, step, n_burnin, layout,
                               flat_shift, circ,
                               n_dim - (isempty(held_x) ? 0 : length(hold.dims)))
            end
        end

        # ---- Circular re-cut (serial; threads idle) ------------------
        # Halfway through burn-in, while the ensemble can still merge the
        # two lobes a seam-centred angle burns in as; with every pruning
        # pass, so a mode found later is not held behind the seam (see
        # `_pt_recut_due`); and at the end of burn-in, which fixes the chart
        # for every recorded step (usually a no-op by then: circular_cut
        # keeps the current seam unless another arc is clearly emptier).
        # Relabels `state` at every rung; logπ_arr and logL_arr stay valid,
        # see `_pt_ensemble_recut!`.
        if !isempty(seam) && recut_now
            _pt_ensemble_recut!(state, params, seam, (target.transform,),
                                recut_moved)
        end
        # (The burn-in window, readout only, holds earlier cold-rung positions
        # and is not relabelled: it is read through the same `unwrap_circular!`
        # as the kept draws.)

        # ---- Burn-in window: the cold rung's science parameters ------
        # Back from the flat scale to x, like the kept draws, and read in the
        # same representative (`AngleCanon`). Read-only.
        if burn_on && step <= b_end && step % burn_stride == 0
            @inbounds for w in 1:n_walkers_eff, d in 1:n_dim
                s = flat_shift[d]
                burn_row[w, d] = s === nothing ? state[1, w, d] :
                                                 exp(state[1, w, d]) - s
            end
            bcanon = AngleCanon(params)
            @inbounds for w in 1:n_walkers_eff
                flip = canon_row_flips(bcanon, burn_row, w)
                for (j, c) in enumerate(science_cols)
                    burn_ring[burn_next, j, w] = canon_value(bcanon, burn_row, w, c, flip)
                end
            end
            burn_next  = burn_next % size(burn_ring, 1) + 1
            burn_count = min(burn_count + 1, size(burn_ring, 1))
        end
        burn_check = burn_on && step <= b_end &&
                     (step % diag_cadence == 0 || step == b_end)
        bdiag = burn_check ? _pt_ring_diag(burn_ring, burn_next, burn_count, circ_pos) : nothing
        if bdiag !== nothing
            burn_rhat_str, burn_ess_str = _pt_diag_strings(bdiag, sci_names)
        end

        # ---- End of `burnin_hold` (threaded; within burn-in) -----------
        !isempty(held_x) && _burnin_hold_due!(hold_med, hold, step, n_burnin,
                                              view(logL_arr, 1, :),
                                              n_dim - length(hold.dims)) &&
            release_hold!()

        # ---- Post-burnin: record β=1 + feed evidence accumulator ----
        # From the step after `b_end`: n_burnin, unless an extended burn-in ran on.
        if step > b_end
            # For each (β_k, β_{k+1}) pair, feed each walker's logL
            # to the evidence accumulator. The H+ / SS+ estimators in
            # evidence.jl average within and across walkers correctly.
            ev_blk = _evidence_block!(ev_blocks, step, b_end, n_temps)
            @inbounds for w in 1:n_walkers_eff
                # Pass per-temperature logL vector for this walker
                logL_walker = view(logL_arr, :, w)
                update_evidence!(evidence_acc, logL_walker, βs)
                update_evidence!(ev_blk, logL_walker, βs)
            end
            if (step - b_end) % thin == 0
                @inbounds for w in 1:n_walkers_eff
                    keep_idx += 1
                    # Back from the flat scale to x, and :lp with it.
                    log_jac = 0.0
                    for d in 1:n_dim
                        s = flat_shift[d]
                        if s === nothing
                            samples[keep_idx, d] = state[1, w, d]
                        else
                            samples[keep_idx, d] = exp(state[1, w, d]) - s
                            log_jac += state[1, w, d]
                        end
                    end
                    lp_samples[keep_idx] = logπ_arr[1, w] - log_jac + logL_arr[1, w]
                end
            end
        end

        # ---- Periodic convergence diagnostic (β=1 science params) ----
        # Mean/worst R-hat and bulk/tail ESS over the gating set; drives both
        # the live readout. The stop verdict below uses the fit-health screen.
        post_check = step > b_end && (step - b_end) % diag_cadence == 0
        pdiag = post_check ?
            _pt_convergence(samples, keep_idx, n_walkers_eff, science_cols;
                            canon = AngleCanon(params)) : nothing
        if pdiag !== nothing
            rhat_str, ess_str = _pt_diag_strings(pdiag, sci_names)
        end
        if convergence_stop && post_check
            # Use precisely the retained reporting window, including the optional
            # post-hoc trim. The preview has no effect on the live sampler.
            n_trim = trim_burnin ? Logging.with_logger(Logging.NullLogger()) do
                last(_pt_trim("pt_emcee", view(samples, 1:keep_idx, :),
                    view(lp_samples, 1:keep_idx), n_walkers_eff,
                    n_dim - (isempty(held_x) ? 0 : length(hold.dims)); flat_shift,
                    trim = true, cuts = _evidence_cuts(ev_blocks, b_end, thin),
                    n_burnin_used = b_end, thin, extend = ext_on, circ,
                    names = layout.unfrozen_names, show_progress = false))
            end : 0
            health = _stop_fit_convergence(samples, lp_samples, keep_idx,
                n_walkers_eff, params; trim_rows = n_trim * n_walkers_eff,
                check_reporting = true,
                rhat_threshold, tail_ess_threshold)
            pass = step >= min_steps && health !== nothing && health.status === :ok
            # Evidence is an additional stop condition, over that same window.
            if pass && minimum(βs) == 0
                pass = _tempered_settled(
                    _evidence_halves(ev_blocks, b_end + n_trim * thin + 1, βs))[1]
            end
            conv_run = pass ? conv_run + 1 : 0
            conv_run >= n_converged_checks && (converged_at = step)
        end

        if show_progress && (burn_check || post_check) && stray_reset
            @info "pt_emcee: burn-in stray resets" step stray_resets
        end

        # ---- Progress log: one line per diagnostic check -------------
        if plog !== nothing && (burn_check || post_check)
            el = time() - t_loop
            _pt_log_line(plog, plog_warned; step, n_steps, n_burnin = b_end,
                final = false, elapsed = el, rate = (step - step0) / max(el, 1e-9),
                n_evals = n_evals_atomic[], accept_within, propose_within,
                swap_counts = _swap_phase(accept_swap, propose_swap,
                                          accept_swap_s, propose_swap_s),
                lp = _pt_cold_lp(state, logπ_arr, logL_arr, flat_shift),
                diag = burn_check ? bdiag : pdiag,
                window = burn_check ? _pt_burn_window(step, burn_stride, burn_count) :
                                      [n_burnin + 1, step],
                names = sci_names, stray_resets)
        end

        # ---- Progress update ----------------------------------------
        if show_progress
            total_props = sum(propose_within)
            total_acc = sum(accept_within)
            acc_rate = total_props > 0 ? total_acc / total_props : 0.0
            lp_med, lp_max = _pt_cold_lp(state, logπ_arr, logL_arr, flat_shift)
            # The burn-in window's figures until the kept draws have their own,
            # marked as such: they describe the last window, not the posterior.
            burn_shown = rhat_str == "—" && burn_rhat_str != "—"
            update!(pb; n_done = step,
                    fields = (:acc => @sprintf("%.3f", acc_rate),
                              :β1_acc => @sprintf("%.3f", accept_within[1] /
                                                          max(propose_within[1], 1)),
                              # the DE move's at β = 1, when it is on
                              (p_de > 0 ? (:β1_de => @sprintf("%.3f", de_accepted[1] /
                                  max(de_proposed[1], 1)),) : ())...,
                              # The LADDER's health, not the move's. This is the
                              # half that fails silently: once the rungs stop
                              # exchanging, the cold chain is stuck in one mode
                              # and R-hat happily certifies convergence to it.
                              # mean/min over the adjacent pairs, and which pair
                              # is the min. One rung (n_temps = 1) has no swaps.
                              :swap => _pt_swap_str(_pt_swap_summary(
                                  _swap_phase(accept_swap, propose_swap,
                                              accept_swap_s, propose_swap_s)...)),
                              # Cold-rung log-posterior, median/max over walkers.
                              :lp => string(_pt_lp_str(lp_med), "/", _pt_lp_str(lp_max)),
                              # mean/worst over science params; ESS is
                              # mean(bulk)/worst(tail)
                              burn_shown ? (Symbol("Rhat(burn)") => burn_rhat_str) :
                                           (:Rhat => rhat_str),
                              burn_shown ? (Symbol("ESS(burn)") => burn_ess_str) :
                                           (:ESS => ess_str),
                              :nevals => _pt_count_str(n_evals_atomic[])))
        end

        # ---- Checkpoint: every `checkpoint_interval` s, on the last step, and
        # before an early stop (src/checkpoint.jl) -------------------------
        # ---- Out-of-band stops: stop file, wall-clock and evaluation limits.
        # The file is looked for every few seconds (and at every diagnostic),
        # never per step. During burn-in there is nothing to keep: an error.
        _step_hook!(step, sc)
        signal_stop = _checkpoint_stop_requested(ck_path, step)
        stop_now = signal_stop ? nothing : _stop_check!(sc, n_evals_atomic[];
                    force = step > b_end && (step - b_end) % diag_cadence == 0)
        if stop_now !== nothing
            step <= b_end && throw(_stop_in_burnin_error(
                "pt_emcee", stop_now, sc, step, b_end))
            keep_idx > 0 || (stop_now = nothing)   # `thin`: no row recorded yet
        end

        if ck_path !== nothing && (step == n_steps || (convergence_stop && converged_at > 0) ||
                                   signal_stop || stop_now !== nothing ||
                                   time() - last_ck >= checkpoint_interval)
            write_checkpoint(ck_path, "pt_emcee", ck_fp, (; step,
                state, logπ = logπ_arr, logL = logL_arr, betas = βs, rng_master,
                rngs_h1, rngs_h2, rngs_flip, accept_within, propose_within,
                accept_swap, propose_swap, accept_swap_s, propose_swap_s,
                flip_proposed, flip_accepted, pruned, stray_resets,
                prune_mem = _prune_saved(prune_mem), de_proposed, de_accepted,
                n_evals = n_evals_atomic[], β_hist = _history_checkpoint(β_hist, step),
                swap_hist = _history_checkpoint(swap_hist, step),
                lad_acc = copy(lad_acc), lad_prop = copy(lad_prop),
                smd_hist = _history_checkpoint(smd_hist, step),
                keep_idx, samples = _CheckpointSlice(view(samples, 1:keep_idx, :)),
                lp_samples = _CheckpointSlice(view(lp_samples, 1:keep_idx)), evidence = evidence_acc,
                conv_run, rhat_str, ess_str, burn_rhat_str, burn_ess_str,
                _stop_fit_checkpoint(convergence_stop, conv_run,
                                     rhat_threshold, tail_ess_threshold)...,
                windows = circular_windows(params),
                spin_axis = copy(params.layout.spin_axis),
                recut_moved, hold_on = !isempty(held_x), hold_med = hold_med[],
                burnin_ext = (b_end, b_last, b_passes),
                evidence_blocks = _evidence_blocks_checkpoint(ev_blocks),
                _period_jump_ck(pj_plan, rngs_pj, pj_proposed, pj_accepted)...,
                _circular_wrap_ck(cw_dims, rngs_cw, cw_proposed, cw_accepted)...))
            signal_stop |= _checkpoint_signal_pending()
            last_ck = time()
        end

        if signal_stop && plog !== nothing
            el = time() - t_loop
            _pt_log_line(plog, plog_warned; step, n_steps, n_burnin = b_end,
                final = true, elapsed = el, rate = (step - step0) / max(el, 1e-9),
                n_evals = n_evals_atomic[], accept_within, propose_within,
                swap_counts = _swap_phase(accept_swap, propose_swap,
                                          accept_swap_s, propose_swap_s),
                lp = _pt_cold_lp(state, logπ_arr, logL_arr, flat_shift),
                diag = step > b_end ?
                    _pt_convergence(samples, keep_idx, n_walkers_eff, science_cols;
                                    canon = AngleCanon(params)) :
                    _pt_ring_diag(burn_ring, burn_next, burn_count, circ_pos),
                window = step > b_end ? [b_end + 1, step] :
                    _pt_burn_window(step, burn_stride, burn_count),
                names = sci_names, stray_resets)
        end
        _checkpoint_stop!(signal_stop, step, pb)

        # ---- Run-until-converged: stop once the science params clear the
        # gate for `n_converged_checks` consecutive diagnostics ----------
        if convergence_stop && converged_at > 0
            show_progress && @info "pt_emcee: fit-health convergence passed at step $converged_at " *
                "(fit-health R-hat/ESS screen; requested Rhat≤$(rhat_threshold), ESS≥$(tail_ess_threshold)); stopping early"
            stop_reason = "converged"; stop_step = step
            break
        end
        if stop_now !== nothing
            stop_reason = stop_now; stop_step = step
            break
        end
        finally
            _sigint_release(held)
        end
    end
    catch err
        err isa InterruptException && cur_step > b_end && step_keep0 > 0 ||
            rethrow()
        keep_idx = step_keep0
        n_done = cur_step - 1
        stop_reason = "interrupted"; stop_step = cur_step - 1
        _drain_workers!(next_task)
    end
    stop_reason == "steps" && (stop_step = n_done)
    show_progress && finish!(pb)
    stop_reason == "steps" ||
        _announce_stop(stop_reason, stop_step, n_steps, keep_idx)
    show_progress && _pt_recut_info("pt_emcee", recut_moved)
    show_progress && _node_flip_info("pt_emcee", flips, params, flip_proposed,
                                     flip_accepted)
    show_progress && _circular_wrap_info("pt_emcee", cw_dims, params, cw_proposed,
                                         cw_accepted)
    show_progress && pj_plan !== nothing &&
        _period_jump_info("pt_emcee", pj_plan, params, pj_proposed, pj_accepted)
    show_progress && sum(pruned) > 0 && @info "pt_emcee: burn-in moved " *
        "$(sum(pruned)) stranded walker state(s) onto their rung's mode " *
        "($(pruned[1]) at β = 1), each from a region whose total posterior mass " *
        "is bounded, or a separate mode whose own is estimated, below e⁻¹⁰ of the " *
        "mode's. The recorded chain is ordinary MCMC."
    _burnin_extend_info("pt_emcee", n_burnin, b_end, b_passes, n_steps; n_done,
                        quiet = !show_progress)
    # The steps before recording began (`extend_burnin`).
    n_burnin_used = min(b_end, n_done)
    if convergence_stop && converged_at == 0 && stop_reason == "steps"
        @warn "pt_emcee: hit max_steps=$n_steps WITHOUT meeting the convergence gate " *
              "(fit-health R-hat/ESS screen; requested Rhat≤$(rhat_threshold), ESS≥$(tail_ess_threshold)) on the reporting parameters — " *
              "results may be unconverged (last $rhat_str Rhat, $ess_str ESS)"
    end

    # The last line of the progress log: where the run ended, with the
    # diagnostics of everything it kept (or of the burn-in window, if it
    # ended there).
    if plog !== nothing
        el = time() - t_loop
        ended_post = n_done > b_end
        _pt_log_line(plog, plog_warned; step = n_done, n_steps, n_burnin = b_end,
            final = true, elapsed = el, rate = (n_done - step0) / max(el, 1e-9),
            n_evals = n_evals_atomic[], accept_within, propose_within,
            swap_counts = _swap_phase(accept_swap, propose_swap,
                                      accept_swap_s, propose_swap_s),
            lp = _pt_cold_lp(state, logπ_arr, logL_arr, flat_shift),
            diag = ended_post ?
                _pt_convergence(samples, keep_idx, n_walkers_eff, science_cols;
                                canon = AngleCanon(params)) :
                _pt_ring_diag(burn_ring, burn_next, burn_count, circ_pos),
            window = ended_post ? [b_end + 1, n_done] :
                                  _pt_burn_window(n_done, burn_stride, burn_count),
            names = sci_names, stray_resets)
    end

    draws_end = keep_idx
    kept_samples = @view samples[1:draws_end, :]
    kept_lp = @view lp_samples[1:draws_end]

    # --- Walkers still settling into the main mode (`trim_burnin`) ------
    # The test runs on every run and only warns. With `trim_burnin` the
    # recorded steps up to the cut (rounded up to an evidence block) are dropped
    # from the draws and from the evidence sums, and everything below is
    # computed from the rest; n_burnin_used counts them. The run's own state and
    # its checkpoint keep everything (src/samplers/burnin_trim.jl).
    burnin_trim, n_trimmed = _pt_trim("pt_emcee", kept_samples, kept_lp, n_walkers_eff,
        n_dim - (isempty(held_x) ? 0 : length(hold.dims)); flat_shift,
        trim = trim_burnin, cuts = _evidence_cuts(ev_blocks, n_burnin_used, thin),
        n_burnin_used, thin, extend = ext_on, circ, names = layout.unfrozen_names,
        show_progress)
    ev_acc = _evidence_with_batches(evidence_acc, ev_blocks)
    r0 = n_trimmed * n_walkers_eff
    if n_trimmed > 0
        keep_idx -= r0
        ev_acc = _evidence_from(ev_blocks, n_burnin_used + n_trimmed * thin + 1, n_temps)
        n_burnin_used += n_trimmed * thin
    end
    kept_samples = @view samples[(r0 + 1):draws_end, :]
    kept_lp = @view lp_samples[(r0 + 1):draws_end]

    # Collective drift of the cold ensemble, which R-hat cannot see (see
    # `ensemble_drift`); warns when it finds one. Read before releasing draws.
    drift = _pt_drift(kept_samples, keep_idx, n_walkers_eff, params; sampler = "pt_emcee",
                      de_move = p_de)

    # --- Output -------------------------------------------------------
    # Append :lp (log-posterior at β=1) so downstream plotting can do
    # EMPEROR-style top-fraction filtering by best-fit cluster.
    #
    # Sample layout above is (step1_w1, step1_w2, …, step1_wN, step2_w1,
    # …, stepK_wN) — N walkers stacked per step. Reshape to
    # `(K, n_dim+1, N)` so MCMCChains exposes each walker as a separate
    # chain. plot_trace then plots one thin line per walker (catching
    # stuck walkers / mode-hops) instead of a flattened black blob.
    param_names = Symbol.(layout.unfrozen_names)
    push!(param_names, :lp)
    chains = MCMCChains.Chains(
        _draws_finalize_cube(samples, lp_samples, draws_end, r0, n_walkers_eff),
        param_names)
    # Release the draw buffers without changing the variables' types (a binding
    # that can be `nothing` would make the sampling loop above type-unstable).
    samples = Matrix{Float64}(undef, 0, size(samples, 2)); lp_samples = Float64[]
    kept_samples = @view samples[1:0, :]; kept_lp = @view lp_samples[1:0]
    GC.gc()   # buffers and the first cube go before the next all-draws array is built
    # ρ★ and (e, ω) beside ρ_circ and η (src/density.jl). The evidence and the
    # diagnostics below read the sampled columns by name.
    chains = with_density_columns(chains, target.params)
    # The draw buffers and the replaced Chains cube each hold all draws.
    # Collect them before the bridge to halve the finalisation peak.
    GC.gc()

    # --- Evidence report (TI + TI+ + SS+ + H+) ------------------------
    ev_report = _with_halves(evidence_report(ev_acc, βs),
                             _evidence_halves(ev_blocks, n_burnin_used + 1, βs))
    # H+ is the reddemcee recommended estimator; fall back to TI+
    # if H+ is degenerate (β* selection failed), TI as last resort.
    log_z = isfinite(ev_report.hybrid[1]) ? ev_report.hybrid[1] :
            isfinite(ev_report.ti_plus[1]) ? ev_report.ti_plus[1] :
            ev_report.ti[1]

    acc_within = accept_within ./ max.(propose_within, 1)
    # Over the kept draws: the ladder the posterior was sampled with.
    acc_swap   = _swap_rates(_swap_phase(accept_swap, propose_swap,
                                         accept_swap_s, propose_swap_s)...)

    # --- mode-Laplace cross-check + evidence selection (Jose's rule) --------
    # The tempered estimators (TI/SS/H+) fail catastrophically on phase-transition
    # posteriors — a signature is a tiny minimum swap acceptance that won't rise
    # with more temps. The mode-Laplace estimator is immune (it never tempers).
    # Rule: if they agree, keep the tempered best (exact when it works); if they
    # disagree by ≫ the Laplace non-Gaussian bias, the tempered one is broken —
    # use Laplace, and warn. Bridge, when it is usable, comes first, and a
    # tempered value from a ladder that cannot carry it (`_tempered_quotable`)
    # is broken too (HEADLINE SELECTION below).
    # Under untemper_transit (+photometry) the two estimators live on DIFFERENT
    # scales: mode-Laplace (built from :lp = full posterior) is ABSOLUTE logZ,
    # while the tempered TI/SS/H+ integrate only L_RV and return logZ RELATIVE
    # to the transit-conditioned reference. Their difference then contains
    # Z_ref (~1e4-1e5 in ln Z for a 16k-pt transit) — the cross-check would fire
    # on EVERY run, silently replace the relative evidence with the absolute
    # one (breaking the Bayes-factor cancellation the flag exists for), and
    # emit a spurious phase-transition warning. Skip the switch; keep both
    # numbers in the result (log_z relative, log_z_laplace absolute).
    laplace_check = !(untemper_transit && !isempty(data.t_phot))
    log_z_laplace = mode_laplace_evidence(target, chains)

    # Bridge sampling from the cold chain we already have. Touches no hot rung,
    # and assumes only that the fitted reference OVERLAPS the posterior -- not
    # that the posterior is Gaussian about its mode. Requires an unconstrained
    # target, as the proposal is fitted on R^n.
    #
    # Costs `bridge_n` likelihood evaluations: the posterior at every kept
    # draw is its `:lp` (log prior + log L in the bounded space) plus the
    # transform's log Jacobian, checked against a full evaluation at a few
    # draws. Without that it would be `n_kept + bridge_n` evaluations, which
    # single-threaded was 42 s against 89 s for the entire MCMC on a Gaia DR4
    # IAD fit.
    #
    # NOTE: on the fit_* entry points this is computed AGAIN, post-fit, by
    # `_augment_evidence!` (src/runner.jl) -- which exists because run_job's
    # targets are bounded and never get here. Same estimator, same chains, so
    # the second call is redundant on this path; it is cheap now, but it is
    # still two passes over the posterior.
    log_z_bridge = NaN
    bridge_overlap = NaN
    bridge_se = NaN
    if bridge_headline && target.transform !== nothing
        try
            b = bridge_evidence(target, chains; n_proposal = bridge_n,
                                proposal = bridge_proposal, seed = seed)
            if b.converged && isfinite(b.log_z)
                log_z_bridge = b.log_z
                bridge_overlap = b.overlap
                bridge_se = b.se
            end
        catch err
            @debug "sample_pt_emcee: bridge evidence unavailable" exception = err
        end
    end

    # Bridge is reported only from draws it can be trusted on (`_bridge_guard`):
    # a chain that has converged (worst R-hat at most 1.1), and a reference `q`
    # fitted from enough INDEPENDENT points (least ESS at least the
    # n_dim + n_dim(n_dim+1)/2 parameters of q). Either way it fails silently
    # LOW -- `overlap` reads ~1 throughout -- by fractions of a unit in ln Z to tens:
    # on a curved 15-D target with exactly known log Z bridge fell to -3.2
    # at n_eff ~ 22 while reference-path held to +0.17, and 32 walkers that had
    # not found an easy RV planet's mode read low by 70 to 90 in ln Z at n_eff above
    # the bound. Well-mixed chains are unaffected: 51 Peg runs at n_eff ~ 8000
    # against 135 parameters.
    bridge_refused = ""
    if isfinite(log_z_bridge)
        g = _bridge_guard(chains, target.params)
        if !g.ok
            # reference-path recovers from a poorly estimated q (within 0.11
            # in ln Z on stationary chains at d <= 15 where bridge was 0.2 to 2
            # low), but not from draws that never reached the posterior.
            alt = occursin("R-hat", g.why) ? "Sample longer." :
                  "Sample longer, or use `reference_path_evidence`, which " *
                  "anneals away from q and holds where bridge does not."
            @warn "sample_pt_emcee: dropping bridge as the headline: $(g.why). " *
                  "Bridge is biased LOW here and none of its diagnostics detect " *
                  "it. $alt" bridge = log_z_bridge min_ess = g.n_eff rhat = g.rhat n_params_in_q = g.need
            bridge_refused = g.why
            log_z_bridge = NaN
        end
    end

    # HEADLINE SELECTION.
    #
    # Ordered by what each estimator has actually been measured to do, not by
    # what is cheapest. On 51 Peg (1691 RVs, 15 params, unimodal, P determined
    # to 5 decimals), converged (two seeds of 15 000 steps on the quickstart's
    # 8 rungs, R-hat 1.016 and 1.014), the spread was:
    #
    #   TI+ / H+  -6005.59 / -5986.97              low by 93 to 112 in ln Z
    #   SS+       -5959.52 / -5948.62              low by 55 to 66 in ln Z
    #   Laplace   -5888.33 / -5888.39              high by 5.5 in ln Z
    #   bridge    -5893.86 / -5893.91              validated pair
    #   refpath   -5893.79 / -5893.88
    #
    # The beta-path stack fails at the phase transition and cannot detect it --
    # TI+ and H+ agreed exactly (H+ is TI+ when it finds no crossover) while
    # both were out by ~100 in ln Z (that ladder stops at beta_min, and the
    # [0, beta_min] head it leaves out would only lower them further) -- and on
    # an RV + Hipparcos-IAD companion (bridge 163.88, matched by pt_hmc's
    # bridge, Daedalus and population annealing) SS+ read 157.85 from 8 rungs.
    #
    # So, in order: bridge when it is usable. Else the tempered value when its
    # ladder inputs are usable, including the hottest-rung head, and it agrees with
    # mode-Laplace within `laplace_switch_tol`. Else mode-Laplace, with a
    # warning (Jose's rule above). No number only when none of them exists.
    # Under untemper_transit + photometry there is no switch (above).
    _warn_min_swap("sample_pt_emcee", βs, acc_swap)
    tempered_ok, tempered_why = _tempered_quotable(βs, acc_swap; swap_min,
                                                   halves = ev_report.halves)
    if tempered_ok && !isfinite(log_z)
        tempered_ok, tempered_why = false, "it is not finite"
    end
    log_z_tempered = log_z
    laplace_ok = isfinite(log_z_laplace)
    gap = abs(log_z_tempered - log_z_laplace)
    min_swap = isempty(acc_swap) ? NaN : minimum(acc_swap)
    why_bridge = !bridge_headline ? "bridge_headline = false" :
                 target.transform === nothing ? "the target is bounded " *
                     "(unconstrained = false); run_job computes bridge after the fit" :
                 !isempty(bridge_refused) ? "refused, $bridge_refused" :
                 "bridge sampling did not give a usable value"
    switched = false
    # Bridge and mode-Laplace need the unconstrained target; on a bounded one
    # whose evidence the caller chooses after the fit, the warnings below
    # about what this run could not estimate would be overruled moments later.
    deferred = evidence_postfit && target.transform === nothing

    if isfinite(log_z_bridge)
        # Corroborate rather than assume. Bridge cannot self-detect a posterior
        # its single reference fails to cover -- `overlap` counts draws landing
        # in SUPPORT, not mode coverage, and read 0.99 on a posterior with 23
        # period modes. A large bridge/Laplace gap is the cheapest signal that
        # something is off; past `bridge_warn_tol` the warning says so.
        _warn_laplace_vs_bridge("sample_pt_emcee", log_z_laplace, log_z_bridge,
                                bridge_se; multimodal_tol = bridge_warn_tol)
        log_z = log_z_bridge
    elseif !laplace_check
        # Relative tempered value, absolute Laplace: no switch, both kept.
        tempered_ok || deferred || @warn "sample_pt_emcee: the tempered log-evidence is not " *
              "quotable: $tempered_why. Under untemper_transit with photometry " *
              "it is relative to the transit-conditioned reference and " *
              "mode-Laplace is absolute, so Laplace does not replace it; both " *
              "are kept." tempered = log_z_tempered laplace = log_z_laplace
        log_z = log_z_tempered
    elseif tempered_ok && laplace_ok && gap <= laplace_switch_tol
        log_z = log_z_tempered
    elseif laplace_ok
        why_t = tempered_ok ?
            "it differs from mode-Laplace by $(round(gap, digits = 1)) in ln Z, beyond the " *
            "Laplace non-Gaussian bias (laplace_switch_tol = $laplace_switch_tol): " *
            "the phase-transition signature (min swap accept = " *
            "$(round(min_swap, digits = 3)))" :
            "it is not quotable: $tempered_why"
        @warn "sample_pt_emcee: log_evidence is mode-Laplace, a Gaussian " *
              "approximation at the posterior mode. Bridge: $why_bridge. The " *
              "tempered value is broken: $why_t. Treat it as indicative: on 51 " *
              "Peg, unimodal and converged, it sits Δln Z = 5.5 above bridge." laplace = log_z_laplace tempered = log_z_tempered
        log_z = log_z_laplace
        switched = true
    elseif tempered_ok
        deferred || @warn "sample_pt_emcee: neither bridge (" * why_bridge * ") nor " *
              "mode-Laplace is available. log_evidence is the tempered value; " *
              "its ladder can carry it, but nothing corroborates it." tempered = log_z_tempered
        log_z = log_z_tempered
    else
        deferred || @warn "sample_pt_emcee: no usable evidence estimate for this run. " *
              "Bridge: $why_bridge. mode-Laplace is not available. The tempered " *
              "stack is not quotable: $tempered_why. log_evidence is NaN."
        log_z = NaN
    end

    ev_report = _with_bridge_se(ev_report,bridge_se)

    # Independent of which was chosen: a large tempered/headline gap is the
    # phase-transition signature and worth surfacing, because the tempered
    # numbers are still in `evidence` and someone will read them.
    if !switched && isfinite(log_z_tempered) && isfinite(log_z) && laplace_check &&
       abs(log_z_tempered - log_z) > laplace_switch_tol
        @warn "sample_pt_emcee: the TEMPERED stack (TI/TI+/SS+/H+ in `evidence`) " *
              "differs from the reported log_evidence by " *
              "$(round(abs(log_z_tempered - log_z), digits=1)) in ln Z — the phase-transition signature (min swap " *
              "accept = $(round(min_swap, digits=3))). Those four share one " *
              "mean_logL array, so their agreeing with EACH OTHER is not a " *
              "check." tempered = log_z_tempered reported = log_z
    end

    return PTemceeResult(
        chains, log_z, log_z_laplace, log_z_bridge, ev_report, acc_within,
        _de_acceptance(de_accepted, de_proposed), acc_swap,
        βs, n_evals_atomic[],
        _ladder_history(β_hist, swap_hist, smd_hist, ev_acc, n_done, n_burnin_used),
        _stop_record(stop_reason, stop_step, n_steps, keep_idx, sc), drift, n_burnin_used,
        n_trimmed, burnin_trim, stray_resets
    )
end
