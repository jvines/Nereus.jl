# Normalizing-flow-coupled Parallel Tempering — whitening variant.
#
# Standard PT proposes identity swaps (x_k, x_{k+1}) ↔ (x_{k+1}, x_k)
# between adjacent temperatures. Acceptance is high when β_k and
# β_{k+1} target nearly the same distribution (overlapping samples),
# low when they're far apart (e.g. β=1 vs β=0.04 on a peaked
# posterior). Arbel+ 2021 and Karagiannis+ 2023 propose using a
# *normalizing flow* T_k : space_{β_k} → space_{β_{k+1}} as the swap
# proposal, so the swap proposes T_k(x_k) and T_k^{-1}(x_{k+1}) — much
# more likely to land in each other's high-probability region.
#
# This implementation uses a SIMPLIFIED diagonal-affine flow per
# temperature pair:
#
#   T_k(x) = μ_{k+1} + (σ_{k+1} ⊘ σ_k) ⊙ (x - μ_k)
#
# where μ_k, σ_k are the per-temperature running mean and standard
# deviation across the temperature's WALKER ENSEMBLE over recent steps.
# This is the "whitening" flow — it captures the dominant intra-target
# shift and scale change between adjacent temperatures but ignores
# correlation structure (a full coupling-layer NF would add that).
#
# -------------------------------------------------------------------
# WHY AN ENSEMBLE PER TEMPERATURE (and not a single walker)
# -------------------------------------------------------------------
# The earlier revision ran ONE walker per temperature with an isotropic
# diagonal RWM within-temp move. That design is structurally unable to
# sample these RV posteriors and it FAILED the validation matrix even
# at 13× budget (cold chain frozen at K=89, e=0.835 on the TRIVIAL
# gen_rv_easy target; cold within-temp acceptance ≈ 3%; hottest swap
# acceptance ≈ 0):
#
#   1. A single walker's running (μ, σ) describes the trajectory of one
#      *stuck* particle, NOT the tempered distribution. The whitening
#      flow was therefore fit on garbage statistics and mapped swap
#      proposals into the wrong mode.
#   2. Isotropic diagonal RWM cannot navigate the curved, scale-coupled
#      (K, e=√(se²+sc²), sesinw, secosw, P, Tp) geometry of a Keplerian
#      posterior. Step-size adaptation toward 25% can't fix a *shape*
#      mismatch.
#   3. With one walker per temperature, a swap can only exchange two
#      frozen points — there is no population for the truth mode to
#      propagate down the ladder into.
#
# The fix is to give each temperature a POPULATION of walkers and move
# them with the affine-invariant Goodman-Weare stretch (Vousden+ 2016,
# exactly as the validated `sample_pt_emcee`), which is naturally
# scale/rotation-equivariant and so handles the curved geometry. With
# a real ensemble the per-temperature (μ, σ) are meaningful estimates
# of the tempered distribution, so the whitening flow — the defining
# feature of THIS sampler — finally whitens correctly and the
# flow-coupled swaps actually move probability mass between temps.
#
# So the engine is: ENSEMBLE-per-temperature + tempered stretch within
# temp + NF(whitening)-coupled swaps between adjacent temps. The
# whitening flow is what distinguishes this from plain pt_emcee.
#
# The whitening flow's Jacobian is a constant Π_d σ_{k+1,d} / σ_{k,d},
# so the M-H ratio for a whitened swap is:
#
#   log α_swap = β_k · L(T_k^{-1}(x_{k+1})) + β_{k+1} · L(T_k(x_k))
#              − β_k · L(x_k) − β_{k+1} · L(x_{k+1})
#              + (Δlog π_prior)
#              + log |det J(T_k)| + log |det J(T_k^{-1})|
#
# The two Jacobian terms cancel: log|det J(T_k)| = -log|det J(T_k^{-1})|.
# So the M-H ratio reduces to a (tempered-)likelihood + prior difference
# at the transformed points.
#
# The per-temperature (μ, σ) are estimated from a sliding window over the
# recent walker ensemble. Standard identity swaps are used during warmup;
# whitened swaps kick in after `warmup_swaps` iterations.
#
# CAUTION (measured, HD 114762 / HD 159062 / HD 4747): the whitened swap is NOT an
# improvement. Its acceptance is ~8x LOWER than the identity swap it replaces
# (median 0.027 vs 0.22 on HD 4747), it loses to `pt_emcee` on every target and
# diagnostic, and with the flow off this sampler is `pt_emcee`. Prefer
# `pt_emcee`; the engine is kept only for reproducibility.
#
# Walkers live in bounded space (prior walls auto-reject), except that a
# full-circle angle's window is a chart, not a wall: halfway through and at
# the end of burn-in its seam is moved to the emptiest arc of the cold
# ensemble (`_pt_ensemble_recut!`, shared with pt_emcee; src/circular.jl).
# The ring buffer behind (μ, σ) is relabelled with the walkers and the moved
# coordinate's statistics refreshed, or the flow would whiten against the
# old chart -- a σ of ~π describing two lobes that are now one.

using Random
using Statistics: mean, std
using MCMCChains

export sample_pt_whitening, WhiteningPTResult

"""
    WhiteningPTResult

# Fields
- `chains::MCMCChains.Chains` — β=1 walkers post-burnin (walkers as chains)
- `log_evidence::Float64` — reddemcee H+/TI+/TI stack on the β-ladder, quoted
  with a hottest-rung head correction. Low adjacent swap acceptance and
  unsettled halves are flagged; broken inputs give `NaN` with a reason
- `evidence::EvidenceReport` — full TI / TI+ / SS+ / H+ evidence stack (raw)
- `acceptance_within::Vector{Float64}` — within-temp stretch acceptance per temp
- `acceptance_de::Vector{Float64}` — within-temp acceptance of the
  differential-evolution move per temp (`de_move`); NaN where none was proposed
- `acceptance_swap::Vector{Float64}` — adjacent-temp swap rate per pair
- `betas::Vector{Float64}`
- `n_evals::Int`
- `whitening_active_after::Int` — iteration after which whitening swaps started
- `drift` — the collective-drift check of the β=1 ensemble
  ([`ensemble_drift`](@ref)), or `nothing` when the run was too short to test
- `n_burnin_used::Int` — the steps before the recording began: `n_burnin`,
  plus the steps `trim_burnin` dropped
- `n_trimmed::Int` — the recorded (thinned) steps `trim_burnin` dropped
- `burnin_trim::NamedTuple` — the settling test, as in `PTemceeResult`
"""
struct WhiteningPTResult
    chains::MCMCChains.Chains
    log_evidence::Float64
    evidence::EvidenceReport
    acceptance_within::Vector{Float64}
    acceptance_de::Vector{Float64}
    acceptance_swap::Vector{Float64}
    betas::Vector{Float64}
    n_evals::Int
    whitening_active_after::Int
    drift::Union{Nothing, Dict{String, Any}}
    n_burnin_used::Int
    n_trimmed::Int
    burnin_trim::NamedTuple
end

"""
    sample_pt_whitening(target, data; kwargs...) -> WhiteningPTResult

NF-coupled PT with whitening (diagonal-Gaussian) swap proposals.
Ensemble-per-temperature variant: each temperature carries `n_walkers`
walkers moved by the tempered Goodman-Weare stretch move (as in
`sample_pt_emcee`); adjacent-temperature swaps use a diagonal-affine
*whitening* flow fit on the per-temperature walker ensemble, which is
the distinguishing feature of this sampler.

# Keywords
- `n_temps::Int=8` — temperature levels.
- `n_walkers::Int=40` — walkers per temperature (≥ `2·n_dim + 2`, even).
- `n_steps::Int=2000` — MCMC iterations.
- `n_burnin::Int=500` — burn-in discarded from posterior + evidence.
  Circular angles are re-charted at steps `n_burnin ÷ 2` and `n_burnin`, and
  every 50 steps through 3/4 of burn-in (as in `sample_pt_emcee`), moving
  `target.params.layout` and `target.transform` in place.
- `betas::Union{Nothing,Vector{Float64}}=nothing` — explicit β ladder
  (descending β[1]=1). Default: Vines+ 2023's `β_i = (1/√5)^i`, the same
  ladder `sample_pt_emcee` uses (geometric ladders give far more uniform
  swap acceptance than the old quadratic ladder, which over-resolved the
  hot end and starved the cold end).
- `swap_min::Real=0.05` — the least adjacent swap acceptance for
  `log_evidence` to be quoted (including the hottest-rung head).
- `stretch_a::Float64=2.0` — Goodman-Weare stretch parameter.
- `de_move::Real=DE_MOVE_DEFAULT` — as in `sample_pt_emcee`: per walker and
  step, the probability of a differential-evolution move in place of the
  stretch move (src/samplers/de_move.jl), on the same bounded coordinates and
  leaving held ones where they are. `0` is the stretch-only kernel, and draws
  exactly what it did.
- `proposal_scale::Real=0.05` — accepted for backward compatibility; the
  ensemble stretch move needs no global RWM step, so this is unused.
- `warmup_swaps::Int=200` — iterations before whitening kicks in; standard
  identity swap is used until enough ensemble samples accumulate to
  estimate (μ, σ).
- `whiten_window::Int=100` — sliding-window length (in steps) of recent
  walker draws used to estimate the per-temperature (μ, σ) the flow uses.
- `whiten_refresh::Int=10` — recompute the per-temperature (μ, σ) every
  this many steps (the tempered distributions drift slowly across a
  burned-in run, so a per-step recompute over the whole ring buffer is
  wasted work; refreshing every few steps keeps the flow current while
  cutting the dominant cost of the swap path).
- `init_strategy::Symbol=:prior` — walker initialization. Only `:prior` is
  implemented (each walker drawn from the prior, matching astroEMPEROR /
  pt_emcee); anything else is an `ArgumentError`.
- `seed::Int=1`
- `thin::Int=1`
- `show_progress::Bool=true`
- `node_flip::Real=0.1` — as in `sample_pt_emcee`: the tempered
  (Ω, ω) → (Ω + π, ω + π) move for astrometry-only planets
  (src/samplers/node_flip.jl). `0` disables it.
- `informed_init::Bool=false`, `period_jump_prob::Real=0.0` — opt-in, as in
  `sample_pt_emcee`: walkers start with each planet drawn from its residual
  periodogram's peaks and their aliases, and a period jump (an independence
  draw from that mixture, or a harmonic ratio) is offered per walker, step and
  planet with the tempered Metropolis-Hastings ratio
  (src/samplers/period_jump.jl). Off, the run draws exactly what it did.
- `burnin_hold = nothing`, `burnin_hold_frac::Real = 0.5` — as in
  `sample_pt_emcee`: every IAD jitter `sigma_iad_<instrument>` held at 0 for
  at least the first half of burn-in, until the β = 1 rung stops climbing, then
  drawn from its prior walker by walker, so the
  jitter cannot absorb the reflex before the orbit is found. `false` turns it
  off. The whitened swap maps a held coordinate to itself.
- `trim_burnin::Bool=false` — opt-in, as in `sample_pt_emcee`: drop the
  recorded steps during which β = 1 walkers were still settling into the main
  mode, from the draws and from the tempered evidence. The test runs on every
  run and only warns when the option is off. Here the walkers move in x, and
  the test reads their log densities there.
- `checkpoint=nothing` — path of a state file. The sampler writes its whole
  state there (every rung's walkers, every RNG stream, the whitening ring
  buffer and its (μ, σ), the step whitening started, the counters, the evidence
  accumulators, the circular windows and the kept draws) at the end of the run
  and every `checkpoint_interval` seconds during it, replacing the file
  atomically. `run_job` sets it to `pt_whitening_state.jls` in `output_dir`
  unless the job gives one.
- `checkpoint_interval::Real=900` — seconds between checkpoints during the run.
- `resume::Bool=false` — continue from `checkpoint` instead of initialising:
  a run that was killed, or a finished one that needs more steps. `n_steps` is
  the new TOTAL, counted from the start of the original run; the draws already
  kept stay, and the new ones are appended. The continuation is bit-identical to
  an uninterrupted run of `n_steps`, at any thread count. Refused, with the
  differences listed, if the checkpoint came from different data (any field,
  astrometry and `t_ref` included), priors, parameters, `n_walkers`, `n_temps`,
  `betas`, `n_burnin`, `thin`, `seed`, `stretch_a`, `de_move`, `node_flip` (when a planet
  can flip) or whitening settings (`warmup_swaps`, `whiten_window`,
  `whiten_refresh`).
"""
@checkpoint_signals function sample_pt_whitening(
    target::NereusTarget,
    data::Data;
    n_temps::Int = 8,
    n_walkers::Int = 40,
    n_steps::Int = 2000,
    n_burnin::Int = 500,
    betas::Union{Nothing,AbstractVector} = nothing,
    swap_min::Real = 0.05,
    stretch_a::Real = 2.0,
    de_move::Real = DE_MOVE_DEFAULT,
    proposal_scale::Real = 0.05,
    warmup_swaps::Int = 200,
    whiten_window::Int = 100,
    whiten_refresh::Int = 10,
    init_strategy::Symbol = :prior,
    seed::Int = 1,
    thin::Int = 1,
    show_progress::Bool = true,
    node_flip::Real = 0.1,
    informed_init::Bool = false,
    period_jump_prob::Real = 0.0,
    burnin_hold = nothing,
    burnin_hold_frac::Real = 0.5,
    trim_burnin::Bool = false,
    checkpoint::Union{Nothing,AbstractString,Symbol} = nothing,
    checkpoint_interval::Real = 900.0,
    resume::Bool = false,
)
    _check_burnin("pt_whitening", n_steps, n_burnin; thin, checkpoint)
    @warn "sample_pt_whitening is deprecated: its whitened swap accepts about " *
          "8x less often than the identity swap (median 0.027 vs 0.22 on a " *
          "measured RV + astrometry target) and it is beaten by `pt_emcee` on " *
          "every diagnostic. Use `pt_emcee` (name: \"pt_emcee\"). The engine is " *
          "kept, not removed." maxlog = 1
    # JSON config delivers floats-as-Int and arrays-as-JSON3.Array;
    # normalize both.
    stretch_a      = Float64(stretch_a)
    p_de           = _de_check(de_move)
    node_flip      = Float64(node_flip)
    0 <= node_flip <= 1 || throw(ArgumentError(
        "node_flip is a probability; got $node_flip"))
    # Informed starts and the period jump (src/samplers/period_jump.jl).
    p_pj = _period_jump_check(period_jump_prob)
    # Accepted for symmetry with pt_emcee, but every walker is drawn from the
    # prior: `:pathfinder` used to be taken and silently ignored.
    init_strategy === :prior || throw(ArgumentError(
        "sample_pt_whitening draws every walker from the prior; init_strategy " *
        "must be :prior, got :$init_strategy"))
    ck_path = checkpoint === nothing ? nothing : String(checkpoint)
    resume && ck_path === nothing && throw(ArgumentError(
        "resume = true needs `checkpoint`, the state file to continue from"))
    proposal_scale = Float64(proposal_scale)   # accepted, unused (ensemble move)
    betas = betas === nothing ? nothing : collect(Float64, betas)
    params = target.params
    layout = params.layout
    n_dim = length(layout.unfrozen_idx)
    unfrozen_idx = layout.unfrozen_idx

    # Goodman-Weare: each half ≥ n_dim+1 walkers, total even.
    # Bind ONCE. This used to be `n_walkers_eff = ...` followed by
    # `n_walkers_eff += 1`, and `refresh_whiten_stats!` closes over it — a
    # reassigned captured variable is boxed into a `Core.Box`, so the
    # innermost accumulation of an O(n_temps·n_dim·window·n_walkers) kernel
    # ran Any-typed. Assigning exactly once keeps it an Int.
    _nw_raw = max(n_walkers, 2 * n_dim + 2)
    n_walkers_eff = isodd(_nw_raw) ? _nw_raw + 1 : _nw_raw

    # Default ladder: β[1]=1 (cold) geometric down to a hot chain.
    # Geometric (1/√5)^i. NOTE: this is NOT pt_emcee's current ladder (that one
    # has a `beta_min` floor and a larger default n_temps), so this sampler is
    # not validated against it. The old
    # quadratic `1 - (i/(n-1))²` ladder packed the steps at the hot end
    # and left a large β-gap at the cold end, so the cold chain was
    # effectively decoupled (swap accept ~0 with the hottest pair).
    βs = betas === nothing ?
         Float64[(1 / sqrt(5))^i for i in 0:(n_temps - 1)] :
         copy(betas)
    @assert all(b -> 0.0 <= b <= 1.0, βs)
    @assert issorted(βs; rev = true)
    length(βs) == n_temps || throw(ArgumentError(
        "Provided `betas` has length $(length(βs)), expected $n_temps"))

    # Node flip for astrometry-only planets (src/samplers/node_flip.jl). Walkers
    # here are plain bounded space, so no log-scale dimension to exclude.
    flips = node_flip > 0 ? node_flips(params, data) : NodeFlip[]
    # The period jump's planets (src/samplers/period_jump.jl); `nothing` when off.
    pj_plan = p_pj > 0 ? period_jump_plan(params, data) : nothing
    if pj_plan !== nothing && isempty(pj_plan.planets)
        @warn "pt_whitening: period_jump_prob = $p_pj but no planet can take the " *
              "jump (it needs a sampled period, an RV amplitude and RV data, and not " *
              "the :a_driven parametrization); it is off."
        pj_plan = nothing
    end
    # Coordinates held early in burn-in (src/samplers/burnin_hold.jl). Walkers
    # live in x, so the held value is stored exactly and the stretch leaves it
    # (every walker shares it); `is_held` is cleared at the release.
    hold = _burnin_hold(params, burnin_hold, burnin_hold_frac, n_burnin;
                        forbid = vcat(reduce(vcat, (vcat(f.shift, f.negate) for f in flips);
                                             init = Int[]),
                                      pj_plan === nothing ? Int[] : _period_jump_dims(pj_plan)),
                        sampler = "pt_whitening")
    is_held = falses(n_dim)
    is_held[hold.dims] .= true
    hold_med = Ref(NaN)                 # the β = 1 median log L at the last pass

    # --- Checkpoint / resume (src/checkpoint.jl) ------------------------
    # On resume the saved state replaces initialisation below and is put back
    # just before the main loop, which then carries on from step `step0 + 1`.
    # `proposal_scale` is left out: it is not read. So is `init_strategy`,
    # which has one legal value. `node_flip` is left out when no planet can
    # flip, so it enters as the rate in effect.
    ck_fp = run_fingerprint(params, data; n_temps, n_walkers = n_walkers_eff,
        n_burnin, thin, seed, stretch_a, betas = copy(βs), warmup_swaps,
        whiten_window = max(whiten_window, 1), whiten_refresh,
        node_flip = isempty(flips) ? 0.0 : node_flip, _burnin_hold_fp(hold, params)...,
        _de_fp(p_de)..., _period_jump_fp(pj_plan === nothing ? 0.0 : p_pj)...)
    ck = resume ? read_checkpoint(ck_path, "pt_whitening", ck_fp;
        cold_capacity = _pt_cold_capacity(n_steps, n_burnin, thin, n_walkers_eff)) : nothing
    step0 = ck === nothing ? 0 : ck.step::Int
    step0 <= n_steps || throw(ArgumentError(
        "the checkpoint is at step $step0; n_steps = $n_steps would end before it"))

    # Buffers are keyed by CHUNK, never by `Threads.threadid()`: the id spans
    # every threadpool while `Threads.nthreads()` counts only the default one,
    # so `thread_theta[threadid()]` overran this vector on stock Julia >= 1.12
    # (see src/threading.jl). `n_slots` sizes every buffer a threaded loop in
    # this function indexes — the init sweep and the stretch half-steps below,
    # and `thread_proposal` doubles as the node-flip sweep's scratch
    # (src/samplers/node_flip.jl), which chunks by its length.
    n_slots         = _nthread_chunks()
    thread_theta    = [Theta{Float64}(params) for _ in 1:n_slots]
    # Per-slot PTWorkspace → ws-aware likelihood (no per-call GC + caches).
    thread_ws       = [PTWorkspace(params, params.config.max_kplanet,
                                   length(params.config.noise_models);
                                   n_obs = length(data.t_rv), n_phot = length(data.t_phot))
                       for _ in 1:n_slots]
    thread_proposal = [Vector{Float64}(undef, n_dim) for _ in 1:n_slots]
    rng_master      = MersenneTwister(seed)

    # Evaluate (log_prior_bounded, log_like) at a BOUNDED-space point `x`
    # using slot-local Theta. Returns (-Inf, -Inf) outside the prior
    # support — caller treats this as an automatic M-H reject. log_like
    # includes external priors per Nereus convention so they get
    # tempered too (matches pt_emcee / in-house PT).
    @inline function eval_bounded!(x::AbstractVector{Float64}, slot::Int)
        theta = thread_theta[slot]
        wb = thread_ws[slot]
        @inbounds for (j, idx) in enumerate(unfrozen_idx)
            theta.values[idx] = x[j]
        end
        lp = log_prior(theta)
        isfinite(lp) || return (-Inf, -Inf)
        ll = rv_log_likelihood(theta, data, wb) +
             transit_log_likelihood(theta, data, wb) +
             tomogram_log_likelihood(theta, data, wb)
        return (lp, ll)
    end

    # State: ensemble of n_walkers_eff walkers per temperature, bounded
    # space. logL/logπ caches per (temp, walker).
    state    = Array{Float64,3}(undef, n_temps, n_walkers_eff, n_dim)
    logL_arr = fill(-Inf, n_temps, n_walkers_eff)
    logπ_arr = fill(-Inf, n_temps, n_walkers_eff)

    # --- Initialize walkers in BOUNDED space (threaded) --------------
    # `:prior` draws each walker independently from the prior (astro-
    # EMPEROR style): lots of dispersion means some walkers reliably land
    # near the high-likelihood region, and stretch + swap-down carry that
    # to the cold chain.
    init_seeds  = rand(rng_master, UInt64, n_temps * n_walkers_eff)
    # Informed starts (`informed_init`, src/samplers/period_jump.jl).
    init_plan = informed_init && ck === nothing ? informed_init_plan(params, data) : nothing
    if init_plan !== nothing && all(S -> S === nothing, init_plan.setups)
        @warn "pt_whitening: informed_init found no residual-periodogram peak for " *
              "any planet; walkers start from the prior."
        init_plan = nothing
    end
    # One chunk of tasks per slot, so `slot` is a plain loop counter and the
    # buffers cannot be shared between tasks however the scheduler moves
    # them. `:static` is kept for the 1:1 chunk-to-thread mapping, but the
    # buffers no longer depend on it.
    # On resume no walker is drawn: the loop gets no chunks, and the saved
    # walkers and rng_master (whose draw of `init_seeds` above is undone by the
    # restore) are put back before the main loop.
    init_chunks = _chunk_ranges(ck === nothing ? n_temps * n_walkers_eff : 0, n_slots)
    Threads.@threads :static for slot in 1:length(init_chunks)
        for task_idx in init_chunks[slot]
            t = (task_idx - 1) ÷ n_walkers_eff + 1
            w = (task_idx - 1) % n_walkers_eff + 1
            rng = MersenneTwister(init_seeds[task_idx])
            for _ in 1:200
                xb = _draw_from_prior(target, rng; transit_jitter_start = true)
                if init_plan !== nothing
                    th = thread_theta[slot]
                    @inbounds for (d, idx) in enumerate(unfrozen_idx)
                        th.values[idx] = xb[d]
                    end
                    _informed_init_draw!(th, init_plan, data, rng)
                    @inbounds for (d, idx) in enumerate(unfrozen_idx)
                        xb[d] = th.values[idx]
                    end
                end
                @inbounds for d in 1:n_dim
                    state[t, w, d] = xb[d]
                end
                # Every walker of every rung starts at the held value.
                @inbounds for (d, v) in zip(hold.dims, hold.values)
                    state[t, w, d] = v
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

    # --- Per-temperature whitening (μ, σ) over a sliding window -------
    # Ring buffer of the last `whiten_window` *steps* of the FULL walker
    # ensemble per temperature, so (μ, σ) estimate the tempered
    # distribution (not a single stuck trajectory). Storing per (temp,
    # buffer-slot, walker, dim) keeps the running mean/std cheap to
    # recompute and robust to walker swaps.
    win = max(whiten_window, 1)
    ring = Array{Float64,4}(undef, n_temps, win, n_walkers_eff, n_dim)
    ring_count = zeros(Int, n_temps)      # how many steps stored (≤ win)
    ring_head  = zeros(Int, n_temps)      # next slot to write (0-based)
    μ_w = zeros(Float64, n_temps, n_dim)
    σ_w = ones(Float64,  n_temps, n_dim)

    @inline function push_ring!(t::Int)
        slot = ring_head[t] + 1
        @inbounds for w in 1:n_walkers_eff, d in 1:n_dim
            ring[t, slot, w, d] = state[t, w, d]
        end
        ring_head[t] = slot % win
        ring_count[t] = min(ring_count[t] + 1, win)
    end

    # Recompute (μ, σ) of coordinate `d` at temperature `t` from the ring
    # buffer ensemble. Per coordinate so a circular re-cut can refresh just
    # the one it relabelled.
    function refresh_whiten_dim!(t::Int, d::Int)
        nc = ring_count[t]
        nc < 1 && return
        ntot = nc * n_walkers_eff
        s1 = 0.0
        @inbounds for s in 1:nc, w in 1:n_walkers_eff
            s1 += ring[t, s, w, d]
        end
        m = s1 / ntot
        s2 = 0.0
        @inbounds for s in 1:nc, w in 1:n_walkers_eff
            δ = ring[t, s, w, d] - m
            s2 += δ * δ
        end
        v = ntot > 1 ? s2 / (ntot - 1) : 0.0
        @inbounds μ_w[t, d] = m
        # Floor σ so the flow never collapses a coordinate (which
        # would map every proposal to μ and kill the swap).
        @inbounds σ_w[t, d] = sqrt(max(v, 1e-12))
        return
    end

    # Recompute (μ, σ) per temperature from the ring buffer ensemble.
    function refresh_whiten_stats!(t::Int)
        for d in 1:n_dim
            refresh_whiten_dim!(t, d)
        end
    end

    # Circular re-cut (see `_pt_ensemble_recut!` in pt_emcee.jl). The ring
    # holds past positions of every rung, so relabel its filled slots for
    # each moved coordinate (slots 1:ring_count[t] -- the ring fills in
    # order before it wraps) and refresh that coordinate's (μ, σ). The other
    # coordinates keep their statistics and their refresh cadence. Polar
    # angles' charts move with the full-circle ones (`seam_indices`).
    circ        = seam_indices(params)
    recut_moved = Dict{String,NTuple{2,Float64}}()
    function recut_whitening!()
        for d in _pt_ensemble_recut!(state, params, circ, (target.transform,),
                                     recut_moved)
            lo, hi = bounds(layout.unfrozen_priors[d])
            for t in 1:n_temps
                @inbounds for s in 1:ring_count[t], w in 1:n_walkers_eff
                    ring[t, s, w, d] = circular_relabel(ring[t, s, w, d], lo, hi)
                end
                refresh_whiten_dim!(t, d)
            end
        end
    end
    # A cyclic inclination is folded to [0, π] on the same schedule
    # (src/circular.jl), and under the stellar spin flip (`spin_flip`) every
    # point is put in one representative of the spin, the axis chosen from the
    # cold rung: the walkers, and the ring's filled slots so the whitening
    # (μ, σ) describe the one representative the walkers are in.
    cinc = cyclic_inclination_indices(params)
    sflip = spin_flip(params)
    fold_dims = sflip === nothing ? cinc : union(cinc, sflip.lams)
    function fold_whitening!()
        fold_cyclic_inclinations!(state, params; idx = cinc, sf = sflip,
                                  decide_from = view(state, 1, :, :))
        for t in 1:n_temps
            fold_cyclic_inclinations!(view(ring, t, 1:ring_count[t], 1:n_walkers_eff, :),
                                      params; idx = cinc, sf = sflip)
            for d in fold_dims
                refresh_whiten_dim!(t, d)
            end
        end
    end

    # Dedicated swap scratch (serial swap loop runs AFTER the threaded
    # stretch half-steps, so single-threaded buffers are race-free).
    swap_buf_k   = Vector{Float64}(undef, n_dim)
    swap_buf_kp1 = Vector{Float64}(undef, n_dim)

    # --- Sample storage (β=1, post-burnin, thinned; bounded space) ---
    n_keep_per_walker = max(0, cld(n_steps - n_burnin, thin))
    n_keep_total      = n_keep_per_walker * n_walkers_eff
    samples = _pt_cold_buffer(ck === nothing ? nothing : ck.samples,
                              max(n_keep_total, 1), n_dim)::Matrix{Float64}
    lp_samples = _pt_cold_buffer(ck === nothing ? nothing : ck.lp_samples,
                                 max(n_keep_total, 1))::Vector{Float64}
    keep_idx = 0

    # reddemcee TI+/SS+/H+ accumulators (same evidence stack as pt_emcee).
    evidence_acc = EvidenceAccumulator(length(βs); keep_blocks = false)
    # The same sums in blocks of recorded steps, for the evidence of the steps a
    # burn-in trim keeps (`trim_burnin`, src/samplers/burnin_trim.jl).
    ev_blocks = DiskEvidenceBlocks(thin; checkpoint = ck_path)

    accept_within  = zeros(Float64, n_temps)
    propose_within = zeros(Int, n_temps)
    # The DE move's tally per rung (`de_move`; the two above count the stretch
    # alone), and ε's scale per rung and coordinate (src/samplers/de_move.jl).
    de_proposed    = zeros(Int, n_temps)
    de_accepted    = zeros(Int, n_temps)
    de_prop_temp   = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    de_acc_temp    = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    de_scale       = zeros(n_temps, n_dim)
    accept_swap    = zeros(Float64, n_temps - 1)
    propose_swap   = zeros(Int, n_temps - 1)
    # the same over the kept draws (steps after burn-in; src/samplers/ladder_adapt.jl)
    accept_swap_s  = zeros(Float64, n_temps - 1)
    propose_swap_s = zeros(Int, n_temps - 1)
    n_evals_atomic = Threads.Atomic{Int}(n_temps * n_walkers_eff)
    accept_temp    = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    propose_temp   = [Threads.Atomic{Int}(0) for _ in 1:n_temps]

    # Pre-built (temp, walker) task lists for the two stretch half-steps.
    half = n_walkers_eff ÷ 2
    tasks_h1 = Vector{Tuple{Int,Int}}(undef, n_temps * half)
    tasks_h2 = Vector{Tuple{Int,Int}}(undef, n_temps * (n_walkers_eff - half))
    let i1 = 0, i2 = 0
        for t in 1:n_temps
            for w in 1:half;                   i1 += 1; tasks_h1[i1] = (t, w); end
            for w in (half + 1):n_walkers_eff; i2 += 1; tasks_h2[i2] = (t, w); end
        end
    end

    # Tempered Goodman-Weare stretch half-step (affine-invariant within
    # temp). Identical move to the validated sample_pt_emcee.
    # Per-walker RNGs (see the same fix in sample_pt_emcee): a per-thread
    # stream makes the chain depend on the thread count at fixed seed.
    rngs_h1 = [MersenneTwister(_walker_seed(seed, 1, i)) for i in 1:length(tasks_h1)]
    rngs_h2 = [MersenneTwister(_walker_seed(seed, 2, i)) for i in 1:length(tasks_h2)]

    # Node flip (`flips` is built above, for the fingerprint).
    rngs_flip = isempty(flips) ? MersenneTwister[] :
        [MersenneTwister(_walker_seed(seed, 5, i)) for i in 1:(n_temps * n_walkers_eff)]
    flip_prop_temp = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    flip_acc_temp  = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    flip_proposed  = zeros(Int, n_temps)
    flip_accepted  = zeros(Int, n_temps)
    flip_eval(buf, t, w, slot) = eval_bounded!(buf, slot)
    # Period jump (`period_jump_prob`), as in sample_pt_emcee; walkers here move
    # on the raw parameters (no flat scale).
    rngs_pj = pj_plan === nothing ? MersenneTwister[] :
        [MersenneTwister(_walker_seed(seed, 6, i)) for i in 1:(n_temps * n_walkers_eff)]
    pj_thetas = pj_plan === nothing ? Theta{Float64}[] :
        [Theta{Float64}(params) for _ in 1:n_slots]
    pj_ref = Theta{Float64}(params)
    pj_prop_temp = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    pj_acc_temp  = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    pj_proposed  = zeros(Int, n_temps)
    pj_accepted  = zeros(Int, n_temps)

    function do_half_step!(tasks::Vector{Tuple{Int,Int}}, active_half::Symbol)
        partner_lo = active_half === :h1 ? half + 1 : 1
        partner_hi = active_half === :h1 ? n_walkers_eff : half
        task_rngs  = active_half === :h1 ? rngs_h1 : rngs_h2
        # Chunk-keyed like the init sweep above: `slot` indexes
        # `thread_proposal` as a plain loop counter, independent of the
        # thread count and immune to `:static`'s task-migration risk.
        chunks = _chunk_ranges(length(tasks), n_slots)
        # The dimensions the stretch scales: a held coordinate is shared by the
        # whole ensemble, so the move leaves it and the Jacobian is z^(m - 1).
        n_move = n_dim - count(is_held)
        p_de > 0 && _de_spread!(de_scale, state, partner_lo, partner_hi)
        Threads.@threads :static for slot in 1:length(chunks)
            for task_idx in chunks[slot]
                t, w = tasks[task_idx]
                β = βs[t]
                trng = task_rngs[task_idx]
                buf  = thread_proposal[slot]

                if _de_chosen(trng, p_de)
                    # Differential evolution (src/samplers/de_move.jl), on the
                    # stretch's coordinates; a held one stays. No Jacobian.
                    j, k = _de_pair(trng, partner_lo, partner_hi)
                    γ = _de_gamma(trng, _de_gamma0(n_move))
                    _de_fill!(buf, state, t, w, j, k, γ, de_scale, is_held, trng)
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
        Threads.atomic_add!(n_evals_atomic, length(tasks))
    end

    # The end of `burnin_hold`, as in sample_pt_emcee: every walker of every
    # rung draws its held coordinates from their priors and is evaluated there;
    # one none of 100 draws gives a finite density for keeps the held value.
    # The ring's history of a held coordinate is a single value, so it is
    # overwritten with the drawn ones and that coordinate's (μ, σ) refreshed.
    function release_hold!()
        fill!(is_held, false)
        n_tot = n_temps * n_walkers_eff
        rel_seeds = rand(rng_master, UInt64, n_tot)
        rel_chunks = _chunk_ranges(n_tot, n_slots)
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
                    _burnin_hold_draw!(buf, hold, layout.unfrozen_priors, rng)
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
        for t in 1:n_temps, d in hold.dims
            @inbounds for s in 1:ring_count[t], w in 1:n_walkers_eff
                ring[t, s, w, d] = state[t, w, d]
            end
            refresh_whiten_dim!(t, d)
        end
        return nothing
    end

    whitening_active_after = -1

    # --- Resume: put the saved run back exactly as it stopped ----------
    # In place throughout: the closures above captured these arrays, and
    # rebinding a captured variable would box it. (μ, σ) are saved, not
    # recomputed: they are refreshed only every `whiten_refresh` steps, so
    # between refreshes they lag the ring.
    if ck !== nothing
        state .= ck.state; logπ_arr .= ck.logπ; logL_arr .= ck.logL
        copy!(rng_master, ck.rng_master)
        foreach(copy!, rngs_h1, ck.rngs_h1); foreach(copy!, rngs_h2, ck.rngs_h2)
        foreach(copy!, rngs_flip, ck.rngs_flip)
        if pj_plan !== nothing
            foreach(copy!, rngs_pj, ck.rngs_pj)
            pj_plan.setups .= ck.pj_setups
            pj_proposed .= ck.pj_proposed; pj_accepted .= ck.pj_accepted
        end
        ring[:, 1:size(ck.ring, 2), :, :] .= ck.ring
        ring_count .= ck.ring_count; ring_head .= ck.ring_head
        μ_w .= ck.μ_w; σ_w .= ck.σ_w
        whitening_active_after = ck.whitening_active_after::Int
        accept_within .= ck.accept_within; propose_within .= ck.propose_within
        accept_swap .= ck.accept_swap; propose_swap .= ck.propose_swap
        # absent in older checkpoints: the kept-draw counts then start at the resume
        hasproperty(ck, :accept_swap_s) && (accept_swap_s .= ck.accept_swap_s;
                                            propose_swap_s .= ck.propose_swap_s)
        flip_proposed .= ck.flip_proposed; flip_accepted .= ck.flip_accepted
        hasproperty(ck, :de_proposed) && (de_proposed .= ck.de_proposed;
                                          de_accepted .= ck.de_accepted)
        n_evals_atomic[] = ck.n_evals::Int
        keep_idx = ck.keep_idx::Int
        for f in fieldnames(EvidenceAccumulator)
            setfield!(evidence_acc, f, getfield(ck.evidence, f))
        end
        _evidence_blocks_restore!(ev_blocks, ck, evidence_acc, n_burnin)
        # Windows the saved walkers live in (moved by the burn-in re-cut), with
        # the bounds exactly as saved. `set_circular_window!` sets hi = lo +
        # span, and once a window has moved twice that sum can round an ulp off
        # the hi the run used, changing the Uniform density -log(hi - lo) in its
        # last bit; the saved hi is written over it in the places it sets.
        for (nm, (lo, hi)) in ck.windows
            d = findfirst(==(nm), layout.unfrozen_names)::Int
            set_circular_window!(params, d, lo; transforms = (target.transform,))
            if layout.unfrozen_priors[d].hi != hi
                layout.unfrozen_priors[d] = _rewindow(layout.unfrozen_priors[d], lo, hi)
                layout.packed_priors.uppers[d] = hi
                target.transform isa PackedTransforms &&
                    (target.transform.uppers[d] = hi)
            end
        end
        merge!(recut_moved, ck.recut_moved)
        # The spin-flip axis the saved walkers were canonicalised by (src/circular.jl).
        hasproperty(ck, :spin_axis) && (params.layout.spin_axis .= ck.spin_axis)
        # Past the release, the saved walkers carry their own values.
        if hasproperty(ck, :hold_on)
            ck.hold_on || fill!(is_held, false)
            hold_med[] = ck.hold_med
        else
            step0 >= hold.step && fill!(is_held, false)
        end
    end
    # All resume fields have been restored; release the saved draw buffers.
    ck = nothing
    resume && GC.gc()   # the restored draws are the size of the run; free them before it allocates more
    last_ck = time()
    show_progress && any(is_held) &&
        _burnin_hold_info("pt_whitening", hold, params, n_burnin)

    pb = ProgressBar("pt_whitening"; total = n_steps, enabled = show_progress,
                     start = step0)

    for step in (step0 + 1):n_steps
        # The period jump's setups: refreshed through burn-in, then fixed.
        if pj_plan !== nothing && _period_jump_refresh_due(step, n_burnin)
            _period_jump_refresh!(pj_plan, _pj_best_cold!(pj_ref, state, logπ_arr,
                                  logL_arr, unfrozen_idx, nothing), data)
        end
        # ---- Within-temp ensemble stretch (two half-steps) ----------
        do_half_step!(tasks_h1, :h1)
        do_half_step!(tasks_h2, :h2)
        @inbounds for t in 1:n_temps
            propose_within[t] += Threads.atomic_xchg!(propose_temp[t], 0)
            accept_within[t]  += Threads.atomic_xchg!(accept_temp[t],  0)
            de_proposed[t]    += Threads.atomic_xchg!(de_prop_temp[t], 0)
            de_accepted[t]    += Threads.atomic_xchg!(de_acc_temp[t],  0)
        end

        # ---- Node flip (threaded; astrometry-only planets) -----------
        # Before the ring push, so (μ, σ) see the ensemble the flip left.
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

        # ---- Period jump (threaded; src/samplers/period_jump.jl) -------
        if pj_plan !== nothing
            Threads.atomic_add!(n_evals_atomic,
                _period_jump_sweep!(flip_eval, state, logπ_arr, logL_arr, βs, pj_plan,
                                    data, p_pj, rngs_pj, thread_proposal, pj_thetas,
                                    unfrozen_idx, nothing, pj_prop_temp, pj_acc_temp))
            @inbounds for t in 1:n_temps
                pj_proposed[t] += Threads.atomic_xchg!(pj_prop_temp[t], 0)
                pj_accepted[t] += Threads.atomic_xchg!(pj_acc_temp[t],  0)
            end
        end

        # ---- Update sliding-window whitening statistics -------------
        for t in 1:n_temps
            push_ring!(t)
        end

        # ---- Swap moves: whitening flow -----------------------------
        # Use standard identity swaps until enough ensemble samples
        # accumulate. Once active, propose y_k = T_k(x_k),
        # y_{k+1} = T_k^{-1}(x_{k+1}) where T_k is the diagonal-affine
        # whitening map built from the per-temperature ensemble (μ, σ).
        # Diagonal-affine has a constant log-det Jacobian that CANCELS
        # between forward and inverse, so the M-H ratio reduces to the
        # tempered-likelihood + prior difference at the transformed
        # points.
        use_whitening = step > warmup_swaps && all(>(1), ring_count)
        if use_whitening
            # Refresh the per-temperature (μ, σ) only every
            # `whiten_refresh` steps (and on the first activation). The
            # tempered distributions drift slowly, so recomputing the
            # ring-buffer statistics every step is the dominant wasted
            # cost; a few-step cadence keeps the flow current.
            if whitening_active_after == -1 ||
               (step - whitening_active_after) % whiten_refresh == 0
                for t in 1:n_temps
                    refresh_whiten_stats!(t)
                end
            end
            if whitening_active_after == -1
                whitening_active_after = step
            end
        end

        @inbounds for t in 1:(n_temps - 1)
            # Pick a random walker in each of the two temperatures to
            # attempt to swap (ensemble swap, as in pt_emcee).
            w   = rand(rng_master, 1:n_walkers_eff)
            w2  = rand(rng_master, 1:n_walkers_eff)
            propose_swap[t] += 1
            step > n_burnin && (propose_swap_s[t] += 1)

            if use_whitening
                buf_k   = swap_buf_k
                buf_kp1 = swap_buf_kp1
                @inbounds for d in 1:n_dim
                    if is_held[d]
                        # Held (`burnin_hold`): the identity, so it stays put.
                        buf_k[d]   = state[t,     w,  d]
                        buf_kp1[d] = state[t + 1, w2, d]
                        continue
                    end
                    σk   = σ_w[t,     d]
                    σkp1 = σ_w[t + 1, d]
                    s_fwd = σkp1 / σk
                    s_bwd = σk   / σkp1
                    buf_k[d]   = μ_w[t + 1, d] + s_fwd * (state[t,     w,  d] - μ_w[t,     d])
                    buf_kp1[d] = μ_w[t,     d] + s_bwd * (state[t + 1, w2, d] - μ_w[t + 1, d])
                end
                lp_yk,  ll_yk  = eval_bounded!(buf_k,   1)
                lp_ykp, ll_ykp = eval_bounded!(buf_kp1, 1)
                Threads.atomic_add!(n_evals_atomic, 2)
                # Reject if either proposal lands out-of-support.
                (isfinite(lp_yk) && isfinite(lp_ykp)) || continue
                # This is a SWAP: the point mapped INTO rung t+1's scale
                # (buf_k = T(x_k)) lands at t+1, and the point mapped into
                # rung t's scale (buf_kp1 = T⁻¹(x_{k+1})) lands at t.
                # Writing each back to the rung it came from is not a swap —
                # it feeds every rung its NEIGHBOUR's width, which inflates
                # the cold marginal while leaving its median in place, and
                # it is not an involution, so detailed balance fails.
                # Measured on HD 4747 (16 temps, 40 walkers): the wrong
                # placement gave σ68(M_sec) = 0.0185 against a true 0.0008,
                # with 24/40 cold walkers off-mode.
                log_α = βs[t]     * (ll_ykp - logL_arr[t,     w])  +
                        βs[t + 1] * (ll_yk  - logL_arr[t + 1, w2]) +
                        (lp_ykp - logπ_arr[t,     w]) +
                        (lp_yk  - logπ_arr[t + 1, w2])
                if log(rand(rng_master)) < log_α
                    for d in 1:n_dim
                        state[t,     w,  d] = buf_kp1[d]
                        state[t + 1, w2, d] = buf_k[d]
                    end
                    logL_arr[t,     w]  = ll_ykp
                    logL_arr[t + 1, w2] = ll_yk
                    logπ_arr[t,     w]  = lp_ykp
                    logπ_arr[t + 1, w2] = lp_yk
                    accept_swap[t] += 1
                    step > n_burnin && (accept_swap_s[t] += 1)
                end
            else
                # Standard identity swap.
                Δβ = βs[t] - βs[t + 1]
                log_α = Δβ * (logL_arr[t + 1, w2] - logL_arr[t, w])
                if log(rand(rng_master)) < log_α
                    for d in 1:n_dim
                        tmp = state[t, w, d]
                        state[t,     w,  d] = state[t + 1, w2, d]
                        state[t + 1, w2, d] = tmp
                    end
                    lp_t = logπ_arr[t, w]; ll_t = logL_arr[t, w]
                    logπ_arr[t,     w]  = logπ_arr[t + 1, w2]
                    logπ_arr[t + 1, w2] = lp_t
                    logL_arr[t,     w]  = logL_arr[t + 1, w2]
                    logL_arr[t + 1, w2] = ll_t
                    accept_swap[t] += 1
                    step > n_burnin && (accept_swap_s[t] += 1)
                end
            end
        end

        # ---- Circular re-cut (serial; threads idle) ------------------
        # Same schedule as pt_emcee (`_pt_recut_due`): halfway through
        # burn-in to merge the two lobes of a seam-centred angle, every 50
        # steps through 3/4 of it so a mode found late is not held behind
        # the seam, and at the end to fix the chart for every recorded step.
        # logπ_arr / logL_arr stay valid (uniform prior, periodic likelihood).
        # Folded first (and spin-flipped), so the re-cut chooses λ's seam
        # from the representative the walkers end up in.
        !isempty(cinc) && _pt_recut_due(step, n_burnin) && fold_whitening!()
        if !isempty(circ) && _pt_recut_due(step, n_burnin)
            recut_whitening!()
        end

        # ---- End of `burnin_hold` (threaded; within burn-in) -----------
        any(is_held) && _burnin_hold_due!(hold_med, hold, step, n_burnin,
                                          view(logL_arr, 1, :),
                                          n_dim - length(hold.dims)) &&
            release_hold!()

        # ---- Post-burnin: record β=1 + feed evidence accumulator ----
        if step > n_burnin
            ev_blk = _evidence_block!(ev_blocks, step, n_burnin, n_temps)
            @inbounds for w in 1:n_walkers_eff
                logL_walker = view(logL_arr, :, w)
                update_evidence!(evidence_acc, logL_walker, βs)
                update_evidence!(ev_blk, logL_walker, βs)
            end
            if (step - n_burnin) % thin == 0
                @inbounds for w in 1:n_walkers_eff
                    keep_idx += 1
                    for d in 1:n_dim
                        samples[keep_idx, d] = state[1, w, d]
                    end
                    lp_samples[keep_idx] = logπ_arr[1, w] + logL_arr[1, w]
                end
            end
        end

        if show_progress
            total_props = sum(propose_within)
            total_acc   = sum(accept_within)
            acc_rate = total_props > 0 ? total_acc / total_props : 0.0
            update!(pb; n_done = step,
                fields = (:acc  => round(acc_rate, digits = 3),
                          :swap => let (a, n) = _swap_phase(accept_swap, propose_swap,
                                                            accept_swap_s, propose_swap_s)
                              round(sum(a) / max(sum(n), 1), digits = 3)
                          end,
                          :flow => use_whitening ? "on" : "off"))
        end

        # ---- Checkpoint: every `checkpoint_interval` s and on the last step
        # (src/checkpoint.jl); this sampler has no early stop ---------------
        # The ring is saved up to its filled depth (every rung holds the same
        # count); the slots past it are never read.
        signal_stop = _checkpoint_stop_requested(ck_path, step)
        if ck_path !== nothing && (signal_stop || step == n_steps ||
                                   time() - last_ck >= checkpoint_interval)
            write_checkpoint(ck_path, "pt_whitening", ck_fp, (; step,
                state, logπ = logπ_arr, logL = logL_arr, rng_master, rngs_h1,
                rngs_h2, rngs_flip, ring = ring[:, 1:maximum(ring_count), :, :],
                ring_count, ring_head, μ_w, σ_w, whitening_active_after,
                accept_within, propose_within, accept_swap, propose_swap,
                accept_swap_s, propose_swap_s,
                flip_proposed, flip_accepted, de_proposed, de_accepted,
                n_evals = n_evals_atomic[],
                keep_idx, samples = _CheckpointSlice(view(samples, 1:keep_idx, :)),
                lp_samples = _CheckpointSlice(view(lp_samples, 1:keep_idx)), evidence = evidence_acc,
                windows = circular_windows(params),
                spin_axis = copy(params.layout.spin_axis), recut_moved,
                hold_on = any(is_held), hold_med = hold_med[],
                evidence_blocks = _evidence_blocks_checkpoint(ev_blocks),
                _period_jump_ck(pj_plan, rngs_pj, pj_proposed, pj_accepted)...))
            signal_stop |= _checkpoint_signal_pending()
            last_ck = time()
        end
        _checkpoint_stop!(signal_stop, step, pb)
    end
    show_progress && finish!(pb)
    show_progress && _pt_recut_info("pt_whitening", recut_moved)
    show_progress && _node_flip_info("pt_whitening", flips, params, flip_proposed,
                                     flip_accepted)
    show_progress && pj_plan !== nothing &&
        _period_jump_info("pt_whitening", pj_plan, params, pj_proposed, pj_accepted)

    draws_end = keep_idx
    kept_samples = @view samples[1:draws_end, :]
    kept_lp = @view lp_samples[1:draws_end]

    # --- Walkers still settling into the main mode (`trim_burnin`), as in
    # sample_pt_emcee; the walkers move in x here, and so does the test
    # (src/samplers/burnin_trim.jl).
    n_burnin_used = min(n_burnin, n_steps)
    burnin_trim, n_trimmed = _pt_trim("pt_whitening", kept_samples, kept_lp,
        n_walkers_eff, n_dim - count(is_held); trim = trim_burnin,
        cuts = _evidence_cuts(ev_blocks, n_burnin, thin), n_burnin_used, thin,
        extend = nothing, circ = circular_indices(params),
        names = layout.unfrozen_names, show_progress)
    ev_acc = _evidence_with_batches(evidence_acc, ev_blocks)
    r0 = n_trimmed * n_walkers_eff
    if n_trimmed > 0
        keep_idx -= r0
        ev_acc = _evidence_from(ev_blocks, n_burnin + n_trimmed * thin + 1, n_temps)
        n_burnin_used += n_trimmed * thin
    end
    kept_samples = @view samples[(r0 + 1):draws_end, :]
    kept_lp = @view lp_samples[(r0 + 1):draws_end]

    # Collective drift of the cold ensemble, which R-hat cannot see (see
    # `ensemble_drift`); warns when it finds one. Read before releasing draws.
    drift = _pt_drift(kept_samples, keep_idx, n_walkers_eff, params; sampler = "pt_whitening",
                      de_move = p_de)

    # --- Output: walkers as separate chains (matches pt_emcee) ---------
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
    # ρ★ and (e, ω) beside ρ_circ and η (src/density.jl).
    chains = with_density_columns(chains, target.params)
    # The draw buffers and the replaced Chains cube each hold all draws.
    # Collect them before evidence work to halve the finalisation peak.
    GC.gc()

    # --- Evidence report (TI + TI+ + SS+ + H+) ------------------------
    ev_report = _with_halves(evidence_report(ev_acc, βs),
                             _evidence_halves(ev_blocks, n_burnin_used + 1, βs))
    log_z = isfinite(ev_report.hybrid[1]) ? ev_report.hybrid[1] :
            isfinite(ev_report.ti_plus[1]) ? ev_report.ti_plus[1] :
            ev_report.ti[1]

    acc_within = accept_within ./ max.(propose_within, 1)
    # over the kept draws: the ladder the posterior was sampled with
    acc_swap   = _swap_rates(_swap_phase(accept_swap, propose_swap,
                                         accept_swap_s, propose_swap_s)...)
    # Its only log Z is the tempered one: quoted only when the ladder can carry
    # it (`_tempered_quotable`, src/samplers/evidence.jl, as sample_pt_emcee).
    tq_ok, tq_why = _tempered_quotable(βs, acc_swap; swap_min, halves = ev_report.halves)
    if !(tq_ok && isfinite(log_z))
        @warn "sample_pt_whitening: no quotable log-evidence for this run: the " *
              "tempered stack is not quotable ($(tq_ok ? "it is not finite" : tq_why)). " *
              "log_evidence is NaN; check ladder inputs and run diagnostics." tempered = log_z
        log_z = NaN
    end
    return WhiteningPTResult(
        chains, log_z, ev_report, acc_within,
        _de_acceptance(de_accepted, de_proposed), acc_swap, βs,
        n_evals_atomic[], whitening_active_after, drift, n_burnin_used, n_trimmed,
        burnin_trim,
    )
end
