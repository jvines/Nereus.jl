# MoMS sampler — Mixtures of Mutually Singular distributions for trans-
# dimensional Bayesian variable selection (van den Bergh, Clyde,
# Raftery, Marsman, arXiv:2604.27791).
#
# Conceptually equivalent to RJMCMC with an identity dimension-map: each
# inactive planet sits at a designated "off" location β_off, and an add
# move proposes new planet parameters via a Gaussian random walk
# centered on β_off. A delete move resets to β_off. The Metropolis-
# Hastings acceptance ratio uses the standard fixed-dim form — no
# Jacobian, no auxiliary variables, no dimension-matching transformation.
#
# Departures from the paper that need acknowledging in any write-up:
#   1. **Trans-dim move is paper Algorithm 2**, with Robbins-Monro
#      scale adaptation per Eq. D1 (φ=0.75, target α_*=0.234 for
#      vector groups — the paper's univariate α_*=0.44 is the right
#      choice only for scalar β_i flips, see RGG 1997).
#   2. **Within-model kernel is NOT MoMS Algorithm 2 line 11** — the
#      paper does Gibbs on σ² and coefficients (requires conjugacy);
#      Nereus does slice sampling (`:slice`) or random-walk
#      Metropolis (`:rwm`) on the active-subset coordinates, both
#      black-box and target-agnostic. Cite Skilling 2003 / Neal 2003
#      for these, not the MoMS paper. The fixed-γ marginal is left
#      invariant by either kernel, so detailed balance of the joint
#      chain w.r.t. the spike-and-slab prior is preserved.
#   3. **Vector-valued groups**: paper does single-coefficient β_i
#      flips, Nereus flips entire planet blocks (5–7 dims per add
#      move). The Eq. D1 derivation extends straightforwardly to
#      vector flips with the multivariate target acceptance 0.234
#      (Roberts, Gelman, Gilks 1997).
#   4. **Always-on parameters**: paper has none, Nereus treats system
#      systematics (γ_inst, σ_inst, q1, q2, ρ_⋆, ...) as always-active
#      with arbitrary continuous priors. Eq. 6's M-H ratio is
#      invariant under marginalising out always-on coordinates because
#      the proposal density factorises and they appear identically on
#      both sides of the ratio.
#   5. **Non-zero off-values**: paper fixes β_off = 0, Nereus uses
#      a per-group off-value vector (typically near the prior median).
#      The M-H ratio is invariant under translation of off-values.
#
# Cite: van den Bergh, Clyde, Raftery, Marsman 2026, "Reversible Jump
# MCMC With No Regrets" (arXiv:2604.27791).

using Random
using MCMCChains

export sample_moms

"""
    sample_moms(target, data; td, kwargs...) -> (chains::MCMCChains.Chains,
                                                  evals::Int,
                                                  strategy::MoMSBirth)

Run a MoMS sampler for trans-dimensional inference. Returns the chain,
the total number of likelihood evaluations, and the (mutated) MoMSBirth
strategy carrying the adapted per-planet proposal scales — useful for
warm-starting a follow-up run.

# Required
- `target::NereusTarget` — the Bayesian target (`unconstrained=false`)
- `data::Data` — observation data
- `td::TransDimConfig` — trans-dim configuration. Any `birth_strategies`
  passed to `td` are ignored — `sample_moms` always uses MoMS proposals.

# Keywords
- `n_samples::Int = 5000` — posterior samples to store
- `n_warmup::Int  = 5000` — warmup iterations (adapt MoMS scales + slice
  widths)
- `seed::Int = 1`         — RNG seed
- `init_scale::Float64 = 0.3` — initial proposal scale as a fraction of
  prior width per slot
- `target_birth_accept::Float64 = 0.234` — Robbins-Monro target during
  warmup adaptation
- `inclusion_prior::Float64 = 0.5` — Bernoulli prior P(γ_k = 1) per planet,
  used in the spike-and-slab log-prior (Bayes factors between N_p
  configurations are unbiased only when this is set deliberately by the
  user; default 0.5 corresponds to a uniform prior over models).
- `n_scouts::Int = 16` — with a fixed set of planets (`td.planets = false`),
  each chain starts from the best-supported of this many prior draws, as in
  `sample_rjmcmc` (src/samplers/scouts.jl). `0` starts from one draw.
- `checkpoint=nothing` — path of a state file. The sampler writes its whole
  state there (the chain's position and model indicators, the RNG, the MoMS
  proposal scales and off-values, the within-model RWM scales and likelihood
  caches, the adaptation counters, the circular-angle warmup trace and windows,
  and the kept draws) at the end of the run and every `checkpoint_interval`
  seconds during it, replacing the file atomically. With `n_chains > 1` each
  chain writes its own file, `<stem>_chain<c><ext>`. `run_job` sets it to
  `moms_state.jls` in `output_dir` unless the job gives one. Nothing is written
  when `informed_birth_fraction > 0` (see `resume`).
- `checkpoint_interval::Real=900` — seconds between checkpoints during the run.
- `resume::Bool=false` — continue from `checkpoint` instead of initialising:
  a run that was killed, warmup included, or a finished one that needs more
  draws. `n_samples` is the new TOTAL of kept draws, counted from the start of
  the original run; the draws already kept stay, and the new ones are appended.
  The continuation is bit-identical to an uninterrupted run with that
  `n_samples`. Refused, with the differences listed, if the checkpoint came
  from different data, priors, parameters or model settings (`stability`,
  `M_s`, `R_s`, trend orders, noise models, ...: every field of
  `params.config`), `td` settings, warmup, seed, chain count, proposal
  settings, or another setting of the process-wide informed noise births
  (`GP_INFORMED_BIRTH`, `AD_INFORMED_BIRTH`). Not available with
  `informed_birth_fraction > 0`: informed births read a process-wide
  periodogram cache keyed on the identity of the RNG object
  (`src/transdim/birth_strategies.jl`), which no checkpoint can carry into
  another process.

Circular angles (`src/circular.jl`): with planet births on, same-mode planet
slots share one window per angle, set before the first state is drawn. A single
chain records its angles over the second half of warmup and moves each
full-circle seam to the emptiest arc at the end of it, relabelling the state and
carrying the MoMS off-values along with the window, so the stored draws live in
one chart. With `n_chains > 1` it does not (see the note in the body); the
output-side re-cut in `run_job` / `fit_*` covers those draws.
"""
@checkpoint_signals (informed_birth_fraction == 0 ? checkpoint : nothing) function sample_moms(
    target::NereusTarget,
    data::Data;
    td::TransDimConfig,
    n_samples::Int = 5000,
    n_warmup::Int  = 5000,
    seed::Int      = 1,
    n_chains::Int = 1,
    init_scale::Real = 0.3,
    target_birth_accept::Real = 0.234,
    inclusion_prior::Real = 0.5,
    show_progress::Bool = true,
    progress_every::Int = max(1000, n_samples ÷ 20),
    within_model::Symbol = :slice,
    informed_birth_fraction::Real = 0.0,
    checkpoint::Union{Nothing,AbstractString,Symbol} = nothing,
    checkpoint_interval::Real = 900.0,
    resume::Bool = false,
    n_scouts::Int = 16,
    # Testing hook, not an option: end the run after this iteration (warmup
    # counted) with the checkpoint written there, as a kill right after that
    # checkpoint would. 0 runs to the end.
    _stop_after::Int = 0,
)
    # The trans-dimensional prior skips inactive planets slot by slot, which the
    # photo-eccentric reparametrization (src/density.jl) does not decompose
    # into: this sampler runs the same model in ρ★ and (e, ω).
    target = without_density_reparam(target)
    # JSON may deliver these floats as Int; normalize.
    init_scale              = Float64(init_scale)
    target_birth_accept     = Float64(target_birth_accept)
    inclusion_prior         = Float64(inclusion_prior)
    informed_birth_fraction = Float64(informed_birth_fraction)
    checkpoint_interval     = Float64(checkpoint_interval)
    0.0 < inclusion_prior < 1.0 || throw(ArgumentError(
        "inclusion_prior must be in (0, 1)"))
    within_model in (:slice, :rwm) || throw(ArgumentError(
        "within_model must be :slice or :rwm; got :$within_model"))
    0.0 <= informed_birth_fraction <= 1.0 || throw(ArgumentError(
        "informed_birth_fraction must be in [0, 1]"))
    n_chains >= 1 || throw(ArgumentError("n_chains must be ≥ 1"))
    n_scouts >= 0 || throw(ArgumentError("n_scouts must be ≥ 0"))
    ck_path = checkpoint === nothing ? nothing : String(checkpoint)
    resume && ck_path === nothing && throw(ArgumentError(
        "resume = true needs `checkpoint`, the state file to continue from"))
    # Informed births keep their periodogram peaks in a process-wide cache
    # keyed on objectid(rng), refreshed every INFORMED_CACHE_INTERVAL births
    # (src/transdim/birth_strategies.jl). A resumed run has a new RNG object,
    # so it would start from an empty cache where the uninterrupted run reads
    # stale peaks, and the two would part at the first informed birth.
    if informed_birth_fraction > 0
        resume && throw(ArgumentError(
            "resume is not available with informed_birth_fraction > 0: informed " *
            "births read a process-wide periodogram cache keyed on the RNG " *
            "object, which a checkpoint cannot carry into another run"))
        ck_path === nothing || @info "sample_moms: no checkpoint written, " *
            "informed_birth_fraction > 0 cannot be resumed" checkpoint = ck_path
    end
    ck_file = informed_birth_fraction > 0 ? nothing : ck_path

    # Births re-sort planets between same-mode slots, so those slots must
    # share one window per circular angle before any chain draws its first
    # state or builds its off-values (src/circular.jl). Done once, here, while
    # nothing else evaluates the target.
    unify_circular_groups!(target.params,
                           circular_groups(target.params; permutable = td.planets);
                           transforms = (target.transform,))

    # --- Checkpoint / resume (src/checkpoint.jl) ------------------------
    # One state file per chain. Every checkpoint is read and checked here,
    # before any chain starts, so a refusal is an ArgumentError rather than a
    # failed task.
    n_per_chain = n_chains > 1 ? max(1, cld(n_samples, n_chains)) : n_samples
    cks = Vector{Any}(undef, n_chains)
    for c in 1:n_chains
        path = ck_file === nothing ? nothing : _moms_chain_path(ck_file, c, n_chains)
        fp = path === nothing ? NamedTuple() :
             _moms_fingerprint(target.params, data, td; n_warmup,
                 seed = seed + 1000 * (c - 1), n_chains, chain = c, init_scale,
                 target_birth_accept, inclusion_prior, within_model,
                 informed_birth_fraction,
                 (n_scouts == 16 ? (;) : (; n_scouts))...)
        st = resume ? read_checkpoint(path, "moms", fp) : nothing
        if st !== nothing
            it = st.iter::Int
            it <= n_warmup + n_per_chain || throw(ArgumentError(
                "the checkpoint at $path is at iteration $it ($(st.sample_idx::Int) " *
                "draws kept); n_samples = $n_samples would end before it"))
        end
        cks[c] = (path = path, fp = fp, state = st)
    end

    if n_chains > 1
        # Multi-chain: spawn n_chains independent samplers. Each runs
        # its own MoMSBirth strategy with its own warmup-adapted scales,
        # so the final MoMSBirth returned is from chain 1 only (kept for
        # backward compatibility — callers that need the strategies for
        # warm-starting a follow-up should call single-chain).
        #
        # The circular seams are re-cut at the end of warmup from the pooled
        # warmup draws of every chain, at a rendezvous where each has stopped
        # at its own iteration `n_warmup` (the chains share ONE Params; see
        # sample_rjmcmc, whose helpers these are). A resume with some chain
        # already past that point takes its saved windows for all of them.
        rv = _multichain_recut_setup!(target, Any[ck.state for ck in cks],
                                      n_chains, n_warmup, td.planets)
        per_chain_samples = n_per_chain
        signal_group = ck_file === nothing ? nothing :
            _CheckpointStopGroup([ck.state === nothing ? 0 : ck.state.iter for ck in cks],
                                 n_warmup + n_per_chain)
        tasks = Vector{Task}(undef, n_chains)
        for c in 1:n_chains
            chain_seed = seed + 1000 * (c - 1)
            chain_show_progress = show_progress && (c == 1)
            ck_c = cks[c]
            tasks[c] = Threads.@spawn try _sample_moms_one(target, data;
                td = td, n_samples = per_chain_samples,
                n_warmup = n_warmup, seed = chain_seed,
                init_scale = init_scale,
                target_birth_accept = target_birth_accept,
                inclusion_prior = inclusion_prior,
                show_progress = chain_show_progress,
                within_model = within_model,
                informed_birth_fraction = informed_birth_fraction,
                recut_circular = rv !== nothing, rendezvous = rv,
                signal_group, signal_chain = c,
                shared_windows = true,
                ck_path = ck_c.path, ck_fp = ck_c.fp, ck = ck_c.state,
                checkpoint_interval = checkpoint_interval,
                stop_after = _stop_after,
                n_scouts = n_scouts,
            ) finally
                rv === nothing || _rendezvous_leave!(rv)
            end
        end
        results = _checkpoint_fetch(tasks)
        chains = MCMCChains.chainscat((r[1] for r in results)...)
        total_evals = sum(r[2] for r in results)
        return chains, total_evals, results[1][3]   # strategy from chain 1
    end

    return _sample_moms_one(target, data; td = td, n_samples = n_samples,
                            n_warmup = n_warmup, seed = seed,
                            init_scale = init_scale,
                            target_birth_accept = target_birth_accept,
                            inclusion_prior = inclusion_prior,
                            show_progress = show_progress,
                            within_model = within_model,
                            informed_birth_fraction = informed_birth_fraction,
                            recut_circular = true,
                            ck_path = cks[1].path, ck_fp = cks[1].fp,
                            ck = cks[1].state,
                            checkpoint_interval = checkpoint_interval,
                            stop_after = _stop_after, n_scouts = n_scouts)
end

# Chain `c`'s state file: the path itself for one chain, `<stem>_chain<c><ext>`
# for several.
function _moms_chain_path(path::String, c::Int, n_chains::Int)
    n_chains == 1 && return path
    stem, ext = splitext(path)
    return string(stem, "_chain", c, ext)
end

# What a moms checkpoint must match (src/checkpoint.jl): the target, and every
# setting one chain's trajectory depends on. `n_samples` is left out, since
# extending the run is the point; `n_chains` is in, as it sets the per-chain
# length, the seeds and the circular re-cut. Of `td`, the fields moms reads (it
# ignores the birth strategies and their weights). Noise models enter by
# `content_hash`, which a deserialized copy reproduces where `isequal` on the
# structs need not. The rest of the model, the data and the informed-birth
# switches are in `run_fingerprint` itself (src/checkpoint.jl).
function _moms_fingerprint(params::Params, data::Data, td::TransDimConfig; settings...)
    return run_fingerprint(params, data; settings..., polar_chart_key(params)...,
        planets = td.planets, max_kplanet = td.max_kplanet, noise = td.noise,
        toggleable = content_hash(td.toggleable),
        transdim_fraction = td.transdim_fraction,
        noise_exclusion_groups = content_hash(td.noise_exclusion_groups))
end

# One MoMS chain. Split from `sample_moms` only so the multi-chain branch can
# switch the circular re-cut off; the arguments are already normalised there,
# and the checkpoint, if resuming, already read and checked (`ck`).
function _sample_moms_one(
    target::NereusTarget,
    data::Data;
    td::TransDimConfig,
    n_samples::Int,
    n_warmup::Int,
    seed::Int,
    init_scale::Float64,
    target_birth_accept::Float64,
    inclusion_prior::Float64,
    show_progress::Bool,
    within_model::Symbol,
    informed_birth_fraction::Float64,
    recut_circular::Bool,
    rendezvous::Union{Nothing,_Rendezvous} = nothing,  # other chains share `params`
    shared_windows::Bool = false,  # windows restored by the caller (several chains)
    ck_path::Union{Nothing,String} = nothing,
    ck_fp::NamedTuple = NamedTuple(),
    ck::Union{Nothing,NamedTuple} = nothing,
    checkpoint_interval::Float64 = 900.0,
    signal_group::Union{Nothing,_CheckpointStopGroup} = nothing,
    signal_chain::Int = 1,
    stop_after::Int = 0,
    n_scouts::Int = 16,
)
    rng    = MersenneTwister(seed)
    params = target.params
    layout = params.layout

    # Build the MoMS strategy from the priors. All scales are mutable
    # and are adapted by Robbins-Monro during warmup (see below).
    strategy = MoMSBirth(params; init_scale = init_scale, rng = rng)

    # TransDim state: 0 planets, no TOGGLEABLE noise active. Mask sized to
    # the FULL noise-model list (consumers index by config.noise_models
    # position — a length(toggleable) mask left always-on models silently
    # inactive; see the rjmcmc/transdim_pt_emcee fix), non-toggleables
    # forced active. With td.planets=false the planet set is FIXED: all
    # slots active (previously they started inactive and, with planet
    # moves gated off, a fixed-planet noise run fit ZERO planets forever).
    td_state = TransDimState(
        max_planets = td.max_kplanet,
        n_noise = length(params.config.noise_models),
    )
    for (nm_idx, nm) in enumerate(params.config.noise_models)
        if !(td.noise && nm in td.toggleable)
            td_state.noise_active[nm_idx] = true
        end
    end
    if !td.planets
        for k in 1:td.max_kplanet
            activate_planet!(td_state, k)
        end
    end
    theta = Theta{Float64}(params; td = td_state)
    ctr = LikelihoodCounter()
    widths = _prior_widths(layout)
    # With a fixed set of planets the start is the best-supported of
    # `n_scouts` prior draws (src/samplers/scouts.jl), as in rjmcmc. Not on
    # resume, which replaces the start below.
    if ck === nothing && n_scouts > 0 && !td.planets
        theta.values .= only(_scout_starts(theta, data, rng, widths;
                                           draw! = _init_systemics_from_prior!,
                                           n_scouts, ctr))
    else
        _init_systemics_from_prior!(theta, rng)
    end

    # Use the spike-and-slab log-prior so γ-flips have unbiased M-H
    # ratios. Within-model slice sampling internally uses Nereus's
    # continuous log_prior — that's fine because at fixed γ the
    # spike-and-slab correction is constant and the slice condition
    # is invariant under constant offsets in log_prior.
    log_pi = spike_slab_log_prior(theta, strategy, inclusion_prior)
    log_L  = _eval_ll(theta, data, ctr)

    # PTWorkspace lets us call the fast RWM within-model move when
    # `within_model = :rwm`. Slice sampling spends 30-100 likelihood
    # evals per coordinate per outer iteration; on a 30+ dim trans-dim
    # target that's the dominant cost. The RWM path drops it to 1 eval
    # per coord with Robbins-Monro σ adaptation during warmup.
    n_obs_rv = length(data.t_rv)
    n_phot   = length(data.t_phot)
    n_noise_for_ws = length(params.config.noise_models)
    # Built for BOTH :rwm and ws-:slice. Slice benefits most from the Fix B
    # phot cache (one coord perturbed 30-100× with photometry held fixed →
    # RV-coord slices hit the cache repeatedly). n_phot REQUIRED (omitting it
    # segfaults). Name kept as rwm_ws to avoid touching downstream references.
    rwm_ws = PTWorkspace(params, td.max_kplanet, n_noise_for_ws;
                          n_obs = n_obs_rv, n_phot = n_phot)

    n_total_iter = n_warmup + n_samples
    n_unfrozen   = length(layout.unfrozen_idx)

    # Output column layout: unfrozen params + n_planets + noise_active_*
    noise_names  = Symbol[]
    n_noise_cols = 0
    if td.noise && !isempty(td.toggleable)
        for nm in td.toggleable
            nm_idx = findfirst(==(nm), params.config.noise_models)
            nm_idx === nothing && continue
            push!(noise_names, Symbol("noise_active_$(nm_idx)"))
            n_noise_cols += 1
        end
    end
    n_pl_cols = td.max_kplanet
    planet_names = Symbol[Symbol("planet_active_$(k)") for k in 1:n_pl_cols]
    param_names_out = vcat(Symbol.(layout.unfrozen_names),
                            [:n_planets], planet_names, noise_names)
    n_cols  = n_unfrozen + 1 + n_pl_cols + n_noise_cols
    samples = Matrix{Float64}(undef, n_samples, n_cols)
    sample_idx = 0
    t_start    = time()

    # Per-planet birth/death adaptation counters
    max_k = td.max_kplanet
    n_attempts_planet = zeros(Int, max_k)
    n_accepts_planet  = zeros(Int, max_k)
    adapt_window      = max(50, n_warmup ÷ 20)
    adapt_iter_counter = 0

    # Circular angles: record iterations circ_from+1 .. n_warmup, re-cut at
    # the last of them (helpers at the bottom of rjmcmc.jl). Groups as
    # `sample_moms` unified them. Done whatever `n_samples` is, so that a
    # warmup-only run (`n_samples = 0`) is the start of a longer one.
    circ_from = n_warmup - n_warmup ÷ 2
    circ_groups = circular_groups(params; permutable = td.planets)
    circ = recut_circular && !isempty(circ_groups) ?
           _CircularWarmupTrace(params, circ_groups, n_warmup ÷ 2) : nothing

    # --- Resume: put the saved chain back exactly as it stopped ----------
    # After every initialisation draw, which the restored RNG undoes. In place
    # wherever the target, the strategy or the workspace hold the array.
    iter0 = ck === nothing ? 0 : ck.iter::Int
    if ck !== nothing
        copy!(rng, ck.rng)
        theta.values .= ck.values
        theta.td.n_planets_active = ck.n_planets_active::Int
        theta.td.planet_active .= ck.planet_active
        theta.td.noise_active .= ck.noise_active
        theta.td.as_active .= ck.as_active
        log_pi = ck.log_pi::Float64
        log_L  = ck.log_L::Float64
        for k in eachindex(strategy.scales)
            strategy.off_values[k] .= ck.off_values[k]
            strategy.scales[k] .= ck.scales[k]
        end
        ctr.count = ck.n_evals::Int
        widths .= ck.widths
        w = ck.ws
        rwm_ws.rwm_sigmas .= w.rwm_sigmas
        rwm_ws.rwm_attempts .= w.rwm_attempts
        rwm_ws.rwm_accepts .= w.rwm_accepts
        rwm_ws.rv_vel_cache .= w.rv_vel_cache
        rwm_ws.rv_vel_hash .= w.rv_vel_hash
        rwm_ws.transit_flux_cache .= w.transit_flux_cache
        rwm_ws.transit_flux_hash .= w.transit_flux_hash
        foreach(copy!, rwm_ws.transit_in_idx, w.transit_in_idx)
        rwm_ws.phot_ll_total_cache = w.phot_ll_total_cache::Float64
        rwm_ws.phot_ll_total_hash = w.phot_ll_total_hash::UInt
        n_attempts_planet .= ck.n_attempts_planet
        n_accepts_planet .= ck.n_accepts_planet
        adapt_iter_counter = ck.adapt_iter_counter::Int
        sample_idx = ck.sample_idx::Int
        samples[1:sample_idx, :] .= ck.samples
        # The warmup trace of the circular angles, or `nothing` once re-cut.
        if ck.circ === nothing
            circ = nothing
        else
            for g in eachindex(circ.draws)
                append!(empty!(circ.draws[g]), ck.circ.draws[g])
            end
            circ.tick = ck.circ.tick::Int
        end
        # Windows the saved state lives in (moved by the re-cut). Only a moved
        # one is written. With several chains `sample_moms` has already put the
        # shared ones back, and a chain saved before the others re-cut is
        # relabelled into them, its off-values moved with the windows as at
        # the re-cut itself.
        if shared_windows
            sh = _relabel_into_windows!(theta.values, params, ck.windows)
            for (pos, shift) in sh, k in eachindex(strategy.slot_indices)
                q = findfirst(==(pos), strategy.slot_indices[k])
                q === nothing && continue
                strategy.off_values[k][q] = moved_off_value(strategy.off_values[k][q],
                                                            layout.unfrozen_priors[pos], shift)
            end
            if !isempty(sh)
                log_pi = spike_slab_log_prior(theta, strategy, inclusion_prior)
                log_L  = _eval_ll(theta, data, ctr)
            end
        else
            _restore_shared_windows!(params, ck.windows, (target.transform,))
        end
    end
    last_ck = time()

    pb = ProgressBar("MoMS";
                       total = n_total_iter, enabled = show_progress,
                       start = iter0)

    for iter in (iter0 + 1):n_total_iter
        if rand(rng) < td.transdim_fraction
            # Between-model move: planets via MoMS proposals, noise via
            # the existing toggle infrastructure.
            choice = rand(rng)
            if td.planets && choice < 0.5
                accepted, k_touched = _moms_planet_move!(theta, data, td,
                                                          strategy, rng,
                                                          log_pi, log_L,
                                                          inclusion_prior,
                                                          ctr;
                                                          informed_birth_fraction =
                                                              informed_birth_fraction
                                                          ) do new_lpi, new_lL
                    log_pi = new_lpi
                    log_L  = new_lL
                end
                if k_touched > 0
                    n_attempts_planet[k_touched] += 1
                    accepted && (n_accepts_planet[k_touched] += 1)
                end
            elseif td.noise && !isempty(td.toggleable)
                # The moves shared with rjmcmc judge `log_prior` of their
                # proposals against the current value they are handed, so
                # they get `log_prior(theta)`, not the spike-and-slab `log_pi`
                # (which adds log p_inc per active planet and log(1 - p_inc)
                # per inactive one). Handed `log_pi`, every noise toggle and swap
                # was judged against a shifted density, as were the first
                # slice level and the RWM steps up to the first acceptance of
                # every within-model sweep.
                _noise_move!(theta, data, td, rng, log_prior(theta), log_L;
                              ctr=ctr) do new_lpi, new_lL
                    log_pi = new_lpi
                    log_L  = new_lL
                end
                # _noise_move! returns log_pi in Nereus's log_prior units;
                # convert back to spike-and-slab so subsequent γ-flips use
                # consistent values.
                log_pi = spike_slab_log_prior(theta, strategy, inclusion_prior)
            elseif td.planets
                accepted, k_touched = _moms_planet_move!(theta, data, td,
                                                          strategy, rng,
                                                          log_pi, log_L,
                                                          inclusion_prior,
                                                          ctr;
                                                          informed_birth_fraction =
                                                              informed_birth_fraction
                                                          ) do new_lpi, new_lL
                    log_pi = new_lpi
                    log_L  = new_lL
                end
                if k_touched > 0
                    n_attempts_planet[k_touched] += 1
                    accepted && (n_accepts_planet[k_touched] += 1)
                end
            end
        else
            if within_model === :rwm
                # RWM path — single likelihood eval per coordinate, no
                # slice stepping out. Adapt σ during warmup only.
                adapt = iter <= n_warmup
                _within_model_move_rwm!(theta, data, rng, rwm_ws,
                                          log_prior(theta), log_L;
                                          adapt = adapt,
                                          ctr = ctr) do new_lpi, new_lL
                    log_pi = new_lpi
                    log_L  = new_lL
                end
            else  # :slice — ws path so the Fix B phot cache applies
                _within_model_move!(theta, data, rng, 1.0, widths,
                                     log_prior(theta), log_L, rwm_ws;
                                     ctr=ctr) do new_lpi, new_lL
                    log_pi = new_lpi
                    log_L  = new_lL
                end
            end
            # Both moves return log_pi in Nereus's log_prior units;
            # convert to spike-and-slab for between-model M-H consistency.
            log_pi = spike_slab_log_prior(theta, strategy, inclusion_prior)
        end

        # Robbins-Monro scale adaptation — only during warmup
        if iter <= n_warmup
            adapt_iter_counter += 1
            if adapt_iter_counter >= adapt_window
                _adapt_moms_scales!(strategy, n_attempts_planet,
                                     n_accepts_planet, target_birth_accept,
                                     iter, n_warmup)
                adapt_iter_counter = 0
                fill!(n_attempts_planet, 0)
                fill!(n_accepts_planet, 0)
            end
        end

        circ !== nothing && circ_from < iter <= n_warmup &&
            _record_circular_warmup!(circ, theta)
        if iter == n_warmup
            # Warmup's end: the circular seams re-cut (pooled over the chains
            # at their rendezvous when several share `params`) and every polar
            # angle folded into its representative.
            moved = circ === nothing ? () :
                    _warmup_recut!(circ, params, theta, rendezvous,
                                   (target.transform,))
            # The off-values move WITH the window rather than being
            # relabelled, as in transdim_pt_emcee: they are the prior's
            # median by construction (`MoMSBirth`), i.e. the old window's
            # midpoint, and a move is needed when the posterior straddles
            # the old seam -- which tends to put the new seam near that
            # midpoint. Relabelled, the off-value would then sit on the new
            # seam and centre every blind birth on the emptiest arc of the
            # posterior. Birth and death read the same off-value and the
            # same bounds, so the kernel stays balanced; adapted here, in
            # warmup, like the scales. A polar angle's is relabelled instead
            # (`moved_off_value`).
            for m in moved, k in eachindex(strategy.slot_indices)
                q = findfirst(==(m.pos), strategy.slot_indices[k])
                q === nothing && continue
                strategy.off_values[k][q] = moved_off_value(strategy.off_values[k][q],
                                                            params.layout.unfrozen_priors[m.pos],
                                                            m.shift)
            end
            folded = _fold_polar_slots!(theta.values, params)
            # Same density in either chart; re-evaluated only so the
            # cached values are those of the stored point, bit for bit.
            if !isempty(moved) || folded
                log_pi = spike_slab_log_prior(theta, strategy, inclusion_prior)
                log_L  = _eval_ll(theta, data, ctr)
            end
            circ = nothing
        end

        # Store sample
        if iter > n_warmup
            sample_idx += 1
            for (j, uf_idx) in enumerate(layout.unfrozen_idx)
                samples[sample_idx, j] = theta.values[uf_idx]
            end
            col = n_unfrozen + 1
            samples[sample_idx, col] = Float64(n_p(theta))
            for k in 1:n_pl_cols
                samples[sample_idx, col + k] =
                    theta.td !== nothing && theta.td.planet_active[k] ? 1.0 : 0.0
            end
            if n_noise_cols > 0
                ni = 0
                for nm in td.toggleable
                    nm_idx = findfirst(==(nm), params.config.noise_models)
                    nm_idx === nothing && continue
                    ni += 1
                    samples[sample_idx, col + n_pl_cols + ni] =
                        Float64(is_noise_active(theta.td, nm_idx))
                end
            end
        end

        if iter > n_warmup && sample_idx > 0
            np_running = view(samples, 1:sample_idx, n_unfrozen + 1)
            np_post = join([@sprintf("%2.0f", 100 * count(==(Float64(k)), np_running) / sample_idx)
                             for k in 0:td.max_kplanet], "/")
            update!(pb; n_done = iter,
                     fields = (:phase => "sample",
                               :Np => np_post * "%",
                               :logL => log_L))
        else
            update!(pb; n_done = iter,
                     fields = (:phase => "warmup",
                               :logL => log_L))
        end

        # ---- Checkpoint: every `checkpoint_interval` s, on the last
        # iteration, and where the testing hook stops (src/checkpoint.jl) ----
        signal_stop = _checkpoint_stop_requested(ck_path, iter, signal_group, signal_chain)
        if ck_path !== nothing && (signal_stop || iter == n_total_iter || iter == stop_after ||
                                   time() - last_ck >= checkpoint_interval)
            write_checkpoint(ck_path, "moms", ck_fp, (; iter, rng,
                values = theta.values,
                n_planets_active = theta.td.n_planets_active,
                planet_active = theta.td.planet_active,
                noise_active = theta.td.noise_active,
                as_active = theta.td.as_active,
                log_pi, log_L,
                off_values = strategy.off_values, scales = strategy.scales,
                n_evals = ctr.count, widths,
                ws = (rwm_sigmas = rwm_ws.rwm_sigmas,
                      rwm_attempts = rwm_ws.rwm_attempts,
                      rwm_accepts = rwm_ws.rwm_accepts,
                      rv_vel_cache = rwm_ws.rv_vel_cache,
                      rv_vel_hash = rwm_ws.rv_vel_hash,
                      transit_flux_cache = rwm_ws.transit_flux_cache,
                      transit_flux_hash = rwm_ws.transit_flux_hash,
                      transit_in_idx = rwm_ws.transit_in_idx,
                      phot_ll_total_cache = rwm_ws.phot_ll_total_cache,
                      phot_ll_total_hash = rwm_ws.phot_ll_total_hash),
                n_attempts_planet, n_accepts_planet, adapt_iter_counter,
                circ = circ === nothing ? nothing : (draws = circ.draws, tick = circ.tick),
                windows = circular_windows(params),
                sample_idx, samples = samples[1:sample_idx, :]))
            signal_stop |= _checkpoint_signal_at_boundary(signal_group, signal_chain, iter)
            last_ck = time()
        end
        _checkpoint_stop!(signal_stop, iter, pb)
        iter == stop_after && break
    end
    finish!(pb)

    chains = MCMCChains.Chains(sample_idx == n_samples ? samples :
                               samples[1:sample_idx, :], param_names_out)
    return chains, ctr.count, strategy
end

"""
    _moms_planet_move!(callback, theta, data, td, strategy, rng,
                        log_pi, log_L, ctr) -> (accepted::Bool, k::Int)

Single planet birth-or-death attempt under the MoMS proposal.
Returns whether the move was accepted and which planet index was
touched (or 0 if the proposal was invalid before reaching M-H).
"""
function _moms_planet_move!(callback, theta::Theta, data::Data,
                              td::TransDimConfig, strategy::MoMSBirth,
                              rng::AbstractRNG, log_pi::Float64,
                              log_L::Float64, inclusion_prior::Float64,
                              ctr::LikelihoodCounter;
                              informed_birth_fraction::Float64 = 0.0)
    n_active = theta.td.n_planets_active
    max_k    = td.max_kplanet
    p_birth, _ = _birth_death_probs(n_active, max_k)
    do_birth = rand(rng) < p_birth

    # Pick the proposal strategy. With probability `informed_birth_fraction`
    # use Lomb-Scargle periodogram-driven proposals (period from
    # InformedBirth, other dims from prior — Hastings ratio computed
    # by `propose_planet_birth(::InformedBirth)`). Otherwise use the
    # native MoMSBirth Gaussian RW around `off_values`. Forward and
    # reverse moves use the same strategy so detailed balance holds.
    use_informed = informed_birth_fraction > 0 &&
                    rand(rng) < informed_birth_fraction
    chosen_strategy = use_informed ? InformedBirth() : strategy

    new_theta, log_q = if do_birth
        propose_planet_birth(theta, rng, chosen_strategy; data=data)
    else
        # Each birth strategy's own death (MoMS: deterministic reset to
        # `off_values`; informed: the informed-birth density at the killed
        # values), so every pair is reversible.
        propose_planet_death(theta, rng, chosen_strategy; data=data)
    end

    !isfinite(log_q) && return (false, 0)

    # Identify which planet slot was touched (for adaptation accounting)
    k_touched = 0
    for k in 1:max_k
        if theta.td.planet_active[k] != new_theta.td.planet_active[k]
            k_touched = k
            break
        end
    end

    new_log_pi = spike_slab_log_prior(new_theta, strategy, inclusion_prior)
    !isfinite(new_log_pi) && return (false, k_touched)

    new_log_L = _eval_ll(new_theta, data, ctr)
    !isfinite(new_log_L) && return (false, k_touched)

    if rjmcmc_accept(log_L, new_log_L, log_pi, new_log_pi, log_q, rng)
        theta.values .= new_theta.values
        theta.td.n_planets_active = new_theta.td.n_planets_active
        theta.td.planet_active .= new_theta.td.planet_active
        callback(new_log_pi, new_log_L)
        return (true, k_touched)
    end
    return (false, k_touched)
end

"""
    _adapt_moms_scales!(strategy, n_attempts, n_accepts, target,
                         iter, n_warmup)

Robbins-Monro adaptation of the per-planet proposal scales. After each
adaptation window, scales are updated multiplicatively by
`exp(γ_t × (rate − target))` with a decreasing step
`γ_t = 1 / (iter+1)^0.75`, matching MoMS Eq. D1 of van den Bergh+ 2026
(arXiv:2604.27791) — the φ=0.75 exponent is what gives Roberts-Rosenthal
containment + diminishing-adaptation. The paper's univariate target
α_* = 0.44 applies to scalar coordinate flips; for vector group flips
(Nereus's planet blocks have 5–7 dims) the appropriate target is the
multivariate limit α_* = 0.234 (Roberts, Gelman, Gilks 1997). The
default `target_birth_accept` kwarg in `sample_moms` is set
accordingly.
"""
function _adapt_moms_scales!(strategy::MoMSBirth,
                              n_attempts::AbstractVector{<:Integer},
                              n_accepts::AbstractVector{<:Integer},
                              target::Float64,
                              iter::Int, n_warmup::Int)
    γ = 1.0 / (iter + 1)^0.75
    for k in eachindex(strategy.scales)
        n_attempts[k] == 0 && continue
        rate = n_accepts[k] / n_attempts[k]
        bump = exp(γ * (rate - target))
        # Clamp to keep numerical sanity (avoid runaway shrinkage/inflation)
        bump = clamp(bump, 0.5, 2.0)
        for i in eachindex(strategy.scales[k])
            strategy.scales[k][i] *= bump
        end
    end
    return strategy
end
