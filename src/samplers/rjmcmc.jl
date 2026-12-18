# Standalone RJMCMC sampler for trans-dimensional inference.
#
# Two move classes:
#   - Within-model: Gaussian random walk on active parameters (MH accept)
#   - Between-model: planet/noise birth/death (RJMCMC accept)
#
# Move mix controlled by TransDimConfig.transdim_fraction.

using Random
using MCMCChains
using Statistics: median

# The run's checkpoint file (src/checkpoint.jl), shared by its chains: slot c
# holds chain c's state as of its own last checkpoint, and each write puts
# back the whole vector under the lock.
struct _RJCheckpoint
    path::String
    fingerprint::NamedTuple
    chains::Vector{Any}
    lock::ReentrantLock
end

function _rj_save!(ck::_RJCheckpoint, chain::Int, state::NamedTuple)
    lock(ck.lock) do
        ck.chains[chain] = state
        write_checkpoint(ck.path, "rjmcmc", ck.fingerprint, (; chains = ck.chains))
    end
    return nothing
end

# Test seam: every chain stops after this iteration as a killed run would,
# its checkpoint written, by throwing InterruptException. 0 = never. It is how
# a test gets a checkpoint inside warmup, where no finished run can end
# (`n_samples` counts only the draws after warmup).
const _RJMCMC_STOP_AT = Ref(0)

# The trans-dim settings for the fingerprint, one entry per field, by
# `content_hash`: the noise models and birth strategies hold vectors, which a
# deserialized copy would never `isequal` by identity. The rest of the model
# and the data are in `run_fingerprint` itself (src/checkpoint.jl).
_td_fingerprint(td::TransDimConfig) =
    (; (Symbol(:td_, f) => content_hash(getfield(td, f)) for f in fieldnames(TransDimConfig))...)

"""
    sample_rjmcmc(target, data; td, kwargs...) -> (MCMCChains.Chains, n_evals::Int)

Run a standalone RJMCMC sampler for trans-dimensional inference.

# Required
- `target::NereusTarget` — the Bayesian target (use `unconstrained=false`)
- `data::Data` — observation data
- `td::TransDimConfig` — trans-dimensional configuration

# Keywords
- `n_samples::Int=10000` — total number of posterior samples to store across all chains
- `n_warmup::Int=5000` — warmup iterations per chain (adapt proposal scale)
- `n_chains::Int=1` — number of independent chains to run in parallel via
  `Threads.@spawn`. Each chain gets `n_samples ÷ n_chains` samples and a
  distinct seed. Returns a single `Chains` object with a populated `:chain`
  axis so MCMCChains diagnostics (Rhat, ESS) work out of the box.
- `seed::Int=1` — base random seed; chain `c` uses `seed + 1000*(c-1)`
- `initial_scale::Float64=0.01` — initial Gaussian proposal scale
- `target_accept::Float64=0.234` — target acceptance rate for within-model
- `n_scouts::Int=16` — with a fixed set of planets (`td.planets = false`),
  each chain starts from the best-supported of this many prior draws rather
  than from one: every draw is moved by slice updates until it stops
  climbing, those stranded where the posterior cannot carry mass are dropped
  by the bound of the stranded-walker pruning, and the chain starts at one of
  the rest, picked at random (src/samplers/scouts.jl). A chain started at one
  draw that fell outside a narrow mode's basin stayed on a plateau tens of
  thousands in ln p below it for the whole run. `0` starts from one draw.
  With planet births on the chain starts without planets, and the births
  search for them.
- `checkpoint=nothing` — path of a state file. The sampler writes its whole
  state there (per chain: the position and trans-dim masks, the RNG, the
  slice widths, the RWM scales and their counters, the likelihood caches, the
  circular warmup trace and windows, the informed-birth periodogram caches,
  the evaluation count and the kept draws) at the end of the run and every
  `checkpoint_interval` seconds during it, replacing the file atomically. With
  `n_chains > 1` every chain writes its own slot of the one file. `run_job`
  sets it to `rjmcmc_state.jls` in `output_dir` unless the job gives one.
- `checkpoint_interval::Real=900` — seconds between checkpoints during the run.
- `resume::Bool=false` — continue from `checkpoint` instead of initialising:
  a run that was killed, or a finished one that needs more samples.
  `n_samples` is the new TOTAL, counted from the start of the original run;
  the draws already kept stay, and the new ones are appended. The continuation
  is bit-identical to an uninterrupted run of `n_samples`, as long as the
  process-global informed-birth caches start cold in both (a fresh process,
  or `reset_transdim_caches!()` first), which is also what makes the
  uninterrupted run itself reproducible. Refused, with the differences listed,
  if the checkpoint came from different data (any field, any element),
  priors, parameters, model settings (stability, stellar mass, noise models,
  parametrization, ...), warmup, seed, chain count, within-model kernel or
  trans-dim settings. One exception with `n_chains > 1`: a chain the
  checkpoint holds nothing for (killed before its first write) restarts from
  its seed, but if the other chains had already re-cut the shared circular
  windows it warms up in the re-cut chart rather than the original one, so it
  samples the same target without reproducing the uninterrupted run's draws.

Circular angles (`src/circular.jl`): with planet births on, same-mode planet
slots share one window per angle, set before the first state is drawn. A single
chain records its angles over the second half of warmup and moves each
full-circle seam to the emptiest arc at the end of it, so the stored draws live
in one chart. With `n_chains > 1` it does not -- see the note in the body -- and
the output-side re-cut in `run_job` / `fit_*` is what makes those draws
contiguous.
"""
@checkpoint_signals function sample_rjmcmc(
    target::NereusTarget,
    data::Data;
    td::TransDimConfig,
    n_samples::Int = 10000,
    n_warmup::Int = 5000,
    seed::Int = 1,
    n_chains::Int = 1,
    initial_scale::Real = 0.01,
    target_accept::Real = 0.234,
    within_model::Symbol = :slice,
    noise_swap_rate::Real = 0.5,
    show_progress::Bool = true,
    progress_every::Int = max(1000, (n_samples + n_warmup) ÷ 20),
    checkpoint::Union{Nothing,AbstractString,Symbol} = nothing,
    checkpoint_interval::Real = 900.0,
    resume::Bool = false,
    n_scouts::Int = 16,
)
    # The trans-dimensional prior skips inactive planets slot by slot, which the
    # photo-eccentric reparametrization (src/density.jl) does not decompose
    # into: this sampler runs the same model in ρ★ and (e, ω).
    target = without_density_reparam(target)
    initial_scale = Float64(initial_scale)   # JSON may deliver Ints
    target_accept = Float64(target_accept)
    within_model in (:slice, :rwm) ||
        throw(ArgumentError("within_model must be :slice or :rwm (got :$within_model)"))
    n_chains >= 1 || throw(ArgumentError("n_chains must be ≥ 1"))
    n_scouts >= 0 || throw(ArgumentError("n_scouts must be ≥ 0"))
    noise_swap_rate = Float64(noise_swap_rate)
    0.0 <= noise_swap_rate <= 1.0 ||
        throw(ArgumentError("noise_swap_rate must be in [0, 1]"))
    # The swap is chosen in every state (a null move when no member is active),
    # so at rate 1 birth/death would never run and the chain would never leave
    # its starting noise state.
    (noise_swap_rate < 1.0 || isempty(td.noise_exclusion_groups)) ||
        throw(ArgumentError("noise_swap_rate must be < 1 when the menu has " *
                            "exclusion groups: at 1 no noise birth or death " *
                            "ever runs"))
    checkpoint_interval = Float64(checkpoint_interval)
    ck_path = checkpoint === nothing ? nothing : String(checkpoint)
    resume && ck_path === nothing && throw(ArgumentError(
        "resume = true needs `checkpoint`, the state file to continue from"))
    # Births re-sort planets between same-mode slots, so those slots must
    # share one window per circular angle before any chain draws its first
    # state (src/circular.jl). Only births move planet blocks here: the alias
    # jump keeps its slot and noise moves touch no planet. Done once, here,
    # while nothing else evaluates the target.
    unify_circular_groups!(target.params,
                           circular_groups(target.params; permutable = td.planets);
                           transforms = (target.transform,))

    # --- Checkpoint / resume (src/checkpoint.jl) ------------------------
    # One file for every chain: slot c holds chain c's state as of its own
    # last checkpoint. The chains are independent, so each continues from its
    # own slot, and a slot still `nothing` (a run killed before that chain's
    # first checkpoint) restarts that chain from its seed, which is exactly
    # where it was. The fingerprint holds every setting the chains depend on
    # except the length; `initial_scale` and `target_accept` are left out
    # because the loop never reads them.
    per_chain_samples = n_chains == 1 ? n_samples : max(1, cld(n_samples, n_chains))
    ck = nothing
    if ck_path !== nothing
        # `n_scouts` only when not the default: a chain with no saved slot
        # restarts from its seed, through the same start.
        ck_fp = run_fingerprint(target.params, data; n_warmup, seed, n_chains,
                                within_model, noise_swap_rate, _td_fingerprint(td)...,
                                polar_chart_key(target.params)...,
                                (n_scouts == 16 ? (;) : (; n_scouts))...)
        saved = resume ? read_checkpoint(ck_path, "rjmcmc", ck_fp).chains::Vector{Any} :
                         Any[nothing for _ in 1:n_chains]
        for st in saved
            st === nothing && continue
            it = st.iter::Int
            it <= n_warmup + per_chain_samples || throw(ArgumentError(
                "the checkpoint is at iteration $it of a chain (warmup $n_warmup); " *
                "n_samples = $n_samples would end before it"))
        end
        ck = _RJCheckpoint(ck_path, ck_fp, saved, ReentrantLock())
    end
    stop_at = _RJMCMC_STOP_AT[]

    if n_chains == 1
        return _sample_rjmcmc_one(target, data; td=td, n_samples=n_samples,
                                   n_warmup=n_warmup, seed=seed,
                                   initial_scale=initial_scale,
                                   target_accept=target_accept,
                                   within_model=within_model,
                                   noise_swap_rate=noise_swap_rate,
                                   show_progress=show_progress,
                                   progress_every=progress_every,
                                   ck=ck, chain=1,
                                   checkpoint_interval=checkpoint_interval,
                                   stop_at=stop_at, n_scouts=n_scouts)
    end
    # Multi-chain: spawn n_chains independent chains. Total samples is
    # divided across chains; each chain runs full warmup independently
    # (warmup is per-chain to give each its own adapted proposal scale).
    #
    # The circular seams are re-cut at the end of warmup as with one chain,
    # from the pooled warmup draws of every chain: the chains share ONE Params,
    # so the re-cut is taken at a rendezvous (src/circular.jl) where each has
    # stopped at its own iteration `n_warmup` and none is evaluating the
    # target. A resume in which some chain is already past that point takes
    # the windows it saved (the re-cut ones) for every chain, before any
    # starts, and re-cuts nothing more: the chains still in warmup are
    # relabelled into them on restore.
    rv = _multichain_recut_setup!(target, ck === nothing ? nothing : ck.chains,
                                  n_chains, n_warmup, td.planets)
    signal_group = ck === nothing ? nothing :
        _CheckpointStopGroup([st === nothing ? 0 : st.iter for st in ck.chains],
                             n_warmup + per_chain_samples)
    tasks = Vector{Task}(undef, n_chains)
    for c in 1:n_chains
        chain_seed = seed + 1000 * (c - 1)
        # Only the first chain shows the live progress bar; the others
        # would clobber the carriage-return line.
        chain_show_progress = show_progress && (c == 1)
        tasks[c] = Threads.@spawn try _sample_rjmcmc_one(
            target, data;
            td = td,
            n_samples = per_chain_samples,
            n_warmup = n_warmup,
            seed = chain_seed,
            initial_scale = initial_scale,
            target_accept = target_accept,
            within_model = within_model,
            noise_swap_rate = noise_swap_rate,
            show_progress = chain_show_progress,
            progress_every = progress_every,
            recut_circular = rv !== nothing, rendezvous = rv,
            signal_group,
            shared_windows = true,
            ck = ck, chain = c,
            checkpoint_interval = checkpoint_interval,
            stop_at = stop_at,
            n_scouts = n_scouts,
        ) finally
            # Finished or failed: the others are not left waiting for it.
            rv === nothing || _rendezvous_leave!(rv)
        end
    end
    results = _checkpoint_fetch(tasks)
    # `MCMCChains.chainscat` concatenates along the chain axis so Rhat/
    # ESS work correctly. Inner chain has shape (n_samples, n_params, 1);
    # output has (n_samples, n_params, n_chains).
    chains = MCMCChains.chainscat((r[1] for r in results)...)
    total_evals = sum(r[2] for r in results)
    return chains, total_evals
end

function _sample_rjmcmc_one(
    target::NereusTarget,
    data::Data;
    td::TransDimConfig,
    n_samples::Int,
    n_warmup::Int,
    seed::Int,
    initial_scale::Float64,
    target_accept::Float64,
    within_model::Symbol = :slice,
    noise_swap_rate::Float64 = 0.5,
    show_progress::Bool,
    progress_every::Int,
    recut_circular::Bool = true,   # trace warmup and re-cut the circular seams
    rendezvous::Union{Nothing,_Rendezvous} = nothing,  # other chains share `params`
    shared_windows::Bool = false,  # windows restored by the caller (several chains)
    ck::Union{Nothing,_RJCheckpoint} = nothing,   # shared checkpoint file
    chain::Int = 1,                               # this chain's slot in it
    checkpoint_interval::Float64 = 900.0,
    signal_group::Union{Nothing,_CheckpointStopGroup} = nothing,
    stop_at::Int = 0,                             # _RJMCMC_STOP_AT
    n_scouts::Int = 16,                           # scouted start (src/samplers/scouts.jl)
)
    rng = MersenneTwister(seed)
    params = target.params
    layout = params.layout
    saved = ck === nothing ? nothing : ck.chains[chain]
    iter0 = saved === nothing ? 0 : saved.iter::Int

    # Initialize theta with trans-dim state (0 planets, no toggleable noise
    # active). The noise mask MUST be sized to the FULL noise-model list:
    # every consumer (propose_noise_birth, _log_prior_transdim,
    # is_noise_model_active) indexes by position in config.noise_models, so
    # a mask sized to length(toggleable) left always-on models at low config
    # indices silently INACTIVE (likelihood spectators) and made births of a
    # toggleable model at config index > length(toggleable) a BoundsError.
    n_noise_slots = length(params.config.noise_models)
    td_state = TransDimState(
        max_planets = td.max_kplanet,
        n_noise = n_noise_slots,
    )
    # Non-toggleable noise models are ALWAYS active (mirrors
    # transdim_pt_emcee); toggleables start off and enter via births.
    for (nm_idx, nm) in enumerate(params.config.noise_models)
        if !(td.noise && nm in td.toggleable)
            td_state.noise_active[nm_idx] = true
        end
    end
    # td.planets=false ⇒ the planet set is FIXED: all slots active. The
    # chain starts at 0 planets by design for trans-dim planet search,
    # but with planet moves gated off a fixed-planet noise-only run
    # previously stayed planet-less for the entire run.
    if !td.planets
        for k in 1:td.max_kplanet
            activate_planet!(td_state, k)
        end
    end
    theta = Theta{Float64}(params; td=td_state)

    # Likelihood counter
    ctr = LikelihoodCounter()

    # Slice sampling widths (initial stepping-out size per param)
    widths = _prior_widths(layout)

    # Set systemics to random valid values from prior and evaluate the initial
    # state; a resumed chain takes all of it from the checkpoint instead. With a
    # fixed set of planets, the start is the best-supported of `n_scouts` prior
    # draws (src/samplers/scouts.jl): from one, the chain could settle on a
    # plateau far below a narrow mode and never leave it.
    if saved === nothing
        if n_scouts > 0 && !td.planets
            theta.values .= only(_scout_starts(theta, data, rng, widths;
                                               draw! = _init_systemics_from_prior!,
                                               n_scouts, ctr))
        else
            _init_systemics_from_prior!(theta, rng)
        end
        log_pi = log_prior(theta)
        log_L = _eval_ll(theta, data, ctr)
    else
        log_pi = saved.log_pi::Float64
        log_L = saved.log_L::Float64
    end

    # Workspace for BOTH ws-aware within-model kernels (:rwm and ws-:slice).
    # It carries the per-planet RV/transit caches + the Fix B total-phot cache,
    # and Robbins-Monro σ for :rwm. Slice benefits MOST from the phot cache:
    # _slice_sample_coord! perturbs ONE coord 30-100× (step-out + shrink), so
    # for an RV coordinate the photometry is identical across every one of those
    # steps → the cache hits 30-100× in a row, skipping the O(n_phot) sum each
    # time. n_phot REQUIRED so transit_flux_cache is sized correctly (omitting
    # it segfaults — see moms.jl fix).
    within_ws = PTWorkspace(params, td.max_kplanet, n_noise_slots;
                            n_obs = length(data.t_rv), n_phot = length(data.t_phot))

    # Storage
    n_total_iter = n_warmup + n_samples
    n_unfrozen = length(layout.unfrozen_idx)
    # Columns: unfrozen params + n_planets + planet_active_* (one per slot;
    # without them consumers fall back to the order-assuming "slot k active
    # iff k ≤ n_planets") + noise_active_* (one per toggleable).
    n_pl_cols = td.max_kplanet
    planet_names = Symbol[Symbol("planet_active_$(k)") for k in 1:n_pl_cols]
    noise_names = Symbol[]
    n_noise_cols = 0
    if td.noise && !isempty(td.toggleable)
        for nm in td.toggleable
            nm_idx = findfirst(==(nm), params.config.noise_models)
            nm_idx === nothing && continue
            push!(noise_names, Symbol("noise_active_$(nm_idx)"))
            n_noise_cols += 1
        end
    end
    param_names_out = vcat(Symbol.(layout.unfrozen_names), [:n_planets],
                           planet_names, noise_names)
    n_cols = n_unfrozen + 1 + n_pl_cols + n_noise_cols
    samples = Matrix{Float64}(undef, n_samples, n_cols)

    sample_idx = 0
    t_start = time()

    # Circular angles: record iterations circ_from+1 .. n_warmup, re-cut at
    # the last of them (see the section at the bottom of this file). Groups
    # as `sample_rjmcmc` unified them.
    # Not gated on `n_samples > 0`: what the chain does may not depend on its
    # length, or a run extended by `resume` would differ from one that ran
    # straight through.
    circ_from = n_warmup - n_warmup ÷ 2
    circ_groups = circular_groups(params; permutable = td.planets)
    circ = recut_circular && !isempty(circ_groups) ?
           _CircularWarmupTrace(params, circ_groups, n_warmup ÷ 2) : nothing

    pb = ProgressBar("RJMCMC";
                       total = n_total_iter, enabled = show_progress,
                       start = iter0)

    # Informed births keep their periodogram peaks in process-global caches
    # keyed on objectid(rng), which a checkpoint cannot carry; the chain's own
    # entries are found again through the states that minted their keys (see
    # `_note_informed!` at the bottom of this file).
    informed = ck !== nothing && td.planets &&
               any(s -> s isa InformedBirth || s isa JointInformedBirth,
                   td.birth_strategies) ? _InformedSeen() : nothing

    # --- Resume: put the saved chain back exactly as it stopped ---------
    # In place, as in pt_emcee. The slice widths come back from the checkpoint
    # too, so they never depend on which window the layout held when they were
    # built (`hi - lo` of a moved window can differ from the span in the last
    # bit).
    if saved !== nothing
        theta.values .= saved.values
        copy_into!(theta.td, saved.td::TransDimState)
        copy!(rng, saved.rng::MersenneTwister)
        ctr.count = saved.n_evals::Int
        widths .= saved.widths
        _ws_restore!(within_ws, saved.ws)
        sample_idx = saved.sample_idx::Int
        samples[1:sample_idx, :] .= saved.samples
        if saved.circ === nothing
            circ = nothing
        elseif circ !== nothing
            foreach(copy!, circ.draws, saved.circ.draws)
            circ.tick = saved.circ.tick::Int
        end
        # Windows the saved state lives in (moved by the warmup re-cut). With
        # several chains `sample_rjmcmc` has already put the shared ones back;
        # a chain saved before the others re-cut is relabelled into them (same
        # density, cached values refreshed below).
        if shared_windows
            if !isempty(_relabel_into_windows!(theta.values, params, saved.windows))
                log_pi = log_prior(theta)
                log_L = _eval_ll(theta, data, ctr)
            end
        elseif recut_circular
            _restore_windows!(params, saved.windows, (target.transform,))
        end
        informed === nothing || _informed_restore!(informed, saved.informed, params, rng)
    end
    last_ck = time()

    for iter in (iter0 + 1):n_total_iter
        if rand(rng) < td.transdim_fraction
            # --- Between-model move (birth/death) -------------------------
            if td.planets && td.alias_jump_fraction > 0.0 &&
                    rand(rng) < td.alias_jump_fraction
                # Green's UPDATE move: re-propose an active planet's period at
                # a harmonic/alias. Within-model (dimension unchanged), so it
                # is a plain M-H accept, but it is the only move that can cross
                # the likelihood valley between P and 2P once a planet has
                # entrenched there.
                _alias_jump_move!(theta, data, rng,
                                   log_pi, log_L; ctr=ctr) do new_lpi, new_lL
                    log_pi = new_lpi
                    log_L = new_lL
                end
            elseif td.planets && rand(rng) < 0.5
                informed === nothing || _note_informed!(informed, theta, rng)
                _planet_move!(theta, data, td, rng,
                              log_pi, log_L; ctr=ctr) do new_lpi, new_lL
                    log_pi = new_lpi
                    log_L = new_lL
                end
            elseif td.noise && !isempty(td.toggleable)
                _noise_move!(theta, data, td, rng, log_pi, log_L; ctr=ctr,
                             noise_swap_rate=noise_swap_rate) do new_lpi, new_lL
                    log_pi = new_lpi
                    log_L = new_lL
                end
            else
                if td.planets
                    informed === nothing || _note_informed!(informed, theta, rng)
                    _planet_move!(theta, data, td, rng,
                                  log_pi, log_L; ctr=ctr) do new_lpi, new_lL
                        log_pi = new_lpi
                        log_L = new_lL
                    end
                end
            end
        elseif within_model === :rwm
            _within_model_move_rwm!(theta, data, rng, within_ws,
                                    log_pi, log_L;
                                    beta = 1.0, adapt = (iter <= n_warmup),
                                    ctr = ctr) do new_lpi, new_lL
                log_pi = new_lpi
                log_L = new_lL
            end
        else  # :slice — ws-aware path so the Fix B phot cache applies
            _within_model_move!(theta, data, rng, 1.0, widths,
                                log_pi, log_L, within_ws; ctr=ctr) do new_lpi, new_lL
                log_pi = new_lpi
                log_L = new_lL
            end
        end

        circ !== nothing && circ_from < iter <= n_warmup &&
            _record_circular_warmup!(circ, theta)
        if iter == n_warmup
            # Warmup's end: the circular seams moved to the emptiest arc of the
            # warmup draws (pooled over the chains at their rendezvous when
            # several share `params`), and every polar angle folded into its
            # representative.
            moved = circ === nothing ? () :
                    _warmup_recut!(circ, params, theta, rendezvous,
                                   (target.transform,))
            circ = nothing
            folded = _fold_polar_slots!(theta.values, params)
            # Same density in either chart; re-evaluated only so the
            # cached values are those of the stored point, bit for bit.
            if !isempty(moved) || folded
                log_pi = log_prior(theta)
                log_L = _eval_ll(theta, data, ctr)
            end
        end

        # Store sample (after warmup)
        if iter > n_warmup
            sample_idx += 1
            for (j, uf_idx) in enumerate(layout.unfrozen_idx)
                samples[sample_idx, j] = theta.values[uf_idx]
            end
            col = n_unfrozen + 1
            samples[sample_idx, col] = Float64(n_p(theta))
            # Per-slot planet activity
            for k in 1:n_pl_cols
                samples[sample_idx, col + k] =
                    theta.td !== nothing && theta.td.planet_active[k] ? 1.0 : 0.0
            end
            # Noise active state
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

        # Single-line bar update — show within-warmup vs sampling phase
        # plus a running N_p posterior once samples are accumulating.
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

        # ---- Checkpoint: every `checkpoint_interval` s and on the last
        # iteration (src/checkpoint.jl) ------------------------------------
        signal_stop = _checkpoint_stop_requested(ck, iter, signal_group, chain)
        if ck !== nothing && (signal_stop || iter == n_total_iter || iter == stop_at ||
                              time() - last_ck >= checkpoint_interval)
            _rj_save!(ck, chain, (; iter, values = copy(theta.values),
                td = copy(theta.td), log_pi, log_L, rng = copy(rng),
                n_evals = ctr.count, widths = copy(widths),
                ws = _ws_snapshot(within_ws), sample_idx,
                samples = samples[1:sample_idx, :],
                circ = circ === nothing ? nothing :
                       (draws = deepcopy(circ.draws), tick = circ.tick),
                windows = circular_windows(params),
                informed = _informed_snapshot(informed)))
            signal_stop |= _checkpoint_signal_at_boundary(signal_group, chain, iter)
            last_ck = time()
        end
        _checkpoint_stop!(signal_stop, iter, pb)
        iter == stop_at && throw(InterruptException())
    end
    finish!(pb)

    chains = MCMCChains.Chains(samples, param_names_out)
    return chains, ctr.count
end

# --- Likelihood evaluation --------------------------------------------

@inline function _eval_ll(theta::Theta, data::Data,
                           ctr::Union{LikelihoodCounter, Nothing}=nothing)
    if ctr !== nothing
        ctr.count += 1
    end
    ll = rv_log_likelihood(theta, data)
    isfinite(ll) || return -Inf
    ll += transit_log_likelihood(theta, data)
    ll += tomogram_log_likelihood(theta, data)      # residual maps
    return ll
end

"""
    _prior_widths(layout) -> Vector{Float64}

Precompute a natural scale for each unfrozen parameter from its prior: the
slice sampler's stepping-out width (fixed for the run, so it must not be far
too small: stepping out grows the bracket by one width at a time, 32 at
most) and the RWM's starting σ. For bounded priors, the width of the support.
For a prior flat in `log(x + s)` (`log_scale_shift`: s = 0 for LogUniform, the
knee for ModJeffreys), a tenth of the geometric mean of `lo + s` and `hi + s`.

A ModJeffreys starts at 0, and its geometric mean used to be taken without
the knee, of `max(lo, 1e-10)` and `hi`: 1.4e-5 for the default K prior
ModJeffreys(100, 200). A slice step that size moves K by ~1e-4 per
iteration, so K stayed at its initial draw (sd 0.008 m/s over 8000
iterations on an RM fit) and the jitter grew to absorb the orbit it left
unfitted. Every ModJeffreys parameter (K, astrometric and photometric
jitters) was frozen the same way in rjmcmc, moms and pt.
"""
function _prior_widths(layout::ParamsLayout)
    n = length(layout.unfrozen_idx)
    widths = Vector{Float64}(undef, n)
    packed = layout.packed_priors
    for i in 1:n
        lo = packed.lowers[i]
        hi = packed.uppers[i]
        tid = packed.type_ids[i]
        w = hi - lo
        if tid == PACKED_HALFCAUCHY
            # The central mass sets proposal scales even with a very wide cap.
            widths[i] = min(w, packed.params[i, 1])
        elseif !isfinite(w) || w ≤ 0
            widths[i] = 1.0
        elseif tid == PACKED_LOGUNIFORM || tid == PACKED_MODJEFFREYS
            s = something(log_scale_shift(layout.unfrozen_priors[i]), 0.0)
            mid = sqrt(max(lo + s, 1e-10) * (hi + s))
            widths[i] = mid * 0.1  # ~10% of the geometric mean on its log scale
        else
            widths[i] = w
        end
    end
    return widths
end

"""
    PTWorkspace

Pre-allocated per-chain workspace to avoid allocations in the
Threads.@threads hot loop. One per chain.

Likelihood evaluation buffers (planet_Ps … residuals) eliminate the
~12 heap vectors that `_rv_ll_no_noise` / `_rv_ll_with_noise` would
otherwise allocate on every call.  Stability buffers (stab_order …
stab_sma) do the same for `check_stability`.
"""
mutable struct PTWorkspace
    active_idx::Vector{Int}     # scratch for _active_unfrozen!
    active_pos::Vector{Int}
    n_active::Int               # how many entries are valid
    skip_flags::Vector{Bool}    # length = n_total params, true = skip
    population::Vector{Theta{Float64}}  # scratch for donor birth
    n_pop::Int
    scratch_theta::Theta{Float64}  # pre-allocated scratch for proposals
    # --- Likelihood evaluation buffers (RV path) ---
    planet_Ps::Vector{Float64}    # length = max_kplanet
    planet_Ks::Vector{Float64}    # component-A amplitude (K, or K_A for SB2)
    planet_cBs::Vector{Float64}   # component-B coefficient (0, or −K_B for SB2)
    planet_es::Vector{Float64}
    planet_ws::Vector{Float64}
    planet_Tps::Vector{Float64}
    planet_Tprs::Vector{Float64}  # Tp - t_ref (anchor_to_tp_rel)
    predictions::Vector{Float64}  # length = n_rv
    variances::Vector{Float64}
    residuals::Vector{Float64}
    # --- RV noise scratch (floor track): IndicatorFloor :qp buffers and
    #     layout slots, the ActivityDecorrelation / ActivityJitter /
    #     ErrorScale slots (`mods`) and the CeleriteRotation coefficients,
    #     solver arrays and slots (`cel`). Scratch only, never chain state;
    #     not checkpointed. ---
    rv_noise::RVNoiseScratch
    # --- Likelihood evaluation buffers (transit / phot path) ---
    transit_Ps::Vector{Float64}     # length = max_kplanet
    transit_es::Vector{Float64}
    transit_ws::Vector{Float64}
    transit_Tps::Vector{Float64}
    transit_rrs::Vector{Float64}
    transit_bs::Vector{Float64}
    transit_a_Rs::Vector{Float64}
    transit_active::Vector{Bool}    # length = max_kplanet — geometry-gate result
    # --- Per-planet RV-velocity cache ---
    # Stores K·(cos(f+ω) + e·cos(ω)) per RV time per planet — the
    # additive Keplerian RV contribution. Keyed on planet's orbit + K
    # hash. Single-coord MCMC steps that don't change a given planet's
    # orbit/K reuse the cached column → save ~80% of kepler_solve calls
    # at typical RV cache-hit rates. Analogous to transit_flux_cache.
    rv_vel_cache::Matrix{Float64}        # max_kplanet × n_rv
    rv_vel_hash::Vector{UInt}            # max_kplanet, 0 = invalid
    # --- Per-planet transit-flux cache (sparse) ---
    # Stores the full Mandel-Agol contribution per phot point per planet.
    # SPARSE LAYOUT: the cache matrix is initialized to 1.0 everywhere,
    # and per-planet `in_transit_idx[j]` tracks the small set (~few %
    # of phot) of phot indices where flux differs from 1.0. On cache
    # refresh we (a) reset previously non-trivial entries to 1.0,
    # (b) compute the new in-transit set, (c) write fresh flux values at
    # those indices. For 13k phot × 4 transiting planets at 2% in-transit
    # fraction this means ~1k kepler_solve calls per refresh instead of
    # 52k — ~50× fewer.
    transit_flux_cache::Matrix{Float64}  # max_kplanet × n_phot, init=1.0
    transit_flux_hash::Vector{UInt}      # max_kplanet, 0 = invalid
    transit_in_idx::Vector{Vector{Int}}  # per planet: phot indices where flux≠1
    # --- Stability buffers ---
    stab_order::Vector{Int}       # length = max_kplanet
    stab_masses::Vector{Float64}
    stab_sma::Vector{Float64}
    # --- RWM within-model kernel state (Robbins-Monro adapted σ per coord) ---
    rwm_sigmas::Vector{Float64}   # length = n_uf — per-coord proposal stddev
    rwm_attempts::Vector{Int}      # length = n_uf
    rwm_accepts::Vector{Int}       # length = n_uf
    # --- Total photometry log-likelihood cache (Fix B) ---
    # Caches the full phot log-L keyed on a hash of EVERY param the phot
    # likelihood reads: transiting planets' orbit+geom+LD (via their
    # transit_flux_hash key), plus per-instrument offset/jitter — or
    # offset/jitter alone in the no-transit case. A within-model move on an
    # RV-only coordinate (K, γ, σ, astrometry) leaves all of these unchanged,
    # so the hash hits and the O(n_phot) assembly+sum is skipped. Only used on
    # the white-noise path (no active phot AR/MA/GP). hash==0 ⇒ invalid.
    phot_ll_total_cache::Float64
    phot_ll_total_hash::UInt
    # --- Transit track (perf/transit-gate): photometry-derived data ---
    # Filled lazily from the data on first use (`PhotDataCache`, defined in
    # transit_likelihood.jl). Listed in `_WS_NOT_SAVED`.
    phot_data::PhotDataCache
    # --- end transit track ---
    # --- ActivityGP joint likelihood (agp) ---
    # Buffers for the AGP low-rank solver, sized on first use; empty in runs
    # without an ActivityGP. Scratch only, so not saved in checkpoints.
    agp::AGPWorkspace
    # --- Residual-map (Doppler tomography) scratch ---
    # Built on the first `tomogram_log_likelihood(theta, data, ws)` call;
    # `nothing` for a fit without maps. See TomoWorkspace (tomography_data.jl).
    tomo::Union{Nothing,TomoWorkspace}
    # --- RV-channel scratch (instrument-restricted GPs) ---
    # Built on first use by `_eval_channel_likelihood(..., ws)` (noise/gp.jl).
    rv_channel::Union{Nothing,ChannelWork}
    # --- Orbital phases of the RV epochs (likelihood.jl, RVOrbitWork) ---
    rv_orbit::Union{Nothing,RVOrbitWork}
    # --- Intermediate-astrometry residuals (astrometry/likelihood.jl) ---
    # The along-scan residual vector `iad_log_likelihood` fills on every call,
    # sized on first use. Allocated per call it was 4.7 KiB of a DR4 fit's
    # 15.6 KiB per evaluation (584 CCDs).
    iad_r::Vector{Float64}
end

# `max_donors` sizes the donor-birth scratch buffer. It must be ≥ the number
# of donor replicas the caller will ever offer (n_chains − 1 for PT), because
# the population loop counts every eligible donor. The old hardcoded 20
# silently assumed "no more than 20 chains" and BoundsError'd above that.
function PTWorkspace(params::Params, max_kplanet::Int, n_noise::Int=0;
                     n_obs::Int=0, n_phot::Int=0, max_donors::Int=20)
    n_uf = length(params.layout.unfrozen_idx)
    nt = params.layout.n_total
    td_state = TransDimState(
        max_planets = max_kplanet,
        n_noise = n_noise,
    )
    scratch = Theta{Float64}(params; td=td_state)
    PTWorkspace(
        Vector{Int}(undef, n_uf),
        Vector{Int}(undef, n_uf),
        0,
        Vector{Bool}(undef, nt),
        Vector{Theta{Float64}}(undef, max_kplanet > 0 ? max_donors : 0),
        0,
        scratch,
        # RV likelihood buffers (Ps, Ks, cBs, es, ws, Tps, Tprs)
        Vector{Float64}(undef, max_kplanet),
        Vector{Float64}(undef, max_kplanet),
        Vector{Float64}(undef, max_kplanet),   # planet_cBs (component-B coef)
        Vector{Float64}(undef, max_kplanet),
        Vector{Float64}(undef, max_kplanet),
        Vector{Float64}(undef, max_kplanet),
        Vector{Float64}(undef, max_kplanet),   # planet_Tprs
        Vector{Float64}(undef, n_obs),
        Vector{Float64}(undef, n_obs),
        Vector{Float64}(undef, n_obs),
        # RV noise scratch (floor track); sized on first use
        RVNoiseScratch(),
        # Transit (phot) likelihood buffers — sized by max_kplanet
        # because per-planet decoded values, not per-cadence
        Vector{Float64}(undef, max_kplanet),
        Vector{Float64}(undef, max_kplanet),
        Vector{Float64}(undef, max_kplanet),
        Vector{Float64}(undef, max_kplanet),
        Vector{Float64}(undef, max_kplanet),
        Vector{Float64}(undef, max_kplanet),
        Vector{Float64}(undef, max_kplanet),
        Vector{Bool}(undef, max_kplanet),
        # Per-planet RV-velocity cache (max_kplanet × n_rv). Initialised
        # to 0 (no contribution) so untouched rows add 0 to predictions.
        # Hashes seeded to 0 (invalid) so first call recomputes.
        zeros(Float64, max_kplanet, max(n_obs, 1)),
        zeros(UInt, max_kplanet),
        # Sparse per-planet transit-flux cache (max_kplanet × n_phot).
        # Initialised to 1.0 (no-transit flux) so untouched points
        # contribute model_flux *= 1 in the main pass. Hashes seeded
        # to 0 (invalid) so first call recomputes.
        ones(Float64, max_kplanet, max(n_phot, 1)),
        zeros(UInt, max_kplanet),
        # Per-planet in-transit index list. Empty initially; populated
        # by _phot_refresh_chunk when orbit changes. Pre-allocate
        # capacity for ~5% transit fraction (typical) to avoid
        # repeated reallocs as planets move slightly between MCMC steps.
        [Int[] for _ in 1:max_kplanet],
        # Stability buffers
        Vector{Int}(undef, max_kplanet),
        Vector{Float64}(undef, max_kplanet),
        Vector{Float64}(undef, max_kplanet),
        # RWM σ initialised from prior widths × 0.1 (one stddev = 10%
        # of prior support); adapted by Robbins-Monro to ~0.44 acceptance.
        let widths = _prior_widths(params.layout)
            σ0 = [w > 0 ? 0.1 * w : 0.1 for w in widths]
            σ0
        end,
        zeros(Int, n_uf),
        zeros(Int, n_uf),
        # Total phot-ll cache (Fix B): value + hash, seeded invalid (0).
        0.0,
        zero(UInt),
        # Transit track: photometry-derived data, empty until first use.
        PhotDataCache(),
        # ActivityGP buffers (agp), sized on first use.
        AGPWorkspace(),
        # Residual-map scratch, built on first use.
        nothing,
        # RV-channel scratch, built on first use.
        nothing,
        # RV orbital phases, built on first use.
        nothing,
        # IAD residuals, sized on first use.
        Float64[],
    )
end

function _rv_orbit_work!(ws::PTWorkspace, data::Data)
    ow = ws.rv_orbit
    if ow === nothing || ow.t !== data.t_rv || ow.comp !== data.rv_comp
        ow = ws.rv_orbit = RVOrbitWork(data.t_rv, data.rv_comp, length(ws.planet_Ps))
    end
    return ow
end

function _channel_work!(ws::PTWorkspace, params, times, inst, channel)
    cw = ws.rv_channel
    cw === nothing && (cw = ws.rv_channel = ChannelWork(params, times, inst, channel))
    cw2 = _channel_work!(cw, params, times, inst, channel)
    cw2 === cw || (ws.rv_channel = cw2)
    return cw2
end

"""Workspace-aware _eval_ll: threads pre-allocated buffers through."""
@inline function _eval_ll(theta::Theta, data::Data,
                           ctr::Union{LikelihoodCounter, Nothing},
                           ws::PTWorkspace)
    if ctr !== nothing
        ctr.count += 1
    end
    ll = rv_log_likelihood(theta, data, ws)
    isfinite(ll) || return -Inf
    ll += transit_log_likelihood(theta, data, ws)
    ll += tomogram_log_likelihood(theta, data, ws)  # residual maps
    return ll
end

"""
    _active_unfrozen!(ws, params, td) -> n_active

In-place version: fills ws.active_idx and ws.active_pos, returns count.
"""
function _active_unfrozen!(ws::PTWorkspace, params::Params,
                            td::Union{TransDimState, Nothing})
    layout = params.layout
    n_total = length(ws.skip_flags)

    # Clear skip flags
    @inbounds for i in 1:n_total
        ws.skip_flags[i] = false
    end

    if td !== nothing
        for k in 1:length(td.planet_active)
            if !td.planet_active[k]
                for idx in planet_slot_indices(layout.planet_blocks[k])
                    idx ≤ n_total && (ws.skip_flags[idx] = true)
                end
            end
        end
        noise_models = params.config.noise_models
        instruments = params.config.instruments
        for (nm_idx, nm) in enumerate(noise_models)
            if nm_idx ≤ length(td.noise_active) && !td.noise_active[nm_idx]
                for name in noise_param_names(nm, instruments)
                    if haskey(layout.name_to_idx, name)
                        ws.skip_flags[layout.name_to_idx[name]] = true
                    end
                end
            end
        end
    end

    count = 0
    @inbounds for (pos, uf_idx) in enumerate(layout.unfrozen_idx)
        if !ws.skip_flags[uf_idx]
            count += 1
            ws.active_idx[count] = uf_idx
            ws.active_pos[count] = pos
        end
    end
    ws.n_active = count
    return count
end

"""
    _active_unfrozen(params, td) -> (active_uf_idx, active_uf_pos)

Return theta slot indices and their positions in the unfrozen vector
for parameters that are currently active (skipping inactive planets
AND inactive noise components).
"""
function _active_unfrozen(params::Params, td::Union{TransDimState, Nothing})
    layout = params.layout
    skip_slots = Set{Int}()
    if td !== nothing
        for k in 1:length(td.planet_active)
            if !td.planet_active[k]
                for idx in planet_slot_indices(layout.planet_blocks[k])
                    push!(skip_slots, idx)
                end
            end
        end
        noise_models = params.config.noise_models
        instruments = params.config.instruments
        for (nm_idx, nm) in enumerate(noise_models)
            if nm_idx ≤ length(td.noise_active) && !td.noise_active[nm_idx]
                for name in noise_param_names(nm, instruments)
                    if haskey(layout.name_to_idx, name)
                        push!(skip_slots, layout.name_to_idx[name])
                    end
                end
            end
        end
    end
    active_idx = Int[]
    active_pos = Int[]
    for (pos, uf_idx) in enumerate(layout.unfrozen_idx)
        if uf_idx ∉ skip_slots
            push!(active_idx, uf_idx)
            push!(active_pos, pos)
        end
    end
    return active_idx, active_pos
end

function _init_systemics_from_prior!(theta::Theta, rng::AbstractRNG)
    layout = theta.params.layout
    # Initialize all unfrozen systemic params from their priors
    for (i, idx) in enumerate(layout.unfrozen_idx)
        prior = layout.unfrozen_priors[i]
        v = rand(rng, prior.dist)
        lo, hi = bounds(prior)
        v = clamp(v, lo, hi)
        theta.values[idx] = v
    end
end

"""
    _seed_gammas_from_data!(theta, data) -> theta

Override the RV-instrument γ slots with per-instrument median(rv) instead
of the random prior draws produced by `_init_systemics_from_prior!`.
For multi-instrument fits the broad γ priors are far from the right
zero-points, and the resulting γ-noise dominates residuals enough to
swamp the planetary signals at the LS / log-L level. Seeding γ at the
per-instrument median is a near-zero-cost way to put each chain on a
sane starting calibration; subsequent within-model MCMC adjusts γ as
the data prefers.

If a γ slot is shared across multiple instruments (sharing config), the
seed value is the median of the *combined* RV samples in that group.
The resulting γ is clamped to its prior bounds so the move can't escape
the prior support.
"""
function _seed_gammas_from_data!(theta::Theta, data::Data)
    layout = theta.params.layout
    rv_gamma_slots = layout.systemic.rv_gamma
    isempty(rv_gamma_slots) && return theta
    isempty(data.t_rv)      && return theta

    # Group instruments by their shared γ slot
    by_slot = Dict{Int, Vector{Int}}()
    for (inst, slot) in enumerate(rv_gamma_slots)
        slot == 0 && continue
        push!(get!(() -> Int[], by_slot, slot), inst)
    end

    for (slot, inst_list) in by_slot
        mask = falses(length(data.rv_inst))
        for ins in inst_list
            mask .|= (data.rv_inst .== ins)
        end
        any(mask) || continue
        med = median(view(data.rv, mask))

        # Clamp to prior bounds so we don't seed outside the support.
        uf_pos = findfirst(==(slot), layout.unfrozen_idx)
        if uf_pos !== nothing
            prior = layout.unfrozen_priors[uf_pos]
            lo, hi = bounds(prior)
            med = clamp(med, lo, hi)
        end
        theta.values[slot] = med
    end
    return theta
end

function _planet_move!(callback, theta::Theta, data::Data, td::TransDimConfig,
                        rng::AbstractRNG, log_pi::Float64, log_L::Float64;
                        ctr::Union{LikelihoodCounter, Nothing}=nothing)
    n_active = theta.td.n_planets_active
    max_k = td.max_kplanet

    # Decide birth or death
    p_birth, _ = _birth_death_probs(n_active, max_k)
    do_birth = rand(rng) < p_birth

    # Select the strategy for BOTH directions. The reverse of a strategy-s
    # birth is a strategy-s death, so the selection weight w_s cancels and the
    # pair only has to be reversible within s. Selecting only inside the birth
    # branch left the death blind to which birth it was supposed to invert, so
    # it fell back to the combinatorial-only kernel and lost the reverse
    # proposal density (see test_birth_death_reversibility.jl).
    strategy = _select_strategy(td, rng)
    new_theta, log_q = do_birth ?
        propose_planet_birth(theta, rng, strategy; data=data) :
        propose_planet_death(theta, rng, strategy; data=data)

    !isfinite(log_q) && return

    new_log_pi = log_prior(new_theta)
    !isfinite(new_log_pi) && return

    new_log_L = _eval_ll(new_theta, data, ctr)
    !isfinite(new_log_L) && return

    if rjmcmc_accept(log_L, new_log_L, log_pi, new_log_pi, log_q, rng)
        theta.values .= new_theta.values
        theta.td.n_planets_active = new_theta.td.n_planets_active
        theta.td.planet_active .= new_theta.td.planet_active
        callback(new_log_pi, new_log_L)
    end
end

"""
    _alias_jump_move!(callback, theta, data, rng, log_pi, log_L; ctr)

Within-model alias/harmonic period jump on one active planet. Dimension is
unchanged, so this is an ordinary Metropolis-Hastings accept — the same
`rjmcmc_accept` composition works because `log_q` from
`propose_planet_alias_jump` already carries the map's log-Jacobian and the
proposal is symmetric in the ratio.
"""
function _alias_jump_move!(callback, theta::Theta, data::Data,
                            rng::AbstractRNG, log_pi::Float64, log_L::Float64;
                            ctr::Union{LikelihoodCounter, Nothing}=nothing)
    new_theta, log_q = propose_planet_alias_jump(theta, rng)
    !isfinite(log_q) && return

    new_log_pi = log_prior(new_theta)
    !isfinite(new_log_pi) && return

    new_log_L = _eval_ll(new_theta, data, ctr)
    !isfinite(new_log_L) && return

    if rjmcmc_accept(log_L, new_log_L, log_pi, new_log_pi, log_q, rng)
        theta.values .= new_theta.values
        callback(new_log_pi, new_log_L)
    end
end

function _noise_move!(callback, theta::Theta, data::Data, td::TransDimConfig,
                       rng::AbstractRNG, log_pi::Float64, log_L::Float64;
                       ctr::Union{LikelihoodCounter, Nothing}=nothing,
                       noise_swap_rate::Float64 = 0.5)
    # Within-group swap, BEFORE the birth/death branch.
    #
    # rjmcmc runs at beta = 1 with no ladder, so unlike the tempered samplers it
    # has NO way to cross the "none" valley that sits between two members of an
    # exclusion group: going A -> none -> B requires accepting an intermediate
    # state that is a deep posterior minimum. transdim_pt_emcee can do it on its
    # hot chains (which is why its swap is gated to beta > 0.3, cold side only);
    # here there are no hot chains, so without this move a walker that lands in
    # one member never leaves and the occupancy is NOT P(M|D).
    #
    # The swap is CHOSEN with the same probability in every state, and is a
    # null move when no group member is active. Choosing it only when a member
    # is active (falling through to birth/death otherwise) makes the
    # birth/death selection probability state dependent, 1 in "none" and
    # 1 - noise_swap_rate next to it, which the Hastings ratio does not carry:
    # at rate 0.5 every group member came out twice as likely as "none" under
    # a flat likelihood. Hence noise_swap_rate < 1 whenever there are groups.
    if !isempty(td.noise_exclusion_groups) && rand(rng) < noise_swap_rate
        _any_group_member_active(theta, td.noise_exclusion_groups) || return
        grp = _pick_active_group(theta, td.noise_exclusion_groups, rng)
        cand, lq = propose_noise_swap(theta, rng, grp, td.toggleable; data=data)
        isfinite(lq) || return
        cand_lp = log_prior(cand)
        isfinite(cand_lp) || return
        cand_ll = _eval_ll(cand, data, ctr)
        isfinite(cand_ll) || return
        if rjmcmc_accept(log_L, cand_ll, log_pi, cand_lp, lq, rng)
            theta.values .= cand.values
            theta.td.noise_active .= cand.td.noise_active
            callback(cand_lp, cand_ll)
        end
        return
    end

    # 50/50 birth/death. `data` MUST be forwarded: without it every informed
    # proposal (AD's OLS coefficients, the GP period/amplitude hints) silently
    # falls back to a blind prior draw, which is the difference between an
    # occupancy that tracks the evidence and one that does not.
    if rand(rng) < 0.5
        new_theta, log_q = propose_noise_birth(theta, rng, td.toggleable;
                                                exclusion_groups=td.noise_exclusion_groups,
                                                data=data)
    else
        new_theta, log_q = propose_noise_death(theta, rng, td.toggleable; data=data,
                                                exclusion_groups=td.noise_exclusion_groups)
    end

    !isfinite(log_q) && return

    new_log_pi = log_prior(new_theta)
    !isfinite(new_log_pi) && return

    new_log_L = _eval_ll(new_theta, data, ctr)
    !isfinite(new_log_L) && return

    if rjmcmc_accept(log_L, new_log_L, log_pi, new_log_pi, log_q, rng)
        theta.values .= new_theta.values
        theta.td.noise_active .= new_theta.td.noise_active
        callback(new_log_pi, new_log_L)
    end
end

"""
    _within_model_move!(callback, theta, data, rng, scale, widths, log_pi, log_L; beta=1.0)

Slice sampling (Neal 2003) — one coordinate at a time with
stepping-out and shrinking. No tuning needed. Each coordinate
is updated exactly from its full conditional (up to the slice).

`widths` provides the initial stepping-out width per parameter.
`scale` is a global multiplier (set to 1.0 and forget about it).
"""
function _within_model_move!(callback, theta::Theta, data::Data,
                              rng::AbstractRNG, scale::Float64,
                              widths::Vector{Float64},
                              log_pi::Float64, log_L::Float64;
                              beta::Float64 = 1.0,
                              ctr::Union{LikelihoodCounter, Nothing}=nothing)
    layout = theta.params.layout

    active_idx, active_pos = _active_unfrozen(theta.params, theta.td)
    isempty(active_idx) && return false

    current_lp = beta * log_L + log_pi  # tempered log-posterior

    for (i, idx) in enumerate(active_idx)
        w = scale * widths[active_pos[i]]
        current_lp = _slice_sample_coord!(theta, data, idx, w, current_lp, beta, rng;
                                           ctr=ctr)
    end

    # Recompute decomposed log_pi and log_L from the final state
    new_log_pi = log_prior(theta)
    new_log_L = _eval_ll(theta, data, ctr)
    callback(new_log_pi, new_log_L)
    return true
end

"""In-place version using pre-allocated workspace (no allocations)."""
function _within_model_move!(callback, theta::Theta, data::Data,
                              rng::AbstractRNG, scale::Float64,
                              widths::Vector{Float64},
                              log_pi::Float64, log_L::Float64,
                              ws::PTWorkspace;
                              beta::Float64 = 1.0,
                              ctr::Union{LikelihoodCounter, Nothing}=nothing)
    n_act = _active_unfrozen!(ws, theta.params, theta.td)
    n_act == 0 && return false

    current_lp = beta * log_L + log_pi

    @inbounds for i in 1:n_act
        idx = ws.active_idx[i]
        w = scale * widths[ws.active_pos[i]]
        current_lp = _slice_sample_coord!(theta, data, idx, w, current_lp, beta, rng, ws;
                                           ctr=ctr)
    end

    new_log_pi = log_prior(theta)
    new_log_L = _eval_ll(theta, data, ctr, ws)
    callback(new_log_pi, new_log_L)
    return true
end

"""
    _slice_sample_coord!(theta, data, idx, w, current_lp, beta, rng) -> new_lp

Slice sample one coordinate of theta at slot `idx`.
Neal (2003) stepping-out + shrinking procedure.
`current_lp` = beta * log_L + log_pi (tempered log-posterior).
Returns the new tempered log-posterior.
"""
function _slice_sample_coord!(theta::Theta, data::Data, idx::Int,
                               w::Float64, current_lp::Float64,
                               beta::Float64, rng::AbstractRNG;
                               max_steps::Int = 32,
                               ctr::Union{LikelihoodCounter, Nothing}=nothing)
    x0 = theta.values[idx]

    # Draw the slice level
    log_y = current_lp + log(rand(rng))  # log_y < current_lp

    # Stepping out: find (L, R) bracket
    u = rand(rng)
    L = x0 - u * w
    R = L + w

    # Expand left
    for _ in 1:max_steps
        theta.values[idx] = L
        lp = _tempered_lp(theta, data, beta; ctr=ctr)
        lp < log_y && break
        L -= w
    end

    # Expand right
    for _ in 1:max_steps
        theta.values[idx] = R
        lp = _tempered_lp(theta, data, beta; ctr=ctr)
        lp < log_y && break
        R += w
    end

    # Shrinking: sample from [L, R] until we find a point above the slice
    for _ in 1:1024
        x1 = L + rand(rng) * (R - L)
        theta.values[idx] = x1
        new_lp = _tempered_lp(theta, data, beta; ctr=ctr)

        if new_lp > log_y
            return new_lp  # accept
        end

        # Shrink bracket
        if x1 < x0
            L = x1
        else
            R = x1
        end
    end

    # Exhausted iterations — restore original and return unchanged
    theta.values[idx] = x0
    return current_lp
end

"""Workspace-aware slice sampling — threads ws through _tempered_lp."""
function _slice_sample_coord!(theta::Theta, data::Data, idx::Int,
                               w::Float64, current_lp::Float64,
                               beta::Float64, rng::AbstractRNG,
                               ws::PTWorkspace;
                               max_steps::Int = 32,
                               ctr::Union{LikelihoodCounter, Nothing}=nothing)
    x0 = theta.values[idx]
    log_y = current_lp + log(rand(rng))

    u = rand(rng)
    L = x0 - u * w
    R = L + w

    for _ in 1:max_steps
        theta.values[idx] = L
        lp = _tempered_lp(theta, data, beta, ws; ctr=ctr)
        lp < log_y && break
        L -= w
    end

    for _ in 1:max_steps
        theta.values[idx] = R
        lp = _tempered_lp(theta, data, beta, ws; ctr=ctr)
        lp < log_y && break
        R += w
    end

    for _ in 1:1024
        x1 = L + rand(rng) * (R - L)
        theta.values[idx] = x1
        new_lp = _tempered_lp(theta, data, beta, ws; ctr=ctr)

        if new_lp > log_y
            return new_lp
        end

        if x1 < x0
            L = x1
        else
            R = x1
        end
    end

    theta.values[idx] = x0
    return current_lp
end

"""
    _tempered_lp(theta, data, beta; ctr) -> Float64

Tempered log-posterior: beta * log_L + log_pi.
"""
@inline function _tempered_lp(theta::Theta, data::Data, beta::Float64;
                               ctr::Union{LikelihoodCounter, Nothing}=nothing)
    lp = log_prior(theta)
    isfinite(lp) || return -Inf
    ll = _eval_ll(theta, data, ctr)
    isfinite(ll) || return -Inf
    return beta * ll + lp
end

"""Workspace-aware tempered log-posterior."""
@inline function _tempered_lp(theta::Theta, data::Data, beta::Float64,
                               ws::PTWorkspace;
                               ctr::Union{LikelihoodCounter, Nothing}=nothing)
    lp = log_prior(theta)
    isfinite(lp) || return -Inf
    ll = _eval_ll(theta, data, ctr, ws)
    isfinite(ll) || return -Inf
    return beta * ll + lp
end

# =====================================================================
# Random-walk Metropolis-within-Gibbs (RWM) within-model kernel
#
# Single-coord Gaussian random walk per active parameter, with per-coord
# σ adapted via Robbins-Monro to target ~0.44 acceptance (the optimum
# for univariate proposals; Roberts & Rosenthal 2001). Each coord costs
# ~1 likelihood eval; slice sampling costs ~5-10. On data-rich joint
# fits this is the difference between minutes and hours per round.
#
# Trade-offs vs slice:
#   * RWM mixes worse on heavy-tailed or strongly-correlated posteriors
#   * Slice handles multi-modality better (slice-along-coord can jump
#     across local barriers; RWM can't unless σ is large)
#   * RWM needs warmup adaptation; slice needs none
#
# Use case: joint RV+phot trans-dim PT where the per-iter likelihood
# cost is the bottleneck and the posterior is locally Gaussian. Falls
# back to slice for robustness when in doubt.
# =====================================================================

"""
    _within_model_move_rwm!(callback, theta, data, rng, ws, log_pi, log_L;
                              beta=1.0, adapt=true, ctr=nothing) -> Bool

Single-coord random-walk Metropolis-within-Gibbs with Robbins-Monro
per-coord σ adaptation. Updates `ws.rwm_sigmas[i]` toward the target
acceptance rate during the warmup window. Mutates `theta.values`,
`ws.rwm_attempts/accepts/sigmas`. Returns `true` if at least one
coord move was accepted.
"""
function _within_model_move_rwm!(callback, theta::Theta, data::Data,
                                   rng::AbstractRNG, ws::PTWorkspace,
                                   log_pi::Float64, log_L::Float64;
                                   beta::Float64 = 1.0,
                                   adapt::Bool = true,
                                   target_accept::Float64 = 0.44,
                                   ctr::Union{LikelihoodCounter, Nothing}=nothing)
    n_act = _active_unfrozen!(ws, theta.params, theta.td)
    n_act == 0 && return false

    layout = theta.params.layout
    current_lp = beta * log_L + log_pi

    any_accepted = false
    @inbounds for i in 1:n_act
        idx = ws.active_idx[i]
        pos = ws.active_pos[i]   # position in unfrozen vector

        old_val = theta.values[idx]
        σ = ws.rwm_sigmas[pos]
        prop = old_val + σ * randn(rng)

        # Reject out-of-bounds via prior — log_prior returns -Inf
        theta.values[idx] = prop
        new_lp = _tempered_lp(theta, data, beta, ws; ctr=ctr)
        ws.rwm_attempts[pos] += 1

        if log(rand(rng)) < new_lp - current_lp
            current_lp = new_lp
            ws.rwm_accepts[pos] += 1
            any_accepted = true
        else
            theta.values[idx] = old_val
        end
    end

    # Robbins-Monro adaptation of σ_i (only during warmup). Step size
    # 1/n^0.75 matches MoMS Eq. D1 (van den Bergh+ 2026) which is the
    # form Roberts-Rosenthal use to prove containment + diminishing
    # adaptation for adaptive Metropolis. Per-coord, so target_accept
    # = 0.44 (univariate optimum, RGG 1997).
    if adapt
        @inbounds for i in 1:n_act
            pos = ws.active_pos[i]
            n   = ws.rwm_attempts[pos]
            n >= 8 || continue   # need a few attempts before reacting
            rate = ws.rwm_accepts[pos] / n
            step = (rate - target_accept) / Float64(n)^0.75
            ws.rwm_sigmas[pos] *= exp(step)
            ws.rwm_sigmas[pos] = clamp(ws.rwm_sigmas[pos], 1e-6, 1e6)
        end
    end

    new_log_pi = log_prior(theta)
    new_log_L = _eval_ll(theta, data, ctr, ws)
    callback(new_log_pi, new_log_L)
    return any_accepted
end

function _select_strategy(td::TransDimConfig, rng::AbstractRNG)
    r = rand(rng)
    cumsum = 0.0
    for (i, w) in enumerate(td.birth_weights)
        cumsum += w
        if r < cumsum
            return td.birth_strategies[i]
        end
    end
    return td.birth_strategies[end]
end

# =====================================================================
# Circular-angle re-cut for the single-walker samplers (pt, rjmcmc, moms)
#
# These hold ONE state per replica or chain, and a single point says nothing
# about where a posterior's emptiest arc is, so the seam move of
# src/circular.jl needs a history: the cold state's angles over the second
# half of warmup. The window is re-cut once, at the end of warmup, and every
# live state is relabelled into it, so all production draws share one chart.
#
# The unit is a `circular_groups` group, not a parameter. With `td.planets` on,
# all three birth planets, and every birth ends in `_sort_group_periods!`, which
# copies raw Mo / Ω / ω between same-mode slots; with a window per slot a birth
# sorted into a slot whose window excludes the value dies on the prior while
# its reverse death does not, and the N_p posterior is biased. So same-mode
# slots are unified at sampler start and re-cut together, from their pooled
# draws. With births off every group is one parameter. Only ACTIVE draws vote:
# an inactive planet's slots hold stale values or MoMS off-values, and an
# astrometrically uncoupled companion's Ω is a prior draw (`is_as_active`);
# nothing constrains either.
#
# Nothing else these samplers cache depends on where the window sits: slice
# widths (`_prior_widths`) and the RWM σ start from the prior SPAN, which the
# move keeps, and the workspace likelihood caches are keyed on hashes of the
# quantities they were computed from, so a relabel cannot leave one stale.
# =====================================================================

"""
    _CircularWarmupTrace(params, groups, n_record; cap = 2000)

Bounded warmup history of the circular parameters in one cold state, pooled
per group of `groups` ([`circular_groups`](@ref)). Fed once per iteration over
`n_record` iterations, it keeps every `cld(n_record, cap)`-th state, so at most
`cap` draws per member, spread over the whole window rather than bunched at its
start.
"""
mutable struct _CircularWarmupTrace
    groups::Vector{Vector{Tuple{Int,Int}}}   # (unfrozen position, owning planet)
    slots::Vector{Vector{Int}}               # theta slot of each member
    node::Vector{Vector{Bool}}               # member is an Ω
    draws::Vector{Vector{Float64}}           # pooled history, one per group
    every::Int
    tick::Int
end

function _CircularWarmupTrace(params::Params, groups, n_record::Integer;
                              cap::Int = 2000)
    L = params.layout
    slots = [Int[L.unfrozen_idx[d] for (d, _) in grp] for grp in groups]
    node  = [Bool[startswith(L.unfrozen_names[d], "Omega_") for (d, _) in grp]
             for grp in groups]
    return _CircularWarmupTrace(collect(groups), slots, node,
                                [Float64[] for _ in groups],
                                max(1, cld(Int(n_record), cap)), 0)
end

function _record_circular_warmup!(tr::_CircularWarmupTrace, theta::Theta)
    isempty(tr.groups) && return tr
    tr.tick += 1
    (tr.tick - 1) % tr.every == 0 || return tr
    td = theta.td
    @inbounds for g in eachindex(tr.groups), (j, (_, k)) in enumerate(tr.groups[g])
        if td !== nothing
            # Owner 0 is the star's (i★): always there.
            1 <= k <= length(td.planet_active) && !td.planet_active[k] && continue
            tr.node[g][j] && !is_as_active(td, k) && continue
        end
        push!(tr.draws[g], Float64(theta.values[tr.slots[g][j]]))
    end
    return tr
end

"""
    _recut_circular_warmup!(tr, params, states; transforms = ())
        -> Vector{@NamedTuple{pos::Int, lo::Float64, hi::Float64, shift::Float64}}

Re-cut each traced group from its pooled warmup history
([`recut_circular_group!`](@ref)) and relabel every member's value in every
`Theta` of `states` -- ALL the sampler's live states, hot replicas and inactive
slots included -- into the member's new window. Returns one entry per member
that moved: its unfrozen position, new `(lo, hi)`, and `shift = lo_new -
lo_old`, so the caller can relabel whatever else it keeps (stored draws), shift
the MoMS off-values, and refresh its cached log-densities before the next
evaluation. Must run where no other task is evaluating the target: the layout
is shared by every `Theta` built from `params`.
"""
function _recut_circular_warmup!(tr::_CircularWarmupTrace, params::Params, states;
                                 transforms = ())
    L = params.layout
    moved = @NamedTuple{pos::Int, lo::Float64, hi::Float64, shift::Float64}[]
    for g in eachindex(tr.groups)
        grp, draws = tr.groups[g], tr.draws[g]
        old_lo = Float64[L.unfrozen_priors[d].lo for (d, _) in grp]
        win = isempty(draws) ? nothing :
              recut_circular_group!(params, grp, draws; transforms)
        empty!(draws)
        win === nothing && continue
        for (j, (d, _)) in enumerate(grp)
            lo, hi = bounds(L.unfrozen_priors[d])
            s = tr.slots[g][j]
            for th in states
                th.values[s] = circular_relabel(th.values[s], lo, hi)
            end
            push!(moved, (pos = d, lo = lo, hi = hi, shift = lo - old_lo[j]))
        end
    end
    return moved
end

# Several chains' warmup traces as one: the multi-chain re-cut pools them.
function _pool_circular_traces(trs)
    t1 = first(trs)
    draws = [reduce(vcat, (t.draws[g] for t in trs); init = Float64[])
             for g in eachindex(t1.groups)]
    return _CircularWarmupTrace(t1.groups, t1.slots, t1.node, draws, t1.every, t1.tick)
end

"""
    _warmup_recut!(tr, params, theta, rv, transforms) -> moved

The end-of-warmup re-cut of one chain's `theta` ([`_recut_circular_warmup!`](@ref)).
With a rendezvous `rv` (several chains over one `Params`) the chain waits for the
others; the last to arrive re-cuts from every chain's pooled trace and relabels
every chain's state, and all of them get the same `moved`.
"""
function _warmup_recut!(tr::_CircularWarmupTrace, params::Params, theta::Theta,
                        rv::Union{Nothing,_Rendezvous}, transforms)
    rv === nothing && return _recut_circular_warmup!(tr, params, (theta,); transforms)
    return _rendezvous!(rv, (tr, theta)) do pl
        _recut_circular_warmup!(_pool_circular_traces([p[1] for p in pl]), params,
                                [p[2] for p in pl]; transforms)
    end
end

"""
    _multichain_recut_setup!(target, saved, n_chains, n_warmup, permutable)
        -> Union{Nothing,_Rendezvous}

Before the chains of a multi-chain rjmcmc / moms run start: the rendezvous at
which they will re-cut the circular seams at the end of warmup, or `nothing`
when there is nothing to re-cut or no re-cut to do. `saved` holds each chain's
checkpointed state (`nothing` for a fresh one). When some chain is already past
warmup, the windows it saved -- the re-cut ones, shared by all -- are put back
here, before any chain starts, and no further re-cut is made: a chain still in
warmup could otherwise move them under one that is sampling.
"""
function _multichain_recut_setup!(target::NereusTarget, saved, n_chains::Int,
                                  n_warmup::Int, permutable::Bool)
    params = target.params
    isempty(circular_groups(params; permutable)) && return nothing
    st = saved === nothing ? Any[nothing for _ in 1:n_chains] : saved
    its = Int[s === nothing ? -1 : s.iter::Int for s in st]
    if any(>=(n_warmup), its)
        _restore_shared_windows!(params, st[argmax(its)].windows, (target.transform,))
        return nothing
    end
    return n_warmup > 0 ? _Rendezvous(n_chains) : nothing
end

# =====================================================================
# Checkpoint helpers for the state that does not sit in plain locals
# =====================================================================

# The workspace: the RWM scales and their counters (adaptation state), and the
# likelihood caches, which are restored as they were rather than rebuilt cold.
# `scratch_theta` and `population` are proposal scratch that reference Params;
# `rv_noise` is likelihood scratch (buffers and resolved layout slots).
# `phot_data` is derived from the data alone and is rebuilt on first use.
# `agp` holds ActivityGP solver buffers, rebuilt on first use after a resume.
# `tomo`, `rv_channel` and `rv_orbit` are the residual-map, RV-channel and
# orbital-phase scratch: rebuilt on first use, and `tomo` and `rv_channel` hold
# a reference to Params that a snapshot would deep-copy. `iad_r` is overwritten
# in full by every IAD likelihood call.
const _WS_NOT_SAVED = (:scratch_theta, :population, :rv_noise, :phot_data, :agp,
                       :tomo, :rv_channel, :rv_orbit, :iad_r)

function _ws_snapshot(ws::PTWorkspace)
    fs = Tuple(f for f in fieldnames(PTWorkspace) if f ∉ _WS_NOT_SAVED)
    return NamedTuple{fs}(map(f -> deepcopy(getfield(ws, f)), fs))
end

function _ws_restore!(ws::PTWorkspace, s::NamedTuple)
    for f in keys(s)
        dst, src = getfield(ws, f), getfield(s, f)
        if dst isa Vector{Vector{Int}}
            foreach(copy!, dst, src)
        elseif dst isa AbstractArray
            copyto!(dst, src)
        else
            setfield!(ws, f, src)
        end
    end
    return ws
end

# Informed births (InformedBirth, JointInformedBirth) cache their periodogram
# and BLS peaks in the process-global `_PEAK_CACHES` / `_BLS_CACHES`
# (src/transdim/birth_strategies.jl), keyed by `_active_set_signature(theta,
# objectid(rng))`, and refresh an entry only every INFORMED_CACHE_INTERVAL
# calls, so which peaks a birth sees depends on the run's history. A resumed
# chain has a new rng object and so new keys. The chain therefore notes, before
# each planet move, the state behind every signature it presents; a checkpoint
# saves the entries those signatures hold, and a resume re-keys them to its own
# rng. Entries are counted exactly as before, so the caches' size-triggered
# wipe also fires where it did.
const _InformedSeen = Dict{UInt64, Tuple{Vector{Float64}, TransDimState}}

function _note_informed!(seen::_InformedSeen, theta::Theta, rng::AbstractRNG)
    id = objectid(rng)
    sig = _active_set_signature(theta, id)
    haskey(seen, sig) || (seen[sig] = (copy(theta.values), copy(theta.td)))
    # A death's reverse density can fill the entry of the state it leads to.
    for k in active_planets(theta.td)
        td_k = copy(theta.td)
        deactivate_planet!(td_k, k)
        sig_k = _active_set_signature(Theta{Float64}(theta.params, theta.values; td = td_k), id)
        haskey(seen, sig_k) || (seen[sig_k] = (copy(theta.values), td_k))
    end
    return nothing
end

_informed_snapshot(::Nothing) = nothing
function _informed_snapshot(seen::_InformedSeen)
    out = Tuple{Vector{Float64}, TransDimState,
                Union{Nothing, PeakCache}, Union{Nothing, BLSCache}}[]
    for (sig, (vals, tds)) in seen
        pk = lock(() -> get(_PEAK_CACHES, sig, nothing), _PEAK_CACHE_LOCK)
        bl = lock(() -> get(_BLS_CACHES, sig, nothing), _BLS_CACHE_LOCK)
        pk === nothing && bl === nothing && continue
        push!(out, (vals, tds, deepcopy(pk), deepcopy(bl)))
    end
    return out
end

function _informed_restore!(seen::_InformedSeen, saved, params::Params,
                            rng::AbstractRNG)
    saved === nothing && return seen
    id = objectid(rng)
    # Copies: the chain mutates these entries, and the saved ones still belong
    # to its checkpoint slot, which another chain's write may serialize before
    # this chain replaces it.
    for (vals, tds, pk, bl) in saved
        sig = _active_set_signature(Theta{Float64}(params, vals; td = tds), id)
        seen[sig] = (vals, tds)
        pk === nothing ||
            lock(() -> (_PEAK_CACHES[sig] = deepcopy(pk)), _PEAK_CACHE_LOCK)
        bl === nothing ||
            lock(() -> (_BLS_CACHES[sig] = deepcopy(bl)), _BLS_CACHE_LOCK)
    end
    return seen
end
