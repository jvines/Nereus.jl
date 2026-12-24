# Trans-dim parallel-tempered affine-invariant ensemble MCMC.
#
# `sample_transdim_pt_emcee` extends `sample_pt_emcee` with MoMS variable-
# selection moves on the planet count. Each walker maintains its own
# `TransDimState` (which planets are active); at each step we interleave
# the standard stretch ensemble move (operating on continuous params)
# with a MoMS birth/death move (operating on the planet activation
# bits, with a Gaussian random walk on the activated/deactivated
# planet's continuous params).
#
# Constant-dimension parameter space (à la van den Bergh+ 2026,
# arXiv:2604.27791): inactive planets sit at deterministic "off-values",
# so the parameter vector length is always max_kplanet × per-planet
# slots. Stretch moves on inactive slots are harmless (they propose
# new off-values which are then rejected via the spike-and-slab prior
# at the next MoMS evaluation).
#
# Supports planet trans-dim, noise-model trans-dim, or both: `td.planets`
# and `td.noise` are independent, and at least one must be set. Noise
# toggling has its own annealed birth (`n_noise_bridge`/`n_noise_relax`),
# its own swap move (`noise_swap`), and per-temperature accept/propose
# accounting in `noise_td_proposed`/`noise_td_accepted`.
#
# Full-circle angles (Mo, Ω, λ, ω under `:ew`; src/circular.jl) are re-charted
# during burn-in on `sample_pt_emcee`'s schedule (`_pt_recut_due`), except
# that only active slots vote and same-mode planet slots share one window per
# angle, because births re-sort planets between them (`_td_ensemble_recut!`).

using Random: AbstractRNG, MersenneTwister
using Statistics: mean, median, quantile, std
import MCMCChains

export sample_transdim_pt_emcee, TransDimPTemceeResult

"""
    TransDimPTemceeResult

Output of `sample_transdim_pt_emcee`. Same fields as `PTemceeResult`,
plus per-sample planet activation state (concatenated as additional
columns of `chains` — `:n_planets` plus one column per planet slot).
"""
struct TransDimPTemceeResult
    chains::MCMCChains.Chains
    log_evidence::Float64
    evidence_report::Any
    acceptance_within::Vector{Float64}
    acceptance_swap::Vector{Float64}
    acceptance_transdim::Vector{Float64}      # per-planet
    betas::Vector{Float64}
    n_evals::Int
    # RAW trans-dim move counts — rates alone are not diagnostics: a
    # rounded rate of 0.000 (or an uninstrumented 0/0) reads as "frozen"
    # while the chain is in fact transitioning (HD 18599 post-mortem).
    td_proposed::Vector{Int}                  # per-planet, planet moves
    td_accepted::Vector{Int}                  # per-planet, planet moves
    noise_td_proposed::Vector{Int}            # per-temp, noise toggles
    noise_td_accepted::Vector{Int}            # per-temp, noise toggles
    # Per-temp planet moves split by direction. A death acceptance RATE per
    # rung is the only way to test whether the ladder is hot enough for PT to
    # rescue an entrenched model order: if even the hottest rung's death
    # acceptance is ~0, swaps have nothing to propagate down to β=1.
    planet_birth_proposed::Vector{Int}        # per-temp
    planet_birth_accepted::Vector{Int}        # per-temp
    planet_death_proposed::Vector{Int}        # per-temp
    planet_death_accepted::Vector{Int}        # per-temp
    # The ladder, swap acceptance and swap mean distance at every step, and
    # <log L> per rung -- see `LadderHistory`. The swap distance runs over the
    # dimensions active in both walkers.
    ladder::LadderHistory
    # How the run ended: `(; stopped, step, n_steps, n_draws, stop_file)`, with
    # `stopped` one of "steps", "converged", "interrupted", "requested",
    # "max_seconds", "max_evals". See src/graceful_stop.jl.
    stop::NamedTuple
    # Within-rung acceptance of the differential-evolution move (`de_move`),
    # per temp; NaN where none was proposed. `acceptance_within` is the stretch's.
    acceptance_de::Vector{Float64}
    # The collective-drift check of the β = 1 ensemble (`ensemble_drift`), or
    # `nothing` when the run was too short to test.
    drift::Union{Nothing, Dict{String, Any}}
    # The steps before the recording began: `n_burnin`, or more when
    # `extend_burnin` ran burn-in on while the β = 1 rung was split, plus the
    # steps `trim_burnin` dropped.
    n_burnin_used::Int
    # The recorded (thinned) steps `trim_burnin` dropped, and the settling test
    # within each model, run whether or not it is on (see `PTemceeResult`).
    n_trimmed::Int
    burnin_trim::NamedTuple
    # Noise swaps per temperature (cold first) by move: `stale_*` the move that
    # draws only the incoming member's own parameters (`propose_noise_swap`),
    # `state_*` the state proposals (src/transdim/proposals/state_proposals.jl).
    # Counted since the start or the last resume.
    noise_swaps::NamedTuple
    # The planet<->activity-noise swap (a k-changing move of its own): proposed and
    # accepted over the run, and the two directions (planet -> noise model,
    # noise model -> planet). Counted in the sampling loop since the move existed;
    # reported here so a run's k transitions are all in the result.
    planet_noise_swap::Dict{String, Int}
    # Period jumps: raw counts by (temperature, planet slot), including burn-in.
    period_jump_proposed::Matrix{Int}
    period_jump_accepted::Matrix{Int}
    transdim_moves::AbstractVector{TransDimMove}
    informed_context::Union{Nothing,Dict{String,Any}}
end

# ------------------------------------------------------------------
# Science-only live readout for the β=1 ensemble. Keep its historical
# per-walker, active-conditional statistics (including period-ordered slots),
# diagnostic cap and rare-slot rules for progress reporting. This is not the
# convergence_stop verdict: `_stop_fit_convergence` assesses the final chain
# with fit health's parameter set, masks, splitting and thresholds.
# `canon` folds cyclic inclinations and the stellar spin. Full-circle angles
# are not unwrapped here: same-mode slots share a window and the statistics
# permute slots by period, which a per-column unwrap would split.
# ------------------------------------------------------------------
function _td_convergence(samples::AbstractMatrix, keep_idx::Int, n_walkers::Int,
                         col_names::Vector{Symbol}, gate::Vector{Symbol},
                         model_params; cap::Int = 2000,
                         fold::AbstractVector{Int} = Int[],
                         canon::Union{Nothing, AngleCanon} = nothing)
    ac = canon === nothing ? AngleCanon(collect(Int, fold), nothing, Float64[], Int[]) : canon
    (n_walkers < 2 || keep_idx < 4 * n_walkers) && return nothing
    keep_idx % n_walkers == 0 || return nothing
    n_step = keep_idx ÷ n_walkers
    n_step < 4 && return nothing
    stride = max(1, n_step ÷ cap)
    kept = 1:stride:n_step
    nk = length(kept)
    # Only the columns the statistics read: the gating set, the activity bits
    # and the planet-slot parameters the relabelling sorts by.
    cols = Int[i for (i, nm) in enumerate(col_names)
               if nm in gate || startswith(String(nm), "planet_active_") ||
                  occursin(r"_k\d+$", String(nm))]
    M = Matrix{Float64}(undef, nk * n_walkers, length(cols))
    @inbounds for (si, s) in enumerate(kept), w in 1:n_walkers
        row = (si - 1) * n_walkers + w
        src = (s - 1) * n_walkers + w
        flip = canon_row_flips(ac, samples, src)
        for (j, c) in enumerate(cols)
            M[row, j] = canon_value(ac, samples, src, c, flip)
        end
    end
    st = try
        _convergence_stats(MCMCChains.Chains(M, col_names[cols]), n_walkers;
                           params = gate, model_params)
    catch err
        err isa InterruptException && rethrow()
        return nothing
    end
    st.failure === nothing || return nothing
    rhf = filter(isfinite, st.rh)
    isempty(rhf) && return nothing
    bf = filter(isfinite, st.es)
    tf = [t for (t, g) in zip(st.et, st.gate_ess) if g && isfinite(t)]
    (mean(rhf), maximum(rhf), isempty(bf) ? 0.0 : mean(bf),
     # nothing ESS-gated (every slot is rare): no ESS requirement, as the report
     isempty(tf) ? Inf : minimum(tf))
end

include("pt_debug_events.jl")

# Debug event log for trans-dim moves, gated by ENV["TD_DEBUG_BIRTHS"]="1".
# Each event: (step, temp, P, code, dll) with code 1=birth accepted, 2=death
# accepted (P of the killed planet), 3=multi-try selected a candidate
# (pre-accept), 4=multi-try candidate evaluated. dll = candidate logL − the
# walker's current logL (NaN where not applicable). Read
# Nereus._TD_DEBUG_EVENTS after a run to autopsy why a specific planet
# never survives. Disk-backed and cleared at sampler start; indexing and
# iteration read every event, including the hot rungs, without retaining them.
const _TD_DEBUG_EVENTS = DiskDebugEvents()
const _TD_DEBUG_LOCK = ReentrantLock()
@inline function _td_debug!(on::Bool, step::Int, t::Int, P::Float64, code::Int,
                             dll::Float64 = NaN)
    on || return nothing
    lock(_TD_DEBUG_LOCK) do
        push!(_TD_DEBUG_EVENTS, (Float64(step), Float64(t), P, Float64(code), dll))
    end
    nothing
end

# After a birth, `_sort_group_periods!` may have moved the NEWBORN's params
# to a different slot than the newly-activated bit (insertion ordering). Find
# the active slot of `new_theta` whose period matches no active slot of the
# pre-move `old_theta` — that's where the newborn lives (periods are exact
# copies under the sort, so == is safe). Refinement and the birth autopsy
# must target this slot, not the bit-flip slot.
function _newborn_slot(old_theta::Theta, new_theta::Theta, fallback::Int)
    tdn = new_theta.td; tdo = old_theta.td
    (tdn === nothing || tdo === nothing) && return fallback
    @inbounds for k in eachindex(tdn.planet_active)
        tdn.planet_active[k] || continue
        Pk = planet_P(new_theta, k)
        matched = false
        for j in eachindex(tdo.planet_active)
            tdo.planet_active[j] || continue
            if planet_P(old_theta, j) == Pk
                matched = true
                break
            end
        end
        matched || return k
    end
    return fallback
end

# Reversible-jump derivation (densities on raw, active parameters).
# Let x have n planets, z be a newborn block, b_n/d_n the boundary-aware
# birth/death probabilities, G(x) the number of nonfull interchangeable groups,
# and h_s(beta) the selected strategy's weight. The actual forward density is
#   Q_B = h_s b_n q_s(z | x) / G(x),
# and deleting that planet has Q_D = h_s d_{n+1}/(n+1). Thus
#   log A_B = beta*(log L(y)-log L(x)) + log p(y)-log p(x)
#           + log d_{n+1}-log(n+1)-log b_n+log G(x)-log q_s(z|x).
# Death uses the negative expression at its inverse birth state, including
# +log q_s(z|x) and -log G(x). Strategy weights cancel because they depend
# only on temperature, not direction or model. The indicator prior is included
# in p: each added planet contributes log[p_include/(1-p_include)]. The slab
# and its allowed/orbit-ordered mass are not silently renormalized. Insertion
# sorting is a unit-Jacobian permutation on interchangeable physical planets.
# All MoMS kernels within a group are explicitly tied, so redundant masks do
# not select different proposal laws for the same physical state.
#
# For informed births, q_s = q(M_sec) * SUM_c w_c q_c(log x_P)/x_P
# * PRODUCT_j q_c(z_j | x_P, eccentricity), with a separate prior component.
# The sum is over joint components, not a product of marginal mixtures. 1/x_P
# converts log-period (or log-a) density to the actual slot's units; lognormal
# amplitudes likewise include 1/K. Frozen slots are neither drawn nor scored.
# Normal/lognormal draws outside bounds are rejection mass, not truncated
# densities. A wrapped anchor has SUM_j Normal(t-mu+j*T;0,sigma) on exactly
# [lo,min(hi,lo+T)); it has zero informed density at other epoch copies.
# MoMS' finite eight retries use phi(v)*SUM_{j=0}^7(1-Z)^j, not phi(v)/Z.
#
# Offset compensation is gamma' = gamma - m(z) for birth, gamma = gamma'+m(z)
# for death, where m is each group's formal-error-weighted newborn RV mean.
# The extended map (x,z,gamma) -> (x,z,gamma-m(z)) is triangular with diagonal
# identity, so |J|=1, even though m depends on period/amplitude/phase/eccentricity.
# The shifted gamma's prior and likelihood MUST be scored at the endpoint.
# Our residual proposal subtracts DATA medians rather than sampled gamma, so
# evaluating the death's q before this inverse gamma shift gives the same q.
# Learned proposal contexts are fixed before recording; unseen keys evaluate
# a deterministic function of the exact inverse state without learning it.
# Both directions therefore use the same q, including after freezing/resume.
# If a selected group has no peaks, the prior fallback retains that group and
# any pre-drawn M_sec. Selecting a second group would add extra mixture mass
# into another group's births that its death density does not contain.
#
# A period jump keeps dimension fixed. For the frozen informed setup S,
#   log A_J = beta*Delta log L + Delta log p + log q_S(u)-log q_S(u'),
# where u=(P,K,t) and eccentricity/other held coordinates condition both q's.
# The complete wrapped-image sum and reachable support are used in both terms.
# For a harmonic P'=rP, r and 1/r have equal choice probability, giving +log r.
# Compensation gamma'=gamma+m(u)-m(u') adds no further determinant: the
# informed map has |J|=1 and the harmonic map |J|=r. This sampler stores raw
# priors, so there is no additional flat/log-coordinate Jacobian to remove.
#
# Preserve the formal-error-weighted RV mean of each sampled gamma group.
# `source` holds the newborn (birth, sign = -1) or killed (death, sign = +1)
# planet, before a MoMS death resets its slots. Delta depends only on that
# planet and the data: this triangular map has unit Jacobian, so log_q is unchanged.
function _td_shift_rv_offsets!(proposal::Theta, source::Theta, k::Int,
                                data::Data, sign::Float64; exclude=())
    source.params.config.parametrization.marginalize_gamma && return proposal
    has_rv(source.params.config.planet_modes[k]) || return proposal
    isempty(data.t_rv) && return proposal
    layout = proposal.params.layout
    gamma = layout.systemic.rv_gamma
    sampled = filter(j -> j in layout.unfrozen_idx && j ∉ exclude, unique(gamma))
    isempty(sampled) && return proposal
    # Prior births can fall outside the eccentricity disk. Leave those for the
    # likelihood's hard rejection without evaluating a non-elliptic RV orbit.
    e, _ = planet_e_w(source, k)
    0 <= e < 1 || return proposal
    signal = _add_planet_rv!(zeros(Float64, length(data.t_rv)), source, data, k)
    for j in sampled
        wsum = 0.0
        wvsum = 0.0
        for i in eachindex(data.t_rv)
            gamma[data.rv_inst[i]] == j || continue
            w = inv(data.rv_err[i]^2)
            wsum += w
            wvsum += w * signal[i]
        end
        wsum > 0 && (proposal.values[j] += sign * (wvsum / wsum))
    end
    return proposal
end

# Each slot has its own fixed-k proposal. Its reference is the highest
# logπ + logL COLD walker in which that slot is active, including that walker's
# entire active set when subtracting the OTHER planets. No active cold walker
# means no refresh for that slot (retain its previous setup, possibly nothing).
# Called only on `_period_jump_refresh_due`: adaptation ends at the first
# recorded step, so every recorded transition uses one fixed proposal object.
function _td_period_jump_refresh!(plan::PeriodJumpPlan, theta::Theta,
                                  state, td_states, logπ_arr, logL_arr,
                                  unfrozen_idx, data::Data)
    for (i, k) in enumerate(plan.planets)
        best = 0; bv = -Inf
        for w in axes(state, 2)
            tds = td_states[1, w]
            k <= length(tds.planet_active) && tds.planet_active[k] || continue
            v = logπ_arr[1, w] + logL_arr[1, w]
            (isfinite(v) && v > bv) && (bv = v; best = w)
        end
        best == 0 && continue
        _pj_load!(theta, state, 1, best, unfrozen_idx, nothing)
        copy_into!(theta.td, td_states[1, best])
        plan.setups[i] = _period_jump_setup(theta, k, data)
    end
    return plan
end

# The joint map (u, γ) -> (u', γ + Δ(u) - Δ(u')) has unit Jacobian.
# The proposal density on u and its Hastings correction are unchanged.
function _td_period_jump_propose!(theta::Theta, i::Int, plan::PeriodJumpPlan,
                                  data::Data, rng::AbstractRNG, offset_shift::Bool)
    k = plan.planets[i]
    offset_shift && _td_shift_rv_offsets!(theta, theta, k, data, 1.0)
    lq = _period_jump_propose!(theta, i, plan, data, rng; exact_wrap = true)
    isfinite(lq) || return lq
    offset_shift && _td_shift_rv_offsets!(theta, theta, k, data, -1.0)
    return lq
end

# Unlike pt_emcee, transdim_pt_emcee stores RAW x and RAW logπ, not flat y
# and logπ + Σy. Thus Δlogπ here already is the raw-prior difference; there
# is no flat-scale Jacobian to subtract. The active set is unchanged, so all
# inclusion/spike terms cancel. `eval!` is the same reference/likelihood split
# used by the within-model stretch and DE moves (also for untemper_transit).
function _td_period_jump_sweep!(eval!::F, state::Array{Float64,3}, td_states,
                                logπ_arr, logL_arr, βs, plan::PeriodJumpPlan,
                                data::Data, prob::Float64, rngs, bufs, thetas,
                                unfrozen_idx, offset_shift::Bool,
                                proposed, accepted; observe = nothing) where {F}
    n_t, n_w, n_dim = size(state)
    n_evals = Threads.Atomic{Int}(0)
    chunks = _chunk_ranges(n_t * n_w, length(bufs))
    Threads.@threads :static for slot in eachindex(chunks)
        for task_idx in chunks[slot]
            t = (task_idx - 1) ÷ n_w + 1
            w = (task_idx - 1) % n_w + 1
            rng = rngs[task_idx]; buf = bufs[slot]; theta = thetas[slot]
            tds = td_states[t, w]
            for (i, k) in enumerate(plan.planets)
                k <= length(tds.planet_active) && tds.planet_active[k] || continue
                rand(rng) < prob || continue
                _pj_load!(theta, state, t, w, unfrozen_idx, nothing)
                copy_into!(theta.td, tds)
                Threads.atomic_add!(proposed[t, k], 1)
                lq = _td_period_jump_propose!(theta, i, plan, data, rng, offset_shift)
                isfinite(lq) || continue
                @inbounds for d in 1:n_dim
                    buf[d] = theta.values[unfrozen_idx[d]]
                end
                lp, ll = eval!(buf, t, w, slot)
                Threads.atomic_add!(n_evals, 1)
                log_ratio = βs[t] * (ll - logL_arr[t, w]) +
                            (lp - logπ_arr[t, w]) + lq
                if log(rand(rng)) < log_ratio
                    @inbounds for d in 1:n_dim
                        state[t, w, d] = buf[d]
                    end
                    logπ_arr[t, w] = lp
                    logL_arr[t, w] = ll
                    Threads.atomic_add!(accepted[t, k], 1)
                    observe === nothing || observe(:period_jump, t, w)
                end
            end
        end
    end
    return n_evals[]
end

# Per-parameter RWM step size for post-birth refinement, in NATURAL units.
# Period is BLS-precise so it gets a tiny step; geometry/eccentricity get
# fixed moderate steps; K/rr scale with their value. `time_param` distinguishes
# Tc/Tp (days) from Mo (radians) for the time anchor. The transit phase phic is
# in radians; a transit pins it like Tc: 0.01 rad is 0.002-0.02 d at P = 1-10 d,
# Tc's 0.01 d step. Without a transit (phic is the default anchor, so this is
# every RV or astrometric planet) it is pinned as Mo + ω was, and takes Mo's
# 0.05 rad: at low e φ_c = π/2 − λ.
@inline function _refine_sigma(blk, slot, val::Float64, time_param::Symbol)
    if slot == blk.P
        return max(1e-6, 1e-4 * abs(val))
    elseif has_geometry(blk) && slot == blk.b
        return 0.08
    elseif has_geometry(blk) && slot == blk.r
        return max(1e-4, 0.1 * abs(val))
    elseif slot == blk.t
        return (time_param === :Tc || time_param === :Tp ||
                (time_param === :phic && has_geometry(blk))) ? 0.01 : 0.05
    elseif slot == blk.e1 || slot == blk.e2
        return 0.05
    elseif has_K(blk) && slot == blk.K
        return max(0.5, 0.1 * abs(val))
    else
        return 0.05
    end
end

# ------------------------------------------------------------------
# Circular re-cut of the trans-dim ensemble (see src/circular.jl).
#
# Same move as sample_pt_emcee's -- the seam of a full-circle angle is a chart,
# so it is moved to the emptiest arc of the cold ensemble and every walker at
# every rung is relabelled -- except that same-mode planet slots move as one
# group (`circular_groups`, which says why they must share a window) and only
# ACTIVE slots vote. An inactive planet's values are a MoMS off-value or
# stretch drift, and an astrometrically uncoupled companion's Ω is a prior
# draw (`TransDimState.as_active`); neither is a posterior draw.
#
# Serial, between steps, no randomness. The cached logπ / logL stay valid: the
# prior is uniform over one period in either window and the likelihood is
# periodic in these angles, so each walker's physical state and log-density are
# unchanged up to rounding. A full-circle angle's MoMS off-values move WITH the
# window rather than being relabelled: they are the prior's median by
# construction (`MoMSBirth`),
# i.e. the old window's midpoint, and a move is needed when the posterior
# straddles the old seam -- which tends to put the new seam near that midpoint.
# Relabelled, the off-value would then sit on the new seam and centre every
# blind birth on the emptiest arc of the posterior. A polar angle's off-value is
# relabelled instead (`moved_off_value`): it is π/2, and a fixed place in the
# chart would land on a pole, where a Sine prior vanishes. Birth and death read the
# same off-value and the same bounds, so the kernel stays balanced; it is
# adapted here like the Robbins-Monro scales, during burn-in only. Every other
# birth draws from, or wraps into, the layout's bounds and so follows the window
# by itself.
# ------------------------------------------------------------------
function _td_ensemble_recut!(state::Array{Float64,3},
                             td_states::AbstractMatrix{TransDimState},
                             params::Params, groups, strategy::MoMSBirth,
                             transforms, moved::Dict{String,NTuple{2,Float64}})
    L = params.layout
    n_t, n_w = size(state, 1), size(state, 2)
    draws  = Float64[]
    old_lo = Float64[]
    for grp in groups
        empty!(draws)
        for (d, k) in grp
            is_node = startswith(L.unfrozen_names[d], "Omega_")
            @inbounds for w in 1:n_w
                tds = td_states[1, w]
                # Owner 0 is the star's (i★): always there.
                (k == 0 || k > length(tds.planet_active) || tds.planet_active[k]) ||
                    continue
                is_node && !is_as_active(tds, k) && continue
                push!(draws, state[1, w, d])
            end
        end
        isempty(draws) && continue
        empty!(old_lo)
        for (d, _) in grp
            push!(old_lo, L.unfrozen_priors[d].lo)
        end
        win = recut_circular_group!(params, grp, draws; transforms = transforms)
        win === nothing && continue
        # Each member's own bounds: members share `lo`, each keeps its own span.
        for (m, (d, k)) in enumerate(grp)
            lo, hi = bounds(L.unfrozen_priors[d])
            # Every walker, active or not: an inactive λ still carries its prior.
            @inbounds for w in 1:n_w, t in 1:n_t
                state[t, w, d] = circular_relabel(state[t, w, d], lo, hi)
            end
            if 1 <= k <= length(strategy.slot_indices)
                i = findfirst(==(d), strategy.slot_indices[k])
                i === nothing ||
                    (strategy.off_values[k][i] = moved_off_value(strategy.off_values[k][i],
                                                                 L.unfrozen_priors[d],
                                                                 lo - old_lo[m]))
            end
            moved[L.unfrozen_names[d]] = (Float64(lo), Float64(hi))
        end
    end
    return nothing
end

# ------------------------------------------------------------------
# Stranded walkers, trans-dim (burn-in only). Same argument and bound as
# `_pt_prune_stranded!` (src/samplers/pt_emcee.jl), in the joint space of
# (model, parameters). Here a walker can also be stranded in the WRONG MODEL: a
# walker without the planet can only gain it by a birth that lands on the period,
# phase and amplitude at once. Measured on an easy 12.3 d RV target with 16
# temps and informed births: 13% of the cold rung still sat in the 0-planet
# model, Δln p = 70 down, at the end of the old 1000-step burn-in.
#
# Differences from the fixed-dim version:
#  - A is the best walker's MODEL only, and Laplace runs over that model's
#    active dimensions (an inactive slot has no prior density to integrate).
#    `owner[d]` is 0 for an always-on dimension, k > 0 for planet slot k and
#    -j for noise model j. A walker outside A -- in another model, or more than
#    `allow` below the best walker -- is a candidate.
#  - The bound: the spike-slab prior over (planet indicators, active
#    parameters) is normalised, but the noise indicators carry no prior, so the
#    joint prior integrates to at most 2^n_noise_toggle. The cut is lowered by
#    that factor.
#  - A walker moved onto a survivor takes the survivor's whole TransDimState.
#  - Walkers live in x, not on the flat scale: Laplace, the axis widths and the
#    draws about the survivors all work on the flat scale of the best model's
#    active dimensions, mapped back to x.
#  - A walker followed to its own mode is followed in its own model, over that
#    model's active dimensions; the walkers that move with it are those of the
#    same model, at this pass and the last, inside that mode at both. It is on
#    the flank of A's own mode only if it is in A's model.
# As there, a model a rung has only just found -- fewer than m + 2 walkers in
# it, or a singular Σ_A -- takes its volume from the axis widths at the top the
# best walker climbs to (`evalf(x, tds)` returns its (log π, log L)), and only
# once the rung has stopped climbing; a walker moves only once it is stranded at
# two passes running, and from below the cut only if it is not climbing fast
# enough to clear it by the next pass; it is drawn about a survivor picked at
# random (a walker in the upper half of A, or the climbed top), never copied
# while an evaluator is given; and a pass moves at most as many walkers as A
# holds (one more for the top). `memory` is the record of the previous pass,
# its `key` each slot's model. Coordinates `held` by `burnin_hold` are left
# out of the active set: every walker shares them, the climb and the draws leave
# them, and their share of the density (`held_logπ`) comes out of the bound, as
# in `_pt_prune_stranded!`.
# `rungs`, as there: the rungs worked on; the record covers every rung.
# ------------------------------------------------------------------
function _td_prune_stranded!(state::Array{Float64,3},
                             td_states::AbstractMatrix{TransDimState},
                             logπ_arr::Matrix{Float64}, logL_arr::Matrix{Float64},
                             βs::Vector{Float64},
                             flat_shift::Vector{Union{Nothing,Float64}},
                             owner::Vector{Int}, n_noise_toggle::Int, rng;
                             tau::Float64 = 10.0, evalf = nothing,
                             circ::AbstractVector{Int} = Int[],
                             memory::Union{Nothing,PruneMemory} = nothing,
                             held::AbstractVector{Int} = Int[], held_logπ::Float64 = 0.0,
                             rungs = 1:size(state, 1))
    n_t, n_w, n_dim = size(state)
    moved = zeros(Int, n_t)
    mem = memory
    known = mem !== nothing && mem.seen
    rise = known ?
           [βs[t] * (_pt_finite_median(view(logL_arr, t, :)) - mem.med[t]) for t in 1:n_t] :
           fill(NaN, n_t)
    _active(tds, o) = o == 0 || (o > 0 ? tds.planet_active[o] : tds.noise_active[-o])
    _same(a, b) = a.planet_active == b.planet_active &&
                  a.noise_active == b.noise_active && a.as_active == b.as_active
    _key(a) = hash((a.planet_active, a.noise_active, a.as_active))
    _flat(x, s) = s === nothing ? x : (x + s > 0 ? log(x + s) : -Inf)
    _dims(tds) = [d for d in 1:n_dim if _active(tds, owner[d]) && !(d in held)]
    _allow(m) = _prune_allow(max(m, 1))
    # A slot's log π on the flat scale of its own active dims.
    function flatlπ(X, t, w)
        v = logπ_arr[t, w]
        @inbounds for d in 1:n_dim
            s = flat_shift[d]
            (s === nothing || !_active(td_states[t, w], owner[d])) && continue
            v += _flat(X[t, w, d], s)
        end
        return v
    end
    # The active dims `dims` of slot (t, w) of `X` on the flat scale; a circular
    # one as its offset from `ref` on the circle when given.
    flatv(X, t, w, dims, ref = nothing) =
        [(ref !== nothing && d in circ ? rem2pi(X[t, w, d] - ref[d], RoundNearest) :
          _flat(X[t, w, d], flat_shift[d])) for d in dims]
    ℓ = Vector{Float64}(undef, n_w)
    function tempered!(t, β)
        @inbounds for w in 1:n_w
            v = flatlπ(state, t, w) + β * logL_arr[t, w]
            ℓ[w] = isfinite(v) ? v : -Inf
        end
    end
    # From flat values `yd` of `dims` to x, the other coordinates from `base`.
    function tox!(xbuf, base, dims, yd)
        copyto!(xbuf, base)
        @inbounds for (j, d) in enumerate(dims)
            s = flat_shift[d]
            xbuf[d] = s === nothing ? yd[j] : exp(yd[j]) - s
        end
        return xbuf
    end
    jac(dims, yd) = sum((yd[j] for (j, d) in enumerate(dims) if flat_shift[d] !== nothing);
                        init = 0.0)
    xbuf = Vector{Float64}(undef, n_dim)
    for t in rungs
        known || break
        β = βs[t]
        tempered!(t, β)
        b = argmax(ℓ)
        isfinite(ℓ[b]) || continue
        tb = td_states[t, b]
        dims = _dims(tb)
        m = length(dims)
        m >= 1 || continue
        allow = _allow(m)
        A = [w for w in 1:n_w if ℓ[w] >= ℓ[b] - allow && _same(td_states[t, w], tb)]
        inA = falses(n_w); inA[A] .= true
        # Stranded at this pass and the last.
        cand = [w for w in 1:n_w if !inA[w] && mem.out[t, w]]
        isempty(cand) && continue
        # The best walker's active dims on the flat scale, a circular one as its
        # offset from the best walker on the circle (see `_pt_half_logdet_cov`).
        xb = state[t, b, :]
        yb = flatv(state, t, b, dims)
        Y(ws) = [(d in circ ? rem2pi(state[t, w, d] - xb[d], RoundNearest) :
                  _flat(state[t, w, d], flat_shift[d])) for w in ws, d in dims]
        cv = length(A) >= m + 2 ? _td_cov_volume(Y(A)) : nothing
        evaly(base, yd) = evalf(tox!(xbuf, base, dims, yd), tb)
        ℓat = yd -> (r = evaly(xb, yd); v = r[1] + β * r[2] + jac(dims, yd);
                     isfinite(v) ? v : -Inf)
        ℓb = ℓ[b]
        xc, lpb, llb = xb, logπ_arr[t, b], logL_arr[t, b]     # the best walker, or its top
        top = false
        if cv === nothing
            (evalf === nothing || !(rise[t] < m / 2)) && continue
            # A cost gate, not a bound (see `_pt_prune_stranded!`).
            gate = _td_half_logdet_cov(Y(findall(isfinite, ℓ)))
            gate === nothing && continue
            cg = (ℓb - held_logπ) + 0.5 * m * log(2π) + gate - tau - n_noise_toggle * log(2)
            any(w -> β * logL_arr[t, w] < cg, cand) || continue
            Yall = Y(findall(isfinite, ℓ))
            h0 = [0.1 * max(std(view(Yall, :, j)), 1e-6 * max(1.0, abs(yb[j])))
                  for j in 1:m]
            σ = _pt_axis_widths(ℓat, yb, ℓb, h0)
            σ === nothing && continue
            # From where the best walker landed to the top of its mode
            # (`_pt_climb`).
            yc, ℓc = _pt_climb(ℓat, yb, ℓb, σ)
            σc = ℓc > ℓb ? _pt_axis_widths(ℓat, yc, ℓc, h0) : nothing
            if σc !== nothing
                yb, ℓb, σ = yc, ℓc, σc
                lpb, llb = evaly(xb, yb)
                xc = copy(xbuf)
                top = true
                A = [w for w in 1:n_w
                     if ℓ[w] >= ℓb - allow && _same(td_states[t, w], tb)]
            end
            cv = (sum(log, σ), σ)
        end
        lv, s = cv
        logza = ℓb + 0.5 * m * log(2π) + lv
        cut = (logza - held_logπ) - tau - n_noise_toggle * log(2)
        # Below the cut, and not climbing fast enough to clear it by the next pass.
        S = [w for w in cand if !(β * logL_arr[t, w] >= cut) &&
             !(β * (2 * logL_arr[t, w] - mem.lL[t, w]) >= cut)]
        # The walkers the cut keeps: one followed to its own mode, in its own
        # model, per pass.
        U = [w for w in cand if β * logL_arr[t, w] >= cut]
        if !isempty(U) && evalf !== nothing && rise[t] < m / 2
            w0 = U[rand(rng, 1:length(U))]
            t0 = td_states[t, w0]
            d0 = _dims(t0)
            if !isempty(d0)
                x0 = state[t, w0, :]
                ℓat0 = yd -> (r = evalf(tox!(xbuf, x0, d0, yd), t0);
                              v = r[1] + β * r[2] + jac(d0, yd); isfinite(v) ? v : -Inf)
                same0 = [w for w in 1:n_w if _same(td_states[t, w], t0)]
                h0 = [0.1 * max(std([_flat(state[t, w, d], flat_shift[d]) for w in same0];
                                    corrected = false),
                                1e-6 * max(1.0, abs(_flat(x0[d], flat_shift[d]))))
                      for d in d0]
                mm = _pt_mode_mass(ℓat0, flatv(state, t, w0, d0), ℓ[w0], h0)
                c0 = [j for (j, d) in enumerate(d0) if d in circ]
                a0 = _allow(length(d0))
                if mm === nothing
                elseif mm.logz < logza - tau
                    # A separate mode that weighs next to nothing: the walker
                    # that climbed to it, and those inside it at both passes.
                    push!(S, w0)
                    k0 = _key(t0)
                    for w in U
                        w != w0 && _same(td_states[t, w], t0) && mem.key[t, w] == k0 &&
                            _pt_in_mode(mm, flatv(state, t, w, d0), c0, a0) &&
                            _pt_in_mode(mm, flatv(mem.x, t, w, d0), c0, a0) && push!(S, w)
                    end
                elseif _same(t0, tb) && _pt_in_mode(mm, flatv(state, t, b, d0), c0, a0) &&
                       !_pt_in_mode(mm, flatv(state, t, w0, d0), c0, a0) &&
                       !(ℓ[w0] + β * (logL_arr[t, w0] - mem.lL[t, w0]) >= ℓb - allow)
                    # A's own mode, far down whose flank it sits.
                    push!(S, w0)
                end
            end
        end
        isempty(S) && continue
        # Survivors, as in `_pt_prune_stranded!`: the upper half of A, and the top.
        anchors = isempty(A) ? Int[] : A[ℓ[A] .>= median(ℓ[A])]
        cap = length(A) + top
        if length(S) > cap
            sort!(S; by = w -> ℓ[w])
            resize!(S, cap)
        end
        yd = similar(yb)
        for w in S
            k = rand(rng, 1:(length(anchors) + top))
            a = k <= length(anchors) ? anchors[k] : 0
            base, ya, lp, ll = a > 0 ?
                (state[t, a, :], flatv(state, t, a, dims), logπ_arr[t, a],
                 logL_arr[t, a]) :
                (xc, yb, lpb, llb)
            src = a > 0 ? td_states[t, a] : tb
            lp2, ll2 = evalf === nothing ? (-Inf, -Inf) :
                       _pt_scatter!(yd, y -> evaly(base, y), ya, s, rng;
                                    ok = (lp, ll) -> β * ll >= cut)
            if isfinite(lp2) && isfinite(ll2)
                tox!(xbuf, base, dims, yd)
                lp, ll = lp2, ll2
                @inbounds for d in 1:n_dim
                    state[t, w, d] = xbuf[d]
                end
            else
                @inbounds for d in 1:n_dim
                    state[t, w, d] = base[d]
                end
            end
            logπ_arr[t, w] = lp
            logL_arr[t, w] = ll
            dst = td_states[t, w]
            dst.n_planets_active = src.n_planets_active
            copyto!(dst.planet_active, src.planet_active)
            copyto!(dst.noise_active, src.noise_active)
            copyto!(dst.as_active, src.as_active)
        end
        moved[t] = length(S)
    end
    if mem !== nothing
        out = fill(false, n_t, n_w)
        key = zeros(UInt, n_t, n_w)
        for t in 1:n_t
            for w in 1:n_w
                key[t, w] = _key(td_states[t, w])
            end
            tempered!(t, βs[t])
            b = argmax(ℓ)
            isfinite(ℓ[b]) || continue
            tb = td_states[t, b]
            allow = _allow(length(_dims(tb)))
            for w in 1:n_w
                out[t, w] = !(ℓ[w] >= ℓ[b] - allow && _same(td_states[t, w], tb))
            end
        end
        _prune_record!(mem, state, logL_arr, out; key)
    end
    return moved
end

# ½ log det of the covariance of the rows of `Y`, and the conditional widths
# 1/√(Σ⁻¹)_jj; `nothing` if singular.
function _td_cov_volume(Y::AbstractMatrix{Float64})
    all(isfinite, Y) || return nothing
    C = cholesky(Symmetric(cov(Y; dims = 1)); check = false)
    issuccess(C) || return nothing
    return (0.5 * logdet(C), 1 ./ sqrt.(diag(inv(C))))
end

# The ½ log det alone.
function _td_half_logdet_cov(Y::AbstractMatrix{Float64})
    r = _td_cov_volume(Y)
    return r === nothing ? nothing : r[1]
end

"""
    sample_transdim_pt_emcee(target, data; td, kwargs...) -> TransDimPTemceeResult

Trans-dim parallel-tempered ensemble sampler with MoMS variable
selection on planet count.

# Required
- `target::NereusTarget`
- `data::Data`
- `td::TransDimConfig` — trans-dim configuration. Must have at least one
  of `planets = true` or `noise = true`; both together is the usual case
  (joint planet-count and noise-model selection).

# Trans-dim kwargs
- `inclusion_prior::Float64 = 0.5` — Bernoulli prior P(γ_k = 1).
- `moms_init_scale::Float64 = 1.0` — initial scale multiplier for the
  MoMS Gaussian RW proposal in active-component dimensions.
- `likelihood_off::Bool = false` — a check of the sampler, not a fit: every
  likelihood evaluation returns 0 (or -Inf where the state cannot be scored),
  while every move, the β ladder and its gates run as in a fit. The cold chain
  must then sample the prior, so its planet-set and noise-state occupancies and
  every active slot's marginals are known exactly. Unlike a ladder at β = 0, the
  data-informed births (gated on β > 0.3) and every cold-side move are
  exercised. `test/test_transdim_likelihood_off.jl` runs it.
- Planet births and deaths use `td.birth_strategies` with `td.birth_weights`:
  `InformedBirth` uses only the RV residual Lomb–Scargle periodogram, even
  with photometry present. `JointInformedBirth` combines RV and photometric
  BLS peaks and runs only when explicitly configured.
  `PriorBirth` draws from the prior and `MoMSBirth` is the native MoMS Gaussian
  RW (`DonorBirth` needs a population and is refused). Each strategy's birth
  pairs with its own death, and the strategy is drawn with the same weights for
  both, so each pair keeps detailed balance. Informed births run only at
  β > 0.3 (below); on hotter rungs their weight goes to the other strategies,
  or to MoMS if there are none. The default is equal shares of `PriorBirth`
  and RV-only `InformedBirth`. If both informed types are configured, their
  informed share is split according to their relative weights.
  `PosteriorInformedBirth(params, draws)` adds a fixed-k posterior Gaussian
  mixture, available at all temperatures. When present, the Hastings ratio
  evaluates the full configured proposal mixture in both directions.
  Selected attempts are streamed to CSV and returned as a file-backed
  `transdim_moves` vector; `transdim_bsm` estimates adjacent-model ln B with
  batch uncertainty. See `move_log` below.
- `informed_context = nothing` — opt-in fixed birth context: `:reference`
  builds residual peaks once from a separate MAP fit of the first
  `td.max_kplanet-1` planet slots before initializing walkers;
  `(reference=path,)` supplies a JSON `{"k": k, "map": {name: value}}` point;
  `(periods=[...],)` supplies equal-weight period centres in days. Fixed
  contexts are checkpointed, never refreshed, and returned in
  `result.informed_context`. `nothing` / `:burnin` preserves the legacy path.
- `informed_birth_fraction::Union{Nothing,Real} = nothing` — overrides the
  informed share of `td.birth_weights` (the rest then goes to the config's
  other strategies, or to MoMS). `nothing` keeps the config's weights.
  Relative weights within the informed and blind families are preserved.
  When enabling informed births on a config with no informed strategy, the
  override uses RV-only `InformedBirth`.

With `offset_shift::Bool = true`, each planet birth subtracts the newborn's
RV signal averaged with weights `1/rv_err^2` from every sampled RV offset;
death adds the killed planet's mean back. Shared offsets use all epochs in
their group, and frozen or marginalised offsets are untouched. This preserves
each offset group's weighted mean RV. Period jumps add the old planet's mean
and subtract the new one's. The shift depends only on the planet
and data and has unit Jacobian, so the Hastings ratio is unchanged; acceptance
scores the shifted posterior, including the offset priors. Set
`transdim.offset_shift` to `false` in a runner job to disable it.

# PT / ensemble kwargs (same as `sample_pt_emcee`)
- `n_temps::Int = 16` — was 5, for the reason `sample_pt_emcee` gives. On the
  12.3 d target with informed births, 5 temps left 47% of the cold rung in the
  0-planet model; 16 left 13% at the old budget and none at the new one.
- `n_walkers::Int = 100`
- `n_steps::Int = 3000`
- `convergence_stop::Bool = false` — end production once the same fit-health
  convergence screen as `sample_pt_emcee` passes for `n_converged_checks`
  diagnostics, no earlier than `min_steps`. Every reporting parameter is
  assessed, including noise parameters, γ, jitters and offsets. Slots are
  period-ordered; planet and noise parameters use their active draws only,
  and components active in under 5% of retained draws are not assessed.
  Uses the final flat-chain layout, circular reporting windows and optional
  burn-in trim, including all restored checkpoint draws. R-hat must be ≤
  min(1.05, `rhat_threshold`) and bulk ESS ≥ max(200, `tail_ess_threshold`).
  The final science-convergence and planet-count occupancy checks must also
  pass. `run_job` uses those same limits in fit health. The historical keyword name
  `tail_ess_threshold` remains accepted; the live science readout still shows
  tail ESS. `science_params` selects that readout, not the stop verdict.
  On a ladder reaching β = 0 the gate also waits for the tempered evidence
  halves to agree within `TEMPERED_SETTLE_TOL`, as in `sample_pt_emcee`.
- `rhat_threshold::Real = 1.01`, `tail_ess_threshold::Real = 1000`,
  `n_converged_checks::Int = 3`, `min_steps::Int = 0`, `diag_every::Int = 0`
  (steps between diagnostics; default `max(200, n_steps ÷ 40)`) -- the same
  settings, with the same meaning, as in `sample_pt_emcee`. The diagnostic also
  drives the live `Rhat` mean/worst and `ESS` mean-bulk/min-tail readout of the
  progress bar, whether or not the gate is on.
- `max_seconds::Real = Inf`, `max_evals::Real = Inf`, `stop_file = nothing` --
  as in `sample_pt_emcee`: end production gracefully on a wall-clock limit, an
  evaluation limit, or the appearance of a file (looked for about every 5 s);
  an error if that happens before the end of burn-in. An `InterruptException`
  after burn-in ends production the same way (`stop.stopped == "interrupted"`).
- `n_burnin::Int = 2000` — was 2000/1000, see `sample_pt_emcee`.
- `prune_stranded::Bool = true` — as in `sample_pt_emcee`, in the joint
  (model, parameter) space: during burn-in a walker stranded at two passes
  running, in a region of negligible total mass, in a separate mode that
  carries next to none, or far down the mode's own flank, is drawn about a
  mode walker's parameters and takes its model. See `_td_prune_stranded!`.
- `extend_burnin::Bool = false`, `max_burnin = nothing` -- opt-in, as in
  `sample_pt_emcee`: while the β = 1 rung is still split at `n_burnin` (the
  pruning's own pass at that rung, models included, would move one of its
  walkers), burn-in runs on in 50-step pruning passes, up to `max_burnin`
  (default `n_burnin + (n_steps - n_burnin) ÷ 2`), and recording starts after
  the first check that finds the rung in one mode; at the cap it records anyway
  and warns with the split. `n_steps` stays the total; `result.n_burnin_used`
  says where recording started. The MoMS scale adaptation, the burn-in-only
  multi-try births and the ladder adaptation stay keyed to `n_burnin`. See
  src/samplers/burnin_extend.jl.
- `trim_burnin::Bool = false` -- opt-in, as in `sample_pt_emcee`: drop the
  recorded steps during which β = 1 walkers were still settling into the main
  mode, from the draws and from the tempered evidence; the test runs on every
  run and only warns when the option is off. Log densities of different models
  are never compared: a model with fewer planets sits lower in ln p and still
  carries mass through the Occam factor. Each model (the pattern of active
  planet slots and noise models) has its own band, from its free dimension and
  the best walker's median in that model over the last tenth of the run, and
  each draw is held against the band of the model it is in. A walker settles
  until its first entry into any model's band; a birth after that into
  another model's tail is a draw from that tail and sets no cut. Draws in a
  model absent from the last tenth flag nothing.
  `result.n_trimmed` and `result.burnin_trim` say what it found and did. See
  src/samplers/burnin_trim.jl.
- `betas::Union{Nothing,Vector{Float64}} = nothing`
- `swap_min::Real = 0.05` — `log_evidence` is the tempered value (H+), which
  includes the hottest-rung head; every adjacent pair should have swapped
  at least this often. Lower acceptance is flagged in the evidence diagnostics.
  Positive `beta_min` is supported without another rung.
  The posterior model probabilities (`n_planets`) do not depend on it.
- `beta_min::Real = 1e-4` — hottest inverse-temperature. The default ladder is
  geometric across `[beta_min, 1]` (`β_i = beta_min^(i/(n_temps-1))`), so adding
  temps DENSIFIES the cold end (closing the cold-rung swap gap) rather than
  pushing T_max ever hotter. Ignored when `betas` is supplied.
- `adapt_ladder::Bool = true` — equalise swap acceptance across the ladder
  during burn-in, holding β₁ = 1 and β_end = `beta_min` fixed and stopping at
  `n_burnin`, so the recorded chain and the evidence both run on one frozen
  ladder. Every `ladder_adapt_window` steps the acceptances counted over the
  window move the rungs. `ladder_adapt_method = :barrier` (default since
  2026-11-29) puts them at equal steps of the cumulative swap rejection (Syed+
  2022); `:vousden` is the Vousden+ 2016 update with gain
  `ladder_adapt_K / (t / window + ladder_adapt_ν0)`, which cannot move rungs
  inside a run of pairs that all swap at ≈ 0: on the WASP-18 b noise menu the
  five coldest pairs swapped at 0.000 while every rung stayed within 0.3% of
  the geometric start. If a pair still swaps below 0.2 at the end of burn-in,
  a warning gives the number of rungs the measured barrier needs, or, when the
  barrier sits in one gap or in a crowded run of starved pairs, says it is a
  phase transition at β ≈ β_x (a jump in log L between states, such as a joint
  transit fit losing the transit on the hot rungs) that more rungs will not
  bridge, and to raise `beta_min` above β_x when no evidence is needed. On by default since 2026-09-23; `sample_pt_hmc` has
  defaulted it on all along. The static geometric ladder misallocates itself
  badly on a needle-like RV likelihood: measured on the easy 12.3 d target at
  n_temps = 16, beta_min = 1e-4, swap acceptance was 0.138 across
  β = 1 ↔ 0.541 and 0.69–0.88 across all fourteen hotter gaps — every rung's
  resolution spent where the tempered posterior is already the prior, and none
  where the cold chain needs it. That starved gap is TRANS-DIM specific:
  planet occupancy at the cold rung falls from 77% at β = 1 to 3.7% at
  β = 0.541, so a swap across it usually trades a one-planet state for a
  no-planet one. `sample_pt_emcee` keeps the static ladder — on the same
  target its worst gap accepts at 0.155, so it has nothing to equalise, and
  flipping the default there measured as noise (mean min-ESS ratio 1.04 over
  12 paired seeds, 12/12 passing either way).

  Starving β = 1 of swaps is what left the cold ensemble unable to traverse
  the (Mo, ω) degeneracy, which the linear stretch cannot cross on its own:
  λ = Mo + ω is pinned to circ sd 0.056 rad while Mo and ω each span 0.66, so
  the ridge is a helix in (Mo, sesinw, secosw) and a stretch chord leaves it.
  In a failing run each walker froze on its own arc (between-walker circ sd
  0.52 against within-walker 0.39) while λ mixed exactly as well as in a
  passing one (0.039 against 0.040).

  Measured over 32 runs of the trans-dim default fit — 16 seeds on arm64
  and the same 16 on x86_64: min ESS went from a 248–7,800
  spread with 3 of 14 seeds failing to a 12,900–31,100 band with none
  failing, worst R-hat 1.008 against the 1.1 gate. The 25x spread in min ESS
  -- the tell that some realisations fell into a badly mixing state for the
  whole run -- is now 2.4x, and the new floor sits above the old ceiling.
- `stretch_a::Float64 = 2.0`
- `de_move::Real = DE_MOVE_DEFAULT` — as in `sample_pt_emcee`: per walker and
  step, the probability of a differential-evolution move in place of the
  stretch move (src/samplers/de_move.jl). It moves the coordinates the stretch
  moves -- the walker's active ones, on the same scales, with the same
  Jacobian -- and leaves parked and held ones where they are. `0` is the
  stretch-only kernel, and draws exactly what it did.
- `period_jump_prob::Real = 0.1`: probability per walker, step and eligible
  active planet slot of a within-model period jump; 0 disables it. Uses the
  informed residual-periodogram and harmonic kernels of `sample_pt_emcee`,
  over each slot's own period prior, with tempered Metropolis-Hastings
  acceptance. Inactive slots never jump. Each slot's setup is refreshed from
  the best cold walker with that slot active (highest log prior plus log
  likelihood), on the fixed-k burn-in schedule, then held fixed for sampling.
  A slot with no active cold walker skips that refresh. With `offset_shift`,
  sampled RV offsets shift by the old planet's weighted mean signal minus
  the new one's. Counts by temperature and slot are in `period_jump_proposed`
  and `period_jump_accepted`, and in the progress and final report.
- `noise_state_swap::Bool = true`, `noise_state_min_draws::Int = 200`,
  `noise_state_inflate::Real = 1.0`, `noise_state_share::Real = 0.8`,
  `noise_state_tries::Int = 4`, `noise_state_seed_steps::Int = 2000` — state
  proposals for the exclusion-group swap
  (src/transdim/proposals/state_proposals.jl). A share `noise_state_share` of the
  swaps propose the incoming member's whole state (its own parameters and the
  shared jitters/offsets of its instruments) from a normal fitted to that
  member's β = 1 draws (needs `noise_state_min_draws` of them; otherwise seeded
  from a fixed-member ensemble run at β = 1, continued for `noise_state_seed_steps`
  steps at each refit and started about the top of the member's conditional
  posterior, climbed to from the stale move's informed draws), refitted at 1/2, 3/4 and the end of
  burn-in and fixed after it; `noise_state_tries` such Metropolis-Hastings steps
  per attempt. The rest use `propose_noise_swap`, which redraws only the
  incoming member's own parameters. Per-move counts: `result.noise_swaps`.
- `seed::Int = 1`
- `thin::Int = 1`
- `show_progress::Bool = true`
- `lambda_slide::Real = 0.0` — tempered probability, per walker, planet and
  step, of attempting the (Mo, ω) → (Mo + δ, ω − δ) slide along the
  mean-longitude ridge (src/samplers/lambda_slide.jl). **Off by default**, and
  the measurement is why. At low e the data pin λ = Mo + ω, not either angle:
  on the easy 12.3 d target, circular sd 0.056 rad for λ against 0.66 for each
  of Mo and ω (measured under `time = :Mo`; the default transit phase φ_c is
  π/2 − λ at low e, so it has no such ridge and no planet is offered the
  move). Under (:Mo, :sesinw) that ridge is a helix in the sampler's
  coordinates, so the LINEAR stretch can only cut chords across it and walkers
  freeze on their own arc (between-walker circular sd 0.52 against
  within-walker 0.39 in a failing run, while λ mixed as well as in a passing
  one). The move fixes exactly that — with it on, Mo becomes the BEST-mixing
  parameter of the fit rather than the worst.
  
  It is off anyway because at the ENSEMBLE level it trades median throughput
  for tail risk, and the tail is what this sampler's failure mode is made of.
  Over 16 seeds of the default trans-dim fit on x86_64, against the same 16
  without it: nine seeds improved 10–26 %, five collapsed (min ESS 1,056,
  3,116, 3,969, 7,525, 9,432 against a floor of 13,859 without it), min ESS
  spread went from 2.1x to 30x, and worst R-hat went from 1.008 to 1.091
  against the 1.1 gate. Every seed still passed, but the margin is most of what
  was spent. Turn it on for a target where the (Mo, ω) ridge is the binding
  constraint and you are watching the diagnostics; leave it off otherwise.
- `node_flip::Real = 0.1` — as in `sample_pt_emcee`: the tempered
  (Ω, ω) → (Ω + π, ω + π) move for astrometry-only planets, proposed only to
  walkers in which the planet is active and astrometrically coupled.
- `burnin_hold = nothing`, `burnin_hold_frac::Real = 0.5` — as in
  `sample_pt_emcee`: every IAD jitter `sigma_iad_<instrument>` held at 0 for
  at least the first half of burn-in, until the β = 1 rung stops climbing, then
  drawn from its prior walker by walker. Only a
  parameter every model has can be held; not a planet or noise-model slot, or
  one the node flip, λ slide or period jump moves (including shifted RV offsets).
- `checkpoint=nothing` — path of a state file. The sampler writes its whole
  state there (every rung's walkers and their models, the ladder, every RNG
  stream, the MoMS proposal scales and off-values, the counters, the ladder
  history, the evidence accumulators, the informed-birth caches and the kept
  draws) at the end of the run and every `checkpoint_interval` seconds during
  it, replacing the file atomically. `run_job` sets it to
  `transdim_pt_emcee_state.jls` in `output_dir` unless the job gives one.
- `checkpoint_interval::Real=900` — seconds between checkpoints during the run.
- `move_log="cold"` — record planet birth/death attempts only at beta exactly
  1 (enough for `transdim_bsm`). `"all"` opts into every temperature and
  `"none"` disables the log. Rows append in complete-step blocks, with at most
  `n_temps*n_walkers_eff*(n_birth_tries+1)` buffered rows, independent of run
  length. No move rows enter new checkpoints. With a checkpoint the raw CSV
  is `<checkpoint>.moves.csv`; keep the two files together for resume. Without
  one, the result owns a temporary CSV for the Julia session. The returned
  vector streams from disk; `collect(result.transdim_moves)` explicitly loads
  it. `save_transdim_moves` streams an atomic export with final burn-in flags.
- `resume::Bool=false` — continue from `checkpoint` instead of initialising:
  a run that was killed, or a finished one that needs more steps. `n_steps` is
  the new TOTAL, counted from the start of the original run; the draws already
  kept stay, and the new ones are appended. The continuation is bit-identical to
  an uninterrupted run of `n_steps`. Refused, with the differences listed, if
  the checkpoint came from different data, priors, parameters, walkers, rungs,
  burn-in, thinning, seed, trans-dim configuration or move settings.
  `extend_burnin` and `max_burnin` are not fingerprinted; a resume during an
  extension continues it, as in `sample_pt_emcee`.
  Move CSV rows beyond the saved byte boundary are discarded before continuing;
  keep the original `move_log` mode or choose `"none"` to recover chains without
  the log. Old checkpoints containing move histories migrate them to CSV.
  With `n_steps` equal to the saved step, outputs are rebuilt without sampling.

# Notes
- Within-step ordering: stretch/DE on continuous params → period jump → MoMS planet
  move per (walker, temp) → swap between temperatures. The MoMS move
  fires with probability `td.transdim_fraction` per (walker, temp)
  per step.
- Tempered M-H: the MoMS acceptance uses `β · (log_L_new − log_L_old)`
  so hot chains explore more freely between models.
- Full-circle angles are re-charted at steps `n_burnin ÷ 2` and `n_burnin`,
  and every 50 steps through 3/4 of burn-in with the pruning: the seam moves to
  the emptiest arc of the cold rung's active-slot draws (see src/circular.jl),
  which moves `target.params.layout` and `target.transform` in place.
  Same-mode planet slots share one window per angle, unified at the start when
  an earlier fit on the same target left them apart.
"""
# Sorted interchangeable planets live on a physical quotient: the proposal
# cannot depend on which redundant activation mask carries that physical set.
# MoMS medians/scales are estimated independently per slot, so explicitly tie
# their values within each group. Keep separate vectors (no aliasing across
# adaptation or circular re-charting).
function _td_match_moms_groups!(strategy::MoMSBirth, params::Params)
    groups = birth_group_keys(params)
    for k in eachindex(groups)
        rep = findfirst(==(groups[k]), groups)
        rep == k && continue
        strategy.off_values[k] .= strategy.off_values[rep]
        strategy.scales[k] .= strategy.scales[rep]
    end
    return strategy
end

# The planet-birth mixture of `td`: (blind strategies, their normalised
# weights, informed share, informed strategies, their normalised weights).
# Keep the configured informed instances: only JointInformedBirth uses BLS.
# MoMSBirth stands for the sampler's own MoMS strategy, so it is kept as the
# type. `frac` overrides the total informed share, not the conditional mix.
function _td_birth_mix(td, frac)
    blind = Any[]; w = Float64[]
    informed = BirthStrategy[]; iw = Float64[]
    for (s, wi) in zip(td.birth_strategies, td.birth_weights)
        isfinite(wi) && wi >= 0 || throw(ArgumentError(
            "transdim_pt_emcee: birth weights must be finite and nonnegative"))
        if s isa Union{InformedBirth, JointInformedBirth}
            wi > 0 && (push!(informed, s); push!(iw, wi))
        elseif s isa Union{PriorBirth, MoMSBirth, PosteriorInformedBirth}
            if wi > 0
                push!(blind, s isa MoMSBirth ? MoMSBirth : s); push!(w, wi)
            end
        else
            throw(ArgumentError("transdim_pt_emcee: birth strategy " *
                "$(typeof(s)) is not supported (PriorBirth, MoMSBirth, " *
                "InformedBirth, JointInformedBirth, PosteriorInformedBirth)"))
        end
    end
    winf = sum(iw; init = 0.0)
    tot = winf + sum(w; init = 0.0)
    f = frac === nothing ? (tot > 0 ? winf / tot : 0.0) : Float64(frac)
    0.0 <= f <= 1.0 || throw(ArgumentError("informed_birth_fraction must be in [0, 1]; got $f"))
    w = isempty(w) ? w : w ./ sum(w)
    # The kwarg may enable informed proposals on a blind-only config.
    if isempty(informed)
        push!(informed, InformedBirth()); push!(iw, 1.0)
    else
        iw ./= winf
    end
    return (blind, w, f, informed, iw)
end

# Conditional informed-family draw, shared by the birth and death kernels.
function _pick_informed_birth(informed, w, rng)
    i = length(informed) == 1 ? 1 :
        something(findfirst(>=(rand(rng)), cumsum(w)), length(w))
    return informed[i]
end

# One blind strategy by weight; MoMS (the sampler's `moms`) when the config
# lists none, or when it lists MoMSBirth.
function _pick_blind_birth(blind, w, moms, rng)
    isempty(blind) && return moms
    s = blind[length(blind) == 1 ? 1 : something(findfirst(>=(rand(rng)), cumsum(w)), length(w))]
    return s === MoMSBirth ? moms : s
end

# `likelihood_off`: a scored state counts 0; an unscorable one stays -Inf.
_ll_off(ll::Real) = isfinite(ll) ? 0.0 : Float64(ll)

@checkpoint_signals function sample_transdim_pt_emcee(
    target::NereusTarget,
    data::Data;
    td::TransDimConfig,
    inclusion_prior::Real = 0.5,
    moms_init_scale::Real = 1.0,
    informed_birth_fraction::Union{Nothing,Real} = nothing,
    informed_context = nothing,
    offset_shift::Bool = true,
    likelihood_off::Bool = false,
    target_birth_accept::Real = 0.234,
    n_birth_refine::Int = 0,
    n_birth_tries::Int = 1,
    # Transit-informed starts (src/samplers/transit_init.jl), as in pt_emcee.
    transit_init::Bool = false,
    # Annealed noise birth. 1 = the ordinary single-draw birth (default, so
    # behaviour is unchanged unless asked for); >1 bridges through that many
    # stages, relaxing the newborn `n_noise_relax` steps at each.
    n_noise_bridge::Int = 1,
    n_noise_relax::Int = 2,
    n_temps::Int = 16,
    n_walkers::Int = 100,
    n_steps::Int = 3000,
    n_burnin::Int = 2000,
    betas::Union{Nothing,AbstractVector} = nothing,
    beta_min::Real = 1e-4,
    swap_min::Real = 0.05,
    stretch_a::Real = 2.0,
    de_move::Real = DE_MOVE_DEFAULT,
    period_jump_prob::Real = 0.1,
    seed::Int = 1,
    thin::Int = 1,
    show_progress::Bool = true,
    noise_swap::Bool = true,
    noise_swap_rate::Real = 0.5,
    noise_state_posterior = td.noise_state_posterior,
    noise_state_posterior_weight::Real = td.noise_state_posterior_weight,
    noise_state_swap::Bool = true,
    noise_state_min_draws::Int = 200,
    noise_state_inflate::Real = 1.0,
    noise_state_share::Real = 0.8,
    noise_state_tries::Int = 4,
    noise_state_seed_steps::Int = 2000,
    adapt_ladder::Bool = true,
    ladder_adapt_window::Int = 50,
    ladder_adapt_ν0::Real = 10.0,
    ladder_adapt_K::Real = 1.0,
    ladder_adapt_method::Symbol = :barrier,
    untemper_transit::Bool = false,
    prune_stranded::Bool = true,
    extend_burnin::Bool = false,
    max_burnin::Union{Nothing,Real} = nothing,
    trim_burnin::Bool = false,
    node_flip::Real = 0.1,
    lambda_slide::Real = 0.0,
    lambda_slide_sigma::Real = 0.6,
    burnin_hold = nothing,
    burnin_hold_frac::Real = 0.5,
    checkpoint::Union{Nothing,AbstractString,Symbol} = nothing,
    checkpoint_interval::Real = 900.0,
    move_log::Union{AbstractString,Symbol} = "cold",
    resume::Bool = false,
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
    _state_observer = nothing,
)
    _check_burnin("transdim_pt_emcee", n_steps, n_burnin; thin, checkpoint)
    # The trans-dimensional prior skips inactive planets slot by slot, which the
    # photo-eccentric reparametrization (src/density.jl) does not decompose
    # into: this sampler runs the same model in ρ★ and (e, ω).
    target = without_density_reparam(target)
    ck_path = checkpoint === nothing ? nothing : String(checkpoint)
    resume && ck_path === nothing && throw(ArgumentError(
        "resume = true needs `checkpoint`, the state file to continue from"))
    # JSON may deliver floats-as-Int and arrays-as-JSON3.Array; normalize.
    node_flip               = Float64(node_flip)
    0 <= node_flip <= 1 || throw(ArgumentError(
        "node_flip is a probability; got $node_flip"))
    lambda_slide            = Float64(lambda_slide)
    0 <= lambda_slide <= 1 || throw(ArgumentError(
        "lambda_slide is a probability; got $lambda_slide"))
    lambda_slide_sigma      = Float64(lambda_slide_sigma)
    lambda_slide_sigma > 0 || throw(ArgumentError(
        "lambda_slide_sigma must be positive; got $lambda_slide_sigma"))
    inclusion_prior         = Float64(inclusion_prior)
    moms_init_scale         = Float64(moms_init_scale)
    # Birth strategies from the config: the informed share and the blind
    # strategies with their weights (`_td_birth_mix`).
    blind_births, blind_w, informed_birth_fraction, informed_births, informed_w =
        _td_birth_mix(td, informed_birth_fraction)
    context_spec = _informed_context_spec(informed_context)
    target_birth_accept     = Float64(target_birth_accept)
    stretch_a               = Float64(stretch_a)
    p_de                    = _de_check(de_move)
    p_pj                    = _period_jump_check(period_jump_prob)
    ladder_adapt_ν0         = Float64(ladder_adapt_ν0)
    ladder_adapt_K          = Float64(ladder_adapt_K)
    ladder_adapt_method in _LADDER_ADAPT_METHODS || throw(ArgumentError(
        "transdim_pt_emcee: ladder_adapt_method must be one of $(_LADDER_ADAPT_METHODS)"))

    # UNTEMPERED TRANSIT — legitimate ONLY when the transit likelihood is
    # INVARIANT across the models being selected among. The noise menu is all
    # RV-side (ErrorScale / CeleriteRotation / AD / ActivityGP), so L_transit is
    # literally the same function for every member ⇒ it may live in the reference,
    # and Z_ref cancels exactly in every noise-model Bayes factor. Trans-dim
    # PLANETS change the transit model, so the same move would judge every newborn
    # against full-strength photometry at EVERY rung (births die everywhere) and
    # Z_ref would no longer cancel. Same invariance condition governs both.
    let has_phot = !isempty(data.t_phot)
        if untemper_transit
            (td.planets && has_phot) && throw(ArgumentError(
                "untemper_transit=true is invalid with trans-dim planets + photometry: " *
                "L_transit is not invariant across planet counts, so births are judged " *
                "against full-strength photometry at every temperature and die, and " *
                "Z_ref no longer cancels. Use RV-only trans-dim for planet search."))
            has_phot || @warn "untemper_transit=true but no photometry present — no effect."
            has_phot && @info "untemper_transit: transit likelihood held in the UNTEMPERED " *
                "reference, π_β ∝ prior·L_transit·L_RV^β. Transit is at full strength in " *
                "every rung; β=1 remains the exact joint posterior (nothing frozen or " *
                "pre-fit). NOTE: TI/SS/H+ now return logZ RELATIVE to the " *
                "transit-conditioned reference — cancels exactly in noise-model Bayes " *
                "factors; add the transit-only evidence for absolute logZ."
        end
    end
    betas = betas === nothing ? nothing : collect(Float64, betas)
    (td.planets || td.noise) || throw(ArgumentError(
        "sample_transdim_pt_emcee requires td.planets or td.noise = true"))
    0 < inclusion_prior < 1 || throw(ArgumentError(
        "inclusion_prior must be in (0, 1)"))

    params  = target.params
    layout  = params.layout
    n_dim   = length(layout.unfrozen_idx)
    unfrozen_idx = layout.unfrozen_idx
    max_k   = td.max_kplanet
    pj_plan = if p_pj > 0
        all_pj = period_jump_plan(params, data)
        keep = findall(k -> k <= max_k, all_pj.planets)
        isempty(keep) ? nothing : PeriodJumpPlan(all_pj.planets[keep],
            all_pj.slots[keep], all_pj.dims[keep], all_pj.setups[keep])
    else
        nothing
    end
    td_debug = get(ENV, "TD_DEBUG_BIRTHS", "0") == "1"
    td_debug && empty!(_TD_DEBUG_EVENTS)

    # Jitter slots, refined JOINTLY with a freshly-birthed planet. At Np the
    # jitter inflates to absorb the unmodelled planet's dips, so the planet's
    # conditional gain at FIXED jitter is capped far below its true ΔlogL
    # (measured on WASP-47 e: +47 ceiling vs +210 true → births too weak to
    # lock). Multiplicative RWM (jitter is log-scale) with the Hastings
    # log-ratio correction in the refinement acceptance.
    jitter_refine_idx = Int[j for j in eachindex(layout.unfrozen_names) if
                             occursin("jitter", String(layout.unfrozen_names[j]))]

    # Goodman-Weare: each half needs ≥ n_dim+1 walkers
    # One assignment: the half-step closures capture it, and a variable
    # assigned twice is boxed there, so every walker's partner range was
    # typed Any.
    n_walkers_eff = let nw = max(n_walkers, 2 * n_dim + 2)
        nw + isodd(nw)
    end

    # Geometric ladder DENSIFIED at fixed β_min: β_i = β_min^(i/(N-1)), spanning
    # [β_min, 1]. Adding temps closes the cold-end gap (raises cold swap acceptance)
    # instead of pushing T_max to ever-hotter, wasted rungs — which is what a
    # FIXED per-rung ratio (e.g. (1/√5)^i) does (β_min = (1/√5)^(N-1) shrinks with N,
    # so the extra rungs land at β≈0 while the cold spacing 1→0.447→0.2 never changes).
    beta_min = Float64(beta_min)
    βs = if betas !== nothing
        copy(betas)
    elseif n_temps <= 1
        Float64[1.0]
    else
        Float64[beta_min^(i / (n_temps - 1)) for i in 0:(n_temps - 1)]
    end
    length(βs) == n_temps || throw(ArgumentError(
        "Provided `betas` has length $(length(βs)), expected $n_temps"))

    0 <= noise_state_posterior_weight <= 1 || throw(ArgumentError(
        "noise_state_posterior_weight must be in [0, 1]"))
    posterior_noise = _fit_noise_state_posteriors(params,td,noise_state_posterior)
    posterior_noise_on = noise_state_posterior !== nothing && noise_state_posterior_weight > 0
    initial_noise = _noise_initial_members(td,params.config.noise_models)

    # --- Checkpoint / resume (src/checkpoint.jl) ------------------------
    # As in sample_pt_emcee: the fingerprint takes the ladder as built, before
    # any adaptation, and the trans-dim configuration by the positions of its
    # noise models in the target's menu. On resume the saved state replaces
    # initialisation below and is put back just before the main loop, which
    # then carries on from step `step0 + 1`.
    menu_pos(nm) = something(findfirst(==(nm), params.config.noise_models), 0)
    hold = _burnin_hold(params, burnin_hold, burnin_hold_frac, n_burnin;
                        sampler = "transdim_pt_emcee")
    ck_fp = run_fingerprint(params, data; n_temps, n_walkers = n_walkers_eff,
        n_burnin, thin, seed, stretch_a, ladder = copy(βs), adapt_ladder,
        ladder_adapt_window, ladder_adapt_ν0, ladder_adapt_K,
        ladder_adapt_method = String(ladder_adapt_method), untemper_transit,
        prune_stranded, node_flip, lambda_slide, lambda_slide_sigma,
        td = (planets = td.planets, noise = td.noise, max_kplanet = td.max_kplanet,
              toggleable = Int[menu_pos(nm) for nm in td.toggleable],
              exclusion = [Int[menu_pos(nm) for nm in g]
                           for g in td.noise_exclusion_groups],
              transdim_fraction = td.transdim_fraction),
        planet_balance_version = 1,
        inclusion_prior, moms_init_scale, informed_birth_fraction, offset_shift,
        birth_mix = (blind = string.(blind_births), blind_weights = blind_w,
                     informed = content_hash(informed_births),
                     informed_weights = informed_w),
        target_birth_accept, n_birth_refine, n_birth_tries, n_noise_bridge,
        n_noise_relax, noise_swap, noise_swap_rate = Float64(noise_swap_rate),
        ((noise_state_swap && noise_swap && td.noise && !isempty(td.noise_exclusion_groups)) ?
            (; noise_state_swap, noise_state_min_draws,
               noise_state_inflate = Float64(noise_state_inflate),
               noise_state_share = Float64(noise_state_share), noise_state_tries,
               noise_state_seed_steps) : (;))...,
        _burnin_hold_fp(hold, params)..., _de_fp(p_de)..., _period_jump_fp(p_pj)...,
        (context_spec === nothing ? (;) : (; informed_context = content_hash(context_spec)))...,
        (td.noise_init_state === nothing ? (;) : (;noise_init_state=td.noise_init_state))...,
        (noise_state_posterior === nothing ? (;) :
            (;noise_state_posterior=content_hash(posterior_noise),
              noise_state_posterior_weight=Float64(noise_state_posterior_weight)))...,
        (likelihood_off ? (; likelihood_off) : (;))...)
    ck = resume ? read_checkpoint(ck_path, "transdim_pt_emcee", ck_fp;
        cold_capacity = _pt_cold_capacity(n_steps, n_burnin, thin, n_walkers_eff)) : nothing
    posterior_noise_on && _prepare_noise_state_posteriors!(posterior_noise,td)
    fixed_birth_context = ck === nothing ?
        _build_fixed_informed_context(target, data, context_spec; seed, max_kplanet=max_k,
            joint = any(s -> s isa JointInformedBirth, informed_births)) : nothing
    step0 = ck === nothing ? 0 : ck.step::Int
    step0 <= n_steps || throw(ArgumentError(
        "the checkpoint is at step $step0; n_steps = $n_steps would end before it"))

    # --- Per-slot mutable state -----------------------------------------
    # Buffers are keyed by CHUNK, never by `Threads.threadid()`: the id spans
    # every threadpool while `Threads.nthreads()` counts only the default one,
    # so `thread_theta[threadid()]` overran this vector on stock Julia >= 1.12
    # (see src/threading.jl).
    n_slots = _nthread_chunks()
    n_noise_slots_init = length(params.config.noise_models)
    thread_theta  = [Theta{Float64}(params;
                       td = TransDimState(; max_planets = max_k,
                                            n_noise = n_noise_slots_init))
                       for _ in 1:n_slots]
    # Per-slot PTWorkspace → ws-aware likelihood: reuses preallocated buffers
    # (no per-call Vector allocs → no GC thrash over the millions of ensemble-PT
    # evals) + the per-planet flux cache + total phot-ll cache. Same proven path
    # as PT/rjmcmc/nested; one ws per chunk slot, indexed by the chunk number
    # (:static maps slots 1:1 onto Julia's own static chunking of the range).
    thread_ws = [PTWorkspace(params, max_k, n_noise_slots_init;
                             n_obs = length(data.t_rv), n_phot = length(data.t_phot))
                 for _ in 1:n_slots]
    thread_proposal = [Vector{Float64}(undef, n_dim) for _ in 1:n_slots]
    rng_master    = MersenneTwister(seed)

    # Full-circle angles, re-charted during burn-in by `_td_ensemble_recut!`.
    # Every move that copies planet blocks between slots (births and their
    # sort, the planet↔AD swaps) is `td.planets`-gated, so that is the flag. A
    # reused target can carry a window per column from an earlier fit, so the
    # groups are unified before anything reads the windows -- the MoMS
    # off-values below are prior medians and the walkers are prior draws. A
    # no-op on a fresh target. Groups are fixed for the run; `recut_moved`
    # collects the final windows for the single end-of-run report.
    circ_groups = circular_groups(params; permutable = td.planets)
    unify_circular_groups!(params, circ_groups; transforms = (target.transform,))
    recut_moved = Dict{String,NTuple{2,Float64}}()
    # Cyclic inclinations: no window, folded to [0, π] on the re-cut schedule.
    cinc = cyclic_inclination_indices(params)
    # Stretch scale per dimension (see the stretch move), pruning tally per rung,
    # and which component owns each dimension (see `_td_prune_stranded!`).
    flat_shift = Union{Nothing,Float64}[log_scale_shift(ps)
                                        for ps in layout.unfrozen_priors]
    pruned = zeros(Int, n_temps)
    # The pruning's record of its last pass (`_td_prune_stranded!`).
    prune_mem = PruneMemory(n_temps, n_walkers_eff, n_dim)
    # Astrometry-only planets get the node flip (src/samplers/node_flip.jl).
    # Same-mode slots share Ω's window, and the flip reads it from the layout.
    flips = node_flip > 0 ? node_flips(params, data; flat_shift) : NodeFlip[]
    slides = lambda_slide > 0 ? lambda_slides(params) : LambdaSlide[]
    dim_owner = zeros(Int, n_dim)
    for (k, blk) in enumerate(layout.planet_blocks), slot in planet_slot_indices(blk)
        d = findfirst(==(slot), unfrozen_idx)
        d === nothing || (dim_owner[d] = k)
    end
    for d in 1:n_dim
        j = _noise_model_index_for_param(layout.unfrozen_names[d], params)
        j === nothing || (dim_owner[d] = -j)
    end
    # Coordinates held early in burn-in (src/samplers/burnin_hold.jl). Walkers
    # live in x here, so the held value is stored exactly; the stretch parks a
    # held coordinate (`is_held`, cleared at the release). Only an always-on
    # coordinate no other move writes can be held.
    # (`hold` itself is resolved before the checkpoint fingerprint, above.)
    pj_offset_dims = pj_plan !== nothing && offset_shift &&
                     !params.config.parametrization.marginalize_gamma ?
        findall(j -> j in layout.systemic.rv_gamma, unfrozen_idx) : Int[]
    _burnin_hold_forbid(hold, params,
        vcat(findall(!=(0), dim_owner), jitter_refine_idx, pj_offset_dims,
             reduce(vcat, (vcat(f.shift, f.negate) for f in flips); init = Int[]),
             reduce(vcat, (Int[sl.mo, sl.se, sl.sc] for sl in slides); init = Int[]));
        sampler = "transdim_pt_emcee")
    is_held = falses(n_dim)
    is_held[hold.dims] .= true
    held_lp = _burnin_hold_logπ(hold, params; flat_shift)
    hold_med = Ref(NaN)                 # the β = 1 median log L at the last pass

    # MoMS proposal strategy — shared across threads. Scales are tuned
    # during burn-in (Robbins-Monro); writes are protected by atomic
    # updates of per-planet acceptance counters then a single-threaded
    # adapt step at the end of each window.
    strategy = MoMSBirth(params; init_scale = moms_init_scale,
                          rng = MersenneTwister(seed + 7))
    _td_match_moms_groups!(strategy, params)

    # --- Walker state -------------------------------------------------
    state    = Array{Float64,3}(undef, n_temps, n_walkers_eff, n_dim)
    logL_arr = fill(-Inf, n_temps, n_walkers_eff)
    logπ_arr = fill(-Inf, n_temps, n_walkers_eff)
    # Per-walker TransDimState (planet activation bits + count)
    n_noise_slots = length(params.config.noise_models)
    # Indices into `params.config.noise_models` for toggleable models,
    # mirroring sample_moms' output column layout.
    noise_toggle_idx = Int[]
    if td.noise && !isempty(td.toggleable)
        for nm in td.toggleable
            nm_idx = findfirst(==(nm), params.config.noise_models)
            nm_idx === nothing && continue
            push!(noise_toggle_idx, nm_idx)
        end
    end
    do_noise = td.noise && !isempty(noise_toggle_idx)
    # Exclusion groups as noise-model indices, for init validity below.
    noise_excl_idx = Vector{Vector{Int}}()
    if do_noise
        for grp in td.noise_exclusion_groups
            idxs = Int[]
            for nm in grp
                j = findfirst(==(nm), params.config.noise_models)
                j === nothing || push!(idxs, j)
            end
            length(idxs) >= 2 && push!(noise_excl_idx, idxs)
        end
    end
    # No reachable state may hold models the likelihood cannot score together
    # (two GPs on one light curve, ...): refused here, before the first step,
    # rather than mid-run or, worse, scored wrong.
    validate_noise_coactivity(params.config.noise_models,
                              do_noise ? noise_toggle_idx : Int[], noise_excl_idx)

    # ---- State proposals for the noise swap (src/transdim/proposals/state_proposals.jl)
    # One per member of an exclusion group: its own parameters plus the shared
    # ones (jitters, offsets, trend, always-on noise terms; one shared set per
    # group), learned from that member's β = 1 draws during burn-in and frozen at
    # its end. `nothing` until a member has a fit or a seed; the swap then uses
    # `propose_noise_swap`.
    sp_members = do_noise ? sort!(unique!(reduce(vcat, noise_excl_idx; init = Int[]))) : Int[]
    sp_on = noise_state_swap && noise_swap && !isempty(sp_members)
    sp_props = Vector{Union{Nothing, NoiseStateProposal}}(nothing, n_noise_slots)
    sp_slots = Dict{Int, Vector{Int}}()
    sp_pk = Dict{Int, Vector{Tuple{Int,Int}}}()
    sp_cap = 4000
    sp_grp_idx = [Int[something(findfirst(==(nm), params.config.noise_models), 0) for nm in g]
                  for g in td.noise_exclusion_groups]
    # swaps proposed / accepted per temperature: row 1 the stale move, row 2 the state move
    sp_cnt = [Threads.Atomic{Int}(0) for _ in 1:3, _ in 1:n_temps, _ in 1:2]
    # Draws and proposals are kept per planet configuration as well as pooled
    # (key SP_POOL): the jitter and GP amplitude a member needs depend on which
    # planets are on (a planet's signal is noise to a model without it), so one
    # normal over all configurations is far too broad. A configuration's
    # proposals also carry the RV semi-amplitudes of the planets it has on
    # (`noise_state_planet_slots`). The swap leaves the planet configuration
    # alone, so proposing from, and reversing with, the proposals of the walker's
    # current configuration keeps the move exact -- provided every member of the
    # group uses that configuration's proposal (same slots); otherwise all use
    # the pooled ones.
    SP_POOL = typemax(UInt64)
    sp_key(tds) = (k = UInt64(0); for (i, b) in enumerate(tds.planet_active); b && (k |= UInt64(1) << (i - 1)); end; k)
    sp_buf = Dict{Tuple{Int,UInt64}, Matrix{Float64}}(); sp_n = Dict{Tuple{Int,UInt64}, Int}()
    sp_kprops = Dict{Tuple{Int,UInt64}, NoiseStateProposal}()
    function sp_props_for(key, gi)
        all(j -> j == 0 || haskey(sp_kprops, (j, key)), sp_grp_idx[gi]) || return sp_props
        return Union{Nothing, NoiseStateProposal}[get(sp_kprops, (j, key), nothing)
                                                  for j in 1:n_noise_slots]
    end
    sp_upos_of = Dict(s => u for (u, s) in enumerate(unfrozen_idx))
    # slots, unfrozen positions and bounds of member j's state under key
    sp_info_cache = Dict{Tuple{Int,UInt64}, NTuple{4, Any}}()
    function sp_info(j::Int, key::UInt64)
        get!(sp_info_cache, (j, key)) do
            sl = copy(sp_slots[j])
            if key != SP_POOL
                for (k, s) in sp_pk[j]
                    (key >> (k - 1)) & 0x1 == 0x1 && push!(sl, s)
                end
                sort!(sl; by = s -> sp_upos_of[s])
            end
            up = Int[sp_upos_of[s] for s in sl]
            bl = [bounds(layout.unfrozen_priors[u]) for u in up]
            (sl, up, Float64[b[1] for b in bl], Float64[b[2] for b in bl])
        end
    end
    if sp_on
        for g in noise_excl_idx
            gs = noise_state_group_slots(params, g, noise_toggle_idx)
            pk = noise_state_planet_slots(params, g)
            for j in g; sp_slots[j] = gs[j]; sp_pk[j] = pk; end
        end
    end
    # every 5th burn-in step: the state of each walker's active member
    function sp_collect!()
        @inbounds for w in 1:n_walkers_eff, j in sp_members
            td_states[1, w].noise_active[j] || continue
            for key in (SP_POOL, sp_key(td_states[1, w]))
                up = sp_info(j, key)[2]
                B = get!(() -> Matrix{Float64}(undef, sp_cap, length(up)), sp_buf, (j, key))
                k = get(sp_n, (j, key), 0)
                row = k % sp_cap + 1
                for (c, u) in enumerate(up)
                    B[row, c] = state[1, w, u]
                end
                sp_n[(j, key)] = k + 1
            end
        end
    end
    # the planet configurations that hold at least 5% of the cold walkers
    # (at least one walker), most populated first
    function sp_cold_keys()
        cnt = Dict{UInt64, Int}(); n = 0
        for w in 1:n_walkers_eff
            isfinite(logL_arr[1, w]) || continue
            k = sp_key(td_states[1, w]); cnt[k] = get(cnt, k, 0) + 1; n += 1
        end
        n == 0 && return UInt64[]
        ks = [k for (k, c) in cnt if c >= max(1, ceil(Int, 0.05 * n))]
        return sort!(ks; by = k -> -cnt[k])
    end
    # fit each member to its β = 1 draws. Hotter rungs are not used: their
    # draws follow the tempered posterior, far broader than the cold one, and an
    # independence proposal that broad is almost never accepted at β = 1.
    function sp_refit!()
        fitted = Set{Int}()
        for ((j, key), n) in sp_n
            m = min(n, sp_cap)
            m >= noise_state_min_draws || continue
            sl, _, lo, hi = sp_info(j, key)
            p = fit_noise_state_proposal(view(sp_buf[(j, key)], 1:m, :), sl, lo, hi;
                    inflate = noise_state_inflate, min_draws = noise_state_min_draws)
            p === nothing && continue
            if key == SP_POOL
                sp_props[j] = p; push!(fitted, j)
            else
                sp_kprops[(j, key)] = p
            end
        end
        # A member burn-in left (nearly) unvisited has no draws to fit, and the
        # move into it would stay the stale one, so it would stay unvisited:
        # seed it from a fixed-member run in every planet configuration that
        # holds a share of the cold walkers. One configuration is not enough:
        # walkers of the incumbent split over planet sets (HD 18599, seed 203:
        # GP-Rot with no planet 38%, with planet b 57%) use the pooled proposals
        # in every set the incoming member was not seeded in, all members alike,
        # and the pooled fit matches none of them, so those walkers never leave.
        # Members fitted from draws but without a proposal for one of these
        # configurations are seeded there too.
        # (re-seeded at every refit, from the walkers as they now are)
        for (ik, key) in enumerate(sp_cold_keys())
            for j in sp_members
                (j in fitted && haskey(sp_kprops, (j, key))) && continue
                sp_seed!(j, key, ik == 1 && !(j in fitted))
            end
        end
        # later fits use draws made under the improved swap
        for k in keys(sp_n); sp_n[k] = 0; end
    end
    # Fixed-member ensembles behind seeded proposals, kept between refits
    # (one per member and planet configuration).
    sp_ens = Dict{Tuple{Int,UInt64}, NoiseStateEnsemble}(); sp_ens_calls = Ref(0)
    function sp_seed!(j::Int, key::UInt64, set_pooled::Bool)
        grp = something(findfirst(g -> j in g, noise_excl_idx), 0)
        mates = grp == 0 ? Int[] : noise_excl_idx[grp]
        sl, _, lo, hi = sp_info(j, key)
        function lpost(v, tds, c)
            th = Theta{Float64}(params, v; td = tds)
            lp = spike_slab_log_prior(th, strategy, inclusion_prior)
            isfinite(lp) || return -Inf
            lp2, ll = split_ref(lp, th, c)
            return lp2 + ll
        end
        srng = MersenneTwister(hash((seed, j, sp_ens_calls[], :noise_state_seed)))
        sp_ens_calls[] += 1
        if !haskey(sp_ens, (j, key))
            gm = let nm = params.config.noise_models[j]
                gi = findfirst(g -> nm in g, td.noise_exclusion_groups)
                gi === nothing ? nothing : td.noise_exclusion_groups[gi]
            end
            # starts: the best cold walkers in planet configuration `key`
            # that share one trans-dim state once the member is switched on,
            # each with the member's own parameters set to the best of a few
            # informed draws of the stale move (OLS for a decorrelation,
            # periodogram hints for a GP)
            starts = Vector{Float64}[]; lstarts = Float64[]; tdj = nothing
            for w in sortperm(view(logL_arr, 1, :); rev = true)
                isfinite(logL_arr[1, w]) || continue
                (key == SP_POOL || sp_key(td_states[1, w]) == key) || continue
                th0 = Theta{Float64}(params; td = copy(td_states[1, w]))
                set_unfrozen!(th0, view(state, 1, w, :))
                th = Theta{Float64}(params, copy(th0.values); td = copy(th0.td))
                for m in mates; m == j || deactivate_noise!(th.td, m); end
                activate_noise!(th.td, j)
                if tdj === nothing
                    tdj = th.td
                elseif th.td.planet_active != tdj.planet_active ||
                       th.td.noise_active != tdj.noise_active
                    continue
                end
                best = copy(th.values); lbest = lpost(best, tdj, 1)
                if gm !== nothing
                    for _ in 1:40
                        c, lq = propose_noise_swap(th0, srng, gm, td.toggleable; data = data)
                        (isfinite(lq) && is_noise_active(c.td, j)) || continue
                        lc = lpost(c.values, tdj, 1)
                        lc > lbest && (best = copy(c.values); lbest = lc)
                    end
                end
                push!(starts, best); push!(lstarts, lbest)
                length(starts) >= 6 && break
            end
            tdj === nothing && return nothing
            # one target for the whole ensemble: every walker shares one
            # start's other parameters (planets' periods and phases, other
            # noise) and differs only in the member's state. That state is
            # first climbed to the top of its conditional posterior from the
            # best three starts (`climb_noise_state`) and the walkers are
            # scattered about the highest top at its widths. Without the climb
            # the ensemble stays tens of nats under the member's mode, and so
            # does every proposal fitted to it (HD 18599: the decorrelation's
            # seeded proposals 40-50 nats under its own cold walkers; seeds
            # 103 and 203 then drained into different members, neither into
            # the decorrelation).
            nw = max(2 * length(sl) + 2, 32); nw += isodd(nw)
            ctop = (starts[argmax(lstarts)], -Inf, nothing)
            for i in sortperm(lstarts; rev = true)[1:min(3, length(starts))]
                c = climb_noise_state(v -> lpost(v, tdj, 1), starts[i], sl, lo, hi)
                c[2] > ctop[2] && c[3] !== nothing && (ctop = c)
            end
            if ctop[3] !== nothing
                X = scatter_noise_state(srng, ctop[1], sl, lo, hi, ctop[3], nw)
            else
                # no width settled anywhere: scatter about the starts
                base = starts[argmax(lstarts)]
                X = Vector{Vector{Float64}}(undef, nw)
                for i in 1:nw
                    v = copy(base); s0 = starts[mod1(i, length(starts))]
                    for (k, sidx) in enumerate(sl)
                        x = s0[sidx]
                        x = lo[k] > 0 ? x * exp(0.05 * randn(srng)) :
                                        x + 0.01 * max(abs(x), 0.1) * randn(srng)
                        v[sidx] = clamp(x, nextfloat(lo[k]), prevfloat(hi[k]))
                    end
                    X[i] = v
                end
            end
            sp_ens[(j, key)] = NoiseStateEnsemble(X, copy(tdj), 0)
        end
        ens = sp_ens[(j, key)]; tdj = ens.td
        D = run_noise_state_ensemble!(ens, (v, c) -> lpost(v, tdj, c), sl, lo, hi,
                                      srng; n_steps = noise_state_seed_steps,
                                      nchunks = n_slots)
        if key != SP_POOL
            p = fit_noise_state_proposal(D, sl, lo, hi; inflate = noise_state_inflate)
            p === nothing || (sp_kprops[(j, key)] = p)
        end
        if set_pooled
            bsl, _, blo, bhi = sp_info(j, SP_POOL)
            cols = Int[findfirst(==(s), sl) for s in bsl]
            p = fit_noise_state_proposal(D[:, cols], bsl, blo, bhi;
                                         inflate = noise_state_inflate)
            p === nothing || (sp_props[j] = p)
        end
        return nothing
    end

    td_states = Matrix{TransDimState}(undef, n_temps, n_walkers_eff)
    for t in 1:n_temps, w in 1:n_walkers_eff
        td_states[t, w] = TransDimState(; max_planets = max_k,
                                          n_noise = n_noise_slots)
        # Bernoulli-init planet + (toggleable) noise activations, so
        # the prior over k and active noise components is well-sampled
        # at step 0. With td.planets=false the planet count is FIXED:
        # all slots active, no Bernoulli — previously the Bernoulli ran
        # unconditionally, so a noise-only model-selection run (planets=false)
        # started half its walkers with the planet(s) missing.
        for k in 1:max_k
            if !td.planets || rand(rng_master) < inclusion_prior
                activate_planet!(td_states[t, w], k)
            end
        end
        for nm_idx in noise_toggle_idx
            if rand(rng_master) < inclusion_prior
                td_states[t, w].noise_active[nm_idx] = true
            end
        end
        # Exclusion groups: the independent Bernoulli flips above can start
        # a walker with >1 member of a group active — a FORBIDDEN config
        # that birth/death moves can never repair (births check exclusions,
        # but the violating state already exists; measured on HD 18599:
        # 25% of walkers started AD+AGP both-active and the run burned its
        # early phase killing them off). Rejection-resample each group's
        # bits until valid — exact conditional-Bernoulli given ≤1 active.
        for grp in noise_excl_idx
            while count(i -> td_states[t, w].noise_active[i], grp) > 1
                for i in grp
                    td_states[t, w].noise_active[i] =
                        rand(rng_master) < inclusion_prior
                end
            end
        end
        for (gi,member) in initial_noise
            for i in noise_excl_idx[gi]
                td_states[t,w].noise_active[i] = i == member
            end
        end
        # NON-toggleable noise models are ALWAYS active — the TransDimState
        # constructor defaults all noise bits to false and only toggleable
        # models were initialized above, so an always-on noise model (e.g.
        # a GP with transdim_noise=false) was silently INACTIVE in every
        # walker for the whole run: its hyperparameters became likelihood
        # spectators (measured on K2-138 — bitwise-identical runs under
        # different gp_Q0 priors). Mirrors `winning_td_state`'s convention.
        for nm_idx in 1:n_noise_slots
            if !(nm_idx in noise_toggle_idx)
                td_states[t, w].noise_active[nm_idx] = true
            end
        end
    end

    # Preserve the actual initial masks before burn-in mode assembly or swaps.
    health_initial = deepcopy(td_states)
    health_left = Dict{String,Any}("noise_switch"=>false,"planet_switch"=>false)
    health_arrivals = Dict("noise_switch"=>Dict{String,Int}(),"planet_switch"=>Dict{String,Int}())
    health_labels = _noise_selection_labels(params.config.noise_models,noise_toggle_idx)

    @inline function eval_bounded!(x::AbstractVector{Float64},
                                     tds::TransDimState, slot::Int)
        theta = thread_theta[slot]
        wb = thread_ws[slot]
        @inbounds for (j, idx) in enumerate(unfrozen_idx)
            theta.values[idx] = x[j]
        end
        copyto!(theta.td.planet_active, tds.planet_active)
        theta.td.n_planets_active = tds.n_planets_active
        # noise_active MUST be synced too: without this, every stretch/
        # refinement eval ran under whatever noise mask this thread's theta
        # last held (another walker's, after any td move on this thread) —
        # for noise-toggling runs the stored logL/logπ no longer matched the
        # walker's own noise config (HD 18599 noise-selection post-mortem, 2026-06-11).
        copyto!(theta.td.noise_active, tds.noise_active)
        lp = spike_slab_log_prior(theta, strategy, inclusion_prior)
        isfinite(lp) || return (-Inf, -Inf)
        # The residual maps (Doppler tomography) are data: tempered with the RV.
        ll_rv = rv_log_likelihood(theta, data, wb) + tomogram_log_likelihood(theta, data, wb)
        ll_tr = transit_log_likelihood(theta, data, wb)
        likelihood_off && ((ll_rv, ll_tr) = (_ll_off(ll_rv), _ll_off(ll_tr)))
        # UNTEMPERED TRANSIT (see `untemper_transit`): fold the transit term into
        # the untempered reference, so the tempered path is
        #     π_β ∝ prior · L_transit · L_RV^β
        # with the transit at FULL strength in every rung (nothing frozen, nothing
        # pre-fit, β=1 is still the exact joint posterior). Returning it inside
        # `lp` makes all three downstream users correct BY CONSTRUCTION — the
        # within-chain acceptance β·Δll + Δlp, the swap ratio Δβ·Δll, and the TI
        # accumulator over ll. Patching only the swap ratio would leave the swap
        # inconsistent with the sampled targets and break detailed balance.
        return untemper_transit ? (lp + ll_tr, ll_rv) : (lp, ll_rv + ll_tr)
    end

    # Same reference split as `eval_bounded!`, for the birth/death/refinement
    # sites that build (log_prior, log_likelihood) by hand. EVERY such site must
    # use it: the stored logπ_arr/logL_arr follow this convention, so a site that
    # kept the transit inside the likelihood would compare a full-likelihood
    # candidate against a reference-split incumbent and silently corrupt the
    # acceptance ratio.
    @inline function split_ref(lp0::Float64, th, slot::Int)
        ll_rv = rv_log_likelihood(th, data, thread_ws[slot]) +
                tomogram_log_likelihood(th, data, thread_ws[slot])
        ll_tr = transit_log_likelihood(th, data, thread_ws[slot])
        likelihood_off && ((ll_rv, ll_tr) = (_ll_off(ll_rv), _ll_off(ll_tr)))
        return untemper_transit ? (lp0 + ll_tr, ll_rv) : (lp0, ll_rv + ll_tr)
    end

    # Diagnostic hook: read the committed walker, never proposal scratch or a
    # likelihood workspace. The observer must be thread-safe and read-only.
    function observe_state(event, t, w; planet = 0)
        _state_observer === nothing && return nothing
        th = Theta{Float64}(params; td = copy(td_states[t, w]))
        set_unfrozen!(th, view(state, t, w, :))
        _state_observer(event, th, logπ_arr[t, w], logL_arr[t, w], βs[t], cur_step, planet)
        return nothing
    end

    # Per-noise-model refinement table: (unfrozen pos, additive σ from the
    # prior's central width, positive-support flag). Built once; consumed
    # by refine_noise_birth! below.
    noise_refine_slots = Vector{Vector{Tuple{Int, Float64, Bool}}}(undef,
                                                                    n_noise_slots)
    for nm_idx in 1:n_noise_slots
        nm = params.config.noise_models[nm_idx]
        entries = Tuple{Int, Float64, Bool}[]
        for name in noise_param_names(nm, params.config.instruments)
            haskey(layout.name_to_idx, name) || continue
            slot = layout.name_to_idx[name]
            uf_pos = findfirst(==(slot), layout.unfrozen_idx)
            uf_pos === nothing && continue
            prior_ps = layout.unfrozen_priors[uf_pos]
            lo, _ = bounds(prior_ps)
            q16 = quantile(prior_ps, 0.16)
            q84 = quantile(prior_ps, 0.84)
            σ_add = 0.1 * max(q84 - q16, 1e-12)
            isfinite(σ_add) || (σ_add = 1e-3)
            push!(entries, (uf_pos, σ_add, isfinite(lo) && lo >= 0))
        end
        noise_refine_slots[nm_idx] = entries
    end

    # COST-AWARE refine budget. The post-birth climb does
    # refine × (model's param count) likelihood evals, and eval cost is
    # wildly model-dependent: a 4-channel ActivityGP eval is a dense
    # ~(n·C)² Cholesky, ~100× a white/MA eval (measured 2.3 ms vs ~20 µs
    # on HD 18599). A FLAT n_birth_refine therefore spends ~0.5 s on every
    # AGP birth-climb (18 × 13 params × 2.3 ms) while a cheap model's climb
    # costs ~nothing — the AGP climb dominates wall-clock. Measure each
    # toggleable model's eval cost once and scale its climb budget
    # inversely, floored at `min_refine` so even the expensive models get
    # a real climb. Cheap models keep the full budget.
    #
    # The budget comes from a clock, so it is part of the run's state: a resumed
    # run takes the one its original measured (restored before the main loop).
    noise_refine_budget = fill(n_birth_refine, n_noise_slots)
    if ck === nothing && n_birth_refine > 1 && do_noise
        min_refine = max(3, n_birth_refine ÷ 6)
        x_med = Float64[clamp(prior_centre(layout.unfrozen_priors[j]),
                              bounds(layout.unfrozen_priors[j])...)
                        for j in 1:n_dim]
        tds_c = TransDimState(; max_planets = max_k, n_noise = n_noise_slots)
        for k in 1:max_k; activate_planet!(tds_c, k); end
        costs = Dict{Int, Float64}()
        for nm_idx in noise_toggle_idx
            isempty(noise_refine_slots[nm_idx]) && continue
            fill!(tds_c.noise_active, false)
            for j in 1:n_noise_slots
                (j in noise_toggle_idx) || (tds_c.noise_active[j] = true)
            end
            tds_c.noise_active[nm_idx] = true
            eval_bounded!(x_med, tds_c, 1)                  # warm
            t = @elapsed for _ in 1:3; eval_bounded!(x_med, tds_c, 1); end
            costs[nm_idx] = t / 3
        end
        if !isempty(costs)
            tmin = minimum(values(costs))
            for (nm_idx, c) in costs
                noise_refine_budget[nm_idx] =
                    clamp(round(Int, n_birth_refine * tmin / c),
                          min_refine, n_birth_refine)
            end
        end
    end

    # Post-birth refinement for NOISE models — the same medicine that fixed
    # planet births. A noise birth draws ALL of the model's hyperparams
    # from their priors in one shot, so for multi-param models (4-channel
    # Rajpaul AGP: 12+, multi-indicator AD: 12) a competitive config is
    # never proposed and the model reads as "rejected by the data" (HD
    # 18599: trans-dim occupancy contradicted the fixed-run ΔlogZ by 230
    # in ln Z). Coordinate M-H over the newborn model's params climbs the
    # drawn config toward its mode; positive-support params step
    # multiplicatively (Hastings-corrected), the rest additively at a
    # tenth of the prior's central width. Burn-in only: each step is
    # within-model M-H, but applied to freshly accepted births alone the climb
    # is not a reversible kernel, and in the sampling phase it biases the
    # occupancy toward the richer state.
    function refine_noise_birth!(t::Int, w::Int, nm_idx::Int, β::Float64,
                                  slot::Int, trng)
        entries = noise_refine_slots[nm_idx]
        isempty(entries) && return
        rbuf = thread_proposal[slot]
        for _ in 1:noise_refine_budget[nm_idx]
            for (jr, σ_add, ispos) in entries
                @inbounds for j in 1:n_dim
                    rbuf[j] = state[t, w, j]
                end
                hast = 0.0
                old = rbuf[jr]
                if ispos && old > 0
                    nv = old * exp(0.2 * randn(trng))
                    rbuf[jr] = nv
                    hast = log(nv) - log(old)
                else
                    rbuf[jr] = old + σ_add * randn(trng)
                end
                lp2, ll2 = eval_bounded!(rbuf, td_states[t, w], slot)
                if isfinite(ll2) && log(rand(trng)) <
                            β * (ll2 - logL_arr[t, w]) + (lp2 - logπ_arr[t, w]) + hast
                    @inbounds for j in 1:n_dim
                        state[t, w, j] = rbuf[j]
                    end
                    logL_arr[t, w] = ll2; logπ_arr[t, w] = lp2
                    observe_state(:refine_noise, t, w)
                end
            end
        end
    end

    # (3) Post-birth refinement: climb a freshly-birthed planet toward its
    # mode with PER-SLOT (one-param-at-a-time) M-H sweeps over the new
    # planet's params + a multiplicative jitter step (Hastings-corrected).
    # Per-slot beats all-params-at-once RWM on sharp transit modes: a 7-D
    # joint Gaussian step is nearly always rejected near the needle, while
    # coordinate-wise moves accept independently and track the (P, Tc)
    # ridge. A lone fresh planet CANNOT be refined by the stretch move (its
    # only valid partners would need the same planet active), so this is
    # its only mobility until the ensemble populates. Burn-in only, for the
    # reason given at `refine_noise_birth!`.
    function refine_birth!(t::Int, w::Int, kb::Int, β::Float64,
                            bufslot::Int, trng)
        blk = params.layout.planet_blocks[kb]
        tparam = params.config.parametrization.time
        rbuf = thread_proposal[bufslot]
        for _ in 1:n_birth_refine
            for slot in planet_slot_indices(blk)
                jr = findfirst(==(slot), unfrozen_idx)
                jr === nothing && continue
                @inbounds for j in 1:n_dim
                    rbuf[j] = state[t, w, j]
                end
                rbuf[jr] += _refine_sigma(blk, slot, rbuf[jr], tparam) * randn(trng)
                lp2, ll2 = eval_bounded!(rbuf, td_states[t, w], bufslot)
                if isfinite(ll2) && log(rand(trng)) <
                            β * (ll2 - logL_arr[t, w]) + (lp2 - logπ_arr[t, w])
                    @inbounds for j in 1:n_dim
                        state[t, w, j] = rbuf[j]
                    end
                    logL_arr[t, w] = ll2; logπ_arr[t, w] = lp2
                    observe_state(:refine_birth, t, w)
                end
            end
            for jj in jitter_refine_idx
                @inbounds for j in 1:n_dim
                    rbuf[j] = state[t, w, j]
                end
                old = rbuf[jj]
                old > 0 || continue
                nv = old * exp(0.15 * randn(trng))
                rbuf[jj] = nv
                hast = log(nv) - log(old)
                lp2, ll2 = eval_bounded!(rbuf, td_states[t, w], bufslot)
                if isfinite(ll2) && log(rand(trng)) <
                            β * (ll2 - logL_arr[t, w]) + (lp2 - logπ_arr[t, w]) + hast
                    @inbounds for j in 1:n_dim
                        state[t, w, j] = rbuf[j]
                    end
                    logL_arr[t, w] = ll2; logπ_arr[t, w] = lp2
                    observe_state(:refine_birth, t, w)
                end
            end
        end
        nothing
    end

    # --- Initialize walkers from prior -------------------------------
    # On resume no walker is drawn or re-seeded (here or in the CovarianceNoise
    # pass below): those loops get no chunks, and the saved walkers, models and
    # rng_master (whose draws above and here the restore undoes) are put back
    # before the main loop.
    n_init = ck === nothing ? n_temps * n_walkers_eff : 0
    init_seeds = rand(rng_master, UInt64, n_temps * n_walkers_eff)
    tinit_plan = transit_init && ck === nothing ? transit_init_plan(target.params, data) : nothing
    tinit_plan !== nothing && isempty(tinit_plan) && (tinit_plan = nothing)
    init_chunks = _chunk_ranges(n_init, n_slots)
    Threads.@threads :static for slot in 1:length(init_chunks)
        for task_idx in init_chunks[slot]
            t = (task_idx - 1) ÷ n_walkers_eff + 1
            w = (task_idx - 1) % n_walkers_eff + 1
            rng = MersenneTwister(init_seeds[task_idx])
            for attempt in 1:200
                if params.config.stability === :mardling_aarseth && td.planets && attempt == 200
                    # Inclusion odds near one can make feasible lower counts
                    # essentially unreachable by Bernoulli retries. Try the
                    # empty model explicitly before declaring init impossible.
                    fill!(td_states[t, w].planet_active, false)
                    td_states[t, w].n_planets_active = 0
                elseif params.config.stability === :mardling_aarseth && td.planets && attempt > 1
                    # Some masks have no hierarchical support at all, while
                    # their lower-count models are viable. Retry the mask as
                    # well as its values; fixed-count fits keep every slot.
                    for k in 1:max_k
                        if rand(rng) < inclusion_prior
                            activate_planet!(td_states[t, w], k)
                        else
                            deactivate_planet!(td_states[t, w], k)
                        end
                    end
                end
                # allow_nonfinite: the bare target scores all noise active (−Inf for
                # eval-incompatible menu members); the real gate is eval_bounded!
                # against this walker's toggled td_state, below.
                x_b = _draw_from_prior(target, rng; allow_nonfinite=true, transit_jitter_start = true,
                    max_attempts=params.config.stability === :mardling_aarseth ? 1 : 1000)
                tinit_plan === nothing ||
                    _transit_init_draw!(x_b, tinit_plan, target.params.layout.unfrozen_priors, rng)
                @inbounds for d in 1:n_dim
                    state[t, w, d] = x_b[d]
                end
                # Every walker of every rung starts at the held value.
                @inbounds for (d, v) in zip(hold.dims, hold.values)
                    state[t, w, d] = v
                end
                lp, ll = eval_bounded!(@view(state[t, w, :]),
                                        td_states[t, w], slot)
                if isfinite(lp) && isfinite(ll)
                    logπ_arr[t, w] = lp
                    logL_arr[t, w] = ll
                    break
                end
            end
        end
    end
    if ck === nothing && params.config.stability === :mardling_aarseth &&
       !(all(isfinite, logπ_arr) && all(isfinite, logL_arr))
        throw(ArgumentError("mardling_aarseth: could not initialize finite stable " *
                            "trans-dimensional walkers; check the prior support."))
    end
    # Transit-informed starts sit at one transit phase, which can be on the
    # circular seam: re-chart before the first step, as pt_emcee does.
    if ck === nothing && tinit_plan !== nothing && !isempty(circ_groups)
        _td_ensemble_recut!(state, td_states, params, circ_groups, strategy,
                            (target.transform,), recut_moved)
    end

    # Prior-seeded CovarianceNoise hyperparams.
    # `_draw_from_prior` samples from broad priors (LogUniform spans
    # several decades on the AGP amp / λ_e), so walker init can land
    # an active GP at an extreme amp/λ that produces a poorly-
    # conditioned covariance. Subsequent trans-dim births draw from
    # the same broad prior, so once a walker drops out of the active
    # state it almost never recovers — observed e.g. on HD 18599 where
    # P(AGP active) settled to ~1.6% within the first 100 steps.
    #
    # Mitigation: post-init, re-seed every CovarianceNoise hyperparameter
    # slot from the CENTRAL HALF of its prior (per-walker staggered
    # quantiles, u ∈ [0.25, 0.75]). NOT the single prior median for all
    # walkers: the Goodman-Weare stretch proposes partner + z·(self −
    # partner), so a dimension where the whole ensemble holds one
    # identical value is a FIXED POINT — the stretch can never diversify
    # it and the hyperparams stay frozen at the seed for the entire run
    # (measured on K2-138: all five gp_* posteriors bitwise-equal to
    # their prior medians with zero variance; the GP never engaged).
    # Central-band seeding keeps the conditioning benefit (no extreme
    # amp/λ draws) while giving the ensemble the spread it needs to mix
    # out to the full prior.
    cov_seed_slots = Tuple{Int, Any}[]   # (unfrozen pos, prior)
    for nm in params.config.noise_models
        nm isa CovarianceNoise || continue
        for name in noise_param_names(nm, params.config.instruments)
            haskey(layout.name_to_idx, name) || continue
            slot = layout.name_to_idx[name]
            uf_pos = findfirst(==(slot), layout.unfrozen_idx)
            uf_pos === nothing && continue
            push!(cov_seed_slots, (uf_pos, layout.unfrozen_priors[uf_pos]))
        end
    end
    if !isempty(cov_seed_slots)
        cov_chunks = _chunk_ranges(n_init, n_slots)
        Threads.@threads :static for slot in 1:length(cov_chunks)
            for task_idx in cov_chunks[slot]
                t = (task_idx - 1) ÷ n_walkers_eff + 1
                w = (task_idx - 1) % n_walkers_eff + 1
                trng_s = MersenneTwister(_walker_seed(seed, 3, task_idx))
                saved = params.config.stability === :mardling_aarseth ?
                        copy(@view(state[t, w, :])) : nothing
                @inbounds for (uf_pos, prior_ps) in cov_seed_slots
                    v = quantile(prior_ps, 0.25 + 0.5 * rand(trng_s))
                    isfinite(v) || continue
                    state[t, w, uf_pos] = v
                end
                lp, ll = eval_bounded!(@view(state[t, w, :]),
                                        td_states[t, w], slot)
                if isfinite(lp) && isfinite(ll)
                    logπ_arr[t, w] = lp
                    logL_arr[t, w] = ll
                elseif saved !== nothing
                    # A failed noise re-seed must retain the valid state that
                    # the saved scores describe.
                    state[t, w, :] .= saved
                end
            end
        end
    end

    # --- Sample storage (β=1, post-burnin, thinned) ------------------
    # Column layout: unfrozen params + n_planets + per-planet bits +
    #                per-toggleable-noise bits + lp
    n_keep_per_walker = max(0, cld(n_steps - n_burnin, thin))
    n_keep_total      = n_keep_per_walker * n_walkers_eff
    n_noise_cols      = length(noise_toggle_idx)
    n_extra_cols      = 1 + max_k + n_noise_cols
    samples = _pt_cold_buffer(ck === nothing ? nothing : ck.samples,
                              max(n_keep_total, 1), n_dim + n_extra_cols)::Matrix{Float64}
    lp_samples = _pt_cold_buffer(ck === nothing ? nothing : ck.lp_samples,
                                 max(n_keep_total, 1))::Vector{Float64}
    keep_idx = 0
    discrete_cold = zeros(Int,4) # production noise P/A, planet P/A
    last_sp_cold = zeros(Int,2)
    state_cold = zeros(Int,2)
    health_step = [Threads.Atomic{Int}(0) for _ in 1:4]
    health_rungs = [Threads.Atomic{Int}(0) for _ in 1:4, _ in 1:n_temps]
    health_departed = [Threads.Atomic{Bool}(false) for _ in 1:2]
    function count_health!(i,t,step,w)
        (i<3 || max_k>0) || return nothing
        Threads.atomic_add!(health_rungs[i,t],1)
        t==1 && step>b_end && Threads.atomic_add!(health_step[i],1)
        # Observe an accepted departure immediately: a later move in the same
        # half-step may bring this walker back before the serial observation.
        if iseven(i) && health_initial !== nothing
            departed = i == 4 ? td_states[t,w].n_planets_active != health_initial[t,w].n_planets_active :
                any(j->td_states[t,w].noise_active[j] != health_initial[t,w].noise_active[j],noise_toggle_idx)
            departed && (health_departed[i÷2][] = true)
        end
        return nothing
    end
    function health_departures!()
        health_initial === nothing && return
        for key in ("noise_switch","planet_switch")
            health_left[key] === true && continue
            if health_departed[key=="noise_switch" ? 1 : 2][]
                health_left[key] = true
                continue
            end
            health_left[key] = any(eachindex(td_states)) do i
                key == "planet_switch" ? td_states[i].n_planets_active != health_initial[i].n_planets_active :
                    any(j->td_states[i].noise_active[j] != health_initial[i].noise_active[j],noise_toggle_idx)
            end
        end
    end
    function health_counts()
        _td_discrete_counts(td_states,health_initial,health_left,health_arrivals,
            health_labels,noise_toggle_idx,
            [health_rungs[1,t][] for t in 1:n_temps],[health_rungs[2,t][] for t in 1:n_temps],
            [health_rungs[3,t][] for t in 1:n_temps],[health_rungs[4,t][] for t in 1:n_temps],
            discrete_cold; planets=td.planets && max_k>0,noise=do_noise)
    end

    evidence_acc = EvidenceAccumulator(length(βs); keep_blocks = false)
    # The same sums in blocks of recorded steps, for the evidence of the steps a
    # burn-in trim keeps (`trim_burnin`, src/samplers/burnin_trim.jl).
    ev_blocks = DiskEvidenceBlocks(thin; checkpoint = ck_path)

    accept_within  = zeros(Float64, n_temps)
    propose_within = zeros(Int,     n_temps)
    accept_swap    = zeros(Float64, n_temps - 1)
    propose_swap   = zeros(Int,     n_temps - 1)
    # the same over the kept draws (steps after burn-in; src/samplers/ladder_adapt.jl)
    accept_swap_s  = zeros(Float64, n_temps - 1)
    propose_swap_s = zeros(Int,     n_temps - 1)
    # Ladder history, as in sample_pt_emcee (src/samplers/ladder_history.jl).
    β_hist    = DiskHistoryMatrix(n_steps, n_temps; checkpoint = ck_path)
    swap_hist = DiskHistoryMatrix(n_steps, n_temps - 1; checkpoint = ck_path)
    lad_acc  = zeros(Int, n_temps - 1)   # swap counts since the last ladder update
    lad_prop = zeros(Int, n_temps - 1)
    smd_hist  = DiskHistoryMatrix(n_steps, n_temps - 1; checkpoint = ck_path)
    smd_scale = _swap_distance_scale(layout.unfrozen_priors, flat_shift)
    n_done    = 0
    halt      = Threads.Atomic{Bool}(false)   # tells threaded loops to take no more tasks
    accept_transdim  = zeros(Int, max_k)
    propose_transdim = zeros(Int, max_k)
    # Noise-toggle moves get their OWN per-temp raw counters. They were
    # previously uninstrumented: accept_transdim/propose_transdim only ever
    # counted planet moves, so a noise-only run (td.planets=false) displayed
    # td_acc = 0/0 → "0.000" and a chain that was in fact toggling read as
    # frozen (HD 18599 noise-selection post-mortem, 2026-06-11). Raw counts, never just
    # a rounded rate.
    accept_noise_transdim  = zeros(Int, n_temps)
    propose_noise_transdim = zeros(Int, n_temps)

    # Per-TEMPERATURE planet moves, split by DIRECTION. The PT immunity
    # argument for trans-dim selection is that hot chains accept the deaths
    # the cold chain cannot, and swaps carry that down to β=1 — which only
    # holds if the ladder is actually hot enough. Testing it needs a death
    # acceptance RATE per rung, and neither existing counter can give one:
    # propose_transdim/accept_transdim are per-planet-SLOT and pool births
    # with deaths, while propose_ntd/accept_ntd are per-temp but pool noise
    # births, noise deaths and two burn-in swap classes. Raw counts, so a
    # 0/0 rung reads as "never proposed" rather than "frozen".
    planet_birth_proposed = zeros(Int, n_temps)
    planet_birth_accepted = zeros(Int, n_temps)
    planet_death_proposed = zeros(Int, n_temps)
    planet_death_accepted = zeros(Int, n_temps)

    # Robbins-Monro scale adaptation during burn-in. Mirrors
    # sample_moms: per-window aggregate (accept, attempt) counts → bump
    # the per-planet RW proposal scale by exp(γ·(rate − target)) with
    # γ = 1/(iter+1)^0.75. Clamped per-step.
    adapt_n_attempts = zeros(Int, max_k)
    adapt_n_accepts  = zeros(Int, max_k)
    adapt_window     = max(50, n_burnin ÷ 20)

    n_evals_atomic = Threads.Atomic{Int}(n_temps * n_walkers_eff)
    pswap_prop = Threads.Atomic{Int}(0); pswap_acc = Threads.Atomic{Int}(0)  # planet↔activity swap diag
    pn_prop = Threads.Atomic{Int}(0); pn_acc = Threads.Atomic{Int}(0)   # planet→AD direction
    np_prop = Threads.Atomic{Int}(0); np_acc = Threads.Atomic{Int}(0)   # AD→planet direction
    accept_temp  = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    propose_temp = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    accept_td    = [Threads.Atomic{Int}(0) for _ in 1:max_k]
    propose_td   = [Threads.Atomic{Int}(0) for _ in 1:max_k]
    accept_ntd   = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    propose_ntd  = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    accept_pb    = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    propose_pb   = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    accept_pd    = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    propose_pd   = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    # The DE move's tally per rung (`de_move`; the two counters above count the
    # stretch alone), and ε's scale along each coordinate per rung, refreshed
    # from the partner half before each half-step (src/samplers/de_move.jl).
    de_proposed  = zeros(Int, n_temps)
    de_accepted  = zeros(Int, n_temps)
    de_prop_temp = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    de_acc_temp  = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    de_scale     = zeros(n_temps, n_dim)
    de_col       = Vector{Float64}(undef, n_walkers_eff)

    half = n_walkers_eff ÷ 2
    tasks_h1 = Vector{Tuple{Int,Int}}(undef, n_temps * half)
    tasks_h2 = Vector{Tuple{Int,Int}}(undef, n_temps * half)
    let i1 = 0, i2 = 0
        for t in 1:n_temps
            for w in 1:half;                  i1 += 1; tasks_h1[i1] = (t, w); end
            for w in (half + 1):n_walkers_eff; i2 += 1; tasks_h2[i2] = (t, w); end
        end
    end

    # ---- Stretch move (continuous params only; same as fixed-dim) ----
    # Per-walker RNGs (see sample_pt_emcee): a per-thread stream makes the
    # chain depend on the thread count at fixed seed. Trans-dim moves draw
    # a variable number of times, which is still fine here — a task-keyed
    # stream is consumed only by that task, in its own deterministic order.
    rngs_h1 = [MersenneTwister(_walker_seed(seed, 1, i)) for i in 1:length(tasks_h1)]
    rngs_h2 = [MersenneTwister(_walker_seed(seed, 2, i)) for i in 1:length(tasks_h2)]
    rngs_td = [MersenneTwister(_walker_seed(seed, 4, i))
               for i in 1:(n_temps * n_walkers_eff)]
    birth_proposals = fixed_birth_context === nothing ?
        [_InformedProposalCache() for _ in rngs_td] :
        [fixed_birth_context for _ in rngs_td]
    # Node flip, one stream per (rung, walker); built only when a planet has
    # the move. Offered to a walker only while the planet is active AND coupled
    # to the astrometry: an inactive slot sits at its MoMS off-value and an
    # uncoupled Ω is a prior draw, neither a posterior state to mirror. Neither
    # bit changes under the flip, so the gate keeps the move reversible.
    rngs_flip = isempty(flips) ? MersenneTwister[] :
        [MersenneTwister(_walker_seed(seed, 5, i)) for i in 1:(n_temps * n_walkers_eff)]
    flip_prop_temp = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    flip_acc_temp  = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    flip_proposed  = zeros(Int, n_temps)
    flip_accepted  = zeros(Int, n_temps)
    # λ slide: one stream per (rung, walker), stream id 6 (see `_walker_seed`).
    rngs_slide = isempty(slides) ? MersenneTwister[] :
        [MersenneTwister(_walker_seed(seed, 6, i)) for i in 1:(n_temps * n_walkers_eff)]
    slide_prop_temp = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    slide_acc_temp  = [Threads.Atomic{Int}(0) for _ in 1:n_temps]
    slide_proposed  = zeros(Int, n_temps)
    slide_accepted  = zeros(Int, n_temps)
    flip_eval(buf, t, w, slot) = eval_bounded!(buf, td_states[t, w], slot)
    # Stream 7 is independent of the stretch, trans-dim, flip and slide RNGs.
    # Separate scratch Thetas: eval_bounded! writes thread_theta itself.
    rngs_pj = pj_plan === nothing ? MersenneTwister[] :
        [MersenneTwister(_walker_seed(seed, 7, i)) for i in 1:(n_temps * n_walkers_eff)]
    pj_thetas = pj_plan === nothing ? Theta{Float64}[] :
        [Theta{Float64}(params; td = TransDimState(max_planets = max_k,
             n_noise = n_noise_slots)) for _ in 1:n_slots]
    pj_ref = Theta{Float64}(params; td = TransDimState(max_planets = max_k,
                                                     n_noise = n_noise_slots))
    pj_prop_temp = [Threads.Atomic{Int}(0) for _ in 1:n_temps, _ in 1:max_k]
    pj_acc_temp = [Threads.Atomic{Int}(0) for _ in 1:n_temps, _ in 1:max_k]
    pj_proposed = zeros(Int, n_temps, max_k)
    pj_accepted = zeros(Int, n_temps, max_k)
    # The pruning's own evaluations (`_td_prune_stranded!`), counted, and the
    # full-circle angles it measures on the circle.
    prune_eval(x, tds) = (Threads.atomic_add!(n_evals_atomic, 1);
                          eval_bounded!(x, tds, 1))
    circ = circular_indices(params)
    # `planet_active` is sized from `td.max_kplanet` while the move builders
    # enumerate `config.max_kplanet`; the two need not agree, so bound-check
    # before indexing. A slot the trans-dim state does not track has no
    # activation bit, and is skipped.
    flip_eligible(t, w, k) = k <= length(td_states[t, w].planet_active) &&
                             td_states[t, w].planet_active[k] &&
                             is_as_active(td_states[t, w], k)
    slide_eligible(t, w, k) = k <= length(td_states[t, w].planet_active) &&
                              td_states[t, w].planet_active[k]

    function do_half_step!(tasks::Vector{Tuple{Int,Int}}, active_half::Symbol)
        partner_lo = active_half === :h1 ? half + 1 : 1
        partner_hi = active_half === :h1 ? n_walkers_eff : half
        task_rngs  = active_half === :h1 ? rngs_h1 : rngs_h2
        half_chunks = _chunk_ranges(length(tasks), n_slots)
        # ε's scale for the DE move, on the scale the move takes each coordinate.
        if p_de > 0
            @inbounds for d in 1:n_dim, t in 1:n_temps
                s = flat_shift[d]
                for (i, w) in enumerate(partner_lo:partner_hi)
                    x = state[t, w, d]
                    de_col[i] = s === nothing ? x : (x + s > 0 ? log(x + s) : NaN)
                end
                de_scale[t, d] = _de_spread(view(de_col, 1:(partner_hi - partner_lo + 1)))
            end
        end
        Threads.@threads :static for slot in 1:length(half_chunks)
            for task_idx in half_chunks[slot]
                halt[] && break
                t, w = tasks[task_idx]
                β = βs[t]
                trng = task_rngs[task_idx]
                buf  = thread_proposal[slot]

                if _de_chosen(trng, p_de)
                    # Differential evolution (src/samplers/de_move.jl) over the
                    # coordinates the stretch below moves: active in this walker
                    # and not held, linear or on log(x + s) as it takes them,
                    # with the same Jacobian. j, k need not share the walker's
                    # model; the move never changes it, so it stays symmetric.
                    j, k = _de_pair(trng, partner_lo, partner_hi)
                    tds_w = td_states[t, w]
                    n_on = 0
                    @inbounds for d in 1:n_dim
                        o = dim_owner[d]
                        on = o == 0 || (o > 0 ? tds_w.planet_active[o] : tds_w.noise_active[-o])
                        (on && !is_held[d]) && (n_on += 1)
                    end
                    γ = _de_gamma(trng, _de_gamma0(n_on))
                    log_jac = 0.0
                    in_domain = true
                    @inbounds for d in 1:n_dim
                        xw = state[t, w, d]
                        o = dim_owner[d]
                        on = o == 0 || (o > 0 ? tds_w.planet_active[o] : tds_w.noise_active[-o])
                        if !on || is_held[d]
                            buf[d] = xw
                            continue
                        end
                        ε = _DE_EPS * de_scale[t, d] * randn(trng)
                        xj, xk = state[t, j, d], state[t, k, d]
                        s = flat_shift[d]
                        if s === nothing
                            buf[d] = xw + γ * (xj - xk) + ε
                        elseif xw + s > 0 && xj + s > 0 && xk + s > 0
                            yw = log(xw + s)
                            yn = yw + γ * (log(xj + s) - log(xk + s)) + ε
                            buf[d] = exp(yn) - s
                            log_jac += yn - yw
                        else
                            buf[d] = xw
                            in_domain = false
                        end
                    end
                    lp_prop, ll_prop = in_domain ?
                        eval_bounded!(buf, td_states[t, w], slot) : (-Inf, -Inf)
                    log_ratio = log_jac + β * (ll_prop - logL_arr[t, w]) +
                                (lp_prop - logπ_arr[t, w])
                    Threads.atomic_add!(de_prop_temp[t], 1)
                    if log(rand(trng)) < log_ratio
                        @inbounds for d in 1:n_dim
                            state[t, w, d] = buf[d]
                        end
                        logπ_arr[t, w] = lp_prop
                        logL_arr[t, w] = ll_prop
                        Threads.atomic_add!(de_acc_temp[t], 1)
                        observe_state(:within_de, t, w)
                    end
                    continue
                end

                w_partner = rand(trng, partner_lo:partner_hi)
                u = rand(trng)
                z = ((stretch_a - 1) * u + 1)^2 / stretch_a

                # The stretch runs on the scale each prior is flat on, y = log(x + s)
                # for LogUniform / ModJeffreys (see sample_pt_emcee); `state` stays
                # in x because every birth/death/refinement writes it there. The
                # Jacobian Π(x'+s)/(x+s) enters the ratio.
                #
                # Only for dimensions ACTIVE in this walker. An inactive slot has no
                # prior density, so on the log scale its only "target" is the
                # Jacobian e^y, which drove parked periods to x → ∞; from there every
                # proposal was NaN and the walker froze (measured: cold acceptance
                # 0.04, 34% of the cold rung stuck without the planet). Inactive
                # dimensions stay linear, as before. A stretch never changes the
                # walker's model, so forward and reverse use the same scale, and a
                # partner parked outside (-s, ∞) on an active dimension is rejected.
                tds_w = td_states[t, w]
                log_jac = 0.0
                in_domain = true
                n_on = 0
                @inbounds for d in 1:n_dim
                    xp, xw = state[t, w_partner, d], state[t, w, d]
                    s = flat_shift[d]
                    o = dim_owner[d]
                    on = o == 0 || (o > 0 ? tds_w.planet_active[o] : tds_w.noise_active[-o])
                    # A coordinate `burnin_hold` holds is parked the same way:
                    # the whole ensemble shares it.
                    if !on || is_held[d]
                        # A PARKED dimension does not move. MoMS is a spike-slab
                        # over (indicator, parameters): an inactive slot SITS at
                        # `strategy.off_values[k]`, and the birth/death algebra
                        # is only valid there. src/transdim/proposals/moms.jl:164
                        # says it outright -- the paper's kernel N(β*; β, τ²) is
                        # centred on the CURRENT β, and it coincides with the
                        # off-value kernel this code implements *because* death
                        # resets deterministically. The birth then proposes
                        # around `offs` (moms.jl:208) while the death scores the
                        # reverse density at whatever the slot holds (:288).
                        #
                        # The stretch used to move parked dimensions anyway.
                        # They carry no prior and no likelihood, so nothing pulls
                        # them back: x' = xp + z(x - xp) is an unconstrained
                        # random walk with E[z] = 1.17 at stretch_a = 2, and the
                        # spread grows geometrically. Measured on the easy RV
                        # target, the cold rung's parked P_k2 reached sd 1e58 by
                        # step 2000, roughly tripling every 50 steps. Long before
                        # that ((v - off)/scale)^2 in the death density overflows,
                        # log_q_reverse goes to -Inf, and that slot's birth/death
                        # pair is dead for the rest of the run: the cold rung's
                        # active-slot count decays monotonically and never
                        # recovers.
                        #
                        # The earlier pass at this (see the flat-scale note below)
                        # moved parked dimensions from the log scale to the linear
                        # one because the log scale drove them to x -> inf. The
                        # linear scale has the same disease, only slower.
                        buf[d] = xw
                    elseif s === nothing
                        n_on += 1
                        buf[d] = xp + z * (xw - xp)
                    elseif xp + s > 0 && xw + s > 0
                        n_on += 1
                        yp, yw = log(xp + s), log(xw + s)
                        yn = yp + z * (yw - yp)
                        buf[d] = exp(yn) - s
                        log_jac += yn - yw
                    else
                        in_domain = false
                    end
                end

                lp_prop, ll_prop = in_domain ?
                    eval_bounded!(buf, td_states[t, w], slot) : (-Inf, -Inf)
                # z^(n_on - 1), not z^(n_dim - 1): with parked dimensions held
                # fixed the stretch acts on the walker's ACTIVE subspace alone,
                # and the Goodman-Weare Jacobian counts only the dimensions the
                # move actually scales.
                log_ratio = (n_on - 1) * log(z) + log_jac +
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
                    observe_state(:within, t, w)
                end
            end
        end
        Threads.atomic_add!(n_evals_atomic, length(tasks))
    end

    # The end of `burnin_hold`, as in sample_pt_emcee: every walker of every
    # rung draws its held coordinates from their priors and is evaluated there,
    # in its own model; one none of 100 draws gives a finite density for keeps
    # the held value. The prune's climbing record restarts.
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
                    lp, ll = eval_bounded!(buf, td_states[t, w], slot)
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
        _prune_forget!(prune_mem)
        return nothing
    end

    # ---- Trans-dim MoMS step (per walker, tempered M-H) --------------
    # Each (t, w) attempts one trans-dim move with probability
    # `td.transdim_fraction`. With `do_noise` active, half the moves
    # toggle a noise indicator; the rest do MoMS planet birth/death.
    posterior_mix = any(s -> s isa PosteriorInformedBirth, blind_births)
    move_writer = _transdim_move_writer(move_log,ck_path,ck)
    move_logs = [TransDimMove[] for _ in 1:(n_temps*n_walkers_eff)]
    if ck !== nothing && hasproperty(ck,:move_logs)
        # Release the legacy history after its streaming migration.
        ck = Base.structdiff(ck,(;move_logs=nothing))
        GC.gc()
    end
    # Tempered M-H acceptance: β·Δlog_L + Δlog_π + log_q.
    function do_transdim_step!(step::Int)
        in_burnin = step <= n_burnin
        # Tasks are pulled one at a time from a shared counter (dynamic schedule):
        # a cold-end birth/death runs a periodogram and costs orders of magnitude
        # more than a hot-rung no-op, so any fixed split leaves threads waiting at
        # the barrier. Order is interleaved across temperatures so the expensive
        # tasks are also spread in time. Buffers stay keyed by `slot`, one task at
        # a time per slot; every task has its own RNG, so the result does not
        # depend on which thread ran which task.
        n_td_tasks = n_temps * n_walkers_eff
        td_next = Threads.Atomic{Int}(0)
        Threads.@threads :static for slot in 1:min(n_slots, n_td_tasks)
            while true
                kt = Threads.atomic_add!(td_next, 1) + 1
                kt > n_td_tasks && break
                task_idx = _interleaved_task(kt, n_temps, n_walkers_eff)
                halt[] && break
                t = (task_idx - 1) ÷ n_walkers_eff + 1
                w = (task_idx - 1) % n_walkers_eff + 1
                trng = rngs_td[task_idx]
                rand(trng) < td.transdim_fraction || continue

                theta = thread_theta[slot]
                @inbounds for (j, idx) in enumerate(unfrozen_idx)
                    theta.values[idx] = state[t, w, j]
                end
                copyto!(theta.td.planet_active, td_states[t, w].planet_active)
                theta.td.n_planets_active = td_states[t, w].n_planets_active
                copyto!(theta.td.noise_active, td_states[t, w].noise_active)

                # DB-correct planet↔AD swap (ALL phases): trade a redundant planet
                # for the AD model that absorbs its signal (or vice versa) in one
                # accept/reject with the exact swap Hastings. This is the move the
                # standard birth/death can't make across the likelihood valley, and
                # being DB-correct it runs post-burn-in → drives occupancy to P(M|D).
                # Cold-side only (β>0.3) and infrequent: the swap runs a periodogram
                # + OLS fit per call, so firing it on every temp at 0.3 dominated
                # wall-time (the entrenchment it fixes is a cold-chain pathology, and
                # over a long run a low rate still fires plenty to escape it).
                if td.planets && do_noise && βs[t] > 0.3 && rand(trng) < 0.05
                    β = βs[t]
                    cand_s, lq_s = propose_planet_ad_swap(theta, trng, td.toggleable; data=data,
                                                         exclusion_groups=td.noise_exclusion_groups)
                    if isfinite(lq_s)
                        is_pn = cand_s.td.n_planets_active < td_states[t, w].n_planets_active
                        Threads.atomic_add!(pswap_prop, 1)
                        count_health!(1,t,step,w); count_health!(3,t,step,w)
                        Threads.atomic_add!(is_pn ? pn_prop : np_prop, 1)
                        lpc = spike_slab_log_prior(cand_s, strategy, inclusion_prior)
                        if isfinite(lpc)
                            lpc, llc = split_ref(lpc, cand_s, slot)
                            Threads.atomic_add!(n_evals_atomic, 1)
                            if isfinite(llc) && log(rand(trng)) <
                                    β * (llc - logL_arr[t, w]) + (lpc - logπ_arr[t, w]) + lq_s
                                @inbounds for (j, idx) in enumerate(unfrozen_idx)
                                    state[t, w, j] = cand_s.values[idx]
                                end
                                copy_into!(td_states[t, w], cand_s.td)
                                logπ_arr[t, w] = lpc; logL_arr[t, w] = llc
                                Threads.atomic_add!(pswap_acc, 1)
                                count_health!(2,t,step,w); count_health!(4,t,step,w)
                                Threads.atomic_add!(is_pn ? pn_acc : np_acc, 1)
                            end
                        end
                    end
                    continue
                end

                # DB-correct WITHIN-GROUP noise swap (ALL phases): let a walker
                # entrenched in a flexible disfavoured model (GP-Rot/AGP) ESCAPE to
                # the high-evidence model (AD) in ONE exact-Hastings move. Birth/death
                # can't cross the "none" valley at β≈1, so without this the
                # disfavoured mode over-represents and occupancy ≠ P(M|D) (measured at
                # toy scale: GP-Rot 0.3% at a gap of 14.8 in ln Z, ~4 orders above evidence;
                # severe on deep modes). Cold-side, infrequent (periodogram+OLS per
                # call) — same rationale as the planet↔AD swap above.
                if noise_swap && do_noise && !isempty(td.noise_exclusion_groups) &&
                   βs[t] > 0.3 && rand(trng) < noise_swap_rate
                    β = βs[t]
                    gi = rand(trng, 1:length(td.noise_exclusion_groups))
                    grp = td.noise_exclusion_groups[gi]
                    # The state move is cheap to retry (one likelihood per try) and
                    # each try is its own Metropolis-Hastings step, so a run of
                    # `noise_state_tries` of them is still exact.
                    use_posterior = posterior_noise_on && rand(trng) < noise_state_posterior_weight
                    use_sp = !use_posterior && sp_on && rand(trng) < noise_state_share &&
                             all(j -> j == 0 || sp_props[j] !== nothing, sp_grp_idx[gi])
                    cur = theta
                    for _try in 1:(use_sp ? noise_state_tries : 1)
                    # Component-wise MH with fixed mixture weights: the legacy
                    # kernel holds planet coordinates fixed (a singular measure).
                    # Its density must never be added to a joint continuous q.
                    counter = use_posterior ? 3 : use_sp ? 2 : 1
                    Threads.atomic_add!(sp_cnt[counter,t,1],1)
                    count_health!(1,t,step,w)
                    cand_s, lq_s = use_posterior ?
                        propose_noise_swap_posterior(cur,trng,grp,td.toggleable,posterior_noise) : use_sp ?
                        propose_noise_swap_state(cur, trng, grp, td.toggleable,
                            sp_props_for(sp_key(td_states[t, w]), gi)) :
                        propose_noise_swap(cur, trng, grp, td.toggleable; data=data)
                    if isfinite(lq_s)
                        Threads.atomic_add!(propose_ntd[t], 1)
                        lpc = spike_slab_log_prior(cand_s, strategy, inclusion_prior)
                        if isfinite(lpc)
                            lpc, llc = split_ref(lpc, cand_s, slot)
                            Threads.atomic_add!(n_evals_atomic, 1)
                            if isfinite(llc) && log(rand(trng)) <
                                    β * (llc - logL_arr[t, w]) +
                                    (lpc - logπ_arr[t, w]) + lq_s
                                @inbounds for (j, idx) in enumerate(unfrozen_idx)
                                    state[t, w, j] = cand_s.values[idx]
                                end
                                copyto!(td_states[t, w].noise_active,
                                         cand_s.td.noise_active)
                                logπ_arr[t, w] = lpc; logL_arr[t, w] = llc
                                Threads.atomic_add!(accept_ntd[t], 1); count_health!(2,t,step,w)
                                Threads.atomic_add!(sp_cnt[counter, t, 2], 1)
                                cur = cand_s
                            end
                        end
                    end
                    end
                    continue
                end

                # planets=false ⇒ every trans-dim move is a noise toggle; the
                # planet branch below must never fire (the planet set is fixed).
                attempt_noise = do_noise && (!td.planets || rand(trng) < 0.5)
                (attempt_noise || td.planets) || continue

                if attempt_noise
                    count_health!(1,t,step,w)
                    β = βs[t]

                    # Coordinate-M-H climb of a candidate's newborn noise
                    # params (burn-in mode-assembly; see the multi-try block).
                    # Mutates cand.values; returns the climbed (lp, ll).
                    function climb_newborn!(cand, nb::Int, lp0::Float64,
                                             ll0::Float64)
                        rbuf = thread_proposal[slot]
                        @inbounds for (j, idx) in enumerate(unfrozen_idx)
                            rbuf[j] = cand.values[idx]
                        end
                        cand_ll = ll0; cand_lp = lp0
                        for _ in 1:noise_refine_budget[nb]
                            for (jr, σ_add, ispos) in noise_refine_slots[nb]
                                old = rbuf[jr]
                                hast = 0.0
                                if ispos && old > 0
                                    nv = old * exp(0.2 * randn(trng))
                                    rbuf[jr] = nv
                                    hast = log(nv) - log(old)
                                else
                                    rbuf[jr] = old + σ_add * randn(trng)
                                end
                                lp2, ll2 = eval_bounded!(rbuf, cand.td, slot)
                                if isfinite(ll2) && log(rand(trng)) <
                                        β * (ll2 - cand_ll) +
                                        (lp2 - cand_lp) + hast
                                    cand_ll = ll2; cand_lp = lp2
                                else
                                    rbuf[jr] = old
                                end
                            end
                        end
                        @inbounds for (j, idx) in enumerate(unfrozen_idx)
                            cand.values[idx] = rbuf[j]
                        end
                        return (cand_lp, cand_ll)
                    end

                    # Within-exclusion-group SWAP (burn-in only, DB-free):
                    # kill the active group member and birth-climb another in
                    # ONE move. Without this, exclusion groups force a
                    # challenger model through the "none" valley — killing a
                    # FITTED incumbent costs hundreds in ln p at β ≈ 1, so
                    # whichever member assembles first is entrenched for the
                    # whole run regardless of which model the data prefer
                    # (measured: AD-only=1.000 with AGP never evaluated
                    # head-to-head). The swap judges challenger-at-fitted-
                    # quality vs incumbent-at-fitted-quality directly.
                    if in_burnin && β > 0.3 && n_birth_tries > 1 &&
                       rand(trng) < 0.5
                        dead, lq_death = propose_noise_death(theta, trng,
                                                              td.toggleable; data=data,
                                                              exclusion_groups = td.noise_exclusion_groups)
                        if isfinite(lq_death)
                            best_α = -Inf
                            best_nt = nothing
                            best_lp = -Inf; best_ll = -Inf
                            for _ in 1:n_birth_tries
                                cand, lqb = propose_noise_birth(dead, trng,
                                                  td.toggleable; data=data,
                                                  exclusion_groups = td.noise_exclusion_groups)
                                isfinite(lqb) || continue
                                lpc = spike_slab_log_prior(cand, strategy,
                                                             inclusion_prior)
                                isfinite(lpc) || continue
                                lpc, llc = split_ref(lpc, cand, slot)
                                Threads.atomic_add!(n_evals_atomic, 1)
                                isfinite(llc) || continue
                                αc = β * (llc - logL_arr[t, w]) +
                                     (lpc - logπ_arr[t, w]) + lqb + lq_death
                                if αc > best_α
                                    best_α = αc; best_nt = cand
                                    best_lp = lpc; best_ll = llc
                                end
                            end
                            if best_nt !== nothing
                                Threads.atomic_add!(propose_ntd[t], 1)
                                nb = findfirst(i -> best_nt.td.noise_active[i] &&
                                                    !td_states[t, w].noise_active[i],
                                                1:n_noise_slots)
                                if nb !== nothing && n_birth_refine > 0
                                    best_lp, best_ll = climb_newborn!(best_nt, nb,
                                                                        best_lp, best_ll)
                                    best_α = β * (best_ll - logL_arr[t, w]) +
                                             (best_lp - logπ_arr[t, w])
                                end
                                if log(rand(trng)) < best_α
                                    @inbounds for (j, idx) in enumerate(unfrozen_idx)
                                        state[t, w, j] = best_nt.values[idx]
                                    end
                                    copyto!(td_states[t, w].noise_active,
                                             best_nt.td.noise_active)
                                    logπ_arr[t, w] = best_lp
                                    logL_arr[t, w] = best_ll
                                    Threads.atomic_add!(accept_ntd[t], 1); count_health!(2,t,step,w)
                                end
                            end
                            continue
                        end
                    end

                    # Planet↔activity SWAP (burn-in only, DB-free): trade a planet
                    # for the activity model that absorbs its signal, in ONE move.
                    # A planet redundant with an activity model can't be killed by
                    # the standard death — at β≈1 dropping to Np−1 with nothing to
                    # cover the freed signal tanks logL, so the planet entrenches
                    # and a true null fakes a planet (measured: clean-indicator toy
                    # P(Np=0)=0 despite AD winning on evidence). Here we kill a
                    # planet and birth a noise model whose params are FIT to the
                    # freed residual (propose_noise_birth's OLS-informed AD sees the
                    # planet's signal once it's deactivated). Judged at
                    # β·ΔlogL+Δlogπ: Δlogπ removes the planet's param priors, so
                    # Occam favors the trade ONLY when the activity model is
                    # competitive — a REAL planet's large ΔL keeps it, a fake one
                    # (≈AD on logL) trades to AD and the chain reaches Np=0.
                    # `td.planets` guard: this kills a planet (Np→Np−1), so it must
                    # NOT fire when the planet count is fixed (planets=false, e.g. a
                    # noise-only model-selection run) — otherwise it leaks Np=0 states
                    # despite the freeze. (The sibling swap at ~line 714 is already
                    # td.planets-gated; this one was missed.)
                    if td.planets && in_burnin && β > 0.3 && n_birth_tries > 1 &&
                       theta.td.n_planets_active > 0 && rand(trng) < 0.5
                        dead, lq_pd = propose_planet_death(theta, trng)
                        if isfinite(lq_pd)
                            kd = findfirst(k -> theta.td.planet_active[k] &&
                                                !dead.td.planet_active[k], 1:max_k)
                            offset_shift && _td_shift_rv_offsets!(dead, theta, kd, data, 1.0)
                            Threads.atomic_add!(pswap_prop, 1)
                            count_health!(3,t,step,w)
                            best_α = -Inf; best_nt = nothing
                            best_lp = -Inf; best_ll = -Inf
                            for _ in 1:n_birth_tries
                                cand, lq_nb = propose_noise_birth(dead, trng,
                                                  td.toggleable; data=data,
                                                  exclusion_groups = td.noise_exclusion_groups)
                                isfinite(lq_nb) || continue
                                lpc = spike_slab_log_prior(cand, strategy, inclusion_prior)
                                isfinite(lpc) || continue
                                lpc, llc = split_ref(lpc, cand, slot)
                                Threads.atomic_add!(n_evals_atomic, 1)
                                isfinite(llc) || continue
                                αc = β * (llc - logL_arr[t, w]) +
                                     (lpc - logπ_arr[t, w]) + lq_nb + lq_pd
                                if αc > best_α
                                    best_α = αc; best_nt = cand
                                    best_lp = lpc; best_ll = llc
                                end
                            end
                            if best_nt !== nothing
                                Threads.atomic_add!(propose_ntd[t], 1)
                                nb = findfirst(i -> best_nt.td.noise_active[i] &&
                                                    !td_states[t, w].noise_active[i],
                                                1:n_noise_slots)
                                if nb !== nothing && n_birth_refine > 0
                                    best_lp, best_ll = climb_newborn!(best_nt, nb,
                                                                        best_lp, best_ll)
                                    best_α = β * (best_ll - logL_arr[t, w]) +
                                             (best_lp - logπ_arr[t, w])
                                end
                                if log(rand(trng)) < best_α
                                    @inbounds for (j, idx) in enumerate(unfrozen_idx)
                                        state[t, w, j] = best_nt.values[idx]
                                    end
                                    # full td copy — BOTH a planet death and a noise birth
                                    copy_into!(td_states[t, w], best_nt.td)
                                    logπ_arr[t, w] = best_lp
                                    logL_arr[t, w] = best_ll
                                    Threads.atomic_add!(accept_ntd[t], 1); count_health!(2,t,step,w)
                                    Threads.atomic_add!(pswap_acc, 1)
                                    count_health!(4,t,step,w)
                                end
                            end
                            continue
                        end
                    end

                    do_nbirth = rand(trng) < 0.5

                    # Burn-in multi-try for NOISE births (mirrors the planet
                    # block): a single prior draw of a 12-param activity model
                    # is never competitive, so propose `n_birth_tries`
                    # candidates and keep the best by tempered acceptance.
                    # DB-free since burn-in is discarded; the single-draw path
                    # below remains the DB-correct sampling kernel.
                    if do_nbirth && n_birth_tries > 1 && in_burnin && β > 0.3
                        best_α = -Inf
                        best_nt = nothing
                        best_lp = -Inf; best_ll = -Inf; best_lq = -Inf
                        for _ in 1:n_birth_tries
                            cand, lqc = propose_noise_birth(theta, trng,
                                              td.toggleable; data=data,
                                              exclusion_groups = td.noise_exclusion_groups)
                            isfinite(lqc) || continue
                            lpc = spike_slab_log_prior(cand, strategy,
                                                         inclusion_prior)
                            isfinite(lpc) || continue
                            lpc, llc = split_ref(lpc, cand, slot)
                            Threads.atomic_add!(n_evals_atomic, 1)
                            isfinite(llc) || continue
                            αc = β * (llc - logL_arr[t, w]) +
                                 (lpc - logπ_arr[t, w]) + lqc
                            if αc > best_α
                                best_α = αc; best_nt = cand
                                best_lp = lpc; best_ll = llc; best_lq = lqc
                            end
                        end
                        best_nt === nothing && continue
                        Threads.atomic_add!(propose_ntd[t], 1)

                        # Pre-accept CLIMB (burn-in only ⇒ no DB obligation).
                        # Planet multi-try sees competitive candidates because
                        # planet births are data-informed (BLS/LS-seeded);
                        # noise births are BLIND prior draws, and best-of-N in
                        # 12-D is still nowhere near the mode — judged at the
                        # drawn config the accept bar is never reached and
                        # post-accept refinement never runs. So climb the
                        # selected candidate's newborn params with coordinate
                        # M-H FIRST, then decide acceptance on the climbed
                        # config: survival reflects the model's fitted
                        # quality, not the luck of the draw.
                        nb = findfirst(i -> best_nt.td.noise_active[i] &&
                                            !td_states[t, w].noise_active[i],
                                        1:n_noise_slots)
                        if nb !== nothing && n_birth_refine > 0
                            best_lp, best_ll = climb_newborn!(best_nt, nb,
                                                                best_lp, best_ll)
                            best_α = β * (best_ll - logL_arr[t, w]) +
                                     (best_lp - logπ_arr[t, w]) + best_lq
                        end

                        if log(rand(trng)) < best_α
                            @inbounds for (j, idx) in enumerate(unfrozen_idx)
                                state[t, w, j] = best_nt.values[idx]
                            end
                            copyto!(td_states[t, w].noise_active,
                                     best_nt.td.noise_active)
                            logπ_arr[t, w] = best_lp
                            logL_arr[t, w] = best_ll
                            Threads.atomic_add!(accept_ntd[t], 1); count_health!(2,t,step,w)
                        end
                        continue
                    end

                    # ANNEALED birth (post-burn-in too). `climb_newborn!` above
                    # relaxes a newborn before judging it — the right idea — but is
                    # confined to burn-in because done naively it is not reversible.
                    # The bridged version accumulates the relaxation's work into the
                    # acceptance ratio, so the same idea is admissible in the
                    # sampling phase, where the occupancy is actually measured.
                    # n_noise_bridge = 1 recovers the ordinary single-draw birth.
                    if do_nbirth && n_noise_bridge > 1
                        _ll(x) = last(split_ref(spike_slab_log_prior(x, strategy,
                                                    inclusion_prior), x, slot))
                        _lp(x) = spike_slab_log_prior(x, strategy, inclusion_prior)
                        cand_a, acc_a, ll_a = propose_noise_birth_annealed(
                            theta, trng, td.toggleable, _ll, _lp; data=data,
                            exclusion_groups = td.noise_exclusion_groups,
                            beta = β, n_bridge = n_noise_bridge,
                            n_relax = n_noise_relax,
                            ll_current = logL_arr[t, w],
                            lp_current = logπ_arr[t, w])
                        isfinite(acc_a) || continue
                        Threads.atomic_add!(propose_ntd[t], 1)
                        Threads.atomic_add!(n_evals_atomic, 1)
                        if log(rand(trng)) < acc_a
                            lp_a = _lp(cand_a)
                            @inbounds for (j, idx) in enumerate(unfrozen_idx)
                                state[t, w, j] = cand_a.values[idx]
                            end
                            copyto!(td_states[t, w].noise_active,
                                     cand_a.td.noise_active)
                            logπ_arr[t, w] = lp_a; logL_arr[t, w] = ll_a
                            Threads.atomic_add!(accept_ntd[t], 1); count_health!(2,t,step,w)
                        end
                        continue
                    end

                    # The reverse of the annealed birth is the annealed death
                    # (the same bridge run backwards). Pairing it with the
                    # instantaneous death below made the pair irreversible: the
                    # birth enjoyed the bridge and the death did not, so the
                    # bridged models were over-occupied.
                    if !do_nbirth && n_noise_bridge > 1
                        _lld(x) = last(split_ref(spike_slab_log_prior(x, strategy,
                                                     inclusion_prior), x, slot))
                        _lpd(x) = spike_slab_log_prior(x, strategy, inclusion_prior)
                        cand_d, acc_d, ll_d = propose_noise_death_annealed(
                            theta, trng, td.toggleable, _lld, _lpd; data=data,
                            exclusion_groups = td.noise_exclusion_groups,
                            beta = β, n_bridge = n_noise_bridge,
                            n_relax = n_noise_relax,
                            ll_current = logL_arr[t, w],
                            lp_current = logπ_arr[t, w])
                        isfinite(acc_d) || continue
                        Threads.atomic_add!(propose_ntd[t], 1)
                        Threads.atomic_add!(n_evals_atomic, 1)
                        if log(rand(trng)) < acc_d
                            lp_d = _lpd(cand_d)
                            @inbounds for (j, idx) in enumerate(unfrozen_idx)
                                state[t, w, j] = cand_d.values[idx]
                            end
                            copyto!(td_states[t, w].noise_active,
                                     cand_d.td.noise_active)
                            logπ_arr[t, w] = lp_d; logL_arr[t, w] = ll_d
                            Threads.atomic_add!(accept_ntd[t], 1); count_health!(2,t,step,w)
                        end
                        continue
                    end

                    new_theta, log_q = do_nbirth ?
                        propose_noise_birth(theta, trng, td.toggleable; data=data,
                                              exclusion_groups = td.noise_exclusion_groups) :
                        propose_noise_death(theta, trng, td.toggleable; data=data,
                                              exclusion_groups = td.noise_exclusion_groups)
                    isfinite(log_q) || continue
                    Threads.atomic_add!(propose_ntd[t], 1)
                    # MUST be the same prior function the rest of the sampler
                    # stores in logπ_arr (eval_bounded!, planet moves, refinement
                    # all use spike_slab_log_prior). The previous log_prior(...)
                    # call here dropped the planet-indicator Bernoulli terms, so
                    # every noise toggle carried a spurious −max_k·log(p_incl)
                    # offset AND an accepted toggle stored the convention-less
                    # value, biasing the NEXT within-model move too.
                    new_log_pi = spike_slab_log_prior(new_theta, strategy,
                                                        inclusion_prior)
                    isfinite(new_log_pi) || continue
                    new_log_pi, new_log_L = split_ref(new_log_pi, new_theta, slot)
                    Threads.atomic_add!(n_evals_atomic, 1)
                    isfinite(new_log_L) || continue

                    log_α = β * (new_log_L - logL_arr[t, w]) +
                            (new_log_pi - logπ_arr[t, w]) + log_q
                    if log(rand(trng)) < log_α
                        nb = do_nbirth ?
                            findfirst(i -> new_theta.td.noise_active[i] &&
                                           !td_states[t, w].noise_active[i],
                                       1:n_noise_slots) : nothing
                        @inbounds for (j, idx) in enumerate(unfrozen_idx)
                            state[t, w, j] = new_theta.values[idx]
                        end
                        copyto!(td_states[t, w].noise_active,
                                 new_theta.td.noise_active)
                        logπ_arr[t, w] = new_log_pi
                        logL_arr[t, w] = new_log_L
                        Threads.atomic_add!(accept_ntd[t], 1); count_health!(2,t,step,w)
                        # Post-birth refinement, burn-in only: a climb applied to accepted births alone
                        # is not part of any reversible kernel (it moves the
                        # newborns, never the planets a death is judged on), so
                        # in the sampling phase it biases the occupancy toward
                        # the richer state.
                        in_burnin && do_nbirth && n_birth_refine > 0 && β > 0.3 &&
                            nb !== nothing &&
                            refine_noise_birth!(t, w, nb, β, slot, trng)
                    end
                    continue
                end

                n_active = theta.td.n_planets_active
                p_birth, _ = _birth_death_probs(n_active, max_k)
                do_birth = rand(trng) < p_birth

                # Draw the configured family for either direction of the move.
                # InformedBirth is RV-only; JointInformedBirth also uses BLS.
                # Each informed birth pairs with the generic uniform death
                # carrying that strategy's reverse density. MoMS pairs with its
                # deterministic death. The spike-and-slab prior always uses the
                # MoMS `strategy`, independently of the proposal family.
                # Informed moves run only at β > 0.3; hotter rungs use the blind
                # strategies (or MoMS). These weights depend only on temperature
                # and are identical for the paired birth and death kernels.
                use_informed = informed_birth_fraction > 0.0 && βs[t] > 0.3 &&
                                rand(trng) < informed_birth_fraction
                chosen_strategy = use_informed ?
                    _pick_informed_birth(informed_births, informed_w, trng) :
                    _pick_blind_birth(blind_births, blind_w, strategy, trng)
                proposal_kw = use_informed ?
                    (; data, proposal_cache = birth_proposals[task_idx]) : (; data)
                β = βs[t]

                count_health!(3,t,step,w)

                # (1)+(2) Generous multi-try exploration, BURN-IN ONLY (discarded, so
                # no detailed-balance obligation — this just initializes the ensemble
                # at the high-evidence modes; the post-burn-in chain samples DB-
                # correctly from there). A single birth proposal lands the new planet
                # at a rough config that usually misses its sharp transit mode; here
                # we propose `n_birth_tries` candidates and keep the best by tempered
                # acceptance, so real planets (huge ΔlogL) reliably get birthed and,
                # across the ensemble, the Np+1 modes get populated. Refinement then
                # climbs the winner. Self-contained: the single-try path below is
                # left exactly as-is for deaths and for post-burn-in sampling.
                # Multi-try only where it pays: burn-in (no DB obligation) and the
                # cold side — at β ≲ 0.3 the tempered selection inverts (picks the
                # candidate LEAST likely under the proposal) and burns 12× evals.
                if do_birth && n_birth_tries > 1 && in_burnin && β > 0.3
                    best_α = -Inf; best_nt = nothing; best_lp = -Inf
                    best_ll = -Inf; best_k = 0
                    trial_record(loga) = _log_transdim_move(move_writer.mode,β) && push!(move_logs[task_idx],
                        TransDimMove(step,t,w,β,true,:birth_trial,n_active,n_active+1,
                            isnan(loga) ? 0. : exp(min(0.,loga)),false,p_birth))
                    for _ in 1:n_birth_tries
                        cand, lqc = propose_planet_birth(theta, trng, chosen_strategy; proposal_kw...)
                        if !isfinite(lqc)
                            trial_record(-Inf)
                            continue
                        end
                        kc = 0
                        for k in 1:max_k
                            if theta.td.planet_active[k] != cand.td.planet_active[k]
                                kc = k; break
                            end
                        end
                        if kc == 0
                            trial_record(-Inf)
                            continue
                        end
                        if posterior_mix
                            lqc=_posterior_mix_ratio(theta,cand,kc,true,
                                blind_births,blind_w,informed_birth_fraction,informed_births,informed_w,
                                strategy,data,trng,birth_proposals[task_idx],β;chosen_strategy)
                        end
                        # the sort may have moved the newborn off the bit-flip slot
                        nuisance_ids=_birth_nuisance_ids(chosen_strategy,kc)
                        kc = _newborn_slot(theta, cand, kc)
                        offset_shift && _td_shift_rv_offsets!(cand, cand, kc, data, -1.0;exclude=nuisance_ids)
                        lpc = spike_slab_log_prior(cand, strategy, inclusion_prior)
                        if !isfinite(lpc)
                            trial_record(-Inf)
                            continue
                        end
                        lpc, llc = split_ref(lpc, cand, slot)
                        Threads.atomic_add!(n_evals_atomic, 1)
                        if !isfinite(llc)
                            trial_record(-Inf)
                            continue
                        end
                        if td_debug
                            _td_debug!(true, step, t, planet_P(cand, kc), 4,
                                        llc - logL_arr[t, w])
                            # cold-temp candidate anatomy: rr (code 5) + time
                            # anchor (code 6), keyed by the same P for filtering
                            blkc = theta.params.layout.planet_blocks[kc]
                            if t <= 2 && has_geometry(blkc)
                                _td_debug!(true, step, t, planet_P(cand, kc), 5,
                                            Float64(cand.values[blkc.r]))
                                _td_debug!(true, step, t, planet_P(cand, kc), 6,
                                            Float64(cand.values[blkc.t]))
                            end
                        end
                        αc = β * (llc - logL_arr[t, w]) + (lpc - logπ_arr[t, w]) + lqc
                        trial_record(αc)
                        if αc > best_α
                            best_α = αc; best_nt = cand; best_lp = lpc
                            best_ll = llc; best_k = kc
                        end
                    end
                    best_nt === nothing && continue
                    Threads.atomic_add!(propose_td[best_k], 1)
                    Threads.atomic_add!(propose_pb[t], 1)   # multi-try is birth-only
                    td_debug && _td_debug!(true, step, t, planet_P(best_nt, best_k), 3,
                                            best_ll - logL_arr[t, w])
                    multi_accepted = log(rand(trng)) < best_α
                    _log_transdim_move(move_writer.mode,βs[t]) && push!(move_logs[task_idx],_transdim_move(step,t,w,βs[t],true,true,
                        n_active,max_k,best_α,multi_accepted))
                    if multi_accepted
                        @inbounds for (j, idx) in enumerate(unfrozen_idx)
                            state[t, w, j] = best_nt.values[idx]
                        end
                        copyto!(td_states[t, w].planet_active, best_nt.td.planet_active)
                        td_states[t, w].n_planets_active = best_nt.td.n_planets_active
                        logπ_arr[t, w] = best_lp; logL_arr[t, w] = best_ll
                        observe_state(:birth, t, w; planet = best_k)
                        Threads.atomic_add!(accept_td[best_k], 1)
                        Threads.atomic_add!(accept_pb[t], 1); count_health!(4,t,step,w)
                        td_debug && _td_debug!(true, step, t, planet_P(best_nt, best_k), 1)
                        n_birth_refine > 0 && β > 0.3 &&
                            refine_birth!(t, w, best_k, β, slot, trng)
                    end
                    continue
                end

                # Each birth strategy pairs with its own death, which carries
                # that birth's density at the killed values.
                new_theta, log_q = if do_birth
                    propose_planet_birth(theta, trng, chosen_strategy; proposal_kw...)
                elseif posterior_mix
                    # Slot-only components share the generic uniform death.
                    # A joint component additionally replaces its nuisance
                    # block; the ratio below sums densities on that same block.
                    if chosen_strategy isa PosteriorInformedBirth && !isempty(chosen_strategy.nuisance_indices)
                        propose_planet_death(theta,trng,chosen_strategy;data)
                    else
                        propose_planet_death(theta, trng; data)
                    end
                else
                    propose_planet_death(theta, trng, chosen_strategy; proposal_kw...)
                end
                record_move(loga, accepted) = _log_transdim_move(move_writer.mode,βs[t]) && push!(move_logs[task_idx],
                    _transdim_move(step,t,w,βs[t],step<=b_end,do_birth,n_active,max_k,loga,accepted))
                if !isfinite(log_q)
                    record_move(-Inf,false)
                    continue
                end

                # Identify touched planet slot. For births the insertion sort may
                # have moved the newborn's params off the bit-flip slot; deaths
                # keep the bit-diff slot (the killed params lived there).
                k_touched = 0
                for k in 1:max_k
                    if theta.td.planet_active[k] != new_theta.td.planet_active[k]
                        k_touched = k
                        break
                    end
                end
                k_touched == 0 && continue
                if posterior_mix
                    log_q = _posterior_mix_ratio(do_birth ? theta : new_theta,
                        do_birth ? new_theta : theta,k_touched,do_birth,
                        blind_births,blind_w,informed_birth_fraction,informed_births,informed_w,
                        strategy,data,trng,birth_proposals[task_idx],βs[t];chosen_strategy)
                end
                nuisance_ids=_birth_nuisance_ids(chosen_strategy,k_touched)
                do_birth && (k_touched = _newborn_slot(theta, new_theta, k_touched))
                offset_shift && _td_shift_rv_offsets!(new_theta,
                    do_birth ? new_theta : theta, k_touched, data, do_birth ? -1.0 : 1.0;exclude=nuisance_ids)

                new_log_pi = spike_slab_log_prior(new_theta, strategy,
                                                    inclusion_prior)
                if !isfinite(new_log_pi)
                    Threads.atomic_add!(propose_td[k_touched], 1)
                    Threads.atomic_add!((do_birth ? propose_pb : propose_pd)[t], 1)
                    record_move(-Inf,false)
                    continue
                end

                new_log_pi, new_log_L = split_ref(new_log_pi, new_theta, slot)
                Threads.atomic_add!(n_evals_atomic, 1)
                Threads.atomic_add!(propose_td[k_touched], 1)
                Threads.atomic_add!((do_birth ? propose_pb : propose_pd)[t], 1)
                if !isfinite(new_log_L)
                    record_move(-Inf,false)
                    continue
                end

                β = βs[t]
                log_α = β * (new_log_L - logL_arr[t, w]) +
                        (new_log_pi - logπ_arr[t, w]) + log_q
                move_accepted = log(rand(trng)) < log_α
                record_move(log_α,move_accepted)
                if move_accepted
                    # Accept — copy new_theta into walker storage
                    @inbounds for (j, idx) in enumerate(unfrozen_idx)
                        state[t, w, j] = new_theta.values[idx]
                    end
                    copyto!(td_states[t, w].planet_active,
                             new_theta.td.planet_active)
                    td_states[t, w].n_planets_active = new_theta.td.n_planets_active
                    logπ_arr[t, w] = new_log_pi
                    logL_arr[t, w] = new_log_L
                    observe_state(do_birth ? :birth : :death, t, w; planet = k_touched)
                    Threads.atomic_add!(accept_td[k_touched], 1)
                    Threads.atomic_add!((do_birth ? accept_pb : accept_pd)[t], 1); count_health!(4,t,step,w)
                    td_debug && _td_debug!(true, step, t,
                        do_birth ? planet_P(new_theta, k_touched) :
                                   planet_P(theta, k_touched),
                        do_birth ? 1 : 2)

                    # (3) Post-birth refinement. A freshly-birthed planet sits at a
                    # rough (BLS-seeded) config and CANNOT be refined by the stretch
                    # move — its only valid partners would need the same planet
                    # active, and at birth there are none. So climb it to its mode
                    # here with a few within-model RWM sweeps on JUST the new
                    # planet's params. Once at the mode it is self-protecting: a
                    # later stretch/death that degrades it fails its own M-H.
                    # Refinement gated to the cold side (β > 0.3): hot junk births
                    # don't merit the per-slot eval cost, and hot chains explore
                    # via the standard moves anyway.
                    # Burn-in only (see `refine_noise_birth!`): each step is
                    # within-model M-H, but a climb applied to accepted births
                    # alone is not a reversible kernel and in the sampling phase
                    # it pushes the occupancy toward the richer state.
                    in_burnin && do_birth && n_birth_refine > 0 && β > 0.3 &&
                        refine_birth!(t, w, k_touched, β, slot, trng)
                end
            end
        end
    end

    # NP_TRACE: locate where planets=false leaks an Np<max_k state.
    _np_trace = haskey(ENV, "NP_TRACE")
    _np0() = count(s -> s.n_planets_active < max_k, td_states)
    _np_prev = Ref(_np0())
    function _np_chk(label, step)
        _np_trace || return
        c = _np0()
        (c > _np_prev[] && step <= 200) &&
            println("[NP_TRACE] Np<max $(_np_prev[])→$c  step=$step  AFTER $label")
        _np_prev[] = c
    end
    _np_trace && println("[NP_TRACE] td.planets=$(td.planets) max_k=$max_k " *
                          "post-init Np<max=$(_np0())/$(length(td_states))")

    pb = ProgressBar("td-pt_emcee"; total = n_steps, enabled = show_progress,
                     start = step0)

    # --- Live convergence readout + optional run-until-converged ------
    # (the gating set is described at `_td_convergence`)
    _sci_names = science_params === nothing ?
        String[nm for nm in layout.unfrozen_names if occursin(r"_k\d+$", nm) || nm == "rho_s"] :
        science_params
    gate_set = Symbol[:n_planets; Symbol.(_sci_names)]
    diag_cols = vcat(Symbol.(layout.unfrozen_names), [:n_planets],
                     [Symbol("planet_active_$k") for k in 1:max_k],
                     [Symbol("noise_active_$(nm_idx)") for nm_idx in noise_toggle_idx])
    diag_cadence = diag_every > 0 ? diag_every : max(200, n_steps ÷ 40)
    rhat_str = "—"; ess_str = "—"
    conv_run = 0; converged_at = 0
    sc = StopControl(; max_seconds, max_evals, stop_file)
    stop_reason = "steps"; stop_step = 0
    cur_step = 0; step_keep0 = 0
    # The extended burn-in (`extend_burnin`, src/samplers/burnin_extend.jl): the
    # steps up to `b_end` are burn-in; as in `sample_pt_emcee`.
    ext_on = _burnin_ext_on("transdim_pt_emcee", extend_burnin, prune_stranded)
    b_cap = _burnin_cap(n_burnin, n_steps, max_burnin)
    b_end = n_burnin; b_last = 0; b_passes = 0

    # --- Resume: put the saved run back exactly as it stopped ----------
    # In place throughout: the closures above captured these arrays (and the
    # TransDimStates, and the MoMS strategy), and rebinding a captured variable
    # would box it. The per-step atomic tallies are zero between steps, so they
    # carry nothing; the swap diagnostics are cumulative and do.
    if ck !== nothing
        state .= ck.state; logπ_arr .= ck.logπ; logL_arr .= ck.logL; βs .= ck.betas
        foreach(copy_into!, td_states, ck.td_states)
        copy!(rng_master, ck.rng_master)
        foreach(copy!, rngs_h1, ck.rngs_h1); foreach(copy!, rngs_h2, ck.rngs_h2)
        foreach(copy!, rngs_td, ck.rngs_td); foreach(copy!, rngs_flip, ck.rngs_flip)
        foreach(copy!, rngs_slide, ck.rngs_slide)
        if pj_plan !== nothing
            foreach(copy!, rngs_pj, ck.rngs_pj)
            pj_plan.setups .= ck.pj_setups
            pj_proposed .= ck.pj_proposed; pj_accepted .= ck.pj_accepted
        end
        foreach((a, b) -> a .= b, strategy.off_values, ck.moms_off_values)
        foreach((a, b) -> a .= b, strategy.scales, ck.moms_scales)
        adapt_n_attempts .= ck.adapt_n_attempts; adapt_n_accepts .= ck.adapt_n_accepts
        noise_refine_budget .= ck.noise_refine_budget
        accept_within .= ck.accept_within; propose_within .= ck.propose_within
        accept_swap .= ck.accept_swap; propose_swap .= ck.propose_swap
        accept_transdim .= ck.accept_transdim; propose_transdim .= ck.propose_transdim
        accept_noise_transdim .= ck.accept_noise_transdim
        propose_noise_transdim .= ck.propose_noise_transdim
        planet_birth_proposed .= ck.planet_birth_proposed
        planet_birth_accepted .= ck.planet_birth_accepted
        planet_death_proposed .= ck.planet_death_proposed
        planet_death_accepted .= ck.planet_death_accepted
        flip_proposed .= ck.flip_proposed; flip_accepted .= ck.flip_accepted
        slide_proposed .= ck.slide_proposed; slide_accepted .= ck.slide_accepted
        hasproperty(ck, :de_proposed) && (de_proposed .= ck.de_proposed;
                                          de_accepted .= ck.de_accepted)
        pruned .= ck.pruned
        _prune_restore!(prune_mem, ck)
        n_evals_atomic[] = ck.n_evals::Int
        for (a, v) in zip((pswap_prop, pswap_acc, pn_prop, pn_acc, np_prop, np_acc),
                          ck.swap_diag)
            a[] = v::Int
        end
        _history_restore!(β_hist, ck.β_hist, step0)
        _history_restore!(swap_hist, ck.swap_hist, step0)
        # swap counts of the ladder window in progress (absent in older checkpoints)
        hasproperty(ck, :lad_acc) && (lad_acc .= ck.lad_acc; lad_prop .= ck.lad_prop)
        _history_restore!(smd_hist, ck.smd_hist, step0)
        keep_idx = ck.keep_idx::Int
        convergence_stop &&
            (conv_run = _stop_fit_resume(ck, rhat_threshold, tail_ess_threshold;
                                         policy = :fit_health_discrete_v4))
        for f in fieldnames(EvidenceAccumulator)
            setfield!(evidence_acc, f, getfield(ck.evidence, f))
        end
        # Windows the saved walkers live in (moved by the burn-in re-cut).
        _restore_windows!(params, ck.windows, (target.transform,))
        merge!(recut_moved, ck.recut_moved)
        b_end, b_last, b_passes = _burnin_resume(ck, step0, n_burnin, b_cap, ext_on)
        _swap_kept_restore!(accept_swap_s, propose_swap_s, ck, swap_hist, b_end, step0,
                            n_walkers_eff)
        _evidence_blocks_restore!(ev_blocks, ck, evidence_acc, b_end)
        # The spin-flip axis the saved walkers were canonicalised by (src/circular.jl).
        hasproperty(ck, :spin_axis) && (params.layout.spin_axis .= ck.spin_axis)
        # Establish walker ownership even when a checkpoint contains aliased
        # contexts, dictionaries or peak entries. Copy each walker separately:
        # deepcopy of the whole vector would preserve cross-walker aliases.
        for i in eachindex(birth_proposals)
            birth_proposals[i] = deepcopy(ck.birth_proposals[i])
        end
        if hasproperty(ck,:health_initial)
            health_initial = deepcopy(ck.health_initial)
            health_left = deepcopy(ck.health_left)
            health_arrivals = deepcopy(ck.health_arrivals)
            for i in eachindex(health_rungs); health_rungs[i][] = ck.health_rungs[i]; end
        else
            # An old checkpoint has no record of the original walker masks.
            health_initial = nothing
            for t in 1:n_temps
                health_rungs[1,t][] = ck.propose_noise_transdim[t]
                health_rungs[2,t][] = ck.accept_noise_transdim[t]
                health_rungs[3,t][] = ck.planet_birth_proposed[t] + ck.planet_death_proposed[t]
                health_rungs[4,t][] = ck.planet_birth_accepted[t] + ck.planet_death_accepted[t]
            end
            health_left = Dict{String,Any}("noise_switch"=>nothing,"planet_switch"=>nothing)
        end
        if hasproperty(ck,:discrete_cold)
            discrete_cold .= ck.discrete_cold
            last_sp_cold .= ck.last_sp_cold
            hasproperty(ck,:state_cold) && (state_cold .= ck.state_cold)
        end
        if hasproperty(ck,:noise_switch_counts)
            for i in eachindex(sp_cnt); sp_cnt[i][]=ck.noise_switch_counts[i]; end
        end
        if hasproperty(ck, :noise_state)
            copyto!(sp_props, ck.noise_state.props)
            merge!(sp_buf, ck.noise_state.buf); merge!(sp_n, ck.noise_state.n)
            hasproperty(ck.noise_state, :kprops) && merge!(sp_kprops, ck.noise_state.kprops)
            # (a checkpoint from before the per-configuration ensembles keeps
            # its ensembles out: they are rebuilt at the next refit)
            hasproperty(ck.noise_state, :ens) && ck.noise_state.ens isa typeof(sp_ens) &&
                (merge!(sp_ens, ck.noise_state.ens);
                 sp_ens_calls[] = ck.noise_state.ens_calls)
        end
        n_done = step0
        # Past the release, the saved walkers carry their own values.
        if hasproperty(ck, :hold_on)
            ck.hold_on || fill!(is_held, false)
            hold_med[] = ck.hold_med
        else
            step0 >= hold.step && fill!(is_held, false)
        end
    end
    # All resume fields have been restored; release the saved draw buffers.
    if _state_observer !== nothing
        for t in 1:n_temps, w in 1:n_walkers_eff
            observe_state(resume ? :resume : :initial, t, w)
        end
    end
    ck = nothing
    resume && GC.gc()   # the restored draws are the size of the run; free them before it allocates more
    last_ck = time()
    show_progress && any(is_held) &&
        _burnin_hold_info("td-pt_emcee", hold, params, n_burnin)

    # An InterruptException after burn-in ends production at the last step that
    # was fully recorded (the step it landed in is dropped whole); before that,
    # or with nothing recorded, it aborts the run.
    try
    for step in (step0 + 1):n_steps
        held = _sigint_hold()   # an interrupt is thrown when the step ends
        try
        cur_step = step; step_keep0 = keep_idx
        if step > b_end
            for ctx in birth_proposals
                ctx.frozen = true
            end
        end
        if pj_plan !== nothing && _period_jump_refresh_due(step, b_end)
            _td_period_jump_refresh!(pj_plan, pj_ref, state, td_states, logπ_arr,
                                     logL_arr, unfrozen_idx, data)
        end
        do_half_step!(tasks_h1, :h1); _np_chk("h1", step)
        do_half_step!(tasks_h2, :h2); _np_chk("h2", step)
        if !isempty(flips)
            Threads.atomic_add!(n_evals_atomic,
                _node_flip_sweep!(flip_eval, state, logπ_arr, logL_arr, βs, flips,
                                  params, node_flip, rngs_flip, thread_proposal,
                                  flip_prop_temp, flip_acc_temp;
                                  eligible = flip_eligible))
            @inbounds for t in 1:n_temps
                flip_proposed[t] += Threads.atomic_xchg!(flip_prop_temp[t], 0)
                flip_accepted[t] += Threads.atomic_xchg!(flip_acc_temp[t],  0)
            end
            _np_chk("node_flip", step)
        end
        if !isempty(slides)
            Threads.atomic_add!(n_evals_atomic,
                _lambda_slide_sweep!(flip_eval, state, logπ_arr, logL_arr, βs,
                                     slides, params, lambda_slide,
                                     lambda_slide_sigma, rngs_slide,
                                     thread_proposal, slide_prop_temp,
                                     slide_acc_temp; eligible = slide_eligible))
            @inbounds for t in 1:n_temps
                slide_proposed[t] += Threads.atomic_xchg!(slide_prop_temp[t], 0)
                slide_accepted[t] += Threads.atomic_xchg!(slide_acc_temp[t],  0)
            end
            _np_chk("lambda_slide", step)
        end
        if pj_plan !== nothing
            Threads.atomic_add!(n_evals_atomic,
                _td_period_jump_sweep!(flip_eval, state, td_states, logπ_arr, logL_arr,
                    βs, pj_plan, data, p_pj, rngs_pj, thread_proposal, pj_thetas,
                    unfrozen_idx, offset_shift, pj_prop_temp, pj_acc_temp;
                    observe = _state_observer === nothing ? nothing : observe_state))
            for j in eachindex(pj_proposed)
                pj_proposed[j] += Threads.atomic_xchg!(pj_prop_temp[j], 0)
                pj_accepted[j] += Threads.atomic_xchg!(pj_acc_temp[j], 0)
            end
            _np_chk("period_jump", step)
        end
        do_transdim_step!(step); _np_chk("transdim", step)
        if sp_on && step <= n_burnin
            step % 5 == 0 && sp_collect!()
            (step == n_burnin ÷ 2 || step == (3 * n_burnin) ÷ 4 || step == n_burnin) && sp_refit!()
        end

        @inbounds for t in 1:n_temps
            propose_within[t] += Threads.atomic_xchg!(propose_temp[t], 0)
            accept_within[t]  += Threads.atomic_xchg!(accept_temp[t],  0)
            de_proposed[t]    += Threads.atomic_xchg!(de_prop_temp[t], 0)
            de_accepted[t]    += Threads.atomic_xchg!(de_acc_temp[t],  0)
        end
        @inbounds for t in 1:n_temps
            propose_noise_transdim[t] += Threads.atomic_xchg!(propose_ntd[t], 0)
            accept_noise_transdim[t]  += Threads.atomic_xchg!(accept_ntd[t],  0)
        end
        sp_cold = [sum(sp_cnt[m,1,c][] for m in 1:3) for c in 1:2]
        if step>b_end
            state_cold .+= sp_cold-last_sp_cold
        end
        last_sp_cold .= sp_cold
        discrete_cold .+= [Threads.atomic_xchg!(h,0) for h in health_step]
        @inbounds for t in 1:n_temps
            planet_birth_proposed[t] += Threads.atomic_xchg!(propose_pb[t], 0)
            planet_birth_accepted[t] += Threads.atomic_xchg!(accept_pb[t],  0)
            planet_death_proposed[t] += Threads.atomic_xchg!(propose_pd[t], 0)
            planet_death_accepted[t] += Threads.atomic_xchg!(accept_pd[t],  0)
        end
        @inbounds for k in 1:max_k
            window_props = Threads.atomic_xchg!(propose_td[k], 0)
            window_accs  = Threads.atomic_xchg!(accept_td[k],  0)
            propose_transdim[k] += window_props
            accept_transdim[k]  += window_accs
            if step <= n_burnin
                adapt_n_attempts[k] += window_props
                adapt_n_accepts[k]  += window_accs
            end
        end
        # Apply Robbins-Monro scale adaptation every `adapt_window`
        # burn-in steps. Skip post-burnin to preserve detailed balance.
        if step <= n_burnin && step % adapt_window == 0
            _adapt_moms_scales!(strategy, adapt_n_attempts, adapt_n_accepts,
                                  target_birth_accept, step, n_burnin)
            _td_match_moms_groups!(strategy, params)
            fill!(adapt_n_attempts, 0)
            fill!(adapt_n_accepts,  0)
        end

        health_departures!()

        # ---- Temperature swap (serial; same-walker swap is fine since
        # the indicator state is part of the walker we swap) ------------
        window_accs  = zeros(Int, n_temps - 1)
        window_props = zeros(Int, n_temps - 1)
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
                    if t == 1
                        for key in ("noise_switch","planet_switch")
                            before = _td_state_label(td_states[t,w],key,health_labels,noise_toggle_idx)
                            after = _td_state_label(td_states[t+1,w2],key,health_labels,noise_toggle_idx)
                            if before != after
                                arrivals = health_arrivals[key]
                                arrivals[after] = get(arrivals,after,0)+1
                            end
                        end
                    end
                    # Over the dimensions active in BOTH walkers, and before
                    # the masks move with them.
                    smd_hist[step, t] += _swap_distance(
                        state, t, w, w2, smd_scale, flat_shift, dim_owner,
                        td_states[t, w], td_states[t + 1, w2])
                    for d in 1:n_dim
                        tmp = state[t, w, d]
                        state[t, w, d]      = state[t + 1, w2, d]
                        state[t + 1, w2, d] = tmp
                    end
                    # Swap the FULL TD state: planet, noise AND astrometric
                    # coupling. Any mask left out here is not merely dropped —
                    # it is left behind at the wrong temperature while the
                    # parameters move, so the two rungs end up describing
                    # different models with each other's numbers.
                    tds_tmp = TransDimState(td_states[t, w].n_planets_active,
                                              copy(td_states[t, w].planet_active),
                                              copy(td_states[t, w].noise_active),
                                              copy(td_states[t, w].as_active))
                    copyto!(td_states[t, w].planet_active,
                             td_states[t + 1, w2].planet_active)
                    td_states[t, w].n_planets_active =
                        td_states[t + 1, w2].n_planets_active
                    copyto!(td_states[t, w].noise_active,
                             td_states[t + 1, w2].noise_active)
                    copyto!(td_states[t + 1, w2].planet_active,
                             tds_tmp.planet_active)
                    td_states[t + 1, w2].n_planets_active =
                        tds_tmp.n_planets_active
                    copyto!(td_states[t + 1, w2].noise_active,
                             tds_tmp.noise_active)
                    copyto!(td_states[t, w].as_active,
                             td_states[t + 1, w2].as_active)
                    copyto!(td_states[t + 1, w2].as_active, tds_tmp.as_active)

                    lp_t                  = logπ_arr[t, w]
                    logπ_arr[t, w]        = logπ_arr[t + 1, w2]
                    logπ_arr[t + 1, w2]   = lp_t
                    logL_arr[t, w]        = ll2
                    logL_arr[t + 1, w2]   = ll1
                    observe_state(:swap, t, w)
                    observe_state(:swap, t + 1, w2)
                    accept_swap[t] += 1
                    window_accs[t] += 1
                    step > b_end && (accept_swap_s[t] += 1)
                end
            end
            # A rejected proposal moved nothing: it counts as zero distance.
            swap_hist[step, t]  = window_accs[t] / window_props[t]
            smd_hist[step, t]  /= window_props[t]
        end
        health_departures!()
        _np_chk("ptswap", step)

        # Adaptive ladder, burn-in only (src/samplers/ladder_adapt.jl). The
        # acceptances are counted over the whole adaptation window, not the
        # last step alone. `:barrier` (default) puts the rungs at equal steps
        # of the cumulative swap rejection; `:vousden` is the Vousden+ 2016
        # update, which cannot move rungs inside a run of pairs that all
        # swap at ≈ 0.
        if adapt_ladder && n_temps >= 3 && step <= n_burnin
            lad_acc  .+= window_accs
            lad_prop .+= window_props
            if step % ladder_adapt_window == 0 || step == n_burnin
                α = [lad_prop[i] > 0 ? lad_acc[i] / lad_prop[i] : 0.0 for i in 1:(n_temps - 1)]
                if step == n_burnin
                    msg = _ladder_end_message(βs, α, n_temps)
                    msg === nothing || @warn "transdim_pt_emcee: " * msg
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
        # Folded back to [0, π], every walker (active or not) at every rung,
        # on the re-cut schedule and before the pruning: no seam to move, and
        # the cached log-densities stay valid (src/circular.jl). A MoMS
        # off-value, the prior sample median (near π/2), is already its own
        # representative.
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

        # ---- Stranded walkers (serial; burn-in only) -----------------
        # See `_td_prune_stranded!`. Same schedule as pt_emcee: every 50
        # steps through 3/4 of burn-in, before the re-cut.
        if prune_stranded && step % 50 == 0 && step <= (3 * n_burnin) ÷ 4
            pruned .+= _td_prune_stranded!(state, td_states, logπ_arr, logL_arr,
                                           βs, flat_shift, dim_owner,
                                           do_noise ? length(noise_toggle_idx) : 0,
                                           rng_master; evalf = prune_eval, circ,
                                           memory = prune_mem,
                                           held = any(is_held) ? hold.dims : Int[],
                                           held_logπ = any(is_held) ? held_lp : 0.0)
        end
        # The extended burn-in, as in `sample_pt_emcee`: the record 50 steps
        # before n_burnin, then at each check the β = 1 pass on copies (models
        # included), taken at every rung only if it moves a walker there.
        nnt = do_noise ? length(noise_toggle_idx) : 0
        if ext_on && step == n_burnin - 50 &&
           !(prune_stranded && step % 50 == 0 && step <= (3 * n_burnin) ÷ 4)
            _td_prune_stranded!(state, td_states, logπ_arr, logL_arr, βs, flat_shift,
                                dim_owner, nnt, rng_master; memory = prune_mem,
                                rungs = 1:0, held = any(is_held) ? hold.dims : Int[])
        end
        if b_check
            pass! = (s, tds, lp, ll, r, m, rg) -> _td_prune_stranded!(s, tds, lp, ll,
                βs, flat_shift, dim_owner, nnt, r; evalf = prune_eval, circ,
                memory = m, rungs = rg, held = any(is_held) ? hold.dims : Int[],
                held_logπ = any(is_held) ? held_lp : 0.0)
            mv = _burnin_split_pass!(pass!, (state, td_states, logπ_arr, logL_arr),
                                     rng_master, prune_mem, n_temps;
                                     commit = step < b_cap)
            if mv[1] > 0 && step < b_cap
                pruned .+= mv
                b_last = step; b_passes += 1
                b_end = min(step + 50, b_cap)
            elseif mv[1] > 0
                _td_split_warn(state, td_states, logπ_arr, logL_arr, step, n_burnin,
                               layout, flat_shift, dim_owner, circ,
                               any(is_held) ? hold.dims : Int[])
            end
        end

        # ---- Circular re-cut (serial; threads idle) ------------------
        # Halfway through burn-in, while the ensemble can still merge the two
        # lobes a seam-centred angle burns in as; with every pruning pass, so a
        # mode found later is not held behind the seam (`_pt_recut_due`); and
        # at the end, which fixes the chart for every recorded step. Relabels
        # `state` at every rung.
        # thread_theta and the proposal buffers are rewritten from `state`
        # before every evaluation, so they hold nothing to relabel.
        if !isempty(circ_groups) && recut_now
            _td_ensemble_recut!(state, td_states, params, circ_groups, strategy,
                                (target.transform,), recut_moved)
            _td_match_moms_groups!(strategy, params)
        end

        # ---- End of `burnin_hold` (threaded; within burn-in) -----------
        any(is_held) && _burnin_hold_due!(hold_med, hold, step, n_burnin,
                                          view(logL_arr, 1, :),
                                          n_dim - length(hold.dims)) &&
            release_hold!()

        # Recording from the step after `b_end` (`extend_burnin`).
        if step > b_end
            ev_blk = _evidence_block!(ev_blocks, step, b_end, n_temps)
            @inbounds for w in 1:n_walkers_eff
                logL_walker = view(logL_arr, :, w)
                update_evidence!(evidence_acc, logL_walker, βs)
                update_evidence!(ev_blk, logL_walker, βs)
            end
            if (step - b_end) % thin == 0
                @inbounds for w in 1:n_walkers_eff
                    keep_idx += 1
                    for d in 1:n_dim
                        samples[keep_idx, d] = state[1, w, d]
                    end
                    samples[keep_idx, n_dim + 1] = Float64(td_states[1, w].n_planets_active)
                    for k in 1:max_k
                        samples[keep_idx, n_dim + 1 + k] =
                            Float64(td_states[1, w].planet_active[k])
                    end
                    for (j, nm_idx) in enumerate(noise_toggle_idx)
                        samples[keep_idx, n_dim + 1 + max_k + j] =
                            Float64(td_states[1, w].noise_active[nm_idx])
                    end
                    lp_samples[keep_idx] = logπ_arr[1, w] + logL_arr[1, w]
                    observe_state(:draw, 1, w)
                end
            end
        end

        # ---- Periodic convergence diagnostic (β=1 gating set) ----
        if step > b_end && (step - b_end) % diag_cadence == 0
            diag = _td_convergence(samples, keep_idx, n_walkers_eff, diag_cols,
                                   gate_set, params; canon = AngleCanon(params))
            if diag !== nothing
                meanr, maxr, meanb, mte = diag
                rhat_str = string(round(meanr, digits = 3), "/", round(maxr, digits = 3))
                ess_str  = string(round(Int, meanb), "/",
                                  isfinite(mte) ? round(Int, mte) : "∞")
            end
            if convergence_stop
                n_trim = trim_burnin ? Logging.with_logger(Logging.NullLogger()) do
                    last(_td_trim(view(samples, 1:keep_idx, :),
                        view(lp_samples, 1:keep_idx), n_walkers_eff, n_dim, max_k,
                        noise_toggle_idx, collect(Bool, td_states[1, 1].noise_active),
                        dim_owner, flat_shift, findall(is_held); trim = true,
                        cuts = _evidence_cuts(ev_blocks, b_end, thin),
                        n_burnin_used = b_end, thin, extend = ext_on, circ,
                        names = layout.unfrozen_names, show_progress = false))
                end : 0
                health = _stop_fit_convergence(samples, lp_samples, keep_idx,
                    n_walkers_eff, params; trim_rows = n_trim * n_walkers_eff,
                    flat = true, check_reporting = true, col_names = diag_cols,
                    rhat_threshold, tail_ess_threshold,
                    discrete_noise_labels = [health_labels[i] for i in noise_toggle_idx],
                    move_counts = health_counts())
                pass = step >= min_steps && health !== nothing && health.status === :ok
                if pass && minimum(βs) == 0
                    pass = _tempered_settled(
                        _evidence_halves(ev_blocks, b_end + n_trim * thin + 1, βs))[1]
                end
                conv_run = pass ? conv_run + 1 : 0
                conv_run >= n_converged_checks && (converged_at = step)
            end
        end

        if show_progress
            total_props = sum(propose_within)
            total_acc   = sum(accept_within)
            acc_rate    = total_props > 0 ? total_acc / total_props : 0.0
            td_props = sum(propose_transdim)
            td_acc   = sum(accept_transdim)
            td_rate  = td_props > 0 ? td_acc / td_props : 0.0
            # RAW accepted counts, not rates: a 3-digit-rounded rate displays
            # 0.000 for anything under 0.05% and a 0/0 noise-only run reads
            # as "frozen" when it is in fact toggling.
            update!(pb; n_done = step,
                    fields = (:acc => round(acc_rate, digits=3),
                              # the DE move's at β = 1, when it is on
                              (p_de > 0 ? (:β1_de => round(de_accepted[1] /
                                  max(de_proposed[1], 1), digits = 3),) : ())...,
                              (pj_plan === nothing ? () : (:pj_β1 => join(
                                  ("k$k=$(pj_accepted[1, k])/$(pj_proposed[1, k])"
                                   for k in pj_plan.planets), ","),))...,
                              _td_progress_fields(td.planets, td.noise, td_rate, td_acc,
                                                  accept_noise_transdim,
                                                  propose_noise_transdim)...,
                              :Rhat => rhat_str,    # mean/worst over the gating set
                              :ESS => ess_str,      # mean(bulk)/worst(tail)
                              :nevals => n_evals_atomic[]))
        end

        # ---- Checkpoint: every `checkpoint_interval` s and on the last step
        # (src/checkpoint.jl); this sampler has no early stop -------------
        # ---- Out-of-band stops (see src/graceful_stop.jl): an error during
        # burn-in, where there is nothing to keep.
        _step_hook!(step, sc)
        signal_stop = _checkpoint_stop_requested(ck_path, step)
        stop_now = signal_stop ? nothing : _stop_check!(sc, n_evals_atomic[];
                    force = step > b_end && (step - b_end) % diag_cadence == 0)
        if stop_now !== nothing
            step <= b_end && throw(_stop_in_burnin_error(
                "td-pt_emcee", stop_now, sc, step, b_end))
            keep_idx > 0 || (stop_now = nothing)
        end

        _flush_transdim_moves!(move_writer,move_logs)
        if ck_path !== nothing &&
           (step == n_steps || (convergence_stop && converged_at > 0) ||
            signal_stop || stop_now !== nothing || time() - last_ck >= checkpoint_interval)
            write_checkpoint(ck_path, "transdim_pt_emcee", ck_fp, (; step,
                state, logπ = logπ_arr, logL = logL_arr, td_states, betas = βs,
                rng_master, rngs_h1, rngs_h2, rngs_td, rngs_flip, rngs_slide,
                moms_off_values = strategy.off_values, moms_scales = strategy.scales,
                adapt_n_attempts, adapt_n_accepts, noise_refine_budget,
                accept_within, propose_within, accept_swap, propose_swap,
                accept_swap_s, propose_swap_s,
                accept_transdim, propose_transdim, accept_noise_transdim,
                propose_noise_transdim, planet_birth_proposed, planet_birth_accepted,
                planet_death_proposed, planet_death_accepted, flip_proposed,
                flip_accepted, slide_proposed, slide_accepted, pruned,
                prune_mem = _prune_saved(prune_mem),
                de_proposed, de_accepted,
                hold_on = any(is_held), hold_med = hold_med[],
                n_evals = n_evals_atomic[],
                swap_diag = Int[a[] for a in (pswap_prop, pswap_acc, pn_prop, pn_acc,
                                               np_prop, np_acc)],
                β_hist = _history_checkpoint(β_hist, step),
                swap_hist = _history_checkpoint(swap_hist, step),
                lad_acc = copy(lad_acc), lad_prop = copy(lad_prop),
                smd_hist = _history_checkpoint(smd_hist, step), keep_idx,
                samples = _CheckpointSlice(view(samples, 1:keep_idx, :)),
                lp_samples = _CheckpointSlice(view(lp_samples, 1:keep_idx)),
                evidence = evidence_acc, windows = circular_windows(params),
                spin_axis = copy(params.layout.spin_axis),
                recut_moved, burnin_ext = (b_end, b_last, b_passes),
                birth_proposals, move_log = _transdim_move_checkpoint(move_writer),
                evidence_blocks = _evidence_blocks_checkpoint(ev_blocks),
                _stop_fit_checkpoint(convergence_stop, conv_run,
                                     rhat_threshold, tail_ess_threshold;
                                     policy = :fit_health_discrete_v4)...,
                _period_jump_ck(pj_plan, rngs_pj, pj_proposed, pj_accepted)...,
                discrete_cold, last_sp_cold, state_cold,
                health_initial, health_left, health_arrivals,
                health_rungs = map(x->x[],health_rungs),
                noise_switch_counts = map(x->x[],sp_cnt),
                noise_state = (; props = sp_props, kprops = sp_kprops, buf = sp_buf, n = sp_n,
                               ens = sp_ens, ens_calls = sp_ens_calls[])))
            signal_stop |= _checkpoint_signal_pending()
            last_ck = time()
        end

        _checkpoint_stop!(signal_stop, step, pb)

        if convergence_stop && converged_at > 0
            show_progress && @info "td-pt_emcee: fit-health convergence passed at step $converged_at " *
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
        halt[] = true; sleep(0.5)         # let straggler threads finish their walker
        _rollback_transdim_moves!(move_writer,n_done)
    end
    stop_reason == "steps" && (stop_step = n_done)
    show_progress && finish!(pb)
    stop_reason == "steps" ||
        _announce_stop(stop_reason, stop_step, n_steps, keep_idx)
    if convergence_stop && converged_at == 0 && stop_reason == "steps"
        @warn "td-pt_emcee: hit n_steps=$n_steps WITHOUT meeting the convergence gate " *
              "(fit-health R-hat/ESS screen; requested Rhat≤$(rhat_threshold), ESS≥$(tail_ess_threshold)) on the reporting parameters — " *
              "results may be unconverged (last $rhat_str Rhat, $ess_str ESS)"
    end
    show_progress && _node_flip_info("td-pt_emcee", flips, params, flip_proposed,
                                     flip_accepted)
    show_progress && _lambda_slide_info("td-pt_emcee", slides, params,
                                        slide_proposed, slide_accepted)
    if show_progress && pj_plan !== nothing
        counts = (; slots = pj_plan.planets, proposed = pj_proposed[:, pj_plan.planets],
                    accepted = pj_accepted[:, pj_plan.planets])
        @info "td-pt_emcee: period jumps accepted/proposed by slot (rungs cold first)" counts...
    end
    show_progress && sum(pruned) > 0 && @info "td-pt_emcee: burn-in moved " *
        "$(sum(pruned)) stranded walker state(s), model included, onto their " *
        "rung's mode ($(pruned[1]) at β = 1), each from a region whose total " *
        "posterior mass is bounded, or a separate mode whose own is estimated, " *
        "below e⁻¹⁰ of the mode's. The recorded chain is ordinary MCMC."
    _burnin_extend_info("td-pt_emcee", n_burnin, b_end, b_passes, n_steps; n_done,
                        quiet = !show_progress)
    # The steps before recording began (`extend_burnin`).
    n_burnin_used = min(b_end, n_done)
    @info "planet↔activity swap: proposed=$(pswap_prop[]) accepted=$(pswap_acc[])" *
          "  | PN(pl→AD) $(pn_acc[])/$(pn_prop[])  NP(AD→pl) $(np_acc[])/$(np_prop[])"
    # A silent move would leave the reader of a trace plot wondering why Mo now
    # spans [-3.05, 3.23) when they wrote U(0, 2π).
    if show_progress && !isempty(recut_moved)
        @info "td-pt_emcee: moved circular seams to the emptiest arc of the " *
              "posterior (same-mode planet slots share one window); windows now " *
              join(("$nm [$(round(w[1]; digits = 2)), $(round(w[2]; digits = 2)))"
                    for (nm, w) in sort!(collect(recut_moved); by = first)), ", ") *
              ". Still one full period under the same uniform prior, so this " *
              "relabels the circle and changes neither the posterior nor the evidence."
    end

    draws_end = keep_idx
    kept_samples = @view samples[1:draws_end, :]
    kept_lp = @view lp_samples[1:draws_end]

    # --- Walkers still settling into the main mode (`trim_burnin`), as in
    # sample_pt_emcee, but within each model: log densities of different models
    # are never compared (src/samplers/burnin_trim.jl).
    burnin_trim, n_trimmed = _td_trim(kept_samples, kept_lp, n_walkers_eff, n_dim, max_k,
        noise_toggle_idx, collect(Bool, td_states[1, 1].noise_active), dim_owner,
        flat_shift, findall(is_held); trim = trim_burnin,
        cuts = _evidence_cuts(ev_blocks, n_burnin_used, thin), n_burnin_used, thin,
        extend = ext_on, circ, names = layout.unfrozen_names, show_progress)
    ev_acc = _evidence_with_batches(evidence_acc, ev_blocks)
    r0 = n_trimmed * n_walkers_eff
    if n_trimmed > 0
        keep_idx -= r0
        ev_acc = _evidence_from(ev_blocks, n_burnin_used + n_trimmed * thin + 1, n_temps)
        n_burnin_used += n_trimmed * thin
    end
    kept_samples = @view samples[(r0 + 1):draws_end, :]
    kept_lp = @view lp_samples[(r0 + 1):draws_end]

    # Column names shared by drift and the output chains.
    noise_active_names = [Symbol("noise_active_$(nm_idx)")
                            for nm_idx in noise_toggle_idx]
    param_names = vcat(Symbol.(layout.unfrozen_names),
                        [:n_planets],
                        [Symbol("planet_active_$k") for k in 1:max_k],
                        noise_active_names,
                        [:lp])
    # Collective drift of the cold ensemble, which R-hat cannot see (see
    # `ensemble_drift`); warns when it finds one. Read before releasing draws.
    drift = _td_drift(kept_samples, keep_idx, n_walkers_eff, param_names, params;
                      sampler = "transdim_pt_emcee", de_move = p_de)

    # --- Output chains
    chains = MCMCChains.Chains(
        _draws_finalize_cube(samples, lp_samples, draws_end, r0, n_walkers_eff; flat = true),
        param_names)
    chains = MCMCChains.setinfo(chains, (; n_walkers = n_walkers_eff,
        discrete_counts = health_counts(),
        discrete_noise_labels = [health_labels[i] for i in noise_toggle_idx]))
    chains = MCMCChains.setinfo(chains, merge(chains.info,
        (; discrete_counts = _discrete_chain_counts(nothing,chains))))
    # Release the draw buffers without changing the variables' types (a binding
    # that can be `nothing` would make the sampling loop above type-unstable).
    samples = Matrix{Float64}(undef, 0, size(samples, 2)); lp_samples = Float64[]
    kept_samples = @view samples[1:0, :]; kept_lp = @view lp_samples[1:0]
    GC.gc()   # buffers and the first cube go before the next all-draws array is built
    # The draw buffers hold all draws; collect them before evidence and
    # convergence work, which can allocate another full chain copy below.
    GC.gc()

    # --- Evidence
    ev_report = _with_halves(evidence_report(ev_acc, βs),
                             _evidence_halves(ev_blocks, n_burnin_used + 1, βs))
    log_z = isfinite(ev_report.hybrid[1]) ? ev_report.hybrid[1] :
            isfinite(ev_report.ti_plus[1]) ? ev_report.ti_plus[1] :
            ev_report.ti[1]

    acc_within = accept_within ./ max.(propose_within, 1)
    # over the kept draws: the ladder the posterior was sampled with
    acc_swap   = _swap_rates(_swap_phase(accept_swap, propose_swap,
                                         accept_swap_s, propose_swap_s)...)
    acc_td     = accept_transdim ./ max.(propose_transdim, 1)

    # The tempered value is this sampler's only log Z (bridge sampling needs a
    # fixed dimension), so it is quoted only when its ladder can carry it:
    # `_tempered_quotable` (src/samplers/evidence.jl), as for sample_pt_emcee
    # and sample_pt_hmc. The raw stack stays in `evidence_report`.
    tq_ok, tq_why = _tempered_quotable(βs, acc_swap; swap_min, halves = ev_report.halves)
    if !(tq_ok && isfinite(log_z))
        @warn "sample_transdim_pt_emcee: no quotable log-evidence for this run: the " *
              "tempered stack is not quotable ($(tq_ok ? "it is not finite" : tq_why)). " *
              "log_evidence is NaN; the posterior model probabilities are unaffected. " *
              "Check ladder inputs and run diagnostics." tempered = log_z
        log_z = NaN
    end

    if show_progress
        println("trans-dim moves: planet accepted/proposed = ",
                sum(accept_transdim), "/", sum(propose_transdim),
                " | noise toggles accepted/proposed per temp (cold→hot) = ",
                join(string.(accept_noise_transdim, "/",
                              propose_noise_transdim), " "))
        println("temp-swap acceptance per rung (cold→hot): ",
                join(string.(round.(acc_swap, digits=3)), " "))
        # Standard convergence gate — split-R̂ + bulk-ESS over the cold ensemble.
        # `n_walkers_eff` (not the requested NW) is the recorded walker count.
        # A chain is science-grade only if this PASSes; FAIL ⇒ sample more.
        try
            # Read folded, as the gate does; the returned chains stay raw.
            rep = isempty(cinc) ? chains :
                  fold_cyclic_inclinations!(deepcopy(chains), params)
            convergence_report(rep, n_walkers_eff; model_params=params)
        catch e
            @warn "convergence_report failed (chain may be too short)" exception=e
        end
    end
    cnt(m, k) = Int[sp_cnt[m, t, k][] for t in 1:n_temps]
    noise_swaps = (stale_proposed = cnt(1, 1), stale_accepted = cnt(1, 2),
                   state_proposed = cnt(2, 1), state_accepted = cnt(2, 2),
                   posterior_proposed = cnt(3,1), posterior_accepted = cnt(3,2),
                   discrete_counts = chains.info.discrete_counts,
                   production_cold = copy(discrete_cold),
                   production_state_cold = copy(state_cold),
                   members_with_state_proposal = count(!isnothing, sp_props[sp_members]),
                   members = length(sp_members))
    if noise_swap && do_noise && !isempty(td.noise_exclusion_groups)
        @info "noise swaps since the start or the last resume (per temperature, cold first)" noise_swaps...
    end
    return TransDimPTemceeResult(
        chains, log_z, ev_report,
        acc_within, acc_swap, acc_td,
        βs, n_evals_atomic[],
        copy(propose_transdim), copy(accept_transdim),
        copy(propose_noise_transdim), copy(accept_noise_transdim),
        copy(planet_birth_proposed), copy(planet_birth_accepted),
        copy(planet_death_proposed), copy(planet_death_accepted),
        _ladder_history(β_hist, swap_hist, smd_hist, ev_acc, n_done, n_burnin_used),
        _stop_record(stop_reason, stop_step, n_steps, keep_idx, sc),
        _de_acceptance(de_accepted, de_proposed), drift, n_burnin_used,
        n_trimmed, burnin_trim, noise_swaps,
        Dict{String, Int}("proposed" => pswap_prop[], "accepted" => pswap_acc[],
                          "planet_to_noise_proposed" => pn_prop[], "planet_to_noise_accepted" => pn_acc[],
                          "noise_to_planet_proposed" => np_prop[], "noise_to_planet_accepted" => np_acc[]),
        copy(pj_proposed), copy(pj_accepted),
        _finish_transdim_moves(move_writer,n_done,n_burnin_used),
        _fixed_informed_context(first(birth_proposals)) ?
            deepcopy(first(birth_proposals).entries[:reference]) : nothing,
    )
end


# Trans-dim fields of the progress line. Planet moves (`td_acc` rate, `td_n`
# accepted) only when the run toggles planets; noise switches as the β = 1
# acceptance rate and count (`ntd_acc1`, `ntd_n1`) and the count over all rungs
# (`ntd_n`) when it toggles noise. A noise-only run used to show `td_acc=0`,
# the planet counter at 0/0, which read as a frozen menu (WASP-18 b, 2026-11-29).
function _td_progress_fields(planets::Bool, noise::Bool, td_rate, td_acc,
                             acc_noise::AbstractVector{<:Integer},
                             prop_noise::AbstractVector{<:Integer})
    f = Pair{Symbol,Any}[]
    planets && append!(f, [:td_acc => round(td_rate, digits = 3), :td_n => td_acc])
    if noise
        append!(f, [:ntd_acc1 => round(acc_noise[1] / max(prop_noise[1], 1), digits = 4),
                    :ntd_n1 => acc_noise[1], :ntd_n => sum(acc_noise)])
    end
    return Tuple(f)
end
