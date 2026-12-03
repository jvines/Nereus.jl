# The circular wrap: φ → φ + δ around the circle, for every full-circle angle.
#
# A full-circle angle (Mo, φ_c, Ω, λ, ω under :ew; src/circular.jl) is sampled
# on a chart [lo, lo + 2π) whose seam is a wall to the stretch and DE moves:
# they interpolate linearly between walkers, and a proposal past `hi` is out of
# support. The burn-in re-cuts move the seam to the emptiest arc of the cold
# walkers, and the chart is then fixed for the recorded run. Whatever reaches
# the seam after that -- a mode found late in burn-in or during the recorded
# steps, carried down by swaps from a hot rung, or a broad posterior with no
# empty arc at all -- burns in as two lobes at opposite ends of the window, and
# no stretch or DE move connects them: a chord between the lobes runs through
# the interior of the window, which is the far side of the circle. Swaps only
# shuffle states between rungs, so the share of each lobe at β = 1 is whatever
# the ladder happened to deliver.
#
# Measured on LTT 9779 (TESS + RV + Gaia DR4 + Hipparcos, a second, long-period
# planet, pt_emcee 24 × 200, 38 000 steps): phic_k2 ended the run with 7.3% of its
# draws within 1% of the seam of the window the sampler used,
# [-7.636, -1.353], and fit_health failed it ("full-circle angle cut by its
# seam").
#
# This move crosses the seam. It proposes, for one full-circle angle d of the
# walker, chosen uniformly,
#     x_d → lo + mod(x_d + δ − lo, 2π),    every other coordinate untouched,
# and accepts with the tempered ratio α = min{1, π_β(x') / π_β(x)}.
#
# Correctness. δ is drawn from a symmetric density (an even mixture of a local
# Gaussian and a uniform over the whole circle), so q(δ) = q(−δ). The map is a
# translation on the circle: unit Jacobian, and T_{−δ} ∘ T_δ = id on a window
# that covers the circle once. The target is periodic in x_d (`is_circular`:
# Mo and φ_c under TTVs or obs_prior are not circular and never offered the
# move), so the plain Metropolis ratio is detailed-balance correct with respect
# to π_β at every rung. It is composed with the stretch, DE, node-flip and swap
# kernels at a fixed per-walker probability and a fixed scale, so nothing
# adapts on the chain's own state and the recorded run stays ordinary MCMC
# (Tierney 1994).
#
# The wrap uses `mod` by CIRCULAR_PERIOD and NOT `circular_relabel`, which pins
# a value past `hi` to `hi` (src/samplers/lambda_slide.jl says why that would
# put an atom at `hi`). A window a hair short of 2π lets a proposal land in the
# gap, where the prior is −Inf and the move is rejected, which is reversible. A
# window LONGER than a period would make the wrap a one-way fold; the gate in
# `circular_wraps` refuses it, with the same ulp slop as the λ slide.
#
# Only coordinates on the identity scale (`flat_shift` = nothing) are offered:
# a uniform full-circle prior is never log-scaled, and anything else is not a
# chart of the circle.

"""
    circular_wraps(params; flat_shift = nothing) -> Vector{Int}

Unfrozen-layout positions of the full-circle angles ([`circular_indices`](@ref))
the circular wrap can act on: sampled on the identity scale, on a window no
longer than one period.
"""
function circular_wraps(params::Params; flat_shift = nothing)
    L = params.layout
    out = Int[]
    for d in circular_indices(params)
        flat_shift === nothing || flat_shift[d] === nothing || continue
        lo, hi = bounds(L.unfrozen_priors[d])
        hi - lo <= CIRCULAR_PERIOD + 8 * eps(CIRCULAR_PERIOD) || continue
        push!(out, d)
    end
    return out
end

"""
    circular_wrap!(buf, d, δ, lo)

Write `x_d + δ`, wrapped by one period into the window starting at `lo`, into
coordinate `d` of the walker already copied into `buf`.
"""
@inline function circular_wrap!(buf::AbstractVector{Float64}, d::Int, δ::Float64,
                                lo::Float64)
    buf[d] = lo + mod(buf[d] + δ - lo, CIRCULAR_PERIOD)
    return nothing
end

# Symmetric in δ: half the proposals refine locally (σ), half jump anywhere on
# the circle, which is what reaches a lobe on the far side of the seam.
@inline function _circular_wrap_draw(rng, sigma::Float64)
    return rand(rng) < 0.5 ? sigma * randn(rng) : (2 * rand(rng) - 1) * Float64(π)
end

"""
    _circular_wrap_sweep!(eval!, state, logπ_arr, logL_arr, βs, dims, params,
                          prob, sigma, rngs, bufs, proposed, accepted) -> n_evals

With probability `prob` per (rung, walker), one circular-wrap attempt on one of
`dims`, chosen uniformly. Threaded over chunks like the node flip;
`eval!(buf, t, w, slot)` returns `(logπ, logL)` for the proposal.
"""
function _circular_wrap_sweep!(eval!::F, state::Array{Float64,3},
                               logπ_arr::Matrix{Float64}, logL_arr::Matrix{Float64},
                               βs::AbstractVector{Float64}, dims::Vector{Int},
                               params::Params, prob::Float64, sigma::Float64,
                               rngs::Vector{MersenneTwister},
                               bufs::Vector{Vector{Float64}},
                               proposed::Vector{Threads.Atomic{Int}},
                               accepted::Vector{Threads.Atomic{Int}}) where {F}
    n_t, n_w, n_dim = size(state)
    n_evals = Threads.Atomic{Int}(0)
    isempty(dims) && return n_evals[]
    L = params.layout
    # Chunked against `length(bufs)`, never `Threads.threadid()` (see
    # src/threading.jl).
    chunks = _chunk_ranges(n_t * n_w, length(bufs))
    Threads.@threads :static for slot in 1:length(chunks)
        for task_idx in chunks[slot]
            t = (task_idx - 1) ÷ n_w + 1
            w = (task_idx - 1) % n_w + 1
            rng = rngs[task_idx]
            buf = bufs[slot]
            rand(rng) < prob || continue
            d = dims[rand(rng, 1:length(dims))]
            δ = _circular_wrap_draw(rng, sigma)
            @inbounds for j in 1:n_dim
                buf[j] = state[t, w, j]
            end
            lo, _ = bounds(L.unfrozen_priors[d])
            circular_wrap!(buf, d, δ, Float64(lo))
            lp, ll = eval!(buf, t, w, slot)
            Threads.atomic_add!(n_evals, 1)
            Threads.atomic_add!(proposed[t], 1)
            if isfinite(ll) && log(rand(rng)) <
                    βs[t] * (ll - logL_arr[t, w]) + (lp - logπ_arr[t, w])
                @inbounds for j in 1:n_dim
                    state[t, w, j] = buf[j]
                end
                logπ_arr[t, w] = lp
                logL_arr[t, w] = ll
                Threads.atomic_add!(accepted[t], 1)
            end
        end
    end
    return n_evals[]
end

function _circular_wrap_info(sampler::AbstractString, dims::Vector{Int},
                             params::Params, proposed::Vector{Int},
                             accepted::Vector{Int})
    (isempty(dims) || sum(proposed) == 0) && return nothing
    nms = [params.layout.unfrozen_names[d] for d in dims]
    cold = proposed[1] > 0 ? round(accepted[1] / proposed[1]; digits = 3) : NaN
    all_ = round(sum(accepted) / sum(proposed); digits = 3)
    @info "$sampler: circular wrap φ → φ + δ (mod 2π) on $(join(nms, ", ")): " *
          "$(sum(proposed)) proposals, acceptance $cold at β = 1 ($all_ over all " *
          "rungs). A reversible move around the circle, which carries these " *
          "angles across the seam of their window."
    return nothing
end

# The checkpoint fingerprint carries the move only when it runs: a run with no
# full-circle angle, or with the move off, draws exactly what it did before the
# move existed and resumes from its old checkpoints.
_circular_wrap_fp(dims::Vector{Int}, p::Float64, sigma::Float64) =
    isempty(dims) || p == 0 ? (;) : (; circular_wrap = p, circular_wrap_sigma = sigma)

# The move's share of a pt_emcee checkpoint.
_circular_wrap_ck(dims::Vector{Int}, rngs, proposed, accepted) = isempty(dims) ? (;) :
    (; rngs_cw = rngs, cw_proposed = proposed, cw_accepted = accepted)
