# Adaptive temperature ladders for the parallel-tempered samplers.
#
# `_ladder_barrier` places the rungs at equal steps of the cumulative swap
# rejection (the communication barrier of Syed et al. 2022, JRSS B 84, 321):
# the rejection rate of a pair estimates the barrier between its two rungs,
# Λ(β) is its cumulative sum interpolated in log β, and the interior rungs are
# moved to Λ(β_k) = (k - 1) Λ_total / (n - 1), with β = 1 and the hottest rung
# held. Iterated over burn-in windows it converges to equal swap acceptance.
#
# The Vousden et al. (2016) update, d log(T_i - T_{i-1}) ∝ α_{i-1} - α_i, reacts
# only to differences between neighbouring acceptances. A run of adjacent pairs
# that all swap at ≈ 0 is a fixed point of it: nothing moves inside the run,
# and only its edge creeps, at the decaying gain. On the WASP-18 b noise menu
# (20 rungs over [0.01, 1]) the five coldest pairs accepted 0.000 after burn-in
# while every rung stayed within 0.3% of the static geometric ladder. The
# barrier update moves rungs into such a run on the first window.

"""
    _ladder_barrier(βs, acc; floor_rej = 1e-3) -> Vector{Float64}

New inverse temperatures (descending, `βs[1]` and `βs[end]` held) from the swap
acceptance `acc[i]` of each adjacent pair `(βs[i], βs[i+1])`, placing the rungs
at equal steps of the cumulative rejection. Interpolates in log β when every
rung is positive, else in β. `floor_rej` keeps the barrier strictly increasing.
"""
function _ladder_barrier(βs::AbstractVector{<:Real}, acc::AbstractVector{<:Real};
                         floor_rej::Real = 1e-3)
    n = length(βs)
    length(acc) == n - 1 || throw(ArgumentError("_ladder_barrier: need one acceptance per adjacent pair"))
    out = Float64.(βs)
    n >= 3 || return out
    rej = clamp.(1 .- Float64.(acc), Float64(floor_rej), 1.0)
    Λ = [0.0; cumsum(rej)]
    pos = all(>(0), βs)
    x = pos ? log.(Float64.(βs)) : Float64.(βs)
    j = 1
    for k in 2:(n - 1)
        target = Λ[end] * (k - 1) / (n - 1)
        while j < n - 1 && Λ[j + 1] < target
            j += 1
        end
        f = (target - Λ[j]) / (Λ[j + 1] - Λ[j])
        xi = x[j] + f * (x[j + 1] - x[j])
        out[k] = pos ? exp(xi) : xi
    end
    return out
end

"""
    _ladder_vousden(βs, acc, γ) -> Vector{Float64}

One Vousden et al. (2016) step: d log(T_i - T_{i-1}) = γ (α_{i-1} - α_i), with
β = 1 and the hottest rung held. Kept for `ladder_adapt_method = :vousden`.
"""
function _ladder_vousden(βs::AbstractVector{<:Real}, acc::AbstractVector{<:Real}, γ::Real)
    n = length(βs)
    T = 1.0 ./ Float64.(βs)
    for i in 2:(n - 1)
        T[i] = T[i - 1] + (T[i] - T[i - 1]) * exp(γ * (acc[i - 1] - acc[i]))
    end
    for i in 2:(n - 1)
        T[i] = max(T[i], T[i - 1] + 1e-6)
    end
    out = 1.0 ./ T
    out[1] = βs[1]; out[end] = βs[end]
    # a rung pushed past the hottest one would break the ordering
    for i in (n - 1):-1:2
        out[i] = max(out[i], nextfloat(out[i + 1]))
    end
    return out
end

const _LADDER_ADAPT_METHODS = (:barrier, :vousden)

"""
    _ladder_phase_transition(βs, acc; acc_floor = 0.05, crowd = 0.6, share = 0.5)
        -> nothing | (; pairs, β_x)

A phase transition in the tempered target: below some β the walkers leave the
cold-side state for one whose log-likelihood is far lower and far broader (on a
joint RV + transit fit, the hot rungs below β ≈ 0.065 lose the transit of
HD 18599 b: log L drops by ~1.5 × 10⁴ and spreads by 10⁴ between rungs a few
per cent apart in β). The barrier update keeps moving rungs into that region and
its pairs keep swapping at ≈ 0: more rungs do not bridge it. Flagged when
  - one pair swaps below `acc_floor` and carries more than `share` of the
    cumulative rejection Λ, or
  - at least two adjacent pairs swap below `acc_floor` with their rungs crowded:
    each gap in log β below `crowd` times the geometric gap of the ladder,
    log(β₁/β_end)/(n - 1). An evenly starved ladder, which more rungs do fix,
    keeps its gaps near the geometric one and is not flagged.
`pairs` is the crowded run, `β_x` the rung just colder than it: the transition
is at or above β_x, so a run that needs no evidence can start its ladder at a
`beta_min` of about 2 β_x.
"""
function _ladder_phase_transition(βs::AbstractVector{<:Real}, acc::AbstractVector{<:Real};
                                  acc_floor::Real = 0.05, crowd::Real = 0.6, share::Real = 0.5)
    n = length(βs)
    (n >= 3 && all(>(0), βs)) || return nothing
    a = Float64.(acc)
    rej = clamp.(1 .- a, 1e-3, 1.0)
    k = argmax(rej)
    a[k] < acc_floor && rej[k] > share * sum(rej) && return (; pairs = k:k, β_x = Float64(βs[k]))
    x = log.(Float64.(βs))
    g0 = (x[1] - x[end]) / (n - 1)
    flag = [a[i] < acc_floor && (x[i] - x[i + 1]) < crowd * g0 for i in 1:(n - 1)]
    best = 0:-1; i = 1
    while i <= n - 1
        if flag[i]
            j = i
            while j < n - 1 && flag[j + 1]; j += 1; end
            length(i:j) > length(best) && (best = i:j)
            i = j + 1
        else
            i += 1
        end
    end
    length(best) >= 2 || return nothing
    return (; pairs = best, β_x = Float64(βs[max(first(best) - 1, 1)]))
end

"""
    _ladder_end_message(βs, acc, n_temps) -> nothing | String

The end-of-burn-in warning for an adapted ladder with a pair below 0.2: a phase
transition (raise β_min above it when no evidence is needed; more rungs do not
help), else the number of rungs the measured barrier needs.
"""
function _ladder_end_message(βs, acc, n_temps::Integer)
    minimum(acc) < 0.2 || return nothing
    pt = _ladder_phase_transition(βs, acc)
    if pt !== nothing
        return "the adapted ladder ends burn-in at a phase transition at β ≈ $(round(pt.β_x, sigdigits = 2)) " *
               "(pairs $(first(pt.pairs))–$(last(pt.pairs)) swap at $(round(minimum(acc[pt.pairs]), digits = 3))): " *
               "the log-likelihood jumps between states there and adding rungs will not bridge it. " *
               "When no evidence is needed (a model-selection or menu run), raise beta_min above it " *
               "(about $(round(2 * pt.β_x, sigdigits = 2)))"
    end
    Λ = sum(clamp.(1 .- acc, 1e-3, 1.0))
    need = ceil(Int, Λ / 0.8) + 1
    head = "the adapted ladder ends burn-in with a pair swapping at $(round(minimum(acc), digits = 3)) " *
           "(pair $(argmin(acc))); "
    need > n_temps && return head * "every pair at ≥ 0.2 needs n_temps ≳ $need (now $n_temps)"
    return head * "the total barrier fits in $need rungs (now $n_temps), so the ladder had not " *
           "settled: lengthen n_burnin"
end

# ---------------------------------------------------------------------
# Swap acceptance of the kept draws.
#
# The tempered samplers count swaps from step 1, and an adapted ladder spends
# burn-in on other rungs: a rate over the whole run judged the ladder the
# posterior was sampled with by the swaps of the ones before it. On a 24-rung
# adapted pt_emcee run the reported mean climbed from 0.017 to 0.077 through
# sampling as the burn-in counts were diluted. Each sampler also counts the
# swaps after burn-in (`accept_swap_s`, `propose_swap_s`); these report on the
# kept draws, and the cumulative counts stand in only while there are none.
# ---------------------------------------------------------------------

"""
    _swap_phase(acc, prop, acc_s, prop_s) -> (acc, prop)

The swap counts to report: those after burn-in (`acc_s`, `prop_s`) once there
are any, else the cumulative ones.
"""
_swap_phase(acc, prop, acc_s, prop_s) = sum(prop_s) > 0 ? (acc_s, prop_s) : (acc, prop)

"""
    _swap_rates(acc, prop) -> Vector{Float64}

Per-pair swap acceptance from counts (0 for a pair never proposed).
"""
_swap_rates(acc, prop) = Float64.(acc) ./ max.(prop, 1)

"""
    _swap_kept_restore!(acc_s, prop_s, ck, swap_hist, b_end, step0, n_props)

Puts back the after-burn-in swap counts on a resume. A checkpoint written
before they existed is rebuilt from the per-step swap history (each step
proposes `n_props` swaps per pair), rows `b_end + 1 : step0`.
"""
function _swap_kept_restore!(acc_s, prop_s, ck, swap_hist, b_end::Integer,
                             step0::Integer, n_props::Integer)
    if hasproperty(ck, :accept_swap_s)
        acc_s .= ck.accept_swap_s; prop_s .= ck.propose_swap_s
        return acc_s, prop_s
    end
    fill!(acc_s, 0.0); fill!(prop_s, 0)
    for i in (b_end + 1):step0, t in eachindex(acc_s)
        acc_s[t]  += swap_hist[i, t] * n_props
        prop_s[t] += n_props
    end
    return acc_s, prop_s
end
