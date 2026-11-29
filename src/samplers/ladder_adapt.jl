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
