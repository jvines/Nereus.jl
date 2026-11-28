# Smooth model of an activity indicator: the conditional mean of a
# quasi-periodic GP fitted to that indicator alone, and its analytic time
# derivative.
#
# Why. The FF'-style and phase-lag terms of `ActivityDecorrelation` need
# dI/dt of the indicator at the RV epochs. A finite difference between
# neighbouring RV epochs is not a derivative at the timescales that matter
# (P_rot ~ 10-50 d) when the sampling is irregular and seasonal: neighbours
# are days to months apart, and the "slope" is then the chord across a gap.
# The GP posterior mean is a smooth function of time through the noisy
# indicator, and its derivative is exact:
#
#   k(τ)  = a² exp(-τ²/2λ_e² - sin²(πτ/P)/2λ_p²)         (Rajpaul+ 2015 QP)
#   m(t*) = k(t*, t) α,         α = (K + N)⁻¹ (y - ȳ)
#   m'(t*) = ∂_{t*} k(t*, t) α, ∂_τ k = f'(τ) k,
#   f'(τ) = -τ/λ_e² - π/(2Pλ_p²) sin(2πτ/P)
#
# The same QP kernel the ActivityGP code uses (it is C^∞ at τ = 0, so the
# derivative exists; the celerite rotation kernel has a |τ| kink and does not
# give a usable derivative, see the warning in noise/activity_gp.jl). A dense
# Cholesky is fine here: one instrument's indicator has tens to a few hundred
# points, the hyperparameters are fitted ONCE (marginal likelihood on at most
# `_SMOOTH_FIT_MAX` points, Nelder-Mead from the best of a period grid) and
# then held fixed, so the sampler never pays for any of it.

using LinearAlgebra: cholesky!, Symmetric, diag
using Statistics: median, std, mean

"Minimum finite indicator points of an instrument for a GP fit."
const SMOOTH_MIN_POINTS = 6
const _SMOOTH_FIT_MAX = 300

"""
    IndicatorSmooth

The smooth model of one indicator for every RV epoch (length `n_rv`):
`value` (GP conditional mean), `deriv` (its analytic d/dt, per day) and, per
RV instrument index, the GP `period` and the timescale `tau_s = period/2π`
(NaN for an instrument with fewer than $(SMOOTH_MIN_POINTS) finite points: no
fit, all of its `value`/`deriv` are NaN) plus the fitted hyperparameters.
"""
struct IndicatorSmooth
    value::Vector{Float64}
    deriv::Vector{Float64}
    period::Vector{Float64}
    tau_s::Vector{Float64}
    hyper::Vector{Any}      # per instrument: NamedTuple (amp, period, lambda_e, lambda_p, noise) or nothing
    deriv_fb::Vector{Float64}   # `deriv`, central differences where an instrument has no fit
end

const _HYPER_KEYS = (:amp, :period, :lambda_e, :lambda_p, :noise)

@inline function _qp_logk(τ, P, λe, λp)
    s = sin(π * τ / P)
    return -τ * τ / (2 * λe * λe) - s * s / (2 * λp * λp)
end

# Negative marginal log-likelihood of y (centred) under QP + white noise.
function _qp_nll(D, y, e2, a, P, λe, λp, s)
    n = length(y)
    K = Matrix{Float64}(undef, n, n)
    a2 = a * a
    @inbounds for j in 1:n, i in 1:n
        K[i, j] = a2 * exp(_qp_logk(D[i, j], P, λe, λp))
    end
    jit = 1e-9 * a2 + s * s
    @inbounds for i in 1:n
        K[i, i] += jit + e2[i]
    end
    F = cholesky!(Symmetric(K); check = false)
    issuccess(F) || return 1e25
    z = F.L \ y
    return 0.5 * sum(abs2, z) + sum(log, diag(F.L))
end

_logistic(u) = 1 / (1 + exp(-u))

"""
    qp_smooth(t, y, e, tq; fixed = NamedTuple()) -> (mean, deriv, hyper) | nothing

GP conditional mean and analytic derivative at `tq` for the indicator `y`
(1σ errors `e`, may be zeros) observed at `t`, quasi-periodic kernel with
hyperparameters fitted by marginal likelihood. `fixed` holds any of `amp`,
`period`, `lambda_e`, `lambda_p`, `noise` to hold at a value (the rest are
fitted). Returns `nothing` when fewer than `SMOOTH_MIN_POINTS` finite points.
"""
function qp_smooth(t::AbstractVector{<:Real}, y::AbstractVector{<:Real},
                   e::AbstractVector{<:Real}, tq::AbstractVector{<:Real};
                   fixed = NamedTuple())
    ok = findall(i -> isfinite(y[i]) && isfinite(t[i]), eachindex(y))
    length(ok) >= SMOOTH_MIN_POINTS || return nothing
    tf = Float64.(t[ok]); yf = Float64.(y[ok])
    ef2 = [isfinite(e[i]) ? Float64(e[i])^2 : 0.0 for i in ok]
    ym = mean(yf)
    yc = yf .- ym
    sc = std(yc)
    sc > 0 || return nothing
    span = maximum(tf) - minimum(tf)
    span > 0 || return nothing
    # Fit on at most _SMOOTH_FIT_MAX points (evenly thinned); the conditioning
    # below uses all of them.
    nf = length(tf)
    sel = nf > _SMOOTH_FIT_MAX ? unique(round.(Int, range(1, nf; length = _SMOOTH_FIT_MAX))) : collect(1:nf)
    ts = tf[sel]; ys = yc[sel]; es2 = ef2[sel]
    D = ts .- ts'

    Pmin = 2.0
    Pmax = max(2Pmin, min(span / 2, 200.0))
    lo = (amp = log(0.05sc), period = log(Pmin), lambda_e = log(Pmin),
          lambda_p = log(0.1), noise = log(0.01sc))
    hi = (amp = log(5sc), period = log(Pmax), lambda_e = log(max(10span, 4Pmax)),
          lambda_p = log(5.0), noise = log(2sc))
    free = [k for k in _HYPER_KEYS if !haskey(fixed, k)]
    function θ_of(u)
        d = Dict{Symbol, Float64}()
        for (j, k) in enumerate(free)
            d[k] = exp(getfield(lo, k) + (getfield(hi, k) - getfield(lo, k)) * _logistic(u[j]))
        end
        for k in _HYPER_KEYS
            haskey(fixed, k) && (d[k] = Float64(fixed[k]))
        end
        return d
    end
    obj(u) = (d = θ_of(u); _qp_nll(D, ys, es2, d[:amp], d[:period], d[:lambda_e],
                                   d[:lambda_p], d[:noise]))
    function u_of(init::Dict)
        [clamp(log((log(init[k]) - getfield(lo, k)) /
                   (getfield(hi, k) - log(init[k]))), -8.0, 8.0) for k in free]
    end
    function clampinit(v, k)
        exp(clamp(log(v), getfield(lo, k) + 1e-3, getfield(hi, k) - 1e-3))
    end
    if !isempty(free)
        starts = Vector{Float64}[]
        Pgrid = haskey(fixed, :period) ? [Float64(fixed[:period])] :
                exp.(range(log(Pmin * 1.5), log(Pmax * 0.9); length = 10))
        for P in Pgrid
            init = Dict(:amp => clampinit(sc, :amp), :period => clampinit(P, :period),
                        :lambda_e => clampinit(max(3P, span / 3), :lambda_e),
                        :lambda_p => 0.6, :noise => clampinit(0.3sc, :noise))
            push!(starts, u_of(init))
        end
        costs = [obj(u) for u in starts]
        best = starts[sortperm(costs)[1:min(2, length(starts))]]
        ubest = best[1]; cbest = Inf
        for u0 in best
            r = Optim.optimize(obj, u0, Optim.NelderMead(),
                               Optim.Options(iterations = 250 * length(free)))
            if Optim.minimum(r) < cbest
                cbest = Optim.minimum(r); ubest = Optim.minimizer(r)
            end
        end
        hp = θ_of(ubest)
        # A QP kernel of period P also reproduces everything at P/2 (a sin²
        # with a small λ_p carries the harmonics): the marginal likelihood
        # cannot always tell them apart, and a doubled period doubles τ_s. Prefer
        # the shorter period when a fit started there is no worse by more than 2
        # in -ln L.
        if !haskey(fixed, :period) && hp[:period] / 2 > Pmin * 1.05
            init = Dict(:amp => hp[:amp], :period => hp[:period] / 2,
                        :lambda_e => hp[:lambda_e], :lambda_p => min(hp[:lambda_p] * 1.5, 4.9),
                        :noise => hp[:noise])
            for k in free
                init[k] = clampinit(init[k], k)
            end
            r = Optim.optimize(obj, u_of(init), Optim.NelderMead(),
                               Optim.Options(iterations = 250 * length(free)))
            Optim.minimum(r) < cbest + 2.0 && (hp = θ_of(Optim.minimizer(r)))
        end
    else
        hp = θ_of(Float64[])
    end
    a, P, λe, λp, s = hp[:amp], hp[:period], hp[:lambda_e], hp[:lambda_p], hp[:noise]

    # Condition on every finite point; predict mean and derivative at tq.
    n = length(tf)
    K = Matrix{Float64}(undef, n, n)
    a2 = a * a
    @inbounds for j in 1:n, i in 1:n
        K[i, j] = a2 * exp(_qp_logk(tf[i] - tf[j], P, λe, λp))
    end
    @inbounds for i in 1:n
        K[i, i] += 1e-9 * a2 + s * s + ef2[i]
    end
    F = cholesky!(Symmetric(K); check = false)
    issuccess(F) || return nothing
    α = F \ yc
    nq = length(tq)
    m = Vector{Float64}(undef, nq); dm = Vector{Float64}(undef, nq)
    @inbounds for i in 1:nq
        acc = 0.0; dacc = 0.0
        ti = Float64(tq[i])
        for j in 1:n
            τ = ti - tf[j]
            k = a2 * exp(_qp_logk(τ, P, λe, λp))
            fp = -τ / (λe * λe) - π / (2P * λp * λp) * sin(2π * τ / P)
            acc += k * α[j]
            dacc += fp * k * α[j]
        end
        m[i] = acc + ym; dm[i] = dacc
    end
    return m, dm, (amp = a, period = P, lambda_e = λe, lambda_p = λp, noise = s)
end
