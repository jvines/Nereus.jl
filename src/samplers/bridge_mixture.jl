# Multimodal bridge reference. EM uses a bounded, evenly spaced sample of the
# whitened chain; component fractions and t moments use EVERY finite draw.
# Its private RNG never advances the estimator's proposal/bootstrap streams.
const _BRIDGE_MIX_FIT_MAX = 10_000
const _BRIDGE_MIX_MIN_WEIGHT = 0.02
const _BRIDGE_MIX_MIN_SEP = 4.0

struct _BridgeMixtureLogq
    components::Vector{_BridgeLogq}
    weights::Vector{Float64}
end

# Accumulate log-sum-exp without allocating a component-sized scratch buffer.
function _bridge_logq!(z::Vector{Float64}, q::_BridgeMixtureLogq, y::AbstractVector)
    v = -Inf
    @inbounds for k in eachindex(q.weights)
        a = log(q.weights[k]) + _bridge_logq!(z, q.components[k], y)
        if v == -Inf
            v = a
        elseif a != -Inf
            m = max(v, a)
            v = m + log1p(exp(min(v, a) - m))
        end
    end
    return v
end

function _bridge_mixture_draw(rng::AbstractRNG, q::_BridgeMixtureLogq)
    u, total = rand(rng), 0.0
    k = lastindex(q.weights)
    @inbounds for j in eachindex(q.weights)
        total += q.weights[j]
        if u < total
            k = j
            break
        end
    end
    c = q.components[k]
    return c.μ + c.L * (randn(rng, length(c.μ)) /
                       sqrt(sum(abs2, randn(rng, Int(c.ν))) / c.ν))
end

# Maximum-responsibility assignment, including Gaussian mixing fractions.
function _bridge_mix_label(z, components, weights, y)
    best, label = -Inf, 1
    @inbounds for k in eachindex(weights)
        v = log(weights[k]) + _bridge_logq!(z, components[k], y)
        if v > best
            best, label = v, k
        end
    end
    return label
end

# Full-covariance Gaussian M step. Work in centered coordinates, so very
# narrow modes are not lost to subtracting two nearly equal second moments.
function _bridge_mix_mstep(X, R)
    d, n = size(X)
    K = size(R, 1)
    weights = vec(sum(R; dims = 2))
    any(w -> w < max(d + 2, _BRIDGE_MIX_MIN_WEIGHT * n), weights) && return nothing
    components = _BridgeLogq[]
    for k in 1:K
        mu = zeros(d)
        @inbounds for i in 1:n, j in 1:d
            mu[j] += R[k, i] * X[j, i]
        end
        mu ./= weights[k]
        S = zeros(d, d)
        @inbounds for i in 1:n, b in 1:d, a in 1:b
            S[a, b] += R[k, i] * (X[a, i] - mu[a]) * (X[b, i] - mu[b])
        end
        @inbounds for b in 1:d, a in 1:b
            v = S[a, b] / weights[k]
            S[a, b] = S[b, a] = v
        end
        # A covariance floor in whitened units prevents a singular EM fit.
        L = cholesky(Symmetric(S + 1e-8I)).L
        push!(components, _BridgeLogq(mu, L, :gaussian, 4.0))
    end
    return (; components, weights = weights ./ n)
end

function _bridge_mix_estep!(R, X, model, z)
    ll = 0.0
    @inbounds for i in axes(X, 2)
        y = view(X, :, i)
        for k in eachindex(model.weights)
            R[k, i] = log(model.weights[k]) + _bridge_logq!(z, model.components[k], y)
        end
        m = maximum(view(R, :, i))
        total = 0.0
        for k in eachindex(model.weights)
            R[k, i] = exp(R[k, i] - m)
            total += R[k, i]
        end
        ll += m + log(total)
        for k in eachindex(model.weights)
            R[k, i] /= total
        end
    end
    return ll
end

function _bridge_mix_em(X, K, start)
    d, n = size(X)
    rng = MersenneTwister(7100 + start)
    centers = Matrix{Float64}(undef, d, K)
    centers[:, 1] = X[:, rand(rng, 1:n)]
    distances = fill(Inf, n)
    # Seed near the edge of the farthest 2% of draws, rather than at the
    # single farthest point. An isolated tail draw would otherwise seed a
    # singleton and make every multi-component start fail its weight floor.
    seed_rank = max(1, n - ceil(Int, _BRIDGE_MIX_MIN_WEIGHT * n) + 1)
    for k in 2:K
        @inbounds for i in 1:n
            dist = 0.0
            for j in 1:d
                dist += (X[j, i] - centers[j, k - 1])^2
            end
            distances[i] = min(distances[i], dist)
        end
        centers[:, k] = X[:, partialsortperm(distances, seed_rank)]
    end
    R = zeros(K, n)
    # A few Lloyd passes provide non-singular local covariances for EM.
    for _ in 1:8
        fill!(R, 0.0)
        @inbounds for i in 1:n
            best, label = Inf, 1
            for k in 1:K
                dist = 0.0
                for j in 1:d
                    dist += (X[j, i] - centers[j, k])^2
                end
                if dist < best
                    best, label = dist, k
                end
            end
            R[label, i] = 1.0
        end
        model = _bridge_mix_mstep(X, R)
        model === nothing && return nothing
        for k in 1:K
            centers[:, k] = model.components[k].μ
        end
    end
    model = _bridge_mix_mstep(X, R)
    z = zeros(d)
    previous = -Inf
    for _ in 1:100
        ll = _bridge_mix_estep!(R, X, model, z)
        if isfinite(previous) && abs(ll - previous) <= 1e-7 * max(1.0, abs(ll))
            return (; model, ll)
        end
        previous = ll
        model = _bridge_mix_mstep(X, R)
        model === nothing && return nothing
    end
    return (; model, ll = _bridge_mix_estep!(R, X, model, z))
end

"""
    _bridge_mixture(D, moments) -> nothing or (; logq, labels, bic)

Select 1..4 full-covariance Gaussian components by BIC in whitened space.
Reject candidates with a component below 2% (soft fit weight or full-chain
hard fraction), or too few draws to fit its covariance. A single-component
winner returns `nothing`: the caller retains the original proposal and RNG.
Labels are UInt8 in chain order; zero denotes a nonfinite transformed draw.
The selected proposal is a normalized Student-t mixture with ν=4 and cluster
fractions as weights. As for the legacy t, the fitted covariance is its scale.
"""
function _bridge_mixture(D::_BridgeDraws, mom)
    d, n = length(D.cols), mom.n
    n >= 2d + 2 || return nothing
    Lw = cholesky(Symmetric(mom.Σ + 1e-10I)).L
    whitening = _BridgeLogq(mom.μ, Lw, :gaussian, 4.0)
    m = min(n, _BRIDGE_MIX_FIT_MAX)
    ranks = unique(round.(Int, range(1, n; length = m)))
    indices = _bridge_kept_draws(mom.keep, n, ranks)
    X = Matrix{Float64}(undef, d, length(indices))
    y, z = zeros(d), zeros(d)
    for (j, i) in enumerate(indices)
        _bridge_draw!(y, D, i)
        _bridge_logq!(z, whitening, y)  # z now holds the whitened draw
        X[:, j] = z
    end
    nfit = size(X, 2)
    best_bic, best = Inf, nothing
    for K in 1:4
        # The same sample and parameter count for every candidate's BIC.
        fit = nothing
        for start in 1:(K == 1 ? 1 : 3)
            trial = _bridge_mix_em(X, K, start)
            trial === nothing && continue
            (fit === nothing || trial.ll > fit.ll) && (fit = trial)
        end
        fit === nothing && continue
        npar = K * (d + d * (d + 1) ÷ 2) + K - 1
        bic = -2fit.ll + npar * log(nfit)
        bic < best_bic || continue
        if K == 1
            best_bic, best = bic, nothing
            continue
        end
        # Classify and fit moments on all draws, streaming in chain order.
        labels = zeros(UInt8, D.N)
        counts, mus, M2 = zeros(Int, K), zeros(d, K), zeros(d, d, K)
        delta, scratch = zeros(d), zeros(d)
        @inbounds for i in 1:D.N
            mom.keep[i] || continue
            _bridge_draw!(y, D, i)
            _bridge_logq!(z, whitening, y)
            k = _bridge_mix_label(scratch, fit.model.components, fit.model.weights, z)
            labels[i] = UInt8(k)
            counts[k] += 1
            nk = counts[k]
            for a in 1:d
                delta[a] = y[a] - mus[a, k]
                mus[a, k] += delta[a] / nk
            end
            for b in 1:d, a in 1:b
                M2[a, b, k] += (nk - 1) / nk * delta[a] * delta[b]
            end
        end
        any(c -> c < max(d + 2, _BRIDGE_MIX_MIN_WEIGHT * n), counts) && continue
        covs = [Matrix(Symmetric(M2[:, :, k], :U)) / (counts[k] - 1) for k in 1:K]
        # A near-Gaussian posterior with mild skew is still split by BIC at 10^4
        # draws; only components whose means are separated by at least
        # _BRIDGE_MIX_MIN_SEP pooled-covariance sigma count as distinct modes.
        separated = true
        for a in 1:K, b in (a + 1):K
            dm = mus[:, a] - mus[:, b]
            m2 = dot(dm, cholesky(Symmetric((covs[a] + covs[b]) / 2 + 1e-10I)) \ dm)
            m2 >= _BRIDGE_MIX_MIN_SEP^2 || (separated = false)
        end
        separated || continue
        components = _BridgeLogq[]
        for k in 1:K
            S = covs[k]
            L = cholesky(Symmetric(S + 1e-10I)).L
            push!(components, _BridgeLogq(mus[:, k], L, :student, 4.0))
        end
        best_bic = bic
        best = (; logq = _BridgeMixtureLogq(components, counts ./ n), labels, bic)
    end
    return best
end
