# Multimodal bridge reference. EM uses a bounded, evenly spaced sample of the
# whitened chain; component fractions and t moments use EVERY finite draw.
# Its private RNG never advances the estimator's proposal/bootstrap streams.
using LinearAlgebra: LowerTriangular, isposdef, dot

const _BRIDGE_MIX_FIT_MAX = 10_000
const _BRIDGE_MIX_MIN_WEIGHT = 0.02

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
    _bridge_mixture(D, moments) -> nothing or (; logq, labels, bic, gaussian)

Select 1..4 full-covariance Gaussian components by BIC in whitened space.
Reject candidates with a component below 2% (soft fit weight or full-chain
hard fraction), or too few draws to fit its covariance. A single-component
winner returns `nothing`: the caller retains the original proposal and RNG.
Labels are UInt8 in chain order; zero denotes a nonfinite transformed draw.
The selected proposal is a normalized Student-t mixture with ν=4 and cluster
fractions as weights. As for the legacy t, the fitted covariance is its scale.
`gaussian` retains the soft EM fit in whitened space for modal diagnostics;
hard-assignment moments must not be used to infer the number of density modes.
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
        components = _BridgeLogq[]
        for k in 1:K
            S = covs[k]
            L = cholesky(Symmetric(S + 1e-10I)).L
            push!(components, _BridgeLogq(mus[:, k], L, :student, 4.0))
        end
        best_bic = bic
        best = (; logq = _BridgeMixtureLogq(components, counts ./ n), labels, bic,
                  gaussian = fit.model)
    end
    return best
end

# Responsibilities and derivatives of the SOFT Gaussian mixture in whitened
# coordinates. Its log-density Hessian is E[v*v' - P] - E[v]*E[v]', where
# v = P*(mu - x) and P is the component precision.
function _bridge_mix_geometry(model, precisions, x)
    d, K = length(x), length(model.weights)
    z = zeros(d)
    logs = [log(model.weights[k]) + _bridge_logq!(z, model.components[k], x)
            for k in 1:K]
    r = exp.(logs .- maximum(logs))
    r ./= sum(r)
    A, b, g, H = zeros(d, d), zeros(d), zeros(d), zeros(d, d)
    for k in 1:K
        P = precisions[k]
        mu = model.components[k].μ
        v = P * (mu - x)
        A .+= r[k] .* P
        b .+= r[k] .* (P * mu)
        g .+= r[k] .* v
        H .+= r[k] .* (v * v' - P)
    end
    H .-= g * g'
    return (; A, b, g, H)
end

# Gaussian mean shift has a positive-definite update matrix and increases the
# mixture density. A converged endpoint counts only if it is a strict local
# maximum; a saddle or unresolved/flat fit leaves Laplace on all its draws.
function _bridge_mix_mode(model, precisions, initial)
    x = copy(initial)
    for _ in 1:2000
        geom = _bridge_mix_geometry(model, precisions, x)
        next = cholesky(Symmetric(geom.A)) \ geom.b
        delta = next - x
        x = next
        if dot(delta, geom.A * delta) <= 1e-16
            endpoint = _bridge_mix_geometry(model, precisions, x)
            isposdef(Symmetric(-endpoint.H)) || return nothing
            # Also check stationarity in local covariance units.
            step = cholesky(Symmetric(endpoint.A)) \ endpoint.g
            dot(step, endpoint.A * step) <= 1e-14 || return nothing
            return (; x, A = endpoint.A)
        end
    end
    return nothing
end

"""
    _bridge_dominant_draws(mix) -> nothing or Vector{Int}

Keep all draws unless the soft Gaussian fit resolves distinct density maxima.
Mean shift from each component mean groups components reaching the same strict
maximum. Components approximating one skewed/broad mode remain together; the
largest modal group is selected by its total full-chain fraction. This decision
does not change BIC selection or the bridge proposal.
"""
function _bridge_dominant_draws(mix)
    model = mix.gaussian
    precisions = [begin
        Li = inv(LowerTriangular(c.L))
        Matrix(Li' * Li)
    end for c in model.components]
    modes = []
    groups = zeros(Int, length(model.weights))
    for k in eachindex(groups)
        endpoint = _bridge_mix_mode(model, precisions, model.components[k].μ)
        endpoint === nothing && return nothing
        group = findfirst(modes) do mode
            delta = endpoint.x - mode.x
            # Numerical equality of stationary points, in local sigma units.
            dot(delta, ((endpoint.A + mode.A) / 2) * delta) <= 1e-8
        end
        if group === nothing
            push!(modes, endpoint)
            group = length(modes)
        end
        groups[k] = group
    end
    length(modes) > 1 || return nothing
    fractions = zeros(length(modes))
    for k in eachindex(groups)
        fractions[groups[k]] += mix.logq.weights[k]
    end
    dominant = argmax(fractions)
    return findall(k -> k != 0 && groups[Int(k)] == dominant, mix.labels)
end

# Conditional draws retain their order within each walker. Use the same number
# from every walker so the multi-chain ESS can account for disagreement; a
# component missing from a walker cannot establish a trustworthy covariance.
# Rank bulk ESS is invariant under each scalar unconstraining transform, so
# bounded columns suffice except where a physical spin fold couples columns.
function _bridge_component_column(D, indices, n, j)
    column = Matrix{Float64}(undef, n, length(indices))
    y = D.sc === nothing ? nothing : zeros(length(D.cols))
    for c in eachindex(indices), r in 1:n
        i = indices[c][r]
        if y === nothing
            v = _bridge_value(D, D.cols[j], i)
            column[r, c] = j in D.cinc ? fold_inclination(v) : v
        else
            _bridge_draw!(y, D, i)
            column[r, c] = y[j]
        end
    end
    return column
end

function _bridge_component_diagnostics(D, mix)
    K, C = length(mix.logq.weights), D.N ÷ D.n_iter
    out = [(; ess = NaN, why = "") for _ in 1:K]
    for k in 1:K
        indices = [findall(==(k), view(mix.labels, ((c - 1) * D.n_iter + 1):(c * D.n_iter))) .+
                   (c - 1) * D.n_iter for c in 1:C]
        n = minimum(length, indices)
        if n < 10  # each split needs more than four observations
            short = count(v -> length(v) < 10, indices)
            out[k] = (; ess = NaN, why =
                "only $n conditional draws in the least-populated walker " *
                "($short of $C walkers have fewer than 10); need at least 10 " *
                "per walker to split the conditional sequences; run longer")
            continue
        end
        cond = _rank_diag_batch(
            [() -> _bridge_component_column(D, indices, n, j) for j in eachindex(D.cols)],
            :split2; n_max = n * C, src_bytes = 8)
        if !all(s -> isfinite(s.ess_bulk), cond)
            out[k] = (; ess = NaN, why =
                "non-finite conditional ESS (constant or degenerate " *
                "within-component columns); run longer and check that every " *
                "walker explores the component")
            continue
        end
        # Mode fractions need independent visits as well as conditional shape
        # information. Indicator ESS times its fraction estimates the effective
        # observations in this component, rather than borrowing the global ESS.
        visits = _rank_diag_batch(
            [() -> Float64.(reshape(mix.labels .== k, D.n_iter, C))],
            :split2; n_max = D.N, src_bytes = 8)[1].ess_bulk
        if !isfinite(visits)
            out[k] = (; ess = NaN, why =
                "non-finite component-visit ESS; run longer with walkers " *
                "that visit every component")
            continue
        end
        out[k] = (; ess = min(n * C, minimum(s.ess_bulk for s in cond),
                             visits * mix.logq.weights[k]), why = "")
    end
    return out
end

_bridge_component_ess(D, mix) = [s.ess for s in _bridge_component_diagnostics(D, mix)]
