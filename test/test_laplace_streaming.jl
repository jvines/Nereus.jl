# Frozen pre-streaming implementation, including its density convention check.
# Keep this independent of the streaming helpers: it is the numerical oracle.
# Force the single-component path when comparing this oracle or its memory
# budget; dominant-component selection is covered by test_bridge_mixture.jl.
using Test, Nereus, Random, Statistics, LinearAlgebra, Distributions
using MCMCChains
using Nereus: NereusTarget, cyclic_inclination_indices, spin_canon,
              fold_cyclic_inclinations!, spin_canon!, transform_forward,
              transform_logabsdetjac_inv, n_folds, _BridgeEvaluator,
              _bridge_ntasks, _bridge_logdensity!, _bridge_eval!

function _old_mode_laplace(target::NereusTarget, chains::MCMCChains.Chains;
                               mode_frac::Real = 0.3)
    try
        target.transform === nothing && return NaN
        nms = target.params.layout.unfrozen_names
        d = length(nms)
        d >= 1 || return NaN
        # Resume tests define an unrelated Main._draws helper in shared shards.
        # Qualify the package reader so their include order cannot change this oracle.
        cols = [Nereus._draws(chains, Symbol(nm)) for nm in nms]
        N = length(cols[1])
        lp = :lp in names(chains) ? Float64.(Nereus._draws(chains, :lp)) : fill(NaN, N)
        N >= 2d + 2 || return NaN
        pt = target.transform
        # Cyclic inclinations folded to [0, π] (src/circular.jl), and the
        # stellar spin put in its reported representative (`spin_flip`): one
        # representative's mode, whose Laplace volume holds half of Z per fold
        # -- the mirror ones hold the rest (`n_folds` below).
        cinc = cyclic_inclination_indices(target.params)
        sc = spin_canon(target.params)
        Y = Matrix{Float64}(undef, d, N)
        @inbounds for i in 1:N
            xi = Float64[cols[j][i] for j in 1:d]
            fold_cyclic_inclinations!(xi, target.params; idx = cinc, sf = nothing)
            spin_canon!(xi, sc)
            Y[:, i] = transform_forward(xi, pt)
        end
        good = vec(all(isfinite, Y; dims = 1))
        any(isfinite, lp) && (good .&= isfinite.(lp))
        count(good) >= 2d + 2 || return NaN
        Y = Y[:, good]; lp = lp[good]; Nk = length(lp)
        logq = _old_laplace_logq(target, Y, lp)
        logq === nothing && return NaN
        imax = argmax(logq); mode = Y[:, imax]
        Σ  = cov(Y; dims = 2) + 1e-8 * I(d)
        Lc = cholesky(Symmetric(Σ)).L
        md = [norm(Lc \ (Y[:, i] .- mode)) for i in 1:Nk]
        sel = md .< quantile(md, mode_frac)
        # The draws within a Mahalanobis radius √q of a Gaussian's centre have
        # covariance c·Σ, c = F_{d+2}(q) / F_d(q) (F_k the χ²_k CDF): for d = 7
        # and the inner 30%, c = 0.46 and ½·logdet is short by 2.7 in ln Z. Undo it.
        local_ = count(sel) >= 2d + 2
        Yc = local_ ? Y[:, sel] : Y
        Sc = cov(Yc; dims = 2) + 1e-8 * I(d)
        shrink = 0.0
        if local_
            f = count(sel) / Nk
            c = cdf(Chisq(d + 2), quantile(Chisq(d), f)) / f
            shrink = d * log(c)
        end
        lz = logq[imax] + 0.5 * d * log(2π) + 0.5 * (logdet(Symmetric(Sc)) - shrink)
        nf = n_folds(sc, cinc)
        return nf == 0 ? lz : lz + nf * log(2.0)
    catch
        return NaN
    end
end

function _old_laplace_logq(target::NereusTarget, Y::AbstractMatrix, lp::AbstractVector)
    pt = target.transform
    N = size(Y, 2)
    # bridge's per-task evaluators: thread-safe scratch, and the same
    # unconstrained log density (`_bridge_logdensity!`).
    evs = [_BridgeEvaluator(target) for _ in 1:max(1, _bridge_ntasks(N))]
    lj = [Float64(transform_logabsdetjac_inv(Y[:, i], pt)) for i in 1:N]
    k = unique(round.(Int, range(1, N; length = min(N, 8))))
    fk = [_bridge_logdensity!(evs[1], Y[:, i]) for i in k]
    tol(v) = 1e-6 + 1e-10 * abs(v)
    if all(isfinite, lp[k]) && all(isfinite, fk)
        all(abs(lp[i] + lj[i] - f) <= tol(f) for (i, f) in zip(k, fk)) && return lp .+ lj
        all(abs(lp[i] - f) <= tol(f) for (i, f) in zip(k, fk)) && return Vector{Float64}(lp)
    end
    q = Vector{Float64}(undef, N)
    _bridge_eval!(q) do c, i
        _bridge_logdensity!(evs[c], Y[:, i])
    end
    return any(isfinite, q) ? q : nothing
end

# The offset-only RV fixture from test_bridge_config.jl; ten independent
# instruments make a cheap ten-dimensional Gaussian for the allocation test.
function _ls_target(d = 1; gaussian = false)
    instruments = ntuple(i -> Symbol("LS$i"), d)
    series = ntuple(d) do _
        (data = (t = 2459000.0 .+ collect(1.0:12.0),
                 rv = repeat([-0.5, 0.5], 6), rv_err = ones(12)),
         gamma = gaussian ? NormalPrior(0.0, 3.0) : UniformPrior(-10.0, 10.0),
         sigma = 0.0)
    end
    return build_target(rv = NamedTuple{instruments}(series))
end

function _ls_compare(target, chains; fractions = (0.0, 0.1, 0.3, 1.0))
    for f in fractions
        expected = _old_mode_laplace(target, chains; mode_frac = f)
        actual = mode_laplace_evidence(target, chains; mode_frac = f, mixture = false)
        @test isfinite(expected)
        @test isapprox(actual, expected; atol = 1e-8, rtol = 0)
    end
end

@testset "streaming mode-Laplace evidence" begin
    @testset "reusable buffers and sample covariance" begin
        # Exercise all four inverse transforms, including the scratch path
        # used when lp is absent or does not match either convention.
        pt = Nereus.PackedTransforms([0, 1, 2, 3], [0.0, -2.0, 4.0, 1e-20],
                                     [0.0, 3.0, 0.0, 1e20])
        x = [0.3, 0.8, 7.2, 1e-8]
        y = transform_forward(x, pt)
        buffer = similar(x)
        @test Nereus.transform_inverse!(buffer, y, pt) === buffer
        @test buffer ≈ x rtol = 1e-12

        Y = randn(MersenneTwister(817), 10, 2048)
        Y[2, :] .= 0.25 .* Y[1, :] .+ 0.75 .* Y[2, :]
        Y .+= 12.0
        mu, delta, S = zeros(10), zeros(10), zeros(10, 10)
        for i in axes(Y, 2)
            Nereus._laplace_cov_update!(mu, S, delta, view(Y, :, i), i)
        end
        Nereus._laplace_cov_finish!(S, size(Y, 2))
        @test mu ≈ vec(mean(Y; dims = 2)) rtol = 1e-12
        @test S ≈ cov(Y; dims = 2) + 1e-8 * I(10) rtol = 1e-10
    end

    target = _ls_target()
    res = sample_pt_emcee(target, target.data; n_temps = 2, n_walkers = 16,
                         n_steps = 200, n_burnin = 100, seed = 42,
                         bridge_n = 0, show_progress = false)
    _ls_compare(target, res.chains)
    @test res.log_evidence_laplace === mode_laplace_evidence(target, res.chains)

    # Conventions: bounded lp, unconstrained lp, missing lp, mismatched lp,
    # and entirely nonfinite lp (which must not filter otherwise good draws).
    nms = Symbol.(target.params.layout.unfrozen_names)
    idx = Int[findfirst(==(nm), names(res.chains)) for nm in nms]
    X = res.chains.value.data[:, idx, :]
    q = Array{Float64}(undef, size(X, 1), 1, size(X, 3))
    ev = _BridgeEvaluator(target)
    for c in axes(X, 3), i in axes(X, 1)
        q[i, 1, c] = _bridge_logdensity!(ev, transform_forward(X[i, :, c], target.transform))
    end
    _ls_compare(target, Chains(cat(X, q; dims = 2), vcat(nms, :lp)))
    _ls_compare(target, Chains(X, nms))
    _ls_compare(target, Chains(cat(X, q .+ 100; dims = 2), vcat(nms, :lp)))
    _ls_compare(target, Chains(cat(X, fill(NaN, size(q)); dims = 2), vcat(nms, :lp)))
    _ls_compare(target, Chains(Float32.(res.chains.value.data), names(res.chains));
                fractions = (0.3,))

    scratch = zeros(length(nms))
    y = transform_forward(X[1, :, 1], target.transform)
    @test _bridge_logdensity!(ev, y, scratch) == _bridge_logdensity!(ev, y)

    # Filtering changes the eight probe positions. Include invalid y and lp
    # in different walkers to check flattened order and the compacted distances.
    mixed = copy(res.chains.value.data)
    lpidx = findfirst(==(:lp), names(res.chains))
    mixed[1, 1, 1] = NaN
    mixed[3, lpidx, 2] = -Inf
    mixed[end, lpidx, end] = NaN
    _ls_compare(target, Chains(mixed, names(res.chains)))
    @test isnan(mode_laplace_evidence(target, res.chains[1:2, :, 1:1]))

    @testset "allocation budget" begin
        rng = MersenneTwister(6519)
        tg = _ls_target(10; gaussian = true)
        d = length(tg.params.layout.unfrozen_names)
        @test d == 10
        N = 200_000
        cube = Array{Float64}(undef, N ÷ 4, d + 1, 4)
        y = zeros(d)
        evaluator = _BridgeEvaluator(tg)
        # Independent draws from the exact offset posterior; lp is evaluated
        # outside @allocated, so the measured call can use its cached density.
        for c in axes(cube, 3), i in axes(cube, 1)
            randn!(rng, y)
            y ./= sqrt(12 + 1 / 9)
            cube[i, 1:d, c] = y
            cube[i, d + 1, c] = _bridge_logdensity!(evaluator, y)
        end
        ch = Chains(cube, vcat(Symbol.(tg.params.layout.unfrozen_names), :lp))
        # Warm the exact target/chain types without processing the large chain twice.
        @test isfinite(mode_laplace_evidence(tg, ch[1:100, :, :]; mixture = false))
        result = Ref(NaN)
        bytes = @allocated begin
            result[] = mode_laplace_evidence(tg, ch; mixture = false)
        end
        @test isfinite(result[])
        @test bytes < 10 * N * sizeof(Float64) + 64 * 1024^2
        # Ten-dimensional numerical equivalence, including the local selection.
        _ls_compare(tg, ch[1:300, :, :])
    end
end
