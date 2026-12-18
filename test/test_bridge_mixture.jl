using Test, Nereus, Random, Statistics, LinearAlgebra, MCMCChains
using Distributions: Normal, quantile
using Nereus: _BridgeDraws, _bridge_moments, _BridgeLogq, _bridge_logq!,
              _bridge_iterate, _bridge_bootstrap

function _bm_draws(Y)
    d, n = size(Y)
    ch = Chains(reshape(permutedims(Y), n, d, 1), Symbol.("x" .* string.(1:d)))
    D = _BridgeDraws(ch, "x" .* string.(1:d), nothing)
    return D, _bridge_moments(D)
end

function _bm_offset_target(d = 1)
    keys = Tuple(Symbol.("I" .* string.(1:d)))
    instruments = ntuple(_ -> (
        data = (t = 2459000.0 .+ collect(1.0:12.0),
                rv = repeat([-0.5, 0.5], 6), rv_err = ones(12)),
        gamma = NormalPrior(0.0, 3.0), sigma = 0.0), d)
    return build_target(rv = NamedTuple{keys}(instruments))
end

# Exact iid draws from a normalized, separated two-Gaussian posterior.
function _bm_fixture(seed; n = 6000, d = 4, weight = 0.68, separation = 1e7)
    rng = MersenneTwister(seed)
    Y = randn(rng, d, n)
    for i in 1:n
        Y[1, i] += rand(rng) < weight ? -separation : separation
    end
    function lp(y)
        a = log(weight) - 0.5 * ((y[1] + separation)^2 + sum(abs2, view(y, 2:d)))
        b = log1p(-weight) - 0.5 * ((y[1] - separation)^2 + sum(abs2, view(y, 2:d)))
        m = max(a, b)
        return -7.0 - 0.5d * log(2π) + m + log(exp(a - m) + exp(b - m))
    end
    return Y, lp
end

function _bm_estimate(Y, lp, q, seed; n_prop = 4000, nb = 80)
    rng = MersenneTwister(seed)
    z = zeros(size(Y, 1))
    l1 = [lp(y) - _bridge_logq!(z, q, y) for y in eachcol(Y)]
    l2 = [begin
        y = Nereus._bridge_mixture_draw(rng, q)
        lp(y) - _bridge_logq!(z, q, y)
    end for _ in 1:n_prop]
    lz, _, ok = _bridge_iterate(l1, l2, 1000, 1e-10)
    boot, good, _ = _bridge_bootstrap(l1, l2, MersenneTwister(seed + 1), nb,
                                     1000, 1e-10; start = lz)
    return (; log_z = lz, se = std(boot[good]), converged = ok, l1, l2)
end

@testset "mixture bridge evidence" begin
    Y, lp = _bm_fixture(71)
    D, mom = _bm_draws(Y)
    fit = Nereus._bridge_mixture(D, mom)
    @test fit !== nothing
    @test length(fit.logq.components) == 2
    @test sort(fit.logq.weights) ≈ [0.32, 0.68] atol = 0.025
    @test all(>=(0.02), fit.logq.weights)
    # The mixture density includes every component and the same normalized
    # weights used for sampling, including in tails far from either mode.
    z = zeros(size(Y, 1))
    for y in (Y[:, 1], zeros(4), fill(1e8, 4))
        terms = [log(w) + _bridge_logq!(z, c, y)
                 for (w, c) in zip(fit.logq.weights, fit.logq.components)]
        ref = maximum(terms) + log(sum(exp.(terms .- maximum(terms))))
        @test _bridge_logq!(z, fit.logq, y) ≈ ref atol = 1e-12
    end
    b = _bm_estimate(Y, lp, fit.logq, 170)
    @test b.converged && 0 < b.se < 0.5
    @test abs(b.log_z + 7.0) < 3b.se

    # A single t spans the empty valley: essentially none of its draws reach
    # either unit-width mode. Use exactly the legacy draw and log-density.
    L = cholesky(Symmetric(mom.Σ + 1e-10I)).L
    single = _BridgeLogq(mom.μ, L, :student, 4.0)
    rng = MersenneTwister(170)
    z = zeros(size(Y, 1))
    l1 = [lp(y) - _bridge_logq!(z, single, y) for y in eachcol(Y)]
    l2 = [begin
        y = mom.μ + L * (randn(rng, 4) / sqrt(sum(abs2, randn(rng, 4)) / 4))
        lp(y) - _bridge_logq!(z, single, y)
    end for _ in 1:4000]
    lz, _, ok = _bridge_iterate(l1, l2, 1000, 1e-10)
    @test !ok || abs(lz + 7.0) > 0.5

    # The solver and bootstrap also work on either sample half.
    for inds in (1:3000, 3001:6000)
        half = _bm_estimate(Y[:, inds], lp, fit.logq, 171; nb = 40)
        @test half.converged && abs(half.log_z + 7.0) < 4half.se
    end
    # The same mixture ratios give identical bootstrap replicates at any
    # worker count; a zero-memory budget selects one worker in the public API.
    a = _bridge_bootstrap(b.l1, b.l2, MersenneTwister(9), 12, 1000, 1e-10;
                          workers = 1, start = b.log_z)
    c = _bridge_bootstrap(b.l1, b.l2, MersenneTwister(9), 12, 1000, 1e-10;
                          workers = 3, start = b.log_z)
    @test isequal(a, c)
end

@testset "mixture uncertainty over 20 independent seeds" begin
    estimates, errors = Float64[], Float64[]
    for seed in 1:20
        Y, lp = _bm_fixture(1000 + seed; n = 3000)
        D, mom = _bm_draws(Y)
        fit = Nereus._bridge_mixture(D, mom)
        @test fit !== nothing
        b = _bm_estimate(Y, lp, fit.logq, 2000 + seed)
        @test b.converged && isfinite(b.se) && b.se < 0.5
        push!(estimates, b.log_z); push!(errors, b.se)
    end
    # Broad finite-ensemble limits: reject both severe under-reporting and
    # errors inflated enough to conceal an inaccurate estimator.
    @test 0.5 < std(estimates) / sqrt(mean(abs2, errors)) < 2.0
    @test count(abs.(estimates .+ 7.0) .<= 3 .* errors) >= 18
    @test abs(mean(estimates) + 7.0) < 3std(estimates) / sqrt(20)
end

@testset "single-component path stays bit-for-bit" begin
    tg = build_target(rv = (A = (
        data = (t = 2459000.0 .+ collect(1.0:12.0),
                rv = repeat([-0.5, 0.5], 6), rv_err = ones(12)),
        gamma = NormalPrior(0.0, 3.0), sigma = 0.0),))
    Y = randn(MersenneTwister(81), 6000, 1, 1) ./ sqrt(12 + 1 / 9)
    ch = Chains(Y, Symbol.(tg.params.layout.unfrozen_names))
    D = _BridgeDraws(ch, tg.params.layout.unfrozen_names, tg.transform)
    @test Nereus._bridge_mixture(D, _bridge_moments(D)) === nothing
    for proposal in (:student, :gaussian)
        kw = (; n_proposal = 1000, n_bootstrap = 20, seed = 97, proposal)
        @test isequal(bridge_evidence(tg, ch; kw...),
                      bridge_evidence(tg, ch; kw..., mixture = false))
    end
    @test mode_laplace_evidence(tg, ch) ===
          mode_laplace_evidence(tg, ch; mixture = false)
end

@testset "dominant Laplace component and minimum cluster fraction" begin
    # A rare, narrow, higher-density alias must not anchor mode-Laplace.
    tg = build_target(rv = (A = (
        data = (t = 2459000.0 .+ collect(1.0:12.0),
                rv = repeat([-0.5, 0.5], 6), rv_err = ones(12)),
        gamma = NormalPrior(0.0, 3.0), sigma = 0.0),))
    rng = MersenneTwister(32)
    x = vcat(4 .+ 0.3randn(rng, 9700), 0.03randn(rng, 300))
    ch = Chains(reshape(x, :, 1, 1), Symbol.(tg.params.layout.unfrozen_names))
    D = _BridgeDraws(ch, tg.params.layout.unfrozen_names, tg.transform)
    fit = Nereus._bridge_mixture(D, _bridge_moments(D))
    @test fit !== nothing && length(fit.logq.weights) == 2
    dominant = findall(==(argmax(fit.logq.weights)), fit.labels)
    ref = mode_laplace_evidence(tg, ch[dominant, :, :]; mixture = false)
    @test isfinite(ref) && mode_laplace_evidence(tg, ch) === ref

    # Exercise the actual threaded ratio builder, including serial proposal
    # RNG order, against the selected mixture's manual ratios.
    tm = Dict{String, Any}()
    rs = Nereus._bridge_ratios(tg, ch, 400, 51, :gaussian, false, tm; use_lp = false)
    @test tm["proposal_components"] == 2
    @test tm["proposal_weights"] == fit.logq.weights
    evaluator = Nereus._BridgeEvaluator(tg)
    z, y = zeros(1), zeros(1)
    expected = [begin
        Nereus._bridge_draw!(y, D, i)
        Nereus._bridge_logdensity!(evaluator, y) - _bridge_logq!(z, fit.logq, y)
    end for i in 1:D.N]
    @test rs.l1 == expected
    rngq = MersenneTwister(51)
    expected = [begin
        yq = Nereus._bridge_mixture_draw(rngq, fit.logq)
        Nereus._bridge_logdensity!(evaluator, yq) - _bridge_logq!(z, fit.logq, yq)
    end for _ in 1:400]
    @test rs.l2 == expected

    Y = reshape(vcat(randn(rng, 9950), 100 .+ randn(rng, 50)), 1, :)
    D, mom = _bm_draws(Y)
    # Candidate models containing a <2% component are rejected, not silently
    # truncated (which would change the proposal's normalization).
    fit = Nereus._bridge_mixture(D, mom)
    @test fit === nothing || all(>=(0.02), fit.logq.weights)
    Y[1, 10] = NaN
    D, mom = _bm_draws(Y)
    fit = Nereus._bridge_mixture(D, mom)
    @test fit === nothing || fit.labels[10] == 0
end

@testset "BIC can select four components" begin
    rng = MersenneTwister(56)
    Y = reshape(vcat([mu .+ 0.2randn(rng, 1000) for mu in (-12, -4, 4, 12)]...), 1, :)
    D, mom = _bm_draws(Y)
    fit = Nereus._bridge_mixture(D, mom)
    @test fit !== nothing && length(fit.logq.weights) == 4
    @test sort(fit.logq.weights) ≈ fill(0.25, 4) atol = 0.01
end

@testset "BIC keeps moderately separated genuine modes" begin
    # Equal unit Gaussians at +/-1.5 have two density maxima. Their separation
    # is below four pooled covariance sigma, including after hard assignment.
    Y, lp = _bm_fixture(128; n = 10_000, d = 1, weight = 0.5, separation = 1.5)
    D, mom = _bm_draws(Y)
    fit = Nereus._bridge_mixture(D, mom)
    @test fit !== nothing
    if fit !== nothing
        @test length(fit.logq.weights) == 2
        @test sort(fit.logq.weights) ≈ [0.5, 0.5] atol = 0.04
        b = _bm_estimate(Y, lp, fit.logq, 129)
        @test b.converged && 0 < b.se < 0.5
        @test abs(b.log_z + 7.0) < 3b.se
    end
end

@testset "Gaussian components approximating one mode do not trim Laplace" begin
    # This Gaussian mixture is unimodal: equal variances and mean separation
    # 1.7 < 2 sigma. Its non-Gaussian shape still makes BIC prefer two Gaussians.
    # A symmetric quantile grid avoids accidental empirical extra modes.
    q = quantile.(Normal(), ((1:5000) .- 0.5) ./ 5000)
    x = vcat(q .- 0.85, q .+ 0.85)
    tg = _bm_offset_target()
    ch = Chains(reshape(x, :, 1, 1), Symbol.(tg.params.layout.unfrozen_names))
    D = _BridgeDraws(ch, tg.params.layout.unfrozen_names, tg.transform)
    fit = Nereus._bridge_mixture(D, _bridge_moments(D))
    @test fit !== nothing
    if fit !== nothing
        @test length(fit.logq.weights) == 2
    end
    @test mode_laplace_evidence(tg, ch) ===
          mode_laplace_evidence(tg, ch; mixture = false)
end

@testset "narrow rare mode below four pooled sigma still selects the dominant mode" begin
    # The 3% component is a separate, higher density peak, despite a pooled
    # mean separation of only 2.5 / sqrt((1 + 0.01^2)/2) ~= 3.54 sigma.
    qmain = quantile.(Normal(), ((1:9700) .- 0.5) ./ 9700)
    qalias = quantile.(Normal(), ((1:300) .- 0.5) ./ 300)
    x = vcat(2.5 .+ qmain, 0.01 .* qalias)
    tg = _bm_offset_target()
    ch = Chains(reshape(x, :, 1, 1), Symbol.(tg.params.layout.unfrozen_names))
    D = _BridgeDraws(ch, tg.params.layout.unfrozen_names, tg.transform)
    fit = Nereus._bridge_mixture(D, _bridge_moments(D))
    @test fit !== nothing
    if fit !== nothing
        # BIC may use multiple Gaussians to approximate the broad mode. The
        # independent oracle is the generating population, not a GMM label.
        selected = Nereus._bridge_dominant_draws(fit)
        @test selected !== nothing
        if selected !== nothing
            @test count(<=(9700), selected) / 9700 > 0.99
            @test count(>(9700), selected) / 300 < 0.05
        end
        # A tiny fraction of broad-mode draws overlap the narrow alias near
        # zero. At full covariance, excluding those few observations changes
        # ln Z by less than 0.05; excluding a broad-mode subcomponent does not.
        # The default inner-fraction accuracy is covered by test_mode_laplace.
        ref = mode_laplace_evidence(tg, ch[1:9700, :, :]; mixture = false, mode_frac = 1.0)
        @test isfinite(ref)
        @test mode_laplace_evidence(tg, ch; mode_frac = 1.0) ≈ ref atol = 0.05 rtol = 0
    end
end

@testset "one-parameter bridge diagnostics accept scalar table entries" begin
    tg = _bm_offset_target()
    for nchains in (1, 2)
        x = randn(MersenneTwister(132), 2000, 1, nchains) ./ sqrt(12 + 1 / 9)
        ch = Chains(x, Symbol.(tg.params.layout.unfrozen_names))
        stats = Nereus._bridge_guard_stats(ch, tg.params)
        @test isfinite(stats.n_eff) && stats.n_eff > 100
        @test isfinite(stats.rhat) && stats.rhat < 1.02
        guard = Nereus._bridge_guard(ch, tg.params)
        @test guard.ok && guard.need == 2
    end
end

@testset "bridge guard counts parameters in the selected mixture" begin
    tg = _bm_offset_target()
    rng = MersenneTwister(130)
    x = vcat([mu .+ 0.2randn(rng, 1000) for mu in (-12, -4, 4, 12)]...)
    shuffle!(rng, x)
    ch = Chains(reshape(x, :, 1, 1), Symbol.(tg.params.layout.unfrozen_names))
    D = _BridgeDraws(ch, tg.params.layout.unfrozen_names, tg.transform)
    fit = Nereus._bridge_mixture(D, _bridge_moments(D))
    @test fit !== nothing
    if fit !== nothing
        @test length(fit.logq.weights) == 4
        # Four means, four variances, and three independent mixing fractions.
        guard = Nereus._bridge_guard(ch, tg.params)
        @test guard.need == 11
        @test guard.ok
    end
end

@testset "bridge guard rejects a component with repeated dependent draws" begin
    tg = _bm_offset_target(5)
    rng = MersenneTwister(131)
    cube = randn(rng, 2000, 5, 2)
    for c in 1:2, block in 0:3
        rare = randn(rng, 5)
        rare[1] += 20.0
        # Each walker contributes only four independent rare vectors, but
        # 80 raw rare observations. Interspersing them keeps global ESS high.
        for j in randperm(rng, 500)[1:20]
            cube[500block + j, :, c] = rare
        end
    end
    ch = Chains(cube, Symbol.(tg.params.layout.unfrozen_names))
    stats = Nereus._bridge_guard_stats(ch, tg.params)
    @test stats.rhat <= Nereus._BRIDGE_RHAT_MAX
    @test stats.n_eff >= 41  # two * (five means + fifteen covariances) + weight
    D = _BridgeDraws(ch, tg.params.layout.unfrozen_names, tg.transform)
    fit = Nereus._bridge_mixture(D, _bridge_moments(D))
    @test fit !== nothing
    if fit !== nothing
        @test length(fit.logq.weights) == 2
        @test minimum(count(==(k), fit.labels) for k in 1:2) > 7
        guard = Nereus._bridge_guard(ch, tg.params)
        @test !guard.ok
        @test occursin("component", lowercase(guard.why))
    end
end

@testset "a distant tail draw does not defeat mixture initialization" begin
    rng = MersenneTwister(86)
    Y = reshape(vcat(-5 .+ 0.3randn(rng, 1500), 5 .+ 0.3randn(rng, 1500), 1000.0), 1, :)
    D, mom = _bm_draws(Y)
    fit = Nereus._bridge_mixture(D, mom)
    @test fit !== nothing
    if fit !== nothing
        @test all(>=(0.02), fit.logq.weights)
        @test all(>(0), fit.labels)
    end
end

@testset "component ESS explains missing conditional observations" begin
    tg = _bm_offset_target()
    rng = MersenneTwister(882)
    # Every component is globally well populated, but one walker has no
    # observations of the rare component. Global ESS cannot fill that gap.
    cube = randn(rng, 1000, 1, 2)
    ch = Chains(cube, Symbol.(tg.params.layout.unfrozen_names))
    D = _BridgeDraws(ch, tg.params.layout.unfrozen_names, tg.transform)
    labels = vcat(fill(UInt8(1), 900), fill(UInt8(2), 100), fill(UInt8(1), 1000))
    fit = (; labels, logq = (; weights = [0.95, 0.05]))
    guard = Nereus._bridge_guard(ch, tg.params; mixture_fit = fit)
    @test !guard.ok
    @test occursin("component 2", guard.why)
    @test occursin("0 conditional draws", guard.why)
    @test occursin("10", guard.why)
    @test occursin("run longer", guard.why)
    @test !occursin("ESS ?", guard.why)
end

@testset "component ESS explains degenerate conditional columns" begin
    tg = _bm_offset_target(2)
    x = Float64.(isodd.(1:2000))
    cube = randn(MersenneTwister(883), 1000, 2, 2)
    cube[:, 1, :] .= reshape(x, 1000, 2)
    ch = Chains(cube, Symbol.(tg.params.layout.unfrozen_names))
    D = _BridgeDraws(ch, tg.params.layout.unfrozen_names, tg.transform)
    fit = (; labels = UInt8.(1 .+ x), logq = (; weights = [0.5, 0.5]))
    guard = Nereus._bridge_guard(ch, tg.params; mixture_fit = fit)
    @test !guard.ok
    @test occursin("conditional ESS", guard.why)
    @test occursin("constant", guard.why)
    @test occursin("run longer", guard.why)
    @test !occursin("ESS ?", guard.why)
end
