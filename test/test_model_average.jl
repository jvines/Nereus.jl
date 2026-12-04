# Model averaging over noise models: BMA weights with ln Z resampling, stacking
# weights (Yao et al. 2018) with the Bayesian bootstrap, mixture resampling,
# the pointwise LOO outputs of compute_loo, and the exact leave-one-out refit,
# checked against closed forms.

using Nereus, Random, Statistics, Test, MCMCChains
using Random: MersenneTwister
using Nereus: bma_weights, stacking_weights, mixture_indices, loo_refit,
              kfold_lpd, kfold_folds, write_loo_pointwise, FixedPrior, UniformPrior

@testset "bma_weights" begin
    lz = [-10.0, -11.0, -14.0]
    r = bma_weights(lz, zeros(3); n_draws = 200)
    w = exp.(lz .- maximum(lz)); w ./= sum(w)
    @test r.w ≈ w
    @test all(r.w_sd .< 1e-12)                       # no ln Z error, no spread
    @test r.w_mean ≈ w
    r2 = bma_weights(lz, zeros(3); prior = [1, 1, 2], n_draws = 10)
    w2 = w .* [1, 1, 2]; w2 ./= sum(w2)
    @test r2.w ≈ w2
    # ln Z errors spread the weights, and the mean of two equal models stays 1/2
    r3 = bma_weights([0.0, 0.0], [1.0, 1.0]; n_draws = 20000, rng = MersenneTwister(3))
    @test r3.w ≈ [0.5, 0.5]
    @test abs(r3.w_mean[1] - 0.5) < 0.01
    @test r3.w_sd[1] > 0.1
    @test all(abs.(sum(r3.draws; dims = 1) .- 1) .< 1e-12)
    @test_throws ArgumentError bma_weights([0.0, NaN], [0.0, 0.0])
    @test_throws ArgumentError bma_weights([0.0, 1.0], [0.0])
end

@testset "stacking_weights" begin
    rng = MersenneTwister(5)
    # One model better everywhere: all the weight on it.
    n = 60
    L = hcat(fill(-1.0, n), fill(-3.0, n))
    @test stacking_weights(L; n_bb = 50).w ≈ [1.0, 0.0] atol = 1e-6
    # Each model better on half the points: the optimum is interior. Check it
    # against a grid over the simplex for K = 2.
    L = hcat([isodd(i) ? -1.0 : -4.0 for i in 1:n] .+ 0.1 .* randn(rng, n),
             [isodd(i) ? -3.5 : -1.2 for i in 1:n] .+ 0.1 .* randn(rng, n))
    r = stacking_weights(L; n_bb = 400, rng = rng)
    obj(w) = sum(log.(w .* exp.(L[:, 1]) .+ (1 - w) .* exp.(L[:, 2])))
    grid = 0:1e-4:1
    wbest = grid[argmax(obj.(grid))]
    @test abs(r.w[1] - wbest) < 2e-4
    @test r.elpd_stack ≈ obj(r.w[1]) atol = 1e-6
    @test 0 < r.w_sd[1] < 0.2
    @test r.w_lo[1] < r.w[1] < r.w_hi[1]
    # duplicated model: the objective is flat along the split, the total is fixed
    r2 = stacking_weights(hcat(L, L[:, 2]); n_bb = 10)
    @test r2.w[2] + r2.w[3] ≈ 1 - wbest atol = 1e-3
    @test_throws ArgumentError stacking_weights(hcat(L[:, 1], fill(-Inf, n)))
end

@testset "mixture_indices" begin
    idx = mixture_indices([100, 50, 10], [0.6, 0.4, 0.0], 50000; rng = MersenneTwister(2))
    ks = first.(idx)
    @test abs(count(==(1), ks) / 50000 - 0.6) < 0.01
    @test count(==(3), ks) == 0
    @test all(i <= 50 for (k, i) in idx if k == 2)
    @test_throws ArgumentError mixture_indices([10, 10], [0.0, 0.0], 5)
end

# White noise, known σ, a constant γ with a flat prior: the posterior of γ is
# N(ȳ, σ²/n) and the exact leave-one-out predictive is
# N(y_i; ȳ_{-i}, σ² (1 + 1/(n-1))).
@testset "compute_loo pointwise outputs and loo_refit (closed form)" begin
    rng = MersenneTwister(17)
    n, σ = 30, 2.0
    y = 5.0 .+ σ .* randn(rng, n)
    t = sort!(100 .* rand(rng, n))
    data = Data(; t_rv = t, rv = y, rv_err = fill(σ, n), rv_inst = ones(Int, n))
    params = Params(; max_kplanet = 0, planet_modes = PlanetDataSources[],
                      instruments = InstrumentConfig(rv = ["SIM"]), data = data, M_s = 1.0,
                      priors = Dict("sigma_SIM" => FixedPrior(0.0),
                                    "gamma_SIM" => UniformPrior(-100.0, 100.0)))
    @test params.layout.unfrozen_names == ["gamma_SIM"]
    nd = 4000
    g = mean(y) .+ σ / sqrt(n) .* randn(rng, nd)
    chains = Chains(reshape(g, nd, 1, 1), [:gamma_SIM])
    exact(i) = begin
        m = (sum(y) - y[i]) / (n - 1); v = σ^2 * (1 + 1 / (n - 1))
        -0.5 * log(2π * v) - (y[i] - m)^2 / (2v)
    end
    res = compute_loo(chains, params, data; n_draws = 2000, rng = rng, channels = :rv)
    @test length(res.elpd_i) == n
    @test sum(res.elpd_i) ≈ res.elpd_loo
    @test size(res.log_lik) == (n, res.n_draws)
    @test length(res.draw_idx) == res.n_draws
    @test res.channels === :rv
    @test maximum(abs.(res.elpd_i .- exact.(1:n))) < 0.02
    # the point furthest from the mean, refitted without it
    i = argmax(abs.(y .- mean(y)))
    e = loo_refit(chains, params, data, [i]; n_steps = 1500, n_burn = 500, n_keep = 3000,
                  n_walkers = 16, rng = MersenneTwister(4))
    @test abs(e[1] - exact(i)) < 0.03
    @test_throws ArgumentError loo_refit(chains, params, data, [n + 1])
    # K-fold: θ fitted without the whole fold F, so for i in F the predictive is
    # N(y_i; ȳ_{-F}, σ² (1 + 1/(n - |F|)))
    folds = kfold_folds(n, 3; rng = MersenneTwister(2))
    @test sort(reduce(vcat, folds)) == collect(1:n) && all(length(f) == 10 for f in folds)
    kf(i) = begin
        F = only(f for f in folds if i in f)
        m = (sum(y) - sum(y[F])) / (n - length(F)); v = σ^2 * (1 + 1 / (n - length(F)))
        -0.5 * log(2π * v) - (y[i] - m)^2 / (2v)
    end
    ek = kfold_lpd(chains, params, data, folds; n_steps = 1500, n_burn = 500, n_keep = 3000,
                   n_walkers = 16, rng = MersenneTwister(4))
    @test length(ek) == n
    @test maximum(abs.(ek .- kf.(1:n))) < 0.05
    @test_throws ArgumentError kfold_lpd(chains, params, data, folds[1:2]; n_steps = 20, n_burn = 10,
                                         n_walkers = 4)
    # which scoring model_average uses
    @test Nereus._lpd_plan([Int[], Int[]], true, 20) == "psis"
    @test Nereus._lpd_plan([[3], Int[]], true, 20) == "psis+refit"
    @test Nereus._lpd_plan([[3], collect(1:84)], true, 20) == "kfold"
    @test Nereus._lpd_plan([[3], collect(1:84)], false, 20) == "psis"
    # files
    dir = mktempdir()
    write_loo_pointwise(dir, res, data)
    lines = readlines(joinpath(dir, "loo_pointwise.csv"))
    @test length(lines) == n + 1
    @test startswith(lines[1], "channel,instrument,t,y,elpd_loo,pareto_k")
    @test length(readlines(joinpath(dir, "loo_loglik.csv"))) == n + 1
    @test_throws ArgumentError compute_loo(chains, params, data; channels = :phot)
end

# A NaN k̂ (degenerate PSIS tail fit) must not stop the JSON from being written:
# non-finite numbers go out as null and the NaN point counts as unreliable.
@testset "_write_model_average with a NaN Pareto k" begin
    kmat = [0.2 0.3; 0.9 NaN; 0.1 0.5]
    lpd = [-1.0 -1.1; -2.0 -2.2; -1.5 -1.4]
    bma = (w = [0.6, 0.4], w_sd = [0.1, NaN]); stk = (w = [0.5, 0.5], w_sd = [0.05, 0.05])
    d = Dict("K_k1" => [1.0, 2.0])
    r = Nereus.ModelAverageResult(["a", "b"], [1.0, Inf], [0.1, 0.1], ["bridge", "bridge"], bma, stk,
                                  lpd, kmat, [Int[], Int[]], "kfold", [d, d], d, d)
    dir = mktempdir()
    Nereus._write_model_average(dir, r)
    js = Nereus.JSON3.read(read(joinpath(dir, "model_average.json"), String))
    @test js.pareto_k_max[1] == 0.9
    @test js.pareto_k_max[2] === nothing
    @test collect(js.pareto_k_gt_0p7) == [1, 1]
    @test collect(js.pareto_k_nan) == [0, 1]
    @test js.log_z[2] === nothing
    @test js.bma.w_sd[2] === nothing
    @test js.lpd_method == "kfold"
end
