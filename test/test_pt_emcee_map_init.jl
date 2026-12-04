using Test, Nereus, Random, JSON3, MCMCChains, Serialization

# Holding the offset away from its joint optimum makes the nuisance MAP
# (jitter) measurably different, and checks that fixed means fixed for MAP only.
_map_init_target() = build_target(rv = (X = (
    data = (t = [2459001.0, 2459002.0, 2459003.0, 2459004.0],
            rv = [-1.0, 1.0, -1.0, 1.0], rv_err = fill(0.5, 4)),
    gamma = UniformPrior(-5.0, 5.0), sigma = UniformPrior(0.01, 5.0)),))

@testset "conditional MAP initialization" begin
    tg = _map_init_target()
    before = Nereus.content_hash(tg.params)
    init = Dict("gamma_X" => 2.0, "sigma_X" => 2.0)
    fixed = Dict("gamma_X" => 2.0)
    x = Nereus._pt_map_center(tg; map_init = init, map_fixed = fixed, seed = 12)
    jg, js = indexin(["gamma_X", "sigma_X"], tg.params.layout.unfrozen_names)
    @test x[jg] == 2.0
    # sigma^2 = mean((v-gamma)^2) - error^2 = 5 - .25.
    @test x[js] ≈ sqrt(4.75) atol = 1e-3
    @test before == Nereus.content_hash(tg.params)
    @test x == Nereus._pt_map_center(tg; map_init = init, map_fixed = fixed, seed = 12)
    all_fixed = Dict("gamma_X" => 2.0, "sigma_X" => 1.0)
    @test Nereus._pt_map_center(tg; map_fixed = all_fixed) ==
          [all_fixed[nm] for nm in tg.params.layout.unfrozen_names]
    @test_throws ArgumentError Nereus._pt_map_center(tg; map_fixed = Dict("bad" => 1))
    @test_throws ArgumentError Nereus._pt_map_center(tg; map_init = Dict("gamma_X" => 10))
    @test_throws ArgumentError Nereus._pt_map_center(tg; map_fixed = Dict("gamma_X" => NaN))
    # Dicts decoded by run_job remain dicts, including Symbol keys in JSON3.
    opts = JSON3.read("{\"map_init\":{\"gamma_X\":2},\"map_fixed\":{\"gamma_X\":2},\"map_scatter_scale\":0.0001,\"stray_reset\":true}")
    kw = Dict(Symbol(k) => v for (k, v) in pairs(opts))
    @test Nereus._assert_supported_kwargs(sample_pt_emcee, kw; name = "pt_emcee") === nothing
    @test Nereus._pt_map_center(tg; map_init = opts.map_init, map_fixed = opts.map_fixed)[jg] == 2.0

    r = sample_pt_emcee(tg, tg.data; init_strategy = :map_scatter,
        map_init = init, map_fixed = fixed, map_scatter_scale = 1e-4,
        n_temps = 2, n_walkers = 8, n_steps = 12, n_burnin = 4,
        seed = 12, show_progress = false, bridge_headline = false)
    @test :gamma_X in names(r.chains)
    @test length(unique(vec(r.chains.value.data[:, jg, :]))) > 1
    cfg = Dict{String,Any}("sampler" => Dict("name" => "pt_emcee", "kwargs" => Dict(
        "init_strategy" => "map_scatter", "map_init" => init, "map_fixed" => fixed,
        "map_scatter_scale" => 1e-4, "n_temps" => 2, "n_walkers" => 8,
        "n_steps" => 12, "n_burnin" => 4, "show_progress" => false)))
    mktempdir() do dir
        cfg["output_dir"] = dir
        dispatched = Nereus._dispatch_sampler(cfg, tg, tg.data, 12)
        summary = Dict{String,Any}()
        Nereus._populate_summary!(summary, dispatched, tg.params, dispatched.chains)
        @test summary["stray_resets"] == dispatched.stray_resets
    end
    @test_throws ArgumentError sample_pt_emcee(tg, tg.data; map_fixed = fixed)
    @test_throws ArgumentError sample_pt_emcee(tg, tg.data; map_scatter_scale = 0)
end

@testset "conditional MAP uses physical density coordinates" begin
    channel = Dict("source" => "PM", "data" => Dict("T" => (
        t = 2459000.0 .+ [0.0, 0.1, 0.2, 0.3], flux = ones(4), flux_err = fill(0.01, 4))))
    planets = (b = (P = UniformPrior(2.9, 3.1), rr = UniformPrior(0.05, 0.15),
        b = UniformPrior(0.0, 0.8), sesinw = UniformPrior(-0.3, 0.3),
        secosw = UniformPrior(-0.3, 0.3)),)
    tg = Nereus._target_from([channel], planets; use_rho_s = true, time_anchor = :phic,
        priors = Dict("rho_s" => NormalPrior(1.0, 0.1, 0.5, 2.0)))
    @test Nereus.density_active(tg.params)
    physical = Nereus.without_density_reparam(tg)
    x = Nereus._draw_from_prior(physical, MersenneTwister(32))
    fixed = Dict(zip(physical.params.layout.unfrozen_names, x))
    center = Nereus._pt_map_center(tg; map_fixed = fixed)
    @test Nereus.density_old_x(center, tg.params, physical.params) ≈ x
    @test isfinite(Nereus.logdensity_bounded(tg, center))
    # In particular, rho_circ must scatter on a local scale, despite its
    # many-decade artificial prior span. Every initialized cache is finite.
    mktempdir() do dir
        path = joinpath(dir, "density.jls")
        sample_pt_emcee(tg, tg.data; init_strategy = :map_scatter, map_fixed = fixed,
            map_scatter_scale = 1e-4, n_temps = 2, n_walkers = 30,
            n_steps = 1, n_burnin = 4, checkpoint = path,
            show_progress = false, bridge_headline = false)
        saved = open(deserialize, path).state
        @test all(isfinite, saved.logπ) && all(isfinite, saved.logL)
    end
end
