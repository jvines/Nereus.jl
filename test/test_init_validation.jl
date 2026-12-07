using Test, Nereus, Random, JSON3, Logging

_quiet_init_job(path) = with_logger(() -> run_job(path), NullLogger())

function _init_target(; unconstrained = false)
    tg = build_target(rv = (X = (
        data = (t = [2459001.0, 2459002.0, 2459003.0, 2459004.0],
            rv = [-1.0, 1.0, -1.0, 1.0], rv_err = fill(0.5, 4)),
        gamma = UniformPrior(-5.0, 5.0), sigma = UniformPrior(0.01, 5.0)),))
    return NereusTarget(tg.params, tg.data; unconstrained)
end

@testset "named circular init follows a moved window" begin
    tg = build_target(
        planets = (b = (P = UniformPrior(2.9,3.1), K = UniformPrior(1,10),
            Mo = UniformPrior(0,2pi), sesinw = UniformPrior(-0.3,0.3),
            secosw = UniformPrior(-0.3,0.3)),),
        rv = (X = (data = (t = [2459001.,2459002.], rv = [-1.,1.],
                          rv_err = [0.5,0.5]), sigma = UniformPrior(0.01,5)),))
    x = Nereus._draw_from_prior(tg, MersenneTwister(17))
    j = findfirst(==("Mo_k1"), tg.params.layout.unfrozen_names)
    x[j] = 6.2
    named = Dict(zip(tg.params.layout.unfrozen_names, x))
    Nereus.set_circular_window!(tg.params, j, -pi; transforms = (tg.transform,))
    expected = Nereus.circular_relabel_point!(copy(x), tg.params)
    @test Nereus._prepare_init(named, tg) == expected
    @test named["Mo_k1"] == 6.2
end

@testset "named init at ESS, NUTS, MAP and PT entry points" begin
    named = Dict("gamma_X" => 0.0, "sigma_X" => 1.0)
    runs = (
        "ess" => (tg, init) -> sample_ess(tg, tg.data; init,
            n_samples = 12, n_burnin = 4, seed = 17),
        "nuts" => (tg, init) -> sample_nuts(tg; init,
            n_samples = 12, n_warmup = 10, n_chains = 1, warm_start = false,
            seed = 17, progress = false),
        "pt" => (tg, init) -> sample_pt(tg; init,
            n_chains = 4, n_rounds = 3, seed = 17, show_report = false)[1])
    for (label, run) in runs
        @testset "$label" begin
            x = label == "pt" ? repeat([0.0, 1.0], 1, 4) : [0.0, 1.0]
            expected = reinterpret(UInt64, vec(Array(run(_init_target(), x))))
            @test reinterpret(UInt64, vec(Array(run(_init_target(), named)))) == expected
            @test_throws ArgumentError run(_init_target(), Dict("bad" => 1.0))
            @test_throws ArgumentError run(_init_target(), Dict("sigma_X" => -1.0))
        end
    end
    tg = _init_target(; unconstrained = true)
    x = Nereus.transform_forward([0.0, 1.0], tg.transform)
    expected = sample_map(tg; init = x, n_starts = 1, maxiter = 20, seed = 17)
    actual = sample_map(tg; init = named, n_starts = 1, maxiter = 20, seed = 17)
    @test reinterpret(UInt64, actual.x_map) == reinterpret(UInt64, expected.x_map)
    @test_throws ArgumentError sample_map(tg; init = Dict("bad" => 1))
end

@testset "named and matrix starts preserve positional chains" begin
    x = [0.0, 1.0]
    for (label, run) in (
        "pt_emcee" => (tg, init) -> sample_pt_emcee(tg, tg.data; init,
            n_temps = 2, n_walkers = 8, n_steps = 12, n_burnin = 4,
            seed = 17, show_progress = false, bridge_headline = false).chains,
        "ensemble" => (tg, init) -> sample_ensemble(tg; init,
            n_walkers = 8, n_steps = 12, n_burnin = 4, seed = 17, show_progress = false))
        @testset "$label" begin
            tg = _init_target()
            expected = reinterpret(UInt64, vec(Array(run(tg, x))))
            named = Dict(zip(tg.params.layout.unfrozen_names, x))
            @test reinterpret(UInt64, vec(Array(run(_init_target(), named)))) == expected
            walkers = repeat(permutedims(x), 8, 1)
            @test reinterpret(UInt64, vec(Array(run(_init_target(), walkers)))) == expected
            rows = [collect(row) for row in eachrow(walkers)]
            @test reinterpret(UInt64, vec(Array(run(_init_target(), JSON3.read(JSON3.write(rows)))))) == expected
            @test_throws ArgumentError run(_init_target(), zeros(7, 2))
        end
    end
end

function _init_error(f, target, supplied)
    err = try
        f()
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    msg = sprint(showerror, err)
    @test occursin("init", msg)
    @test occursin(string(supplied), msg)
    @test occursin(string(length(target.params.layout.unfrozen_names)), msg)
    @test occursin(join(target.params.layout.unfrozen_names, ", "), msg)
end

@testset "init dimensions fail before sampling" begin
    tg = _init_target()
    _init_error(tg, 3) do
        sample_pt_emcee(tg, tg.data; init = [0.0, 1.0, 10.6],
            n_temps = 2, n_walkers = 8, n_steps = 4, n_burnin = 1,
            show_progress = false, bridge_headline = false)
    end
end

@testset "all init entry points validate dimensions" begin
    tg = _init_target()
    for x in ([0.0], [0.0, 1.0, 10.6])
        for run in (
            () -> sample_pt_emcee(tg, tg.data; init = x),
            () -> sample_ensemble(tg; init = x),
            () -> sample_ess(tg, tg.data; init = x),
            () -> sample_nuts(tg; init = x),
            () -> sample_map(tg; init = x),
            () -> Nereus.run_engine(tg, Dict("engine" => "pt_emcee",
                                            "options" => Dict("init" => x))))
            _init_error(run, tg, length(x))
        end
        _init_error(() -> sample_pt(tg; init = repeat(x, 1, 4)), tg, length(x))
        _init_error(() -> Nereus._sample_pt_transdim(tg,
            TransDimConfig(max_kplanet = 0); init = repeat(x, 1, 4)), tg, length(x))
        _init_error(() -> Nereus._sample_pt_pigeons(tg;
            init = repeat(x, 1, 4)), tg, length(x))
    end
    for run in (
        () -> sample_pt_emcee(tg, tg.data; init = zeros(8, 3)),
        () -> sample_ensemble(tg; init = zeros(8, 3)))
        _init_error(run, tg, 3)
    end
end

@testset "named init validation and defaults" begin
    tg = _init_target()
    names = tg.params.layout.unfrozen_names
    x = [0.0, 1.0]
    all_names = Dict(zip(names, x))
    @test Nereus._prepare_init(all_names, tg; seed = 17) == x
    @test Nereus._prepare_init(JSON3.read(JSON3.write(all_names)), tg; seed = 17) == x
    @test Nereus._prepare_init(Dict(Symbol(k) => v for (k,v) in all_names), tg) == x
    # A complete named init neither draws randomness nor changes a positional init.
    rng = MersenneTwister(17); expected_rng = copy(rng)
    @test Nereus._prepare_init(all_names, tg; rng) == x
    @test rand(rng) == rand(expected_rng)
    @test Nereus._prepare_init(x, tg) === x
    @test Nereus._prepare_init(nothing, tg) === nothing

    partial = Dict(names[1] => x[1])
    expected = Nereus._draw_from_prior(tg, MersenneTwister(17))
    filled = @test_logs (:info, r"init.*missing.*sigma_X") Nereus._prepare_init(partial, tg; seed = 17)
    @test filled[1] == x[1]
    @test filled[2] === expected[2]
    midpoint = @test_logs (:info, r"init.*missing") Nereus._prepare_init(partial, tg; defaults = :midpoint)
    @test midpoint == [0.0, (0.01 + 5.0) / 2]

    for bad in (Dict("sigma_iad_HIP59016" => 1), Dict(names[1] => 10),
                Dict(names[2] => NaN), Dict(names[2] => "oops"))
        err = try Nereus._prepare_init(bad, tg) catch e; e end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin(first(keys(bad)), msg)
        if haskey(bad, "sigma_iad_HIP59016")
            @test occursin(join(names, ", "), msg)
        end
    end
    frozen = build_target(rv = (X = (
        data = (t = [2459001.,2459002.], rv = [-1.,1.], rv_err = [0.5,0.5]),
        gamma = FixedPrior(0.0), sigma = UniformPrior(0.01, 5.0)),))
    @test_throws ArgumentError Nereus._prepare_init(Dict("gamma_X" => 0), frozen)
    _init_error(() -> sample_pt_emcee(frozen, frozen.data; init = x), frozen, 2)
end

function _init_job(init, dir)
    Dict{String,Any}(
        "output_dir" => dir, "seed" => 17,
        "model" => Dict("max_kplanet" => 0, "planet_modes" => String[]),
        "data" => Dict("rv" => Dict("values" => Dict(
            "bjd" => [2459001.,2459002.,2459003.,2459004.],
            "rv" => [-1.,1.,-1.,1.], "rv_err" => fill(0.5,4),
            "instrument" => fill("X",4)))),
        "priors" => Dict("gamma_X" => Dict("type"=>"UniformPrior", "args"=>[-5,5]),
                         "sigma_X" => Dict("type"=>"UniformPrior", "args"=>[0.01,5])),
        "sampler" => Dict("name" => "pt_emcee", "kwargs" => Dict(
            "init" => init, "n_temps" => 2, "n_walkers" => 8, "n_steps" => 12,
            "n_burnin" => 4, "show_progress" => false, "bridge_headline" => false,
            "checkpoint" => nothing, "progress_log" => nothing)),
        "output" => Dict("plots" => String[], "ppc" => false,
            "detection_limits" => false, "loo" => false, "show_progress" => false))
end

@testset "JSON job config validates before sampler starts" begin
    tg = _init_target()
    mktempdir() do dir
        path = joinpath(dir, "job.json")
        for bad in ([0.0,1.0,10.6], [[0.,1.,10.6] for _ in 1:8])
            cfg = _init_job(bad, dir)
            # If the watchdog were reached first, this would throw a timeout.
            cfg["timeout_sec"] = 0
            write(path, JSON3.write(cfg))
            _init_error(() -> _quiet_init_job(path), tg, 3)
            @test !isfile(joinpath(dir, "chains.nc"))
        end
        for bad in (Dict("bad"=>1), Dict("sigma_X"=>-1))
            write(path, JSON3.write(_init_job(bad, dir)))
            @test_throws ArgumentError _quiet_init_job(path)
        end
        for good in ([0.,1.], Dict("gamma_X"=>0., "sigma_X"=>1.), Dict("gamma_X"=>0.))
            write(path, JSON3.write(_init_job(good, dir)))
            @test _quiet_init_job(path)["status"] == "ok"
        end
    end
end

@testset "engines without init reject it explicitly" begin
    tg = _init_target()
    for name in ("transdim_pt_emcee", "nested", "nested_ins", "nested_dynamic",
                 "pt_whitening", "pt_hmc", "smc", "pa", "rjmcmc", "moms", "daedalus")
        @test_throws ArgumentError Nereus.run_engine(tg, Dict("engine" => name,
            "options" => Dict("init" => [0.0, 1.0])))
        mktempdir() do dir
            cfg = _init_job([0.0,1.0], dir)
            cfg["sampler"] = Dict("name" => name, "kwargs" => Dict("init" => [0.0,1.0]))
            @test_throws ArgumentError Nereus._dispatch_sampler(cfg, tg, tg.data, 17)
        end
    end
end

function _density_init_target()
    channel = Dict("source" => "PM", "data" => Dict("T" => (
        t = 2459000.0 .+ [0.0, 0.1, 0.2, 0.3], flux = ones(4), flux_err = fill(0.01, 4))))
    planets = (b = (P = UniformPrior(2.9, 3.1), rr = UniformPrior(0.05, 0.15),
        b = UniformPrior(0.0, 0.8), sesinw = UniformPrior(-0.3, 0.3),
        secosw = UniformPrior(-0.3, 0.3)),)
    Nereus._target_from([channel], planets; use_rho_s = true, time_anchor = :phic,
        priors = Dict("rho_s" => NormalPrior(1.0, 0.1, 0.5, 2.0)))
end
@testset "named init density conversion" begin
    tg = _density_init_target()
    physical = Nereus.without_density_reparam(tg)
    x0 = Nereus._draw_from_prior(physical, MersenneTwister(32))
    x = Nereus.density_new_x(x0, physical.params, tg.params)
    named = Dict(zip(tg.params.layout.unfrozen_names, x))
    xp = Nereus.density_old_x(x, tg.params, physical.params)
    expected = sample_pt(physical; init = repeat(xp,1,2), n_rounds=2,n_chains=2,seed=17,show_report=false)[1]
    actual = sample_pt(tg; init=named,n_rounds=2,n_chains=2,seed=17,show_report=false)[1]
    @test reinterpret(UInt64,vec(Array(actual))) == reinterpret(UInt64,vec(Array(expected)))
    physical = Nereus.without_density_reparam(_density_init_target())
    init0 = Nereus.transform_forward(xp, physical.transform)
    expected_map = sample_map(physical;init=init0,n_starts=1,maxiter=2,seed=17)
    actual_map = sample_map(tg;init=named,n_starts=1,maxiter=2,seed=17)
    @test Nereus.density_old_x(actual_map.x_map,tg.params,physical.params) ≈ expected_map.x_map
end
