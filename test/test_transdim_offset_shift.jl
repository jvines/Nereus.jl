using Test, Nereus, Random, Statistics

function _os_fixture(; shared = false, frozen = false, marginalized = false,
                       max_k = 1, fixed_e = true)
    t = 2_459_000.0 .+ [0.0, 1.0, 3.0, 8.0, 8.2, 9.0, 17.0, 19.0, 24.0]
    data = Data(t_rv = t, rv = zeros(9),
                rv_err = [1.0, 2.0, 1.5, 0.5, 2.0, 3.0, 1.0, 4.0, 2.0],
                rv_inst = repeat(1:3; inner = 3))
    priors = Dict{String,PriorSpec}()
    for k in 1:max_k
        priors["P_k$k"] = UniformPrior(2.0, 80.0)
        priors["K_k$k"] = UniformPrior(0.1, 30.0)
        if fixed_e
            priors["sesinw_k$k"] = FixedPrior(0.3)
            priors["secosw_k$k"] = FixedPrior(-0.2)
        end
    end
    if !marginalized
        for name in (shared ? ["A+B", "C"] : ["A", "B", "C"])
            priors["gamma_$name"] = frozen && name == "C" ?
                FixedPrior(12.0) : UniformPrior(-100.0, 100.0)
        end
    end
    params = Params(max_kplanet = max_k, planet_modes = fill(RV_ONLY, max_k),
        data = data, instruments = InstrumentConfig(rv = ["A", "B", "C"]),
        priors = priors, M_s = 1.0, stability = :none,
        sharing = shared ? Dict(:gamma => [["A", "B"]]) :
                           Dict{Symbol,Vector{Vector{String}}}(),
        parametrization = Nereus.ParametrizationConfig(marginalize_gamma = marginalized))
    theta = Nereus.Theta{Float64}(params;
        td = Nereus.TransDimState(max_planets = max_k))
    for j in unique(params.layout.systemic.rv_gamma)
        j in params.layout.unfrozen_idx && (theta.values[j] = 6219.25)
    end
    return theta, data
end

@testset "RV offset birth/death shift" begin
    for shared in (false, true), frozen in (false, true), marginalized in (false, true),
        family in (:prior, :moms)
        old, data = _os_fixture(; shared, frozen, marginalized)
        strategy = family == :prior ? PriorBirth() :
            Nereus.MoMSBirth(old.params; rng = MersenneTwister(17))
        born, lqb = Nereus.propose_planet_birth(old, MersenneTwister(73344), strategy)
        @test isfinite(lqb)
        before = copy(born.values)
        gamma = unique(old.params.layout.systemic.rv_gamma)
        Nereus._td_shift_rv_offsets!(born, born, 1, data, -1.0)
        nonoffset = setdiff(eachindex(before), gamma)
        @test isequal(born.values[nonoffset], before[nonoffset])
        @test isequal(old.values[gamma], before[gamma])
        for j in gamma
            if marginalized || !(j in old.params.layout.unfrozen_idx)
                @test born.values[j] === before[j]
            else
                @test born.values[j] != before[j]
            end
        end
        # Use the actual RV model as an independent check of the signal/sign.
        if !marginalized
            rv0, _ = Nereus.rv_predictions(old, data)
            rv1, _ = Nereus.rv_predictions(born, data)
            for j in gamma
                j in old.params.layout.unfrozen_idx || continue
                ii = findall(i -> old.params.layout.systemic.rv_gamma[data.rv_inst[i]] == j,
                             eachindex(data.t_rv))
                w = 1.0 ./ data.rv_err[ii].^2
                @test abs(sum(w .* (rv1[ii] .- rv0[ii])) / sum(w)) < 1e-12
            end
        end
        dead, lqd = Nereus.propose_planet_death(born, MersenneTwister(1), strategy)
        before_death = copy(dead.values)
        Nereus._td_shift_rv_offsets!(dead, born, 1, data, 1.0)
        @test isapprox(dead.values[gamma], old.values[gamma]; atol = 1e-12, rtol = 0)
        @test isequal(dead.values[nonoffset], before_death[nonoffset])
        @test lqb + lqd ≈ 0.0 atol = 1e-12
    end

    @testset "invalid eccentricity is left for likelihood rejection" begin
        old, data = _os_fixture(fixed_e = false)
        Nereus.set_param!(old, "sesinw_k1", 0.9)
        Nereus.set_param!(old, "secosw_k1", 0.9)
        before = copy(old.values)
        Nereus._td_shift_rv_offsets!(old, old, 1, data, -1.0)
        @test isequal(old.values, before)
    end

    @testset "birth insertion sort uses the newborn's signal" begin
        old, data = _os_fixture(max_k = 2)
        for (k, P) in ((1, 60.0), (2, 10.0))
            Nereus.set_param!(old, "P_k$k", P)
            Nereus.set_param!(old, "K_k$k", 5.0k)
        end
        Nereus.activate_planet!(old.td, 1)
        born = Nereus.Theta{Float64}(old.params, copy(old.values); td = copy(old.td))
        Nereus.activate_planet!(born.td, 2)
        Nereus._sort_group_periods!(born)
        k = Nereus._newborn_slot(old, born, 2)
        @test k == 1
        rv0, _ = Nereus.rv_predictions(old, data)
        Nereus._td_shift_rv_offsets!(born, born, k, data, -1.0)
        rv1, _ = Nereus.rv_predictions(born, data)
        for j in 1:3
            ii = findall(==(j), data.rv_inst)
            w = 1.0 ./ data.rv_err[ii].^2
            @test abs(sum(w .* (rv1[ii] .- rv0[ii])) / sum(w)) < 1e-12
        end
    end
end

@testset "offset shift preserves the documented prior on k" begin
    old, data = _os_fixture(max_k = 2, fixed_e = false)
    td = TransDimConfig(max_kplanet = 2, birth_strategies = [PriorBirth()],
                        birth_weights = [1.0])
    r = Nereus.sample_transdim_pt_emcee(NereusTarget(old.params, data), data;
        td, offset_shift = true, likelihood_off = true, n_temps = 2,
        n_walkers = 32, n_steps = 4000, n_burnin = 1000, thin = 2,
        seed = 11, show_progress = false)
    k = vec(Array(r.chains[:n_planets]))
    prior = Nereus.transdim_k_prior(2; slab_fraction = π / 4)
    for n in 0:2
        @test isapprox(mean(k .== n), prior[n + 1]; atol = 0.02)
    end
end

@testset "runner offset_shift default, override and validation" begin
    cfg = Dict{String,Any}(
        "output_dir" => "unused", "sampler" => Dict("name" => "transdim_pt_emcee"),
        "model" => Dict("max_kplanet" => 1),
        "data" => Dict("rv" => Dict("values" => Dict(
            "bjd" => [0.0, 1.0], "rv" => [0.0, 0.0],
            "rv_err" => [2.0, 2.0], "instrument" => ["A", "A"]))))
    @test Nereus._transdim_offset_shift(nothing) === true
    @test Nereus._transdim_offset_shift(Dict()) === true
    for flag in (true, false)
        block = Dict{String,Any}("max_kplanet" => 1, "offset_shift" => flag)
        @test Nereus._transdim_offset_shift(block) === flag
        @test Nereus._validate_config(merge(cfg, Dict("transdim" => block))) === nothing
    end
    for bad in (0, 1, "false", 0.5)   # null means absent, as for every runner key
        block = Dict{String,Any}("max_kplanet" => 1, "offset_shift" => bad)
        @test_throws ArgumentError Nereus._transdim_offset_shift(block)
        @test_throws ArgumentError Nereus._build_transdim(block)
        @test_throws ArgumentError Nereus._validate_config(merge(cfg, Dict("transdim" => block)))
    end
    block = Dict{String,Any}("max_kplanet" => 1,
                            "birth_strategies" => ["PriorBirth"], "birth_weights" => [1.0])
    kw = Dict{Symbol,Any}(:n_temps => 1, :n_walkers => 24, :n_steps => 40,
        :n_burnin => 10, :seed => 17, :show_progress => false,
        :checkpoint => nothing, :stop_file => nothing, :likelihood_off => true)
    function dispatched(td)
        old, data = _os_fixture()
        job = merge(cfg, Dict("transdim" => td,
            "sampler" => Dict("name" => "transdim_pt_emcee", "kwargs" => kw)))
        Nereus._dispatch_sampler(job, NereusTarget(old.params, data), data, 17)
    end
    default = dispatched(block)
    explicit = dispatched(merge(block, Dict("offset_shift" => true)))
    disabled = dispatched(merge(block, Dict("offset_shift" => false)))
    @test isequal(Array(default.chains), Array(explicit.chains))
    @test !isequal(Array(default.chains), Array(disabled.chains))
    old, data = _os_fixture()
    direct = Nereus.sample_transdim_pt_emcee(NereusTarget(old.params, data), data;
        td = Nereus._build_transdim(block), offset_shift = false, kw...)
    @test isequal(Array(disabled.chains), Array(direct.chains))

    @testset "offset_shift is part of checkpoint identity" begin
        mktempdir() do dir
            checkpoint = joinpath(dir, "offset_shift_state.jls")
            ck_kw = merge(kw, Dict(:checkpoint => checkpoint))
            old, data = _os_fixture()
            Nereus.sample_transdim_pt_emcee(NereusTarget(old.params, data), data;
                td = Nereus._build_transdim(block), offset_shift = true, ck_kw...)
            old, data = _os_fixture()
            err = try
                Nereus.sample_transdim_pt_emcee(NereusTarget(old.params, data), data;
                    td = Nereus._build_transdim(block), offset_shift = false,
                    resume = true, ck_kw...)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("offset_shift", sprint(showerror, err))
        end
    end
end
