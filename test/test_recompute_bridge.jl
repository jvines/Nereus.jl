using Test, Nereus, Random, MCMCChains, JSON3

include(joinpath(@__DIR__, "..", "scripts", "recompute_bridge.jl"))
@testset "recompute bridge CLI validation" begin
    @test_throws ArgumentError recompute_bridge(String[])
    @test_throws ArgumentError recompute_bridge(["missing", "0"])
    @test_throws ArgumentError recompute_bridge(["missing", "100", "1", "0"])
end

@testset "recompute saved run without changing it" begin
    mktempdir() do dir
        times = 2459000.0 .+ collect(1.0:12.0)
        velocities = repeat([-0.5, 0.5], 6)
        tg = build_target(rv = (A = (
            data = (t = times, rv = velocities, rv_err = ones(12)),
            gamma = NormalPrior(0.0, 3.0), sigma = 0.0),))
        ch = Chains(randn(MersenneTwister(28), 2000, 1, 1) ./ sqrt(12 + 1 / 9),
                    Symbol.(tg.params.layout.unfrozen_names))
        cfg = Dict{String, Any}(
            "model" => Dict("max_kplanet" => 0, "planet_modes" => String[]),
            "star" => Dict("M_s" => 1.0, "R_s" => 1.0),
            "priors" => Dict(k => merge(Nereus.prior_to_dict(v),
                                        Dict("_nereus_spec" => true))
                             for (k, v) in ("gamma_A" => NormalPrior(0.0, 3.0),
                                            "sigma_A" => FixedPrior(0.0))),
            "data" => Dict("rv" => Dict("values" => Dict(
                "bjd" => times, "rv" => velocities, "rv_err" => ones(12),
                "instrument" => fill("A", 12)))))
        open(io -> JSON3.write(io, cfg; allow_inf = true), joinpath(dir, "job_config.json"), "w")
        Nereus.save_chains(joinpath(dir, "chains.nc"), ch, tg.params; data = tg.data)
        before = Dict(name => read(joinpath(dir, name)) for name in readdir(dir))
        io = IOBuffer()
        b = recompute_bridge([dir, "400", "31", "20"]; io)
        @test b.converged && isfinite(b.se)
        @test occursin("ln Z =", String(take!(io)))
        @test before == Dict(name => read(joinpath(dir, name)) for name in readdir(dir))

        @testset "mixed-dimension saved chains are rejected" begin
            for indicator in (:n_planets, :noise_active_1)
                flags = reshape(Float64.(isodd.(1:size(ch, 1))), :, 1, 1)
                mixed = Chains(cat(Array(ch), flags; dims = 2),
                               vcat(names(ch), [indicator]))
                Nereus.save_chains(joinpath(dir, "chains.nc"), mixed, tg.params; data = tg.data)
                before_mixed = Dict(name => read(joinpath(dir, name)) for name in readdir(dir))
                output = IOBuffer()
                @test_throws ArgumentError recompute_bridge([dir, "400", "31", "20"]; io = output)
                @test isempty(take!(output))
                @test before_mixed == Dict(name => read(joinpath(dir, name)) for name in readdir(dir))
            end
        end

        @testset "constant dimension indicators retain the fixed-dimension result" begin
            flags = zeros(size(ch, 1), 2, 1)
            fixed = Chains(cat(Array(ch), flags; dims = 2),
                           vcat(names(ch), [:n_planets, :noise_active_1]))
            Nereus.save_chains(joinpath(dir, "chains.nc"), fixed, tg.params; data = tg.data)
            before_fixed = Dict(name => read(joinpath(dir, name)) for name in readdir(dir))
            bf = recompute_bridge([dir, "400", "31", "20"]; io = IOBuffer())
            @test bf.log_z === b.log_z
            @test bf.se === b.se
            @test before_fixed == Dict(name => read(joinpath(dir, name)) for name in readdir(dir))
        end
    end
end

@testset "saved circular charts and posterior identity" begin
    mktempdir() do dir
        times = 2459000.0 .+ collect(1.0:12.0)
        cfg = Dict{String,Any}(
            "star" => Dict("M_s" => 1.0, "R_s" => 1.0),
            "model" => Dict("max_kplanet" => 1, "planet_modes" => ["RV_ONLY"],
                            "parametrization" => Dict("time" => "phic")),
            "priors" => Dict(
                "P_k1" => Dict("type" => "FixedPrior", "args" => [3.0]),
                "K_k1" => Dict("type" => "FixedPrior", "args" => [1.0]),
                "sesinw_k1" => Dict("type" => "FixedPrior", "args" => [0.0]),
                "secosw_k1" => Dict("type" => "FixedPrior", "args" => [0.0]),
                "gamma_A" => Dict("type" => "FixedPrior", "args" => [0.0]),
                "sigma_A" => Dict("type" => "FixedPrior", "args" => [0.0]),
                "phic_k1" => Dict("type" => "UniformPrior", "args" => [-pi, pi])),
            "data" => Dict("rv" => Dict("values" => Dict(
                "bjd" => times, "rv" => zeros(12), "rv_err" => ones(12),
                "instrument" => fill("A", 12)))))
        open(io -> JSON3.write(io, cfg), joinpath(dir, "job_config.json"), "w")
        data, irv, ipm, ias, iiad, _ = Nereus._build_data(cfg["data"])
        p, _, _ = Nereus._build_model(cfg, data, Nereus._build_star(cfg["star"]),
                                     irv, ipm, ias, iiad)
        @test p.layout.unfrozen_names == ["phic_k1"]
        Nereus.set_circular_window!(p, 1, 0.0)
        tg = Nereus.NereusTarget(p, data; unconstrained = true)
        x = pi .+ 0.03randn(MersenneTwister(721), 2000)
        lp = [Nereus.logdensity_bounded(tg, [v]) for v in x]
        ch = Chains(reshape(hcat(x, lp), 2000, 2, 1), [:phic_k1, :lp])
        Nereus.save_chains(joinpath(dir, "chains.nc"), ch, p; data)
        before = Dict(name => read(joinpath(dir, name)) for name in readdir(dir))
        replay = Nereus._replay(Dict("output_dir" => dir))
        @test all(isfinite(Nereus.logdensity_bounded(replay.target, [v]))
                  for v in Nereus._draws(replay.chains, :phic_k1))
        replay_x = Nereus._draws(replay.chains, :phic_k1)
        @test Nereus.logdensity_bounded(replay.target, [replay_x[1]]) ≈ lp[1] atol = 1e-8
        rt = Nereus.NereusTarget(replay.target.params, replay.target.data)
        y = Nereus.transform_forward([replay_x[1]], rt.transform)
        @test Nereus.transform_inverse(y, rt.transform) ≈ [replay_x[1]] atol = 1e-12
        @test _recompute_check_lp(rt, replay.chains) === nothing
        Nereus.recenter_circular!(ch, tg.params; transforms = (tg.transform,))
        timings = Dict{String,Any}()
        reference = bridge_evidence(tg, ch; n_proposal = 400, seed = 42,
                                    n_bootstrap = 10, timings)
        @test timings["lp_reused"]
        replayed = recompute_bridge([dir, "400", "42", "10"]; io = IOBuffer())
        @test replayed.log_z ≈ reference.log_z atol = 1e-9
        @test replayed.se ≈ reference.se atol = 1e-9
        @test before == Dict(name => read(joinpath(dir, name)) for name in readdir(dir))

        # A different prior or likelihood means these are no longer draws of
        # the target being bridged, even if every evaluation is finite.
        cfg["data"]["rv"]["values"]["rv_err"] .= 2.0
        open(io -> JSON3.write(io, cfg), joinpath(dir, "job_config.json"), "w")
        output = IOBuffer()
        err = try
            recompute_bridge([dir, "100", "42", "2"]; io = output)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("stored log posterior", sprint(showerror, err))
        @test occursin("original", sprint(showerror, err))
        @test isempty(take!(output))
    end
end
