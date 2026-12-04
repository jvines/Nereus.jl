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
