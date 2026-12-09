using Test, Nereus, Random, Statistics, Distributions, LinearAlgebra
include(joinpath(@__DIR__,"fixtures","posterior_noise.jl"))
@testset "fixed noise posterior fingerprint survives circular recharting" begin
    th,data,sources,_=_nsp_fixture(rich=true); p=th.params; nms=p.config.noise_models
    td=TransDimConfig(max_kplanet=1,planets=false,noise=true,toggleable=nms,noise_exclusion_groups=[nms])
    first_fit=Nereus._fit_noise_state_posteriors(p,td,sources)
    uf=findfirst(==("Mo_k1"),p.layout.unfrozen_names)
    Nereus.set_circular_window!(p,uf,-π)
    second_fit=Nereus._fit_noise_state_posteriors(p,td,sources)
    @test Nereus.content_hash(first_fit)==Nereus.content_hash(second_fit)
end
