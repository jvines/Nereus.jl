using Test, Nereus, Random, Distributions

@testset "MoMS finite retry density" begin
    data = Data(t_rv=collect(0.:10.),rv=zeros(11),rv_err=ones(11))
    priors = Dict{String,PriorSpec}("P_k1"=>FixedPrior(5.),
        "K_k1"=>UniformPrior(0.,1.), "Mo_k1"=>FixedPrior(0.),
        "sesinw_k1"=>FixedPrior(0.), "secosw_k1"=>FixedPrior(0.),
        "gamma_A"=>FixedPrior(0.), "sigma_A"=>FixedPrior(0.))
    params=Params(max_kplanet=1,planet_modes=[RV_ONLY],data=data,
        instruments=InstrumentConfig(rv=["A"]),priors=priors,stability=:none,
        parametrization=Nereus.ParametrizationConfig(time=:Mo))
    th=Nereus.Theta{Float64}(params;td=Nereus.TransDimState(max_planets=1))
    strategy=Nereus.MoMSBirth(params;rng=MersenneTwister(1))
    strategy.off_values[1].=0.5; strategy.scales[1].=100.
    rng=MersenneTwister(4)
    born,lqb=th,-Inf
    for _ in 1:1000
        born,lqb=Nereus.propose_planet_birth(th,rng,strategy)
        isfinite(lqb) && break
    end
    @test isfinite(lqb)
    v=born.values[params.layout.planet_blocks[1].K]
    Z=cdf(Normal(0.5,100.),1.)-cdf(Normal(0.5,100.),0.)
    # Sum over the seven possible failed attempts before the successful draw.
    expected=logpdf(Normal(0.5,100.),v)+log(sum((1-Z)^j for j in 0:7))
    _,lqd=Nereus.propose_planet_death(born,rng,strategy)
    @test -lqb ≈ expected atol=1e-12
    @test lqd ≈ expected atol=1e-12
end

using Serialization
@testset "MoMS proposals are invariant within interchangeable groups" begin
    data=Data(t_rv=collect(0.:10.),rv=zeros(11),rv_err=ones(11))
    priors=Dict{String,PriorSpec}("gamma_A"=>FixedPrior(0.),"sigma_A"=>FixedPrior(0.))
    for k in 1:2
        priors["P_k$k"]=UniformPrior(2.,10.)
        priors["K_k$k"]=UniformPrior(0.,1.)
        priors["Mo_k$k"]=FixedPrior(0.)
        priors["sesinw_k$k"]=FixedPrior(0.)
        priors["secosw_k$k"]=FixedPrior(0.)
    end
    params=Params(max_kplanet=2,planet_modes=fill(RV_ONLY,2),data=data,
        instruments=InstrumentConfig(rv=["A"]),priors=priors,stability=:none,
        parametrization=Nereus.ParametrizationConfig(time=:Mo))
    mktempdir() do dir
        path=joinpath(dir,"groups.jls")
        sample_transdim_pt_emcee(NereusTarget(params,data),data;
            td=TransDimConfig(max_kplanet=2,birth_strategies=[PriorBirth()],birth_weights=[1.]),
            likelihood_off=true,n_temps=2,n_walkers=12,n_steps=65,n_burnin=60,
            seed=6,period_jump_prob=0.,show_progress=false,checkpoint=path)
        ck=open(deserialize,path).state
        @test ck.moms_off_values[1] == ck.moms_off_values[2]
        @test ck.moms_scales[1] == ck.moms_scales[2]
    end
end
