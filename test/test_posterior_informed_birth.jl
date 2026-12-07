using Test, Nereus, Random, Statistics, Distributions, LinearAlgebra

@testset "posterior-informed proposal API" begin
    @test isdefined(Nereus, :PosteriorInformedBirth)
    @test isdefined(Nereus, :transdim_bsm)
end

function _pib_fixture(;wrapped=false, identical=false, freeperiod=false, periodlo=2., periodhi=10., fixed_first=false)
    data=Data(t_rv=collect(0.:10.),rv=zeros(11),rv_err=ones(11))
    priors=Dict{String,PriorSpec}("gamma_A"=>FixedPrior(0.),"sigma_A"=>FixedPrior(0.))
    for k in 1:(identical ? 2 : 1)
        priors["P_k$k"]=freeperiod ? UniformPrior(periodlo,periodhi) :
            FixedPrior(fixed_first && k==1 ? 3. : 5.)
        priors["K_k$k"]=fixed_first && k==1 ? FixedPrior(0.5) : UniformPrior(0.,1.)
        priors["Mo_k$k"]=wrapped ? UniformPrior(0.,2π) : FixedPrior(0.)
        priors["sesinw_k$k"]=FixedPrior(0.)
        priors["secosw_k$k"]=FixedPrior(0.)
    end
    params=Params(max_kplanet=identical ? 2 : 1,planet_modes=fill(RV_ONLY,identical ? 2 : 1),data=data,
        instruments=InstrumentConfig(rv=["A"]),priors=priors,stability=:none,
        parametrization=Nereus.ParametrizationConfig(time=:Mo))
    th=Nereus.Theta{Float64}(params;td=Nereus.TransDimState(max_planets=identical ? 2 : 1))
    return th,data
end

@testset "exact normalized fitted q and paired death" begin
    th,data=_pib_fixture()
    rng=MersenneTwister(931)
    x=1 ./ (1 .+ exp.(-vcat(randn(rng,400).-2,0.5randn(rng,600).+2)))
    s=PosteriorInformedBirth(th.params,Dict(1=>Dict("K_k1"=>x)))
    @test length(s.proposals[1].components)>=4 # BIC separates two modes, plus tails
    b=th.params.layout.planet_blocks[1]
    # Independent quadrature over prior support catches missing Jacobians.
    dx=1/100000
    integral=sum(exp(Nereus._posterior_logpdf(s.proposals[1],[v])) for v in (dx/2):dx:(1-dx/2))*dx
    @test integral ≈ 1 atol=1e-5
    mc=exp.([Nereus._posterior_logpdf(s.proposals[1],[rand(rng)]) for _ in 1:30000])
    @test abs(mean(mc)-1)<5std(mc)/sqrt(length(mc))
    for _ in 1:50
        born,lqb=Nereus.propose_planet_birth(th,rng,s)
        dead,lqd=Nereus.propose_planet_death(born,rng,s)
        @test lqb+lqd ≈ 0 atol=1e-12
        @test lqd ≈ Nereus._posterior_slot_log_q(born,1,born.values,s)
    end
    @test Nereus._posterior_logpdf(s.proposals[1],[-0.1]) == -Inf
    @test Nereus._posterior_logpdf(s.proposals[1],[0.]) == -Inf
    @test isfinite(Nereus._posterior_logpdf(s.proposals[1],[prevfloat(1.)]))
    @test isfinite(Nereus._posterior_logpdf(s.proposals[1],[nextfloat(0.)]))
end

@testset "wrapped density, chart changes and interchangeable slots" begin
    th,data=_pib_fixture(wrapped=true,identical=true)
    rng=MersenneTwister(751)
    cols=Dict("K_k1"=>1 ./ (1 .+ exp.(-randn(rng,1000))),
        "Mo_k1"=>mod.(0.1 .+ 0.2randn(rng,1000),2π))
    s=PosteriorInformedBirth(th.params,Dict(1=>cols))
    @test s.proposals[1] === s.proposals[2]
    p=s.proposals[1]
    @test any(p.wrapped)
    @test Nereus._posterior_logpdf(p,[0.4,0.1]) ≈ Nereus._posterior_logpdf(p,[0.4,0.1+2π]) atol=1e-12
    # Integrate wrapped angle across its seam, independently of the fit chart.
    norm=sum(exp(Nereus._posterior_logpdf(p,[(j-0.5)/1000,2π*(l-0.5)/400]))
        for j in 1:1000,l in 1:400)/1000*2π/400
    println("wrapped q normalization=",norm)
    @test norm ≈ 1 atol=0.001
    for _ in 1:30
        b,lqb=Nereus.propose_planet_birth(th,rng,s)
        _,lqd=Nereus.propose_planet_death(b,rng,s)
        @test lqb+lqd ≈ 0 atol=1e-11
    end
    u=findfirst(==("Mo_k1"),th.params.layout.unfrozen_names)
    Nereus.set_circular_window!(th.params,u,-π)
    u2=findfirst(==("Mo_k2"),th.params.layout.unfrozen_names)
    Nereus.set_circular_window!(th.params,u2,-π)
    for _ in 1:20
        b,lqb=Nereus.propose_planet_birth(th,rng,s)
        active=only(Nereus.active_planets(b.td))
        @test -π<=b.values[th.params.layout.planet_blocks[active].t]<=π
        _,lqd=Nereus.propose_planet_death(b,rng,s)
        @test lqb+lqd ≈ 0 atol=1e-11
    end
end

@testset "prior k occupancy and tiny-odds equilibrium flux" begin
    th,data=_pib_fixture()
    rng=MersenneTwister(511)
    s=PosteriorInformedBirth(th.params,Dict(1=>Dict("K_k1"=>rand(rng,2000))))
    block=th.params.layout.planet_blocks[1]
    for lr in (0.,-16.,-20.)
        n=20000; births=zeros(n); deaths=zeros(n)
        for j in 1:n
            born,lqb=Nereus.propose_planet_birth(th,rng,s)
            births[j]=exp(min(0.,Nereus.log_prior(born)-Nereus.log_prior(th)+lr+lqb))
            hi=Nereus.Theta{Float64}(th.params,copy(th.values);td=copy(born.td))
            hi.values[block.K]=rand(rng)
            dead,lqd=Nereus.propose_planet_death(hi,rng,s)
            deaths[j]=exp(min(0.,Nereus.log_prior(dead)-Nereus.log_prior(hi)-lr+lqd))
        end
        est=log(mean(births)/mean(deaths))-lr
        se=hypot(std(births)/mean(births),std(deaths)/mean(deaths))/sqrt(n)
        println("posterior q prior-only log r=",lr," reweighted ln B=",est," ± ",se)
        @test abs(est)<5se+0.01
        p=exp(lr)/(1+exp(lr))
        r=sample_transdim_pt_emcee(NereusTarget(th.params,data),data;
            td=TransDimConfig(max_kplanet=1,birth_strategies=[s],birth_weights=[1.]),
            likelihood_off=true,inclusion_prior=p,n_temps=1,n_walkers=16,
            n_steps=1500,n_burnin=200,seed=432,show_progress=false,
            period_jump_prob=0.,prune_stranded=false)
        np=vec(Array(r.chains[:n_planets]))
        @test abs(mean(np)-p)<0.02
        @test !isempty(r.transdim_moves)
        @test all(m->0<=m.acceptance<=1,r.transdim_moves)
        @test all(m->!m.accepted || m.acceptance>0,r.transdim_moves)
        if lr==0
            bsm=transdim_bsm(r.transdim_moves,0;prior_odds=exp(lr))
            @test abs(bsm.lnB)<5bsm.se+0.02
            mktempdir() do dir
                path=save_transdim_moves(joinpath(dir,"moves.csv"),r.transdim_moves)
                @test transdim_bsm(path,0;prior_odds=1.).lnB == bsm.lnB
            end
        end
    end
end

@testset "configuration draw files and parameter mapping" begin
    th,data=_pib_fixture()
    rng=MersenneTwister(322); draws=rand(rng,1000)
    mktempdir() do dir
        csv=joinpath(dir,"draws.csv")
        write(csv,"amplitude\n"*join(draws,'\n')*"\n")
        cfg=Dict("max_kplanet"=>1,"birth_strategies"=>["PosteriorInformedBirth"],
            "birth_weights"=>[1.],"birth_posterior"=>Dict("1"=>csv),
            "birth_posterior_mapping"=>Dict("K_k1"=>"amplitude"))
        td=Nereus._build_transdim(cfg;params=th.params)
        @test only(td.birth_strategies) isa PosteriorInformedBirth
        job=Dict("output_dir"=>dir,"transdim"=>cfg,"sampler"=>Dict(
            "name"=>"transdim_pt_emcee","kwargs"=>Dict("n_steps"=>80,"n_burnin"=>20,
                "n_walkers"=>12,"n_temps"=>1,"likelihood_off"=>true,
                "show_progress"=>false,"period_jump_prob"=>0.)))
        dispatched=Nereus._dispatch_sampler(job,NereusTarget(th.params,data),data,19)
        @test !isempty(dispatched.transdim_moves)
        @test_throws ArgumentError Nereus._build_transdim(cfg)
        json=joinpath(dir,"draws.json")
        write(json,Nereus.JSON3.write(Dict("draws"=>Dict("amplitude"=>draws))))
        a=PosteriorInformedBirth(th.params,Dict(1=>json);mapping=Dict("K_k1"=>"amplitude"))
        @test a.proposals[1].weights ≈ only(td.birth_strategies).proposals[1].weights
        ch=Nereus.MCMCChains.Chains(reshape(draws,:,1,1),[:K_k1])
        nc=joinpath(dir,"chains.nc")
        Nereus.save_chains(nc,ch,th.params)
        @test PosteriorInformedBirth(th.params,Dict(1=>nc)) isa PosteriorInformedBirth
    end
    @test_throws ArgumentError PosteriorInformedBirth(th.params,Dict(1=>Dict("wrong"=>draws)))
end

@testset "marginal mixture density and mixed-strategy sampler" begin
    th,data=_pib_fixture()
    rng=MersenneTwister(72)
    s=PosteriorInformedBirth(th.params,Dict(1=>Dict("K_k1"=>0.2 .+ 0.6rand(rng,1000))))
    moms=MoMSBirth(th.params;rng=MersenneTwister(1))
    born,_=Nereus.propose_planet_birth(th,rng,s)
    lq=Nereus._posterior_slot_log_q(th,1,born.values,s)
    mix=Nereus._posterior_mix_ratio(th,born,1,true,[PriorBirth(),s],[0.3,0.7],
        0.,[InformedBirth()],[1.],moms,data,rng,Nereus._InformedProposalCache(),1.)
    @test mix ≈ -log(0.3+0.7exp(lq)) atol=1e-12
    @test Nereus._posterior_mix_ratio(th,born,1,false,[PriorBirth(),s],[0.3,0.7],
        0.,[InformedBirth()],[1.],moms,data,rng,Nereus._InformedProposalCache(),1.) ≈ -mix
    r=sample_transdim_pt_emcee(NereusTarget(th.params,data),data;
        td=TransDimConfig(max_kplanet=1,birth_strategies=[PriorBirth(),s,InformedBirth()],
            birth_weights=[0.2,0.5,0.3]),likelihood_off=true,n_temps=1,n_walkers=16,
        n_steps=1800,n_burnin=200,seed=43,period_jump_prob=0.,show_progress=false,
        prune_stranded=false)
    @test mean(vec(Array(r.chains[:n_planets]))) ≈ 0.5 atol=0.02
    bsm=transdim_bsm(r.transdim_moves,0;prior_odds=1.)
    @test abs(bsm.lnB)<5bsm.se+0.01
    # Checkpoint/resume must preserve every probability and accepted flag.
    mktempdir() do dir
        kw=(td=TransDimConfig(max_kplanet=1,birth_strategies=[s],birth_weights=[1.]),
            likelihood_off=true,n_temps=1,n_walkers=12,n_burnin=20,seed=101,
            period_jump_prob=0.,show_progress=false,prune_stranded=false)
        full=sample_transdim_pt_emcee(NereusTarget(th.params,data),data;kw...,n_steps=80)
        ck=joinpath(dir,"state.jls")
        sample_transdim_pt_emcee(NereusTarget(th.params,data),data;kw...,n_steps=40,checkpoint=ck)
        resumed=sample_transdim_pt_emcee(NereusTarget(th.params,data),data;kw...,n_steps=80,checkpoint=ck,resume=true)
        @test full.chains.value.data == resumed.chains.value.data
        @test full.transdim_moves == resumed.transdim_moves
    end
end

@testset "BSM boundary factors, missing directions and filtering" begin
    moves=Nereus.TransDimMove[]
    for j in 1:1000
        push!(moves,Nereus.TransDimMove(j,1,1,1.,false,:birth,1,2,0.8,false,0.5))
        push!(moves,Nereus.TransDimMove(j,1,2,1.,false,:death,1,0,1.,true,0.5))
        push!(moves,Nereus.TransDimMove(j,1,3,1.,false,:death,2,1,0.4,false,1.))
        push!(moves,Nereus.TransDimMove(j,1,4,1.,true,:death,2,1,1.,true,1.))
        push!(moves,Nereus.TransDimMove(j,2,1,0.5,false,:birth,1,2,1.,true,0.5))
    end
    estimate=transdim_bsm(moves,1;prior_odds=exp(-20))
    @test estimate.lnB ≈ 20 atol=1e-12
    @test estimate.se<1e-12
    @test isnan(transdim_bsm(Nereus.TransDimMove[],0;prior_odds=1.).lnB)
    @test isinf(transdim_bsm(Nereus.TransDimMove[],0;prior_odds=1.).se)
end

@testset "wrapped Gaussian correlated tail uses conditional images" begin
    C=[1. 0.9999; 0.9999 1.]
    components=[MvNormal(zeros(2),Symmetric(C)),MvNormal(zeros(2),Symmetric(9C))]
    p=Nereus._PosteriorSlotProposal(Nereus.PackedTransforms([0,0],[0.,0.],[0.,2π]),
        BitVector([false,true]),zeros(2),components,[0.95,0.05])
    x=[40.,mod(0.9999*40,2π)]
    expected=Nereus.LogExpFunctions.logsumexp(log(w)+logpdf(c,[x[1],x[2]+j*2π])
        for (c,w) in zip(components,p.weights) for j in -30:30)
    @test Nereus._posterior_logpdf(p,x) ≈ expected atol=1e-10
end

@testset "sorted insertion scores the newborn in its shared group" begin
    th,data=_pib_fixture(identical=true,freeperiod=true)
    rng=MersenneTwister(731)
    s=PosteriorInformedBirth(th.params,Dict(2=>Dict("P_k2"=>4 .+ rand(rng,1000),
        "K_k2"=>0.2 .+ 0.5rand(rng,1000))))
    Nereus.activate_planet!(th.td,1)
    th.values[th.params.layout.planet_blocks[1].P]=9.
    moms=MoMSBirth(th.params;rng=MersenneTwister(1))
    checked=0
    for _ in 1:100
        born,lqb=Nereus.propose_planet_birth(th,rng,s)
        newborn=Nereus._newborn_slot(th,born,2)
        newborn==1 || continue
        expected=Nereus._posterior_slot_log_q(born,1,born.values,s)
        @test lqb ≈ -expected atol=1e-10
        mixed=Nereus._posterior_mix_ratio(th,born,2,true,[PriorBirth(),s],[0.3,0.7],0.,
            [InformedBirth()],[1.],moms,data,rng,Nereus._InformedProposalCache(),1.)
        prior=Nereus._prior_slot_log_q(born,th.params.layout.planet_blocks[1],born.values)
        @test mixed ≈ -Nereus.LogExpFunctions.logaddexp(log(0.3)+prior,log(0.7)+expected) atol=1e-10
        dead,lqd=Nereus.propose_planet_death(born,rng,s)
        if !dead.td.planet_active[1]
            @test lqb+lqd ≈ 0 atol=1e-10
        end
        checked+=1
    end
    @test checked>60
    r=sample_transdim_pt_emcee(NereusTarget(th.params,data),data;
        td=TransDimConfig(max_kplanet=2,birth_strategies=[s],birth_weights=[1.]),
        likelihood_off=true,n_temps=1,n_walkers=24,n_steps=3000,n_burnin=500,
        period_jump_prob=0.,seed=271,show_progress=false,prune_stranded=false)
    counts=vec(Array(r.chains[:n_planets]))
    expected=Nereus.transdim_k_prior(2;slab_fraction=1.)
    occupancy=[mean(counts.==k) for k in 0:2]
    println("posterior q interchangeable-slot prior occupancy=",occupancy," expected=",expected)
    @test all(abs.(occupancy.-expected).<0.035)
end

@testset "zero posterior weight preserves the legacy stream" begin
    th,data=_pib_fixture()
    s=PosteriorInformedBirth(th.params,Dict(1=>Dict("K_k1"=>rand(MersenneTwister(4),1000))))
    function run(strategies,weights)
        sample_transdim_pt_emcee(NereusTarget(th.params,data),data;
            td=TransDimConfig(max_kplanet=1,birth_strategies=strategies,birth_weights=weights),
            likelihood_off=true,n_temps=1,n_walkers=12,n_steps=80,n_burnin=20,
            period_jump_prob=0.,seed=42,prune_stranded=false,show_progress=false)
    end
    legacy=run([PriorBirth()],[1.])
    zero=run([PriorBirth(),s],[1.,0.])
    @test legacy.chains.value.data == zero.chains.value.data
    @test legacy.transdim_moves == zero.transdim_moves
end

@testset "mixture deaths when the informed component has zero density" begin
    th,data=_pib_fixture(freeperiod=true,periodlo=0.01,periodhi=1.)
    data.rv .= cos.(2π .* data.t_rv ./ 0.63)
    rng=MersenneTwister(281)
    s=PosteriorInformedBirth(th.params,Dict(1=>Dict("P_k1"=>0.02 .+ 0.06rand(rng,1000),
        "K_k1"=>0.2 .+ 0.6rand(rng,1000))))
    cache=Nereus._InformedProposalCache()
    Nereus.propose_planet_birth(th,rng,InformedBirth();data,proposal_cache=cache)
    cache.frozen=true
    hi=Nereus.Theta{Float64}(th.params,copy(th.values);td=copy(th.td))
    Nereus.activate_planet!(hi.td,1)
    block=th.params.layout.planet_blocks[1]
    hi.values[block.P]=0.05; hi.values[block.K]=0.4
    informed=Nereus._informed_reverse_log_q(th,1,hi.values,data,rng,false;proposal_cache=cache)
    @test informed == -Inf # informed period support starts at 0.1 d
    moms=MoMSBirth(th.params;rng=MersenneTwister(1))
    mixed=Nereus._posterior_mix_ratio(th,hi,1,false,[s],[1.],0.7,
        [InformedBirth()],[1.],moms,data,rng,cache,1.)
    expected=log(0.3)+Nereus._posterior_slot_log_q(th,1,hi.values,s)
    @test isfinite(mixed)
    @test mixed ≈ expected atol=1e-10
    r=sample_transdim_pt_emcee(NereusTarget(th.params,data),data;
        td=TransDimConfig(max_kplanet=1,birth_strategies=[s,InformedBirth()],birth_weights=[0.3,0.7]),
        likelihood_off=true,n_temps=1,n_walkers=16,n_steps=2400,n_burnin=400,
        period_jump_prob=0.,seed=81,show_progress=false,prune_stranded=false)
    on=vec(Array(r.chains[:n_planets])).==1
    periods=vec(Array(r.chains[:P_k1]))[on]
    @test mean(on) ≈ 0.5 atol=0.03
    @test mean(periods.<0.1) ≈ (0.1-0.01)/(1.0-0.01) atol=0.02
end

@testset "correlated circular lattice tails have a relative error bound" begin
    C=[1. 1.05*0.99999; 1.05*0.99999 1.05^2]
    components=[MvNormal(zeros(2),Symmetric(C)),MvNormal(zeros(2),Symmetric(9C))]
    p=Nereus._PosteriorSlotProposal(Nereus.PackedTransforms([0,0],[0.,0.],[2π,2π]),
        trues(2),zeros(2),components,[0.95,0.05])
    x=[0.,π]
    expected=Nereus.LogExpFunctions.logsumexp(log(w)+logpdf(c,[x[1]+k*2π,x[2]+l*2π])
        for (c,w) in zip(components,p.weights) for k in -50:50 for l in -50:50)
    @test Nereus._posterior_logpdf(p,x) ≈ expected atol=1e-10
    @test Nereus._posterior_logpdf(p,x.+2π) ≈ expected atol=1e-10
end

@testset "MoMS null birth mass in a posterior mixture" begin
    th,data=_pib_fixture(identical=true,fixed_first=true)
    rng=MersenneTwister(16)
    s=PosteriorInformedBirth(th.params,Dict(2=>Dict("K_k2"=>rand(rng,1000))))
    moms=MoMSBirth(th.params;rng=MersenneTwister(1))
    @test isempty(moms.slot_indices[1])
    @test Nereus._birth_component_log_q(th,1,th.values,moms,data,rng,nothing) == -Inf
    hi=Nereus.Theta{Float64}(th.params,copy(th.values);td=copy(th.td))
    Nereus.activate_planet!(hi.td,1)
    ratio=Nereus._posterior_mix_ratio(th,hi,1,false,[s,moms],[0.7,0.3],0.,
        [InformedBirth()],[1.],moms,data,rng,Nereus._InformedProposalCache(),1.)
    @test ratio ≈ log(0.7) atol=1e-12
    both=Nereus.Theta{Float64}(th.params,copy(hi.values);td=copy(hi.td))
    Nereus.activate_planet!(both.td,2)
    @test isfinite(Nereus.rv_log_likelihood(both,data))
    r=sample_transdim_pt_emcee(NereusTarget(th.params,data),data;
        td=TransDimConfig(max_kplanet=2,birth_strategies=[s,moms],birth_weights=[0.7,0.3]),
        likelihood_off=true,n_temps=1,n_walkers=16,n_steps=2400,n_burnin=400,
        period_jump_prob=0.,seed=13,show_progress=false,prune_stranded=false)
    @test mean(vec(Array(r.chains[:planet_active_1]))) ≈ 0.5 atol=0.025
end

@testset "pool groups after the sampler unifies reused circular charts" begin
    th,data=_pib_fixture(wrapped=true,identical=true)
    u2=findfirst(==("Mo_k2"),th.params.layout.unfrozen_names)
    Nereus.set_circular_window!(th.params,u2,-π)
    @test length(unique(Nereus.birth_group_keys(th.params)))==2
    rng=MersenneTwister(51)
    s=PosteriorInformedBirth(th.params,Dict(2=>Dict("K_k2"=>rand(rng,1000),
        "Mo_k2"=>0.2 .+ 0.1randn(rng,1000))))
    @test first(Nereus.bounds(th.params.layout.unfrozen_priors[u2])) == -π
    @test s.proposals[1] !== nothing
    @test s.proposals[1] === s.proposals[2]
    Nereus.unify_circular_groups!(th.params,Nereus.circular_groups(th.params;permutable=true))
    @test length(unique(Nereus.birth_group_keys(th.params)))==1
    for _ in 1:20
        born,lqb=Nereus.propose_planet_birth(th,rng,s)
        _,lqd=Nereus.propose_planet_death(born,rng,s)
        @test lqb+lqd ≈ 0 atol=1e-11
    end
end
