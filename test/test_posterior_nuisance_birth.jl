using Test, Nereus, Random, Statistics, Distributions, LinearAlgebra, Serialization
include(joinpath(@__DIR__,"fixtures","posterior_nuisance_birth.jl"))

@testset "joint posterior birth/death density and configuration" begin
    th,data,y,z=_pnb_fixture()
    fixed,birth,death=_pnb_training(data,y,z;ns=160,nk=160,ndraws=2000)
    s=PosteriorInformedBirth(th.params,Dict(2=>birth);death_posterior=death)
    @test s.nuisance_indices == [th.params.layout.name_to_idx["sigma_A"]]
    @test length(s.proposals[2].wrapped)==2
    rng=MersenneTwister(193)
    th.values[s.nuisance_indices].=5.
    born,lqb=Nereus.propose_planet_birth(th,rng,s)
    @test born.values[s.nuisance_indices]!=th.values[s.nuisance_indices]
    qb=Nereus._posterior_slot_log_q(th,2,born.values,s)
    qd=Nereus._posterior_logpdf(s.death_proposals[2],th.values[s.nuisance_indices])
    @test lqb ≈ qd-qb atol=1e-12
    # A density identity at precisely the same pair, rather than a random
    # death that draws a different low-state nuisance value.
    mix(args...;kw...)=Nereus._posterior_mix_ratio(args...;kw...)
    args=([s],[1.],0.,[InformedBirth()],[1.],nothing,data,rng,nothing,1.)
    rb=mix(th,born,2,true,args...;chosen_strategy=s)
    rd=mix(th,born,2,false,args...;chosen_strategy=s)
    @test rb ≈ lqb atol=1e-12
    @test rb+rd ≈ 0 atol=1e-12
    dead,lqd=Nereus.propose_planet_death(born,rng,s)
    while dead.td.planet_active[2]
        dead,lqd=Nereus.propose_planet_death(born,rng,s)
    end
    @test lqd ≈ qb-Nereus._posterior_logpdf(s.death_proposals[2],dead.values[s.nuisance_indices]) atol=1e-12
    @test !dead.td.planet_active[2]
    @test dead.values[s.nuisance_indices]!=born.values[s.nuisance_indices]
    # Independent pairwise flux identity, including the direction/slot factors
    # and the prior/likelihood change on the replaced jitter.
    lo=th; hi=born
    logpi(x)=Nereus.log_prior(x)+Nereus.rv_log_likelihood(x,data)
    loga=logpi(hi)-logpi(lo)+rb
    forward=logpi(lo)+log(.5)+qb+min(0.,loga)
    reverse=logpi(hi)-log(2.)+qd+min(0.,-loga)
    @test forward ≈ reverse atol=1e-11
end

@testset "jitter bottleneck: forward and seeded evidence against fixed-k quadrature" begin
    th,data,y,z=_pnb_fixture()
    fixed,birth,death=_pnb_training(data,y,z)
    coarse=first(_pnb_training(data,y,z;ns=400,nk=400,ndraws=1000))
    @test abs(fixed-coarse)<0.01
    legacy=PosteriorInformedBirth(th.params,Dict(2=>birth))
    joint=PosteriorInformedBirth(th.params,Dict(2=>birth);death_posterior=death)
    results=Dict()
    for (label,s) in (("slot only",legacy),("joint nuisance",joint)), seeded in (false,true)
        r=_pnb_edge_chain(th,data,s,fixed,birth;seeded)
        results[(label,seeded)]=r
        println(label,seeded ? " seeded" : " forward"," ln B=",r.lnB," ± ",r.se,
            "; transitions=",r.transitions," (birth=",r.births,", death=",r.deaths,")", "; fixed-k=",fixed)
    end
    a=results[("joint nuisance",false)]; b=results[("joint nuisance",true)]
    @test abs(a.lnB-b.lnB)<3hypot(a.se,b.se)
    @test abs(a.lnB-fixed)<3a.se
    @test abs(b.lnB-fixed)<3b.se
    @test min(a.transitions,b.transitions)>1000
    c=results[("slot only",false)]; d=results[("slot only",true)]
    @test abs(c.p-d.p)>0.5
    @test c.transitions+d.transitions < (a.transitions+b.transitions)/10
end

@testset "nuisance config, support and transformed joint density" begin
    th,data,y,z=_pnb_fixture()
    rng=MersenneTwister(289)
    # Resolve the broad Gaussian tail close to the prior boundaries. A uniform
    # raw-coordinate grid misses its integrable endpoint peaks.
    birth=Dict("K_k2"=>0.5 .+ 15rand(rng,300),"sigma_A"=>0.5 .+ 14rand(rng,300))
    death=Dict("sigma_A"=>0.5 .+ 14rand(rng,300))
    s=PosteriorInformedBirth(th.params,Dict(2=>birth);nuisance=["sigma_A"],death_posterior=death,max_components=1)
    pb=s.proposals[2]; pd=s.death_proposals[2]
    grid=-32 .+ ((1:800).-0.5).*0.08
    unit=1 ./ (1 .+ exp.(-grid))
    weights=0.08 .* exp.(-grid)./(1 .+ exp.(-grid)).^2
    @test sum(exp(Nereus._posterior_logpdf(pb,[16unit[i],15unit[j]]))*
        (16weights[i])*(15weights[j]) for i in eachindex(grid),j in eachindex(grid)) ≈ 1 atol=1e-6
    @test sum(exp(Nereus._posterior_logpdf(pd,[15unit[j]]))*15weights[j]
        for j in eachindex(grid)) ≈ 1 atol=1e-6
    for x in ([8.,0.],[8.,15.],[8.,-1.],[17.,3.])
        @test Nereus._posterior_logpdf(pb,x)==-Inf
    end
    @test_throws ArgumentError PosteriorInformedBirth(th.params,Dict(2=>birth);nuisance="jitter")
    for names in (["missing"],["P_k2"],["K_k2"],["sigma_A","sigma_A"])
        @test_throws ArgumentError PosteriorInformedBirth(th.params,Dict(2=>birth);nuisance=names,death_posterior=death)
    end
    @test_throws ArgumentError PosteriorInformedBirth(th.params,Dict(2=>Dict("K_k2"=>birth["K_k2"]));death_posterior=death)
    mktempdir() do dir
        bp=joinpath(dir,"birth.json"); dp=joinpath(dir,"death.json")
        write(bp,Nereus.JSON3.write(birth)); write(dp,Nereus.JSON3.write(death))
        for nuisance in (nothing,"jitter",["sigma_A"])
            sources=Dict{String,Any}("2"=>bp,"death_posterior"=>dp)
            nuisance===nothing || (sources["nuisance"]=nuisance)
            cfg=Dict("max_kplanet"=>2,"birth_strategies"=>["PosteriorInformedBirth"],
                "birth_weights"=>[1.],"birth_posterior"=>sources)
            fitted=only(Nereus._build_transdim(cfg;params=th.params).birth_strategies)
            @test fitted.nuisance_indices==s.nuisance_indices
            @test fitted.death_proposals[2]!==nothing
            @test fitted.proposals[1]===nothing
        end
    end
    # Different changed blocks live on different transition measures. A
    # slot-only component must not enter a joint-block density, even at large weight.
    old=PosteriorInformedBirth(th.params,Dict(2=>birth);max_components=1)
    lo=Nereus.Theta{Float64}(th.params,copy(th.values);td=copy(th.td))
    lo.values[s.nuisance_indices].=5.
    hi,r=Nereus.propose_planet_birth(lo,rng,s)
    args=(0.,[InformedBirth()],[1.],nothing,data,rng,nothing,1.)
    @test Nereus._posterior_mix_ratio(lo,hi,2,true,[old,s],[0.99,0.01],args...;chosen_strategy=s) ≈ r atol=1e-12
    hi,r=Nereus.propose_planet_birth(lo,rng,old)
    @test Nereus._posterior_mix_ratio(lo,hi,2,true,[old,s],[0.01,0.99],args...;chosen_strategy=old) ≈ r atol=1e-12
    alternate=PosteriorInformedBirth(th.params,Dict(2=>birth);
        nuisance=["sigma_A"],death_posterior=Dict("sigma_A"=>1 .+ 4rand(rng,300)),
        max_components=1,inflate=1.5)
    hi,_=Nereus.propose_planet_birth(lo,rng,s)
    weights=[.25,.75]
    qb=Nereus.LogExpFunctions.logsumexp(log(w)+Nereus._posterior_slot_log_q(lo,2,hi.values,c)
        for (w,c) in zip(weights,[s,alternate]))
    qd=Nereus.LogExpFunctions.logsumexp(log(w)+Nereus._posterior_logpdf(c.death_proposals[2],lo.values[c.nuisance_indices])
        for (w,c) in zip(weights,[s,alternate]))
    @test Nereus._posterior_mix_ratio(lo,hi,2,true,[s,alternate],weights,args...;chosen_strategy=s) ≈ qd-qb atol=1e-12
    @test Nereus._posterior_mix_ratio(lo,hi,2,false,[s,alternate],weights,args...;chosen_strategy=alternate) ≈ qb-qd atol=1e-12
end

@testset "joint posterior proposal preserves model and nuisance priors" begin
    th,data,y,z=_pnb_fixture(n=12,amplitude=1.)
    rng=MersenneTwister(50)
    birth=Dict("K_k2"=>16rand(rng,500),"sigma_A"=>15rand(rng,500))
    death=Dict("sigma_A"=>15rand(rng,500))
    s=PosteriorInformedBirth(th.params,Dict(2=>birth);death_posterior=death,max_components=1)
    other=PosteriorInformedBirth(th.params,Dict(2=>birth);max_components=1)
    for (strategies,weights) in (([s],[1.]),([PriorBirth(),s,other,InformedBirth()],[0.15,0.45,0.2,0.2]))
        reset_transdim_caches!()
        r=sample_transdim_pt_emcee(NereusTarget(th.params,data),data;
            td=TransDimConfig(max_kplanet=2,birth_strategies=strategies,birth_weights=weights),
            likelihood_off=true,inclusion_prior=0.35,n_temps=1,n_walkers=24,
            n_steps=4000,n_burnin=500,seed=563,show_progress=false,
            period_jump_prob=0.,prune_stranded=false,adapt_ladder=false)
        counts=vec(Array(r.chains[:n_planets])); sigmas=vec(Array(r.chains[:sigma_A]))
        expected=[0.65^2,2*0.35*0.65,0.35^2]
        @test maximum(abs.([mean(counts.==k) for k in 0:2].-expected))<0.025
        @test mean(sigmas) ≈ 7.5 atol=0.3
        @test mean(sigmas.<3.) ≈ 0.2 atol=0.025
        @test mean(sigmas.>12.) ≈ 0.2 atol=0.025
        for k in 0:2
            @test mean(sigmas[counts.==k]) ≈ 7.5 atol=0.4
        end
    end
end

@testset "joint nuisance chains and resume are identical with one/four threads" begin
    mktempdir() do dir
        snapshots=[]
        for nt in (1,4)
            output=joinpath(dir,"threads-$nt.jls")
            script=joinpath(@__DIR__,"fixtures","posterior_nuisance_birth.jl")
            cmd=`$(Base.julia_cmd()) --startup-file=no --threads=$nt --project=$(Base.active_project()) $script $output $nt`
            @test success(pipeline(cmd;stdout=stdout,stderr=stderr))
            push!(snapshots,open(deserialize,output))
        end
        @test length(first(snapshots))==length(last(snapshots))==3
        for (a,b) in zip(snapshots...)
            @test reinterpret(UInt64,vec(a.chain))==reinterpret(UInt64,vec(b.chain))
            @test a.moves==b.moves
            @test a.births==b.births
            @test a.deaths==b.deaths
        end
    end
end

@testset "declared offsets/trend, Jacobians and scored nuisance replacements" begin
    th,data,y,z=_pnb_fixture(n=16,amplitude=1.)
    priors=copy(th.params.config.priors)
    priors["gamma_A"]=UniformPrior(-10.,10.)
    priors["sigma_A"]=LogUniformPrior(0.1,15.)
    priors["dvdt"]=NormalPrior(0.,0.1)
    params=Params(;max_kplanet=2,planet_modes=fill(RV_ONLY,2),data,priors,
        instruments=InstrumentConfig(rv=["A"]),trend_order=1,stability=:none,
        parametrization=Nereus.ParametrizationConfig(time=:Tp))
    lo=Nereus.Theta{Float64}(params;td=copy(th.td))
    rng=MersenneTwister(89)
    birth=Dict("K_k2"=>16rand(rng,400),"sigma_A"=>exp.(log(0.1) .+ log(150.) .* rand(rng,400)),
        "gamma_A"=>20rand(rng,400).-10,"dvdt"=>0.1randn(rng,400))
    death=Dict(k=>v for (k,v) in birth if k!="K_k2")
    s=PosteriorInformedBirth(params,Dict(2=>birth);nuisance=["sigma_A","gamma_A","dvdt"],death_posterior=death,max_components=1)
    p=s.proposals[2]
    point=[8.;lo.values[s.nuisance_indices]]
    point[2:end].=[1.,2.,0.01] # layout order: gamma, sigma, trend
    # Independent finite-difference determinant catches each transform's sign
    # and normalization, without calling the production log-Jacobian helper.
    d=length(point); J=zeros(d,d); epsfd=1e-5
    for j in 1:d
        a=copy(point); b=copy(point); a[j]+=epsfd; b[j]-=epsfd
        J[:,j].=(Nereus._posterior_forward(a,p.transform)-Nereus._posterior_forward(b,p.transform))/(2epsfd)
    end
    yp=Nereus._posterior_forward(point,p.transform)
    mixture=Nereus.LogExpFunctions.logsumexp(log(w)+logpdf(c,yp) for (c,w) in zip(p.components,p.weights))
    @test Nereus._posterior_logpdf(p,point) ≈ mixture+log(abs(det(J))) atol=1e-8
    born,_=Nereus.propose_planet_birth(lo,rng,s)
    before=copy(born.values)
    Nereus._td_shift_rv_offsets!(born,born,2,data,-1.;exclude=s.nuisance_indices)
    @test born.values==before
    # Check both likelihood and prior caches against independent fresh scoring
    # on every committed state, including the burn-in multi-try path.
    lk=ReentrantLock(); events=Dict{Symbol,Int}()
    function observe(event,x,lp,ll,beta,step,planet)
        lock(lk) do
            @test lp ≈ Nereus.log_prior(x)+2log(.5) atol=1e-9
            @test ll ≈ Nereus.rv_log_likelihood(x,data) atol=1e-8
            events[event]=get(events,event,0)+1
        end
    end
    r=sample_transdim_pt_emcee(NereusTarget(params,data),data;
        td=TransDimConfig(max_kplanet=2,birth_strategies=[s,PriorBirth()],birth_weights=[0.7,0.3],transdim_fraction=0.8),
        n_temps=2,n_walkers=24,n_steps=180,n_burnin=60,n_birth_tries=3,
        seed=235,show_progress=false,prune_stranded=false,adapt_ladder=false,
        period_jump_prob=0.,_state_observer=observe,move_log="all")
    @test get(events,:birth,0)>0
    @test get(events,:death,0)>0
    # Full-prior run also checks the additional coordinates' marginal laws.
    r=sample_transdim_pt_emcee(NereusTarget(params,data),data;
        td=TransDimConfig(max_kplanet=2,birth_strategies=[s,PriorBirth()],birth_weights=[0.7,0.3]),
        likelihood_off=true,n_temps=1,n_walkers=24,n_steps=3500,n_burnin=500,
        seed=734,show_progress=false,prune_stranded=false,adapt_ladder=false,period_jump_prob=0.)
    @test mean(vec(Array(r.chains[:gamma_A]))) ≈ 0 atol=0.4
    @test mean(vec(Array(r.chains[:dvdt]))) ≈ 0 atol=0.008
    @test std(vec(Array(r.chains[:dvdt]))) ≈ 0.1 atol=0.01
    @test mean(log.(vec(Array(r.chains[:sigma_A])))) ≈ (log(.1)+log(15.))/2 atol=0.12
end

@testset "joint nuisance proposal through sorted interchangeable slots" begin
    th,data,y,z=_pnb_fixture(n=12,amplitude=1.)
    priors=copy(th.params.config.priors)
    for k in 1:2
        priors["P_k$k"]=LogUniformPrior(2.,80.)
        priors["K_k$k"]=UniformPrior(0.,16.)
        priors["Tp_k$k"]=UniformPrior(-80.,80.)
    end
    params=Params(;max_kplanet=2,planet_modes=fill(RV_ONLY,2),data,priors,
        instruments=InstrumentConfig(rv=["A"]),stability=:none,
        parametrization=Nereus.ParametrizationConfig(time=:Tp))
    rng=MersenneTwister(744)
    birth=Dict("P_k1"=>5 .+ 3rand(rng,300),"K_k1"=>2 .+ rand(rng,300),
        "Tp_k1"=>randn(rng,300),"sigma_A"=>1 .+ rand(rng,300))
    death=Dict("sigma_A"=>4 .+ rand(rng,300))
    s=PosteriorInformedBirth(params,Dict(1=>birth);death_posterior=death,max_components=1)
    @test s.proposals[1]===s.proposals[2]
    lo=Nereus.Theta{Float64}(params;td=copy(th.td))
    lo.values[params.layout.planet_blocks[1].P]=60.
    lo.values[s.nuisance_indices].=4.5
    hi,r=Nereus.propose_planet_birth(lo,rng,s)
    @test Nereus._newborn_slot(lo,hi,2)==1
    @test Nereus.planet_P(hi,2)==60.
    args=([s],[1.],0.,[InformedBirth()],[1.],nothing,data,rng,nothing,1.)
    @test Nereus._posterior_mix_ratio(lo,hi,2,true,args...;chosen_strategy=s) ≈ r atol=1e-12
    # Delete the inserted first slot. The surviving base orbit is now in slot
    # two, so the inverse low state is physically the same ordered group.
    low=Nereus.Theta{Float64}(params,copy(hi.values);td=copy(hi.td))
    Nereus.deactivate_planet!(low.td,1)
    low.values[s.nuisance_indices].=lo.values[s.nuisance_indices]
    rd=Nereus._posterior_mix_ratio(low,hi,1,false,args...;chosen_strategy=s)
    @test rd ≈ -r atol=1e-12
end

@testset "fixed planet coordinates with a sampled nuisance block" begin
    th,data,_,_=_pnb_fixture(n=12,amplitude=1.)
    priors=copy(th.params.config.priors); priors["K_k2"]=FixedPrior(8.)
    params=Params(;max_kplanet=2,planet_modes=fill(RV_ONLY,2),data,priors,
        instruments=InstrumentConfig(rv=["A"]),stability=:none,
        parametrization=Nereus.ParametrizationConfig(time=:Tp))
    rng=MersenneTwister(844)
    birth=Dict("sigma_A"=>1 .+ rand(rng,200))
    death=Dict("sigma_A"=>4 .+ rand(rng,200))
    # The old slot-only API still rejects a zero-dimensional mixture.
    @test_throws ArgumentError PosteriorInformedBirth(params,Dict(2=>birth))
    s=PosteriorInformedBirth(params,Dict(2=>birth);death_posterior=death,max_components=1)
    @test length(s.proposals[2].wrapped)==1
    lo=Nereus.Theta{Float64}(params;td=copy(th.td))
    lo.values[s.nuisance_indices].=4.5
    hi,lqb=Nereus.propose_planet_birth(lo,rng,s)
    qb=Nereus._posterior_slot_log_q(lo,2,hi.values,s)
    qd=Nereus._posterior_logpdf(s.death_proposals[2],lo.values[s.nuisance_indices])
    @test lqb ≈ qd-qb atol=1e-12
    @test hi.td.planet_active[2]
    @test Nereus.planet_K(hi,2)==8.
    low,lqd=Nereus.propose_planet_death(hi,rng,s)
    while low.td.planet_active[2]
        low,lqd=Nereus.propose_planet_death(hi,rng,s)
    end
    @test lqd ≈ qb-Nereus._posterior_logpdf(s.death_proposals[2],low.values[s.nuisance_indices]) atol=1e-12
end
