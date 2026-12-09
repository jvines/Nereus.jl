using Test, Nereus, Random, Statistics, Distributions, LinearAlgebra, MCMCChains

@testset "noise initial-state labels" begin
    nms = NoiseModel[CeleriteRotation(), ActivityDecorrelation(indicators=["bis"])]
    td = TransDimConfig(max_kplanet=1, noise=true, toggleable=nms,
        noise_exclusion_groups=[nms], noise_init_state="GP-Rot")
    @test Nereus._noise_initial_members(td,nms) == Dict(1=>1)
    @test Nereus._noise_initial_members(TransDimConfig(max_kplanet=1,noise=true,
        toggleable=nms,noise_exclusion_groups=[nms],noise_init_state=Dict("1"=>"none")),nms) == Dict(1=>0)
    @test_throws ArgumentError Nereus._noise_initial_members(TransDimConfig(
        max_kplanet=1,noise=true,toggleable=nms,noise_exclusion_groups=[nms],
        noise_init_state="bad"),nms)
end

@testset "stuck discrete states fail health" begin
    cube=ones(1000,2,4); cube[:,1,:].=randn(MersenneTwister(7),1000,4)
    c = Chains(cube,[:x,:noise_active_1])
    counts=Dict("noise_switch"=>Dict("cold_proposed"=>4000,"cold_accepted"=>0))
    h=assess_fit(c;ess_min=10,move_counts=counts)
    @test only(x for x in h.checks if x.name==:convergence).status == :fail
end

include(joinpath(@__DIR__,"fixtures","posterior_noise.jl"))
@testset "fixed posterior joint noise switches" begin
    th,data,sources,reference=_nsp_fixture()
    nms=th.params.config.noise_models
    td=TransDimConfig(max_kplanet=1,planets=false,noise=true,toggleable=nms,
        noise_exclusion_groups=[nms])
    props=Nereus._fit_noise_state_posteriors(th.params,td,sources)
    @test reference ≈ 1.5 atol=1e-6
    @test_throws ArgumentError Nereus._fit_noise_state_posteriors(th.params,td,Dict("bad"=>sources["AD"]))
    y,ratio=Nereus.propose_noise_swap_posterior(th,MersenneTwister(8),nms,nms,props)
    qa=Nereus.noise_state_logq(props[1],th.values)
    qb=Nereus.noise_state_logq(props[2],y.values)
    @test ratio ≈ qa-qb atol=1e-12
    logpi(x)=Nereus.log_prior(x)+Nereus.rv_log_likelihood(x,data)
    alpha=logpi(y)-logpi(th)+ratio
    @test logpi(th)+qb+min(0.,alpha) ≈ logpi(y)+qa+min(0.,-alpha) atol=1e-10
    # Marginalising inactive planet coordinates never redraws an absent slot.
    # This experiment has no unfrozen noise block: k=0 has a unit point density.
    inactive=copy(th.td); Nereus.deactivate_planet!(inactive,1)
    emptyprop=Nereus._noise_posterior_active(props[1],inactive)
    @test isempty(emptyprop.slots)
    @test Nereus.noise_state_logq(emptyprop,th.values)==0.
    results=Dict()
    for joint in (false,true), (seed,start) in ((71,1),(72,2))
        r=_nsp_chain(th,data,sources;seed,start,joint)
        results[(joint,seed)]=r
        println("noise posterior joint=",joint," seed=",seed," start=",start,
            " P(AD)=",r.p," ΔlnZ=",r.lnB," batch SE=",r.se," accepted=",r.accepted,
            " fixed ΔlnZ=",reference)
        if joint
            @test abs(r.lnB-reference)<3r.se
            @test r.accepted>1000
        end
    end
    @test abs(results[(false,71)].p-results[(false,72)].p)>0.9
    off=_nsp_chain(th,data,sources;joint=true,off=true,nsteps=60000)
    @test abs(off.lnB)<3off.se
end

@testset "initial-state config routes and validation" begin
    th,data,sources,_=_nsp_fixture(); nms=th.params.config.noise_models
    menu=(toggleable=nms,exclusion_groups=[nms])
    base=Dict("max_kplanet"=>1,"planets"=>false)
    for requested in ("GP-Rot","AD","none",Dict("1"=>"AD"))
        server=Nereus._build_transdim(base;menu,noise_models=nms,params=th.params,
            menu_cfg=Dict("init_state"=>requested,"state_posterior"=>sources))
        explicit=Nereus._build_transdim(merge(base,Dict("noise_init_state"=>requested,
            "toggleable"=>[1,2],"noise_exclusion_groups"=>[[1,2]]));noise_models=nms,
            noise_models_cfg=[Dict("kind"=>"CeleriteRotation"),Dict("kind"=>"ActivityDecorrelation")])
        @test Nereus._noise_initial_members(server,nms)==Nereus._noise_initial_members(explicit,nms)
        @test server.noise_state_posterior===sources
        for td in (server,explicit)
            seen=Tuple{Float64,Vector{Bool}}[]; lk=ReentrantLock()
            observer(event,x,lp,ll,beta,step,planet)=event==:initial ? lock(lk) do
                push!(seen,(beta,collect(x.td.noise_active))); nothing
            end : nothing
            result=sample_transdim_pt_emcee(NereusTarget(th.params,data),data;
                td,n_temps=3,n_walkers=8,n_steps=2,n_burnin=0,seed=54,
                show_progress=false,prune_stranded=false,adapt_ladder=false,
                noise_state_swap=false,n_birth_tries=1,n_birth_refine=0,
                period_jump_prob=0.,_state_observer=observer)
            @test length(seen)==24
            member=only(values(Nereus._noise_initial_members(td,nms)))
            @test all(x->x[2]==[(member==1),(member==2)],seen)
            @test length(unique(first.(seen)))==3
            label = member == 0 ? "none" : member == 1 ? "GP-Rot" : "AD"
            evidence = result.noise_swaps.discrete_counts["noise_switch"]
            @test evidence["start_states"] == [fill(label,8) for _ in 1:3]
            @test length(evidence["accepted_per_rung"]) == 3
            @test length(evidence["final_states"]) == 8
        end
    end
    @test_throws ArgumentError Nereus._build_transdim(merge(base,Dict("noise_init_state"=>"AD"));
        menu,noise_models=nms,menu_cfg=Dict("init_state"=>"GP-Rot"))
    for invalid in ("unknown",Dict("1"=>"unknown"),Dict("2"=>"AD"),3)
        err=try
            Nereus._build_transdim(base;menu,noise_models=nms,menu_cfg=Dict("init_state"=>invalid)); ""
        catch e; sprint(showerror,e); end
        @test occursin("valid labels",err) && occursin("GP-Rot",err) && occursin("AD",err)
    end
end

using Serialization
@testset "joint noise switches: one vs four threads" begin
    mktempdir() do dir
        results=[]
        for nt in (1,4)
            out=joinpath(dir,"$nt.jls")
            script=joinpath(@__DIR__,"fixtures","posterior_noise_threads.jl")
            cmd=`$(Base.julia_cmd()) --startup-file=no --threads=$nt --project=$(Base.active_project()) $script $out`
            @test success(pipeline(cmd;stdout=stdout,stderr=stderr))
            push!(results,open(deserialize,out))
        end
        for (a,b) in zip(results...)
            @test reinterpret(UInt64,vec(a[1]))==reinterpret(UInt64,vec(b[1]))
            @test a[2]==b[2]
            @test a[3]==b[3]
        end
    end
end

@testset "occupancy tolerance and production-transition health" begin
    rng=MersenneTwister(883)
    ind=hcat(rand(rng,20000).<.47,rand(rng,20000).<.53)
    @test Nereus._occupancy_rhat(ind)<1.01
    @test Nereus._occupancy_stationarity(nothing,["noise"=>ind]).status==:fail
    for (p,a,want) in ((1,0,:fail),(999,1,:ok),(10000,2,:ok),(1000,1,:ok))
        for key in ("noise_switch","planet_switch")
            counts=Dict(key=>Dict("cold_proposed"=>p,"cold_accepted"=>a))
            @test Nereus._check_discrete_transitions(counts).status==want
        end
    end
    # Same reporting-draw gate used by convergence_stop: even otherwise healthy
    # independent draws cannot stop without state-exploration evidence.
    th,data,_,_=_nsp_fixture(); p=th.params; nw=8; ns=1000
    X=rand(MersenneTwister(988),ns*nw,1).*2 .+ 9
    healthy=Nereus._stop_fit_convergence(X,zeros(ns*nw),ns*nw,nw,p;
        rhat_threshold=1.05,tail_ess_threshold=10)
    @test healthy.status==:ok
    stuck=Nereus._stop_fit_convergence(X,zeros(ns*nw),ns*nw,nw,p;
        rhat_threshold=1.05,tail_ess_threshold=10,
        move_counts=Dict("noise_switch"=>Dict("cold_proposed"=>4000,"cold_accepted"=>0)))
    @test stuck.status==:fail
    decisive=Dict("noise_switch"=>Dict{String,Any}("cold_proposed"=>4000,"cold_accepted"=>0,
        "proposed_per_rung"=>[4000,4000],"accepted_per_rung"=>[0,3],
        "start_states"=>[fill("AD",nw),fill("AD",nw)],"final_states"=>fill("GP-Rot",nw),
        "occupancy"=>Dict("GP-Rot"=>1.0),"left_start"=>true,"swap_arrivals"=>Dict("GP-Rot"=>20)))
    @test Nereus._stop_fit_convergence(X,zeros(ns*nw),ns*nw,nw,p;
        rhat_threshold=1.05,tail_ess_threshold=10,move_counts=decisive).status==:ok
    # Multiple exclusion groups: scalar label locates its group; none is
    # ambiguous until a group index is supplied; labels cannot cross groups.
    models=NoiseModel[CeleriteRotation(),ActivityDecorrelation(indicators=["bis"]),ErrorScale(),StudentT()]
    groups=[models[1:2],models[3:4]]
    make(spec)=TransDimConfig(max_kplanet=1,noise=true,toggleable=models,
        noise_exclusion_groups=groups,noise_init_state=spec)
    @test Nereus._noise_initial_members(make("AD"),models)==Dict(1=>2)
    @test Nereus._noise_initial_members(make(Dict("1"=>"GP-Rot","2"=>"none")),models)==Dict(1=>1,2=>0)
    @test_throws ArgumentError Nereus._noise_initial_members(make("none"),models)
    @test_throws ArgumentError Nereus._noise_initial_members(make(Dict("2"=>"AD")),models)
end

@testset "likelihood-off full menu follows its prior including none" begin
    th,data,sources,_=_nsp_fixture(); nms=th.params.config.noise_models
    td=TransDimConfig(max_kplanet=1,planets=false,noise=true,toggleable=nms,
        noise_exclusion_groups=[nms])
    r=sample_transdim_pt_emcee(NereusTarget(th.params,data),data;
        td,likelihood_off=true,noise_state_posterior=sources,noise_state_posterior_weight=.5,
        n_temps=2,n_walkers=16,n_steps=5000,n_burnin=200,seed=887,
        show_progress=false,prune_stranded=false,adapt_ladder=false,
        noise_state_swap=false,n_birth_tries=1,n_birth_refine=0,period_jump_prob=0.)
    a=Nereus._draws(r.chains,:noise_active_1); b=Nereus._draws(r.chains,:noise_active_2)
    # inclusion_prior=.5 gives equal mass to none and either member under exclusion.
    for indicator in (a,b,1 .- a .- b)
        @test abs(mean(indicator)-1/3)<.025
    end
end

@testset "joint nuisance blocks, marginals, support and circular charts" begin
    th,data,sources,_=_nsp_fixture(rich=true); p=th.params; nms=p.config.noise_models
    td=TransDimConfig(max_kplanet=1,planets=false,noise=true,toggleable=nms,noise_exclusion_groups=[nms])
    props=Nereus._fit_noise_state_posteriors(p,td,sources)
    names=p.layout.names
    for q in props
        @test "sigma_A" in names[q.slots]
        @test "gamma_A" in names[q.slots]
        @test "K_k1" in names[q.slots]
        @test "Mo_k1" in names[q.slots]
    end
    rng=MersenneTwister(449)
    mi=p.layout.name_to_idx["Mo_k1"]; uf=findfirst(==(mi),p.layout.unfrozen_idx)
    Nereus.set_circular_window!(p,uf,-π)
    th.values[mi]=-.04
    # The proposal was fitted in [0,2π); production now uses [-π,π).
    for _ in 1:20
        y,r=Nereus.propose_noise_swap_posterior(th,rng,nms,nms,props)
        @test -π<=y.values[mi]<π
        @test r ≈ Nereus.noise_state_logq(props[1],th.values)-Nereus.noise_state_logq(props[2],y.values) atol=1e-10
    end
    off=copy(th.td); Nereus.deactivate_planet!(off,1)
    marginal=Nereus._noise_posterior_active(props[2],off)
    @test !any(i->names[i] in ("K_k1","Mo_k1"),marginal.slots)
    @test "sigma_A" in names[marginal.slots]
    x=copy(th.values); x[p.layout.name_to_idx["sigma_A"]]=0.
    @test Nereus.noise_state_logq(props[1],x)==-Inf
    x[p.layout.name_to_idx["sigma_A"]]=4.
    @test Nereus.noise_state_logq(props[1],x)==-Inf
end

@testset "initial states use exact summary labels including scopes and suffixes" begin
    models=NoiseModel[MaternGP(instruments=["A"]),CeleriteSHO(instruments=["A"]),
        MaternGP(instruments=["B"]),CeleriteSHO(instruments=["B"])]
    groups=[models[1:2],models[3:4]]
    labels=Nereus._noise_selection_labels(models,1:4)
    td=TransDimConfig(max_kplanet=0,noise=true,toggleable=models,noise_exclusion_groups=groups,
        noise_init_state=Dict("1"=>labels[1],"2"=>labels[4]))
    @test Nereus._noise_initial_members(td,models)==Dict(1=>1,2=>4)
    scoped=TransDimConfig(max_kplanet=0,noise=true,toggleable=models,noise_exclusion_groups=groups,
        noise_init_state=labels[3])
    @test Nereus._noise_initial_members(scoped,models)==Dict(2=>3)
    duplicates=NoiseModel[ActivityDecorrelation(indicators=["bis"]),ActivityDecorrelation(indicators=["fwhm"])]
    labels=Nereus._noise_selection_labels(duplicates,1:2)
    @test labels==Dict(1=>"AD",2=>"AD#2")
    td=TransDimConfig(max_kplanet=0,noise=true,toggleable=duplicates,noise_exclusion_groups=[duplicates],noise_init_state="AD#2")
    @test Nereus._noise_initial_members(td,duplicates)==Dict(1=>2)
end

@testset "production counters feed final health including toggle-only menus" begin
    th,data,sources,_=_nsp_fixture(); nms=th.params.config.noise_models
    td=TransDimConfig(max_kplanet=1,planets=false,noise=true,toggleable=nms,
        noise_exclusion_groups=[nms],noise_init_state="GP-Rot")
    r=sample_transdim_pt_emcee(NereusTarget(th.params,data),data;
        td,noise_swap=false,n_temps=1,n_walkers=8,n_steps=32,n_burnin=0,
        seed=98,show_progress=false,prune_stranded=false,adapt_ladder=false,
        n_birth_tries=1,n_birth_refine=0,period_jump_prob=0.)
    counts=Nereus.transdim_move_counts(r)
    @test counts["noise_switch"]["cold_proposed"]>0
    @test counts["noise_state_switch"]["cold_proposed"]==0
    # Exercise reporting without relying on parameter R-hat failure.
    evidence=deepcopy(r.noise_swaps.discrete_counts)
    merge!(evidence["noise_switch"],Dict("cold_proposed"=>4000,"cold_accepted"=>0,
        "accepted_per_rung"=>[0],"left_start"=>false))
    stuck=merge(r.noise_swaps,(production_cold=[4000,0,0,0],production_state_cold=[4000,0],
        discrete_counts=evidence))
    mock=(noise_swaps=stuck,)
    summary=Dict{String,Any}("fit_health"=>Dict{String,Any}("overall"=>"ok","checks"=>Dict{String,Any}(
        "convergence"=>Dict{String,Any}("status"=>"ok","message"=>"parameters passed"))))
    Nereus._transdim_k_summary!(summary,r.chains,th.params,mock;
        cfg=Dict("transdim"=>Dict("planets"=>false)),engine="transdim_pt_emcee",n_walkers=8)
    Nereus._apply_convergence_verdict!(summary)
    @test summary["fit_health"]["converged"]===false
    @test summary["fit_health"]["checks"]["convergence"]["status"]=="fail"
end

@testset "sampler menu occupancy versus fixed-fit evidence from both starts" begin
    th,data,sources,reference=_nsp_fixture(); nms=th.params.config.noise_models
    results=Dict()
    for joint in (false,true), (seed,initial) in ((71,"GP-Rot"),(72,"AD"))
        td=TransDimConfig(max_kplanet=1,planets=false,noise=true,toggleable=nms,
            noise_exclusion_groups=[nms],noise_init_state=initial)
        r=sample_transdim_pt_emcee(NereusTarget(th.params,data),data;
            td,noise_state_posterior=joint ? sources : nothing,noise_state_posterior_weight=.8,
            noise_state_swap=false,noise_swap_rate=.8,n_temps=1,n_walkers=16,
            n_steps=6000,n_burnin=500,seed,show_progress=false,
            prune_stranded=false,adapt_ladder=false,n_birth_tries=1,n_birth_refine=0,
            period_jump_prob=0.)
        a=round.(Int,Nereus._draws(r.chains,:noise_active_1))
        b=round.(Int,Nereus._draws(r.chains,:noise_active_2))
        M=Nereus._k_by_walker(a+2b,size(r.chains,3),16)
        measured=Nereus._occupancy_logratio_half(M,2,1)
        lz=measured===nothing ? (mean(b)==1 ? Inf : -Inf) : measured.log_ratio
        se=measured===nothing ? Inf : sqrt(measured.variance)
        results[(joint,seed)]=mean(b)
        println("full menu joint=",joint," seed=",seed," initial=",initial,
            " P(AD)=",mean(b)," P(GP-Rot)=",mean(a)," P(none)=",mean(1 .-a.-b),
            " ΔlnZ=",lz," batch SE=",se," fixed ΔlnZ=",reference)
        if joint
            @test measured !== nothing
            @test abs(lz-reference)<3se
        else
            @test measured===nothing || abs(lz-reference)>3se
        end
    end
    expected=exp(reference)/(2+exp(reference)) # equal prior mass for none, GP and AD
    @test any(abs(results[(false,seed)]-expected)>.05 for seed in (71,72))
end
