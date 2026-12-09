using Test, Nereus, Random, Statistics, LinearAlgebra, Serialization

# A high-e 132 d orbit has a strong 66 d harmonic. Project its first two
# harmonics into a true two-circular-planet dataset; the high-e one-planet
# warm-up state absorbs the 66 d peak, leaving only higher harmonics.
function _irc_fixture()
    rng = MersenneTwister(73344)
    t = collect(range(0., 660.; length=200)) .+ 0.05randn(rng,200)
    data = Data(t_rv=t,rv=zeros(200),rv_err=fill(2.,200))
    priors = Dict{String,PriorSpec}("gamma_A"=>FixedPrior(0.),"sigma_A"=>FixedPrior(0.))
    for k in 1:2
        priors["P_k$k"] = k == 1 ? FixedPrior(132.) : LogUniformPrior(50.,90.)
        priors["K_k$k"] = FixedPrior(10.)
        priors["Mo_k$k"] = FixedPrior(0.)
        priors["sesinw_k$k"] = FixedPrior(0.)
        priors["secosw_k$k"] = FixedPrior(0.)
    end
    # Distinct data modes keep the existing per-mode label-order gate from
    # excluding a longer-period base planet. The geometry is fixed, no LC.
    priors["b_k1"]=FixedPrior(0.2); priors["rr_k1"]=FixedPrior(0.1)
    p = Params(; max_kplanet=2,planet_modes=[RVPM,RV_ONLY],data,
        instruments=InstrumentConfig(rv=["A"]),priors,stability=:none,M_s=1.,R_s=1.,
        parametrization=Nereus.ParametrizationConfig(time=:Mo,density=:rho_star))
    ref=Nereus.Theta{Float64}(p;td=Nereus.TransDimState(max_planets=2))
    Nereus.activate_planet!(ref.td,1)
    trap=Nereus.Theta{Float64}(p,copy(ref.values);td=copy(ref.td))
    b1,b2=p.layout.planet_blocks
    trap.values[b1.e2]=sqrt(0.8)
    curve=zeros(length(t)); Nereus._add_planet_rv!(curve,trap,data,1)
    X=hcat(cos.(2π.*t./132),sin.(2π.*t./132),cos.(2π.*t./66),sin.(2π.*t./66))
    coef=X\curve
    ref.values[b1.K]=hypot(coef[1],coef[2]); ref.values[b1.t]=mod(atan(-coef[2],coef[1])+2π*data.t_ref/132,2π)
    ref.values[b2.K]=hypot(coef[3],coef[4]); ref.values[b2.t]=mod(atan(-coef[4],coef[3])+2π*data.t_ref/66,2π)
    noise=randn(rng,length(t)); noise-=X*(X\noise)
    data.rv .= X*coef .+ 0.1noise
    # Keep the actual model priors consistent with the projected truth.
    for (k,b) in enumerate((b1,b2))
        priors["K_k$k"]=FixedPrior(ref.values[b.K])
        priors["Mo_k$k"]=FixedPrior(ref.values[b.t])
    end
    p=Params(; max_kplanet=2,planet_modes=[RVPM,RV_ONLY],data,
        instruments=InstrumentConfig(rv=["A"]),priors,stability=:none,M_s=1.,R_s=1.,
        parametrization=Nereus.ParametrizationConfig(time=:Mo,density=:rho_star))
    # Both end states are legal under the broad warm-up model. The flux and
    # edge-mixing experiment below conditions on the known base orbit, leaving
    # only the second period free, so its evidence has independent quadrature.
    warmpriors=copy(priors)
    warmpriors["K_k1"]=UniformPrior(0.1,20.)
    warmpriors["Mo_k1"]=UniformPrior(0.,2π)
    warmpriors["secosw_k1"]=UniformPrior(0.,sqrt(0.95))
    wp=Params(; max_kplanet=2,planet_modes=[RVPM,RV_ONLY],data,priors=warmpriors,
        instruments=InstrumentConfig(rv=["A"]),stability=:none,M_s=1.,R_s=1.,
        parametrization=Nereus.ParametrizationConfig(time=:Mo,density=:rho_star))
    return Nereus.Theta{Float64}(p,ref.values;td=ref.td),
        Nereus.Theta{Float64}(wp,trap.values;td=trap.td),data
end

@testset "burn-in state determines the frozen residual kernel" begin
    ref,trap,data=_irc_fixture()
    m=Nereus._PeriodSlotMap(true,1.,0.)
    setups=[]
    warmref=Nereus.Theta{Float64}(trap.params,copy(ref.values);td=copy(ref.td))
    for th in (warmref,trap)
        @test isfinite(Nereus.log_prior(th))
        @test isfinite(Nereus.rv_log_likelihood(th,data))
        cache=Nereus._InformedProposalCache()
        # This is the sampler's last training birth and subsequent freeze.
        S=Nereus._ls_informed_setup(th,m,log(50.),log(90.),50.,90.,data,
            MersenneTwister(1);bump=true,proposal_cache=cache)
        cache.frozen=true
        # Deaths can also seed a missing training entry: their reverse birth
        # is evaluated from the post-death state, without bumping the counter.
        deathcache=Nereus._InformedProposalCache()
        Nereus._informed_reverse_log_q(th,2,th.values,data,MersenneTwister(3),false;
            proposal_cache=deathcache)
        @test only(values(deathcache.entries)).log_periods==S.log_x
        @test only(values(deathcache.entries)).calls_since_update==0
        push!(setups,S)
        println("burn-in context e=",Nereus.planet_e_w(th,1)[1],
            " periods=",exp.(S.log_x)," weights=",S.w," K=",S.K_ls)
        after=Nereus._ls_informed_setup(ref,m,log(50.),log(90.),50.,90.,data,
            MersenneTwister(2);bump=true,proposal_cache=cache)
        @test after.log_x == S.log_x
    end
    @test setups[1].log_x != setups[2].log_x
    @test abs(exp(setups[1].log_x[argmax(setups[1].w)])-66)<1
    @test maximum(setups[2].w[abs.(exp.(setups[2].log_x).-66).<1];init=0.) < 0.1
end

@testset "fixed informed context is opt-in" begin
    @test :informed_context in Base.kwarg_decl(first(methods(sample_transdim_pt_emcee)))
end

@testset "fixed reference, explicit periods and exact paired densities" begin
    ref,trap,data=_irc_fixture()
    target=NereusTarget(ref.params,data)
    spec=Nereus._informed_context_spec(:reference)
    ctx=Nereus._build_fixed_informed_context(target,data,spec)
    @test ctx.frozen
    @test ctx.entries[:reference]["reference_k"]==1
    @test any(abs.(ctx.entries[:ls].periods.-66).<1)
    m=Nereus._PeriodSlotMap(true,1.,0.)
    before=deepcopy(ctx.entries)
    for th in (ref,trap), bump in (false,true)
        s=Nereus._ls_informed_setup(th,m,log(50.),log(90.),50.,90.,data,
            MersenneTwister(1);bump,proposal_cache=ctx)
        @test s.log_x==ctx.entries[:ls].log_periods
        @test s.K_ls==ctx.entries[:ls].K_est
    end
    @test ctx.entries[:ls].calls_since_update==0
    rng=MersenneTwister(123)
    for strategy in (InformedBirth(),JointInformedBirth()), _ in 1:100
        born,lqb=Nereus.propose_planet_birth(ref,rng,strategy;data,proposal_cache=ctx)
        isfinite(lqb) || continue
        # A death of either of the two slots is possible; score the second edge.
        expected=Nereus._informed_reverse_log_q(ref,2,born.values,data,rng,
            strategy isa JointInformedBirth;proposal_cache=ctx)
        @test lqb ≈ -expected atol=1e-12
    end
    for bad in (Dict("periods"=>[]),Dict("periods"=>[NaN]),Dict("periods"=>[-1.]),
                Dict("other"=>[66.]),Dict("periods"=>[66.],"reference"=>"x"))
        @test_throws ArgumentError Nereus._informed_context_spec(bad)
    end
    ps=Nereus._informed_context_spec((periods=[66.,66.,30.],))
    pc=Nereus._build_fixed_informed_context(target,data,ps)
    @test pc.entries[:ls].periods==[66.,30.]
    @test pc.entries[:ls].weights==[0.5,0.5]
    mktempdir() do dir
        path=joinpath(dir,"summary.json")
        point=Dict("k"=>1,"map"=>Dict("P_k1"=>132.,
            "K_k1"=>ref.values[ref.params.layout.planet_blocks[1].K],
            "Mo_k1"=>ref.values[ref.params.layout.planet_blocks[1].t]))
        write(path,Nereus.JSON3.write(point))
        fs=Nereus._informed_context_spec(Dict("reference"=>path))
        fc=Nereus._build_fixed_informed_context(target,data,fs)
        @test fc.entries[:ls].periods==ctx.entries[:ls].periods
    end
end

@testset "fixed context: prior occupancy, defaults, job dispatch and resume" begin
    ref,trap,data=_irc_fixture()
    target=NereusTarget(ref.params,data)
    td=TransDimConfig(max_kplanet=2,birth_strategies=[InformedBirth()],birth_weights=[1.])
    kw=(td=td,n_temps=1,n_walkers=16,seed=421,show_progress=false,
        period_jump_prob=0.,prune_stranded=false,likelihood_off=true)
    for option in (:reference,(periods=[66.],))
        r=sample_transdim_pt_emcee(target,data;kw...,informed_context=option,
            inclusion_prior=0.35,n_steps=4000,n_burnin=400)
        counts=vec(Array(r.chains[:n_planets]))
        actual=[mean(counts.==k) for k in 0:2]
        expected=[0.65^2,2*0.35*0.65,0.35^2]
        println("fixed context ",option," likelihood-off p(k)=",actual," prior=",expected)
        @test maximum(abs.(actual.-expected))<0.025
        @test r.informed_context!==nothing
    end
    a=sample_transdim_pt_emcee(target,data;kw...,n_steps=80,n_burnin=20)
    b=sample_transdim_pt_emcee(target,data;kw...,n_steps=80,n_burnin=20,informed_context=:burnin)
    @test a.chains.value.data==b.chains.value.data
    @test a.transdim_moves==b.transdim_moves
    @test a.informed_context===nothing
    mktempdir() do dir
        ck=joinpath(dir,"state.jls")
        opts=(kw...,n_burnin=20,informed_context=(periods=[66.],))
        full=sample_transdim_pt_emcee(target,data;opts...,n_steps=80)
        sample_transdim_pt_emcee(target,data;opts...,n_steps=40,checkpoint=ck)
        resumed=sample_transdim_pt_emcee(target,data;opts...,n_steps=80,checkpoint=ck,resume=true)
        @test full.chains.value.data==resumed.chains.value.data
        @test full.transdim_moves==resumed.transdim_moves
        @test full.informed_context==resumed.informed_context
        @test_throws ArgumentError sample_transdim_pt_emcee(target,data;kw...,n_burnin=20,
            informed_context=(periods=[65.],),n_steps=80,checkpoint=ck,resume=true)
        cfg=Dict("output_dir"=>dir,"transdim"=>Dict("max_kplanet"=>2,
            "informed_context"=>Dict("periods"=>[66.])),"sampler"=>Dict(
            "name"=>"transdim_pt_emcee","kwargs"=>Dict("n_steps"=>80,"n_burnin"=>20,
            "n_walkers"=>16,"n_temps"=>1,"show_progress"=>false,
            "likelihood_off"=>true,"period_jump_prob"=>0.)))
        dispatched=Nereus._dispatch_sampler(cfg,target,data,11)
        @test dispatched.informed_context["periods"]==[66.]
    end
end

@testset "fixed reference ln B is independent of the inclusion odds" begin
    ref,trap,data=_irc_fixture()
    target=NereusTarget(ref.params,data)
    ctx=Nereus._build_fixed_informed_context(target,data,Nereus._informed_context_spec(:reference))
    b=ref.params.layout.planet_blocks[2]
    hi=Nereus.Theta{Float64}(ref.params,copy(ref.values);td=copy(ref.td))
    Nereus.activate_planet!(hi.td,2)
    ll0=Nereus.rv_log_likelihood(ref,data)
    # Independent log-period midpoint quadrature over this one-dimensional
    # fixed-k posterior. Both prior and informed null-draw mass are retained.
    n=6000; dll=zeros(n); lq=zeros(n); lp=zeros(n)
    rng=MersenneTwister(1)
    for j in 1:n
        P=exp(log(50.)+(j-0.5)/n*log(90/50))
        hi.values[b.P]=P
        dll[j]=Nereus.rv_log_likelihood(hi,data)-ll0
        lp[j]=-log(P*log(90/50))
        lq[j]=Nereus._informed_reverse_log_q(ref,2,hi.values,data,rng,false;proposal_cache=ctx)
    end
    logmean(v)=Nereus.LogExpFunctions.logsumexp(v)-log(length(v))
    truth=logmean(dll)
    println("fixed-reference independent ln B=",truth)
    logrs=(0.,-8.,-16.,-20.)
    draws=zeros(20000,length(logrs))
    for j in axes(draws,1)
        born,lqb=Nereus.propose_planet_birth(ref,rng,InformedBirth();data,proposal_cache=ctx)
        isfinite(lqb) || continue
        delta=Nereus.rv_log_likelihood(born,data)-ll0
        dp=Nereus.log_prior(born)-Nereus.log_prior(ref)
        for (h,lr) in enumerate(logrs)
            draws[j,h]=exp(min(0.,delta+dp+lqb+lr))
        end
    end
    for (h,lr) in enumerate(logrs)
        # The edge selection factors are b1=1/2, d2*(1/2)=1/2.
        birth=logmean(lq.-lp.+min.(0.,dll.+lr.+lp.-lq))
        death=logmean(dll.-truth.+min.(0.,.-dll.-lr.+lq.-lp))
        estimate=birth-death-lr
        println("fixed-reference flux log r=",lr," ln B=",estimate)
        @test estimate ≈ truth atol=1e-10
        mc=log(mean(draws[:,h]))-death-lr
        se=std(draws[:,h])/mean(draws[:,h])/sqrt(size(draws,1))
        println("fixed-reference sampled-birth flux log r=",lr," ln B=",mc," ± ",se)
        @test abs(mc-truth)<5se+0.01
    end
    # Freeze a context trained on the high-e state, then compare actual
    # reversible k1<->k2 transitions on the identical target and RNG stream.
    learned=Nereus._InformedProposalCache()
    Nereus._ls_informed_setup(trap,Nereus._PeriodSlotMap(true,1.,0.),log(50.),log(90.),
        50.,90.,data,rng;bump=true,proposal_cache=learned)
    learned.frozen=true
    function edge_chain(context)
        rng=MersenneTwister(817); th=ref; transitions=0; true_transitions=0
        # Balance model odds using the independently computed evidence.
        lr=-truth
        for _ in 1:30000
            if th.td.n_planets_active==1
                proposed,lqb=Nereus.propose_planet_birth(th,rng,InformedBirth();data,proposal_cache=context)
                isfinite(lqb) || continue
                delta=Nereus.rv_log_likelihood(proposed,data)-Nereus.rv_log_likelihood(th,data)
                dp=Nereus.log_prior(proposed)-Nereus.log_prior(th)
                # Restrict to the second-slot edge: choose directions with
                # equal probability, cancel the full sampler's edge factors.
                if log(rand(rng))<delta+dp+lqb+lr
                    th=proposed; transitions+=1
                    true_transitions+=abs(Nereus.planet_P(th,2)-66)<2
                end
            else
                low=Nereus.Theta{Float64}(th.params,copy(th.values);td=copy(ref.td))
                lqr=Nereus._informed_reverse_log_q(low,2,th.values,data,rng,false;proposal_cache=context)
                delta=Nereus.rv_log_likelihood(low,data)-Nereus.rv_log_likelihood(th,data)
                dp=Nereus.log_prior(low)-Nereus.log_prior(th)
                if log(rand(rng))<delta+dp+lqr-lr
                    transitions+=1
                    true_transitions+=abs(Nereus.planet_P(th,2)-66)<2
                    th=low
                end
            end
        end
        return transitions,true_transitions
    end
    a=edge_chain(learned); b=edge_chain(ctx)
    println("trapped learned transitions=",a," fixed-reference=",b,
        " true-signal factor=",b[2]/max(1,a[2]))
    @test b[2]>3max(1,a[2])
end

@testset "fixed empty contexts and summary validation" begin
    ref,trap,data=_irc_fixture()
    target=NereusTarget(ref.params,data)
    emptydata=Data(t_rv=data.t_rv[1:3],rv=zeros(3),rv_err=ones(3))
    emptyctx=Nereus._build_fixed_informed_context(NereusTarget(ref.params,emptydata),emptydata,
        Nereus._informed_context_spec(:reference))
    @test isempty(emptyctx.entries[:ls].periods)
    # A later source with an obvious peak cannot fill a fixed empty context.
    @test Nereus._ls_informed_setup(ref,Nereus._PeriodSlotMap(true,1.,0.),log(50.),log(90.),
        50.,90.,data,MersenneTwister(1);bump=true,proposal_cache=emptyctx)===nothing
    @test isempty(emptyctx.entries[:ls].periods)
    for point in (Dict("wrong"=>1.), Dict("K_k1"=>99.))
        spec=Nereus._informed_context_spec((reference=(k=1,map=point),))
        @test_throws ArgumentError Nereus._build_fixed_informed_context(target,data,spec)
    end
    p=deepcopy(ref.params.config.priors)
    p["K_k1"]=UniformPrior(0.1,20.)
    params=Params(;max_kplanet=2,planet_modes=[RVPM,RV_ONLY],data,priors=p,
        instruments=InstrumentConfig(rv=["A"]),stability=:none,M_s=1.,R_s=1.,
        parametrization=Nereus.ParametrizationConfig(time=:Mo,density=:rho_star))
    # This path really runs the optimizer (rather than an all-fixed base).
    fitctx=Nereus._build_fixed_informed_context(NereusTarget(params,data),data,
        Nereus._informed_context_spec(:reference);seed=42)
    base=zeros(length(data.t_rv)); Nereus._add_planet_rv!(base,ref,data,1)
    z=base ./ ref.values[params.layout.planet_blocks[1].K]
    khat=dot(z,data.rv)/dot(z,z)
    @test fitctx.entries[:reference]["map"]["K_k1"] ≈ khat atol=1e-5
    @test any(abs.(fitctx.entries[:ls].periods.-66).<1)
    @test_throws ArgumentError Nereus._build_fixed_informed_context(NereusTarget(params,data),data,
        Nereus._informed_context_spec((reference=(k=1,map=Dict()),)))
    badpriors=copy(trap.params.config.priors)
    badpriors["sesinw_k1"]=UniformPrior(-1.,1.)
    badpriors["secosw_k1"]=UniformPrior(-1.,1.)
    bp=Params(;max_kplanet=2,planet_modes=[RVPM,RV_ONLY],data,priors=badpriors,
        instruments=InstrumentConfig(rv=["A"]),stability=:none,M_s=1.,R_s=1.,
        parametrization=Nereus.ParametrizationConfig(time=:Mo,density=:rho_star))
    point=Dict(n=>ref.values[ref.params.layout.name_to_idx[n]] for n in bp.layout.unfrozen_names if n!="P_k2")
    point["sesinw_k1"]=0.9; point["secosw_k1"]=0.9
    @test_throws ArgumentError Nereus._build_fixed_informed_context(NereusTarget(bp,data),data,
        Nereus._informed_context_spec((reference=(k=1,map=point),)))
    point["sesinw_k1"]=0.; point["secosw_k1"]=0.; point["K_k1"]=100.
    @test_throws ArgumentError Nereus._build_fixed_informed_context(NereusTarget(bp,data),data,
        Nereus._informed_context_spec((reference=(k=1,map=point),)))
end

@testset "zero-planet photometric reference and fixed joint BLS" begin
    t=collect(0.:0.03:12.)
    flux=1 .- 0.01 .* (abs.(mod.(t.-0.3.+1.5,3.).-1.5).<0.08)
    data=Data(t_phot=t,flux=flux,flux_err=fill(0.001,length(t)))
    priors=Dict{String,PriorSpec}("P_k1"=>UniformPrior(2.8,3.2),
        "Tc_k1"=>FixedPrior(0.3),"rr_k1"=>FixedPrior(0.1),"b_k1"=>FixedPrior(0.2),
        "sesinw_k1"=>FixedPrior(0.),"secosw_k1"=>FixedPrior(0.),
        "q1_PHOT"=>FixedPrior(0.3),"q2_PHOT"=>FixedPrior(0.2),
        "offset_PHOT"=>FixedPrior(0.),"jitter_PHOT"=>FixedPrior(0.))
    params=Params(;max_kplanet=1,planet_modes=[PM_ONLY],data,priors,
        instruments=InstrumentConfig(pm=["PHOT"]),stability=:none,
        parametrization=Nereus.ParametrizationConfig(time=:Tc,density=:rho_star),M_s=1.,R_s=1.)
    ctx=Nereus._build_fixed_informed_context(NereusTarget(params,data),data,
        Nereus._informed_context_spec(:reference);joint=true)
    @test isempty(ctx.entries[:ls].periods)
    @test any(abs.(ctx.entries[:bls].periods.-3).<0.03)
    theta=Nereus.Theta{Float64}(params;td=Nereus.TransDimState(max_planets=1))
    m=Nereus._PeriodSlotMap(true,1.,0.)
    s1=Nereus._joint_informed_setup(theta,m,log(2.8),log(3.2),2.8,3.2,data,
        MersenneTwister(1);bump=true,proposal_cache=ctx)
    Nereus.activate_planet!(theta.td,1)
    theta.values[params.layout.planet_blocks[1].P]=3.
    s2=Nereus._joint_informed_setup(theta,m,log(2.8),log(3.2),2.8,3.2,data,
        MersenneTwister(2);bump=true,proposal_cache=ctx)
    @test s1.log_x==s2.log_x
    @test s1.w==s2.w
    @test s1.t0==s2.t0
    @test ctx.entries[:bls].calls_since_update==0
    # Retained fixed limb-darkening overrides survive reduction.
    rt,rk=Nereus._informed_reference_theta(NereusTarget(params,data),
        Nereus._informed_context_spec((reference=(k=1,map=Dict("P_k1"=>3.)),)),1)
    @test rk==1
    @test rt.values[params.layout.name_to_idx["q1_PHOT"]]==0.3
    tt=TransitTimeSet(planet=1,epoch=0:3,tc=0.3 .+ 3 .* (0:3),tc_err=fill(0.001,4))
    tdata=Data(t_phot=t,flux=flux,flux_err=fill(0.001,length(t)),transit_times=[tt])
    tp=Params(;max_kplanet=1,planet_modes=[PM_ONLY],data=tdata,
        priors=merge(priors,Dict("sigma_tt_k1"=>FixedPrior(0.))),tt_jitter=[1],
        instruments=InstrumentConfig(pm=["PHOT"]),stability=:none,
        parametrization=Nereus.ParametrizationConfig(time=:Tc,density=:rho_star),M_s=1.,R_s=1.)
    tr,tk=Nereus._informed_reference_theta(NereusTarget(tp,tdata),
        Nereus._informed_context_spec(:reference),1)
    @test tk==0
    @test tr.td.n_planets_active==0
    @test length(tdata.transit_times)==1
end

@testset "reference resume preserves context and fingerprints summary contents" begin
    ref,trap,data=_irc_fixture()
    target=NereusTarget(ref.params,data)
    td=TransDimConfig(max_kplanet=2)
    kw=(td=td,likelihood_off=true,n_temps=1,n_walkers=12,n_burnin=20,
        seed=43,show_progress=false,period_jump_prob=0.,prune_stranded=false)
    mktempdir() do dir
        path=joinpath(dir,"ref.json"); ck=joinpath(dir,"auto.jls")
        point=Dict("k"=>1,"map"=>Dict())
        write(path,Nereus.JSON3.write(point))
        for option in (:reference,(reference=path,))
            full=sample_transdim_pt_emcee(target,data;kw...,n_steps=80,informed_context=option)
            sample_transdim_pt_emcee(target,data;kw...,n_steps=40,informed_context=option,checkpoint=ck)
            r=sample_transdim_pt_emcee(target,data;kw...,n_steps=80,informed_context=option,checkpoint=ck,resume=true)
            @test full.chains.value.data==r.chains.value.data
            @test full.transdim_moves==r.transdim_moves
            @test full.informed_context==r.informed_context
        end
        # Same path and valid new contents; the fingerprint must reject reuse.
        point["k"]=0
        write(path,Nereus.JSON3.write(point))
        @test_throws ArgumentError sample_transdim_pt_emcee(target,data;kw...,n_steps=80,
            informed_context=(reference=path,),checkpoint=ck,resume=true)
    end
end
