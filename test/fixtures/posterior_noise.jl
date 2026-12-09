# An exactly linear RV experiment. AD removes 2.7 times the planet template
# and an orthogonal activity vector. The GP is effectively white here, so
# fixed-state one-dimensional quadrature supplies an independent evidence.
function _nsp_fixture(;rich=false)
    rng=MersenneTwister(943)
    n=64; t=collect(range(0,80;length=n)); z=cos.(2π.*t./7.3)
    u=sin.(2π.*t./11.7); u-=hcat(ones(n),z)*(hcat(ones(n),z)\u); u./=sqrt(sum(abs2,u)/n)
    e=randn(rng,n); A=hcat(ones(n),z,u); e-=A*(A\e); e./=sqrt(sum(abs2,e)/n)
    activity=sqrt(3/n).*u
    data=Data(t_rv=t,rv=12z+activity+e,rv_err=ones(n),
        indicators=Dict("bis"=>2.7z+activity),normalize_indicators=false)
    nms=NoiseModel[CeleriteRotation(),ActivityDecorrelation(indicators=["bis"])]
    priors=Dict{String,PriorSpec}("P_k1"=>FixedPrior(7.3),"K_k1"=>UniformPrior(0.,20.),
        "Tp_k1"=>FixedPrior(0.),"sesinw_k1"=>FixedPrior(0.),"secosw_k1"=>FixedPrior(0.),
        "gamma_A"=>FixedPrior(0.),"sigma_A"=>FixedPrior(0.),
        "gp_sigma"=>FixedPrior(1e-6),"gp_period"=>FixedPrior(13.),
        "gp_Q0"=>FixedPrior(1.),"gp_dQ"=>FixedPrior(1.),"gp_f"=>FixedPrior(0.5))
    for name in Nereus.noise_param_names(nms[2],InstrumentConfig(rv=["A"]))
        priors[name]=FixedPrior(1.)
    end
    if rich
        priors["sigma_A"]=UniformPrior(.01,4.)
        priors["gamma_A"]=UniformPrior(-2.,2.)
        for name in Nereus.noise_param_names(nms[2],InstrumentConfig(rv=["A"]))
            priors[name]=UniformPrior(.5,1.5)
        end
        delete!(priors,"Tp_k1"); priors["Mo_k1"]=UniformPrior(0.,2π)
    end
    p=Params(;max_kplanet=1,planet_modes=[RV_ONLY],data,instruments=InstrumentConfig(rv=["A"]),
        noise_models=nms,transdim_noise=true,priors,stability=:none,
        parametrization=Nereus.ParametrizationConfig(time=rich ? :Mo : :Tp))
    th=Nereus.Theta{Float64}(p;td=TransDimState(max_planets=1,n_noise=2))
    Nereus.set_unfrozen!(th,[Nereus.quantile(pr,.5) for pr in p.layout.unfrozen_priors])
    Nereus.activate_planet!(th.td,1)
    grid=collect(range(.0025,19.9975;length=4000)); logs=[]; sources=Dict()
    for (j,label) in enumerate(("GP-Rot","AD"))
        th.td.noise_active.=(1:2).==j
        ll=Float64[]
        for K in grid
            Nereus.set_param!(th,"K_k1",K)
            push!(ll,Nereus.rv_log_likelihood(th,data))
        end
        norm=Nereus.LogExpFunctions.logsumexp(ll)
        push!(logs,norm-log(length(grid)))
        ix=rand(rng,Categorical(exp.(ll.-norm)),3000)
        sources[label]=Dict("K_k1"=>grid[ix])
        if rich
            sources[label]["K_k1"]=(j==1 ? 12. : 9.3) .+.15randn(rng,3000)
            for name in p.layout.unfrozen_names
                name=="K_k1" && continue
                sources[label][name]=name=="sigma_A" ? exp.(-1 .+.1randn(rng,3000)) :
                    name=="Mo_k1" ? mod.(2π-.04 .+.05randn(rng,3000),2π) :
                    name=="gamma_A" ? .1randn(rng,3000) : 1 .+.05randn(rng,3000)
            end
        end
    end
    Nereus.set_param!(th,"K_k1",12.)
    th.td.noise_active.=[true,false]
    return th,data,sources,logs[2]-logs[1]
end

function _nsp_chain(th,data,sources;seed=1,start=1,joint=true,off=false,nsteps=40000)
    nms=th.params.config.noise_models
    td=TransDimConfig(max_kplanet=1,planets=false,noise=true,toggleable=nms,noise_exclusion_groups=[nms])
    props=Nereus._fit_noise_state_posteriors(th.params,td,sources)
    x=Nereus.Theta{Float64}(th.params,copy(th.values);td=copy(th.td))
    x.td.noise_active.=(1:2).==start
    ki=th.params.layout.name_to_idx["K_k1"]; x.values[ki]=start==1 ? 12. : 9.3
    rng=MersenneTwister(seed); trace=Int[]; accepted=0
    lp(v)=Nereus.log_prior(v)+(off ? 0. : Nereus.rv_log_likelihood(v,data))
    current=lp(x)
    for step in 1:nsteps
        v=copy(x.values); v[ki]+=0.15randn(rng)
        c=Nereus.Theta{Float64}(x.params,v;td=copy(x.td)); l=lp(c)
        if log(rand(rng))<l-current; x=c;current=l; end
        use_joint=joint && (!off || rand(rng)<.5)
        c,q=use_joint ? Nereus.propose_noise_swap_posterior(x,rng,nms,nms,props) :
            Nereus.propose_noise_swap(x,rng,nms,nms;data)
        l=isfinite(q) ? lp(c) : -Inf
        if log(rand(rng))<l-current+q; x=c;current=l; accepted+=1; end
        step>2000 && push!(trace,x.td.noise_active[2] ? 2 : 1)
    end
    p=mean(trace.==2)
    b=Nereus._occupancy_logratio_half(reshape(trace,:,1),2,1)
    return (;p,lnB=b===nothing ? (p==1 ? Inf : -Inf) : b.log_ratio,
        se=b===nothing ? Inf : sqrt(b.variance),accepted)
end
