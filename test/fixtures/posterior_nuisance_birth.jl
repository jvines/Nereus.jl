# Two fixed orbital templates isolate the signal/jitter bottleneck. Independent
# fixed-model quadrature provides both the evidence reference and training draws.
function _pnb_fixture(; n=64, amplitude=8.)
    rng=MersenneTwister(733440)
    t=sort!(180rand(rng,n)); base=12cos.(2π.*t./3.1)
    z=cos.(2π.*t./66.)
    noise=randn(rng,n); noise-=hcat(ones(n),z)*(hcat(ones(n),z)\noise)
    noise .*= sqrt(n/sum(abs2,noise))
    data=Data(t_rv=t,rv=base.+amplitude.*z.+noise,rv_err=ones(n))
    priors=Dict{String,PriorSpec}("gamma_A"=>FixedPrior(0.),
        "sigma_A"=>UniformPrior(0.,15.))
    for k in 1:2
        priors["P_k$k"]=FixedPrior(k==1 ? 3.1 : 66.)
        priors["K_k$k"]=k==1 ? FixedPrior(12.) : UniformPrior(0.,16.)
        priors["Tp_k$k"]=FixedPrior(0.)
        priors["sesinw_k$k"]=FixedPrior(0.)
        priors["secosw_k$k"]=FixedPrior(0.)
    end
    params=Params(;max_kplanet=2,planet_modes=fill(RV_ONLY,2),data,
        instruments=InstrumentConfig(rv=["A"]),priors,stability=:none,
        parametrization=Nereus.ParametrizationConfig(time=:Tp))
    th=Nereus.Theta{Float64}(params;td=Nereus.TransDimState(max_planets=2))
    Nereus.activate_planet!(th.td,1)
    return th,data,data.rv-base,z
end

function _pnb_training(data,y,z; ns=800,nk=800,ndraws=6000)
    sigmas=((1:ns).-0.5).*(15/ns); Ks=((1:nk).-0.5).*(16/nk)
    ll(K,s)=-length(y)/2*log(2π*(1+s*s))-sum(abs2,y.-K.*z)/(2*(1+s*s))
    low=[ll(0.,s) for s in sigmas]
    high=[ll(K,s) for K in Ks,s in sigmas]
    logmean(X)=Nereus.LogExpFunctions.logsumexp(vec(X))-log(length(X))
    reference=logmean(high)-logmean(low)
    rng=MersenneTwister(229)
    il=rand(rng,Categorical(exp.(low.-Nereus.LogExpFunctions.logsumexp(low))),ndraws)
    ih=rand(rng,Categorical(vec(exp.(high.-Nereus.LogExpFunctions.logsumexp(vec(high))))),ndraws)
    cart=CartesianIndices(high)
    birth=Dict("K_k2"=>[Ks[cart[i][1]] for i in ih],
        "sigma_A"=>[sigmas[cart[i][2]] for i in ih])
    death=Dict("sigma_A"=>sigmas[il])
    return reference,birth,death
end

# A reversible, cold edge chain with ordinary within-model random walks. The
# known base planet is conditioned on; both directions choose the second edge
# with probability one. Production proposal densities are used without fitting
# to the edge chain. Forward starts draw from the prior; seeded starts use an
# independent fixed-k=2 draw. No burn-in adaptation or best-of-many selection.
function _pnb_edge_chain(th,data,strategy,fixed,birth; seeded=false,nsteps=60000,burn=2000)
    rng=MersenneTwister(221+seeded)
    x=Nereus.Theta{Float64}(th.params,copy(th.values);td=copy(th.td))
    si=th.params.layout.name_to_idx["sigma_A"]; ki=th.params.layout.planet_blocks[2].K
    x.values[si]=15rand(rng); x.values[ki]=16rand(rng)
    if seeded
        j=rand(rng,eachindex(birth["sigma_A"]))
        x.values[si]=birth["sigma_A"][j]; x.values[ki]=birth["K_k2"][j]
        Nereus.activate_planet!(x.td,2)
    end
    score(v)=Nereus.log_prior(v)+Nereus.rv_log_likelihood(v,data)-fixed*(v.td.n_planets_active-1)
    lp=score(x); occupancy=zeros(nsteps); transitions=0; nb=0; nd=0
    for step in 1:(nsteps+burn)
        # Symmetric random walks in raw coordinates, with ordinary support
        # rejection; at k=1 only the jitter is active.
        cand=Nereus.Theta{Float64}(x.params,copy(x.values);td=copy(x.td))
        cand.values[si]+=0.5randn(rng)
        x.td.n_planets_active==2 && (cand.values[ki]+=0.4randn(rng))
        v=score(cand)
        if log(rand(rng))<v-lp
            x=cand; lp=v
        end
        isbirth=x.td.n_planets_active==1
        if isbirth
            cand,lq=Nereus.propose_planet_birth(x,rng,strategy)
        else
            cand,lq=Nereus.propose_planet_death(x,rng,strategy)
            while !cand.td.planet_active[1]
                cand,lq=Nereus.propose_planet_death(x,rng,strategy)
            end
        end
        v=score(cand)
        if log(rand(rng))<v-lp+lq
            x=cand; lp=v
            if step>burn
                transitions+=1
                isbirth ? (nb+=1) : (nd+=1)
            end
        end
        step>burn && (occupancy[step-burn]=x.td.n_planets_active-1)
    end
    p=mean(occupancy)
    estimate=log(p/(1-p))+fixed
    batch=vec(mean(reshape(occupancy,1000,:);dims=1))
    se=0<p<1 ? std(batch)/sqrt(length(batch))/(p*(1-p)) : Inf
    return (;lnB=estimate,se,transitions,births=nb,deaths=nd,p)
end

function _pnb_thread_snapshots(;joint=true)
    snapshots=[]
    for tries in (1,3)
        th,data,y,z=_pnb_fixture(n=16,amplitude=1.)
        if tries==3
            priors=copy(th.params.config.priors)
            priors["gamma_A"]=UniformPrior(-20.,20.)
            priors["dvdt"]=NormalPrior(0.,0.1)
            params=Params(;max_kplanet=2,planet_modes=fill(RV_ONLY,2),data,priors,
                instruments=InstrumentConfig(rv=["A"]),trend_order=1,stability=:none,
                parametrization=Nereus.ParametrizationConfig(time=:Tp))
            th=Nereus.Theta{Float64}(params;td=copy(th.td))
        end
        rng=MersenneTwister(880)
        birth=Dict("K_k2"=>16rand(rng,200),"sigma_A"=>15rand(rng,200))
        death=Dict("sigma_A"=>15rand(rng,200))
        if tries==3
            for (name,draws) in (("gamma_A",40rand(rng,200).-20.),("dvdt",0.1randn(rng,200)))
                birth[name]=draws; death[name]=draws
            end
        end
        nuisance=tries==3 ? ["sigma_A","gamma_A","dvdt"] : "jitter"
        kwargs=joint ? (;nuisance,death_posterior=death) : (;)
        s=PosteriorInformedBirth(th.params,Dict(2=>birth);max_components=1,kwargs...)
        old=PosteriorInformedBirth(th.params,Dict(2=>birth);max_components=1)
        td=TransDimConfig(max_kplanet=2,birth_strategies=[PriorBirth(),s,old,InformedBirth()],
            birth_weights=[0.1,0.5,0.2,0.2],transdim_fraction=0.8)
        kw=(;td,n_temps=3,betas=[1.,0.6,0.2],n_walkers=16,n_burnin=24,
            seed=73344,period_jump_prob=0.,prune_stranded=false,adapt_ladder=false,
            show_progress=false,n_birth_tries=tries,move_log="all",likelihood_off=true)
        mktempdir() do dir
            reset_transdim_caches!()
            target=NereusTarget(th.params,data)
            full=sample_transdim_pt_emcee(target,data;kw...,n_steps=96)
            ck=joinpath(dir,"checkpoint.jls")
            sample_transdim_pt_emcee(target,data;kw...,n_steps=16,checkpoint=ck)
            resumed=sample_transdim_pt_emcee(target,data;kw...,n_steps=96,checkpoint=ck,resume=true)
            @assert reinterpret(UInt64,vec(Array(full.chains)))==reinterpret(UInt64,vec(Array(resumed.chains)))
            @assert full.transdim_moves==resumed.transdim_moves
            csv=joinpath(dir,"moves.csv"); save_transdim_moves(csv,full.transdim_moves)
            push!(snapshots,(;chain=Array(full.chains),moves=read(csv,String),
                births=full.planet_birth_proposed,deaths=full.planet_death_proposed))
        end
    end
    # Also snapshot the untouched default strategy configuration, for direct
    # comparison with the pre-feature source tree as well as thread parity.
    th,data,_,_=_pnb_fixture(n=16,amplitude=1.)
    r=sample_transdim_pt_emcee(NereusTarget(th.params,data),data;
        td=TransDimConfig(max_kplanet=2),n_temps=2,n_walkers=16,
        n_steps=64,n_burnin=16,likelihood_off=true,seed=744,
        show_progress=false,prune_stranded=false,adapt_ladder=false,period_jump_prob=0.,move_log="all")
    mktempdir() do dir
        csv=joinpath(dir,"moves.csv"); save_transdim_moves(csv,r.transdim_moves)
        push!(snapshots,(;chain=Array(r.chains),moves=read(csv,String),
            births=r.planet_birth_proposed,deaths=r.planet_death_proposed))
    end
    return snapshots
end

if abspath(PROGRAM_FILE)==@__FILE__
    using Nereus, Random, Statistics, Distributions, LinearAlgebra, Serialization, Logging
    BLAS.set_num_threads(1)
    @assert Threads.nthreads()==parse(Int,ARGS[2])
    result=with_logger(NullLogger()) do
        _pnb_thread_snapshots(;joint=length(ARGS)<3 || ARGS[3]!="legacy")
    end
    serialize(ARGS[1],result)
end
