using Test, Nereus, Random, Statistics, Distributions, LinearAlgebra
isdefined(@__MODULE__, :_balance_fixture) || include(joinpath(@__DIR__,"fixtures","transdim_balance.jl"))

# Independent fixed-k quadrature also supplies training samples, with no
# trans-dimensional sampler involved in either the fit or the reference.
function _pib_grid_draws(data,y; n=12000,np=600,nk=64,nm=256)
    rng=MersenneTwister(884)
    Ps=exp.(range(log(20.),log(80.);length=np+1)[1:end-1].+log(4.)/(2np))
    Ks=((1:nk).-0.5).*(6/nk)
    Ms=-80 .+ ((1:nm).-0.5).*(160/nm)
    yc=y.-mean(y); logs=zeros(np,nk,nm)
    for (i,P) in enumerate(Ps),(l,M) in enumerate(Ms)
        z=cos.(2π.*(data.t_rv.-M)./P); z.-=mean(z)
        a=dot(yc,z); b=dot(z,z)/2
        logs[i,:,l] .= Ks .* a .- Ks.^2 .* b
    end
    mx=maximum(logs); weights=exp.(logs.-mx)
    lnB=mx+log(mean(weights))
    ix=rand(rng,Categorical(vec(weights)./sum(weights)),n)
    cart=CartesianIndices(weights)
    X=zeros(n,3)
    for j in 1:n
        i,k,l=Tuple(cart[ix[j]])
        X[j,:].=(Ps[i],Ks[k],Ms[l])
    end
    return lnB,X,(Ps,Ks,Ms,logs)
end

@testset "posterior-informed ln B and mixing on the audited synthetic signal" begin
    th,data,y=_balance_fixture()
    fixed,X,grid=_pib_grid_draws(data,y)
    coarse=_balance_grid(data,y;np=300,nk=32,nm=128)[1]
    @test abs(fixed-coarse)<0.01
    @test 18<fixed<22
    s=PosteriorInformedBirth(th.params,Dict(2=>Dict("P_k2"=>X[:,1],
        "K_k2"=>X[:,2],"Tp_k2"=>X[:,3]));max_components=8)
    println("posterior-informed fixed-k reference ln B=",fixed,
        "; fitted components=",length(s.proposals[2].components))
    block=th.params.layout.planet_blocks[2]
    # Integrate reverse flux over the independent fixed-k posterior grid,
    # including the tails that an ordinary r=1 run almost never samples.
    Ps,Ks,Ms,logs=grid
    ds=zeros(3); prior_ds=zeros(3); logrs=(0.,-16.,-20.)
    vals=copy(th.values)
    for (i,P) in enumerate(Ps),(l,M) in enumerate(Ms),(j,K) in enumerate(Ks)
        lp=-log(P*log(4.))-log(6.)-log(160.)
        lq=Nereus._posterior_logpdf(s.proposals[2],[P,K,M])
        dll=logs[i,j,l]
        for h in 1:3
            ds[h]+=exp(dll-fixed+min(0.,lq-lp-dll-logrs[h]))/2
            prior_ds[h]+=exp(min(0.,lq-lp-logrs[h]))/2
        end
    end
    ds./=length(logs); prior_ds./=length(logs)
    rng=MersenneTwister(9981); n=20000
    births=zeros(n,3); prior_births=zeros(n,3)
    for j in 1:n
        lo=Nereus.Theta{Float64}(th.params,copy(th.values);td=copy(th.td))
        gamma=th.params.layout.systemic.rv_gamma[1]
        lo.values[gamma]=mean(y)+randn(rng)/sqrt(length(y))
        born,lqb=Nereus.propose_planet_birth(lo,rng,s)
        # Only the second-slot edge is integrated here (base-slot group full).
        @assert born.td.planet_active[2]
        Nereus._td_shift_rv_offsets!(born,born,2,data,-1.)
        dll=Nereus.rv_log_likelihood(born,data)-Nereus.rv_log_likelihood(lo,data)
        dp=Nereus.log_prior(born)-Nereus.log_prior(lo)
        # Prior-only birth flux is rare-event importance sampled from h=(q+pi)/2.
        # Direct q draws miss most of the prior's volume at tiny r for a narrow
        # posterior proposal. Both components are normalized, h is exact, and
        # q/h <= 2 bounds the weights. The reverse is integrated independently.
        point=copy(born.values)
        if iseven(j)
            point[block.P]=exp(log(20.)+rand(rng)*log(4.))
            point[block.K]=6rand(rng); point[block.t]=-80+160rand(rng)
        end
        lq=Nereus._posterior_slot_log_q(th,2,point,s)
        lp=Nereus._prior_slot_log_q(th,block,point)
        lh=Nereus.LogExpFunctions.logaddexp(lq,lp)-log(2.)
        for h in 1:3
            births[j,h]=exp(min(0.,dll+dp+lqb+logrs[h]))
            prior_births[j,h]=exp(min(lq,lp+logrs[h])-lh)
        end
    end
    for h in 1:3
        estimate=log(mean(births[:,h])/ds[h]/2)-logrs[h]
        se=std(births[:,h])/mean(births[:,h])/sqrt(n)
        prior=log(mean(prior_births[:,h])/prior_ds[h]/2)-logrs[h]
        prior_se=std(prior_births[:,h])/mean(prior_births[:,h])/sqrt(n)
        println("posterior-informed flux log r=",logrs[h]," ln B=",estimate," ± ",se,
            "; prior-only=",prior," ± ",prior_se)
        @test abs(estimate-fixed)<5se+0.04
        @test abs(prior)<5prior_se+0.04
    end
    # Actual sampler comparison at balanced model odds: identical steps/seed,
    # with the established offset compensation and normal within-model moves.
    results=Dict()
    for (label,strategy) in (("informed",InformedBirth()),("posterior",s))
        reset_transdim_caches!()
        r=sample_transdim_pt_emcee(NereusTarget(th.params,data),data;
            td=TransDimConfig(max_kplanet=2,birth_strategies=[strategy],birth_weights=[1.]),
            inclusion_prior=exp(-20)/(1+exp(-20)),n_temps=2,n_walkers=32,
            n_steps=5000,n_burnin=1000,seed=510,show_progress=false,
            period_jump_prob=0.,prune_stranded=false,adapt_ladder=false,move_log="all")
        cold=filter(m->m.temperature==1 && !m.burnin,r.transdim_moves)
        transitions=count(m->m.accepted,cold)
        np=round.(Int,vec(Array(r.chains[:n_planets])))
        bywalker=Nereus._k_by_walker(np,size(r.chains,3),32)
        all_transitions=count(!=(0),diff(bywalker;dims=1))
        results[label]=(r,transitions,all_transitions)
        println(label," cold retained birth/death transitions=",transitions,
            "; all observed cold k transitions=",all_transitions)
    end
    factor=results["posterior"][2]/max(1,results["informed"][2])
    println("posterior-informed mixing improvement=",factor,"x")
    @test factor>3
    all_factor=results["posterior"][3]/max(1,results["informed"][3])
    println("all observed cold k transition improvement=",all_factor,"x")
    @test all_factor>3
    r=results["posterior"][1]
    counts=vec(Array(r.chains[:n_planets]))
    occupancy=log(count(==(2),counts)/count(==(1),counts))+20
    bsm=transdim_bsm(r.transdim_moves,1;prior_odds=exp(-20))
    cold_bsm=transdim_bsm(filter(m->m.beta==1.,r.transdim_moves),1;prior_odds=exp(-20))
    @test cold_bsm == bsm
    println("posterior-informed retained occupancy ln B=",occupancy,
        "; BSM ln B=",bsm.lnB," ± ",bsm.se,"; fixed-k=",fixed)
    @test abs(occupancy-fixed)<0.3
    @test abs(bsm.lnB-fixed)<5bsm.se+0.05
end
