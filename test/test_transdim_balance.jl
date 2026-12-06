using Test, Nereus, Random, Statistics, Distributions, LinearAlgebra, Serialization

@testset "trans-dimensional detailed balance" begin

# Ordinary occupancy at r=1 catches label multiplicities. At tiny r direct
# occupancy cannot resolve rare states; the flux tests below use independent
# conditional-prior/posterior draws and average acceptance probabilities.
@testset "informed identical-slot prior occupancy" begin
    rng = MersenneTwister(103)
    t = sort!(100 .* rand(rng, 32))
    data = Data(t_rv=t, rv=4 .* cos.(2π .* t ./ 17), rv_err=ones(32))
    priors = Dict{String,PriorSpec}("gamma_A"=>FixedPrior(0.), "sigma_A"=>FixedPrior(0.))
    for k in 1:2
        priors["P_k$k"] = LogUniformPrior(5., 40.)
        priors["K_k$k"] = UniformPrior(0., 10.)
        priors["Tp_k$k"] = UniformPrior(-80., 80.)
        priors["sesinw_k$k"] = FixedPrior(0.)
        priors["secosw_k$k"] = FixedPrior(0.)
    end
    params = Params(max_kplanet=2, planet_modes=fill(RV_ONLY,2), data=data,
        instruments=InstrumentConfig(rv=["A"]), priors=priors, stability=:none,
        parametrization=Nereus.ParametrizationConfig(time=:Tp))
    for logr in (0.,-16.,-20.)
        reset_transdim_caches!()
        odds=exp(logr)
        r = sample_transdim_pt_emcee(NereusTarget(params,data),data;
            td=TransDimConfig(max_kplanet=2), likelihood_off=true,
            inclusion_prior=odds/(1+odds),
            n_temps=2, n_walkers=24, n_steps=logr==0 ? 4000 : 1000, n_burnin=500,
            seed=104, show_progress=false, period_jump_prob=0., prune_stranded=false)
        counts = vec(Array(r.chains[:n_planets]))
        occ = [mean(counts .== k) for k in 0:2]
        prior=Nereus.transdim_k_prior(2;inclusion_prior=odds/(1+odds),slab_fraction=1.)
        # Batch uncertainty accounts for correlations between retained steps.
        nblock=20; width=length(counts)÷nblock
        se=[std([mean(counts[(j-1)*width+1:j*width].==k) for j in 1:nblock])/sqrt(nblock) for k in 0:2]
        println("prior occupancy at log r=",logr,": ",occ,"; expected ",prior)
        @test all(abs.(occ.-prior) .< 5 .* se .+ 3/length(counts))
    end
    # Resolve both rare model edges with independent exact conditional-prior
    # draws. This checks full p(k), including the 1/k! from period ordering,
    # where direct runs cannot count O(exp(-20)) visits in a reasonable test.
    rng=MersenneTwister(382)
    function conditional_prior(k)
        th=Nereus.Theta{Float64}(params;td=Nereus.TransDimState(max_planets=2))
        for j in 1:k
            Nereus.activate_planet!(th.td,j)
            for slot in Nereus.planet_slot_indices(params.layout.planet_blocks[j])
                u=findfirst(==(slot),params.layout.unfrozen_idx)
                u===nothing && continue
                th.values[slot]=rand(rng,params.layout.unfrozen_priors[u].dist)
            end
        end
        Nereus._sort_group_periods!(th)
        return th
    end
    ctx=Nereus._InformedProposalCache()
    for j in 0:400
        th=conditional_prior(j==0 ? 0 : 1)
        Nereus.propose_planet_birth(th,rng,InformedBirth();data,proposal_cache=ctx)
    end
    ctx.frozen=true
    logrs=[0.,-16.,-20.]
    edge_log_odds=zeros(2,3)
    for k in 0:1
        nbatch=6000
        birth=zeros(nbatch,3);death=zeros(nbatch,3)
        for j in 1:nbatch
            lo=conditional_prior(k)
            born,lqb=Nereus.propose_planet_birth(lo,rng,InformedBirth();data,proposal_cache=ctx)
            if isfinite(lqb)
                dp=Nereus.log_prior(born)-Nereus.log_prior(lo)
                birth[j,:].=exp.(min.(0.,(dp+lqb).+logrs))
            end
            hi=conditional_prior(k+1)
            dead,lqd=Nereus.propose_planet_death(hi,rng,InformedBirth();data,proposal_cache=ctx)
            dp=Nereus.log_prior(dead)-Nereus.log_prior(hi)
            death[j,:].=exp.(min.(0.,(dp+lqd).-logrs))
        end
        pb,_=Nereus._birth_death_probs(k,2)
        _,pd=Nereus._birth_death_probs(k+1,2)
        for h in 1:3
            b,d=birth[:,h],death[:,h]
            edge_log_odds[k+1,h]=log(pb*mean(b)/(pd*mean(d)))
            se=hypot(std(b)/mean(b),std(d)/mean(d))/sqrt(nbatch)
            expected=logrs[h]-log(k+1)
            @test abs(edge_log_odds[k+1,h]-expected)<5se+0.02
        end
    end
    for h in 1:3
        estimated=[1.,exp(edge_log_odds[1,h]),exp(sum(edge_log_odds[:,h]))]
        estimated./=sum(estimated)
        println("prior p(k) from equilibrium flux, log r=",logrs[h],": ",estimated)
    end

end

# Independent fixed-k integration of a circular RV signal. This deliberately
# integrates the actual likelihood rather than using a signal-to-noise/Occam
# estimate as an evidence reference. The base planet is fixed and very strong.
function _balance_fixture()
    rng = MersenneTwister(73344)
    n = 40
    t = sort!(160 .* rand(rng,n))
    base = 12 .* cos.(2π .* t ./ 3.1)
    signal = cos.(2π .* t ./ 37.3 .+ 0.7)
    X = hcat(ones(n), signal, sin.(2π .* t ./ 37.3))
    noise = randn(rng,n); noise -= X * (X \ noise)
    noise *= sqrt(n / sum(abs2,noise))
    # Tune once using the independent integration below, not sampler occupancy.
    rv = base .+ 1.6 .* signal .+ noise
    data = Data(t_rv=t,rv=rv,rv_err=ones(n))
    priors = Dict{String,PriorSpec}("P_k1"=>FixedPrior(3.1),
        "K_k1"=>FixedPrior(12.), "Tp_k1"=>FixedPrior(0.),
        "P_k2"=>LogUniformPrior(20.,80.), "K_k2"=>UniformPrior(0.,6.),
        "Tp_k2"=>UniformPrior(-80.,80.), "gamma_A"=>UniformPrior(-50.,50.),
        "sigma_A"=>FixedPrior(0.))
    for k in 1:2, nm in ("sesinw","secosw")
        priors["$(nm)_k$k"] = FixedPrior(0.)
    end
    params = Params(max_kplanet=2,planet_modes=fill(RV_ONLY,2),data=data,
        instruments=InstrumentConfig(rv=["A"]),priors=priors,stability=:none,
        parametrization=Nereus.ParametrizationConfig(time=:Tp))
    th = Nereus.Theta{Float64}(params;td=Nereus.TransDimState(max_planets=2))
    Nereus.activate_planet!(th.td,1)
    return th,data,rv-base
end

function _balance_grid(data,y; np=600,nk=64,nm=256, precision=nothing)
    Ps = exp.(range(log(20.),log(80.);length=np+1)[1:end-1] .+ log(4.)/(2np))
    Ks = ((1:nk) .- 0.5) .* (6/nk)
    Ms = -80. .+ ((1:nm) .- 0.5) .* (160/nm)
    yc = y .- mean(y)
    weights = Array{Float64}(undef,np,nk,nm)
    for (i,P) in enumerate(Ps), (l,M) in enumerate(Ms)
        z = cos.(2π .* (data.t_rv .- M) ./ P)
        z .-= mean(z)
        a = precision === nothing ? dot(yc,z) : dot(y, precision*z)
        b = precision === nothing ? dot(z,z)/2 : dot(z,precision*z)/2
        for (j,K) in enumerate(Ks)
            weights[i,j,l] = K*a-K*K*b
        end
    end
    mx=maximum(weights); weights .= exp.(weights .- mx)
    lnB = mx+log(mean(weights))
    return lnB,Ps,Ks,Ms
end

# Conditional equilibrium fluxes determine the model odds:
# P(2)/P(1)=E[accept birth|1] b_1 / E[accept death into 1|2] d_2.
# Averaging acceptance probabilities (rather than Bernoulli acceptances) keeps
# the r=e^-20 prior check and the r=1, lnB≈20 evidence check measurable.
function _balance_flux(th,data,y,grid; off=false,n=12000,precision=nothing,gamma_scale=1.)
    lnB,Ps,Ks,Ms = grid
    rng=MersenneTwister(9981)
    logs=[0.,-16.,-20.]
    births=zeros(n,3); deaths=zeros(n,3)
    layout=th.params.layout
    gammas=unique(layout.systemic.rv_gamma)
    groups=[findall(i -> layout.systemic.rv_gamma[data.rv_inst[i]] == g,
                    eachindex(y)) for g in gammas]
    block=layout.planet_blocks[2]
    reset_transdim_caches!()
    ctx=Nereus._InformedProposalCache()
    m=Nereus._period_slot_map(th,block,th.values)
    Nereus._ls_informed_setup(th,m,log(20.),log(80.),20.,80.,data,rng;
        bump=true,proposal_cache=ctx)
    ctx.frozen=true
    for j in 1:n
        lo=Nereus.Theta{Float64}(th.params,copy(th.values);td=copy(th.td))
        for (gamma,ii) in zip(gammas,groups)
            lo.values[gamma] = off ? 100rand(rng)-50 :
                mean(y[ii])+gamma_scale*randn(rng)/sqrt(length(ii))
        end
        born,lqb=Nereus.propose_planet_birth(lo,rng,InformedBirth();data,proposal_cache=ctx)
        if isfinite(lqb)
            Nereus._td_shift_rv_offsets!(born,born,2,data,-1.)
            dll=off ? 0. : Nereus.rv_log_likelihood(born,data)-Nereus.rv_log_likelihood(lo,data)
            @assert isfinite(Nereus.log_prior(lo)) (lo.values,Nereus.log_prior(lo))
            dp=Nereus.log_prior(born)-Nereus.log_prior(lo)
            for (z,lr) in enumerate(logs)
                births[j,z]=exp(min(0.,dll+dp+lr+lqb))
            end
        end
        off || continue
        hi=Nereus.Theta{Float64}(th.params,copy(th.values);td=copy(th.td))
        Nereus.activate_planet!(hi.td,2)
        hi.values[block.P]=exp(log(20.)+log(4.)*rand(rng))
        hi.values[block.K]=6rand(rng); hi.values[block.t]=-80+160*rand(rng)
        for gamma in gammas
            hi.values[gamma]=100rand(rng)-50
        end
        dead,lqd=Nereus.propose_planet_death(hi,rng,InformedBirth();data,proposal_cache=ctx)
        # A death of the fixed base goes to a different model, outside this edge.
        dead.td.planet_active[1] || continue
        Nereus._td_shift_rv_offsets!(dead,hi,2,data,1.)
        @assert isfinite(Nereus.log_prior(hi))
        dp=Nereus.log_prior(dead)-Nereus.log_prior(hi)
        for (z,lr) in enumerate(logs)
            deaths[j,z]=exp(min(0.,dp-lr+lqd))
        end
    end
    if !off
        # Integrate the reverse acceptance against the independent fixed-k
        # posterior on the *whole* grid, including rare tails. Random draws
        # miss those tails at r=1 (lnB≈20), underestimating reverse flux.
        m = Nereus._period_slot_map(th,block,th.values)
        S = Nereus._ls_informed_setup(th,m,log(20.),log(80.),20.,80.,data,rng;bump=false,proposal_cache=ctx)
        sums=zeros(3)
        vals=copy(th.values)
        yc=y.-mean(y)
        for (i,P) in enumerate(Ps), (l,M) in enumerate(Ms)
            z=cos.(2π .* (data.t_rv .- M)./P); z.-=mean(z)
            a=precision === nothing ? dot(yc,z) : dot(y,precision*z)
            b=precision === nothing ? dot(z,z)/2 : dot(z,precision*z)/2
            for K in Ks
                vals[block.P]=P; vals[block.K]=K; vals[block.t]=M
                lq=Nereus._informed_slot_log_q(th,block,vals,S,data,false;strict_wrap=true,exact_wrap=true)
                dp=-log(P*log(4.))-log(6.)-log(160.)
                dll=K*a-K*K*b
                for (h,lr) in enumerate(logs)
                    sums[h]+=exp(dll-lnB+min(0.,lq-dp-dll-lr))
                end
            end
        end
        for h in 1:3
            deaths[:,h].=sums[h]/(2length(Ps)*length(Ks)*length(Ms))
        end
    end
    estimates=Float64[]; errors=Float64[]
    for z in 1:3
        b,d=births[:,z],deaths[:,z]
        push!(estimates,log(mean(b)/mean(d)/2)-logs[z])
        push!(errors,hypot(std(b)/mean(b),std(d)/mean(d))/sqrt(n))
    end
    return estimates,errors
end

@testset "informed k fluxes at r=1, exp(-16), exp(-20)" begin
    th,data,y=_balance_fixture()
    g=_balance_grid(data,y)
    @info "fixed-k integrated evidence" lnB=g[1]
    @test 18 < g[1] < 22
    coarse=_balance_grid(data,y;np=300,nk=32,nm=128)
    @test abs(coarse[1]-g[1]) < 0.01
    prior,se0=_balance_flux(th,data,y,g;off=true)
    evidence,se=_balance_flux(th,data,y,g)
    println("prior-only reweighted lnB = ",prior," ± ",se0)
    println("RV reweighted lnB = ",evidence," ± ",se,"; reference = ",g[1])
    @test all(abs.(prior) .< 5 .* se0 .+ 0.03)
    @test all(abs.(evidence .- g[1]) .< 5 .* se .+ 0.03)
end

# Independent fixed-k integration with eight gamma groups and correlated
# nightly errors. Equal-size paired nights give constant covariance row sums
# within each instrument. Subtracting each group's mean therefore integrates
# gamma analytically, and the sampler's offset compensation makes the joint
# likelihood ratio independent of gamma. Its broad uniform bounds truncate
# Gaussian tails far below Float64 precision. The fixed transit factor cancels
# analytically because the additional planet is RV-only; joint likelihood
# evaluations with sampled transit parameters are tested in lp_consistency.
function _balance_rich_fixture()
    rng = MersenneTwister(73345)
    n = 64
    t = repeat(collect(0.:5.:155.); inner=2) .+ repeat([0.,0.02],32)
    inst = repeat(1:8;inner=8)
    G = zeros(n,8)
    for i in 1:n
        G[i,inst[i]]=1.
    end
    C = Matrix{Float64}(I,n,n)
    for i in 1:2:n
        C[i:i+1,i:i+1] .+= 0.4^2
    end
    Ci = inv(Symmetric(C))
    W = Ci-Ci*G*((G'*Ci*G)\(G'*Ci))
    base = 12cos.(2π .* t ./ 3.1)
    signal = cos.(2π .* t ./ 37.3 .+ 0.7)
    X = hcat(G,signal,sin.(2π .* t ./ 37.3))
    noise = randn(rng,n)
    noise -= X*((X'*Ci*X)\(X'*Ci*noise))
    noise *= sqrt((n-8)/dot(noise,W*noise))
    amplitude = sqrt(58/dot(signal,W*signal))
    y = amplitude .* signal .+ noise
    tp=collect(range(0.,20.;length=160))
    data=Data(t_rv=t,rv=base+y,rv_err=ones(n),rv_inst=inst,
        t_phot=tp,flux=ones(length(tp)),flux_err=fill(0.003,length(tp)))
    priors=Dict{String,PriorSpec}("P_k1"=>FixedPrior(3.1),
        "K_k1"=>FixedPrior(12.),"Tp_k1"=>FixedPrior(0.),
        "P_k2"=>LogUniformPrior(20.,80.),"K_k2"=>UniformPrior(0.,6.),
        "Tp_k2"=>UniformPrior(-80.,80.),"b_k1"=>FixedPrior(0.3),
        "rr_k1"=>FixedPrior(0.06),"offset_TESS"=>FixedPrior(0.),
        "jitter_TESS"=>FixedPrior(0.),"q1_TESS"=>FixedPrior(0.3),
        "q2_TESS"=>FixedPrior(0.2))
    for k in 1:2,nm in ("sesinw","secosw")
        priors["$(nm)_k$k"]=FixedPrior(0.)
    end
    names=string.(collect('A':'H'))
    for nm in names
        priors["gamma_$nm"]=UniformPrior(-50.,50.)
        priors["sigma_$nm"]=FixedPrior(0.)
        priors["night_sigma_$nm"]=FixedPrior(0.4)
    end
    params=Params(;max_kplanet=2,planet_modes=[RVPM,RV_ONLY],data,
        instruments=InstrumentConfig(rv=names,pm=["TESS"]),priors,
        noise_models=NoiseModel[NightlyOffset()],M_s=1.,R_s=1.,stability=:none,
        parametrization=Nereus.ParametrizationConfig(time=:Tp))
    th=Nereus.Theta{Float64}(params;td=Nereus.TransDimState(max_planets=2,n_noise=1))
    Nereus.activate_planet!(th.td,1)
    th.td.noise_active .= true
    data.flux .= first(Nereus.phot_predictions(th,data))
    return th,data,y,W
end

@testset "joint eight-instrument nightly-offset evidence is prior invariant" begin
    th,data,y,W=_balance_rich_fixture()
    grid=_balance_grid(data,y;precision=W,np=300,nk=32,nm=128)
    fine=_balance_grid(data,y;precision=W,np=600,nk=64,nm=256)
    @test abs(grid[1]-fine[1])<0.02
    @test 18<fine[1]<22
    evidence,se=_balance_flux(th,data,y,fine;precision=W,gamma_scale=sqrt(1+2*0.4^2))
    println("rich joint reweighted lnB = ",evidence," ± ",se,"; fixed-k = ",fine[1])
    @test all(abs.(evidence .- fine[1]) .< 5 .* se .+ 0.03)
end

@testset "frozen informed proposals are immutable and range-specific" begin
    th,data,_=_balance_fixture()
    rng=MersenneTwister(912)
    ctx=Nereus._InformedProposalCache()
    block=th.params.layout.planet_blocks[2]
    m=Nereus._period_slot_map(th,block,th.values)
    setup(lo,hi;cache=ctx,bump=true) = Nereus._ls_informed_setup(
        th,m,log(lo),log(hi),lo,hi,data,rng; bump,proposal_cache=cache)
    old=setup(20.,80.)
    setup(3.,5.)
    @test length(ctx.entries)==2
    @test all(c -> all(P -> 3 <= P <= 5, c.periods),
              [v for (k,v) in ctx.entries if k[3]==3.])
    for c in values(ctx.entries)
        c.calls_since_update=Nereus.INFORMED_CACHE_INTERVAL-1
    end
    ctx.frozen=true
    before=Nereus.content_hash(ctx)
    for _ in 1:(Nereus.INFORMED_CACHE_INTERVAL+1)
        now=setup(20.,80.)
        @test now.log_x==old.log_x
    end
    @test Nereus.content_hash(ctx)==before
    # A frozen miss never expands or evicts the learned table.
    miss1=setup(10.,19.)
    miss2=setup(10.,19.;bump=false)
    @test miss1.log_x==miss2.log_x
    @test Nereus.content_hash(ctx)==before
    # The wrapped Normal density is a sum over all images of the actual draw.
    v,mu,sigma,T=0.4,0.2,0.8,1.
    actual=Nereus._qk_logpdf(Nereus._QK_WRAPPED,mu,sigma,T,v,
                             th.params.layout,1;exact_wrap=true)
    expected=log(sum(pdf(Normal(mu,sigma),v+j*T) for j in -20:20))
    @test actual ≈ expected atol=1e-14
end

@testset "informed prior fallback retains the selected birth group" begin
    th,data,_=_balance_fixture()
    Nereus.deactivate_planet!(th.td,1)
    rng=MersenneTwister(1234)
    ctx=Nereus._InformedProposalCache(); ctx.frozen=true
    errors=Float64[]
    for _ in 1:100
        born,lqb=Nereus.propose_planet_birth(th,rng,InformedBirth();data,proposal_cache=ctx)
        isfinite(lqb) || continue
        _,lqd=Nereus.propose_planet_death(born,rng,InformedBirth();data,proposal_cache=ctx)
        push!(errors,lqb+lqd)
    end
    @test length(errors)>40
    @test maximum(abs,errors)<1e-10
end

end
