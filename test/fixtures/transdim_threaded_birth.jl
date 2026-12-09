# Run in fresh Julia processes so the thread count really changes.
using Nereus, Random, Serialization, LinearAlgebra, Test, Logging
BLAS.set_num_threads(1)

function hammer_birth_mix(target, data, pib, option)
    lo = Nereus.Theta{Float64}(target.params;td=Nereus.TransDimState(max_planets=2))
    Nereus.set_unfrozen!(lo,Float64[Nereus.prior_centre(p) for p in target.params.layout.unfrozen_priors])
    hi = Nereus.Theta{Float64}(target.params,copy(lo.values);td=copy(lo.td))
    Nereus.activate_planet!(hi.td,1)
    context(d,joint) = option === nothing ? Nereus._InformedProposalCache() :
        Nereus._build_fixed_informed_context(target,d,Nereus._informed_context_spec(option);joint)
    for informed in (InformedBirth(),JointInformedBirth())
        # Include real photometric peaks when auditing the joint LS/BLS cache.
        tp = collect(0.:0.1:24.)
        flux = 1 .- 0.01 .* (abs.(mod.(tp .- 0.3 .+ 1.5,3.) .- 1.5) .< 0.15)
        joint = informed isa JointInformedBirth
        d = joint ? Data(t_rv=data.t_rv,rv=data.rv,rv_err=data.rv_err,
            t_phot=tp,flux=flux,flux_err=fill(0.001,length(tp)),t_ref=data.t_ref) : data
        score(ctx,rng) = Nereus._posterior_mix_ratio(lo,hi,1,true,[pib],[1.],0.5,
            [informed],[1.],nothing,d,rng,ctx,1.)
        expected = score(context(d,joint),MersenneTwister(1))
        @test isfinite(expected)
        # Deliberately share an initially cold context. This exercises both
        # lazy peak initialization and repeated mixture-density reads.
        shared = context(d,joint)
        scores = zeros(512)
        Threads.@threads :static for i in eachindex(scores)
            scores[i] = score(shared,MersenneTwister(i))
        end
        @test all(==(reinterpret(UInt64,expected)),reinterpret(UInt64,scores))
        if joint && option === nothing
            @test any(c->c isa Nereus.BLSCache && !isempty(c.periods),values(shared.entries))
        end
    end
end

function threaded_birth_run(dir, option; tries=1, posterior=true)
    reset_transdim_caches!()
    rng = MersenneTwister(73344)
    t = sort!(80 .* rand(rng, 40))
    data = Data(t_rv=t, rv=0.4sin.(2π .* t ./ 7.3), rv_err=ones(40))
    priors = Dict{String,PriorSpec}("gamma_A"=>FixedPrior(0.), "sigma_A"=>FixedPrior(0.))
    for k in 1:2
        priors["P_k$k"] = LogUniformPrior(2., 30.)
        priors["K_k$k"] = UniformPrior(0., 1.)
        priors["Mo_k$k"] = FixedPrior(0.)
        priors["sesinw_k$k"] = FixedPrior(0.)
        priors["secosw_k$k"] = FixedPrior(0.)
    end
    params = Params(;max_kplanet=2, planet_modes=fill(RV_ONLY,2), data, priors,
        instruments=InstrumentConfig(rv=["A"]), stability=:none,
        parametrization=Nereus.ParametrizationConfig(time=:Mo))
    target = NereusTarget(params,data)
    pib = PosteriorInformedBirth(params,Dict(1=>Dict(
        "P_k1"=>exp.(log(7.3) .+ 0.1randn(rng,200)), "K_k1"=>0.2 .+ 0.6rand(rng,200))))
    posterior && tries==1 && hammer_birth_mix(target,data,pib,option)
    td = posterior ? TransDimConfig(max_kplanet=2, transdim_fraction=1.,
        birth_strategies=[pib,InformedBirth()], birth_weights=[0.5,0.5]) :
        TransDimConfig(max_kplanet=2)
    kw = (;td, n_temps=3, betas=[1.,0.6,0.2], n_walkers=32, n_burnin=16,
        seed=97344, show_progress=false, prune_stranded=false, adapt_ladder=false,
        period_jump_prob=0., informed_context=option, n_birth_tries=tries, move_log="all")
    ck = joinpath(dir,"checkpoint.jls")
    full = sample_transdim_pt_emcee(target,data;kw...,n_steps=64)
    # Resume both during cache training and immediately after freezing.
    sample_transdim_pt_emcee(target,data;kw...,n_steps=8,checkpoint=ck)
    sample_transdim_pt_emcee(target,data;kw...,n_steps=32,checkpoint=ck,resume=true)
    resumed = sample_transdim_pt_emcee(target,data;kw...,n_steps=64,checkpoint=ck,resume=true)
    @test reinterpret(UInt64,vec(Array(full.chains))) == reinterpret(UInt64,vec(Array(resumed.chains)))
    @test full.transdim_moves == resumed.transdim_moves
    @test sum(full.planet_birth_proposed)>0 && sum(full.planet_death_proposed)>0
    @test any(m->m.move===:birth && m.accepted,full.transdim_moves)
    csv = joinpath(dir,"moves.csv")
    Nereus.save_transdim_moves(csv,full.transdim_moves)
    contexts = open(deserialize,ck).state.birth_proposals
    @test all(c->c.frozen,contexts)
    @test length(unique(objectid.(contexts)))==length(contexts)
    @test length(unique(objectid.(getfield.(contexts,:entries))))==length(contexts)
    if option !== nothing
        @test all(Nereus._fixed_informed_context,contexts)
        @test length(unique(objectid(c.entries[:ls]) for c in contexts))==length(contexts)
    end
    return (;chain=Array(full.chains), moves=read(csv,String),
        births=full.planet_birth_proposed, deaths=full.planet_death_proposed)
end

function threaded_birth_snapshots(dir)
    snapshots = []
    for (option,tries,posterior) in ((nothing,1,true), ((periods=[7.3],),1,true),
            (nothing,3,true), ((periods=[7.3],),3,true), (nothing,1,false))
        push!(snapshots,threaded_birth_run(dir,option;tries,posterior))
    end
    return snapshots
end

if abspath(PROGRAM_FILE)==@__FILE__
    @assert Threads.nthreads()==parse(Int,ARGS[2])
    mktempdir() do dir
        snapshots = with_logger(NullLogger()) do
            threaded_birth_snapshots(dir)
        end
        serialize(ARGS[1],snapshots)
    end
end
