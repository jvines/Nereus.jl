using Test, Nereus, Random, Statistics, Serialization, MCMCChains

# Deliberately heterogeneous slots, eight RV zero-points, repeated nightly
# epochs, and a jointly fitted transit. No posterior oracle uses PTWorkspace.
function _tdlp_fixture(; gp=false, same_group=false)
    rng = MersenneTwister(73344)
    names = ["I$i" for i in 1:8]
    t = 2_460_000.0 .+ repeat(sort!(150rand(rng, 24)); inner = 2) .+
        repeat([0.0, 0.02], 24)
    inst = repeat(1:8; inner = 6)
    rv = 5cos.(2π .* (t .- t[1]) ./ 15.6) .+
        4cos.(2π .* (t .- t[1]) ./ 66.0) .+ 3randn(rng, length(t)) .+
        20 .* inst
    tp = 2_460_000.0 .+ collect(range(0, 32; length = 160))
    data = Data(t_rv = t, rv = rv, rv_err = fill(3.0, length(t)), rv_inst = inst,
        t_phot = tp, flux = ones(length(tp)), flux_err = fill(0.003, length(tp)))
    priors = Dict{String,PriorSpec}()
    for k in 1:3
        priors["P_k$k"] = k == 1 ? UniformPrior(15.59, 15.61) :
            (k == 2 && !same_group ? LogUniformPrior(1., 10.) : LogUniformPrior(20., 250.))
        priors["K_k$k"] = k == 1 ? UniformPrior(0.1, 15.) : UniformPrior(0., 250.)
        priors["phic_k$k"] = k == 1 ? UniformPrior(-0.05, 0.05) : UniformPrior(-π, π)
        for nm in ("sesinw", "secosw")
            priors["$(nm)_k$k"] = k == 1 ? UniformPrior(-0.3, 0.3) : UniformPrior(-1., 1.)
        end
    end
    for (i, name) in enumerate(names)
        priors["gamma_$name"] = UniformPrior(20i - 40., 20i + 40.)
        priors["sigma_$name"] = LogUniformPrior(0.1, 30.)
        priors["night_sigma_$name"] = UniformPrior(0.1, 10.)
    end
    priors["b_k1"] = UniformPrior(0., 0.8)
    priors["rr_k1"] = UniformPrior(0.03, 0.09)
    priors["offset_TESS"] = UniformPrior(-0.005, 0.005)
    priors["jitter_TESS"] = LogUniformPrior(0.0001, 0.005)
    priors["q1_TESS"] = UniformPrior(0.1, 0.5)
    priors["q2_TESS"] = UniformPrior(0.1, 0.5)
    models = NoiseModel[NightlyOffset()]
    if gp
        push!(models, CeleriteSHO())
        for (nm,v) in (("gp_log_S0",-1.),("gp_log_Q",0.),("gp_log_omega0",0.))
            priors[nm] = FixedPrior(v)
        end
    end
    params = Params(; max_kplanet = 3, planet_modes = [RVPM, RV_ONLY, RV_ONLY],
        instruments = InstrumentConfig(rv = names, pm = ["TESS"]), data,
        priors, M_s = 1., R_s = 1., stability = :none,
        noise_models = models,
        parametrization = Nereus.ParametrizationConfig(time = :phic))
    truth = Nereus.Theta{Float64}(params;td=Nereus.TransDimState(max_planets=3,n_noise=length(models)))
    Nereus.set_unfrozen!(truth, Float64[Nereus.prior_centre(ps) for ps in params.layout.unfrozen_priors])
    Nereus.activate_planet!(truth.td,1)
    truth.td.noise_active .= true
    Nereus.set_param!(truth,"K_k1",5.)
    data.rv .= first(Nereus.rv_predictions(truth,data)) .+
               4cos.(2π .* (t .- t[1]) ./ 66.) .+ 3randn(rng,length(t))
    # Only the short-period planet transits; generate actual transit data.
    data.flux .= first(Nereus.phot_predictions(truth,data)) .+
                 data.flux_err .* randn(rng,length(tp))
    return NereusTarget(params, data)
end

@testset "joint posterior, GP cache and checkpoint continuation" begin
    # GP + nightly terms exercise noise scratch as
    # well as the orbital and total-photometry caches. Check restored scalars
    # before even one resumed move can overwrite them.
    tg=_tdlp_fixture(gp=true)
    d=tg.data
    lk=ReentrantLock()
    counts=Dict{Symbol,Int}()
    lastparams=Ref(tg.params)
    function observe(event,th,lp,ll,beta,step,planet)
        refp=Nereus.log_prior(th)+length(th.td.planet_active)*log(0.5)
        refl=rv_log_likelihood(th,d)+transit_log_likelihood(th,d)
        lock(lk) do
            counts[event]=get(counts,event,0)+1
            lastparams[]=th.params
            @test lp ≈ refp atol=1e-8 rtol=1e-11
            @test ll ≈ refl atol=1e-7 rtol=1e-11
        end
    end
    mktempdir() do dir
        path=joinpath(dir,"joint-state.jls")
        kw=(td=TransDimConfig(max_kplanet=3),n_temps=4,n_walkers=80,
            n_burnin=40,seed=901,n_birth_tries=3,n_birth_refine=2,
            show_progress=false,prune_stranded=false,_state_observer=observe)
        run(n;extra...)=begin
            reset_transdim_caches!()
            target=_tdlp_fixture(gp=true)
            sample_transdim_pt_emcee(target,target.data;kw...,n_steps=n,extra...)
        end
        full=run(80)
        run(60;checkpoint=path)
        restored=run(80;checkpoint=path,resume=true)
        @test Array(full.chains)==Array(restored.chains)
        @test get(counts,:resume,0)>0
        @test all(c->c.frozen,open(deserialize,path).state.birth_proposals)
        # Reconstruct the public chain, independently of the observer's load
        # from walker storage, to check logging/column alignment too.
        params=lastparams[]
        cols=Symbol.(params.layout.unfrozen_names)
        draws=restored.chains.value.data
        names=Symbol.(MCMCChains.names(restored.chains))
        ix=Dict(n=>i for (i,n) in enumerate(names))
        th=Nereus.Theta{Float64}(params;td=Nereus.TransDimState(max_planets=3,n_noise=2))
        th.td.noise_active .= true
        for row in axes(draws,1)
            Nereus.set_unfrozen!(th,Float64[draws[row,ix[c],1] for c in cols])
            th.td.planet_active .= [draws[row,ix[Symbol("planet_active_$k")],1]>0.5 for k in 1:3]
            th.td.n_planets_active=count(th.td.planet_active)
            ref=Nereus.log_prior(th)+3log(0.5)+rv_log_likelihood(th,d)+transit_log_likelihood(th,d)
            @test draws[row,ix[:lp],1] ≈ ref atol=1e-7 rtol=1e-11
        end
    end
end

@testset "transdim stored posterior equals fresh joint posterior" begin
    tg = _tdlp_fixture()
    data = tg.data
    strategy = Nereus.MoMSBirth(tg.params; rng = MersenneTwister(18))
    counts = Dict{Symbol,Int}()
    worst = Ref(0.)
    inc = Ref(0.5)
    lk = ReentrantLock()
    function observe(event, th, lp, ll, beta, step, planet)
        fresh_lp = Nereus.spike_slab_log_prior(th, strategy, inc[])
        fresh_ll = rv_log_likelihood(th, data) + transit_log_likelihood(th, data)
        delta = abs((lp + beta * ll) - (fresh_lp + beta * fresh_ll))
        lock(lk) do
            counts[event] = get(counts, event, 0) + 1
            if event == :birth && th.td.planet_active[planet] &&
                    0.97 <= first(Nereus.planet_e_w(th, planet)) <= 0.996 &&
                    50 <= Nereus.planet_K(th, planet) <= 225
                counts[:high_e_birth] = get(counts, :high_e_birth, 0) + 1
                if step>100
                    counts[:frozen_high_e_birth] = get(counts, :frozen_high_e_birth, 0) + 1
                end
            end
            if delta > worst[]
                worst[] = delta
                delta > 1e-7 && @info "posterior invariant mismatch" event beta lp ll fresh_lp fresh_ll delta
            end
            @test isapprox(lp, fresh_lp; atol = 1e-8, rtol = 1e-11)
            @test isapprox(ll, fresh_ll; atol = 1e-7, rtol = 1e-11)
        end
    end
    for (same_group,logr) in ((true,0.),(false,0.),(false,-16.),(false,-20.))
        tg=_tdlp_fixture(;same_group)
        data=tg.data
        inc[] = exp(logr) / (1 + exp(logr))
        reset_transdim_caches!()
        r = sample_transdim_pt_emcee(tg, data; td = TransDimConfig(max_kplanet = 3),
            inclusion_prior = inc[],
            n_temps = 16, n_walkers = 80, n_steps = 300, n_burnin = 100,
            seed = 73344, n_birth_tries = 3, period_jump_prob = 0.1,
            prune_stranded = true, adapt_ladder = true, show_progress = false,
            _state_observer = observe)
    end
    @info "posterior invariants" counts worst=worst[]
    println("posterior event counts: ",sort!(collect(counts);by=first),"; worst discrepancy = ",worst[])
    for event in (:birth, :death, :period_jump, :swap, :draw)
        @test get(counts, event, 0) > 0
    end
    @test get(counts, :high_e_birth, 0) > 0
    @test get(counts, :frozen_high_e_birth, 0) > 0
end

@testset "frozen birth/death offset maps are exact inverses" begin
    tg = _tdlp_fixture()
    p,d=tg.params,tg.data
    th=Nereus.Theta{Float64}(p;td=Nereus.TransDimState(max_planets=3,n_noise=1))
    Nereus.set_unfrozen!(th,Float64[Nereus.prior_centre(ps) for ps in p.layout.unfrozen_priors])
    Nereus.activate_planet!(th.td,1)
    th.td.noise_active .= true
    rng=MersenneTwister(1984)
    ctx=Nereus._InformedProposalCache()
    for _ in 1:20
        Nereus.propose_planet_birth(th,rng,InformedBirth();data=d,proposal_cache=ctx)
    end
    ctx.frozen=true
    before=Nereus.content_hash(ctx)
    for family in (PriorBirth(),Nereus.MoMSBirth(p;rng=MersenneTwister(55)),
                   InformedBirth(),JointInformedBirth())
        kw=family isa Union{InformedBirth,JointInformedBirth} ?
            (;data=d,proposal_cache=ctx) : (;data=d)
        checked=0
        for _ in 1:200
            born,lqb=Nereus.propose_planet_birth(th,rng,family;kw...)
            isfinite(lqb) || continue
            k=findfirst(born.td.planet_active .!= th.td.planet_active)
            0<=first(Nereus.planet_e_w(born,k))<1 || continue
            Nereus._td_shift_rv_offsets!(born,born,k,d,-1.)
            # Search only for the reverse death (uniform selection of k).
            dead,lqd=Nereus.propose_planet_death(born,rng,family;kw...)
            while dead.td.planet_active != th.td.planet_active
                dead,lqd=Nereus.propose_planet_death(born,rng,family;kw...)
            end
            Nereus._td_shift_rv_offsets!(dead,born,k,d,1.)
            @test lqb+lqd ≈ 0. atol=1e-9
            g=unique(p.layout.systemic.rv_gamma)
            @test dead.values[g] ≈ th.values[g] atol=1e-12
            @test rv_log_likelihood(dead,d) ≈ rv_log_likelihood(th,d) atol=1e-10
            checked+=1
        end
        @test checked>20
    end
    @test Nereus.content_hash(ctx)==before
end
