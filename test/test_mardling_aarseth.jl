using Nereus, Test, Random, MCMCChains

const MA = Nereus

function ma_fixture(; mass=:M_sec_driven, modes=[RVAS, RVAS], stability=:mardling_aarseth,
                    periods=[3845.,10462.], masses=[0.25,0.21], ecc=[0.061,0.476],
                    inc=deg2rad.([57.2,56.3]), nodes=deg2rad.([289.,359.6]), mpri=1.007,
                    config_mass=mpri, primary_override=true, prior_overrides=Dict{String,PriorSpec}(),
                    companion_light=nothing)
    rel = any(MA.has_as,modes) ? RelAstromData(t=[50000.,50100.],ra_off=[0.,0.],
        dec_off=[0.,0.],ra_err=[1000.,1000.],dec_err=[1000.,1000.]) : nothing
    hgca = any(m -> MA.has_as(m) && !MA.has_rv(m),modes) ?
        HGCAData(epochs=mjd_epochs((1991.25,2004.6,2016.)),pmra=(0.,0.,0.),pmdec=(0.,0.,0.),
                 sigma_pmra=(0.5,0.02,0.03),sigma_pmdec=(0.4,0.02,0.03),
                 plx=10.,plx_err=0.1,hip_id=1) : nothing
    d = Data(t_rv=2_450_000. .+ [0.,100.,200.,300.,400.], rv=zeros(5), rv_err=fill(1e4,5),
             relastrom=rel,hgca=hgca)
    pri = Dict{String,PriorSpec}()
    any(MA.has_as,modes) && primary_override && (pri["M_pri"]=NormalPrior(mpri,0.02,0.5,2.))
    for k in eachindex(modes)
        # Broad enough for the short fit to propose both stable and unstable systems.
        pri[mass===:a_driven ? "a_k$k" : "P_k$k"] =
            mass===:a_driven ? LogUniformPrior(0.1,1e3) : LogUniformPrior(100.,1e6)
        pri[mass===:K_driven ? "K_k$k" : "M_sec_k$k"] =
            mass===:K_driven ? LogUniformPrior(1.,1e5) : UniformPrior(0.01,0.5)
    end
    merge!(pri,prior_overrides)
    p = Params(max_kplanet=length(modes), planet_modes=modes, stability=stability,
        M_s=config_mass, instruments=InstrumentConfig(rv=["X"]), data=d, priors=pri,
        companion_light=companion_light,
        parametrization=ParametrizationConfig(time=:Mo,mass=mass))
    th = Theta{Float64}(p)
    MA.set_unfrozen!(th, [MA.prior_centre(ps) for ps in p.layout.unfrozen_priors])
    set_n_p!(th,length(modes))
    for k in eachindex(modes)
        set_param!(th, mass===:a_driven ? "a_k$k" : "P_k$k",
            mass===:a_driven ? cbrt((mpri+masses[k])*(periods[k]/MA.KEPLER_YEAR_DAYS)^2) : periods[k])
        set_param!(th, mass===:K_driven ? "K_k$k" : "M_sec_k$k",
            mass===:K_driven ? cbrt(masses[k]^3*sin(inc[k])^3/(mpri+masses[k])^2/(periods[k]*(1-ecc[k]^2)^(3/2)*MA._F_M_FACTOR)) : masses[k])
        set_param!(th,"sesinw_k$k",sqrt(ecc[k]))
        set_param!(th,"secosw_k$k",0.)
        set_param!(th,"Mo_k$k",0.5)
        if haskey(p.layout.name_to_idx,"inc_k$k")
            set_param!(th,"inc_k$k",inc[k]); set_param!(th,"Omega_k$k",nodes[k])
        end
    end
    return th,d
end

function ma_chain(th; n=80, masks=nothing)
    p=th.params; nm=Symbol.(p.layout.unfrozen_names)
    arr=repeat(reshape(th.values[p.layout.unfrozen_idx],1,:,1),n,1,1)
    if masks!==nothing
        arr=cat(arr,reshape(Float64.(masks),n,:,1);dims=2)
        append!(nm,Symbol.("planet_active_" .* string.(1:size(masks,2))))
    end
    Chains(arr,nm)
end

# Input Jacobi axes directly; convert to periods with Kepler's third law,
# enclosing the primary + inner companion for the inner orbit, all three for outer.
function ma_axes_fixture(a_in, a_out; i_mut_deg=57.7, kwargs...)
    mpri, masses = 1.007, [0.25, 0.21]
    period(a, m) = 2π * sqrt((a * MA.AU_CM)^3 / (MA.GM_SUN_CGS * m)) / MA.DAY_SECONDS
    ma_fixture(; mpri, masses,
        periods=[period(a_in, mpri+masses[1]), period(a_out, mpri+sum(masses))],
        inc=[π/2, π/2], nodes=[0., deg2rad(i_mut_deg)], kwargs...)
end

@testset "MA01 eq. 90 hand-computed thresholds" begin
    # Eq. 90: Rp_crit/a_in = 2.8 * [(1+q)*(1+e)/sqrt(1-e)]^(2/5).
    # Multiply by (1-0.3*i/180), then divide by (1-e) for a_out/a_in.
    # q=0, e=0, i=0: 2.8 * 1^0.4 * 1 / 1 = 2.8.
    # q=1, e=0, i=60: 2^0.4=1.319507910773;
    #   2.8 * 1.319507910773 * 0.9 / 1 = 3.325159935148.
    # q=0.25, e=0.5, i=90: 1.25*1.5/sqrt(0.5)=2.651650429450;
    #   2.651650429450^0.4=1.477088469532;
    #   2.8 * 1.477088469532 * 0.85 / 0.5 = 7.030941114969.
    for (q, e, i, expected) in ((0.,0.,0.,2.8), (1.,0.,60.,3.325159935148),
                               (0.25,0.5,90.,7.030941114969))
        pair = MA._ma_pair(100.,10000.,1.,q,0.2,e,i)
        @test pair.critical ≈ expected rtol=1e-12
    end
end

@testset "HD 158783 axes and hierarchical dark/luminous triples" begin
    for mass in (:M_sec_driven, :K_driven),
        light in (:dark, :ms, Dict("k1"=>Dict("beta"=>0.1), "k2"=>Dict("beta"=>"free")))
        for (a_in, a_out, stable) in ((5.18,9.99,false), (5.18,103.6,true))
            th,d = ma_axes_fixture(a_in,a_out; mass, ecc=[0.061,0.476], companion_light=light)
            pair = only(MA._ma_pairs(th))
            @test pair.a_ratio ≈ a_out/a_in rtol=1e-12
            @test pair.i_mut_deg ≈ 57.7
            @test [planet_M_sec(th,k) for k in 1:2] ≈ [0.25,0.21] rtol=1e-12
            @test all(k -> (MA.companion_beta(th,k,1.007,planet_M_sec(th,k)) > 0) ==
                           (light !== :dark), 1:2)
            dark,_ = ma_axes_fixture(a_in,a_out; mass, companion_light=:dark)
            @test pair == only(MA._ma_pairs(dark))
            @test pair.non_crossing == stable
            @test MA._ma_stable(th) == stable
            @test (pair.ratio > 1) == stable
            for ll in (rv_log_likelihood(th,d),
                       rv_log_likelihood(th,d,MA.PTWorkspace(th.params,2;n_obs=length(d.t_rv))))
                @test stable ? isfinite(ll) : ll == -Inf
            end
        end
    end
end

@testset "MA01 job configuration alias" begin
    @test "ma01" in MA._KNOWN_STABILITY
    @test get(MA._STAB,"ma01",nothing) === :mardling_aarseth
    th,d = ma_axes_fixture(5.18,103.6)
    configs = [Dict("output_dir"=>"unused", "data"=>Dict("rv"=>Dict("csv"=>"unused")),
        "sampler"=>Dict("name"=>"ensemble"), "model"=>Dict("max_kplanet"=>2,
        "planet_modes"=>["RVAS","RVAS"], "stability"=>name))
        for name in ("mardling_aarseth","ma01")]
    for cfg in configs
        @test MA._validate_config(cfg) === nothing
        built,_,_ = MA._build_model(cfg,d,(M_s=1.007,R_s=nothing),["X"],String[])
        @test built.config.stability === :mardling_aarseth
    end
end

# Baseline fingerprints obtained before the new mode is implemented.
@testset "legacy stability bit patterns" begin
    for stab in (:none,:amd,:gladman)
        th,d=ma_fixture(stability=stab,modes=[RV_ONLY,RV_ONLY],mass=:K_driven,
            periods=[100.,10000.],ecc=[0.01,0.01],masses=[0.001,0.001],inc=[π/2,π/2])
        ll=rv_log_likelihood(th,d)
        @test reinterpret(UInt64,ll) == UInt64(13855810526339810150)
        @test isfinite(ll)
        ws=MA.PTWorkspace(th.params,2;n_obs=length(d.t_rv))
        @test reinterpret(UInt64,rv_log_likelihood(th,d,ws)) == reinterpret(UInt64,ll)
    end
    for stab in (:amd,:gladman)
        for (periods,ecc,stable) in (([100.,10000.],[0.01,0.01],true),
                                   ([100.,100.01],[0.8,0.8],false))
            th,d = ma_fixture(stability=stab,modes=[RV_ONLY,RV_ONLY],mass=:K_driven,
                periods=periods,ecc=ecc,masses=[0.001,0.001],inc=[π/2,π/2])
            @test check_stability(periods,[planet_K(th,k) for k in 1:2],ecc,1.007,stab) == stable
            for ll in (rv_log_likelihood(th,d),
                       rv_log_likelihood(th,d,MA.PTWorkspace(th.params,2;n_obs=length(d.t_rv))))
                @test stable ? isfinite(ll) : ll == -Inf
            end
        end
    end
end

@testset "Mardling–Aarseth physics and likelihood" begin
    for mode in (:M_sec_driven,:a_driven,:K_driven)
        th,d=ma_fixture(mass=mode)
        pair=only(MA._ma_pairs(th))
        @test pair.i_mut_deg ≈ acosd(cosd(57.2)*cosd(56.3)+sind(57.2)*sind(56.3)*cosd(289.0 - 359.6))
        @test pair.a_ratio ≈ 2.0 atol=0.15 # cumulative Jacobi outer mass
        @test pair.critical ≈ 6.8 atol=0.3
        @test pair.ratio < 1
        @test rv_log_likelihood(th,d) == -Inf
        @test rv_log_likelihood(th,d,MA.PTWorkspace(th.params,2;n_obs=length(d.t_rv))) == -Inf
        # Equivalent physical inputs produce the same margin in every mass mode.
        ref,_=ma_fixture()
        @test pair.ratio ≈ only(MA._ma_pairs(ref)).ratio rtol=1e-12
    end
    Pout=1000sqrt(10^3 * 1.1/1.2)
    th,d=ma_fixture(periods=[1000.,Pout],masses=[0.1,0.1],mpri=1.,ecc=[0.1,0.1],
        inc=[π/2,π/2],nodes=[0.,0.])
    pair=only(MA._ma_pairs(th))
    @test pair.a_ratio ≈ 10
    @test pair.ratio > 1 && pair.non_crossing
    @test isfinite(rv_log_likelihood(th,d))
    @test isfinite(rv_log_likelihood(th,d,MA.PTWorkspace(th.params,2;n_obs=length(d.t_rv))))
    c0=pair.critical
    for degrees in (30.,60.,90.,180.)
        set_param!(th,"Omega_k2",deg2rad(degrees))
        pair=only(MA._ma_pairs(th))
        @test pair.i_mut_deg ≈ degrees
        @test pair.critical/c0 ≈ 1-0.3degrees/180 rtol=1e-14
    end
    # Crossings are rejected even when the MA margin alone is above one.
    crossing=MA._ma_pair(100.,100sqrt(1.98^3*1.1/1.1001),1.1,0.0001,0.99,0.,180.)
    @test crossing.ratio > 1
    @test !crossing.non_crossing
    @test !MA._ma_pair(100.,200.,1.,0.1,0.,1.,0.).non_crossing
    @test isnan(MA._ma_pair(100.,200.,1.,NaN,0.,0.,0.).ratio)
end

@testset "true masses, cumulative hierarchy and active slots" begin
    # At fixed K/P/e, face-on inclinations imply more massive companions.
    low,dl=ma_fixture(mass=:K_driven,periods=[1000.,5000.],masses=[0.01,1.],
        mpri=1.,ecc=[0.,0.],inc=[deg2rad(5.),deg2rad(5.)],nodes=[0.,0.])
    edge=deepcopy(low)
    set_param!(edge,"inc_k1",π/2); set_param!(edge,"inc_k2",π/2)
    @test planet_M_sec(low,2) > 10planet_M_sec(edge,2)
    @test only(MA._ma_pairs(low)).ratio < 1
    @test only(MA._ma_pairs(edge)).ratio > 1
    @test rv_log_likelihood(low,dl) == -Inf
    @test isfinite(rv_log_likelihood(edge,dl))

    for mass in (:M_sec_driven,:a_driven,:K_driven)
    th,d=ma_fixture(mass=mass,modes=[RVAS,RVAS,RVAS],periods=[1000.,30000.,40000.],
        masses=[0.1,0.2,0.3],ecc=[0.01,0.01,0.01],inc=fill(1.,3),nodes=zeros(3),mpri=1.)
    pairs=MA._ma_pairs(th)
    @test pairs[2].a_ratio ≈ cbrt((40000/30000)^2*1.6/1.3)
    th.td=TransDimState(max_planets=3,n_noise=0)
    activate_planet!(th.td,1); activate_planet!(th.td,2)
    activate_planet!(th.td,3)
    @test rv_log_likelihood(th,d)==-Inf
    @test rv_log_likelihood(th,d,MA.PTWorkspace(th.params,3;n_obs=length(d.t_rv)))==-Inf
    deactivate_planet!(th.td,3)
    set_param!(th,mass===:a_driven ? "a_k3" : "P_k3",-1.)
    set_param!(th,mass===:K_driven ? "K_k3" : "M_sec_k3",NaN)
    @test length(MA._ma_pairs(th))==1
    @test isfinite(rv_log_likelihood(th,d))
    @test isfinite(rv_log_likelihood(th,d,MA.PTWorkspace(th.params,3;n_obs=length(d.t_rv))))
    # Non-contiguous active slots and sorting across mode groups.
    deactivate_planet!(th.td,2); activate_planet!(th.td,3)
    set_param!(th,mass===:a_driven ? "a_k3" : "P_k3",
        mass===:a_driven ? cbrt(1.2*(30000/MA.KEPLER_YEAR_DAYS)^2) : 30000.)
    set_param!(th,mass===:K_driven ? "K_k3" : "M_sec_k3",
        mass===:K_driven ? get_param(th,"K_k2") : 0.2)
    @test only(MA._ma_pairs(th)).outer == 3
    end
    mixed,dm=ma_fixture(modes=[RVAS,AS_ONLY],periods=[30000.,1000.],ecc=[0.01,0.01])
    mixed.td=TransDimState(max_planets=2)
    activate_planet!(mixed.td,1); activate_planet!(mixed.td,2)
    @test only(MA._ma_pairs(mixed)).inner == 2
    @test isfinite(rv_log_likelihood(mixed,dm))
    @test isfinite(rv_log_likelihood(mixed,dm,MA.PTWorkspace(mixed.params,2;n_obs=length(dm.t_rv))))
end

@testset "MA derived ratios, tables and fit health" begin
    th,d=ma_fixture(periods=[1000.,30000.],ecc=[0.01,0.01])
    ch=ma_chain(th)
    der=MA.compute_derived_system(ch,th.params)
    key="stab_ma_ratio_k1k2"
    @test all(x->x≈only(MA._ma_pairs(th)).ratio, der[key])
    # The primary and both companions are restored for every draw.
    varying=ma_chain(th)
    varying.value.data[2,findfirst(==(:M_pri),names(varying)),1]=1.4
    varying.value.data[2,findfirst(==(:M_sec_k1),names(varying)),1]=0.4
    set_param!(th,"M_pri",1.4); set_param!(th,"M_sec_k1",0.4)
    @test MA.compute_derived_system(varying,th.params)[key][2] ≈ only(MA._ma_pairs(th)).ratio
    @test MA.compute_derived_system(varying,th.params)[key][1] ≈ der[key][1]
    set_param!(th,"M_pri",1.007); set_param!(th,"M_sec_k1",0.25)
    entries=Dict(first(MA.science_derived(ch,th.params;M_s=1.007)))
    @test entries[key]["unit"]==""
    @test MA._derived_unit_lookup(key)==""
    @test MA._texsym(key)=="\$\\mathcal{R}_{\\mathrm{MA},1,2}\$"
    summary=Dict{String,Any}()
    MA._run_fit_health!(Dict("sampler"=>Dict("name"=>"ensemble")),ch,th.params,summary)
    health=summary["fit_health"]["checks"]["mardling_aarseth"]
    @test health["status"]=="ok"
    @test health["ratios"][key]["min"]≈der[key][1]
    bad,_=ma_fixture()
    summary=Dict{String,Any}()
    MA._run_fit_health!(Dict(),ma_chain(bad),bad.params,summary)
    @test summary["fit_health"]["checks"]["mardling_aarseth"]["status"]=="fail"
    masks=repeat([1. 0.],80,1)
    @test all(isnan,MA.compute_derived_system(ma_chain(th;masks=masks),th.params)[key])
    cross,dc=ma_fixture(periods=[100.,100sqrt(1.98^3*1.1/1.1001)],masses=[0.1,0.0001],
        mpri=1.,ecc=[0.99,0.],inc=[π/2,π/2],nodes=[0.,π])
    @test only(MA._ma_pairs(cross)).ratio>1
    @test rv_log_likelihood(cross,dc)==-Inf
    @test rv_log_likelihood(cross,dc,MA.PTWorkspace(cross.params,2;n_obs=length(dc.t_rv)))==-Inf
    @test first(MA._ma_fit_health(ma_chain(cross),cross.params)).status===:fail
end

@testset "MA configuration, warning and finite initialization" begin
    @test "mardling_aarseth" in MA._KNOWN_STABILITY
    @test MA._STAB["mardling_aarseth"]===:mardling_aarseth
    sampled,_=ma_fixture(config_mass=NaN)
    @test only(MA._ma_pairs(sampled)).ratio ≈ only(MA._ma_pairs(first(ma_fixture()))).ratio
    default_primary,_=ma_fixture(config_mass=NaN,primary_override=false)
    @test MA.astrom_M_pri(default_primary) > 0
    @test isfinite(only(MA._ma_pairs(default_primary)).ratio)
    @test_logs (:warn,r"mardling_aarseth.*mutual inclination.*0") ma_fixture(modes=[RV_ONLY,RV_ONLY])
    @test_logs Params(max_kplanet=2,planet_modes=[RV_ONLY,PM_ONLY],stability=:mardling_aarseth,
        instruments=InstrumentConfig(rv=["X"],pm=["T"]),parametrization=ParametrizationConfig(time=:Mo))
    @test_logs Params(max_kplanet=3,planet_modes=[RVAS,RVAS,PM_ONLY],stability=:mardling_aarseth,
        M_s=1.,instruments=InstrumentConfig(rv=["X"],pm=["T"]),parametrization=ParametrizationConfig(time=:Mo))
    @test_throws ArgumentError Params(max_kplanet=2,planet_modes=[RV_ONLY,RV_ONLY],
        stability=:mardling_aarseth,M_s=-1.,parametrization=ParametrizationConfig(time=:Mo))
    th,d=ma_fixture(modes=[RV_ONLY,RV_ONLY],periods=[1000.,30000.],ecc=[0.01,0.01])
    tg=NereusTarget(th.params,d;unconstrained=false)
    fit=sample_ensemble(tg;n_walkers=24,n_steps=35,n_burnin=10,n_scouts=0,
        seed=87,prune_stranded=false,show_progress=false)
    chains=fit isa Chains ? fit : fit.chains
    @test all(>(1),MA.compute_derived_system(chains,th.params)["stab_ma_ratio_k1k2"])
    @test all(MA._ma_draws(chains,th.params)["stab_ma_ratio_k1k2"].stable)
    pt=sample_pt_emcee(tg,d;n_temps=2,n_walkers=24,n_steps=25,n_burnin=10,
        seed=88,prune_stranded=false,stray_reset=false,bridge_headline=false,
        show_progress=false)
    @test all(MA._ma_draws(pt.chains,th.params)["stab_ma_ratio_k1k2"].stable)
    bad,_=ma_fixture(modes=[RV_ONLY,RV_ONLY])
    @test_throws ArgumentError sample_ensemble(tg;n_walkers=24,n_steps=4,n_burnin=0,
        init=bad.values[bad.params.layout.unfrozen_idx],n_scouts=0,
        seed=1,prune_stranded=false,show_progress=false)
    @test_throws ArgumentError sample_pt_emcee(tg,d;n_temps=2,n_walkers=24,n_steps=4,n_burnin=0,
        init=bad.values[bad.params.layout.unfrozen_idx],seed=1,show_progress=false)
    impossible,di=ma_fixture(modes=[RV_ONLY,RV_ONLY],periods=[1000.,1001.],
        prior_overrides=Dict("P_k1"=>UniformPrior(1000.,1000.1),
                             "P_k2"=>UniformPrior(1000.9,1001.)))
    @test_throws ErrorException MA._draw_from_prior(NereusTarget(impossible.params,di),
                                                  MersenneTwister(1);max_attempts=3)
    # An infeasible two-body mask must not prevent model selection from
    # starting in one of its feasible zero/one-companion models.
    seen=Ref(0)
    function observe(event,theta,lp,ll,beta,step,planet)
        event===:initial || return
        seen[]+=1
        @test MA._ma_stable(theta)
        @test isfinite(lp+ll)
    end
    td_fit=sample_transdim_pt_emcee(NereusTarget(impossible.params,di),di;
        td=TransDimConfig(max_kplanet=2),n_temps=2,n_walkers=24,n_steps=12,n_burnin=4,
        seed=91,inclusion_prior=0.999999,period_jump_prob=0.,prune_stranded=false,adapt_ladder=false,
        show_progress=false,_state_observer=observe)
    @test seen[]>0
    @test all(MA._draws(td_fit.chains,:n_planets) .<= 1)
end

@testset "MA cannot silently fall back to an RV-only stability API" begin
    @test_throws ArgumentError check_stability([100.,10000.],[10.,10.],[0.,0.],1.,:mardling_aarseth)
    @test_throws ArgumentError check_stability([100.,10000.],[10.,10.],[0.,0.],1.,:mardling_aarseth,
                                               zeros(Int,2),zeros(2),zeros(2))
    th,d=ma_fixture(modes=[RV_ONLY,RV_ONLY])
    @test_throws ArgumentError MA.EnzymeGradientConfig(NereusTarget(th.params,d))
end
