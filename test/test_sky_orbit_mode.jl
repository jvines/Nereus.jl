using Nereus, Test, Random, Statistics, MCMCChains

# Two narrow inclination modes with the same period. The dominant Omega
# straddles 0/2pi; a linear angle split would break this one physical mode.
function _sky_mode_fixture(; multimodal=true)
    rng = MersenneTwister(22479)
    t = collect(range(2_456_900.,2_459_100.;length=80))
    psi = 2π .* rand(rng,length(t))
    pf = sin.(2π .* (t .- first(t)) ./ 365.25 .- psi)
    iad = IADData(t=t,abscissa=zeros(length(t)),abscissa_err=fill(0.03,length(t)),
        psi=psi,parallax_factor=pf,pm_factor=(t .- 2_457_388.5)./365.25,
        inst=ones(Int,length(t)),ref_params=[ntuple(_->0.,5)],abscissa_kind=[:absolute])
    pl = (a=LogUniformPrior(0.3,6.),M_sec=LogUniformPrior(0.001,0.1),
        sesinw=UniformPrior(-1.,1.),secosw=UniformPrior(-1.,1.),
        inc=SinePrior(),Omega=UniformPrior(0.,2π),Mo=UniformPrior(0.,2π))
    target = build_target(M_pri=0.644,planets=(b=pl,),iad=iad,iad_names=String[],
        plx=NormalPrior(13.6,0.5),M_s=0.644)
    truth = Dict("a_k1"=>2.4,"M_sec_k1"=>0.04,"sesinw_k1"=>0.45,
        "secosw_k1"=>0.3,"inc_k1"=>deg2rad(45.),"Omega_k1"=>0.,
        "Mo_k1"=>1.,"plx"=>13.6)
    theta = Theta{Float64}(target.params)
    for (k,v) in truth
        set_param!(theta,k,v)
    end
    orb,ms = Nereus._planet_orbit(theta,1,astrom_M_pri(theta),astrom_plx(theta),target.data.t_ref)
    for j in eachindex(t)
        x,y = Nereus.star_reflex_offset(orb,t[j],ms)
        target.data.iad.abscissa[j] = Nereus.along_scan_projection(x,y,psi[j]) +
            13.6pf[j] + 3sin(psi[j]) - 2cos(psi[j]) +
            (40sin(psi[j])-25cos(psi[j]))*iad.pm_factor[j] + 0.03randn(rng)
    end
    nm = target.params.layout.unfrozen_names
    arr = zeros(240,length(nm)+1,1)
    for i in 1:240
        d = copy(truth)
        other = multimodal && i > 140
        d["inc_k1"] = deg2rad(other ? 75. : 45.) + 0.0002randn(rng)
        d["Omega_k1"] = mod((other ? 2.9 : 0.) + 0.0002randn(rng),2π)
        d["plx"] += 0.002randn(rng) + (other ? 0.3 : 0.)
        arr[i,1:end-1,1] = [d[k] for k in nm]
        arr[i,end,1] = -0.001i
    end
    return target,Chains(arr,vcat(Symbol.(nm),:lp))
end

# Independent definition of the old, whole-pool medoid, for the unimodal check.
function _whole_sky_medoid(chains,params,data,ps,times)
    scores = map(ps.draw_idx) do i
        d = Nereus._theta_from_chain_row(chains,params,i)
        orb,ms = Nereus._planet_orbit(d,1,astrom_M_pri(d),astrom_plx(d),data.t_ref)
        sum(enumerate(times)) do (j,t)
            x,y = Nereus.star_reflex_offset(orb,t,ms)
            abs2(x-ps.bands.x.median[j])+abs2(y-ps.bands.y.median[j])
        end
    end
    return ps.draw_idx[argmin(scores)]
end

@testset "sky orbit uses a dominant physical mode and its own nuisance solution" begin
    target,chains = _sky_mode_fixture()
    params,data = target.params,target.data
    S = Nereus._astrometry_model_scene(chains,params,data,1)
    # Identify the orbit from the actual curve, independently of metadata.
    ps = Nereus._sky_posterior(chains,params,data,S.draw_idx,1,S.track_t;reflex=true)
    medoid = Nereus._sky_medoid(chains,params,data,ps,1,S.track_t;reflex=true)
    dominant = Nereus._sky_posterior(chains,params,data,collect(1:140),1,S.track_t;reflex=true)
    expected = _whole_sky_medoid(chains,params,data,dominant,S.track_t)
    @test _whole_sky_medoid(chains,params,data,ps,S.track_t) != expected
    @test medoid.draw_idx == expected
    @test medoid.draw_idx <= 140
    @test hasproperty(medoid,:mode)
    if hasproperty(medoid,:mode)
        @test medoid.mode["n_modes"] == 2
        @test medoid.mode["fraction_used"] == 140/240
    end
    # Match the actual rendered curve; a medoid recomputed on another grid
    # can differ even within the same mode.
    scores = map(S.draw_idx) do i
        draw = Nereus._theta_from_chain_row(chains,params,i)
        orb,ms = Nereus._planet_orbit(draw,1,astrom_M_pri(draw),astrom_plx(draw),data.t_ref)
        sum(enumerate(S.track_t)) do (j,t)
            x,y = Nereus.star_reflex_offset(orb,t,ms)
            abs2(x-S.x_t[j])+abs2(y-S.y_t[j])
        end
    end
    curve_idx = S.draw_idx[argmin(scores)]
    @test minimum(scores) == 0
    @test curve_idx <= 140
    d = Nereus._theta_from_chain_row(chains,params,curve_idx)
    f = Nereus._epoch_astrometry_oc(d,data,1)
    np = Nereus._iad_normal_points(data.iad,f.oc,Nereus.IAD_NORMAL_POINT_GAP;
        psi_tol=0.02,σ=f.σ,theta=d)
    xy = [Nereus.star_reflex_offset(f.orb,t,f.M_sec) for t in S.np.t]
    r = (S.xn-first.(xy)).*S.np.ux+(S.yn-last.(xy)).*S.np.uy
    plotted_chi2 = sum(abs2,r./S.np.σ)
    best_chi2 = minimum(S.draw_idx) do i
        draw = Nereus._theta_from_chain_row(chains,params,i)
        sum(Nereus._epoch_astrometry_oc(draw,data,1).chi2)
    end
    @test plotted_chi2 <= 1.5best_chi2
    @test S.np.e ≈ np.e
    @test S.np.σ ≈ np.σ
    @test S.xm ≈ first.(xy)
    @test S.ym ≈ last.(xy)
    @test S.xn ≈ first.(xy) .+ np.e .* np.ux
    @test S.yn ≈ last.(xy) .+ np.e .* np.uy
    @test S.oc ≈ f.oc

    # Keep the original medoid exactly for one physical mode, including
    # a unimodal Omega cloud crossing the angular seam.
    target,chains = _sky_mode_fixture(;multimodal=false)
    times = collect(range(first(target.data.iad.t),last(target.data.iad.t);length=600))
    idx = collect(1:size(chains,1))
    ps = Nereus._sky_posterior(chains,target.params,target.data,idx,1,times;reflex=true)
    old = _whole_sky_medoid(chains,target.params,target.data,ps,times)
    new = Nereus._sky_medoid(chains,target.params,target.data,ps,1,times;reflex=true)
    @test new.draw_idx == old
end

@testset "sky modes separate inclination, circular node and period independently" begin
    target,base = _sky_mode_fixture()
    nm = String.(names(base))
    col(k) = findfirst(==(k),nm)
    times = collect(range(first(target.data.iad.t),last(target.data.iad.t);length=300))
    for axis in (:inclination,:node,:period)
        arr = copy(base.value.data)
        for i in 1:240
            # Reuse the dominant cloud's small angle scatter in both groups.
            j = mod1(i,140)
            axis != :inclination && (arr[i,col("inc_k1"),1] = arr[j,col("inc_k1"),1])
            axis != :node && (arr[i,col("Omega_k1"),1] = arr[j,col("Omega_k1"),1])
            axis == :period && i > 140 && (arr[i,col("a_k1"),1] = 5.)
        end
        chains = Chains(arr,Symbol.(nm))
        ps = Nereus._sky_posterior(chains,target.params,target.data,collect(1:240),1,times;reflex=true)
        m = Nereus._sky_medoid(chains,target.params,target.data,ps,1,times;reflex=true)
        @test m.draw_idx <= 140
        @test hasproperty(m,:mode)
        if hasproperty(m,:mode)
            @test m.mode["n_modes"] == 2
            @test m.mode["fraction_used"] == 140/240
        end
    end
end

@testset "sky mode selection precedes fan thinning" begin
    target,chains = _sky_mode_fixture()
    times = collect(range(first(target.data.iad.t),last(target.data.iad.t);length=300))
    pool = collect(1:240)
    for retained in ([1,2,3,141,142,143,144],collect(141:147))
        ps = Nereus._sky_posterior(chains,target.params,target.data,retained,1,times;reflex=true)
        m = Nereus._sky_medoid(chains,target.params,target.data,ps,1,times,pool;reflex=true)
        @test m.draw_idx <= 140
        @test m.mode["fraction_used"] == 140/240
    end
end

@testset "sky dominant mode counts joint memberships" begin
    target,base = _sky_mode_fixture()
    nm = String.(names(base))
    col(k) = findfirst(==(k),nm)
    arr = copy(base.value.data)
    # 100 at (45°,0°), 80 at (75°,166°), 60 at (75°,0°).
    # The marginal winners (75°,0°) are the smallest joint population.
    for i in 1:240
        j = mod1(i,100)
        arr[i,col("inc_k1"),1] = arr[j,col("inc_k1"),1] + (i > 100 ? deg2rad(30.) : 0.)
        arr[i,col("Omega_k1"),1] = mod(arr[j,col("Omega_k1"),1] + (100 < i <= 180 ? 2.9 : 0.),2π)
    end
    chains = Chains(arr,Symbol.(nm))
    mode = @test_logs (:info,r"Sky orbit K1: dominant mode.*41.7% of panel draws") Nereus._sky_orbit_mode(
        chains,target.params,collect(1:240),1)
    @test mode.idx == collect(1:100)
    @test mode.info["n_modes"] == 3
    @test mode.info["fraction_used"] == 100/240
end
