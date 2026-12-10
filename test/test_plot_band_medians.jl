using Nereus, Test, Random, Statistics, MCMCChains

# High-e posterior with no RVs within 0.06 cycles of periastron. Correlated
# offsets, trends and a second planet distinguish per-draw subtraction from
# evaluating one median-parameter model or subtracting medians term by term.
function _band_median_fixture(; nd=81)
    rng = MersenneTwister(205577)
    tp, P, e, w = 2_457_000.0, 2378.0, 0.9, 1.6
    trv = tp .+ P .* vcat(range(-0.45,-0.06; length=12),range(0.06,0.45; length=12))
    tph = tp_to_tc(tp,P,e,w) .+ collect(range(-0.5,0.5; length=81))
    ta = collect(range(2_456_800.0,2_459_600.0; length=48))
    psi = 2π .* mod.((1:48) .* 0.618034,1)
    iad = IADData(t=ta,abscissa=zeros(48),abscissa_err=fill(0.08,48),psi=psi,
        parallax_factor=sin.(ta ./ 58),pm_factor=(ta .- 2_457_388.5) ./ 365.25,
        inst=ones(Int,48),ref_params=[ntuple(_->0.0,5)],abscissa_kind=[:absolute])
    tg = collect(range(2_456_800.0,2_458_000.0; length=64))
    gost = GOSTData(t=tg,psi=2π .* mod.((1:64) .* 0.618034,1),parallax_factor=sin.(tg ./ 58))
    hg = HGCAData(epochs=mjd_epochs((1991.25,2004.0,2016.0)),pmra=(0.,0.,0.),pmdec=(0.,0.,0.),
        sigma_pmra=(0.5,0.02,0.05),sigma_pmdec=(0.5,0.02,0.05),plx=20.,plx_err=0.05,hip_id=1)
    rel = RelAstromData(t=ta[1:8:end],ra_off=zeros(6),dec_off=zeros(6),
                        ra_err=fill(0.1,6),dec_err=fill(0.1,6))
    data = Data(t_rv=trv,rv=zeros(24),rv_err=fill(3.,24),rv_inst=ones(Int,24),
        t_phot=tph,flux=ones(81),flux_err=fill(1e-3,81),phot_inst=ones(Int,81),
        exposure_times=fill(0.001,81),iad=iad,gost=gost,hgca=hg,relastrom=rel)
    params = Params(parametrization=ParametrizationConfig(time=:Tp,density=:rho_star),
        max_kplanet=2,planet_modes=[RVPMAS,RVPM],instruments=InstrumentConfig(rv=["RV"],pm=["PM"]),
        data=data,M_s=1.0,R_s=1.0,stability=:none,trend_order=1,phot_trend_order=1)
    theta = Theta{Float64}(params)
    vals = Dict("P_k1"=>P,"K_k1"=>300.,"Tp_k1"=>tp,
        "sesinw_k1"=>sqrt(e)*sin(w),"secosw_k1"=>sqrt(e)*cos(w),"Omega_k1"=>2.,
        "b_k1"=>0.3,"rr_k1"=>0.1,"P_k2"=>53.,"K_k2"=>25.,"Tp_k2"=>tp-8.,
        "sesinw_k2"=>0.2,"secosw_k2"=>0.1,"b_k2"=>0.4,"rr_k2"=>0.05,
        "rho_s"=>1.,"plx"=>20.,"gamma_RV"=>10.,"sigma_RV"=>1.,"dvdt"=>0.01,
        "offset_PM"=>0.002,"jitter_PM"=>1e-4,"q1_PM"=>0.4,"q2_PM"=>0.3,"phot_c1_PM"=>0.003)
    nm = params.layout.unfrozen_names
    for (k,v) in vals
        k in nm && set_param!(theta,k,v)
    end
    data.rv .= rv_predictions(theta,data)[1] .+ 0.5 .* randn(rng,24)
    data.flux .= Nereus.phot_predictions(theta,data)[1]
    arr = zeros(nd,length(nm)+1,1)
    for i in 1:nd
        draw = Theta{Float64}(params,copy(theta.values))
        z = randn(rng,4)
        ed,wd = clamp(e+0.02z[1],0.8,0.97),w+0.15z[2]
        changes = Dict("sesinw_k1"=>sqrt(ed)*sin(wd),"secosw_k1"=>sqrt(ed)*cos(wd),
            "K_k1"=>300*(1+0.05z[1]),"Tp_k1"=>tp+2z[3],"P_k1"=>P*(1+0.002z[4]),
            "gamma_RV"=>10+8z[1],"dvdt"=>0.01+0.003z[2],"K_k2"=>25+4z[2],
            "Tp_k2"=>tp-8+z[1],"offset_PM"=>0.002+0.001z[3],"phot_c1_PM"=>0.003+0.001z[2])
        for (k,v) in changes
            k in nm && set_param!(draw,k,v)
        end
        arr[i,1:end-1,1] = [Nereus.get_param(draw,k) for k in nm]
        arr[i,end,1] = -0.001i
    end
    return params,data,Chains(arr,vcat(Symbol.(nm),:lp))
end

_median_rows(rows) = vec(median(reduce(vcat,permutedims.(rows)); dims=1))
_inside_band(ci,line=ci.median) = all(ci.lo3 .<= line .<= ci.hi3)

@testset "all high-e plotting summaries use their band's draws" begin
    params,data,chains = _band_median_fixture()
    idx = collect(1:size(chains,1))
    ref,pool = Nereus._fold_reference(chains,params,1; credmass=1.0)
    grid = collect(range(minimum(data.t_rv),maximum(data.t_rv); length=1001))
    rv = Nereus._rv_timeseries_summary(chains,params,data,idx,grid,[1,2]; show_activity=false)
    for key in (:curve,:total,:planet1,:planet2,:trend)
        @test _inside_band(rv.bands[key])
    end
    @test rv.bands.residuals.median ≈ data.rv .- _median_rows([
        rv_predictions(Nereus._theta_from_chain_row(chains,params,i),data)[1] for i in rv.draw_idx])
    tsfig = plot_rv_timeseries(chains,params,data; show_activity=false)
    tsax = first(c for c in tsfig.content if c isa Nereus.Axis)
    tsline = only(p for p in tsax.scene.plots if p isa Nereus.Makie.Lines)
    tsgrid = collect(range(extrema(data.t_rv)...; length=4000))
    ts = Nereus._rv_timeseries_summary(chains,params,data,idx,tsgrid,[1,2]; show_activity=false)
    tsy = last.(Tuple.(tsline[1][]))
    @test tsy ≈ ts.bands.curve.median
    @test all(ts.bands.curve.lo3 .- 1e-4 .<= tsy .<= ts.bands.curve.hi3 .+ 1e-4)
    fb = Nereus._fold_band(chains,params,data,ref,1,pool,Nereus._rv_fold_phase_grid(ref,1);
                           n_draws=length(idx),refine=true)
    @test _inside_band(fb.band,fb.line)
    full,folded = Vector{Float64}[],Vector{Float64}[]
    for i in fb.draw_idx
        draw = Nereus._theta_from_chain_row(chains,params,i)
        pred = rv_predictions(draw,data)[1]
        signal = Nereus.compute_rv_model_planet(draw,data,data.t_rv,1)
        push!(full,pred); push!(folded,data.rv .- pred .+ signal)
    end
    @test fb.residuals ≈ data.rv .- _median_rows(full)
    # A plotted point is the line at its phase plus its residual (one statistic),
    # not the median of the draws' corrected points.
    @test fb.folded ≈ fb.line_data .+ fb.residuals
    @test fb.line_data ≈ Nereus._fold_registered_rv_band([Nereus._rv_planet_elements(
        Nereus._theta_from_chain_row(chains,params,i),data,1) for i in fb.draw_idx],
        fb.t0 .+ Nereus.phase_fold(data.t_rv,fb.P,fb.t0) .* fb.P,
        Nereus._fold_periastron(ref,data,1,fb.t0)).median
    @test maximum(abs,fb.residuals .- (data.rv .- rv_predictions(ref,data)[1])) > 0.01

    mask = trues(length(data.t_phot))
    ph = collect(range(-0.001,0.001; length=1001))
    t0 = Nereus._planet_Tc(ref,data,1)
    phot = Nereus._transit_posterior(chains,params,data,t0 .+ ph .* planet_P(ref,1),1;
        pool=idx,planet=1,fold_phase=ph,fold_reference=ref,fold_t0=t0,trend=false,
        exposure=0.001,n_draws=length(idx),data_mask=mask)
    @test _inside_band(phot.bands.curve)
    pfull,pfold = Vector{Float64}[],Vector{Float64}[]
    for i in phot.draw_idx
        draw = Nereus._theta_from_chain_row(chains,params,i)
        m = Nereus.compute_transit_model_on_grid(draw,data,data.t_phot,1; exposure=data.exposure_times)
        signal = Nereus.compute_transit_model_on_grid(draw,data,data.t_phot,1;
            planet=1,trend=false,exposure=data.exposure_times) .- Nereus.pm_offset(draw,1)
        push!(pfull,m); push!(pfold,data.flux .- m .+ signal)
    end
    @test phot.bands.residuals.median ≈ data.flux .- _median_rows(pfull) atol=1e-14
    @test phot.bands.folded.median ≈ _median_rows(pfold)
    # The transit fold's points: its line at each cadence's phase plus the O − C;
    # inside the grid, `line_data` is the drawn line there.
    phd = Nereus.phase_fold(data.t_phot,planet_P(ref,1),t0)
    inn = findall(x -> -0.001 < x < 0.001, phd)
    @test !isempty(inn)
    lin(x) = (k = clamp(searchsortedlast(ph,x),1,length(ph)-1); a = (x-ph[k])/(ph[k+1]-ph[k]);
              (1-a)*phot.bands.curve.median[k] + a*phot.bands.curve.median[k+1])
    @test maximum(abs, phot.bands.line_data.median[inn] .- lin.(phd[inn])) < 2e-5

    scene = Nereus._astrometry_model_scene(chains,params,data,1)
    @test any(scene.draw_idx) do i
        draw = Nereus._theta_from_chain_row(chains,params,i)
        orb,Ms = Nereus._planet_orbit(draw,1,astrom_M_pri(draw),astrom_plx(draw),data.t_ref)
        xy = [Nereus.star_reflex_offset(orb,t,Ms) for t in scene.track_t]
        scene.x_t == first.(xy) && scene.y_t == last.(xy)
    end
    # Sky data and O-C use the curve's physical draw and nuisance solution.
    @test scene.oc ≈ Nereus._epoch_astrometry_oc(
        Nereus._theta_from_chain_row(chains,params,scene.sky_draw_idx),data,1).oc
    sky = Nereus._sky_posterior(chains,params,data,idx,1,grid; reflex=true)
    @test _inside_band(sky.bands.x) && _inside_band(sky.bands.y)
    rel = Nereus._relastrom_posterior(chains,params,data,idx,1,grid)
    @test _inside_band(rel.bands.sep) && _inside_band(rel.bands.pa)
    pm = Nereus._pm_anomaly_summary(chains,params,data,idx,grid,NamedTuple[])
    @test _inside_band(pm.bands.ra) && _inside_band(pm.bands.dec)
    @test pm.bands.hg_res_ra.median ≈ _median_rows([
        Nereus._pm_catalogue_values(Nereus._theta_from_chain_row(chains,params,i),data).hg_res_ra for i in pm.draw_idx])

    # These functions use exactly the shared scene above, including the
    # combined figure's RV fold and the epoch figure's phase residuals.
    for plotter in (plot_astrometry_model,plot_epoch_astrometry_orbit,plot_rv_phasefold_astrom_sky)
        fig = plotter(chains,params,data)
        @test any(c -> c isa Nereus.Axis,fig.content)
    end
    fig = plot_pm_anomaly(chains,params,data; n_draws=length(idx))
    Mk = Nereus.Makie
    for ax in filter(c -> c isa Nereus.Axis,fig.content)
        band = only(p for p in ax.scene.plots if p isa Mk.Band)
        line = only(p for p in ax.scene.plots if p isa Mk.Lines)
        y = last.(Tuple.(line[1][]))
        @test all(last.(Tuple.(band[1][])) .- 1e-5 .<= y .<= last.(Tuple.(band[2][])) .+ 1e-5)
    end
end

@testset "activity envelope uses a median and rejects failed draws globally" begin
    samples = [0. 1. 2. 1000.; 0. 1. 2. NaN]
    ci = Nereus._bands123(samples)
    @test ci.median == [1.,1.]
    @test _inside_band(ci)
    @test ci.hi3[1] == ci.hi3[2]
end

@testset "sky PA keeps one angular branch for curves, fans and data" begin
    params,data,source = _band_median_fixture(; nd=3)
    names_ = String.(names(source))
    column(k) = findfirst(==(k),names_)
    times = data.relastrom.t
    span = maximum(times)-minimum(times)
    grid = collect(range(minimum(times)-0.1span,maximum(times)+0.1span; length=600))
    for initial_pa in (300.0,0.0)
        arr = repeat(source.value.data[1:1,:,:],3,1,1)
        function pa_at(omega)
            arr[1,column("Omega_k1"),1] = omega
            draw = Nereus._theta_from_chain_row(Chains(arr,Symbol.(names_)),params,1)
            orb,_ = Nereus._planet_orbit(draw,1,astrom_M_pri(draw),astrom_plx(draw),data.t_ref)
            return last(Nereus._sep_pa_from_offset(Nereus.relastrom_offset(orb,first(grid))...))
        end
        a0,a1 = pa_at(0.0),pa_at(0.01)
        slope = (mod(a1-a0+180,360)-180)/0.01
        omega = mod((initial_pa-a0)/slope,2π)
        for i in 1:3
            arr[i,column("Omega_k1"),1] = omega+deg2rad(i==1 ? -1.0 : 1.0)
            arr[i,column("lp"),1] = -0.001i
        end
        # A failed orbit must not poison the circular anchor or change the
        # valid draw set from point to point.
        arr[3,column("Tp_k1"),1] = NaN
        chains = Chains(arr,Symbol.(names_))
        ps = Nereus._relastrom_posterior(chains,params,data,[1,2,3],1,grid)
        @test ps.draw_idx == [1,2]
        @test abs(mod(ps.bands.pa.median[1]-initial_pa+180,360)-180) < 1e-8
        @test _inside_band(ps.bands.pa)
        draw = Nereus._theta_from_chain_row(chains,params,1)
        orb,_ = Nereus._planet_orbit(draw,1,astrom_M_pri(draw),astrom_plx(draw),data.t_ref)
        points = [Nereus.relastrom_offset(orb,t) for t in times]
        data.relastrom.ra_off .= first.(points)
        data.relastrom.dec_off .= last.(points)
        fig = plot_relastrom_timeseries(chains,params,data; n_draws=3)
        ax = last(filter(c -> c isa Nereus.Axis,fig.content))
        Mk = Nereus.Makie
        line = last(p for p in ax.scene.plots if p isa Mk.Lines)
        scatter = only(p for p in ax.scene.plots if p isa Mk.Scatter)
        x,y = first.(Tuple.(line[1][])),last.(Tuple.(line[1][]))
        for point in scatter[1][]
            j = clamp(searchsortedlast(x,point[1]),1,length(x)-1)
            a = (point[1]-x[j])/(x[j+1]-x[j])
            @test abs(point[2]-((1-a)*y[j]+a*y[j+1])) < 3.0
        end
    end
end
