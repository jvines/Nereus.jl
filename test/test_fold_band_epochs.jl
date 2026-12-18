using Nereus, Test, MCMCChains, Random, Statistics

# One reference and one displaced posterior draw, represented with every time
# anchor. The median reproduces the registered draw; the envelopes include the
# unchanged reference, even for this deliberately unrepresentative one-draw pool.
# Independent oracle: select the reference periastron nearest the cycle centre,
# and the draw's periastron nearest that event. Only a translation, no P scaling.
function _independent_peri_shift(draw, ref, data, k, centre)
    pr, pd = planet_P(ref,k), planet_P(draw,k)
    tr, td = Nereus._planet_Tp(ref,data,k), Nereus._planet_Tp(draw,data,k)
    tr += round((centre-tr)/pr)*pr
    td += round((tr-td)/pd)*pd
    return td-tr
end

function _epoch_band_fixture(kind)
    t = collect(range(100.0, 120.0; length = 41))
    data = Data(; t_rv = t, rv = zeros(length(t)), rv_err = ones(length(t)),
                  rv_inst = ones(Int, length(t)), t_phot = t, flux = ones(length(t)),
                  flux_err = fill(1e-3, length(t)), phot_inst = ones(Int, length(t)))
    params = Params(; parametrization = ParametrizationConfig(time = kind, density = :rho_star),
                      max_kplanet = 1, planet_modes = [RVPM],
                      instruments = InstrumentConfig(rv = ["RV"], pm = ["PM"]),
                      data = data, M_s = 1.0, R_s = 1.0)
    nm = params.layout.unfrozen_names
    arr = zeros(2, length(nm) + 1, 1)
    for i in 1:2
        P, Tp, e, w = i == 1 ? (10.0, 110.0, 0.9, 1.6) : (10.1, 110.02, 0.9, 1.9)
        Tc = tp_to_tc(Tp, P, e, w)
        ta = kind === :Tp ? Tp : kind === :Tc ? Tc :
             kind === :phic ? tc_to_phic(Tc, P, params.config.parametrization.t_ref_c) :
             tp_to_mo(Tp, P, data.t_ref)
        vals = Dict("P_k1" => P, "K_k1" => 300.0, "$(kind)_k1" => ta,
                    "sesinw_k1" => sqrt(e) * sin(w), "secosw_k1" => sqrt(e) * cos(w),
                    "b_k1" => 0.3, "rr_k1" => 0.1,
                    "gamma_RV" => 0.0, "sigma_RV" => 1.0,
                    "offset_PM" => 0.0, "jitter_PM" => 1e-4, "q1_PM" => 0.4, "q2_PM" => 0.3)
        theta = Theta{Float64}(params)
        for (k, v) in vals
            k in nm && set_param!(theta, k, v)
        end
        arr[i, 1:end-1, 1] = [Nereus.get_param(theta, x) for x in nm]
        arr[i, end, 1] = -i
    end
    chains = Chains(arr, vcat(Symbol.(nm), :lp))
    return params, data, chains
end

@testset "fold bands of one draw for every time anchor" begin
    for kind in (:Tp, :Tc, :phic, :Mo)
        @testset "$kind" begin
            params, data, chains = _epoch_band_fixture(kind)
            ref = Nereus._theta_from_chain_row(chains, params, 1)
            draw = Nereus._theta_from_chain_row(chains, params, 2)
            ph = collect(range(-0.02, 0.02; length = 301))
            # A one-draw pool is its own line: phase zero is that draw's
            # conjunction nearest the data, whatever its time anchor.
            P = planet_P(draw, 1)
            t0 = Nereus._fold_epoch(draw, data, 1)
            expected = Nereus.compute_rv_model_planet(draw, data, t0 .+ ph .* P, 1)
            fb = Nereus._fold_band(chains, params, data, ref, 1, [2], ph; n_draws = 1)
            @test fb.line_draw == 2 && fb.t0 == t0 && fb.P == P
            @test maximum(abs, fb.line .- expected) < 0.003
            @test maximum(abs, fb.band.median .- expected) < 0.003
            # compute_ci_bands and the transit fold keep the reference's frame,
            # each draw registered at the reference periastron.
            P = planet_P(ref, 1)
            t0 = Nereus._fold_epoch(ref, data, 1)
            t = t0 .+ ph .* P
            delta = _independent_peri_shift(draw, ref, data, 1, t0)
            expected = Nereus.compute_rv_model_planet(draw, data, t .+ delta, 1)
            # A one-draw posterior has zero-width quantiles, even when the
            # independently chosen reference line lies elsewhere.
            for edge in (:lo1, :hi1, :lo2, :hi2, :lo3, :hi3)
                @test getfield(fb.band, edge) == fb.band.median
            end
            for chunk in (7, length(ph))
                ci = Nereus.compute_ci_bands(chains, params, data, t; planet = 1,
                        pool = [2], n_draws = 1, fold_phase = ph, fold_t0 = t0, fold_reference = ref, grid_chunk = chunk)
                @test maximum(abs, ci.median .- expected) < 0.003
                @test all(getfield(ci, edge) == ci.median for edge in (:lo1, :hi1, :lo2, :hi2, :lo3, :hi3))
            end
            # Omitting fold_t0 must infer this JD cycle, rather than epoch 0.
            inferred = Nereus.compute_ci_bands(chains,params,data,t; planet=1,
                pool=[2],n_draws=1,fold_phase=ph,fold_reference=ref)
            @test maximum(abs,inferred.median .- expected) < 0.003
            # The transit fold's epochs follow its actual data-fold convention.
            ta = planet_time_anchor(ref, 1)
            t0p = kind === :Tp || kind === :Tc ? ta : kind === :phic ?
                  phic_to_tc(ta, P, params.config.parametrization.t_ref_c) : data.t_ref
            tp = t0p .+ ph .* P
            delta = _independent_peri_shift(draw, ref, data, 1, t0p)
            expected_phot = Nereus.compute_transit_model_on_grid(draw, data, tp .+ delta, 1;
                                planet = 1, trend = false, exposure = 0.001)
            ci = Nereus.compute_transit_ci_bands(chains, params, data, tp, 1;
                    planet = 1, pool = [2], n_draws = 1, fold_phase = ph, fold_reference = ref,
                    trend = false, exposure = 0.001)
            @test minimum(expected_phot) < 0.999
            @test ci.median ≈ expected_phot
            @test all(getfield(ci, edge) == ci.median for edge in (:lo1, :hi1, :lo2, :hi2, :lo3, :hi3))
            # A cropped/asymmetric view must not choose a different cycle.
            cropped = Nereus.compute_transit_ci_bands(chains,params,data,tp[201:end],1;
                planet=1,pool=[2],n_draws=1,fold_phase=ph[201:end],fold_reference=ref,
                trend=false,exposure=0.001)
            @test cropped.median ≈ ci.median[201:end]
        end
    end
end

@testset "low-e omega gauge does not broaden a constrained conjunction" begin
    params,data,chains = _epoch_band_fixture(:Tc)
    arr = copy(chains.value.data)
    nm = String.(names(chains))
    for (i,w) in enumerate((-π/2,π/2))
        for (name,value) in (("P_k1",10.),("Tc_k1",110.),
                             ("sesinw_k1",sqrt(1e-8)*sin(w)),
                             ("secosw_k1",sqrt(1e-8)*cos(w)))
            arr[i,findfirst(==(name),nm),1] = value
        end
    end
    chains = Chains(arr,names(chains))
    ref = Nereus._theta_from_chain_row(chains,params,1)
    ph = collect(range(-0.5,0.5; length=1000))
    fb = Nereus._fold_band(chains,params,data,ref,1,[1,2],ph;n_draws=2,refine=true)
    @test maximum(fb.band.hi1 .- fb.band.lo1) < 0.01
    @test maximum(abs,fb.band.median .- fb.line) < 0.003
end

@testset "cropping an apastron-centred transit fold preserves registration" begin
    params,data,chains = _epoch_band_fixture(:Tc)
    arr = copy(chains.value.data)
    nm = String.(names(chains))
    for i in 1:2
        pd = i == 1 ? 10.0 : 10.1
        tc = tp_to_tc(i == 1 ? 110.0 : 110.02,pd,0.9,-π/2)
        for (name,value) in (("Tc_k1",tc),("sesinw_k1",-sqrt(0.9)),("secosw_k1",0.0))
            arr[i,findfirst(==(name),nm),1] = value
        end
    end
    chains = Chains(arr,names(chains))
    ref = Nereus._theta_from_chain_row(chains,params,1)
    ph = collect(range(-0.02,0.02; length=301))
    t0 = Nereus._planet_Tc(ref,data,1)
    t = t0 .+ ph.*planet_P(ref,1)
    ci = Nereus.compute_transit_ci_bands(chains,params,data,t,1;
        planet=1,pool=[2],n_draws=1,fold_phase=ph,fold_reference=ref,trend=false)
    cropped = Nereus.compute_transit_ci_bands(chains,params,data,t[151:end],1;
        planet=1,pool=[2],n_draws=1,fold_phase=ph[151:end],fold_reference=ref,trend=false)
    @test minimum(ci.median) < 0.999
    @test cropped == NamedTuple{propertynames(ci)}(Tuple(getfield(ci,k)[151:end] for k in propertynames(ci)))
end

@testset "high-e: one draw is exactly its own band" begin
    params, data, chains = _epoch_band_fixture(:Tp)
    data.t_rv .= 110 .+ 10 .* vcat(range(-0.45,-0.06; length=20),range(0.06,0.45; length=21))
    ref = Nereus._theta_from_chain_row(chains, params, 1)
    ph = Nereus._rv_fold_phase_grid(ref, 1)
    fb = Nereus._fold_band(chains, params, data, ref, 1, [2], ph; n_draws=1, refine=true)
    @test fb.line == fb.band.median
    @test all(fb.band.lo3 .<= fb.line .<= fb.band.hi3)
end

@testset "period mode is selected before thinning and stays fixed over the grid" begin
    params, data, base = _epoch_band_fixture(:Tp)
    nm = String.(names(base))
    arr = repeat(base.value.data[1:1, :, :], 240, 1, 1)
    rng = Random.MersenneTwister(205577)
    for i in 1:240
        p = (i <= 80 ? 2378.0 : 3830.0) * (1 + 0.002randn(rng))
        for (name, value) in (("P_k1", p), ("Tp_k1", 110.0),
                               ("K_k1", 300 * (1 + 0.05randn(rng))), ("lp", -0.001i))
            arr[i, findfirst(==(name), nm), 1] = value
        end
    end
    chains = Chains(arr, Symbol.(nm))
    ref = Nereus._theta_from_chain_row(chains, params, 180)
    fb = Nereus._fold_band(chains, params, data, ref, 1, collect(1:240),
        Nereus._rv_fold_phase_grid(ref, 1); n_draws=20, refine=true)
    @test fb.mode["multimodal"]
    @test all(planet_P(Nereus._theta_from_chain_row(chains, params, i), 1) > 3100 for i in fb.draw_idx)
    # The line is a draw of the dominant mode too.
    @test fb.line_draw in fb.draw_idx && fb.P > 3100
    outer = collect(81:240)
    phot = Nereus.compute_transit_ci_bands(chains,params,data,fb.t,1; planet=1,
        pool=collect(1:240),n_draws=20,fold_phase=fb.ph,fold_t0=fb.t0,fold_reference=ref,trend=false)
    phot_outer = Nereus.compute_transit_ci_bands(chains,params,data,fb.t,1; planet=1,
        pool=outer,n_draws=20,fold_phase=fb.ph,fold_t0=fb.t0,fold_reference=ref,trend=false)
    @test phot == phot_outer
    width = maximum(fb.band.hi3 .- fb.band.lo3)
    for edge in (:median, :lo1, :hi1, :lo2, :hi2, :lo3, :hi3)
        @test maximum(abs, diff(getfield(fb.band, edge))) < 0.1width
    end
end

@testset "high-e plotted RV line and residuals are the band's medians" begin
    params, data, chains = _epoch_band_fixture(:Tp)
    ref, pool = Nereus._fold_reference(chains, params, 1; credmass=1.0)
    fb = Nereus._fold_band(chains, params, data, ref, 1, pool,
        Nereus._rv_fold_phase_grid(ref, 1); n_draws=2, refine=true)
    fig = plot_rv_phasefold(chains, params, data; n_draws=2, credmass=1.0, subtract_gp=false)
    axes = filter(c -> c isa Nereus.Axis, fig.content)
    Mk = Nereus.CairoMakie.Makie
    line = only(p for p in axes[1].scene.plots if p isa Mk.Lines)
    @test last.(Tuple.(line[1][])) ≈ fb.line
    wide = first(p for p in axes[1].scene.plots if p isa Mk.Band)
    yline = last.(Tuple.(line[1][]))
    lo3, hi3 = last.(Tuple.(wide[1][])), last.(Tuple.(wide[2][]))
    # With two draws the 0.13/99.87 % quantiles sit 0.13 % of the spread inside
    # the extremes, one of which is the line.
    tol = 0.002 .* (hi3 .- lo3) .+ 1e-4
    @test all(lo3 .- tol .<= yline .<= hi3 .+ tol)
    # The residuals are the data minus the draws' median full model.
    models = reduce(vcat, [rv_predictions(Nereus._theta_from_chain_row(chains, params, i), data)[1]' for i in fb.draw_idx])
    expected = data.rv .- vec(median(models; dims=1))
    scatter = only(p for p in axes[2].scene.plots if p isa Mk.Scatter)
    @test last.(Tuple.(scatter[1][])) ≈ expected atol=1e-4
end
