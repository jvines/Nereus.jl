using Nereus, Test, MCMCChains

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

@testset "fold bands register periastron for every time anchor" begin
    for kind in (:Tp, :Tc, :phic, :Mo)
        @testset "$kind" begin
            params, data, chains = _epoch_band_fixture(kind)
            ref = Nereus._theta_from_chain_row(chains, params, 1)
            draw = Nereus._theta_from_chain_row(chains, params, 2)
            ph = collect(range(-0.02, 0.02; length = 301))
            P = planet_P(ref, 1)
            # RV phase zero is the reference conjunction, nearest the data.
            t0 = Nereus._fold_epoch(ref, data, 1)
            t = t0 .+ ph .* P
            delta = _independent_peri_shift(draw, ref, data, 1, t0)
            expected = Nereus.compute_rv_model_planet(draw, data, t .+ delta, 1)
            fb = Nereus._fold_band(chains, params, data, ref, 1, [2], ph; n_draws = 1)
            @test maximum(abs, fb.band.median .- expected) < 0.003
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
