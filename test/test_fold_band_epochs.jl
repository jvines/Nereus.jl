using Nereus, Test, MCMCChains

# One reference and one displaced posterior draw, represented with every time
# anchor. A one-draw band must reproduce that draw at the reference's epochs;
# re-centring on the draw's Tp/Tc would erase the timing uncertainty.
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

@testset "fold bands preserve physical epochs for every time anchor" begin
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
            expected = Nereus.compute_rv_model_planet(draw, data, t, 1)
            fb = Nereus._fold_band(chains, params, data, ref, 1, [2], ph; n_draws = 1)
            @test fb.band.median ≈ expected
            for chunk in (7, length(ph))
                ci = Nereus.compute_ci_bands(chains, params, data, t; planet = 1,
                        pool = [2], n_draws = 1, fold_phase = ph, fold_t0 = t0, grid_chunk = chunk)
                @test ci.median ≈ expected
                @test ci.lo1 == ci.hi1
            end
            # The transit fold's epochs follow its actual data-fold convention.
            ta = planet_time_anchor(ref, 1)
            t0p = kind === :Tp || kind === :Tc ? ta : kind === :phic ?
                  phic_to_tc(ta, P, params.config.parametrization.t_ref_c) : data.t_ref
            tp = t0p .+ ph .* P
            expected_phot = Nereus.compute_transit_model_on_grid(draw, data, tp, 1;
                                planet = 1, trend = false, exposure = 0.001)
            ci = Nereus.compute_transit_ci_bands(chains, params, data, tp, 1;
                    planet = 1, pool = [2], n_draws = 1, fold_phase = ph,
                    trend = false, exposure = 0.001)
            @test minimum(expected_phot) < 0.999
            @test ci.median ≈ expected_phot
            @test ci.lo1 == ci.hi1
        end
    end
end
