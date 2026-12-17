# Transit time-series panels (`plot_pm_timeseries`). Source: WJ-NGTS appendix
# figures of TIC 275647095 (TESS S37) and TOI-4680 (TESS S5), 2026-12-16:
#   * the flux axis stopped at 0.990 on a ~1% transit: the in-transit cadences
#     and the model's floor fell off the bottom;
#   * the model was drawn as 3-px dots at the cadences, so an 8-h transit in a
#     27-d sector was a few specks, and nothing marked where the transits are;
#   * panels showed the raw instrument key.
using Test
using Nereus
using MCMCChains
using Random
using Statistics: quantile
using CairoMakie
const NT = Nereus

function _ts_fixture(; P = 2.83, Tc = 1.0, noise = 2e-3)
    t = collect(0.0:0.004:27.0)
    t = t[.!(13.0 .< t .< 14.5)]                       # a mid-sector gap
    data = Data(; t_phot = t, flux = ones(length(t)), flux_err = fill(noise, length(t)),
                  phot_inst = fill(1, length(t)))
    params = Params(; parametrization = ParametrizationConfig(time = :Tc), max_kplanet = 1,
                      planet_modes = [PM_ONLY],
                      instruments = InstrumentConfig(pm = ["TESS_Sector_5_S5_QLP_biweight_masked_12.0h"]),
                      data = data, M_s = 1.0, R_s = 1.0, stability = :none)
    ins = only(params.config.instruments.pm_names)
    vals = Dict("P_k1" => P, "sesinw_k1" => 0.0, "secosw_k1" => 0.0, "Tc_k1" => Tc,
                "b_k1" => 0.3, "rr_k1" => 0.1, "offset_$ins" => 0.0, "jitter_$ins" => 1e-4,
                "q1_$ins" => 0.4, "q2_$ins" => 0.3, "rho_circ_k1" => 1.0, "eta_k1" => 0.0)
    theta = Theta{Float64}(params)
    nm = params.layout.unfrozen_names
    for (k, v) in vals
        k in nm && set_param!(theta, k, v)
    end
    for x in nm
        haskey(vals, x) || (vals[x] = NT.get_param(theta, x))
    end
    data.flux .= NT.phot_predictions(theta, data)[1] .+ noise .* randn(MersenneTwister(7), length(t))
    cols = vcat(Symbol.(nm), [:lp])
    arr = zeros(8, length(cols), 1)
    for i in 1:8
        arr[i, 1:length(nm), 1] = [vals[x] * (1 + 1e-7 * i) for x in nm]
        arr[i, end, 1] = -0.1 * i
    end
    chains = NT.with_density_columns(Chains(arr, cols), params)
    return params, data, theta, chains, ins
end

@testset "panel labels" begin
    @test NT._pm_label("TESS_S5_QLP", nothing) == "TESS_S5_QLP"
    @test NT._pm_label("TESS_S5_QLP", Dict("TESS_S5_QLP" => "TESS S5")) == "TESS S5"
    @test NT._pm_label("TESS_S5_QLP", Dict{String,Any}("other" => "x")) == "TESS_S5_QLP"
    @test NT._pm_label("TESS_S5_QLP", Dict(:TESS_S5_QLP => "TESS S5")) == "TESS S5"
    # reaches both plotters through the shared output.plot_kwargs
    kw = (; instrument_labels = Dict("a" => "b"), bf_cutoff = 10.0)
    @test haskey(NT._kw_for(plot_pm_timeseries, kw), :instrument_labels)
    @test haskey(NT._kw_for(plot_pm_phasefold, kw), :instrument_labels)
end

@testset "model line grid" begin
    t = vcat(collect(0.0:0.01:1.0), collect(3.0:0.01:4.0))
    ex = vcat(fill(0.001, 101), fill(0.002, 101))
    tg, eg, brk = NT._pm_model_grid(t, ex)
    @test issorted(tg) && first(tg) == 0.0 && last(tg) == 4.0
    @test length(brk) == 1 && tg[brk[1]] == 1.0 && tg[brk[1] + 1] == 3.0   # one gap
    @test maximum(diff(tg[1:brk[1]])) <= 0.005 + 1e-12                     # half a cadence
    @test all(eg[tg .<= 1.0] .== 0.001) && all(eg[tg .>= 3.0] .== 0.002)  # nearest cadence
    @test length(tg) <= 2 * length(t)
    xl, yl = NT._with_breaks(tg, tg, brk)
    @test count(isnan, xl) == 1 && isnan(yl[brk[1] + 1])
    # unsorted input, a single cadence, and the point budget
    tg2, _, _ = NT._pm_model_grid(reverse(t), reverse(ex))
    @test tg2 == tg
    @test NT._pm_model_grid([5.0], [0.0])[1] == [5.0]
    @test NT._pm_model_grid(t, 0.001)[2] == fill(0.001, length(tg))     # one exposure for all
    tg3, _, _ = NT._pm_model_grid(collect(0.0:0.001:100.0), zeros(100_001); max_points = 1000)
    @test length(tg3) <= 1001
end

@testset "in-transit cadences set the flux limits" begin
    # 1% transit sampled by few cadences among many out-of-transit ones: the
    # 2% quantile is near the baseline, so quantile limits cut the transit.
    rng = MersenneTwister(3)
    n = 20_000
    m_tr = ones(n); m_tr[1:150] .= 0.99
    flux = m_tr .+ 1e-3 .* randn(rng, n)
    in_tr = NT._pm_in_transit(m_tr)
    @test count(in_tr) == 150
    @test quantile(flux, 0.02) > 0.995                       # the old axis floor
    lo, hi = NT._pm_timeseries_ylims(flux, m_tr, in_tr)
    @test lo < minimum(flux[in_tr]) && lo < 0.99
    @test hi > quantile(flux, 0.98)
    # the out-of-transit outliers still do not set the limits
    flux[end] = 0.9
    lo2, _ = NT._pm_timeseries_ylims(flux, m_tr, in_tr)
    @test isapprox(lo2, lo; atol = 1e-4)
    # a strip on top for the transit marks
    _, hi3 = NT._pm_timeseries_ylims(flux, m_tr, in_tr; top_extra = 0.12)
    @test hi3 > hi
    @test !any(NT._pm_in_transit(ones(10)))
    @test NT._pm_timeseries_ylims(fill(NaN, 3), Float64[], falses(3)) === nothing
end

@testset "mid-transit epochs" begin
    params, data, theta, chains, ins = _ts_fixture(; P = 2.83, Tc = 1.0)
    ep = NT._transit_epochs(theta, data, 0.0, 27.0)
    @test length(ep) == 1 && ep[1][1] == 1
    @test ep[1][2] ≈ 1.0 .+ 2.83 .* (0:9)
    # each epoch sits at the model's minimum
    m = NT.compute_transit_model_on_grid(theta, data, ep[1][2], 1; trend = false)
    @test all(m .< 0.995)
    @test isempty(only(NT._transit_epochs(theta, data, 1.5, 3.5))[2])
    # a non-transiting geometry (b > 1 + rr) is not marked
    set_param!(theta, "b_k1", 1.5)
    @test isempty(NT._transit_epochs(theta, data, 0.0, 27.0))
end

@testset "time-series panel renders with line, marks and labels" begin
    params, data, theta, chains, ins = _ts_fixture()
    out = mktempdir()
    plot_pm_timeseries(chains, params, data; output = out,
                       instrument_labels = Dict(ins => "TESS S5"))
    @test isfile(joinpath(out, "models", "pm_timeseries_$ins.png"))
    @test plot_pm_phasefold(chains, params, data; planet = 1, output = out,
                            instrument_labels = Dict(ins => "TESS S5")) === nothing
    @test isfile(joinpath(out, "models", "Transit_phasefold_K1_$ins.png"))
end
