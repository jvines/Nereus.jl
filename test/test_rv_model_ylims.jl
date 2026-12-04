using Nereus, Test, MCMCChains
using CairoMakie: Axis

# Periastron is in the gap, where the e=0.6 orbit reaches -1.6K.
function eccentric_ylim_fixture(; binary=false, dense=false, trend=false, activity=false)
    t = dense ? vcat(collect(range(0, 300; length=30)),
                     collect(range(700, 1000; length=30))) :
                [0.0, 50, 100, 200, 250, 300, 700, 750, 800, 900, 950, 1000]
    n = length(t)
    inst = [!binary && i <= 2 ? 2 : 1 for i in 1:n]
    comp = binary ? [isodd(i) ? 1 : 2 for i in 1:n] : ones(Int, n)
    data = Data(; t_rv=t, rv=zeros(n), rv_err=fill(2.0, n), rv_inst=inst, rv_comp=comp,
                t_ref=500.0)
    params = Params(; parametrization=ParametrizationConfig(time=:Mo), max_kplanet=1,
                    planet_modes=[binary ? Nereus.BINARY_RV : RV_ONLY],
                    instruments=InstrumentConfig(rv=["HARPS", "Gaia"]), data=data, M_s=1.0,
                    trend_order=trend ? 1 : 0,
                    noise_models=activity ? NoiseModel[CeleriteRotation()] : NoiseModel[])
    vals = Dict("P_k1" => 1000.0, "Mo_k1" => 0.0, "sesinw_k1" => 0.0,
                "secosw_k1" => -sqrt(0.6), "gamma_HARPS" => 0.0, "gamma_Gaia" => 0.0,
                "sigma_HARPS" => 1.0, "sigma_Gaia" => 1.0)
    if binary
        vals["K_A_k1"] = 100.0; vals["K_B_k1"] = 150.0
    else
        vals["K_k1"] = 100.0
    end
    trend && (vals["dvdt"] = 0.3)
    activity && merge!(vals, Dict("gp_sigma" => 1e-3, "gp_period" => 18.0,
                                 "gp_Q0" => 1.3, "gp_dQ" => 1.8, "gp_f" => 0.35))
    theta = Theta{Float64}(params)
    for (name, value) in vals
        set_param!(theta, name, value)
    end
    data.rv .= rv_predictions(theta, data)[1] .+ [isodd(i) ? -1.0 : 1.0 for i in 1:n]
    binary || (data.rv[1:2] .+= 10_000.0)  # excluded Gaia points must not flatten the model
    nm = params.layout.unfrozen_names
    arr = zeros(40, length(nm) + 1, 1)
    for i in 1:40
        arr[i, 1:length(nm), 1] .= [vals[name] for name in nm]
        arr[i, end, 1] = -0.01 * i
    end
    # A poorly constrained posterior draw must not set the frame of a fold.
    arr[end, findfirst(==(binary ? "K_A_k1" : "K_k1"), nm), 1] *= 1000
    chains = Chains(arr, vcat(Symbol.(nm), [:lp]))
    return params, data, chains
end

@testset "robust activity view keeps raw outliers out of the model frame" begin
    params, data, chains = eccentric_ylim_fixture(; activity=true)
    data.rv[5] += 1000.0
    fig = plot_rv_timeseries(chains, params, data; robust_ylim=true)
    ax = first(filter(c -> c isa Axis, fig.content))
    @test any(p -> p isa Nereus.CairoMakie.Makie.Scatter && p.label[] == "raw RV",
              ax.scene.plots)
    lo, hi = ax.limits[][2]
    @test hi < data.rv[5]
    @test lo < -160.0 < 40.0 < hi
end

function test_model_frame(fig, err=2.0)
    ax, ax_r = filter(c -> c isa Axis, fig.content)
    lo, hi = ax.limits[][2]
    curves = filter(p -> p isa Nereus.CairoMakie.Makie.Lines, ax.scene.plots)
    @test !isempty(curves)
    for p in curves
        y = Float64[q[2] for q in p[1][]]
        @test lo < minimum(y) <= maximum(y) < hi
    end
    points = reduce(vcat, [Float64[q[2] for q in p[1][]] for p in ax.scene.plots
                          if p isa Nereus.CairoMakie.Makie.Scatter]; init=Float64[])
    framed = filter(y -> abs(y) < 5000, points)
    @test all(lo .< framed .- err) && all(framed .+ err .< hi)
    @test hi - lo < 2000  # neither excluded Gaia points nor posterior extremes
    # These residuals are +/-1; their existing padding stays unchanged.
    @test any(lims -> all(isapprox.(ax_r.limits[][2], lims)),
              ((-3.45, 3.45), (-1.4, 1.4), (-1.3, 1.3)))
end

@testset "eccentric RV model stays in frame (dense=$dense, robust=$robust)" for dense in (false, true), robust in (false, true)
    params, data, chains = eccentric_ylim_fixture(; dense)
    fig = plot_rv_timeseries(chains, params, data; robust_ylim=robust)
    ax = first(filter(c -> c isa Axis, fig.content))
    line = only(filter(p -> p isa Nereus.CairoMakie.Makie.Lines, ax.scene.plots))
    @test minimum(q[2] for q in line[1][]) < minimum(data.rv) - 100
    test_model_frame(fig)
    test_model_frame(Nereus.plot_rv_components(chains, params, data; robust_ylim=robust))
    test_model_frame(plot_rv_phasefold(chains, params, data; robust_ylim=robust, n_draws=40))
end

@testset "eccentric SB2 curves stay in frame (robust=$robust)" for robust in (false, true)
    params, data, chains = eccentric_ylim_fixture(; binary=true)
    test_model_frame(Nereus.plot_rv_sb2_timeseries(chains, params, data; robust_ylim=robust))
    test_model_frame(plot_rv_phasefold(chains, params, data; robust_ylim=robust))
end

@testset "component trend sets the frame when other curves are hidden" begin
    params, data, chains = eccentric_ylim_fixture(; trend=true)
    for robust in (false, true)
        test_model_frame(Nereus.plot_rv_components(chains, params, data;
                         robust_ylim=robust, show_keplerian=false, show_total=false))
    end
end
