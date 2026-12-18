# The y-limits of the RV plots are set WITHOUT the Gaia RVS epoch RVs.
#
# Gaia DR4 epoch RVs (errors ~150 m/s, scatter of hundreds of m/s) set the
# scale of every RV plot of a fit whose planet has K ~ 30 m/s and flattened its
# phase fold. By default the instrument Gaia does not set the limits;
# `ylim_instruments` picks the ones that do. A Gaia point outside the limits is
# outside the frame and no marker stands in for it.

using Nereus, Test, Random, MCMCChains
using CairoMakie: Axis

function _gaia_rv_fixture()
    rng = MersenneTwister(5)
    n = 36
    t = sort(900.0 .* rand(rng, n))
    inst_names = ["HARPS", "FEROS", "Gaia"]
    inst = [i <= 12 ? 3 : (isodd(i) ? 1 : 2) for i in 1:n]
    err = [i == 3 ? 150.0 : 2.0 for i in inst]
    data = Data(; t_rv = t, rv = zeros(n), rv_err = err, rv_inst = inst)
    params = Params(; parametrization = ParametrizationConfig(time = :Mo), max_kplanet = 1,
                    planet_modes = [RV_ONLY], instruments = InstrumentConfig(rv = inst_names),
                    data = data, M_s = 1.0)
    vals = Dict("P_k1" => 11.3, "K_k1" => 36.0, "sesinw_k1" => 0.05, "secosw_k1" => -0.02,
                "Mo_k1" => 0.7,
                "gamma_HARPS" => 0.0, "gamma_FEROS" => 0.0, "gamma_Gaia" => 0.0,
                "sigma_HARPS" => 0.5, "sigma_FEROS" => 0.5, "sigma_Gaia" => 0.5)
    theta = Theta{Float64}(params)
    for (k, v) in vals
        set_param!(theta, k, v)
    end
    model = rv_predictions(theta, data)[1]
    noise = [i == 3 ? 400.0 : 2.0 for i in inst] .* randn(rng, n)
    noise[1] = 900.0                                  # a Gaia point far out
    data.rv .= model .+ noise
    nm = params.layout.unfrozen_names
    cols = vcat(Symbol.(nm), [:lp])
    arr = zeros(40, length(cols), 1)
    for i in 1:40
        arr[i, 1:length(nm), 1] = [vals[x] * (1 + 1e-4 * randn(rng)) for x in nm]
        arr[i, end, 1] = -0.1 * i
    end
    return params, data, Chains(arr, cols), inst
end

_axes(fig) = filter(c -> c isa Axis, fig.content)
# markers sitting on the edge of the frame (the old off-scale markers; none are drawn now)
function _n_edge_markers(ax)
    lo, hi = ax.limits[][2]
    e = 0.025 * (hi - lo)
    ys = reduce(vcat, [Float64[pt[2] for pt in p[1][]] for p in ax.scene.plots
                       if p isa Nereus.CairoMakie.Makie.Scatter]; init = Float64[])
    return count(y -> isapprox(y, hi - e; atol = 1e-6 * (hi - lo)) ||
                      isapprox(y, lo + e; atol = 1e-6 * (hi - lo)), ys)
end

@testset "Gaia RVS does not set the RV y-limits" begin
    params, data, chains, inst = _gaia_rv_fixture()
    gaia = inst .== 3
    others = .!gaia

    @testset "_ylim_keep_inst" begin
        @test Nereus._ylim_keep_inst(inst, params) == others
        @test Nereus._ylim_keep_inst(inst, params; ylim_exclude = ["feros"]) == (inst .!= 2)
        @test Nereus._ylim_keep_inst(inst, params; ylim_instruments = "gaia") == gaia
        @test Nereus._ylim_keep_inst(inst, params; ylim_instruments = [1, 2]) == others
        # excluding everything leaves everything
        @test all(Nereus._ylim_keep_inst(inst, params; ylim_exclude = ["HARPS", "FEROS", "Gaia"]))
    end

    @testset "timeseries and phase fold" begin
        for mk in (() -> plot_rv_timeseries(chains, params, data),
                   () -> plot_rv_phasefold(chains, params, data; n_draws = 200))
            ax, ax_r = _axes(mk())
            lo, hi = ax.limits[][2]
            @test hi - lo < 400                       # Gaia (±900) is out of the frame
            @test _n_edge_markers(ax) == 0            # no edge markers stand in for it
        end
        # phase fold: a marker whose centre is off-frame is not drawn at all,
        # so none is left cut off at a panel edge; the limits are unchanged
        for ax in _axes(plot_rv_phasefold(chains, params, data; n_draws = 200))
            lo, hi = ax.limits[][2]
            ys = reduce(vcat, [Float64[pt[2] for pt in p[1][]] for p in ax.scene.plots
                               if p isa Nereus.CairoMakie.Makie.Scatter]; init = Float64[])
            @test all(y -> !isfinite(y) || lo <= y <= hi, ys)
            @test any(!isfinite, ys)                  # the far Gaia point was hidden
        end
        fig = plot_rv_timeseries(chains, params, data; ylim_instruments = ["Gaia"])
        ax = first(_axes(fig))
        lo, hi = ax.limits[][2]
        @test lo < minimum(data.rv[1]) + 1 && hi > maximum(data.rv[gaia]) - 1
        @test _n_edge_markers(ax) == 0
        # the same on request through the job's plot_kwargs
        kw = Dict{Symbol, Any}(:ylim_instruments => ["HARPS"])
        for f in (plot_rv_timeseries, plot_rv_phasefold)
            @test Nereus._kw_for(f, kw) == (; ylim_instruments = ["HARPS"])
        end
    end

    # Instruments named in `ylim_instruments` set the limits together, however
    # imprecise one is against another (Gaia at 150 m/s with FEROS at 2 m/s):
    # the 10x instrument cut only applies to the default choice. A student's
    # FEROS + PUCHEROS fold could not frame PUCHEROS any other way.
    @testset "named instruments set the limits together" begin
        @test Nereus._ylim_inst_factor(nothing) == 10
        @test Nereus._ylim_inst_factor(["FEROS", "Gaia"]) == Inf
        for (name, mk) in (("timeseries", kw -> plot_rv_timeseries(chains, params, data; kw...)),
                           ("phasefold", kw -> plot_rv_phasefold(chains, params, data; n_draws = 200, kw...)))
            @testset "$name" begin
                ax, ax_r = _axes(mk((; ylim_instruments = ["FEROS", "Gaia"])))
                lo, hi = ax.limits[][2]
                @test hi - lo > 1000                   # the Gaia scatter (±900) is framed
                rlo, rhi = ax_r.limits[][2]
                @test rhi - rlo > 1000                 # and so are the Gaia residuals
                # without naming them, ylim_exclude = [] still leaves Gaia out (10x)
                ax2, _ = _axes(mk((; ylim_exclude = String[])))
                lo2, hi2 = ax2.limits[][2]
                @test hi2 - lo2 < 400
            end
        end
    end
end
