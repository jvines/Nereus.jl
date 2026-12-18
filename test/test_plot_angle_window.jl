using Test, Nereus, MCMCChains, Statistics, CairoMakie

@testset "plot angles share one whole-turn shift" begin
    params = Params(; max_kplanet=1, planet_modes=[RVAS],
        parametrization=ParametrizationConfig(time=:Mo, ew=:ew),
        instruments=InstrumentConfig(rv=["SIM"]))
    @test "Mo_k1" in keys(Nereus.circular_windows(params))
    @test Nereus._plot_angle_shift(Float64[]) == 0
    @test Nereus._plot_angle_shift([NaN, Inf, -Inf]) == 0
    @test Nereus._plot_angle_shift([360.0, 450, 540, 630]) == 360
    for (raw, expected) in (([-720.0, -710, -700], [0.0, 10, 20]),
                            ([-20.0, -10, 0], [340.0, 350, 360]),
                            ([710.0, 720, 730], [-10.0, 0, 10]))
        ch = Chains(reshape(deg2rad.(raw), :, 1), [:Mo_k1])
        @test vec(Nereus._sci_values(ch, "Mo_k1", params)) ≈ expected
    end
    for raw in (vcat(collect(200.0:559.0), fill(379.5, 640)),
                collect(range(200.0, 520.0; length=1000)))
        expected = raw .- 360
        μ = mod(atand(sum(sind, expected), sum(cosd, expected)), 360)
        isapprox(μ, 360; atol=1e-10) && (μ = 0.0)
        @test 0 <= μ < 360
        ch = Chains(hcat(deg2rad.(raw), collect(1.0:length(raw)),
                         -abs2.(expected ./ 100)), [:Mo_k1, :P_k1, :lp])
        original = copy(ch.value.data)
        @testset "degree registry: $name" for name in
                ("Mo_k1", "M0_k1", "phic_k1", "Omega_k1", "omega_k1", "w_k1",
                 "lambda_k1", "inc_k1", "i_k1", "i_star", "inc_deg_k1")
            unit, radians = Nereus.sci_param_unit(name, params)
            @test unit == "deg"
            values = radians ? deg2rad.(raw) : raw
            c = Chains(reshape(values, :, 1), [Symbol(name)])
            shown = vec(Nereus._sci_values(c, name, params))
            @test shown ≈ expected
            @test all(μ - 180 - 1e-9 .<= shown .<= μ + 180 + 1e-9)
            @test std(shown) ≈ std(raw)
            @test Nereus.sci_param_entry(c, params, name).stats.best ≈ median(expected)
        end
        d = Nereus._histogram_data(ch, "Mo_k1", params)
        lo, hi = quantile(expected, [0.005, 0.995])
        @test collect(d.limits) ≈ [lo, hi]
        @test d.samples ≈ filter(x -> lo <= x <= hi, expected)

        # Read the actual pairplot input, including the thinned corner.
        for cap in (typemax(Int), 100)
            fig = plot_corner(ch, params; params_to_plot=["P_k1", "Mo_k1"],
                              density=:scatter, max_draws=cap)
            ax = only(c for c in fig.content if c isa Axis)
            pl = only(p for p in ax.scene.plots if p isa Scatter)
            stride = max(1, cld(length(raw), cap))
            @test [p[2] for p in pl[1][]] ≈ expected[1:stride:end]
        end
        for figs in (plot_posteriors(ch, params),
                     Nereus.plot_posteriors_lp(ch, params))
            ax = first(c for c in figs["Mo_k1"].content if c isa Axis)
            pl = only(p for p in ax.scene.plots if p isa Hexbin)
            # Density panels store one weighted point per hexagon.
            red, _ = Nereus._hexbin_reduce(expected, vec(Array(ch[:lp])), (100, 50))
            @test collect(extrema(p[1] for p in pl[1][])) ≈
                  collect(extrema(p[1] for p in red))
        end
        for plot in (Nereus.plot_posteriors_raw, Nereus.plot_posteriors_parameters,
                     Nereus.plot_posteriors_histograms)
            figs = plot(ch, params; credmass=1.0, max_draws=100)
            ax = first(c for c in figs["Mo_k1"].content if c isa Axis)
            idx = round.(Int, range(1, length(raw); length=100))
            if plot === Nereus.plot_posteriors_histograms
                pl = only(p for p in ax.scene.plots if p isa Hist)
                @test sort(pl[1][]) ≈ sort(expected[idx])
            else
                shown = [p[1] for pl in ax.scene.plots if pl isa Scatter for p in pl[1][]]
                @test sort(shown) ≈ sort(expected[idx])
            end
        end
        trace = plot_trace(ch, params; max_points=1000)["Mo_k1"]
        pl = only(p for p in first(trace.content).scene.plots if p isa Lines)
        @test [p[2] for p in pl[1][]] ≈ expected
        grouped = Nereus.plot_traces_grouped(ch, params)
        ax = only(c for f in values(grouped) for c in f.content
                  if c isa Axis && c.ylabel[] == Nereus._sci_ylabel("Mo_k1", params))
        pl = only(p for p in ax.scene.plots if p isa Lines)
        @test [p[2] for p in pl[1][]] ≈ expected
        @test ch.value.data == original
    end

    @testset "the full sample chooses the chart before thinning or separating walkers" begin
        raw = [isodd(i) ? 359.5 + 0.1sin(i) : 361.0 + 0.1sin(i) for i in 1:102]
        ch = Chains(hcat(deg2rad.(raw), collect(1.0:102), -abs2.(raw .- 360)),
                    [:Mo_k1, :P_k1, :lp])
        thinned = Nereus._thin_for_plot(ch, 51)
        idx = round.(Int, range(1, length(raw); length=51))
        @test vec(Nereus._sci_values(thinned, "Mo_k1", params; reference_chains=ch)) ≈ raw[idx] .- 360
        for plot in (plot_posteriors, Nereus.plot_posteriors_lp)
            figs = plot(ch, params; max_points=51)
            ax = first(c for c in figs["Mo_k1"].content if c isa Axis)
            pl = only(p for p in ax.scene.plots if p isa Hexbin)
            @test maximum(p[1] for p in pl[1][]) < 2
        end
        # Walker 1 is below 360; walker 2 is above it. Shift them together.
        cube = zeros(51, 1, 2)
        cube[:, 1, 1] .= deg2rad.(raw[1:2:end])
        cube[:, 1, 2] .= deg2rad.(raw[2:2:end])
        walkers = Chains(cube, [:Mo_k1])
        figs = plot_trace(walkers, params)
        pl = only(p for p in first(figs["Mo_k1"].content).scene.plots if p isa Lines)
        ys = [p[2] for p in pl[1][] if isfinite(p[2])]
        @test ys ≈ rad2deg.(vec(cube)) .- 360
        grouped = Nereus.plot_traces_grouped(walkers, params)
        ax = only(c for f in values(grouped) for c in f.content if c isa Axis)
        ys = [p[2] for pl in ax.scene.plots if pl isa Lines for p in pl[1][]]
        @test ys ≈ rad2deg.(vec(cube)) .- 360
    end
end

@testset "derived angle tables agree with the plotted sampled angle" begin
    params = Params(; max_kplanet=1, planet_modes=[RVAS],
        parametrization=ParametrizationConfig(time=:Mo, ew=:ew),
        instruments=InstrumentConfig(rv=["SIM"]))
    raw = collect(range(-20.0, 0.0; length=100))
    ch = Chains(hcat(fill(10.0, 100), fill(1.0, 100), fill(0.2, 100),
                     deg2rad.(raw)), [:P_k1, :K_k1, :ecc_k1, :w_k1])
    shown = vec(Nereus._sci_values(ch, "w_k1", params))
    rows = Dict(first(Nereus.science_derived(ch, params; M_s=1.0, ms_frac=0.0)))
    @test rows["omega_deg_k1"]["value"] ≈ median(shown)
    @test rows["omega_deg_k1"]["ci3"] ≈ collect(quantile(shown, [0.0015, 0.9985]))
end

@testset "a shifted angle retains its real prior walls" begin
    params = Params(; max_kplanet=1, planet_modes=[RVAS],
        parametrization=ParametrizationConfig(time=:Mo, ew=:ew),
        instruments=InstrumentConfig(rv=["SIM"]),
        priors=Dict("w_k1" => UniformPrior(deg2rad(-20.0), 0.0)))
    raw = deg2rad.(collect(range(-15.0, -5.0; length=100)))
    ch = Chains(reshape(raw, :, 1), [:w_k1])
    rows = Dict(first(Nereus.science_fitted(ch, params)))
    @test rows["w_k1"]["value"] ≈ 350
    @test !rows["w_k1"]["railed"]
end

@testset "angle axes are labelled modulo one turn" begin
    params = Params(; max_kplanet=1, planet_modes=[RVAS],
        parametrization=ParametrizationConfig(time=:Mo, ew=:ew),
        instruments=InstrumentConfig(rv=["SIM"]))
    fmt = Nereus._angle_ticklabels
    @test fmt([180.0, 270, 360, 450, 540]) == ["180", "270", "0", "90", "180"]
    @test fmt([-90.0, 0, 90]) == ["270", "0", "90"]
    @test fmt([359.99999999999, 720.0]) == ["0", "0"]
    @test fmt([359.5, 359.75, 360.0, 360.25]) == ["359.50", "359.75", "0.00", "0.25"]
    @test fmt([0.1, 0.2, 0.3]) == ["0.1", "0.2", "0.3"]
    @test fmt(Float64[]) == String[]
    @test Nereus._shown_value(380.0, "Mo_k1", params) ≈ 20
    @test Nereus._shown_value(380.0, "P_k1", params) == 380
    @test Nereus._angle_tickformat("P_k1", params) === Makie.automatic

    # One mode across zero: the chart runs ~200-560 deg, as the HIP 107122 corner.
    raw = collect(range(200.0, 560.0; length=400))
    ch = Chains(hcat(deg2rad.(raw), collect(1.0:400), -abs2.(raw .- 380) ./ 1e4),
                [:Mo_k1, :P_k1, :lp])
    @test maximum(vec(Nereus._sci_values(ch, "Mo_k1", params))) > 360
    for cap in (typemax(Int), 100)
        fig = plot_corner(ch, params; params_to_plot=["P_k1", "Mo_k1"], max_draws=cap)
        ax = only(c for c in fig.content if c isa Axis)
        @test ax.ytickformat[] === fmt            # Mo_k1 is the row
        @test ax.yticks[] === Nereus._angle_ticks
        @test ax.xtickformat[] === Makie.automatic  # P_k1 is not an angle
    end
    xfmt(f) = first(c for c in f.content if c isa Axis).xtickformat[]
    @test xfmt(plot_posteriors(ch, params)["Mo_k1"]) === fmt
    @test xfmt(Nereus.plot_posteriors_lp(ch, params)["Mo_k1"]) === fmt
    @test xfmt(plot_histograms(ch, params)["Mo_k1"]) === fmt
    @test xfmt(plot_histograms(ch, params)["P_k1"]) === Makie.automatic
    for plot in (Nereus.plot_posteriors_raw, Nereus.plot_posteriors_parameters,
                 Nereus.plot_posteriors_histograms)
        @test xfmt(plot(ch, params; credmass=1.0, max_draws=100)["Mo_k1"]) === fmt
    end
    tr = plot_trace(ch, params)["Mo_k1"]
    @test first(c for c in tr.content if c isa Axis).ytickformat[] === fmt
    grouped = Nereus.plot_traces_grouped(ch, params)
    ax = only(c for f in values(grouped) for c in f.content
              if c isa Axis && c.ylabel[] == Nereus._sci_ylabel("Mo_k1", params))
    @test ax.ytickformat[] === fmt
end

@testset "IAD jitter labels drop the catalogue id" begin
    @test Nereus._sci_sym("sigma_iad_GaiaDR4_6837758363830179328") ==
          "\\sigma_{\\mathrm{IAD,\\,Gaia\\,DR4}}"
    @test Nereus._sci_sym_u("sigma_iad_GaiaDR4_6837758363830179328") == "σ IAD, Gaia DR4"
    @test Nereus._sci_sym("sigma_iad_HIP") == "\\sigma_{\\mathrm{IAD,\\,HIP}}"
    @test Nereus._sci_sym_u("sigma_iad_Hipparcos") == "σ IAD, Hipparcos"
    # A short number in a name is not a catalogue id.
    @test Nereus._sci_sym_u("sigma_iad_cam_2") == "σ IAD, cam 2"
    @test Nereus._sci_sym("sigma_HARPS") == "\\sigma_{\\mathrm{HARPS}}"
end

@testset "angle ticks sit on divisors of one turn" begin
    t = Nereus._angle_ticks
    @test t(170.0, 520.0) == [180.0, 240, 300, 360, 420, 480]
    @test Nereus._angle_ticklabels(t(170.0, 520.0)) == ["180", "240", "300", "0", "60", "120"]
    @test t(350.0, 370.0) == [350.0, 355, 360, 365, 370]
    @test all(x -> 359.5 <= x <= 360.5, t(359.5, 360.5))
    @test length(t(359.5, 360.5)) >= 2
    @test t(0.0, 0.0) == Float64[]
    @test t(NaN, 1.0) == Float64[]
    for (a, b) in ((0.0, 1.0), (10.0, 13.0), (-200.0, 200.0), (0.0, 1000.0))
        v = t(a, b)
        @test 2 <= length(v) <= 7
        @test all(a .<= v .<= b)
        st = v[2] - v[1]
        @test 360 / st ≈ round(360 / st)          # the step divides one turn
    end
end
