using Test, Nereus, MCMCChains, Statistics, Distributions, CairoMakie

_hist_area(x, y) = sum(diff(x) .* (y[1:end-1] .+ y[2:end]) ./ 2)

function _hist_fixture()
    n = 20_000
    z = quantile.(Normal(), ((1:n) .- 0.5) ./ n)
    tail = 1000 .+ 50 .* z
    tail[end-19:end] .= 1e6
    params = Params(; max_kplanet = 1, planet_modes = [RVAS],
                      parametrization = ParametrizationConfig(time = :Mo, ew = :ew),
                      instruments = InstrumentConfig(rv = ["SIM"]))
    ch = Chains(hcat(tail, 10.0 .^ z, deg2rad.(120 .+ 8 .* z)),
                [:P_k1, :K_k1, :inc_k1])
    return params, ch, tail
end

@testset "histogram range, KDE and degrees" begin
    params, ch, tail = _hist_fixture()
    @test isdefined(Nereus, :_histogram_data)
    if isdefined(Nereus, :_histogram_data)
        @testset "central quantiles and clipped count" begin
            d = Nereus._histogram_data(ch, "P_k1", params)
            lo, hi = quantile(tail, [0.005, 0.995])
            @test d.limits == (lo, hi)
            @test d.samples == filter(x -> lo <= x <= hi, tail)
            @test d.n_clipped == count(x -> x < lo || x > hi, tail) == 200
            @test d.clipped_text == "n clipped: 200 (1.0%)"
            @test sum(d.counts) == length(d.samples)
            @test !d.logx
        end

        @testset "log bins and KDE share their density scale" begin
            for (name, logx) in (("P_k1", false), ("K_k1", true), ("inc_k1", false))
                d = Nereus._histogram_data(ch, name, params)
                @test d.logx == logx
                edges = logx ? log10.(d.edges) : d.edges
                xs = logx ? log10.(d.kde_x) : d.kde_x
                @test all(isapprox.(diff(edges), first(diff(edges)); rtol = 1e-10))
                bar_area = sum(d.density .* diff(edges))
                @test bar_area ≈ 1
                @test _hist_area(xs, d.kde_y) ≈ bar_area rtol = 0.01
                peak_bin = clamp(searchsortedlast(d.edges, d.kde_x[argmax(d.kde_y)]),
                                 1, length(d.counts))
                @test abs(peak_bin - argmax(d.counts)) <= 1
            end
        end

        @testset "KDE follows a skewed unimodal sample" begin
            n = 20_000
            x = exp.(0.55 .* quantile.(Normal(), ((1:n) .- 0.5) ./ n))
            skew = Chains(reshape(x, :, 1), [:K_k1])
            d = Nereus._histogram_data(skew, "K_k1", params)
            @test !d.logx
            @test _hist_area(d.kde_x, d.kde_y) ≈ 1 rtol = 0.01
            @test abs(searchsortedlast(d.edges, d.kde_x[argmax(d.kde_y)]) -
                      argmax(d.counts)) <= 1
            # A fitted Gaussian cannot preserve these two separated modes.
            x = vcat(range(-3.5, -2.5; length = 1000), range(2.5, 3.5; length = 1000))
            bimodal = Nereus._histogram_data(Chains(reshape(x, :, 1), [:K_k1]),
                                             "K_k1", params)
            @test bimodal.kde_y[argmin(abs.(bimodal.kde_x))] < 0.1maximum(bimodal.kde_y)
        end

        @testset "angle conversion follows the table registry" begin
            raw = vec(Array(ch[:inc_k1]))
            d = Nereus._histogram_data(ch, "inc_k1", params)
            @test collect(d.limits) ≈ rad2deg.(quantile(raw, [0.005, 0.995]))
            @test median(d.samples) ≈ 120
            # Cover every registered angle, including stellar and phase angles,
            # without maintaining a second angle list in the plot or test.
            registry = merge(Nereus._SCI_UNITS, Nereus._SCI_SYSTEM_UNITS)
            for (base, (_, radians)) in registry
                radians || continue
                name = haskey(Nereus._SCI_SYSTEM_UNITS, base) ? base : base * "_k1"
                a = Chains(reshape(raw, :, 1), [Symbol(name)])
                h = Nereus._histogram_data(a, name, params)
                @test h.limits == d.limits
            end
            already_deg = Chains(reshape(rad2deg.(raw), :, 1), [:inc_deg_k1])
            @test Nereus._histogram_data(already_deg, "inc_deg_k1", params).limits == d.limits
        end

        @testset "constant central ranges and log threshold" begin
            for x in (ones(1000), vcat(ones(999), 1e6))
                a = Chains(reshape(x, :, 1), [:P_k1])
                @test Nereus._histogram_data(a, "P_k1", params) === nothing
            end
            for (x, expected) in ((collect(-1000.0:1000.0), false),
                                  (collect(range(1.0, 50.0; length = 1000)), false),
                                  (vcat(ones(100), fill(100.0, 100)), false),
                                  (vcat(zeros(100), fill(1000.0, 100)), false))
                a = Chains(reshape(x, :, 1), [:P_k1])
                @test Nereus._histogram_data(a, "P_k1", params).logx == expected
            end
        end

        @testset "shared log ticks" begin
            @test Nereus._log_tickvalues(0.002, 400) ≈ [0.01, 0.1, 1, 10, 100]
            @test Nereus._log_tickvalues(1e-4, 1e4) == 10.0 .^ (-4:2:4)
            @test Nereus._log_tickvalues(1, 20) == [1, 2, 5, 10, 20]
            @test Nereus._log_ticklabels([0.2, 0.5, 1.0]) == ["0.2", "0.5", "1"]
            @test_throws ArgumentError Nereus._log_tickvalues(0, 10)
        end
    end

    @testset "rendered axes and annotations" begin
        figs = plot_histograms(ch, params)
        @test figs isa AbstractDict
        if figs isa AbstractDict
            @test Set(keys(figs)) == Set(["P_k1", "K_k1", "inc_k1"])
            for name in keys(figs)
                ax = only(filter(c -> c isa Axis, figs[name].content))
                d = Nereus._histogram_data(ch, name, params)
                @test ax.limits[][1] == d.limits
                @test ax.xscale[] === (d.logx ? log10 : identity)
                @test ax.xlabel[] == Nereus._sci_label(name, params)
                overlay = only(filter(p -> p isa Lines, ax.scene.plots))
                @test [p[2] for p in overlay[1][]] ≈ d.kde_y
                bars = only(filter(p -> p isa BarPlot, ax.scene.plots))
                @test [p[2] for p in bars[1][]] ≈ d.density
                texts = filter(p -> p isa Makie.Text, ax.scene.plots)
                @test any(p -> p.text[] == [d.clipped_text], texts)
                @test only(filter(p -> p.text[] == [d.clipped_text], texts)).fontsize[] <= 12
                if d.logx
                    @test ax.xticks[] === Nereus._log_ticks
                    @test Nereus._log_tickvalues(d.limits...) ≈ [0.01, 0.1, 1, 10, 100]
                end
            end
            @test occursin("deg", string(only(filter(c -> c isa Axis,
                figs["inc_k1"].content)).xlabel[]))
            # Opt-in artifact for the requested manual visual check.
            png = get(ENV, "NEREUS_HIST_CHECK_PNG", "")
            isempty(png) || Nereus._save_plot(png, figs["P_k1"])
            foreach(Nereus._release_scene!, values(figs))
        end
    end
end
