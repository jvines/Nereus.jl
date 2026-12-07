using Test, Nereus, MCMCChains
using Nereus: plot_transdim_occupancy
using CairoMakie: Axis, Colorbar, BarPlot, Heatmap, Scatter, LineSegments

@testset "sparse detection bins use a labelled shape in the limit colour" begin
    counts = [49, 50, 0, 20]
    res = DetectionLimitResult([2., 20., 200., 2000.], [1., 10., 100., 1000., 10000.],
        [5., 10., NaN, 20.], counts, 0.95, 1, 1., 10000.,
        [1., 2., NaN, 4.], [2., 4., NaN, 8.], [50, 49, 0, 20],
        Float64[], Float64[], 10)
    for quantity in (:K, :mass)
        fig = plot_detection_limits(res; quantity, color = :orange)
        ax = only(c for c in fig.content if c isa Axis)
        cross = Nereus.Makie.to_spritemarker(:xcross)
        markers = [p for p in ax.scene.plots if p isa Scatter && p.marker[] == cross]
        @test length(markers) == 1
        if length(markers) == 1
            sparse = only(markers)
            main = only(p for p in ax.scene.plots if quantity === :K ?
                        (p isa Scatter && p.marker[] != cross) :
                        (p isa Nereus.Makie.Lines && p.label[] == "99.7% upper limit"))
            @test sparse.color[] == main.color[]
            @test haskey(sparse, :label)
            if haskey(sparse, :label)
                @test sparse.label[] == "< 50 posterior samples in bin"
            end
            expected = quantity === :K ? [1, 4] : [2, 4]
            @test first.(sparse[1][]) ≈ res.P_centers[expected]
            legends = [c for c in fig.content if c isa Nereus.Makie.Legend]
            @test length(legends) == 1
            if length(legends) == 1
                entry = only(e for (_, entries) in only(legends).entrygroups[] for e in entries
                             if e.attributes[:label][] == sparse.label[])
                @test only(entry.elements).attributes[:markercolor][] == main.color[]
                @test only(entry.elements).attributes[:marker][] == sparse.marker[]
            end
        end
    end
end

@testset "log axes label at least three in-range values" begin
    res = DetectionLimitResult([2., 20.], [1., 10., 100.], [5., 10.],
        [50, 50], 0.95, 1, 1., 100., [1., 2.], [2., 4.], [50, 50],
        Float64[], Float64[], 10)
    for quantity in (:K, :mass), (lo, hi) in ((4., 40.), (1.2, 3.), (0.5, 500.), (10., 12.))
        fig = plot_detection_limits(res; quantity, K_min = lo, K_max = hi,
                                    M_min = lo, M_max = hi)
        ax = only(c for c in fig.content if c isa Axis)
        for tickspec in (ax.xticks[], ax.yticks[])
            values, labels = Nereus.Makie.get_ticks(tickspec, log10,
                Nereus.Makie.automatic, lo, hi)
            @test length(values) >= 3
            @test length(labels) == length(values)
            @test all(!isempty ∘ string, labels)
            @test all(v -> lo <= v <= hi, values)
            @test issorted(values) && allunique(values)
            if (lo, hi) == (4., 40.)
                @test values == [5., 10., 20.]
            elseif (lo, hi) == (0.5, 500.)
                @test values == [1., 10., 100.]
            end
        end
    end
end

@testset "log tick density follows the visible span" begin
    @test Nereus._log_ticks(0.8, 3.2) == [1., 2., 3.]
    @test Nereus._log_ticks(3.5, 8.5) == [4., 5., 6., 7., 8.]
    wide = Nereus._log_ticks(1e-8, 1e8)
    @test 3 <= length(wide) <= 6
    @test all(isinteger, log10.(wide))
    @test all(v -> 1e-8 <= v <= 1e8, wide)
end

@testset "mass and msini detectability axes use readable log ticks" begin
    for quantity in (:mass, :msini)
        res = DetectabilityResult([10., 20.], [5., 15., 25.],
            [5., 10.], [4., 8., 12.], [0.1 0.6; 0.2 0.8], [7., 8.],
            25., quantity, -10., 1)
        fig = plot_detectability(res)
        ax = only(c for c in fig.content if c isa Axis)
        for tickspec in (ax.xticks[], ax.yticks[])
            values, labels = Nereus.Makie.get_ticks(tickspec, log10,
                Nereus.Makie.automatic, 4., 40.)
            @test values == [5., 10., 20.]
            @test length(labels) == length(values)
        end
    end
end

@testset "time legends sample actual observations" begin
    for times in (Float64[], [2.0], [2.0, 1.0], [5.0, 2.0, 2.0, 1.0, 4.0])
        style = Nereus._time_legend_style(times)
        @test length(style.color) == min(3, length(unique(times)))
        @test length(style.points) == length(style.color)
        @test all(in(times), style.color)
    end
end

@testset "occupancy colour encodes only active noise state" begin
    ch = Chains(reshape([0., 1., 1., 2., 0., 1., 0., 1.], 4, 2, 1),
                [:n_planets, :noise_active_1])
    checkbars(fig) = begin
        bars = [p for a in fig.content if a isa Axis for p in a.scene.plots if p isa BarPlot]
        @test !isempty(bars)
        @test all(p -> p.color[] == only(Nereus.cool_pastel(1)), bars)
    end
    checkraster(fig) = begin
        cb = only(c for c in fig.content if c isa Colorbar)
        @test cb.label[] == "Noise model active"
        @test cb.ticks[] == ([0.0, 1.0], ["Off", "On"])
        raster = only(p for a in fig.content if a isa Axis for p in a.scene.plots if p isa Heatmap)
        @test raster.colorrange[] == cb.limits[]
    end
    fig = plot_transdim_occupancy(ch; noise_labels = ["GP"])
    checkbars(fig)
    checkraster(fig)
    mktempdir() do dir
        figs = plot_transdim_occupancy(ch; noise_labels = ["GP"], split = true,
                                       output = joinpath(dir, "occupancy.png"))
        @test length(figs) == 4
        checkbars(figs[1]); checkbars(figs[2]); checkraster(figs[4])
    end
end

@testset "ladder colours explain a third quantity or use one colour" begin
    L = LadderHistory([1.0 0.4 0.1; 1.0 0.3 0.1; 1.0 0.2 0.1],
                      fill(0.3, 3, 2), fill(0.1, 3, 2), [-1.0, -3.0, -8.0], 1)
    rates = plot_ladder_rates(L)
    for ax in (c for c in rates.content if c isa Axis)
        for (scale, tickspec) in ((ax.xscale[], ax.xticks[]), (ax.yscale[], ax.yticks[]))
            scale === log10 || continue
            values, labels = Nereus.Makie.get_ticks(tickspec, log10,
                Nereus.Makie.automatic, 4., 40.)
            @test values == [5., 10., 20.]
            @test length(labels) == length(values)
        end
    end
    cbs = [c for c in rates.content if c isa Colorbar]
    @test length(cbs) == 1
    if length(cbs) == 1
        cb = only(cbs)
        @test cb.label[] == "Ladder rung (cold → hot)"
        @test cb.ticks[] == collect(1:3)
    end
    beta = plot_beta_ladder(L)
    for p in [p for a in beta.content if a isa Axis for p in a.scene.plots
              if p isa Scatter || p isa LineSegments]
        @test p.color[] == only(Nereus.cool_pastel(1))
    end
end
