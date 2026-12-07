using Test, Nereus, MCMCChains
using Nereus: plot_transdim_occupancy
using CairoMakie: Axis, Colorbar, BarPlot, Heatmap, Scatter, LineSegments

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
