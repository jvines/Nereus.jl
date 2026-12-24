# plot_corner plots at most `max_draws` draws (every k-th) and then pins each
# panel to the full sample's range (src/plotting/diagnostics.jl): a corner of
# 3M draws took 37 minutes on the NGTS-33 global fit.
using Test
using Nereus
using MCMCChains
using Random
using CairoMakie

@testset "plot_corner thins with full-sample limits" begin
    rng = MersenneTwister(4)
    tg = build_target(planets = (b = (P = LogUniformPrior(4.0, 4.5),
                                      K = LogUniformPrior(10.0, 90.0)),),
        rv = (SIM = (data = (t = 2_460_000.0 .+ collect(1.0:30.0), rv = randn(rng, 30),
                             rv_err = fill(1.5, 30)),
                     sigma = LogUniformPrior(0.5, 10.0)),))
    n_iter, n_walk = 10_000, 2
    cube = randn(rng, n_iter, 2, n_walk)
    cube[2, 1, 1] = 40.0            # an outlier the every-20th subset skips
    ch = Chains(cube, [:P_k1, :K_k1])
    p = ["P_k1", "K_k1"]

    @test Nereus._corner_lims([0.0, 10.0]) == (; lims = (; low = -0.5, high = 10.5))
    @test Nereus._corner_lims([1.0, 1.0]) == (;)

    xmax(fig) = (save(tempname() * ".png", fig);
                 maximum(a -> a.finallimits[].origin[1] + a.finallimits[].widths[1],
                         filter(c -> c isa Axis, fig.content)))
    # The outlier is outside P's window (`_corner_window`), so neither corner
    # shows it; the thinned one is pinned to the range of every draw it keeps.
    kept = Nereus._corner_kept([vec(cube[:, 1, :]), vec(cube[:, 2, :])])
    @test !(2 in kept)                       # draw 2 of walker 1, the outlier
    P = vec(cube[:, 1, :])[kept]
    thinned = plot_corner(ch, tg.params; params_to_plot = p, max_draws = 1000)
    @test xmax(thinned) ≈ maximum(P) + 0.05 * (maximum(P) - minimum(P))   # pinned
    full = plot_corner(ch, tg.params; params_to_plot = p, max_draws = typemax(Int))
    @test xmax(full) ≈ xmax(thinned) < 10
    for fig in (thinned, full)
        cb = only(c for c in fig.content if c isa Colorbar)
        @test cb.label[] == "Draws per bin"
        bins = [q for a in fig.content if a isa Axis for q in a.scene.plots
                if q isa Nereus.Makie.Hexbin]
        @test !isempty(bins)
        @test all(q -> Tuple(q.colorrange[]) == Tuple(cb.limits[]), bins)
        @test cb.scale[] === log10
        @test cb.layoutobservables.gridcontent[].span.rows == 1:1
        @test cb.layoutobservables.gridcontent[].span.cols == 2:2
    end
    # Several panels must share the same count scale, rather than borrowing
    # the first panel's colorbar while auto-scaling the others independently.
    three = Chains(randn(rng, 1000, 3, 1), [:P_k1, :K_k1, :sigma_SIM])
    fig = plot_corner(three, tg.params; params_to_plot = [p; "sigma_SIM"])
    bins = [q for a in fig.content if a isa Axis for q in a.scene.plots
            if q isa Nereus.Makie.Hexbin]
    @test length(bins) == 3
    cb = only(c for c in fig.content if c isa Colorbar)
    @test all(q -> Tuple(q.colorrange[]) == Tuple(cb.limits[]), bins)
    @test cb.limits[][2] >= maximum(maximum(q.count_hex[]) for q in bins)
    @test cb.layoutobservables.gridcontent[].span.rows == 1:2
    @test cb.layoutobservables.gridcontent[].span.cols == 3:3
end

# LTT 9779's K2 corner ran P to 1e6 d and K to 80 m/s on a handful of draws, and
# the posterior collapsed into one bin. The columns are clipped to their
# 0.5-99.5% range widened by 10% each side, as the histograms clip.
@testset "plot_corner: outliers do not set the axes" begin
    rng = MersenneTwister(9)
    tg = build_target(planets = (b = (P = LogUniformPrior(4.0, 4.5),
                                      K = LogUniformPrior(10.0, 90.0)),),
        rv = (SIM = (data = (t = 2_460_000.0 .+ collect(1.0:30.0), rv = randn(rng, 30),
                             rv_err = fill(1.5, 30)),
                     sigma = LogUniformPrior(0.5, 10.0)),))
    cube = zeros(20_000, 2, 1)
    cube[:, 1, 1] .= 45.0 .+ 0.2 .* randn(rng, 20_000)
    cube[:, 2, 1] .= 3.0 .+ 0.3 .* randn(rng, 20_000)
    cube[1:20, 1, 1] .= 10 .^ range(3, 6; length = 20)   # 0.1% far out
    cube[21:40, 2, 1] .= range(30, 80; length = 20)
    w = Nereus._corner_window(cube[:, 1, 1])
    @test 44 < w[1] && w[2] < 46
    @test Nereus._corner_window(fill(1.0, 10)) === nothing
    kept = Nereus._corner_kept([cube[:, 1, 1], cube[:, 2, 1]])
    @test isempty(intersect(kept, 1:40)) && length(kept) > 19_800
    fig = plot_corner(Chains(cube, [:P_k1, :K_k1]), tg.params; params_to_plot = ["P_k1", "K_k1"])
    save(tempname() * ".png", fig)
    ax = only(c for c in fig.content if c isa Axis)
    o, wd = ax.finallimits[].origin, ax.finallimits[].widths
    @test 44 < o[1] && o[1] + wd[1] < 46 && 1 < o[2] && o[2] + wd[2] < 5
    bins = [q for q in ax.scene.plots if q isa Nereus.Makie.Hexbin]
    @test length(only(bins).count_hex[]) > 50          # a body, not one bin
end
