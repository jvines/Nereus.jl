# plot_trace thins every line to `max_points` and rasterizes multi-walker
# figures (src/plotting/diagnostics.jl): a pt_emcee run of 100 walkers x 30000
# steps otherwise draws 3M vertices per figure.
using Test
using Nereus
using MCMCChains
using Random
using CairoMakie
using LaTeXStrings: LaTeXString

@testset "plot_trace thins and rasterizes" begin
    M = CairoMakie.Makie
    rng = MersenneTwister(3)
    tg = build_target(planets = (b = (P = LogUniformPrior(4.0, 4.5),
                                      K = LogUniformPrior(10.0, 90.0)),),
        rv = (SIM = (data = (t = 2_460_000.0 .+ collect(1.0:30.0), rv = randn(rng, 30),
                             rv_err = fill(1.5, 30)),
                     sigma = LogUniformPrior(0.5, 10.0)),))
    nm = tg.params.layout.unfrozen_names
    n_iter, n_walk = 5000, 8
    ch = Chains(randn(rng, n_iter, length(nm), n_walk), Symbol.(nm))
    d = mktempdir()
    figs = plot_trace(ch, tg.params; output = d, max_points = 100)
    @test Set(keys(figs)) == Set(nm)
    @test all(fig -> fig.content[1].ylabel[] isa LaTeXString, values(figs))
    ls = filter(p -> p isa Lines, figs[nm[1]].content[1].scene.plots)
    trace = only(ls)                                # one PDF raster, all walkers
    pts = trace[1][]
    xs = 1:cld(n_iter, 100):n_iter
    n_pts = length(xs)
    @test n_pts <= 100
    @test length(pts) == n_walk * n_pts + n_walk - 1
    for w in 1:n_walk
        offset = (w - 1) * (n_pts + 1)
        walker = pts[offset + 1:offset + n_pts]
        @test first(walker)[1] == 1 && last(walker)[1] > n_iter - n_iter / 100
        @test [p[1] for p in walker] == collect(xs)
        @test [p[2] for p in walker] ≈ ch.value.data[xs, 1, w]
        w < n_walk && @test all(isnan, pts[offset + n_pts + 1])
    end
    @test trace.rasterize[] == 2
    @test trace.linewidth[] ≈ 0.6f0
    alpha = clamp(0.9 / sqrt(n_walk), 0.15, 0.85)
    @test M.to_color(trace.color[]) ≈ M.to_color((:black, alpha))

    # Combining walkers must preserve their individual strokes and opacity at
    # intersections. Compare the PNG with the original separate-line rendering.
    with_theme(Nereus.nereus_theme()) do
        ref = Figure(; size = Nereus.FIG_TRACE)
        ax = Axis(ref[1, 1]; xlabel = "Iteration", ylabel = figs[nm[1]].content[1].ylabel[])
        for w in 1:n_walk
            lines!(ax, xs, ch.value.data[xs, 1, w];
                   color = (:black, alpha), linewidth = 0.6, rasterize = 2)
        end
        path = joinpath(d, "separate_walkers.png")
        Nereus._save_plot(path, ref; release = true)
        @test M.FileIO.load(path) == M.FileIO.load(joinpath(d, "traces", "$(nm[1]).png"))
    end

    # One chain: thinned, not rasterized.
    one = plot_trace(Chains(randn(rng, n_iter, length(nm), 1), Symbol.(nm)),
                     tg.params; max_points = 100)
    l1 = only(filter(p -> p isa Lines, one[nm[1]].content[1].scene.plots))
    @test length(l1[1][]) <= 100
end
