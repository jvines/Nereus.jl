using Test, Nereus, MCMCChains, Statistics, CairoMakie, Random

# The posterior science plots draw with pastel samples of `cool` and black
# lines only, and name both point groups in the legend.
@testset "posterior plots: cool palette, both draw groups named" begin
    plotting = joinpath(pkgdir(Nereus), "src", "plotting")
    for f in readdir(plotting; join=true)
        endswith(f, ".jl") || continue
        @test !occursin("_TAB", read(f, String))
    end
    src = read(joinpath(plotting, "posterior_science_plots.jl"), String)
    for hex in ("#17becf", "#e377c2", "#9467bd", "#d62728", "#1f77b4", "#ff7f0e")
        @test !occursin(hex, src)
    end
    c = Nereus.cool_pastel(2)
    @test Nereus._POST_COLORS.out == c[1] && Nereus._POST_COLORS.hpd == c[2]

    @test Nereus._hpd_label("K_k1", Dict("K_k1" => 1), 0.85) == "85% HPD (joint)"
    @test Nereus._hpd_label("jit_SIM", Dict("K_k1" => 1), 0.85) == "85% central region"

    params = Params(; max_kplanet=1, planet_modes=[RVAS],
        parametrization=ParametrizationConfig(time=:Mo, ew=:ew),
        instruments=InstrumentConfig(rv=["SIM"]))
    rng = MersenneTwister(3)
    n = 2000
    mo = 1.0 .+ 0.3 .* randn(rng, n)
    P = 100 .+ randn(rng, n)
    ch = Chains(hcat(mo, P, -abs2.(mo .- 1) .- abs2.(P .- 100)), [:Mo_k1, :P_k1, :lp])
    allowed = Set([Makie.RGBAf(c[1].r, c[1].g, c[1].b, a) for a in (0.5, 0.6, 0.8, 1.0)] ∪
                  [Makie.RGBAf(c[2].r, c[2].g, c[2].b, a) for a in (0.5, 0.6, 0.8, 1.0)] ∪
                  [Makie.RGBAf(0, 0, 0, 1)])
    colours(ax) = [Makie.to_color(p.color[]) for p in ax.scene.plots
                   if p isa Union{Scatter, VLines, Lines, Hist} && !(p.color[] isa AbstractVector)]
    for (plot, cm) in ((Nereus.plot_posteriors_raw, 0.5), (Nereus.plot_posteriors_parameters, 0.5),
                       (Nereus.plot_posteriors_histograms, 0.5))
        fig = plot(ch, params; credmass=cm)["Mo_k1"]
        ax = first(x for x in fig.content if x isa Axis)
        cs = colours(ax)
        @test !isempty(cs)
        @test all(c -> any(a -> isapprox(c, a; atol=1e-3), allowed), cs)
    end
    fig = Nereus.plot_posteriors_raw(ch, params; credmass=0.5)["Mo_k1"]
    ax = first(x for x in fig.content if x isa Axis)
    labels = [(l = p.label[]; l isa Pair ? first(l) : l) for p in ax.scene.plots if haskey(p.attributes, :label) && p.label[] !== nothing]
    @test "outside region" in labels
    @test "50% HPD (joint)" in labels
    @test "median" in labels && "max lp" in labels
    sc = [p for p in ax.scene.plots if p isa Scatter]
    @test length(sc) == 2
    @test Makie.to_color(sc[1].color[]) != Makie.to_color(sc[2].color[])
    vl = [p for p in ax.scene.plots if p isa VLines]
    @test sort([p.linestyle[] === nothing ? :solid : p.linestyle[] for p in vl]) == [:dash, :solid]
end
