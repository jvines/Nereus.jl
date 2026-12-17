# Every default diagnostic plot with a parameter axis labels it with
# `_sci_label` (LaTeX symbol and unit, never the bare chain name) and draws
# angles in degrees, not radians. The log P axis of the lp-vs-parameter figures
# reads "log P".
using Test, Nereus, MCMCChains, Random
using CairoMakie
using CairoMakie: Makie

@testset "parameter axes carry symbol + unit; angles in degrees" begin
    rng = MersenneTwister(11)
    params = Params(; max_kplanet = 1, planet_modes = [RVAS],
        parametrization = ParametrizationConfig(time = :Mo, ew = :ew),
        instruments = InstrumentConfig(rv = ["SIM"]))
    n = 600
    mo = 0.7 .+ 0.05 .* randn(rng, n)              # radians, 40.1 deg
    P = 11.3 .+ 0.01 .* randn(rng, n)
    K = 20.0 .+ randn(rng, n)
    lp = -abs2.(mo .- 0.7) .* 100 .- abs2.(K .- 20)
    ch = Chains(reshape(hcat(mo, P, K, lp), n, 4, 1), [:Mo_k1, :P_k1, :K_k1, :lp])
    names_ = ["Mo_k1", "P_k1", "K_k1"]

    axis_of(fig) = first(c for c in fig.content if c isa Makie.Axis)
    # the axis that carries the parameter (x, or y for the trace)
    function plabel(ax)
        ax.xlabel[] == "Iteration" ? ax.ylabel[] : ax.xlabel[]
    end

    figsets = Dict(
        "plot_posteriors" => plot_posteriors(ch, params),
        "plot_posteriors_lp" => Nereus.plot_posteriors_lp(ch, params),
        "plot_trace" => plot_trace(ch, params),
        "plot_histograms" => plot_histograms(ch, params),
        "plot_posteriors_raw" => Nereus.plot_posteriors_raw(ch, params),
        "plot_posteriors_parameters" => Nereus.plot_posteriors_parameters(ch, params))
    for (fname, figs) in figsets, nm in names_
        haskey(figs, nm) || (@test_broken haskey(figs, nm); continue)
        ax = axis_of(figs[nm])
        lab = plabel(ax)
        @test lab == Nereus._sci_label(nm, params)
        @test lab != nm && !occursin(nm, String(lab))     # no bare chain name
        @test occursin("\\mathrm{", String(lab))           # a unit is shown
        if fname in ("plot_posteriors", "plot_posteriors_lp", "plot_posteriors_raw",
                     "plot_posteriors_parameters")
            @test ax.ylabel[] == "log P"
        end
    end
    @test occursin("(\\mathrm{deg})", String(plabel(axis_of(figsets["plot_posteriors"]["Mo_k1"]))))

    # angles are drawn in degrees: hexbin / scatter / line values near 40, not 0.7
    for fname in ("plot_posteriors", "plot_posteriors_lp")
        ax = axis_of(figsets[fname]["Mo_k1"])
        xs = [p[1] for pl in ax.scene.plots if pl isa Makie.Hexbin for p in pl[1][]]
        @test !isempty(xs) && all(x -> 20 < x < 60, xs)
    end
    ax = axis_of(figsets["plot_trace"]["Mo_k1"])
    ys = [p[2] for pl in ax.scene.plots if pl isa Makie.Lines for p in pl[1][]]
    @test !isempty(ys) && all(y -> 20 < y < 60, filter(isfinite, ys))
    ax = axis_of(figsets["plot_histograms"]["Mo_k1"])
    lo, hi = ax.limits[][1]
    @test 20 < lo < hi < 60
end

