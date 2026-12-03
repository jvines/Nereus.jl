# plot_posteriors draws at most `max_points` samples per panel, as a density
# (_lnp_density!): unthinned, a pt_emcee run of 100 walkers x 47000 steps took
# 25 minutes on this one figure set.
using Test
using Nereus
using MCMCChains
using Random
using CairoMakie

@testset "plot_posteriors thins" begin
    rng = MersenneTwister(5)
    tg = build_target(planets = (b = (P = LogUniformPrior(4.0, 4.5),
                                      K = LogUniformPrior(10.0, 90.0)),),
        rv = (SIM = (data = (t = 2_460_000.0 .+ collect(1.0:30.0), rv = randn(rng, 30),
                             rv_err = fill(1.5, 30)),
                     sigma = LogUniformPrior(0.5, 10.0)),))
    nm = tg.params.layout.unfrozen_names
    n_iter, n_walk = 5000, 8
    ch = Chains(randn(rng, n_iter, length(nm) + 1, n_walk), [Symbol.(nm); :lp])
    figs = plot_posteriors(ch, tg.params; output = mktempdir(), max_points = 1000)
    @test Set(keys(figs)) == Set(nm)
    hb = only(filter(p -> p isa Hexbin, figs[nm[1]].content[1].scene.plots))
    @test 500 <= length(hb[1][]) <= 1000
end

@testset "lp density figures carry a log colourbar; a scatter fallback none" begin
    rng = MersenneTwister(6)
    tg = build_target(planets = (b = (P = LogUniformPrior(4.0, 4.5),
                                      K = LogUniformPrior(10.0, 90.0)),),
        rv = (SIM = (data = (t = 2_460_000.0 .+ collect(1.0:30.0), rv = randn(rng, 30),
                             rv_err = fill(1.5, 30)),
                     sigma = LogUniformPrior(0.5, 10.0)),))
    nm = tg.params.layout.unfrozen_names
    vals = randn(rng, 600, length(nm) + 1, 2)
    vals[:, 1, :] .= 4.2                               # one parameter that does not vary
    ch = Chains(vals, [Symbol.(nm); :lp])
    cbars(f) = filter(c -> c isa Colorbar, f.content)
    for f in (plot_posteriors(ch, tg.params), Nereus.plot_posteriors_lp(ch, tg.params))
        for name in nm[2:end]
            cb = only(cbars(f[name]))
            @test cb.label[] == "Draws per bin"
            @test cb.scale[] == log10
        end
        @test isempty(cbars(f[nm[1]]))                  # scatter: no colour scale
    end
    # the inference-region figure too: saved with its colourbar
    out = mktempdir()
    plot_posteriors(ch, tg.params; output = out)
    @test isfile(joinpath(out, "posteriors", "inference_$(nm[2]).png"))
end
