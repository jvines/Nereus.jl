using Nereus, Test, Random, SHA
using CairoMakie: Makie

# Load the shared synthetic RV + IAD fixture without running its plot tests.
if !isdefined(@__MODULE__, :_rvsky_target)
    source = read(joinpath(@__DIR__, "astrometry/test_rv_phasefold_astrom_sky.jl"), String)
    include_string(@__MODULE__, first(split(source, "\n@testset")), "rvsky_fixture.jl")
end
_exc_axes(fig) = filter(x -> x isa Nereus.Axis, fig.content)
_exc_markers(ax) = [p for p in ax.scene.plots if p isa Makie.Scatter]
_exc_labels(fig) = [entry.label[] for leg in fig.content if leg isa Nereus.Legend
                    for (_, entries) in leg.entrygroups[] for entry in entries]
_exc_models(fig) = [(string(typeof(p)), deepcopy(p[1][]),
                     p isa Makie.Band ? deepcopy(p[2][]) : nothing)
                    for ax in _exc_axes(fig) for p in ax.scene.plots
                    if p isa Makie.Lines || p isa Makie.Band]

@testset "Plot-only instrument exclusion" begin
    @test isdefined(Nereus, :PLOT_EXCLUDE_INSTRUMENTS)
    if isdefined(Nereus, :PLOT_EXCLUDE_INSTRUMENTS)
        @test_throws ArgumentError Nereus._plot_exclusion_keys("FEROS")
        @test_throws ArgumentError Nereus._plot_exclusion_keys([1])
        original = copy(Nereus.PLOT_EXCLUDE_INSTRUMENTS[])
        target, chains = _rvsky_target()
        data, params = target.data, target.params
        before = Nereus.content_hash(data)
        # Visible HARPS remains precise; hidden FEROS has enormous errors.
        data.rv_err[data.rv_inst .== 2] .= 10000.0
        before = Nereus.content_hash(data)
        try
            for (plotter, kw) in ((plot_rv_timeseries, (; ylim_exclude = ())),
                    (Nereus.plot_rv_components, (; ylim_exclude = ())),
                    (plot_rv_phasefold, (; n_draws = 20, bin = false, ylim_exclude = ())),
                    (plot_rv_phasefold_astrom_sky, (; n_draws = 20, bin = false, ylim_exclude = ())))
                Nereus.PLOT_EXCLUDE_INSTRUMENTS[] = Set{String}()
                Random.seed!(1234)
                all_fig = plotter(chains, params, data; kw...)
                Nereus.PLOT_EXCLUDE_INSTRUMENTS[] = Set(["FEROS"])
                Random.seed!(1234)
                hidden = plotter(chains, params, data; kw...)
                @test "FEROS" in _exc_labels(all_fig)
                @test !("FEROS" in _exc_labels(hidden))
                @test "HARPS" in _exc_labels(hidden)
                @test _exc_models(all_fig) == _exc_models(hidden)
                @test sum(length(p[1][]) for ax in _exc_axes(hidden)[1:2] for p in _exc_markers(ax)) == 30
                @test only(_exc_axes(hidden)[1].limits[][2][1:1]) > -1000
                @test _exc_axes(hidden)[1].limits[][2][2] < 1000
                @test Nereus.content_hash(data) == before
            end
            # Exclusions override the old y-limit fallback, even when all
            # instruments are hidden or explicitly requested for the limits.
            Nereus.PLOT_EXCLUDE_INSTRUMENTS[] = Set(["HARPS", "FEROS"])
            @test !any(Nereus._ylim_keep_inst(data.rv_inst, params; ylim_exclude = ()))
            fig = plot_rv_phasefold(chains, params, data; n_draws = 5, bin = false)
            @test all(isempty(p[1][]) for ax in _exc_axes(fig) for p in _exc_markers(ax))
            # The same raw-key selection covers relative and absolute
            # astrometry without changing the orbit sampled by the model.
            rel = RelAstromData(t = [56900., 57300.], ra_off = [20., 21.],
                dec_off = [-10., -12.], ra_err = [0.5, 0.5], dec_err = [0.7, 0.7],
                instrument = ["SPHERE", "NACO"])
            rt, rc = _rvsky_target(; relAST = rel)
            Nereus.PLOT_EXCLUDE_INSTRUMENTS[] = Set{String}()
            full_scene = Nereus._astrometry_model_scene(rc, rt.params, rt.data, 1)
            Nereus.PLOT_EXCLUDE_INSTRUMENTS[] = Set(["SPHERE", "Gaia"])
            hidden_scene = Nereus._astrometry_model_scene(rc, rt.params, rt.data, 1)
            @test only(hidden_scene.relative.groups).key == "NACO"
            @test hidden_scene.visible == [true, false]
            @test hidden_scene.cols == full_scene.cols
            @test hidden_scene.x_t == full_scene.x_t && hidden_scene.y_t == full_scene.y_t
            iad_fig = plot_iad_residuals(rc, rt.params, rt.data)
            @test all(length(p[1][]) == 60 for ax in _exc_axes(iad_fig) for p in _exc_markers(ax))
            Nereus.PLOT_EXCLUDE_INSTRUMENTS[] = Set{String}()
            # Output entry point: omitted versus empty list gives byte-identical
            # PNGs, and configuring a new output resets the previous selection.
            mktempdir() do dir
                cfg = Dict("output" => Dict{String, Any}("plots" => ["rv_timeseries"]))
                Random.seed!(91)
                Nereus._make_plots(cfg, chains, params, data, joinpath(dir, "a"))
                cfg["output"]["plot_exclude_instruments"] = String[]
                Random.seed!(91)
                Nereus._make_plots(cfg, chains, params, data, joinpath(dir, "b"))
                a = read(joinpath(dir, "a/plots/models/rv_timeseries.png"))
                b = read(joinpath(dir, "b/plots/models/rv_timeseries.png"))
                @test sha256(a) == sha256(b)
                cfg["output"]["plots"] = String[]
                cfg["output"]["plot_exclude_instruments"] = ["FEROS"]
                Nereus._make_plots(cfg, chains, params, data, dir)
                @test Nereus._plot_inst_visible("FEROS")
                delete!(cfg["output"], "plot_exclude_instruments")
                Nereus._make_plots(cfg, chains, params, data, dir)
                @test Nereus._plot_inst_visible("FEROS")
            end
        finally
            Nereus.PLOT_EXCLUDE_INSTRUMENTS[] = original
        end
    end
end
