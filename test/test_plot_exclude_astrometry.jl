using Nereus, Test, Random, MCMCChains
using CairoMakie: Axis, Colorbar, LineSegments, Scatter, colorbuffer

function _astrometry_exclusion_fixture()
    rng = MersenneTwister(63)
    inst = repeat(1:2; inner = 20)
    t = vcat(47_950.0 .+ 26 .* (0:19), 57_000.0 .+ 47 .* (0:19))
    psi = 2π .* rand(rng, length(t))
    σ = [i == 1 ? 1.5 : 0.08 for i in inst]
    iad = IADData(; t, psi, inst, abscissa = σ .* randn(rng, length(t)),
                  abscissa_err = σ, pm_factor = (t .- 57_388.5) ./ 365.25,
                  parallax_factor = sin.(2π .* (t .- 57_000) ./ 365.25 .- psi),
                  ref_params = [ntuple(_ -> 0.0, 5) for _ in 1:2],
                  abscissa_kind = fill(:absolute, 2))
    relast = RelAstromData(t = [53_000.0, 57_800.0, 58_000.0],
                          ra_off = [100_000.0, 85.0, 88.0], dec_off = [-40.0, -38.0, -36.0],
                          ra_err = fill(0.5, 3), dec_err = fill(0.7, 3),
                          instrument = ["HIDDEN_IMG", "VISIBLE_IMG", "VISIBLE_IMG"])
    rv = (RV_RAW = (data = (t = [2_455_000.5, 2_455_100.5],
                            rv = [1.0, 0.0], rv_err = [1.0, 1.0]),),)
    pl = (a = LogUniformPrior(0.3, 6.0), M_sec = LogUniformPrior(0.001, 0.05),
          sesinw = UniformPrior(-1.0, 1.0), secosw = UniformPrior(-1.0, 1.0),
          inc = SinePrior(), Omega = UniformPrior(0.0, 2π), Mo = UniformPrior(0.0, 2π))
    target = build_target(M_pri = 0.644, planets = (b = pl,), iad = iad, relAST = relast,
                          rv = rv, iad_names = String[],
                          plx = NormalPrior(13.6, 0.02), M_s = 0.644)
    truth = Dict("a_k1" => 2.4, "M_sec_k1" => 0.011, "sesinw_k1" => 0.45,
                 "secosw_k1" => 0.3, "inc_k1" => 2.1, "Omega_k1" => 3.0,
                 "Mo_k1" => 1.0, "plx" => 13.6, "sigma_RV_RAW" => 1.0)
    names = target.params.layout.unfrozen_names
    row = Float64[get(truth, name, 0.0) for name in names]
    chains = Chains(reshape([row; 0.0], 1, :, 1), [Symbol.(names); :lp])
    return chains, target.params, target.data
end

_exclusion_axes(fig) = filter(x -> x isa Axis, fig.content)
function _exclusion_labeled_plots(ax)
    return Dict(p[:label][] => p for p in ax.scene.plots
                if haskey(p.attributes, :label) && p[:label][] isa AbstractString)
end

@testset "Excluded astrometry instruments" begin
    chains, params, data = _astrometry_exclusion_fixture()
    scene() = Nereus._astrometry_model_scene(chains, params, data, 1; n_track = 70)
    old = Nereus.PLOT_EXCLUDE_INSTRUMENTS[]
    old_iad_keys = Nereus.PLOT_IAD_KEYS[]
    try
        Nereus.PLOT_IAD_KEYS[] = String[]
        Nereus.PLOT_EXCLUDE_INSTRUMENTS[] = Set{String}()
        full = scene()
        @test full.zoom == 2
        full_frame = Nereus._am_wide_frame(full, 1.5)
        full_rel = plot_relastrom_timeseries(chains, params, data; n_draws = 0)
        full_track = _exclusion_labeled_plots(first(_exclusion_axes(full_rel)))["Best fit"][1][]

        @testset "Unknown keys preserve the default scene" begin
            Nereus.PLOT_EXCLUDE_INSTRUMENTS[] = Set(["UNKNOWN"])
            same = scene()
            @test same.zoom == full.zoom
            @test Nereus._am_wide_frame(same, 1.5) == full_frame
            @test same.relative.groups == full.relative.groups
        end

        @testset "Hidden Gaia leaves Hipparcos as the only plotted mission" begin
            Nereus.PLOT_IAD_KEYS[] = ["HIP_RAW", "GAIA_RAW"]
            Nereus.PLOT_EXCLUDE_INSTRUMENTS[] = Set(["GAIA_RAW", "HIDDEN_IMG", "RV_RAW"])
            shown = scene()
            @test shown.visible == [true, false]
            @test shown.zoom == 0
            @test Nereus._am_gaia_frame_mission(shown) == 0
            @test Nereus._am_zoom_frame(shown, 1.5) === nothing
            hip_frame = Nereus._am_sky_frame(shown, [1]; bars = false)
            orbit_frame = Nereus._orbit_square(shown.x_t, shown.y_t, 1.5)
            width(f) = f[2] - f[1]
            @test Nereus._am_wide_frame(shown, 1.5) ==
                  (width(hip_frame) <= width(orbit_frame) ? hip_frame : orbit_frame)
            @test shown.x_t == full.x_t && shown.y_t == full.y_t
            @test shown.xn == full.xn && shown.yn == full.yn
            @test shown.oc == full.oc
            for plot in (plot_astrometry_model, plot_epoch_astrometry_orbit)
                fig = plot(chains, params, data; n_track = 70)
                axes = _exclusion_axes(fig)
                @test length(axes) == 2
                sky = first(axes)
                labels = _exclusion_labeled_plots(sky)
                @test haskey(labels, "Hipparcos IAD")
                @test haskey(labels, "VISIBLE_IMG")
                @test !haskey(labels, "Gaia epoch astrometry")
                @test !haskey(labels, "HIDDEN_IMG")
                segments = [p for p in sky.scene.plots if p isa LineSegments]
                # A single dashed link per visible relative row, alongside
                # Hipparcos's links and abscissa bars.
                @test sort([length(p[1][]) for p in segments]) == [4, 40, 40]
            end
            sky_fig = plot_orbit_skyplane(chains, params, data; n_draws = 0)
            @test !any(x -> x isa Colorbar, sky_fig.content)
            sky_labels = _exclusion_labeled_plots(first(_exclusion_axes(sky_fig)))
            @test !haskey(sky_labels, "RV_RAW")
            @test haskey(sky_labels, "VISIBLE_IMG")
            residuals = plot_relastrom_residuals(chains, params, data)
            labels = _exclusion_labeled_plots(first(_exclusion_axes(residuals)))
            @test Set(keys(labels)) == Set(["VISIBLE_IMG"])
            @test length(labels["VISIBLE_IMG"][1][]) == 2
        end

        @testset "Visible Gaia frames the orbit without a zoom panel" begin
            Nereus.PLOT_EXCLUDE_INSTRUMENTS[] = Set(["HIP_RAW"])
            shown = scene()
            @test shown.visible == [false, true]
            @test shown.zoom == 0
            @test Nereus._am_gaia_frame_mission(shown) == 2
        end

        @testset "All astrometry points excluded" begin
            Nereus.PLOT_IAD_KEYS[] = String[]
            Nereus.PLOT_EXCLUDE_INSTRUMENTS[] = Set(["Hipparcos", "Gaia", "HIDDEN_IMG", "VISIBLE_IMG"])
            for plot in (plot_astrometry_model, plot_epoch_astrometry_orbit)
                fig = plot(chains, params, data; n_track = 70, figsize = (460, 460))
                @test !isempty(colorbuffer(fig))
                ax = first(_exclusion_axes(fig))
                @test length(_exclusion_axes(fig)) == 1
                @test !any(p -> p isa LineSegments, ax.scene.plots)
                @test Set(keys(_exclusion_labeled_plots(ax))) == Set(["Best fit", "Periastron", "Barycentre"])
            end
            iad_fig = plot_iad_residuals(chains, params, data; figsize = (460, 460))
            @test !isempty(colorbuffer(iad_fig))
            @test !any(x -> x isa Colorbar, iad_fig.content)
            @test all(ax -> !any(p -> p isa Scatter, ax.scene.plots), _exclusion_axes(iad_fig))

            rel_fig = plot_relastrom_residuals(chains, params, data; figsize = (460, 460))
            @test !isempty(colorbuffer(rel_fig))
            @test all(ax -> isempty(_exclusion_labeled_plots(ax)), _exclusion_axes(rel_fig))

            model = plot_relastrom_timeseries(chains, params, data; n_draws = 0, figsize = (460, 460))
            @test !isempty(colorbuffer(model))
            @test Set(keys(_exclusion_labeled_plots(first(_exclusion_axes(model))))) == Set(["Best fit"])
            @test _exclusion_labeled_plots(first(_exclusion_axes(model)))["Best fit"][1][] == full_track
        end

        @testset "All relative astrometry points and the model are absent" begin
            Nereus.PLOT_EXCLUDE_INSTRUMENTS[] = Set(["HIDDEN_IMG", "VISIBLE_IMG"])
            bad = deepcopy(chains)
            bad.value.data[:, findfirst(==("a_k1"), params.layout.unfrozen_names), :] .= 0
            fig = plot_relastrom_timeseries(bad, params, data; n_draws = 0, figsize = (460, 460))
            @test !isempty(colorbuffer(fig))
            @test all(ax -> isempty(_exclusion_labeled_plots(ax)), _exclusion_axes(fig))
        end
    finally
        Nereus.PLOT_EXCLUDE_INSTRUMENTS[] = old
        Nereus.PLOT_IAD_KEYS[] = old_iad_keys
    end
end
