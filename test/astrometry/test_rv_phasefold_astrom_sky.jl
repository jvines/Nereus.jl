# The RV phase fold over the astrometry_model sky panel (one figure per
# companion): built for a synthetic RV + two-mission IAD fit in both colourings,
# and the expected files written.

using Nereus, Test, Random, MCMCChains
using Nereus: IADData

function _rvsky_target(; seed = 5, relAST = nothing)
    rng = MersenneTwister(seed)
    t, psi, inst, σ = Float64[], Float64[], Int[], Float64[]
    for tk in sort(47900.0 .+ 1150 .* rand(rng, 30))          # Hipparcos-like
        ψ = 2π * rand(rng)
        for c in 0:1
            push!(t, tk); push!(psi, ψ + 2e-3 * c); push!(inst, 1); push!(σ, 1.5)
        end
    end
    for tk in sort(56900.0 .+ 1800 .* rand(rng, 30))          # Gaia-like
        ψ = 2π * rand(rng)
        for c in 0:8
            push!(t, tk + c * 5.6e-5); push!(psi, ψ); push!(inst, 2); push!(σ, 0.08)
        end
    end
    n = length(t)
    plxf = sin.(2π .* (t .- 57000.0) ./ 365.25 .- psi)
    pmf  = (t .- 57388.5) ./ 365.25
    iad = IADData(t = t, abscissa = zeros(n), abscissa_err = σ, psi = psi,
                  parallax_factor = plxf, pm_factor = pmf, inst = inst,
                  ref_params = [ntuple(_ -> 0.0, 5) for _ in 1:2],
                  abscissa_kind = fill(:absolute, 2))
    # RVs on full BJD, two instruments.
    P_d = 365.25 * sqrt(2.4^3 / 0.655)
    t_rv = sort(2_456_000.0 .+ 3000 .* rand(rng, 30))
    rv_of(tt) = 300 .* sin.(2π .* tt ./ P_d) .+ 3 .* randn(rng, length(tt))
    rv = (HARPS = (data = (t = t_rv[1:15], rv = rv_of(t_rv[1:15]), rv_err = fill(3.0, 15)),
                   sigma = LogUniformPrior(0.1, 10.0)),
          FEROS = (data = (t = t_rv[16:30], rv = rv_of(t_rv[16:30]), rv_err = fill(5.0, 15)),
                   sigma = LogUniformPrior(0.1, 10.0)))
    pl = (a = LogUniformPrior(0.3, 6.0), M_sec = LogUniformPrior(0.001, 0.05),
          sesinw = UniformPrior(-1.0, 1.0), secosw = UniformPrior(-1.0, 1.0),
          inc = SinePrior(), Omega = UniformPrior(0.0, 2pi),
          Mo = UniformPrior(0.0, 2pi))
    target = build_target(M_pri = 0.644, planets = (b = pl,), rv = rv, iad = iad,
                          iad_names = String[], relAST = relAST,
                          plx = NormalPrior(13.6, 0.02), M_s = 0.644)
    truth = Dict("a_k1" => 2.4, "M_sec_k1" => 0.011, "sesinw_k1" => 0.45,
                 "secosw_k1" => 0.3, "inc_k1" => 2.1, "Omega_k1" => 3.0,
                 "Mo_k1" => 1.0, "plx" => 13.6)
    nm = target.params.layout.unfrozen_names
    val(x) = get(truth, x, startswith(x, "sigma") || startswith(x, "jitter") ? 1.0 : 0.0)
    arr = zeros(60, length(nm) + 1, 1)
    for i in 1:60, (j, x) in enumerate(nm)
        arr[i, j, 1] = val(x) * (i == 1 ? 1.0 : 1 + 0.01 * randn(rng))
    end
    arr[:, end, 1] .= -(1:60)
    return target, Chains(arr, vcat(Symbol.(nm), :lp))
end

_rvsky_axes(fig) = [c for c in fig.content if c isa Nereus.Axis]
_rvsky_labelled(ax, label) = [p for p in ax.scene.plots
    if haskey(p.attributes, :label) && p[:label][] == label]

# Reproduce the original two-panel layout independently of the optional panel.
function _rvsky_original(chains, params, data; n_draws = 5)
    S = Nereus._astrometry_model_scene(chains, params, data, 1)
    Nereus.with_theme(Nereus.nereus_theme()) do
        fig = Nereus.Figure(; size = (1000, 1750))
        plot_rv_phasefold(chains, params, data; planet = 1, n_draws = n_draws,
                          _into = (fig, fig[1, 1]))
        ax = Nereus._am_sky_axis(fig[2, 1])
        Nereus._am_draw_sky!(ax, S, collect(1:S.n_inst);
            frame = Nereus._am_wide_frame(S, 1.5),
            box = Nereus._am_zoom_frame(S, 1.5),
            linewidth = Nereus._am_wide_linewidth(S))
        Nereus._am_legend!(fig[3, 1], ax; nbanks = 2)
        Nereus.rowsize!(fig.layout, 1, Nereus.Makie.Relative(0.40))
        fig
    end
end

@testset "rv_phasefold_astrom_sky" begin
    target, chains = _rvsky_target()
    for cb in (:instrument, :bjd)
        dir = mktempdir()
        fig = plot_rv_phasefold_astrom_sky(chains, target.params, target.data;
                                           planet_idx = 1, color_by = cb,
                                           n_draws = 50, output = dir)
        @test !isempty(fig.content)
        files = readdir(joinpath(dir, "models"))
        @test "rv_phasefold_astrom_sky_K1.png" in files
        @test "rv_phasefold_astrom_sky_K1_gaia.png" in files
    end
    @test_throws ArgumentError plot_rv_phasefold_astrom_sky(chains, target.params,
                                   target.data; color_by = :phase)
    @test "rv_phasefold_astrom_sky" in Nereus._KNOWN_PLOTS
end

@testset "RV fold and sky orbit: relative astrometry" begin
    @testset "no relative astrometry preserves the two-panel image" begin
        target, chains = _rvsky_target()
        Random.seed!(42)
        original = _rvsky_original(chains, target.params, target.data)
        Random.seed!(42)
        fig = plot_rv_phasefold_astrom_sky(chains, target.params, target.data; n_draws = 5)
        # The RV panel includes its own residual axis: two panels, three axes.
        @test length(_rvsky_axes(fig)) == 3
        @test all(isempty(_rvsky_labelled(ax, "Relative astrometry"))
                  for ax in _rvsky_axes(fig))
        @test Nereus.CairoMakie.colorbuffer(fig) == Nereus.CairoMakie.colorbuffer(original)
        S = Nereus._astrometry_model_scene(chains, target.params, target.data, 1)
        standalone = Nereus._am_sky_figure(S, 1:S.n_inst;
                                          frame = Nereus._am_wide_frame(S, 1.5))
        @test length(_rvsky_axes(standalone)) == 1
    end

    @testset "relative data, orbit, errors and epoch connectors are drawn" begin
        rel = RelAstromData(t = [56900.0, 57300.0, 58000.0],
            ra_off = [20.0, 15.0, -10.0], dec_off = [-5.0, 10.0, 15.0],
            ra_err = [0.5, 0.8, 1.0], dec_err = [0.7, 0.6, 0.9],
            corr = [0.4, 0.0, -0.3])
        target, chains = _rvsky_target(; relAST = rel)
        S = Nereus._astrometry_model_scene(chains, target.params, target.data, 1)
        R = S.relative
        @test R !== nothing
        theta = Nereus._theta_best_lp(chains, target.params)
        orb, _ = Nereus._planet_orbit(theta, 1, Nereus.astrom_M_pri(theta),
                                     Nereus.astrom_plx(theta), target.data.t_ref)
        model = [Nereus.relastrom_offset(orb, t) for t in target.data.relastrom.t]
        @test R.xm ≈ first.(model)
        @test R.ym ≈ last.(model)
        @test collect(R.peri) ≈ collect(Nereus.relastrom_offset(orb, S.tp))
        # Relative astrometry keeps the companion-host scale, not the photocentre's.
        @test maximum(abs, R.x_t) > 10 * maximum(abs, S.x_t)
        @test R.xn == rel.ra_off && R.yn == rel.dec_off
        @test R.σx == rel.ra_err && R.σy == rel.dec_err
        for insts in (collect(1:S.n_inst), [S.zoom])
            standalone = Nereus._am_sky_figure(S, insts;
                                              frame = Nereus._am_wide_frame(S, 1.5))
            @test length(_rvsky_axes(standalone)) == 2
            @test count(a -> !isempty(_rvsky_labelled(a, "Relative astrometry")),
                        _rvsky_axes(standalone)) == 1
        end

        mktempdir() do dir
            fig = plot_rv_phasefold_astrom_sky(chains, target.params, target.data;
                                              n_draws = 5, output = dir)
            @test length(_rvsky_axes(fig)) == 4     # three panels plus RV residuals
            ax = only(a for a in _rvsky_axes(fig)
                      if !isempty(_rvsky_labelled(a, "Relative astrometry")))
            pts = only(_rvsky_labelled(ax, "Relative astrometry"))[1][]
            @test first.(Tuple.(pts)) ≈ rel.ra_off
            @test last.(Tuple.(pts)) ≈ rel.dec_off
            @test length(_rvsky_labelled(ax, "Best fit")) == 1
            @test length(_rvsky_labelled(ax, "Host star")) == 1
            @test length(_rvsky_labelled(ax, "Periastron")) == 1
            @test ax.xreversed[]
            bars = [p for p in ax.scene.plots if p isa Nereus.Makie.Errorbars]
            @test length(bars) == 2
            connectors = only(p for p in ax.scene.plots if p isa Nereus.Makie.LineSegments)
            ends = connectors[1][]
            @test length(ends) == 2 * length(rel.t)
            for j in eachindex(rel.t)
                @test collect(ends[2j - 1]) ≈ [R.xm[j], R.ym[j]] rtol = 1e-6
                @test collect(ends[2j]) ≈ [rel.ra_off[j], rel.dec_off[j]] rtol = 1e-6
            end
            @test isfile(joinpath(dir, "models", "rv_phasefold_astrom_sky_K1.png"))
            @test isfile(joinpath(dir, "models", "rv_phasefold_astrom_sky_K1_gaia.png"))
            plot_astrometry_model(chains, target.params, target.data; output = dir)
            @test isfile(joinpath(dir, "models", "astrometry_model_K1_sky.png"))
            @test isfile(joinpath(dir, "models", "astrometry_model_K1_sky_gaia.png"))
        end

        # Rows belonging to another companion must not add a panel to this one.
        target.data.relastrom.planet_idx .= 2
        @test Nereus._astrometry_model_scene(chains, target.params, target.data, 1).relative === nothing
        fig = plot_rv_phasefold_astrom_sky(chains, target.params, target.data; n_draws = 5)
        @test length(_rvsky_axes(fig)) == 3
    end

    @testset "relative units follow the orbit span, strictly above 2000 mas" begin
        for (span, unit) in ((0.1, "mas"), (1999.0, "mas"), (2000.0, "mas"),
                             (2001.0, "arcsec"))
            for vertical in (false, true)
                x = vertical ? [0.0, 0.0] : [-span / 2, span / 2]
                y = vertical ? [-span / 2, span / 2] : [0.0, 0.0]
                R = (; x_t = x, y_t = y)
                fig = Nereus.Figure()
                ax = Nereus._am_sky_axis(fig[1, 1])
                @test Nereus._am_relative_units!(ax, R) == unit
                @test ax.ylabel[] == "Δδ ($unit)"
                if unit == "arcsec"
                    @test ax.xtickformat[]([0.0, 1000.0, 2000.0]) ==
                          Nereus._scaled_ticklabels(1.0)([0.0, 1.0, 2.0])
                    @test ax.ytickformat[]([0.0, 1000.0, 2000.0]) ==
                          Nereus._scaled_ticklabels(1.0)([0.0, 1.0, 2.0])
                end
            end
        end
    end
end
