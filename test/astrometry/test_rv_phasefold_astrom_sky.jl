# The RV phase fold over the astrometry_model sky panel (one figure per
# companion): built for a synthetic RV + two-mission IAD fit in both colourings,
# and the expected files written.

using Nereus, Test, Random, MCMCChains, Statistics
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

@testset "relative astrometry instrument legends across all figures" begin
    rel = RelAstromData(t = [56900.0, 57300.0, 58000.0, 58700.0],
        ra_off = [100.0, 101.0, 98.0, 96.0], dec_off = [-40.0, -42.0, -45.0, -48.0],
        ra_err = fill(0.5, 4), dec_err = fill(0.7, 4),
        instrument = ["SPHERE_RAW", "NACO_RAW", "SPHERE_RAW", "NACO_RAW"])
    target, chains = _rvsky_target(; relAST = rel)
    scene = Nereus._astrometry_model_scene(chains, target.params, target.data, 1)
    @test length(unique(vcat(scene.cols, [g.color for g in scene.relative.groups]))) == 4
    old_names = copy(Nereus.INSTRUMENT_NAMES[])
    try
        Nereus.INSTRUMENT_NAMES[] = Dict("SPHERE_RAW" => "SPHERE", "NACO_RAW" => "NACO")
        for plotter in (plot_orbit_skyplane, plot_relastrom_timeseries,
                        plot_relastrom_residuals, plot_astrometry_model,
                        plot_epoch_astrometry_orbit, plot_rv_phasefold_astrom_sky)
            kwargs = plotter in (plot_relastrom_residuals, plot_astrometry_model,
                                 plot_epoch_astrometry_orbit) ? (;) : (; n_draws = 2)
            fig = plotter(chains, target.params, target.data; kwargs...)
            panels = 0
            for ax in filter(x -> x isa Nereus.Axis, fig.content)
                series = [p for p in ax.scene.plots if haskey(p.attributes, :label) &&
                          p[:label][] in ("SPHERE", "NACO")]
                isempty(series) && continue
                panels += 1
                @test sort([p[:label][] for p in series]) == ["NACO", "SPHERE"]
                @test all(length(p[1][]) == 2 for p in series)
                @test series[1][:marker][] != series[2][:marker][]
                @test series[1][:color][] != series[2][:color][]
            end
            @test panels > 0
            legends = filter(x -> x isa Nereus.Legend, fig.content)
            @test any(legends) do legend
                labels = [entry.label[] for (_, entries) in legend.entrygroups[]
                          for entry in entries]
                count(==("SPHERE"), labels) == 1 && count(==("NACO"), labels) == 1
            end
        end
        # The series are keyed before display-name mapping; filtering a planet
        # must not mix its rows with another companion or renumber its style.
        groups = Nereus._relast_plot_groups(target.data.relastrom, [2, 4])
        @test length(groups) == 1
        @test only(groups).label == "NACO"
        @test only(groups).indices == [1, 2]
    finally
        Nereus.INSTRUMENT_NAMES[] = old_names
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
        if cb === :bjd
            @test only(c for c in fig.content if c isa Nereus.Makie.Colorbar).label[] == "BJD (d)"
            leg = first(c for c in fig.content if c isa Nereus.Legend)
            entries = [e for (_, es) in leg.entrygroups[] for e in es]
            @test all(e -> only(e.elements).attributes[:markercolor][] isa Vector, entries)
            rvax = first(c for c in fig.content if c isa Nereus.Axis)
            points = [p for p in rvax.scene.plots if p isa Nereus.Makie.Scatter &&
                      p.color[] isa Vector{<:Real}]
            @test length(points) == length(entries)
            for (entry, p) in zip(entries, points)
                el = only(entry.elements)
                @test el.attributes[:alpha][] == p.alpha[]
                @test all(c -> Float32(c) in p.color[], el.attributes[:markercolor][])
            end
        end
        files = readdir(joinpath(dir, "models"))
        @test "rv_phasefold_astrom_sky_K1.png" in files
        @test "rv_phasefold_astrom_sky_K1_gaia.png" in files
        # The combined panel shares the exact RV grid and envelopes, including
        # periastron registration and the pointwise posterior median.
        rvfig = plot_rv_phasefold(chains, target.params, target.data;
                                  planet=1, color_by=cb, n_draws=50)
        Mk = Nereus.CairoMakie.Makie
        rvax = first(c for c in rvfig.content if c isa Nereus.Axis)
        jointax = first(c for c in fig.content if c isa Nereus.Axis)
        rb = [p for p in rvax.scene.plots if p isa Mk.Band]
        jb = [p for p in jointax.scene.plots if p isa Mk.Band]
        @test length(rb) == length(jb) == 3
        for (r,j) in zip(rb,jb), side in 1:2
            @test r[side][] == j[side][]
        end
    end
    @test_throws ArgumentError plot_rv_phasefold_astrom_sky(chains, target.params,
                                   target.data; color_by = :phase)
    @test "rv_phasefold_astrom_sky" in Nereus._KNOWN_PLOTS
end

@testset "sky orbit time colour has units and a matching legend" begin
    target, chains = _rvsky_target()
    fig = plot_orbit_skyplane(chains, target.params, target.data; n_draws = 2)
    cb = only(c for c in fig.content if c isa Nereus.Makie.Colorbar)
    @test endswith(cb.label[], " (d)")
    ax = first(c for c in fig.content if c isa Nereus.Axis)
    leg = only(c for c in fig.content if c isa Nereus.Legend)
    for (_, entries) in leg.entrygroups[], entry in entries
        series = [p for p in ax.scene.plots if p isa Nereus.Makie.Scatter &&
                  p.color[] isa Vector{<:Real} && haskey(p.attributes, :label) &&
                  (p.label[] isa Pair ? first(p.label[]) : p.label[]) == entry.label[]]
        isempty(series) && continue
        p = only(series)
        colours = only(entry.elements).attributes[:markercolor][]
        @test colours isa Vector
        @test all(c -> Float32(c) in p.color[], colours)
    end
end

@testset "relative astrometry scaled onto the reflex orbit" begin
    rel_t = [56900.0, 57300.0, 58000.0, 58700.0]
    # Synthetic companion: measurements on one known physical orbit.
    target0, chains = _rvsky_target(; relAST = RelAstromData(t = rel_t,
        ra_off = zeros(4), dec_off = zeros(4), ra_err = fill(0.5, 4),
        dec_err = fill(0.7, 4), corr = zeros(4)))
    theta = Nereus._theta_from_chain_row(chains, target0.params, 1)
    orb, _ = Nereus._planet_orbit(theta, 1, Nereus.astrom_M_pri(theta),
                                 Nereus.astrom_plx(theta), target0.data.t_ref)
    rel_pts = [Nereus.relastrom_offset(orb, t) for t in target0.data.relastrom.t]
    rel = RelAstromData(t = rel_t, ra_off = first.(rel_pts), dec_off = last.(rel_pts),
        ra_err = fill(0.5, 4), dec_err = fill(0.7, 4), corr = zeros(4))
    target, chains = _rvsky_target(; relAST = rel)
    S = Nereus._astrometry_model_scene(chains, target.params, target.data, 1)
    R = S.relative
    @test R !== nothing
    # Relative points and errors use the same physical draw and photocentre
    # scaling as the curve, including its mass and parallax.
    draw = Nereus._theta_from_chain_row(chains,target.params,S.sky_draw_idx)
    orb,Ms = Nereus._planet_orbit(draw,1,astrom_M_pri(draw),astrom_plx(draw),target.data.t_ref)
    pts = [Nereus.star_reflex_offset(orb,t,Ms) for t in target.data.relastrom.t]
    @test R.xm ≈ first.(pts)
    @test R.ym ≈ last.(pts)
    @test R.xn ≈ R.factor .* rel.ra_off
    @test R.yn ≈ R.factor .* rel.dec_off
    # factor = -(B - β) for this dark companion: opposite sign, |f| < 1.
    @test R.factor < 0 && abs(R.factor) < 1
    @test R.σx ≈ abs(R.factor) .* rel.ra_err
    mktempdir() do dir
        fig = plot_rv_phasefold_astrom_sky(chains, target.params, target.data;
                                           n_draws = 5, output = dir)
        axes_ = [c for c in fig.content if c isa Nereus.Axis]
        @test length(axes_) == 3      # RV, RV residuals, sky: no extra panel
        # The RV fold is the sky orbit's own draw, in its own phase frame, and
        # the standalone fold picks that same draw.
        rvline = only(p for p in axes_[1].scene.plots if p isa Nereus.Makie.Lines)
        phl = first.(Tuple.(rvline[1][]))
        t0d = Nereus._fold_epoch(draw, target.data, 1)
        @test last.(Tuple.(rvline[1][])) ≈ Nereus.compute_rv_model_planet(draw, target.data,
                                               t0d .+ phl .* planet_P(draw, 1), 1)
        ref, pool = Nereus._fold_reference(chains, target.params, 1)
        @test Nereus._fold_band(chains, target.params, target.data, ref, 1, pool,
                                Nereus._rv_fold_phase_grid(ref, 1); n_draws = 5).line_draw ==
              S.sky_draw_idx
        sky = last(axes_)
        lab = [p for p in sky.scene.plots if haskey(p.attributes, :label) &&
               p[:label][] == "Relative astrometry"]
        @test length(lab) == 1
        @test first.(Tuple.(only(lab)[1][])) ≈ R.xn
    end
    # Without relative data the scene carries nothing extra.
    t2, c2 = _rvsky_target()
    @test Nereus._astrometry_model_scene(c2, t2.params, t2.data, 1).relative === nothing
end
