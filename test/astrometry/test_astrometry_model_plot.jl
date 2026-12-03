# The astrometry model figure: the reflex orbit on the sky with the epoch
# astrometry of every mission drawn as BINNED ABSCISSA LINES along their scan
# axes, a zoom on the most precise mission, and each mission's along-scan O−C
# against epoch -- astroEMPEROR's `astrometry_model`, with the catalogue layer
# (DR2/DR3 positions and proper-motion wedges, the GOST model) replaced by the
# intermediate astrometric data itself.
#
# Pinned here: missions are told apart by epoch; Hipparcos records of one
# satellite orbit, which differ in scan angle by a few 1e-3 rad, bin into one
# line while a real change of scan direction never does; the O−C drawn are the
# likelihood's own and vanish on noiseless data; the combined figure and every
# panel on its own are written; and the runner knows the figure by name.

using Nereus, Test, Random, MCMCChains, Statistics
using Nereus: IADData

# Two missions on one source. Instrument 1 is Hipparcos-like: ~1990-1993,
# 2-3 abscissa records per satellite orbit at scan angles a few 1e-3 rad apart,
# mas-level errors. Instrument 2 is Gaia-like: 2014-2019, field-of-view transits
# of 9 CCD abscissae at one scan angle. `gaia_only` drops instrument 1.
function _two_mission_target(; noise = true, seed = 5, gaia_only = false,
                               σ_hip = 1.5, σ_gaia = 0.08)
    rng = MersenneTwister(seed)
    t, psi, inst, σ = Float64[], Float64[], Int[], Float64[]
    if !gaia_only
        for tk in sort(47900.0 .+ 1150 .* rand(rng, 35))
            ψ = 2π * rand(rng)
            for c in 0:rand(rng, 1:2)
                push!(t, tk); push!(psi, ψ + 2e-3 * c); push!(inst, 1); push!(σ, σ_hip)
            end
        end
    end
    g = gaia_only ? 1 : 2
    for tk in sort(56900.0 .+ 1800 .* rand(rng, 40))
        ψ = 2π * rand(rng)
        for c in 0:8
            push!(t, tk + c * 5.6e-5); push!(psi, ψ); push!(inst, g); push!(σ, σ_gaia)
        end
    end
    n = length(t)
    plxf = sin.(2π .* (t .- 57000.0) ./ 365.25 .- psi)
    pmf  = (t .- 57388.5) ./ 365.25
    n_inst = gaia_only ? 1 : 2
    iad = IADData(t = t, abscissa = zeros(n), abscissa_err = σ, psi = psi,
                  parallax_factor = plxf, pm_factor = pmf, inst = inst,
                  ref_params = [ntuple(_ -> 0.0, 5) for _ in 1:n_inst],
                  abscissa_kind = fill(:absolute, n_inst))
    pl = (a = LogUniformPrior(0.3, 6.0), M_sec = LogUniformPrior(0.001, 0.05),
          sesinw = UniformPrior(-1.0, 1.0), secosw = UniformPrior(-1.0, 1.0),
          inc = SinePrior(), Omega = UniformPrior(0.0, 2pi),
          Mo = UniformPrior(0.0, 2pi))
    target = build_target(M_pri = 0.644, planets = (b = pl,), iad = iad, iad_names = String[],
                          plx = NormalPrior(13.6, 0.02), M_s = 0.644)
    truth = Dict("a_k1" => 2.4, "M_sec_k1" => 0.011, "sesinw_k1" => 0.45,
                 "secosw_k1" => 0.3, "inc_k1" => 2.1, "Omega_k1" => 3.0,
                 "Mo_k1" => 1.0, "plx" => 13.6)
    theta = Theta{Float64}(target.params)
    for (k, v) in truth
        set_param!(theta, k, v)
    end
    _, orbs, M_secs = Nereus._iad_active_orbits(theta, 0.644, 13.6, target.data.t_ref)
    for j in 1:n
        reflex = Nereus.along_scan_projection(
            Nereus.star_reflex_offset(orbs[1], target.data.iad.t[j], M_secs[1])..., psi[j])
        zp = inst[j] == 1 ? (1.3, -0.7) : (-4.0, 2.5)
        target.data.iad.abscissa[j] = reflex + 13.6 * plxf[j] +
            zp[1] * sin(psi[j]) + zp[2] * cos(psi[j]) +
            40.0 * sin(psi[j]) * pmf[j] - 25.0 * cos(psi[j]) * pmf[j] +
            (noise ? σ[j] * randn(rng) : 0.0)
    end
    nm = target.params.layout.unfrozen_names
    rows = [[truth[x] for x in nm]]
    for _ in 1:5
        push!(rows, [truth[x] * (1 + 0.05 * randn(rng)) for x in nm])
    end
    arr = zeros(length(rows), length(nm) + 1, 1)
    for (i, r) in enumerate(rows)
        arr[i, 1:length(nm), 1] = r
        arr[i, end, 1] = i == 1 ? 0.0 : -100.0 * i
    end
    return target, theta, Chains(arr, vcat(Symbol.(nm), :lp))
end

_am_files(dir) = isdir(joinpath(dir, "models")) ?
    sort(filter(f -> startswith(f, "astrometry_model"), readdir(joinpath(dir, "models")))) :
    String[]

@testset "astrometry model figure" begin

    @testset "missions are named by epoch" begin
        target, _, _ = _two_mission_target()
        iad = target.data.iad
        @test Nereus._iad_mission_names(iad) == ["Hipparcos", "Gaia"]
        @test Nereus._iad_mission_names(iad; names = ["HIP", "DR4"]) == ["HIP", "DR4"]
        @test_throws ArgumentError Nereus._iad_mission_names(iad; names = ["only one"])
        g, _, _ = _two_mission_target(gaia_only = true)
        @test Nereus._iad_mission_names(g.data.iad) == ["Gaia"]
        @test Nereus._bjd_to_jyear(51544.5) == 2000.0
        @test Nereus._bjd_to_jyear(57388.5) ≈ 2016.0
    end

    @testset "abscissae bin per epoch within a scan-angle tolerance" begin
        target, _, _ = _two_mission_target()
        iad = target.data.iad
        e = zeros(n_iad(iad))
        n_hip_epochs = length(unique(iad.t[iad.inst .== 1]))
        n_hip_recs   = count(==(1), iad.inst)
        @test n_hip_recs > n_hip_epochs
        # The default tolerance is one Gaia FoV transit's: Hipparcos records of
        # one orbit, 2e-3 rad apart, stay separate.
        strict = Nereus._iad_normal_points(iad, e, 0.01)
        @test count(==(1), strict.inst) > n_hip_epochs
        # The figure's tolerance bins them: one line per satellite orbit.
        loose = Nereus._iad_normal_points(iad, e, 0.01; psi_tol = 0.02)
        @test count(==(1), loose.inst) == n_hip_epochs
        @test count(==(2), loose.inst) == 40                 # one per FoV transit
        @test sum(loose.size) == n_iad(iad)
        # Binning shrinks the error bar as 1/√n and never mixes instruments.
        g = findfirst(i -> loose.inst[i] == 2, eachindex(loose.inst))
        @test loose.σ[g] ≈ 0.08 / sqrt(9)
    end

    @testset "default: one line per Gaia FoV transit; legend names the data" begin
        # The Gaia set has 40 field-of-view transits of 9 CCD abscissae each.
        target, _, chains = _two_mission_target()
        S = Nereus._astrometry_model_scene(chains, target.params, target.data, 1)
        @test count(==(2), S.iad.inst) == 9 * 40
        @test count(==(2), S.np.inst) == 40
        @test all(==(9), S.np.size[S.np.inst .== 2])
        # Hipparcos: one line per satellite orbit (its records a few 1e-3 rad apart)
        @test count(==(1), S.np.inst) == length(unique(S.iad.t[S.iad.inst .== 1]))
        for m in 1:2
            lab = Nereus._am_iad_label(S, m)
            @test !occursin("binned", lab)
            @test !occursin("(", lab)
            @test lab in ("Hipparcos IAD", "Gaia epoch astrometry")
        end
        # the figures take the same default
        for f in (Nereus.plot_astrometry_model, Nereus.plot_epoch_astrometry_orbit,
                  Nereus.plot_rv_phasefold_astrom_sky)
            @test :normal_point_gap in Base.kwarg_decl(first(methods(f)))
        end
        @test Nereus.IAD_NORMAL_POINT_GAP > 0
        # a Gaia-only fit: one line per transit too
        g, _, gch = _two_mission_target(gaia_only = true)
        Sg = Nereus._astrometry_model_scene(gch, g.params, g.data, 1)
        @test length(Sg.np.t) == 40 && all(==(9), Sg.np.size)
    end

    @testset "every CCD abscissa on request (normal_point_gap = 0)" begin
        target, _, chains = _two_mission_target()
        S = Nereus._astrometry_model_scene(chains, target.params, target.data, 1;
                                           normal_point_gap = 0.0)
        for m in 1:2
            @test count(==(m), S.np.inst) == count(==(m), S.iad.inst)
        end
        # the phase folds bin only on request
        for f in (Nereus.plot_rv_phasefold, Nereus.plot_pm_phasefold,
                  Nereus.plot_transit_phasefold, Nereus.plot_rv_phasefold_astrom_sky)
            @test :bin in Base.kwarg_decl(first(methods(f)))
        end
        kw = Nereus._kw_for(Nereus.plot_rv_phasefold, Dict{Symbol,Any}(:bin => true, :bin_target => 9))
        @test kw.bin === true && kw.bin_target == 9
    end

    @testset "what is drawn is the likelihood's O−C" begin
        target, theta, chains = _two_mission_target(noise = false)
        S = Nereus._astrometry_model_scene(chains, target.params, target.data, 1)
        @test S !== nothing
        @test S.oc ≈ Nereus._iad_oc(theta, target.data).oc atol = 1e-12
        # Noiseless data: every binned abscissa sits on the model orbit.
        @test maximum(abs, S.np.e) < 1e-6
        @test maximum(hypot.(S.xn .- S.xm, S.yn .- S.ym)) < 1e-6
        @test S.names == ["Hipparcos", "Gaia"]
        @test S.zoom == 2                       # the more precise mission

        # With noise the binned O−C scatter as their own error bars say.
        target, theta, chains = _two_mission_target()
        S = Nereus._astrometry_model_scene(chains, target.params, target.data, 1)
        for m in 1:2
            sel = S.np.inst .== m
            @test 0.5 < std(S.np.e[sel] ./ S.np.σ[sel]) < 1.5
        end
        # The binned abscissa is drawn AT model + (O−C)·u, along the scan axis.
        g = 1
        @test S.xn[g] ≈ S.xm[g] + S.np.e[g] * S.np.ux[g]
        @test S.yn[g] ≈ S.ym[g] + S.np.e[g] * S.np.uy[g]
    end

    @testset "panel (a) is framed on the orbit, not on the abscissae" begin
        # Hipparcos abscissae scatter by milliarcseconds about a sub-mas orbit.
        # Framing every one of them left the orbit a speck in the middle of
        # the panel that is supposed to show it. The frame follows the orbit,
        # up to `orbit_frame` of its extent, and the lines run off the edge.
        inside(f, x, y) = f[1] <= x <= f[2] && f[3] <= y <= f[4]
        within(f, z) = f[1] <= z[1] && z[2] <= f[2] && f[3] <= z[3] && z[4] <= f[4]
        extent(S) = max(maximum(S.x_t) - minimum(S.x_t), maximum(S.y_t) - minimum(S.y_t))

        # the model orbit and the barycentre in view with `m` orbit extents to spare
        orbit_in(f, S, m) = let ext = extent(S), d = m * ext
            all(f[1] + d <= x <= f[2] - d && f[3] + d <= y <= f[4] - d
                for (x, y) in zip([S.x_t; 0.0], [S.y_t; 0.0]))
        end
        target, _, chains = _two_mission_target()
        S = Nereus._astrometry_model_scene(chains, target.params, target.data, 1)
        @test S.names == ["Hipparcos", "Gaia"] && S.names[S.zoom] == "Gaia"

        # Gaia in the fit (the zoom mission): the frame follows the orbit as in a
        # Gaia-only fit. The whole model orbit is in view with margin, the frame
        # is never wider than the orbit square or the Gaia centres need, and
        # Hipparcos does not set it (its lines run off the edge).
        for of in (1.5, 2.5, 1e6)
            f = Nereus._am_wide_frame(S, of)
            @test f[2] - f[1] ≈ f[4] - f[3]                   # square
            @test orbit_in(f, S, Nereus._AM_ORBIT_MARGIN * (1 - 1e-9))
            gfr = Nereus._am_sky_frame(S, [S.zoom]; bars = false)
            ofr = Nereus._orbit_square(S.x_t, S.y_t, of)
            @test f[2] - f[1] <= max(min(gfr[2] - gfr[1], ofr[2] - ofr[1]),
                                     (1 + 2 * Nereus._AM_ORBIT_MARGIN) * extent(S)) * (1 + 1e-9)
        end
        f = Nereus._am_wide_frame(S, 2.5)
        @test f[2] - f[1] < Nereus._am_sky_frame(S, 1:S.n_inst; bars = false)[2] -
                            Nereus._am_sky_frame(S, 1:S.n_inst; bars = false)[1]
        hip_out = count(g -> S.np.inst[g] == 1 && !inside(f, S.xn[g], S.yn[g]),
                        eachindex(S.np.t))
        @test hip_out > 0
        # a Gaia frame tighter than the orbit is widened to hold it: Gaia centres
        # bunched on one side of the orbit never cut the rest of it off
        Scut = merge(S, (x_t = S.x_t .* 3, y_t = S.y_t .* 3))
        fc = Nereus._am_wide_frame(Scut, 1e6)
        @test orbit_in(fc, Scut, Nereus._AM_ORBIT_MARGIN * (1 - 1e-9))
        # a non-detection: the orbit far smaller than Gaia's scatter is framed on
        # the orbit, `orbit_frame` extents across
        tinyg = merge(S, (x_t = S.x_t .* 1e-3, y_t = S.y_t .* 1e-3))
        ftg = Nereus._am_wide_frame(tinyg, 2.5)
        @test ftg[2] - ftg[1] ≈ 2.5 * extent(tinyg)
        @test orbit_in(ftg, tinyg, 0.7)

        # the zoom panel (b) on Gaia: the same orbit frame, not Gaia's CCD scatter
        @test Nereus._am_zoom_frame(S, 2.5) == Nereus._am_wide_frame(S, 2.5)
        @test orbit_in(Nereus._am_zoom_frame(tinyg, 2.5), tinyg, 0.7)

        # A Gaia-only fit: the same rule, one mission.
        g, _, gch = _two_mission_target(gaia_only = true)
        Sg = Nereus._astrometry_model_scene(gch, g.params, g.data, 1)
        fg = Nereus._am_wide_frame(Sg, 2.5)
        @test orbit_in(fg, Sg, Nereus._AM_ORBIT_MARGIN * (1 - 1e-9))
        @test Nereus._am_gaia_frame_mission(Sg) == 1
        Sgc = merge(Sg, (x_t = Sg.x_t .* 3, y_t = Sg.y_t .* 3))
        @test orbit_in(Nereus._am_wide_frame(Sgc, 1e6), Sgc, Nereus._AM_ORBIT_MARGIN * (1 - 1e-9))
        @test Nereus._am_zoom_frame(Sg, 2.5) === nothing

        # No Gaia (Hipparcos and another mission): the frame is a square
        # `orbit_frame` orbit extents on a side, never wider than every centre
        # needs, and holds the frame of the zoom panel.
        Sh = merge(S, (names = ["Hipparcos", "HST"],))
        fh = Nereus._am_wide_frame(Sh, 2.5)
        @test fh[2] - fh[1] ≈ fh[4] - fh[3]
        @test fh[2] - fh[1] ≈ 2.5 * extent(Sh)
        @test all(inside(fh, x, y) for (x, y) in zip(Sh.x_t, Sh.y_t))
        @test inside(fh, 0.0, 0.0)
        @test within(fh, Nereus._am_sky_frame(Sh, [Sh.zoom]; bars = true))
        @test Nereus._am_wide_frame(Sh, 1e6) == Nereus._am_sky_frame(Sh, 1:Sh.n_inst; bars = false)
        @test Nereus._am_zoom_frame(Sh, 2.5) == Nereus._am_sky_frame(Sh, [Sh.zoom]; bars = true)
        tiny = merge(Sh, (x_t = Sh.x_t .* 1e-3, y_t = Sh.y_t .* 1e-3))
        ft = Nereus._am_wide_frame(tiny, 2.5)
        @test within(ft, Nereus._am_sky_frame(tiny, [tiny.zoom]; bars = true))
        @test ft[2] - ft[1] ≈ ft[4] - ft[3]

        # The keyword reaches the figure.
        out = mktempdir()
        plot_astrometry_model(chains, target.params, target.data; output = out,
                              orbit_frame = 1.5, panels = false)
        @test _am_files(out) == ["astrometry_model_K1.png"]
        @test_throws ArgumentError plot_astrometry_model(chains, target.params,
            target.data; orbit_frame = 0.5)
    end

    @testset "combined figure and every panel on its own" begin
        target, _, chains = _two_mission_target()
        out = mktempdir()
        plot_astrometry_model(chains, target.params, target.data; output = out)
        @test _am_files(out) == ["astrometry_model_K1.png",
                                 "astrometry_model_K1_oc_gaia.png",
                                 "astrometry_model_K1_oc_hipparcos.png",
                                 "astrometry_model_K1_sky.png",
                                 "astrometry_model_K1_sky_gaia.png"]
        # panels = false: the combined figure alone.
        out2 = mktempdir()
        plot_astrometry_model(chains, target.params, target.data; output = out2,
                              panels = false)
        @test _am_files(out2) == ["astrometry_model_K1.png"]

        # One mission: there is nothing to zoom on, so no zoom panel.
        g, _, gch = _two_mission_target(gaia_only = true)
        out3 = mktempdir()
        plot_astrometry_model(gch, g.params, g.data; output = out3)
        @test _am_files(out3) == ["astrometry_model_K1.png",
                                  "astrometry_model_K1_oc_gaia.png",
                                  "astrometry_model_K1_sky.png"]
    end

    @testset "sky panels keep East to the left" begin
        sky(fig) = [c for c in fig.content
                    if c isa Nereus.Axis && occursin("ΔRA", string(c.xlabel[]))]
        target, _, chains = _two_mission_target()
        fig = plot_astrometry_model(chains, target.params, target.data)
        @test length(sky(fig)) == 2            # (a) and the zoom
        @test all(a -> a.xreversed[], sky(fig))
        g, _, gch = _two_mission_target(gaia_only = true)
        fig = plot_astrometry_model(gch, g.params, g.data)
        @test length(sky(fig)) == 1
        @test all(a -> a.xreversed[], sky(fig))
    end

    @testset "nothing to draw writes nothing" begin
        target, _, chains = _two_mission_target()
        out = mktempdir()
        # slot 2 does not exist
        plot_astrometry_model(chains, target.params, target.data; planet_idx = 2,
                              output = out)
        @test isempty(_am_files(out))
        # no IAD at all
        t = 2_460_000.0 .+ collect(0.0:5.0:300.0)
        rvt = build_target(
            planets = (b = (P = LogUniformPrior(4.0, 4.5), K = LogUniformPrior(10.0, 90.0),
                            sesinw = UniformPrior(-1.0, 1.0), secosw = UniformPrior(-1.0, 1.0),
                            Mo = UniformPrior(0.0, 2pi)),),
            rv = (SIM = (data = (t = t, rv = sin.(t .- 2_460_000.0), rv_err = fill(1.0, length(t))),
                         sigma = LogUniformPrior(0.5, 10.0)),))
        @test Nereus._astrometry_model_scene(chains, rvt.params, rvt.data, 1) === nothing
    end

    @testset "the runner knows it by name" begin
        target, _, chains = _two_mission_target()
        out = mktempdir()
        @test Nereus._dispatch_plot("astrometry_model", chains, target.params, target.data,
                                    out, Dict{Symbol,Any}()) == "models/astrometry_model_K*.png"
        @test length(_am_files(out)) == 5
        @test "astrometry_model" in Nereus._auto_plot_kinds(chains, target.params, target.data)
        @test "astrometry_model" in Nereus._KNOWN_PLOTS

        # plot_kwargs reach it: panels = false through the runner.
        out2 = mktempdir()
        cfg = Dict("output" => Dict("plots" => ["astrometry_model"],
                                    "plot_kwargs" => Dict("panels" => false),
                                    "show_progress" => false))
        made = Nereus._make_plots(cfg, chains, target.params, target.data, out2)
        @test made == ["models/astrometry_model_K*.png"]
        @test _am_files(joinpath(out2, "plots")) == ["astrometry_model_K1.png"]
    end
end

# The PPC summary's IAD χ²/N is the residual panel's: χ²_min/N of the
# likelihood at the max-lp draw, per mission and over both, and an
# astrometry-only fit gets it without the RV/photometry PPC.
@testset "ppc summary — IAD χ²/N per mission" begin
    target, theta, chains = _two_mission_target()
    params, data = target.params, target.data
    fit = Nereus._iad_fit_summary(chains, params, data)
    oc = Nereus._iad_oc(theta, data)          # row 1, the max-lp draw, is theta
    z2 = (oc.oc ./ oc.σ) .^ 2
    inst = data.iad.inst
    @test fit["iad_n"] == length(z2)
    @test fit["iad_red_chi2_total"] ≈ sum(z2) / length(z2)
    per = fit["iad_red_chi2_per_inst"]
    @test sort(collect(keys(per))) == ["IAD1", "IAD2"]
    for m in 1:2
        @test per["IAD$m"] ≈ sum(z2[inst .== m]) / count(==(m), inst)
    end
    t1, _, c1 = _two_mission_target(; gaia_only = true)
    @test collect(keys(Nereus._iad_fit_summary(c1, t1.params, t1.data)[
        "iad_red_chi2_per_inst"])) == ["IAD"]
    @test 0.7 < fit["iad_red_chi2_total"] < 1.3   # noise at the quoted errors
    mktempdir() do dir
        summary = Dict{String, Any}()
        Nereus._run_ppc!(Dict("output" => Dict()), chains, params, data, dir, summary)
        @test summary["ppc"]["iad_red_chi2_total"] ≈ fit["iad_red_chi2_total"]
        @test isfile(joinpath(dir, "ppc.json"))
        @test !isfile(joinpath(dir, "ppc.png"))
    end
end
