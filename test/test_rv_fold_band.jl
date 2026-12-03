# The RV phase folds draw the model the data are fitted with, and the
# posterior spread where the data are; plot_rv_phasefold and the RV panel of
# plot_rv_astrom_phasefold draw the same fold.
#
# Each band draw used to be re-folded on its own conjunction and period. With
# a broad period (a long-period companion, HD 205577), draws that agree at the
# observed epochs disagree at a common phase, so the band was many times the
# models' spread at the data and its median, then the line, missed the points.
# The astrometric fold took an lp window instead (fake-tight) and put phase 0 at
# periastron, half a cycle from plot_rv_phasefold's conjunction. Now both
# evaluate the credible draws at the real times of the cycle centred on the
# data, draw the max-lp model as the line and fold on its conjunction.
#
# RV error bars are drawn as plot_rv_timeseries draws them: opaque, in the
# point's colour, for every instrument.

using Nereus, Test, Random, MCMCChains, Statistics
using CairoMakie: Axis
const _FMk = Nereus.CairoMakie.Makie

_fb_axes(fig) = [c for c in fig.content if c isa Axis]
_fb_xlab(ax) = string(ax.xlabel[])
_fb_ys(p, k) = [pt[2] for pt in p[k][]]
_fb_xs(p) = [pt[1] for pt in p[1][]]

# A relative orbit with RVs, HGCA and relAST: the companion of a joint fit.
function _fb_joint_target(; seed = 4, a = 4.0, M_sec = 0.001, σ = 0.05, plx = 20.0)
    rng = MersenneTwister(seed)
    pl = (a = LogUniformPrior(0.005, 40.0), M_sec = LogUniformPrior(0.0005, 0.5),
          sesinw = UniformPrior(-1.0, 1.0), secosw = UniformPrior(-1.0, 1.0),
          inc = SinePrior(), Omega = UniformPrior(0.0, 2pi), Mo = UniformPrior(0.0, 2pi))
    P_d = 365.25 * sqrt(a^3 / (1.0 + M_sec))
    t_rv = sort(55000.0 .+ 4 * P_d .* rand(rng, 24))
    rvdat = (t = t_rv .+ 2_400_000.5, rv = 5 .* sin.(2π .* t_rv ./ P_d) .+ randn(rng, 24),
             rv_err = fill(1.0, 24))
    hg = HGCAData(; epochs = mjd_epochs((1991.25, 2004.0, 2016.0)),
                  pmra = (0.0, 0.0, 0.0), pmdec = (0.0, 0.0, 0.0),
                  sigma_pmra = (0.5, 0.02, 0.05), sigma_pmdec = (0.5, 0.02, 0.05),
                  plx = plx, plx_err = 0.05, hip_id = 1)
    mk(relast) = build_target(M_pri = 1.0, planets = (b = pl,),
                              rv = (X = (data = rvdat, sigma = LogUniformPrior(0.1, 10.0)),),
                              relAST = relast, hgca = hg, plx = NormalPrior(plx, 0.05), M_s = 1.0)
    truth = Dict("a_k1" => a, "M_sec_k1" => M_sec, "sesinw_k1" => 0.3, "secosw_k1" => 0.2,
                 "inc_k1" => 1.1, "Omega_k1" => 2.0, "Mo_k1" => 1.0, "plx" => plx)
    t0 = mk(RelAstromData(t = [55000.0, 55001.0], ra_off = [0.0, 0.0], dec_off = [0.0, 0.0],
                          ra_err = [σ, σ], dec_err = [σ, σ]))
    θ = Theta{Float64}(t0.params)
    for (k, v) in truth
        set_param!(θ, k, v)
    end
    orb, _ = Nereus._planet_orbit(θ, 1, 1.0, plx, t0.data.t_ref)
    tr = sort(55000.0 .+ 4 * P_d .* rand(rng, 12))
    off = [Nereus.relastrom_offset(orb, t) for t in tr]
    target = mk(RelAstromData(t = tr, ra_off = [o[1] + σ * randn(rng) for o in off],
                              dec_off = [o[2] + σ * randn(rng) for o in off],
                              ra_err = fill(σ, 12), dec_err = fill(σ, 12)))
    nm = target.params.layout.unfrozen_names
    nd = 400
    arr = zeros(nd, length(nm) + 1, 1)
    for i in 1:nd
        arr[i, 1:end-1, 1] = [get(truth, x, 1.0) * (1 + 0.01 * randn(rng)) for x in nm]
        arr[i, end, 1] = -10.0 - 0.01 * i + (i == 7 ? 20.0 : 0.0)   # draw 7 is the max-lp one
    end
    return target, Chains(arr, vcat(Symbol.(nm), :lp)), nm, arr
end

# A single planet whose period the data hardly constrain: they cover a third of
# a cycle around conjunction, and the draws keep that conjunction while their
# periods spread over ±30%.
function _fb_broad_period()
    rng = MersenneTwister(9)
    P0, Tc0 = 3000.0, 2_455_000.0
    t = sort(Tc0 .+ (rand(rng, 30) .- 0.5) .* (P0 / 3))
    data = Data(; t_rv = t, rv = zeros(30), rv_err = fill(2.0, 30), rv_inst = ones(Int, 30))
    params = Params(; parametrization = ParametrizationConfig(time = :Tc), max_kplanet = 1,
                    planet_modes = [RV_ONLY], instruments = InstrumentConfig(rv = ["HARPS"]),
                    data = data, M_s = 1.0)
    nm = params.layout.unfrozen_names
    nd = 3000
    arr = zeros(nd, length(nm) + 1, 1)
    for i in 1:nd
        v = Dict("P_k1" => P0 * (1 + 0.15 * randn(rng)), "K_k1" => 40.0 * (1 + 0.02 * randn(rng)),
                 "sesinw_k1" => 0.01 * randn(rng), "secosw_k1" => 0.01 * randn(rng),
                 "Tc_k1" => Tc0 + 5 * randn(rng), "gamma_HARPS" => 3 * randn(rng), "sigma_HARPS" => 1.0)
        arr[i, 1:end-1, 1] = [v[x] for x in nm]
        arr[i, end, 1] = -randexp(rng)
    end
    chains = Chains(arr, vcat(Symbol.(nm), :lp))
    θ = Theta{Float64}(params)
    for (j, x) in enumerate(nm)
        set_param!(θ, x, arr[1, j, 1])
    end
    data.rv .= rv_predictions(θ, data)[1] .+ 2 .* randn(rng, 30)
    return params, data, chains
end

@testset "RV fold bands and line" begin
    @testset "both folds: same phases, band and line" begin
        target, chains, nm, arr = _fb_joint_target()
        params, data = target.params, target.data
        fA = plot_rv_phasefold(chains, params, data; n_draws = 2000)
        fB = plot_rv_astrom_phasefold(chains, params, data; n_draws = 2000)
        axA = first(_fb_axes(fA))
        axB = first(a for a in _fb_axes(fB) if occursin("Phase", _fb_xlab(a)))

        # the same data point at the same phase and height in both
        sA = [p for p in axA.scene.plots if p isa _FMk.Scatter]
        sB = [p for p in axB.scene.plots if p isa _FMk.Scatter]
        ptsA = sort(reduce(vcat, [Tuple.(p[1][]) for p in sA]))
        ptsB = sort(reduce(vcat, [Tuple.(p[1][]) for p in sB]))
        @test length(ptsA) == length(ptsB) == length(data.t_rv)
        @test all(isapprox(a[1], b[1]; atol = 1e-9) && isapprox(a[2], b[2]; atol = 1e-6)
                  for (a, b) in zip(ptsA, ptsB))

        # the line: the max-lp model of the band draws, on the same phases
        lineA = only(p for p in axA.scene.plots if p isa _FMk.Lines && length(p[1][]) == 1000)
        lineB = only(p for p in axB.scene.plots if p isa _FMk.Lines && length(p[1][]) == 800)
        xA, yA = _fb_xs(lineA), _fb_ys(lineA, 1)
        xB, yB = _fb_xs(lineB), _fb_ys(lineB, 1)
        interp(x, y, xq) = [let j = clamp(searchsortedlast(x, q), 1, length(x) - 1)
                                y[j] + (y[j+1] - y[j]) * (q - x[j]) / (x[j+1] - x[j]) end for q in xq]
        @test maximum(abs.(interp(xA, yA, xB) .- yB)) < 1e-3 * (maximum(yB) - minimum(yB))

        # the bands: the same draws (`_fold_band_pool`), so the same up to Monte Carlo
        bA = [p for p in axA.scene.plots if p isa _FMk.Band]
        bB = [p for p in axB.scene.plots if p isa _FMk.Band]
        @test length(bA) == length(bB) == 3
        for k in 1:3
            wB = _fb_ys(bB[k], 2) .- _fb_ys(bB[k], 1)
            for side in 1:2
                d = interp(xA, _fb_ys(bA[k], side), xB) .- _fb_ys(bB[k], side)
                @test median(abs.(d)) < 0.15 * median(wB)
            end
        end
        @test Nereus._fold_band_pool(chains, params, 1)[1] ==
              Nereus._fold_reference(chains, params, 1)[2]

        # the line is draw 7's curve: the max-lp draw, the one the data are
        # de-trended with
        θ7 = Theta{Float64}(params)
        for (j, x) in enumerate(nm)
            set_param!(θ7, x, arr[7, j, 1])
        end
        @test 7 in Nereus._fold_band_pool(chains, params, 1)[1]
        P7 = planet_P(θ7, 1)
        t0 = Nereus._fold_epoch(θ7, data, 1)
        @test yA ≈ Nereus.compute_rv_model_planet(θ7, data, t0 .+ xA .* P7, 1)
        # phase 0 is conjunction in both: the sky colorbar says so
        cb = only(c for c in fB.content if c isa _FMk.Colorbar)
        @test cb.label[] == "Orbital phase (0 = conjunction)"
    end

    @testset "broad period: the band is the spread of the predictions at the data" begin
        params, data, chains = _fb_broad_period()
        ref = Nereus._fold_reference(chains, params, 1; credmass = 0.85)
        θ, pool = ref
        P, Tc = planet_P(θ, 1), Nereus._planet_Tc(θ, data, 1)
        φ = Nereus.phase_fold(data.t_rv, P, Tc)
        Random.seed!(1)
        fb = Nereus._fold_band(chains, params, data, θ, 1, pool, φ; n_draws = 3000)
        # every datum lies in the cycle centred on the data: the band is
        # evaluated at the observed epochs themselves
        @test fb.t ≈ data.t_rv
        # the spread of the draws' predictions of the points as plotted (RV
        # minus the reference's γ): planet curve plus the draw's own γ shift
        nuis = rv_predictions(θ, data)[1] .- Nereus.compute_rv_model_planet(θ, data, data.t_rv, 1)
        Mt = reduce(hcat, [rv_predictions(Nereus._theta_from_chain_row(chains, params, i), data)[1] .- nuis
                           for i in pool])'
        wt = [quantile(Mt[:, j], 0.8413) - quantile(Mt[:, j], 0.1587) for j in axes(Mt, 2)]
        wb = fb.band.hi1 .- fb.band.lo1
        @test all(abs.(wb .- wt) .<= 0.15 .* wt .+ 0.5)
        # the old per-draw fold compared the draws at a common phase of their
        # own orbits, not at the data: its band is no measure of that spread
        Random.seed!(1)
        old = Nereus.compute_ci_bands(chains, params, data, Tc .+ φ .* P; planet = 1,
                                      n_draws = 3000, pool = pool, fold_phase = φ)
        @test median(abs.((old.hi1 .- old.lo1) .- wt) ./ wt) > 0.5
        # and the line is the reference model at the data, the band's centre
        @test fb.line ≈ Nereus.compute_rv_model_planet(θ, data, data.t_rv, 1)
        @test all(fb.band.lo3 .<= fb.line .<= fb.band.hi3)
    end

    @testset "RV error bars: opaque, every instrument" begin
        opaque(p) = begin
            c = p.color[]
            a = p.alpha[]
            ok_c = c isa AbstractVector{<:Real} ? true :
                   c isa AbstractVector ? all(x -> _FMk.to_color(x).alpha == 1, c) :
                   _FMk.to_color(c).alpha == 1
            ok_c && a == 1 && p.linewidth[] == Nereus.ERRBAR_LW
        end
        # two instruments
        rng = MersenneTwister(2)
        n = 30
        t = sort(2_455_000.0 .+ 300 .* rand(rng, n))
        inst = [isodd(i) ? 1 : 2 for i in 1:n]
        data = Data(; t_rv = t, rv = 10 .* sin.(2π .* t ./ 23) .+ randn(rng, n),
                    rv_err = fill(1.5, n), rv_inst = inst)
        params = Params(; parametrization = ParametrizationConfig(time = :Mo), max_kplanet = 1,
                        planet_modes = [RV_ONLY], instruments = InstrumentConfig(rv = ["A", "B"]),
                        data = data, M_s = 1.0)
        nm = params.layout.unfrozen_names
        v = Dict("P_k1" => 23.0, "K_k1" => 10.0, "sesinw_k1" => 0.0, "secosw_k1" => 0.1,
                 "Mo_k1" => 0.3, "gamma_A" => 0.0, "gamma_B" => 0.0, "sigma_A" => 0.5, "sigma_B" => 0.5)
        arr = zeros(50, length(nm) + 1, 1)
        for i in 1:50
            arr[i, 1:end-1, 1] = [v[x] * (1 + 1e-3 * randn(rng)) for x in nm]
            arr[i, end, 1] = -0.1 * i
        end
        chains = Chains(arr, vcat(Symbol.(nm), :lp))
        figs = ("timeseries" => plot_rv_timeseries(chains, params, data),
                "phasefold" => plot_rv_phasefold(chains, params, data; n_draws = 100),
                "phasefold bjd" => plot_rv_phasefold(chains, params, data; n_draws = 100,
                                                     color_by = :bjd))
        for (name, fig) in figs
            for ax in _fb_axes(fig)[1:2]             # data and residual panels
                eb = [p for p in ax.scene.plots if p isa _FMk.Errorbars]
                @test length(eb) == 2                # one per instrument
                @test sum(length(p[1][]) for p in eb) == n
                @test all(opaque, eb)
            end
        end
        target, jchains, _, _ = _fb_joint_target()
        fig = plot_rv_astrom_phasefold(jchains, target.params, target.data; n_draws = 50)
        ax = first(a for a in _fb_axes(fig) if occursin("Phase", _fb_xlab(a)))
        eb = [p for p in ax.scene.plots if p isa _FMk.Errorbars]
        @test length(eb) == 1 && length(eb[1][1][]) == length(target.data.t_rv)
        @test all(opaque, eb)
    end

    @testset "rv_timeseries: translucent model, y-frame from the precise data" begin
        # a 0.79 d planet over 3000 d: the model is a solid comb at full opacity
        rng = MersenneTwister(21)
        n = 80
        t = sort(2_457_000.0 .+ 3000 .* rand(rng, n))
        inst = [i <= 20 ? 3 : (isodd(i) ? 1 : 2) for i in 1:n]          # 3 = Gaia, under a name the default exclusion does not know
        err = [i == 3 ? 60.0 : 1.5 for i in inst]
        err[25] = 40.0                                                   # one wild HARPS point
        data = Data(; t_rv = t, rv = zeros(n), rv_err = err, rv_inst = inst)
        params = Params(; parametrization = ParametrizationConfig(time = :Mo), max_kplanet = 1,
                        planet_modes = [RV_ONLY],
                        instruments = InstrumentConfig(rv = ["HARPS", "ESPRESSO", "GaiaDR4"]),
                        data = data, M_s = 1.0)
        v = Dict("P_k1" => 0.79, "K_k1" => 20.0, "sesinw_k1" => 0.0, "secosw_k1" => 0.0,
                 "Mo_k1" => 0.3, "gamma_HARPS" => 0.0, "gamma_ESPRESSO" => 0.0, "gamma_GaiaDR4" => 0.0,
                 "sigma_HARPS" => 0.5, "sigma_ESPRESSO" => 0.5, "sigma_GaiaDR4" => 0.5)
        θ = Theta{Float64}(params)
        for (k, x) in v
            set_param!(θ, k, x)
        end
        data.rv .= rv_predictions(θ, data)[1] .+ [i == 3 ? 70.0 : 1.5 for i in inst] .* randn(rng, n)
        data.rv[25] -= 120.0
        nm = params.layout.unfrozen_names
        arr = zeros(20, length(nm) + 1, 1)
        for i in 1:20
            arr[i, 1:end-1, 1] = [v[x] for x in nm]
            arr[i, end, 1] = -0.1 * i
        end
        chains = Chains(arr, vcat(Symbol.(nm), :lp))
        fig = plot_rv_timeseries(chains, params, data)
        ax, ax_r = _fb_axes(fig)[1:2]
        kep = only(p for p in ax.scene.plots if p isa _FMk.Lines)
        c = _FMk.to_color(kep.color[])
        @test c.alpha <= 0.5 && kep.linewidth[] <= 1.5
        lo, hi = ax.limits[][2]
        precise = [i != 3 && j != 25 for (j, i) in enumerate(inst)]
        model = rv_predictions(θ, data)[1]
        @test all(lo .<= data.rv[precise] .- err[precise]) && all(data.rv[precise] .+ err[precise] .<= hi)
        @test lo >= -40 && hi <= 40                 # neither Gaia nor the wild point sets it
        @test !(lo <= data.rv[25] <= hi)            # clipped, not framed
        rlo, rhi = ax_r.limits[][2]
        res = data.rv .- model
        @test all(rlo .<= res[precise] .- err[precise]) && all(res[precise] .+ err[precise] .<= rhi)
        @test rhi <= 20
        # every point is drawn as itself; nothing stands in at the edges
        @test sum(length(p[1][]) for p in ax.scene.plots if p isa _FMk.Scatter) == n
        @test Nereus._precise_points(err, inst) == precise
    end
end
