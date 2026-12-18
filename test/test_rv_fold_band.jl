# The RV phase fold draws the model the data are fitted with and, as its band,
# the family of the posterior's Keplerians.
#
# Every draw is sampled adaptively and registered at periastron. The line is
# the pointwise median of the same draws as the empirical intervals.
# Conjunction locking and apastron-longitude matching remain excluded.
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

function _fb_registered_model(draw, ref, data, t, k)
    pr, pd = planet_P(ref,k), planet_P(draw,k)
    tr, td = Nereus._planet_Tp(ref,data,k), Nereus._planet_Tp(draw,data,k)
    centre = Nereus._fold_epoch(ref,data,k)
    tr += round((centre-tr)/pr)*pr
    td += round((tr-td)/pd)*pd
    return Nereus.compute_rv_model_planet(draw,data,t .+ (td-tr),k)
end

# A relative orbit with RVs, HGCA and relAST: the companion of a joint fit.
function _fb_joint_target(; seed = 4, a = 4.0, M_sec = 0.001, σ = 0.05, plx = 20.0, nd = 400)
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


# An eccentric companion like HD 205577: e ≈ 0.85 with its conjunction on the
# periastron plunge (ω ≈ 1.86 rad) and a period the data leave broad. The max-lp
# draw is the central one.
function _fb_eccentric(; nd = 6000)
    rng = MersenneTwister(5)
    P0, Tc0, e0, w0, K0 = 1000.0, 2_455_000.0, 0.85, 1.86, 300.0
    t = sort(Tc0 .+ (rand(rng, 40) .- 0.5) .* P0)
    data = Data(; t_rv = t, rv = zeros(40), rv_err = fill(5.0, 40), rv_inst = ones(Int, 40))
    params = Params(; parametrization = ParametrizationConfig(time = :Tc), max_kplanet = 1,
                    planet_modes = [RV_ONLY], instruments = InstrumentConfig(rv = ["HARPS"]),
                    data = data, M_s = 1.0)
    nm = params.layout.unfrozen_names
    arr = zeros(nd, length(nm) + 1, 1)
    for i in 1:nd
        z = i == 1 ? zeros(5) : randn(rng, 5)
        e = clamp(e0 + 0.04 * z[3], 0.6, 0.97)
        w = w0 + 0.05 * z[4]
        v = Dict("P_k1" => P0 * (1 + 0.1 * z[1]), "K_k1" => K0 * (1 + 0.05 * z[2]),
                 "sesinw_k1" => sqrt(e) * sin(w), "secosw_k1" => sqrt(e) * cos(w),
                 "Tc_k1" => Tc0 + 2 * z[5], "gamma_HARPS" => 0.0, "sigma_HARPS" => 1.0)
        arr[i, 1:end-1, 1] = [v[x] for x in nm]
        arr[i, end, 1] = -sum(abs2, z) / 2
    end
    chains = Chains(arr, vcat(Symbol.(nm), :lp))
    θ = Theta{Float64}(params)
    for (j, x) in enumerate(nm)
        set_param!(θ, x, arr[1, j, 1])
    end
    data.rv .= rv_predictions(θ, data)[1] .+ 5 .* randn(rng, 40)
    return params, data, chains
end

# A well-constrained periastron with a broad argument of periastron. Holding
# the reference's apastron longitude fixed shifts these draws by ~half a cycle.
function _fb_broad_omega(; nd = 4001)
    rng = MersenneTwister(17)
    P0, Tp0, e0, w0 = 1000.0, 2_455_000.0, 0.93, deg2rad(91.0)
    t = collect(range(Tp0 - 0.4P0, Tp0 + 0.4P0; length = 41))
    data = Data(; t_rv = t, rv = zeros(length(t)), rv_err = fill(5.0, length(t)),
                  rv_inst = ones(Int, length(t)))
    params = Params(; parametrization = ParametrizationConfig(time = :Tp), max_kplanet = 1,
                    planet_modes = [RV_ONLY], instruments = InstrumentConfig(rv = ["HARPS"]),
                    data = data, M_s = 1.0)
    nm = params.layout.unfrozen_names
    arr = zeros(nd, length(nm) + 1, 1)
    for i in 1:nd
        z = i == 1 ? zeros(4) : randn(rng, 4)
        w = w0 + deg2rad(20.0) * z[1]
        v = Dict("P_k1" => P0 * (1 + 0.003z[2]), "K_k1" => 300.0 * (1 + 0.03z[3]),
                 "sesinw_k1" => sqrt(e0) * sin(w), "secosw_k1" => sqrt(e0) * cos(w),
                 "Tp_k1" => Tp0 + 0.0005P0 * z[4],
                 "gamma_HARPS" => 0.0, "sigma_HARPS" => 1.0)
        arr[i, 1:end-1, 1] = [v[x] for x in nm]
        arr[i, end, 1] = -sum(abs2, z) / 2
    end
    return params, data, Chains(arr, vcat(Symbol.(nm), :lp))
end


# A period posterior with two modes, 30% near 2400 d and 70% near 3800 d, the
# max-lp draw in the first (HD 205577's shape); `bimodal = false` puts every
# draw in the first.
function _fb_bimodal(; bimodal = true)
    rng = MersenneTwister(13)
    Tc0 = 2_455_000.0
    t = sort(Tc0 .+ (rand(rng, 40) .- 0.5) .* 1500)
    data = Data(; t_rv = t, rv = zeros(40), rv_err = fill(5.0, 40), rv_inst = ones(Int, 40))
    params = Params(; parametrization = ParametrizationConfig(time = :Tc), max_kplanet = 1,
                    planet_modes = [RV_ONLY], instruments = InstrumentConfig(rv = ["HARPS"]),
                    data = data, M_s = 1.0)
    nm = params.layout.unfrozen_names
    nd = 5000
    arr = zeros(nd, length(nm) + 1, 1)
    for i in 1:nd
        hi = bimodal && i > 1 && rand(rng) < 0.7
        z = i == 1 ? zeros(4) : randn(rng, 4)
        P = (hi ? 3800.0 : 2400.0) * (1 + 0.02 * z[1])
        e, w = 0.5 + 0.02 * z[2], 1.0 + 0.05 * z[3]
        v = Dict("P_k1" => P, "K_k1" => 100.0, "sesinw_k1" => sqrt(e) * sin(w),
                 "secosw_k1" => sqrt(e) * cos(w), "Tc_k1" => Tc0 + 2 * z[4],
                 "gamma_HARPS" => 0.0, "sigma_HARPS" => 1.0)
        arr[i, 1:end-1, 1] = [v[x] for x in nm]
        arr[i, end, 1] = -sum(abs2, z) / 2 - (hi ? 1.0 : 0.0)
    end
    chains = Chains(arr, vcat(Symbol.(nm), :lp))
    θ = Theta{Float64}(params)
    for (j, x) in enumerate(nm)
        set_param!(θ, x, arr[1, j, 1])
    end
    data.rv .= rv_predictions(θ, data)[1] .+ 5 .* randn(rng, 40)
    return params, data, chains, arr, nm
end

# Two instruments: HARPS (offset pinned near 0) and FEROS, whose offset scatters
# by 300 m/s across the draws and is correlated with K. Truth: P = 300 d,
# K = 100 m/s, e = 0.3, FEROS offset 200 m/s.
function _fb_weak_offset(; nd = 3000)
    rng = MersenneTwister(23)
    T0 = 2_455_000.0
    t = vcat(T0 .+ 900 .* rand(rng, 30), T0 .+ 900 .* rand(rng, 10))
    inst = vcat(ones(Int, 30), fill(2, 10))
    data = Data(; t_rv = t, rv = zeros(40), rv_err = fill(5.0, 40), rv_inst = inst)
    params = Params(; parametrization = ParametrizationConfig(time = :Tp), max_kplanet = 1,
                    planet_modes = [RV_ONLY], instruments = InstrumentConfig(rv = ["HARPS", "FEROS"]),
                    data = data, M_s = 1.0)
    nm = params.layout.unfrozen_names
    arr = zeros(nd, length(nm) + 1, 1)
    e0, w0 = 0.3, 1.0
    for i in 1:nd
        z = i == 1 ? zeros(3) : randn(rng, 3)
        v = Dict("P_k1" => 300.0 * (1 + 0.002z[1]), "K_k1" => 100.0 * (1 + 0.02z[2]),
                 "sesinw_k1" => sqrt(e0) * sin(w0), "secosw_k1" => sqrt(e0) * cos(w0),
                 "Tp_k1" => T0 + 0.5z[1], "gamma_HARPS" => 0.0, "sigma_HARPS" => 1.0,
                 "gamma_FEROS" => 200.0 + 300.0z[3] + 50.0z[2], "sigma_FEROS" => 1.0)
        arr[i, 1:end-1, 1] = [v[x] for x in nm]
        arr[i, end, 1] = -sum(abs2, z) / 2
    end
    chains = Chains(arr, vcat(Symbol.(nm), :lp))
    θ = Nereus._theta_from_chain_row(chains, params, 1)
    data.rv .= rv_predictions(θ, data)[1] .+ 5 .* randn(rng, 40)
    return params, data, chains
end

@testset "RV fold bands and line" begin
    @testset "broad omega: periastron registration preserves data-phase scatter" begin
        params, data, chains = _fb_broad_omega()
        theta = Nereus._theta_from_chain_row(chains, params, 1)
        pool = collect(1:size(chains, 1))
        ph = unique!(sort!(vcat(Nereus._rv_fold_phase_grid(theta, 1), [-0.10, 0.15, 0.45])))
        fb = Nereus._fold_band(chains, params, data, theta, 1, pool, ph; n_draws = length(pool))
        # Compare with physical-epoch predictions away from the unobserved spike:
        # periastron registration must not produce the apastron-alignment smear.
        models = reduce(vcat, [Nereus.compute_rv_model_planet(
            Nereus._theta_from_chain_row(chains, params, i), data, fb.t, 1)' for i in pool])
        lo = [quantile(view(models, :, j), 0.1587) for j in axes(models, 2)]
        hi = [quantile(view(models, :, j), 0.8413) for j in axes(models, 2)]
        away = abs.(ph) .> 0.05
        @test maximum(abs, fb.band.lo1[away] .- lo[away]) < 1.0
        @test maximum(abs, fb.band.hi1[away] .- hi[away]) < 1.0
        @test maximum(fb.band.hi1[away] .- fb.band.lo1[away]) < 100
        for p in (-0.10, 0.15, 0.45)
            j = searchsortedfirst(ph, p)
            println("broad-omega phase ", p, ": band edges relative to line (m/s) = ",
                    round.([fb.band.lo1[j], fb.band.hi1[j]] .- fb.line[j]; digits = 2),
                    "; physical scatter = ", round.([lo[j], hi[j]] .- fb.line[j]; digits = 2))
        end
    end

    # Point, line and residual are one statistic, and the band is the orbit's
    # alone: a second instrument whose offset scatters by 300 m/s across the
    # draws, correlated with K (HIP 75331's FEROS + Gaia RVS), must neither
    # widen the band nor move its points off the line.
    @testset "weak second offset: band is the orbit's, points sit by their residuals" begin
        params, data, chains = _fb_weak_offset()
        theta = Nereus._theta_from_chain_row(chains, params, 1)
        pool = collect(1:size(chains, 1))
        fb = Nereus._fold_band(chains, params, data, theta, 1, pool,
                               Nereus._rv_fold_phase_grid(theta, 1); n_draws = length(pool))
        @test fb.folded .- fb.line_data ≈ fb.residuals
        # `line_data` is the drawn line at the data phases.
        ph_d = Nereus.phase_fold(data.t_rv, fb.P, fb.t0)
        o = sortperm(fb.ph); xg, yg = fb.ph[o], fb.line[o]
        lin(x) = (j = clamp(searchsortedlast(xg, x), 1, length(xg) - 1);
                  a = (x - xg[j]) / (xg[j+1] - xg[j]); (1 - a) * yg[j] + a * yg[j+1])
        @test maximum(abs, lin.(ph_d) .- fb.line_data) < 1.0
        # The points are on the line within the noise (5 m/s), FEROS included.
        @test maximum(abs, fb.folded .- fb.line_data) < 25
        # Band: K scatters by 2 %, so the 3σ half-width stays near 3 × 2 % × 100.
        @test maximum(fb.band.hi3 .- fb.band.lo3) / 2 < 15
    end

    @testset "plot_rv_phasefold: line and phases use the posterior summary" begin
        target, chains, nm, arr = _fb_joint_target()
        params, data = target.params, target.data
        fig = plot_rv_phasefold(chains, params, data; n_draws=2000)
        ax = first(_fb_axes(fig))
        ref, pool = Nereus._fold_reference(chains,params,1)
        fb = Nereus._fold_band(chains,params,data,ref,1,pool,
                Nereus._rv_fold_phase_grid(ref,1); n_draws=2000,refine=true)
        line = only(p for p in ax.scene.plots if p isa _FMk.Lines)
        @test _fb_ys(line,1) ≈ fb.line
        @test all(fb.band.lo3 .<= fb.line .<= fb.band.hi3)
        xs = sort(reduce(vcat,[_fb_xs(p) for p in ax.scene.plots if p isa _FMk.Scatter]))
        @test xs ≈ sort(Nereus.phase_fold(data.t_rv,fb.P,fb.t0))
    end

    @testset "one drawn solution: the band is the draws at the line's epochs" begin
        params, data, chains = _fb_broad_period()
        θ, pool = Nereus._fold_reference(chains, params, 1; credmass = 0.85)
        ph = collect(range(-0.5, 0.5; length = 1000))
        lp = vec(chains[:lp].data)
        iref = pool[argmax(lp[pool])]
        # One draw is its own line and a zero-width band.
        fb1 = Nereus._fold_band(chains, params, data, θ, 1, [iref], ph; n_draws = 10)
        @test fb1.line_draw == iref
        for k in propertynames(fb1.band)
            @test getfield(fb1.band, k) ≈ fb1.line
        end
        # The pool: the band's quantiles are those of the line plus each draw's
        # full model minus the line draw's, at the line's epochs, for the
        # instrument with most of the weight.
        fb = Nereus._fold_band(chains, params, data, θ, 1, pool, ph; n_draws = 3000)
        th(i) = Nereus._theta_from_chain_row(chains, params, i)
        lt = th(fb.line_draw)
        @test fb.t ≈ fb.t0 .+ fb.ph .* fb.P && fb.P == planet_P(lt, 1)
        @test fb.line == fb.band.median
        ins = Nereus._fold_reference_instrument(data)
        grid(d) = Nereus.compute_rv_model_on_grid(d, data, fb.t; include_trend = true, gamma_inst = ins)
        base = grid(lt)
        kep = Nereus.compute_rv_model_planet(lt, data, fb.t, 1)
        M = reduce(vcat, [(kep .+ grid(th(i)) .- base)' for i in fb.draw_idx])
        # Those quantiles, smoothed over the line draw's window (`_fold_smooth_band`).
        raw = NamedTuple{propertynames(fb.band)}(
            Tuple([quantile(view(M, :, j), p) for j in axes(M, 2)]
                  for p in (0.5, 0.1587, 0.8413, 0.0228, 0.9772, 0.0013, 0.9987)))
        h = Nereus._fold_smooth_halfwidth(planet_e_w(lt, 1)[1])
        want = Nereus._fold_smooth_band(raw, fb.ph; halfwidth = h, base = kep)
        for k in propertynames(fb.band)
            @test getfield(fb.band, k) ≈ getfield(want, k) atol = 1e-6
        end
        @test all(fb.band.lo1 .<= fb.line .<= fb.band.hi1)

        # A joint fit: the figure draws exactly this fold.
        target, jchains, _, _ = _fb_joint_target(; nd = 6000)
        fig = plot_rv_phasefold(jchains, target.params, target.data)
        ax = first(_fb_axes(fig))
        bands = [p for p in ax.scene.plots if p isa _FMk.Band]
        @test length(bands) == 3
        ref, jpool = Nereus._fold_reference(jchains, target.params, 1)
        jfb = Nereus._fold_band(jchains, target.params, target.data, ref, 1, jpool,
                                Nereus._rv_fold_phase_grid(ref, 1);
                                n_draws = Nereus.RV_FOLD_N_DRAWS, refine = true, subtract_gp = true)
        line = only(p for p in ax.scene.plots if p isa _FMk.Lines)
        @test _fb_ys(line, 1) ≈ jfb.line
        for (b, (lo, hi)) in zip(bands, ((:lo3, :hi3), (:lo2, :hi2), (:lo1, :hi1)))
            @test _fb_ys(b, 1) ≈ getfield(jfb.band, lo)
            @test _fb_ys(b, 2) ≈ getfield(jfb.band, hi)
        end
    end

    @testset "band draws: 20000 distinct, all of the pool when fewer" begin
        @test Nereus.RV_FOLD_N_DRAWS == 20_000
        pool = collect(11:2:5000)
        @test Nereus._fold_draws(pool, 10_000) == pool
        d = Nereus._fold_draws(pool, 1000, Random.MersenneTwister(2))
        @test length(d) == 1000 && allunique(d) && issubset(d, pool) && issorted(d)
    end

    @testset "band: continuous for an eccentric orbit" begin
        params, data, chains = _fb_eccentric()
        θ, pool = Nereus._fold_reference(chains, params, 1)
        ph = Nereus._rv_fold_phase_grid(θ, 1)
        fb = Nereus._fold_band(chains, params, data, θ, 1, pool, ph;
                               n_draws = Nereus.RV_FOLD_N_DRAWS, refine=true)
        ph = fb.ph
        jump(y) = maximum(abs.(diff(y)))
        jl = jump(fb.line)
        # Quantiles of continuous curves step between adjacent phases by no more
        # than the steepest draw does: no wall in the band.
        lt = Nereus._theta_from_chain_row(chains, params, fb.line_draw)
        ins = Nereus._fold_reference_instrument(data)
        grid(d) = Nereus.compute_rv_model_on_grid(d, data, fb.t; include_trend = true, gamma_inst = ins)
        base = grid(lt)
        kep = Nereus.compute_rv_model_planet(lt, data, fb.t, 1)
        M = reduce(vcat, [(kep .+ grid(Nereus._theta_from_chain_row(chains, params, i)) .- base)'
                          for i in fb.draw_idx])
        stepmax = vec(maximum(abs.(diff(M; dims = 2)); dims = 1))
        # Line and band are window averages (`_fold_smooth_band`), which can step
        # a hair past the steepest draw where an edge is clamped to the next.
        wid = maximum(fb.band.hi3 .- fb.band.lo3)
        for k in (:lo1, :hi1, :lo2, :hi2, :lo3, :hi3, :median)
            @test all(abs.(diff(getfield(fb.band, k))) .<= stepmax .+ 1e-4 * wid)
        end
        @test jump(fb.line) > 0
    end

    @testset "band: a multimodal period posterior gives the band of the line's mode" begin
        params, data, chains, arr, nm = _fb_bimodal()
        Pcol = arr[:, findfirst(==("P_k1"), nm), 1]
        all_idx = collect(1:size(arr, 1))
        pm = Nereus._fold_period_mode(chains, params, 1, all_idx, 2400.0)
        lowmode = findall(<(3100), Pcol)
        @test pm.info["multimodal"] && pm.info["n_modes"] == 2
        @test sort(pm.idx) == lowmode
        @test isapprox(pm.info["fraction_used"], length(lowmode) / length(Pcol); atol = 1e-12)
        @test 0.2 < pm.info["fraction_used"] < 0.4
        lo, hi = only(pm.info["other_modes"])["P_range"]
        @test 3500 < lo < 3800 < hi < 4100
        @test only(pm.info["other_modes"])["fraction"] ≈ 1 - pm.info["fraction_used"]
        # the fold: its band is the band of the line's mode alone
        θ, pool = Nereus._fold_reference(chains, params, 1)
        @test planet_P(θ, 1) > 3100.0
        ph = collect(range(-0.5, 0.5; length = 400))
        Random.seed!(7)
        fb = Nereus._fold_band(chains, params, data, θ, 1, pool, ph; n_draws = 4000)
        @test fb.mode["multimodal"]
        sub = Nereus._fold_period_mode(chains, params, 1, Nereus._given_band_pool(chains, params, 1, pool),
                                       planet_P(θ, 1)).idx
        @test all(>(3100), Pcol[sub])
        # the band is the mode's alone: as narrow as the band of the mode's draws
        Random.seed!(7)
        fbs = Nereus._fold_band(chains, params, data, θ, 1, sub, ph; n_draws = 4000)
        @test !fbs.mode["multimodal"]
        w(b) = median(b.hi2 .- b.lo2)
        @test isapprox(w(fb.band), w(fbs.band); rtol = 0.1)
        pool2 = Nereus._given_band_pool(chains, params, 1, pool)
        @test isapprox(fb.mode["fraction_used"], mean(Pcol[pool2] .> 3100); atol = 0.03)
        # every draw of the pool when it holds fewer than n_draws: the band of the
        # whole pool, split in place, is exactly the band of the mode's draws
        fba = Nereus._fold_band(chains, params, data, θ, 1, pool, ph; n_draws = 10^6)
        fbm = Nereus._fold_band(chains, params, data, θ, 1, sub, ph; n_draws = 10^6)
        for k in (:median, :lo1, :hi1, :lo2, :hi2, :lo3, :hi3)
            @test getfield(fba.band, k) == getfield(fbm.band, k)
        end
        s = Nereus._fold_mode_summary(chains, params, data)
        @test s["K1"]["multimodal"] && isapprox(s["K1"]["fraction_used"], fb.mode["fraction_used"]; atol = 0.03)
        # the plot's split is the one summary.json reports (same seeded draws)
        fbd = Nereus._fold_band(chains, params, data, θ, 1, pool, ph; n_draws = Nereus.RV_FOLD_N_DRAWS)
        @test fbd.mode == s["K1"]
        # a unimodal posterior: every draw, as before
        params1, data1, chains1, arr1, _ = _fb_bimodal(; bimodal = false)
        pm1 = Nereus._fold_period_mode(chains1, params1, 1, collect(1:size(arr1, 1)), 2400.0)
        @test !pm1.info["multimodal"] && pm1.info["fraction_used"] == 1.0
        @test pm1.idx == collect(1:size(arr1, 1))
    end

    @testset "Gaia RVS in the RV plots: out of the fold's y-limits, named Gaia, translucent on request" begin
        rng = MersenneTwister(31)
        n = 60
        t = sort(2_457_000.0 .+ 400 .* rand(rng, n))
        inst = [i <= 15 ? 2 : 1 for i in 1:n]                       # 2 = Gaia, unknown name
        err = [i == 2 ? 80.0 : 1.5 for i in inst]
        data = Data(; t_rv = t, rv = zeros(n), rv_err = err, rv_inst = inst)
        params = Params(; parametrization = ParametrizationConfig(time = :Mo), max_kplanet = 1,
                        planet_modes = [RV_ONLY],
                        instruments = InstrumentConfig(rv = ["HARPS", "GaiaDR4"]),
                        data = data, M_s = 1.0)
        v = Dict("P_k1" => 17.0, "K_k1" => 20.0, "sesinw_k1" => 0.0, "secosw_k1" => 0.0,
                 "Mo_k1" => 0.3, "gamma_HARPS" => 0.0, "gamma_GaiaDR4" => 0.0,
                 "sigma_HARPS" => 0.5, "sigma_GaiaDR4" => 0.5)
        θ = Theta{Float64}(params)
        for (k, x) in v
            set_param!(θ, k, x)
        end
        data.rv .= rv_predictions(θ, data)[1] .+ [i == 2 ? 150.0 : 1.5 for i in inst] .* randn(rng, n)
        nm = params.layout.unfrozen_names
        arr = zeros(60, length(nm) + 1, 1)
        for i in 1:60
            arr[i, 1:end-1, 1] = [v[x] * (1 + 1e-3 * randn(rng)) for x in nm]
            arr[i, end, 1] = -0.1 * i
        end
        chains = Chains(arr, vcat(Symbol.(nm), :lp))
        fig = plot_rv_phasefold(chains, params, data; n_draws = 200)
        ax = first(_fb_axes(fig))
        lo, hi = ax.limits[][2]
        # the limits come from HARPS and the model, whatever Gaia's name
        @test lo > -60 && hi < 60
        @test any(r -> !(lo <= r <= hi), data.rv[inst .== 2])        # Gaia off-scale ...
        # ... is not marked at the edges: every point is drawn as itself
        @test sum(length(p[1][]) for p in ax.scene.plots if p isa _FMk.Scatter) == n
        # default legend name
        @test Nereus._inst_display("GAIA_RVS") == "Gaia"
        @test Nereus._inst_display("Gaia RVS") == "Gaia"
        @test Nereus._is_gaia_rv("GAIA_RVS") && Nereus._is_gaia_rv("Gaia") && !Nereus._is_gaia_rv("HARPS")
        # opaque by default; translucent (markers 0.5, error bars 0.25) on request
        @test Nereus._gaia_alphas("Gaia", nothing) == (1.0, 1.0)
        @test Nereus._gaia_alphas("Gaia", true) == (0.5, 0.25)
        @test Nereus._gaia_alphas("HARPS", 0.5) == (1.0, 1.0)
        params2 = Params(; parametrization = ParametrizationConfig(time = :Mo), max_kplanet = 1,
                         planet_modes = [RV_ONLY], instruments = InstrumentConfig(rv = ["HARPS", "Gaia"]),
                         data = data, M_s = 1.0)
        nm2 = params2.layout.unfrozen_names
        v2 = Dict(replace(k, "GaiaDR4" => "Gaia") => x for (k, x) in v)
        arr2 = zeros(60, length(nm2) + 1, 1)
        for i in 1:60
            arr2[i, 1:end-1, 1] = [v2[x] for x in nm2]
            arr2[i, end, 1] = -0.1 * i
        end
        chains2 = Chains(arr2, vcat(Symbol.(nm2), :lp))
        for (f, kw) in ((plot_rv_phasefold, (; n_draws = 100)), (plot_rv_timeseries, (;)))
            for (ga, want) in ((nothing, (1.0, 1.0)), (0.5, (0.5, 0.25)))
                fg = f(chains2, params2, data; kw..., gaia_rv_alpha = ga)
                for axx in _fb_axes(fg)[1:2]
                    eb = [p for p in axx.scene.plots if p isa _FMk.Errorbars]
                    sc = [p for p in axx.scene.plots if p isa _FMk.Scatter && length(p[1][]) == 15]
                    @test length(eb) == 2
                    ebg = only(p for p in eb if length(p[1][]) == 15)
                    ebh = only(p for p in eb if length(p[1][]) == n - 15)
                    @test ebg.alpha[] ≈ want[2] && ebh.alpha[] == 1.0
                    @test only(sc).alpha[] ≈ want[1]        # no data-count alpha on the fold
                end
            end
        end
    end

    @testset "default plot set: no rv_astrom_phasefold" begin
        target, jchains, _, _ = _fb_joint_target()
        kinds = Nereus._auto_plot_kinds(jchains, target.params, target.data)
        @test "rv_phasefold" in kinds
        @test !("rv_astrom_phasefold" in kinds)
        @test !("rv_astrom_phasefold" in Nereus._KNOWN_PLOTS)
        @test !isdefined(Nereus, :plot_rv_astrom_phasefold)
        # a config that asks for it fails, naming the plots that replace it
        err = try
            Nereus._validate_config(Dict{String, Any}("output" => Dict{String, Any}("plots" => ["rv_astrom_phasefold"])))
            nothing
        catch e
            sprint(showerror, e)
        end
        @test err !== nothing && occursin("rv_astrom_phasefold` was removed", err)
        @test all(occursin(r, err) for r in ("rv_phasefold", "astrometry_model", "rv_phasefold_astrom_sky"))
        @test_throws ArgumentError Nereus._dispatch_plot("rv_astrom_phasefold", jchains, target.params,
                                                         target.data, mktempdir(), Dict{Symbol, Any}())
    end

    @testset "RV error bars: opaque, every instrument" begin
        opaque(p) = begin
            c = p.color[]
            a = p.alpha[]
            ok_c = c isa AbstractVector{<:Real} ? true :
                   c isa AbstractVector ? all(x -> _FMk.to_color(x).alpha == 1, c) :
                   _FMk.to_color(c).alpha == 1
            ok_c && a == 1 && p.linewidth[] == Nereus.RV_ERRBAR.linewidth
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

    @testset "fold smoothing: a few distinct tail draws make no teeth, a sharp periastron stays sharp" begin
        # A band whose 3-sigma edge and median follow a handful of solutions:
        # teeth a few 1e-4 of the cycle wide on smooth curves.
        ph = collect(range(-0.5, 0.5; length = 20001))
        smooth3 = 1000 .* exp.(-(ph ./ 0.05) .^ 2)
        saw(a) = a .* (mod.(ph, 0.0007) ./ 0.0007)
        b = (; median = saw(20.0), lo1 = fill(-100.0, length(ph)), hi1 = fill(100.0, length(ph)),
               lo2 = fill(-300.0, length(ph)), hi2 = 300 .+ 0.5 .* smooth3,
               lo3 = -(400 .+ smooth3), hi3 = 400 .+ smooth3 .+ saw(200.0))
        s = Nereus._fold_smooth_band(b, ph; halfwidth = 0.003)
        core = abs.(ph) .< 0.45
        # the teeth average out to their mean, the smooth curves are kept
        @test maximum(abs.(s.hi3[core] .- (400 .+ smooth3[core] .+ 100))) < 15
        @test maximum(abs.(s.median[core] .- 10)) < 1
        @test maximum(abs.(diff(s.hi3))) < 2 && maximum(abs.(diff(s.median))) < 0.2
        @test s.lo3 ≈ b.lo3 rtol = 2e-3
        # each level stays outside the one inside it
        @test all(s.lo3 .<= s.lo2 .<= s.lo1 .<= s.median .<= s.hi1 .<= s.hi2 .<= s.hi3)
        # one draw is a zero-width band, through the steepest swing too
        y = 300 .* tanh.(ph ./ 0.003)
        one = NamedTuple{propertynames(b)}(ntuple(_ -> copy(y), 7))
        so = Nereus._fold_smooth_band(one, ph; halfwidth = 0.003)
        @test all(getfield(so, k) == so.median for k in propertynames(b))
        # about a base curve: the base is kept exactly, sharp or not
        sb = Nereus._fold_smooth_band(one, ph; halfwidth = 0.003, base = y)
        @test all(getfield(sb, k) ≈ y for k in propertynames(b))
        # a narrow posterior about a sharp base keeps the base's sharpness ...
        nar = merge(one, (; lo1 = y .- 0.1, hi1 = y .+ 0.1))
        sn = Nereus._fold_smooth_band(nar, ph; halfwidth = 0.003, base = y)
        @test maximum(abs.(sn.median .- y)) < 1e-6
        # ... a wide one is only averaged
        wide = merge(b, (; median = y .+ saw(20.0)))
        sw = Nereus._fold_smooth_band(wide, ph; halfwidth = 0.003, base = y)
        @test sw.median ≈ Nereus._fold_smooth_band(wide, ph; halfwidth = 0.003).median
        # an unsorted grid or a zero window is returned as is
        @test Nereus._fold_smooth_band(b, reverse(ph)) === b
        @test Nereus._fold_smooth_band(b, ph; halfwidth = 0) === b
        # The window: 0.003 of the cycle, a quarter of the periastron passage
        # when that is narrower, so a well-constrained sharp periastron is kept.
        @test Nereus._fold_smooth_halfwidth(0.0) == Nereus.FOLD_SMOOTH_HALFWIDTH
        @test Nereus._fold_smooth_halfwidth(0.5) == Nereus.FOLD_SMOOTH_HALFWIDTH
        for e in (0.95, 0.99, 0.999)
            E90 = 2atan(sqrt(1 - e), sqrt(1 + e))
            passage = (E90 - e * sin(E90)) / π
            @test Nereus._fold_smooth_halfwidth(e) == min(0.003, passage / 4)
        end
        @test Nereus._fold_smooth_halfwidth(0.999) < 1e-4
    end
end
