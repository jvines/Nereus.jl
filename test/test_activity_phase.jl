# ActivityDecorrelation(phase = true): the phase-lag term
#   pred += C [cos φ Î(t) + sin φ τ_s dÎ/dt],  (a, b) = (C cos φ, C sin φ)
# on the GP smooth of the indicator, and the GP derivative of derivative=true.
#
# The model is linear in (a, b), so the recovery tests solve the weighted
# least squares through the model's own `rv_predictions` (each coefficient set
# to 1 in turn): that exercises the layout, the slots and the likelihood path
# without a sampler, and gives the posterior mean and covariance exactly.
using Nereus, Test, Random, Statistics, MCMCChains
using LinearAlgebra: diag
using Nereus: Theta, Params, Data, InstrumentConfig, NoiseModel, ActivityDecorrelation,
              RVModifierSlots, rv_predictions, set_param!, _modifier_slots!, _ad_term,
              apply_activity_decorrelation, qp_smooth, indicator_smooth, noise_param_names

const _PH_P = 23.0

# Spot-like indicator: rotation at P with a harmonic, slowly evolving amplitude.
_ph_flux(t) = (1 .+ 0.3 .* sin.(2π .* t ./ 180)) .*
              (sin.(2π .* t ./ _PH_P .+ 0.4) .+ 0.3 .* sin.(4π .* t ./ _PH_P))

# Three seasons of ~25 nights each, irregular within a season.
function _ph_times(rng)
    t = Float64[]
    for s0 in (0.0, 200.0, 420.0)
        append!(t, s0 .+ 90 .* rand(rng, 28))
    end
    return sort(t) .+ 2460000.0
end

function _ph_data(rng, mode::Symbol; C = 8.0)
    t = _ph_times(rng); n = length(t)
    F = _ph_flux(t .- 2460000.0)
    sdF = std(F)
    # d/dt of the noiseless flux (analytic by finite step on a fine scale)
    h = 1e-3
    dF = (_ph_flux(t .- 2460000.0 .+ h) .- _ph_flux(t .- 2460000.0 .- h)) ./ (2h)
    ind = F .+ 0.1 .* sdF .* randn(rng, n)
    τ = _PH_P / 2π
    rv = mode === :quadrature ? C .* (τ .* dF) ./ sdF :
         mode === :inphase    ? C .* F ./ sdF :
                                zeros(n)
    rv = rv .+ 1.0 .* randn(rng, n)
    return Data(; t_rv = t, rv = rv, rv_err = fill(1.0, n), rv_inst = ones(Int, n),
                  indicators = Dict("fwhm" => ind),
                  indicator_errs = Dict("fwhm" => fill(0.1 * sdF, n)))
end

function _ph_params(d, ad)
    Params(; parametrization = Nereus.ParametrizationConfig(time = :Mo),
             max_kplanet = 1, planet_modes = [Nereus.RV_ONLY],
             instruments = InstrumentConfig(rv = ["A"]), data = d, M_s = 1.0,
             noise_models = NoiseModel[ad])
end

# Zero the planet and γ, set the named coefficients; the model's RV prediction.
function _ph_pred(p, d, vals::Dict)
    th = Theta{Float64}(p)
    for (k, v) in ("K_k1" => 0.0, "P_k1" => 10.0, "Mo_k1" => 1.0, "sesinw_k1" => 0.0, "secosw_k1" => 0.0)
        set_param!(th, k, v)
    end
    set_param!(th, "gamma_A", 0.0)
    for (k, v) in vals
        set_param!(th, k, v)
    end
    return rv_predictions(th, d)[1]
end

# WLS of d.rv on the model's columns `names`; returns (β, cov, columns).
function _ph_solve(p, d, names)
    base = _ph_pred(p, d, Dict(n => 0.0 for n in names))
    X = hcat([_ph_pred(p, d, Dict(n => (n == m ? 1.0 : 0.0) for n in names)) .- base
              for m in names]...)
    w = 1 ./ d.rv_err .^ 2
    M = X' * (w .* X)
    cov = inv(M)
    β = cov * (X' * (w .* (d.rv .- base)))
    return β, cov, X
end

@testset "qp_smooth: mean and analytic derivative" begin
    rng = MersenneTwister(3)
    t = _ph_times(rng) .- 2460000.0
    n = length(t)
    y = _ph_flux(t) .+ 0.1 .* randn(rng, n)
    m, dm, hp = qp_smooth(t, y, zeros(n), t)
    h = 1e-3
    dF = (_ph_flux(t .+ h) .- _ph_flux(t .- h)) ./ (2h)
    @test hp.period ≈ _PH_P rtol = 0.1
    @test cor(dm, dF) > 0.97
    @test std(m .- _ph_flux(t)) < 0.15 * std(_ph_flux(t))
    # the derivative is exactly the derivative of the mean: finite difference
    # of the conditional mean on a fine grid, with the hyperparameters fixed
    fixed = (amp = hp.amp, period = hp.period, lambda_e = hp.lambda_e,
             lambda_p = hp.lambda_p, noise = hp.noise)
    tq = t[10:12]
    mp, _, _ = qp_smooth(t, y, zeros(n), tq .+ 1e-4; fixed)
    mm, _, _ = qp_smooth(t, y, zeros(n), tq .- 1e-4; fixed)
    _, dmq, _ = qp_smooth(t, y, zeros(n), tq; fixed)
    @test dmq ≈ (mp .- mm) ./ 2e-4 rtol = 1e-5
    # too few points: no fit
    @test qp_smooth(t[1:4], y[1:4], zeros(4), t[1:4]) === nothing
    # a period passed in is held
    _, _, hp2 = qp_smooth(t, y, zeros(n), t; fixed = (period = 30.0,))
    @test hp2.period == 30.0
end

@testset "phase term: layout, slots, reference function" begin
    rng = MersenneTwister(5)
    d = _ph_data(rng, :quadrature)
    ad = ActivityDecorrelation(indicators = ["fwhm"], phase = true)
    @test noise_param_names(ad, InstrumentConfig(rv = ["A"]); data = d) ==
          ["Ccos_fwhm_A", "Csin_fwhm_A"]
    p = _ph_params(d, ad)
    @test haskey(p.layout.name_to_idx, "Ccos_fwhm_A") && haskey(p.layout.name_to_idx, "Csin_fwhm_A")
    @test !haskey(p.layout.name_to_idx, "C_fwhm_A")
    th = Theta{Float64}(p)
    set_param!(th, "Ccos_fwhm_A", 1.3); set_param!(th, "Csin_fwhm_A", -0.7)
    sl = RVModifierSlots()
    _modifier_slots!(sl, th, d)
    @test all(_ad_term(0.2 * i, th, d, ad, sl, 1, 1, i) ===
              apply_activity_decorrelation(0.2 * i, th, d, ad, 1, i) for i in eachindex(d.t_rv))
    sm = indicator_smooth(d, "fwhm")
    i = 7
    @test apply_activity_decorrelation(0.0, th, d, ad, 1, i) ≈
          1.3 * sm.value[i] - 0.7 * sm.tau_s[1] * sm.deriv[i]
    # defaults: τ_s = P/2π of the indicator GP
    @test sm.tau_s[1] ≈ sm.period[1] / 2π
    # tau_s override
    sm2 = indicator_smooth(d, "fwhm"; tau_s = 5.0)
    @test sm2.tau_s[1] == 5.0
    # derivative and phase are exclusive; bad method refused
    @test_throws ArgumentError ActivityDecorrelation(indicators = ["fwhm"], phase = true, derivative = true)
    @test_throws ArgumentError ActivityDecorrelation(indicators = ["fwhm"], derivative_method = :nope)
    # the prior on (a, b) is symmetric about 0: the phase is uniform a priori
    @test p.layout.unfrozen_priors[findfirst(==("Ccos_fwhm_A"), p.layout.unfrozen_names)] isa Nereus.PriorSpec
end

@testset "phase term recovers the lag" begin
    # quadrature: RV = C τ dF/dt  =>  φ = +π/2 and a zero-lag C of 0
    d = _ph_data(MersenneTwister(11), :quadrature)
    ad = ActivityDecorrelation(indicators = ["fwhm"], phase = true)
    β, cov, _ = _ph_solve(_ph_params(d, ad), d, ["Ccos_fwhm_A", "Csin_fwhm_A"])
    C = hypot(β...); φ = atan(β[2], β[1])
    @test abs(abs(φ) - π / 2) < 0.2
    @test C ≈ 8.0 rtol = 0.25
    @test abs(β[1]) < 3 * sqrt(cov[1, 1]) + 0.1 * C      # a = C cos φ ≈ 0
    # ... and the zero-lag decorrelation sees almost nothing of it
    ad0 = ActivityDecorrelation(indicators = ["fwhm"])
    β0, cov0, _ = _ph_solve(_ph_params(d, ad0), d, ["C_fwhm_A"])
    @test abs(β0[1]) < 0.2 * C
    @test abs(β0[1]) < 0.4 * abs(β[2])

    # in phase: RV = C F  =>  φ = 0
    d = _ph_data(MersenneTwister(12), :inphase)
    βi, covi, _ = _ph_solve(_ph_params(d, ad), d, ["Ccos_fwhm_A", "Csin_fwhm_A"])
    @test abs(atan(βi[2], βi[1])) < 0.2
    @test hypot(βi...) ≈ 8.0 rtol = 0.25

    # nothing: both coefficients consistent with 0
    d = _ph_data(MersenneTwister(13), :none)
    βn, covn, _ = _ph_solve(_ph_params(d, ad), d, ["Ccos_fwhm_A", "Csin_fwhm_A"])
    z = βn ./ sqrt.(diag(covn))
    @test all(abs.(z) .< 3.5)
    @test hypot(βn...) < 0.5
end

@testset "derivative=true uses the GP derivative; finite_diff keeps the old one" begin
    rng = MersenneTwister(21)
    d = _ph_data(rng, :quadrature)
    sm = indicator_smooth(d, "fwhm")
    # truth: derivative of the normalised indicator ≈ the smooth's
    adg = ActivityDecorrelation(indicators = ["fwhm"], derivative = true)
    @test adg.derivative_method === :gp
    adf = ActivityDecorrelation(indicators = ["fwhm"], derivative = true,
                                derivative_method = :finite_diff)
    @test Nereus._ad_deriv_vec(d, adg, "fwhm") === sm.deriv_fb
    @test Nereus._ad_deriv_vec(d, adf, "fwhm") === d.indicator_derivs["fwhm"]
    # the central difference across the seasonal gaps is far from the analytic slope;
    # the GP derivative follows it
    h = 1e-3
    tt = d.t_rv .- 2460000.0
    Ft = _ph_flux(tt); dFt = (_ph_flux(tt .+ h) .- _ph_flux(tt .- h)) ./ (2h)
    sc = std(d.indicators["fwhm"]) / std(Ft)    # normalised = F * sc (unit RMS)
    ok = isfinite.(d.indicator_derivs["fwhm"])
    err_gp = std(sm.deriv .- sc .* dFt)
    err_fd = std((d.indicator_derivs["fwhm"] .- sc .* dFt)[ok])
    @test err_gp < 0.5 * err_fd
    # both options fit through the likelihood
    for ad in (adg, adf)
        p = _ph_params(d, ad)
        th = Theta{Float64}(p)
        sl = RVModifierSlots(); _modifier_slots!(sl, th, d)
        @test all(_ad_term(0.0, th, d, ad, sl, 1, 1, i) ===
                  apply_activity_decorrelation(0.0, th, d, ad, 1, i) for i in eachindex(d.t_rv))
    end
end

@testset "phase and amplitude are reported as derived rows" begin
    d = _ph_data(MersenneTwister(31), :quadrature)
    ad = ActivityDecorrelation(indicators = ["fwhm"], phase = true)
    p = _ph_params(d, ad)
    nm = p.layout.unfrozen_names
    n = 400
    rng = MersenneTwister(4)
    arr = zeros(n, length(nm) + 1, 1)
    for (j, x) in enumerate(nm)
        arr[:, j, 1] .= 0.0
    end
    # φ near the seam (±π): the derived φ must still be one contiguous window
    jc = findfirst(==("Ccos_fwhm_A"), nm); js = findfirst(==("Csin_fwhm_A"), nm)
    arr[:, jc, 1] = -6.0 .+ 0.3 .* randn(rng, n)
    arr[:, js, 1] = 0.0 .+ 0.3 .* randn(rng, n)
    ch = Chains(arr, vcat(Symbol.(nm), :lp))
    out = Nereus.compute_derived_system(ch, p)
    @test haskey(out, "Camp_fwhm_A") && haskey(out, "phi_deg_fwhm_A")
    @test median(out["Camp_fwhm_A"]) ≈ 6.0 atol = 0.2
    φ = out["phi_deg_fwhm_A"]
    @test maximum(φ) - minimum(φ) < 200      # not split across ±180
    @test Nereus.derived_unit("Camp_fwhm_A") == "m/s"
    @test Nereus.derived_unit("phi_deg_fwhm_A") == "deg"
end

@testset "activity-correlation plot gains the best-lag rows" begin
    using CairoMakie: Axis
    d = _ph_data(MersenneTwister(41), :quadrature)
    ad = ActivityDecorrelation(indicators = ["fwhm"], phase = true)
    p = _ph_params(d, ad)
    nm = p.layout.unfrozen_names
    vals = Dict("K_k1" => 1e-3, "gamma_A" => 0.0, "Ccos_fwhm_A" => 0.2, "Csin_fwhm_A" => 8.0)
    rng = MersenneTwister(9)
    arr = zeros(20, length(nm) + 1, 1)
    for i in 1:20, (j, x) in enumerate(nm)
        v = get(vals, x, nothing)
        arr[i, j, 1] = v === nothing ? Nereus.quantile(p.layout.unfrozen_priors[j], 0.5) :
                       v * (1 + 1e-4 * randn(rng))
        arr[i, end, 1] = -0.1 * i
    end
    ch = Chains(arr, vcat(Symbol.(nm), :lp))
    figs = Nereus.plot_rv_activity_corr(ch, p, d)
    @test length(figs) == 1
    axes_used = [a for a in figs[1].content if a isa Axis]
    @test length(axes_used) >= 4                 # two rows above, two best-lag rows
    @test any(a -> occursin("τₛ", string(a.xlabel[])), axes_used)
    # no phase term: the figure keeps its two rows
    p0 = _ph_params(d, ActivityDecorrelation(indicators = ["fwhm"]))
    nm0 = p0.layout.unfrozen_names
    arr0 = zeros(5, length(nm0) + 1, 1)
    for (j, x) in enumerate(nm0)
        arr0[:, j, 1] .= x == "gamma_A" ? 0.0 : Nereus.quantile(p0.layout.unfrozen_priors[j], 0.5)
    end
    arr0[:, end, 1] .= -1.0
    f0 = Nereus.plot_rv_activity_corr(Chains(arr0, vcat(Symbol.(nm0), :lp)), p0, d)
    @test count(a -> a isa Axis, f0[1].content) == 2
end
