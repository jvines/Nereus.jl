# External priors on K₁ and q = M₂/M₁ (`ExternalPrior(:K | :q, ...)`). An
# astrometry-only fit (Gaia DR4 epochs, no RVs, M_sec_driven) has M₁ and M₂
# degenerate along the photocentre amplitude; a published spectroscopic K₁ (or an
# SB2's q) is what sets the mass function. Without these priors two copihue-iii
# SB2s came back with M₂ = 2.07 M☉ > M₁, prior-driven.
using Test, Nereus, Distributions

function _kq_data(rv::Bool)
    t = collect(range(2_457_000.0, 2_457_900.0; length = 12))
    iad = IADData(t = t, abscissa = zeros(12), abscissa_err = ones(12),
                  psi = collect(range(0.0, 2π; length = 12)),
                  parallax_factor = zeros(12), pm_factor = (t .- t[1]) ./ 365.25,
                  abscissa_kind = :absolute)
    Data(; iad, t_rv = rv ? t : Float64[], rv = rv ? zeros(12) : Float64[],
         rv_err = rv ? ones(12) : Float64[])
end

function _kq_params(; ext = ExternalPrior[], mass = :M_sec_driven, mode = AS_ONLY,
                    max_k = 1, modes = fill(mode, max_k))
    rv = any(m -> m != AS_ONLY, modes)
    data = _kq_data(rv)
    Params(; max_kplanet = max_k, planet_modes = modes,
           parametrization = ParametrizationConfig(time = :Mo, mass = mass),
           instruments = InstrumentConfig(rv = rv ? ["X"] : String[]), data,
           M_s = 1.0, stability = :none, external_priors = ext,
           priors = Dict{String, PriorSpec}("M_pri" => UniformPrior(0.5, 3.0)))
end

# The exact two-body K₁ (m/s), P in days, masses in M☉.
_kq_K(P, m1, m2, inc, e) = cbrt(2π * Nereus.GM_SUN_SI / (P * 86400.0)) *
                           m2 * sin(inc) / (m1 + m2)^(2/3) / sqrt(1 - e^2)

@testset "external prior on K₁ and q" begin
    pK = NormalPrior(21.3, 0.4, 0.0, 1e4)
    pq = NormalPrior(0.62, 0.02, 0.0, 1.0)
    p = _kq_params(; ext = [ExternalPrior(:K, pK, true, 1), ExternalPrior(:q, pq, true)])
    th = Theta(p)
    vals = Dict("P_k1" => 83.556, "M_sec_k1" => 0.9, "M_pri" => 1.45,
                "inc_k1" => 1.1, "sesinw_k1" => 0.3, "secosw_k1" => 0.4)
    for (n, v) in vals
        n in p.layout.names && set_param!(th, n, v)
    end
    e = 0.3^2 + 0.4^2
    K = _kq_K(83.556, 1.45, 0.9, 1.1, e)
    @test planet_K(th, 1) ≈ K rtol = 1e-6
    @test Nereus._external_prior_lp(th, [1]) ≈ logpdf(pK, K) + logpdf(pq, 0.9 / 1.45) rtol = 1e-6
    # carried by the likelihood every engine reads
    p0 = _kq_params(); th0 = Theta(p0); th0.values .= th.values
    @test rv_log_likelihood(th, _kq_data(false)) - rv_log_likelihood(th0, _kq_data(false)) ≈
          Nereus._external_prior_lp(th, [1]) rtol = 1e-8
    # only one planet's prior: `planet = 2` does not act on planet 1
    p2 = _kq_params(; ext = [ExternalPrior(:K, pK, true, 2)], max_k = 2)
    th2 = Theta(p2)
    @test Nereus._external_prior_lp(th2, [1]) == 0.0

    # under K_driven the q prior reads the derived M₂ (K and i through the mass function)
    pk = _kq_params(; ext = [ExternalPrior(:q, pq, true)], mass = :K_driven, mode = RVAS)
    thk = Theta(pk)
    for (n, v) in ("P_k1" => 83.556, "K_k1" => K, "M_pri" => 1.45, "inc_k1" => 1.1,
                   "sesinw_k1" => 0.3, "secosw_k1" => 0.4)
        set_param!(thk, n, v)
    end
    @test planet_M_sec(thk, 1) ≈ 0.9 rtol = 1e-6
    @test Nereus._external_prior_lp(thk, [1]) ≈ logpdf(pq, 0.9 / 1.45) rtol = 1e-5

    # refused where K is sampled, and an out-of-range planet
    @test_throws ArgumentError _kq_params(; ext = [ExternalPrior(:K, pK, true)],
                                         mass = :K_driven, mode = RVAS)
    @test_throws ArgumentError _kq_params(; ext = [ExternalPrior(:K, pK, true, 3)])
    @test_throws ArgumentError _kq_params(; ext = [ExternalPrior(:q, pq, false)])
end

@testset "external K₁ / q priors from a job config" begin
    ep = Nereus._build_external_prior(Dict("quantity" => "K", "planet" => 1,
        "prior" => Dict("type" => "NormalPrior", "args" => [21.3, 0.4, 0.0, 1e4])))
    @test ep.quantity === :K && ep.per_planet && ep.planet == 1
    @test ep.prior.lo == 0.0 && ep.prior.hi == 1e4
    ep = Nereus._build_external_prior(Dict("quantity" => "q",
        "prior" => Dict("type" => "NormalPrior", "args" => [0.62, 0.02, 0.0, 1.0])))
    @test ep.quantity === :q && ep.per_planet && ep.planet == 0
    # the keyword API spells it as `priors` does
    v = Nereus._as_external(Dict("quantity" => "K", "planet" => 1,
        "prior" => Dict("type" => "normal", "mu" => 21.3, "sigma" => 0.4, "lo" => 0.0)))
    @test only(v).quantity === :K && only(v).planet == 1 && only(v).per_planet
    # provenance names the planet
    p = _kq_params(; ext = [ExternalPrior(:K, NormalPrior(21.3, 0.4, 0.0, 1e4), true, 1)])
    prov = Nereus.provenance_block("pt_emcee", p)
    @test only(prov["external_priors"])["quantity"] == "K"
    @test only(prov["external_priors"])["planet"] == 1
end
