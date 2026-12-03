# Default RV jitter prior: Gaia RVS gets LogUniform(0.1, 2e4) m/s, an imprecise
# instrument's cap follows its own errors, precise instruments keep N(5, 5^2) on (0, 50].

using Nereus, Test, Distributions, Random, Statistics, MCMCChains

@testset "default RV jitter prior" begin
    rng = MersenneTwister(7)
    function mk(names, errs_per_inst)
        tt = Float64[]; rv = Float64[]; er = Float64[]; ii = Int[]
        for (k, e) in enumerate(errs_per_inst)
            n = length(e)
            append!(tt, 58000.0 .+ 7 .* (1:n) .+ k .+ 2_400_000.5)
            append!(rv, randn(rng, n) .* e); append!(er, e); append!(ii, fill(k, n))
        end
        return Data(; t_rv = tt, rv = rv, rv_err = er, rv_inst = ii)
    end
    function sigma_prior(names, errs; label)
        d = mk(names, errs)
        p = Params(; max_kplanet = 1, planet_modes = [RV_ONLY],
                   instruments = InstrumentConfig(rv = names), data = d, stability = :none)
        return p.config.priors["sigma_$label"]
    end
    stats(pr) = (pr.dist.untruncated.μ, pr.dist.untruncated.σ, bounds(pr)...)

    names = ["HARPS", "GAIA_RVS"]
    errs = [fill(1.0, 30), fill(500.0, 20)]
    g = sigma_prior(names, errs; label = "GAIA_RVS")
    @test g.dist isa Distributions.LogUniform
    @test bounds(g) == (0.1, 2.0e4)
    @test bounds(sigma_prior(["HARPS", "Gaia"], errs; label = "Gaia")) == (0.1, 2.0e4)

    # precise instruments are unchanged, next to a Gaia series or alone
    @test stats(sigma_prior(names, errs; label = "HARPS")) == (5.0, 5.0, 0.0, 50.0)
    @test stats(sigma_prior(["HARPS"], [fill(3.0, 30)]; label = "HARPS")) == (5.0, 5.0, 0.0, 50.0)
    @test stats(sigma_prior(["X"], [fill(16.0, 30)]; label = "X")) == (5.0, 5.0, 0.0, 50.0)

    # an imprecise (non-Gaia) instrument is not capped below 3x its errors
    mu, sd, lo, hi = stats(sigma_prior(["LOW"], [fill(200.0, 30)]; label = "LOW"))
    @test lo == 0.0 && hi >= 3 * 200.0
    @test mu > 5.0 && sd > 5.0

    # A capped jitter biases the fit: 400 m/s of real scatter on top of 100 m/s errors.
    # The best jitter within the old cap is the cap itself and the likelihood
    # loses hundreds of nats against the jitter the default now allows.
    n = 200
    err = fill(100.0, n); y = randn(rng, n) .* sqrt(100.0^2 + 400.0^2)
    ll(s) = sum(logpdf.(Normal.(0.0, sqrt.(err .^ 2 .+ s^2)), y))
    old_hi = 50.0
    new_hi = bounds(sigma_prior(["LOW"], [err]; label = "LOW"))[2]
    best(hi) = maximum(ll, range(0.0, hi; length = 2001))
    @test new_hi > old_hi
    @test best(new_hi) - best(old_hi) > 50
    @test best(2.0e4) - best(old_hi) > 50     # the Gaia default reaches it
end

@testset "jitter piled at its upper bound warns" begin
    rng = MersenneTwister(3)
    arr = zeros(Float64, 1000, 1, 4)
    for k in 1:4
        arr[:, 1, k] .= 50.0 .- abs.(0.2 .* randn(rng, 1000))
    end
    ch = Chains(arr, [:sigma_HARPS])
    pb = Dict(:sigma_HARPS => (0.0, 50.0))
    @test_logs (:warn, r"jitter posterior piled against its prior's upper bound: sigma_HARPS") match_mode = :any Nereus.assess_fit(ch; prior_bounds = pb, jitter = ["sigma_HARPS"])
    # a jitter at zero is still no rail and no warning
    arr[:, 1, :] .= abs.(0.2 .* randn(rng, 1000, 4))
    @test_logs Nereus.assess_fit(Chains(arr, [:sigma_HARPS]); prior_bounds = pb, jitter = ["sigma_HARPS"])
end
