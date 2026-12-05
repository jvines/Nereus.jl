# The circular wrap (src/samplers/circular_wrap.jl).
#
# pt_emcee charts a full-circle angle on [lo, lo + 2π) and fixes that chart for
# the recorded run after its burn-in re-cuts. The stretch and DE moves cannot
# cross the seam, so a mode sitting on it at that point burns in as two lobes
# that nothing but swaps connects. The wrap is a Metropolis move around the
# circle that crosses it.
#
# The assertions pin:
#   * the map stays in the window, and T_{−δ} ∘ T_δ = id (the pairing detailed
#     balance needs);
#   * which coordinates are offered the move;
#   * the sampler: a posterior centred on the seam, with no re-cut (n_burnin =
#     0) and every walker started in the upper lobe. Without the move the cold
#     rung never reaches the lower lobe; with it, the share of each lobe matches
#     a reference run whose window puts the mode in its interior;
#   * fit_health measures a wrapped angle in the reporting window.

using Nereus, Random, Statistics, Test
using Nereus: circular_wraps, circular_wrap!, CIRCULAR_PERIOD

@testset "circular wrap" begin

    _blk(Mo) = (P = LogUniformPrior(12.0, 12.6), K = LogUniformPrior(1.0, 100.0),
                sesinw = UniformPrior(-1.0, 1.0), secosw = UniformPrior(-1.0, 1.0),
                Mo = Mo)
    _target(t, rv; Mo = UniformPrior(0.0, 2π)) = build_target(
        planets = (b = _blk(Mo),),
        rv = (HARPS = (data = (t = t, rv = rv, rv_err = fill(2.0, length(t))),
                       sigma = LogUniformPrior(0.01, 10.0)),))

    # The seam-centred planet of test_circular.jl: e = 0.3, Mo = 0.02 rad, so
    # the Mo posterior (a few hundredths of a radian wide) straddles 0 ≡ 2π.
    Mo_true = 0.02
    truth = Dict("P_k1" => 12.3, "K_k1" => 25.0, "sesinw_k1" => sqrt(0.3) * sin(1.0),
                 "secosw_k1" => sqrt(0.3) * cos(1.0), "Mo_k1" => Mo_true,
                 "gamma_HARPS" => 0.0, "sigma_HARPS" => 3.0)
    function _seam_data()
        rng = MersenneTwister(42)
        N = 60
        t = sort(2_455_000.5 .+ 200 .* rand(rng, N))
        tg0 = _target(t, zeros(N))
        th = Theta{Float64}(tg0.params)
        for (nm, v) in truth
            set_param!(th, nm, nm == "sigma_HARPS" ? 0.01 : v)
        end
        model, _ = rv_predictions(th, tg0.data)
        return t, model .+ sqrt(2.0^2 + 3.0^2) .* randn(rng, N)
    end

    @testset "the map stays in the window and is its own inverse at −δ" begin
        rng = MersenneTwister(1)
        for _ in 1:2000
            lo = 4π * rand(rng) - 2π
            x = [lo + CIRCULAR_PERIOD * rand(rng)]
            δ = 4π * rand(rng) - 2π
            y = copy(x)
            circular_wrap!(y, 1, δ, lo)
            @test lo <= y[1] < lo + CIRCULAR_PERIOD + 1e-12
            @test abs(rem2pi(y[1] - x[1] - δ, RoundNearest)) < 1e-12
            circular_wrap!(y, 1, -δ, lo)
            @test abs(rem2pi(y[1] - x[1], RoundNearest)) < 1e-12
        end
    end

    @testset "offered to full-circle angles only" begin
        t, rv = _seam_data()
        p = _target(t, rv).params
        nm = p.layout.unfrozen_names
        @test [nm[d] for d in circular_wraps(p)] == ["Mo_k1"]
        # An arc is the user's own wall, not a chart: no wrap.
        @test isempty(circular_wraps(_target(t, rv; Mo = UniformPrior(0.0, 3.0)).params))
    end

    @testset "pt_emcee carries a seam-centred angle across the seam" begin
        t, rv = _seam_data()
        lower(v) = mean(x -> x < π, v)     # share of the draws in [0, π)
        # Reference: the window puts the mode in its interior, so the stretch
        # alone samples it; the share above 0 is the lower lobe's.
        tr = _target(t, rv; Mo = UniformPrior(-π, π))
        r = sample_pt_emcee(tr, tr.data; n_temps = 4, n_walkers = 32, n_steps = 3000,
                            n_burnin = 1000, seed = 3, show_progress = false,
                            bridge_headline = false)
        f_ref = mean(>(0), vec(Array(r.chains[:Mo_k1])))
        # Most of the mode sits above 0 (measured: 0.91), so the lower lobe is
        # the bulk of the posterior and the cut run without the move misses it.
        @test 0.3 < f_ref < 0.98

        # The window [0, 2π) cuts the mode; no burn-in, so no re-cut, and every
        # walker starts in the upper lobe, at Mo = 2π − 0.03.
        function _cut(wrap)
            tg = _target(t, rv)
            nm = tg.params.layout.unfrozen_names
            x0 = [n == "Mo_k1" ? 2π - 0.03 : truth[n] for n in nm]
            res = sample_pt_emcee(tg, tg.data; n_temps = 1, n_walkers = 32,
                                  n_steps = 3000, n_burnin = 0, seed = 3, init = x0,
                                  circular_wrap = wrap, extend_burnin = false,
                                  show_progress = false, bridge_headline = false)
            v = vec(Array(res.chains[:Mo_k1]))[(end ÷ 3):end]
            return v
        end
        # The premise: without the move the lower lobe is never reached.
        @test lower(_cut(0.0)) < 0.02
        # With it, each lobe gets its posterior share.
        f = lower(_cut(0.2))
        @test abs(f - f_ref) < 0.12
    end

    @testset "fit_health reads a wrapped angle in the reporting window" begin
        t, rv = _seam_data()
        p = _target(t, rv).params
        w = Dict("Mo_k1" => (-7.6, -7.6 + 2π), "Omega_k9" => (0.0, 2π))
        @test Nereus._drop_wrapped_windows(w, p) == Dict("Omega_k9" => (0.0, 2π))
        @test Nereus._wraps_circular(Dict("sampler" => Dict("name" => "pt_emcee")))
        @test !Nereus._wraps_circular(Dict("sampler" => Dict("name" => "pt_emcee",
                                        "kwargs" => Dict("circular_wrap" => 0))))
        @test !Nereus._wraps_circular(Dict("sampler" => Dict("name" => "nested")))
    end
end
