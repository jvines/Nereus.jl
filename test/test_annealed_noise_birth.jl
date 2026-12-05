# Annealed (bridged) reversible-jump birth for noise models.
#
# The idea is Jose's and it is old: propose a birth, run a few MCMC steps to let
# the newborn settle, THEN decide. `climb_newborn!` already does exactly that
# and is restricted to burn-in, because done naively it is not reversible — you
# optimise the candidate before judging it, so births are accepted more often
# than the posterior warrants and the chain drifts to higher dimension.
#
# The annealed construction makes it reversible by bridging
#   rho_0 = prior_A * L_A * q(u)   ->   rho_T = prior_B * L_B
# and accumulating sum_t (b_t - b_{t-1}) * [log rho_T - log rho_0] along the way.
#
# THE TEST THAT MATTERS is the reduction: with a SINGLE bridge stage no
# relaxation happens and log W must collapse to the ordinary RJ acceptance
# exponent, to machine precision. That is what catches a mis-accumulated
# weight — the failure mode that produces plausible, wrong occupancies.
using Test
using Nereus
using Nereus: Params, Data, InstrumentConfig, NereusTarget, Theta,
              TransDimState, NoiseModel, PlanetDataSources,
              ActivityDecorrelation, ActivityJitter, CeleriteRotation, MaternGP,
              propose_noise_birth, propose_noise_birth_annealed,
              propose_noise_death, propose_noise_death_annealed, ErrorScale,
              propose_noise_swap,
              rv_log_likelihood, log_prior, _noise_model_slots,
              _noise_block_logprior
using Random, Statistics, LinearAlgebra

@testset "AD proposals preserve frozen coefficients" begin
    t = collect(range(0.0, 9.0; length = 32))
    bis = sin.(t)
    fwhm = 0.7 .* bis .+ 0.4 .* cos.(1.3 .* t)
    data = Data(; t_rv = t, rv = 1.5 .* bis .+ 2.0 .* fwhm .+ 0.05 .* sin.(0.4 .* t),
        rv_err = ones(length(t)), rv_inst = ones(Int, length(t)),
        indicators = Dict("bis" => bis, "fwhm" => fwhm),
        normalize_indicators = false)
    old_informed = Nereus.AD_INFORMED_BIRTH[]
    Nereus.AD_INFORMED_BIRTH[] = true
    try
        for mode in (:frozen, :mixed, :free)
            @testset "$mode" begin
                ad = ActivityDecorrelation(indicators = ["bis", "fwhm"])
                params = Params(; max_kplanet = 0, planet_modes = PlanetDataSources[],
                    instruments = InstrumentConfig(rv = ["I1"]), data,
                    noise_models = NoiseModel[ad], transdim_noise = true, stability = :none,
                    priors = Dict{String,PriorSpec}(
                        "gamma_I1" => FixedPrior(0.0), "sigma_I1" => FixedPrior(1.0),
                        "C_bis_I1" => mode === :free ? UniformPrior(-1e6, 1e6) : FixedPrior(1.5),
                        "C_fwhm_I1" => mode === :frozen ? FixedPrior(-0.75) : UniformPrior(-1e6, 1e6)))
                th = Theta{Float64}(params; td = TransDimState(max_planets = 0, n_noise = 1))
                th.values[params.layout.unfrozen_idx] .= 0.0
                names, mu, F = Nereus.ad_ols_fit(th, data, ad)
                expected_names = mode === :frozen ? String[] : mode === :mixed ?
                    ["C_fwhm_I1"] : ["C_bis_I1", "C_fwhm_I1"]
                @test names == expected_names
                if mode === :frozen
                    @test isempty(mu)
                    @test F === nothing
                else
                    preds, vars = Nereus.rv_predictions(th, data)
                    w = 1.0 ./ vars
                    X = mode === :mixed ? reshape(fwhm, :, 1) : hcat(bis, fwhm)
                    residual = data.rv .- preds .- (mode === :mixed ? 1.5 .* bis : zeros(length(t)))
                    expected = (X' * (X .* w) + 1e-8I) \ (X' * (w .* residual))
                    @test mu ≈ expected rtol = 1e-12 atol = 1e-12
                end

                fixed_slots = [params.layout.name_to_idx[nm] for nm in ("C_bis_I1", "C_fwhm_I1")
                    if params.layout.name_to_idx[nm] ∉ params.layout.unfrozen_idx]
                parts = Ref{Any}()
                born, birth_ratio = propose_noise_birth(th, MersenneTwister(311), NoiseModel[ad]; data, parts)
                @test born.td.noise_active[1]
                @test born.values[fixed_slots] == th.values[fixed_slots]
                setup = Nereus._noise_birth_q_setup(th, 1, data)
                evaluated = Nereus._noise_birth_q_eval(setup, th, 1, born.values)
                @test isfinite(birth_ratio)
                @test parts[].log_q_fwd ≈ evaluated atol = 1e-12
                @test birth_ratio ≈ -evaluated atol = 1e-12
                died, death_ratio = propose_noise_death(born, MersenneTwister(312), NoiseModel[ad]; data)
                @test !died.td.noise_active[1]
                @test died.values == born.values
                @test birth_ratio + death_ratio ≈ 0.0 atol = 1e-12
                if mode === :frozen
                    @test birth_ratio == death_ratio == 0.0
                end

                vals = copy(th.values)
                drawn = Nereus._swap_ad_q(th, ad, data, MersenneTwister(313), vals; mode = :draw)
                evaluated_swap = Nereus._swap_ad_q(th, ad, data, MersenneTwister(314), vals; mode = :eval)
                @test vals[fixed_slots] == th.values[fixed_slots]
                @test isfinite(drawn)
                @test drawn ≈ evaluated_swap atol = 1e-12
                if mode === :frozen
                    @test drawn == evaluated_swap == 0.0
                end
            end
        end
    finally
        Nereus.AD_INFORMED_BIRTH[] = old_informed
    end
end

@testset "annealed noise birth" begin
    P_ROT, N, SIG = 8.0, 60, 1.5
    rng0 = MersenneTwister(4242)
    t = sort(rand(rng0, N)) .* 70.0
    act = 5.0 .* (sin.(2π .* t ./ P_ROT) .+ 0.4 .* sin.(4π .* t ./ P_ROT .+ 0.5))
    rv = act .+ SIG .* randn(rng0, N)
    bis = act .+ 1.5 .* randn(rng0, N)
    data = Data(t_rv = t, rv = rv, rv_err = fill(SIG, N), rv_inst = ones(Int, N),
                indicators = Dict("bis" => bis),
                indicator_errs = Dict("bis" => fill(1.0, N)))
    rvmax = maximum(abs, rv)

    function build(nm)
        params = Params(; max_kplanet = 0, planet_modes = PlanetDataSources[],
            instruments = InstrumentConfig(rv = ["I1"]), data = data,
            priors = Dict{String,PriorSpec}(
                "gamma_I1" => UniformPrior(-3rvmax, 3rvmax),
                "sigma_I1" => LogUniformPrior(0.2, 12.0)),
            noise_models = NoiseModel[nm], transdim_noise = true,
            stability = :none)
        th = Theta{Float64}(params)
        th.td = TransDimState(max_planets = 0, n_noise = 1)
        # A freshly constructed Theta leaves inactive-model slots at junk, so
        # `log_prior` is -Inf there and nothing can bridge FROM it. Seat every
        # unfrozen parameter inside its own prior first. (In the sampler this
        # is handled by spike_slab_log_prior, which conditions on the active
        # set — that difference is why the annealed move takes the caller's
        # prior function rather than assuming one.)
        rr = MersenneTwister(99)
        for (i, slot) in enumerate(params.layout.unfrozen_idx)
            lo, hi = bounds(params.layout.unfrozen_priors[i])
            v = rand(rr, params.layout.unfrozen_priors[i].dist)
            th.values[slot] = clamp(v, lo, hi)
        end
        return params, th
    end
    loglik(x) = rv_log_likelihood(x, data)
    logpri(x) = log_prior(x)

    @testset "one bridge stage == ordinary RJ birth" begin
        for nm in (CeleriteRotation(channel = :rv), MaternGP(),
                   ActivityDecorrelation(indicators = ["bis"]))
            params, th = build(nm)
            tog = NoiseModel[nm]
            checked = 0
            for trial in 1:10
                # identical RNG stream => identical drawn candidate
                a_cand, a_acc, a_ll = propose_noise_birth_annealed(
                    th, MersenneTwister(900 + trial), tog, loglik, logpri;
                    data = data, n_bridge = 1)
                isfinite(a_acc) || continue
                b_cand, b_lqr = propose_noise_birth(
                    th, MersenneTwister(900 + trial), tog; data = data)
                isfinite(b_lqr) || continue
                # ordinary RJ exponent at the same candidate
                ll_new = loglik(b_cand); ll_old = loglik(th)
                slots = _noise_model_slots(b_cand, 1)
                rj = (logpri(b_cand) + ll_new) - (logpri(th) + ll_old) + b_lqr
                @test a_acc ≈ rj atol = 1e-8
                checked += 1
            end
            @test checked > 0
        end
    end

    @testset "bridging does not change the target, only the path" begin
        # More bridge stages must still produce a FINITE, usable exponent and a
        # candidate that respects the model's bounds. (Correctness of the
        # stationary distribution is the reduction test above plus the
        # occupancy gates; here we only guard against NaN/out-of-bounds.)
        nm = CeleriteRotation(channel = :rv)
        params, th = build(nm)
        tog = NoiseModel[nm]
        for nb in (1, 2, 4, 8)
            fin = 0
            for trial in 1:6
                cand, acc, ll = propose_noise_birth_annealed(
                    th, MersenneTwister(50 + trial), tog, loglik, logpri;
                    data = data, n_bridge = nb, n_relax = 2)
                isfinite(acc) || continue
                fin += 1
                @test isfinite(ll)
                for slot in _noise_model_slots(cand, 1)
                    uf = findfirst(==(slot), params.layout.unfrozen_idx)
                    lo, hi = bounds(params.layout.unfrozen_priors[uf])
                    @test lo <= cand.values[slot] <= hi
                end
            end
            @test fin > 0
        end
    end

    @testset "relaxation improves the newborn's fit" begin
        # Not a correctness property — an efficiency one, and the entire point
        # of the move. With bridging the accepted candidate should sit at a
        # better likelihood than the raw draw more often than not.
        nm = CeleriteRotation(channel = :rv)
        params, th = build(nm)
        tog = NoiseModel[nm]
        better = 0; total = 0
        for trial in 1:25
            raw, lqr = propose_noise_birth(th, MersenneTwister(trial), tog;
                                           data = data)
            isfinite(lqr) || continue
            ll_raw = loglik(raw)
            _, acc, ll_br = propose_noise_birth_annealed(
                th, MersenneTwister(trial), tog, loglik, logpri;
                data = data, n_bridge = 8, n_relax = 3)
            (isfinite(acc) && isfinite(ll_raw) && isfinite(ll_br)) || continue
            total += 1
            ll_br > ll_raw && (better += 1)
        end
        @test total > 0
        @test better > total ÷ 2
    end

    @testset "one bridge stage death == ordinary RJ death" begin
        for nm in (CeleriteRotation(channel = :rv), MaternGP(),
                   ActivityDecorrelation(indicators = ["bis"]))
            params, th = build(nm)
            tog = NoiseModel[nm]
            th.td.noise_active[1] = true
            checked = 0
            for trial in 1:10
                a_cand, a_acc, a_ll = propose_noise_death_annealed(
                    th, MersenneTwister(700 + trial), tog, loglik, logpri;
                    data = data, n_bridge = 1)
                b_cand, b_lqr = propose_noise_death(
                    th, MersenneTwister(700 + trial), tog; data = data)
                (isfinite(a_acc) && isfinite(b_lqr)) || continue
                rj = (logpri(b_cand) + loglik(b_cand)) - (logpri(th) + loglik(th)) + b_lqr
                @test a_acc ≈ rj atol = 1e-8
                @test a_ll ≈ loglik(b_cand) atol = 1e-10
                checked += 1
            end
            @test checked > 0
        end
    end

    @testset "annealed birth + annealed death sample P(M | D)" begin
        # One toggleable model with ONE parameter (ErrorScale), everything else
        # frozen, so the exact posterior odds are a 1-D quadrature. The chain
        # uses the sampler's move mix: half birth, half death (each annealed
        # over 6 stages), plus a within-model step on the parameter. The
        # annealed birth paired with the INSTANTANEOUS death is not reversible
        # and over-occupies the model; the time-reversed annealed death is.
        Nn = 40
        r0 = MersenneTwister(31)
        tt = sort(rand(r0, Nn)) .* 50.0
        ee = fill(1.0, Nn)
        yy = 1.2 .* randn(r0, Nn)              # errors underestimated by ~20%
        dd = Data(t_rv = tt, rv = yy, rv_err = ee, rv_inst = ones(Int, Nn))
        es = ErrorScale()
        pp = Params(; max_kplanet = 0, planet_modes = PlanetDataSources[],
            instruments = InstrumentConfig(rv = ["I1"]), data = dd,
            priors = Dict{String,PriorSpec}(
                "gamma_I1" => FixedPrior(0.0), "sigma_I1" => FixedPrior(0.0),
                "errscale_I1" => LogUniformPrior(0.3, 3.0)),
            noise_models = NoiseModel[es], transdim_noise = true, stability = :none)
        th = Theta{Float64}(pp)
        th.td = TransDimState(max_planets = 0, n_noise = 1)
        si = pp.layout.name_to_idx["errscale_I1"]
        th.values[si] = 1.0
        ll(x) = rv_log_likelihood(x, dd)
        lp(x) = log_prior(x)
        # exact: Z_off = L(off); Z_on = ∫ p(s) L(s) ds (log-uniform prior)
        L_off = ll(th)
        on = Theta{Float64}(pp); on.td = TransDimState(max_planets = 0, n_noise = 1)
        on.td.noise_active[1] = true; on.values .= th.values
        grid = range(log(0.3), log(3.0), length = 4001)
        vals = map(grid) do u
            on.values[si] = exp(u); ll(on)
        end
        mx = maximum(vals)
        Z_on = log(sum(exp.(vals .- mx)) * step(grid) / (log(3.0) - log(0.3))) + mx
        p_exact = 1 / (1 + exp(L_off - Z_on))
        @test 0.2 < p_exact < 0.8                    # the toy must be sensitive

        function run_chain(paired::Bool; n_iter = 30_000, seed = 5)
            rng = MersenneTwister(seed)
            x = Theta{Float64}(pp); x.td = TransDimState(max_planets = 0, n_noise = 1)
            x.values .= th.values
            cur_ll = ll(x); cur_lp = lp(x)
            n_on = 0
            for it in 1:n_iter
                if rand(rng) < 0.5
                    if rand(rng) < 0.5
                        c, a, l = propose_noise_birth_annealed(x, rng, NoiseModel[es], ll, lp;
                                      data = dd, n_bridge = 6, n_relax = 2,
                                      ll_current = cur_ll, lp_current = cur_lp)
                    elseif paired
                        c, a, l = propose_noise_death_annealed(x, rng, NoiseModel[es], ll, lp;
                                      data = dd, n_bridge = 6, n_relax = 2,
                                      ll_current = cur_ll, lp_current = cur_lp)
                    else
                        c, lq = propose_noise_death(x, rng, NoiseModel[es]; data = dd)
                        l = isfinite(lq) ? ll(c) : NaN
                        a = isfinite(lq) ? (l + lp(c)) - (cur_ll + cur_lp) + lq : -Inf
                    end
                    if isfinite(a) && log(rand(rng)) < a
                        x = c; cur_ll = l; cur_lp = lp(x)
                    end
                elseif x.td.noise_active[1]
                    old = x.values[si]
                    nv = old * exp(0.3 * randn(rng))
                    if 0.3 <= nv <= 3.0
                        x.values[si] = nv
                        l2 = ll(x); p2 = lp(x)
                        # log-scale step: Hastings log(nv/old)
                        if log(rand(rng)) < (l2 + p2) - (cur_ll + cur_lp) + log(nv / old)
                            cur_ll = l2; cur_lp = p2
                        else
                            x.values[si] = old
                        end
                    end
                end
                n_on += x.td.noise_active[1]
            end
            return n_on / n_iter
        end
        p_paired = run_chain(true)
        @test abs(p_paired - p_exact) < 0.03
        # The old pairing is measurably off on the same toy (guards the test's
        # sensitivity, so a future change cannot pass it by accident).
        p_old = run_chain(false)
        @test p_old - p_exact > 0.05
    end

    @testset "birth/death sample the uniform discrete prior at β = 0" begin
        # Three toggleable models in one exclusion group: the allowed states
        # are none, W, R, A, and noise toggles carry no prior, so at β = 0 the
        # occupancy must be 1/4 each. The selection term of the noise
        # birth/death once had the wrong sign; the round trip still summed to
        # zero, but "none" came out (3/1)² = 9× too likely: 0.75 against 0.08.
        es = ErrorScale(); rot = CeleriteRotation(channel = :rv)
        ad = ActivityDecorrelation(indicators = ["bis"], derivative = false,
                                   label = "lin")
        nms = NoiseModel[es, rot, ad]
        groups = [NoiseModel[es, rot, ad]]
        params = Params(; max_kplanet = 0, planet_modes = PlanetDataSources[],
            instruments = InstrumentConfig(rv = ["I1"]), data = data,
            priors = Dict{String,PriorSpec}(
                "gamma_I1" => UniformPrior(-3rvmax, 3rvmax),
                "sigma_I1" => LogUniformPrior(0.2, 12.0)),
            noise_models = nms, transdim_noise = true, stability = :none)
        for annealed in (false, true)
            rng = MersenneTwister(annealed ? 11 : 7)
            th = Theta{Float64}(params)
            th.td = TransDimState(max_planets = 0, n_noise = 3)
            for (i, slot) in enumerate(params.layout.unfrozen_idx)
                lo, hi = bounds(params.layout.unfrozen_priors[i])
                th.values[slot] = clamp(rand(rng, params.layout.unfrozen_priors[i].dist), lo, hi)
            end
            counts = zeros(Int, 4)
            n_iter = 40_000
            for _ in 1:n_iter
                if rand(rng) < 0.5
                    if annealed
                        c, a, _ = propose_noise_birth_annealed(th, rng, nms,
                            loglik, logpri; data = data, exclusion_groups = groups,
                            beta = 0.0, n_bridge = 3)
                    else
                        c, q = propose_noise_birth(th, rng, nms; data = data,
                                                   exclusion_groups = groups)
                        a = isfinite(q) ? logpri(c) - logpri(th) + q : -Inf
                    end
                else
                    if annealed
                        c, a, _ = propose_noise_death_annealed(th, rng, nms,
                            loglik, logpri; data = data, exclusion_groups = groups,
                            beta = 0.0, n_bridge = 3)
                    else
                        c, q = propose_noise_death(th, rng, nms; data = data,
                                                   exclusion_groups = groups)
                        a = isfinite(q) ? logpri(c) - logpri(th) + q : -Inf
                    end
                end
                if isfinite(a) && log(rand(rng)) < a
                    th = Theta{Float64}(params, copy(c.values); td = copy(c.td))
                end
                on = findfirst(i -> th.td.noise_active[i], 1:3)
                # Within-model moves, as the sampler's stretch provides: a
                # prior-invariant (β = 0) random walk on the active model's
                # parameters. Without them a parameter only ever takes values
                # the informed birth drew, and the chain cannot reach the
                # prior's tails in any finite run (AD's OLS draw is narrow).
                if on !== nothing
                    for slot in _noise_model_slots(th, on)
                        uf = findfirst(==(slot), params.layout.unfrozen_idx)
                        lo, hi = bounds(params.layout.unfrozen_priors[uf])
                        old = th.values[slot]
                        w = (isfinite(lo) && isfinite(hi)) ? hi - lo : abs(old) + 1
                        lp0 = logpri(th)
                        th.values[slot] = old + 0.3 * w * randn(rng)
                        lp1 = logpri(th)
                        (isfinite(lp1) && log(rand(rng)) < lp1 - lp0) ||
                            (th.values[slot] = old)
                    end
                end
                counts[on === nothing ? 1 : on + 1] += 1
            end
            occ = counts ./ n_iter
            @test all(abs.(occ .- 0.25) .< 0.03)
        end
    end

    @testset "within-group swap samples the uniform prior at β = 0" begin
        # Swap-only chain over the members of one exclusion group (exactly one
        # active), plus prior-invariant within-model moves: 1/3 each. Guards
        # the swap's informed (GP-hint / AD-OLS) densities in both directions.
        es = ErrorScale(); rot = CeleriteRotation(channel = :rv)
        ad = ActivityDecorrelation(indicators = ["bis"], derivative = false,
                                   label = "lin")
        nms = NoiseModel[es, rot, ad]
        params = Params(; max_kplanet = 0, planet_modes = PlanetDataSources[],
            instruments = InstrumentConfig(rv = ["I1"]), data = data,
            priors = Dict{String,PriorSpec}(
                "gamma_I1" => UniformPrior(-3rvmax, 3rvmax),
                "sigma_I1" => LogUniformPrior(0.2, 12.0)),
            noise_models = nms, transdim_noise = true, stability = :none)
        rng = MersenneTwister(23)
        th = Theta{Float64}(params)
        th.td = TransDimState(max_planets = 0, n_noise = 3)
        for (i, slot) in enumerate(params.layout.unfrozen_idx)
            lo, hi = bounds(params.layout.unfrozen_priors[i])
            th.values[slot] = clamp(rand(rng, params.layout.unfrozen_priors[i].dist), lo, hi)
        end
        th.td.noise_active[1] = true
        counts = zeros(Int, 3)
        n_iter = 30_000
        for _ in 1:n_iter
            c, q = propose_noise_swap(th, rng, nms, nms; data = data)
            a = isfinite(q) ? logpri(c) - logpri(th) + q : -Inf
            if isfinite(a) && log(rand(rng)) < a
                th = Theta{Float64}(params, copy(c.values); td = copy(c.td))
            end
            on = findfirst(i -> th.td.noise_active[i], 1:3)
            for slot in _noise_model_slots(th, on)
                uf = findfirst(==(slot), params.layout.unfrozen_idx)
                lo, hi = bounds(params.layout.unfrozen_priors[uf])
                old = th.values[slot]
                w = (isfinite(lo) && isfinite(hi)) ? hi - lo : abs(old) + 1
                lp0 = logpri(th)
                th.values[slot] = old + 0.3 * w * randn(rng)
                lp1 = logpri(th)
                (isfinite(lp1) && log(rand(rng)) < lp1 - lp0) ||
                    (th.values[slot] = old)
            end
            counts[on] += 1
        end
        occ = counts ./ n_iter
        @test all(abs.(occ .- 1/3) .< 0.03)
    end

    @testset "rjmcmc noise toggles sample the discrete prior across groups" begin
        # The rotation GP (R) and a Matérn GP (M) in one exclusion group, an
        # activity jitter (J) outside it: the allowed states are {}, M, R, J,
        # M+J, R+J, uniform when the likelihood is flat (errors of 1e4 against
        # amplitudes of order the data). Not ErrorScale, whose likelihood scales
        # as s^-n whatever the errors, and not ActivityDecorrelation, whose OLS
        # birth is likelihood shaped and far wider than its prior on flat data,
        # so it toggles a few dozen times in 30k steps and the occupancy is
        # noise. Two defects this catches: a death that counted the reverse
        # birth's choices without the groups (rjmcmc, pt and daedalus called it
        # so) gets R+J -> R wrong, since M is not activatable there; and a swap
        # chosen only when a member is active (birth/death otherwise) made each
        # member twice as likely as "none" at the default swap rate of 0.5.
        # Keep the activity-jitter prior small relative to the formal errors:
        # its default 2e4 m/s cap would make this likelihood non-flat.
        es = MaternGP(); rot = CeleriteRotation(channel = :rv)
        ad = ActivityJitter(indicator = "rhk")
        flat = Data(t_rv = t, rv = rv, rv_err = fill(1e4, N), rv_inst = ones(Int, N),
                    indicators = Dict("rhk" => abs.(bis) .+ 1.0),
                    indicator_errs = Dict("rhk" => fill(1e4, N)))
        params = Params(; max_kplanet = 0, planet_modes = PlanetDataSources[],
            instruments = InstrumentConfig(rv = ["I1"]), data = flat,
            priors = Dict{String,PriorSpec}(
                "gamma_I1" => UniformPrior(-3rvmax, 3rvmax),
                "sigma_I1" => LogUniformPrior(0.2, 12.0),
                "jit_base_rhk_I1" => HalfCauchyPrior(SIG, 12.0)),
            noise_models = NoiseModel[es, rot, ad], transdim_noise = true,
            stability = :none)
        tg = NereusTarget(params, flat; unconstrained = false)
        tdc = Nereus.TransDimConfig(; max_kplanet = 0, planets = false, noise = true,
            toggleable = NoiseModel[es, rot, ad],
            noise_exclusion_groups = [NoiseModel[es, rot]], transdim_fraction = 0.5)
        chains, _ = Nereus.sample_rjmcmc(tg, flat; td = tdc, n_samples = 30_000,
                                         n_warmup = 2_000, seed = 3,
                                         within_model = :rwm, show_progress = false)
        a = [vec(Array(chains[Symbol("noise_active_$k")])) .> 0.5 for k in 1:3]
        lab = [(a[1][i], a[2][i], a[3][i]) for i in eachindex(a[1])]
        states = [(false, false, false), (true, false, false), (false, true, false),
                  (false, false, true), (true, false, true), (false, true, true)]
        @test all(s -> s in states, lab)
        occ = [count(==(s), lab) / length(lab) for s in states]
        @test all(abs.(occ .- 1/6) .< 0.04)
    end

    @testset "n_bridge must be at least 1" begin
        nm = CeleriteRotation(channel = :rv)
        params, th = build(nm)
        @test_throws ArgumentError propose_noise_birth_annealed(
            th, MersenneTwister(1), NoiseModel[nm], loglik, logpri;
            data = data, n_bridge = 0)
    end
end
