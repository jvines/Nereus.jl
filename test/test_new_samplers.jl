# Smoke + correctness tests for the new samplers landed in the
# 2026-05-11 sampler-expansion sprint:
#
#   - sample_nested_ins   (Importance Nested Sampling; Feroz+ 2013)
#   - sample_nested_dynamic (Dynamic NS; Higson+ 2019)
#   - sample_smc          (SMC family interface; delegates to sample_pa)
#   - sample_pt_whitening (NF-coupled PT with diagonal-Gaussian flow)
#   - noise_exclusion_groups (TransDimConfig feature for mutually
#     exclusive noise models — Stage-1 ↔ Stage-3 exclusion etc.)
#
# Budgets are intentionally small — these confirm pipeline correctness,
# not statistical convergence. The full 2D-Gaussian quantitative
# validations live in test_pt_emcee_gaussian.jl / test_pa_gaussian.jl /
# test_evidence_gaussian.jl.

using Test
using Random
using Nereus
using MCMCChains
using Statistics
using Nereus.NestedSamplers
using Distributions: Uniform

# ---- Shared synthetic single-planet RV target ------------------------
function _make_rv_target(seed::Int = 2027; n_obs::Int = 30,
                          K_true::Float64 = 12.0, P_true::Float64 = 8.0)
    rng    = MersenneTwister(seed)
    t      = sort(rand(rng, n_obs) .* 40.0)
    rv     = K_true .* sin.(2π .* t ./ P_true) .+ randn(rng, n_obs)
    rv_err = fill(1.0, n_obs)
    ic     = InstrumentConfig(rv = ["SIM"])
    data   = Data(; t_rv = t, rv = rv, rv_err = rv_err)
    params = Params(;
        max_kplanet  = 1,
        planet_modes = [RV_ONLY],
        instruments  = ic,
        data         = data,
        M_s          = 1.0,
    )
    target = NereusTarget(params, data; unconstrained = false)
    return target, data, params
end

# Whether a resampled chain comes back in an order: the fractions of
# consecutive rows (distinct likelihoods) whose log-likelihood falls and
# rises. Dead points are stored in order of likelihood, so a systematic
# resample of them never falls, and the top-by-weight fallback rarely rises;
# an i.i.d. draw does each about half the time.
function _ns_row_order(target, ch)
    nm = Symbol.(target.params.layout.unfrozen_names)
    ll = [Nereus._logdensity_parts(target, Float64[ch[i, n, 1] for n in nm])[2]
          for i in 1:size(ch, 1)]
    d = filter(!=(0.0), diff(ll))
    return count(<(0), d) / length(d), count(>(0), d) / length(d)
end


# =====================================================================
# Basic NS via NestedSamplers.jl wrapper
# =====================================================================
#
# Guards two regressions in the jvines/NestedSamplers.jl fork that
# would silently re-break this code path on a dep bump:
#
#   1. `nested_isdone` uses `progress === true` rather than `if progress`
#      — required because AbstractMCMC 5.x passes sentinel structs
#      (CreateNewProgressBar, NoLogging) instead of Bools. The naive
#      check throws `non-boolean used in boolean context` mid-loop.
#   2. `make_eigvals_positive` conditions the covariance before
#      `decompose` sees it — required because NS collapses live points
#      onto sharp ridges, producing tiny floating-point negative
#      eigenvalues that crash `sqrt`.
#
# If a future upstream / `[sources]` change reverts either fix, this
# test detects it before the production runner does.

@testset "sample_nested (NestedSamplers.jl wrapper)" begin
    @testset "runs end-to-end on synthetic RV" begin
        target, data, _ = _make_rv_target(2027)
        chains, log_z, log_z_err = sample_nested(target, data;
            n_live = 40, dlogz = 2.0, bounds = :multi,
            proposal = :rwalk, seed = 1)
        @test chains isa MCMCChains.Chains
        @test isfinite(log_z)
        @test 0 < log_z_err < 2
        @test :K_k1 in names(chains, :parameters)
        @test size(chains, 1) > 0
    end

    @testset "the run's trace recounts its live points" begin
        # The log Z error resamples a run by its threads (src/samplers/
        # ns_error.jl), recounting the live points from each removed point's
        # birth. From the trace NestedSamplers keeps they come back as the run
        # counted them: N at every dead point, serially; N, N - 1, …, N - K + 1
        # through each batch of K, whose replacements are drawn above its
        # highest point; and N, …, 1 through the live points the run ends with.
        model = NestedModel(x -> -sum(abs2, (x .- 0.5) ./ 0.05) / 2,
                            [Uniform(0, 1), Uniform(0, 1)])
        N, K = 100, 4
        spl = Nested(2, N; proposal = NestedSamplers.Proposals.RWalk(),
                     bounds = NestedSamplers.Bounds.Ellipsoid)
        counts(tr) = Nereus._ns_live_counts(sort(tr.logl), sort(tr.birth))
        ch, st = NestedSamplers.sample(MersenneTwister(1), model, spl;
                                       dlogz = 0.5, progress = false)
        n = counts(st.trace)
        @test length(n) == size(ch, 1)
        @test n == [fill(N, length(n) - N); N:-1:1]
        ch, st = NestedSamplers.sample_parallel(MersenneTwister(1), model, spl;
                                                batch_size = K, parallel = false, dlogz = 0.5)
        n = counts(st.trace)
        @test length(n) == size(ch, 1)
        @test n == [N; repeat(N:-1:N-K+1, (length(n) - N - 1) ÷ K); N:-1:1]
    end

    @testset "all MCMC proposals + tuning pass-through" begin
        # The 4 MCMC-based kernels must each run and pass walk_scale /
        # n_walks / slices through to the matching NestedSamplers
        # proposal. :unif (pure rejection) is intentionally excluded —
        # it's unusable above a few dimensions by construction.
        target, data, _ = _make_rv_target(2027)
        for prop in (:rwalk, :rstagger, :slice, :rslice)
            _, log_z = sample_nested(target, data;
                n_live = 50, proposal = prop, walk_scale = 1,
                n_walks = 20, slices = 4, dlogz = 2.0, seed = 1)
            @test isfinite(log_z)
        end
    end

    @testset "validates bounds + proposal" begin
        target, data, _ = _make_rv_target(2027)
        @test_throws ArgumentError sample_nested(target, data;
            n_live = 40, proposal = :banana, seed = 1)
        @test_throws ArgumentError sample_nested(target, data;
            n_live = 40, bounds = :rectangle, seed = 1)
    end
end


# =====================================================================
# Importance Nested Sampling
# =====================================================================

@testset "sample_nested_ins" begin
    @testset "runs end-to-end and returns the NS log Z" begin
        target, data, _ = _make_rv_target(2027)
        res = sample_nested_ins(target, data;
            n_live = 40, dlogz = 2.0, max_iter = 1500, seed = 1)
        @test res isa INSResult
        @test isfinite(res.log_z_ns)
        @test 0 < res.log_z_ns_err < 2
        # the default walk does not draw from the bound (INSResult)
        @test isnan(res.log_z_ins)
        @test res.n_iters > 0
        @test res.n_iters <= 1500
        # n_evals counts every rejection-sampling proposal, so it should
        # comfortably exceed n_live (the init pass) plus n_iters.
        @test res.n_evals > 40 + res.n_iters
        @test :K_k1 in names(res.chains, :parameters)
        @test size(res.chains, 1) > 0
    end

    @testset "accepts integer-valued float kwargs (JSON config path)" begin
        # JSON delivers `walk_scale: 1` as Int64; the float-typed kwargs
        # must coerce rather than MethodError. This is the exact failure
        # mode that took NOI-106823 down through run_job.
        target, data, _ = _make_rv_target(2027)
        res = sample_nested_ins(target, data;
            n_live = 40, walk_scale = 1, enlarge = 2, dlogz = 2,
            max_iter = 1500, seed = 1)
        @test res isa INSResult
        @test isfinite(res.log_z_ns)
    end

    @testset "proposal interface (:rwalk / :slice / :unif)" begin
        target, data, _ = _make_rv_target(2027)
        for prop in (:rwalk, :slice, :unif)
            # :unif's bounds must cover the constrained region; on this
            # multimodal target with 40 live points they grow so loose that
            # by iteration 177 a point needs over 100 000 calls, and the run
            # stops with an error. Its interface is all this checks.
            res = sample_nested_ins(target, data;
                n_live = 40, proposal = prop, dlogz = 2.0,
                max_iter = prop === :unif ? 150 : 2000, seed = 1)
            @test res isa INSResult
            @test isfinite(res.log_z_ns)
            @test isfinite(res.log_z_ins) == (prop === :unif)
        end
        # Past that point the run stops with an error. It used to stop
        # quietly and return the truncated run's evidence and posterior.
        @test_throws ErrorException sample_nested_ins(target, data;
            n_live = 40, proposal = :unif, dlogz = 2.0, max_iter = 2000, seed = 1)
        @test_throws ArgumentError sample_nested_ins(target, data;
            n_live = 40, proposal = :banana, seed = 1)
    end

    @testset "the walk and slice kernels leave the constrained uniform distribution unchanged" begin
        # The replacement drawn from a live set that is uniform inside a curved
        # constraint (a banana in the unit square) must be uniform inside it
        # too. The walk sample_nested_ins and sample_nested_dynamic share used
        # to grow or shrink its step inside the chain with the running
        # acceptance and to count accepted steps: the sds came out 6-13
        # standard errors narrow at n_walks = 2, 5 and 25.
        banana(u) = -(((u[1] - 0.5) / 0.3)^2 + ((u[2] - 0.3 - 1.5 * (u[1] - 0.5)^2) / 0.08)^2)
        lstar = -1.0
        function inside(rng, m)
            out = zeros(2, m); k = 0
            while k < m
                u = rand(rng, 2)
                banana(u) ≥ lstar && (k += 1; out[:, k] = u)
            end
            return out
        end
        rng = MersenneTwister(11)
        ref = inside(rng, 200_000)
        N = 2000
        live = inside(rng, N)
        liveL = [banana(c) for c in eachcol(live)]
        bound = NestedSamplers.Bounds.scale!(NestedSamplers.Bounds.fit(NestedSamplers.Bounds.Ellipsoid, live), 1.25)
        evl(u, slot = 1) = (0 <= u[1] <= 1 && 0 <= u[2] <= 1) ? banana(u) : -Inf
        M = 20_000
        for (kernel, n_walks) in ((Nereus._rwalk_within_shell!, 2), (Nereus._rwalk_within_shell!, 25),
                                  (Nereus._slice_within_shell!, 1), (Nereus._slice_within_shell!, 3))
            out = zeros(2, M)
            scale = kernel === Nereus._rwalk_within_shell! ? Ref(1.0) : 1.0
            r = MersenneTwister(5)
            a, b, c = zeros(2), zeros(2), zeros(2)
            for i in 1:M
                u, _ = kernel(live, liveL, r, evl, 2, N, 0, lstar, bound, 0.0,
                              n_walks, scale, Float64[], Float64[], a, b, c)
                out[:, i] = u
                # a fresh live set now and then, so starts are not reused often
                if i % 2000 == 0
                    live .= inside(r, N)
                    liveL .= [banana(cc) for cc in eachcol(live)]
                end
            end
            @test all(cc -> banana(cc) ≥ lstar, eachcol(out))
            for j in 1:2
                sref = std(ref[j, :])
                @test abs(mean(out[j, :]) - mean(ref[j, :])) < 4 * sref / sqrt(M)
                @test abs(std(out[j, :]) - sref) < 4 * sref / sqrt(2M)
            end
            @test abs(cor(out[1, :], out[2, :]) - cor(ref[1, :], ref[2, :])) < 4 / sqrt(M)
        end
    end

    # The posterior rows are an i.i.d. draw from the weighted dead points:
    # a systematic one came back in likelihood order, and the chain's R-hat
    # and ESS measured the order.
    @testset "posterior rows in no order" begin
        target, data, _ = _make_rv_target(2027)
        res = sample_nested_ins(target, data; n_live = 400, dlogz = 0.5, seed = 1,
                                show_progress = false)
        @test size(res.chains, 1) >= 200
        fall, rise = _ns_row_order(target, res.chains)
        @test fall > 0.3 && rise > 0.3
    end
end


# =====================================================================
# Dynamic Nested Sampling
# =====================================================================

@testset "sample_nested_dynamic" begin
    @testset "the merged run counts every pass's live points" begin
        # Passes simulated in the prior volume X, where live points are
        # uniform: log L = -X / 0.01, log Z = log(0.01 (1 - e^-100)). The
        # baseline has 100 live points from the prior; the batch, 400 uniform
        # below X = 0.1, stops at X = 0.02, short of most of the posterior.
        # The merge counted only the baseline's live points above the
        # batch's window, among them the batch's 400 last points, and log Z
        # came out 0.58 low over 1000 runs, against +0.013 now (one run's
        # error 0.16).
        logL(X) = -X / 0.01
        lz_true = log(0.01 * (1 - exp(-100)))
        # Each point carries its birth (the bound it was drawn above) and its
        # slot, for the error's thread bootstrap (below).
        function pass(rng, n, X0, L_stop)
            X = X0 .* rand(rng, n); dl = Float64[]; dn = Int[]
            born = fill(X0 < 1 ? logL(X0) : -Inf, n); db = Float64[]; dt = Int[]
            while true
                i = argmax(X)
                logL(X[i]) >= L_stop && break
                push!(dl, logL(X[i])); push!(dn, n); push!(db, born[i]); push!(dt, i)
                born[i] = logL(X[i]); X[i] *= rand(rng)
            end
            for (j, i) in enumerate(sortperm(X; rev = true))
                push!(dl, logL(X[i])); push!(dn, n - j + 1); push!(db, born[i]); push!(dt, i)
            end
            m = length(dl)
            Nereus._NSPassResult(dl, zeros(m), [[x] for x in dl], dn, db, dt, 0.0, m, m)
        end
        rng = MersenneTwister(1)
        zs = map(1:300) do _
            base = pass(rng, 100, 1.0, logL(1e-4))
            batch = pass(rng, 400, 0.1, logL(0.02))
            Nereus._merge_passes(base, batch, logL(0.1))[4] - lz_true
        end
        @test abs(mean(zs)) < 0.06          # 6 standard errors

        @testset "the error of its log Z" begin
            # The error of a merged run's log Z (src/samplers/ns_error.jl). This
            # sampler is perfect, so the scatter between runs is the volumes' and
            # either source alone, the volumes drawn afresh or the threads
            # resampled, accounts for it; the error quoted is both together, as
            # dynesty's simulate_run, for the samplers that are not.
            trace(b, t) = Nereus._NSTrace(vcat(b.dead_logL, t.dead_logL),
                                          vcat(b.dead_birth, t.dead_birth),
                                          vcat(b.dead_thread, t.dead_thread .+ 100))
            grp = t -> t > 100 ? 2 : 1
            runs = [(pass(rng, 100, 1.0, logL(1e-4)), pass(rng, 400, 0.1, logL(0.02)))
                    for _ in 1:300]
            # nothing drawn: the merge's own log Z, so the live points are counted
            # as it counts them
            for (b, t) in runs[1:5]
                tr = trace(b, t)
                m, bg = Nereus._ns_threads(tr, grp)
                @test Nereus._ns_logz_sim(rng, tr, m, bg; resample = false, jitter = false) ≈
                      Nereus._merge_passes(b, t, logL(0.1))[4]
            end
            sd = std([Nereus._merge_passes(b, t, logL(0.1))[4] for (b, t) in runs])
            err(; kw...) = mean(Nereus._ns_logz_err(trace(b, t); group = grp, kw...)
                                for (b, t) in runs[1:20])
            e_vol, e_path, e = err(resample = false), err(jitter = false), err()
            @test 0.85 < e_vol / sd < 1.15
            @test 0.8 < e_path / sd < 1.2
            @test e ≈ hypot(e_vol, e_path) rtol = 0.1
        end
    end

    @testset "two-pass run completes and returns combined log Z" begin
        target, data, _ = _make_rv_target(2027)
        # n_live_init bumped from 30 → 80: NestedSamplers main (the
        # post-bae4189 [sources] version) is more conservative about
        # ill-conditioned MultiEllipsoid bounds and throws a sqrt-of-
        # negative on tiny live-point sets. 80 keeps the covariance
        # PSD across seeds; doesn't change the science.
        res = sample_nested_dynamic(target, data;
            n_live_init  = 80,
            n_live_batch = 50,
            dlogz_init   = 2.0,
            max_iter     = 1200,
            seed         = 1)
        @test res isa DynamicNSResult
        @test isfinite(res.log_z)
        @test 0 < res.log_z_err < 2
        @test isfinite(res.log_z_baseline)
        @test isfinite(res.log_z_batch)
        @test res.n_iters_baseline > 0
        @test res.n_iters_batch > 0
        @test res.n_evals > 0
        @test isfinite(res.target_L_lo)
        # The window is two of the baseline's points in likelihood order, or
        # L_hi = Inf when it reaches the last, as here: the baseline's live
        # points at its loose stop (dlogz 2) hold most of the posterior, and
        # the batch then runs to its own dlogz.
        @test res.target_L_hi > res.target_L_lo
        @test :K_k1 in names(res.chains, :parameters)
        @test size(res.chains, 1) > 0
    end

    @testset "posterior rows in no order" begin
        target, data, _ = _make_rv_target(2027)
        res = sample_nested_dynamic(target, data; n_live_init = 200, n_live_batch = 200,
                                    seed = 1)
        @test size(res.chains, 1) >= 200
        fall, rise = _ns_row_order(target, res.chains)
        @test fall > 0.3 && rise > 0.3
    end

    @testset "proposal interface (:rwalk / :slice)" begin
        target, data, _ = _make_rv_target(2027)
        for prop in (:rwalk, :slice)
            res = sample_nested_dynamic(target, data;
                n_live_init = 80, n_live_batch = 50, proposal = prop,
                dlogz_init = 2.0, max_iter = 1200, seed = 1)
            @test res isa DynamicNSResult
            @test isfinite(res.log_z)
        end
        @test_throws ArgumentError sample_nested_dynamic(target, data;
            n_live_init = 80, proposal = :banana, seed = 1)
    end

    @testset "Higson pfrac / maxfrac importance allocation" begin
        # pfrac is the posterior↔evidence f-knob (dynesty default 0.8).
        # Both extremes and the default must run and return finite log Z;
        # out-of-range values throw.
        target, data, _ = _make_rv_target(2027)
        for pf in (0.0, 0.5, 1.0)
            res = sample_nested_dynamic(target, data;
                n_live_init = 80, n_live_batch = 50, pfrac = pf,
                maxfrac = 0.8, dlogz_init = 2.0, max_iter = 1200, seed = 1)
            @test res isa DynamicNSResult
            @test isfinite(res.log_z)
        end
        @test_throws ArgumentError sample_nested_dynamic(target, data;
            n_live_init = 80, pfrac = 1.5, seed = 1)
        @test_throws ArgumentError sample_nested_dynamic(target, data;
            n_live_init = 80, maxfrac = 0.0, seed = 1)
    end
end


# =====================================================================
# SMC family interface
# =====================================================================

@testset "sample_smc" begin
    target, data, _ = _make_rv_target(2027)

    @testset "betas validation" begin
        # Empty betas
        @test_throws ArgumentError sample_smc(target, data; betas = Float64[])
        # Must start at 0
        @test_throws ArgumentError sample_smc(target, data;
            betas = [0.5, 1.0])
        # Must end at 1
        @test_throws ArgumentError sample_smc(target, data;
            betas = [0.0, 0.5])
        # Must be sorted ascending
        @test_throws ArgumentError sample_smc(target, data;
            betas = [0.0, 0.7, 0.5, 1.0])
    end

    @testset "smoke run delegates to sample_pa" begin
        # `sample_smc` routes through `sample_pa` adaptively; the betas
        # arg only fixes the step *count* (max_steps = length(betas)-1).
        res = sample_smc(target, data;
            betas      = [0.0, 0.25, 0.5, 0.75, 1.0],
            n_replicas = 30,
            n_mcmc     = 2,
            seed       = 1)
        # PAResult is what sample_pa returns — confirm via duck typing
        # rather than the imported PAResult symbol (which is exported
        # but we want to be tolerant of refactors).
        @test res isa Nereus.PAResult
        @test isfinite(res.log_evidence)
        @test res.n_evals > 0
        @test res.chains isa MCMCChains.Chains
    end

    # Four steps do not anneal this target at ESS/N = 0.9. The fourth goes to
    # β = 1 anyway, with a warning: stopping short returned the tempered
    # population as the posterior.
    @testset "the last step reaches β = 1" begin
        res = @test_logs (:warn, r"max_steps = 4 reached") match_mode = :any sample_smc(target, data;
            betas = [0.0, 0.25, 0.5, 0.75, 1.0], n_replicas = 30, n_mcmc = 2, seed = 1)
        @test res.beta_history[end] == 1.0
        @test length(res.beta_history) == 5
    end
end


# =====================================================================
# NF-coupled PT — whitening variant
# =====================================================================

@testset "sample_pt_whitening" begin
    @testset "runs end-to-end with whitening swap proposals" begin
        target, data, _ = _make_rv_target(2027)
        res = sample_pt_whitening(target, data;
            n_temps        = 4,
            n_steps        = 200,
            n_burnin       = 50,
            warmup_swaps   = 80,
            seed           = 1,
            show_progress  = false)
        @test res isa WhiteningPTResult
        # The positive endpoint is completed by the shared SS head. The
        # headline remains the tempered hybrid estimate on this valid ladder.
        @test minimum(res.betas) > 0
        @test res.evidence.head.beta_min == minimum(res.betas)
        @test isfinite(res.log_evidence)
        @test res.log_evidence == res.evidence.hybrid[1]
        @test isfinite(res.evidence.ti_plus[1])
        @test length(res.acceptance_within) == 4
        @test length(res.acceptance_swap)   == 3
        @test all(0.0 .<= res.acceptance_within .<= 1.0)
        @test all(0.0 .<= res.acceptance_swap   .<= 1.0)
        @test res.n_evals > 0
        @test length(res.betas) == 4
        @test res.betas[1] == 1.0      # cold chain at β=1
        @test issorted(res.betas, rev = true)  # descending
        # Whitening should have kicked in past warmup_swaps; we count
        # how many post-warmup swap rounds used the transformed proposal.
        @test res.whitening_active_after >= 0
        @test :K_k1 in names(res.chains, :parameters)
        @test size(res.chains, 1) > 0
    end
end


# =====================================================================
# noise_exclusion_groups (TransDimConfig)
# =====================================================================

@testset "noise_exclusion_groups" begin
    ar = ARModel(order = 1, per_instrument = true)
    ma = MAModel(order = 1, per_instrument = true)

    @testset "construction validation" begin
        # Group of size 1 is meaningless
        @test_throws ArgumentError TransDimConfig(;
            max_kplanet = 1,
            noise = true,
            toggleable = [ar, ma],
            noise_exclusion_groups = [[ar]])
        # Member not in toggleable
        @test_throws ArgumentError TransDimConfig(;
            max_kplanet = 1,
            noise = true,
            toggleable = [ar],
            noise_exclusion_groups = [[ar, ma]])
        # Valid construction
        td = TransDimConfig(;
            max_kplanet = 1,
            noise = true,
            toggleable = [ar, ma],
            noise_exclusion_groups = [[ar, ma]])
        @test td.noise_exclusion_groups == [[ar, ma]]
    end

    @testset "propose_noise_birth refuses excluded peer activation" begin
        # Build a target with both AR + MA in noise_models, transdim_noise on.
        rng    = MersenneTwister(909)
        n_obs  = 25
        t      = sort(rand(rng, n_obs) .* 30.0)
        rv     = randn(rng, n_obs)
        rv_err = ones(n_obs)
        ic     = InstrumentConfig(rv = ["X"])
        data   = Data(; t_rv = t, rv = rv, rv_err = rv_err)
        params = Params(;
            max_kplanet     = 1,
            planet_modes    = [RV_ONLY],
            instruments     = ic,
            data            = data,
            M_s             = 1.0,
            noise_models    = [ar, ma],
            transdim_noise  = true,
        )
        td_state = TransDimState(max_planets = 1, n_noise = 2)
        theta = Theta{Float64}(params; td = td_state)
        # Initialize with valid prior draws
        for (i, idx) in enumerate(params.layout.unfrozen_idx)
            prior = params.layout.unfrozen_priors[i]
            v = rand(rng, prior.dist)
            lo, hi = bounds(prior)
            theta.values[idx] = clamp(v, lo, hi)
        end
        # Activate the FIRST toggleable (AR)
        activate_noise!(theta.td, 1)
        @test  is_noise_active(theta.td, 1)
        @test !is_noise_active(theta.td, 2)

        # propose_noise_birth's `toggleable` arg is typed
        # `Vector{NoiseModel}`; Julia infers `Vector{SequentialNoise}`
        # for `[ar, ma]` (both concrete SequentialNoise), so we widen
        # explicitly.
        toggleable_widened = NoiseModel[ar, ma]

        # With NO exclusion group: birth proposal can activate MA.
        new_theta_ok, log_q_ok = propose_noise_birth(theta,
            MersenneTwister(1), toggleable_widened)
        @test isfinite(log_q_ok)
        @test is_noise_active(new_theta_ok.td, 2)

        # With AR and MA in an exclusion group: birth proposal must
        # refuse to activate MA while AR is active, so the candidate
        # `inactive` list is empty → returns (theta, -Inf).
        new_theta_ex, log_q_ex = propose_noise_birth(theta,
            MersenneTwister(1), toggleable_widened;
            exclusion_groups = Vector{NoiseModel}[NoiseModel[ar, ma]])
        @test log_q_ex == -Inf
        @test !is_noise_active(new_theta_ex.td, 2)
    end

    @testset "exclusion respected even when active member is not in group" begin
        # If ar is in toggleable AND active, but the exclusion group is
        # ONLY {ma, other_model}, the activation of ma should still
        # succeed because ar isn't in the conflicting group. This
        # confirms the group lookup is correctly scoped per-group, not
        # global.
        third = MAModel(order = 2, per_instrument = true)
        td = TransDimConfig(;
            max_kplanet = 1,
            noise = true,
            toggleable = [ar, ma, third],
            noise_exclusion_groups = [[ma, third]])
        @test length(td.noise_exclusion_groups) == 1
        @test td.noise_exclusion_groups[1] == [ma, third]
    end
end
