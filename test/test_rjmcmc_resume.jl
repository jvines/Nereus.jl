# rjmcmc checkpoints and resume (src/checkpoint.jl).
#
# The contract: a run stopped at any iteration and continued with
# `resume = true` is bit-identical to one that ran straight through, so a run
# that has not mixed can simply be extended. The split points below cross
# everything that carries state between iterations: the RWM scale adaptation
# (all of warmup), the circular warmup trace (recorded over iterations
# 201-400), the re-cut that ends it (400), the informed-birth periodogram
# caches, the noise toggle, and a finished run extended past its own end.
#
# `n_samples` counts only the draws after warmup, so no finished run ends
# inside warmup; a killed one does, and `_RJMCMC_STOP_AT` makes the kill.
using Test
using Nereus
using Nereus: Params, Data, InstrumentConfig, NereusTarget, TransDimConfig,
              NoiseModel, ActivityDecorrelation
using Random
using Serialization

const _RJ_N = 50
const _RJ_RNG = MersenneTwister(99)
const _RJ_T = sort!(80.0 .* rand(_RJ_RNG, _RJ_N))
const _RJ_ACT = 3.0 .* sin.(2π .* _RJ_T ./ 11.0)
# The phase put Mo's posterior across the 0/2π seam while informed births placed
# Mo at the periodogram phase as if ω = 0. Placed at the phase minus ω, as is
# correct, the chain settles in a low-e mode with Mo near 4.2 rad, clear of the
# seam, and no seed re-cuts; the re-cut itself is tested directly at the end.
const _RJ_RV = 30.0 .* sin.(2π .* _RJ_T ./ 4.23 .+ 6.0) .+ _RJ_ACT .+
               1.5 .* randn(_RJ_RNG, _RJ_N)
const _RJ_BIS = _RJ_ACT .+ randn(_RJ_RNG, _RJ_N)

# A fresh target per run: the re-cut moves circular windows on the target
# itself. And a fresh `td` with it: toggleable noise models are matched to the
# target's by identity.
function _rj_setup(rv; td_kw = (;), params_kw = (;), data_kw = (;))
    data = Data(; t_rv = _RJ_T, rv = rv, rv_err = fill(1.5, _RJ_N),
                  rv_inst = ones(Int, _RJ_N), indicators = Dict("bis" => _RJ_BIS),
                  indicator_errs = Dict("bis" => fill(1.0, _RJ_N)), data_kw...)
    ad = ActivityDecorrelation(indicators = ["bis"])
    params = Params(; max_kplanet = 2, planet_modes = fill(RV_ONLY, 2),
                      instruments = InstrumentConfig(rv = ["I1"]), data = data,
                      M_s = 1.0, noise_models = NoiseModel[ad], transdim_noise = true,
                      parametrization = ParametrizationConfig(time = :Mo),
                      priors = Dict{String,PriorSpec}(
                          "P_k1" => LogUniformPrior(2.0, 20.0),
                          "P_k2" => LogUniformPrior(2.0, 20.0),
                          "K_k1" => LogUniformPrior(1.0, 100.0),
                          "K_k2" => LogUniformPrior(1.0, 100.0),
                          # Keep the checkpoint fixture's noise-toggle path fixed.
                          "sigma_I1" => NormalPrior(5.0, 5.0, 0.0, 50.0)), params_kw...)
    # Keep the proposal mix used to select the noise-toggle checkpoint seed.
    td = TransDimConfig(; max_kplanet = 2, noise = true, toggleable = NoiseModel[ad],
                          transdim_fraction = 0.3, alias_jump_fraction = 0.2,
                          birth_weights = [0.3, 0.7], td_kw...)
    return NereusTarget(params, data; unconstrained = false), data, td
end

# The seed is picked so that the straight run exercises everything the splits
# must carry: the planet at 4.23 d (some seeds trap the only planet on its
# 8.5 d alias, where adding the true one is Hill-unstable), AD toggling rather
# than on throughout. (It was also picked for a re-cut of the circular windows,
# which no seed gives since the :Mo anchor fix, see above.) With the
# birth/death ratios corrected (informed planet deaths, noise selection term),
# seed 5 trapped on the alias; seed 59 does both.
const _RJ_KW = (n_warmup = 400, seed = 59, within_model = :rwm, show_progress = false)

# The informed-birth caches are process-global: every run starts them cold, as
# a fresh process does.
function _rj_run(n_samples; rv = _RJ_RV, td_kw = (;), params_kw = (;), data_kw = (;),
                 kw...)
    tg, data, td = _rj_setup(rv; td_kw, params_kw, data_kw)
    Nereus.reset_transdim_caches!()
    chains, n_evals = sample_rjmcmc(tg, data; td, merge(_RJ_KW, (; n_samples, kw...))...)
    return (; chains, n_evals, windows = Nereus.circular_windows(tg.params))
end

# A run killed after iteration `at`, its checkpoint written.
function _rj_killed(at, n_samples; kw...)
    Nereus._RJMCMC_STOP_AT[] = at
    try
        _rj_run(n_samples; kw...)
        return false
    catch e
        e isa InterruptException || rethrow()
        return true
    finally
        Nereus._RJMCMC_STOP_AT[] = 0
    end
end

_iter(path) = open(deserialize, path).state.chains[1].iter
_cube(r) = r.chains.value.data

@testset "rjmcmc resume" begin
    @test :checkpoint in Base.kwarg_decl(first(methods(sample_rjmcmc)))  # run_job's default

    full = _rj_run(600)
    # Everything the splits must carry was exercised.
    # (The re-cut at 400 runs and its trace is carried, but leaves the windows
    # where they are; `ext.windows == full.windows` below still compares them.)
    @test 0 < sum(full.chains[:n_planets]) < 2 * 600
    @test 0 < sum(full.chains[:noise_active_1]) < 600

    path = joinpath(mktempdir(), "rjmcmc_state.jls")
    @test _rj_killed(150, 600; checkpoint = path)      # warmup, before the trace
    @test isfile(path) && !isfile(path * ".tmp") && _iter(path) == 150
    @test _rj_killed(300, 600; checkpoint = path, resume = true)   # inside the trace
    @test _iter(path) == 300
    @test _rj_killed(399, 600; checkpoint = path, resume = true)
    # The state a straight run saves on the eve of the re-cut, the trace and
    # the RWM adaptation included, is the state the split run saves there.
    straight = joinpath(mktempdir(), "rjmcmc_state.jls")
    @test _rj_killed(399, 600; checkpoint = straight)
    a, b = (open(deserialize, p).state.chains[1] for p in (straight, path))
    @test a.circ.tick == b.circ.tick == 199 && a.circ.draws == b.circ.draws
    for f in (:values, :log_pi, :log_L, :n_evals, :widths)
        @test getfield(a, f) == getfield(b, f)
    end
    for f in (:rwm_sigmas, :rwm_attempts, :rwm_accepts)
        @test getfield(a.ws, f) == getfield(b.ws, f)
    end
    @test _rj_killed(400, 600; checkpoint = path, resume = true)   # the re-cut
    @test _iter(path) == 400
    mid = _rj_run(250; checkpoint = path, resume = true)   # a finished run ...
    ext = _rj_run(600; checkpoint = path, resume = true)   # ... extended

    # Identical to the uninterrupted run, bit for bit.
    @test _cube(ext) == _cube(full)
    @test names(ext.chains) == names(full.chains)
    @test ext.n_evals == full.n_evals
    @test ext.windows == full.windows
    # The finished 250-sample run kept the first 250 draws of it.
    @test _cube(mid) == _cube(full)[1:250, :, :]

    # Resuming at the checkpoint's own iteration runs nothing and returns the same.
    same = _rj_run(600; checkpoint = path, resume = true)
    @test _cube(same) == _cube(full)
    @test same.n_evals == full.n_evals

    # Refusals: no checkpoint, a different run, a total shorter than the saved.
    @test_throws ArgumentError _rj_run(600; resume = true)
    @test_throws ArgumentError _rj_run(600; checkpoint = path * ".none", resume = true)
    for (kw, field) in (((n_warmup = 300,), "n_warmup"), ((seed = 6,), "seed"),
                        ((within_model = :slice,), "within_model"),
                        ((td_kw = (alias_jump_fraction = 0.1,),), "td_alias_jump_fraction"),
                        ((rv = _RJ_RV .+ 1.0,), "data"),
                        # Model settings that change no name and no prior, and
                        # a scalar of the data: each changes the posterior.
                        ((params_kw = (stability = :none,),), "model"),
                        ((params_kw = (M_s = 0.8,),), "model"),
                        ((data_kw = (t_ref = 10.0,),), "data"))
        err = try _rj_run(800; checkpoint = path, resume = true, kw...); nothing
              catch e; e end
        @test err isa ArgumentError && occursin(field, err.msg)
    end
    @test_throws ArgumentError _rj_run(500; checkpoint = path, resume = true)
end

@testset "rjmcmc resume, two chains" begin
    kw = (n_chains = 2, within_model = :slice)
    full = _rj_run(400; kw...)                       # 200 draws per chain

    path = joinpath(mktempdir(), "rjmcmc_state.jls")
    _rj_run(200; kw..., checkpoint = path)           # finished at 100 per chain
    ext = _rj_run(400; kw..., checkpoint = path, resume = true)
    @test _cube(ext) == _cube(full)
    @test ext.n_evals == full.n_evals

    # A chain the checkpoint holds nothing for (killed before its first
    # checkpoint) starts from its seed, which is where it was -- provided the
    # straight run did not re-cut the circular windows. The windows live on the
    # one Params every chain shares, so a resume takes the re-cut ones before
    # any chain starts, and a chain restarted from nothing then warms up in the
    # re-cut chart instead of the original one: the same target, not the same
    # draws. Seed 59 re-cuts here (the resume above covers that); seed 5 does
    # not, and is where "restarted from its seed" is exact.
    kw5 = (; kw..., seed = 5)
    full5 = _rj_run(400; kw5...)
    @test full5.windows == Nereus.circular_windows(_rj_setup(_RJ_RV)[1].params)
    path5 = joinpath(mktempdir(), "rjmcmc_state.jls")
    _rj_run(200; kw5..., checkpoint = path5)
    raw = open(deserialize, path5)
    Nereus.write_checkpoint(path5, "rjmcmc", raw.fingerprint,
                            (; chains = Any[raw.state.chains[1], nothing]))
    redo = _rj_run(400; kw5..., checkpoint = path5, resume = true)
    @test _cube(redo) == _cube(full5)
    @test redo.n_evals == full5.n_evals
end

@testset "rjmcmc fingerprint reads the whole model" begin
    fp(tg, data) = Nereus.run_fingerprint(tg.params, data)
    # A target rebuilt from scratch, new vectors and Dicts throughout, matches.
    @test fp(_rj_setup(_RJ_RV)[1:2]...) == fp(_rj_setup(_RJ_RV)[1:2]...)

    # Through Julia 1.12, Base.hash reads only a sample of an array of 8192
    # entries or more. Find a point of a 20000-point light curve it skips:
    # changing that point must still change the fingerprint. From 1.13 Base
    # reads every entry, and a middle point stands in.
    n = 20_000
    t = collect(range(0.0, 27.0; length = n))
    f = 1.0 .+ 1e-4 .* sin.(t)
    h0 = hash(f)
    i = findfirst(1:n) do i
        old = f[i]
        f[i] = old + 1e-6
        missed = hash(f) == h0
        f[i] = old
        missed
    end
    i = something(i, n ÷ 2)
    g = copy(f)
    g[i] += 1e-6
    phot(flux) = Data(; t_rv = _RJ_T, rv = _RJ_RV, rv_err = fill(1.5, _RJ_N),
                        t_phot = t, flux = flux, flux_err = fill(1e-4, n))
    tg = _rj_setup(_RJ_RV)[1]
    @test fp(tg, phot(f)).data != fp(tg, phot(g)).data
    @test fp(tg, phot(f)).data == fp(tg, phot(copy(f))).data
end

# The re-cut itself, on this target's own Mo window: draws across the seam move
# it, draws clear of the seam leave it put. (The resume test above depends on
# where the chain's Mo mode happens to fall; this one does not.)
@testset "rjmcmc target: Mo window re-cut" begin
    params = _rj_setup(_RJ_RV)[1].params
    i = findfirst(==("Mo_k1"), params.layout.names[params.layout.unfrozen_idx])
    lo = Nereus.bounds(params.layout.unfrozen_priors[i])[1]
    rng = MersenneTwister(3)
    across = lo .+ mod.(0.15 .* randn(rng, 2000), 2π)          # straddles lo ≡ lo + 2π
    win = Nereus.recut_circular_param!(params, i, across)
    @test win !== nothing
    @test win[2] - win[1] ≈ 2π
    # the moved seam sits far from the draws, which are near lo (mod 2π)
    @test abs(mod(win[1] - lo + π, 2π) - π) > 1.0
    @test Nereus.bounds(params.layout.unfrozen_priors[i]) == win
    clear = win[1] .+ π .+ 0.15 .* randn(rng, 2000)            # mid-window: nothing moves
    @test Nereus.recut_circular_param!(params, i, clear) === nothing
end
