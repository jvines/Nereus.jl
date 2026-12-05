# pt_emcee checkpoints and resume (src/checkpoint.jl).
#
# The contract: a run stopped at any step and continued with `resume = true` is
# bit-identical to one that ran straight through, so a run that has not mixed
# can simply be extended. The split points below cross everything that carries
# state between steps: the burn-in re-cut of the circular Mo (steps 40 and 80),
# the ladder adaptation (step 50), the stranded-walker prune (step 50), the end
# of burn-in, and a finished run extended past its own end.
using Test
using Nereus
using Random
using Serialization
using MCMCChains

Random.seed!(7)
const _RS_N = 60
const _RS_T0 = 2_460_000.0                        # full BJD_TDB; phases measured from here
const _RS_T = _RS_T0 .+ sort!(400 .* rand(_RS_N))
const _RS_RV = 40.0 .* sin.(2π .* (_RS_T .- _RS_T0) ./ 4.23) .+ 1.5 .* randn(_RS_N)

# A fresh target per run: the re-cut moves circular windows on the target itself.
_rs_target(rv = _RS_RV; kw...) = build_target(; kw...,
    planets = (b = (P = LogUniformPrior(4.0, 4.5), K = LogUniformPrior(10.0, 90.0),
                    sesinw = UniformPrior(-1.0, 1.0), secosw = UniformPrior(-1.0, 1.0),
                    Mo = UniformPrior(0.0, 2pi)),),
    rv = (SIM = (data = (t = _RS_T, rv = rv, rv_err = fill(1.5, _RS_N)),
                 sigma = LogUniformPrior(0.5, 10.0)),))

const _RS_KW = (n_temps = 4, n_walkers = 20, n_burnin = 80, seed = 42,
                adapt_ladder = true, show_progress = false, bridge_headline = false)

_rs_run(n_steps; kw...) = (tg = _rs_target(); sample_pt_emcee(tg, tg.data; _RS_KW..., n_steps, kw...))
# (step, parameter, walker); `Array(chains)` would stack the walkers.
_cube(r) = r.chains.value.data

@testset "pt_emcee resume" begin
    # Keep at least 100 steps so drift is a diagnostic, not just `nothing`.
    full = _rs_run(200)

    path = joinpath(mktempdir(), "pt_emcee_state.jls")
    _rs_run(60; checkpoint = path)                    # stops inside burn-in
    @test isfile(path) && !isfile(path * ".tmp")
    mid = _rs_run(120; checkpoint = path, resume = true)   # a finished run ...
    ext = _rs_run(200; checkpoint = path, resume = true)   # ... extended

    # Identical to the uninterrupted run, bit for bit.
    @test _cube(ext) == _cube(full)
    @test ext.betas == full.betas
    @test ext.acceptance_within == full.acceptance_within
    @test ext.acceptance_swap == full.acceptance_swap
    @test ext.n_evals == full.n_evals
    @test ext.ladder.betas == full.ladder.betas
    @test ext.ladder.swap_rate == full.ladder.swap_rate
    @test isequal(ext.log_evidence, full.log_evidence)
    @test isequal(ext.drift, full.drift)
    # The finished 120-step run kept the first 40 post-burn-in steps of it.
    @test _cube(mid) == _cube(full)[1:40, :, :]

    # Resuming at the checkpoint's own step runs nothing and returns the same.
    same = _rs_run(200; checkpoint = path, resume = true)
    @test _cube(same) == _cube(full)

    # Reuse this fixed-seed run's checkpoint to reconstruct its output with
    # the old copying finaliser. No additional sampling is needed.
    saved = open(deserialize, path).state
    rows = same.n_trimmed * _RS_KW.n_walkers
    samples = saved.samples[(rows + 1):saved.keep_idx, :]
    lp = saved.lp_samples[(rows + 1):saved.keep_idx]
    samples_with_lp = hcat(samples, lp)
    n_steps = size(samples, 1) ÷ _RS_KW.n_walkers
    cube = Array{Float64,3}(undef, n_steps, size(samples_with_lp, 2), _RS_KW.n_walkers)
    for w in 1:_RS_KW.n_walkers, s in 1:n_steps
        row = (s - 1) * _RS_KW.n_walkers + w
        for d in 1:size(cube, 2)
            cube[s, d, w] = samples_with_lp[row, d]
        end
    end
    params = _rs_target().params
    old_chains = MCMCChains.Chains(cube, vcat(Symbol.(params.layout.unfrozen_names), [:lp]))
    old_chains = Nereus.with_density_columns(old_chains, params)
    # Before releasing the draw buffers, drift read these same trimmed rows
    # at the end of finalisation. Recompute that result independently of Chains.
    old_drift = Nereus._pt_drift(samples, size(samples, 1), _RS_KW.n_walkers, params;
                                sampler = "pt_emcee", de_move = Nereus.DE_MOVE_DEFAULT)
    @test old_drift !== nothing
    @test isequal(same.drift, old_drift)
    @test isequal(same.chains.value, old_chains.value)
    @test names(same.chains) == names(old_chains)
    @test isequal(same.log_evidence, full.log_evidence)
    for f in fieldnames(typeof(full.evidence))
        @test isequal(getfield(same.evidence, f), getfield(full.evidence, f))
        @test isequal(getfield(ext.evidence, f), getfield(full.evidence, f))
    end
    @test isequal(same.drift, full.drift)

    # Refusals: no checkpoint, a different run, a total shorter than the saved.
    @test_throws ArgumentError _rs_run(150; resume = true)
    @test_throws ArgumentError _rs_run(150; checkpoint = path * ".none", resume = true)
    err = try _rs_run(200; checkpoint = path, resume = true, n_walkers = 24); nothing
          catch e; e end
    @test err isa ArgumentError && occursin("n_walkers", err.msg)
    err = try (tg = _rs_target(_RS_RV .+ 1.0);
               sample_pt_emcee(tg, tg.data; _RS_KW..., n_steps = 200,
                               checkpoint = path, resume = true)); nothing
          catch e; e end
    @test err isa ArgumentError && occursin("data", err.msg)
    @test_throws ArgumentError _rs_run(100; checkpoint = path, resume = true)
end

# The fingerprint (src/checkpoint.jl) covers the whole model and every data
# point, and is the same for a copy rebuilt in another process.
@testset "checkpoint fingerprint" begin
    tg = _rs_target()
    rt(x) = (io = IOBuffer(); serialize(io, x); seekstart(io); deserialize(io))
    @test Nereus.content_hash(tg.params.config) == Nereus.content_hash(rt(tg.params.config))
    @test Nereus.content_hash(tg.data) == Nereus.content_hash(rt(tg.data))
    a = rand(20_000); b = copy(a); b[10_001] += 1e-9    # Base.hash samples this long an array
    @test Nereus.content_hash(a) != Nereus.content_hash(b)
    @test Nereus.content_hash(Dict(:a => 1, :b => 2)) ==
          Nereus.content_hash(Dict(:b => 2, :a => 1))

    # A model change that touches no prior, name or data point: refused as "model".
    path = joinpath(mktempdir(), "pt_emcee_state.jls")
    _rs_run(30; checkpoint = path)
    tg2 = _rs_target(; external_priors = [ExternalPrior(:ecc, BetaPrior(0.867, 3.03), true)])
    err = try sample_pt_emcee(tg2, tg2.data; _RS_KW..., n_steps = 60, checkpoint = path,
                              resume = true); nothing
          catch e; e end
    @test err isa ArgumentError && occursin("model", err.msg)
end
