using Test, Nereus, Random, Distributions, Serialization

@testset "stray checkpoint fingerprint compatibility" begin
    mktempdir() do dir
        path = joinpath(dir, "checkpoint")
        legacy = (seed = 17,)
        state = (step = 1,)
        Nereus.write_checkpoint(path, "pt_emcee", legacy, state)
        @test Nereus.read_checkpoint(path, "pt_emcee", legacy) == state
        for dlnp in (1.0, 50.0), every in (1, 999)
            disabled = (; legacy..., stray_reset = false, stray_dlnp = dlnp,
                          stray_every = every)
            @test Nereus.read_checkpoint(path, "pt_emcee", disabled) == state
        end
        disabled = (; legacy..., stray_reset = false, stray_dlnp = 20.0,
                      stray_every = 100)
        enabled = merge(disabled, (; stray_reset = true))
        # The compatibility rule covers absent stray_* fields only.
        @test Nereus.read_checkpoint(path, "pt_emcee",
            merge(disabled, (; stray_future = 1))) == state
        @test_throws ArgumentError Nereus.read_checkpoint(path, "pt_emcee", enabled)
        @test_throws ArgumentError Nereus.read_checkpoint(path, "pt_emcee",
            merge(disabled, (; seed = 18)))
        @test_throws ArgumentError Nereus.read_checkpoint(path, "pt_emcee",
            merge(disabled, (; other_setting = 1)))
        for recorded in (disabled, enabled)
            Nereus.write_checkpoint(path, "pt_emcee", recorded, state)
            @test Nereus.read_checkpoint(path, "pt_emcee", recorded) == state
            for change in ((; stray_reset = !recorded.stray_reset),
                           (; stray_dlnp = 21.0), (; stray_every = 101))
                @test_throws ArgumentError Nereus.read_checkpoint(path, "pt_emcee",
                    merge(recorded, change))
            end
            @test_throws ArgumentError Nereus.read_checkpoint(path, "pt_emcee", legacy)
        end
    end
end

# At times separated by one period, a circular RV orbit with zero observed
# velocity has two phase modes, at pi/2 and 3pi/2. A normal phase prior makes
# the second mode 50 ln p lower. Nearly frozen stretch moves isolate the reset
# from ordinary mixing; checkpoint seeding puts three walkers in each minor mode.
# The prior spans less than one period, keeping this fixture off the circular re-cut.
function _stray_target()
    build_target(time_anchor = :Mo,
        planets = (b = (P = 3.0, K = 1.0, sesinw = 0.0, secosw = 0.0,
            Mo = NormalPrior(pi / 2, pi / 10, 0.1, 6.1)),),
        rv = (X = (data = (t = 2459000.0 .+ [0.0, 3.0, 6.0, 9.0],
            rv = zeros(4), rv_err = fill(0.01, 4)), gamma = 0.0, sigma = 0.0),))
end
const _STRAY_KW = (n_temps = 2, betas = [1.0, 0.0], n_walkers = 12,
    n_burnin = 20, stray_every = 5, prune_stranded = false,
    adapt_ladder = true, ladder_adapt_window = 5, trim_burnin = true,
    stretch_a = 1.0 + 1e-10, de_move = 0.0, seed = 17,
    show_progress = false, bridge_headline = false, diag_every = 5)
function _stray_seed(path; enabled = true)
    tg = _stray_target()
    sample_pt_emcee(tg, tg.data; _STRAY_KW..., n_steps = 1,
                    stray_reset = enabled, init = [pi / 2], checkpoint = path)
    ck = open(deserialize, path)
    s = ck.state
    @test size(s.state) == (2, 12, 1)
    ps = tg.params.layout.unfrozen_priors[1]
    for t in 1:2, w in 10:12
        x = 3pi / 2 + (w - 11) * 1e-3
        s.state[t, w, 1] = x
        s.logπ[t, w] = logpdf(ps, x)
        # The phase is the only free parameter; evaluate its physical posterior.
        s.logL[t, w] = Nereus.logdensity_bounded(tg, [x]) - s.logπ[t, w]
    end
    @test s.logπ[1, 1] - s.logπ[1, 11] > 40
    if !enabled
        # A pre-feature checkpoint has neither reset settings nor a counter.
        @test !haskey(ck.fingerprint, :stray_reset)
        legacy = (; (k => v for (k, v) in pairs(s) if k !== :stray_resets)...)
        ck = merge(ck, (; state = legacy))
    end
    open(io -> serialize(io, ck), path, "w")
end
function _stray_continue(path, steps; enabled = true, kw...)
    tg = _stray_target()
    sample_pt_emcee(tg, tg.data; _STRAY_KW..., n_steps = steps,
        stray_reset = enabled, checkpoint = path, resume = true, kw...)
end
@testset "pt_emcee burn-in stray reset" begin
    mktempdir() do dir
        on, off, repeat, split = joinpath.(Ref(dir), ["on", "off", "repeat", "split"])
        _stray_seed(on); _stray_seed(off; enabled = false)
        cp(on, repeat); cp(on, split)
        r = _stray_continue(on, 24; progress_log = joinpath(dir, "progress.jsonl"))
        no = _stray_continue(off, 24; enabled = false)
        again = _stray_continue(repeat, 24)
        _stray_continue(split, 11)
        resumed = _stray_continue(split, 24)
        # First recorded step follows burn-in, for every cold walker.
        @test all(abs.(r.chains.value.data[1, 1, :] .- pi / 2) .< 0.1)
        @test all(occursin("stray_resets", line) for line in eachline(joinpath(dir, "progress.jsonl")))
        @test any(no.chains.value.data[1, 1, :] .> 4.5)
        @test r.stray_resets == 6
        @test no.stray_resets == 0
        @test r.chains.value.data == again.chains.value.data == resumed.chains.value.data
        @test r.stray_resets == resumed.stray_resets
        @test r.n_evals == resumed.n_evals
        saved = open(deserialize, on).state
        @test saved.stray_resets == r.stray_resets
        for t in 1:2, w in 1:12
            x = [saved.state[t, w, 1]]
            @test saved.logπ[t, w] + saved.logL[t, w] ≈
                  Nereus.logdensity_bounded(_stray_target(), x)
        end
        @test_throws ArgumentError _stray_continue(on, 25; enabled = false)
    end
    @test [s for s in 1:30 if Nereus._pt_stray_due(s, 20, 5)] == [5, 10, 15]
    @test !Nereus._pt_stray_due(100, 0, 100)
    tg = _stray_target()
    @test_throws ArgumentError sample_pt_emcee(tg, tg.data; stray_every = 0)
    @test_throws ArgumentError sample_pt_emcee(tg, tg.data; stray_dlnp = Inf)
end

@testset "stray support retries, flat scale, and held coordinates" begin
    # The prior term includes the move Jacobian; score the physical density.
    state = reshape([0.0, 0.01, 10.0, 3.0, 3.0, 3.0], 1, 3, 2)
    lp = reshape([0.0, 0.01, 10.0], 1, 3)
    ll = reshape([0.0, -0.1, -50.0], 1, 3)
    calls = Ref(0)
    ev = x -> begin
        calls[] += 1
        calls[] == 1 && return (-Inf, -Inf)
        (x[1], -x[1]^2)
    end
    moved = Nereus._pt_reset_strays!(state, lp, ll, [1.0], MersenneTwister(3);
        dlnp = 20.0, evalf = ev, flat_shift = [0.0, nothing], held = [2])
    @test moved == 1
    @test calls[] == 2
    @test state[1, 3, 2] == 3.0
    @test lp[1, 3] == state[1, 3, 1]
    @test ll[1, 3] == -state[1, 3, 1]^2
end

@testset "bimodal target: on, off, deterministic, nominal burn-in only" begin
    # Two disjoint quadratic wells of width .01, separated by 50 in ln p.
    ev(x) = abs(x[1]) < 0.1 ? (0.0, -0.5 * (x[1] / 0.01)^2) :
            abs(x[1] - 10.0) < 0.1 ? (0.0, -50.0 - 0.5 * ((x[1] - 10.0) / 0.01)^2) :
            (-Inf, -Inf)
    function burn(enabled, seed)
        state = reshape(vcat(collect(range(-0.005, 0.005; length = 9)),
                             [9.999, 10.0, 10.001]), 1, 12, 1)
        lp = zeros(1, 12)
        ll = reshape([ev([x])[2] for x in state], 1, 12)
        rng = MersenneTwister(seed)
        count = 0
        for step in 1:20
            if enabled && Nereus._pt_stray_due(step, 20, 5)
                count += Nereus._pt_reset_strays!(state, lp, ll, [1.0], rng;
                    dlnp = 20.0, evalf = ev, flat_shift = [nothing])
            end
        end
        return state, lp, ll, count
    end
    on = burn(true, 3)
    @test all(abs.(on[1]) .< 0.1)
    @test any(burn(false, 3)[1] .> 9.0)
    @test on == burn(true, 3)
    @test on[4] == 3
end
