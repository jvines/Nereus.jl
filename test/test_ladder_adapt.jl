# Adaptive PT ladders (src/samplers/ladder_adapt.jl).
using Test, Random, Statistics
using Nereus
const NL = Nereus

# A toy whose tempered log-likelihood is known exactly, built like a noise menu
# over several light curves: six independent two-state components, each
# switching to a state higher by Δ in log L (and lower in prior mass) at its own
# β_c in [0.4, 0.9], on top of a d-dimensional Gaussian. Under β component k is
# in its high state with probability logistic((β - β_c,k) Δ), and
# log L = Δ · #high - χ²_d / (2β). A geometric ladder puts no rung inside the
# transitions, so the cold pairs that straddle them swap at ≈ 0: a run of
# starved pairs, as on the WASP-18 b menu.
const _BC = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
function _toy_logl(rng, β, n; Δ = 200.0, d = 10)
    out = Vector{Float64}(undef, n)
    for j in 1:n
        L = -sum(abs2, randn(rng, d)) / (2β)
        for bc in _BC
            rand(rng) < 1 / (1 + exp(-(β - bc) * Δ)) && (L += Δ)
        end
        out[j] = L
    end
    out
end
function _toy_acc(rng, βs; n = 3000)
    L = [_toy_logl(rng, b, n) for b in βs]
    [mean(min.(1.0, exp.((βs[i] - βs[i + 1]) .* (L[i + 1] .- shuffle(rng, L[i])))))
     for i in 1:(length(βs) - 1)]
end

@testset "ladder adaptation: barrier update" begin
    βs = [0.01^(i / 19) for i in 0:19]
    # equal acceptance everywhere: the ladder is already at equal barrier steps
    @test NL._ladder_barrier(βs, fill(0.4, 19)) ≈ βs rtol = 1e-10
    # the five cold pairs starved: rungs move into them, endpoints held, order kept
    acc = [fill(0.0, 5); fill(0.35, 14)]
    new = NL._ladder_barrier(βs, acc)
    @test new[1] == 1.0 && new[end] == βs[end]
    @test issorted(new; rev = true) && allunique(new)
    @test count(>(βs[6]), new) > 6
    # a ladder that runs to β = 0 interpolates in β
    b0 = [collect(range(1, 0.1, length = 9)); 0.0]
    n0 = NL._ladder_barrier(b0, [fill(0.9, 4); fill(0.1, 5)])
    @test n0[end] == 0.0 && issorted(n0; rev = true)
    @test_throws ArgumentError NL._ladder_barrier(βs, fill(0.4, 18))
end

@testset "ladder adaptation: starved cold pairs on a toy with staggered transitions" begin
    rng = MersenneTwister(1)
    β0 = [0.01^(i / 23) for i in 0:23]
    acc0 = _toy_acc(rng, β0)
    @test count(<(0.02), acc0) >= 4                  # the static ladder starves a run of cold pairs
    # 100 windows, as a 5000-step burn-in with window 50
    bb = copy(β0); bv = copy(β0)
    for k in 1:100
        bb = NL._ladder_barrier(bb, _toy_acc(rng, bb; n = 1500))
        bv = NL._ladder_vousden(bv, _toy_acc(rng, bv; n = 1500), 1.0 / (k + 10.0))
    end
    accb = _toy_acc(rng, bb); accv = _toy_acc(rng, bv)
    @test minimum(accb) > 0.2                        # barrier: every pair swaps
    @test count(<(0.02), accv) >= 2                  # Vousden at the old defaults: pairs still starved
    @test issorted(bb; rev = true) && issorted(bv; rev = true)
end

@testset "trans-dim progress fields" begin
    f = Dict(NL._td_progress_fields(false, true, 0.0, 0, [12, 3, 0], [600, 300, 10]))
    @test !haskey(f, :td_acc) && !haskey(f, :td_n)        # no planet counter in a noise-only run
    @test f[:ntd_acc1] == 0.02 && f[:ntd_n1] == 12 && f[:ntd_n] == 15
    g = Dict(NL._td_progress_fields(true, false, 0.25, 7, [0], [0]))
    @test g[:td_acc] == 0.25 && g[:td_n] == 7 && !haskey(g, :ntd_n)
    h = Dict(NL._td_progress_fields(true, true, 0.1, 2, [0, 1], [0, 4]))
    @test h[:ntd_acc1] == 0.0 && h[:ntd_n] == 1 && h[:td_n] == 2
end

# A phase transition as on a joint transit fit: above β_c = 0.05 the walkers hold
# a state with a narrow log L (40 Gaussian dimensions, offset Δ = 2·10⁴); below it
# they lose it for a state spread over a wide prior (2·10⁵ dimensions, so a
# log-L spread of ~300/β). Swaps across β_c and between the hot rungs need gaps
# far below any affordable spacing.
function _sharp_acc(rng, βs; n = 1500, βc = 0.05, dB = 40, dA = 2.0e5, Δ = 2.0e4)
    draw(b) = b > βc ? Δ - (dB + sqrt(2dB) * randn(rng)) / (2b) :
                        -(dA + sqrt(2dA) * randn(rng)) / (2b)
    L = [[draw(b) for _ in 1:n] for b in βs]
    [mean(min.(1.0, exp.((βs[i] - βs[i + 1]) .* (L[i + 1] .- shuffle(rng, L[i])))))
     for i in 1:(length(βs) - 1)]
end

@testset "ladder adaptation: a phase transition is named, not padded with rungs" begin
    rng = MersenneTwister(5)
    for N in (20, 40)
        b = [0.01^(i / (N - 1)) for i in 0:(N - 1)]
        for _ in 1:100
            b = NL._ladder_barrier(b, _sharp_acc(rng, b; n = 800))
        end
        a = _sharp_acc(rng, b)
        @test minimum(a) < 0.05                       # more rungs do not bridge it
        pt = NL._ladder_phase_transition(b, a)
        @test pt !== nothing && 0.025 <= pt.β_x <= 0.1 && 2pt.β_x > 0.05
        msg = NL._ladder_end_message(b, a, N)
        @test occursin("phase transition", msg) && occursin("beta_min", msg)
    end
    # a resolvable barrier (the staggered toy, adapted): no transition, no warning
    rng = MersenneTwister(1)
    b = [0.01^(i / 23) for i in 0:23]
    for _ in 1:100
        b = NL._ladder_barrier(b, _toy_acc(rng, b; n = 1500))
    end
    a = _toy_acc(rng, b)
    @test NL._ladder_phase_transition(b, a) === nothing
    @test NL._ladder_end_message(b, a, 24) === nothing
    # too few rungs, evenly starved on a geometric ladder: asks for rungs
    bg = [0.01^(i / 19) for i in 0:19]
    mg = NL._ladder_end_message(bg, fill(0.03, 19), 20)
    @test occursin("n_temps", mg) && !occursin("phase transition", mg)
    # enough rungs, one noisy last-window pair (GJ 581 pilot, 22 rungs): not more rungs
    mu = NL._ladder_end_message(bg, vcat(0.084, fill(0.25, 18)), 20)
    @test occursin("n_burnin", mu) && !occursin("n_temps ≳", mu)
    # HD 18599 joint menu, 20 rungs over [0.05, 1]: the transit is lost below β ≈ 0.065
    bhd = [1, 0.727, 0.605, 0.496, 0.446, 0.383, 0.316, 0.262, 0.224, 0.199, 0.171, 0.141, 0.113, 0.0888,
           0.0743, 0.0674, 0.0625, 0.058, 0.0538, 0.05]
    ahd = [0.149, 0.193, 0.186, 0.106, 0.117, 0.126, 0.153, 0.185, 0.17, 0.112, 0.08, 0.092, 0.136, 0.189,
           0.188, 0.017, 0.017, 0.017, 0.011]
    pt = NL._ladder_phase_transition(bhd, ahd)
    @test pt !== nothing && pt.pairs == 16:19 && pt.β_x ≈ 0.0743
end
