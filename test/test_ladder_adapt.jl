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
