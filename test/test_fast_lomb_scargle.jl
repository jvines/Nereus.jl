using Test
using Random
using Nereus

# Direct two-pass statistic, kept independent of the recurrence and sum rotation.
function _direct_lomb_scargle_reference(t::Vector{Float64}, y::Vector{Float64},
                                      freqs::Vector{Float64};
                                      σ::Union{Vector{Float64}, Nothing} = nothing)
    n = length(t)
    w = if σ === nothing
        fill(1.0 / n, n)
    else
        wraw = 1.0 ./ (σ .^ 2)
        wraw ./ sum(wraw)
    end
    y_mean = sum(w .* y)
    r = y .- y_mean
    var_y = sum(w .* r .^ 2)
    var_y ≤ 0 && return zeros(length(freqs))

    power = Vector{Float64}(undef, length(freqs))
    @inbounds for (fi, f) in enumerate(freqs)
        omega = 2π * f
        s2 = 0.0; c2 = 0.0
        for i in 1:n
            wt = 2 * omega * t[i]
            s2 += w[i] * sin(wt)
            c2 += w[i] * cos(wt)
        end
        tau = atan(s2, c2) / (2 * omega)

        cc = 0.0; ss = 0.0; c2s = 0.0; s2s = 0.0
        for i in 1:n
            wt = omega * (t[i] - tau)
            c = cos(wt); s = sin(wt)
            cc += w[i] * r[i] * c
            ss += w[i] * r[i] * s
            c2s += w[i] * c * c
            s2s += w[i] * s * s
        end
        power[fi] = 0.5 * (cc^2 / max(c2s, 1e-30) + ss^2 / max(s2s, 1e-30)) / var_y
    end
    return power
end

function _check_fast_lomb_scargle(t, y, freqs; σ = nothing)
    # The statistic is shift invariant. Keep the copied direct reference's
    # phases small too: raw BJD phase rounding would mask recurrence accuracy
    # in weak bins. The optimized call still receives the original BJD times.
    tc = t .- sum(t) / length(t)
    reference = _direct_lomb_scargle_reference(tc, y, freqs; σ = σ)
    power = Nereus._lomb_scargle(t, y, freqs; σ = σ)
    significant = reference .> 1e-6 * maximum(reference)
    @test all(isfinite, power)
    @test maximum(abs.((power[significant] .- reference[significant]) ./
                       reference[significant])) < 1e-8
    @test argmax(power) == argmax(reference)
end

function _direct_window_reference(t, freqs)
    n = length(t)
    power = Vector{Float64}(undef, length(freqs))
    for (fi, f) in enumerate(freqs)
        sc = 0.0; cc = 0.0
        omega = 2π * f
        for ti in t
            sc += sin(omega * ti)
            cc += cos(omega * ti)
        end
        power[fi] = (sc * sc + cc * cc) / (n * n)
    end
    return power
end

@testset "fast Lomb-Scargle preserves the fixed-mean statistic" begin
    rng = MersenneTwister(73344)
    n = 919
    t = sort!(11_000.0 .* rand(rng, n))
    t[1] = 0.0
    t[end] = 11_000.0
    t .+= 2_450_000.0
    σ = [i % 3 == 0 ? 0.7 : (i % 3 == 1 ? 2.0 : 5.0) for i in 1:n]
    y = 12.0 .+ 8.0 .* sin.(2π .* (t .- 2_450_000.0) ./ 6.37 .+ 0.4) .+
        σ .* randn(rng, n)

    @testset "uniform grid: $nf frequencies, weighted=$(σ_test !== nothing)" for
            (nf, lo, hi) in ((42_000, 1 / 15, 1 / 1.2), (3_000, 1 / 400, 1 / 16.5)),
            σ_test in (σ, nothing)
        freqs = collect(range(lo, hi; length = nf))
        @test Nereus._uniform_frequency_step(freqs) !== nothing
        _check_fast_lomb_scargle(t, y, freqs; σ = σ_test)
    end

    @testset "nonuniform grid uses direct phases" begin
        freqs = collect(range(1 / 15, 1 / 1.2; length = 3_000))
        freqs[137] += 0.17 * (freqs[2] - freqs[1])
        @test Nereus._uniform_frequency_step(freqs) === nothing
        for σ_test in (σ, nothing)
            _check_fast_lomb_scargle(t, y, freqs; σ = σ_test)
        end
        @test Nereus._window_function(t, freqs) ≈ _direct_window_reference(t, freqs) rtol=1e-8 atol=1e-10
    end

    @testset "spectral window and grid boundaries" begin
        freqs = collect(range(1 / 15, 1 / 1.2; length = 3_000))
        @test Nereus._window_function(t, freqs) ≈ _direct_window_reference(t, freqs) rtol=1e-8 atol=1e-10
        # A descending grid exercises the sign of the per-point rotation.
        _check_fast_lomb_scargle(t, y, reverse(freqs); σ = σ)
        _check_fast_lomb_scargle(t, y, [1 / 6.37]; σ = σ)
        _check_fast_lomb_scargle(t, y, fill(1 / 6.37, 513); σ = σ)
        @test isempty(Nereus._lomb_scargle(t, y, Float64[]; σ = σ))
        @test isempty(Nereus._window_function(t, Float64[]))
        @test Nereus._lomb_scargle(t, zeros(n), freqs) == zeros(length(freqs))
    end
end
