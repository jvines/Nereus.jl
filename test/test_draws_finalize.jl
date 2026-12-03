using Test
using Nereus
using MCMCChains

# The copying finalisation used before _draws_finalize_cube. Keep its hcat
# and loop here as an independent reference for both layouts.
function _old_draws_finalize(samples, lp_samples, keep_idx, trim_rows, n_walkers;
                             flat = false)
    samples = samples[1:keep_idx, :]
    lp_samples = lp_samples[1:keep_idx]
    if trim_rows > 0
        samples = samples[(trim_rows + 1):end, :]
        lp_samples = lp_samples[(trim_rows + 1):end]
        keep_idx -= trim_rows
    end
    samples_with_lp = hcat(samples, lp_samples)
    if !flat && keep_idx > 0 && n_walkers > 0 && keep_idx % n_walkers == 0
        n_step_kept = keep_idx ÷ n_walkers
        cube = Array{Float64,3}(undef, n_step_kept, size(samples, 2) + 1, n_walkers)
        for w in 1:n_walkers, s in 1:n_step_kept
            row = (s - 1) * n_walkers + w
            for d in 1:size(cube, 2)
                cube[s, d, w] = samples_with_lp[row, d]
            end
        end
        return cube
    end
    return reshape(samples_with_lp, keep_idx, size(samples_with_lp, 2), 1)
end

@testset "draw finalisation" begin
    # Unused capacity must never enter the output. Special values also check
    # that copying preserves bits, without arithmetic or canonicalisation.
    samples = Float64[100 * d + r for r in 1:35, d in 1:4]
    lp = Float64[-r for r in 1:35]
    samples[7, 1] = -0.0
    samples[8, 2] = reinterpret(Float64, 0x7ff8000000000042)
    samples[9, 3] = Inf
    lp[10] = -Inf
    original_samples, original_lp = copy(samples), copy(lp)
    param_names = [:a, :b, :c, :d, :lp]

    for flat in (false, true), (keep_idx, trim_rows, walkers) in
        ((30, 0, 5), (30, 10, 5), (29, 0, 5), (29, 10, 5),
         (30, 7, 5), (29, 4, 5), (3, 0, 5), (3, 1, 5),
         (0, 0, 5), (10, 10, 5), (12, 2, 0), (30, 5, 1))
        expected = _old_draws_finalize(samples, lp, keep_idx, trim_rows, walkers; flat)
        cube = Nereus._draws_finalize_cube(samples, lp, keep_idx, trim_rows, walkers; flat)
        @test size(cube) == size(expected)
        @test reinterpret(UInt64, vec(cube)) == reinterpret(UInt64, vec(expected))
        old_input = size(expected, 3) == 1 ? expected[:, :, 1] : expected
        old_chain = try
            MCMCChains.Chains(old_input, param_names)
        catch err
            err
        end
        if old_chain isa Exception
            # Preserve the flat constructor's behaviour for empty iterations.
            @test size(cube, 1) == 0
            @test_throws typeof(old_chain) MCMCChains.Chains(cube, param_names)
        else
            new_chain = MCMCChains.Chains(cube, param_names)
            @test isequal(new_chain.value, old_chain.value)
            @test names(new_chain) == names(old_chain)
            @test range(new_chain) == range(old_chain)
            @test new_chain.name_map == old_chain.name_map
        end
    end
    @test isequal(samples, original_samples)
    @test isequal(lp, original_lp)
    @test_throws ArgumentError Nereus._draws_finalize_cube(samples, lp, 36, 0, 5)
    @test_throws ArgumentError Nereus._draws_finalize_cube(samples, lp, 10, 11, 5)
    @test_throws ArgumentError Nereus._draws_finalize_cube(samples, lp, 10, -1, 5)

    @testset "one output allocation" begin
        steps, walkers, dims = 4000, 50, 20
        samples = fill(1.0, steps * walkers + walkers, dims)
        lp = fill(-2.0, size(samples, 1))
        # Exercise the walker layout, its fallback, and trans-dim's flat
        # layout, with and without trimming. Warm each call before measuring.
        for flat in (false, true), (keep_idx, trim_rows) in
            ((steps * walkers, 0), (steps * walkers, 10 * walkers),
             (steps * walkers - 1, 0), (steps * walkers - 1, 10 * walkers))
            cube = Nereus._draws_finalize_cube(samples, lp, keep_idx, trim_rows, walkers; flat)
            bytes = @allocated Nereus._draws_finalize_cube(
                samples, lp, keep_idx, trim_rows, walkers; flat)
            @test bytes < 1.25 * sizeof(cube) + 1024^2
        end
    end
end
