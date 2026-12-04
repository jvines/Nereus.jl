using Test, Nereus, Serialization

# The zero-planet RV fixture from test_zero_planet_job, reduced to one free
# offset and a fixed jitter: no orbit evaluations or circular seams.
_bc_target() = build_target(
    rv = (A = (data = (t = 2459000.0 .+ collect(1.0:12.0),
                       rv = repeat([-0.5, 0.5], 6), rv_err = ones(12)),
               gamma = UniformPrior(-10.0, 10.0), sigma = 0.0),))

const _BC_KW = (n_temps = 2, n_walkers = 16, n_steps = 500,
                n_burnin = 100, seed = 42, show_progress = false)

function _bc_emcee(; kw...)
    tg = _bc_target()
    return sample_pt_emcee(tg, tg.data; _BC_KW..., kw...)
end

@testset "bridge configuration" begin
    @testset "proposal validation" begin
        for proposal in (:laplace, "laplace")
            tg = _bc_target()
            @test_throws ArgumentError sample_pt_emcee(tg, tg.data;
                _BC_KW..., bridge_proposal = proposal)
            @test_throws ArgumentError sample_pt_hmc(tg;
                progress = false, bridge_proposal = proposal)
        end
    end

    @testset "pt_emcee proposal budget and checkpoint compatibility" begin
        mktempdir() do dir
            path = joinpath(dir, "emcee.jls")
            small = _bc_emcee(; checkpoint = path, bridge_n = 4_000,
                              bridge_proposal = :student)
            fp = open(deserialize, path).fingerprint
            # Re-finalize the saved draws with a different evidence budget.
            large = _bc_emcee(; checkpoint = path, resume = true,
                              bridge_n = 40_000, bridge_proposal = "student")
            @test small.chains.value.data == large.chains.value.data
            @test isequal(fp, open(deserialize, path).fingerprint)
            @test !haskey(fp, :bridge_n) && !haskey(fp, :bridge_proposal)

            # The sampler does not expose bridge SE. Recompute the exact same
            # estimate, checking its log Z against the in-sampler bridge.
            tg = _bc_target()
            bs = bridge_evidence(tg, small.chains; n_proposal = 4_000,
                                 proposal = :student, seed = _BC_KW.seed)
            bl = bridge_evidence(tg, large.chains; n_proposal = 40_000,
                                 proposal = :student, seed = _BC_KW.seed)
            @test isfinite(small.log_evidence_bridge)
            @test isfinite(large.log_evidence_bridge)
            @test small.log_evidence_bridge == bs.log_z
            @test large.log_evidence_bridge == bl.log_z
            @test isfinite(bs.se) && isfinite(bl.se)
            @test bl.se <= bs.se

            for proposal in (:gaussian, "gaussian")
                g = _bc_emcee(; checkpoint = path, resume = true,
                               bridge_n = 4_000, bridge_proposal = proposal)
                bg = bridge_evidence(tg, g.chains; n_proposal = 4_000,
                                     proposal = :gaussian, seed = _BC_KW.seed,
                                     n_bootstrap = 0)
                @test isfinite(g.log_evidence_bridge)
                @test g.log_evidence_bridge == bg.log_z
                @test g.chains.value.data == small.chains.value.data
                @test isequal(fp, open(deserialize, path).fingerprint)
            end
        end
    end

    @testset "pt_hmc checkpoint compatibility" begin
        mktempdir() do dir
            path = joinpath(dir, "hmc.jls")
            kw = (n_temps = 2, n_sweeps = 20, n_warmup = 30,
                  adapt_ladder = false, warm_start = false, progress = false,
                  seed = 42, checkpoint = path)
            a = sample_pt_hmc(_bc_target(); kw..., bridge_n = 0,
                              bridge_proposal = :student)
            fp = open(deserialize, path).fingerprint
            b = sample_pt_hmc(_bc_target(); kw..., resume = true,
                              bridge_n = 400, bridge_proposal = "gaussian")
            @test a[1].value.data == b[1].value.data
            @test isequal(fp, open(deserialize, path).fingerprint)
            @test !haskey(fp, :bridge_n) && !haskey(fp, :bridge_proposal)
        end
    end

    @testset "post-fit defaults and config normalization" begin
        data = _bc_target().data
        defaults = Nereus._postfit_rule_kw(Dict(), data)
        @test defaults.bridge_n == 20_000
        @test defaults.bridge_proposal === :student
        for proposal in (:gaussian, "gaussian")
            kw = Nereus._postfit_rule_kw(
                Dict("bridge_n" => 4_000, "bridge_proposal" => proposal), data)
            @test kw.bridge_n == 4_000
            @test kw.bridge_proposal === :gaussian
        end
    end
end
