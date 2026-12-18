# Three things a fit carrying one posterior into another needs:
#   * a correlated Gaussian prior over sampled parameters (`JointNormalPrior`),
#   * an M_pri prior that an RV-only model whose likelihood reads M★ samples,
#   * a reference epoch for the Mo / Tp anchors that a job config can set.

using Random: MersenneTwister
import LinearAlgebra

const _JN_T = collect(range(2_458_000.0, 2_459_000.0; length = 40))
_jn_data(; kw...) = Data(; t_rv = _JN_T, rv = 30 .* sin.(2π .* _JN_T ./ 300.0),
                         rv_err = fill(3.0, length(_JN_T)), kw...)

function _jn_params(; ext = ExternalPrior[], mass = :K_driven, priors = Dict{String, PriorSpec}(),
                    data = _jn_data())
    Params(max_kplanet = 1, planet_modes = [RV_ONLY],
           instruments = InstrumentConfig(rv = ["S"]), data = data,
           parametrization = ParametrizationConfig(time = :Mo, mass = mass),
           stability = :none, M_s = 1.0, priors = priors, external_priors = ext)
end

const _JN_NAMES = ["P_k1", "K_k1", "Mo_k1"]
const _JN_MEAN  = [300.0, 30.0, 0.05]
const _JN_COV   = [4.0   1.2   0.02;
                   1.2   1.0  -0.01;
                   0.02 -0.01  0.01]

@testset "joint normal prior" begin

    @testset "construction refuses what is not a Gaussian" begin
        @test_throws ArgumentError JointNormalPrior(["a", "a"], [0, 0], [1 0; 0 1])
        @test_throws ArgumentError JointNormalPrior(["a", "b"], [0], [1 0; 0 1])
        @test_throws ArgumentError JointNormalPrior(["a", "b"], [0, 0], [1 0 0; 0 1 0; 0 0 1])
        @test_throws ArgumentError JointNormalPrior(["a", "b"], [0, 0], [1 0.5; 0 1])   # asymmetric
        @test_throws ArgumentError JointNormalPrior(["a", "b"], [0, 0], [1 2; 2 1])     # indefinite
        @test_throws ArgumentError JointNormalPrior(String[], Float64[], zeros(0, 0))
        jp = JointNormalPrior(_JN_NAMES, _JN_MEAN, _JN_COV)
        @test jp.prec * jp.cov ≈ LinearAlgebra.I atol = 1e-12
    end

    @testset "it replaces the marginals of the parameters it names" begin
        jp = JointNormalPrior(_JN_NAMES, _JN_MEAN, _JN_COV)
        p = _jn_params(; ext = [ExternalPrior(jp)])
        @test jp.wrap == [false, false, true]       # Mo is a full-circle angle
        th = Theta(p)
        mvn = MvNormal(_JN_MEAN, _JN_COV)
        rng = MersenneTwister(5)
        for _ in 1:20
            x = _JN_MEAN .+ [2randn(rng), randn(rng), 0.1randn(rng)]
            set_param!(th, "P_k1", x[1]); set_param!(th, "K_k1", x[2])
            set_param!(th, "Mo_k1", mod(x[3], 2π))
            # the term, against Distributions, minus the marginal priors
            marg = sum(logpdf(p.config.priors[n], th.values[p.layout.name_to_idx[n]])
                       for n in _JN_NAMES)
            @test Nereus._external_prior_lp(th, [1]) ≈ logpdf(mvn, x) - marg rtol = 1e-12
            # so prior + term over these coordinates is the Gaussian itself
            @test log_prior(th) + Nereus._external_prior_lp(th, [1]) ≈
                  logpdf(mvn, x) + (log_prior(th) - marg) rtol = 1e-12
        end
        # the full likelihood carries it, as every external prior
        p0 = _jn_params()
        th0 = Theta(p0); th0.values .= th.values
        @test rv_log_likelihood(th, _jn_data()) -
              rv_log_likelihood(th0, _jn_data()) ≈ Nereus._external_prior_lp(th, [1]) rtol = 1e-10
    end

    @testset "a wrapped angle reads the same in any window" begin
        jp = JointNormalPrior(["Mo_k1"], [0.02], fill(0.01, 1, 1))
        p = _jn_params(; ext = [ExternalPrior(jp)])
        th = Theta(p)
        set_param!(th, "Mo_k1", 2π - 0.03)
        a = Nereus._joint_normal_lp(jp, th)
        # re-chart Mo to [-π, π), as a run moves its seam: the same angle, read
        # there as -0.03, against the moved (equally flat) marginal
        i = findfirst(==("Mo_k1"), p.layout.unfrozen_names)
        Nereus.set_circular_window!(p, i, -π)
        set_param!(th, "Mo_k1", -0.03)
        @test Nereus._joint_normal_lp(jp, th) ≈ a rtol = 1e-12
        @test a ≈ logpdf(Normal(0.02, 0.1), -0.03) - logpdf(p.config.priors["Mo_k1"], 2π - 0.03) rtol = 1e-12
    end

    @testset "names are checked against the model" begin
        bad = JointNormalPrior(["P_k1", "nope"], [1.0, 2.0], [1.0 0; 0 1])
        @test_throws ArgumentError _jn_params(; ext = [ExternalPrior(bad)])
        fixed = JointNormalPrior(["P_k1", "K_k1"], [300.0, 30.0], [1.0 0; 0 1])
        @test_throws ArgumentError _jn_params(; ext = [ExternalPrior(fixed)],
            priors = Dict{String, PriorSpec}("K_k1" => FixedPrior(30.0)))
        twice = [ExternalPrior(JointNormalPrior(["P_k1"], [300.0], ones(1, 1))),
                 ExternalPrior(JointNormalPrior(["P_k1", "K_k1"], [300.0, 30.0], [1.0 0; 0 1]))]
        @test_throws ArgumentError _jn_params(; ext = twice)
    end

    @testset "job config route" begin
        spec = Dict{String, Any}("quantity" => "joint_normal", "names" => _JN_NAMES,
                                 "mean" => _JN_MEAN,
                                 "cov" => [collect(_JN_COV[i, :]) for i in 1:3])
        ep = Nereus._build_external_prior(spec)
        @test ep.quantity === :joint_normal
        @test ep.prior.cov == _JN_COV
        @test only(Nereus._as_external([spec])).prior.mean == _JN_MEAN
        # validation reports a bad entry instead of throwing later
        cfg = Dict{String, Any}("version" => "1.0", "output_dir" => "/tmp/x",
            "data" => Dict("rv" => Dict("values" => Dict("bjd" => _JN_T,
                           "rv" => zeros(40), "rv_err" => ones(40)))),
            "model" => Dict{String, Any}("max_kplanet" => 1, "planet_modes" => ["RV_ONLY"],
                "external_priors" => [Dict("quantity" => "joint_normal", "names" => ["P_k1", "K_k1"],
                                           "mean" => [1.0, 2.0], "cov" => [[1.0, 2.0], [2.0, 1.0]])]),
            "sampler" => Dict("name" => "pt_emcee"))
        err = try Nereus._validate_config(cfg); nothing catch e; e end
        @test err isa ArgumentError && occursin("positive-definite", sprint(showerror, err))
        # provenance writes it out
        p = _jn_params(; ext = [ep])
        pv = Nereus.provenance_block("pt_emcee", p)
        @test pv["external_priors"][1]["names"] == _JN_NAMES
    end
end

@testset "M_pri prior in an RV-only model" begin
    pri = Dict{String, PriorSpec}("M_pri" => NormalPrior(1.2, 0.05))
    for mass in (:a_driven, :M_sec_driven)
        p = _jn_params(; mass, priors = pri)
        # sampled, under the prior given, instead of pinned at M_s
        @test "M_pri" in p.layout.unfrozen_names
        @test p.config.priors["M_pri"] isa PriorSpec
        th = Theta(p)
        mass === :a_driven ? set_param!(th, "a_k1", 0.9) : set_param!(th, "P_k1", 300.0)
        set_param!(th, "M_sec_k1", 0.01); set_param!(th, "Mo_k1", 1.0)
        set_param!(th, "sesinw_k1", 0.1); set_param!(th, "secosw_k1", 0.1)
        set_param!(th, "M_pri", 1.0)
        @test astrom_M_pri(th) == 1.0
        l1 = rv_log_likelihood(th, _jn_data())
        @test isfinite(l1)
        set_param!(th, "M_pri", 1.3)
        @test astrom_M_pri(th) == 1.3
        l2 = rv_log_likelihood(th, _jn_data())
        @test isfinite(l2) && l2 != l1                  # the likelihood reads it
        # without a prior there is still no slot: M★ = M_s, as before
        @test !("M_pri" in _jn_params(; mass).layout.names)
    end
    # K_driven: the likelihood never reads M★, so the prior is dropped, loudly
    p = @test_logs (:warn, r"`M_pri` prior is not used") match_mode = :any _jn_params(; priors = pri)
    @test !("M_pri" in p.layout.names)
end

@testset "data.t_ref in a job config" begin
    blk = Dict{String, Any}("rv" => Dict("values" => Dict{String, Any}("bjd" => _JN_T,
                            "rv" => zeros(40), "rv_err" => ones(40),
                            "instrument" => fill("S", 40))))
    d0 = first(Nereus._build_data(blk))
    @test d0.t_ref == median(_JN_T)
    blk["t_ref"] = 2_457_000.0
    d1 = first(Nereus._build_data(blk))
    @test d1.t_ref == 2_457_000.0
    # a partial date is refused like any other undeclared time
    blk["t_ref"] = 57_000.0
    @test_throws ArgumentError Nereus._build_data(blk)
    # and the Mo anchor is measured from it: the same Tp at a moved t_ref is a
    # different Mo, by the orbit's phase over the move
    dA = _jn_data(); dB = _jn_data(; t_ref = 2_457_000.0)
    th0 = Theta(_jn_params(; data = dA)); th1 = Theta(_jn_params(; data = dB))
    for th in (th0, th1)
        set_param!(th, "P_k1", 300.0); set_param!(th, "K_k1", 30.0)
        set_param!(th, "sesinw_k1", 0.0); set_param!(th, "secosw_k1", 0.0)
    end
    set_param!(th0, "Mo_k1", 1.0)
    set_param!(th1, "Mo_k1", mod(1.0 + 2π * (2_457_000.0 - median(_JN_T)) / 300.0, 2π))
    @test first(Nereus.rv_predictions(th0, dA)) ≈ first(Nereus.rv_predictions(th1, dB)) atol = 1e-8
end
