# Gaia DR4 transit binning (`bin_transits`) and the transit-level outlier clip
# (`clip_outlier_transits`), and the block options that run them.

using Random: MersenneTwister
using Statistics: median
import JSON3
import LinearAlgebra

# A Gaia-like source: `n_tr` field-of-view transits of `n_ccd` CCDs 5 s apart,
# scan angle drifting 3.6e-6 rad per CCD, parallax and proper motion, an
# optional orbit, CCD noise `σ` plus a noise term `s_tr` common to the CCDs
# of one transit, and `shift` (mas) added to every CCD of chosen transits.
function _bin_iad(; n_tr = 60, n_ccd = 9, σ = 0.3, s_tr = 0.0, pm = (12.0, -7.0),
                  plx = 20.0, orb = nothing, M_sec = 0.0, seed = 11, t0 = 57000.0,
                  shift = Dict{Int, Float64}())
    rng = MersenneTwister(seed)
    t = Float64[]; psi = Float64[]; a = Float64[]; plxf = Float64[]; pmf = Float64[]
    for k in 1:n_tr
        tk = t0 + 1800.0 * (k - 0.5) / n_tr + 0.37 * k
        ψ0 = 2π * rand(rng)
        pf = sin(2π * (tk - t0) / 365.25 - ψ0)
        common = s_tr * randn(rng) + get(shift, k, 0.0)
        for c in 1:n_ccd
            tj = tk + (c - 1) * 5.0 / 86400
            ψ  = ψ0 + (c - 1) * 3.6e-6
            yr = (tj - (t0 + 900.0)) / 365.25
            Δα = 3.0 + pm[1] * yr; Δδ = -2.0 + pm[2] * yr
            if orb !== nothing
                ra, de = Nereus.star_reflex_offset(orb, tj, M_sec)
                Δα += ra; Δδ += de
            end
            push!(t, tj); push!(psi, ψ); push!(plxf, pf + 1e-4 * (c - 1)); push!(pmf, yr)
            push!(a, Δα * sin(ψ) + Δδ * cos(ψ) + plx * (pf + 1e-4 * (c - 1)) +
                     common + σ * randn(rng))
        end
    end
    return IADData(t = t, abscissa = a, abscissa_err = fill(σ, length(t)), psi = psi,
                   parallax_factor = plxf, pm_factor = pmf)
end

# Weighted least-squares five-parameter solution and its covariance.
function _bin_wls(d::IADData)
    X = hcat(d.sinpsi, d.cospsi, d.parallax_factor, d.sinpsi .* d.pm_factor,
             d.cospsi .* d.pm_factor)
    W = d.weight
    F = X' * (W .* X)
    q = F \ (X' * (W .* d.abscissa))
    return q, inv(F)
end

const _BIN_ORB = (P = 2 * 365.25, e = 0.3, ω = 0.5, Ω = 1.2, i = deg2rad(60), M = 1.0,
                  M_sec = 0.05, tp = 57100.0, plx = 20.0)
_bin_orbit() = Nereus.build_orbit(_BIN_ORB.P, _BIN_ORB.e, _BIN_ORB.ω, _BIN_ORB.Ω,
                                  _BIN_ORB.i, _BIN_ORB.M, _BIN_ORB.M_sec, _BIN_ORB.tp,
                                  _BIN_ORB.plx)

function _bin_theta(iad)
    data = Data(; t_rv = [2457000.0, 2457300.0], rv = [10.0, -10.0], rv_err = [1.0, 1.0],
                iad = iad)
    params = Params(max_kplanet = 1, planet_modes = [RVAS],
        instruments = InstrumentConfig(rv = ["X"]), data = data,
        stability = :none, M_s = _BIN_ORB.M,
        parametrization = ParametrizationConfig(time = :Mo, mass = :a_driven),
        priors = Dict{String, PriorSpec}(
            "n_p" => FixedPrior(1.0), "a_k1" => LogUniformPrior(0.5, 100.0),
            "M_sec_k1" => LogUniformPrior(0.001, 0.5),
            "sesinw_k1" => UniformPrior(-1.0, 1.0), "secosw_k1" => UniformPrior(-1.0, 1.0),
            "Mo_k1" => UniformPrior(0.0, 2π), "inc_k1" => SinePrior(),
            "Omega_k1" => UniformPrior(0.0, 2π), "sigma_X" => LogUniformPrior(0.1, 10.0),
            "M_pri" => FixedPrior(_BIN_ORB.M)))
    th = Theta(params)
    setm!(m) = begin
        a = ((_BIN_ORB.M + m) * (_BIN_ORB.P / Nereus.KEPLER_YEAR_DAYS)^2)^(1/3)
        set_param!(th, "a_k1", a); set_param!(th, "M_sec_k1", m)
    end
    set_param!(th, "n_p", 1); setm!(_BIN_ORB.M_sec)
    set_param!(th, "sesinw_k1", sqrt(_BIN_ORB.e) * sin(_BIN_ORB.ω))
    set_param!(th, "secosw_k1", sqrt(_BIN_ORB.e) * cos(_BIN_ORB.ω))
    set_param!(th, "Mo_k1", 2π * (57150.0 - _BIN_ORB.tp) / _BIN_ORB.P)
    set_param!(th, "inc_k1", _BIN_ORB.i); set_param!(th, "Omega_k1", _BIN_ORB.Ω)
    set_param!(th, "plx", _BIN_ORB.plx); set_param!(th, "gamma_X", 0.0)
    set_param!(th, "sigma_X", 1.0)
    return data, th, setm!
end

@testset "Gaia DR4 transit binning and transit-level clip" begin
    @testset "bin_transits: one record per transit, errors combine" begin
        d = _bin_iad(; σ = 0.3)
        b, rep = bin_transits(d; verbose = false)
        @test n_iad(b) == 60
        @test rep.step == "bin_transits" && rep.n_ccds_in == 540 && rep.n_transits_out == 60
        @test all(==(9), rep.n_ccds_per_transit)
        @test all(b.abscissa_err .≈ 0.3 / 3)                      # 1/sqrt(Σ 1/σ²)
        @test b.t[1] ≈ sum(d.t[1:9]) / 9
        @test b.abscissa[1] ≈ sum(d.abscissa[1:9]) / 9
        @test b.psi[1] ≈ d.psi[1] + 4 * 3.6e-6
        @test b.parallax_factor[1] ≈ sum(d.parallax_factor[1:9]) / 9
        # unequal errors: inverse-variance weights
        e = copy(d.abscissa_err); e[1:9] .= [0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.1, 0.2, 0.3]
        d2 = IADData(t = d.t, abscissa = d.abscissa, abscissa_err = e, psi = d.psi,
                     parallax_factor = d.parallax_factor, pm_factor = d.pm_factor)
        b2, _ = bin_transits(d2; verbose = false)
        w = 1 ./ e[1:9] .^ 2
        @test b2.abscissa_err[1] ≈ 1 / sqrt(sum(w))
        @test b2.abscissa[1] ≈ sum(w .* d.abscissa[1:9]) / sum(w)
        @test b2.t[1] ≈ sum(w .* d.t[1:9]) / sum(w)

        # Same five-parameter solution and covariance binned and unbinned.
        q0, C0 = _bin_wls(d); q1, C1 = _bin_wls(b)
        @test all(abs.(q1 .- q0) .< 1e-3 .* sqrt.(LinearAlgebra.diag(C0)))
        @test sqrt.(LinearAlgebra.diag(C1)) ≈ sqrt.(LinearAlgebra.diag(C0)) rtol = 1e-6
    end

    @testset "binned likelihood ranks orbits as the CCD likelihood does" begin
        d = _bin_iad(; σ = 0.3, orb = _bin_orbit(), M_sec = _BIN_ORB.M_sec)
        b, _ = bin_transits(d; verbose = false)
        data0, th0, set0! = _bin_theta(d)
        data1, th1, set1! = _bin_theta(b)
        Δ(data, th, set!) = begin
            set!(_BIN_ORB.M_sec); l1 = iad_log_likelihood(th, data)
            set!(0.02);           l2 = iad_log_likelihood(th, data)
            set!(0.12);           l3 = iad_log_likelihood(th, data)
            (l1 - l2, l1 - l3)
        end
        a0 = Δ(data0, th0, set0!); a1 = Δ(data1, th1, set1!)
        @test abs(a0[1]) > 10 && abs(a0[2]) > 10
        @test a1[1] ≈ a0[1] rtol = 1e-4
        @test a1[2] ≈ a0[2] rtol = 1e-4
    end

    @testset "clip_outlier_transits: injected transits caught and reported" begin
        shift = Dict(20 => -1.3, 41 => -1.0)
        d = _bin_iad(; σ = 0.3, s_tr = 0.2, shift = shift, seed = 3)
        b, _ = bin_transits(d; verbose = false)
        c, rep = clip_outlier_transits(b; nsigma = 4, verbose = false)
        @test rep.step == "clip_transits"
        @test sort(rep.t) ≈ sort([b.t[20], b.t[41]])
        @test rep.n_transits_rejected == 2 && n_iad(c) == 58
        @test all(rep.residual .< -0.7) && all(abs.(rep.z) .> 4)
        @test rep.scale[1] !== nothing
        # Clean data: nothing goes.
        dc = _bin_iad(; σ = 0.3, s_tr = 0.2, seed = 3)
        @test clip_outlier_transits(dc; verbose = false)[2].n_transits_rejected == 0
        # Unbinned: every CCD of a dropped transit goes, nothing else.
        cu, ru = clip_outlier_transits(d; nsigma = 4, verbose = false)
        @test ru.n_transits_rejected == 2 && all(==(9), ru.n_ccds)
        @test n_iad(cu) == 540 - 18 && ru.n_out == 522
        @test_throws ArgumentError clip_outlier_transits(d; nsigma = 0)
    end

    @testset "block options: order, reports, summary, validation" begin
        d = _bin_iad(; σ = 0.3, s_tr = 0.2, shift = Dict(20 => -1.3), seed = 3)
        blk = Dict{String, Any}("clip_outliers" => true, "bin_transits" => true,
                                "clip_transits" => 4)
        out, reps = Nereus._iad_block_prepare(d, blk, "GaiaDR4_1")
        @test [r.step for r in reps] == ["clip_outliers", "bin_transits", "clip_transits"]
        @test all(r -> r.instrument == "GaiaDR4_1", reps)
        @test reps[2].n_ccds_in == 540 && reps[2].n_transits_out == 60
        @test reps[3].n_transits_rejected == 1 && n_iad(out) == 59
        s = Nereus._iad_outlier_summary(reps)
        @test s[2]["n_transits_out"] == 60 && s[3]["t"] ≈ [out.t[1] * 0 + reps[3].t[1]]
        @test occursin("clip_transits", JSON3.write(s))
        # Off by default: the data pass through untouched.
        o2, r2 = Nereus._iad_block_prepare(d, Dict{String, Any}(), "G")
        @test o2 === d && isempty(r2)
        errs = String[]
        Nereus._iad_block_validate!(errs, Dict("bin_transits" => "yes",
                                               "clip_transits" => -2), "`x`")
        @test length(errs) == 2 && any(occursin("bin_transits", e) for e in errs) &&
              any(occursin("clip_transits", e) for e in errs)
        @test "bin_transits" in Nereus._GAIA_DR4_BLOCK_KEYS
        @test "clip_transits" in Nereus._GAIA_DR4_BLOCK_KEYS
    end
end

@testset "exclude_transits: listed Gaia transits dropped and reported" begin
    d = _bin_iad(; n_tr = 20, σ = 0.3)
    tid = Int64[1000 + div(i - 1, 9) for i in 1:n_iad(d)]       # 9 CCDs per transit
    blk = Dict{String, Any}("exclude_transits" => [1003, "1011"], "bin_transits" => true)
    out, reps = Nereus._iad_block_prepare(d, blk, "G"; transit_id = tid)
    @test reps[1].step == "exclude" && reps[1].transit_id == [1003, 1011]
    @test reps[1].n_rejected == 18 && reps[1].n_ccds == [9, 9]
    @test reps[1].t[1] ≈ sum(d.t[28:36]) / 9
    @test reps[2].n_ccds_in == 162 && n_iad(out) == 18
    @test !any(t -> any(≈(t), out.t), [reps[1].t...])
    @test Nereus._iad_outlier_summary(reps)[1]["step"] == "exclude"
    @test_throws ArgumentError exclude_transits(d, tid, [999])          # unknown id
    @test_throws ArgumentError Nereus._iad_block_prepare(d, blk, "G")    # no ids: not Gaia
    errs = String[]
    Nereus._iad_block_validate!(errs, Dict("exclude_transits" => 5), "`x`")
    @test length(errs) == 1 && occursin("exclude_transits", errs[1])
    @test "exclude_transits" in Nereus._GAIA_DR4_BLOCK_KEYS
end
