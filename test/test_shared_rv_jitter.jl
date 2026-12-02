# One RV jitter shared by several series of the same instrument, through a job
# config's `model.sharing = {"sigma": [[series, ...]]}` (the `:sigma` category of
# `Params`' `sharing`). Each series keeps its own offset (`gamma_<series>`): the
# series differ in zero point but not in noise, and a 1-2 point series cannot
# constrain a jitter of its own. A group is ONE `sigma_<A>+<B>+...` parameter.
using Test, Nereus, JSON3, Random

# Series A (many points, true jitter 3 m/s, offset 0), B (two points, +50 m/s) and
# C (one point, -80 m/s): the noise is the same, the zero points are not.
function _sjit_data(; n = 60, seed = 5)
    rng = MersenneTwister(seed)
    tA = sort(2459000.0 .+ 400 .* rand(rng, n))
    tB = [2459500.0, 2459501.0]; tC = [2459600.0]
    s = sqrt(3.0^2 + 1.0)                       # true jitter 3 + reported error 1
    rvA = s .* randn(rng, n)
    rvB = 50.0 .+ s .* randn(rng, 2)
    rvC = -80.0 .+ s .* randn(rng, 1)
    return Dict("bjd" => vcat(tA, tB, tC), "rv" => vcat(rvA, rvB, rvC),
                "rv_err" => fill(1.0, n + 3),
                "instrument" => vcat(fill("FEROS_EXPRESS", n),
                                     fill("FEROS_EXPRESS_2022", 2),
                                     fill("FEROS_EXPRESS_2026", 1)))
end

const _SJIT_GROUP = ["FEROS_EXPRESS", "FEROS_EXPRESS_2022", "FEROS_EXPRESS_2026"]
const _SJIT_LABEL = join(_SJIT_GROUP, "+")

function _sjit_cfg(out; sharing = Dict("sigma" => [_SJIT_GROUP]))
    Dict{String,Any}(
        "seed" => 3, "output_dir" => out,
        "star" => Dict("M_s" => 1.0, "R_s" => 1.0),
        "model" => Dict{String,Any}("max_kplanet" => 0, "planet_modes" => String[],
                                    "sharing" => sharing),
        "priors" => Dict{String,Any}(),
        "data" => Dict("rv" => Dict("values" => _sjit_data())),
        "sampler" => Dict("name" => "pt_emcee",
            "kwargs" => Dict("n_temps" => 3, "n_walkers" => 24, "n_steps" => 400,
                             "n_burnin" => 200, "show_progress" => false)),
        "output" => Dict("plots" => ["rv_timeseries"], "ppc" => false,
                         "detection_limits" => false, "loo" => false,
                         "show_progress" => false))
end

function _sjit_params(cfg)
    d, irv, ipm = Nereus._build_data(cfg["data"])
    p, _, _ = Nereus._build_model(cfg, d, Nereus._build_star(cfg["star"]), irv, ipm)
    return p
end

_sjit_val(x) = x isa AbstractDict ? Float64(get(x, "median", get(x, "value", NaN))) : Float64(x)

@testset "shared RV jitter" begin
    @testset "parameter mapping" begin
        p = _sjit_params(_sjit_cfg(mktempdir()))
        nm = p.layout.unfrozen_names
        @test count(startswith("sigma_"), nm) == 1
        @test "sigma_$_SJIT_LABEL" in nm
        # offsets stay per series
        @test sort(filter(startswith("gamma_"), nm)) == sort("gamma_" .* _SJIT_GROUP)
        # every series reads the one sigma slot, and its own gamma slot
        @test length(unique(p.layout.systemic.rv_sigma)) == 1
        @test length(unique(p.layout.systemic.rv_gamma)) == 3

        # no sharing: one jitter per series, as before
        nm0 = _sjit_params(_sjit_cfg(mktempdir(); sharing = Dict())).layout.unfrozen_names
        @test sort(filter(startswith("sigma_"), nm0)) == sort("sigma_" .* _SJIT_GROUP)

        # a partial group: the two late series share, the main one keeps its own
        nm2 = _sjit_params(_sjit_cfg(mktempdir();
            sharing = Dict("sigma" => [_SJIT_GROUP[2:3]]))).layout.unfrozen_names
        @test sort(filter(startswith("sigma_"), nm2)) ==
              sort(["sigma_FEROS_EXPRESS", "sigma_FEROS_EXPRESS_2022+FEROS_EXPRESS_2026"])
    end

    @testset "validation" begin
        @test_throws ArgumentError _sjit_params(_sjit_cfg(mktempdir();
            sharing = Dict("sigma" => [["FEROS_EXPRESS", "NOPE"]])))
        @test_throws ArgumentError _sjit_params(_sjit_cfg(mktempdir();
            sharing = Dict("sigma" => [_SJIT_GROUP[1:2], _SJIT_GROUP[2:3]])))
    end

    @testset "run_job end to end: one jitter recovered, offsets per series" begin
        out = mktempdir()
        path = joinpath(out, "config.json")
        open(io -> JSON3.write(io, _sjit_cfg(out)), path, "w")
        summary = Nereus.run_job(path)
        @test summary["status"] == "ok"
        @test !isempty(filter(f -> occursin("rv_timeseries", f), readdir(out; join = false)) ) ||
              any(occursin("rv_timeseries", f) for (_, _, fs) in walkdir(out) for f in fs)
        par = summary["fitted"]["parameters"]
        @test count(startswith("sigma_"), String.(keys(par))) == 1
        @test 1.5 < _sjit_val(par["sigma_$_SJIT_LABEL"]) < 5.0     # true 3 m/s
        g(k) = _sjit_val(par["gamma_$k"])
        @test abs(g("FEROS_EXPRESS_2022") - g("FEROS_EXPRESS") - 50.0) < 15.0
        @test abs(g("FEROS_EXPRESS_2026") - g("FEROS_EXPRESS") + 80.0) < 20.0
    end
end
