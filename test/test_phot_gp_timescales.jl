# Default priors of the photometric GPs: the Matérn and the SHO reach the same
# shortest time scale (1/ω0 of a 0.1-d SHO), and the RV Matérn keeps its 1-d floor.
using Test
using Nereus

@testset "photometric GP default time scales" begin
    inst = Nereus.InstrumentConfig(["HARPS"], ["TESS"])
    dat = Nereus.Data(; t_rv = collect(0.0:10.0:90.0), rv = randn(10), rv_err = ones(10), rv_inst = ones(Int, 10),
                       t_phot = collect(0.0:0.01:1.0), flux = ones(101), flux_err = fill(1e-3, 101),
                       phot_inst = ones(Int, 101))
    tmin = 0.1 / (2π)
    d = Dict{String, Any}()
    Nereus._default_noise_priors!(d, Nereus.MaternGP(channel = :phot), inst, dat, 10.0, 0.01)
    k = only(filter(x -> startswith(x, "matern_rho"), collect(keys(d))))
    @test Nereus.bounds(d[k])[1] ≈ tmin
    @test Nereus.bounds(d[k])[2] ≈ 100.0
    d = Dict{String, Any}()
    Nereus._default_noise_priors!(d, Nereus.CeleriteSHO(channel = :phot), inst, dat, 10.0, 0.01)
    k = only(filter(x -> startswith(x, "gp_log_omega0"), collect(keys(d))))
    @test exp(Nereus.bounds(d[k])[2]) ≈ 1 / tmin            # same shortest time scale
    @test exp(Nereus.bounds(d[k])[2]) ≈ 2π / 0.1             # unchanged SHO period floor
    d = Dict{String, Any}()
    Nereus._default_noise_priors!(d, Nereus.MaternGP(channel = :rv), inst, dat, 10.0, 0.01)
    k = only(filter(x -> startswith(x, "matern_rho"), collect(keys(d))))
    @test Nereus.bounds(d[k])[1] ≈ 1.0                       # RV floor kept
end
