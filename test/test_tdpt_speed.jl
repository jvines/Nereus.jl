# Trans-dim speed-ups that must not change the sampler's proposals:
#   * the BLS peak search and its refinement run on dynamically scheduled tasks
#     and give exactly the serial result (same proposal, same density);
#   * the density a death carries from the informed-birth cache equals the one
#     recomputed from scratch at the same state (the cached and uncached
#     proposals are the same function of the state they condition on).
using Test
using Random
using Nereus
using Nereus: propose_planet_birth, propose_planet_death, JointInformedBirth,
               TransDimState, Theta, reset_transdim_caches!

r_k(r) = r.chains[:n_planets].data

function _speed_setup(max_k = 2)
    rng = MersenneTwister(5)
    t_rv = collect(0.0:1.0:120.0)
    rv = 15.0 .* sin.(2π .* t_rv ./ 7.3) .+ randn(rng, length(t_rv))
    t_ph = collect(0.0:0.02:60.0)
    fl = ones(length(t_ph))
    for i in eachindex(t_ph)
        abs(mod(t_ph[i] - 1.1 + 1.65, 3.3) - 1.65) < 0.08 && (fl[i] -= 4e-3)
    end
    fl .+= 4e-4 .* randn(rng, length(t_ph))
    data = Data(; t_rv = t_rv, rv = rv, rv_err = ones(length(t_rv)),
                 t_phot = t_ph, flux = fl, flux_err = fill(4e-4, length(t_ph)),
                 phot_inst = ones(Int, length(t_ph)))
    params = Params(max_kplanet = max_k, planet_modes = fill(RV_ONLY, max_k),
                    instruments = InstrumentConfig(rv = ["HARPS"], pm = ["SIM"]),
                    data = data, M_s = 1.0)
    return params, data
end

@testset "trans-dim speed-ups keep the proposals" begin
    params, data = _speed_setup()
    th0 = Theta{Float64}(params; td = TransDimState(max_planets = 2))

    @testset "spawned BLS gives the same birth and the same density" begin
        out = Dict{Bool, Any}()
        for sp in (false, true)
            Nereus._BLS_SPAWN[] = sp
            reset_transdim_caches!()
            r = MersenneTwister(77)
            born, lq = propose_planet_birth(th0, r, JointInformedBirth(); data = data)
            out[sp] = (copy(born.values), lq)
        end
        Nereus._BLS_SPAWN[] = true
        @test out[false][1] == out[true][1]
        @test out[false][2] == out[true][2]
        @test isfinite(out[true][2])
    end

    @testset "cached reverse density equals the freshly computed one" begin
        reset_transdim_caches!()
        born, lq_b = propose_planet_birth(th0, MersenneTwister(78), JointInformedBirth(); data = data)
        @test isfinite(lq_b)
        # the birth filled the caches of the state it started from; the death
        # back to that state reads them
        _, lq_cached = propose_planet_death(born, MersenneTwister(79), JointInformedBirth(); data = data)
        reset_transdim_caches!()
        _, lq_fresh = propose_planet_death(born, MersenneTwister(79), JointInformedBirth(); data = data)
        @test lq_cached == lq_fresh
        @test isfinite(lq_cached)
    end
end

@testset "trans-dim chain is unchanged by the spawned BLS" begin
    # Same seed, serial vs spawned period scans: per-task RNGs and the
    # serial-order argmax make the whole chain, hence the posterior on the number
    # of planets and on every parameter, identical (not merely within MC error).
    params, data = _speed_setup()
    kw = (td = TransDimConfig(max_kplanet = 2), n_temps = 4, n_walkers = 16,
          n_burnin = 30, n_steps = 60, seed = 11, show_progress = false,
          prune_stranded = false)
    res = Dict{Bool, Any}()
    for sp in (false, true)
        Nereus._BLS_SPAWN[] = sp
        reset_transdim_caches!()
        tg = Nereus.NereusTarget(params, data)
        res[sp] = sample_transdim_pt_emcee(tg, data; kw...)
    end
    Nereus._BLS_SPAWN[] = true
    cube(r) = r.chains.value.data
    @test cube(res[false]) == cube(res[true])
    k = vec(r_k(res[true]))
    @test any(>(0), k)   # the chain did visit planet models
end
