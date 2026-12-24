using Nereus, Random, SHA

function ptmem_target()
    rng = MersenneTwister(73344)
    t0 = sort!(100 .* rand(rng, 24))
    build_target(
        planets = (b = (P = LogUniformPrior(4.0, 4.5), K = LogUniformPrior(10.0, 90.0),
                        sesinw = 0.1, secosw = 0.1, Mo = UniformPrior(0.0, 2pi)),),
        rv = (SIM = (data = (t = t0 .+ 2_460_000.0,
                             rv = 40 .* sin.(2pi .* t0 ./ 4.23) .+ randn(rng, 24),
                             rv_err = fill(1.5, 24)), sigma = LogUniformPrior(0.5, 10.0)),))
end

ptmem_digest(a::AbstractArray{Float64}) = bytes2hex(sha256(reinterpret(UInt8, vec(Array(a)))))
ptmem_report(r) = [r.ti..., r.ti_plus..., r.ss_plus..., r.hybrid...,
                    r.hybrid_beta_star, r.halves...]

function ptmem_fixture()
    out = String[]
    for thin in (1, 3)
        tg = ptmem_target()
        r = sample_pt_emcee(tg, tg.data; n_temps = 4, n_walkers = 12,
            n_steps = 460, n_burnin = 60, seed = 23, thin, show_progress = false,
            bridge_headline = false,
            adapt_ladder = false)  # the 49adbe7 pattern ran the then-default fixed ladder
        append!(out, [ptmem_digest(r.chains.value.data), ptmem_digest(ptmem_report(r.evidence)),
                      ptmem_digest([r.log_evidence, r.log_evidence_laplace, r.log_evidence_bridge]),
                      ptmem_digest(r.ladder.betas), ptmem_digest(r.ladder.swap_rate),
                      ptmem_digest(r.ladder.swap_distance)])
        tg = ptmem_target()
        td = TransDimConfig(max_kplanet = 1)
        r = sample_transdim_pt_emcee(tg, tg.data; td, n_temps = 4, n_walkers = 12,
            n_steps = 460, n_burnin = 60, seed = 23, thin, show_progress = false)
        append!(out, [ptmem_digest(r.chains.value.data), ptmem_digest(ptmem_report(r.evidence_report)),
                      ptmem_digest([r.log_evidence]),
                      ptmem_digest(r.ladder.betas), ptmem_digest(r.ladder.swap_rate),
                      ptmem_digest(r.ladder.swap_distance)])
        tg = ptmem_target()
        r = sample_pt_whitening(tg, tg.data; n_temps = 4, n_walkers = 12,
            n_steps = 460, n_burnin = 60, seed = 23, thin, show_progress = false)
        append!(out, [ptmem_digest(r.chains.value.data), ptmem_digest(ptmem_report(r.evidence)),
                      ptmem_digest([r.log_evidence])])
    end
    r = sample_pt_hmc(ptmem_target(); n_temps = 4, n_walkers_per_temp = 1,
        betas = [0.0, 0.01, 0.3, 1.0], n_warmup = 40, n_sweeps = 220,
        seed = 23, progress = false)
    append!(out, [ptmem_digest(r[1].value.data), ptmem_digest(ptmem_report(r[3])),
                  ptmem_digest([r[2]])])
    out
end
