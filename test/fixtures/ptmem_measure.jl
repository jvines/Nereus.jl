# Run against either revision; report non-cold retained bytes and checkpoint
# bytes separately from the required cold-chain payload. No RSS assumptions.
using Nereus, Serialization
include("ptmem_fixture.jl")

mktempdir() do dir
    for steps in (200, 800, 3200)
        tg = ptmem_target()
        path = joinpath(dir, "state.jls")
        sample_pt_emcee(tg, tg.data; n_temps = 4, n_walkers = 12, n_steps = steps,
            n_burnin = 60, seed = 23, show_progress = false, bridge_headline = false,
            checkpoint = path)
        saved = open(deserialize, path).state
        history = (; saved.evidence_blocks, saved.β_hist, saved.swap_hist, saved.smd_hist)
        io = IOBuffer(); serialize(io, history)
        println("PTMEM steps=$steps histories_retained=$(Base.summarysize(history)) " *
                "histories_checkpoint=$(position(io)) checkpoint=$(filesize(path)) " *
                "cold_payload=$(8 * (length(saved.samples) + length(saved.lp_samples)))")
    end
end
