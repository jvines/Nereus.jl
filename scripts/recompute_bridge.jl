#!/usr/bin/env julia
# Run in the project environment:
# julia --project=. scripts/recompute_bridge.jl RUN_DIR [N_PROPOSAL [SEED [N_BOOTSTRAP]]]
# Reads chains.nc and job_config.json; does not write into the finished run.
using Nereus
using Printf

# A general bridge can fall back when :lp uses another sampler's convention.
# This CLI replays a saved posterior: a different density means the saved draws
# are not samples of the reconstructed target, so that fallback is invalid.
function _recompute_check_lp(target, chains)
    D = Nereus._BridgeDraws(chains, target.params.layout.unfrozen_names, target.transform;
                           cinc = Nereus.cyclic_inclination_indices(target.params),
                           sc = Nereus.spin_canon(target.params))
    D.lp === nothing && return
    mom = Nereus._bridge_moments(D)
    checks = Dict{String,Any}()
    col = Nereus._bridge_stored_lp(target, D, mom.keep, mom.n,
        Nereus._BridgeEvaluator(target), zeros(length(D.cols)), checks)
    discrepancy = get(checks, "lp_check_max_abs", NaN)
    col === nothing && throw(ArgumentError(
        "reconstructed target does not match the stored log posterior " *
        "(checked log-density discrepancy $discrepancy). " *
        "Use the original resolved priors, data and compatible Nereus revision; " *
        "changed defaults require a new posterior sample before recomputing ln Z."))
    return nothing
end

function recompute_bridge(args = ARGS; io::IO = stdout)
    1 <= length(args) <= 4 || throw(ArgumentError(
        "usage: recompute_bridge.jl RUN_DIR [N_PROPOSAL [SEED [N_BOOTSTRAP]]]"))
    outdir = abspath(args[1])
    n_proposal = length(args) >= 2 ? parse(Int, args[2]) : 20_000
    seed = length(args) >= 3 ? parse(Int, args[3]) : 1
    n_bootstrap = length(args) >= 4 ? parse(Int, args[4]) : 200
    n_proposal > 0 || throw(ArgumentError("N_PROPOSAL must be positive"))
    n_bootstrap >= 2 || throw(ArgumentError("N_BOOTSTRAP must be at least 2 to report an error"))
    replay = Nereus._replay(Dict("output_dir" => outdir))
    for name in names(replay.chains, :parameters)
        s = String(name)
        (s == "n_planets" || startswith(s, "noise_active_")) || continue
        length(unique(Nereus._draws(replay.chains, name))) > 1 &&
            throw(ArgumentError("bridge evidence requires a fixed-dimension chain; $s varies"))
    end
    target = Nereus.NereusTarget(replay.target.params, replay.target.data;
                                 unconstrained = true)
    _recompute_check_lp(target, replay.chains)
    timings = Dict{String, Any}()
    b = bridge_evidence(target, replay.chains; n_proposal, seed, n_bootstrap, timings)
    b.converged && isfinite(b.log_z) && isfinite(b.se) ||
        error("bridge did not produce a converged evidence and finite error")
    guard = Nereus._bridge_guard(replay.chains, target.params)
    guard.ok || error("bridge evidence is not reportable: $(guard.why)")
    @printf(io, "ln Z = %.8f +/- %.8f\n", b.log_z, b.se)
    @printf(io, "posterior draws = %d; proposal draws = %d; components = %d; overlap = %.6f\n",
            b.n_post, b.n_prop, timings["proposal_components"], b.overlap)
    return b
end

abspath(PROGRAM_FILE) == (@__FILE__) && recompute_bridge()
