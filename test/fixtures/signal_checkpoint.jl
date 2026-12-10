# Shared by the parent test and its signal-receiving subprocesses.
using Nereus, Random, Serialization

# Cold package loading and JIT compilation belong to startup, before the ready
# marker and signal delivery. Keep this separate from the ten-second shutdown check.
const _SIGNAL_STARTUP_TIMEOUT = 900

# Reuse caches without generating package images where the CLI supports it.
_signal_cache_args(version = VERSION) =
    version >= v"1.11" ? ["--compiled-modules=existing"] : String[]

function _signal_action_fields(buf)
    Sys.islinux() || return (buf[1], buf[2])
    flags = reinterpret(UInt32, buf)[35]
    # Linux/glibc can leave an unused sa_restorer word unspecified (notably
    # aarch64). SA_RESTORER alone makes that pointer part of the disposition;
    # retain the handler, effective mask and all flags in either case.
    restorer = iszero(flags & UInt32(0x04000000)) ? nothing : buf[19]
    return (buf[1], buf[2], flags, restorer)
end

function _signal_target()
    rng = MersenneTwister(19)
    t = 2_460_000.0 .+ sort!(60 .* rand(rng, 24))
    rv = 12 .* sin.(2π .* (t .- 2_460_000.0) ./ 4.23) .+ randn(rng, 24)
    build_target(
        planets = (b = (P = LogUniformPrior(4.0, 4.5), K = LogUniformPrior(5.0, 25.0),
                        sesinw = 0.1, secosw = 0.1, Mo = UniformPrior(0.0, 2π)),),
        rv = (SIM = (data = (t = t, rv = rv, rv_err = ones(24)),
                     sigma = LogUniformPrior(0.5, 3.0)),))
end

# Exercise the actual run_job entry point, including its native timeout task,
# without plotting or external input files. Keep the same trajectory settings
# for the reference run and the interrupted/resumed run.
function _signal_job(path; resume = false, timeout_sec = 3600)
    tg = _signal_target()
    cfg = Dict{String,Any}(
        "output_dir" => dirname(path), "seed" => 42,
        "timeout_sec" => timeout_sec,
        "data" => Dict("rv" => Dict("values" => Dict(
            "bjd" => tg.data.t_rv, "rv" => tg.data.rv,
            "rv_err" => tg.data.rv_err,
            "instrument" => fill("SIM", length(tg.data.rv))))),
        "model" => Dict("max_kplanet" => 1, "planet_modes" => ["RV_ONLY"]),
        "priors" => Dict(
            "P_k1" => Dict("type" => "LogUniformPrior", "args" => [4.0, 4.5]),
            "K_k1" => Dict("type" => "LogUniformPrior", "args" => [5.0, 25.0]),
            "sesinw_k1" => Dict("type" => "FixedPrior", "args" => [0.1]),
            "secosw_k1" => Dict("type" => "FixedPrior", "args" => [0.1]),
            "Mo_k1" => Dict("type" => "UniformPrior", "args" => [0.0, 2π]),
            "sigma_SIM" => Dict("type" => "LogUniformPrior", "args" => [0.5, 3.0])),
        "sampler" => Dict("name" => "ensemble", "kwargs" => Dict(
            "n_steps" => 120, "n_burnin" => 60, "n_walkers" => 12,
            "n_chains" => 1, "n_scouts" => 0, "show_progress" => false,
            "checkpoint" => path, "checkpoint_interval" => Inf, "resume" => resume)),
        "output" => Dict("plots" => String[], "ppc" => false, "loo" => false,
                         "detection_limits" => false))
    return run_job(cfg)
end

# Compile only the selected engine in each fresh signal-receiving process.
_signal_run(engine, path; kwargs...) = _signal_run(Val(Symbol(engine)), path; kwargs...)

function _signal_run(::Val{E}, path; resume = false, n_chains = 1, n_warmup = 60) where {E}
    tg = _signal_target()
    common = (; checkpoint = path, checkpoint_interval = Inf, resume, seed = 42)
    td = TransDimConfig(max_kplanet = 1, birth_strategies = [PriorBirth()],
                         birth_weights = [1.0])
    if E === :pt_emcee
        return sample_pt_emcee(tg, tg.data; common..., n_steps = 120, n_burnin = 60,
            n_temps = 4, n_walkers = 12, show_progress = false, bridge_headline = false,
            progress_log = path * ".jsonl")
    elseif E === :transdim_pt_emcee
        reset_transdim_caches!()
        return sample_transdim_pt_emcee(tg, tg.data; common..., td, n_steps = 120,
            n_burnin = 60, n_temps = 4, n_walkers = 12, show_progress = false)
    elseif E === :pt_whitening
        return sample_pt_whitening(tg, tg.data; common..., n_steps = 120,
            n_burnin = 60, n_temps = 4, n_walkers = 12, show_progress = false)
    elseif E === :ensemble
        return sample_ensemble(tg; common..., n_steps = 120, n_burnin = 60,
            n_walkers = 12, n_chains, n_scouts = 0, show_progress = false)
    elseif E === :ess
        return sample_ess(tg, tg.data; common..., n_samples = 60, n_burnin = 60,
                           n_chains)
    elseif E === :nuts
        return sample_nuts(tg; common..., n_samples = 60, n_warmup,
                           n_chains, n_scouts = 0, warm_start = false, progress = false)
    elseif E === :pt_hmc
        return sample_pt_hmc(tg; common..., n_sweeps = 24, n_warmup = 60,
            n_temps = 2, warm_start = false, adapt_ladder = false, progress = false,
            bridge_n = 100)
    elseif E === :moms || E === :rjmcmc
        sampler = E === :moms ? sample_moms : sample_rjmcmc
        return sampler(tg, tg.data; common..., td, n_samples = 120, n_warmup = 60,
            n_chains, n_scouts = 0, within_model = :rwm, show_progress = false)
    elseif E === :pt
        return sample_pt(tg; common..., n_rounds = 6, n_warmup_rounds = 3,
                         n_chains = 4, show_report = false)
    end
    error("unknown test engine $E")
end

_signal_draws(r) = hasproperty(r, :chains) ? r.chains.value.data :
                   r isa Tuple ? r[1].value.data : r.value.data

# NUTS transition statistics include wall time, which is not sampler state.
_signal_without_timing(x) = x
_signal_without_timing(x::AbstractVector) = map(_signal_without_timing, x)
function _signal_without_timing(x::NamedTuple)
    storage = get(x, :storage, nothing)
    if storage in (:ptmem_matrix_v1, :ptmem_evidence_v1, :ptmem_evidence_v2)
        # Compare the committed contents, not companion filenames or an
        # uncommitted appended tail. The signal fixtures keep only 120 steps.
        bytes = storage === :ptmem_matrix_v1 ? 8 * x.nrows * x.ncols :
                x.n_completed * Nereus._evidence_record_bytes(x.n_chains, storage === :ptmem_evidence_v1 ? 1 : 2)
        payload = open(x.path) do io
            Nereus.content_hash(read(io, bytes))
        end
        return (; (k => _signal_without_timing(v) for (k, v) in pairs(x) if k != :path)...,
                  payload)
    end
    return (; (k => _signal_without_timing(v) for (k, v) in pairs(x) if k != :stats)...)
end


# AdvancedHMC allocates this intermediate buffer with similar(M⁻¹), without
# initializing it. Both mass-matrix fields remain part of the replay comparison.
_signal_without_timing(x::Nereus.AdvancedHMC.DiagEuclideanMetric) =
    (; (f => _signal_without_timing(getfield(x, f)) for f in fieldnames(typeof(x))
        if f != :_temp)...)

# PT-emcee deliberately refills its uncheckpointed burn-in diagnostic ring
# after resume. These cached strings are progress displays only; every other
# saved field, including convergence state, counters and RNGs, remains checked.
function _signal_resume_state(engine, state)
    trajectory = engine == "pt_emcee" ?
        (; (k => v for (k, v) in pairs(state)
            if k ∉ (:burn_rhat_str, :burn_ess_str))...) : state
    if engine == "rjmcmc"
        # This RV-only, at-most-one-planet fixture never decodes a transit or
        # checks pairwise stability. These buffers are allocated uninitialized.
        # Keep every other workspace field, including RWM adaptation/RV caches.
        unused = (:transit_Ps, :transit_es, :transit_ws, :transit_Tps,
                  :transit_rrs, :transit_bs, :transit_a_Rs, :transit_active,
                  :stab_order, :stab_masses, :stab_sma)
        chains = map(trajectory.chains) do chain
            ws = (; (k => v for (k, v) in pairs(chain.ws) if k ∉ unused)...)
            merge(chain, (; ws))
        end
        trajectory = merge(trajectory, (; chains))
    end
    return _signal_without_timing(trajectory)
end

function _signal_checkpoint_hashes(engine, path, nc)
    paths = if nc > 1 && engine in ("ensemble", "moms")
        [Nereus._chain_checkpoint_path(path, c) for c in 1:nc]
    elseif nc > 1 && engine == "ess"
        stem, ext = splitext(path)
        [string(stem, ".chain", c, ext) for c in 1:nc]
    else
        [path]
    end
    return [Nereus.content_hash(_signal_resume_state(engine, open(deserialize, p).state)) for p in paths]
end

struct _SignalSerializationFailure end
Serialization.serialize(::Serialization.AbstractSerializer, ::_SignalSerializationFailure) =
    error("deliberate checkpoint serialization failure")
