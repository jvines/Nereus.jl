# Shared by the parent test and its signal-receiving subprocesses.
using Nereus, Random, Serialization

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

function _signal_run(engine, path; resume = false, n_chains = 1)
    tg = _signal_target()
    common = (; checkpoint = path, checkpoint_interval = Inf, resume, seed = 42)
    td = TransDimConfig(max_kplanet = 1, birth_strategies = [PriorBirth()],
                         birth_weights = [1.0])
    if engine == "pt_emcee"
        return sample_pt_emcee(tg, tg.data; common..., n_steps = 120, n_burnin = 60,
            n_temps = 4, n_walkers = 12, show_progress = false, bridge_headline = false,
            progress_log = path * ".jsonl")
    elseif engine == "transdim_pt_emcee"
        reset_transdim_caches!()
        return sample_transdim_pt_emcee(tg, tg.data; common..., td, n_steps = 120,
            n_burnin = 60, n_temps = 4, n_walkers = 12, show_progress = false)
    elseif engine == "pt_whitening"
        return sample_pt_whitening(tg, tg.data; common..., n_steps = 120,
            n_burnin = 60, n_temps = 4, n_walkers = 12, show_progress = false)
    elseif engine == "ensemble"
        return sample_ensemble(tg; common..., n_steps = 120, n_burnin = 60,
            n_walkers = 12, n_chains, n_scouts = 0, show_progress = false)
    elseif engine == "ess"
        return sample_ess(tg, tg.data; common..., n_samples = 60, n_burnin = 60,
                           n_chains)
    elseif engine == "nuts"
        return sample_nuts(tg; common..., n_samples = 60, n_warmup = 60,
                           n_chains, n_scouts = 0, warm_start = false, progress = false)
    elseif engine == "pt_hmc"
        return sample_pt_hmc(tg; common..., n_sweeps = 24, n_warmup = 60,
            n_temps = 2, warm_start = false, adapt_ladder = false, progress = false,
            bridge_n = 100)
    elseif engine in ("moms", "rjmcmc")
        sampler = engine == "moms" ? sample_moms : sample_rjmcmc
        return sampler(tg, tg.data; common..., td, n_samples = 120, n_warmup = 60,
            n_chains, n_scouts = 0, within_model = :rwm, show_progress = false)
    elseif engine == "pt"
        return sample_pt(tg; common..., n_rounds = 6, n_warmup_rounds = 3,
                         n_chains = 4, show_report = false)
    end
    error("unknown test engine $engine")
end

_signal_draws(r) = hasproperty(r, :chains) ? r.chains.value.data :
                   r isa Tuple ? r[1].value.data : r.value.data

# NUTS transition statistics include wall time, which is not sampler state.
_signal_without_timing(x) = x
_signal_without_timing(x::AbstractVector) = map(_signal_without_timing, x)
_signal_without_timing(x::NamedTuple) =
    (; (k => _signal_without_timing(v) for (k, v) in pairs(x) if k != :stats)...)

function _signal_checkpoint_hashes(engine, path, nc)
    paths = if nc > 1 && engine in ("ensemble", "moms")
        [Nereus._chain_checkpoint_path(path, c) for c in 1:nc]
    elseif nc > 1 && engine == "ess"
        stem, ext = splitext(path)
        [string(stem, ".chain", c, ext) for c in 1:nc]
    else
        [path]
    end
    return [Nereus.content_hash(_signal_without_timing(open(deserialize, p).state)) for p in paths]
end

struct _SignalSerializationFailure end
Serialization.serialize(::Serialization.AbstractSerializer, ::_SignalSerializationFailure) =
    error("deliberate checkpoint serialization failure")
