# Sampler diagnostics, persisted.
#
# Every engine computed run-health numbers and then dropped most of them on the
# floor: `_normalize` kept four fields off the result object and nothing else,
# and R-hat / ESS were computed by pt_emcee every `diag_every` steps purely to
# drive the progress bar and then discarded. The numbers you would quote to
# justify a fit were not in the output file.
#
# What is collectable differs by engine, and forcing one schema on all of them
# would be worse than collecting nothing:
#
#   * pt_emcee / pt_whitening keep walkers as the chain axis, so multi-chain
#     R-hat is meaningful. nuts runs 4 independent chains by default, likewise.
#   * pt, pt_hmc, transdim_pt_emcee, and moms/rjmcmc/ensemble/ess at their
#     default n_chains=1 return a single flat chain. ESS is still meaningful
#     within it; R-hat is NOT DEFINED and is omitted rather than faked.
#   * the nested family (nested, nested_ins, nested_dynamic, daedalus)
#     resamples to equal weight before returning. Those draws are not a Markov
#     trajectory, so neither autocorrelation-based ESS nor R-hat means what it
#     usually means. They get their evidence and iteration counts instead.
#   * pa / smc return an SMC population at beta=1, same argument.
#   * map has no chains at all; its diagnostics are trust flags.
#
# See SAMPLER_DIAGNOSTICS.md for what each sampler still discards internally.

"""Engines whose returned draws are not a Markov trajectory, so R-hat and
autocorrelation ESS do not carry their usual meaning."""
const _RESAMPLED_ENGINES = Set([
    "nested", "nested_ins", "nested_dynamic", "daedalus",  # resampled to equal weight
    "pa", "smc",                                            # SMC population at beta=1
    "ofti",                                                 # i.i.d. rejection draws
])

"""Result fields worth keeping, across every engine. Harvested by reflection so
an engine that grows a field gets it persisted without touching this list
twice."""
const _DIAG_FIELDS = (
    # evidence
    :log_evidence, :log_evidence_err, :log_evidence_laplace, :log_evidence_bridge,
    :log_z, :log_z_err, :log_z_ns, :log_z_ns_err, :log_z_ins, :log_z_baseline, :log_z_batch,
    :log_evidence_history,
    # effort
    :n_evals, :n_iters, :n_iters_baseline, :n_iters_batch,
    # mixing
    :acceptance, :acceptance_within, :acceptance_swap, :acceptance_transdim,
    :acceptance_de,
    :betas, :beta_history, :ess_history, :whitening_active_after,
    # collective drift of the β = 1 ensemble (src/diagnostics/drift.jl)
    :drift,
    # trans-dim move bookkeeping
    :td_proposed, :td_accepted, :noise_td_proposed, :noise_td_accepted, :noise_swaps,
    :planet_birth_proposed, :planet_birth_accepted,
    :planet_death_proposed, :planet_death_accepted,
    # MAP trust flags
    :converged, :railed, :railed_params, :n_basins, :dominance, :log_posterior,
    # dynamic NS targets
    :target_L_lo, :target_L_hi,
)

"""
    _diag_by_param(f, chains; kwargs...) -> ChainDataFrame

`f(chains; kwargs...)` for `f` one of MCMCChains' `ess` (`kind` `:bulk` or
`:tail`), `rhat` and `ess_rhat` (`kind` `:rank`, their default): the same
table, from `_rank_diag_batch` (src/diagnostics/rank_diag.jl). Each
parameter's draws are read in place and sorted once per run however many
stages ask; the numbers are MCMCDiagnosticTools' to the bit. Anything else
(other kinds or keywords, no `:parameters` section, values that are not plain
Float64, a tail ESS the library would refuse) is `f(chains; kwargs...)`.
"""
function _diag_by_param(f, chains::MCMCChains.Chains; kwargs...)
    is_ess = f === _MCDT.ess
    is_ess || f === _MCDT.rhat || f === _MCDT.ess_rhat || return f(chains; kwargs...)
    all(==(:kind), keys(kwargs)) || return f(chains; kwargs...)
    kind = get(kwargs, :kind, is_ess ? :bulk : :rank)
    (is_ess ? kind in (:bulk, :tail) : kind === :rank) || return f(chains; kwargs...)
    pc = _chain_param_cols(chains)
    pc === nothing && return f(chains; kwargs...)
    ps, cols = pc
    data = chains.value.data
    r = _rank_diag_batch([() -> view(data, :, j, :) for j in cols], :split2;
                         n_max = size(data, 1) * size(data, 3))
    if f === _MCDT.rhat
        return MCMCChains.ChainDataFrame("R-hat", (parameters = ps,
                                                   rhat = [x.rhat_rank for x in r]))
    end
    if kind === :tail
        all(x -> x.tail_ok, r) || return f(chains; kwargs...)
        ess = [x.ess_tail for x in r]
    else
        ess = [x.ess_bulk for x in r]
    end
    ess_per_sec = ess ./ MCMCChains.compute_duration(chains)
    is_ess && return MCMCChains.ChainDataFrame("ESS", (parameters = ps, ess = ess,
                                                       ess_per_sec = ess_per_sec))
    return MCMCChains.ChainDataFrame("ESS/R-hat", (parameters = ps, ess = ess,
                                                   rhat = [x.rhat_rank for x in r],
                                                   ess_per_sec = ess_per_sec))
end

"""Per-parameter ESS and, when there is more than one chain, R-hat.

R-hat needs at least two chains by construction. An engine that returns one
flat chain gets ESS alone rather than a fabricated 1.0.
"""
function chain_convergence(chains)
    chains === nothing && return nothing
    try
        n_chains = size(chains, 3)
        per = Dict{String, Any}()
        e_bulk = _diag_by_param(MCMCChains.ess, chains; kind = :bulk)
        e_tail = _diag_by_param(MCMCChains.ess, chains; kind = :tail)
        names_ = String.(e_bulk.nt.parameters)
        rh = n_chains >= 2 ? _diag_by_param(MCMCChains.rhat, chains).nt.rhat : nothing
        for (i, nm) in enumerate(names_)
            entry = Dict{String, Any}("ess_bulk" => e_bulk.nt.ess[i],
                                       "ess_tail" => e_tail.nt.ess[i])
            rh === nothing || (entry["rhat"] = rh[i])
            per[nm] = entry
        end
        out = Dict{String, Any}("n_chains" => n_chains,
                                 "n_iter" => size(chains, 1),
                                 "per_parameter" => per)
        finite(v) = filter(isfinite, v)
        eb, et = finite(e_bulk.nt.ess), finite(e_tail.nt.ess)
        isempty(eb) || (out["worst_ess_bulk"] = minimum(eb))
        isempty(et) || (out["worst_ess_tail"] = minimum(et))
        if rh !== nothing
            r = finite(rh)
            isempty(r) || (out["worst_rhat"] = maximum(r))
        else
            out["rhat_note"] = "one chain: R-hat is undefined, ESS is within-chain"
        end
        return out
    catch err
        return Dict{String, Any}("error" => sprint(showerror, err))
    end
end

"""Tuple-returning engines, by what their 2nd and 3rd slots actually hold.

They do not agree with each other. `pt`, `pt_hmc`, `nested` and `daedalus` put
log evidence in slot 2; `moms` and `rjmcmc` put an EVALUATION COUNT there. The
facade took slot 2 as log_z unconditionally, so moms and rjmcmc have been
reporting a count as their evidence.
"""
const _TUPLE_SLOTS = Dict{String, Tuple{Vararg{Symbol}}}(
    "pt"        => (:log_evidence, :n_evals),      # slot 3 only on the trans-dim path
    "pt_hmc"    => (:log_evidence, :evidence),
    "nested"    => (:log_evidence, :log_evidence_err),
    "daedalus"  => (:log_evidence, :_strategy),    # slot 3 is adaptation state
    "moms"      => (:n_evals, :_strategy),         # NOT evidence
    "rjmcmc"    => (:n_evals,),                    # NOT evidence
)

# What summary.json says mode-Laplace is, wherever it carries the value.
const _LAPLACE_LABEL = "approximation: a Gaussian at the posterior mode; log_z only " *
                       "when there is no usable bridge and no quotable tempered " *
                       "value that agrees with it"

# The order `reported` names an estimator in when several carry the value
# `log_z` reports: the headline's own order (bridge, a nested engine's log Z,
# the tempered stack, then mode-Laplace).
const _EVIDENCE_REPORT_ORDER = ("bridge", "nested", "hybrid", "ti_plus", "ss_plus",
                                "ti", "ss", "mode_laplace")

# Whether a result's tempered evidence (TI, TI+, SS+, H+) can be quoted, from the
# ladder and swap rates it records: `_tempered_quotable` (src/samplers/evidence.jl)
# at the default `swap_min`.
function _result_tempered_quotable(result)
    βs = hasproperty(result, :betas) ? getproperty(result, :betas) : nothing
    sw = hasproperty(result, :acceptance_swap) ? getproperty(result, :acceptance_swap) : nothing
    (βs isa AbstractVector && sw isa AbstractVector && !isempty(βs)) ||
        return (false, "the run does not record its ladder and swap rates")
    # The half-run values, where the report keeps them (`_evidence_halves`).
    halves = (NaN, NaN)
    for rf in (:evidence, :evidence_report)
        r = hasproperty(result, rf) ? getproperty(result, rf) : nothing
        (r !== nothing && hasproperty(r, :halves)) && (halves = r.halves; break)
    end
    ok, why = _tempered_quotable(βs, sw; halves)
    ok || return (ok,why)
    for rf in (:evidence,:evidence_report)
        r = hasproperty(result,rf) ? getproperty(result,rf) : nothing
        r isa EvidenceReport || continue
        isfinite(r.ss_plus[1]) || return (false,"SS+ is not finite")
        return (true,join(filter(!isempty,[why,r.head.why]),"; "))
    end
    (ok,why)
end

# Shared by scalar-result and tuple-result writers; keep their existing error
# key (`se` in summary.evidence, `sigma` in raw diagnostics).
function _tempered_fields!(ev,rep; error_key="se", ok=true, why="")
    if ok
        for (key,fld) in (("ti",:ti),("ti_plus",:ti_plus),("ss_plus",:ss_plus),
                          ("hybrid",:hybrid),("ss",:ss))
            hasproperty(rep,fld) || continue
            t = getproperty(rep,fld)
            (t isa Tuple && length(t)==2 && isfinite(t[1])) || continue
            ev[key] = Dict("log_z"=>Float64(t[1]),error_key=>Float64(t[2]))
        end
        hasproperty(rep,:hybrid_beta_star) && (ev["hybrid_beta_star"]=rep.hybrid_beta_star)
    end
    if hasproperty(rep,:head)
        ev["head"] = Dict{String,Any}(String(k)=>v for (k,v) in pairs(rep.head))
        isempty(rep.head.why) || occursin(rep.head.why,why) ||
            (why = join(filter(!isempty,[why,rep.head.why]),"; "))
    end
    ev["tempered_check"] = Dict{String,Any}("quotable"=>ok,"why"=>why)
    ev
end

function _ss_bridge_comparison!(ev)
    ss = get(ev,"ss",nothing); bridge = get(ev,"bridge",nothing)
    ss isa AbstractDict || return ev
    z = bridge isa AbstractDict ? get(bridge,"log_z",NaN) : bridge
    z isa Real && isfinite(z) || return ev
    bse = bridge isa AbstractDict ? get(bridge,"se",NaN) : get(ev,"bridge_se",NaN)
    bse = bse isa Real ? Float64(bse) : NaN
    se = Float64(get(ss,"se",get(ss,"sigma",NaN)))
    combined = hypot(se,bse)
    delta = Float64(ss["log_z"]-z)
    sigma = isnan(combined) ? NaN : combined > 0 ? delta/combined :
            delta == 0 ? 0.0 : copysign(Inf,delta)
    ev["ss_minus_bridge"] = Dict("delta_log_z"=>delta,"se"=>combined,"sigma"=>sigma)
    ev
end

# The evidence block of summary.json, for run_job (`_populate_summary!`) and the
# fit_* functions (`_evidence_block!`): bridge; mode-Laplace, a plain number as
# it always was, with `mode_laplace_check` beside it labelling it as the
# approximation it is and giving its distance from bridge; the tempered stack
# only when its ladder can carry it, and otherwise `tempered_check` saying why
# not; which of them `lz` (the reported log Z) is, or "none"; and a nested
# engine's log Z with its error, `nested`
# = (log_z, se) (`_ns_evidence` on the fit_* path, `log_evidence_err` on
# run_job's). `nothing` when the result carries none of them.
# The public pt/pt_hmc APIs retain their historical tuple return shapes.
function _tuple_tempered_result(raw::Tuple)
    isempty(raw) && return nothing
    chains = raw[1]
    info = hasproperty(chains,:info) ? chains.info : NamedTuple()
    report = length(raw)>=3 && raw[3] isa EvidenceReport ? raw[3] :
             get(info,:evidence,nothing)
    report isa EvidenceReport || return nothing
    extra = length(raw)>=4 ? raw[4] : NamedTuple()
    (;evidence=report, betas=get(extra,:betas,get(info,:betas,Float64[])),
      acceptance_swap=get(extra,:swap_acc,get(info,:acceptance_swap,Float64[])),
      log_evidence_bridge=get(extra,:bridge,NaN),
      log_evidence_bridge_se=get(extra,:bridge_se,report.bridge_se),
      log_evidence_laplace=get(extra,:laplace,NaN))
end

function _evidence_summary(result, lz; nested = nothing)
    if result isa Tuple
        normalized = _tuple_tempered_result(result)
        normalized === nothing || (result = normalized)
    end
    result === nothing && return nothing
    prop(f) = hasproperty(result, f) ? getproperty(result, f) : nothing
    ev = Dict{String, Any}()
    (nested === nothing || !isfinite(nested[1])) ||
        (ev["nested"] = Dict("log_z" => Float64(nested[1]), "se" => Float64(nested[2])))
    b = prop(:log_evidence_bridge)
    bridge_ok = b isa Real && isfinite(b)
    bridge_ok && (ev["bridge"] = Float64(b))
    l = prop(:log_evidence_laplace)
    if l isa Real && isfinite(l)
        ev["mode_laplace"] = Float64(l)
        chk = Dict{String, Any}("note" => _LAPLACE_LABEL)
        bridge_ok && (chk["minus_bridge"] = Float64(l - b))
        ev["mode_laplace_check"] = chk
    end
    rep = nothing
    for rf in (:evidence, :evidence_report)
        r = prop(rf)
        (r !== nothing && hasproperty(r, :ti_plus)) && (rep = r; break)
    end
    if rep !== nothing
        ok, why = _result_tempered_quotable(result)
        _tempered_fields!(ev,rep; ok,why)
        bse = prop(:log_evidence_bridge_se)
        bse isa Real || (bse = hasproperty(rep,:bridge_se) ? rep.bridge_se : NaN)
        ev["bridge_se"] = Float64(bse)
        _ss_bridge_comparison!(ev)
    end
    isempty(ev) && return nothing
    # Name the headline by matching the reported value, so a reader knows which
    # estimator `log_z` came from without re-deriving the selection logic.
    which = lz isa Real && isfinite(lz) ? "tempered" : "none"
    if which != "none"
        for k in _EVIDENCE_REPORT_ORDER
            v = get(ev, k, nothing)
            val = v isa AbstractDict ? get(v, "log_z", NaN) : v
            (val isa Real && isfinite(val) && val ≈ lz) && (which = k; break)
        end
    end
    ev["reported"] = which
    return ev
end

"""
    sampler_diagnostics(engine, raw, chains) -> Dict

Everything this engine actually reports about its own run.
"""
function sampler_diagnostics(engine::AbstractString, raw, chains)
    d = Dict{String, Any}("engine" => String(engine))

    # Tuple returns carry their diagnostics positionally, and `_normalize`
    # dropped every one of them.
    if raw isa Tuple
        slots = get(_TUPLE_SLOTS, String(engine), ())
        for (i, name) in enumerate(slots)
            idx = i + 1
            idx <= length(raw) || break
            name === :_strategy && continue          # proposal state, not a diagnostic
            v = raw[idx]
            if name === :evidence && !(v isa Real)
                if hasproperty(v, :ti)
                    # pt_hmc's next slot says whether its tempered stack is
                    # quotable, and carries bridge and mode-Laplace.
                    info = idx + 1 <= length(raw) ? raw[idx + 1] : nothing
                    ok, why = info !== nothing && hasproperty(info, :tempered_ok) ?
                              (info.tempered_ok, info.tempered_why) :
                              (false, "the run does not record its ladder and swap rates")
                    d["evidence"] = _tempered_fields!(Dict{String,Any}(),v;
                                                        error_key="sigma",ok,why)
                    if info !== nothing && hasproperty(info,:bridge)
                        e = d["evidence"]
                        e["bridge"] = info.bridge
                        e["bridge_se"] = hasproperty(info,:bridge_se) ? info.bridge_se : v.bridge_se
                        _ss_bridge_comparison!(e)
                    end
                    if info !== nothing && hasproperty(info, :bridge) && isfinite(info.bridge)
                        d["log_evidence_bridge"] = info.bridge
                    end
                    if info !== nothing && hasproperty(info, :laplace) && isfinite(info.laplace)
                        d["log_evidence_laplace"] = info.laplace
                        d["log_evidence_laplace_check"] = Dict{String, Any}("note" => _LAPLACE_LABEL)
                    end
                end
            elseif v isa Real
                d[String(name)] = v
            end
        end
    end

    if raw isa Tuple && !haskey(d,"evidence")
        r = _tuple_tempered_result(raw)
        if r !== nothing
            ok,why = _result_tempered_quotable(r)
            d["evidence"] = _tempered_fields!(Dict{String,Any}(),r.evidence;
                                               error_key="sigma",ok,why)
        end
    end

    for f in _DIAG_FIELDS
        if raw !== nothing && hasproperty(raw, f)
            v = getproperty(raw, f)
            v === nothing && continue
            d[String(f)] = v
            # labelled wherever summary.json carries it, in a key of its own
            f === :log_evidence_laplace && v isa Real &&
                (d["log_evidence_laplace_check"] = Dict{String, Any}("note" => _LAPLACE_LABEL))
        end
    end

    # The four tempered evidence estimators, where the engine returns the
    # report rather than just its chosen headline: only when the ladder can
    # carry them (`_result_tempered_quotable`), and otherwise why not.
    for rf in (:evidence, :evidence_report)
        if raw !== nothing && hasproperty(raw, rf)
            rep = getproperty(raw, rf)
            ok, why = _result_tempered_quotable(raw)
            ev = Dict{String, Any}()
            hasproperty(rep,:ti_plus) && _tempered_fields!(ev,rep; error_key="sigma",ok,why)
            if hasproperty(raw,:log_evidence_bridge)
                ev["bridge"] = raw.log_evidence_bridge
                ev["bridge_se"] = hasproperty(rep,:bridge_se) ? rep.bridge_se : NaN
                _ss_bridge_comparison!(ev)
            end
            isempty(ev) || (d["evidence"] = ev)
            break
        end
    end

    # nuts hangs its diagnostics off chains.info rather than a struct field,
    # and the `ensemble` engine its drift check.
    if chains !== nothing
        try
            info = chains.info
            for k in (:n_divergent, :step_size, :mean_tree_depth,
                      :max_tree_depth, :mean_accept, :drift)
                haskey(info, k) && (d[String(k)] = getproperty(info, k))
            end
        catch
        end
    end

    # Swap acceptance is the number that decides whether a tempered run can be
    # trusted: the ladder fails SILENTLY, and a cold chain stuck in one mode is
    # beautifully converged to that mode. Surface the minimum so no caller has
    # to know to take it.
    if haskey(d, "acceptance_swap")
        a = collect(Float64, d["acceptance_swap"])
        isempty(a) || (d["min_swap"] = minimum(a))
    end
    if haskey(d, "acceptance_within")
        a = collect(Float64, d["acceptance_within"])
        isempty(a) || (d["cold_acceptance"] = a[1])   # the beta = 1 rung
    end

    if String(engine) in _RESAMPLED_ENGINES
        d["convergence_note"] = "draws are resampled/i.i.d., not a Markov " *
            "trajectory: R-hat and autocorrelation ESS are not reported"
    else
        c = chain_convergence(chains)
        c === nothing || (d["convergence"] = c)
    end
    return d
end
