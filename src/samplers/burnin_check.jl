# Up-front check of `n_burnin` against `n_steps` for the samplers that take both.
# Without it a run whose burn-in swallows every step records nothing and dies
# much later, in the summary, with an empty-data error from `quantile`.

"""
    _check_burnin(sampler, n_steps, n_burnin; thin = 1, saved = false, checkpoint = nothing)

Throw an `ArgumentError` when `n_burnin` leaves no step to record and the run
has no checkpoint. A checkpointed run that stops inside its burn-in is a
deliberate partial run, resumed later with more steps, so it is let through. For the
parallel-tempered ensembles `n_steps` counts the burn-in, and recording takes
every `thin`-th step after it, so the run needs `n_steps - n_burnin >= thin`.
`saved = true` is `sample_ensemble`, whose `n_burnin` counts saved (thinned)
draws, so `n_steps` is first divided by `thin`. Valid inputs are not touched.
"""
function _check_burnin(sampler::AbstractString, n_steps::Integer, n_burnin::Integer;
                       thin::Integer = 1, saved::Bool = false, checkpoint = nothing)
    checkpoint === nothing || return nothing   # a partial run, resumed later
    thin >= 1 || return nothing      # the sampler's own thinning check reports it
    if saved
        n_saved = n_steps ÷ thin
        n_burnin < n_saved || throw(ArgumentError(
            "$sampler: n_burnin = $n_burnin is not below n_steps ÷ thinning = " *
            "$n_saved (n_steps = $n_steps, thinning = $thin), so no draw would be " *
            "recorded; raise n_steps or lower n_burnin"))
    else
        n_steps - n_burnin >= thin || throw(ArgumentError(
            "$sampler: n_burnin = $n_burnin is not below n_steps = $n_steps" *
            (thin > 1 ? " by at least thin = $thin" : "") *
            ", so no step would be recorded; raise n_steps or lower n_burnin"))
    end
    return nothing
end
