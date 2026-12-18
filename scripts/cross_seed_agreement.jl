#!/usr/bin/env julia
using Nereus, JSON3
if isempty(ARGS)
    println(stderr,"Usage: julia --project=. scripts/cross_seed_agreement.jl RUN_OR_SUMMARY [RUN_OR_SUMMARY ...]")
    exit(2)
end
report = length(ARGS)==1 ? discrete_state_health(only(ARGS)) : cross_seed_agreement(ARGS)
JSON3.pretty(stdout,report)
println()
exit(get(report,"pass",get(report,"status","")=="ok") ? 0 : 1)
