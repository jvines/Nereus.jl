"""
    _draws_finalize_cube(samples, lp_samples, keep_idx, trim_rows, n_walkers; flat=false)

Copy the retained rows of the preallocated draw buffers directly into the
`(step, parameter including lp, walker)` array for MCMCChains. Allocate only
the output cube. Incomplete walker steps use one flat chain; `flat=true`
preserves the trans-dimensional sampler's single-chain layout.
"""
function _draws_finalize_cube(samples::Matrix{Float64}, lp_samples::Vector{Float64},
                              keep_idx::Int, trim_rows::Int, n_walkers::Int;
                              flat::Bool = false)
    0 <= trim_rows <= keep_idx <= min(size(samples, 1), length(lp_samples)) ||
        throw(ArgumentError("draw bounds must satisfy 0 ≤ trim_rows ≤ keep_idx ≤ buffer rows"))
    draws = @view samples[(trim_rows + 1):keep_idx, :]
    lp = @view lp_samples[(trim_rows + 1):keep_idx]
    n_kept, n_dim = size(draws)
    n_chains = !flat && n_kept > 0 && n_walkers > 0 && n_kept % n_walkers == 0 ?
               n_walkers : 1
    n_steps = n_kept ÷ n_chains
    cube = Array{Float64,3}(undef, n_steps, n_dim + 1, n_chains)
    @inbounds for w in 1:n_chains
        for d in 1:n_dim, s in 1:n_steps
            row = (s - 1) * n_chains + w
            cube[s, d, w] = draws[row, d]
        end
        for s in 1:n_steps
            row = (s - 1) * n_chains + w
            cube[s, n_dim + 1, w] = lp[row]
        end
    end
    return cube
end
