using Nereus, Random, Distributions, LinearAlgebra, Serialization, Logging
include("posterior_noise_kxn.jl")
BLAS.set_num_threads(1)
r=with_logger(NullLogger()) do
    _nsp_kxn_sample()
end
serialize(ARGS[1],(Array(r.chains),r.noise_swaps,collect(r.transdim_moves),r.planet_birth_proposed,r.planet_death_proposed))
