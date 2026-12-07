# Bitwise parallel-tempering reference

`ptmem_49adbe7.sha256` was generated from `git archive 49adbe7`, using only
the fixture scripts from this change. Both `JULIA_NUM_THREADS=1` and `4`
produced the same 33 SHA-256 digests in `nereus-skyplot-ci`, image
`sha256:346d8c92a4c9a15a9ba52327bb4338dd3f518c5c9f0f47d83f40d1d961a62235`
(Julia 1.13.3, Linux aarch64).

Each digest hashes the raw Float64 bit patterns in column-major order. For
each thinning factor (1, then 3), the entries are:

1. Fixed emcee: cold chain including lp, full evidence report (all estimates,
   errors and halves), headline/Laplace/bridge values, betas, swap rates, SMD.
2. Trans-dimensional emcee: cold chain including indicators/lp, full evidence
   report, headline, betas, swap rates, SMD.
3. Whitening: cold chain including lp, full evidence report, headline.

The final three entries are HMC's cold chain including lp, full evidence
report, and headline, using a fixed ladder reaching beta zero.

Generate against the archived source (mounted at `/work`):

```julia
include("test/fixtures/ptmem_fixture.jl")
write("test/fixtures/ptmem_49adbe7.sha256", join(ptmem_fixture(), "\n") * "\n")
```

The bit-pattern test runs only on this Julia/platform combination. Evidence
block equivalence, bounded storage, checkpoint rollback/migration and sampler
resume tests run on other supported Julia platforms as well.
