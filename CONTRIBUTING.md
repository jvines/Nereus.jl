# Working on Nereus.jl

## Branches

- `develop` is where work lands. Branch off it, open a pull request into it.
- `main` is what releases are cut from. `develop` → `main` is the maintainer's
  call alone; nothing else merges into `main`.
- Branch names carry the Plane card: `feature/<CARD>-<slug>` or
  `fix/<CARD>-<slug>`. Work in a separate worktree, not in a checkout another
  session is using -- several sessions share this repository.

## CI

Pull requests into `develop` run the fast test tier; pull requests into
`main` and manual workflow dispatches run the full suite. Forgejo Actions
(`.forgejo/workflows/ci.yml`) tests Linux arm64 and amd64 in parallel, inside
`ci/Dockerfile` (Julia 1.13.3, matching `Manifest.toml`), as five parallel
shards (`ci/run_tests.sh`). Both architectures must pass: chaotic samplers can
produce different fixed-seed chains on them. The first run after a Manifest
change also precompiles the dependency stack.

Manual runs use each matrix entry's dedicated runner. Pull requests can use
its runner pool. Image builds, precompilation and tests each require at least
50 GiB free. Per-run/per-matrix logs persist outside the temporary checkout,
including commit, host and architecture metadata plus image-build,
precompile and suite output. Failed commands retain their exit status.
Precompilation and the full test container share one depot lock, preventing
concurrent cache writes and overlapping suites on the same CI host.

Run the whole suite locally in one process, or as the CI shards:

    julia --project=. --threads=8 test/runtests.jl
    ci/run_tests.sh 5 3 6

`ci/run_tests.sh` runs under macOS's bash 3.2 as well as the image's bash 5.
A change to it is checked with `ci/test_run_tests.sh` (seconds, no Julia) run
under both: `/bin/bash ci/test_run_tests.sh` on a Mac, plain in the image.

`test/shards.jl` lists every test file as a unit with its measured cost, and
decides which shard runs it. **A new test file goes in that list** (a file
missing from it is an error). A file must bring its own `using` lines: in a
shard it may run in a process where no earlier file loaded anything. Sharded
runs print `unit time:` per file; keep the `seconds` roughly in line with them.

A new push to the pull request cancels the run in flight. To re-run a branch by
hand, dispatch the workflow from the Actions tab.

## Tests that pin recorded values

Some tests compare likelihoods against recorded values, to 1e-13 relative
(`PIN_RTOL` in test/astrometry/test_iad_multi_instrument.jl) -- not with
`===`: the same code differs by an ulp between macOS/aarch64 and the
Linux/x86_64 CI runner, and reordered arithmetic moves the last bits too. When
a change legitimately moves a value past that -- a constant, a convention --
re-pin it with a comment saying what moved it and how that was checked (for
example: putting the old constant back reproduces the old value). A pin that
moves without such a reason is a bug. Comparisons between two code paths in
the SAME process can and should stay exact.
