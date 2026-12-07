# Mardling–Aarseth prior implementation plan

Goal: implement the supplied per-draw hierarchical-triple specification on the existing feature worktree.

Architecture: a shared pair evaluator uses the model's period, true-mass, inclination and node accessors. The new stability mode calls it from both likelihood gates; derived system quantities and fit health reuse it. Existing stability modes retain their calculations and random draws.

- [x] Add `test/test_mardling_aarseth.jl`: physical reference cases, parametrization parity, active-slot masking, derived margins, health and short sampling runs. Establish missing-feature failures and legacy baseline values in Docker.
- [x] Implement pair physics in `src/stability_mardling_aarseth.jl`, gates in `src/likelihood.jl`, and validation/warning in `src/params_constructor.jl` and `src/runner.jl`. Keep AMD/Gladman calculations unchanged.
- [x] Report per-pair system-derived ratios, units and symbols in `src/science_tables.jl`, and pair minima/violations in runner fit health.
- [x] Guard MA ensemble and PT initialization against non-finite starting walkers; test valid and impossible starts, including high-inclusion trans-dimensional masks with no two-companion support. Refuse the RV-only stability API and Enzyme target for this mode.
- [x] Document configuration, formula, cumulative Jacobi masses, non-crossing requirement and missing-node fallback; add Unreleased changelog entry.
- [x] Run only the new test file and existing stability testsets and inspect the diff: 213 new assertions and 13 existing assertions passed (226 total), including the legacy bit-pattern checks. Short ensemble, PT and trans-dimensional fits saved no violating draws.
- [ ] Commit focused changes. Attempt blocked by sandbox: Git could not create the worktree `index.lock` (Operation not permitted). Changes remain uncommitted. No merge or push.

Validation command prefix: the exact `docker run --rm --label cl.jvines.owner=codex-mastab … nereus-skyplot-ci julia --project=. --startup-file=no` command supplied in the task. Check disk before each test container. Existing inline stability testsets are extracted by their testset boundaries to avoid running the full suite.
