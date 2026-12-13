## Critical

None.

## High

- **Introduced in `644e5d2` — a zero-weight branch can silently disable an independent exit.** At `src/classify.jl:719`, a source–destination match marks a reaction as zero even when its tag differs from the branch tag. For example, if a disabled branch contains `I → R` and a separate `I → R` recovery has positive rate γ, `src/classify.jl:720` replaces the recovery propensity with zero and `src/classify.jl:728` prunes it under the default empty `keep_params`. The solver loses the γ recovery clock. **Minimal fix:** Resolve branch members to individual reaction indices before pruning. Match tags first and use a unique endpoint match only for unresolved metadata.
- **Remaining — the reproduction-number rate check accepts arbitrarily large relative errors for slow exits.** At `ext/SellkeReproductiveNumbersExt.jl:67`, a Catalyst recovery rate of `1e-10` passes validation against an attached exponential dwell with rate `1e-12` because their absolute difference is below `1e-9`. For a single infectious compartment with constant per-capita transmission, this makes the delegated R₀ at `ext/SellkeReproductiveNumbersExt.jl:127` **100 times too small**. The branch check at `ext/SellkeReproductiveNumbersExt.jl:88` uses the same tolerance. **Minimal fix:** Use relative tolerance with `atol = 0` for positive expected rates and require exact zero for zero expected rates.

## Medium

- **The new zero-weight branch guard misses branches with a surviving external exit.** At `ext/SellkeReproductiveNumbersExt.jl:42`, validation skips `:markov` before checking branch metadata. An all-zero branch with a separate exponential exit to a different destination takes precisely that path at `src/distributions.jl:1662`. The DSL branch rates in `prob.system` still have the form `wᵢ / Σ(wⱼ E[Dⱼ])` at `src/dsl.jl:1225`, so two independent weights set to zero leave an undefined surrogate that the extension passes downstream. **Minimal fix:** Check the underlying branch surrogate rates at the problem parameters before dispatching on compiled exit policy. Reject undefined rates regardless of surviving external exits.

## Low

None.

## Performance

None.