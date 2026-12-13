# Round 6 Convergence Verification Audit — Sellke.jl (`644e5d2`) — Gemini 4 Carbon

All changes in `git show 644e5d2 -- src ext` and all lock/Symbolics/solver invariants across the codebase were verified against actual source code. **No Critical or High bugs or regressions were introduced by `644e5d2`, and no Critical or High correctness or concurrency bugs remain in `src/` or `ext/`.**

## Critical
None.

## High
None.

## Medium
1. **Drifted `non_inf_roles` definitions across solver, conversion, and likelihood (`src/solvers/individual.jl:152`, `src/convert.jl:968`, `src/diagnostics.jl:1065`)**:
   - Unify all three onto a single shared `const _NON_INFECTION_ROLES`.

## Low
1. **Unconditional pair-matching in zero-weight `@branch` pruning (`src/classify.jl:717-719`)**:
   - Gate the `(src, dst)` pair fallback strictly on `rtag === nothing`.
2. **Quantized `raw_time` in Markov→Markov `:probability` carry (`src/solvers/hybrid.jl:3049-3051`)**:
   - Pass unquantized `t_new_raw` to `_AutoEvent(...)`.
3. **Partial-zero mixed-donor reaction in `_analyze_donor_linearity` (`src/solvers/individual.jl:797-798`)**:
   - Noted edge case for mixed-donor reactions with one zero parameter.
4. **Exported `compile_autonomous_exits` lacks direct `_SYMBOLICS_LOCK` (`src/distributions.jl:1461`)**:
   - Wrap `compile_autonomous_exits` directly in `Base.@lock _SYMBOLICS_LOCK`.
5. **Minor guard / tail-stability nits**:
   - `ext/SellkeReproductiveNumbersExt.jl`: reject structured `prob.contact` (`!(prob.contact isa Sellke.WellMixed)`).
   - `src/distributions.jl:1151,1160` (`_sample_given_age`): compute branch survival weights in log-space.

## Performance
None.
