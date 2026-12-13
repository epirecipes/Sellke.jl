# Sellke.jl Round 5 Convergence Review — Combined Triangulated Audit (`0d0cc96`)

**Reviewed Commit:** `0d0cc96` (post–Round 4 hardening, `31,867 / 31,867` tests, `14 / 14` vignettes)
**Audit Sources:**
- **Gemini 4 Carbon** ([code-review-v5-gemini4-carbon.md](code-review-v5-gemini4-carbon.md)): `0 Critical`, `3 High`, `4 Medium`, `2 Low`, `4 Performance`
- **Codex CLI (GPT-6.2 Astra)** ([code-review-v5-codex-gpt62astra.md](code-review-v5-codex-gpt62astra.md)): `0 Critical`, `3 High`, `3 Medium`, `1 Low`, `1 Performance`
- **Claude Code CLI (Opus 5.5)** ([code-review-v5-claude-opus55.md](code-review-v5-claude-opus55.md)): `0 Critical`, `0 High`, `0 Medium`, `0 Low`, `0 Performance`
- **Property-Based Fuzz & `--threads=4` Stress Suite (`stress_fuzz_v5.jl`)**: `571 / 573` PASS, isolating 2 real bugs (`_gamma_logq_ad` midpoint jump at `a = 400.0, z = 1600.0` and `_quantize_dwell_to_grid` `Int64` overflow).

Every finding below was verified directly against source lines at `0d0cc96` (**0 false positives, 0 Critical**).

---

## Critical (0)

None across all three reviewers and the randomized stress/fuzz suite.

---

## High (6)

1. **`R5-H1` *(Gemini H1)* — `_CompiledHazards` not callable in generic Dual `_CalTimeRHS`/`_CHVRHS` + missing `Vector{Any}` kernel branch**
   - `src/solvers/individual.jl:69-72`, `src/solvers/hybrid.jl:1369-1430, 1550-1617`
   - Stiff `OrdinaryDiffEq` solvers using `ForwardDiff.Dual` (`Rodas5P()`, etc.) call `f.driven_h_eval(...)` directly on `_CompiledHazards`, throwing `MethodError`; models with `> 8` `@infectivity` kernels (`Vector{Any}`) also skip kernel evaluation in generic Dual paths.
   - **Fix:** Add `@inline (ch::_CompiledHazards)(out, u, t) = ch.eval!(out, u, t)`, call `.eval!` consistently, and add `elseif kt isa Vector{Any}` to both generic RHS methods.

2. **`R5-H2` *(Gemini H2)* — Multi-strain `Households` `:probability` `Inf * 0.0 = NaN` donor weights**
   - `src/solvers/discrete.jl:2597-2598`
   - When `p_l == 1.0` (`l_rate == Inf`) and `step_I_hh_c[ci, h] == 0.0` (or symmetrically `p_g == 1.0` and `step_I_tot_c[ci] == 0.0`), `Inf * 0.0 == NaN` zeroes out all strain weights and falls back to `inf_comps[1]`.
   - **Fix:** Check `step_I_* > 0.0` before multiplying by `g_rate` / `l_rate`.

3. **`R5-H3` *(Gemini H3)* — `β = 0 -> positive` intervention attributes secondary infections as external imports (`infector = 0`) in `TransmissionTree`**
   - `src/solvers/individual.jl:787-791`
   - `_analyze_donor_linearity` substitutes `β = 0.0`, producing `0.0` with no species variables, permanently marking `rx_donor_sp[r_idx] = 0`.
   - **Fix:** Fall back to `sc.per_capita_hazards[r_idx]` when `_is_symbolically_zero(h_sub)`.

4. **`R5-H4` *(Codex H1)* — `_extract_unit_beta_scale` inspects only `r1.active_reactions`, missing routes vanishing at `β ∈ {1, 2, 3}`**
   - `src/solvers/final_size.jl:455`
   - A reaction with rate `((β - 1)*(β - 2)*(β - 3))^2` is pruned at all three probes (`β = 1, 2, 3`) and escapes both the symbolic check and matrix checks.
   - **Fix:** Iterate all structural reactions `1:length(adapted.reactions)` after substituting `other_pdict`, skipping only expressions identically zero with `β` still symbolic.

5. **`R5-H5` *(Codex H2)* — `SellkeReproductiveNumbersExt` skips Catalyst rate validation for multi-exit all-`Exponential` competing risks**
   - `ext/SellkeReproductiveNumbersExt.jl:50`
   - `if length(spec.dists) == 1` misses mismatched `with_sellke` `Exponential` dwells when `length(spec.dists) > 1`.
   - **Fix:** Validate `inv(mean(spec.dists[k])) ≈ cat_rate` for every `k in eachindex(spec.dists)` on accepted `:competing` specs.

6. **`R5-H6` *(Codex H3)* — Discrete competing-risk `carry_autonomous` conditions losers on rounded step time instead of latent winning time**
   - `src/solvers/hybrid.jl:3039`, `src/solvers/individual.jl` (`_AutoEvent`), `src/solvers/discrete.jl`
   - Storing only the quantized discrete event time forces competing-risk carry to de-quantize the winner marginally and condition losing clocks on the rounded step boundary.
   - **Fix:** Add `raw_time::Float64` to `isbits` `_AutoEvent` (storing unquantized `t_enter + τ_raw` in `SellkeDiscrete` and `time` in continuous solvers) and use `τ_old_raw = max(a, ev.raw_time - t_birth)` for both winner transport and loser conditioning in `_carry_event_heap`.

---

## Medium (7)

1. **`R5-M1` *(Fuzz Test 3)* — `_gamma_logq_ad` 64-point midpoint rule truncation jump at `a = 400.0, z = 1600.0`**
   - `src/diagnostics.jl:419-429`
   - The `O(1/n^2)` midpoint rule on `s ∈ [0, 1]` introduces a `~1e-5` primal discontinuity across `a = 400.0` in the `q0 <= 1e-250` right tail (`0.84%` `∂/∂a` error).
   - **Fix:** Replace with 24-point Gauss–Laguerre quadrature (machine precision `< 1e-15` across the entire `q0 <= 1e-250` regime, natively smooth in any Dual type `T`).

2. **`R5-M2` *(Codex M2)* — `_gamma_logq_ad` (`a > 400, q0 > 1e-250`) returns first-order affine linearization (zero curvature for nested AD Hessians)**
   - `src/diagnostics.jl:414`
   - Nested Dual numbers see `∂²/∂a² = 0`, `∂²/∂a∂z = 0`, `∂²/∂z² = 0`.
   - **Fix:** Detect nested duals and include the exact O(1) second-order terms (`f_zz = f_z * ((a-1)/z - 1 - f_z)`, `f_az = f_z * (log(z) - digamma(a) - f_a)`, and 5-point Richardson `f_aa` using `gamma_inc`).

3. **`R5-M3` *(Codex M3 + Fuzz Test 4)* — `ceil(Int, ...)` / `round(Int, ...)` `InexactError` on small rates / large dwells in `SellkeDiscrete`**
   - `src/solvers/discrete.jl:155, 157, 183, 226, 247` & `src/solvers/hybrid.jl:2975, 2979, 2985`
   - Throws `InexactError: Int64(...)` whenever `dwell / dt > typemax(Int)` (e.g., `p = 1e-20` or parameter dropping to `0.0`).
   - **Fix:** Keep step counts in `Float64` (`max(1.0, ceil(...))` / `max(1.0, round(...))`).

4. **`R5-M4` *(Codex M1 + Gemini M4)* — Discrete `:markov` (`:exp_survival`) `carry_autonomous` and non-`:fresh` IC apply `dwell_rounding = :round` instead of `:ceil`**
   - `src/solvers/hybrid.jl:3002-3022` & `src/solvers/discrete.jl:307`
   - Breaks the exact geometric step law `p = 1 - exp(-γ*dt)` whenever `dwell_rounding == :round`.
   - **Fix:** Unconditionally use `:ceil` bins and `:ceil` rounding for `:markov` under `:exp_survival`.

5. **`R5-M5` *(Gemini M5)* — `_het_mean_scale_for_rx` scales non-infection reactions and `=>` self-exits by `[infectivity]` mean**
   - `src/convert.jl:963-1010`
   - **Fix:** Compute `is_inf_rx` once (false if `src === nothing` or `src in sc.autonomous` or non-infection) and scale by `inf_means[si]` only when `is_inf_rx && si != src`.

6. **`R5-M6` *(Gemini M6)* — Untagged `with_sellke` metadata bypasses three Pass-2 guards in `_classify_params_impl`**
   - `src/classify.jl:708-709, 932-947, 1153`
   - **Fix:** Match by `(src_sym, dst_sym)` pair in addition to `rx_tag`.

7. **`R5-M7` *(Gemini M7)* — Remaining unguarded `Symbolics` calls outside `_SYMBOLICS_LOCK`**
   - `src/solvers/discrete.jl:1655`, `src/solvers/individual.jl:787`, `src/problem.jl:348`, `src/diagnostics.jl:117`, `ext/SellkeReproductiveNumbersExt.jl:56, 75`, `src/convert.jl:_lower_to_markov_system`.
   - **Fix:** Serialize all 6 under `_SYMBOLICS_LOCK` (strictly maintaining `_SYMBOLICS_LOCK -> c.lock` lock order).

---

## Low (3)

1. **`R5-L1` *(Codex L1)* — Underflow fallback in `_carry_sample_branch_at_age` & `:composite` surviving-branch carry**
   - `src/solvers/hybrid.jl:2871, 3096`
   - **Fix:** Compute log-weights `log(branch_probs[k]) + logccdf(d, age)` and normalize via max-log shift.

2. **`R5-L2` *(Gemini L8)* — `loglikelihood_sellke_path` merges distinct `:role` driven groups sharing net stoichiometry**
   - `src/diagnostics.jl:999-1017`
   - **Fix:** Include the `:role` group key in `net_buckets` matching `_build_driven_exit_groups`.

3. **`R5-L3` *(Gemini L9)* — `SellkeReproductiveNumbersExt` skips all-zero-weight `@branch` (`policy === :absorbing`), allowing `0/0 = NaN`**
   - `ext/SellkeReproductiveNumbersExt.jl:42`
   - **Fix:** Reject compartments with a `BranchSpec` whose weights all evaluate to zero.

---

## Performance (5)

1. **`R5-P1` *(Codex Perf1)* — Quadratic `reaction_specs` scan inside L1.7 loop (`src/classify.jl:1160`)** -> use `_build_auto_spec_indices(adapted)` once outside the loop.
2. **`R5-P2` *(Gemini Perf1)* — Skip 4 unnecessary `gamma_inc` calls in `_gamma_logq_ad` (`src/diagnostics.jl:406-415`) when `a` has no dual derivative**.
3. **`R5-P3` *(Gemini Perf2)* — Use cached `_get_cached_discrete_prob_info` per intervention epoch (`src/solvers/discrete.jl:1655`)**.
4. **`R5-P4` *(Gemini Perf3)* — Check `c.obs_evals` cache before running `Symbolics.substitute` on chained `@observables` (`src/problem.jl:344-366`)**.
5. **`R5-P5` *(Gemini Perf4)* — Cache `_analyze_donor_linearity` on `report.cache` keyed by `exit_grouping` (`src/solvers/individual.jl`, `src/solvers/discrete.jl`)**.
