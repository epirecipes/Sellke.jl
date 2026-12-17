# Combined Triangulated Adversarial Code Audit — Round 25 (`HEAD = 3042319`)

- **Commit audited:** `3042319` (`Fix all 53 confirmed bugs from Round 24 triangulated audit`)
- **Reviewers & rotated disjoint 3-slice partition (42 `src/` + `ext/` files + shared `3042319` diff):**
  - **Gemini 4 Carbon** (`lab/reviews/code-review-v25-gemini4-carbon.md`) — Slice A (16 files) + shared diff: 13 findings (11/16 files `CLEAN`, all 7 `ext/` files `CLEAN`).
  - **Claude Opus 5.5 (`--effort max`)** (`lab/reviews/code-review-v25-claude-opus55.md`) — Slice B (15 files) + shared diff: 15 findings (6/15 files `CLEAN`).
  - **Codex GPT-6.3 Astra (`high`, live Julia 1.13.4 + ForwardDiff 1.5.0)** (`lab/reviews/code-review-v25-codex-gpt63astra.md`) — Slice C (11 files) + shared diff: 69 live-verified findings.
- **Deduplicated Confirmed Total:** **84 unique confirmed findings** (**1 Critical**, **16 High**, **55 Medium**, **6 Low**, **6 Doc**). Zero false positives; all 8 multi-reviewer overlaps reconciled below.

---

## Cross-Reviewer Triangulation Summary

| Combined ID | Overlapping Reviewer IDs | Summary |
|---|---|---|
| `R25-C1` | `A-C1`, `B-H1`, `B-H2`, `B-H3`, `C-H1` | `_lr_me_add` / `_lr_me_sub_nonneg` / `_lr_me_gt` / `_lr_me_small_ratio` assume normalized inputs while 23+ callers pass `(x, 0)`; `network.jl:1676` resets dead `I_eff_tot` |
| `R25-H1` | `A-H1`, `B-L1`, `C-M2` | `_dm_me_exp_prod` throws `InexactError` for `h > 6.39e18` |
| `R25-H2` | `A-H2`, `C-H12` | `_solve_laplace_fixed_point` returns `0.0` on overflowing `h_bound` and hangs when `1.01 * h_bound` overflows `h_max`/`lo` |
| `R25-H5` | `A-H5`, `B-M2` | `network.jl` / `discrete.jl` overflow `Float64` in household `rk * ι`, global donor, and local hazard sums |
| `R25-H13` | `C-H9`, `C-M13`, `B-L3` | `diagnostics.jl` `_trunc_logZ_ad` Dual->Float64 conversion, `_logcdf_strict_ad` subtracting interior `pdf`, and truncated left-tail survival numerator cancellation |
| `R25-M1` | `A-M1`, `B-L2` | `ExponentialWaning(ω)(Inf)` returns `Inf` for tiny `ω` |
| `R25-M2` | `A-M2`, `C-M5` | `_exp_waning_span` drops `u0` and underflows half-product in subnormal branch |
| `R25-M6` | `A-L1`, `C-M1` | `qmc_ensemble` `_scaled_mean_se` overflows `2 * max_dh` before `* sqrt(...)` |

---

## Implementation Plan (Ordered Batches)

### Batch 1 — Core Mantissa-Exponent Helpers & Slice A/B Engines
1. **`R25-C1` (`A-C1`/`B-H1..H3`/`C-H1`) [Critical]**: Normalize inputs (and guard `isinf`/`isnan`) inside `_lr_me_norm`, `_lr_me_add`, `_lr_me_sub_nonneg`, `_lr_me_gt`, `_lr_me_small_ratio` in `src/lowrank_epn.jl:223-274`; reset `I_eff_tot_v/e` and `I_eff_tot_peak_v/e` at `src/solvers/network.jl:1676`.
2. **`R25-M11` (`B-M6`) [Medium]**: Key `build_epn(::MultiLayer)` `draw_exp` on `g_idx` (`src/lowrank_epn.jl:1195-1202`).
3. **`R25-H5` (`A-H5`/`B-M2`) [High]**: Replace raw `Float64` `rk * ι`, donor sums, and local hazard totals with mantissa-exponent / max-scaled arithmetic in `src/solvers/network.jl` and `src/solvers/discrete.jl`.
4. **`R25-H4` (`A-H4`) [High]**, **`R25-M9` (`B-M4`) [Medium]**, **`R25-M10` (`B-M5`) [Medium]**: Add `overflow_heaps`/`(Λ_val, Λ_exp)` support to `CHVInversion` and `ThinningInversion`; always apply bounded dynamic `pr_eff` in `_step_chv!` on time-varying/kernel/flow/threshold models so zero-hazard gaps never hit `h_floor * 1e14`; apply `u_eff_exp` scaling to Float64 `@flow` multipliers in `src/solvers/hybrid.jl`.
5. **`R25-M7` (`B-M1`) [Medium]**, **`R25-D2` (`B-D1`) [Doc]**: Guard `beta_interval` and `rao_blackwell_posterior` against embedded `@interventions` (`src/solvers/final_size.jl`); qualify "pathwise identical" docstrings (`final_size.jl`, `individual.jl`).
6. **`R25-M8` (`B-M3`) [Medium]**: Record final `(t, copy(u))` on `MaxIters` with `saveat` across `individual.jl`, `order_stat.jl`, `network.jl`, `discrete.jl`, `hybrid.jl` (and flush passed `saveat` points on hybrid `:failed`).
7. **`R25-H6` (`C-H2`) [High]**: Inflate `SpatialKernel` cell width by span rounding bound (`src/contact.jl:325-332`).
8. **`R25-L1` (`B-L4`) [Low]**, **`R25-D3` (`B-D2`) [Doc]**: Fix `sol[1:2]` integer-vector indexing (`src/problem.jl:537-548`); fix `TimeInstant` docstring (`src/interventions.jl:14-15`).
9. **Slice A (`waning.jl`, `discrete_methods.jl`, `deterministic.jl`, `convert.jl`)**:
   - `R25-H3` (`A-H3`), `R25-M1` (`A-M1`/`B-L2`), `R25-M2` (`A-M2`/`C-M5`), `R25-M3` (`A-M3`), `R25-M13` (`C-M4`) in `src/waning.jl`.
   - `R25-H1` (`A-H1`/`B-L1`/`C-M2`), `R25-M12` (`C-M3`) in `src/discrete_methods.jl`.
   - `R25-M6` (`A-L1`/`C-M1`) in `src/deterministic.jl`.
   - `R25-M4` (`A-M4`), `R25-M5` (`A-M5`), `R25-D1` (`A-D1`) in `src/convert.jl`.

### Batch 2 — Slice C (`distributions.jl`, `diagnostics.jl`, `laplace.jl`, `inference_ncp.jl`, `noise.jl`, `observations.jl`, `rare_events.jl`, `gradients.jl`, `sensitivity.jl`, `experimental.jl`, `oracles.jl`)
10. **`src/distributions.jl`**: `R25-H7` (`C-H3`), `R25-H8` (`C-H4`), `R25-H9` (`C-H5`), `R25-H10` (`C-H6`), `R25-H14` (`C-H10`), `R25-M15` (`C-M7`), `R25-M18` (`C-M10`), `R25-M23` (`C-M16`), `R25-M24` (`C-M17`), `R25-M25` (`C-M18`), `R25-M26` (`C-M19`), `R25-M27` (`C-M20`), `R25-M28` (`C-M21`), `R25-M29` (`C-M22`), `R25-M30` (`C-M23`).
11. **`src/diagnostics.jl`**: `R25-H13` (`C-H9`/`C-M13`/`B-L3`), `R25-H14` (`C-H10`), `R25-M22` (`C-M15`), `R25-M23` (`C-M16`), `R25-M26` (`C-M19`), `R25-D4` (`C-D1`).
12. **`src/laplace.jl`**: `R25-H2` (`A-H2`/`C-H12`), `R25-H15` (`C-H11`), `R25-H16` (`C-H13`), `R25-M16` (`C-M8`), `R25-M17` (`C-M9`), `R25-M18` (`C-M10`), `R25-M19` (`C-M11`), `R25-M20` (`C-M12`), `R25-M23` (`C-M16`), `R25-M42` (`C-M35`), `R25-M47` (`C-M40`), `R25-M48` (`C-M41`), `R25-M49` (`C-M42`), `R25-M50` (`C-M43`), `R25-M51` (`C-M44`), `R25-M52` (`C-M45`), `R25-L6` (`C-L5`).
13. **`src/inference_ncp.jl`**: `R25-H11` (`C-H7`), `R25-H12` (`C-H8`), `R25-M21` (`C-M14`), `R25-M55` (`C-M48`), `R25-L2` (`C-L1`).
14. **`src/noise.jl`**: `R25-M24` (`C-M17`), `R25-M53` (`C-M46`), `R25-M54` (`C-M47`), `R25-L3` (`C-L2`), `R25-L4` (`C-L3`).
15. **`src/observations.jl`**: `R25-M32` (`C-M25`), `R25-M33` (`C-M26`), `R25-M34` (`C-M27`), `R25-M35` (`C-M28`).
16. **`src/rare_events.jl`**: `R25-H14` (`C-H10`), `R25-M14` (`C-M6`), `R25-M36` (`C-M29`), `R25-L5` (`C-L4`), `R25-D5` (`C-D2`).
17. **`src/gradients.jl` & `src/sensitivity.jl`**: `R25-M37` (`C-M30`), `R25-M38` (`C-M31`), `R25-M39` (`C-M32`), `R25-M40` (`C-M33`), `R25-M41` (`C-M34`), `R25-M42` (`C-M35`), `R25-M43` (`C-M36`).
18. **`src/experimental.jl` & `src/oracles.jl`**: `R25-M31` (`C-M24`), `R25-M44` (`C-M37`), `R25-M45` (`C-M38`), `R25-M46` (`C-M39`), `R25-D6` (`C-D3`).

---

## Tracked Non-Bug Performance / Cleanup Notes (Informational Only)
- `src/convert.jl:2322`: `_chain_binomial_step!` allocates `u_acc = Vector{Int128}(undef, n_sp)` per step.
- `src/discrete_methods.jl:450`: `dpR_dγ` is unused after switching to `_dm_me_exp_prod`.
- `src/solvers/hybrid.jl:704-732`: `_apply_init_state_pulses!` is dead code.
- `R25-C1` normalization also eliminates spurious full-rebuild overhead on totals `< 0.5` in `network.jl` and `discrete.jl`.
