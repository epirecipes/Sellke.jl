# Round 31 Correctness Audit Report — Slice A + Shared Diff `55ce46f` (`HEAD = 55ce46f`)

**Total Confirmed Bugs:** **9** (`0` Critical / `6` High / `1` Medium / `2` Low)
- **Slice A (16 files):** **13 CLEAN**, 3 with findings (`A-M1`, `A-L1`, `A-L2`).
- **Shared Diff `55ce46f` (`src/` + `ext/`):** **6 High** + **1 Low** + **1 Missed-Sibling Medium** (`A-H1`..`A-H6`, `A-M1`, `A-L2`).

---

## 1. Summary Table & Per-File Status (All 16 Slice A Files)

| # | Slice A File | Status | Findings |
|---|---|---|---|
| 1 | `src/Sellke.jl` | **CLEAN** | — |
| 2 | `src/adapter.jl` | Finding (1M) | `A-M1` (missed sibling of `55ce46f` `src/problem.jl` `_SYMBOLICS_LOCK` fix) |
| 3 | `src/contact.jl` | **CLEAN** | — |
| 4 | `src/convert.jl` | **CLEAN** | — |
| 5 | `src/deterministic.jl` | **CLEAN** | — |
| 6 | `src/discrete_methods.jl` | Finding (1L) | `A-L1` (`55ce46f` hunk OK; pre-existing `Int64` overflow in `build_discrete_sir_oracle`) |
| 7 | `src/lowrank_epn.jl` | **CLEAN** | — |
| 8 | `src/volterra_limits.jl` | **CLEAN** | — (`55ce46f` hunk OK) |
| 9 | `src/waning.jl` | Finding (1L) | `A-L2` (`55ce46f` `win_cap = min(1e150, ...)` incomplete for `w_scale > 1e150`) |
| 10 | `ext/SellkeGraphsExt.jl` | **CLEAN** | — |
| 11 | `ext/SellkeJumpProcessesExt.jl` | **CLEAN** | — |
| 12 | `ext/SellkeOrdinaryDiffEqExt.jl` | **CLEAN** | — |
| 13 | `ext/SellkePDMPExt.jl` | **CLEAN** | — |
| 14 | `ext/SellkePhylodynamicsExt.jl` | **CLEAN** | — |
| 15 | `ext/SellkeQuadGKExt.jl` | **CLEAN** | — |
| 16 | `ext/SellkeReproductiveNumbersExt.jl` | **CLEAN** | — (`55ce46f` hunk OK) |

---

## 2. `55ce46f` Diff Hunk Checklist (All 17 Changed `src/` + `ext/` Files)

| File in `55ce46f` | Verdict | Notes |
|---|---|---|
| `ext/SellkeReproductiveNumbersExt.jl` | **OK** | Properly rejects `@susceptibility` waning kernels. |
| `src/classify.jl` | **OK** | `_dist_support_lo`/`_dist_support_hi` properly filter zero-weight `MixtureModel` components and `Truncated` bounds. |
| `src/diagnostics.jl` | **`A-H2`** | `_logsurv_ad` `zp == 0.0` branch returns `-exp(log_P)` instead of `_log1mexp_ad(log_P)` (wrong when `k` is small). Other hunks OK. |
| `src/discrete_methods.jl` | **OK** | `last_k` fallback guarantees `k_star` has positive weight (`sk >= 1` / `ik >= 1`). (Pre-existing `A-L1` elsewhere in file.) |
| `src/distributions.jl` | **`A-H1`** | New `_safe_div_ad(a, b)` overflows `b`'s partial to `Inf` for subnormal `b` (`sh > 1020`) and forms `0.0 * Inf = NaN` whenever `ap == 0.0`. Other hunks OK. |
| `src/gradients.jl` | **`A-H6`** | `hybrid_saltation_sensitivity` retains `isfinite(rate0) && rate0 > 0.0` guard and `u == 0.0 ? 0.0 : ...`, yielding false `crossed = true` at `t_star = 0.0` when `rate0 == 0.0` and `L < -745`. |
| `src/inference_ncp.jl` | **OK** | `_safe_mean_sd` handles subnormal spreads, `NaN`, `±Inf`, and huge opposite-sign values cleanly. |
| `src/laplace.jl` | **`A-H1`, `A-H2`, `A-H3`, `A-H4`, `A-H5`** | Multiple regressions/missed siblings: `_safe_div_ad` `0*Inf=NaN` (`A-H1`), `zp == 0.0` `exp(-exp(log_P))` (`A-H2`), `_scale_partials_safe` zeroing 2nd-order & `(H, θ)` Hessians (`A-H3`), `LogNormal` raw `/` & `(+Inf)+(-Inf)=NaN` (`A-H4`), `remaining_susceptibility_var` missed `zp > 50` & `αp == 2` overflow `0*Inf=NaN` (`A-H5`). `dwell_laplace` & `diagnose_frailty_vs_multihit` hunks OK. |
| `src/observations.jl` | **OK** | `has_inf_lμ` exact chain-rule branch avoids `(+Inf)+(-Inf)` cancellation cleanly. |
| `src/problem.jl` | **OK** | Hunk OK; missed sibling in `src/adapter.jl` (`A-M1`). |
| `src/solvers/discrete.jl` | **OK** | `_safe_q_threshold`, `q_unf_i`, `skipped_ov` / `skipped_ov_hh` restore, and `nextfloat(A_glob)` anti-hang logic are sound. |
| `src/solvers/final_size.jl` | **OK** | `u_cont` rescaling and `p_atom_hi` inclusive survival in `cdf_lo_left > 0.5` branch are sound. |
| `src/solvers/individual.jl` | **OK** | `Base.isless` prioritizes zero-dwell ties (`time <= enter_time`) ahead of positive-dwell ties. |
| `src/solvers/network.jl` | **OK** | `_NetAutoEvent` 8/9/10-arg constructors, `Base.isless`, and `_safe_q_threshold` routing are sound. |
| `src/solvers/order_stat.jl` | **OK** | `auto_zero_dwell` and `drv_wins` match `individual.jl` parity. |
| `src/volterra_limits.jl` | **OK** | `h_tot_step` accurately uses per-capita driven hazard `h_base * h` for Binomial step variance damping. |
| `src/waning.jl` | **`A-L2`** | `win_cap = min(1e150, ...)` truncates below `w_scale` when `ω < 1e-150`, causing root-bracketing failure. |

---

## 3. Detailed Findings

### `A-H1` [High | Regression in `55ce46f`] — `_safe_div_ad` produces `NaN` partial for subnormal denominator `b` whenever numerator primal `ap == 0.0`
- **File & Lines:** `src/distributions.jl:295-315` (and callers `src/distributions.jl:323` `_log_ratio_near`, `src/laplace.jl:572, 699, 709, 736, 1059, 1552`)
- **Concrete Trigger 1:** `survival_laplace_deriv(MultiHitThreshold(Exponential(ForwardDiff.Dual(1e-320, 1.0))), 0.0)` (also `Gamma(1.0, Dual(1e-320, 1.0))` and `Weibull(1.0, Dual(1e-320, 1.0))` at `H = 0.0`)
- **Concrete Trigger 2:** `survival_laplace(MultiHitThreshold(Weibull(2.0, ForwardDiff.Dual(1e-320, 1.0))), 1e-320)` (also `effective_hazard` and `remaining_susceptibility_var` at the same inputs)
- **Minimal Surgical Fix (`src/distributions.jl:300-315`):** Handle `ap == 0.0` by dividing scaled `a` by scalar `Float64` scaled `bp` (`(bp * s1) * s2`) so overflowed subnormal `b` partials never form `0.0 * Inf = NaN`.

### `A-H2` [High | Regression in `55ce46f`] — Gamma/Erlang `zp == 0.0` branch uses small-`P` approximations `-exp(log_P)` and `exp(-exp(log_P))` even when `P` is near `1` (small shape `α`)
- **File & Lines:** `src/diagnostics.jl:1421-1430` (`_logccdf_ad`) and `src/laplace.jl:545-555` (`survival_laplace(MultiHitThreshold, H)`)
- **Concrete Trigger:** `d = Gamma(1e-4, 1e200)`, `H = ForwardDiff.Dual(1e-200, 1.0)`
- **Minimal Surgical Fix:** Replace `-exp(log_P)` with `_log1mexp_ad(log_P)` in `src/diagnostics.jl:1429` and `exp(-exp(log_P))` with `-expm1(log_P)` in `src/laplace.jl:554`.

### `A-H3` [High | Regression in `55ce46f`] — `_scale_partials_safe` at `H = 0.0` silently zeroes out 2nd-order `∂²/∂H²` and mixed `∂²/(∂H ∂θ)` ForwardDiff Hessians for normal finite `θ`
- **File & Lines:** `src/laplace.jl:534-535, 564-565, 710-711, 737-738, 1046, 1070, 1541, 1571`
- **Minimal Surgical Fix:** Only invoke `_scale_partials_safe(..., ±Inf)` when primal slope overflows to `Inf`; when finite, evaluate the exact AD expression in `(HT, θT)`.

### `A-H4` [High | Regression in `55ce46f`] — New `MultiHitThreshold(LogNormal)` AD branches form `0/0 = NaN` (tiny `σ`) and `(+Inf)+(-Inf) = NaN` (subnormal `H`)
- **File & Lines:** `src/laplace.jl:583` (`survival_laplace`) and `src/laplace.jl:756-758` (`survival_laplace_deriv`)
- **Minimal Surgical Fix:** Use `_safe_div_ad` on lines 583 and 757; return `zero(T)` when primal `lp_p < -750.0` on line 758.

### `A-H5` [High | Missed Sibling in `55ce46f`] — `remaining_susceptibility_var` still forms `0 * Inf = NaN` in `Gamma` `zp > 50` branch and `Weibull(2)` / `Gamma(2)` `H = 0` tiny-`θ` branches
- **File & Lines:** `src/laplace.jl:1648, 1540, 1546, 1569-1570`

### `A-H6` [High | Incomplete Fix in `55ce46f`] — `hybrid_saltation_sensitivity` reports false crossing at `t_star = 0.0` when `rate0` underflows/overflows and `L < -745`
- **File & Lines:** `src/gradients.jl:197, 220, 270`

### `A-M1` [Medium | Missed Sibling of `55ce46f` (`R30-M12`)] — `_symmap_to_varmap`, `resolve_parameters`, and `resolve_u0` in `src/adapter.jl` lack `_SYMBOLICS_LOCK`
- **File & Lines:** `src/adapter.jl:453-480, 489-531, 595-628`

### `A-L1` [Low | Pre-existing in Slice A] — `build_discrete_sir_oracle` `max_states` guard overflows `Int64` to negative and hangs/OOMs
- **File & Lines:** `src/discrete_methods.jl:157-159`

### `A-L2` [Low | Incomplete Fix in `55ce46f` (Slice A)] — `waning_endemic_equilibrium` `win_cap = min(1e150, ...)` truncates below `w_scale` for `ω < 1e-150`
- **File & Lines:** `src/waning.jl:981`
