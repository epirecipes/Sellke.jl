# Round 31 Adversarial Correctness Audit — Slice C & Shared `55ce46f` Diff

**Commit audited:** `55ce46f` (`HEAD`) in `/Users/sdwfrost/Projects/sellke`
**Total confirmed bugs:** **10** (0 Critical, **4 High**, **4 Medium**, **2 Low**)
- **6** from `55ce46f` regressions / incomplete fixes / missed siblings (`C-H1`, `C-H2`, `C-H3`, `C-H4`, `C-M1`, `C-M3`)
- **4** pre-existing Slice C correctness bugs (`C-M2`, `C-M4`, `C-L1`, `C-L2`)

---

## 1. Slice C Per-File Status (All 11 Files)

| # | File | Status | Findings |
|---|---|---|---|
| 1 | `src/distributions.jl` | **FINDINGS** | `C-H1`, `C-H2` |
| 2 | `src/diagnostics.jl` | **FINDINGS** | `C-H2`, `C-M3` |
| 3 | `src/laplace.jl` | **FINDINGS** | `C-H3`, `C-M1` *(also hit downstream by `C-H1`)* |
| 4 | `src/observations.jl` | **FINDINGS** | `C-M2` |
| 5 | `src/oracles.jl` | **FINDINGS** | `C-M3` |
| 6 | `src/gradients.jl` | **FINDINGS** | `C-L1` |
| 7 | `src/inference_ncp.jl` | **CLEAN** | — |
| 8 | `src/rare_events.jl` | **FINDINGS** | `C-M4`, `C-L2` |
| 9 | `src/noise.jl` | **CLEAN** | — |
| 10 | `src/sensitivity.jl` | **CLEAN** | — |
| 11 | `src/experimental.jl` | **CLEAN** | — |

---

## 2. `55ce46f` Diff Hunk Checklist (All 17 Changed Files in `src/` and `ext/`)

| # | Changed File in `55ce46f` | Verdict | Notes / Finding IDs |
|---|---|---|---|
| 1 | `ext/SellkeReproductiveNumbersExt.jl` | `OK` | Guard against `@susceptibility` waning kernels verified. |
| 2 | `src/classify.jl` | **`C-H4`** | `_dist_support_lo`/`_dist_support_hi` miss `Censored` and over-approximate `Truncated` of discrete/mixture laws. |
| 3 | `src/diagnostics.jl` | **`C-H2`**, **`C-M3`** | Missed siblings: line 908 `_affine_discrete_eval_z` calls `_atom_prob_comp`; line 328 `loglikelihood_jump_path` lacks `_SYMBOLICS_LOCK`. |
| 4 | `src/discrete_methods.jl` | `OK` | Exact fallback verified. |
| 5 | `src/distributions.jl` | **`C-H1`**, **`C-H2`** | `_safe_div_ad` overflows subnormal `b` partial -> `NaN`; `_bound_lo`/`_bound_hi`, `_affine_inv_snap`, `_atom_prob_comp` call `Float64(::Dual)`. |
| 6 | `src/gradients.jl` | `OK` | Diff hunks OK (pre-existing underflow in `dyT_dβ`/`dyT_dη` tracked as `C-L1`). |
| 7 | `src/inference_ncp.jl` | `OK` | **CLEAN**. |
| 8 | `src/laplace.jl` | **`C-H3`**, **`C-M1`** | `survival_laplace_deriv` subnormal `θ` forms `(-Inf)*0.0 = NaN`; `_scale_partials_safe` zeroes 2nd-order Hessians for normal `θ`. |
| 9 | `src/observations.jl` | `OK` | Diff hunk OK (pre-existing subnormal partial overflow in `_log_affine_mean_ad` tracked as `C-M2`). |
| 10 | `src/problem.jl` | `OK` | Missed siblings in `src/adapter.jl` / `src/diagnostics.jl` / `src/oracles.jl` (`C-M3`). |
| 11 | `src/solvers/discrete.jl` | `OK` | Verified. |
| 12 | `src/solvers/final_size.jl` | `OK` | Verified. |
| 13 | `src/solvers/individual.jl` | `OK` | Verified. |
| 14 | `src/solvers/network.jl` | `OK` | Verified. |
| 15 | `src/solvers/order_stat.jl` | `OK` | Verified. |
| 16 | `src/volterra_limits.jl` | `OK` | Verified. |
| 17 | `src/waning.jl` | `OK` | Verified. |

---

## 3. Detailed Findings

### `C-H1` — HIGH (`55ce46f` incomplete fix / regression for `R30-H8`)
- **Location:** `src/distributions.jl:1153-1173` (`_safe_div_ad`).
- **Bug:** Subnormal `b` (`sh >= 1024`) overflows `b_s.der = 1.0 * 2^sh = Inf`, causing `0 * Inf = NaN` or `Inf - Inf = NaN` even when `a / b` is constant.
- **Fix:** Factor out `q = ap / bp`, compute `num = a - convert(T, q) * b`, cap `s = ldexp(1.0, clamp(-e, -1020, 1020))`, return `convert(T, q) + (num * s) / (b * s)`.

### `C-H2` — HIGH (`55ce46f` missed siblings of `R30-H4` / `R30-H5`)
- **Locations:** `src/distributions.jl:586-587` (`_bound_lo`, `_bound_hi`), `src/distributions.jl:674-701` (`_affine_inv_snap`), `src/diagnostics.jl:908` (`_affine_discrete_eval_z`), `src/distributions.jl:1604-1660` (`_atom_prob_comp`).
- **Bug:** `Float64(::Dual)` `MethodError` on `Censored`/`Truncated`/`LocationScale` with Dual parameters.

### `C-H3` — HIGH (`55ce46f` incomplete fix / pre-existing)
- **Location:** `src/laplace.jl:697-700, 709, 736` (`survival_laplace_deriv(::MultiHitThreshold, H)`).
- **Bug:** `-_safe_inv_ad(θT) * exp(-_safe_div_ad(HT, θT))` forms `(-Inf) * 0.0 = NaN` or spurious `-Inf` on subnormal `θ` for both plain `Float64` and `Dual`.

### `C-H4` — HIGH (`55ce46f` incomplete fix for `R30-M11`)
- **Location:** `src/classify.jl:1332-1401` (`_dist_support_lo`, `_dist_support_hi`).
- **Bug:** Missing `Censored` branch and over-approximate `Truncated` support for discrete/mixture laws with gaps.

### `C-M1` — MEDIUM (`55ce46f` 2nd-order ForwardDiff regression)
- **Location:** `src/laplace.jl:535, 565, 711, 738, 1046, 1070, 1541, 1571`.
- **Bug:** `_scale_partials_safe` at `H = 0` zeroes 2nd-order ForwardDiff Hessians for normal finite `θ`.

### `C-M2` — MEDIUM (pre-existing)
- **Location:** `src/observations.jl:622-624` (`_log_affine_mean_ad`).
- **Bug:** Positive subnormals `ρ`, `sig`, `bg` shift `ρ_T` up by `-eρ >= 1024`, overflowing unit `Dual` partial to `+Inf` before shifting back down.

### `C-M3` — MEDIUM (`55ce46f` missed siblings of `R30-M12`)
- **Locations:** `src/diagnostics.jl:328-335`, `src/oracles.jl:111` (root cause `src/adapter.jl:453-531` `_symmap_to_varmap` / `resolve_parameters` unlocked).

### `C-M4` — MEDIUM (pre-existing)
- **Location:** `src/rare_events.jl:1040-1070` (`rare_event_exceedance_posterior`).
- **Bug:** Underflowed `req == 0.0` with `Q_m > 0.0` leaves `strict_zero = false`, falsely counting point mass at `β = 0`.

### `C-L1` — LOW (pre-existing)
- **Location:** `src/gradients.jl:255-266` (`hybrid_saltation_sensitivity`).
- **Bug:** Underflowed `dt_star_dβ == 0.0` / `dt_star_dη == 0.0` passes `isfinite(...)`, bypassing log-domain fallback and returning `0.0` instead of exact finite `dyT_dβ` / `dyT_dη`.

### `C-L2` — LOW (pre-existing)
- **Location:** `src/rare_events.jl:299-318` (`_log_dwell_lr`).
- **Bug:** Missing `θ0 == θ1 && return 0.0` in `Weibull` and missing analytic `LogNormal` branch form `Inf * 0 = NaN` / `(-Inf) - (-Inf) = NaN` on `x = Inf`.
