# Round 30 Adversarial Correctness Audit — Reviewer #2 (Slice B + Shared Diff `d25b42c`)

**Target:** `Sellke.jl` at `HEAD = d25b42c` ("Fix all 38 confirmed bugs from Round 29 triangulated audit")  
**Scope:** Shared diff `git show d25b42c -- src ext` + all 15 files in Disjoint Slice B.

---

## 1. Summary of Findings

| Severity | Count | IDs |
|---|---:|---|
| **Critical** | 2 | `B-C1`, `B-C2` |
| **High** | 4 | `B-H1`, `B-H2`, `B-H3`, `B-H4` |
| **Medium** | 4 | `B-M1`, `B-M2`, `B-M3`, `B-M4` |
| **Low** | 2 | `B-L1`, `B-L2` |
| **Doc** | 0 | — |
| **Total** | **12** | **(9 are regressions, incomplete fixes, or missed siblings of `d25b42c`)** |

### Per-File Status (Slice B — 15 Files)

| File | Touched in `d25b42c` | Status | Findings |
|---|---|---|---|
| `src/solvers/individual.jl` | Yes | Bug | `B-H1` |
| `src/solvers/order_stat.jl` | Yes | Bug | `B-H2` |
| `src/solvers/rtc.jl` | No | **CLEAN** | — |
| `src/solvers/final_size.jl` | Yes | Bug | `B-M2` |
| `src/solvers/network.jl` | Yes | Bugs | `B-C1`, `B-H1`, `B-H3` |
| `src/solvers/hybrid.jl` | Yes | Bug | `B-H1` (via `_AutoEvent` heap order) |
| `src/solvers/discrete.jl` | Yes | Bugs | `B-C1`, `B-C2`, `B-H3` (waning re-entry) |
| `src/classify.jl` | Yes | Bug | `B-M3` |
| `src/dsl.jl` | No | **CLEAN** | — |
| `src/interventions.jl` | No | **CLEAN** | — |
| `src/metadata.jl` | No | **CLEAN** | — |
| `src/plotting.jl` | No | **CLEAN** | — |
| `src/problem.jl` | No | Bug | `B-M4` |
| `src/stratify.jl` | Yes | **CLEAN** | — |
| `src/tree.jl` | No | **CLEAN** | — |

### Per-File Status (Shared Diff `d25b42c` Outside Slice B)

| File | Status (in `d25b42c` diff) | Findings |
|---|---|---|
| `src/laplace.jl` | Bug | `B-H4` |
| `src/observations.jl` | Bug | `B-M1` |
| `src/inference_ncp.jl` | Bug | `B-L1` |
| `src/waning.jl` | Bug | `B-L2` |
| `src/diagnostics.jl` | **CLEAN** | — |
| `src/distributions.jl` | **CLEAN** | — |
| `src/experimental.jl` | **CLEAN** | — |
| `src/gradients.jl` | **CLEAN** | — |
| `src/oracles.jl` | **CLEAN** | — |
| `src/rare_events.jl` | **CLEAN** | — |

---

## 2. Detailed Findings

### `B-C1` [CRITICAL — Regression introduced in `d25b42c`] `_NetAutoEvent` 9-arg constructor clobbers `raw_time` with quantized `time`, breaking partial-final-step autonomous exits across all 4 structured `SellkeDiscrete` backends
- **Files & Lines:** `src/solvers/network.jl:31-45`; `src/solvers/discrete.jl:3314, 3383, 3831, 3896, 4019, 4482, 4613, 4901, 4975, 5033`.

### `B-C2` [CRITICAL — Regression & Incomplete Fix in `d25b42c`] Deterministic infinite loop (hang) in `SellkeDiscrete` with `Households` (`_simulate_discrete_households`)
- **Files & Lines:** `src/solvers/discrete.jl:4254-4289, 4783-4794`.

### `B-H1` [HIGH — Incomplete fix in `d25b42c`] Zero-dwell autonomous priority bypassed whenever a non-zero-dwell autonomous event with smaller `seq` shares timestamp `t`
- **Files & Lines:** `src/solvers/individual.jl:64-65, 1839-1840`; `src/solvers/hybrid.jl:3559-3560`; `src/solvers/network.jl:47-48, 889-890, 1564-1567`.

### `B-H2` [HIGH — Missed sibling of `d25b42c`] `SellkeOrderStat` missing `auto_zero_dwell` priority guard
- **File & Lines:** `src/solvers/order_stat.jl:296`.

### `B-H3` [HIGH — Missed sibling of `d25b42c`] `SellkeNetwork` (and waning re-entry in `SellkeDiscrete` Households) missing underflowed `Q[i] == 0.0` / absorbed `q_fresh` guard
- **Files & Lines:** `src/solvers/network.jl:536, 558, 659, 742, 1062-1063, 1098, 1230, 1293, 1313, 1804`; `src/solvers/discrete.jl:4346`.

### `B-H4` [HIGH — Bug & missed siblings in `d25b42c` shared diff] `survival_laplace(MultiHitThreshold, 0.0)` and `effective_hazard(MultiHitThreshold, ...)` produce `NaN` / `-Inf` under ForwardDiff AD
- **File & Lines:** `src/laplace.jl:501-505, 517-521, 908, 917, 919, 925`.

### `B-M1` [MEDIUM — Bug in `d25b42c` shared diff] `NaN` from `(+Inf) + (-Inf)` in `_logpmf_negbin_logmean` AD when `lμ` has infinite partial
- **File & Lines:** `src/observations.jl:656-684`.

### `B-M2` [MEDIUM — Bug in `d25b42c`] Biased and out-of-interval conditional sampling in `_prior_interval_mass_and_sample` (`else` branch) when `prior` has atoms at `lo` or `hi` and `cdf_lo_left > 0.5`
- **File & Lines:** `src/solvers/final_size.jl:2116-2126`.

### `B-M3` [MEDIUM — Missed sibling of `d25b42c`] `_dist_support_lo` / `_dist_support_hi` ignore zero-weight components in `MixtureModel` (and `Truncated`), letting closed infectious cycles bypass L1.7 certification
- **File & Lines:** `src/classify.jl:1320-1375`.

### `B-M4` [MEDIUM] Missing `_SYMBOLICS_LOCK` in `_merge_remake_params` (and `_validate_u0_vec`), causing thread-safety data race in `EnsembleThreads()` parameter sweeps
- **File & Lines:** `src/problem.jl:71, 114`.

### `B-L1` [LOW — Bug in `d25b42c` shared diff] `_safe_mean_sd` silently returns `sd = 0.0` instead of `NaN` when input contains `NaN` or `±Inf`
- **File & Lines:** `src/inference_ncp.jl:590-612`.

### `B-L2` [LOW — Bug in `d25b42c` shared diff] `waning_endemic_equilibrium` bisection tolerance `1e-12 * max(win_hi, 1.0)` terminates prematurely on ultra-fast timescales (`μ_τ <= 1e-12`)
- **File & Lines:** `src/waning.jl:976-994`.
