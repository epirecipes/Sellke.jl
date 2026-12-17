# Round 30 Adversarial Correctness Audit — Reviewer #1 (Slice A + Shared Diff `d25b42c`)

**Commit audited:** `HEAD = d25b42c` (`Fix all 38 confirmed bugs from Round 29 triangulated audit`)  
**Scope:** Shared diff `git show d25b42c -- src ext` + all 16 files in Disjoint Slice A.

---

## 1. Summary Table & Per-File Status

### Findings by Severity

| Severity | Count | IDs |
|---|---:|---|
| **Critical** | 0 | — |
| **High** | 3 | `A-H1`, `A-H2`, `A-H3` |
| **Medium** | 6 | `A-M1`, `A-M2`, `A-M3`, `A-M4`, `A-M5`, `A-M6` |
| **Low** | 1 | `A-L1` |
| **Doc** | 0 | — |
| **Total** | **10** | |

### Per-File Status — Disjoint Slice A (16 files)

| File | Status | Findings |
|---|---|---|
| `src/Sellke.jl` | **CLEAN** | — |
| `src/adapter.jl` | **CLEAN** | — |
| `src/contact.jl` | **CLEAN** | — |
| `src/convert.jl` | **CLEAN** | — |
| `src/deterministic.jl` | **CLEAN** | — |
| `src/discrete_methods.jl` | **BUG** | `A-M4` (Medium, missed sibling of `d25b42c`) |
| `src/lowrank_epn.jl` | **CLEAN** | — |
| `src/volterra_limits.jl` | **BUG** | `A-M6` (Medium) |
| `src/waning.jl` | **BUG** | `A-M5` (Medium, touched in `d25b42c`) |
| `ext/SellkeGraphsExt.jl` | **CLEAN** | — |
| `ext/SellkeJumpProcessesExt.jl` | **CLEAN** | — |
| `ext/SellkeOrdinaryDiffEqExt.jl` | **CLEAN** | — |
| `ext/SellkePDMPExt.jl` | **CLEAN** | — |
| `ext/SellkePhylodynamicsExt.jl` | **CLEAN** | — |
| `ext/SellkeQuadGKExt.jl` | **CLEAN** | — |
| `ext/SellkeReproductiveNumbersExt.jl` | **BUG** | `A-L1` (Low) |

### Per-File Status — Shared Diff `d25b42c` Outside Slice A

| File (in `d25b42c`) | Status | Findings |
|---|---|---|
| `src/classify.jl` | **CLEAN** (diff) | — |
| `src/diagnostics.jl` | **BUG** | `A-H3` (High) |
| `src/distributions.jl` | **CLEAN** (diff) | — |
| `src/experimental.jl` | **CLEAN** (diff) | — |
| `src/gradients.jl` | **CLEAN** (diff) | — |
| `src/inference_ncp.jl` | **BUG** | `A-M2` (Medium) |
| `src/laplace.jl` | **BUG** | `A-H2` (High), `A-H3` (High), `A-M1` (Medium) |
| `src/observations.jl` | **CLEAN** (diff) | — |
| `src/oracles.jl` | **CLEAN** (diff) | — |
| `src/rare_events.jl` | **CLEAN** (diff) | — |
| `src/solvers/discrete.jl` | **BUG** | `A-M3` (Medium) |
| `src/solvers/final_size.jl` | **CLEAN** (diff) | — |
| `src/solvers/hybrid.jl` | **BUG** | `A-H1` (High) |
| `src/solvers/individual.jl` | **BUG** | `A-H1` (High) |
| `src/solvers/network.jl` | **BUG** | `A-H1` (High) |
| `src/solvers/order_stat.jl` | **BUG** | `A-H1` (High, missed sibling) |
| `src/stratify.jl` | **CLEAN** (diff) | — |

---

## 2. Detailed Findings

### `A-H1` (High) — Incomplete R29-H14 Zero-Dwell Priority Fix: Heap Ordering Drops Zero-Dwell Events Behind Positive-Dwell Ties & Missed Sibling `order_stat.jl`

- **Files & Lines:**
  - `src/solvers/individual.jl:64-65`, `1839-1841` (touched in `d25b42c`)
  - `src/solvers/network.jl:47-48`, `889-890`, `1569-1573` (touched in `d25b42c`)
  - `src/solvers/hybrid.jl:3558-3559` (touched in `d25b42c`)
  - `src/solvers/order_stat.jl:193-195`, `296` (missed sibling in `d25b42c`)
- **Touched in `d25b42c`:** Yes (incomplete fix + missed sibling).
- **Minimal Surgical Fix:**
  1. Order zero-dwell events (`time <= enter_time`) ahead of positive-dwell events at equal `time` in both `Base.isless(a::_AutoEvent, b::_AutoEvent)` (`src/solvers/individual.jl:64-65`) and `Base.isless(a::_NetAutoEvent, b::_NetAutoEvent)` (`src/solvers/network.jl:47-48`).
  2. Add the same `auto_zero_dwell` / `drv_wins` tie-breaker in `src/solvers/order_stat.jl:193-195, 296`.

### `A-H2` (High) — `survival_laplace(::MultiHitThreshold, H)` at `H = 0` Produces ForwardDiff `NaN` for `α = 1` (Tiny `θ`) and `α < 1` (Multi-Parameter Gradients / Zero Partials)

- **File & Lines:** `src/laplace.jl:499-507` (`Gamma`/`Erlang`) and `src/laplace.jl:515-523` (`Weibull`)
- **Touched in `d25b42c`:** Yes.

### `A-H3` (High) — Underflowed `z = H / θ == 0.0` with `H > 0, α < 1` Drops Derivative to `0.0` Instead of `-5.64e99` in `_gamma_logq_ad` / `survival_laplace` / `_logccdf_ad`

- **Files & Lines:** `src/diagnostics.jl:537-539`, `1413`; `src/laplace.jl:509-511`
- **Touched in `d25b42c`:** Yes.

### `A-M1` (Medium) — `remaining_susceptibility_var(::MultiHitThreshold, H)` Computes `0.0 * Inf = NaN` at `α = Dual(1.0, 1.0)` When `log_mag > 709.78`

- **File & Lines:** `src/laplace.jl:1426-1429` (`Weibull`) and `src/laplace.jl:1494-1499` (`Gamma`/`Erlang`)
- **Touched in `d25b42c`:** Yes.

### `A-M2` (Medium) — `_safe_mean_sd` Overflows `inv(max_d) = Inf` on Subnormal Spreads, Returning `NaN` or `Inf` SD

- **File & Lines:** `src/inference_ncp.jl:470-482`
- **Touched in `d25b42c`:** Yes.

### `A-M3` (Medium) — Premature `break` in `ov_glob_heap` (`ogh`) Silently Drops Reached Nodes Tied Within `Float64` Log-Key Precision

- **File & Lines:** `src/solvers/discrete.jl:3613-3626`
- **Touched in `d25b42c`:** Yes.

### `A-M4` (Medium) — `discrete_weak_derivative_gradient` Falls Back to Zero-Weight Step `k_star = K`, Producing Illegal Negative Counts (`ip = -1` / `sp = -1`)

- **File & Lines:** `src/discrete_methods.jl:511-540` (Slice A; missed sibling of `gradients.jl:1011-1035`)

### `A-M5` (Medium) — `waning_endemic_equilibrium` Caps Integration Window Independent of Waning Timescale (`1/ω`, `a50`), Throwing `ErrorException` on Valid Slow-Waning Curves

- **File & Lines:** `src/waning.jl:976-995`, `1012-1027` (Slice A)

### `A-M6` (Medium) — `to_volterra_fclt` Uses Jacobian Diagonal `J_raw[n, pos, sp_s]` Instead of Per-Capita Hazard `h_base[pos]` for Binomial Step Variance Damping

- **File & Lines:** `src/volterra_limits.jl:1194-1199`, `1286-1320`, `1428-1450` (Slice A)

### `A-L1` (Low) — `SellkeReproductiveNumbersExt` Fails to Reject `@susceptibility` Waning Immunity Kernels

- **File & Lines:** `ext/SellkeReproductiveNumbersExt.jl:19-21` (Slice A)
