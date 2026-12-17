# Round 32 Combined Triangulated Correctness Audit (`HEAD = 6bc62c9`)

**Date:** 2026-12-17  
**Baseline commit:** `6bc62c9` (`Fix all 20 confirmed bugs from Round 31 triangulated audit (+ 5 live/test companion fixes)`)  
**Panel (rotated disjoint 3-slice partition of all 42 `src/` + `ext/` files + full shared diff `6bc62c9` + Parent Live Julia 1.13.4 / ForwardDiff 1.5.0 Probe):**
- **Gemini 4 Carbon — Slice A** (`code-review-v32-gemini4-carbon-sliceA.md`, 16 files, **16/16 CLEAN**, **7/7 extensions CLEAN**) + shared diff: 8 findings (0C / 4H / 3M / 1L) — substituting for Claude Code CLI which hit its weekly limit until Dec 18 10pm PT
- **Gemini 4 Carbon — Slice B** (`code-review-v32-gemini4-carbon-sliceB.md`, 15 files, **10/15 CLEAN**) + shared diff: 8 findings (0C / 3H / 5M / 0L)
- **Gemini 4 Carbon — Slice C** (`code-review-v32-gemini4-carbon-sliceC.md`, 11 files, **3/11 CLEAN**) + shared diff: 13 findings (0C / 8H / 5M / 0L)
- **Parent Live Julia 1.13.4 + ForwardDiff 1.5.0 Probe:** Verified **0 issues** on `waning_endemic_equilibrium`, `hybrid_saltation_sensitivity`, `_log_affine_mean_ad`, and all `Exponential`/`Gamma`/`Weibull` `survival_laplace`/`survival_laplace_deriv`/`remaining_susceptibility_var` subnormal sweeps, while surfacing 4 additional concrete AD bugs (`_dist_mean_safe`/`_dist_var_safe` on Dual wrappers, `DiscreteNonParametric` out-of-support Dual `NaN`, `effective_hazard` subnormal `Gamma`/`Weibull`, and `LogNormal` subnormal `H`/`σ`).

Every finding was independently verified against exact source lines (**0 false positives**).

---

## 1. Convergence Summary

| Round | Critical | High | Medium | Low | Doc | Total Confirmed | Clean Files (of 42) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Round 25 | 1 | 16 | 55 | 6 | 6 | **84** | — |
| Round 26 | 1 | 12 | 29 | 13 | 1 | **56** | — |
| Round 27 | 0 | 8 | 11 | 16 | 1 | **36** | **25 / 42** |
| Round 28 | 1 | 8 | 14 | 4 | 0 | **27** | **29 / 42** |
| Round 29 | 2 | 17 | 12 | 7 | 0 | **38** | **24 / 42** |
| Round 30 | 2 | 8 | 12 | 4 | 0 | **26** | **23 / 42** |
| Round 31 | 0 | 8 | 7 | 5 | 0 | **20** | **28 / 42** |
| **Round 32** | **0** | **13** | **8** | **1** | **0** | **22** | **29 / 42** |

### Cross-Reviewer Triangulation Highlights
- **3-way match:** `R32-H3` (`waning_endemic_equilibrium` `log_res(hi) > 0` crashing `Roots.Brent()`) — `A-H2`, `B-H2`, `C-H8`.
- **3-way match:** `R32-H5` (subnormal `x`/`H` in `Gamma`/`Weibull` `_logpdf_ad`/`survival_laplace_deriv` + `Exponential` `_logpdf_ad` + `Weibull` `_logccdf_ad`) — `A-H4`, `B-H1`, `C-H2`.
- **3-way match:** `R32-H8` (`hybrid_saltation_sensitivity` `dt_star_dη == 0` `NaN` & `t_star == 0` `log_t_star`) — `C-H4`, `A-M3`, `B-M2`.
- **2-way match:** `R32-M2` (`classify.jl` `LocationScale` boundary atom `(lo_b - μ)/σ` rounding) — `A-M2`, `C-M1`.
- **2-way match:** `R32-M5` (`rare_events.jl` `_log_dwell_lr` `LogNormal` `σ*σ` & `μ0 + μ1` overflow/underflow) — `B-M1`, `C-M5`.

---

## 2. Deduplicated Confirmed Findings (`R32-*`)

### Critical (0)
*(None.)*

### High (13)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R32-H1` | `A-H1` | `src/solvers/hybrid.jl` | `6bc62c9` regression: `_CHVStop` ignores `t_limit < 0` and has a jump discontinuity at `t_limit == 0`. |
| `R32-H2` | `B-H3` | `src/solvers/hybrid.jl` | `_dopri5_integrate!` can return `:hit` on the `gm < 0` side of a `rem_Q == 0` jump discontinuity, dropping the event and emitting `:limit` at `t_cross < t_limit`. |
| `R32-H3` | `A-H2`, `B-H2`, `C-H8` | `src/waning.jl` | `6bc62c9` regression: `waning_endemic_equilibrium` `log_res(hi)` rounds strictly positive when `μ_τ >> T_R(β)`, crashing `Roots.Brent()`. |
| `R32-H4` | `A-H3` | `src/laplace.jl` | Incomplete underflow thresholds (`u > 8.0` vs `6.613`, `lpp < -750` vs `-745.1332`) yield `0.0 * Inf = NaN` in `survival_laplace` (`Weibull`) and `survival_laplace_deriv`. |
| `R32-H5` | `A-H4`, `B-H1`, `C-H2` | `src/{diagnostics,laplace}.jl` | Subnormal `x`/`H` with constant scale causes `Inf - Inf` / `0 * Inf = NaN` in `Gamma`/`Weibull` `_logpdf_ad`, `_logccdf_ad`, `survival_laplace_deriv`; missed sibling `Exponential` `_logpdf_ad`; `Weibull` overflow zero-partial `NaN`. |
| `R32-H6` | `C-H1`, `C-H5` | `src/{diagnostics,laplace}.jl` | `iszero(Dual(0, 1)) === true` silently drops zero-primal `ForwardDiff.Dual` weights in `_logsumexp_weighted`, `MixtureModel`, `@branch`/`:composite`, and `DegreePGF(DiscreteNonParametric)`. |
| `R32-H7` | `C-H3` | `src/distributions.jl` | `weibull_mean_cv` calls `Base.ldexp` directly on `ForwardDiff.Dual`, throwing `MethodError`. |
| `R32-H8` | `C-H4`, `A-M3`, `B-M2` | `src/gradients.jl` | `6bc62c9` regression/incomplete fix: `hybrid_saltation_sensitivity` returns `dyT_dη = NaN` when `dt_star_dη == 0` and zeroes `dt_star_dβ`/`dt_star_dη`/`dyT_dη` when `t_star` underflows. |
| `R32-H9` | `C-H6` | `src/observations.jl` | Missed sibling in `6bc62c9`: `_log_affine_mean_ad` produces `Inf * 0.0 = NaN` when one factor is `0.0` and the other is a subnormal `Dual`. |
| `R32-H10` | `C-H7` | `src/observations.jl` | `_log1p_ratio` / `_phi_log1p_ratio` produce wrong-sign `±Inf` or `NaN` derivatives for `NegativeBinomialReporting` at subnormal `ϕ`. |
| `R32-H11` | Live Probe | `src/{distributions,diagnostics}.jl` | `_dist_mean_safe`/`_dist_var_safe` throw `MethodError(Float64, (::Dual,))` on `Truncated`/`Censored`/`MixtureModel(Dirac(Dual))`; `DiscreteNonParametric` Dual `probs` yields `NaN` at out-of-support `x`. |
| `R32-H12` | Live Probe | `src/laplace.jl` | `effective_hazard(MultiHitThreshold(Gamma/Weibull), H)` yields `NaN` on subnormal `θ < 1e-308` (`exp(lp - lc)` `Inf * 0` & `(-Inf) + (+Inf)`). |
| `R32-H13` | Live Probe | `src/laplace.jl` | `MultiHitThreshold(LogNormal)` yields `NaN` on subnormal `H = 1e-320` (`erfc` `0 * Inf`) and subnormal `σ = 1e-310..1e-320` (`effective_hazard` / `remaining_susceptibility_var`). |

### Medium (8)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R32-M1` | `A-M1`, `C-M3` | `src/laplace.jl` | `remaining_susceptibility_var` yields `-Inf + Inf = NaN` for `Weibull` (`α < 2`, subnormal `θ`) and `0 * Inf = NaN` in `∂/∂H` for `Weibull`/`Gamma` (`α = 1`, subnormal `H`). |
| `R32-M2` | `A-M2`, `C-M1` | `src/classify.jl` | `_dist_support_lo_in` / `_dist_support_hi_in` for `LocationScale` drops exact boundary atoms due to `(lo_b - μ) / σ` rounding. |
| `R32-M3` | `C-M2` | `src/diagnostics.jl` | `LogNormal` `_logcdf_inclusive_ad` and `_logccdf_ad` return `NaN` derivative for `z > 1e153` (`inv(Inf)`). |
| `R32-M4` | `C-M4` | `src/observations.jl` | `_draw_from_base(NegativeBinomialReporting)` throws `DomainError` when `μ / ϕ` underflows to `0.0` or overflows to `Inf`. |
| `R32-M5` | `B-M1`, `C-M5` | `src/rare_events.jl` | `_log_dwell_lr` for `LogNormal` overflows/underflows `σ * σ` and `μ0 + μ1`, returning `NaN`. |
| `R32-M6` | `B-M3` | `src/distributions.jl` | `_safe_div_ad` drops 2nd-order (nested `Dual`) derivatives when `_dual_has_inf(b_s)` is true. |
| `R32-M7` | `B-M4` | `src/sensitivity.jl` | `compare_couplings` selects `SellkeOrderStat()` on `:rtc` Markovian models and throws `ArgumentError`. |
| `R32-M8` | `B-M5` | `src/{problem,stratify}.jl`, `src/solvers/discrete.jl` | Missed siblings of `_SYMBOLICS_LOCK` thread-safety fixes. |

### Low (1)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R32-L1` | `A-L1` | `src/distributions.jl` | `_safe_div_ad` computes `0.0 * Inf = NaN` when `q == 0.0` and `b` has an `Inf` partial. |
