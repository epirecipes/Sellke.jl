# Round 33 Combined Triangulated Correctness Audit (`HEAD = bc06ff9`)

**Date:** 2026-12-17  
**Baseline commit:** `bc06ff9` (`Fix all 22 confirmed bugs from Round 32 triangulated audit (+ 2 test-caught companion fixes)`)  
**Panel (disjoint 3-slice partition of all 42 `src/` + `ext/` files + full shared diff `bc06ff9` + Parent Live Julia 1.13.4 / ForwardDiff 1.5.0 Probe):**
- **Gemini 4 Carbon — Slice A** (`code-review-v33-gemini4-carbon-sliceA.md`, 16 files, **14/16 CLEAN**, **7/7 extensions CLEAN**) + shared diff: 9 findings (0C / 3H / 5M / 1L)
- **Gemini 4 Carbon — Slice B** (`code-review-v33-gemini4-carbon-sliceB.md`, 15 files, **12/15 CLEAN**, incl. `hybrid.jl` CLEAN) + shared diff: 12 findings (0C / 2H / 10M / 0L)
- **Gemini 4 Carbon — Slice C** (`code-review-v33-gemini4-carbon-sliceC.md`, 11 files, **5/11 CLEAN**, up from 3/11) + shared diff: 13 findings (0C / 8H / 5M / 0L)
- **Parent Live Julia 1.13.4 + ForwardDiff 1.5.0 Probe:** Separate 1-arg constant-other sweeps + 2nd-order Hessians independently caught `_gamma_logq_ad` Lentz CF non-convergence at `z = 1e200`, `_log1mexp_ad` missing `exp(lqp) == 0.0` guard, missing `Exponential` branch and `exp == 0` guards in `survival_laplace(MultiHitThreshold)`, plus corroborated `R33-H4`, `R33-H5`, `R33-H6`, `R33-H9`, `R33-H12`.

Every finding was independently audited against exact source lines (**0 false positives**).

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
| Round 32 | 0 | 13 | 8 | 1 | 0 | **22** | **29 / 42** |
| **Round 33** | **0** | **12** | **9** | **1** | **0** | **22** | **31 / 42** |

### Cross-Reviewer Triangulation Highlights
- **3-way match:** `R33-H1` (`remaining_susceptibility_var(LogNormal)` wrong sign at `lhp > 350` & missing `O(1/H^2)` term at `log(H)-μ=1`) — `A-H2`, `B-H1`/`B-M1`, `C-H1`.
- **3-way match:** `R33-H4` (`observations.jl` `_log1p_ratio` / `_logpmf_negbin_logmean` subnormal `ϕ` `NaN`) — `C-H2`, `B-M4`, Live Probe.
- **3-way match:** `R33-H5` (`_safe_div_ad` nested-Dual `s2` underflow `0/0 = NaN`) — `C-H3`, `A-M4`, Live Probe.
- **3-way match:** `R33-H6` (`LogNormal` `_logcdf_inclusive_ad`/`_logccdf_ad`/`_logpdf_ad` AD `NaN`s) — `C-H4`/`C-M5`, `B-M3`, Live Probe.
- **3-way match:** `R33-M3` (`rare_events.jl` `_log_dwell_lr(LogNormal)` midpoint `0 * Inf = NaN`) — `A-M3`, `B-M6`, `C-M3`.
- **2-way matches:** `R33-M2` (`A-M1`, `C-M2`), `R33-M4` (`B-M5`, `C-M4`), `R33-H9` (`C-H7`, Live Probe), `R33-H10` (`C-H8`, Live Probe), `R33-H12` (`B-M2`, Live Probe).

---

## 2. Deduplicated Confirmed Findings (`R33-*`)

### Critical (0)
*(None.)*

### High (12)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R33-H1` | `A-H2`, `B-H1`, `B-M1`, `C-H1` | `src/laplace.jl` | `remaining_susceptibility_var(MultiHitThreshold{LogNormal})`: unconditional `-Inf` for `lhp > 350` gives wrong sign (`-Inf` vs `+Inf`/finite positive), `term_slope` overflows prematurely, and `zp_ln > 1e9` drops `O(1/H^2)` term `(y+1)/(H^2*y^2)`. |
| `R33-H2` | `A-H1` | `src/laplace.jl` | `_dual_has_inf` log-space fallback in `survival_laplace_deriv` & `effective_hazard` (`Gamma`/`Weibull`) returns `±Inf` instead of exact finite `O(1)` derivatives at subnormal `H`. |
| `R33-H3` | `A-H3` | `src/{diagnostics,laplace}.jl` | Separate `_scale_partials_safe(..., xT, dx) + _scale_partials_safe(..., θT, dθ)` produces `(-Inf) + (+Inf) = NaN` when both `x`/`H` and scale are active Duals. |
| `R33-H4` | `C-H2`, `B-M4`, Live Probe | `src/observations.jl` | `_log1p_ratio` and `_logpmf_negbin_logmean` produce `0*Inf = NaN` / `(-Inf)+(+Inf) = NaN` for subnormal `ϕ` in `NegativeBinomialReporting` (`y >= 1` 1st-order & `y = 0` 2nd-order AD). |
| `R33-H5` | `C-H3`, `A-M4`, Live Probe | `src/distributions.jl` | `_safe_div_ad` nested-Dual `s2` branch underflows `value(b_s2)^2` to `0.0` -> `0/0 = NaN` on subnormal `b`. |
| `R33-H6` | `C-H4`, `B-M3`, `C-M5`, Live Probe | `src/{diagnostics,laplace}.jl` | `LogNormal` AD `NaN`s: missing `z < -27.0` guards before `erfc` in `_logcdf_inclusive_ad`/`_logccdf_ad`, alternating series `(-Inf)+(+Inf)=NaN`, and `_logpdf_ad`/`survival_laplace_deriv` subnormal `x` / `|z| > 1e153` `NaN`. |
| `R33-H7` | `C-H5` | `src/diagnostics.jl` | `_logccdf_ad(Weibull)` premature overflow in `exp(up - log(xp))` before multiplying by `kp` yields `±Inf` instead of finite derivative. |
| `R33-H8` | `C-H6` | `src/distributions.jl` | `gamma_mean_sd`, `weibull_mean_sd`, `lognormal_mean_sd` (and `lognormal_mean_cv`) raw `σ / μ` underflows `μ^2` to `0.0` on normal `μ = σ = 1e-200`, plus `exp(-2*log_cv)` `0*Inf = NaN`. |
| `R33-H9` | `C-H7`, Live Probe | `src/laplace.jl` | `remaining_susceptibility_var(MultiHitThreshold{Gamma})` `(+Inf)+(-Inf) = NaN` in `zp == 0.0` and integer-shape `2 <= α <= 25` branches. |
| `R33-H10` | `C-H8`, Live Probe | `src/{diagnostics,laplace}.jl` | `_gamma_logq_ad` Lentz CF fails at `z = 1e200` and underflows `exp(log_pref)` at tiny `z`; `_log1mexp_ad` missing `exp(lqp) == 0.0` guard; `survival_laplace(MultiHitThreshold)` missing `Exponential` branch & `exp == 0` underflow guards; `Gamma` subnormal `_logccdf_ad`/`survival_laplace` lose finite derivatives. |
| `R33-H11` | `B-H2` | `src/solvers/discrete.jl` | `scale_dt = step_dt * κ_scale` overflows to `Inf` when `κ_scale ~ 1e308` and `dt >= 2.0`, corrupting finite network hazards into probability-1 infection. |
| `R33-H12` | `B-M2`, Live Probe | `src/laplace.jl` | Missed overflow guards on `effective_hazard(MultiHitThreshold{Gamma})` fast-path `exp(...)` returns produce `Inf * 0.0 = NaN` in ForwardDiff gradient slots. |

### Medium (9)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R33-M1` | `C-M1` | `src/laplace.jl` | `effective_hazard` / `remaining_susceptibility_var` (`LogNormal` `zp_ln > 1e9`) `(+Inf) + (-Inf) = NaN` at subnormal `H`. |
| `R33-M2` | `A-M1`, `C-M2` | `src/gradients.jl` | `hybrid_saltation_sensitivity` `y_avg` fast-path underflows `0.5 * af * t_star` to `0.0`, zeroing nonzero `dyT_dη` / `dt_star_dη`. |
| `R33-M3` | `A-M3`, `B-M6`, `C-M3` | `src/rare_events.jl` | `_log_dwell_lr(LogNormal)` returns `0.0 * Inf = NaN` at exact symmetry midpoint `log(x) == mid`. |
| `R33-M4` | `B-M5`, `C-M4` | `src/observations.jl` | `_draw_from_base` (`PoissonReporting` / `NegativeBinomialReporting`) throws `DomainError`/`InexactError` when `λ_g == Inf` or `λ_g >= Float64(typemax(Int))`. |
| `R33-M5` | `A-M2` | `src/diagnostics.jl` | Missed `DiscreteNonParametric` sibling in `_logcdf_strict_ad` returns `Dual(-Inf, 0.0)` for small lower-tail Dual probabilities. |
| `R33-M6` | `A-M5` | `src/{problem,convert}.jl` | Unlocked Symbolics / ModelingToolkitBase calls in `Base.getindex(::SellkeSolution, sym)` and `explain(::SellkeProblem)`. |
| `R33-M7` | `B-M7` | `src/solvers/final_size.jl` | Environmental shedding `Poisson(λ_shed)` / `round(Int, ...)` crashes with `DomainError`/`InexactError` for huge `λ_shed`. |
| `R33-M8` | `B-M8` | `src/solvers/network.jl` | Overlapping `MultiLayer` edge-weight sum overflows to `Inf` and crashes `NetworkContact`. |
| `R33-M9` | `B-M9`, `B-M10` | `src/solvers/discrete.jl` | `_sample_discrete_hop_with_raw` `τ_cont / dt` overflows to `Inf` (orphaning occupants across `carry_autonomous = true`), and entry arrivals `Poisson(rk * step_dt)` crashes before `maxevents` guard. |

### Low (1)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R33-L1` | `A-L1` | `src/convert.jl` | Missing `isfinite(inv_m)` guard in `_lower_to_markov_system_impl` injects `Inf` rate for subnormal driven threshold means. |
