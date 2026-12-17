# Round 31 Combined Triangulated Correctness Audit (`HEAD = 55ce46f`)

**Date:** 2026-12-17  
**Baseline commit:** `55ce46f` (`Fix all 26 confirmed bugs from Round 30 triangulated audit`)  
**Panel (rotated disjoint 3-slice partition of all 42 `src/` + `ext/` files + full shared diff `55ce46f` + Parent Live Julia 1.13.4 / ForwardDiff 1.5.0 Probe):**
- **Gemini 4 Carbon — Slice A** (`code-review-v31-gemini4-carbon-sliceA.md`, 16 files, **13 CLEAN**, **7/7 extensions CLEAN**) + shared diff: 9 findings (0C / 6H / 1M / 2L / 0D)
- **Claude Opus 5.5 (`--effort max`) — Slice B** (`code-review-v31-claude-opus55.md`, 15 files, **11 CLEAN**) + shared diff: 8 findings (0C / 0H / 3M / 5L / 0D)
- **Gemini 4 Carbon — Slice C** (`code-review-v31-gemini4-carbon-sliceC.md`, 11 files, **4 CLEAN**) + shared diff: 10 findings (0C / 4H / 4M / 2L / 0D)
- **Parent Live Julia 1.13.4 + ForwardDiff 1.5.0 Probe:** Confirmed **0 issues** across structured solver zero-dwell/partial-step sweeps, `hybrid_saltation_sensitivity` `η*a` overflow, `_logpmf_negbin_logmean` infinite partials, and `distributions`/`LocationScale` `dwell_laplace`, while surfacing 4 concrete AD bugs (`Truncated` `_bound_lo`/`_bound_hi` `Float64(::Dual)`, `LogNormal` `remaining_susceptibility_var` `_dist_mean_safe` `Float64(::Dual)`, `Weibull` `u > 8.0` `0 * Inf = NaN`, and 2nd-order nested-Dual `_safe_log_ad` window).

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
| **Round 31** | **0** | **8** | **7** | **5** | **0** | **20** | **28 / 42** |

### Cross-Reviewer Triangulation Highlights
- **3-way match:** `R31-H3` (`_scale_partials_safe` stripping `θ` partials / 2nd-order Hessians at `H = 0`) — `A-H3`, `C-M1`, `B-M3`.
- **2-way match:** `R31-H1` (`_safe_div_ad` subnormal `b` partial overflow -> `0*Inf`/`Inf-Inf` `NaN`) — `A-H1`, `C-H1`.
- **2-way match:** `R31-H2` (Gamma `zp == 0.0` `exp(-exp(log_P))` / `-exp(log_P)` vs `-expm1(log_P)` / `_log1mexp_ad(log_P)`) — `A-H2`, `B-L3`.
- **2-way match:** `R31-H4` (`_bound_lo`/`_bound_hi`, `_affine_inv_snap`, `_affine_discrete_eval_z`, `_atom_prob_comp`, `_dist_mean_safe` `Float64(::Dual)` `MethodError`) — `C-H2`, Live Probe.
- **2-way match:** `R31-H8` (`classify.jl` `_dist_support_lo`/`_dist_support_hi` `Censored` & `Truncated` gap handling) — `C-H4`, `B-L5`.
- **2-way match:** `R31-M3` (`_SYMBOLICS_LOCK` missing in `src/adapter.jl` & `src/diagnostics.jl:328`) — `A-M1`, `C-M3`.
- **2-way match:** `R31-M4` (`_safe_log_ad` 2nd-order window + `Weibull`/`LogNormal` arms in `src/diagnostics.jl`) — `B-L4`, Live Probe.

---

## 2. Deduplicated Confirmed Findings (`R31-*`)

### Critical (0)
*(None.)*

### High (8)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R31-H1` | `A-H1`, `C-H1` | `src/distributions.jl` | `55ce46f` regression: `_safe_div_ad` overflows subnormal `b` partial when `sh > 1020`, yielding `0*Inf` / `Inf-Inf` `NaN`. |
| `R31-H2` | `A-H2`, `B-L3` | `src/{laplace,diagnostics}.jl` | `55ce46f` regression: Gamma `zp == 0.0` branch uses `exp(-exp(log_P))` / `-exp(log_P)` instead of exact `-expm1(log_P)` / `_log1mexp_ad(log_P)` for small `α`. |
| `R31-H3` | `A-H3`, `C-M1`, `B-M3` | `src/laplace.jl` | `55ce46f` regression: `_scale_partials_safe` at `H = 0` strips `θ` Dual partials and zeroes 2nd-order ForwardDiff Hessians for normal finite `θ`. |
| `R31-H4` | `C-H2`, Live Probe | `src/{distributions,diagnostics,laplace}.jl` | Missed siblings: `_bound_lo`/`_bound_hi`, `_affine_inv_snap`, `_affine_discrete_eval_z`, `_atom_prob_comp`, and `_dist_mean_safe` call `Float64(::Dual)` -> `MethodError`. |
| `R31-H5` | `C-H3`, `A-H4`, Live Probe | `src/laplace.jl` | `MultiHitThreshold` AD/subnormal `NaN`s: `survival_laplace_deriv` (`Exponential`/`Gamma(1)`/`Weibull(1)`) `(-Inf)*0.0=NaN` on subnormal `θ`, `LogNormal` raw `/` & `(+Inf)+(-Inf)=NaN`, and `Weibull` `u > 8.0` tail `0*Inf=NaN`. |
| `R31-H6` | `A-H5` | `src/laplace.jl` | Missed sibling: `remaining_susceptibility_var` forms `0*Inf=NaN` in `Gamma` `zp > 50` and `Weibull(2)`/`Gamma(2)` `H = 0` tiny-`θ` branches. |
| `R31-H7` | `A-H6` | `src/gradients.jl` | Incomplete `55ce46f` fix: `hybrid_saltation_sensitivity` reports false crossing at `t_star = 0.0` when `rate0` underflows/overflows and `L < -745`. |
| `R31-H8` | `C-H4`, `B-L5` | `src/classify.jl` | Incomplete `R30-M11` fix: `_dist_support_lo`/`_dist_support_hi` miss `Censored` and over-approximate `Truncated` on mixtures/discrete laws with gaps. |

### Medium (7)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R31-M1` | `B-M1` | `src/solvers/hybrid.jl` | `_CalTimeStop` & group selection use absolute `yg - rq` and skip only `rq == 0.0`, letting a zero-hazard group with `0 < rq <= 1e-13` win and infect an agent. |
| `R31-M2` | `B-M2` | `src/solvers/hybrid.jl` | `CHVInversion` `_CHVStop` & attribution drop small-threshold (`rq < 1e-7`) crossings when absolute `|gm| <= 1e-13` accepts early before `v >= -1e-6 * rq`. |
| `R31-M3` | `A-M1`, `C-M3` | `src/{adapter,diagnostics}.jl` | Missed siblings of `R30-M12`: `_symmap_to_varmap`, `resolve_parameters`, `resolve_u0`, and `loglikelihood_jump_path` lack `Base.@lock _SYMBOLICS_LOCK`. |
| `R31-M4` | `B-L4`, Live Probe | `src/{distributions,diagnostics}.jl` | Incomplete `R30-H8`: `_safe_log_ad` window too narrow for 2nd-order nested Duals (widen to `< 1e-150 || > 1e150`); `Weibull`/`LogNormal` arms in `diagnostics.jl` not converted. |
| `R31-M5` | `C-M2` | `src/observations.jl` | `_log_affine_mean_ad` shifts subnormal `ρ_T` up by `-eρ >= 1024` before shifting back down, overflowing unit Dual partial to `+Inf`. |
| `R31-M6` | `C-M4` | `src/rare_events.jl` | `rare_event_exceedance_posterior` leaves `strict_zero = false` when `req` underflows to `0.0` with `Q_m > 0.0`, falsely counting `β = 0` atom mass. |
| `R31-M7` | `B-L1` | `src/solvers/{hybrid,discrete,individual}.jl` | Missed siblings of `R30-L4`: 3 `AgeDensity(f)` sites still pass a global `cache_key` instead of `cache_key = nothing`. |

### Low (5)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R31-L1` | `B-L2` | `src/solvers/hybrid.jl` | Carried autonomous exit computes `t_birth + best_τ` without `max(t_iv, ...)`, stepping `sol.t` back 1 ULP before the intervention. |
| `R31-L2` | `C-L1` | `src/gradients.jl` | `hybrid_saltation_sensitivity` bypasses log-domain `dyT_dβ`/`dyT_dη` fallback when `dt_star_dβ`/`dt_star_dη` underflows to `0.0` with large `jump_vel`. |
| `R31-L3` | `C-L2` | `src/rare_events.jl` | `_build_tilted_dwell` / `_log_dwell_lr` miss `θ0 == θ1` in `Weibull` and analytic `LogNormal` branch, producing `NaN` on `x = Inf`. |
| `R31-L4` | `A-L1` | `src/discrete_methods.jl` | `build_discrete_sir_oracle` `est_states` overflows `Int64` to negative, bypassing `max_states`. |
| `R31-L5` | `A-L2` | `src/waning.jl` | `waning_endemic_equilibrium` `win_cap = min(1e150, ...)` truncates below `w_scale` for `ω < 1e-150`. |
