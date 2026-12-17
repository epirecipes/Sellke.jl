# Round 30 Combined Triangulated Correctness Audit (`HEAD = d25b42c`)

**Date:** 2026-12-17  
**Baseline commit:** `d25b42c` (`Fix all 38 confirmed bugs from Round 29 triangulated audit`)  
**Panel (rotated disjoint 3-slice partition of all 42 `src/` + `ext/` files + full shared diff `d25b42c` + Live Julia 1.13.4 / ForwardDiff 1.5.0 Probe):**
- **Gemini 4 Carbon — Slice A** (`code-review-v30-gemini4-carbon-sliceA.md`, 16 files, **12 CLEAN**, 6/7 extensions CLEAN) + shared diff: 10 findings (0C / 3H / 6M / 1L / 0D)
- **Gemini 4 Carbon — Slice B** (`code-review-v30-gemini4-carbon-sliceB.md`, 15 files, **7 CLEAN**) + shared diff: 12 findings (2C / 4H / 4M / 2L / 0D)
- **Claude Opus 5.5 (`--effort max`) — Slice C** (`code-review-v30-claude-opus55.md`, 11 files, **6 CLEAN**) + shared diff: 14 findings (0C / 4H / 3M / 7L / 0D)
- **Parent Live Julia 1.13.4 + ForwardDiff 1.5.0 Probe:** Surfaced 14 failures collapsing to 3 concrete AD root causes (`log(Dual(subnormal, 0.0))` `0 * Inf = NaN`, `_logpdf_ad(Gamma)` `z = Inf` for `kp <= 100`, `remaining_susceptibility_var(Gamma)` `hval` overflow at `H ~ θ ~ 1e-200`), while confirming 0 issues in `observations.jl` 1st+2nd order, `gradients.jl`, `oracles.jl`, and `_gamma_logq_ad` Hessians.

Every finding was independently verified against exact source lines (0 false positives).

---

## 1. Convergence Summary

| Round | Critical | High | Medium | Low | Doc | Total Confirmed | Clean Files (of 42) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Round 25 | 1 | 16 | 55 | 6 | 6 | **84** | — |
| Round 26 | 1 | 12 | 29 | 13 | 1 | **56** | — |
| Round 27 | 0 | 8 | 11 | 16 | 1 | **36** | **25 / 42** |
| Round 28 | 1 | 8 | 14 | 4 | 0 | **27** | **29 / 42** |
| Round 29 | 2 | 17 | 12 | 7 | 0 | **38** | **24 / 42** |
| **Round 30** | **2** | **8** | **12** | **4** | **0** | **26** | **23 / 42** |

### Cross-Reviewer Triangulation Highlights
- **3-way match:** `R30-H6` (`survival_laplace` at `H = 0` + 3 unconverted `inv(θ)` sites) — Slice A `A-H2`, Slice B `B-H4`, Claude `C-M1` + `C-L2`.
- **3-way match:** `R30-M5` (`_safe_mean_sd` `inv(subnormal)` overflow + `NaN`/`±Inf`) — Slice A `A-M2`, Slice B `B-L1`, Claude `C-L1`.
- **2-way match:** `R30-C1` (`_NetAutoEvent` 9-arg constructor hijacking `raw_time`) — Slice B `B-C1`, Claude `C-H1`.
- **2-way match:** `R30-H1` (zero-dwell `Base.isless` priority + `order_stat.jl` sibling) — Slice A `A-H1`, Slice B `B-H1` + `B-H2`.
- **2-way match:** `R30-H7` (underflowed `z = H/θ` dropping derivative to `0.0`) — Slice A `A-H3`, Claude `C-L3`.
- **2-way match:** `R30-H8` (`log(Dual(subnormal, 0.0))` `0 * Inf = NaN`) — Claude `C-L4`, Live ForwardDiff Probe.
- **2-way match:** `R30-M8` (`waning_endemic_equilibrium` window cap + bisection floor) — Slice A `A-M5`, Slice B `B-L2`.

---

## 2. Deduplicated Confirmed Findings (`R30-*`)

### Critical (2)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R30-C1` | `B-C1`, `C-H1` | `src/solvers/network.jl`, `src/solvers/discrete.jl` | `d25b42c` regression: `_NetAutoEvent` 9-arg constructor clobbers `raw_time` with quantized `time`, dropping partial-final-step autonomous exits across all 4 structured `SellkeDiscrete` backends. |
| `R30-C2` | `B-C2` | `src/solvers/discrete.jl` | `d25b42c` regression + 1-ULP hang: `Households` `while !isempty(global_heap)` hangs infinitely on underflowed `Q[i] == 0.0` or 1-ULP `fl(Q - A_hh) <= A_glob` while `fl(A_glob + A_hh) < Q`. |

### High (8)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R30-H1` | `A-H1`, `B-H1`, `B-H2` | `src/solvers/{individual,network,order_stat}.jl` | Incomplete `d25b42c` fix: `Base.isless` orders positive-dwell ties ahead of zero-dwell ties by `seq`, hiding zero-dwell exits behind `first(event_heap)`; `SellkeOrderStat` missed `auto_zero_dwell`. |
| `R30-H2` | `B-H3` | `src/solvers/{network,discrete}.jl` | Missed sibling of `d25b42c`: `SellkeNetwork` and waning re-entry in `SellkeDiscrete` lack underflowed `Q[i] == 0` / base-absorbed `q_fresh` `Inf` routing. |
| `R30-H3` | `C-H2` | `src/{distributions,diagnostics,laplace}.jl` | `Distributions.logccdf(Gamma/Erlang, t)` (and `poislogcdf`) throws `ArgumentError("Unsupported order |ν| > 50...")` from `SpecialFunctions.expintx` in deep right tail for `k > 51`. |
| `R30-H4` | `C-H3` | `src/diagnostics.jl` | `d25b42c` regression: `_is_atom_at_ad(Censored)` calls `_safe_cdf`/`_safe_ccdf`/`_surv_inclusive_comp` (`Float64(::Dual)` `MethodError` under ForwardDiff). |
| `R30-H5` | `C-H4` | `src/distributions.jl` | `_dist_has_atoms`, `_atom_prob_comp`, and `_dist_has_continuous_part` call `Float64(d.σ)` / `Float64(pdf(...))` (`MethodError` under ForwardDiff). |
| `R30-H6` | `A-H2`, `B-H4`, `C-M1`, `C-L2` | `src/laplace.jl` | `survival_laplace(MultiHitThreshold, 0.0)` forms `0 * Inf = NaN` for `α = 1` (tiny `θ`) and `α < 1` (zero partials / multi-param gradients); 3 unconverted `inv(θ)` sites + `Weibull(2, θ)` at `H = 0`. |
| `R30-H7` | `A-H3`, `C-L3` | `src/{diagnostics,laplace}.jl` | Underflowed `z = H / θ == 0.0` with `H > 0, α < 1` silently drops derivative to `0.0` instead of exact `-pdf`. |
| `R30-H8` | `C-L4`, Live Probe | `src/{laplace,distributions,diagnostics}.jl` | ForwardDiff `log(Dual(subnormal, 0.0))` forms `0 * Inf = NaN`; `_logpdf_ad(Gamma)` misses `z == Inf` guard for `kp <= 100`; `remaining_susceptibility_var(Gamma)` overflows `hval * (hval + ...)` at `H ~ θ ~ 1e-200`. |

### Medium (12)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R30-M1` | `A-M1` | `src/laplace.jl` | `remaining_susceptibility_var` at `α = Dual(1.0, 1.0)` when `log_mag > 709.78` forms `0 * Inf = NaN`. |
| `R30-M2` | `C-M2` | `src/laplace.jl` | `MultiHitThreshold` generic `survival_laplace` (`LogNormal` at `H = 0`) and `survival_laplace_deriv` (`Gamma(2, 1)` at `H = 0`) return `NaN` under ForwardDiff. |
| `R30-M3` | `C-M3` | `src/laplace.jl` | `dwell_laplace(LocationScale)` misses `Inf * subnormal` when `709.8 < |s*μ| < 745.1`. |
| `R30-M4` | `B-M1` | `src/observations.jl` | `_logpmf_negbin_logmean` forms `(+Inf) + (-Inf) = NaN` in AD when `lμ` has infinite partial and `diff_lp ∈ [-36, 740]`. |
| `R30-M5` | `A-M2`, `B-L1`, `C-L1` | `src/inference_ncp.jl` | `d25b42c` regression: `_safe_mean_sd` overflows `inv(max_d) = Inf` on subnormal spreads and returns `sd = 0.0` on `NaN`/`±Inf`. |
| `R30-M6` | `A-M3` | `src/solvers/discrete.jl` | Premature `break` in `ogh` / `ov_global_heap` silently drops reached nodes tied within Float64 log-key precision. |
| `R30-M7` | `A-M4` | `src/discrete_methods.jl` | Missed sibling of `d25b42c`: `discrete_weak_derivative_gradient` fallback `k_star = K` produces negative counts (`-1`). |
| `R30-M8` | `A-M5`, `B-L2` | `src/waning.jl` | `waning_endemic_equilibrium` `win_cap` ignores waning curve timescale (`1/ω`, `a50`) and bisection floor `max(win_hi, 1.0)` terminates prematurely on ultra-fast timescales. |
| `R30-M9` | `A-M6` | `src/volterra_limits.jl` | `to_volterra_fclt` uses Jacobian diagonal `J_raw[n, pos, sp_s]` instead of per-capita hazard `h_base` for Binomial step variance damping. |
| `R30-M10` | `B-M2` | `src/solvers/final_size.jl` | `_prior_interval_mass_and_sample` (`else` branch, `cdf_lo_left > 0.5`) fails to rescale `u` past `p_atom_lo` and excludes `p_atom_hi` from `lc_hi`. |
| `R30-M11` | `B-M3` | `src/classify.jl` | `_dist_support_lo`/`_dist_support_hi` ignore zero-weight components in `MixtureModel` (and `Truncated`), letting closed infectious cycles bypass L1.7 certification. |
| `R30-M12` | `B-M4` | `src/problem.jl` | Missing `_SYMBOLICS_LOCK` in `_merge_remake_params` and `_validate_u0_vec`, causing thread race in `EnsembleThreads()` sweeps. |

### Low (4)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R30-L1` | `A-L1` | `ext/SellkeReproductiveNumbersExt.jl` | `_validate_ngm_support` fails to reject `@susceptibility` waning immunity kernels. |
| `R30-L2` | `C-L5` | `src/laplace.jl` | `diagnose_frailty_vs_multihit` unit-dependent `max(1.0, abs(ym))` floor. |
| `R30-L3` | `C-L6` | `src/gradients.jl` | `hybrid_saltation_sensitivity` overflows `k = η * a` -> `Inf / Inf = NaN`, missing crossing. |
| `R30-L4` | `C-L7` | `src/distributions.jl` | `AgeDensity(f)` global cache goes stale when closure `f` reads mutable state (`Ref`). |
