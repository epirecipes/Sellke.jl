# Round 29 Combined Triangulated Correctness Audit (`HEAD = f90db93`)

**Date:** 2026-12-17  
**Baseline commit:** `f90db93` (`Fix all 27 confirmed bugs from Round 28 triangulated audit`)  
**Panel (rotated disjoint 3-slice partition of all 42 `src/` + `ext/` files + full shared diff `f90db93` + Live Julia 1.13.4 / ForwardDiff 1.5.0 Probe):**
- **Claude Opus 5.5 (`--effort max`) — Slice A** (`code-review-v29-claude-opus55.md`, 16 files, **15 CLEAN**, all 7 extensions CLEAN) + shared diff: 7 findings (0C / 1H / 0M / 6L / 0D)
- **Gemini 4 Carbon — Slice B** (`code-review-v29-gemini4-carbon-sliceB.md`, 15 files, 7 CLEAN) + shared diff: 18 findings (2C / 8H / 7M / 1L / 0D)
- **Gemini 4 Carbon — Slice C** (`code-review-v29-gemini4-carbon-sliceC.md`, 11 files, 2 CLEAN) + shared diff: 20 findings (0C / 9H / 7M / 4L / 0D)
- **Parent Live Julia 1.13.4 + ForwardDiff 1.5.0 Probe:** Verified real ForwardDiff `Dual` crashes/NaNs (`inv(Dual(1e-200, 0.0)) = Dual(1e200, NaN)`, `Weibull` `remaining_susceptibility_var` overflow, `_gamma_logq_ad` `z = Inf` / `z = Dual(0, 1e-200)`, `NegativeBinomialReporting` subnormal `bg`).

Every finding across all four sources was independently verified against exact source lines (0 false positives).

---

## 1. Convergence Summary

| Round | Critical | High | Medium | Low | Doc | Total Confirmed | Clean Files (of 42) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Round 25 | 1 | 16 | 55 | 6 | 6 | **84** | — |
| Round 26 | 1 | 12 | 29 | 13 | 1 | **56** | — |
| Round 27 | 0 | 8 | 11 | 16 | 1 | **36** | **25 / 42** |
| Round 28 | 1 | 8 | 14 | 4 | 0 | **27** | **29 / 42** |
| **Round 29** | **2** | **17** | **12** | **7** | **0** | **38** | **24 / 42** (15/16 Slice A CLEAN) |

*(Round 29 caught 4 regressions/incomplete fixes introduced by Round 28's `f90db93` plus deep `ForwardDiff.Dual` extreme-scale/cancellation bugs surfaced by live ForwardDiff 1.5.0 probing.)*

### Cross-Reviewer Triangulation Highlights
- **4-way match:** `R29-H8` (`NegativeBinomialReporting`/`PoissonReporting` subnormal/underflowing `bg` Dual tangent) — Claude `A-L4`, Slice B `B-H1`, Slice C `C-M5`, Live ForwardDiff Probe.
- **3-way match:** `R29-H3` (`remaining_susceptibility_var(Gamma)` `zp == 0.0` `(+Inf)+(-Inf) = NaN`) — Claude `A-L2`, Slice B `B-H2`, Slice C `C-H2`.
- **2-way match:** `R29-H2` (`survival_laplace(Weibull)` `Dual(0, NaN)` on exponent overflow) — Claude `A-L3`, Slice C `C-H1`.
- **2-way match:** `R29-H6` (`_gamma_logq_ad` `z = Inf` & `z = Dual(0, 1e-200)`) — Slice C `C-H5`, Live ForwardDiff Probe.
- **2-way match:** `R29-H9` (`_safe_logcdf(Weibull)` deep left tail returning `-Inf`) — Slice B `B-H3`, Slice C `C-M1`.
- **2-way match:** `R29-H12` (`MultiLayer` zero-hazard crash/firing) — Claude `A-L1`, Slice B `B-H6`.
- **2-way match:** `R29-L5` (`_extract_single_sir_params` `N_dyn < 2` probe) — Slice C `C-L2`, Claude Note #4.

---

## 2. Deduplicated Confirmed Findings (`R29-*`)

### Critical (2)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R29-C1` | `B-C1` | `src/solvers/hybrid.jl` | `f90db93` regression: `_step_chv!` passes `gh_exp = gh_exp_buf` to `_eval_hybrid_hazards!` without reading `gh_exp_buf` in `_total_hybrid_rate`/selection, inflating underflowing hazards by `2^1100+`. |
| `R29-C2` | `B-C2` | `src/solvers/final_size.jl` | `_fs_pressure_reaches_het` fails on `α == Inf` (`frexp(Inf)`) and checks `e <= 0.0` before `λ_v > 0.0`, falsely firing zero-threshold susceptibles under zero pressure. |

### High (17)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R29-H1` | `A-H1` | `src/waning.jl` | `_waning_adapt_gl4` recurses exponentially (`2^40` nodes) when subnormal integrand has panel integral rounding to `0.0` (including via `f90db93` `infectivity` fallback). |
| `R29-H2` | `A-L3`, `C-H1` | `src/laplace.jl` | `f90db93` regression: `survival_laplace(MultiHitThreshold(Weibull), Dual)` returns `Dual(0.0, NaN)` when inner `exp` overflows. |
| `R29-H3` | `A-L2`, `B-H2`, `C-H2` | `src/laplace.jl` | `f90db93` regression: `remaining_susceptibility_var(MultiHitThreshold(Gamma), H)` `zp == 0.0` branch evaluates `(+Inf) + (-Inf) = NaN`; factor `exp(log_h - log(HT))`. |
| `R29-H4` | `C-H3`, Live Probe | `src/laplace.jl` | `effective_hazard(MultiHitThreshold(Gamma))` cancels at large `α`; `inv(θT)` produces `Dual(..., NaN)` for `θ < 1e-154`; `Weibull` `remaining_susceptibility_var` overflows `0 * Inf = NaN`. |
| `R29-H5` | `C-H4` | `src/laplace.jl` | `dwell_laplace(Weibull, s)` returns `+Inf` instead of `0.0` when `s > 0` and `M = -Inf`. |
| `R29-H6` | `C-H5`, Live Probe | `src/diagnostics.jl` | `_gamma_logq_ad` missing `isinf(z_primal)` guard, `z_primal == 0.0` Dual tangent `NaN`, large-`a` cancellation returning positive log-prob, and `z <= a` fallthrough to right-tail Gauss-Laguerre for large Dual `a`. |
| `R29-H7` | `C-H6` | `src/diagnostics.jl` | `_logpdf_ad(Gamma/Erlang, x)` catastrophic cancellation for large shape `k`. |
| `R29-H8` | `A-L4`, `B-H1`, `C-M5`, Live Probe | `src/observations.jl` | `f90db93` incomplete fix: `NegativeBinomialReporting` / `PoissonReporting` `NaN` tangent on subnormal/underflowing `bg` or `ρ*sig`, wrong `bg` tangent on underflow, dropped cross/2nd derivatives. |
| `R29-H9` | `B-H3`, `C-M1` | `src/distributions.jl` | `f90db93` incomplete fix: `_safe_logcdf(Weibull)` returns `-Inf` when `_safe_logccdf` underflows to `-0.0` (and `_safe_logcdf_strict` lacks `Weibull` branch). |
| `R29-H10` | `B-H4` | `src/solvers/hybrid.jl` | Simultaneous drain at `t == t_limit` fires `q_next == Λ[g]` boundary ties BEFORE simultaneous `t_iv == t` (`ScheduledIntervention`) or `t_auto == t` (`Dirac(0)` exits). |
| `R29-H11` | `B-H5` | `src/solvers/hybrid.jl` | `AnalyticInversion` probes PAST `t_end` when `t == t_end`, causing both false firing and missed tied drains at `t_end`. |
| `R29-H12` | `A-L1`, `B-H6` | `src/solvers/discrete.jl` | Missed sibling of `R28-L2`: `MultiLayer` (`_simulate_discrete_network_graph`) drains `gh`/`ogh` when hazard is zero, crashing or firing under zero hazard. |
| `R29-H13` | `B-H7` | `src/solvers/discrete.jl` | Underflowed `Q[i] = e / α == 0.0` bypasses mantissa-exponent check in `_net_disc_reached` and `_hh_disc_reached`. |
| `R29-H14` | `B-H8` | `src/solvers/individual.jl`, `src/solvers/network.jl` | Zero-dwell founder `Dirac(0)` + zero-threshold / `Dirac(Inf)` susceptibility fires infections before founder exits (`∫ I(t) dt = 0`). |
| `R29-H15` | `C-H7` | `src/gradients.jl` | `hybrid_saltation_sensitivity` returns `NaN` via `0.0 * Inf` (default `y0 = 0`) and `(-Inf) + (+Inf)` (same-sign `y0` and `η`). |
| `R29-H16` | `C-H8` | `src/oracles.jl` | `_ball_laplace_bigfloat(LocationScale)` silently returns wrong PMF `[0,...,0,1]` (or crashes for `σ < 0`) when `ρ` uses `Float64` `dwell_laplace` fallback. |
| `R29-H17` | `C-H9` | `src/rare_events.jl` | `_log_dwell_lr` catastrophic cancellation for `Exponential`/`Gamma`/`Erlang` under small explicit tilts. |

### Medium (12)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R29-M1` | `B-M1` | `src/solvers/hybrid.jl` | `elseif !isempty(pool_g.overflow_heaps)` skips strictly crossed overflow agents when regular agent has `q_next == Λ[g]`. |
| `R29-M2` | `B-M2` | `src/solvers/discrete.jl` | `edge_step_hazard_me` underflows tiny `:probability` edge probability to `0.0`. |
| `R29-M3` | `B-M3` | `src/solvers/individual.jl` | Underflowed `q = raw_draw / α == 0.0` (`raw_draw > 0 && isfinite(α)`) not placed in `overflow_heaps`. |
| `R29-M4` | `B-M4` | `src/solvers/individual.jl`, `src/solvers/order_stat.jl` | Missing `if u[u_idx] > 0` guard in terminal severity update causes `0.0 * Inf = NaN` on wide finite `tspan`. |
| `R29-M5` | `B-M5` | `src/solvers/final_size.jl` | `_prior_interval_mass_and_sample` uses raw `cdf`/`ccdf`/`quantile` instead of `_safe_cdf`/`_safe_ccdf`/`_safe_quantile`. |
| `R29-M6` | `B-M6` | `src/classify.jl` | `_dist_support_lo`/`_dist_support_hi` returns `NaN` for degenerate `LocationScale(μ, 0.0, ρ)`. |
| `R29-M7` | `B-M7` | `src/stratify.jl` | Symbolic `mixing` matrix containing independent variable `t` (or species) pushes `t` into `new_ps`. |
| `R29-M8` | `C-M2` | `src/diagnostics.jl` | `_snap_discrete_x(DiscreteNonParametric)` uses `Float64(xi)` instead of `Float64(_primal_f64(xi))`. |
| `R29-M9` | `C-M3` | `src/diagnostics.jl` | `_is_atom_at_ad` falsely flags out-of-bounds/zero-mass points on `Censored` and `DiscreteUnivariateDistribution`. |
| `R29-M10` | `C-M4` | `src/observations.jl` | 100% AD tangent cancellation in `∂ll/∂ϕ` for Negative Binomial when `μ << ϕ`. |
| `R29-M11` | `C-M6` | `src/laplace.jl` | `dwell_laplace(LocationScale, s)` throws `DomainError` when `sf * σ_ls` overflows. |
| `R29-M12` | `C-M7` | `src/laplace.jl` | `laplace_sellke_ode` RK4 overflows `β * I_eff` and `-γ * I` before multiplying by `hs`. |

### Low (7)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R29-L1` | `A-L5` | `src/waning.jl` | `waning_endemic_equilibrium` window search oscillates between too-small and too-large windows; bisect bracket instead. |
| `R29-L2` | `A-L6` | `src/waning.jl` | `_waning_asymptotic_sus` fixed `1.0` floor in `1e-12 * max(1.0, abs(vk))` causes false "not endemic". |
| `R29-L3` | `B-L1` | `src/laplace.jl` | `survival_laplace(MultiHitThreshold(Gamma/Weibull), Dual(0.0, 1.0))` drops `-Inf` derivative at `H = 0` when `0 < α < 1`. |
| `R29-L4` | `C-L1` | `src/experimental.jl` | `_dsa_survival_curve_internal` overflows `rate_scale` to `Inf`. |
| `R29-L5` | `C-L2`, A-Note #4 | `src/rare_events.jl` | `_extract_single_sir_params` extracts `β / 2` when `N_dyn < 2` (missed sibling of `deterministic.jl`). |
| `R29-L6` | `C-L3` | `src/gradients.jl` | `auxiliary_path_gradient` fallback `k_star = 1` on 1-ULP rounding mismatch can fire a zero-derivative/disabled reaction. |
| `R29-L7` | `C-L4` | `src/inference_ncp.jl` | Unscaled variance sums in `_summarize_ncp` and `ncp_smc` overflow/underflow on extreme-scale priors. |
