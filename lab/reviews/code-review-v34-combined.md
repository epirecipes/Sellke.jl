# Round 34 Combined Triangulated Correctness Audit (`HEAD = 06afb9c`)

**Date:** 2026-12-17  
**Baseline commit:** `06afb9c` (`Fix all 22 confirmed bugs from Round 33 triangulated audit (+ 2 companion fixes)`)  
**Panel (disjoint 3-slice partition of all 42 `src/` + `ext/` files + full shared diff `06afb9c` + Parent Live Julia 1.13.4 / ForwardDiff 1.5.0 Probe):**
- **Gemini 4 Carbon — Slice A** (`code-review-v34-gemini4-carbon-sliceA.md`, 16 files, **15/16 CLEAN**, **7/7 extensions CLEAN**) + shared diff: 8 findings (0C / 4H / 4M / 0L)
- **Gemini 4 Carbon — Slice B** (`code-review-v34-gemini4-carbon-sliceB.md`, 15 files, **13/15 CLEAN**, incl. `discrete.jl`, `final_size.jl`, `network.jl` CLEAN) + shared diff: 9 findings (0C / 6H / 3M / 0L)
- **Gemini 4 Carbon — Slice C** (`code-review-v34-gemini4-carbon-sliceC.md`, 11 files, **5/11 CLEAN** + 2 non-diff CLEAN) + shared diff: 14 findings (2C / 9H / 2M / 1L)
- **Parent Live Julia 1.13.4 + ForwardDiff 1.5.0 Probe:** Joint `(c*t, t)` + multi-slot `FD.gradient` + 2nd-order NB sweeps independently caught `R34-H8`, `R34-H1` (`LogNormal(-675.3, 1.0)` at `H = 1e-310`), and 2nd-order `NBRep ∂ϕ²` at `ϕ = 1e-320`.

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
| Round 33 | 0 | 12 | 9 | 1 | 0 | **22** | **31 / 42** |
| **Round 34** | **2** | **11** | **6** | **1** | **0** | **20** | **33 / 42** |

---

## 2. Deduplicated Confirmed Findings (`R34-*`)

### Critical (2)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R34-C1` | `A-H1`, `C-C1` | `src/diagnostics.jl` | `06afb9c` regression: `_gamma_logq_ad` large-`z` branch subtracts an extra `_safe_log_ad(zz)` from `_stirling_log_poisson_pdf_ad(aa, zz)` for `a > 100`. |
| `R34-C2` | `A-H2`, `B-H1`, `C-C2` | `src/diagnostics.jl` | `06afb9c` regression: `_combine_ratio_partials_2` zeroes non-dominant finite/infinite partials (1D & multi-slot) and retains primals in `comb`; fix via slot-by-slot log-space combination with stripped primals. |

### High (11)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R34-H1` | `A-H3`, `B-H5`, `C-H3`, Live Probe | `src/laplace.jl` | `MultiHitThreshold(LogNormal)` `remaining_susceptibility_var` & `effective_hazard`: `1 + z/σ - Hh` gives `(+Inf)-(+Inf)=NaN` in pure `Float64` (fix via `1 + (z - m(z))/σ`); `np == 0` `t1 + t2` gives `NaN`; subnormal `H` `lp - lc`/`lh - lh_x` & coupled `(H, μ)` give `NaN`. |
| `R34-H2` | `A-H4` | `src/{laplace,diagnostics}.jl` | `survival_laplace_deriv(LogNormal)` & `_logpdf_ad(LogNormal)` overflow `zp_ln / σ_ln_p` in linear space before log-space combination, corrupting finite `∂/∂H`, `∂/∂μ`, `∂/∂σ`. |
| `R34-H3` | `B-H2` | `src/diagnostics.jl` | Catastrophic cancellation in `log_pdf_z - logq0` in `_logccdf_ad(Gamma)` for `zp > 1e16` loses factor `zp`. |
| `R34-H4` | `B-H3`, `C-H4` | `src/distributions.jl` | `_safe_div_ad` nested-Dual fallback zeroes 2nd derivatives when `|bp| < 3.7e-301` or `|bp| > 2.7e300` even when `b * s_lin` has finite partials. |
| `R34-H5` | `A-M1`, `B-H4`, `C-H2` | `src/laplace.jl` | `survival_laplace(MultiHitThreshold{Gamma})` drops `∂S/∂α` when `zp == 0.0`. |
| `R34-H6` | `C-H1` | `src/{diagnostics,laplace}.jl` | Missed Weibull sibling of Gamma `k == 1, z == 0` fix (`ez == 0.0` zeroes `-1/λ` derivative). |
| `R34-H7` | `C-H5` | `src/laplace.jl` | `effective_hazard` & `remaining_susceptibility_var` (`MultiHitThreshold{Gamma}`) omit `1/Q(α, z)` when `zp == 0.0` and `α * log(H/θ)` is O(1) (124× error in plain `Float64`). |
| `R34-H8` | `C-H6`, Live Probe | `src/laplace.jl` | `remaining_susceptibility_var(MultiHitThreshold{Weibull})` uses separate `_scale_partials_safe` calls instead of `_combine_ratio_partials_2`, yielding `NaN` on joint `(H, θ)`. |
| `R34-H9` | `C-H7` | `src/diagnostics.jl` | `_gamma_logq_ad` small-`a`, small-`z` branch yields `(-Inf) + (+Inf) = NaN` on subnormal `z`. |
| `R34-H10` | `C-H8` | `src/diagnostics.jl` | `_logccdf_ad(Weibull)` returns `zero(T)` when `ez == 0.0`, wiping finite derivatives. |
| `R34-H11` | `C-H9` | `src/rare_events.jl` | Tilted `LogNormal` dwell underflow to `τ = 0.0` causes `NaN` (`lp_rb + log_w`) or silent `prob = 0.0` (`!isfinite(lmax)`) in `rare_event_final_size`. |

### Medium (6)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R34-M1` | `B-H6`, `B-M2` | `src/solvers/hybrid.jl` | Missed siblings of `discrete.jl` overflow fix in `hybrid.jl` Markov `:probability` carry/reactivation and `old_sp.total_rate / new_sp.total_rate` rate-ratio overflow/underflow. |
| `R34-M2` | `A-M2` | `src/diagnostics.jl` | Catastrophic cancellation in `max(1e-300, 1.0 - p0)` in `_logccdf_ad(Gamma)` (use `-expm1(lp_p)`). |
| `R34-M3` | `A-M3` | `src/laplace.jl` | `remaining_susceptibility_var(MultiHitThreshold{Gamma})` drops `e^{-z}` and `O(z)` `∂(fac0)/∂H` terms in tiny-`z` branch. |
| `R34-M4` | `B-M1`, `C-M1`, Live Probe | `src/observations.jl` | `_logpmf_negbin_logmean` adds opposite-sign `±Inf` partials when `μ` & `ϕ` co-vary at subnormal scale; `_phi_log1p_ratio` 2nd-order `∂²/∂ϕ²` at subnormal `ϕ = 1e-320` yields `NaN`. |
| `R34-M5` | `C-M2` | `src/diagnostics.jl` | `LogNormal` `_logcdf_inclusive_ad`/`_logccdf_ad` `-27.0` cutoff regresses finite derivatives in `(-27.29, -27.0)` to `0.0`. |
| `R34-M6` | `A-M4`, `B-M3` | `src/{convert,lowrank_epn}.jl` | `_chain_binomial_step!` `Poisson(lam)` crashes with `InexactError` for `lam >= 9e18`; `GammaLinearTraits(1e-310)` overflows `1 / sus_shape` to `Inf` and crashes with `DomainError(NaN)`. |

### Low (1)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R34-L1` | `C-L1` | `src/waning.jl` | `ExponentialWaning` 2-term Taylor cutoff at `wa = 1e-4` loses ~7 digits with `1.66e-9` jump; upgrade to 4-term Horner polynomial. |
