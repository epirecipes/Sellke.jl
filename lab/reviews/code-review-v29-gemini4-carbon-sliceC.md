# Round 29 Adversarial Correctness Audit Report — Slice C & Shared Diff `f90db93`

**Target:** `Sellke.jl` at `HEAD = f90db93` (`Fix all 27 confirmed bugs from Round 28 triangulated audit`)
**Scope:** Shared diff `git show f90db93 -- src ext` + all 11 Slice C files (`diagnostics.jl`, `distributions.jl`, `experimental.jl`, `gradients.jl`, `inference_ncp.jl`, `laplace.jl`, `noise.jl`, `observations.jl`, `oracles.jl`, `rare_events.jl`, `sensitivity.jl`).
**Verification:** Every numerical counterexample below was verified against exact IEEE-754 Float64 arithmetic (`python3`) and line-accurate manual tracing of Julia / `ForwardDiff.Dual` / `Distributions.jl` semantics.

---

## Executive Summary

- **Total Confirmed Bugs:** **20** (**9 High**, **7 Medium**, **4 Low**; 0 Critical, 0 Doc)
- **Clean Slice C Files:** **`src/noise.jl`** (`CLEAN`), **`src/sensitivity.jl`** (`CLEAN`)
- **Shared Diff `f90db93` Verification:**
  - **2 direct regressions introduced by `f90db93`:** `src/laplace.jl:489-497` (`Weibull` AD `NaN` tangent on exponent overflow) and `src/laplace.jl:1452-1459` (`Gamma` `zp == 0.0` `(+Inf) + (-Inf) = NaN`).
  - **3 incomplete fixes in `f90db93`:** `src/distributions.jl:797-803` (`Weibull` `_safe_logcdf` deep left tail breaks left-truncated `Weibull`), `src/observations.jl:867-869, 897-898` (`bg_T / max(_primal_val(prod_k), nextfloat(0.0))` wrong tangent on underflow + dropped cross/2nd derivatives), and `src/diagnostics.jl:827-835` (`DiscreteUnivariateDistribution` `_is_atom_at_ad` flags zero-mass atoms).
  - **4 missed siblings of `f90db93` fixes:** `src/diagnostics.jl:750` (`_snap_discrete_x` missing `_primal_f64`), `src/laplace.jl:1972-2011` (`laplace_sellke_ode` RK4 overflow — sibling of `R28-H8`), `src/experimental.jl:238-241` (`_dsa_survival_curve_internal` `rate_scale` overflow — sibling of `R28-H8`), and `src/rare_events.jl:639-647` (`_extract_single_sir_params` `N_dyn < 2` probe — sibling of `src/deterministic.jl:288-314`).

---

## Confirmed Findings

### High Severity

#### [H1] `src/laplace.jl:489-497` (`f90db93` REGRESSION) — `survival_laplace(MultiHitThreshold(Weibull), H)` produces `Dual(0.0, NaN)` on exponent overflow
- For `Weibull(2.0, 1.0)` at `H = Dual(1e200, 1.0)`, `u = α * _log_ratio_near(H, θ) = 921.034 > 709.78`, so `exp(u)` overflows to `Dual(Inf, Inf)` and `exp(-Dual(Inf, Inf))` produces `Dual(0.0, 0.0 * -Inf = NaN)`.

#### [H2] `src/laplace.jl:1452-1459` (`f90db93` REGRESSION) — `remaining_susceptibility_var(MultiHitThreshold(Gamma), H)` evaluates `(+Inf) + (-Inf) = NaN` in `zp == 0.0` branch
- For `Gamma(0.1, 1e200)` at `H = 1e-200`, `term_lin = +Inf` and `term_sq = -Inf`, so `term_lin + term_sq + term_th = NaN` instead of `+Inf`.

#### [H3] `src/laplace.jl:961-965` — `effective_hazard(MultiHitThreshold(Gamma), H)` catastrophic cancellation for large shape `α`
- For `Gamma(1e16, 1.0)` at `H = 1e16`, `(α - 1)*log(z) - z - loggamma(α)` cancels completely to `0.0` (exact `-19.342`), returning `2.0` instead of `7.98e-9`.

#### [H4] `src/laplace.jl:2400-2403` — `dwell_laplace(Weibull, s)` returns `+Inf` instead of `0.0` when `s > 0` and `M = -Inf`
- `if !isfinite(M) || M > 715.0; return Inf` returns `Inf` when `M == -Inf` (e.g., `Weibull(2.0, Inf), s = 1.0` or `Weibull(1e307, 1e10), s = 1e307`), instead of `0.0`.

#### [H5] `src/diagnostics.jl:530-600` — Three numerical/AD defects in `_gamma_logq_ad`
1. Missing `isinf(z_primal)` guard causes Lentz CF non-convergence error (`a <= 400`) or `NaN` (`a > 400`).
2. Catastrophic cancellation in `-zz + (aa - 1)*log(zz) - loggamma(aa)` at line 598 returns positive log-probability `+19.33` for `a = 1e20, z = 1e20 + 4e11`.
3. Invalid fallthrough to right-tail Gauss-Laguerre when `z <= a` for large Dual `a` (`a = Dual(1e35, 1.0)`).

#### [H6] `src/diagnostics.jl:1209` — `_logpdf_ad(Gamma/Erlang, x)` catastrophic cancellation for large shape `k`
- For `Gamma(1e16, 1e-16)` at `x = 1.0`, returns `0.0` instead of `17.501742`.

#### [H7] `src/gradients.jl:173-180, 228-243` — `hybrid_saltation_sensitivity` returns `NaN` for `dt_star_dη` (even at default `y0 = 0.0`) and `dyT_dη`
1. `y0f * Q_over_hdot = 0.0 * Inf = NaN` when `Q_over_hdot` overflows and `y0 == 0.0`.
2. Same-sign `y0` and `η` causes `(-Inf) + (+Inf) = NaN` in both `dt_star_dη` and `dyT_dη` because `Q_over_hdot` is not factored as `(y0 - a/k) * Q_over_hdot`.

#### [H8] `src/oracles.jl:830-831` — `_ball_laplace_bigfloat(LocationScale)` silently returns wrong final-size PMF (or crashes) when `ρ` uses the `Float64` `dwell_laplace` fallback
- `LocationScale(-5000.0, 1.0, Uniform(5000.0, 5001.0))` multiplies `BigFloat(exp(+θ*5000)) * BigFloat(0.0) == 0.0`, silently returning `[0, ..., 0, 1]`; reflected `σ < 0` gives `Inf` crash.

#### [H9] `src/rare_events.jl:277, 282` — `_log_dwell_lr` catastrophic cancellation for `Exponential` / `Gamma` / `Erlang` under small explicit tilts
- `(x / θ0) - (x / θ1)` and `α * log(θ1 / θ0)` cancel completely for `Gamma(1e20, 1e-20)` with `tilt = 1e5`, returning `-3665.70` instead of `-4.37e-11`.

---

### Medium Severity

#### [M1] `src/distributions.jl:797-803, 956-957` (`f90db93` INCOMPLETE FIX) — `_safe_logcdf(Weibull, t)` returns `-Inf` on deep left tails, breaking left-tail truncated `Weibull` (and `_safe_logcdf_strict` lacks `Weibull` branch)
#### [M2] `src/diagnostics.jl:750` (`f90db93` MISSED SIBLING) — `_snap_discrete_x` crashes on `ForwardDiff.Dual` `DiscreteNonParametric` support (`Float64(xi)` missing `_primal_f64`)
#### [M3] `src/diagnostics.jl:793-803, 827-835` — `_is_atom_at_ad` falsely flags out-of-bounds/zero-mass points on `Censored` and `DiscreteUnivariateDistribution`
#### [M4] `src/observations.jl:623-624, 698-702` — 100% AD tangent cancellation in `∂ll/∂ϕ` for Negative Binomial when `μ << ϕ`
#### [M5] `src/observations.jl:867-869, 897-898` (`f90db93` INCOMPLETE FIX) — `bg_T / max(_primal_val(prod_k), nextfloat(0.0))` yields wrong `bg` tangent on underflow and drops cross/2nd derivatives
#### [M6] `src/laplace.jl:2443` — `dwell_laplace(LocationScale, s)` throws `DomainError` when `sf * σ_ls` overflows
#### [M7] `src/laplace.jl:1972-2011` (`f90db93` MISSED SIBLING of `R28-H8`) — `laplace_sellke_ode` RK4 overflows `β * I_eff` and `-γ * I` before multiplying by `hs`

---

### Low Severity

#### [L1] `src/experimental.jl:238-241` (`f90db93` MISSED SIBLING of `R28-H8`) — `_dsa_survival_curve_internal` overflows `rate_scale` to `Inf`
#### [L2] `src/rare_events.jl:639-647` (`f90db93` MISSED SIBLING of `src/deterministic.jl:288-314`) — `_extract_single_sir_params` extracts `β / 2` when `N_dyn == 1`
#### [L3] `src/gradients.jl:970-995` — `auxiliary_path_gradient` fallback `k_star = 1` can fire a zero-derivative/disabled reaction on 1-ULP rounding mismatch
#### [L4] `src/inference_ncp.jl:605-606, 1369-1371` — Unscaled variance sums overflow to `Inf` (or underflow to `0.0`) on extreme-scale priors

---

## File-by-File Verdict Table

| Target | Verdict | Confirmed Findings |
|---|---|---|
| `git show f90db93` (shared diff) | **ISSUES FOUND** | 2 regressions (`H1`, `H2`), 3 incomplete fixes (`M1`, `M3`, `M5`), 4 missed siblings (`M2`, `M7`, `L1`, `L2`) |
| `src/diagnostics.jl` | **BUGS FOUND** | `H5`, `H6`, `M2`, `M3` |
| `src/distributions.jl` | **BUGS FOUND** | `M1` |
| `src/experimental.jl` | **BUGS FOUND** | `L1` |
| `src/gradients.jl` | **BUGS FOUND** | `H7`, `L3` |
| `src/inference_ncp.jl` | **BUGS FOUND** | `L4` |
| `src/laplace.jl` | **BUGS FOUND** | `H1`, `H2`, `H3`, `H4`, `M6`, `M7` |
| `src/noise.jl` | **CLEAN** | None |
| `src/observations.jl` | **BUGS FOUND** | `M4`, `M5` |
| `src/oracles.jl` | **BUGS FOUND** | `H8` |
| `src/rare_events.jl` | **BUGS FOUND** | `H9`, `L2` |
| `src/sensitivity.jl` | **CLEAN** | None |

---

## Non-Bug Performance / Hygiene Notes

1. `src/solvers/discrete.jl:3581`: `nextfloat(floatmax(Float64)) === Inf` removes `i_top` from `gh` without inserting into `ogh`.
2. `src/diagnostics.jl:534`: `zz <= 0 && return zero(T)` drops tangent when `a == 1.0` and `z = x / θ` underflows to `Dual(0.0, 1e-200)`.
3. `src/oracles.jl:490, 728`: unscaled `<= 1e-5` zero-sum check needlessly escalates precision on huge `dpmf`.
4. `src/oracles.jl:858`: `ball_final_size_exact` does not check `isfinite(β) && isfinite(N)`.
5. `src/rare_events.jl:346`: `_summarize_rare_estimates` treats `lmax == +Inf` identically to `lmax == -Inf`.
6. `src/gradients.jl:52`: `local_event_sensitivities` does not validate `isfinite(eps) && eps > 0.0`.
