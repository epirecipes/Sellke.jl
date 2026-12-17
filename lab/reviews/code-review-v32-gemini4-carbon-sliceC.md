# Round 32 Adversarial Correctness Audit — Shared Diff (`6bc62c9`) & Slice C

**Commit audited:** `6bc62c9` (`HEAD`)  
**Reviewer:** Gemini 4 Carbon (Slice C + Shared Diff `6bc62c9`)  
**Findings summary:** **13 confirmed bugs** (**8 High**, **5 Medium**; **0 Critical**, **0 Low**), including 3 regressions and 2 missed siblings in `6bc62c9`.  
**Clean Slice C files:** `src/oracles.jl`, `src/inference_ncp.jl`, `src/volterra_limits.jl`.

---

## High-Severity Findings

### `C-H1` (`High`): `iszero(Dual(0, 1)) === true` silently drops zero-primal `ForwardDiff.Dual` weights in `_logsumexp_weighted`, `MixtureModel`, and `@branch`/`:composite` likelihoods
- **Location:** `src/diagnostics.jl:1397, 1564, 1742, 1778, 1790, 2134, 2148, 2174, 2214, 2302, 2306, 2317, 2328`
- **Failure:** `iszero(Dual(0.0, 1.0)) === true` skips zero-primal Dual weights, returning `-1.0` instead of `exp(-0.5) - 1.0 ≈ -0.3935` for `MixtureModel([Exponential(1), Exponential(2)], [p, 1-p])` at `p = 0`.
- **Minimal fix:** Replace `iszero(w)` skips on potentially-Dual weights with `(w isa Union{AbstractFloat, Integer} && _primal_f64(w) == 0.0)`, and guard `exp(lcs[j] - m) > 709.78` via `_scale_partials_safe`.

### `C-H2` (`High`): AD `NaN` in `_logpdf_ad` / `_logccdf_ad` for `Exponential`, `Weibull`, and `Gamma` (missed siblings of `6bc62c9`)
- **Location:** `src/diagnostics.jl:1226, 1255-1256, 1287, 1444`
- **Failure:** Subnormal `θ` in `Exponential` `_logpdf_ad`, `Weibull` overflow zero-partial `NaN` in `_logpdf_ad`/`_logccdf_ad`, and `Gamma`/`Weibull` `k = 1` subnormal `x` `0 * Inf = NaN`.
- **Minimal fix:** Add `_safe_log_ad`/`_safe_div_ad` + `_dual_has_inf(log_θ) || _dual_has_inf(log_x)` analytic branch and `u > 709.78` `_scale_partials_safe` guard.

### `C-H3` (`High`): `weibull_mean_cv` calls `Base.ldexp` directly on `ForwardDiff.Dual`, throwing `MethodError`
- **Location:** `src/distributions.jl:288, 303`
- **Failure:** `ForwardDiff.derivative(μ -> Distributions.shape(weibull_mean_cv(μ, 1e-5)), 5.0)` throws `MethodError: no method matching ldexp(::ForwardDiff.Dual, ::Int64)`.
- **Minimal fix:** Replace with `_safe_div_ad(one(T), inv_kT)` / `_safe_div_ad(one(T), kT)`.

### `C-H4` (`High`, Regression in `6bc62c9`): `hybrid_saltation_sensitivity` returns `dyT_dη = NaN` instead of `0.0` when `dt_star_dη == 0.0`
- **Location:** `src/gradients.jl:264-275`
- **Failure:** `hybrid_saltation_sensitivity(1e100, 0.0, 1.0, 0.0, 1e200, 0.0, 2.0; y0 = -1e100, T = 10.0)` falls into `-(term1 + term2) = -((-Inf) + (+Inf)) = NaN` instead of `0.0`.
- **Minimal fix:** Compute `y_avg = y0f + 0.5 * af * t_star` (with `_signed_log_add` if overflowed) before scaling by `jump_vel * t_star`.

### `C-H5` (`High`): `iszero(Dual(0, 1)) === true` breaks `ForwardDiff` derivatives in `excess_degree_pgf`, `effective_hazard`, and `remaining_susceptibility_var` for `DegreePGF(DiscreteNonParametric)`
- **Location:** `src/laplace.jl:1021, 1307, 1557`
- **Failure:** `iszero(Dual(0.0, 1.0)) === true` skips zero-primal Dual weights in `DegreePGF(DiscreteNonParametric)`.
- **Minimal fix:** Replace `iszero(psi)` skips with `(psi isa Union{AbstractFloat, Integer} && _primal_f64(psi) <= 0.0)`.

### `C-H6` (`High`, Missed sibling in `6bc62c9`): `_log_affine_mean_ad` produces `NaN` when one factor is `0.0` and the other is a subnormal `Dual`
- **Location:** `src/observations.jl:645-648`
- **Failure:** `_ldexp_ad(Dual(1e-320, 1.0), 1063) * Dual(0.0, 0.0)` computes `Inf * 0.0 = NaN`.
- **Minimal fix:** Clamp/split shifts to `[-1020, 1020]` without shifting subnormal factor up by `> 1020`.

### `C-H7` (`High`): `_log1p_ratio` / `_phi_log1p_ratio` produce wrong-sign `±Inf` or `NaN` derivatives for `NegativeBinomialReporting` at subnormal `ϕ`
- **Location:** `src/observations.jl:550-571, 763`
- **Failure:** At `μ = ϕ = 1e-320, y = 0`, `μf / ϕf` overflows partial to `-Inf`, returning `+Inf` instead of `-log(2) + 0.5 ≈ -0.1931` (and `NaN` when `r_p < 1e-3`).
- **Minimal fix:** Rescale `μf` and `ϕf` symmetrically via `ldexp(1.0, clamp(-e_max, -1020, 1020))` or compute exact scale-invariant partials directly when `ϕp < 1e-150 || ϕp > 1e150`.

### `C-H8` (`High`, Regression in `6bc62c9`): `waning_endemic_equilibrium` crashes with `ArgumentError` (non-bracketing interval) when `μ_τ >> T_R(β)`
- **Location:** `src/waning.jl:1031-1046`
- **Failure:** `waning_endemic_equilibrium(0.1, Exponential(1e18), ExponentialWaning(1.0))` rounds `log_res(hi) > 0.0`, crashing `Roots.Brent()`.
- **Minimal fix:** Define `log_res_u(u) = (log_β - u) - (tr <= μ_τ ? log1p(tr / μ_τ) : (log(tr) - log(μ_τ) + log1p(μ_τ / tr)))`.

---

## Medium-Severity Findings

### `C-M1` (`Medium`, Introduced in `6bc62c9`): `_dist_support_lo_in` / `_dist_support_hi_in` misses exact discrete boundary atoms under `Truncated(LocationScale(...))`
- **Location:** `src/classify.jl:1328-1347, 1412-1431`
- **Failure:** `truncated(LocationScale(0.1, 0.3, DiscreteNonParametric([0, 1], [0.5, 0.5])), 0.4, 0.5)` returns empty support `Inf` because `(0.4 - 0.1)/0.3 > 1.0`.
- **Minimal fix:** Adjust `sub_lo`/`sub_hi` via `prevfloat`/`nextfloat` against exact forward `lo_b <= μ_ls + σ_ls * u <= hi_b`.

### `C-M2` (`Medium`): `LogNormal` `_logcdf_inclusive_ad` and `_logccdf_ad` return `NaN` derivative for `z > 1e154`
- **Location:** `src/diagnostics.jl:971-979, 1491-1501`
- **Failure:** `inv(T(2.0) * z * z)` overflows to `inv(Inf)` -> `NaN` partial.
- **Minimal fix:** Return `_scale_partials_safe(-Inf, z, -Inf)` for `_primal_f64(z) > 1e153` and omit `inv(2*z^2)` for `> 1e9`.

### `C-M3` (`Medium`): `remaining_susceptibility_var` for `MultiHitThreshold(Weibull/Gamma)` produces `0 * Inf = NaN` in `∂/∂H` at `α = 1.0` with subnormal `H`
- **Location:** `src/laplace.jl:1623-1632, 1705-1714`
- **Failure:** At `α = 1.0, H = 1e-320`, `(αT - 1) * exp(log_mag)` multiplies `0.0 * (-Inf) = NaN` in `∂/∂H` (true derivative `0.0`).
- **Minimal fix:** When `αp == 1.0 && !_is_nested_dual(αT)`, return `_scale_partials_safe(0.0, αT, -exp(l0))`.

### `C-M4` (`Medium`): `_draw_from_base(NegativeBinomialReporting, ...)` throws `DomainError` when `μ / ϕ` underflows to `0.0` or overflows to `Inf`
- **Location:** `src/observations.jl:869-876`
- **Failure:** `Gamma(ϕ, μ / ϕ)` throws `DomainError` when `μ = 1e-320, ϕ = 1e5` (`μ / ϕ = 0.0`) or `μ = 1e300, ϕ = 1e-20` (`μ / ϕ = Inf`).
- **Minimal fix:** Route `μ / ϕ == 0.0` to `Poisson(μ)`, and for `isinf(μ / ϕ)` draw `g = rand(rng, Gamma(ϕ, 1.0))` and scale in log-space.

### `C-M5` (`Medium`, Introduced in `6bc62c9`): `_log_dwell_lr` for `LogNormal` overflows/underflows `σ * σ` and `μ0 + μ1`, returning `NaN`
- **Location:** `src/rare_events.jl:318-326`
- **Failure:** `LogNormal(0, 1e200)` / `LogNormal(0, 1e-200)` yields `Inf/Inf = NaN` or `0/0 = NaN` instead of `+0.5`.
- **Minimal fix:** `-((log(x) - (0.5 * μ0 + 0.5 * μ1)) / σ) * ((μ1 - μ0) / σ)`.

---

## File-by-File Verdict Table

| Target | Status | Findings |
|---|---|---|
| Shared Diff (`6bc62c9`) | **ISSUES FOUND** | `C-H2`, `C-H4`, `C-H6`, `C-H8`, `C-M1`, `C-M5` |
| `src/classify.jl` | **1 Medium** | `C-M1` |
| `src/distributions.jl` | **1 High** | `C-H3` |
| `src/diagnostics.jl` | **2 High, 1 Medium** | `C-H1`, `C-H2`, `C-M2` |
| `src/laplace.jl` | **1 High, 1 Medium** | `C-H5`, `C-M3` |
| `src/observations.jl` | **2 High, 1 Medium** | `C-H6`, `C-H7`, `C-M4` |
| `src/gradients.jl` | **1 High** | `C-H4` |
| `src/oracles.jl` | **CLEAN** | — |
| `src/rare_events.jl` | **1 Medium** | `C-M5` |
| `src/inference_ncp.jl` | **CLEAN** | — |
| `src/volterra_limits.jl` | **CLEAN** | — |
| `src/waning.jl` | **1 High** | `C-H8` |
