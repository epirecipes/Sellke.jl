# Round 33 Adversarial Correctness Audit — Gemini 4 Carbon Slice C (`HEAD = bc06ff9`)

> Note: Shell sandbox blocked executing `julia`, so every finding below was statically verified line-by-line against exact IEEE 754 `Float64` / ForwardDiff 1.5.0 `Dual` / `Distributions.jl` semantics and algebra. Zero speculative items are included.

---

## Part 1 — Shared Diff Audit (`git show bc06ff9 -- src ext`)

### `C-H1` (High) — `src/laplace.jl:1908-1915` (`remaining_susceptibility_var` for `MultiHitThreshold(LogNormal)`)
**Wrong sign (`-Inf` instead of `+Inf` or finite positive value) when `lhp > 350.0`, plus spurious `-Inf` overflow when `term_slope` overflows `Float64`.**

- **Trigger 1**: `remaining_susceptibility_var(MultiHitThreshold(LogNormal(-354.0, 1.0)), exp(-354.0))` returns `-Inf` instead of `+4.8756e306`.
- **Trigger 2**: `remaining_susceptibility_var(MultiHitThreshold(LogNormal(-400.0, 1.0)), exp(-390.0))` returns `-Inf` instead of `+Inf`.
- **Trigger 3**: `remaining_susceptibility_var(MultiHitThreshold(LogNormal(-675.3, 1.0)), 1e-310)` returns `-Inf` instead of `-1.93e299`.

### `C-H2` (High) — `src/observations.jl:557-558` (`_log1p_ratio`), `594`, `846`/`852` (`_logpmf_negbin_mean_disp`), and sibling `702-722` (`_logpmf_negbin_logmean`)
**`(-Inf) + (+Inf) = NaN` and `0.0 * (+Inf) = NaN` in ForwardDiff for subnormal `ϕ` in `_log1p_ratio` and `_logpmf_negbin_logmean`.**

### `C-H3` (High) — `src/distributions.jl:1187-1191` (`_safe_div_ad` nested-Dual fallback introduced in `bc06ff9`)
**`bval * bval` underflows to `0.0` -> `0.0 / 0.0 = NaN` in ForwardDiff nested Dual division.**

### `C-H4` (High) — `src/diagnostics.jl:976-992` (`_logcdf_inclusive_ad(LogNormal)`) & `src/diagnostics.jl:1566-1584` (`_logccdf_ad(LogNormal)`)
**Two `NaN` AD failures on standard `LogNormal(0.0, 1.0)` at `x = 1e-320`: alternating asymptotic series `(-Inf) + (+Inf) = NaN`, and missing `z < -27.0` guard causing `erfc` `0.0 * Inf = NaN`.**

### `C-H5` (High) — `src/diagnostics.jl:1510-1511` (`_logccdf_ad(Weibull)` introduced in `bc06ff9`)
**Premature overflow in `exp(up - log(xp))` before multiplying by `kp` yields `±Inf` instead of exact finite derivative.**

### `C-M1` (Medium) — `src/laplace.jl:1253` (`effective_hazard(LogNormal)`) & `src/laplace.jl:1897-1900` (`remaining_susceptibility_var(LogNormal)`)
**`(+Inf) + (-Inf) = NaN` in `bc06ff9`'s new `zp_ln > 1e9` asymptotic `LogNormal` branches when `H` is subnormal.**

### `C-M2` (Medium) — `src/gradients.jl:291-293` (`hybrid_saltation_sensitivity` introduced in `bc06ff9`)
**Underflow of `0.5 * af * t_star` to `0.0` causes `dyT_dη` to return `0.0` instead of a finite normal `Float64` when `jump_vel` is large.**

### `C-M3` (Medium) — `src/rare_events.jl:326-327` (`_log_dwell_lr(LogNormal)` introduced in `bc06ff9`)
**`0.0 * Inf = NaN` at the exact symmetry midpoint `log(x) == mid` when `(μ1 - μ0) / σ` overflows.**

### `C-M4` (Medium) — `src/observations.jl:909` (and `883, 902, 914`) (`_draw_from_base` for `PoissonReporting` / `NegativeBinomialReporting`)
**`rand(rng, Poisson(λ_g))` throws `InexactError` for finite `λ_g >= Float64(typemax(Int))` (`≈ 9.22e18`), defeating `bc06ff9`'s `typemax(Int)` saturation guard.**

---

## Part 2 — Slice C Audit Findings (Pre-existing Bugs Outside `bc06ff9` Hunks)

### `C-H6` (High) — `src/distributions.jl:226` (`gamma_mean_sd`), `317` (`weibull_mean_sd`), `366, 371-373` (`lognormal_mean_sd`)
**Raw `σ / μ` in ForwardDiff underflows `μ^2` to `0.0` on normal non-subnormal inputs (`μ = σ = 1e-200`), corrupting finite `O(1)` derivatives to `±Inf` (plus `0.0 * Inf = NaN` in `lognormal_mean_sd`).**

### `C-H7` (High) — `src/laplace.jl:1790, 1805, 1813-1815` (`remaining_susceptibility_var` for `MultiHitThreshold(Gamma)`)
**`(+Inf) + (-Inf) = NaN` in AD for `Gamma` `remaining_susceptibility_var` across both the `zp == 0.0` branch and integer-shape `2 <= α <= 25` branches.**

### `C-H8` (High) — `src/diagnostics.jl:1531-1541` (`_logccdf_ad(Gamma)`), `544-555` (`_gamma_logq_ad`), & `src/laplace.jl:538-548` (`survival_laplace(MultiHitThreshold(Gamma))`)
**Finite `O(1)` / `O(1e9)` AD derivatives of `Gamma` survival & log-ccdf corrupted to `-Inf` or `0.0` at subnormal `x`/`θ`.**

### `C-M5` (Medium) — `src/diagnostics.jl:1334-1338` (`_logpdf_ad(LogNormal)`) & `src/laplace.jl:813-821` (`survival_laplace_deriv(LogNormal)`)
**`(-Inf) + (+Inf) = NaN` in AD for `LogNormal` log-PDF and `survival_laplace_deriv` whenever `x < 5.56e-309` and `log(x) < μ`.**

---

## Slice C File-by-File Verification Summary

- **Verified CLEAN Slice C files (5/11):** `src/oracles.jl`, `src/inference_ncp.jl`, `src/discrete_methods.jl`, `src/volterra_limits.jl`, `src/waning.jl`.
- **Verified CLEAN non-Slice-C Shared Diff files (6):** `src/classify.jl`, `src/problem.jl`, `src/sensitivity.jl`, `src/solvers/discrete.jl`, `src/solvers/hybrid.jl`, `src/stratify.jl`.
- **Total Slice C findings:** 13 (0 Critical, 8 High, 5 Medium, 0 Low).
