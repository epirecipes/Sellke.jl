# Round 32 Adversarial Correctness Audit — Shared Diff (`6bc62c9`) & Slice A (16 files)

**Target:** `Sellke.jl` at `HEAD = 6bc62c9`  
**Reviewer:** Gemini 4 Carbon (Slice A + Shared Diff `6bc62c9`)  
**Summary:** **8 findings** (4 High, 3 Medium, 1 Low), all in the Shared Diff (`6bc62c9`) and its direct siblings; **all 16 Slice A files are CLEAN**.

---

## Part 1: Shared Diff Findings (`6bc62c9`)

### `A-H1` (High) — Regression in `6bc62c9`: `_CHVStop` ignores `t_limit < 0` and has a jump discontinuity at `t_limit == 0`
- **Location:** `src/solvers/hybrid.jl:2100-2101`
- **Triggering input & traced failure:** `tspan = (-10.0, -5.0)` or `t_limit == 0.0` (`tspan = (-10.0, 0.0)`). `s.t_limit > 0.0` is `false`, so `_CHVStop` compares `y[1]` against `0.0` instead of `s.t_limit`, overshooting `t_limit = -5.0` by 5 units (and jumping discontinuously at `t_limit == 0.0`).
- **Minimal fix:** Use `(y[1] - s.t_limit) / abs(s.t_limit)` when `isfinite(s.t_limit) && s.t_limit != 0.0`, `y[1]` when `s.t_limit == 0.0`, and `-1.0` when `!isfinite(s.t_limit)`.

### `A-H2` (High) — Regression in `6bc62c9`: `waning_endemic_equilibrium` `log_res(hi)` can round strictly positive (`> 0.0`), crashing `Roots.find_zero(..., Brent())`
- **Location:** `src/waning.jl:1031-1046`
- **Triggering input & traced failure:** `waning_endemic_equilibrium(1.0 + 4.0e-15, Dirac(2.0^64), ExponentialWaning(0.0, 1.0))` (or `max_sus = 1.0`, huge `μ_τ`): `fl(log(βf) + log(μ_τ)) - log(μ_τ) - log(βf) ≈ +3.105e-15 > 0.0` at `λ = hi = βf`, so both endpoints have `log_res > 0.0` and `Roots.Brent()` throws `ArgumentError`.
- **Minimal fix:** Evaluate `(log(βf) - log(λ)) - log1p(tr / μ_τ)` when `tr <= μ_τ` else `(log(βf) - log(λ)) + (log(μ_τ) - log(tr)) - log1p(μ_τ / tr)`, and ensure `exp(u_hi) >= hi`.

### `A-H3` (High) — Incomplete `6bc62c9` underflow thresholds in `survival_laplace` (Weibull) and `survival_laplace_deriv` (Exponential, Gamma/Erlang, Weibull, LogNormal) yield `0.0 * Inf = NaN`
- **Locations:** `src/laplace.jl:566-568, 710-713, 754-757, 798-801, 811-816`
- **Triggering input & traced failure:** `exp(x)` underflows to `0.0` for `x <= -745.1332191019412` (`u > 6.613563`), leaving gaps `u ∈ (6.613, 8.0]` and `lpp ∈ [-750.0, -745.14]` where `exp(Dual(x, +Inf))` computes `0.0 * Inf = NaN`.
- **Minimal fix:** Guard `exp(-exp(_primal_f64(u))) == 0.0` (or `_primal_f64(u) > 6.613`) and `exp(lpp) == 0.0` (or `lpp <= -745.1332191019412`).

### `A-H4` (High) — Incomplete `6bc62c9` fix & missed siblings: `NaN` / wrong `Inf` ForwardDiff derivatives for subnormal `x`/`H` in `Weibull`/`Gamma` `_logpdf_ad`, `_logccdf_ad`, `survival_laplace_deriv`, and small `θ` in `Exponential` `_logpdf_ad`
- **Locations:** `src/diagnostics.jl:1226, 1241-1256, 1276-1287, 1443-1444`; `src/laplace.jl:742-753, 787-797`
- **Triggering input & traced failure:**
  1. `Exponential` `_logpdf_ad` at `θ = x = 1e-200` (raw `/` underflows `θ^2`) and `1e-315` (`-Inf + Inf = NaN`).
  2. Subnormal `x`/`H = 1e-315` in `Gamma`/`Weibull` `_logpdf_ad`, `_logccdf_ad`, `survival_laplace_deriv` where `_dual_has_inf(log_x)` triggers `0 * Inf = NaN` or `1e-315 * Inf = Inf`.
  3. Overflow with zero partial slot in `Weibull` `_logccdf_ad` at `x = 1e200`.
- **Minimal fix:** Mirror `_safe_div_ad`/`_safe_log_ad` + analytical partial branch for `_dual_has_inf(log_θ) || _dual_has_inf(log_x)` across `Exponential`, `Gamma`, `Weibull` `_logpdf_ad`/`_logccdf_ad`/`survival_laplace_deriv`.

### `A-M1` (Medium) — `remaining_susceptibility_var` for `Weibull` (`α < 2`, subnormal `θ`) produces `-Inf + Inf = NaN`
- **Location:** `src/laplace.jl:1623`
- **Triggering input & traced failure:** `ForwardDiff.derivative(θ -> remaining_susceptibility_var(MultiHitThreshold(Weibull(0.5, θ)), 1e200), 1e-315)` evaluates `-2 * (+Inf) + (-1.5) * (-Inf) = -Inf + Inf = NaN` (true finite derivative `-3.9528e172`).
- **Minimal fix:** Use `_safe_log_ad(αT) - αT * log_θ + (αT - 2)*_safe_log_ad(HT)` when `_dual_has_inf(log_θ)` and handle finite `val / θp` derivative directly in log space.

### `A-M2` (Medium) — Regression in `6bc62c9`: `_dist_support_lo_in` / `_dist_support_hi_in` for `LocationScale` drops exact boundary atoms due to `(lo_b - μ) / σ` rounding
- **Location:** `src/classify.jl:1342-1356, 1419-1433`
- **Triggering input & traced failure:** `Truncated(LocationScale(0.1, 0.3, Dirac(1.0)), 0.4, 1.0)`: `0.1 + 0.3 * 1.0 === 0.4`, yet `(0.4 - 0.1) / 0.3 == 1.0000000000000002 > 1.0`, returning empty support `Inf`.
- **Minimal fix:** Adjust `sub_lo`/`sub_hi` by stepping `prevfloat`/`nextfloat` against exact forward `lo_b <= μ_ls + σ_ls * u <= hi_b`.

### `A-M3` (Medium) — Incomplete `6bc62c9` fix in `hybrid_saltation_sensitivity`: `dyT_dη` returns `0.0` when `t_star` underflows to `0.0`
- **Location:** `src/gradients.jl:262-284`
- **Triggering input & traced failure:** `hybrid_saltation_sensitivity(0.0, -1e300, 1e100, 0.6, 1.0, 0.0, 1.0; y0 = 1000.0, T = 2.0)`: `t_star == 0.0` short-circuits lines 271/273 to `0.0` instead of using `log_t_star = log(Qf) - log_rate0` (`-2.65e-58`).
- **Minimal fix:** Track `log_t_star` directly in log domain and use it in lines 234–235, 271–274, and 282–283.

### `A-L1` (Low) — `_safe_div_ad` computes `0.0 * Inf = NaN` when `q == 0.0` and `b` has an `Inf` partial
- **Location:** `src/distributions.jl:1181-1183`
- **Triggering input & traced failure:** `_safe_div_ad(Dual(0.0, 1.0, 0.0), Dual(1e-200, 0.0, Inf))`: `convert(T, 0.0) * b` forms `0.0 * Inf = NaN` in slot 2.
- **Minimal fix:** `num = q == 0.0 ? a : (a - convert(T, q) * b)`.

---

## Part 2: Slice A File-by-File Verdict Table

| Scope / File | Verdict | Findings |
|---|---|---|
| **Shared Diff (`git show 6bc62c9 -- src ext`)** | **8 FINDINGS** | `A-H1`, `A-H2`, `A-H3`, `A-H4`, `A-M1`, `A-M2`, `A-M3`, `A-L1` |
| `src/Sellke.jl` | **CLEAN** | — |
| `src/adapter.jl` | **CLEAN** | — |
| `src/contact.jl` | **CLEAN** | — |
| `src/convert.jl` | **CLEAN** | — |
| `src/discrete_methods.jl` | **CLEAN** | — |
| `src/dsl.jl` | **CLEAN** | — |
| `src/interventions.jl` | **CLEAN** | — |
| `src/metadata.jl` | **CLEAN** | — |
| `src/noise.jl` | **CLEAN** | — |
| `ext/SellkeGraphsExt.jl` | **CLEAN** | — |
| `ext/SellkeJumpProcessesExt.jl` | **CLEAN** | — |
| `ext/SellkeOrdinaryDiffEqExt.jl` | **CLEAN** | — |
| `ext/SellkePDMPExt.jl` | **CLEAN** | — |
| `ext/SellkePhylodynamicsExt.jl` | **CLEAN** | — |
| `ext/SellkeQuadGKExt.jl` | **CLEAN** | — |
| `ext/SellkeReproductiveNumbersExt.jl` | **CLEAN** | — |
