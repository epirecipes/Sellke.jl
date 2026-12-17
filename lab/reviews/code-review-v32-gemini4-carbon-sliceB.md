# Round 32 Adversarial Correctness Audit — Slice B + Shared Diff (`6bc62c9`)

**Commit audited:** `HEAD = 6bc62c9`  
**Reviewer:** Gemini 4 Carbon (Slice B + Shared Diff `6bc62c9`)  
**Total findings:** **8** (`3 High`, `5 Medium`, `0 Critical`, `0 Low`) — 5 in Shared Diff (`6bc62c9`) / missed siblings, 3 in Slice B files (`10 / 15` Slice B files CLEAN).

---

## Part 1: Shared Diff Audit (`git show 6bc62c9 -- src ext`)

### `B-H1` [High] — Subnormal `Dual` `x`/`H` with constant `Float64` scale triggers `Inf - Inf = NaN` in `Weibull`/`Gamma` `_logpdf_ad` and `survival_laplace_deriv` (plus missed sibling `Exponential` `_logpdf_ad`)
- **Locations:** `src/diagnostics.jl:1223-1226, 1240-1256, 1275-1287`; `src/laplace.jl:741-753, 786-797`
- **Failure:** Constant scale `θ = 5e-309` with Dual `x = Dual(5e-309, 1.0)` bypasses `_dual_has_inf(log_θ)`, producing `+Inf - +Inf = NaN` at mode (true derivative `0.0`); `Exponential` `_logpdf_ad` lacks `_safe_div_ad`/`_safe_log_ad`.
- **Minimal fix:** Guard with `_dual_has_inf(log_θ) || _dual_has_inf(z)` / `_dual_has_inf(log_λ) || _dual_has_inf(log_z)` and mirror into `Exponential` `_logpdf_ad`.

### `B-H2` [High] — Regression in `6bc62c9`: `waning_endemic_equilibrium` throws unbracketed-interval error in `Roots.Brent()` due to `+O(eps)` rounding in `log_res(βf)`
- **Location:** `src/waning.jl:1031-1046`
- **Failure:** `waning_endemic_equilibrium(1.0 + 5e-15, Dirac(exp(46.0)), ExponentialWaning(1.0))` evaluates `log_res(hi) = +2.105e-15 > 0.0`, crashing `Roots.Brent()`.
- **Minimal fix:** `(log(βf) - log(λ)) - (tr <= μ_τ ? log1p(tr / μ_τ) : (log(tr) - log(μ_τ) + log1p(μ_τ / tr)))`.

### `B-M1` [Medium] — `_log_dwell_lr` for `LogNormal` underflows `σ * σ` to `0.0`, producing `NaN` / `Inf` on finite LLR
- **Location:** `src/rare_events.jl:318-327`
- **Failure:** `LogNormal(0.0, 1e-200)` vs `LogNormal(1e-200, 1e-200)` at `x = 1.0`: `0.0 / 0.0 = NaN` instead of `+0.5`.
- **Minimal fix:** `mid = 0.5 * μ0 + 0.5 * μ1; -((log(x) - mid) / σ) * ((μ1 - μ0) / σ)`.

### `B-M2` [Medium] — Missed siblings in `hybrid_saltation_sensitivity`: `k_zero` `dt_star_dβ` and `dt_star_dη`/`dyT_dη` log-domain fallback underflow to `0.0` when `t_star` underflows
- **Location:** `src/gradients.jl:195-196, 204, 270-275`
- **Failure:** `hybrid_saltation_sensitivity(0.0, 1e300, 1e-100, 100.0, 1.0, 0.0, 1.0; y0 = 10.0, T = 2.0)` returns `dt_star_dβ = 0.0` and `dyT_dη = 0.0` instead of exact nonzero values when `t_star` underflows.
- **Minimal fix:** Track `log_t_star = log(Qf) - log_rate0` and use it in lines 195, 196, 204, and 271–274.

### `B-M3` [Medium] — `_safe_div_ad` drops second-order (nested `Dual`) derivatives when `_dual_has_inf(b_s)` is true
- **Location:** `src/distributions.jl:1186-1190`
- **Failure:** Nested ForwardDiff 2nd derivative of `_safe_div_ad(1e-310, 2.0 * x)` at `0.5e-310` returns `0.0` instead of `+Inf` because scalar `bp * s` drops the `-2 * num' * b' / b^2` quotient-rule term.
- **Minimal fix:** Restrict scalar-denominator shortcut to first-order `Dual`s (`!_is_nested_dual(b_s)`).

---

## Part 2: Exhaustive Slice B Audit (15 Files)

### `B-H3` [High] — `_dopri5_integrate!` can return `:hit` on the `gm < 0` side of a `rem_Q == 0.0` jump discontinuity, causing `_step_calendar_time!` / `_step_chv!` to drop the event and emit a bogus `:limit` at `t_cross < t_limit`
- **Locations:** `src/solvers/hybrid.jl:468-471, 485-487, 1782, 1792, 2109, 2384-2413, 2673-2719, 3988-4118`
- **Failure:** With `threshold = Dirac(0.0)` and `ContinuousFlow` switching hazard from `0` to `1` at `t = 1.0`, `_dopri5_integrate!` can terminate on `(hi - lo) * h <= tol_t` at `gm < 0` (`y_end[2] == 0.0`), causing `_step_calendar_time!` / `_step_chv!` to skip the group (`yg > 0.0 || continue`) and return `:limit` at `t_cross < t_limit`, prematurely terminating or firing queued autonomous exits early.
- **Minimal fix:** When `_dopri5_integrate!` terminates with `gm < 0.0` on a bracketed crossing, re-evaluate `_dopri5_trial_step!` at `hi * h` (where `stop_cond >= 0.0`).

### `B-M4` [Medium] — `compare_couplings` selects `SellkeOrderStat()` on `:rtc` Markovian models and crashes with `ArgumentError`
- **Location:** `src/sensitivity.jl:1206-1207, 1231-1232`
- **Failure:** Calling `compare_couplings` with `:independent` on an autonomous pure-Markov `:rtc` model selects `SellkeOrderStat()`, throwing `ArgumentError`.
- **Minimal fix:** Use `SellkeRTC()` for `:independent` when `prob_base.report.level === :rtc || prob_alt.report.level === :rtc`, and handle `:order_stat` cleanly.

### `B-M5` [Medium] — Missed siblings of `6bc62c9`'s `_SYMBOLICS_LOCK` fixes in `problem.jl`, `stratify.jl`, and `discrete.jl`
- **Locations:** `src/problem.jl:85-97, 114-125, 392, 409-415`; `src/stratify.jl:196-678`; `src/solvers/discrete.jl:2577`
- **Failure:** Unlocked `Symbolics.unwrap`/`_find_species_index`/`ModelingToolkitBase.observed`/`stratify`/`_build_discrete_prob_info` expose concurrent workloads to Symbolics/SymbolicUtils cache data races.
- **Minimal fix:** Wrap these Symbolics/MTK/Catalyst blocks in `Base.@lock _SYMBOLICS_LOCK`.

---

## File-by-File Verdict Table

| Target | Verdict | Findings |
|---|---|---|
| Shared Diff (`6bc62c9 -- src ext`) | **ISSUES FOUND** | `B-H1`, `B-H2`, `B-M1`, `B-M2`, `B-M3` |
| `src/problem.jl` | **ISSUES FOUND** | `B-M5` |
| `src/solvers/final_size.jl` | **CLEAN** | — |
| `src/solvers/individual.jl` | **CLEAN** | — |
| `src/solvers/order_stat.jl` | **CLEAN** | — |
| `src/solvers/hybrid.jl` | **ISSUES FOUND** | `B-H3` |
| `src/solvers/network.jl` | **CLEAN** | — |
| `src/solvers/discrete.jl` | **ISSUES FOUND** | `B-M5` |
| `src/solvers/rtc.jl` | **CLEAN** | — |
| `src/stratify.jl` | **ISSUES FOUND** | `B-M5` |
| `src/tree.jl` | **CLEAN** | — |
| `src/plotting.jl` | **CLEAN** | — |
| `src/deterministic.jl` | **CLEAN** | — |
| `src/experimental.jl` | **CLEAN** | — |
| `src/lowrank_epn.jl` | **CLEAN** | — |
| `src/sensitivity.jl` | **ISSUES FOUND** | `B-M4` |
