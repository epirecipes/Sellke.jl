# Round 34 Adversarial Correctness Audit — Gemini 4 Carbon Slice C Report (`HEAD = 06afb9c`)

---

## Part 1: Shared-Diff (`06afb9c`) Findings

- **`C-C1` [Critical]** — `src/diagnostics.jl:683-690`: `_gamma_logq_ad` large-`z` branch subtracts `_safe_log_ad(zz)` twice for `a > 100`.
- **`C-C2` [Critical]** — `src/diagnostics.jl:915-959`: `_combine_ratio_partials_2` silently zeroes out non-dominant finite/infinite partials.
- **`C-H1` [High]** — `src/diagnostics.jl:1406` & `src/laplace.jl:861`: Missed Weibull sibling of `06afb9c` Gamma `k == 1, z == 0` fix.
- **`C-H2` [High]** — `src/laplace.jl:568-571`: `survival_laplace(MultiHitThreshold{Gamma})` missed `zp == 0.0` shape-derivative sibling of `_logccdf_ad`.
- **`C-H3` [High]** — `src/laplace.jl:2145, 2081-2082, 2125-2126`: `remaining_susceptibility_var(MultiHitThreshold{LogNormal})` produces `NaN` in both scale-invariant (`(+Inf)-(-Inf)` -> `(+Inf)-(+Inf)`) and 2-term Mills (`np == 0.0`) branches.
- **`C-H4` [High]** — `src/distributions.jl:1185-1193`: `_safe_div_ad` nested-Dual fallback zeroes all 2nd derivatives of denominator when `|bp| < 3.7e-301` or `|bp| > 2.7e300`.
- **`C-M1` [Medium]** — `src/observations.jl:718-751`: `_logpmf_negbin_logmean` adds opposite-sign `±Inf` partials when `μ` and `ϕ` co-vary at subnormal scale.
- **`C-M2` [Medium]** — `src/diagnostics.jl:1064, 1731`: `LogNormal` `_logcdf_inclusive_ad` / `_logccdf_ad` `-27.0` cutoff regresses finite representable derivatives in `(-27.29, -27.0)` to `0.0`.

---

## Part 2: Slice C Findings (Non-Diff)

- **`C-H5` [High]** — `src/laplace.jl:1260-1278, 1968-2004`: `effective_hazard` & `remaining_susceptibility_var` for `MultiHitThreshold(Gamma)` assume `Q(α, z) == 1` whenever `zp == 0.0`, losing up to `1/Q` (`124x`) error in plain `Float64` when `α` is small.
- **`C-H6` [High]** — `src/laplace.jl:1841`: `remaining_susceptibility_var(MultiHitThreshold{Weibull})` adds opposite-sign `±Inf` partials -> `NaN` (missed `_combine_ratio_partials_2` sibling).
- **`C-H7` [High]** — `src/diagnostics.jl:635-648`: `_gamma_logq_ad` small-`a`, small-`z` branch yields `(-Inf) + (+Inf) = NaN` on subnormal `z`.
- **`C-H8` [High]** — `src/diagnostics.jl:1650`: `_logccdf_ad(Weibull)` returns `zero(T)` when `ez == 0.0`, wiping finite derivatives.
- **`C-H9` [High]** — `src/rare_events.jl:325, 375-381, 872`: Tilted `LogNormal` dwell underflow to `τ = 0.0` causes `NaN` (`lp_rb + log_w`) or silent `prob = 0.0` (`!isfinite(lmax)`) in `rare_event_final_size`.
- **`C-L1` [Low]** — `src/waning.jl:54-57`: `ExponentialWaning` 2-term Taylor cutoff at `wa = 1e-4` loses ~7 digits with a `1.66e-9` jump discontinuity.

---

## Slice C Clean Files (5 / 11 + 2 non-diff clean)
- **Fully CLEAN (5/11):** `src/oracles.jl`, `src/discrete_methods.jl`, `src/gradients.jl`, `src/volterra_limits.jl`, `src/inference_ncp.jl`.
- **Shared-Diff only (2/11):** `src/distributions.jl`, `src/observations.jl`.
