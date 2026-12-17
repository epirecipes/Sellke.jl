# Round 33 Adversarial Correctness Audit — Gemini 4 Carbon (Slice A + Shared Diff `bc06ff9`)

Repository: `/Users/sdwfrost/Projects/sellke` at `HEAD = bc06ff9`

---

## Part 1: Shared Diff Audit (`git show bc06ff9 -- src ext`)

Found **7 confirmed bugs** (3 High, 4 Medium):

### `A-H1` (High) — `bc06ff9` log-space `_dual_has_inf` fallback returns `±Inf` instead of exact finite `O(1)` derivatives at subnormal `H`
- Locations: `src/laplace.jl:746-761, 791-806, 1126-1140, 1166-1179, 1214-1238`.
- `ForwardDiff.derivative(H -> effective_hazard(MultiHitThreshold(Gamma(2.0, 1.0)), H), 1e-309)` returns `+Inf` instead of `1.0`.

### `A-H2` (High) — `remaining_susceptibility_var(::MultiHitThreshold{<:LogNormal}, H)` returns wrong sign (`-Inf` instead of `+Inf`) for `lhp > 350.0` and drops the `O(1)` term at `log(H) - μ == 1`
- Location: `src/laplace.jl:1886-1911`.

### `A-H3` (High) — Separate `_scale_partials_safe(..., xT, dx) + _scale_partials_safe(..., θT, dθ)` produces `(-Inf) + (+Inf) = NaN` when both `x` and scale are active Duals
- Locations: `src/diagnostics.jl:1249-1253, 1275-1285, 1308-1315, 1505-1513`; `src/laplace.jl:707-710, 746-752, 791-798, 1126-1134, 1214-1224`.
- Trigger: `ForwardDiff.derivative(t -> Sellke._logpdf_ad(Exponential(t), 2.0 * t), 1e-309)` returns `NaN` instead of `-Inf`; `Weibull` `_logccdf_ad(Weibull(2.0, t), 3.0 * t)` returns `NaN` instead of `0.0`.

### `A-M1` (Medium) — `hybrid_saltation_sensitivity` `y_avg` fast-path underflows `0.5 * af * t_star` to `0.0`, silently zeroing nonzero `dyT_dη` and `dt_star_dη`
- Location: `src/gradients.jl:196-198, 214-216, 291-293`.

### `A-M2` (Medium) — Missed `DiscreteNonParametric` sibling in `_logcdf_strict_ad` returns `Dual(-Inf, 0.0)` for small lower-tail Dual probabilities
- Location: `src/diagnostics.jl:1149-1164`.

### `A-M3` (Medium) — `_log_lr_dist` for `LogNormal` produces `0.0 * Inf = NaN` at the exact midpoint `log(x) == mid`
- Location: `src/rare_events.jl:326-327`.

### `A-M4` (Medium) — `_safe_div_ad` nested-Dual `s2` branch produces `NaN` on subnormal `b` when `num == 0`
- Location: `src/distributions.jl:1187-1191`.

---

## Part 2: Disjoint Slice A Audit (16 Files)

Found **2 confirmed bugs** across 2 files (`src/problem.jl`, `src/convert.jl`); **14 / 16 Slice A files CLEAN** (including **7 / 7 extensions CLEAN**).

### `A-M5` (Medium) — Unlocked Symbolics / ModelingToolkitBase calls in `Base.getindex(::SellkeSolution, sym)` (`src/problem.jl:566`) and `explain(::SellkeProblem)` (`src/convert.jl:2884, 2889`)

### `A-L1` (Low) — Missing `isfinite(inv_m)` guard in `_lower_to_markov_system_impl` (`src/convert.jl:1557-1562`) injects `Inf` rate for subnormal driven threshold means

---

## Slice A File-by-File Verification Summary

- **CLEAN (14/16):** `src/Sellke.jl`, `src/metadata.jl`, `src/dsl.jl`, `src/adapter.jl`, `src/classify.jl`, `src/interventions.jl`, `src/stratify.jl`, `ext/SellkeGraphsExt.jl`, `ext/SellkeJumpProcessesExt.jl`, `ext/SellkeOrdinaryDiffEqExt.jl`, `ext/SellkePDMPExt.jl`, `ext/SellkePhylodynamicsExt.jl`, `ext/SellkeQuadGKExt.jl`, `ext/SellkeReproductiveNumbersExt.jl`.
- **Issues (2/16):** `src/problem.jl` (`A-M5`), `src/convert.jl` (`A-M5`, `A-L1`).
