# Round 28 Correctness Audit — Slice C + Shared Diff `577ab27` (Gemini 4 Carbon)

**Target:** `Sellke.jl` at `/Users/sdwfrost/Projects/sellke` (`HEAD = 577ab2702fcb92d437aad17e97fbc360b67d8eb2`).  
**Scope:** End-to-end audit of all 11 Slice C files plus full inspection of `git show 577ab27 -- src ext` (all 22 modified files).

---

## 1. Coverage Table

| Scope | File | Status | Findings |
|---|---|---|---|
| Slice C (1/11) | `src/diagnostics.jl` | BUGS FOUND | `C-C1`, `C-H1` |
| Slice C (2/11) | `src/distributions.jl` | BUGS FOUND | `C-H2` |
| Slice C (3/11) | `src/experimental.jl` | CLEAN — 0 bugs found | — |
| Slice C (4/11) | `src/gradients.jl` | BUGS FOUND | `C-H3`, `C-M1`, `C-M2` |
| Slice C (5/11) | `src/inference_ncp.jl` | CLEAN — 0 bugs found | — |
| Slice C (6/11) | `src/laplace.jl` | BUGS FOUND | `C-M3`, `C-M4`, `C-M5` |
| Slice C (7/11) | `src/noise.jl` | CLEAN — 0 bugs found | — |
| Slice C (8/11) | `src/observations.jl` | BUGS FOUND | `C-M6` |
| Slice C (9/11) | `src/oracles.jl` | CLEAN — 0 bugs found | — |
| Slice C (10/11) | `src/rare_events.jl` | BUGS FOUND | `C-M7` |
| Slice C (11/11) | `src/sensitivity.jl` | CLEAN — 0 bugs found | — |
| Shared Diff `577ab27` (outside Slice C, 14 files) | `src/waning.jl`, `src/solvers/hybrid.jl`, `src/solvers/discrete.jl` (+ 11 clean files) | BUGS FOUND | `C-M8`, `C-M9`, `C-M10` |

---

## 2. Summary Counts Table

| Severity | Slice C (11 files) | Additional Shared Diff `577ab27` (outside Slice C) | Total |
|---|---:|---:|---:|
| **Critical** | 1 | 0 | **1** |
| **High** | 3 | 0 | **3** |
| **Medium** | 7 | 3 | **10** |
| **Low** | 0 | 0 | **0** |
| **Doc** | 0 | 0 | **0** |
| **Total** | **11** | **3** | **14** |

---

## 3. Detailed Findings

### Part 1 — Slice C

- **`C-C1` [Critical]** (`src/diagnostics.jl:761-774`): `_is_atom_at_ad` matches `DiscreteUnivariateDistribution` before `Dirac` and returns `true` unconditionally even at non-support points, breaking `_logpdf_ad` on `MixtureModel([Dirac(0), Exponential(1)], [0.1, 0.9])` at `x = 1.5` (returns `-Inf`).
- **`C-H1` [High]** (`src/diagnostics.jl:752-755`): `_snap_discrete_x` rounds `Dirac(v)` to nearest integer instead of snapping to `d.value` (and omits `LogNormal(μ, 0)`).
- **`C-H2` [High]** (`src/distributions.jl:854-949, 1338-1482, 2882-4019`): Degenerate `LogNormal(μ, 0.0)` inconsistent with `Dirac(exp(μ))` in `_safe_logccdf`, `_safe_logcdf_strict`, `_prob_at_inf`, `_dist_upper_cap`, `_inv_logccdf_safe`, `_safe_quantile`, `_safe_quantile_right`, `sample_conditional_residual`, `_sample_euler_lotka_single`, `_integrate_exp_surv`.
- **`C-H3` [High]** (`src/gradients.jl:1442, 1465, 1519-1536`): `network_sir_message_passing` overflows unscaled RK4 derivatives `dy` before multiplying by `h_sub`.
- **`C-M1` [Medium]** (`src/gradients.jl:175`): `hybrid_saltation_sensitivity` overflows `af / k` in `dt_star_dη` when `|1/η| > floatmax`.
- **`C-M2` [Medium]** (`src/gradients.jl:586-612`): `score_function_gradient` overflows LOO baseline differences and restores shift before multiplying by tiny `scores[r]`.
- **`C-M3` [Medium]** (`src/laplace.jl:862-905, 1356-1400`): `effective_hazard` and `remaining_susceptibility_var` for `MultiHitThreshold` return negative/non-zero values for `H < 0`.
- **`C-M4` [Medium]** (`src/laplace.jl:929, 938, 1429, 1443`): `inv(HT / θT)` produces ForwardDiff `NaN` tangents for small `θ`; replace with `θT / HT`.
- **`C-M5` [Medium]** (`src/laplace.jl:1404-1461`): `remaining_susceptibility_var(MultiHitThreshold(Gamma/Erlang))` lacks `zp == 0.0` log-space branch.
- **`C-M6` [Medium]** (`src/observations.jl:854-867, 886-894`): `_loglik_from_base` for `PoissonReporting`/`NegativeBinomialReporting` drops `background` Dual tangent when `background == 0` and `λ_k <= floatmin * 1e6`.
- **`C-M7` [Medium]** (`src/rare_events.jl:1008`): `rare_event_exceedance_posterior` overflows `Nf * (Q_m / cum_τ_s)` before applying `ldexp(..., -scale_exp)`.

### Part 2 — Additional Shared Diff `577ab27` (Outside Slice C)

- **`C-M8` [Medium]** (`src/waning.jl:241, 248`): `_waning_adapt_gl4` breaks scale invariance on small time intervals and small `max_sus`.
- **`C-M9` [Medium]** (`src/solvers/hybrid.jl:2556, 2606-2682`): `_step_chv!` ignores `overflow_heaps` when `rq` is finite and never rebases overflowing `Λ[g]`.
- **`C-M10` [Medium]** (`src/solvers/discrete.jl:667-682`): `_eval_discrete_step_hazards!` (`:probability`, non-linear-pairwise branch) collapses tiny `(pk, pke)` to `0.0` before `-log1p(-pk)` and `ΔΛ_val`/`h_exp` updates.

## 4. Non-Bug Hygiene / Performance Notes
- `src/diagnostics.jl:1066-1071`: `_logcdf_strict_ad` fixed automatically by `C-C1`.
- `src/rare_events.jl:978-984`: initialize `scale_exp = ex_t` on first positive dwell in `_add_dwell_scaled!`.
- `src/solvers/hybrid.jl:2688-2691`: pass `h_exp, gh_exp` in `_step_chv!` `_eval_hybrid_hazards!`.
