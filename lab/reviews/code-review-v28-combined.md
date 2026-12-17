# Round 28 Combined Triangulated Correctness Audit (`HEAD = 577ab27`)

**Date:** 2026-12-17  
**Baseline commit:** `577ab27` (`Fix all 36 confirmed bugs from Round 27 triangulated audit`)  
**Panel (rotated disjoint 3-slice partition of all 42 `src/` + `ext/` files + full shared diff `577ab27`):**
- **Gemini 4 Carbon — Slice A** (`code-review-v28-gemini4-carbon-sliceA.md`, 16 files, 11 CLEAN) + shared diff: 9 findings (0C / 4H / 3M / 2L / 0D)
- **Claude Opus 5.5 (`--effort max`) — Slice B** (`code-review-v28-claude-opus55.md`, 15 files, 13 CLEAN) + shared diff: 9 findings (0C / 1H / 4M / 4L / 0D)
- **Gemini 4 Carbon — Slice C + Live Julia 1.13.4 / ForwardDiff Probe** (`code-review-v28-gemini4-carbon-sliceC.md`, 11 files, 5 CLEAN; covering Slice C after Codex CLI hit OpenAI account quota until Dec 22) + shared diff: 14 findings (1C / 3H / 10M / 0L / 0D) + 3 additional live-probe findings

Every finding across all three audits was independently verified against exact source lines (0 false positives).

---

## 1. Convergence Summary

| Round | Critical | High | Medium | Low | Doc | Total Confirmed | Clean Files (of 42) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Round 25 | 1 | 16 | 55 | 6 | 6 | **84** | — |
| Round 26 | 1 | 12 | 29 | 13 | 1 | **56** | — |
| Round 27 | 0 | 8 | 11 | 16 | 1 | **36** | **25 / 42** |
| **Round 28** | **1** | **8** | **14** | **4** | **0** | **27** | **29 / 42** |

### Cross-Reviewer Triangulation Highlights
- **3-way match:** `R28-H8` (`network_sir_message_passing` overflowing unscaled `rhs!`) — Slice C `C-H3`, Claude `B-L3`, Live Julia Probe #1.
- **3-way match:** `R28-H3` (`_waning_adapt_gl4` scale invariance & `infectivity` endpoint bypass) — Slice A `A-H2`, Slice C `C-M8`, Claude `B-L4` + Note #4.
- **2-way match:** `R28-H5` (`MultiHitThreshold(Gamma/Erlang)` asymptotic `_dual_abs_le` break) — Slice A `A-H4`, Claude `B-M4`.
- **2-way match:** `R28-H7` (`LogNormal(μ, 0)` & near-scale `Weibull` consistency across log/CDF/CCDF/samplers) — Slice C `C-H2`, Claude `B-M3`.
- **2-way match:** `R28-M7` (`inv(HT / θT)` vs `θT / HT` in `MultiHitThreshold(Gamma/Erlang)`) — Slice A `A-M3`, Slice C `C-M4`.
- **2-way match:** `R28-M3` (`_step_chv!` `overflow_heaps` + `!isfinite(Λ[g])` rebase) — Slice C `C-M9`, Slice A Hygiene #1.

---

## 2. Deduplicated Confirmed Findings (`R28-*`)

### Critical (1)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R28-C1` | `C-C1` | `src/diagnostics.jl` | `_is_atom_at_ad` matches `DiscreteUnivariateDistribution` before `Dirac` and returns `true` unconditionally even at non-support points, making `_logpdf_ad` return `-Inf` on mixed discrete/continuous mixtures. |

### High (8)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R28-H1` | `B-H1` | `src/solvers/hybrid.jl` | `ThinningInversion` enters simultaneous-threshold drain on `t == t_limit` and infects all remaining susceptibles because `cand_gids` excludes only `CHVInversion` instead of `is_aggregate_inverter`. |
| `R28-H2` | `A-H1` | `src/volterra_limits.jl` | `to_volterra_fclt` splits `tmp_δ` deterministically between interior and right-endpoint arrivals, dropping conditional binomial split variance `bar_d * ef * (1 - ef)`. |
| `R28-H3` | `A-H2`, `C-M8`, `B-L4` | `src/waning.jl` | `_waning_adapt_gl4` unscaled absolute tolerance `1e-14 * (b-a)` and `1.0` floor in `eps(max(..., 1.0))` break scale/time-unit invariance; `infectivity !== nothing` branch bypasses `_waning_adapt_gl4` endpoint bisection. |
| `R28-H4` | `A-H3` | `src/convert.jl` | `_lower_to_markov_system_impl` general-rate `else` branch builds `r_subs`/`r_prods` only from `rx.net`, silently dropping pure catalyst substrates. |
| `R28-H5` | `A-H4`, `B-M4` | `src/laplace.jl` | Primal-only convergence check in `Gamma`/`Erlang` large-`z` asymptotic series prematurely breaks on integer `Dual` `α`, truncating `∂_α` derivatives. |
| `R28-H6` | `C-H1` | `src/diagnostics.jl` | `_snap_discrete_x` matches `DiscreteUnivariateDistribution` for `Dirac(v)` and rounds to nearest integer instead of snapping to `d.value` (and omits `LogNormal(μ, 0)`). |
| `R28-H7` | `C-H2`, `B-M3` | `src/distributions.jl` | Degenerate `LogNormal(μ, 0)` inconsistent across `_safe_logcdf`/`_safe_logcdf_strict`/`_safe_logccdf`/`_prob_at_inf`/`_dist_upper_cap`/quantile/conditional/Euler-Lotka samplers (double-counting mass in `waning_flln` and `to_volterra_flln`), and near-scale `Weibull` `_safe_cdf`/`_safe_logcdf` not derived from `_safe_logccdf`. |
| `R28-H8` | `C-H3`, `B-L3`, Live #1 | `src/gradients.jl` | `network_sir_message_passing` evaluates unscaled RK4 `dy` (overflowing `1e308 + 1e308` to `Inf` -> `NaN` -> `expected_infected == 0.0`) before multiplying by `h_sub`. |

### Medium (14)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R28-M1` | `B-M1` | `src/solvers/hybrid.jl` | Re-entrant with zero threshold draw (`q == Λ[g] > 0`) fires at zero hazard on `t == t_limit`; require strict `q_next < Λ[g]` for direct firing and probe `cum_hazard_fn(u, g, t, nextfloat(t)) > 0` for `AnalyticInversion`. |
| `R28-M2` | `B-M2` | `src/solvers/discrete.jl` | `SellkeDiscrete` gate `allunique(g.outcome_dests)` skips Level-1 two-stage canonical outcome draw (`sub_id = 3`), breaking pathwise `dt -> 0` convergence to `SellkeIndividual`. |
| `R28-M3` | `C-M9`, `A-Hyg#1` | `src/solvers/hybrid.jl` | `_step_chv!` skips `overflow_heaps` when `rq` is finite and omits `!isfinite(Λ[g])` rebase + `total_Λ` + `st.rebase_count` (and pass `h_exp, gh_exp` in `_eval_hybrid_hazards!`). |
| `R28-M4` | `C-M10` | `src/solvers/discrete.jl` | `_eval_discrete_step_hazards!` (`:probability`, non-linear-pairwise branch) collapses tiny `(pk, pke)` to `0.0` before `-log1p(-pk)` and `ΔΛ_val`/`h_exp` updates. |
| `R28-M5` | `A-M1` | `src/deterministic.jl` | `continuum_sellke` constructs `u_probe` with total population `N + 1` when `N_dyn < 2`, halving `β_eff` on `N = 1`. |
| `R28-M6` | `A-M2` | `src/waning.jl` | `simulate_waning` unclamped `t + q_rem[i] / λ_c` can round 1 ULP past `t_step_end`. |
| `R28-M7` | `A-M3`, `C-M4` | `src/laplace.jl` | `inv(HT / θT)` produces ForwardDiff `NaN` tangents for small `θ` or overflowing `z`; replace with `θT / HT`. |
| `R28-M8` | `C-M3` | `src/laplace.jl` | `effective_hazard` and `remaining_susceptibility_var` for `MultiHitThreshold` return negative/non-zero values for `H < 0`; guard `Hp < 0.0 && return zero(T)`. |
| `R28-M9` | `C-M5`, Live #3 & #4 | `src/laplace.jl` | `remaining_susceptibility_var(MultiHitThreshold(Gamma/Erlang))` missing `zp == 0.0` log-space branch; `effective_hazard(Gamma(2, 1e308), 1e308)` overflows `θT + HT`; `survival_laplace(MultiHitThreshold(Weibull), Dual)` misses `_log_ratio_near`. |
| `R28-M10` | `C-M1` | `src/gradients.jl` | `hybrid_saltation_sensitivity` overflows `af / k` in `dt_star_dη` when `|1/η| > floatmax`. |
| `R28-M11` | `C-M2` | `src/gradients.jl` | `score_function_gradient` overflows LOO baseline differences and restores shift before multiplying by `scores[r]`. |
| `R28-M12` | `C-M6` | `src/observations.jl` | `_loglik_from_base` for `PoissonReporting`/`NegativeBinomialReporting` drops `background` Dual tangent when `background == 0` and `λ_k <= floatmin * 1e6`. |
| `R28-M13` | `C-M7`, `C-Hyg#2` | `src/rare_events.jl` | `rare_event_exceedance_posterior` overflows `Nf * (Q_m / cum_τ_s)` before applying `ldexp(..., -scale_exp)` (plus initialize `scale_exp = ex_t` on first positive dwell). |
| `R28-M14` | Live #2 | `src/inference_ncp.jl` | `_safe_mh_log_alpha` suffers catastrophic Float64 cancellation when `ll_prop - ll_cur` and `lp_prop - lp_cur` are huge opposite signs (e.g., `(-1 - -1e20) + (-1e20 - -0.5) = 0.0` instead of `-0.5`). |

### Low (4)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R28-L1` | `B-L1` | `src/solvers/discrete.jl` | `MultiLayer` permanently drops a re-entrant from the global heap when `q_top == A_glob` fails `_net_disc_reached`; restore key to `nextfloat(A_glob)`. |
| `R28-L2` | `B-L2` | `src/solvers/discrete.jl` | `Households` infects a re-entrant at zero global force of infection when `Q[j] == A_glob`; run inactive-household global pop loop only when global pressure increased this step. |
| `R28-L3` | `A-L1` | `ext/SellkeJumpProcessesExt.jl` | `rv_p > 0.0` drops valid Dual tangent at `rv_p == 0.0`; change to `rv_p >= 0.0`. |
| `R28-L4` | `A-L2` | `src/volterra_limits.jl` | `_volterra_ineligible_reason` misses degenerate `LogNormal(μ, 0.0)` in coincident-atom competing-exit guard. |
