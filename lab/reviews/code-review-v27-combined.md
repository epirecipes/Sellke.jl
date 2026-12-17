# Round 27 Combined Triangulated Correctness Audit (`HEAD = 65c597d`)

**Date:** 2026-12-17  
**Baseline commit:** `65c597d` (`Fix all 56 confirmed bugs from Round 26 triangulated audit`)  
**Panel (rotated disjoint 3-slice partition of all 42 `src/` + `ext/` files + full shared diff `65c597d`):**
- **Gemini 4 Carbon** (`code-review-v27-gemini4-carbon.md`) — Slice B (15 files, 11 CLEAN) + shared diff: 9 findings (0C / 5H / 3M / 1L / 0D)
- **Codex GPT-6.3 Astra** (`code-review-v27-codex-gpt63astra.md`, `high`, live Julia 1.13.4 + ForwardDiff) — Slice A (16 files, 8 CLEAN) + shared diff: 24 findings (0C / 5H / 9M / 9L / 1D)
- **Claude Opus 5.5** (`code-review-v27-claude-opus55.md`, `--effort max`) — Slice C (11 files, 6 CLEAN) + shared diff: 14 findings (0C / 0H / 3M / 11L / 0D)

Every single finding across all three reviewers was independently verified against exact source lines (0 false positives), and symmetric-sibling inspection also identified the matching `use_l1_B` counter-distinct outcome gap in `src/solvers/discrete.jl`.

---

## 1. Convergence Summary

| Round | Critical | High | Medium | Low | Doc | Total Confirmed | Clean Files (of 42) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Round 25 | 1 | 16 | 55 | 6 | 6 | **84** | — |
| Round 26 | 1 | 12 | 29 | 13 | 1 | **56** | — |
| **Round 27** | **0** | **8** | **11** | **16** | **1** | **36** | **25 / 42** |

### Cross-Reviewer Triangulation Highlights
- **3-way match:** `R27-H1` (`h_exp_buf` ignored in reaction/outcome/donor selection) — Gemini `B-H1` + `B-H2`, Codex `A-H4`, Claude `C-M2` + `C-L10`.
- **3-way match:** `R27-H5` (`ctmc_sensitivity` omitting block-wise `rebuild_diag` + adaptive precision doubling) — Gemini `B-H5`, Codex `A-M6`, Claude `C-L7`.
- **3-way match:** `R27-H6` (`MultiHitThreshold(Gamma/Erlang)` zero-boundary `ForwardDiff` derivatives) — Codex `A-H5`, Gemini `B-M3`, Claude `C-L4`.
- **2-way match:** `R27-H2` (`R26-H5` `sub_id = 2` collision between counter-distinct outcome selection and `_pick_fired_rx`) — Codex `A-H3`, Claude `C-M3`.
- **2-way match:** `R27-M9` (`MultiHitThreshold(Gamma/Erlang)` tail cancellation / `0/0` / `0 * ±Inf`) — Codex `A-M7`, Claude `C-L5`.

---

## 2. Deduplicated Confirmed Findings (`R27-*`)

### High (8)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R27-H1` | `B-H1`, `B-H2`, `A-H4`, `C-M2`, `C-L10` | `src/solvers/{individual,order_stat,hybrid,discrete}.jl` | `h_exp_buf` ignored in `_pick_fired_rx`, `!use_l1_B` outcome selection, `track_tree` donor-rx selection, and `SellkeDiscrete` driven hazard/outcome/donor selection (`Inf/Inf=NaN`, wrong proportions, or `"Invalid per-capita hazard Inf"`). |
| `R27-H2` | `A-H3`, `C-M3` (+ sibling) | `src/solvers/{individual,discrete}.jl`, `src/inference_ncp.jl`, `src/noise.jl` | `R26-H5` reuses `(LANE_BRANCH, eid, 2, 1)` for both counter-distinct outcome selection and `_pick_fired_rx`; fix by assigning disjoint `sub_id = 3` (updating `GaussianSellkeNoise` to 4 branch sub-IDs) and port counter-distinct `use_l1_B` selection to `discrete.jl:1495,1666`. |
| `R27-H3` | `B-H3` | `src/solvers/hybrid.jl` | `_step_calendar_time!` snaps `Λ[g]` at lines `2285` and `2434` without syncing `(Λ_val[g], Λ_exp[g])`, making `Λ[g]` jump backwards on the next step. |
| `R27-H4` | `B-H4` | `src/laplace.jl` | `_solve_laplace_fixed_point` inflates verified finite `h_fin_cap` by `1.01`, jumping over the root into `+Inf` blowup. |
| `R27-H5` | `B-H5`, `A-M6`, `C-L7` | `src/oracles.jl` | `ctmc_sensitivity` omits block-wise `rebuild_diag` and adaptive precision doubling in `_expm_row_bigfloat`; `ctmc_transient(..., method=:uniformization)` throws `InexactError` on huge `qt`. |
| `R27-H6` | `A-H5`, `B-M3`, `C-L4` | `src/laplace.jl` | `MultiHitThreshold(Gamma/Erlang)` zero-boundary branches drop nonzero `ForwardDiff` `H`-derivatives in `survival_laplace` (`α=1`), `effective_hazard` (`α=2`), and `remaining_susceptibility_var` (`α=2,3`). |
| `R27-H7` | `A-H1` | `src/waning.jl` | `CallableWaning` 4-point GL quadrature misses narrow ramps / late onsets, silently omitting reinfections. |
| `R27-H8` | `A-H2` | `src/volterra_limits.jl` | Volterra FLLN/FCLT mixes right-endpoint atomic influx with midpoint influx and ages newly entered cohorts immediately by `S_mid[1]`. |

### Medium (11)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R27-M1` | `B-M1` | `src/solvers/hybrid.jl` | `SellkeHybrid` omits `total_Λ` on rebases, resetting `sol.final_pressure` to `0.0` after overflow/rebase. |
| `R27-M2` | `B-M2` | `src/classify.jl` | `classify_params` prunes finite negative `@branch` weights as zero (`wv > 0.0` instead of `wv != 0.0`), bypassing negative-weight validation. |
| `R27-M3` | `C-M1` | `src/distributions.jl`, `src/oracles.jl` | `LogNormal(μ, 0)` not handled as a fixed `Dirac(exp(μ))` dwell in `carry_conditional_residual`, `_affine_inv_snap`, `_snap_atom_t`, and `_ball_laplace_bigfloat`. |
| `R27-M4` | `A-M1` | `src/convert.jl`, `ext/SellkeJumpProcessesExt.jl` | `mv_p > 0.0` zeroes valid feasible-side `ForwardDiff` tangents at `mv == 0`. |
| `R27-M5` | `A-M2` | `src/convert.jl`, `ext/Sellke{JumpProcesses,PDMP}Ext.jl` | `convertible_types` marks `Exponential`-override + `ContinuousFlow(jump_affect!)` `:exact`, but extensions reject `low.expanded == true` even when reactions/species were not renumbered or expanded. |
| `R27-M6` | `A-M3` | `src/tree.jl` | `_fenwick_remove!` forgets `fill!(fp.tree, 0.0)` when pool becomes empty, retaining cancellation drift. |
| `R27-M7` | `A-M4` | `src/volterra_limits.jl` | Competing-clock `R26-L5` tiny-mass fallback double-counts exit probability when rounded survival subsequently steps by 1 ULP. |
| `R27-M8` | `A-M5` | `src/discrete_methods.jl`, `src/inference_ncp.jl` | Metropolis `isfinite(log_α)` guard rejects `+Inf` finite likelihood improvements (and misses overflow-safe `BigFloat` tie-breaking). |
| `R27-M9` | `A-M7`, `C-L5` | `src/laplace.jl` | `MultiHitThreshold(Gamma/Erlang)` `effective_hazard` suffers `lp - lc` cancellation (`H=1e20`) and `0 * ±Inf = NaN`; `remaining_susceptibility_var` suffers `0/0 = NaN` when `θ^2` underflows. |
| `R27-M10` | `A-M8` | `src/distributions.jl`, `src/laplace.jl` | Weibull near-scale `log1p` precision fix missed in `_safe_ccdf`, `effective_hazard`, and `remaining_susceptibility_var`. |
| `R27-M11` | `A-M9` | `src/distributions.jl` | `surrogate_rates_competing` Pareto path collapses distinct nearby scales via `lb - la` / `log_θs[k] - la`. |

### Low (16)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R27-L1` | `B-L1` | `src/gradients.jl` | `hybrid_saltation_sensitivity` computes `af / k` directly in Float64, overflowing when `|1/η| > floatmax`. |
| `R27-L2` | `A-L6` | `src/gradients.jl` | `coupled_fd_gradient` `0.5 * v_hi - 0.5 * v_lo` underflows `nextfloat(0.0)` to `0.0`. |
| `R27-L3` | `C-L3` | `src/gradients.jl` | `network_sir_message_passing` sums raw rates before multiplying by `h`, overflowing `max_rate` for feasible tiny `dt`. |
| `R27-L4` | `A-L1` | `src/discrete_methods.jl` | `discrete_score_gradient` reconstructs `ldexp` before multiplying by `scores[r]`. |
| `R27-L5` | `A-L2` | `src/discrete_methods.jl` | `discrete_competing_exit` sequential sum loses tiny probabilities summing to `1.0`. |
| `R27-L6` | `A-L3` | `src/discrete_methods.jl` | `build_discrete_sir_oracle` multiplies `dpd_dpR * dpR_dγ` (and `dpc_dpI * dpI_dβ`) before `pc`/`pd`, overflowing finite derivatives. |
| `R27-L7` | `A-L4` | `src/lowrank_epn.jl` | `draw_correlated_traits` `emp_corr` cancels on 1-ULP offset. |
| `R27-L8` | `A-L5` | `src/waning.jl` | `ExponentialWaning` enters exponent-aware path only on exact `0.0`, losing precision on nonzero subnormal `ω * a`. |
| `R27-L9` | `A-L7` | `src/laplace.jl` | `dwell_laplace(LogNormal(μ, 0), s)` overflows `exp(μ)` before multiplying by `s`. |
| `R27-L10` | `A-L8` | `src/diagnostics.jl`, `src/distributions.jl` | `_logcdf_inclusive_ad` Float64 fast path runs before `LogNormal(μ, 0)` check, causing Float64 vs Dual mismatch at `prevfloat(exp(μ))`. |
| `R27-L11` | `A-L9` | `src/laplace.jl` | Weibull `H = 0` boundary produces `Inf * 0 = NaN` for tiny `θ` in `effective_hazard` (`α=2`) and `remaining_susceptibility_var` (`α=3`). |
| `R27-L12` | `C-L1` | `src/distributions.jl` | `0.5 * (a + b)` midpoint overflows in `_adapt_gl_quad` and `surrogate_rates_competing`. |
| `R27-L13` | `C-L2` | `src/distributions.jl` | `_safe_ccdf(::Truncated)` suffers cancellation in deep lower tail when `s_hi >= 0.5`. |
| `R27-L14` | `C-L6` | `src/laplace.jl` | `laplace_sellke_ode` silently caps RK4 substeps at `10_000` even when `γ * hs > 2.5`. |
| `R27-L15` | `C-L8` | `src/sensitivity.jl` | `compare_interventions` mismatches `SellkeOrderStat` (`LANE_Q_ORD`) vs `SellkeIndividual` (`LANE_Q_IND`) when only one arm has heterogeneity. |
| `R27-L16` | `C-L9`, `C-L11` | `src/solvers/{discrete,network}.jl` | `SellkeDiscrete` network donor loop uses raw `edge_step_hazard` (overflow/underflow); `MultiLayer` tiny `β_l / denom` underflows to missing edge. |

### Doc (1)
| ID | Sources | File(s) | Summary |
|---|---|---|---|
| `R27-D1` | `A-D1` | `src/volterra_limits.jl` | `can_convert_volterra` docstring promises FCLT eligibility without noting FCLT's DAG requirement. |

### Zero-Risk Hygiene Items (Fixed Alongside Above)
- `src/solvers/discrete.jl:1339-1347`: pass `u_eff_exp, total_Λ, Λ_val, Λ_exp` to top-of-loop `_drain_discrete_zero_exits!`.
- `src/laplace.jl:868-871`: remove duplicate `elseif αp == 1.0` branch.

### Non-Bug Performance Notes (Tracked Separately, Not Correctness Bugs)
- `src/solvers/individual.jl:105-110`: temporary weight vector allocations in `_pick_fired_rx`.
- `src/volterra_limits.jl:918-919`: `copy(u_next)` / `copy(u_eff_next)` inside predictor-corrector loop.
- `src/solvers/hybrid.jl:2211-2224`: extra hazard evaluation per step to check `gh_exp`.
- `src/solvers/discrete.jl:2974-2989`: `_sample_glob_donor_me` scans all `N` nodes when any donor weight exceeds Float64.
