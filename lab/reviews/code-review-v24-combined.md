# Round 24 Combined Triangulated Audit Report (`HEAD = b61ab69`)

## Panel & Partition

- **Codex GPT-6.3 Astra (`high`, live Julia 1.13.4)** (`lab/reviews/code-review-v24-codex-gpt63astra.md`): Shared `b61ab69` diff + **Slice A** (16 files) — 0C, 10H, 24M, 3L, 1D (**9/16 Slice A files CLEAN**, including all 7 extensions)
- **Gemini 4 Carbon** (`lab/reviews/code-review-v24-gemini4-carbon.md`): Shared `b61ab69` diff + **Slice B** (15 files) — 0C, 9H, 5M, 2L, 0D (**8/15 Slice B files CLEAN**)
- **Claude Opus 5.5 (`--effort max`)** (`lab/reviews/code-review-v24-claude-opus55.md`): Shared `b61ab69` diff + **Slice C** (11 files) — 0C, 1H, 1M, 10L, 0D (**7/11 Slice C files CLEAN**, only 3 pre-existing bugs)

## Deduplicated Confirmed Summary

Every finding was independently audited against exact source lines and verified in live Julia 1.13.4 (`0` false positives).

| Severity | Confirmed Unique Bugs |
|---|---:|
| Critical | **0** |
| High | **16** (`R24-H1`–`R24-H16`) |
| Medium | **31** (`R24-M1`–`R24-M31`) |
| Low | **5** (`R24-L1`–`R24-L5`) |
| Doc | **1** (`R24-D1`) |
| **Total** | **53** |

- **Clean files (21/42 across all slices + HEAD diff):** all 7 extensions (`ext/Sellke{Graphs,JumpProcesses,OrdinaryDiffEq,PDMP,Phylodynamics,QuadGK,ReproductiveNumbers}Ext.jl`), `src/Sellke.jl`, `src/adapter.jl`, `src/classify.jl`, `src/experimental.jl`, `src/gradients.jl`, `src/metadata.jl`, `src/noise.jl`, `src/observations.jl`, `src/oracles.jl`, `src/plotting.jl`, `src/problem.jl`, `src/sensitivity.jl`, `src/solvers/rtc.jl`, `src/stratify.jl`.

---

## Deduplicated Findings by Batch

### Batch 1 — Slice C & Core Math (`src/{distributions,laplace,diagnostics,inference_ncp,rare_events,dsl,interventions,contact}.jl`)

- **`R24-H9` (`A-H9` + `B-H2` + `C-L5`)** — `src/distributions.jl:1938-1988`: `surrogate_rates_competing` drops >50–99% of heavy Pareto tails for wrapped Pareto distributions when `t = t_hi * u^(-1/(α-1))` overflows `floatmax`, and doesn't strip never-firing clocks (`Dirac(Inf)`) first.
- **`R24-H16` (`C-H1`)** — `src/distributions.jl:771-773, 941-943, 1021-1028, 1249-1262, 1306-1308, 1368-1372, 2547-2568`, `src/solvers/final_size.jl:1519-1525`, `src/volterra_limits.jl:168-170`: Truncated shifted-lattice laws use unsnapped `d.tp` while numerators snap `z`, causing probabilities to sum to `2.0` and `draw_dwell` to return only the upper atom. Compute snapped normalizer `_trunc_total_mass(d)` when `_dist_has_atoms(d.untruncated)`.
- **`R24-M13` (`A-M14` + `C-L8`)** — `src/distributions.jl:242-251, 274-281`: `weibull_mean_cv` returns `Weibull(Inf, 1.0)` for `cv < 1e-162` due to `cv * cv` underflow (strict regression in `b61ab69`). Use `x0 = cv0 * (1 - cv0^2 / 4) / sqrt(ζ2)` in both Float64 and Dual paths.
- **`R24-M27` (`C-M1`)** — `src/distributions.jl:1588-1601, 2937-2972`: `_collect_discrete_atoms!` drops atoms below `quantile(d, 1e-15)` on low-mass discrete windows (`truncated(Poisson(100), 0, 31)`).
- **`R24-M28` (`C-L4`)** — `src/distributions.jl:883-889`: `_log_atom_prob_comp(::Censored)` uses raw `Distributions.logcdf` instead of snapped `_safe_cdf` (strict regression in `b61ab69`).
- **`R24-M14` (`A-M15`)** — `src/laplace.jl:499-504, 521-526`: `survival_laplace_deriv(::GammaFrailty/TweedieFrailty)` differentiates `log(mean_a)` at subnormal `1e-310` -> `-Inf` tangent.
- **`R24-M24` (`B-M1`)** — `src/laplace.jl:1791, 1809, 1860`: `laplace_renewal_trajectory` mass-conservation mismatch for zero-atom `MultiHitThreshold` + `range` error when `n_steps == 1` and `t1 - t0 == nextfloat(0.0)`.
- **`R24-M30` (`C-L3`)** — `src/laplace.jl:1323-1328, 1339-1501`: `_solve_laplace_fixed_point` uses canceling `eb - infectivity_laplace` and absolute `xatol = 1e-14`. Use `_laplace_inf_drop`/`_laplace_surv_drop` and relative tolerance.
- **`R24-M31` (`C-L6`)** — `src/laplace.jl:1273-1277`: `remaining_susceptibility_var(::MultiHitThreshold)` uses unit-floored `δ`. Scale `δ` to `Hp` and distribution scale (analytic for `Gamma`/`Weibull`).
- **`R24-M29` (`C-L1`)** — `src/diagnostics.jl:1080-1081`: `_trunc_logZ_ad` returns `-Inf` on deep left-tail truncated dwells. Add `logcdf`-space fallback + bounded discrete log-PMF normalization.
- **`R24-M17` (`A-M18` + `C-L9`)** — `src/inference_ncp.jl:636-649, 718-723`: One-sided `_from_unconstrained` cannot round-trip wide-span `η > log(floatmax)`.
- **`R24-M18` (`A-M19`)** — `src/rare_events.jl:283-292`: `_log_dwell_lr` Weibull `(x/θ)^α` overflows before fractional power `α < 1`. Compute via `exp(α * (log(x) - log(θ)))`.
- **`R24-M15` (`A-M16`)** — `src/dsl.jl:109-118`: `_safe_scaled_div(1e-200, Dual(1e-250, 1.0), 0.0)` overflows reciprocal tangent before multiplying small numerator.
- **`R24-M16` (`A-M17`)** — `src/interventions.jl:464-479, 623-627`: `_exact_sum_f64` `-64` retry shift erases subnormal baseline before large summands cancel.
- **`R24-M25` (`B-M2`)** — `src/contact.jl:310-325`: `SpatialKernel` cell-list divides unshifted coordinates by `cut * (1 + 1e-12)`. Subtract per-dimension `c_min` before scaling.

### Batch 2 — Slice A (`src/{convert,deterministic,discrete_methods,lowrank_epn,tree,volterra_limits,waning}.jl`)

- **`R24-H1` (`A-H1`)** — `src/convert.jl:243-245, 398-399`: `_dist_cv2_safe(::LogNormal)` calls `Distributions.scale(d)` (`MethodError`). Use `d.σ`.
- **`R24-H2` (`A-H2`)** — `src/convert.jl:2293-2304`: `_chain_binomial_step!` unchecked `Int` stoichiometry wraps `typemax(Int)` into negative counts.
- **`R24-H11` (`B-H1` + `A-M2` + `C-L7`)** — `src/convert.jl:238-242, 276-284`: Near-deterministic `Weibull` produces negative `cv2` and collapses to `k = 1` instead of `max_stages`.
- **`R24-M2` (`A-M3`)** — `src/convert.jl:1309-1325`: Equilibrium Erlang expansion loses stage when `r + μ_ext` overflows.
- **`R24-L1` (`A-L1`)** — `src/convert.jl:2552-2569`: Validate stored `dprob.kwargs` in `solve(::DiscreteProblem, ::SellkeChainBinomial)`.
- **`R24-D1` (`A-D1`)** — `src/convert.jl:117-143, 876-882`: Clarify `can_convert`/`convertible_types` docstring on `allow_approximate`.
- **`R24-H5` (`A-H5`)** — `src/volterra_limits.jl:825-836, 844-867`: `_solve_volterra_flln` averages post-jump endpoint donor population into preceding interval.
- **`R24-M3` (`A-M4`)** — `src/volterra_limits.jl:1038-1053, 1273-1279`: `to_volterra_fclt` freezes late-cohort fluctuations via `sp > 1e-14` cutoff.
- **`R24-M21` (`A-M22`)** — `src/volterra_limits.jl:350-365`, `src/waning.jl:975-982, 1043-1046`: Recovery kernels lose tiny interval probability via `1 - 1` survival subtraction.
- **`R24-M4` (`A-M5`)** — `src/waning.jl:1014-1019, 1060-1063`: `waning_flln` uses `n * h` instead of `age_edge(n)`.
- **`R24-M5` (`A-M6`)** — `src/waning.jl:395-410`: `simulate_waning` overflows `(λ * boost / sp) * integral` on subnormal waning speed `sp`.
- **`R24-M6` (`A-M7`)** — `src/waning.jl:661-704`: `simulate_waning` returns empty/stale trajectory on `MaxIters` with `saveat`.
- **`R24-M22` (`A-M23`)** — `src/waning.jl:1015-1019, 1022-1036`: `waning_flln` destroys surviving recovered mass `exp(-40)` via subtraction.
- **`R24-M23` (`A-M24`)** — `src/waning.jl:38-39, 59-67, 144-152`: `ExponentialWaning`, `HillWaning`, `_exp_waning_span` lose finite values via underflow/overflow.
- **`R24-H6` (`A-H6`)** — `src/lowrank_epn.jl:267-268, 375-387, 424-448, 477-480, 493-496`: `simulate_lowrank` active loading sum overflows -> `t = 0` infections and `H = [NaN]`.
- **`R24-H7` (`A-H7`)** — `src/lowrank_epn.jl:814-838`: `final_size_correlated_traits` scalar `H` overflow triggers false infection on tiny susceptibility.
- **`R24-H8` (`A-H8`)** — `src/lowrank_epn.jl:883-909`: `simulate_correlated_traits` binary shift underflows small positive traits alongside `1e308`.
- **`R24-M19` (`A-M20`)** — `src/lowrank_epn.jl:1090-1095`, `src/solvers/network.jl:1468-1475`: `MultiLayer` EPN loses subnormal global edges via `β_global / N` underflow.
- **`R24-L2` (`A-L2`)** — `src/lowrank_epn.jl:765-767`: `draw_correlated_traits` `emp_eab` underflows by dividing each term by `Nf` before summing.
- **`R24-M7` (`A-M8`)** — `src/tree.jl:166-186, 208-214`: `_fenwick_sample` biased on subnormal weights when `scale_exp == 0`.
- **`R24-M8` (`A-M9`)** — `src/discrete_methods.jl:132-148`: `build_discrete_sir_oracle` drops `exp(-40)` escape probability.
- **`R24-M9` (`A-M10`)** — `src/discrete_methods.jl:245-249, 258-263`: `discrete_boundary_gradient` overflows in `dp / (1 - p)`.
- **`R24-M10` (`A-M11`)** — `src/discrete_methods.jl:329-337`: `discrete_score_gradient` `sum(vals)` overflows on constant `1e308` objective.
- **`R24-M11` (`A-M12`)** — `src/discrete_methods.jl:403-409, 424-429, 464`: `discrete_weak_derivative_gradient` fork weight overflows before multiplying payoff difference.
- **`R24-M12` (`A-M13`)** — `src/discrete_methods.jl:523-539`: `discrete_competing_exit` subnormal rounding biases categorical selection.
- **`R24-M20` (`A-M21`)** — `src/deterministic.jl:399-414, 441-449`: `qmc_ensemble` mixed-sign cancellation in shift means.
- **`R24-L3` (`A-L3`)** — `src/deterministic.jl:231-235`: `continuum_sellke` sums `u0` in machine `Int`, overflowing `typemax(Int) + 1`.

### Batch 3 — Slice B Solvers (`src/solvers/{final_size,individual,order_stat,hybrid,discrete,network}.jl`)

- **`R24-H3` (`A-H3` + `B-M4` + `C-L2(b)`)** — `src/solvers/network.jl:486-498, 554-572, 624-629, 660-682, 883-913`: Global `MultiLayer` mixing treats subnormal susceptibility (`Q == Inf`) as immunity and credits pre-reentry `A_glob`.
- **`R24-H4` (`A-H4` + `B-H4` + `C-L2(a)`)** — `src/solvers/individual.jl:1105-1115, 1629-1648`, `src/solvers/discrete.jl:1527-1547`: Overflow thresholds credit pre-entry pressure on re-entry, normal re-entrants become immune once `Λ[g] == Inf`, and `individual.jl` ignores `overflow_heaps` when `isfinite(q_next)`.
- **`R24-H10` (`A-H10` + `B-H8` + `C-L2(d)` + `C-L2(c)`)** — `src/solvers/hybrid.jl:2010-2410, 2850-3078`, `src/solvers/network.jl:1024-1411` (households), `src/solvers/discrete.jl:2615-4398` (discrete network/households): Support overflowed positive susceptibility (`e / α == Inf`) consistently across `SellkeHybrid`, households, and discrete network/households.
- **`R24-H12` (`B-H3`)** — `src/solvers/final_size.jl:1581-1597`: Deep left-tail continuous `Truncated` prior in `_prior_interval_mass_and_sample` + sub-interval clamp.
- **`R24-H13` (`B-H5`)** — `src/solvers/individual.jl:1133-1150`: `_rebase_pools!` `Inf - Inf = NaN` heap corruption.
- **`R24-H14` (`B-H6` + `B-H7` + `B-M5`)** — `src/solvers/discrete.jl:562-579, 721-1095`, `src/solvers/hybrid.jl:871-1014, 1522-1847, 3259-3421, 4842`: Thread `u_eff_exp` through discrete `:probability`, state pulses, zero-exit drain, hybrid driven arrivals, and Dual ODE RHS.
- **`R24-H15` (`B-H9` + `C-L10`)** — `src/solvers/discrete.jl:2589-2598, 3764-4118`, `src/solvers/network.jl:443-1373`: Rebuild stuck-`Inf` donor totals, sum `.raw_weights` in `discrete.jl:2592`, and exponent-scale household/global infectivity totals.
- **`R24-M1` (`A-M1`)** — `src/solvers/hybrid.jl:2096-2136`: `CalendarTimeInversion` `64 * eps(rq)` snaps crossing at half required exposure in subnormal regime.
- **`R24-M26` (`B-M3` + `C-L2(e)`)** — `src/solvers/final_size.jl:1096-1140, 1198-1208`: `beta_interval` `e / α` overflow + `Inf / Inf = NaN`.
- **`R24-L4` (`B-L1`)** — `src/solvers/discrete.jl:3134-3148`, `src/solvers/individual.jl:1860-1873`: Skip zero-weight donors/reactions before `u <= acc`.
- **`R24-L5` (`B-L2`)** — `src/solvers/individual.jl:2009-2368`, `src/solvers/order_stat.jl:355-584`: Add `chronic_u_eff_exp` companion vector.

---

## Tracked Non-Bug Performance Inefficiencies (Deferred)

1. `src/lowrank_epn.jl:308-316, 555-560, 586-590`: Recovery loading rebuild scans all `N` nodes instead of active infectious set.
2. `src/volterra_limits.jl:1270-1281`: FCLT loop allocates fresh destination fluctuation vector per step.
3. `src/waning.jl:384-391, 677-682`: Effective susceptibility scans full population; recovery removal linearly scans active infectives.
4. `src/distributions.jl:916-937, 1109-1137`: Repeated log-PMF table construction in `_bounded_discrete_trunc_logccdf` / `_log_atom_prob_comp`.
5. `src/solvers/individual.jl:157`: `_sub_u_eff_exact!` rescans heap on every removal when total `< 1e-12`.
6. `src/inference_ncp.jl:1640-1641`: `_centered_or_asis_mcmc` re-simulates accepted ESS trajectory.
