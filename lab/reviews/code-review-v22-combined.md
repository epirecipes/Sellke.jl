# Round 22 Combined Triangulated Code Audit (`HEAD = ecac7af`)

## Panel & Rotated Slice Coverage
- **Gemini 4 Carbon** ([code-review-v22-gemini4-carbon.md](code-review-v22-gemini4-carbon.md)): Shared `ecac7af` diff + Slice A (16 files) — 0C, 8H, 9M, 1L, 0D (**9/16 Slice A files clean**, including all 7 extensions + `Sellke.jl` + `plotting.jl`).
- **Claude Opus 5.5 (`--effort max`)** ([code-review-v22-claude-opus55.md](code-review-v22-claude-opus55.md)): Shared `ecac7af` diff + Slice B (15 files) — 0C, 0H, 2M, 9L, 0D (**11/15 Slice B files clean**).
- **Codex GPT-6.3 Astra (`high`, live Julia 1.13.4)** ([code-review-v22-codex-gpt63astra.md](code-review-v22-codex-gpt63astra.md)): Shared `ecac7af` diff + Slice C (11 files) — 0C, 5H, 31M, 8L, 0D (all live-reproduced in Julia 1.13.4).

**Total deduplicated confirmed findings:** **0 Critical, 13 High, 38 Medium, 15 Low, 0 Doc = 66 unique confirmed bugs** (0 false positives; 20/42 source files clean across Slices A & B).

## Deduplicated Confirmed Inventory (3 Implementation Batches)

### Batch 1 — Slice B + Shared Core/Solvers/DSL (`src/{dsl,adapter,problem}.jl`, `src/solvers/{individual,hybrid,discrete,rtc}.jl`)
1. **`R22-H1`** (`G22-H1`, `X22-M6`, `src/dsl.jl:79-93`): `_safe_scaled_div` normalizes `a` without `b` (overflowing subnormal ratios) and blows up Dual partials when primal `a` is tiny.
2. **`R22-H2`** (`G22-H2`, `src/solvers/individual.jl:1402-1420`): `use_l1_B` overflow scaling regresses when `u_eff` sum overflows (`l1_B = [1, 1], u_eff = [1e308, 1e308]`).
3. **`R22-M1`** (`C22-M2`, `src/solvers/hybrid.jl`): `[threshold = ...]` agents infected at zero hazard across all 4 inverters (CHV `tol_g` acceptance at zero pressure; Calendar/Analytic/Quadrature accepting `rem_Q == 0` without checking positive hazard).
4. **`R22-L1`** (`X22-L1`, `src/problem.jl:67-69, 88-90`, `src/adapter.jl:560-562, 576`): `Float64(typemax(Int)) == 2^63` rejects valid `typemax(Int)` initial counts.
5. **`R22-L2`** (`C22-L1`, `C22-L2`, `C22-L7`, `C22-L9`, `src/solvers/discrete.jl`): partial-step `maxevents` check before deferral (3 sites), eager `MaxIters` in zero-duration drains (3 sites), donor-reaction weight overflow (`L618-655`), and `_discrete_step_time` `NaN` when `step_idx * dt` overflows (`L34-40`).
6. **`R22-L3`** (`C22-L5`, `src/dsl.jl:1132-1149`): `@species S(t) = 99, [susceptibility = ...]` fails to unwrap single-expression `:block`.
7. **`R22-L4`** (`C22-L6`, `src/solvers/rtc.jl:196, 245-251, 294-303`): absolute `const_tol = 1e-12` throws "Negative residual" on large injected RTC budgets.

### Batch 2 — Slice A (`src/{convert,volterra_limits,tree,lowrank_epn,waning,deterministic,discrete_methods}.jl`, `src/problem.jl`)
8. **`R22-H3`** (`G22-H3`, `src/volterra_limits.jl:155-211`): `_atom_fired_at_volterra` misclassifies `MixtureModel` atoms spanning a snapped boundary + `LocationScale(σ < 0)` non-recursive.
9. **`R22-H4`** (`G22-H4`, `X22-M5`, `src/tree.jl:93-153`): `_FenwickPool` permanently zeroes small active weights after overflow rescale.
10. **`R22-H5`** (`G22-H5`, `src/convert.jl:2556-2600`): `SellkeChainBinomial` executes zero-`dt`/wrong-size steps when `dt < eps(t0)`, hangs for `step_range_cb === nothing`, and throws `InexactError` on `floor(Int, ΔT/dt)`.
11. **`R22-H6`** (`G22-H6`, `src/volterra_limits.jl:948-967, 1106-1120`): `to_volterra_fclt` produces `NaN` via `Inf - Inf` in `J_raw` and `0.0 * Inf` in `phi1 * lin_h`.
12. **`R22-H7`** (`G22-H7`, `src/lowrank_epn.jl:798-831, 864-866`): `final_size_correlated_traits` skips nodes when `q / A[i] == Inf` while `H == Inf`; `simulate_correlated_traits` overflows/underflows `W_inf`.
13. **`R22-H8`** (`G22-H8`, `src/waning.jl:498-501`): `simulate_waning` flags premature `MaxIters` when `n_events == maxevents` and no further event occurs before `t1`.
14. **`R22-M2`** (`G22-M1`, `C22-M1`, `C22-L3`, `src/convert.jl:2087-2101, 2434-2446`): `init_cb` missing `u_modified!(integrator, false)` (double-saving `t0` under `FunctionMap` + user callback) and `DiscreteProblem(...; callback = nothing)` clobbering `init_cb`.
15. **`R22-M3`** (`G22-M2`, `G22-M3`, `src/lowrank_epn.jl:751, 762, 991-1015`): `draw_correlated_traits` `sum(A)/Nf` and `eab` overflow; `build_epn(::Households)` intermediate `bl`/`bg`/`w_loc*dwells` overflow/underflow.
16. **`R22-M4`** (`G22-M4`, `G22-M5`, `G22-M6`, `src/waning.jl`, `src/deterministic.jl`, `src/problem.jl`): `simulate_waning` flushes `save_grid` before draining tied infections and drops tied infections at `t1`; `SellkeWaning` rejects `save_events = false` / `save_transmission_tree = false` and ignores call-site overrides; `_waning_interval_integral` cancels / returns negative for `a1 < a0`.
17. **`R22-M5`** (`G22-M7`, `X22-M4`, `C22-L4`, `src/deterministic.jl:81-147, 400-427`): `_resolve_deterministic_engine` ignores `save_transmission_tree = true`; `qmc_ensemble` overflows opposite-sign `v - m` and yields `NaN` mean with `se = 0.0` on `Inf`.
18. **`R22-M6`** (`G22-M8`, `src/convert.jl:306-322, 424-431, 630, 666`): subnormal `Exponential(1e-320)` emits `Inf` Catalyst rates.
19. **`R22-M7`** (`X22-M8`, `C22-L8`, `G22-M9`, `G22-L1`, `src/discrete_methods.jl`): `_dm_safe_exp_prod` subnormal precision loss (`eh >= floatmin(Float64)`), `discrete_fluctuation_covariance` `dp_di` underflow, missing `isfinite` / domain validation.

### Batch 3 — Slice C (`src/{distributions,diagnostics,laplace,observations,inference_ncp,experimental,gradients,oracles,rare_events,sensitivity,noise}.jl`)
20. **`R22-H9`** (`X22-H1`, `X22-M3`, `X22-L2`, `src/distributions.jl`, `src/diagnostics.jl`): `_affine_inv_snap` `16*eps` fuzz breaks strict forward-image lattice ordering (`censored` total atom mass `1.5`, `surrogate_rates_competing` `[1,0]`, `_logpdf_ad(1+0.1*Poisson(3), 1.2) == -Inf`); `_safe_cdf(::MixtureModel)` subtracts rounded survival of `1.0`, erasing small censored mixture atoms.
21. **`R22-H10`** (`X22-H2`, `src/distributions.jl:1528-1582`): `surrogate_rates_competing([Pareto(0.4), Pareto(0.4)])` reports finite `mean_min` for divergent infinite mean.
22. **`R22-H11`** (`X22-H3`, `src/distributions.jl:893-918, 2022-2052, 2261-2268`): bounded discrete `truncated(Poisson(1000.), 0, 2)` loses conditional law (`_safe_logccdf` = `-Inf`, `_safe_quantile` = `0.0`).
23. **`R22-H12`** (`X22-H4`, `X22-L4`, `X22-L5`, `src/inference_ncp.jl`): duplicate priors accepted in `ncp_smc`/NCP inference; `_std_norm_neglogccdf` nonmonotone `1e-300` fallback; `_from_unconstrained(Uniform(-1e308, 1e308), 0.0)` overflows difference to `(-Inf, Inf)`.
24. **`R22-H13`** (`X22-H5`, `X22-M24`, `X22-M25`, `X22-M26`, `src/observations.jl`): integer `ρ * sig[k]` overflow; `observed_signal` approximate grid snap jumps past event before replay; `PoissonReporting(1e-200)` underflow `ρ * sig == 0`; `NegativeBinomialReporting` `loggamma(y + ϕ) - loggamma(y + 1)` cancellation at `y = 10^18, ϕ = 2`.
25. **`R22-M8`** (`X22-M7`, `X22-M9`, `X22-M10`, `X22-M11`, `src/diagnostics.jl`): `_gamma_logq_ad` Hessian neighbors still use `log(q)` instead of `log1p(-p)`; `sellke_residuals` sums rates before multiplying by `dt`; `loglikelihood_jump_path(net_jump=true)` overflows `a_match`; `_logccdf_ad(::LocationScale)` return type omits `partype(d.ρ)`.
26. **`R22-M9`** (`X22-M12`, `X22-M13`, `X22-M14`, `X22-M15`, `src/distributions.jl`): autonomous Markov `sum(rates)` overflow fires spuriously at `t = 0`; conflicting `(:A=>:B) => PassageSpec(...; dest=:C)` silently overrides `A -> C`; `sample_conditional_residual` inclusive on collapsed `censored(Uniform(0,1), 2, 2)`; `_integrate_exp_surv` global knot dedup drops order-1 knots.
27. **`R22-M10`** (`X22-M1`, `X22-M2`, `X22-M20`, `X22-M21`, `X22-M22`, `X22-M23`, `X22-L6`, `src/laplace.jl`): `DegreePGF(Binomial)` small-`H` precision/derivative loss at `p >= 0.5`; `DiscreteNonParametric` cap at `700` clips representable Dual derivatives (`exp(705)`); `GammaFrailty` `mean_a * H` overflow; `TweedieFrailty` `k + mean_active * H` overflow in `remaining_susceptibility_var`; `Geometric` PGF derivative `denom^2` underflow; `laplace_sellke_ode` loses small `I0 = 1e-18` in `S0 + I0`; `DegreePGF` accepts non-integer discrete support.
28. **`R22-M11`** (`X22-M16`, `X22-M17`, `src/experimental.jl`): `lowrank_final_size` overflows hazard coordinate before small susceptible loading; `dsa_loglikelihood` stagnates when `I` becomes subnormal.
29. **`R22-M12`** (`X22-M18`, `X22-M19`, `X22-L3`, `X22-M31`, `X22-L8`, `src/gradients.jl`, `src/sensitivity.jl`): `network_sir_cavity_exact` excludes infections at `t == T`; split coupling & auxiliary gradients overflow aggregate propensities (false `t = 0` jumps); `_make_gradient_estimate` SE overflow; `_summarize_counterfactual` `ma - mb` cancellation & `sqrt(vb * va)` overflow.
30. **`R22-M13`** (`X22-M27`, `X22-M28`, `X22-M29`, `X22-M30`, `src/oracles.jl`, `src/rare_events.jl`): `ball_final_size_exact` reflected Bernoulli `AffineDistribution(1, -1, Binomial(1, 0.5))` `0 * Inf`; `rb_order_stat_prob` `loggamma` cancellation at `n = 10^16`; `rare_event_final_size` `β / N` underflow on `Dirac`; unrepresentable tilted `Exponential`/`Gamma` scale overflow.
31. **`R22-L5`** (`X22-L7`, `src/noise.jl:330-358`): `draw_categorical` converts `BigFloat` weights to `Float64` before max-normalization.

## Non-Bug Performance Notes (Tracked Separately)
- `src/volterra_limits.jl:665, 675`: per-pass `Dict` allocations in `_solve_volterra_flln`.
- `src/discrete_methods.jl:186-188`: `vec(μ' * P)` allocations in `discrete_oracle_propagate`.
- `src/waning.jl:399-433`: redundant `foi_at(t)` evaluation across individuals + inner recursive closures.
- `src/solvers/discrete.jl`: per-step `Dict` allocations & `range` construction at `t_end = Inf`.
- `src/adapter.jl:85`, `src/solvers/final_size.jl:1361-1362`, `src/solvers/individual.jl:171-182`, `src/solvers/hybrid.jl:704-817`, `src/lowrank_epn.jl`: buffer/allocation notes deferred to optimization pass.
