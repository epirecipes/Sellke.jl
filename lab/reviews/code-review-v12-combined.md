# Sellke.jl — Round 12 Combined Triangulated Audit (HEAD `894ca72`)

**Reviewers:**
- **Gemini 4 Carbon** ([code-review-v12-gemini4-carbon.md](code-review-v12-gemini4-carbon.md))
- **Claude Code (Opus 5.5, max effort)** ([code-review-v12-claude-opus55.md](code-review-v12-claude-opus55.md))
- **Codex (GPT-6.3 Astra, high reasoning)** ([code-review-v12-codex-gpt63astra.md](code-review-v12-codex-gpt63astra.md))

Every finding across all three reports was independently audited against the exact source code and mathematical invariants. All **51** deduplicated findings were confirmed as genuine actionable bugs (`0` false positives); performance inefficiencies are separated cleanly below.

---

## Summary Counts (Post-Independent Audit)

| Category | Confirmed Bugs |
|---|---:|
| Critical (`R12-C1`) | 1 |
| High (`R12-H1`–`R12-H18`) | 18 |
| Medium (`R12-M1`–`R12-M21`) | 21 |
| Low & Doc/Vignette (`R12-L1`–`R12-L11`) | 11 |
| **Total Confirmed Actionable Bugs** | **51** |
| Performance & Inefficiencies | Highlighted separately |

---

## Critical Bugs (1 Confirmed)

- **R12-C1** *(Gemini #1)* — `src/convert.jl:1914-1940`: `_sample_multinomial_seq!` dumps remaining count into `counts[rxs[nr]]` even when `h_buf[nr] == 0.0` due to Float64 subtraction drift (`[1.0, 1e-15, 0.0]` fires the zero-rate 3rd reaction ~9.93% of the time). **Fix:** Find `last_pos = findlast(k -> h_buf[k] > 0.0, 1:nr)`, loop `1:(last_pos - 1)`, and assign remaining `rem > 0` to `counts[rxs[last_pos]]`.

---

## High Bugs (18 Confirmed)

- **R12-H1** *(Gemini #5, Codex H1, Claude M3 — all 3)* — `src/diagnostics.jl:1326-1434`: `loglikelihood_sellke_path` misses `isinf(tspan[2]) && retcode === Success` non-absorption check (both non-autonomous rates and censored autonomous occupants at `τ_c = Inf`); also reject `ReturnCode.Failure` in both `loglikelihood_jump_path` and `loglikelihood_sellke_path`.
- **R12-H2** *(Codex H2)* — `src/diagnostics.jl:662-674, 1044-1108, 1378-1387`: `loglikelihood_sellke_path` rejects its own `DiscreteNonParametric` trajectories on `1–2 ulp` `tk - t_ent` rounding, while `Dirac` admits `1e-10` absolute/relative mismatch outside support. **Fix:** Propagate ULP-based `τ_tol = 8 * eps(max(abs(tk), abs(t_ent), abs(τ), 0.0))` across discrete `_logpdf_ad`, `_logccdf_ad`, `_logsurv_ge_ad`, and remove the `1e-10` Dirac tolerance.
- **R12-H3** *(Gemini #2)* — `src/deterministic.jl:263-271`: `continuum_sellke(prob)` silently ignores `@sellke_network` `@infectivity` kernels and calls nonexistent `_compile_infectivity_kernel`. **Fix:** Use `_get_cached_infectivity_kernels(prob.report)`.
- **R12-H4** *(Gemini #3)* — `src/solvers/hybrid.jl:3736`: `use_pools_outer` includes `|| alg.force_per_agent` while `_hybrid_inner_loop!` (`line 2449`) does not, crashing `SellkeHybrid(CHVInversion()/ThinningInversion(); force_per_agent = true)` on `StatePulse` transfers. **Fix:** Match `use_pools_outer = !is_aggregate_inverter || has_thresh`.
- **R12-H5** *(Gemini #4, Codex M2, Claude M4 — all 3)* — `src/oracles.jl:498-504`: `ctmc_absorption` misses nonzero exit derivatives `dQ[a, :] != 0` on *reachable* absorbing states `a ∈ A` (`probs[a_pos] > 0`). **Fix:** Throw `DomainError` when any reachable absorbing state has nonzero `dQ` row.
- **R12-H6** *(Gemini #6)* — `src/solvers/discrete.jl:253-256, 314-318`: `SellkeDiscrete(; hazard_mode = :probability)` silently treats rate-specified Markovian exits inside `:competing` / `:composite` autonomous specs as continuous-time rates. **Fix:** Reject or convert rate-specified Markovian exits in `:competing`/`:composite` under `:probability` mode with `[0, 1]` validation.
- **R12-H7** *(Codex H3)* — `src/solvers/final_size.jl:924-936`: `_prior_interval_mass_and_sample` falls through non-integer `Dirac(0.5)` into integer discrete rounding, returning `(0.0, NaN)` and zero evidence in `rao_blackwell_posterior`. **Fix:** Handle `prior isa Dirac` explicitly before `DiscreteUnivariateDistribution`.
- **R12-H8** *(Codex H4)* — `src/inference_ncp.jl:584-604, 973-983`: Bounded `_to_unconstrained` clamps at `1e-15` and `ncp_smc` overwrites initial prior draws, distorting `Beta(0.01, 1)` (69% mass `< 1e-16`). **Fix:** Use `log(max(1e-300, x - lo)) - log(max(1e-300, hi - x))`, symmetric tail-safe `_from_unconstrained`, and preserve exact prior draws in `ncp_smc` initialization.
- **R12-H9** *(Codex H5)* — `src/distributions.jl:1341-1375, 1483-1487`: `_sample_euler_lotka_single` quadrature misses `[0, 1]` mass of `DiscreteNonParametric([1, 1e6], [1-1e-9, 1e-9])`, and `s_eff = max(1e-6, scale_hint)` fails on `Gamma(2, 1e-15)`. **Fix:** Exact piecewise-exponential interval sampling for `DiscreteNonParametric` and remove the `1e-6` floor on `s_eff`.
- **R12-H10** *(Codex H6, H7)* — `src/rare_events.jl:353-421, 822-833`, `src/deterministic.jl:245-251`: Finite probes falsely certify nonlinear transmission (`max(I-3, 0)`, `1 + E`, `max(β-1, 0)`). **Fix:** Verify exact symbolic factorization modulo proven conservation laws + symbolic linearity in inferred transmission parameter and structural dwell independence.
- **R12-H11** *(Codex H8)* — `src/observations.jl:168-221`: On-grid tolerance `1e-12 * abs(tk)` snaps off-grid `1e12 + 0.125` to `1e12` when queried alone vs replaying event ledger when paired with `1e12 + 0.5`. **Fix:** Use `max(1e-12, 8.0 * eps(max(1.0, abs(tk))))` capped by `0.25 * gap`.
- **R12-H12** *(Codex H9)* — `src/gradients.jl:263-265, 289-304`: `score_function_gradient` fails to reject algorithm-level `interventions` and `continuous_flow` on `SellkeHybrid(...)`. **Fix:** Check effective algorithm-level `interventions` and `continuous_flow` after resolving `use_alg`.
- **R12-H13** *(Codex H10, H11; Gemini #10, Claude M1)* — `src/sensitivity.jl:635-725`: `retrospective_counterfactual` ignores algorithm-level interventions on `observed_sol`, compiles `alt_interventions` inconsistently between `p_sym_int` and `prob.report.param_values`, and loses entry-epoch dwell laws under pre-`t_int` `carry_autonomous = false` dwell parameter shifts. **Fix:** Use `_solution_interventions(observed_sol)`, compile `alt_interventions` consistently against `prob.report.param_values`, and reject mixed-epoch `carry_autonomous = false` non-exponential dwell shifts.
- **R12-H14** *(Codex H12, M1)* — `src/sensitivity.jl:200-204, 432-438, 635-655`, `src/gradients.jl:379-435, 587-595`: Reject `MaxIters`/non-`Success` solutions across sensitivity and gradient estimators, and reject forwarded `:noise`/`:seed`/`:replicate` kwargs in `compare_interventions` and `sellke_sobol`.
- **R12-H15** *(Codex H13)* — `src/distributions.jl:574-589, 701-707`, `src/volterra_limits.jl:134-144, 272-290`: `_collect_discrete_atoms!` truncates integer enumeration at `100_000` with material probability remaining. **Fix:** Fast-path degenerate `Binomial(n, 0|1)`, skip zero-mass lower tails via `minimum`/`quantile`, and throw an explicit error if the safety cap truncates `surv > 1e-12` (or if survival drops with zero route weight).
- **R12-H16** *(Codex H14)* — `src/solvers/hybrid.jl:2577-2593`: `QuadratureInversion` bisection scales tolerance by initial `best_t - t`, permitting width `100` on `(0, 1e10)`. **Fix:** Scale by current elapsed estimate `hi - t` and check cumulative-hazard bracket residual `acc_hi - acc_lo`.
- **R12-H17** *(Codex H15)* — `src/waning.jl:398-424`, `src/solvers/discrete.jl:858-862, 2055-2057, 2773-2775`: Unrepresentable `dt` (`1e12 + 1e-5 == 1e12`) causes infinite loop in `simulate_waning` and silent premature `Success` in `SellkeDiscrete`. **Fix:** Throw explicit `DomainError`/`ArgumentError` when `t_next <= t` while horizon remains unfinished.
- **R12-H18** *(Codex H16)* — `src/gradients.jl:1011-1017`: `randomized_cavity_gradient` lacks dimension and seed-index validation before `@inbounds` `_sim_network_sir_markov`.

---

## Medium Bugs (21 Confirmed)

- **R12-M1** *(Claude M2)* — `src/diagnostics.jl:342-343`: `loglikelihood_jump_path` merges distinct non-infection `:role` driven reactions; restrict to `exit_grouping === :combined || (grp.is_infection_group && _is_driven_rx_infection(...))`.
- **R12-M2** *(Codex M3)* — `src/diagnostics.jl:395-420`: `loglikelihood_jump_path(..., net_jump = true)` charges survival for invisible zero-net self-transitions `A --> A`.
- **R12-M3** *(Gemini #7)* — `src/deterministic.jl:132-144`: `deterministic_sellke` crashes on `@susceptibility` models (`WaningSellkeSolution` has no field `u`).
- **R12-M4** *(Gemini #8, Codex M11)* — `src/waning.jl:560-634`, `src/problem.jl:748-751`: `solve(prob, SellkeWaning())` drops solve-level `maxevents`, `prob.kwargs`, and unknown kwargs.
- **R12-M5** *(Gemini #9)* — `src/waning.jl:383-393`, `src/lowrank_epn.jl:201-209`: `simulate_waning` and `simulate_lowrank` prepend `t0` even when `t0 ∉ saveat`.
- **R12-M6** *(Gemini #11)* — `src/inference_ncp.jl:1243, 1294-1306`: Reject SIRS re-entry into `S` in `_centered_or_asis_mcmc` and check `us[end][s_idx] > 0`.
- **R12-M7** *(Gemini #12, Codex M16)* — `src/laplace.jl:293-300, 351-358`: Use `exp(-k * log1p(...))` for `GammaFrailty`/`TweedieFrailty` and rationalized `exp(-2 * mean_a * H / (1 + sqrt(1 + 2*σ2*H/mean_a)))` for `InverseGaussianFrailty`.
- **R12-M8** *(Gemini #13, Codex M21)* — `src/laplace.jl:1413-1429`: Smooth small-`|x|` expansion / exact closed forms in `euler_lotka_r` near `R0 = 1`.
- **R12-M9** *(Codex M4)* — `src/gradients.jl:424-434`: Reject nonfinite perturbed log-likelihoods (`DomainError`) in `score_function_gradient` (moving `Dirac(τ)` support).
- **R12-M10** *(Codex M5)* — `src/observations.jl:263-299`: Validate bin edges against `sol.prob.tspan` in reaction-pair `observed_signal`.
- **R12-M11** *(Codex M6)* — `src/observations.jl:447-452, 494-500`: Stable Poisson-limit log-PMF and Gamma–Poisson/Poisson sampling in `NegativeBinomialReporting` for large `ϕ`.
- **R12-M12** *(Codex M7)* — `src/convert.jl:2308-2368`: Scale `rem_dt` and `save_times` tolerances to `dt_use` and calendar-time ULP in `SellkeChainBinomial`.
- **R12-M13** *(Codex M8)* — `src/waning.jl:670-702`: Time-unit-invariant integration window and adaptive scaling in `waning_endemic_equilibrium`.
- **R12-M14** *(Gemini #14, Codex M9)* — `src/waning.jl:364-367`: Handle `w_speed[i] == 0` with `λ_const * boost * waning_curve(0.0) * dt_ab`.
- **R12-M15** *(Codex M10)* — `src/waning.jl:483-485, 520-522`, `src/lowrank_epn.jl:298-300, 324-325`: Drain only recoveries with `t_rec <= t` (exact timestamp tie, never beyond `t1`).
- **R12-M16** *(Codex M12)* — `src/laplace.jl:1045-1051`, `src/waning.jl:774-783`: Right-continuous `surv_at(0.0)` (`Dirac(0.0)` has survival `0.0` at `a = 0.0`, eliminating phantom exposure).
- **R12-M17** *(Codex M13)* — `src/lowrank_epn.jl:530-557`: Exclude `A[i] <= 0.0` from crossing (`Inf <= Inf`) and guard `B[j] == 0.0` against `0 * Inf = NaN` in `final_size_correlated_traits`.
- **R12-M18** *(Codex M14, M15)* — `src/gradients.jl:767-788, 908-922, 1011-1017`: Accept `AbstractMatrix` (materialize `Matrix{Float64}(W)`) and deduplicate/reject duplicate `init_infected` seeds in network cavity estimators.
- **R12-M19** *(Codex M17, M18)* — `src/laplace.jl:592-610, 665-673`: Tail-safe `effective_hazard(::MultiHitThreshold)` via `logpdf - logccdf`, log-sum-exp `remaining_susceptibility_var(::LeakyVaccine)`, and scale-aware bracketing + explicit error in `herd_immunity_threshold`.
- **R12-M20** *(Codex M19, M20, M22)* — `src/laplace.jl:1155-1215, 1320-1378`: Log-domain `Gamma`/`Erlang`/`Weibull` and overflow-free `InverseGaussian` `dwell_laplace`; exact discrete support summation (`support`/`probs` or integer `pdf` / `mgf` where finite) and adaptive lower-tail boundary resolution in generic `dwell_laplace`; remove false-positive 2-quantile MGF divergence heuristic on `Poisson`.
- **R12-M21** *(Codex M23)* — `src/gradients.jl:122-156`: Log-domain softplus crossing & derivative evaluation in `hybrid_saltation_sensitivity` when `rate0` underflows.

---

## Low Bugs & Doc/Vignette Errors (11 Confirmed)

- **R12-L1** *(Gemini #15, Claude L1, Codex L3)* — `src/noise.jl:635-705`, `vignettes/16_deterministic_and_qmc_sellke.qmd:11`: Fix `is_legacy_lo` (`lo >= 1`, `LANE_Q_IND` without `sub == 0`) and clarify Weyl generator wrap-around.
- **R12-L2** *(Gemini #16)* — `src/interventions.jl:596`: Keep `:anon` IDs anonymous in `lift_interventions`.
- **R12-L3** *(Gemini #17)* — `src/sensitivity.jl:886`: Guard `isfinite(t_end)` before appending `t_end` in `simulate_split_coupled`.
- **R12-L4** *(Gemini #18)* — `src/solvers/hybrid.jl:412, 420, 462, 500`: Anchor `_dopri5_integrate!` tolerances to `16 * eps(max(1.0, abs(t)))` instead of `1e-12 * abs(t1)`.
- **R12-L5** *(Gemini #19)* — `src/volterra_limits.jl:533-543`: Copy `driven_flux[n, pos] = d_rx[pos]` unconditionally in `to_volterra_flln`.
- **R12-L6** *(Codex L1)* — `src/waning.jl:59-64`: Overflow-safe reciprocal evaluation in `HillWaning` for `a > a50`.
- **R12-L7** *(Codex L2)* — `src/gradients.jl:948, 1055`, `src/discrete_methods.jl:925`: Use `-expm1(-H)` in cavity probabilities.
- **R12-L8** *(Gemini #20, Codex L4)* — `docs/src/vignette_nonmarkovian.md:5`: Distinguish `surrogate_rates_competing` vs `surrogate_rates_composite`.
- **R12-L9** *(Codex L5)* — `docs/src/vignette_networks_hybrid.md:26-31`: Define `prob_net` and `prob_hh` before the `solve(...)` snippets.
- **R12-L10** *(Codex L6)* — `src/laplace.jl:32-34`: Include `S₀` and `mean_a` in `GammaFrailty` incidence docstring.
- **R12-L11** *(Codex L7)* — `src/noise.jl:128`: Correct `draw_uniform` docstring to 52-bit midpoint uniform on `[2^-53, 1 - 2^-53]`.

---

## Performance & Inefficiencies (Highlighted Separately)

1. `src/noise.jl:541-546`: `O(N^2)` `_harmonic_threshold` initialization for per-agent deterministic pools.
2. `src/volterra_limits.jl:134-144, 272-280, 524`: Repeated atom collection (`O(n^2)`) and per-step `Dict{Int, Float64}` allocation in `to_volterra_flln`.
3. `src/gradients.jl:587-588, 924-925`, `src/discrete_methods.jl:906-907`: Per-replicate `remake` in `coupled_fd_gradient` and `O(MN)` matrices in cavity estimators.
4. `src/inference_ncp.jl:998-1003`: Per-bisection weight vector allocation in `ncp_smc`.
5. `src/lowrank_epn.jl:770`: `build_epn(::MultiLayer)` materializes `O(N^2)` dense graph when `β_global > 0`.
6. `src/waning.jl:431-532, 801-802`: `O(N)` per-step scans, `O(I)` `findfirst` per recovery, and duplicate `N_tot` check.
7. `src/oracles.jl:448`, `src/discrete_methods.jl:153-155`, `src/solvers/hybrid.jl:2522-2555`: Per-step vector/closure allocations (`vec(v' * P)`, `bps`, `_QuadGroupIntegrand`).
