# Sellke.jl — Round 10 Combined Triangulated Audit (HEAD `b709b20`)

**Reviewers:**
- **Gemini 4 Carbon** ([code-review-v10-gemini4-carbon.md](code-review-v10-gemini4-carbon.md))
- **Claude Code (Opus 5.5, max effort)** ([code-review-v10-claude-opus55.md](code-review-v10-claude-opus55.md))
- **Codex (GPT-6.3 Astra, high reasoning)** ([code-review-v10-codex-gpt63astra.md](code-review-v10-codex-gpt63astra.md))

Every finding across all three reports was independently audited against the exact source lines (and live mathematical/Julia invariants where applicable). Zero findings were accepted blindly; non-bug ecosystem notes and performance inefficiencies are explicitly separated.

---

## Summary Counts (Post-Independent Audit)

| Category | Confirmed Bugs | Non-Bug / External |
|---|---:|---:|
| Critical (`R10-C1`–`R10-C2`) | 2 | 0 |
| High (`R10-H1`–`R10-H16`) | 16 | 0 |
| Medium (`R10-M1`–`R10-M19`) | 19 | 0 |
| Low & Doc/Vignette (`R10-L1`–`R10-L17`) | 17 | 1 (upstream PDMP/Catalyst JumpProcesses compat) |
| **Total Confirmed Actionable Bugs** | **54** | **1** |
| Performance & Inefficiencies (`P1`–`P8`) | — | 8 highlighted separately |

---

## Critical Bugs (Confirmed)

- **R10-C1** *(Gemini C1, Claude M8)* — `src/solvers/hybrid.jl:2087`: Undefined `_eval_kernel_ueff!` crashes `SellkeHybrid(QuadratureInversion())` on every `@infectivity` kernel model (`UndefVarError`). **Fix:** call `_update_kernel_u_eff!(qi.u_counts, qi.u_eff, qi.u, qi.inf_dists, qi.has_het_inf, qi.kernel_vec, qi.active_inf_pool, s)`.
- **R10-C2** *(Gemini C2, Claude M3)* — `src/solvers/discrete.jl:2094`: Probability-1 `MultiLayer` local edge (`h_pair = Inf`) with `β_global > 0` pushes `Q[i] - Inf = -Inf` into `glob_heap`; `(isfinite(q_top) && q_top <= A_glob)` breaks on `isfinite(-Inf) == false`, permanently halting all infections. **Fix:** `(q_top < Inf && q_top <= A_glob) || break`.

---

## High Bugs (Confirmed)

- **R10-H1** *(Codex H1+M1, Gemini H1, Claude H1+H2+H4)* — `src/noise.jl:549-680`: Round 9 regression in `_det_draw_index` (bits 28..61 collapse under base-2 radical inversion making competing/multi-stage dwell draws identical; 8-bit `step < 256` limit crashes populations/event counts > 256) plus pre-existing `LANE_Q_IND` ignoring `sub_id` across competing driven exit groups. **Fix:** decouple sequence index `idx` (unbounded `Int`) from multidimensional Halton prime dimension keyed by `(lane, cls, sub_id, stage)` so single-dwell SIR keeps exact 1D van der Corput while competing risks and multi-stage hops get genuinely independent Halton dimensions; restrict closed-form `LANE_Q_IND` to `sub_id == 0`.
- **R10-H2** *(Codex H2)* — `src/laplace.jl:1087-1127`: Round 9 regression in `dwell_laplace(::Weibull, s)` fixed-panel quadrature fails on sharp `Weibull(100, 1)` (`1.825`) and `Weibull(1.5, 1)` (`1.000100`). **Fix:** peak-centered Gumbel log-Weibull variable $z = \alpha \log(T/\theta)$ with composite trapezoidal rule ($\mathcal{L}(s) = \int_{-\infty}^\infty \exp(z - e^z - s\theta e^{z/\alpha})\,dz$, $C^\infty$ and uniform across all $\alpha > 0$).
- **R10-H3** *(Codex H3)* — `src/laplace.jl:677-725`: `_solve_laplace_fixed_point` misses sub-grid negative fold dips on `MultiHitThreshold` with `i0 > 0`. **Fix:** refine every 3-point grid valley with golden-section minimization before selecting the smallest positive root via Brent.
- **R10-H4** *(Codex H4)* — `src/inference_ncp.jl:399, 710, 929, 1332`, `src/discrete_methods.jl:566`: Caller-supplied `noise`/`seed`/`replicate` in `kwargs...` overrides internal `GaussianSellkeNoise` / `_CensusNoiseWrapper`. **Fix:** reject `:noise`, `:seed`, `:replicate` in `kwargs`.
- **R10-H5** *(Codex H5)* — `src/inference_ncp.jl:560`: `_make_bijection` accepts discrete priors, producing out-of-support continuous posterior samples. **Fix:** require `d isa ContinuousUnivariateDistribution`.
- **R10-H6** *(Codex H6)* — `src/volterra_limits.jl:110-211, 507-520, 840-850`: Volterra FLLN/FCLT discards autonomous reaction counter increments (`I --> R + C`). **Fix:** record and accumulate counter stoichiometry on autonomous exits in both FLLN and FCLT.
- **R10-H7** *(Codex H7)* — `src/volterra_limits.jl:152-192`: Competing `Dirac` exits with distinct atoms in the same grid cell split 50/50 instead of 100% to the earlier atom. **Fix:** resolve earliest `Dirac` atom `v_min` inside `(a0, a1]` analytically before continuous/later-atom routes.
- **R10-H8** *(Codex H8)* — `src/waning.jl:156-161`: `_waning_asymptotic_sus` returns `max_sus` when `ω == 0.0`, producing bogus reinfections and endemic equilibrium. **Fix:** return `0.0` when `ω == 0.0` for `ExponentialWaning` / `DelayedExponentialWaning`.
- **R10-H9** *(Codex H9)* — `src/rare_events.jl:468-475`: `_extract_single_sir_params` accepts autonomous reinfection cycle `I --> E --> I`. **Fix:** reject `r_dest == i_idx || r_dest in precursor_set`.
- **R10-H10** *(Codex H10)* — `src/rare_events.jl:410-440`, `src/deterministic.jl:239-268`: Two-point probes (`I = 1, 2`) miss nonlinear hazards like `1 + (I-1)*(I-2)`. **Fix:** multi-point rational/integer + `I = 0` + initial-state linearity and `S`-invariance probe helper.
- **R10-H11** *(Codex H11, Claude M4)* — `src/sensitivity.jl:655-659`: `retrospective_counterfactual` double-applies `StatePulse` at `t_intervene` in `prob_post_base`. **Fix:** strip `state_pulses` with `iv.time <= t_int` from `prob_post_base` while retaining active parameter shifts.
- **R10-H12** *(Codex M2, Gemini H2, Claude H3)* — `src/gradients.jl:533-538`: Round 9 regression — copy-pasted `score_function_gradient` guard in `coupled_fd_gradient`. **Fix:** remove top-level guard; keep finite-horizon check inside `coupling === :split`.
- **R10-H13** *(Gemini H3)* — `src/rare_events.jl:390,393,451`, `src/deterministic.jl:192,226`, `src/waning.jl:572`, `src/sensitivity.jl:567`, `src/inference_ncp.jl:118`: `!isempty(auto_specs[a].dists)` treats `@branch` compartments as absorbing. **Fix:** replace with `_is_active_auto_spec(auto_specs[a])` (`policy !== :absorbing`).
- **R10-H14** *(Gemini H4, H5)* — `src/classify.jl:954`, `src/solvers/final_size.jl:244,259,264`: `classify_params` and `final_size(report, ...)` fail to disqualify `@susceptibility`, and `final_size` restricts `noise` to `SellkeNoise` instead of `AbstractSellkeNoise`. **Fix:** disqualify `@susceptibility` in both and widen `noise::Union{Nothing, AbstractSellkeNoise}`.
- **R10-H15** *(Gemini H6, Codex M8)* — `src/inference_ncp.jl:344-347, 1271-1273`: `centered_da_mcmc`/`asis_sellke_mcmc` accept multi-outcome single-group driven models; `_validate_gaussian_lane_census!` allowlists incompatible `SellkeRTC`, `SellkeNetwork`, and structured-contact `SellkeDiscrete`. **Fix:** reject multi-outcome driven groups in `_centered_or_asis_mcmc` and reject `SellkeRTC`, `SellkeNetwork`, and structured-contact `SellkeDiscrete` in `_validate_gaussian_lane_census!`.
- **R10-H16** *(Claude H5)* — `src/solvers/hybrid.jl:1985`: `_step_chv!` rejects `[threshold]` crossings with `-tol_g <= v < -1e-9 * scale_q` after DOPRI5 root-finder stops at `tol_g`. **Fix:** align threshold acceptance tolerance with `inv_alg.abstol + inv_alg.reltol * scale_q`.

---

## Medium Bugs (Confirmed)

- **R10-M1** *(Codex M3)* — `src/gradients.jl:663`, `src/oracles.jl:160-195,237`: Negative boundary derivatives (`rates[r] == 0, dr < 0`) dropped in `auxiliary_path_gradient` and `build_ctmc_oracle`.
- **R10-M2** *(Codex M4)* — `src/gradients.jl:123-150`: Catastrophic cancellation in `hybrid_saltation_sensitivity` for small nonzero `η`.
- **R10-M3** *(Codex M5)* — `src/deterministic.jl:173-188`: `continuum_sellke` silently ignores custom `[threshold]` distributions.
- **R10-M4** *(Codex M6, Gemini M1)* — `src/deterministic.jl:199-201`, `src/rare_events.jl:362`, `src/waning.jl:578,597`: Counter species and extra absorbing compartments inflate `N` / `R0_init` / `SellkeWaning` `β`.
- **R10-M5** *(Codex M7)* — `src/sensitivity.jl:88-103`: `_auto_sobol_lanes` omits driven outcome branching.
- **R10-M6** *(Codex M9)* — `src/inference_ncp.jl:712,929`, `src/discrete_methods.jl:566`: Missing `sol.retcode === ReturnCode.Success` check allows `MaxIters`-truncated trajectories into likelihoods.
- **R10-M7** *(Codex M10)* — `src/deterministic.jl:359-388`: `qmc_ensemble` accepts `DeterministicSellke()` which ignores `QMCSellkeNoise`.
- **R10-M8** *(Codex M11)* — `src/laplace.jl:1344-1362`: `diagnose_frailty_vs_multihit` increment threshold is not grid-resolution invariant.
- **R10-M9** *(Codex M12)* — `src/observations.jl:225-244`: `observed_signal` silently extrapolates stale state on off-grid `saveat` times even when `sol.events` is available.
- **R10-M10** *(Gemini M2, Claude Low)* — `ext/SellkeJumpProcessesExt.jl:212`: Direct `.seed`/`.replicate` access crashes on non-`SellkeNoise` tapes.
- **R10-M11** *(Gemini M3)* — `src/sensitivity.jl:873-916`: `compare_couplings` crashes on `@infectivity`, heterogeneity, `[threshold]`, and `:labelled`/`:coupled` models.
- **R10-M12** *(Gemini M4)* — `src/diagnostics.jl:325-336`: `loglikelihood_jump_path(sol, pmap)` omits newly activated reactions sharing net stoichiometry with a zero-pruned reaction.
- **R10-M13** *(Claude M1)* — `src/convert.jl:2231`: `DiscreteProblem(prob; dt)` does not forward `dt = dtf` for external SciML solvers (`FunctionMap()`).
- **R10-M14** *(Claude M2)* — `src/solvers/network.jl:127-160`: `_select_initial_infected_nodes` misassigns zero-pruned non-`S` driven classes as `S`.
- **R10-M15** *(Claude M5)* — `src/solvers/individual.jl:851,917,1331,1388`, `src/solvers/discrete.jl:964,997,1088,1121`: `save_transmission_tree = true` returns empty tree under `exit_grouping = :combined` with non-infection exits.
- **R10-M16** *(Claude M6)* — `src/convert.jl:481-492`: `:composite` Markov surrogate ignores competing race between internal `@branch` and external exits.
- **R10-M17** *(Claude M7)* — `src/solvers/discrete.jl:1157,2262,2850`: Fixed `1e-12` tolerance fails at calendar-scale times `|t| >= 2^14`.
- **R10-M18** *(Claude M9)* — `src/adapter.jl:125`: `_species_symbol` uses byte index `idx - 1` instead of `prevind(str, idx)` (crashes on non-ASCII species names).
- **R10-M19** *(Claude M10)* — `src/sensitivity.jl:421-424`: `compare_interventions` pulse `force_per_agent` alignment skipped when caller explicitly passes `SellkeHybrid()`.

---

## Low Bugs & Doc/Vignette Errors (Confirmed)

- **R10-L1** *(Codex L1)* — `src/inference_ncp.jl:433-439`: Specialized `draw_dwell(::GaussianSellkeNoise, ::Exponential, ...)` avoids upper-tail clipping.
- **R10-L2** *(Codex L2, Gemini L2)* — `src/gradients.jl:1001-1004`: `randomized_cavity_gradient` returns `NaN` when `n_sus == 0`.
- **R10-L3** *(Codex L3)* — `src/waning.jl:715-725`: `waning_flln` zero-duration `(t0, t0)` divides by `h = 0`.
- **R10-L4** *(Codex L4)* — `src/inference_ncp.jl:900`: `ncp_smc` accepts `max_temps <= 0`, returning untempered prior with `log_evidence = 0.0`.
- **R10-L5** *(Codex L5)* — `src/noise.jl:733-751`: Missing documented `QMCSellkeNoise(replicate; shift_seed = ...)` constructor.
- **R10-L6** *(Codex L6)* — `src/discrete_methods.jl:161`: `discrete_oracle_propagate` fails on documented 3-arg `(S, I, R) -> Real` callback.
- **R10-L7** *(Gemini L1)* — `src/gradients.jl:627`: Missing `isfinite(t_end)` guard in `auxiliary_path_gradient`.
- **R10-L8** *(Gemini L3)* — `src/waning.jl:591-592`: `solve(prob, SellkeWaning(); replicate = r)` downgrades non-`SellkeNoise` tapes.
- **R10-L9** *(Gemini L4)* — `src/lowrank_epn.jl:201-215`, `src/waning.jl:379-410`: `saveat` not validated/filtered to `[t0, t1]`.
- **R10-L10** *(Claude Low)* — `src/problem.jl:247`: Partial `remake(prob; u0 = [:I => 10])` falls back to system defaults instead of `prob.u0`.
- **R10-L11** *(Claude Low)* — `src/lowrank_epn.jl:735`: `floor(Int, log(u) / log1mp)` throws `InexactError` for tiny rates `≲ 7e-20`.
- **R10-L12** *(Claude Low)* — `src/solvers/network.jl:725 vs 731`: SIS recover-to-S calls `update_neighbors!` before `node_comp[j] = s_sp`.
- **R10-L13** *(Claude Low)* — `src/solvers/hybrid.jl:2955-2965`: `maxevents`-th event absorbing the system flags `MaxIters` instead of `Success` and drops trailing `saveat`.
- **R10-L14** *(Claude Low)* — `src/solvers/hybrid.jl:195-196`: Positional `SellkeHybrid(inv, cf, ivs)` does not sort interventions by time.
- **R10-L15** *(Claude Low)* — `src/solvers/hybrid.jl:2695,2700`: Aggregate `pack_entity_id(g_star, rk)` can collide with pooled agent IDs under CHV/Thinning `[threshold]` groups.
- **R10-L16** *(Claude Low)* — Misplaced public docstrings on private helpers in `src/diagnostics.jl:65`, `src/oracles.jl:97`, `src/tree.jl:224`, `ext/SellkeReproductiveNumbersExt.jl:6`.
- **R10-L17** *(Gemini L5–L6, Claude Low)* — Doc/vignette factual mismatches in `README.md:26`, `docs/src/index.md:27-30`, `vignettes/21_global_sensitivity_and_coupled_counterfactuals.qmd:15`, `vignettes/29_mass_asymptomatic_testing_and_control.qmd:109`.

### Non-Bug / External Ecosystem Note
- `PiecewiseDeterministicMarkovProcesses` 0.0.12 requires `JumpProcesses ^9.2` while `Catalyst 17.2` requires `JumpProcesses 10`; this is an upstream ecosystem incompatibility (handled via isolated `benchmark/env_pdmp` and weakdep extension).

---

## Performance & Inefficiencies (Highlighted Separately)

- **P1** *(Codex P1)* — `src/oracles.jl:412-433`: Uniformization `1 - sum_w > tol` can stall at 100,001 iterations due to accumulated floating-point rounding after Poisson weights underflow (e.g., `t = 200, 500`). *(Safe termination guard `k > λt && w == 0.0` will be included as a surgical safety/termination fix.)*
- **P2** *(Codex P2)* — `src/inference_ncp.jl:63`: `Float64.(collect(z))` makes two full copies of `z::Vector{Float64}`.
- **P3** *(Codex P3, Claude Perf)* — `src/gradients.jl:1136-1160`: `network_sir_message_passing` uses $O(d^3)$ nested loops instead of $O(d)$ prefix/suffix leave-one-out products.
- **P4** *(Claude Perf)* — `src/noise.jl:541-547`: `_harmonic_threshold` is $O(k)$ per call ($O(S_0^2)$ setup for deterministic per-agent pools).
- **P5** *(Gemini Perf 1)* — `src/diagnostics.jl:302-313`: `loglikelihood_jump_path` recompiles propensities per call instead of reusing cached `_get_param_propensity_rgf`.
- **P6** *(Gemini Perf 2)* — `src/lowrank_epn.jl:811-826`: `epn_component_summary` runs $2N$ separate BFS traversals.
- **P7** *(Gemini Perf 3, Claude Perf)* — `src/solvers/hybrid.jl:703-748`: `_remove_auto_occupants_random!` rebuilds full heap and allocates `collect(1:m)` on every `StatePulse`.
- **P8** *(Claude Perf)* — Allocations in `QuadratureInversion` (`hybrid.jl:2517-2580`), `_coupled_ode_rhs!` (`convert.jl:1755-1769`), global lock on age-table flush (`distributions.jl:1369-1381`), and double scan of `active_local_nodes` (`network.jl:523-588`).
