# Sellke.jl — Round 11 Combined Triangulated Audit (HEAD `4b2782e`)

**Reviewers:**
- **Gemini 4 Carbon** ([code-review-v11-gemini4-carbon.md](code-review-v11-gemini4-carbon.md))
- **Claude Code (Opus 5.5, max effort)** ([code-review-v11-claude-opus55.md](code-review-v11-claude-opus55.md))
- **Codex (GPT-6.3 Astra, high reasoning)** ([code-review-v11-codex-gpt63astra.md](code-review-v11-codex-gpt63astra.md))

Every finding across all three reports was independently audited against the exact source code and mathematical invariants. All 31 deduplicated findings were confirmed as genuine bugs (0 false positives); performance inefficiencies are separated cleanly below.

---

## Summary Counts (Post-Independent Audit)

| Category | Confirmed Bugs |
|---|---:|
| Critical (`R11-C1`) | 1 |
| High (`R11-H1`–`R11-H12`) | 12 |
| Medium (`R11-M1`–`R11-M10`) | 10 |
| Low & Doc/Vignette (`R11-L1`–`R11-L8`) | 8 |
| **Total Confirmed Actionable Bugs** | **31** |
| Performance & Inefficiencies (`P1`–`P6`) | 6 highlighted separately |

---

## Critical Bugs (1 Confirmed)

- **R11-C1** *(Codex C1)* — `src/solvers/individual.jl:444`: Mixed `:combined` infection + non-infection groups set `driven_rx_is_inf = false` for all constituent reactions, disabling `[infectivity]` / `@infectivity` weighting (`het_rx_mode = 0`) across `SellkeIndividual`, `SellkeOrderStat`, `SellkeHybrid`, and `SellkeDiscrete`. **Fix:** `grp.is_infection_group || _is_driven_rx_infection(sc, adapted, r_idx)`.

---

## High Bugs (12 Confirmed)

- **R11-H1** *(Claude H1, Codex M1, Claude M1)* — `src/noise.jl:615-755`: Round 10 high Halton prime bases (`137..307`) cause monotone-arc collapse for `N < p` on all non-dwell lanes; secondary `LANE_Q_IND` classes (`c >= 2`) collide on `seq_idx` for agents `1` and `c`; and legacy `s == 1, lo > 1` calls key shift on agent ID. **Fix:** keep exact base-2 van der Corput for canonical single-dwell `(LANE_DWELL, sub=0, stage=0)` and use a Besicovitch-independent Farey-safe `sqrt(prime)` Kronecker/Weyl sequence for all other dimensions (stratified for every `N >= 1` and provably multidimensional independent); restrict `lo` fallback to `isempty(noise.class_n_sus) && sub == 0 && s == 1 && lo > 1` with class-only shift.
- **R11-H2** *(Gemini H1, Codex H3)* — `src/volterra_limits.jl:111-168`: `_competing_interval_weights!` drops 100% of exit mass for competing `Dirac(0.0)` (`v <= a0` at `a0 = 0`) and splits simultaneous discrete atoms (`DiscreteNonParametric`) symmetrically instead of first-index tie-breaking. **Fix:** exact atom-by-atom discrete + continuous competing-interval integration using `_collect_discrete_atoms!`, `_atom_prob_comp`, `_surv_strict_comp`, and `_surv_inclusive_comp`.
- **R11-H3** *(Codex H1)* — `src/solvers/hybrid.jl:1976-1986, 2576`: `CHVInversion` and `QuadratureInversion` scale `tol_t` by `abs(t_limit)` / `abs(hi)`, dropping crossings or terminating bisection immediately at large calendar origins (`t0 = 1e9` or `20000`). **Fix:** scale tolerances by segment span `t_limit - t` / `best_t - t` and check threshold hits directly when `res_chv.status === :hit`.
- **R11-H4** *(Codex H2)* — `src/rare_events.jl:353-395`, `src/deterministic.jl:242`: `_verify_linear_sir_hazard` misses `(S - 1)(I - 1)` interaction terms, and `continuum_sellke` skips verification when `h_tot == 0.0` (bypassed by `(I - 1)^2`). **Fix:** add joint `(S, I)` interaction probes + actual `u0` probe and verify unconditionally even if `h_tot == 0.0`.
- **R11-H5** *(Gemini H2)* — `src/sensitivity.jl:111-123, 889-934`: `_select_coupled_alg` omits `!_has_susceptibility_kernels`, routing waning models to `SellkeOrderStat()` and crashing `coupled_fd_gradient`/`compare_interventions`/`sellke_sobol`; `compare_couplings` similarly misses `@susceptibility`. **Fix:** add `!_has_susceptibility_kernels` guard to `_select_coupled_alg` and clear `ArgumentError` in `compare_couplings`.
- **R11-H6** *(Gemini H3)* — `src/sensitivity.jl:659-676`: `retrospective_counterfactual` drops pre-`t_intervene` parameter shifts from `prob_post_alt`. **Fix:** propagate active pre-`t_int` parameter shifts onto `prob_post_alt` unless explicitly overridden by `alt_interventions` at `t <= t_int`.
- **R11-H7** *(Codex H4, Gemini H4, Codex M6, Codex M7 part 1)* — `src/observations.jl:157-210, 320-321`: `_eval_solution_states_exact` fails to reject truncated `MaxIters` solutions, ignores algorithm-level `StatePulse`s on `sol.alg`, fails on unsorted `PrevalenceSurvey` query times, and jumps across grid spacing at `t = 1e12`. **Fix:** reject non-`Success` solutions, check both `sol.prob` and `sol.alg` state pulses, sort-permute query times during event replay, and bound on-grid match tolerance by `0.25 * grid_gap` picking the closer neighbor.
- **R11-H8** *(Codex H5, Codex M7 part 2)* — `src/deterministic.jl:338-375`: `qmc_ensemble` allows forwarded `noise`/`seed`/`replicate` kwargs to override `QMCSellkeNoise` and silently consumes `MaxIters`-truncated solutions. **Fix:** reject `:noise`/`:seed`/`:replicate` in `kwargs` and enforce `sol.retcode === ReturnCode.Success`.
- **R11-H9** *(Codex H6, Gemini M2)* — `src/deterministic.jl:168-205`: `continuum_sellke` silently ignores non-`:fresh` `prob.initial_condition`. **Fix:** require `prob.initial_condition === :fresh`.
- **R11-H10** *(Gemini H5)* — `src/deterministic.jl:173-176`, `src/rare_events.jl:405-408`: `continuum_sellke`, `_extract_single_sir_params` (`rare_event_*`, `SellkeWaning`) silently freeze `~ Dist(t)` enabling-time-dependent dwells at `t = 0`. **Fix:** reject `any(sp -> sp.has_time_dep, values(auto_specs))`.
- **R11-H11** *(Codex H7)* — `src/inference_ncp.jl:564-592`: `_to_unconstrained` clamps `x - b.lo` at `1e-12`, collapsing valid small-scale continuous priors like `Exponential(1e-15)`. **Fix:** clamp at `1e-300` (and `1e-15` for bounded `[lo, hi]`).
- **R11-H12** *(Gemini H6)* — `src/gradients.jl:289-294`: `score_function_gradient` crashes on `:labelled`/`:coupled`/`:rtc` Markov models with `SellkeAuto()` and silently returns wrong continuous-time gradients when given `SellkeDiscrete`/`SellkeNetwork`. **Fix:** select `_select_auto_alg(prob)` when `equivalence !== :counts || level === :rtc`, and reject non-continuous/structured solvers upfront.

---

## Medium Bugs (10 Confirmed)

- **R11-M1** *(Codex M2, Claude L2)* — `src/laplace.jl:1117-1215`: `dwell_laplace(::Weibull, s)` loses accuracy for `α < 0.3` (`Weibull(0.0001, 1)`), returns `NaN` at `s = 1e100`, and overflows prematurely at `s = -53`. **Fix:** asymptotic initial guess `z_guess = min(0.0, -α * log(max(1.0, sθ / α)))`, `exp(M + log(acc * h_z))` log-scale finalization, and split adaptive Gauss–Legendre in $t = (T/\theta)^\alpha$ for $0 < \alpha < 0.5, s > 0$.
- **R11-M2** *(Codex M3)* — `src/laplace.jl:772-794`: `i0 = 0` multi-hit upper-branch search misses narrow positive peaks. **Fix:** dense hybrid grid + golden-section maximization on 3-point local maxima before Brent bracketing.
- **R11-M3** *(Codex M4)* — `src/laplace.jl:1416-1434`: `diagnose_frailty_vs_multihit` classifies monotonically non-decreasing `[1, 1, 3]` (`frac_inc == 0.5, n_dec == 0`) as `:homogeneous`. **Fix:** accept `n_inc > 0 && n_dec == 0` (and symmetrically `n_dec > 0 && n_inc == 0`).
- **R11-M4** *(Codex M5, Gemini L1)* — `src/solvers/discrete.jl`: Uncapped `16 * eps(t)` exceeds `dt` at `t0 = 1e12, dt = 1/1024`, while outer loop / interventions / save_grid still used unscaled `1e-12`. **Fix:** unified `_discrete_time_tol(t_ref, dt) = min(0.25 * dt, max(1e-12, 4.0 * eps(max(abs(t_ref), 1.0))))`.
- **R11-M5** *(Codex M8)* — `src/diagnostics.jl:376-389`: Infinite-horizon `loglikelihood_jump_path` with alternative parameters returns `0.0` instead of `-Inf` when terminal exit rate `> 0`. **Fix:** check terminal exit rate under `isinf(tspan[2]) && retcode == Success` in both event and `net_jump` modes.
- **R11-M6** *(Codex M9)* — `src/problem.jl:406-407`: `DeterministicSellke` solutions evaluate parameter-dependent `@observables` using stale `t = 0` parameters. **Fix:** resolve problem + algorithm interventions via `_resolve_problem_interventions`.
- **R11-M7** *(Codex M10, Gemini M1, Claude L1)* — `src/waning.jl:720-725`: Zero-duration `waning_flln` returns `βf * i0f` instead of `βf * i0f / N_tot` and skips `N_tot > 0` validation. **Fix:** validate non-negativity and `N_tot > 0`, return `βf * (i0f / N_tot)`.
- **R11-M8** *(Codex M11)* — `src/waning.jl:398, 456-523`, `src/lowrank_epn.jl:212, 284-320`: Simultaneous terminal recoveries coinciding with an infection at `t == t1` are dropped. **Fix:** drain simultaneous recoveries tied at `t` and flush `save_grid` after terminal infections.
- **R11-M9** *(Codex M12)* — `src/oracles.jl:477-482`: `ctmc_absorption` silently returns `dprobs = zeros` when the initial state is absorbing at `θ` but has nonzero `dQ[init, :]`. **Fix:** throw `DomainError` when `any(!iszero, @view dQ[init, :])`.
- **R11-M10** *(Gemini M3, M4)* — `src/stratify.jl:139, 467-487`, `src/solvers/rtc.jl:355`: Reject `@susceptibility` (`SusceptibilityKernel`) cleanly in `stratify` and direct `simulate_rtc`.

---

## Low Bugs & Doc/Vignette Errors (8 Confirmed)

- **R11-L1** *(Codex L1)* — `src/laplace.jl:573-576, 606-611`: Add analytic `effective_hazard(::MultiHitThreshold, H)` for `Weibull` and fix `remaining_susceptibility_var` at `H = 0` for `α == 2` (`-2/θ²`) and `α > 2` (`0.0`).
- **R11-L2** *(Codex L2)* — `src/laplace.jl:1094-1108`: Use `exp(-α * log1p(sf * θ))` for `Gamma`/`Erlang` and rationalized `exp(-2μ*sf / (1 + sqrt(1 + 2μ²*sf/λ)))` for `InverseGaussian`.
- **R11-L3** *(Codex L3)* — `src/laplace.jl:1313-1360`: Reformulate `euler_lotka_r` in dimensionless `x = r * μ` for full time-unit invariance.
- **R11-L4** *(Codex L4)* — `src/gradients.jl:123-132`: Guard small-slope shortcut in `hybrid_saltation_sensitivity` by dimensionless `abs(k * Qf / rate0) < 1e-12` instead of `abs(k) < 1e-12`.
- **R11-L5** *(Codex L5, Gemini L3)* — `src/discrete_methods.jl:73, 256, 789`: Handle `N == 0` cleanly in `build_discrete_sir_oracle` (zero `dP`), require `N >= 1` in `discrete_score_gradient`, and validate `β >= 0, γ >= 0` in `discrete_fluctuation_covariance`.
- **R11-L6** *(Gemini L2)* — `src/inference_ncp.jl:1273-1280`: Reject `save_events = false` upfront in `_centered_or_asis_mcmc`.
- **R11-L7** *(Codex L6)* — `docs/src/vignette_nonmarkovian.md:5`: Clarify that exact Markovian surrogate preservation applies to single-exit/`@branch` compartments (composite external exits require `surrogate_rates_composite` / converters).
- **R11-L8** *(Codex L7, Claude L3)* — `src/noise.jl:494`, `vignettes/16_deterministic_and_qmc_sellke.qmd:11`, `docs/src/index.md:28-29`: Update deterministic-noise sequence description and move "network cavity" to Parts III–IV (Vignette 14).

---

## Performance & Inefficiencies (Highlighted Separately)

- **P1** *(Codex P1, Claude P1)* — `src/noise.jl:541-547`: `_harmonic_threshold` is $O(k)$ per call -> $O(N^2)$ initialization for per-agent deterministic pools.
- **P2** *(Codex P2)* — `src/inference_ncp.jl:63`: `Float64.(collect(z))` allocates two full copies of `z::Vector{Float64}`.
- **P3** *(Codex P3, Gemini P4)* — `src/oracles.jl:448`, `src/discrete_methods.jl:153-155`: `vec(v' * P)` allocates per iteration instead of double-buffered `mul!`.
- **P4** *(Gemini P1)* — `src/gradients.jl:575-577`: `coupled_fd_gradient` calls `remake(prob; p = ...)` inside the replicate loop instead of hoisting `prob_hi` / `prob_lo` outside.
- **P5** *(Gemini P2, Claude P2)* — `src/waning.jl:431-503`: `simulate_waning` performs $O(N)$ linear scans on every step.
- **P6** *(Gemini P3, P5)* — `src/sensitivity.jl:909-941`, `src/solvers/hybrid.jl:2549-2590`: Per-replicate `remake` in `compare_couplings` and per-call `_QuadGroupIntegrand` allocation in `QuadratureInversion`.
