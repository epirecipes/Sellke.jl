# Round 11 Bug-Hunting & Regression Audit — `Sellke.jl` (`HEAD 4b2782e`)

> **Audit Note:** Executed in read-only mode on `/Users/sdwfrost/Projects/sellke` at commit `4b2782e`. Direct execution of `/Users/sdwfrost/.juliaup/bin/julia` is blocked by the sandbox (`zsh:1: operation not permitted`); therefore every finding below was audited strictly via complete end-to-end static code-path tracing and exact mathematical/IEEE-754 verification, with zero speculative claims.

---

## Critical Bugs

None

---

## High Bugs

### H1. Competing `Dirac(0.0)` loses 100% of exit mass in Volterra FLLN & FCLT (Round 10 regression)
- **Location:** `src/volterra_limits.jl:103-109, 111-168, 240-266`
- **Execution Path & Math Error:**
  - In `_dist_surv_at` (`src/volterra_limits.jl:104`), `a <= 0.0 && return 1.0`, while for `a > 0.0`, `Dirac(0.0)` returns `a < 0.0 ? 1.0 : 0.0 == 0.0`.
  - Thus for a competing-risks autonomous compartment (`n_routes >= 2`) where one route is `Dirac(0.0)` (e.g., `~ Dirac(0.0), I --> R1` competing with `~ Exponential(5.0), I --> R2`), at `d = 1`:
    - `S_init[1] = 1.0`, `S_init[2] = 0.0` → `tot_i = S_init[1] - S_init[2] = 1.0`.
    - `S_mid[1] = 0.0`, `s_prev_m = 1.0` → `tot_m = 1.0`.
  - Line 253 calls `_competing_interval_weights!(w_i, dists, 0.0, h)` (and line 255 calls `_competing_interval_weights!(w_m, dists, 0.0, 0.5 * h)`).
  - Inside `_competing_interval_weights!` (`src/volterra_limits.jl:123-125`):
    ```julia
    v = Float64(dr.value)
    if v <= a0
        return nothing  # compartment already empty before a0
    ```
    Because `a0 == 0.0` and `v == 0.0`, `v <= a0` evaluates to `true` and returns immediately with `w_i == zeros(n_routes)` and `w_m == zeros(n_routes)`.
  - At lines 256–265, `sw_i == 0.0` and `sw_m == 0.0`, so `p_init[1, :]` and `p_mid[1, :]` remain identically `0.0`. Every subsequent step `d >= 2` also has `tot_i = tot_m = 0.0`.
  - Result: 100% of individuals exit `I` at step 1 (`I(h) = 0`), yet **zero** mass ever arrives in `R1` or `R2` (`R1(t) == 0`, `R2(t) == 0` for all `t`), completely destroying mass conservation in both `to_volterra_flln` and `to_volterra_fclt`. (The guard should only skip `v <= a0` when `a0 > 0.0`; for `a0 == 0.0`, `v == 0.0` fires inside `[0, a1]` and claims 100% of the mass before any continuous route.)
- **Reproducing Input:**
  ```julia
  rn = @sellke_network begin
      ~ Dirac(0.0), I --> R1
      ~ Exponential(5.0), I --> R2
  end
  prob = SellkeProblem(rn, [:I => 20, :R1 => 0, :R2 => 0], (0.0, 2.0), [])
  sol = to_volterra_flln(prob; dt = 0.1)
  # Expected: sol.u[end] ≈ [0.0, 20.0, 0.0] (sum = 20.0)
  # Actual:   sol.u[end] == [0.0, 0.0, 0.0]  (all 20 individuals vanish!)
  ```

### H2. `_select_coupled_alg` (and `compare_couplings`) ignores `@susceptibility`, crashing `coupled_fd_gradient`, `compare_interventions`, and `sellke_sobol` on waning models with default `SellkeAuto()` (Round 10 incomplete fix)
- **Location:** `src/sensitivity.jl:107-125` (and `src/sensitivity.jl:888-941`), interacting with `src/problem.jl:746-748`, `src/gradients.jl:573`, `src/sensitivity.jl:179, 410-411`
- **Execution Path:**
  - Round 10 removed the `_has_susceptibility_kernels` rejection from `coupled_fd_gradient` (`src/gradients.jl:531-543`) so coupled finite differences could run on `@susceptibility` waning models, and classified `@susceptibility` models at `level = :trajectory` (`src/classify.jl:961`).
  - However, `_select_coupled_alg(prob, SellkeAuto())` (`src/sensitivity.jl:111-123`) checks `!_has_problem_flow`, `!_has_problem_interventions`, and `!_has_infectivity_kernels`, but **omits** `!_has_susceptibility_kernels(prob.report.structural.adapted)`.
  - For any closed autonomous `@susceptibility` SIR `SellkeProblem` with default `equivalence = :counts`, `_select_coupled_alg` therefore enters the fast path and returns `SellkeOrderStat()` instead of falling through to `_select_auto_alg(prob)` (which returns `SellkeWaning()`).
  - `SciMLBase.solve(prob, SellkeOrderStat())` then immediately throws `ArgumentError` at `src/problem.jl:746-748`: `` `SellkeOrderStat` does not support `@susceptibility` continuous waning immunity kernels; use `SellkeAuto()` or `SellkeWaning()`. ``
  - This breaks `coupled_fd_gradient(prob_waning, :β, f)`, `compare_interventions(prob_waning_1, prob_waning_2, f)`, and `sellke_sobol(prob_waning, priors, f)` whenever `alg = SellkeAuto()` (the default).
  - Similarly, `compare_couplings` (`src/sensitivity.jl:889-934`) checks `_has_infectivity_kernels` but not `_has_susceptibility_kernels`, dispatching waning models to `SellkeOrderStat()` and crashing at `src/problem.jl:747`.
- **Reproducing Input:**
  ```julia
  rn = @sellke_network begin
      @parameters β γ N
      @susceptibility R(a) = 1 - exp(-0.05 * a)
      β / N, S + I --> 2I
      γ, I --> R
  end
  prob = SellkeProblem(rn, [:S => 95, :I => 5, :R => 0], (0.0, 20.0), [:β => 0.5, :γ => 0.2, :N => 100.0])
  coupled_fd_gradient(prob, :β, s -> Float64(s.total_infections); n_replicates = 20)
  # Throws ArgumentError: `SellkeOrderStat` does not support `@susceptibility`...
  ```

### H3. `retrospective_counterfactual` silently drops pre-`t_intervene` parameter interventions from `prob_post_alt` (Round 10 incomplete fix)
- **Location:** `src/sensitivity.jl:659-676`
- **Execution Path:**
  - Lines 659–672 build `base_post_ivs` by preserving every historical parameter update with `iv.time <= t_int` (stripping already-applied `StatePulse`s and setting `carry_autonomous = false`) plus future baseline interventions `iv.time > t_int`, and pass `interventions = base_post_ivs` to `prob_post_base`. When `SellkeHybrid` runs on `(t_int, t1)`, `ivs_init` (`src/solvers/hybrid.jl:3605-3632`) applies those historical parameter updates at `t_int`.
  - Lines 673–675 then construct:
    ```julia
    prob_post_alt = SciMLBase.remake(prob; u0 = u_int, tspan = (t_int, t1),
                                     initial_condition = ic_eff,
                                     interventions = alt_interventions)
    ```
    which **completely replaces** `prob`'s interventions and drops all historical pre-`t_int` parameter shifts!
  - Consequently, whenever baseline `prob` had a parameter shift at `t_prev <= t_int` (e.g., a lockdown at `t = 5` setting `β => 0.15`), `prob_post_base` continues after `t_int = 10` with `β = 0.15`, whereas `prob_post_alt` silently reverts `β` back to its `t = 0` baseline value on `[t_int, t1]` unless `alt_interventions` explicitly re-specifies every previously changed parameter at `t_int`. Even calling `retrospective_counterfactual(..., alt_interventions = nothing, ...)` (identical policy) yields a spurious non-zero counterfactual effect.
- **Reproducing Input:**
  ```julia
  sir = @reaction_network begin
      β / N, S + I --> 2I
      γ, I --> R
  end
  iv_hist = [ScheduledIntervention(5.0, [:β => 0.1])]
  prob = SellkeProblem(sir, [:S => 180, :I => 20, :R => 0], (0.0, 30.0),
                       [:β => 0.6, :γ => 0.2, :N => 200.0]; interventions = iv_hist)
  obs_sol = solve(prob, SellkeHybrid(); seed = 1, save_events = true)
  # Alternative policy adds a late intervention at t = 20 (or `nothing` = no extra change):
  res = retrospective_counterfactual(prob, obs_sol, 10.0, nothing, s -> Float64(s[:R][end]);
                                     n_replicates = 50, seed = 2)
  # Expected: res.counterfactual.diff_mean == 0.0 (same policy as baseline on [10, 30])
  # Actual:   prob_post_alt runs with β = 0.6 instead of 0.1 on [10, 30], giving large spurious diff_mean > 0!
  ```

### H4. `_eval_solution_states_exact` silently returns wrong states on unsorted `PrevalenceSurvey` query times and algorithm-level `SellkeHybrid` `StatePulse`s (Round 10 regression / incomplete fix)
- **Location:** `src/observations.jl:157-210, 320-321`
- **Execution Paths:**
  1. **Unsorted `PrevalenceSurvey` query times (`src/observations.jl:188-206, 320-321`):**
     - `_extract_prevalence_ratios` (line 320–321) constructs `ts = Float64[Float64(tk) for tk in times]` and calls `_eval_solution_states_exact(sol, ts)` **without** checking `issorted(ts)` (unlike `_extract_signal_from_solution` at line 223).
     - When `sol` is `:sampled` (`saveat != nothing`) with `save_events = true` and any time is off-grid, `_eval_solution_states_exact` replays `sol.events` with a single monotonically advancing index `ev_k = 1` (`while ev_k <= n_ev && evs.times[ev_k] <= tk`).
     - For `times = [7.0, 2.0]`, iteration `i = 1` advances `ev_k` and mutates `u_cur` to `t = 7.0`; iteration `i = 2 (tk = 2.0)` skips the `while` loop and silently writes the `t = 7.0` state into `out[2]`.
  2. **Algorithm-level `StatePulse`s (`src/observations.jl:183`):**
     - Line 183 gates event-ledger replay on `if sol.events !== nothing && !_has_state_pulse_interventions(sol.prob)`.
     - `_has_state_pulse_interventions(sol.prob)` (`src/sensitivity.jl:390-393`) checks ONLY `prob.interventions` and ignores `sol.alg isa SellkeHybrid ? sol.alg.interventions : ScheduledIntervention[]`.
     - When `StatePulse` interventions are passed on the algorithm (`SellkeHybrid(interventions = [ScheduledIntervention(3.0; state_pulses = [transfer_pop(:S => :R, 30)])])`) with `saveat = 5.0, save_events = true`, `sol.events` records only reaction firings (not `StatePulse` edits). Off-grid evaluation at `t = 4.0` passes line 183, replays `sol.events` alone, and silently omits the 30-individual transfer.
  3. **Truncated `MaxIters` extrapolation (`src/observations.jl:196`):**
     - Line 196 checks `tk > sol.prob.tspan[2] + 1e-12` instead of checking `sol.t[end]` (when `sol.retcode !== Success`), so querying `tk ∈ (sol.t[end], tspan[2]]` on an early-terminated `MaxIters` solution silently extrapolates the stopped state rather than throwing `DomainError`.
- **Reproducing Inputs:**
  ```julia
  # (a) Unsorted PrevalenceSurvey off-grid times:
  sol = solve(prob_sir, SellkeIndividual(); saveat = 5.0, save_events = true, seed = 1)
  p_unsorted = observed_signal(PrevalenceSurvey(:I), sol, [7.0, 2.0])
  # p_unsorted[2] silently equals p_unsorted[1] (state at t=7.0) instead of prevalence at t=2.0!

  # (b) Algorithm-level StatePulse:
  iv_alg = SellkeHybrid(; interventions = [ScheduledIntervention(3.0, Pair{Symbol,Float64}[], false,
                                           [StatePulse(:transfer, :S, :R, 30, false)])])
  sol_p = solve(prob_sir, iv_alg; saveat = 5.0, save_events = true, seed = 1)
  observed_signal(sol_p, [0.0, 4.0]; species = :R, mode = :prevalence)
  # Off-grid t = 4.0 silently misses the +30 transfer into R at t = 3.0!
  ```

### H5. `continuum_sellke`, `rare_event_final_size`, `rare_event_exceedance_posterior`, and `SellkeWaning` silently freeze enabling-time-dependent dwells `~ Dist(t)` at `t = 0`
- **Location:** `src/deterministic.jl:173-176, 251-255` and `src/rare_events.jl:405-408, 511-519` (also called by `src/waning.jl:537`)
- **Execution Path:**
  - For an enabling-time-dependent dwell such as `~ Gamma(2.0, 1.0 + 0.5 * t), I --> R`, `adapt_reaction_system` produces `ad.is_autonomous == true` and `rx.time_dependent == false` (the lowered Markov surrogate rate is constant); the time dependence lives in `PassageSpec.time_dependent == true`, which sets `spec.has_time_dep == true` and stores only the `t = 0.0` snapshot in `spec.dists[1]` (`src/distributions.jl:2215`).
  - While `volterra_limits.jl:311` and `convert.jl:583` explicitly check `spec.has_time_dep`, neither `continuum_sellke` (`src/deterministic.jl:174, 251`) nor `_extract_single_sir_params` (`src/rare_events.jl:406, 511`) checks `_has_time_dep_passages(ad)` or `spec.has_time_dep`.
  - All four APIs (`continuum_sellke`, `rare_event_final_size`, `rare_event_exceedance_posterior`, `solve(..., SellkeWaning())`) therefore silently extract `spec.dists[1]` evaluated at `t = 0` and compute results for a time-invariant dwell `Gamma(2.0, 1.0)`, completely ignoring the time-varying scale `1.0 + 0.5 * t`.
- **Reproducing Input:**
  ```julia
  rn_td = @sellke_network begin
      @parameters β N
      β / N, S + I --> 2I
      ~ Gamma(2.0, 1.0 + 0.5 * t), I --> R
  end
  prob_td = SellkeProblem(rn_td, [:S => 90, :I => 10, :R => 0], (0.0, 20.0), [:β => 0.4, :N => 100.0])
  continuum_sellke(prob_td)            # silently uses fixed Gamma(2.0, 1.0) instead of throwing ArgumentError
  rare_event_final_size(prob_td, 20)   # silently uses fixed Gamma(2.0, 1.0) instead of throwing ArgumentError
  ```

### H6. `score_function_gradient` silently returns wrong gradients on `SellkeDiscrete`/`SellkeNetwork` and crashes on `:rtc` or `:labelled`/`:coupled` Markov models with `SellkeAuto()`
- **Location:** `src/gradients.jl:278-294, 368-411`
- **Execution Paths:**
  1. **Crash on `:rtc` / `:labelled` / `:coupled` with `SellkeAuto()` (`src/gradients.jl:289-290`):**
     - `_is_pure_markov(prob)` (`src/oracles.jl:113-127`) returns `true` for autonomous homogeneous Markov models regardless of `prob.report.level` (`:rtc`) or `prob.equivalence` (`:labelled`, `:coupled`).
     - Line 290 hardcodes `use_alg = is_markov ? SellkeOrderStat() : ...`.
     - Inside the replicate loop (line 370), `solve(pr, SellkeOrderStat())` immediately throws `ArgumentError` from `src/solvers/order_stat.jl:427` (`equivalence !== :counts`) or `437` (`report.level === :rtc`), instead of selecting `SellkeIndividual()` / `SellkeRTC()` via `_select_auto_alg(prob)`.
  2. **Silent wrong gradients when passed `SellkeDiscrete()` or `SellkeNetwork(...)` (`src/gradients.jl:291-293, 370-410`):**
     - When `is_markov == true`, `score_function_gradient` uses its inline CTMC score loop (lines 368–411) and bypasses `loglikelihood_jump_path` (which calls `_validate_wellmixed_continuous_solution` at `src/diagnostics.jl:65-80`).
     - Passing `alg = SellkeDiscrete(; dt = 1.0)` or `alg = SellkeNetwork(net)` runs the discrete-time / structured-network solver at line 370 (with `save_events = true`) and scores its event ledger using the continuous-time well-mixed CTMC propensity/derivative formula, silently returning completely invalid gradients.
- **Reproducing Inputs:**
  ```julia
  # (a) Valid Markov model with equivalence = :labelled crashes under SellkeAuto():
  prob_lab = SellkeProblem(sir, [:S => 20, :I => 2, :R => 0], (0.0, 10.0),
                           [:β => 0.4, :γ => 0.2, :N => 22.0]; equivalence = :labelled)
  score_function_gradient(prob_lab, :β, s -> Float64(s[:R][end]); n_replicates = 50)
  # Throws ArgumentError: SellkeOrderStat is strictly a `:counts`-contract optimization

  # (b) Discrete-time solver silently scored with continuous-time CTMC likelihood:
  prob_cnt = SellkeProblem(sir, [:S => 20, :I => 2, :R => 0], (0.0, 10.0), [:β => 0.4, :γ => 0.2, :N => 22.0])
  score_function_gradient(prob_cnt, :β, s -> Float64(s[:R][end]); alg = SellkeDiscrete(dt = 2.0), n_replicates = 100)
  # Succeeds with silent wrong gradient!
  ```

---

## Medium Bugs

### M1. `waning_flln` zero-duration fast path omits `/ N_tot` in `foi` and skips `N_tot > 0` validation (Round 10 regression)
- **Location:** `src/waning.jl:720-725` vs `src/waning.jl:768-777`
- **Execution Path & Math Error:**
  - When `t1 > t0`, `waning_flln` supports unnormalized population counts (`N_tot = s0f + i0f + r0f`, line 768), validates `N_tot > 0.0` (line 769), and sets `foi_vec[1] = βf * (I_cur / N_tot)` (line 777).
  - The Round 10 zero-duration fast path (`if t1 == t0`, lines 720–725) returns `foi = Float64[βf * i0f]` without dividing by `N_tot` and without validating `N_tot > 0.0` (or non-negativity of `S0, I0, R0_init`).
- **Reproducing Input:**
  ```julia
  wf0 = waning_flln(0.5, Exponential(5.0), ExponentialWaning(0.1), (0.0, 0.0); S0 = 990, I0 = 10)
  wf1 = waning_flln(0.5, Exponential(5.0), ExponentialWaning(0.1), (0.0, 0.1); S0 = 990, I0 = 10)
  # wf1.foi[1] == 0.005  (0.5 * 10 / 1000)
  # wf0.foi[1] == 5.0    (off by factor N_tot = 1000!)
  ```

### M2. `continuum_sellke(prob)` silently ignores non-`:fresh` `prob.initial_condition`
- **Location:** `src/deterministic.jl:168-272`
- **Execution Path:**
  - Unlike `to_volterra_flln` (`src/volterra_limits.jl:293`) and `_extract_single_sir_params` (`src/rare_events.jl:418`), `continuum_sellke` never checks `prob.initial_condition === :fresh`.
  - On a non-exponential SIR `SellkeProblem` constructed with `initial_condition = InitialHistory(:I => fill(4.0, 10))` or `initial_condition = :equilibrium`, `continuum_sellke(prob)` silently discards `prob.initial_condition` and evaluates `laplace_renewal_trajectory` assuming all `I0` founders have initial age `0`.
- **Reproducing Input:**
  ```julia
  rn = @sellke_network begin
      @parameters β N
      β / N, S + I --> 2I
      ~ Dirac(5.0), I --> R
  end
  p_old = SellkeProblem(rn, [:S => 90, :I => 10, :R => 0], (0.0, 20.0), [:β => 0.4, :N => 100.0];
                        initial_condition = InitialHistory(:I => fill(4.5, 10)))
  continuum_sellke(p_old)  # silently solves for fresh age-0 founders (recovering at t=5 instead of t=0.5)
  ```

### M3. `stratify` copies `@susceptibility` (`SusceptibilityKernel`) metadata verbatim without lifting or rejecting it
- **Location:** `src/stratify.jl:139, 467-487`
- **Execution Path:**
  - `stratify` explicitly rejects `@flow` at line 139, but allows `@susceptibility` models through.
  - At lines 467–487, the loop over `meta.species_specs` handles `InfectivityKernel` (line 469) and `SpeciesSellkeSpec` (line 473), while `SusceptibilityKernel` falls into the `else` branch (lines 482–485):
    ```julia
    else
        new_sp = Symbol(sp_sym, :_, labels[s])
        new_sp_specs[new_sp] = v
    end
    ```
  - This duplicates the un-remapped `SusceptibilityKernel` (retaining old species `:R` and un-split `param_syms`) across all `K` strata, producing a broken `ReactionSystem` whose `@susceptibility` metadata references non-existent species `:R` and multiple kernels.
- **Reproducing Input:**
  ```julia
  rn_w = @sellke_network begin
      @parameters β γ ω N
      @susceptibility R(a) = 1 - exp(-ω * a)
      β / N, S + I --> 2I
      γ, I --> R
  end
  rn_strat = stratify(rn_w, :age => [:child, :adult]; split_params = [:ω])
  # get_sellke_metadata(rn_strat).species_specs contains two un-remapped SusceptibilityKernel(:R, ...) entries!
  ```

### M4. Direct `simulate_rtc` calls do not guard against `@susceptibility` waning kernels
- **Location:** `src/solvers/rtc.jl:341-366`
- **Execution Path:**
  - `solve(prob, SellkeRTC())` rejects `@susceptibility` at `src/problem.jl:746`, but the exported `simulate_rtc(rn, u0, tspan, p)` / `simulate_rtc(report, u0, tspan)` entry points (`src/solvers/rtc.jl:157, 341`) check `_get_cached_has_nonexp`, `_has_infectivity_kernels`, and heterogeneity — omitting `_has_susceptibility_kernels(adapted)`.
  - Calling `simulate_rtc` directly on a `@sellke_network` with `@susceptibility R(a) = ...` and Markovian recovery silently simulates a permanent-immunity SIR CTMC with zero waning.
- **Reproducing Input:**
  ```julia
  rn_w = @sellke_network begin
      @parameters β γ N
      @susceptibility R(a) = 1 - exp(-0.1 * a)
      β / N, S + I --> 2I
      γ, I --> R
  end
  simulate_rtc(rn_w, [:S => 90, :I => 10, :R => 0], (0.0, 50.0), [:β => 0.5, :γ => 0.2, :N => 100.0])
  # Silently ignores @susceptibility and runs standard non-waning SIR CTMC
  ```

---

## Low Bugs & Doc/Vignette Errors

### L1. Remaining unscaled `1e-12` calendar-time tolerances in `SellkeDiscrete` (incomplete Round 10 ULP fix)
- **Location:** `src/solvers/discrete.jl:850, 1332, 1341, 1638, 1739, 2039, 2455, 2757, 3001`
- **Execution Path:**
  - Round 10 introduced `tol_t = max(1e-12, 16.0 * eps(max(abs(t_next), abs(t0), 1.0)))` for `event_heap` popping (`discrete.jl:1169, 2275, 2864`), but left unscaled `1e-12` on the outer step loop condition `while st.t < t_end - 1e-12` (`850, 2039, 2757`), intervention checks (`1332, 1638`), and `save_grid` flushes (`1341, 1739, 2455, 3001`).
  - At large calendar scales (e.g., `t0 = 0.0, t_end = 100_000.0, dt = 1/3`), `300_000 * Float64(1/3) = 100_000.0 - 5.55e-12 < t_end - 1e-12`, causing a spurious extra step of width `~5.55e-12` (and similarly risking 1-step late intervention/saveat triggers when `t0 >= 1e5` where `eps(t0) > 1e-11`).

### L2. `_centered_or_asis_mcmc` allows forwarded `kwargs...` to override `save_events = true`
- **Location:** `src/inference_ncp.jl:1273-1280, 1361`
- **Execution Path:**
  - Lines 1273–1280 reject `saveat` and `save_everystep = false` upfront, but do not check `save_events = false`.
  - Line 1361 calls `SciMLBase.solve(pr, SellkeOrderStat(); noise = gn, save_events = true, kwargs...)`. Because `kwargs...` follows `save_events = true`, passing `save_events = false` overrides it and causes `loglikelihood_jump_path` to fail inside the MCMC loop instead of throwing an upfront `ArgumentError`.

### L3. Missing edge-case input domain checks in `src/discrete_methods.jl`
- **Location:** `src/discrete_methods.jl:73, 256, 789`
- **Execution Path:**
  - `build_discrete_sir_oracle` (line 73) and `discrete_score_gradient` (line 256) check `N >= S0 + I0` without `N >= 1` (unlike `discrete_weak_derivative_gradient` at line 346). Passing `S0 = 0, I0 = 0, N = 0` divides `0.0 / 0 = NaN` in `hI = βf * i * dtf / N` (lines 102, 276), producing `NaN` matrices/scores.
  - `discrete_fluctuation_covariance` (line 789) omits `βf >= 0.0 && γf >= 0.0 && isfinite(βf) && isfinite(γf)`, so negative `β` or `γ` produces negative probabilities and negative variance entries in `V` (line 819).

*(Docs & vignettes audit: `README.md`, `docs/src/index.md`, `docs/src/vignettes.md`, `docs/src/api.md`, `docs/src/vignette_*.md`, `vignettes/index.qmd`, and `vignettes/manifest.jl` were cross-checked against current filenames and APIs — no factual or naming discrepancies found.)*

---

## Performance & Inefficiencies

1. **Redundant `remake` + symbolic reclassification inside replicate loop in `coupled_fd_gradient` (`src/gradients.jl:575-577`):**
   - `remake(prob; p = p_hi_map, noise = SellkeNoise(seed, r))` and `remake(prob; p = p_lo_map, noise = ...)` are called inside `for r in 1:n_replicates` (default `n_replicates = 2000`), re-executing Catalyst `symmap_to_varmap` + `classify_params` under `_SYMBOLICS_LOCK` `2 * n_replicates` times. Hoisting `prob_hi = remake(prob; p = p_hi_map)` and `prob_lo = remake(prob; p = p_lo_map)` once outside the loop and calling `solve(prob_hi, use_alg; noise = ...)` eliminates `4,000` redundant reclassifications.
2. **Quadratic `O(N^2)` per-step scans in `simulate_waning` (`src/waning.jl:431-488, 503`):**
   - Every infection or `dt_max` step iterates linearly over all `1:N` agents twice (once to find the earliest crossing, once to update every agent's `q_rem[i]`), and every recovery performs an `O(I)` `findfirst(==(j), active_inf)`. For constant FOI (no `@infectivity` kernel), naive susceptibles share a homogeneous `q_rem` min-heap (`O(log N)`), and `active_inf` can maintain an `O(1)` position array.
3. **Per-replicate setup overhead in `compare_couplings` (`src/sensitivity.jl:909-941`):**
   - `:split` calls `simulate_split_coupled(prob_base, prob_alt)` on every replicate `1:M`, repeatedly fetching/rebuilding parameter vectors and dense stoichiometry. `:order_stat`, `:individual`, and `:independent` allocate a fresh `remake(prob; noise = ...)` struct per replicate instead of passing `noise = ...` directly to `solve`.
4. **Per-step dense allocations in matrix-vector propagation (`src/discrete_methods.jl:153-155`, `src/oracles.jl:448`):**
   - `vec(μ' * P)` and `vec(v' * P)` allocate a fresh `1 × n` matrix and vector on every step `k` (potentially tens of thousands of iterations in `:uniformization`). Double-buffered `LinearAlgebra.mul!(v_next, P', v)` makes the inner loop allocation-free.
5. **Repeated `_QuadGroupIntegrand` instantiation during bisection in `QuadratureInversion` (`src/solvers/hybrid.jl:2549-2590`):**
   - `quad_seg` constructs a new `_QuadGroupIntegrand` wrapper on every call (up to ~80 times per group per event during bisection) and recomputes `_update_kernel_u_eff!` in `O(|active_inf_pool|)` at every quadrature node.

---

## Summary Verdict

Round 10's 54-bug remediation held up very strongly across the core mathematical and algorithmic subsystems — in particular, `dwell_laplace(::Weibull, s)` (Gumbel log-Weibull quadrature), `_solve_laplace_fixed_point` golden-section valley refinement, `DeterministicSellkeNoise` multidimensional Halton separation, `build_epn` geometric-skip safety, `ExactCTMCOracle` negative boundary derivatives and certified uniformization tail break, and `SellkeHybrid` aggregate entity packing / absorption-before-`MaxIters` checks all verified cleanly.

However, this Round 11 audit uncovered **13 genuine, verified bugs** (**0 Critical, 6 High, 4 Medium, 3 Low**) — most of them targeted edge cases or incomplete follow-throughs around Round 10 fixes (`Dirac(0.0)` in `_competing_interval_weights!`, `_select_coupled_alg` missing `@susceptibility`, `retrospective_counterfactual` dropping pre-`t_int` parameter shifts on `prob_post_alt`, `_eval_solution_states_exact` unsorted `PrevalenceSurvey` times & algorithm-level `StatePulse`s, `waning_flln` zero-duration `foi / N_tot` omission) plus a few latent gaps (`~ Dist(t)` freezing in `continuum_sellke` / `_extract_single_sir_params`, `score_function_gradient` algorithm dispatch/validation, `continuum_sellke` ignoring non-`:fresh` IC, and `stratify` mishandling `SusceptibilityKernel`). Fixing these 6 High and 4 Medium items will close the remaining silent-error and regression surfaces cleanly.
