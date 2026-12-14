# Sellke.jl Round 10 Bug-Hunting & Regression Audit (HEAD `b709b20`)

*Verification note: Live Julia execution is blocked by sandbox permissions in this environment (`operation not permitted` on `julia`). Every finding below was ruthlessly verified directly against exact source lines, call graphs, and mathematical invariants across all Round 9 modified files, all core solver/DSL/converter/extension files, and Round 9 documentation/vignette diffs.*

---

## Critical Bugs

### C1. Undefined function `_eval_kernel_ueff!` crashes `SellkeHybrid(QuadratureInversion())` on every `@infectivity` model
- **Location:** `src/solvers/hybrid.jl:2085-2088`
- **Execution path:**
  ```julia
  @inline function (qi::_QuadGroupIntegrand{FH, FB, CF, K, AM})(s::Float64)::Float64 where {FH, FB, CF, K, AM}
      if K !== Nothing && qi.active_inf_pool !== nothing
          _eval_kernel_ueff!(qi.u_eff, qi.kernel_vec, qi.active_inf_pool, s)
      end
  ```
  `_eval_kernel_ueff!` is **never defined anywhere** in `src/` (the actual kernel evaluator defined at `src/solvers/hybrid.jl:1078-1174` is the 8-argument `_update_kernel_u_eff!(u_counts, u_eff, u, inf_dists, has_het_inf, kernel_vec, active_inf_pool, s)`). `QuadratureInversion` explicitly permits `@infectivity` models (`src/solvers/hybrid.jl:3548-3650` only blocks `ContinuousFlow`, `@flow`, and `:entry` reactions, and lines 2520–2551 specifically wire `kernel_vec` and `active_inf_pool` into `_QuadGroupIntegrand`).
- **Counterexample:**
  ```julia
  rn = @sellke_network begin
      @infectivity I(τ) = exp(-0.5 * τ)
      β / N, S + I --> 2I
      ~ Gamma(2.0, 2.0), I --> R
  end
  prob = SellkeProblem(rn, [:S => 50, :I => 2, :R => 0], (0.0, 30.0), [:β => 0.5, :N => 52.0])
  solve(prob, SellkeHybrid(QuadratureInversion()))
  # -> UndefVarError: `_eval_kernel_ueff!` not defined
  ```

### C2. Probability-1 local edge in `MultiLayer` (`β_global > 0`, `hazard_mode = :probability`) pushes `-Inf` to `glob_heap` root and permanently halts all infections
- **Location:** `src/solvers/discrete.jl:2085-2099` (interacting with `src/solvers/network.jl:1321` and `src/solvers/discrete.jl:1899`)
- **Execution path / math error:**
  1. In `_multilayer_to_prob_network` (`src/solvers/network.jl:1321`), any local layer with per-pair probability `p_pair == 1.0` stores `h_pair = Inf`, so `edge_step_hazard` (`src/solvers/discrete.jl:1899`) returns `Inf` and `λ_in[i] == Inf` for any susceptible neighbor `i` of an infectious node.
  2. When `has_glob == true` (`ml.β_global > 0`, with `β_global / N < 1` so `inf_glob_inf_cur == 0`), `_simulate_discrete_network_graph` executes lines 2085–2088:
     ```julia
     A[i] += λ_in[i] * scale_dt     # A[i] becomes +Inf
     if isfinite(Q[i])
         update!(gh, i, Q[i] - A[i]) # Q[i] - Inf == -Inf inserted into min-heap!
     end
     ```
  3. Because `-Inf` is strictly less than every finite `Float64`, `(-Inf, i)` rises to the root of the min-heap `gh`.
  4. Immediately afterward, lines 2092–2095 execute:
     ```julia
     while !isempty(gh)
         q_top, i_top = top_with_handle(gh)
         (isfinite(q_top) && q_top <= A_glob) || break
     ```
     `isfinite(-Inf)` evaluates to **`false`**, immediately breaking out of the loop!
  5. Node `i` (which has probability-1 transmission!) is **never infected**, and `(-Inf, i)` remains permanently pinned at the root of `gh` for every subsequent step of the entire simulation, preventing **any** node in the population from ever being infected by either local or global transmission. (Replacing `isfinite(q_top) && q_top <= A_glob` with `q_top <= A_glob` properly handles `-Inf <= A_glob` as `true` and `+Inf <= A_glob` as `false`.)
- **Counterexample:**
  ```julia
  ml = MultiLayer(10, [(groups = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]], β = 2.0, freq_dep = true)]; β_global = 0.5)
  # p_pair = 2.0 / 2 = 1.0 -> h_pair = Inf; β_global / 10 = 0.05 < 1.0
  sir = @reaction_network begin β, S + I --> 2I; γ, I --> R end
  prob = SellkeProblem(sir, [:S => 9, :I => 1, :R => 0], (0.0, 20.0), [:β => 1.0, :γ => 0.2])
  sol = solve(prob, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability, contact = ml, initial_infected = [1]))
  # -> 0 secondary infections occur (even node 2, with p = 1.0, is never infected!)
  ```

---

## High Bugs

### H1. [Round 9 regression] `_det_draw_index` 8-bit `step < 256` limit crashes `DeterministicSellke` / `DeterministicSellkeNoise` on populations or event counts > 256
- **Location:** `src/noise.jl:549-574` (specifically lines 553, 559–560, introduced in `b709b20`)
- **Execution path:** `_det_draw_index` assumes `step` is an 8-bit "stage index" (`1..256`) and throws `ArgumentError("_det_draw_index: stage index $(s + 1) exceeds 8-bit limit (256).")` whenever `step >= 257`. However, numerous core solver lanes pass **agent indices (`1..S0` / `1..N`), permutation steps (`1..n-1`), or event sequence counters** in `step`:
  - `src/solvers/individual.jl:664`: `LANE_HET_SUS` with `step = ag ∈ 1:na` — crashes `deterministic_sellke(prob)` on any `[susceptibility]` model with `S0 >= 257`.
  - `src/noise.jl:313`: `draw_permutation` calls `philox_word(noise, LANE_PERM, class_id, 0, step)` for `step = 1:(n-1)` — crashes `SellkeIndividual()` with `equivalence = :labelled` and `DeterministicSellkeNoise` for `S0 >= 258`.
  - `src/solvers/order_stat.jl:357`, `src/solvers/individual.jl:1502`, `src/solvers/hybrid.jl:2788`: `LANE_CHANNEL` with `step = entry_fire_idx` — crashes `deterministic_sellke` on open-population (birth/immigration) models after 256 entries.
  - `src/solvers/individual.jl:763`: `LANE_REENTRY` with `step = pool.reentry_seq` — crashes `deterministic_sellke` on SIRS models after 256 re-entries.
  - `src/solvers/individual.jl:752`: `LANE_PULSE` with `step = draw_seq` — crashes when a `StatePulse` removes > 256 agents.
  - `src/solvers/network.jl:358-359`, `src/solvers/discrete.jl:1888-1889`: `LANE_HET_SUS` / `LANE_Q_IND` with `step = i ∈ 1:N` — crashes `SellkeNetwork` / structured `SellkeDiscrete` with `DeterministicSellkeNoise` for `N >= 257`.
  - `src/solvers/rtc.jl:79` (`LANE_CHANNEL`, `step = firing_idx`) and `src/solvers/hybrid.jl:1971, 2004` (`CHVInversion`, `step = chv_budget_seq`) — crash after 256 firings / CHV steps.
  - `src/noise.jl:648`: `LANE_Q_ORD` `:midpoint` fallback when `step > n_sus` (SIRS/open populations or default `n_sus = 0`) — crashes at `step = 257`.
- **Counterexample:**
  ```julia
  rn = @sellke_network begin
      @species S(t) [susceptibility = Gamma(2.0, 0.5)] I(t) R(t)
      β / N, S + I --> 2I
      γ, I --> R
  end
  prob = SellkeProblem(rn, [:S => 300, :I => 5, :R => 0], (0.0, 50.0), [:β => 0.4, :γ => 0.15, :N => 305.0])
  deterministic_sellke(prob)
  # -> ArgumentError: _det_draw_index: stage index 257 exceeds 8-bit limit (256).
  ```

### H2. [Round 9 regression] Copy-pasted `score_function_gradient` guard inside `coupled_fd_gradient` breaks `coupled_fd_gradient` on `@flow`, `@interventions`, `@infectivity`, `@susceptibility`, and `tspan = (0, Inf)`
- **Location:** `src/gradients.jl:533-538` (introduced in `b709b20`)
- **Execution path:** Lines 533–538 of `coupled_fd_gradient` are a verbatim copy-paste of lines 257–262 from `score_function_gradient`:
  ```julia
  if _has_problem_flow(prob) || _has_problem_interventions(prob) ||
     _has_infectivity_kernels(ad) || _has_susceptibility_kernels(ad)
      throw(ArgumentError("`score_function_gradient` does not support `@flow`, `@interventions`, `@infectivity`, or `@susceptibility` models; use `coupled_fd_gradient`."))
  end
  isfinite(Float64(prob.tspan[2])) ||
      throw(ArgumentError("`score_function_gradient` requires a finite horizon `tspan[2]`; got $(prob.tspan[2])."))
  ```
  With `coupling = :sellke` (the default) or `:independent`, `coupled_fd_gradient` delegates to `solve(remake(...), alg)` which natively supports all four features and `tspan = (0.0, Inf)`. Calling `coupled_fd_gradient` on any of them now throws an error literally instructing the caller to `"use coupled_fd_gradient"`. (Only `coupling = :split` requires an autonomous finite-horizon pure-Markov CTMC, which line 552 already checks via `_is_pure_markov`, needing only an `isfinite(t_end)` check inside the `coupling === :split` branch.)
- **Counterexample:**
  ```julia
  iv = @interventions begin scale_param(:β, 0.5; during = (10.0, 25.0)) end
  prob = SellkeProblem(sir, [:S => 95, :I => 5, :R => 0], (0.0, 50.0), [:β => 0.4, :γ => 0.15, :N => 100.0]; interventions = iv)
  coupled_fd_gradient(prob, :β, sol -> 95 - sol[:S][end])
  # -> ArgumentError: `score_function_gradient` does not support ...; use `coupled_fd_gradient`.
  ```

### H3. Systematic `@branch` blind spot: `isempty(auto_specs[a].dists)` treats `@branch` compartments as absorbing across 5 modules
- **Root cause:** In `src/distributions.jl:2076-2088`, `CompiledAutonomousExit` stores `dists = UnivariateDistribution[]` (empty) whenever `policy === :branching` or `policy === :composite`, storing the dwell distributions in `branch_dists` instead (absorbing compartments are identified by `policy === :absorbing`). Five call sites erroneously test `!isempty(auto_specs[a].dists)` instead of `auto_specs[a].policy !== :absorbing`:
  1. **`src/rare_events.jl:390, 393, 451` (`_extract_single_sir_params`):** Skips `@branch` compartments as absorbing. An SIRS-like model `S + I --> 2I; γ, I --> H; @branch H begin 0.5, ~ Gamma(2, 1), H --> S; 0.5, ~ Gamma(2, 1), H --> R end` silently passes all guards in `rare_event_final_size` and `rare_event_exceedance_posterior` and computes a pure single-wave SIR result, ignoring `@branch` re-entry/progression.
  2. **`src/deterministic.jl:192, 226` (`continuum_sellke`):** `non_abs_auto = [a for a in sc.autonomous if haskey(auto_specs, a) && !isempty(auto_specs[a].dists)]` treats any `@branch` compartment `H` as absorbing and silently simulates pure SIR on the same counterexample.
  3. **`src/waning.jl:572` (`solve(prob, SellkeWaning())`):** `haskey(auto_specs, r_idx) && !isempty(auto_specs[r_idx].dists)` fails to reject a `@susceptibility R(a)` compartment that also has active `@branch` exits out of `R`, silently ignoring those exits.
  4. **`src/sensitivity.jl:567` (`_reconstruct_ages_at` in `retrospective_counterfactual`):** `(haskey(auto_specs, a) && !isempty(auto_specs[a].dists)) || continue` silently skips active-age reconstruction for **every** `@branch` non-Markovian compartment (including standard models like Vignette 6's `seir_base` with `@branch I begin p_hosp, ~ Gamma(...), I --> H; 1 - p_hosp, ~ Gamma(...), I --> R end`), resetting all active occupants of `I` to age `0` (`:fresh`) at `t_intervene`.
  5. **`src/inference_ncp.jl:118` (`gaussian_noise_dim`):** `n_stages = max(1, count(a -> haskey(auto_specs, a) && !isempty(auto_specs[a].dists), sc.autonomous))` undercounts `n_stages` whenever compartments use `@branch`. On a 2-stage model where both `E` and `I` use `@branch` (e.g., `@branch E -> {I, R}` and `@branch I -> {H, R}`), `n_stages` is computed as `1` instead of `2`; at `hop_step = 2`, `_gaussian_coord` (`src/inference_ncp.jl:202, 211`) fails `1 <= hop <= noise.n_stages` and returns `0`, crashing `ncp_elliptical_slice` / `ncp_smc` under `strict = true`.

### H4. `classify_params` and `final_size(rn/report, ...)` fail to disqualify `@susceptibility` (`SusceptibilityKernel`), falsely certifying continuous-waning models as `:proved` Level-1 `:final_size`
- **Location:** `src/classify.jl:948-960` and `src/solvers/final_size.jl:264-269`
- **Execution path:** `classify_params` disqualifies Level-1 `:final_size` for `flow_spec`, `InfectivityKernel`, `ThresholdSpec`, and `time_dependent PassageSpec`, but omits `SusceptibilityKernel` (`_has_susceptibility_kernels`). Likewise, `final_size(report, u0map)` checks `_has_infectivity_kernels` at line 264 but omits `_has_susceptibility_kernels` (only `final_size(prob::SellkeProblem)` at `src/problem.jl:856` guards against it).
- **Impact & counterexample:** On any `@sellke_network` with `@susceptibility R(a) = 1 - exp(-ω * a)` (such as Vignette 9's model):
  - `rep = classify(rn_waning, p)` returns `rep.level === :final_size` with `rep.proof_status === :proved` (false certification).
  - `final_size(rn_waning, u0, p)`, `final_size(rep, u0)`, `beta_interval(rn_waning, u0, p, z_obs, noise)`, and `rao_blackwell_posterior(rn_waning, u0, p, z_obs, prior, M)` all silently ignore continuous waning/reinfection and return wrong single-wave SIR results.

### H5. `final_size(rn, ...)` and `final_size(report, ...)` over-constrain `noise::Union{Nothing, SellkeNoise}`, breaking `final_size(prob)` on all non-`SellkeNoise` subtypes
- **Location:** `src/solvers/final_size.jl:244, 259` vs. `src/problem.jl:847, 870`
- **Execution path:** `SellkeProblem` accepts any `AbstractSellkeNoise`, and `final_size(prob::SellkeProblem; noise::Union{Nothing, AbstractSellkeNoise} = nothing, ...)` forwards `noise = tape` to `final_size(prob.report, prob.u0; noise = tape, ...)`. Because `final_size(report, u0map)` restricts `noise::Union{Nothing, SellkeNoise}`, calling `final_size` with `QMCSellkeNoise`, `DeterministicSellkeNoise`, `SplitSellkeNoise`, or `GaussianSellkeNoise` throws `TypeError`.
- **Counterexample:**
  ```julia
  prob = SellkeProblem(sir, [:S => 95, :I => 5, :R => 0], (0.0, Inf), [:β => 0.4, :γ => 0.15, :N => 100.0];
                       noise = QMCSellkeNoise(1, 1, 1, 8))
  final_size(prob)
  # -> TypeError: in keyword argument noise, expected Union{Nothing, SellkeNoise}, got a value of type QMCSellkeNoise
  ```

### H6. `centered_da_mcmc` / `asis_sellke_mcmc` fail on multi-outcome single-group driven models, and `_validate_gaussian_lane_census!` allowlists incompatible `SellkeRTC` / `SellkeNetwork`
- **Locations:**
  1. `src/inference_ncp.jl:1155-1232, 1271-1273, 1409-1421` (`_centered_or_asis_mcmc` / `_reconstruct_orderstat_thresholds!`):
     Lines 1271–1273 check only `length(plan_chk.groups_by_class[1]) == 1`, omitting `length(grp.outcome_nets) == 1`. On a closed Markov model with two driven outcomes in the same infection group (e.g., `β_s / N, S + I --> I_s + I` and `β_a / N, S + I --> I_a + I`), `_reconstruct_orderstat_thresholds!` reconstructs only `LANE_Q_ORD` while leaving `LANE_BRANCH` untouched. When the centered MH step proposes a new `β_s`, the outcome weight ratio `β_s / (β_s + β_a)` changes: on replay (line 1410), realized reaction IDs flip and line 1420 throws `ErrorException("inverse-Sellke threshold reconstruction failed to replay exact event trajectory")`; even when no flip happens on a given step, `z_branch` is not resampled conditionally on the realized outcomes, breaking detailed balance for ASIS's subsequent non-centered step.
  2. `src/inference_ncp.jl:344-347` vs. `src/solvers/rtc.jl:79` and `src/solvers/network.jl:359, 382, 615, 656, 1156`:
     - `SellkeRTC` is explicitly allowlisted at line 345, yet `simulate_rtc` consumes exclusively `LANE_CHANNEL`, which `_gaussian_coord` (`src/inference_ncp.jl:194-219`) never maps (`return 0`). Under `allow_frozen_fallback = false`, dry-run census always rejects it; under `allow_frozen_fallback = true`, `SellkeRTC` ignores `z` entirely (sampling solely from the fixed `fb_noise`).
     - `SellkeNetwork` is allowlisted at line 345, yet: (a) `_simulate_network_graph` draws `LANE_Q_IND` for all `i in 1:N` (including initial infected founders), exceeding `class_stride = S0 < N` in `gaussian_noise_dim` (`src/inference_ncp.jl:111`), so `i > S0` returns `0`; (b) `_simulate_network_graph` (`src/solvers/network.jl:615`) unconditionally draws `LANE_DONOR` on every infection event even when `save_transmission_tree = false`; and (c) both `_simulate_network_graph` (lines 382, 656) and `_simulate_households` (line 1156) pack node IDs `1..N` into `pack_entity_id(0, j)` and `pack_entity_id(1, i_star)`, exceeding `n_founders` (`lo <= noise.n_founders` at line 183) and `class_stride` (`lo <= noise.class_stride` at line 185) whenever any founder has index `> I0` or any infected node has index `> S0`. (The same mismatches apply to `SellkeDiscrete` with structured `contact` in `src/solvers/discrete.jl:1889, 1946, 2148, 2173, 2220, 2531, 2623, 2918`.)

---

## Medium Bugs

### M1. `SellkeWaning`, `continuum_sellke`, and `_extract_single_sir_params` inflate `N` with extra absorbing compartments (`V`) or nonzero counter species (`C`), mis-scaling transmission rates and trajectories
- **Locations:** `src/rare_events.jl:362, 398, 409`, `src/waning.jl:578, 597`, `src/deterministic.jl:199, 201, 231`
- **Execution path / math error:**
  - In `_extract_single_sir_params` (`src/rare_events.jl:362`), `N = sum(prob.u0)` sums all species including declared `[sellke_species = :counter]` species and any extra absorbing compartment (e.g., permanently vaccinated `V`), and sets `β_unit = h_at_I1 * N` (line 409).
  - `solve(prob, SellkeWaning())` (`src/waning.jl:597`) then calls `simulate_waning(p.S0, p.I0, p.β, ...; R0_init = prob.u0[r_idx])`, where `simulate_waning` computes `N_sim = S0 + I0 + R0_init` and `FOI = p.β * (n_I / N_sim) = h_at_I1 * (N / N_sim) * n_I`. Whenever an extra absorbing compartment `V` or counter `C` has nonzero `u0` (so `N != S0 + I0 + R0_init`), the simulated force of infection is silently inflated by `N / (S0 + I0 + R0_init)`.
  - Similarly, in `continuum_sellke` (`src/deterministic.jl:199, 201, 231`) and `_extract_single_sir_params` (`src/rare_events.jl:362, 398`), if a counter species `C` (`[sellke_species = :counter]`) starts with `u0[C] > 0`, `N = sum(prob.u0)` includes `u0[C]`: frequency-dependent probes `u_probe[abs_sp] = N - 2` inflate `S + I + R` by `u0[C]` (underestimating `h_at_I1`), and `continuum_sellke` inflates `R0_init = N - S0 - I0` and every scaled trajectory `N .* res.S`, `N .* res.I`, `N .* res.R`.
- **Counterexample:**
  ```julia
  rn = @sellke_network begin
      @susceptibility R(a) = 1 - exp(-0.05 * a)
      β / N, S + I --> 2I
      γ, I --> R
      0.0, V --> V
  end
  # N_total = 120, S+I+R = 100 -> simulate_waning divides p.β = 0.4 * 120 / 100 = 0.48 by 100 instead of 0.4 / 100!
  prob = SellkeProblem(rn, [:S => 90, :I => 10, :R => 0, :V => 20], (0.0, 50.0), [:β => 0.4, :γ => 0.2, :N => 100.0])
  solve(prob, SellkeWaning())
  # -> runs with effective transmission rate 1.2x too high!
  ```

### M2. `ext/SellkeJumpProcessesExt.jl:212` accesses `prob.noise.seed` / `prob.noise.replicate` directly, crashing on non-`SellkeNoise` tapes
- **Location:** `ext/SellkeJumpProcessesExt.jl:212`
- **Execution path:**
  ```julia
  use_rng = rng === nothing ? Random.Xoshiro(prob.noise.seed ⊻ (prob.noise.replicate * 0x9e3779b97f4a7c15)) : rng
  ```
  Every other converter (`src/convert.jl:2217`, `src/problem.jl:835`) uses `Sellke._noise_seed(prob.noise)` and `Sellke._noise_replicate(prob.noise)`. Accessing `.seed` and `.replicate` directly crashes whenever `prob.noise` is `QMCSellkeNoise`, `SplitSellkeNoise`, `DeterministicSellkeNoise`, or `GaussianSellkeNoise`.
- **Counterexample:**
  ```julia
  using JumpProcesses
  prob = SellkeProblem(sir, [:S => 95, :I => 5, :R => 0], (0.0, 50.0), [:β => 0.4, :γ => 0.15, :N => 100.0];
                       noise = QMCSellkeNoise(1, 1, 1, 8))
  solve(prob, SortingDirect())
  # -> ErrorException: type QMCSellkeNoise has no field seed
  ```

### M3. `compare_couplings` crashes on `@infectivity`, heterogeneity, `[threshold]`, and `:labelled`/`:coupled` problems
- **Location:** `src/sensitivity.jl:873-916`
- **Execution path:**
  1. `has_iv_or_flow` (lines 873–876) omits `_has_infectivity_kernels`, so `:order_stat`, `:individual`, and `:independent` dispatch to `SellkeOrderStat()` / `SellkeIndividual()`, both of which reject `@infectivity` kernels (`src/problem.jl:729, 742`).
  2. When `!has_iv_or_flow`, `:order_stat` (line 890) and `:independent` (line 909) hardcode `SellkeOrderStat()`, crashing on any model with `[susceptibility]`/`[infectivity]` heterogeneity, `[threshold]`, or `equivalence ∈ (:labelled, :coupled)`.
- **Counterexample:**
  ```julia
  prob_a = SellkeProblem(rn_with_infectivity_kernel, u0, (0.0, 40.0), p1)
  prob_b = remake(prob_a; p = p2)
  compare_couplings(prob_a, prob_b, u -> Float64(u0[1] - u[1]); couplings = [:independent, :individual], n_replicates = 20)
  # -> ArgumentError: `SellkeOrderStat` / `SellkeIndividual` does not support `@infectivity` age-of-infection kernels
  ```

### M4. `loglikelihood_jump_path(sol, pmap)` omits newly activated reactions sharing net stoichiometry with a zero-pruned reaction
- **Location:** `src/diagnostics.jl:325-336` (compare `loglikelihood_sellke_path` at `src/diagnostics.jl:1198-1234`)
- **Execution path:** When `pmap` is passed to `loglikelihood_jump_path`, `cp` is compiled with the new parameters `pmap` (line 312), so `a_tot` at line 346 sums all `1:n_rx` reactions including reactions that were zero-pruned in `sol.report`. However, `grouped_map` (lines 325–336) is built from `sol.report`'s pruned `plan.groups`. If a reaction `r2` sharing identical net stoichiometry with `r1` was pruned in `sol.report` (`β2 == 0`) but becomes positive in `pmap` (`β2 > 0`), `grouped_map` omits `r2`, so line 348 scores every `r1` jump by `log(rates[r1])` instead of `log(rates[r1] + rates[r2])`—and returns `-Inf` if `pmap` sets `β1 = 0, β2 > 0`.
- **Counterexample:** Two-donor model `β1/N, S + I1 --> E + I1` and `β2/N, S + I2 --> E + I2`. Simulate `sol` with `β1 = 0.5, β2 = 0.0` (`save_events = true`, `SellkeOrderStat()`), then evaluate `loglikelihood_jump_path(sol, [:β1 => 0.2, :β2 => 0.4, ...])` (or `:β1 => 0.0, :β2 => 0.4`) -> wrong log-likelihood (or spurious `-Inf`).

---

## Low Bugs & Doc/Vignette Errors

### L1. `auxiliary_path_gradient` lacks an `isfinite(t_end)` guard and produces `NaN` on `tspan = (0, Inf)` with zero-rate boundary reactions
- **Location:** `src/gradients.jl:605-679`
- **Execution path:** On a pure-Markov model with `tspan = (0.0, Inf)` and a reaction whose rate is `0` at the evaluated parameter with positive derivative (e.g., `ν, S --> V` at `ν = 0.0`, `param = :ν`), once `I = 0`, `tot_rate == 0.0`, `dra[j] = S > 0`, `dt = Inf`, `dt_clipped = min(Inf, Inf) = Inf`, `total_weight = Inf` (line 679), causing `u_pick = rand(rng) * Inf = Inf` and `NaN` gradient.

### L2. `randomized_cavity_gradient` divides by zero (`0 / 0 = NaN`) when all nodes are initially infected (`n_sus == 0`)
- **Location:** `src/gradients.jl:1001-1004`
- **Execution path:** When `init_infected = collect(1:N)`, `n_sus = 0`, `k_use = min(max(1, k_cavity), 0) = 0`, and `scale_k = n_sus / k_use = 0 / 0 = NaN`, returning `NaN` instead of `0.0`.

### L3. `solve(prob, SellkeWaning(); replicate = r)` downgrades non-`SellkeNoise` tapes to plain `SellkeNoise`
- **Location:** `src/waning.jl:588-595`
- **Execution path:** When `seed === nothing && replicate !== nothing`, lines 591–592 construct `SellkeNoise(_noise_seed(prob.noise), replicate)` instead of calling `next_replicate(prob.noise, replicate)` (as `src/problem.jl:698-699` does), silently dropping `QMCSellkeNoise` or `SplitSellkeNoise` wrappers.

### L4. `simulate_lowrank` and `simulate_waning` do not filter or validate `saveat` to `[t0, t1]`
- **Locations:** `src/lowrank_epn.jl:201-215`, `src/waning.jl:379-410`
- **Execution path:** Unlike `_build_save_grid` (used by all other solvers), both functions construct `save_grid = sort(Float64.(collect(saveat)))` without filtering to `[t0, t1]`, deduplicating, or rejecting `saveat <= 0` for scalar steps. Passing `saveat = [0.0, 10.0, 100.0]` on `tspan = (0.0, 50.0)` appends a fabricated `t = 100.0` entry with the `t = 50.0` state (and `saveat = -1.0` silently yields an empty `save_grid`).

### L5. [Round 9 doc error] `README.md:26` references nonexistent file `vignettes/29_case_study_hospital_outbreak.qmd` and misdescribes Vignette 29
- **Location:** `README.md:26`
- **Detail:** States `vignettes/01_sir_basics.qmd` through `vignettes/29_case_study_hospital_outbreak.qmd` and *"an end-to-end hospital outbreak case study"*. The actual Vignette 29 (`vignettes/manifest.jl:249-255`) is `vignettes/29_mass_asymptomatic_testing_and_control.qmd` ("State-Triggered & Mass Asymptomatic Testing Control in Structured Settings" — a congregate facility cell-and-wing outbreak).

### L6. [Round 9 doc error] `docs/src/index.md:27-30` gives an inconsistent 8-part curriculum mapping and misdescribes Vignette 29
- **Location:** `docs/src/index.md:27-30` vs. `vignettes/manifest.jl:24-258` / `docs/src/vignettes.md`
- **Detail:** `docs/src/index.md` groups Parts III–IV as *"coupling & Rao–Blackwellised final-size inference, transmission trees, continuous-hazard PDMPs/CHV, structured networks & households, problem converters, and experimental modules"*, Parts V–VI as *"deterministic & QMC Sellke, Laplace-Sellke..., Volterra FLLN/FCLT, non-centered Bayesian inference..., global sensitivity..., rare-event IS, gradients & cavity, and continuous waning immunity"*, and Part VIII as *"an end-to-end non-Markovian hospital outbreak case study"*. In `vignettes/manifest.jl`, Part II covers waning & hybrid PDMPs (7–11), Part III covers networks (12–14), Part IV covers converters/QMC/Laplace/Volterra (15–18), Part V covers coupling/sensitivity/gradients/rare events (19–23), Part VI covers trees/diagnostics/inference (24–26), Part VII covers discrete-time (27–28), and Part VIII covers mass asymptomatic testing & control (`29_mass_asymptomatic_testing_and_control.qmd`).

---

## Performance & Inefficiencies

1. **Per-call `compile_propensities` in `loglikelihood_jump_path` (`src/diagnostics.jl:302-313`):** Every call with `pmap !== nothing` invokes `Catalyst.symmap_to_varmap` and `compile_propensities(adapted, p_merged)` instead of reusing the cached parameter-runtime RGF `_get_param_propensity_rgf(adapted)` (as `loglikelihood_sellke_path` at `src/diagnostics.jl:1172` already does). Because `centered_da_mcmc` and `asis_sellke_mcmc` call `loglikelihood_jump_path(sol_cur, pmap)` twice per MCMC iteration (`src/inference_ncp.jl:1339, 1391, 1400`), this adds repeated symbolic-lookup overhead inside the MCMC hot loop.
2. **Repeated $O(N(N + |E|))$ allocations in `epn_component_summary` (`src/lowrank_epn.jl:811-826`):** Runs $2N$ independent BFS traversals (`epn_out_component` and `epn_in_component` per node), allocating a fresh `BitVector` and queue on every call (and $2 M N$ times inside `epn_ensemble_stats`). Reusing scratch buffers and condensing strongly connected components (Tarjan SCC) would dramatically speed up large-graph EPN ensembles.
3. **Full heap rebuild & $O(m)$ permutation allocation per `StatePulse` removal (`src/solvers/hybrid.jl:703-748`):** `_remove_auto_occupants_random!` allocates `perm = collect(1:m)` and constructs a brand-new `BinaryMinHeap` even when removing a single occupant (`k = 1`).

---

## Summary Verdict

Round 9 (`b709b20`) tightened several important mathematical guards (Laplace/Volterra/SIR checks, Gaussian lane census, split coupling), but introduced **two clear regressions** — **H1** (`_det_draw_index`'s 8-bit `step < 256` limit breaking `DeterministicSellke` on populations/event counts > 256) and **H2** (the copy-pasted `score_function_gradient` guard breaking `coupled_fd_gradient` on `@flow`/`@interventions`/`@infectivity`/`@susceptibility`/`Inf` horizon) — plus two Round 9 doc mismatches (**L5**, **L6**).

The full core-engine sweep also uncovered **two critical bugs** (**C1**: undefined `_eval_kernel_ueff!` crashing `QuadratureInversion` on `@infectivity` models; **C2**: `-Inf` poisoning `glob_heap` in `MultiLayer` discrete probability-1 edges, halting all infections) and **four high-severity structural gaps** (**H3**: the 5-module `@branch` `isempty(dists)` blind spot; **H4**: missing `@susceptibility` disqualification in `classify_params`/`final_size`; **H5**: `final_size` `SellkeNoise` over-constraint breaking `AbstractSellkeNoise`; **H6**: multi-outcome `centered_da_mcmc`/`asis_sellke_mcmc` replay failure and allowlisted-but-incompatible `SellkeRTC`/`SellkeNetwork` in Gaussian NCP inference). Fixing **C1–C2** and **H1–H6** first will eliminate all crash-class and silent-wrong-answer issues cleanly.
