# Adversarial Code Review v4 — `Sellke.jl` (`HEAD 94d1fc6`)

Scope: Read-only audit of `Project.toml`, `src/**`, and `ext/**` at commit `94d1fc6` (post-v3 hardening), covering mathematical/statistical correctness, concurrency/locking, AD/likelihoods, API/DSL semantics, and hot-loop performance/allocations. Every finding below was verified directly in the current source files; no previously fixed v1–v3 issues are repeated unless incomplete or regressed.

---

## Critical Findings

### C1. AB-BA Deadlock (Lock-Order Inversion) Between `_ReportCache.lock` and `_SYMBOLICS_LOCK`
- **Locations:**
  - `src/solvers/individual.jl:464-475` (`_get_cached_driven_plan`)
  - `src/classify.jl:124-132` (`_get_cached_propensities`)
  - `src/convert.jl:1889-1939` (`_get_cached_discrete_template`)
  - Unguarded `Symbolics.*` calls under `c.lock`: `src/solvers/network.jl:101-123` (`_get_cached_network_params`), `src/solvers/discrete.jl:129-143` (`_get_cached_discrete_prob_info`), `src/solvers/final_size.jl:91-106` (`_get_cached_auto_exits_vec`)
- **Mechanism & Witness:**
  `src/problem.jl:360-383`, `src/adapter.jl:548-570`, `src/solvers/individual.jl:89-111`, and `src/solvers/hybrid.jl:2881-2895` explicitly establish the global lock order `_SYMBOLICS_LOCK -> c.lock`. However, the three cache getters above acquire `c.lock` *first* and then invoke functions that acquire `_SYMBOLICS_LOCK`:
  1. `_get_cached_driven_plan` locks `report.cache.lock` (`individual.jl:466`), then calls `_build_driven_plan` -> `_compile_hazard_functions` (`individual.jl:90`), which locks `_SYMBOLICS_LOCK`.
  2. `_get_cached_propensities` locks `report.cache.lock` (`classify.jl:126`), then calls `compile_propensities` -> `_get_param_propensity_rgf` (`adapter.jl:549`), which locks `_SYMBOLICS_LOCK`.
  3. `_get_cached_discrete_template` locks `report.cache.lock` (`convert.jl:1893`), then calls `SellkeProblem` (`classify_structure` / `classify_params` -> `_SYMBOLICS_LOCK`) and `_get_cached_propensities`.
  4. `_get_cached_network_params`, `_get_cached_discrete_prob_info`, and `_get_cached_auto_exits_vec` call `Symbolics.substitute` / `Symbolics.get_variables` while holding `c.lock` *without* `_SYMBOLICS_LOCK`, racing with threads holding `_SYMBOLICS_LOCK`.
  - **Witness:** Under `EnsembleThreads()` on a `SellkeProblem` with scheduled interventions (or concurrent `solve` + observable indexing `sol[:Obs]` sharing `prob.report`), Thread A enters `_get_cached_driven_plan(prob.report, :role)` (holds `c.lock`, waits for `_SYMBOLICS_LOCK`) while Thread B enters `_get_cached_iv_epoch_report(prob.report, ...)` or `_eval_observed_series(sol, :Obs)` (holds `_SYMBOLICS_LOCK`, waits for `c.lock`) → **permanent AB-BA deadlock**.
- **Concrete Fix:**
  Apply the exact double-checked locking pattern already used in `src/problem.jl:362-383` and `src/solvers/hybrid.jl:2877-2896` to all six cache getters: fast-path check under `c.lock` only; on cache miss, release `c.lock`, acquire `_SYMBOLICS_LOCK`, re-check under `c.lock`, compute outside `c.lock` (while holding `_SYMBOLICS_LOCK`), then write back under `c.lock`.

---

### C2. Pass-1 Driven Species Promoted to `level1.autonomous` via Zero-Pruning Are Permanently Frozen Across All Trajectory Solvers
- **Locations:**
  - `src/solvers/individual.jl:452-455` (`plan.is_auto` populated from `sc.autonomous` instead of active autonomous species), `src/solvers/individual.jl:1513, 1651`
  - `src/solvers/hybrid.jl:3042, 3228, 3302, 3307`
  - `src/solvers/discrete.jl:817, 1352, 1556, 1641`
  - `src/solvers/order_stat.jl:462, 536`
- **Mechanism & Witness:**
  In Pass 2 (`src/classify.jl:715-738`), if all driven exits from a Pass-1 driven species `S2 ∈ sc.driven` are zero-pruned, `S2` is promoted to `active_auto` (`report.level1.autonomous`), allowing autonomous reactions `I --> S2` (L1.3 passes) and `S2 --> R` (L1.6–L1.7 pass), certifying `report.level === :final_size`.
  In `_build_driven_plan` (`individual.jl:137-139`), `active_driven` is set to `report.level1.classes` (excluding `S2`), **but `plan.is_auto` (`individual.jl:452-455`) only marks `sc.autonomous`**, leaving `is_auto[S2] == false` AND `driven_to_class_vec[S2] == 0`.
  - **Witness:**
    ```julia
    rn = @reaction_network begin
        β1, S1 + I --> 2I
        β2, S2 + I --> 2I
        σ,  I --> S2
        v2, S2 --> R
    end
    prob = SellkeProblem(rn, [:S1 => 50, :S2 => 0, :I => 5, :R => 0], (0.0, 200.0),
                         [:β1 => 0.3, :β2 => 0.0, :σ => 0.5, :v2 => 0.2])
    ```
    `classify_params` certifies `:final_size` with `level1.classes = [S1]` and `level1.autonomous = [S2, I, R]`. When solved with `SellkeIndividual()`, `SellkeHybrid()`, `SellkeDiscrete()`, or `SellkeOrderStat()`:
    1. Every `I` individual transitioning `I --> S2` hits `if is_auto[dest]` (`individual.jl:1291`, `hybrid.jl:2387`, `discrete.jl:1094`, `order_stat.jl:304`) → **`false`**, and `driven_to_class_vec[S2] == 0`, so **no exit event `S2 --> R` is ever scheduled**. At `t = 200`, `sol[:R][end] == 0` and all individuals are permanently stuck in `S2` (while `SellkeRTC` and `SellkeFinalSize` transition all of them to `R`).
    2. `sol.severity`, `u_eff` zeroing under `has_het_inf`, `absorbing_occ` reactivation, and `EventLedger.censored_sojourns` all iterate `sc.autonomous` instead of active autonomous compartments, dropping `S2` or double-counting `u_eff[S2]`.
- **Concrete Fix:**
  Store `active_auto::Vector{Int}` on `_DrivenPlan` (set to `report.level1.autonomous` when `report.level === :final_size && report.level1 !== nothing`, otherwise `[i for i in 1:n_sp if !(i in counter_set) && driven_to_class_vec[i] == 0]`), populate `plan.is_auto` from `plan.active_auto`, and iterate `plan.active_auto` everywhere instead of `sc.autonomous` in `individual.jl`, `hybrid.jl`, `discrete.jl`, and `order_stat.jl`.

---

### C3. `_carry_event_heap` Rescales Already-Quantized Discrete Dwell Times, Creating Zero-Probability Gaps & Distorted Geometric Laws in `SellkeDiscrete`
- **Locations:**
  - `src/solvers/hybrid.jl:2699-2700` (`:markov` + `hazard_mode = :probability`)
  - `src/solvers/hybrid.jl:2711, 2719-2720` (`:markov` + `hazard_mode = :exp_survival`)
  - `src/solvers/hybrid.jl:2759-2760, 2852-2853` (`:competing`, `:branching`, `:composite` with `dt !== nothing`)
- **Mechanism & Witness:**
  In `SellkeDiscrete(dt = 1.0, dwell_rounding = :ceil)`, every active occupant in `event_heap` at intervention time `t_iv` has an already-quantized grid exit time `ev.time = t_iv + m * dt` with integer `m >= 1`, so `rem_old = ev.time - t_iv ∈ {dt, 2dt, 3dt, ...}` (never `< dt`).
  - **Witness 1 (`:exp_survival`):** `I --> R` with `γ_old = 0.5`, intervention at `t_iv = 1.0` sets `γ_new = 0.25` with `carry_autonomous = true`. Line `2711` computes `rem_new = rem_old * (0.5 / 0.25) = 2 * rem_old ∈ {2.0, 4.0, 6.0, ...}`. **Every odd step (`t = 2.0, 4.0, 6.0, ...`) has exact probability `0.0`** of recovery! Even a tiny decrease `γ_old = 0.5 -> γ_new = 0.499` maps `rem_old = 1.0 -> rem_new = 1.002 -> ceil = 2.0`, giving **0% exit probability at `t_iv + dt`** instead of `1 - exp(-0.499) = 39.3%`.
  - **Witness 2 (`:probability`):** `p_old = 0.5 -> p_new = 0.4` (`old_λ / new_λ ≈ 1.357`): `rem_old = 1.0 -> rem_new = 1.357 -> ceil = 2.0` → **0% exit probability at `t_iv + dt`** instead of **40%**. Conversely, `p_old = 0.5 -> p_new = 0.6` (`old_λ / new_λ ≈ 0.756`): `rem_old = 2.0 -> 1.513 -> ceil = 2.0`, keeping next-step exit probability stuck at 50% instead of 60%.
- **Concrete Fix:**
  For `dt !== nothing`, conditionally de-quantize the latent continuous residual inside `((m - 1) * dt, m * dt]` (for `:markov` with rate `λ_old`, draw `u_deq = draw_uniform(noise, LANE_CARRY, ev.entity_id, 540, iv_seq)` and set `rem_cont = (rem_old - dt) - log1p(-u_deq * (-expm1(-λ_old * dt))) / λ_old`), then rescale `rem_new = rem_cont * (λ_old / λ_new)` and re-quantize via `_quantize_dwell_to_grid(rem_new, dt, dwell_rounding)`. This preserves pathwise monotonicity while recovering the **exact** discrete Geometric(`p_new`) residual law. (Similarly, store unquantized latent continuous `τ` or conditionally de-quantize on `(τ_old - dt, τ_old]` for continuous non-exponential distributions in `SellkeDiscrete`.)

---

### C4. `_gamma_logq_ad` Hard 400-Iteration Cap Silently Corrupts `logccdf` and ForwardDiff Gradients for `Gamma`/`Erlang` Shape `a >= 300–400`
- **Location:** `src/diagnostics.jl:388-441` (specifically lines `399`, `416`, `421`)
- **Mechanism & Witness:**
  In the Lentz continued-fraction branch (`z >= a + 1`, lines `411-440`), `min_iters = max(2, ceil(Int, a_primal) + 2)` while the loop is hard-capped at `for i in 1:400`. In Legendre's CF for `Γ(a, z)`, `an = -i * (i - a) = i * (a - i)` remains strictly positive until `i > a`, so the CF does not even begin converging until after `i ≈ a`.
  - **Witness:** `d = gamma_mean_cv(5.0, 0.04)` has shape `a = 625.0`, scale `θ = 0.008` (or `Gamma(400.0, 1.0)` at `x = 405.0`). Calling `loglikelihood_sellke_path` with `ForwardDiff.Dual` parameters on a censored sojourn at `z = 626.0` terminates the loop at `i = 400 < 625`, silently returning a wildly wrong `logccdf` and wrong derivative with no error or warning. Even at `a = 350, z = 351`, the remaining 50 iterations after `i = 350` are insufficient for `1e-15` convergence. Likewise, the series branch (`z < a + 1`, line `399`) fails to converge in 400 terms for `a = z = 10_000` (`cv = 0.01`, where tail ratio after 400 terms is `~exp(-8) ≈ 3e-4`).
- **Concrete Fix:**
  Scale the iteration cap dynamically (e.g., `max_iters = max(400, ceil(Int, a_primal) + 600)` for Lentz CF, and `max(400, ceil(Int, 10 * sqrt(max(1.0, a_primal))) + 400)` for the series), or switch to Temme's uniform asymptotic expansion / `SpecialFunctions.gamma_inc` with an explicit analytical `ChainRules`/dual wrapper for `∂Q/∂a` (finite-difference or quadrature) and exact `∂Q/∂z = -z^(a-1) exp(-z) / Γ(a)` when `a > 200`. At minimum, raise an error if convergence is not reached instead of silently returning an unconverged iterate.

---

## High Findings

### H1. Philox4x64 RNG Counter Collisions on Reactivation, Autonomous `transfer_pop`, and `_carry_event_heap` Salt Arithmetic
- **Locations:**
  - `src/solvers/hybrid.jl:841` (`_apply_hybrid_state_pulses!`), `src/solvers/hybrid.jl:3233` (`absorbing_occ` reactivation)
  - `src/solvers/discrete.jl:619` (`_apply_discrete_state_pulses!`), `src/solvers/discrete.jl:1561` (`absorbing_occ` reactivation)
  - `src/solvers/hybrid.jl:2561, 2580` (`_draw_cat_carry`, `_carry_dist_eval`)
- **Mechanism & Witness:**
  1. **Reused `hop_step = 1` on `eid`:** When `transfer_pop(:E => :I, k)` moves an occupant `eid` from autonomous `src = E` to autonomous `dst = I`, it reuses `eid = removed_occ[m_idx][1]` (`hybrid.jl:819`, `discrete.jl:580`) and samples its new dwell with `hop_step = 1` (`hybrid.jl:841`, `discrete.jl:619`), consuming the **exact same Philox counter `(LANE_DWELL, eid, sub_id, 1)`** already used for `eid`'s sojourn in `E`! If `E` and `I` share the same dwell distribution, the transferred individual draws the *exact identical* dwell time.
  2. **Reused `hop_step = 1` on reactivation:** When an occupant enters `I` at `t = 0` (`hop_step = 1`), is paused into `absorbing_occ[I]` when `γ -> 0` at `t = 1`, and reactivated when `γ -> 0.5` at `t = 2`, lines `hybrid.jl:3233` and `discrete.jl:1561` call `_sample_*_hop*(..., eid_a, 1, ...)` with `hop_step = 1`, colliding with its initial draw at `t = 0` and drawing identical dwells on every repeated off/on cycle.
  3. **Additive salt collision in `_carry_event_heap`:** `_draw_cat_carry` (`hybrid.jl:2561`) and `_carry_dist_eval` (`hybrid.jl:2580`) pass `sub_id = salt + iv_seq, step = 1` instead of `sub_id = salt, step = iv_seq`. For a multi-clock compartment, clock `kn = 2` at `iv_seq = 1` (`sub_id = 703, step = 1`) collides bit-for-bit with clock `kn = 1` at `iv_seq = 2` (`sub_id = 703, step = 1`).
- **Concrete Fix:**
  1. Store `hop_step::Int` in `absorbing_occ` tuples (making them 5-tuples `(eid, ι, enter_t, init_age, hop_step)`) and increment `next_hop = old_hop + 1` on both `transfer_pop` and reactivation (storing `next_hop` on the new `_AutoEvent`).
  2. In `_draw_cat_carry` (`hybrid.jl:2561`), `_carry_dist_eval` (`hybrid.jl:2580`), and `hybrid.jl:2663, 2695`, pass `salt` as `sub_id` and `iv_seq` as `step` (matching `hybrid.jl:2740`).

---

### H2. `:markov` Short-Circuit in `_sample_initial_autonomous_hop_with_age` Drops Initial Ages for `@infectivity` Kernels
- **Location:** `src/distributions.jl:1177-1179`
- **Mechanism & Witness:**
  ```julia
  if ic === :fresh || spec.policy === :absorbing || spec.policy === :markov
      τ, dest, rx = _sample_autonomous_hop_at(noise, spec, entity_id, 1, t0)
      return (τ, dest, rx, 0.0)
  ```
  Although exponential exits are memoryless for exit timing, `sampled_age` is used by `SellkeHybrid` (`hybrid.jl:3108`) and `SellkeDiscrete` (`discrete.jl:1453`) to initialize `_ActiveInfectivePool` for `@infectivity I(τ)` kernels!
  - **Witness:** A renewal model with `@infectivity I(τ) = τ >= 2.0 ? 10.0 : 0.0`, `β, S + I --> 2I`, `γ, I --> R` (Markov exit!) and `initial_condition = InitialHistory(:I => fill(3.0, 5))` (or `:equilibrium` / `GrowthAge(r)` / `AgeDensity(f)`). Because `spec.policy === :markov`, line `1177` returns `sampled_age = 0.0`, causing **zero infectivity** over `[0, 2.0)` instead of `10.0`!
- **Concrete Fix:**
  Do not short-circuit `spec.policy === :markov` when `ic !== :fresh`: return the requested `InitialHistory` age, sample `Exponential(1/(r + spec.total_rate))` for `:equilibrium` / `GrowthAge(r)` (which is the exact Euler–Lotka age density for `Exponential(1/spec.total_rate)`), and sample from `AgeDensity` while still using the memoryless exit hop.

---

### H3. Three `hazard_mode = :probability` Bugs in `SellkeDiscrete` (Non-`:fresh` IC, Heterogeneous Infectivity, Overlapping `MultiLayer`)
- **Locations:**
  - `src/solvers/discrete.jl:1430-1437, 1801-1806, 2469-2474` (non-`:fresh` initial conditions)
  - `src/solvers/discrete.jl:1723-1732` (`edge_step_hazard` with `[infectivity = Dist]`)
  - `src/solvers/network.jl:1288` + `src/solvers/discrete.jl:1724-1728, 2890-2903` (overlapping `MultiLayer`)
- **Mechanism & Witnesses:**
  1. **Non-`:fresh` IC uses continuous rates instead of Reed–Frost probabilities:** In `_simulate_discrete_wellmixed` (`1433`), `_simulate_discrete_network_graph` (`1804`), and `_simulate_discrete_households` (`2472`), whenever `initial_condition !== :fresh` (e.g., `:equilibrium` or `InitialHistory(:I => [0.0])`), the code bypasses `_sample_discrete_hop_int` and calls `_sample_initial_autonomous_hop_with_age`, which treats `spec.rates` as continuous rates. For standard Reed–Frost with `p_rec = 1.0`, `initial_condition = :fresh` recovers deterministically in `dt = 1.0`, whereas `InitialHistory(:I => [0.0])` samples `Exponential(1.0)` (geometric with `p = 1 - e^-1 ≈ 0.632` instead of `1.0`!).
  2. **Heterogeneous infectivity crashes `edge_step_hazard`:** On `NetworkContact`/`SpatialKernel`/`MultiLayer`, `discrete.jl:1724-1727` multiplies `κ_c * w * ι` *before* checking `<= 1.0` and applying `-log1p(-val)`. Any unbounded infectivity distribution (e.g. `Gamma(2, 0.5)`) with `κ_c * w = 0.4` crashes with `DomainError` whenever an individual draws `ι > 2.5`—and disagrees with `WellMixed` (`discrete.jl:360`) and `Households` (`discrete.jl:2617, 2667`), which both use exact Reed–Frost survival `-log1p(-p_base) * ι` (`p_eff = 1 - (1 - p_base)^ι ∈ [0, 1)` for all `ι >= 0`).
  3. **Overlapping `MultiLayer` sums probabilities instead of log-escapes:** `_multilayer_to_network` (`network.jl:1288`) sums layer weights `w = w_1 + w_2` into a single edge. Under `SellkeDiscrete(; hazard_mode = :probability, contact = MultiLayer(...))`, two overlapping layers with `p_1 = 0.6, p_2 = 0.6` (`freq_dep = false`) produce `w = 1.2 > 1.0` → **`DomainError`**; and for `p_1 = 0.3, p_2 = 0.3`, it computes escape probability `1 - 0.6 = 0.40` instead of independent-layer escape `(1 - 0.3)^2 = 0.49` (inconsistent with `β_global`, which IS combined multiplicatively!).
- **Concrete Fix:**
  1. For `hazard_mode === :probability` and `spec.policy === :markov`, handle `:equilibrium`/`GrowthAge`/`InitialHistory` via geometric/log-escape rates `-log1p(-p_j)` (with deterministic `dt` when `p_j == 1.0`).
  2. In `edge_step_hazard`, validate `p_base = κ_c * w ∈ [0, 1]` and return `ι * (p_base == 1.0 ? Inf : -log1p(-p_base))` (or `0.0` when `ι == 0`).
  3. For `MultiLayer` under `hazard_mode === :probability`, lower overlapping layers by accumulating `-log1p(-p_layer)` per edge (validating each `p_layer ∈ [0, 1]`) and passing pre-converted log-escape hazards to `_simulate_discrete_network_graph` (or caching separate `:rate` and `:probability` networks).

---

### H4. `SellkeRTC` Silently Ignores `[susceptibility = ...]` and `[infectivity = ...]` Heterogeneity
- **Locations:** `src/solvers/rtc.jl:348-360` and `src/problem.jl:743-757`
- **Mechanism & Witness:**
  `simulate_rtc` checks `_get_cached_has_nonexp(report)` (which only inspects `PassageSpec`, `BranchSpec`, `ThresholdSpec`, and `[misc = (dwell = ...)]`) and `_has_infectivity_kernels(adapted)`, but **never checks `_get_cached_het_dists(report)`**.
  - **Witness:** A Markov SIR `@sellke_network` with `@species S(t) [susceptibility = Gamma(1.0, 10.0)]` (mean susceptibility = 10!) solved with `solve(prob, SellkeRTC())` succeeds silently and runs a homogeneous `α = 1` simulation with 10× lower transmission.
- **Concrete Fix:**
  In `simulate_rtc` (`src/solvers/rtc.jl:354`), check `sus_dists, inf_dists = _get_cached_het_dists(report)` and throw `ArgumentError` if `any(!isnothing, sus_dists) || any(!isnothing, inf_dists)`.

---

### H5. Converter Bugs: `ODEProblem` Crashes on `@flow` + `expand_erlang` + `:equilibrium`; `approximate = :erlang` on `@branch` with `u0 > 0` Deletes/Misassigns Initial Occupants
- **Locations:**
  - `src/convert.jl:1548` (`ODEProblem` with `ContinuousFlow` / `@flow` and `low.expanded == true`)
  - `src/convert.jl:1173-1176, 1995-2000` (`_lower_to_markov_system` & `DiscreteProblem` with `pl.mode === :multi_branch_chains`)
- **Mechanism & Witnesses:**
  1. **Crash on fluid `u0`:** In `ODEProblem(prob; expand_erlang = true)` with `@flow` and `initial_condition = :equilibrium` (e.g., `u0 = [:S => 99, :I => 1, :R => 0]`, `I --> R ~ Gamma(2, 1.0)`), `_lower_to_markov_system(..., for_fluid = true)` produces `low.u0_pairs = [S => 99.0, I_1 => 0.5, I_2 => 0.5, R => 0.0]`. Line `1548` then calls `SellkeProblem(low.rn, low.u0_pairs, prob.tspan, low.p_pairs)`, which calls `_validate_u0_vec` (`src/problem.jl:48`) and **crashes with `ArgumentError: Initial species counts must be non-negative integers`**!
  2. **Silent deletion / misassignment of `u0 > 0` in `@branch` with `approximate = :erlang`:** When `I` has `@branch` with distinct branch distributions (e.g., `0.1, ~ Weibull(2, 3), I --> R; 0.9, ~ Weibull(3, 5), I --> H`) and `u0[I] = 10 > 0`, `_validate_conversion_common` allows `approximate = :erlang` (lines `454-467`, `935-941`). However, `_lower_to_markov_system` (`1175`) assumes `u0[i] == 0` and unconditionally pushes `0` for every branch stage when `for_fluid == false`! Thus:
     - `JumpProblem(prob; approximate = :erlang)` and `to_pdmp_problem(prob; approximate = :erlang)` **silently delete all 10 initial infecteds (`u0[I] -> 0`)**!
     - `DiscreteProblem(prob; approximate = :erlang)` (`1997`) puts `prob.u0[I] = 10` into `tpl.first_stage_idx[I]`, assigning **100% of initial infecteds to Branch 1 (`p = 0.1`) and 0% to Branch 2 (`p = 0.9`)**!
- **Concrete Fix:**
  1. In `ODEProblem` (`convert.jl:1548`), compile propensities directly via `ad_low = adapt_reaction_system(low.rn); cp = compile_propensities(ad_low, low.p_pairs)` instead of constructing an integer-only `SellkeProblem` on fluid `low.u0_pairs`.
  2. In `_lower_to_markov_system` (`convert.jl:1173-1176`), when `!for_fluid && prob.u0[i] > 0` on `:multi_branch_chains`, either reject `approximate = :erlang` when `u0[i] > 0` (directing to `:markov_surrogate` or `SellkeIndividual`) or allocate `prob.u0[i]` deterministically/multinomially across branch entry stages proportional to `br.prob` (and mirror that allocation in `DiscreteProblem` instead of `first_stage_idx`).

---

### H6. `SellkeIndividual` Omits `absorbing_occ` from `EventLedger.censored_sojourns`, Diverging from `SellkeHybrid` in `loglikelihood_sellke_path`
- **Location:** `src/solvers/individual.jl:1252-1258, 1312-1319, 1380-1386, 1590-1598, 1652-1659` (compare `src/solvers/hybrid.jl:3072, 3304-3312`)
- **Mechanism & Witness:**
  In `SellkeHybrid`, v3 added `absorbing_occ` tracking and exported those occupants into `EventLedger.censored_sojourns` (`hybrid.jl:3307-3311`) so that trajectories simulated at a boundary parameter (e.g., `γ = 0.0` where `I --> R` is pruned and `I` is `:absorbing`) still record censored `I` occupants when scored via `loglikelihood_sellke_path(sol, [:β => 0.3, :γ => 0.5])`.
  `SellkeIndividual` does **not** track `absorbing_occ` at all: if `spec.policy === :absorbing` (or `τ == Inf`), those occupants are dropped from `event_heap` and absent from `ledger.censored_sojourns`. Consequently, on the exact same trajectory simulated with `γ = 0.0`, `loglikelihood_sellke_path(sol_ind, [:β => 0.3, :γ => 0.5])` **omits `-0.5 * ∫ I(t) dt`**, disagreeing with `SellkeHybrid` and giving an invalid likelihood!
- **Concrete Fix:**
  Track `absorbing_occ` in `_simulate_individual` when `save_events == true` for autonomous compartments that have at least one structurally outgoing reaction in `adapted.reactions`, and append them to `cens` in `individual.jl:1653-1656` (matching `hybrid.jl:3307-3311`).

---

### H7. `loglikelihood_sellke_path` Drops Zero-Pruned Same-Stoichiometry Driven Reactions in `grouped_map`; `loglikelihood_jump_path` Silently Returns `0.0` with `saveat`
- **Locations:**
  - `src/diagnostics.jl:948-957, 1029-1043` (`loglikelihood_sellke_path`)
  - `src/diagnostics.jl:288-290, 334-338` (`loglikelihood_jump_path`)
- **Mechanism & Witnesses:**
  1. **Zero-pruned `grouped_map` mismatch:** Suppose a model has two infection reactions with identical net stoichiometry (`β1, S + I1 --> E + I1` and `β2, S + I2 --> E + I2`), simulated at `β2 = 0.0` (`sol.report` prunes `r2`), and scored via `loglikelihood_sellke_path(sol, [:β1 => 0.3, :β2 => 0.2])`. At line `1025`, `non_auto_rxs` includes **both** `r1` and `r2` in the survival integral `-r_sum * dt`, but `grouped_map` (`948-957`) is built from `sol.report`'s pruned `plan` and therefore omits `r2`. At every `S --> E` event (`1042`), `ark` evaluates `rates[r1]` instead of `rates[r1] + rates[r2]`, violating likelihood normalization and biasing `∇_β2 ℓ`!
  2. **`loglikelihood_jump_path` silent `0.0` & truncated horizon:** In `!net_jump` mode (`save_events = true`), line `290` checks `length(ts) >= 2 || return 0.0` and line `334` sets `t_end = ts[end]`. If a user ran `solve(prob; save_events = true, saveat = [10.0])` (single save point), `length(ts) == 1` and `loglikelihood_jump_path(sol)` **silently returns `0.0`** even when 50 events exist in `sol.events`! If `saveat = [0.0, 5.0]` on `tspan = (0.0, 10.0)`, `t_end = 5.0 < ev_t[end]`, skipping the final survival interval `[ev_t[end], 10.0]`.
- **Concrete Fix:**
  1. Build `grouped_map` in `loglikelihood_sellke_path` by grouping *all* structurally non-autonomous reactions in `adapted.reactions` that share identical `net` stoichiometry (and same source/role group), rather than relying on `sol.report`'s pruned `plan`.
  2. In `loglikelihood_jump_path` (`!net_jump`), remove the `length(ts) >= 2` early return and compute `t_end` from `sol.retcode == MaxIters ? (isempty(ev_t) ? t_cur : ev_t[end]) : (isfinite(sol.prob.tspan[2]) ? sol.prob.tspan[2] : ts[end])` (matching `loglikelihood_sellke_path` lines `997-999`).

---

### H8. `SellkeReproductiveNumbersExt` Computes Wrong `R_0` on `@flow` (Dummy Rate `1.0`), `with_sellke`, and Non-Exponential `CompetingRisks`
- **Location:** `ext/SellkeReproductiveNumbersExt.jl:18-59`
- **Mechanism & Witness:**
  `_validate_ngm_support` forwards `prob.system` directly to `ReproductiveNumbers.next_generation_matrix` / `basic_reproduction_number`, rejecting only `@infectivity`, `[threshold = ...]`, and non-unit-mean heterogeneity. It fails to reject:
  1. **`@flow` / `ContinuousFlow`:** In `src/dsl.jl:1356`, any `@flow`-dependent reaction `β * V, S --> I` is lowered onto `prob.system` with **dummy rate `1.0`** (with the actual rate `β * V` stored in `FlowSpec.rx_multipliers`). Calling `basic_reproduction_number(prob)` silently computes `R_0` using `1.0` instead of `β * V`!
  2. **`with_sellke(rn; exits = ...)` and `[misc = (dwell = ...)]`:** `with_sellke` attaches `PassageSpec`/`BranchSpec` metadata *without modifying* `rn`'s Catalyst reaction rates, so `prob.system` still holds the original (potentially completely unrelated) Catalyst rates!
  3. **Non-exponential `CompetingRisks` (≥2 exits) and `~ Dist(t)`:** `@sellke_network` lowers each competing exit independently to `1 / E[D_k]` rather than `surrogate_rates_competing(dists)`, which produces the wrong `R_0` whenever multiple non-exponential clocks compete (or when `~ Dist(t)` varies with time).
  4. **Embedded `interventions`:** Ignored without warning/error.
- **Concrete Fix:**
  Reject `Sellke._has_problem_flow(prob)`, `Sellke._has_problem_interventions(prob)`, time-dependent reactions/passages, and any compartment whose compiled `CompiledAutonomousExit` differs in mean sojourn or routing from `prob.system`'s Markov rates (or lower via `_lower_to_markov_system(...; approximate = :markov_surrogate)` only when explicitly requested).

---

### H9. Pass-2 Classification Gaps: Zero-Weight `@branch` Produces `NaN` Surrogate; L1.7 Misses Infinite-Mean `PassageSpec`; Shedding Misses Multi-Stage `W1 -> W2` & Shed-Species `[infectivity]`
- **Locations:**
  - `src/dsl.jl:1204-1211` (`@branch` surrogate rate `w_k / ∑ w_j E[D_j]`)
  - `src/classify.jl:792-839` (`allow_shed_species`), `src/classify.jl:1054-1065` (L1.7 check)
  - `src/solvers/final_size.jl:190-214` (`_accumulate_autonomous_case!` shedding)
- **Mechanism & Witnesses:**
  1. **Zero-weight `@branch` -> `0.0 / 0.0 = NaN`:** `distributions.jl:1622` explicitly supports interventions setting all `@branch` weights to `0.0`. However, `dsl.jl:1208` lowers `@branch` into Catalyst rate `w_k / (w_1*m_1 + w_2*m_2)`. When `w_1 = w_2 = 0.0`, `Symbolics.substitute` in `classify.jl:670` evaluates `0.0 / 0.0 = NaN`, leaving a `NaN`-propensity reaction active!
  2. **Infinite-mean `PassageSpec` passes L1.7:** `classify.jl:1054-1065` checks L1.7 using Catalyst's fallback rate (`1.0` for unknown distributions like `Pareto(1.0, 1.0)`), certifying `:final_size` even though `E[D] = ∞` (or when `with_sellke` attaches `Dirac(Inf)`).
  3. **Shedding gaps (`allow_shed_species = true`):**
     - `classify.jl:822-826` rejects `[infectivity]` on the shedder `u_sh`, but **not** on the shed species `dst = W` itself. If `W` carries `[infectivity = Gamma(2, 0.5)]`, `final_size.jl:203` ignores `inf_dists[W]` (using `ι = 1.0`), disagreeing with `SellkeIndividual`.
     - `classify.jl:796` allows a shed species `W1` to shed a second shed species `W2` (`I --> I + W1`, `W1 --> W1 + W2`, `S + W2 --> I + W2`). `final_size.jl:190-214` never propagates shedding from `W1` to `W2`, returning `Z = 0` while `SellkeIndividual` produces an outbreak.
- **Concrete Fix:**
  1. In `dsl.jl:1208`, guard the surrogate denominator (`ifelse(denom > 0, w_k / denom, 0.0)` or check `bspec` in `classify.jl`).
  2. In `classify.jl:1054-1065`, validate compiled `PassageSpec` distributions have finite `mean(d)` for infectious/shedding compartments (and degrade zero-weight `@branch` cleanly).
  3. In `classify.jl:822-835`, reject `[infectivity]` on `dst` (`W`) and reject shedding chains where `u_sh in shed_sp_set` (i.e. `isempty(intersect(shed_sp_set, shedder_set))`).

---

### H10. Intervention & `@flow` Edge Cases: `_get_cached_iv_epoch_report` Drops `allow_shed_species`; Re-Entrant Pools Keep Stale `sus_dists`; Pure `@flow` Infections Ignore `[susceptibility]`
- **Locations:**
  - `src/solvers/hybrid.jl:2886-2888` (`_get_cached_iv_epoch_report`)
  - `src/solvers/hybrid.jl:3219`, `src/solvers/discrete.jl:1545` (intervention update of `sus_dists`)
  - `src/solvers/individual.jl:221-230` (`_rx_is_infection_kind` for `@flow` reactions)
- **Mechanism & Witnesses:**
  1. `_get_cached_iv_epoch_report` calls `classify_params(base_report.structural, pvals; equivalence = ..., keep_params = keep_params)` without preserving `allow_shed_species` (inferred from `base_report.level1 !== nothing && base_report.level1.shedding !== nothing` or passed explicitly).
  2. When an intervention modifies a parameter inside `[susceptibility = Gamma(k, 1/k)]` or `[threshold = Gamma(k, θ)]`, `hybrid.jl:3219` / `discrete.jl:1545` re-evaluates `sus_dists`, but never updates `pools[c].sus_dist` or `pools[c].group_thresh_dists`, so subsequent re-entrants/births draw from the old distribution.
  3. In `_build_driven_exit_groups` (`individual.jl:221-230`), a pure `@flow` infection reaction like `@flow V(t) = ...; β * V, S --> I` has Catalyst rate `1.0` (zero species dependencies) and `rx_mult_species` = `Symbol[]` (only continuous variable `V`). `_rx_is_infection_kind` returns `:other` (`is_infection_group = false`), so `individual.jl:567` **silently skips `[susceptibility = ...]` scaling** unless the user manually annotates `[sellke_role = :infection]`.
- **Concrete Fix:**
  1. Propagate `allow_shed_species` into `_get_cached_iv_epoch_report` (store `allow_shed_species::Bool` on `CompilationReport` or pass it from `SellkeProblem`).
  2. Update `pools[c].sus_dist` and `pools[c].group_thresh_dists` on intervention epochs when `iv_rep` changes them.
  3. In `_rx_is_infection_kind`, classify `@flow`-dependent reactions as `:infection` unless `role in non_inf_roles` (or `dest === nothing`).

---

### H11. `carry_conditional_residual` Silently Skips Carrying Discrete Distributions at Their Upper Support Atom
- **Location:** `src/distributions.jl:798-802`
- **Mechanism & Witness:**
  ```julia
  lc_old_a = Float64(Distributions.logccdf(d_old, a))
  lc_old_t = Float64(Distributions.logccdf(d_old, τ_old))
  if !isfinite(lc_old_a) || !isfinite(lc_old_t)
      return max(a, τ_old)
  end
  ```
  For any finite-support discrete distribution (e.g., `d_old = DiscreteNonParametric([2.0, 5.0], [0.5, 0.5])` or `Binomial(5, 0.5)`), an occupant who drew the upper atom `τ_old = 5.0` has `P(D > 5.0) = 0`, so `logccdf(d_old, 5.0) == -Inf`. Line `800` immediately returns `τ_old = 5.0` unchanged even if `d_new` shifts the dwell to `DiscreteNonParametric([10.0, 20.0], [0.5, 0.5])` or `Exponential(100.0)`!
- **Concrete Fix:**
  For `d_old isa DiscreteUnivariateDistribution`, map the conditional probability interval `[S_old(τ_old) / S_old(a), S_old(τ_old^-) / S_old(a)]` using `u_carry` (when supplied) or midpoint `0.5 * (ccdf(d_old, τ_old) + ccdf(d_old, τ_old) + pdf(d_old, τ_old)) / ccdf(d_old, a)` into `d_new` via `logccdf`/`quantile`, handling `ccdf(d_old, τ_old) == 0` cleanly.

---

## Medium Findings

### M1. `SellkeOrdinaryDiffEqExt` Crashes with `MethodError` on Stiff/AutoDiff ODE Solvers (e.g., `Rodas5P()`)
- **Locations:** `ext/SellkeOrdinaryDiffEqExt.jl:9, 20`; `src/solvers/hybrid.jl:1310, 1391, 1448`
- **Mechanism & Witness:**
  `SellkeOrdinaryDiffEqExt` explicitly advertises `Rodas5P()` in its docstring, but `_CalTimeRHS`, `_CHVRHS`, and `_ThinningXCRHS` strictly type their call signatures as `(dy::Vector{Float64}, y::Vector{Float64}, tau::Float64)` and write into `Float64`-typed scratch buffers (`dxc_buf`, `gh_tmp`, `h_buf`). Any implicit solver using default ForwardDiff Jacobians calls `rhs!(du::Vector{Dual}, u::Vector{Dual}, t)` → **`MethodError`**.
- **Concrete Fix:**
  Either pass `autodiff = false` (or document/enforce non-AD Jacobians) in `SellkeOrdinaryDiffEqExt`, or relax the RHS signatures and allocate `eltype(y)` scratch vectors on the rare `eltype(y) !== Float64` path (as `convert.jl:1590` already does).

---

### M2. `_step_thinning!` Can Prematurely Terminate a Simulation on 1-ULP Floating-Point Rounding
- **Location:** `src/solvers/hybrid.jl:1867-1895, 2438-2454`
- **Mechanism & Witness:**
  Line `1867` allows `λ_true <= λ_bar * (1 + 1e-12)`. If `u_acc <= λ_true` passes (`1871`), `event_kind` is initialized to `:limit` (`1873`). If floating-point summation rounding makes `u_acc > acc` by 1 ULP, `picked` remains `false`, returning `(t_cross = t_cand, event_kind = :limit)` with `t_cand < t_limit`. `_hybrid_inner_loop!` (`2438-2454`) treats an unmatched `:limit` as horizon completion and **prematurely terminates the simulation with `ReturnCode.Success`**!
- **Concrete Fix:**
  Track the last positive-weight channel (`last_kind`, `last_g`, `last_e`) and fall back to it whenever `u_acc <= λ_true && !picked` (or initialize `event_kind = :null` instead of `:limit`).

---

### M3. Exported `sample_initial_autonomous_hop` Returns `0::Int` Instead of `nothing` for Sink (`∅`) on `:fresh` / `:markov` / `:absorbing`
- **Location:** `src/distributions.jl:1177-1179, 1279-1284`
- **Mechanism & Witness:**
  Line `1178` calls `_sample_autonomous_hop_at`, which encodes sink `∅` as `0::Int`, whereas all other branches (`1189, 1216, 1224, 1251, 1272`) return `nothing` for `∅`. Exported `sample_initial_autonomous_hop` returns `(τ, 0, rx)` for `:fresh`/`:markov` sink exits—violating its documented return type `Union{Int, Nothing}` (internal solvers only avoid `BoundsError` because they wrap the result in `_dest_to_int`).
- **Concrete Fix:**
  Convert `dest == 0 ? nothing : dest` at `src/distributions.jl:1179` (and ensure `sample_initial_autonomous_hop` always returns `Union{Int, Nothing}`).

---

### M4. `sample_conditional_residual` Loses Precision for `-36 < target_lc < -15` When `invlogccdf` Is Unimplemented
- **Location:** `src/distributions.jl:900-915`
- **Mechanism & Witness:**
  When `Distributions.invlogccdf` throws or returns non-finite (e.g., `MixtureModel`, `Truncated`), line `900` only uses log-survival bisection if `target_lc < -36.0`; otherwise lines `913-914` compute `quantile(d, 1.0 - exp(target_lc))`. At `target_lc = -35.0`, `1.0 - exp(-35.0)` retains only ~1–2 bits of significand in `Float64` (and loses 9+ decimal digits at `target_lc = -20.0`).
- **Concrete Fix:**
  Delegate the fallback directly to `_bracket_logccdf_root(d, target_lc)` (already implemented at `src/distributions.jl:816-842`) whenever `invlogccdf` fails, or lower the threshold from `-36.0` to `-1.0`.

---

### M5. `_extract_donor_factor` Does Not Verify Remaining Multiplicative Factors Are Donor-Free; `_het_mean_scale_for_rx` Scales Non-Infection Exits by Susceptibility
- **Locations:** `src/solvers/individual.jl:299-325`; `src/convert.jl:958-990`
- **Mechanism & Witnesses:**
  1. In `_extract_donor_factor` (`individual.jl:299-325`), for `h_ex = β * I * exp(-c * I)` (`op === (*)`), `args = [β, I, exp(-c * I)]`. Factor `I` sets `hit_idx = 2`; `exp(-c * I)` returns `ok_j = false`; line `323` returns `(true, β * exp(-c * I))` without checking that remaining factors don't depend on `I`, so `_eval_driven_hazards_het!` evaluates `β * exp(-c * u_counts[I]) * u_eff[I]` instead of `β * u_eff[I] * exp(-c * u_eff[I])`.
  2. In `_het_mean_scale_for_rx` (`convert.jl:964-967`), `scale *= sus_means[src]` is applied to **every** outgoing reaction from `src`, including non-infection exits like mortality `μ, S --> ∅` or vaccination `v, S --> R`, even though Sellke's `[susceptibility = ...]` only scales infection groups (`individual.jl:567`).
- **Concrete Fix:**
  1. In `_extract_donor_factor`, verify `!_depends_on_var(args[j], donor_sym)` for every `j != hit_idx` in `op === (*)` (unless `args[j]` is an explicit inverse total-population denominator `1 / N_tot`).
  2. In `_het_mean_scale_for_rx`, apply `sus_means[src]` only to reactions belonging to an infection group (using the same role/species-dependency check as `_build_driven_exit_groups`).

---

### M6. `stratify` Silently Ignores `mixing` Matrix on `only_use_rate = true` Bimolecular Reactions (`β * S * I, S + I => 2I`)
- **Location:** `src/stratify.jl:265-298, 368-380`
- **Mechanism & Witness:**
  If a user writes a bimolecular reaction using Catalyst's non-mass-action arrow `=>` (`only_use_rate = true`, e.g., `β * S * I, S + I => 2I`), `is_bimol_cat` (`265`) is `false` (requires `!rx.only_use_rate`), and `is_rate_donor` (`281`) is `false` (requires `length(rx.substrates) == 1`). It silently falls through to the `else` branch (`368`), replicating the reaction purely *within* each stratum and **completely ignoring `mixing`** (zero cross-stratum transmission)!
- **Concrete Fix:**
  Detect `rx.only_use_rate` reactions whose `rate_expr` depends on another species (when `K > 1`) and either throw an explicit `ArgumentError` (matching lines `274, 294`) or expand across `(s, i)` when linear in a single donor species.

---

### M7. Unclamped `hazard_multiplier` in `SellkeJumpProcessesExt` & `SellkePDMPExt`; Silent Ignore of `jump_affect!` in `ODEProblem`
- **Locations:** `ext/SellkeJumpProcessesExt.jl:129, 131`; `ext/SellkePDMPExt.jl:120`; `src/convert.jl:1545`
- **Mechanism & Witness:**
  1. Unlike `hybrid.jl:1259-1262`, neither `SellkeJumpProcessesExt` nor `SellkePDMPExt` clamps `hm(...)` to `>= 0.0` (or validates finiteness), so `-1e-16` floating-point noise from a `@flow` multiplier produces negative jump rates.
  2. `convert.jl:1545` rejects `eff_cf.jump_affect! !== nothing` only when `low.expanded == true`; when `!low.expanded`, `ODEProblem` silently ignores `jump_affect!` without error or warning.
- **Concrete Fix:**
  Clamp `max(0.0, Float64(hm(...)))` in both extensions, and throw `ArgumentError` (or document/warn) when `eff_cf.jump_affect! !== nothing` in `ODEProblem` regardless of `low.expanded`.

---

### M8. `_prior_interval_mass_and_sample` Inverted `clamp` Bounds for Tiny Discrete Prior Intervals; Multitype `beta_interval` Truncates `Inf` to `max_beta`
- **Location:** `src/solvers/final_size.jl:730-735, 765`
- **Mechanism & Witness:**
  1. Line `765`: `clamp(cdf_lo_left + u * w, nextfloat(cdf_lo_left), prevfloat(cdf_hi_left))` has `lo > hi` whenever `cdf_hi_left == nextfloat(cdf_lo_left)` (1-ULP wide mass), causing `clamp` to return `prevfloat(cdf_hi_left) == cdf_lo_left` and potentially sample below `lo`.
  2. Lines `730-735`: In multitype `beta_interval`, if `z_obs < n_total` equals the maximum reachable infections (because a second susceptible class `S2` has `B[2, :] == 0` while `Λ_founder[1] > 0`), `z_of_c(max_beta) <= z_obs` returns `hi = max_beta` instead of `Inf` because `any(>(0.0), Λ_founder)` is `true`.
- **Concrete Fix:**
  1. Guard `lo_c = nextfloat(cdf_lo_left); hi_c = prevfloat(cdf_hi_left); q_prob = lo_c <= hi_c ? clamp(cdf_lo_left + u * w, lo_c, hi_c) : cdf_lo_left + 0.5 * w`.
  2. Check whether `z_of_c(Inf)` (or reachability of remaining uninfected classes) exceeds `z_obs` before capping `hi` at `max_beta`.

---

### M9. `MultiLayer` Unlocked `_cached_net` Data Race & Hash-Order-Dependent Donor Attribution
- **Locations:** `src/contact.jl:195`; `src/solvers/network.jl:1299, 1330-1334`; `src/solvers/discrete.jl:2891-2895`
- **Mechanism & Witness:**
  1. `MultiLayer._cached_net` is an unsynchronized `Ref{Any}(nothing)` read and written lazily by `SellkeNetwork` and `SellkeDiscrete`—a data race when shared across threads in `EnsembleProblem(..., EnsembleThreads())`.
  2. `_multilayer_to_network` (`network.jl:1299`) builds `out_nb` by iterating `Dict{Int, Float64}` (`w_maps[j]`) without sorting by neighbor index `i`. Because `in_neighbors[i_star]` inherits this order and donor attribution (`network.jl:579`, `discrete.jl:1971`) scans `in_neighbors` sequentially, donor selection order depends on `Dict` hash-table layout.
- **Concrete Fix:**
  1. Sort each `out_nb[j]` by neighbor index `i` (`sort!(collect(w_maps[j]); by = first)`).
  2. Either build the sparse local `NetworkContact` eagerly in the `MultiLayer` constructor (it's already sparse and cheap!) or protect `_cached_net` with a lock / `@atomic`.

---

## Performance, Allocations & Low Findings

### P1 (High Perf). `@infectivity` Kernels Allocate a Full Parameter `Dict` Per Evaluation After `stratify` (and Perform `Dict` Hashing Inside DOPRI5 Hot Loop)
- **Locations:** `src/stratify.jl:54`, `src/dsl.jl:1126-1131`, `src/solvers/hybrid.jl:927, 1111`
- **Mechanism:**
  `_update_kernel_u_eff!` runs 6 times per DOPRI5 step × every active infective. For `@sellke_network`, `dsl.jl:1127` looks up `p_sym[:param]` in a `Dict{Symbol, Float64}` on every evaluation. Worse, after `stratify(..., split_params = ...)`, `stratify.jl:54` wraps `kernel_fn` as `(p_sym, τ) -> kfn(_remap_param_dict(p_sym, split_map), τ)`, **allocating and copying an entire `Dict{Symbol, Float64}` on every single `(infective, ODE stage)` evaluation** (`O(N_steps * 6 * I)` Dict allocations per trajectory!).
- **Concrete Fix:**
  Change `InfectivityKernel` / `_compile_infectivity_kernels` so parameters are unpacked *once* per epoch into a typed closure/struct `(τ::Float64) -> Float64` (and `_wrap_stratum_kernel` remaps `p_sym` once at compile time, not per `τ`).

---

### P2 (Medium Perf). Unbounded `absorbing_occ` & `censored_sojourns` Memory Bloat for Structurally Terminal Compartments
- **Locations:** `src/solvers/hybrid.jl:2416, 3307-3311`; `src/solvers/discrete.jl:1123`
- **Mechanism:**
  Every individual entering a structurally terminal compartment like `R` (zero outgoing reactions in `adapted.reactions` and not a `transfer_pop` source) is appended as a 32-byte tuple into `absorbing_occ[R]`, and then copied into `EventLedger.censored_sojourns` and scanned in `loglikelihood_sellke_path` only to contribute `0.0`. For `N = 10^6`, this wastes tens of megabytes of RAM and GC time.
- **Concrete Fix:**
  Compute a `BitVector` `track_absorbing[u_idx]` that is `true` only if `u_idx` has at least one structurally outgoing reaction in `adapted.reactions` or `u_idx in transfer_srcs`; skip pushing into `absorbing_occ[u_idx]` otherwise.

---

### P3 (Medium Perf). `O(N^2)` Global Donor Attribution & `O(N · T/dt)` Per-Step Scan in `MultiLayer`
- **Locations:** `src/solvers/discrete.jl:1875, 1953, 1985`; `src/solvers/network.jl:593`
- **Mechanism:**
  In `_simulate_discrete_network_graph` with `MultiLayer` (`β_global > 0`), every time step scans all `1:N` nodes (`1875`), and every global infection scans `1:N` (`1953, 1985`) → `O(N^2)` over an epidemic. In `network.jl:593`, global donor selection scans `inf_nodes` in `O(I)` → `O(N · I)`.
- **Concrete Fix:**
  Use a `_FenwickPool` (already in `src/tree.jl`) for `O(log I)` global donor sampling in both `network.jl` and `discrete.jl`, and use a min-heap over inactive-local nodes in `discrete.jl` (mirroring `network.jl:267` and `_simulate_discrete_households:2380`).

---

### L1. Plot Recipe Fails on Symbolic Variables, `@observables`, and `@flow` Variables
- **Location:** `src/plotting.jl:12`
- **Mechanism:** `[findfirst(==(Symbol(s)), sol.species_names) for s in species]` converts symbolic `S` to `Symbol("S(t)")` (missing `:S`) and cannot plot `@observables` or `@flow` variables even though `sol[s]` supports all three.
- **Concrete Fix:** Resolve each `s` via `sol[s]` and derive label via `s isa Symbol ? string(s) : string(_species_symbol(s))`.

---

### L2. Minor Validation & Dead-Field Hygiene
- `src/experimental.jl:39, 120`: `LowRankMixing` and `DSASpec` do not check `isfinite` (`Inf` passes `>= 0` / `> 0` and produces `NaN` in RK4/pressure).
- `src/solvers/order_stat.jl:19`: `SellkeOrderStat.rebase_interval` is stored on the struct but never used anywhere (and `u_eff` is never rebased for `has_het_inf`).
- `src/dsl.jl:1132` / `src/solvers/hybrid.jl:925`: `@infectivity UnknownSpecies(τ) = ...` is silently ignored instead of throwing `ArgumentError`, and duplicate `@infectivity I(τ)` silently overwrites.

---

### L3. Boundary Edge Cases in `_logccdf_ad(Dirac(0.0), 0.0)` and `to_newick(..., t_end)`
- `src/diagnostics.jl:482-484, 530`: `_logccdf_ad` returns `0.0` for `x <= 0.0` before dispatching `Dirac`, so `_logccdf_ad(Dirac(0.0), 0.0)` returns `0.0` instead of `-Inf`.
- `src/tree.jl:268, 301-303`: If a caller passes `t_end < maximum(tree.infection_time)`, negative branch lengths are silently clamped to `0.0`; validate `t_end >= max_inf_t` (or warn).

---

## Subsystems Verified Clean (No Bugs Found)
- **Philox4x64 & `uniform53` (`src/noise.jl`):** Strict open-interval `(0, 1)` midpoint grid, zero-allocation 10-round Philox4x64, clean `pack_entity_id` bounds checking.
- **`_FenwickPool` (`src/tree.jl`):** Free-slot recycling invariant (`isempty(free_slots) => occupied == 1:length(node_to_slot)`), power-of-2 growth, and zero-weight cancellation rebuild are mathematically sound.
- **Competing-risk loser reconstruction in continuous-time `_carry_event_heap` (`src/solvers/hybrid.jl:2725-2846`):** Mixture of kept winner and conditionally resampled losers `τ_k | τ_k > τ_old` preserves the exact marginal survival distribution `τ_k | τ_k > a`.
- **Observation models & AD log-PMFs (`src/observations.jl`):** `_logpmf_binomial`, `_logpmf_poisson`, `_logpmf_negbin_mean_disp`, and `DelayedReporting` simplex normalization handle boundary values (`y = 0`, `y = n`, `p ∈ {0, 1}`) and `ForwardDiff.Dual` cleanly.
- **`InterventionProgram` PCM conflict checking & `epochize` (`src/interventions.jl`)** and **`SellkeGraphsExt`, `SellkeQuadGKExt`, `SellkePhylodynamicsExt`**: Clean and sound.

---

## Prioritized Summary Table

| ID | Severity | File:Line(s) | Summary |
|---|---|---|---|
| **C1** | **Critical** | `individual.jl:466`, `classify.jl:126`, `convert.jl:1893`, `network.jl:103`, `discrete.jl:133`, `final_size.jl:93` | AB-BA deadlock (`c.lock` -> `_SYMBOLICS_LOCK` vs `_SYMBOLICS_LOCK` -> `c.lock`) & unguarded `Symbolics.*` |
| **C2** | **Critical** | `individual.jl:452-455, 1513, 1651`, `hybrid.jl:3042, 3228, 3307`, `discrete.jl:817, 1352, 1556`, `order_stat.jl:462` | Zero-pruned Pass-1 driven species promoted to `level1.autonomous` has `is_auto == false` -> individuals permanently frozen |
| **C3** | **Critical** | `hybrid.jl:2699-2700, 2711, 2719-2720, 2759-2760, 2852-2853` | `_carry_event_heap` rescales quantized `SellkeDiscrete` dwells, creating exact 0-probability step gaps |
| **C4** | **Critical** | `diagnostics.jl:399, 416, 421` | `_gamma_logq_ad` hard 400-iteration cap silently returns garbage `logccdf`/AD gradients for shape `a >= 300–400` |
| **H1** | **High** | `hybrid.jl:841, 2561, 2580, 3233`, `discrete.jl:619, 1561` | Philox4x64 RNG counter collisions on reactivation, autonomous `transfer_pop`, and `salt + iv_seq` carry draws |
| **H2** | **High** | `distributions.jl:1177-1179` | `:markov` short-circuit drops `InitialHistory`/`:equilibrium`/`GrowthAge` ages for `@infectivity` kernels |
| **H3** | **High** | `discrete.jl:1433, 1723-1732, 1804, 2472`, `network.jl:1288` | `hazard_mode = :probability` broken for non-`:fresh` IC, heterogeneous `[infectivity]`, and overlapping `MultiLayer` |
| **H4** | **High** | `rtc.jl:348-360` | `SellkeRTC` silently ignores `[susceptibility]` / `[infectivity]` heterogeneity |
| **H5** | **High** | `convert.jl:1175, 1548, 1997` | `ODEProblem` crashes on `@flow` + Erlang + `:equilibrium`; `approximate = :erlang` on `@branch` deletes/misassigns `u0 > 0` |
| **H6** | **High** | `individual.jl:1652-1659` | `SellkeIndividual` omits `absorbing_occ` from `censored_sojourns`, diverging from `SellkeHybrid` in `loglikelihood_sellke_path` |
| **H7** | **High** | `diagnostics.jl:290, 334, 948-957, 1042` | `loglikelihood_sellke_path` drops zero-pruned same-stoich reactions from `grouped_map`; `loglikelihood_jump_path` returns `0.0` on `saveat` |
| **H8** | **High** | `ext/SellkeReproductiveNumbersExt.jl:18-59` | Computes wrong `R_0` on `@flow` (dummy rate `1.0`), `with_sellke`, and non-exp `CompetingRisks` |
| **H9** | **High** | `dsl.jl:1208`, `classify.jl:796, 822-835, 1054-1065`, `final_size.jl:190-214` | Zero-weight `@branch` -> `NaN`; L1.7 misses infinite-mean `PassageSpec`; shedding misses `W1->W2` & `W` infectivity |
| **H10** | **High** | `hybrid.jl:2886, 3219`, `discrete.jl:1545`, `individual.jl:221-230` | Epoch report drops `allow_shed_species`; stale `pools.sus_dist`; pure `@flow` infection ignores `[susceptibility]` |
| **H11** | **High** | `distributions.jl:798-802` | `carry_conditional_residual` skips carrying discrete distributions at their upper support atom |
| **M1** | **Medium** | `ext/SellkeOrdinaryDiffEqExt.jl:9, 20`, `hybrid.jl:1310, 1391, 1448` | `MethodError` with autodiff/stiff ODE solvers (e.g., `Rodas5P()`) due to `Vector{Float64}` RHS typing |
| **M2** | **Medium** | `hybrid.jl:1873-1895, 2438-2454` | `_step_thinning!` can prematurely terminate simulation on 1-ULP rounding (`:limit` fallback) |
| **M3** | **Medium** | `distributions.jl:1178-1179, 1282` | Exported `sample_initial_autonomous_hop` returns `0::Int` instead of `nothing` for sink exits |
| **M4** | **Medium** | `distributions.jl:900-915` | Precision loss in `sample_conditional_residual` for `-36 < target_lc < -15` when `invlogccdf` fails |
| **M5** | **Medium** | `individual.jl:299-325`, `convert.jl:964-967` | `_extract_donor_factor` misses nonlinear donor in other factors; `_het_mean_scale_for_rx` scales non-infection exits |
| **M6** | **Medium** | `stratify.jl:265-298, 368-380` | `stratify` silently ignores `mixing` on `only_use_rate = true` bimolecular reactions (`=>`) |
| **M7** | **Medium** | `ext/SellkeJumpProcessesExt.jl:129`, `ext/SellkePDMPExt.jl:120`, `convert.jl:1545` | Unclamped `hazard_multiplier` in extensions; `ODEProblem` silently ignores `jump_affect!` when `!low.expanded` |
| **M8** | **Medium** | `final_size.jl:730-735, 765` | Inverted `clamp` bounds on 1-ULP discrete prior intervals; multitype `beta_interval` caps `Inf` at `max_beta` |
| **M9** | **Medium** | `contact.jl:195`, `network.jl:1299, 1330`, `discrete.jl:2891` | Unlocked `MultiLayer._cached_net` data race & hash-order-dependent `Dict` edge iteration |
| **P1** | **Enhancement** | `stratify.jl:54`, `dsl.jl:1126-1131`, `hybrid.jl:927` | Per-ODE-stage `Dict` allocations (after `stratify`) & `Dict` lookups in `@infectivity` hot loop |
| **P2** | **Enhancement** | `hybrid.jl:2416, 3307`, `discrete.jl:1123` | Unbounded `absorbing_occ` / `censored_sojourns` memory growth for structurally terminal sinks (`R`) |
| **P3** | **Enhancement** | `discrete.jl:1875, 1953, 1985`, `network.jl:593` | `O(N^2)` global donor scan & `O(N·T/dt)` step scan in `MultiLayer` |
| **L1–L3** | **Low** | `plotting.jl:12`, `experimental.jl:39, 120`, `order_stat.jl:19`, `diagnostics.jl:482`, `tree.jl:268` | Plot recipe symbolic/observable support; `isfinite` guards; unused `rebase_interval`; `Dirac(0)` `logccdf`; `to_newick` `t_end` |

---

## Verdict

**Not yet ready for a tagged v0.1 release — requires a targeted v4 hardening pass.**
The v3 hardening dramatically strengthened `SellkeHybrid`, `SellkeDiscrete`, `MultiLayer`, and `loglikelihood_sellke_path`, and the core Philox4x64, Fenwick tree, observation-model, and continuous-time competing-risk carry math are genuinely strong. However, **four Critical issues** (a real multithreaded AB-BA deadlock in cache locking **C1**, silently frozen individuals on Pass-2 zero-pruned autonomous promotion **C2**, broken quantized dwell rescaling in `SellkeDiscrete` **C3**, and silent Lentz CF truncation for large Gamma shapes **C4**) plus **eleven High issues** (Philox counter collisions on reactivation/transfer/carry, `:markov` age drop on `@infectivity`, `hazard_mode = :probability` edge cases, `SellkeRTC` ignoring heterogeneity, and converter/NGM/likelihood gaps) should be fixed before tagging. Almost all fixes are localized, low-risk, and straightforward to lock down with regression tests.
