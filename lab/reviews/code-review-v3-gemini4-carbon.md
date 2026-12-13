# Deep Critical Code, Mathematical, Statistical, API & Performance Review of `Sellke.jl` (`HEAD 31951d8`)

This review is based on a complete, read-only inspection of all files in `src/`, `ext/`, and `Project.toml` (plus spot-checks of `test/` and `vignettes/`) at commit `31951d862087cebc30ce7021559ace0cf8eb36e3`. Overall, the package architecture—two-pass symbolic classification, Philox4x64 keyed quantile noise tape, multi-engine parity, and Wave 2 hardening—is impressively engineered. However, several genuine **Critical** and **High** correctness bugs remain, mostly at cross-feature boundaries (`carry_autonomous = true`, zero-to-nonzero interventions, `@branch`, `@flow` + Erlang lowering, `loglikelihood_sellke_path` AD, and `MultiLayer`).

---

## 1. Correctness, Mathematical & Statistical Soundness

### 1.1 Multi-Exit `carry_autonomous = true` & Mid-Flight Interventions

1. **[Critical] Nonexistent struct fields crash `_find_rx_dist_at` and `_carry_event_heap` on `~ Dist(t)` + `carry_autonomous = true`**
   - **Location:** `src/solvers/hybrid.jl:2311, 2320, 2329, 2394, 2399, 2404` (vs. `src/distributions.jl:609-614`)
   - **Issue:** `CompiledAutonomousExit` defines fields `dist_fns`, `dist_time_dep`, `ext_dist_fns`, `ext_time_dep` (`src/distributions.jl:610-613`). It has **no** fields named `rx_time_dep`, `branch_time_dep`, or `branch_dist_fns`. Any model with enabling-time-dependent `~ Dist(t)` (`has_time_dep == true`) and an intervention with `carry_autonomous = true` throws `ErrorException: type CompiledAutonomousExit has no field rx_time_dep` (or `branch_time_dep`).
   - **Fix:** Replace `rx_time_dep` with `dist_time_dep` across `hybrid.jl:2311, 2394, 2399, 2404`, and remove references to nonexistent `branch_time_dep`/`branch_dist_fns` at `hybrid.jl:2320, 2329` (or add time-dependent support to `BranchSpec` and `CompiledAutonomousExit`).

2. **[Critical] Wrong `draw_dwell` call signature (`MethodError`) when enabling a new competing exit under `carry_autonomous = true`**
   - **Location:** `src/solvers/hybrid.jl:2418, 2466` (vs. `src/noise.jl:144-170`)
   - **Issue:** Both lines call `draw_dwell(noise, LANE_CARRY, d_new_k, ev.entity_id, ..., iv_seq)` with **6 arguments** (putting `LANE_CARRY::UInt64` in argument 2). `draw_dwell` only accepts **5 arguments** `(noise, d, entity_id, sub_id, step)` and hardcodes `LANE_DWELL`; the 6-argument lane-parameterized function is `draw_from_dist`. Enabling a previously zero competing exit (in `:competing` or `:composite`) at a `carry_autonomous = true` intervention crashes with `MethodError`.
   - **Fix:** Change `draw_dwell(noise, LANE_CARRY, ...)` to `draw_from_dist(noise, LANE_CARRY, ...)` at `hybrid.jl:2418` and `2466`.

3. **[High] `_carry_event_heap` drops occupants or misses competitors across policy transitions and `:composite` external-winner exits**
   - **Location:** `src/solvers/hybrid.jl:2371-2504`
   - **Issue:**
     - **Policy transitions (`:branching <-> :composite`, `:competing -> :markov`)** fall through to the `else` branch (`hybrid.jl:2484-2504`). If a `:composite` external exit is turned off (`:composite -> :branching`), or a non-exponential competing exit is disabled leaving a Markov exit (`:competing -> :markov`), occupants whose winning `ev.rx_idx` was the disabled exit hit `d_new === nothing; continue` (`hybrid.jl:2488-2490`) and are **permanently dropped from `event_heap`** (trapped in the compartment forever). Conversely, `:branching -> :composite` (turning on an external exit from `0 -> >0`) never schedules the newly enabled external clock for in-flight occupants.
     - **`:composite -> :composite` (`hybrid.jl:2436-2483`)** only loops over `new_sp.ext_rx_idxs`. If an occupant's scheduled winner was an external exit `ext1`, and `ext1` is either disabled or slowed down, the losing internal `@branch` clock (which survived past `τ_old`) is **never conditionally resampled/carried**, so the occupant can never beat the slowed/disabled external clock via `@branch`.
     - **`:markov -> :markov` (`hybrid.jl:2376-2380`)** unconditionally redraws `chosen_k` even when `old_sp` and `new_sp` are identical (e.g., an intervention with `carry_autonomous = true` changed a different compartment's parameter), spuriously flipping pending destinations.
   - **Fix:** Unify `:competing`/`:markov`/`:composite`/`:branching` transitions in `_carry_event_heap` (short-circuiting when `old_sp` and `new_sp` have identical distributions/rates), and for `:composite` with an external winner, conditionally sample the surviving internal branch `k_int | D_{k_int} > τ_old` with posterior weights `p_k * S_k(τ_old)` and carry it to `new_sp`.

4. **[High] `SellkeDiscrete(hazard_mode = :probability)` with `carry_autonomous = true` rescales by raw `p` instead of `-log(1 - p)`**
   - **Location:** `src/solvers/discrete.jl:1343-1346` calling `src/solvers/hybrid.jl:2371-2386`
   - **Issue:** Under `hazard_mode = :probability`, `spec.rates[j]` stores per-step probabilities `p_j ∈ [0, 1]`, not continuous rates `λ_j = -log1p(-p_j)`. `_carry_event_heap` rescales remaining time by `old_sp.total_rate / new_sp.total_rate` (`∑ p_old / ∑ p_new`) and samples destinations proportionally to `new_sp.rates` (`p_j`), violating the discrete geometric survival law `S(n) = ∏(1 - p_j)^n` (and failing to force immediate next-step exit when `p_new == 1.0`).
   - **Fix:** Pass `hazard_mode` into `_carry_event_heap` and map each `p_j` through `reed_frost_rate(p_j) = -log1p(-p_j)` (with `p_j == 1.0` dominating and scheduling `t_iv + dt`).

5. **[Medium] `carry_conditional_residual` keeps `τ_old` instead of forcing immediate exit when `elapsed_age` exceeds finite upper support of `d_new`**
   - **Location:** `src/distributions.jl:801-804`
   - **Issue:** When `d_new` has finite upper support `< a` (e.g. `Uniform(0, 3)` at age `a = 5.0`), `logccdf(d_new, a) == -Inf`, triggering `if !isfinite(lc_new_a) return max(a, τ_old) end`. This preserves `τ_old` (e.g. `10.0`) instead of returning `a` (immediate exit), contradicting both `S_new(a) = 0` and the `Dirac` branch (`distributions.jl:770-772`, which returns `max(a, d_new.value) == a`).
   - **Fix:** When `!isfinite(lc_new_a)` and `a >= Distributions.maximum(d_new)`, return `a`.

---

### 1.2 Zero-to-Nonzero Interventions & Pass-1 vs. Pass-2 Classification

6. **[Critical] Multi-group zero-to-nonzero driven parameter intervention silently drops the initially-zero driven compartment**
   - **Location:** `src/classify.jl:712-735` (specifically `:725`), `src/solvers/individual.jl:123-125`, `src/solvers/hybrid.jl:2606`, `src/solvers/discrete.jl:531`
   - **Issue:** Suppose a 2-group model has `β1 * I / N, S1 --> I` (`β1 = 0.5`) and `β2 * I / N, S2 --> I` (`β2 = 0.0`), with an intervention activating `β2 = 2.0` at `t = 2.0`. In `classify_params(...; keep_params = Set([:β2]))`:
     1. `rx(S2 --> I)` is kept in `active`, **but** `sub_hs[r] = Symbolics.substitute(β2 * I / N, Dict(β2 => 0.0))` evaluates to `0` (`classify.jl:679`).
     2. At `classify.jl:725`, `_depends_on_any_species(sub_hs[r], sps)` returns `false` on `0`, misclassifying `S2` into `active_auto` instead of `active_driven`.
     3. Because `S1` is still in `active_driven` (`nD == 1`), L1.1–L1.7 succeed and `active_report.level` becomes `:final_size` with `level1.classes = [S1]` (omitting `S2`).
     4. `_build_driven_exit_groups` (`individual.jl:123-125`) overwrites `active_driven` with `report.level1.classes = [S1]`.
     5. `S2` receives no exit group and no Sellke pool; when `β2` turns on at `t = 2.0`, **zero `S2` individuals are ever infected**.
   - **Fix:** For reactions retained via `is_kept` (`keep_params`), check species dependence on the unsubstituted `sc.per_capita_hazards[r]` (not `sub_hs[r]`) at `classify.jl:725`, and disqualify `:final_size` whenever `keep_params` keeps a zero-rate reaction.

7. **[High] `compile_autonomous_exits` crashes on `:composite` (`@branch` + external exit) when the external exit starts at `0.0` under `keep_params`**
   - **Location:** `src/distributions.jl:1568-1575`
   - **Issue:** When a compartment has `@branch` plus an external competing exit `μ, I --> D` initially at `μ = 0.0` (protected by `keep_params` because an intervention activates `μ > 0` later), `r_idx` is in `ext_rxs`, `h_val` evaluates to `0.0`, and `distributions.jl:1569` throws `ArgumentError("Cannot evaluate external competing exit rate...")` because it requires `h_val > 0.0` instead of `h_val >= 0.0` and skipping zero rates (compare `distributions.jl:1672-1674`). Furthermore, if all external exits are `0.0`, it must degrade cleanly to `:branching` (otherwise empty `ext_dists` crashes `_sample_initial_autonomous_hop_with_age` at `distributions.jl:1210`).
   - **Fix:** Accept `h_val >= 0.0`, skip `h_val == 0.0`, and return `:branching` if no external exits remain with positive rate.

8. **[High] `compile_autonomous_exits` iterates `sc.autonomous` (Pass 1) instead of active Pass-2 autonomous compartments**
   - **Location:** `src/distributions.jl:1467` (impacting `src/solvers/final_size.jl:289`, `src/solvers/individual.jl:1463-1466`, `src/solvers/order_stat.jl:472-475`)
   - **Issue:** If species `S2` is driven in Pass 1 (`β2 * I, S2 --> I` and `α, S2 --> R`) but `β2 = 0.0` prunes the infection reaction in Pass 2 (without `keep_params`), `classify_params` moves `S2` to `level1.autonomous`. However, `compile_autonomous_exits` only loops `for u_idx in sc.autonomous`, leaving `auto_exits[S2] === nothing`. `SellkeFinalSize`, `SellkeIndividual`, and `SellkeOrderStat` then silently treat `S2` as `:absorbing`, dropping its active `α, S2 --> R` exit.
   - **Fix:** Store Pass-2 `active_driven`/`active_autonomous` on `CompilationReport` (or derive from `report.level1.autonomous` / active reactions) and compile exits for all active autonomous compartments.

9. **[High] Newly activated autonomous compartments (`absorbing -> active`) and `StatePulse` transfers from absorbing compartments corrupt `u_eff`, `@infectivity` pools, and `TransmissionTree`**
   - **Location:** `src/solvers/hybrid.jl:697-711, 2856-2872`; `src/solvers/discrete.jl:685-709, 1347-1363`
   - **Issue:**
     - When an autonomous compartment transitions from `:absorbing` (rate `0`) to active (`> 0`) at an intervention, both `hybrid.jl:2862-2870` and `discrete.jl:1353-1361` mint brand-new `eid = pack_entity_id(35000, ...)` and hardcode `infectivity = 1.0`. Under `[infectivity = Dist]`, exit subtraction (`u_eff[src] -= 1.0`) drifts from the occupants' true `ι_i`. Under `@infectivity` kernels or `save_transmission_tree = true`, the newly minted `eid` does not match the occupants' original `eid`s stored in `active_inf_pool` / `active_inf_map` / `tree.node_of_eid`, leaving **permanent zombie infectors/donors** in those pools even after `u[src]` drops to `0`.
     - Similarly, if `transfer_pop` removes individuals from an `:absorbing` autonomous compartment (`hybrid.jl:699`, `discrete.jl:687`), `_remove_auto_events_random!` finds no events in `event_heap`, so `u_eff[src]`, `active_inf_pool`, and `tree.fenwick_pools[src]` are never decremented.
   - **Fix:** Maintain a lightweight per-compartment active-occupant list `(eid, ι)` for autonomous compartments that are absorbing (or whenever `has_het_inf || has_kernels || track_tree` and interventions exist), so activation and `StatePulse` transfers reuse/remove the actual occupant `eid`s and `ι`s.

---

### 1.3 `TransmissionTree`, `@branch`, `@infectivity`, and `@flow` Interactions

10. **[High] `_compute_infectious_subsystem` and `_compute_network_inf_subsystem` ignore `branch_rx_idxs` and `ext_rx_idxs`, breaking `TransmissionTree` under `@branch` / `:composite`**
    - **Location:** `src/solvers/individual.jl:714-724`, `src/solvers/network.jl:169-179`
    - **Issue:** Both functions build the reverse adjacency graph of autonomous compartments by iterating only `for r_idx in spec.rx_idxs`. For `:branching` and `:composite` compartments (`@branch` or `[misc = (dwell = ...)]`), `spec.rx_idxs` is **empty** (`Int[]`); exits live in `spec.branch_rx_idxs` and `spec.ext_rx_idxs`. Consequently, any latent compartment `E` using `@branch` (e.g., `E --> I` / `E --> A`) is excluded from `in_inf_subsystem`, and **zero secondary infections `S --> E` are recorded in `TransmissionTree`** across `SellkeIndividual`, `SellkeDiscrete`, and `SellkeNetwork`.
    - **Fix:** Iterate over `spec.rx_idxs`, `spec.branch_rx_idxs`, and `spec.ext_rx_idxs` in both functions.

11. **[High] `@infectivity` kernels bypass `_eval_driven_hazards_het!`, corrupting frequency-dependent denominators (`S + I + R`) and non-infection exits**
    - **Location:** `src/solvers/hybrid.jl:1057-1066, 1086`; `src/solvers/discrete.jl:317, 357`
    - **Issue:** When `K !== Nothing` (`@infectivity I(τ) = ...`), both engines evaluate `driven_h_eval.eval!(h_buf, u_eff, t)` directly on `u_eff` instead of using `_eval_driven_hazards_het!` (which keeps true head counts `u_counts` in denominators and non-infection exits while substituting `u_eff` only for the donor factor). Thus, `β / (S + I + R), S + I --> 2I` with `@infectivity` divides by `S + u_eff[I] + R` instead of `S + I + R`, and any competing non-infection exit referencing `I` is corrupted by kernel values. The same issue affects `cflow.hazard_multiplier` at `hybrid.jl:1086`.
    - **Fix:** Include kernel species alongside `inf_dists` when constructing `het_rx_mode` in `_build_driven_plan` (`src/solvers/individual.jl:309-365`) and route `K !== Nothing` through `_eval_driven_hazards_het!`.

12. **[High] `ODEProblem`, `JumpProblem`, and `PDMPProblem` break when combining `@flow` with `expand_erlang = true`**
    - **Location:** `src/convert.jl:1480-1487`, `ext/SellkeJumpProcessesExt.jl:70-77`, `ext/SellkePDMPExt.jl:74-81`
    - **Issue:** `_resolve_problem_flow` compiles `@flow` multipliers indexed by the **original** `prob.report`'s driven group IDs `g_id`. Then `_lower_to_markov_system(...; expand_erlang = true)` creates a stripped `Catalyst.ReactionSystem` (`low.rn`) without `flow_spec` or `rx.misc` tags (`src/convert.jl:1270, 1304`). When converters build `dp = _get_cached_driven_plan(rep_low, prob.exit_grouping)`:
      - Any `@flow`-driven reaction whose Catalyst placeholder rate was `1.0` (e.g., `β * exp(-0.2 * W) * I / N, S --> I` lowered to `1.0, S --> I_1`, or a maturation reaction `r * temp, L --> A`) has no species in `low.rn`'s per-capita hazard and no `flow_tags`, so `rep_low` classifies its source as **autonomous**. `dp.groups` omits it, `rx_gid[r]` stays `0`, and `hm(xc, xd_cf, g_id, t)` is **never applied** (silently running at rate `1.0`).
      - Even when bimolecular `S + I --> 2I` remains driven, group numbering in `rep_low` can differ from `prob.report`, indexing the wrong `mult_fns[g_id]`.
    - **Fix:** Track the mapping from each emitted lowered reaction back to its originating reaction index `orig_rx_idx` in `_lower_to_markov_system`, and look up `rx_gid` in the original `prob.report`'s driven plan rather than `rep_low`.

13. **[High] `ODEProblem` / `SDEProblem` with `allow_heterogeneity = true` do not apply mean susceptibility/infectivity multipliers**
    - **Location:** `src/convert.jl:801, 840, 905, 1437-1562`
    - **Issue:** `convertible_types` explicitly states that `allow_heterogeneity = true` *"replaces multipliers by mean values"*. However, `ODEProblem` and `SDEProblem` only pass `allow_heterogeneity = true` to bypass the validation guard and never scale rates by `mean(sus_dist)` or `mean(inf_dist)`. For any non-unit-mean heterogeneity distribution (e.g., `Gamma(2, 2)` with mean `4.0`), the converted ODE/SDE is silently wrong by `mean(α) * mean(ι)` even at `t = 0`.
    - **Fix:** Either multiply each lowered infection reaction rate by `mean(sus_dist[src]) * mean(inf_dist[donor])` (validating finite positive means), or document/enforce unit-mean heterogeneity (warning/erroring if `mean != 1`).

14. **[High] `to_pdmp_problem` silently drops `jump_affect!` when `ContinuousFlow` is attached on `SellkeProblem`**
    - **Location:** `ext/SellkePDMPExt.jl:34, 129`
    - **Issue:** Line 34 resolves `eff_cf = Sellke._resolve_problem_flow(prob, continuous_flow)`, but line 129 checks `ja! = continuous_flow === nothing ? nothing : continuous_flow.jump_affect!`. Whenever `ContinuousFlow` was passed to `SellkeProblem(...; continuous_flow = cf)` and `to_pdmp_problem(prob)` is called without repeating `continuous_flow = cf`, `ja!` is `nothing` and `jump_affect!` is silently dropped.
    - **Fix:** Change `continuous_flow` to `eff_cf` at `ext/SellkePDMPExt.jl:129`.

---

### 1.4 `loglikelihood_sellke_path` & Diagnostics

15. **[High] `_gamma_logq_ad` produces silently wrong AD derivatives at every positive integer Gamma shape `k = 1, 2, 3, ...` when `z >= k + 1`**
    - **Location:** `src/diagnostics.jl:393-416` (specifically `:413`)
    - **Issue:** In the Modified Lentz continued fraction for `Q(a, z)`, `an = -i * (i - a)`. When `a = Dual(k, 1.0)` for integer `k >= 1` (e.g., Erlang-1/2/3), at iteration `i = k` we get `an = Dual(0.0, k)`, so `del = d * c` has **primal `1.0`** and **nonzero partial**. Because `ForwardDiff.Dual` comparisons inspect only the primal (`abs(del - one(T)) <= 1e-15` evaluates `0.0 <= 1e-15 == true`), the loop terminates immediately at `i = k`, discarding all `i = k+1, k+2, ...` continued-fraction terms that contribute to `∂Q(a, z)/∂a`!
    - **Fix:** Check convergence on both primal and derivative components (or avoid breaking when `i <= ceil(Int, _primal_f64(aa)) + 1` and/or check `del == one(T)` / extract partials, or use a fixed-tolerance convergence check that inspects `abs(value)` and `abs(partials)`).

16. **[High] `loglikelihood_sellke_path` edge cases: simulation-time pruned autonomous exits, `Erlang` AD failure, zero `@branch` weights (`NaN`), negative rates, and extreme `LogNormal` tails**
    - **Location:** `src/diagnostics.jl:422-498, 602-604, 653, 875-882, 914, 982`
    - **Issue:**
      - **Pruned autonomous exits (`diagnostics.jl:875-882, 982`):** `loglikelihood_sellke_path` iterates only `base_spec.rx_idxs` from `sol.report` (compiled at simulation-time parameters). If an autonomous exit (e.g., `μ, I --> ∅` or `ω, R --> S`) had rate `0.0` during simulation (so it was pruned from `base_spec` or made `:absorbing`), evaluating `loglikelihood_sellke_path(sol, [:μ => 0.2])` silently omits its survival term `-μ * τ` (giving zero gradient w.r.t. `μ`).
      - **`Erlang` AD (`diagnostics.jl:433, 468`):** `Distributions.Erlang` is not a subtype of `Gamma`, so `_logpdf_ad`/`_logccdf_ad` hit the generic `Distributions.logccdf` fallback, which throws `MethodError` on `ForwardDiff.Dual` via Rmath/StatsFuns.
      - **Zero `@branch` weights (`diagnostics.jl:653`):** `b_probs = b_w ./ sum(b_w)` produces `NaN` if `pmap` sets all branch weights to `0` (unlike `[misc]` at line 663 which guards `!(tot_r > 0)`), and `log(Dual(0.0, 1.0))` at lines 714/724 yields `Dual(-Inf, Inf)`.
      - **Negative rates in `pmap` (`diagnostics.jl:602-604, 914`):** `_exp_or_zero(r_val)` maps `r_val < 0` to `nothing` (treated as zero hazard, `logccdf = 0`), and line 914 skips `rv <= 0`. An unconstrained optimizer probing negative rates gets finite likelihoods instead of `-Inf` / `DomainError`.
      - **Extreme `LogNormal` upper tail AD (`diagnostics.jl:482-489`):** If `SpecialFunctions.logerfc(::Dual)` falls back via `MethodError` to `log(0.5 * erfc(z))`, values with `z > 27` underflow `erfc(z)` to `0.0`, producing `-Inf`/`NaN` derivatives.
    - **Fix:** Build autonomous exit lists from `sc` (all structurally outgoing reactions of `u`, not just simulation-time `active_reactions`) or reject `pmap` activating pruned autonomous exits; add `d isa Erlang` branches alongside `Gamma`; guard `sum(b_w) <= 0` and `r_val < 0 -> return T(-Inf)`; implement an asymptotic `logerfc` expansion for `z > 20` on generic `Real`/`Dual`.

---

### 1.5 Structured Contact Models (`MultiLayer`, `Households`, `SellkeNetwork`, `SellkeDiscrete`)

17. **[High] `MultiLayer` double-scales transmission rates by `κ_c` (`β/N`), disagreeing with `Households` and its own docstring**
    - **Location:** `src/solvers/network.jl:335, 338, 1276, 1284` vs. `src/solvers/network.jl:830-834, 1043, 1064` and `src/contact.jl:184-189`
    - **Issue:** For `Households(sizes; β_global, β_local)`, both `SellkeNetwork` (`network.jl:830-834`) and `SellkeDiscrete` (`discrete.jl:2014-2018`) normalize `rel_κ_vec[c] = κ_c / max_κ` so the effective hazard is directly `β_global / N + β_local / size_h` (matching the docstring). For `MultiLayer(N, layers; β_global)`, however, `_multilayer_to_network` stores `layer.β / denom` as edge weight and `_simulate_network_graph` multiplies **again** by unnormalized `κ_c` (which for `β / N, S + I --> 2I` is `β / N`). Thus, an identical 1-layer household model expressed as `MultiLayer` has hazard `(β / N) * (β_global / N + β_local / size_h)`—dividing by `N` twice and disagreeing with `Households` by a factor of `β / N`.
    - **Fix:** Normalize `κ_vec` by `max_κ` for `MultiLayer` (matching `Households` and `src/contact.jl:188`), or clearly separate dimensionless contact weights from model rate `β` with explicit documentation and consistent behavior across `Households` and `MultiLayer`.

18. **[High] `SellkeDiscrete` with `MultiLayer` expands `β_global > 0` into an `O(N^2)` complete graph**
    - **Location:** `src/solvers/discrete.jl:2566-2573`
    - **Issue:** While `SellkeNetwork` properly lowers `MultiLayer` with `include_global = false` and handles `β_global` in `O(N)` (`src/solvers/network.jl:1321-1326`), `SellkeDiscrete` calls `_multilayer_to_network(c; include_global = true)`, materializing `N*(N-1)` edges (`O(N^2)` time and memory). At `N = 10_000`, this allocates `10^8` edges and OOMs.
    - **Fix:** Add the same `O(N)` `β_global` accumulator (`A_glob`, `I_glob_tot`) to `_simulate_discrete_network_graph` and call `_multilayer_to_network(c; include_global = false)`.

---

### 1.6 Other Mathematical, Initial-Condition, & Philox4x64 Issues

19. **[Medium] Philox4x64 counter collisions in `_carry_event_heap` and `_pop_random_active!`**
    - **Location:** `src/solvers/hybrid.jl:2379` vs. `hybrid.jl:2070` / `discrete.jl:978`; and `src/solvers/hybrid.jl:717` vs. `hybrid.jl:2039`
    - **Issue:**
      - At the first intervention (`iv_seq == 1`), `_carry_event_heap` calls `draw_categorical(noise, new_sp.rates, ev.entity_id, 1, 1)`, which consumes `(LANE_BRANCH, eid, 1, 1)`—the **exact same counter** already used by driven multi-outcome routing (`draw_categorical(noise, outcome_w, eid, 1, 1)` at `hybrid.jl:2070` / `discrete.jl:978`).
      - `_pop_random_active!` (`individual.jl:561`) uses `(LANE_DONOR, pool.class_idx, 0, draw_seq)`. In `hybrid.jl`, both `StatePulse` transfers (`hybrid.jl:717`, `draw_seq = st.entry_agent_seq`) and `CHVInversion` competing exits on thresholded pools (`hybrid.jl:2039`, `draw_seq = st.n_events + 1`) share `(LANE_DONOR, pool.class_idx, 0, ...)`, colliding whenever `st.entry_agent_seq == st.n_events + 1`.
    - **Fix:** Use a distinct `sub_id` offset (e.g. `10_000 + iv_seq` or `LANE_CARRY`) in `_carry_event_heap`, and add a `sub_id` parameter to `_pop_random_active!` (e.g. `sub_id = 1` for `StatePulse` vs. `sub_id = 2` for CHV random removal).

20. **[Medium] `_sample_given_age` ignores `t0` for `~ Dist(t)` under non-`:fresh` initial conditions; `order_stat` & structured `discrete` drop `t0` even for `:fresh`/non-`:fresh`**
    - **Location:** `src/distributions.jl:1100-1151, 1161-1258`; `src/solvers/order_stat.jl:485-487`; `src/solvers/discrete.jl:1568, 2142`
    - **Issue:**
      - In `distributions.jl:1100-1151`, `_sample_given_age` reads `spec.dists[k]` and `spec.ext_dists[e]` (which `compile_autonomous_exits` evaluated at `t = 0.0`) regardless of `t0` or `t0 - age` when `spec.has_time_dep == true`. Thus `InitialHistory` / `:equilibrium` / `GrowthAge` / `AgeDensity` with `~ Dist(t)` at `t0 != 0` evaluate the wrong distribution.
      - `order_stat.jl:485-487` and `discrete.jl:1568, 2142` omit the trailing `t0` argument when calling `sample_initial_autonomous_hop(...)`.
    - **Fix:** Pass `t0` to `_sample_given_age` (evaluating `dist_fns` at `t0` or `t0 - age` consistently with `loglikelihood_sellke_path` and documenting the convention) and pass `t0` in `order_stat.jl:486` and `discrete.jl:1568, 2142`.

21. **[Medium] Shedding extension (`allow_shed_species = true`) ignores non-exponential clearance on shed species and disagrees with trajectory engines under `[infectivity]`**
    - **Location:** `src/classify.jl:769-791`, `src/solvers/final_size.jl:190-214`, `src/solvers/individual.jl:921-924`
    - **Issue:**
      - `classify_params` approves `allow_shed_species = true` without checking whether the shed species `V --> ∅` carries a non-exponential `PassageSpec`; `final_size.jl:200` then hardcodes `Gamma(k_quanta, 1 / δ)` (assuming exponential clearance).
      - `final_size.jl:196` scales shedding rate by the shedder's infectivity multiplier `ι` (`λ_shed = ρ * ι * τ`), whereas `SellkeIndividual`, `SellkeOrderStat`, `SellkeHybrid`, and `SellkeDiscrete` evaluate all `:entry` reactions (`∅ --> V`) on raw head counts `u_counts` (`individual.jl:923`). On a model with both shedding and `[infectivity = Dist]`, `SellkeFinalSize` and `SellkeIndividual` simulate different laws.
    - **Fix:** Reject non-exponential `PassageSpec` on shed species in `classify.jl:769-791`, and either disallow `[infectivity]` on shedders under `allow_shed_species = true` or align entry-reaction weighting for proved shedders.

22. **[Medium] `SellkeOrdinaryDiffEqExt` `ContinuousCallback` misses immediate zero-budget hits (`stop_cond(y0, t0) >= 0.0`)**
    - **Location:** `ext/SellkeOrdinaryDiffEqExt.jl:15-31`
    - **Issue:** Built-in DOPRI5 (`hybrid.jl:424-425`) immediately returns `:hit` at `t0` when `stop_cond(y0, t0) == 0.0` (e.g., `Dirac(0)` threshold or zero remaining budget). `SciMLBase.ContinuousCallback` only fires on a sign crossing after `t0`; if `stop_cond(y0, t0) >= 0.0`, it never triggers and integrates all the way to `t1`.
    - **Fix:** Add `if stop_cond !== nothing && stop_cond(y0, t0) >= 0.0; return (t = t0, y = copy(y0), hit = true, status = :hit); end` before solving the ODE.

23. **[Medium] `exit_grouping = :combined` + `[susceptibility]` validation guard bypassed when a thresholded or `@flow` infection group coexists**
    - **Location:** `src/solvers/individual.jl:1428-1435`
    - **Issue:** Line 1431 checks `!any(gid -> groups[gid].is_infection_group, groups_by_class[c_idx])`. If `S` has `[susceptibility = Dist]`, a regular infection + vaccination merged into a `:combined` group (`is_infection_group == false`), AND a separate thresholded/`@flow` infection group (`is_infection_group == true`), `any(...)` is `true`—bypassing the guard and silently dropping susceptibility scaling `α_i` on the combined group.
    - **Fix:** Reject `exit_grouping === :combined` whenever `sus_dists[d_sp] !== nothing` and any group for `d_sp` merges infection and non-infection reactions (`!grp.is_infection_group && any(r in inf_rxs)`).

24. **[Medium] `PoissonReporting` and `NegativeBinomialReporting` accept `Inf` parameters (`ϕ = Inf` produces `NaN`)**
    - **Location:** `src/observations.jl:41-45, 59-64`
    - **Issue:** Constructors check `ρ >= 0`, `ϕ > 0`, `background >= 0` without `isfinite`. `NegativeBinomialReporting(0.5, Inf)` passes construction and computes `log(Inf) - log(Inf + μ) == NaN` in `_logpmf_negbin_mean_disp` (`observations.jl:348`).
    - **Fix:** Add `isfinite` checks to `ρ`, `ϕ`, and `background` in both constructors.

25. **[Medium] `_get_cached_discrete_prob_info` caches under a single key ignoring `exit_grouping`**
    - **Location:** `src/solvers/discrete.jl:129-141`
    - **Issue:** Caches `prob_info` (aligned to `plan.driven_rx_list`) under hardcoded key `:__discrete_prob__`. Solving the same `SellkeProblem` under `:role` and then `:combined` with `hazard_mode = :probability` can misalign `prob_info[k]` with `plan.driven_rx_list[k]`.
    - **Fix:** Key by `(Symbol(:__discrete_prob__), exit_grouping)` (or `Tuple(plan.driven_rx_list)`).

26. **[Low] `classify.jl` computes `classic` without inspecting `@flow` species dependencies**
    - **Location:** `src/classify.jl:449-467, 740-754`
    - **Issue:** When a `@flow`-dependent reaction rate references a driven species `S2` (so its Catalyst rate was replaced by `1.0`), `sub_hs[r]` contains no species, causing `classic` to report `true` even though a driven hazard depends on a driven species.
    - **Fix:** Include species from `flow_spec.rx_mult_species` and `flow_spec.rhs_species` when computing `external_drivers`.

27. **[Low] `SellkeNetwork` and structured `SellkeDiscrete` reject non-zero initial counter species (`[sellke_species = :counter]`)**
    - **Location:** `src/solvers/network.jl:128-130`
    - **Issue:** `sum(u0) == N` sums over all species including `sc.counter_indices`, so a model with an initial counter `C(0) > 0` fails validation.
    - **Fix:** Sum only over non-counter species (`!(i in counter_set)`).

---

## 2. API, DSL Ergonomics & Contract Consistency

1. **[High] Scalar `saveat::Real` silently misbehaves in all 6 native solvers, while `SellkeChainBinomial` fails to filter vector `saveat` to `tspan`**
   - **Location:** `src/solvers/individual.jl:1506-1512`, `hybrid.jl:2755-2761`, `discrete.jl:833-839, 1579-1585, 2220-2226`, `order_stat.jl:496-502`, `network.jl:434-440, 1013-1019`, `rtc.jl:379-385` vs. `src/convert.jl:2008-2014`
   - **Issue:** In SciML (and in `SellkeChainBinomial` at `convert.jl:2010-2011`), `saveat = 1.0` means a uniform grid `t0:1.0:t_end`. In all 6 native solvers, `Float64[Float64(x) for x in saveat]` iterates the scalar `1.0` as a 1-element iterable, silently returning a **1-point solution `[1.0]`**! Conversely, `SellkeChainBinomial` (`convert.jl:2008-2009`) does not filter `saveat::AbstractVector` to `[t0, t1]`, emitting out-of-`tspan` timestamps.
   - **Fix:** Introduce a shared `_build_save_grid(saveat, t0, t_end)` helper that expands `saveat::Real` (validating `saveat > 0` and finite `t_end` when scalar) to `collect(t0:Float64(saveat):t_end)` and filters vector `saveat` to `[t0, t_end]`, and call it in all 7 solvers.

2. **[Medium] `SellkeProblem` and `remake` do not pass `keep_params` from `interventions` into `classify_params`**
   - **Location:** `src/problem.jl:102, 112-118, 181, 211`
   - **Issue:** `prob.report` is classified without knowing about `prob.interventions` (resolved only at lines 112-118). Reactions starting at rate `0` that will be activated by `prob.interventions` are marked pruned in `prob.report`, breaking `driven_group_id(prob, ...)` and showing misleading `pruned` diagnostics in `explain(prob)`.
   - **Fix:** Resolve `eff_ivs` before `classify_params` in both `SellkeProblem` and `remake`, extract touched parameter symbols into `keep_params`, and forward `keep_params` to `classify_params` (and expose `keep_params` on `classify` at `src/classify.jl:1061`).

3. **[Medium] `param_bounds` validation skipped when `interventions` are passed on the solver algorithm instead of `SellkeProblem`**
   - **Location:** `src/problem.jl:525-530, 546-558`
   - **Issue:** `_resolve_problem_interventions` returns early at line 529 when `!isempty(alg_ivs)`, bypassing the upfront `param_bounds` validation loop at lines 546-558 (so `AnalyticInversion` or interventions at `t > t_end` never get checked, and errors fire mid-solve instead of upfront).
   - **Fix:** Run the `param_bounds` validation block on both `alg_ivs` and compiled `prob.interventions`.

4. **[Medium] `@sellke_network` AST edge cases in `@for`, `@parameters`/`@species`, `@branch`, `@interventions`, and `@infectivity`**
   - **Location:** `src/dsl.jl:571-585, 880-897, 972-973, 1075, 1082-1110, 1133-1193`
   - **Issues:**
     - **`@for` (`dsl.jl:571-585`):** `elseif` branches (`Expr(:elseif, ...)`) and nested `if` blocks inside `if` inside `@for` are passed to `_expand_for_stmts`, which only expands `@for` macros and ignores `if`/`elseif`, passing raw `if`/`elseif` AST to Catalyst and failing.
     - **`@parameters` / `@species` extra Catalyst metadata (`dsl.jl:972-973, 1075`):** When a parameter or species has both a default value and non-Sellke Catalyst metadata (e.g., `@species S(t) = 100 [susceptibility = ..., description = "sus"]`), line 1075 emits `Expr(:ref, Expr(:(=), :(S(t)), 100), ...)` (which parses as `(S(t) = 100)[...]` instead of `S(t) = 100[...]`), and lines 972-973 emit two separate top-level args `base_p, Expr(:vect, ...)` inside the coalesced `@parameters` call.
     - **`~ Dist(t)` inside `@branch` (`dsl.jl:1133-1193`):** Neither supported nor rejected; `:t` is in `_DSL_NON_PARAMS`, so `_build_param_closure` emits an unbound `t` causing `UndefVarError` at runtime.
     - **Multiple `@interventions` blocks (`dsl.jl:880-897`):** Silently overwrites `embedded_iv_expr` instead of composing or throwing an error.
     - **`@infectivity` (`dsl.jl:1082-1110`):** Does not call `_qualify_dist_calls` (inconsistent with `~ Dist` and `@flow`) and binds `declared_species` rather than `all_known_species`.
   - **Fix:** Handle `Expr(:if, ...)` and `Expr(:elseif, ...)` recursively in `_expand_for_stmts`; attach Catalyst metadata brackets to the RHS value (or wrap coalesced `@species`/`@parameters` items in a `:block` with `Expr(:(=), head, Expr(:ref, default, meta...))`); explicitly reject or support `~ Dist(t)` in `@branch`; error or compose on duplicate `@interventions`; qualify distributions in `@infectivity`.

5. **[Medium] `stratify` drops ModelingToolkitBase 1.84 defaults (`initial_conditions`)**
   - **Location:** `src/stratify.jl:519-541` (vs. `src/adapter.jl:414-428`)
   - **Issue:** `adapter.jl:414-428` carefully defines `_system_defaults_dict` checking `ModelingToolkitBase.initial_conditions(sys)` first (required on ModelingToolkitBase 1.84 / Catalyst 17.2) before falling back to `ModelingToolkitBase.defaults`. `stratify.jl:519-523` calls only `ModelingToolkitBase.defaults(rn)` and ignores species defaults, silently dropping parameter/species defaults on stratified models.
   - **Fix:** Use `_system_defaults_dict(rn)` in `stratify.jl:519` and lift species defaults as well (optionally dividing/copying per stratum or preserving parameter defaults under the MTKBase 1.84 keyword).

6. **[Medium] `with_sellke` does not detect same-call `exits` + `branches` conflicts, and `compile_autonomous_exits` silently ignores `PassageSpec` on `@branch` reactions**
   - **Location:** `src/distributions.jl:1492-1547, 1747-1817`
   - **Issue:** `with_sellke` only checks conflicts against `existing` metadata, so passing both `exits = [(:I => :R) => Gamma(2, 1)]` and `branches = [BranchSpec(:I, ...)]` in a single `with_sellke` call succeeds, and `compile_autonomous_exits` then silently ignores the `PassageSpec` on any reaction matched by `BranchSpec` (violating ADR-001's strict mixed-tier conflict rule).
   - **Fix:** Check for conflicts between `exits` and `branches` within the same `with_sellke` call, and reject `PassageSpec` attached to reactions matched by `BranchSpec` in `compile_autonomous_exits`.

7. **[Low] `solve(prob, SellkeChainBinomial())` does not guard `prob.continuous_flow` / `prob.interventions` directly before delegation, and `SellkeChainBinomial` allows unknown `kwargs` to pass through**
   - **Location:** `src/problem.jl:612, 709-721`
   - **Issue:** `DiscreteProblem(prob)` does catch `continuous_flow` and `interventions`, so no silent bug occurs, though the error message cites `DiscreteProblem` instead of `SellkeChainBinomial`. Also `problem.jl:612` exempts `SellkeChainBinomial` from unknown-keyword validation, allowing typos like `solve(prob, SellkeChainBinomial(); save_event = true)` to be silently swallowed by `SciMLBase.solve(::DiscreteProblem, ::SellkeChainBinomial; kwargs...)` (`convert.jl:1967`).
   - **Fix:** Validate `kwargs` in `solve(::DiscreteProblem, ::SellkeChainBinomial)` (rejecting unknown keywords).

---

## 3. Performance, Type Stability & Memory

1. **[High] `SellkeDiscrete` well-mixed engine has no function barrier, boxes hot-loop state (`Core.Box`), and uses legacy `Dict` infectivity pools**
   - **Location:** `src/solvers/discrete.jl:471-1441` (specifically `:613, 667-821, 1338-1376`)
   - **Issue:**
     - Unlike `individual.jl`, `order_stat.jl`, `hybrid.jl`, and `rtc.jl`, `_simulate_discrete_wellmixed` is a single ~970-line function without a type-specialized inner loop.
     - The nested closure `_exec_discrete_pulses!` (lines 668-821) mutates/reassigns `event_heap`, `ev_seq`, and `entry_agent_seq`. Because they are reassigned inside a closure and used throughout the main `while` loop, Julia boxes all three into `Core.Box` for the entire simulation—even when `alg.interventions` is empty!
     - Reassigning `driven_h_eval`, `driven_het_base_eval`, and `entry_eval` at lines 1338-1339/1366 makes those evaluators abstractly typed `_CompiledHazards` in the hot loop (dynamic dispatch on every step).
     - Lines 576 and 1006-1030 still use the legacy `Dict{UInt64, _ActiveInfective}` + `Dict{Int, Any}` kernel representation (`hybrid.jl:985`) instead of the dense SoA `_ActiveInfectivePool` + `kernel_vec` already built for `SellkeHybrid`.
   - **Fix:** Extract `_exec_discrete_pulses!` to a top-level helper (eliminating all `Core.Box` captures), split the main step loop into a type-specialized `_discrete_inner_loop!` function barrier (mirroring `_hybrid_inner_loop!`), and migrate `SellkeDiscrete` to `_ActiveInfectivePool` + `kernel_vec`.

2. **[Medium] Dynamic dispatch on `Vector{Any}` closures inside `@flow` and `@infectivity` ODE RHS loops**
   - **Location:** `src/solvers/hybrid.jl:540-546, 578-584, 821, 971-975`
   - **Issue:** `fspec.rhs_fns`, `mult_fns`, and `kernel_vec` are `Vector{Any}` of anonymous closures called inside `_CalTimeRHS` / `_CHVRHS` on every DOPRI5 stage (6× per adaptive step). For small `n_xc` / `nG` / `n_kernels` (typically 1–4), each stage pays dynamic dispatch + boxing overhead.
   - **Fix:** Convert `rhs_fns` and `mult_fns` to `Tuple`s when length ≤ 8 (or generate a single combined RHS closure in `dsl.jl` / `_compile_flow_spec`) and dispatch via `@generated` or tuple unrolling; similarly store small kernel sets as concrete `Tuple`s.

3. **[Medium] `_eval_observed_series` recompiles `Symbolics.build_function` RGFs on every epoch of every `sol[:obs]` lookup under interventions**
   - **Location:** `src/problem.jl:348-383` (specifically `:359, 374`)
   - **Issue:** When `has_param_ivs == true`, `_eval_observed_series` calls `_compile_hazard_functions(..., cur_p; cache_key = nothing)` at initialization and at every epoch change, triggering full `Symbolics.build_function` + `RuntimeGeneratedFunction` compilation every time `sol[:obs]` is indexed—even though `_ParamBoundPropEval` already accepts runtime `p_vec`!
   - **Fix:** Compile and cache ONE runtime-parameter RGF on `sol.report.cache.obs_evals[name]` and update a local `p_vec` in-place across epochs (`rgf!(buf, u_f, p_vec, tk)`).

4. **[Medium] Per-RHS heap allocations in `ODEProblem`, `JumpProblem`, and `PDMPProblem` converters, plus redundant `_lower_to_markov_system` in `DiscreteProblem`**
   - **Location:** `src/convert.jl:1499, 1502, 1901-1906`; `ext/SellkeJumpProcessesExt.jl:89, 114`; `ext/SellkePDMPExt.jl:90, 103`
   - **Issue:**
     - `_coupled_ode_rhs!` allocates `Vector{eltype(u)}(undef, n_rx)` (and `zeros(eltype(u), n_orig)` when Erlang-expanded) on every RHS evaluation.
     - `SellkeJumpProcessesExt` and `SellkePDMPExt` allocate `zeros(Float64, n_orig)` on every ODE RHS and jump rate evaluation when `is_exp == true`.
     - `DiscreteProblem(prob; expand_erlang = true)` calls `_lower_to_markov_system` (rebuilding the full Catalyst `ReactionSystem`) on every call just to recompute `u0_vec`, defeating `_get_cached_discrete_template` during `EnsembleProblem` sweeps.
   - **Fix:** For `DiscreteProblem`, cache a lightweight `stage_u0_builder(u0)` closure on `tpl` instead of re-running `_lower_to_markov_system`. For `ODEProblem`/`JumpProblem`/`PDMPProblem`, cache a `Float64` scratch buffer (falling back to fresh allocation only when `eltype(u) !== Float64`, or using small stack/task-local buffers) if single-threaded, or pass a preallocated buffer inside the `PDMPProblem` `parms` struct.

5. **[Low] `QuadratureInversion` evaluates all `nG` driven groups inside each single-group quadrature integral (`O(nG^2)` per step)**
   - **Location:** `src/solvers/hybrid.jl:1895-1901`
   - **Issue:** `quad_seg(g, lo, mid)` calls `_eval_hybrid_hazards!` (which computes hazards for all `nG` groups and all `nE` entries) and discards everything except `gh_tmp[g]`, while also allocating a `pts` vector on every bisection iteration.
   - **Fix:** Reuse a preallocated `pts` buffer and short-circuit `er_tmp` (since `QuadratureInversion` forbids `entry_rxs`); optionally evaluate only group `g` when `nG > 1`.

6. **[Low] Minor unhoisted work in `classify_params` and `final_size`**
   - **Location:** `src/classify.jl:923-925`, `src/solvers/final_size.jl:356-357`
   - **Issue:** `classify_params` calls `compile_propensities(adapted, pdict)` and allocates `probe_buf` inside the `for r in active` loop instead of once before the loop; `final_size` omits `auto_pos = auto_pos` for secondary cases (falling back to linear `findfirst` per hop when shedding is enabled).
   - **Fix:** Hoist `probe_cp`/`probe_buf` before the loop in `classify.jl`, and pass `auto_pos = auto_pos` at `final_size.jl:357`.

---

## 4. Prioritized Summary Table & Overall Readiness Verdict

| Severity | Location | Concise Description | Concrete Fix |
|---|---|---|---|
| **Critical** | `src/solvers/hybrid.jl:2311, 2320, 2329, 2394, 2399, 2404` | Nonexistent `rx_time_dep` / `branch_time_dep` / `branch_dist_fns` fields crash `~ Dist(t)` + `carry_autonomous = true`. | Use `dist_time_dep` (`CompiledAutonomousExit` field); remove nonexistent `branch_*` fields. |
| **Critical** | `src/solvers/hybrid.jl:2418, 2466` | 6-arg `draw_dwell(noise, LANE_CARRY, ...)` throws `MethodError` when enabling a new competing exit under `carry_autonomous = true`. | Replace `draw_dwell` with `draw_from_dist`. |
| **Critical** | `src/classify.jl:725`, `src/solvers/individual.jl:123-125` | Multi-group zero-to-nonzero driven intervention misclassifies initially-zero driven species as autonomous and drops it from `plan.groups`/`pools`. | Check unsubstituted `sc.per_capita_hazards[r]` when `is_kept`; disqualify `:final_size` when `keep_params` keeps a zero reaction. |
| **High** | `src/solvers/hybrid.jl:2371-2504` | `_carry_event_heap` drops occupants or misses competitors on `:branching <-> :composite`, `:competing -> :markov`, and `:composite` external winners; re-rolls unchanged `:markov`. | Handle cross-policy transitions & internal `@branch` conditional resampling; short-circuit unchanged specs. |
| **High** | `src/solvers/discrete.jl:1343-1346`, `src/solvers/hybrid.jl:2375` | `SellkeDiscrete(hazard_mode=:probability)` + `carry_autonomous=true` rescales by raw `p` instead of `-log(1-p)` and mishandles `p == 1`. | Pass `hazard_mode` to `_carry_event_heap` and map via `reed_frost_rate`. |
| **High** | `src/distributions.jl:1568-1575` | `compile_autonomous_exits` throws `ArgumentError` on `:composite` external exit with `h_val == 0.0` under `keep_params`. | Accept `h_val >= 0.0`, skip zeros, and degrade to `:branching` when no positive external exits remain. |
| **High** | `src/distributions.jl:1467` | `compile_autonomous_exits` loops `sc.autonomous` (Pass 1) instead of Pass-2 active autonomous species, treating pruned-driven species as absorbing. | Compile exits for Pass-2 active autonomous compartments. |
| **High** | `src/solvers/hybrid.jl:697-711, 2856-2872`, `src/solvers/discrete.jl:685-709, 1347-1363` | Activating absorbing autonomous compartments or pulsing out of them corrupts `u_eff` and leaks zombie `eid`s in `active_inf_pool` / `tree.fenwick_pools`. | Track `(eid, ι)` for absorbing autonomous occupants when `has_het_inf`/`has_kernels`/`track_tree` + interventions are active. |
| **High** | `src/solvers/individual.jl:714-724`, `src/solvers/network.jl:169-179` | `_compute_infectious_subsystem` / `_compute_network_inf_subsystem` ignore `branch_rx_idxs` and `ext_rx_idxs`, breaking `TransmissionTree` under `@branch`. | Iterate `rx_idxs`, `branch_rx_idxs`, and `ext_rx_idxs`. |
| **High** | `src/solvers/hybrid.jl:1065, 1086`, `src/solvers/discrete.jl:317, 357` | `@infectivity` kernels bypass `_eval_driven_hazards_het!`, corrupting `S + I + R` denominators and non-infection exits. | Include kernel species in `het_rx_mode` and route `K !== Nothing` through `_eval_driven_hazards_het!`. |
| **High** | `src/convert.jl:1480-1487`, `ext/SellkeJumpProcessesExt.jl:70-77`, `ext/SellkePDMPExt.jl:74-81` | `@flow` + `expand_erlang = true` drops/misaligns `rx_gid`, silently ignoring `@flow` hazard multipliers in `ODEProblem`/`JumpProblem`/`PDMPProblem`. | Preserve `orig_rx_idx` in `_lower_to_markov_system` and map `rx_gid` via `prob.report`'s driven plan. |
| **High** | `src/convert.jl:801, 840, 1437-1562` | `ODEProblem`/`SDEProblem` with `allow_heterogeneity = true` do not scale rates by `mean(sus)`/`mean(inf)` despite promising mean-value replacement. | Scale lowered infection rates by finite positive distribution means (or enforce mean == 1). |
| **High** | `ext/SellkePDMPExt.jl:129` | `ja!` checks `continuous_flow` instead of `eff_cf`, silently dropping `jump_affect!` when set on `SellkeProblem`. | Use `eff_cf` instead of `continuous_flow`. |
| **High** | `src/diagnostics.jl:413` | `_gamma_logq_ad` breaks on primal `abs(del - 1) <= 1e-15` at integer Gamma shape `k`, returning silently wrong AD derivatives `∂Q/∂k`. | Check both primal and partial convergence (or don't break while `i <= ceil(Int, primal(a)) + 1`). |
| **High** | `src/diagnostics.jl:433, 468, 482-489, 602-604, 653, 875-882` | `loglikelihood_sellke_path`: omits simulation-time pruned autonomous exits under nonzero `pmap`; `Erlang` AD fails; zero `@branch` weights -> `NaN`; negative rates -> `0` hazard; `LogNormal` `z > 27` underflow. | Score all structural autonomous exits or reject pruned activation; add `Erlang` AD & `logerfc` tail; guard `sum(b_w) <= 0` and `r < 0 -> -Inf`. |
| **High** | `src/solvers/network.jl:335, 338, 1276, 1284` | `MultiLayer` multiplies `κ_c` onto `layer.β` and `β_global`, double-dividing by `N` vs. `Households` and docstring. | Normalize `κ_c / max_κ` for `MultiLayer` (matching `Households`). |
| **High** | `src/solvers/discrete.jl:2567` | `SellkeDiscrete` + `MultiLayer` calls `_multilayer_to_network(c; include_global = true)`, materializing an `O(N^2)` complete graph. | Support `O(N)` `β_global` directly in `_simulate_discrete_network_graph`. |
| **High** | `src/solvers/individual.jl:1509` (+ 5 other solvers), `src/convert.jl:2008-2014` | Scalar `saveat::Real` silently returns 1 point in all 6 native solvers (vs. grid in `SellkeChainBinomial`); `SellkeChainBinomial` doesn't filter vector `saveat` to `tspan`. | Add shared `_build_save_grid(saveat, t0, t_end)` used by all 7 solvers. |
| **High** | `src/solvers/discrete.jl:471-1441` | `_simulate_discrete_wellmixed` boxes `event_heap`/`ev_seq`/`entry_agent_seq` via closure capture, lacks a function barrier, and uses legacy `Dict` kernel pool. | Hoist `_exec_discrete_pulses!`, add `_discrete_inner_loop!` barrier, and use `_ActiveInfectivePool`. |
| **Medium** | `src/solvers/hybrid.jl:717, 2039, 2379` | Philox4x64 counter collisions in `_carry_event_heap` (`LANE_BRANCH`, `sub_id=1`) and `_pop_random_active!` (`LANE_DONOR`, `sub_id=0`). | Use disjoint `sub_id` offsets / `LANE_CARRY` for carry and `sub_id` tagging in `_pop_random_active!`. |
| **Medium** | `src/distributions.jl:1100-1151`, `order_stat.jl:485`, `discrete.jl:1568, 2142` | `_sample_given_age` ignores `t0` for `~ Dist(t)`; `order_stat` and structured `discrete` omit `t0` in `sample_initial_autonomous_hop`. | Pass `t0` to `_sample_given_age` and all `sample_initial_autonomous_hop` call sites. |
| **Medium** | `src/distributions.jl:801-804` | `carry_conditional_residual` returns `max(a, τ_old)` instead of `a` when `a >= maximum(d_new)` on finite-support `d_new`. | Return `a` when `!isfinite(lc_new_a)` and `a >= Distributions.maximum(d_new)`. |
| **Medium** | `src/classify.jl:769-791`, `final_size.jl:196-200`, `individual.jl:923` | `allow_shed_species = true` ignores non-exp clearance on shed species and disagrees with trajectory engines when shedder has `[infectivity]`. | Reject 
<truncated 4954 bytes>

NOTE: The output was truncated because it was too long. Use a more targeted query or a smaller range to get the information you need.