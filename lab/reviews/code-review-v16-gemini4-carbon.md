# Sellke.jl Round 16 Adversarial Audit Report (HEAD `77cca8f`) — Gemini 4 Carbon

All findings below were verified directly against the source at commit `77cca8f`. Several **Critical** and **High** regressions introduced by the Round 15 patchset (`77cca8f`) were identified—including three immediate `UndefVarError` crashes and a `BoundsError`—alongside subtler mathematical/edge-case defects.

---

## Critical

### C1. Undefined variable `grp` (stray copy-paste) in `:entry` branch of `SellkeHybrid`
- **Location:** `src/solvers/hybrid.jl:2956-2963`
- **Mechanism:** Inside `elseif event_kind === :entry` → `elseif is_auto[dest]`, Round 15 inserted an 8-line block copied from the `if event_kind === :driven` branch right after `fired_eid = eid`:
  ```julia
  if has_het_inf && inf_dists[grp.src_sp] !== nothing && !_has_kernel(kernel_vec, grp.src_sp)
      w_old = pop!(driven_inf_weights[grp.src_sp], eid, 1.0)
      u_eff[grp.src_sp] = (u[grp.src_sp] <= 1) ? 0.0 : max(0.0, u_eff[grp.src_sp] - w_old)
  end
  if has_kernels && _has_kernel(kernel_vec, grp.src_sp)
      _remove_active_infective!(active_inf_pool, eid)
      pop!(driven_inf_weights[grp.src_sp], eid, 1.0)
  end
  ```
  `grp` is not bound in the `:entry` branch.
- **Trigger / Failure mode:** Any model solved with `SellkeHybrid` having an entry/importation reaction (`∅ --> I`) into an autonomous compartment and either `[infectivity = ...]` heterogeneity or an `@infectivity` kernel:
  - Immediately throws `UndefVarError: grp not defined` whenever `:entry` fires before any `:driven` event.
  - If a `:driven` event fired in an earlier loop iteration (leaving `grp` bound from a previous iteration), silently subtracts `1.0` from an unrelated compartment's `u_eff[grp.src_sp]`.
- **Fix:** Delete lines 2956–2963 of `src/solvers/hybrid.jl`.

### C2. Undefined variable `save_cursor` and wrong return flag on partial final step in `SellkeDiscrete(; hazard_mode = :probability)`
- **Location:** `src/solvers/discrete.jl:1087-1101`
- **Mechanism:** In `_discrete_wellmixed_inner_loop!`, the Round 15 early-exit guard for `is_partial_final && hazard_mode === :probability` references an undefined local `save_cursor` (lines 1089, 1090, 1092, 1094) instead of `st.save_cursor` (used everywhere else in the function, e.g., line 1150). In addition, line 1100 executes `return true` (which signals `paused_iv == true` to the outer intervention loop at line 2057) instead of `return false` (simulation complete).
- **Trigger / Failure mode:**
  - `solve(prob, SellkeDiscrete(dt = 1.0, hazard_mode = :probability); saveat = [0.0, 2.5])` on `tspan = (0.0, 2.5)` immediately throws `UndefVarError: save_cursor not defined`.
  - Without `saveat`, if a `ScheduledIntervention` (e.g., `StatePulse`) sits at `t_end`, `return true` causes the outer loop to execute that intervention *after* `t_end` was already recorded and emit a duplicate `t_end` state.
- **Fix:** Replace `save_cursor` with `st.save_cursor` on lines 1089–1094 and return `false` on line 1100 (or drain interventions on `(t, t_end]` consistently before returning `false`).

### C3. Undefined variables `has_global` / `glob_I_eff`, wrong `:probability` edge hazard math, and missing `S` re-entry hazard recomputation in `_simulate_discrete_network_graph` zero-duration drain
- **Location:** `src/solvers/discrete.jl:3117-3197` (specifically lines `3136-3137`, `3160-3161`, `3138-3148`, `3162-3172`, `3189-3197`)
- **Mechanism:** The Round 15 zero-duration (`Dirac(0.0)`) cascade drain in `_simulate_discrete_network_graph`:
  1. References non-existent variables `has_global` and `glob_I_eff` on lines 3136–3137 and 3160–3161 (the actual locals are `has_glob`, `_glob_donor_remove!`, and `_glob_donor_add!`).
  2. Subtracts/adds raw `w_old * w_edge` and `w_new * w_edge` to `λ_in[nb]` instead of `edge_step_hazard(...)` (and skips exact recomputation when `isinf(λ_in[nb])`), breaking `hazard_mode = :probability` (which requires `-log1p(-p)`).
  3. On `dest == s_sp` (lines 3192–3197), fails to recompute `λ_in[j]`, `inf_nb_count[j]`, and `exposed_nodes` from `net.in_neighbors[j]`, leaving a node that re-enters `S` via `Dirac(0.0)` waning permanently unexposed to currently infectious neighbors.
- **Trigger / Failure mode:** Any `SellkeDiscrete` run on `NetworkContact` / `SpatialKernel` / `MultiLayer` where an infected node enters or exits an infectious compartment via `Dirac(0.0)` (e.g., `S + I --> E + I`, `~ Dirac(0.0), E --> I`, `γ, I --> R`) immediately throws `UndefVarError: has_global not defined`.
- **Fix:** Mirror the main autonomous exit update logic (`src/solvers/discrete.jl:3004-3076`): use `has_glob`, `_glob_donor_remove!`/`_glob_donor_add!`, `edge_step_hazard`, `isinf` neighbor recomputation, and `net.in_neighbors[j]` recomputation when `dest == s_sp`.

### C4. Call to non-existent function `_truncated_prior_weight_and_draw` in `_prior_interval_mass_and_sample`
- **Location:** `src/solvers/final_size.jl:1145-1153` (line 1149)
- **Mechanism:** The Round 15 branch for `LocationScale` wrapping a `DiscreteUnivariateDistribution` calls `_truncated_prior_weight_and_draw(prior.ρ, ...)`, which does not exist anywhere in the codebase; the enclosing function is `_prior_interval_mass_and_sample`.
- **Trigger / Failure mode:** `rao_blackwell_final_size(prob, z_obs; prior = LocationScale(0.1, 0.2, Poisson(3.0)))` or `Sellke._prior_interval_mass_and_sample(LocationScale(0.1, 0.2, Poisson(3.0)), 0.0, 1.0, 0.5)` immediately throws `UndefVarError: _truncated_prior_weight_and_draw not defined`.
- **Fix:** Call `_prior_interval_mass_and_sample` on line 1149.

---

## High

### H1. `BoundsError` / wrong class-group indexing `groups_by_class[pc.class_idx]` during `ScheduledIntervention` in `SellkeHybrid` and `SellkeDiscrete`
- **Location:** `src/solvers/hybrid.jl:4341-4344` and `src/solvers/discrete.jl:2089-2092`
- **Mechanism:** Round 15 changed `_init_driven_pools(..., struct_driven = sc.driven)` (`src/solvers/individual.jl:778, 789, 818`) so `pools[c_idx].class_idx` stores the **structural** index in `sc.driven` rather than the local index `c_idx` in `active_driven` / `groups_by_class`. However, both `SellkeHybrid` and `SellkeDiscrete` still index `groups_by_class[pc.class_idx]` when refreshing `pc.group_thresh_dists` after a parameter intervention.
- **Trigger / Failure mode:** Two-class model (`S1, S2`) where `S1`'s driven reaction has rate `0.0` at `prob.p` (Pass-2 pruned, so `active_driven = [S2]`, `length(groups_by_class) == 1`, `pools[1].class_idx == 2`), `[threshold = Gamma(2, 0.5)]` on `S2`, and any `ScheduledIntervention` with parameter updates → throws `BoundsError: attempt to access 1-element Vector{Vector{Int}} at index [2]` (or silently reads another class's groups when `length(active_driven) >= 2`).
- **Fix:** Iterate `for (c_idx, pc) in enumerate(pools)` and index `groups_by_class[c_idx]` in both files.

### H2. Missing upper-boundary atom mass $P(X = hi)$ for discrete `Censored` distributions in `_atom_prob_comp` and `_collect_discrete_atoms!`
- **Location:** `src/distributions.jl:620-633` (line 628) and `src/distributions.jl:693-710` (line 699)
- **Mechanism:** For $Y = \min(\max(X, lo), hi)$ with $lo < hi$, the boundary atom at $hi$ has probability $P(Y = hi) = P(X \ge hi) = P(X > hi) + P(X = hi)$. Line 628 only adds `_safe_ccdf(d.uncensored, hi) = P(X > hi)`, omitting `_atom_prob_comp(d.uncensored, hi) = P(X = hi)`. Likewise, line 699 only adds `hi` to `atoms` if `_safe_ccdf(d.uncensored, hi) > 0.0`, while line 706 strictly excludes `ta == hi` (`ta < hi`).
- **Trigger / Failure mode:**
  - `surrogate_rates_competing([censored(Binomial(3, 0.5), 0, 3), Dirac(3.0)])`: `_safe_ccdf(Binomial(3, 0.5), 3.0) == 0.0`, so the atom at `3.0` with mass `0.125` vanishes completely from `_atom_prob_comp`, `_surv_inclusive_comp`, and `_collect_discrete_atoms!`, giving wrong winning probabilities.
  - `surrogate_rates_competing([censored(Poisson(2.0), 0, 3), Exponential(1.0)])` (and Volterra competing weights) drops mass $P(\text{Poisson}(2)=3) \approx 0.1804$ at `t = 3.0`.
- **Fix:** On line 628, use `p += (hi > lo ? _surv_inclusive_comp(d.uncensored, hi) : _safe_ccdf(d.uncensored, hi))` (preserving `lo == hi` without double-counting); on line 699, check `_surv_inclusive_comp(d.uncensored, hi) > 0.0`.

### H3. `_safe_ccdf` applies `floor(t)` to all `Truncated{<:DiscreteUnivariateDistribution}`, corrupting non-integer discrete supports
- **Location:** `src/distributions.jl:516-525` (line 521)
- **Mechanism:** `DiscreteNonParametric` and `Dirac` are subtypes of `DiscreteUnivariateDistribution` that can have non-integer support points. Calling `k = floor(t)` before `_safe_ccdf(d.untruncated, k)` evaluates survival at the wrong point for any non-integer `t`.
- **Trigger / Failure mode:** `d = truncated(DiscreteNonParametric([0.5, 1.5, 2.5], [0.2, 0.5, 0.3]), 0.0, 2.0)` at `t = 1.6`: true $\bar F(1.6) = 0.0$, but `_safe_ccdf(d, 1.6)` computes `k = 1.0`, `s_k = 0.8`, `s_hi = 0.3`, `tp = 0.7`, returning `5/7 ≈ 0.7143`. This propagates into `_safe_logccdf`, `surrogate_rates_competing`, `sample_conditional_residual`, `to_volterra_flln`, and `waning_flln`.
- **Fix:** Pass `t` directly (`s_k = _safe_ccdf(d.untruncated, t)`) without `floor(t)` (integer-supported `Distributions` types handle non-integer `t` natively, and `_safe_ccdf`'s large-`t` `Geometric` guard already uses `floor(t)`).

### H4. `with_sellke` sink-reaction counter validation ignores `species = ...` counters declared in the same call
- **Location:** `src/distributions.jl:2970-2991, 3096-3106`
- **Mechanism:** Round 15 tightened `_has_matching_single_src_rx(src, nothing)` to accept non-empty product reactions only when all products belong to `counter_syms`. However, `counter_syms` is populated solely from `existing.species_specs` (lines 2970–2977), whereas the `species` kwarg passed to `with_sellke` is not processed until lines 3096–3106.
- **Trigger / Failure mode:** `with_sellke(rn; exits = [(:I => nothing) => Gamma(2, 1)], species = Dict(:D => SpeciesSellkeSpec(is_counter = true)))` on a `ReactionSystem` containing `γ, I --> D` throws `ArgumentError: with_sellke: no single-substrate reaction I --> ∅ found in rn`.
- **Fix:** Populate `counter_syms` from both `existing.species_specs` and the incoming `species` kwarg before defining `_has_matching_single_src_rx`.

### H5. Auto-dispatch in `deterministic_sellke` and `_select_coupled_alg` selects `SellkeOrderStat()` on driven `[infectivity]` heterogeneity, crashing with `ArgumentError`
- **Location:** `src/deterministic.jl:101-108` and `src/sensitivity.jl:135-139`
- **Mechanism:** Round 15 made `SellkeOrderStat` throw `ArgumentError` when any driven compartment carries `[infectivity = ...]` (`src/solvers/order_stat.jl:463`), but `_resolve_deterministic_engine` and `_select_coupled_alg` only check `sp.susceptibility !== nothing` on `sc.driven`.
- **Trigger / Failure mode:** Any well-mixed `:counts` model where a driven compartment has `[infectivity = Gamma(2, 0.5)]` (e.g., coinfection/superinfection) passed to `deterministic_sellke(prob)`, `sellke_sobol(prob, ...)`, `compare_interventions(...)`, `ncp_elliptical_slice(...)`, `ncp_smc(...)`, or `coupled_fd_gradient(...)` auto-selects `SellkeOrderStat()` and crashes with `ArgumentError`.
- **Fix:** Check `has_het_inf_driven = any(s -> (sp = _species_spec(ad, s); sp !== nothing && sp.infectivity !== nothing), sc.driven)` in both functions and fall back to `_select_auto_alg(prob)` (`SellkeIndividual()`).

---

## Medium

### M1. `SellkeOrderStat` still uses local `grp.class_idx` / `g_star` instead of `group_noise_cls[g_star]` for 2nd+ Rényi spacings and entity IDs
- **Location:** `src/solvers/order_stat.jl:270, 294`
- **Mechanism:** Round 15 introduced `group_noise_cls` (line 492) and updated lines 148 and 494 so `SellkeOrderStat` matches `SellkeFinalSize`/`SellkeIndividual` when an earlier structurally-driven class is Pass-2 zero-pruned, but missed line 270 (`eid = pack_entity_id(g_star, rank_g)`) and line 294 (`draw_exp(noise, LANE_Q_ORD, grp.class_idx, ...)`).
- **Trigger / Failure mode:** Two-class model (`S1, S2`) with `β1 = 0`, `β2 > 0`: 1st spacing uses structural class `2`, while 2nd+ spacings and dwell `eid`s use local index `1`, breaking exact Philox coupling parity with `SellkeFinalSize` / `SellkeIndividual`.
- **Fix:** Use `group_noise_cls[g_star]` on both line 270 and line 294.

### M2. `StatePulse` (`transfer_pop` / `pulse_pop`) on driven compartments carrying `[infectivity]` or `@infectivity` corrupts `u_eff`, `driven_inf_weights`, and `active_inf_pool`
- **Location:** `src/solvers/hybrid.jl:865-873, 921-928, 965-975` and `src/solvers/discrete.jl:700-708, 772-779, 829-836`
- **Mechanism:** In both `_apply_hybrid_state_pulses!` and `_apply_discrete_state_pulses!`, transferring into/out of or adding to a driven compartment executes `u_eff[sp] = Float64(u[sp])` (overwriting all existing agents' heterogeneous infectivity weights with raw counts) and never removes/inserts entries in `driven_inf_weights[sp]` or `active_inf_pool`.
- **Trigger / Failure mode:** `SellkeHybrid` or `SellkeDiscrete` model where a driven compartment has `[infectivity = Gamma(2, 0.5)]` or `@infectivity` and receives a `transfer_pop` / `pulse_pop` intervention.
- **Fix:** Pass `driven_inf_weights` into both pulse helpers and update `u_eff`, `driven_inf_weights`, and `active_inf_pool` identically to driven exits/re-entries.

### M3. Step-0 zero-duration exit re-entering a driven compartment in `SellkeDiscrete` omits `driven_inf_weights`, `u_eff`, and `active_inf_pool` registration
- **Location:** `src/solvers/discrete.jl:1059-1062`
- **Mechanism:** Unlike Step 5b (`src/solvers/discrete.jl:1691-1706`), the Step-0 zero-duration drain at `t` calls `_insert_reentrant!(pools[dest_c], ...)` without drawing `ι_d` or updating `driven_inf_weights[dest]`, `u_eff[dest]`, and `active_inf_pool`.
- **Trigger / Failure mode:** `SellkeDiscrete` SIRS model where `S` carries `[infectivity]` or `@infectivity` and an initial occupant transitions into `S` at `t0` via `Dirac(0.0)`.
- **Fix:** Mirror lines 1691–1706 at line 1061.

### M4. `carry_conditional_residual` still uses raw `Distributions.logccdf` in its `Dirac` and `DiscreteUnivariateDistribution` branches
- **Location:** `src/distributions.jl:1345, 1354, 1358, 1376`
- **Mechanism:** Round 15 replaced `Distributions.logccdf` with `_safe_logccdf` in the continuous branch (lines 1384, 1385, 1393) but missed the `Dirac` branch (line 1345) and `DiscreteUnivariateDistribution` branch (lines 1354, 1358, 1376).
- **Trigger / Failure mode:** Carrying a `Dirac` or discrete dwell onto a `Truncated` / `LocationScale` / extreme-tail `Geometric` (`τ_old >= typemax(Int)`) distribution can throw `InexactError` or suffer precision loss on truncated tails.
- **Fix:** Replace `Float64(Distributions.logccdf(...))` with `_safe_logccdf(...)` on lines 1345, 1354, 1358, and 1376.

### M5. `_centered_or_asis_mcmc` runs closed-population and no-reentry checks before constructing `prob_ref`
- **Location:** `src/inference_ncp.jl:1446-1450`
- **Mechanism:** Entry (`:entry`) and re-entry (`R --> S`) rejection checks inspect `prob.report.active_reactions` before `prob_ref = _make_prior_ref_prob(prob, p_names, p_dists)` is built on line 1456.
- **Trigger / Failure mode:** SIRS or open-population model whose base parameter `ω = 0.0` (or birth rate `μ = 0.0`) causes Pass-2 pruning in `prob.report.active_reactions`, paired with a positive prior `:ω => Uniform(0.0, 0.2)` in `centered_sellke_mcmc` / `asis_sellke_mcmc`: bypasses rejection and runs invalid inverse-Sellke threshold reconstruction.
- **Fix:** Move the entry and re-entry checks after `prob_ref` is constructed and inspect `prob_ref.report.active_reactions`.

### M6. `_infer_class_susceptibles` uses `plan.active_driven` instead of structural `sc.driven`, misaligning `DeterministicSellkeNoise.class_n_sus`
- **Location:** `src/deterministic.jl:55-58`
- **Mechanism:** All solvers now pass structural `sc.driven` indices to `LANE_Q_ORD` / `LANE_Q_IND`, but `_infer_class_susceptibles` populates `class_n_sus` from `plan.active_driven`.
- **Trigger / Failure mode:** Two-class model (`S1, S2`) with `β1 = 0`, `β2 > 0`, solved via `deterministic_sellke(prob; threshold_mode = :midpoint)`: `class_n_sus = [u0[S2]]` (length 1) while solvers query `lo = 2`, causing `DeterministicSellkeNoise` (`src/noise.jl:765-775`) to miss `class_n_sus[2]` and fall back to the Weyl sequence (or mis-index `k = lo = 2` at `s = 1`).
- **Fix:** Return `Int[Int(prob.u0[s]) for s in prob.report.structural.driven]`.

### M7. Potential infinite loop / `InexactError` in `_prior_interval_mass_and_sample` for extreme-tail discrete priors (`val >= 2^53`)
- **Location:** `src/solvers/final_size.jl:1169-1189`
- **Mechanism:** Unlike `sample_conditional_residual` (hardened in Round 15 at `src/distributions.jl:1567-1571`), lines 1184–1189 decrement/increment `val ± 1.0` without checking Float64 ULP (`val - 1.0 < val`, `val + 1.0 > val`) and call raw `Distributions.logccdf` instead of `_safe_logccdf`.
- **Trigger / Failure mode:** `prior = Geometric(1e-20)` with `lo >= 2^53` loops infinitely or throws `InexactError`.
- **Fix:** Add `(val - 1.0 < val)` / `(val + 1.0 > val)` loop guards and use `_safe_logccdf` on lines 1169, 1171, 1184, 1187.

---

## Low

### L1. `surrogate_rates_competing` all-`Exponential` fast path produces `NaN` probabilities for `Exponential(Inf)` or `Exponential(0.0)`
- **Location:** `src/distributions.jl:810-814`
- **Mechanism:** `probs = rates ./ tot` evaluates `0.0 / 0.0` when all scales are `Inf` (`tot == 0.0`) and `Inf / Inf` when any scale is `0.0` (`tot == Inf`).
- **Trigger / Failure mode:** `surrogate_rates_competing([Exponential(Inf), Exponential(Inf)])` returns `probs = [NaN, NaN]`; `surrogate_rates_competing([Exponential(0.0), Exponential(1.0)])` returns `probs = [NaN, 0.0]`.
- **Fix:** Handle `tot == 0.0` (`probs[1] = 1.0`, `mean_min = Inf`) and `isinf(tot)` (first-index tie-breaking among zero-scale exponentials, `mean_min = 0.0`) in the fast path.

### L2. Stale docstring on `SciMLBase.solve(::SellkeProblem, ::JumpProcesses.AbstractAggregatorAlgorithm)`
- **Location:** `ext/SellkeJumpProcessesExt.jl:188-192`
- **Mechanism:** Docstring still lists `save_positions = (true, true)` as the default and omits `continuous_flow`, `rng`, and `seed` keywords, whereas line 205 changed the default to `save_positions = nothing` (resolving to `(false, false)` when `saveat` is present and `(true, true)` otherwise).
- **Fix:** Update docstring signature to match lines 198–209.

---

## Performance Inefficiencies (Non-Bugs)

1. **`src/gradients.jl:1294-1315` (`network_sir_message_passing`):** Computes cavity product derivatives `ds_cav` via an $O(\deg(j)^2)$ nested loop for *each* outgoing edge of node $j$, yielding $O(\sum_j \deg(j)^3)$ work per RK4 stage instead of $O(\sum_j \deg(j))$ via per-node prefix/suffix products.
2. **`src/convert.jl:1824-1837` (`_coupled_ode_rhs!` in `ODEProblem` with `ContinuousFlow`):** Allocates fresh `rates_local`, `xd_o` (when `is_exp`), and `xd_cf_eff` (when `has_nonunit_cf_inf`) vectors on every ODE RHS call instead of reusing preallocated `Float64` scratch buffers when `eltype(u) === Float64`.
