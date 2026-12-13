# Round 5 Convergence Code Review — Sellke.jl (`0d0cc96`) — Gemini 4 Carbon

All findings below were verified directly against source lines at HEAD `0d0cc96`.

---

## Critical

None.

---

## High

### 1. Stiff / ForwardDiff `OrdinaryDiffEq` solvers crash with `MethodError` in `SellkeHybrid` (`_CompiledHazards` is not callable)
- **Location:** `src/solvers/hybrid.jl:1391, 1393, 1398, 1400, 1429, 1572, 1574, 1579, 1581, 1616` (and `src/solvers/individual.jl:69-71`; secondary branch gap at `src/solvers/hybrid.jl:1369-1386, 1550-1567`)
- **Failure mechanism:** `struct _CompiledHazards{F}; eval!::F; end` (`src/solvers/individual.jl:69-71`) has no call overload `(ch::_CompiledHazards)(...)` — every non-AD call site invokes `.eval!(out, u, t)`. However, both generic-`AbstractVector`/`Real` methods of `_CalTimeRHS` and `_CHVRHS` (used when `OrdinaryDiffEq` stiff solvers like `Rodas5P()` evaluate Jacobians with `ForwardDiff.Dual`, as advertised in `ext/SellkeOrdinaryDiffEqExt.jl:8-9`) invoke `f.driven_h_eval(h_T, uc_T, tau)`, `f.driven_het_base_eval(h_alt, uc_T, tau)`, and `f.entry_eval(er_T, uc_T, tau)` directly, immediately throwing `MethodError: objects of type Sellke._CompiledHazards{...} are not callable`.
  Additionally, in those same two generic methods (`src/solvers/hybrid.jl:1369` and `1550`), `if kt isa _KernelTable` has no `elseif kt isa Vector{Any}` branch, so models with `> 8` `@infectivity` kernels (where `_kernels_to_vec` returns `Vector{Any}` at `hybrid.jl:1066`) silently drop kernel evaluation during Dual Jacobian evaluation.
- **Minimal fix:**
  1. Add `@inline (ch::_CompiledHazards)(out, u, t) = ch.eval!(out, u, t)` right after `struct _CompiledHazards` in `src/solvers/individual.jl:72` (and/or change the 10 call sites in `hybrid.jl` to `.eval!(...)`).
  2. Add an `elseif kt isa Vector{Any}` branch in `_CalTimeRHS` (`hybrid.jl:1386`) and `_CHVRHS` (`hybrid.jl:1567`) evaluating `kfn = kt[ci]; kfn === nothing && continue; val = kfn(age)`.

### 2. Multi-strain `Households` with `SellkeDiscrete(hazard_mode = :probability)` produces `Inf * 0.0 = NaN` donor weights when `p_l == 1.0` or `p_g == 1.0`
- **Location:** `src/solvers/discrete.jl:2597-2598` (called from `src/solvers/discrete.jl:2851-2857`)
- **Failure mechanism:** In `_pick_disc_hh_infection_rx`:
  ```julia
  w_g = (isinf(g_rate) && step_I_tot_c[ci] > 0.0) ? Inf : (g_rate * step_I_tot_c[ci])
  w_l = (isinf(l_rate) && step_I_hh_c[ci, h] > 0.0) ? Inf : (l_rate * step_I_hh_c[ci, h])
  w = w_g + w_l
  ```
  When `p_l = hh.β_local / hh_denom[h] == 1.0` (`l_rate == Inf`, deterministic within-household transmission) on a multi-strain model (`n_inf_c > 1`), line `2853` sets `l_rate_h = Inf` for **every** household `h`, including inactive households infected globally where `step_I_hh_c[ci, h] == 0.0` for all `ci`. Then `isinf(l_rate) && step_I_hh_c[ci, h] > 0.0` is `false`, so the `else` branch computes `Inf * 0.0 === NaN`, making `w = w_g + NaN === NaN`. Consequently, `comp_w_buf[ci]` is zeroed to `0.0` for every strain absent from `h`; in an inactive household infected globally, `tot_w == 0.0` and `n_inf == 0`, so line `2635` unconditionally falls back to `inf_comps[1]` — spawning infections of strain 1 even when `u[inf_comps[1]] == 0` globally and only strain 2 is circulating. The exact same `Inf * 0.0 = NaN` occurs symmetrically if `p_g == 1.0` and `step_I_tot_c[ci] == 0.0`.
- **Minimal fix:** Guard on positivity of `step_I_*` before multiplying:
  ```julia
  w_g = step_I_tot_c[ci] > 0.0 ? (isinf(g_rate) ? Inf : g_rate * step_I_tot_c[ci]) : 0.0
  w_l = step_I_hh_c[ci, h] > 0.0 ? (isinf(l_rate) ? Inf : l_rate * step_I_hh_c[ci, h]) : 0.0
  ```

### 3. `SellkeDiscrete` with `β = 0 -> positive` intervention and `save_transmission_tree = true` attributes all secondary infections as external imports (`infector = 0`)
- **Location:** `src/solvers/individual.jl:787-791` and `src/solvers/discrete.jl:1447, 1608-1671`
- **Failure mechanism:** When an infection reaction (e.g. `β, S + I --> 2I`) has `β = 0.0` at `t0` (protected from pruning via `keep_params` because a scheduled intervention activates `β > 0` at `t_iv > t0`), `_simulate_discrete_wellmixed` calls `_analyze_donor_linearity(active_report, groups)` once at `t0` (`discrete.jl:1447`). Inside `_analyze_donor_linearity` (`individual.jl:787`), `Symbolics.substitute(sc.per_capita_hazards[r_idx], subs_map)` evaluates to `0.0`, so `vars = Symbolics.get_variables(h_sub)` is empty and line `791` sets `rx_donor_sp[r_idx] = 0` (external import). When the intervention later activates `β > 0`, `tree.rx_donor_sp` and `tree.fenwick_pools` are never updated (and in a 2-strain model where only `β1 = 0, β2 > 0` at `t0`, no Fenwick pool is even created for `I1`). Every subsequent secondary infection via that reaction is silently recorded with `infector = 0` and `donor_compartment = nothing`.
- **Minimal fix:** In `_analyze_donor_linearity` (`src/solvers/individual.jl:787`), if `_is_symbolically_zero(h_sub)` (an active kept-zero reaction), fall back to inspecting `sc.per_capita_hazards[r_idx]` directly without zero-parameter substitution:
  ```julia
  h_sub = Symbolics.substitute(sc.per_capita_hazards[r_idx], subs_map)
  h_chk = _is_symbolically_zero(h_sub) ? sc.per_capita_hazards[r_idx] : h_sub
  ```
  (Use `h_chk` for `vars` and `_linear_factor_in(h_chk, sps[c_sp])`, and run under `_SYMBOLICS_LOCK`.)

---

## Medium

### 4. Discrete `:markov` (`hazard_mode = :exp_survival`) `carry_autonomous` and non-`:fresh` initial dwells apply `dwell_rounding = :round` instead of `:ceil`
- **Location:** `src/solvers/hybrid.jl:3002-3022` and `src/solvers/discrete.jl:304-308` (vs `src/solvers/discrete.jl:242-251`)
- **Failure mechanism:** Under `hazard_mode = :exp_survival`, `_sample_discrete_hop_int` (`discrete.jl:245-250`) **always** quantizes `:markov` dwells with `ceil(Int, τ_cont / dt - 1e-12)` so every step has exact geometric exit probability `1 - exp(-total_rate * dt)`, regardless of `dwell_rounding`. However:
  1. In `_carry_event_heap` (`hybrid.jl:3002-3022`), when `dwell_rounding === :round`, `:markov` residuals are de-quantized on `[max(0.0, rem_old - 0.5*dt), rem_old + 0.5*dt]` (shifted `+0.5*dt` above the true `ceil` bin `[max(0.0, rem_old - dt), rem_old]`) and re-quantized with `_quantize_dwell_to_grid(rem_new, dt, :round)`. For example, with `dt = 1.0` and `γ: 0.2 -> 0.05` (ratio `4.0`), every surviving occupant has `rem_old >= 1.0`, de-quantizes to `rem_cont >= 0.5`, rescales to `rem_new >= 2.0`, and rounds to `steps >= 2` — making step-1 exits after the intervention impossible (`P = 0` vs exact `1 - exp(-0.05) ≈ 0.0488`); conversely for `γ: 0.2 -> 0.5`, `P(steps = 1)` is inflated to `~0.476` vs exact `0.3935` (+21% bias).
  2. In `_sample_discrete_initial_hop_with_age` (`discrete.jl:307`), non-`:fresh` initial conditions (e.g. `:equilibrium`, `InitialHistory`, `GrowthAge`) on `:markov` under `:exp_survival` also pass `dwell_rounding` instead of `:ceil`, giving founders `P(exit in step 1) = 1 - exp(-1.5*γ*dt)` under `:round` instead of `1 - exp(-γ*dt)`.
- **Minimal fix:**
  - In `src/solvers/hybrid.jl:3002-3022` (`:markov` branch when `dt !== nothing`), unconditionally use the `ceil` bin `(max(0.0, rem_old - dt), max(dt, rem_old))` and re-quantize with `_quantize_dwell_to_grid(rem_new, dt, :ceil)`.
  - In `src/solvers/discrete.jl:307`, use `eff_rounding = spec.policy === :markov ? :ceil : dwell_rounding`.

### 5. `_het_mean_scale_for_rx` scales non-infection reactions and non-mass-action (`=>`) self-exits by `[infectivity]` mean
- **Location:** `src/convert.jl:963-1010`
- **Failure mechanism:** `_het_mean_scale_for_rx` computes `is_inf_rx` only inside the `sus_means[src] != 1.0` block (lines `965-988`) and never checks `is_inf_rx` or `si != src` in the `inf_means[si]` loop (lines `992-1009`). On a model with non-unit-mean `[infectivity]` on `I` converted via `ODEProblem(prob; allow_heterogeneity = true)` or `SDEProblem(prob; allow_heterogeneity = true)`:
  - A non-mass-action exponential self-exit `γ * I, I => R` (not replaced in `replaced_rx_idxs` because `pl.mode === :unchanged`) has `src == I` and `rx.rate_expr == γ * I`; line `1001` extracts `I` and multiplies the recovery rate by `E[ι]`, turning `γ` into `E[ι] * γ`.
  - Any non-infection reaction referencing `I` (e.g., `@role :mortality`, `@role :vaccination`, or demographic entry `b * I, 0 --> S`) is likewise scaled by `E[ι]`, disagreeing with `SellkeIndividual`/`SellkeHybrid` (`src/solvers/individual.jl:421`, where `!driven_rx_is_inf[k]` forces `het_rx_mode[k] = 0`, and autonomous exits/entries always use raw counts `u_counts`).
- **Minimal fix:** Compute `is_inf_rx` once at the top of `_het_mean_scale_for_rx` (false whenever `src === nothing` or `src in sc.autonomous` or non-infection role/no external-species dependence), and apply `inf_means[si]` only when `is_inf_rx && si != src`.

### 6. Untagged `with_sellke` metadata bypasses three Pass-2 guards in `_classify_params_impl`
- **Location:** `src/classify.jl:708-709, 932-947, 1153`
- **Failure mechanism:** Reactions in a plain Catalyst `@reaction_network` augmented with `with_sellke(...)` (`src/distributions.jl:1837-1925`) have `rx.misc === nothing` (no `:sellke_rx` tag), so `distributions.jl`, `diagnostics.jl`, and `stratify.jl` match them by `(source, dest)` pair as well as `rx_tag`. Three guards in `src/classify.jl` check **only** `rx_tag`:
  1. `classify.jl:932-947`: `active_tags` is empty for untagged Catalyst reactions, so an untagged `with_sellke` time-dependent `PassageSpec((p, t) -> ...; time_dependent = true)` (or untagged `ThresholdSpec`) fails `v.rx_tag in active_tags` and is **not** disqualified from Level-1 `:final_size` (where `final_size` silently evaluates at `t = 0` only).
  2. `classify.jl:1153`: For an untagged `with_sellke` `BranchSpec` with an infinite-mean branch distribution (e.g. `Pareto(0.5, 1.0)`), `rtag === nothing`, so the competing-exit loop fails to skip the branch reaction, falls through to line `1175` (`rv = _extract_const_float(sub_hs[r]) > 0`), and sets `has_finite_exit = true`, bypassing L1.7.
  3. `classify.jl:708-709` + `1153`: For an untagged `with_sellke` `BranchSpec` whose weights all evaluate to `0.0`, `is_zero_br` is `false`, so the Catalyst placeholder reaction is neither pruned nor skipped in L1.7; `classify` returns `:final_size`, while `compile_autonomous_exits` compiles the compartment as `:absorbing` (`τ = Inf`), causing `final_size` to accumulate `ΔΛ = Inf`.
- **Minimal fix:** Match untagged `with_sellke` specs by `(src_sym, dst_sym)` pair in addition to `rx_tag`:
  - At `classify.jl:668-709`: also collect `zero_branch_pairs = Set{Tuple{Symbol, Union{Symbol, Nothing}}}()` for `(v.source, d)` and treat `is_zero_br` as true when `(src_sym, dst_sym) in zero_branch_pairs`.
  - At `classify.jl:932-947`: also collect `active_pairs = Set{Tuple{Symbol, Union{Symbol, Nothing}}}()` over `active` reactions and check `(v.rx_tag in active_tags) || (v.source !== :_ && (v.source, v.dest) in active_pairs)`.
  - At `classify.jl:1153`: change to `if bspec_u !== nothing && ((rtag !== nothing && (rtag in bspec_u.rx_tags)) || (rtag === nothing && (d_sym in bspec_u.dests)))`.

### 7. Remaining unguarded `Symbolics` calls outside `_SYMBOLICS_LOCK` (multithreaded race hazard)
- **Location:**
  - `src/solvers/discrete.jl:1655` (`_build_discrete_prob_info` during intervention epochs inside `_simulate_discrete_wellmixed`)
  - `src/solvers/individual.jl:787-794` (`_analyze_donor_linearity`, called on every `save_transmission_tree = true` solve in `individual.jl:1600` and `discrete.jl:1447`)
  - `src/problem.jl:348` (`Base.getindex(sol::SellkeSolution, name::Symbol)` expands chained `@observables` via `Symbolics.substitute` outside `_SYMBOLICS_LOCK` and before checking `c.obs_evals`)
  - `src/diagnostics.jl:117` (`sellke_residuals` calls `_build_driven_exit_groups` directly instead of `_get_cached_driven_plan`, invoking `Symbolics.get_variables` outside `_SYMBOLICS_LOCK`)
  - `ext/SellkeReproductiveNumbersExt.jl:56, 75` (`_validate_ngm_support` calls `Sellke.Symbolics.substitute` outside `Sellke._SYMBOLICS_LOCK`)
  - `src/convert.jl:974, 999, 1281-1282, 1296, 1388, 1485` (`_lower_to_markov_system` runs `Symbolics` calls outside `_SYMBOLICS_LOCK` when invoked from `ODEProblem`/`SDEProblem`/`JumpProblem`/`to_pdmp_problem`)
- **Failure mechanism:** Symbolics.jl's global simplification/metadata caches are not thread-safe. Concurrent `Threads.@threads` / `EnsembleThreads()` solves (or post-processing calls) hitting any of these paths can race with other threads holding `_SYMBOLICS_LOCK`.
- **Minimal fix:**
  - `discrete.jl:1655`: replace `_build_discrete_prob_info(...)` with `_get_cached_discrete_prob_info(iv_rep, _get_cached_driven_plan(iv_rep, exit_grouping), exit_grouping)` (enforces `_SYMBOLICS_LOCK -> c.lock` and caches per epoch).
  - `individual.jl:774`: wrap `_analyze_donor_linearity` in `Base.@lock _SYMBOLICS_LOCK` (or cache on `report.cache` with `_SYMBOLICS_LOCK -> c.lock`).
  - `problem.jl:344-366`: move the `rhs_expanded` `Symbolics.substitute` loop inside `if f_ip === nothing` -> `Base.@lock _SYMBOLICS_LOCK` (and after the double-checked `existing !== nothing` check).
  - `diagnostics.jl:117`: use `plan = _get_cached_driven_plan(report, sol.prob.exit_grouping)` instead of `_build_driven_exit_groups(...)`.
  - `ext/SellkeReproductiveNumbersExt.jl:56, 75` and `convert.jl:_lower_to_markov_system`: wrap the `Symbolics` operations in `Base.@lock Sellke._SYMBOLICS_LOCK`.

---

## Low

### 8. `loglikelihood_sellke_path` merges distinct `:role` driven groups sharing net stoichiometry, breaking parity with `loglikelihood_jump_path`
- **Location:** `src/diagnostics.jl:999-1017` (vs `src/diagnostics.jl:298-307` and docstring `src/diagnostics.jl:943-946`)
- **Failure mechanism:** `loglikelihood_jump_path` (`diagnostics.jl:298-307`) builds `grouped_map` from `plan.groups` (respecting `exit_grouping = :role`), whereas `loglikelihood_sellke_path` (`diagnostics.jl:999-1017`) buckets all `non_auto_rxs` purely by `(src, net)`. On a pure Markov model with both transmission `β, S + I --> 2I` (group 1, `:infection`) and spontaneous import `ϵ, S --> I` (group 2, `:other`), `SellkeIndividual` records distinct reaction IDs in `sol.events`, so `loglikelihood_jump_path` scores `log(β*S*I)` vs `log(ϵ*S)` while `loglikelihood_sellke_path` scores `log(β*S*I + ϵ*S)` for both. Thus `loglikelihood_jump_path(sol) - loglikelihood_sellke_path(sol)` is no longer the parameter-independent combinatorial constant promised by the docstring, and their parameter gradients disagree.
- **Minimal fix:** Include the reaction's `:role` group key (`:infection` vs `:other` / individual reaction id when `exit_grouping === :role`, matching `_build_driven_exit_groups`) in the `net_buckets` key at `src/diagnostics.jl:1004` so reactions in distinct `:role` groups are not merged while still handling zero-pruned reactions within the same infection group.

### 9. `SellkeReproductiveNumbersExt` skips all-zero-weight `@branch` compartments (`policy === :absorbing`), allowing `0/0 = NaN` in `prob.system`
- **Location:** `ext/SellkeReproductiveNumbersExt.jl:42`
- **Failure mechanism:** When a `@sellke_network` `@branch` block has all branch weights set to `0.0`, `compile_autonomous_exits` compiles the compartment as `policy === :absorbing`, so `_validate_ngm_support` hits `spec.policy === :absorbing && continue` at line `42` and forwards `prob.system` directly to `ReproductiveNumbers.next_generation_matrix` / `basic_reproduction_number`. In `prob.system`, however, the lowered Catalyst placeholder rates `w_k / (∑ w_j * mean_j)` evaluate to `0 / 0 = NaN`.
- **Minimal fix:** When `spec.policy === :absorbing`, check whether `ad.system_metadata` has a `BranchSpec` for `ad.species_names[u_idx]` (or check that all structural Catalyst rates on `u_idx` evaluate finitely) and throw an informative `ArgumentError` if all branch weights are zero.

---

## Performance

### 1. `_gamma_logq_ad` (`a > 400`) performs 4 unnecessary `SpecialFunctions.gamma_inc` calls during scale-only AD
- **Location:** `src/diagnostics.jl:406-415`
- **Mechanism:** Whenever `a_primal > 400.0` and `q0 > 1e-250`, lines `407-413` unconditionally execute 4 additional `SpecialFunctions.gamma_inc(a_primal ± h, z_primal, 0)` calls for the Richardson derivative `df_da`, even when `a` is a plain `Float64` or `Integer` (so `aa - T(a_primal) === zero(T)` and `df_da` is multiplied by `0`). For fixed-shape Gamma/Erlang inference differentiating only w.r.t. scale `θ` (e.g. `Gamma(500, θ)`), this does 5× more `gamma_inc` work than necessary.
- **Minimal fix:** Check `if a isa Float64 || a isa Integer` (or `aa === T(a_primal)`) right after computing `df_dz` at line `405` and immediately return `T(logq0) + T(df_dz) * (zz - T(z_primal))` without evaluating `qp1, qm1, qp2, qm2`.

### 2. Uncached `_build_discrete_prob_info` runs Symbolics on every trajectory at every intervention epoch
- **Location:** `src/solvers/discrete.jl:1654-1656`
- **Mechanism:** In `SellkeDiscrete(hazard_mode = :probability)` ensembles with parameter interventions, line `1655` calls `_build_discrete_prob_info(adapted, sc, driven_rx_list, cur_pvals)` directly on every replicate at every intervention epoch, repeatedly invoking `Symbolics.substitute`, `Symbolics.get_variables`, and `Symbolics.derivative`.
- **Minimal fix:** Reuse `_get_cached_discrete_prob_info(iv_rep, _get_cached_driven_plan(iv_rep, exit_grouping), exit_grouping)` (also resolves the thread-safety issue in Medium #7).

### 3. `sol[:obs]` re-runs `Symbolics.substitute` on every lookup even on `c.obs_evals` cache hits
- **Location:** `src/problem.jl:344-365`
- **Mechanism:** For any `@observables` entry with `eq_idx > 1`, `Base.getindex(sol::SellkeSolution, name::Symbol)` constructs `sub_obs` and runs the `Symbolics.substitute` loop at lines `345-352` unconditionally **before** checking the compiled evaluator cache `c.obs_evals` at lines `361-364`.
- **Minimal fix:** Check `c.obs_evals` first and perform `rhs_expanded` substitution only inside the cache-miss branch under `_SYMBOLICS_LOCK` (also fixes the thread-safety issue in Medium #7).

### 4. `_analyze_donor_linearity` re-runs symbolic differentiation on every trajectory when `save_transmission_tree = true`
- **Location:** `src/solvers/individual.jl:774, 1600` and `src/solvers/discrete.jl:1447`
- **Mechanism:** Every `solve(prob, ...; save_transmission_tree = true)` call invokes `_analyze_donor_linearity`, executing `Symbolics.substitute`, `Symbolics.get_variables`, and `_linear_factor_in` (`Symbolics.derivative`) per trajectory even across identical-report ensembles.
- **Minimal fix:** Cache the `(ok_lin, rx_donor_sp, why)` result in `report.cache` keyed by `exit_grouping` under `_SYMBOLICS_LOCK -> c.lock`.
