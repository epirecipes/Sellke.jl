## Critical

### C-1. `MethodError` crash calling 5-argument `_sample_inactive_initial_age` with 7 arguments on driven compartments carrying `@infectivity` kernels (Round 17 `HEAD` regression)
- **Locations:** `src/solvers/hybrid.jl:4439`, `src/solvers/discrete.jl:1949` (definition at `src/solvers/hybrid.jl:746-747`).
- **Code trace:** `_sample_inactive_initial_age` has a single method in the codebase:
  `function _sample_inactive_initial_age(noise::AbstractSellkeNoise, ic, sp_name::Symbol, occ_idx::Int, entity_id::UInt64)::Float64` (`src/solvers/hybrid.jl:746-747`).
  Round 17 added two call sites initializing `driven_inf_age` for driven species carrying `@infectivity` kernels (`has_kernel && _has_kernel(kernel_vec, d_sp)`), and both pass **7 arguments** (with extra trailing `d_sp, t0`):
  - `src/solvers/hybrid.jl:4439`: `_sample_inactive_initial_age(noise, initial_condition, adapted.species_names[d_sp], ag, eid_ag, d_sp, t0)`
  - `src/solvers/discrete.jl:1949`: `_sample_inactive_initial_age(noise, initial_condition, adapted.species_names[d_sp], ag, eid_ag, d_sp, t0)`
  By contrast, the sibling autonomous call sites at `src/solvers/hybrid.jl:4485` and `src/solvers/discrete.jl:2057` pass the correct 5 arguments.
- **Minimal trigger:** Any model where a driven compartment `I` carries `@infectivity I(a) = exp(-a)` (e.g., `β, S + I --> 2I; γ*(1 + 0.1*cos(t)), I --> R`, making `I` driven by time-dependent recovery, or `I` with `@flow`/`ThresholdSpec`) with `u0 = [:S => 50, :I => 2, :R => 0]`, solved with `SellkeHybrid()` or `SellkeDiscrete()`.
- **Expected vs. actual:** Should sample each initial driven infective's age using the 5-argument helper and run cleanly. Actually throws `MethodError: no method matching _sample_inactive_initial_age(..., ::Int64, ::Float64)` during solver initialization.
- **Minimal surgical fix:** Remove the extra `, d_sp, t0` arguments at `src/solvers/hybrid.jl:4439` and `src/solvers/discrete.jl:1949`.

### C-2. `MethodError: getindex(::Vector{Symbol}, ::Nothing)` crash in `classify_params` on pure counter-increment reactions (Round 17 `HEAD` regression)
- **Locations:** `src/classify.jl:1021` (triggered by `src/classify.jl:414-418`).
- **Code trace:** Round 17 added `src/classify.jl:414-418` to classify pure counter-increment reactions (e.g. `θ, I --> I + Tests` where `Tests` is tagged `[sellke_species = :counter]` or passed via `counter_species = [:Tests]`) as `rx_kinds[r] = :entry; rx_sources[r] = nothing; rx_dests[r] = nothing`.
  In Pass 2 (`src/classify.jl:963-1022`), because `sc.reaction_kinds[r] == :entry` and `dst = sc.reaction_dests[r] === nothing`, `proved_shed` stays `false`, and line 1021 unconditionally indexes `sp_names[sc.reaction_dests[r]]`:
  `push!(reasons, "L1.1: active entry reaction \`$(rx.id)\` (\`$(rx.rate_expr)\` -> \`$(sp_names[sc.reaction_dests[r]])\`) violates closed population.")`
  (The Round 17 test at `test/test_review_v17_regressions.jl:142-148` did not hit this because `Tests` was not tagged as a counter species, leaving `rx_dests[r] == 4`.)
  Repo-wide grep of `reaction_dests[` confirms `src/classify.jl:1021` is the sole unguarded indexing site.
- **Minimal trigger:**
  ```julia
  rn = @sellke_network begin
      β, S + I --> 2I
      γ, I --> R
      θ, I --> I + Tests
  end
  classify(rn, [:β => 0.01, :γ => 0.2, :θ => 0.5]; counter_species = [:Tests])
  ```
- **Expected vs. actual:** Should classify the reaction cleanly (reporting `:trajectory` with a readable L1.1 reason, or treating pure counter increments as non-population-altering). Actually crashes with `MethodError: no method matching getindex(::Vector{Symbol}, ::Nothing)`.
- **Minimal surgical fix:** At `src/classify.jl:1021`, guard `dst = sc.reaction_dests[r]` when formatting the reason string (`dst_lbl = dst === nothing ? :counter : sp_names[dst]`).

---

## High

### H-1. `SellkeDiscrete` `u_eff` floating-point dust recomputation omits `pending_auto_events` and `deferred_partial`, zeroing out newly arrived or deferred infectives (Round 17 `HEAD` regression)
- **Location:** `src/solvers/discrete.jl:1569-1586`.
- **Code trace:** In `_discrete_step_wellmixed!`:
  - Step 2 (lines 1368 and 1507) and Step 3 (line 1607) add each newly entering infective's `ι` to `u_eff[dest]` immediately, while pushing its `_AutoEvent` onto `pending_auto_events` (not pushed to `event_heap` until line 1723-1725).
  - On a partial final step (`is_partial_final`), autonomous exits popped from `event_heap` with `ev.raw_time > t_end + tol_t` are parked in `deferred_partial` (line 1554) and not restored to `event_heap` until line 1649-1653.
  - When an exiting infective in Step 3 leaves `0.0 < u_eff_new <= 1e-12 * max(1.0, ev.infectivity)`, lines 1573-1583 recompute `u_eff[ev.src_u]` by summing only `event_heap.valtree`, `absorbing_occ[ev.src_u]`, and `driven_inf_weights[ev.src_u]`. Any infective sitting in `pending_auto_events` or `deferred_partial` is excluded, overwriting `u_eff[ev.src_u]` with `0.0` (or too small a value) and permanently losing their infectivity contribution for all subsequent steps!
- **Minimal trigger:** SIR model with `[infectivity = DiscreteNonParametric([1e-13, 1.0], [0.5, 0.5])]` solved with `SellkeDiscrete(dt = 0.5)` where a founder with `ι = 1.0` recovers in the same step that a newly infected individual with `ι = 1e-13` enters `I` (placed in `pending_auto_events`), leaving `u_eff_new = 1e-13 <= 1e-12 * 1.0`.
- **Expected vs. actual:** `u_eff[I]` should remain `1e-13` (preserving the newly arrived infective's hazard). Actually recomputed from `event_heap` alone as `0.0`, silently suppressing all downstream transmission from that individual.
- **Minimal surgical fix:** In the recomputation block at `src/solvers/discrete.jl:1573-1583`, also sum `ev_p.infectivity` over `ev_p in pending_auto_events` with `ev_p.src_u == ev.src_u`, and (when `deferred_partial !== nothing`) `ev_d.infectivity` over `ev_d in deferred_partial` with `ev_d.src_u == ev.src_u`.

### H-2. `_analyze_donor_linearity` Round 17 guard for driven progression leaving an already-infected compartment is bypassed under default `exit_grouping = :role` (Round 17 `HEAD` incomplete fix)
- **Locations:** `src/solvers/individual.jl:1034-1064`, `src/solvers/individual.jl:1956-1965`, `src/solvers/discrete.jl:1966-1975`.
- **Code trace:** Suppose `E` is driven (e.g., `β1, S + I --> E + I; β2, E + I --> 2I; σ, E --> I; γ, I --> R`). Under default `exit_grouping = :role`, `σ, E --> I` has no infectious species in its rate and is placed in a non-infection exit group (`grp.is_infection_group == false`), and `_is_driven_rx_infection(sc, adapted, r_idx)` returns `false`.
  In `_analyze_donor_linearity` (`src/solvers/individual.jl:1036`):
  `(grp.is_infection_group || _is_driven_rx_infection(sc, adapted, r_idx)) || continue`
  immediately skips `σ, E --> I`, so the Round 17 guard at line 1046 (`if grp.src_sp in inf_dest_species`) is **never reached**! `_analyze_donor_linearity` returns `(true, rx_donor_sp, "")`.
  Then `src/solvers/individual.jl:1962` and `src/solvers/discrete.jl:1972` fill `rx_donor_sp[σ, E --> I] = 0` (external import) for any unmapped reaction entering `inf_dest_species`, causing every `S -> E -> I` progression to be recorded in `TransmissionTree` as a spurious external import (`infector = 0`) instead of raising an `ArgumentError`.
- **Minimal trigger:**
  ```julia
  rn = @sellke_network begin
      β1, S + I --> E + I
      β2, E + I --> 2I
      σ, E --> I
      γ, I --> R
  end
  prob = SellkeProblem(rn, [:S => 40, :E => 0, :I => 2, :R => 0], (0.0, 20.0),
                       [:β1 => 0.02, :β2 => 0.01, :σ => 0.5, :γ => 0.2])
  sol = solve(prob, SellkeIndividual(); save_transmission_tree = true)
  ```
- **Expected vs. actual:** Should reject with `ArgumentError` (per the Round 17 contract at line 1047) because `E` is a driven compartment with spontaneous progression into `I`. Actually succeeds and silently corrupts `sol.transmission_tree` by logging progressed `E -> I` cases as external imports (`infector == 0`).
- **Minimal surgical fix:** In `_analyze_donor_linearity` (`src/solvers/individual.jl:1035-1037`), before the `|| continue` filter, check whether `grp.src_sp in inf_dest_species` and the reaction `r_idx` enters a non-`nothing` autonomous/infected destination (or has empty `auto_deps` and `sc.reaction_dests[r_idx] in inf_dest_species`), and immediately return `(false, rx_donor_sp, "TransmissionTree does not support driven progression reaction ...")`.

### H-3. `_compute_closed_noninf_scc` marks transient cycles with outgoing escapes to sink cycles as closed SCCs, returning `Inf` severity for transient compartments and all mutually exclusive sink cycles (Round 17 `HEAD` regression)
- **Locations:** `src/solvers/final_size.jl:332-373` (consumed at `src/solvers/final_size.jl:177-182`).
- **Code trace:** `_compute_closed_noninf_scc` builds `fwd` over non-`can_reach_inf_or_abs` autonomous nodes and runs a forward BFS `q` starting from `fwd[u_idx]`. Line 368 checks only `if vis[u_idx]`, and if so assigns `closed_scc[u_idx] = q`.
  `vis[u_idx]` only proves `u_idx` lies on *some* cycle; it does **not** prove that `q` is a **closed (sink/bottom) SCC** (i.e., that every `v in q` can reach `u_idx` back).
  If `R1 <--> R2` is a transient cycle with escapes `R1 --> R3` (`R3 <--> R4`) and `R1 --> R5` (`R5 <--> R6`), all non-infectious and unable to reach infectious/absorbing states, then for `u_idx = R1`, `q = [R2, R3, R5, R1, R4, R6]` and `vis[R1] == true`. When an individual enters `R1`, `src/solvers/final_size.jl:177-182` immediately breaks and sets `raw_sev[s] = eff_sev[s] = Inf` for **all 6 species** — even though:
  1. `R1` and `R2` are transient (finite total sojourn time a.s.!), and
  2. an individual can only ever trap in *either* `{R3, R4}` *or* `{R5, R6}`, never both.
- **Minimal trigger:**
  ```julia
  rn = @sellke_network begin
      β, S + I --> 2I
      γ, I --> R1
      a, R1 --> R2; b, R2 --> R1
      c1, R1 --> R3; d1, R3 --> R4; e1, R4 --> R3
      c2, R1 --> R5; d2, R5 --> R6; e2, R6 --> R5
  end
  res = final_size(rn, [:S => 10, :I => 1, :R1 => 0, :R2 => 0, :R3 => 0, :R4 => 0, :R5 => 0, :R6 => 0],
                   [:β => 0.1, :γ => 0.5, :a => 1.0, :b => 1.0, :c1 => 1.0, :d1 => 1.0, :e1 => 1.0, :c2 => 1.0, :d2 => 1.0, :e2 => 1.0])
  ```
- **Expected vs. actual:** `R1` and `R2` should have finite cumulative severities, and for a single case only one of `{R3, R4}` or `{R5, R6}` should have `Inf` severity (the other `0.0`). Actually all of `R1, R2, R3, R4, R5, R6` are set to `Inf`.
- **Minimal surgical fix:** In `_compute_closed_noninf_scc` (`src/solvers/final_size.jl:332-373`), also build reverse adjacency `rev` on the same non-`can_reach_inf_or_abs` subgraph; after the forward BFS collects `q` with `vis[u_idx] == true`, run a backward BFS from `u_idx` along `rev` (`rev_vis`) and set `closed_scc[u_idx] = q` **only if** `all(v -> rev_vis[v], q)` (equivalently, `q` has no edge escaping the SCC of `u_idx`). Transient cycles then continue hopping normally until they enter a true bottom SCC.

### H-4. `_prior_interval_mass_and_sample` corrupts `posterior_beta` weights/samples for `LocationScale` wrapping discrete non-integer distributions and extreme-tail `Truncated` priors (Round 17 `HEAD` regression)
- **Locations:** `src/solvers/final_size.jl:1296-1307` (`Truncated`) and `src/solvers/final_size.jl:1308-1334` (`LocationScale`).
- **Code trace:**
  1. **`LocationScale` (`src/solvers/final_size.jl:1311-1334`):** When `σ_ls > 0`, lines 1316-1317 widen the query interval in base coordinates to `lo_s = a_raw - tol_a` and `hi_s = b_raw + tol_b` (`tol = 16*eps`). The integer-lattice tightening loop (lines 1320-1331) is skipped whenever `prior.ρ` is `DiscreteNonParametric`, `MixtureModel`, `LocationScale`, `Censored`, or `Truncated`. Consequently, an atom sitting **exactly at the exclusive upper bound `hi`** (e.g. `1.0 + 2.0 * DiscreteNonParametric([0.0, 1.0, 2.0], [0.2, 0.5, 0.3])` queried on `[1.0, 3.0)` so `b_raw = 1.0 < hi_s = 1.0 + 16*eps`) is erroneously **included** in `[lo, hi)`, inflating importance weights (double-counting the boundary atom across `[1.0, 3.0)` and `[3.0, Inf)`) and returning out-of-interval samples `s == hi`!
  2. **`Truncated` (`src/solvers/final_size.jl:1304-1307`):** When `0.0 < tp <= 1e-200` (e.g., `truncated(Normal(0, 1), 35.0, Inf)` where `tp ≈ 1.12e-268`), `w_u` is computed as a subnormal/small positive number `~1e-268 > 0.0`, and line 1307 returns `(1.0, clamp(s_u, lo_t, hi_t))` unconditionally instead of `w_u / tp`. Every nonempty subinterval `[35.0, 35.01)`, `[35.01, 35.02)`, etc. gets weight `1.0` instead of its true conditional probability, invalidating `posterior_beta` importance weighting.
- **Minimal triggers:**
  - `LocationScale`: `posterior_beta` (or `_prior_interval_mass_and_sample`) with `prior = 1.0 + 2.0 * DiscreteNonParametric([0.0, 1.0, 2.0], [0.2, 0.5, 0.3])` on `[1.0, 3.0)` vs `[3.0, Inf)`.
  - `Truncated`: `_prior_interval_mass_and_sample(truncated(Normal(0.0, 1.0), 35.0, Inf), 35.0, 35.01, 0.5)` and `[35.01, Inf)`.
- **Expected vs. actual:** For `LocationScale` on `[1.0, 3.0)`, mass should be `0.2` (atom `0.0 -> 1.0` only); actual mass is `0.7` (erroneously includes atom `1.0 -> 3.0`, making `[1.0, 3.0) + [3.0, Inf)` sum to `1.5`). For `Truncated(Normal(0,1), 35, Inf)`, weights on `[35.0, 35.01)` and `[35.01, Inf)` should sum to `1.0`; actually both return `1.0` (sum `2.0`).
- **Minimal surgical fix:**
  - For `LocationScale` (`src/solvers/final_size.jl:1311-1334`): Only apply `tol_a`/`tol_b` widening inside the integer-lattice branch (which immediately tightens with exact `μ_ls + σ_ls * k < lo` / `>= hi` comparisons). For general `DiscreteNonParametric`/`MixtureModel`/`LocationScale`/`Censored`/`Truncated` bases, pass exact `a_raw` and `b_raw` (using `prevfloat`/`nextfloat` only if needed to satisfy `μ_ls + σ_ls * x >= lo` and `μ_ls + σ_ls * x < hi`, or for `DiscreteNonParametric` filter support points directly by `lo <= μ_ls + σ_ls * x < hi`).
  - For `Truncated` (`src/solvers/final_size.jl:1304-1307`): Divide `w_u / tp` whenever `tp > 0.0` (only falling back to `1.0` if `tp == 0.0`, or preferably computing `exp(log_w_u - log_tp)` when `tp` underflows to `0.0`).

### H-5. Intervention-touched zero parameter inside a composite rate expression leaves species misclassified as autonomous when interventions are passed on `SellkeHybrid` / `SellkeDiscrete`
- **Locations:** `src/solvers/hybrid.jl:4301`, `src/solvers/discrete.jl:1854`.
- **Code trace:** Both `SellkeHybrid` and `SellkeDiscrete` collect `iv_touched_params` from `alg.interventions`, then decide whether to reclassify the initial `report` with `keep_params = iv_touched_params`:
  ```julia
  elseif !isempty(iv_touched_params) && !isempty(report.pruned_reactions)
      active_report = _get_cached_iv_epoch_report(report, report.param_values, iv_touched_params)
  ```
  Consider `β_imp + β * I, S --> I; γ, I --> R` initialized with `β_imp => 0.01, β => 0.0, γ => 0.2`, where an intervention turns `β => 0.5` ON at `t = 5.0` passed via `SellkeHybrid(interventions = [ScheduledIntervention(5.0, [:β => 0.5])])` (or `SellkeDiscrete(...)`).
  Because `β_imp > 0`, `S --> I` is **not pruned** (`isempty(report.pruned_reactions) == true`). Therefore `active_report` is NOT reclassified with `keep_params = Set([:β])`. Under `report`, `β * I` simplified to `0`, so `S --> I` looked purely spontaneous (`β_imp`) and `S` was classified as **autonomous** (`active_driven = Int[]`). At `t = 5.0`, `S` has no driven structures initialized (`active_driven` is fixed from `active_report`), so turning `β => 0.5` ON never drives infection from `I` (and `S` agents remain in autonomous `event_heap` / `absorbing_occ` instead of Sellke driven pools).
- **Minimal trigger:**
  ```julia
  rn = @sellke_network begin
      β_imp + β * I, S --> I
      γ, I --> R
  end
  prob = SellkeProblem(rn, [:S => 50, :I => 5, :R => 0], (0.0, 20.0),
                       [:β_imp => 0.001, :β => 0.0, :γ => 0.2])
  sol = solve(prob, SellkeHybrid(interventions = [ScheduledIntervention(5.0, [:β => 0.5])]))
  ```
- **Expected vs. actual:** `S` should be classified as driven from `t = 0` (matching `SellkeProblem(...; interventions = ...)` which always passes `keep_params` at `src/problem.jl:180`), and `β = 0.5` should trigger a large epidemic after `t = 5.0`. Actually `S` stays autonomous throughout the run and ignores `β * I`.
- **Minimal surgical fix:** Change `elseif !isempty(iv_touched_params) && !isempty(report.pruned_reactions)` to `elseif !isempty(iv_touched_params)` at both `src/solvers/hybrid.jl:4301` and `src/solvers/discrete.jl:1854` (`_get_cached_iv_epoch_report` already caches the result).

### H-6. `_carry_event_heap` for `:composite` external competing clocks omits `_find_rx_enable_time` for clocks enabled after `t_birth` (Round 17 missed sibling)
- **Location:** `src/solvers/hybrid.jl:3819-3843` (sibling fixed in Round 17 at `src/solvers/hybrid.jl:3713-3743`).
- **Code trace:** In Round 17, the `:competing || :markov` branch of `_carry_event_heap` (`src/solvers/hybrid.jl:3713-3743`) was fixed to call `t_en_k = _find_rx_enable_time(epoch_specs, epoch_times, ev_ep, ev.src_u, rx_k, t_birth)` so that an exit clock enabled at `t_en_k > t_birth` (e.g., `off -> on` at `t_1` then modified at `t_2` with `carry_autonomous = true`) uses its true clock age `a_k = max(0.0, t_iv - t_en_k)` and elapsed sojourn `τ_k = max(a_k, ev.raw_time - t_en_k)`, and returns `(t_en_k - t_birth) + carried_τ`.
  The `:composite` external-clock loop immediately below (`src/solvers/hybrid.jl:3819-3843`) was missed:
  - Line 3825 calls `_carry_dist_eval(d_old_k, d_new_k, a, τ_old_exact, ...)` using `a = t_iv - t_birth` and `τ_old_exact = ev.raw_time - t_birth` instead of `a_k` and `τ_k`.
  - Lines 3832-3837 call `_has_surv_ge` / `sample_conditional_residual` / `_carry_dist_eval` using `a` and `τ_old_exact` instead of `a_k` and `age_win_k = max(0.0, ev.raw_time - t_en_k)`.
  - Additionally, line 3823 evaluates `_find_rx_dist_at(old_sp, rx_k, t_birth)` at `t_birth` rather than `t_en_k` when `rx_k` is time-dependent.
- **Minimal trigger:** Autonomous compartment `I` with `@branch` (e.g., `I --> R` vs `I --> H`) plus an external competing exit `μ, I --> D ~ Weibull(2.0, θ)` starting at `μ = 0.0`, enabled at `t = 2.0` (`μ => 1.0`), then modified at `t = 4.0` (`θ => 5.0`) with `carry_autonomous = true` for a founder entering at `t = 0.0`.
- **Expected vs. actual:** At `t = 4.0`, the external clock `I --> D` has age `a_k = 4.0 - 2.0 = 2.0`, and carrying should map `τ_k = ev.raw_time - 2.0` from `d_old_k` to `d_new_k` anchored at `t_en_k = 2.0`. Actually it passes age `a = 4.0` and `τ_old_exact = ev.raw_time`, biasing carried residual times (and violating quantile/survival conditioning when `d_old_k` is non-exponential or bounded).
- **Minimal surgical fix:** Mirror `src/solvers/hybrid.jl:3714-3743` inside the `:composite` external-clock loop (`src/solvers/hybrid.jl:3819-3843`), computing `t_en_k = _find_rx_enable_time(epoch_specs, epoch_times, ev_ep, ev.src_u, rx_k, t_birth)`, `a_k = max(0.0, t_iv - t_en_k)`, `age_win_k = max(0.0, ev.raw_time - t_en_k)`, and adding `(t_en_k - t_birth)` to the carried time.

---

## Medium

### M-1. `_reactivate_or_carry_absorbing_occ!` resets `best_was_cured = false` after curing a chronic `@branch` arm, clobbering `enter_time` and `init_age` (Round 17 `HEAD` regression)
- **Locations:** `src/solvers/hybrid.jl:3992-4001`, `src/solvers/hybrid.jl:4025`, `src/solvers/hybrid.jl:4067-4068`.
- **Code trace:** Section 1 (`src/solvers/hybrid.jl:3992-4001`) handles a chronic `@branch` arm cured by an intervention (using `_carry_cured_chronic_dwell` conditioned on the occupant's true age `a_cur = max(0.0, t_cur - t_birth)`). However, `best_was_cured = false` is declared and initialized at line 4025 — **after** Section 1! Thus if the cured `@branch` arm wins `best_τ` (and is not beaten by an external exit in Section 2), `best_was_cured` is `false`, so lines 4067-4068 set:
  `ent_new = best_was_cured ? t_ent_a : t_cur` (`t_cur` instead of `t_ent_a`)
  `init_new = best_was_cured ? init_a : 0.0` (`0.0` instead of `init_a`).
  Any subsequent intervention carrying this occupant, or any `@infectivity` kernel evaluating age `t - ent_new + init_new`, then sees a reset age `0` at `t_cur` instead of the occupant's true compartment entry age.
- **Minimal trigger:** Autonomous compartment `I` with a `@branch` arm having a `MixtureModel([Weibull(2, 3), Dirac(Inf)], [0.5, 0.5])` (or parameter-dependent chronic weight `p_inf`) cured at `t = 5.0` by lowering `p_inf` to `0.0`, followed by either a second intervention at `t = 7.0` with `carry_autonomous = true` or an `@infectivity I(a)` kernel.
- **Expected vs. actual:** `ent_new` and `init_new` should preserve `t_ent_a` and `init_a`. Actually reset to `t_cur` and `0.0`.
- **Minimal surgical fix:** Move `best_was_cured = false` above line 3969 (alongside `best_τ = Inf`), and set `best_was_cured = true` inside lines 3996-4000 when `τ_b < best_τ`.

### M-2. Wrong `fired_rx` logged in `EventLedger` when multiple driven reactions share the same net stoichiometry (whole-class Round 17 missed sibling of `src/solvers/hybrid.jl:2985-2998`)
- **Locations:**
  - `src/solvers/individual.jl:1531`
  - `src/solvers/order_stat.jl:288`
  - `src/solvers/discrete.jl:1328` (`:lazy_ord` branch) and `src/solvers/discrete.jl:1467` (`:per_agent` branch)
- **Code trace:** When multiple driven reactions out of `S` share the same net stoichiometry (e.g., `β1, S + I1 --> I1 + I` and `β2, S + I2 --> I2 + I`), they are merged into a single outcome group `grp.outcome_rx_groups[out_idx]`. Round 17 fixed `src/solvers/hybrid.jl:2985-2998` to draw `fired_rx` proportionally to each reaction's instantaneous hazard `h_buf[rpos[local_ri]]` when `length(rxs_oi) > 1`.
  All four sibling sites still hardcode:
  `fired_rx = grp.rx_idxs[grp.outcome_rx_groups[out_idx][1]]`
  (Even in `individual.jl:1540-1552` and `discrete.jl:1336-1348, 1475-1487`, when `track_tree` draws `chosen_r`, `fired_rx` is never updated from `chosen_r`, and without `track_tree` no proportional draw happens at all.)
  If `I1 == 0` and `I2 > 0`, `EventLedger` records reaction #1 (`S + I1 --> I1 + I`) firing at a time when its propensity is `0.0` (causing downstream path log-likelihood evaluation `loglikelihood_sellke_path` to return `-Inf`).
- **Minimal trigger:**
  ```julia
  rn = @sellke_network begin
      β1, S + I1 --> I1 + I2
      β2, S + I2 --> 2I2
      γ1, I1 --> R
      γ2, I2 --> R
  end
  prob = SellkeProblem(rn, [:S => 30, :I1 => 0, :I2 => 3, :R => 0], (0.0, 20.0),
                       [:β1 => 0.05, :β2 => 0.05, :γ1 => 0.2, :γ2 => 0.2])
  sol = solve(prob, SellkeIndividual(); save_events = true) # also SellkeOrderStat(), SellkeDiscrete()
  ```
- **Expected vs. actual:** Every infection event while `I1 == 0` must log reaction #2 (`S + I2 --> 2I2`), never reaction #1 (`S + I1 --> I1 + I2`). Actually all four sites unconditionally log reaction #1.
- **Minimal surgical fix:** Match `src/solvers/hybrid.jl:2985-2998` at all four sites (`individual.jl:1531`, `order_stat.jl:288`, `discrete.jl:1328`, `discrete.jl:1467`): when `save_events` (or `track_tree`) and `length(rxs_oi) > 1`, evaluate/read per-reaction hazards `h_buf[rpos[local_ri]]` and draw `fired_rx` proportionally (reusing `chosen_r` when `track_tree` is enabled).

### M-3. Floating-point cancellation dust in `u_eff` / `λ_in` / `I_eff_*` causes phantom infections when a zero-infectivity individual remains, plus missing post-zero-duration-drain household reset (whole-class Round 17 missed sibling)
- **Locations:**
  - `src/solvers/individual.jl:1508, 1653` (`u_eff`)
  - `src/solvers/order_stat.jl:333` (`u_eff`)
  - `src/solvers/hybrid.jl:864, 883, 2959, 3154` (`u_eff`)
  - `src/solvers/discrete.jl:696, 730, 939, 1309, 1448` (`u_eff`), `src/solvers/discrete.jl:3712-3713, 3976-3977` (`I_eff_hh_by_c`, `I_eff_tot_by_c`), and `src/solvers/discrete.jl:4103-4192` (`I_eff_hh`, `I_eff_tot`, `I_eff_hh_by_c`, `I_eff_tot_by_c` in end-of-step zero-duration drain, which runs **after** the `if isempty(active_hhs_vec)` reset at line 4103!)
  - `src/solvers/network.jl:447, 523-524, 726` (`inf_nb_count` counts `ι == 0` neighbors, retaining `λ_in` dust) and `src/solvers/network.jl:1260-1263` (`I_eff_hh`, `I_eff_tot`, `I_eff_hh_by_c`, `I_eff_tot_by_c`)
- **Code trace:** Round 17 added cancellation-dust recomputation at `discrete.jl:1570`, `discrete.jl:3715`, and `discrete.jl:3979`, but missed the remaining subtraction sites across the solvers:
  1. When infectives have `DiscreteNonParametric([0.0, 0.1, 0.2], ...)` and two infectives with `ι = 0.1, 0.2` exit while one with `ι = 0.0` remains (`u[I] == 1 > 0`), `0.0 + 0.1 + 0.2 - 0.1 - 0.2 == 5.55e-17 > 0.0`. Because `u[I] > 0`, `u_eff[I]` (or `I_eff_hh`/`I_eff_tot` in `network.jl` / `discrete.jl:4141-4142`, or `λ_in[nb]` in `network.jl` because `inf_nb_count` incremented for `ι == 0`) stays at `5.55e-17`. On `tspan = (0.0, Inf)`, a susceptible with finite threshold `Q` suffers a phantom infection at `t ≈ 1e16`.
  2. In `src/solvers/discrete.jl:4103-4192`, `if isempty(active_hhs_vec) I_eff_tot = 0.0; fill!(I_eff_tot_by_c, 0.0) end` executes *before* the end-of-step zero-duration drain (lines 4112-4192). If a `Dirac(0.0)` infective exits during that drain and empties `active_hhs_vec`, any floating-point dust in `I_eff_tot` is never cleared at line 4192 even with zero infectives remaining!
- **Minimal trigger:** SIR model with `[infectivity = DiscreteNonParametric([0.0, 0.1, 0.2], [1/3, 1/3, 1/3])]` on `tspan = (0.0, Inf)` (where a `ι = 0.0` infective has chronic/long dwell while `ι = 0.1` and `ι = 0.2` recover) solved with `SellkeIndividual()`, `SellkeOrderStat()`, `SellkeHybrid()`, `SellkeDiscrete()` (households with `Dirac(0.0)`), or `SellkeNetwork()` (network or households).
- **Expected vs. actual:** Effective infectious force should drop to exact `0.0` once all `ι > 0` infectives exit; epidemic must terminate with zero further infections. Actually `5.55e-17` dust persists and drives phantom infections on `tspan = (0.0, Inf)` (or skews multi-compartment donor weights in `I_eff_*_by_c`).
- **Minimal surgical fix:**
  1. In `src/solvers/network.jl:447, 523-524, 726`, only increment/decrement `inf_nb_count` when `w_edge * ι > 0.0` (matching `discrete.jl:2564, 3221`), and recompute `λ_in` / `I_eff_hh` / `I_eff_tot` / `I_eff_*_by_c` on `0 < val <= 1e-12 * max(1.0, sub)`.
  2. Apply the same dust-threshold exact recomputation at `individual.jl:1508,1653`, `order_stat.jl:333`, `hybrid.jl:864,883,2959,3154`, `discrete.jl:696,730,939,1309,1448,3712-3713,3976-3977,4139-4142`, and `network.jl:1260-1263`.
  3. Move (or repeat) the `if isempty(active_hhs_vec) I_eff_tot = 0.0; fill!(I_eff_tot_by_c, 0.0) end` reset after line 4192 in `src/solvers/discrete.jl`.

### M-4. Mismatched non-infection `sellke_role` set between `classify.jl` and `_NON_INFECTION_ROLES` breaks Level-1 `final_size` vs. `SellkeIndividual` parity (Round 17 `HEAD` inconsistency)
- **Locations:** `src/classify.jl:1037` vs. `src/solvers/individual.jl:82-85` (also referenced at `src/solvers/individual.jl:261, 485` and `src/diagnostics.jl:1772`).
- **Code trace:**
  - `src/solvers/individual.jl:82-85`:
    `const _NON_INFECTION_ROLES = (:death, :mortality, :vaccination, :waning, :recovery, :migration, :non_infection, :maturation, :birth, :demography, :other)`
  - `src/classify.jl:1037` hardcodes a different tuple:
    `(:vaccination, :non_infection, :death, :removal, :quarantine, :recovery, :waning, :demography, :other)`
  `:mortality`, `:migration`, `:maturation`, `:birth` are missing from `classify.jl:1037`, while `:removal` and `:quarantine` are missing from `_NON_INFECTION_ROLES`.
  If a driven susceptible `S` has `[susceptibility = Gamma(2, 0.5)]` and an infectious-dependent exit tagged `[sellke_role = :mortality]` (e.g. `μ, S + I --> I [sellke_role = :mortality]`), `classify` certifies `:final_size` (where `final_size` scales `:mortality` by `α_i`), whereas `SellkeIndividual` places `:mortality` in an unscaled auxiliary exit group — silently breaking pathwise parity between `final_size` and `SellkeIndividual`! Conversely, `[sellke_role = :quarantine]` is rejected by `classify.jl:1037` as a non-infection role yet treated as an infection role (scaled by `α_i`) by `SellkeIndividual`!
- **Minimal trigger:**
  ```julia
  rn = @sellke_network begin
      @species S [susceptibility = Gamma(2.0, 0.5)]
      β, S + I --> 2I
      μ, S + I --> I [sellke_role = :mortality]
      γ, I --> R
  end
  # classify(...) returns :final_size, disagreeing with SellkeIndividual's exit-group scaling
  ```
- **Expected vs. actual:** `classify`, `SellkeIndividual`, and `diagnostics` must agree on the exact set of non-infection `sellke_role` tags. Currently they disagree on 6 roles (`:mortality`, `:migration`, `:maturation`, `:birth`, `:removal`, `:quarantine`).
- **Minimal surgical fix:** Define a single shared `const _NON_INFECTION_ROLES` in `src/classify.jl` (included before `individual.jl` and `diagnostics.jl` in `src/Sellke.jl:22,30,39`) containing the union `(:death, :mortality, :vaccination, :waning, :recovery, :migration, :non_infection, :maturation, :birth, :demography, :removal, :quarantine, :other)`, and use it at `src/classify.jl:1037`, `src/solvers/individual.jl:261,485`, and `src/diagnostics.jl:1772`.

---

## Low

### L-1. `classify_params` Pass-2 `classic_active` ignores `sub_hs_kept` for composite rates containing a zero intervention-protected parameter (Round 17 missed sibling)
- **Location:** `src/classify.jl:921` (sibling sites fixed in Round 17 at `src/classify.jl:890, 1026`).
- **Code trace:** Round 17 introduced `sub_hs_kept` (preserving intervention-protected parameters symbolically even inside composite expressions like `β_imp + β * S2`) and updated lines 890 and 1026 to use `sub_hs_kept[r]`. Line 921 was missed:
  `vars = Symbolics.get_variables(r in kept_zero_rxs ? sc.per_capita_hazards[r] : sub_hs[r])`
  When `β = 0.0` is in `keep_params` inside a non-zero composite hazard `β_imp + β * S2` on `S1 --> I`, `r ∉ kept_zero_rxs`, so line 921 inspects `sub_hs[r]` (where `β * S2` simplified to `0`), missing the driven-on-driven dependency `S2 ∈ ext_drivers` and erroneously setting `report.classic = true`.
- **Minimal trigger:** `rn = @sellke_network begin β_imp + β * S2, S1 --> I; β2, S2 + I --> 2I; γ, I --> R end` classified with `[:β_imp => 0.01, :β => 0.0, :β2 => 0.1, :γ => 0.2]` and `keep_params = Set([:β])`.
- **Expected vs. actual:** `report.classic` should be `false` (since `S1` depends on driven `S2` once `β` activates). Actually `report.classic == true`.
- **Minimal surgical fix:** Replace `r in kept_zero_rxs ? sc.per_capita_hazards[r] : sub_hs[r]` with `sub_hs_kept[r]` at `src/classify.jl:921`.

### L-2. `_collect_species_from_reaction_expr!` omits `:Ø` (Round 17 missed sibling)
- **Location:** `src/dsl.jl:643` (sibling sites fixed in Round 17 at `src/dsl.jl:189, 210`).
- **Code trace:** Round 17 added `:Ø` alongside `:∅` in `_parse_species_sum` (`src/dsl.jl:189`) and `_is_empty_species` (`src/dsl.jl:210`), but `_collect_species_from_reaction_expr!` (`src/dsl.jl:643`) still only excludes `:∅`, pushing `:Ø` into `all_known_species` when `Ø` is used as the empty species in `@sellke_network`.
- **Minimal trigger:** `@sellke_network begin μ, I --> Ø end` combined with `@flow` or `@for` species scanning.
- **Expected vs. actual:** `:Ø` should be excluded as an empty-species token just like `:∅`. Actually `:Ø` is inserted into `all_known_species`.
- **Minimal surgical fix:** Add `:Ø` to the excluded symbol tuple at `src/dsl.jl:643`.

---

## Documentation / Vignettes

None

---

## Performance Inefficiencies (Non-Bugs)

None

---

## Summary

Round 18 audited the Round 17 commit (`e865c05`) and performed a line-by-line review of the solvers (`individual.jl`, `order_stat.jl`, `rtc.jl`, `hybrid.jl`, `discrete.jl`, `network.jl`, `final_size.jl`) and core pipeline (`classify.jl`, `dsl.jl`, `interventions.jl`, `adapter.jl`, `stratify.jl`, `metadata.jl`, `problem.jl`, `contact.jl`).

We confirmed **14 bugs** (2 Critical, 6 High, 4 Medium, 2 Low) — **12 of which are direct regressions or missed sibling sites from Round 17**:
- **Critical (2):** 7-argument `MethodError` calling 5-argument `_sample_inactive_initial_age` in `hybrid.jl:4439` and `discrete.jl:1949` (C-1); `MethodError` indexing `sp_names[nothing]` in `classify.jl:1021` on pure counter-increment reactions (C-2).
- **High (6):** `SellkeDiscrete` `u_eff` dust recomputation omitting `pending_auto_events`/`deferred_partial` (H-1); `_analyze_donor_linearity` guard bypassed under default `exit_grouping = :role` (H-2); `_compute_closed_noninf_scc` misclassifying transient cycles as closed SCCs (H-3); `_prior_interval_mass_and_sample` boundary-atom inflation for `LocationScale` and `1.0` weight collapse for `Truncated` when `tp <= 1e-200` (H-4); `SellkeHybrid`/`SellkeDiscrete` skipping `keep_params` reclassification when an intervention-touched zero parameter sits inside a non-pruned composite rate (H-5); `:composite` external competing clocks in `_carry_event_heap` missing `_find_rx_enable_time` (H-6).
- **Medium (4):** `best_was_cured` reset after cured chronic `@branch` arm in `_reactivate_or_carry_absorbing_occ!` (M-1); wrong `fired_rx` logged in `EventLedger` for multi-reaction outcome groups across 4 sibling sites (M-2); floating-point cancellation dust across `individual.jl`, `order_stat.jl`, `hybrid.jl`, `discrete.jl`, and `network.jl` plus post-drain household reset ordering (M-3); mismatched non-infection `sellke_role` set between `classify.jl:1037` and `_NON_INFECTION_ROLES` (M-4).
- **Low (2):** `classic_active` missing `sub_hs_kept` at `classify.jl:921` (L-1); `_collect_species_from_reaction_expr!` omitting `:Ø` at `dsl.jl:643` (L-2).
