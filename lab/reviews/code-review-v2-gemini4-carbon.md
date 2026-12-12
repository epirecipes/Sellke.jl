# Independent Code Review of `Sellke.jl` (HEAD `cc12c54`) — Gemini 4 Carbon

## 1. Executive Summary

**High-level verdict:** The core Sellke trajectory engines (`SellkeIndividual`, `SellkeHybrid`, `SellkeDiscrete`) and two-pass structural/parametric classification architecture are well-designed, and the two recent feature waves (competing-clock extensions + Nisbet–Gurney physiological clocks, and DSL v2 + interventions + stratification + observation models) introduce strong, cohesive abstractions. However, **cross-feature integration has serious silent-correctness gaps**:

1. **State/pool corruption & negative counts:** A missing `_pool_track_remove!` in `SellkeDiscrete` (`:per_agent` crossings) causes `transfer_pop` to evict already-infected agents, leaving excess live thresholds that can drive `u[src] < 0` (`C1`).
2. **Silent semantic drops across converters & diagnostics:** `prob.interventions`, `prob.continuous_flow`, and declarative `@flow` are silently ignored by `ODEProblem`, `JumpProblem`, `PDMPProblem`, `DiscreteProblem`/`SellkeChainBinomial`, `SellkeNetwork`, `final_size(prob)`, and all three `diagnostics.jl` routines (`C2`, `C3`, `H1`). Generalized `[threshold = Dist]` clocks are also silently scored as exponential jumps by `loglikelihood_sellke_path` and `sellke_residuals` (`C3`).
3. **Broken metadata/AST lifting & Philox stream collision:** `stratify` silently drops `@infectivity` kernels due to a key/species-name bug and drops `K - 1` of `K` cross-stratum `ThresholdSpec`s (`C4`); `ThresholdSpec` thresholds collide bit-for-bit with autonomous founders on `LANE_DWELL` (`C6`); `ScheduledIntervention` cannot reactivate any reaction that was zero-rate at `t0` and crashes when zeroing rates under `[infectivity]` (`C7`); `@flow` on entry reactions (`∅ --> X`) silently runs at rate `1.0` (`C8`).
4. **Observation & carry math defects:** `DelayedReporting(BinomialReporting(...), w)` can return `-Inf` in `observation_loglikelihood` on data simulated by `observe` (`C5`), and `_carry_event_heap` ignores `init_age`, `~ Dist(t)`, zeroed exits, and multi-exit competitors (`C9`).

None of these defects are caught by `test_clocks_and_ng.jl` or `test_dsl_v2.jl` because the new tests mostly exercise isolated happy paths rather than feature interactions.

---

## 2. Critical Findings

### C1. Missing `_pool_track_remove!` in `SellkeDiscrete` `:per_agent` crossings corrupts `active_agents` and drives `u[src]` negative under `transfer_pop`
- **Location:** `src/solvers/discrete.jl:579-581`, `src/solvers/discrete.jl:913-916`, `src/solvers/discrete.jl:1227-1231`; compare `src/solvers/individual.jl:412-423, 535-536, 542-550`.
- **Root cause & failure mode (verified bug):** When an intervention contains `transfer_pop(:S => :R, k; at = t_v)`, `discrete.jl:579-581` forces `S` into `:per_agent` mode with `track_active_list = true`. When susceptibles exit during normal discrete steps before `t_v`, `discrete.jl:913-916` marks `mask[ag] = false` **without** calling `_pool_track_remove!(pool, ag)`. Already-infected agents therefore remain in `pool.active_agents`. When `transfer_pop` subsequently calls `_pop_random_active!(pools[src_c], ...)` (`discrete.jl:1230`), it samples uniformly from `active_agents`, frequently picking already-inactive agents (no-op on `active_mask`) while still decrementing `u[S]` by `n_move`. After the pulse, `count(pool.active_mask) > u[S]`, so later threshold crossings drive `u[S] < 0`. (`test_dsl_v2.jl:278` missed this because it only checks `sum(st) == 100`, not `all(>=(0), st)`, and chose parameters where `S` did not deplete.)
- **Minimal fix:** Call `_pool_track_remove!(pool, ag)` inside the loop at `src/solvers/discrete.jl:913-916`.

### C2. All external converters (`ODEProblem`, `JumpProblem`, `PDMPProblem`, `DiscreteProblem`, `SDEProblem`), `convertible_types`, and `final_size(prob)` silently drop `prob.interventions` and `@flow` / `prob.continuous_flow`
- **Location:** `src/convert.jl:535-643`, `src/convert.jl:1406-1408`, `ext/SellkeJumpProcessesExt.jl:43-48, 193`, `ext/SellkePDMPExt.jl:72, 82, 86, 128`, `src/problem.jl:600-612, 621-634`.
- **Root cause & failure mode (verified bug):**
  1. `_analyze_conversion_traits` (`convert.jl:535-643`) never checks `_has_problem_interventions(prob)`. Consequently, `convertible_types(prob)` marks `:JumpProblem`, `:DiscreteProblem`, `:PDMPProblem` as `:exact` even when `prob.interventions` (explicit or embedded `@interventions`) defines parameter shifts or `StatePulse`s, and `ODEProblem(prob)`, `SDEProblem(prob)`, `DiscreteProblem(prob)`, `solve(prob, SellkeChainBinomial())`, `JumpProblem(prob)`, `to_pdmp_problem(prob)`, and `final_size(prob)` (`problem.jl:621-634`) all silently solve the **un-intervened** model.
  2. `_analyze_conversion_traits` (`convert.jl:546`) sets `has_cf = continuous_flow !== nothing || _has_problem_flow(prob)`, so `ODEProblem`, `JumpProblem`, and `PDMPProblem` pass `_validate_conversion_common(..., allow_continuous_flow = true)`. Yet all three converters inspect only their keyword argument `continuous_flow === nothing` (`convert.jl:1406`, `SellkeJumpProcessesExt.jl:43`, `SellkePDMPExt.jl:72, 82, 86`) and ignore both `prob.continuous_flow` and `meta.flow_spec` (`@flow`). Converting a `@flow` or `prob.continuous_flow` problem silently drops the continuous ODE and simulates every `@flow`-dependent reaction at its Catalyst placeholder rate `1.0`. (`SellkeJumpProcessesExt.jl:193` also checks `continuous_flow !== nothing` instead of `tr.has_continuous_flow`, allowing `SSAStepper()` on `@flow` models.)
- **Minimal fix:**
  1. Add `has_interventions = _has_problem_interventions(prob)` to `_analyze_conversion_traits`; mark all 5 external targets `:unsupported` (and throw `ArgumentError` in `_validate_conversion_common` and `final_size(prob)` when `has_interventions` or `_has_problem_flow(prob)` is true).
  2. Add a shared `_resolve_problem_flow(prob, continuous_flow)` helper that returns `continuous_flow`, `prob.continuous_flow`, or `_compile_flow_spec(prob.report, prob.exit_grouping)[1]` (erroring if both `@flow` and an explicit `ContinuousFlow` are supplied) and use it in `ODEProblem`, `JumpProblem`, `to_pdmp_problem`, and `_simulate_hybrid`.

### C3. `sellke_residuals`, `loglikelihood_jump_path`, and `loglikelihood_sellke_path` silently produce wrong scores on `@flow` and `[threshold = Dist]` (`ThresholdSpec`) trajectories
- **Location:** `src/diagnostics.jl:78-90`, `src/diagnostics.jl:92-140`, `src/diagnostics.jl:264-277`, `src/diagnostics.jl:763-868`, `src/problem.jl:542-546`.
- **Root cause & failure mode (verified bug):**
  1. Declarative `@flow` is compiled lazily inside `_simulate_hybrid` (`hybrid.jl:2380-2382`), leaving `sol.alg.continuous_flow === nothing` (`problem.jl:542-546`). `_validate_wellmixed_continuous_solution` (`diagnostics.jl:84`) and `loglikelihood_sellke_path` (`diagnostics.jl:784`) only check `alg.continuous_flow !== nothing`, never `meta.flow_spec !== nothing`. Since Catalyst only saw placeholder rate `1.0` (`adapted.is_autonomous == true`), all three functions silently accept `@flow` solutions and score them using rate `1.0` instead of the continuous flow hazard.
  2. Neither `loglikelihood_sellke_path` nor `sellke_residuals` checks `_compile_driven_thresholds(sol.report)`. On any model with `(rate, ~ Dist)` / `[threshold = Dist]` (e.g., Nisbet–Gurney Type-3/Type-5), `loglikelihood_sellke_path` silently scores the non-exponential driven transitions as exponential Poisson jumps (`diagnostics.jl:849-884`), and `sellke_residuals` falsely compares non-exponential thresholds to `Exp(1)`.
- **Minimal fix:** In `_validate_wellmixed_continuous_solution` (`diagnostics.jl:78-90`), also reject `meta !== nothing && meta.flow_spec !== nothing`. In `sellke_residuals` (`diagnostics.jl:109`) and `loglikelihood_sellke_path` (`diagnostics.jl:786`), throw `ArgumentError` if `!isempty(_compile_driven_thresholds(sol.report))`.

### C4. `stratify` silently drops `@infectivity` kernels (corrupted species name) and drops `K - 1` of `K` cross-stratum `ThresholdSpec`s
- **Location:** `src/stratify.jl:223-239, 268-320, 359-368, 389-393`; compare `src/dsl.jl:882` and `src/solvers/hybrid.jl:798-803`.
- **Root cause & failure mode (verified bugs):**
  1. `@infectivity I(τ) = ...` stores the `InfectivityKernel` in `meta.species_specs` under key `:infectivity_kernel_I` with `v.species === :I` (`dsl.jl:882`). In `stratify.jl:389-393`, the loop computes `new_sp = Symbol(sp_sym, :_, labels[s])` (producing `:infectivity_kernel_I_child`) and passes `new_sp` as the *species name* to `_wrap_stratum_kernel(v, new_sp, ...)`. Later, `_compile_infectivity_kernels` (`hybrid.jl:799`) searches for `:infectivity_kernel_I_child` in `adapted.species_names`, gets `nothing`, and silently drops every `@infectivity` kernel in the stratified model.
  2. `old_to_new_tags` (`stratify.jl:223`) is typed `Dict{Tuple{Symbol, Int}, Symbol}` keyed only by `(old_tag, s)`. In the cross-stratum loops `for s in 1:K, i in 1:K` (`stratify.jl:268, 304`), `_clone_misc(rx.misc, s)` overwrites `old_to_new_tags[(old_tag, s)]` on every donor stratum `i`. Consequently, for any cross-stratum reaction carrying a `ThresholdSpec`, only the last donor `i == K` receives a `ThresholdSpec` in `new_rx_specs` (`stratify.jl:359-368`); reactions for `i = 1:(K-1)` silently revert to `Exp(1)`.
- **Minimal fix:** Fix `v isa InfectivityKernel` to use `v.species` (`Symbol(v.species, :_, labels[s])`) and key `Symbol(:infectivity_kernel_, new_target)`; and change `old_to_new_tags` to `Vector{Symbol}` or explicitly reject cross-stratum `ThresholdSpec` expansion.

### C5. `DelayedReporting(BinomialReporting(...), w)` has inconsistent `observe` vs `observation_loglikelihood` — returns `-Inf` on valid simulated data and evaluates a non-normalized fractional-`n` Binomial
- **Location:** `src/observations.jl:240-255, 372-397, 468-473`.
- **Root cause & failure mode (verified bug):** `observe` (`observations.jl:378-393`) allocates each interval's integer incidence randomly via `Multinomial(nj, w_f)` to obtain random integer counts `delayed_sig[k]`, then draws `Y_k ~ Binomial(delayed_sig[k], ρ)`. In contrast, `observation_loglikelihood` (`observations.jl:472-473`) computes the deterministic real-valued convolution `del_sig = _convolve_signal(raw_sig, w)` and evaluates `_logpmf_binomial(y_obs[k], del_sig[k], ρ)`. Valid simulated counts routinely satisfy `y_obs[k] > del_sig[k]`, yielding `-Inf`, and fractional `n` is not a normalized Binomial PMF. Even for `PoissonReporting`/`NegativeBinomialReporting`, Multinomial lag allocation induces extra variance and negative cross-bin correlation not present in the deterministic mean convolution.
- **Minimal fix:** Align the generative model and likelihood: for `PoissonReporting` / `NegativeBinomialReporting`, convolve expected rates directly in both `observe` and `observation_loglikelihood` (or document exact mean-delay vs multinomial-delay clearly); reject `DelayedReporting(BinomialReporting(...), w)` in exact `observation_loglikelihood`.

### C6. Philox4x64 noise-counter collision between generalized driven thresholds (`ThresholdSpec`) and autonomous founders in `LANE_DWELL`
- **Location:** `src/solvers/individual.jl:463, 568`, `src/distributions.jl:599, 608, 617`, `src/noise.jl:20, 142-168, 314-320`.
- **Root cause & failure mode (verified bug):** `_init_driven_pools` (`individual.jl:463`) and `_insert_reentrant!` (`individual.jl:568`) draw generalized driven thresholds using `draw_from_dist(noise, LANE_DWELL, td, c_idx, g_loc - 1, ag)`, colliding bit-for-bit on `(LANE_DWELL, 1, 0, 1)` with autonomous founder #1 (`entity_id = pack_entity_id(0, 1) == UInt64(1)`).
- **Minimal fix:** Introduce a dedicated `const LANE_THRESH = UInt64(13)` in `src/noise.jl` and pass `pack_entity_id(c_idx, ag)` in `individual.jl:463, 568`.

### C7. `ScheduledIntervention` cannot reactivate any reaction pruned as zero-rate at `t0`, and zeroing a rate under `[infectivity = ...]` crashes or corrupts `h_buf`
- **Location:** `src/solvers/hybrid.jl:2366-2376, 2585-2622`, `src/solvers/discrete.jl:515-525, 1157-1193`.
- **Root cause & failure mode (verified bugs):**
  1. `plan` is built once at `t0` from `active_report.active_reactions`, omitting zero-rate reactions; later interventions setting a zeroed parameter to positive cannot reactivate pruned reactions.
  2. When `has_het_inf == true` and a mid-run intervention zeroes a parameter, `iv_plan.driven_het_base_eval` has fewer outputs than `h_buf` / `het_rx_mode`, crashing with `BoundsError` or writing into wrong slots.
- **Minimal fix:** Suppress zero-rate pruning for reactions depending on intervention-targeted parameters (or build `plan` from the union across epochs), and rebind `driven_het_base_eval` against the fixed `driven_rx_list`.

### C8. Declarative `@flow` on entry reactions (`∅ --> X`) silently simulates at constant rate `1.0`, and `@flow` rate expressions containing species ignore `[infectivity]` / `@infectivity` / `[susceptibility]`
- **Location:** `src/dsl.jl:1082-1099`, `src/solvers/hybrid.jl:538-568, 1066-1088`, `src/solvers/individual.jl:198-205`.
- **Root cause & failure mode (verified bugs):**
  1. `_compile_flow_spec` never attaches multipliers to `plan.entry_rxs`, so `α * f, ∅ --> I` runs at Catalyst placeholder rate `1.0`.
  2. `_compile_flow_spec` passes raw integer counts `u` (not `u_eff`), ignoring `[infectivity]`/`@infectivity`, and `individual.jl:201-203` checks `sc.per_capita_hazards[r]` (which is `1.0`) so `fkind = :other`, ignoring `[susceptibility]`.
- **Minimal fix:** Support entry multipliers or reject `@flow` on entry reactions at macro-parse time; pass `u_eff` (or per-species effective counts) to flow multipliers and check `flow_spec.rx_mult_species[tag]` when classifying `is_infection_group`.

### C9. Mid-flight quantile-carry (`_carry_event_heap` & `carry_conditional_residual`) ignores `ev.init_age`, `~ Dist(t)`, disabled exits, multi-exit competition, and `Dirac -> Exponential` scale
- **Location:** `src/solvers/hybrid.jl:2281-2310`, `src/distributions.jl:728-744`, `src/solvers/discrete.jl:645`.
- **Root cause & failure mode (verified bugs):**
  1. Ignores `ev.init_age` (`discrete.jl:645` also drops `sampled_age`).
  2. Zeroed autonomous exit (`d_new === nothing`) leaves old event active instead of cancelling it.
  3. Multi-exit `:markov` / `:competing` races ignore competing exits whose rates changed.
  4. `~ Dist(t)` evaluates `spec.dists` at `t = 0.0` instead of `ev.enter_time`.
  5. `carry_conditional_residual(Dirac, Exponential)` returns `dv_old`, ignoring `scale(d_new)`.
- **Minimal fix:** Account for `ev.init_age`, drop events with `d_new === nothing`, evaluate `dist_fns` at `ev.enter_time`, fix `Dirac -> Exponential` scale, and handle/guard multi-exit `:competing`/`:markov` races properly.

---

## 3. High Findings

### H1. Structured-contact engines (`SellkeNetwork` and structured `SellkeDiscrete`) silently ignore `interventions`, `@flow`, `ThresholdSpec`, and `~ Dist(t)`
- **Location:** `src/problem.jl:557-567`, `src/solvers/network.jl:44-88, 642, 740, 1151, 1202`, `src/solvers/discrete.jl:1496, 1691, 1748, 2070, 2333, 2392`.
- **Minimal fix:** Reject unsupported flows/interventions/`ThresholdSpec` on structured engines and pass `t` / `t0` / `t_next` to enabling-time dwell samplers.

### H2. `StatePulse` in `SellkeDiscrete` corrupts `TransmissionTree` (`save_transmission_tree = true`)
- **Location:** `src/solvers/discrete.jl:1194-1311`.
- **Minimal fix:** Update `tree.fenwick_pools`, `tree.node_of_eid`, `tree.t_rec_time`, and root node arrays on both removal and insertion.

### H3. Unified `(rate, ~ Dist)` and `[threshold = Dist]` syntax rejects bimolecular mass-action reactions such as `S + I --> 2I`
- **Location:** `src/dsl.jl:184-203, 1047-1049`.
- **Minimal fix:** Allow general unidirectional arrows for thresholded reactions instead of requiring 1-species LHS/RHS in `_parse_reaction_arrow`.

### H4. Nested `@for` loops in `@sellke_network` corrupt multi-indexed identifiers (`β[i, j] -> :β_1_j`)
- **Location:** `src/dsl.jl:373-386, 416-436`.
- **Minimal fix:** Only collapse `Expr(:ref, base, idxs...)` into a `Symbol` once all indices are concrete bound values.

### H5. `with_sellke` silently wipes out `flow_spec`, `param_bounds`, `description`, and `interventions`, and resets `PassageSpec.time_dependent`
- **Location:** `src/distributions.jl:1704-1708, 1758`.
- **Minimal fix:** Preserve all `SellkeSystemMetadata` fields and `val.time_dependent`.

### H6. `stratify` silently omits cross-stratum mixing for frequency-dependent rate expressions like `β * I / (S + I + R), S --> I`
- **Location:** `src/stratify.jl:251-263, 321-335`.
- **Minimal fix:** Detect multi-species rate expressions or warn/error when `mixing !== nothing` finds no cross-stratum reactions.

### H7. `DelayedReporting` crashes with `MethodError` on `PrevalenceSurvey` / nested `DelayedReporting`, and mutates `rng` needlessly when computing `expected`
- **Location:** `src/observations.jl:103-114, 372-397, 468-473`.
- **Minimal fix:** Restrict `DelayedReporting` base type (or compose nested delays) and add a pure `_expected_from_base` helper.

### H8. Non-zero `t0` breaks enabling-time `~ Dist(t)` for initial `:fresh` occupants
- **Location:** `src/distributions.jl:1089-1095, 1591`, `src/solvers/individual.jl:1471`, `src/solvers/hybrid.jl:2490`, `src/solvers/discrete.jl:636`.
- **Minimal fix:** Thread `t0` into `_sample_initial_autonomous_hop_with_age` and `_sample_discrete_hop_int`.

### H9. `weibull_mean_cv` and `weibull_mean_sd` crash under `ForwardDiff.Dual` in `loglikelihood_sellke_path`
- **Location:** `src/distributions.jl:191-222`.
- **Minimal fix:** Solve primal `k0` in `Float64`, then run 1–2 generic Newton steps in `T = promote_type(...)` using `SpecialFunctions.digamma`.

### H10. `convert.jl` with `approximate = :markov_surrogate` / `:erlang` on `ThresholdSpec` models drops the `1 / mean(threshold_dist)` rate scaling
- **Location:** `src/convert.jl:581-586, 910-931, 947-989`.
- **Minimal fix:** Reject `ThresholdSpec` under `approximate` or scale driven reaction rates by `1 / mean(td)`.

---

## 4. Medium Findings

- **M1 (`src/interventions.jl:281-305, 440-446`):** Overlapping `FloorEffect` + `CapEffect` with `floor.limit > cap.limit` is non-commutative under `:algebra`.
- **M2 (`src/solvers/hybrid.jl:2327, 2353-2362`, `src/solvers/discrete.jl:484, 505-512`):** `ivs_init` applies `StatePulse`s at `iv.time < t0` retroactively onto `u0` and validates `InitialHistory` before `u0_work` mutation.
- **M3 (`src/problem.jl:436-453, 542-546`, `src/solvers/hybrid.jl:2380-2382`):** Silent overrides when both `prob` and `alg` specify `interventions` or when both `@flow` and explicit `continuous_flow` are supplied.
- **M4 (`src/observations.jl:159-162, 246-273`):** Boundary AD derivatives dropped at `p=0`/`λ=0`/`μ=0` for `y=0`, and event-ledger lower edge `tk == ts[1]` included instead of `(ts[1], ts[2]]`.
- **M5 (`src/diagnostics.jl:472, 539, 574, 588-589, 825-832, 842, 927-940`):** `loglikelihood_sellke_path` edge cases (`saveat` horizon, `with_sellke` `@branch` fallback, `LogNormal` `erfc` tail underflow, zeroed/pruned Markov rates).
- **M6 (`src/dsl.jl:692-753`, `src/adapter.jl:481-494`):** Comma-separated `@parameters begin β = 0.3, [bounds = (lo, hi)] end` silently drops `bounds`; invalid `lo > hi` or `NaN` bounds unvalidated.
- **M7 (`src/solvers/individual.jl:206-208, 230, 304, 461-467, 1068`):** `ThresholdSpec` hardcodes `is_infection_group = false`, disabling `[susceptibility]`, `[infectivity]`, and `TransmissionTree`.
- **M8 (`src/solvers/hybrid.jl:1499-1519`):** `CHVInversion` + `ThresholdSpec` compares calendar-time residual directly against hazard residual.
- **M9 (`src/problem.jl:302-326`):** Chained Catalyst `@observables` fail on `sol[:obs]` indexing.
- **M10 (`src/metadata.jl:113-121`):** `sellke_extend` silently overwrites `param_bounds` and drops `m2.interventions`.
- **M11 (`src/dsl.jl:580, 624-629`):** Empty `@interventions begin end` throws `MethodError`; `@flow` pre-scan misses `@branch`-only species.
- **M12 (`src/solvers/hybrid.jl:1797, 2567-2635`, `src/stratify.jl:187-199`):** Multiple interventions at `t == t_end` in `SellkeHybrid` skip all after the first; symbolic-matrix `mixing` in `stratify` omits parameters from `new_ps`.

---

## 5. Low Findings

- **L1 (`src/interventions.jl:536`, `src/stratify.jl:421-424`):** `lift_interventions` routes mismatched `TransferEffect` destinations silently to `dests[1]`; `stratify` lifts embedded interventions with `split_counts = false` and redundantly calls `adapt_reaction_system`.
- **L2 (`src/distributions.jl:198-207`):** `weibull_mean_cv` loses accuracy for `cv < 1e-4`.
- **L3 (`src/solvers/discrete.jl:586, 608`):** `_simulate_discrete_wellmixed` passes `report` instead of `active_report` to `_analyze_donor_linearity` and `auto_init_order`.
- **L4 (`src/problem.jl:328-352`):** `sol[:flow_var]` uses piecewise-linear interpolation between jumps rather than saving `xc` at `saveat`.
- **L5 (`src/solvers/hybrid.jl:2014, 2203`):** `CHVInversion` with `has_thresh == true` leaks `pools[S].reentry_heap` on Poisson-only re-entrant classes.
- **L6 (`src/stratify.jl:27-38`):** `_remap_param_dict` converts values to `Float64`, breaking `Dual` AD on stratified models.
- **L7 (`test/test_clocks_and_ng.jl`, `test/test_dsl_v2.jl`):** Missing cross-feature regression tests.

---

## 6. API / DSL Ergonomics & Performance Optimization Recommendations

1. **Eliminate `Dict{Symbol, Float64}` hash lookups in `@flow` ODE RHS & `stratify` closures** (dense integer-indexed `p_vec::Vector{Float64}` updated in-place on interventions; pre-bound remapped parameter wrapper in `stratify`).
2. **Centralize problem-feature resolution (`_resolve_problem_flow`, `_resolve_problem_interventions`)** across all solvers, converters, and diagnostics.
3. **Record `xc` at `saveat` points inside `SellkeHybrid`** for ODE-accurate `sol[:flow_var]`.
4. **Pre-index metadata once in `loglikelihood_sellke_path`** (hoist `passage_by_tag`/`passage_by_pair` out of event loop).
5. **DSL ergonomics:** `@interventions :latest_wins begin ... end`, `I[i + 1]` / `if i != j` in `@for`, `split_counts` kwarg on `stratify`, and comma-separated `[bounds = ...]` / `[susceptibility = ...]` inside `@parameters`/`@species` blocks.
