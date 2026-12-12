# Sellke.jl review: competing clocks, DSL v2, interventions, stratification and observations

This covers HEAD `cc12c54` on main. It's a static review: I read `src/`, `ext/`, `test/test_clocks_and_ng.jl` and `test/test_dsl_v2.jl`, and couldn't run any code (read-only tools). **Verified** means I traced the code path end to end at the cited lines. **Hypothetical** means the risk depends on behaviour I couldn't trace or run. I didn't read the untracked `lab/reviews/*` files, so this review is independent of them.

## 1. Executive Summary

The core engines look sound. These parts checked out:
- CHV threshold augmentation and the phantom rate (src/solvers/hybrid.jl:1386-1565).
- Per-group flow multipliers. They're safe because each flow reaction gets its own group (src/solvers/individual.jl:198-205).
- Set/Set and Scale/Add conflict detection.
- The AD-safe per-bin log-pmfs.

The defects are in how the two new feature waves connect to the rest of the package. They come from two root causes.

1. **Features were built into one solver first, and every other consumer has to add its own guard.** Where a guard is missing, the feature silently disappears.
   - The DSL makes this worse with placeholder Catalyst rates: `1.0` for `@flow` reactions, and the raw hazard rather than hazard/E[M] for thresholds. A dropped feature therefore gives plausible wrong numbers instead of an error.
   - Affected: the ODE/Jump/PDMP converters, `SellkeChainBinomial`, `SellkeNetwork`, `SellkeDiscrete` with contact structure, `final_size(prob)`, `loglikelihood_sellke_path`, `stratify` and `with_sellke` (C2–C4, H1–H6).
2. **Interventions change parameters on a plan that was fixed at t0.**
   - A reaction that is zero at baseline is pruned and can never be switched on (C1). That includes the standard "start vaccinating on day 30" scenario.
   - The in-flight carry tracks only the winning clock, and uses the wrong law for compartments with several exits (C5).

**The tests only cover happy paths:**
- Carry is tested on a compartment with one exit and β = 0.
- `stratify` is tested only on mass-action models with tagged Passage/Branch specs.
- DSL `@flow` is tested only through `SellkeHybrid`.
- `DelayedReporting` is only checked for `isfinite`.

That is why all five Critical findings pass CI.

**Totals:** 5 Critical, 8 High, 14 Medium, 16 Low.

## 2. Critical Findings

### C1 — Interventions can't switch on a reaction or exit that is zero at baseline
**Status:** Verified.

**Where:**
- src/classify.jl:647-662 prunes reactions whose propensity becomes symbolically zero after parameter substitution.
- The driven plan uses only `report.active_reactions`: src/solvers/individual.jl:134 for exits and :286 for entries.
- `_simulate_hybrid` builds the plan once from the t0 report (src/solvers/hybrid.jl:2364-2401). Each intervention then only updates parameters for the fixed `driven_rx_list` and `entry_rxs` (src/solvers/hybrid.jl:2589-2603).
- `SellkeDiscrete` does the same (src/solvers/discrete.jl:531-537, 1161-1171).
- On the autonomous side, `_carry_event_heap` only rewrites events already in the heap (src/solvers/hybrid.jl:2287-2308). A compartment with no active exit has none.

**Failure:**
- `ν, S --> V` with `ν = 0` plus `set_param(:ν, 0.01; during = (30.0, Inf))` never vaccinates anyone.
- An importation window on `Λ, ∅ --> I` never imports anyone.
- Waning `ω, R --> S` switched on mid-run only reaches people who enter R after the switch.
- Interventions starting at or before t0 do work, because they're applied before the plan is built (hybrid.jl:2366-2376).
- The only trace is the `pruned (0)` line in `show(report)` (classify.jl:168-169).

**Fix:**
- Add a `keep_params::Set{Symbol}` argument to `_classify_params_impl`. Don't prune a reaction if its propensity mentions any of those parameters.
- Fill the set from the compiled intervention list in `_simulate_hybrid` and `_simulate_discrete`.
- When an autonomous exit goes from inactive to active, schedule hops for the people already in the compartment.
  - For exponential exits this is exact, because they're memoryless.
  - For non-exponential exits, keep placeholder `_AutoEvent(Inf, …)` entries for occupants of compartments that an intervention touches, so the carry knows their entry times.

### C2 — The `@flow` placeholder rate of 1.0 reaches every consumer that ignores `meta.flow_spec`
**Status:** Verified.

**Where:** Flow-dependent reactions are passed to Catalyst with rate `1.0` (src/dsl.jl:1098; threshold plus flow at :1068). Four consumers then use that rate:
- **ODE, Jump and PDMP converters.**
  - The trait analysis counts DSL and problem flows (src/convert.jl:546; src/problem.jl:418-422).
  - The converters accept them: `allow_continuous_flow = true` at src/convert.jl:1400, ext/SellkeJumpProcessesExt.jl:37 and ext/SellkePDMPExt.jl:41.
  - But they only check the `continuous_flow` keyword (src/convert.jl:1406-1407; ext/SellkeJumpProcessesExt.jl:43-48; ext/SellkePDMPExt.jl:72, 82-87).
  - The lowered system is either `prob.system` (src/convert.jl:960-975) or rebuilt from `rx.rate_expr` (:1240). Both contain the 1.0.
  - `convertible_types` still describes the result as an `:exact` "coupled ODE + VariableRateJump PDMP" (src/convert.jl:691-692).
  - A `prob.continuous_flow` set on the problem is dropped the same way.
- **`stratify`** passes `nothing` as `flow_spec` (src/stratify.jl:427-428) and re-tags the reactions (:232-239). The stratified model no longer has a flow, so `SellkeAuto` sends it to `SellkeIndividual` (src/problem.jl:455-462).
- **`with_sellke`** uses the 3-argument metadata constructor (src/distributions.jl:1758 → src/metadata.jl:54-55), which resets `flow_spec`.
- **`loglikelihood_sellke_path`** has the same problem (see C4).

**Failure:** `ODEProblem(prob)` on the behavioural SIR in test/test_dsl_v2.jl:109-117 integrates `S + I --> 2I` at `1.0·S·I` instead of `β(1−c)SI/N`. At c = 0 that is 125× too fast, and there is no `c` state at all. The SDE and Discrete converters do throw for flows (convert.jl:1504, 1842).

**Fix:**
- At each of these sites, either compile the flow or throw.
  - `_compile_flow_spec(prob.report, prob.exit_grouping)` already returns a `ContinuousFlow` (hybrid.jl:512-569) that the ODE, Jump and PDMP paths accept. Fall back to `prob.continuous_flow` when it is set.
  - `stratify` should lift the `FlowSpec`, renaming tags and species per stratum, or throw.
- Remove the trap at the source: emit an internal parameter `__sellke_flow_<tag>` instead of `1.0`.
  - The native engines set it to 1.
  - Any other consumer, including Catalyst's own `ODEProblem(rn, …)`, then fails when it resolves parameters instead of silently using 1.0.

### C3 — Converters, `SellkeChainBinomial`, `SellkeNetwork`, structured `SellkeDiscrete` and `final_size(prob)` silently ignore interventions
**Status:** Verified.

**Where:**
- No converter reads `prob.interventions`. The only use in src/convert.jl is in `explain` (:2100-2101), and there is none in `ext/`.
- `solve(prob, SellkeChainBinomial())` goes through `DiscreteProblem(prob)` (src/problem.jl:600-612).
- The `SellkeNetwork` branch has no guard (src/problem.jl:557-567), unlike Individual, OrderStat and RTC (:511-512, :525-526, :588-589).
- `SellkeDiscrete` resolves `eff_ivs` (:571-575), but only the well-mixed engine reads `alg.interventions` (src/solvers/discrete.jl:505-508). The network and household engines dispatched from discrete.jl:2456-2509 never do.
- `final_size(prob)` passes on only `prob.report` and `prob.u0` (src/problem.jl:621-634).

**Failure:** With an embedded `@interventions` lockdown or a `transfer_pop` vaccination, all of these return the uncontrolled epidemic with no warning:
- the `ODEProblem`, `SDEProblem`, `JumpProblem`, `PDMPProblem` and `DiscreteProblem` converters;
- `SellkeChainBinomial`, `SellkeNetwork` and `SellkeDiscrete(contact = …)`;
- `final_size`.

`convertible_types` still lists these targets as `:exact` or `:approximate`.

**Fix:**
- Add `_has_problem_interventions(prob) && throw(ArgumentError(...))` to `_validate_conversion_common` (src/convert.jl:879). That one check covers every converter, and `SellkeChainBinomial` through `DiscreteProblem`.
- Add the same check to `final_size(::SellkeProblem)`, to the `SellkeNetwork` branch, and in `_simulate_discrete` before it dispatches to a structured engine.
- Add a blocker in `convertible_types`.
- Interventions that only change parameters could later be lowered to `PresetTimeCallback`s.

### C4 — Generalized clocks silently degrade on structured engines and in `loglikelihood_sellke_path`
**Status:** Verified.

**Where:**
- **Structured engines.**
  - Thresholds are drawn as `Exp(1)/α` (src/solvers/discrete.jl:1420-1425; src/solvers/network.jl:302, 840), so `[threshold = Dist]` and `(rate, ~ Dist)` become Markov.
  - Autonomous hops are sampled without an entry time (discrete.jl:1496, 1691, 1748, 2070, 2333, 2392; network.jl:642, 740, 1151, 1202), so every `~ Dist(t)` uses its t = 0 distribution.
  - There's no guard, whereas `SellkeOrderStat` does reject thresholds (src/solvers/order_stat.jl:424-425).
- **Likelihood.**
  - It checks heterogeneity, `rx.time_dependent`, `alg.continuous_flow` and `alg.interventions` (src/diagnostics.jl:777-786).
  - It does not check `ThresholdSpec` or `meta.flow_spec`, and scores every non-autonomous reaction as a Poisson propensity (:848-884).
  - A DSL `@flow` never sets `alg.continuous_flow`: `eff_cf` comes from `prob.continuous_flow` (src/problem.jl:542), and the flow is compiled inside the solver (hybrid.jl:2379-2381).
  - `_validate_wellmixed_continuous_solution` (diagnostics.jl:83-88), which gates the residual diagnostics, has the same gap.

**Failure:**
- On the larval-competition model `1.0, L --> A, [threshold = Dirac(τ)]` (test/test_clocks_and_ng.jl:282-288), the likelihood returns a finite value, but for an Exp(1)-hazard Markov channel.
- For a DSL-flow model it scores infection at `1.0·S·I`.
- On a network, the same models simulate different dynamics with no error.

**Fix:**
- Add guards:
  - `isempty(_compile_driven_thresholds(sol.report)) || throw(...)`
  - `_has_problem_flow(sol.prob) && throw(...)`
  - `_has_time_dep_passages(adapted) && throw(...)`, for the structured engines.
- Supporting thresholds in the likelihood is cheap: add `log f_M(Λ_i(T))` when a threshold fires and `log S_M(Λ_i(t_end))` for censoring. This needs entry times for driven fires in the event ledger; today they're recorded as `NaN` (individual.jl:1031, 1281).

### C5 — `carry_autonomous = true` uses the wrong law for compartments with several exits
**Status:** Verified in the code; the magnitudes below are computed by hand.

**Where:** `_find_rx_dist` and `_carry_event_heap` (src/solvers/hybrid.jl:2259-2279, 2281-2310), called from hybrid.jl:2608-2609 and discrete.jl:1175-1177.

- **`:markov` policy (several exponential exits).** The event's τ was drawn from `Exp(Σh)` plus a categorical mark (src/distributions.jl:599-603). The carry instead pushes τ through the marked reaction's own `Exponential(1/h_k)`.
  - Example: `I→R` at γ = 0.1 and `I→D` at μ = 0.1, then γ changes to 0.2.
  - What the code does: R-marked residual times are halved, D-marked ones are unchanged, and P(R) stays at 1/2.
  - What's correct: every residual scales by 0.2/0.3, and P(R) = 2/3.
  - Survival after the intervention becomes 0.5e^{−0.4s} + 0.5e^{−0.2s} instead of e^{−0.3s}. The recovered/dead split is biased, and that split is usually the quantity of interest.
- **`:competing` and `:composite` policies.** Only the winning clock is stored.
  - If a *losing* exit's distribution changes, the winner's old and new distributions are equal, so the event is never updated.
  - A carried winner can be pushed past the loser's discarded time.
- **Age.** The carry uses `t_iv − enter_time` (:2294) and ignores `ev.init_age`.
- **Time-dependent dwells.** These are looked up from the spec compiled at t = 0.
- **Switched-off exits.** `d_new === nothing`, so the scheduled event survives (:2305-2306).

**Fix:**
- **`:markov`:** use `τ' = a + (τ − a)·Σh_old/Σh_new`, then redraw the mark in proportion to `h_new` from a dedicated noise lane keyed by `(entity_id, intervention index)`.
- **`:competing`:**
  - Resample each losing clock from its old distribution, truncated below at τ_win.
  - Carry every clock through its own quantile map.
  - Take the new minimum.
- **Age:** use `a = t_iv − enter_time + init_age`.
- **Switched-off exits:** drop events whose exit no longer exists.
- **Branch weights:** document that branch marks are fixed at entry when only the weights change.

## 3. High Findings

### H1 — `stratify` breaks generalized-threshold infection
It splits infection by donor stratum and then overwrites its tag map.

**Status:** Verified.

**Where:**
- `_fresh_strat_tag` overwrites `old_to_new_tags[(old_tag, s)]` every time it's called (src/stratify.jl:225-230).
- It's called once for each (s, i) pair in the bimolecular branch (:296) and the rate-donor branch (:316).
- Lifting then reads one tag per (old_tag, s) (:349, :361).
- The native engines give each threshold reaction its own bucket, and so its own threshold (individual.jl:206-208).

**Failure:**
- `β*I/N, S --> I, [threshold = Gamma(2, 0.5)]` is the only threshold-infection form the DSL accepts, because `_parse_reaction_arrow` requires single-species endpoints (dsl.jl:184-203).
- Stratified over K groups, it becomes K² donor reactions. Only the reaction with donor i = K keeps the ThresholdSpec; the other K−1 in each stratum silently fall back to Exp(1) thresholds.
- Even with the tag map fixed, each susceptible would hold K independent thresholds rather than one threshold against the summed pressure. That's a different law unless M is exponential.

**Fix:**
- For threshold-tagged or flow-tagged reactions, emit one reaction per stratum with `only_use_rate = true` and rate `Σ_i m_si·rate_i`.
- Or give all donors in a stratum the same tag and group same-tag reactions in `_build_driven_exit_groups`. That gives one threshold, with the outcome chosen in proportion to hazard through the existing `outcome_rx_groups`.
- Until then, throw an error for these reactions.

### H2 — `stratify` lifts frequency-dependent and denominator-bearing rates incorrectly
**Status:** Verified.

**Where:**
- The donor branch requires exactly one non-substrate species in the rate (src/stratify.jl:252-262).
- Anything else is copied within its own stratum, and `mixing` is ignored (:321-335).
- In the bimolecular branch, `donor_override` substitutes the donor stratum everywhere, including inside N (:271-272).

**Failure:**
- `β*I/(S+I+R), S --> I` gives `rate_dep_other = [I, R]`, so there is no transmission between strata at all.
- `β/(S+I+R), S + I --> 2I` becomes `β/(S_s + I_i + R_s)`, with strata mixed inside N.
- Neither case raises an error.

**Fix:** Only lift forms that are unambiguous: a constant-rate bimolecular reaction, or a rate that is linear in one donor and depends on no other species. Throw for anything else. Add `normalize = :none | :source | :donor` for frequency dependence, or an `foi = (s, i, subs) -> expr` hook.

### H3 — `stratify` silently drops infectivity kernels and `with_sellke` specs
**Status:** Verified.

**Where:**
- **Kernels.**
  - They're stored under the key `:infectivity_kernel_<sp>` (src/dsl.jl:882).
  - `stratify` treats that key as the species name (src/stratify.jl:389-393), producing `InfectivityKernel(:infectivity_kernel_I_child, …)` (:49-55).
  - The species lookup `findfirst` then fails and the kernel is skipped (src/solvers/hybrid.jl:799-800).
- **`with_sellke` specs.** PassageSpecs and BranchSpecs added by `with_sellke` are matched by (source, dest) pair (src/distributions.jl:1352, 1360) and carry no reaction tag. So `nt === nothing && continue` drops them (stratify.jl:349-350, 373-376).

**Failure:** The stratified model runs without its kernel, and `with_sellke` Gamma dwells fall back to the Catalyst surrogate rate.

**Fix:** For kernels, use `v.species` and re-key the entry as `Symbol(:infectivity_kernel_, new_sp)`. For untagged specs, rename `source` and `dest` per stratum.

### H4 — `lift_interventions` multiplies pulse counts by K by default, and `stratify` applies it automatically
**Status:** Verified.

**Where:**
- The default `split_counts = false` copies the full amount into every stratum (src/interventions.jl:537-541).
- If the source and destination stratum lists differ in length, pulses are silently sent to `dests[1]` (:535-536).
- `stratify` lifts embedded programs with these defaults (src/stratify.jl:421-424).
- The docstring promises a "proportional" split that isn't implemented.

**Failure:** An embedded `transfer_pop(:S => :R, 30; at = 5.0)`, stratified over 3 age groups, vaccinates 90 people.

**Fix:**
- Make splitting the default, or require a `split = :equal | :proportional | :copy` argument.
- Implement `:proportional` when the pulse is applied, using current stratum sizes.
- Throw when the stratum lists don't match.

### H5 — `with_sellke` drops all DSL-v2 metadata and the `time_dependent` flag
**Status:** Verified.

**Where:**
- It rebuilds each `PassageSpec` with the 7-argument constructor, which forces `time_dependent = false` (src/distributions.jl:1704-1708, 48-50).
- It rebuilds the metadata with the 3-argument constructor (:1758 → src/metadata.jl:54-55).

**Failure:**
- Applied to a `@sellke_network` model, `with_sellke` throws away `@interventions`, `[bounds]`, `@description` and `@flow` (see C2).
- For a time-dependent `PassageSpec`, the `(p, t)` `dist_fn` is called with one argument, which raises a `MethodError` at the first sample.

**Fix:** Build `SellkeSystemMetadata(rx_specs, sp_specs, all_notes, old.flow_spec, old.param_bounds, old.description, old.interventions)`, and pass `val.time_dependent` through.

### H6 — The `approximate = :markov_surrogate` and `:erlang` conversions leave generalized thresholds unscaled
**Status:** Verified.

**Where:**
- Threshold models are only blocked when `approximate === :none` (src/convert.jl:916-930).
- `_lower_to_markov_system` has no handling for `ThresholdSpec` and emits `rx.rate_expr` (:1146-1241).
- The DSL stores the hazard, not hazard/E[M], as the Catalyst rate (src/dsl.jl:1058, 1072).

**Failure:** `1.0, L --> A, [threshold = Dirac(28)]` is lowered with a maturation rate of 1, so the mean time is 1 day instead of 28. The matching PassageSpec lowering is correctly mean-matched.

**Fix:**
- Divide each threshold rate by `mean(M)`, and throw if the mean isn't finite.
- An `Erlang(k, θ)` threshold against hazard h is *exactly* k stages at rate h/θ. So `expand_erlang = true` could convert integer-shape Gamma thresholds exactly instead of blocking them (convert.jl:581-586).

### H7 — The `DelayedReporting` likelihood isn't exact and doesn't match `observe`
**Status:** Verified.

**Where:**
- `observe` gives each event a delay drawn multinomially, then applies the base reporting model to the delayed counts (src/observations.jl:377-393).
- The likelihood instead plugs the expected delayed counts E[D_k] (a fixed convolution) into the base pmf (:468-473).
- The docstring calls it "exact" (:446).

**Failure:**
- The likelihood ignores the variance of the delayed counts and the correlation between bins.
- With a Binomial base, the count n becomes fractional. For raw counts [10, 0] and delay weights [0.5, 0.5], E[D] = [5, 5], but `observe` can produce 7 in the first bin. At ρ = 1, an observation of 7 then scores −Inf.

**Fix:**
- Make `observe` generate data from the same model: `counts = _draw_from_base(obs.base, exp_delayed, rng)`, i.e. Poisson or negative binomial around the convolved mean.
- Reject a `BinomialReporting` base in the constructor (:103-114).
- Correct the docstring. If per-event delays are the intended model, document the likelihood as a moment-matched approximation instead.

### H8 — StatePulses corrupt the transmission tree in `SellkeDiscrete`
**Status:** Verified.

**Where:**
- The pulse block (src/solvers/discrete.jl:1194-1311) updates counts and pools, but not the TransmissionTree or the donor weights it samples from.
- `_fenwick_sample` returns 0 when the pool is empty (src/tree.jl:107-114).

**Failure:**
- People that `transfer_pop` removes from an infectious compartment keep infecting others in the tree.
- People added by `pulse_pop` aren't tree nodes, so their infections are credited to someone else or to infector 0.
- This happens silently whenever `save_transmission_tree = true`.

**Fix:**
- When a pulse removes people, set their donor weights to zero.
- Add imported cases as tree nodes with an explicit import infector, such as −1.
- Until that's done, throw when pulses are combined with tree saving.

## 4. Medium Findings

- **M1 — The problem's interventions are dropped whenever the algorithm has any** (src/problem.jl:436-438). *Verified.*
  - Embedded `@interventions` plus `SellkeHybrid(…; interventions = [...])` runs only the algorithm's list.
  - Fix: merge the compiled program with `alg_ivs` in time order, or throw when both are non-empty.

- **M2 — Bounds and signs are only checked partway through a run.** *Verified.*
  - `classify_params → _validate_param_bounds` throws `DomainError` (src/adapter.jl:477, 481-494) in the middle of a simulation (hybrid.jl:2606; discrete.jl:1173).
  - `compile_interventions` doesn't check bounds up front (src/interventions.jl:457-513), and `AddEffect` can produce negative rates (:402-448).
  - Fix: check every compiled epoch against `param_bounds` and against ≥ 0 when `solve` starts.

- **M3 — The enabling time for `~ Dist(t)` is inconsistent.** *Verified. Only visible when `tspan[1] ≠ 0` or with founders that have ages.*
  - New founders are sampled from t = 0 specs whatever `tspan[1]` is (src/distributions.jl:1092-1094; individual.jl:1448-1480; discrete.jl:636; default `t_enter = 0.0` at discrete.jl:162).
  - Compile-time evaluation and surrogate rates also use t = 0 (distributions.jl:1491, 1591, 1597; dsl.jl:1030).
  - The likelihood evaluates at `t_ent + init_a` (diagnostics.jl:891-893).
  - Fix: pass `t0`, or `t0 − age`, into the samplers, and use the same convention in the likelihood.

- **M4 — Incidence computed from state differences counts pulses and net births** (src/observations.jl:188-207). *Verified.*
  - `transfer_pop(:S => :R, 30)` shows up as 30 cases.
  - Fix: count reaction events by default when the model has StatePulses or reactions that produce S, or at least warn.

- **M5 — Threshold-driven infection loses its infection semantics** (individual.jl:206-208, 230). *Verified.* Because `is_infection_group = false`:
  - susceptibility α isn't applied to the threshold M (:462-464);
  - infectivity heterogeneity is turned off (:304-306);
  - these infections are left out of the transmission tree and donor logic.
  - Fix: classify threshold buckets the way flow-only buckets already are (:198-204), and draw the threshold as `M/α`.

- **M6 — `AnalyticInversion` ignores parameter interventions.** *Verified.*
  - It calls the user's `cum_hazard_fn` unchanged (hybrid.jl:1823-1853), while the other inverters rebind `driven_h_eval`.
  - Fix: throw in this case, or pass the current parameters into `cum_hazard_fn`.

- **M7 — Observables and flow outputs are unreliable** (src/problem.jl:302-354). *Verified.*
  - A new function is compiled on every `sol[:obs]` access (:312).
  - It uses baseline parameters, so intervention epochs are ignored.
  - Flow variables are linearly interpolated between event and intervention snapshots (:336-349), and come back as `Float64[]` when there are none (:334).
  - Fix: cache the compiled function in `_ReportCache`, evaluate with each epoch's parameters, and record the flow state at every save point.

- **M8 — `stratify` loses observables, defaults and events** because it rebuilds a bare `ReactionSystem` (src/stratify.jl:432-434). *Verified.*
  - Symbolic-matrix `mixing` entries aren't added to the new parameter list (:191-198), unlike the Symbol form (:180-186). *Hypothetical:* I didn't check whether Catalyst then errors or picks them up automatically.
  - Fix: lift observed equations by replacing each species with its sum over strata, copy defaults per stratum, and push the variables of symbolic mixing entries into the parameter list.

- **M9 — The intervention algebra has gaps.** *Verified.*
  - `compose_interventions` silently switches to `:latest_wins` if either input uses it (src/interventions.jl:340-345).
  - A cap set below a floor isn't flagged (:281-305), and the result then depends on atom order (:440-446).
  - Duplicate ids are accepted (:314-329).
  - `carry_autonomous` is OR-ed per timestamp across unrelated atoms (:478-485, 509).
  - Fix: require matching policies or an explicit one, flag cap < floor, check ids are unique, and keep carry flags per parameter.

- **M10 — `carry_conditional_residual` mishandles edge cases.** *Verified.*
  - Dirac → Exponential returns the old firing time and ignores the new rate (src/distributions.jl:734-736), while Dirac → Gamma(1, θ) uses fraction mapping (:738-743).
  - A non-finite `logccdf` fires the clock immediately (:748-750), causing bursts of exits at the intervention time.
  - Fix: when the old law is a Dirac, resample from the new conditional law (a Dirac carries no quantile information). When the tail isn't finite, keep the old time.

- **M11 — StatePulses at or before t0 change `u0` before the initial condition is sampled** (hybrid.jl:590-618). *Verified.*
  - `InitialHistory` then fails validation (distributions.jl:1100-1101).
  - Under `:equilibrium`, imported cases get equilibrium ages instead of age 0.
  - Fix: apply these pulses after sampling, as new arrivals with age 0.

- **M12 — StatePulses are missing from the EventLedger** (hybrid.jl:643-786; discrete.jl:1361). *Verified.*
  - Replaying the ledger from `u0` doesn't reproduce `u(t)`.
  - Fix: record pulses with reserved negative reaction ids.

- **M13 (performance) — Each parameter intervention reruns the symbolic classification under the global `_SYMBOLICS_LOCK`** (classify.jl:621-628, via hybrid.jl:2606 and discrete.jl:1173), and recompiles kernels (hybrid.jl:2617). *Verified.*
  - Threaded ensembles queue on that lock at every epoch boundary.
  - Fix: the epochs are known when `solve` starts, so classify each one once per problem and cache it.

- **M14 (performance and AD) — The flow code is type-unstable.** *Verified.*
  - `FlowSpec` holds `Vector{Any}` closures (src/metadata.jl:26-33). Each right-hand-side evaluation calls them with a `Dict` parameter lookup and a `Float64` conversion (hybrid.jl:531-536, 559-564).
  - The ODE converter's right-hand side allocates `rates_local` and `xd_o` on every call, and `Float64(hm(…))` breaks ForwardDiff (src/convert.jl:1447, 1450, 1459).
  - Fix: generate one compiled function `(dxc, xc, xd, p, t)` with positional parameters, preallocate the buffers (with `DiffCache` for AD), and drop the conversions.

## 5. Low Findings

- **L1 — `@interventions` macro problems** (src/dsl.jl:560-581).
  - An empty block builds `InterventionProgram(Any[])`, which raises a `MethodError` (the constructor at src/interventions.jl:317 needs `InterventionAtom`s).
  - Atom calls are escaped rather than fully qualified, so users who only `import Sellke` get `UndefVarError`.
  - There is no way to set `conflict_policy`.
  - Fix: emit `InterventionAtom[...]`, use `GlobalRef`, and add an options syntax.
- **L2 — `@for` only substitutes bare symbol indices.**
  - `E[i+1]` becomes `E[1 + 1]` (dsl.jl:365-394), and iterables must be literals (:326-353), so the linear-chain trick can't be written.
  - Fix: evaluate constant integer index expressions after substitution.
- **L3 — `weibull_mean_cv` and `weibull_mean_sd` convert their arguments with `Float64(...)`** (distributions.jl:191-222), so they don't work with ForwardDiff.
  - Fix: solve for the shape with generic arithmetic.
- **L4 — Numerical precision in the likelihood helpers.**
  - The LogNormal dual-number `logccdf` uses `log(0.5*erfc(z))` (diagnostics.jl:471-472). It loses precision and reaches −Inf around z ≈ 27.
  - Dirac matching uses an absolute tolerance (:441, 476).
  - Fix: use `logerfc`, and a relative tolerance.
- **L5 — `DelayedReporting` and `PrevalenceSurvey` rough edges.**
  - `observe(::DelayedReporting)` consumes RNG draws just to compute `expected` (observations.jl:395), which shifts downstream random streams.
  - Any base model is accepted, so a nested Delayed or a PrevalenceSurvey base hits a `MethodError` (:103-114).
  - `PrevalenceSurvey` accepts only a scalar `n_tested`.
  - Fix: compute `expected` without the RNG, restrict the base type, and accept a vector `n_tested`.
- **L6 — Event counting puts events at exactly `ts[1]` in bin 1** even though bins are right-closed (observations.jl:159-162).
  - Fix: use one binning convention throughout.
- **L7 — `sellke_extend` resolves conflicts inconsistently.**
  - The first model silently overwrites conflicting bounds (metadata.jl:113-116), and the second model's interventions are dropped (:119).
  - Conflicting specs, by contrast, raise an error (:96-107).
  - Fix: compose the intervention programs, and throw on bound conflicts.
- **L8 — The 3-argument `SellkeSystemMetadata` constructor silently resets the v2 fields** (metadata.jl:54-55). It's the root cause of H5 and part of C2.
  - Fix: remove it.
- **L9 — The `~ Dist` branch only treats `declared_species` as known when collecting free symbols** (dsl.jl:1013; compare the threshold branch at :1054).
  - Flow variables used in a dwell distribution become phantom parameters.
  - Fix: use `union(all_known_species, flow_var_set)`, as the threshold branch does.
- **L10 — Reaction tags come from a process-global counter** (dsl.jl:13) that restarts in each precompile process. *Hypothetical:* models from two packages can then share tags, and `sellke_extend` reports a false conflict.
  - Fix: build tags from a hash of the module and reaction expression.
- **L11 — Entity ids can overlap.** *Hypothetical.*
  - Aggregate paths use `pack_entity_id(g_star, rk)` (hybrid.jl:2015-2022), the same id space as per-agent `pack_entity_id(class_idx, ag)` (individual.jl:537, 549; layout at noise.jl:308-317).
  - Two entities could get correlated random draws on a shared lane.
  - Fix: reserve separate class-id ranges for each use.
- **L12 — Thresholds are detected by type name** (`nameof(typeof(v)) === :ThresholdSpec`, classify.jl:406, 683).
  - Fix: use `isa`.
- **L13 — `SellkeDiscrete` applies an intervention at the end of the step that contains it** (discrete.jl:1154), so up to `dt` late.
  - Fix: split the step at the intervention time, or document the delay.
- **L14 — The kernel path evaluates every hazard on `u_eff`, including denominators** (hybrid.jl:1044-1047). *Hypothetical impact:* N in frequency-dependent models gets weighted by the kernel.
  - Fix: substitute `u_eff` only in numerators.
- **L15 — `[bounds]` are stripped from the ModelingToolkit parameter metadata** (dsl.jl:739-740), so `getbounds` and optimizers can't see them.
  - Fix: keep them in both places.
- **L16 — Expanded conversions rebuild the system without observed equations** (convert.jl:1333-1335).
  - `@observables` and totals for the original species (such as `sol[:E]` after Erlang expansion) disappear.
  - Fix: add `E ~ ΣE_j` and the lifted observables.

## 6. API / DSL Ergonomics & Performance Recommendations (ranked by impact)

1. **One capability check instead of scattered guards.** This turns about ten silently-wrong paths (C2–C4, H6, M6) into errors with a single mechanism.
   - Define `features(prob)`: `:flow`, `:param_ivs`, `:pulses`, `:thresholds`, `:td_dwell`, `:kernels`, `:het`.
   - Keep a `supports` table for every engine, converter and analysis.
   - Call `_require_supported` from `solve`, every converter, `final_size`, `loglikelihood_*` and `observe`.
   - Generate `convertible_types` and `explain` from the same table.
2. **No placeholder rates.** Use an internal unbound parameter for flow reactions (C2). Give the Catalyst rate one meaning: today it's the mean-matched surrogate for `~ Dist` but the raw hazard for thresholds (H6).
3. **Plan the epochs at solve time.**
   - Compile interventions into epochs when `solve` starts, and classify each epoch once (cached on the problem).
   - Build the driven plan over every reaction that is active in any epoch.
   - This fixes C1, removes the lock contention in M13, and gives the carry its old and new specs without extra work.
4. **Keep the full clock state for the carry.**
   - Store each clock's residual, or a `(u, mark)` pair, in `_AutoEvent`, and add a dedicated noise lane for the carry. That makes the C5 fix exact while keeping scenarios coupled.
   - Make carry an explicit choice in the intervention program. The current default `carry_autonomous = false` (hybrid.jl:23-45) differs from ODE semantics, which surprises users.
5. **Tidy up metadata handling.** Add a keyword copy constructor `SellkeSystemMetadata(meta; kw...)` and one `lift_metadata(meta; rename_species, rename_tags)` function shared by `stratify`, `with_sellke` and `sellke_extend` (H3, H5, L7, L8).
6. **Stratification API.** Add `stratify(...; foi = :aggregate | :per_donor, normalize = …)`.
   - `:aggregate` emits one summed force-of-infection reaction per stratum: one clock per susceptible, which is correct for thresholds.
   - That's K reactions instead of K², a real speed-up with 10 or more age groups.
   - Infector attribution still works through the existing outcome-group draw.
7. **Compile flows and observables.** Generate compiled functions for `@flow` and `@observables` with positional parameters, cache them in `_ReportCache`, and record the flow state at save points (M7, M14). This removes dynamic dispatch from the busiest ODE right-hand side.
8. **Intervention ergonomics.**
   - Support `@interventions conflict_policy = :algebra carry = true begin … end`, with fully qualified constructors and empty blocks allowed.
   - Give `lift_interventions(...; split = …)` no silent default.
   - Validate bounds and signs at compile time.
9. **Exact lowering of Erlang thresholds** (see H6). This would allow exact Jump and ODE conversion for the Blythe–Nisbet–Gurney maturation models instead of blocking them.
10. **Observation API for inference.**
    - Split `signal = observed_signal(sol, ts; …)` from `loglikelihood(obs, signal, y)`, so MCMC over observation parameters doesn't re-extract the signal each time.
    - Accept a vector `n_tested`.
    - Allow arithmetic indices in `@for` (L2).
11. **Regression tests that would have caught the Critical findings:**
    - a rate that is zero at baseline and switched on by `set_param` (C1);
    - `ODEProblem` and `JumpProblem` on the behavioural SIR, checked against `SellkeHybrid` means (C2);
    - every converter, structured engine and `final_size` throwing on a model with embedded `@interventions` (C3);
    - `loglikelihood_sellke_path` throwing on the larval-competition model (C4);
    - P(R) after carry on an exponential I→{R, D} compartment (C5);
    - `stratify` on threshold, kernel, frequency-dependent and `@flow` models;
    - a calibration test for `DelayedReporting`, e.g. mean score near zero and a Binomial base.
