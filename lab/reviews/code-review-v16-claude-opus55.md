# Sellke.jl Round 16 audit (HEAD `77cca8f`)

**The code has not converged yet.** I found no Critical bugs, but 3 High, 14 Medium and 23 Low. Round 15 introduced 22 of these 40, and another 11 are Round 15 fixes that miss a case. Fix H1 and H2 first: both crash on undefined variables in supported models.

**Nothing here has been executed.** Julia was blocked in this session, so I confirmed each finding by reading the source. I ran neither the triggers nor the test suite.

- **Coverage:** I read all of `src/` and `ext/`, the README, `docs/src` and the 29 vignettes. I confirmed no errors in the README, `docs/src` or the vignettes; the only documentation finding is L23 (docstrings).
- **Independence:** I did not open the other Round 16 reviews. One late search returned two lines of the Codex review, about the same problem as M13, which I had already recorded.
- **Status labels:** "v15" is commit `77cca8f`. "Silent" means a wrong result with no error; "loud" means it throws.

Two Round 15 changes account for many of the findings:
- **Per-person infectivity on driven compartments (mainly R15-H4):** H1, H3, M6, L1, L7.
- **Renumbering of driven classes and founders (R15-M21):** M2, M7, M8, L2, L3, L4. Draws are now keyed by a compartment's position in the full model. Some tables still use its position after zero-rate pruning.

## Critical

None found.

## High

### H1. Imports crash `SellkeHybrid` when infectivity is heterogeneous
- **Where:** `src/solvers/hybrid.jl:2956-2963` (v15 regression, loud)
- **Mechanism:** The block that removes a departing driven infective (correct at 2826-2833) was also pasted into the `:entry` branch. There it reads `grp`, which is only assigned in the `:driven` branch (2802). It runs whenever the model has `[infectivity]` or `@infectivity`.
- **Trigger:** `ε, ∅ --> I; β/N, S + I --> 2I; γ, I --> R` with `[infectivity = Gamma(0.5, 2.0)]` on `I`, solved with `SellkeHybrid()`. The first import throws `UndefVarError: grp`. `@infectivity` models also hit this under the default `SellkeAuto()`.
- **Fix:** Delete lines 2956-2963.

### H2. Zero-length dwells crash `SellkeDiscrete` on networks
- **Where:** `src/solvers/discrete.jl:3116-3202` (v15 regression, loud)
- **Mechanism:** The new end-of-step drain uses `has_global` and `glob_I_eff` (3136-3137, 3160-3161), which are not defined in this function. The real names are `has_glob`, `_glob_donor_add!` and `_glob_donor_remove!`.
- **Trigger:** A `NetworkContact`, `SpatialKernel` or `MultiLayer` contact, plus a dwell that can be 0 on the way into or out of an infectious compartment. Examples are `~ Poisson(3.0), I --> R` and `~ Dirac(0.0), E --> I`. The first such dwell among new cases throws `UndefVarError`.
- **Fix:** Reuse the start-of-step drain (2520-2654) at `t_next`. Renaming is not enough:
  - Lines 3141 and 3165 use `κ*ι*w` instead of `edge_step_hazard`, which is wrong in `:probability` mode.
  - A return to `S` (3192-3197) does not refresh `λ_in[j]`, `inf_nb_count[j]` or `glob_heap`.

### H3. The wrong person leaves under `CHVInversion` and `ThinningInversion`
- **Where:** `src/solvers/hybrid.jl:2803-2833`, with pools built at 4166-4200 (incomplete v15 fix of R15-H4, silent)
- **Mechanism:** Without custom thresholds, these inverters label the departing person by exit-group number and a running count. The infectivity tables are keyed by driven-class number and agent.
  - If the numbers differ, the lookup always misses. `u_eff` drops by 1.0 instead of the person's own infectivity, and `@infectivity` cases keep infecting after recovery.
  - If they coincide, people leave in ID order instead of at random, which gives the wrong mix of ages and infectivities.
- **Trigger:** `SellkeHybrid(CHVInversion())` on `β/N, S + I --> 2I; ν, S --> V; γ*K/(K+I), I --> R` with `[infectivity]` or `@infectivity` on `I`. I's exit is group 3, but `I` is driven class 2. Dropping the vaccination reaction gives the second case.
- **Fix:** Call `_pop_random_active!(pools[grp.class_idx], noise, st.n_events + 1, 2)` whenever that pool has `track_active_list`, as 2809-2810 already do when thresholds are present.

## Medium

### M1. A partial last step fails in `:probability` mode
- **Where:** `src/solvers/discrete.jl:1087-1101` (v15 regression, loud or a duplicated sample)
- **Mechanism:** The branch uses a bare `save_cursor`, but here the cursor is `st.save_cursor`.
- **Trigger:** `tspan = (0.0, 10.5)`, `SellkeDiscrete(dt = 1.0, hazard_mode = :probability)` and `saveat = 1.0` throws `UndefVarError`. Without `saveat`, the branch saves `t_end` and the caller (2156-2159) saves it again.
- **Fix:** Delete the save block (1088-1098) and keep `st.t = t_next; return true`.

### M2. Parameter interventions hit a `BoundsError` after pruning
- **Where:** `src/solvers/hybrid.jl:4341-4350`, `src/solvers/discrete.jl:2089-2099` (v15 regression, loud)
- **Mechanism:** `pc.class_idx` now counts all driven compartments, but `groups_by_class` only covers those left after pruning.
- **Trigger:** `β1/N, S1 + I --> 2I` with `β1 = 0`, `β2/N, S2 + I --> 2I, [threshold = Gamma(2.0, 0.5)]`, and any scheduled parameter change that does not touch `β1`.
- **Fix:** Loop with `for (c_idx, pc) in enumerate(pools)` and index `groups_by_class[c_idx]`.

### M3. Chain-binomial `:probability` mode misreads `:general_rtc` reactions
- **Where:** `src/convert.jl:1936-1939, 2029-2057`, `src/solvers/discrete.jl:101-166`, `src/classify.jl:394-413` (older, silent)
- **Mechanism:** For these reactions the classifier records no source and stores the total propensity where a per-person hazard belongs. The converter treats that total as a per-person probability.
- **Trigger:** `SellkeChainBinomial(dt = 1.0, hazard_mode = :probability)` with an ordinary species `C`:
  - `p, I --> R + C` with `p = 0.1` and 10 infectives: each exits with probability 0.651 instead of 0.1.
  - `p, S + I --> 2I + C` is not recognised as Reed–Frost. It uses `p*I`, which throws `DomainError` above 1.
- **Fix:** Take the source from `rx.net` and use `_linear_factor_in(rx.propensity_expr, source)`.

### M4. Truncated discrete dwells lose the atom at their lower bound
- **Where:** `src/distributions.jl:1345, 1354, 1358, 1376, 2132, 2150`; `src/solvers/hybrid.jl:3311, 3344, 3354-3357, 3560, 3616, 3657`; `src/diagnostics.jl:791, 811` (incomplete v15 fix of R15-M25, silent)
- **Mechanism:** Distributions.jl returns a log-survival of 0 at `x <= lower`, even for discrete laws. These lines still call it directly.
- **Trigger (carry):** `~ truncated(Poisson(λ); lower = 1), I --> R`, with λ raised from 1 to 2 at t = 0.5 and `carry_autonomous = true`. P(D = 1) is 0.582 instead of 0.313.
- **Trigger (likelihood):** `~ Dirac(1.0), I --> D` competing with `~ truncated(Poisson(3.0); lower = 1), I --> R`. An exit at dwell 1 adds `log(1 + p(1))`, which is positive, instead of 0.
- **Fix:** Use `_safe_logccdf` (`distributions.jl:540-573`) at all these sites.

### M5. Some mixing denominators still use infectivity-weighted counts
- **Where:** `src/solvers/hybrid.jl:646-653`; `src/solvers/individual.jl:131-166`, also reached from `src/convert.jl:1433-1434` and `src/solvers/hybrid.jl:3928, 3934` (incomplete v15 fix of R15-M7 and R15-M8, silent)
- **Mechanism:** Denominators should use raw head counts. Rate-form `@flow` hazards never do, and the symbolic rewrite misses nested denominators.
- **Trigger:** `[infectivity]` or `@infectivity` on the infectious compartment, with any of:
  - `β*exp(-c)*I/(S+I+R), S --> I` with `c` from `@flow`. This evaluates `I_eff/(S + I_eff + R)`; the `S + I --> 2I` form is right.
  - `β*(I1/(S+I1+R1) + m*I2/(S+I2+R2)), S --> E`
  - `ifelse(t < 10, β1*I/(S+I+R), β2*I/(S+I+R)), S --> I`
- **Fix:** Recurse through every call, keeping denominators and negative powers raw. For flow multipliers, pass raw and weighted counts separately or reject the form.

### M6. State pulses skip infectivity bookkeeping for driven compartments
- **Where:** `src/solvers/hybrid.jl:864-873, 920-928, 966-974`; `src/solvers/discrete.jl:699-708, 771-779, 828-836` (incomplete v15 fix of R15-H4, silent)
- **Mechanism:** Pulses discard the person's ID, reset `u_eff` to the raw count, and never update `driven_inf_weights` or `active_inf_pool`. Under a kernel, people moved out keep infecting and people moved in never start.
- **Trigger:** `γ*K/(K+I), I --> R` with `[infectivity]` or `@infectivity` on `I`, and a scheduled `transfer_pop` out of `I`.
- **Fix:** Pass `driven_inf_weights` to the pulse functions (called at `hybrid.jl:4391-4396` and `discrete.jl:1997, 2147`) and repeat the event loop's bookkeeping.

### M7. Engines number founders differently on the same noise tape
- **Where:** `src/solvers/hybrid.jl:4206-4213`, `src/solvers/discrete.jl:1944-1951`, `src/sensitivity.jl:541-553`, `src/inference_ncp.jl:129-130` (v15 regression, silent or loud)
- **Mechanism:** Other engines now skip founders of a driven compartment whose exits were all pruned (`final_size.jl:364-371`, `individual.jl:1946-1956`, `order_stat.jl:516-526`). These four places do not match.
- **Trigger:** A perfect vaccine, `σ*β/N, V + I --> E + I` with `σ = 0`, `V0 > 0` and `V` declared before `E` and `I`:
  - Hybrid and Discrete give founders different dwells from the other engines.
  - `retrospective_counterfactual` on a non-Markovian model observed with `SellkeIndividual` throws "could not reconstruct exact active entity ages" once a founder has left.
  - Latent-variable inference with Hybrid or Discrete hits an unmapped `:dwell` coordinate.
- **Fix:** Use one shared founder-ordering helper.

### M8. `beta_interval` no longer matches `final_size`
- **Where:** `src/solvers/final_size.jl:806-821, 829-830, 841, 865, 888-905, 916-917, 946, 956` (v15 regression, silent)
- **Mechanism:** The docstring promises `Z(β; noise) == z_obs` on the interval. Round 15 changed how `final_size` numbers founders and classes (364-371, 392), but not `beta_interval`.
- **Trigger:** The M7 model with `V` also declared before `S`. A β inside the interval can give a different final size on the same tape. `rao_blackwell_posterior` stays correct in distribution.
- **Fix:** Share the founder rule and `noise_cls`.

### M9. The transmission tree is silently empty when the infectious compartment is driven
- **Where:** `src/solvers/individual.jl:979-980, 1001-1003`, also used at `src/solvers/discrete.jl:1910-1923` (incomplete v15 fix of R15-H19, silent)
- **Mechanism:** Donors are looked up only among autonomous compartments. If none is found, the infection is recorded as an import.
- **Trigger:** `τ, I + T --> R + T` with `τ > 0`, or recovery that depends on `I`. The tree is empty, or with a latent stage every case has infector 0.
- **Fix:** Report the tree as unsupported, with a reason, when the hazard depends on a driven infectious compartment.

### M10. Total extinction produces `NaN` rates
- **Where:** `src/gradients.jl:579-594` (v15 regression, loud); `src/diagnostics.jl:377, 397, 401, 1451-1454, 1514-1517, 1536-1539` (older, silent)
- **Mechanism:** With a living-population denominator, the infection rate is 0/0 once everyone is gone.
- **Trigger:** `β/(S+I), S + I --> 2I; γ, I --> D`, once `S = I = 0`. `coupled_fd_gradient(...; coupling = :split)` and `auxiliary_path_gradient` throw `DomainError`. On the same valid path, `loglikelihood_jump_path` returns `NaN` and `loglikelihood_sellke_path` returns `-Inf`.
- **Fix:** Set the rate to 0 when a substrate is absent, before the finite check. `_is_rx_enabled` (`gradients.jl:259`) and `_is_rx_substrate_feasible` (`oracles.jl:97`) already test this.

### M11. Censored dwells are mis-scored at the censoring bound
- **Where:** `src/diagnostics.jl:719-723, 798-829` (older, silent)
- **Mechanism:** The likelihood recomputes a dwell as exit minus entry time (1485), which is often off by one rounding unit. `Dirac` and discrete laws are snapped back; `censored(...)` laws are not.
- **Trigger:** `~ censored(Exponential(5.0); upper = 10.0), I --> R`. An exit at the bound scores `-Inf` if the dwell rounds up, or a density instead of the point mass if it rounds down. `_logsurv_ge_ad` also omits this atom for competing exits.
- **Fix:** Snap to finite censoring bounds within `τ_tol`, and include the atom.

### M12. Clearing embedded interventions no longer works
- **Where:** `src/solvers/final_size.jl:286-288`, `src/solvers/rtc.jl:363-365` (v15 regression, loud)
- **Mechanism:** `final_size(prob)` tells users to clear a schedule with `remake(prob; interventions = nothing)` (`problem.jl:887-888`). The new guards check the model's metadata, not the problem.
- **Trigger:** A model with an embedded `@interventions` block: `final_size(remake(prob; interventions = nothing))`, or solving that problem with `SellkeRTC()`.
- **Fix:** Guard only the entry points that take a model or report directly, or test the problem's own list.

### M13. `beta_interval` still follows dead-end cycles
- **Where:** `src/solvers/final_size.jl:816, 867, 898, 958` (incomplete v15 fix of R15-M29, loud)
- **Mechanism:** `beta_interval`, and `rao_blackwell_posterior` through it, do not pass the `can_reach_inf_or_abs` mask that `final_size` now uses.
- **Trigger:** `I --> R1, R1 <--> R2`. Each call runs 10,000,000 hops and then errors (167, 233).
- **Fix:** Pass the mask at the four call sites.

### M14. Shifted or scaled discrete priors crash `rao_blackwell_posterior`
- **Where:** `src/solvers/final_size.jl:1145-1153` (v15 regression, loud)
- **Mechanism:** The new branch calls `_truncated_prior_weight_and_draw`, which is not defined anywhere.
- **Trigger:** A prior such as `0.1 * Poisson(5.0)`. A negative scale instead silently gets zero prior mass.
- **Fix:** Recurse into `_prior_interval_mass_and_sample`, and handle a negative scale.

## Low

**Solvers and noise**
- **L1. Default solver choice ignores `[infectivity]` on driven compartments.** `src/sensitivity.jl:123-142`, `src/deterministic.jl:98-109` (v15 regression, loud). Both pick `SellkeOrderStat()`, which now rejects such models (`order_stat.jl:463-465`). With `γ*K/(K+I), I --> R` and `[infectivity]` on `I`, `sellke_sobol`, `compare_interventions`, `coupled_fd_gradient` and `DeterministicSellke()` fail on defaults, although `solve(prob)` works. Fix: check for it and fall through to `_select_auto_alg(prob)`.
- **L2. `DeterministicSellke` loses its thresholds after pruning.** `src/deterministic.jl:55-58` (v15 regression, silent). The susceptible-count table omits pruned compartments. If an earlier driven compartment is pruned, `engine = :individual` loses its harmonic, midpoint or median thresholds. The order-statistic engine with `:midpoint` uses the total count (`noise.jl:741-794`). Fix: build the table from `sc.driven`.
- **L3. Order-statistic redraws use the old class key.** `src/solvers/order_stat.jl:294` (v15 regression, silent). The first draw (148, 492-494) uses `group_noise_cls`, but later ones use `grp.class_idx`. Pruning an earlier driven compartment breaks common-noise coupling, though not the distribution. Fix: `group_noise_cls[g_star]`.
- **L4. Founders are missing from the transmission tree.** `src/solvers/individual.jl:1953-1956` (v15 regression, silent). The new `continue` also skips tree insertion (1965-1976). If an infectious driven compartment has all its exits pruned, its first case gets infector 0. Fix: skip only when `tree === nothing || !tree.in_inf_subsystem[u_idx]`.
- **L5. Entry rates are checked as probabilities.** `src/solvers/discrete.jl:137-138` via `src/convert.jl:1938` (v15 regression, loud). In `:probability` chain-binomial mode, `ξ, I --> I + W` with `ξ = 5.0` throws `DomainError`, although entries are sampled as Poisson (`convert.jl:2104-2109`). Fix: skip reactions with no consumed source.
- **L6. False "zero-sojourn cycle" errors.** `src/solvers/discrete.jl:1626-1627, 3120-3121, 3898-3899` (v15 regression, loud). The 100,000 cap counts every zero-length dwell in a step, so a large population with P(D = 0) > 0 can trip it without a cycle. Fix: cap per person using `ev.hop_step`.
- **L7. The start-of-step drain skips infectivity bookkeeping.** `src/solvers/discrete.jl:1059-1062` (incomplete v15 fix of R15-H4, silent). A founder with `~ Dirac(0.0), E --> I` entering a driven `I` with `[infectivity]` or a kernel is never registered. Fix: copy the bookkeeping at 1605-1620.
- **L8. Hybrid and Discrete disagree on updates at exactly `t0`.** `src/solvers/discrete.jl:1780-1787`, `src/solvers/hybrid.jl:4035-4041` (v15 regression, silent). Take `ScheduledIntervention(0.0, [:γ => 0.1]; carry_autonomous = false)`, γ = 0.5 and `tspan = (0.0, T)`. Founders keep 0.5 in Hybrid but get 0.1 in Discrete. Hybrid matches `vignettes/07_stochastic_ng_and_clocks.qmd:67`. Fix: pre-apply only `iv.time < t0` in Discrete.
- **L9. Carry mishandles people who would never leave.** `src/solvers/hybrid.jl:3771-3779, 3815-3830` (v15 regression, silent). They get a fresh unconditional draw. For `~ DiscreteNonParametric([5.0, Inf], [1-q, q]), I --> R`, with q cut from 0.6 to 0.3 just after entry and `carry_autonomous = true`, 18% stay forever instead of 30%. Fix: keep them with probability `min(1, [P_new(∞)/S_new(a)] / [P_old(∞)/S_old(a)])`, and otherwise draw from the matching conditional range.
- **L10. Initial ages can come from a stale or coarse table.** `src/solvers/hybrid.jl:752-753`, `src/solvers/discrete.jl:347-348` (incomplete v15 fix of R15-H7 and L13, silent). These calls omit the world counter from the cache key and omit `uniform_panels`, unlike `individual.jl:2005-2009`. Redefining an age density in the REPL reuses the old table. Fix: share one call.

**Distributions and DSL**
- **L11. The mixed-epoch guard misses intermediate changes.** `src/sensitivity.jl:722-745` (incomplete v15 fix of R15-H18b, silent). Two `carry_autonomous = false` updates that change γ and then restore it pass the check in `retrospective_counterfactual`. People who entered in between keep the changed law. Fix: check every epoch that overlaps an occupant's entry.
- **L12. Negative-scale dwells are wrong.** `src/distributions.jl:526-527, 563-564, 715` (v15 regression, silent or loud). For `14.0 + (-4.0)*Beta(2, 5)`, `:equilibrium` ages fall only in (10, 14), and `InitialHistory(:I => [2.0])` throws `DomainError` (1545-1548). Fix: handle σ < 0 or reject it.
- **L13. The upper atom of censored discrete laws is too small.** `src/distributions.jl:627-629, 699` (incomplete v15 fix of R15-M26, silent). It omits P(X = hi): `surrogate_rates_competing([censored(Poisson(3.0), 0, 5), Exponential(4.0)])` gives 0.5084 instead of 0.5226. Fix: add `_atom_prob_comp(d.uncensored, hi)`.
- **L14. Truncated laws with fractional support are wrong.** `src/distributions.jl:521, 641` (v15 regression, silent). The helpers assume integer support, so `truncated(DiscreteNonParametric([0.5, 1.5, 2.5], p), 0.0, 2.0)` gets wrong survival and atom values. Fix: use the actual support.
- **L15. Disabled `@branch` arms are still evaluated.** `src/distributions.jl:2640-2673` (v15 regression, loud). `Exponential(0.0)` on a zero-weight arm throws. Fix: check the weight before building the distribution.
- **L16. `with_sellke` ignores a dwell aimed at a declared counter.** `src/distributions.jl:2840-2846, 2978-2991` (older, silent). `(:I => :C) => Gamma(...)` with `counter_species = [:C]` passes validation but is looked up as `(:I, nothing)`, so the dwell stays exponential. Fix: resolve counters in the lookup, or reject the spec.
- **L17. Inert compartments distort the extracted infection rate.** `src/rare_events.jl:526-527, 556-581`, `src/deterministic.jl:228, 251-271` (older, silent). With `β*S*I/(S+I+R)` and an inert `V0 > 0` declared after `R`, the rate is taken as `β/N` instead of `β/(N - V0)`. This affects `rare_event_final_size`, `rare_event_exceedance_posterior`, `SellkeWaning()` and `continuum_sellke`. Fix: start the probes with inert species at `u0`.
- **L18. `discrete_episode_mcmc` missed two Round 15 fixes.** `src/discrete_methods.jl:553-562, 594-605` (incomplete v15 fix of R15-M40 and L23, loud or a stuck chain). A zero placeholder for an inferred rate undersizes the noise tape and throws. `init_params` at zero prior density leaves the chain stuck. Fix: mirror `ncp_elliptical_slice` (`inference_ncp.jl:784-793, 836-845`).
- **L19. Gradients vanish at a branch probability of exactly 0 or 1.** `src/diagnostics.jl:837, 850` (older, silent). `w > 0` drops a ForwardDiff weight whose value is 0 but whose derivative is not. Fix: skip a weight only if both are zero.

**API and docs**
- **L20. Sellke-only keywords break JumpProcesses solves.** `ext/SellkeJumpProcessesExt.jl:221-239` (v15 regression, loud). `SellkeProblem(...; save_events = true)` followed by `solve(prob, SortingDirect())` throws an unsupported-keyword error. Fix: forward only keywords JumpProcesses accepts.
- **L21. Negative seeds throw.** `src/convert.jl:2385`, `ext/SellkeJumpProcessesExt.jl:217` (v15 regression, loud). `UInt64(seed)` raises `InexactError`; other paths use `seed % UInt64`. Fix: do the same here.
- **L22. Chained comparisons in DSL closures fail.** `src/dsl.jl:112-115` (older, loud). `2 < τ < 10` collects `<` as a model parameter. Fix: skip operators in `:comparison` expressions.
- **L23. Two docstrings give the wrong defaults.** `src/convert.jl:2316` says `hazard_mode = :exp_survival`, but the default is `nothing` (2335). `ext/SellkeJumpProcessesExt.jl:190` says `save_positions = (true, true)`, but it becomes `(false, false)` when `saveat` is set (231). Fix: update both.

## Performance Inefficiencies (Non-Bugs)

- **ODE step cap (new in v15):** `src/solvers/hybrid.jl:381, 494` limits steps to 5% of the segment. Crossing a full segment takes at least 20 steps, even when hazards are constant.
- **Waning with an infectivity kernel:** `src/waning.jl:399-406` recomputes the same force of infection for each of N people at four nodes per step. Computing it once per node cuts O(N·I) to O(N + I).
- **State pulses:** `src/solvers/hybrid.jl:762-808` copies every occupant index and rebuilds the event heap, even to move one person.
- **Transmission-tree check:** `src/solvers/individual.jl:979` builds a second full driven plan only to read `active_auto`.
- **QMC coordinates:**
  - `src/deterministic.jl:77` counts only unpruned classes, so some draws fall back to pseudo-random. Use `length(sc.driven)`.
  - `src/noise.jl:893-902` (new in v15) splits coordinates between two key layouts that never occur together. Engines with per-person thresholds get 8–9 QMC thresholds instead of 16 at the default setting.
- **Latent dimension:** `src/inference_ncp.jl:116` tests for `:by_role`, but the option is `:role`, so the dimension can be larger than needed.
- **Percolation summary:** `src/lowrank_epn.jl:843-858` runs 2N separate graph searches. Condensing strongly connected components first would share the work.
- **DSA step size:** `src/experimental.jl:211-214` restarts from the short step used to land on each output time, and regrows by at most 1.5x per step.
- **Still open from the v15 list:** allocations in `_eval_dual_het_entries!` (`individual.jl:104-115, 665-676`) and re-simulation of accepted trajectories (`inference_ncp.jl:1594-1595`).
