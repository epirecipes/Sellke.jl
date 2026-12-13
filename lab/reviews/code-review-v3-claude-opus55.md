# Sellke.jl code review: HEAD `31951d8` (after Wave 2)

**Scope.** I read the solver sources directly (`src/`, `ext/`, `Project.toml`) and did not modify anything. Wave 2 fixes from the v2 review that check out are not repeated. v2 items that are only partly fixed are marked *(v2 … incomplete)*.

Some parts got less scrutiny:
- The households engine bodies (`src/solvers/discrete.jl:2173–2500`, `src/solvers/network.jl:776–1267`) were skimmed, not audited line by line.
- Tests were only spot-checked.
- I did not read the untracked `lab/reviews/code-review-v3-*.md` files, to keep this review independent.

---

## 1. Correctness, mathematical and statistical soundness

### 1.1 Age-of-infection kernels (`@infectivity`)

**C1 [Critical] Several engines silently ignore `@infectivity` kernels, and the classifier certifies those models as final-size (L1).**
- **Classifier:** the Level-1 exclusions at `src/classify.jl:826–849` cover only `@flow`, active `ThresholdSpec` and time-dependent `PassageSpec`. A kernel model is therefore classified `:final_size`.
- **`final_size(prob)`** (`src/problem.jl:730–747`) only rejects flows and interventions. Its pressure term `B·ι·τ` (`src/solvers/final_size.jl:150–220`) never looks at the kernel. `beta_interval` and `rao_blackwell_posterior` have the same gap.
- **Simulation engines:**
  - The `SellkeIndividual` / `SellkeOrderStat` / `SellkeRTC` branches in `solve` (`src/problem.jl:617–645` and `696–708`) have no kernel guard.
  - Neither do the engine entry points (`src/solvers/individual.jl:1359–1363`, `src/solvers/order_stat.jl:403–427`).
  - The only guards are in automatic algorithm selection (`src/problem.jl:565`) and in `SellkeNetwork` (`src/solvers/network.jl:56`).
- **Concrete case:** the km-SIR test model (`test/test_hybrid.jl:236–244`) uses `@infectivity I(τ) = R0_k*pdf(Gamma(k,θ),τ)`, `1/N, S + I --> 2I` and `~ Dirac(20)`. `final_size(prob)` uses a pressure of 20/N per case instead of R0_k·F_Γ(20)/N. There is no warning, and the classification report labels the model exact L1.

**H1 [High] Kernel models evaluate every driven hazard on `u_eff` (infectivity mass) instead of head-counts.**
- `src/solvers/hybrid.jl:1063–1066` and `src/solvers/discrete.jl:316–318, 356–358` call `driven_h_eval.eval!(h_buf, u_eff, t)` on the whole state vector.
- For kernel species, `u_eff[c] = Σ ι·k(age)` (`src/solvers/hybrid.jl:949–983`). Any other use of that species becomes wrong:
  - frequency-dependent denominators (`β*S*I/(S+I+R)` uses S + Σk + R);
  - density-dependent exits from driven compartments;
  - nonlinear incidence.
- The `het_rx_mode` route is also skipped.
- Flow hazard multipliers get `u_eff` (`src/solvers/hybrid.jl:1086`), while the `@flow` right-hand side gets raw `u` (`1142`, `1234`). The same species name therefore means different things inside one model.

### 1.2 Interventions: carry, activation and epochs

**H2 [High] The `:branching` / `:composite` carry strands occupants whose pre-assigned branch gets switched off.** *(v2 CRIT-4 incomplete.)*
- Compilation drops zero-weight branches (`src/distributions.jl:1529`) and zero-rate `[misc]` exits (`1609`).
- `_carry_event_heap` then finds no distribution for the agent's pre-chosen reaction:
  - In the else-branch (`src/solvers/hybrid.jl:2486–2490`) the event is dropped.
  - In the composite branch (`2441–2447`) only the external clocks remain.
- The discrete engine shares this code (`src/solvers/discrete.jl:1343–1346`).
- Example: `@branch I` with `p_die → D`, then `set_param(:p_die, 0.0; carry_autonomous = true)`. Every agent who had been assigned to D stays in I forever and keeps transmitting.
- The activation loop does not catch these agents, because the old spec was not absorbing.
- Existing tests only check counts on `:markov` and `:competing` (`test/test_review_v2_regressions.jl:164–259`).

**H3 [High] Switching on a compartment that was absorbing throws away the identity of its current occupants.** *(v2 CRIT-5 incomplete.)*
- The activation loops (`src/solvers/hybrid.jl:2856–2872`, `src/solvers/discrete.jl:1347–1363`) reschedule occupants under fresh `pack_entity_id(35000, …)` ids, with `ι = 1.0`, entry time = intervention time, and initial age 0. Consequences:
  1. Kernel-pool entries are keyed by the old id and are never removed (`src/solvers/hybrid.jl:2197–2199`, `src/solvers/discrete.jl:1184–1186`). Departed agents keep contributing infectivity.
  2. The heterogeneous-infectivity total is reduced by 1.0 instead of the agent's real ι (`src/solvers/hybrid.jl:2194–2196`, `src/solvers/discrete.jl:1181–1183`), so it drifts.
  3. Transmission-tree nodes are never closed (`src/solvers/discrete.jl:1188–1194`). They stay in the donor Fenwick pools, so recovered people keep being drawn as infectors.
  4. The event ledger contains ids that never entered the system.
- The existing tests (`test/test_review_v2_regressions.jl:228–243`) only assert counts.

**M1 [Medium] A zero-rate exit on a `@branch` compartment makes compilation throw.**
- External exponential exits of a `@branch` compartment require `h_val > 0` (`src/distributions.jl:1567–1570`), and a branch whose weights are all zero throws at `1537`.
- `keep_params` now keeps intervention-touched zero-rate reactions active (`src/solvers/hybrid.jl:2585–2607`). As a result:
  - "start with δ = 0, raise δ later" throws at t0;
  - "set δ → 0" throws during the epoch recompile (`src/solvers/hybrid.jl:2850–2851`).
- The error text ("Cannot evaluate…") is misleading.
- This is inconsistent with `:markov` / `:competing`, which simply drop zero-rate exits (`1609`, `1674`).

**M2 [Medium] Philox counter collision on `LANE_BRANCH` in the hybrid engine.**
- Driven outcome selection uses `draw_categorical(noise, outcome_w, eid, 1, 1)` (`src/solvers/hybrid.jl:2070`).
- The `:markov` carry uses `draw_categorical(noise, new_sp.rates, eid, iv_seq, 1)` (`2379`).
- `iv_seq = n_ivs_applied` (`2583`, `2828`), which is 1 for the first intervention after t0 when none fall at or before t0.
- Both calls then use the same uniform. An agent's carried exit destination becomes correlated with the outcome that infected it. For example, with outcome weights (0.4, 0.6) and exit rates (0.9, 0.1), P(D | symptomatic) becomes 0.167 instead of 0.1.
- Discrete is not affected only by accident: it passes the already-incremented `iv_cursor`, which is at least 2 (`src/solvers/discrete.jl:1324, 1344`).

**M3 [Medium] `carry_conditional_residual` is not an exact quantile carry in two cases.**
- **Dirac old clock** (`src/distributions.jl:774–789`): the new residual is a deterministic function of the elapsed fraction. Every agent of the same age gets the identical new dwell, which is a degenerate law. A Dirac has no survival quantile to carry, so a fresh conditional draw (from `LANE_CARRY`) is needed.
- **New law with zero survival at age a** (`787`, `802–804`, for example bounded support): the function returns the old clock, so the agent keeps evolving under the law that was just replaced.

**M4 [Medium] Interventions on distribution-valued parameters are silently ignored.**
- Each epoch recompiles hazards, autonomous exits, kernels and `driven_het_base_eval` (`src/solvers/hybrid.jl:2846–2883`, `src/solvers/discrete.jl:1338–1377`).
- It does not refresh:
  - `sus_dists` / `inf_dists` (`src/solvers/hybrid.jl:2622`, `src/solvers/discrete.jl:535`);
  - the plan's `threshold_dist` (`src/solvers/hybrid.jl:2626–2633`, `src/solvers/discrete.jl:538`).
- So `set_param(:θ, …)` on `[infectivity = Gamma(k, θ)]` or `[threshold = Gamma(k, θ)]` has no effect, even for new draws.

**L1 [Low] The discrete carry is wrong in `hazard_mode = :probability`.**
- There, `spec.rates` are per-step probabilities, but the `:markov` carry rescales by Σp and picks destinations in proportion to p_j (`src/solvers/hybrid.jl:2372–2379`). The sampler itself uses −log(1−p_j) (`src/solvers/discrete.jl:192, 224–235`).
- Re-rounding an already grid-rounded residual with `ceil(r·K)` (`src/solvers/hybrid.jl:2383–2384, 2431, 2479, 2497`) is not Geometric(p_new). For r = 2 every residual comes out even.

**L2 [Low] The carry flag is per time point, not per parameter** (`src/interventions.jl:517–525, 558`).
- A carry atom on γ at time t also forces a carry for an unrelated σ change at the same t.
- Separately, `carry_autonomous = false` lets already-scheduled exits fire even when their rate has just been set to zero. That should be documented.

**L3 [Low] Random removal by pulses only considers occupants that have pending events** (`src/solvers/hybrid.jl:639–660`, `src/solvers/discrete.jl:687`).
- Occupants without a scheduled event are never chosen, which biases selection when compartments are mixed.
- Their kernel and tree entries go stale.

### 1.3 Enabling-time `~ Dist(t)` and initial conditions

**M5 [Medium] `~ Dist(t)` is evaluated at the wrong time on several paths.** *(v2 HIGH-8 incomplete.)*
- Missing `t0` in founder sampling:
  - `SellkeOrderStat`: `src/solvers/order_stat.jl:485–487`;
  - discrete network and households: `src/solvers/discrete.jl:1568, 2142`;
  - all three fall back to `Dist(0)`.
- For non-`:fresh` initial conditions, `_sample_given_age` and the equilibrium / `GrowthAge` densities use `spec.dists` frozen at t = 0 (`src/distributions.jl:1100–1151, 1178–1237`; compiled at `1563, 1663`). `loglikelihood_sellke_path` evaluates at `t_ent + init_a` (`src/diagnostics.jl:943–945`), so simulator and likelihood disagree whenever t0 ≠ 0.
- `@branch` distributions can never depend on time (`src/dsl.jl:1183–1184` use `_build_param_closure`). A `t` written inside them resolves in the caller's scope instead of being rejected.

### 1.4 Transmission trees

**H4 [High] Trees silently drop every lineage that passes through a `:branching` or `:composite` compartment.**
- `_compute_infectious_subsystem` (`src/solvers/individual.jl:713–724`, used at `src/solvers/individual.jl:1443` and `src/solvers/discrete.jl:596`) and `_compute_network_inf_subsystem` (`src/solvers/network.jl:169–179`) only walk `spec.rx_idxs`.
- `:branching` / `:composite` compartments store their routes in `branch_rx_idxs` / `ext_rx_idxs` instead (`src/distributions.jl:1543–1583, 1633–1637`).
- So for SEIR with `@branch E → {I_a, I_s}`:
  - E is not in the infectious subsystem;
  - infections into E create no node (`src/solvers/discrete.jl:1021, 1136, 1749`; `src/solvers/network.jl:633`);
  - E→I never creates one either (`src/solvers/discrete.jl:1209–1216`).
- The resulting tree contains only founders, with no warning.

**M6 [Medium] State pulses break lineages.**
- A transfer closes the moved agent's node (`src/solvers/discrete.jl:696–705`) and opens a new root with `t_infector = 0` under a new id (`738–749`).
- It also redraws ι and resets kernel age to 0 (`src/solvers/discrete.jl:735–737`, `src/solvers/hybrid.jl:739–741`). Isolating I → Q therefore resets infection age and cuts the tree.

**M7 [Medium] Donor attribution ignores the kernel.**
- Fenwick weights are a fixed ι per agent (`src/solvers/discrete.jl:640, 748, 800, 1312`), but the hazard actually uses ι·k(age).
- `_analyze_donor_linearity` (`src/solvers/individual.jl:646–678`) never checks for kernels.

### 1.5 Likelihoods and observation models

**M8 [Medium] `loglikelihood_sellke_path` leaves out exits whose rate was zero at the simulated parameters.**
- The generic specs are built from `auto_exits_vec` (`src/diagnostics.jl:872–882`, `606–610`), which already excludes zero-rate and pruned exits (`src/distributions.jl:1609, 1674`).
- Evaluating ℓ at a `pmap` where δ > 0 therefore omits exp(−δτ). In particular, ∂ℓ/∂δ at δ = 0 comes out as 0 instead of −Σ sojourn time.

**M9 [Medium] Observation signals can be silently wrong.**
- **Default incidence:**
  - With no counter species, incidence is the depletion of the single driven compartment, clipped with `max(0, diff)` (`src/observations.jl:210–217, 229–241`). Births and waning (R→S, SIRS) inflows are silently netted out.
  - `species = :I` gives net change in prevalence, not incidence.
- **Querying between saved points:** `sol(t)` returns the last saved state (`src/problem.jl:263–275`). With a `saveat` grid that does not contain the observation `times`, the signal at `src/observations.jl:223, 264` lags without any warning.

**L6 [Low] Autodiff edge cases.**
- For LogNormal with Dual parameters, the code wraps the call in try/catch for a `MethodError` and falls back to `log(0.5*erfc(z))`, which underflows for z ≳ 26 (`src/diagnostics.jl:481–489`). Extreme tails give −Inf or NaN gradients.
- Dirac dwell parameters cannot be differentiated (`447–451`, `490–494`); this should be documented.

**L7 [Low] `DelayedReporting` lags are counted in observation bins, not time units** (`src/observations.jl:400–413`). Irregular `times` make the delay weights wrong without any error.

Checked and correct: the binomial / Poisson / negative-binomial log-pmf boundary branches and their AD behaviour, the NB2 parameterization, and flattening of nested delay convolutions.

### 1.6 Structured contact models

**M10 [Medium] `Households` and `MultiLayer` treat the model's β differently.**
- `Households` divides by the largest κ, so the reaction's β is discarded (`src/solvers/network.jl:830–833`, `src/solvers/discrete.jl:2014–2018`).
- `NetworkContact` and `MultiLayer` multiply edge and layer weights by κ_c (`src/solvers/network.jl:335–338, 1276–1287`).
- The same `β, S + I --> 2I` model therefore differs by a factor of β between the two contact structures.

**L13 [Low] Discrete network donor fallback can index `rx_for_comp[0]`** (`src/solvers/discrete.jl:1713–1724`). This raises a raw `KeyError` instead of the explicit error the continuous engine gives (`src/solvers/network.jl:603`).

### 1.7 Noise, counters and thread safety

- **L4 [Low] Lock-order inversion (latent deadlock).** `classify_params` takes `_SYMBOLICS_LOCK` (`src/classify.jl:629`) and then, via `compile_propensities` (`923`), the cache lock (`src/adapter.jl:542`). Other callers take the cache lock first and then `_SYMBOLICS_LOCK` (`546`). Two threads can deadlock while the first RGF is being built.
- **L5 [Low] Symbolic code generation is not consistently locked:**
  - `src/solvers/individual.jl:73–111`;
  - `src/problem.jl:335, 359, 374`;
  - `ext/SellkeJumpProcessesExt.jl:12–17`.
- **L14 [Low]** `uniform53` actually yields 52 bits plus a half-step offset (`src/noise.jl:99–109`), not the 53 bits the doc says.
- Entity-id class ranges (0, c, c+10000, 20000, 30000, 35000) don't collide at realistic sizes; the one real collision is M2.

**Checked and correct (not findings):**
- DOPRI5 tableau and error estimator.
- Philox4x64-10 constants.
- Weibull mean/CV Newton solve.
- `beta_interval` bounds and Rao–Blackwell weights.
- CHV phantom-rate thinning.
- `:markov` carry (memoryless rescale plus redrawn destination).
- `:competing` carry (losers resampled conditional on exceeding the winner): exact under piecewise-hazard semantics.
- Conditional path likelihoods with `init_age`.
- The L1.7 finite-infectiousness criterion.
- `_pool_track_remove!` (v2 CRIT-1), now fixed.

---

## 2. API, DSL ergonomics and contract consistency

- **M11 [Medium] Inconsistent `split_counts` defaults.** `lift_interventions` defaults to `split_counts = false` (`src/interventions.jl:573–575`), while `stratify` defaults to `true` (`src/stratify.jl:116`). Its own docstring (`src/stratify.jl:110–111`) points users to `stratify_map` + `lift_interventions`, which multiplies pulses by K. *(v2 HIGH-6 footgun persists.)*
- **M12 [Medium] Converters hard-code parameter values.**
  - Erlang and surrogate stage reactions use numeric Float64 rates (`src/convert.jl:1132–1143, 1321–1358`).
  - The coupled ODE with a flow ignores `p` and is built without one (`src/convert.jl:1493–1521`).
  - The JumpProblem extension binds `p_vec` inside closures (`ext/SellkeJumpProcessesExt.jl:61, 107`).
  - The PDMP extension passes `nothing` as parameters (`ext/SellkePDMPExt.jl:131, 142`).
  - Result: `remake(...; p = ...)` is partly or wholly ignored, and ForwardDiff sensitivities with respect to stage rates are zero.
- **M13 [Medium] The PDMP converter drops `jump_affect!` for flows attached to the problem.** It reads `continuous_flow.jump_affect!` from the keyword argument (`ext/SellkePDMPExt.jl:129`) instead of the resolved `eff_cf` (`34`), so a flow attached through `SellkeProblem(...; continuous_flow = …)` loses its jump updates.
- **L8 [Low] DSL hygiene:**
  - `t` and species or flow variables inside `~ Dist(...)`, `[threshold = …]` and `@branch` are captured from the caller's scope instead of rejected (`src/dsl.jl:1183–1184, 1237, 1262, 1277, 1298`);
  - a flow-dependent rate on a bidirectional `<-->` arrow is not rejected (`src/dsl.jl:1306–1327`);
  - the embedded `@interventions` policy expression is not escaped (`src/dsl.jl:882–890`);
  - the session-global tag counter (`src/dsl.jl:13`) restarts in each session, so tags can collide with precompiled models merged via `sellke_extend`.
- **L9 [Low]** `with_sellke` doesn't cross-check exits and branches given for the same compartment (`src/distributions.jl:1763–1817`). The `(src, dst)` / destination fallbacks are ambiguous when two branches share a destination (`src/distributions.jl:1512–1524`, `src/diagnostics.jl:644–648`).
- **L10 [Low]** `sellke_extend` compares specs containing closures with `!=` (`src/metadata.jl:108, 115`), which can report spurious conflicts.
- **L11 [Low]** `stratify` silently drops observables that depend on split parameters (`src/stratify.jl:510–514`). A `PassageSpec` whose source is the wildcard `:_` produces names like `:__label` (`src/stratify.jl:401`).
- **L12 [Low]** The ReproductiveNumbers extension works on the raw `prob.system` (`ext/SellkeReproductiveNumbersExt.jl:18–30`). For models with kernels, thresholds or heterogeneity it returns a wrong R₀ without any error.
- **L16 [Low]** User-facing errors mention internal milestones ("Milestone 3", at `src/solvers/individual.jl:1360` and `src/solvers/order_stat.jl:404`).

Enhancements:
- **E1:** exact Level-1 final size with kernels (per-case pressure B·ι·K(τ_I), where K(τ) = ∫₀^τ k).
- **E2:**
  - `Exponential(θ)` thresholds are exact by rate rescaling;
  - general thresholds have an exact fluid limit via a Λ-augmented ODE with S = S₀(1−F_M(Λ));
  - by contrast, the current 1/E[M] scaling (`src/convert.jl:1161–1176`) is only a surrogate.
- **E5:** transmission trees for `SellkeHybrid` (currently rejected at `src/problem.jl:647–648`).

---

## 3. Performance, type stability and memory

- **M14 [Medium] Boxed variables in the discrete hot loop.** The closure `_exec_discrete_pulses!` (`src/solvers/discrete.jl:668–821`) reassigns captured `event_heap`, `ev_seq` and `entry_agent_seq` (`686–687, 753, 805`). Julia boxes all three, so every heap operation in the main loop (`1036–1037, 1168–1169, 1307–1309, 1344–1359`) goes through dynamic dispatch.
- **M15 [Medium] Kernel infectivity is recomputed with dynamic dispatch.**
  - Each hazard evaluation (every DOPRI5 stage) loops over all active infectives and calls `kernel_vec[ci]::Any`.
  - Each kernel closure does Dict parameter lookups (`src/solvers/hybrid.jl:949–983, 821, 828`).
  - Cost is O(I) dynamic calls per stage.
- **M16 [Medium] Unbounded epoch-report cache.** `iv_epoch_reports` is keyed by the full parameter tuple and never evicted (`src/solvers/hybrid.jl:2509–2530`). Inference loops grow memory without bound, and cache misses serialize threads on `_SYMBOLICS_LOCK`.
- **M17 [Medium] O(N²) global mixing in discrete `MultiLayer`.** With `β_global > 0`, discrete `MultiLayer` builds a dense N×N `Dict` adjacency (`src/solvers/network.jl:1283–1289`, called from `src/solvers/discrete.jl:2566–2568`). Already at N = 10⁴ that is 10⁸ entries.
- **M18 [Medium] Flow closures still use `Vector{Any}`** (`src/solvers/hybrid.jl:540–587`): dynamic dispatch on every RHS stage. *(v2 MED-14 persists.)*
- **L17 [Low] Assorted costs:**
  - `_carry_event_heap` and pulse removal rebuild the whole heap and evaluate `logccdf` per event (`src/solvers/hybrid.jl:2347–2507, 639–660`);
  - the global-mixing network path scans all active nodes per event (`src/solvers/network.jl:481–491, 531–534`), and `I_glob_tot` is boxed (`279–300`);
  - QuadratureInversion is O(nG²) (`src/solvers/hybrid.jl:1895–1901`);
  - `compile_propensities` is called inside a loop (`src/classify.jl:923`);
  - converter rate functions allocate on every call (`src/convert.jl:1499, 1502`, `ext/SellkeJumpProcessesExt.jl:89, 114`, `ext/SellkePDMPExt.jl:90, 103`);
  - `kernels` and `prob_info` change type at epochs (`src/solvers/discrete.jl:537, 551, 1370–1374`).
- **E3:** with a flow, the JumpProcesses extension makes every reaction a `VariableRateJump` (`ext/SellkeJumpProcessesExt.jl:101–135`). Using `ConstantRateJump` / `MassActionJump` where rates don't depend on xc or t would be much faster.
- **E4:** skip the carry for compartments whose spec didn't change. Today `:markov` redraws destinations anyway, which weakens common-random-number coupling (`src/solvers/hybrid.jl:2371–2386`).

---

## 4. Prioritized summary and readiness verdict

| ID | Sev | Location | Issue | Fix |
|---|---|---|---|---|
| C1 | Critical | `src/classify.jl:826–849`; `src/problem.jl:617–708, 730–747`; `src/solvers/individual.jl:1359`; `src/solvers/order_stat.jl:403` | `@infectivity` silently ignored by final-size / Individual / OrderStat / RTC; certified L1 | Add a kernel L1 exclusion and an error in each entry point (or implement E1) |
| H1 | High | `src/solvers/hybrid.jl:1063–1066, 1086`; `src/solvers/discrete.jl:316–318, 356–358` | Whole state replaced by `u_eff` (wrong denominators and nonlinear terms) | Substitute `u_eff` only in the donor-linear factor; reject other kernel-species uses at compile time |
| H2 | High | `src/solvers/hybrid.jl:2441–2447, 2486–2490`; `src/distributions.jl:1529, 1609` | Disabled pre-assigned branch strands occupants forever | Redraw branch with P(k \| T>a) ∝ p′ₖS′ₖ(a) and residual from D′ₖ \| T>a (`LANE_CARRY`) |
| H3 | High | `src/solvers/hybrid.jl:2856–2872`; `src/solvers/discrete.jl:1347–1363` | Activation re-ids occupants: stale kernel pool, ι drift, tree corruption | Keep an occupant registry (id, ι, entry time, age) or sentinel `Inf` events; reschedule under original ids |
| H4 | High | `src/solvers/individual.jl:713–724`; `src/solvers/network.jl:169–179` | Tree subsystem ignores branching/composite routes → trees silently empty | Walk `rx_idxs ∪ branch_rx_idxs ∪ ext_rx_idxs`; add an SEIR-`@branch` tree test |
| M1 | Medium | `src/distributions.jl:1537, 1567–1570` | Zero-rate external exit / all-zero branches throw (at t0 or mid-run) | Drop zero exits as `:markov` does; all-zero → `:absorbing` |
| M2 | Medium | `src/solvers/hybrid.jl:2070` vs `2379` | `LANE_BRANCH` counter collision correlates outcome and carry destination | Use `LANE_CARRY` or a reserved sub-id range for carry draws |
| M3 | Medium | `src/distributions.jl:774–789, 787, 802–804` | Dirac carry degenerate; zero-survival keeps old clock | Fresh conditional draw for Dirac; exit at a (or redraw) when S_new(a) = 0 |
| M4 | Medium | `src/solvers/hybrid.jl:2622–2633, 2846–2883`; `src/solvers/discrete.jl:535–538, 1338–1377` | Interventions on het/threshold distribution params ignored | Refresh per epoch for new draws, or reject in intervention validation |
| M5 | Medium | `src/solvers/order_stat.jl:485–487`; `src/solvers/discrete.jl:1568, 2142`; `src/distributions.jl:1100–1237` | `~ Dist(t)` evaluated at 0 (missing t0, non-fresh ICs); `t` in `@branch` escapes | Thread t0 through; evaluate at t0 − age; reject `t` in `@branch` |
| M6 | Medium | `src/solvers/discrete.jl:696–749`; `src/solvers/hybrid.jl:739–741` | Pulses cut tree lineages and reset kernel age and ι | Move node / id / ι / age with the agent between infectious compartments |
| M7 | Medium | `src/solvers/discrete.jl:640, 1312`; `src/solvers/individual.jl:646–678` | Donor sampling ignores kernel weights | Weight by ι·k(age) at attribution, or disable trees with kernels |
| M8 | Medium | `src/diagnostics.jl:606–610, 872–882` | Path likelihood omits exits that were zero at simulated params | Build specs from structural out-reactions; zeros via `_exp_or_zero` |
| M9 | Medium | `src/observations.jl:210–241, 223`; `src/problem.jl:263–275` | Depletion clipping hides inflows; stale signal between `saveat` points | Warn/throw on inflows; require `times ⊆ sol.t` for sampled solutions |
| M10 | Medium | `src/solvers/network.jl:830–833` vs `335–338, 1276–1287` | Households discards model β; MultiLayer multiplies by it | Unify the semantics and document |
| M11 | Medium | `src/interventions.jl:575`; `src/stratify.jl:110–116` | `split_counts` defaults disagree (K-fold pulses) | Default `true`, or make the keyword mandatory |
| M12 | Medium | `src/convert.jl:1132–1143, 1321–1358, 1493–1521`; extensions | Converted problems hard-code parameters (`remake`/AD ineffective) | Emit symbolic stage rates; pass `p` through |
| M13 | Medium | `ext/SellkePDMPExt.jl:129` | `jump_affect!` dropped for problem-attached flows | Use `eff_cf.jump_affect!` |
| M14 | Medium | `src/solvers/discrete.jl:668–821` | Captured reassigned variables boxed in hot loop | Make it a top-level function with explicit arguments / return values |
| M15 | Medium | `src/solvers/hybrid.jl:949–983, 821–828` | O(I) dynamic kernel calls per stage | Concretely typed kernel tuple; precomputed `p_vec` closures |
| M16 | Medium | `src/solvers/hybrid.jl:2509–2530` | Unbounded epoch-report cache | Use an LRU cap or key by touched parameters only |
| M17 | Medium | `src/solvers/network.jl:1283–1289` | O(N²) discrete global mixing | Two-level global accumulator, as in the continuous engine |
| M18 | Medium | `src/solvers/hybrid.jl:540–587` | `Vector{Any}` flow closures | Tuple-specialize / FunctionWrappers |
| L1 | Low | `src/solvers/hybrid.jl:2372–2384, 2431–2497` | Discrete carry wrong in `:probability` mode; re-rounding bias | Use −log(1−p); carry the continuous residual |
| L2 | Low | `src/interventions.jl:517–525, 558` | Carry flag per time, not per parameter | Carry per affected compartment |
| L3 | Low | `src/solvers/hybrid.jl:639–660` | Pulse removal only sees event-bearing occupants | Registry-based uniform selection |
| L4/L5 | Low | `src/classify.jl:629/923`; `src/adapter.jl:540–562`; `src/solvers/individual.jl:73–111` | Lock-order inversion; inconsistent symbolic locking | One global order: `_SYMBOLICS_LOCK` → cache lock |
| L6/L7 | Low | `src/diagnostics.jl:447–494`; `src/observations.jl:400–413` | LogNormal Dual tail underflow; delay lags in bins | Asymptotic `logerfc`; validate uniform spacing |
| L8–L12 | Low | `src/dsl.jl` lines above; `src/distributions.jl:1512–1524, 1763–1817`; `src/metadata.jl:108,115`; `src/stratify.jl:401, 510–514`; ReproductiveNumbers ext | DSL hygiene, fallbacks, spurious conflicts, dropped observables, wrong R₀ | Reject/escape; compare specs structurally; warn |
| L13–L18 | Low | `src/solvers/discrete.jl:1713–1724`; `src/noise.jl:99–109`; `src/tree.jl:337–345`; `src/solvers/individual.jl:1360`; `src/solvers/hybrid.jl:1706–1714`; L17 list | Raw `KeyError`; doc drift; root polytomy timing; jargon; dead code; minor costs | Explicit error; doc fixes; cleanup |
| E1–E5 | Enh | as above | Exact kernel final size; exact threshold lowering; jump specialization; no-op carry skip; hybrid trees | — |

**Verdict: not ready to release as an "exact" 0.1.0 yet.**

- **What is solid:**
  - the core well-mixed engines on models without kernels, activation or branch zeroing (Individual, FinalSize, OrderStat, Hybrid with CalendarTime/CHV, discrete well-mixed);
  - the numerics: DOPRI5, Philox, the inversions and the likelihood algebra;
  - most of the v2 fixes, which hold.
- **Where the defects are:** almost all of them sit where features meet:
  - kernels combined with other engines;
  - interventions combined with branching or activation;
  - transmission trees combined with branching or pulses.
  
  Every High item and C1 produces wrong output with no error.
- **Release blockers:**
  - **C1:** the guard alone takes hours.
  - **H2–H4:** localized fixes, roughly one to two days each.
  - **H1:** needs a design decision; at minimum, reject non-linear uses of a kernel species.
  
  Each fix should come with a regression test that checks more than counts; the current tests (`test/test_review_v2_regressions.jl:164–259`) only check totals.
- **After that:** the Medium items, especially M2, M4, M8, M9 and M12, should land before claiming SciML-interop parity.
