# Sellke.jl Round 17 audit (HEAD `e8e64b1`)

**The code has not converged.** I found 0 Critical, 3 High, 25 Medium and 48 Low bugs, plus 15 documentation errors. Fix H1 first: it is a silent Round 16 regression in the engine that the sensitivity, counterfactual and inference tools pick by default.

**Nothing here has been executed.** Julia was blocked in this session, so I ran neither the triggers nor the test suite. I confirmed each finding by reading the source, including the installed dependencies where they matter. All numbers are worked out by hand.

- **Method:** Nine background reviewers read `src/`, `ext/`, the README, `docs/src` and the vignettes. I re-checked their findings at the cited lines and dropped those that failed.
- **Not read in full by me:** `network.jl`, `waning.jl`, `lowrank_epn.jl`, `contact.jl`, `stratify.jl`, `dsl.jl`, `tree.jl`, `experimental.jl`, `discrete_methods.jl` and the vignettes.
- **Independence:** I read the v15 and v16 reports but did not open the other Round 17 reviews. One reviewer's search returned a single line of the Gemini review, which was not used.
- **Labels:** "Silent" means a wrong result with no error; "loud" means it throws. "R16 regression" means `e8e64b1` introduced it. "Incomplete" means an earlier fix misses a case.

**Round 16 at a glance**
- **Regressions:** H1, M3, M15, M17, L2, L8, and parts of M24 and L22.
- **Fixes that miss a case:** M1, M13, M16, M24, M25, L1, L21, L24, L26, L30.

## Critical

None

## High

### H1. `SellkeOrderStat` gives two people the same random draws
- **Where:** `src/solvers/order_stat.jl:268-270` (R16 regression, silent)
- **Mechanism:** Round 16 changed the entity ID to `pack_entity_id(group_noise_cls[g_star], rank_g)`.
  - `rank_g` counts departures per exit group, but `group_noise_cls` is the same for every group leaving one compartment.
  - The k-th departures through two groups therefore share dwell, branch and infectivity draws.
- **Trigger:** `β/N, S + I --> 2I; ε, S --> I; γ, I --> R` with `SellkeOrderStat()`. The k-th transmitted case and the k-th spontaneous case get the same infectious period. The chance that both recover within 1/γ is 0.632 instead of 0.400.
- **Reach:** `_select_coupled_alg` (`src/sensitivity.jl:123-142`) picks this engine for `sellke_sobol`, `coupled_fd_gradient`, the counterfactual tools and the NCP samplers. Plain `solve(prob)` uses `SellkeIndividual` and is unaffected.
- **Fix:** Keep one departure counter per driven compartment for the ID. Leave `rank_g` for the spacing draws.

### H2. Switching on a density-dependent term freezes a compartment
- **Where:** `src/classify.jl:772, 819`; `src/distributions.jl:2849-2852`; `src/solvers/hybrid.jl:733-734, 2913-2941, 4171, 4423`; `src/solvers/discrete.jl:1847, 2077` (v3 CRIT-5 incomplete, silent)
- **Mechanism:**
  1. The classifier keeps the symbolic hazard only for intervention-touched reactions whose *whole* rate is zero. A zero term inside a larger rate disappears.
  2. The compartment is then planned as autonomous for the whole run.
  3. After the intervention the new epoch finds it driven, so it has no autonomous exit. `_is_auto_spec_inactive(nothing)` is `true`, and new arrivals are filed as absorbing.
- **Trigger:** contact tracing that starts on day 15.
  ```julia
  rn = @reaction_network begin
      β/N, S + I --> 2I
      δ + θ*Q/N, I --> Q
      γ, Q --> R
  end
  # δ = 0.1, θ = 0, then set_param(:θ, 2.0; at = 15.0)
  ```
  - Everyone infected after day 15 stays in `I` for ever, with `retcode = Success`. They should leave at rate δ + θQ/N.
  - With `carry_autonomous = true`, people already in `I` are stuck too.
  - `SellkeHybrid` (the default with interventions) and `SellkeDiscrete` are both affected. Models already classified `:trajectory` are fine.
- **Fix:** Test species dependence with intervention-touched parameters left symbolic, and refuse `:final_size` if a dependence appears. As a safeguard, throw when an autonomous compartment has no exit spec after an epoch change.

### H3. Step-function rates are "proved" linear and lose their hazard
- **Where:** `src/classify.jl:254-267`, used at 406 (older, silent)
- **Mechanism:** `_linear_factor_in` accepts a rate as `x*h` if its second derivative is zero and it vanishes at x = 0. Symbolics differentiates `ifelse` branch by branch and ignores the jump, so step functions pass. The stored hazard is the branch derivative, not rate/x.
- **Trigger:**
  - `ifelse(S > 0, v, 0), S => V` (fixed daily doses) gets hazard 0, so `V` never grows.
  - `ifelse(I > 10, 10γ, γ*I), I => R` (10 treatment places): nobody recovers while I > 10.
  - All threshold engines are affected. `SellkeRTC` uses the raw rate and is right.
- **Fix:** Also require `rate - x*h` to simplify to zero. Otherwise return `(false, rate/x)`.

## Medium

**Interventions and dwell carry-over**

### M1. Censored dwells are still not randomised on carry
- **Where:** `src/solvers/hybrid.jl:3338-3342` (R16-M13 incomplete, silent)
- **Mechanism:** `_carry_dist_eval` passes `u_carry` only for `Dirac` and discrete laws, so censored continuous laws use the default 0.5 (`src/distributions.jl:1503`). The Round 16 test passes 0.5 itself, so it cannot catch this.
- **Trigger:** `~ censored(Exponential(τ); upper = 10.0), I --> R`, τ from 20 to 5 at t = 1 with carry. The 63.8% of occupants at the bound all leave at 6.71 instead of spreading over 3.25–10. From 1,000 founders, I(8) is about 0 instead of 235.
- **Fix:** Draw and pass `u_carry` whenever `_dist_has_atoms(d_old)`.

### M2. Carry misses point masses by one rounding unit
- **Where:** `src/solvers/hybrid.jl:3577, 3635`; `src/distributions.jl:1493-1514` (older, silent)
- **Mechanism:** The old dwell is recomputed as `raw_time - t_birth`, then compared with the atom by exact equality.
- **Trigger:** `~ Dirac(3.7), E --> I; ~ DiscreteNonParametric([2.5, m], [0.5, 0.5]), I --> R`, m from 9.1 to 4.0 at t = 6.7 with carry. `3.7 + 9.1 - 3.7` gives 9.100000000000001, so the old exit at 12.8 is kept instead of 7.7.
- **Fix:** Store the exact dwell in the event, or snap to the nearest atom.

### M3. A full cure leaves long-standing chronic cases infected for ever
- **Where:** `src/solvers/hybrid.jl:3741` (R16 regression, silent)
- **Mechanism:** `(s_old_a > 0.0 && s_new_a > 0.0) || return Inf`. When the new law has no mass beyond a person's age, they should leave at once.
- **Trigger:** `~ DiscreteNonParametric([5.0, Inf], [1-q, q]), I --> R`, q from 0.6 to 0 at t = 10 with carry. Chronic cases older than 5 never recover.
- **Fix:** Return 0.0 when `s_new_a == 0`. Also keep the true entry time and age at line 3926, which resets them.

### M4. A second carry forgets what happened in between
- **Where:** `src/solvers/hybrid.jl:3448, 3589, 3603, 3611` (R15-M18 and R15-L10 incomplete, silent)
- **Trigger 1:** `~ Gamma(4.0, 5.0), I --> R; ~ Dirac(1/κ), I --> Q`, κ from 0 to 0.2 at t = 10, then to 0.125 at t = 11, both with carry. Founders bound for `Q` leave on day 11. The 8-day clock started on day 10 should end on day 18.
- **Trigger 2:** μ_I changes at t = 5 without carry, then an unrelated μ_H at t = 10 with carry. People who entered `I` before day 5 are rescaled on day 10, against the rule at `src/interventions.jl:580-581`.
- **Fix:** Store when each clock was enabled. Skip compartments whose spec equals the previous epoch's.

### M5. `:probability` mode reads the wrong hazards after an intervention
- **Where:** `src/solvers/discrete.jl:2114-2117`, read at 501-514 under `@inbounds` (R15-H12 incomplete, silent or a crash)
- **Mechanism:** `prob_info` is rebuilt for the new epoch's reaction list, but is indexed by the original `driven_rx_list`.
- **Trigger:** `p, S + I --> 2I; q + δ*H, I --> H; r, H --> R`, with an intervention taking δ from 0.001 to 0. The new list has one entry and the loop reads a second.
- **Fix:** Build it for the original list when the two differ.

### M6. `retrospective_counterfactual` is wrong after a carried change
- **Where:** `src/sensitivity.jl:605-610, 721-732` (older, silent)
- **Mechanism:** Ages are checked against baseline dwell laws, and the per-epoch check covers only changes without carry.
- **Trigger:** the model at `test/test_review_v15_regressions.jl:380-392` with `t_intervene = 11.0`. The baseline arm exits at 15 instead of 14.
- **Fix:** Reject carried dwell changes before `t_intervene`, or use the epoch specs.

**Time-varying and age-dependent hazards**

### M7. Short forcing windows can still be skipped
- **Where:** `src/solvers/hybrid.jl:381, 2069-2105`; `ext/SellkeOrdinaryDiffEqExt.jl:33-34`; `ext/SellkeQuadGKExt.jl:7-8` (R15-H14 incomplete, silent)
- **Mechanism:** If every sample point misses the window, the error estimate is 0 and the step is accepted.
- **Triggers:**
  - **Default inverter** (steps capped at 5% of an event-free stretch): `ifelse((t >= 100) & (t < 101), 50.0, 0.0), ∅ --> I` on (0, 365) with no initial cases gives 0 imports instead of about 50.
  - **`ode_alg = Tsit5()`** (no cap): `ifelse((t >= 51) & (t < 60), 1.0, 0.0), S + I --> R + I` on (0, 100) gives 0 events.
  - **`QuadratureInversion()`**: for that window, the nearest nodes are 39.6, 50.0 and 60.4.
  - **`CHVInversion()`** (cap is on hazard budget, not time): `ε + 5*ifelse((t >= 200) & (t < 210), 1.0, 0.0), ∅ --> I` with ε = 1e-5 misses the pulse in most runs.
- **Fix:** End segments at the switch times found in `ifelse` conditions on `t`, or add `dtmax` to every inverter.

### M8. `CHVInversion` evaluates rates past the segment end
- **Where:** `src/solvers/hybrid.jl:1672, 1705`; throws at 1240-1241, 1276-1277, 1378-1380 (older, loud)
- **Trigger:** `@infectivity I(τ) = c*τ*(D - τ)` with `~ Dirac(D), I --> R` throws `DomainError` at the first recovery. `β*(1 - t/T)` on (0, T) fails at the horizon.
- **Fix:** Clamp `t_cal` to `[t, t_limit]`.

### M9. `JumpProblem` crashes on a decaying `@flow`
- **Where:** `ext/SellkeJumpProcessesExt.jl:132-134`, `ext/SellkePDMPExt.jl:121-123` (R15-H13 not mirrored, loud)
- **Mechanism:** The rate function throws on a negative multiplier. JumpProcesses integrates these rates as ODE states by default, so trial stages can see a slightly negative flow.
- **Trigger:** `V(t) = 1.0 => -20.0*V; β*V, S --> I; γ, I --> R`, solved with `solve(JumpProblem(prob, Direct()), Tsit5())`.
- **Fix:** Clamp negatives to 0 in `rate_fn` and validate at accepted states.

### M10. `AnalyticInversion` ignores individual infectivity
- **Where:** `src/solvers/hybrid.jl:2656-2677`, no guard at 4095-4195 (older, silent)
- **Trigger:** Vignette 10's seasonal SIR with `[infectivity = Gamma(0.5, 2.0)]` on `I`, or any `@infectivity` kernel. The user's function receives raw counts, so the homogeneous model is simulated.
- **Fix:** Reject the combination.

### M11. Initial ages are ignored for driven infectious compartments
- **Where:** `src/solvers/hybrid.jl:4282`, `src/solvers/discrete.jl:1929` (older, silent)
- **Trigger:** `γ*K/(K+I), I --> R` with `@infectivity I(τ) = ifelse(τ < 2, 1.0, 0.0)` and `InitialHistory(:I => fill(3.0, 10))`. The founders start at age 0 and transmit; they should not.
- **Fix:** Use `_sample_inactive_initial_age`.

**Discrete time**

### M12. `:probability` mode mishandles probabilities written as formulas
- **Where:** `src/solvers/discrete.jl:170-185`, also used by `SellkeChainBinomial` (older, silent, then loud)
- **Mechanism:** The Reed–Frost form is recognised by a symbolic comparison that leaves `exp`, `sqrt` and similar unevaluated. The match fails, and `p*I` replaces `1 - (1 - p)^I`.
- **Trigger:** `1 - exp(-β), S + I --> 2I` with β = 0.05. At I = 10 the step probability is 0.488 instead of 0.393. From I = 21 it throws `DomainError`.
- **Fix:** Build `recon` from the symbolic derivatives, as the time-varying branch does.

**Distributions and Laplace transforms**

### M13. Fractional supports are still treated as integers
(R16-H10 incomplete, silent)

| Where | Trigger | Wrong result |
|---|---|---|
| `src/diagnostics.jl:692-713` | Path likelihood of `~ 0.5 * Binomial(5, 1.0)` from t0 = 3.1 | `-Inf` for a valid path |
| `src/distributions.jl:1706-1708, 1823-1846` | `censored(DiscreteNonParametric([0.5, 1.5, 2.5], [0.2, 0.3, 0.5]); upper = 2.0)` at age 0.25 | Total dwell 1.0 or 2.0 (20/80%), not 0.5, 1.5 or 2.0 (20/30/50%) |
| `src/laplace.jl:1648-1658` | `dwell_laplace` of `censored(DiscreteNonParametric([1.0, 2.5, 4.0], [0.2, 0.3, 0.5]); upper = 3.0)` | Mass at 2.5 lost, so L(0+) = 0.7 |
| `src/solvers/final_size.jl:1190-1236` | `rao_blackwell_posterior` with prior `MixtureModel([Dirac(0.2), Dirac(0.6)])` | Interval [0.15, 0.3) gets mass 0, not 0.5 |
| `src/distributions.jl:692-694` | `surrogate_rates_competing([0.1 * Poisson(5.0), Exponential(1.0)])` | 0.1·3/0.1 ≠ 3, so atoms vanish; π₁ is 0.535, not 0.621 |

- **Fix:** Enumerate atoms for every wrapped discrete law, and snap standardised values to the nearest atom.

### M14. Mixture dwells lose their tail
- **Where:** `src/distributions.jl:552-607` (older, silent)
- **Mechanism:** `_safe_logccdf` has no mixture branch and falls back to `log(1 - cdf)`.
- **Trigger:** `loglikelihood_sellke_path` with `MixtureModel([Exponential(0.1), Exponential(0.25)], [0.9, 0.1])`, a founder aged 10 and an exit at 13 returns `+Inf` instead of −10.6.
- **Fix:** Log-sum-exp over the components.

### M15. `dwell_laplace` returns `Inf` for s > 0
- **Where:** `src/laplace.jl:1713-1719` (R16 regression, silent)
- **Mechanism:** Deep in the tail, the quantile of a lower-truncated law rounds to `Inf`. That used to contribute 0; now it makes the whole transform `Inf`. It happens when truncation keeps less than about 9% of the parent law.
- **Trigger:** For `d = truncated(Weibull(2.0, 1.0); lower = 3.0)`, `dwell_laplace(d, 0.1)` is `Inf` instead of 0.729. `branching_extinction_prob(d, 1.0)` is 1.0 instead of about 0.05.
- **Fix:** Treat an infinite quantile as 0 when s > 0, and use `_inv_logccdf_safe` in the tail.

### M16. Dwell specs that do not bind one-to-one are accepted
- **Where:** `src/distributions.jl:2912-2934, 2970, 3114-3118`; validators at 3257-3268 and 3355-3367 (R16-L7 incomplete, silent)
- **Triggers** (all through `with_sellke`):
  - `(:I => :R) => Gamma(2.0, 2.5)` with `SellkeProblem(...; counter_species = [:R])` is ignored, so `I` stays exponential.
  - A `BranchSpec` with arms `Gamma(5,1)` (0.8) and `Gamma(20,1)` (0.2), both to `R`, on a single `I --> R`. The second arm is dropped: mean dwell 5, not 8.
  - A `BranchSpec` on a reaction tagged `[sellke_role = ...]` is ignored.
  - `γ1, I --> R; γ2, I --> R` with `(:I => :R) => Gamma(5.0, 1.0)` creates two clocks: mean dwell 3.77, not 5.
- **Fix:** Throw unless every spec and arm matches exactly one reaction, once counters are known.

**Likelihoods, gradients and inference**

### M17. ForwardDiff fails in `loglikelihood_sellke_path`
- **Where:** `src/diagnostics.jl:862-873` (R16 regression, loud)
- **Mechanism:** `_safe_logccdf` returns `Float64`. The discrete branch always calls it. The continuous branch calls it when `eltype(typeof(d)) <: AbstractFloat`, which is true for most laws even with dual parameters.
- **Trigger:** A gradient in `~ Geometric(p)`, `~ Uniform(2.0, b)`, a truncated law or a mixture, with any censored, competing or aged occupant: `MethodError`.
- **Fix:** Test `Distributions.partype(d) <: AbstractFloat` on both branches.

### M18. `score_function_gradient` is biased when founder ages depend on the parameter
- **Where:** `src/gradients.jl:286-301, 528-541` (older, silent)
- **Mechanism:** Under `:equilibrium` or `GrowthAge`, the law of founder ages depends on θ, but the score omits that term.
- **Trigger:** `~ Gamma(2.0, θ), I --> R` under `:equilibrium`, I0 = 1, T = 1, θ = 1, f = I(T). The estimator's mean is 0.442; the true derivative is 0.368.
- **Fix:** Add the founder-age score, or reject these initial conditions for non-Markov models.

### M19. Centered samplers ignore the observation likelihood in parameter updates
- **Where:** `src/inference_ncp.jl:1617-1619` (older, silent)
- **Trigger:** `centered_da_mcmc` with a reporting rate ρ that `loglik_fn` reads from `sol.prob.p`. The acceptance ratio omits that likelihood, so the posterior for ρ is its prior. `asis_sellke_mcmc` shares this step.
- **Fix:** Add the observation log-likelihood difference to `log_α`.

### M20. Volterra converters ignore `@infectivity` on driven compartments
- **Where:** `src/volterra_limits.jl:438-443, 545, 714` (older, silent)
- **Trigger:** `@infectivity I(a) = exp(-0.5a)` with `β/N, S + I --> 2I; γ, I --> R; τ, I + T --> R + T`, β = 0.4, γ = 0.2. R0 is 2.0 instead of 0.57, even at τ = 0.
- **Fix:** Reject kernels on species in `plan.active_driven`.

### M21. Default incidence is net change, not new infections
- **Where:** `src/observations.jl:322-330, 341-354` (older, silent)
- **Trigger:** `observe(...; mode = :incidence)` without `species` on an SIRS model returns `max(0, S_k - S_{k+1})`. People returning to `S` cancel new infections, so the signal is near 0 at endemic equilibrium. Births and vaccination also distort it.
- **Fix:** Count infection events, or require `species` when `S` has other flows.

**Converters, extensions and trees**

### M22. `approximate` uses the wrong law for `~ Dist(t)` dwells
- **Where:** `src/convert.jl:291-378, 1015-1043`; `src/distributions.jl:3119-3121` (older, silent)
- **Mechanism:** The law is evaluated at t = 0, and any failure becomes `Exponential(1.0)`.
- **Trigger:** `ODEProblem(prob; approximate = :markov_surrogate)` with `~ Exponential(1/(κ*t)), I --> R` on (10, 60): nobody recovers. `~ Gamma(2.0, 0.5*t)` becomes a mean-1 exponential. The conversion report recommends this option for such models.
- **Fix:** Reject time-dependent dwells here.

### M23. The R0 guard for zero-weight branches never fires
- **Where:** `ext/SellkeReproductiveNumbersExt.jl:54-65` (R14-H16 incomplete, silent)
- **Mechanism:** The loop visits `rep.active_reactions`, but zero-weight arms were already pruned from it (`src/classify.jl:759-768`).
- **Trigger:** the model at `test/test_review_v14_regressions.jl:360-370` with β = 2. R0 comes out as 2/11; the simulated model has R0 = 2.
- **Fix:** Also check `spec.zero_branch_rx_idxs`.

### M24. Transmission trees name the wrong infectors
- **Where:** `src/solvers/individual.jl:1004-1012, 1018-1031, 1935-1946`; `src/solvers/discrete.jl:1941-1954, 1981-1999` (R15-M30 and R16-M5 incomplete, silent)
- **Triggers:**
  - `β/N, S + I --> E + I; σ, E --> I; κ/N, E + I --> 2I; γ, I --> R`: every case that progresses by σ is recorded as an import.
  - `ξ*I, ∅ --> W; δ, W --> ∅; β, S + W --> I + W; γ, I --> R`: the tree lists `W` particles and no hosts.
  - `(βA*A + βI*I)/N, S --> A` with βI switched on during a `SellkeDiscrete` run: infections caused by `I` are credited to `A`.
  - `transfer_pop` out of a compartment whose exits were all pruned leaves the moved people as possible infectors (R16 regression).
- **Fix:** Refuse the first two models, recompute donor rules at each epoch, and add skipped founders to `absorbing_occ`.

### M25. `SellkeRTC` crashes at total extinction
- **Where:** `src/solvers/rtc.jl:199-208` (R16-M6 not mirrored, loud)
- **Trigger:** `β/(S+I), S + I --> 2I; γ, I --> D` from S = 0, I = 1. After the last exit the rate is 0/0 and the run stops with "Invalid propensity NaN".
- **Fix:** Use rate 0 when a substrate is missing, as `_is_rx_enabled` does.

## Low

**Solvers** (files are under `src/solvers/` unless another path is given)

| # | Where | Trigger and wrong result | Fix |
|---|---|---|---|
| L1 | `discrete.jl:2564-2578, 3619-3633` (R16-M10 incomplete) | `~ Dirac(0.0), I --> R` on a network or household: the first saved state still shows the founders in `I`. With `tspan = (t0, t0)` they never leave. | Drain before the first save. |
| L2 | `discrete.jl:922, 3195, 4026` (R16 regression, loud) | `~ Dirac(1.0), I --> L; ~ DiscreteNonParametric([0.0, 1.0], [0.5, 0.5]), L --> I` with `dt = 1` fails as a "zero-duration cascade" near step 7,500. `hop_step` counts lifetime moves. | Count consecutive zero-length hops. |
| L3 | `discrete.jl:1554, 3008, 3878` (R15-M14 incomplete) | `dt = 1`, `tspan = (0, 0.5)`: `~ Gamma(1.0, 0.01)` leaves I = 1, but the same law written `~ Exponential(0.01)` gives R = 1. | Drop the `is_mem_exp` condition. |
| L4 | `discrete.jl:1424` | `p, S + I --> 2I; v, S --> V` with p = v = 1 in `:probability` mode: V stays 0. Autonomous exits and `SellkeChainBinomial` split evenly. | Choose evenly among certain groups. |
| L5 | `discrete.jl:513-514, 3846-3848` | p = 1 with infectivities 0.1, 0.1, 0.1 and 0. After the first three recover, `u_eff` is 2.8e-17 and everyone is infected. | Zero `u_eff` when nobody infectious remains. |
| L6 | `hybrid.jl:4109`, `discrete.jl:1793` | A solver-level intervention raises ξ from 0 in `ξ, 0 --> 5I`. The imports never happen and nothing warns. | Check `active_report.level`. |
| L7 | `hybrid.jl:1389, 4150-4151`; `src/problem.jl:207` | A user `hazard_multiplier` uses `driven_group_id(prob, ...)`. A solver-level intervention on a rate pruned at 0 renumbers the groups, so it hits the wrong exit from t0. | Map back to `prob.report` numbering. |
| L8 | `hybrid.jl:3395, 3600-3604`; `src/distributions.jl:1801` (R16 regression, loud) | `~ Dirac(T), I --> R; ~ censored(Exponential(θ); upper = T), I --> D`, θ changed with carry: `DomainError`. | Include the atom in inclusive survival for all laws with atoms. |
| L9 | `hybrid.jl:2863` | `CHVInversion` with a pruned driven class plus a thresholded one: `length(pools) + g_star` can equal another class's index, so two people share draws. | Use `length(sc.driven) + g_star`. |
| L10 | `rtc.jl:199` | `v*I^4/(K^4 + I^4), S --> I` with K = 30,000 and I = 60,000: `I^4` overflows `Int64`, giving 1.173 instead of 0.941. | Evaluate on `Float64` counts. |
| L11 | `final_size.jl:176-178, 275-323` (R15-M29 side effect) | `I --> H --> R1 <--> R2`: `severity[:H]` is 0. | Stop only inside the closed cycle. |
| L12 | `final_size.jl:421-428, 447-454` | `κ/N, S + I --> V + I, [sellke_role = :vaccination]` with susceptibility 0 or 2 on `S`. For S0 = I0 = 1 and κ = β, P(infected) is 1/4; `SellkeIndividual` gives 1/3. | Reject role-tagged exits under heterogeneity. |
| L13 | `individual.jl:879-880`, `final_size.jl:452` | With `:labelled`, one engine keys dwells by label and the other by rank. The same tape gives different final sizes, against the docstring at `final_size.jl:12`. | Draw by rank; use labels for output. |
| L14 | `network.jl:407-440, 998-1022`; `discrete.jl:2510-2552` | `initial_infected = [3, 1]` with `InitialHistory(:I => [9.0, 0.0])`: node 1 gets age 9. | Pair ages with list order. |
| L15 | `network.jl:82-84` (loud) | β = 0 prunes the infection, and `SellkeNetwork` throws instead of simulating recovery. | Fall back to the structural driven species. |
| L16 | `src/waning.jl:836, 897` (R15-L18 incomplete) | `waning_flln` uses each recovered cohort's age at the start of the step, a first-order lag in `dt`. | Use the interval integral, as line 888 does. |
| L17 | `src/waning.jl:599-611` (R13-M7 incomplete) | `SellkeProblem(...; save_events = true)` then `solve(prob, SellkeWaning())` drops the option; `solve(prob)` throws. | Repeat the check. |
| L18 | `individual.jl:595-625` | `β*(1 + κ*H/N), S + I --> 2I` with `[infectivity]` on `H`. Adding a no-op `[infectivity = Dirac(1.0)]` to `I` makes `H` revert to raw counts. | Rewrite the full hazard when the rate holds another weighted species. |

**Distributions, Laplace and likelihoods**

| # | Where | Trigger and wrong result | Fix |
|---|---|---|---|
| L19 | `src/noise.jl:230-232` (loud) | First draws fail for `truncated(Poisson(5.0); lower = 1)` (`InexactError`) and `MixtureModel([Dirac(5.0), Dirac(10.0)])` (`MethodError`). | Invert by enumerating atoms. |
| L20 | `src/distributions.jl:824-836, 1788-1799` | `5.5 + DiscreteUniform(-2, 2)`: residual sampling at age 4 throws, and competing surrogates never see the atoms at 3.5 and 4.5. | Enumerate the shifted lattice. |
| L21 | `src/distributions.jl:609-638` (R16-H6 incomplete) | `truncated(DiscreteNonParametric([2.0, 9.0, Inf], [0.5, 0.3, 0.2]); lower = 3.0)` has P(∞) = 0.4; `_prob_at_inf` returns 0. | Add a `Truncated` branch. |
| L22 | `src/laplace.jl:1648` (R16 regression), `1704` | `truncated(Poisson(5.0), 0, 20)` was summed exactly and now has quadrature error near 1e-5. For s < 0 the tail is cut: `truncated(Gamma(2,1), 0, 60)` at s = −0.95 gives 260, not 320. | Sum atoms; integrate to the cap. |
| L23 | `src/laplace.jl:1261` | `laplace_renewal_trajectory` with `truncated(Geometric(0.5); lower = 1)`: survival at age 1 is 1.0, not 0.5. | Use `_safe_ccdf`. |
| L24 | `src/laplace.jl:356, 654-678, 748-772`; `src/observations.jl:27, 88-91, 102-105` (R16 AD work incomplete, loud) | Duals fail in `MultiHitThreshold(Gamma(...))`, in vaccine coverage and efficacy, and at `BinomialReporting(Dual(1.0, 1.0))`. | Use promoted arithmetic and `_primal_f64` bounds. |
| L25 | `src/diagnostics.jl:802-804` | A founder of age 0 with `censored(Normal(1, 1); lower = 0)`: the atom at 0 is not conditioned out, an error of 0.173 per founder. | Use strict survival at 0 for laws with atoms. |
| L26 | `src/diagnostics.jl:1108-1114, 1212-1225, 1252-1258, 1562, 1579, 1632, 1655` (partly R16-L6 incomplete) | Impossible founder ages give `NaN`, not `-Inf`. A rate of −1e-17 gives `-Inf`, though engines tolerate −1e-12. Zero-weight `@branch` arms are still evaluated. | Guard each case. |

**Inference, sensitivity and limits**

| # | Where | Trigger and wrong result | Fix |
|---|---|---|---|
| L27 | `src/inference_ncp.jl:600-604` | A prior with interior atoms, such as `MixtureModel([Uniform(0,1), censored(Uniform(0,1), 0.3, 0.6)])`, is accepted as continuous. | Reject any prior with atoms. |
| L28 | `src/sensitivity.jl:906-907` | `simulate_split_coupled` turns invalid negative or `NaN` rates into 0. Other engines throw. | Validate. |
| L29 | `src/sensitivity.jl:1057-1083` | `compare_couplings` with a problem-level `saveat = 3.0` on (0, 10) scores t = 9 for three couplings and t = 10 for `:split`. | Pass `saveat = [t_end]`. |
| L30 | `src/rare_events.jl:948-950` (R16-L8 incomplete, loud) | An inert compartment before `R` is taken as the absorbing state, so `rare_event_exceedance_posterior` rejects a valid SIR. | Use the recovery destination. |
| L31 | `src/deterministic.jl:230, 315-324` | `continuum_sellke` adds inert compartments, such as V0 = 100, to the returned `R`. | Exclude them. |
| L32 | `src/volterra_limits.jl:618` | Outflow from driven compartments with inflow is first order in `dt`, though line 586 claims O(h²). `I` is about 5% high by day 20 at the default step. | Include half the step's inflow. |
| L33 | `src/oracles.jl:575-589` | `ctmc_absorption` at θ = 0 in `μ, A --> D; θ, A --> B; θ, B --> C` credits the derivative 1/μ to `B`. It belongs to `C`. | Find absorbing states from the rate structure, not its value. |
| L34 | `src/observations.jl:317-320` | Default prevalence uses the first autonomous species, so if `R` is declared before `I` it observes `R`. | Skip absorbing species. |
| L35 | `src/observations.jl:740-770` | The documented `observation_loglikelihood(PrevalenceSurvey(...), observed_signal(...), y)` returns `-Inf`: the signal holds counts, not proportions. | Convert, or document. |

**Converters, classifier and DSL** (files are under `src/`)

| # | Where | Trigger and wrong result | Fix |
|---|---|---|---|
| L36 | `convert.jl:764-792, 849-868` | Flow with `jump_affect!` plus any `~ Dist`: `can_convert` says yes for `JumpProblem` and `PDMPProblem`, but both constructors always throw. | Add a blocker. |
| L37 | `convert.jl:609`, `distributions.jl:3140-3142` (loud) | `γ*(1 + 0.3*cos(0.1*t)), I --> R`: `can_convert`, `ODEProblem` and `JumpProblem` all throw on a plain Markov model. | Treat time-dependent exits as driven. |
| L38 | `classify.jl:378-398` (loud) | `θ, I --> I + Tests` with `Tests` tagged as a counter makes a model with a `Gamma` dwell unsolvable. It runs without the tag. | Classify it as an entry. |
| L39 | `stratify.jl:296-297, 324, 394-397` (R15-H21 incomplete) | `k, 2I --> I + R` loses cross-stratum pairs and `mixing`. `β*I, 2S --> S + E` is rebuilt consuming one `S`. | Reject substrate stoichiometry above 1. |
| L40 | `stratify.jl:379-381, 399-401, 413-415` | `[noise_scaling = η]` is dropped, so SDE noise is wrong. | Copy all reaction metadata. |
| L41 | `adapter.jl:138-163, 177` (loud) | `S*(1 - exp(-β*I/N)), S + I => 2I` is rejected because `exp(0)` is never evaluated. | Substitute with `fold = Val(true)`. |
| L42 | `adapter.jl:121-127` | Array species are all named `(S`, so name-keyed results keep one class. | Build unique names. |
| L43 | `adapter.jl:214-219` | `compose(parent, [with_sellke(child; exits = ...)])` drops the child's dwell laws and runs exponentials. | Lift the metadata, or throw. |
| L44 | `dsl.jl:189` (R15-L37 incomplete) | `~ Gamma(3.0, 2.0), Ø --> I` skips the error that `∅` raises and runs as Poisson immigration at rate 1/6. | Accept `:Ø` here. |
| L45 | `metadata.jl:94-108` (R15-L39 incomplete) | `sellke_extend` with two `BranchSpec`s that share a label and destinations but have different weights keeps the first. | Compare weights, dwells and tags. |
| L46 | `convert.jl:1062-1068` | `allow_heterogeneity = true` with `S + 2I --> 3I` scales by E[ι], not E[ι]². | Use the catalyst multiplicity. |
| L47 | `convert.jl:2059` | `SellkeChainBinomial` with p = 1 and 49 occupants: 49·(1/49) < 1, so a competing p = 0.5 exit takes about 1.9% instead of none. | Divide directly. |
| L48 | `problem.jl:860-872` | `solve(prob, SellkeChainBinomial(); save_events = true)` ignores the option. | Throw, as for trees. |

**Documentation**
- `src/oracles.jl:639-650`: the `ball_final_size_exact` docstring is now attached to `_ball_laplace_bigfloat`, and the new n ≤ 25 limit (735-737) is undocumented (R16 regression).
- Vignettes 27:119, 24:9 and 12:9 imply trees work for every contact structure. `Households` throws.
- Vignette 24:62 omits that `sellke_residuals` rejects re-entry, births and `@infectivity` (R16-L15 incomplete).
- Vignette 24:47: tips of active cases end at the last event by default, not at the censoring time (`src/tree.jl:301`).
- Vignette 16:108: `continuum_sellke` accepts only one susceptible class and one infectious stage with a single exit.
- Vignette 23:126: Esscher tilting covers Exponential, Gamma, LogNormal and Weibull, not "arbitrary" laws. Others fall back untilted (`src/rare_events.jl:226-245`).
- Vignette 06:13: `stratify` rejects `@flow`, `@susceptibility` and `S + I + R` denominators, so not "any" network.
- Vignette 06:92: Vignette 7 compares inverters only on the damselfly model.
- Vignette 27:12: with births, convergence to `SellkeIndividual` is in distribution, not pathwise.
- Vignette 02:12: Pass 2 does not choose the engine, and `SellkeAuto` never picks `SellkeOrderStat`.
- Vignette 08:60: the count should be `Poisson(ρ τ_j)`. The code refuses this reduction when the shedder has infectivity heterogeneity.
- Vignette 22:10: `local_event_sensitivities` uses central differences (`src/gradients.jl:91`), not implicit differentiation.
- `docs/src/vignette_nonmarkovian.md:5-8`: `remake` needs `using SciMLBase`.
- `README.md:42-43`: the benchmark commands need `Pkg.instantiate()`, because the manifests are git-ignored.
- Vignette 15:336: `to_pdmp_problem` cannot load. Catalyst 17.2 needs JumpProcesses 10, and the PDMP package allows only 9.

**Round 17 focus items where I found no bug**
- `_rewrite_het_numerator_only`, the Ball recurrence, and `DegreePGF` with duals
- Chain-binomial `n_full`
- Well-mixed `saveat` and `raw_sev` on a partial step
- `driven_inf_weights` under `StatePulse`, and active-list eviction
- `_make_prior_ref_prob` and `_diag_rx_enabled`
- JumpProcesses keyword filtering
- `_should_skip_pruned_driven_founder`, apart from its tree effect in M24

## Performance Inefficiencies (Non-Bugs)

- `src/noise.jl:541-547`: harmonic thresholds are re-summed for each agent, O(N²) per class.
- `src/solvers/discrete.jl:2861-2921`: every network infection scans all in-neighbours, even with one possible reaction and no tree.
- `src/solvers/hybrid.jl:4467-4470`: heterogeneous hazards are recompiled without a cache key at an intervention when reaction lists differ.
- `ext/SellkeJumpProcessesExt.jl:242`: each `solve(prob, aggregator)` rebuilds the whole `JumpProblem`.
- `src/sensitivity.jl:220-250`: `sellke_sobol` reclassifies the model for every lane swap.
- `src/inference_ncp.jl:1363`: the whole latent vector is copied on each threshold reconstruction.
- Still open from v16:
  - `src/solvers/individual.jl:1000` builds a second driven plan for the tree check.
  - `src/solvers/individual.jl:104-115` allocates on every call.
  - `src/solvers/hybrid.jl:770-816` rebuilds the event heap for each pulse.
  - `src/inference_ncp.jl:1603-1604` simulates accepted trajectories twice.
  - `src/inference_ncp.jl:116` tests `:by_role`, but the option is `:role`, so the smaller layout is never used.
