---
type: decision
title: ADR-014 — Compositional Dual Trajectories (Open Epidemic Machines, Stateful Observation Channels & Belief/Control Feedback) in Sellke.Experimental
description: Factor stochastic outbreak-surveillance-control loops in Sellke.Experimental into three independently swappable synchronous Moore machines — AbstractEpidemicMachine, AbstractObservationChannel, and AbstractBeliefController — wired by run_dual_trajectory with domain-separated RNG streams, exact structural non-leakage, keyed surveillance counterfactuals, and synchronous parallel CoupledPopulationsMachine composition.
tags:
  - decision
  - experimental
  - compositionality
  - dual-trajectories
  - surveillance
  - open-machines
  - counterfactuals
  - rbpf
  - smc2
status: frozen
updated: 2026-12-30
---

# ADR-014: Compositional Dual Trajectories (Open Epidemic Machines, Stateful Observation Channels & Belief/Control Feedback) in `Sellke.Experimental`

## Context

Realistic outbreak modeling and intervention evaluation inherently involve **two coupled trajectories** evolving in lockstep:

1. **The true latent epidemic trajectory** $X_0, X_1, \dots, X_K$ (infections, compartments, network states, and applied control actions $A_k$), and
2. **The observed / surveillance / belief trajectory** $(O_k, Y_k, B_k, U_k)$ (pending lab or case-reporting queues $O_k$, imperfect delayed reports or diagnostic tests $Y_k$, $\mathcal{F}_k^{\text{obs}}$-adapted posterior beliefs or policy triggers $B_k$, and active testing effort $U_k$).

Core `Sellke` already provides post-hoc observation models (`observe`), dynamic discrete stepping (`start_discrete` / `advance_to!` / `schedule_effect!`), and keyed Philox4x64 noise coupling (`SellkeNoise`), while `Sellke.Experimental` (ADR-013) provides online individual-level Bayesian filters (`OnlineRBPFSurveillance`, `OnlineSMC2Surveillance`). However, composing **arbitrary** latent epidemic dynamics with **stateful** observation channels (reporting-delay queues, lab turnaround queues) and **closed-loop** controllers — while structurally guaranteeing non-leakage (controllers never inspect latent $X_k$) and enabling exact common-random-numbers (CRN) counterfactuals across surveillance designs — lacked a unified compositional abstraction.

Drawing on the Moore-machine / open dynamical system factorization of stochastic epidemic models (where each component exposes a read-only state snapshot and transitions synchronously without algebraic loops), we prototype a clean three-machine compositional architecture inside `Sellke.Experimental`.

## Decision

Implement and export the **Compositional Dual Trajectories** stack inside `Sellke.Experimental` (`src/dual_trajectories.jl`, included from `src/experimental.jl`):

### 1. Three-Machine Open Interface & Structural Non-Leakage

Export:
- `AbstractEpidemicMachine` (`read_true_state`, `step_epidemic!`)
- `AbstractObservationChannel` (`read_obs_state`, `observe_step!`)
- `AbstractBeliefController` (`predict_belief!`, `choose_test_action`, `assimilate_and_control!`, `read_belief_state`)
- `DualTrajectory` (recording `steps`, `true_states`, `obs_states`, `observations`, `belief_states`, `test_actions`, `control_actions`, and `(epi_seed, obs_seed, ctrl_seed)`)
- `run_dual_trajectory` and `compare_surveillance_counterfactuals`

**Causal Timing & Non-Leakage Contract (`run_dual_trajectory`):**
At each discrete step $k = 0, \dots, K$, using three domain-separated random streams (`:sellke_dual_epi`, `:sellke_dual_obs`, `:sellke_dual_ctrl`):
1. For $k > 0$: advance `epi` under $A_{k-1}$ (`step_epidemic!`) and advance `ctrl`'s predictive belief (`predict_belief!`).
2. Snapshot immutable latent state $X_k = \texttt{read\_true\_state}(\texttt{epi})$.
3. Choose testing action $U_k = \texttt{choose\_test\_action}(\texttt{ctrl}, k, \omega_{\text{ctrl}})$ using only $\mathcal{F}_{k-1}^{\text{obs}}$.
4. Emit $Y_k = \texttt{observe\_step!}(\texttt{obs}, X_k, U_k, \omega_{\text{obs}})$ and snapshot observation/queue state $O_k$.
5. Assimilate $Y_k$ into `ctrl` (`assimilate_and_control!`) — **never passing $X_k$ or `epi`** — producing control action $A_k$ effective on step $k \to k+1$, and snapshot belief/policy state $B_k$.

Upfront compatibility validation (`_dt_validate_composition`) rejects mismatched population sizes $N$, rejects `turnaround_delay > 0` paired with step-$k$ online RBPF/SMC² filters, and checks assay `(sensitivity, specificity, target)` consistency unless `allow_misspecified_assay = true` is explicitly requested (in which case both test selection and likelihood assimilation consistently use the controller's assumed assay).

### 2. Latent Epidemic Machines

- **`SellkeDiscreteMachine`:** Wraps core `start_discrete` / `advance_to!` / `schedule_effect!` on keyed `SellkeNoise(epi_seed, 1)` with `save_events = true`.
  - Counts exact step incidence `new_infections` directly from reaction firings in `state.ev_rxs` over $(t_{k-1}, t_k]$ (auto-detecting reactions that consume `susceptible_species` and produce another species, or via explicit `incidence_reactions`; emits `missing` if both are `nothing`). Thus SIRS waning and births/deaths never mask true infections.
  - Forwards targeted `Pair{Symbol, <:Real}`, `Pair{Symbol, <:AbstractInterventionEffect}`, `AbstractVector{<:Pair}`, `AbstractDict{Symbol, <:Real}`, `ScheduledIntervention` (rejecting non-empty `state_pulses`), and `InterventionAtom` directly to `schedule_effect!`, preserving core `carry_autonomous` defaults and recording `control_history` atomically only after validation succeeds.
  - Rejects bare untargeted `AbstractInterventionEffect`s, enforces finite problem horizon `t_end` (never manufacturing frozen post-horizon steps), and checks `st.retcode == SciMLBase.ReturnCode.Success`.
- **`NetworkSIRMachine`:** Discrete-time individual-level network SIR with exact log-survival arithmetic (`_sp_log1m` / `_sp_one_minus_exp`), atomic validation of `:isolate_nodes`, `:edge_scale` (linear edge scaling), and `:hazard_scale` (exact hazard scaling $(1-p)^h$), rejecting unknown `NamedTuple` keys.
- **`LocalSIRPop` & `CoupledPopulationsMachine`:** Synchronous parallel Moore-machine wiring of $L$ local open SIR populations via mixing matrix `β_matrix` (cloning each `LocalSIRPop` on construction to prevent mutable aliasing, enforcing a common `dt`, reading beginning-of-step prevalences $I_b / N_b$ before committing independent Binomial transitions so no algebraic loops occur, and validating `:β_scale` / `:β_matrix` atomically).

### 3. Stateful Observation Channels & $\mathcal{F}_k^{\text{obs}}$-Adapted Controllers

- **`DelayedCaseChannel`:** Tracks a pending-report queue over `delay_weights`, using suffix-sum multinomial sampling (zero subtraction drift) and two per-step `Xoshiro` sub-seeds so ascertainment (`Binomial(Δ, report_prob)`) and reporting-lag allocation stay RNG-decoupled (keeping daily `ascertained_today` identical across CRN scenarios that vary only `delay_weights`). Rejects negative or `missing` incidence and preserves `cumulative_reported + pending_in_queue == cumulative_ascertained`.
- **`IndividualTestingChannel`:** Supports lab turnaround delay `turnaround_delay >= 0` with atomic node-index batch validation before mutating queue/counters/RNG, releasing `(step, tests, outcomes, positive_nodes)` and preserving `tests_collected == results_released + pending_in_lab`.
- **Controllers:**
  - `NoControlController` (open-loop observer),
  - `ObservedThresholdController` ($O(1)$ rolling observed-case hysteresis with `last_switch_step::Union{Nothing, Int}`, rejecting `release_threshold > trigger_threshold`),
  - `DelayedTriageController` (compatible with arbitrary `turnaround_delay >= 0`),
  - `RBPFTestIsolateController` (wrapping `OnlineRBPFSurveillance`, exposing `ess_before_resampling`),
  - `SMC2TestIsolateController` (wrapping `OnlineSMC2Surveillance`, tracking joint state + `(p_edge, p_rec)` parameter trajectories).

### 4. Keyed Surveillance Counterfactuals (`compare_surveillance_counterfactuals`)

Evaluates multiple `name => (make_obs, make_ctrl)` surveillance/control designs on the exact same replicate-indexed keyed epidemics (`epi_seed = obs_seed = ctrl_seed = base_seed + r`), rejects duplicate scenario names and non-finite summary values, computes paired differences $d_{r,j} = v_{r,j} - v_{r,1}$ directly before taking means/SEs (avoiding large-baseline floating-point cancellation), and reports `paired_corr` to diagnose CRN coupling strength.

## Verification & Audit Summary

- **Independent mathematical & compositional audit (`codex` / `GPT-6.3 Astra`):** Verified causal timing, zero algebraic loops, isolation timing, queue conservation, and paired SE mathematics; identified exact reaction-ledger incidence for SIRS/demography, targeted `Pair` dispatch & `state_pulses`/horizon/`retcode` guards in `SellkeDiscreteMachine`, `LocalSIRPop` cloning and common `dt` in `CoupledPopulationsMachine`, unknown `NamedTuple` key rejection, atomic batch validation in `IndividualTestingChannel`, upfront compatibility & assay consistency checks in `run_dual_trajectory`, ascertainment/delay RNG decoupling in `DelayedCaseChannel`, and cancellation-free paired differences in `compare_surveillance_counterfactuals`. All findings were remediated and covered by dedicated regression tests in `test/test_dual_trajectories_exp.jl`.

## Addendum: Lag-Aware RBPF & Online SMC² Under Delayed, Corrupted Streams (`src/lag_aware_surveillance.jl`)

Extended ADR-014 to close the loop between delayed/corrupted `IndividualTestingChannel` streams and online Bayesian network surveillance without sacrificing exactness or introducing ratio-of-estimators bias:

- **`IndividualTestingChannel` extensions:** Added stochastic `delay_weights`, independent MCAR specimen loss (`drop_prob`), `max_turnaround_delay(ch)` (using the largest strictly positive weight), unconditional per-step decoupled `(rng_assay, rng_drop, rng_lag)` sub-streams for exact CRN assay coupling across zero/positive dropout and lag scenarios, a monotonic step guard preventing duplicate queue shifts, and exact specimen conservation `tests_collected == results_released + pending_in_lab + specimens_dropped`.
- **`LagAwareRBPF` & `LagAwareSMC2` (`commit_finalized!`):**
  - Maintain a monotonically advancing committed anchor (`OnlineRBPFSurveillance` / `OnlineSMC2Surveillance`) at finalized step `committed_step = k - max_delay` plus an exact $O(d_{\max})$ real-time lookahead replay over `(committed_step, k]`.
  - Strictly separate specimen collection step $s$ from real-time isolation execution step $t \to t + 1$ (isolations are never applied retroactively during lookahead or PMMH replay).
  - Keep step $k$ open during `assimilate_tests!` so standalone callers can split boundary max-lag observations across multiple same-step calls; finalized steps commit cleanly on `step_predict!` or explicit `commit_finalized!`.
  - `LagAwareSMC2` updates outer parameter weights on the committed backbone via exact Chopin–Jacob–Papaspiliopoulos incremental likelihoods and reweights early-arrived lookahead tests without mutating the committed backbone (zero ratio-of-estimators bias).
- **Controller upgrades (`RBPFTestIsolateController` & `SMC2TestIsolateController`):** Added `max_delay >= 0`, $\mathcal{F}_{k-1}^{\text{obs}}$-adapted `exclude_pending` lab-queue deduplication (auto-expiring after `max_delay` so dropped swabs never permanently block re-testing), and `isolation_policy ∈ (:positive_on_release, :posterior_threshold, :none)` (enabling real-time belief-threshold isolation that avoids isolating already-recovered delayed positives).
- **Codex audit & verification:** Audited with read-only Codex (`GPT-6.3 Astra`); confirmed and fixed deferred-commit step closure for split max-lag batches, unconditional fixed-delay CRN substreams, positive-support `max_turnaround_delay`, rebuild `resampled` flag propagation, direct `OnlineSMC2Surveillance` isolation deduplication, and monotonic channel step validation. Verified against exact $3^N$ delayed-HMM and 1D Beta-quadrature oracles in `test/test_lag_aware_surveillance_exp.jl` and demonstrated in `vignettes/35_lag_aware_rbpf_smc2_surveillance.qmd`.

## Consequences

- `Sellke.Experimental` now supports end-to-end compositional dual-trajectory studies across compartmental (`SellkeDiscrete`), metapopulation (`CoupledPopulationsMachine`), and individual-network (`NetworkSIRMachine`) epidemics, seamlessly plugging in delayed reporting queues, stochastic lab turnaround delays, MCAR specimen dropout, threshold policies, and exact lag-aware online RBPF/SMC² Bayesian controllers.
- Core `Sellke` exports and solvers remain completely untouched.
