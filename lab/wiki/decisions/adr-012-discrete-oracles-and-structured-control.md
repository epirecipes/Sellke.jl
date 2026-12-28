---
type: decision
title: ADR-012 — Action-Indexed Discrete Oracles, Reward Moments & Structured Discrete Control (S4–S5)
description: Portable extensions to Sellke.jl implementing work packages S4 (action-indexed exact discrete oracles, multi-day epoch composition, incidence-augmented kernels, Bellman first/second transition-reward moments & sensitivities, and Catalyst discrete linear-noise moment extraction) and S5 (explicit structured discrete capability reporting, scheduled parameter & channel-specific contact interventions across NetworkContact/SpatialKernel/MultiLayer/Households, and exact two-level Households transmission trees).
tags:
  - decision
  - discrete
  - oracle
  - moments
  - structured
  - households
  - interventions
  - transmission-tree
status: frozen
updated: 2026-12-27
---

# ADR-012: Action-Indexed Discrete Oracles, Reward Moments & Structured Discrete Control (`S4`–`S5`)

## Context

Section 5 of `DDSA_five_manuscript_programme.md` defines two optional/future work packages (`S4` and `S5`) beyond the core surveillance contracts (`S0`–`S3`, ADR-011), while maintaining `Sellke.jl`'s strict independence from downstream packages (`DiscreteDynamicSurvivalAnalysis`, `ComposableRecurrences`, `DecisionAnalysis`, `Turing`, and CIRM schemas):

1. **`S4` — Action-indexed exact discrete oracles, transition-reward moments & model moment extraction:**
   - Exact decision-theoretic validation and calibration benchmarks require:
     - multiple `ExactDiscreteOracle`s indexed by admissible control actions on a **common state ordering**,
     - time-ordered multi-day epoch kernel composition $P_{\text{epoch}} = P_{a_1} \cdots P_{a_m}$ with exact chain-rule sensitivities,
     - incidence-augmented joint kernels on $(S, I, R, C)$ when observations or rewards depend on intermediate incidence rather than endpoints alone,
     - exact first and second moments, variances, cross-covariances, and analytical parameter sensitivities of cumulative transition rewards $W = \sum_{k=1}^K R_k(X_{k-1}, X_k) + R_{\mathrm{term}}(X_K)$ via backward dynamic programming (verified against independent exact path enumeration), and
     - a Catalyst/Sellke discrete reaction moment and linear-noise innovation-covariance extractor generalizing `discrete_fluctuation_covariance` from 3-state SIR to staged geometric compartmental models (e.g., SEIR / Erlang stages) with optional explicit score-weight projection.
2. **`S5` — Structured-contact scheduled control, explicit capability matrix & `Households` transmission trees:**
   - Previously, `SellkeDiscrete` rejected all scheduled interventions on structured contacts (`NetworkContact`, `SpatialKernel`, `MultiLayer`, `Households`) and rejected `save_transmission_tree = true` on `Households`.
   - Supporting structured discrete counterfactuals and P3–P5 stress tests requires:
     - an explicit queryable capability matrix (`StructuredDiscreteCapabilities`) documenting support per contact type, intervention type, identity mapping, and output (explicitly stating `supports_negative_contacts = false` so a sampled donor tree is never conflated with undocumented exposure rosters),
     - scheduled parameter interventions (`ScheduledIntervention` / `@interventions`, including `carry_autonomous`) AND channel-specific `ContactIntervention`s (`edge_scale` for `NetworkContact`/`SpatialKernel`, `β_global`/`β_local` for `Households`, `β_global`/`layer_scales` for `MultiLayer`) while continuing to reject `StatePulse`s and mismatched contact fields,
     - exact cause-conditioned `TransmissionTree` recording for two-level `Households` in `SellkeDiscrete` (selecting local vs. global donor via `LANE_DONOR` with zero perturbation to infection counts/times, and integrating with `episode_capabilities` / `each_episode`),
     - verification against an independent brute-force edge/household reference simulator.

## Decision

### 1. `S4` — Action-Indexed Oracles, Augmented Kernels, Reward Moments & Model Moment Extractor (`src/discrete_oracle_control.jl`)

Export:
- `ActionIndexedDiscreteOracle`, `build_action_indexed_sir_oracle`, `compose_epoch_kernel`
- `AugmentedDiscreteOracle`, `build_incidence_augmented_sir_oracle`, `discrete_augmented_propagate`
- `TransitionRewardMoments`, `discrete_transition_reward_moments`, `discrete_transition_reward_covariance`, `discrete_path_reward_moments`
- `DiscreteModelMoments`, `discrete_model_moments`

**Contracts:**
- `ActionIndexedDiscreteOracle` shares one canonical `(S, I, R)` state vector and `state_index` object across all admissible actions (and `_s4_check_common_oracles` validates `states`, `state_index`, and `initial_index` consistency); `compose_epoch_kernel` multiplies step matrices in chronological order and propagates exact chain-rule derivatives `∂P_epoch/∂β`, `∂P_epoch/∂γ` (with optional per-step scale weights).
- `build_incidence_augmented_sir_oracle` enforces a closed-form pre-allocation `max_states` bound before allocating any state tables, builds exact transitions on `(S, I, R, C)` tracking either reachable single-step incidence (`mode = :step`, `0 <= C <= min(S0 - S, I)`) or cumulative within-epoch incidence (`mode = :epoch`, `0 <= C <= S0 - S`), plus exact `∂P/∂β` and `∂P/∂γ`. `reset_epoch_incidence(aug, res)` linearly resets both `pmf` and `dpmf` across multi-day epochs.
- `discrete_transition_reward_moments` evaluates exact $\mathbb{E}[W]$, $\mathbb{E}[W^2]$, $\mathrm{Var}(W)$, and optional exact analytical gradients $\partial_\theta \mathbb{E}[W]$, $\partial_\theta \mathrm{Var}(W)$ via reference-shifted Sobel/Puterman backward DP (exact zero variance on constant rewards); `discrete_transition_reward_covariance` evaluates exact $\mathrm{Cov}(W_1, W_2)$ and `correlation` (`NaN` for degenerate rewards) via bilinear backward DP; `discrete_path_reward_moments` provides an independent path-enumeration oracle for small horizons.
- `discrete_model_moments(prob, K; dt, hazard_mode, score_weights)` extracts reaction stoichiometries, deterministic discrete mean-field trajectories $x_{k+1} = F(x_k)$, exact symbolic Jacobians $DF(x_k)$, conditional Multinomial competing-exit innovation covariances `R_k`/`V_k`, and linear-noise Gaussian state fluctuation covariances `Σ_{k+1} = DF(x_k) Σ_k DF(x_k)' + V_k` directly from supported autonomous well-mixed geometric/staged Catalyst models (in both `:exp_survival` and `:probability` Reed–Frost/log-survival modes, deriving autonomous rates from `CompiledAutonomousExit` and excluding declared `counter_species` from `N`, while rejecting non-memoryless dwells including unequal-mean `@branch` mixtures, `:rtc`/homodimer reactions, `@susceptibility` kernels, heterogeneity, flows, embedded interventions, structured `contact` kwargs, and non-`:fresh` initial conditions).

### 2. `S5` — Structured Discrete Capabilities, Scheduled Control & `Households` Trees (`src/solvers/discrete.jl`, `src/episodes.jl`, `src/problem.jl`)

Export:
- `ContactIntervention`
- `StructuredDiscreteCapabilities`, `structured_discrete_capabilities`

**Contracts:**
- `SellkeDiscrete` gains an optional keyword `contact_interventions::Vector{ContactIntervention} = ContactIntervention[]` (backward-compatible 8-arg constructor preserved); `ContactIntervention` validates all fields in an inner constructor and at solve/`start_discrete` time.
- Scheduled parameter interventions (`ScheduledIntervention` without `state_pulses`) and `ContactIntervention`s apply at step boundaries `(t_prev, t_cur]` before saving (including pre-`t0`, `t0`, and partial final `:probability` terminal boundaries, matching well-mixed `SellkeDiscrete`), with occupancy-independent `:probability` bound validation.
  - `NetworkContact` / `SpatialKernel`: parameter updates update `κ_vec`, `cands_by_comp`, and `auto_exits_vec` (preserving structural donor identity and infectious-subsystem reachability across zero-rate shutdown/reactivation); `ContactIntervention` allows `edge_scale >= 0` (rejects `β_global`, `β_local`, `layer_scales`).
  - `MultiLayer`: parameter updates scale relative infectivity against the fixed summed-per-compartment baseline $\max_c \sum_{r \in \mathcal{R}_c} \kappa_r^{(0)}$ (unaffected by post-horizon schedules) and autonomous exits; `ContactIntervention` allows `β_global >= 0` and `layer_scales::Vector{Float64}` matching `length(ml.layers)` (rejects `edge_scale`, `β_local`).
  - `Households`: parameter updates scale relative infectivity against the same fixed summed-per-compartment baseline and autonomous exits; `ContactIntervention` allows `β_global >= 0` and `β_local >= 0` (rejects `edge_scale`, `layer_scales`).
  - `WellMixed`: rejects non-empty `contact_interventions` in both `solve` and `start_discrete`.
  - All structured contacts continue to reject `StatePulse`s and generalized `[threshold = Dist]` clocks with explicit `ArgumentError`s.
  - Mid-flight carry and absorbing reactivation delegate directly to `_carry_event_heap` and `_reactivate_or_carry_absorbing_occ!` (advancing hop keys on reactivation and activating genuinely inactive compartments even when `carry_autonomous = false`).
- `Households` in `SellkeDiscrete` supports `save_transmission_tree = true` via exact cause-conditioned local-vs-global donor selection on `LANE_DONOR` (weighting probability-one ties by eligible donor-contact multiplicity to match `MultiLayer`/`NetworkContact`), leaving infection counts and times bit-for-bit identical to `save_transmission_tree = false`. Both `_simulate_discrete_network_graph` and `_simulate_discrete_households` persist `attained_time = t` (never emitting `saveat` timestamps past `attained_time` on `MaxIters`), and `src/episodes.jl` maps discrete interventions onto effective step boundaries and detects structured reinfection via repeated underlying node IDs + directed cycles rather than raw visit prefixes.
- `structured_discrete_capabilities` reports default-configuration capabilities (`supports_stable_entity_id` documents default availability; always check `episode_capabilities(sol).has_stable_entity_id` on the realized solution).

## Scientific Novelty Assessment

Neither `S4` nor `S5` constitutes a standalone novel theoretical discovery warranting an independent methodological research paper:
- **`S4`** combines established finite-state chain-binomial Markov chains (Bailey 1957; Ball 2019), Bellman backward moment recursions (Sobel 1982; Puterman 1994), and discrete linear-noise covariance recursions (McVinish & Pollett 2012) into exact reusable verification and decision-modeling tooling.
- **`S5`** implements exact structured-population intervention scheduling and cause-conditioned household donor attribution on top of the Ball–Mollison–Scalia-Tomba (1997) household model and Bootsma–van Boven (2026) network Sellke representation.

Accordingly, no separate theoretical manuscript is drafted for `S4`–`S5` alone. Instead, `S4`–`S5` belong naturally as (a) supporting infrastructure and stress-test engines for Papers 1–5 of the DDSA/surveillance programme, and/or (b) part of a comprehensive software paper for `Sellke.jl` as a whole.

## Consequences

- **Positive:** Completes all six work packages (`S0`–`S5`) in Section 5 of `DDSA_five_manuscript_programme.md` with zero downstream dependencies, full capability transparency, and independent-oracle verification.
- **Trade-off:** Structured-contact `StatePulse`s and structured checkpointed branching remain explicitly rejected until a concrete use case requires them.

## Related Notes

- [ADR-011: Discrete Surveillance Contracts, Episode Views, Keyed First-Report Marks & Checkpointed Branching (`S0`–`S3`)](adr-011-discrete-surveillance-and-branching.md)
- [ADR-008: Multi-Oracle Verification Strategy](adr-008-verification-strategy.md)
