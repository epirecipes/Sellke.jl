---
type: decision
title: ADR-011 — Discrete Surveillance Contracts, Episode Views, Keyed First-Report Marks & Checkpointed Branching (S0–S3)
description: Portable discrete-time simulation improvements in Sellke.jl supporting the five-manuscript DDSA/adaptive-surveillance programme without adding downstream dependencies: exact discrete parity fixtures (S0), read-only episode extraction and capability reporting (S1), Philox-keyed first-report marks and cohort allocation (S2), and checkpoint/fork/advance branching for well-mixed SellkeDiscrete (S3).
tags:
  - decision
  - discrete
  - surveillance
  - observations
  - episodes
  - checkpointing
  - noise
status: frozen
updated: 2026-12-26
---

# ADR-011: Discrete Surveillance Contracts, Episode Views, Keyed First-Report Marks & Checkpointed Branching (`S0`–`S3`)

## Context

The five-manuscript epidemic surveillance and adaptive-control research programme (`DDSA_five_manuscript_programme.md`, Section 5) uses `Sellke.jl` as its stochastic epidemic simulator alongside `DiscreteDynamicSurvivalAnalysis.jl`, `ComposableRecurrences.jl`, and `DecisionAnalysis.jl`. Crucially, `Sellke.jl` must remain completely independent of downstream packages (no dependencies on `DiscreteDynamicSurvivalAnalysis`, `ComposableRecurrences`, `DecisionAnalysis`, `Turing`, or CIRM schemas), while providing four portable, reusable simulator primitives (`S0`–`S3`):

1. **`S0` — Discrete surveillance parity suite:** Independent verification of synchronous chain-binomial SIR conventions, analytical boundary derivatives, absorbing/edge cases, deterministic 1-step durations, and empirical `SellkeDiscrete` convergence against `ExactDiscreteOracle`.
2. **`S1` — Read-only episode extraction & capability reporting:** A thin, truthful read-only adapter over `SellkeSolution` (`TransmissionTree` / `EventLedger` / `retcode` / `observation_mode`) so downstream observation protocols can extract case episodes when supported and receive an explicit capability diagnosis when unsupported (never fabricating individual entry–exit links from anonymous `EventLedger` reaction streams or confusing `:lazy_ord` rank indices with cross-policy person identity).
3. **`S2` — Keyed first-report marks & cohort multinomial allocation:** Semantically keyed observation samplers strictly decoupled from infection thresholds `Q_i` (because `Q_i` is conditioned on infection time and reusing it induces spurious dependence), preserving `DelayedReporting`'s intentional rejection of `BinomialReporting` and `PrevalenceSurvey`.
4. **`S3` — Checkpointed branching for well-mixed `SellkeDiscrete`:** Incremental stepping (`start_discrete`, `advance_to!`), immutable state snapshotting (`checkpoint`), isolated branching (`fork_state`), dynamic parameter-effect scheduling (`schedule_effect!`), and non-mutating solution extraction (`finalize_solution`) matching full replay (`solve` with scheduled interventions) bit-for-bit.

`S4` (action-indexed oracle wrappers / transition reward moments) and `S5` (structured-contact scheduled interventions) are explicitly deferred as optional/future work outside this ADR.

## Decision

### 1. `S0` — Discrete Surveillance Parity Fixtures (`test/discrete_surveillance_parity.jl`)

- Add `test/discrete_surveillance_parity.jl` (registered in `test/runtests.jl`) using only `Sellke` and existing test dependencies.
- Independently construct hand-enumerated synchronous binomial SIR transition matrices (`C_k ~ Binomial(S_{k-1}, 1 - exp(-β I_{k-1} dt / N))`, `D_k ~ Binomial(I_{k-1}, 1 - exp(-γ dt))`, conditionally independent given `(S_{k-1}, I_{k-1})`) and compare every entry, row sum, analytical derivative (`∂P/∂β`, `∂P/∂γ`), and absorbing state against `build_discrete_sir_oracle`.
- Cover `E0` (`S0=2, I0=1, N=3, dt=1, β=3 log 2, γ=log 2`), pre-removed states (`N > S0 + I0`), boundary/absorbing regimes (`I0=0`, `S0=0`, `β=0`), non-unit `dt`, near-certain exits (`γ dt ∈ {10, 50}`), deterministic 1-step duration (`Dirac(1.0)`), and Monte Carlo parity of `SellkeDiscrete(; dt=..., hazard_mode=:exp_survival)` with declared binomial standard-error tolerances.

### 2. `S1` — Read-Only Episode Extraction & Capabilities (`src/episodes.jl`)

Export `EpisodeCapabilities`, `EpisodeRecord`, `episode_capabilities`, and `each_episode`:

- **`EpisodeCapabilities`** (returned by `episode_capabilities(sol::SellkeSolution)`):
  - `has_episodes::Bool`, `source::Symbol` (`:transmission_tree` or `:none`)
  - `has_case_id::Bool`, `has_stable_entity_id::Bool`, `has_donor::Bool`, `has_origin::Bool`, `has_compartment::Bool`
  - `has_reinfection::Bool` (detects directed return cycles from post-driven species back into driven classes over realized nonzero active reactions across attained intervention epochs — ignoring zero-valued updates and unattained post-`MaxIters` epochs — as well as duplicate/multi-visit entity keys; distinguishes one-way recruitment precursors like `J -> S` from true reinfection cycles)
  - `has_exact_horizon::Bool`, `horizon_time::Float64`, `retcode::SciMLBase.ReturnCode.T`, `is_complete_save::Bool` (`horizon_time` uses the solver's persisted `attained_time` separately from absorbing-state padded `saveat` endpoints when available, never extending finite horizons with later timestamps)
  - `reasons::Vector{String}` explaining every limitation or rejection.
- **`EpisodeRecord`** (immutable element returned by `each_episode(sol::SellkeSolution; allow_incomplete::Bool = false)`):
  - `case_id::Int` (per-realization unique episode identifier)
  - `entity_id::Union{Nothing, UInt64}` (packed Philox entity/visit key when present, kept distinct from `case_id`; `has_stable_entity_id` is `true` only for 1:1 person/node identity without dynamic entries, pulses, dynamic driven-pool recruitment, or reinfection — checking effective compiled pool initialization even when transmission starts at `0.0` and is activated later; under structured reinfection `entity_id` encodes `(visit << 48) | node_id` visit identity so `has_stable_entity_id` is `false`, while well-mixed `:lazy_ord` rank indices always have `has_stable_entity_id = false`)
  - `entry_time::Float64`
  - `exit_time::Union{Nothing, Float64}` (`nothing` when right-censored at `horizon_time`)
  - `censored::Bool`, `censor_time::Float64`
  - `origin::Symbol` (`:founder`, `:transmission`, `:import`, `:pulse`, or `:unknown` when `infector == 0` cannot be disambiguated, including `t == t0` transfer pulses)
  - `compartment::Symbol`
  - `donor_case_id::Union{Nothing, Int}`, `donor_compartment::Union{Nothing, Symbol}`
- **Contracts:**
  - Never infer symptom onset from `entry_time`.
  - Never fabricate individual entry–exit pairings from an anonymous `EventLedger(times, reaction_ids)`.
  - Preserve founder episodes even when transmission is parametrically pruned (`β == 0.0`) using one shared structural infection-seed definition (restricted to genuine catalytic/donor infection reactions, never pulling non-infection exits like `S --> R` into the infectious subsystem), and reject incomplete empty trees if structurally infectious compartments had positive initial occupancy.
  - Interpret `TransmissionTree.recovery_time == Inf` (or `> horizon_time`) as right-censored at `horizon_time`.
  - Reject `sol.retcode != SciMLBase.ReturnCode.Success` unless `allow_incomplete = true`.
  - Zero effect on simulation draws; no large optional records enabled by default.

### 3. `S2` — Philox Observation Sub-Lanes, First-Report Marks & Cohort Allocation (`src/noise.jl`, `src/observations.jl`)

- **Dedicated Observation Lane Layout (preserving lanes `1`–`23` untouched):**
  - `LANE_OBS_CAPTURE  = UInt64(24)` — ascertainment / capture indicator draws
  - `LANE_OBS_DELAY    = UInt64(25)` — conditional reporting delay draws, second cumulative hazard thresholds, and cohort multinomial draws
  - `LANE_OBS_LINKAGE  = UInt64(26)` — date / onset / contact linkage draws
  - `LANE_OBS_REVISION = UInt64(27)` — record revision / supersession draws
  - `LANE_OBS_AVAIL    = UInt64(28)` — turnaround / availability draws
  - `LANE_OBS_TEST     = UInt64(29)` — diagnostic test error draws
  - All existing lanes (`LANE_Q_ORD = 1` through `LANE_MARK_OBS = 23`) remain bit-for-bit unchanged.
- **Individual First-Report Marking (`FirstReportMark`, `mark_first_report`, `mark_first_report_hazard`):**
  - Export `FirstReportMark` (`captured`, `delay`, `report_step`, `visible`, `status ∈ {:reported, :late, :tail, :never}`, `method`).
  - `mark_first_report(noise, entry_step, α, delay_pmf; entity_id, episode_id=1, attempt=1, tail_prob=0.0, cutoff=nothing, method=:two_draw)` supports three marginally equivalent defective first-report samplers strictly independent of infection thresholds `Q_i`:
    1. `:two_draw` — independent `U_c` (`LANE_OBS_CAPTURE`) and `U_d` (`LANE_OBS_DELAY`) so varying `α` preserves delays of shared captured cases.
    2. `:one_draw` — single `U` (`LANE_OBS_CAPTURE`), returning `:never` for `U >= α` and inverting `delay_pmf` at `U / α` otherwise (guarded at `α == 0`).
    3. `:hazard` — fresh unit-exponential threshold (`LANE_OBS_DELAY`) against $\sum_{j=0}^d -\log(1 - r_j)$ with defective discrete hazard $r_j = \alpha h_j / [1 - \alpha H(j-1)]$.
  - `mark_first_report_hazard(noise, entry_step, r_hazards; entity_id, episode_id=1, attempt=1, cutoff=nothing)` supports time-varying conditional reporting hazards directly (e.g., staffing shifts affecting pending reports).
  - **Cutoff and tail semantics:** When `tail_prob > 0`, captured outcomes falling into the unspecified tail beyond `delay_pmf`'s finite support return `captured = true, delay = nothing, report_step = nothing, visible = false, status = :tail` (regardless of `cutoff`, since the exact calendar report step is unobserved). Finite-lag captured outcomes return `:reported` (`visible = true`) when `cutoff === nothing || report_step <= cutoff`, and `:late` (`visible = false`) when `report_step > cutoff`, both distinct from `:never` (`captured = false`). Accepted conditional masses within `1e-9` of unity are normalized so `α == 1.0` never produces phantom `:never` mass.
- **Cohort Multinomial Allocation (`CohortFirstReportAllocation`, `allocate_first_reports`, `aggregate_report_totals`):**
  - Exact sequential conditional-binomial sampling of $(Z_{k,0}, \dots, Z_{k,D}, Z_{k,\mathrm{tail}}, Z_{k,\infty}) \mid C_k \sim \mathrm{Multinomial}(C_k; \alpha h_0, \dots, \alpha h_D, \alpha p_{\mathrm{tail}}, 1 - \alpha)$ keyed deterministically on `(LANE_OBS_DELAY, cohort_step, stream_id, attempt)`.
  - Guarantees exact conservation (`sum(lag_counts) + tail_count + never_count == n_entrants`), exact negative off-diagonal conditional covariance `-C_k p_d p_e`, row-order invariance, and thread invariance.
- **Boundary Contract:** `DelayedReporting` and its intentional rejection of `BinomialReporting` / `PrevalenceSurvey` remain untouched; no product likelihood is silently substituted for delayed binomial totals.

### 4. `S3` — Checkpointed Branching for Well-Mixed `SellkeDiscrete` (`src/solvers/discrete.jl`)

Export `DiscreteSimulationState`, `DiscreteCheckpoint`, `start_discrete`, `advance_to!`, `checkpoint`, `fork_state`, `schedule_effect!`, and `finalize_solution`:

- **Supported Domain:** Well-mixed `SellkeDiscrete` (`alg.contact isa WellMixed`) with parameter-update effects. Rejects structured contacts (`NetworkContact`, `Households`, `MultiLayer`, `SpatialKernel`), `StatePulse` / `TransferEffect` interventions, backward/stale timestamps, and `target_time > t_end` with explicit `ArgumentError`s.
- **Exact Replay Parity Contracts:**
  - `start_discrete(prob, alg, noise=prob.noise; saveat=nothing, save_events=nothing, save_transmission_tree=nothing, maxevents=nothing, mutable_params=Symbol[])` resolves recording defaults from `prob.kwargs` identically to `solve` (using `:full_events` / `:sampled` observation modes), preserves Level-1 destination selection (`l1_arg`) identically to `solve`, and passes `mutable_params ∪ touched(alg.interventions)` into `classify_params` so parameters scheduled to change from zero are not pruned at `t0`.
  - `advance_to!(state, target_time)` preserves the original `(t0, dt, t_end)` step grid (`_build_discrete_step_range(t0, dt, t_end)`), executes only steps with `t_next <= target_time + tol`, enforces the original unbounded `maxevents` step budget across finite reviews, commits `step_idx` only when a transition actually commits, runs periodic hazard rebasing through one shared accounting helper across initialization, steps, and intervention drains, applies any due scheduled interventions in `(t_prev, t_cur]` at step boundaries before saving, and pauses cleanly at `target_time`.
  - `schedule_effect!(state, effect, time; carry_autonomous=nothing)` accepts `ScheduledIntervention` (without `state_pulses`), `Pair{Symbol,<:Real}`, vectors/dicts of parameter pairs, `Pair{Symbol,<:AbstractInterventionEffect}` (`ScaleEffect`, `SetEffect`, `AddEffect`, `CapEffect`, `FloorEffect`), or `TimeSpan` parameter `InterventionAtom`s. Composes overlapping dynamic spans (including pre-start active `InterventionProgram` spans compiled against unmodified baseline parameters) via `InterventionProgram` algebra while preserving each atom's `carry_autonomous` flag, validates `support.lo == time`, and uniformly rejects stale timestamps, `time > t_end`, unknown parameters, or any activation of a reaction (driven, entry, or autonomous) pruned at `t0` without `mutable_params`. When `time == state.st.t` (within tolerance), applies immediately via `_apply_state_due_ivs!` using the exact same `st.iv_cursor` increment as full replay.
  - `checkpoint(state)` deep-copies every mutable state component — `_DiscreteLoopState`, `u`, `u_counts`, `u_eff`, `u_eff_exp`, `raw_sev`, `Λ`, `total_Λ`, `ΔΛ`, `Λ_old`, `Λ_val`, `Λ_exp`, `ΔΛ_val`, `ΔΛ_exp`, `pools` (heaps, bitmasks, overflow heaps/dicts), `event_heap`, `absorbing_occ`, `active_inf_pool`, `driven_inf_weights`, `_TreeTracker` (including every `_FenwickPool`), `cur_pvals`, `auto_exits_vec` and `epoch_specs` (including nested `CompiledAutonomousExit` arrays), `l1_arg` (`Level1Data` matrices), `alg` (`interventions` payloads), `driven_h_exprs`, `entry_p_exprs`, `epoch_times`, `sus_dists`, `inf_dists`, `prob_info`, `entry_key`, `save_grid`, `ivs`/`ivs_init` (including nested `updates` vectors), `effect_atoms`, `ts`/`us`, `ev_times`/`ev_rxs` — and records a structural `fingerprint::UInt64` and `schema_version::Int`.
  - `fork_state(snap)` returns an isolated `DiscreteSimulationState` clone; mutating or advancing any branch cannot affect `snap`, its parent, or any sibling.
  - `finalize_solution(state)` returns a `SellkeSolution` snapshot carrying explicit `attained_time = state.st.t` without mutating any live container (including per-agent heaps). For live mid-run prefixes, it bounds `prob.tspan = (t0, state.st.t)`, never flushes future `saveat` points, and sets `observation_mode` to `:prefix` or `:prefix_sampled`.

## Consequences

- **Positive:** Unblocks all five DDSA/surveillance manuscripts with zero upstream coupling to downstream inference or decision packages; every existing `Sellke.jl` API, lane (`1`–`23`), and random stream remains bit-for-bit reproducible; `S3` branching is verified directly against full replay.
- **Trade-off:** `StatePulse` dynamic branching and structured-contact scheduled control remain explicitly rejected until pre/post-pulse snapshot contracts (`S3` follow-up) and structured contact interventions (`S5`) are separately specified and verified.

## Related Notes

- [ADR-004: Philox4x64 Keyed Quantile Noise Tape (`SellkeNoise`)](adr-004-quantile-noise-tape.md)
- [ADR-005: Two-Pass Structural/Parametric Classification & Equivalence](adr-005-classification-and-equivalence.md)
- [ADR-008: Multi-Oracle Verification Strategy](adr-008-verification-strategy.md)
