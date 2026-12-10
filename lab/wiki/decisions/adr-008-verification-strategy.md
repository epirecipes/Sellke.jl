---
type: decision
title: ADR-008 — Multi-Oracle Verification Strategy (Milestone-Aligned Gates, Erlang CTMC & Valid Calibration)
description: Freezing a four-layer milestone-aligned verification strategy adding Erlang/phase-type CTMC trajectory oracles, exact Rational{BigInt} Ball solves, floating-point-aware identity gates, and proper statistical calibration.
tags:
  - decision
  - verification
  - testing
  - validation
status: frozen
updated: 2026-12-09
---

# ADR-008: Multi-Oracle Verification Strategy (Milestone-Aligned Gates, Erlang CTMC & Valid Calibration)

## Context

Verification gates must match the exact features built at each milestone, separate deterministic checks from Monte Carlo checks, account for floating-point summation differences in pathwise replay and $t/c$ scaling, and validate non-exponential **trajectory** laws (not just final sizes).

## Decision

Freeze a **four-layer, milestone-aligned verification protocol** ([Verification Matrix](../roadmap/verification-matrix.md)):

1. **Layer 1 — Deterministic CI Gates (zero flakiness, strictly milestone-scoped):**
   - *M0 (Adapter & Metadata Spike):* Catalyst adapter parity (propensities **and** net updates against generated jumps across combinatoric flags, repeated substrates, catalysts, `only_use_rate`, boundary counts, namespaced subsystem); `setmetadata` survival through `complete`/`flatten`/`compose`/`extend`/`remake`; structured rejection diagnostics.
   - *M1 (Classifier & `SellkeRTC`):* `T1`–`T20` classification (distinct `T7a`/`T7b`; **`T11` classify-only at M1**, simulated at M3) + adversarial false-linearity / nearly-rank-1 / sink-exit / positive-at-zero `only_use_rate` fixtures; hand-worked injected-tape RTC traces; homogeneous CTMC inverse time-scaling ($\times c \implies t/c$ verified outside an $\epsilon$-margin / against `BigFloat`); `saveat` & thread invariance.
   - *M2 (v0.1 Core):* `T21` dwell classification; Random123 KAT golden vectors for Philox4x64; **floating-point-aware pathwise identity** between `SellkeFinalSize` and `SellkeIndividual` on `T1`–`T7a`, `T8`, `T9`, `T21` run to completion (using shared canonical pressure accumulation or asserting exact discrete match outside a pre-declared $\epsilon$-margin verified via `BigFloat` replay); closed-form single-type `beta_interval` exact containment & endpoint checks; SciMLBase executable interface tests (`remake`, `EnsembleProblem`, symbolic indexing, piecewise-constant interpolation, `retcode`).
   - *M3 (Hybrid):* `T11` & environmental PDMP tests; calendar-time reference vs. `JumpProcesses` `VariableRateJump` / `Coevolve`; M3b CHV vs. calendar-time reference across zero-rate plateaus, finite total hazard, scheduled preemption, and null jumps using deterministic error envelopes & replicated convergence checks.
2. **Layer 2 — Independent Exact Oracles (never built via `Sellke.jl`'s compiler):**
   - Embedded-chain DP exact Markov SIR final-size PMF.
   - Ball (1986) triangular system: **exact `Rational{BigInt}`** for integer-shape Gamma with rational parameters; precision-refined **1024-bit `BigFloat`** for `Dirac` (cross-checked against DP oracle at small $N$).
   - Independent small-$N$ **dense CTMC matrix-exponential / uniformisation oracle** for transient PMFs & absorption $(I - P_{TT})B = P_{TA}$—**extended in M2 with Erlang / phase-type CTMC chains** to validate non-exponential **trajectory** laws (including `BranchingSojourn` and `CompetingRisks` of Erlangs!).
   - Closed-form pure-death, immigration-death, competing-constant-exit, and non-homogeneous Poisson laws.
   - Small-graph ($N \le 10$, $2^N$-state) exact dense CTMC oracle before `SellkeNetwork` lands in M4.
3. **Layer 3 — Calibrated Statistical Gates (explicitly separated from deterministic Layer 1):**
   - Move the Monte Carlo coupled-ABC interval-mass weighting test here (or validate deterministically via exact enumeration at small $N$ in Layer 1) and check unbiasedness of the evidence estimate (mean $\Pi(A)$) and ESS reporting.
   - Validate `sellke_residuals` via right-censored survival / independent null calibration (never naive uncensored one-sample KS).
   - Handle atoms and right-censoring explicitly in peak and extinction time tests; pre-declare test families, effect-size bounds, Monte Carlo SE, power, and Holm multiplicity correction under fixed `StableRNGs` seeds.

## Consequences

- **Positive:** Eliminates every floating-point and milestone-ordering trap in the test suite; adds exact Erlang CTMC trajectory validation for non-exponential models; keeps Layer 1 strictly deterministic.
- **Trade-off:** Implementing exact Erlang CTMC expansion and `BigFloat` margin replay adds modest M2 test code with high correctness payoff.

## Related Notes

- [Statistical & Analytical Verification Matrix](../roadmap/verification-matrix.md)
- [Phased Implementation Plan](../roadmap/implementation-phases.md)
