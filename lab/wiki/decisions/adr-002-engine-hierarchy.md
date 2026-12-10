---
type: decision
title: ADR-002 — Tiered Engine Hierarchy & Explicit v0.1 Trajectory Engine
description: Freezing SellkeRTC, SellkeFinalSize, and SellkeIndividual as the v0.1 engine trio, demoting SellkeOrderStat to a post-v0.1 :counts optimization, and scoping network/hybrid engines cleanly.
tags:
  - decision
  - solvers
  - performance
  - memory
  - rtc
status: frozen
updated: 2026-12-09
---

# ADR-002: Tiered Engine Hierarchy & Explicit v0.1 Trajectory Engine

## Context

`Sellke.jl` requires a tight, verifiable v0.1 core while preserving a clear path to large-$N$ count optimizations, contact networks, and continuous-hazard PDMPs. Earlier drafts left the v0.1 trajectory engine unnamed and over-restricted Rényi streams by model class rather than equivalence contract (for `:counts`, a species-independent competing exit removes a uniformly random unreached susceptible, so decrementing `n` preserves the exact count law by memorylessness—only `:labelled` and `:coupled` identity with `SellkeIndividual` break).

## Decision

1. **Explicit v0.1 Core Engine Trio (Milestones 1–2):**
   - **`SellkeRTC()`:** Reference reaction-level Random Time Change (residual budgets $B_j = P_j - A_j$, Anderson MNRM) scoped strictly to the supported pure-jump Markov subset with legal rates and updates. Never silently runs Sellke dwell metadata on a CTMC surrogate.
   - **`SellkeFinalSize()`:** Dedicated time-free Level-1 least-closure query (`final_size(model, u0, noise)`, separate from trajectory `solve`) using lazy Rényi spacings (`LANE_Q_ORD`) for homogeneous classes and sorted/heap thresholds (`LANE_Q_IND`) for heterogeneous $\alpha_i$.
   - **`SellkeIndividual()` (the explicit v0.1 trajectory engine):** General well-mixed / multi-type threshold engine supporting competing driven exit groups, heterogeneity, SIRS/open populations, and full shared-noise replay. In the homogeneous case, `SellkeIndividual` consumes the **exact same `LANE_Q_ORD` stream** (plus an independent `LANE_PERM` permutation lane when labels are needed), guaranteeing shared-noise replay with `SellkeFinalSize`. Uses a **deterministic event-count rebasing schedule** (reporting rebasing epochs in the solution) so floating-point replay is never perturbed by adaptive rebasing.
2. **Post-v0.1 Specialized Engines (Milestones 3–4):**
   - **`SellkeOrderStat()` (post-v0.1 `:counts`-contract optimization):** Restricted by **contract** (`equivalence == :counts`, [ADR-005](adr-005-classification-and-equivalence.md)), not model class—safe for homogeneous classes including species-independent competing exits under `:counts`, never used for `:labelled` or `:coupled`.
   - **`SellkeHybrid()` / `SellkeRenewal()` (Milestone 3):** Calendar-time augmented-ODE reference first, then CHV / Thinning / Quadrature ([ADR-007](adr-007-chv-and-pdmp.md)).
   - **`SellkeNetwork()` (Milestone 4):** Event-driven indexed min-heap engine (Bootsma & van Boven 2026) for `Graphs.jl` networks + two-level global/household mixing; complexity governed by adjacency updates plus heap operations.
3. **Three orthogonal dispatch constraints:** Model class, requested output (`final_size` vs. trajectory vs. tree), and equivalence contract (`:counts`, `:labelled`, `:coupled`) are evaluated independently by `SellkeAuto()`.

## Consequences

- **Positive:** v0.1 delivers a rock-solid 3-engine core (`SellkeRTC`, `SellkeFinalSize`, `SellkeIndividual`) with unambiguous shared-noise replay and zero scope bloat; specialized engines slot in cleanly behind the same `SellkeModelIR`.
- **Trade-off:** Homogeneous $N = 10^8$ constant-threshold-memory trajectories arrive in the post-v0.1 `SellkeOrderStat` optimization (while `SellkeFinalSize` already achieves $O(Z)$ scaling in v0.1).

## Related Notes

- [Solver Suite, PDMP/CHV & Data Structures](../architecture/solver-suite.md)
- [ADR-004: Philox4x64 Keyed Quantile Noise Tape](adr-004-quantile-noise-tape.md)
- [ADR-005: Two-Pass Structural/Parametric Classification](adr-005-classification-and-equivalence.md)
