---
type: decision
title: ADR-004 — Philox4x64 Keyed Quantile Noise Tape (SellkeNoise), Exact Likelihood-Free beta_interval & Replay Contract
description: Freezing Philox4x64 (128-bit key, 256-bit counter), invlogccdf tail-safe quantile mapping, explicit rank/agent_id dwell keying, floating-point-aware pathwise identity, and Rao-Blackwellised beta_interval.
tags:
  - decision
  - coupling
  - variance-reduction
  - reproducibility
  - inference
status: frozen
updated: 2026-12-09
---

# ADR-004: Philox4x64 Keyed Quantile Noise Tape (`SellkeNoise`), Exact Likelihood-Free `beta_interval` & Replay Contract

## Context

A 200-bit semantic key (`64+32+8+32+32+32`) overflows Philox4x32's 192-bit capacity (64-bit key + 128-bit counter). Additionally, `quantile(d, U)` suffers upper-tail cancellation near $U \to 1$, and comparing `SellkeFinalSize`'s batch sum $\frac{\beta}{N}\sum I_i$ against `SellkeIndividual`'s incrementally accumulated $\Lambda(t)$ can suffer ULP-level boundary flips under floating-point arithmetic.

## Decision

1. **Philox4x64 fixed-width layout (128-bit key + 256-bit counter = 384 bits — zero overflow, zero hash compression):**
   - **Key (128 bits):** `(seed::UInt64, replicate::UInt64)`
   - **Counter (256 bits):** `(lane::UInt64, entity_id::UInt64, sub_id::UInt64, block_step::UInt64)` — each block produces four 64-bit words `w[0:3]` (selecting lane sub-word deterministically with documented `block_step` semantics).
   - **Implementation:** Prefer a tiny zero-allocation in-house Philox4x64 kernel validated directly against the official **Random123 reference Known Answer Tests (KATs)** (avoiding per-draw RNG-object allocation).
   - **Open-interval uniform & tail-safe quantile conversion:** Map 64-bit word `w` to 53-bit open-interval uniform $U = ((w \gg 11) + 0.5) \cdot 2^{-53} \in (0, 1)$ and standard exponential $E = -\log(1 - U)$ (or $-\log U$). Map non-exponential dwell times via **`Distributions.invlogccdf(d, -E)`** (where supported, falling back to `quantile(d, U)`) to prevent upper-tail precision loss!
   - Dedicated `lane` constants for `LANE_Q_ORD`, `LANE_PERM`, `LANE_Q_IND`, `LANE_DWELL`, `LANE_BRANCH`, `LANE_INIT`, `LANE_REENTRY`, `LANE_CHANNEL`, `LANE_DONOR`, and `LANE_NULL`.
2. **Explicit rank / `agent_id` dwell keying & floating-point-aware pathwise identity:**
   - **Homogeneous Level-1/Level-2 replay:** Both `SellkeFinalSize` and `SellkeIndividual` consume the **exact same `LANE_Q_ORD` ordered stream** (with `SellkeIndividual` attaching an independent `LANE_PERM` permutation when labels are requested), and key all case dwell/branch draws strictly by **`(class_id, infection_rank)`** (never by event time or heap order!).
   - **Heterogeneous replay:** Both engines consume the exact same **`LANE_Q_IND`** individual thresholds and key case dwell/branch draws by **`agent_id`**.
   - **Floating-point identity contract:** Because incremental $\Lambda(t)$ accumulation and batch pressure sums can differ by a few ULPs, pathwise identity is defined either by (a) sharing one canonical pressure accumulation order, or (b) asserting exact discrete identity on all trajectories outside a pre-declared $\epsilon$-margin around threshold crossings, verified against `BigFloat` replay. Bitwise trajectory guarantees are scoped to a tested Julia/library environment.
3. **Closed-form single-type `beta_interval` & exact likelihood-free (Rao–Blackwellised) inference:**
   - For single-type Level-1 models with ordered thresholds $Q_{(k)}$ and cumulative unscaled pressure $S_k = \sum_{j \le k + m} I_j$:
     $$L_z = \max_{0 \le k < z} \frac{N Q_{(k+1)}}{S_k}, \qquad \{\beta \ge 0 : Z(\beta) = z\} = [L_z, L_{z+1})$$
     (endpoint inclusion matching the `<=` crossing rule; $L_0 = 0$, $L_{n+1} = \infty$; empty if $L_z \ge L_{z+1}$). Use this closed form as both implementation and oracle; reserve monotone bisection strictly for multitype scalar multipliers on $B$.
   - Given a prior $\pi(\beta)$ independent of the tape, sampling $\beta \sim \pi \mid A$ and weighting each tape by $\Pi(A)$ targets the **exact posterior** (exact likelihood-free / Rao–Blackwellised inference, not merely approximate ABC), and the sample mean of $\Pi(A)$ is an **unbiased marginal-evidence estimate**! Report effective sample size (ESS) and document weight degeneracy when $\Pi(A)$ is small.

## Consequences

- **Positive:** Collision-free 384-bit Philox4x64 layout with zero allocation; tail-accurate dwell quantiles via `invlogccdf`; mathematically airtight floating-point replay contract; closed-form `beta_interval` + unbiased evidence estimator.
- **Trade-off:** Custom distributions without `invlogccdf`/`quantile` fall back to keyed per-agent streams (documented as non-quantile-coupled).

## Related Notes

- [Coupling, Transmission Trees & Ecosystem Bridges](../architecture/coupling-and-trees.md)
- [ADR-002: Tiered Engine Hierarchy](adr-002-engine-hierarchy.md)
- [ADR-008: Multi-Oracle Verification Strategy](adr-008-verification-strategy.md)
