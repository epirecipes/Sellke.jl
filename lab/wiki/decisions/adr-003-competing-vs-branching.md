---
type: decision
title: ADR-003 — Explicit CompetingRisks vs. BranchingSojourn Semantics & Role-Based Driven Grouping
description: Separating CompetingRisks from BranchingSojourn, specifying composite branch+external-exit mark semantics, and grouping driven exits by infection role rather than species-dependence.
tags:
  - decision
  - non-markovian
  - competing-risks
  - dsl
  - coupling
status: frozen
updated: 2026-12-09
---

# ADR-003: Explicit `CompetingRisks` vs. `BranchingSojourn` Semantics & Role-Based Driven Grouping

## Context

1. **Autonomous multi-exit compartments:** Independent $\mathrm{Exp}(q_k)$ clocks match `BranchingSojourn` with $p_k = q_k / \sum_j q_j$ and the **same total-rate dwell** $\mathrm{Exp}(\sum_j q_j)$ on every branch. For non-exponential distributions, `CompetingRisks` and `BranchingSojourn` define distinct laws.
2. **Composite `@branch` + external competing exit** (e.g., internal disease progression competing with background death `I --> ∅`): must define unambiguously when the branch mark is drawn and its initial-condition law.
3. **Driven multi-exit compartments:** Using "species-dependent" as a proxy for "infection" fails if a model has density-dependent mortality (`μ * N * S`), which would erroneously merge death into the infection exit group and couple it to $\beta$.

## Decision

1. **Autonomous compartments:**
   - Multiple bare `~ Dist` exits default to **`CompetingRisks()`** (independent latent failure times $\min_k \tau_k$, with deterministic documented tie-breaking for atoms/fixed deadlines).
   - Explicit **`@branch C begin p_k, ~ Dist_k, C --> Dest_k ... end`** (or `BranchingSojourn`) specifies routing-then-sojourn.
   - **Composite `@branch` + external competing exit (`C --> ∅`):** At compartment entry, draw the internal branch mark $k^*$ and conditional sojourn $\tau_{\text{int}} \sim F_{k^*}$ using dedicated `LANE_BRANCH` / `LANE_DWELL` keys (independently of the external exit clock $\tau_{\text{ext}}$). Thus the branch key is deterministic by entry identity even if external death wins (preserving coupling and replay invariance); if $\tau_{\text{ext}} < \tau_{\text{int}}$, the external exit fires and the scheduled internal hop is cancelled. Initial-condition semantics for the composite follow [ADR-006](adr-006-initial-conditions.md).
   - **Post-v0.1 `[misc]` multi-exit rule:** If enabled, every exit from $C$ must carry an identical `[misc]` dwell spec (disagreeing specs are a hard error); routing probabilities are $p_k = r_k / \sum_j r_j$ from the Catalyst rate constants and the shared dwell mean is $1 / \sum_j r_j$. Active exit semantics are always printed in `CompilationReport`.
2. **Role-based driven exit grouping:**
   - Group driven exits by **declared or kernel-derived infection role** (all infection exits in the infection group; each non-infection exit such as vaccination or density-dependent death in its own group), rather than raw "species-dependence". Require L1.5 rank-1 routing only within the infection group.
   - Single total-exit group + uniform cause mark remains selectable (`exit_grouping = :combined`) as an explicitly distinct coupling. Competing non-infection exits alter episode eligibility and do not guarantee general monotonicity across $\beta$.

## Consequences

- **Positive:** Prevents density-dependent mortality from polluting the infection exit group; fully specifies composite branch+death replay and initial-condition behavior; eliminates `[misc]` multi-exit ambiguity.
- **Trade-off:** Models with non-obvious non-infectious species-dependent exits from $D$ may require an explicit `[sellke_role = :death]` tag if automatic role inference flags ambiguity.

## Related Notes

- [Non-Markovian Passage Times & Renewal Models](../literature/non-markovian-and-renewal.md)
- [Catalyst DSL Extension](../architecture/catalyst-dsl-extension.md)
- [ADR-006: Non-Exponential Initial-Condition Semantics](adr-006-initial-conditions.md)
