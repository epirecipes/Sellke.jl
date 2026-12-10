---
type: decision
title: ADR-006 — Non-Exponential Initial-Condition Semantics (:fresh, :growth(r), :equilibrium, InitialHistory)
description: Staging :fresh first for v0.1, adding Euler-Lotka :growth(r) and user age densities for ongoing outbreaks, simplifying independent CompetingRisks initialization, and specifying composite branch+death initialization.
tags:
  - decision
  - non-markovian
  - initial-conditions
status: frozen
updated: 2026-12-09
---

# ADR-006: Non-Exponential Initial-Condition Semantics (`:fresh`, `:growth(r)`, `:equilibrium`, `InitialHistory`)

## Context

Ongoing epidemics are rarely stationary: during an exponentially growing outbreak at Malthusian rate $r$, the age distribution in an autonomous compartment with survival function $\bar{F}(a)$ follows the **Euler–Lotka** density $\propto e^{-ra}\bar{F}(a)$, whereas `:equilibrium` ($r = 0$) applies only to stationary endemic regimes. Furthermore, for independent `CompetingRisks`, $\{\min_k \tau_k > a\} = \bigcap_k \{\tau_k > a\}$, meaning conditional residuals $\tau_k - a \mid \tau_k > a$ are simply **independent** (no complicated joint sampler is needed).

## Decision

1. **v0.1 (`Milestone 2`):** Ship **`:fresh`** (full dwell from $t = 0$, matching seeded outbreaks / $a_j = 0$) as the documented default, explicitly documenting that `:fresh` with large initial cohorts ($I_0 \gg 1$) produces **synchronized-cohort artifacts** under peaked/fixed dwells. Reject unsupported non-`:fresh` modes cleanly until implemented.
2. **Post-v0.1 (`Milestone 2b`):** Support four explicit `initial_sojourn` policies:
   - **`:fresh`**: $a_j = 0$, full dwell from $t = 0$.
   - **`InitialHistory(ages)`**: explicit per-occupant ages $a_j \ge 0$ (rejecting impossible ages with $P(D > a_j) = 0$).
   - **`GrowthAge(r)` (Euler–Lotka) / `AgeDensity(f_age)`**: draw initial age from density $\propto e^{-ra}\bar{F}(a)$ (for exponentially growing outbreaks) or a user-supplied age density.
   - **`:equilibrium`**: special case $r = 0$ (stationary endemic density $\bar{F}(a)/\mathbb{E}[D]$, valid only for finite-mean stationary regimes; rejected on nonstationary models unless explicitly opted in).
3. **Exact conditional exit laws given age $a$ (or drawn age $a$):**
   - **Single-exit:** conditional residual $D - a \mid D > a$.
   - **`BranchingSojourn`:** posterior branch weights $\propto p_k \bar{F}_k(a)$ (at `:equilibrium`, $\propto p_k \mathbb{E}[D_k]$), then conditional residual $D_{k^*} - a \mid D_{k^*} > a$.
   - **`CompetingRisks` (independent latent times):** since $\{\min_k \tau_k > a\} = \bigcap_k \{\tau_k > a\}$, draw **independent** conditional residuals $\tau_k - a \mid \tau_k > a$ (at `:equilibrium` / `GrowthAge(r)`, first draw age $a$ from $\propto e^{-ra}\prod_k \bar{F}_k(a)$, then draw independent residuals!).
   - **Composite `@branch` + external competing exit (`C --> ∅`):** Draw age $a$ against the composite survival $\bar{F}_{\text{ext}}(a)\sum_k p_k \bar{F}_k(a)$, reweight internal branch probabilities by $p_k \bar{F}_k(a)$, and independently draw the conditional internal residual and conditional external residual $\tau_{\text{ext}} - a \mid \tau_{\text{ext}} > a$.
   - **Age-dependent infectivity (`@infectivity`):** Retain the drawn initial age $a$ alongside the residual duration so the infectivity kernel evaluates $\lambda(a + t)$.

## Consequences

- **Positive:** Epidemiologically faithful outbreak initialization (`GrowthAge(r)`), simpler exact `CompetingRisks` residual sampling (no bespoke joint sampler), complete coverage of composite branch+death states, and honest documentation of `:fresh` cohort synchronization.
- **Trade-off:** Non-`:fresh` modes stay cleanly out of the v0.1 critical path.

## Related Notes

- [Edge Cases & Mathematical Invariants](../architecture/edge-cases-and-invariants.md)
- [ADR-003: Competing Risks vs. Branching Sojourns](adr-003-competing-vs-branching.md)
