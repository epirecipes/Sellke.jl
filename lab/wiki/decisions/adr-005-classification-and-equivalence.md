---
type: decision
title: ADR-005 — Two-Pass Structural/Parametric Classification, Symbolic Proofs & Explicit Equivalence Contracts
description: Splitting classification into structural and parametric passes, specifying concrete symbolic L1.4/L1.5 proofs and conservation-law normalizer checks, and tying proof statuses strictly to equivalence contracts.
tags:
  - decision
  - compiler
  - classification
  - equivalence
status: frozen
updated: 2026-12-09
---

# ADR-005: Two-Pass Structural/Parametric Classification, Symbolic Proofs & Explicit Equivalence Contracts

## Context

Reaction classification has two distinct stages: graph/stoichiometry properties that depend only on the `ReactionSystem`, and sign/support/rank properties ($\kappa \ge 0$, zero-pruning, positive-support SCCs) that depend on numerical parameter values `pvals`. Moreover, `L1.4`/`L1.5` need concrete symbolic certification procedures rather than vague "algebraic verification", "declared normalizers" must be proved conserved, and proof statuses (`proved`, `assumed`, `runtime_checked`) must never open a back door around certification rules.

## Decision

1. **Two-pass classification (`classify_structure(rn)` $\to$ `classify_params(struct_info, pvals)`):**
   - **Pass 1 (Structural, parameter-independent, cached per `ReactionSystem`):** Operates strictly on `jumpratelaw` (never `oderatelaw`) and `rx.netstoich`. Extracts candidate `:move`/`:exit`/`:entry`/`:general_rtc`, partitions driven ($D$) vs. autonomous ($U$) species, computes `classic::Bool` from **actual propensity/kernel dependencies** (noting `classic` flags whether autonomous progression holds—i.e., Property P2, enabling pre-sampled post-infection histories), and proves any declared population normalizers (e.g., $S + I + R$) via `Catalyst.conservationlaws(rn)` (rejecting non-conserved normalizer claims).
   - **Pass 2 (Parametric, re-run on every `remake` / intervention):** Substitutes `pvals`, prunes zero-rate channels, checks $\kappa_{r,c} \ge 0$ and positive-support reachability on $U \cup \{\varnothing\}$, and evaluates `L1.0`–`L1.7`.
2. **Concrete symbolic proof procedures (probes are diagnostic/rejection only):**
   - **Zero-source vanishing (unified across all engines):** Prove symbolically that $a_r(x, t) \equiv 0$ whenever $x_{\text{src}} < \text{substoich}$; else reject the model.
   - **L1.4 (Linear time-invariant infection hazard):** Compute $h_r = a_r / x_a$ and prove symbolically:
     $$\frac{\partial^2 h_r}{\partial x_i \partial x_j} \equiv 0,\quad \frac{\partial h_r}{\partial t} \equiv 0,\quad h_r|_{x=0} \equiv 0,\quad \frac{\partial h_r}{\partial x_d} \equiv 0\;\;(\forall d \in D),$$
     with finite $\kappa_{r,c} = \partial h_r / \partial x_c \ge 0$.
   - **L1.5 (Rank-1 destination factorization within the infection group):** Prove symbolically that all $2 \times 2$ minors of $K_a$ vanish identically ($\equiv 0$), after dropping zero rows/columns.
   - **L1.6:** Time-homogeneous autonomous progression in $U$ (note: least closure requires only a.s.-finite total pressure; finite mean $\mathbb{E}[D] < \infty$ is checked specifically for Markovian surrogates and `:equilibrium` initialization).
   - **L1.7:** Check reachable positive-support transitions on $U \cup \{\varnothing\}$ **including sink exits** so no infectious compartment lies in a closed communicating class of $U$.
   - Any expression whose symbolic proof cannot be established conservatively falls back to `:trajectory` (or fails the requested contract).
3. **Explicit equivalence contracts (`:counts`, `:labelled`, `:coupled`) & strict proof-status gating:**
   - `proved`: accepted by all contracts and Level-1 certification.
   - `runtime_checked` (e.g., runtime positivity/feasibility guards on non-polynomial `:trajectory` rates): accepted only for `:trajectory` / `SellkeRTC`, **never** for Level-1 certification.
   - `assumed`: requires **explicit user opt-in** (e.g., `allow_assumed = true`); **strictly forbidden** for `:coupled` and Level-1 `:final_size` claims.
4. **Defer shed-species Level-1 reduction** to post-v0.1 (`Milestone 2b`) as an explicit opt-in proved extension rather than complicating the base L1.1 rules.

## Consequences

- **Positive:** Clean structural/parametric split makes `remake` revalidation fast and exact; eliminates any ambiguity in symbolic L1.4/L1.5 proofs; closes the `assumed`/`runtime_checked` back door.
- **Trade-off:** Complex non-polynomial expressions that are algebraically linear may require user simplification (or fall back safely to `:trajectory`).

## Related Notes

- [Model IR, Structural Classifier & Compilation](../architecture/model-ir-and-compilation.md)
- [ADR-001: Extending Catalyst DSL](adr-001-catalyst-dsl-and-adapter.md)
- [ADR-002: Tiered Engine Hierarchy](adr-002-engine-hierarchy.md)
