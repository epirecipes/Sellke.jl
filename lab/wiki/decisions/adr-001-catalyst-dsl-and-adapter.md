---
type: decision
title: ADR-001 — Extending Catalyst DSL via @sellke_network, Routing-Matched Surrogates & Versioned Adapter
description: Freezing the Catalyst DSL extension policy, moment-and-routing-matched Markovian surrogates, strict mixed-tier conflict rejection, M0 metadata-survival spike, and isolated Catalyst adapter.
tags:
  - decision
  - catalyst
  - dsl
  - modelingtoolkit
status: frozen
updated: 2026-12-09
---

# ADR-001: Extending Catalyst DSL via `@sellke_network`, Routing-Matched Surrogates & Versioned Adapter

## Context

`Sellke.jl` targets the latest resolved `Catalyst.jl` (`ModelingToolkitBase`-backed) stack without embedding unverified version numbers in frozen ADRs (the exact resolved package tuple and minimum Julia version are pinned in Milestone 0's manifest/compat). It must express non-exponential passage times, `@branch` routing, `@infectivity` kernels, and individual heterogeneity while preserving interoperability with `JumpProcesses.jl`, `ODEProblem`, `ReproductiveNumbers.jl`, and `Phylodynamics.jl`.

## Decision

1. **Freeze policy, pin versions in M0:** Record the resolved `Catalyst` / `ModelingToolkitBase` / `JumpProcesses` / `SciMLBase` tuple and Julia floor in `Project.toml` / `Manifest.toml` during Milestone 0 rather than hardcoding unverified version floors in ADRs.
2. **Isolate upstream access in a versioned adapter (`src/adapter.jl`):** Acknowledge explicitly that some Catalyst accessors (e.g., `Catalyst.get_combinatoric_ratelaws` and generated `MassActionJump` inspection in parity tests) are namespace-qualified or non-exported. Isolate all upstream calls in `adapter.jl` guarded by M0 parity tests against Catalyst's generated jumps (propensities **and** net updates, both combinatoric settings, repeated substrates, catalysts, `only_use_rate`, boundary counts, and namespaced subsystems).
3. **M0 metadata-survival spike with committed fallback:** Test `ModelingToolkitBase.setmetadata` survival through `complete`, `flatten`, `compose`, `extend`, and `remake` in **Milestone 0**. If upstream metadata does not survive any of those transforms cleanly, immediately fall back to an out-of-band `SellkeModel` wrapper / `SellkeMetadata` table keyed by stable reaction IDs.
4. **Authoring tiers & strict conflict errors (no silent precedence):**
   - **v0.1 core:** `@sellke_network` AST pre-pass macro (rewriting `~ Dist`, `@branch`, `@infectivity`, and species `[susceptibility/infectivity/counter]` into valid Catalyst DSL, harvesting symbolic parameters into `@parameters`) + programmatic `with_sellke(rs; ...)` / `SellkeProblem(rs, u0, tspan, p; ...)` overrides.
   - **Post-v0.1 optional tier:** Zero-macro Catalyst `[misc = (dwell = ...)]` (noting `[misc]` cannot carry symbolic parameters and therefore cannot be swept via `remake` on dwell parameters; multi-exit `[misc]` requires identical specs across exits, routing $p_k$ from Catalyst rates, mean $1/\sum k_j$, and errors on disagreeing specs).
   - **Mixed-tier conflict rule:** Specifying exits for the *same* compartment via more than one tier with differing semantics (`CompetingRisks` vs. `BranchingSojourn` or conflicting distributions) is a **hard error**, never silently resolved by precedence.
5. **Moment-and-routing-matched Markovian surrogate (preserves $R_0$ and deterministic final size):**
   Instead of naive reciprocal means (`1 / E[τ_k]`, which breaks routing under `CompetingRisks`), synthesize Markovian surrogate rates on the lowered `ReactionSystem` as:
   - Single exit: $q = 1 / \mathbb{E}[D]$
   - `BranchingSojourn`: $q_k = p_k / \sum_j p_j \mathbb{E}[D_j]$
   - `CompetingRisks`: $q_k = \pi_k / \mathbb{E}[\min \tau]$ where $\pi_k = \int_0^\infty f_k(t)\prod_{j \ne k}\bar{F}_j(t)\,dt$ (computed at compile time)
   Because next-generation matrices for linear infection subsystems depend only on embedded routing probabilities and mean compartment sojourns, this surrogate reproduces **$R_0$ and deterministic final size exactly** (even with competing mortality) whenever infectivity is constant within compartments; only transient growth rate $r$ and age-dependent infectivity models differ. Never silently execute Sellke dwell metadata on a CTMC surrogate.
6. **Unified vanishing-at-zero rejection:** Prove symbolically that every reaction propensity vanishes whenever $x_{\text{src}} < \text{stoich}$ (matching [ADR-005](adr-005-classification-and-equivalence.md)); reject positive-at-zero `only_use_rate` propensities for **all** engines (not only lifts), since they represent ill-defined models that produce negative counts even in Catalyst.

## Consequences

- **Positive:** Preserves exact $R_0$ interoperability with `ReproductiveNumbers.jl`; validates metadata survival before building the macro layer; eliminates silent precedence bugs and unverified version claims.
- **Trade-off:** Computing $\pi_k$ for non-exponential `CompetingRisks` surrogates adds a lightweight compile-time 1D quadrature call when symbolic moments are unavailable.

## Related Notes

- [Catalyst DSL Extension](../architecture/catalyst-dsl-extension.md)
- [Model IR, Structural Classifier & Compilation](../architecture/model-ir-and-compilation.md)
