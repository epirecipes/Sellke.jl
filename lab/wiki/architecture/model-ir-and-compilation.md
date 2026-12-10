---
type: design
title: Model IR, Structural Classifier & Compilation
description: Frozen specification of the pinned Catalyst adapter, driven/autonomous structural classifier, consistent L1.0-L1.7 least-closure checklist, proof-or-fallback certification, explicit equivalence contracts, and compiled SellkeModelIR.
tags:
  - architecture
  - compiler
  - classification
  - ir
  - catalyst
  - symbolics
status: frozen
updated: 2026-12-09
---

# Model IR, Structural Classifier & Compilation

## 1. Versioned Catalyst Adapter (Spike-Pinned in Milestone 0)

The adapter isolates `Sellke.jl` from upstream API churn and strictly matches Catalyst's **stochastic** semantics (never ODE rates; upstream `Catalyst 17.1.0` / `ModelingToolkitBase 1.81` / `JumpProcesses 10` / `SciMLBase 3` verified and pinned in Milestone 0):

1. **Flatten & validate:** Call `rn = Catalyst.flatten(rn)` if hierarchical. Collect *all* global precondition failures (`L1.0`):
   - `isspatial(rn) == false`
   - `isempty(nonreactions(rn))` (unless explicitly routed to `SellkeHybrid` PDMP mode for continuous environmental ODEs)
   - Empty `continuous_events`, `discrete_events`, `jumps`, `poissonians`, `brownians` (unless explicitly supported by the selected hybrid backend)
   - `eltype(rx.substoich) <: Integer && eltype(rx.prodstoich) <: Integer` (reject symbolic/non-integer stoichiometries)
   - No `Catalyst.isconstant(s)` or `Catalyst.isbc(s)` species among reactants (unless substituted as parameters)
2. **Exact stochastic propensity & updates:** Extract via
   ```julia
   a_rx = jumpratelaw(rx; combinatoric_ratelaw = Catalyst.get_combinatoric_ratelaws(rn))
   ```
   Validate both propensities **and net stoichiometry updates** against Catalyst's generated jumps (`MassActionJump` and custom-rate channels) on boundary counts $x \in \{0,1,2,3\}$ and namespaced subsystems. Explicitly reject an individual lift if an `only_use_rate` channel remains positive when the source count is zero (never silently mask an invalid model with a zero-source guard).
3. **Parameter binding, precedence & revalidation:** Map user `u0` and `ps` via `Catalyst.symmap_to_varmap(rn, ...)`, compare symbolics using `isequal` (never `==`), apply metadata precedence (`SellkeProblem` kwargs > `@sellke_network` `SellkeMetadata` > `[misc]`), warn if `N != sum(u0)` on closed models, and drop identically zero reactions *for the current parameter vector*—**revalidating classification on every `remake` or intervention** in case a zero-pruned channel reactivates!

## 2. Structural Classification (`classify(rn, pvals; equivalence, ...)` )

See [ADR-005](../decisions/adr-005-classification-and-equivalence.md). Net stoichiometry `rx.netstoich` proposes candidate single-individual moves/exits/entries (projecting explicitly annotated `:counter` species only after verifying they do not appear in rate expressions, otherwise tracking full dependencies):
- `:move` ($X \to Y$): `{-1, +1}`
- `:exit` ($X \to \varnothing$): `{-1}`
- `:entry` ($\varnothing \to Y$): `{+1}`
- `:general_rtc`: higher-order consumption/creation (`S + I --> P`, `2X --> Y`, `A --> 3B`) — routed to `SellkeRTC()` under `:counts` or rejected under `:labelled`.

### 2.1 Driven vs. Autonomous Partition & `classic` Flag

For each species $X$:
- **Autonomous ($X \in U$):** Every outgoing exit $r$ from $X$ has per-capita hazard $h_r(x, t) = a_r(x, t)/x_X$ independent of all species (note: calendar-$t$-dependent exits are state-autonomous yet entry-time-dependent). Absorbing species are autonomous.
- **Driven ($X \in D$):** At least one outgoing exit from $X$ has per-capita hazard depending on some species (other species or nonlinear in $x_X$).
- **`classic::Bool`:** Derived from **actual propensity and kernel dependencies** of all driven exits (all species appearing in driven exit propensities/kernels minus any explicitly declared normalizers, intersected with $D$)—handling both mass-action `S + I --> 2I` and custom `β*I/N, S --> I`.

### 2.2 Consistent Level-1 Least-Closure Checklist (`L1.0`–`L1.7`)

The Level-1 final-size reduction computes the **least closure** starting from initial occupants' remaining paths—admitting cases whose thresholds are crossed, adding their nonnegative finite lifetime pressure contributions, and iterating to closure (an arbitrary algebraic fixed point can erroneously admit self-bootstrapping cases!). A model qualifies for `level = :final_size` iff all hold:

- **L1.0:** Global pure-jump preconditions hold.
- **L1.1 (No exogenous entries or spontaneous driven exits):** No `:entry` reactions (outside an explicitly proved shed-species extension, kept on `:trajectory` until independently validated) and no spontaneous/non-infectious exits from $D$.
- **L1.2 (Driven exits are infectious moves into $U \cup \{\varnothing\}$):** Every exit from $a \in D$ is driven strictly by infectious compartments in $U$ and moves the individual into $U$ or directly to the sink $\varnothing$ (zero future pressure). No $D \to D$ moves.
- **L1.3 (No re-entry):** No positive-probability path from $U$ back into $D$.
- **L1.4 (Verified linear time-invariant infection hazard — proof-or-fallback):** Every exit $r$ from $a \in D$ has a **symbolically/algebraically verified** linear form $a_r(x, t) = x_a \sum_{c \in U} \kappa_{r,c} x_c$ with finite $\kappa_{r,c} \ge 0$ over the declared domain (no $t$, no $D$-dependence, no constant term). **Finite numeric probing is used strictly to reject candidates and diagnose failures, never to certify exact eligibility.** Unverified expressions conservatively fall back to `:trajectory` (or fail the requested contract).
- **L1.5 (Verified rank-1 destination factorization):** For each $a \in D$, $K_a[c, d] = \sum_{r: a \to d} \kappa_{r,c} = \beta_{ac} p_{ad}$ verified structurally/symbolically (not by a loose SVD tolerance that could hide small source-dependent routing effects).
- **L1.6 (Time-homogeneous progression):** Autonomous exits in $U$ have no calendar-$t$ dependence (CTMC or semi-Markov via dwell metadata) with finite mean holding times.
- **L1.7 (Finite infectiousness on $U \cup \{\varnothing\}$):** Inspect reachable positive-support transitions of the actual CTMC/semi-Markov model over $U \cup \{\varnothing\}$ **including exits to the sink $\varnothing$**: no infectious compartment may lie in a closed communicating class of $U$ (an infectious singleton with a positive death rate $I \to \varnothing$ is transient and passes).

Every failed check appends a specific human-readable entry to `report.reasons`.

## 3. Explicit Equivalence Contracts & Compilation Report

Users select `equivalence = :counts | :labelled | :coupled`:
- **`:counts`:** Preserves projected count law and declared reaction observables.
- **`:labelled`:** Preserves individual/episode identities and marks; never silently downgrades to `SellkeRTC`.
- **`:coupled`:** Preserves a declared random-variable map $X(\cdot) = \Phi(\theta, x_0, U)$ across scenarios; forbids count-equivalent rewrites (such as aggregate CHV or exit-group merges) that alter the coupling map.

`analyze_sellke(rn, ps; equivalence = :counts)` emits a structured `CompilationReport` stating `level`, `classic`, active exit mechanism (`CompetingRisks` vs. `BranchingSojourn` / `[misc]`), lift proof status (`proved`/`assumed`/`runtime_checked`), surrogate warnings, and `reasons`.

## 4. Immutable Compiled `SellkeModelIR` & SciMLBase Interface

Symbolic expressions are separated strictly from compiled numeric kernels (`Symbolics.build_function(..., expression = Val{false})`) and per-run mutable state:
- `Level1Data`: `classes`, `infectious`, `B`, `P`, autonomous rates/dwell specs.
- `DrivenGroup`: grouped exits per driven compartment (default: species-dependent vs. species-independent), guarded compiled hazards `h_r(x, t)`, `tdep::Bool`, optional verified analytic antiderivative.
- `ContinuousFlow`: optional PDMP `dxdt!(dxc, xc, xd, p, t)` for continuous variables `xc`.
- **Separate query vs. trajectory API:** `final_size(model, u0, noise)` is a dedicated Level-1 query distinct from trajectory `solve(prob, alg; ...)`, avoiding conflation of time-free results with `SciMLBase` time-indexed solutions. Executable interface tests verify `remake`, thread-safe `EnsembleProblem`, `SymbolicIndexingInterface`, piecewise-constant interpolation, and SciML `retcode` values.

## Related Notes

- [ADR-005: Structural Classification & Proof-or-Fallback Certification](../decisions/adr-005-classification-and-equivalence.md)
- [Catalyst DSL Extension](catalyst-dsl-extension.md)
- [Solver Suite, PDMP/CHV & Data Structures](solver-suite.md)
