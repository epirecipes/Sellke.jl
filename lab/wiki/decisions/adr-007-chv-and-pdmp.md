---
type: decision
title: ADR-007 — Continuous-Hazard Inversion via Calendar-Time Reference, CHV, Thinning & Quadrature
description: Shipping a calendar-time augmented-ODE reference first in Milestone 3, cross-validating against JumpProcesses VariableRateJump/Coevolve, keeping SellkeHybrid independent of PDMP.jl, and staging CHV/Quadrature cleanly.
tags:
  - decision
  - pdmp
  - chv
  - renewal
  - time-varying
status: frozen
updated: 2026-12-09
---

# ADR-007: Continuous-Hazard Inversion via Calendar-Time Reference, `CHV`, Thinning & Quadrature

## Context

Smooth time-varying hazards $\beta(t)$, continuous infectivity kernels $\lambda_j(\tau)$, and coupled continuous environmental ODEs $\dot{x}_c = F(x_c, x_d, t)$ require continuous hazard integration. Earlier drafts conflated `PiecewiseDeterministicMarkovProcesses.jl`'s callback API (`F!`, `R`, `Delta!`) with `SellkeHybrid`'s internal layout, failed to restrict `QuadratureInversion` to $x_c$-free systems, overstated thinning's bound-violation detection, and overloaded Milestone 3 by shipping all four inverters simultaneously.

## Decision

1. **Decoupled `(xc, xd)` state layout (independent of `PDMP.jl`):** Define `SellkeHybrid`'s own zero-allocation `(xc, xd)` state and in-place caches cleanly inside `Sellke.jl`. Keep `PiecewiseDeterministicMarkovProcesses.jl` strictly as an optional external interop extension (`ext/SellkePDMPExt.jl`, mapping to its actual `F!(ẋ, xc, xd, p, t)`, `R(rate, xc, xd, p, t, issum)`, `Delta!(...)` API verified against the pinned version) so `PDMP.jl`'s maintenance cadence never blocks core `Sellke.jl`.
2. **Staged Milestone 3 delivery — Calendar-Time Reference First:**
   - **M3a (Reference):** Implement the **calendar-time augmented-ODE engine** ($\dot{x}_c = F$, $\dot{\Lambda}_g = \lambda_g$ with event localization), plus `AnalyticInversion` for verified closed-form cumulative hazards. It handles zero-rate plateaus natively and preserves per-group `:coupled` contracts. Cross-validate directly against `JumpProcesses.jl`'s **`VariableRateJump`** (continuous callbacks) and **`Coevolve`** (bounded thinning) as upstream cross-oracles!
   - **M3b (Specialized inverters, added after M3a passes):**
     - `CHVInversion(ode_alg = nothing; phantom_rate = 0.0, abstol, reltol)`: Veltz's (2015) Change-of-Variable ODE ($dt/ds = 1/\lambda$, $dx_c/ds = F/\lambda$, $s \in [0, \Delta]$) as a **count-law backend** (explicitly rejected for `:coupled`). **Mandatory horizon cutoff** when `phantom_rate = ε > 0` (since null events continue indefinitely if $\lambda \equiv 0$); uses dedicated `LANE_NULL` strictly for replay determinism.
     - `ThinningInversion(upper_bound)`: Lewis–Shedler rejection refreshing bounds over stated validity windows; fails if a bound violation is **detected at an evaluated candidate point** (explicitly noting violations between candidate points are not observable).
     - `QuadratureInversion(abstol, reltol)`: `QuadGK.jl` + `Roots.jl` with explicit breakpoints, **restricted strictly to $x_c$-free hazards** where $\lambda(x_d, t)$ depends only on frozen discrete state and time between jumps.
3. **Lightweight sublibrary weakdeps:** Depend on **`OrdinaryDiffEqCore`** / **`OrdinaryDiffEqTsit5`** sublibraries (not monolithic `OrdinaryDiffEq`) via `ext/SellkeOrdinaryDiffEqExt.jl`, defaulting `ode_alg = nothing` resolved by an extension method when loaded. Record the chosen inverter, tolerances, and termination status on the returned solution object.

## Consequences

- **Positive:** Zero coupling to `PDMP.jl` internals; lightweight ODE extension dependency; upstream `VariableRateJump`/`Coevolve` cross-oracles; mathematically exact scope on `QuadratureInversion`, `ThinningInversion`, and `CHVInversion` horizon cutoffs.
- **Trade-off:** Splitting M3a (reference) and M3b (CHV/Quadrature) stages continuous-hazard optimizations cleanly after correctness is established.

## Related Notes

- [Solver Suite, PDMP/CHV & Data Structures](../architecture/solver-suite.md)
- [ADR-008: Multi-Oracle Verification Strategy](adr-008-verification-strategy.md)
