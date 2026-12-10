---
type: design
title: Solver Suite, PDMP/CHV & Data Structures
description: Frozen algorithmic specifications for all six Sellke.jl solvers including the reference SellkeRTC backend, Rényi SellkeOrderStat, SellkeIndividual, SellkeNetwork, SellkeHybrid/CHV (Veltz 2015), and SellkeFinalSize.
tags:
  - architecture
  - algorithms
  - solvers
  - pdmp
  - chv
  - priority-queue
status: frozen
updated: 2026-12-09
---

# Solver Suite, PDMP/CHV & Data Structures

## 1. Tiered Solver Architecture (`AbstractSellkeAlgorithm`)

See [ADR-002](../decisions/adr-002-engine-hierarchy.md) and [ADR-007](../decisions/adr-007-chv-and-pdmp.md).

| Solver | Scope & Guarantees | Memory | Time Complexity | Key Use Case |
|---|---|---|---|---|
| `SellkeRTC()` | Supported pure-jump Markov reference (residual budgets $B_j = P_j - A_j$, Anderson MNRM; never runs dwell metadata as a CTMC surrogate) | $O(J)$ | $O(E \cdot d \log J)$ | General supported Markov Catalyst networks (`2X --> Y`, etc.), audit oracle |
| `SellkeFinalSize()` | Level-1 least-closure query (`final_size(model, u0, noise)`) | Constant threshold state per class (Rényi) or $O(N)$ (het.) | $O(Z \cdot A \cdot \bar{L})$ (Rényi) or $O(N \log N)$ | Ultra-fast exact final size, severity & `beta_interval` |
| `SellkeOrderStat()` | Well-mixed trajectory engine strictly for **single-exit-group** driven cohorts (Rényi stream + optional re-entrant heap) | Scales with active/pending individuals, re-entry heaps & ledgers (not initial $n_a$) | $O(E \log I_{\max})$ + heap/ledger cost | Homogeneous non-Markovian epidemics at large $N$ |
| `SellkeIndividual()` | General Level-2 well-mixed / multi-type, competing driven exit groups, heterogeneity $\alpha_i, w_j$, SIRS, CRN, trees | $O(N)$ | $O(N \log N + E \log N)$ | Full individual coupling, frailty, multi-exit driven pools |
| `SellkeNetwork()` | `Network`, `Households`, `MultiLayer`, `SpatialKernel` (Bootsma & van Boven 2026 indexed heap + two-level optimization) | $O(N + |E_G|)$ | Adjacency updates + heap ops: $O(\sum \deg(j) \log N)$ | Sparse graphs, households, multi-layer settings |
| `SellkeHybrid(inv)` / `SellkeRenewal(inv)` | Smooth time-varying $\beta(t)$, continuous kernels $\lambda_j(\tau)$, environmental PDMPs $\dot{x}_c = F(x_c, x_d, t)$ | $O(N + \dim x_c)$ | Depends on inversion backend | Seasonality, viral-load kernels, environmental reservoirs |

### `SellkeAuto()` Selection Policy (Never Silently Downgrades `equivalence`)

1. If `contact` is structured (`Network`, `Households`, `MultiLayer`, `SpatialKernel`) $\implies$ `SellkeNetwork()`.
2. Else if continuous ODE flow (`!isempty(nonreactions)`), smooth `tdep`, or continuous infectivity kernel $\implies$ `SellkeHybrid(auto_inversion)`.
3. Else if `level == :rtc` (only under `equivalence == :counts`) $\implies$ `SellkeRTC()`.
4. Else if `equivalence == :counts`, homogeneous within strata, and every driven compartment has $\le 1$ exit group (and no tree/individual histories requested) $\implies$ `SellkeOrderStat()`.
5. Else $\implies$ `SellkeIndividual()`.

## 2. Core Algorithms & Data Structures

### 2.1 `SellkeRTC()` (Reference Reaction-Level Random Time Change)

- Maintains residual exponential budgets $B_j \sim \mathrm{Exp}(1)$ directly (preventing floating-point cancellation of $P_j - A_j$).
- Wait time $\Delta_j = B_j / a_j(x)$ (`Inf` if $a_j = 0$); step $\Delta = \min_j \Delta_j$; advance all residuals $B_j \leftarrow B_j - a_j(x)\Delta$ using **pre-event** rates; execute atomic update $x \leftarrow x + \nu_{j^*}$; draw fresh $B_{j^*}$ from keyed stream `(seed, :rtc, j*, firing_count)`.
- Disabled channels retain their residual $B_j$ verbatim and resume without resampling when re-enabled.
- Starts with a clean full-scan baseline for auditability; Phase 2 adds sparse dependency-graph + indexed-heap updates.

### 2.2 `SellkeFinalSize()` (Level-1 Fixed Point & `beta_interval`)

- For homogeneous classes, generates threshold order statistics lazily via Rényi spacings $Q_{(k+1)} = Q_{(k)} + E_{k+1}/(n_a - k)$ — taking $O(Z)$ time independent of $N$ (crucial when $N = 10^6$ and $R_0 < 1$)!
- Attaches case progression streams by **rank `(a, k)` within class** so Level-1 `final_size` and Level-2 `simulate` produce **pathwise identical** final sizes under the same `SellkeNoise`.
- Also returns **severity** (total person-time spent in each infectious compartment; Ball & Clancy 1993) and supports **shed environmental species** via compound-Poisson lifetime sums.
- For single-type models (or scalar multiplier on multitype $B$), implements `beta_interval(model, u0, noise, z)` for exact coupled ABC.

### 2.3 `SellkeOrderStat()` (Single-Exit-Group Rényi Cohort + Re-entrant Heap)

- Valid strictly when a driven compartment $a$ has a **single exit group** (no competing vaccination/death removing cohort members independently).
- Initial cohort of size $n_a$ consumes lazy Rényi spacings $Q_{(k)} = Q_{(k-1)} + E_k/(n_a - k + 1)$ in $O(1)$ memory.
- If re-entry occurs (SIRS waning or births into $a$), new entrants receive $\Lambda_a(t) + \mathrm{Exp}(1)$ in an auxiliary min-heap; the next infection threshold is simply $\min(Q_{\text{cohort}}^{\text{next}}, \text{peek}(\text{reentrant\_heap}))$. The initial cohort's remaining order statistics remain mathematically unaffected by new entrants!

### 2.4 `SellkeIndividual()` (General Driven Exit Groups & Heterogeneity)

- Each driven compartment $d$ splits exits into **exit groups** (default: one group for species-dependent infection exits, one group per species-independent exit).
- Closed single-group pools use a pre-sorted array with $O(1)$ cursor; open/multi-group pools use a `MutableBinaryMinHeap{Float64}` per group with episode version tokens for $O(\log N)$ lazy invalidation across sibling groups on departure.
- Shared `ScheduledEvent(time, priority, seq_id, agent_id, kind, dest, payload)` heap handles autonomous hops, births, and scheduled intervention changepoints deterministically.
- Periodic hazard rebasing triggers whenever $\Lambda_g > 10^6$.

### 2.5 `SellkeNetwork()` (Bootsma & van Boven 2026 Indexed Heap + Two-Level Mixing)

- Structure-of-Arrays per-node state (`state`, `Q`, `A`, `t_last`, `λ_in`, `heap_handle`) backed by `MutableBinaryMinHeap{Float64}`.
- Neighbor updates touch only susceptible neighbors $i \in \mathcal{N}(j)$ in $O(\deg(j) \log N)$ per infectiousness change.
- **Two-level optimization (`Households`, `MultiLayer`):** Decomposes $A_i(t) = A_{\text{global}}(t) + A_{h(i)}(t)$ so global community mixing never expands into an $O(N^2)$ complete graph; household events touch $O(|h|)$ members while global hazard shifts update a single shared accumulator.

### 2.6 `SellkeHybrid()` / `SellkeRenewal()` — Calendar-Time Reference & Optional `PDMP.jl` CHV

`SellkeHybrid` defines its own zero-allocation `(xc, xd)` state split and in-place caches cleanly inside `Sellke.jl` (keeping `PiecewiseDeterministicMarkovProcesses.jl` strictly as an optional external interop extension mapping to its `F!`, `R`, `Delta!` API, so `PDMP.jl` maintenance cadence never blocks core `Sellke.jl`).

**M3a ships first:** a **calendar-time augmented-ODE reference** ($\dot{x}_c = F$, $\dot{\Lambda}_g = \lambda_g$ in physical time, handling zero-rate plateaus natively and preserving per-group `:coupled` contracts) + `AnalyticInversion`, cross-validated against `JumpProcesses.jl` `VariableRateJump` and `Coevolve`.

**M3b adds specialized inversion backends** (`AbstractHazardInversion`):
1. **`AnalyticInversion()`:** Verified closed-form inverse or closed-form antiderivative + `Roots.AlefeldPotraShi()` on $[t, t_{\text{next}}]$.
2. **`CHVInversion(ode_alg = nothing; phantom_rate = 0.0, abstol = 1e-9, reltol = 1e-7)` (Veltz 2015 — count-law backend):**
   - Integrates $dt/ds = 1/\lambda$, $dx_c/ds = F/\lambda$ over $s \in [0, \Delta]$ with event localization at deadlines and **mandatory horizon cutoff** when `phantom_rate = ε > 0`. Explicitly rejected under `:coupled`; uses `LANE_NULL` for replay determinism; `ode_alg = nothing` resolves via `OrdinaryDiffEqCore`/`OrdinaryDiffEqTsit5` extension.
3. **`ThinningInversion(upper_bound)`:** Lewis–Shedler rejection refreshing bounds over stated validity windows; fails when a bound violation is detected at an evaluated candidate point.
4. **`QuadratureInversion(abstol = 1e-10, reltol = 1e-8)`:** `QuadGK.jl` + `Roots.jl` with explicit breakpoints, **restricted strictly to $x_c$-free hazards** $\lambda(x_d, t)$.

Every hybrid run records the selected inverter, tolerances, and failure/termination status on the returned solution object.

## Related Notes

- [ADR-002: Tiered Engine Hierarchy](../decisions/adr-002-engine-hierarchy.md)
- [ADR-007: Continuous-Hazard Inversion via CHV, Thinning & Quadrature](../decisions/adr-007-chv-and-pdmp.md)
- [Model IR, Structural Classifier & Compilation](model-ir-and-compilation.md)
- [Edge Cases & Mathematical Invariants](edge-cases-and-invariants.md)
