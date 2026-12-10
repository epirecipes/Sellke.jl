---
type: specification
title: Edge Cases & Mathematical Invariants
description: Frozen specification of edge cases, mathematical invariants, initial-condition conventions, Rényi constraints, and numerical stability guards across all Sellke.jl solvers.
tags:
  - specification
  - edge-cases
  - invariants
  - numerical-stability
status: frozen
updated: 2026-12-09
---

# Edge Cases & Mathematical Invariants

## 1. Non-Exponential Initial Conditions & Joint Residual Laws

See [ADR-006](../decisions/adr-006-initial-conditions.md). For individuals starting at $t = 0$ in an autonomous compartment with non-exponential dwell distribution $F$:
- **`:fresh` (v0.1 default, documented):** Draw full duration $D \sim F$ from $t = 0$.
- **`InitialHistory(ages)` & `:equilibrium` (staged post-v0.1 with joint residual laws):**
  - Single-exit: $D - a \mid D > a$ (rejecting impossible ages with $P(D > a) = 0$) and stationary density $\bar{F}(r) / \mathbb{E}[D]$ ($0 < \mathbb{E}[D] < \infty$).
  - `BranchingSojourn`: posterior branch weights shift to $\propto p_k \bar{F}_k(a)$ at age $a$ and $\propto p_k \mathbb{E}[D_k]$ at `:equilibrium` (never $p_k$!).
  - `CompetingRisks`: condition on survival of the **entire race** ($\min_j D_j > a$) and sample residual time + cause jointly.
  - Age-dependent infectivity: draw `(age, residual)` jointly; reject `:equilibrium` on nonstationary/open models unless an explicit age distribution is supplied.

Homogeneous single-rate exponential compartments coincide across all three conventions by memorylessness (aged mixtures of branch-specific exponentials do **not**!).

## 2. Rényi Stream Eligibility Constraint

- A lazy Rényi order-statistic stream ($Q_{(k)} - Q_{(k-1)} \sim \mathrm{Exp}(n - k + 1)$) for an initial driven cohort is valid **only when the driven compartment has a single exit group**.
- Re-entrants ($\Lambda_a(t) + \mathrm{Exp}(1)$) may be merged via a companion min-heap without invalidating the initial cohort stream.
- If competing exit groups exist on the same driven compartment, **never** rescale a Rényi gap; use `SellkeIndividual()` (explicit thresholds) or `SellkeRTC()` (under `:counts`).

## 3. Competing Risks vs. Branching Sojourns & Driven Exit Grouping

- **Autonomous compartments:** Default multiple bare `~ Dist` exits to `CompetingRisks()` ($\min_k \tau_k$ with deterministic tie-breaking for fixed deadlines/atoms); use `@branch` / `BranchingSojourn` for routing-then-sojourn. **Exact exponential equivalence:** independent $\mathrm{Exp}(q_k)$ competing clocks match `BranchingSojourn` with $p_k = q_k/\sum_j q_j$ and the **same total-rate dwell** $\mathrm{Exp}(\sum_j q_j)$ on every branch (not individual $q_k$!).
- **Driven compartments:** Default to one species-dependent exit group + one group per species-independent exit (count-equivalent to single combined group, distinct coupling; does not guarantee general monotonicity across $\beta$ when vaccination/death alters episode eligibility).
- **Cancellation invariant:** When an individual exits via any group/cause, all sibling clocks and scheduled events for that episode are invalidated immediately via episode version tokens.

## 4. Deterministic (`Dirac`) Delays & Simultaneous Events

- Event heap keys are `(time::Float64, priority::Int8, seq_id::UInt64)`.
- Zero-length steps ($\Delta t = 0$) advance cumulative hazards by `0.0` without division by zero.
- `Dirac(0.0)` instantaneous transitions are processed in same-time closure with a cycle guard (`max_zero_time_steps`) to catch accidental zero-delay loops.

## 5. Latent-Only States ($I = 0, E > 0$) & Non-Autonomous Zero Rates

- Never infer permanent absorption solely from instantaneous $\lambda(t) = 0$:
  - Autonomous event queue may hold pending latent transitions ($E \to I$), births, or intervention changepoints.
  - Time-varying hazards (e.g., seasonal $\beta(t)$ touching zero at a trough) may become positive later.
- Terminate early before `tspan[2]` **only** when all hazards are identically zero for all remaining $t \le t_{\text{max}}$ *and* all scheduled queues and continuous flows cannot re-activate any hazard.

## 6. Endemic Hazard Precision & Residual Budgets

- **`SellkeRTC()`** stores residual budgets $B_j = P_j - A_j$ directly, avoiding catastrophic cancellation indefinitely.
- **`SellkeIndividual()` / `SellkeOrderStat()`** atomically rebase whenever $\Lambda_g > 10^6$: shift all active thresholds in group $g$ by $-\Lambda_g$ and reset $\Lambda_g \leftarrow 0.0$.
- Clip only roundoff-sized negative residuals ($> -10^{-12}$); treat larger negative residuals as an invariant failure.

## 7. Susceptibility Weight $\alpha_i = 0$, Nonlinear Rates & Parameter Checks

- **All-or-nothing immunity ($\alpha_i = 0$):** Mark individual permanently immune at initialization; never insert `Inf` thresholds into rebasable heaps (prevents `Inf - Inf = NaN`).
- **Guarded per-capita hazards:** Always evaluate `x_src > 0 ? a(x, t) / x_src : 0.0`; never evaluate `0 / 0`, and check reaction feasibility (`x_src >= substoich`) before firing.
- **Zero-rate & duplicate reactions:** Drop identically zero reactions after parameter substitution; sum $\kappa$ coefficients across duplicate `(source, dest, catalyst)` reactions.
- **`N ≠ sum(u0)` warning:** When a closed model uses parameter `N` in a denominator and `N != sum(u0)`, emit a clear diagnostic warning.
- **Non-negative integers & explosion guard:** Validate integer `u0 >= 0`; hitting `maxevents` returns `retcode = :MaxIters` (resource guard, never silently reported as `:Success`).

## 8. Shed Environmental Species (Explicit Proved Level-1 Extension)

A species $W$ qualifies for the optional Level-1 shed reduction **only** under an explicit proof contract: (1) every $W$ particle is created solely by entries linear in autonomous species ($\xi I$) and is assignable to a unique case/initial source, (2) removed only by constant per-capita exits ($\delta W$) with independent lifetime, (3) appears elsewhere only as an unconsumed catalyst ($S + W \to I + W$), and (4) exerts no shared capacity or feedback into autonomous progression. Until validated against an independent trajectory oracle, shedding models stay on the `:trajectory` path by default.

## Related Notes

- [ADR-005: Structural Classification & Equivalence Contracts](../decisions/adr-005-classification-and-equivalence.md)
- [ADR-006: Non-Exponential Initial-Condition Semantics](../decisions/adr-006-initial-conditions.md)
- [Solver Suite, PDMP/CHV & Data Structures](solver-suite.md)
- [Verification Matrix](../roadmap/verification-matrix.md)
