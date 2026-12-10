---
type: design
title: Coupling, Transmission Trees & Ecosystem Bridges
description: Frozen design of fixed-width Philox SellkeNoise with unified threshold streams for pathwise identity, ABC-weighted beta_interval, cause-conditioned TransmissionTree, and weak-dependency extensions.
tags:
  - architecture
  - coupling
  - transmission-trees
  - phylodynamics
  - reproductivenumbers
  - pdmp
  - inference
status: frozen
updated: 2026-12-09
---

# Coupling, Transmission Trees & Ecosystem Bridges

## 1. Counter-Based Keyed Quantile Noise Tape (`SellkeNoise`)

See [ADR-004](../decisions/adr-004-quantile-noise-tape.md). `SellkeNoise` uses **Philox4x64** (128-bit key `(seed::UInt64, replicate::UInt64)` + 256-bit counter `(lane::UInt64, entity_id::UInt64, sub_id::UInt64, block_step::UInt64)` = 384 bits, zero overflow, zero `hash(...)` compression), preferably via a tiny zero-allocation in-house kernel verified against **Random123 KAT golden vectors**. Each 64-bit word `w` maps to 53-bit open-interval uniform $U = ((w \gg 11) + 0.5) \cdot 2^{-53}$, exponential $E = -\log(1 - U)$, and tail-safe non-exponential dwell **`invlogccdf(d, -E)`** (falling back to `quantile(d, U)`).

| Latent Quantity | Lane & Key Fields | Standardised Variate & Transform |
|---|---|---|
| Homogeneous ordered Rényi spacings $E_k$ | `LANE_Q_ORD`, `entity=class_id`, `block_step=rank` | $E \sim \mathrm{Exp}(1)$ (shared across Level 1 & `SellkeIndividual`!) |
| Optional label permutation for homogeneous replay | `LANE_PERM`, `entity=class_id`, `block_step=rank` | Independent permutation attaching agent IDs |
| Individual initial threshold (heterogeneous) | `LANE_Q_IND`, `entity=agent_id`, `sub=group_id` | $E / \alpha_i$ (shared across Level 1 & `SellkeIndividual`!) |
| Case progression dwell & routing | `LANE_DWELL` / `LANE_BRANCH`, keyed by `(class_id, infection_rank)` (homogeneous) or `agent_id` (heterogeneous) | `invlogccdf(d, -E)` / `U_branch` (never keyed by event time or heap order!) |
| Initial occupant residual path | `LANE_INIT`, `entity=comp_id`, `sub=occupant_idx`, `block_step=hop` | Conditional residual transform |
| Re-entry threshold on $m$-th episode | `LANE_REENTRY`, `entity=agent_id`, `sub=group_id`, `block_step=episode` | $\Lambda_g(t) + E / \alpha_i$ |
| Entry / RTC reaction channel firing $n$ | `LANE_CHANNEL`, `entity=channel_id`, `block_step=firing_idx` | $E \sim \mathrm{Exp}(1)$ |
| Donor attribution & CHV phantom null draws | `LANE_DONOR` / `LANE_NULL`, `entity=event_id`, `block_step=draw_idx` | $U \sim \mathrm{Uniform}(0,1)$ |

**Guarantees & scope:**
- **Raw-tape invariance:** Thread assignment, `saveat`, and logging never perturb raw tape draws (Random123 KAT golden vectors); bitwise trajectory replay is scoped to a tested Julia/library environment.
- **Floating-point-aware pathwise Level-1 / Level-2 identity:** Homogeneous replay uses `LANE_Q_ORD` + rank-keyed dwells; heterogeneous replay uses `LANE_Q_IND` + `agent_id`-keyed dwells; verified either via one canonical pressure accumulation or exact discrete identity outside a pre-declared $\epsilon$-margin checked against `BigFloat` replay.
- **Deterministic rebasing:** Periodic rebasing in `SellkeIndividual` runs on a deterministic event-count schedule (reporting rebasing epochs in the solution).

## 2. Closed-Form `beta_interval` & Exact Likelihood-Free (Rao–Blackwellised) Inference

For single-type Level-1 models, use the closed form directly as both implementation and oracle:
$$L_z = \max_{0 \le k < z} \frac{N Q_{(k+1)}}{S_k}, \qquad \{\beta \ge 0 : Z(\beta) = z\} = [L_z, L_{z+1})$$
(reserving monotone bisection strictly for multitype scalar multipliers on $B$). Given a prior $\pi(\beta)$ independent of `noise`, sampling $\beta \sim \pi \mid [\text{lo}, \text{hi}]$ and weighting each tape by $\Pi([\text{lo}, \text{hi}])$ targets the **exact posterior** (exact likelihood-free / Rao–Blackwellised inference), and the mean of $\Pi([\text{lo}, \text{hi}])$ is an **unbiased marginal-evidence estimate**; report effective sample size (ESS) and warn on weight degeneracy when $\Pi([\text{lo}, \text{hi}])$ is small.

## 3. Exact Infector Attribution & `TransmissionTree`

When `save_transmission_tree = true` (staged as a dedicated post-core v0.1/v0.2 deliverable):
- **Additive linear hazards:** Attribute infection to donor compartment $c$ proportional to $\beta_{ac} I_c(t^*)$ (or weighted sum $W_c$), then pick active infective $j \in c$ uniformly ($O(1)$) or via a Fenwick tree ($O(\log I_c)$). **When destination depends on donor**, sample cause and donor jointly (or condition donor strictly on the realized cause!).
- **Network / households:** Pick active infectious neighbor $j \in \mathcal{N}(i)$ proportional to $w_{ji} \lambda_j(t^* - T_j)$.
- **Nonlinear incidence:** Return `nothing` (with diagnostic note) unless an explicit donor-weight kernel is provided.
- **External importation (`:import`):** Recorded with `infector = 0`.

## 4. Weak-Dependency Package Extensions (`ext/`)

Independent deliverables loaded only when their trigger packages are loaded (keeping extra ODE/graph/phylo solvers out of core `[deps]`):
1. **`ext/SellkeGraphsExt.jl` (`Graphs.jl`)**
2. **`ext/SellkePhylodynamicsExt.jl` (`Phylodynamics.jl`)** — documents required sampling/ancestry assumptions when converting `TransmissionTree` to genealogies.
3. **`ext/SellkeReproductiveNumbersExt.jl` (`ReproductiveNumbers.jl`)**
4. **`ext/SellkeOrdinaryDiffEqExt.jl` (`OrdinaryDiffEq.jl`)** — powers `CHVInversion` and calendar-time augmented-ODE reference.
5. **`ext/SellkePDMPExt.jl` (`PiecewiseDeterministicMarkovProcesses.jl`)** — `PDMPProblem` interop.
6. **`ext/SellkeQuadGKExt.jl` (`QuadGK.jl`)** — `QuadratureInversion`.

## 5. Diagnostics & Likelihoods

- `sellke_residuals(infection_times, prob)` $\to$ returns implied cumulative hazards $\hat{Q}_i = A_i(T_i)$ **with explicit right-censoring indicators** (validated via right-censored survival / independent null calibration, never naive uncensored one-sample KS).
- `loglikelihood_jump_path(events, prob)` $\to$ exact CTMC jump-path log-likelihood (summing compatible channels when only net jumps are observed).

## Related Notes

- [ADR-004: Counter-Based Keyed Quantile Noise Tape](../decisions/adr-004-quantile-noise-tape.md)
- [ADR-007: Continuous-Hazard Inversion via CHV, Thinning & Quadrature](../decisions/adr-007-chv-and-pdmp.md)
- [Coupling, Bayesian Inference & DSA Literature](../literature/coupling-and-inference.md)
