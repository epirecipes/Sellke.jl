---
type: concept
title: Waning Immunity, Demography & Time-Change Unification
description: Extending Sellke from closed SIR to open populations, SIRS/SIS waning immunity via hazard-offset thresholds, Ethier–Kurtz time-change representations, and Anderson's MNRM.
tags:
  - literature
  - sirs
  - waning-immunity
  - demography
  - time-change
updated: 2026-12-09
---

# Waning Immunity, Demography & Time-Change Unification

## 1. Beyond Closed SIR: The Hazard-Offset Principle

Classical Sellke (1983) assumes a closed population where each individual can be infected at most once. Open epidemic systems feature:
- **Waning immunity ($R \to S$)** with general waning duration $W_i \sim F_W$ (SIRS) or immediate return (SIS; **Forien, Pang, Pardoux & Zotsa-Ngoufack 2025**).
- **Vital dynamics:** Births/immigration ($\emptyset \to S$) and background or disease-induced mortality ($S \to \emptyset$, $I \to \emptyset$).
- **Spatial/compartment migration:** Susceptibles moving between strata ($S_a \to S_b$) or undergoing vaccination ($S \to V$).

All entries into a susceptible pool $S_k$ at time $t_{\text{in}}$ are handled uniformly by a single **hazard-offset rule**:
$$Q_i^{\text{target}} = A_k(t_{\text{in}}) + \frac{Q_i^{\text{new}}}{\alpha_i}, \qquad Q_i^{\text{new}} \sim \mathrm{Exp}(1).$$
Individual $i$ is next infected when $A_k(t) \ge Q_i^{\text{target}}$, equivalently when the *incremental* cumulative hazard since entry $A_k(t) - A_k(t_{\text{in}})$ crosses $Q_i^{\text{new}}/\alpha_i$.

Exits from $S_k$ prior to infection (death, migration, vaccination) remove $i$ from the active threshold pool (via indexed deletion or lazy tombstoning).

## 2. Numerical Stability: Periodic Hazard Rebasing

In long endemic SIS/SIRS simulations, $A_k(t)$ grows monotonically without bound. If $A_k(t) \gg 10^6$ while $Q_i^{\text{new}} = O(1)$, evaluating $Q_i^{\text{target}} - A_k(t)$ suffers floating-point cancellation. Whenever $A_k(t) > A_{\text{rebase}}$ (e.g., $10^6$), shifting
$$Q_i^{\text{target}} \leftarrow Q_i^{\text{target}} - A_k(t) \quad \forall i \in S_k, \qquad A_k(t) \leftarrow 0$$
is mathematically exact and keeps full `Float64` precision indefinitely.

## 3. Unification with Kurtz Time-Change, Anderson's MNRM & Veltz's CHV PDMPs

Sellke's cumulative hazard clock is the individual-level counterpart of **Ethier & Kurtz's (1986)** and **Anderson & Kurtz's (2011, 2015)** random time-change (RTC) representation of counting processes and **Anderson's (2007)** Modified Next Reaction Method (MNRM):
- **Reaction-level RTC / MNRM** tracks one unit-rate Poisson process per reaction channel with residual budget $B_j = P_j - A_j(t)$ (avoiding subtraction of two large accumulated hazards), serving as a universal Markovian reference semantics for arbitrary stochastic reaction networks.
- **Sellke** assigns unit-exponential thresholds to *individuals* (or exchangeable driven cohorts) against shared per-capita cumulative hazards.
- **PDMP Change of Variable (CHV; Veltz 2015)** bridges Sellke / RTC clocks with continuous-time ODE dynamics (such as environmental reservoirs $\dot{z} = g(x, z, t)$ or smooth seasonal forcing) by transforming time $s = \Lambda(t)$ so $dt/ds = 1/\lambda$ and $dx_c/ds = F/\lambda$ can be integrated over $[0, \Delta]$ without root-finding.

## Related Notes

- [Non-Markovian Passage Times & Renewal Models](non-markovian-and-renewal.md)
- [Edge Cases & Mathematical Invariants](../architecture/edge-cases-and-invariants.md)
- [Solver Suite Design](../architecture/solver-suite.md)
- [ADR-007: Continuous-Hazard Inversion via CHV, Thinning & Quadrature](../decisions/adr-007-chv-and-pdmp.md)

## References

- Kurtz, T. G. (1970, 1978). Solutions of ordinary differential equations as limits of pure jump Markov processes (*J. Appl. Probab.* 7, 49–58); Strong approximation theorems for density dependent Markov chains (*Stoch. Process. Appl.* 6, 223–240).
- Ethier, S. N., & Kurtz, T. G. (1986). *Markov Processes: Characterization and Convergence*. Wiley.
- Gibson, M. A., & Bruck, J. (2000). Efficient exact stochastic simulation of chemical systems with many species and many channels. *J. Phys. Chem. A*, 104(9), 1876–1889.
- Anderson, D. F. (2007). A modified next reaction method for simulating chemical systems with time dependent propensities and delays. *Journal of Chemical Physics*, 127(21), 214107.
- Anderson, D. F., & Kurtz, T. G. (2011, 2015). Continuous time Markov chain models for chemical reaction networks (Springer); *Stochastic Analysis of Biochemical Systems* (Springer).
- Veltz, R. (2015). A new twist for the simulation of hybrid systems using the true jump method. *arXiv:1504.06873*.
- Forien, R., Pang, G., Pardoux, É., & Zotsa-Ngoufack, A. B. (2025). Stochastic epidemic models with varying infectivity and waning immunity. *arXiv* preprint.
