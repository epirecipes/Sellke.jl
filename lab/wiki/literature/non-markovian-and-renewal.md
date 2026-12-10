---
type: concept
title: Non-Markovian Passage Times & Renewal Models
description: Extending Sellke beyond constant-rate infectious periods to multi-stage semi-Markov progression, competing risks vs. branching sojourns, and Kermack–McKendrick varying infectivity profiles.
tags:
  - literature
  - non-markovian
  - renewal
  - competing-risks
  - varying-infectivity
updated: 2026-12-09
---

# Non-Markovian Passage Times & Renewal Models

## 1. Multi-Stage Semi-Markov Compartmental Progression

In real infectious diseases, latent periods ($E \to I$), infectious periods ($I \to R$), hospitalization delays ($I \to H$), and waning immunity ($R \to S$) are rarely memoryless (exponential); they are commonly peaked (Gamma, Weibull, LogNormal) or deterministic (Dirac isolation/quarantine windows).

In the Sellke framework, **transmission** (exogenous hazard crossing a threshold $Q_i$) is cleanly decoupled from **within-host state progression** (endogenous sojourn durations drawn at compartment entry). Once individual $i$ enters a non-absorbing compartment $C$, its exit time $t_{\text{exit}} = t_{\text{enter}} + \tau$ is scheduled directly in an event priority queue, requiring no Erlang phase-type approximation.

## 2. Competing Risks vs. Branching-Then-Sojourn

When a compartment $C$ has multiple outgoing sojourn transitions (e.g., $I \to H$ and $I \to R$), two distinct probabilistic models exist in epidemiology and survival analysis:

1. **Latent Competing Risks (`CompetingRisks`):** Draw independent cause-specific failure times $\tau_1 \sim F_1, \dots, \tau_r \sim F_r$; the transition taken is $k^* = \arg\min_k \tau_k$ at time $t + \tau_{k^*}$.
2. **Mixture / Routing-Then-Sojourn (`BranchingSojourn`):** First draw destination $k^* \sim \mathrm{Categorical}(p_1, \dots, p_r)$, then draw the conditional passage time $\tau \sim F_{k^*}$.

For exponential distributions, these two formulations coincide ($p_k = r_k / \sum_j r_j$, $\tau \sim \mathrm{Exp}(\sum_j r_j)$). For **non-exponential** distributions, they produce different marginal sojourn times and cause probabilities. See [ADR-003](../decisions/adr-003-competing-vs-branching.md) for how `Sellke.jl` makes this distinction explicit in the DSL.

## 3. Infection-Age / Varying Infectivity Profiles

In the general **Kermack–McKendrick** age-of-infection model—rigorously connected to individual-based stochastic particle systems by **Forien, Pang & Pardoux (2021)**, **Pang & Pardoux (2022)**, and **Foutel-Rodier et al. (2022)**—each infected individual $j$ (infected at time $T_j$) emits a random or deterministic infectivity curve $\lambda_j(\tau)$ as a function of infection age $\tau = t - T_j$:

$$A(t) = \int_0^t \frac{1}{N} \sum_{j : T_j \le s} \lambda_j(s - T_j)\, ds = \frac{1}{N} \sum_{j : T_j \le t} \Lambda_j(t - T_j),$$

where $\Lambda_j(\tau) = \int_0^\tau \lambda_j(u)\, du$ is individual $j$'s cumulative infectivity kernel.

### Algorithmic Regimes for Hazard Inversion

| Kernel / Rate Class | Form of $A(t)$ | Exact Inversion Method |
|---|---|---|
| Piecewise-constant multi-stage (SEIR, $E \to I_p \to I_s \to R$) | Piecewise linear | Closed-form $O(1)$ linear solve |
| Smooth strictly positive $\lambda(x_c, x_d, t)$ or coupled environmental PDMP $\dot{x}_c = F(x_c, x_d, t)$ | Continuous ODE flow + integrated intensity | **CHV (Change of Variable, Veltz 2015):** integrate $dt/ds = 1/\lambda$, $dx_c/ds = F/\lambda$ over $s \in [0, \Delta]$ (no root-finding); optional phantom rate $\lambda + \epsilon$ when $\lambda$ can approach $0$ |
| Parametric infectivity curve $\lambda_j(\tau)$ with known CDF $\Lambda_j(\tau)$ (Gamma, Weibull, LogNormal) or smooth $\beta(t)$ with zeros | Smooth monotone non-decreasing | Closed-form antiderivative or adaptive quadrature (`QuadGK.jl`) + 1D bracketing root-finding (`Roots.jl`) on $[t, t_{\text{next}}]$ |
| Bounded arbitrary kernel with tight upper envelope $\bar{\lambda}(t) \ge \lambda(t)$ | General monotone integral | Lewis–Shedler thinning / rejection (`PDMP.jl` `Rejection` pattern) |

## Related Notes

- [Classical Sellke Construction](sellke-construction.md)
- [Waning Immunity, Demography & Time-Change Unification](waning-demography-and-time-change.md)
- [Catalyst DSL Extension](../architecture/catalyst-dsl-extension.md)
- [ADR-003: Competing Risks vs. Branching Sojourns](../decisions/adr-003-competing-vs-branching.md)
- [ADR-007: Continuous-Hazard Inversion via CHV, Thinning & Quadrature](../decisions/adr-007-chv-and-pdmp.md)

## References

- Kermack, W. O., & McKendrick, A. G. (1927). A contribution to the mathematical theory of epidemics. *Proc. R. Soc. A*, 115(772), 700–721.
- Lloyd, A. L. (2001). Realistic distributions of infectious periods in epidemic models: changing patterns of persistence and dynamics. *Theoretical Population Biology*, 60(1), 59–71.
- Veltz, R. (2015). A new twist for the simulation of hybrid systems using the true jump method. *arXiv:1504.06873* (implemented in `PiecewiseDeterministicMarkovProcesses.jl`).
- Hurtado, P. J., & Kirosingh, A. S. (2019). Generalizations of the 'Linear Chain Trick': incorporating more flexible dwell time distributions into mean field ODE models. *Journal of Mathematical Biology*, 79(5), 1831–1883.
- Forien, R., Pang, G., & Pardoux, É. (2021). Epidemic models with varying infectivity. *SIAM Journal on Applied Mathematics*, 81(5), 1893–1930.
- Pang, G., & Pardoux, É. (2022). Functional limit theorems for non-Markovian epidemic models. *Annals of Applied Probability*, 32(3), 1615–1665.
- Foutel-Rodier, F., et al. (2022). From individual-based epidemic models to McKendrick-von Foerster PDEs: A guide to modeling and inferring COVID-19 dynamics. *Journal of Mathematical Biology*, 85, 43.
- Ball, F. (2026). The final outcome of SIR epidemics with infectivity profiles. *Journal of Applied Probability*. doi:10.1017/jpr.2026.10085.
- Simulation and inference methods for non-Markovian stochastic reaction networks (2026). *PLOS Computational Biology*, 22(8), e1014687. doi:10.1371/journal.pcbi.1014687.
