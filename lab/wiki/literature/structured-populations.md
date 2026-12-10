---
type: concept
title: Structured Populations — Multi-Type, Households & Networks
description: Extending the Sellke construction to heterogeneous susceptibility/infectivity, multi-type populations, two-level household mixing, contact networks, and O(E log N) indexed-heap algorithms.
tags:
  - literature
  - multi-type
  - households
  - networks
  - heterogeneity
updated: 2026-12-09
---

# Structured Populations: Multi-Type, Households & Networks

## 1. Individual Heterogeneity (Susceptibility & Infectivity) & Low-Rank Hazards

Following **Ball (1985, 1986)**, **Andersson & Britton (2000)**, **House (2014)**, and **Britton & Scalia Tomba (2019)**:
- **Heterogeneous susceptibility ($\alpha_i \ge 0$):** Individual $i$ experiences hazard $\alpha_i \lambda(t)$, equivalently becoming infected when $A(t) \ge Q_i / \alpha_i$.
  - **Gamma frailty:** $\alpha_i \sim \mathrm{Gamma}(k, 1/k)$ lowers herd-immunity thresholds.
  - **All-or-nothing vaccine (efficacy $\varepsilon$):** $\alpha_i = 0$ with probability $\varepsilon$, else $1$.
  - **Leaky vaccine (efficacy $\varepsilon$):** $\alpha_i = 1 - \varepsilon$ for vaccinated individuals.
- **Heterogeneous infectivity ($w_j \ge 0$):** Individual $j$ scales their hazard contribution by $w_j$ (e.g., Gamma-distributed $w_j$ produces negative-binomial secondary case distributions / superspreading).
- **Low-rank separable hazards:** When individual hazards factorize as $\lambda_i(t) = \sum_{r=1}^R w_{ir} g_r(X(t-), t)$ with nonnegative weights $w_{ir} \ge 0$ and shared hazard coordinates $H_r(t) = \int_0^t g_r(X(s-), s)\, ds$, threshold crossings define hyperplanes $w_i^\top [H(t) - H(b_i)] \ge Q_i$ in $\mathbb{R}^R$ (generalizing rank-1 frailty to proportionate mixing and low-rank contact matrices).

## 2. Multi-Type & Metapopulation Models

Partitioning the population into $K$ discrete types (age strata, risk classes, patches, vector/host species; **Ball 1986; Ball & Lyne 2001**) yields type-specific cumulative hazards:

$$A_k(t) = \int_0^t \sum_{\ell=1}^{K} \beta_{k\ell}(s)\, f_\ell(X(s))\, ds, \quad k = 1, \dots, K.$$

Each susceptible compartment $S_k$ maintains its own cumulative hazard $A_k(t)$ and threshold queue.

## 3. Two-Level Mixing: Households, Schools & Workplaces

**Ball, Mollison & Scalia-Tomba (1997)**, **Ball & Lyne (2001)**, **Ball & Neal (2002)**, and **Ball, Sirl & Trapman (2009, 2010)** study populations partitioned into dense local groups (households) embedded in global community mixing:

$$A_i(t) = A_{\text{global}}(t) + A_{h(i)}(t).$$

This extends naturally to **multi-layer** mixing (households + schools + workplaces + community) where individual $i$'s hazard is the sum over the layers to which $i$ belongs.

## 4. Contact Networks & Efficient Event-Driven Sellke

On a weighted directed/undirected contact graph $G = (V, E, w)$ (**Kenah & Robins 2007; Kenah & Miller 2011; Trapman 2007**):

$$A_i(t) = \int_0^t \sum_{j \in \mathcal{N}(i)} w_{ji}\, \lambda_j(s - T_j)\, ds.$$

In **Bootsma & van Boven (2026)** (*medRxiv*, July 2026), an exact event-driven Sellke algorithm uses an **indexed min-heap** storing each susceptible node's projected infection time:
$$t_i^{\text{proj}} = t_{\text{last}, i} + \frac{Q_i - A_i(t_{\text{last}, i})}{\lambda_i(t_{\text{last}, i})}.$$
When node $j$ changes infectiousness (infection, stage change, recovery), only susceptible neighbors $i \in \mathcal{N}(j)$ catch up $A_i$, update $\lambda_i$, and adjust their heap key in $O(\log N)$ time — yielding $O(E \cdot \bar{d} \log N)$ total work while preserving exact individual coupling and arbitrary non-exponential sojourn times.

## Related Notes

- [Classical Sellke Construction](sellke-construction.md)
- [Solver Suite Design](../architecture/solver-suite.md)
- [Coupling & Transmission Trees](../architecture/coupling-and-trees.md)

## References

- Ludwig, D. (1975). Final size distribution for epidemics. *Mathematical Biosciences*, 23(1–2), 33–46.
- Ball, F. (1985). Deterministic and stochastic epidemics with several kinds of susceptibles. *Advances in Applied Probability*, 17(1), 1–22.
- Ball, F., Mollison, D., & Scalia-Tomba, G. (1997). Epidemics with two levels of mixing. *Annals of Applied Probability*, 7(1), 46–89.
- Ball, F., & Lyne, O. D. (2001). Stochastic multi-type SIR epidemics among a population partitioned into households. *Advances in Applied Probability*, 33(1), 99–123.
- Ball, F., & Neal, P. (2002). A general model for stochastic SIR epidemics with two levels of mixing. *Mathematical Biosciences*, 180(1–2), 73–102.
- Kenah, E., & Robins, J. M. (2007). Second look at the spread of epidemics on networks. *Physical Review E*, 76(3), 036113.
- Ball, F., Sirl, D., & Trapman, P. (2009, 2010). Threshold behaviour and final outcome of an epidemic on a random network with household structure. *Adv. Appl. Probab.* 41(3), 765–796; *Math. Biosci.* 224(2), 53–73.
- Kenah, E., & Miller, J. C. (2011). Epidemic percolation networks, epidemic outcomes, and interventions. *Interdisciplinary Perspectives on Infectious Diseases*, 2011, 543520.
- House, T. (2014). Non-Markovian stochastic epidemics in extremely heterogeneous populations. *Mathematical Modelling of Natural Phenomena*, 9(2), 12–26.
- Britton, T., & Scalia Tomba, G. (2019). Estimation in emerging epidemics: biases and remedies. *J. R. Soc. Interface*, 16, 20180670.
- Bootsma, M. C. J., & van Boven, M. (2026). Efficient stochastic epidemic simulation via the Sellke construction. *medRxiv* preprint, doi:10.64898/2026.07.16.26358219.
