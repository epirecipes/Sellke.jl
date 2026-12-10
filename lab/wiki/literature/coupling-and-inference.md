---
type: concept
title: Coupling, Bayesian Inference & Dynamic Survival Analysis
description: Statistical applications of the Sellke construction including common-random-number coupling, non-centered parameterization (NCP) for MCMC, latent residual diagnostics, and Dynamic Survival Analysis (DSA).
tags:
  - literature
  - coupling
  - inference
  - ncp
  - dsa
  - diagnostics
updated: 2026-12-09
---

# Coupling, Bayesian Inference & Dynamic Survival Analysis

## 1. Exact Simulation Coupling, Variance Reduction & Coupled ABC

Because the Sellke trajectory is deterministic conditional on latent thresholds $\mathbf{Q}$ and sojourn variates $\mathbf{U}$ (**Ball & Donnelly 1995; Neal 2012; Bootsma & van Boven 2026**), comparing a baseline epidemic against an intervention using shared latent randomness can substantially reduce Monte Carlo variance of paired treatment-effect estimates $\Delta = Y_{\text{int}} - Y_{\text{base}}$ whenever $\mathrm{Cov}(Y_{\text{int}}, Y_{\text{base}}) > 0$ (noting that feedback systems can occasionally produce negative covariance, so variance ratios should always be empirically benchmarked against independent runs and Anderson's 2012 split coupling).

For Level-1 models, the monotone step map $\beta \mapsto Z(\beta; \mathbf{Q}, \mathbf{T})$ yields an exact closed-form interval of $\beta$ matching an observed final size $z$ (**Neal 2012; Kypraios, Neal & Prangle 2017**), powering **coupled ABC** (`beta_interval`).

Storing standard uniforms $U_{i,r} \sim \mathrm{Uniform}(0,1)$ and mapping via `quantile(dist, U)` guarantees **monotone coupling** even when interventions alter the distribution family or shape of passage times ([ADR-004](../decisions/adr-004-quantile-noise-tape.md)). Note that retrospective counterfactuals on historic epidemics require conditioning latent thresholds on observed data, not merely unconditional shared seeds (e.g., *J. R. Soc. Interface* 2008, `doi:10.1098/rsif.2008.0030`).

## 2. Non-Centered Parameterization (NCP) for Bayesian Inference

In data-augmented MCMC (DA-MCMC) for partially observed epidemics, centered parameterizations (updating transmission rate $\beta$ given fixed infection times $\mathbf{T}$) mix poorly due to strong posterior correlation between $\beta$ and $\mathbf{T}$. **Neal & Roberts (2005)**, **Kypraios (2007)**, and **Xiang & Neal (2014, 2016)** exploit the Sellke map $(\mathbf{Q}, \mathbf{D}; \theta) \mapsto \mathbf{T}$ as a **non-centered parameterization**, making the latent thresholds a priori independent of $\theta$ and drastically improving MCMC mixing (while noting that event-order switches create piecewise discontinuities, so naive pathwise AD / HMC is generally inappropriate).

## 3. Sellke Latent Residual Diagnostics

**Lau, Marion, Streftaris & Gibson (2014)** showed that given observed or posterior-imputed infection times $\{T_i\}$ and model parameters $\theta$, the implied cumulative hazards
$$\hat{Q}_i = A_i(T_i; \theta)$$
must be i.i.d. $\mathrm{Exp}(1)$ (with right-censoring at $A_i(t_{\text{end}})$ for uninfected individuals) if the transmission model is well specified. This enables exact Kolmogorov–Smirnov and quantile-quantile goodness-of-fit diagnostics for spatial, network, and compartmental models.

## 4. Dynamic Survival Analysis (DSA)

**KhudaBukhsh, Choi, Kenah & Rempała (2020, 2023)** and **Di Lauro et al. (2022)** use the Sellke construction and density-dependent fluid limits (**Kurtz 1970**) to bridge population-level compartmental ODEs/PDEs and individual-level survival likelihoods (Dynamic Survival Analysis / Survival Dynamical Systems), connecting `Sellke.jl` with `epirecipes/DiscreteDynamicSurvivalAnalysis.jl`. Crucially, in finite populations an endogenous hazard depends on the tagged individual's own state, so $\exp[-H(t)]$ along a single stochastic path is **not** automatically a marginal survival probability without a mean-field limit, exogenous hazard, or cavity construction.

## Related Notes

- [Classical Sellke Construction](sellke-construction.md)
- [Coupling & Transmission Trees](../architecture/coupling-and-trees.md)
- [ADR-004: Counter-Based Keyed Quantile Noise Tape](../decisions/adr-004-quantile-noise-tape.md)

## References

- Ball, F., & Donnelly, P. (1995). Strong approximations for epidemic models. *Stochastic Processes and their Applications*, 55(1), 1–21.
- Neal, P., & Roberts, G. (2005). A case study in non-centering for data augmentation: stochastic epidemics. *Statistics and Computing*, 15(4), 315–327.
- Constructing the effect of alternative intervention strategies on historic epidemics (2008). *J. R. Soc. Interface*, doi:10.1098/rsif.2008.0030.
- Anderson, D. F. (2012). An efficient finite difference method for parameter sensitivities of continuous time Markov chains. *SIAM J. Numer. Anal.*, 50(5), 2237–2258.
- Neal, P. (2012). Efficient likelihood-free Bayesian computation for household epidemics. *Statistics and Computing*, 22(6), 1239–1256.
- Lau, M. S. Y., Marion, G., Streftaris, G., & Gibson, G. J. (2014). New model diagnostics for spatio-temporal systems in epidemiology and ecology. *J. R. Soc. Interface*, 11(93), 20131093.
- Xiang, F., & Neal, P. (2014, 2016). Efficient MCMC for temporal epidemics via parameter reduction (*CSDA* 80, 240–250); Collapsing of non-centred parameterized MCMC algorithms with applications to epidemic models.
- Kypraios, T., Neal, P., & Prangle, D. (2017). A tutorial introduction to Bayesian inference for stochastic epidemic models using Approximate Bayesian Computation. *Mathematical Biosciences*, 287, 42–53.
- KhudaBukhsh, W. R., Choi, B., Kenah, E., & Rempała, G. A. (2020). Survival dynamical systems: individual-level survival analysis from population-level epidemic models. *Interface Focus*, 10(1), 20190048.
- Di Lauro, F., KhudaBukhsh, W. R., Kiss, I. Z., Kenah, E., Jensen, M., & Rempała, G. A. (2022). Dynamic survival analysis for non-Markovian epidemic models. *J. R. Soc. Interface*, 19, 20220124.
- Bootsma, M. C. J., & van Boven, M. (2026). Efficient stochastic epidemic simulation via the Sellke construction. *medRxiv* preprint, doi:10.64898/2026.07.16.26358219.
