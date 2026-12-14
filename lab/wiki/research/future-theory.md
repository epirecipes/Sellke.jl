---
type: research
title: Future Theoretical Advances for Sellke.jl
description: Research agenda and mathematical deep dives on deterministic Sellke trajectories, Laplace-transform hazard/survival maps, Rao-Blackwellized rare-event importance sampling, epistemic-aleatoric global sensitivity analysis, coupled counterfactuals, and frontier extensions.
tags:
  - research
  - theory
  - deterministic-sellke
  - laplace-transform
  - rao-blackwell
  - rare-events
  - global-sensitivity
  - counterfactuals
  - future-work
updated: 2026-12-13
---

# Future Theoretical Advances for Sellke.jl

This note records candidate theoretical advances beyond v0.1 (`Sellke.jl` core) and identifies potential manuscript topics for the private companion repository [`epirecipes/EpiPapers.jl`](https://github.com/epirecipes/EpiPapers.jl).

> **Scope note on DSA:** Hold off on expanding Dynamic Survival Analysis (DSA) inside `Sellke.jl` for now — dedicated packages already exist in the `epirecipes` ecosystem (`DiscreteDynamicSurvivalAnalysis.jl`, `DynamicSurvivalAnalysis`, `DDSALineLists.jl`) and will be integrated later via clean interfaces/extensions rather than duplicated here. Similarly, configuration-model edge-based closures should coordinate with `EdgeBasedModels.jl` and `NetworkEpiCore.jl`.

---

## 1. Truly Deterministic Trajectories via the Sellke Construction

Beyond the classical *conditional* determinism of Sellke (1983) (trajectory is deterministic given a random draw $(\mathbf{Q}, \mathbf{U})$), the Sellke representation can produce **truly deterministic** trajectories—zero Monte Carlo variance, finite-$N$ exactness or continuum limits—in **three mathematically distinct regimes**:

### 1.1 Deterministic Order-Statistic / Harmonic-Quantile Sellke (Finite-$N$ Canonical Trajectory)
In a well-mixed population of $S_0$ susceptibles, the i.i.d. $\mathrm{Exp}(1)$ thresholds $Q_1, \dots, Q_{S_0}$ have exact Rényi order-statistic representation:
$$Q_{(k)} = \sum_{j=1}^k \frac{E_j}{S_0 - j + 1}, \qquad E_j \stackrel{\mathrm{iid}}{\sim} \mathrm{Exp}(1).$$
Replacing every $E_j$ by its deterministic expectation $1$ (or median $\ln 2$) yields the **exact expected order statistics** (harmonic thresholds):
$$q_k^{\mathrm{harm}} = \mathbb{E}[Q_{(k)}] = H_{S_0} - H_{S_0 - k} = \sum_{j=1}^k \frac{1}{S_0 - j + 1},$$
with spacings $\Delta q_k = q_k^{\mathrm{harm}} - q_{k-1}^{\mathrm{harm}} = \frac{1}{S_0 - k + 1}$.
Alternatively, using **midpoint quantiles** of $\mathrm{Exp}(1)$,
$$q_k^{\mathrm{quant}} = -\ln\!\left(1 - \frac{k - 1/2}{S_0}\right),$$
maps the empirical CDF of thresholds onto the exact continuous survival curve $S(H)/S_0 = e^{-H}$ with $O(1/S_0)$ discrepancy (exact midpoint quadrature of the measure $e^{-H}\,dH$).

**Why this is remarkable:**
1. **Exact mean inter-infection spacing:** When $I(t)$ is constant between jumps, the deterministic time to the $k$-th infection under $q_k^{\mathrm{harm}}$ is $\Delta t_k = \frac{\Delta q_k}{\beta I / N} = \frac{1}{\beta (S_0 - k + 1) I / N} = \mathbb{E}[\Delta T_k]$!
2. **Exact discrete-state epidemic with zero Monte Carlo noise:** Unlike an ODE, $S(t)$ remains integer-valued and respects finite-$N$ discreteness, arbitrary contact networks, `@interventions`, and non-exponential sojourns (by setting each agent's sojourn to deterministic quantiles or mean $\mathbb{E}[\tau]$, or pairing with stratified quantile assignments).
3. **Convergence to Kermack–McKendrick FLLN:** Because $q_k^{\mathrm{harm}} = -\ln\!\left(\frac{S_0 - k}{S_0}\right) + O\!\left(\frac{1}{S_0 - k}\right)$, as $S_0 \to \infty$ the step function $S_0^{-1} \sum_{k=1}^{S_0} \mathbf{1}\{q_k > H(t)\}$ converges uniformly at rate $O(1/S_0)$ to $e^{-H(t)}$—faster than the $O(S_0^{-1/2})$ stochastic fluctuations!
4. **Caution on autonomous sojourns (Jensen's inequality & dispersion):** Replacing random infectious periods $\tau_i$ by a single deterministic constant $\mathbb{E}[\tau]$ changes the variance of infectious periods to $0$ (collapsing an exponential/Gamma distribution into `Dirac(E[τ])`, which *alters* the macroscopic timing of non-Markovian epidemics—e.g., deterministic infectious periods produce steeper, sharper waves than exponential ones!). To obtain a truly faithful deterministic trajectory for non-Dirac sojourns, one must either:
   - Assign **stratified quantile sojourns** $\tau_i = F_\tau^{-1}\!\left(\frac{\pi(i) - 1/2}{N}\right)$ via a low-discrepancy / van der Corput permutation $\pi$ (so the empirical distribution of active infectives matches $F_\tau$ across every cohort!), or
   - Use the **continuum Sellke limit** (below).

### 1.2 Continuum / Measure-Valued Sellke (Exact Deterministic Renewal & PDE Limit)
Taking the empirical threshold measure $\frac{1}{S_0}\sum_{i=1}^{S_0} \delta_{Q_i} \to e^{-q}\,dq$ and empirical sojourn measure $\to dF_\tau(\tau)$ turns the Sellke construction *directly* into the exact deterministic **Kermack–McKendrick renewal / Volterra equation**:
$$S(t) = S_0 \, \bar{F}_Q\!\big(H(t)\big), \qquad \dot{H}(t) = \frac{\beta}{N} \int_0^t \lambda(t - u)\,\big(-\dot{S}(u)\big)\,du + \text{initial cohort},$$
where $\bar{F}_Q(H) = e^{-H}$ in the homogeneous case and $\bar{F}_Q(H) = \mathcal{L}_A(H)$ under heterogeneous susceptibility (Section 2). This unifies deterministic ODEs, Erlang-chain ODEs, Kermack–McKendrick renewal models, and heterogeneous-susceptibility ODEs as **special cases of a deterministic Sellke construction**.

### 1.3 Quasi-Monte Carlo (QMC) / Low-Discrepancy Sellke
Because `SellkeNoise` already generates every random variate from $U \in (0,1)$ via `quantile(dist, U)`, swapping Philox uniforms for **randomized Sobol' / Halton / Latin-hypercube sequences** (across `(seed, entity)` or across `(lane, replicate)`) turns `Sellke.jl` into a **QMC epidemic simulator** achieving $O((\log M)^d / M)$ error convergence instead of $O(M^{-1/2})$ for smooth expectations like $\mathbb{E}[Z]$, $\mathbb{E}[I(t)]$, and intervention differences!
- **Key nuance:** Effective QMC dimension must be kept low—putting the early/high-impact events (first $k$ order statistics `LANE_Q_ORD` and early `LANE_DWELL` draws) in the leading Sobol' coordinates concentrates variance in the lowest dimensions.

---

## 2. Replacing the Hazard / Survival Map with the Laplace Transform

In the homogeneous Sellke model, an individual escapes infection up to cumulative hazard $H(t)$ with probability $e^{-H(t)}$. When individual $i$ carries a nonnegative random susceptibility (frailty) $A_i \sim \mu_A$, their effective hazard is $A_i H(t)$ and the marginal survival probability at cumulative hazard $H$ is the **Laplace–Stieltjes transform** of $\mu_A$:
$$\frac{S(t)}{S_0} = \mathbb{E}\big[e^{-A H(t)}\big] = \mathcal{L}_A\!\big(H(t)\big).$$
Differentiating with respect to $t$ gives the exact macroscopic infection rate:
$$\dot{S}(t) = S_0 \, \mathcal{L}_A'\!\big(H(t)\big) \, \dot{H}(t) = -S_0 \, \mathbb{E}\big[A \, e^{-A H(t)}\big] \, \dot{H}(t).$$
Equivalently, the **effective population hazard rate** (the selection-depletion hazard) is the derivative of the cumulant generating function of $-A$:
$$h_{\mathrm{eff}}(H) \equiv -\frac{d}{dH} \ln \mathcal{L}_A(H) = \mathbb{E}\big[A \mid T > t\big],$$
which is strictly decreasing in $H$ whenever $\mathrm{Var}(A) > 0$ (since $h_{\mathrm{eff}}'(H) = -\mathrm{Var}(A \mid T > t) \le 0$): **more susceptible individuals are depleted first**.

### What Replacing $e^{-H}$ with $\mathcal{L}_A(H)$ Unlocks

1. **Exact Finite-Dimensional Closures for Infinite-Dimensional Heterogeneity (No Discretization into $K$ Risk Strata):**
   Instead of discretizing continuous susceptibility into $K$ compartments, a *single* scalar state $H(t)$ tracks the entire frailty distribution exactly:
   - **Gamma frailty** $A \sim \mathrm{Gamma}(k, 1/k)$ ($\mathbb{E}[A]=1, \mathrm{CV}^2 = 1/k$):
     $$\mathcal{L}_A(H) = \left(1 + \frac{H}{k}\right)^{-k} \implies -\mathcal{L}_A'(H) = \left(\frac{S}{S_0}\right)^{1 + 1/k}.$$
     This reproduces **exact power-law incidence** $\dot{S} = -\beta (S/S_0)^{1+1/k} I$ (Novozhilov 2008; Rose et al. 2021; Britton–Ball–Trapman 2020) and exact **herd-immunity threshold** $\mathrm{HIT} = 1 - R_0^{-1/(1 + 1/k)}$ (dramatically lower than $1 - 1/R_0$ when $\mathrm{CV} > 1$).
   - **Inverse Gaussian frailty** ($\mathbb{E}[A]=1$, variance $\sigma^2$): $\mathcal{L}_A(H) = \exp\!\left(\frac{1 - \sqrt{1 + 2\sigma^2 H}}{\sigma^2}\right)$ — heavier right tail of susceptibility, softer herd-immunity drop.
   - **Tweedie / Compound Poisson–Gamma** (point mass at $A = 0$ + continuous frailty): naturally represents a population with a **fully immune fraction** $p_0 = \lim_{H \to \infty} \mathcal{L}_A(H)$ plus heterogeneous susceptibles!
   - **Exact Vaccination Architectures (Halloran / Smith / Ball):**
     - *All-or-nothing vaccine* (coverage $v$, efficacy $\varepsilon$): $\mathcal{L}_A(H) = v\varepsilon + (1 - v\varepsilon) e^{-H}$.
     - *Leaky vaccine* (coverage $v$, leakiness $1 - \varepsilon$): $\mathcal{L}_A(H) = (1 - v) e^{-H} + v e^{-(1-\varepsilon) H}$.
     - *Continuous vaccine-induced antibody titer / correlate of protection:* $\mathcal{L}_A(H) = \int e^{-\sigma(x) H} dF_{\text{titer}}(x)$!

2. **Exact Unification with Configuration-Model Contact Networks (PGF $\equiv$ Laplace Transform):**
   In the Volz–Miller edge-based compartmental model on a configuration-model network with degree distribution $D$, the susceptible fraction is $S(t)/S_0 = G_D(\theta(t)) = \mathbb{E}[\theta(t)^D]$, where $\theta(t)$ is the probability an edge has not transmitted. Setting $H_{\text{net}}(t) = -\ln \theta(t)$ gives:
   $$G_D(\theta(t)) = \mathbb{E}\big[e^{-D H_{\text{net}}(t)}\big] = \mathcal{L}_D\!\big(H_{\text{net}}(t)\big).$$
   Thus **frailty heterogeneity in well-mixed models and degree heterogeneity on configuration-model networks share the exact same Laplace-transform calculus**! (For Negative Binomial degree $D$, $G_D$ has the exact same algebraic form as Gamma frailty, explaining why power-law incidence approximates scale-free/overdispersed networks!)

3. **Bernstein's Theorem: Frailty vs. True Multi-Hit / Cooperative Infection Thresholds:**
   By **Bernstein's theorem**, a survival function $\bar{F}(H)$ on $[0,\infty)$ is a Laplace transform $\mathcal{L}_A(H)$ of some nonnegative susceptibility distribution $A$ **if and only if $\bar{F}$ is completely monotone** ($(-1)^n \bar{F}^{(n)}(H) \ge 0$ for all $n \ge 0$).
   - Every completely monotone survival curve $\bar{F}(H)$ is mathematically indistinguishable (at the population level) from $\mathrm{Exp}(1)$ thresholds with static frailty $A$.
   - Conversely, **non-completely-monotone** survival curves $\bar{F}_Q(H)$ (such as $\mathrm{Gamma}(k > 1)$ or $\mathrm{Weibull}(\alpha > 1)$ Sellke thresholds $Q_i$, modeling **multi-hit / cumulative dose-response** infection where resistance wears down!) produce **increasing effective hazard** $h_{\mathrm{eff}}'(H) > 0$ and Allee/threshold outbreak dynamics that **no static frailty distribution can ever generate**.
   - This gives a crisp theoretical diagnostic: testing whether empirical $h_{\mathrm{eff}}(H)$ is decreasing vs. increasing distinguishes *heterogeneous susceptibility* from *cumulative dose-response / synergistic exposure*.

4. **Exact Bivariate Laplace Transform for Correlated $(A, B)$ Susceptibility–Infectivity:**
   When individual susceptibility $A_i$ and total infectivity $B_i$ are **correlated** (e.g., high-contact core groups or leaky vaccines reducing both acquisition and transmission), define the bivariate Laplace–Stieltjes transform $\Psi(h, s) = \mathbb{E}[e^{-A h - B s}]$ and tilted infectivity transform $\Phi(h) = -\partial_s \Psi(h, 0) = \mathbb{E}[B e^{-A h}]$. Then:
   - Basic reproduction number: $R_0 = \beta \, \mathbb{E}[A B] / \mathbb{E}[A]$ (or $\beta \, \mathbb{E}[A B]$ under standard normalization) — amplified by $\mathrm{Cov}(A, B)$.
   - Exact deterministic final-size equation: solve the scalar fixed point $h^* = \beta \big(\mathbb{E}[B] - \Phi(h^*)\big)$, then $z^* = 1 - \mathcal{L}_A(h^*)$!
   - Exact time-dependent mean-field hazard: $\dot{H}(t)$ couples directly to $\Phi(H(t))$ via a single scalar (or low-D renewal) equation.

5. **Non-Parametric Identifiability & Deconvolution Insight:**
   Because $\mathcal{L}_A(H) = 1 - \mathbb{E}[A] H + \frac{1}{2}\mathbb{E}[A^2] H^2 - \frac{1}{6}\mathbb{E}[A^3] H^3 + \cdots$, observing $S(t)$ vs. $H(t)$ is observing the Laplace transform of $\mu_A$. This explains mathematically why frailty variance $\mathbb{E}[A^2]$ is **unidentifiable early in an epidemic** ($H(t) \ll 1$, where only $\mathbb{E}[A]$ enters) and only separates from $R_0$ once cumulative hazard $H(t) \sim O(1)$ (near/past the epidemic peak)—and connects frailty estimation to **completely monotone regression / inverse Laplace deconvolution**.

6. **Dual Laplace Transform on Dwell Times ($\mathcal{L}_\tau(s)$):**
   Simultaneously using the Laplace transform of the infectious period / generation-time density $g(u)$ links `Sellke.jl` directly to `ReproductiveNumbers.jl`:
   - Euler–Lotka wallinga–lipsitch relation: $R_0 = 1 / \mathcal{L}_g(r)$.
   - Exact early branching-process extinction probability: $q = \mathcal{L}_\tau(\beta(1 - q))$ (for homogeneous infectivity $\beta$) or the multivariate PGF fixed point for multi-type models.

---

## 3. Rao–Blackwellization in Rare-Event Sellke Importance Sampling

Suppose we want to estimate a rare-event probability $p = \mathbb{P}_\beta(Z \ge k)$ (e.g., stuttering-chain exceedance when $R_0 \le 1$, spillover breakthrough, or vaccine-escape emergence where $p \in [10^{-12}, 10^{-3}]$). Naive Monte Carlo requires $O(1/p)$ runs. The Sellke representation offers **four stacked levels of variance reduction combining Importance Sampling (IS) and exact Rao–Blackwellization (RB)**:

### Level 1: Stopping-Time Order-Statistic IS (Zero Tail Variance)
Using `SellkeOrderStat`'s exact Rényi spacings $D_m = (S_0 - m + 1)(Q_{(m)} - Q_{(m-1)}) \stackrel{\mathrm{iid}}{\sim} \mathrm{Exp}(1)$:
- Tilt only the spacings $D_m \sim \mathrm{Exp}(\lambda_m)$ ($\lambda_m > 1$ increases infection probability) **up to the stopping time $\tau_{\mathrm{stop}} = \min\{m : Z = m \text{ terminates or } m = k\}$**.
- Once $Z \ge k$ is reached, **stop tilting** ($\lambda_m = 1$ for $m > k$).
- Exact Radon–Nikodym weight:
  $$W = \prod_{m=1}^{M_{\mathrm{stop}}} \frac{e^{-D_m}}{\lambda_m e^{-\lambda_m D_m}} = \prod_{m=1}^{M_{\mathrm{stop}}} \lambda_m^{-1} e^{(\lambda_m - 1) D_m},$$
  plus exact survival ratio for the single failed step if termination occurred before $k$ (or $0$ indicator since $Z < k$). Notice untouched susceptibles $m > k$ never enter $W$ at all!

### Level 2: Exact Rao–Blackwellization of ALL Susceptibility Thresholds $\mathbf{Q}$ via $O(k^2)$ Order-Statistic Recursion!
This is the biggest breakthrough: **we can integrate out ALL $S_0$ thresholds $Q_1, \dots, Q_{S_0}$ analytically** given only the first $k$ dwell times $\boldsymbol{\tau} = (\tau_1, \dots, \tau_k)$ (including the initial infectives' dwell times $\tau_0^{\text{init}}$)!

For a homogeneous well-mixed SIR/SEIR model with $I_0$ initial infectives and $S_0$ susceptibles:
- Let $H_m = \frac{\beta}{N}\!\left(\sum_{j=1}^{I_0} \tau_j^{(0)} + \sum_{j=1}^{m-1} \tau_j\right)$ be the cumulative hazard available to trigger the $m$-th secondary infection ($m = 1, \dots, k$).
- By Sellke's exact final-size theorem:
  $$\{Z \ge k\} \iff Q_{(1)} \le H_1,\; Q_{(2)} \le H_2,\; \dots,\; Q_{(k)} \le H_k.$$
- Transforming via $U_{(m)} = 1 - e^{-Q_{(m)}}$ (exact order statistics of $S_0$ i.i.d. $\mathrm{Uniform}(0,1)$ variates) and setting $u_m = 1 - e^{-H_m}$ (monotone non-decreasing in $[0,1]$):
  $$\mathbb{P}(Z \ge k \mid \boldsymbol{\tau}) = \mathbb{P}\!\big(U_{(1)} \le u_1,\; U_{(2)} \le u_2,\; \dots,\; U_{(k)} \le u_k\big).$$
- **Exact $O(k^2)$ computation (Steck's determinant / Noé–Epps–Ball triangular recursion):**
  Let $P_m$ be the exact probability that all $U_{(1)} \le u_1, \dots, U_{(m)} \le u_m$, computed via the stable Poisson-process / multinomial-interval DP (representing $U_{(1)} \le \dots \le U_{(S_0)}$ as jump times of a Poisson process conditioned on $S_0$ jumps in $[0,1]$, or the standard order-statistic DP over intervals $[u_{j-1}, u_j]$):
  - Define $q(j, r) = \mathbb{P}(\text{exactly } r \text{ of } S_0 \text{ uniforms fall in } [0, u_j] \text{ AND at least } m \text{ fell in } [0, u_m] \text{ for all } m \le j)$.
  - Transition from $u_{j-1}$ to $u_j$ simply convolves $q(j-1, \cdot)$ with $\mathrm{Binomial}(S_0 - r', \frac{u_j - u_{j-1}}{1 - u_{j-1}})$ and truncates to $r \ge j$!
  - Better yet, using the **exact $O(k^2)$ Steck / Ball triangular recursion** (worked in log-space for numerical stability when $p \approx 10^{-15}$):
    - Cost is $O(k^2)$ per sample of $\boldsymbol{\tau}$ (microseconds for $k \le 200$!).
    - **100% of the Monte Carlo variance from the thresholds $\mathbf{Q}$ is completely eliminated!**

### Level 3: Combining Level 2 RB with Esscher Tilting of Dwell Times $\boldsymbol{\tau}$ (Doubly Variance-Reduced Estimator)
For non-Markovian or heavy-tailed infectious periods (Gamma, Weibull, LogNormal, superspreading mixtures), rare large outbreaks under $R_0 < 1$ are driven by unusually long dwell times $\tau_j$.
- **Esscher-tilt the dwell times:** draw $\tau_j \sim f_\theta(\tau) = \frac{e^{\theta \tau} f(\tau)}{M_\tau(\theta)}$ (for $\theta > 0$ within the MGF domain, or scale-tilting $\mathrm{Gamma}(\alpha, \text{scale}\cdot c)$ / $\mathrm{LogNormal}(\mu + \delta, \sigma)$ for heavy-tailed distributions without MGF!).
- **Evaluate the exact RB conditional probability** $g_k(\boldsymbol{\tau}) = \mathbb{P}(Z \ge k \mid \boldsymbol{\tau})$ via the $O(k^2)$ recursion.
- **Unbiased estimator:**
  $$\hat{p}_{\mathrm{RB-IS}} = \frac{1}{M} \sum_{r=1}^M g_k(\boldsymbol{\tau}^{(r)}) \prod_{j} \frac{f(\tau_j^{(r)})}{f_\theta(\tau_j^{(r)})}.$$
- **Optimal tilting parameter $\theta^*$** can be chosen automatically via saddlepoint / large-deviations approximation (choosing $\theta^*$ so the tilted mean $\mathbb{E}_\theta[\tau]$ moves $R_0(\theta) \approx 1$ or reaches the threshold $k$ with $O(1)$ probability!).
- Result: accurate estimation of $p = 10^{-12}$ in a few hundred samples for *any* non-Markovian dwell distribution!

### Level 4: Exact Parameter-Space RB via `beta_interval`
When $\beta \sim \pi(\beta)$ is itself uncertain (e.g., posterior predictive exceedance probability $\mathbb{P}(Z \ge k \mid \text{data})$), monotonicity of $Z(\beta; \mathbf{Q}, \boldsymbol{\tau})$ implies $\{ \beta : Z(\beta; \mathbf{Q}, \boldsymbol{\tau}) \ge k \} = [\beta_{\mathrm{crit}}(k; \mathbf{Q}, \boldsymbol{\tau}), \infty)$ where:
$$\beta_{\mathrm{crit}}(k; \mathbf{Q}, \boldsymbol{\tau}) = \max_{1 \le m \le k} \frac{N \, Q_{(m)}}{\sum_{j=1}^{I_0} \tau_j^{(0)} + \sum_{j=1}^{m-1} \tau_j}.$$
Integrating out $\beta$ analytically gives $\mathbb{P}(Z \ge k \mid \mathbf{Q}, \boldsymbol{\tau}) = \bar{F}_\pi\!\big(\beta_{\mathrm{crit}}(k; \mathbf{Q}, \boldsymbol{\tau})\big)$ — reusing `SellkeFinalSize`'s existing closed-form structure!

*(Note: For multitype or network models where exact $O(k^2)$ recursion is harder, **1-step lookahead RB**—analytically integrating out the final spacing $D_k$ or conditioning on the penultimate state—still yields strong variance reduction.)*

---

## 4. Global Sensitivity Analysis (GSA) & Coupled Counterfactuals

### 4.1 Why Standard SSA Fails at GSA and Why `SellkeNoise` Solves It Natively
In Gillespie / SSA, perturbing a parameter $\theta \to \theta + \delta$ shifts jump times and causes subsequent reactions to draw from completely misaligned positions of the RNG stream (**desynchronization noise**).

In `Sellke.jl`, every random primitive is deterministically keyed via Philox4x64 ([noise.jl](../../src/noise.jl)):
$$U = \text{Philox}(\text{seed}, \text{replicate}, \text{lane}, \text{entity\_id}, \text{visit\_idx}).$$
A `SellkeProblem` is therefore an **exact deterministic function** of parameters $\theta$ and orthogonal stochastic lane blocks:
$$Y = f\big(\theta,\; \mathbf{U}_{\text{sus}},\; \mathbf{U}_{\text{dwell}},\; \mathbf{U}_{\text{branch}},\; \mathbf{U}_{\text{het}},\; \mathbf{U}_{\text{donor}},\; \mathbf{U}_{\text{pulse}}\big).$$

### 4.2 Epistemic vs. Aleatoric Sobol' Decomposition (Kouye, Prieur & Vergu 2025/2026)
Using the law of total variance, total variance of any scalar output $Y$ (final size, peak prevalence, time-to-peak, outbreak duration, extinction indicator) decomposes into:
$$\mathrm{Var}(Y) = \underbrace{\mathrm{Var}_\theta\big(\mathbb{E}[Y \mid \theta]\big)}_{\text{Epistemic (parameter uncertainty)}} + \underbrace{\mathbb{E}_\theta\big[\mathrm{Var}(Y \mid \theta)\big]}_{\text{Aleatoric (intrinsic stochasticity)}}.$$
Because `SellkeNoise` separates randomness into independent **named lanes**, Pick-Freeze / Saltelli / Janon Sobol' estimators can go much further than a binary epistemic/aleatoric split:
- **Per-parameter Sobol' indices** $S_{\theta_j}, S_{T,\theta_j}$ (holding all noise lanes fixed across the pick-freeze pair when isolating parameter main/interaction effects, or resampling them to measure interaction with stochasticity).
- **Per-lane stochastic Sobol' indices** $S_{\text{lane}}, S_{T,\text{lane}}$: freeze `LANE_Q_IND` (or `LANE_Q_ORD`) while resampling `LANE_DWELL`, vs. freeze `LANE_DWELL` while resampling `LANE_Q_IND`, vs. `LANE_BRANCH` / `LANE_HET_SUS` / `LANE_HET_INF`!
- **Scientific payoff:** Answers questions impossible in standard SSA, such as:
  *"In an SEIR outbreak with $N=500$, what fraction of variance in peak timing comes from epistemic uncertainty in $R_0$ vs. stochastic timing of early infections (`LANE_Q_ORD`) vs. variance in latent/infectious durations (`LANE_DWELL`) vs. individual superspreading traits (`LANE_HET_INF`)?"*
- **Implementation design:** Add a `LaneMask` / `SplitSellkeNoise` wrapper (or per-lane seed overrides in `SellkeNoise`) so `noise_mix(noise_A, noise_B; lanes = (LANE_DWELL,))` takes 5 lines of code with zero solver changes!

### 4.3 Coupled Counterfactuals (Bootsma & van Boven / Di Lauro et al. 2026)
To compare baseline `prob0` against an intervention `prob1` (e.g., two `@interventions` programs `int_0`, `int_1`):
$$\widehat{\Delta} = \frac{1}{M} \sum_{m=1}^M \Big(Y(\mathrm{int}_1; \omega_m) - Y(\mathrm{int}_0; \omega_m)\Big).$$
**Three crucial theoretical nuances to build into `Sellke.jl`'s counterfactual API:**
1. **Exchangeability & Order-Statistic Coupling (`SellkeOrderStat` vs. `SellkeIndividual`):**
   - For **well-mixed** models, coupling in **order-statistic coordinates** (`LANE_Q_ORD` / `SellkeOrderStat`) achieves **monotone (Fréchet–Hoeffding maximal-correlation) coupling**, guaranteeing $\mathrm{Cov}(Y_1, Y_0) \ge 0$ for monotone interventions (e.g., scaling $\beta$ down or reducing infectiousness) and strictly stronger variance reduction than arbitrary-ID coupling!
   - For **structured/network/household** models, individual identities are *not* exchangeable — entity-keyed `SellkeIndividual` / `SellkeNetwork` preserves exact **individual-level counterfactual identity** ("was node $i$ / household $h$ averted by closing schools on day 14?").
2. **Non-Monotone & Timing-Shifted Interventions:**
   - When an intervention changes event counts (e.g., `StatePulse` vaccination), naive RNG streams desynchronize immediately. Because `Sellke.jl` already isolates pulses onto `LANE_PULSE` and keys thresholds/dwells by `(entity_id, visit_idx)`, every person keeps their exact personal resistance and sojourn time even when pulses or timing shifts occur!
   - Still, feedback oscillations (e.g., temporary lockdowns shifting a second wave into a high-seasonality window) can occasionally produce $\mathrm{Cov}(Y_1, Y_0) < 0$; a `compare_interventions` utility should always report the **empirical variance reduction factor (VRF)** $\frac{\widehat{\mathrm{Var}}(Y_1) + \widehat{\mathrm{Var}}(Y_0)}{\widehat{\mathrm{Var}}(Y_1 - Y_0)}$ alongside the paired confidence interval.
3. **Prospective vs. Retrospective Counterfactuals:**
   - *Prospective* counterfactuals share unconditional `SellkeNoise` seeds.
   - *Retrospective* counterfactuals ("what would have happened in *this* historic outbreak if we had intervened 7 days earlier?") require **conditioning** the latent Sellke thresholds $\hat{Q}_i = A_i(T_i; \theta)$ (via `sellke_residuals`!) on the observed outbreak up to the intervention time, and then re-running forward from the intervention point under the counterfactual policy! `Sellke.jl` already has `sellke_residuals` and `InjectedRTCTape` — adding a `retrospective_counterfactual` workflow is uniquely natural here.

---

## 5. Additional Frontier Theoretical Advances (Backlog)

1. **Continuous Waning Immunity & Age-Since-Last-Infection Susceptibility (`@susceptibility`)** — *Forien, Pang, Pardoux & Zotsa-Ngoufack (Ann. Appl. Probab. 2025); Forien & Pardoux (2026).*
   Each individual carries a continuous (possibly random) susceptibility trajectory $\sigma_i(t - T_i^{\mathrm{rec}})$ rising after recovery, so reinfection occurs when $\int_{T_i^{\mathrm{rec}}}^t \sigma_i(s - T_i^{\mathrm{rec}})\,\Lambda(ds) \ge Q_i^{\mathrm{reinf}}$. Exact dual to `@infectivity` inside `@sellke_network`.
2. **Non-Centered Sellke Bayesian Inference (NCP-MCMC / Elliptical Slice Sampling / SMC)** — *Neal & Roberts (2005); Xiang & Neal (2016).*
   Fix Gaussianized thresholds $Z_i = \Phi^{-1}(1 - e^{-Q_i})$ and sojourn quantiles $U_i$, evaluate `observation_loglikelihood` on the deterministic Sellke map $T(\theta; Z, U)$, enabling well-mixing Bayesian inference on partially observed non-Markovian outbreaks without centered DA-MCMC degeneracy.
3. **Pathwise / Infinitesimal Perturbation Analysis (IPA) Gradients for Optimal Control** — Conditional on fixed $(Q, U)$ and event ordering, $\Lambda(T_i; \theta) = Q_i$ is smooth in $\theta$ between order swaps, enabling low-variance stochastic gradient optimization of `@interventions` (coordinating with `epirecipes/EpiPolicies`).
4. **Non-Markovian Scaling-Limit Converters (`to_volterra_flln`, `to_volterra_fclt`)** — *Pang & Pardoux (2022); Forien, Pang & Pardoux (2022–2025).*
   Exact Kermack–McKendrick renewal FLLN and Gaussian Stochastic Volterra Integral Equation (SVIE) FCLT fluctuation bands as converter targets in `convert.jl` for non-Markovian models (no Erlang approximation error).
5. **Dynamic `LowRankContact` (Graphon / Activity-Driven Mixing), Correlated Traits & Epidemic Percolation Networks (EPNs)** — *Kenah & Miller (2011); Ball, Britton, Leung & Sirl (2019); Pang & Pardoux (2023–2025).*
   Promote `Experimental.LowRankMixing` to $O(R N \log N)$ dynamic kinetic hyperplane priority queues; add bivariate/copula correlated $(A_i, B_i)$ traits; add directed EPN extraction from `NetworkContact`/`Households`/`MultiLayer` for exact graph-theoretic invasion & final-size distributions.
6. **Sellke–Phylodynamic Likelihood Coupling** — *Foutel-Rodier et al. (2022–2025); Volz (2012).*
   Extend `TransmissionTree` / `SellkePhylodynamicsExt` to compute non-Markovian coalescent & birth–death tree likelihoods conditioned on `SellkeSolution`, bridging `Sellke.jl` with `evorecipes/Phylodynamics.jl` and `epirecipes/PhyloPOMP.jl`.
7. **Deferred Integration — Dynamic Survival Analysis (DSA)** — *Hold off inside `Sellke.jl` for now*; later build clean integration hooks with `epirecipes/DiscreteDynamicSurvivalAnalysis.jl`, `epirecipes/DynamicSurvivalAnalysis`, and `epirecipes/EdgeBasedModels.jl`.

---

## Module Architecture (Implemented Pillars — Vignettes 15–22)

Before drafting manuscripts in `epirecipes/EpiPapers.jl`, eight theoretical pillars are now implemented directly in `Sellke.jl`, each with its own dedicated executable vignette (`vignettes/15`–`22`):

1. **Noise Abstraction (`src/noise.jl`):**
   - `abstract type AbstractSellkeNoise end` with concrete subtypes: `SellkeNoise` (unchanged hot path), `SplitSellkeNoise` (`UInt32` lane-bitmask mixing via `mix_noise`), `DeterministicSellkeNoise` (harmonic/midpoint/median thresholds + van der Corput stratified/mean/median sojourns), `QMCSellkeNoise` (Cranley–Patterson randomized Halton across leading coordinates), and `GaussianSellkeNoise` (exact probability integral transform $U_d = \Phi(z_d)$).
   - `SellkeProblem{RS, U, P, T, R, N<:AbstractSellkeNoise}` specializes on the concrete noise type with zero dispatch overhead.
2. **Deterministic & QMC Sellke (`src/deterministic.jl`, Vignette 15):**
   - `DeterministicSellke`, `deterministic_sellke`, `van_der_corput`, `halton_point`, `continuum_sellke`, `qmc_ensemble`.
3. **Laplace-Transform Susceptibility & Renewal Calculus (`src/laplace.jl`, Vignette 16):**
   - `AbstractSusceptibilityMap` (`HomogeneousSusceptibility`, `GammaFrailty`, `InverseGaussianFrailty`, `TweedieFrailty`, `AllOrNothingVaccine`, `LeakyVaccine`, `DegreePGF` & `excess_degree_pgf`, `MultiHitThreshold`, `BivariateTraitLaplace`), `herd_immunity_threshold`, `laplace_final_size`, `laplace_sellke_ode`, `laplace_renewal_trajectory`, `dwell_laplace`, `branching_extinction_prob`, `euler_lotka_r`, `diagnose_frailty_vs_multihit`.
4. **Rao–Blackwellized Rare-Event Importance Sampling (`src/rare_events.jl`, Vignette 17):**
   - Strictly nonnegative log-space order-statistic DP `rb_order_stat_logprob` / `rb_order_stat_prob`, `rare_event_final_size` (`:rb_esscher` with exact joint Cramér–Chernoff saddlepoint dwell tilting, `:rb_plain`, `:stopping_is`, `:naive_mc`), and `rare_event_exceedance_posterior`.
5. **Global Sensitivity Analysis & Coupled Counterfactuals (`src/sensitivity.jl`, Vignette 18):**
   - `sellke_sobol` (Janon/Jansen epistemic + per-lane Philox stochastic Sobol' indices + aggregate epistemic/aleatoric decomposition with bootstrap CIs), `compare_interventions`, and residual-audited `InitialHistory`-conditioned `retrospective_counterfactual`.
6. **Continuous Waning Immunity (`src/waning.jl`, `@susceptibility`, Vignette 19):**
   - `@susceptibility R(a) = ...` DSL support (`SusceptibilityKernel`), `AbstractWaningCurve` (`ExponentialWaning`, `HillWaning`, `DelayedExponentialWaning`, `CallableWaning`), `SellkeWaning`, `simulate_waning` (with stochastic waning speeds & repeat-infection boosting), exact $O(h^2)$ mass-conserving `waning_flln` PDE/Volterra solver, and exact `waning_endemic_equilibrium`.
7. **Non-Centered Sellke Bayesian Inference (`src/inference_ncp.jl`, Vignette 20):**
   - `GaussianSellkeNoise`, `gaussian_noise_dim`, tuning-free `ncp_elliptical_slice` (Murray–Adams–MacKay ESS + adaptive non-centered MH), and adaptively tempered `ncp_smc` with unbiased log marginal likelihood (`log_evidence`) integrating directly with `AbstractObservationModel` / `observe(...)`.
8. **Dynamic Low-Rank Graphon Mixing, Correlated Traits & EPNs (`src/lowrank_epn.jl`, Vignette 21):**
   - Exact $O(R N \log N)$ competing-channel `LowRankContact` (`activity_driven_contact`, `sbm_lowrank_contact`, `simulate_lowrank`), correlated $(A_i, B_i)$ traits (`GaussianCopulaTraits`, `GammaLinearTraits`, `DiscreteTraitMixture`, `final_size_correlated_traits`, `simulate_correlated_traits`), and directed Kenah–Miller `EpidemicPercolationNetwork` (`build_epn`, `epn_out_component`, `epn_in_component`, `epn_component_summary`, `epn_ensemble_stats`).
9. **Non-Markovian Volterra FLLN & FCLT Converters (`src/volterra_limits.jl`, Vignette 22):**
   - Exact multi-compartment renewal FLLN (`to_volterra_flln`, `can_convert_volterra`, topologically sorted stages + 2-pass midpoint predictor-corrector) and Gaussian SVIE FCLT fluctuation bands (`to_volterra_fclt`) without Erlang phase-type approximation.

## Prior-Art Audit vs. Genuine Manuscript Candidates (`epirecipes/EpiPapers.jl`)

Following a thorough audit against `lab/reviews/Sellke_Construction_Literature_Review.md`, `lab/reviews/Sellke_Catalyst_Implementation_Specification.md`, and `lab/reviews/Differentiable_Sellke_Agent_Based_Models.md`, most of the capabilities implemented in Vignettes 15–22 are **valuable package features and pedagogical vignettes built on established prior literature**, *not* standalone novel research papers:

### Established Prior Art (Vignette-Appropriate, Cited — Not Standalone Novel Papers)

| Implemented Feature / Vignette | Key Prior Art | Why Not Standalone Novel |
|---|---|---|
| Event-driven indexed-heap Sellke + paired interventions (`06`, `09`, `18`) | Sellke (1983); Cook et al. (2008); Anderson (2012); Bootsma & van Boven (*medRxiv* 2026, `10.64898/2026.07.16.26358219`) | Direct 2026 precedent for priority-queue Sellke simulation and coupled intervention experiments. |
| Laplace-transform frailty & power-law SIR (`16`) | Novozhilov (2008); Streftaris & Gibson (*Biostatistics* 2012); House (*MMNP* 2014); Britton–Ball–Trapman (*Science* 2020); Izyumtseva, KhudaBukhsh, Gomes & Rempała (`arXiv:2608.22122`, Aug 2026) | Izyumtseva et al. (2026) derive $s(t) = s_0 \mathcal{L}_W(H(t))$ directly from individual Sellke thresholds; Streftaris & Gibson (2012) already establish non-exponential multi-hit tolerances. |
| Sellke Sobol' global sensitivity analysis (`18`) | Kouye, Prieur & Vergu (*MMNP* 2025) | Variance decomposition via Sellke thresholds/durations is already published; `SplitSellkeNoise` per-lane decomposition is a clean software generalization. |
| Continuous waning immunity & FLLN/FCLT Volterra limits (`19`, `22`) | Pang & Pardoux (*AAP* 2022); Forien, Pang, Pardoux & Zotsa-Ngoufack (*AAP* 2025, `10.1214/25-AAP2170`); Forien & Pardoux (`arXiv:2606.11845`, 2026) | Direct software implementation of their exact theorems & PDE/SVIE limits. |
| Non-centered Sellke Bayesian inference (`20`) | Neal & Roberts (2005); Xiang & Neal (2014, 2016); Rippler (`arXiv:2504.11836` / *Statistics and Computing* 2026, `10.1007/s11222-026-10956-z`) | Non-centered MCMC on discrete epidemics is established and actively developed; also requires honest caveats on tightly observed data (where NCP can worsen mixing). |
| Directed EPNs, households & graphon mixing (`21`) | Kenah & Robins (2007a,b); Kenah & Miller (2011); Ball & Clancy (1993); Ball & Critcher (*J. Math. Biol.* 2026); Pang, Pardoux & Velleret (`arXiv:2502.04225`, 2025) | Established network epidemic theory; `LowRankContact` is exact for nonnegative factorizations, while general dynamic hyperplane search remains open. |
| Non-Markovian reaction-network simulation & couplings (`13`, `22`) | Anderson (2007); Boguñá et al. (2014); Steele & Warne (*PLOS Comput. Biol.* 2026, `10.1371/journal.pcbi.1014687`, `NonMarkovMFABC`); NoMaSS (*Brief. Bioinform.* 2026) | Direct 2026 Julia/bioinformatics baselines for non-Markovian reaction networks and multilevel/multifidelity couplings. |
| Final-size threshold reduction (`17`) | Sellke (1983); Ball (1986); Ball & O'Neill (1999); House, Ross & Sirl (2013); Ball (*JAP* 2026, `10.1017/jpr.2026.10085`) | The threshold identity is classical; novelty (if any) would require proving optimal asymptotic efficiency / benchmarks of the nonnegative log-space DP + joint Cramér–Chernoff Esscher tilt against existing rare-event branching/splitting estimators. |

### Genuinely Promising Manuscript Candidates for `epirecipes/EpiPapers.jl`

Synthesizing the open gaps identified across all three review documents, the strongest paper-level research directions (each requiring formal proofs and rigorous benchmarks against the 2026 baselines above) are:

| Candidate Manuscript | Core Novel Contribution | Key Proof / Benchmark Obligations |
|---|---|---|
| **1. Structure-Aware Symbolic Compilation of Reaction Networks into Integrated-Hazard / Sellke IR** | Automatic lifting of `Catalyst.jl` stochastic reaction networks into typed integrated-hazard IR with formal **three-level equivalence contracts** (`:counts` vs. `:labelled` vs. `:coupled`), safe hybrid RTC/Sellke dispatch, and compositional semantics (including counterexamples where composition invalidates static clocks + optional Lean 4 finite-generator certificates). | Generator-preservation proof for exchangeable lifts; corpus classification coverage on realistic Catalyst models; benchmarks vs. JumpProcesses, Bootsma–van Boven (2026), and Steele–Warne (2026). |
| **2. Differentiable Sellke ABMs & Exact Cavity-Marginalized Gradients** | Keeping biological states strictly discrete (unlike GradABM / DEpiABS soft relaxations) while cleanly separating (i) local hybrid event-time/saltation derivatives, (ii) statistically unbiased expected-gradient estimators (score, coupled FD, auxiliary-path / `StochasticAD.jl` hazard-race primitives), and (iii) **Rao–Blackwellized randomized-index cavity gradients** exploiting the exact SIR cavity identity $\{T_i \le t\} = \{Q_i \le H_i^{(-i)}(t)\}$, plus ecological hybrid ABM demonstrations. | Exact finite-state block-exponential CTMC gradient oracles; cost-adjusted MSE vs. score, coupled FD (Anderson 2012), Gupta–Khammash (2013/2014), GradABM/DEpiABS, and message passing (Karrer–Newman 2010; Wilkinson–Sharkey 2014). |
| **3. Statistically Unbiased Threshold-Boundary & Moving-Interface Gradients** | Combining implicit event-time tangents with explicit crossing-interface ($H_i(T) - Q_i = 0$) and candidate-tie ($\tau_a - \tau_b = 0$) boundary corrections (Lee et al. 2018) or auxiliary-path jumps (Gupta–Khammash 2013/2014) for non-Markovian / hybrid threshold ABMs. | Unbiasedness proof beyond 1D single-threshold toys; variance/cost reduction over generic generator/score estimators. |
| **4. Low-Rank Geometric Threshold Search & Exact/Approximate Coupling Bounds** | Moving beyond $R$-channel splitting (which changes individual coupling) to dynamic geometric hyperplane search for $A_i^\top Z(t) \ge Q_i$ under changing hazard directions, paired with rigorous split-coupling divergence bounds for approximate NMF contact matrices. | Proved complexity under dynamic direction updates + explicit coupling divergence proof (not matrix-norm heuristics) + benchmarks vs. sparse/dense baselines. |
| **5. Reverse Compilation of Nonlinear Incidence via Bernstein Certificates & Identifiability Limits** | Automatically deciding when a macroscopic incidence law $\dot{s} = -\lambda_0(t) F(s)$ admits an exact microscopic frailty Sellke lift (complete monotonicity) vs. requiring Streftaris–Gibson non-exponential multi-hit tolerances, explicitly characterizing non-identifiability vs. time-varying interventions (`arXiv:2510.22791`). | Formal eligibility criteria, failure modes, and experimental design rules separating frailty from interventions. |
| **6. Doubly Variance-Reduced Non-Markovian Rare-Event Tail Estimation** *(targeted novelty check needed)* | Nonnegative log-space $O(k^2)$ order-statistic RB coupled with joint Cramér–Chernoff saddlepoint Esscher dwell tilting for arbitrary subcritical non-Markovian epidemic final-size tails ($p \sim 10^{-12}$). | Targeted literature search on rare-event epidemic importance sampling + asymptotic logarithmic efficiency proof + benchmarks vs. Ball–O'Neill exact recursions & multilevel splitting. |
| **7. Stochastic DDSA via Hazard-Indexed Sellke Empirical Processes** *(from `Discrete_Sellke_Research_and_Implementation.md` §7)* | Connecting deterministic DDSA (Frost et al. 2026) directly to finite-$N$ synchronous discrete Sellke via exact pathwise DKW–Massart uniform bands ($\sup_k |S_k^n/n - e^{-H_k^n}|$) and joint Brownian-bridge / feedback Gaussian fluctuation theory (without double-counting binomial noise). | Rigorous endogenous feedback fluctuation theorem + finite-population DDSA likelihood/coverage calibration beyond McVinish & Pollett (2012) CLTs. |
| **8. Episode-Based Non-Centered MCMC vs. Rippler & Discrete Boundary/Weak-Derivative Gradients** *(from `Discrete_Sellke_Research_and_Implementation.md` §§8–9)* | (a) Benchmarking $O(N + E)$ episode-threshold non-centered MCMC directly against $O(NK)$ stepwise-uniform **Rippler** (`arXiv:2602.10924`); (b) strictly unbiased discrete episode-boundary & local weak-derivative gradients for discrete ABMs without soft relaxations. | Reproduce Rippler's exact synthetic benchmark and report ESS/sec honestly (including regimes where larger episode jumps hurt); prove variance/cost gains of cavity/boundary weak derivatives over score & StochasticAD. |

*(Deferred track: Full line-list DDSA likelihood integration — to be coordinated later with `epirecipes/DiscreteDynamicSurvivalAnalysis.jl` and `epirecipes/DynamicSurvivalAnalysis`.)*

## Related Notes

- [Classical Sellke Construction](../literature/sellke-construction.md)
- [Non-Markovian Passage Times & Renewal Models](../literature/non-markovian-and-renewal.md)
- [Coupling, Bayesian Inference & Dynamic Survival Analysis](../literature/coupling-and-inference.md)
- [ADR-004: Counter-Based Keyed Quantile Noise Tape](../decisions/adr-004-quantile-noise-tape.md)
