# Sellke.jl — Round 8 Triangulated Review

**Revision:** `f29eb34`  
**Previous review baseline:** `1528ac5`  
**Scope:** 27 changed package files, including 9,492 inserted lines, all 30 executable vignettes, both vignette indexes, and the supporting literature reviews.

**Overall recommendation — request changes before presenting the new research functionality as validated.**

The package has made substantial progress. The independent CTMC and discrete oracles, conditional order-statistic calculation, intervention infrastructure, and increasingly comprehensive examples are particularly valuable. However, several new methods silently compute the wrong probability law, and multiple vignettes make claims contradicted by their own executable examples.

## Executive summary

| Area | Assessment |
|---|---|
| Core Sellke simulation | Existing foundations remain strong |
| Gaussian latent-noise inference | **Critical correctness defects** |
| Randomized QMC | **Critical correctness defect** |
| Centered and ASIS inference | **Critical correctness defect** |
| Deterministic simulation | Incorrect handling of Markovian mean dwells |
| Laplace and renewal calculus | Several incorrect formulas and numerical edge cases |
| Rare-event methods | Promising conditional DP, inadequate validation and uncertainty handling |
| Continuous waning | Useful specialized solver, unsafe integration with general problem dispatch |
| Volterra limits | FLLN eligibility too permissive, FCLT incorrect for important advertised cases |
| CTMC and discrete oracles | Strong foundations, boundary derivatives require correction |
| Gradient estimators | Multiple unjustified unbiasedness claims |
| Vignette executability | Four confirmed API errors across three vignettes |
| Vignette mathematical accuracy | Substantial corrections required, especially 15–30 |
| Scholarly attribution | Ten missing reference sections and several incorrect bibliography entries |
| Curriculum | Reorganization strongly recommended |

### Verification performed

I read all 30 vignette sources, examined the implementation and relevant changes against the previous revision, cross-referenced the literature review documents, consulted external publication records, and executed the Julia examples.

| Verification | Result |
|---|---:|
| Complete package test suite | **32,746 / 32,746 passed** |
| Seven new research test files, run separately | **629 / 629 passed** |
| Executable Julia blocks examined | 135 |
| Confirmed vignette API failures | 4 |
| Vignettes containing those failures | 18, 27, 29 |
| Additional ordinary-script scope failures | 24, 26 |
| Targeted mathematical/runtime counterexamples | Multiple confirmed |

Julia version was 1.13.4. The complete suite took approximately seven minutes. The vignette execution used isolated Julia modules, with blocks executed sequentially within each vignette. I also reran the affected examples with corrections in memory.

I did not perform a complete Quarto HTML build. The distinction matters for the two script-scope failures discussed below.

The workspace rejected permission to create the requested Markdown file, so the complete report is provided here. No repository files were modified.

---

# Part A — Codebase audit

## A1. Critical

### C1. GaussianSellkeNoise aliases independent epidemic random variables

**Locations**

- `src/inference_ncp.jl:49–58,73–114`
- `src/inference_ncp.jl:361–370,568–577,907–923`
- `src/discrete_methods.jl:507–527`
- `src/solvers/order_stat.jl:260–262,298–299,496–506`
- `src/solvers/individual.jl:712–724`
- `src/distributions.jl:906–916`
- `src/solvers/discrete.jl:936–945,1512–1514`

**Failure**

The Gaussian coordinate allocation is not injective.

`_gaussian_coord` extracts only the lower 48 bits of the entity identifier:

```julia
lo = Int(UInt64(entity_id) & 0x0000_ffff_ffff_ffff)
```

The dwell coordinate is then constructed from `lo`, `sub_id`, and `step`. The class portion of the packed entity identifier is discarded.

Consequently, the following distinct individuals can use the same Gaussian coordinate:

```julia
pack_entity_id(0, 1)  # first initial founder
pack_entity_id(1, 1)  # first subsequently infected individual
```

This violates the independent infectious-period assumption underlying the simulation and posterior.

**Confirmed numerical counterexample**

Consider a density-dependent SIR model with \(S_0=I_0=1\), \(\beta=100\), and \(\gamma=1\). Using `GaussianSellkeNoise([0.0, 0.0, 1.0], 1, 2)`, I obtained:

| Event | Time |
|---|---:|
| Infection | 0.0069314718 |
| Founder recovery | 0.6931471806 |
| Secondary-case recovery | 0.7000786524 |

Both infectious durations are exactly \(\log 2\).

The second Gaussian dwell coordinate should allow a different duration. Instead, the two individuals share the same coordinate.

A particularly clear statistical consequence follows from exponential memorylessness. Conditional on transmission occurring before founder recovery, independent exponential durations give probability \(1/2\) that the secondary case recovers first. With the aliased durations, that probability is zero.

There are additional problems in the same implementation.

- Individual threshold addressing discards relevant group and identity information.
- Distinct stage/subchannel combinations can collide through the additive coordinate formula.
- Unsupported lanes fall back to a Philox tape fixed across posterior evaluations.
- Extra coordinates use modulo hashing, which also permits collisions.

The fallback issue is especially serious for non-exponential epidemics. A single competing Gamma exit is drawn with `sub_id=1`. In vignette 20, the automatic allocation gives 180 threshold and 200 dwell coordinates. The corresponding first-hop dwell expression fits only the first 20 lower entity indices before falling back to Philox.

Thus a substantial proportion of the intended latent epidemic randomness is held fixed.

**Affected functionality**

`ncp_elliptical_slice`, `ncp_smc`, `centered_da_mcmc`, `asis_sellke_mcmc`, and `discrete_episode_mcmc`.

**Fix**

1. Compile a model-specific layout of independent latent coordinates.
2. Reserve disjoint ranges for founders, infection ranks, classes, visits, autonomous stages, branching decisions, and competing exits.
3. Reject unsupported unbounded or dynamic layouts until there is a mathematically valid augmentation scheme.
4. Remove modulo hashing from exact-inference paths.
5. Ensure every stochastic input affecting the likelihood is either represented in the latent variables or integrated out correctly.

**Required regression tests**

- Distinct founder and secondary-case duration coordinates.
- Independent duration covariance across many Gaussian tapes.
- The two-person recovery-order probability above.
- Marginal path distributions against the CTMC and discrete oracles.
- Posterior comparisons against exact finite-state likelihoods.

This is the highest-priority issue in the revision.

---

### C2. Randomized QMC changes the epidemic probability law

**Locations**

- `src/noise.jl:669–687,701–717`
- `src/deterministic.jl:272–286`
- `src/solvers/order_stat.jl:262,498`

`_qmc_coord` calculates the packed class identifier but ignores it in the dwell branch:

```julia
elseif lane == LANE_DWELL && sub == 0 && s == 1 && lo >= 1
    d = 2 * lo
```

The same founder/secondary-case collision occurs.

With `QMCSellkeNoise(1, 4)`, the two-person experiment produced:

| Event | Time |
|---|---:|
| Infection | 0.0069319075 |
| Founder recovery | 1.2482987254 |
| Secondary-case recovery | 1.2552306330 |

Both durations equal 1.2482987254.

Cranley–Patterson randomization cannot repair coordinate aliasing. A randomized coordinate can have the correct uniform marginal while the joint distribution remains incorrect.

Therefore the unbiasedness claim in `vignettes/15_deterministic_and_qmc_sellke.qmd:13` is invalid for the current implementation.

**Fix**

Use the same injective semantic coordinate layout required for Gaussian noise. Distinct coordinates beyond the available Halton dimension should fall back to independently keyed random numbers. Test the joint law against the small CTMC oracle before reporting QMC variance reductions.

---

### C3. The centered and ASIS kernels do not generally preserve the target posterior

**Locations**

- `src/inference_ncp.jl:789–864`
- `src/inference_ncp.jl:919–931`
- `src/inference_ncp.jl:981–1004`
- `src/diagnostics.jl:1131–1155`
- `src/solvers/individual.jl:637–640`

There are three independent issues.

#### C3a. Changing dwell parameters breaks the fixed-path transformation

The centered parameter proposal evaluates a path likelihood at the current trajectory. After acceptance it reconstructs order-statistic infection thresholds and simulates again.

For a recovery-rate proposal \(\gamma\to\gamma'\), the existing Gaussian dwell coordinates still imply durations transformed using the new rate.

For exponential infectious periods,

\[
D=\frac{-\log(1-U)}{\gamma}.
\]

Preserving \(D\) after changing \(\gamma\) requires

\[
U'=1-e^{-\gamma'D}.
\]

The implementation reconstructs infection thresholds, leaving dwell coordinates unchanged. The replayed trajectory can consequently change after the acceptance decision. The resulting observation likelihood is no longer the likelihood used in the centered acceptance ratio.

**Fix:** Restrict centered updates immediately to parameters affecting only eligible driven hazards. Implement a complete inverse transformation for changed autonomous distributions, including censoring and routing, before supporting more general parameters.

#### C3b. Non-Markovian centered inference fails at runtime

The simulation uses `SellkeOrderStat()` at line 923, while line 930 calls `loglikelihood_sellke_path` for non-Markovian models.

The latter explicitly requires `SellkeIndividual()` or `SellkeHybrid()`.

A Gamma SIR test produced the expected `ArgumentError` from the likelihood implementation.

**Fix:** Use a compatible labelled simulation and inverse reconstruction, or reject non-Markovian centered inference before beginning a chain.

#### C3c. Species and driven-class indices are conflated

At line 800:

```julia
g_ids = plan.groups_by_class[s_idx]
```

`s_idx` is a species index. `groups_by_class` is indexed by the local driven-class index, as demonstrated by `src/solvers/individual.jl:637–640`.

For a model with one driven class whose susceptible species is not species 1, this can cause an out-of-bounds lookup.

**Fix:** Resolve the driven-class position explicitly and test models with permuted species order.

Even after correcting these three defects, C1 must be resolved before claiming posterior invariance.

---

## A2. High

### H1. SMC can return an apparently successful posterior when every likelihood is zero

**Locations:** `src/inference_ncp.jl:623–637,665–697,741–747`

When every incremental log weight is `-Inf`, `_weights_and_ess` returns zero ESS and a nonfinite normalization constant.

The subsequent code constructs an all-zero weight vector, divides by a numerical floor, and forces the last cumulative probability to one.

I tested an observation likelihood that always returns `-Inf`, with 16 particles and no rejuvenation.

The result reported:

```text
β mean = 1.9095 ± 0.0
95% CI = [1.9095, 1.9095]
ESS = 16.0
```

There is no posterior probability measure for this input.

**Fix:** Abort with a specific degeneracy error whenever the normalizing constant is nonfinite or all weights vanish. Report conditional ESS before resampling and genealogical diversity after resampling.

The unconditional `Float64(P)` passed to the result summarizer at line 747 is also misleading as an importance ESS diagnostic.

---

### H2. Deterministic Markovian dwells ignore `dwell_mode`

**Locations**

- `src/noise.jl:578–635`
- `src/distributions.jl:906–910`
- `src/deterministic.jl:44–59`
- `vignettes/15_deterministic_and_qmc_sellke.qmd:67–83`

The Markovian autonomous exit path directly calls:

```julia
e = draw_exp(noise, LANE_DWELL, entity_id, 0, hop_step)
τ = e / spec.total_rate
```

The special deterministic mean and median logic resides in `draw_dwell`. It is bypassed by this path.

The vignette provides an immediate regression test.

| Mode | Attack | Peak I |
|---|---:|---:|
| Harmonic + stratified | 872 | 239 |
| Harmonic + mean | 872 | 239 |

The output explicitly annotates the second row as a distorted sharper peak, despite identical values.

**Fix:** Dispatch Markovian waiting times through a dwell-aware primitive, preserving the existing Philox path for ordinary stochastic simulation.

Add direct tests that Markovian `:mean` produces \(1/\gamma\), `:median` produces \(\log(2)/\gamma\), and `:stratified` produces the prescribed deterministic quantiles.

---

### H3. Incorrect inverse-Gaussian frailty Laplace transform

**Locations:** `src/laplace.jl:48–51,281–285,340–343,404–409`

For a frailty distribution with mean \(\mu\) and variance \(v\), the correct transform is

\[
L(H)=
\exp\left[
\frac{\mu^2}{v}
\left(1-\sqrt{1+\frac{2vH}{\mu}}\right)
\right].
\]

The implementation uses \(\mu/v\) in the exponent.

Consequently,

\[
-L'(0)=1
\]

for every supplied mean, whereas `mean_susceptibility` and the separately implemented first derivative assume \(-L'(0)=\mu\).

The error remains invisible in vignette 16 because the example uses unit mean.

**Fix**

```julia
c = m.mean_a^2 / m.σ2
```

Update the docstring and add derivative checks at non-unit means, including the identity

\[
L''(0)=\mu^2+v.
\]

---

### H4. `laplace_final_size` can return an unconverged result near criticality

**Location:** `src/laplace.jl:635–669`

The solver performs at most 400 fixed-point iterations. It subsequently attempts to polish the root with Brent's method using a lower bracket endpoint equal to half the current iterate.

Near criticality, this lower endpoint can remain well above the physical root.

**Confirmed counterexample**

```julia
laplace_final_size(HomogeneousSusceptibility(), 1.00001)
```

| Quantity | Result |
|---|---:|
| Returned final size | 0.004959728 |
| Correct nonzero root | approximately 0.0000199997 |

The returned value is approximately **248 times too large**.

The homogeneous equation is

\[
z=1-e^{-R_0z}.
\]

**Fix:** Construct a genuine positive-root bracket, use cancellation-safe `expm1`, separate the trivial root, and check the residual before returning.

Also define the \(i_0=0\) convention explicitly. For a supercritical epidemic without imported infection, the nonzero solution represents an infinitesimal-seeding or major-outbreak limit.

---

### H5. Multi-hit thresholds are incorrectly treated as ordinary frailties in final-size calculations

**Locations:** `src/laplace.jl:246,266,635–640`

`mean_susceptibility(::MultiHitThreshold)` is defined as the threshold density at zero.

For Gamma shape greater than one, this is zero. As a result, `laplace_final_size` takes the early return giving zero final size, including cases with positive initial infection pressure.

That derivative at zero measures initial response. It cannot generally parameterize a multi-hit epidemic through the same \(R_0/E[AB]\) normalization used for frailty mixtures.

**Fix:** Provide a separate transmission-scale formulation for arbitrary threshold survival distributions. Reject singular \(R_0\) normalization when the initial slope vanishes or is infinite.

---

### H6. Generic Laplace quadrature returns finite values for nonexistent moment-generating functions

**Locations**

- `src/laplace.jl:891–931,963–1016`
- `src/oracles.jl:492–524`

For unsupported dwell distributions, the implementation applies a 64-point quantile midpoint approximation.

I obtained

```julia
dwell_laplace(LogNormal(), -0.1)
# 1.2004346247049107
```

The true value is infinite because a lognormal distribution has no finite positive exponential moment.

This matters for subcritical Euler–Lotka calculations requiring evaluation at negative arguments. A numerical root can be manufactured where the corresponding exponential decay rate is undefined.

The same generic approximation is converted to `BigFloat` inside `ball_final_size_exact`, giving high-precision arithmetic applied to low-precision approximate transforms.

**Fix**

- Restrict negative-argument evaluation to distributions with an established MGF domain.
- Use explicit divergent-domain handling.
- Provide certified transform implementations for exact Ball calculations.
- Separate approximate quadrature-based final-size calculations into an explicitly approximate API.
- Check PMF normalization and negativity before clamping.

---

### H7. The SIR parameter extraction silently accepts incompatible models

**Locations**

- `src/rare_events.jl:327–370,564–573,632–638`
- `src/deterministic.jl:150–217`
- `src/waning.jl:541–592`

The shared rare-event extractor identifies infectious compartments by probing a synthetic state with a single autonomous occupant.

This does not establish the required linear epidemic structure.

For example, consider:

\[
S+I\longrightarrow2I,\qquad I\longrightarrow H,\qquad H\longrightarrow R,
\]

with \(H\) noninfectious.

Line 366 counts all nonabsorbing autonomous occupants as initial infectives. An initial condition containing only hospitalized individuals can consequently yield a positive infection exceedance probability, even though infection is impossible.

Other unsupported features can be silently discarded:

- Saturating transmission.
- Calendar-dependent hazards.
- Nonfresh initial ages.
- Intervention schedules.
- Heterogeneous infectiousness.
- Competing autonomous outcomes.

The zero-transmission case can also fail identification because no probe has positive infection hazard.

`continuum_sellke` similarly infers a macroscopic transmission coefficient from one probe, which is insufficient to establish bilinear incidence.

**Fix:** Introduce a shared structural eligibility check with method-specific restrictions. Validate the actual transition graph and symbolic hazard factorization, founder eligibility, initial conditions, and interventions. Return a diagnostic explaining every rejected feature.

---

### H8. Initial recovered mass is omitted from renewal trajectories

**Locations**

- `src/deterministic.jl:164–168,206–217`
- `src/laplace.jl:819–824,870–874`

`continuum_sellke` normalizes initial susceptible and infectious counts by the entire population. The renewal solver subsequently computes recovered mass relative to \(S_0+I_0\).

For initial fractions \(S_0=0.7\), \(I_0=0.1\), \(R_0^{\mathrm{init}}=0.2\), the returned components sum to 0.8 instead of one.

**Fix:** Pass initial removed mass explicitly or derive it from the total population convention. Test initial conditions containing recovered or vaccinated occupants.

---

### H9. `@susceptibility` is not protected by general solver dispatch

**Locations**

- `src/dsl.jl:1198–1201`
- `src/problem.jl:604–625,786–808`
- `src/waning.jl:541–592`
- `src/volterra_limits.jl:213–236`

Using the model from vignette 19, I confirmed:

```text
prob.report.level = :trajectory
typeof(solve(prob).alg) = SellkeIndividual
can_convert_volterra(prob) = true
```

The specialized waning semantics are implemented through `SellkeWaning()`. The ordinary trajectory path does not implement the recovered-host reinfection hazard introduced by the metadata.

Further, the specialized solver searches through metadata without binding the selected susceptibility kernel to its declared species. The initial recovered compartment is identified separately as the first suitable absorbing species.

A model with several absorbing species can therefore use the wrong initial recovered population.

**Fix**

- Introduce a dedicated continuous-waning structural trait.
- Route eligible problems to `SellkeWaning` automatically.
- Reject unsupported ordinary engines and converters.
- Validate the declared recovered and infectious species explicitly.
- Reject unsupported intervention and initial-condition options.

A model annotation affecting the stochastic law must never become silently inert.

---

### H10. Waning equilibrium truncation can produce an impossible recovery-to-reinfection interval

**Location:** `src/waning.jl:629–655`

The numerical integral for

\[
T_R(\lambda)=\int_0^\infty
  \exp\left[-\lambda\int_0^a\sigma(s)\,ds\right]da
\]

uses a finite cutoff and adds an approximate exponential tail only when susceptibility at the cutoff is positive.

**Confirmed counterexample**

```julia
waning_endemic_equilibrium(
    0.5, Dirac(5.0),
    DelayedExponentialWaning(1200.0, 0.1)
)
```

The reported mean waiting time is 1,000 days.

The host is completely refractory for 1,200 days. A mean below 1,200 is mathematically impossible.

**Fix:** Integrate deterministic refractory intervals analytically. Extend the numerical domain until the remaining tail is controlled, and distinguish numerical failure from a nonendemic equilibrium.

---

### H11. Low-rank and waning save grids lose requested observations

**Locations**

- `src/waning.jl:378–395`
- `src/lowrank_epn.jl:201–213,292–320`

Both implementations initialize the save index to 2, assuming the user-provided grid begins at the initial time.

I confirmed that a waning simulation with `saveat=[1.0, 2.0, 3.0]` returns:

```julia
[0.0, 2.0, 3.0]
```

The requested observation at time 1 is lost.

There is a separate low-rank tie-handling problem. Two initial infectives with `Dirac(1.0)` durations and unit-spaced saving produce:

```julia
I == [2, 1, 0]
```

For right-continuous observation after both simultaneous recoveries, the correct answer is:

```julia
I == [2, 0, 0]
```

**Fix:** Start at the first requested time strictly after the initial time, validate vector save grids, and process every event at a common timestamp before saving the post-event state.

---

### H12. EPN major-outbreak attack rates use incorrect ensemble weighting

**Location:** `src/lowrank_epn.jl:794–800,825–839`

For each graph \(g\), let \(p_g\) be the fraction of possible seeds generating a major outbreak, and \(m_g\) the conditional mean attack fraction among those seeds.

The implementation averages \(m_g\) across graphs having at least one qualifying seed.

For a uniformly sampled seed and random graph, the correct conditional expectation is

\[
E[Z/N\mid\mathrm{major}]
=
\frac{E[p_gm_g]}{E[p_g]}.
\]

A graph with one qualifying seed should contribute less than a graph where every seed qualifies.

**Fix:** Accumulate the total qualifying attack fractions and number of qualifying seeds across all graph replicates. Expose the existing graph-conditioned average separately if useful.

---

### H13. Volterra conversion eligibility is substantially too permissive

**Locations**

- `src/volterra_limits.jl:110–118,213–236,253–263,355–417`
- `src/solvers/order_stat.jl:437–465`

The converter principally checks classification level, fresh initialization, flows, and interventions.

The actual numerical implementation supports a narrower structural family.

Examples of missing eligibility checks include:

- Entry reactions such as births that require the separate entry-channel machinery.
- Non-exponential driven thresholds.
- Persistent heterogeneity.
- Continuous waning.
- Enabling-time-dependent autonomous dwell distributions.
- Composite branching with external competing exits.

For the final case, `_build_auto_volterra_kernel` selects the branching distributions and probabilities, omitting the independent external competing exits.

This changes both the survival kernel and destination probabilities.

**Fix:** Build one explicit conversion report shared by `can_convert_volterra` and the actual constructors. Reject every unsupported trait until its limiting kernels are implemented.

---

### H14. FCLT linearization uses raw infectious counts for age-dependent infectivity

**Locations:** `src/volterra_limits.jl:421–445,500–514,579–588,685–699`

The FLLN maintains effective infectious mass using the infection-age kernel.

The FCLT constructs a Jacobian by perturbing the ordinary compartment counts and subsequently multiplies that Jacobian by ordinary count fluctuations.

For an age-dependent infectivity profile \(K(a)\), the force of infection depends on

\[
I_{\mathrm{eff}}(t)=\int K(a)\,\nu_t(da),
\]

so the corresponding linearization must depend on

\[
\delta I_{\mathrm{eff}}(t)=\int K(a)\,\delta\nu_t(da).
\]

A simple counterexample is \(K(a)\equiv0\). The infection flux must have identically zero fluctuation. Perturbing raw infectious counts can still give a nonzero transmission Jacobian.

**Fix:** Maintain and propagate the kernel-weighted cohort fluctuation process. Temporarily disable FCLT conversion for nonconstant infectivity kernels.

---

### H15. FCLT routing variance is incorrectly pooled over cohorts

**Location:** `src/volterra_limits.jl:619–672`

The implementation first calculates cohort-specific exit fluctuations and subsequently adds multinomial routing noise using a pooled destination probability.

For two destinations with cohort-specific probabilities \(p_c\), the correct conditional routing variance is

\[
\sum_c n_c p_c(1-p_c).
\]

The implemented pooled version is

\[
\left(\sum_c n_c\right)\bar p(1-\bar p).
\]

The excess variance is

\[
\sum_c n_c(p_c-\bar p)^2.
\]

This is positive whenever destination probabilities vary between cohorts.

That situation occurs naturally with destination-dependent dwell distributions and competing risks.

**Fix:** Generate the routing covariance separately for each cohort and sum the resulting fluctuations.

---

### H16. Retrospective counterfactual reconstruction silently substitutes approximate histories

**Locations:** `src/sensitivity.jl:456–477,497–525,563–582`

Three features invalidate a general exact-history interpretation:

1. Missing event metadata returns `nothing`, followed by a fresh restart.
2. Initial occupants are treated as entering at `t0`, discarding prior ages.
3. FIFO reconstruction is used when entity identifiers are unavailable.

For non-exponential periods, FIFO is generally incorrect. Active individuals need not be the most recently infected individuals.

The residual diagnostic also catches every exception and returns `nothing`, concealing unsupported situations.

**Fix:** Require complete entity-level histories for exact reconstruction. Preserve founder ages, validate observation resolution, and expose any approximate reconstruction as an explicit opt-in mode with a diagnostic.

Also distinguish conditional re-simulation given the historical state from posterior replay of the same latent epidemic.

---

### H17. Split coupling can simulate the wrong alternative CTMC

**Locations**

- `src/sensitivity.jl:633–650,667–673,696–720`
- `src/oracles.jl:114–133`
- `src/gradients.jl:401–414,455–470`

The compatibility test compares species names and the number of reactions.

The implementation then obtains the propensity evaluator and stoichiometry from the baseline problem and uses them for both paths.

Matching names and reaction counts does not guarantee matching:

- Reaction ordering.
- Reaction stoichiometry.
- Parameter ordering.
- Propensity expressions.
- Time horizons.

Two genuinely different Markovian models can pass the current check.

Furthermore, `_is_pure_markov` checks the autonomous exit policies and driven threshold distributions. It does not itself establish the absence of heterogeneous agents, flows, intervention programs, or infectivity kernels.

The CTMC oracle has extra exclusions at `src/oracles.jl:128–129`, but still needs a heterogeneity check. Other consumers of `_is_pure_markov` require the corresponding stricter eligibility validation.

**Fix:** Require an identical compiled reaction structure or construct separate propensity and transition evaluators with an explicit channel mapping. Validate all model features and horizons.

---

### H18. CTMC sensitivity oracle fails at support-changing parameter boundaries

**Locations:** `src/oracles.jl:74–90,155–159,182–205,447–465`

The reachable-state enumeration excludes transitions with zero baseline propensity. The derivative generator is constructed by finite differences on this restricted state space.

For \(\beta=0\), infection states disappear from the enumeration even though their derivatives with respect to \(\beta\) are nonzero.

I tested the two-person, density-dependent SIR model with \(\gamma=T=1\).

The infection probability has derivative

\[
\left.\frac{\partial}{\partial\beta}
P(\text{infection by }1)\right|_{\beta=0}
=1-e^{-1}
=0.63212056.
\]

| β | Oracle derivative |
|---:|---:|
| 0 | 0.000000 |
| \(10^{-8}\) | 0.319221 |

The second error arises from a symmetric finite difference crossing into negative rates, combined with rate clipping.

The block-matrix exponential itself is correct given a correct \(Q'\).

**Fix**

- Enumerate a structural or union support independent of the baseline positive-rate test.
- Differentiate the propensity expressions analytically where possible.
- Use admissible one-sided derivatives at parameter boundaries.
- Test support-changing transitions explicitly.

---

### H19. Same-sample score baselines introduce finite-sample bias

**Locations**

- `src/gradients.jl:275–283`
- `src/gradients.jl:874–904`
- `src/discrete_methods.jl:270–276`

The score implementations subtract the mean outcome estimated from the same sample:

\[
\widehat g=
\frac1M\sum_{r=1}^M(Y_r-\bar Y)S_r.
\]

Assuming an exact mean-zero score,

\[
E[\widehat g]
=\frac{M-1}{M}E[YS].
\]

Thus the estimator is biased whenever the control variate is enabled.

For randomized cavity gradients, the corresponding factor is \((n_i-1)/n_i\) for the score contribution of each sampled node. A node sampled only once has its entire score contribution removed.

The cavity path derivative and the score component must be treated separately.

**Fix**

Use an independent pilot baseline, leave-one-out baselines, or the unbiased sample covariance normalization. For cavity estimates, use node-specific independent or leave-one-out baselines and address singleton observations explicitly.

Recalculate standard errors to account for the shared estimated baseline.

---

### H20. The continuous score and auxiliary-path implementations use numerical derivatives

**Locations:** `src/gradients.jl:259–278,499–516`

The score uses

```julia
(ll_hi - ll_lo) / (2.0 * h)
```

and the auxiliary-path estimator uses finite differences of clipped reaction propensities.

These are generally approximations to the score and generator derivative.

For parameters entering rates linearly, the generator derivative can be exact up to rounding in the interior. That does not establish strict unbiasedness for arbitrary nonlinear propensities.

**Fix:** Supply analytic or automatic propensity derivatives and compatible path-likelihood derivatives. Otherwise identify the estimator as a finite-difference approximation and expose its step-size sensitivity.

---

### H21. Discrete score gradients are wrong at probability boundaries

**Location:** `src/discrete_methods.jl:255–265`

The discrete score contributions are skipped whenever \(p=0\) or \(p=1\).

For \(S_0=I_0=1\), \(N=2\), \(K=1\), and \(\Delta t=1\),

\[
E[C_1]=1-e^{-\beta/2}.
\]

Its right derivative at zero is \(1/2\).

The implementation returned zero with zero standard error.

The discrete oracle already contains the correct endpoint derivatives at `src/discrete_methods.jl:43–54`.

**Fix:** Reject singular score configurations, or dispatch to boundary or weak derivatives. Include the above example in the regression suite.

---

## A3. Medium

| ID | Location | Finding and concrete fix |
|---|---|---|
| M1 | `src/inference_ncp.jl:163–169` | A constant chain receives ESS equal to its length. I confirmed `_mcmc_ess(ones(100)) == 100`. Return an undefined diagnostic or zero with a degeneracy warning. |
| M2 | `src/inference_ncp.jl:238–253` | Half-line transformations clamp the unconstrained variable and log-Jacobian to ±50. Beyond the clamp, the transformed density can have flat improper tails. Use the true exponential transform and reject overflow safely. |
| M3 | `src/noise.jl:412–413` | `next_replicate` overwrites both component replicate indices of a split tape. Tapes with the same seed and different original replicate IDs can collapse into identical streams. Preserve a documented stream offset or provide separate component-replicate control. |
| M4 | `src/sensitivity.jl:159–168`, `src/noise.jl:345–363` | Sobol factor validation accepts overlapping groups such as `:thresholds` and `:q_ord`. These cannot be interpreted as disjoint independent mechanisms. Validate masks for overlap and duplicates. |
| M5 | `src/rare_events.jl:297–324` | Ten naive simulations with no hits returned probability 0, SE 0, CI `[0,0]`, and relative error 0. Use an exact binomial upper bound for naive sampling and explicit unresolved-tail diagnostics for importance sampling. Distinguish impossible events from numerical failure. |
| M6 | `src/laplace.jl:521–525` | `exp(H) * (-L′(H))` can evaluate as `Inf * 0`. For Poisson degree mean 4, the large-\(H\) limit of \(G_1(e^{-H})\) is \(e^{-4}\). Evaluate the PGF derivative directly or in log space. |
| M7 | `src/laplace.jl:222–232,1042–1075` | Unknown susceptibility maps default to completely monotone, while unsupported threshold distributions default to false. The slope diagnostic calls ambiguous nonmonotone patterns homogeneous. Add an unknown/inconclusive status and distinguish analytic certification from empirical diagnostics. |
| M8 | `src/lowrank_epn.jl:430–450` | Gaussian copula marginals are silently censored at zero. Reject inappropriate marginal support or document the censored distribution explicitly. |
| M9 | `src/lowrank_epn.jl:442–450` | `GammaLinearTraits.corr` is a mixing coefficient. The Pearson correlation is \(\rho/\sqrt{\rho^2+(1-\rho)^2}\). Rename the argument or transform a requested correlation to the correct coefficient. Update `BivariateTraitLaplace` consistently. |
| M10 | `src/gradients.jl:72–87` | Stable event sequences are diagnosed using reaction IDs alone. Two labelled recoveries can exchange order while all recorded reaction IDs remain unchanged. Compare entity IDs, event identities, and ties when claiming labelled stability. |
| M11 | `src/discrete_methods.jl:445–460` | `discrete_competing_exit([0.0,1.0],1.0,0.0)` returns destination 1 despite its zero probability. Validate the mark’s domain and use half-open cumulative selection. |
| M12 | `src/diagnostics.jl:275–299,780`, `src/diagnostics.jl:1157` | The two-argument jump likelihood treats `pmap` as a complete parameter map. Providing only an updated β in an SIR model produced `Missing parameter value(s): γ`. Merge partial overrides against the established solution parameters, consistent with the labelled likelihood, or document the complete-map requirement. |
| M13 | `src/deterministic.jl:55–59`, `src/noise.jl:585–606` | A single pooled susceptible count is used for deterministic quantiles across classes. Midpoints and harmonic thresholds require the population size of each class. Supply class-specific sizes or reject unsupported multitype deterministic layouts. |
| M14 | `src/sensitivity.jl:788–821`, `src/solvers/individual.jl:647–651` | `compare_couplings` can compare identical effective couplings. Both requested strategies use `SellkeHybrid` when interventions or flows are present, and homogeneous individual simulation can use lazy order-statistic thresholds. Report the actual coupling used and avoid duplicate benchmark rows. |

---

## A4. Low

| ID | Location | Finding and fix |
|---|---|---|
| L1 | `src/noise.jl:578–604` | The median mode uses medians of independent exponential spacings. Their sum is generally not the median of the corresponding order statistic. Call this `:median_spacing` or implement actual order-statistic medians. |
| L2 | `src/gradients.jl:132–153,176–179` | Noncrossing saltation results expose `saltation_y`, whereas crossing results expose `saltation_matrix`. Return a consistent named-tuple schema, including the identity matrix for the noncrossing case. |
| L3 | `src/discrete_methods.jl:206–210` | Subtraction of nearly equal survival probabilities loses very small episode masses. Use `exp(-H[k]) * p_vec[k]`. |
| L4 | `src/deterministic.jl:270–273` | The QMC ensemble silently rounds down the requested number of evaluations. A request for 129 runs with eight shifts yields 128. Require divisibility, distribute the remainder correctly, or document the effective count. |
| L5 | `src/deterministic.jl:295–304` | A normal 1.96 multiplier is used even with very few independent shifts. Provide a Student-\(t\) interval based on independent shift means and document the uncertainty of the empirical VRF. |

---

## A5. Performance / API

| ID | Location | Finding and fix |
|---|---|---|
| P1 | `src/problem.jl:24,111–117,631` | The primary problem constructor still restricts `noise` to `SellkeNoise`, despite the abstract field and broader solve interfaces. Accept `AbstractSellkeNoise` consistently. |
| P2 | `src/oracles.jl:366–383` | Uniformization subtracts individual weights from a floating-point remainder. Roundoff can prevent reaching a very small tolerance before the iteration cap. Use a Poisson survival-function cutoff or a stable centered summation scheme. |
| P3 | `src/oracles.jl:452–464` | Block-exponential sensitivities build a dense \(2n\times2n\) matrix. At 5,000 states the block alone requires approximately 800 MB in Float64, before exponential workspaces. Provide explicit memory estimates and sparse exponential-action methods. |
| P4 | `src/discrete_methods.jl:77–92` | The dense discrete oracle has \(O(N^2)\) states and \(O(N^4)\) storage in the general SIR case. Add a state/memory guard analogous to the CTMC oracle. |
| P5 | `src/rare_events.jl:54–58,125–164` | The DP has \(k\) outer stages, but the nested state/transition loops give cubic work in \(k\) in the general implementation. The extreme-probability fallback can also depend on \(S_0\). Document actual complexity. |
| P6 | `src/gradients.jl:860–874,954–1000` | Randomized cavity subsampling performs a full permutation, and the message-passing RHS repeatedly recomputes products over incoming edges. Use partial sampling and prefix/suffix products for sparse graph scaling. |
| P7 | `Project.toml:10,53–62` | Adding `LinearAlgebra` as a direct dependency is appropriate. Its duplicate declaration under extras and inclusion in the test target are redundant. |
| P8 | `src/Sellke.jl:40–52` | The new modules load successfully, but the growing public research API needs a documented stability classification. Separate validated, restricted, numerical, and experimental interfaces in the documentation. |

### A6. Findings that passed substantive checks

The audit also identified several components worth retaining largely as implemented.

- The ordinary Sellke noise abstraction and split-lane design provide a strong basis for controlled experiments.
- The nonnegative order-statistic DP reproduces the elementary one- and two-crossing identities to floating-point accuracy.
- The CTMC block-exponential construction implements the appropriate Fréchet derivative formula when given a correct derivative generator.
- CTMC absorption and Ball's calculation agreed to approximately \(5.6\times10^{-17}\) in vignette 23.
- Matrix-exponential and uniformization transient PMFs agreed to approximately \(8.0\times10^{-16}\) in that example.
- The discrete binomial endpoint derivative formulas are correctly implemented.
- The single-episode boundary calculation matched numerical differentiation in vignette 30.
- The tested hybrid saltation example matched its numerical derivative.
- The discrete network cavity example satisfied its pathwise identity in all 4,000 tested comparisons.
- The basic waning FLLN example conserved mass to machine precision.

These checks are valuable. They do not exercise the failure modes identified above.

---

# Part B — Comprehensive vignette audit

## B1. Series-wide findings

### B1.1. Four confirmed execution blockers

These should be corrected immediately, independently of the larger algorithmic changes.

| Vignette | Location | Failure | Correct expression |
|---|---|---|---|
| 18 | `vignettes/18_global_sensitivity_and_coupled_counterfactuals.qmd:95` | Unsupported three-positional-argument `transfer_pop` | `transfer_pop(:S => :R, 30; at=8.0)` |
| 18 | `vignettes/18_global_sensitivity_and_coupled_counterfactuals.qmd:146–147` | Nonexistent `.uncensored` field | `retro.residuals.n_events`, `retro.residuals.n_censored` |
| 27 | `vignettes/27_coupling_strategies_and_split_coupling.qmd:73` | Same unsupported transfer API | `transfer_pop(:S => :R, 25; at=6.0)` |
| 29 | `vignettes/29_mass_asymptomatic_testing_and_control.qmd:96–98` | Nonexistent result fields | `cf.mean_alt`, `cf.mean_diff`, `cf.se_diff` |

The authoritative definitions are `src/interventions.jl:249–255`, `src/diagnostics.jl:264–271`, and `src/sensitivity.jl:328` onward.

The corrected expressions allowed the affected sections to execute.

Additionally:

- `vignettes/24_differentiable_sellke_three_derivatives.qmd:21–48`
- `vignettes/26_ecological_resilience_hybrid_abm.qmd:132–162`

contain global-loop assignments that fail in ordinary noninteractive script execution. QuartoNotebookRunner uses REPL-style transformations, so these should be treated as portability issues rather than confirmed Quarto failures. Wrapping the calculations in functions would resolve both.

### B1.2. The series needs a more disciplined vocabulary for exactness

There are at least seven distinct meanings currently compressed into the word *exact*.

| Meaning | Appropriate claim |
|---|---|
| Exact stochastic construction | Generates the specified finite-population probability law |
| Exact count equivalence | Preserves the aggregate process law |
| Exact labelled equivalence | Preserves the specified individual-level law |
| Exact coupling | Preserves a particular joint construction across simulations |
| Exact mathematical identity | A formula holds under stated assumptions |
| Exact limiting equation | The equation characterizes the limit under a specified theorem |
| Numerical solution | Approximates that equation within a numerical error regime |

A closed-form conditional formula can coexist with an approximate Monte Carlo estimate. An exact limiting equation can be solved by an approximate grid scheme. A valid shared-noise coupling can have poor variance reduction.

The notebooks should make these distinctions explicit wherever they first arise.

### B1.3. Important empirical claims contradicted by the executed examples

| Vignette | Claimed demonstration | Observed result |
|---|---|---|
| 06 | Dramatic CRN variance reduction | VRF 1.3 |
| 12 | A straightforward performance advantage | One reported comparison favored JumpProcesses |
| 13 | Bit-for-bit no-op intervention invariance | Maximum time discrepancy approximately \(1.1\times10^{-7}\) |
| 15 | Mean dwells produce a sharper peak | Both peaks 239 |
| 16 | Correlated Gamma lowers HIT below 30.7% | Correlated example gives 31.8% |
| 17 | Deep probabilities requiring billions of simulations for a hit | Approximately \(10^{-5}\)–\(10^{-4}\) |
| 18 | Clean stochastic variance decomposition | Several estimated first-order indices exceed their total indices |
| 20 | Persuasive posterior recovery and evidence comparison | ESS 6.7, interval excluding generating β, log BF 0.069 |
| 26 | Strong ecological CRN variance reduction | Correlation 0.0064, VRF 1.0 |
| 27 | Negative correlation and VRF below one | Correlation 0.094, VRF 1.03 |
| 28 | Matching posterior estimates and mixing crossover | Material disagreement and low ESS |
| 30 | Convincing discrete posterior recovery | ESS 6.8, interval excluding generating β |

An individual confidence or credible interval missing a generating parameter is not itself proof of bias. The problem is that the surrounding prose presents successful recovery or convergence as established.

---

## B2. Detailed audit of all 30 vignettes

The following shorthand identifies the local literature documents used throughout.

| Key | Local document |
|---|---|
| L | `lab/reviews/Sellke_Construction_Literature_Review.md` |
| G | `lab/reviews/Differentiable_Sellke_Agent_Based_Models.md` |
| D | `lab/reviews/Discrete_Sellke_Research_and_Implementation.md` |
| C | `lab/reviews/Sellke_Catalyst_Implementation_Specification.md` |
| S | `lab/reviews/Categorical_Sellke_Semantics.md` |
| O | `lab/reviews/sellke-opus55.md` |

### 01. The SIR Model & Sellke Basics

**File:** `vignettes/01_sir_basics.qmd`

**Content and technical quality**

This remains a good introductory notebook. The execution reproduced the final-size agreement, with 145 secondary infections, 50 remaining susceptibles, and 150 recovered people.

The example is sufficiently small and interpretable for beginners.

**Mathematical and implementation accuracy**

- **Lines 9–17.** Explicitly distinguish an exponential rate \(\gamma\) from the Julia constructor `Exponential(1/γ)`, which takes a scale.
- Make clear that the construction applies to the specified eligible epidemic model. General Catalyst reaction networks need classification.
- **Lines 56–70.** The equality between finite-horizon trajectory size and time-free final size requires that the epidemic has finished by the chosen horizon. The example satisfies that condition, but the assertion should check it.
- The printed `Total infected = 145` excludes the five founders. Introduce the convention \(Z=S_0-S_\infty\) versus total ever infected \(I_0+Z\) here and maintain it throughout the series.

**Prior art**

No References section.

Add Sellke (1983), Ball (1986), and Loman et al. (2023), with Rényi (1953) where ordered thresholds are introduced. See L:604–605,642.

**Curriculum**

Retain as the entry point. Add a short forward link to 23 for readers wanting independent distributional validation.

---

### 02. Structural Classification & Engine Selection

**File:** `vignettes/02_classification_and_engines.qmd`

**Content and technical quality**

This should form the conceptual foundation for every subsequent notebook.

**Accuracy**

- **Lines 11–12.** Automatic selection is an eligibility and dispatch heuristic. The phrase “fastest mathematically valid engine” promises a benchmarking guarantee that the implementation cannot provide.
- **Lines 66–81.** Distinguish count-process equivalence, labelled equivalence, and a specified coupled replay contract.
- Labels do not automatically reconstruct transmission donors. Donor attribution requires appropriate model structure and recording.
- **Line 68 and around 103.** The \(O(1)\) claim applies to threshold storage per exchangeable group. Event queues, active occupants, saving, and heterogeneous thresholds can still require population-dependent memory. See `src/solvers/individual.jl:637–655` and `src/solvers/final_size.jl:316`.

Add a table separating threshold storage, active-event storage, and trajectory output.

**Prior art**

No References section.

Add Kurtz's random-time-change construction, Anderson (2007), Gillespie (1977), Gibson and Bruck (2000), and the implementation specification defining the package's classification terminology. See L:637–645 and C:641–652.

**Curriculum**

Keep second and link every specialized solver back to its equivalence contract.

---

### 03. Non-Exponential Passage Times & `@sellke_network`

**File:** `vignettes/03_non_exponential_dsl.qmd`

**Content**

One of the stronger instructional examples. The equal-mean comparison produced major-outbreak frequencies of 0.470, 0.634 and 0.763 for exponential, Gamma and deterministic periods.

That demonstrates an important substantive consequence of infectious-period dispersion.

**Accuracy**

- **Lines 13,42–49.** The single-exit surrogate rate \(1/E[D]\) is correct. State that matching the mean does not preserve the infectious-period distribution, early branching distribution, generation interval, or transient epidemic law.
- **Lines 85–103.** The example's major-outbreak result is conditional on the chosen model and threshold. Include binomial SEs.
- For branching sojourns, the correct surrogate construction is based on destination probabilities and the overall mean sojourn.
- With additional competing exits, the effective holding time involves \(E[\min(D_1,\ldots,D_k)]\). A simple inverse-mean rule for the original dwell does not generally preserve it.
- Do not extend exact \(R_0\) equivalence statements to competing exits or age-weighted infectivity without calculating actual expected transmission.

**Prior art**

No References section.

Add Sellke, Ball, House (2014), Anderson (2007), and appropriate competing-risk/semi-Markov attribution. L:604–610,638,640,646.

**Curriculum**

Follow this with the clock material from 13.

---

### 04. Initial Conditions, Multi-Type Mixing & Heterogeneity

**File:** `vignettes/04_initial_conditions_and_heterogeneity.qmd`

**Content**

This notebook contains three topics large enough to deserve clearer internal boundaries.

**Accuracy**

- **Line 9.** A fixed deterministic duration synchronizes fresh founders exactly. Gamma-distributed founders remain independently dispersed around their common starting age.
- **Lines 11–19.** The conditional residual formula is appropriate for continuous dwell distributions where the required survival probabilities and inverses exist.
- The phrase “five exact initial-condition policies” omits the numerical approximation used in general age sampling. See `src/distributions.jl:1294–1413`.
- The growing-epidemic age density
  \[
  g_r(a)\propto e^{-ra}\overline F(a)
  \]
  requires the stable exponential-growth and survival assumptions.
- **Around line 53.** The example produced means approximately 148.9, 143.4 and 139.7. Include uncertainty and initial residual-duration summaries to explain the mechanism.
- **Lines 77–99.** Susceptibility and infectivity distributions are modified together. This cannot isolate their separate effects.
- A closed SIR outbreak has no endemic equilibrium. Replace “endemic/final size” with separate language for final size and invasion probability.

**Prior art**

No References section.

Add Ball and Clancy (1993), Reinert (1995), House (2014), Novozhilov (2008), and relevant stable-age/renewal references. See L:606–609,629.

**Curriculum**

Keep initial conditions here. Move most of the correlated-trait discussion into the sequence leading to 16 and 21.

---

### 05. Waning Immunity, Demography & Environmental Shedding

**File:** `vignettes/05_waning_demography_and_shedding.qmd`

**Content**

The title promises more demography than the examples deliver. The demonstrated treatment-capacity model is useful, but there is no comparably developed explicit birth/death example.

**Accuracy**

- **Lines 9–11.** Jump-based SIRS re-entry must be distinguished from continuous susceptibility recovery in 19.
- **Lines 39–51.** The illustrated mechanism is capacity-dependent recovery. It is not a worked saturating-incidence example.
- **Line 60.** For compound environmental lifetime,
  \[
  K_j\sim\operatorname{Poisson}(\rho\iota_j\tau_j),
  \]
  and conditional on \(K_j>0\),
  \[
  L_j\mid K_j\sim\operatorname{Gamma}(K_j,1/\delta).
  \]
  For \(K_j=0\), the lifetime sum is a point mass at zero. A Gamma distribution with shape zero is invalid.
- **Lines 60–82.** The executed comparison gave approximately 11.96 versus 12.54. Add MCSEs or a distributional comparison. The underlying proof and an empirical comparison answer different questions.

**Prior art**

No References section.

Credit the original Sellke and final-size constructions, identify ADR-005 as the package's internal structural argument, and add references for environmental transmission and recurrence. L:604–610,632–633.

**Curriculum**

Place immediately before 19. Move the shedding extension to a separate final-size applications section if space permits.

---

### 06. Philox Coupling, Counterfactuals & Bayesian Inference

**File:** `vignettes/06_coupling_and_inference.qmd`

**Content**

This notebook is overloaded. It introduces semantic randomness, monotonicity, parallel ensembles, inverse final-size intervals and posterior inference.

**Accuracy**

- **Line 9.** “Every stochastic draw” is incorrect at the current revision. For example, `src/sensitivity.jl:652` and `src/discrete_methods.jl:252` use Xoshiro for particular methods.
- A semantic random-number key does not guarantee strong correlation for arbitrary different models and engines.
- **Lines 13–48.** The monotonicity argument is valid for the specified closed SIR final-size construction with fixed compatible primitives. It does not generalize to arbitrary interventions or epidemic summaries.
- The executed VRF was 1.3. Describe this as a modest measured gain.
- **Lines 50–65.** The threading demonstration compares terminal outputs. A bitwise trajectory assertion requires event times and states as well.
- **Lines 69–74.** The inverse interval and integrated conditional likelihood are the strongest material here. The evidence estimator is unbiased under independent correctly generated tapes. The finite collection of importance-weighted posterior proposals gives a Monte Carlo approximation to the posterior. Self-normalized posterior expectations generally have finite-sample bias.

**Prior art**

The references at 111–114 are relevant and consistent with L:604,617,626,639.

Add Salmon et al. (2011) for counter-based Philox randomness, classical common-random-number literature, and Rao–Blackwell/importance-sampling attribution.

[Cook et al. (2008)](https://pubmed.ncbi.nlm.nih.gov/18302995/) is particularly appropriate for retrospective intervention comparisons.

**Curriculum**

Split into a coupling introduction and a final-size inference chapter. The latter should lead directly into 17.

---

### 07. Transmission Trees, Phylogenies & Diagnostics

**File:** `vignettes/07_transmission_trees_and_diagnostics.qmd`

**Content**

Strong coverage of useful capabilities, although attribution and statistical interpretation need expansion.

**Accuracy**

- **Lines 9,46–51.** Fenwick sampling gives logarithmic donor selection for applicable well-mixed pools. The network solver can search eligible neighbors directly. See `src/solvers/network.jl:602–649`.
- A transmission tree, a dated transmission-derived Newick representation, and an inferred pathogen genealogy represent different objects.
- The binary-tree statement should discuss simultaneous transmissions, multiple introductions, censoring, and any artificial root treatment. See `src/tree.jl:230–235,295–304`.
- **Lines 62–66.** The compensated event count has mean zero under the appropriate correctly specified predictable intensity and integrability conditions. The observed residuals include censoring. A Kaplan–Meier plot alone does not establish independent exponential residuals under general endogenous feedback.
- **Lines 86–92.** The jump likelihood formula is correct for the supported complete autonomous Markov trajectories. State the limitations enforced at `src/diagnostics.jl:81–114,275–299`.

**Prior art**

No References section.

Add Fenwick (1994), Kaplan and Meier (1958), counting-process/martingale diagnostics, time-rescaling theory, and transmission-tree/phylogenetic methodology.

**Curriculum**

Keep the transmission material together with network methods. The likelihood and residual material should introduce the inference track.

---

### 08. Continuous Hazards, Interventions, Renewal & PDMPs

**File:** `vignettes/08_continuous_hazards_and_pdmp.qmd`

**Content**

An effective broad survey, though the five inversion backends require a clearer decision table.

**Accuracy**

- **Lines 12–24.** Numerical root finding, numerical quadrature, and ODE integration introduce numerical tolerances. Thinning requires valid dominating intensities.
- **Lines 57–60.** The output announces equality among three inversion methods. The printed diagnostic should explicitly check every compared event vector, including event counts and identities.
- The observed maximum discrepancy was approximately \(1.9\times10^{-9}\). This supports numerical agreement within tolerance.
- CHV and thinning use different event representations and can consume additional randomness. Equality in distribution does not imply identical candidate-event histories.
- **Lines 114–124.** With the stated infectivity profile and a deterministic duration of 20 days, the expected total intrinsic transmission is
  \[
  R_{0,k}F_{\Gamma(3,1.5)}(20),
  \]
  because the kernel is truncated at recovery.
- The final reported infection count at day 25 should be labelled cumulative infections by day 25 unless extinction is demonstrated.

**Prior art**

No References section.

Add the original PDMP construction of Davis, CHV methodology, Lewis–Shedler/Ogata thinning, Anderson (2007), and Kermack–McKendrick renewal theory. L:638,640,646–647.

**Curriculum**

Place just before the hybrid and ecological applications.

---

### 09. Structured Populations — Networks, Households & Space

**File:** `vignettes/09_networks_and_households.qmd`

**Content**

The breadth is useful. Explicitly distinguish graph edges, frequency-dependent household contacts, global contact, and spatial kernels.

**Accuracy**

- **Line 9.** Complexity claims should include candidate-event heap maintenance, neighbor updates, and any global interaction mechanism. See `src/solvers/network.jl:898–910`.
- **Lines 25–27.** Remind readers that the second Weibull constructor argument is scale, so its mean is \(\lambda\Gamma(1+1/k)\).
- **Lines 48–50.** Tree case counts include founders. The example's 364 new infections and 367 cases are mutually consistent because there are three initial infections.
- Add an example validating a small graph against `build_network_sir_ctmc_oracle`.

**Prior art**

References 109–113 are substantively appropriate.

- Line 111 should give **Liam Critcher**, initial **L.**, rather than C. The paper is *Journal of Mathematical Biology* 92, article 77. [Ball and Critcher (2026)](https://link.springer.com/article/10.1007/s00285-026-02359-5).
- The near-critical graph reference is supported by [Janson et al. (2017)](https://pubmed.ncbi.nlm.nih.gov/27475950/).
- The spatial reference matches [Benincà et al. (2020)](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008009).
- Add Watts and Strogatz (1998) for the generated small-world graph.

Local cross-checks: L:611,615,626,628 and O:990.

**Curriculum**

Follow with 21 and subsequently 25.

---

### 10. Experimental Research Modules

**File:** `vignettes/10_experimental_extensions.qmd`

**Content**

This is the weakest curricular placement in the existing series.

The experimental low-rank construction overlaps directly with 21, while Dynamic Survival Analysis belongs in the inference curriculum. Their common namespace is an implementation detail, not a pedagogical reason to teach them together.

**Accuracy**

- **Lines 11–42.** Distinguish the experimental geometric-clock implementation from the newer competing-channel implementation. Provide a comparison of permitted contact matrices, output semantics, computational cost and validation.
- **Lines 47–64.** The normalized DSA equations use \(\rho=I_0/S_0\), but the example sets `I0=round(ρ_true*N_big)`. The resulting ratio is \(40/1960\approx0.020408\), not 0.02.
- Use `I0 = round(Int, ρ_true*N_big/(1+ρ_true))` and derive the actual ratio after integer rounding.
- The adjustment `β_sir = β_true*N_big/S0` is consistent with the two normalization conventions.
- Explain the conditional infection-time sampling assumptions, right truncation, numerical grid error, and why a deterministic survival approximation differs from a finite stochastic epidemic likelihood.

**Prior art**

Lines 94–96 are appropriate. The DSA article is correctly identified by [Di Lauro et al. (2022)](https://pubmed.ncbi.nlm.nih.gov/35642427/).

Add the foundational survival-analysis and low-rank interaction references relevant to the actual algorithms. See L:606,609,623 and G:171–209.

**Curriculum**

**Retire the standalone vignette.** Move its low-rank content to 21 and promote DSA to a dedicated inference notebook.

---

### 11. Discrete-Time Sellke Simulation

**File:** `vignettes/11_discrete_time_sellke.qmd`

**Content**

A strong topic that should immediately precede the introductory section of 30.

**Accuracy**

- **Lines 8–17.** The threshold transformation and Reed–Frost escape probability are correct under synchronous beginning-of-step semantics.
- Specify the indexing convention for transitions from \(t_k\) to \(t_{k+1}\), including the first step in which a newly infected individual can transmit.
- **Lines 34–46.** Equality in the Reed–Frost example depends on the one-step duration, matching threshold construction, and a horizon extending beyond extinction.
- **Lines 51–67.** The observed means converge from 173.08 at \(\Delta t=2\) to 161.44 at 0.05, compared with 161.01 continuously. This is useful evidence. Add paired differences and paired SEs using the common tape.
- A general pathwise convergence statement needs appropriate regularity, an appropriate path topology, and care at jump times.
- **Lines 76–90.** The `DiscreteNonParametric` example emits a warning that its Markovian surrogate uses fallback rate 1. The mean dwell is 4.55. Specify `mean_rate=1/4.55` or explain the distinction.
- **Line 156.** A first-order weak finite-horizon approximation requires regularity and boundedness conditions. Avoid extending that rate automatically to extinction times and ultimate final sizes.

**Prior art**

- Lines 161–164 align with D:294,297,299,314.
- The authorship at line 165 is incorrect. The first author is **Sandra Montes-Olivas**. The complete author list is Montes-Olivas, Abbott, Funk, Gravenor and Frost. [Preprint record](https://www.medrxiv.org/content/10.64898/2026.11.10.26367756v1).
- Add direct Reed–Frost historical attribution.

The local literature review at D:302 contains the same first-author error and also needs correction.

**Curriculum**

Build a dedicated discrete sequence from 11 and the relevant sections of 30.

---

### 12. Problem Converters & Ecosystem Interoperability

**File:** `vignettes/12_problem_converters.qmd`

**Content**

The conversion report is one of the package's most useful features. Promote this vignette earlier.

**Accuracy**

- **Lines 14–24.** Distinguish exact stochastic conversion, augmented-state exact conversion, approximate continuous limits and unsupported conversions.
- The Erlang expansion is exact for the stated distributional and initialization conditions. The observable mapping back to the original state must be specified.
- **Lines 109–147.** One executed timing comparison produced approximately 0.112 ms for JumpProcesses and 0.176 ms for the final-size calculation. Avoid unconditional performance claims and compare equivalent outputs after warm-up.
- Ensure terminal comparisons do not accidentally benchmark different data-saving burdens.
- **Lines 156–161 and 210–215.** Broad exception handlers can swallow the demonstration's own failure if an expected exception is not thrown. Check exception type explicitly.
- **Around line 283.** Distinguish interface availability, successful conversion, and numerical equivalence.

The existing material about explicitly opting into counts-only conversion is valuable and should remain.

**Prior art**

No References section.

Add Catalyst, SciML/JumpProcesses, Gillespie, Kurtz, linear-chain/Erlang approximation literature, and PDMP references. L:637–650.

**Curriculum**

Place directly before 22, or introduce basic conversion earlier and retain an advanced limits subsection adjacent to 22.

---

### 13. Competing Clocks & Stochastic Nisbet–Gurney Models

**File:** `vignettes/13_stochastic_ng_and_clocks.qmd`

**Content**

This combines a useful methodological treatment of stochastic clocks with several specialist ecological examples.

**Accuracy**

- **Lines 67–73.** The conditional quantile-carry equation is appropriate for survival distributions with valid conditional quantiles.
- “Bit-for-bit invariance” is contradicted by the executed maximum time discrepancy of approximately \(1.1\times10^{-7}\).
- Strict pathwise shortening requires an appropriate conditional stochastic ordering of the remaining duration distributions. Unconditional stochastic ordering alone is insufficient.
- **Lines 106–134.** The likelihood supports generic numerical types under explicit restrictions. The demonstrated numerical finite difference does not independently demonstrate automatic differentiation.
- Include an actual `ForwardDiff` comparison and finite-difference convergence check.
- The path likelihood excludes several model features, including custom thresholds, heterogeneous traits and scheduled hybrid interventions. See `src/diagnostics.jl:1131–1155`.
- The ecological examples should spell out delay, mortality, and resource assumptions, especially where they alter the historical models.

**Prior art**

No References section despite several named constructions.

Add primary references for Nisbet–Gurney models, Nicholson's blowflies, physiological-time delays, competing risks, conditional residual sampling, and non-Markovian likelihoods. L:638,640,646 and G:125–165,231–250.

**Curriculum**

Move the clock and inference sections next to 03. Consolidate the ecological material with 26.

---

### 14. High-Level DSL, Interventions, Stratification & Observations

**File:** `vignettes/14_dsl_interventions_stratification_observations.qmd`

**Content**

This is an essential user-facing chapter buried too late in the current sequence.

**Accuracy**

- **Lines 72–81.** The feedback transmission multiplier \(1-c\) becomes negative if \(c>1\). The executed example reached 0.802, but the flow does not mathematically impose the required upper bound. Use a bounded response function or establish the invariant range.
- **Lines 89–109.** The Damselfly resource dynamics differ from those in 13. Vignette 13 uses a constant input term, while 14 uses logistic resource growth. Present them as related variants.
- The demonstrated calendar and CHV runs ended at different larval counts, 5 and 4. Explain their coupling semantics.
- **Lines 128–163.** Susceptible depletion in the presence of vaccination transfers cannot be interpreted directly as natural infection incidence. Imports also complicate total-case accounting.
- **Lines 214–246.** The observation likelihood conditions on a latent trajectory. It is not the outbreak likelihood marginalized over stochastic epidemic trajectories.

**Prior art**

No References section.

Add Loman et al. for Catalyst, Libkind et al. for compositional stratification, attribution for the intervention framework, and references for the observation models. L:642,648 and S:448–461.

**Curriculum**

Promote DSL and intervention fundamentals into the opening track. Keep observation models as the bridge into inference.

---

### 15. Deterministic & Quasi-Monte Carlo Sellke Trajectories

**File:** `vignettes/15_deterministic_and_qmc_sellke.qmd`

**Content**

Potentially excellent material, but the current empirical and mathematical presentation requires substantial revision.

**Accuracy**

- **Lines 8–13.** Replacing independent random inputs with deterministic sequences produces a deterministic approximation. Reproducibility does not establish unbiasedness or convergence for arbitrary accepted problems.
- The Rényi identity is correct:
  \[
  Q_{(k)}=\sum_{j=1}^k \frac{E_j}{S_0-j+1}.
  \]
  Setting \(E_j=1\) gives the expected threshold order statistics.
- The implied spacing is an expected increment in cumulative infection pressure. It is not generally the expected calendar inter-infection time because the pressure trajectory is itself stochastic.
- The median mode uses median spacings, as discussed in L1.
- **Lines 38–48.** The 256-point deterministic Gamma sequence generated mean 4.953 and variance 11.845, compared with theoretical 5 and 12.5. It approximates the distribution.
- **Lines 67–83.** The example fails to demonstrate the advertised change in wave shape because of H2.
- **Lines 86–105.** An \(O(1/N)\) discrepancy for the threshold empirical distribution does not establish a universal \(O(1/N)\) epidemic trajectory error. Regularity and stability of the epidemic mapping matter.
- **Lines 141–165.** The executed QMC estimate was 145.7 ± 1.29, compared with ordinary MC 148.6 ± 1.44. This is unsuitable as validation before C2 is corrected.

**Prior art**

References 169–174 are appropriate, including [Rényi (1953)](https://doi.org/10.1007/BF02127580) and [Cranley and Patterson (1976)](https://doi.org/10.1137/0713071).

Add:

- Halton's original sequence reference.
- van der Corput's sequence attribution.
- Modern randomized QMC error analysis.
- [Reinert's 1995 DOI](https://doi.org/10.1214/aoap/1177004606) at line 172.

L:604–607,649 supports the epidemic and limiting-equation material, but does not establish the proposed deterministic approximation for arbitrary models.

**Curriculum**

Separate deterministic approximations and randomized QMC into two sections with independent validation requirements. Mark the latter experimental until corrected.

---

### 16. Laplace-Transform Frailty & Renewal Calculus

**File:** `vignettes/16_laplace_transform_frailty_and_renewal.qmd`

**Content**

This is among the most mathematically ambitious notebooks. Its individual components warrant at least two chapters.

**Accuracy**

- **Lines 8–17.** The frailty survival identity and exponentially tilted hazard relationship are correct:
  \[
  L_A(H)=E[e^{-AH}],\quad
  h_{\mathrm{eff}}=-\frac{L_A'}{L_A},\quad
  h_{\mathrm{eff}}'=-\operatorname{Var}_H(A).
  \]
- The identity supports a nonincreasing effective hazard under static nonnegative frailty. A decreasing empirical hazard alone does not establish complete monotonicity.
- **Lines 24–54.** The homogeneous HIT and Gamma frailty HIT are correct under the stated homogeneous infectivity assumptions:
  \[
  \mathrm{HIT}=1-R_0^{-k/(k+1)}.
  \]
  For \(k=0.5\), \(R_0=3\), the value is 30.7%.
- The claim that the correlated example lowers HIT still further is contradicted by the reported 31.8%. The comparison also changes the frailty shape parameter.
- Correct the inverse-Gaussian implementation before presenting a general formula. See H3.
- **Degree PGF section.** The identities \(L_D(H)=G_0(e^{-H})\) and \(G_1(x)=G'_0(x)/E[D]\) are correct. An annealed degree-frailty calculation does not automatically solve the full configuration-model epidemic. Edge-based transmission requires the appropriate excess-degree and transmissibility equations.
- **Lines 81–92.** Separate latent Gaussian copula correlation, linear trait mixing weight, Pearson correlation, and the cross-moment \(E[AB]\). See M9.
- **Around line 106.** Rename the diagnostic as a consistency diagnostic. It is not a numerical Bernstein theorem test.
- **Lines 133–149.** The peaked infectivity kernel changes total infectiousness. For the specified Gamma(4,1.25) period, \(\beta=0.5\), and
  \[
  K(a)=2(a/5)e^{1-a/5},
  \]
  the corresponding reproduction parameter is approximately
  \[
  0.5\int_0^\infty K(a)\overline F_D(a)\,da
  =3.571,
  \]
  rather than 2.5. Normalize the kernel before attributing differences to its temporal profile.
- **Lines 167–168.** Retain the identifiability warning. Narrow the general exact-limit statement to the theorem's actual assumptions.

**Prior art**

- The references at 172–180 substantially cover the topic.
- Add the omitted author entry for line 167. The cited preprint is by **Ibrahim Mohammed, Chris Robertson and M. Gabriela M. Gomes**. [arXiv:2510.22791](https://arxiv.org/abs/2510.22791).
- [Novozhilov (2008)](https://pubmed.ncbi.nlm.nih.gov/18722386/), [Streftaris and Gibson (2012)](https://pubmed.ncbi.nlm.nih.gov/22522236/), and [Miller (2011)](https://pubmed.ncbi.nlm.nih.gov/20309549/) support the relevant cited constructions.
- The author list for [Izyumtseva et al. (2026)](https://arxiv.org/abs/2608.22122) is consistent with the record.
- Add direct Bernstein–Widder, frailty, configuration-model PGF and Euler–Lotka attribution.

Local cross-checks: L:609,612,616,328–330,627,629.

**Curriculum**

Split into susceptibility transforms and identifiability, followed by renewal, branching and correlated-trait calculations.

---

### 17. Rao–Blackwellized Rare-Event Importance Sampling

**File:** `vignettes/17_rare_event_rao_blackwell_importance_sampling.qmd`

**Content**

The conditional order-statistic calculation is a valuable research contribution to the package. It should be presented more carefully than the current enthusiastic prose.

**Accuracy**

- **Lines 10–17.** The conditional crossing probability is correct for closed, monotone final-size problems with independently generated compatible durations and thresholds.
- The log-space nonnegative DP directly addresses alternating-sign cancellation. The elementary validation is convincing.
- The joint tilt formula needs a derivation or a narrower motivating claim. An asymptotic or target-mean tilt is not automatically the finite-\(k\) variance-optimal importance distribution.
- `src/rare_events.jl:199–245` implements exponential-family tilting for Gamma and exponential distributions, a log-location shift for LogNormal, and a scale shift for Weibull.
- The latter two are not general Esscher tilts of the original dwell variable. A positive Esscher tilt of a lognormal is unavailable.
- **Lines 69–95.** The advertised rare-event regime is wrong.

| Distribution | Executed exceedance probability | Expected naive runs per hit |
|---|---:|---:|
| Dirac | \(1.06\times10^{-5}\) | ~94,340 |
| Gamma(4) | \(2.34\times10^{-5}\) | ~42,735 |
| Gamma(3) | \(2.94\times10^{-5}\) | ~34,014 |
| Weibull | \(2.45\times10^{-5}\) | ~40,816 |
| Lognormal | \(2.63\times10^{-5}\) | ~38,023 |
| Exponential | \(1.14\times10^{-4}\) | ~8,772 |

The sentence claiming at least \(10^9\) simulations for a single hit is contradicted by every listed example.

The separate elementary order-statistic example with probability \(2.33\times10^{-21}\) is legitimate evidence of the numerical DP's ability to handle a very small conditional probability. It is a different demonstration.

- **Lines 101–117.** Integrating a prior tail above a random critical β gives a prior-predictive exceedance probability. It is posterior-predictive only when the supplied parameter distribution is already a posterior.
- **Line 125.** Correct the complexity and arbitrary-Esscher claims. See P5.

**Prior art**

Lines 130–134 are valid epidemic final-size references. L:604–610,627.

Add explicit references for Rao–Blackwellization, exponential tilting, rare-event simulation, importance-sampling uncertainty, and order-statistic boundary-crossing algorithms.

Published epidemic final-size calculations should be credited separately from any new implementation of conditional nonnegative dynamic programming.

**Curriculum**

Pair with the inverse-interval inference section from 06 and follow the exact finite-size oracle in 23.

---

### 18. Global Sensitivity & Coupled Counterfactuals

**File:** `vignettes/18_global_sensitivity_and_coupled_counterfactuals.qmd`

**Content**

The notebook currently combines three substantial topics: lane splitting, Sobol analysis and historical counterfactual simulation.

**Accuracy**

- **Lines 14–16.** The aggregate decomposition
  \[
  \operatorname{Var}(Y)=
  \operatorname{Var}_\theta E[Y\mid\theta]
  +E_\theta\operatorname{Var}(Y\mid\theta)
  \]
  is correct. First-order lane contributions need not sum to the total stochastic contribution because of interactions.
- **Lines 55–80.** The `N_base=128` example produced:

| Factor | First-order | Total |
|---|---:|---:|
| β | 0.5640 | 0.5977 |
| γ | 0.2966 | 0.3360 |
| Threshold | 0.1519 | 0.1239 |
| Dwell | 0.1740 | 0.1375 |

The last two violate the theoretical \(S_i\leq S_{T_i}\) ordering at the point-estimate level. Sampling error can produce this. It should be discussed and the individual bootstrap intervals printed.

- **Line 95.** Confirmed API failure.
- **Lines 104–107.** The summary subtracts 30 whenever the trajectory reaches day 8. This subtracts 30 from both arms. A population pulse can also transfer fewer than 30 eligible individuals.

For closed SIR with vaccination,

\[
C_{\mathrm{natural}}(T)
=S_0-S(T)-V(T),
\]

where \(V(T)\) is the actual cumulative transfer count. Recording infection events or a dedicated infection counter is safer.

- **Line 111.** Sharing an independent pulse lane does not by itself prove the asserted identity preservation for every underlying pool representation.
- **Lines 139–147.** Correct the residual count fields.
- **Line 156.** Expand the distinction between prospective pairing, conditional restart and posterior historical counterfactuals. See H16.

**Prior art**

Most references at 161–168 correspond to L:604,617–618,626,639 and G:742–744.

**Line 167 requires correction.** I could not verify the stated 2025 *Mathematical Modelling of Natural Phenomena* paper under the cited author list and title.

A directly relevant verifiable source is [Kouye, Mazo, Prieur and Vergu, arXiv:2202.07277](https://arxiv.org/abs/2202.07277). The existing reference omits Gildas Mazo.

Add Sobol’, Jansen and Janon et al. for the estimators actually implemented.

**Curriculum**

Retain the sensitivity decomposition as a standalone advanced chapter. Move prospective and retrospective intervention inference into the coupling chapter.

---

### 19. Continuous Waning Immunity & Reinfection

**File:** `vignettes/19_continuous_waning_immunity.qmd`

**Content**

A useful specialized application that should follow 05.

**Accuracy**

- **Lines 8–14.** The personal cumulative reinfection-hazard construction is appropriate when the susceptibility trajectory is nonnegative, predictable, and properly reset after recovery.
- The displayed inequality should define a first-crossing stopping time. It does not hold throughout the recovered interval.
- **Lines 20–38.** Emphasize the currently required specialized solver. Ordinary `solve(prob)` does not preserve these semantics. See H9.
- **Lines 45–85.** The equilibrium threshold based on limiting susceptibility is appropriate for the homogeneous regenerative setting. The implementation uses numerical integration and root finding, with the cutoff issue described in H10.
- The numerical comparison is encouraging:

| Quantity | Observed |
|---|---:|
| Equilibrium prediction | 17.15% |
| FLLN at day 350 | 16.99% |
| Late-time stochastic mean | 17.23% |

However, the stochastic number is a time average from one trajectory. It cannot demonstrate convergence, provide an independent confidence interval, or resolve finite-population extinction.

- **Lines 99–103.** The third scenario introduces multiple mechanisms simultaneously. Separate stochastic waning, boosting and infection-age modulation into an experimental design that varies one mechanism at a time.
- The deterministic equilibrium and fixed simple FLLN should not be applied automatically to infection-count-dependent boosting and random host-specific speeds.

**Prior art**

The core citations at 120–123 align with L:627,632–633.

- [Forien et al. (2025)](https://doi.org/10.1214/25-AAP2170) is correctly identified.
- [Forien and Pardoux (2026)](https://arxiv.org/abs/2606.11845) is a real preprint concerning unbounded infectivity.

Clarify which results are direct specializations of published theorems and which are package-specific numerical extensions.

**Curriculum**

Place immediately after jump-based SIRS. The two notebooks naturally illustrate the difference between returning to susceptibility and recovering susceptibility continuously.

---

### 20. Non-Centered Bayesian Inference

**File:** `vignettes/20_noncentered_sellke_inference.qmd`

**Content**

This is an important research notebook that should be temporarily labelled experimental.

**Accuracy**

- **Lines 14–15.** Elliptical slice sampling is tuning-free for the Gaussian block under its assumptions. The full algorithm also contains parameter proposals with tuning and adaptation.
- The Gaussian-CDF transformation is mathematically sound for independent coordinates. The implementation violates the required independence and coverage conditions. See C1.
- The map from Gaussian tape to observed epidemic counts remains discontinuous and piecewise constant. Elliptical slice sampling does not require it to be smooth.
- **Lines 53–66.** The executed result was:

| Quantity | Result |
|---|---:|
| Generating β | 0.42 |
| Posterior mean | 0.6908 |
| Printed 95% interval | [0.5427, 0.8460] |
| ESS | 6.7 |

This example does not establish parameter recovery.

- **Lines 76–98.** The 64-particle comparison gave log Bayes factor 0.069, corresponding to a Bayes factor near 1.07. This gives little practical discrimination even before accounting for Monte Carlo uncertainty.
- The phrase “unbiased log marginal evidence” is mathematically incorrect. Even under conditions giving an unbiased estimator \(\widehat Z\) of \(Z\),
  \[
  E[\log\widehat Z]\leq\log Z.
  \]
  Adaptive tempering also requires its own justification for evidence-estimator properties.

**Prior art**

- Lines 102–104 are supported by the [Neal and Roberts publication record](https://research.lancaster-university.uk/en/publications/a-case-study-in-non-centering-for-data-augmentation-stochastic-ep/), [Xiang and Neal (2014)](https://doi.org/10.1016/j.csda.2014.07.002), and [Murray, Adams and MacKay (2010)](https://proceedings.mlr.press/v9/murray10a).
- Line 96 mentions the 2016 work without a corresponding full reference. Add it.
- Line 105 omits the authors of the Malawi application. See the corrections in B3.
- Add foundational SMC sampler, adaptive tempering and marginal-likelihood references.

**Curriculum**

Teach immediately before 28, after observation models and exact small-population likelihoods.

**Publication gate:** C1 and H1 must be fixed before using this notebook to demonstrate inference correctness.

---

### 21. Low-Rank Mixing, Correlated Traits & EPN

**File:** `vignettes/21_lowrank_correlated_traits_and_epn.qmd`

**Content**

This is the appropriate home for the experimental low-rank material from 10.

**Accuracy**

- **Lines 8–12.** A nonnegative factorized contact matrix permits the competing-channel construction. State the assumptions concerning static weights, fixed exits and the number of relevant episodes.
- Distinguish simulated finite low-rank populations from graphon limits.
- **Lines 52–75.** The Gaussian copula parameter controls latent normal correlation. `GammaLinearTraits.corr` is a mixing weight. See M9.
- The numerical comparison uses different attack-rate denominators.

`final_size_correlated_traits` reports

\[
Z/S_0
\]

at `src/lowrank_epn.jl:531`, while `laplace_final_size` gives the susceptible decline as a fraction of the total population.

At \(s_0=0.99\), the displayed Laplace value of 56.91% should be divided by 0.99 before comparison with the simulated susceptible attack ratio, giving approximately 57.48%.

- Twenty-five replicates are insufficient for a persuasive large-population convergence test without SEs and multiple population sizes.
- **Lines 82–102.** The EPN construction correctly motivates outgoing-edge dependence through shared infectious periods. Distinguish exact reachability conditional on a sampled graph from Monte Carlo estimation over graphs.
- The ensemble major-outbreak conditional mean requires H12.

**Prior art**

The Kenah–Robins and Kenah–Miller references at 116–118 are appropriate. See [Kenah and Robins (2007)](https://pubmed.ncbi.nlm.nih.gov/17950362/) and [Kenah and Miller (2011)](https://pubmed.ncbi.nlm.nih.gov/21437002/).

- Correct Critcher's initial at line 121.
- Line 122 gives an incorrect title for arXiv:2502.04225. The actual paper is [Pang, Pardoux and Velleret, *Stochastic heterogeneous SIR model with infection-age dependent infectivity on large random graphs*](https://arxiv.org/abs/2502.04225).

Local cross-checks: L:606,609,612–614,628,327 and G:171–209.

**Curriculum**

Place after 09. Move the correlated-traits comparison alongside the Laplace chapter if splitting the notebook.

---

### 22. Volterra FLLN & FCLT Limits

**File:** `vignettes/22_volterra_flln_fclt_limits.qmd`

**Content**

This should be a flagship advanced chapter once the converter limitations are addressed.

**Accuracy**

- **Lines 8–13.** The FCLT normalization is incorrect or at least dimensionally ambiguous.

If \(U^N\) denotes counts and \(u\) denotes limiting fractions, the correct expression is

\[
\widehat U^N(t)=
\frac{U^N(t)-Nu(t)}{\sqrt N}
=\sqrt N\left(\frac{U^N(t)}N-u(t)\right).
\]

If the displayed deterministic trajectory is already in counts, label it explicitly as \(Nu(t)\).

- The general survival-indicator covariance is
  \[
  \operatorname{Cov}
  (1_{\{\tau>t\}},1_{\{\tau>s\}})
  =
  \overline F(\max(s,t))-\overline F(t)\overline F(s).
  \]
  The notebook's displayed expression assumes \(t\ge s\).
- Deterministic dwells eliminate conditional dwell-time variability. Infection-process randomness remains.
- Exponential durations recover Markovian fluctuation equations under the appropriate state and hazard assumptions.
- The numerical Volterra solver avoids an Erlang representation, but it still has time-grid and quadrature errors.
- **Lines 78–110.** The example compares final-time standard deviations. It does not validate the time-dependent covariance structure or simultaneous trajectory coverage.

The executed outputs were encouraging for the simple examples:

| Duration | Predicted final-S SD | MC SD |
|---|---:|---:|
| Dirac | 16.3 | 15.1 |
| Exponential | 20.3 | 21.4 |

The difference does not establish correctness for age-dependent infectivity or branching. See H13–H15.

- **Line 110.** Conditioning a small-founder epidemic on survival does not automatically recover the same deterministic-time FCLT. Random establishment delays and branching-process time shifts can remain important.

**Prior art**

Two incorrect DOIs require immediate correction.

- **Line 118.** Pang and Pardoux (2022), *Annals of Applied Probability* 32(3), 1615–1665. Correct DOI [10.1214/21-AAP1717](https://doi.org/10.1214/21-AAP1717).
- **Line 119.** Forien, Pang and Pardoux (2022), *Probability, Uncertainty and Quantitative Risk* 7(4), 333–364. Correct DOI [10.3934/puqr.2022019](https://www.aimsciences.org/article/doi/10.3934/puqr.2022019).
- Add the missing Reinert DOI at line 117.
- The Steele and Warne citation at 122 is supported by the [publication record](https://pubmed.ncbi.nlm.nih.gov/42647580/).

The FLLN and FCLT claims should identify the precise theorem used for each model family. L:607,632–633,638,640,649–650.

**Curriculum**

Place after 12 and the renewal calculus section of 16. Eventually split fluid limits from fluctuation limits.

---

### 23. Exact CTMC & Gradient Oracles

**File:** `vignettes/23_exact_ctmc_and_gradient_oracles.qmd`

**Content**

**The strongest validation-oriented notebook in the new series.** Promote it substantially.

It provides a meaningful independent comparison among several computational strategies.

**Accuracy**

- **Lines 8–13.** The finite-state generator, transient matrix exponential, uniformization and absorption formulas are appropriate for the eligible finite Markov models.
- Clarify that the general derivative generator is constructed by numerical differences. The block-exponential operation is analytic given that derivative.
- **Lines 55–65.** Add the zero-rate derivative counterexample from H18 after fixing it.
- **Lines 80–103.** The TV calculation compares the marginal distribution of \(C(6)\), not the entire transient distribution of \((S,I,R)\). Label it accordingly.
- The Ball comparison for supported analytic transforms is excellent. Add nonnegative-probability and normalization checks before rounding.
- Demonstrate the difference between numerical precision and a closed-form transform.

**Prior art**

References 148–152 align well with L:604–605,608,610,627.

Important additions:

- Uniformization/Jensen's method.
- Finite-state CTMC absorption.
- Matrix-function Fréchet derivatives and block exponentials.
- Explicit separation of Ball's published construction from the package's numerical implementation.

[Ball (1986)](https://doi.org/10.2307/1427301) and [House, Ross and Sirl (2013)](https://doi.org/10.1098/rspa.2012.0436) are appropriate primary final-size references.

**Curriculum**

Introduce a shortened version soon after 01–02. Retain gradient-oracle details immediately before 24.

---

### 24. Differentiable Sellke — Three Derivatives

**File:** `vignettes/24_differentiable_sellke_three_derivatives.qmd`

**Content**

The negative result for naive differentiation through discrete event outcomes is pedagogically excellent.

**Accuracy**

- **Lines 8–15.** The local implicit derivative
  \[
  \frac{dT}{d\theta}
  =-\frac{\partial_\theta H}{\partial_tH}
  \]
  requires a transverse crossing, fixed threshold, and a locally valid event history.
- `local_event_sensitivities` currently estimates this derivative numerically rather than implementing full analytic event-time differentiation.
- The cited internal taxonomy at **G:86–98** distinguishes:
  1. Local path sensitivity.
  2. Statistical expectation sensitivity.
  3. Approximation sensitivity.

  The vignette replaces the third category with a benchmark oracle. An oracle is a way to validate a derivative, not a separate definition of sensitivity.

- **Lines 21–48.** The execution used 12 tapes. The first event can be recovery, correctly producing zero sensitivity with respect to β in the demonstrated case. Explain this directly, and align sample counts in the prose.
- **Lines 76–112.** The table's “Bias” column is a single estimated error, not an estimate of repeated-sampling bias.

The executed values were:

| Estimator | Gradient | SE |
|---|---:|---:|
| CTMC reference | 6.3254 | — |
| Score | 6.3580 | 0.2062 |
| Sellke FD | 5.9667 | 0.4121 |
| Split FD | 5.8833 | 0.4818 |
| Independent FD | 13.0000 | 3.5687 |
| Auxiliary path | 6.4484 | 0.1396 |

This is a useful comparison of precision. It does not establish unbiasedness.

- The blanket unbiasedness statements at lines 11–14 and 112 require H19–H20.
- Central FD generally has \(O(h^2)\) bias under the required differentiability assumptions. The variance scaling depends on the coupling and observable.
- **Around line 141.** The non-Markovian comparison involves agreement between two estimators, without independent ground truth.

**Prior art**

Lines 145–153 substantially match G:738–747.

The cited preprints have the corresponding titles and authors:

- [Lee, Yu and Yang (2018)](https://arxiv.org/abs/1806.00176)
- [Arya et al. (2022)](https://arxiv.org/abs/2210.08572)
- [Quera-Bofarull et al. (2025)](https://arxiv.org/abs/2509.03303)
- [Gao, Li and An (2026)](https://arxiv.org/abs/2602.12102)

Complete Kong et al. (2024) with *Proceedings of the IEEE* 112(6), 585–608. [Author publication record](https://www.cmu.edu/me/robomechanicslab/publications.html).

**Curriculum**

Use the actual three-derivative taxonomy, introducing the simple analytic negative control in G:95–101. Follow with 25.

---

### 25. Exact Cavity & Network Message Passing

**File:** `vignettes/25_exact_cavity_and_message_passing.qmd`

**Content**

The distinction between individual conditional marginalization and deterministic network message passing is especially valuable.

**Accuracy**

- **Lines 8–19.** The cavity identity
  \[
  \{T_i\le T\}=\{Q_i\le H_i^{(-i)}(T)\}
  \]
  is valid for an initially susceptible individual with an independent threshold and suitable preinfection noninterference.
- The marginal probability identity is exact. The reported empirical cavity means are Monte Carlo estimates.
- Lower variance follows from conditional expectation under the relevant conditioning. A strict improvement is not universal.
- The fixed-path derivative plus cavity score formula is appropriate for regular parameterizations and parameter-independent baselines. Correct H19 before claiming strict unbiasedness.
- **Around line 67.** Bounds for loopy graphs should be non-strict. Equality can occur in degenerate or noninteracting cases.
- **Around line 93.** State the integration scheme and time-step error associated with solving the message-passing equations.
- **Lines 117–139.** The deletion example removes a transmitting node and changes the denominator. To isolate the normalization effect, compare two clamped systems with the same remaining contact graph and distinct denominator conventions.
- **Lines 146–147.** \(O(k_{\mathrm{cavity}})\) describes the number of cavity simulations. Full computational cost includes each simulation, tape preparation, and node selection.

**Prior art**

The references at 151–154 agree with G:748–750 and L:604.

[Wilkinson and Sharkey (2014)](https://pubmed.ncbi.nlm.nih.gov/25353530/) and [Wilkinson, Ball and Sharkey (2017)](https://pubmed.ncbi.nlm.nih.gov/27480058/) should be used to distinguish established message-passing results from the package's randomized-gradient implementation. The latter should also cite likelihood-ratio and conditional Monte Carlo methodology.

**Curriculum**

Position after 09, 21, and 24.

---

### 26. Ecological Resilience Hybrid ABMs

**File:** `vignettes/26_ecological_resilience_hybrid_abm.qmd`

**Content**

An original and useful application beyond infectious disease. It overlaps considerably with the resource-feedback examples in 13 and 14.

**Accuracy**

- **Lines 25–48.** Explicitly state how the forcing changes at intervention boundaries and whether the physiological state is continuous there.
- **Lines 70–102.** The survival identity for exogenous forcing is sound. The integral is evaluated numerically. The example should report the quadrature resolution and a convergence check.
- The analytic derivative is printed but not tested against a numerical derivative or a gradient estimator.
- **Lines 132–162.** The script-scope issue should be corrected using a function.
- The feedback comparison yielded:

| Quantity | Value |
|---|---:|
| Stochastic mean survivors | 0.260 ± 0.026 |
| Mean-field prediction | 0.392 |
| Complete-collapse probability | 74.7% |

This is a compelling illustration of stochastic feedback.

- **Line 169.** The claimed strong variance reduction is contradicted by the measured correlation of 0.0064 and VRF of 1.0. The control effect is large, but the pairing contributes almost no variance reduction in this example.

**Prior art**

References 173–176 establish broad simulation and coupling context. They do not substantiate the particular ecological model.

Cite ecological stress-response, resource-consumer, and survival or hazard modelling sources where appropriate. If the chosen heat-stress model is illustrative, explicitly describe it as a synthetic example.

**Curriculum**

Use as the capstone for the hybrid/ecological track, consolidating the corresponding material from 13 and 14.

---

### 27. Coupling Strategies & Anderson Split Coupling

**File:** `vignettes/27_coupling_strategies_and_split_coupling.qmd`

**Content**

This deserves to be the advanced continuation of 06, with the policy examples removed from 18.

**Accuracy**

- **Line 15.** Sharing ordered Sellke thresholds can yield an ordered final-size coupling under appropriate SIR assumptions. A Fréchet–Hoeffding upper coupling requires substantially more, including the relevant comonotonicity property. No such general argument is established here.
- **Line 16.** `SellkeIndividual` can dispatch to the lazy order-statistic pool. The named engine does not establish a different entity-wise coupling.
- **Line 17.** The split intensities are correct for compatible Markovian channels:
  \[
  \min(a_j,b_j),\quad (a_j-b_j)_+,\quad(b_j-a_j)_+.
  \]
  See H17 for compatibility problems.
- **Lines 39–45.** The executed homogeneous benchmark gave:

| Coupling | Difference | SE | Correlation | VRF |
|---|---:|---:|---:|---:|
| Independent | −13.47 | 1.32 | −0.015 | 0.99 |
| Order-statistic | −16.02 | 0.80 | 0.682 | 2.88 |
| Individual | −16.02 | 0.80 | 0.682 | 2.88 |
| Split | −15.73 | 0.73 | 0.691 | 2.85 |

The identical middle rows reflect the effective shared construction. This example does not compare four substantively distinct strategies.

- **Line 73.** Confirmed API failure.
- **Lines 77–78.** The comment promises subtraction of vaccinated people. The function simply returns `u[3]`. The resulting contrast cannot be described as natural infections averted.
- **Lines 91–133.** The prose uses amplitude 0.7 and day 35. The code uses amplitude 0.65 and day 38.
- The executed rebound example gave correlation **+0.094**, VRF **1.03**. It does not demonstrate a negative correlation or increased variance.

Retain the warning that CRN can hurt, but replace this particular empirical conclusion with the measured result. A stronger demonstration would report the full correlation-by-time curve with uncertainty, or provide an analytic counterexample.

**Prior art**

References 145–148 align with G:742,752–754,758 and L:617,626,639–640.

Add direct references for common random numbers, comonotone coupling, and variance-reduction theory before using Fréchet–Hoeffding language.

**Curriculum**

Merge conceptually with 06 and the intervention portion of 18.

---

### 28. Centered, Non-Centered & ASIS Inference

**File:** `vignettes/28_centered_ncp_and_asis_inference.qmd`

**Content**

The proposed comparison is worthwhile, but its current conclusion is unsupported.

**Accuracy**

- **Lines 8–20.** Describe the weak-data versus informative-data parameterization trade-off as a useful heuristic. There is no general theorem guaranteeing the observed ranking of these particular algorithms.
- **Line 37.** Seven bin edges produce six weak-surveillance counts. The output correctly gives six.
- **Lines 84–113.** The actual mixing results contradict the conclusion:

| Regime | Sampler | Posterior mean | ESS |
|---|---|---:|---:|
| Weak | NCP | 0.717 | 19.6 |
| Weak | Centered | 0.675 | 15.3 |
| Weak | ASIS | 0.645 | 39.1 |
| Tight | NCP | 0.453 | 10.2 |
| Tight | Centered | 0.552 | 7.4 |
| Tight | ASIS | 0.599 | 7.9 |

The generating β is 0.42.

The tight-surveillance centered and ASIS results have *lower* ESS than NCP. The reported means are far apart relative to the narrow NCP posterior SD.

The sentence introducing an “exact theoretical pattern” at line 110 and the three conclusions at 111–113 should be removed.

A credible replacement experiment requires:

1. Correct C1 and C3.
2. Exact posterior validation for a small model.
3. Multiple overdispersed chains.
4. Split-\(\widehat R\), bulk/tail ESS and Monte Carlo SE.
5. Efficiency per likelihood evaluation or wall-clock second.
6. Simulated datasets replicated within each surveillance regime.

**Prior art**

- Lines 124–127 contain appropriate foundational references.
- [Yu and Meng (2011)](https://doi.org/10.1198/jcgs.2011.203main) is the correct ASIS attribution.
- Add the general centered/non-centered parameterization theory of Papaspiliopoulos, Roberts and Sköld.
- Correct the incomplete Rippler attribution at line 128.

**Curriculum**

Place directly after 20. Until validation is complete, label both as research demonstrations.

---

### 29. Mass Asymptomatic Testing & Control

**File:** `vignettes/29_mass_asymptomatic_testing_and_control.qmd`

**Content**

A good candidate for an applied capstone. It currently overstates the relationship between the simulation and an operational testing protocol.

**Accuracy**

- **Lines 21–42.** There are seven compartments: `S`, `E`, `Ia`, `Ip`, `Is`, `Q`, `R`. Correct the six-compartment description.
- The symptomatic Weibull duration has mean \(\Gamma(1.5)/\gamma_s\), rather than \(1/\gamma_s\).
- **Lines 57–86.** The model schedules one-day changes in an isolation transition parameter after a delay:
  \[
  \lambda_{\mathrm{screen}}=-\log(1-\mathrm{sens}).
  \]

  The identity giving probability `sens` over one day applies to an uninterrupted constant-hazard interval with no relevant competing exit.

  The example has competing exits and uses autonomous screening transitions. Furthermore, `set_param` defaults to `carry_autonomous=false` at `src/interventions.jl:184–199`. The hybrid solver rebuilds autonomous exit specifications at the intervention epoch, carrying existing pending events only when requested at `src/solvers/hybrid.jl:3851–3873`.

  This means the example does not implement a universal, simultaneous screening of all currently infectious residents on each named testing day.

  It also does not record infection state at collection and deliver the corresponding result after a turnaround delay.

  **Recommended replacement:** model collection, sampled positivity, result scheduling, continued progression while awaiting the result, and isolation at delivery. Alternatively, describe the current model explicitly as an approximate time-varying isolation mechanism.

- **Lines 96–98.** Confirmed result-field API failure.
- **Lines 109–137.** `Is >= 2` is not detection of the first symptomatic case. The executed species order was `[:S,:Ia,:E,:Ip,:Is,:R,:Q]`, so the positional index happens to be correct in this model. Symbolic indexing would be more robust.
- The intervention time uses true latent symptomatic prevalence. Explicitly distinguish it from an observed surveillance trigger.
- **Lines 156–176.** This section switches to a different three-compartment SIR model.
- Four-person cells and thirty-person wings cannot be nested as coded. Cells spanning 29–32 and 89–92 cross wing boundaries. Consequently, removing the global channel does not eliminate all cross-wing contacts.
- Change the wing/cell dimensions to compatible sizes or explicitly describe overlapping groups.
- The weekly `PrevalenceSurvey` example is a separate observation demonstration, not the surveillance process triggering the earlier interventions.

**Prior art**

- Line 210 omits authors. The cited applied preprint is by **Joseph Brooks et al.**, with Lorenzo Pellis as final author. [Preprint record](https://www.medrxiv.org/content/10.64898/2026.03.13.26348273v1).
- Line 213 needs the Critcher initial correction.
- Ball, Mollison and Scalia-Tomba (1997) is appropriate for two-level mixing. [Original article](https://projecteuclid.org/journals/annals-of-applied-probability/volume-7/issue-1/Epidemics-with-two-levels-of-mixing/10.1214/aoap/1034625252.pdf).

Local cross-checks: L:317,626,628,631 and O:990.

The example should clearly identify its protocol and parameter choices as illustrative unless they reproduce the published model.

**Curriculum**

Retain as the policy capstone after interventions, structured populations, observation models and coupling.

---

### 30. Discrete Oracles, Gradients, Fluctuations & Episode MCMC

**File:** `vignettes/30_discrete_oracles_gradients_and_fluctuations.qmd`

**Content**

Too many technically independent topics are compressed into one final notebook. It deserves division into at least two chapters.

**Accuracy**

- **Lines 8–10.** The synchronous transition-matrix derivative recursion is correct:
  \[
  \dot\mu_{k+1}=\dot\mu_kP+\mu_k\dot P.
  \]
- Event times lie on the simulation grid. They are integer-valued only when represented as step indices or with unit steps.
- **Line 11.** Rewrite the binomial weak derivative using probability laws, avoiding ambiguous random-variable subtraction:
  \[
  \partial_p\mathcal L(B_n)
  =
  n\left[
    \mathcal L(1+B_{n-1})-\mathcal L(B_{n-1})
  \right].
  \]
  The single-episode boundary identity is appropriate under its specified conditioning and indexing.
- The score estimator requires H19 and H21.
- **Lines 35–47.** Only the β comparison includes a score estimator. The gamma weak derivative gave −3.6593 ± 0.1296 against the exact −3.9946, a discrepancy of approximately 2.59 SEs. This warrants replication, not an immediate conclusion of bias.
- The claimed 2.5× VRF is per sample. The weak derivative performs extra conditional simulations, so include cost-adjusted precision.
- **Competing exit section.** The total-hazard plus conditional-mark construction is appropriate for mutually exclusive destinations. Address the endpoint handling in M11.
- **Lines 117–147.** The DKW result is a particularly good example of why persistent threshold construction matters. Specify \(n=S_0\), initially independent exponential thresholds, and the common cumulative hazard. The bound is inherited from a uniform empirical-CDF inequality evaluated along the random hazard path.
- The observed coverage was 97.3% for a nominal lower bound of 95%. This is consistent with the bound.
- The Gaussian covariance recursion is an exact recursion for the limiting linear fluctuation model. It is generally an approximation to finite-population nonlinear covariance.
- **Lines 178–194.** The episode pCN example yielded:

| Quantity | Value |
|---|---:|
| Generating β | 0.42 |
| Posterior mean | 0.273 |
| Interval | [0.206, 0.380] |
| ESS | 6.8 |

  This is insufficient for posterior validation, especially given C1.

- `draw_truncated_exp`, advertised in the introduction and indexes, is not actually demonstrated in the example. Show conditional threshold reconstruction for a known infection step and a censored episode. The stable inverse-CDF formula at `src/discrete_methods.jl:414–423` is worth teaching directly.

**Prior art**

References 198–206 require several changes.

- **Line 200.** McVinish and Pollett (2012) is *Journal of Applied Probability* **49(2), 521–530**, rather than 49(3), 779–794. The [DOI is correct](https://doi.org/10.1239/jap/1339878802).
- **Lines 203–204.** Add the actual authors and distinguish the application from the Rippler methodology.
- **Line 205.** Replace Frost-first attribution with Montes-Olivas et al.
- **Line 206.** The authors and title correspond to [Lynch et al., arXiv:2603.29573](https://arxiv.org/abs/2603.29573).
- Add primary references for measure-valued/weak derivatives, discrete-time sensitivity propagation, pCN, and empirical-process theory.

The local research roadmap is particularly useful here: D:25–71,91–177,241–261,294–316.

**Curriculum**

Keep discrete exactness and fluctuation theory with 11. Move episode inference into its own chapter after the continuous inference sequence.

---

# B3. Scholarly attribution and bibliographic corrections

## B3.1. Missing References sections

Ten vignettes lack a dedicated References section.

| Vignette | Recommended minimum attribution |
|---|---|
| 01 | Sellke, Ball, Catalyst |
| 02 | Kurtz RTC, Anderson, Gillespie, compilation specification |
| 03 | Sellke, Ball, House, competing risks, non-Markovian simulation |
| 04 | Reinert, Ball–Clancy, House, frailty and renewal-age theory |
| 05 | Sellke, environmental transmission, recurrence and waning theory |
| 07 | Fenwick, Kaplan–Meier, compensators, transmission phylogenies |
| 08 | Davis PDMP, CHV, thinning, Anderson, Kermack–McKendrick |
| 12 | Catalyst, SciML, Gillespie, Kurtz, Erlang linear chains |
| 13 | Nisbet–Gurney, physiological delays, historical ecological models, path likelihoods |
| 14 | Catalyst, compositional stratification, interventions, observation models |

A vignette presenting a classical mathematical construction should remain independently citable even when the same paper is listed in another vignette.

## B3.2. Confirmed incorrect or incomplete bibliography entries

| Vignette and line | Correction |
|---|---|
| 09:111, 21:121, 29:213 | Ball and **Liam Critcher**, *J. Math. Biol.* 92, 77 (2026). [Publisher](https://link.springer.com/article/10.1007/s00285-026-02359-5) |
| 11:165, 30:205 | **Montes-Olivas, Abbott, Funk, Gravenor and Frost**. [medRxiv record](https://www.medrxiv.org/content/10.64898/2026.11.10.26367756v1) |
| 15:172, 22:117 | Add Reinert's DOI [10.1214/aoap/1177004606](https://doi.org/10.1214/aoap/1177004606) |
| 16:167 | Add Mohammed, Robertson and Gomes to the bibliography. [arXiv record](https://arxiv.org/abs/2510.22791) |
| 18:167 | Stated 2025 three-author MMNP article unverified. A verified related paper also includes Gildas Mazo. [arXiv record](https://arxiv.org/abs/2202.07277) |
| 20:96 | Add the full 2016 Neal–Xiang reference for the work mentioned in the text |
| 20:105, 28:128, 30:203 | Add **Neill, Lester, Bakali, Roberts, Feasey, Chapman and Jewell**. [Application record](https://arxiv.org/abs/2504.11836) |
| 21:122 | Replace the supplied graphon title with the actual heterogeneous stochastic SIR paper title. [arXiv record](https://arxiv.org/abs/2502.04225) |
| 22:118 | Correct DOI [10.1214/21-AAP1717](https://doi.org/10.1214/21-AAP1717) |
| 22:119 | Correct DOI [10.3934/puqr.2022019](https://doi.org/10.3934/puqr.2022019) |
| 24:151, 26:175 | Complete Kong et al. with volume 112(6), 585–608. [Author record](https://www.cmu.edu/me/robomechanicslab/publications.html) |
| 29:210 | Add Brooks et al. [medRxiv record](https://www.medrxiv.org/content/10.64898/2026.03.13.26348273v1) |
| 30:200 | McVinish and Pollett, 49(2), 521–530. [DOI](https://doi.org/10.1239/jap/1339878802) |
| 30:204 | Add **Neill, Chapman and Jewell**. [Rippler methodology](https://arxiv.org/abs/2602.10924) |

The summary references here use vignette numbers corresponding to the exact paths in B2.

## B3.3. Local literature-review concordance

I checked the reference-bearing vignettes against the relevant local bibliographies and external publication records. The following identifies the main provenance of each reference group.

| Vignette references | Local literature cross-check |
|---|---|
| 06:111–114 | L:604,617,626,639 |
| 09:109–113 | L:611,615,626,628 and O:990 |
| 10:94–96 | L:606,609,623 |
| 11:161–165 | D:294,297,299,302,314 |
| 15:169–174 | L:604–607,649, supplemented by Rényi and randomized QMC literature |
| 16:172–180 | L:604,609,612,616,627,629,328–330 |
| 17:130–134 | L:604–605,608,610,627 |
| 18:161–168 | G:742–744,752–753 and L:617–618,626 |
| 19:120–123 | L:604,627,632–633 |
| 20:102–105 | L:303,630 and D:300, with additional primary inference references |
| 21:116–122 | L:606,609,612–614,628,327 |
| 22:115–122 | L:607,632,638,640,649–650, supplemented by primary Volterra references |
| 23:148–152 | L:604–605,608,610,627 |
| 24:145–153 | G:738–747 |
| 25:151–154 | G:748–750 and L:604 |
| 26:173–176 | L:604,617,638 and G:747 |
| 27:145–148 | G:742,752–754,758 |
| 28:124–128 | L:630 and D:300, supplemented by primary inference references |
| 29:210–213 | L:626,628,631 and O:990 |
| 30:198–206 | D:294,297,299–306 |

Several references missing from the local review bibliographies are nevertheless supported by external records. These include [Cranley and Patterson](https://doi.org/10.1137/0713071), [Novozhilov](https://pubmed.ncbi.nlm.nih.gov/18722386/), [Britton, Ball and Trapman](https://doi.org/10.1126/science.abc6810), [Miller](https://pubmed.ncbi.nlm.nih.gov/20309549/), [Xiang and Neal](https://doi.org/10.1016/j.csda.2014.07.002), and [Yu and Meng](https://doi.org/10.1198/jcgs.2011.203main).

I also checked the unusually recent preprint references. [Bootsma and van Boven](https://www.medrxiv.org/content/10.64898/2026.07.16.26358219v1), [Ball's infectivity-profile paper](https://doi.org/10.1017/jpr.2026.10085), [Forien and Pardoux](https://arxiv.org/abs/2606.11845), and [Steele and Warne](https://pubmed.ncbi.nlm.nih.gov/42647580/) have identifiable records corresponding to the cited work.

The Kouye citation described above remains unresolved as written. I would also avoid treating abbreviated local entries as independent verification of complete author metadata. The incorrect DDSA attribution demonstrates why.

## B3.4. Novelty and attribution

The principal risk is that established mathematical constructions are presented using package-specific names and emphatic claims of exactness without adequately separating the original result from its implementation.

| Topic | Established prior art | Appropriate Sellke.jl contribution |
|---|---|---|
| Resistance thresholds | Sellke | Compilation, eligibility analysis, reusable implementation |
| Final-size recurrence | Ball and subsequent final-size literature | Numerical oracle and integration with the solver |
| Order-statistic decomposition | Rényi | Efficient keyed implementation |
| Common random numbers | Classical simulation literature | Semantic lane management |
| Randomized low-discrepancy sampling | Cranley–Patterson and QMC literature | Mapping of epidemic primitives to coordinates |
| Frailty transforms | Frailty and heterogeneous-epidemic literature | Unified Julia interface |
| PGF network epidemiology | Network and configuration-model literature | Connection to susceptibility-map APIs |
| Epidemic percolation networks | Kenah, Robins and Miller | Integration with package contact structures |
| Continuous waning | Forien and collaborators | Individual simulator and specialized numerical implementations |
| Volterra limits | Pang, Pardoux, Forien and collaborators | Automated conversion for validated model families |
| Split coupling | Anderson | Reaction-system integration |
| Elliptical slice sampling | Murray, Adams and MacKay | Epidemic latent-coordinate implementation |
| ASIS | Yu and Meng | Sellke-specific inverse transformations |
| Cavity/message passing | Karrer, Newman, Wilkinson and Sharkey | Simulation-based estimators and comparisons |
| Weak derivatives | Established stochastic sensitivity literature | Discrete epidemic implementation |
| Uniform empirical-CDF bounds | DKW and Massart | Hazard-indexed diagnostics |

For methods whose exact combination is potentially original, particularly the conditional rare-event DP, the randomized cavity gradient, and the proposed inverse Sellke transformations, document the precise new algorithm, its assumptions and its proof. Avoid implied priority claims based solely on the absence of an identical package API.

---

# B4. Overlap, grouping and reorganization

## B4.1. Main duplication clusters

| Current notebooks | Overlap | Recommended resolution |
|---|---|---|
| 01 and 23 | SIR final-size agreement and solver validation | Keep the introductory example in 01. Promote the distributional checks from 23. |
| 03 and 13 | Passage times, competing risks, conditional dwell interpretation | Teach basic dwell models first and advanced clocks immediately afterward. |
| 04, 16 and 21 | Heterogeneity, frailty and correlated susceptibility/infectivity | Establish a common notation and one progression from individual draws to transform limits. |
| 05 and 19 | Waning and repeat infections | Place consecutively. Explain jump-based and continuously varying susceptibility. |
| 06, 18 and 27 | Shared randomness, intervention contrasts and variance reduction | Consolidate the coupling methodology. Retain Sobol analysis as its own topic. |
| 06 and 17 | Conditional final-size inference | Teach ordered interval inversion first and conditional rare-event calculations second. |
| 07, 13 and 14 | Likelihoods and observation models | Group by observed object: count path, labelled path, noisy surveillance. |
| 08, 13, 14 and 26 | Hybrid systems, physiological clocks and ecological resources | Use one foundational hybrid chapter and one ecological applications chapter. |
| 09, 21 and 25 | Contact networks, structured transmission and graph-level calculations | Create a structured-population track. |
| 10 and 21 | Low-rank mixing | Consolidate into the modern low-rank chapter. |
| 10 and 20 | Inference from epidemic observations | Promote the DSA section to a standalone bridge into Bayesian inference. |
| 11 and 30 | Discrete semantics, oracles, gradients and inference | Split 30 and place its introductory theory immediately after 11. |
| 12, 15, 16 and 22 | Deterministic approximations and limits | Connect conversion eligibility, renewal limits and fluctuation approximations. |
| 20 and 28 | Gaussian tapes, non-centering and parameterization | Use a shared synthetic dataset, then compare inference kernels. |
| 23, 24 and 25 | Exact references for gradients | Teach oracle construction once and reuse it explicitly. |
| 14, 18 and 29 | Intervention syntax and evaluation | Establish the API once and use 29 as an integrated application. |

---

## B4.2. Recommended new curriculum

I recommend a **32-vignette curriculum in eight parts**.

This retains the substantive material from all 30 notebooks, eliminates the standalone experimental index chapter, adds necessary boundaries around the densest chapters, and gives each specialized topic a clear prerequisite.

### Part I — Foundations and model specification

| New | Proposed name | Source |
|---:|---|---|
| 01 | The Sellke construction and a first SIR model | 01 |
| 02 | Structural classification, engines and equivalence contracts | 02 |
| 03 | Exact small-population validation and final-size oracles | 23, introductory sections |
| 04 | Non-exponential passage times and branching | 03 |
| 05 | Initial conditions, infection ages and heterogeneous populations | 04 |
| 06 | Model DSL, stratification, interventions and observations | 14 |

**Learning objective:** Construct a model, understand its semantics, select a solver, and establish what its output means.

Introducing exact validation at 03 gives readers a small reference system they can reuse throughout the series.

### Part II — General stochastic clocks and recurrence

| New | Proposed name | Source |
|---:|---|---|
| 07 | Competing risks, enabling-time distributions and quantile carry | 13, methodology |
| 08 | SIRS, demography, nonlinear incidence and shedding | 05 |
| 09 | Continuous waning, boosting and reinfection | 19 |

**Learning objective:** Understand when the classical epidemic construction must be extended or replaced by more general event dynamics.

### Part III — Continuous hazards and hybrid systems

| New | Proposed name | Source |
|---:|---|---|
| 10 | Calendar hazards, infection-age kernels and PDMP solvers | 08 |
| 11 | Physiological delays and ecological population dynamics | 13 and 14 applications |
| 12 | Ecological resilience, survival and shared-resource feedback | 26 |

**Learning objective:** Model continuous state, threshold crossings, exogenous forcing and stochastic resource feedback.

### Part IV — Structured populations

| New | Proposed name | Source |
|---:|---|---|
| 13 | Networks, households and spatial populations | 09 |
| 14 | Transmission trees and phylogenetic export | 07, tree sections |
| 15 | Low-rank mixing and correlated traits | 21 and 10, low-rank sections |
| 16 | Epidemic percolation networks and invasion probabilities | 21, EPN sections |

**Learning objective:** Move from homogeneous mixing to explicit contact structure, preserving the distinction between individual transmission and aggregate epidemic outcomes.

### Part V — Deterministic limits and approximation

| New | Proposed name | Source |
|---:|---|---|
| 17 | Problem converters, Erlang representations and ecosystem interoperability | 12 |
| 18 | Deterministic thresholds and randomized quasi-Monte Carlo | 15 |
| 19 | Susceptibility transforms, frailty and identifiability | 16, transform sections |
| 20 | Renewal equations, reproduction numbers and extinction | 16, renewal sections |
| 21 | Volterra fluid and fluctuation limits | 22 |

**Learning objective:** Distinguish deterministic approximations, exact representations, mathematical scaling limits and numerical approximations.

If 21 expands further, divide it into separate FLLN and FCLT notebooks.

### Part VI — Coupling, sensitivities and rare events

| New | Proposed name | Source |
|---:|---|---|
| 22 | Semantic noise, parallel ensembles and common random numbers | 06, first half |
| 23 | Intervention comparisons, split coupling and historical counterfactuals | 27 and 18 |
| 24 | Global sensitivity and stochastic variance decomposition | 18, first half |
| 25 | Exact reference sensitivities and the three derivatives | 23 and 24 |
| 26 | Individual cavity marginalization and network message passing | 25 |
| 27 | Final-size inversion, Rao–Blackwellization and rare events | 06, second half, and 17 |

**Learning objective:** Select a coupling, validate it, estimate sensitivity, and identify when conditioning over epidemic randomness improves precision.

### Part VII — Statistical inference

| New | Proposed name | Source |
|---:|---|---|
| 28 | Path likelihoods, residuals and dynamic survival analysis | 07, 10 and 13 inference sections |
| 29 | Non-centered Bayesian inference and tempered SMC | 20 |
| 30 | Centered inference, posterior geometry and ASIS | 28 |

**Learning objective:** Progress from complete trajectories and deterministic survival approximations to inference over latent stochastic epidemics.

### Part VIII — Discrete time and integrated applications

| New | Proposed name | Source |
|---:|---|---|
| 31 | Discrete-time Sellke simulation, Reed–Frost and exact DTMC oracles | 11 and first section of 30 |
| 32 | Discrete sensitivity, empirical-process diagnostics and episode inference | Remaining 30 |

**Learning objective:** Reuse the continuous-time foundations to identify the distinct mathematics of synchronous time steps.

### Applied capstone

I would additionally retain current **29** as an unnumbered applied capstone titled **Testing and control in structured facilities**.

It should be prominently linked at the end of the main sequence and from the structured-population and inference tracks. If a fully numbered sequence is preferred, assign it **33**.

Its publication should follow correction of the screening semantics.

---

## B4.3. What to do with `10_experimental_extensions.qmd`

My recommendation is explicit.

**Deprecate the current standalone notebook and preserve both substantive topics.**

- Move `Experimental.LowRankMixing` into the low-rank chapter as a comparison with `LowRankContact`.
- Explain precisely why the newer implementation exists, how its factorization differs and under what assumptions the two approaches agree.
- Move `DSASpec`, `dsa_survival_curve` and `dsa_loglikelihood` into the statistical inference track.
- Place experimental status on individual features throughout the documentation.

This avoids teaching the experimental namespace as though it were a coherent mathematical subject.

The recommendation concerns the notebook organization. It does not require removing `Sellke.Experimental` from the package.

---

## B4.4. Problems in the two vignette indexes

**Files**

- `vignettes/index.qmd:6–41`
- `docs/src/vignettes.md:3–42`

The indexes largely duplicate the same content and repeat several inaccurate claims.

| Vignette | `index.qmd` | `docs/src/vignettes.md` | Required correction |
|---|---:|---:|---|
| 05 | 16 | 17 | Add a real demography example or narrow the description |
| 07 | 18 | 19 | Scope logarithmic donor sampling and phylogenetic interpretation |
| 10 | 21 | 22 | Split experimental low-rank and DSA material |
| 15 | 26 | 27 | Qualify deterministic dwell and QMC correctness |
| 17 | 28 | 29 | Restrict Esscher and saddlepoint claims |
| 18 | 29 | 30 | Correct counterfactual APIs and reconstruction scope |
| 19 | 30 | 31 | Distinguish theoretical limits from numerical solvers |
| 20 | 31 | 32 | Remove unbiased log evidence |
| 22 | 33 | 34 | Restrict Volterra eligibility and exactness |
| 23 | 34 | 35 | Distinguish generator FD from exact block propagation |
| 24 | 35 | 36 | Remove blanket unbiased-gradient claim |
| 25 | 36 | 37 | Correct same-sample cavity baseline claim |
| 27 | 38 | 39 | Remove asserted negative-covariance demonstration |
| 28 | 39 | 40 | Remove asserted mixing crossover |
| 29 | 40 | 41 | Describe the actual isolation and surveillance model |
| 30 | 41 | 42 | Qualify covariance and add the missing truncated-exp demonstration |

There is also a build-organization problem.

`vignettes/_quarto.yml:3–4` specifies:

```yaml
render:
  - "[0-9][0-9]_*.qmd"
```

The standalone `index.qmd` is excluded from that default render specification. Include it explicitly if it is intended to function as a navigable rendered landing page.

### Recommended index architecture

Maintain one metadata source containing:

```yaml
- id: sir-basics
  order: 1
  part: foundations
  title: The Sellke construction and a first SIR model
  source: 01_sir_basics.qmd
  prerequisites: []
  status: validated
  topics:
    - SellkeProblem
    - final_size
    - SellkeIndividual
```

Generate both indexes from it.

Use stable descriptive URLs or redirects to avoid breaking all existing notebook links during renumbering.

---

# Part C — Recommended validation and remediation plan

## C1. Immediate release blockers

| Priority | Required change | Acceptance criterion |
|---:|---|---|
| 1 | Correct Gaussian and QMC coordinate addressing | Independent semantic variables cannot share coordinates. Small-model path distributions match the oracle. |
| 2 | Restrict or repair centered/ASIS inverse transformations | Reconstructed trajectories preserve the accepted path and likelihood. |
| 3 | Correct SMC degeneracy handling | Impossible observations produce an explicit failure. |
| 4 | Protect `@susceptibility` semantics | Automatic dispatch uses a valid solver or rejects the model. |
| 5 | Restrict Volterra conversion and repair covariance propagation | Unsupported models fail eligibility. Eligible covariance calculations match independent references. |
| 6 | Fix CTMC sensitivity boundaries | Two-person β=0 example returns \(1-e^{-1}\). |
| 7 | Correct score baselines | Independent/leave-one-out baselines recover oracle gradients. |
| 8 | Repair the four confirmed vignette API errors | Every notebook executes without manual modification. |

## C2. Add a mathematical regression suite

I recommend a dedicated `test/test_review_v8_regressions.jl` containing at least these test families.

| Test family | Essential case |
|---|---|
| Gaussian independence | Founder 1 versus infection rank 1 |
| Gaussian coordinate coverage | Gamma competitor with more than 20 secondary cases |
| Randomized QMC | Joint duration law and recovery order |
| Centered inference | Replay under β-only and γ-changing proposals |
| SMC degeneracy | Everywhere-`-Inf` likelihood |
| Deterministic dwells | Markovian mean and median |
| Frailty derivatives | Non-unit inverse-Gaussian mean |
| Final size | \(R_0=1+10^{-5}\) |
| Laplace domain | Lognormal negative transform argument |
| Waning | Refractory interval longer than numerical cutoff |
| Save grids | First positive observation without `t0` |
| Tied events | Multiple simultaneous deterministic recoveries |
| Volterra | Zero infectivity kernel |
| Volterra branching | Age-dependent destination probabilities |
| CTMC derivatives | Support changes at zero rate |
| Discrete derivatives | β=0 right derivative |
| Competing marks | Zero-probability first category |
| EPN | Graph ensemble with unequal major-seed probabilities |
| Counterfactuals | Missing event identities and nonfresh founders |
| Intervention outcomes | Vaccinated transfers excluded from natural incidence |

The current 32,746 passing assertions provide good regression coverage of many established features. These additional tests target mathematical properties currently left uncovered.

## C3. Make the vignettes executable specifications

Every vignette should have a consistent minimum structure:

1. **Purpose and prerequisites.**
2. **Model and mathematical assumptions.**
3. **Executable example.**
4. **An independent check or analytic special case.**
5. **Interpretation of the actual output.**
6. **Limitations and supported equivalence contract.**
7. **References and next chapter.**

For stochastic results, use appropriate diagnostics:

| Demonstration | Minimum useful evidence |
|---|---|
| Coupling | Paired SE, correlation, VRF and actual coupling mechanism |
| Distributional agreement | Oracle PMF or reference distribution and uncertainty |
| Deterministic limit | Population-size and time-grid convergence |
| Rare event | Relative error, hit count or weighted ESS, reference special case |
| MCMC | Multiple chains, ESS, Monte Carlo error, convergence assessment |
| SMC evidence | Multiple independent runs and evidence uncertainty |
| Sensitivity | Independent derivative reference and numerical step-size study |
| FCLT | Time-dependent variance or covariance and grid refinement |
| Historical intervention | Explicit conditioning assumptions and recorded history requirements |

Claims about a particular empirical result should be generated from that result or guarded by corresponding assertions. Vignettes 15, 17, 26, 27 and 28 demonstrate the weakness of hard-coded narrative conclusions.

## C4. Introduce a documented research-feature maturity table

| Feature | Recommended current status |
|---|---|
| Classical Sellke simulation and eligibility | Established |
| Ordinary Philox coupling | Established within documented contracts |
| Exact finite-state CTMC transient and absorption | Validated for restricted models |
| Exact discrete transition oracle | Validated for the specified synchronous SIR |
| Supported analytic Ball calculations | Validated with numerical precision caveats |
| Order-statistic conditional DP | Validated core, restricted applicability |
| Deterministic Sellke | Experimental pending Markovian dwell fix |
| Randomized QMC | Experimental, correctness blocker |
| Gaussian-tape Bayesian inference | Experimental, correctness blocker |
| Centered and ASIS inference | Experimental, correctness blocker |
| Continuous waning | Restricted specialized simulation |
| Volterra FLLN | Restricted numerical converter |
| Volterra FCLT | Experimental pending covariance fixes |
| Coupled FD | Numerical sensitivity estimator |
| Score and cavity gradients | Experimental pending bias corrections |
| Bayesian model evidence | Experimental pending validation |
| Mass-testing application | Illustrative model requiring protocol correction |

---

# Final assessment

Round 8 substantially expands Sellke.jl from a specialized stochastic epidemic simulation package into a broader research environment for coupling, inference, scaling limits and sensitivity analysis.

The strongest direction is the combination of **independent exact oracles, explicit stochastic semantics and reproducible executable examples**. These provide the machinery needed to validate almost every new method.

The immediate concern is that the documentation has advanced faster than that validation. The Gaussian and QMC coordinate collisions, incomplete centered transformations, overly permissive limit converters, and biased score baselines are material mathematical defects. Several notebooks then compound these defects by describing successful empirical demonstrations that their own outputs do not support.

My recommendation is to keep the core simulation work, promote the exact-oracle material, reorganize the vignette series around mathematical prerequisites, and temporarily classify the affected research methods as experimental. Correct the underlying probability laws before increasing Monte Carlo sample sizes or polishing the associated empirical claims.