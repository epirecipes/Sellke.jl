# Sellke.jl — Round 9 independent technical review

**Revision reviewed:** `968bfc1a5276346c5b099552eab25358f87fafeb`  
**Review mode:** Read-only, single session, no subagents  
**Verdict:** Substantial improvement since Round 8. **Hold the release-level correctness claims pending another targeted revision.**

## 1. Executive summary

The revised package has an unusually strong collection of independent validation mechanisms, particularly its finite-state oracles, alternative simulation engines, and regression tests. The vignettes are also considerably more useful as a curriculum than a conventional collection of package examples.

The principal remaining problem is that several mathematical guarantees extend beyond what the implementations actually enforce. This matters particularly for Bayesian inference, deterministic approximations, sensitivity estimation, and automatic reduction of reaction networks.

### Validation results

| Check | Result |
|---|---:|
| Git revision | Confirmed `968bfc1` |
| Complete `test/runtests.jl` suite | **32,912 / 32,912 passed** |
| Round 8 regression suite | **163 / 163 passed** |
| Numbered vignettes inspected | **29 / 29** |
| Julia code cells executed | **135 / 135 completed** |
| Numbered vignette inventory against manifest and documentation | Matched |
| Tracked files modified | None |

I executed the Julia cells directly in isolated notebook modules using the existing environment, and ran the test suite with Julia 1.13.4. I did not render the Quarto HTML, instantiate a fresh registry environment, or independently reproduce the Julia 1.10 CI build. The distinction matters because successful execution does not establish that warnings are visible, rendered mathematics is correct, or dependencies resolve from scratch.

### Finding counts

These counts group related defects by root cause. Minor editorial recommendations in the vignette table are additional observations.

| Severity | Codebase | Vignettes and documentation | Total |
|---|---:|---:|---:|
| **CRITICAL** | 0 | 0 | **0** |
| **HIGH** | 8 | 1 | **9** |
| **MEDIUM** | 7 | 4 | **11** |
| **LOW** | 2 | 2 | **4** |
| **Total** | **17** | **7** | **24** |

### Most consequential remaining issues

1. **Gaussian latent inference can still silently condition on frozen randomness.** The new census observes one pilot trajectory. Other parameter values and latent tapes can access previously unseen coordinates.
2. **Centered/ASIS reconstruction does not verify trajectory equality.** The replay check compares event count and terminal state only, and problem-level `saveat` escapes the new guard.
3. **The deterministic noise mapping still collides.** I reproduced both small-index collisions and widespread integer overflow.
4. **The multi-hit smallest-root solver can return a non-root.** A near-fold example produced approximately `0.4991` where the physical root is approximately `13.4982`.
5. **Volterra cyclic-stage handling can lose substantial population mass.** A two-stage example lost approximately 20% in one time step.
6. **Certain automatic SIR reductions silently change the modeled process.**
7. **Vignette 08 initializes the wrong species.** Both engines agree because both receive the same incorrect initial vector.

The last point is a particularly important lesson for the documentation strategy. Agreement between two algorithms is valuable only after independently validating the model and initialization supplied to them.

---

# Part A — Vignettes review

## A.1 Content and mathematical accuracy

### Per-vignette verdicts

Line numbers below refer to the corresponding `vignettes/NN_*.qmd` file at the reviewed revision.

| # | Verdict | Findings and recommended changes |
|---|---|---|
| **01** | Minor revision | Lines 12, 65–69, 81. Explicitly distinguish exponential **rate** \(\gamma\) from Julia's `Exponential(1/γ)` scale. A state at day 100 is a finite-horizon observation unless extinction is checked. Prefer symbolic indexing throughout. |
| **02** | Minor revision | Lines 68–94. The classification exposition is strong. Restrict the \(O(Z)\) final-size and \(O(1)\) threshold-memory statements to eligible homogeneous, lazily generated thresholds and a fixed number of groups. Heterogeneous threshold preparation can depend on \(N\). |
| **03** | Sound with minor revisions | Lines 43–59, 90. The finite CTMC and sensitivity comparisons are valuable. Replace assumptions such as `st[1]` and `st[2]` with indices resolved from `orc.species_names`. Explain the event-count observable separately from final prevalence. |
| **04** | Sound with scope qualification | Lines 42, 91. Mean-matched non-exponential dwell comparisons are appropriate. The simple \(R_0=\beta E[D]\) interpretation requires the specified infectivity model and isolated infectious stage. Competing exits change the effective infectious lifetime. |
| **05** | Revise interpretation | Lines 9, 49, 91–99. Independent Gamma founders do not literally recover together. The deterministic example gives means approximately 148.9, 143.4 and 139.7, so “dramatically smaller” overstates the observed difference. The heterogeneity experiment changes susceptibility and infectivity simultaneously. |
| **06** | Revise | Lines 72–73, 128–163. Constrain probability-valued parameterizations where appropriate. A transfer from `S` directly to `R` confounds vaccination with natural infection in susceptible-depletion or recovery-count observables. Adopt the dedicated `V` compartment used later in the curriculum. |
| **07** | Revise mathematical qualifications | Lines 14, 70–78, 99–130. Conditional quantile carry is correctly motivated for continuous distributions. Strict pathwise monotonicity requires suitable ordering of **conditional residual** distributions. The likelihood demonstration uses numerical differentiation. Specify the supported path-likelihood class. |
| **08** | **HIGH — incorrect initialization** | Lines 71, 80–81. `u0_shed` is defined and unused. Both numerical comparisons seed environmental particles instead of infectious hosts. Correct the initial state and add an assertion on species order. Detailed reproduction below. |
| **09** | Sound example, narrower scope required | Lines 45–49, 76, 99–103. The intended equilibrium calculation is appropriate for the basic waning model. State the constant-infectivity, no-boosting assumptions and the positive-equilibrium condition involving limiting susceptibility. One stochastic realization cannot establish equilibrium. |
| **10** | Minor revision | Lines 45, 55–58, 96, 114–116. Replace positional indexing. The reported event-time comparison checks only two of the three inversion methods. Verify all three, including reaction identity. Distinguish truncated infectious-kernel mass from its infinite-horizon integral. |
| **11** | Improved, revise feedback explanation | Lines 25, 73–95, 119, 157–169. The surviving-versus-all resource comparison is now correct. The feedback sign and numerical meaning of “exact” still need revision. The exogenous example implements a pulse rather than a general seasonal forcing law. |
| **12** | Minor revision | Lines 27, 100–105. For the specified Weibull shape, scale \(1/\gamma\) gives mean \(\Gamma(1.5)/\gamma\), approximately \(0.886/\gamma\). Distinguish secondary infections from tree cases including founders. |
| **13** | Good, qualify empirical conclusions | Lines 75–99, 105 onward. The normalized low-rank denominator is improved. A single population size and a Monte Carlo comparison do not demonstrate convergence. Separate the exact low-rank simulation algorithm, the experimental mixing approximation and EPN Monte Carlo. |
| **14** | **Strong correction** | Lines 117–142. The clamping/deletion experiment now demonstrates the relevant distinction correctly. Lines 150–151 overrestrict the cavity identity and understate computational cost. Detailed assessment below. |
| **15** | Minor revision | Lines 16, 109, 166, 197, 296. Useful interoperability notebook. Resolve model species by name, state tolerances explicitly, and distinguish equality in distribution from identical random paths across solvers. |
| **16** | **Material revision** | Lines 11, 38–47, 88, 148–156. Deterministic stratification approximates moments. It does not preserve them exactly. The printed QMC variance reduction factor uses a different variance estimate from the displayed independent Monte Carlo benchmark. The deterministic mapping also has a source-level collision defect. |
| **17** | Good mathematics with qualifications | Lines 24–54, 60, 81. Clarify that degree-PGF susceptibility is a particular frailty construction. A configuration-network closure additionally involves the size-biased/excess-degree distribution. The correlated-trait mixing parameter is not automatically the realized Pearson correlation. Add the multi-hit root caveat. |
| **18** | Revise uncertainty interpretation | Lines 11, 78–110. Use consistent count/fraction normalization. The bands are pointwise fluctuation or predictive intervals. The observed standard deviations, approximately 16.3 versus 15.1 and 20.3 versus 21.4, support an approximation. Avoid claiming exact agreement or maximal exponential dispersion. |
| **19** | Minor statistical revision | Lines 65–75, 106. Distinguish self-normalized weighted inference from independent posterior sampling. Monotonicity and positive correlation are model-specific. The coupling example should report observed variance reduction without implying a universal improvement. |
| **20** | Improved | Lines 68–86, 99–141. Dedicated vaccination state and `I + R - 5` are appropriate. The late rebound example produced correlation 0.094 and VRF 1.03. It demonstrates near-loss of coupling effectiveness. It does not empirically establish negative correlation or inversion. |
| **21** | **Improved, remaining implementation gaps** | Lines 15, 110–119, 125–158. The history-conditioned prospective interpretation is correct for this example. The vaccination contrast has a sign-label mismatch. General age reconstruction and individual coupling require additional source guards. |
| **22** | **Improved, remaining mathematical overclaim** | Lines 10–15, 21, 33, 115, 121–144. Central coupled-FD bias is now distinguished. Strict unbiasedness is still overstated across supported models. The example uses 12 tapes, and the first three zero event-time derivatives arise because recovery occurs first. |
| **23** | **Numerical corrections mostly successful** | Lines 13–15, 39, 95, 115, 124–126. The extreme-tail log probability and finite-population ratio are sound. The branching-process factor, asymptotic-optimality wording, arbitrary-dwell tilt claim and unconditional complexity statement need revision. |
| **24** | Good with statistical caveats | Lines 62, 96–119. Latent Sellke thresholds can be independent while observed censored residuals have dependent censoring. Avoid interpreting ordinary independent-sample goodness-of-fit calibration as automatically valid. Resolve reaction IDs from metadata. The DSA scaling is improved. |
| **25** | **Improved, inference demonstration needs caution** | Lines 15, 75–105. Five paired SMC seeds are a meaningful improvement. The reported uncertainty measures Monte Carlo variation. The single NCP chain has low effective sample size and misses the generating parameter in this realization. The posterior-geometry explanation is inaccurate. |
| **26** | **Revise conclusions** | Lines 10–12, 70–103. The tight-data experiment supports a mixing comparison, but posterior means and ESS indicate substantial residual Monte Carlo uncertainty. Report multiple chains, ESS per computational cost and separate centered/NCP acceptance rates. |
| **27** | Revise warning and scope handling | Lines 17–44, 78, 122, 138. Check extinction explicitly. An empirical dwell distribution triggers a surrogate-mean fallback. The network described as a ring with shortcuts contains only fixed local neighbors. `minimum` fails if there are no secondary transmissions. |
| **28** | **MEDIUM — prose/code mismatch** | Lines 74, 92–116. The revised nondegenerate persistent-coupling example is correct. The introductory prose describes an entirely different experiment with zero variance. Clarify DKW sample size and the meaning of limiting covariance. |
| **29** | **Substantially improved, revise causal interpretation** | Lines 59–76, 105, 111–142, 158–200. Both `carry_autonomous=true` and strictly nested cells/wings are effective corrections. The testing windows implement a hazard approximation, multiple policy components change together, and the network section uses a separate disease model. |

### A.1.1 Vignette 08 — silent wrong-model agreement

**HIGH · `vignettes/08_waning_demography_and_shedding.qmd:71,80–81`**

The environmental-shedding reaction network establishes species order

```julia
[:S, :W, :I, :R]
```

The intended symbolic initialization is

```julia
[:S => 38, :I => 2, :W => 0, :R => 0]
```

Both comparisons instead pass `[38, 2, 0, 0]`.

Consequently, the example begins with **two environmental particles and zero infectious hosts**.

I repeated the 1,500-replicate comparison with the corrected state.

| Initialization | Level-1 final size | Full RTC |
|---|---:|---:|
| Published vector | 11.96 | 12.54 |
| Intended two infectious founders | 17.059 ± 0.383 | 17.569 ± 0.380 |

The corrected results remain statistically compatible. The underlying Level-1 calculation survives the audit. The displayed experiment answers the wrong scientific question.

**Fix:** Construct the numerical state once from `u0_shed` in the adapted species order and reuse it in both calls. Add explicit assertions that `I == 2` and `W == 0`.

This is the strongest reason to remove positional species assumptions throughout the curriculum.

### A.1.2 Vignette 11 — resource feedback and collapse

`vignettes/11_ecological_resilience_hybrid_abm.qmd:119,157–169`

The revision correctly distinguishes the unconditional resource mean from the conditional mean among surviving populations.

I reproduced the following.

| Quantity | Value |
|---|---:|
| \(E[N_{\rm alive}(25)]\) | 0.260 |
| Deterministic \(N_{\rm mf}(25)\) | 0.392 |
| \(E[R(25)]\) | 0.886 |
| \(E[R(25)\mid N_{\rm alive}>0]\) | 0.708 |
| \(R_{\rm mf}(25)\) | 0.861 |
| Collapse probability | 74.7% |
| Implied \(E[R(25)\mid N_{\rm alive}=0]\) | ≈ 0.946 |

The last quantity follows from the mixture identity

\[
E[R]
=
P(C)E[R\mid C]+P(C^c)E[R\mid C^c].
\]

Print it directly. That would complete the argument and make the reversal immediately understandable.

Two remaining issues:

- The resource equation describes a stabilizing feedback component. Greater mortality reduces grazing, which allows resource recovery and subsequently lowers mortality. The blanket statement about strong positive feedback is misleading.
- The exogenous sensitivity formula is analytic, but the displayed integral is evaluated numerically. Similarly, the PDMP has numerical continuous-flow and event-location tolerances.

The appropriate scientific takeaway is that nonlinear feedback and demographic extinction create a distribution that a simple deterministic moment closure cannot reproduce.

### A.1.3 Vignette 14 — clamping versus deletion

`vignettes/14_exact_cavity_and_message_passing.qmd:117–151`

This is one of the strongest revisions.

| Quantity | Reproduced value |
|---|---:|
| Exact full-system infection probability for node 4 | 0.5393 |
| Cavity estimate retaining \(1/N\) | 0.5385 ± 0.0067 |
| Node 3 probability with node 4 clamped | 0.4700 |
| Node 3 probability after denominator-changing deletion | 0.5606 |

These calculations correctly establish that changing the remaining pairwise rates invalidates the intended cavity construction.

The caveat at line 150 should be generalized. The required condition is that the cavity reproduces the other agents' pre-infection dynamics while keeping the target susceptible and withholding its independent infection threshold. Dependence on the susceptible's *presence* is permissible when that presence and its effects are retained.

The cost claim also needs a unit. Randomized-index cavity uses \(O(k_{\rm cavity})\) **trajectory simulations** per replicate. Total work depends on the cost of each trajectory.

**Verdict:** Keep the experiment and revise its final two caveats.

### A.1.4 Vignette 16 — deterministic and randomized QMC interpretation

`vignettes/16_deterministic_and_qmc_sellke.qmd:38–47,148–156`

The printed experiment itself contradicts the exact-moment wording.

| Dwell method | Mean | Variance |
|---|---:|---:|
| Target Gamma distribution | 5.000 | 12.500 |
| Stratified, \(n=256\) | 4.953 | 11.845 |
| Mean replacement | 5.000 | 0 |

Stratification retains a representation of the distribution and approximates its moments. There is no exact moment-matching guarantee here.

The randomized QMC experiment prints VRF approximately 2.06. Comparing the displayed independent Monte Carlo and QMC standard errors gives approximately

\[
(1.44/1.30)^2 \simeq 1.23.
\]

Both numbers can arise because `qmc_ensemble` uses its own pooled sample variance to construct the internal benchmark. Readers should be told which quantity is being reported.

Also separate the following three claims:

- Unbiasedness of randomized-shift integration under the required coordinate mapping.
- Unbiased estimation of **variance** from independent shifts.
- Approximate Student-\(t\) confidence intervals constructed from eight shifts.

The deterministic mapping defect in B-H4 is more serious than these presentation issues.

### A.1.5 Vignette 21 — history-conditioned counterfactuals

`vignettes/21_global_sensitivity_and_coupled_counterfactuals.qmd:110–158`

The new language is mathematically much better. The demonstrated target is appropriately described as

\[
E\!\left[Y^{\rm alt}-Y^{\rm base}
  \mid \mathcal H_{10}\right],
\]

where \(\mathcal H_{10}\) contains the observed epidemic history required to construct the continuation state.

For the fresh-founder Gamma example, I reproduced the active cohort of 66 infectives at the intervention time and a conditional effect of approximately **−37.3 ± 0.99** cases.

The distinction from full retrospective reconstruction of latent future randomness is now explicit and appropriate.

Three outstanding points:

1. The vaccination example labels the output as averted infections, while `mean_diff` represents alternative minus baseline. The reproduced result of approximately −34.78 should be displayed as positive 34.78 averted cases, or retain the negative sign and label it as a change.
2. The general age reconstruction does not preserve all supported initial-condition policies. See B-M4.
3. A common noise tape does not establish common individual thresholds if the two solver paths choose different threshold representations. See B-M5.

The example is defensible for its specific fresh, full-event, single-stage model. Its general guarantee remains too strong.

### A.1.6 Vignette 22 — three derivatives

`vignettes/22_differentiable_sellke_three_derivatives.qmd:10–15,33,115,121–144`

The central pedagogical distinction now works well.

| Quantity | Appropriate description |
|---|---|
| Fixed-tape event-time sensitivity | Local derivative on a stable event sequence |
| Fixed-tape terminal count derivative | Usually zero almost everywhere |
| Central coupled finite difference | Biased approximation to an expectation derivative |
| Analytic likelihood-ratio score | Unbiased under appropriate regularity and support conditions |
| Auxiliary-path estimator | Unbiased under the stated CTMC assumptions |
| Numerical differentiation of path likelihood | Subject to numerical differentiation error |

For a sufficiently smooth interior parameter,

\[
\frac{F(\theta+h)-F(\theta-h)}{2h}
=F'(\theta)+\frac{h^2}{6}F'''(\theta)+O(h^4).
\]

Using common random numbers changes variance. It does not remove this truncation error.

The remaining overstatement is that the implementation of `score_function_gradient` is strictly unbiased across all advertised settings. The non-Markovian route computes differences of path log likelihoods at perturbed parameters, and the time-dependent Markov route uses deterministic quadrature. Neither supports that unqualified statement.

There is also a more fundamental support-boundary defect, reproduced in B-H3.

Finally, update the tape count to 12 and show at least one infectious event with a nonzero event-time derivative before showing the recovery-first examples.

### A.1.7 Vignette 23 — tail probabilities, rare-event ratios and tilting

`vignettes/23_rare_event_rao_blackwell_importance_sampling.qmd:10–17,39–43,95,115,124–126`

#### Extreme-tail correction

The numerical correction is sound.

For \(n=50\), \(k=10\), \(H_j=10^{-4}j\), I obtained

\[
\log P=-47.508,\qquad P=2.33\times10^{-21}.
\]

The comment using approximately \(2.4\times10^{-21}\) is reasonable rounding.

#### Dispersion comparison

I independently checked the finite-population comparison against the exact final-size calculation.

| Infectious period | Exact \(P(Z\ge20)\) |
|---|---:|
| Dirac(1) | \(1.05922877\times10^{-5}\) |
| Exponential(1) | \(1.12353917\times10^{-4}\) |
| Ratio | **10.60714** |

The notebook's Monte Carlo estimates imply approximately 10.75. The order-of-magnitude conclusion is supported.

The parenthetical branching-process factor of approximately six is inaccurate for this threshold convention. With one founder, \(Z\ge20\) secondary cases means total progeny at least 21. The Poisson-offspring versus geometric-offspring branching calculation gives approximately **7.43**.

Specify the convention explicitly or remove the branching-limit number.

#### Remaining methodological issues

**MEDIUM**

- The Gamma and exponential scale tilts correspond to genuine exponential-family tilting. The lognormal proposal cannot be a positive Esscher tilt because its positive moment-generating function diverges.
- The proposed joint saddlepoint formula needs a derivation and a precisely stated asymptotic regime before being called asymptotically efficient. Finite-population depletion matters in the demonstrated example.
- `src/rare_events.jl:54–59` contains an upper-tail fallback that sums through the remaining population. The blanket complexity claim independent of \(S_0\) is too strong.
- The uncertain-\(\beta\) example changes the mean from 0.55 to 0.60. Match the mean if the purpose is isolating the effect of parameter uncertainty.
- Claims such as “under a second” require a reproducible hardware and benchmarking specification.

The conditional order-statistic Rao–Blackwellization remains an excellent centerpiece for this notebook.

### A.1.8 Vignettes 25–26 — Bayesian inference

#### Vignette 25

`vignettes/25_noncentered_sellke_inference.qmd:48–58,75–105`

The five-seed comparison is a substantial improvement on a single evidence estimate.

I repeated the comparison with a larger particle count.

| Experiment | Mean log Bayes factor | Across-seed MCSE |
|---|---:|---:|
| Notebook configuration | 0.276 | 0.108 |
| 512 particles per model | 0.347 | 0.030 |

The larger run supports a small positive evidence difference. The implied Bayes factor is only around 1.4.

The reported uncertainty is computed from the paired log-evidence differences. It measures simulation variability at this particle count. It does not include model uncertainty or eliminate finite-particle bias in the log-evidence estimator.

In particular,

\[
E[\log\widehat Z]\leq \log E[\widehat Z].
\]

Taking the difference of two estimated log evidences does not generally cancel the two biases.

The single NCP example also deserves explicit discussion:

- Generating \(\beta=0.42\).
- Estimated posterior mean approximately 0.639.
- Reported 95% interval approximately \([0.452,0.846]\).
- ESS approximately 10.6.

A credible interval can exclude a generating parameter even in a correct implementation. This run has insufficient sampling precision to diagnose calibration.

Line 105 should distinguish the observation likelihood, the continuously varying event times, and the Gaussian prior density. Discretely observed counts can remain constant across regions of latent space. The full joint posterior is not piecewise constant.

#### Vignette 26

`vignettes/26_centered_ncp_and_asis_inference.qmd:10–12,70–103`

For the tight observation regime:

| Sampler | Posterior mean \(\beta\) | ESS |
|---|---:|---:|
| Global NCP | 0.565 | 4.8 |
| Centered | 0.637 | 16.3 |
| ASIS | 0.593 | 53.5 |

These are useful empirical mixing diagnostics. They do not establish that centered inference mixes effortlessly or that the three runs have converged to the same distribution.

Recommended additions:

- Four independently initialized chains.
- Split-\(\widehat R\), bulk ESS, tail ESS and MCSE.
- ESS per second or per trajectory simulation.
- Separate acceptance statistics for centered and noncentered parameter updates.
- A small exact or independently marginalized posterior benchmark.

Also clarify that `PoissonReporting(0.95)` specifies a conditional Poisson mean. It does not impose independent 95% Bernoulli detection of a finite case count.

### A.1.9 Vignette 28 — shifted exposure and persistent coupling

**MEDIUM · `vignettes/28_discrete_oracles_gradients_and_fluctuations.qmd:74,92–116`**

The code implements a good, nondegenerate experiment.

The prose still describes

\[
p^A=(0.5,0),\qquad p^B=(0,0.5),
\]

for which common persistent thresholds give identical final infection indicators.

The actual code uses

\[
p^A=(0.45,0.15),\qquad p^B=(0.15,0.35).
\]

Consequently,

\[
P_A=1-0.55(0.85)=0.5325,
\qquad
P_B=1-0.85(0.65)=0.4475.
\]

The target difference is 0.085.

For the persistent coupling, the two infection indicators are nested. Thus

\[
\operatorname{Var}(Y_A-Y_B)
=0.085(1-0.085)=0.077775.
\]

For the shared stepwise uniforms,

\[
P(Y_A=1,Y_B=0)=0.195,\qquad
P(Y_A=0,Y_B=1)=0.11,
\]

so

\[
\operatorname{Var}(Y_A-Y_B)
=0.305-0.085^2=0.297775.
\]

The theoretical variance reduction factor is approximately **3.83**, consistent with the observed 3.67.

**Recommendation:** Keep both examples. Use the equal-total-exposure case as a two-line limiting illustration and the executed unequal-exposure case as the realistic experiment. Add assertions for the analytic expectations and variances.

For the DKW argument at line 123 onward, specify that \(n\) denotes the number of initially susceptible independent thresholds. Normalization by total population requires the initial susceptible fraction.

### A.1.10 Vignette 29 — mass testing, interventions and structured facilities

This is the most important applied notebook and deserves particularly careful treatment.

#### A. Screening-clock activation

`vignettes/29_mass_asymptomatic_testing_and_control.qmd:59–76`

The `carry_autonomous=true` correction is effective.

The relevant activation and deactivation logic is present in `src/interventions.jl:532–538,573–574` and `src/solvers/hybrid.jl:3878` onward.

I tested a long-duration infectious cohort of 10,000 individuals with a one-day screening window and nominal sensitivity 0.85. Approximately 8,467 were isolated by closure, with no continuing screening events after the window closed.

This is strong evidence that the fix addresses the previously identified clock-lifetime problem.

The correct probability statement for a host eligible for \(u\) days of the window is

\[
P(\text{screening event within exposure }u)
=1-e^{-\tau u}
=1-(1-s)^u,
\]

conditional on no competing loss of eligibility.

Important consequences:

- A host entering during the isolation window can be screened even if they were not infectious on the nominal swab day.
- A host recovering before the window opens can escape isolation.
- Screening occurs throughout the window, not instantaneously at its opening.
- `-log(max(1e-6,1-sens))` caps effective sensitivity at 0.999999.
- Turnaround changes when the hazard window occurs. The implementation does not store an individual specimen and delayed laboratory result.

The final caveat acknowledges much of this. Move the qualification to the first presentation of the model.

#### B. Policy interpretation

`vignettes/29_mass_asymptomatic_testing_and_control.qmd:83–105`

I reproduced these results.

| Testing policy | Mean secondary cases |
|---|---:|
| Weekly, 85%, one-day lag | 98.9 |
| Weekly, 85%, three-day lag | 102.8 |
| Twice weekly, 65%, half-day lag | 60.4 |
| Twice weekly, 85%, half-day lag | 19.4 |

The conclusion that the modeled rapid, frequent program performs better is justified.

The stronger conclusion that frequency and turnaround dominate sensitivity is insufficiently identified. The comparison changes multiple components together. Within the twice-weekly regime alone, raising sensitivity from 65% to 85% changes mean cases by approximately 41.

Use a \(2\times2\times2\) factorial design over frequency, sensitivity and turnaround. Report paired differences and interaction effects.

The reported VRFs are approximately 0.99–1.03. This is also a useful teaching opportunity. Common random numbers provide little improvement in this particular experiment.

#### C. State-triggered control

`vignettes/29_mass_asymptomatic_testing_and_control.qmd:111–142`

The stopping-time argument is appropriate if the coupled control and baseline paths agree up to activation. The observed trigger is based on latent symptomatic prevalence.

I reproduced:

- 79 of 80 outbreaks triggered.
- Mean trigger day approximately 7.1.
- Mean secondary cases approximately 190.2 without response and 16.6 with response.

Clarify implementation timing:

- Transmission reductions begin at \(t_{\rm trig}+1\).
- Screening hazard begins at \(t_{\rm trig}+1.5\).
- The trigger uses exact latent `Is`, independent of the imperfect survey later in the notebook.

Guard triggers near the end of the horizon before constructing `TimeSpan(t_trig + 1, 80)`. A late trigger can otherwise create an empty or reversed interval.

Add an assertion comparing the baseline and controlled histories up to the intervention start.

#### D. Nested cell-and-wing network

`vignettes/29_mass_asymptomatic_testing_and_control.qmd:158–200`

The revised construction is correct.

- 32 cells containing four individuals each.
- Four wings containing 32 individuals each.
- Exactly eight complete cells in every wing.
- Both initial infectives in the first cell and first wing.

With zero global mixing, at most 30 secondary infections can occur in the seeded wing.

The reproduced comparison was approximately 125.3 secondary infections under open mixing and 26.1 under cohorting.

Add a structural assertion that every cell is contained in exactly one wing, and a simulation assertion that the cohorted secondary count never exceeds 30.

Two interpretation issues remain:

1. The comparison changes both global transmission and within-wing transmission. It does not isolate the independent effect of eliminating cross-wing contact.
2. This section switches to a simpler SIR network model. It does not demonstrate the complete earlier non-Markovian testing intervention on the same facility network.

The final `PrevalenceSurvey` is an observation exercise. The trigger mechanism in Section 3 does not consume these observations.

**Verdict for Vignette 29:** The two major implementation corrections have landed successfully. The remaining work chiefly concerns scientific interpretation, experimental design and edge-case handling.

---

## A.2 Prior art and citations

### A.2.1 Bibliographic corrections

I screened the reference sections across all 29 notebooks and checked identifiers and bibliographic records externally. The following are concrete corrections. This was a metadata and attribution audit, not an exhaustive reproduction of every cited paper's mathematical argument.

| Location | Required correction |
|---|---|
| **09:120 and 18:120** | The Forien, Pang, Pardoux and Zotsa-Ngoufack article is titled *Stochastic epidemic models with varying infectivity and waning immunity*. The journal, year, volume and DOI are consistent. [Published article](https://doi.org/10.1214/25-AAP2170). |
| **17:188** | Mohammed, Robertson and Gomes, arXiv:2510.22791, is titled *On the simultaneous inference of susceptibility distributions and intervention effects from epidemic curves*. [arXiv record](https://arxiv.org/abs/2510.22791). |
| **18:122** | Prescott and Baker, *Multifidelity Approximate Bayesian Computation*, has DOI `10.1137/18M1229742`. Replace the existing DOI. [SIAM publication](https://doi.org/10.1137/18M1229742). |
| **19:115** | Neal's 2012 household-epidemic article has DOI `10.1007/s11222-010-9216-x`. [Published article](https://doi.org/10.1007/s11222-010-9216-x). |
| **21:178** | Le Maître, Knio and Moraes, *Variance decomposition in stochastic simulators*, has DOI `10.1063/1.4922922`. [PubMed record](https://pubmed.ncbi.nlm.nih.gov/26133418/). |
| **21:180** | Kouye et al. is titled *Performing global sensitivity analysis on simulations of a continuous-time Markov chain model motivated by epidemiology*. The preprint was submitted in 2022 and revised in 2024. [arXiv record](https://arxiv.org/abs/2202.07277). |
| **22:162** | Gao, Li and An's DEpiABS paper also has an AAMAS 2026 publication. Use the conference citation alongside the preprint. [Conference paper](https://personal.ntu.edu.sg/boan/papers/AAMAS26_Simulator.pdf). |
| **25:116, 26:120, 28:219** | The Malawi application's authors are James Neill, Rebecca Lester, Winnie Bakali, Gareth Roberts, Nicholas Feasey, Lloyd A. C. Chapman and Chris Jewell. Correct **Neill, A.** and **Roberts, A. P.** The final publication is *Statistics and Computing* 36(5), article 208 (2026). [Publication record](https://pubmed.ncbi.nlm.nih.gov/42630287/). |
| **25:117, 26:121, 28:220** | The Rippler preprint's first author is James Neill. Correct the initial to J. The arXiv identifier is valid. [Lancaster University record](https://research.lancaster-university.uk/en/publications/non-centred-bayesian-inference-for-discrete-valued-state-transiti/). |
| **28:215** | The McVinish and Pollett citation combines two papers. The listed JAP DOI belongs to *A Central Limit Theorem for a Discrete-Time SIS Model with Individual Variation*. The patch-occupancy title belongs to a separate 2013 *Journal of Mathematical Biology* article. [JAP article](https://doi.org/10.1239/jap/1339878802), [patch-occupancy article](https://pubmed.ncbi.nlm.nih.gov/22847251/). |

The repeated Neill/Rippler errors are a strong argument for a shared bibliography.

### A.2.2 Recent references

I specifically checked several recent preprints that might otherwise look questionable because of their publication dates or identifiers.

- Bootsma and van Boven's *Efficient stochastic epidemic simulation via the Sellke construction* has a corresponding [medRxiv record](https://www.medrxiv.org/content/10.64898/2026.07.16.26358219v1).
- Brooks et al.'s prison-testing study has a corresponding [medRxiv record](https://www.medrxiv.org/content/10.64898/2026.03.13.26348273v1).
- Montes-Olivas et al.'s discrete dynamic survival analysis study has a corresponding [medRxiv record](https://www.medrxiv.org/content/10.64898/2026.11.10.26367756v1).

Continue identifying these as preprints. In particular, Vignette 29 should distinguish its illustrative facility from the calibrated scientific model in Brooks et al.

### A.2.3 Missing, weakly connected and unused references

| Vignettes | Recommended bibliographic treatment |
|---|---|
| **01–03** | Cite Rényi's exponential-spacing representation at its first substantive use. Introduce the distinction between Sellke's epidemic construction, Ball's final-size results and finite-state matrix methods. |
| **04–06** | Tie residual-life sampling to renewal theory. Give the relevant Catalyst/SciML software citation at the first substantial DSL example. Include primary references for the heterogeneity construction actually exercised. |
| **07–08** | Distinguish the historical Nisbet–Gurney biological models from the generalized clock DSL and compiler extensions. Provide a derivation or directly relevant source for the compound-Poisson shedding reduction. |
| **09–11** | Delineate which waning results follow from the published limit model and which are additional boosting/heterogeneity implementations. Give a primary conditional Monte Carlo or Rao–Blackwell reference for the ecological survival calculation. |
| **12–13** | References to near-critical degree-distribution asymptotics and multitype household theory are only loosely connected to the executed examples. Add an explicit sentence locating each result or move them to further reading. Distinguish EPN theory from the package's low-rank implementation. |
| **14** | Karrer–Newman and Wilkinson–Sharkey appropriately motivate cavity/message passing. The randomized-index gradient estimator requires its own derivation and attribution. The cited cavity papers alone do not establish the entire algorithm presented. |
| **15–16** | Cite software interfaces and randomized integration directly. Explain the distinction between van der Corput/Halton sequences, Cranley–Patterson randomization and the Sellke-specific coordinate assignment. |
| **17–18** | Explicitly cite Bernstein's theorem when complete monotonicity is used to infer a frailty representation. Distinguish epidemic FLLN/FCLT results from the particular numerical discretization. Prescott–Baker is primarily a multifidelity ABC reference. |
| **19–21** | The coupling and global-sensitivity bibliography is broad and generally appropriate. Map the named estimators to their sources directly. Explain that per-lane decomposition depends on the chosen simulation representation. |
| **22–23** | Give a direct source or proof for the claimed joint optimal tilt. Classical importance-sampling references establish the general theory. They do not automatically establish this particular formula. |
| **24** | Add the relevant censoring and survival-analysis references alongside the residual diagnostic, particularly if presenting formal goodness-of-fit tests. |
| **25–26** | Preserve the distinction between epidemic non-centering, elliptical slice sampling, ASIS and adaptive SMC. Cite the relevant normalizing-constant results where evidence estimation is discussed. |
| **27–28** | Include a canonical measure-valued differentiation reference for the weak derivative construction, such as [Heidergott and Vázquez-Abad](https://doi.org/10.1007/s10957-007-9297-7). Explicitly connect the discrete DSA preprint to an executed method or move it to further reading. |
| **29** | Connect each of the household and multitype references at lines 215–218 to the construction it motivates. Explain how the example differs from the contemporary prison-testing study. |

### A.2.4 Established literature versus Sellke.jl contributions

The package would benefit from a short provenance section in advanced notebooks.

| Category | Examples |
|---|---|
| **Established mathematical and statistical methods** | Sellke thresholds, exponential order-statistic spacings, Ball recursions, frailty transforms, epidemic branching approximations, cavity/message passing, likelihood-ratio estimators, Anderson split coupling, Sobol indices, elliptical slice sampling, ASIS, adaptive SMC and DKW inequalities. |
| **Substantial Sellke.jl engineering and integration** | Catalyst classification, automatic engine selection, symbolic model adaptation, counter-addressed noise lanes, switching between labelled and aggregate simulation, observation-model integration, problem converters, shared validation oracles and cross-engine regression testing. |
| **Potential methodological contributions requiring independent evidence** | The exact scope of the automatic shedding reduction, generalized conditional clock carry, randomized-index cavity gradients, lane-specific epidemic variance decomposition, specialized rare-event tilting, discrete persistent-threshold derivatives and the precise Gaussian latent-coordinate architecture. |

The third category contains plausible contributions. Establishing originality requires a dedicated literature comparison, mathematical statements with assumptions, derivations and reproducible numerical evidence. A distinctive package implementation is already a meaningful contribution.

### A.2.5 Recommended bibliography infrastructure

**LOW**

Use a single `vignettes/references.bib`, Quarto citation keys and an automated reference audit.

At minimum, validate:

- Consistent author order and initials across notebooks.
- DOI and arXiv identifiers against stored metadata.
- Duplicate identifiers with inconsistent titles.
- References with no in-text citation.
- Citations lacking a bibliography entry.
- Preprint versus peer-reviewed publication status.

The current handwritten duplication has already propagated several errors across three notebooks.

---

## A.3 Pedagogical ordering and curriculum

### Overall assessment

The seven-part progression is coherent. I would **retain the current numbering** for this revision.

A disruptive renumbering would create broken cross-references and maintenance work without addressing the main instructional weaknesses.

### Prerequisite analysis

| Part | Current content | Assessment |
|---|---|---|
| **I · 01–06** | Foundations, classification, exact oracles, dwell DSL, initialization, high-level DSL | Good conceptual foundation. Vignette 03 is substantially more mathematical than 04–06. |
| **II · 07–11** | Generalized clocks, waning, continuous hazards, ecological PDMPs | Useful expansion. Interventions and continuous-time machinery appear before their fullest explanation. |
| **III · 12–14** | Networks, low rank, EPN, cavity | Strong progression. Vignette 14 introduces gradient ideas much earlier than the dedicated differentiation material. |
| **IV · 15–18** | Conversion, deterministic/QMC, Laplace, Volterra | Coherent advanced material, although converters are a separate practical topic. |
| **V · 19–23** | Coupling, sensitivity, gradients, rare events | Excellent thematic progression. Some statistical prerequisites need earlier signposting. |
| **VI · 24–26** | Diagnostics and Bayesian inference | Correct broad ordering. Residual-based arguments are already needed in earlier notebooks. |
| **VII · 27–29** | Discrete simulation, discrete methods, facility control | The opening pair is a coherent discrete-time unit. Vignette 29 belongs pedagogically to a broader capstone. |

### Specific ordering decisions

| Proposed change | Recommendation | Reason |
|---|---|---|
| Swap 03 and 04 | **Defer** | Keep the independent-oracle emphasis early, but mark 03 as an optional mathematical track. |
| Move 06 before 05 | No | Initialization and heterogeneity are helpful before the advanced DSL examples. |
| Move 10 before 07 | No immediate renumbering | Add a short explanation of scheduled interventions and continuous hazard inversion at the beginning of Part II. |
| Move 15 directly after 06 | Defer | Provide a practical interoperability link from 06. The comprehensive conversion notebook can remain an advanced reference. |
| Swap 16 and 17 | No | Deterministic order-statistic intuition helps motivate transform and continuum methods. |
| Move 24 before 21–22 | Partial change | Introduce a short shared primer on event histories, censoring and path likelihoods before Vignette 21. Keep the complete diagnostics notebook in Part VI. |
| Separate 29 from 27–28 | **Yes, editorially now** | Preserve its number and present it as an applied capstone following the discrete-time unit. |
| Create an eighth numbered part | Defer | Worth doing once there is a second applied capstone or an explicit discrete-time version of Vignette 29. |

### Damselfly duplication

Vignettes 06 and 07 both use closely related aquatic-insect examples.

Keep both only if they deliberately demonstrate different modeling decisions.

- **06:** Declarative DSL construction, stratification and intervention mechanics.
- **07:** Enabling-time-dependent clocks, conditional quantile carry and biologically structured delays.

State explicitly when the density dependence or other biological assumptions differ. Avoid repeating the full biological motivation. A short comparison of the two formulations would be more useful than another self-contained introduction.

### Forward-reference improvements

I recommend four short conceptual bridges:

1. **After 02:** What equality in distribution, shared-noise coupling and pathwise identity mean.
2. **Before 07:** The difference between calendar time, age since entry and accumulated hazard.
3. **Before 14:** Conditional Monte Carlo, cavity construction and differentiation under an expectation.
4. **Before 21:** Full-event histories, censored observations, fixed-tape derivatives and expectation derivatives.

These would eliminate much of the current friction without moving entire notebooks.

### Manifest, index and verification infrastructure

**MEDIUM — feature maturity claims**

`vignettes/manifest.jl:184,251–255,310–313`  
`vignettes/index.qmd:3–6,93–98`  
`docs/src/vignettes.md:94–99`

The generated documentation accurately reflects the 29-item inventory. The scope table makes stronger guarantees than the implementations currently support.

In particular:

- “Production core” groups engines with materially different validation coverage.
- “Exact individual-based solvers” obscures numerical integration and approximate waning updates.
- “Strictly unbiased” omits support, finite-difference and quadrature restrictions.
- “Enforced by lane census” implies globally complete random-coordinate validation.
- The subtitle still suggests the curriculum culminates in discrete-time control, although Vignette 29 principally uses continuous-time engines.

Update the generator first and regenerate both user-facing indexes.

**LOW — verification can pass semantically empty or incomplete runs**

`vignettes/manifest.jl:270–284`  
`vignettes/verify_vignettes.jl:20–29,37–67`  
`.github/workflows/Documentation.yml:32–36`

The current checks establish file membership and execution without recorded cell errors. They do not establish scientific correctness.

Remaining weaknesses include:

- A notebook containing zero executable cells can pass.
- A filtered request containing a valid number and a nonexistent number can silently run the valid subset.
- The runner collects stdout and cell errors without treating important stderr warnings as validation failures.
- Manifest validation does not compare embedded titles or regenerated documentation content.
- Rendering success alone does not validate numerical claims.

Add a small number of mathematical assertions to each advanced notebook and a CI job that executes the verifier, checks warnings and confirms generated indexes are synchronized.

---

# Part B — Codebase findings

## B.1 Round 8 and Opus 5.5 fix verification

The regression file is registered at `test/runtests.jl:35`. The additional Opus-related tests are present in `test/test_review_v8_regressions.jl:437–582`.

| Requested fix | Status | Review conclusion |
|---|---|---|
| Multi-class QMC thresholds | **Landed** | `src/noise.jl:754–822`. Class/agent interleaving is substantially improved. The tested two-class case agrees with the CTMC benchmark. |
| Deterministic class-aware thresholds | **Partial** | `src/deterministic.jl:55–78,125–131` and `src/noise.jl:622–674`. Class-specific susceptibility counts are handled. The generic deterministic index remains defective. |
| Distinct deterministic prime bases | **Landed** | `src/noise.jl:582–619`. Explicit built-in lane assignments are distinct. |
| Split-noise Weyl offset | **Landed** | `src/noise.jl:412–421`. Fixes the demonstrated sequential-offset collision. It does not establish statistical independence of arbitrary paired tapes. |
| Gaussian branch sub-ID separation | **Landed** | `src/inference_ncp.jl:234–245`. Sub-IDs 0 and 1 occupy separate coordinate blocks. |
| Gaussian class-stride bounds | **Landed** | `src/inference_ncp.jl:160–178`. The new bounds prevent the earlier cross-class spillover. |
| Static and dynamic lane census | **Partial** | Static rejections are meaningful. A single dry run cannot certify every later trajectory or parameter value. |
| Centered/ASIS save-grid rejection | **Partial** | Direct keyword rejection works. Inherited problem settings bypass it. |
| Exact replay verification | **Partial** | Event count and final state are checked. Full event trajectory equality is still unverified. |
| Geyer IMSE ESS | **Landed with qualifications** | The paired positive, monotone sequence estimator is implemented and the lag-100 cap is removed. Short-chain and reporting limitations remain. |
| Finite positive initial-hazard guard | **Mostly landed** | The primary final-size guard works. One HIT early return bypasses it. |
| Smallest physical root | **Partial** | Ordinary examples pass. Near-fold behavior remains incorrect. |
| Dwell-transform divergence guard | **Partial** | Recognized divergent families are handled. Numerical tail diagnostics can incorrectly classify a finite transform as infinite. |
| Time-dependent Markov guard | **Landed** | `src/oracles.jl:113–127`. Seasonal rates are excluded from the homogeneous Markov route. |
| Composite GL4 score integration | **Landed** | `src/gradients.jl:300–334`. Four-point panels of maximum width 0.25 are present. Accuracy is fixed-resolution. |
| Waning FOI normalization | **Landed** | `src/waning.jl:764,824`. The normalized quantity agrees with the intended force of infection. |
| Volterra raw-count denominator | **Landed for tested case** | `src/volterra_limits.jl:392–394`. The distinction between effective infectivity and population counts is improved. |
| Cyclic Volterra mass conservation | **Partial** | The regression covers a mild cycle. A stiff cycle still loses population mass. |
| Rare-event validation and zero-hit intervals | **Mostly landed** | The weighted zero-hit interval no longer reports an invalid binomial upper bound. Structural validation remains incomplete. |
| Project cleanup | **Landed with release tasks remaining** | The duplicate standard-library test dependency issue is addressed. Registration and optional dependency validation remain. |

## B.2 CRITICAL findings

**None identified at this revision.**

Several HIGH issues produce silently invalid scientific results within particular accepted configurations. I would treat those as release blockers even without assigning the CRITICAL classification.

---

## B.3 HIGH findings

### B-H1. Gaussian inference can still freeze unobserved random coordinates

**Files**

- `src/inference_ncp.jl:100–135,318–385,634–654,853–865,1247–1266`
- `src/discrete_methods.jl:542–563`
- `src/problem.jl:825–837`

**Root cause**

`_validate_gaussian_lane_census!` performs structural checks and runs a single simulation with a zero Gaussian vector and the problem's baseline parameters.

Subsequent ordinary `GaussianSellkeNoise` calls fall back to `SellkeNoise` when `_gaussian_coord` returns zero.

A model or latent dimension can therefore pass the pilot run and later require additional randomness. The fallback draws are fixed relative to the latent posterior.

**Reproduction**

I used a closed SIR model with

- \(S_0=9,I_0=1,N=10\)
- \(T=4\)
- Baseline \(\beta=0.01,\gamma=1\)
- `latent_dim=2`
- Inferred \(\beta\sim U(1,3)\)

The pilot trajectory needed very few coordinates. Inference subsequently ran with parameter values requiring additional threshold and dwell draws.

There is a second form of the defect. `SellkeChainBinomial` uses a Xoshiro RNG derived from the tape seed and replicate at `src/problem.jl:835`. It does not consume the Gaussian vector through the mapped draw interface. The census can see no offending coordinates because it sees no coordinate accesses.

Across 100 different Gaussian vectors, the aggregate chain-binomial example produced zero variance in terminal susceptible count. The analogous order-statistic simulations showed substantial variation.

**Impact**

The posterior can condition on a hidden random realization while appearing to integrate over the complete latent epidemic.

**Fix**

- Make unmapped coordinates a runtime error during exact Gaussian inference.
- Retain conditional fallback exclusively behind an explicit opt-in mode.
- Validate supplied dimensions against structural requirements before sampling.
- Whitelist solvers that consume the Gaussian random-coordinate interface.
- Reject reachable unbounded autonomous episode structures unless explicitly supported.
- Apply identical rules to continuous and discrete inference.

**Regression tests:** A low-transmission pilot followed by high-transmission proposals, an intentionally undersized latent vector, and an aggregate solver that ignores the Gaussian coordinates.

### B-H2. Centered and ASIS reconstruction guards do not establish an identical path

**Files**

- `src/inference_ncp.jl:1091–1167,1183–1188,1217–1237,1342–1348`
- `src/problem.jl:143,165–168,688–692`

**Root cause**

The direct keyword guard checks only the sampler's `kwargs`. `SellkeProblem` can already contain saved-output defaults.

I reproduced an inherited `saveat=[0.0,4.0]` configuration that entered centered inference and later failed with an expected five-event trajectory reconstructed as one event.

The replay verification is currently equivalent to

```julia
sol_re.n_events == sol_cur.n_events &&
sol_re.u[end] == sol_cur.u[end]
```

Distinct epidemic histories routinely satisfy those two conditions.

A different set of infection times can change the observation likelihood despite identical event counts and terminal compartments.

A related weakness is the test of autonomous parameter dependence using two randomly sampled prior values. That is a diagnostic, not a structural guarantee.

**Fix**

1. Resolve effective problem and solver options before entering the sampler.
2. Force complete event-time output internally or reject incompatible options.
3. Reconstruct from an event ledger with explicit reaction identity.
4. Compare event times, intermediate states, reaction IDs and observation likelihood with stated tolerances.
5. Symbolically establish that updated parameters affect only reconstructible driven hazards.

**Regression tests:** Problem-level `saveat`, identical terminal states with deliberately shifted infection times, and a parameter affecting both transmission and autonomous recovery.

### B-H3. Score gradients fail at support-changing parameter boundaries

**Files**

- `src/gradients.jl:266–279,300–334,371–415`
- `src/oracles.jl:113–127`

**Reproduction**

For a normalized SIR epidemic with \(S_0=9,I_0=1,\gamma=1,N=10,T=4\), I evaluated the derivative of expected secondary infections at \(\beta=0\).

| Method | Gradient |
|---|---:|
| `score_function_gradient` | 0 ± 0 |
| Exact CTMC sensitivity | 0.883515925… |
| Analytic right derivative | \(0.9(1-e^{-4})\) |

At zero transmission, no sampled path contains an infection event. The derivative nevertheless includes probability mass entering previously impossible paths.

**Root cause**

The likelihood-ratio estimator relies on local absolute continuity and appropriate differentiation under the expectation. Those conditions fail when a reaction enters the support at the parameter boundary.

The compensator's inclusion of positive derivatives at zero rates does not restore the missing boundary contribution.

**Fix**

- Reject support-changing score derivatives with a clear exception.
- Alternatively, dispatch to an appropriate generator, boundary, weak-derivative or auxiliary-path estimator.
- Mirror the more explicit boundary handling already present in `src/discrete_methods.jl:246–255`.

Also expose a tolerance or refinement mechanism for inhomogeneous compensator quadrature. The new GL4 implementation is a meaningful improvement, but a maximum panel width of 0.25 cannot resolve arbitrary time variation.

### B-H4. Deterministic noise indices are still non-injective and overflow

**File:** `src/noise.jl:549–567,582–619`

The special case for class-zero, first-step, sub-ID-zero addresses returns `lo` directly. Other addresses use nested Cantor pairing.

These two ranges overlap.

For example:

```julia
_det_draw_index(pack_entity_id(0, 5), 0, 1) == 5
_det_draw_index(pack_entity_id(1, 1), 0, 1) == 5
```

The collision occurs before prime-base selection. Consequently, two distinct entities can receive identical deterministic dwell quantiles in the same lane.

There is a much larger issue. Nested signed integer pairing grows approximately as the fourth power of the low entity index. The arithmetic overflows, and negative results collapse to index 1.

In a scan of 100,000 class-one packed entity IDs, **14,746 mapped to index 1**.

This can seriously distort finite-population stratification.

**Fix**

- Replace nested unchecked pairing with a bounded, checked mixed-radix layout or explicit per-class sequences.
- Keep founder and acquired-case address ranges disjoint.
- Use checked integer arithmetic for public dimension/index calculations.
- Reject unsupported address ranges instead of mapping them to an existing point.
- Preserve the new distinct prime-base assignments.

**Regression tests:** Exhaustive address uniqueness across representative classes, founders, stages and sub-IDs, including population sizes beyond 100,000.

### B-H5. Multi-hit final-size solver can silently return an unconverged non-root

**File:** `src/laplace.jl:680–703`

The revised solver uses monotone iteration from zero for non-completely-monotone maps, followed by a small local root-polishing bracket.

After 400 iterations, if the polish does not bracket a root, the implementation returns `h_lo`.

I constructed the following example:

- `MultiHitThreshold(Gamma(3,1))`
- \(s_0=0.9770200122667427\)
- \(i_0=1-s_0\)
- Transmission scale \(13.500135\)

The fixed-point equation is

\[
H=13.500135
\left[1-s_0e^{-H}(1+H+H^2/2)\right].
\]

| Quantity | Value |
|---|---:|
| Returned \(H\) | 0.4990998206 |
| Fixed-point residual | \(6.20637\times10^{-6}\) |
| Physical root | ≈ 13.49822207 |

The iteration stalls near the remnant of a saddle-node bifurcation. The actual low root has disappeared.

**Fix**

- Require an explicit convergence certificate and residual check.
- Locate turning points or use adaptive bracketing to identify the first physically reachable root.
- Detect near-tangent roots and folds.
- Raise a convergence exception if the requested root cannot be certified.

Extend `test/test_review_v8_regressions.jl:513` onward with examples immediately on both sides of a fold and at the tangency itself.

### B-H6. Cyclic Volterra stages can violate conservation substantially

**File:** `src/volterra_limits.jl:440–475,757–813`

The cyclic-stage handling uses a bounded number of fixed-point sweeps. Twelve iterations are insufficient for some accepted kernels.

**Reproduction**

- Initial state \((S,I,R)=(80,10,10)\)
- Transmission \(\beta=0.3\) with population normalization
- Autonomous cycle \(I\to R\to I\)
- Both dwell distributions `Gamma(2,0.001)`
- `dt=0.1`

At \(t=0.1\), the returned total population was

\[
79.866600264
\]

instead of 100.

The existing regression checks a considerably milder cycle.

The FCLT implementation also deserves review for same-step backward dependencies because its propagation order does not generally solve a cyclic instantaneous system.

**Fix**

For each strongly connected autonomous component:

- Solve the within-step renewal equations simultaneously.
- Alternatively, iterate to a measured residual with adaptive time-step refinement.
- Detect singular or unstable instantaneous mass recirculation.
- Reject unsupported cycles in the FCLT until the covariance propagation is consistent.

Population conservation should be checked independently of solver convergence.

### B-H7. `SellkeWaning` silently removes latent-stage dynamics

**Files**

- `src/waning.jl:535–575,593–598`
- `src/rare_events.jl:411–420`

The waning solver reuses `_extract_single_sir_params`, which is designed partly for time-free final-size calculations.

That helper adds individuals in deterministic precursor stages to the initial infectious population.

The reduction can be legitimate for an eligible eventual-size calculation. It is incorrect for a time-resolved SEIR trajectory.

**Reproduction**

- \(S_0=90,E_0=10,I_0=0,R_0=0\)
- Deterministic ten-day \(E\to I\) latency
- Continuous susceptibility recovery on `R`

`SellkeWaning` accepted the model and returned an initial infectious count of 10.

The intended model has zero infectious hosts throughout the first ten days.

The recovered-species check also accepts an absorbing compartment without fully establishing that it is the unique destination of the modeled infectious exit.

**Fix**

Implement a separate time-resolved SIR validator for `SellkeWaning` that checks the complete transition topology, kernel bindings and recovered compartment. Reject latent stages until their timing is represented explicitly.

### B-H8. Automatic SIR reductions accept networks that do not reproduce infectious individuals

**Files**

- `src/rare_events.jl:357–429,698–714`
- `src/deterministic.jl:190–258`

The reduction identifies an infectious source and tests hazard linearity numerically. It does not establish that every susceptible depletion produces a new individual entering the same infectious lifecycle.

I tested

```julia
β / N, S + I --> R + I
γ,     I --> R
```

with \(S_0=9,I_0=1,\beta=0.7,\gamma=0.3,N=10\).

This model consumes susceptible individuals without creating additional infectious individuals.

For at least five susceptible depletions, the exact probability is

\[
\prod_{j=5}^{9}\frac{0.07j}{0.3+0.07j}
\simeq 0.08594.
\]

The automatic rare-event reduction returned approximately **0.4896 ± 0.0101**.

The continuum reduction also increased infectious prevalence from 1 to approximately 1.2455, which is impossible under this reaction topology.

**Fix**

Validate the complete infection stoichiometry, infectious-stage entry, eventual exits, normalizer, seed policy and threshold law. Reuse structural proofs from the compiler where available.

For `rare_event_exceedance_posterior`, additionally establish that the integrated parameter scales only the intended pressure. A parameter that also changes infectious dwell distributions invalidates the simple conditional survival-function integration.

Two numeric probes cannot establish these structural properties generally.

---

## B.4 MEDIUM findings

### B-M1. Gaussian census can reject a valid final susceptible exhaustion

**Files:** `src/solvers/order_stat.jl:257–262`, `src/inference_ncp.jl:193–207,359–369`

The order-statistic solver draws the next threshold immediately after a driven event, even if that event exhausts the susceptible class.

With one susceptible and one infectious founder, I reproduced an otherwise valid model rejected by the new census for an unmapped `:q_ord` coordinate.

The unused draw is for spacing \(S_0+1\).

**Fix:** Defer the next spacing draw until it is needed or explicitly reserve and classify the terminal sentinel coordinate. Test complete susceptible exhaustion during the pilot trajectory.

### B-M2. Laplace-domain guards conflate numerical uncertainty and divergence

**File:** `src/laplace.jl:626–638,1044–1059,1079–1104`

Two remaining issues:

1. `herd_immunity_threshold` returns zero for \(R_0\le1\) before validating the initial susceptibility hazard.
2. The transform tail heuristic can return `Inf` for an analytically finite transform.

I reproduced the latter with

```julia
dwell_laplace(Weibull(1.1, 1.0), -1.2)
```

For Weibull shape greater than one, the super-exponential tail ensures the positive MGF is finite for every finite real argument.

The final-panel threshold at line 1102 detects unresolved tail mass. It cannot establish mathematical divergence.

**Fix:** Use known transform domains for recognized distributions, adaptive numerical error control for finite transforms, and a distinct convergence-failure result when the remaining integral cannot be resolved.

### B-M3. Observation time reconstruction silently changes irregular incidence intervals

**Files**

- `src/observations.jl:225–243,435–472,553–568`
- `src/inference_ncp.jl:767–779`
- `src/discrete_methods.jl:678` onward

`observe` returns incidence timestamps as the right endpoints of the supplied bins. `_resolve_obs_times` estimates the missing first left endpoint from the first gap between returned timestamps.

For original edges `[0,2,3]`, the following occurs:

```text
Original edges       [0, 2, 3]
Returned timestamps     [2, 3]
Reconstructed edges  [1, 2, 3]
```

The first likelihood contribution is evaluated over the wrong interval.

Also, `observe` validates `PrevalenceSurvey` species overrides, while the solution-based likelihood path does not perform the equivalent check.

Finally, incidence derived from a clipped net compartment change is valid only for the appropriate monotone observable. Vaccination, re-entry and multiple exits require explicit event counting.

**Fix:** Preserve full interval edges in the observation result, consume them directly, align survey validation and offer reaction-based incidence where net changes are ambiguous.

### B-M4. Counterfactual restart state does not preserve all realized histories

**Files**

- `src/sensitivity.jl:465–501,540–565,607–631`
- `src/problem.jl:332–345`

The reconstruction uses explicit founder ages if the problem contains `InitialHistory`. Otherwise, founders default to entering at the simulation start.

For `GrowthAge`, equilibrium initialization or sampled `AgeDensity`, the actual realized founder ages can therefore be lost.

Additional risks:

- `observed_sol(t_int)` uses saved trajectory points. A coarse saved grid can return a stale state even when a detailed event ledger exists.
- The continuation remake does not generally recover continuous-flow state from the intervention time.

**Fix:** Store realized founder ages and restart metadata, reconstruct the discrete state from the event ledger when necessary, preserve continuous state, or restrict exact retrospective conditioning to configurations whose state can be faithfully reconstructed.

### B-M5. Common tape does not always imply matching individual thresholds

**Files**

- `src/sensitivity.jl:396–405`
- `src/solvers/hybrid.jl:3691–3710`
- `src/solvers/individual.jl:650–671`

`compare_interventions` promotes the solver when interventions require hybrid dynamics.

A transfer intervention can additionally force per-agent representation in the intervention arm while the baseline remains eligible for aggregate order-statistic thresholds.

The baseline can consequently use `LANE_Q_ORD` while the alternative uses `LANE_Q_IND`.

Both marginal laws may remain correct. The advertised individual-level common-random-number interpretation is weaker than stated.

**Fix:** Resolve a common effective threshold representation for both arms whenever the requested coupling contract is individual or pathwise. Report the realized coupling contract in diagnostics.

### B-M6. Competing atomic autonomous exits use inconsistent tie semantics

**File:** `src/volterra_limits.jl:151–190`

A model with 100 initial infectious individuals and two competing deterministic exits,

```julia
~ Dirac(1.0), I --> R
~ Dirac(1.0), I --> D
```

produced approximately 50 recovered and 50 dead in the Volterra construction. The individual simulation used deterministic priority and produced 100 in one destination.

The discrepancy is caused by treating coincident point masses through a continuous-style competing-risk approximation.

Time-step refinement alone does not establish agreement for a shared atom.

**Fix:** Implement explicit atomic competing-risk probabilities consistent with simulator tie-breaking, or reject competing distributions with coincident atoms until such semantics are implemented.

### B-M7. QMC sample-size handling and uncertainty reporting are misleading

**File:** `src/deterministic.jl:303–325,348–359`

`qmc_ensemble` computes

```julia
m_per = M ÷ n_shifts
total = m_per * n_shifts
```

Consequently, requesting 130 trajectories with eight shifts runs 128.

The docstring additionally calls the estimated standard error exactly unbiased. The sample variance across independent shifts supports an unbiased variance estimate under the standard assumptions. Taking a square root generally introduces bias.

The internally computed VRF uses pooled QMC values as a proxy for plain Monte Carlo variance.

**Fix**

- Require divisibility or explicitly report the effective trajectory count.
- Document the variance estimator accurately.
- Label the Student-\(t\) interval as approximate.
- Identify the source of the Monte Carlo variance baseline in the VRF field.

---

## B.5 LOW findings

### B-L1. ESS labeling, short chains and solver keyword consistency

**Files:** `src/inference_ncp.jl:429–461,486,959,1040–1042`, `src/waning.jl:535–540,583–598`, `src/problem.jl:688–720`

The revised Geyer estimator correctly implements paired autocorrelations, positive-sequence truncation and monotone adjustment.

Remaining qualifications:

- The implementation examines a restricted lag range.
- Chains with four or five nonconstant draws receive full nominal ESS.
- ESS is capped at the sample count, suppressing the possibility of variance reduction from negative autocorrelation.
- SMC reports a shared particle-weight ESS through the same per-parameter reporting interface used for MCMC ESS.

These conventions can be reasonable if documented. Particle-weight ESS should have a separate label.

Separately, `SellkeWaning` accepts arbitrary `kwargs...` and uses its own noise/default handling. A replicate override can replace a specialized tape with ordinary `SellkeNoise`. Problem-level saved-output settings and unsupported keyword arguments should follow the common solve contract.

### B-L2. Packaging and registry readiness

**File:** `Project.toml:3,21–28,39–61`

The hard-dependency compatibility section is considerably cleaner. The duplicate standard-library concern has been addressed.

Remaining release tasks:

- The package version is `0.1.0-DEV`. Choose a conventional release version before registration. See the [General RegistryCI AutoMerge guidelines](https://juliaregistries.github.io/RegistryCI.jl/stable/guidelines/).
- Weak dependencies lack documented compatibility ranges.
- `Phylodynamics` and `ReproductiveNumbers` were absent by name from the available local General registry snapshot. This does not establish that their UUIDs are incorrect. Verify their authoritative source repositories, package identities and installation instructions.
- The test target covers only a subset of extension combinations.
- The Julia 1.10 minimum compatibility claim should be validated in a fresh environment with the actual dependency lower bounds.

I would treat these as release-readiness work. I found insufficient evidence to declare the weak-dependency configuration an unconditional registry rejection.

---

# Part C — Prioritized action plan

## P0 — Correctness blockers

Complete these before presenting the revised package as broadly validated for inference and research-grade numerical analysis.

| Priority | Action | Acceptance criterion |
|---|---|---|
| 1 | Enforce Gaussian coordinate completeness at runtime | Every unsupported draw either errors or uses an explicitly requested conditional mode. Aggregate RNG-only solvers are rejected. |
| 2 | Repair centered/ASIS reconstruction validation | Effective save-grid options are checked and complete event trajectories and likelihoods are replayed consistently. |
| 3 | Guard support-changing score derivatives | The zero-transmission benchmark returns the correct boundary derivative or an explicit unsupported-case exception. |
| 4 | Replace deterministic index pairing | No address collisions or overflow across the supported population and stage ranges. |
| 5 | Certify multi-hit physical roots | Near-fold benchmarks either find a valid smallest root or issue a convergence failure. |
| 6 | Repair cyclic Volterra propagation | Stiff-cycle mass conservation and convergence tests pass. Unsupported cycles fail explicitly. |
| 7 | Strengthen model-reduction proofs | Latent waning models and non-reproducing infection reactions are correctly represented or rejected. |
| 8 | Correct Vignette 08 | Both simulations initialize two infectious founders and zero environmental particles, with explicit assertions. |

## P1 — Statistical accuracy and vignette reliability

1. Preserve observation interval edges and realized restart histories.
2. Resolve common threshold representations for paired intervention simulations.
3. Correct competing deterministic-exit semantics.
4. Replace transform-tail heuristics that return false divergence.
5. Align QMC sample-count, variance and VRF reporting.
6. Correct the Vignette 28 experiment description and add analytic variance assertions.
7. Revise Vignettes 16, 21–23 and 25–26 to state precise estimator assumptions.
8. Add the controlled policy comparisons and explicit eligibility-window interpretation to Vignette 29.
9. Replace the manifest's unconditional exactness and unbiasedness claims with model-specific guarantees.

The most valuable executable documentation assertions would be:

| Vignette | Proposed invariant |
|---|---|
| 08 | Intended founder species and counts |
| 11 | Resource mixture identity over collapse and persistence |
| 14 | Fixed-denominator cavity probability against the CTMC oracle |
| 16 | Deterministic address uniqueness and convergence of moments |
| 21 | Exact active-age count and reconstructed state at intervention |
| 22 | Interior gradient agreement and boundary guard |
| 23 | Exact finite-population tail ratio and extreme log probability |
| 25 | Evidence stability across seeds and particle counts |
| 28 | Analytic persistent and stepwise coupling variances |
| 29 | Screening window closure, nested groups and the 30-secondary-case bound |

## P2 — Curriculum, attribution and release engineering

- Centralize bibliography metadata and fix the identified records.
- Add concise provenance sections to advanced method notebooks.
- Preserve the numbering and make Vignette 03 an optional mathematical route.
- Introduce Vignette 29 as an applied continuous-time capstone.
- Consolidate the duplicated damselfly motivation.
- Add semantic vignette verification alongside Quarto rendering.
- Exercise all optional extensions in dedicated CI environments.
- Perform clean Julia 1.10 and current stable-version installation tests.
- Prepare the registration version and compatibility policy.

---

## Final assessment

The strongest parts of this revision are the independent finite-state oracles, the corrected cavity experiment, the conditional rare-event calculation, the clearer history-conditioned counterfactual interpretation, and the repaired screening-clock and nested-facility examples.

The most significant architectural concern is **validation of mathematical preconditions**. Several algorithms are correct for a narrower family than the public interfaces currently accept. Structural validation and explicit unsupported-case rejection will deliver more value at this stage than adding additional modeling features.

The test suite's **32,912 passing checks** provide a strong foundation for that work. The counterexamples above should become targeted Round 9 regressions.

**Recommendation:** Proceed with a focused correctness revision, preserve the current curriculum structure, and defer broad release claims until the P0 findings are resolved. No repository files were changed during this review.
