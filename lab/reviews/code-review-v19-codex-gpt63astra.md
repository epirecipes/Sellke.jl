## Shared Diff Audit (HEAD 224b001)

**Verdict — convergence has not been reached.** Round 18 introduces several reproducible regressions, including incorrect likelihoods, biased gradients, a practically nonterminating prior sampler, and incorrect probability transforms.

- **Commit verified** — `224b0016f7fb148fd469b5f0e2f6c5a64989a19f`
- **Environment** — Julia 1.13.4, ForwardDiff 1.5.0. Confirmed `Dual(1.0, 1.0) > 1.0`.
- **Coverage** — inspected all 26 changed `src/` and `ext/` files and audited the 11 assigned Slice C files. Searched across the source tree for sibling implementations.
- **Verification** — targeted Julia probes, analytic comparisons, equivalent-distribution comparisons, and exact CTMC oracle checks. I did not rerun the complete regression suite.
- **Workspace** — read-only audit. No project files modified.

The findings below consolidate shared-diff regressions and Slice C findings by underlying defect. Round 18 identifiers are included where applicable. Internal helper probes are identified explicitly to distinguish them from end-to-end reproductions.

| Severity | Grouped findings |
|---|---:|
| Critical | 0 |
| High | 9 |
| Medium | 11 |
| Low | 3 |
| Doc | 3 |

## Critical

None.

## High

### H1. Sampled reaction identities are still discarded by likelihoods, gradients, and residual diagnostics

**Round 18-H3 missed siblings.**

The new reaction-selection logic records the actual reaction within a same-net outcome group. Downstream consumers retain the previous assumption that the recorded reaction is merely a representative.

**Affected sites**

- Sampling — `src/solvers/individual.jl:84-94,1650-1660`, `src/solvers/order_stat.jl:289-291`, `src/solvers/discrete.jl:1356-1357,1502-1503`, `src/solvers/hybrid.jl:2985-2995`.
- Likelihoods — `src/diagnostics.jl:350-378,398-406,1860-1894,2009-2024`.
- Scores — `src/gradients.jl:427-436,467-475,540-546`.
- Residuals — `src/diagnostics.jl:165-174,226-229`.

**Reproduction.** Two reactions `b1, X + Y --> 2Y` and `b2, X + Y --> 2Y`, initial `X=Y=1`, rates both 1, horizon 10, `SellkeIndividual()` with saved events.

The simulated event was reaction 2 at `1.4780692257117214`. Rescoring under `b1=2, b2=0` produced:

| API | Observed | Correct |
|---|---:|---:|
| `loglikelihood_jump_path` | −2.2629912708634974 | `-Inf` |
| `loglikelihood_sellke_path` | −2.2629912708634974 | `-Inf` |

The recorded reaction has zero probability under the evaluated parameter map. Summation is appropriate for explicitly requested net-jump likelihoods.

The gradient consequence is independently measurable. With `f(sol) = Float64(1 in sol.events.reaction_ids)`, 10,000 replicates and seed 1, `score_function_gradient` returned approximately **−0.000627 ± 0.0025**. The analytic derivative is **0.25000001**, from differentiating

\[
\frac{b_1}{b_1+b_2}(1-e^{-10(b_1+b_2)}).
\]

For residuals, combining infection `X+Y→2Y` at rate 1 and external `X→Y` at rate 9 produced a recorded external exit at `0.2956138451423443`. `sellke_residuals` returned an uncensored residual `2.956138451423443`. The infection-only residual should be censored at `0.2956138451423443`.

### H2. Right-censored autonomous likelihood double-counts endpoint atoms

**Round 18-L2 regression.**

`src/diagnostics.jl:755-756,1738-1742,1752-1753,1770-1776,2100-2113`.

The competing, branching, and composite censoring paths now use inclusive survival when the horizon coincides with an atom. The simulator processes events occurring at the horizon, as seen in `src/solvers/individual.jl:1351,1467`.

**Reproduction.** One occupant, `Poisson(2)` autonomous dwell, `X→Y`, horizon `[0,1]`.

| Outcome | Seed | Observed log-likelihood | Correct |
|---|---:|---:|---:|
| Exit at exactly 1 | 4 | −1.3068528194400546 | Same |
| No exit | 6 | −0.14541345786885906 | −0.5208858076643444 |

The no-exit likelihood uses \(P(D\ge1)\) instead of \(P(D>1)\). Including the zero-time outcome, the implied probabilities sum to **1.2706705665**.

The tolerance also creates false atom matches at tiny scales. `_score_autonomous_censored` with competing `Dirac(1e-18)` and censoring age `1e-16` returned `0.0` instead of `-Inf`.

### H3. Affine prior interval inversion can effectively hang and mishandles fractional Dirac support

**Round 18-H11 regression.**

`src/solvers/final_size.jl:1416-1461,1463-1479,1636`.

The new boundary correction walks adjacent floating-point values until the forward affine transformation crosses the interval boundary.

```julia
d = LocationScale(1., 1., censored(Poisson(1.), 0, 2))
Sellke._prior_interval_mass_and_sample(d, 1., 4., .5)
```

This stalled until interrupted. The interruption stack identified **line 1450**.

Here `lo_s=0`, and `1 + prevfloat(0.)` rounds to `1`. The loop must traverse approximately \(4.36\times10^{18}\) floating-point values before reaching the rounding boundary near `-2^-54`.

The control interval `[0,4)` returned `(1.0, 2.0)` immediately. `[1,4)` contains the same prior support and should yield the same result.

The corresponding lower/upper and reversed-affine loops have the same unbounded-walk mechanism at lines `1447-1458,1465-1476`.

The integer-support dispatch also incorrectly includes fractional Dirac atoms:

```julia
d = LocationScale(1., 1., Dirac(.25))
Sellke._prior_interval_mass_and_sample(d, 1.1, 1.5, .3)
```

Observed `(0.0, NaN)`. Correct `(1.0, 1.25)`.

### H4. AD survival and censoring calculations return incorrect primal likelihoods and derivatives

**Round 18 discrete and wrapped-distribution AD changes.**

`src/diagnostics.jl:799-813,820-837,924,1032-1060,1132-1155,1163-1203,1280`; related endpoint PMF logic in `src/observations.jl:450-463`.

Using `D = ForwardDiff.Dual`, the following helper probes fail:

| Input to `_logccdf_ad` | Observed `(value, derivative)` | Correct |
|---|---|---|
| `Poisson(D(1e6,1.)), 1000000.5` | `(-1.85944233, 0.000198315)` | primal `-0.693679245` |
| `NegativeBinomial(1.,D(.5,1.)), 100.5` | `(-Inf, 0)` | `(-70.00786524, -202)` |
| `NegativeBinomial(1.,D(1.,-1.)), 1.` | `(0, 0)` | primal `-Inf` |
| `Binomial(3,D(1.,-1.)), 1.` | `(0, -3)` | `(0, 0)` |

Mechanisms:

- Poisson upper-tail recurrence silently terminates after 400 terms before convergence.
- Negative binomial computes a small upper tail by complementing a rounded lower tail. At `p=1`, the zero-count summand additionally encounters `0*log(0)`.
- Binomial summation drops zero-primal terms whose derivatives contribute at the boundary. The exact survival polynomial is \(3p^2-2p^3\).

The continuous wrapper sibling also fails:

```julia
x = exp(-10.)
d = censored(LogNormal(D(0.,1.),1.), x, nothing)
Sellke._logpdf_ad(d, x)
```

Observed `Dual(-Inf,0.0)`. The identical Float64 calculation gives **−53.23128515051248**. `_logcdf_inclusive_ad` complements a log-survival already rounded to zero, losing the left-tail probability.

These defects directly affect parameter-dependent autonomous likelihood scoring.

### H5. Integer-lattice dwell Laplace transforms silently discard substantial probability mass

**Round 18-M5/M6 regression.**

`src/laplace.jl:1826-1828,1961,1981-2013`.

The generic integer-lattice summation returns its partial result after 100,001 terms whether or not the remaining tail is negligible. The new censored dispatch reaches this branch even for an identity censor.

```julia
p = s = 1e-6
d = Geometric(p)
```

| Distribution | Observed `dwell_laplace` | Correct |
|---|---:|---:|
| `d` | 0.5000003750001146 | Same |
| `censored(d,0,nothing)` | 0.09063553063600702 | 0.5000003750001146 |
| `truncated(d,1,nothing)` | 0.09063544000052261 | ≈0.499999875 |

The last reference follows directly from geometric memorylessness. The error exceeds 80% and produces no warning.

### H6. Inverse-survival fallback returns values outside the distribution's support

**Round 18 inverse-CDF changes.**

Root causes in `src/distributions.jl:599-641,1856-1860,1878-1890,1948-1964,2001-2017,2050-2068`.

The root bracket excludes negative support, the midpoint can overflow, and both the stopping tolerance and atom snapping impose an absolute unit-scale floor.

**Reproduction.** Equal-weight mixtures of two Dirac atoms, evaluated by `_safe_quantile` at probabilities `.2` and `.8`.

| Support | Observed quantiles | Correct |
|---|---|---|
| `[-2.5,-1.5]` | `[-.75,-.75]` | `[-2.5,-1.5]` |
| `[1e-18,2e-18]` | `[1e-18,1e-18]` | `[1e-18,2e-18]` |
| `[1e308,1.5e308]` | `[Inf,Inf]` | `[1e308,1.5e308]` |

This affects valid nonnegative dwells through nesting:

```julia
d = LocationScale(1., 1., MixtureModel([Dirac(-.75), Dirac(-.25)]))
Sellke._inv_dwell(d, -log(.8), .2)
```

Observed **0.875**, outside the support `{0.25,0.75}`.

There is also an exact-boundary inversion inconsistency. A `DiscreteNonParametric([.25,.75],[.5,.5])` median is `.25`. Wrapping it in `truncated(d,0.,1.)` changes the result to `.75` because the descending survival accumulation uses `>=` at line 1961.

**Affected consumers**

- `src/noise.jl:264-292,880`
- `src/distributions.jl:1791,1834,1852,2362`
- `src/sensitivity.jl:211-212`
- `src/lowrank_epn.jl:517-518`
- `src/laplace.jl:1882,1901-1903,2025,2070-2072`
- `src/solvers/hybrid.jl:3921`
- `src/solvers/final_size.jl:1378,1514,1562,1568`

### H7. Grouped reaction selection lacks complete Gaussian-noise and Sobol coverage

**Round 18-H3 missed siblings.**

`src/inference_ncp.jl:134-151,264-274,456-460`, `src/sensitivity.jl:88-96,171-172`, and the reaction-selection sites listed in H1.

The new within-outcome categorical draw uses `sub_id=2` and `step=out_idx`. Gaussian dimensions still bound the step by the number of autonomous stages.

**Gaussian reproduction.** Three reactions of rates `1,5,5`, with outcomes `X+Y→2Y`, `X+Y→Y+Z`, `X+Y→Y+Z`, initial `(1,1,0)`, combined grouping.

`gaussian_noise_dim` returned `n_stages=1`, `total_dim=9`. Running with `GaussianSellkeNoise(zeros(9), dims; strict=true)` failed on the unmapped `:branch` coordinate `sub=2, step=2`. Non-strict mode falls back outside the supplied Gaussian vector.

**Sobol reproduction.** For the two-reaction model in H1, automatic lane selection omitted `:branch` because the group has only one distinct net outcome. Using reaction identity as the output with 128 samples produced variance approximately `0.2507`, while both reported total indices were zero.

The omitted branch lane supplies essentially all the output variance.

### H8. Infectivity subtraction can erase a remaining infectious occupant

**Round 18-H12 incomplete cancellation repair.**

`src/solvers/individual.jl:104-105` recomputes a suspiciously small positive remainder, but skips recomputation when cancellation rounds the remainder to exactly zero.

A direct probe with previous weights `1e18` and `1`, removing `1e18` while one occupant remains, returned `[0.0]` instead of `[1.0]`.

**Affected shared-helper callers**

- `src/solvers/individual.jl:1571,1734`
- `src/solvers/order_stat.jl:336`
- `src/solvers/hybrid.jl:864,883,2959,3154`
- `src/solvers/discrete.jl:696,730,939,1311,1457,1586`

**Independent subtraction implementations**

- `src/solvers/network.jl:387,405-406,561,1261-1284`
- `src/solvers/discrete.jl:3715-3738,3990-4013,4163-4186`
- `src/gradients.jl:980,1073,1081,1196`

The gradient-side implementation has a public reproduction. Set `W[3,:]=[1e18,1.,0.]`, all other weights zero, `γ=[1e25,0.,0.]`, initial infected `[1,2]`, horizon 1.

`network_sir_cavity_exact` with 20 replicates returned node 3 cavity probability approximately **1.05e-7**. Node 2 alone supplies permanent unit infection pressure, so the probability must be at least **0.63212056**.

### H9. Competing-clock quadrature silently returns an invalid all-zero distribution at small scales

`src/distributions.jl:1400,1419,1430-1436,1456,1496-1502,1526`.

The knot deduplication threshold adds an absolute `1e-15`. Legitimate quantile knots below this scale are discarded, leaving quadrature unable to resolve the winning distribution.

```julia
surrogate_rates_competing([Gamma(2.,1e-18), Dirac(1.)])
```

Observed:

```julia
(rates = [0.0, 0.0], probs = [0.0, 0.0], mean_min = 0.0)
```

Correct to Float64 precision:

```julia
(rates = [5e17, 0.0], probs = [1.0, 0.0], mean_min = 2e-18)
```

The same probe at `1e-12` correctly returned mean approximately `2e-12` and winning probability 1. The `1e-310` case also returned all zeros.

## Medium

### M1. Affine atom recognition is inconsistent across survival, mass, and carry calculations

**Round 18-M4 missed siblings.**

`src/distributions.jl:543-595,629,659-661,750-754,838-840,900-904,949-982,1796-1805,2267`.

Two independently reproduced failures:

- `_safe_ccdf(LocationScale(0.,1e-18,Bernoulli()), .75e-18)` returned `0.0` instead of `0.5`. The `eps(max(...,1.0))` tolerance moves the query onto the next atom.
- For `LocationScale(1.,.1,censored(Exponential(),.2,1.3))` at `1.13`, `_atom_prob_comp` and `_surv_inclusive_comp` both returned zero. The censored upper atom has mass `exp(-1.3) ≈ 0.272531793`. The atom-mass path reverses the affine transformation without the wrapper-aware snapping performed by the survival path.

Affected Volterra consumers include `src/volterra_limits.jl:168-172,201-205,292,340-347`.

### M2. Conditional residual sampling incorrectly assumes integer support and validates inner affine draws prematurely

`src/distributions.jl:2204-2206,2267-2274,2338-2360`, `src/noise.jl:264-292`.

With `SellkeNoise(1,1)`, `LANE_DWELL`, entity `UInt64(1)`, sub-ID 0 and step 1:

```julia
d = truncated(censored(
    DiscreteNonParametric([.25,.75],[.5,.5]), .1, .8), 0., .8)
```

At age `.5`, `sample_conditional_residual` returned `.5`, implying total duration `1.0`. The only possible residual is `.25`.

The noninteger-discrete special case omits `Censored`, allowing generic integer rounding.

A second probe with `LocationScale(2.,1.,Dirac(-1.))` at age `.5` threw `DomainError` on the negative inner draw. Its transformed dwell is deterministically 1, so the correct residual is `.5`.

### M3. Infinite-horizon likelihood treats sufficiently small positive hazards as zero

`src/diagnostics.jl:2079-2094`. Compare the correct jump-path checks at `src/diagnostics.jl:430-438,479-487`.

Simulate a single `X+Y→2Y` reaction with `X=Y=1`, `β=0`, horizon `(0,Inf)`, and no events. Rescore under `β=1e-15`.

- `loglikelihood_sellke_path` returned `0.0`.
- `loglikelihood_jump_path` returned `-Inf`.

Any constant positive hazard integrates to infinity over an infinite horizon. The `1e-12` absolute cutoff incorrectly assigns probability one to an impossible path.

### M4. Symbolic branch-surrogate expressions reintroduce overflow

**Round 18-H9 missed symbolic sibling.**

`src/dsl.jl:1299-1308`.

For an `@branch X` with weights `w1=w2=1e308` and exponential means 1 and 2, the generated first hazard simplifies to `1/(1+(2w2)/w1)`.

Evaluating the generated propensity function returned **`[0.0, 1/3]`**. Both rates should be `1/3`.

With equal unit weights and both means `1e308`, the symbolic rates were both zero. `surrogate_rates_branching` correctly produced `5e-309` for each.

The symbolic reassociation defeats the numerical normalization in the direct implementation.

### M5. Discrete SIR oracle, gradient, coverage, and fluctuation formulas overflow before scaling

`src/discrete_methods.jl:109-111,283,289,372,375,408,427-428,774,838-848`.

`build_discrete_sir_oracle(1,2,1e308,0.; dt=1e-308)` followed by one-step propagation returned expected susceptible count **0**. The correct expectation is `exp(-2/3) ≈ 0.513417119`.

The expression `β*i*dt/N` overflows at its first multiplication. The gradient and DKW-coverage simulations repeat this expression.

Separately, `discrete_fluctuation_covariance(.5,.5,1e308,1.,1; dt=2.)` produced eight NaNs in the second covariance matrix. `β*dt*surv_p` evaluates as `Inf*0` although the limiting derivative is zero.

### M6. Laplace susceptibility maps have representable results lost to intermediate overflow

`src/laplace.jl:297,323,385,395,409,468,476,493-494,563,584-585,605-607,665,686,694,704,821-830,854-866,906-911,931-933`.

For `GammaFrailty(1e-310)`, `TweedieFrailty(0.,1e-310)` and continuous `BivariateTraitLaplace(; sus_shape=1e-310,corr=0.)` at `H=1`:

- Survival returned zero. BigFloat evaluation rounds to 1.
- Remaining susceptibility variance returned NaN. The correct result is approximately `1e-310`.
- The bivariate infectivity derivative also returned NaN.

The shared mechanism forms `H/k` or `1/k` before combining the factors.

The discrete hazard sibling fails even with a deterministic support value. At `H=1e308`, both `DegreePGF(DiscreteNonParametric([2],[1.]))` and `BivariateTraitLaplace([1.],[2.],[1.])` returned effective hazard zero instead of 2. All absolute log weights overflow before the maximum shift.

### M7. Negative-binomial Laplace formulas and exact Ball oracle lose tiny success probabilities

`src/laplace.jl:344-345,433-434,520-521,627-628,1635-1636`, `src/oracles.jl:684-692,734-749`.

Set `p=s=1e-310`.

- `dwell_laplace(NegativeBinomial(1.,p),s)` returned `0.0`. Equivalent `Geometric(p)` returned `0.5`.
- Negative-binomial `DegreePGF` survival at zero returned NaN instead of 1.
- Its excess-degree PGF at `s` returned zero instead of approximately `.25`.

The odds ratio `(1-p)/p` overflows before multiplying by `-expm1(-s)`.

The exact oracle has a related cancellation failure. For both distributions, `ball_final_size_exact(1,1,2e-310,2.,d)` threw numerical instability with `sum=NaN` at default 512-bit precision. At 2048 bits the geometric result was `[0.5,0.5]`.

The oracle forms `1-(1-p)*exp(-θ)`, losing both small differences at default precision.

### M8. Rare-event estimators overflow cumulative dwell duration before applying β/N

`src/rare_events.jl:701,707,739-755,776-803,822-839,896-920`.

```julia
d = DiscreteNonParametric([1e308], [1.])
rare_event_final_size(1,2,1e-308,d,1; n_samples=50)
```

All four methods returned probability **1.0**:

- `:rb_esscher`
- `:rb_plain`
- `:stopping_is`
- `:naive_mc`

The equivalent `Dirac(1e308)` Rao–Blackwell fast path correctly returned **0.4865828809674**, matching \(1-e^{-2/3}\).

The general implementations accumulate `1e308 + 1e308 = Inf` before scaling. The posterior exceedance implementation also returned 1 with deterministic dwell and β priors.

### M9. Reciprocal-scale overflow breaks Euler–Lotka initialization, truncated transforms, and importance sampling

`src/distributions.jl:2742-2743,2856`, `src/laplace.jl:1939-1957`, `src/rare_events.jl:202-210,229-236,253,258`.

At exponential scale `1e-310`:

| Probe | Observed | Correct |
|---|---:|---:|
| `_sample_euler_lotka_single`, equilibrium, seed `(1,1)` | 0 | `1.7845972474164e-311` |
| `_integrate_exp_surv`, growth rate 1 | 0 | ≈`1e-310` |
| `dwell_laplace(truncated(d,1e-310,nothing),1e308)` | NaN | `exp(-.01)/1.01` |

Explicit rare-event tilt `1e308` threw `DomainError` for both `Exponential(1e-310)` and `Gamma(2.,1e-310)` because the tilted scale became zero.

Direct `_log_dwell_lr` probes with original scale `1e-310`, tilted scale `2e-310` and observation `1e-310` returned NaN for both families. Their exact log ratios are `log(2)-.5` and `2log(2)-.5`.

### M10. Low-rank infection decisions fail when intermediate coordinates overflow

`src/experimental.jl:72,87,97`, `src/lowrank_epn.jl:191,267,283-284,301,318`.

Use two nodes, one factor, susceptibility loadings `[0;1e-310]`, infectivity loadings `[1e308;0]`, founder `[1]`, default noise.

With `Dirac(2.)`, node 2's threshold was `0.41710361678126595`. Its actual pressure is `.02`. `lowrank_final_size` returned one secondary infection with infinite hazard coordinate, while the single-threshold simulator correctly returned zero.

The channel implementation has the complementary failure. With `Dirac(1000.)` and horizon 1000, the channel threshold was approximately `2.79128` against actual pressure 10. Dividing the threshold by `1e-310` overflowed, and the simulator returned zero secondary infections.

### M11. Generic-Real observation and susceptibility calculations narrow parameters or compare Dual perturbations

**Affected observation sites**

`src/observations.jl:440,444-462,501,552,573-590,763,773,809-814`; narrowing helper `src/distributions.jl:205-211`.

| Probe | Observed | Correct |
|---|---|---|
| `BinomialReporting(.5)`, signal `[D(1.,-1.)]`, observation `[1]` | `-Inf` | primal `-log(2)` |
| `BinomialReporting(1-big"1e-30")`, `[1]`, `[0]` | `-Inf` | ≈−69.07755 |
| `_logpmf_poisson(1,big"1e-500")` | `-Inf` | ≈−1151.29255 |
| `_logpmf_negbin_mean_disp(1.,big"1e-500",big"16.0")` | `-Inf` | finite |
| `NegativeBinomialReporting(1.,16.)`, `[1e-310]`, `[1e18]` | `-Inf` | ≈−7.16574e20 |

The first case compares `y > n` before removing the Dual tangent. The BigFloat cases narrow valid interior parameters onto boundaries. The final case underflows the scaled mean inside the logarithm.

Additionally, `PoissonReporting(1e308)` and `NegativeBinomialReporting(1e308,1.)` with signal `[2.]`, observation `[1]`, returned NaN after mean multiplication overflow. The negative-binomial log-likelihood remains finite at approximately −709.889.

**Affected susceptibility siblings**

`src/laplace.jl:370-371,715-717,731-734,792-794,815-821,990,1012,1041`.

With `H=.5`, both `effective_hazard` and `remaining_susceptibility_var` threw `MethodError(Float64, Dual(...))` for:

```julia
DegreePGF(Binomial(3,D(.3,1.)))
DegreePGF(DiscreteNonParametric([1,2],[D(.3,1.),D(.7,-1.)]))
```

`MultiHitThreshold(Exponential(D(1.,1.)))` likewise failed in survival and effective hazard. `MultiHitThreshold(Weibull(D(2.,1.),1.))` additionally failed in remaining variance.

## Low

### L1. Parameter constructors accept zero-primal Dual parameters and overflow CV conversions

`src/distributions.jl:187-190,200-202,298-303,313-315,3192`, `src/laplace.jl:41,58`.

`GammaFrailty(D(0.,1.))` and `InverseGaussianFrailty(D(0.,1.))` accepted zero-primal parameters. The corresponding `gamma_mean_cv` and `lognormal_mean_cv` mean checks also accepted them, yielding respectively a zero-primal scale and `Dual(-Inf,Inf)` location.

Independent arithmetic failures:

- `gamma_mean_cv(1,5_000_000_000)` produced scale approximately `6.5532559e18` instead of `2.5e19` through integer multiplication overflow.
- `gamma_mean_cv(1e-310,1e155)` threw on zero shape although the correct shape is approximately `1e-310` and scale approximately 1.
- `lognormal_mean_cv(1.,1e308)` produced `LogNormal(-Inf,Inf)` despite finite transformed parameters.

### L2. Unchecked integer conversion and multiplication cause exceptions or negative second moments

`src/diagnostics.jl:1136,1160,1168,1188`, `src/laplace.jl:528,547`, `src/discrete_methods.jl:743`.

- `_logccdf_ad(d,1e20)` raised `InexactError` for `Poisson(1.)`, `Geometric(.1)`, `Binomial(100,.3)` and `NegativeBinomial(1.,.5)`. Each converts the argument with `floor(Int,...)` before handling large support values.
- `_survival_laplace_d2` at zero returned **−2.4467440737095516e18** for both deterministic `Binomial(4_000_000_000,1.)` and `DiscreteNonParametric([4_000_000_000],[1.])` degree distributions. The correct second moment is positive `1.6e19`. Integer squaring overflows.
- `discrete_dkw_band(100; alpha=big"1e-500")` returned `Inf` instead of `2.399985097534548` because `alpha` is narrowed before taking its logarithm.

### L3. Chain-binomial conversion silently ignores stored unsupported save options

**Round 18 converter-guard missed sibling.**

`src/convert.jl:2348,2400-2405`.

```julia
dp = DiscreteProblem(prob;
    save_events=true,
    save_transmission_tree=true)
solve(dp, SellkeChainBinomial())
```

The solve returned `Success` without an event ledger.

The new rejection guard examines solve-time `kwargs` only. The constructor stores the unsupported options in `dprob.kwargs`, which the solver already consults for other settings such as `saveat` and `dt`.

## Doc

### D1. Two public docstrings became attached to different functions

`src/distributions.jl:428-436,457`, `src/laplace.jl:836-844,869`.

Julia documentation lookup confirmed missing public documentation for `surrogate_rates_branching` and `remaining_susceptibility_var`. The inserted definitions attached their docstrings to `_normalize_weights_safe` and `effective_hazard`, respectively.

### D2. JumpProcesses error recommends an unsupported transmission-tree solver

`ext/SellkeJumpProcessesExt.jl:231-234`, `src/problem.jl:794-796`.

The new error recommends `SellkeHybrid()` for unsupported event or transmission-tree requests. Hybrid explicitly rejects `save_transmission_tree=true`.

### D3. Score-function documentation describes a biased baseline as unbiased

`src/gradients.jl:272-278,550-555`.

The public docstring states that subtracting the ordinary sample mean preserves unbiasedness. A same-sample baseline introduces the factor `(n-1)/n`. The implementation correctly uses a leave-one-out baseline, which the documentation should describe.

## Verified Clean Files / Subsystems

**No entire Slice C file can be certified clean in this round.** All eleven contain either a confirmed defect or a consumer directly affected by one of the grouped findings.

The following shared-diff files had no additional confirmed correctness findings within the reviewed changes:

- `ext/SellkePDMPExt.jl`
- `src/adapter.jl`
- `src/classify.jl`
- `src/deterministic.jl`
- `src/solvers/rtc.jl`
- `src/waning.jl`

Specific successful cross-checks:

- **CTMC oracle and sensitivity.** For H1's two-reaction model at time 1, matrix exponentiation returned `[0.13533528323661267, 0.8646647167633873]`, uniformization returned `[0.13533528323661353, 0.8646647167633865]`, and the analytic sensitivity was reproduced to floating-point precision.
- **Ordinary-scale discrete AD.** Geometric and shape-one negative-binomial log-survival at `p=.1`, `x=10` agreed in both primal and derivative.
- **Direct branching normalization.** The numerical branch-surrogate implementation preserved finite subnormal rates in the extreme-scale case that fails in the symbolic implementation.
- **Ordinary-scale competing quadrature.** The Gamma/Dirac control at `1e-12` reproduced its analytic mean and winning probabilities.

These clean results apply to the tested paths and reviewed changes. They do not establish exhaustive correctness of the surrounding subsystems.

## Performance Inefficiencies (Non-Bug)

1. **Per-event categorical weight allocation.** `src/solvers/individual.jl:87-94`, `src/solvers/hybrid.jl:2986-2995`, `src/noise.jl:331-361`. Grouped reaction selection computes the total, allocates a fresh weights vector, and enters another categorical scan. A reusable buffer or direct weighted-index selection would eliminate recurring allocations.

2. **Materialized AD discrete-tail sums.** `src/diagnostics.jl:1175-1182,1194-1203`. Binomial and negative-binomial survival calculations allocate vectors proportional to `n-k` and `k`, respectively, followed by additional primal extraction. Streaming recurrences would reduce memory demand. The numerical correctness defects in these branches are reported separately in H4.

**Recommended first fixes — H1, H2, H3, and H4.** These include failures at ordinary parameter values, incorrect statistical inference, and a practically nonterminating computation. They should be resolved before declaring another convergence candidate.