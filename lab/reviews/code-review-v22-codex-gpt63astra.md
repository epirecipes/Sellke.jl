# Round 22 correctness audit — Sellke.jl

**Commit:** `ecac7afa3d37308af6f8594d31fdba1eb2de4abe`  
**Runtime:** Julia 1.13.4, ForwardDiff 1.5.0  
**Scope:** Shared Round 21 diff and all 11 Slice C files

## 1. Executive summary

| Severity | Verified findings |
|---|---:|
| Critical | 0 |
| High | 5 |
| Medium | 31 |
| Low | 8 |
| Doc | 0 |
| **Total** | **44** |

**Round 21 verdict — FAIL.** I confirmed eight regressions against the parent implementation. The existing Round 21 regression suite nevertheless passed **88/88 tests**.

| Regression | ID |
|---|---|
| Censored affine distribution acquires excess probability mass | X22-H1 |
| Binomial PGF loses small hazards and derivatives | X22-M1 |
| Discrete frailty derivatives artificially capped | X22-M2 |
| Censored mixture loses a positive atom | X22-M3 |
| QMC mean overflows on opposite-sign finite observations | X22-M4 |
| Fenwick rescaling permanently destroys small weights | X22-M5 |
| Scaled division overflows a finite dual derivative | X22-M6 |
| Largest representable integer populations rejected | X22-L1 |

One additional changed calculation, X22-M7, worsens an existing gamma Hessian error. I excluded it from the eight newly introduced regressions.

I inspected the complete `git show ecac7af -- src ext` diff and reviewed all 11 assigned source files. Every finding below was reproduced live. Parent comparisons used the parent source loaded in memory without changing the checkout.

The optional PDMP dependency was unavailable through the pinned project environment. I exercised its changed callbacks in isolation, including augmented continuous-state vectors, but did not perform an end-to-end PDMP solve. The JumpProcesses-dependent regression tests ran using its installed package UUID.

No repository files were modified.

## 2. Verified findings

### Reproduction setup

All snippets below use the following common setup, executed with `/Users/sdwfrost/.juliaup/bin/julia --project=.`.

```julia
using Sellke, Distributions, Catalyst, SciMLBase

const S = Sellke
const E = S.Experimental
const F = Base.require(Base.PkgId(
    Base.UUID("f6369f11-7733-5829-9624-2563aa707210"),
    "ForwardDiff"
))

rn = @reaction_network begin
    k, A --> B
end

pr = SellkeProblem(rn, [:A=>1, :B=>0], (0.,1.), [:k=>1.])

rd = @reaction_network begin
    k, A --> B
    k, A --> C
end
```

Internal helper reproducers are identified by their `S._` prefix. Severity reflects numerical impact, public reachability, and the extremity of inputs required.

### High severity

#### X22-H1 — Censored affine distribution has total atom mass 1.5

**Round 21 regression.** `src/distributions.jl:587–596, 835–837, 857–866, 995–1004, 1147–1151`

```julia
da = Distributions.AffineDistribution(1., 1., Binomial(1,.5))
lo = prevfloat(2.)
dca = censored(da; lower=lo)

(S._atom_prob_comp(dca,lo), S._atom_prob_comp(dca,2.))
```

**Observed:** `(1.0, 0.5)`  
**Expected:** `(0.5, 0.5)` — also the parent result.

A related competing-risk calculation exposes the same erroneous boundary classification.

```julia
S.surrogate_rates_competing(
    UnivariateDistribution[da, Dirac(lo)]
).probs
```

Observed `[1.0, 0.0]`, expected `[0.5, 0.5]`.

**Cause and fix.** The new lower-bound calculation uses `_safe_cdf`, whose affine inverse snaps a point strictly below an atom onto that atom. Preserve the strict ordering of the forward-transformed lattice points. Require forward-image equality for exact atom membership and direction-aware adjustment for CDF queries.

#### X22-H2 — Infinite competing-risk mean reported as finite

`src/distributions.jl:1528–1548, 1573–1582`

```julia
S.surrogate_rates_competing([Pareto(.4), Pareto(.4)])
```

**Observed:**

```julia
mean_min = 4.965059108137569e6
rates = [1.0070373566762102e-7, 1.0070373566762102e-7]
```

**Expected:** `mean_min = Inf`, `rates = [0., 0.]`.

The minimum has survival \(t^{-0.8}\) for \(t\ge1\). Its mean diverges.

**Cause and fix.** Finite adaptive quadrature on the transformed infinite interval silently approximates a divergent integral. Detect divergent Pareto tails analytically and reject unconverged tail integrations instead of accepting a finite partial integral.

#### X22-H3 — Valid truncated Poisson distribution loses its entire conditional law

`src/distributions.jl:893–918, 2022–2052, 2261–2268`

```julia
d = truncated(Poisson(1000.), 0, 2)
(S._safe_logccdf(d,1.), S._safe_quantile(d,.5))
```

**Observed:** `(-Inf, 0.0)`  
**Expected:** `(-0.001999998668665032, 2.0)`.

The conditional probabilities are proportional to `1:1000:500000`. In particular,

```julia
log(500000 / 501001)
```

is the correct log-survival at one.

**Cause and fix.** The truncation normalizer underflows, while the surrounding survival probabilities round to the same value. For bounded discrete truncation, normalize log-PMFs using log-sum-exp and invert the resulting conditional CDF.

#### X22-H4 — Duplicate priors silently create inconsistent inference results

`src/inference_ncp.jl:590–597, 1024–1026, 1044–1049`

```julia
nc = ncp_smc(pr,
    [:k=>Uniform(1.,2.), :k=>Uniform(3.,4.)],
    s -> 0.;
    n_particles=16, n_rejuv=0)

(nc.param_names, nc.samples[1,:], nc.param_means)
```

**Observed:**

```julia
([:k, :k],
 [1.1556958175931036, 3.5710172234422344],
 Dict(:k => 3.4849847039802144))
```

**Expected:** An `ArgumentError` identifying the duplicate parameter before inference starts.

**Cause and fix.** Two latent parameter columns are allocated for one model parameter. Reconstruction and keyed summaries overwrite duplicate entries. Validate `allunique(p_names)` before constructing bijections, reference problems or particles.

#### X22-H5 — Integer reporting rates overflow before likelihood evaluation

`src/observations.jl:803–809, 813–820`

```julia
[observation_loglikelihood(o, [2^62], [0])
 for o in (PoissonReporting(2),
           NegativeBinomialReporting(2,1.))]
```

**Observed:** `[-Inf, -Inf]`  
**Expected:** approximately `[-9.223372036854776e18, -43.66827237527655]`.

Using the corresponding floating-point signals gives the finite reference values.

**Cause and fix.** Although the accumulation type includes `Float64`, `obs.ρ * sig[k]` is evaluated first in integer arithmetic. Convert both operands to the promoted type before multiplication.

---

### Medium severity — Round 21 regressions and shared diff

#### X22-M1 — Binomial PGF loses a representable cumulative hazard

**Round 21 regression.** `src/laplace.jl:334–343, 416, 518–521, 621, 730`

```julia
survival_laplace(DegreePGF(Binomial(10^18,.5)), 1e-18)
```

**Observed:** `1.0`  
**Expected:** `0.6065306597126334`, matching the parent.

The same branch also loses a derivative.

```julia
F.derivative(p ->
    survival_laplace(
        DegreePGF(Binomial(1,p; check_args=false)), 1e-18
    ), .5)
```

Observed `0.0`, expected approximately `-1e-18`.

**Cause and fix.** For `p >= 0.5`, the new branch forms `(1-p) + p*exp(-H)` directly. The base rounds to one before exponentiation. Use `log1p(p*expm1(-H))` whenever the decrement is small, retaining the alternate representation near a vanishing base.

#### X22-M2 — Finite ForwardDiff derivatives clipped by a factor of 148.4

**Round 21 regression.** `src/laplace.jl:947–955, 1185–1196`

```julia
m0 = DegreePGF(DiscreteNonParametric(
    [0,1], [F.Dual(0.,1.), F.Dual(1.,-1.)];
    check_args=false))

effective_hazard(m0,705.)
remaining_susceptibility_var(m0,705.)
```

**Observed derivatives:**

```julia
-1.0142320547350045e304
 1.0142320547350045e304
```

**Expected derivatives:** `-exp(705)` and `exp(705)`, approximately `±1.505253833063194e306`, matching the parent.

**Cause and fix.** The exponent is explicitly capped at 700 even though the correct derivatives remain representable. Use scaled exponential arithmetic through the actual representable range. Preserve the existing dual-aware `iszero` checks.

#### X22-M3 — Positive censored mixture atom disappears

**Round 21 regression.** `src/distributions.jl:857–866, 995–1004, 1147–1151`  
Related likelihood path `src/diagnostics.jl:829–833, 1113–1114`.

```julia
mix = MixtureModel([Exponential(), Exponential(2.)], [.5,.5])
cm = censored(mix, 1e-20, 2.)

S._atom_prob_comp(cm,1e-20)
S._collect_discrete_atoms!(Float64[], [cm], 1.)
S._logpdf_ad(cm,1e-20)
```

**Observed:** `0.0`, `Float64[]`, `-Inf`.  
**Expected:** approximately `7.5e-21`, `[1e-20]`, and `log(7.5e-21)`.

The parent atom calculation returned `7.499999999999999e-21`.

**Cause and fix.** `_safe_cdf` subtracts a rounded mixture survival of one from one. Calculate the lower-tail mixture probability directly as the weighted component CDF sum, preferably with a log-domain fallback.

#### X22-M4 — QMC ensemble returns NaN for an exactly zero mean

**Round 21 regression.** `src/deterministic.jl:400–427`

```julia
qmc_ensemble(pr,
    s -> isodd(s.noise.replicate) ? 1e308 : -1e308,
    4; n_shifts=2)
```

**Observed:** Estimate `NaN`, shift means `[-Inf,-Inf]`, equivalent MC standard error `0.0`.

**Expected:** Estimate `0.0`, both shift means zero, equivalent MC standard error approximately `5.773502691896258e307`.

The parent preserved the zero mean on the equivalent alternating sample.

**Cause and fix.** The new incremental update forms `v-m` before division. Opposite-sign observations overflow this subtraction. Normalize observations by their maximum absolute value before calculating means and dispersions, then restore the scale.

#### X22-M5 — Fenwick rescaling permanently erases valid weights

**Round 21 regression.** `src/tree.jl:93–104, 122–128, 151–153`

```julia
fp = S._FenwickPool()
for (i,w) in enumerate([1e308,1e308,1e-20])
    S._fenwick_insert!(fp,i,w)
end
S._fenwick_remove!(fp,1)
S._fenwick_remove!(fp,2)
S._fenwick_sample(fp,.5)
```

**Observed:** `0`  
**Expected:** `3`, matching the parent.

The third entry is the only remaining positive weight.

**Cause and fix.** Scaling to accommodate the original total underflows the third weight permanently. Retain unscaled weights or recoverable exponents and rebuild the scaled tree when the dominant weights disappear.

#### X22-M6 — Scaled division transforms an identity derivative into infinity

**Round 21 regression.** `src/dsl.jl:85–92`

```julia
S._safe_scaled_div(F.Dual(1e-310,1.), 1., 0.)
```

**Observed:** `Dual{Nothing}(1.0e-310,Inf)`  
**Expected:** `Dual{Nothing}(1.0e-310,1.0)`, matching the parent.

**Cause and fix.** Normalization based solely on the tiny primal value also multiplies its unit partial by an enormous power of two. Avoid normalization when the original division is safe, or balance the scaling so that intermediate partials remain representable.

#### X22-M7 — Gamma log-survival Hessian changes sign

**Round 21 worsened an existing defect.** `src/diagnostics.jl:539–543, 568–577`

```julia
fga(a) = S._gamma_logq_ad(a,300.)

F.derivative(a -> F.derivative(fga,a),500.)
(fga(500.01) - 2fga(500.) + fga(499.99)) / 1e-4
```

**Observed:** AD gives `+1.9037117081440738e-22`.  
**Expected:** approximately `-1.0013281119764253e-26` from the stable finite-difference evaluation.

The parent gave zero, already inaccurate.

**Cause and fix.** The stencil center now uses `log1p(-p)`, while the four Hessian neighbors still use `log(q)` after `q` has rounded to one. Evaluate every stencil point using the same stable tail-selection rule.

#### X22-M8 — Discrete SIR oracle derivative has 75% relative error

`src/discrete_methods.jl:83–91, 131–143`

```julia
build_discrete_sir_oracle(
    0,1,0.,745/1e308; dt=1e308
).dP[:γ][2,1]
```

**Observed:** `4.9406564584124655e-16`  
**Expected:** approximately `2.8223507304719753e-16`.

```julia
exp(log(1e308) - 745)
```

**Cause and fix.** The helper multiplies a rounded subnormal exponential by a large factor. Its fallback handles complete underflow but misses severe relative error in nonzero subnormals. Route subnormal exponential values through the log-product branch as well.

This defect also reproduces on the parent.

---

### Medium severity — diagnostics and distributions

The following two diagnostics findings share this fixture.

```julia
rs = @reaction_network begin
    b, X + Y --> 2Y
    k, X + Y --> 2Y
    g, Y --> Z
end

ps = SellkeProblem(rs, [1,1,0], (0.,1e-310),
                   [:b=>1e308, :k=>1e308, :g=>1.])

ss = solve(ps, SellkeIndividual(); save_events=true)
s2 = solve(remake(ps; tspan=(0.,1e-307)),
           SellkeIndividual(); save_events=true)
```

#### X22-M9 — Residual reconstruction reports infinite finite-time exposure

`src/diagnostics.jl:210–217, 240–247, 260–267`

```julia
(sellke_residuals(ss).total_hazard, ss.final_pressure[:X])
```

**Observed:** `(Inf, 0.019999999999999938)`  
**Expected:** Both approximately `0.02`.

**Cause and fix.** The diagnostic sums two `1e308` rates before multiplying by the interval length. Accumulate interval contributions individually or use a scaled rate sum.

#### X22-M10 — Net-jump likelihood rejects a valid observed path

`src/diagnostics.jl:435–446`

```julia
loglikelihood_jump_path(s2; net_jump=true)
loglikelihood_jump_path(s2) + log(2.)
```

**Observed:** `-Inf`  
**Expected:** `706.9332173713025`.

The two matching channels have identical rates and identical net state changes.

**Cause and fix.** `a_match` overflows before the logarithm. Accumulate matching-channel log-rates using log-sum-exp.

#### X22-M11 — Affine Poisson survival differentiation throws a conversion error

`src/diagnostics.jl:1292–1306`

```julia
F.derivative(p -> S._logccdf_ad(
    Distributions.AffineDistribution(.1,.1,Poisson(p)), .3
), 3.)
```

**Observed:** `MethodError` converting a dual to `Float64`.

**Expected:** `0.18650294449763952`, verified using

```julia
F.derivative(p -> S._logccdf_ad(Poisson(p),1.),3.)
```

**Cause and fix.** The promoted return type includes the affine location, scale and query, while excluding the base distribution's dual-valued parameter. Include `Distributions.partype(d.ρ)` or preserve the recursive result's type.

#### X22-M12 — Autonomous Markov exits fire spuriously at time zero

`src/distributions.jl:1718–1722, 3940–3941`

```julia
pd = SellkeProblem(rd,[1,0,0],(0.,1e-320),[:k=>1e308])

solve(pd,SellkeIndividual(); save_events=true).events.times

draw_exp(SellkeNoise(),LANE_DWELL,1,0,1) / 2 / 1e308
```

**Observed:** Event times `[0.0]`.

**Expected:** No events. The same exponential draw gives a waiting time `3.26697835555e-313`, beyond the horizon.

**Cause and fix.** `sum(rates)` overflows, making the sampled waiting time zero. Store a maximum rate and normalized total, then divide in stages.

#### X22-M13 — Conflicting passage metadata silently overrides a different reaction

`src/distributions.jl:3504–3515, 4052–4073`

```julia
rdw = with_sellke(rd; exits=Dict(
    (:A=>:B) => PassageSpec(Dirac(5.); dest=:C)
))
pw = SellkeProblem(rdw,[1,0,0],(0.,10.),[:k=>1.])

compile_autonomous_exits(pw.report)[1].dists
```

**Observed:** `[Exponential(1.0), Dirac(5.0)]`. The dwell is applied to `A → C`.

**Expected:** Reject the inconsistent key and explicit destination.

**Cause and fix.** The key is validated against one reaction, then an explicit `PassageSpec.dest` replaces its destination during compilation. Validate agreement of explicit source and destination metadata with the key before constructing the normalized specification.

#### X22-M14 — Inclusive conditioning rejects a certain censored event

`src/distributions.jl:2322–2339`

```julia
S.sample_conditional_residual(
    SellkeNoise(), censored(Uniform(0.,1.),2.,2.),
    2., LANE_DWELL, UInt64(1), 0, 1;
    inclusive=true)
```

**Observed:** `DomainError` claiming `P(D >= 2) = 0`.

**Expected:** Residual `0.0`, since the censored variable equals two almost surely.

**Cause and fix.** The upper-bound branch checks uncensored survival before recognizing coincident censoring bounds. Handle collapsed support first.

#### X22-M15 — Age-density quadrature discards the region containing all meaningful mass

`src/distributions.jl:2718–2728, 3092–3100`

```julia
S._integrate_exp_surv(Uniform(0.,1e20),1.)
```

**Observed:** `0.0`  
**Expected:** Approximately `1.0`.

The integral is

\[
\int_0^{10^{20}}e^{-t}(1-t/10^{20})\,dt
=1-10^{-20}(1-e^{-10^{20}}).
\]

**Cause and fix.** Knot deduplication uses the global upper limit, giving a tolerance of `1e7` and removing the important order-one knots. The resulting integration failure is swallowed. Use a local floating-point tolerance and propagate invalid normalization errors.

---

### Medium severity — experimental and gradients

#### X22-M16 — Low-rank final-size calculation infects a person below threshold

`src/experimental.jl:70–73, 85–99`

```julia
mix22 = E.LowRankMixing(
    [1e200; 1e-310;;],
    [1e200; 0.;;])

E.lowrank_final_size(mix22,[1],Dirac(1e109))
draw_exp(SellkeNoise(),LANE_Q_IND,1,0,2)
```

**Observed:** `final_size = 1`, `hazard_coords = [Inf]`.

**Expected:** `final_size = 0`. The susceptible receives pressure approximately `0.1`, below its threshold `0.41710361678126595`.

**Cause and fix.** A low-rank hazard coordinate overflows before multiplication by the susceptible's small loading. Maintain scaled coordinates or use exponent-aware accumulation and dot products.

#### X22-M17 — DSA tail likelihood becomes artificially constant

`src/experimental.jl:167–177, 224–230, 260–264`

```julia
[E.dsa_loglikelihood(E.DSASpec(1.,2.,1.),[t],810.)
 for t in (800.,810.)]
```

**Observed:**

```julia
[-738.1061694732936, -738.1061694732936]
```

**Expected:** The second value must be at least ten lower.

For this model, `d log(SI)/dt = S-I-2 ≤ -1`. Both likelihoods use the same observation horizon and normalization.

**Cause and fix.** RK integration stagnates when the infectious state becomes subnormal. Propagate the logarithmic infectious state through the tail and evaluate the log-density directly.

#### X22-M18 — Network cavity simulator excludes infections exactly at the horizon

`src/gradients.jl:898–918, 1066–1075`

```julia
T = draw_exp(SellkeNoise(),LANE_Q_IND,2,0,1)

network_sir_cavity_exact(
    [0. 0.; 1. 0.], [0.,0.], [1], T;
    n_replicates=1)
```

**Observed:** Indicator estimate `0.0`, reported pathwise identity `1/1`.

**Expected:** Indicator estimate `1.0`. The threshold is reached exactly at `T`, satisfying the documented `Tᵢ ≤ T` identity.

**Cause and fix.** Candidate selection requires `cand < t_next` with `t_next` initialized to the horizon. The identity check then tolerates the disagreement. Process eligible boundary events through `T` and distinguish actual mismatches from numerical uncertainty.

#### X22-M19 — Split coupling and auxiliary gradients generate deterministic false jumps

`src/gradients.jl:558–588, 770–807`  
`src/sensitivity.jl:925–953`

```julia
rn2 = @reaction_network begin
    k, A --> B
    k, C --> D
end

p2 = SellkeProblem(rn2,[1,0,1,0],(0.,1e-320),[:k=>1e308])

simulate_split_coupled(p2,p2; save_path=true).t

coupled_fd_gradient(p2,:k,u->u[4];
    coupling=:split,h=1e305,n_replicates=4)

auxiliary_path_gradient(p2,:k,u->u[4]; n_replicates=4)
```

**Observed:** Times `[0.0, 0.0, 1e-320]`. Both estimators report `E[f] = 1.0 ± 0.0`.

**Expected:** The marginal probability of conversion to `D` is approximately `1e-12`. The seeded simulations should contain no instantaneous event.

**Cause and fix.** Finite propensities overflow their aggregate, forcing zero waiting times and infinite cumulative-selection quantities. Normalize both the clock calculation and the channel selection by the maximum propensity.

---

### Medium severity — Laplace transforms

#### X22-M20 — Gamma frailty survival underflows despite a moderate exact value

`src/laplace.jl:352–356, 382–386`

```julia
survival_laplace(GammaFrailty(.001; mean_a=1e200),1e200)
```

**Observed:** `0.0`  
**Expected:** Approximately `0.3953666200681279`.

**Cause and fix.** `mean_a * H` overflows before `_log1p_ratio_safe` receives it. Compute the logarithm of the product using the sum of logarithms when direct multiplication is unsafe.

#### X22-M21 — Zero-immune Tweedie frailty disagrees with equivalent gamma frailty

`src/laplace.jl:1063–1074`

```julia
remaining_susceptibility_var(
    TweedieFrailty(0.,1e308; mean_active=1e154),1e154)

remaining_susceptibility_var(
    GammaFrailty(1e308; mean_a=1e154),1e154)
```

**Observed:** `0.0` and `0.25`.  
**Expected:** Both `0.25`.

**Cause and fix.** The Tweedie denominator `k + mean_active*H` overflows before division. Reuse the stable gamma conditional hazard and variance calculations for the active component.

#### X22-M22 — Geometric PGF derivative overflows at zero hazard

`src/laplace.jl:522–526`

```julia
survival_laplace_deriv(DegreePGF(Geometric(1e-200)),0.)
```

**Observed:** `-Inf`  
**Expected:** Approximately `-1e200`, the negative geometric mean.

**Cause and fix.** Squaring the denominator underflows. Divide in stages, for example `(p/denom) * (q*x/denom)`, with the appropriate negative sign.

#### X22-M23 — Positive initial infection disappears from the Laplace ODE

`src/laplace.jl:1569–1575, 1587–1589`

```julia
o = laplace_sellke_ode(
    HomogeneousSusceptibility(),2.,1.,(0.,100.);
    I0=1e-18)

(o.I[1],o.S[end])
```

**Observed:** `(0.0, 1.0)`  
**Expected:** Initial infection `1e-18` and subsequent supercritical growth.

**Cause and fix.** The conserved coordinates add the small infection to an order-one susceptible population, then subtract that population again. The infection is lost before the first step. Represent the conserved coordinates relative to their initial susceptible contribution, using cancellation-safe Laplace decrements.

---

### Medium severity — observations

#### X22-M24 — Saving an event time changes the reconstructed pre-event state

`src/observations.jl:180–219, 222–244`

```julia
a = solve(pr,SellkeIndividual(); save_events=true)
t = a.events.times[1]

b = solve(pr,SellkeIndividual();
          save_events=true,saveat=[0.,t,1.])

[observed_signal(s,[prevfloat(t)];
                 species=:B,mode=:prevalence)
 for s in (a,b)]
```

**Observed:** `[[0.0], [1.0]]`.

**Expected:** `[[0.0], [0.0]]`. The query precedes the event in both solutions.

**Cause and fix.** Approximate grid matching snaps the query forward across an actual discontinuity before exact event replay is considered. Prefer event replay for nonidentical timestamps when an event ledger is available.

#### X22-M25 — Positive Poisson mean underflows into an impossible observation

`src/observations.jl:504, 803–809`

```julia
observation_loglikelihood(
    PoissonReporting(1e-200),[1e-200],[1])
```

**Observed:** `-Inf`  
**Expected:** Approximately `-921.0340371976183`.

**Cause and fix.** The positive product `1e-400` underflows before the log-PMF calculation. Detect a zero product with two positive factors and evaluate the likelihood using `log(ρ) + log(signal)`.

#### X22-M26 — Negative-binomial log-likelihood loses 41.45 log units

`src/observations.jl:582–583, 820–826`

```julia
observation_loglikelihood(
    NegativeBinomialReporting(2.,2.),[1e308],[10^18])
```

**Observed:** `-1418.3924172843322`  
**Expected:** `-1376.9458856104393`.

An independently evaluated reference is

```julia
Float64(log(big(10)^18 + 1) - 2log(big"1e308"))
```

For dispersion two, the missing combinatorial contribution is `log(y+1)`.

**Cause and fix.** Subtracting nearly equal large log-gamma values eliminates the entire gamma-ratio contribution. Use a stable log-gamma ratio or the short rising-factorial expression for small integral dispersion.

---

### Medium severity — oracles and rare events

#### X22-M27 — Exact Ball oracle fails for a reflected Bernoulli dwell distribution

`src/oracles.jl:694–698, 749–761`

```julia
d = Distributions.AffineDistribution(
    1.,-1.,Binomial(1,.5))

ball_final_size_exact(1,1,1e30,2,d)
```

**Observed:** Numerical-instability exception with nonfinite probabilities.

**Expected:** `[0.5, 0.5]` to floating-point precision. The dwell takes values zero and one with equal probability.

**Cause and fix.** The affine Laplace transform is factored into a vanishing exponential and an overflowing base transform. Evaluate transformed finite-support atoms directly or combine the logarithmic factors before exponentiation.

#### X22-M28 — Order-statistic DP loses nearly half the probability

`src/rare_events.jl:28–34, 160`

```julia
n = 10^16
rb_order_stat_prob([1/n,2/n],n)
```

**Observed:** `0.2642411176571154`  
**Expected:** Approximately `0.49678527559194496`.

The independent two-threshold expression is

```julia
1 - exp(-1.) - n*expm1(1/n)*exp(-2.)
```

**Cause and fix.** The log-binomial coefficient is computed by subtracting log-gamma values that round together at large population sizes. Use a short sum of log-products for small `min(d,m-d)`.

#### X22-M29 — Exact deterministic-dwell rare-event probability becomes zero

`src/rare_events.jl:709–715`

```julia
rare_event_final_size(
    1,1,nextfloat(0.),Dirac(1e308),1
).prob
```

**Observed:** `0.0`  
**Expected:** Approximately `2.4703282292062323e-16`.

**Cause and fix.** `β/N` underflows before multiplication by the large dwell. Calculate the combined scaled product before division, with exponent-aware arithmetic when necessary.

#### X22-M30 — Accepted exponential tilt produces an unusable importance sampler

`src/rare_events.jl:200–210, 261, 310–313`

```julia
rare_event_final_size(
    1,1,1e-308,Exponential(1e308),1;
    tilt=6e-309,n_samples=10)
```

**Observed:** Probability `0.0`, ESS `0.0`, confidence interval `(0.0, NaN)`.

**Expected:** Reject the unrepresentable tilted scale or implement scaled sampling. The underlying target probability is approximately `1/3`.

**Cause and fix.** The tilt satisfies the mathematical MGF-domain restriction, but `θ₀/(1-tθ₀)` overflows. Validate the resulting exponential and gamma scales just as the Weibull branch validates its tilted scale.

---

### Medium severity — sensitivity

#### X22-M31 — Paired counterfactual effect erased by subtracting rounded means

`src/sensitivity.jl:382–395`

```julia
S._summarize_counterfactual(
    [1e16,1e16],
    [1e16,1e16+2])
```

**Observed:** Mean difference `0.0`, standard error approximately `1.4142`.

**Expected:** Mean difference `1.0`, standard error `1.0`, calculated from paired differences `[0.0,2.0]`.

**Cause and fix.** The implementation constructs the paired differences but sets `md = ma - mb`. Compute `md` directly from `diffs` and center its variance on that mean.

---

### Low severity

#### X22-L1 — Valid maximum integer population rejected

**Round 21 regression.** `src/problem.jl:67–69, 88–90` and `src/adapter.jl:560–562, 576`

```julia
SellkeProblem(rn,[typemax(Int),0],(0.,1.),[:k=>1.])

SellkeProblem(rn,[:A=>typemax(Int),:B=>0],
              (0.,1.),[:k=>1.])
```

**Observed:** `ArgumentError` and adapter validation failure, respectively.

**Expected:** Accept the representable nonnegative integer. The parent accepts the positional input.

**Cause and fix.** Conversion to `Float64` rounds the largest integer values to `2^63` before the range check. Compare integer inputs exactly against `typemax(Int)` and use checked conversion for other numeric types.

#### X22-L2 — Affine discrete log-PMF misses an exact forward-generated atom

`src/diagnostics.jl:1141–1158`

```julia
S._logpdf_ad(1. + .1*Poisson(3.),1.2)
logpdf(Poisson(3.),2)
```

**Observed:** `-Inf`  
**Expected:** `-1.4959226032237258`.

**Cause and fix.** Direct inverse affine arithmetic produces a noninteger near two. For discrete laws, recover candidate lattice points and verify membership using the forward transform. Preserve strict inequality semantics for genuinely neighboring values, as in X22-H1.

#### X22-L3 — Gradient summary reports infinite representable standard errors

`src/gradients.jl:250–253`

```julia
S._make_gradient_estimate(
    :k,:test,[1e200,0.],[1e200,0.],time())
```

**Observed:** Both standard errors are `Inf`.

**Expected:** Both `5e199`.

**Cause and fix.** Squared deviations overflow before division and square root. Normalize deviations by their maximum absolute value when computing standard errors.

#### X22-L4 — Gaussian-to-exponential threshold map is nonmonotone

`src/inference_ncp.jl:201–203, 481–486`

```julia
S._std_norm_neglogccdf.([-39.,-38.])
```

**Observed:** `[1e-300, 2.88542835e-316]`.

**Expected:** The first threshold must be smaller than the second.

**Cause and fix.** A hardcoded `1e-300` fallback exceeds representable positive values immediately above the underflow region. Use `nextfloat(0.0)` if a strictly positive threshold is required.

#### X22-L5 — Valid bounded-prior transform maps its midpoint to infinity

`src/inference_ncp.jl:686–699`

```julia
S._from_unconstrained(
    S._make_bijection(Uniform(-1e308,1e308)),0.)
```

**Observed:** `(-Inf, Inf)`  
**Expected:** `(0.0, log(5e307))`.

**Cause and fix.** The finite interval endpoints have an overflowing difference. Evaluate the transformed value as a convex combination of endpoints and calculate the log-width using scaled arithmetic.

#### X22-L6 — Accepted fractional degree support violates PGF normalization

`src/laplace.jl:138–140, 740–747`

```julia
m = DegreePGF(DiscreteNonParametric([0.,.5],[.5,.5]))
excess_degree_pgf(m,0.)
```

**Observed:** `0.0`.

**Expected:** Reject noninteger degree support during construction, or return the normalized value `1.0` if fractional support is intentionally supported.

**Cause and fix.** The constructor validates only nonnegativity, while the excess-degree numerator discards all support below one. Enforce integer-valued degree support consistently.

#### X22-L7 — Categorical draw rejects valid positive high-precision weights

`src/noise.jl:330–358`

```julia
draw_categorical(SellkeNoise(),
                 [big"1e-400",big"1e-400"],1,0,1)

draw_categorical(SellkeNoise(),[1.,1.],1,0,1)
```

**Observed:** The first call errors with a positive-weight-sum requirement. The second returns `2`.

**Expected:** Both return `2` with the same keyed noise.

**Cause and fix.** The documented `AbstractVector{<:Real}` input is converted to `Float64` before normalization. Find the maximum and divide in a sufficiently wide input type before converting normalized weights.

#### X22-L8 — Perfectly correlated counterfactual samples report zero correlation

`src/sensitivity.jl:388–394, 1128`

```julia
S._summarize_counterfactual(
    [0.,1e100],[0.,1e100]
).corr
```

**Observed:** `0.0`  
**Expected:** `1.0`.

**Cause and fix.** `sqrt(vb*va)` overflows its intermediate product even though both variances, the covariance, and the correlation are representable. Use `sqrt(vb)*sqrt(va)` or normalize the centered sample vectors.

---

## 3. Per-file coverage ledger

IDs shared across files count once in the executive totals.

| Scope | Findings |
|---|---|
| Shared diff — `ecac7af -- src ext` | X22-H1, X22-M1–M8, X22-L1 |
| `src/diagnostics.jl` | X22-M3, M7, M9–M11, L2 |
| `src/distributions.jl` | X22-H1–H3, M3, M12–M15 |
| `src/experimental.jl` | X22-M16, M17 |
| `src/gradients.jl` | X22-M18, M19, L3 |
| `src/inference_ncp.jl` | X22-H4, L4, L5 |
| `src/laplace.jl` | X22-M1, M2, M20–M23, L6 |
| `src/noise.jl` | X22-L7 |
| `src/observations.jl` | X22-H5, M24–M26 |
| `src/oracles.jl` | X22-M27 |
| `src/rare_events.jl` | X22-M28–M30 |
| `src/sensitivity.jl` | X22-M19, M31, L8 |

**Clean files:** 0 of 11. Every assigned Slice C file produced at least one reproducible correctness finding.

## 4. Non-Bug Performance Notes

No standalone performance observations are included in the correctness totals. I excluded allocation concerns and optimization opportunities without demonstrated incorrect results.

**Recommended repair priority:** Address the five High findings and eight confirmed regressions first. The next priority is the propensity-overflow family, particularly X22-M12 and X22-M19, because it produces deterministic false events that can silently contaminate simulation and gradient estimates.