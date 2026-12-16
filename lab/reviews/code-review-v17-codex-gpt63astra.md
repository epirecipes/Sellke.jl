# Sellke.jl — Round 17 correctness audit

**Audited HEAD:** `e8e64b196df7f50a77ceb1de2aa65d499b77d624`

**Conclusion:** Correctness convergence has not yet been reached. The most consequential remaining defects involve competing-event selection, intervention carry, retrospective counterfactuals, mixed probability distributions, and path likelihoods.

I inspected the implementation and ran targeted, read-only Julia 1.13.4 reproductions. I made no repository changes. I did not rerun the complete 137,863-test suite, vignettes, or Documenter build. The findings below are confirmed defects, although an audit cannot establish that every remaining defect has been discovered.

| Severity | Findings |
|---|---:|
| Critical | 0 |
| High | 15 |
| Medium | 24 |
| Low | 7 |
| **Total** | **46** |

Related manifestations of a common underlying defect are grouped together.

## Reproduction conventions

The following shorthand describes the internal Julia checks used throughout this report.

```julia
using Sellke, Distributions
using ForwardDiff

const K = Sellke
const FD = ForwardDiff

res(d, a; kw...) = K.sample_conditional_residual(
    SellkeNoise(1), d, Float64(a),
    K.LANE_INIT, UInt64(1), 1, 1; kw...
)

pr(d, lo, hi, u=0.5) =
    K._prior_interval_mass_and_sample(
        d, Float64(lo), Float64(hi), u
    )
```

Unless otherwise specified, SIR examples use `β, S + I --> 2I` and `γ, I --> R`, with unscaled mass-action transmission. Numerical outputs are rounded for readability.

---

## Critical

**None confirmed.**

## High

### H01 — Hybrid callbacks receive the wrong reaction identity

**Location:** `src/solvers/hybrid.jl:2886–2910`

**Trigger.** Use the reaction network

```julia
a, S + I --> 2I
b, S + J --> I + J
c, I --> R
d, J --> R
```

with `S=2, I=0, J=1, R=0`, `a=1`, `b=10000`, `c=d=1e-10`, seed 1, and time span `(0.,1.)`. Supply a `ContinuousFlow` whose `jump_affect!` records `rx_idx`, with a constant hazard multiplier of one.

**Observed.** The callback receives `[1,1]`. The first reaction cannot possibly fire because `I=0`.

**Expected.** The first callback must receive reaction 2. A callback that updates continuous state differently by reaction can consequently alter the entire subsequent trajectory.

The solver selects a net outcome and then unconditionally takes the first reaction in that outcome's group.

**Fix.** When reaction identity is observable, select the reaction within the chosen outcome proportionally to its pre-jump propensity. Preserve a distinct noise coordinate for this selection.

### H02 — Structured discrete solvers save the wrong initial state after instantaneous exits

**Location:** `src/solvers/discrete.jl:2569–2596,3624–3649`

**Trigger.** SIR with `S=I=1`, `β=1`, recovery `Dirac(0.)`, `dt=1`, `initial_infected=[1]`, `save_events=true`, `saveat=[0.,1.]`. Reproduced with both:

```julia
complete_network(2; weight=1.)
Households([2]; β_global=0., β_local=1.)
```

**Observed.** Saved infectious counts are `[1,0]`, although the recovery ledger records the recovery at time zero. With `tspan=(0.,0.)`, the founder remains infected and the ledger is empty.

**Expected.** Right-continuous saved counts `[0,0]`, including a processed recovery on a zero-length horizon.

**Fix.** Drain founder zero-duration exits before the initial save and independently of whether the main step loop runs. The well-mixed implementation already follows this pattern at lines 2154–2176.

### H03 — Competing certain exits use incompatible probability laws

**Location:** `src/solvers/discrete.jl:1418–1425`, `src/convert.jl:2070–2089,2213–2215`

**Trigger.**

```julia
β, S + I --> 2I
ν, S --> V
γ, I --> R
```

Set all three parameters to one, `S=100, I=1, V=R=0`, `dt=1`, `hazard_mode=:probability`, default `within_step=:substep`, seed 1, and one generation.

**Observed.**

- `SellkeDiscrete` infects all 100 susceptibles.
- `SellkeChainBinomial` splits them into 46 infections and 54 vaccinations.

The discrete solver assigns fractional crossing score zero to every infinite hazard, then deterministically selects the lowest group index.

**Expected.** Both implementations should implement the documented matching transition kernel. The conversion explicitly specifies uniform allocation among competing certainty exits.

**Fix.** Resolve simultaneous infinite-hazard crossings uniformly in `:substep` mode. Retain group priority for explicit `:ordered` mode.

### H04 — Discrete intervention carry delays an immediate exit by one full step

**Location:** `src/solvers/hybrid.jl:3623–3628`, `src/distributions.jl:1465–1468`

**Trigger.** SIR with `S=0, I=1`, recovery `Dirac(τ)`, initially `τ=3`, and

```julia
ScheduledIntervention(
    1., [:τ => 0.]; carry_autonomous=true
)
```

Run over `(0.,1.)` with `SellkeDiscrete(dt=1.)`.

**Observed.** Infectious counts `[1,1]`. The corresponding hybrid simulation gives `[1,0]`.

The carry calculation correctly finds zero remaining duration, but the discrete scheduling expression replaces zero with `dt`.

**Expected.** Recovery at the intervention timestamp.

**Fix.** Schedule zero carried residuals of explicit dwell laws at `t_iv`, then run the instantaneous-exit drain. Review the analogous branching expression at `hybrid.jl:3722`.

### H05 — Disabled reactions still produce invalid RTC and PDMP propensities

**Location:** `src/solvers/rtc.jl:199–207`, `ext/SellkePDMPExt.jl:108,118,127`

**Trigger.**

```julia
β / (S + I), S + I --> 2I
γ, I --> D
```

Use `S=I=0, D=2`, `β=γ=1`.

**Observed.** `SellkeRTC` throws an invalid-propensity error for `NaN`. The compiled propensity vector is `[NaN,0.]`. Hybrid and individual simulations correctly preserve the extinct state.

The PDMP callback also applies `max(0.0, NaN)` and adds the resulting `NaN` to its total rate. That extension manifestation was verified by tracing the callback against the reproduced compiled propensity, without executing a complete PDMP solve.

**Expected.** The disabled infection reaction has zero propensity.

**Fix.** Apply substrate-availability checks before validating or accumulating propensities, using the same semantics as the corrected diagnostics implementation. Continue rejecting nonfinite propensities for enabled reactions.

### H06 — Retrospective network counterfactual silently changes the contact model

**Location:** `src/sensitivity.jl:689–690,764–766,805–808`

**Trigger.** SIR with `S=I=1`, `β=1000`, `γ=1e-8`, `(0.,1.)`, seed 1. Simulate with

```julia
SellkeNetwork(
    NetworkContact(zeros(2,2));
    initial_infected=[1]
)
```

Then call

```julia
retrospective_counterfactual(
    prob, sol, 0.5, nothing,
    s -> Float64(s[:S][end]);
    n_replicates=2
)
```

**Observed.** The baseline continuation reports mean final susceptible count `0.0`. The original network has no edges, and the observed trajectory retains its susceptible.

**Expected.** Baseline final susceptible count exactly `1.0`.

The continuation remakes an aggregate-count problem and defaults to `SellkeAuto()`, losing the original contact structure.

**Fix.** Reject structured observations until the continuation preserves node identities, contact structure and node-level state. Apply the same check to both continuation arms.

### H07 — Truncation hides positive probability of infinite residence

**Location:** `src/distributions.jl:609–637,852–856,1711–1730`, `src/rare_events.jl:631–636`

**Trigger.**

```julia
d = truncated(
    DiscreteNonParametric([1., Inf], [.5, .5]),
    lower=0.5
)
```

**Observed.**

```julia
K._prob_at_inf(d)  # 0.0
res(d, 1.)         # DomainError
```

The correct results are `0.5` and `Inf`, respectively.

I also reproduced the downstream statistical error in an SEIR model with `S=1, E=1, I=R=0`, unscaled `β=1`, latent dwell `d`, and infectious dwell `Dirac(1.)`.

`rare_event_final_size(prob,1)` gives `0.6321205588`. The actual probability is

\[
\tfrac12(1-e^{-1})=0.3160602794.
\]

The latent-stage validity check incorrectly accepts the model.

**Fix.** Implement normalized retained infinity mass for truncated distributions and include infinite support in conditional sampling. The rare-event precursor check should reject this model under its existing assumptions.

### H08 — Inclusive conditional sampling rejects valid censored ties

**Location:** `src/distributions.jl:1801–1819`, `src/solvers/hybrid.jl:3592–3605`

**Trigger.**

```julia
d = censored(Exponential(), upper=1.)
res(d, 1.; inclusive=true)
```

**Observed.** `DomainError` claiming the conditioning event is impossible.

**Expected.** Residual zero with probability one, since the upper censoring atom has mass `exp(-1)`.

I reproduced an end-to-end failure with 20 infectious founders, competing first-priority `I → R` dwell `Dirac(τ=1)` and second-priority `I → D` dwell `d`, seed 1, and a carry intervention changing `τ` to 2 at time 0.5.

**Fix.** Compute inclusive survival using strict survival plus atom mass for every atom-bearing distribution, including continuous-typed wrappers.

### H09 — Fractional discrete residuals are rounded onto the wrong support

**Location:** `src/distributions.jl:1823–1845`

**Trigger.**

```julia
d = censored(Poisson(10.), upper=1.5)
res(d, 1.)
```

**Observed.** `1.0`, implying a total dwell of 2, outside the distribution's support.

**Expected.** Exactly `0.5`. Conditional on exceeding one, the only possible value is 1.5.

**Fix.** Restrict integer rounding and unit-step inverse correction to genuinely integer-valued distributions. Handle censored endpoints and transformed support explicitly.

### H10 — Discrete mixtures fail during ordinary dwell sampling

**Location:** `src/noise.jl:230–231`

**Trigger.**

```julia
d = MixtureModel([Dirac(.5), Dirac(1.5)])

K.draw_dwell(
    SellkeNoise(1), d, UInt64(1), 1, 1
)
```

**Observed.** `MethodError` involving `iterate(::MixtureModel)` in the discrete quantile path.

**Expected.** Either 0.5 or 1.5, each with probability one half.

**Fix.** Give discrete mixtures a dedicated inverse-CDF implementation or select and sample a component using a correctly remapped uniform variate.

### H11 — Prior interval integration discards fractional atoms

**Location:** `src/solvers/final_size.jl:1190–1200`

**Trigger and results.**

| Prior and interval | Actual `(mass,sample)` | Expected |
|---|---|---|
| `MixtureModel([Dirac(.5),Dirac(1.5)])`, `[0,.8)` | `(0,NaN)` | `(.5,.5)` |
| `censored(Binomial(2,.5),upper=1.5)`, `[1.2,2)` | `(0,NaN)` | `(.25,1.5)` |

Both were reproduced with `pr`.

**Cause.** The generic discrete branch applies integer ceiling and floor operations to distributions with noninteger atoms.

**Fix.** Integrate mixture components recursively and account for censoring atoms before entering the integer-lattice branch.

### H12 — Affine transformations lose atoms and distort competing-risk probabilities

**Location:** `src/distributions.jl:532,693,829–845`, `src/solvers/final_size.jl:1179–1181`

**Trigger A.**

```julia
d = LocationScale(.1, .2, Binomial(3,.5))
t = .1 + .2 * 3

K._atom_prob_comp(d,t)
pr(d,t,1.)
```

Both report zero mass. The actual mass is `1/8`. The inverse affine coordinate evaluates to `3.0000000000000004`.

For this distribution competing with `Exponential()`, `surrogate_rates_competing` reports first-route probability `0.5158966134`. Direct evaluation of \(E[e^{-D}]\) gives `0.6804336704`.

**Trigger B.**

```julia
d = LocationScale(
    1., 1.,
    DiscreteNonParametric([-1.,1.],[.5,.5])
)
```

Against `Exponential()`, the reported first-route probability is `0.1353352832`. The correct value is `0.5676676416`.

The atom collector filters negative base support before applying the shift, losing the transformed atom at zero.

**Fix.** Check nearby lattice candidates by forwarding them through the affine map. Transform support before filtering by admissible dwell times.

### H13 — Continuous prior bijections accept unsupported interior atoms

**Location:** `src/inference_ncp.jl:600–605`

**Trigger.**

```julia
d = MixtureModel(ContinuousUnivariateDistribution[
    censored(Exponential(), upper=1.),
    Exponential()
])

K._make_bijection(d)
```

**Observed.** The continuous bijection is accepted with bounds `(0,Inf)`.

**Expected.** Rejection under the current inference algorithm. This prior has a positive interior atom of `0.5/e` at one, which a continuous transformed proposal cannot represent correctly.

The new guard checks the outer support boundaries and direct `Censored` instances, missing interior atoms inside wrappers.

**Fix.** Recursively determine whether any positive-mass atom survives the distribution's transformations and truncation. Reject such priors in the continuous-only inference paths.

### H14 — Path likelihoods mis-score mixed distributions and conditioned zero-age founders

**Location:** `src/diagnostics.jl:772–786,802–804,918–920,1203–1213,1315–1317`

There are several independently reproduced failures.

| Distribution and calculation | Actual | Expected |
|---|---:|---:|
| H13 mixture, `_logpdf_ad(d,1.)` | `-1` | `-1-log(2)` |
| H13 mixture, `_logsurv_ge_ad(d,1.)` | `-1-log(2)` | `-1` |
| `censored(Exponential(),1.,1.)`, `_logpdf_ad(d,1.)` | `-0.458675` | `0` |
| `LocationScale(1.,2.,censored(Exponential(),upper=1.))`, `_logpdf_ad(d,3.)` | `-1.693147` | `-1` |
| Same affine law, `_logsurv_ge_ad(d,3.)` | `-Inf` | `-1` |
| `censored(Normal(),lower=0.)`, `_logccdf_ad(d,0.)` | `0` | `-log(2)` |

The final case directly affects Round 16's conditioned-founder correction. For a zero-age conditioned founder censored at age 0.5, `_score_autonomous_censored` returns `-1.1759117616`. The correct conditional score is `-0.4827645810`.

**Fix.** Distinguish atom probabilities from continuous densities recursively. Apply affine Jacobians only to densities. Compute inclusive survival from atom-aware quantities. Remove the unconditional zero-age shortcut for continuous-typed distributions containing atoms at zero.

### H15 — Predictive rare-event integration uses incorrect endpoint semantics

**Location:** `src/rare_events.jl:905,914–923`

**Trigger A.**

```julia
rare_event_exceedance_posterior(
    1, 1, Dirac(Inf), 1, Dirac(0.);
    n_samples=1
)
```

**Observed.** Probability `1.0`.

**Expected.** `0.0`. Zero transmission cannot infect a susceptible, even over an infinite infectious period.

**Trigger B.**

```julia
b = 5.912276902846886

rare_event_exceedance_posterior(
    1, 1, Dirac(1.), 1,
    censored(Exponential(), upper=b);
    n_samples=1, seed=1
)
```

The fixed tape gives `β_crit=b`. The estimator returns zero, although the correct conditional tape contribution is `exp(-b)`.

**Fix.** Distinguish an open zero threshold caused by infinite cumulative exposure from an ordinary inclusive finite threshold. Use inclusive survival for mixed parameter priors.

---

## Medium

### M01 — Chain-binomial step counting creates phantom transitions and permits nontermination

**Location:** `src/convert.jl:2405–2413,2442`

**Trigger.** SIR with all rates one, `S=I=1`, `R=0`, `tspan=(1e16,1e16)`, `dt=2`, `hazard_mode=:probability`.

**Observed.** Five saved states, all at the same time, with final state `[0,0,2]`. Four phantom transitions occurred.

**Expected.** One initial state `[1,1,0]`.

A second case is `t0=t1=floatmax(Float64)`, `dt=eps(t0)`. I verified construction of this problem and the arithmetic of the loop condition. `t1+tol_rem` is `Inf`, and eventually the left side is also `Inf`. The correction loop can therefore continue indefinitely. I did not execute the hanging loop.

**Fix.** Short-circuit zero spans, cap the remainder tolerance relative to `dt`, and perform bounded step-count corrections using elapsed-time arithmetic.

### M02 — Retrospective mixed-epoch check rejects a valid carry history

**Location:** `src/sensitivity.jl:721–759`

**Trigger.** `S=0, I=1`, infectious dwell `Dirac(τ=3)`, `β=1`, `(0.,6.)`, seed 1, with interventions

```julia
ScheduledIntervention(.2, [:β=>2.];
                      carry_autonomous=false)

ScheduledIntervention(.5, [:τ=>5.];
                      carry_autonomous=true)
```

Simulate hybrid with `save_events=true`. Request the retrospective comparison at time one with two replicates.

**Observed.** The original founder recovers at time five. Retrospective reconstruction throws the mixed-epoch error.

**Expected.** Successful reconstruction. The noncarry change affects transmission only, and the subsequent dwell change was carried.

**Fix.** Associate each dwell-law difference with the intervention that created it. Compare adjacent epochs at noncarry transitions and account for subsequent carry updates.

### M03 — Low-rank and waning simulations expose pre-recovery initial save values

**Location:** `src/lowrank_epn.jl:205–217`, `src/waning.jl:419–434`

**Triggers.**

```julia
simulate_lowrank(
    activity_driven_contact([1.]),
    [1], Dirac(0.), (0.,1.);
    saveat=[0.,1.]
)

simulate_waning(
    0, 1, 1., Dirac(0.),
    ExponentialWaning(1.), (0.,1.);
    saveat=[0.,1.]
)
```

**Observed.** Both return `I=[1,0]`.

**Expected.** `I=[0,0]` under right-continuous saves.

**Fix.** Process zero-time founder recoveries before flushing initial grid values.

### M04 — Low-rank infectious loading cancellation permanently removes a live donor

**Location:** `src/lowrank_epn.jl:167,312,336`

**Trigger.**

```julia
lr = LowRankContact(
    ones(3,1),
    reshape([1e17,1.,0.],3,1)
)

simulate_lowrank(
    lr, [1,2],
    DiscreteNonParametric([0.,5.],[.5,.5]),
    (0.,6.); noise=SellkeNoise(1)
)
```

**Observed.** Accumulated infectious pressure is zero. The first donor's huge loading swallows the second donor's unit loading during addition, and subtraction then clears the entire aggregate.

**Expected.** Pressure five from the second donor. Node 3 crosses its threshold at approximately `1.1089413697714434`.

**Fix.** Recompute active loadings after severe subtractive cancellation, or maintain a compensated dynamic sum with an accurate fallback.

### M05 — Final-size pruning corrupts reported autonomous severity

**Location:** `src/solvers/final_size.jl:27–28,176–178,488–489`

**Trigger.** SIR with `S=I=1`, all rates one, and recovery followed by a closed noninfectious cycle:

```julia
γ, I --> R1
a, R1 --> R2
b, R2 --> R1
```

**Observed.** The returned severity of both `R1` and `R2` is zero.

**Expected.** Infinite cumulative person-time in each recurrent state over the final-size horizon.

The reachability optimization correctly avoids simulating an irrelevant cycle for infection closure, but returns the skipped severity accumulators as genuine measurements.

**Fix.** Separate closure pruning from severity accounting. Detect entered recurrent classes and report their infinite long-run occupancy.

### M06 — Truncated transformed discrete tails disappear during residual sampling

**Location:** `src/distributions.jl:907,1706–1730`

**Trigger.**

```julia
d = truncated(
    1.0 + 1.0 * Geometric(.5),
    lower=1.
)

res(d,60.)
```

**Observed.** `DomainError` for impossible conditioning.

**Expected.** A positive integer residual. The conditioning probability is \(2^{-60}>0\).

The unconditional atom enumerator stops before reaching the required conditional tail.

**Fix.** Enumerate conditional support starting above the conditioning age, or invert normalized log-survival directly.

### M07 — Extreme continuous truncation yields infinite fresh dwell times

**Location:** `src/distributions.jl:549,1661–1662`, `src/noise.jl:235–244`

**Trigger.**

```julia
d = truncated(Exponential(), lower=800.)

K._safe_ccdf(d,801.)
res(d,0.)
res(d,.1)
```

**Observed.** `NaN`, `Inf`, and `801.2165669595952`, respectively.

**Expected.** `exp(-1)`, `801.3165669595952`, and `801.2165669595952`.

The existing `_safe_logccdf(d,801.)` correctly returns `-1`, but the fresh sampling shortcut bypasses that protection.

**Fix.** Route extreme truncated-law survival and fresh inversion through the existing log-domain implementation.

### M08 — Negative-scale survival suffers catastrophic cancellation

**Location:** `src/distributions.jl:536,596,1747–1750`

**Trigger.**

```julia
d = 1.0 + (-1.0) * Beta(10.,1.)

K._safe_ccdf(d,.99)
res(d,.99)
```

**Observed.** Zero survival followed by a false `DomainError`.

**Expected.** Survival approximately \(10^{-20}\), with a valid conditional draw.

**Fix.** Compute the transformed strict lower-tail CDF directly, with atom correction where necessary. Avoid subtracting a nearly unit inclusive survival from one.

### M09 — Infinite exponential residence cannot be carried into a finite law

**Location:** `src/distributions.jl:1493,1527–1530`

**Trigger.**

```julia
carry_conditional_residual(
    Exponential(Inf), Exponential(),
    1., Inf; u_carry=.5
)
```

**Observed.** `Inf`.

**Expected.** `1 + log(2)`.

The package recognizes `Exponential(Inf)` as mass one at infinity in `_prob_at_inf`, but the continuous carry path treats its undefined infinite-time log-survival as a reason to retain the old dwell.

**Fix.** Handle a degenerate infinite exponential as an infinite atom, consistently with `Dirac(Inf)`.

### M10 — Carry inversion returns values outside exact discrete support

**Location:** `src/distributions.jl:1575,1622–1629`

**Trigger.**

```julia
carry_conditional_residual(
    Exponential(), Binomial(1,.5),
    .1, 3.
)
```

**Observed.** `0.9999999999999716`.

**Expected.** Exactly `1.0`, the only possible value after conditioning.

This discrepancy can change first-index tie resolution between otherwise simultaneous clocks.

**Fix.** Use a generalized discrete inverse that satisfies the survival jump inequalities and returns the exact support value. Avoid continuous root approximation at discrete jumps.

### M11 — Extreme geometric prior intervals overflow integer conversion

**Location:** `src/solvers/final_size.jl:1202`

**Trigger.**

```julia
pr(Geometric(1e-20),1e20,Inf)
```

**Observed.** `InexactError` converting the cutoff to `Int64`.

**Expected.** Interval mass approximately `exp(-1)` and a valid conditional draw.

**Fix.** Use the existing large-cutoff-safe log-survival machinery before invoking a distribution CDF that performs integer conversion.

### M12 — Tiny continuous prior interval masses produce biased samples

**Location:** `src/solvers/final_size.jl:1258`

**Trigger.**

```julia
pr(Exponential(),700.,Inf,.5)
```

**Observed.** Correct mass `exp(-700)`, but sample `700.0`.

**Expected.** Conditional median `700 + log(2)`.

The absolute `1e-300` clamp exceeds the entire available survival interval.

**Fix.** Interpolate survival probabilities in log space using their relative ratio and remove the absolute probability floor.

### M13 — Discrete path likelihood differentiation loses Dual parameters

**Location:** `src/diagnostics.jl:867–869`, `src/distributions.jl:606`

**Trigger.** SIR with `S=0, I=1`, `β=.5`, explicit `Geometric(p)` recovery, `p=.5`, `InitialHistory(:I=>[0.])`, time span `(0.,.5)`. Simulate with `SellkeIndividual` and `save_events=true`.

```julia
FD.derivative(
    p -> loglikelihood_sellke_path(sol,[:p=>p]),
    .5
)
```

**Observed.** `MethodError` converting a `ForwardDiff.Dual` to `Float64`.

**Expected.** Derivative zero. Conditional on positive integer residence, the founder necessarily survives past 0.5.

**Fix.** Use generic-real log-survival for differentiable discrete laws. Restrict the Float64 helper to genuinely nondifferentiated evaluations.

### M14 — Weighted log-sum-exp drops valid Dual-weighted likelihoods

**Location:** `src/diagnostics.jl:929–945`

**Trigger.**

```julia
D = FD.Dual

K._logsumexp_weighted(
    [D(0.,0.), D(1.,0.)],
    [0.,-900.],
    typeof(D(0.,0.))
)
```

**Observed.** `Dual(-Inf,0)`.

**Expected.** `Dual(-900,0)`.

A zero-primal Dual weight causes the algorithm to select shift zero, underflowing the only positive-weight contribution.

**Fix.** Select the primal normalization shift from positive-primal contributions. Handle derivative contributions of zero-primal weights separately.

### M15 — Censoring tolerance incorrectly snaps interior observations to a distant-scale boundary

**Location:** `src/diagnostics.jl:761–769,856–863,891–898`

**Trigger.**

```julia
d = censored(Exponential(),0.,1e16)

K._logpdf_ad(d,1.)
K._logccdf_ad(d,1.)
K._logsurv_ge_ad(d,1.)
```

**Observed.** `(-Inf,0.,0.)`.

**Expected.** `(-1.,-1.,-1.)`.

The upper bound contributes its enormous ULP to the comparison against the lower bound, making an interior observation of one appear equal to zero.

**Fix.** Compute separate local tolerances for each endpoint using the observation and the endpoint being tested.

### M16 — Categorical sampling overflows finite unnormalized weights

**Location:** `src/noise.jl:283–296`

**Trigger.**

```julia
K.draw_categorical(
    SellkeNoise(3), [1e308,1e308],
    1,1,1
)
```

**Observed.** Index 2. The same noise and weights `[1.,1.]` give index 1. Overflow of the total makes the large-weight version deterministically choose the second index.

**Expected.** Identical selections under positive uniform rescaling.

**Fix.** Normalize by the maximum finite weight before summation when overflow is possible.

### M17 — Large-count observation likelihoods overflow at their modes

**Location:** `src/observations.jl:493,539–542`

**Trigger.**

```julia
observation_loglikelihood(
    PoissonReporting(1.),
    [1e308], [1e308]
)

observation_loglikelihood(
    NegativeBinomialReporting(1.,1e308),
    [1e308], [1e308]
)
```

**Observed.** `-Inf` and `NaN`.

**Expected.** Finite log probabilities, asymptotically

\[
-\tfrac12\log(2\pi y),\qquad
-\tfrac12\log(4\pi y)
\]

respectively.

**Fix.** Evaluate normalization factors as sums of logarithms and scale the negative-binomial sum and ratios before adding `y+ϕ`.

### M18 — BigFloat Ball recurrence uses an unstable inverse-Gaussian transform

**Location:** `src/oracles.jl:682`

**Trigger.**

```julia
ball_final_size_exact(
    1,1,2.,2,
    InverseGaussian(1.,1e200)
)
```

**Observed.** `[1.,0.]` at the default 512-bit precision.

**Expected.** Approximately `[exp(-1),1-exp(-1)]`.

The expression `1-sqrt(1+x)` rounds to zero even at 512 bits when \(x\approx 2\times10^{-200}\).

**Fix.** Rationalize the exponent to

\[
-\frac{2\mu\theta}
       {1+\sqrt{1+2\mu^2\theta/\lambda}}.
\]

### M19 — `dwell_laplace` produces incorrect transforms for affine and fractional discrete laws

**Location:** `src/laplace.jl:1593–1597,1648–1657`

**Trigger A.**

```julia
dwell_laplace(
    1.0 + (-1.0)*Binomial(1,.5),
    1000.
)
```

**Observed.** `NaN` from `0*Inf`.

**Expected.** Approximately `0.5`.

**Trigger B.**

```julia
d = censored(
    DiscreteNonParametric(
        [0.,.5,1.],[.25,.5,.25]
    ),
    lower=0.
)

dwell_laplace(d,1.)
```

**Observed.** `0.34196986`.

**Expected.** `0.64523519`.

The generic integer summation skips the atom at 0.5.

**Fix.** Combine affine exponential factors in the log domain and enumerate actual support for bounded fractional wrappers.

### M20 — Binomial and negative-binomial dwell transforms collapse to zero or one

**Location:** `src/laplace.jl:1410–1412,1422–1423`

| Trigger | Actual | Expected |
|---|---:|---:|
| `dwell_laplace(Binomial(1,1.),40.)` | `0` | `exp(-40)` |
| `dwell_laplace(NegativeBinomial(1e16,.5),1e-16)` | `1` | approximately `exp(-1)` |

The first case loses the residual exponential in `expm1`. The second subtracts nearly identical logarithms after the denominator has already rounded.

**Fix.** Special-case deterministic binomial support and use a single `log1p` expression for the negative-binomial transform.

### M21 — `DegreePGF` loses finite, order-one survival probabilities

**Location:** `src/laplace.jl:333–340,401–409,576–582`

**Trigger A.**

```julia
m = DegreePGF(Binomial(10^16,1e-16))
survival_laplace(m,1.)
```

**Observed.** `0.3294854695`.

**Expected.** Approximately `0.53146`, from \((1+p\,\mathrm{expm1}(-H))^n\).

**Trigger B.**

```julia
m = DegreePGF(NegativeBinomial(1e16,.5))
survival_laplace(m,1e-16)
```

**Observed.** `1.0`.

**Expected.** Approximately `exp(-1)`.

**Fix.** Evaluate both PGFs using log-domain powers with `log1p` and `expm1`. Reuse the stable expressions for derivatives and excess-degree PGFs.

### M22 — Geometric degree hazards and variance diverge spuriously

**Location:** `src/laplace.jl:697–701,791–797`

**Trigger.**

```julia
m = DegreePGF(Geometric(1e-20))

effective_hazard(m,0.)
remaining_susceptibility_var(m,0.)
```

**Observed.** Both return `Inf`.

**Expected.** Approximately `1e20` and `1e40`.

The subtraction `1-(1-p)*exp(-H)` rounds to zero at the origin.

**Fix.** Use `p + (1-p)*(-expm1(-H))` consistently for geometric and negative-binomial hazards and variances.

### M23 — Tweedie effective moments fail after transform underflow

**Location:** `src/laplace.jl:610,733`

**Trigger.**

```julia
m = TweedieFrailty(0.,1000.)

effective_hazard(m,2000.)
remaining_susceptibility_var(m,500.)
```

**Observed.** `0.0` and `NaN`.

**Expected.** `1/3` and `1/2250`, respectively.

With zero immune fraction this is exactly the corresponding gamma frailty model. The generic moment ratios lose information when the transform or its square underflows.

**Fix.** Compute the remaining active fraction in log space and use the conditional gamma moments. Special-case zero immune fraction.

### M24 — Infinite-pressure Laplace methods return NaN for well-defined limits

**Location:** `src/laplace.jl:306,351,362,381,393,420,432,532,594,660–665,753–759`

The following boundary failures were reproduced.

| Model and quantity at `H=Inf` | Actual | Expected |
|---|---:|---:|
| `InverseGaussianFrailty(.5)`, survival | `NaN` | `0` |
| Same, survival derivative | `NaN` | `0` |
| `DegreePGF(DiscreteNonParametric([0,1],[.5,.5]))`, survival | `NaN` | `.5` |
| Same, survival derivative | `NaN` | `0` |
| Same, excess-degree PGF | `NaN` | `1` |
| `LeakyVaccine(.5,1.)`, survival derivative | `NaN` | `0` |
| `LeakyVaccine(.5,.5)`, effective hazard | `NaN` | `.5` |
| Same, remaining variance | `NaN` | `0` |
| `BivariateTraitLaplace([.5,.5],[0.,1.],[1.,1.])`, survival and infectivity | `NaN` | `.5` each |

**Fix.** Implement analytical infinite-pressure limits. In discrete sums, explicitly handle zero susceptibility and degree-one excess contributions before multiplying by infinite pressure.

---

## Low

### L01 — Binomial observation feasibility is checked after lossy conversion

**Location:** `src/observations.jl:410–416`

**Trigger.**

```julia
observation_loglikelihood(
    BinomialReporting(1.),
    [2^53], [2^53+1]
)
```

**Observed.** `0.0`.

**Expected.** `-Inf`, since the observation exceeds the population at risk.

**Fix.** Compare original integer arguments before promotion to a floating arithmetic type.

### L02 — Bivariate trait normalization can erase the probability distribution

**Location:** `src/laplace.jl:197–202`

**Trigger.**

```julia
m = BivariateTraitLaplace(
    [1e308,1e308], [1.,2.], [1.,1.]
)

survival_laplace(m,0.)
```

**Observed.** `0.0`.

**Expected.** `1.0`.

The probability sum overflows, and division by infinity converts every probability to zero.

**Fix.** Scale weights by their maximum before normalization.

### L03 — `MultiHitThreshold` mishandles an atom at zero

**Location:** `src/laplace.jl:356`

**Trigger.**

```julia
m = MultiHitThreshold(
    censored(Normal(),lower=0.)
)

survival_laplace(m,0.)
```

**Observed.** `1.0`.

**Expected.** `0.5`, according to the documented `ccdf(dist,H)` definition.

**Fix.** Use the distribution survival at zero. Reserve the unconditional unit result for negative pressure.

### L04 — Weibull remaining-variance derivative is wrong at the origin

**Location:** `src/laplace.jl:828–839`

**Trigger.**

```julia
m = MultiHitThreshold(Weibull(3.,1.))

FD.derivative(
    h -> remaining_susceptibility_var(m,h),
    0.
)
```

**Observed.** `0.0`.

**Expected.** `-6.0`, because the implemented positive-pressure expression is exactly `-6H`.

**Fix.** Preserve the Dual-valued analytical limit for shape three, and audit neighboring shape-dependent boundary branches similarly.

### L05 — Complete-monotonicity classification rejects an exponential-equivalent Erlang law

**Location:** `src/laplace.jl:236–244`

**Trigger.**

```julia
is_completely_monotone(
    MultiHitThreshold(Erlang(1,1.))
)
```

**Observed.** `false`.

**Expected.** `true`. `Erlang(1,1.)` has exponential survival `exp(-H)`.

**Fix.** Recognize shape-one Erlang distributions consistently with shape-one gamma distributions.

### L06 — JumpProcesses keyword filtering is incomplete

**Location:** `ext/SellkeJumpProcessesExt.jl:223–238,249`

**Trigger.** For the standard SIR problem, with JumpProcesses 10.2:

```julia
solve(prob, SortingDirect(); save_events=true)
solve(prob, SortingDirect(); maxevents=10)
```

**Observed.** Unrecognized-keyword errors in the downstream solver. Supplying the same Sellke-specific keywords through problem defaults follows the filtering path instead.

**Expected.** Consistent handling of Sellke-specific keywords regardless of where they were supplied.

**Fix.** Apply the filtering policy to the merged keyword set, including direct solve keywords. Explicitly reject unsupported semantics where silently discarding them would mislead the caller.

### L07 — Residual diagnostic documentation incorrectly describes censoring and independence

**Location:** `src/diagnostics.jl:102–105,228–229`, `vignettes/24_transmission_trees_and_diagnostics.qmd:62`

**Trigger.** Consider two susceptible individuals, one infectious founder, deterministic infectious duration one, transmission coefficient one, and horizon two.

With probability `exp(-2)`, neither susceptible is infected and both observed residuals are censored at exactly one. If an infection occurs, it changes the common cumulative pressure and potentially changes the other individual's censoring time.

**Incorrect statement.** The diagnostic docstring describes the observed `(residuals,censored)` pairs as i.i.d. The underlying latent thresholds are i.i.d., while the realized epidemic creates dependent observation and censoring information.

The vignette also describes censoring solely at terminal pressure across its stated class of models. In a model with competing `S → V`, an individual vaccinated before the horizon is censored at the pressure at vaccination, as the implementation at lines 228–229 records.

**Fix.** State independence for the latent thresholds. Describe the observed counting-process residuals with their actual individual censoring times, including competing exits. Retain the justified martingale interpretation.

---

## Performance Inefficiencies (Non-Bugs)

These are separate from the correctness findings. I verified the underlying allocation or algorithmic pattern in the implementation, without claiming benchmarked speedups.

| Location | Inefficiency | Improvement |
|---|---|---|
| `src/discrete_methods.jl:929–930,945–966` | `discrete_network_sir_cavity` allocates two dense `n_replicates × N` Float64 matrices solely to compute means, standard errors, and replicate totals. At 10,000 replicates and 10,000 nodes these two matrices alone occupy approximately 1.6 GB. | Accumulate per-node and aggregate running moments using `O(N)` auxiliary storage. |
| `src/waning.jl:533,571` | Each recovery calls `findfirst` on `active_inf` before swap-pop removal. A large simultaneous recovery cohort can require quadratic searching. | Maintain a node-to-active-position reverse index and update it during swap-pop. |
| `src/volterra_limits.jl:158–166,318–320` | Competing-clock interval construction repeatedly collects, sorts, and filters atoms from the beginning of the support for successive initial and midpoint intervals. | Precompute sorted atoms over the required horizon and advance interval cursors or use binary searches. |
| `src/distributions.jl:1711–1729` | Every conditional draw from certain truncated discrete wrappers recollects and sorts support, then allocates separate candidate and probability vectors. | Cache valid finite support and cumulative weights for immutable laws, while using tail-aware inversion for unbounded laws. |

## Recommended correction order

1. **Simulation semantics.** H01–H06 and M01. These can alter trajectories, callback effects, entire transition laws, or baseline counterfactuals.
2. **Distribution semantics.** H07–H13 and M06–M12. Establish consistent strict survival, inclusive survival, point-mass, transformed-support, and generalized-inverse behavior across wrappers.
3. **Likelihood and inference.** H14–H15 and M13–M15. Add explicit tests for mixed distributions, conditioned zero-age founders, dependent censoring, and Dual-valued parameters.
4. **Numerical kernels.** M16–M24 and L01–L05. Cross-check analytical limits and high-precision reference calculations.
5. **Extension and documentation consistency.** L06–L07.

The most important regression-testing gap exposed by Round 17 is **composition**. Several individual distribution families work correctly in isolation, while combinations of censoring, truncation, mixtures, affine transformations, conditioning, and differentiation bypass the corresponding safeguards.

I did not confirm a separate concurrency defect in this audit. The available Julia process had one execution thread, so multithreaded correctness remains unverified. Likewise, the absence of reported defects in a particular extension or vignette should not be interpreted as a proof of correctness.