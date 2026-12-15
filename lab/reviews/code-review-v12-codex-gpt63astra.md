# Sellke.jl — Round 12 adversarial audit

**Revision:** `894ca722577497e6b6e44971789ff918301cca73`  
**Method:** Direct source review, targeted Julia 1.13.4 reproductions, mathematical checks, and inspection of the extensions, documentation and vignettes.

The most consequential remaining problems involve likelihood evaluation, inference, counterfactual reconstruction, numerical inversion and incomplete validation of model assumptions.

I conducted this audit read-only, without subagents or file modifications. I ran targeted reproductions against the checked-out package. I did not rerun the full `Pkg.test()` suite. Findings established by source-level derivation are identified separately where relevant.

The following shared setup applies to the Julia examples unless otherwise indicated.

```julia
using Sellke, Catalyst, Distributions, SciMLBase

rn = @reaction_network begin
    β/N, S + I --> 2I
    γ, I --> R
end

u0 = [:S=>50, :I=>5, :R=>0]
p = [:β=>0.8, :γ=>0.2, :N=>55.]
prob = SellkeProblem(rn, u0, (0.,30.), p)
```

## Critical Bugs

**No confirmed critical-severity bugs.**

I found several serious silent statistical errors and one unchecked array-access path. I classify these as high severity because they require particular models, parameter regimes or malformed inputs. I found no evidence that ordinary, supported SIR simulations are systematically corrupted across the package.

## High Bugs

### H1. Infinite-horizon Sellke likelihood accepts impossible terminal paths

**Location:** `src/diagnostics.jl:1326-1328,1396-1419`

Round 11 corrected this issue in `loglikelihood_jump_path`, but the individual-labelled likelihood retains the same failure.

```julia
ro = @reaction_network begin
    μ, ∅ --> S
    β/N, S + I --> 2I
    γ, I --> R
end

po = SellkeProblem(ro, u0, (0.,Inf), [p; :μ=>0.])
so = solve(po, SellkeIndividual(); save_events=true)

loglikelihood_sellke_path(so, [:μ=>0.5])
loglikelihood_jump_path(so, [:μ=>0.5])
```

Observed results were approximately `-160.85066843` and `-Inf`, respectively.

Under the evaluated parameters, the probability of never observing another birth is

\[
\lim_{T\to\infty}\exp[-0.5(T-t_{\rm last})]=0.
\]

The Sellke likelihood substitutes `sol.t[end]` for the infinite horizon and consequently drops this survival factor.

**Fix:** Handle successful infinite-horizon solutions explicitly. Evaluate terminal non-autonomous rates and remaining autonomous survival under the proposed parameters. Preserve the separate finite truncation semantics for `MaxIters`.

---

### H2. Discrete dwell likelihood can reject its own simulated trajectory

**Location:** `src/diagnostics.jl:662-672,1049-1059,1378-1387`

```julia
rdn = @sellke_network begin
    @parameters β N
    β/N, S + I --> 2I
    (~ DiscreteNonParametric([1.],[1.]), mean_rate=1.), I --> R
end

pdn = SellkeProblem(rdn, u0, (0.,30.), [:β=>3., :N=>55.])
sdn = solve(pdn, SellkeIndividual(); seed=1, save_events=true)

loglikelihood_sellke_path(sdn)
```

**Observed:** `-Inf`.

The simulated dwell is exactly one. Reconstructing it using `tk - t_ent` produces values including `0.9999999999999999` and `1.0000000000000002`. Generic discrete `logpdf` assigns zero probability to both.

There is also an opposite error in the special `Dirac` handling.

```julia
Sellke._logpdf_ad(Dirac(1e-14), 9e-11)   # 0.0
Sellke._logpdf_ad(Dirac(1e12), 1e12+50)  # 0.0
```

Both values are outside the support. The current tolerance admits them.

**Fix:** Match candidate discrete atoms using the floating-point uncertainty of the original calendar-time addition and subtraction. Apply the same convention to strict and inclusive competing-clock survival. Remove the unconditional `1e-10` absolute and relative support tolerance.

---

### H3. Rao–Blackwell posterior loses noninteger Dirac priors

**Location:** `src/solvers/final_size.jl:924-936,1056-1058`

```julia
Sellke._prior_interval_mass_and_sample(Dirac(0.5), 0., 1., 0.2)
```

**Observed:** `(0.0, NaN)`.

The interval contains all the prior mass. The generic discrete branch assumes integer support when rounding interval endpoints.

A public reproduction is

```julia
u = [:S=>1, :I=>1, :R=>0]
q = [:β=>0.5, :γ=>1., :N=>2.]

rao_blackwell_posterior(
    rn, u, q, 1, Dirac(0.5), 1000
).evidence_mean
```

This returns zero. Replacing the prior with `DiscreteNonParametric([0.5],[1.])` gives approximately `0.193`.

The exact evidence is the probability that infection precedes recovery,

\[
\frac{0.5/2}{0.5/2+1}=0.2.
\]

**Fix:** Handle `Dirac` before generic integer-valued distributions, using `lo <= prior.value < hi`.

---

### H4. NCP-SMC initialization substantially distorts bounded priors

**Location:** `src/inference_ncp.jl:584-587,597-603,973-982`

```julia
r = ncp_smc(
    prob, [:β=>Beta(0.01,1.)], s->0.;
    n_particles=256, n_rejuv=0
)
```

With constant log-likelihood, the posterior must equal the prior. In the reproduction, the smallest reconstructed parameter was approximately `1e-15`, with no samples below `1e-16`.

However,

\[
P(\beta<10^{-16})=(10^{-16})^{0.01}
=10^{-0.16}\approx0.69183.
\]

Approximately 69% of the prior belongs below that threshold.

The bounded bijection still clamps to `[1e-15,1-1e-15]`. Initialization then overwrites the original prior draws using the inverse transformation.

**Fix:** Compute the interior logit as `log(x-lo) - log(hi-x)`. Handle actual floating-point endpoints separately and retain the supplied prior samples wherever representable.

---

### H5. Equilibrium-age initialization can sample an almost entirely incorrect distribution

**Location:** `src/distributions.jl:1341-1374,1483-1487,1641-1643`

```julia
d = DiscreteNonParametric(
    [1.,1e6], [1-1e-9,1e-9]
)

Sellke._sample_euler_lotka_single(
    SellkeNoise(1,1), d, 0., UInt64(1), 1
)
```

**Observed:** approximately `731946.03575`.

An individual draw in that tail is possible. The bug is the quadrature used to construct the entire sampling distribution.

For equilibrium age,

\[
P(A>1)=\frac{E[(D-1)_+]}{E[D]}
=\frac{999999\times10^{-9}}{1.000999999}
\approx0.000999.
\]

The first quadrature node on `[0,10^6]` is approximately `42.75`. Every quadrature node misses `[0,1]`, where approximately 99.9% of the equilibrium-age probability lies. The resulting normalized table essentially samples the long tail alone.

There is a related continuous failure with `Gamma(2.,1e-15)`, for which the hard `1e-6` scale floor produces a zero-normalizer exception.

**Fix:** Split integration at discrete support points. For zero-growth single-distribution equilibrium ages, length-biased sampling followed by a uniform age is also exact. Use the actual positive distribution scale for continuous quadrature.

---

### H6. Finite hazard probes incorrectly certify nonlinear transmission

**Location:** `src/rare_events.jl:353-357,397-419,499-508`; `src/deterministic.jl:245-251`

```julia
rni = @reaction_network begin
    β*(1+max(I-3,0))/N, S + I --> 2I
    γ, I --> R
end

pi = SellkeProblem(
    rni, [:S=>54,:I=>1,:R=>0], (0.,30.), p
)

continuum_sellke(pi).β_eff
Sellke._extract_single_sir_params(pi).β
```

Both return `0.8`.

All relevant infectious-count probes fall in the region where the multiplier is one. At `I=4`, the actual transmission hazard doubles.

A second reproduced failure uses

```julia
@reaction_network begin
    β*(1+E)/N, S + I --> E + I
    γ, I --> R
    σ, E --> I
end
```

With `S=50,E=4,I=1,R=0`, the extracted transmission coefficient remains `0.8` although the initial hazard is five times the assumed value. The added joint probes construct a new state and omit the exposed occupants.

**Fix:** Verify the required symbolic factorization after accounting for proven conservation relations. Reject expressions whose required linearity or state independence cannot be established. Additional finite probes alone cannot certify this property.

---

### H7. Rare-event posterior checks transmission scaling at only two parameter values

**Location:** `src/rare_events.jl:822-833`

```julia
rb = @reaction_network begin
    β*(1+max(β-1,0))/N, S + I --> 2I
    γ, I --> R
end

pb = SellkeProblem(
    rb, [:S=>1,:I=>1,:R=>0], (0.,30.),
    [:β=>0.8,:γ=>1.,:N=>2.]
)

rare_event_exceedance_posterior(
    pb, 1, Dirac(2.); n_samples=10000
)
```

**Observed:** probability `0.5022`, estimated standard error `0.0050`.

The baseline and half-baseline coefficients are `0.8` and `0.4`, so the scaling check passes. At the prior value `β=2`, the coefficient is actually four.

The exact probability is

\[
P(Z\ge1)=\frac{4/2}{4/2+1}=\frac23.
\]

The implementation estimates the probability using coefficient two, which gives `0.5`.

**Fix:** Require structural linearity in the inferred transmission parameter and structural independence of the dwell law from that parameter.

---

### H8. Observation extraction depends on what other times are requested

**Location:** `src/observations.jl:168-221`

```julia
b = 1e12

sb = solve(
    SellkeProblem(
        rn, u0, (b,b+2),
        [:β=>0.,:γ=>100.,:N=>55.]
    ),
    SellkeIndividual();
    seed=1, saveat=b .+ [0.,1.,2.], save_events=true
)

observed_signal(sb, [b+0.125];
                species=:I, mode=:prevalence)

observed_signal(sb, [b+0.125,b+0.5];
                species=:I, mode=:prevalence)
```

Observed results:

```julia
[5.0]
[0.0, 0.0]
```

All five recoveries occurred before `b+0.021`.

The Round 11 tolerance cap permits snapping the first query to `b` because it lies within one-quarter of the adjacent grid gap. Adding the second query forces ledger replay for both queries.

**Fix:** Restrict matching to a small number of representable floating-point steps, with an adjacent-gap cap. Replay genuinely off-grid queries independently of the other requested times.

---

### H9. Algorithm-level interventions bypass score-gradient restrictions

**Location:** `src/gradients.jl:263-265,289-304,379-419`

```julia
ag = SellkeHybrid(;
    interventions=[ScheduledIntervention(0.,[:β=>0.])]
)

score_function_gradient(
    prob, :β, s->1.;
    alg=ag, control_variate=false, n_replicates=10
)
```

**Observed:** gradient approximately `-26.14`.

The derivative of the expectation of a constant is exactly zero. Here the intervention also completely overwrites the transmission parameter.

The simulator uses the intervention. The score calculation evaluates the original parameter vector and subtracts the unmodified integrated propensity derivative.

**Fix:** Check effective algorithm-level interventions and continuous flow after resolving `alg`. Reject these configurations consistently with the equivalent problem-level restrictions.

---

### H10. Retrospective counterfactuals discard algorithm-level intervention history

**Location:** `src/sensitivity.jl:658-677,680-723`; `src/problem.jl:396-399`

Using `ag` from H9,

```julia
sa = solve(prob, ag; save_events=true)

ra = retrospective_counterfactual(
    prob, sa, 1., nothing, s->s[:S][end];
    n_replicates=5
)

sa[:S][end]
ra.counterfactual
```

The observed final susceptible count was `50`. Both continuation means were `0.4`.

The observed epidemic has transmission disabled permanently at time zero. A baseline continuation must therefore preserve all 50 susceptibles.

The code only resolves interventions attached to `prob`.

**Fix:** Obtain the effective intervention schedule from `_solution_interventions(observed_sol)`. Apply the same effective-model checks to continuous flow and state pulses.

---

### H11. Counterfactual restart loses the original dwell law of active occupants

**Location:** `src/sensitivity.jl:642-643,656-677,709-725`

```julia
rd = @sellke_network begin
    @parameters β τ N
    β/N, S + I --> 2I
    ~ Dirac(τ), I --> R
end

pc = SellkeProblem(
    rd, u0, (0.,30.),
    [:β=>0.,:τ=>10.,:N=>55.];
    interventions=[
        ScheduledIntervention(
            1., [:τ=>6.]; carry_autonomous=false
        )
    ]
)

sc = solve(pc, SellkeHybrid(); save_events=true)

sc.events.times

retrospective_counterfactual(
    pc, sc, 4., nothing, s->s(8.)[2];
    n_replicates=2
).counterfactual
```

All five observed recovery times are exactly `10`. Both reconstructed means at day eight are zero. The correct answer is five.

With the updated dwell parameter set to `2` instead of `6`, reconstruction throws an impossible-initial-age exception.

`carry_autonomous=false` leaves existing clocks governed by their original dwell law. The restart reconstructs ages and applies a single current parameter vector to every occupant.

**Fix:** Preserve the entry-epoch dwell law for active occupants. If the restart representation cannot express this, reject this particular combination of history and intervention.

---

### H12. Sensitivity and gradient estimators consume incomplete simulations

**Location:** `src/sensitivity.jl:200-203,432-437,635-655`; `src/gradients.jl:379-386,414-419,427-433,587-590`

```julia
scut = solve(
    prob, SellkeIndividual();
    seed=1, maxevents=2, save_events=true
)

scut.retcode
scut.t[end]

retrospective_counterfactual(
    prob, scut, 20., nothing, s->s[:S][end];
    n_replicates=2
).u_at_intervention
```

The simulation terminated with `MaxIters` at approximately `0.44932546`. The retrospective calculation nevertheless returned `[50,3,2]` as the state at time 20.

Additional reproduced cases:

```julia
compare_interventions(
    prob, prob, s->s[:S][end];
    maxevents=1, n_replicates=5
)

score_function_gradient(
    SellkeProblem(rn,u0,(0.,30.),p; maxevents=1),
    :β, s->s[:S][end]; n_replicates=10
)
```

Both produce numerical results using truncated trajectories. The analytical score additionally integrates the truncated terminal state forward to the requested horizon.

**Fix:** Check successful return codes before evaluating summaries, reconstructing histories or computing complete-path scores. Apply the check consistently to paired and Sobol evaluations.

---

### H13. Competing-clock enumeration silently discards probability mass beyond 100,000

**Location:** `src/distributions.jl:574-588,701-707`; `src/volterra_limits.jl:134-144,272-290`

```julia
d = UnivariateDistribution[
    Binomial(100001,1.),
    Dirac(100002.)
]

surrogate_rates_competing(d)
```

**Observed:** exit probabilities `[0.0,0.0]`.

The first exit occurs at exactly `100001`, so the correct probabilities are `[1.0,0.0]`.

I also reproduced population loss in the Volterra converter using these two exits, one initial infectious occupant, one susceptible, zero transmission and `dt=100001`.

```julia
[[1,1,0,0], [1,0,0,0]]
```

The infectious survival decreases by one, while no destination receives its mass.

**Fix:** Enumerate the relevant support through the requested endpoint when practical. If a computational cap is reached with material probability remaining, raise an explicit error. Reject zero route weight when the corresponding survival decrement is positive.

---

### H14. Quadrature inversion can move early events by orders of magnitude

**Location:** `src/solvers/hybrid.jl:2569-2597`

```julia
ph = SellkeProblem(
    rn, [:S=>1,:I=>1,:R=>0], (0.,1e10),
    [:β=>2.,:γ=>1e-12,:N=>2.]
)

sq = solve(
    ph, SellkeHybrid(QuadratureInversion());
    seed=4, save_events=true
)

si = solve(
    ph, SellkeIndividual();
    seed=4, save_events=true
)

sq.events.times[1]
si.events.times[1]
```

Observed first event times:

| Solver | Time |
|---|---:|
| Quadrature inversion | 37.25290298461914 |
| Individual | 4.256398924206069 |
| Analytical inversion | 4.256398924206069 |

The initial infection hazard is exactly one. The inversion must therefore recover the sampled resistance threshold directly.

Round 11 scales root tolerance by the entire original segment. A relative tolerance of `1e-8` applied to a segment of length `1e10` permits a bracket width of 100 even when the actual root is near four.

**Fix:** Scale the relative tolerance using the current elapsed-time estimate of the root and retain a calendar-time ULP floor. Also check the cumulative-hazard residual before accepting the crossing.

---

### H15. Unrepresentable time increments cause nontermination or silent premature success

**Location:** `src/waning.jl:398-424,512-522`; `src/solvers/discrete.jl:858-862,2055-2057,2773-2775`

At `t=1e12`, the floating-point spacing is approximately `0.00012207`.

```julia
1e12 + 1e-5 == 1e12   # true
```

The following waning example is established by source-level derivation. I deliberately avoided executing the nonterminating loop.

```julia
simulate_waning(
    0, 1, 0., Dirac(1.), ExponentialWaning(1.),
    (1e12,1e12+2); dt_max=1e-5
)
```

The next step endpoint equals the current time. There is no transmission or recovery at that time, so neither `t` nor `n_events` advances. The `maxevents` guard cannot terminate the loop.

The corresponding discrete failure was reproduced:

```julia
sd = solve(
    SellkeProblem(rn,u0,(1e12,1e12+1),p),
    SellkeDiscrete(dt=1e-5); seed=1
)
```

It returned `Success` with `sd.t[end] == 1e12`.

**Fix:** Detect non-progress while the horizon remains unfinished and no same-time event is pending. Raise a time-resolution error instead of continuing or returning success.

---

### H16. Randomized cavity gradients can perform unchecked out-of-bounds reads

**Location:** `src/gradients.jl:767-785,801-804,1011-1017,1034-1053`

Source-level derivation:

```julia
W = zeros(2,2)
γ = ones(3)

randomized_cavity_gradient(W, γ, [1], 1.)
```

The public method sizes its noise arrays using `size(W,1)`. The internal simulator sets `N=length(γ)` and executes an `@inbounds` loop reading `W[i,j]` for `i=1:3`.

`W[3,1]` is outside the declared matrix axes. Subsequent loops can also read past the allocated noise vectors.

I did not execute this unsafe input.

**Fix:** Apply the square-matrix and recovery-vector dimension checks already present at `src/gradients.jl:914-916` before entering the randomized simulator. Validate seed-node indices there as well.

## Medium Bugs

### M1. User-supplied noise overrides independent sensitivity replicates

**Location:** `src/sensitivity.jl:200-203,432-435`

```julia
compare_interventions(
    prob, prob, s->s[:S][end];
    noise=SellkeNoise(1,1), n_replicates=5
)
```

The supplied keyword overrides the internally generated tape because it occurs later in the keyword expansion. Every replicate uses the same trajectory, destroying the intended Monte Carlo variance calculation.

The Sobol evaluator has the same keyword ordering and can lose its intended tape substitutions.

**Fix:** Reject `noise` in forwarded keywords when the estimator controls the noise design, following the QMC guard pattern.

### M2. CTMC absorption derivatives miss reachable absorbing-state boundaries

**Location:** `src/oracles.jl:476-489,492-503`

```julia
rc = @reaction_network begin
    a, A --> B
    b, B --> C
end

pc = SellkeProblem(
    rc, [:A=>1,:B=>0,:C=>0], (0.,10.),
    [:a=>1.,:b=>0.]
)

oc = build_ctmc_oracle(pc; params=[:b])
ctmc_absorption(oc; param=:b)
```

Observed absorption probabilities were `[1,0]`, with derivatives `[0,0]`.

At `b=0`, state B is absorbing. For every `b>0`, eventual absorption occurs in C with probability one. The probability assigned to B is discontinuous.

The Round 11 guard only checks an initially absorbing state.

**Fix:** Check the derivative rows of all absorbing states reachable with positive probability from the initial state before differentiating the transient linear system.

### M3. Net-jump likelihood charges survival for invisible self-transitions

**Location:** `src/diagnostics.jl:395-405,417-420`

Use the model

```julia
@reaction_network begin
    a, A --> A
    b, A --> B
end
```

With `A=1,B=0,a=2,b=0`, horizon `[0,1]`, and `SellkeRTC()`, the reproduced net-jump likelihood is `-2`.

The state path is constant with probability one. Marginalizing over the invisible events gives

\[
\sum_{k\ge0}e^{-2}\frac{2^k}{k!}=1.
\]

Its log-likelihood is zero.

**Fix:** Exclude reactions with zero net stoichiometric change from the total observable exit rate in net-jump mode, including the infinite-horizon terminal check.

### M4. Moving deterministic dwell support produces NaN score gradients

**Location:** `src/gradients.jl:424-433`; `src/diagnostics.jl:662-670`

Using the deterministic-dwell network `rd` from H11,

```julia
pd = SellkeProblem(
    rd, u0, (0.,30.),
    [:β=>0.8,:τ=>2.,:N=>55.]
)

score_function_gradient(
    pd, :τ, s->s[:S][end]; n_replicates=5
)
```

**Observed:** `NaN` gradient and standard error.

A path containing an exact duration of two has zero probability under both displaced point masses. The finite difference evaluates `(-Inf)-(-Inf)`.

**Fix:** Reject parameter-dependent moving atoms in this likelihood-ratio estimator. At minimum, reject nonfinite perturbed likelihoods before subtracting them.

### M5. Reaction-pair observations accept times outside the simulation horizon

**Location:** `src/observations.jl:263-299`

```julia
s = solve(prob, SellkeIndividual(); save_events=true)

observed_signal(s, [0.,31.]; species=:S=>:I)
```

The method returned `[50.0]` despite the simulation ending at day 30. The reaction-pair branch validates ordering and return code but bypasses time-domain validation.

**Fix:** Validate bin edges against the solution horizon before branching on `species`.

### M6. Negative-binomial reporting loses its Poisson limit

**Location:** `src/observations.jl:447-452,494-500`

```julia
observation_loglikelihood(
    NegativeBinomialReporting(1.,1e18),
    [1.], [1]
)
```

**Observed:** approximately `-41.44653`.

For mean one and dispersion \(\phi\), the exact log probability of one observation is

\[
-(\phi+1)\log(1+1/\phi)\longrightarrow-1.
\]

The gamma-function subtraction and logarithmic differences collapse. The simulation path also rounds its success probability to one, producing degenerate counts.

**Fix:** Use `log1p` for the mean/dispersion term and stable log-rising-factorial evaluation. Use a numerically stable gamma–Poisson representation or the limiting Poisson law when the probability rounds to one.

### M7. Chain-binomial solver drops positive short intervals

**Location:** `src/convert.jl:2308-2311,2330,2360-2368`

A reproduced case uses the shared SIR model with horizon `(0.,1e-13)`, step `1e-12`, `β=1e16`, `γ=1e15` and `N=55`.

The resulting time vector contains only `[0.0]`.

The final fractional interval is discarded because `rem_dt > 1e-12` is false. Its true cumulative hazards are substantial.

**Fix:** Replace the absolute cutoff with a representability-aware tolerance relative to the step and time span. Apply it to the related save-grid comparisons.

### M8. Waning equilibrium depends on the chosen time units

**Location:** `src/waning.jl:670-700`

```julia
f(c) = waning_endemic_equilibrium(
    c, Exponential(2/c), ExponentialWaning(c)
).I_star

f(1.)
f(1e6)
```

Observed results:

| Scale | Endemic prevalence |
|---:|---:|
| 1 | 0.34918248 |
| 1,000,000 | 0.001896 |

The transformation multiplies every rate by the same factor. Changing variables from age \(a\) to \(ca\) in the equilibrium integral proves that the prevalence must remain identical.

The fixed 400-panel integration window fails to resolve the fast dynamics.

**Fix:** Nondimensionalize age using the relevant dwell and waning scales, or adaptively integrate the waiting-time survival.

### M9. Zero waning speed incorrectly implies zero susceptibility

**Location:** `src/waning.jl:332-339,358-375`

```julia
simulate_waning(
    0, 1, 100., Dirac(10.), CallableWaning(a->1.),
    (0.,1.); R0_init=1, waning_rate_dist=Dirac(0.)
)
```

The final infectious count is one. Adding `infectivity=a->1.` gives two.

At speed zero, the effective age stays at zero. For the supplied curve, susceptibility at zero is one. The constant-force branch instead forces the hazard to zero.

**Fix:** Evaluate the zero-speed limit explicitly as `λ_const * boost * waning_curve(0.) * dt_ab`.

### M10. Recovery tie tolerance executes future events early

**Location:** `src/waning.jl:483-485,520-522`; `src/lowrank_epn.jl:298-300,324-325`

```julia
simulate_waning(
    0, 1, 0., Dirac(1.), ExponentialWaning(1.),
    (0.,1.-5e-14)
).I
```

**Observed:** `[1,0]`.

The recovery is scheduled at exactly one, strictly beyond the requested horizon. The absolute `1e-13` tie tolerance consumes it anyway.

The same comparison can merge distinct recoveries in the low-rank implementation when an earlier event falls within this tolerance.

**Fix:** Drain events whose represented timestamps are at or before the accepted event time. Never drain a timestamp beyond the terminal horizon.

### M11. `SellkeWaning` ignores solve-level event limits

**Location:** `src/problem.jl:748-750`; `src/waning.jl:560-565,628-633`

For a waning SIR network with exponential recovery and

```julia
@susceptibility R(a) = 1 - exp(-ω*a)
```

using the shared parameters plus `ω=0.1`, the reproduced behavior was

| Call | Result |
|---|---|
| `solve(wp; maxevents=1)` | `Success`, 134 infections |
| `solve(wp, SellkeWaning(); maxevents=1)` | `Success`, 134 infections |
| `solve(wp, SellkeWaning(maxevents=1))` | `MaxIters` |

The generic dispatcher drops the resolved limit, and the specialized method forwards only `alg.maxevents`.

**Fix:** Explicitly resolve and forward `maxevents` in both dispatch paths.

### M12. Zero-duration infectious periods generate phantom transmission

**Location:** `src/laplace.jl:1044-1055,1075-1079,1108-1110`; `src/waning.jl:774-783,807-817`

```julia
laplace_renewal_trajectory(
    HomogeneousSusceptibility(), 10., Dirac(0.),
    (0.,1.); dt=1., S0=0.9, I0=0.1
).S[end]
```

**Observed:** approximately `0.54587759`. The correct susceptible fraction is `0.9`.

The duration is zero almost surely, so total infectious exposure is zero. Returning survival one at age zero initializes a nonexistent infectious cohort and contributes half a time step of exposure.

The waning renewal implementation has the same age-zero survival convention and initially transmits from the entire cohort.

**Fix:** Use right-continuous dwell survival at zero and transfer any initial zero-duration mass to recovery before calculating exposure.

### M13. Zero-susceptibility individuals become infected under infinite cumulative hazard

**Location:** `src/lowrank_epn.jl:530-541,550-555`

```julia
final_size_correlated_traits(
    DiscreteTraitMixture([1.],[0.],[1.]),
    2, 1, 1., Dirac(Inf)
).final_size
```

**Observed:** `2`. Both susceptible individuals have zero susceptibility, so the answer must be zero.

Their encoded thresholds are `Inf`. Infinite infectious duration produces `H=Inf`, and Julia evaluates `Inf <= Inf` as true.

**Fix:** Exclude zero susceptibility explicitly from threshold crossing. Guard zero infectious contributions before multiplication by infinite durations.

### M14. Sparse network matrices fail despite the public abstract-matrix interface

**Location:** `src/gradients.jl:767-769,908-920,938,1011-1015,1053`

```julia
using SparseArrays

network_sir_cavity_exact(
    sparse([0. 0.; 1. 0.]),
    [1.,1.], [1], 1.; n_replicates=2
)
```

**Observed:** `MethodError`.

Broadcasting `Float64.(W)` preserves sparse storage. `_sim_network_sir_markov` requires `Matrix{Float64}`.

**Fix:** Broaden the internal method to compatible abstract matrix and vector types, or explicitly materialize dense inputs at the public boundary.

### M15. Duplicate initial network seeds double transmission pressure

**Location:** `src/gradients.jl:778-787,920-922,1015-1017`

```julia
W = [0. 0.; 1. 0.]

network_sir_cavity_exact(W, zeros(2), [1],   1.; n_replicates=2)
network_sir_cavity_exact(W, zeros(2), [1,1], 1.; n_replicates=2)
```

Observed cavity expectations were `0.6321` and `0.8647`.

The simulator initializes one infected node in both cases but adds its outgoing force twice for the duplicate list. These results equal \(1-e^{-1}\) and \(1-e^{-2}\).

**Fix:** Reject duplicate initial nodes or deduplicate the vector before initializing the state and force of infection.

### M16. Nearly homogeneous frailty distributions collapse to survival one

**Location:** `src/laplace.jl:293-300,351-358,679-683`

```julia
for m in (GammaFrailty(1e18), InverseGaussianFrailty(1e-18))
    @show survival_laplace(m,1.)
    @show laplace_final_size(m,2.)
end
```

Both models returned survival `1.0` and final size `0.0`.

For mean-one frailty with vanishing variance, survival approaches \(e^{-1}\), and the nonzero final-size solution for \(R_0=2\) approaches `0.79681213`.

The Gamma expression rounds `1+1e-18` to one. The inverse-Gaussian expression suffers cancellation in `1-sqrt(1+x)`.

**Fix:** Evaluate Gamma survival through `exp(-k*log1p(x))`. Rationalize the inverse-Gaussian exponent and apply the stable expressions to their derivatives.

### M17. Effective hazard and remaining variance fail in survival tails

**Location:** `src/laplace.jl:592-593,604-609`

```julia
effective_hazard(MultiHitThreshold(Gamma(2.,1.)), 800.)

remaining_susceptibility_var(
    LeakyVaccine(0.5,0.5), 800.
)
```

Observed results were `0.0` and `NaN`.

For the Gamma threshold,

\[
h(x)=\frac{xe^{-x}}{(1+x)e^{-x}}=\frac{x}{1+x},
\]

giving approximately `0.99875156` at 800.

For the vaccine mixture, the surviving population becomes concentrated in the less susceptible class, so its variance approaches zero. Squaring the tiny survival probability causes underflow.

**Fix:** Evaluate threshold hazards with stable log-density and log-survival differences. Calculate tilted moments after factoring out the largest common exponential.

### M18. Herd-immunity root search silently returns an unbracketed value

**Location:** `src/laplace.jl:665-673`

```julia
herd_immunity_threshold(
    MultiHitThreshold(Exponential(1e15)), 2.
)
```

**Observed:** approximately `0.00109890738634`. The correct result is `0.5`.

The root is \(H=10^{15}\log 2\). The hard search limit near `1e12` stops the search while the root function is still positive, then returns the current cumulative infection fraction.

**Fix:** Scale the initial bracket using the threshold distribution or initial hazard. If no root can be bracketed, report that failure explicitly.

### M19. Generic dwell quadrature misses lower-tail mass and discrete jumps

**Location:** `src/laplace.jl:1333-1350`

```julia
dwell_laplace(Uniform(0.,1.), 1e6)
dwell_laplace(Bernoulli(0.5), 1.)
```

| Distribution | Observed | Exact |
|---|---:|---:|
| Uniform | 0 | ≈ 0.000001 |
| Bernoulli | 0.68418048 | 0.68393972 |

For the uniform case,

\[
L(s)=\frac{1-e^{-s}}{s}.
\]

The first bulk quadrature node is about `0.00215`. Every evaluated exponential underflows when `s=1e6`.

The Bernoulli quantile has a discontinuity at `0.5` that the fixed quadrature panels do not respect.

**Fix:** Resolve the lower-tail boundary layer adaptively and sum discrete probability masses directly where the support is available.

### M20. The generic MGF divergence heuristic incorrectly rejects Poisson distributions

**Location:** `src/laplace.jl:1324-1330,1373-1375`

```julia
dwell_laplace(Poisson(1.), -2.)
```

**Observed:** `Inf`.

The exact transform is finite,

\[
E[e^{2X}]=\exp(e^2-1)\approx595.2944.
\]

Comparing two extreme quantiles cannot establish divergence of the moment-generating function.

**Fix:** Use the distribution's available MGF or probability-generating function. Avoid declaring mathematical divergence solely from the two-quantile heuristic.

### M21. Near-critical Euler–Lotka growth rates retain cancellation error

**Location:** `src/laplace.jl:1416-1429`

```julia
euler_lotka_r(Exponential(1.), 1+1e-11)
```

**Observed:** approximately `7.47807e-9`.

The exact exponential-dwell solution is

\[
r=R_0-1\approx10^{-11}.
\]

The function flattens `Lg_x` to one near zero and directly evaluates `(1-L)/x` immediately outside that interval.

**Fix:** Use the small-argument moment expansion or a stable `-expm1(log_L)/x` calculation. The dimensionless variable introduced in Round 11 should be retained.

### M22. Laplace transforms overflow intermediate products despite finite answers

**Location:** `src/laplace.jl:1155-1158,1165-1169,1185-1195`

```julia
dwell_laplace(Gamma(0.001,1e200), 1e200)
dwell_laplace(InverseGaussian(1e200,1e200), 1e-200)
dwell_laplace(Weibull(0.001,1e200), 1e200)
```

| Distribution | Observed | Correct value or bound |
|---|---:|---:|
| Gamma | 0 | \(10^{-0.4}\approx0.398107\) |
| Inverse Gaussian | 1 | \(e^{1-\sqrt3}\approx0.480922\) |
| Weibull | 0 | Greater than 0.12 |

For Weibull, restricting the transformed integral to \(t\le(s\theta)^{-\alpha}\) gives

\[
L(s)\ge e^{-1}\left(1-e^{-10^{-0.4}}\right)>0.12.
\]

The product `s*θ` overflows before its logarithm is taken. The inverse-Gaussian expression similarly forms `μ²` prematurely.

**Fix:** Combine logarithms before multiplying extreme scales. Reorder or scale the inverse-Gaussian products so finite dimensionless arguments remain representable.

### M23. Hybrid saltation oracle misses crossings following initial-rate underflow

**Location:** `src/gradients.jl:122-126,142-155`

```julia
hybrid_saltation_sensitivity(
    1.,0.,1.,1.,1.,0.,1.;
    y0=-1000., T=2000.
)
```

**Observed:** `crossed=false`, `t_star=Inf`.

The cumulative hazard is

\[
H(t)=e^{-1000}(e^t-1).
\]

The exact crossing time is

\[
t_*=\log(1+e^{1000})\approx1000,
\]

comfortably inside the integration horizon.

**Fix:** Solve the positive-growth case using a log-domain softplus calculation. Express the derivative terms through the crossing identity to avoid regenerating the overflowing exponential.

## Low Bugs & Doc/Vignette Errors

### L1. Hill waning saturates to NaN

**Location:** `src/waning.jl:59-63`

```julia
HillWaning(1.,10.)(1e40)
```

**Observed:** `NaN`.

The intermediate power overflows, producing `Inf/Inf`. The curve should approach its maximum susceptibility.

**Fix:** For ages above `a50`, use the reciprocal expression `max_sus/(1+(a50/a)^p)`.

### L2. Cavity probabilities lose small positive hazards

**Location:** `src/gradients.jl:948,1055`; `src/discrete_methods.jl:925`

For the two-node example

```julia
network_sir_cavity_exact(
    [0. 0.; 1e-18 0.],
    zeros(2), [1], 1.; n_replicates=2
)
```

the infection probability rounds to zero despite the exact value being approximately `1e-18`.

The expression `1-exp(-H)` cancels completely.

**Fix:** Replace it with `-expm1(-H)` in the corresponding cavity calculations.

### L3. Deterministic Weyl coordinates are incorrectly described as independent

**Location:** `src/noise.jl:635-644,649-657,719-732`; `vignettes/16_deterministic_and_qmc_sellke.qmd:11`

The dwell-coordinate formula is

```julia
dim = 1 + ((sub_slot + 5 * stage_idx) % 32)
```

Consequently, `(sub_id=6, step=1)` and `(sub_id=1, step=2)` both select dimension seven.

For a common sequence index, the coordinates have the form

\[
u_i=\{i\alpha+c_1\},\qquad v_i=\{i\alpha+c_2\}.
\]

Their difference modulo one is constant. They cannot be jointly uniform over the unit square.

Distinct Cranley–Patterson shifts do not remove this deterministic dependence within a trajectory.

**Fix:** Assign distinct Weyl generators to coordinates that must be jointly stratified, or narrow the independence guarantee in the documentation and source comments.

### L4. Non-Markovian vignette identifies the wrong composite competing-risk calculation

**Location:** `docs/src/vignette_nonmarkovian.md:5`; `src/distributions.jl:603,834`; `src/convert.jl:483`

The vignette directs readers to `surrogate_rates_competing` for branching compartments with additional external exits. The converter uses `surrogate_rates_composite`.

For example, consider equally probable branch durations one and three, with an independent external exit at two.

The external exit wins with probability one-half. Treating both branch durations as simultaneously active independent clocks makes the duration-one clock always win.

**Fix:** Identify `surrogate_rates_composite` as the branch-plus-external calculation and reserve `surrogate_rates_competing` for simultaneously active competing clocks.

### L5. Network and household vignette contains undefined problems

**Location:** `docs/src/vignette_networks_hybrid.md:26-31`

The examples call

```julia
solve(prob_net, SellkeNetwork(NetworkContact(g)))
solve(prob_hh, SellkeNetwork(hh; initial_infected=[1]))
```

Neither `prob_net` nor `prob_hh` is defined in that document. The only earlier problem is the 100-person seasonal example, which is incompatible with the displayed 500-node and 4,000-person structures.

**Fix:** Define appropriately sized `SellkeProblem` instances immediately before each example.

### L6. Gamma-frailty incidence formula omits normalization factors

**Location:** `src/laplace.jl:29-34`

The documented incidence expression omits both \(S_0\) and the configurable mean susceptibility.

From

\[
S(H)=S_0(1+\bar aH/k)^{-k},
\qquad \dot H=\beta I,
\]

differentiation gives

\[
\dot S=-\beta I\,S_0\bar a
\left(\frac{S}{S_0}\right)^{1+1/k}.
\]

The current expression is valid under additional normalization assumptions.

**Fix:** Include the omitted factors or explicitly state the normalization used in the displayed formula.

### L7. Uniform-noise docstring overstates resolution

**Location:** `src/noise.jl:115-121,125-128`

The implementation uses

```julia
(Float64(w >> 12) + 0.5) * 2.0^-52
```

This generates \(2^{52}\) distinct midpoint values. The public `draw_uniform` docstring describes a 53-bit uniform.

**Fix:** Describe it as a 52-bit midpoint uniform with endpoints \(2^{-53}\) and \(1-2^{-53}\). The implementation itself need not change.

## Performance & Inefficiencies

These findings concern algorithmic work and allocations. They are excluded from the correctness classifications above.

### P1. Deterministic individual thresholds require quadratic arithmetic

**Location:** `src/noise.jl:541-546,758-783`; `src/solvers/individual.jl:663-672`

`_harmonic_threshold(k,N)` recomputes the first `k` terms for each agent.

Generating all primary thresholds therefore requires

\[
\sum_{k=1}^{N}k=\frac{N(N+1)}2
\]

reciprocal additions. At 100,000 susceptible agents this is approximately five billion terms.

**Fix:** Accumulate the harmonic threshold once per class using the recurrence

\[
q_k=q_{k-1}+\frac1{N-k+1}.
\]

This reduces threshold generation to linear time.

### P2. Volterra competing-clock kernels repeatedly enumerate earlier atoms

**Location:** `src/volterra_limits.jl:134-144,272-280`; `src/distributions.jl:562-588`

Each interval collects atoms from zero through the interval's upper endpoint, then discards atoms before its lower endpoint.

For \(n\) consecutive integer intervals, the work can grow as \(O(n^2)\). The midpoint and initial-cohort kernels both repeat this enumeration.

**Fix:** Collect and sort the relevant atoms once per competing distribution set, then advance interval cursors or use binary searches into the shared support.

### P3. Cavity estimators retain unnecessary replicate-by-node matrices

**Location:** `src/gradients.jl:924-925,958-975`; `src/discrete_methods.jl:906-907,933-949`

Two `Float64` matrices require approximately \(16MN\) bytes for \(M\) replicates and \(N\) nodes.

At 10,000 replicates and 10,000 nodes, these two matrices alone occupy approximately 1.6 GB.

The returned statistics require per-node means and variances plus whole-replicate totals. They can be accumulated online.

**Fix:** Maintain per-node running moments and scalar running moments for the total infection counts. This reduces auxiliary storage from \(O(MN)\) to \(O(N)\).

### P4. SMC temperature bisection allocates a particle vector on every iteration

**Location:** `src/inference_ncp.jl:998-1003,1031-1044`

`_weights_and_ess` allocates a new length-\(P\) vector. The temperature search invokes it up to 30 times while discarding the vector from each intermediate evaluation.

For 100,000 particles, the discarded weight vectors account for approximately 24 MB per complete bisection, before other temporary allocations.

**Fix:** Reuse a scratch vector or calculate ESS using streaming log-sum-exp reductions. Materialize normalized weights only for the accepted temperature.

---

## Audit conclusion

The most important regression tests to add are H1–H5, H8–H14 and M2. These target assumptions that the existing hardening rounds addressed only partially.

In particular, several Round 11 fixes remain incomplete in closely related execution paths:

| Round 11 area | Remaining finding |
|---|---|
| Infinite-horizon likelihood | H1 |
| Discrete competing clocks | H2, H13 |
| NCP bijections | H4 |
| Hazard linearity validation | H6, H7 |
| Observation grid tolerance | H8 |
| Intervention resolution | H9–H11 |
| Incomplete-solution rejection | H12 |
| Hybrid root tolerance | H14 |
| CTMC boundary derivatives | M2 |
| Waning terminal handling | M10–M12 |
| Laplace numerical stability | M16–M23 |
| Deterministic Weyl sequences | L3 |

I found **no additional independently substantiated extension-specific correctness defect** in the reviewed `ext/` code. That conclusion is limited to this audit, particularly because optional-extension integrations were not all exercised end to end.

All proposed changes are narrowly scoped corrections or guards. No repository files were modified.