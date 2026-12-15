# Sellke.jl — Round 16 Adversarial Convergence Audit

**Audited commit:** `77cca8f2e11770a4c1e22b21bc95d634512db706`  
**Runtime:** Julia 1.13.4  
**Scope:** `src/`, `ext/`, `docs/`, `vignettes/`

## Executive summary

| Severity | Confirmed findings |
|---|---:|
| Critical | 0 |
| High | 7 |
| Medium | 16 |
| Low | 7 |
| Performance inefficiencies | 3 |

**Round 16 does not establish correctness convergence.** The most important remaining failures involve intervention bookkeeping, conditional distributions, retrospective inference, discrete-time boundary handling, and numerical transforms.

I verified the runtime findings against the checked-out source using targeted Julia reproductions. The documentation findings were checked against the implementations and corresponding examples. I did not rerun the complete 137,777-test suite, execute every vignette, or exercise every optional extension backend. I made no repository changes.

The findings below apply to the audited HEAD. I have not attributed every defect to Round 15 specifically, since that would require establishing its absence in the preceding commit.

For brevity, ordinary SIR examples below use the following network unless another model is specified.

```julia
using Sellke, Catalyst, Distributions, SciMLBase

sir = @reaction_network begin
    β, S + I --> 2I
    γ, I --> R
end
```

Reproductions use `seed = 1` unless otherwise indicated.

---

## Critical

**No confirmed Critical correctness bugs.**

I found no evidence warranting Critical classification. Several High findings can silently change scientific conclusions for affected model configurations, but I did not establish a pervasive failure of the core Sellke construction.

---

## High

### H1. State pulses bypass heterogeneous infectivity bookkeeping in both Hybrid and Discrete

**Source**

- `src/solvers/hybrid.jl:966-974,4390-4396`
- `src/solvers/discrete.jl:828-836,2146-2152`
- Correct ordinary-entry handling for comparison at `src/solvers/discrete.jl:1605-1619`

**Mechanism**

When a pulse adds individuals to a driven compartment, the implementation inserts new threshold-pool entities, discards their returned IDs, and assigns the raw population count to `u_eff`.

It consequently bypasses the individual infectivity draws, `driven_inf_weights` registration, and infectivity-kernel registration performed for ordinary entrants.

**Reproduction**

```julia
rn = @sellke_network begin
    @species I(t) [infectivity = Dirac(0.0)]
    β, S + I --> 2I
    γ / (1 + I), I --> R
end

iv = ScheduledIntervention(
    1.0, Pair[];
    state_pulses = [StatePulse(:add, nothing, :I, 1, false)]
)

p = SellkeProblem(
    rn, [:S=>2, :I=>0, :R=>0], (0.0, 2.0),
    [:β=>100.0, :γ=>1e-6];
    interventions=[iv], seed=1
)

solve(p, SellkeHybrid())[:S]
solve(p, SellkeDiscrete(dt=1.0))[:S]
```

Both solvers finish with **zero susceptibles**. The Hybrid susceptible trajectory is `[2,2,1,0,0]` and the Discrete trajectory is `[2,2,0]`.

The inserted infective has deterministically zero infectivity. Both susceptibles must remain susceptible.

**Minimal fix**

Reuse the ordinary driven-entry bookkeeping for pulse additions and transfers. Retain each inserted entity ID, initialize its weight, update weighted occupancy, and register any active kernel. Audit the corresponding removal paths for inverse bookkeeping.

### H2. A nonzero time origin can silently remove a complete chain-binomial generation

**Source:** `src/convert.jl:2405-2410,2437-2443`

**Mechanism**

The number of complete generations is calculated using

```julia
floor(Int, (t1 - t0) / dt_use + 1e-12)
```

The absolute-time-aware tolerance calculated immediately beforehand is absent from this calculation. Cancellation in `t1 - t0` can therefore classify a complete generation as a partial remainder. Probability mode holds the state constant during that remainder.

**Reproduction**

```julia
p = SellkeProblem(
    sir, [:S=>1, :I=>1, :R=>0],
    (738000.0, 738000.1),
    [:β=>1.0, :γ=>1.0]
)

dp = DiscreteProblem(p; dt=0.1, hazard_mode=:probability)
solve(dp, SellkeChainBinomial())
```

Here `(t1-t0)/dt ≈ 0.999999999767`.

| Solver or origin | Final `(S,I,R)` |
|---|---|
| Chain-binomial, shifted origin | `(1,1,0)` |
| Chain-binomial, origin zero | `(0,1,1)` |
| Native Discrete, shifted origin | `(0,1,1)` |

Both transitions are deterministic.

**Minimal fix**

Compare the nearest reconstructed generation boundary `t0 + n*dt` with `t1` using the bounded ULP-aware time tolerance before deciding whether to floor the generation count. Share this logic with the native discrete solver.

### H3. Retrospective counterfactual replay loses temporary non-carry dwell changes

**Source:** `src/sensitivity.jl:699-718,722-745`

**Mechanism**

The mixed-epoch protection stores only the final pre-intervention parameter value for each parameter. It compares the original autonomous specification with the specification constructed from those final values.

A temporary dwell change followed by a reset passes this check, even when an occupant entered during the temporary regime and is still active.

**Reproduction**

```julia
rn = @sellke_network begin
    β, S + I --> 2I
    ~ Dirac(τ), I --> R
end

ivs = [
    ScheduledIntervention(
        1.0, [:β=>1000.0, :τ=>20.0];
        carry_autonomous=false
    ),
    ScheduledIntervention(
        2.0, [:β=>0.0, :τ=>5.0];
        carry_autonomous=false
    )
]

p = SellkeProblem(
    rn, [:S=>1, :I=>1, :R=>0], (0.0, 8.0),
    [:β=>0.0, :τ=>5.0];
    interventions=ivs, seed=1
)

s = solve(p, SellkeHybrid(); save_events=true)

r = retrospective_counterfactual(
    p, s, 3.0, nothing,
    s -> Float64(s[:R][end]);
    n_replicates=2
)
```

The observed secondary infection occurs at `1.0029561384514234`. Its deterministic recovery occurs after time 21. The founder recovers at time 5.

- Observed final recoveries — `1`.
- `r.counterfactual.mean_base` — `2.0`.

The reconstructed baseline is deterministically wrong.

**Minimal fix**

Check all intervening autonomous-law epochs against the entry times of surviving occupants. At minimum, reject potentially mixed histories under the existing `allow_approximate_ages=false` contract, including change-and-reset sequences.

### H4. Wrapped infinite latent periods silently bias rare-event probabilities

**Source**

- `src/distributions.jl:575-600`
- `src/rare_events.jl:597-603,815-823`

**Mechanism**

`_prob_at_inf` recognizes several distributions and mixtures, but falls through to zero for `LocationScale`. A finite positive affine transformation preserves a positive atom at infinity.

The rare-event reduction consequently treats every exposed founder as certain to become infectious.

**Reproduction**

Use the SEIR network

```julia
rn = @reaction_network begin
    β, S + I --> E + I
    σ, E --> I
    γ, I --> R
end
```

with the following dwell overrides.

```julia
latent = LocationScale(
    1.0, 1.0,
    DiscreteNonParametric([1.0, Inf], [0.5, 0.5])
)

exits = [
    (:E=>:I) => latent,
    (:I=>:R) => Dirac(1.0)
]
```

Set `S=1`, `E=1`, `I=R=0`, `β=1`, `σ=0.5`, `γ=1`, and `tspan=(0.0,Inf)`.

`rare_event_final_size(p,1).prob` returns **0.6321205588285577**, with zero estimated standard error.

The correct probability is

\[
\frac12(1-e^{-1})=0.3160602794142788.
\]

Half the latent founders never become infectious.

**Minimal fix**

Implement recursive infinite-atom evaluation for finite positive-scale `LocationScale` wrappers. The existing rejection of unsupported latent stages will then operate correctly.

### H5. Explicit zero-age founders receive an incorrect path likelihood

**Source**

- `src/distributions.jl:2108-2119,2194-2204`
- `src/diagnostics.jl:1120-1122,1221-1224`

**Mechanism**

An explicit `InitialHistory` samples dwell times conditional on strict survival past the supplied age. This includes an explicitly supplied age of zero.

The likelihood subtracts the initial survival normalization only when `init_age > 0.0`. Thus an explicit zero-age founder becomes indistinguishable from an unconditioned fresh entrant.

**Reproduction**

```julia
rn = @sellke_network begin
    β, S + I --> 2I
    ~ Binomial(1, 0.5), I --> R
end

p = SellkeProblem(
    rn, [:S=>0, :I=>1, :R=>0], (0.0, 2.0),
    [:β=>0.1];
    initial_condition=InitialHistory(:I=>[0.0])
)

s = solve(p, SellkeIndividual(); save_events=true)
loglikelihood_sellke_path(s)
```

The result is `-0.6931471805599453`.

Given `D > 0`, this founder must recover at time 1. Its log-likelihood is exactly zero. The same error occurs for the right-censored trajectory ending at `0.5`.

**Minimal fix**

Retain an explicit indicator that the founding dwell was conditioned on survival. Apply the normalization for conditioned founders even when their age equals zero, including the censored scoring path.

### H6. Continuous parameter bijections silently discard censored prior atoms

**Source:** `src/inference_ncp.jl:593-597,676-678,813-823,866-876,1058-1066`

**Mechanism**

`_make_bijection` accepts any `ContinuousUnivariateDistribution`. A censored continuous distribution can nevertheless have positive point mass at a support boundary.

The log or logit parameterization and ordinary density Jacobian cannot represent that mixed measure. The sampler therefore targets the wrong posterior.

**Reproduction**

Use ordinary SIR with `S=I=1`, `R=0`, `β=0.5`, `γ=1`, and horizon 1.

```julia
prior = censored(Normal(), lower=0.0)

r = ncp_elliptical_slice(
    p, [:β=>prior], s -> 0.0;
    n_samples=100, burnin=10
)
```

The constant likelihood makes the posterior equal to the prior. Exactly half its probability mass should be at zero.

The reproduced chain returned **zero boundary draws**, with minimum sampled value approximately `0.1761`. The structural problem is the continuous transformation itself, independently of this finite sample.

The SMC initialization also explicitly moves boundary samples into the interior.

**Minimal fix**

Reject parameter priors with positive boundary atoms in `_make_bijection`, using the existing continuous-prior validation mechanism. Apply the check consistently across the inference methods sharing this helper.

### H7. Fractional discrete support is silently replaced by an integer lattice

**Source**

- `src/distributions.jl:516-525,640-644,734-735,767-774,866-885,1551-1573`
- `src/laplace.jl:1496-1507`

**Mechanism**

Several generic fallback paths infer integer-valued support from `DiscreteUnivariateDistribution`, or from integer-valued support endpoints. Neither inference holds for mixtures of fractional Dirac atoms or wrapped nonparametric distributions.

This affects routing probabilities, residual-life sampling, and Laplace transforms.

**Verified reproductions**

1. **Competing risks**

```julia
d = MixtureModel([Dirac(0.5), Dirac(1.5)])

surrogate_rates_competing(
    UnivariateDistribution[d, Exponential()]
).probs
```

Returned `[0.0,1.0]`. The correct probability of the first clock winning is

\[
\tfrac12(e^{-0.5}+e^{-1.5})=0.4148304099.
\]

2. **Residual life**

For the same `d`, conditional on age `0.8`, only the atom at `1.5` survives. The returned residual is `1.2`, whereas the only possible residual is `0.7`.

For

```julia
truncated(
    DiscreteNonParametric([0.5,1.5,2.5], [0.2,0.5,0.3]),
    lower=0.0
)
```

at age `0.7`, the returned residual is `2.3`. This implies a total dwell of `3.0`, outside the distribution's support.

3. **Laplace transform**

```julia
d = MixtureModel([Dirac(0.0), Dirac(0.5), Dirac(1.0)])
dwell_laplace(d, 1.0)
```

Returned approximately `0.45595981`. The correct transform is approximately `0.65813678`.

**Minimal fix**

Restrict integer enumeration, flooring, rounding, and unit-step corrections to distributions known to have integer support. Recursively enumerate mixture and wrapper support where available. Evaluate mixture Laplace transforms by weighted component transforms.

---

## Medium

### M1. Discrete network zero-duration progression references undefined variables

**Source:** `src/solvers/discrete.jl:2261,2332-2346,2992-3048,3116-3165`

**Mechanism**

The post-step instantaneous-exit drain uses `has_global` and `glob_I_eff`. The surrounding network implementation uses different state variables. The drain also updates local exposure using raw edge-weight multiplication, bypassing the ordinary probability-mode edge hazard transformation.

**Reproduction**

```julia
rn = @sellke_network begin
    β, S + I --> E + I
    ~ Dirac(0.0), E --> I
    ~ Dirac(5.0), I --> R
end
```

Set `S=I=1`, `E=R=0`, `β=1`, and `tspan=(0.0,1.0)`.

```julia
solve(p, SellkeDiscrete(
    dt=1.0,
    hazard_mode=:probability,
    contact=complete_network(2; weight=1.0),
    initial_infected=[1]
))
```

This throws `UndefVarError: has_global`.

**Minimal fix:** Route instantaneous network transitions through the ordinary donor removal and insertion logic, including global exposure accounting and `edge_step_hazard`.

### M2. Partial probability-mode steps break `saveat` and omit severity

**Source:** `src/solvers/discrete.jl:1084-1100,1143-1148,2156-2165`

**Mechanism**

The partial-final-step branch accesses an undefined local `save_cursor`, returns before severity integration, and records the endpoint independently of the outer recording loop.

**Reproduction**

Use `S=0`, `I=1`, `R=0`, `β=0.1`, recovery `Dirac(5.0)`, and `tspan=(0.0,0.5)`.

```julia
alg = SellkeDiscrete(dt=1.0, hazard_mode=:probability)
solve(p, alg; saveat=[0.5])
```

This throws `UndefVarError: save_cursor`.

Without `saveat`, the returned times are `[0.0,0.5,0.5]`, and infectious severity is zero. The correct accumulated infectious person-time is `0.5`.

**Minimal fix:** Integrate the held state over the remainder, use `st.save_cursor` for strictly intermediate grid points, and leave endpoint recording to the outer loop.

### M3. Discrete zero-duration events are mishandled at initial and terminal boundaries

**Source:** `src/solvers/discrete.jl:993-1006,1970-1978,2017-2027,2146-2165`

**Mechanism**

Initial observations are recorded before draining zero-duration founder exits. Terminal interventions can similarly schedule instantaneous exits after the final drain, leaving no subsequent iteration to process them.

**Reproduction**

With one initial infective and recovery `Dirac(0.0)`:

```julia
solve(p, SellkeDiscrete(dt=1.0);
      saveat=[0.0,0.5,1.0], save_events=true)
```

The infection count is `[1,0,0]`, even though the event ledger records recovery at zero. The corresponding Individual trajectory is `[0,0,0]`.

A zero-length horizon never drains the founder exit. A pulse adding one infective with the same dwell at the terminal time leaves `I=1` in Discrete, while Hybrid correctly produces `I=0,R=1`.

**Minimal fix:** Drain instantaneous autonomous events before recording each right-continuous boundary state, including initialization and terminal interventions.

### M4. Inverse-Gaussian frailty still produces `NaN` with actual ForwardDiff duals

**Source**

- `src/laplace.jl:294-314,373-380,611-619,686-694`
- `test/test_review_v15_regressions.jl:46-57`

**Mechanism**

The positive-pressure log-domain branch compares a dual number directly with `zero(Hf)`. A ForwardDiff dual with primal value zero and positive derivative can satisfy this comparison.

The resulting evaluation differentiates expressions containing `log(0)`.

**Reproduction**

```julia
using ForwardDiff

m = InverseGaussianFrailty(0.5)

ForwardDiff.derivative(h -> survival_laplace(m,h), 0.0)
ForwardDiff.derivative(h -> survival_laplace_deriv(m,h), 0.0)
```

Both return `NaN`. The exact derivatives are `-1.0` and `1.5`, respectively.

Differentiating `effective_hazard` and `remaining_susceptibility_var` at zero also returns `NaN`.

The Round 15 regression uses a custom dual implementation that does not detect this behavior.

**Minimal fix:** Select the positive-pressure branch using `_primal_f64(Hf) > 0.0`. Retain the dual-valued algebraic expression at zero. Add a regression using actual ForwardDiff.

### M5. Vaccine and multi-hit hazard functions reject ForwardDiff pressure inputs

**Source:** `src/laplace.jl:623,643-645,656-657,697-699,710-711,723`

**Mechanism**

The specialized implementations convert the pressure argument directly to `Float64`, preventing dual propagation.

**Reproduction**

```julia
for m in (
    LeakyVaccine(0.5,0.5),
    AllOrNothingVaccine(0.5,0.5),
    MultiHitThreshold(Weibull(2.0,1.0))
)
    ForwardDiff.derivative(h -> effective_hazard(m,h), 0.0)
end
```

Each method throws `MethodError` converting a ForwardDiff dual to `Float64`. The same failure occurs for `remaining_susceptibility_var`.

**Minimal fix:** Preserve the pressure's numeric type throughout arithmetic. Use primal extraction only for branch decisions, and return appropriately promoted constants.

### M6. Censored continuous clocks invalidate legitimate first-index ties in path likelihoods

**Source:** `src/diagnostics.jl:798-827,1111-1119`

**Mechanism**

`_logsurv_ge_ad` handles inclusive survival for Dirac and discrete distributions, then delegates other laws to strict survival. A censored continuous distribution can have a finite positive endpoint atom.

**Reproduction**

```julia
rn = @sellke_network begin
    β, S + I --> 2I
    ~ Dirac(1.0), I --> R
    ~ censored(Exponential(), upper=1.0), I --> D
end
```

Use `S=0`, `I=10`, `R=D=0`, `β=0.1`, horizon 2, and `SellkeIndividual()` with event saving.

Three individuals take the first route at the tied endpoint. `loglikelihood_sellke_path` returns `-Inf`.

The lower-priority clock's inclusive survival is `exp(-1)`, contributing `-1` for each such tie.

**Minimal fix:** Include the finite endpoint atom when evaluating inclusive survival for censored continuous laws, using stable log-space addition.

### M7. Quantile carry incorrectly preserves a censored endpoint after a dwell change

**Source:** `src/distributions.jl:1352-1388`, `src/solvers/hybrid.jl:3290-3301`

**Mechanism**

The randomized atom treatment is restricted to discrete distributions. A continuous law with an upper censoring atom reaches the generic branch, where strict survival at the cap is zero. The nonfinite fallback then returns the old dwell unchanged.

**Reproduction**

```julia
carry_conditional_residual(
    censored(Exponential(), upper=1.0),
    Exponential(),
    0.5, 1.0;
    u_carry=0.5
)
```

Returned `1.0`. The correct randomized conditional survival mapping gives `1 + log(2) ≈ 1.69314718`.

The returned value remains unchanged when the supplied random quantile varies.

**Minimal fix:** Detect a positive atom at the realized old dwell independently of the distribution's continuous/discrete type classification. Reuse the randomized survival-jump calculation.

### M8. Strict residual sampling permits zero-duration draws from lower-censored continuous laws

**Source:** `src/distributions.jl:1460-1468,1482-1484`

For this and subsequent residual examples, the directly tested helper is

```julia
res(d,a) = sample_conditional_residual(
    SellkeNoise(1), d, a, Sellke.LANE_INIT,
    UInt64(1), 1, 1
)
```

**Mechanism**

At age zero, the fast path draws unconditionally whenever the distribution is classified as continuous. Lower censoring can place positive probability exactly at zero.

**Reproduction**

```julia
res(censored(Normal(-1.0,1.0), lower=0.0), 0.0)
```

Returned `0.0`, violating the documented strict condition `D > age`.

**Minimal fix:** Use unconditional sampling at zero only when inclusive sampling is requested or the distribution has zero probability at the boundary.

### M9. Upper censoring of discrete clocks omits probability mass at the censoring point

**Source:** `src/distributions.jl:624-632,699-708,1051-1054`

**Mechanism**

The upper endpoint receives `P(X > hi)`. Interior atom processing explicitly excludes `X == hi`. The required endpoint mass is `P(X ≥ hi)`.

**Reproduction**

```julia
d = censored(Binomial(2,0.5), upper=1)

surrogate_rates_competing(
    UnivariateDistribution[d, Exponential()]
).probs
```

The first probability is approximately `0.419049755`.

The censored variable has mass `0.25` at zero and `0.75` at one, giving

\[
P(D_1<D_2)=0.25+0.75e^{-1}
=0.5259095809.
\]

**Minimal fix:** Include original equality mass in the upper censoring atom and its enumeration condition. Handle coincident lower and upper bounds without double counting.

### M10. Far-tail one-sided truncation produces astronomically incorrect residuals

**Source:** `src/distributions.jl:543-559,1407-1415,1442-1452`

**Mechanism**

The truncated log-survival normalization uses `log(Float64(d.tp))`. A representable log probability can correspond to an underflowed ordinary probability.

The normalization becomes `-Inf`, the resulting log survival is clamped to zero, and root finding eventually returns an unbracketed extreme value.

**Reproduction**

```julia
res(truncated(Exponential(), lower=800.0), 801.0)
res(Exponential(), 801.0)
```

| Distribution | Residual |
|---|---:|
| Lower-truncated exponential | `9.683495815112905e26` |
| Ordinary exponential | `1.3165669595952632` |

By memorylessness, the results on the same exponential noise draw must agree.

**Minimal fix:** Compute the truncation normalizer directly from base-distribution log survival, using stable log differences for finite upper bounds. Require a valid root bracket before returning a finite residual.

### M11. Generic Laplace quadrature misclassifies finite exponential moments as divergent

**Source:** `src/laplace.jl:1513-1519,1548-1575,1658,1679-1698`

**Mechanism**

For negative transform arguments, the fallback reports divergence whenever the final numerical integration panel remains sufficiently large relative to the accumulated integral.

A slowly converging finite moment also satisfies that heuristic.

**Reproduction**

```julia
d = truncated(Exponential(), lower=0.0)

dwell_laplace(d, -0.9)
euler_lotka_r(d, 0.1)
```

The transform returns `Inf`. The growth-rate calculation throws `DomainError`.

The wrapper leaves the exponential distribution unchanged. Its transform is `1/(1-0.9) = 10`, and the corresponding growth rate is `-0.9`.

**Minimal fix:** Delegate redundant truncations to their underlying distribution and implement the elementary shifted-exponential transform for one-sided exponential truncation. Avoid treating an unresolved quadrature tail as proof of divergence.

### M12. Rao–Blackwell inference calls a nonexistent helper for affine discrete priors

**Source:** `src/solvers/final_size.jl:1112,1145-1151,1287`

**Mechanism**

The `LocationScale` branch calls `_truncated_prior_weight_and_draw`, which is undefined. The actual interval integration helper is `_prior_interval_mass_and_sample`.

**Reproduction**

```julia
rao_blackwell_posterior(
    sir,
    [:S=>1, :I=>0, :R=>0],
    [:β=>0.5, :γ=>1.0],
    0,
    LocationScale(0.1,0.2,Binomial(2,0.5)),
    1
)
```

This throws `UndefVarError: _truncated_prior_weight_and_draw`.

**Minimal fix:** Recursively call `_prior_interval_mass_and_sample` with affine-transformed bounds, then transform the sampled value back.

### M13. Rao–Blackwell inference loses prior mass at the inclusive lower endpoint

**Source:** `src/solvers/final_size.jl:1201-1225,1287`

**Mechanism**

The generic continuous-prior branch computes the probability using `cdf(hi)-cdf(lo)`. This implements `(lo,hi]` for distributions with atoms, whereas the final-size interval is `[lo,hi)`.

**Reproduction**

```julia
rao_blackwell_posterior(
    sir,
    [:S=>1, :I=>0, :R=>0],
    [:β=>0.5, :γ=>1.0],
    0,
    censored(Normal(), lower=0.0),
    1
)
```

With no infectious founders, zero final infections are certain for every prior-supported transmission rate.

The returned evidence is `0.5`. The correct evidence is `1.0`. The missing half is the prior atom at zero.

**Minimal fix:** Evaluate left-limit CDFs at both interval endpoints for mixed laws. Apply the same endpoint convention to conditional sampling.

### M14. `beta_interval` still follows noninfectious closed cycles until the hop limit

**Source:** `src/solvers/final_size.jl:167-177,233,317-361,816-818,867-869,898-900,958-960`

**Mechanism**

The final-size solver constructs a reachability mask that terminates autonomous progression inside closed, epidemiologically inactive classes.

The corresponding calls from `beta_interval` omit this mask.

**Reproduction**

```julia
rn = @reaction_network begin
    β, S + I --> 2I
    γ, I --> R1
    a, R1 --> R2
    b, R2 --> R1
end

beta_interval(
    rn,
    [:S=>1, :I=>1, :R1=>0, :R2=>0],
    [:β=>1.0, :γ=>1.0, :a=>1.0, :b=>1.0],
    0, SellkeNoise(1)
)
```

The computation eventually throws the ten-million-hop progression error. The recovery cycle contributes no further infection pressure.

**Minimal fix:** Extract and share the existing reachability computation, then pass its mask to every interval-inference autonomous accumulation call.

### M15. Ball's exact final-size oracle fails for infinite infectious periods

**Source:** `src/oracles.jl:658-660,669-671,686-694`

**Mechanism**

For `Dirac(Inf)`, positive transform arguments give zero. The recurrence divides previously calculated probabilities by powers of this zero transform.

For `Exponential(Inf)`, the zero-argument transform additionally evaluates `0 * Inf`.

**Reproduction**

```julia
ball_final_size_exact(2,1,1.0,3,Dirac(Inf))
ball_final_size_exact(1,1,1.0,2,Exponential(Inf))
```

Both encounter nonfinite arithmetic and throw.

The exact PMFs are `[0,0,1]` and `[0,1]`, respectively. A permanently infectious founder eventually infects every susceptible at positive transmission rate.

**Minimal fix:** Handle the no-founder, zero-transmission, and surely-infinite infectious-period cases explicitly. Rearrange the triangular recurrence to use nonnegative powers of the transform after multiplying through by the common denominator.

### M16. Ball's high-precision fallback silently performs Float64 quadrature

**Source:** `src/oracles.jl:643-648,680-681,695-699`

**Mechanism**

The documented high-precision quadrature fallback executes

```julia
BigFloat(dwell_laplace(dwell, Float64(θ)))
```

The transform has already lost precision before conversion to `BigFloat`. The ill-conditioned triangular recurrence amplifies the error.

**Reproduction**

```julia
a = ball_final_size_exact(40,1,1.0,41,Exponential())

b = ball_final_size_exact(
    40,1,1.0,41,
    truncated(Exponential(), lower=0.0)
)

maximum(abs.(a .- b))
```

The maximum absolute PMF discrepancy is approximately `2.3038324e-4`, despite the distributions being identical.

At `n=45`, `N=46`, the wrapped version throws with a minimum computed probability of approximately `-0.0262659`.

Increasing `bits` cannot recover the discarded transform precision.

**Minimal fix:** Unwrap redundant distribution wrappers before dispatch. For genuinely generic laws, evaluate the transform at the working precision or explicitly reject cases for which the advertised precision cannot be supplied.

---

## Low

### L1. Binomial reporting loses precision for extremely large counts with a small observed tail

**Source:** `src/observations.jl:431-445`

**Mechanism**

The stable central approximation requires both count tails to exceed 1024. When one tail is small, the fallback subtracts nearly equal, enormous `loggamma` values.

**Reproduction**

```julia
observation_loglikelihood(
    BinomialReporting(1e-15),
    [10^15], [1]
)
```

Returned approximately `-3.53877639491`. The exact answer is approximately `-1.0`, since `np=1` and the probability is `(1-p)^(n-1)`.

**Minimal fix:** Calculate the log binomial coefficient using a short product or sum of logarithms when `min(y,n-y)` is small.

### L2. Negative-binomial reporting returns `NaN` for finite extreme parameters

**Source:** `src/observations.jl:514-521,557-561`

**Mechanism**

The small-count stabilization is skipped when the dispersion and mean are comparably large. The fallback then encounters both overflowing gamma terms and an overflowing `ϕ+μ`.

**Reproduction**

```julia
observation_loglikelihood(
    NegativeBinomialReporting(1.0,1e308),
    [1e308], [1]
)
```

Returned `NaN`. The mathematical log probability is finite,

\[
\log(\phi)-(\phi+1)\log 2.
\]

**Minimal fix:** Use the short rising-factorial calculation for small integer observations independently of the dispersion-to-mean ratio. Evaluate probability ratios using scaled or log-domain expressions.

### L3. Degree-PGF selection moments underflow prematurely

**Source:** `src/laplace.jl:324-329,605-607,676-681`

**Mechanism**

The generic variance implementation evaluates products and squares of survival probabilities. These can underflow long before the conditional moments become small.

The generic effective hazard also returns zero whenever the survival transform underflows.

**Reproduction**

```julia
m = DegreePGF(Poisson(1000))

remaining_susceptibility_var(m, 0.6)
effective_hazard(m, 2.0)
```

| Quantity | Returned | Exact |
|---|---:|---:|
| Variance at `0.6` | `NaN` | `548.8116361` |
| Hazard at `2.0` | `0.0` | `135.3352832` |

Exponential tilting of a Poisson degree law gives a Poisson law with mean `1000exp(-H)`.

**Minimal fix:** Implement the tilted moments directly for the existing `DegreePGF` distribution families, starting with the elementary Poisson expression.

### L4. Fully effective leaky vaccination produces `NaN` at infinite pressure

**Source:** `src/laplace.jl:321-322`

**Mechanism**

The protected fraction evaluates `exp(-(1-efficacy)*H)`. With unit efficacy and infinite pressure, this becomes `exp(-0*Inf)`.

**Reproduction**

```julia
survival_laplace(LeakyVaccine(0.5,1.0), Inf)
```

Returned `NaN`. Exactly half the population is completely protected, so the limiting survival probability is `0.5`.

**Minimal fix:** Return the unit exponential factor explicitly when the susceptibility multiplier equals zero.

### L5. Surrogate-rate fast paths mishandle zero weights and extreme exponential scales

**Source:** `src/distributions.jl:439-445,810-819`

**Mechanism and reproductions**

The branching mean includes zero-weight infinite dwell times.

```julia
surrogate_rates_branching(
    [1.0,0.0], [Dirac(2.0),Dirac(Inf)]
)
```

This throws because `0*Inf` contaminates the mean. The correct mean is `2.0`, with rates `[0.5,0.0]`.

The exponential competing-risk fast path normalizes unscaled rates directly.

```julia
surrogate_rates_competing(
    [Exponential(Inf),Exponential(Inf)]
).probs
```

Returns `[NaN,NaN]`. Both clocks are infinite, so the existing first-index tie convention gives `[1,0]`.

Likewise, two `Exponential(1e-308)` clocks produce probabilities `[0,0]` and mean zero. The correct probabilities are `[0.5,0.5]`, with mean `5e-309`.

**Minimal fix:** Skip zero-weight branches in mean accumulation. Normalize exponential rates through a common scale and handle the all-zero-rate case explicitly.

### L6. The non-Markovian documentation suggests an invalid default ODE conversion

**Source**

- `docs/src/vignette_nonmarkovian.md:5,10-19,38-45`
- `src/convert.jl:1015-1028,1736-1738`

**Mechanism**

The documentation describes the composite surrogate as available through `ODEProblem(prob)` while presenting a model containing non-exponential dwell laws.

The actual converter defaults to `approximate=:none`. It additionally rejects the illustrated `GrowthAge` initialization.

**Reproduction**

Using the documented `prob_grow`, `ODEProblem(prob_grow)` fails. Changing only the initialization to `:fresh` still fails without an explicit approximation.

The following conversion succeeds.

```julia
ODEProblem(
    remake(prob_grow; initial_condition=:fresh);
    approximate=:markov_surrogate
)
```

**Minimal fix:** Document the explicit approximation keyword and supported initial conditions. Explain that replacing the growth-age initialization changes the initialized population's age distribution.

### L7. Two vignette claims overstate solver and diagnostic guarantees

**Sources**

- `vignettes/27_discrete_time_sellke.qmd:156`
- `src/solvers/discrete.jl:1271-1275,1622-1638`
- `vignettes/24_transmission_trees_and_diagnostics.qmd:62,66`
- `src/diagnostics.jl:50-57,65-79,96-115`

**Discrete-time semantics**

Vignette 27 says newly infected individuals cannot recover during the same step.

Using `S=I=1`, `E=R=0`, `β=1`, probability mode, `dt=1`, and the reactions

```julia
β, S + I --> E + I
~ Dirac(0.0), E --> R
~ Dirac(5.0), I --> R
```

produces an infection and recovery ledger with times `[1.0,1.0]`. The implementation deliberately drains zero-duration exits immediately.

**Residual diagnostics**

Vignette 24 describes applicability to any uncoarsened trajectory. The implementation rejects discrete, network, custom-threshold, heterogeneous, and several other trajectories.

It also presents the Kaplan–Meier discrepancy as the full supremum. The implementation evaluates only post-jump values at observed event times.

For one uncensored residual at `q=3`, the implemented error is `exp(-3) ≈ 0.04979`. The full supremum includes the left-hand limit `1-exp(-3) ≈ 0.95021`.

The underlying independent exponential thresholds should also be distinguished from their jointly censored observations under a common realized epidemic pressure.

**Minimal fix:** State the zero-duration exception in Vignette 27. Restrict Vignette 24 to the supported model class and describe the implemented post-event maximum accurately, or include left-hand limits in the calculation.

---

## Performance Inefficiencies (Non-Bugs)

These are independently source-verifiable opportunities. I have not assigned correctness severities to them or claimed benchmarked speedups.

### P1. Unused perturbation matrix allocated for every Volterra fluctuation path

**Source:** `src/volterra_limits.jl:967-973,1072-1076,1131-1136`

The fluctuation simulation allocates

```julia
δ_in = zeros(Float64, n_steps, n_sp)
```

and increments it in two transition paths. The matrix is never subsequently read. The actual cohort calculations consume `δS_coh`.

For 10,000 steps and 100 species, this is approximately **8 MB of unnecessary allocation per fluctuation path**, plus redundant writes.

**Recommendation:** Remove `δ_in` and its two updates. Retain the existing cohort accumulators.

### P2. Competing-clock Volterra preprocessing repeatedly enumerates historical atoms

**Source:** `src/volterra_limits.jl:156-166,312-320`, `src/distributions.jl:767-774`

For every age interval, `_competing_interval_weights!` collects all atoms from zero through the interval's upper bound, filters them to the current interval, sorts them, and removes duplicates.

The initial-cohort and midpoint-cohort calculations repeat this independently.

For long discrete-support clocks, the resulting enumeration can grow quadratically with the number of age steps, even when each interval contains only one new atom.

**Recommendation:** Precompute the sorted unique atom support once per competing specification through the maximum required age. Use monotone cursors or binary searches to obtain each interval's atom slice.

### P3. CTMC uniformization allocates a fresh probability vector on every iteration

**Source:** `src/oracles.jl:448-453,473-475`

The uniformization loop repeatedly executes

```julia
v = vec(v' * P)
```

This allocates a new matrix-vector product result for every Poisson term. The cost becomes substantial for large state spaces and large `q*t`.

**Recommendation:** Preallocate a second vector, perform the update with `mul!` and `transpose(P)`, and swap the two buffers after each iteration. This preserves the recurrence while eliminating the repeated result allocation.