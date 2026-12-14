# Round 11 Bug-Hunting & Regression Audit — Sellke.jl

**Audited commit:** `4b2782ec85ea7431c161ea5eb53c8ea13429344c`  
**Runtime:** Julia 1.13.4, project environment  
**Method:** Read-only source inspection, Round 10 diff review, regression testing and independent numerical counterexamples. No subagents or repository modifications.

### Results

| Severity | Confirmed findings |
|---|---:|
| Critical | 1 |
| High | 7 |
| Medium | 12 |
| Low and documentation | 7 |
| **Total** | **27** |
| Performance observations, excluded from bug count | 3 |

Both regression runs passed.

| Test run | Passed | Failed |
|---|---:|---:|
| Round 10 regression suite | 104 | 0 |
| Complete repository test suite | 136,287 | 0 |

Every counterexample reported below was executed using `/Users/sdwfrost/.juliaup/bin/julia --project=.`. The complete suite used the existing `vignettes` environment on Julia's `LOAD_PATH` to resolve test dependencies.

The findings include incomplete Round 10 fixes, regressions introduced by the remediation and previously untouched defects. Severity reflects the consequences of the demonstrated failure.

---

## Critical Bugs

### R11-C1. Combined infection and vaccination groups silently discard heterogeneous infectivity

**Locations:** `src/solvers/individual.jl:220–223,286,444,484–486,979–985,1125–1132`, `src/solvers/discrete.jl:383–390`

**Related fix:** R10-M15.

The Round 10 transmission-tree fix correctly identifies infection reactions inside mixed groups, but the hazard compiler still determines infectivity weighting from the entire group's classification.

A mixed infection/vaccination group receives `is_infection_group = false`. Line 444 propagates that flag to every constituent reaction. Lines 484–486 consequently assign `het_rx_mode = 0` even to the infection reaction.

The resulting infection hazard uses the raw infectious population instead of its infectivity-weighted count.

**Verified reproduction**

```julia
rn = @sellke_network begin
    @species S(t) I(t) [infectivity = Dirac(0.)] V(t) R(t)
    1.,   S + I --> 2I
    0.01, S --> V
    0.1,  I --> R
end

p = SellkeProblem(rn,
    [:S=>30, :I=>1, :V=>0, :R=>0],
    (0., 10.), []; exit_grouping=:combined)

for alg in (SellkeIndividual(), SellkeOrderStat(),
            SellkeHybrid(), SellkeDiscrete(; dt=.1))
    s = solve(p, alg; seed=2)
    @show maximum(s[:I])
end
```

| Solver | Peak infectious count |
|---|---:|
| `SellkeIndividual` | 31 |
| `SellkeOrderStat` | 31 |
| `SellkeHybrid` | 31 |
| `SellkeDiscrete` | 31 |

Every individual has identically zero infectivity. The mathematically possible maximum is **one**.

The compiled `het_rx_mode` was `[0,0]` under `:combined` and `[2,0]` under `:role`. All four corresponding `:role` simulations produced zero secondary infections.

With transmission-tree recording enabled, both individual and discrete solvers constructed **31-node trees** under `:combined`, versus one node under `:role`.

This is a cross-engine violation of the epidemic probability law.

---

## High Bugs

### R11-H1. CHV and quadrature inversion remain dependent on the absolute calendar origin

**Locations:** `src/solvers/hybrid.jl:1976–1986,1994–2001,2573–2594`

**Related fixes:** R10-H16, R10-C1.

The new CHV hazard tolerance is reached only after an independent calendar-time gate:

```julia
tol_t = max(inv_alg.abstol,
            inv_alg.reltol * max(1.0, abs(t_limit)))
if y_end[1] < t_limit - tol_t
```

At calendar time `1e9`, default CHV relative tolerance makes `tol_t` approximately 100 time units. A genuine crossing within a 1.5-unit simulation is discarded.

Quadrature bisection has the analogous problem at line 2576. Its initial bracket can already satisfy the stopping condition, causing the midpoint to be accepted without refinement.

**Verified reproduction**

```julia
rn = @sellke_network begin
    (1., ~ Dirac(1.)), L --> A
end

p = SellkeProblem(rn, [:L=>1,:A=>0],
                  (1e9, 1e9+1.5), [])

for inv in (CHVInversion(), QuadratureInversion())
    s = solve(p, SellkeHybrid(inv);
              seed=1, save_events=true)
    @show s.u[end] s.events.times .- 1e9
end
```

| Method | Crossing elapsed time | Final state |
|---|---:|---|
| Exact | 1.0 | `[0,1]` |
| CHV | Missing | `[1,0]` |
| Quadrature | 0.75 | `[0,1]` |

Both returned `Success`. The same failures persisted with the QuadGK extension loaded.

CHV also missed the crossing over `(20000.,20001.001)`, a much less extreme calendar origin.

---

### R11-H2. The new SIR linearity guard accepts interacting nonlinear hazards

**Locations:** `src/rare_events.jl:353–395,463–481,719–722`, `src/deterministic.jl:226–248`

**Related fix:** R10-H10.

The verification probes vary `I` while holding `S=1`, then vary `S` while holding `I=1`. An interaction proportional to `(S-1)(I-1)` vanishes throughout both probe families.

**Verified reproduction**

```julia
rn = @sellke_network begin
    (1. + (S-1.)*(I-1.)), S + I --> 2I
    1., I --> R
end

p = SellkeProblem(rn, [:S=>2,:I=>2,:R=>0],
                  (0.,2.), [])

continuum_sellke(p).β_eff
rare_event_final_size(p, 1; n_samples=10000, seed=1)
```

Both reductions accepted the model and extracted `β_eff = 4.0`.

The actual initial infection and recovery rates are `[8,2]`. Following one recovery, the rates are `[2,1]`. Therefore the exact probability of at least one secondary infection is

\[
1-\frac{2}{10}\frac{1}{3}
=\frac{14}{15}
=0.9333333.
\]

The rare-event estimator returned:

- Estimate **0.8889692**
- Standard error **0.0016567**
- 95% interval **[0.8857221, 0.8922163]**

It is estimating the incorrectly reduced model's probability of \(8/9\).

There is a second bypass in `continuum_sellke` at line 242. Replacing the infection coefficient with `(I-1.)^2` makes the probe hazard zero, skips verification entirely and returns `β_eff=0` with `S[end]=2`, despite an actual initial infection rate of four.

---

### R11-H3. Volterra assigns incorrect competing-risk probabilities to simultaneous discrete atoms

**Locations:** `src/volterra_limits.jl:120–165,239–265,315–323,780–795`, `src/distributions.jl:962–969`

**Related fix:** R10-H7.

The new interval-weight routine explicitly handles `Dirac`, but treats other discrete distributions through the midpoint continuous-survival product rule.

The runtime sampler selects the first clock on a tie because it uses strict `<`. The Volterra approximation instead divides simultaneous mass symmetrically.

**Verified reproduction**

```julia
rn = @sellke_network begin
    ~ DiscreteNonParametric([1.,2.],[.5,.5]), I --> A
    ~ DiscreteNonParametric([1.,2.],[.5,.5]), I --> B
end

p = SellkeProblem(rn, [:I=>10000,:A=>0,:B=>0],
                  (0.,3.), [])
```

There are four equally probable clock pairs. The first route wins `(1,1)`, `(1,2)` and `(2,2)`. Its exact probability is 0.75.

| Calculation | A | B |
|---|---:|---:|
| Exact | 7,500 | 2,500 |
| `to_volterra_flln(p; dt=.1)` | 5,000 | 5,000 |
| `SellkeIndividual`, seed 1 | 7,485 | 2,515 |

`to_volterra_fclt(p; dt=.1, n_paths=20, seed=1)` returned a final mean for A of **4,989.04**.

`can_convert_volterra(p)` returned `true`. The package's own `surrogate_rates_competing` independently returned the correct `[0.75,0.25]`.

Grid refinement cannot eliminate this tie-breaking error.

---

### R11-H4. Algorithm-level state pulses are omitted during off-grid observation replay

**Locations:** `src/observations.jl:182–205`, `src/sensitivity.jl:390–393`, `src/problem.jl:787–801`

**Related fix:** R10-M9.

The replay guard checks only `_has_state_pulse_interventions(sol.prob)`. Interventions supplied directly to `SellkeHybrid` reside on `sol.alg`.

The event ledger contains reaction firings, so replaying it cannot reconstruct an algorithm-level population transfer.

**Verified reproduction**

```julia
rn = @sellke_network begin
    0.1, S + I --> 2I
    1., I --> R
end

p = SellkeProblem(rn, [:S=>10,:I=>0,:R=>0],
                  (0.,10.), [])

iv = InterventionProgram([
    transfer_pop(:S=>:R, 3; at=2.)
])

alg = SellkeHybrid(; interventions =
    Sellke.compile_interventions(iv, Dict{Symbol,Float64}()))

s = solve(p, alg; saveat=5., save_events=true)

observed_signal(s, [3.]; species=:R, mode=:prevalence)
```

The stored trajectory was `[[10,0,0],[7,0,3],[7,0,3]]`, and the reaction ledger was empty.

**Observed:** `[0.0]`  
**Correct:** `[3.0]`

This can silently corrupt observation likelihoods.

---

### R11-H5. QMC ensemble callers can override the managed tape and obtain false zero uncertainty

**Location:** `src/deterministic.jl:338–355,363–370`

**Related fix:** R10-M7.

The algorithm guard rejects deterministic and chain-binomial solvers, but line 354 forwards `kwargs...` after the internally constructed QMC noise.

Julia permits a later splatted keyword to override an earlier explicit keyword.

**Verified reproduction**

```julia
rn = @reaction_network begin
    γ, I --> R
end

p = SellkeProblem(rn, [:I=>1,:R=>0],
                  (0.,1.), [:γ=>1.])

q = qmc_ensemble(p, s -> s[:R][end], 32;
                 noise=SellkeNoise(123,1))
```

All 32 values were one. The reported mean was `1.0` and standard error `0.0`.

Without the override, the same ensemble returned a mean of `0.59375` and standard error `0.0457453`.

The exact expectation is \(1-e^{-1}=0.63212056\). The override has collapsed every QMC point and shift onto one stochastic realization.

---

### R11-H6. `continuum_sellke` silently resets non-fresh initial infectious ages

**Locations:** `src/deterministic.jl:168–205,250–272`, `src/laplace.jl:998–1001`

**Related area:** R10-H10, R10-M3.

The continuum conversion extracts counts and dwell distributions but does not inspect `prob.initial_condition`. Its initial survival kernel assumes age zero.

**Verified reproduction**

```julia
rn = @sellke_network begin
    0.1, S + I --> 2I
    ~ Dirac(5.), I --> R
end

p = SellkeProblem(rn, [:S=>0,:I=>1,:R=>0],
                  (0.,2.), [];
                  initial_condition=InitialHistory(:I=>[4.]))
```

The founder has exactly one unit of infectious time remaining.

- `solve(p,SellkeIndividual()).u[end]` returned `[0,0,1]`.
- `continuum_sellke(p).I[end]` returned **1.0**.

There is no stochastic or discretization ambiguity in this example.

---

### R11-H7. NCP-SMC's parameter transformation collapses valid continuous priors

**Locations:** `src/inference_ncp.jl:584–592,973–982`

**Related fix:** R10-H5.

The new continuous-prior guard is appropriate, but the transformation for a lower-bounded parameter uses:

```julia
log(max(1e-12, x - b.lo))
```

Consequently, every valid prior draw less than `1e-12` above its lower bound maps to the same unconstrained coordinate.

SMC draws from the prior and immediately round-trips those draws through this transformation.

**Verified reproduction**

Using the one-person recovery problem from H5:

```julia
r = ncp_smc(p, [:γ=>Exponential(1e-15)], s -> 0.;
            n_particles=32, n_rejuv=0, seed=1)

extrema(r.samples)
r.param_sds
```

Results:

```julia
(1.000000000000001e-12, 1.000000000000001e-12)
Dict(:γ => 0.0)
```

A constant likelihood leaves the posterior equal to the prior, whose mean and standard deviation are both `1e-15`. The returned posterior instead has a mean 1,000 times larger and zero variance.

---

## Medium Bugs

### R11-M1. Deterministic secondary exit thresholds collide for classes after the first

**Locations:** `src/noise.jl:644–647,714–748`, `src/solvers/individual.jl:663–674`

**Related fix:** R10-H1.

The new sequence-index rule is:

```julia
seq_idx = (s == 1 && lo > 1) ? lo : max(1, s)
```

For class two, agents one and two both use index two. They also share the prime and deterministic shift.

```julia
d = DeterministicSellkeNoise(; class_n_sus=[5,5])

[draw_exp(d, LANE_Q_IND, 2, 1, i) for i in 1:2]
```

Both returned `0.2764411311988208`.

I also verified the solver-level consequence with:

```julia
rn = @sellke_network begin
    .01, S + I --> 2I
    .01, U + I --> 2I
    1., U --> V
    1., I --> R
end

p = SellkeProblem(rn,
    [:S=>5,:U=>5,:I=>0,:V=>0,:R=>0], (0.,1.), [])

s = deterministic_sellke(p; engine=:individual,
                         save_events=true)
```

The first two vaccination events occurred at exactly the same time, `0.2764411311988208`. The intended distinct stratified secondary clocks have collapsed.

---

### R11-M2. Weibull quadrature remains inaccurate or nonfinite for valid arguments

**Locations:** `src/laplace.jl:1124–1157,1188–1214`

**Related fix:** R10-H2.

The log-Weibull transformation is correct. Several subsequent numerical assumptions are false.

| Input | Julia result | Verified reference |
|---|---:|---:|
| `Weibull(.0001,1.), s=1.` | 0.6405582882 | At most 0.6322506661 |
| `Weibull(2.,1.), s=1e100` | `NaN` | Approximately \(2\times10^{-200}\) |
| `Weibull(2.,1.), s=-53.` | `Inf` | \(9.0396314096\times10^{306}\) |

For the small-shape case, an elementary upper bound suffices:

\[
E[e^{-T}]
\le P(T\le10)+e^{-10}
=1-e^{-10^{0.0001}}+e^{-10}.
\]

The returned value exceeds this bound. The minimum trapezoid spacing of `1e-3` fails to resolve a transition whose scale is proportional to the shape.

For `s=1e100`, the 60-step mode search does not reach the actual mode. The rescaled integrand subsequently overflows while `exp(M)` underflows.

For `s=-53`, line 1189 returns infinity whenever the log-integrand's peak exceeds 705. A high peak does not imply an overflowing integral.

The exact shape-two expression used for verification was:

\[
1+\frac{53\sqrt{\pi}}{2}e^{53^2/4}
\operatorname{erfc}(-53/2).
\]

---

### R11-M3. Zero-seed multi-hit fixed-point search misses the positive upper branch

**Location:** `src/laplace.jl:772–793`

**Related fix:** R10-H3.

Golden-section refinement was added to the positive-seed search. The `i0=0` upper-branch search still uses only 256 logarithmically spaced points.

```julia
m = MultiHitThreshold(Gamma(2,1))
laplace_final_size_by_scale(m, 3.352;
                            s0=1., i0=0.)
```

Julia returned zero hazard and zero final size.

The fixed-point residual is

\[
g(h)=3.352[1-(1+h)e^{-h}]-h.
\]

Live evaluation gave:

```text
g(1.8) =  0.0005707547074775832
g(1.9) = -0.0019266337393910593
```

Brent's method on this bracket returned `1.8450444198165867`, corresponding to a final size of `0.5504309128331106`.

Every point in the implementation's logarithmic scan had negative residual. The implementation explicitly intends to return the upper positive branch when one exists.

---

### R11-M4. The slope-based diagnostic labels a clearly increasing hazard homogeneous

**Location:** `src/laplace.jl:1408–1434`

**Related fix:** R10-M8.

```julia
diagnose_frailty_vs_multihit(
    [0.,1.,2.,3.],
    exp.(-[0.,1.,2.,5.]))
```

The verified result was:

```julia
classification = :homogeneous
h_eff = [1.,1.,3.]
slope = 1.
frac_increasing = 0.5
```

The hazard triples without ever decreasing. The classifier requires `frac_inc > 0.5` and falls through to `:homogeneous` when exactly half the increments are positive and the remainder are flat.

The corresponding decreasing example `[3,3,1]` was classified `:frailty_consistent`.

---

### R11-M5. Calendar-scaled discrete tolerance can advance recoveries by a full step

**Locations:** `src/solvers/discrete.jl:151–159,1169–1170,2275–2276,2864–2865`

**Related fix:** R10-M17.

The new tolerance is `16eps(calendar_time)` without any bound relative to the discrete step size.

```julia
rn = @sellke_network begin
    ~ Dirac(0.001953125), I --> R
end

for t0 in (0.,1e12)
    p = SellkeProblem(rn, [:I=>1,:R=>0],
                      (t0,t0+4/1024), [])
    s = solve(p, SellkeDiscrete(; dt=1/1024))
    @show s.u
end
```

At zero origin:

```text
[[1,0], [1,0], [0,1], [0,1], [0,1]]
```

At `1e12`:

```text
[[1,0], [0,1], [0,1], [0,1], [0,1]]
```

Both the dwell and step are exactly representable binary fractions. At this calendar origin, `16eps(1e12)=0.001953125`, equal to two steps.

The purported rounding correction changes the discrete process.

---

### R11-M6. Exact saved observations can return the following saved state

**Location:** `src/observations.jl:164–180`

**Related fix:** R10-M9.

The new on-grid branch checks the next saved time before using the exact matching index. Its relative tolerance becomes one full time unit at `1e12`.

```julia
rn = @sellke_network begin
    ~ Dirac(.5), I --> R
end

p = SellkeProblem(rn, [:I=>10,:R=>0],
                  (1e12,1e12+2), [])

s = solve(p, SellkeIndividual();
          saveat=1., save_events=true)

observed_signal(s, s.t; species=:R, mode=:prevalence)
```

Stored recovery counts were `[0,10,10]`.

The observation function returned **`[10.,10.,10.]`**, including ten recoveries at the initial time.

---

### R11-M7. Incomplete simulations are silently treated as complete observations and QMC samples

**Locations:** `src/observations.jl:183–205`, `src/deterministic.jl:353–358`

**Related fixes:** R10-M6, R10-M9.

The new inference guards check `retcode`, but two other consumers still accept truncated trajectories.

```julia
rn = @reaction_network begin
    γ, I --> R
end

p = SellkeProblem(rn, [:I=>4,:R=>0],
                  (0.,20.), [:γ=>1.])

s = solve(p, SellkeIndividual(); seed=1,
          saveat=5., save_events=true, maxevents=1)
```

The simulation returned `MaxIters` after its first event at `0.00006533956711081396`.

Nevertheless:

```julia
observed_signal(s, [19.]; species=:R, mode=:prevalence)
```

returned `[1.]`. The complete same-seed trajectory had four recovered individuals at time 19.

Likewise:

```julia
qmc_ensemble(p, s -> s[:R][end], 32; maxevents=1)
```

reported mean `1.0`, SE `0.0`. The unrestricted ensemble returned mean `4.0`.

Both paths consume incomplete output without communicating failure to the caller.

---

### R11-M8. Infinite-horizon jump-path likelihood omits survival under alternative parameters

**Locations:** `src/diagnostics.jl:376–383,385–389`

**Related fix:** R10-M12.

When evaluating an alternative parameter vector on an infinite-horizon path, the final survival term substitutes the last saved time for the infinite horizon.

```julia
rn = @reaction_network begin
    γ, I --> R
end

p = SellkeProblem(rn, [:I=>1,:R=>0],
                  (0.,Inf), [:γ=>0.])

s = solve(p, SellkeIndividual(); save_events=true)

loglikelihood_jump_path(s, [:γ=>1.])
loglikelihood_jump_path(s, [:γ=>1.]; net_jump=true)
```

Both returned `0.0`.

The original path is successfully absorbed at time zero under `γ=0`. Under `γ=1`, observing no recovery throughout an infinite interval has probability zero.

The correct log-likelihood is **`-Inf`**.

---

### R11-M9. Deterministic trajectories evaluate parameter-dependent observables using stale parameters

**Locations:** `src/deterministic.jl:132–144`, `src/problem.jl:406–407,448–456`

The deterministic wrapper returns a solution tagged with `DeterministicSellke`. Observable evaluation retrieves intervention epochs only when `sol.alg` is `SellkeHybrid` or `SellkeDiscrete`.

```julia
rn = @sellke_network begin
    @species S(t) I(t) R(t)
    @parameters β
    @observables begin
        Z ~ β*S
    end
    β, S + I --> 2I
    1., I --> R
end

p = SellkeProblem(rn, [:S=>10,:I=>0,:R=>0],
    (0.,2.), [:β=>1.];
    interventions=[ScheduledIntervention(1.,[:β=>2.])])
```

Results:

```julia
solve(p, SellkeHybrid(); saveat=1.)[:Z]
# [10.,20.,20.]

solve(p, DeterministicSellke(); saveat=1.)[:Z]
# [10.,10.,10.]
```

The underlying population remains constant. The observable must double at time one.

---

### R11-M10. Zero-duration `waning_flln` returns an incorrectly scaled force of infection

**Locations:** `src/waning.jl:720–724,768–780`

**Related fix:** R10-L3.

The new zero-duration shortcut returns `βf * i0f`. The ordinary execution path returns `βf * i0f / N_tot`.

```julia
[waning_flln(2., Exponential(1.),
    ExponentialWaning(0.), (0.,t);
    S0=90., I0=10.).foi[1] for t in (0.,.1)]
```

Verified result:

```julia
[20.0, 0.2]
```

The initial force of infection cannot depend on whether the requested simulation horizon is zero.

---

### R11-M11. Waning and low-rank solvers drop simultaneous terminal events

**Locations:** `src/waning.jl:398,456–483,491–523`, `src/lowrank_epn.jl:212,284–315`

**Related area:** R10-L9.

Both engines process an infection first when it coincides with a recovery. If that infection occurs exactly at `t_end`, the outer loop exits before draining the recovery.

```julia
d = DeterministicSellkeNoise(; n_sus=1)

w = simulate_waning(1,1,2.,Dirac(1.),
    ExponentialWaning(0.), (0.,1.);
    noise=d, dt_max=1., saveat=1.)

l = simulate_lowrank(
    LowRankContact(ones(2,1),ones(2,1)),
    [2], Dirac(1.), (0.,1.);
    noise=d, mode=:single_threshold, saveat=1.)
```

The initial individual recovers at time one, exactly when the susceptible crosses threshold one.

- Waning returned `w.t == [0.]`, despite recording one new infection and `Success`.
- Low-rank returned `l.I == [1,2]` and `l.recovery_times == [Inf,Inf]`.

Extending both horizons to two produced the correct time-one infectious count of one. This violates horizon-prefix consistency.

---

### R11-M12. CTMC absorption sensitivities incorrectly return zero at a changing absorbing boundary

**Locations:** `src/oracles.jl:170–202,471–481`

**Related fix:** R10-M1.

The expanded state enumeration correctly discovers derivative-reachable states. The absorption routine still returns a zero derivative whenever the initial state is absorbing at the evaluated parameter.

For `γ, I --> R`, starting from `(I,R)=(1,0)`:

```julia
o = build_ctmc_oracle(p)
ctmc_absorption(o; param=:γ)
```

With `γ=0`, Julia returned:

```text
absorbing_indices = [1,2]
probs  = [1.,0.]
dprobs = [0.,0.]
```

With `γ=1e-7`, the probability of eventual recovery was one.

Thus the eventual probability of reaching R is zero at `γ=0` and one for every positive γ. A finite zero right derivative does not exist. The early return silently reports one.

---

## Low Bugs & Doc/Vignette Errors

### R11-L1. Weibull effective-hazard derivatives at zero are mathematically incorrect

**Location:** `src/laplace.jl:606–610`

```julia
remaining_susceptibility_var(
    MultiHitThreshold(Weibull(2.,1.)), 0.)
# -Inf

remaining_susceptibility_var(
    MultiHitThreshold(Weibull(3.,1.)), 0.)
# -Inf
```

For a Weibull threshold,

\[
-h'(H)=-\frac{\alpha(\alpha-1)}{\theta^2}
       (H/\theta)^{\alpha-2}.
\]

The respective right limits are **−2** and **0**. The implementation returns `-Inf` for every shape above one.

The generic hazard calculation at `src/laplace.jl:573–575` also returned zero for `Weibull(2,1)` at `H=30`, where the true hazard is 60. Its survival denominator underflows.

---

### R11-L2. Gamma and inverse-Gaussian Laplace transforms suffer catastrophic cancellation

**Location:** `src/laplace.jl:1094–1108`

```julia
dwell_laplace(Gamma(1e18,1e-18), 1.)
dwell_laplace(InverseGaussian(1.,1e18), 1.)
```

Both returned `1.0`.

Both independent BigFloat calculations returned `0.36787944117144233`.

The Gamma expression rounds `1 + 1e-18` to one. The inverse-Gaussian expression similarly rounds its square-root argument to one before subtraction.

These concentrated distributions have unit mean and approach a deterministic unit dwell.

---

### R11-L3. Euler–Lotka root finding is not invariant to time units

**Location:** `src/laplace.jl:1313–1315,1325–1359`

For exponential dwell mean \(\mu\), the exact solution is \(r=(R_0-1)/\mu\).

| Julia input | Observed | Exact |
|---|---:|---:|
| `euler_lotka_r(Exponential(1e-6),.5)` | `DomainError` | −500,000 |
| `euler_lotka_r(Exponential(1e12),.5)` | `DomainError` | −5e-13 |
| `euler_lotka_r(Exponential(1e12),2.)` | 1e-10 | 1e-12 |

The fixed `abs(r)<1e-10` shortcut and absolute negative-bracketing bound `-1e6` cause these failures.

---

### R11-L4. The small-slope saltation shortcut can change whether an event occurs

**Location:** `src/gradients.jl:123–132`

**Related fix:** R10-M2.

```julia
hybrid_saltation_sensitivity(
    5e-13, 0., 1e-13, 1., 1., 1., 1.;
    T=5e12)
```

Julia returned:

```text
crossed = false
t_star = 1e13
y_T = 2.5
```

The exact crossing is

\[
t_*=\frac{\log(1+5)}{5\times10^{-13}}
   =3.58351893845611\times10^{12}<T.
\]

The correct terminal state is `2.791759469228055`.

The shortcut tests `abs(k)` alone, even though the relevant expansion parameter is dimensionless and depends on elapsed time. The new Taylor series below that branch is never reached.

---

### R11-L5. Empty-population discrete oracle returns NaN analytical gradients

**Location:** `src/discrete_methods.jl:73,101–113`

```julia
o = build_discrete_sir_oracle(0,0,.2,.1)

discrete_oracle_propagate(o,1;
    param=:β, f=(s,i,r)->1.)
```

The constructor accepts the empty population and constructs `P=[1.0]`. However, the infection derivative evaluates `0/0`, contaminating `dP[:β]`.

Verified output included:

```text
expectation = 1.0
gradient = NaN
```

A constant observable on the sole absorbing state has derivative zero.

---

### R11-L6. The non-Markovian documentation incorrectly claims exact surrogate preservation for its composite example

**Location:** `docs/src/vignette_nonmarkovian.md:5,10–19`

The guide claims preservation of exact \(R_0\) and deterministic final size and immediately presents an `@branch I` model with an additional external exponential exit.

I executed the supplied `hosp_seir` definition with:

```julia
[:β=>1., :σ=>1., :k_E=>2., :p_H=>.5,
 :μ_H=>0., :σ_H=>.5, :k_R=>2., :γ_R=>1.,
 :μ_D=>1., :N=>100.]
```

The underlying Catalyst infectious exit rates were:

```text
[0.46879062662624377, 0.46879062662624377, 1.0]
```

They imply mean infectious sojourn **0.5161073882**.

The compiled composite clock calculation returned **0.5928408575**.

The difference directly changes expected infectious exposure. The Round 10 conversion fix supplies matched composite rates through the conversion machinery, but it does not make the displayed underlying Catalyst system exact.

---

### R11-L7. Deterministic-noise documentation still promises base-two sojourn coordinates

**Locations:** `src/noise.jl:494,620–623,775–776`, `vignettes/16_deterministic_and_qmc_sellke.qmd:11`

**Related fix:** R10-H1.

Both descriptions specify base-two van der Corput quantiles across cohorts. The implementation now uses multiple prime bases and coordinate-dependent shifts.

```julia
d = DeterministicSellkeNoise()

[draw_uniform(d, LANE_DWELL, 1, k, 1)
 for k in (0,1,2)]
```

Verified values:

```julia
[0.5, 0.8848663923474163, 0.35931256261723493]
```

Only the first is the stated unshifted base-two radical inverse of agent one.

The multidimensional implementation is intentional. The documentation no longer describes it accurately.

---

## Performance & Inefficiencies

These are separate from the 27 correctness findings.

### P1. Deterministic per-agent harmonic thresholds require quadratic work

**Locations:** `src/noise.jl:541–546,735–739`, `src/solvers/individual.jl:663–674`

Each call recomputes the harmonic prefix from scratch. Initializing all \(N\) thresholds therefore performs \(N(N+1)/2\) divisions.

I measured the minimum of three warmed Julia executions.

| Agents | Elapsed time |
|---:|---:|
| 5,000 | 6.30 ms |
| 10,000 | 25.86 ms |
| 20,000 | 105.11 ms |

Doubling the population approximately quadrupled the runtime. A running prefix during pool initialization would reduce this component to linear work.

### P2. Gaussian noise construction copies the entire latent vector twice

**Location:** `src/inference_ncp.jl:63`

```julia
zv = Float64.(collect(z))
```

With an existing 100,000-element `Vector{Float64}`, warmed allocation measurements gave:

| Operation | Allocated bytes |
|---|---:|
| `GaussianSellkeNoise(z,50000,50000)` | 1,605,760 |
| `copy(z)` | 802,880 |

The intermediate collection accounts for approximately one unnecessary full latent-vector allocation per constructor call. This repeats during likelihood evaluations.

### P3. Uniformization still allocates a new probability vector at every Poisson term

**Location:** `src/oracles.jl:446–448`

Round 10's geometric tail termination is effective. The recurrence still evaluates:

```julia
v = vec(v' * P)
```

For the two-state recovery oracle, warmed `@allocated` measurements were:

| Time | Allocations |
|---:|---:|
| 10 | 3,904 bytes |
| 1,000 | 99,504 bytes |
| 10,000 | 853,824 bytes |

Preallocated alternating buffers and an in-place matrix-vector multiplication would avoid the per-term allocation.

---

## Summary Verdict

**Round 10 materially improved the package, but this audit does not support a clean correctness sign-off.**

The most consequential remaining defect is R11-C1. A model declaring identically zero infectiousness can generate a complete outbreak across four solver implementations.

The next priorities are:

1. **Probability-law correctness** — combined-group infectivity, nonlinear SIR reduction and discrete competing-risk ties.
2. **Inference integrity** — observation replay, QMC tape overrides, prior transformations and infinite-horizon likelihoods.
3. **Numerical correctness** — calendar-dependent inversion, Weibull integration, fixed-point branch selection and boundary sensitivities.
4. **Terminal-state consistency** — simultaneous events and truncated trajectories.

### Round 10 verification coverage

| Area | Audit outcome |
|---|---|
| Deterministic and QMC noise | Constructor and ordinary regression cases passed. Secondary-class collisions and ensemble overrides remain. |
| Laplace and susceptibility calculus | Published regression inputs passed. Additional transform, fold and diagnostic failures reproduced. |
| Hybrid inversion | Kernel regression and aggregate ID separation passed targeted checks. Calendar-origin failures remain. |
| Individual, discrete and network engines | Existing regressions passed. Combined infectivity and discrete tolerance failures reproduced. |
| Volterra limits | Counter and distinct-Dirac tests passed. General discrete ties remain incorrect. |
| Inference and discrete methods | Existing guards passed. Prior transformation and empty-oracle defects remain. |
| Rare events, deterministic and waning | Additional nonlinear, initialization, scaling and endpoint failures reproduced. |
| Sensitivity, observations, diagnostics and oracles | Existing regressions passed. Additional boundary and replay failures reproduced. |
| Extensions | JumpProcesses successfully ran with deterministic and QMC tapes. QuadGK was also exercised. |

**Coverage limitations:** Phylodynamics, ReproductiveNumbers, PiecewiseDeterministicMarkovProcesses and OrdinaryDiffEqCore were unavailable in the active and existing vignette load environments. Their extension sources received static inspection, without independent runtime verification. I did not execute every Quarto vignette. No unverified extension or vignette suspicion has been counted as a bug.

The repository remained unchanged throughout the audit. The original untracked review files were preserved, and the final tracked diff was empty.