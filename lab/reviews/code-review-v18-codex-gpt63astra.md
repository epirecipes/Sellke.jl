## Critical

None.

## High

### H1. Pure counter-increment reactions crash classification

**Locations** — `src/classify.jl:414-418,963-966,1019-1021`, `src/problem.jl:178`.

**Round 17 regression.** The new classification of counter-only reactions assigns `:entry` with `reaction_dests[r] = nothing`. The Level-1 rejection diagnostic subsequently indexes `sp_names` with that value.

```julia
rn = @reaction_network begin
    1.0, I --> I + C
end
SellkeProblem(rn, [:I=>1, :C=>0], (0.,1.), [];
              counter_species=[:C])
```

**Expected** — A valid trajectory problem, ineligible for Level 1.

**Actual, reproduced** — `ArgumentError: invalid index: nothing of type Nothing`.

The downstream entry handlers at `src/solvers/order_stat.jl:369-370` and `src/solvers/discrete.jl:1665,1676` already accommodate absent destinations.

**Fix** — Format the rejection diagnostic using the reaction's net stoichiometry or an explicit counter-only description when `dst === nothing`.

### H2. Time-dependent Markov exits are reclassified as autonomous during exit compilation

**Locations** — `src/classify.jl:493-507,890-905`, `src/distributions.jl:3175-3188,3509-3511`.

**Missed Round 17 sibling.** Both classification passes now recognize calendar-time dependence. The fallback reconstruction of autonomous compartments in `compile_autonomous_exits` still checks only source linearity and species dependence.

```julia
rn = @reaction_network begin
    1 + t, I --> R
end
p = SellkeProblem(rn, [:I=>1, :R=>0], (0.,1.), [])
```

The classifier correctly places `I` in the driven partition. Exit compilation puts it back into the autonomous list and attempts to evaluate `1 + t` as a constant.

**Actual, reproduced** — All eight calls below throw `Cannot evaluate constant autonomous exit rate for reaction rx_1`.

```julia
convertible_types(p)
ODEProblem(p)
SDEProblem(p)
DiscreteProblem(p)
to_jump_problem(p)
can_convert_volterra(p)
solve(p, SellkeHybrid())
solve(p, SellkeDiscrete())
```

**Affected shared paths** — `src/solvers/final_size.jl:91-99`, `src/convert.jl:609,757,1168,1758,1895,2270`, `ext/SellkeJumpProcessesExt.jl:35,216`, `ext/SellkePDMPExt.jl:35`, `src/solvers/hybrid.jl:4320,4589`, `src/solvers/discrete.jl:1861,2102`, `src/volterra_limits.jl:383,432`.

**Fix** — Reuse the pass-two driven/autonomous predicate, including its explicit-dwell exception, in the exit compiler. Capability queries should return their ordinary eligibility result.

### H3. JumpProcesses silently discards interventions and QMC randomness

**Locations** — `ext/SellkeJumpProcessesExt.jl:220-253`, `src/deterministic.jl:387-403`.

**Round 17 regression.** The revised keyword filter removes solve-time `interventions`, `noise`, and `replicate`. RNG construction considers only explicit `rng`, `seed`, or the original problem's tape.

```julia
using JumpProcesses
rn = @reaction_network begin
    β, S + I --> 2I
end
p = SellkeProblem(rn, [:S=>3, :I=>1], (0.,1.), [:β=>1.])

solve(p, Direct(); seed=1,
      interventions=[ScheduledIntervention(0., [:β=>0.])])
```

**Expected** — Reject unsupported interventions or apply the intervention, leaving three susceptible individuals.

**Actual, reproduced** — Final state `[1,3]`, identical to the unmodified simulation.

The same filter defeats the QMC tape.

```julia
qmc_ensemble(p, s->s.t[2], 8; alg=Direct(), n_shifts=2)
```

All eight first-event times were `0.08731235655803303`. Both shift means were identical, and the reported standard error was zero.

**Fix** — Explicitly reject unsupported model-changing keywords before filtering. Restrict `qmc_ensemble` to algorithms that consume `QMCSellkeNoise`, and honor or reject stochastic overrides consistently.

### H4. Integer propensity overflow survives the RTC correction

**Locations** — `src/adapter.jl:84-90,106-113`, `src/convert.jl:2016,2031,2086,2133`, `src/diagnostics.jl:387,418,428,451,477`, `ext/SellkePDMPExt.jl:93,110,131`.

**Missed Round 17 siblings.** RTC now converts counts to floating point before evaluating symbolic propensities at `src/solvers/rtc.jl:199-200`. The other callers still permit integer intermediate multiplication.

```julia
rn = @reaction_network begin
    β, S + I --> 2I
end
p = SellkeProblem(rn, [:S=>4_000_000_000, :I=>4_000_000_000],
                  (0.,1.), [:β=>1e-7])
dp = DiscreteProblem(p)
dp.p.cp(dp.u0, 0.)
```

**Expected** — Propensity `1.6e12`.

**Actual, reproduced** — `-2.4467440737095514e11`. The chain-binomial solver clamps the negative rate to zero and leaves all four billion susceptibles unchanged. The correct one-step infection probability rounds to one.

The likelihood sibling is independently reproducible.

```julia
sol = solve(remake(p; tspan=(0.,1e-12)), SellkeRTC();
            save_events=true)
loglikelihood_jump_path(sol)
loglikelihood_jump_path(sol; net_jump=true)
```

For the observed zero-event path, both returned `0.0` instead of `-1.6`.

The PDMP occurrence is confirmed by static tracing of its integer discrete state into the same evaluator.

**Fix** — Promote integer state inputs before symbolic arithmetic in the shared evaluator. Preserve floating-point and AD element types, and reuse scratch storage where appropriate.

### H5. Fluid heterogeneity lowering misses repeated donor factors

**Locations** — `src/convert.jl:1081-1094,1445-1453,1767-1770,1904-1908`.

**Missed Round 17 sibling.** The native donor evaluators were corrected at `src/solvers/individual.jl:595-598,632-658` and `src/solvers/hybrid.jl:4118-4121`. Converter lowering still treats catalyst weighting and explicit rate-expression weighting as mutually exclusive.

```julia
rn = @sellke_network begin
    @species S(t) I(t) [infectivity=Dirac(2.)] R(t)
    I, S + I --> 2I
    1., I --> R
end
p = SellkeProblem(rn, [:S=>1, :I=>2, :R=>0], (0.,1.), [])
```

Evaluate the initial drift of both `ODEProblem(p; allow_heterogeneity=true)` and `SDEProblem(p; allow_heterogeneity=true)`.

**Expected** — Both occurrences of the infectious donor receive the multiplier. The infection rate is `1 × (2 × 2)² = 16`, giving drift `[-16,14,2]`.

**Actual, reproduced** — Both converters produce `[-8,6,2]`. The native heterogeneous hazard evaluator gives `16`.

**Fix** — Apply the native numerator-only weighting semantics to the complete fluid propensity, including explicit and implicit donor factors, while retaining raw-count denominators.

### H6. Distinct slow Erlang branches collapse into an incorrectly certified exact chain

**Locations** — `src/convert.jl:458,475-484,491,1612-1624`.

```julia
rn = @sellke_network begin
    @branch I begin
        0.5, ~ Gamma(2.,1e16), I --> R
        0.5, ~ Gamma(2.,1e18), I --> D
    end
end
p = SellkeProblem(rn, [:I=>1, :R=>0, :D=>0], (0.,1e17), [])
```

The stage rates are `1e-16` and `1e-18`. Both shared-chain predicates use `atol=1e-15`, treating these rates as equal despite their hundredfold difference.

**Expected** — Distinct branch chains. Exact stochastic conversion with an occupied random initial branch requires the existing initial-assignment blocker.

**Actual, reproduced** — `convertible_types` reports `:exact_erlang` for Jump and PDMP. Lowering constructs one chain with stage rate `1e-16` and terminal rates `5e-17` each. Both conditional mean durations become `2e16`, although the second should be `2e18`.

The shared expansion plan also affects ODE, SDE and discrete conversions.

**Fix** — Require equality for exact shared-chain certification. At minimum, remove the absolute tolerance from both predicates.

### H7. Volterra within-step routing moves atomic arrivals before their arrival time

**Locations** — `src/volterra_limits.jl:286,592-594,618-626,706-712,797,1053-1067`.

**Round 17 regression.** The new predictor-corrector accumulates autonomous exits into `src_inflow`. The next pass treats the entire inflow as uniformly distributed through the step, including atoms at its right endpoint.

```julia
rn = @sellke_network begin
    ~ Dirac(1.), A --> S
    100., S + X --> R + X
end
p = SellkeProblem(rn, [:A=>100, :S=>0, :X=>1, :R=>0],
                  (0.,1.), [])
```

All 100 individuals enter `S` exactly at time one. None has accumulated positive exposure there by that instant.

| Calculation | Expected `R(1)` | Actual |
|---|---:|---:|
| FLLN, `dt=0.1` | 0 | 90.000454 |
| FLLN, `dt=0.01` | 0 | 36.787944 |
| FCLT, `dt=0.1, n_paths=8`, standard deviation | 0 | 0.048216 |

All three results were reproduced. The FCLT consumes the erroneous FLLN flux and generates additional Gaussian variation from it.

**Fix** — Separate atomic from continuous within-step arrivals. Apply downstream depletion only over the remaining exposure interval after each atom, including zero exposure for an endpoint atom.

### H8. `SellkeWaning` applies an infectivity kernel belonging to another species

**Locations** — `src/waning.jl:645-657,677-680,698-702,349-358`.

The solver scans metadata and retains the last infectivity kernel encountered, without checking its species. The selected callable is then applied to every infectious individual.

```julia
rn = @sellke_network begin
    @susceptibility R(a) = 1-exp(-a)
    @infectivity R(a) = 0.0
    100., S + I --> 2I
    0.001, I --> R
end
p = SellkeProblem(rn, [:S=>10, :I=>1, :R=>0], (0.,1.), [])
solve(p, SellkeWaning()).total_infections
```

**Expected** — Reject the incompatible kernel declaration or use the default infectivity of `I`.

**Actual, reproduced** — Zero infections. Removing the declaration on `R` produced 11 infections with the same problem defaults.

**Fix** — Resolve the kernel by `p.i_idx`, as `src/deterministic.jl:311-312` already does. Reject unsupported additional kernel bindings.

### H9. Extreme finite weights corrupt categorical, branch and trait distributions

**Locations** — `src/noise.jl:368,373,377,384-385`, `src/lowrank_epn.jl:484-486,534-543`, `src/distributions.jl:440-447,1375-1378,3375`, `src/diagnostics.jl:1437-1449`, `src/dsl.jl:1290-1299`.

**Round 17 regression and missed siblings.** The new categorical scaling multiplies by `inv(max_w)`, which overflows for positive subnormal weights.

```julia
n = SellkeNoise(1,1)
Sellke.draw_categorical(n, [1e-310,1e-310], 1,0,1) # 1
Sellke.draw_categorical(n, [1.,1.], 1,0,1)         # 2
```

The same random coordinate and proportional weights must select the same category. Instead, the first calculation compares `Inf <= Inf`.

At the opposite extreme, unscaled summation overflows.

```julia
DiscreteTraitMixture([1e308,1e308], [1.,2.], [1.,2.]).probs
```

**Actual, reproduced** — `[0.,0.]`, causing every sampled trait to select the last category.

The branch equivalent has a population-conservation consequence.

```julia
rn = @sellke_network begin
    @branch I begin
        p1, ~ Exponential(1.), I --> R
        p2, ~ Exponential(2.), I --> D
    end
end
p = SellkeProblem(rn, [:I=>1, :R=>0, :D=>0], (0.,1.),
                  [:p1=>1e308, :p2=>1e308])
```

Compiled branch probabilities and Catalyst propensities are both `[0.,0.]`. `to_volterra_flln(p).u[1]` is `[0.,0.,0.]`, losing the initial founder.

**Fix** — Divide each weight directly by the maximum before summation, then normalize. Apply the same scaling before forming symbolic weighted-mean denominators. `src/laplace.jl:204-205` already follows the stable normalization pattern.

### H10. Closed-component detection assigns infinite severity to transient states

**Locations** — `src/solvers/final_size.jl:177-182,332-369,426,448,526`.

**Round 17 regression.** `_compute_closed_noninf_scc` computes forward reachability. If the starting vertex is reachable from itself, it labels the entire reachable set a closed strongly connected component.

```julia
rn = @reaction_network begin
    1., S + I --> 2I
    1., I --> A
    1., A --> B
    1., B --> A
    1., B --> C
    1., C --> D
    1., D --> C
end
```

Initialize `I=1`, all other counts zero, and call `final_size(p)`.

**Expected** — The process leaves `{A,B}` almost surely, so both occupation times are finite. Only `{C,D}` is closed and accumulates infinite severity.

**Actual, reproduced** — All four severities are infinite.

The error affects both founders and secondary cases through the shared autonomous-case accumulator.

**Fix** — Compute actual strongly connected components and mark only components with no outgoing edges. Continue sampling through transient cycles.

### H11. Transformed discrete priors violate half-open posterior intervals and can hang

**Locations** — `src/solvers/final_size.jl:1308-1334,1487-1501`.

**Round 17 regression.** The transformed prior implementation expands both interval endpoints by 16 ULPs. Its correction loops are skipped for discrete nonparametric, mixture, nested location-scale, censored and truncated base distributions.

```julia
f = Sellke._prior_interval_mass_and_sample
d = LocationScale(0., 2.,
                  DiscreteNonParametric([0.,1.], [.5,.5]))
f(d, 0., 2., .75)
```

**Expected** — `(.5,0.)` because the documented interval is `[0,2)`.

**Actual, reproduced** — `(1.,2.)`. This doubles the importance weight and returns a sample outside the interval.

The integer-support correction also has a nontermination case.

```julia
f(LocationScale(0.,2.,Poisson(1.)), 2e17, Inf, .5)
```

At `src/solvers/final_size.jl:1321-1323`, the initial `k_lo` is below the required bound, but adding `1.0` leaves its floating-point value unchanged. I verified the nonprogress arithmetic without deliberately running the infinite loop. The upper-end correction at `1327-1329` has the symmetric defect.

**Fix** — Determine transformed endpoint inclusion using the forward mapping. Use integer or representably advancing bounds for lattice searches, and preserve strict upper exclusion for every wrapper.

### H12. Tiny prior masses produce incorrect posterior weights and conditional draws

**Locations** — `src/solvers/final_size.jl:1272,1290,1296-1307,1498-1501`, `src/noise.jl:249`.

**Round 17 regression in posterior sampling.** For truncated priors with normalization below `1e-200`, every positive subinterval is assigned conditional mass one.

```julia
f = Sellke._prior_interval_mass_and_sample
f(truncated(Exponential(1.); lower=500.), 500.,501.,.5)
```

**Expected** — Mass `1-exp(-1) ≈ 0.63212056`.

**Actual, reproduced** — Mass `1.0`.

Mixture and censored priors separately divide by an artificial floor of `1e-300`.

```julia
f(MixtureModel([Exponential(1.)],[1.]), 700.,Inf,.5)
f(censored(Exponential(1.); lower=1.), 700.,Inf,.5)
```

Both return `700.0000492995979` instead of the conditional median `700+log(2) ≈ 700.69314718`.

The discrete mixture inverse at `src/noise.jl:249` has the same denominator floor. A Bernoulli mixture with first weight `1e-304` and `u=7.5e-305` selects conditional quantile `0` instead of `1`.

**Fix** — Normalize truncation using stable log interval masses. Rescale component draws by their actual positive conditional mass, with common scaling when necessary.

## Medium

### M1. Conversion capability reports recommend impossible time-dependent dwell conversions

**Locations** — `src/convert.jl:128-141,628-633,774-776,819-821,860-862,891-911,931-948,1014-1015`.

```julia
rn = @sellke_network begin
    ~ Exponential(1.0 + 0.1*t), I --> R
end
p = SellkeProblem(rn, [:I=>1, :R=>0], (0.,1.), [])
```

**Actual, reproduced** — `can_convert` returns true for ODE and SDE. Their candidates recommend Markov or Erlang approximation. Jump, discrete and PDMP candidates also suggest those approximations in their rejection messages.

The common validator unconditionally rejects enabling-time-dependent dwells, including both approximation modes.

**Expected** — All five targets should report the actual blocker and avoid suggesting unavailable conversions.

**Fix** — Propagate `has_time_dep_auto` as a hard blocker before generating approximation recommendations.

### M2. Unsupported event-recording options are silently discarded through alternate solve paths

**Locations** — `ext/SellkeJumpProcessesExt.jl:227-241`, `src/convert.jl:2380-2388,2526-2528`, `src/problem.jl:722-723,860-864`.

**Missed Round 17 siblings.** The new JumpProcesses guard only examines solve-time keywords. The new chain-binomial guard only covers direct `SellkeProblem` dispatch.

Using the SI problem from H3, the following calls succeed without providing the requested records.

```julia
p2 = SellkeProblem(rn, [:S=>3,:I=>1], (0.,1.), [:β=>1.];
                   save_events=true)
solve(p2, Direct())

solve(DiscreteProblem(p), SellkeChainBinomial();
      save_events=true)
solve(DiscreteProblem(p), SellkeChainBinomial();
      save_transmission_tree=true)
```

**Expected** — The same explicit unsupported-feature errors as the guarded dispatch paths.

**Fix** — Validate effective merged recording options before filtering keywords and in the converted `DiscreteProblem` solver.

### M3. Negative declarative flow multipliers have inconsistent semantics across backends

**Locations** — `src/convert.jl:1852-1861`, `ext/SellkeJumpProcessesExt.jl:136-139`, `ext/SellkePDMPExt.jl:134-137`, `src/solvers/hybrid.jl:1385-1397`.

```julia
rn = @sellke_network begin
    @flow begin
        W(t) = -1.0 => 0.0
    end
    W, S --> I
end
```

Initialize `S=2`, `I=0`.

**Actual, reproduced** — Native Hybrid raises `DomainError`. The converted ODE produces initial drift `[2,-2,0]`, driving an empty compartment negative. The Jump rate is zero. PDMP contains the same negative-value exemption as Jump, confirmed statically.

Round 17 exempts `_FlowHazardMult` from negative-value rejection in both extensions.

**Fix** — Validate materially negative accepted-state multipliers consistently across all backends, while preserving appropriate handling of transient numerical trial stages.

### M4. A sufficiently large `dt` suppresses the entire positive simulation horizon

**Locations** — `src/convert.jl:2434-2448,2526-2528`, `src/solvers/discrete.jl:1099-1100,1175,2192,2253,2778,3398,3806,4205`.

```julia
rn = @reaction_network begin
    β, S + I --> 2I
end
p = SellkeProblem(rn, [:S=>3,:I=>1], (0.,1.), [:β=>100.])

solve(DiscreteProblem(p; dt=1e13), SellkeChainBinomial())
solve(p, SellkeDiscrete(dt=1e13))
```

**Expected** — One partial step of duration one, ending at `t=1`.

**Actual, reproduced** — Both return `Success`, `t=[0.0]`, `u=[[3,1]]`.

The nominal-step tolerance is ten time units, exceeding the entire horizon. Network and household discrete loops share the same termination predicate. Their save-grid comparisons also use it at `src/solvers/discrete.jl:1198,1266,2808,3391,3837,3947,4199`.

**Fix** — Base endpoint tolerance on the actual remaining or effective step length. Guarantee one partial step for any representable positive horizon shorter than `dt`.

### M5. Simultaneous waning recoveries bypass `maxevents`

**Locations** — `src/waning.jl:413-416,456-473,545-552,582-589`.

```julia
simulate_waning(0,3,0.,Dirac(1.),ExponentialWaning(1.),
                 (0.,2.); maxevents=1)
```

**Expected** — Stop after one recovery, with two infectious individuals remaining and `MaxIters`.

**Actual, reproduced** — All three recoveries are processed and the solver returns `Success`.

The initial zero-duration recovery drain checks the limit per event. Both positive-time recovery drains omit that check, and the absorption test subsequently precedes the outer event-limit check.

**Fix** — Apply the same per-event guard to both recovery drains and propagate `MaxIters` before absorption handling.

### M6. `waning_flln` reports future-average susceptibility for newly recovered individuals

**Locations** — `src/waning.jl:939-944,957-967`.

```julia
waning_flln(0.,Dirac(1.),ExponentialWaning(1.),(0.,1.);
            S0=0,I0=1,dt=1.)
```

The founder recovers exactly at `t=1`, with recovery age zero.

**Expected** — Effective susceptibility at that instant is `σ(0)=0`.

**Actual, reproduced** — `0.3678794412`, the average susceptibility over the following unit interval.

The output calculation uses the interval-integrated susceptibility intended for transition probabilities.

**Fix** — Compute instantaneous susceptibility using the represented cohort age at the output timestamp. Keep interval integrals for depletion calculations.

### M7. Exact discrete-oracle gradients overflow for subnormal positive probabilities

**Locations** — `src/discrete_methods.jl:56-57,102-114`.

```julia
o = build_discrete_sir_oracle(1,1,1e-310,1.)
discrete_oracle_propagate(o,1;
    param=:β, f=st->1-st[1]).gradient
```

**Expected** — Approximately `0.5`, from differentiating `1-exp(-β/2)`.

**Actual, reproduced** — `Inf`.

The expression `pmf * (k/p - (n-k)/(1-p))` overflows inside `k/p` before multiplication by the small PMF. Both infection and recovery derivative matrices use the helper.

**Fix** — Evaluate the binomial derivative through the neighboring-PMF identity

\[
\partial_p B_{n,k}(p)
=n\left[B_{n-1,k-1}(p)-B_{n-1,k}(p)\right].
\]

## Low

### L1. Discrete fluctuation covariance loses representable survival tails

**Locations** — `src/discrete_methods.jl:819,828,832-839`.

```julia
discrete_fluctuation_covariance(.5,.5,80.,0.,1)
```

**Expected** — Susceptible fraction `0.5exp(-40)` and susceptible variance `0.5(1-exp(-40))exp(-40)`, both approximately `2.12418e-18`.

**Actual, reproduced** — Zero susceptible fraction and an entirely zero covariance matrix.

Computing `1-p` after `p=-expm1(-40)` loses the surviving tail. The recovery expressions have the same defect.

**Fix** — Compute both survival factors directly with `exp(-h)` and reuse them in the Jacobian, covariance and mean updates.

### L2. DKW bound overflows for valid small confidence levels

**Locations** — `src/discrete_methods.jl:734,753`.

```julia
discrete_dkw_band(1000; alpha=1e-310)
```

**Expected** — `0.5977016504949246`.

**Actual, reproduced** — `Inf`, because `2/alpha` overflows before `log` is evaluated. The empirical coverage checker inherits the result.

**Fix** — Evaluate `log(2.0)-log(alpha)`.

### L3. Truncated exponential sampling can return its excluded lower endpoint

**Locations** — `src/discrete_methods.jl:441-454`.

```julia
draw_truncated_exp(1e16, Inf, Random.Xoshiro(1))
```

**Expected** — A sample satisfying the documented strict inequality `a < Q`.

**Actual, reproduced** — Exactly `1e16`. The sampled positive residual is lost during floating-point addition. Both finite and infinite upper-bound branches use the susceptible operation.

**Fix** — Enforce the representable open lower bound with `nextfloat(af)` after inversion, or explicitly reject intervals whose requested precision cannot be represented.

## Documentation / Vignettes

### D1. The Markov surrogate's exact reproduction-number and final-size claim is too broad

**Locations** — `README.md:7`, `docs/src/vignette_nonmarkovian.md:5`, `src/dsl.jl:1166-1169`, `ext/SellkeReproductiveNumbersExt.jl:19-21,155-156`.

Both documents claim exact preservation for single-exit and branch compartments without external competitors. Those conditions alone are insufficient.

```julia
rn = @sellke_network begin
    @infectivity I(a) = 0.0
    1., S + I --> 2I
    1., I --> R
end
```

This model has one infectious exit and no competing exit. Native transmission is identically zero. The generated Catalyst system retains a positive infection reaction because the kernel lives in Sellke metadata.

With five susceptibles and one founder, the native Hybrid probe returned `[5,0,1]`. Inspection confirmed that Catalyst retained its unmodified unit-rate infection reaction. The reproductive-number extension explicitly rejects this model.

**Fix** — Qualify the preservation claim with constant within-compartment infectivity and the relevant homogeneous, closed-population final-size assumptions. Explicitly exclude unsupported age-dependent kernels.

The README Quick Start and both executable vignettes, `vignette_coupling_inference.md` and `vignette_nonmarkovian.md`, otherwise executed successfully in fresh Julia modules.

## Performance Inefficiencies (Non-Bugs)

### P1. Discrete oracle enumeration scans unreachable recovered populations

**Locations** — `src/discrete_methods.jl:76-86`.

```julia
build_discrete_sir_oracle(1,1,1.,1.; N=1_000_000)
```

The state-count estimate correctly predicts five states. The enumeration nevertheless visits 2,000,001 candidate `(S,I)` pairs and discards all except five.

**Fix** — Restrict the inner range to `0:(S0+I0-s)`.

### P2. FCLT allocates and populates an unused dense matrix for every path

**Locations** — `src/volterra_limits.jl:977,1081-1082,1141-1142`.

Every `to_volterra_fclt` path allocates `δ_in` with dimensions `n_steps × n_sp`. Both writes duplicate updates to `δS_coh`. Repository-wide inspection confirms that no subsequent calculation reads `δ_in`.

For 400 paths, 1,000 steps and 100 species, this accounts for 320 MB of cumulative unnecessary allocation.

**Fix** — Remove the matrix and both redundant writes.

### P3. RTC allocates a complete floating-point state on every event

**Location** — `src/solvers/rtc.jl:198-200`.

Round 17's overflow correction executes `Float64.(u)` inside the event loop. A million-event trajectory with 100 species allocates approximately 800 MB of floating-point payload for these conversions alone.

**Fix** — Allocate the floating-point evaluation buffer once before the loop and update it in place. Retain the arithmetic promotion required by H4.

### P4. `beta_interval` computes an unused closed-component table

**Locations** — `src/solvers/final_size.jl:332-369,880-881,906-909`.

Every `beta_interval` evaluation computes `closed_noninf_scc`. The resulting local variable is never consumed. The interval accumulator uses only `can_reach_inf_or_abs`.

The unnecessary graph traversal repeats across Rao–Blackwell posterior replicates, including through `src/solvers/final_size.jl:1487-1491`.

**Fix** — Remove the unused table construction from the interval-only path, or cache it if subsequently required.

## Summary

| Severity | Confirmed findings |
|---|---:|
| Critical | None |
| High | 12 |
| Medium | 7 |
| Low | 3 |
| Documentation / Vignettes | 1 |
| Performance Inefficiencies (Non-Bugs) | 4 |
| **Total** | **27** |

**Convergence assessment — Not converged.** The audit identified **22 correctness defects**, including regressions in the shared Round 17 diff and incomplete propagation of fixes across sibling implementations.

The highest-priority corrections are H2–H5, H7, and H10–H12. These affect ordinary time-dependent models, stochastic inference, mathematical lowering, temporal causality and posterior correctness.

**Audit coverage and limitations**

- Inspected Round 17 commit `e865c05ef33b37dbd23ffbc80db81cda35534f80`, including its statistics and source/extension diff.
- Used Julia 1.13.4 for targeted live probes, including JumpProcesses. PDMP, OrdinaryDiffEq, Graphs and ReproductiveNumbers extension-specific conclusions were based on source inspection where live backend execution was unavailable.
- `ext/SellkeDelaySSAToolkitExt.jl` does not exist at this `HEAD`. The low-rank EPN implementation was reviewed under its actual function names.
- No additional confirmed findings emerged from the remaining reviewed converter, continuum, low-rank, graph, observable or discrete MCMC paths.
- The full package suite and the 1,492-case fuzz harness were not rerun. Their existing results do not establish coverage of these counterexamples.
- **No files were edited.** The working-tree status remained unchanged.