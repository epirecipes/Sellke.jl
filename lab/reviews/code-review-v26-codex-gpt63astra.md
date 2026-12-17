# Round 26 correctness audit — Slice B

## Coverage

| File | Status | Finding IDs |
|---|---:|---|
| `src/adapter.jl` | 1 | B-L1 |
| `src/classify.jl` | 1 | B-H1 |
| `src/contact.jl` | CLEAN — 0 bugs found | |
| `src/dsl.jl` | 1 | B-L2 |
| `src/interventions.jl` | 1 | B-M7 |
| `src/metadata.jl` | CLEAN — 0 bugs found | |
| `src/problem.jl` | 1 | B-M6 |
| `src/stratify.jl` | CLEAN — 0 bugs found | |
| `src/solvers/discrete.jl` | 4 | B-H4, B-M1, B-M2, B-D1 |
| `src/solvers/final_size.jl` | 2 | B-H2, B-H3 |
| `src/solvers/hybrid.jl` | 2 | B-M4, B-M5 |
| `src/solvers/individual.jl` | 3 | B-H2, B-M3, B-M4 |
| `src/solvers/network.jl` | 2 | B-M2, B-D1 |
| `src/solvers/order_stat.jl` | 1 | B-M4 |
| `src/solvers/rtc.jl` | 1 | B-L3 |
| **Shared diff `4f65553`** | **25/25 files inspected** | **20 additional findings**, plus overlapping Slice B findings |

### Audit summary

| Severity | Slice B | Additional shared diff | Total distinct |
|---|---:|---:|---:|
| Critical | 0 | 0 | 0 |
| High | 4 | 3 | **7** |
| Medium | 7 | 13 | **20** |
| Low | 3 | 4 | **7** |
| Doc | 1 | 0 | **1** |
| **Total** | **15** | **20** | **35** |

I verified HEAD `4f65553a5b0f8d92654a22cd5df742d3dfe65bae`, inspected the requested diff, and ran targeted reproducers under **Julia 1.13.4 and ForwardDiff 1.5.0**. No repository files were modified. I did not run the complete package test suite.

The most consequential findings are the erroneous Level-1 classification, violation of the newly documented pathwise replay guarantee, incorrect beta intervals, and silent premature solver termination. Several shared-diff findings expose failures in the numerical safeguards introduced by Round 25.

Cross-file findings are counted once. The shared-diff section distinguishes defects in changed code and missed symmetric cases from the broader Slice B audit.

## Common reproducer setup

The following definitions are shared by the Julia snippets below.

```julia
using Sellke, Catalyst, Distributions, SciMLBase

const S = Sellke
const FD = Base.require(Base.PkgId(
    Base.UUID("f6369f11-7733-5829-9624-2563aa707210"),
    "ForwardDiff"
))

n = SellkeNoise(1, 1)
eid = UInt64(1)
zmin = nextfloat(0.0)

sir = @reaction_network begin
    β, S + I --> 2I
    γ, I --> R
end

imm = @reaction_network begin
    λ, ∅ --> X
end

pr = SellkeProblem(sir, [9,1,0], (0.,20.),
                   [:β=>1., :γ=>1.])

function pairprob(sus, inf, β, γ)
    rn = with_sellke(sir; species=[
        :I=>SpeciesSellkeSpec(infectivity=Dirac(inf)),
        :S=>SpeciesSellkeSpec(susceptibility=Dirac(sus))
    ])
    SellkeProblem(rn, [1,1,0], (0.,Inf),
                  [:β=>β, :γ=>γ])
end
```

# Part 1 — Slice B findings

## B-H1 — Degenerate LogNormal incorrectly permits a closed infectious cycle

**High** · `src/classify.jl:1320–1354, 1357–1378, 1454–1458`

Round 25 canonicalizes degenerate LogNormal competing clocks elsewhere. The Level-1 reachability analysis still obtains their ordinary LogNormal support bounds.

```julia
cyc = @reaction_network begin
    β, S + I --> 2I
    a, I --> J
    b, I --> R
    c, J --> I
end

for d in (Dirac(2.), LogNormal(log(2.), 0.))
    rc = with_sellke(cyc; exits=[
        (:I=>:J)=>Dirac(1.),
        (:I=>:R)=>d
    ])
    @show S.classify(rc,
        [:β=>1., :a=>1., :b=>1., :c=>1.]).level
end
```

**Observed**

```text
:trajectory
:final_size
```

**Expected** Both classifications must be `:trajectory`. The recovery clock always loses to the deterministic transition at age 1. The infectious individual cycles between I and J indefinitely.

The erroneous classification admits a model with an infinite infectious lifetime into the finite-lifetime closure engine.

**Fix** Canonicalize `LogNormal(μ,0)` to `Dirac(exp(μ))` before competing-clock reachability analysis, or return that same value from both support helpers.

## B-H2 — Counter reactions break the single-role pathwise replay guarantee

**High** · `src/solvers/individual.jl:15, 534–548, 1900–1925, 2514–2518`  
`src/solvers/final_size.jl:12–14, 123–138`

The newly strengthened Round 25 docstrings guarantee pathwise agreement for single-role Level-1 models. Distinct counter increments create duplicate destinations and disable canonical destination sampling.

```julia
rn = @reaction_network begin
    β,  S + I --> 2I + C
    2β, S + I --> I + R
    β,  S + I --> 2I
    γ,  I --> R
end

p = SellkeProblem(rn,
    [:S=>10, :I=>1, :R=>0, :C=>0],
    (0.,Inf), [:β=>0.25, :γ=>1.];
    counter_species=[:C])

@show p.report.level
@show final_size(p; seed=2).total_infected
@show 10 - last(solve(p, SellkeIndividual(); seed=2)[:S])
```

**Observed**

```text
:final_size
9
10
```

**Expected** Identical infection counts under shared noise.

The three infection outcomes have destinations I, R, I. The individual solver samples their interleaved reaction weights, while final size samples the aggregated destination probabilities. Both use the same categorical noise coordinate for different partitions.

**Fix** First select the canonical destination using the Level-1 `P` row. Select among counter-specific reactions conditional on that destination using a separate noise coordinate and their relative hazards.

## B-H3 — `beta_interval` loses a finite lower endpoint through premature overflow

**High** · `src/solvers/final_size.jl:1092–1099, 1130–1136, 1167–1174`

The beta-interval engine accumulates ordinary `Float64` pressure increments before converting them into mantissa-exponent form.

```julia
p = pairprob(1e-200, 1e200, 1., 1e-150)

b = beta_interval(p.system, p.u0, p.p, 1, p.noise)
@show b
@show final_size(remake(p; p=[:β=>1e-180])).total_infected
```

**Observed**

```text
BetaInterval(0.0, Inf, true, 1, ...)
0
```

**Expected** The lower endpoint is approximately `2.232629914298419e-147`. A beta of `1e-180` is consequently outside the interval for one infection.

The verified founder duration is `6.533956711081396e145`. The susceptibility and infectivity factors cancel, leaving a finite threshold-to-duration ratio. The intermediate unscaled pressure exceeds `floatmax`.

**Fix** Supply `ΔΛ_val` and `ΔΛ_exp` to `_accumulate_autonomous_case!`, as the main final-size engine already does. Accumulate those pairs directly for founders and subsequent infections.

## B-H4 — Infinite-horizon discrete network solve silently terminates before exposure

**High** · `src/solvers/discrete.jl:3220–3233, 3377–3391`

Round 25 changed the stepping path to use scaled local hazards. The absorbing-state check still reads the rounded `Float64` hazard.

```julia
p = pairprob(1e200, 1e-200, 1e-180, 0.)

alg = SellkeDiscrete(
    dt=1e190,
    contact=NetworkContact(2, [(1,2)])
)

for T in (Inf, 1e190)
    x = solve(remake(p; tspan=(0.,T)), alg; maxevents=5)
    @show x.t x.u x.retcode
end
```

**Observed**

```text
[0.0]
[[1,1,0]]
Success

[0.0, 1.0e190]
[[1,1,0], [0,2,0]]
Success
```

**Expected** Both runs infect the susceptible during the first step.

The incoming rate `1e-380` underflows as a `Float64`. The susceptibility-adjusted first-step exposure is `1e10`.

**Fix** Make `can_local` use the same positive-hazard predicate as the stepping loop, including `λ_in_v[i] > 0.0 || inf_edge_cnt[i] > 0`.

## B-M1 — Discrete household rate multiplication creates certain infection spuriously

**Medium** · `src/solvers/discrete.jl:4500–4504, 4573–4576, 4663–4669`

```julia
rn = with_sellke(sir; species=[
    :I=>SpeciesSellkeSpec(infectivity=Dirac(1e-310))
])
p = SellkeProblem(rn, [1,1,0], (0.,4.),
                  [:β=>1., :γ=>1e-6])

for ct in (Households([2]; β_local=1e308),
           Households([2]; β_local=0., β_global=1e308))
    @show solve(p, SellkeDiscrete(dt=4., contact=ct)).u[end]
    @show solve(p, SellkeNetwork(ct)).u[end]
end
```

**Observed** Both discrete runs finish at `[0,2,0]`. Both continuous controls finish at `[1,1,0]`.

**Expected** `[1,1,0]` in all four cases. The first-step pressure is about `0.02`, below the verified threshold `0.41710361678126595`.

The expression `(1e308 / 2) * 4` overflows before multiplication by the small infectivity.

**Fix** Apply the denominator, timestep and effective infectivity as separate scaled operations. Preserve the resulting representation through infection-reaction selection.

## B-M2 — Global mixing division underflows before infectivity scaling

**Medium** · `src/solvers/network.jl:389–390, 767–769`  
`src/solvers/discrete.jl:2637–2647, 2931–2934, 4500–4504`

```julia
rn = with_sellke(sir; species=[
    :I=>SpeciesSellkeSpec(infectivity=Dirac(1e308))
])
p = SellkeProblem(rn, [1,1,0], (0.,1e18),
                  [:β=>1., :γ=>1e-25])

ct = MultiLayer(2, []; β_global=zmin)

@show solve(p, SellkeNetwork(ct)).u[end]
@show solve(p, SellkeDiscrete(dt=1e18, contact=ct)).u[end]

hh = Households([2]; β_global=zmin, β_local=0.)
@show solve(p, SellkeNetwork(hh)).t
```

**Observed**

```text
[1,1,0]
[1,1,0]
[0.0, 1.688454237983144e15, 1.0e18]
```

**Expected** Both MultiLayer runs should finish at `[0,2,0]`. The global accumulated pressure is approximately `247.03`.

`β_global / 2` rounds to zero before the large effective infectivity can restore the scale. The discrete household implementation exhibits the same loss.

**Fix** Represent the global mixing coefficient as a mantissa-exponent pair before division by population size. Preserve it through multiplication by effective infectivity and the timestep.

## B-M3 — Individual Level-1 hazard underflow silently drops infections

**Medium** · `src/solvers/individual.jl:1617–1624, 1654–1659, 1721–1728`

```julia
p = pairprob(1e200, 1e-200, 1e-180, 1e-190)

@show final_size(p).total_infected
@show solve(p, SellkeIndividual()).u[end]
```

**Observed**

```text
1
[1,0,1]
```

**Expected** `[0,0,2]`, consistent with the final-size result.

The individual engine computes `1e-180 * 1e-200` as zero. Its scaled fallback is triggered by overflow alone. The subsequent `hg > 0` guard discards the driven clock.

**Fix** Extend the scaled evaluation path to positive products that underflow. Carry sufficient scale information through threshold crossing and accumulated-pressure updates.

## B-M4 — Order-statistic and hybrid solvers reject representable event times

**Medium** · `src/solvers/individual.jl:1456–1465`  
`src/solvers/order_stat.jl:110–134, 169–170`  
`src/solvers/hybrid.jl:1420–1446`

```julia
rn = with_sellke(sir; species=[
    :I=>SpeciesSellkeSpec(infectivity=Dirac(1e120))
])
p = SellkeProblem(rn, [1,1,0], (0.,1.),
                  [:β=>1e200, :γ=>1.])

solve(p, SellkeOrderStat())
solve(p, SellkeHybrid())

@show solve(p, SellkeIndividual()).t[2]
```

Run the two failing calls independently.

**Observed** Both fail with `Invalid per-capita hazard Inf` at time zero. The individual solver obtains a first event at `2.956e-320`.

**Expected** A finite positive infection time. The product hazard exceeds the `Float64` range, while its reciprocal times the threshold remains representable.

**Fix** Preserve the scaled heterogeneous hazard in the common evaluator and consumers. Compute crossing times and hazard integrals with that scale before converting to ordinary floating-point values.

## B-M5 — Round 25 CHV phantom-rate regularization violates `saveat` invariance

**Medium** · `src/solvers/hybrid.jl:2369–2375, 3054–3074, 3324–3332`

```julia
cf = ContinuousFlow([0.], (du,x,u,t)->(du[1]=0.))
p = SellkeProblem(imm, [0], (0.,5.), [:λ=>0.7];
                  continuous_flow=cf)

for sv in (nothing, 0.5)
    x = solve(p, SellkeHybrid(CHVInversion());
              saveat=sv, save_events=true)
    @show x.events.times
end
```

**Observed**

```text
[0.708434426, 1.456151160, 4.692763002]

[0.792628703, 2.718418079, 3.944287689, 3.995476763]
```

**Expected** Identical seeded events. The continuous state is constant and the immigration hazard is constant.

The new phantom rate depends on `t_limit - t`. Output-only checkpoints change that limit and therefore change the partition of real and phantom arrivals.

This establishes a shared-noise reproducibility failure. It does not establish a biased marginal event distribution.

**Fix** Determine the phantom rate from physical boundaries and retain it across output-only checkpoints. Preserve the same residual aggregate hazard budget.

## B-M6 — Symbolic parameter indexing returns the wrong parameter

**Medium** · `src/problem.jl:566–574`

```julia
si = S.SymbolicIndexingInterface

p = SellkeProblem(sir, [9,1,0], (0.,20.),
                  [:γ=>3., :β=>2.])

i = si.parameter_index(p, :β)
@show i
@show si.parameter_values(p, i)
@show si.parameter_values(solve(p, SellkeIndividual()), i)
```

**Observed**

```text
1
:γ => 3.0
:γ => 3.0
```

**Expected** Both indexed parameter lookups return the numeric value `2.0`.

The symbolic container uses canonical system order. `parameter_values` returns the original user-supplied pair vector in input order.

**Fix** Return a numeric parameter vector in `adapted.parameters` order, populated from the resolved `report.param_values`. Use the same representation for problems and solutions.

## B-M7 — Exact intervention summation overflows despite a finite correctly rounded result

**Medium** · `src/interventions.jl:519–535, 549–584, 663–665`

```julia
v = [floatmax(), 2.0^970, -2.0^915]

@show S._exact_sum_f64(v)
@show Float64(sum(BigFloat, v))

prog = InterventionProgram([
    add_param(:β, x; during=(0.,1.))
    for x in (2.0^970, -2.0^915)
])

@show S.compile_interventions(
    prog, Dict(:β=>floatmax()))[1].updates
```

**Observed**

```text
Inf
1.7976931348623157e308
[:β => Inf]
```

**Expected** The compiled parameter remains `floatmax()`.

The exact sum lies immediately below the overflow rounding boundary. The compression fallback loses the small negative correction when restoring the large component.

**Fix** When expansion reconstruction overflows, perform the final rounding using the whole expansion. A rare high-precision fallback with sufficient precision for the exponent spread is also suitable.

## B-L1 — Allocating propensity evaluation rejects Dual-valued states

**Low** · `src/adapter.jl:107–115`

```julia
cp = S.compile_propensities(
    S.adapt_reaction_system(sir),
    [:β=>1., :γ=>1.]
)

FD.derivative(x->cp([x,2.,0.], 0.)[1], 3.)

FD.derivative(
    x->cp(zeros(typeof(x),2), [x,2.,0.], 0.)[1],
    3.
)
```

**Observed** The allocating call throws `MethodError: Float64(::ForwardDiff.Dual...)`. The in-place control returns `2.0`.

**Expected** Both derivatives equal `2.0`.

**Fix** Allocate the output using `promote_type(Float64, eltype(u), typeof(t))`.

## B-L2 — Scaled-product helper discards the derivative of its log scale

**Low** · `src/dsl.jl:47–60, 72–77`

```julia
@show S._safe_scaled_prod(2., 3., log(2.))
@show FD.derivative(
    l->S._safe_scaled_prod(2., 3., l), log(2.))
```

**Observed**

```text
3.0
0.0
```

**Expected** The derivative is `-3.0`, also the derivative registered with Symbolics on line 77.

`rem_scale` is evaluated exclusively with the primal value `Lp`.

**Fix** Retain `Lp` for determining the integer exponent. Compute the fractional exponential using `convert(T,L)`, following `_safe_scaled_div`.

## B-L3 — RTC overflow across a large signed time interval

**Low** · `src/solvers/rtc.jl:231–251, 273`

```julia
simulate_rtc(
    imm, [0], (-1e308,1e308), [:λ=>1e-308];
    tape=InjectedRTCTape([[1.9,3.]])
)
```

**Observed**

```text
Negative residual -Inf at horizon for channel 1.
```

**Expected** One immigration event near `9e307`, followed by a residual approximately `2.9` at the horizon.

Both `1.9 / 1e-308` and `t_end - t` overflow, although the absolute event time and integrated hazard are finite.

**Fix** Use a scaled or high-precision fallback for overflowing waiting-time and horizon differences. Compute the absolute crossing time before converting back to `Float64`.

## B-D1 — Transmission-tree documentation omits the household restriction

**Doc** · `src/solvers/network.jl:16–18, 1170–1171`  
`src/solvers/discrete.jl:64–68, 4869–4870`

```julia
hh = Households([10])

solve(pr, SellkeNetwork(hh);
      save_transmission_tree=true)

solve(pr, SellkeDiscrete(contact=hh);
      save_transmission_tree=true)
```

**Observed** Both calls throw `ArgumentError` explicitly stating that transmission trees are unsupported for two-level Households.

**Expected** The algorithm docstrings should identify that restriction alongside the supported contact structures.

**Fix** Qualify the existing transmission-tree capability statements with the supported contact structures and explicitly exclude `Households`.

# Part 2 — Additional shared diff findings

The following 20 distinct findings concern changed code or closely related missed cases in `4f65553`. B-H1, B-H2, B-H4 and B-M5 above also directly concern Round 25 changes or their symmetric call sites.

## B-H5 — Memoryless Weibull shortcut corrupts ForwardDiff shape gradients

**High** · `src/diagnostics.jl:1914–1916, 1934–1942, 2113–2121`

```julia
gs(k) = (policy=:competing, rx_idxs=[1],
         dists=[Weibull(k,1.)])

ex(k) = S._score_autonomous_exit(
    gs(k), 1, 3., 2., typeof(k); Δτ_obs=1.)

ce(k) = S._score_autonomous_censored(
    gs(k), 3., 2., typeof(k);
    t0_founder=0., t_end=1.)

for f in (ex, ce)
    @show FD.derivative(f, 1.)
    @show (f(1+1e-6)-f(1-1e-6))/2e-6
end
```

| Score | Observed AD | Expected, central difference |
|---|---:|---:|
| Observed exit | 1.0 | 0.1890697838291544 |
| Censored exit | 0.0 | −1.9095425047854775 |

The distribution is memoryless at shape 1. Its derivative with respect to shape still depends on founder age. Round 25 tests the primal shape alone and replaces the conditional score with a residual-only score.

**Fix** Bypass the memoryless shortcut when Weibull shape carries differentiation information. Retain the shortcut for ordinary constant shape 1.

## B-H6 — Binomial likelihood loses the supplied complementary probability

**High** · `src/observations.jl:467–501, 933–935`

```julia
@show observation_loglikelihood(
    PrevalenceSurvey(10^18;
        sensitivity=1., specificity=1e-18),
    [0.], [10^18]
)

@show S._logpmf_binomial(
    10^18-1, 10^18, 1.; q=1e-18)
```

**Observed** Both return `0.0`.

**Expected** Approximately `-1.0` in both cases.

The all-positive probability is approximately `exp(-1)`. Round 25 preserves the small negative probability, but the likelihood still calls `log(pf)` after `pf` has rounded to one. The general deviance branch has the analogous subtraction problem.

**Fix** Introduce a symmetric `_log_p_val()` using `log1p(-qf)` when the supplied complement is small. Compute the near-one deviance displacement using `(n-y)-n*q`.

## B-H7 — Overflowing hazard upper bound falsely implies complete infection

**High** · `src/laplace.jl:1396–1408`

```julia
m = S.BivariateTraitLaplace(
    [1.], [1e-310], [2.])

@show S.laplace_final_size_by_scale(
    m, 1e308; s0=.99, i0=.01)
```

**Observed**

```text
(final_size = 0.99,
 total_hazard = Inf,
 susceptible_final = 0.0)
```

**Expected**

```text
final_size ≈ 0.0002019785691582603
total_hazard ≈ 2.0403957138316523e306
```

An independent finite fixed-point calculation is:

```julia
let z = 0.0
    for _ in 1:100
        z = .99 * (-expm1(-.02 * (z + .01)))
    end
    @show z
end
```

Round 25 treats an overflowing upper bound and a positive initial infection fraction as evidence for an infinite root. Very small susceptibility makes the actual root finite.

**Fix** Bracket and solve in scaled hazard coordinates. Return infinite pressure only after establishing that the positive root exceeds the representable range.

## B-M8 — Truncated exponential Laplace transform fails for overflowing interval products

**Medium** · `src/laplace.jl:2381–2402`

```julia
@show S.dwell_laplace(
    truncated(Exponential(1.), 0., 1e308), 2.)

@show S.dwell_laplace(
    truncated(Exponential(1e-310), 0., 1.), 1.)
```

**Observed** `0.0` and `NaN`.

**Expected** Approximately `1/3` and `1.0`.

The fallback evaluates logarithms of ratios whose arguments have already overflowed.

**Fix** For large positive interval products, cancel the common interval length algebraically and evaluate the limiting ratio `1/(1+sθ)` in a scale-safe form.

## B-M9 — Gamma multihit remaining variance returns NaN near zero hazard

**Medium** · `src/laplace.jl:1302–1315`

```julia
m = S.MultiHitThreshold(Gamma(2.,1.))
@show S.remaining_susceptibility_var(m, 1e-200)
```

**Observed** `NaN`.

**Expected** `-1.0` to floating-point precision. The exact expression is `-1/(1+H)^2`.

The new finite polynomial in inverse powers of `z` overflows in both numerator and denominator.

**Fix** Use a polynomial in nonnegative powers for small `z`, or normalize the recurrence before evaluating the derivative ratio.

## B-M10 — Gamma multihit variance has an incorrect shape derivative at one

**Medium** · `src/laplace.jl:871–880, 1299–1303, 1333–1334`

```julia
f(a) = S.remaining_susceptibility_var(
    S.MultiHitThreshold(Gamma(a,1.)), 1.)

@show FD.derivative(f, 1.)
@show (f(1.000001)-f(.999999))/2e-6

FD.derivative(f, 1.01)
```

**Observed**

```text
0.0
-0.4036526379258382
MethodError: _gamma_inc(::ForwardDiff.Dual, ...)
```

**Expected** The shape derivative at one is approximately `-0.403652638`. Nearby shapes should also differentiate successfully.

The primal-only equality shortcut suppresses the derivative. Outside the shortcut, the generic calculation reaches an unsupported incomplete-gamma method.

**Fix** Restrict the constant-zero fast path to constant shape parameters. Provide a differentiable Gamma survival/hazard calculation for the remaining path, including the limit through shape 1.

## B-M11 — Degenerate LogNormal is incorrectly classified as having zero MGF radius

**Medium** · `src/laplace.jl:2465–2467, 2590–2593, 2675–2677`

```julia
d = LogNormal(0.,0.)

@show S.dwell_laplace(d, -1.)
@show S.euler_lotka_r(Dirac(1.), .5)

S.euler_lotka_r(d, .5)
```

**Observed** The transform returns `Inf`. The LogNormal Euler–Lotka calculation throws `DomainError`. The equivalent Dirac calculation returns `-1.2564312086261697`.

**Expected** Transform `exp(1)`, Euler–Lotka root `-1.2564312086261697`.

This is another missed symmetric case of Round 25's degenerate LogNormal canonicalization.

**Fix** Canonicalize zero-scale LogNormal before transform and MGF-domain dispatch.

## B-M12 — Extinction probability rounds to zero for a finite positive probability

**Medium** · `src/laplace.jl:2567–2588`

```julia
@show S.branching_extinction_prob(Dirac(1.), 40.)
@show exp(-40.)
```

**Observed**

```text
0.0
4.248354255291589e-18
```

**Expected** Approximately `4.248354255291589e-18`. The probability of zero offspring alone supplies that positive lower bound.

The Round 25 algorithm solves for survival probability `p`. For this input, `p` rounds to one, and the final subtraction returns zero.

**Fix** Near `p=1`, recover extinction probability from `dwell_laplace(d, β*p)` using the fixed-point identity.

## B-M13 — Truncated lower-tail CDF still catastrophically cancels

**Medium** · `src/distributions.jl:1174–1196`

```julia
d = truncated(Exponential(1.), 25., 26.)
x = 25.000001

@show S._safe_cdf(d, x)
@show exp(S._safe_logcdf(d, x))
@show -expm1(-(x-25)) / -expm1(-1.)
```

**Observed**

```text
0.0
1.5819759175074452e-6
1.5819759175074382e-6
```

**Expected** Approximately `1.58197591750744e-6`.

The new CDF branch subtracts two untruncated CDF values near one whenever the total truncation mass exceeds `1e-12`.

**Fix** Use stable interval log mass or the existing `_safe_logcdf` path whenever the endpoint CDF subtraction is ill-conditioned.

## B-M14 — Competing Pareto shape sum overflow destroys probability normalization

**Medium** · `src/distributions.jl:1878–1919`

```julia
@show S.surrogate_rates_competing([
    Pareto(1e308,1.),
    Pareto(1e308,1.)
])
```

**Observed**

```text
(rates = [0.0, 0.0],
 probs = [0.0, 0.0],
 mean_min = 1.0)
```

**Expected** Probabilities and rates approximately `[0.5,0.5]`.

The symmetric clocks must each win half the races. The sum of shapes overflows, turning both normalized shape fractions into zero.

**Fix** Normalize the active shapes by their maximum before summing. Use scaled shape ratios in each finite interval and in the terminal tail.

## B-M15 — Competing Pareto mean overflows across widely separated scales

**Medium** · `src/distributions.jl:1885–1901, 1910–1919`

```julia
@show S.surrogate_rates_competing([
    Pareto(.25, 1e-300),
    Pareto(2., 1e300)
])
```

**Observed** `mean_min = Inf`, with both surrogate rates zero.

**Expected** A finite mean approximately `2.13333333333333e150`.

The piecewise mean integral has a finite value. Its intermediate `expm1` overflows before multiplication by the very small lower endpoint.

**Fix** Evaluate the interval contribution from scaled endpoint survival products, or combine its exponential and prefactor in log space before exponentiation.

## B-M16 — Weibull residual sampler underflows a representable residual to zero

**Medium** · `src/distributions.jl:3163–3171`

```julia
e = S.draw_exp(n, S.LANE_DWELL, eid, 0, 1)

@show S.sample_conditional_residual(
    n, Weibull(2.,1.), 1e200,
    S.LANE_DWELL, eid, 0, 1)

@show e / 2e200
```

**Observed**

```text
0.0
3.266978355540698e-205
```

**Expected** Approximately `3.266978355540698e-205`.

The relative residual underflows during `exp(log_r)`. Multiplication by the large age occurs too late.

**Fix** In the very-small-relative-residual regime, evaluate `exp(log(age) + log_r - log(α))`, using the first-order expansion with a controlled cutoff.

## B-M17 — Weibull log-survival loses relative displacement near a large scale

**Medium** · `src/distributions.jl:1391–1396, 3166–3167`  
`src/diagnostics.jl:1159–1161, 1331`

```julia
d = Weibull(1e15, 1e100)
x = nextfloat(1e100)

@show S._safe_logccdf(d, x)
@show S._logccdf_ad(d, x, 0.)

@show Float64(-exp(
    big(1e15)*log(big(x)/big(1e100))))
```

**Observed**

```text
-1.0
-1.0
-1.2144203554131192
```

**Expected** `-1.2144203554131192`.

The separately rounded logarithms of `x` and the scale are equal. Multiplication by the large shape magnifies the lost relative displacement.

**Fix** Use `log1p((x-θ)/θ)` near unity. Retain the difference-of-logs formula for widely separated magnitudes. Share the helper across sampling and scoring.

## B-M18 — Subnormal MCMC chains produce NaN ESS

**Medium** · `src/inference_ncp.jl:550–563`

```julia
x = collect(1.:20.)

@show S._mcmc_ess(x)
@show S._mcmc_ess(x * 1e-320)
```

**Observed**

```text
2.865761689291102
NaN
```

**Expected** Approximately the same ESS for both chains.

The Round 25 normalization computes `1/max_x`, which overflows for a nonzero subnormal maximum.

**Fix** Divide each observation directly by `max_x`. Apply the same change to the secondary normalization.

## B-M19 — Sobol normalization fails for subnormal responses

**Medium** · `src/sensitivity.jl:60–78, 283–296`

Minimal internal reproducer:

```julia
@show S._janon_s1([1.,2.], [1.,2.])
@show S._janon_s1([1e-320,2e-320],
                  [1e-320,2e-320])
```

**Observed** `1.0` and `0.0`.

The public API also reproduces the problem.

```julia
for s in (1., 1e-320)
    r = sellke_sobol(
        pr, [:β=>Uniform(.1,1.)],
        sol->s*sol.u[end][1];
        n_samples=16,
        bootstrap=0,
        lanes=Symbol[]
    )
    @show r
end
```

| Response scale | Mean | S1 | ST |
|---|---:|---:|---:|
| `1.0` | 2.40625 | −0.2467 | 0.2357 |
| `1e-320` | NaN | NaN | 0.0 |

**Expected** The scaled mean remains finite and the dimensionless indices remain approximately unchanged.

**Fix** Replace reciprocal multiplication by direct division in both `_janon_s1` and pooled-response normalization.

## B-M20 — CTMC BigFloat fallback fails on overflowing generator-time products

**Medium** · `src/oracles.jl:424–438, 473–479`

```julia
o = S.build_network_sir_ctmc_oracle(
    zeros(1,1), [1e308], [1])

S.ctmc_transient(o, 2.)

S._expm_row_bigfloat(
    [-1e308 1e308; 0. 0.], 2., 1)
```

**Observed**

```text
ArgumentError: matrix contains Infs or NaNs
InexactError: Int64(Inf)
```

**Expected** `[0.0,1.0]` for this two-state recovery process.

The ordinary matrix exponential throws before the fallback predicate executes. The fallback itself converts its BigFloat norm to `Float64` before taking a logarithm.

**Fix** Detect overflowing generator-time products before calling `exp`, and compute `ceil(Int, log2(norm1))` directly in BigFloat arithmetic.

## B-L4 — Pareto equilibrium-age sampler overflows the mean before scaling

**Low** · `src/distributions.jl:3841–3851`

```julia
u = S.draw_uniform(n, S.LANE_INIT, eid, 0, 1)

@show u
@show S._sample_euler_lotka_single(
    n, Pareto(2.,1e308), 0., eid, 0)

@show 1e308 * (u / .5)
```

**Observed**

```text
0.16344225122162392
9.999999999999998e307
3.2688450244324785e307
```

**Expected** `3.2688450244324785e307`.

The newly added sampler forms an overflowing Pareto mean, then clamps the resulting infinity to the predecessor of the scale.

**Fix** Compute the lower-branch age as `θ_p * (u / p_lo)`.

## B-L5 — Deterministic midpoint threshold overflows integer comparison

**Low** · `src/noise.jl:899–905`

```julia
N = typemax(Int)
dn = DeterministicSellkeNoise(
    threshold_mode=:midpoint, n_sus=N)

@show S.draw_exp(dn, S.LANE_Q_IND, 1, 0, N)
@show log(Float64(N)) - log(.5)
```

**Observed**

```text
Inf
44.3614195558365
```

**Expected** `44.3614195558365`.

The comparison `2*k > S0` wraps around for sufficiently large `Int` values. Execution then enters the cancellation-prone branch.

**Fix** Replace the comparison with `k > S0 ÷ 2`.

## B-L6 — RK4 final weighting loses a representable subnormal-step increment

**Low** · `src/gradients.jl:1459–1461, 1478–1481`

```julia
r = S.network_sir_message_passing(
    [0. 0.; 1e308 0.],
    zeros(2), [1], (0.,zmin);
    dt=zmin)

@show r.expected_infected[end]
@show -expm1(-1e308 * zmin)
```

**Observed**

```text
0.0
≈ 4.940656458412464e-16
```

**Expected** Approximately `4.940656458412464e-16`.

Round 25 scales the intermediate RK4 stages safely. The final weighted addition still forms `h_sub/6` and `h_sub/3`, both of which underflow.

**Fix** Multiply each derivative by `h_sub` first, then apply its RK4 weight.

## B-L7 — DSA log-likelihood loses a positive normalization over the smallest time interval

**Low** · `src/experimental.jl:216–222, 245–254, 326–334`

```julia
spec = S.Experimental.DSASpec(1.,1.,1.)

@show S.Experimental.dsa_loglikelihood(
    spec, [zmin], zmin)

@show -log(zmin)
```

**Observed**

```text
-Inf
744.4400719213812
```

**Expected** Approximately `744.4400719213812`.

The new logarithmic cumulative-hazard path computes `log(h/6)`. The adaptive RK4 calculation also evaluates two zero-length half steps when `h` is the smallest positive subnormal.

**Fix** Compute `log(h)-log(6.0)`, scale the RK4 increments before division, and use the full step when a positive half step is unrepresentable.

# Shared diff coverage detail

All 25 files in `git show 4f65553 -- src ext` were inspected. The commit contains no modified `ext/` files.

| Changed file | Confirmed findings or relevant overlap |
|---|---|
| `src/contact.jl` | 0 bugs found |
| `src/convert.jl` | 0 bugs found |
| `src/deterministic.jl` | 0 bugs found |
| `src/diagnostics.jl` | B-H5, B-M17 |
| `src/discrete_methods.jl` | 0 bugs found |
| `src/distributions.jl` | B-M13–B-M17, B-L4 |
| `src/experimental.jl` | B-L7 |
| `src/gradients.jl` | B-L6 |
| `src/inference_ncp.jl` | B-M18 |
| `src/interventions.jl` | B-M7 in broader slice |
| `src/laplace.jl` | B-H7, B-M8–B-M12 |
| `src/lowrank_epn.jl` | 0 bugs found |
| `src/noise.jl` | B-L5 |
| `src/observations.jl` | B-H6 |
| `src/oracles.jl` | B-M20 |
| `src/problem.jl` | B-M6 in broader slice |
| `src/rare_events.jl` | 0 bugs found |
| `src/sensitivity.jl` | B-M19 |
| `src/solvers/discrete.jl` | B-H4, B-M1, B-M2, B-D1 |
| `src/solvers/final_size.jl` | B-H2, B-H3 |
| `src/solvers/hybrid.jl` | B-M4, B-M5 |
| `src/solvers/individual.jl` | B-H2, B-M3, B-M4 |
| `src/solvers/network.jl` | B-M2, B-D1 |
| `src/solvers/order_stat.jl` | B-M4 |
| `src/waning.jl` | 0 bugs found |

The table identifies affected files. It does not imply that every broader Slice B defect originated in Round 25.

## Non-Bug Performance & Cleanup Notes (Informational Only)

No separate performance or cleanup recommendations. The report is restricted to live-confirmed correctness failures and the verified documentation mismatch.