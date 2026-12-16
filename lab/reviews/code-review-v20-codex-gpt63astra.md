## Summary

**Round 20 found 31 confirmed issues across the shared diff and Slice B.** The most consequential regressions involve low-rank transmission after recovery, incorrect ForwardDiff derivatives, and incorrect path likelihoods.

| Severity | Shared diff | Additional Slice B | Total |
|---|---:|---:|---:|
| Critical | 0 | 0 | 0 |
| High | 4 | 1 | 5 |
| Medium | 9 | 9 | 18 |
| Low | 1 | 4 | 5 |
| Doc | 2 | 1 | 3 |
| **Total** | **16** | **15** | **31** |

The shared-diff counts include X20-M9 and X20-M10, documented under Slice B because they occur in owned files. Findings are counted once.

**Verification environment**

- HEAD `ac4bfd8e140c755d9d38ca1f2ef76dbe911b1591`
- Julia 1.13.4
- ForwardDiff 1.5.0
- Reviewed `git show ac4bfd8 -- src ext` across all 25 changed files.
- Used live Julia reproducers, including solver comparisons and analytical reference values. No source modifications or dependency changes. I did not run the entire package test suite.

### Slice B coverage

| File | Confirmed findings |
|---|---|
| `src/adapter.jl` | X20-L5 |
| `src/classify.jl` | X20-M12 |
| `src/contact.jl` | X20-D3 |
| `src/dsl.jl` | X20-M9 |
| `src/interventions.jl` | X20-M16, X20-L2 |
| `src/metadata.jl` | **None** |
| `src/problem.jl` | X20-L5 |
| `src/solvers/discrete.jl` | X20-M12–M15 |
| `src/solvers/final_size.jl` | X20-M10–M12, X20-L3 |
| `src/solvers/hybrid.jl` | X20-H5, X20-M8, X20-M12, X20-M15, X20-M18 |
| `src/solvers/individual.jl` | X20-M12, X20-L4 |
| `src/solvers/network.jl` | X20-M12 |
| `src/solvers/order_stat.jl` | X20-M12 |
| `src/solvers/rtc.jl` | X20-L4 |
| `src/stratify.jl` | X20-M17 |

**Clean files:** `src/metadata.jl`. The only finding in `src/contact.jl` concerns documentation.

### Common reproducer setup

The following definitions are shared by the reproducers below. All use the package's default deterministic noise tape unless explicitly overridden.

```julia
using Sellke, Catalyst, Distributions, SciMLBase, Random

const K = Sellke
const F = Base.require(Base.PkgId(
    Base.UUID("f6369f11-7733-5829-9624-2563aa707210"),
    "ForwardDiff"))

rn = @reaction_network begin
    β/N, S + I --> 2I
    γ, I --> R
end
p = SellkeProblem(rn, [:S=>10, :I=>1, :R=>0],
    (0.,10.), [:β=>1., :N=>11., :γ=>1.])

rc = @reaction_network begin
    b, S + I --> R + I
    g, I --> R
end
pc = SellkeProblem(rc, [:S=>2, :I=>1, :R=>0],
    (0.,0.), [:b=>1e308, :g=>1.])

rn2 = @reaction_network begin
    a, S + I --> 2I
    b, S + I --> R + I
    g, I --> R
end
p2 = SellkeProblem(rn2, [:S=>1, :I=>1, :R=>0],
    (0.,1.), [:a=>1., :b=>2., :g=>.1])

net = complete_network(2; weight=1.)
q = remake(p2; p=[:b=>0.])
tiny = remake(pc; p=[:b=>1e-20, :g=>0.],
              tspan=(0.,1e16))
```

## Shared Diff Audit (HEAD ac4bfd8)

### High

#### X20-H1 — Low-rank recoveries subtract infectivity in the wrong coordinate system

**Sites:** `src/lowrank_epn.jl:192,211,253,267,373,391,422,454`.

Round 19 introduced balanced factors. The ordinary recovery and simultaneous-recovery paths still subtract `lr.W_inf`, while infection adds the balanced `W_inf`.

```julia
for (mode, w) in ((:single_threshold, .098),
                  (:channel_exact, .087))
    lr = LowRankContact(
        [0.; 2.0^100; w*2.0^100;;],
        [2.0^-100; 0.; 0.;;])
    s = simulate_lowrank(lr, [1], Dirac(10.),
                         (0.,25.); mode)
    @show s.infection_times s.final_size
end
```

| Mode | Observed third infection | Expected |
|---|---:|---|
| `:single_threshold` | 10.407058558070412 | Never |
| `:channel_exact` | 12.746452526108547 | Never |

Both return `final_size == 2`. Expected `1`. The only infectious contributor recovers at time 10. The other two individuals have exactly zero infectivity.

The simultaneous-recovery sibling is independently reproducible.

```julia
lr = LowRankContact([0.; 2.0^100;;],
                    [2.0^-100; 0.;;])
d = 0.41710361678126595
s = simulate_lowrank(lr, [1], Dirac(d), (0.,20.);
                     mode=:single_threshold)
@show s.H .* 2.0^100
```

Observed `[0.8342072335625319]`. Expected `[0.41710361678126595]`.

**Fix:** Replace `lr.W_inf[j,r]` with `W_inf[j,r]` at both recovery sites, matching the already-correct founder recovery at line 267.

#### X20-H2 — `_log1p_ratio_safe` destroys ForwardDiff derivatives at zero pressure

**Sites:** `src/laplace.jl:296–305`, especially `:299`. Affected callers at `:308,334,356,397,407,421,446,480,490,509–510,537,584,605,626,651,709,717`.

```julia
for m in (GammaFrailty(2.),
          TweedieFrailty(.5,2.),
          DegreePGF(NegativeBinomial(2.,.5)),
          BivariateTraitLaplace(sus_shape=2.))
    @show F.derivative(h -> survival_laplace(m,h), 0.)
    @show survival_laplace_deriv(m,0.)
    @show F.derivative(h -> survival_laplace_deriv(m,h), 0.)
    @show K._survival_laplace_d2(m,0.)
end
```

| Model | Observed first derivative | Expected | Observed second derivative | Expected |
|---|---:|---:|---:|---:|
| Gamma | 0 | −1 | 0 | 1.5 |
| Tweedie | 0 | −0.5 | 0 | 0.75 |
| Negative-binomial PGF | 0 | −2 | 4 | 8 |
| Bivariate | 0 | −1 | 0 | 1.5 |

The primal-zero shortcut returns `zero(T)` even when the numerator has a nonzero tangent. Zero accumulated pressure is a routine initial condition.

**Fix:** Allow the ordinary `log1p(nf / df)` path at zero. Any exceptional shortcut must preserve derivatives.

#### X20-H3 — Strict right-censoring incorrectly snaps observations onto future dwell atoms

**Sites:** `src/diagnostics.jl:657–710,1110–1124,1128–1135,1152–1161,1181,1210,1219,1231,1241`. Censoring callers at `:1775,1784,1790,1794,1801,1805,1814,1816,2140–2143`.

```julia
ra = @sellke_network begin
    ~ Binomial(1,1.), I --> R
end
pa = SellkeProblem(ra, [1,0], (0.,prevfloat(1.)), [])

for a in (SellkeIndividual(), SellkeHybrid())
    s = solve(pa,a; save_events=true)
    @show s.u loglikelihood_sellke_path(s)
end
```

Both solvers return `[[1,0],[1,0]]` and a path log-likelihood of `-Inf`.

Expected log-likelihood is `0.0`. The dwell is deterministically one unit and the trajectory ends strictly before its expiration.

The same boundary defect occurs in direct survival calculations.

```julia
x = prevfloat(1.)
for d in (Poisson(1.), Geometric(.5),
          NegativeBinomial(1.,.5), Binomial(1,1.),
          DiscreteNonParametric([1.,2.],[.5,.5]),
          censored(Exponential(),0.,1.),
          truncated(Exponential(),0.,1.))
    @show K._logccdf_ad(d,x) logccdf(d,x)
end
```

The discrete paths snap to `1.0`. The bounded continuous paths can return `-Inf` even though positive survival mass remains. Affine and mixture wrappers propagate the defect.

Passing `tol=0.0` currently enables a fallback tolerance of several ULPs.

**Fix:** Introduce a genuinely strict censoring calculation without support snapping. Retain event-matching tolerance separately for observed transitions and tie handling.

#### X20-H4 — New AD incomplete-beta implementation gives incorrect gradients and finite-tail probabilities

**Sites:** `src/diagnostics.jl:807–838,841–855,1227,1239`.

Three independently confirmed failures occur in the new shared kernel.

```julia
F.derivative(
    r -> K._logccdf_ad(NegativeBinomial(r,.5),0.), 1.)
```

Observed `0.0`. Expected `log(2) ≈ 0.6931471805599453`, from differentiating `log(1 - 0.5^r)`.

The `bp == 1.0` shortcut discards the shape tangent.

```julia
K._logccdf_ad(Binomial(5,F.Dual(1e-18,1.)),0.)
```

Observed `Dual(-Inf,0.0)`. Expected a finite primal near `-39.8371`, computed by `log(-expm1(5log1p(-1e-18)))`.

The `ap == 1.0` shortcut takes `log(omz)` after the complement has rounded to one.

```julia
for d in (Binomial(1000000001,F.Dual(.5,1.)),
          NegativeBinomial(500000001,F.Dual(.5,1.)))
    @show K._logccdf_ad(d,5e8)
end
```

Both return `Dual(-Inf,0.0)`. Both exact probabilities equal `0.5` by symmetry, so the expected primal is `-log(2)`.

The continued fraction silently accepts its result after 400 iterations.

**Fix:** Preserve differentiated shape parameters, evaluate small complements using `log1p`, and detect continued-fraction nonconvergence with a numerically stable fallback.

### Medium

#### X20-M1 — Poisson AD tail series silently truncates near a large mean

**Sites:** `src/diagnostics.jl:1191–1206`.

```julia
K._logccdf_ad(Poisson(F.Dual(1e12,1.)),1e12)
logccdf(Poisson(1e12),1e12)

K._logccdf_ad(Poisson(F.Dual(1.,1.)),1e40)
```

Observed:

- AD primal `-2.5349464316388435`.
- Ordinary reference `-0.6931477124654765`.
- The second AD call throws `InexactError: Int64(1.2e21)`.

The series budget is capped below the required convergence length. The integer conversion also happens before the cap.

**Fix:** Clamp in floating point before integer conversion and use a large-shape transition-region approximation or fallback when convergence fails.

#### X20-M2 — Supplying an ODE callback disables accepted-state flow validation

**Sites:** `src/convert.jl:1847–1866,1893–1898,1908–1916`.

```julia
rf = @sellke_network begin
    @flow V(t) = 1.0 => -1.0
    β * V, S --> I
    γ, I --> R
end
pf = SellkeProblem(rf,[10,0,0],(0.,2.),[:β=>.5,:γ=>.2])
cb = DiscreteCallback((u,t,i)->true, i->nothing)

for op in (ODEProblem(pf), ODEProblem(pf; callback=cb))
    try
        @show op.kwargs[:callback].affect!(
            (u=[10.,0.,0.,-1.], t=2.))
    catch e
        @show e
    end
end
```

The first accepted-state callback throws `DomainError` for multiplier `-0.5`. The second returns `nothing`.

The new validation callback is installed only when `kwargs` lacks `:callback`. The RHS still clamps negative declarative multipliers.

**Fix:** Compose the internal validator with the supplied callback using `CallbackSet`, preserving both behaviors.

#### X20-M3 — Large finite frailty shapes overflow derivative and effective-hazard formulas

**Sites:** `src/laplace.jl:487–490,506–510,582–584,626–630,688,727`.

```julia
for m in (GammaFrailty(1e200),
          TweedieFrailty(.5,1e200),
          BivariateTraitLaplace(sus_shape=1e200))
    @show K._survival_laplace_d2(m,0.)
end

infectivity_laplace_deriv(
    BivariateTraitLaplace(sus_shape=1e200),0.)

effective_hazard(GammaFrailty(1e308; mean_a=2.),0.)
effective_hazard(
    TweedieFrailty(.5,1e308; mean_active=2.),0.)
```

| Calculation | Observed | Expected |
|---|---:|---:|
| Gamma second derivative | NaN | ≈1 |
| Tweedie second derivative | NaN | ≈0.5 |
| Bivariate second derivative | NaN | ≈1 |
| Bivariate infectivity derivative | NaN | ≈−1 |
| Gamma effective hazard | Inf | 2 |
| Tweedie effective hazard | Inf | 1 |

**Fix:** Evaluate dimensionless ratios before multiplying. Avoid forming `k*(k+1)` and `mean*k` independently when subsequent divisions cancel their scale.

#### X20-M4 — Low-rank balancing erases nonzero factor entries

**Sites:** `src/lowrank_epn.jl:137–141,157–158,192,211,232,253,267,325,373`; `src/experimental.jl:61,71,86,96`.

```julia
ws = [0.; 1e-5; 0.;;]
wi = [1e-200; 0.; 1e300;;]

@show K._balance_lowrank_factors(ws,wi)

for mode in (:channel_exact,:single_threshold)
    @show simulate_lowrank(
        LowRankContact(ws,wi), [1], Dirac(1e207),
        (0.,1e207); mode).final_size
end

E = K.Experimental
E.lowrank_final_size(
    E.LowRankMixing(ws,wi), [1], Dirac(1e207)).final_size
```

All three final sizes are `0`. Expected `1` for the default tape, with integrated pressure `1e-5 * 1e-200 * 1e207 = 100`.

Balancing selects shift `506` and changes the founder's infectivity from `1e-200` to exactly zero.

**Fix:** Constrain each column shift using the smallest and largest nonzero entries of both factor matrices. Fall back to safer accumulation when a lossless shift is unavailable.

#### X20-M5 — Euler–Lotka exponential initialization overflows for large finite scales

**Sites:** `src/distributions.jl:2876–2880,2993–2994`.

```julia
d = Exponential(1e308)
K._integrate_exp_surv(d,2.)
K._sample_euler_lotka_single(
    SellkeNoise(1),d,2.,UInt64(1),1)
```

Observed `0.0` for both calls. Expected approximately `0.5` and `0.6582834797976316`, respectively.

Round 19 handles infinite scales, while the finite-scale branch still overflows `1 + r*scale`.

**Fix:** Use `inv(r + inv(scale))` in the large-scale regime and multiply the exponential draw by the resulting finite scale.

#### X20-M6 — Overflow fallback for negative-binomial reporting returns NaN

**Sites:** `src/observations.jl:545–556,791–799`.

```julia
observation_loglikelihood(
    NegativeBinomialReporting(2.,1e308),
    [1e308], [0])
```

Observed `NaN`. Expected `-1e308 * log(3.) ≈ -1.0986122886681098e308`.

The new log-mean fallback computes `loggamma(ϕ+y) - loggamma(ϕ)` as `Inf-Inf`, even at `y=0`. The ordinary mean path already special-cases this situation.

**Fix:** Port the zero-count and stable gamma-ratio branches from `_logpmf_negbin_mean_disp` to `_logpmf_negbin_logmean`.

#### X20-M7 — Precomputing `β*dt` and derivative products introduces recoverable overflow

**Sites:** `src/discrete_methods.jl:108–112,279–285,368–378,411,430–431,770–779,841–854`.

```julia
r = discrete_fluctuation_covariance(
    .5,1e-308,1e308,0.,1; dt=2.)
@show r.H[end] r.s[end]

r0 = discrete_fluctuation_covariance(
    .5,0.,1e308,0.,1; dt=2.)
@show r0.cov[end]

discrete_weak_derivative_gradient(
    4,4,2e-308,0.,1; dt=1e308,n_replicates=1)
```

Observed:

- `H[end] == Inf`, `s[end] == 0.0`. Expected approximately `2` and `0.06766764161830635`.
- An initially extinct population produces NaNs in the covariance. Expected a zero matrix.
- The weak derivative is `Inf`. Expected approximately `7.357588823428847e307`, since the analytical derivative is `2e308/e`.

**Fix:** Scale complete products before rounding intermediates. In the covariance path, handle extinction without constructing an infinite Jacobian multiplied by zero covariance.

**Additional shared-diff findings:** X20-M9 and X20-M10 below cover the changed branch-surrogate and prior-interval implementations.

### Low

#### X20-L1 — Lognormal parameter conversion still overflows or underflows for valid inputs

**Sites:** `src/distributions.jl:312–322,336`.

```julia
lognormal_mean_cv(1.,1f25)
lognormal_mean_cv(1.,1e-200)
lognormal_mean_sd(1e-300,1e300)
```

| Input | Observed | Expected |
|---|---|---|
| Float32 CV `1f25` | `LogNormal(-Inf, Inf)` | Finite parameters |
| CV `1e-200` | `LogNormal(0., 0.)` | Log-scale SD ≈ `1e-200` |
| Mean `1e-300`, SD `1e300` | `DomainError` | Finite lognormal parameters |

The overflow threshold is specific to Float64. Squaring very small CVs and directly dividing extreme SD/mean pairs remain unsafe.

**Fix:** Compute from log-ratios using stable softplus-style arithmetic, with a small-CV asymptotic branch.

### Doc

#### X20-D1 — `survival_laplace` docstring attached to a private helper

**Sites:** `src/laplace.jl:291–307`.

```julia
Base.Docs.doc(Base.Docs.Binding(K,:survival_laplace))
Base.Docs.doc(Base.Docs.Binding(K,:_log1p_ratio_safe))
```

The public binding reports no documentation. The private helper owns the public survival-function docstring.

**Fix:** Move the docstring immediately before the first `survival_laplace` definition.

#### X20-D2 — JumpProcesses error recommends an unsupported transmission-tree solver

**Sites:** `ext/SellkeJumpProcessesExt.jl:260`; contradictory contract at `src/problem.jl:782–783`.

```julia
J = Base.require(Base.PkgId(
    Base.UUID("ccbc3e58-028d-4f4c-8cd5-9ae44345cda5"),
    "JumpProcesses"))

for a in (J.Direct(),SellkeOrderStat())
    try
        solve(p,a; save_transmission_tree=true)
    catch e
        @show e
    end
end
```

The JumpProcesses exception recommends `SellkeOrderStat()` for the requested operation. Following that instruction produces a second exception rejecting transmission trees.

**Fix:** Give separate supported solver lists for event recording and transmission trees.

## Slice B Correctness Findings

### Critical

**None.**

### High

#### X20-H5 — CHV inversion silently discards genuine events at small positive rates

**Sites:** `src/solvers/hybrid.jl:1700,1843,2111,2189–2196`.

```julia
s = solve(remake(tiny; tspan=(0.,1e19)),
    SellkeHybrid(CHVInversion(phantom_rate=1e-21));
    save_events=true)

@show s.events.times s.hybrid_metadata

@show K.draw_uniform(tiny.noise,K.LANE_NULL,1,0,1)
@show K.draw_exp(tiny.noise,K.LANE_CHANNEL,
                 900001,0,1) / 2.1e-20
```

Observed no real events and one null event.

The random tape gives the following analytical result.

- True combined rate `2.1e-20`.
- First event time `8.735948542997012e18`, inside the horizon.
- Selection uniform `0.9238475363656321`.
- Real-event probability `20/21 ≈ 0.952381`.

A real transition must occur.

CHV sets its integration floor to zero when the phantom rate is positive. Its event-selection calculation independently applies `max(λ_tot,1e-14)`, reducing the real-event selection probability by orders of magnitude.

**Fix:** Use the same effective total rate for time transformation and event selection. With a positive phantom rate, select using the actual total.

### Medium

#### X20-M8 — Hybrid root localization uses an absolute time floor that exceeds the whole interval

**Sites:** `src/solvers/hybrid.jl:413,421,462–469,2820–2842`.

```julia
pt = remake(pc; p=[:b=>1e20], tspan=(0.,1e-18))

for a in (SellkeIndividual(), SellkeOrderStat(),
          SellkeHybrid(CalendarTimeInversion(
              abstol=1e-30,reltol=1e-12)),
          SellkeHybrid(QuadratureInversion(
              abstol=1e-30,reltol=1e-12)))
    @show solve(pt,a; save_events=true).events.times
end
```

| Solver | First event | Second event |
|---|---:|---:|
| Individual | 1.4780692257117215e−20 | 2.6246728976125473e−20 |
| OrderStat | 1.4780692257117215e−20 | 2.6246728976125473e−20 |
| CalendarTime | 1.4780521392822268e−20 | 2.6246667773421e−20 |
| Quadrature | 5e−19 | 7.500000000000001e−19 |

The quadrature search terminates before refining its initial bracket. CalendarTime also violates explicitly tightened tolerances on this constant-hazard problem.

**Fix:** Use ULPs of the actual time coordinates and bracket width. Avoid an unconditional `1e-14` or `eps(1.0)` floor for subunit time problems.

#### X20-M9 — Round 19 branch-surrogate scaling loses finite rates

**Shared diff. Sites:** `src/dsl.jl:1313–1320`.

```julia
br = @sellke_network begin
    @branch I begin
        w1, ~ Exponential(m1), I --> R1
        w2, ~ Exponential(m2), I --> R2
    end
end

for w in (0.,1e-310)
    f = compile_propensities(adapt_reaction_system(br),
        [:w1=>1., :w2=>w, :m1=>1e-100, :m2=>1e250])
    @show f([1.,0.,0.],0.)
end
```

| Second weight | Observed | Expected |
|---|---|---|
| `0` | `[0,0]` | `[1e100,0]` |
| `1e-310` | `[Inf,1e-250]` | approximately `[1e60,1e-250]` |

Independent normalization by the largest weight and largest mean allows both scaled denominator terms to underflow. The nested division can also overflow before the last division rescales it.

**Fix:** Scale the weighted products jointly using their exponents, then evaluate each complete quotient without overflowing an intermediate. Preserve derivatives at zero branch weights.

#### X20-M10 — Prior interval correction stops after eight lattice points and returns excluded samples

**Shared diff. Sites:** `src/solvers/final_size.jl:1416–1447,1449–1473,1475–1506`.

```julia
d = LocationScale(1.,1e-18,Binomial(300,.5))
K._prior_interval_mass_and_sample(d,1.,nextfloat(1.),.5)
cdf(Binomial(300,.5),111)
```

Observed `(0.9999999999999811, 1.0000000000000002)`.

The sample equals the excluded upper endpoint. Evaluating the forward Float64 mapping shows that only lattice points through 111 map into the interval. Their probability is `3.923098202766423e-6`.

The negative-scale sibling also fails.

```julia
d = LocationScale(1.,-1e-20,Binomial(100,.5);
                  check_args=false)
K._prior_interval_mass_and_sample(d,1.,2.,.5)
```

Observed mass `7.888609052210066e-31`. Expected `1.0`, since every support point rounds to `1.0`.

**Fix:** Find the boundary of the monotone forward mapping using bracketing and binary search. Verify that every positive-mass returned sample satisfies `lo <= sample < hi`.

#### X20-M11 — Final-size pressure overflows before compensating transmission coefficients are applied

**Sites:** `src/solvers/final_size.jl:197–205,209–215`.

```julia
rp = @sellke_network begin
    @species I(t) [infectivity=Dirac(1e159)]
    β, S + I --> 2I
    ~ Dirac(1e150), I --> R
end

pp = SellkeProblem(rp,[:S=>1,:I=>1,:R=>0],
    (0.,2e150),[:β=>1e-310])

@show final_size(pp)
@show solve(pp,SellkeIndividual())[:S]
```

Observed final-size pressure `Inf` and one secondary infection. Individual retains its susceptible throughout.

Expected pressure is approximately `0.1`, below the founder's next susceptible threshold of approximately `2.95613845`.

The intermediate `ι*τ` overflows. A reciprocal probe with infectivity `1e-200`, duration `1e-150`, and coefficient `1e100` produces zero pressure instead of `1e-250`.

**Fix:** Evaluate the complete scaled pressure product independently of the effective-severity statistic. Apply the same safeguard to shedding.

#### X20-M12 — Finite hazard sums and products overflow across the classification and simulation pipeline

**Affected sibling sites**

| File | Lines |
|---|---|
| `src/classify.jl` | 1211, 1222, 1230 |
| `src/solvers/individual.jl` | 1398, 1426, 1452, 1594–1596 |
| `src/solvers/order_stat.jl` | 127, 151, 242 |
| `src/solvers/discrete.jl` | 439–441, 467–470, 1322–1324, 1468–1470, 2360–2361, 2488, 3489–3492 |
| `src/solvers/network.jl` | 107, 254–265, 321–322, 449–452, 483, 923–926 |
| `src/solvers/final_size.jl` | 135, 205, 529, 541 |
| `src/solvers/hybrid.jl` | 1383, 1400, 1567, 1817, 1830, 2283 |

```julia
pb = remake(p2; p=[:a=>1e308,:b=>1e308],
            tspan=(0.,0.))
@show pb.report.level1

for a in (SellkeIndividual(),SellkeOrderStat(),
          SellkeNetwork(net),SellkeDiscrete(),
          SellkeDiscrete(1e-310;contact=net),
          SellkeHybrid(),SellkeRTC())
    s = solve(remake(pb;tspan=(0.,1e-310)),a)
    @show s.u s.retcode
end
```

Classification produces `B = [Inf]` and `P = [0 0 0]`. The two equally weighted destinations require probabilities `0.5` each.

The integrated pressure over the requested horizon is approximately `0.02`, below both the well-mixed and network thresholds.

| Solver | Observed result |
|---|---|
| Individual | Spurious infection, Success |
| OrderStat | Spurious infection, Success |
| Network | Spurious transition, Success |
| Discrete well-mixed | Spurious infection, Success |
| Discrete graph | Spurious transition, Success |
| Hybrid CalendarTime | Failure |
| Hybrid CHV | Failure |
| Hybrid Quadrature | NaN-integrand exception |
| RTC | Correct unchanged state, Success |

Individual, OrderStat and Network also fire at the original **zero-length horizon**.

There is an independent OrderStat product failure.

```julia
solve(pc,SellkeOrderStat()).u
```

Observed `[[2,1,0],[1,1,1]]` at time zero, caused by `2 * 1e308` overflowing in the group rate. Expected unchanged state.

The normalized contact siblings fail in the opposite direction.

```julia
hh = Households([2]; β_local=100.,freq_dep_local=false)
ml = MultiLayer(2,[(groups=[[1,2]],β=100.,
                    freq_dep=false)])

for c in (hh,ml), a in (SellkeNetwork(c),
                         SellkeDiscrete(contact=c)),
    k in (1.,1e308)
    z = remake(pb;tspan=(0.,1.),
               p=[:a=>k,:b=>k,:g=>1e-5])
    @show solve(z,a)[:S][end]
end
```

Every tested normalized contact path yields final `S=0` for `k=1` and `S=1` for `k=1e308`. The relative coefficients are identical. Normalization encounters `Inf/Inf`.

Finally:

```julia
final_size(remake(pb;p=[:g=>1e308]))
```

This produces infinite pressure and one secondary infection, although the recorded infectious duration is approximately `6.534e-313`, giving true pressure approximately `1.307e-4`.

**Fix:** Use maximum-scaled coefficient sums for probabilities, normalized contact weights, and categorical selection. Preserve factored rates when computing waiting times and integrated pressures. Reject genuinely unrepresentable aggregates before publishing a valid classification or a successful corrupted trajectory.

#### X20-M13 — Graph probability validation short-circuits after a certain transmission

**Sites:** `src/solvers/discrete.jl:41–43,2476–2485,2498–2512`. Graph and spatial dispatch at `:4320–4333`.

```julia
solve(p2,SellkeDiscrete(
    hazard_mode=:probability,contact=net);
    save_events=true).events.reaction_ids
```

Observed `[2,3]`. Reaction 2 has per-contact probability `2.0`.

The well-mixed equivalent throws the documented `DomainError`. Swapping the graph reaction coefficients also throws.

A preceding probability of exactly one causes the validation loop to return early. The subsequent candidate-selection loop treats probabilities greater than one as certain candidates.

**Fix:** Validate every candidate before returning an infinite combined hazard. Only admit `p == 1.0` into the certain-candidate set after validation.

#### X20-M14 — Discrete `saveat` exposes transitions before they happen

**Sites:** `src/solvers/discrete.jl:1100–1102,1271,1776,2273,2842,3408,3882,4263`; aggregate sibling `src/convert.jl:2494–2495,2562–2571`.

```julia
ml1 = MultiLayer(2,[(groups=[[1,2]],β=1.,
                     freq_dep=false)])

for c in (WellMixed(),net,Households([2];β_local=2.),ml1)
    a = SellkeDiscrete(hazard_mode=:probability,contact=c)
    @show solve(q,a;saveat=[prevfloat(1.),1.])[:S]
    @show solve(q,a)(prevfloat(1.))
end

solve(q,SellkeChainBinomial(hazard_mode=:probability);
      saveat=[prevfloat(1.),1.]).u
```

All four individual-level discrete implementations save susceptible counts `[0,0]`. The corresponding unsampled solution evaluates to `[1,1,0]` immediately before the step.

ChainBinomial similarly saves the post-transition state at both requested times.

Expected susceptible counts are `[1,0]`.

The discrepancy also reproduces at a large absolute time origin of `1e14`, with a save point `0.875` into a one-unit step. This is a materially different time, beyond an adjacent-float ambiguity.

**Fix:** Compare user-specified observation times strictly against the transition timestamp. Restrict grid-rounding tolerance to constructing the step grid itself.

#### X20-M15 — `maxevents` can be exceeded while returning Success

**Sites:** `src/solvers/discrete.jl:1364,1510,1580,1672,1789,2280,3030,3082,3415,3993,4095,4269`; `src/solvers/hybrid.jl:3254,3270`.

```julia
for c in (WellMixed(),net,Households([2];β_local=2.),ml1)
    a = SellkeDiscrete(hazard_mode=:probability,contact=c)
    for n in (0,1)
        s = solve(q,a;maxevents=n)
        @show n s.n_events s.retcode
    end
end

solve(q,SellkeHybrid();maxevents=0).n_events
```

Every tested discrete contact variant returns `n_events == 2` and `Success` for both limits.

Hybrid executes one event with `maxevents=0`.

Individual, OrderStat, Network and RTC all execute zero events under the same zero limit.

The discrete terminal-step checks are conditional on remaining simulation time. Hybrid checks its limit after committing the event.

**Fix:** Check the budget before each event mutation, including the first event and terminal-step batches. Return the appropriate incomplete-simulation status when the limit prevents completion.

#### X20-M16 — Signed-zero intervention times duplicate state pulses

**Sites:** `src/interventions.jl:22–36,432,445–449,530,545,570`.

```julia
iv = InterventionProgram([
    pulse_pop(:S,1;at=0.),
    pulse_pop(:S,1;at=-0.)])

v = compile_interventions(iv,Dict(:β=>1.))
@show length.(getproperty.(v,:state_pulses))

for a in (SellkeHybrid(),SellkeDiscrete())
    @show solve(remake(p;interventions=iv,
                      tspan=(0.,0.)),a)[:S]
end
```

Observed pulse counts `[2,2]` and initial susceptible population `[14]` in both solvers. Expected two pulses in total and `[12]`.

`unique!` distinguishes the two signed zeros using `isequal`, while pulse selection matches both using `==`.

**Fix:** Canonicalize zero-valued support times at construction or use a consistent equality relation throughout compilation.

#### X20-M17 — Stratification leaves dependent observables referencing deleted symbols

**Sites:** `src/stratify.jl:568–576`.

```julia
ro = @sellke_network begin
    @observables begin
        Foo ~ β * I
        Bar ~ Foo + I
    end
    β, I --> R
end

rs = stratify(ro,:age=>[:a,:b];split_params=[:β])
s = solve(SellkeProblem(rs,[1,1,0,0],(0.,1.),
                         [:β_a=>1.,:β_b=>1.]))
s[:Bar]
```

Observed a warning dropping `Foo`, followed by `UndefVarError: Foo not defined in Symbolics` when evaluating the retained `Bar`.

The split-parameter dependency check examines only direct RHS variables.

**Fix:** Compute the transitive closure of dropped observable dependencies, or expand observable definitions before checking split parameters.

#### X20-M18 — Zero thinning bounds silently accept small positive hazards

**Sites:** `src/solvers/hybrid.jl:2410–2419,2448–2458,2460–2466`.

```julia
s = solve(remake(tiny;tspan=(0.,1e21)),
    SellkeHybrid(ThinningInversion(
        (xc,xd,t,u)->0.)))
@show s.retcode s.u
```

Observed `Success` with no transmission. The true aggregate rate is `2e-20` throughout the initial state, and the accumulated susceptible pressure reaches `10`.

Expected a bound-violation `DomainError`. A supplied bound of zero cannot dominate any strictly positive rate.

All three zero-bound checks use an absolute `1e-12` threshold.

**Fix:** Reject every positive evaluated hazard when the declared bound is exactly zero. Keep relative rounding tolerances for positive bounds.

### Low

#### X20-L2 — Composed intervention scales underflow before multiplication by the base parameter

**Sites:** `src/interventions.jl:482–491`.

```julia
iv = InterventionProgram([
    scale_param(:β,1e-200;during=(1,2)),
    scale_param(:β,1e-200;during=(1,2))])

compile_interventions(iv,Dict(:β=>1e300))
```

Observed first update `:β => 0.0`. Expected `:β => 1e-100`.

The independent `scale_prod` underflows before the base value is incorporated.

**Fix:** Accumulate the base and factors together using exponent-scaled multiplication. Preserve the existing scale-before-add composition semantics.

#### X20-L3 — Rao–Blackwell posterior ESS underflows for equal nonzero weights

**Sites:** `src/solvers/final_size.jl:1683–1687`.

```julia
r = rao_blackwell_posterior(
    rn,p.u0,p.p,10,
    DiscreteNonParametric([0.,1e10],[1.,1e-200]),2)

@show r
```

Observed weights `[1e-200,1e-200]` and ESS `0.0`. Expected ESS `2.0`.

Both squared weights underflow to zero.

**Fix:** Divide weights by their largest positive value before calculating ESS. Use scaled variance calculations for the evidence uncertainty as well.

#### X20-L4 — Population-consistency warning throws for large finite `N`

**Sites:** `src/solvers/individual.jl:1969`; `src/solvers/rtc.jl:409`.

```julia
pn = remake(p;p=[:N=>1e30])
for a in (SellkeIndividual(),SellkeOrderStat(),
          SellkeHybrid(),SellkeRTC(),SellkeDiscrete())
    try
        @show solve(pn,a).n_events
    catch e
        @show e
    end
end
```

Individual and RTC throw `InexactError: Int64(1.0e30)`. OrderStat, Hybrid and Discrete all complete with one event.

The diagnostic calls `round(Int,N_val)` despite `N_val` being a valid finite model parameter.

**Fix:** Compare the rounded floating-point value directly against the integer population total without converting `N_val` to `Int`.

#### X20-L5 — Dictionary key-type assumptions break valid mappings and bypass validation

**Sites:** `src/adapter.jl:459–475,527–538,611–615`; `src/problem.jl:85–95,107–119`.

```julia
ad = p.report.structural.adapted
m = Dict{Any,Float64}(:β=>2.,:γ=>1.,:N=>11.)
u = Dict{Any,Float64}(:S=>10.,:I=>1.,:R=>0.)

for f in (() -> remake(p;p=m),
          () -> remake(p;u0=u),
          () -> K.resolve_u0(ad,u),
          () -> compile_propensities(ad,m))
    try
        f()
    catch e
        @show e
    end
end
```

Observed unknown-parameter and unknown-species errors, followed by `KeyError` in the propensity compiler. Equivalent `Dict{Symbol,Float64}` parameter mappings succeed.

The fast path also accepts invalid values.

```julia
bad = copy(p.report.param_values)
bad[ad.parameters[1]] = NaN
compile_propensities(ad,bad)(p.u0,0.)
```

Observed `[NaN,1.0]`. The normal parameter resolver rejects the nonfinite value.

**Fix:** Normalize mappings using actual key contents before symbol resolution. Reserve the unchecked parameter-binding path for an internal representation whose validation has already been established.

### Doc

#### X20-D3 — Contact constructor documentation advertises nonexistent signatures

**Sites:** `src/contact.jl:12–13,184–187,230`.

```julia
applicable(Households,[2],0.,1.)
applicable(MultiLayer,[])
```

Both return `false`.

The public contact documentation advertises positional `Households(sizes, β_global, β_local)` and one-argument `MultiLayer(layers)` constructors.

**Fix:** Document the existing signatures.

```julia
Households(sizes; β_global=0., β_local=1.)
MultiLayer(N, layers; β_global=0.)
```

## Non-Bug Performance Observations

- **Unused likelihood grouping cache** — `src/diagnostics.jl:1900–1935,1965,1975`. The likelihood setup still constructs, populates, caches and retrieves `grouped_map_c`, although the updated likelihood implementation uses direct reaction IDs. Removing the unused map would eliminate unnecessary grouping allocations and retained cache storage. I did not benchmark the savings.

**Convergence assessment:** Round 20 has not reached correctness convergence. X20-H1 and X20-H2 are particularly strong regression-test candidates because their causes are localized and their expected results are analytically unambiguous. The remaining findings include both ordinary API failures and extreme-but-finite numerical cases, which I would retain as separate regression-test categories.