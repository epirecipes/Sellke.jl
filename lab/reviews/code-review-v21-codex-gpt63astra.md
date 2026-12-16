# Sellke.jl — Round 21 correctness audit

**HEAD:** `bb21fd7c938aca8542c8045e4d516c9c51700426`  
**Environment:** Julia 1.13.4, ForwardDiff 1.5.0, Symbolics 7.52.0, JumpProcesses 10.2.0.

I audited the Round 20 diff across all 27 modified source and extension files and reviewed all 16 Slice A files. I ran targeted Julia reproductions and the previous round’s regression tests. **All 123 Round 20 regression assertions passed.** The probes below expose additional cases outside that coverage.

| Severity | Findings |
|---|---:|
| Critical | 0 |
| High | 7 |
| Medium | 13 |
| Low | 4 |
| Doc | 2 |
| **Total** | **26** |

**Recommendation:** Another corrective round is warranted. The most consequential failures involve incorrect posterior interval masses, incorrect competing-exit routing, and silently incorrect epidemic trajectories.

### Verification notes

- The installed ForwardDiff 1.5.0 actually returns `false` for both `Dual(0.,1.) == 0.0` and `iszero(Dual(0.,1.))`. Its ordering is lexicographical. I verified that the repository's `_R20Dual` test double returns `true` for both equality checks, as specified in the assignment.
- PDMP integration was verified against the compatible benchmark environment with PiecewiseDeterministicMarkovProcesses 0.0.12 and JumpProcesses 9.33.1.
- Phylodynamics and ReproductiveNumbers were unavailable locally. I exercised their extension-side forwarding and validation using in-memory stand-ins. Full integration with those two dependencies remains unverified.
- No repository files were modified. The existing untracked files were left untouched.

## Common reproducer setup

The following definitions are shared by the reproductions. Optional dependencies can be loaded from the existing manifest without changing `Project.toml`.

```julia
using Sellke, Catalyst, Distributions, SciMLBase
using Random, Symbolics, SpecialFunctions

const K = Sellke

dep(s) = Base.require(Base.PkgId(
    Base.UUID(Base.parsed_toml("Manifest.toml")["deps"][String(s)][1]["uuid"]),
    String(s)))

const F = dep(:ForwardDiff)
const J = dep(:JumpProcesses)

rn = @reaction_network begin
    b, S + I --> 2I
    g, I --> R
end

p = SellkeProblem(rn, [:S=>2, :I=>1, :R=>0],
                  (0.,1.), [:b=>1., :g=>0.])

r2 = @reaction_network begin
    a, S + I --> 2I
    b, S + I --> R + I
    g, I --> R
end

p2 = SellkeProblem(r2, [:S=>1, :I=>1, :R=>0],
                   (0.,1e-308), [:a=>1e308, :b=>1e308, :g=>1.])
```

---

# Critical

No verified Critical findings.

# High

## X21-H1 — Impossible affine discrete prior intervals receive probability one

**Shared Diff (`bb21fd7`)**  
`src/solvers/final_size.jl:1448–1455, 1528–1532, 1587–1591, 1598–1602, 1730–1734`

```julia
d = LocationScale(0., 1e-310, Binomial(1, 0.5))
K._prior_interval_mass_and_sample(d, 1., 2., 0.5)
```

**Observed:** `(1.0, 1.0)`  
**Expected:** `(0.0, NaN)`. The entire distribution is supported on `{0, 1e-310}`.

The negative-scale sibling also fails.

```julia
d = LocationScale(3., -1e-310, Binomial(1, 0.5);
                  check_args=false)
K._prior_interval_mass_and_sample(d, 1., 2., 0.5)
```

**Observed:** `(1.0, 1.9999999999999998)`  
**Expected:** Zero mass.

**Root cause:** Overflow of the inverse affine bounds produces infinities. The new lattice search treats nonfinite lower bounds as the minimum support regardless of sign. The final clamp then manufactures a sample inside an impossible interval.

**Fix:** Distinguish positive and negative infinite inverse bounds according to transform orientation. Test transformed support endpoints before searching. Reject empty intersections before sample clamping.

This directly affects Rao–Blackwell posterior weights.

## X21-H2 — Volterra snapping routes future atoms into the preceding interval

**Shared Diff (`bb21fd7`)**  
`src/volterra_limits.jl:155–172, 193–197, 314–341, 349–362`

```julia
rv = @sellke_network begin
    ~ Dirac(1.0000000000000002), I --> A
    ~ Exponential(1.), I --> B
end

pv = SellkeProblem(rv, [:I=>100, :A=>0, :B=>0],
                   (0.,2.), [])

to_volterra_flln(remake(pv; tspan=(0.,1.)); dt=1.).u[end]
```

**Observed:**

```julia
[36.787944117144235, 23.25441579348296, 39.95764008937281]
```

**Expected:** Approximately `[36.787944117144235, 0., 63.212055882855765]`. The Dirac exit occurs strictly after time 1.

Extending the horizon exposes a second failure.

```julia
to_volterra_flln(pv; dt=1.)
```

**Observed:** `Volterra competing-clock weights vanished despite positive initial-cohort exit mass (0.36787944117144233) on [1.0, 2.0].`

**Root cause:** Round 20 expands atom inclusion bounds independently of the survival samples used to calculate total exit mass. The first interval includes the future atom in its routing weights. The following interval excludes it.

**Fix:** Use one consistent boundary convention for survival, atom enumeration, continuous integration and endpoint mass. Preserve exact Dirac and explicit-support boundaries. Apply lattice reconstruction only where the distribution representation requires it.

## X21-H3 — PDMP passes its extended CHV state into user flow callbacks

**Slice A**  
`ext/SellkePDMPExt.jl:108–117, 149–154, 163–165, 174–180`

With the compatible PDMP environment loaded:

```julia
using PiecewiseDeterministicMarkovProcesses, OrdinaryDiffEqTsit5
const M = PiecewiseDeterministicMarkovProcesses

flow = ContinuousFlow(
    [1.],
    (du,u,xd,t) -> (du[1] = -only(u));
    hazard_multiplier=(u,xd,g,t) -> only(u))

pd = to_pdmp_problem(p; continuous_flow=flow, phantom_rate=1.)
M.solve(pd, CHV(Tsit5()))
```

**Observed:** `ArgumentError: Collection has multiple elements, must contain exactly 1 element`.

I also directly verified the differing callback inputs. The rate callback accepts `[1.]` and fails on `[1., 0.]`.

**Expected:** Both callbacks receive the one-dimensional continuous state declared by `ContinuousFlow`.

**Root cause:** CHV appends calendar time to its internal continuous vector. The extension forwards that entire vector to the user's RHS and multiplier. Functions using `only`, `length`, `sum`, `end`, vector arithmetic or matrix multiplication can consequently fail or calculate incorrect values.

**Fix:** Capture the original continuous dimension and pass views of the first `n_xc` elements to user callbacks, including the derivative, multiplier, upper bound and jump effect.

## X21-H4 — A valid PDMP flow is rejected because CHV evaluates beyond the requested horizon

**Shared Diff (`bb21fd7`)**  
`ext/SellkePDMPExt.jl:149–154`

```julia
rf = @sellke_network begin
    @flow V(t) = 1.0 => -2.0
    b * V, S --> I
    g, I --> R
end

pf = SellkeProblem(rf, [:S=>1,:I=>0,:R=>0],
                   (0.,0.25), [:b=>1.,:g=>1.])

Random.seed!(1)
M.solve(to_pdmp_problem(pf; phantom_rate=0.01), CHV(Tsit5()))
```

**Observed:**

```text
DomainError with -471.45796662503534:
ContinuousFlow hazard_multiplier returned invalid value
-471.45796662503534 at t=236.22898331251767 for group 1.
```

**Expected:** Successful integration to `0.25`. The continuous state is `V(t)=1-2t`, which stays between `0.5` and `1` throughout the requested interval.

**Root cause:** PDMP's CHV implementation calls `R(..., false)` at a proposed jump before testing whether its calendar time exceeds the horizon. Round 20's new `!issum` validation assumes every such evaluation is an accepted in-domain state.

**Fix:** Restrict accepted-state validation to the actual problem interval. Explicitly tolerate out-of-horizon CHV proposals while retaining validation of genuine in-domain jumps.

## X21-H5 — `maxevents=0` is silently ignored by two aggregate solver paths

**Slice A / Shared Diff (`bb21fd7`)**  
`src/problem.jl:726, 863–886`  
`src/convert.jl:2471–2484, 2573–2629`  
`ext/SellkeJumpProcessesExt.jl:265–268, 300–319`

```julia
s = solve(p, SellkeChainBinomial(hazard_mode=:probability);
          maxevents=0)
(s.u, s.retcode)
```

**Observed:** `([[2,1,0], [0,3,0]], ReturnCode.Success)`.

```julia
s = solve(p, J.Direct(); seed=5, maxevents=0)
(s.u, s.retcode)
```

**Observed:** `([[2,1,0], [1,2,0], [1,2,0]], ReturnCode.Success)`.

The native discrete solver returned `MaxIters` with the same zero budget.

**Expected:** No events. An unsupported event limit should produce an explicit error.

**Root cause:** The main solver computes `maxevents_eff` and omits it from the chain-binomial delegation. The JumpProcesses extension explicitly filters `:maxevents` without acting on it.

**Fix:** Honor the event budget where supported. Reject explicitly supplied unsupported limits in the aggregate backends, including limits inherited from problem kwargs. At minimum, handle zero before invoking the backend.

## X21-H6 — Low-rank factor balancing still loses representable infection times

**Shared Diff (`bb21fd7`)**  
`src/lowrank_epn.jl:145–153, 244–247, 322–325, 336–345`

```julia
lr = LowRankContact([0.;1e-310;;], [1e308;1e-308;;])

simulate_lowrank(lr, [1], Dirac(1e4), (0.,1e3);
                 mode=:channel_exact).infection_times
```

**Observed:** `[0.0, Inf]`.

The actual channel threshold is `2.7912820307960824`, and the infection rate is `1e-310 * 1e308 ≈ 0.01`.

**Expected:** Infection at approximately `279.128203079608`.

A separate single-threshold case fails in the opposite direction.

```julia
lr = LowRankContact([0.;2.;;], [1e308;0.;;])
simulate_lowrank(lr, [1], Dirac(1.), (0.,1e-310);
                 mode=:single_threshold).infection_times
```

**Observed:** `[0.0, 0.0]`.  
**Expected:** `[0.0, Inf]`. Integrated exposure at the horizon is only `0.02`, below the verified threshold `0.41710361678126595`.

**Root cause:** The balancing constraints can leave a column unscaled. Channel mode then overflows `q/w` before dividing by `V`. Single-threshold mode overflows `w*V` before dividing the residual threshold by the rate.

**Fix:** Use exponent-scaled ratios and sums when normalization, rate formation or pressure accumulation leaves the representable range. A single column-wide rescaling cannot cover every admissible factor combination.

## X21-H7 — New negative-binomial large-count branch calls an undefined function

**Shared Diff (`bb21fd7`)**  
`src/observations.jl:518–522, 571–576, 822`

```julia
observation_loglikelihood(
    NegativeBinomialReporting(2., 1e9), [1e308], [1025])
```

**Observed:**

```text
UndefVarError: `_stirling_corr` not defined in `Sellke`
```

```julia
isdefined(Sellke, :_stirling_corr)  # false
```

**Expected:** A finite log-likelihood. The high-precision reference is approximately `-6.891660748295759e11`.

**Root cause:** The newly added rising-factorial expansion calls `_stirling_corr` twice. The implemented helper is named `_stirling_B`.

**Fix:** Replace both calls with `_stirling_B`. Add a regression covering `y=1025`, large dispersion, and an overflowing observation mean.

---

# Medium

## X21-M1 — Infinite-horizon discrete grids disagree with finite-horizon prefixes

**Shared Diff (`bb21fd7`)**  
`src/solvers/discrete.jl:24–39, 1202–1222, 2860–2886, 3904–3931`

```julia
for h in (0.4, Inf)
    pr = remake(p; tspan=(0.,h), u0=[:S=>50], p=[:b=>0.05])
    s = solve(pr, SellkeDiscrete(0.1; hazard_mode=:probability);
              saveat=[0.2,0.3,nextfloat(0.3)], maxevents=1000)
    @show h s[:S] s.retcode
end
```

**Observed:**

```text
0.4  [47, 37, 37]  Success
Inf  [47, 47, 37]  Success
```

**Expected:** Identical prefixes under identical noise.

**Root cause:** Finite horizons use `StepRangeLen`, producing `0.3`. Infinite horizons fall back to multiplication, producing `0.30000000000000004`. The new strict save comparisons expose the mismatch.

**Fix:** Use the same compensated grid construction for finite and unbounded horizons, with an incrementally extendable range for the latter.

## X21-M2 — Probability mode fires a generation one ULP before its scheduled tick

**Shared Diff (`bb21fd7`)**  
`src/solvers/discrete.jl:1124–1127, 1221–1231, 2885–2893, 3930–3938`  
`src/convert.jl:2530–2544, 2574–2579`

```julia
t = prevfloat(1.)
a = SellkeDiscrete(hazard_mode=:probability)

solve(p, a; saveat=[t])[:S]
solve(remake(p; tspan=(0.,t)), a; saveat=[t])[:S]
```

**Observed:** `[2]` and `[0]`.

I reproduced this discrepancy with `SellkeChainBinomial`, `NetworkContact`, `Households` and `MultiLayer` as well.

**Expected:** `[2]` in both cases. Julia's `collect(0.:1.:prevfloat(1.))` contains only `0.0`.

**Root cause:** Remainder tolerances promote a strictly incomplete generation to a complete tick. The time helper then clamps that tick to the earlier horizon.

**Fix:** Determine complete generations from actual grid membership. Preserve strict ordering across distinct representable calendar times.

## X21-M3 — Chain-binomial evaluation snaps a genuine second step back to `t0`

**Shared Diff (`bb21fd7`)**  
`src/convert.jl:2078–2093`

```julia
rt = @reaction_network begin
    2 * (t - 1e15), A --> B
end

pt = SellkeProblem(rt, [:A=>5,:B=>0], (1e15,1e15+1.), [])

solve(pt, SellkeChainBinomial(dt=.5, hazard_mode=:probability);
      seed=1).u

solve(pt, SellkeDiscrete(.5; hazard_mode=:probability);
      seed=1).u
```

**Observed:**

```julia
[[5,0], [5,0], [5,0]]
[[5,0], [5,0], [0,5]]
```

**Expected:** The second result. The second generation starts at `1e15+0.5`, with transition probability one.

**Root cause:** The four-ULP initial-time snap equals the entire step size at this origin. It overwrites the correctly stored preceding timestamp.

**Fix:** Do not snap a known preceding grid time back to `t0`. Apply any reconstruction tolerance only to fallback calculations and cap it below the step separation.

## X21-M4 — Remaking a converted discrete problem leaves stale time state

**Shared Diff (`bb21fd7`)**  
`src/convert.jl:2014, 2078–2093, 2411–2425, 2515–2521`

```julia
d = DiscreteProblem(p; hazard_mode=:probability)
dr = remake(d; tspan=(-1.,0.))

v = similar(dr.u0)
dr.f(v, dr.u0, dr.p, 0.)
v

solve(dr, SellkeChainBinomial()).u[end]
```

**Observed:** The converted step function returns `[2,1,0]`; the built-in solver returns `[0,3,0]`.

**Expected:** Both return `[0,3,0]` after the complete generation.

**Root cause:** `remake` changes the problem's horizon while the parameter object retains its original `t0` and mutable `last_t`. The built-in solver reconstructs these fields; direct discrete-function consumers do not.

**Fix:** Reinitialize the time bookkeeping on remake and solver initialization, or remove problem-origin-dependent mutable state from the converted map.

## X21-M5 — Zero baseline intervention scaling produces `NaN`

**Shared Diff (`bb21fd7`)**  
`src/interventions.jl:496–504`

```julia
iv = InterventionProgram([
    scale_param(:b, 1e200; during=(1,2)) for _ in 1:2
])

compile_interventions(iv, Dict(:b=>0.))[1].updates
```

**Observed:** `[:b => NaN]`.  
**Expected:** `[:b => 0.0]`.

**Root cause:** The safe scaling branch excludes zero baseline values. The fallback multiplies the factors to `Inf` and subsequently computes `0*Inf`.

**Fix:** Preserve zero directly when all scaling factors are finite. Continue with the additive and bounding effects normally.

## X21-M6 — Subnormal branch weights destroy the Markovian surrogate

**Shared Diff (`bb21fd7`)**  
`src/dsl.jl:73–83, 1374–1384`

```julia
rb = @sellke_network begin
    @branch I begin
        w1, ~ Exponential(m1), I --> A
        w2, ~ Exponential(m2), I --> B
    end
end

ab = adapt_reaction_system(rb)
w = nextfloat(0.)

f = compile_propensities(ab,
    [:w1=>w, :w2=>w, :m1=>1., :m2=>1.])

f([1.,0.,0.], 0.)
```

**Observed:** `[0.0, 0.0]`.  
**Expected:** `[0.5, 0.5]`, which I verified with both weights set to `1.0`.

**Root cause:** `_safe_scaled_div` divides the unscaled numerator by the normalized denominator first. `nextfloat(0.)/2` rounds to zero before the compensating exponent is applied.

**Fix:** Normalize the numerator's mantissa and exponent before division, then combine its exponent with the requested scale.

## X21-M7 — Finite CTMC path likelihoods become `-Inf` after aggregate overflow

**Shared Diff (`bb21fd7`)**  
`src/diagnostics.jl:364–371, 388–394, 424–430, 2152, 2215`

```julia
p3 = remake(p2; tspan=(0.,1e-310))
s3 = solve(p3, SellkeIndividual(); save_events=true)

s3.u
loglikelihood_jump_path(s3)
loglikelihood_jump_path(s3; net_jump=true)
loglikelihood_sellke_path(s3)
```

**Observed:** The state stays `[1,1,0]`. All three likelihood evaluations return `-Inf`.

**Expected:** Approximately `-0.02` for the event-free interval.

**Root cause:** Two individually finite rates of `1e308` overflow when summed. Multiplication by the short exposure interval occurs too late.

**Fix:** Accumulate the integrated hazard with scaling, or multiply each nonnegative finite component by the interval before summing. Apply the same treatment to the terminal censoring interval.

## X21-M8 — Volterra driven flux disappears when a source-rate sum overflows

**Slice A**  
`src/volterra_limits.jl:643–663, 1082–1107`

```julia
to_volterra_flln(p2; dt=1e-308).u

to_volterra_fclt(p2; dt=1e-308, n_paths=4)[:S]
```

**Observed:** The FLLN trajectory stays `[1.,1.,0.]`. The FCLT reports susceptible mean `1.0` and standard deviation `0.0` at the endpoint.

Rescaling time and rates to the equivalent ordinary-scale system gives:

```julia
q = remake(p2; p=[:a=>1., :b=>1., :g=>1e-308],
           tspan=(0.,1.))

to_volterra_flln(q; dt=1.).u[end]
```

```julia
[0.08783173840753444, 1.4560841307962327, 0.4560841307962328]
```

**Expected:** Agreement under time rescaling.

**Root cause:** `r_tot` overflows before multiplication by the step size. Each component routing fraction `hr/r_tot` becomes zero.

**Fix:** Normalize source hazards by their maximum before computing integrated exposure and destination shares. Use consistent scaling in the FCLT linearization.

## X21-M9 — Large-count analytical likelihood derivatives suffer catastrophic cancellation

**Shared Diff (`bb21fd7`)**  
`src/diagnostics.jl:883–896, 1273–1285`

```julia
K._logccdf_ad(Poisson(F.Dual(1e15,1.)), 1e15)

K._logccdf_ad(
    Binomial(2*10^15+1, F.Dual(0.5,1.)), 1e15)
```

| Distribution | Observed derivative | High-precision reference |
|---|---:|---:|
| Poisson | `2.250703532198616e-7` | `2.5231325644105962e-8` |
| Binomial | `4.348719107152969e9` | `7.136496464611088e7` |

The binomial reference was evaluated in Julia using:

```julia
k = big"1e15"
Float64(2exp(loggamma(2k+2) - 2loggamma(k+1) -
             2k*log(big"2.0")))
```

**Root cause:** The new large-shape shortcuts form log densities by subtracting terms of order `10^16`. The remaining log density has already lost several units of precision before exponentiation.

**Fix:** Use centered Poisson and beta log-density expansions with Stirling corrections, or a high-precision fallback when cancellation is severe.

## X21-M10 — Binomial Laplace transforms fail at the AD boundary for large finite hazard

**Shared Diff (`bb21fd7`)**  
`src/laplace.jl:394–402, 490–498, 589–595, 699–707`

```julia
m = DegreePGF(Binomial(1, F.Dual(1.,1.); check_args=false))

survival_laplace(m, 40.)
survival_laplace_deriv(m, 40.)
survival_laplace(m, Inf)
```

**Observed:**

```text
Dual(0.0, NaN)
Dual(NaN, NaN)
Dual(0.0, 0.0)
```

**Expected:** For `n=1`, the transform is `(1-p)+p*exp(-H)`. At `H=40`, its value is `4.248354255291589e-18` and its probability derivative is approximately `-1`. At infinite hazard, the probability derivative remains `-1`.

**Root cause:** `expm1(-40.)` rounds to `-1`. The logarithmic representation then encounters `log1p(-1)` and singular AD products. The infinite-hazard shortcut loses the boundary derivative.

**Fix:** Use the direct polynomial base `(1-p)+p*exp(-H)` near the probability boundary, including the finite-degree endpoint cases.

## X21-M11 — Low-rank simultaneous threshold crossings lose infections

**Slice A**  
`src/lowrank_epn.jl:322–328, 378–422, 425–449`

```julia
n = SellkeNoise(1,1)
w = [0.; [draw_exp(n, LANE_Q_IND, i, 1, 1)
          for i in 2:3];;]

lr = LowRankContact(w, [1.;0.;0.;;])
s = simulate_lowrank(lr, [1], Dirac(1.), (0.,2.);
                     saveat=[1.])

(s.infection_times, s.S)
```

**Observed:** `([0.,1.,Inf], [1])`.  
**Expected:** `([0.,1.,1.], [0])`.

Both normalized thresholds equal exactly one. Both are attained at the founder's recovery time.

**Root cause:** The simulator processes a single infection, immediately drains tied recoveries, and eliminates the remaining pressure source before processing the other attained threshold.

**Fix:** Drain every threshold already attained at the current pressure before processing tied recoveries and publishing the timestamp's saved state.

## X21-M12 — EPN and correlated-trait final sizes overflow before applying dwell duration

**Slice A**  
`src/lowrank_epn.jl:654–658, 672–674, 814–821`

```julia
build_epn(complete_network(2; weight=2.),
          Dirac(1e-310); β=1e308).n_edges
```

**Observed:** `2`.  
**Expected:** `0`. The exposure is `0.02`; the two verified thresholds are approximately `1.815` and `2.791`.

```julia
tr = DiscreteTraitMixture([1.], [1.], [4.])
final_size_correlated_traits(tr, 1, 1, 1e308, Dirac(1e-310))
```

**Observed:** `final_size=1`, `total_hazard=Inf`.  
**Expected:** `final_size=0`, `total_hazard≈0.02`. The susceptible threshold is `0.8202903851367154`.

**Root cause:** Both implementations multiply large rate factors before applying the small duration.

**Fix:** Use an exponent-safe product across all three factors, shared with the corrected final-size arithmetic.

## X21-M13 — Waning infection outcomes depend on the output sampling schedule

**Slice A**  
`src/waning.jl:398–406, 476–480, 493–506`

```julia
kernel = t -> exp(-((t-0.125)/0.003)^2)

for sv in (nothing, 0.005)
    s = simulate_waning(
        1, 1, 1000., Dirac(1.), ExponentialWaning(0.),
        (0.,0.25); infectivity=kernel, saveat=sv)

    @show sv s.S_naive[end]
end
```

**Observed:**

```text
nothing  1
0.005    0
```

**Expected:** Zero naive susceptibles in both runs. QuadGK independently gives integrated exposure `2.6586807763582736`, exceeding the verified threshold `0.14587907211891235`.

**Root cause:** The fixed four-point quadrature misses a narrow smooth infectivity peak. `saveat` changes the integration partition and accidentally resolves the peak in the second run.

**Fix:** Separate observation sampling from integration boundaries. Use an error-controlled integration rule for user-supplied infectivity kernels.

---

# Low

## X21-L1 — Exact Erlang detection accepts an infinite stage rate

**Shared Diff (`bb21fd7`)**  
`src/convert.jl:203–217, 336–343, 1633–1640`

```julia
K._is_exact_erlang(Gamma(2.,5.5e-309))
K._is_exact_erlang(Erlang(2,1e-310))
```

**Observed:** Both return `(ok=true, k=2, rate=Inf)`.

The failure reaches the public converter.

```julia
rr = @sellke_network begin
    ~ Gamma(2.,5.5e-309), I --> R
end

pr = SellkeProblem(rr, [:I=>1,:R=>0], (0.,1.), [])
op = ODEProblem(pr; expand_erlang=true)
op.f(op.u0, op.p, 0.)
```

**Observed:** `[-Inf, NaN, NaN]`. The conversion report also advertises `:exact_erlang` for JumpProblem.

**Expected:** Explicit rejection of an unrepresentable stage rate.

**Root cause and fix:** The Exponential sibling checks the reciprocal for finiteness. Apply the same check to Gamma and Erlang before returning `ok=true`.

## X21-L2 — Discrete analytical gradients underflow before multiplication by `dt`

**Shared Diff (`bb21fd7`)**  
`src/discrete_methods.jl:120–126, 373–390`

```julia
o = build_discrete_sir_oracle(1,1,1.6e-305,8e-306;
                              dt=1e308)

maximum(abs, o.dP[:β])
maximum(abs, o.dP[:γ])

discrete_weak_derivative_gradient(
    1,1,1.6e-305,0.,1; dt=1e308,n_replicates=1).gradient
```

**Observed:** All three results are `0.0`.

**Expected:** The infection derivative is approximately `1.8339372920888436e-40`. The analogous recovery derivative is approximately `3.667874584177687e-40`.

```julia
Float64(big"5e307" * exp(big"-800"))
# 1.8339372920888436e-40
```

**Root cause:** `exp(-800)` underflows before the new safe-product helper receives it.

**Fix:** Evaluate the derivative in log space when the exponential alone underflows.

## X21-L3 — Gamma effective hazard still overflows its denominator

**Shared Diff (`bb21fd7`)**  
`src/laplace.jl:302–316, 738`

```julia
effective_hazard(GammaFrailty(1e308; mean_a=1.), 1.5e308)
```

**Observed:** `0.0`.  
**Expected:** `0.4`.

**Root cause:** The new fallback evaluates `1e308/(1e308+1.5e308)`. The denominator overflows.

**Fix:** Normalize both denominator terms before addition. For this branch, dividing numerator and denominator through by `H` avoids the overflow.

## X21-L4 — Integer plotting selectors return an entire saved state

**Slice A**  
`src/plotting.jl:17–29`  
`src/problem.jl:379–381`

```julia
using RecipesBase
@eval RecipesBase is_key_supported(::Symbol) = true

s = solve(p, SellkeIndividual(); save_transmission_tree=true)

r = RecipesBase.apply_recipe(
    Dict{Symbol,Any}(:species=>[1]), s)

r[1].args
```

**Observed:**

```julia
([0.0,1.0], [2,1,0])
```

**Expected:** A time-aligned first-species series, `([0.0,1.0], [2,2])`, or a clear rejection of integer selectors.

**Root cause:** Integer `sol[1]` selects the first saved state, whereas symbolic indexing selects a complete species trajectory.

**Fix:** Handle integer species selectors explicitly with `[u[s] for u in sol.u]` and validate bounds.

---

# Doc

## X21-D1 — `resolve_parameters` documentation was detached

**Shared Diff (`bb21fd7`)**  
`src/adapter.jl:452–459, 488`

```julia
string(Base.Docs.doc(Base.Docs.Binding(K, :resolve_parameters)))
```

**Observed:** `No documentation found for public binding Sellke.resolve_parameters`.

The documentation for `_symmap_to_varmap` instead begins with the `resolve_parameters` signature.

**Expected:** Public documentation on the exported function.

**Fix:** Move the new helper above the existing docstring.

## X21-D2 — `build_discrete_sir_oracle` documentation was detached

**Shared Diff (`bb21fd7`)**  
`src/discrete_methods.jl:68–77, 92`

```julia
string(Base.Docs.doc(
    Base.Docs.Binding(K, :build_discrete_sir_oracle)))
```

**Observed:** `No documentation found for public binding Sellke.build_discrete_sir_oracle`.

The corresponding private `_dm_safe_prod3` documentation contains the oracle signature.

**Fix:** Move `_dm_safe_prod3` above the oracle docstring.

---

# Slice A File-by-File Status

A **CLEAN** designation means no verified defect was found within the exercised scope. The two unavailable optional dependencies have the integration qualification described above.

| # | File | Status |
|---:|---|---|
| 1 | `ext/SellkeGraphsExt.jl` | **CLEAN** |
| 2 | `ext/SellkeJumpProcessesExt.jl` | X21-H5 |
| 3 | `ext/SellkeOrdinaryDiffEqExt.jl` | **CLEAN** |
| 4 | `ext/SellkePDMPExt.jl` | X21-H3, H4 |
| 5 | `ext/SellkePhylodynamicsExt.jl` | **CLEAN** — wrapper tested with stand-in |
| 6 | `ext/SellkeQuadGKExt.jl` | **CLEAN** |
| 7 | `ext/SellkeReproductiveNumbersExt.jl` | **CLEAN** — wrapper tested with stand-in |
| 8 | `src/Sellke.jl` | **CLEAN** |
| 9 | `src/convert.jl` | X21-H5, M2, M3, M4, L1 |
| 10 | `src/deterministic.jl` | **CLEAN** for ordinary-scale solver and ensemble paths, with numerical qualification below |
| 11 | `src/discrete_methods.jl` | X21-L2, D2 |
| 12 | `src/lowrank_epn.jl` | X21-H6, M11, M12 |
| 13 | `src/plotting.jl` | X21-L4 |
| 14 | `src/tree.jl` | **CLEAN** for public tree operations, with numerical qualification below |
| 15 | `src/volterra_limits.jl` | X21-H2, M8 |
| 16 | `src/waning.jl` | X21-M13 |

### Additional verified numerical qualifications

These probes reveal further genuine defects. They are listed separately to distinguish extreme-input arithmetic from the principal findings above.

| ID | Origin and location | Verified reproducer and result | Root cause and minimal fix |
|---|---|---|---|
| X21-L5 | Slice A · `src/deterministic.jl:398–422` | `qmc_ensemble(p, x->1e308, 4; n_shifts=2)` returns `mean=Inf, se=NaN`. Expected `1e308, 0.` | Unscaled summation overflows for a constant finite summary. Use scaled or incremental means and centered variance. |
| X21-L6 | Slice A · `src/tree.jl:87–88, 110–115` | `fp=K._FenwickPool(); K._fenwick_insert!(fp,1,1e308); K._fenwick_insert!(fp,2,1e308); K._fenwick_sample(fp,.1)` returns `2`. Expected `1` for equally weighted donors. | Infinite tree total corrupts prefix selection. Rescale active weights when accumulation would overflow. |
| X21-L7 | Slice A · `src/lowrank_epn.jl:603–608` | `draw_correlated_traits(DiscreteTraitMixture([.5,.5],[1e100,2e100],[1e100,2e100]),5).emp_corr` returns `0.0`. Expected `1.0` for identical nonconstant samples. | `va*vb` overflows. Normalize centered samples before computing correlation. |
| X21-L8 | Slice A · `src/waning.jl:38–39, 88–91` | `ExponentialWaning(0.)(Inf)` and `DelayedExponentialWaning(1.,0.)(Inf)` both return `NaN`. Expected zero. | Explicitly handle `ω==0` before multiplying by infinite age. |
| X21-L9 | Shared Diff · `src/solvers/final_size.jl:163–177, 233–236` | `K._fs_safe_prod4(1e308,1.,1e-162,3e-162)` returns `4.9406564584124655e-16`. Expected `3e-16`. The same value was reproduced through `final_size` with `Dirac(1e-162)` infectivity and `Dirac(3e-162)` dwell. | A nonzero subnormal intermediate passes the fast-path check with severely rounded precision. Use the exponent fallback for subnormal intermediate products. |
| X21-L10 | Shared Diff · `src/rare_events.jl:200–215` | `K._build_tilted_dwell(Weibull(2.,1e-308),1.,720.).d_tilt` returns `Weibull(2.,Inf)`. High-precision expected scale is `49207.00930263816`. | The explicit tilt path forms `exp(720)` before scaling. Compute `exp(log(θ0)+tf)` and validate the result. |
| X21-L11 | Slice A · `src/discrete_methods.jl:302–306, 317–323` | `discrete_score_gradient(4,4,1e-310,0.,1; dt=1e308,n_replicates=5,f=x->0.).gradient` returns `NaN`. Expected exactly zero. | The score overflows and is multiplied by a zero centered reward. Skip zero reward contributions before multiplication and use scaled score arithmetic. |
| X21-L12 | Slice A · `src/lowrank_epn.jl:61–63` | `activity_driven_contact([1e162,1e162]; β=nextfloat(0.)).W_sus` returns two zero entries. Expected positive factors, approximately `1.572`. | `β/N` underflows before the square root. Use `sqrt(β)/sqrt(N)`. |

Including these eight numerical qualifications, the **complete verified inventory is 34 findings**. The corresponding final status for `deterministic.jl` is **X21-L5**, and for `tree.jl` it is **X21-L6**.

## Regression checks that held

The following Round 20 corrections survived the exercised cases.

- Mixed `Dict{Any,Float64}` parameter and initial-state mappings containing both Catalyst symbols and Julia `Symbol` keys.
- Symbolics 7 derivative registration for the new scaled symbolic division helpers.
- ODE and JumpProblem accepted-state validation with explicit callbacks, including `callback=nothing`.
- Finite ordinary-scale non-divisible chain-binomial horizons and strict intermediate `saveat` ordering.
- Native `SellkeDiscrete` zero-event budgets and the Round 20 balanced-factor recovery examples.
- The previously reported large-shape Gamma conversion exception.
- Directed graph orientation, QuadGK backend registration, OrdinaryDiffEq event localization, and module export completeness.

# Performance Notes (Non-Bug)

- **`src/volterra_limits.jl:700–772, 1157–1174`** — Historical cohort convolutions are quadratic in grid length. FCLT repeats the cohort work for each sampled path.
- **`src/discrete_methods.jl:995–1000`** — The cavity estimator reruns a dense network simulation for every initially susceptible node and replicate.
- **`src/convert.jl:1875–1887`** — The coupled ODE RHS allocates reaction-rate storage and potentially projected state vectors on every evaluation.
- **`src/lowrank_epn.jl:959–966`** — Component summaries perform two independent breadth-first traversals for every node.
- **`src/waning.jl:355–358, 491–520`** — Custom infectivity kernels repeatedly scan active infectives during individual crossing searches. This can dominate runtime in large outbreaks.

These performance observations are excluded from the correctness finding count.