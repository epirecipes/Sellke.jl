# Round 27 — Slice A + Shared Diff audit

**24 confirmed correctness findings** at `65c597d309d07cb12a5db03a7dadc28a7f0eeccd`.

I audited all 16 assigned files end-to-end and the complete 26-file Round 26 diff. I ran targeted reproducers with Julia 1.13.4, including ForwardDiff checks. I did not modify repository files or run the full test suite.

The most consequential Round 26 regression is **A-H3**. Reusing a random draw makes a valid reaction impossible to select. **A-H4** also produces incorrect reaction identities across three solvers and incorrect counter values in `SellkeIndividual`.

## 1. Coverage table

| File | Status |
|---|---|
| `src/Sellke.jl` | CLEAN — 0 bugs found |
| `src/convert.jl` | A-M1, A-M2 |
| `src/deterministic.jl` | CLEAN — 0 bugs found |
| `src/discrete_methods.jl` | A-M5, A-L1, A-L2, A-L3 |
| `src/lowrank_epn.jl` | A-L4 |
| `src/plotting.jl` | CLEAN — 0 bugs found |
| `src/tree.jl` | A-M3 |
| `src/volterra_limits.jl` | A-H2, A-M4, A-D1 |
| `src/waning.jl` | A-H1, A-L5 |
| `ext/SellkeGraphsExt.jl` | CLEAN — 0 bugs found |
| `ext/SellkeJumpProcessesExt.jl` | A-M1, A-M2 |
| `ext/SellkeOrdinaryDiffEqExt.jl` | CLEAN — 0 bugs found |
| `ext/SellkePDMPExt.jl` | A-M2 |
| `ext/SellkePhylodynamicsExt.jl` | CLEAN — 0 bugs found |
| `ext/SellkeQuadGKExt.jl` | CLEAN — 0 bugs found |
| `ext/SellkeReproductiveNumbersExt.jl` | CLEAN — 0 bugs found |
| **Shared diff `65c597d` — all 26 files** | A-H3–H5, A-M3–M9, A-L1, A-L5–L9 |

The PDMP extension was inspected statically. Its optional dependency is unavailable in the project. I verified its eligibility predicates and shared lowering behavior live, as well as the corresponding JumpProcesses failure.

## 2. Summary counts

| Severity | Slice A | Additional shared diff | Total |
|---|---:|---:|---:|
| Critical | 0 | 0 | **0** |
| High | 2 | 3 | **5** |
| Medium | 5 | 4 | **9** |
| Low | 5 | 4 | **9** |
| Doc | 1 | 0 | **1** |
| **Total** | **13** | **11** | **24** |

Findings spanning multiple files are counted once. Shared-diff findings already covered by Slice A appear in Part 1.

### Reproducer setup

All snippets below use this common prelude where applicable, under `/Users/sdwfrost/.juliaup/bin/julia --project=.`.

```julia
using Sellke, Catalyst, Distributions, SciMLBase

FD = Base.require(Base.PkgId(
    Base.UUID("f6369f11-7733-5829-9624-2563aa707210"),
    "ForwardDiff"))

rn = @reaction_network begin
    β, S + I --> 2I
    γ, I --> R
end

make(r) = SellkeProblem(r,
    [:S=>3, :I=>2, :R=>0], (0.,1.),
    [:β=>1., :γ=>1.])

p = make(rn)
```

Each reproducer is independent after this prelude.

---

# Part 1 — Slice A

## A-H1 — Callable waning can silently omit a reinfection

**High** · `src/waning.jl:220–229, 493–499, 626–639`

```julia
w = CallableWaning(a -> clamp(100*(a-.24), 0., 1.))

for dt in (.25, .01)
    s = simulate_waning(0, 1, 2000., Dirac(1.), w,
        (0.,.25); R0_init=1, dt_max=dt)
    @show dt s.total_reinfections s.t
end

@show draw_exp(SellkeNoise(1,1), LANE_REENTRY, 2, 1, 1)
```

**Observed**

```text
dt = 0.25
s.total_reinfections = 0
s.t = [0.0, 0.25]

dt = 0.01
s.total_reinfections = 1
s.t = [0.0, 0.245701584529291, 0.25]

threshold = 1.625403307232536
```

**Expected** — One reinfection at `0.245701584529291` for both step sizes.

The force of infection is 1000. The cumulative hazard over the final ramp is

\[
A(t)=50000(t-0.24)^2,
\]

which reaches 5 at the horizon, exceeding the sampled threshold.

**Root cause.** All four Gauss–Legendre nodes fall before the ramp starts. The computed hazard increment is zero, so the crossing search never runs.

**Fix.** Adaptively subdivide callable-curve integration intervals, including checks for endpoint variation. Use the same integration procedure for crossing detection and inversion.

---

## A-H2 — Volterra endpoint atoms prematurely age newly entered cohorts

**High** · `src/volterra_limits.jl:832–837, 898–905, 924–938`

```julia
r = @sellke_network begin
    1., S + I --> E + I
    (~ Dirac(1.)), E --> I
    (~ Dirac(.25)), I --> R
end

q = SellkeProblem(r,
    [:S=>1, :E=>10, :I=>0, :R=>0], (0.,1.), [])

@show to_volterra_flln(q; dt=1.)[:I]
```

**Observed**

```julia
[0.0, 0.0]
```

**Expected**

```julia
[0.0, 10.0]
```

All ten exposed individuals enter `I` exactly at time 1. Their deterministic recovery time is 1.25.

**Root cause.** The solver combines right-endpoint atomic influx with midpoint influx. It then evaluates the new cohort using `S_mid[1]`, giving it an immediate age of 0.5. The separate left-limit correction does not repair the actual endpoint state.

**Fix.** Keep endpoint atomic influx separate from midpoint influx. Evaluate it at age zero upon entry and at grid-aligned ages afterward. Propagate this distinction through subsequent autonomous transitions and the corresponding fluctuation calculation.

---

## A-M1 — Continuous-flow conversion destroys valid zero-multiplier tangents

**Medium** · `src/convert.jl:2004–2009` · `ext/SellkeJumpProcessesExt.jl:157–161`

```julia
cf = ContinuousFlow([0.],
    (dx,x,u,t) -> fill!(dx,0);
    hazard_multiplier=(x,u,g,t) -> x[1])

o = to_ode_problem(p; continuous_flow=cf)
j = to_jump_problem(p; continuous_flow=cf)

function f(x)
    u = [3.,2.,0.,x]
    du = similar(u)
    o.f(du,u,o.p,0.)
    du[1]
end

g(x) = j.variable_jumps[1].rate([3.,2.,0.,x],nothing,0.)

@show f(1.) g(1.)
@show FD.derivative(f,0.) FD.derivative(g,0.)
```

| Quantity | Observed | Expected |
|---|---:|---:|
| `f(1.)` | -6.0 | -6.0 |
| `g(1.)` | 6.0 | 6.0 |
| ODE derivative at zero | 0.0 | -6.0 |
| Jump-rate derivative at zero | 0.0 | 6.0 |

The expected derivatives are the feasible-side derivatives at the nonnegative multiplier boundary.

**Root cause.** Both implementations use `mv_p > 0.0` and explicitly construct a zero Dual when the primal multiplier equals zero.

**Fix.** Preserve the product when `mv_p >= 0.0`. Reserve tangent suppression for actually negative values being clamped.

---

## A-M2 — Conversion eligibility promises an exact conversion that throws

**Medium** · `src/convert.jl:692–693, 725–731, 844, 932, 1213, 1246, 1815` · `ext/SellkeJumpProcessesExt.jl:55–57` · `ext/SellkePDMPExt.jl:47–49`

```julia
q = make(with_sellke(rn;
    exits=[(:I=>:R)=>Exponential(2.)]))

cf = ContinuousFlow([0.],
    (dx,x,u,t) -> fill!(dx,0);
    jump_affect! = (x,u,r,t) -> nothing)

c = convertible_types(q; continuous_flow=cf)
@show c[:JumpProblem].status c[:PDMPProblem].status

@show Sellke._lower_to_markov_system(q;
    expand_erlang=false, approximate=:none,
    max_stages=50, for_fluid=false).expanded

to_jump_problem(q; continuous_flow=cf)
```

**Observed**

```text
JumpProblem.status = :exact
PDMPProblem.status = :exact
expanded = true

ArgumentError: Cannot combine `ContinuousFlow` with `jump_affect!`
and `expand_erlang = true` because Erlang stage expansion renumbers
reactions; use `SellkeHybrid(...)` directly.
```

**Expected** — Either successful conversions or `:unsupported` eligibility. The actual call uses `expand_erlang=false`.

**Root cause.** The eligibility analysis correctly recognizes exponential passage overrides as memoryless, but lowering rebuilds the reaction system and sets `expanded=true`. Both extensions reject that rebuilt system when `jump_affect!` is present.

**Fix.** Align eligibility with the actual rebuilding predicate, or preserve the original reaction mapping for exponential-only overrides.

The JumpProcesses exception and both eligibility results were verified live. The PDMP guard is the identical static failure condition.

---

## A-M3 — Empty Fenwick pools retain cancellation errors and bias future donors

**Medium** · `src/tree.jl:150–165` · Missed R26-M21 case

```julia
f = Sellke._FenwickPool()

for (i,x) in enumerate([1e16,1.,1e16])
    Sellke._fenwick_insert!(f,i,x)
end

for i in 1:3
    Sellke._fenwick_remove!(f,i)
end

@show f.tree[1:4]

for i in 4:6
    Sellke._fenwick_insert!(f,i,1.)
end

@show [Sellke._fenwick_sample(f,u) for u in (.2,.5,.8)]
```

**Observed**

```julia
[0.0, -1.0, 0.0, 0.0]
[6, 4, 4]
```

**Expected**

```julia
[0.0, 0.0, 0.0, 0.0]
[6, 5, 4]
```

The three new donors have equal weights and occupy slots in the order `[6,5,4]`.

**Root cause.** Upon removing the final donor, the code resets the aggregate total, peak and scale but leaves corrupted internal Fenwick nodes intact. R26-M21's rebuild branch is skipped when the pool becomes empty.

**Fix.** Add `fill!(fp.tree, 0.0)` in the empty-pool branch.

---

## A-M4 — Competing-clock tiny-mass recovery double-counts exit probability

**Medium** · `src/volterra_limits.jl:425–438, 450, 467` · R26-L5

```julia
r = @reaction_network begin
    1., S + I --> 2I
    γ, I --> R
    γ, I --> D
end

q = SellkeProblem(r,
    [:S=>0, :I=>10^15, :R=>0, :D=>0],
    (0.,10.), [:γ=>2e-17])

@show to_volterra_flln(q; dt=1.)[:R][end]
@show Float64(big(10)^15 * (-expm1(-big(4e-17)*10))/2)
```

**Observed**

```julia
0.38204460492503045
```

**Expected**

```julia
0.19999999999999998
```

Two equally likely exponential exits have total competing rate `4e-17`.

**Root cause.** The fallback restores tiny interval masses when the rounded survival difference is zero. When survival eventually changes by a full floating-point unit, that difference includes probability already restored by earlier fallbacks.

**Fix.** Compute interval mass consistently for every interval. A telescoping product of route survival factors and stable per-route interval masses avoids mixing rounded cumulative differences with independently recovered increments. Apply it to initial and midpoint cohorts.

---

## A-M5 — Metropolis acceptance rejects overwhelming finite likelihood improvements

**Medium** · `src/discrete_methods.jl:799–803` · `src/inference_ncp.jl:969–970` · R26-H10 and sibling

```julia
v(s) = first(Sellke._prob_pvec(s.prob))

for sampler in (discrete_episode_mcmc, ncp_elliptical_slice)
    for a in (1e100,1e308)
        r = sampler(p, [:β=>Exponential(1.)],
            s -> v(s)==1 ? -a : a;
            init_params=[1.], n_samples=4, burnin=0)
        @show sampler a r.samples[:,1]
    end
end
```

**Observed with `a=1e308`** — Both samplers return

```julia
[1.0, 1.0, 1.0, 1.0]
```

**Expected** — The first proposal must be accepted. With identical random draws, the corresponding `a=1e100` reference runs return

```julia
# discrete_episode_mcmc
[0.9430175864871931, 0.687158133124681,
 1.0146807543198133, 1.325775158786881]

# ncp_elliptical_slice
[0.9129155958917529, 0.9854953319396751,
 0.9854953319396751, 0.8317345179741713]
```

**Root cause.** The finite likelihood difference `1e308 - (-1e308)` overflows to `+Inf`. The `isfinite(log_α)` guard then rejects a proposal whose acceptance probability is one.

**Fix.** Permit positive infinite log acceptance ratios when arising from valid inputs. Reject NaN and negative infinity. Recompute ambiguous overflow combinations at higher precision where necessary.

---

## A-L1 — Discrete score estimator overflows before multiplying by its score

**Low** · `src/discrete_methods.jl:398–405` · Missed R26-L3 sibling

```julia
g = discrete_score_gradient(1,1,2log(2),0.,1;
    f=s -> s[1]==0 ? 1e308 : -1e308,
    n_replicates=2, seed=2)

@show g.gradient g.se
```

**Observed**

```julia
gradient = Inf
se = NaN
```

**Expected**

```julia
gradient = 1.0e308
se = 0.0
```

For these two sampled paths, the leave-one-out differences are ±`2e308` and the corresponding scores are ±0.5. Both weighted contributions equal `1e308`.

**Root cause.** The implementation reconstructs the unscaled difference with `ldexp` before applying the score. The intermediate difference overflows.

**Fix.** Incorporate the score into the scaled product before restoring the exponent, following the principle used in Round 26's weak-derivative correction.

---

## A-L2 — Mutually exclusive probabilities summing exactly to one can fail to exit

**Low** · `src/discrete_methods.jl:605–614, 622–623`

```julia
ps = [prevfloat(1.); fill(2.0^-55,4)]

@show sum(big.(ps))
@show discrete_competing_exit(ps,40.,.5)
```

**Observed**

```julia
sum(big.(ps)) = 1.0

(exited = false, dest = 0,
 residual = 3.2631994303228993,
 h_tot = 36.7368005696771)
```

**Expected**

```julia
(exited = true, dest = 1, residual = 0.0, h_tot = Inf)
```

**Root cause.** Sequential addition loses each of the four small probabilities. The resulting total is `prevfloat(1.)`, turning a certain exit into a finite-hazard event.

**Fix.** Compute the total using `_exact_sum_f64` or an equivalent correctly rounded summation before applying `-log1p`.

---

## A-L3 — Exact discrete oracle returns infinite derivatives for finite transition derivatives

**Low** · `src/discrete_methods.jl:185–193`

```julia
dt = 1e308
β = 1.5log(2)/dt

o = build_discrete_sir_oracle(1,2,β,0.; dt=dt)

@show o.dP[:γ][o.initial_index,:]

v = exp(-big(β)*big(dt)*2/3)
@show Float64(2big(dt)*v) Float64(2big(dt)*(1-v))
```

**Observed**

```julia
[0.0, 0.0, Inf, -Inf, 0.0, Inf, -Inf]
```

**Expected**

```julia
[0.0, 0.0, 1e308, -1e308, 0.0, 1e308, -1e308]
```

Both high-precision reference magnitudes round to `1e308`.

**Root cause.** The recovery derivative first computes `2 * 1e308`, overflowing before multiplication by the infection probability near 0.5.

**Fix.** Use `_dm_safe_prod3(pc, dpd_dpR, dpR_dγ)` and the symmetric three-factor product for the β derivative.

---

## A-L4 — Empirical trait correlation reports zero for perfect anticorrelation

**Low** · `src/lowrank_epn.jl:851–861`

```julia
t = DiscreteTraitMixture(
    [.5,.5],
    [1.,nextfloat(1.)],
    [nextfloat(1.),1.])

@show draw_correlated_traits(t,2; noise=SellkeNoise(3,1))
```

**Observed**

```julia
(A = [1.0000000000000002, 1.0],
 B = [1.0, 1.0000000000000002],
 emp_corr = 0.0,
 emp_eab = 1.0000000000000002)
```

**Expected** — `emp_corr = -1.0`.

The two distinct observations lie exactly on a descending line.

**Root cause.** Computing the absolute means rounds away the half-ULP offsets. The resulting centered vectors have disjoint nonzero components.

**Fix.** Translate both samples by their respective first observations before scaling, centering and accumulating covariance.

---

## A-L5 — Pointwise exponential waning loses subnormal product precision

**Low** · `src/waning.jl:43–56, 117` · R26-M20 sibling

```julia
w = ExponentialWaning(nextfloat(0.);
    max_sus=2.0^1023)

@show w(.75)

@show Float64(big(2)^1023 *
    (-expm1(-big(nextfloat(0.))*big(.75))))
```

**Observed**

```julia
4.440892098500626e-16
```

**Expected**

```julia
3.3306690738754696e-16
```

**Root cause.** The exponent-aware fallback runs for zero and infinity. A nonzero subnormal `ω*a` can already have lost a substantial fraction of its precision. Multiplication by the large maximum susceptibility magnifies that error.

**Fix.** Enter the exponent-aware path whenever `wa < floatmin(Float64)`, including nonzero subnormals. The delayed variant inherits the correction.

---

## A-D1 — `can_convert_volterra` overstates FCLT eligibility

**Doc** · `src/volterra_limits.jl:550–558, 1011–1014`

```julia
r = @reaction_network begin
    1., S + I --> 2I
    1., I --> J
    1., J --> I
end

q = SellkeProblem(r,
    [:S=>1,:I=>1,:J=>0], (0.,1.), [])

@show can_convert_volterra(q)
to_volterra_fclt(q; n_paths=4)
```

**Observed**

```text
true

ArgumentError: `to_volterra_fclt` currently requires an acyclic
autonomous compartment graph (DAG); detected an autonomous cycle.
Use `to_volterra_flln` for the deterministic limit or
`SellkeIndividual`/`SellkeOrderStat` for stochastic paths.
```

**Expected** — The documented eligibility guarantee must describe the additional FCLT restriction.

**Root cause.** The docstring promises eligibility for both FLLN and FCLT. The predicate checks their common eligibility conditions, while FCLT performs a separate cycle check.

**Fix.** Narrow the docstring to common Volterra/FLLN eligibility and explicitly document the FCLT DAG requirement.

---

# Part 2 — Additional shared-diff findings outside Slice A

## A-H3 — Round 26 reuses a random draw for nested reaction selection

**High** · `src/solvers/individual.jl:84–110, 2003–2004, 2099–2109` · `src/noise.jl:365` · R26-H5 regression

```julia
r = @reaction_network begin
    b, S + I --> 2I + C
    a, S + I --> 2I + C
    2., S + I --> 2I
    1., I --> R
end

q = SellkeProblem(r,
    [:S=>100,:I=>10,:R=>0,:C=>0],
    (0.,10.), [:b=>1.,:a=>1.];
    counter_species=[:C])

s = solve(q, SellkeIndividual(); save_events=true)

@show [count(==(i),s.events.reaction_ids) for i in 1:4]
```

**Observed**

```julia
[54, 0, 46, 110]
```

**Expected** — Infection reaction probabilities are `(1/4, 1/4, 1/2)`. Conditional on entering the counter-incrementing outcome, reactions 1 and 2 must each have probability 1/2.

This is provably a deterministic selection error, independent of sampling variability.

```julia
u(i) = draw_uniform(SellkeNoise(1,1), LANE_BRANCH,
    pack_entity_id(1,i), 2, 1)

@show count(i -> u(i)<=.25, 1:100)
@show count(i -> .25<u(i)<=.5, 1:100)
```

The two counts are `27` and `27`. A correct conditional remapping of the existing uniform would therefore produce `[27,27,46,110]`.

**Root cause.** R26-H5 selects the counter-distinct outcome using `(LANE_BRANCH,eid,2,1)`. `_pick_fired_rx` subsequently uses exactly the same coordinate. Having already conditioned the uniform to the first half, the second selector always chooses the first equal-weight reaction.

**Fix.** Remap the selected outcome's uniform interval to `(0,1)` before selecting its reaction, or allocate an independent coordinate. For the latter, update Gaussian noise's coordinate allocation too. Its current mapping reserves branch sub-IDs 0, 1 and 2.

---

## A-H4 — Exponent-scaled hazards are discarded when selecting reactions

**High** · `src/solvers/individual.jl:84–110, 1463–1476, 2009–2027, 2109` · `src/solvers/order_stat.jl:334–337` · `src/solvers/hybrid.jl:3729–3737`

```julia
r1 = @reaction_network begin
    b, S + I --> 2I
    a, S + I --> 2I
    1., I --> R
end

r2 = @reaction_network begin
    b, S + I --> 2I
    a, S + I --> 2I + C
    1., I --> R
end

for (r,u,cs) in [
    (r1, [:S=>1,:I=>1,:R=>0], Symbol[]),
    (r2, [:S=>1,:I=>1,:R=>0,:C=>0], [:C])]

    q = SellkeProblem(with_sellke(r;
        species=[:I=>SpeciesSellkeSpec(
            infectivity=Dirac(1e200))]),
        u, (0.,1e-10), [:b=>1e120,:a=>1.];
        exit_grouping=:combined, counter_species=cs)

    for alg in (SellkeOrderStat(),
                SellkeHybrid(CalendarTimeInversion()),
                SellkeIndividual())
        s = solve(q,alg; save_events=true)
        @show alg s.events.reaction_ids s.u[end]
    end
end
```

**Verified results**

| Network | OrderStat | Hybrid | Individual | Expected |
|---|---|---|---|---|
| Same outcome | `[2]` | `[2]` | `[2]` | `[1]` |
| Counter-distinct outcomes | `[1]` | `[1]` | `[2]` | `[1]` |

In the counter-distinct case, `SellkeIndividual` also produces `C=1` instead of `C=0`.

The true relative hazards are \(10^{320}:10^{200}\). Reaction 2's probability is approximately \(10^{-120}\), far below the resolution needed to select it on this tape.

**Root cause.** The corrected hazard evaluator stores overflowing hazards as mantissa/exponent pairs. `_pick_fired_rx` reads only the mantissas. The non-Level-1 outcome selection in `SellkeIndividual` also ignores the exponent buffer.

**Fix.** Pass `h_exp_buf` through every reaction-selection and outcome-selection path. Normalize all competing weights against their maximum combined exponent before categorical selection.

---

## A-H5 — Gamma multi-hit boundary branches erase nonzero ForwardDiff derivatives

**High** · `src/laplace.jl:478–483, 892–893, 1339–1343`

```julia
for (fn,d) in [
    (survival_laplace, Gamma(1.,2.)),
    (effective_hazard, Gamma(2.,2.)),
    (remaining_susceptibility_var, Gamma(2.,2.)),
    (remaining_susceptibility_var, Gamma(3.,2.))]

    @show fn d FD.derivative(
        h -> fn(MultiHitThreshold(d),h), 0.)
end
```

| Function | Distribution | Observed derivative | Expected right derivative |
|---|---|---:|---:|
| `survival_laplace` | Gamma(1,2) | 0.0 | -0.5 |
| `effective_hazard` | Gamma(2,2) | 0.0 | 0.25 |
| `remaining_susceptibility_var` | Gamma(2,2) | 0.0 | 0.25 |
| `remaining_susceptibility_var` | Gamma(3,2) | 0.0 | -0.125 |

For shape 2 and scale \(\theta\),

\[
h(H)=\frac{H}{\theta(\theta+H)},\qquad
-h'(H)=-\frac{1}{(\theta+H)^2}.
\]

These give the exact boundary derivatives above.

**Root cause.** The zero-primal branches return constants or expressions independent of the Dual hazard. This discards the first-order term at the boundary.

**Fix.** Use the appropriate first-order boundary expansions in `H` for the finite-derivative cases. Apply the same correction to Erlang, which shares the implementation.

---

## A-M6 — CTMC sensitivity's high-precision fallback still returns NaNs

**Medium** · `src/oracles.jl:429–476, 691–703` · R26-H9/R26-L8 sibling

```julia
Q = 1e110 * [-1. 1.; 2. -2.]

o = ExactCTMCOracle(
    [[0],[1]], Dict([0]=>1,[1]=>2),
    Q, Dict(:a=>1e110*[-1. 1.; 0. 0.]),
    1, [:X])

@show ctmc_transient(o,1e200)
@show ctmc_sensitivity(o,1e200,:a)
```

**Observed**

```julia
ctmc_transient = [0.6666666666666666, 0.3333333333333333]

ctmc_sensitivity =
(pmf = [NaN, NaN],
 dpmf = [NaN, NaN],
 expectation = nothing,
 gradient = nothing)
```

**Expected**

```julia
pmf  = [0.6666666666666666, 0.3333333333333333]
dpmf = [-0.2222222222222222, 0.2222222222222222]
```

At this time scale, the transient component has vanished to Float64 precision. The stationary second-state probability is \(a/(a+2)\), whose derivative at \(a=1\) is \(2/9\).

**Root cause.** `_expm_row_bigfloat` returns immediately when `rebuild_diag=false`. The sensitivity block matrix uses that default, bypassing the adaptive precision retry introduced for ordinary CTMC transients.

**Fix.** Validate the probability and derivative blocks separately after each high-precision attempt, retrying with additional precision. Reconstruct generator and derivative diagonals within their respective blocks.

---

## A-M7 — Gamma multi-hit tail calculations retain catastrophic cancellation and underflow

**Medium** · `src/laplace.jl:899–904, 1372–1382`

```julia
@show effective_hazard(
    MultiHitThreshold(Gamma(1.,2.)), 1e20)

@show remaining_susceptibility_var(
    MultiHitThreshold(Gamma(2.,1e-200)), 1.)
```

| Quantity | Observed | Expected |
|---|---:|---:|
| Gamma(1,2) hazard | 1.0 | 0.5 |
| Gamma(2,1e-200) negative hazard derivative | NaN | -1.0 |

**Root cause.**

- The hazard subtracts nearly identical enormous log densities and log survival probabilities. The scale contribution disappears.
- The large-\(z\) integer-shape variance branch independently underflows its numerator and `θ²` denominator, producing `0/0`.

**Fix.** Use the scaled incomplete-gamma ratio for the hazard. Evaluate its derivative with the \(\theta\) and inverse-\(z\) factors combined before exponent restoration. The elementary shape-1 and shape-2 expressions also provide exact fast paths.

---

## A-M8 — Weibull near-scale precision fix misses three public calculations

**Medium** · `src/distributions.jl:1090–1142, 1399–1406` · `src/laplace.jl:477, 888, 1331–1332`

```julia
a = 1e100
b = nextfloat(a)
k = 1e16
w = MultiHitThreshold(Weibull(k,a))

@show survival_laplace(w,b)
@show effective_hazard(w,b)
@show remaining_susceptibility_var(w,b)

y = (big(b)/big(a))^big(k)
@show Float64(exp(-y))
@show Float64(big(k)*y/b)
@show Float64(-big(k)*(big(k)-1)*y/b^2)
```

| Quantity | Observed | BigFloat reference |
|---|---:|---:|
| Survival | 9.989022699295959e-5 | 0.0009327737045144571 |
| Hazard | 1.0000000000000067e-84 | 6.977347932608378e-84 |
| Negative hazard derivative | -9.999999999999956e-169 | -6.977347932608375e-168 |

**Root cause.** `_safe_logccdf` now uses `log1p` near the scale. `_safe_ccdf` still delegates the Weibull calculation to the ordinary distribution implementation. Both hazard calculations still subtract rounded logarithms, which are equal for these distinct arguments.

**Fix.** Share the stable near-scale log-ratio calculation across all four paths. Derive Float64 survival from the stabilized log survival.

---

## A-M9 — Competing Pareto probabilities collapse distinct nearby scales

**Medium** · `src/distributions.jl:1887–1906, 1925–1938`

```julia
a = 1e100
b = nextfloat(a)
k = 1e16

@show log(a)==log(b)

@show surrogate_rates_competing(
    [Pareto(k,a), Pareto(k,b)]).probs

p2 = Float64((big(a)/big(b))^big(k)/2)
@show [1-p2,p2]
```

**Observed**

```julia
true
[0.5, 0.5]
```

**Expected**

```julia
[0.9283395346155423, 0.07166046538445767]
```

The second clock can only win after the first survives to scale `b`. Beyond that point the two conditional Pareto clocks have equal shapes and equal winning probabilities.

**Root cause.** The interval width `lb-la` and cumulative survival factors subtract separately rounded logarithms. This erases the entire interval between the two scales.

**Fix.** Evaluate nearby positive log ratios using `log1p((b-a)/a)`, including the survival calculation at the final breakpoint.

---

## A-L6 — Round 26's finite-difference overflow fix introduces subnormal underflow

**Low** · `src/gradients.jl:767, 782` · Regression

```julia
v(s) = first(Sellke._prob_pvec(s.prob))

g = coupled_fd_gradient(p,:β,
    s -> v(s)>1 ? nextfloat(0.) : 0.;
    h=2.0^-10, n_replicates=2)

@show g.gradient
@show nextfloat(0.)/(2*2.0^-10)
```

**Observed**

```julia
0.0
```

**Expected**

```julia
2.53e-321
```

**Root cause.** The new expression halves each objective before subtracting. Halving the smallest positive Float64 rounds to zero, although the final quotient is representable.

**Fix.** Use the direct difference when finite, with exponent-aware division. Fall back to the half-difference formulation only when the subtraction overflows.

---

## A-L7 — Degenerate LogNormal Laplace transform prematurely overflows its point mass

**Low** · `src/laplace.jl:2165–2170` · New Round 26 branch

```julia
@show dwell_laplace(LogNormal(710.,0.), 1e-308)
@show Float64(exp(-big(1e-308)*exp(big(710))))
```

**Observed**

```julia
0.0
```

**Expected**

```julia
0.10709973603810133
```

**Root cause.** The new deterministic LogNormal branch calculates `exp(μ)` first. That overflows even though the product \(s e^\mu\) is finite.

**Fix.** Form the magnitude of the product using `exp(log(abs(sf)) + μ)`, handling zero and the sign of `sf` separately.

---

## A-L8 — Degenerate LogNormal CDF gives inconsistent Float64 and Dual likelihoods

**Low** · `src/diagnostics.jl:870–894, 1224–1225` · `src/distributions.jl:1207–1214`

```julia
d = LogNormal(2.,0.)
x = prevfloat(exp(2.))

@show Sellke._logcdf_inclusive_ad(d,x)
@show Sellke._logcdf_inclusive_ad(d,FD.Dual(x,1.))
@show Sellke._logpdf_ad(censored(d,x,Inf),x,0.)
```

**Observed**

```julia
0.0
Dual{Nothing}(-Inf,0.0)
0.0
```

**Expected**

```julia
-Inf
Dual{Nothing}(-Inf,0.0)
-Inf
```

The queried value lies strictly below the deterministic point mass. Its inclusive CDF and the lower-censoring probability are exactly zero.

**Root cause.** The Float64 fast path executes before the degenerate LogNormal check. The ordinary distribution calculation rounds `log(x)` to 2.0. The Dual branch correctly compares against the deterministic point.

**Fix.** Move the zero-σ LogNormal handling above the Float64 fast path and use consistent point-mass comparisons in the CDF helpers.

---

## A-L9 — Weibull zero-hazard boundary expressions produce `Inf * 0`

**Low** · `src/laplace.jl:873, 1317`

```julia
@show effective_hazard(
    MultiHitThreshold(Weibull(2.,1e-200)),0.)

@show remaining_susceptibility_var(
    MultiHitThreshold(Weibull(3.,1e-120)),0.)
```

**Observed**

```julia
NaN
NaN
```

**Expected**

```julia
0.0
0.0
```

For shape 2, the hazard is \(2H/\theta^2\). For shape 3, the negative hazard derivative is \(-6H/\theta^3\). Both vanish at zero.

**Root cause.** The boundary expressions introduced to retain Dual tangents materialize an overflowing coefficient before multiplying by the zero-valued hazard.

**Fix.** Return exact zero for ordinary scalar zero inputs. For Dual inputs, preserve the zero primal separately from the potentially overflowing derivative coefficient.

---

## 4. Non-bug performance notes

- `src/solvers/individual.jl:105–110` allocates temporary categorical-weight vectors in `_pick_fired_rx`. Reusable scratch storage could eliminate these allocations during event recording.
- `src/volterra_limits.jl:918–919` copies two state vectors inside the predictor-corrector loop. Preallocated left-limit buffers could reduce allocation pressure over long time grids.

Neither observation contributes to the correctness counts.

**Audit disposition:** Five high-severity findings warrant priority regression tests, especially A-H3 and A-H4, which silently corrupt stochastic reaction selection. No repository changes were made.