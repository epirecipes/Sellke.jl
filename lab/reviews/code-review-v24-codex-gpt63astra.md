## Summary

**Round 24 audit of `Sellke.jl` at `b61ab69` identified 38 reproducible findings.**

I reviewed the complete Round 23 diff across all 30 changed files in `src/` and `ext/`, and read all 16 assigned Slice A files in full. Every finding below has a live Julia 1.13.4 reproducer.

| Severity | Count |
|---|---:|
| Critical | 0 |
| High | 10 |
| Medium | 24 |
| Low | 3 |
| Doc | 1 |
| **Total** | **38** |

The most consequential findings are incorrect infection decisions with positive susceptibility, erroneous reinfections, silent negative population counts, a broken LogNormal converter, and incorrect Volterra dynamics with deterministic dwell times.

### Per-file audit status

The HEAD diff row includes regressions and incomplete Round 23 fixes. Findings appearing in multiple rows are counted once.

| Audited file or scope | Status |
|---|---|
| **HEAD diff — `git show b61ab69 -- src ext`** | A-H1–H4, A-H7–H10, A-M1–M2, A-M5, A-M8, A-M14–M19, A-L1–L2 |
| `ext/SellkeGraphsExt.jl` | CLEAN |
| `ext/SellkeJumpProcessesExt.jl` | CLEAN |
| `ext/SellkeOrdinaryDiffEqExt.jl` | CLEAN* |
| `ext/SellkePDMPExt.jl` | CLEAN* |
| `ext/SellkePhylodynamicsExt.jl` | CLEAN* |
| `ext/SellkeQuadGKExt.jl` | CLEAN |
| `ext/SellkeReproductiveNumbersExt.jl` | CLEAN* |
| `src/Sellke.jl` | CLEAN |
| `src/convert.jl` | A-H1, A-H2, A-M2, A-M3, A-L1, A-D1 |
| `src/deterministic.jl` | A-M21, A-L3 |
| `src/discrete_methods.jl` | A-M9–M13 |
| `src/lowrank_epn.jl` | A-H6–H8, A-M20, A-L2 |
| `src/plotting.jl` | CLEAN |
| `src/tree.jl` | A-M8 |
| `src/volterra_limits.jl` | A-H5, A-M4, A-M22 |
| `src/waning.jl` | A-M5–M7, A-M22–M24 |

`CLEAN` means no confirmed correctness defect was found. The four starred extensions received complete source review, but their optional solver or package dependencies were unavailable for full runtime testing. Graphs, JumpProcesses and QuadGK received runtime checks. I used targeted reproductions rather than running the complete package test suite.

No repository files were modified.

## Findings

### Reproduction setup

Run the following examples from `/Users/sdwfrost/Projects/sellke` using `/Users/sdwfrost/.juliaup/bin/julia --project=.`. Each example assumes these imports.

```julia
using Sellke, Distributions, SciMLBase
```

For the two ForwardDiff findings, also load the installed transitive dependency.

```julia
F = Base.require(Base.PkgId(
    Base.UUID("f6369f11-7733-5829-9624-2563aa707210"),
    "ForwardDiff"))
```

Several examples reuse this small SIR fixture.

```julia
sir = @sellke_network begin
    β * I, S --> I
    ~ Dirac(10.0), I --> R
end
p = SellkeProblem(sir, [:S=>1,:I=>1,:R=>0],
                  (0.,10.), [:β=>1.])
```

The outputs below are observed results, with irrelevant fields and stack traces omitted.

### Critical

No confirmed critical findings.

### High

#### A-H1 — Round 23 breaks LogNormal Erlang approximation

**`src/convert.jl:243–245, 398–399`** · `_dist_cv2_safe`, `_analyze_compartment_expansion`

```julia
r = @sellke_network begin
    ~ LogNormal(0.,1.), I --> R
end
q = SellkeProblem(r, [:I=>1,:R=>0], (0.,1.), [])
to_ode_problem(q; approximate=:erlang)
```

**Observed**

```text
MethodError: no method matching scale(::LogNormal{Float64})
```

**Expected** A one-stage Erlang approximation with rate approximately `0.6065306597126334`.

The newly introduced distribution-specific CV calculation calls `Distributions.scale(d)`, which is unavailable for LogNormal in Distributions 0.25.136.

**Fix** Read the log-scale parameter through `d.σ` or `Distributions.params(d)[2]`.

---

#### A-H2 — Chain-binomial stoichiometry silently wraps into negative populations

**`src/convert.jl:2293–2304`** · `_chain_binomial_step!`

```julia
r = @sellke_network begin
    1., A --> B
end
q = SellkeProblem(r, [:A=>1,:B=>typemax(Int)],
                  (0.,1.), [])
d = to_discrete_problem(q; hazard_mode=:probability)
s = solve(d, SellkeChainBinomial())
@show s.u s.retcode
```

**Observed**

```text
s.u = [[1, 9223372036854775807],
       [0, -9223372036854775808]]
s.retcode = SciMLBase.ReturnCode.Success
```

**Expected** An overflow exception before committing the invalid state.

Round 23's checked stoichiometry fix omitted the aggregate chain-binomial update. Both `dn * c` and the subsequent addition use unchecked `Int` arithmetic.

**Fix** Accumulate simultaneous stoichiometric changes in widened integer arithmetic and range-check each resulting compartment before conversion to `Int`.

---

#### A-H3 — Global network mixing still treats positive subnormal susceptibility as immunity

**`src/solvers/network.jl:554–571, 660–669`** · `_simulate_network_graph`

```julia
r = @sellke_network begin
    @species S(t) [susceptibility = Dirac(1e-310)]
    β * I, S --> I
    ~ Dirac(1000.), I --> R
end
q = SellkeProblem(r, [:S=>1,:I=>1,:R=>0],
                  (0.,1000.), [:β=>1.])

for c in (MultiLayer(2, []; β_global=1e308),
          NetworkContact(2, [[(2,5e307)],
                             Tuple{Int,Float64}[]]))
    s = solve(q, SellkeNetwork(c; initial_infected=[1]);
              noise=SellkeNoise(1,1))
    @show s.t s[:S] s.retcode
end
```

**Observed**

```text
[0.0, 1000.0]                    [1, 1]     Success
[0.0, 83.42072335625345, 1000.0] [1, 0, 0]  Success
```

**Expected** Both configurations infect node 2 at approximately `83.42072335625345`. They have the same effective hazard of `0.005` and the same threshold draw.

The new overflow-aware node calculation handles local edges. The global-only heap still stores `Q[i] = Inf` and rejects its top whenever `isfinite(q_top)` is false.

**Fix** Extend the scaled threshold representation and crossing calculation to global-only susceptible nodes.

---

#### A-H4 — Overflow thresholds incorrectly credit exposure from before re-entry

**`src/solvers/individual.jl:1105–1114, 1637–1646`** · `_insert_reentrant!`, `_individual_inner_loop!`  
**`src/solvers/discrete.jl:1527–1546`** · `_discrete_wellmixed_inner_loop!`

```julia
r = @sellke_network begin
    @species S(t) [susceptibility = Dirac(1e-310)]
    β * I, S --> I
    ~ Dirac(1000.), I --> S
end
q = SellkeProblem(r, [:S=>1,:I=>1],
                  (0.,1001.), [:β=>2e307])

n = SellkeNoise(4,1)
@show draw_exp(n,LANE_REENTRY,1,0,2)

for a in (SellkeIndividual(), SellkeDiscrete(1.))
    s = solve(q,a; seed=4)
    @show s.t[end-3:end] s[:S][end-3:end]
end
```

**Observed**

```text
Re-entry threshold = 0.32304602696182355

Individual
[681.962320857346, 1000.0, 1000.0, 1001.0]
[0, 1, 0, 0]

Discrete
[998.0, 999.0, 1000.0, 1001.0]
[0, 0, 1, 0]
```

**Expected** Both solutions end with `S=1`. The re-entering individual can accumulate approximately `0.002` exposure between recovery and the horizon, far below its fresh threshold.

The overflow heap stores only `(raw_draw, α)`. Both solvers compare it against scaled cumulative pressure that includes exposure preceding the agent's re-entry.

**Fix** Store the scaled pressure baseline at insertion and compare against the increment since that baseline. Include that baseline in overflow-heap ordering.

---

#### A-H5 — Volterra FLLN generates infections before an infectious donor exists

**`src/volterra_limits.jl:825–836, 844–867`** · `_solve_volterra_flln`

```julia
r = @sellke_network begin
    β * I, S --> E
    ~ Dirac(1.), E --> I
    ~ Dirac(1.), I --> R
end
q = SellkeProblem(r, [:S=>100,:E=>1,:I=>0,:R=>0],
                  (0.,1.), [:β=>1.])
v = to_volterra_flln(q; dt=.1)
@show v[:S][end-1:end] v[:I][end-1:end]
```

**Observed**

```text
S = [100.0, 95.1229424500714]
I = [0.0, 1.0]
```

**Expected** `S = [100.0,100.0]`. The first infectious individual appears exactly at the terminal time, after zero accumulated infectious exposure.

The predictor-corrector averages the post-jump endpoint donor population into the preceding interval. The existing right-endpoint exclusion protects susceptible inflow but does not protect the infectious donor contribution.

**Fix** Use left-limit donor counts for the within-interval hazard correction. Apply deterministic endpoint transfers after integrating that interval's exposure.

---

#### A-H6 — Low-rank simulation creates instantaneous infections and NaN hazards

**`src/lowrank_epn.jl:267–268, 375–387, 424–448, 477–480, 493–496`** · `simulate_lowrank`

```julia
lr = LowRankContact(
    reshape([1e308,0.,1e-308],3,1),
    reshape([1e308,1e308,0.],3,1))

for mode in (:single_threshold,:channel_exact)
    s = simulate_lowrank(lr,[1,2],Dirac(1e-4),
                         (0.,1.); mode)
    @show s.final_size s.infection_times s.H s.retcode
end
```

**Observed for both modes**

```text
final_size = 1
infection_times = [0.0, 0.0, 0.0]
H = [NaN]
retcode = Success
```

**Expected** Zero secondary infections, `infection_times[3] = Inf`, and `H ≈ [2e304]`.

The susceptible's true total exposure is approximately `0.0002`. Its observed thresholds are `1.0198917386909003` and `1.1089413697714434` in the two modes.

The sum of active loading weights overflows before the existing safe-product machinery runs. This produces a zero crossing time followed by `Inf * 0`.

**Fix** Maintain active loadings and cumulative channel pressure as mantissa/exponent pairs, including their update and recomputation paths.

---

#### A-H7 — Correlated-trait final size interprets overflowed pressure as certain infection

**`src/lowrank_epn.jl:814–838`** · `final_size_correlated_traits`

```julia
tr = GaussianCopulaTraits(Dirac(1e-320),Dirac(10.),0.)
d = Dirac(1.)

a = final_size_correlated_traits(tr,1,1,1e308,d)
b = simulate_correlated_traits(tr,1,1,1e308,d,(0.,2.))
@show a.final_size a.total_hazard b.final_size
```

**Observed**

```text
a.final_size = 1
a.total_hazard = Inf
b.final_size = 0
```

**Expected** Both final sizes equal zero. The founder's susceptibility-adjusted exposure is approximately `5e-12`, below the threshold `0.8202903851367154`.

The scalar pressure exceeds Float64 range. The explicit `isinf(H)` branch subsequently treats every positive susceptibility as crossing.

**Fix** Preserve the pressure exponent until applying the individual's susceptibility. Saturation of the reported scalar hazard must remain separate from the crossing decision.

---

#### A-H8 — Correlated-trait simulation rescaling erases a positive susceptibility

**`src/lowrank_epn.jl:883–909`** · `simulate_correlated_traits`

```julia
tr = DiscreteTraitMixture([.5,.5],
                          [1e-200,1e308],[1.,1.])
n = SellkeNoise(6,1)
d = Dirac(1e201)

a = final_size_correlated_traits(tr,1,1,2.,d; noise=n)
b = simulate_correlated_traits(tr,1,1,2.,d,
                               (0.,2e201); noise=n)
@show a.A a.final_size b.final_size b.H
```

**Observed**

```text
a.A = [1.0e-200, 1.0e308]
a.final_size = 1
b.final_size = 0
b.H = [Inf]
```

**Expected** One secondary infection and a finite cumulative hazard of approximately `2e201`. The susceptible's threshold is `0.358523236848086` against available exposure `10`.

The binary shift is computed from the largest A and B values without constraining the smallest positive entries. The small susceptibility underflows during `ldexp`.

**Fix** Include positive minima when selecting both shifts. Fall back to exponent-aware factors when a single column shift cannot preserve the entire range.

---

#### A-H9 — Competing-clock Pareto tail calculation loses more than 99% of a finite mean

**`src/distributions.jl:1938–1967`** · `surrogate_rates_competing`

```julia
d = 1. + Pareto(1.00001,1.)
z = surrogate_rates_competing(
    UnivariateDistribution[d,Dirac(Inf)])
@show mean(d) z.mean_min z.rates
```

**Observed**

```text
mean(d) = 100001.99999934487
z.mean_min = 709.354891158747
z.rates = [0.0014097315919912496, 0.0]
```

**Expected** `mean_min = 100001.99999934487`, with first rate approximately `9.999800004e-6`.

A never-firing competitor cannot change the minimum distribution. The new Pareto power substitution materializes `t_hi * u^(-1/(α-1))` and returns zero when that overflows. Shifted Pareto distributions bypass the plain-Pareto analytical shortcut.

**Fix** Remove never-firing clocks before single-effective-clock dispatch. Evaluate the general transformed tail in log-time coordinates without materializing unrepresentable times.

---

#### A-H10 — Hybrid inversion silently misses overflowed positive susceptibility thresholds

**`src/solvers/hybrid.jl:2871–2879, 2958–2965, 3044–3053`** · `_hybrid_inner_loop!`

```julia
r = @sellke_network begin
    @species S(t) [susceptibility = Dirac(1e-310)]
    β * I, S --> I
    ~ Dirac(1000.), I --> R
end
q = SellkeProblem(r, [:S=>1,:I=>1,:R=>0],
                  (0.,1000.), [:β=>1e307])

for a in (SellkeIndividual(),
          SellkeHybrid(QuadratureInversion(
              breakpoints=collect(1.:999.))),
          SellkeHybrid(AnalyticInversion(
              (u,g,a,b)->1e307*(b-a))))
    s = solve(q,a; seed=1)
    @show s.t s[:S] s.retcode
end
```

**Observed**

```text
Individual   [0.0, 145.8790721189128, 1000.0]  [1,0,0]  Success
Quadrature   [0.0, 1000.0]                     [1,1]    Success
Analytic     [0.0, 1000.0]                     [1,1]    Success
```

**Expected** All three configurations infect the susceptible at approximately `145.8790721189128`.

Both hybrid inversion branches skip nonfinite normalized thresholds without consulting the overflow heap introduced for heterogeneous susceptibility. The calendar backend also returned `Failure` at time zero on this model.

**Fix** Share the scaled threshold comparison and residual-pressure representation across the supported hybrid inversion backends.

### Medium

#### A-M1 — Calendar inversion accepts a crossing with only half the required exposure

**`src/solvers/hybrid.jl:2096–2136`** · `_step_calendar_time!`

```julia
r = @sellke_network begin
    β * I, S --> I, [threshold=Dirac(2e-322)]
    ~ Dirac(10.), I --> R
end
q = SellkeProblem(r, [:S=>1,:I=>1,:R=>0],
                  (0.,1.), [:β=>1e-322])

for a in (SellkeIndividual(),
          SellkeHybrid(CalendarTimeInversion()))
    s = solve(q,a; seed=1)
    @show s.t s[:S] s.retcode
end
```

**Observed**

```text
Individual  [0.0,1.0]  [1,1]  Success
Calendar    [0.0,1.0]  [1,0]  Success
```

**Expected** Both retain the susceptible. The horizon provides approximately half the threshold.

The new endpoint allowance `64 * eps(rq)` exceeds the entire threshold in the subnormal regime. The code then promotes the incomplete exposure to the threshold.

**Fix** Require a genuinely small relative discrepancy before snapping. For very small pressure, normalize before comparing or refine the integration.

---

#### A-M2 — Nearly deterministic Weibull is approximated by an exponential

**`src/convert.jl:238–242, 276–284`** · `_dist_cv2_safe`, `_moment_matched_erlang`

```julia
@show Sellke._moment_matched_erlang(Weibull(1e16))
```

**Observed**

```text
(k = 1, rate = 1.0, exact = false)
```

**Expected** `k=50`, the default stage cap, and rate approximately `50`.

The log-gamma difference becomes negative because `1 + 1/α` rounds to one while the second argument rounds differently. Negative CV² selects the one-stage fallback.

**Fix** Use the large-shape expansion beginning with `π²/(6α²)` for the Weibull squared coefficient of variation.

---

#### A-M3 — Equilibrium Erlang expansion loses a stage when competing rates overflow

**`src/convert.jl:1309–1325`** · `_lower_to_markov_system_impl`

```julia
r = @sellke_network begin
    ~ Gamma(2,1e-308), I --> R
    δ, I --> D
end
q = SellkeProblem(r, [:I=>3,:R=>0,:D=>0],
                  (0.,1.), [:δ=>1e308];
                  initial_condition=:equilibrium)
z = Sellke._lower_to_markov_system(
    q; expand_erlang=true, for_fluid=true)
@show z.u0_vec
```

**Observed** `[3.0,0.0,0.0,0.0]`

**Expected** `[2.0,1.0,0.0,0.0]`.

The stationary ratio `r/(r+μ_ext)` evaluates to zero following denominator overflow. The correct ratio is `0.5`.

**Fix** Normalize the rates by their maximum before computing the ratio, including the sum over multiple competing exits.

---

#### A-M4 — Volterra FCLT freezes late-cohort fluctuations

**`src/volterra_limits.jl:1038–1053, 1273–1279`** · `to_volterra_fclt`

```julia
r = @sellke_network begin
    ~ Exponential(1.), I --> R
end
q = SellkeProblem(r, [:I=>10^16,:R=>0], (0.,34.), [])
z = to_volterra_fclt(q; dt=1., n_paths=2000)
@show z.flln[:I][end-2:end] z[:I].sd[end-2:end]
```

**Observed**

```text
means = [126.64165549094176, 46.58886145103398,
         17.13908431542013]
sd    = [11.476594889967656, 6.792955177900987,
         6.792955177900987]
```

**Expected** The terminal standard deviation is approximately `4.14`, from `sqrt(10^16 * exp(-34) * (1-exp(-34)))`.

The `sp_i > 1e-14` and `sp_m > 1e-14` cutoffs set conditional exit probabilities to zero for surviving cohorts of meaningful absolute size. Existing deviations then persist unchanged.

**Fix** Calculate conditional probabilities whenever survival is positive and use stable interval probabilities for tiny survival values.

---

#### A-M5 — Waning FLLN evaluates susceptibility at a different age from its saved grid

**`src/waning.jl:1014–1019, 1060–1063`** · `waning_flln`

```julia
w = CallableWaning(a->Float64(a>0.3))
z = waning_flln(0.,Dirac(1.),w,(0.,1.);
                S0=0.,I0=0.,R0_init=1.,dt=.1)
@show z.t[4] z.S_eff[4] w(z.t[4])
```

**Observed**

```text
z.t[4] = 0.3
z.S_eff[4] = 1.0
w(z.t[4]) = 0.0
```

**Expected** `S_eff[4] = 0.0`.

Round 23 introduced a precise age grid, but the initial recovered cohort and effective susceptibility calculation still use `n*h`, which evaluates to `0.30000000000000004`.

**Fix** Use `age_edge(n)` consistently for the initial cohort, recovered bins and interval integrals.

---

#### A-M6 — Positive subnormal waning speed breaks a constant-susceptibility simulation

**`src/waning.jl:395–410`** · `simulate_waning`, nested `hazard_inc`

```julia
for sp in (1.,1e-310)
    z = simulate_waning(
        0,1,2.,Dirac(10.),CallableWaning(a->1.),
        (0.,1.); R0_init=1,waning_rate_dist=Dirac(sp))
    @show z.t z.total_infections
end
```

**Observed**

```text
sp = 1.0       → [0.0,1.0], 0 infections
sp = 1.0e-310  → Roots.ConvergenceFailed("Algorithm failed to converge")
```

**Expected** Identical trajectories. The susceptibility is constant, and the reinfection threshold `1.625403307232536` exceeds the total exposure of one.

The expression `(λ_const * boost / sp) * integral` overflows before the small integral cancels the speed factor.

**Fix** Integrate over calendar time or evaluate the normalized average susceptibility before multiplying by elapsed time and force of infection.

---

#### A-M7 — Waning MaxIters can return an empty trajectory after processing events

**`src/waning.jl:661–704`** · `simulate_waning`

```julia
for grid in (nothing,[2.],[0.,2.])
    s = simulate_waning(
        0,2,0.,Dirac(1.),ExponentialWaning(1.),
        (0.,2.); maxevents=1,saveat=grid)
    @show s.t s.I s.retcode
end
```

**Observed**

```text
nothing   → [0.0,1.0]  [2,1]  MaxIters
[2.0]     → Float64[]  Int64[] MaxIters
[0.,2.]   → [0.0]      [2]    MaxIters
```

**Expected** The final valid state at `t=1`, with `I=1` and `R=1`, remains available on early termination, consistent with the package's Round 23 MaxIters handling.

The recovery loop processes the first event, hits the cap at the tied second event and exits without appending the last valid state when a save grid is active.

**Fix** Append or update the last valid timestamp and state on MaxIters, without flushing future grid points.

---

#### A-M8 — Fenwick sampling is biased for equal subnormal weights

**`src/tree.jl:166–186, 208–214`** · `_fenwick_sample`

```julia
f = Sellke._FenwickPool()
for i in 1:2
    Sellke._fenwick_insert!(f,i,nextfloat(0.))
end
@show Sellke._fenwick_sample(f,0.6)
```

**Observed** `1`

**Expected** `2`. The equal-weight cumulative boundary is `0.5`.

The new tiny-total rescaling guard only runs when `scale_exp != 0`. An initially unscaled subnormal pool bypasses it. Multiplication of the total by `0.6` then rounds down to the first weight.

**Fix** Rescale any positive subnormal root total before computing the target, regardless of the current scale exponent.

---

#### A-M9 — Exact discrete oracle drops a representable escape probability

**`src/discrete_methods.jl:132–148`** · `build_discrete_sir_oracle`

```julia
o = build_discrete_sir_oracle(1,1,80.,0.)
@show o.P[o.initial_index,o.initial_index] exp(-40.)
```

**Observed**

```text
0.0
4.248354255291589e-18
```

**Expected** The diagonal transition probability equals `4.248354255291589e-18`.

The infection probability `-expm1(-40)` rounds to exactly one. Constructing the binomial PMF exclusively from that value discards the representable escape probability.

**Fix** Evaluate the complementary binomial distribution for large hazards, reversing the count and derivative sign appropriately.

---

#### A-M10 — Boundary gradient overflows despite a finite exact derivative

**`src/discrete_methods.jl:245–249, 258–263`** · `discrete_boundary_gradient`

```julia
z = discrete_boundary_gradient([.5],[1e308],[1.,0.])
@show z.value z.gradient
```

**Observed** `value = 0.5`, `gradient = Inf`.

**Expected** `gradient = 1e308`.

The derivative of cumulative hazard overflows in `dp/(1-p)` before multiplication by survival.

**Fix** Propagate survival and its derivative directly using the product recurrence, avoiding the intermediate hazard derivative in the boundary contribution.

---

#### A-M11 — Score estimator returns an infinite gradient for a constant objective

**`src/discrete_methods.jl:329–337`** · `discrete_score_gradient`

```julia
@show discrete_score_gradient(
    1,1,1.,0.,1; f=x->1e308,n_replicates=3)
```

**Observed**

```text
E[f]=1.0e308±0.0, ∂E[f]/∂θ=-Inf±NaN
```

**Expected** Exactly zero gradient and zero gradient standard error under the leave-one-out baseline.

`sum(vals)` overflows while constructing the baseline, even though every leave-one-out mean is representable.

**Fix** Compute the baseline from scaled or centered objective values. Constant objectives should cancel exactly.

---

#### A-M12 — Weak derivative estimator overflows before applying the payoff difference

**`src/discrete_methods.jl:403–409, 424–429, 464`** · `discrete_weak_derivative_gradient`

```julia
@show discrete_weak_derivative_gradient(
    0,2,0.,0.,1; param=:γ,dt=1e308,
    f=x->0.25*x[3],n_replicates=2)
```

**Observed**

```text
∂E[f]/∂θ=Inf±NaN
```

**Expected** `5e307`, with zero sampling variance in this one-step boundary example.

The fork weight `2 * 1e308` overflows before multiplication by the objective difference `0.25`.

**Fix** Normalize fork weights for sampling and retain their common exponent until applying the payoff difference.

---

#### A-M13 — Competing-exit categorical routing is biased by subnormal rounding

**`src/discrete_methods.jl:523–539`** · `discrete_competing_exit`

```julia
m = nextfloat(0.)
@show discrete_competing_exit([m,m],m,0.4)
```

**Observed**

```text
(exited=true, dest=2, residual=0.0, h_tot=1.0e-323)
```

**Expected** `dest=1`.

For two equal probabilities, `0.4` lies strictly inside the first category. The unnormalized target rounds up to the first cumulative weight, and the strict comparison selects the second category.

**Fix** Normalize probabilities by their maximum or compare the uniform against a normalized cumulative share.

---

#### A-M14 — Weibull mean/CV conversion returns infinite shape for finite representable input

**`src/distributions.jl:242–251, 274–281`** · `weibull_mean_cv`

```julia
@show weibull_mean_cv(1.,1e-200)
```

**Observed** `Weibull(Inf, 1.0)`

**Expected** Shape approximately `1.282549830161864e200`, with scale approximately one.

The newly introduced small-CV expansion still evaluates `cv * cv`, which underflows to zero.

**Fix** Express the leading term as `cv / sqrt(ζ2)` and apply corrections without requiring a representable squared CV. Apply the same treatment to the generic AD branch.

---

#### A-M15 — Gamma and Tweedie Laplace derivatives produce infinite ForwardDiff tangents

**`src/laplace.jl:499–504, 521–526`** · `survival_laplace_deriv`

```julia
@show F.derivative(
    x->survival_laplace_deriv(
        GammaFrailty(1.;mean_a=x),1.),1e-310)

@show F.derivative(
    x->survival_laplace_deriv(
        TweedieFrailty(.5,1.;mean_active=x),1.),1e-310)
```

**Observed**

```text
-Inf
-Inf
```

**Expected** Approximately `-1.0` and `-0.5`, respectively.

The new log-domain expression differentiates `log(x)` at a positive subnormal value. The tangent overflows before exponentiation can cancel the singularity.

**Fix** Select the direct multiplicative expression for small positive means. Retain the logarithmic expression where its scaling is necessary.

---

#### A-M16 — `_safe_scaled_div` still overflows a finite denominator derivative

**`src/dsl.jl:109–118`** · `_safe_scaled_div`

```julia
@show F.derivative(
    x->Sellke._safe_scaled_div(1e-200,x,0.),1e-250)
```

**Observed** `-Inf`

**Expected** Approximately `-1e300`, from `-a/b²`.

The capped denominator normalization still evaluates an overflowing reciprocal tangent before incorporating the small numerator.

**Fix** Normalize numerator and denominator together or propagate the quotient derivative using the already-scaled quotient.

This reproduction uses a strictly positive primal value and is independent of zero-valued Dual comparison semantics.

---

#### A-M17 — Exact intervention summation loses a subnormal baseline after cancellation

**`src/interventions.jl:464–479, 623–627`** · `_exact_sum_f64`, `_apply_param_atoms_to_value`

```julia
M = 1e308
a = [add_param(:β,x;during=(1.,2.))
     for x in [M,M,-M,-M]]
@show compile_interventions(
    InterventionProgram(a),Dict(:β=>1e-310))
```

**Observed**

```text
ScheduledIntervention(1.0, [:β => 0.0], ...)
ScheduledIntervention(2.0, [:β => 1.0e-310], ...)
```

**Expected** The parameter remains `1e-310` throughout because the four additions cancel exactly.

The fallback summation shifts every value downward by 64 binary exponents. That shift erases the baseline before cancellation of the large summands.

**Fix** Retain discarded low-exponent terms separately during the overflow retry, or use an exponent-binned exact accumulator.

---

#### A-M18 — One-sided prior transformation cannot round-trip a finite parameter

**`src/inference_ncp.jl:636–649, 718–723`** · `_to_unconstrained`, `_from_unconstrained`

```julia
b = Sellke._PriorBijection(-1e308,Inf)
η = Sellke._to_unconstrained(b,1e308)
@show η Sellke._from_unconstrained(b,η)
```

**Observed** The inverse returns `(Inf,-Inf)`.

**Expected** A parameter approximately `1e308` and finite log-Jacobian approximately `709.889355822726`.

Round 23 protects the forward difference using half-scaled operands. The inverse still materializes `exp(η)` before combining it with a large opposite-signed bound.

**Fix** Use the symmetric half-scaled inverse when direct exponentiation overflows, and preserve the finite log-Jacobian when the reconstructed parameter is finite.

---

#### A-M19 — Weibull dwell likelihood ratio overflows before taking a fractional power

**`src/rare_events.jl:283–292`** · `_log_dwell_lr`

```julia
@show Sellke._log_dwell_lr(
    Weibull(.5,1e-310),Weibull(.5,2e-310),1.)

@show Float64(log(big"2")/2 -
              sqrt(1/big(1e-310)) +
              sqrt(1/big(2e-310)))
```

**Observed**

```text
-Inf
-2.9289321881345293e154
```

**Expected** The finite second value, independently evaluated using `BigFloat`.

Both `x/θ` ratios overflow before the square root implicit in the Weibull power is applied.

**Fix** Compute powers using `exp(α * (log(x)-log(θ)))`, retaining the stable `expm1` difference formulation.

---

#### A-M20 — MultiLayer EPN construction loses globally transmitted edges

**`src/lowrank_epn.jl:1090–1095`** · `build_epn`  
**`src/solvers/network.jl:1468–1475`** · `_multilayer_to_network`

```julia
ml = MultiLayer(2,[]; β_global=nextfloat(0.))
@show build_epn(ml,Dirac(1e308); β=1e308)
```

**Observed**

```text
EpidemicPercolationNetwork(N=2, directed_edges=0,
                           mean_out_deg=0.0)
```

**Expected** Both directed edges. Each edge has integrated hazard approximately `2.47e292`, giving transmission probability indistinguishable from one.

The global contact weight is divided by `N` before incorporating the outer transmission multiplier and dwell time. The intermediate weight rounds to zero.

**Fix** Carry the global intensity and population denominator separately into EPN hazard evaluation, or combine them using exponent-scaled arithmetic.

---

#### A-M21 — QMC ensemble reports a zero-width confidence interval around an incorrect mean

**`src/deterministic.jl:399–414, 441–449`** · `qmc_ensemble`

Using the common SIR fixture:

```julia
z = qmc_ensemble(
    p,s->(-1e30,3.,1e30)[s.noise.replicate],
    6; n_shifts=2)
@show z.values z.shift_means z.mean z.ci95
```

**Observed**

```text
values = [-1e30,3.0,1e30,-1e30,3.0,1e30]
shift_means = [0.0,0.0]
mean = 0.0
ci95 = (0.0,0.0)
```

**Expected** Each shift mean is exactly one, so the ensemble mean is one and the interval is `(1.0,1.0)`.

Maximum-magnitude scaling prevents overflow but retains catastrophic cancellation when summing mixed-sign summaries.

**Fix** Apply compensated or expansion-based summation to the scaled values in both mean helpers.

---

#### A-M22 — Volterra and waning recovery kernels erase a representable expected recovery

**`src/volterra_limits.jl:350–365`** · `_build_auto_volterra_kernel`  
**`src/waning.jl:975–982, 1043–1046`** · `waning_flln`

```julia
r = @sellke_network begin
    ~ Exponential(1e18), I --> R
end
q = SellkeProblem(r, [:I=>10^18,:R=>0], (0.,1.), [])
v = to_volterra_flln(q;dt=1.)

w = waning_flln(
    0.,Exponential(1e18),ExponentialWaning(1.),
    (0.,1.); S0=0.,I0=1e18,R0_init=0.,dt=1.)

@show v[:R] w.R_waning
```

**Observed**

```text
v[:R] = [0.0,0.0]
w.R_waning = [0.0,0.0]
```

**Expected** Both terminal recovered counts are approximately one, from `1e18 * (-expm1(-1e-18))`.

Subtracting two survival probabilities that independently round to one destroys the small positive interval probability before multiplication by the cohort size.

**Fix** Compute interval mass using a stable CDF difference or a log-survival ratio with `expm1`, choosing the appropriate tail.

---

#### A-M23 — Waning FLLN destroys surviving recovered mass at high exposure

**`src/waning.jl:1015–1019, 1022–1036`** · `waning_flln`

```julia
z = waning_flln(
    80.,Dirac(10.),CallableWaning(a->1.),
    (0.,1.); S0=0.,I0=1.,R0_init=1.,dt=1.)
@show z.R_waning z.foi
```

**Observed**

```text
R_waning = [1.0,0.0]
foi = [40.0,80.0]
```

**Expected** Under the implemented frozen-hazard step, the terminal recovered mass is `exp(-40) = 4.248354255291589e-18`.

The initial recovered cohort loses mass through `r_init_cur -= inf_init`. The depleted fraction rounds to one despite the surviving fraction being representable. The recovered age bins use the same subtraction.

**Fix** Update surviving mass directly with `r * exp(-rate)` and calculate incident infections separately with `-expm1(-rate)`, following the existing naive-susceptible update.

---

#### A-M24 — Waning curves lose finite values through intermediate underflow and overflow

**`src/waning.jl:38–39, 59–67, 144–152`** · `ExponentialWaning`, `HillWaning`, `_exp_waning_span`

```julia
@show ExponentialWaning(
    1e-200;max_sus=1e300)(1e-150)

@show HillWaning(
    1e200,2.;max_sus=1e300)(1.)

w = ExponentialWaning(1e-100;max_sus=1e308)
@show Sellke._waning_interval_integral(w,0.,10.)
```

**Observed**

```text
0.0
0.0
Inf
```

**Expected**, respectively, approximately `1e-50`, `1e-100`, and `5e209`.

The pointwise formulas lose tiny intermediate products before multiplying by `max_sus`. The integral's small-argument expansion forms `max_sus * du` before applying its small attenuation factor.

**Fix** Combine the scale and small factors using exponent-aware multiplication. Use a log-domain Hill evaluation when the unscaled power underflows.

### Low

#### A-L1 — Stored unsupported chain-binomial keywords are silently ignored

**`src/convert.jl:2552–2569`** · `SciMLBase.solve(::DiscreteProblem, ::SellkeChainBinomial)`

```julia
r = @sellke_network begin
    1., A --> B
end
q = SellkeProblem(r,[:A=>1,:B=>0],(0.,3.),[])
d = to_discrete_problem(
    q; hazard_mode=:probability,maxiters=1)

@show solve(d,SellkeChainBinomial()).t
solve(d,SellkeChainBinomial();maxiters=1)
```

**Observed**

```text
[0.0,1.0,2.0,3.0]
ArgumentError: Unsupported keyword argument `:maxiters` ...
```

**Expected** Consistent rejection of the unsupported keyword in both paths.

Round 23 validates explicit solve keywords but only checks selected keys stored in `dprob.kwargs`.

**Fix** Validate stored problem keywords against the supported internal and public keyword set as well.

---

#### A-L2 — Empirical correlated-trait product mean underflows unnecessarily

**`src/lowrank_epn.jl:765–767`** · `draw_correlated_traits`

```julia
tr = DiscreteTraitMixture(
    [1.],[nextfloat(0.)],[1.])
@show draw_correlated_traits(tr,3)
```

**Observed**

```text
A = [5.0e-324,5.0e-324,5.0e-324]
B = [1.0,1.0,1.0]
emp_eab = 0.0
```

**Expected** `emp_eab = 5.0e-324`.

Each product is divided by three before summation. Every contribution individually rounds to zero.

**Fix** Accumulate scaled products first and divide the resulting sum once.

---

#### A-L3 — Continuum solver rejects a positive population after integer overflow

**`src/deterministic.jl:231–235`** · `continuum_sellke`

Using the common SIR fixture:

```julia
q = remake(p;u0=[:S=>typemax(Int),:I=>1,:R=>0])
continuum_sellke(q;dt=1.)
```

**Observed**

```text
ArgumentError: Total population N must be > 0.
```

**Expected** A positive population of `2^63`, representable in the deterministic solver's Float64 arithmetic.

The population is summed in machine integers before conversion to Float64.

**Fix** Convert each summand before accumulation or use a widened integer accumulator.

### Doc

#### A-D1 — `can_convert` documentation overstates approximate-conversion discovery

**`src/convert.jl:117–143, 876–882`** · `can_convert`, `convertible_types`

Using the common SIR fixture:

```julia
@show can_convert(p,:DiscreteProblem)
@show to_discrete_problem(
    p;approximate=:markov_surrogate).u0
```

**Observed**

```text
can_convert(p,:DiscreteProblem) = false
u0 = [1,1,0]
```

**Expected under the documented interpretation** `true`, since `allow_approximate` defaults to true and an approximate constructor succeeds.

The conversion report deliberately classifies non-Erlang non-exponential dwell models as unsupported for this target, while its diagnostic recommends explicit approximation. Existing tests also assert this classification.

**Fix** Clarify that `allow_approximate=true` considers candidates already classified as approximate and does not discover every explicitly requested surrogate conversion. Alternatively, expand the discovery API and update its tests.

## Performance Inefficiencies (Non-Bug)

These observations are separate from the 38 correctness findings.

| Location | Inefficiency | Improvement direction |
|---|---|---|
| `src/lowrank_epn.jl:308–316, 555–560, 586–590` | Recovery-triggered loading reconstruction scans all `N` nodes for each rebuild, even when few infectious nodes remain. | Maintain an active infectious index set for reconstruction. |
| `src/volterra_limits.jl:1270–1281` | The FCLT path loop allocates a fresh destination fluctuation vector per autonomous compartment per timestep per path. | Allocate reusable per-compartment scratch vectors outside the path loop. |
| `src/waning.jl:384–391, 677–682` | Effective susceptibility scans the full population at each save point, and recovery removal performs a linear search of active infectives. | Track recovered indices and maintain an inverse active-infective position map. |

**Recommended repair order:** address A-H1–H4 first, followed by A-H5–H10. Those findings affect public conversion availability, population invariants, or actual infection decisions. The remaining numerical findings provide targeted regression cases for the next round.