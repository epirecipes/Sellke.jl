# Round 25 correctness audit — Slice C

**HEAD `3042319` · Julia 1.13.4 · ForwardDiff 1.5.0**

I inspected the complete `git show 3042319 -- src ext` diff and read all 11 assigned source files in full. I used targeted live Julia reproducers, without running the full test suite, modifying repository files, or consulting other Round 25 reviews.

I confirmed **69 findings**, including several incomplete Round 24 fixes.

| Severity | Count |
|---|---:|
| Critical | 0 |
| High | 13 |
| Medium | 48 |
| Low | 5 |
| Doc | 3 |
| **Total** | **69** |

The most consequential findings are lost cumulative hazard contributions, incorrect Pareto competing-risk and equilibrium-age calculations, silent replacement of conflicting dwell specifications, invalid posterior sampling under constant likelihood shifts, and a nonterminating final-size calculation.

## Per-file audit status

The HEAD row identifies findings involving changed code or incomplete Round 24 fixes. Findings spanning multiple files retain a single ID.

| Scope or file | Status |
|---|---|
| Shared HEAD diff | C-H1–H3, C-H9, C-H12, C-M1–M14, C-M18, C-M40 |
| `src/diagnostics.jl` | C-H9, C-H10, C-M13, C-M15, C-M16, C-M19, C-D1 |
| `src/distributions.jl` | C-H3–H6, C-H10, C-M10, C-M16–M23 |
| `src/experimental.jl` | C-M24 |
| `src/gradients.jl` | C-M31–M36 |
| `src/inference_ncp.jl` | C-H7, C-H8, C-M14, C-M48, C-L1 |
| `src/laplace.jl` | C-H11–H13, C-M8–M12, C-M16, C-M35, C-M40–M45, C-L5 |
| `src/noise.jl` | C-M17, C-M46, C-M47, C-L2, C-L3 |
| `src/observations.jl` | C-M25–M28 |
| `src/oracles.jl` | C-M37–M39, C-D3 |
| `src/rare_events.jl` | C-H10, C-M6, C-M29, C-L4, C-D2 |
| `src/sensitivity.jl` | C-M30, C-M31 |

No assigned file qualified as `CLEAN`.

## Reproducer setup

All reproducers below use this common setup where applicable. Underscore-prefixed functions are deliberately tested directly to isolate numerical failures.

```julia
using Sellke, Distributions, Random, LinearAlgebra

const S = Sellke
const E = S.Experimental
const F = Base.require(Base.PkgId(
    Base.UUID("f6369f11-7733-5829-9624-2563aa707210"),
    "ForwardDiff"))

rn = @sellke_network begin
    β, X + Y --> 2Y
    γ, Y --> Z
end

prob = SellkeProblem(rn,
    [:X=>1, :Y=>1, :Z=>0], (0.,1.),
    [:β=>1., :γ=>1.])

n = S.SellkeNoise(1,1)
```

Observed `VERSION == v"1.13.4"` and `Base.pkgversion(F) == v"1.5.0"`. Outputs below omit irrelevant result fields and stack frames.

---

# High-severity findings

## C-H1 — High — Exponent-scaled addition silently discards entire hazard contributions

**Files:** `src/lowrank_epn.jl:228–250`, `src/solvers/final_size.jl:1091–1093,1166–1168,1206–1209`. Other affected callers include `src/solvers/discrete.jl:2664,2701,3408`, `src/solvers/network.jl:455,495,763,1302–1306` and `src/solvers/hybrid.jl:2151,3040`.

```julia
rn2 = @sellke_network begin
    β, X + Y --> 2Y
    ~ Dirac(1e20), Y --> Z
end

for k in 1:2
    @show S.beta_interval(rn2,
        [:X=>1,:Y=>k,:Z=>0], [:β=>1.],
        0, n; param=:β)
end

@show S._lr_me_add(frexp(1e20)...,1e20,0)
@show S._lr_me_sub_nonneg(frexp(1e20)...,1e20,0)
```

**Observed:** Both intervals have upper endpoint `2.956138451423443e-20`. Both arithmetic helpers return `(0.6776263578034403,67)`, representing `1e20`.

**Expected:** The second endpoint is `1.4780692257117215e-20`. Addition should represent `2e20`, subtraction zero.

**Root cause:** The new helpers compare exponent fields before normalizing operands. Callers legitimately pass raw quantities as `(value,0)`. The 60-bit cutoff consequently treats a second `1e20` contribution as negligible.

**Fix:** Normalize both nonzero operands with `_lr_me_norm` before exponent comparison in both helpers. Preserve the existing zero and infinity handling.

## C-H2 — High — Spatial cell search misses a genuine neighbor

**File:** `src/contact.jl:309–356`.

```julia
y,z = 9.999377653002739e-6, 0.100009999377653
@show z-y
@show S.SpatialKernel(
    reshape([y,z,fill(-1e7,63)...],1,:),
    _->1.; cutoff=0.1
).network.out_neighbors[1]
```

**Observed:** Distance `0.09999999999999999`, neighbors `Tuple{Int64,Float64}[]`.

**Expected:** `[(2,1.0)]`.

**Root cause:** Round 24's subtraction of the coordinate minimum loses precision when the coordinate span is large relative to the cutoff. These two points end up two cells apart despite lying within the cutoff. The `1e-12` cell-width inflation is insufficient.

**Fix:** Account for the coordinate-span rounding bound in the cell width or neighborhood radius. Searching two cells in each direction under the existing span restriction is a straightforward conservative correction.

## C-H3 — High — Competing Pareto clocks produce severely incorrect mean holding times

**File:** `src/distributions.jl:1905–1979,2031–2059,2143–2204`.

```julia
@show S.surrogate_rates_competing(
    [Pareto(.01), Pareto(1.)]
).mean_min

@show S.surrogate_rates_competing(
    [Pareto(.01), Pareto(.01)]
)
```

**Observed:**

```text
42.365109040300084
(rates=[0.0,0.0], probs=[NaN,NaN], mean_min=Inf)
```

**Expected:** The first minimum is Pareto with shape `1.01` and scale `1`, giving mean `101`. The second pair has infinite mean and winning probabilities `[0.5,0.5]`.

**Root cause:** Quantile knots can span enormous ranges. Linear-time quadrature misses substantial mass between these knots. Round 24's analytical Pareto remainder addresses the region beyond the last knot, leaving this earlier error intact. Extreme tail arithmetic also corrupts winning probabilities.

**Fix:** For plain Pareto clocks, integrate analytically over the intervals determined by their minimum supports, including the entire final power-law interval. For wrappers, integrate in log-time with explicit tail handling.

## C-H4 — High — Equilibrium-age sampling discards most of a finite-mean Pareto tail

**File:** `src/distributions.jl:3345–3366,3406–3458,3723–3736`.

```julia
u = S.draw_uniform(n,S.LANE_INIT,1,0,1)
@show u
@show S._sample_euler_lotka_single(
    n,Pareto(1.01),0.,UInt64(1),0)
@show (1.01*(1-u))^(-100)
```

**Observed:**

```text
0.16344225122162392
42.48617723921775
2.0809899914079733e7
```

**Expected:** Approximately `2.0809899914079733e7`. For `a≥1`, the equilibrium-age survival is `a^(-0.01)/1.01`.

**Root cause:** The age table truncates or poorly resolves slowly decaying survival tails using pointwise density thresholds and a fixed 32-node rational tail panel. A small density at the boundary does not establish small remaining integrated mass.

**Fix:** Add an analytical Pareto equilibrium-age sampler. For generic distributions, certify integrated tail mass against the known finite mean before accepting the table.

## C-H5 — High — Narrow continuous competing clocks lose their entire winning probability

**File:** `src/distributions.jl:1907–1941,1962–1979,2198–2204`.

```julia
@show S.surrogate_rates_competing(
    [LogNormal(0.,1e-15), Exponential(1.)]
)
```

**Observed:**

```text
rates = [0.0, 1.5819767068693333]
probs = [0.0, 1.0]
mean_min = 0.6321205588285549
```

**Expected:** Winning probabilities approximately `[0.36787944117144233,0.6321205588285577]`.

**Root cause:** Relative knot deduplication at `1e-13` removes the quantile knots resolving the narrow lognormal. The remaining quadrature misses its density completely. Subsequent normalization conceals the missing probability.

**Fix:** Retain distinct representable quantile knots belonging to a narrow distribution, or evaluate winning probabilities in that clock's quantile coordinates. Check the total winning mass before normalization.

## C-H6 — High — Conflicting programmatic passage specifications are silently overwritten

**File:** `src/distributions.jl:4180–4188,4542–4558,4763–4804`.

```julia
rn3 = S.with_sellke(rn; exits=[
    :a=>S.PassageSpec(Dirac(2.);source=:Y,dest=:Z),
    :b=>S.PassageSpec(Dirac(3.);source=:Y,dest=:Z)
])

p3 = SellkeProblem(rn3,
    [:X=>0,:Y=>1,:Z=>0], (0.,4.),
    [:β=>1.,:γ=>1.])

@show S.solve(p3,S.SellkeIndividual();
              save_events=true).events.times
```

**Observed:** `[3.0]`.

**Expected:** An `ArgumentError` reporting duplicate specifications for the sole `Y → Z` reaction.

**Root cause:** Two unresolved symbolic tags are accepted because each independently finds a matching reaction. Compilation then assigns both to the same `passage_by_rx_pair` dictionary key, overwriting one specification.

**Fix:** Reject duplicate unresolved `(source,destination)` keys before insertion. Validate the resolved reaction identity across all submitted specifications.

## C-H7 — High — Constant likelihood shifts corrupt NCP posterior sampling

**File:** `src/inference_ncp.jl:755–784,942–944,1329–1332,1687–1691,1732–1734`.

```julia
for c in (0.,-1e20)
    r = S.ncp_elliptical_slice(
        prob, [:β=>Uniform(.5,1.)], _->c;
        n_samples=8,burnin=0,proposal_scale=4.)
    @show r.accept_rate r.mean_ess_evals
end
```

**Observed:**

```text
0.375  1.0
1.0    58.875
```

**Expected:** Identical results under the same seed. A constant likelihood always accepts the first elliptical slice proposal. Parameter moves must retain their prior and Jacobian contributions.

**Root cause:** `cur_ll + log(rand(rng))` rounds back to `cur_ll`. Strict comparison then rejects every equal-likelihood proposal. Separately, adding the prior and Jacobian to `-1e20` before subtracting posterior scores destroys both terms.

**Fix:** Compare `ll_prop-cur_ll` directly against `log(rand(rng))`. Form Metropolis ratios as separate likelihood, prior, path and Jacobian differences, including the tempered and centered variants.

## C-H8 — High — Strict Gaussian tapes alias distinct dwell coordinates

**File:** `src/inference_ncp.jl:48–68,219–227,254–281`.

```julia
g = S.GaussianSellkeNoise(collect(1.:5.),1,4;strict=true)

@show S._gaussian_coord(g,S.LANE_DWELL,2,0,1)
@show S._gaussian_coord(g,S.LANE_DWELL,1,1,1)

@show S.draw_uniform(g,S.LANE_DWELL,2,0,1)
@show S.draw_uniform(g,S.LANE_DWELL,1,1,1)
```

**Observed:** Both coordinates are `4`. Both uniforms are `0.9999683287581669`.

**Expected:** Distinct coordinates, or rejection of the unsupported founder slot under `strict=true`.

**Root cause:** The legacy constructor maps founders to odd positions without limiting their slot to the per-stage stride. A founder can therefore spill into another sub-clock's coordinate range.

**Fix:** Require `1 ≤ agent_slot ≤ stride` before adding the stage/sub-clock offset. Establish the legacy stride from explicit supported agent bounds.

## C-H9 — High — Truncated left-tail survival is reported as impossible

**File:** `src/diagnostics.jl:1073–1118,1358–1377,1533–1552`.

```julia
d = truncated(Poisson(1000.),0,1)

@show S._logccdf_ad(d,0.)
@show S._logsurv_ge_ad(d,1.)
@show S._safe_logccdf(d,0.)
@show log(1000/1001)
```

**Observed:**

```text
-Inf
-Inf
-0.0009995003331368935
-0.0009995003330834993
```

**Expected:** Both diagnostic survival functions should give approximately `-0.0009995003330835`.

**Root cause:** Round 24 repaired `_trunc_logZ_ad`, but both survival numerators still subtract untruncated log-survivals rounded to the same value.

**Fix:** Apply the same stable interval-mass calculation to numerator and denominator, respecting strict versus inclusive endpoints and using bounded log-PMF summation when necessary.

## C-H10 — High — Degenerate lognormal distributions break three independent calculations

**Files:** `src/diagnostics.jl:1156–1163`, `src/distributions.jl:1497–1526,1962–1979`, `src/rare_events.jl:227–228,297–299`.

```julia
d = LogNormal(0.,0.)

@show S._logpdf_ad(d,1.,0.)
@show S.surrogate_rates_competing(
    [d,Exponential(1.)]).probs

@show S.rare_event_final_size(
    1,1,1.,d,1;tilt=1.,n_samples=2).prob
```

**Observed:** `NaN`, `[0.0,1.0]`, `0.0`.

**Expected:** `0.0`, approximately `[0.36787944117144233,0.6321205588285577]`, and `0.3934693402873666`.

**Root cause:** `LogNormal(μ,0)` is a valid point mass at `exp(μ)`. Diagnostics divide by zero, competing risks integrate a nonexistent continuous density, and importance sampling shifts the point mass onto disjoint support.

**Fix:** Canonicalize zero-dispersion lognormals to `Dirac(exp(μ))` for atom recognition, scoring, competing risks and importance sampling. Disable location tilting for these point masses.

## C-H11 — High — Euler–Lotka returns a nonexistent subcritical growth rate

**File:** `src/laplace.jl:2363–2367,2495–2501,2525–2529,2539–2572`.

```julia
d = LogNormal()
r = S.euler_lotka_r(d,0.99999999)

@show r
@show S.dwell_laplace(d,r)
```

**Observed:** `r = -4.462603270703634e-9`, while the required transform is `Inf`.

**Expected:** `DomainError`. A lognormal infectious period has no finite positive MGF argument, so this subcritical equation has no finite negative real root.

**Root cause:** The small-argument Taylor shortcut evaluates a finite surrogate outside the transform's domain. The root finder accepts that artificial root.

**Fix:** Establish the negative-transform domain before applying any moment expansion. Reject subcritical lognormal and other known zero-MGF-radius distributions, and certify the final root against the actual transform.

## C-H12 — High — Final-size solving can hang indefinitely or return zero infections at enormous transmission

**File:** `src/laplace.jl:1346–1356,1442–1450`.

```julia
m = S.HomogeneousSusceptibility()

@show S.laplace_final_size_by_scale(m,1e308;i0=1.)

# This call requires an interrupt on the audited HEAD.
S.laplace_final_size_by_scale(m,1.79e308;i0=0.)
```

**Observed:** The first returns `(final_size=0.0,total_hazard=0.0,susceptible_final=1.0)`. The second did not terminate. I interrupted it in the bracket-shrinking loop at line 1446.

**Expected:** The first has final size `1.0` and unrepresentably large total hazard. The second has final size `1.0` and total hazard approximately `1.79e308`.

**Root cause:** An overflowing `h_bound` is treated as zero. When only the `1.01` bracket inflation overflows, both `h_max` and `lo` can become `Inf`. Multiplying `Inf` by `0.25` never makes progress.

**Fix:** Distinguish zero from overflow, saturate finite bracket expansion at `floatmax`, and solve in normalized hazard coordinates when necessary. Add explicit finite-value and progress guards.

## C-H13 — High — Renewal solver silently returns an unconverged fixed point

**File:** `src/laplace.jl:1857–1893`.

```julia
r = S.laplace_renewal_trajectory(
    S.HomogeneousSusceptibility(),
    2.,Dirac(3.),(0.,1.);dt=1.)

@show r.H
@show sum(r.I_eff)
```

**Observed:**

```text
H = [0.0, 0.048137481585698624]
sum(I_eff) = 0.0489972422596587
```

**Expected:** The solver's own one-step trapezoidal equation requires `H[end] == sum(I_eff)`. Its root is `0.06391930664335838`, obtained from `h = 0.002 - expm1(-h)`.

**Root cause:** The fixed-point iteration stops after 30 iterations and unconditionally accepts its last iterate, even when the convergence tolerance was missed by many orders of magnitude.

**Fix:** Track convergence explicitly. On failure, bracket and solve the scalar implicit equation, subdivide the step, or raise a targeted convergence error.

---

# Medium-severity findings

## Shared HEAD regressions and incomplete fixes

### C-M1 — Medium — QMC standard errors overflow despite finite answers

**File:** `src/deterministic.jl:411–435,459–465`.

```julia
v = [1.5e308,1.5e308,1.5e308,1.5e308,
     -1.5e308,-1.5e308]
@show S.qmc_ensemble(prob,_->popfirst!(v),6;n_shifts=3)
```

**Observed:** Mean `5e307`, SE `Inf`, equivalent MC SE `Inf`, variance reduction `NaN`.

**Expected:** SE `1e308`, MC SE `6.324555320336759e307`, variance reduction `0.4`.

**Cause and fix:** Line 431 reconstructs `2*max_dh` before multiplying by the square-root factor. Multiply by the bounded factor first, then restore the factor of two with `ldexp`.

### C-M2 — Medium — Weak-derivative calculation throws on a saturated hazard

**File:** `src/discrete_methods.jl:127–132,465–471`.

```julia
S.discrete_weak_derivative_gradient(
    1,1,1e20,1.,1;n_replicates=1)
```

**Observed:** `InexactError(:Int64,(Int64,-7.213475204444817e19))`.

**Expected:** A gradient rounding to zero.

**Cause and fix:** `_dm_me_exp_prod` converts the enormous negative binary exponent to `Int` before establishing representability. Return zero when the exponential decay exceeds the maximum possible compensating operand exponents.

### C-M3 — Medium — Boundary gradients overflow on opposite-sign losses

**File:** `src/discrete_methods.jl:308–313`.

```julia
@show S.discrete_boundary_gradient(
    [0.5],[0.1],[1e308,-1e308]).gradient
```

**Observed:** `Inf`. **Expected:** `2e307`.

**Cause and fix:** The loss difference overflows before multiplication by `0.1`. Evaluate a scaled difference or distribute the multiplication using exponent-safe products.

### C-M4 — Medium — Hill waning loses near-threshold discrimination

**File:** `src/waning.jl:78–90`.

```julia
@show S.HillWaning(1e100,1e16)(nextfloat(1e100))
a = 1e16*log1p(eps(1e100)/1e100)
@show inv(1+exp(-a))
```

**Observed:** `0.5`. **Expected:** `0.8746450564212727`.

**Cause and fix:** Separate logarithms of adjacent large numbers round identically. For nearby positive arguments, calculate the log ratio using `log1p((af-a50)/a50)`.

### C-M5 — Medium — Exponential waning span loses its initial-age contribution

**File:** `src/waning.jl:167–193`.

```julia
@show S._exp_waning_span(1e300,1e-200,1e-130,2e-130)
@show S._exp_waning_span(1e300,nextfloat(0.),0.,1.)
```

**Observed:** `5.000000000000001e-161`, `0.0`.

**Expected:** Approximately `1.5e-160`, `2.470328229206233e-24`.

**Cause and fix:** The underflow branch assumes `u0=0` and drops the `ω*u0` term. A separate half-product can also underflow prematurely. Accumulate the leading integral `max_sus*ω*du*(u0+du/2)` in scaled arithmetic.

### C-M6 — Medium — Weibull importance weights lose adjacent-scale differences

**File:** `src/rare_events.jl:284–296`.

```julia
@show S._log_dwell_lr(
    Weibull(1e16,1e100),
    Weibull(1e16,nextfloat(1e100)),1e100)

a = 1e16*log1p(eps(1e100)/1e100)
@show a+expm1(-a)
```

**Observed:** `0.0`. **Expected:** `1.085989822994644`.

**Cause and fix:** Round 24's log-domain expression subtracts two identical rounded scale logarithms. Use a near-unity `log1p` ratio for both the scale ratio and observation-to-scale ratios.

### C-M7 — Medium — Tiny-CV Weibull scale derivative still overflows

**File:** `src/distributions.jl:278–304`.

```julia
@show F.derivative(
    x->Distributions.scale(S.weibull_mean_cv(1.,x)),
    1e-200)
```

**Observed:** `Inf`.

**Expected:** Approximately `0.45005320754569467`, the small-CV limit `γ_E/√(π²/6)`.

**Cause and fix:** The scaled reciprocal makes the primal shape representable, but its derivative is unrepresentable. Computing the inverse shape again cannot recover the finite scale derivative. Retain the small-CV inverse-shape expansion directly and use it for `loggamma(1+inv_k)`.

### C-M8 — Medium — Gamma and Tweedie Laplace derivatives retain overflowing Dual intermediates

**File:** `src/laplace.jl:495–505,519–527`.

```julia
@show F.derivative(x->S.survival_laplace_deriv(
    S.GammaFrailty(1.;mean_a=x),1e308),1e-320)

@show F.derivative(x->S.survival_laplace_deriv(
    S.TweedieFrailty(.5,1.;mean_active=x),1e308),
    1e-320)
```

**Observed:** `Inf` in both cases.

**Expected:** Approximately `-0.9999999999959998` and `-0.4999999999979999`.

**Cause and fix:** The derivative of the exponential factor overflows before multiplication by the tiny mean. Express the derivative using the survival and effective-hazard factors, or supply a scaled analytical derivative that combines the small mean with the large hazard before expansion.

### C-M9 — Medium — Gamma multi-hit hazard derivative suffers catastrophic tail cancellation

**File:** `src/laplace.jl:868–877,1274–1285`.

```julia
@show S.remaining_susceptibility_var(
    S.MultiHitThreshold(Gamma(2.,1.)),1e10)
```

**Observed:** `-1.000000082740371e-10`.

**Expected:** `-1/(1+1e10)^2`, approximately `-9.999999998e-21`.

**Cause and fix:** The new analytical identity subtracts nearly equal hazard terms after evaluating the hazard through a difference of large log probabilities. Use a scaled incomplete-gamma ratio and its derivative, with an analytical tail expansion or exact integer-shape formula.

### C-M10 — Medium — Truncated CDF cancellation still erases a positive final size

**Files:** `src/distributions.jl:1101–1114,1166–1174`, `src/laplace.jl:1337–1345,1519–1522`.

```julia
d = truncated(Exponential(1.),0.,1.)
@show S._safe_cdf(d,1e-20)
@show S.laplace_final_size_by_scale(
    S.MultiHitThreshold(d),1e-20;i0=1.)
```

**Observed:** CDF `0.0`, final size `0.0`, total hazard `1e-20`.

**Expected:** CDF and final size approximately `1.5819767068693265e-20`.

**Cause and fix:** `_safe_cdf` excludes truncated distributions from its direct lower-tail path, then evaluates `1-S`. Use `_safe_logcdf` or a stable truncated lower-tail interval mass when survival approaches one.

### C-M11 — Medium — Renewal midpoint construction overflows under time-unit rescaling

**File:** `src/laplace.jl:1811–1816,1850–1853`.

```julia
m = S.HomogeneousSusceptibility()

@show S.laplace_renewal_trajectory(
    m,1.,Dirac(1.5),(0.,1.6);dt=.8,I0=1.).I

@show S.laplace_renewal_trajectory(
    m,1e-308,Dirac(1.5e308),(0.,1.6e308);
    dt=8e307,I0=1.).I
```

**Observed:** Final prevalence `0.874187961526508` versus `0.17979334005522896`.

**Expected:** Equal trajectories under reciprocal time/rate scaling.

**Cause and fix:** `0.5*(a_grid[k]+a_grid[k+1])` overflows to infinity. Use the existing `_safe_midpoint` helper.

### C-M12 — Medium — Subnormal renewal steps incorrectly produce zero hazard

**File:** `src/laplace.jl:1859–1876`.

```julia
@show S.laplace_renewal_trajectory(
    S.HomogeneousSusceptibility(),
    1e308,Dirac(1.),(0.,nextfloat(0.));
    I0=1.).H
```

**Observed:** `[0.0,0.0]`.

**Expected:** Final hazard approximately `4.9406564584124655e-16`.

**Cause and fix:** The corrector multiplies `0.5*h` first, rounding the smallest positive step to zero. Combine `h*βf` before halving, with exponent-safe multiplication for extreme factors.

### C-M13 — Medium — Dual strict CDF subtracts a continuous density as atom mass

**File:** `src/diagnostics.jl:1048–1062,1080–1091`.

```julia
@show S._logcdf_strict_ad(
    censored(Exponential(1.),0.,3.),1.)

@show S._logcdf_strict_ad(
    censored(Exponential(F.Dual(1.,1.)),0.,3.),1.)

@show S._trunc_logZ_ad(
    censored(Exponential(F.Dual(1.,1.)),0.,3.),
    1e-9,2e-9,0.,0.)
```

**Observed:** Float value `-0.45867514538708193`, Dual value `-1.3308932682040544` with derivative `-1.3922111911773327`. The truncation normalizer's Dual primal is `-20.030118657386467`.

**Expected:** The same strict-CDF primal for Float and Dual, derivative approximately `-0.5819767068693265`, and normalizer approximately `-20.723265838446412`.

**Cause and fix:** `_dist_has_atoms` establishes that the distribution has atoms somewhere. The code then subtracts `pdf(x)` even at continuous interior points. Use `_is_atom_at_ad(d,x,tol)` before subtracting point mass.

### C-M14 — Medium — Wide bounded-prior bijection collapses interior values onto the boundary

**File:** `src/inference_ncp.jl:698–716`.

```julia
b = S._PriorBijection(0.,1e308)
@show S._from_unconstrained(
    b,S._to_unconstrained(b,1e-100))
```

**Observed:** `(0.0,-230.25850929940452)`.

**Expected:** Approximately `(1e-100,-230.25850929940452)`.

**Cause and fix:** The logistic weight underflows before multiplication by the enormous span. Evaluate the displacement using `exp(log_span+η-log1p(exp(η)))` in the small-weight branch, with the symmetric upper-bound treatment.

## Path likelihood and distributions

### C-M15 — Medium — Large founder ages erase Markov path log-likelihoods

**File:** `src/diagnostics.jl:1909–1929,2319–2335,2397–2414`.

```julia
p = SellkeProblem(rn,
    [:X=>0,:Y=>1,:Z=>0],(0.,1.),
    [:β=>1.,:γ=>1.];
    initial_condition=S.InitialHistory(:Y=>[1e20]))

q = S.solve(p,S.SellkeIndividual();save_events=true)

@show q.events.times
@show S.loglikelihood_jump_path(q)
@show S.loglikelihood_sellke_path(q)
```

**Observed:** Exit at `6.533956711081396e-5`. Jump likelihood `-6.533956711081396e-5`, labelled likelihood `0.0`.

**Expected:** Identical scores for this single Markov occupant.

**Cause and fix:** Reconstructing total age as `tk-t_ent` loses the observed residual time, followed by cancellation against the conditioning score. Score memoryless exits directly using elapsed observation time.

### C-M16 — Medium — Fractional Weibull powers overflow before exponentiation

**Files:** `src/diagnostics.jl:1133–1144,1294–1300`, `src/distributions.jl:1358–1366`, `src/laplace.jl:854–866`.

```julia
d = Weibull(.25,1e-200)
@show S._logccdf_ad(d,1e200)
@show S._safe_logccdf(d,1e200)
@show S._logpdf_ad(d,1e200,0.)
@show S.effective_hazard(S.MultiHitThreshold(d),1e200)
```

**Observed:** `-Inf`, `-Inf`, `-Inf`, `0.0`.

**Expected:** Log-survival `-1e100`, log-density approximately `-1e100`, hazard `2.5e-101`.

**Cause and fix:** `x/θ` overflows before taking the fractional power. Calculate the power through `exp(α*(log(x)-log(θ)))`, combining the hazard's logarithmic factors before exponentiating.

### C-M17 — Medium — Weibull inverse sampling overflows before applying the scale

**Files:** `src/distributions.jl:2656–2657,2913–2914`, `src/noise.jl:226–231`.

```julia
d = Weibull(.001,1e-300)

@show S._safe_quantile(d,-expm1(-3.))
@show S._inv_logccdf_safe(d,-3.)
@show S._inv_dwell(d,3.,-expm1(-3.))

@show S._safe_quantile(
    Weibull(.001,1e300),-expm1(-.4))
```

**Observed:** `Inf`, `Inf`, `Inf`, `0.0`.

**Expected:** Approximately `1.3220708194810355e177` for the first three and `1.1481306952743348e-98` for the last.

**Cause and fix:** The unscaled power overflows or underflows. Compute `exp(log(θ)+log(E)/α)` in a shared Weibull inverse routine.

### C-M18 — Medium — Valid Weibull mean/CV pair fails construction

**File:** `src/distributions.jl:254–269,300–304`.

```julia
S.weibull_mean_cv(1e300,1e65)
```

**Observed:** `DomainError` because the calculated scale is zero.

**Expected:** A Weibull with shape approximately `0.004581248166902221` and scale `4.6391912954231176e-118`.

**Cause and fix:** `exp(loggamma(1+1/k))` overflows before division into the mean. Compute the scale as `exp(log(μ)-loggamma(1+1/k))` when direct evaluation is unsafe.

### C-M19 — Medium — Misc lognormal dwell construction returns infinite parameters

**Files:** `src/distributions.jl:4079–4083`, `src/diagnostics.jl:1855–1863`.

```julia
@show S._build_misc_dwell_dist(
    (dwell=:lognormal,cv=1e200),1.)
@show S.lognormal_mean_cv(1.,1e200)
```

**Observed:** `LogNormal(-Inf,Inf)` versus `LogNormal(-460.51701859880916,30.348542587702926)`.

**Expected:** The finite second result in both paths.

**Cause and fix:** The misc constructors square the CV directly, bypassing the stable public constructor. Delegate both paths to `lognormal_mean_cv`.

### C-M20 — Medium — Conditional residual carry violates quantile preservation

**File:** `src/distributions.jl:2558–2575`.

```julia
@show S.carry_conditional_residual(
    Uniform(0.,1.),Exponential(1.),0.,1.)

@show S.carry_conditional_residual(
    Exponential(1e300),Exponential(5e299),0.,1e-100)
```

**Observed:** `1.0`, `0.0`.

**Expected:** `Inf`, `5e-101`.

**Cause and fix:** A genuine zero old survival falls through to the old dwell unchanged. The exponential case also computes an underflowing normalized residual. Handle zero survivor endpoints explicitly and use scaled memoryless rescaling for exponential-to-exponential carry.

### C-M21 — Medium — Memoryless Weibull conditional sampling becomes identically zero at large ages

**File:** `src/distributions.jl:2985–2990,3216–3257`.

```julia
@show S.draw_exp(n,S.LANE_DWELL,1,0,1)

@show S.sample_conditional_residual(
    n,Weibull(1.,1.),1e20,
    S.LANE_DWELL,UInt64(1),0,1)
```

**Observed:** Exponential draw `6.533956711081396e-5`, residual `0.0`.

**Expected:** The same `6.533956711081396e-5`, since this Weibull is exponential.

**Cause and fix:** The generic algorithm adds a small exponential draw to cumulative hazard `1e20` and subtracts two rounded total ages. Dispatch shape-one Weibulls to the exponential routine, and calculate general Weibull residuals with a relative `log1p`/`expm1` increment.

### C-M22 — Medium — Inclusive sampling rejects a possible censored endpoint

**File:** `src/distributions.jl:3004–3009`.

```julia
S.sample_conditional_residual(
    n,censored(Exponential(1.),0.,1000.),1000.,
    S.LANE_DWELL,UInt64(1),0,1;inclusive=true)
```

**Observed:** `DomainError` claiming `P(D≥a)=0`.

**Expected:** `0.0`. The endpoint has positive mass `exp(-1000)`.

**Cause and fix:** The test uses an underflowing ordinary probability. Test finiteness of `_safe_logsurv_inclusive` instead.

### C-M23 — Medium — Growth-age sampler collapses to zero in the small-rate limit

**File:** `src/distributions.jl:3634–3648,3748–3751`.

```julia
@show S._sample_euler_lotka_single(
    n,Dirac(1e-100),1e-300,UInt64(1),0)

@show S.draw_uniform(n,S.LANE_INIT,1,0,1)
```

**Observed:** Age `0.0`, uniform `0.16344225122162392`.

**Expected:** Approximately `1.6344225122162392e-101`.

**Cause and fix:** `r*τ` underflows before `expm1`, losing the uniform limiting distribution. Use the small-product expansion with leading term `u*τ`, and apply the corresponding `τ` limit to the integrated survival.

## Experimental and observation likelihoods

### C-M24 — Medium — DSA likelihood loses a finite conditional density

**File:** `src/experimental.jl:194–209,302–313`.

```julia
@show E.dsa_loglikelihood(
    E.DSASpec(1e-200,1.,1e-200),[.5],1.)
```

**Observed:** `-Inf`.

**Expected:** Approximately `-0.04132485461291807`, from `-0.5-log(-expm1(-1.))`.

**Cause and fix:** Every `β*I` RK stage underflows. The cumulative hazard becomes zero even though the log infection density remains meaningful. Accumulate a parallel log cumulative hazard using scaled positive RK contributions and use it for small-probability normalization.

### C-M25 — Medium — Prevalence survey loses a representable negative-test probability

**File:** `src/observations.jl:910–916`.

```julia
@show S.observation_loglikelihood(
    S.PrevalenceSurvey(1;sensitivity=0.,specificity=0.),
    [1e-20],[0])
```

**Observed:** `-Inf`. **Expected:** `log(1e-20) = -46.051701859880914`.

**Cause and fix:** The rounded positive-test probability is exactly one. Calculate the negative-test probability independently and evaluate the binomial likelihood using whichever complementary tail is smaller.

### C-M26 — Medium — Large binomial counts lose the number of failures

**File:** `src/observations.jl:459–491`.

```julia
N = 2^54
@show S.observation_loglikelihood(
    S.BinomialReporting(prevfloat(1.)),[N],[N-1])
```

**Observed:** `-2.0`. **Expected:** Approximately `log(2)-2 = -1.3068528194400546`.

**Cause and fix:** `N` and `N-1` become the same `Float64`, so subtracting their converted values loses one failure. Compute the integer complement before conversion, including in the small-tail coefficient path.

### C-M27 — Medium — Poisson reporting gives an infinite ForwardDiff derivative

**File:** `src/observations.jl:518,831–849`.

```julia
@show F.derivative(t->S.observation_loglikelihood(
    S.PoissonReporting(t),[1e-320],[1]),1.)
```

**Observed:** `Inf`. **Expected:** `1.0` to Float64 precision.

**Cause and fix:** The log-mean fallback handles exact zero but excludes positive subnormals. Differentiating `log(λ)` first forms an overflowing reciprocal. Extend the product-log fallback to subnormal positive means.

### C-M28 — Medium — Negative-binomial zero-count likelihood loses the Poisson limit

**File:** `src/observations.jl:544–552,618–620`.

```julia
@show S.observation_loglikelihood(
    S.NegativeBinomialReporting(1.,1e308),
    [1e-20],[0])
```

**Observed:** `0.0`. **Expected:** Approximately `-1e-20`.

**Cause and fix:** `μ/ϕ` underflows before multiplication by `ϕ`. Evaluate `ϕ*log1p(μ/ϕ)` using `μ` times a small-ratio correction, with limiting value `μ`.

## Rare events, sensitivity and gradients

### C-M29 — Medium — Rare-event methods disagree on an exact one-step probability

**File:** `src/rare_events.jl:742,754–761,798,806,833,853,879,894`.

```julia
for m in (:rb_plain,:stopping_is)
    @show S.rare_event_final_size(
        1,1,nextfloat(0.),Dirac(1e308),1;
        method=m,n_samples=1).prob
end
```

**Observed:** `2.4703282292062303e-16`, `0.0`.

**Expected:** The same positive probability for both methods. With `k=1`, stopping IS performs no random spacing transitions.

**Cause and fix:** The general methods form `β/N` before multiplying by the dwell, unlike the scaled Dirac RB fast path. Reuse a scaled `β*τ/N` helper in every accumulation path.

### C-M30 — Medium — Sobol analysis turns a constant response into infinite variance

**File:** `src/sensitivity.jl:58–85,274–277,315–316`.

```julia
w = S.sellke_sobol(
    prob,[:β=>Uniform(.5,1.)],_->1e308;
    n_samples=16,bootstrap=0)

@show w.total_mean w.total_var w.S1
```

**Observed:** `Inf`, `Inf`, `[NaN,NaN,NaN]`.

**Expected:** `1e308`, `0.0`, `[0.0,0.0,0.0]` under the routine's zero-variance convention.

**Cause and fix:** Raw response sums and squared deviations overflow. Normalize responses by a common finite scale before computing pooled moments, Sobol indices and bootstrap replicates. Rescale reported physical moments afterward.

### C-M31 — Medium — Gradient and counterfactual means lose cancellation residuals

**Files:** `src/gradients.jl:252–259`, `src/sensitivity.jl:392–399`.

```julia
v = [1e20,1.,-1e20]

@show S._make_gradient_estimate(
    :x,:x,zeros(3),v,time()).gradient

@show S._summarize_counterfactual(
    zeros(3),v).mean_diff
```

**Observed:** Both `0.0`. **Expected:** Both `1/3`.

**Cause and fix:** Scaling avoids overflow but ordinary summation still loses the small residual. Reuse the exact summation mechanism introduced in `deterministic.jl` for these sibling summary routines.

### C-M32 — Medium — Constant finite objectives corrupt two gradient estimators

**File:** `src/gradients.jl:533–540,698–701,713–716`.

```julia
@show S.score_function_gradient(
    prob,:β,_->1e308;n_replicates=2)

@show S.coupled_fd_gradient(
    prob,:β,_->1e308;n_replicates=2)
```

**Observed:** Score gradient `NaN`. Coupled FD objective estimate `Inf`.

**Expected:** Both objective estimates `1e308`, both gradients zero.

**Cause and fix:** The leave-one-out baseline overflows `sum(vals)`, while FD averages overflow before halving. Center the baseline relative to a reference value and use `_safe_midpoint` for paired objective values.

### C-M33 — Medium — Saltation sensitivity overflows through an intermediate reciprocal

**File:** `src/gradients.jl:133–140,189–201`.

```julia
@show S.hybrid_saltation_sensitivity(
    0.,1e-310,1e-310,0.,1.,0.,1e-310)
```

**Observed:** `dyT_dβ=Inf`, saltation entry `[1,2]=Inf`.

**Expected:** Both `1.0`.

**Cause and fix:** The implementation separately forms an overflowing event-time derivative and inverse guard velocity before multiplying by the tiny velocity jump. Evaluate the combined products and ratios in scaled arithmetic.

### C-M34 — Medium — Network cavity probability saturates after rate-sum overflow

**File:** `src/gradients.jl:925–932,968–975,1111–1116`.

```julia
W = [0. 0. 0.;
     0. 0. 0.;
     1e308 1e308 0.]

@show S.network_sir_cavity_exact(
    W,zeros(3),[1,2],1e-309;
    n_replicates=1).node_probs_cavity
```

**Observed:** `[0.0,0.0,1.0]`.

**Expected:** `[0.0,0.0,0.18126924692201818]`, since the integrated rate is approximately `0.2`.

**Cause and fix:** The instantaneous rate accumulator overflows before multiplication by the time increment. Maintain scaled sums or accumulate individually scaled integrated hazards.

### C-M35 — Medium — RK4 stage sums overflow in two trajectory engines

**Files:** `src/gradients.jl:1409–1416`, `src/laplace.jl:1748–1754`.

```julia
@show S.network_sir_message_passing(
    [0. 0.;1e308 0.],zeros(2),[1],
    (0.,1e-309)).expected_infected

@show S.laplace_sellke_ode(
    S.HomogeneousSusceptibility(),
    0.,1e308,(0.,1e-309);I0=1.).I
```

**Observed:** `[0.0,1.0]`, `[1.0,0.0]`.

**Expected:** Final values approximately `0.09516258` and `0.90483742`, respectively, subject to RK4 discretization error.

**Cause and fix:** Computing the weighted sum of unscaled stage derivatives overflows even though every time-scaled increment is finite. Combine scaled stage increments before summing.

### C-M36 — Medium — Message passing erases small infection probabilities

**File:** `src/gradients.jl:1324–1329,1375–1386,1410–1416`.

```julia
@show S.network_sir_message_passing(
    [0. 0.;1e-20 0.],zeros(2),[1],
    (0.,1.)).expected_infected[end]
```

**Observed:** `0.0`. **Expected:** Approximately `1e-20`.

**Cause and fix:** The survival message remains rounded to one after all updates. Integrate the message decrement `1-θ` directly and recover infection probabilities with `log1p` and `expm1`.

## Exact oracles

### C-M37 — Medium — Oracle constructor accepts a nonfinite CTMC generator

**File:** `src/oracles.jl:396–414`.

```julia
o = S.build_network_sir_ctmc_oracle(
    zeros(2,2),[1e308,1e308],[1,2])

@show o.Q[1,:]
S.ctmc_transient(o,1e-308)
```

**Observed:** `[-Inf,1e308,1e308,0.0]`, followed by `ArgumentError` concerning infinities or NaNs in the matrix.

**Expected:** A representable scaled generator, or explicit rejection during construction because the outgoing rate exceeds Float64 range.

**Cause and fix:** Individually finite rates are summed without checking the resulting diagonal. Validate every accumulated row total before constructing the oracle.

### C-M38 — Medium — Stiff finite CTMC returns NaN probabilities and sensitivities

**File:** `src/oracles.jl:439–442,624–628`.

```julia
o = S.build_network_sir_ctmc_oracle(
    zeros(2,2),[1e20,1.],[1,2])

@show S.ctmc_transient(o,1.)
@show S.ctmc_sensitivity(o,1.,:γ_scale)
```

**Observed:** All four transient probabilities, sensitivity probabilities and derivatives are `NaN`.

**Expected:** Approximately

```text
pmf  = [0, exp(-1), 0, 1-exp(-1)]
dpmf = [0,-exp(-1), 0, exp(-1)]
```

**Cause and fix:** The dense matrix-exponential path loses numerical integrity at this stiffness. Componentwise clamping preserves NaNs and supplies no certification. Check finiteness, mass conservation and derivative conservation, then retry with a stable high-precision or stiff-generator method.

### C-M39 — Medium — Ball recurrence silently drops a representable rare-event probability

**File:** `src/oracles.jl:761–789`.

```julia
@show S.ball_final_size_exact(
    1,1,1e-200,2.,Dirac(1.))

@show S.ball_final_size_exact(
    1,1,1e-200,2.,Dirac(1.);bits=1024)
```

**Observed:** `[1.0,0.0]` versus `[1.0,5e-201]`.

**Expected:** `[1.0,5e-201]` for both.

**Cause and fix:** Fixed BigFloat precision cannot resolve the complement of the near-one transform in the triangular recurrence. The normalization test still passes. Use stable complement formulas where available and increase precision when subtraction loses all significant bits.

## Additional Laplace and inference failures

### C-M40 — Medium — Zero transmission ignores instantaneous threshold infections

**File:** `src/laplace.jl:1348–1351,1539–1543,1569–1576`.

```julia
@show S.laplace_final_size_by_scale(
    S.MultiHitThreshold(censored(Normal(),0.,Inf)),0.)
```

**Observed:** `(final_size=0.0,total_hazard=0.0,susceptible_final=1.0)`.

**Expected:** `(final_size=0.5,total_hazard=0.0,susceptible_final=0.5)`.

**Cause and fix:** The zero-scale shortcut bypasses Round 24's threshold-zero mass handling. Evaluate `L(0)` and `F(0)` consistently in every zero-hazard return path.

### C-M41 — Medium — Complete-monotonicity predicate rejects an exponential mixture

**File:** `src/laplace.jl:240–249`.

```julia
@show S.is_completely_monotone(
    S.MultiHitThreshold(MixtureModel([
        Exponential(1.),Exponential(2.)])))
```

**Observed:** `false`. **Expected:** `true`.

**Cause and fix:** The implementation recognizes only a small list of primitive distributions. Positive mixtures of completely monotone survival functions remain completely monotone. Recursively recognize mixtures whose positive-weight components qualify.

### C-M42 — Medium — Exponential dwell transforms incorrectly round to zero

**File:** `src/laplace.jl:1912–1915,2279–2302`.

```julia
@show S.dwell_laplace(Exponential(1e155),1e155)
@show S.dwell_laplace(Weibull(1.,1e155),1e155)

@show S.dwell_laplace(
    truncated(Exponential(1e308),0.,1.),2.)
```

**Observed:** `0.0`, `1e-310`, `0.0`.

**Expected:** `1e-310`, `1e-310`, approximately `0.43233235838169365`.

**Cause and fix:** The exponential paths form `s*θ` directly. The truncated expression also separates a vanishing reciprocal from a large normalization factor. Reuse the log-product strategy from shape-one Weibulls and evaluate the truncated ratio with combined logarithms or scaled `expm1(x)/x` factors.

### C-M43 — Medium — Highly concentrated Weibull Laplace transform is zero

**File:** `src/laplace.jl:2054–2086,2119–2148`.

```julia
@show S.dwell_laplace(Weibull(1e100,1.),1.)
```

**Observed:** `0.0`. **Expected:** Approximately `exp(-1) = 0.36787944117144233`.

**Cause and fix:** The mode search initializes its bracket with width proportional to the Weibull shape. Sixty iterations cannot contract a width of `1e100` to the relevant order-one region. Start with a local bracket or solve in appropriately scaled coordinates.

### C-M44 — Medium — Near-critical branching extinction probability is inaccurate

**File:** `src/laplace.jl:2461–2470`.

```julia
@show S.branching_extinction_prob(
    Exponential(1.),1.000000001)
@show 1/1.000000001
```

**Observed:** `0.9999999888340426`.

**Expected:** `0.9999999989999999`.

The implied non-extinction probability is over eleven times its exact value.

**Cause and fix:** Root finding subtracts two nearly equal probabilities near the trivial root `q=1`. Solve for the survival probability using a cancellation-free transform complement and remove the trivial root algebraically. The exponential case has a direct solution.

### C-M45 — Medium — Conditional bivariate hazard exceeds every susceptibility value

**File:** `src/laplace.jl:1005–1027,1058–1073`.

```julia
m = S.BivariateTraitLaplace(
    [1.,1.],[1e308,1e308],[1.,1.])

@show S.effective_hazard(m,0.)
```

**Observed:** `Inf`. **Expected:** `1e308`.

**Cause and fix:** The shifted weights are each one. The unnormalized weighted numerator overflows before division by two. Normalize weights before multiplying by susceptibility, or scale susceptibility by its maximum.

### C-M46 — Medium — Deterministic midpoint thresholds become zero and infinity

**File:** `src/noise.jl:840–850,880–887`.

```julia
d = S.DeterministicSellkeNoise(
    threshold_mode=:midpoint,n_sus=2^56)

@show S.draw_exp(d,S.LANE_Q_ORD,1,0,2)
@show S.draw_exp(d,S.LANE_Q_IND,1,0,2^56)
```

**Observed:** `0.0`, `Inf`.

**Expected:** Approximately `1.0` and `57log(2) ≈ 39.50938929191688`.

**Cause and fix:** The adjacent spacing ratio rounds to one, while the final midpoint rounds to one before the inverse exponential transform. Use `log1p(1/(N-k+0.5))` for spacings and the directly computed complementary tail for upper midpoint ranks.

### C-M47 — Medium — Deterministic dwell sub-clock identifiers collide

**File:** `src/noise.jl:728–751`.

```julia
d = S.DeterministicSellkeNoise(
    threshold_mode=:midpoint,n_sus=2^56)

@show S.draw_uniform(d,S.LANE_DWELL,1,17,1)
@show S.draw_uniform(d,S.LANE_DWELL,1,1000,1)
```

**Observed:** Both `0.2687925089139267`.

**Expected:** Separate deterministic sequences for these distinct sub-clock identifiers.

**Cause and fix:** Both identifiers map to `sub_slot=17`. The generator and shift therefore coincide for every corresponding entity. Retain the raw `sub_id` in the shift key, independent of any generator-slot recycling.

### C-M48 — Medium — MCMC ESS diagnostic returns NaN for finite samples

**File:** `src/inference_ncp.jl:545–572`.

```julia
@show S._mcmc_ess(repeat([1e200,-1e200],4))
```

**Observed:** `NaN`. **Expected:** `8.0` under this routine's capped autocorrelation estimator.

**Cause and fix:** The variance and lagged covariance both overflow, producing `Inf/Inf`. Divide the chain by its maximum absolute value before computing these scale-invariant statistics.

---

# Low-severity findings

### C-L1 — Low — Gaussian probability integral transform clips representable lower tails

**File:** `src/inference_ncp.jl:196–199,468–472`.

```julia
@show S.draw_uniform(
    S.GaussianSellkeNoise([-10.],1,0),
    S.LANE_Q_IND,1,0,1)

@show cdf(Normal(),-10.)
```

**Observed:** `2.220446049250313e-16`.

**Expected:** `7.619853024160498e-24`.

**Cause and fix:** `_std_norm_cdf` clamps at machine epsilon. Clamp only actual endpoint results to `nextfloat(0.)` and `prevfloat(1.)`.

### C-L2 — Low — Radical inverse clips valid small values

**File:** `src/noise.jl:556–569`.

```julia
@show S.van_der_corput(2^60)
```

**Observed:** `2.220446049250313e-16`.

**Expected:** `2.0^-60 = 8.673617379884035e-19`.

**Cause and fix:** The unconditional epsilon lower bound destroys valid radical inverses. Preserve every representable interior value.

### C-L3 — Low — Invalid categorical weights silently produce draws

**File:** `src/noise.jl:338–354,372–385`.

```julia
@show S.draw_categorical(S.SellkeNoise(),[-1.,2.],1,0,1)
@show S.draw_categorical(S.SellkeNoise(),[0.],1,0,1)
```

**Observed:** `2`, `1`.

**Expected:** Rejection of negative weights and zero total mass.

**Cause and fix:** Negative entries are silently skipped and the singleton shortcut bypasses validation. Validate finite nonnegative weights and positive total mass before either shortcut or normalization.

### C-L4 — Low — Rao–Blackwellized log probability loses a representable tail

**File:** `src/rare_events.jl:49–59,162–164,176`.

```julia
@show S.rb_order_stat_logprob([40.],1)
```

**Observed:** `0.0`.

**Expected:** `log1p(-exp(-40.)) ≈ -4.248354255291589e-18`.

**Cause and fix:** The ordinary probability rounds to one before its logarithm is calculated. Use the stable log-complement formula directly from `dH`, and evaluate exact log-tail branches before testing rounded probability endpoints.

### C-L5 — Low — Vaccine conditional variance loses small protected fractions

**File:** `src/laplace.jl:1136–1139,1155–1158`.

```julia
@show S.remaining_susceptibility_var(
    S.LeakyVaccine(1e-20,1.),0.)

@show S.remaining_susceptibility_var(
    S.AllOrNothingVaccine(1e-20,1.),0.)
```

**Observed:** Both `0.0`. **Expected:** Both approximately `1e-20`.

**Cause and fix:** The active posterior probability rounds to one, destroying `1-q`. Compute the two posterior class weights independently and multiply them.

---

# Documentation findings

### C-D1 — Doc — Jump-path likelihood accepts coarsened trajectories with event ledgers

**File:** `src/diagnostics.jl:294–305,402–404`.

```julia
sol = S.solve(prob,S.SellkeOrderStat();
    save_events=true,saveat=[0.,1.])

@show sol.observation_mode
@show S.loglikelihood_jump_path(sol)
```

**Observed:** `:sampled`, `-0.00013067913422162793`.

**Documented expectation:** The docstring says `saveat`-coarsened trajectories are rejected.

**Cause and fix:** The rejection applies to `net_jump=true`. The ordinary path uses the separately retained event ledger. Qualify the restriction in the docstring.

### C-D2 — Doc — Posterior exceedance formula omits founders and excludes threshold ties

**File:** `src/rare_events.jl:923–928,975–1008`.

```julia
q = 2.956138451423443

@show S.rare_event_exceedance_posterior(
    1,1,Dirac(1.),1,Dirac(2*q);
    n_samples=1).prob

@show ccdf(Dirac(2*q),2*q)
```

**Observed:** The estimator returns `1.0`. The documented strict CCDF expression gives `0.0`.

**Expected:** The estimator's inclusive result is correct.

**Cause and fix:** The documentation writes a denominator indexed only by `j<m`, omitting the infectious founders, and specifies strict `ccdf` despite describing a closed threshold interval. Include the `I₀+m-1` dwells and describe inclusive survival for finite positive critical thresholds, retaining the special strict-zero case.

### C-D3 — Doc — CTMC generator incorrectly described as row-stochastic

**File:** `src/oracles.jl:9–13,402–414`.

```julia
o = S.build_network_sir_ctmc_oracle(
    zeros(2,2),[1e20,1.],[1,2])

@show o.Q[1,1]
@show sum(o.Q[2,:])
```

The live oracle construction produced the expected generator structure, including negative diagonals and zero-sum rows. For the second state, only the unit-rate recovery remains.

**Expected terminology:** A CTMC infinitesimal generator has nonnegative off-diagonal entries and zero row sums. A row-stochastic matrix has nonnegative entries and unit row sums.

**Cause and fix:** Replace “dense row-stochastic CTMC generator” with “dense CTMC infinitesimal generator in row-vector convention.”

---

## Recommended repair order

1. **C-H1, C-H2 and C-H12** — Correct shared hazard arithmetic, missing network edges and nontermination.
2. **C-H3–H6** — Restore the probabilistic correctness of dwell calculations and specification resolution.
3. **C-H7–H10** — Protect posterior sampling, noise independence and likelihood evaluation.
4. **C-H11–H13** — Require valid transform domains and convergence certification.
5. Add regression tests for the remaining numerical failures, particularly the ForwardDiff cases and sibling implementations of Round 24 fixes.

The repository was left unchanged. No full-suite results are claimed.