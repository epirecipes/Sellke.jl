# Sellke.jl — Round 14 correctness audit

Audited HEAD `3546359`, including the Round 13 diff `92e28c6..3546359`. The audit was read-only, conducted in a single session, with targeted Julia 1.13.4 reproductions and source-level tracing. No files were modified. I did not run the complete test suite or execute every optional extension and vignette.

**33 confirmed findings — 0 Critical, 13 High, 15 Medium, 5 Low.** One separate performance finding.

For compactness, `SIR` below denotes `β, S + I --> 2I` and `γ, I --> R`. Unspecified initial compartments are zero. Dwell overrides use `with_sellke`. Fixed-tape comparisons use `SellkeNoise(1,1)` unless otherwise indicated.

## Critical Bugs

None.

## High Bugs

### H1. Chronic occupants ignore newly enabled competing exits

`src/solvers/hybrid.jl:3782-3783,3922-3939`  
`src/solvers/discrete.jl:1597-1598,1723-1742`

The Round 13 `from_inactive=false` guard preserves infinite dwell draws but also suppresses genuinely new competing clocks. `_carry_event_heap` handles new competitors at `hybrid.jl:3414-3416`, but chronic occupants are absent from that heap.

**Reproducer.** SIR with additional `μ, I --> D`, `I₀=10`, `S₀=0`, recovery `Dirac(Inf)`, initially `μ=0`, horizon 5.

```julia
ScheduledIntervention(1., :μ => 100.; carry_autonomous=true)
```

Both hybrid and discrete return `D=0`. Replacing `Inf` with `1e9` gives `D=10` in both. Each occupant's correct survival probability after activation is `exp(-400)`.

**Fix.** Preserve existing chronic draws while scheduling newly enabled independent competitors when carrying autonomous clocks.

### H2. Inactive autonomous compartments discard supplied initial ages

`src/solvers/hybrid.jl:3774-3796`  
`src/solvers/discrete.jl:1589-1611`

The inactive branch only extracts ages from `InitialHistory`. Other supported age specifications silently become age zero, changing infectivity.

**Reproducer.** SIR with `S₀=10`, `I₀=1`, `β=100`, `γ=0`, horizon 1 and `@infectivity I(τ) = max(0.0, τ-1.0)`.

| Initial condition | Final S, hybrid and discrete |
|---|---:|
| `InitialHistory([:I=>[2.]])` | 0 |
| `AgeDensity(Dirac(2.))` | 10 |

These specify identical initial ages.

**Fix.** Resolve initial ages independently of whether an autonomous exit can currently be scheduled.

### H3. Mixed probability-mode exits bypass validation through duplicate destinations

`src/solvers/discrete.jl:791-795,809-813`  
`src/distributions.jl:2067-2068,2367-2371`

The source/destination fallback matches a tagged passage specification belonging to another reaction. The actual dwell compiler excludes that match.

**Reproducer.**

```julia
rn = @sellke_network begin
    β, S + I --> 2I
    (~ Dirac(5.)), I --> R
    γ, I --> R
end
```

With `I₀=100`, `S₀=0`, `γ=1`, horizon 1, `SellkeDiscrete(hazard_mode=:probability)` returns `R=67`. The mixed-exit validation should throw. The rate-specified exit is silently interpreted as exponential.

**Fix.** Apply the compiler's tag-binding rules in `_rx_has_explicit_dwell`, restricting pair fallback to genuinely unbound specifications.

### H4. Infinite latent dwell generates infections in `final_size`

`src/solvers/final_size.jl:174-186,219`  
`src/classify.jl:1151-1154,1235-1244`  
`src/distributions.jl:998-1007`

The progression loop follows `u_next` even when the sampled transition time is infinite. L1.7 permits this case because the latent compartment contributes no infectious pressure.

**Reproducer.**

```julia
rn = @reaction_network begin
    β, S + I --> E + I
    k, E --> I
    γ, I --> R
end
r = with_sellke(rn; exits=[(:E=>:I)=>Dirac(Inf)])
p = SellkeProblem(r, [:S=>5,:E=>1,:I=>0,:R=>0],
                  (0.,5.), [:β=>1e5,:k=>1.,:γ=>1.])
```

Classification returns `:final_size` with no reasons. `SellkeIndividual()` leaves all five susceptible. `final_size(p).total_infected` returns **5**, although nobody can ever reach `I`.

**Fix.** Terminate progression at infinite dwell before following its destination. Handle infinite severity without evaluating zero times infinity.

### H5. L1.7 accepts a closed infectious cycle with an impossible escape

`src/classify.jl:1155-1169,1220-1235`  
`src/solvers/final_size.jl:219-221`

Finite dwell probability is insufficient to establish positive transition probability under competing risks.

**Reproducer.** Infection driven by `I1`, with autonomous exits

```text
I1 → I2   Dirac(1)
I2 → I1   Dirac(1)
I1 → R    Dirac(2)
```

Classification returns `:final_size`. The recovery clock loses every competition, so the infectious cycle is closed. The progression loop necessarily reaches its 10-million-hop error guard.

**Fix.** Construct L1.7 reachability using exits with positive winning probability, respecting competing-clock supports and tie priority.

### H6. Volterra competing exits count the initial zero atom twice

`src/volterra_limits.jl:135-141,273-305`

Round 13 removes zero-time mass through `p_init0`, but first-interval competing weights include that same atom again. Normalization redistributes the remaining survivors incorrectly.

**Reproducer.** `I₀=100`, `S₀=0`, `dt=.1`.

```julia
I → R   DiscreteNonParametric([0.,2.],[.5,.5])
I → D   Dirac(.05)
```

At `t=.1`, `to_volterra_flln` returns `R=75, D=25`. Exactly 50 recover immediately and all 50 survivors die at `.05`, giving `R=50, D=50`.

**Fix.** Exclude zero from first-interval initial-cohort weights after applying `p_init0`. Retain zero for newly entering midpoint cohorts.

### H7. Volterra zero-time routing destroys population in cyclic graphs

`src/volterra_limits.jl:437-441,480-501,675-684`

Cyclic nodes are appended in species order and processed once. An instantaneous arrival into an already processed node misses its zero-time exit.

**Reproducer.** `S₀=0`, `I2₀=100`, `dt=.1`. Declare reactions in this order.

```text
S + I1 → 2I1
I1 → I2    Dirac(2)
I2 → I1    Dirac(0)
I1 → R     Dirac(0)
```

The FLLN returns `I1=100` at zero and **total population zero** at `.1`. All 100 should enter `R` immediately.

**Fix.** Solve the zero-time routing system `(I-P₀ᵀ)x=u₀` for cumulative arrivals, then apply survival, terminal destinations and counters. Reject singular instantaneous cycles.

### H8. Volterra FCLT loses initial zero-atom and downstream cohort variance

`src/volterra_limits.jl:746-754,895-904,944-960`

The fluctuation solver uses the original `prob.u0`, initializes every path identically and omits stochastic zero-time routing.

**Reproducers.** Use `dt=.1`, horizon 1, `n_paths=20`, no susceptible individuals.

- `I₀=100`, recovery `DiscreteNonParametric([0.,2.],[.5,.5])` gives `f[:I].sd[end]=0`. The exact standard deviation is `√(100×.5×.5)=5`.
- `E₀=100`, `E→I` with `Dirac(0)`, exponential recovery rate 1 gives mean `36.78794` and SD zero. The correct SD is `√(100e⁻¹(1-e⁻¹))≈4.82`.

**Fix.** Share the FLLN's routed initial cohort sizes with FCLT and propagate initial multinomial perturbations through the autonomous DAG, counters and infectivity-weighted cohorts.

### H9. `beta_interval` accepts parameter-dependent dwell closures

`src/solvers/final_size.jl:422-428,443-444,532-539`

The three-point invariance check misses dependencies outside its probe values.

**Reproducer.** SIR with `S₀=I₀=1`, `β=.5`, `γ=1`.

```julia
r = with_sellke(rn; exits=[
    (:I=>:R) => (p -> Dirac(p[:β] < 1 ? 100. : .001))
])
beta_interval(r, u0, pmap, 0, SellkeNoise(1,1))
```

Returns approximately `[0,2956.13845)`. At `β=.5`, the same tape produces one infection.

**Fix.** Detect parameter access in programmatic specifications or reject closures whose independence cannot be established. Three equal evaluations cannot establish global invariance.

### H10. Multitype `beta_interval` silently returns unconverged boundaries

`src/solvers/final_size.jl:842-852,878-899`

The fixed 120-iteration limit terminates bisection before reaching sufficiently small crossings.

**Reproducer.**

```julia
rn = @reaction_network begin
    1e60*β, S1 + I --> 2I
    1e60*β, S2 + I --> 2I
    γ, I --> R
end
```

Set `S1₀=S2₀=I₀=1`, `β=γ=1`. For `z_obs=0`, the upper boundary is `7.52316384526264e-37`, exactly `2^-120`. At `β=1e-45`, inside that interval, the same tape infects both susceptibles.

**Fix.** Bracket the crossing by exponent before bisection, or continue until the requested tolerance or adjacent representable endpoints are reached.

### H11. Composite equilibrium-age sampling loses long-lived branches

`src/distributions.jl:1385-1419,1832-1854`

The capped rational map uses the smallest component scale. Fixed quadrature panels then miss most of a much longer component's integrated survival.

**Reproducer.** Equal-probability `@branch I` exits with `Dirac(1.)` and `Dirac(1e12)`, plus an external competing `Dirac(2e12)`.

For `:equilibrium`, the exact mean age is

\[
\frac{1+10^{24}}{2(1+10^{12})}\approx5\times10^{11}.
\]

Sampling 100 initial ages with `SellkeNoise(11,1)` produced mean `140603.79`. The underlying integration failure is independently reproducible.

```julia
Sellke._build_age_density_table(x -> 1., 1e12, 1.).total_mass
```

Returns approximately `67615` instead of `1e12`.

**Fix.** Partition quadrature at component support boundaries and resolve each relevant scale, or integrate and sample the component contributions separately.

### H12. Network probability mode combines competing transmission probabilities incorrectly

`src/solvers/network.jl:85-87,229-243`  
`src/solvers/discrete.jl:435-436,1961-1969,2286-2288`

Network construction sums reaction coefficients before applying `-log1p(-p)`. Well-mixed probability mode transforms each reaction separately.

**Reproducer.** `NetworkContact(2,[(1,2)])`, one susceptible, one infected, two transmission reactions `S+I→2I` and `S+I→I+E`, each with probability `.6`, plus `I→R` and `E→I` with unit parameters.

The network solver throws `DomainError` for probability `1.2`. The combined probability is `1-(1-.6)^2=.84`. With `.5` each, the network instead treats infection as certain.

**Fix.** Accumulate per-reaction log-survival hazards and use those hazards for destination attribution, including explicit handling of certain events.

### H13. Negative-binomial log PMF can be substantially positive

`src/observations.jl:475-492,650`

The Round 13 Stirling branch still subtracts large nearly equal terms. The strict branch threshold also leaves catastrophic gamma-function cancellation immediately outside that branch.

**Reproducer.**

```julia
observation_loglikelihood(
    NegativeBinomialReporting(1.,1e20), [1e15], [10^15])
```

Returns approximately `81718`, versus the high-precision value `-18.18833173`. Inside the new Stirling branch, `y=μ=10^16`, `ϕ=10^23` returns `30`, versus approximately `-19.33962`.

A positive log PMF is impossible.

**Fix.** Use a centered negative-binomial deviance expression with Stirling corrections for large operands, including the factorial term, preserving the promoted numeric type.

## Medium Bugs

### M1. `beta_interval(max_beta=0.)` can loop forever

`src/solvers/final_size.jl:574-588,596-616,825-836,858-873`

**Reproducer.** Use H10's two-class model with ordinary unit transmission coefficients, `z_obs=0`, `max_beta=0.`.

The upper search starts at zero. `z_of_c(0)=0` and `z_of_c(Inf)=2`, so the expansion loop repeatedly performs `0.0 *= 2.0`. This follows directly from the loop guards.

**Fix.** Validate `max_beta > 0` before starting either search.

### M2. FCLT recomputes an inconsistent time grid

`src/volterra_limits.jl:392-394,729-747`

**Reproducer.** Ordinary SIR, horizon `(0.,1.)`.

```julia
to_volterra_fclt(prob; dt=.0205, n_paths=20)
```

Throws `BoundsError`. The FLLN computes 49 steps, then FCLT recomputes `ceil(Int,1/(1/49))` as 50 because the quotient is `49.00000000000001`.

**Fix.** Reuse the original setup or preserve its integer step count.

### M3. Hybrid interventions execute future pulses prematurely

`src/solvers/hybrid.jl:3875-3878,3967-3973`

**Reproducer.** SIR with `S₀=I₀=1`, unit rates, horizon `1e-13`, two interventions at `1e-14` and `8e-14`, each adding one infected individual.

```julia
StatePulse(:add, nothing, :I, 1, false)
```

With `saveat=[0.,4e-14,1e-13]`, infected counts are `[1,3,3]` instead of `[1,2,3]`. The fixed `+1e-13` tolerance merges distinct interventions.

**Fix.** Drain only interventions whose scheduled time has been reached.

### M4. Discrete time tolerance skips entire horizons and executes future exits

`src/solvers/discrete.jl:821-822,894,1213-1214,2091,2329-2330,2812,2921-2922`

The tolerance reaches one quarter of `dt` at small scales.

**Reproducers.**

- SIR, `S₀=I₀=1`, `β=1e16`, `γ=1e15`, `dt=1e-12`, horizon `1e-13`. The solver returns only the initial state.
- `dt=1e-14`, horizon `7.6e-15`, probability-mode recovery `γ=1`. Recovery scheduled at `1e-14` executes before the horizon in well-mixed, network and household solvers.

**Fix.** Use scale-sensitive floating-point comparisons and prohibit draining events beyond the actual horizon.

### M5. Native discrete and chain-binomial solvers disagree on partial final steps

`src/solvers/discrete.jl:245-251,894-907,1213-1214`  
`src/convert.jl:2351-2363`  
`vignettes/15_problem_converters.qmd:16`

**Reproducer.** SIR, `S₀=I₀=1`, `β=γ=100`, `dt=1`, horizon `.5`.

| Solver | Final `[S,I,R]` |
|---|---|
| `SellkeDiscrete()` | `[0,2,0]` |
| `SellkeChainBinomial(dt=1.)` | `[0,1,1]` |

Native transmission uses the shortened interval but Markov recovery remains rounded to the full grid. The converter uses recovery probability `1-exp(-50)`.

**Fix.** Apply the shortened interval consistently to Markov clocks or require aligned horizons for both engines. Qualify the vignette's exact-equivalence claim accordingly.

### M6. Zero-duration infectious founders transmit in discrete mode

`src/solvers/discrete.jl:151-155,254-255,904-909,1213-1214`

**Reproducer.** SIR with `S₀=I₀=1`, `β=γ=1`, recovery `Dirac(0.)`, probability mode, one step.

Returns `[0,1,1]` instead of `[1,0,1]`. The recovery is scheduled at zero, but infection hazards are evaluated before the heap is drained.

**Fix.** Process zero-time autonomous cascades before initial hazard evaluation.

### M7. NCP-SMC initialization collapses narrow priors and retains infinite log priors

`src/inference_ncp.jl:584-591,992-1004,1129-1135`

**Reproducer.** Ordinary SIR with `S₀=I₀=1`.

```julia
ncp_smc(prob, [:β=>d], sol->0.;
        n_particles=32, n_rejuv=0)
```

- `d=Uniform(0.,1e-310)` produces 32 identical midpoint samples. Both boundary distances are floored at `1e-300`.
- `d=Beta(1.,.01)` produces 20 infinite stored log priors out of 32. Subsequent finite-density proposals from these particles have nonfinite acceptance ratios and cannot be accepted.

**Fix.** Preserve positive representable boundary distances, handle rounded endpoints explicitly, and verify the transformed initial density before accepting particles.

### M8. Equilibrium sampling loses tiny but consequential discrete tail mass

`src/distributions.jl:1566-1586`

**Reproducer.**

```julia
d = DiscreteNonParametric([1.,1e18],[1.,1e-18])
maximum(Sellke._sample_euler_lotka_single(
    SellkeNoise(11,1), d, 0., UInt64(i), 0) for i=1:100)
```

Returns approximately `.967`. The second interval contributes approximately half the equilibrium mass because `1e-18 × 1e18 ≈ 1`. Forward subtraction from `1.0` eliminates it completely.

**Fix.** Compute survival probabilities using reverse cumulative sums of the atom probabilities.

### M9. Euler–Lotka rescaling fails for inverse-Gaussian dwell distributions

`src/laplace.jl:1541-1549,1564-1567`

**Reproducer.**

```julia
euler_lotka_r(InverseGaussian(1e150,1e150), 2.)
```

Throws a root-bracketing error. The correct result is approximately `1.08211104947e-150`. Computing variance first overflows, although the dimensionless squared coefficient of variation `μ/λ` is exactly 1.

Additionally, `euler_lotka_r(Pareto(1.,1.),1.)` returns zero before enforcing its finite-mean requirement.

**Fix.** Compute inverse-Gaussian `CV²` directly as `μ/λ` and validate the mean before the near-critical return.

### M10. Inverse-Gaussian frailty retains overflow and origin failures

`src/laplace.jl:294-305,361-363,425-429,587,653-654`

**Reproducers.**

| `σ²` | `mean_a` | `H` | Observed failure |
|---:|---:|---:|---|
| 1 | `1e308` | `1e-308` | Survival 0 instead of `exp(-1)` |
| `1e308` | `.1` | 0 | Survival `NaN` instead of 1 |
| `1e308` | `1e102` | 1 | Effective hazard 0 instead of `.0707107` |

Intermediate products overflow despite representable results. The derivative helpers also bypass the stabilized survival calculation.

**Fix.** Share a scaled evaluation of `sqrt(1+2σ²H/μ)` across survival and derivatives. Evaluate products in a safe order and enforce the origin identities.

### M11. Discrete dwell Laplace transforms return impossible values

`src/laplace.jl:1264-1277`

**Reproducers.**

```julia
dwell_laplace(Geometric(1e-20), 1e-20)            # Inf
dwell_laplace(NegativeBinomial(2.,1e-20), 1e-20) # Inf
dwell_laplace(Binomial(10^18,.5), 1e-18)         # 1
```

Correct values are approximately `.5`, `.25` and `exp(-.5)`. The geometric denominator rounds to zero and the binomial base rounds to one.

**Fix.** Use `p-(1-p)*expm1(-s)` for the geometric denominator and `exp(n*log1p(p*expm1(-s)))` for the binomial transform.

### M12. Generic dwell quadrature misses lower-tail boundary layers

`src/laplace.jl:1465-1474`

**Reproducer.**

```julia
dwell_laplace(Beta(1.,1.), 1e12)
```

Returns zero. The distribution is uniform, so its transform is `(1-exp(-1e12))/1e12 ≈ 1e-12`.

Every initial quadrature node underflows, allowing the adaptive error estimate to report convergence.

**Fix.** Introduce a lower-tail split based on the distribution's scale and `s`, resolving the region where `s*quantile(d,u)` is order one.

### M13. Saltation sensitivity misses a finite threshold crossing

`src/gradients.jl:136,144-149`

**Reproducer.**

```julia
hybrid_saltation_sensitivity(
    1.,0.,1.,2.,1.,0.,1e308; T=400.)
```

Returns `crossed=false`. The crossing is at approximately `354.945`, from `log(1+2×10^308)/2`. The supposedly stabilized logarithmic branch first multiplies `k*Q`, overflowing.

**Fix.** Compute `log(abs(k))+log(Q)-log_rate0` directly.

### M14. Message-passing RK4 silently converts numerical instability into zero transmission

`src/gradients.jl:1152-1156,1227,1246,1257-1266`

**Reproducer.**

```julia
network_sir_message_passing(
    [0. 0.; 200. 0.], [0.,0.], [1], (0.,.02)
).S[end,2]
```

Returns `1.0`. This single-edge tree has exact susceptibility `exp(-4)≈.0183156`. The RK4 stability polynomial gives 5 at `-4`, which is silently clamped to 1.

**Fix.** Subdivide unstable steps or reject them with a clear numerical error. Avoid using output clipping to conceal instability.

### M15. `waning_flln` has incompatible initial-state and short-horizon calculations

`src/waning.jl:793-811,845-852`

**Reproducers.**

```julia
waning_flln(.1, Dirac(0.), ExponentialWaning(1.),
            (0.,1e-18))
```

Throws `InexactError` converting `5e19` to `Int`. The default age horizon is at least 50 independently of simulation length.

```julia
waning_flln(.1, Dirac(0.), ExponentialWaning(100.),
            (0.,1.); S0=0., I0=100.).S_eff[1]
```

Returns approximately `99.326` instead of zero. Instantaneous recoveries have age zero, but the positive-horizon path uses the first age-bin midpoint. The zero-horizon branch correctly uses `waning_curve(0)`.

**Fix.** Bound the reachable age grid before integer conversion and evaluate initial susceptibility at actual age zero.

## Low Bugs & Doc/Vignette Errors

### L1. Spatial distance and normalization overflow

`src/contact.jl:277,305-321,329-344`

**Reproducers.**

```julia
SpatialKernel([0. 2e200], x->1.; cutoff=1e200)
SpatialKernel([0. 1. 2.], x->1e308; normalize=true)
```

The first admits an out-of-range edge because `Inf <= Inf`. The second loses normalized edges because the row sum overflows. Each normalized weight should be `.5`.

**Fix.** Compute distances using scaled norms and normalize weights after dividing by the row maximum.

### L2. DSA log-likelihood overflows before taking logarithms

`src/experimental.jl:251-257`

**Reproducer.**

```julia
Sellke.Experimental.dsa_loglikelihood(
    Sellke.Experimental.DSASpec(1.,1.,1.),
    [1e-310], 1e-310)
```

Returns `Inf` instead of approximately `713.8`. The density-to-attack-probability ratio overflows.

**Fix.** Replace `log(fi/τ_T)` with `log(fi)-log(τ_T)`.

### L3. Negative-binomial zero-count likelihood spuriously returns `-Inf`

`src/observations.jl:455-456`

**Reproducer.**

```julia
Sellke._logpmf_negbin_mean_disp(0, 1e300, 1e-20)
```

Returns `-Inf`. The correct value is approximately `-7.36827e-18`. The ratio `μ/ϕ` overflows before `log1p`.

**Fix.** Evaluate the logarithmic ratio through a stable softplus of `log(μ)-log(ϕ)`.

### L4. Rare-event posterior integration excludes prior mass at the threshold

`src/rare_events.jl:825-828,857-867`

**Reproducer.**

```julia
rare_event_exceedance_posterior(
    1, 1, Dirac(1.), 1, Dirac(5.912276902846886);
    n_samples=1)
```

The default tape's critical parameter equals that prior atom. The estimate is zero although the documented crossing event includes equality and therefore has conditional probability one.

`ccdf(d,x)` computes `P(X>x)`.

**Fix.** Evaluate the inclusive upper tail for discrete priors, retaining the continuous-prior path.

### L5. Transmission-tree vignette incorrectly promises binary Newick output

`vignettes/24_transmission_trees_and_diagnostics.qmd:47`  
`src/tree.jl:343-349`

**Reproducer.** Export a transmission forest with three founders and no secondary infections. The serializer emits one root with three children, a polytomy.

**Fix.** State that transmission splits are binary and multiple founders may share a multifurcating artificial root.

## Performance & Inefficiencies

### P1. Volterra competing-clock setup repeatedly enumerates earlier discrete atoms

`src/volterra_limits.jl:136-145,289-291`  
`src/distributions.jl:562-568,601-618`

Each interval reconstructs discrete atoms from the beginning of support through its upper endpoint, then filters out previous intervals. This happens for both initial and midpoint kernels.

For competing geometric clocks with `p=1e-5`, unit steps and a horizon below the survival cutoff, the enumeration performs approximately `1+2+⋯+n` iterations per grid, giving **quadratic atom-enumeration work** and repeated temporary allocations.

**Fix.** Collect the ordered atom support once per kernel and select each interval's range using advancing indices or binary search.