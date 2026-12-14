# Sellke.jl — Round 10 Bug-Hunting & Regression Audit

**Audited commit:** `b709b209984656a745f5d1d2b7f50cfd518cfbf3`  
**Runtime:** Julia 1.13.4, using `/Users/sdwfrost/.juliaup/bin/julia --project=.`  
**Round 9 regression tests:** 103,271 passed, zero failures  
**Repository integrity:** No files modified. The tracked diff remained empty, and the pre-existing untracked files were unchanged.

Every finding below was reproduced live in Julia. Numerical reference values were checked independently where applicable.

| Severity | Confirmed findings |
|---|---:|
| Critical | 0 |
| High | 11 |
| Medium | 12 |
| Low and documentation | 6 |
| Performance | 3 |

## Critical Bugs

None

## High Bugs

### H1. Deterministic competing-risk draws become effectively identical — Round 9 regression

**Locations:** `src/noise.jl:549–574,590–593,707–713`, `src/distributions.jl:911–922`

The new bit packing makes integer indices distinct, but places the competing-risk sub-index in bits 51–61. Base-2 radical inversion consequently places its contribution at or below floating-point precision.

For a fixed individual, different competing dwell distributions now receive almost identical quantiles.

```julia
dn = DeterministicSellkeNoise(dwell_mode=:stratified)
[draw_uniform(dn, LANE_DWELL, 1, k, 1) for k in (1,2,64,128)]
```

Observed:

```julia
[0.5000000000000002, 0.5000000000000001, 0.5, 0.5]
```

The population-level consequence is substantial.

```julia
rn = @sellke_network begin
    ~ Weibull(2.,1.), I --> A
    ~ Weibull(2.,2.), I --> B
end
p = SellkeProblem(rn, [:I=>1000,:A=>0,:B=>0], (0.,10.), [])
deterministic_sellke(p).u[end]
```

- Deterministic result: `[0,1000,0]`
- Ordinary Sellke simulation, seed 1: `[0,810,190]`
- Exact independent competing-risk probabilities: `P(A)=0.8`, `P(B)=0.2`.

Because both Weibulls have the same shape, effectively sharing their quantile makes the smaller-scale distribution win every race. Increasing population size does not resolve this structural dependence.

### H2. Weibull Laplace quadrature produces impossible probabilities and incorrect branching predictions — Round 9 regression

**Locations:** `src/laplace.jl:1096–1127,1224–1233,1250–1260`

The new fixed-panel quadrature for Weibull shape greater than one fails to resolve concentrated densities. Even its normalization can be grossly incorrect.

```julia
d = Weibull(100.,1.)
dwell_laplace(d, 1e-6)
branching_extinction_prob(d, 2.)
euler_lotka_r(d, 2.)
```

| Quantity | Sellke.jl | Independent numerical reference |
|---|---:|---:|
| Laplace transform at `1e-6` | 1.825204 | 0.999999 |
| Extinction probability | 1.000000 | 0.206382 |
| Euler–Lotka growth rate | ≈ 0 | 1.602576 |

The reference calculation used 100,000 midpoint quantiles and independent root finding.

This also affects ordinary, less concentrated distributions. `dwell_laplace(Weibull(1.5,1.),1e-6)` returned `1.000100269`.

A Laplace transform of a nonnegative random variable cannot exceed one at positive `s`.

### H3. Multi-hit final-size solver still selects the wrong equilibrium near a fold

**Location:** `src/laplace.jl:677–725`

The 512-point linear plus 256-point logarithmic scan can miss a narrow negative interval between two roots. The fallback monotone iteration is limited to 400 iterations, which can be insufficient near a fold.

```julia
m = MultiHitThreshold(Gamma(2,1))
A = exp(0.5) / 0.5
B = 0.5 - (exp(0.5)-1.5)/0.5 - 1e-7

laplace_final_size_by_scale(m, A+B;
    s0=A/(A+B), i0=B/(A+B))
```

Observed:

```julia
total_hazard = 2.649125538330887
final_size   = 0.6990194998951695
```

The fixed-point residual is

\[
g(h)=A[1-e^{-h}(1+h)]+B-h.
\]

Here, `g(0)>0` and `g(0.5)=-1.0000000011e-7`. Independent Brent root finding on `[0,0.5]` gives:

```julia
total_hazard = 0.4995528863670674
final_size   = 0.08485586750083159
```

The returned upper equilibrium satisfies the residual check but is physically inaccessible from the specified initial condition. The final-size error exceeds 61 percentage points.

### H4. Strict Gaussian inference can be silently bypassed through forwarded `noise` keywords

**Locations:** `src/inference_ncp.jl:395–405,710–713,927–931,1330–1334`, `src/discrete_methods.jl:563–568`

The census and inference implementations call `solve` with the internally constructed noise followed by `kwargs...`. Julia gives precedence to the later keyword.

An externally supplied `noise` therefore replaces both the census wrapper and the Gaussian latent tape.

Using the following standard SIR problem:

```julia
sir = @sellke_network begin
    @parameters β γ N
    β/N, S + I --> 2I
    γ, I --> R
end

p = SellkeProblem(sir, [:S=>10,:I=>2,:R=>0], (0.,10.),
                  [:β=>0.6,:γ=>0.2,:N=>12.])
```

I ran:

```julia
ll = s -> s[:S][end] == 10 ? 0. : -10.

ncp_smc(p, [:β=>Uniform(.59,.61)], ll;
        n_particles=16, noise=SellkeNoise(1,1))
```

Observed `log_evidence = 0.0`. Without the overriding tape, the same run returned `-2.9931703175`.

Instrumenting the likelihood confirmed that every one of 80 evaluations with the override used the fixed tape and returned ten susceptibles. A direct check of `sol.noise` also confirmed that the Gaussian noise had been replaced.

This circumvents Round 9's explicit protection against inference conditional on frozen randomness.

### H5. Discrete parameter priors silently produce posterior samples outside their support

**Locations:** `src/inference_ncp.jl:560–583,737–751,948–957,1356–1368`, `src/discrete_methods.jl:583–595`

All five inference entry points accept `UnivariateDistribution`. Their continuous logit/log transformations and continuous random-walk proposals are invalid for discrete priors.

```julia
priors = [:β=>DiscreteUniform(1,2)]
ll = s -> 0.0
```

Using the SIR problem from H4 and a constant likelihood, the posterior must equal the prior.

| Method | Observed samples |
|---|---|
| `ncp_elliptical_slice`, 6 samples, burn-in 1 | All `1.000000000001` |
| `ncp_smc`, 16 particles | `1.000000000001` and `1.999999999999` |
| `centered_da_mcmc`, 4 samples, burn-in 0 | All `1.5` |
| `asis_sellke_mcmc`, 4 samples, burn-in 0 | All `1.5` |
| `discrete_episode_mcmc`, 6 samples, burn-in 1 | All `1.5` |

Every reported value is outside the support `{1,2}`.

In particular, the centered and discrete samplers initialize at the prior mean, accept the finite observation likelihood, and remain stuck at a zero-prior-density parameter.

### H6. Volterra converters silently discard autonomous reaction counters

**Locations:** `src/volterra_limits.jl:113–124,507–519,840–847`

The autonomous kernel stores a single destination per route. Autonomous exits are subsequently propagated only into that destination, losing additional counter increments in the reaction's net stoichiometry.

```julia
rn = @sellke_network begin
    1., S + I --> 2I
    1., I --> R + C
end

p = SellkeProblem(rn, [:S=>0,:I=>10,:R=>0,:C=>0],
                  (0.,1.), []; counter_species=[:C])
```

Verified:

```julia
can_convert_volterra(p)       # true
to_volterra_flln(p).u[end]
```

Observed:

```julia
[0.0, 3.6787944117, 6.3212055883, 0.0]
```

The exact invariant is `C(t)=R(t)`. Hence `C(1)` must be `6.3212055883`.

All four tested FCLT paths likewise retained `C=0` while their recovery counts varied. The ordinary order-statistic solver correctly produced `[0,3,7,7]`.

### H7. Distinct competing Dirac exits can produce a fictitious 50/50 routing split

**Locations:** `src/volterra_limits.jl:152–190,242–246,803–813`

Round 9 rejects coincident Dirac atoms. Distinct atoms within the same numerical interval remain incorrectly handled.

```julia
rn = @sellke_network begin
    ~ Dirac(1.01), I --> R1
    ~ Dirac(1.02), I --> R2
end
p = SellkeProblem(rn, [:I=>20,:R1=>0,:R2=>0], (0.,2.), [])
```

Using default `dt=0.05`:

| Solver | Terminal state |
|---|---|
| `SellkeOrderStat()` | `[0,20,0]` |
| `to_volterra_flln` | `[0,10,10]` |

Both survival functions jump to zero in the same grid cell. The midpoint product-rule weights assign equal exit mass to each destination.

The earlier deterministic exit must win with probability one. The FCLT implementation additionally generates artificial routing fluctuations, with one verified path ending at approximately `(R1,R2)=(12.48,7.52)`.

### H8. Zero waning rate generates nonexistent reinfections and an endemic equilibrium

**Locations:** `src/waning.jl:30–39,156–160,629–635,646–670,725–726,787–793`

`ExponentialWaning(0.)` is valid and identically zero. `_waning_asymptotic_sus` nevertheless returns `max_sus`, normally one.

```julia
w = ExponentialWaning(0.)

waning_endemic_equilibrium(2., Exponential(), w)
```

Observed:

```julia
R0_reinf = 2.0
endemic = true
I_star = 6.2499999609375e-9
```

The correct reinfection reproduction number is zero, and the mean reinfection waiting time is infinite.

The FLLN consequence is much larger:

```julia
waning_flln(2., Dirac(100.), w, (0.,3.);
    dt=.5, a_max=1., S0=0., I0=.5, R0_init=.5).I
```

Observed:

```julia
[0.5, 0.5, 0.696735, 0.848910, 0.935352, 0.974629, 0.990427]
```

There are no naive susceptibles, recovered hosts remain completely immune, and nobody recovers during the horizon. Infectious prevalence must remain exactly `0.5`.

### H9. Rare-event SIR extraction accepts an autonomous reinfection cycle

**Locations:** `src/rare_events.jl:447–475,671–678`

The precursor check accepts `E → I`, while the infectious-exit check rejects only direct `I → S` re-entry. Together they incorrectly accept `I → E → I`.

```julia
rn = @sellke_network begin
    1., S + I --> 2I
    1., I --> E
    1., E --> I
end
p = SellkeProblem(rn, [:S=>1,:I=>1,:E=>0], (0.,20.), [])

rare_event_final_size(p, 1; n_samples=5000)
```

Observed probability: `0.5023431 ± 0.004072`.

The original infective returns from `E` indefinitely until transmission succeeds. Its cumulative infectious exposure diverges almost surely, giving an ultimate infection probability of exactly one.

The extractor reduces the process to a single exponential infectious period, giving the incorrect probability `1/2`.

### H10. SIR parameter extraction accepts nonlinear transmission that passes the two-point probes

**Locations:** `src/rare_events.jl:392–436`, `src/deterministic.jl:238–269`

The checks evaluate infectious counts of one and two. They cannot establish linearity beyond those two states.

```julia
rn = @sellke_network begin
    (1+(I-1)*(I-2)), S + I --> 2I
    1., I --> R
end
p = SellkeProblem(rn, [:S=>1,:I=>3,:R=>0], (0.,1.), [])
```

Both extractors accept this model.

The actual per-susceptible hazard at `I=3` is nine. The extracted linear hazard is three.

Verified:

- `continuum_sellke` initial numerical hazard slope: `2.999999999998`.
- `rare_event_final_size(p,1;n_samples=5000)`: `0.876317 ± 0.002024`.
- Independently enumerated CTMC infection probability: `0.9375`.

The exact probability follows directly from the probability that all three recoveries precede infection:

\[
1-\frac{3}{9+3}\frac{2}{2+2}\frac{1}{1+1}
=0.9375.
\]

### H11. Retrospective counterfactuals apply a state pulse twice at the conditioning time

**Locations:** `src/sensitivity.jl:639–640,655–663`, `src/solvers/hybrid.jl:3574–3581,3764–3768`

`observed_sol(t_int)` returns the right-continuous state after the pulse. The baseline remake retains the original interventions, and the hybrid initialization applies pulses at its new start time again.

```julia
iv = InterventionProgram([transfer_pop(:S=>:R,3; at=2.)])

p = SellkeProblem(sir, [:S=>10,:I=>0,:R=>0], (0.,10.),
                  [:β=>.6,:γ=>.2,:N=>10.]; interventions=iv)

s = solve(p, SellkeHybrid())

retrospective_counterfactual(
    p, s, 2., ScheduledIntervention[],
    x -> x[:S][end]; n_replicates=2
).counterfactual
```

Observed:

```julia
s(2.) = [7,0,3]
mean_base = 4.0
mean_alt  = 7.0
mean_diff = 3.0
```

With no infectives or subsequent interventions, both continuations must retain seven susceptibles. The correct contrast is zero.

## Medium Bugs

### M1. The new eight-bit stage bound crashes ordinary heterogeneous populations

**Locations:** `src/noise.jl:553–560,590`, `src/solvers/individual.jl:652,663–664`

Some noise lanes use `step` for the individual index, rather than a compartment stage.

```julia
rn = @sellke_network begin
    @species S(t) [susceptibility=Gamma(2.,.5)] I(t) R(t)
    .01, S + I --> 2I
    1., I --> R
end

p = SellkeProblem(rn, [:S=>257,:I=>1,:R=>0], (0.,1.), [])
deterministic_sellke(p)
```

Verified failure:

```text
ArgumentError: _det_draw_index: stage index 257 exceeds 8-bit limit (256).
```

The ordinary individual solver succeeds. Labelled deterministic simulation also fails with 258 susceptibles because Fisher–Yates uses the permutation iteration as `step` at `src/noise.jl:310–316`.

### M2. `coupled_fd_gradient` contains the copied score-function guard — Round 9 regression

**Location:** `src/gradients.jl:533–538`

Using the H4 SIR problem:

```julia
piv = remake(p; interventions=[
    ScheduledIntervention(1., [:β=>0.])
])

coupled_fd_gradient(piv, :β, s->s[:S][end]; n_replicates=2)
```

The function throws an error stating that `score_function_gradient` does not support interventions and recommending `coupled_fd_gradient`.

This guard executes before coupling selection, blocking the ordinary Sellke finite-difference path. The corresponding hybrid simulation succeeds.

### M3. Auxiliary gradients and the exact CTMC oracle both lose negative boundary derivatives

**Locations:** `src/gradients.jl:658–667`, `src/oracles.jl:160–169,191–193,235–238`

```julia
rn = @sellke_network begin
    @parameters θ
    (1-θ), S + I --> 2I
    1., I --> R
end

p = SellkeProblem(rn, [:S=>1,:I=>1,:R=>0], (0.,1.), [:θ=>1.])
```

Both calls returned zero:

```julia
auxiliary_path_gradient(p,:θ,u->u[1];n_replicates=10)
ctmc_sensitivity(build_ctmc_oracle(p),1.,:θ;f=u->u[1])
```

At the upper support boundary, `∂a/∂θ=-1`. The auxiliary implementation retains only positive derivatives on zero-rate reactions. The oracle likewise excludes the missing transition.

The exact left derivative is

\[
\frac{\partial E[S(1)]}{\partial\theta}\bigg|_{1^-}
=1-e^{-1}=0.6321205588.
\]

The oracle at `θ=0.999999` returned `0.6321200303`, confirming the discontinuity introduced by the implementation.

### M4. Hybrid saltation derivative suffers severe cancellation for small nonzero `η`

**Location:** `src/gradients.jl:123–149`

```julia
hybrid_saltation_sensitivity(1.,0.,1.,1e-9,1.,0.,1.)
```

Observed `dt_star_dη = -83.2403709056`.

For this input,

\[
t^*=\frac{\log(1+\eta)}{\eta},
\qquad
\frac{dt^*}{d\eta}
=\frac{\eta/(1+\eta)-\log(1+\eta)}{\eta^2}.
\]

A Julia `BigFloat` evaluation gave `-0.4999999993333333`.

The ordinary `log(1+x)` computation followed by subtraction of nearly equal terms amplifies the error by more than two orders of magnitude.

### M5. `continuum_sellke` silently ignores custom driven thresholds

**Locations:** `src/deterministic.jl:173–188,271–293`

```julia
rn = @sellke_network begin
    (1.0*I, ~ Dirac(5.)), S --> I
    1., I --> R
end

p = SellkeProblem(rn, [:S=>1,:I=>1,:R=>0], (0.,1.), [])
continuum_sellke(p).S[end]
```

Observed `0.4130017774`.

The initial infectious pressure cannot exceed one before time one. The threshold is five, so infection is impossible and the susceptible population must remain one.

The continuum converter uses the default exponential susceptibility map despite the model's explicit deterministic threshold.

### M6. `continuum_sellke` counts existing observation counters as recovered hosts

**Location:** `src/deterministic.jl:196–201,291–298`

Using H6's counter model with initial counts:

```julia
[:S=>2,:I=>1,:R=>0,:C=>5]
```

`continuum_sellke(p).R[1]` returned `5.0`.

The converter computes `N=sum(prob.u0)` and subsequently `R0_init=N-S0-I0`, incorrectly treating the counter's five historical events as five additional hosts.

### M7. Automatic Sobol decomposition omits driven outcome randomness

**Locations:** `src/sensitivity.jl:88–102`, `src/solvers/order_stat.jl:267–279`

```julia
rn = @sellke_network begin
    1., S + I --> A + I
    1., S + I --> B + I
end

p = SellkeProblem(rn, [:S=>1,:I=>1,:A=>0,:B=>0], (0.,50.), [])
pri = Pair{Symbol,Uniform{Float64}}[]
```

With 256 samples and bootstrap disabled, `sellke_sobol(p,pri,s->s[:A][end])` returned:

```julia
factors   = [:thresholds,:dwell]
ST        = [0.0,0.0]
total_var = 0.2504548373
```

Explicitly including `:branch` returned its total-order index as `0.974789`.

The automatic detector examines autonomous branching but misses the categorical draw for multiple driven outcomes. It consequently reports zero contribution from every selected lane despite substantial output variance.

### M8. Gaussian automatic dimensions cannot represent even a two-node network

**Locations:** `src/inference_ncp.jl:108–117,209–216,344–347`, `src/solvers/network.jl:356–362,379–383`

For a two-host SIR model with one susceptible and one infective:

```julia
alg = SellkeNetwork(NetworkContact([0. 1.;1. 0.]);
                    initial_infected=[1])

ncp_smc(p, [:β=>Uniform(.5,1.)], s->0.;
        alg=alg, n_particles=16)
```

The automatic layout reserves one threshold. The network initialization draws thresholds for both nodes.

Verified failure:

```text
ArgumentError: GaussianSellkeNoise inference encountered
unmapped/out-of-range noise lane(s) [:q_ind]
```

The network solver is explicitly whitelisted, but its node-indexed representation is incompatible with the automatically generated dimensions.

### M9. `ncp_smc` silently uses incomplete trajectories in its likelihood

**Locations:** `src/inference_ncp.jl:927–932`, `src/solvers/order_stat.jl:209–218`

Using the H4 SIR model with `β=4`, horizon `100`, and two initial infectives:

```julia
ncp_smc(p, [:β=>Uniform(3.,4.)],
        s->s[:R][end]>=2 ? 0. : -10.;
        n_particles=16, maxevents=1)
```

Observed `log_evidence = -10.0`.

A direct solver check returned `ReturnCode.MaxIters` at time `0.0003266978`, with only one recovery recorded.

The inference implementation evaluates the likelihood without checking the return code. The one-event cap makes the observation impossible on every truncated trajectory, although both founders recover by time 100 with probability exceeding `0.999999995`.

### M10. QMC accepts an algorithm that discards its entire randomized tape

**Locations:** `src/deterministic.jl:125–139,359–388`

```julia
p = SellkeProblem(sir, [:S=>1,:I=>1,:R=>0], (0.,1.),
                  [:β=>1.,:γ=>1.,:N=>2.])

qmc_ensemble(p,s->s[:S][end],16;alg=DeterministicSellke())
```

All eight shift means equal `1.0`, giving an estimated standard error of zero.

The independently evaluated CTMC expectation is `0.7410433867`.

`qmc_ensemble` supplies a `QMCSellkeNoise`, but `DeterministicSellke` discards every non-deterministic tape. The resulting estimator violates the documented unbiased randomized-shift contract.

### M11. Frailty diagnostic changes from multi-hit to homogeneous as the grid is refined

**Location:** `src/laplace.jl:1327–1362`

```julia
H = range(0.,2.;length=10001)
diagnose_frailty_vs_multihit(H, exp.(-H.^2))
```

Observed:

```julia
classification  = :homogeneous
slope           = 1.9999999999999953
frac_increasing = 0.0
```

The curve has exact hazard `h_eff(H)=2H`, increasing from zero to four.

With eleven grid points, the same function correctly returns `:multihit_violation`. At higher resolution, every adjacent hazard increment falls below the fixed tolerance, so the implementation incorrectly declares homogeneity despite the unchanged global slope.

### M12. Off-grid observations silently use stale states and can turn a finite likelihood into `-Inf`

**Locations:** `src/problem.jl:333–344`, `src/observations.jl:191–200,225–243,572–573`

Using M10's two-host SIR model:

```julia
s = solve(p,SellkeOrderStat();
          seed=3, saveat=[0.,.5], save_events=true)
```

The saved ledger records a recovery at `0.7513422904`. Nevertheless:

```julia
observed_signal(s,[0.,1.];species=:R)     # [0.0]
observed_signal(s,[0.,1.];species=:I=>:R) # [1.0]
```

For `PoissonReporting(1.)` and observed count `[1]`, the respective likelihoods are `-Inf` and `-1.0`.

The full-resolution solution also gives `-1.0`. Species-based extraction silently extrapolates the last saved state, even when the exact event ledger is available.

## Low Bugs & Doc/Vignette Errors

### L1. Gaussian `draw_dwell` still clips the exponential upper tail

**Locations:** `src/noise.jl:157–167`, `src/inference_ncp.jl:159–168,433–439`

```julia
g = GaussianSellkeNoise(fill(10.,4),1,3;strict=true)

draw_exp(g,LANE_DWELL,1,0,1)       # 53.2312851505
draw_dwell(g,Exponential(),1,0,1)  # 36.0436533891
```

The generic dwell implementation reconstructs the exponential from a clipped uniform, bypassing the new stable Gaussian exponential transform. Identical coordinates consequently produce inconsistent unit-exponential draws.

### L2. All-infected networks return `NaN` gradients

**Location:** `src/gradients.jl:1001–1004,1059–1062`

```julia
randomized_cavity_gradient(zeros(1,1),[1.],[1],1.;
                           n_replicates=4)
```

Both estimated expectation and gradient were `NaN`.

There are zero susceptible nodes, so `scale_k=0/0`. Secondary infections and their derivative are identically zero.

### L3. Zero-duration waning FLLN crashes

**Location:** `src/waning.jl:715–725`

```julia
waning_flln(2.,Exponential(),ExponentialWaning(1.),(0.,0.))
```

Verified `InexactError: Int64(Inf)`.

The validation permits equal endpoints, but `h=0` makes the age-grid calculation divide by zero.

### L4. Nonpositive `max_temps` returns an untempered prior with false evidence

**Locations:** `src/inference_ncp.jl:898–901,961–964,996,1100–1106`

```julia
ncp_smc(p,[:β=>Uniform(.1,1.)],s->-3.;
        n_particles=16,max_temps=0)
```

Observed `log_evidence = 0.0`.

The constant likelihood makes the exact log evidence `-3.0`. The tempering loop is skipped entirely, and initialization values are returned as a completed result.

### L5. Documented QMC constructor raises `MethodError`

**Locations:** `src/noise.jl:717–724,733–751`

The documented invocation is:

```julia
QMCSellkeNoise(1;shift_seed=2)
```

Julia returned `MethodError`. The implementation provides an all-positional constructor and an all-keyword constructor, without the documented mixed form.

### L6. Discrete oracle's documented three-argument callback fails

**Locations:** `src/discrete_methods.jl:132–133,161`

```julia
o = build_discrete_sir_oracle(1,1,.2,.1)
discrete_oracle_propagate(o,1;f=(s,i,r)->i)
```

Verified `MethodError`.

The docstring specifies a callable `(S,I,R) -> Real`, while the implementation invokes `f(st)` with one tuple. The equivalent `f=st->st[2]` succeeds.

## Performance & Inefficiencies

### P1. Uniformization can perform 100,001 iterations because of accumulated rounding error

**Location:** `src/oracles.jl:412–433`

Termination uses `1-sum_w > tol`. Accumulated log-weight rounding can leave `sum_w` permanently below `1-tol`, even after all remaining representable Poisson weights vanish.

Using the two-state oracle from M3, with maximum exit rate one:

| `t` | Iterations | Warmed-up allocations |
|---:|---:|---:|
| 100 | 184 | 15,264 bytes |
| 200 | 100,001 | 8,000,624 bytes |
| 500 | 100,001 | 8,000,624 bytes |
| 1,000 | 1,237 | 99,504 bytes |

At `t=200`, the accumulated weight stalled at `0.9999999999999457`. The loop continued until its emergency iteration cap, repeatedly performing and allocating matrix-vector products.

### P2. Every Gaussian noise construction makes two full latent-vector copies

**Location:** `src/inference_ncp.jl:63`

```julia
zv = Float64.(collect(z))
```

For an existing `Vector{Float64}`, `collect` copies the vector and the broadcast creates another copy.

A warmed-up measurement for 100,000 coordinates allocated **1,605,760 bytes** per construction. This occurs repeatedly during ESS, SMC, discrete episode MCMC, and centered reconstruction.

### P3. Network message-passing RHS repeatedly recomputes exclusion products

**Location:** `src/gradients.jl:1136–1159`

Every outgoing edge recomputes the incoming-edge exclusion products using nested loops. A node with in-degree and out-degree `d` incurs \(O(d^3)\) work per RHS evaluation.

For a complete directed graph this becomes \(O(N^4)\) per RHS evaluation, repeated four times per RK4 step. The implementation also repeatedly scans the same incoming lists when only the excluded neighbor changes.

This is an algorithmic scaling issue separate from numerical correctness.

## Summary Verdict

**Round 9 remediation is incomplete.** Its dedicated regression suite passes, but the additional counterexamples demonstrate material remaining scientific correctness problems.

The most consequential findings are:

1. **Deterministic noise packing** destroys competing-risk dispersion and imposes an unintended 256-step limit.
2. **Laplace calculations** can return impossible transforms, incorrect extinction probabilities, and the wrong final-size equilibrium.
3. **Bayesian inference** can bypass strict noise validation, accept unsupported posterior values, and evaluate truncated trajectories.
4. **Volterra conversion** loses autonomous counters and misroutes deterministic competing exits.
5. **Rare-event reduction and waning calculations** accept models whose actual mathematical dynamics differ substantially from the computed results.

The vignette manifest validated all 29 entries, and the Julia code blocks passed syntax parsing. I did not execute the complete Quarto rendering workflow, every optional extension backend, or the entire package test suite. The findings are verified counterexamples from the requested audit, without a claim of exhaustive defect coverage.

**Read-only requirement satisfied.** HEAD remains `b709b20`, with no repository changes.