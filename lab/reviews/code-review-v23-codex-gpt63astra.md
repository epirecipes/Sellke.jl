## Summary

**Round 23 — 30 confirmed findings** at `HEAD = 46d1c2436b85f555f51bbb04623fd9ccc599db9c`.

| Severity | Count |
|---|---:|
| Critical | 0 |
| High | 7 |
| Medium | 18 |
| Low | 4 |
| Doc | 1 |
| **Total** | **30** |

I inspected the Round 22 diff across all 25 changed source files. There were no changed files under `ext/`. I also reviewed all 15 assigned Slice B files and tested the reported failures in Julia 1.13.4.

The most consequential findings are incorrect symbolic classification, silent population overflow, erroneous hybrid threshold crossings, lost simultaneous events, and substantially incorrect competing-risk probabilities.

**Audit notation.** `Δ` identifies findings involving Round 22 changes or incomplete fixes in those changes. It does not necessarily mean the defect originated in Round 22. B-M14 includes a direct comparison against the previous implementation establishing a regression.

### Per-file audit

| File | Status |
|---|---|
| **HEAD diff — `git show 46d1c24 -- src ext`** | B-H4, B-H5, B-H6, B-H7, B-M1, B-M3, B-M8, B-M12–B-M17, B-L1 |
| `src/adapter.jl` | B-L1 |
| `src/classify.jl` | B-H1, B-H2, B-M2 |
| `src/contact.jl` | CLEAN |
| `src/dsl.jl` | B-M3, B-M4, B-D1 |
| `src/interventions.jl` | B-M18 |
| `src/metadata.jl` | CLEAN |
| `src/problem.jl` | B-L1, B-L2, B-L4 |
| `src/stratify.jl` | B-H3 |
| `src/solvers/discrete.jl` | B-H2, B-H4, B-M7, B-M8, B-M9, B-L3 |
| `src/solvers/final_size.jl` | B-H2, B-M7, B-M10, B-M11 |
| `src/solvers/hybrid.jl` | B-H4, B-H5, B-H6, B-M1, B-M8 |
| `src/solvers/individual.jl` | B-H1, B-H2, B-H4, B-M7, B-M8 |
| `src/solvers/network.jl` | B-H4, B-M6, B-M7 |
| `src/solvers/order_stat.jl` | B-H4, B-M8 |
| `src/solvers/rtc.jl` | B-H4, B-M5, B-L2 |

Additional files covered by the shared diff audit:

| File | Status |
|---|---|
| `src/convert.jl` | CLEAN |
| `src/deterministic.jl` | CLEAN |
| `src/diagnostics.jl` | CLEAN |
| `src/discrete_methods.jl` | CLEAN |
| `src/distributions.jl` | B-H7, B-M12 |
| `src/experimental.jl` | CLEAN |
| `src/gradients.jl` | CLEAN |
| `src/inference_ncp.jl` | CLEAN |
| `src/laplace.jl` | B-M14, B-M15 |
| `src/lowrank_epn.jl` | CLEAN |
| `src/noise.jl` | CLEAN |
| `src/observations.jl` | B-M16 |
| `src/oracles.jl` | CLEAN |
| `src/rare_events.jl` | CLEAN |
| `src/sensitivity.jl` | B-M17 |
| `src/tree.jl` | B-M13 |
| `src/volterra_limits.jl` | CLEAN |
| `src/waning.jl` | CLEAN |

`CLEAN` means no confirmed finding within the requested audit scope. For additional files outside Slice B, that scope was the shared diff and its interactions.

### Reproducer setup

Run each reproducer with the following common prelude from the repository root using `/Users/sdwfrost/.juliaup/bin/julia --project=. -e '...'`.

```julia
using Sellke, Catalyst, Distributions

const K = Sellke
const P = SellkeProblem
const F = Base.require(Base.PkgId(
    Base.UUID("f6369f11-7733-5829-9624-2563aa707210"),
    "ForwardDiff"
))

ab = @reaction_network begin
    1.0, A --> B
end

rates23(r, p=[]) =
    K.compile_propensities(K.adapt_reaction_system(r), p)(
        [1, 0, 0], 0.0
    )
```

The `Base.require` call loads the installed ForwardDiff dependency without modifying the project. Outputs below retain the observed numerical values, with Julia display boilerplate omitted where appropriate.

## Findings

### Critical

None confirmed.

### High

#### B-H1 — A discontinuous infection hazard is certified as identically zero

**Locations**

- `src/classify.jl:674–692` — `_diagnostic_linearity_probe`
- `src/classify.jl:1160–1213` — `_classify_params_impl`
- `src/solvers/individual.jl:1387–1402` — `_individual_inner_loop!`

```julia
r = @reaction_network begin
    ifelse(I > 20, 100.0, 0.0), S --> I
    1.0, I --> R
end

p = P(r, [1,21,0], (0.0,1.0), [])
cp = K.compile_propensities(K.adapt_reaction_system(r), [])

@show cp([1,21,0], 0.0)
@show p.report.level p.report.proof_status
@show p.report.level1.B
@show solve(p, SellkeIndividual())[:S][end]
@show solve(p, SellkeRTC())[:S][end]
@show final_size(p).total_infected
```

**Observed**

```text
cp([1,21,0], 0.0) = [100.0, 21.0]
p.report.level = :final_size
p.report.proof_status = :proved
p.report.level1.B = Matrix{Float64}(undef, 1, 0)
Individual S[end] = 1
RTC S[end] = 0
total_infected = 0
```

**Expected.** The model must fail Level-1 certification. Its initial infection propensity is 100, and its per-capita infection hazard is not linear in `I`.

**Root cause.** Symbolic differentiation eliminates the discontinuous dependence. The numerical cross-check only generates species values between 0 and 16, so it never exercises the positive branch. The resulting empty infectious matrix silently removes infection from the accelerated solver.

**Fix.** Reject nonsmooth species-dependent expressions before granting the Level-1 linearity proof. Reuse `_has_nonsmooth_on_var` and require symbolic reconstruction of the hazard from its inferred coefficients.

---

#### B-H2 — Infectivity heterogeneity incorrectly suppresses vaccination

**Locations**

- `src/classify.jl:1042–1054` — `_classify_params_impl`
- `src/solvers/individual.jl:1387–1402` — `_individual_inner_loop!`
- `src/solvers/discrete.jl:445–465` — `_eval_discrete_step_hazards!`
- `src/solvers/final_size.jl:426–560` — `final_size`

```julia
r = @sellke_network begin
    @species I(t) [infectivity=Dirac(0.0)]
    100.0, S + I --> V + I, [sellke_role=:vaccination]
    ~ Dirac(1.0), I --> R
end

p = P(r, [:S=>1,:I=>1,:V=>0,:R=>0], (0.0,2.0), [])

@show p.report.level
@show [solve(p,a)[:V][end] for a in (
    SellkeIndividual(), SellkeOrderStat(),
    SellkeHybrid(), SellkeDiscrete(1.0)
)]
@show final_size(p).total_infected
```

**Observed**

```text
level = :final_size
V[end] = [0, 1, 1, 0]
total_infected = 0
```

**Expected.** The explicitly non-infection reaction uses the actual count of `I`. All four trajectories should vaccinate the susceptible on this tape.

**Root cause.** The classifier accounts for susceptibility heterogeneity on non-infection exits but misses infectivity heterogeneity on their catalysts. The Level-1 matrix path subsequently substitutes `u_eff[I] = 0` for the raw count. This contradicts the role-aware hazard plan documented at `individual.jl:620–622`.

**Fix.** Disqualify Level-1 acceleration when a non-infection exit depends on an infectivity-weighted species, unless the compiled representation can preserve raw and effective donor counts separately.

---

#### B-H3 — Stratification silently merges distinct species

**Locations**

- `src/stratify.jl:78–100` — `stratify_map`
- `src/stratify.jl:155–169` — `stratify`

```julia
r = @reaction_network begin
    1.0, A --> A_x
end

m = stratify_map(r, :g=>[:x_y,:y])
s = stratify(r, :g=>[:x_y,:y])

@show m
@show length(species(s))
@show reactions(s)
```

**Observed**

```text
:A   => [:A_x_y, :A_y]
:A_x => [:A_x_x_y, :A_x_y]

length(species(s)) = 3

A_x_y --> A_x_x_y
A_y   --> A_x_y
```

**Expected.** Two original species across two strata require four distinct species, or an explicit naming-collision error.

**Root cause.** `Symbol(base, :_, label)` is not injective. Both `(A,x_y)` and `(A_x,y)` produce `A_x_y`. Catalyst then aliases the generated symbols, creating unintended cross-stratum transitions.

**Fix.** Check uniqueness of all generated names against each other and retained names before constructing symbolic variables. Apply the same check to `stratify_map`, split parameters and generated mixing parameters.

---

#### B-H4 — Counter overflow corrupts all six trajectory solvers while returning Success Δ

**Locations**

| File | Function | Lines |
|---|---|---:|
| `src/adapter.jl` | `_is_valid_nonneg_int` | 549–556 |
| `src/solvers/individual.jl` | `_individual_inner_loop!` | 1757–1759 |
| `src/solvers/order_stat.jl` | `_order_stat_inner_loop!` | 325–327 |
| `src/solvers/hybrid.jl` | `_hybrid_inner_loop!` | 3072–3074 |
| `src/solvers/discrete.jl` | `_discrete_wellmixed_inner_loop!` | 1405–1407 |
| `src/solvers/network.jl` | `_simulate_network_graph` | 783–786 |
| `src/solvers/rtc.jl` | `_rtc_inner_loop!` | 323–326 |

```julia
r = @sellke_network begin
    @species C(t) [sellke_species=:counter]
    100.0, S + I --> 2I + C
end

p = P(r, [:S=>1,:I=>1,:C=>typemax(Int)], (0.0,1.0), [])

for a in (SellkeIndividual(), SellkeOrderStat(),
          SellkeHybrid(), SellkeDiscrete(1.0),
          SellkeRTC(), SellkeNetwork(complete_network(2)))
    s = solve(p,a)
    @show typeof(a) s.retcode s[:C][end]
end
```

**Observed for every solver**

```text
retcode = SciMLBase.ReturnCode.Success
C[end] = -9223372036854775808
```

**Expected.** The mathematical result is `9223372036854775808`, which is unrepresentable as `Int64`. The solver must detect overflow before committing the event.

**Root cause.** Round 22 correctly permits `typemax(Int)` at initialization. Event application still uses unchecked integer addition everywhere.

**Fix.** Centralize checked stoichiometric updates. Validate every affected entry with `Base.Checked.checked_add` before mutating any state entry. Use the same mechanism for population pulses and transfers.

---

#### B-H5 — CHV fires a threshold event eleven orders of magnitude too early Δ

**Location** — `src/solvers/hybrid.jl:2184–2211`, `_step_chv!`

```julia
r = @sellke_network begin
    1e-20, L --> A, [threshold=Dirac(1e-9)]
end

p = P(r, [1,0], (0.0,1.0), [])

for inv in (CHVInversion(), CalendarTimeInversion(),
            QuadratureInversion(),
            AnalyticInversion((u,g,a,b)->1e-20*(b-a)))
    s = solve(p, SellkeHybrid(inv); save_events=true)
    @show typeof(inv) s[:A] s.events.times s.final_pressure
end
```

**Observed**

```text
CHVInversion
A = [0, 1]
times = [1.0]
final_pressure = Dict(:L => 1.0e-20)

CalendarTimeInversion, QuadratureInversion, AnalyticInversion
A = [0, 0]
times = Float64[]
```

**Expected.** No event. The threshold is `1e-9`, whereas cumulative pressure is only `1e-20`.

**Root cause.** The Round 22 positive-pressure guard excludes exact zero. The subsequent comparison still uses `scale_q = max(1.0, abs(rq))` and a tolerance of at least `1e-9`. A calendar-limit stop is consequently misidentified as a threshold hit.

**Fix.** Distinguish the actual stopping surface and require a crossing bracket or independently certified threshold hit. Scale the comparison to the threshold and integration error in pressure units.

---

#### B-H6 — Hybrid loses simultaneous threshold events at the terminal time Δ

**Location** — `src/solvers/hybrid.jl:2722–2753,2768–2777,2941–2949`, `_hybrid_inner_loop!`

```julia
r = @sellke_network begin
    1.0, L --> A, [threshold=Dirac(1.0)]
end

for tend in (1.0, 1.01)
    p = P(r, [2,0], (0.0,tend), [])

    for a in (SellkeIndividual(),
              SellkeHybrid(AnalyticInversion((u,g,a,b)->b-a)),
              SellkeHybrid(CHVInversion()))
        s = solve(p,a;save_events=true)
        @show tend typeof(a) s[:A][end] s.events.times
    end
end
```

**Observed**

| Horizon | Individual | Analytic hybrid | CHV hybrid |
|---|---|---|---|
| `1.0` | 2 events | 1 event | 1 event |
| `1.01` | 2 events | 2 events | 2 events |

The two individual event times are `[1.0,1.0]`. Both hybrid implementations return only `[1.0]` at the exact horizon.

**Expected.** Two events at `t=1.0` for both horizons.

**Root cause.** After the first crossing, the inner loop reaches `t == t_limit`. The `if t_limit > t` guard prevents the remaining already-reached threshold from being examined.

**Fix.** Drain reached thresholds at the current timestamp before terminating at a physical boundary. Preserve the zero-hazard safeguards introduced in Round 22 and enforce `maxevents` during the drain.

---

#### B-H7 — Competing Pareto clocks produce an approximately 18-fold error in surrogate rates Δ

**Location** — `src/distributions.jl:1691–1757`, `surrogate_rates_competing`

```julia
a = 0.5005
x = K.surrogate_rates_competing([Pareto(a), Pareto(a)])
@show x
@show (2a)/(2a-1)
```

**Observed**

```text
rates = [0.009139657160145486, 0.009139657160145486]
probs = [0.5, 0.5]
mean_min = 54.7066472230826
```

**Expected.** The minimum of two independent unit-scale Pareto variables with shape `0.5005` has shape `1.001`.

```text
mean_min ≈ 1001.0
rates ≈ [0.0004995004995, 0.0004995004995]
```

**Root cause.** The updated divergence check recognizes that the combined tail exponent exceeds one. The remaining numerical integration still discards or inadequately resolves most of the finite tail integral near the integrability boundary. A small survival probability alone cannot bound its integrated contribution.

**Fix.** Integrate known Pareto tails analytically. For composite heavy tails, use an asymptotic tail integral or a power-adjusted transformation with an explicit remainder estimate.

### Medium

#### B-M1 — Calendar-time inversion misses an exact terminal crossing Δ

**Locations**

- `src/solvers/hybrid.jl:423–436` — `_dopri5_integrate!`
- `src/solvers/hybrid.jl:2024–2042` — `_step_calendar_time!`

```julia
r = @sellke_network begin
    1.0, L --> A, [threshold=Dirac(1.0)]
end

p = P(r, [1,0], (0.0,1.0), [])
s = solve(p, SellkeHybrid(); save_events=true)

@show s[:A][end] s.events.times s.final_pressure
@show solve(p,SellkeIndividual())[:A][end]
```

**Observed**

```text
A[end] = 0
times = Float64[]
final_pressure = Dict(:L => 0.9999999999999999)
Individual A[end] = 1
```

**Expected.** One event exactly at `t=1`.

**Root cause.** DOPRI5 accumulates a one-ULP pressure deficit. The strict sign-crossing test misses the endpoint, and the calendar-time step accepts the limit without resolving the near-equality.

**Fix.** Add a tightly bounded endpoint crossing check using local integration error and floating-point spacing. Require positive accumulated hazard and avoid the broad absolute tolerance responsible for B-H5.

---

#### B-M2 — Rank-one certification accepts conflicting destination distributions

**Location** — `src/classify.jl:1234–1259`, `_classify_params_impl`

```julia
r = @reaction_network begin
    1.0, S + I --> 2I
    1.0, S + J --> I + J
    1e-11, S + J --> R + J
    1.0, I --> R
    1.0, J --> R
end

c = classify(r, [])
@show c.level c.level1.P
```

**Observed**

```text
level = :final_size
P = [0.99999999999  0.0  9.9999999999e-12  0.0]
```

**Expected.** Reject Level-1 rank-one certification. An `I` donor has exactly zero probability of routing a susceptible to `R`, while a `J` donor has positive probability.

**Root cause.** The normalized row comparison permits absolute differences up to `1e-10`, including differences between structural zeros and positive probabilities.

**Fix.** Require matching support before comparing normalized coefficients and use a rounding-aware relative test for nonzero coefficients.

---

#### B-M3 — The revised scaled DSL quotient still overflows finite rates and derivatives Δ

**Location** — `src/dsl.jl:79–120`, `_safe_scaled_div`

```julia
r = @sellke_network begin
    @branch A begin
        w,     ~ Dirac(m),   A --> B
        0.001, ~ Dirac(1.0), A --> C
    end
end

@show rates23(r, [:w=>1.5e308,:m=>6.6e-309])

L = log(4e-309)
@show K._safe_scaled_div(1e-308,2.0,L)
@show F.derivative(x->K._safe_scaled_div(x,2.0,L),1e-308)
```

**Observed**

```text
rates = [Inf, 0.0010090817356205853]
scaled quotient = 1.2500000000000986
derivative = Inf
```

**Expected**

```text
rates[1] ≈ 1.5136226034308778e308
derivative ≈ 1.25e308
```

Both are representable.

**Root cause.** The power-of-two scaling is applied before the compensating fractional factor in the ordinary-number path. The Dual path similarly amplifies partials before applying the remaining denominator and fractional scaling.

**Fix.** Incorporate the fractional factor into the normalized mantissa before the final exponent restoration. Compute Dual derivatives with independently normalized quotient-rule terms.

---

#### B-M4 — A zero-weight infinite-duration branch disables every branch

**Location** — `src/dsl.jl:1409–1432`, `_parse_sellke_block`

```julia
r = @sellke_network begin
    @branch A begin
        0.0, ~ Dirac(Inf), A --> B
        1.0, ~ Dirac(2.0), A --> C
    end
end

@show rates23(r)
```

**Observed**

```text
[0.0, 0.0]
```

**Expected**

```text
[0.0, 0.5]
```

**Root cause.** `has_lit_inf_br` examines every branch mean without checking whether its weight is positive. This bypasses the weighted-product helper’s zero-weight handling.

**Fix.** Exclude literal zero-weight branches from the infinite-mean test. For parameter-dependent weights, evaluate the condition after binding the weight.

---

#### B-M5 — RTC can return no last valid state on `MaxIters`

**Location** — `src/solvers/rtc.jl:149–156,274–283,340–347`, `simulate_rtc`, `_rtc_inner_loop!`

```julia
for grid in (nothing, [0.0,1.0], [1.0])
    s = K.simulate_rtc(
        ab, [2,0], (0.0,1.0), [];
        tape=K.InjectedRTCTape([[0.5,0.25,0.1]]),
        saveat=grid, maxevents=1, save_events=true
    )
    @show grid s.retcode s.n_events s.t s.u s.events.times
end
```

**Observed**

```text
grid = nothing
t = [0.0, 0.25]
u = [[2, 0], [1, 1]]

grid = [0.0, 1.0]
t = [0.0]
u = [[2, 0]]

grid = [1.0]
t = Float64[]
u = Vector{Int64}[]
```

All three runs report `:MaxIters`, one event and event time `[0.25]`.

**Expected.** The documented last valid state is `[1,1]` at `0.25`, independently of the requested save grid.

**Root cause.** The `MaxIters` branch flushes eligible grid points but never preserves the terminal state if the last event lies between grid points. `RTCSolution` has no separate terminal-state field.

**Fix.** Append the last valid `(t,u)` on early termination when it is absent from the stored output.

---

#### B-M6 — A network edge disappears under an equivalent rescaling of its weight

**Location** — `src/solvers/network.jl:495–512`, `_simulate_network_graph`

```julia
r = @sellke_network begin
    @species I(t) [infectivity=Dirac(1e-200)]
    b, S + I --> 2I
end

for (b,w) in ((1e-200,1e300), (1.0,1e100))
    p = P(r, [:S=>1,:I=>1], (0.0,1e102), [:b=>b])
    net = NetworkContact(2, [(1,2,w)])
    s = solve(p, SellkeNetwork(net))
    @show s.t s[:S]
end
```

**Observed**

```text
t = [0.0, 1.0e102]
S = [1, 1]

t = [0.0, 4.1710361678126593e99, 1.0e102]
S = [1, 0, 0]
```

**Expected.** Both edge hazards equal `1e-100`; both runs should infect at approximately `4.1710361678126593e99`.

**Root cause.** The guard `κ_c * ι > 0.0` underflows to zero before the large edge weight can restore the product.

**Fix.** Test the factors individually for positivity. Compute the weighted edge hazard with a scaled three-factor product and apply the same arithmetic during neighbor updates.

---

#### B-M7 — Subnormal susceptibility becomes permanent immunity

**Locations**

- `src/solvers/final_size.jl:524–535,553–560` — `final_size`
- `src/solvers/individual.jl:890–901` — `_init_driven_pools`
- `src/solvers/network.jl:472–478` — `_simulate_network_graph`
- `src/solvers/discrete.jl:1337–1350` — `_discrete_wellmixed_inner_loop!`, using the shared threshold representation

```julia
r = @sellke_network begin
    @species S(t) [susceptibility=Dirac(1e-310)]
    1e200, S + I --> 2I
    ~ Dirac(1e120), I --> R
end

p = P(r, [:S=>1,:I=>1,:R=>0], (0.0,1e120), [])

@show K.draw_exp(p.noise,K.LANE_Q_IND,1,0,1)
@show final_size(p).total_pressure final_size(p).total_infected

for a in (SellkeIndividual(), SellkeDiscrete(1e120),
          SellkeNetwork(complete_network(2)))
    @show solve(p,a)[:S]
end
```

**Observed**

```text
threshold draw = 0.14587907211891235
total_pressure = Dict(:S => Inf)
total_infected = 0
S = [1, 1]   # all three solvers
```

**Expected.** Infection. The susceptibility-adjusted cumulative hazard is `1e-310 × 1e200 × 1e120 = 1e10`, far above the sampled threshold.

**Root cause.** The implementation materializes `E/α` as `Inf` and subsequently treats every infinite threshold as unreachable. Positive susceptibility is consequently indistinguishable from zero susceptibility.

**Fix.** Preserve a scaled threshold or compare against the original exponential draw using exponent-scaled susceptibility-adjusted pressure.

---

#### B-M8 — Summed infectivity overflows before the rate can rescale it Δ

**Locations**

- `src/solvers/individual.jl:1398–1427,2192–2199` — `_individual_inner_loop!`, `_simulate_individual`
- `src/solvers/order_stat.jl:124–129,563–570` — `_order_stat_inner_loop!`, `_simulate_order_stat`
- `src/solvers/hybrid.jl:4520–4527` — `_simulate_hybrid`
- `src/solvers/discrete.jl:2095–2102` — `_simulate_discrete_wellmixed`

```julia
r = @sellke_network begin
    @species I(t) [infectivity=Dirac(1e308)]
    1e-310, S + I --> 2I
    ~ Dirac(1.0), I --> R
end

p = P(r, [:S=>1,:I=>2,:R=>0], (0.0,1.0), [])
@show K.draw_exp(p.noise,K.LANE_Q_ORD,1,0,1)

for a in (SellkeIndividual(), SellkeDiscrete(1.0),
          SellkeHybrid(), SellkeOrderStat())
    try
        s = solve(p,a)
        @show typeof(a) s[:S] s.final_pressure
    catch e
        showerror(stdout,e)
        println()
    end
end
```

**Observed**

```text
threshold = 2.956138451423443

Individual S = [1, 0, 0, 0, 0]
Discrete S = [1, 0]
Discrete final_pressure = Dict(:S => Inf)

Hybrid: DomainError with Inf
OrderStat: Invalid per-capita hazard Inf for reaction #1
```

**Expected.** The true per-capita hazard is approximately `0.02`. The individual and discrete trajectories should retain the susceptible on this tape. All four algorithms should evaluate finite hazards.

**Root cause.** The unscaled donor sum `1e308 + 1e308` overflows before multiplication by `1e-310`. Round 22’s individual hazard fallback cannot reconstruct a finite result from an already-infinite effective count.

**Fix.** Maintain effective infectivity in scaled form, or rescale donor contributions before summation. Preserve the representation through insertions and removals.

---

#### B-M9 — Discrete Level-1 hazard multiplication loses a representable pressure increment

**Location** — `src/solvers/discrete.jl:445–465`, `_eval_discrete_step_hazards!`

```julia
r = @sellke_network begin
    @species I(t) [infectivity=Dirac(1e300)]
    @species S(t) [susceptibility=Dirac(1e100)]
    1e-200, S + I --> 2I
    ~ Dirac(1.0), I --> R
end

p = P(r, [:I=>1,:S=>1,:R=>0], (0.0,1e-130), [])

for a in (SellkeDiscrete(1e-130), SellkeIndividual())
    s = solve(p,a)
    @show s[:S] s.final_pressure
end
```

**Observed**

```text
Discrete S = [1, 1]
Discrete final_pressure = Dict(:S => 0.0)

Individual S = [1, 0, 0]
```

**Expected.** The step pressure is `1e-30` and the susceptibility-adjusted dose is `1e70`. The susceptible must cross its threshold.

**Root cause.** `(bc * step_dt) * ue` evaluates `1e-330` first, which rounds to zero.

**Fix.** Replace the fixed multiplication order with the existing `_fs_safe_prod3(bc, step_dt, ue)` or its equivalent.

---

#### B-M10 — `beta_interval` incorrectly declares a reachable outcome impossible

**Location** — `src/solvers/final_size.jl:1231–1277`, `beta_interval`

```julia
r = @sellke_network begin
    1e-305, S + I --> 2I
    1e-305, X + I --> I + X2
    ~ Dirac(1.0), I --> R
end

p = P(r, [:S=>1,:X=>0,:X2=>0,:I=>1,:R=>0],
      (0.0,1.0), [])

for z in (0,1)
    a = beta_interval(p.report,p.u0,z,p.noise)
    @show z a.lo a.hi a.nonempty
end

a = beta_interval(p.report,p.u0,1,p.noise;max_beta=1e307)
@show a.lo a.hi a.nonempty
```

**Observed**

```text
z=0  (0.0, Inf, true)
z=1  (Inf, 0.0, false)

max_beta=1e307
z=1  (2.9561384514242482e305, Inf, true)
```

**Expected.** The default calculation should also find the finite crossing near `2.956138451423443e305`.

**Root cause.** The fallback search stops expanding at `1e300`, even after establishing that the limiting outcome at infinity exceeds the requested threshold.

**Fix.** Continue expansion through `floatmax(Float64)` with saturating doubling. Distinguish an unrepresentable crossing from an unreachable outcome.

---

#### B-M11 — Far-tail truncated discrete prior returns a sample outside the conditioning interval

**Location** — `src/solvers/final_size.jl:1384–1411`, `_prior_interval_mass_and_sample`

```julia
d = truncated(Poisson(1.0),200,400)

@show d.tp
@show K._prior_interval_mass_and_sample(d,200.0,201.0,0.5)
@show 1-exp(K._safe_logccdf(d,200.0))
```

**Observed**

```text
d.tp = 0.0
(mass, sample) = (0.9950496262653914, 201.0)
reference mass = 0.9950249987563732
```

**Expected**

```text
(mass, sample) ≈ (0.9950249987563732, 200.0)
```

The half-open interval `[200,201)` contains only one possible integer.

**Root cause.** The underflow fallback computes interval probabilities through untruncated far-tail survival differences and inverts the untruncated survival. It does not preserve the bounded discrete support accurately. The final clamp only enforces the outer truncation bounds.

**Fix.** Reuse bounded discrete log-PMF normalization for both interval mass and conditional sampling. Restrict the support before inversion.

---

#### B-M12 — The new bounded discrete inverse still underflows in log-probability space Δ

**Location** — `src/distributions.jl:983–1025`, `_bounded_discrete_trunc_inv_logccdf`

```julia
d = truncated(Poisson(1.0),200,400)

q = K._inv_logccdf_safe(d,-800.0)
@show q K._safe_logccdf(d,q)
@show K._safe_logccdf(d,342.0)
@show K._safe_logccdf(d,343.0)
```

**Observed**

```text
q = 333.0
logccdf(q) = -747.5158608980194
logccdf(342) = -799.9496791287452
logccdf(343) = -805.7903292364545
```

**Expected.** `343.0`, the first support point whose log-survival is at most `-800`.

**Root cause.** The new implementation computes `exp(target_lc)` and normalized linear weights. Both can become zero before the correct tail point is reached.

**Fix.** Accumulate reverse tail mass with log-sum-exp and compare directly in log space.

---

#### B-M13 — Fenwick recovery misses positive but corrupted totals Δ

**Location** — `src/tree.jl:134–185`, `_fenwick_remove!`, `_fenwick_sample`

```julia
fp = K._FenwickPool(4)

for (i,w) in enumerate([1e16,1.0,1.0,2.0])
    K._fenwick_insert!(fp,i,w)
end

K._fenwick_remove!(fp,1)

@show fp.tree[end]
@show K._fenwick_sample(fp,0.2)
```

**Observed**

```text
fp.tree[end] = 2.0
sample = 3
```

**Expected**

```text
total = 4.0
sample = 2
```

The remaining weights are `[1,1,2]`. Uniform `0.2` corresponds to position `0.8` in that distribution.

**Root cause.** Adding small weights to the dominant donor loses precision. Removing the dominant donor leaves a positive but incorrect total. Round 22’s raw-weight recovery is triggered for nonfinite or nonpositive totals, so this case passes unchecked.

**Fix.** Rebuild from raw weights after numerically ill-conditioned subtractive updates, including cases with a positive residual total. A compensated or hierarchical scaled representation would also address the issue.

---

#### B-M14 — Gamma-frailty survival acquires a NaN ForwardDiff derivative Δ

**Location** — `src/laplace.jl:334–347,368–373`, `_log1p_prod_ratio_safe`, `survival_laplace`

```julia
m = K.GammaFrailty(1.0;mean_a=1e-20)
h = 1e-310

@show K.survival_laplace_deriv(m,h)
@show F.derivative(x->K.survival_laplace(m,x),h)

# Expression used before Round 22
old(x) = exp(-m.k*K._log1p_ratio_safe(m.mean_a*x,m.k))
@show F.derivative(old,h)
```

**Observed**

```text
analytic derivative = -1.0e-20
Round 22 ForwardDiff derivative = NaN
previous-expression derivative = -1.0e-20
```

**Expected.** Approximately `-1e-20`.

**Root cause.** This is a confirmed regression. The new underflow path differentiates `log(H)` at a subnormal primal. Its derivative overflows before the subsequent exponential can cancel the scale.

**Fix.** Preserve the direct Dual product when its partials remain representable, or supply a scaled analytic derivative for the product-ratio helper. Avoid differentiating through `log(H)` in this regime.

---

#### B-M15 — Gamma-frailty analytic derivative underflows despite a representable result Δ

**Location** — `src/laplace.jl:478–483`, `survival_laplace_deriv`

```julia
m = K.GammaFrailty(1.0;mean_a=1e300)
h = 1e-100

@show K.survival_laplace(m,h)
@show K.survival_laplace_deriv(m,h)
@show F.derivative(x->K.survival_laplace(m,x),h)
```

**Observed**

```text
survival = 9.99999999999978e-201
analytic derivative = -0.0
ForwardDiff derivative = -9.999999999999778e-101
```

**Expected.** Approximately `-1e-100`, since for shape one the derivative is `-a/(1+aH)^2`.

**Root cause.** The updated helper protects the inner logarithm. The outer exponential still underflows to zero before multiplication by the large mean.

**Fix.** Combine the prefactor and exponent in log space for positive means, while retaining explicit zero-mean and AD-safe boundary handling.

---

#### B-M16 — Positive-mean underflow loses likelihood gradients for zero observations Δ

**Location** — `src/observations.jl:823–847,852–875`, `_loglik_from_base`

```julia
for model in (PoissonReporting,
              x->NegativeBinomialReporting(x,2.0))
    f(x) = observation_loglikelihood(model(x),[1e-200],[0])
    @show F.derivative(f,1e-200)
end
```

**Observed**

```text
Poisson derivative = 0.0
Negative-binomial derivative = 0.0
```

**Expected.** Both derivatives are approximately `-1e-200`.

For the Poisson case, the exact zero-count log-likelihood is `-ρs`. For the negative-binomial case its derivative is `-s/(1+ρs/ϕ)`.

**Root cause.** The Round 22 Poisson underflow branch explicitly adds `zero(T)` for a zero observation, discarding a nonzero Dual partial. The negative-binomial log-mean path also loses the representable first-order contribution.

**Fix.** Preserve `-λ_k` for Poisson zero counts. For negative-binomial zero counts, evaluate the small-mean expression in a form that retains the Dual partial of `μ_k`.

---

#### B-M17 — Counterfactual standard error overflows before division by sample size Δ

**Location** — `src/sensitivity.jl:382–423`, `_summarize_counterfactual`

```julia
x = K._summarize_counterfactual(
    [1.7e308,-1.7e308],
    [0.0,0.0]
)

@show x.se_diff x.vrf
```

**Observed**

```text
se_diff = Inf
vrf = NaN
```

**Expected**

```text
se_diff = 1.7e308
vrf = 1.0
```

**Root cause.** The revised implementation restores the unscaled sample standard deviation before dividing by `sqrt(M)`. The sample standard deviation overflows, although the standard error remains representable. The variance-reduction ratio subsequently evaluates `Inf/Inf`.

**Fix.** Keep the normalized deviation and its scale separate through standard-error and variance-ratio calculations. Restore the physical scale only after cancellation or division.

---

#### B-M18 — Commutative additive interventions produce order-dependent parameters

**Location** — `src/interventions.jl:478–495,533–534`, `_apply_param_atoms_to_value`

```julia
function updates23(xs)
    atoms = [add_param(:b,x;during=(0,1)) for x in xs]
    p = InterventionProgram(atoms)
    return compile_interventions(p,Dict(:b=>0.0))[1].updates
end

@show updates23([1e16,1.0,-1e16])
@show updates23([1e16,-1e16,1.0])
```

**Observed**

```text
[:b => 0.0]
[:b => 1.0]
```

**Expected.** Both produce `[:b => 1.0]`.

**Root cause.** The algebraic policy treats overlapping additions as commuting effects, but evaluates their sum with a naïve sequential Float64 accumulator. Catastrophic cancellation removes the unit contribution in the first ordering.

**Fix.** Use a reproducible compensated or expansion-based summation for `AddEffect` deltas. Apply equivalent care when combining the accumulated delta with the base value.

### Low

#### B-L1 — Valid exact `BigFloat` counts at the Int boundary are rejected Δ

**Locations**

- `src/adapter.jl:549–556` — `_is_valid_nonneg_int`
- `src/problem.jl:65–70` — `_validate_u0_vec`

```julia
x = BigFloat(typemax(Int))

@show Int(x)
@show K._is_valid_nonneg_int(typemax(Int))
@show K._is_valid_nonneg_int(x)

P(ab,[x,big"0.0"],(0.0,1.0),[])
```

**Observed**

```text
Int(x) = 9223372036854775807
integer validation = true
BigFloat validation = false

ArgumentError: Initial species counts must be non-negative
integers representable as `Int`
```

**Expected.** Acceptance of both exactly equal values.

**Root cause.** The new integer-specific branch handles machine integers correctly. Other `Real` values are converted to Float64 before the upper-bound test, rounding `typemax(Int)` to `2^63`.

**Fix.** Compare exact real values against `typemax(Int)` in their original representation and perform checked integer conversion.

---

#### B-L2 — Signed-zero time queries cause a BoundsError

**Locations**

- `src/problem.jl:359–371` — `(sol::SellkeSolution)(t_query)`
- `src/solvers/rtc.jl:128–136` — `(sol::RTCSolution)(t_query)`

```julia
p = P(ab,[1,0],(0.0,1.0),[])

for s in (solve(p,SellkeRTC()),
          K.simulate_rtc(ab,[1,0],(0.0,1.0),[]))
    try
        @show s(-0.0)
    catch e
        showerror(stdout,e)
        println()
    end
end
```

**Observed for both**

```text
BoundsError: attempt to access 2-element
Vector{Vector{Int64}} at index [0]
```

**Expected.** `[1,0]`, identical to querying `+0.0`.

**Root cause.** The domain check uses ordinary `<`, while `searchsortedlast` uses Julia’s total ordering, in which `-0.0` sorts before `+0.0`.

**Fix.** Normalize signed zero in query times and stored timestamps, or use a consistent numerical comparison for the binary search.

---

#### B-L3 — Finite dwell quantization returns NaN when the step quotient overflows

**Location** — `src/solvers/discrete.jl:226–236`, `_quantize_dwell_to_grid`

```julia
@show K._quantize_dwell_to_grid(1.0,1e-310,:ceil)
```

**Observed**

```text
NaN
```

**Expected.** A finite quantized duration approximately equal to `1.0`.

**Root cause.** `τ/dt` overflows to `Inf`. The subsequent `eps(Inf)` produces `NaN`, contaminating the ceiling calculation.

**Fix.** Handle nonfinite step quotients before computing the tolerance. When the grid spacing is already below the output duration’s representable resolution, return the finite duration or use scaled quantization.

This finding was confirmed directly at the helper boundary.

---

#### B-L4 — Saved observables apply interventions before their scheduled timestamp

**Location** — `src/problem.jl:469–487`, `_eval_observed_series`

```julia
r = @reaction_network begin
    @parameters k
    @observables begin
        foo ~ k * A
    end
    k, A --> B
end

p = P(r,[1,0],(0.0,2.0),[:k=>0.0];
      interventions=[ScheduledIntervention(1.0,[:k=>2.0])])

s = solve(p,SellkeHybrid();
          saveat=[0.0,prevfloat(1.0),1.0,2.0])

@show s.t s[:A] s[:foo]
```

**Observed**

```text
t   = [0.0, 0.9999999999999999, 1.0, 2.0]
A   = [1, 1, 1, 0]
foo = [0.0, 2.0, 2.0, 0.0]
```

**Expected**

```text
foo = [0.0, 0.0, 2.0, 0.0]
```

**Root cause.** Observable evaluation advances the parameter epoch whenever `iv.time <= tk + 16eps(tk)`, thereby moving a future intervention into a separately representable earlier saved timestamp.

**Fix.** Use the same right-continuous timestamp ordering as the trajectory solver. If timestamps require canonicalization, perform it consistently before saving both state and observables.

### Doc

#### B-D1 — `@sellke_network` overstates the surrogate guarantee for competing exits

**Location** — `src/dsl.jl:1706–1708`, `@sellke_network` docstring

```julia
r = @sellke_network begin
    ~ Dirac(1.0), A --> B
    ~ Dirac(2.0), A --> C
end

@show rates23(r)
@show K.surrogate_rates_competing([Dirac(1.0),Dirac(2.0)])
```

**Observed**

```text
lowered rates = [1.0, 0.5]

surrogate_rates_competing:
rates = [1.0, 0.0]
probs = [1.0, 0.0]
mean_min = 1.0
```

**Expected under the current docstring.** A moment-and-routing-matched surrogate would have rates `[1.0,0.0]`, because the second deterministic clock can never win.

**Root cause.** The macro lowers standalone dwell distributions independently, but its docstring describes an unconditional moment-and-routing guarantee. The non-Markovian vignette already gives the narrower, correct qualification.

**Fix.** Restrict the macro’s documented guarantee to the supported single-exit and branch-only cases. Refer users with simultaneous competing exits to `surrogate_rates_competing` and the appropriate converters.

## Performance Inefficiencies (Non-Bug)

### B-P1 — Closed noninfectious SCC detection duplicates traversal and storage

**Location** — `src/solvers/final_size.jl:363–423`, `_compute_closed_noninf_scc`

The function performs forward reachability and reverse verification separately for every candidate vertex. It also retains separate vectors containing the complete component membership for each member.

I measured this using a synthetic directed cycle.

```julia
function perf23(n)
    D = Union{Int,Nothing}
    U = UnivariateDistribution
    A = K.CompiledAutonomousExit

    z = zeros(0,0)
    l = K.Level1Data(Int[],Int[],collect(1:n),z,z,z)

    E = Union{Nothing,A}[
        A(i,:markov,[i],D[mod1(i+1,n)],[1.0],U[],1.0,
          Int[],D[],Float64[],U[],Int[],D[],U[])
        for i in 1:n
    ]

    q = K._compute_closed_noninf_scc(n,l,E,falses(n))
    return sum(length,q), Base.summarysize(q)
end

@show perf23(100)
@show perf23(1000)
```

**Observed**

| Vertices | Stored membership entries | Returned storage |
|---:|---:|---:|
| 100 | 10,000 | 112,040 bytes |
| 1,000 | 1,000,000 | 10,992,040 bytes |

A tenfold increase in vertices results in 100 times as many membership entries.

**Improvement.** Compute SCCs once using Tarjan’s or Kosaraju’s algorithm, determine which components are closed, and share a membership vector across vertices in each component. This reduces graph traversal from worst-case `O(V(V+E))` to `O(V+E)` and avoids quadratic membership storage.

---

**Audit limitations.** All reported correctness failures were reproduced in live Julia. I used targeted numerical, structural and solver probes rather than a full package test-suite run. The audit was read-only, and no repository files were changed.