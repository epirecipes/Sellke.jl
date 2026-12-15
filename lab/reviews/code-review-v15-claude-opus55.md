# Round 15 audit of Sellke.jl (HEAD `2e107df`)

**I can't certify zero bugs.** I found 0 Critical, 19 High, 43 Medium and 65 Low or documentation errors.

- **Regressions from `2e107df` (12):** H2–H6, M6, M21, M24, M32, L13, L31, L54.
- **Round 14 fixes left incomplete in a sibling path:** H6, H15, M1, M4, M5, M7, M8, L1, L7, L11, L16, L18, L19, L20, L22.
- **Nothing was executed.** Julia was blocked in this session. I traced each finding through the source and pinned dependencies and worked out the expected values by hand. Run each reproducer before fixing it.
- **Independence:** I did not open the other v15 reports. Two broad searches did display three lines of the Gemini one, touching the `build_ctmc_oracle` part of H6 and L17. Both were also found separately here, but don't count them as independent confirmation.

Reproducers assume `using Catalyst, Distributions, Sellke, SciMLBase`. "R14-M18" and similar are finding numbers from the Round 14 combined report. A "driven" compartment is one whose exit rate depends on species counts.

## Critical Bugs

None.

## High Bugs

### H1. `[infectivity]` and `@infectivity` are frozen or zeroed when the infectious compartment is driven
- **Where:**
  - `src/solvers/individual.jl:1221-1230, 1548-1553, 1809-1815`
  - `src/solvers/order_stat.jl:91-101, 497-503`
  - `src/solvers/hybrid.jl:1125-1135, 1145-1155, 2787-2826, 3850-3856, 3896-3927`
  - `src/solvers/discrete.jl:1152-1192, 1282-1323, 1637-1643, 1700-1744`
- **Cause:** `u_eff[i]` is refreshed only for species without an infectivity distribution, and incremented or decremented only for autonomous ones. A driven infectious compartment gets neither. With a kernel, `u_eff` is zeroed and the active pool never receives its occupants.
```julia
rn = @sellke_network begin
    @parameters β γ K N
    @species S(t) I(t) [infectivity = Dirac(1.0)] R(t)
    β / N, S + I --> 2I
    γ * K / (K + I), I --> R
end
solve(SellkeProblem(rn, [:S=>90,:I=>10,:R=>0], (0.0,20.0), [:β=>0.4,:γ=>0.2,:K=>10.0,:N=>100.0]))
```
- **Actual:** the force of infection stays at β·10/N = 0.04 while I > 0. With `@infectivity I(τ) = 1.0` it is 0 and nobody is infected.
- **Expected:** the same as the untagged model, since the multiplier is 1.

### H2. [regression] Dwells with support unbounded below are silently deleted
- **Where:** `src/distributions.jl:1395-1396`, used at `2418, 2558`; also `src/classify.jl:1212, 1292` and `src/solvers/hybrid.jl:710`.
- **Cause:** `isfinite(minimum(d)) || return false` treats a `-Inf` lower bound as "no finite mass", so the compartment becomes absorbing.
```julia
rn = @reaction_network begin; β/N, S + I --> 2I; γ, I --> R; end
rs = with_sellke(rn; exits=[(:I=>:R)=>Normal(10.0,1.0)])
solve(SellkeProblem(rs, [:S=>0,:I=>50,:R=>0], (0.0,100.0), [:β=>0.0,:γ=>0.1,:N=>50.0]))[:R][end]  # 0, expected 50
```
- There is no warning. `Normal` is on the DSL's own distribution list (`src/dsl.jl:17`).

### H3. [regression] `:equilibrium` ages with a `MixtureModel` dwell put about 20% of founders at absurd ages
- **Where:** `src/distributions.jl:1453, 1511-1528, 1780`; consequence at `1363-1376`.
- **Cause:** the age table now integrates survival out to 2^40 times the dwell scale, plus a tail. Mixture `ccdf` is `1 - cdf`, and 0.7+0.2+0.1 = 1−2^-53 in Float64, so survival never drops below 1.1e-16. That floor contributes about 0.26μ of mass against a true μ.
```julia
d = MixtureModel([Gamma(2.0,1.0),Gamma(4.0,1.0),Gamma(8.0,1.0)], [0.7,0.2,0.1])
count(>(1e12), [Sellke._sample_euler_lotka_single(SellkeNoise(1,r), d, 0.0, UInt64(1), 0) for r in 1:1000])  # about 205, expected 0
```
- About half of those founders never recover. `GrowthAge(r > 0)` is unaffected.

### H4. [regression] `AgeDensity(f)` quadrature is too coarse for user functions
- **Where:** `src/distributions.jl:1457-1509, 1574-1593`; also reached from `src/solvers/hybrid.jl:729` and `src/solvers/discrete.jl:306`.
- **Cause:** one 32-point panel now covers each [s, 4s], and user functions get no extra knots. For a mean dwell of 5, nodes on [5, 20] are about 0.7 apart.
```julia
# recovery rate γ = 0.2
AgeDensity(a -> 10.1 <= a <= 10.6 ? 1.0 : 0.0; max_age=20.0)  # throws "zero ... normalizing integral"
AgeDensity(a ->  8.0 <= a <= 10.1 ? 1.0 : 0.0; max_age=20.0)  # mass 2.5525, expected 2.1
```
- In the second case about 21% of founders get an age in (12, 20], where the density is 0.
- Integer-valued dwells under `:equilibrium` are biased too. The integral of `Poisson(5)` survival over [5, 20] is 0.826, expected 0.877.

### H5. [regression] `beta_interval` and `rao_blackwell_posterior` reject valid models
- **Where:** `src/solvers/final_size.jl:420-482` (probe at `447-456`).
- **Cause:** the new check treats any exception, or any iteration over the parameter dictionary, as "reads β". It is triggered by:
  - `stratify(...; split_params=...)` wrappers, which iterate the dictionary (`src/stratify.jl:27-48`)
  - a parameter left at its `@parameters` default (KeyError)
  - a closure typed `p::Dict{Symbol,Float64}`, as the `PassageSpec` docstring describes (MethodError)
```julia
base = @sellke_network begin
    β / N, S + I --> 2I
    ~ Gamma(2.0, μ / 2), I --> R
end
rn = stratify(base, :age=>[:child,:adult]; mixing=[2.0 0.5; 0.5 1.5], split_params=[:μ])
beta_interval(rn, [:S_child=>20,:I_child=>1,:R_child=>0,:S_adult=>30,:I_adult=>1,:R_adult=>0],
              [:β=>1.0,:N=>52.0,:μ_child=>2.0,:μ_adult=>3.0], 5, SellkeNoise(1,1))
```
- **Actual:** an `ArgumentError` claiming β must scale only the infection matrix. **Expected:** an interval, because no closure reads β.

### H6. [regression; R14-H16 incomplete] Converters re-emit exits that Sellke suppressed, labelled `:exact`
- **Where:** `src/convert.jl:1353-1375`, fed by `src/distributions.jl:2328-2335, 2416-2425, 2556-2569` and `src/classify.jl:685-753`; also `src/oracles.jl:130`.
- **Cause:** dropped `Dirac(Inf)` and `Exponential(Inf)` exits are recorded nowhere. `@branch` reactions whose weights are all zero are pruned before `zero_branch_rx_idxs` is filled. The original Catalyst reaction is then emitted.
```julia
rn = @reaction_network begin; β/N, S + I --> 2I; γ_r, I --> R; γ, I --> T; end
rnc = with_sellke(rn; exits=[(:I=>:R)=>Dirac(Inf)])
prob = SellkeProblem(rnc, [:S=>0,:I=>20,:R=>0,:T=>0], (0.0,20.0), [:β=>0.0,:γ_r=>1.0,:γ=>0.5,:N=>20.0])
op = ODEProblem(prob); du = zeros(4); op.f(du, op.u0, op.p, 0.0); du   # [0,-30,20,10], expected [0,-10,0,10]
```
- The R14-H16 test model with both weights zero gives `[0,-550,500,50]`; natively that compartment is absorbing. `build_ctmc_oracle` has this second hole as well.
- All converter targets are affected. `ext/SellkeReproductiveNumbersExt.jl:48-65` already guards against both cases.

### H7. Live exits are pruned because pruning tests the Markov surrogate rate
- **Where:** `src/classify.jl:737-753`, fed by `src/dsl.jl:1268-1277, 1340-1353`.
- **Cause:** a reaction is removed when its surrogate Catalyst rate is 0, even if a dwell is attached. One infinite-mean branch makes Σw·E[D] infinite, so every branch rate becomes 0.
```julia
rn = @sellke_network begin
    β / N, S + I --> 2I
    @branch I begin
        p,     ~ Gamma(2.0, μ / 2),  I --> R
        1 - p, ~ Exponential(1 / δ), I --> D
    end
end
solve(SellkeProblem(rn, [:S=>0,:I=>1000,:R=>0,:D=>0], (0.0,100.0),
    [:β=>0.0,:N=>1000.0,:p=>0.8,:μ=>2.0,:δ=>0.0]))[:R][end]   # 0, expected about 800
```
- Similarly, `~ Exponential(1/(κ*t)), I --> R` has its surrogate evaluated at t = 0, where the rate is 0. Nobody ever recovers, for any κ.

### H8. Volterra limits drop every exit of a compartment whose driven exit was pruned
- **Where:** `src/volterra_limits.jl:407-412`.
- **Cause:** kernels are built for `sc.autonomous` (Pass 1). A compartment that only becomes autonomous after zero-rate pruning is in neither that list nor the driven plan. The loop should use `plan.active_auto`.
```julia
tb = @reaction_network begin
    β/N, S + A --> L + A
    κ*β/N, L + A --> 2A
    σ, L --> A
    γ, A --> R
end
prob = SellkeProblem(tb, [:S=>0,:L=>1000,:A=>0,:R=>0], (0.0,10.0), [:β=>0.5,:κ=>0.0,:σ=>0.1,:γ=>0.2,:N=>1000.0])
to_volterra_flln(prob)[:L][end]   # 1000.0, expected 367.88 (κ = 1e-12 gives 367.88)
```

### H9. Volterra limits ignore `@infectivity` when the infectious compartment has no finite exit
- **Where:** `src/volterra_limits.jl:207`.
- **Cause:** `isempty(dists) && return nothing` discards the object that also carries the kernel, so infectivity defaults to 1.
```julia
rn = @sellke_network begin
    @parameters β N_tot
    β / N_tot, S + I --> 2I
    @infectivity I(τ) = exp(-τ)
end
prob = SellkeProblem(rn, [:S=>900,:I=>100], (0.0,20.0), [:β=>2.0,:N_tot=>1000.0])
to_volterra_flln(prob; dt=0.01)[:S][end]   # about 1e-14, expected about 171.7
```
- The expected value solves x = 0.9·exp(−2(1−x)). `SellkeHybrid` honours the kernel.

### H10. After an intervention, the heterogeneity evaluator can be misaligned with the plan
- **Where:** `src/solvers/hybrid.jl:4069-4074`, caused by `src/solvers/individual.jl:219-231`; same pattern at `src/solvers/discrete.jl:1870-1888`.
- **Cause:** `driven_het_base_eval` comes from the new epoch's plan, while `het_rx_mode` and `h_buf` come from the original. An intervention that changes the model's level can change the reaction list.
```julia
rn = @sellke_network begin
    @parameters βc βa ν γ N
    @species C(t) A(t) V(t) I(t) [infectivity = Dirac(1.0)] R(t)
    βc / N, C + I --> 2I
    βa / N, A + I --> 2I
    ν, C --> V
    γ, I --> R
end
solve(SellkeProblem(rn, [:C=>100,:A=>1000,:V=>0,:I=>20,:R=>0], (0.0,40.0),
    [:βc=>0.0,:βa=>0.5,:ν=>0.3,:γ=>0.2,:N=>1120.0];
    interventions=[ScheduledIntervention(5.0, [:βa=>0.0])]), SellkeHybrid())
```
- **Actual:** the A-infection slot receives ν, so A is infected at 0.3·I per day after t = 5. A second write lands past the end of a length-1 buffer under `@inbounds`.
- **Expected:** no infections after t = 5.

### H11. `@flow` reservoir models throw `DomainError` from a trial Runge–Kutta stage
- **Where:** `src/solvers/hybrid.jl:1312-1318`, called from `1366-1378`.
- **Cause:** negative multipliers are rejected inside trial stages that step control would have discarded.
```julia
rn = @sellke_network begin
    @parameters β γ ρ δ
    @flow V(t) = V0 => ρ * I - δ * V
    β * V, S --> I
    γ, I --> R
end
solve(SellkeProblem(rn, [:S=>50,:I=>0,:R=>0], (0.0,100.0), [:V0=>1.0,:β=>1e-4,:γ=>0.2,:ρ=>0.1,:δ=>1.0]))
```
- **Actual:** the first step is h = 5 and stage 4 sees V = −15, giving `DomainError(-0.0015, …)` for every seed.
- **Expected:** a normal solve, since V(t) = e^(−t) > 0. `CHVInversion` fails too.

### H12. The default engine steps over time-windowed hazards
- **Where:** `src/solvers/hybrid.jl:381, 396-409, 492`. The docstring at line 90 says zero-rate plateaus are handled natively.
- **Cause:** the first step is 5% of the interval, and steps grow fivefold when the error estimate is 0. There is no maximum step or breakpoint list.
```julia
rn = @reaction_network begin
    ι * ifelse((t >= 32.0) & (t < 42.0), 1.0, 0.0), ∅ --> I
    γ, I --> R
end
solve(SellkeProblem(rn, [:I=>0,:R=>0], (0.0,100.0), [:ι=>2.0,:γ=>0.1]))
```
- **Actual:** the steps are [0,5], [5,30] and [30,100]. No node falls in [32,42), so there are 0 imports for every seed.
- **Expected:** Poisson(20) imports.

### H13. `@flow`-dependent rates run at the placeholder 1.0 on anything other than a driven exit
- **Where:** `src/dsl.jl:1402-1423`; `src/solvers/hybrid.jl:613-642`; `src/convert.jl:1742-1756, 1778-1782`; `ext/SellkeJumpProcessesExt.jl:73-88`; `ext/SellkePDMPExt.jl:72-88`.
- **Cause:** the real rate is stored as a multiplier, but multipliers attach only to driven exit groups. Only `∅ --> X` is rejected.
```julia
rn = @sellke_network begin
    @parameters ρ κ
    @species A(t) L(t)
    @flow f(t) = 5.0 => -κ*f
    ρ*f, A --> A + L
end
solve(SellkeProblem(rn, [:A=>10,:L=>0], (0.0,10.0), [:ρ=>0.0,:κ=>0.0]))[:L][end]   # about Poisson(100), expected 0
```

### H14. `hazard_mode = :probability` uses `p·I` instead of `1-(1-p)^I` for many valid models
- **Where:** `src/solvers/discrete.jl:99-127, 437-443`; `src/convert.jl:1893-1916, 2009-2013`.
- **Cause:** the Reed–Frost form applies only when the rate is linear in exactly one autonomous donor and time-independent. Everything else is treated as a single step probability.

| Model (dt = 1) | State | Actual | Expected |
|---|---|---|---|
| `p, S + I --> 2I; g*K/(K+I), I --> R` | S=1, I=2, p=0.5 | 1.0 | 0.75 |
| same | I=3 | `DomainError(1.5)` | 0.875 |
| `p*(A+I), S --> E` | A=I=20, p=0.02 | 0.8 | 0.554 |
| `p*(1+0.5*sin(t)), S + I --> 2I`, first step | I=10, p=0.05 | 0.5 | 0.4013 |

`SellkeChainBinomial` gets the driven-donor case right but shares the last two faults.

### H15. Chronic `@branch` occupants stay stranded under `carry_autonomous = true` (R14-H1 incomplete)
- **Where:** `src/solvers/hybrid.jl:3620-3664`; shared by `src/solvers/discrete.jl:1865`.
- **Cause:** at lines 3627-3628 the candidate list is empty for `:branching`, so an occupant whose branch becomes finite is never rescheduled.
```julia
rn = @sellke_network begin
    β / N, S + I --> 2I
    @branch I begin
        p,     ~ Dirac(1.0),           I --> R
        1 - p, ~ Exponential(1.0 / κ), I --> D
    end
end
solve(SellkeProblem(rn, [:S=>0,:I=>1000,:R=>0,:D=>0], (0.0,50.0), [:β=>0.0,:N=>1000.0,:p=>0.5,:κ=>0.0];
    interventions=[ScheduledIntervention(5.0, [:κ=>2.0]; carry_autonomous=true)]))[:I][end]   # about 500, expected 0
```

### H16. `retrospective_counterfactual` gives wrong contrasts in three situations
- **Where:** `src/sensitivity.jl:502, 582-592, 657, 684-722, 729-762`, with `src/solvers/hybrid.jl:3751-3783`.
- **(a) Dwell changes at exactly `t_intervene` hit people already infected,** despite the default `carry_autonomous = false`. They are applied before founders are sampled.
```julia
rn = @reaction_network begin; β/N, S + I --> 2I; γ, I --> R; end
prob = SellkeProblem(rn, [:S=>0,:I=>1000,:R=>0], (0.0,20.0), [:β=>0.0,:γ=>0.1,:N=>1000.0])
obs  = solve(prob, SellkeHybrid(); seed=1, save_events=true)
g(t) = retrospective_counterfactual(prob, obs, 10.0, [ScheduledIntervention(t, [:γ=>2.0])],
                                    s -> Float64(s(11.0)[2]); n_replicates=50).counterfactual.mean_diff
g(10.0), g(10.0 + 1e-9)   # about (-283, 0), expected (0, 0)
```
- **(b) The mixed-epoch guard exempts exponential dwells.** Use the same model with γ = 0.5, an intervention γ→0 at t = 1, and `t_intervene = 2`. The base-arm I(20) is about 368, expected 368e⁻⁹ ≈ 0.05.
- **(c) `@infectivity` with exponential recovery silently resets ages to 0** unless the observed solution saved events. With `@infectivity I(a) = a > 1.0 ? 2.0 : 0.0`, β=10, γ=1e-6, S=10, I=1, N=11, tspan (0, 1.5) and `t_intervene = 1`, mean new infections are 0.0. The expected value is 5.97, which `save_events=true` gives.

### H17. The transmission tree is silently empty when the donor compartment is structurally driven, even at rate 0
- **Where:** `src/solvers/individual.jl:963-980, 1036-1057`; `SellkeDiscrete` shares the code.
- **Cause:** donors are looked up in Pass-1 `sc.autonomous`, so a driven donor is treated as an external import.
```julia
rn = @reaction_network begin
    β / N, S + I --> 2I
    γ, I --> R
    τ, I + T --> R + T
end
prob = SellkeProblem(rn, [:S=>95,:I=>5,:R=>0,:T=>10], (0.0,50.0), [:β=>0.5,:γ=>0.2,:τ=>0.0,:N=>100.0])
length(solve(prob, SellkeIndividual(); save_transmission_tree=true).transmission_tree)   # 0, expected 5 founders + all cases
```

### H18. `stratify` throws for any base model with a parameter default
- **Where:** `src/stratify.jl:569-570`.
- **Cause:** it passes `defaults=` to `Catalyst.ReactionSystem`, which has `initial_conditions` and `bindings` but no `defaults` keyword.
```julia
base = @reaction_network begin
    @parameters γ = 0.2
    β / N, S + I --> 2I
    γ, I --> R
end
stratify(base, :age => [:child, :adult])   # MethodError
```

### H19. `stratify` silently mis-lifts rates that are not linear in one donor
- **Where:** `src/stratify.jl:280-312, 369-404`.
- **Cause:** any rate mentioning one other species is summed over donor strata, with no linearity or infection check. Other reactions are copied per stratum and ignore `mixing`.
- **Reproducers** (two strata, default mixing):
  - **`β*I/N + ε, S --> I`:** ε is multiplied by the mixing row sum. With β=0, ε=0.1 and S=1000, E[S(10)] is 135, expected 368.
  - **`η*(1 - H/K), I --> H`:** admissions become 2η at H=0, expected η.
  - **`β*I/(1 + α*I), S --> I`:** gives Σf(Iᵢ) instead of f(ΣIᵢ).
  - **`β, S + 2I --> 3I`:** `mixing` is ignored. With I_a=50 and I_b=0, stratum b is never infected.

## Medium Bugs

### Hazards and heterogeneity

**M1. Weighted counts leak into population denominators unless the denominator is a bare sum (R14-M18 incomplete)**
- **Where:** `src/solvers/individual.jl:137-141, 162, 412-421, 1107-1117`; shared by the order-statistic, hybrid and discrete engines.
- **Cause:** only a top-level `+` keeps raw counts.
- **Repro:** `I [infectivity = Dirac(0.2)]`, `β*I/(2*(S+I+R)), S --> I`, counts (500, 400, 100). Hazard 80β/1360, expected 80β/2000. `(S+I+R)^ν` and `max(1, S+I+R)` fail the same way.

**M2. `@flow` multipliers receive weighted counts in denominators**
- **Where:** `src/solvers/hybrid.jl:1313-1314, 1476, 1686-1701, 2153`.
- **Repro:** `β*exp(-c)/(S+I+R), S + I --> 2I` with a flow c ≡ 0 and M1's counts. Hazard 80β/680, expected 80β/1000, which the model without `@flow` gives.

**M3. `allow_heterogeneity = true` converters mis-scale hazards**
- **Where:** `src/convert.jl:1018-1054, 1397-1399, 1771-1782`.
- **Denominators are scaled too:** `prob_md` from `test/test_review_v14_regressions.jl:528-536` gives dS = −6.875, expected −11.
- **Infectivity means are dropped on `@flow` reactions:** `I [infectivity=Dirac(3.0)]`, `@flow W(t)=0.0=>-κ*W`, `β*exp(-W)*I/N, S --> I`, S=90, I=10, β=0.2, N=100 gives dS = −1.8, expected −5.4.
- **Susceptibility means are dropped on `@flow` sinks:** `S [susceptibility=Dirac(3.0)]`, `β*c*I, S --> ∅`, c=1, β=0.002 gives −1.8, expected −5.4.

**M4. Raw `mean`/`var` calls fail on truncated dwells (R14-M18 incomplete)**
- **Where:** `src/distributions.jl:442, 641`; `src/convert.jl:226-237`; `src/laplace.jl:1582`; `src/rare_events.jl:195, 679-680, 722`; `src/noise.jl:813`; `src/waning.jl:685`; `ext/SellkeReproductiveNumbersExt.jl:89, 105`.
- **Cause:** Distributions has no `mean` for most truncated types.
- **Repro:** `branching_extinction_prob(truncated(Gamma(2.0,1.0),0.0,5.0), 1.0)` and `rare_event_final_size(50, 1, 0.5, truncated(Gamma(2.0,1.0),0.0,5.0), 10)` throw MethodError. Both have finite answers.

**M5. Lower-truncated dwells are reported as having infinite mean (R14-M18 incomplete)**
- **Where:** `src/distributions.jl:1638-1653`; consequences at `src/classify.jl:1355, 1387`.
- **Cause:** the fallback integrates only when the upper cap is finite.
- **Repro:** dwell `truncated(Gamma(2.0,1.0); lower=1.0)`. `final_size` is refused for "infinite mean sojourn time", and `:equilibrium` and `euler_lotka_r` throw on NaN. All should work.

### Discrete-time engine

**M6. [regression] `_discrete_time_tol` can be under half an ulp, so exits fire one step late**
- **Where:** `src/solvers/discrete.jl:856-858`.
- **Cause:** `1e-9*dt` vanishes against a large calendar origin. The old formula allowed 4 ulps.
```julia
rn = @sellke_network begin
    p_c, S + I --> 2I
    ~ Dirac(0.05), I --> R
end
f(t0) = solve(SellkeProblem(rn, [:S=>1,:I=>1,:R=>0], (t0,t0+0.25), [:p_c=>1.0]),
              SellkeDiscrete(dt=0.05, hazard_mode=:probability))[:I]
f(0.0), f(737791.0)   # [1,1,0,0,0,0] and [1,1,1,0,0,0]; they should match
```

**M7. Zero-duration exits are missing from recorded and final states (R14-M11 incomplete)**
- **Where:** recorded at `src/solvers/discrete.jl:1496-1525, 2839-2853, 3495-3509`, but drained only at the next step (`933, 2264, 3155`).
- **Repro:** `β, S + I --> E + I` with E→I as `Dirac(0.0)`, S=I=1, β=1, `:probability`, dt=1, tspan (0,1). Ends at E=1, I=1; expected E=0, I=2.

**M8. A shortened final step applies infection but not recovery (R14-M10 incomplete)**
- **Where:** `src/solvers/discrete.jl:1333, 1341, 2652, 2659, 3353, 3360`.
- **Repro 1:** `p, S + I --> 2I; q, I --> R`, S=I=1, p=q=1, dt=1, tspan (0, 0.5), `:probability`. Ends at [0,2,0], which the chain cannot reach; `SellkeChainBinomial` gives [0,1,1].
- **Repro 2:** in `:exp_survival` mode with β=100, `~ Exponential(0.01), I --> R` gives [0,2,0], while the equivalent rate γ=100 gives [0,1,1].

**M9. `saveat` points just below a step time get the previous step's state**
- **Where:** `src/solvers/discrete.jl:1067, 2427, 3261` (no tolerance; the post-step flush has one).
- **Repro:** `~ Dirac(0.3), I --> R`, I=10, dt=0.1, saveat=0.1. I(0.3) = 10, expected 0.

**M10. `:probability` mode throws `DomainError(NaN)` when a source compartment is empty**
- **Where:** `src/solvers/discrete.jl:437-441` validates before the empty-source skip at 448.
- **Repro:** `p/(S+I), S + I --> 2I; g, I --> ∅`, S=0, I=1, p=0.9, g=1, dt=1, tspan (0,5). Throws in step 2 on 0/0; `:exp_survival` succeeds.

**M11. Households with local probability 1 and a zero-infectivity case get NaN pressure**
- **Where:** `src/solvers/discrete.jl:3333-3337`.
- **Cause:** `Inf * 0.0`. Global infection then never reaches that household.
```julia
rn = @sellke_network begin
    @species I1(t) [infectivity = Dirac(0.0)]
    β, S + I1 --> 2I1
    β, S + I2 --> 2I2
    ~ Dirac(1.0), I1 --> R
end
prob = SellkeProblem(rn, [:S=>2,:I1=>1,:I2=>1,:R=>0], (0.0,200.0), [:β=>1.0])
solve(prob, SellkeDiscrete(; dt=1.0, hazard_mode=:probability, initial_infected=[1,3],
    contact=Households([2,2]; β_global=1.0, β_local=1.0, freq_dep_local=false)))[:S][end]   # 1, expected 0
```

### Other engines and entry points

**M12. A clock switched on mid-sojourn is later carried from the wrong start time**
- **Where:** stored at `src/solvers/hybrid.jl:3607, 3615, 3661`; used at `3291-3294, 3416, 3426`.
- **Repro:** `~ Dirac(1/γ), I --> R`, with γ going 0 → 0.2 at t=10 → 0.25 at t=12, both with carry. Exit at 12, expected 14.

**M13. `SellkeNetwork` and structured `SellkeDiscrete` silently drop multi-body reactions**
- **Where:** `src/solvers/network.jl:48-95, 1359-1395` never check `report.level`.
- **Repro:** `β, S + I --> 2I; κ, 2I --> Q`, I=10, κ=100, `SellkeNetwork(complete_network(10))`. Q stays 0 with `Success`; the other engines throw an ArgumentError.

**M14. Direct entry points ignore `@flow` and embedded `@interventions`**
- **Where:** `src/solvers/rtc.jl:157-172, 341-368`; `src/solvers/final_size.jl:251-280`.
- **Repro:** `simulate_rtc` on `rn_beh` (`test/test_dsl_v2.jl:109-116`) at S=90, I=10 starts with propensity 900, expected 7.2. `final_size(rn, u0, p)` ignores interventions.
- The `SellkeProblem` methods reject both cases (`src/problem.jl:843, 884`).

**M15. Coupling is lost when one arm's rate is exactly 0**
- **Where:** `src/solvers/individual.jl:222-239, 672-676, 773, 793, 1865-1870`; `src/solvers/order_stat.jl:486, 511-516`; `src/solvers/final_size.jl:306-324, 348`.
- **Cause:** noise keys use positions in the zero-pruned plan, and compartments promoted to autonomous shift the founder IDs.
- **Repro:** compare β=1e-12 with β=0 at S=190, I=10. Founder recoveries are independent, expected identical. Estimates stay unbiased, but variance reduction and pathwise ordering are lost, contrary to `src/sensitivity.jl:404-409`.

**M16. `getsym(sol, :I)(sol)` returns one state vector instead of a time series**
- **Where:** `src/problem.jl:560-567`.
- **Cause:** there is no `is_timeseries` method, so the result is `sol.u[2]`. Vignette 01:75 says the interface is supported.

### Distributions

**M17. Deep-tail residual sampling returns the cap for bounded distributions**
- **Where:** `src/distributions.jl:1248-1255, 1364-1367`.
- **Repro:** `carry_conditional_residual(Gamma(20.0,1.0), truncated(Gamma(2.0,0.5),0.0,60.0), 25.0, 30.0)` is 60.0, expected about 25.92.

**M18. Discrete laws that are not on the integers are treated as integer-valued**
- **Where:** `src/distributions.jl:569-621, 1340-1361`; `src/solvers/final_size.jl:1027-1073`; `src/laplace.jl:1490-1499`; `src/volterra_limits.jl:137-161`.
- **Repro 1:** `surrogate_rates_competing([0.5+Poisson(3.0), Dirac(10.0)]).probs` is `[0,1]`, expected `[0.9989,0.0011]`.
- **Repro 2:** `dwell_laplace(0.5*Binomial(10,0.5), 1e-9)` is 0.5, expected 1.0.

**M19. Zero-truncated count dwells get the wrong law at the lower bound**
- **Where:** `src/distributions.jl:497-502, 722, 1321, 1332`.
- **Cause:** Distributions returns `ccdf = 1` at `x == lower`.
- **Repro:** `surrogate_rates_competing([truncated(Poisson(1.0),1,Inf), Dirac(10.0)]).mean_min` is 2.164, expected 1.582.

**M20. Atoms of `censored(...)` dwells are lost**
- **Where:** `src/distributions.jl:513-520, 655, 805-818, 863-866, 1196-1200`.
- **Repro:** `surrogate_rates_competing([censored(Exponential(5.0); upper=2.0), Exponential(10.0)]).probs` is `[0.667,0.333]`, expected `[0.850,0.150]`.

**M21. [regression] `:equilibrium` throws `InexactError` for long `Geometric` dwells**
- **Where:** `src/distributions.jl:1453, 1515-1518`.
- **Cause:** tail nodes exceed the `Int` range inside `ccdf`.
- **Repro:** `Sellke._sample_euler_lotka_single(SellkeNoise(1,1), Geometric(1/14401), 0.0, UInt64(1), 0)`. Means above about 11,500 steps fail.

**M22. Time-dependent dwells are evaluated at t = 0 during compilation**
- **Where:** `src/distributions.jl:2417, 2557`.
- **Repro:** `PassageSpec((p,t)->Gamma(2.0,0.1t); time_dependent=true)` on I→R with tspan (10,50) throws DomainError, although nobody enters at t = 0.

### Level-1, limits and inference

**M23. `final_size` fails on a certified model with a closed non-infectious cycle**
- **Where:** `src/classify.jl:591-597, 1333`; `src/solvers/final_size.jl:174-230`.
- **Repro:** SIR with `γ, I --> R1; a, R1 --> R2; b, R2 --> R1`. It is certified `:final_size`, then loops 10⁷ hops and errors. A finite answer exists once I is left.

**M24. [regression] `InverseGaussianFrailty` fails on dual numbers**
- **Where:** `src/laplace.jl:307, 316`.
- **Cause:** `_primal_f64_lap(x::Real) = Float64(x)`.
- **Repro:** `ForwardDiff.derivative(H -> survival_laplace(InverseGaussianFrailty(0.5), H), 1.0)` throws MethodError, expected about −0.471.

**M25. Some infections never enter the transmission tree**
- **Where:** `src/solvers/individual.jl:974, 1030-1054, 1458-1498, 1520, 1666-1677`.
- **Spontaneous infections:** SIR plus `ε, S --> I` with S=50, I=0, β=0.5, ε=0.1, γ=0.2, N=50. ε-cases get no node, so their offspring are misattributed.
- **Environmental models (fixture T19):** the tree records pathogen particles as cases and no infected people.

**M26. `QMCSellkeNoise` reuses thresholds across classes with its documented constructor**
- **Where:** `src/noise.jl:890-897` (default `n_classes = 1`).
- **Repro:** `q = QMCSellkeNoise(1; shift_seed=7); draw_exp(q, LANE_Q_IND, 1, 0, 2) == draw_exp(q, LANE_Q_IND, 2, 0, 1)` is true.

**M27. `score_function_gradient` fails or is biased on valid models**
- **Where:** `src/gradients.jl:286, 346-352, 367-373, 443-458`.
- **NaN treated as a boundary:** `β/(S+I), S + I --> 2I; γ, I --> D`, S=3, I=1, β=5, γ=1 throws DomainError once S=I=0.
- **Absolute step floor of 1e-6:** for non-Markov models the likelihood-score term is 2.165% too large whenever the parameter is below 4e-6, such as β per second.
- **Moving support undetected:** `~ Uniform(0.0, b), I --> R` with f = recovery time gives 0.0, expected 0.5.

**M28. `coupled_fd_gradient(coupling = :split)` clamps negative rates when θ < h**
- **Where:** `src/gradients.jl:499-503, 595`.
- **Repro:** `β/(S+I+R), S + I --> 2I; γ, I --> R`, S=I=1, β=0, γ=1, tspan (0,1), f = infections. Gives 0.1577, expected 0.3161.

**M29. FCLT fluctuations blow up when a driven exit rate times dt exceeds 2**
- **Where:** `src/volterra_limits.jl:979-1010` (line 993, explicit Euler).
- **Repro:** SIR plus `ν, S --> V`, ν=10, β=0.5, γ=0.2, S=1000, I=10, tspan (0,20), default dt. The final sd of S is about 2.5e15, expected about 0.

**M30. `ctmc_absorption` throws `SingularException` when the chain has a closed recurrent class**
- **Where:** `src/oracles.jl:500, 519-521`.
- **Repro:** SIR plus `a, S --> P; b, P --> S`, S=I=1, β=1, N=2, γ=1, a=b=0.5. Expected `probs = [3/11]`.

**M31. The endemic classification of a `CallableWaning` depends on the time unit**
- **Where:** `src/waning.jl:166`, used at `688-694, 818`.
- **Cause:** the curve is sampled at a fixed age of 1e6.
- **Repro:** 180-day exponential waning in seconds gives `endemic = false`; the equivalent `ExponentialWaning` gives `true`.

**M32. [regression] `ncp_smc` redraws boundary-rounded prior draws instead of nudging them**
- **Where:** `src/inference_ncp.jl:1018-1044`.
- **Cause:** boundary mass q becomes q².
- **Repro:** for `Beta(1.0,0.01)` the boundary fraction is about 0.476, expected 0.69. The log evidence of `β ≤ 0.9` is off by +0.52.

**M33. `threshold_mode` has almost no effect in `DeterministicSellke` on `@susceptibility` models**
- **Where:** `src/deterministic.jl:128-144`; `src/noise.jl:674-680, 761-791`; `src/waning.jl:304`.
- **Repro:** with `n(m) = DeterministicSellkeNoise(m, :stratified, 90, 0, [90])`, the draws `draw_exp(n(m), LANE_Q_IND, i, 0, 1)` for i ≥ 2 are identical under `:harmonic` and `:median`.

**M34. `sellke_sobol(lanes = :auto)` omits lanes the solver uses**
- **Where:** `src/sensitivity.jl:88-105` (entry, initial-age, pulse and carry lanes).
- **Repro:** `μ, ∅ --> I; γ, I --> R` with f = total entries. Every total index is 0, expected about 1 for the entry lane.

**M35. Inference fails when an inferred parameter has base value 0**
- **Where:** `src/inference_ncp.jl:104-141, 739-748, 959-968, 1399`.
- **Cause:** the latent layout is built from the zero-pruned base model.
- **Repro:** add `ν, S --> V` with base ν=0 and call `ncp_elliptical_slice(pv, [:ν=>Uniform(0.0,0.1)], s->0.0; n_samples=4, burnin=0)`. It throws an "unmapped `:q_ord`" error. `asis_sellke_mcmc` with base β=0 throws BoundsError.

**M36. `CHVInversion` error control scales with absolute calendar time**
- **Where:** `src/solvers/hybrid.jl:407` with `y[1] = t` (`1967`).
- **Repro:** t0=738000, hazard 1 for 0.5 time units then 2, budget 1. The event lands at t0+0.843, expected t0+0.75.

### Converters and SciML interface

**M37. Every solve of a converted `DiscreteProblem` returns the same trajectory**
- **Where:** `src/convert.jl:2289-2309`.
- **Cause:** each solve copies the stored RNG, and `seed=` is swallowed.
- **Repro:** `solve(EnsembleProblem(DiscreteProblem(prob; dt=1.0)), SellkeChainBinomial(), EnsembleSerial(); trajectories=100)` gives 100 identical paths.

**M38. The two-argument ensemble solve throws MethodError**
- **Where:** `src/solvers/rtc.jl:11`; the claim at `src/problem.jl:905` is false.
- **Cause:** `AbstractSellkeAlgorithm` is not an `AbstractDEAlgorithm`.
- **Repro:** `solve(EnsembleProblem(prob), SellkeIndividual(); trajectories=10)`. The three-argument form works.

**M39. The documented `FunctionMap()` route evaluates time-dependent rates at the end of each step**
- **Where:** `src/convert.jl:1958-1968, 2173`; vignette 15:283.
- **Repro:** `100.0*(t >= 1.0), S --> R`, dt=1, tspan (0,1). Everyone recovers; `SellkeChainBinomial` recovers nobody.

**M40. `SellkeChainBinomial` solutions interpolate linearly**
- **Where:** `src/convert.jl:2401` (no `interp` passed).
- **Repro:** `sol(0.5)` returns fractional people, and vector queries can throw InexactError. Expected the left state, as `SellkeDiscrete` returns.

**M41. `approximate = :markov_surrogate` is ignored for integer-shape Gamma dwells**
- **Where:** `src/convert.jl:322-334, 416-448, 1525-1526`.
- **Repro:** `κ, 2I --> Q` with `~ Gamma(2.0,1.0), I --> R` throws an error recommending `:markov_surrogate`, which was already passed.

### DSL

**M42. Ordinary Catalyst metadata breaks `@sellke_network`**
- **Where:** `src/dsl.jl:967-970, 996-999, 1100-1103`.
- **Cause:** it emits `β[description = …]`, which is parsed as an array shape.
- **Repro:** `@parameters β [description = "transmission rate"]` errors, although line 1525 and vignette 04:13 promise a strict superset of `@reaction_network`.

**M43. Undeclared `gamma`, `beta`, `min` and similar names inside `~ Dist(...)` are read from the caller's scope**
- **Where:** `src/dsl.jl:27-37, 88, 384-391`.
- **Repro:** with `gamma = 0.2` in scope, `~ Exponential(1/gamma), I --> R` and `:gamma=>2.0` compile to `Exponential(5.0)`, expected `Exponential(0.5)`. Without the global it throws UndefVarError.

## Low Bugs & Doc/Vignette Errors

### Engines and interventions
- **L1.** `src/solvers/discrete.jl:1038-1051`: on (0, Inf) the well-mixed engine never stops when the remaining susceptibles are immune (R14-L7 sibling). The v14 `prob_imm` model without a contact structure returns `MaxIters`.
- **L2.** `src/solvers/discrete.jl:155`: the 1e-12 slack disappears beyond 2^14 steps. `Dirac(18240.0)` with dt=0.57 takes 32001 steps, expected 32000.
- **L3.** `src/solvers/discrete.jl:3080-3090, 3172-3173, 3380-3381`: in households at local probability 1, rounding residue (0.1+0.1+0.1−0.1−0.1−0.1 = 2.8e-17) gives an extinct strain infinite donor weight.
- **L4.** `src/solvers/network.jl:669, 1169` and `src/solvers/discrete.jl:2609, 3436`: a node's 65,536th infection throws ArgumentError (limit at `src/noise.jl:328-329`). Persistent SIS on a small graph reaches it.
- **L5.** `src/solvers/individual.jl:1287, 1327, 1369`, `src/solvers/order_stat.jl:136, 175, 208, 223`, `src/solvers/network.jl:1072, 1106, 1128, 1141`: event times are recomputed as `t + (T - t)` and can land one ulp late.
  - Repro: A→B `Dirac(1.0 + 3*2.0^-51)`, C→D `Dirac(5.3)`, A=1, C=10, `saveat=[5.3]` gives D=0, expected 10.
- **L6.** `src/solvers/individual.jl:573-592`: for `k, 2S + I --> S + 2I` with a neutral `[infectivity]` tag, the (S−1)/2 factor is lost. At S=100, k=0.01, I=1 the hazard is 0.01, expected 0.495.
- **L7.** `src/solvers/individual.jl:1903-1910`: the censored ledger discards `AgeDensity` and `GrowthAge` ages for inactive compartments (R14-H8 sibling).
- **L8.** `src/solvers/hybrid.jl:3104-3107, 3620-3651`: an unrelated intervention redraws chronic `~ Dist(t)` occupants.
  - Repro: `(~ Dirac(t < 5.0 ? Inf : 3.0), mean_rate = 1.0), I --> R` plus a β change at t=10 with carry. Founders exit at 13, expected never.
- **L9.** `src/solvers/hybrid.jl:2143-2149`: `QuadratureInversion` turns negative or NaN hazards into 0. Every other inverter throws (`1305-1306`).
- **L10.** `src/interventions.jl:532-540, 573-574`: carry is stored per timestamp. An atom with `carry_autonomous = true` also rescales in-flight dwells for another atom at the same time that didn't request it.
- **L11.** `src/problem.jl:466, 475`: observables use a fixed `+1e-13` epoch tolerance (R14-M8 sibling). With β changes at 1e-14 and 8e-14, all points in `saveat=[0,4e-14,1e-13]` use the final β.

### Distributions and analytics
- **L12.** `src/distributions.jl:1355-1360, 575`: `sample_conditional_residual` loops forever for values ≥ 2^53, such as `Geometric(1e-17)`. `surrogate_rates_competing([Poisson(3.0), Dirac(1e20)])` throws InexactError.
- **L13. [regression]** `src/distributions.jl:1481`: the absolute 1e-13 knot-merge floor makes `Uniform(0.0,1e-14)` throw under `:equilibrium`.
- **L14.** `src/distributions.jl:1601-1613, 2046-2047`: the age-table cache is keyed on function identity, so redefining `f` in the REPL keeps using the old table.
- **L15.** `src/distributions.jl:714-746, 822-861`: with two or more exits, an infinite E[min] is never reported. `[Dirac(Inf), DiscreteNonParametric([1.0,Inf],[0.5,0.5])]` gives `mean_min` 1.0, expected Inf.
- **L16.** `src/distributions.jl:1811-1833`: `_integrate_exp_surv` still uses a single scale (R14-H13 sibling). `Pareto(1.0,1.0)` at r=1e-6 gives about 12.24, expected 14.238.
- **L17.** `src/distributions.jl:1787-1793, 1932-1939, 1279`: `:equilibrium` throws if one `@branch` arm is `Dirac(0.0)`, though `GrowthAge` works. `InitialHistory` for other compartments also makes an unlisted `Dirac(0.0)` compartment throw.
- **L18.** `src/distributions.jl:2674-2677, 2774`: `with_sellke(rn; exits=[(:I=>nothing)=>Gamma(2.0,1.0)])` on `I --> R` passes validation and is then ignored (R14-L9 incomplete).
- **L19.** `src/observations.jl:428-431, 517-521`: cancellation remains (R14-H15 incomplete).
  - Binomial with n=2^52, y=2^51, p=0.5 gives −55.5, expected −18.25.
  - Negative binomial with y=2^50, μ=1.5y, ϕ=16 gives −40.1, expected −35.35.
- **L20.** `src/laplace.jl:333-341, 398-411, 472-495, 573-581`: `DegreePGF` siblings of R14-M15. `survival_laplace(DegreePGF(Geometric(1e-20)), 1e-20)` gives Inf, expected 0.5.
- **L21.** `src/oracles.jl:615-633`: an atom at Inf produces `0*Inf`. `ball_final_size_exact(1, 1, 1.0, 1.0, DiscreteNonParametric([log(2),Inf],[0.5,0.5]))` errors, expected `[0.25,0.75]`.
- **L22.** `src/waning.jl:839, 857, 908-911`: the initial cohort's `S_eff` is half a step too old (R14-M17 incomplete).
  - Repro: `waning_flln(0.0, Dirac(0.0), ExponentialWaning(1.0), (0.0,1.0); S0=0.0, I0=0.0, R0_init=1.0, dt=0.5).S_eff` is `[0,0.5276,0.7135]`, expected `[0,0.3935,0.6321]`.
- **L23.** `src/waning.jl:95-115`: `CallableWaning` validates `max_sus` but never uses it.
- **L24.** `src/volterra_limits.jl:382-394`: `can_convert_volterra` returns true for tspan (0, Inf), and the conversion then throws InexactError.

### Gradients, inference and diagnostics
- **L25.** `src/gradients.jl:58-74`: `local_event_sensitivities` makes the low arm negative for β=3e-7, which throws. It also never checks `retcode`.
- **L26.** `src/diagnostics.jl:719-720, 733, 1493`: `loglikelihood_sellke_path` returns −Inf on an infinite horizon with a permanent occupant. Repro: `~ Exponential(1/γ), I --> R` with γ=0; expected a finite value.
- **L27.** `src/diagnostics.jl:135-155, 202-206`: `sellke_residuals` misclassifies same-net reactions under `exit_grouping = :combined`. With `β/N, S+I --> 2I; ε, S --> I`, every spontaneous infection is scored as transmission.
- **L28.** `src/inference_ncp.jl:1490-1501`: centered and ASIS initialisation never checks for a finite prior. With prior `MixtureModel([Uniform(0.1,0.3),Uniform(0.7,0.9)],[0.5,0.5])` the chain freezes at 0.5.
- **L29.** `src/rare_events.jl:585-599`: hosts who may never leave the latent stage are counted as infectious.
  - Repro: S=E=1, N=2, β=2, γ=1, E→I `DiscreteNonParametric([1.0,Inf],[0.5,0.5])`, `:rb_plain`. Gives 0.50, expected 0.25.
- **L30.** `src/rare_events.jl:302-327`: `:naive_mc` reports se=0 and CI (1,1) when every replicate hits. Repro: `rare_event_final_size(50, 5, 3.0, Exponential(1.0), 1; method=:naive_mc, n_samples=50)`.

### Converters
- **L31. [regression]** `src/convert.jl:793-795`: `convertible_types(prob; include_approximate=false)` still lists the `:approximate` Erlang `DiscreteProblem`.
- **L32.** `src/convert.jl:578-582, 607, 769`: `~ Exponential` with `:equilibrium` is reported unsupported, but the conversion works and is exact.
- **L33.** `src/convert.jl:836-872` vs `1723-1725`: flows with `jump_affect!` are listed as convertible to `ODEProblem`, but the constructor throws.
- **L34.** `src/convert.jl:1305-1345, 1567`: after Erlang expansion, `remake(op; p=[:γ=>10.0])` silently does nothing, because the stage rates are numeric constants.
- **L35.** `src/convert.jl:1332, 1499, 1539`: rebuilt reactions drop `[noise_scaling]` metadata.
- **L36.** `src/convert.jl:2289-2318`: `solve(dprob, SellkeChainBinomial(...))` ignores the algorithm's `hazard_mode` and the problem's stored kwargs.
- **L37.** `src/convert.jl:244`: `round(Int, μ²/v)` overflows. `Uniform(4.999999999,5.000000001)` with `:erlang` throws InexactError.
- **L38.** `src/convert.jl:347, 371, 483-492`: the surrogate for `Dirac(0.0)` has an infinite rate, so the ODE right-hand side is NaN at I=0.
- **L39.** `ext/SellkeJumpProcessesExt.jl:197-221`: `solve(prob, SortingDirect(); seed=k)` ignores `seed` and the problem's stored `saveat`, so 100 seeds give one trajectory.
- **L40.** `ext/SellkeJumpProcessesExt.jl:15, 21, 127, 129`: `Float64(...)` on dual numbers breaks implicit steppers, e.g. `solve(JumpProblem(prob_flow, Direct()), Rosenbrock23())`.
- **L41.** `ext/SellkeJumpProcessesExt.jl:149-153`: `save_positions` is not passed to `VariableRateJump`, so `saveat` output from flow models also contains every jump time.

### DSL and metadata
- **L42.** `src/dsl.jl:945-962`: in a `@parameters begin … end` block, `β = 0.5, [bounds = (0.0, 1.0)]` drops the bounds, so `:β=>5.0` is accepted.
- **L43.** `src/dsl.jl:158-165, 1351`: a literal `~ Dirac(Inf)` or `~ Exponential(Inf)` creates a required parameter named `Inf`.
- **L44.** `src/dsl.jl:164-165, 1351` and `src/adapter.jl:171-187`: a literal `~ Dirac(0.0)` is rejected with a false "boundary feasibility" message.
- **L45.** `src/dsl.jl:335-356, 1476`: `@parameters γ::Float64` with `~ Exponential(1/γ)` declares γ twice, and Catalyst errors.
- **L46.** `src/dsl.jl:262-267, 1402-1409`: the zero-source `@flow` guard misses `X <-- ∅` and `Ø --> X`, so X is imported at rate 1.0.
- **L47.** `src/interventions.jl:408-409`: `@interventions conflict_policy = pol begin … end` does not escape `pol`, giving UndefVarError.
- **L48.** `src/metadata.jl:89-106, 127-130`: `sellke_extend` treats different closures as equal because all have the label "parametric". The first one wins silently, though the docstring promises an error.
- **L49.** `src/stratify.jl:534-538`: observables that mention a split parameter are dropped without warning.

### False docstrings
- **L50.** `src/solvers/final_size.jl:59`: `n_nonempty` is documented as counting nonempty intervals, but line 1178 counts tapes with positive prior mass.
- **L51.** `src/gradients.jl:112-114`: claims a check against the saltation formula that does not exist.
- **L52.** `src/discrete_methods.jl:514-515`: says it simulates `SellkeDiscrete(; dt)`, whose default is `:substep`, but uses `:ordered` (`525, 550`).
- **L53.** `src/noise.jl:491`: says `:midpoint` falls back to van der Corput; the code uses a √p Weyl sequence.

### Docs and vignettes
- **L54. [regression]** `docs/src/vignette_nonmarkovian.md:39-46`: the new snippet throws. `:p_hosp`, `:θ_E`, `:μ_I`, `:σ_I` and species `:D` don't exist in `hosp_seir`, and five parameters are missing. The history example also sums to 92 with N=100. Corrected values:
```julia
u0 = [:S=>90, :E=>5, :I=>5, :H=>0, :R=>0]
p  = [:β=>0.5, :σ=>0.3, :k_E=>3.0, :p_H=>0.2, :μ_H=>1.5, :σ_H=>0.4, :k_R=>4.0, :γ_R=>0.2, :μ_D=>0.01, :N=>100.0]
# prob_hist: [:S=>98, :E=>0, :I=>2, :H=>0, :R=>0]
```
- **L55.** Vignette 29:109 says frequency and rapid turnaround dominate sensitivity. In the runs recorded in the v9 Codex review, cutting the lag from 3 days to 1 saves about 4 cases, while raising sensitivity from 65% to 85% saves about 41.
- **L56.** Vignette 14:150 says the cavity identity fails if susceptible presence changes denominators. Clamping keeps the node present, so it holds, as the vignette's own Section 4 shows.
- **L57.** Vignette 22:114 claims a "very small SE" for coupled finite differences. The v8 Codex review recorded 0.412 and 0.482, against 0.206 (score) and 0.140 (auxiliary path).
- **L58.** Vignette 02:11: L1.1–L1.7 are proved in Pass 2, not Pass 1, and the rank-1 test is a row-normalised comparison, not 2×2 minors.
- **L59.** `README.md:7, 20` (outside your stated scope): the "exact R₀ and final size" claim needs the single-exit/`@branch` qualifier. The "exact" Erlang claim is now false for `DiscreteProblem`.
- **L60.** Vignette 15:222-225 says `SDEProblem` supports `ContinuousFlow`; `src/convert.jl:882` rejects it.
- **L61.** Vignette 20:3, 15 and `src/sensitivity.jl:110, 407, 964` call the coupling Fréchet–Hoeffding. It is only pathwise monotone.
- **L62.** Vignette 10:58-59 prints a three-way agreement, but `max_dt` never uses `s_quad`.
- **L63.** Vignette 19:9 and `docs/src/vignette_coupling_inference.md:5` say every draw is Philox. Split coupling and chain-binomial use Xoshiro.
- **L64.** Vignette 01:17 says any `Catalyst.ReactionSystem` compiles; the adapter rejects several kinds (`src/adapter.jl:221-259`).
- **L65.** Vignette 06:188-189 labels the symmetric matrix `[2.4 0.8; 0.8 1.4]` "asymmetric WAIFW".

## Performance & Inefficiencies

- **Uncached heterogeneity evaluator:** `src/solvers/individual.jl:104-115, 653-664` recompiles on every `remake` or intervention epoch, and allocates on every evaluation.
- **Constant hazards integrated numerically:** `src/problem.jl:701-702` sends every intervention problem to the ODE path, at about 19–25 hazard evaluations per event.
- **Age tables:** `src/distributions.jl:1775-1779, 1963-2012` recompute knots per founder before the cache lookup. Each draw costs about 45×32 density evaluations (`1574-1593`).
- **Slice samplers:** `src/inference_ncp.jl:753-765, 973-985, 1458-1468` call `remake` and reclassify on every shrink with θ fixed. Accepted trajectories are simulated twice (`1518-1519`).
- **Oversized latent space:** `src/inference_ncp.jl:114-126` allocates coordinates for occupants of absorbing compartments.
- **Cavity estimators:** `src/gradients.jl:977-989` and `src/discrete_methods.jl:925-935` re-simulate nodes that were never infected. `src/discrete_methods.jl:848-870` scans all N² pairs each step.
- **Households and multilayer global pressure:** `src/solvers/network.jl:536-546, 598-601, 1088-1102, 1153-1156` scan all active units on every event.
- **Converters:** symbolic lowering repeats on every conversion, the chain-binomial plan is rebuilt per replicate, and the coupled ODE right-hand side allocates per call (`src/convert.jl:1769-1775`).
- **`stratify` closures:** `src/stratify.jl:27-48` copies the whole parameter dictionary on each call.
- **Waning engine:** `src/waning.jl:379-388` recomputes the same four force-of-infection values for every agent.
- **FCLT:** `src/volterra_limits.jl:1040-1058` could pool cohorts for exponential compartments, going from O(n²) to O(n) per path.
- **CTMC oracle:** `src/oracles.jl:61, 259` stores dense `Q` plus one dense `dQ` per parameter for very sparse matrices.
- **Repeated per-person work:** `src/solvers/discrete.jl:1115, 1245` recomputes outcome weights for each crossing, and `src/solvers/hybrid.jl:3595-3600` compares dwell specs per occupant.
