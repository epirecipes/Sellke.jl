# Round 25 audit: HEAD diff (`3042319`) and Slice B

I found 15 bugs: 3 High, 6 Medium, 4 Low and 2 Doc. Seven are Round 24 regressions, including all three High ones. Two lines in each of two helpers, plus one restored reset in `Households`, fix all three.

**Nothing was executed.** The session's permission mode blocked both Julia and Python, so every result is hand-traced from source. Run the reproducers before acting on them. I changed no repository files and did not open the other Round 25 reviews.

`(v, e)` means v·2^e, the mantissa-exponent form Round 24 introduced.

| ID | Severity | Origin | Defect |
|---|---|---|---|
| B-H1 | High | Regression | Global infection pressure collapses when an infective changes stage |
| B-H2 | High | Regression | `Households` keeps infecting with zero infectives |
| B-H3 | High | Regression | Contributions are dropped at totals above ~2^60 or below ~2^-60 |
| B-M1 | Medium | Pre-existing | `beta_interval` ignores embedded `@interventions` |
| B-M2 | Medium | Incomplete R24 fix | Float64 overflow still decides donors and local hazards |
| B-M3 | Medium | Pre-existing | `MaxIters` with `saveat` returns an empty or stale trajectory |
| B-M4 | Medium | Pre-existing | Default `CHVInversion()` mistimes events across zero-hazard gaps |
| B-M5 | Medium | Incomplete R24 fix | Float64 `@flow` multipliers get unscaled `u_eff` |
| B-M6 | Medium | Regression | `build_epn(::MultiLayer)` undercounts edges for overlapping groups |
| B-L1 | Low | Regression | Weak-derivative gradient throws at huge finite hazard |
| B-L2 | Low | Regression | `ExponentialWaning(ω)(Inf)` returns `Inf` for tiny ω |
| B-L3 | Low | Regression | Dual converted to Float64 in `_trunc_logZ_ad` |
| B-L4 | Low | Pre-existing | `sol[1:2]` silently returns transposed data |
| B-D1 | Doc | Pre-existing | "Pathwise identical" claim is false for role-tagged exits |
| B-D2 | Doc | Pre-existing | `TimeInstant` documented as a permanent step |

## High

### B-H1: global infection pressure collapses on a stage change
- **Where:** `src/solvers/network.jl:465-504` (subtract at 492, add at 495, called from 1035); helper `src/lowrank_epn.jl:241-250`.
- **Affects:** `SellkeNetwork` with `MultiLayer`, `β_global > 0` and two or more infectious stages, at ordinary magnitudes.

```julia
rn = @sellke_network begin
    @species A(t) [infectivity = Dirac(0.01)]
    @species B(t) [infectivity = Dirac(0.01)]
    β, S + A --> 2A
    β, S + B --> A + B
    ~ Dirac(1.0), A --> B
    ~ Dirac(5.0), B --> R
end
prob = SellkeProblem(rn, [:S => 1, :A => 40, :B => 0, :R => 0], (0.0, 10.0), [:β => 1.0])
ml = MultiLayer(41, NamedTuple[]; β_global = 41.0)
mean(solve(prob, SellkeNetwork(ml); seed = r)[:S][end] == 0 for r in 1:5000)
```

- **Expected:** pressure 0.40 × 6 = 2.4, so P(infected) = 0.909.
- **HEAD:** 0.40 × 1 + 0.01 × 5 = 0.45, so P = 0.362.
- **Trace:** the total 0.40 is stored as (0.8, −1). Subtracting raw (0.01, 0) sees `e2 > e1` and returns (0, 0). Adding 0.01 gives (0.64, −6), which is not small enough against the peak to trigger a rebuild, so the other 39 contributions are lost.
- **Without heterogeneity:** with relative infectivity 0.2 for A and 1.0 for B, and two A founders, HEAD gives 1.0 then 1.8. The truth is 1.2 then 2.0.
- **Root cause:** the helpers compare only exponent fields, so both operands must be normalized, but `w_old` is passed raw. Plain removals hit the same branch but then rebuild, so they stay correct.
- **Fix:** add these lines at the top of `_lr_me_add` and `_lr_me_sub_nonneg`:

```julia
v1, e1 = _lr_me_norm(v1, e1)
v2, e2 = _lr_me_norm(v2, e2)
```

### B-H2: `Households` keeps infecting after the last infective recovers
- **Where:** `src/solvers/network.jl:1675-1678`, with raw subtractions at 1579 and 1592.
- **Affects:** infectivity totals of about 2^60 (1.2e18) or more, the range Round 24 was hardening.

```julia
rn = @sellke_network begin
    @species I(t) [infectivity = Dirac(1e20)]
    β, S + I --> 2I
    ~ Dirac(1.0), I --> R
end
prob = SellkeProblem(rn, [:S => 1, :I => 1, :R => 0], (0.0, Inf), [:β => 1.0])
hh = Households([1, 1]; β_local = 0.0, β_global = 1e-20)
mean(solve(prob, SellkeNetwork(hh); seed = r)[:S][end] == 0 for r in 1:5000)
```

- **Expected:** hazard 0.5 for one time unit, so 0.393.
- **HEAD:** 1.0. A threshold of 0.9, for example, gives an infection at t = 1.8, although no infective has existed since t = 1.
- **Root cause:** the total is (0.6776, 67). Removing raw (1e20, 0) has an exponent gap of −67, below the −60 cutoff, so the subtraction is skipped. The reset at 1676 writes `I_eff_tot`, which nothing reads any more.
- **Fix:** apply the B-H1 normalization. At 1676, also reset `I_eff_tot_v`, `I_eff_tot_e`, `I_eff_tot_peak_v` and `I_eff_tot_peak_e`, as `discrete.jl:4740-4744` does.

### B-H3: contributions dropped at extreme magnitudes
- **Where raw operands are passed:**
  - `final_size.jl:1093, 1168, 1209`
  - `network.jl:455, 492, 495, 763, 1302, 1306, 1532, 1536, 1579, 1586, 1592, 1618, 1622`
  - `discrete.jl:2664, 2697, 2701, 3408`
  - `hybrid.jl:2151, 3040`

```julia
rn = @sellke_network begin
    β, S + I --> 2I
    ~ Dirac(1e20), I --> R
end
beta_interval(rn, [:S => 3, :I => 2, :R => 0], [:β => 1.0], 0, SellkeNoise(1, 1)).hi
```

- **Expected:** `q1 / 2e20`, where `q1` is the smallest threshold.
- **HEAD:** `q1 / 1e20`, because (0.6776, 67) + (1e20, 0) skips the second term. `Dirac(1e-20)` fails the same way.
- **Removals:** with two infectives at 1e304, pressure stays at twice the true value after one recovers.
- **Donor choice:** at `discrete.jl:3408`, two neighbours with step hazard 1e308 always yield the first one instead of 50/50.
- **Why tests miss it:** `test_review_v24_regressions.jl:461-478` only checks that some infection occurs.
- **Fix:** the B-H1 normalization; no call-site changes needed.

## Medium

### B-M1: `beta_interval` and `rao_blackwell_posterior` ignore embedded `@interventions`
- **Where:** `src/solvers/final_size.jl:1004-1022, 1030-1039, 2144-2157`.

```julia
rn = @sellke_network begin
    β / N, S + I --> 2I
    γ, I --> R
    @interventions begin
        npi = set_param(:β, 0.0; at = 0.0)
    end
end
beta_interval(rn, [:S => 1, :I => 1, :R => 0], [:β => 1.0, :γ => 1.0, :N => 2.0], 1, SellkeNoise(1, 1))
```

- **Expected:** `ArgumentError`, as `final_size` (539-541) and `SellkeRTC` (`rtc.jl:392-393`) give.
- **HEAD:** a non-empty interval with upper end `Inf`, although transmission is off from t = 0 and a final size of 1 is impossible.
- **Root cause:** no entry point checks `meta.interventions`.
- **Fix:** add the `final_size` guard to all three.

### B-M2: Float64 overflow still decides donors and local hazards
- **Where:**
  - `network.jl:735, 857-884` (global donor)
  - `network.jl:594, 643-656, 682-684, 848-856` (local hazard)
  - `network.jl:1337-1339` (household strain)
  - `discrete.jl:3246-3256, 3306-3312, 4116-4117, 4230-4296`

```julia
rn = @sellke_network begin
    @species S(t) [susceptibility = Dirac(1e-308)]
    @species A(t) [infectivity = Dirac(1e304)]
    @species B(t) [infectivity = Dirac(1e304)]
    β, S + A --> 2A
    β, S + B --> 2B
    ~ Dirac(10.0), A --> R
    ~ Dirac(10.0), B --> R
end
prob = SellkeProblem(rn, [:S => 400, :A => 1, :B => 1, :R => 0], (0.0, 5.0), [:β => 1.0])
solve(prob, SellkeNetwork(MultiLayer(402, NamedTuple[]; β_global = 1e7)); seed = 1)
```

- **Expected:** a per-person hazard of 4.98, with strains A and B each taking half the infections on average.
- **HEAD:** `λ_glob` = 4.98e308 becomes `Inf`, `u_g` becomes `NaN`, and `_fenwick_sample` returns slot 1. Strain B never transmits.
- **Local version:** take a node with susceptibility 1e-308 and two neighbours of infectivity 1e308 (weight 1). Its hazard should be 2, but HEAD infects it at t0 and always credits the second neighbour.
- **Fix:** keep donor and local sums in mantissa-exponent form, or divide by the largest weight before summing.

### B-M3: `MaxIters` with `saveat` returns an empty or stale trajectory
- **Where:**
  - `individual.jl:1824-1834`
  - `order_stat.jl:238-248`
  - `network.jl:797-807, 1469-1479`
  - `discrete.jl:1969-1984` (with 2524-2531), `3837-3863`, `4747-4772`
  - `hybrid.jl:3340-3350, 3579-3590, 5096-5108`

```julia
sir = @reaction_network begin
    β / N, S + I --> 2I
    γ, I --> R
end
prob = SellkeProblem(sir, [:S => 9, :I => 1, :R => 0], (0.0, 10.0), [:β => 5.0, :γ => 0.1, :N => 10.0])
sol = solve(prob, SellkeIndividual(); seed = 1, maxevents = 2, saveat = [5.0])
```

- **Expected:** the last valid `(t, u)` is recorded, as R23-M5 (`rtc.jl:282-285`) and R24-M6 (`waning.jl:775-783`) now do.
- **HEAD:** `sol.n_events == 2` but `sol.t` and `sol.u` are empty whenever the third event comes before t = 5, which is nearly always. `saveat = [0.0, 5.0]` returns only the initial state.
- **Fix:** before breaking, `if isempty(ts) || ts[end] < t; push!(ts, t); push!(us, copy(u)); end`.
- **Related:** the hybrid `:failed` branch (3307-3311) also returns before flushing save points already passed.

### B-M4: default `CHVInversion()` mistimes events across a zero-hazard gap
- **Where:** `src/solvers/hybrid.jl:2298-2303, 2328, 1791-1794`, with step acceptance at 412 and 422.

```julia
rn = @reaction_network begin
    a * ifelse(abs(t - 2.0) > 1.0, 1.0, 0.0), ∅ --> X
end
prob = SellkeProblem(rn, [:X => 0], (0.0, 10.0), [:a => 1.0])
solve(prob, SellkeHybrid(CHVInversion()); seed = 1)
```

- **Expected:** a hazard budget of 1.5 places the event at t = 3.500.
- **HEAD:** about 3.578 by hand trace. The delay can reach 0.355 for budgets in [1, 2) and grows with the budget. Active windows shorter than that can be skipped entirely.
- **Root cause:** the phantom rate is applied only if the hazard is at most 1e-12 at the start of the segment. Otherwise the 1e-14 floor makes dt/ds = 1e14, and any step at `h_floor` (16 eps) is accepted whatever its error.
- **Not affected:** `ifelse(t op constant)`, which is split at breakpoints. `abs`, `mod`, `max(0, sin(t))` and windowed `@infectivity` are affected.
- **Fix:** when `phantom_rate == 0` and the hazard is time-varying, kernel, flow or threshold driven, always set `pr_eff = max(1e-2, 1/max(1, t_limit - t))`. Thinning keeps this exact.

### B-M5: Float64 `@flow` multipliers receive unscaled `u_eff`
- **Where:** `src/solvers/hybrid.jl:1400-1412, 2521-2531`. The generic path (1625-1630, 1906-1911) is correct.

```julia
rn = @sellke_network begin
    @species I(t) [infectivity = Dirac(1e308)]
    @flow begin
        W(t) = 0.0 => -W
    end
    β * exp(-W) * I, S --> I
    ~ Dirac(10.0), I --> R
end
prob = SellkeProblem(rn, [:S => 1, :I => 2, :R => 0], (0.0, 10.0), [:β => 1e-308])
solve(prob, SellkeHybrid(); seed = 1)
```

- **Expected:** hazard 2.0, so infection is near certain.
- **HEAD:** the infectivity sum overflows and is stored as 2e308·2^-64 with exponent 64. The multiplier ignores the exponent and returns 1.08e-19, so infection never happens.
- **Fix:** pass `_safe_ldexp_scale(u_eff[i], u_eff_exp[i])` values when any exponent is nonzero.

### B-M6: `build_epn(::MultiLayer)` undercounts edges for overlapping groups
- **Where:** `src/lowrank_epn.jl:1193-1207`, random key at 1202. Ordinary magnitudes.

```julia
ml = MultiLayer(2, [(groups = [[1, 2], [1, 2]], β = 1.0, freq_dep = false)])
mean(build_epn(ml, Dirac(1.0); noise = SellkeNoise(1, r)).n_edges for r in 1:20_000) / 2
```

- **Expected:** 1 − e^−2 = 0.865. The `MultiLayer` docstring says hazard sums over "every group containing `i`", and `SellkeNetwork` and the pre-HEAD code do sum.
- **HEAD:** 1 − e^−1 = 0.632.
- **Root cause:** every group in a layer reuses the same threshold draw, so the edge depends on the largest group weight, not the sum. Partial overlap such as `[[1,2,3],[1,2,4]]` is also affected.
- **Fix:** loop with `for (g_idx, grp) in enumerate(layer.groups)` and use `g_idx` as the last argument of `draw_exp`.

## Low

### B-L1: `discrete_weak_derivative_gradient` throws at huge finite hazard
- **Where:** `src/discrete_methods.jl:127-133`, called at 469 and 471.
- **Reproducer:** `discrete_weak_derivative_gradient(1, 1, 0.5, 1.0, 1; param = :γ, dt = 1e20)`
- **Expected:** gradient 0.0, as before HEAD. **HEAD:** `InexactError` from `floor(Int, -h / log(2.0))` once h exceeds about 6.4e18.
- **Fix:** return `(0.0, 0)` when `h > 1e15`.

### B-L2: `ExponentialWaning(ω)(Inf)` returns `Inf` for tiny ω
- **Where:** `src/waning.jl:42-50`.
- **Reproducer:** `ExponentialWaning(1e-7)(Inf)`
- **Expected:** 1.0. **HEAD:** `Inf`, for any ω below 2^-21 (4.8e-7), because `frexp(Inf)` gives exponent 0 and the small-product branch runs. The package itself only evaluates finite ages.
- **Fix:** `isinf(af) && return w.max_sus` after the zero checks.

### B-L3: `_trunc_logZ_ad` converts a Dual to Float64
- **Where:** `src/diagnostics.jl:1088, 1090, 1114`.
- **Reproducer:** `ForwardDiff.derivative(γ -> Sellke._logccdf_ad(truncated(censored(Exponential(1/γ); lower = 0.5), 0.0, 10.0), 2.0), 0.3)`
- **Expected:** a finite derivative, as before HEAD. **HEAD:** `MethodError`, because `la` is a literal `0.0` (line 1530) and `oftype(la, lf_hi)` forces a Dual into Float64.
- **Fix:** convert to the promoted type of `la`, `lf_hi` and `lf_lo`.

### B-L4: `sol[1:2]` returns transposed data
- **Where:** `src/problem.jl:537-548`.
- **Reproducer:** an SIR solution with `saveat = [0.0, 10.0]`, then `sol[1:2]`.
- **Expected:** `[sol.u[1], sol.u[2]]`, consistent with `sol[1]`. **HEAD:** `[[S(0), S(10)], [I(0), I(10)]]`. With more time points than species it throws `BoundsError` instead.
- **Root cause:** integers fail species lookup, and the fallback treats `sol[1]` as a species column.
- **Fix:** `syms isa AbstractVector{<:Integer} && return sol.u[syms]`.

## Doc

### B-D1: "pathwise identical" is false for role-tagged exits
- **Where:** `final_size.jl:12-13`, `individual.jl:15`; `classify.jl` certifies these models as Level 1.
- **Reproducer:** `β, S + I --> 2I`; `ν, S + I --> V + I, [sellke_role = :vaccination]`; `~ Dirac(1.0), I --> R`, with S = I = 1 and β = ν = 1.
- **Result:** `final_size` uses one ordered threshold (exit if at most 2). `SellkeIndividual` uses two separate thresholds (exit if the smaller is at most 1). The laws agree, but the outcomes differ on about 23% of seeds.
- **Fix:** qualify both docstrings, or exclude multi-role models unless equivalence is `:counts`.

### B-D2: `TimeInstant` documented as a "permanent parameter step"
- **Where:** `src/interventions.jl:14-15`; contradicted by assertions at 302, 431, 442 and 710.
- **Reproducer:** `epochize(InterventionProgram([InterventionAtom(:step, :β, :parameter, TimeInstant(5.0), SetEffect(0.1), false)]))`
- **Expected per the docstring:** a step at t = 5. **HEAD:** `TypeError`.
- **Fix:** say `TimeInstant` is for state pulses only, and permanent steps use `TimeSpan(t, Inf)`.

## Per-File Audit Status Table

| Scope | Status |
|---|---|
| HEAD diff (`src`; no `ext` files changed) | B-H1, B-H2, B-H3, B-M2, B-M5, B-M6, B-L1, B-L2, B-L3 |
| `src/adapter.jl` | CLEAN |
| `src/classify.jl` | B-D1 |
| `src/contact.jl` | CLEAN |
| `src/dsl.jl` | CLEAN |
| `src/interventions.jl` | B-D2 |
| `src/metadata.jl` | CLEAN |
| `src/problem.jl` | B-L4 |
| `src/stratify.jl` | CLEAN |
| `src/solvers/discrete.jl` | B-H3, B-M2, B-M3 |
| `src/solvers/final_size.jl` | B-H3, B-M1, B-D1 |
| `src/solvers/hybrid.jl` | B-H3, B-M3, B-M4, B-M5 |
| `src/solvers/individual.jl` | B-M3, B-D1 |
| `src/solvers/network.jl` | B-H1, B-H2, B-H3, B-M2, B-M3 |
| `src/solvers/order_stat.jl` | B-M3 |
| `src/solvers/rtc.jl` | CLEAN |

## Non-Bug Performance Notes
- Raw operands make `_lr_me_sub_nonneg` return zero for any total below 0.5. That forces a full rebuild on each removal in network households and the discrete graph engine. The B-H1 fix removes this cost.
- `_apply_init_state_pulses!` (`hybrid.jl:704-732`) is dead code.
