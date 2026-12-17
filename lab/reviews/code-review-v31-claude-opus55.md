# Round 31 audit of `Sellke.jl` at `55ce46f`: shared diff and Slice B

**Result: 8 confirmed bugs (3 Medium, 5 Low).** `55ce46f` introduced two, three are incomplete Round 30 fixes, and three are older.

**Nothing was executed.** The permission mode blocked Julia and Python, so every counterexample is a hand trace against HEAD. ForwardDiff behaviour comes from the installed 1.5.0 source. The fixes are untested, so run the triggers first. No files were edited.

Snippets assume `using Sellke, Catalyst, Distributions, ForwardDiff`.

---

## 1. Executive Summary

| Critical | High | Medium | Low | Doc | Total |
|---|---|---|---|---|---|
| 0 | 0 | 3 | 5 | 0 | **8** |

**`55ce46f` regressions and missed siblings**
- **Introduced by the commit:**
  - B-M3: second-order AD terms lost in `laplace.jl`.
  - B-L3: wrong formula in the new underflow branch.
- **Incomplete Round 30 fixes:**
  - B-L1: three missed siblings of R30-L4.
  - B-L4: R30-H8.
  - B-L5: R30-M11, `Truncated` case.
- **Older:** B-M1 and B-M2 (both gaps in the R22-M1 fix), and B-L2.

**Slice B file status**

| File | Status |
|---|---|
| `src/solvers/individual.jl` | B-L1 |
| `src/solvers/order_stat.jl` | **CLEAN** |
| `src/solvers/rtc.jl` | **CLEAN** |
| `src/solvers/final_size.jl` | **CLEAN** |
| `src/solvers/network.jl` | **CLEAN** |
| `src/solvers/hybrid.jl` | B-M1, B-M2, B-L1, B-L2 |
| `src/solvers/discrete.jl` | B-L1 |
| `src/classify.jl` | B-L5 |
| `src/dsl.jl` | **CLEAN** |
| `src/interventions.jl` | **CLEAN** |
| `src/metadata.jl` | **CLEAN** |
| `src/plotting.jl` | **CLEAN** |
| `src/problem.jl` | **CLEAN** |
| `src/stratify.jl` | **CLEAN** |
| `src/tree.jl` | **CLEAN** |

---

## 2. `55ce46f` Diff Hunk Checklist

| Changed file | Verdict |
|---|---|
| `ext/SellkeReproductiveNumbersExt.jl` | OK |
| `src/classify.jl` | **B-L5** |
| `src/diagnostics.jl` | **B-L3**, **B-L4** |
| `src/discrete_methods.jl` | OK |
| `src/distributions.jl` | **B-L4** (`_safe_log_ad`); the R30-L4 hunk is OK but missed siblings (B-L1) |
| `src/gradients.jl` | OK |
| `src/inference_ncp.jl` | OK |
| `src/laplace.jl` | **B-M3**, **B-L3** |
| `src/observations.jl` | OK |
| `src/problem.jl` | OK |
| `src/solvers/discrete.jl` | Hunks OK; unfixed B-L1 sibling at 389–391 |
| `src/solvers/final_size.jl` | OK |
| `src/solvers/individual.jl` | Hunks OK; unfixed B-L1 sibling at 2666–2669 |
| `src/solvers/network.jl` | OK |
| `src/solvers/order_stat.jl` | OK |
| `src/volterra_limits.jl` | OK |
| `src/waning.jl` | OK |

---

## 3. Detailed Findings

### B-M1 (Medium): default hybrid solver infects an agent whose hazard is zero

- **Location:** `src/solvers/hybrid.jl:1782` (`_CalTimeStop`), `:463` and `:468` (event acceptance), `:2380-2395` (group selection)
- **Origin:** pre-existing; incomplete fix of R22-M1, which special-cased only `rq == 0.0`

**Trigger**
```julia
rn = @sellke_network begin
    β,  A + I --> 2I, [threshold = Dirac(0.7)]
    β2, B + J --> 2J, [threshold = Dirac(1e-14)]
end
prob = SellkeProblem(rn, [:A => 1, :I => 1, :B => 1, :J => 0], (0.0, 10.0),
                     [:β => 1.0, :β2 => 1.0])
solve(prob, SellkeHybrid(); seed = 1)[:B][end]   # 0 at HEAD; must be 1, since J ≡ 0
```

**Trace**
1. `rem_Q = [0.7, 1e-14]`. The stop function is `max(y_A - 0.7, y_B - 1e-14)`. Since `y_B` stays 0, it never drops below `-1e-14`.
2. `h_max = 0.5`. The first step ends at `y_A = 0.5` with no crossing. The second ends at `y_A = 1.0`, so `g0 = -1e-14`, `g1 = 0.3` and `tol_g = 1e-13`.
3. The Hermite guess is θ = 0.4000001, where the stop value is +4.8e-8. That is not accepted and becomes `hi`. The secant step falls inside the 2% margin, so the code bisects to θ ≈ 0.2.
4. At t ≈ 0.6, `y_A = 0.6` and the stop value is `max(-0.1, -1e-14) = -1e-14`. Line 468 accepts this as a hit.
5. In selection, `v_A = -0.1` and `v_B = -1e-14`. Line 2386 skips only `rq == 0.0`, so B wins.
6. Lines 3770 and 3839 pop the B agent and apply the reaction without checking the hazard.

**Reach**
- It needs `0 < rq ≤ 1e-13` in a zero-hazard group while another group crosses, as with two strains, disconnected strata or delayed seeding.
- For `Gamma(0.1, 1.0)`, the threshold used in the R22-M1 regression test, P(Q ≤ 1e-13) is 5.3% per agent. With 100 such agents, 99.6% of runs contain at least one.
- `Exp(1)` thresholds are essentially unaffected.
- The existing test misses this because it has only one driven group.

**Fix** (also needed for B-M2): measure progress relative to the remaining threshold.
```julia
# _CalTimeStop (1782) and _CHVStop (2105)
v = rq == 0.0 ? (yg > zero(yg) ? yg : convert(eltype(y), -1.0)) : (yg / rq - one(yg))
# selection (2386-2387)
yg > 0.0 || continue
v = rq == 0.0 ? Inf : yg / rq - 1.0
```
Use the same relative form for the entry channels (1789, 2397) and the CHV time cap (2097).

---

### B-M2 (Medium): `CHVInversion` loses small-threshold crossings and jumps to `t_limit`

- **Location:** `src/solvers/hybrid.jl:2105`, `:463`, `:468`, `:2671-2682` (attribution), `:2702-2704`
- **Origin:** pre-existing; same area as R22-M1

**Trigger**
```julia
rn = @sellke_network begin
    β * t, S + I --> E + I, [threshold = Dirac(1e-14)]
end
prob = SellkeProblem(rn, [:S => 1, :I => 1, :E => 0], (0.0, 10.0), [:β => 1e6])
solve(prob, SellkeHybrid(CHVInversion()); seed = 1)[:S][end]   # 1 at HEAD; must be 0
```

**Trace** (numbers for an exponential budget Δ = 1; the outcome is the same for any Δ > 0.002, about 99.8% of seeds)
1. `λ0 = 0`, so `pr_eff = 0.1` (2533) and `y_g(s) = 5e7·s²`. The first step is h = 0.05, with `y_g(h) = 1.25e5` and `tol_g = 1e-13`.
2. The root is at θ = 2.8e-10, below the Hermite resolution. Iteration starts at θ = 2⁻²¹ with `y = 2.84e-8`.
3. Bisection divides `y` by 4 each time, reaching 1.735e-12 and then 4.337e-13. There the secant ratio, 0.0231, first exceeds the 2% margin.
4. The secant step gives `y = 2.3e-16`, so `gm = -9.77e-15`. Since `|gm| ≤ 1e-13`, this returns `:hit` with only 2% of the threshold accrued.
5. Attribution requires `v ≥ -1e-6·rq = -1e-20` (2674, 2678), so `hit_g = 0`.
6. Lines 2702–2704 return `t_cross = t_limit = 10` with `:limit`. All pressure after t ≈ 2e-11 is skipped. The true infection time is 1.4e-10.

**Reach**
- Any accepted iterate with `-1e-13 ≤ gm < -1e-6·rq` is lost, which is possible whenever `rq < 1e-7`.
- It occurs when pressure grows from zero: a kernel with K(0) = 0, a `@flow` state starting at 0, or a rate like `β*t`. Secant iterates then approach the root from below.
- If the next limit is the founder's recovery, the founder infects nobody.

**Fix:** apply the relative stop function from B-M1. Also, when `stopped_before_limit && res_chv.status === :hit`, assign the event to the group with the largest `yg / rq`, without the `-1e-6·rq` test.

---

### B-M3 (Medium): Hessians at `H = 0` lose their cross terms

- **Location:** `src/laplace.jl:503-518` (`_scale_partials_safe`) and the eight call sites below
- **Origin:** `55ce46f` regression. Lines 711 and 738 are new code with the same loss.

**Trigger**
```julia
ForwardDiff.hessian(p -> effective_hazard(MultiHitThreshold(Weibull(2.0, p[2])), p[1]), [0.0, 2.0])
# HEAD: [0 0; 0 0]      correct: [0 -0.5; -0.5 0]
```

**Trace**
1. The exact hazard is `h = 2H/θ²`, so ∂²h/∂H∂θ = −4/θ³ = −0.5 at θ = 2.
2. Line 1046 calls `_scale_partials_safe(0.0, HT, 2.0 * inv(_primal_f64(θ))^2)`. The slope is the plain `Float64` 0.5.
3. Line 507 returns `0 + (HT - 0) * 0.5`, which carries no θ partial. The cross term is therefore 0.
4. Before the commit, the code was `2 * (HT / θT) / θT`, which kept it.

| Line | Function and shape | Lost ∂²/∂H∂θ |
|---|---|---|
| 535, 565 | `survival_laplace`, α = 1 | 1/θ² |
| 711 | `survival_laplace_deriv`, Gamma α = 2 | 2/θ³ |
| 738 | `survival_laplace_deriv`, Weibull α = 2 | 4/θ³ |
| 1046 | `effective_hazard`, Weibull α = 2 | −4/θ³ |
| 1070 | `effective_hazard`, Gamma α = 2 | −2/θ³ |
| 1541 | `remaining_susceptibility_var`, Weibull α = 3 | 18/θ⁴ |
| 1571 | `remaining_susceptibility_var`, Gamma α = 3 | 3/θ⁴ |

First-order gradients are correct.

**Fix:** keep θ as a Dual.
- **Lines 535 and 565:** return `exp(-_safe_div_ad(HT, θ))`, as lines 709 and 736 already do.
- **Other lines:** use nested `_safe_div_ad` calls times the constant, as line 1570 does.

By hand trace, zero partials stay zero at θ = 1e-320, so the R30-H6 protection still holds.

---

### B-L1 (Low): three `AgeDensity(f)` sites still use the stale cache

- **Location:** `src/solvers/hybrid.jl:760-762`, `src/solvers/discrete.jl:389-391`, `src/solvers/individual.jl:2666-2669`
- **Origin:** missed siblings of R30-L4, which fixed only `distributions.jl:4396-4400`

**Trigger**
```julia
a1, a2 = let θ = Ref(1.0)
    ic = AgeDensity(a -> exp(-a / θ[]); max_age = 50.0)
    draw() = Sellke._sample_inactive_initial_age(SellkeNoise(1, 1), ic, :I, 1, UInt64(7))
    x = draw(); θ[] = 20.0; (x, draw())
end
a1 == a2     # true at HEAD; the second age should come from θ = 20
```

**Trace**
1. The key is `(:age_fn, ic.source, 50.0, 1.0, Base.get_world_counter())`. Changing `θ[]` alters neither the closure's identity nor the world age.
2. `_get_cached_age_table` (`distributions.jl:3908-3920`) therefore returns the θ = 1 table.
3. Founder ages average about 1.0 instead of 15.5.

**Engine paths affected**
- `SellkeHybrid` and `SellkeDiscrete`: founders with no active exit.
- `SellkeDiscrete(hazard_mode = :probability)`: Markov exits.
- `SellkeIndividual(save_events = true)`: censored sojourns.

**Fix:** set `cache_key = nothing` at all three sites.

---

### B-L2 (Low): hybrid clock steps back one ULP after a carried exit

- **Location:** `src/solvers/hybrid.jl:4571` and `:4679`, committed at `:3711`
- **Origin:** pre-existing

**Trigger**
```julia
rn = @sellke_network begin
    β, S + I --> 2I
    ~ Dirac(T_I), I --> R
end
ivs = [ScheduledIntervention(0.8, Pair[]; state_pulses = [StatePulse(:add, nothing, :I, 1, false)]),
       ScheduledIntervention(3.1, [:T_I => 1.0]; carry_autonomous = true,
                             state_pulses = [StatePulse(:add, nothing, :S, 1, false)])]
prob = SellkeProblem(rn, [:S => 0, :I => 0, :R => 1], (0.0, 10.0),
                     [:β => 0.0, :T_I => 5.0]; interventions = ivs)
solve(prob, SellkeHybrid()).t    # [0.0, 0.8, 3.1, 3.0999999999999996, 10.0]
```

**Trace**
1. The I agent enters at 0.8. At `t_iv = 3.1`, lines 4392–4393 give `t_birth = 0.8` and `a = 3.1 - 0.8 = 2.3`.
2. The new dwell of 1.0 has already expired, so `carry_conditional_residual` returns `max(a, 1.0) = a` (`distributions.jl:2809`).
3. Line 4571 computes `t_new = 0.8 + 2.3 = 3.0999999999999996`, which is below 3.1.
4. The S pulse records 3.1 (5496). The main loop then sets `st.t = 3.0999999999999996` (3711) and records the exit there (4120).
5. `sol.t` is unsorted, and the exit precedes the intervention that caused it. `SellkeIndividual` clamps with `max(t, t_auto)` (`individual.jl:1847`).

**Fix:** use `max(t_iv, t_birth + best_τ)` at both sites.

---

### B-L3 (Low): new underflow branch uses `exp(-P)` instead of `1 - P`

- **Location:** `src/laplace.jl:554`, `src/diagnostics.jl:1429`
- **Origin:** introduced by `55ce46f` (R30-H7 fix)

**Trigger**
```julia
ForwardDiff.derivative(H -> survival_laplace(MultiHitThreshold(Gamma(0.001, 1e30)), H), 1e-300)
```

**Trace**
1. `z = 1e-330` underflows to 0, so the new branch runs with `log_P = -0.75928` and `P = 0.46800`.
2. The true survival is `1 - P = 0.53200`, which is also what the `Float64` path returns. Line 554 returns `exp(-P) = 0.62625`.
3. The derivative is too small by the factor `exp(-P) = 0.626`.
4. Line 1429 likewise returns `-P = -0.468`, where log S is `log1p(-P) = -0.631`.

This matters only for α below about 0.02 with underflowed `z`. The R30 test uses α = 0.5, where P ≈ 1e-165 hides the error.

**Fix:** return `one(T) - exp(log_P)` at line 554 and `log1p(-exp(log_P))` at line 1429.

---

### B-L4 (Low): `log` of a tiny Dual still gives NaN

- **Location:** `src/diagnostics.jl:955, 1224, 1226, 1262, 1403, 1450`; `src/distributions.jl:1137-1151`
- **Origin:** incomplete R30-H8

**(a) First order: Weibull and LogNormal arms were not converted**
```julia
ForwardDiff.gradient(p -> Sellke._logpdf_ad(Weibull(p[1], p[2]), 1e-310), [1.5, 1.0])
# HEAD: [NaN, NaN]      correct: ≈ [-713.13, -1.5]
```
1. Line 1224 evaluates `log(T(x))` with `x = Dual(1e-310, 0, 0)`.
2. ForwardDiff multiplies `inv(1e-310) = Inf` by the zero partials, giving NaN.
3. The Gamma arm uses `_safe_log_ad` and is finite. The trajectory log-likelihood uses these helpers.

**(b) Second order: the `_safe_log_ad` window is too narrow**
```julia
ForwardDiff.hessian(p -> survival_laplace(MultiHitThreshold(Gamma(p[1], p[2])), 1e-200), [1.5, 1.0])
# HEAD: NaN entries     correct: every entry below 1e-294 in size
```
1. Line 1139 rescales only for `x < 16 * floatmin ≈ 3.56e-307`, so 1e-200 goes to plain `log`.
2. For nested Duals, the inner `inv` has partial `-abs2(1e200) * 0 = -Inf * 0 = NaN`.
3. This affects 3.56e-307 ≤ x < 7.46e-155. It is reached through `diagnostics.jl:652`, and through `_log_ratio_near` for Weibull.

**Fix:** widen the `_safe_log_ad` condition to `0.0 < xp < 1e-150`, matching `_safe_div_ad`. Use `_log_ratio_near` and `_safe_log_ad` in the Weibull and LogNormal arms.

---

### B-L5 (Low): `Truncated` support bounds ignore where the mass is

- **Location:** `src/classify.jl:1343-1344` and `:1384-1385`, used at `:1403-1425`
- **Origin:** incomplete fix of R30-M11, whose description names `Truncated`

**Trigger**
```julia
base = @reaction_network begin
    β, S + I --> 2I
    1.0, I --> I2
    1.0, I --> R
    1.0, I2 --> I
end
gap = truncated(MixtureModel([Uniform(0.0, 1.0), Uniform(5.0, 6.0)]); lower = 2.0)  # mass only on [5, 6]
rn = with_sellke(base; exits = [(:I => :I2) => Dirac(3.0), (:I => :R) => gap, (:I2 => :I) => Dirac(1.0)])
prob = SellkeProblem(rn, [:S => 5, :I => 1, :I2 => 0, :R => 0], (0.0, 5.0), [:β => 0.1])
prob.report.level1     # not nothing at HEAD; must be nothing
```

**Trace**
1. Line 1344 gives `max(0.0, 2.0) = 2.0`, but the smallest possible dwell is 5.
2. In `_competing_clock_can_win`, `2.0 < 3.0` holds, so the I to R exit is treated as able to win and its edge is added (1501–1504).
3. In fact `Dirac(3.0)` always wins, so {I, I2} is a closed infectious cycle. L1.7 should reject it but passes.
4. `final_size` then loops for 10,000,000 hops and errors (`final_size.jl:367`).

**Fix:** for `Truncated`, recurse into mixture components and atoms, and keep only those with positive mass inside `[lower, upper]`. Round lattice bounds to the nearest atom with positive mass.

---

### Checked and not counted

- **`rtc.jl:532`** calls `resolve_u0` without `_SYMBOLICS_LOCK`. The Catalyst and ModelingToolkitBase code it reaches is read-only here, so I could not show a race.
- **`dsl.jl:1417-1423`** gives every `@branch` arm a placeholder rate of 1.0 when all arms have zero mean dwell. The exact engines use the branch weights, and the converters reject the case, so no supported path returns a wrong result.
