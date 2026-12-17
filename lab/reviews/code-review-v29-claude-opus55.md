# Round 29 audit: Slice A and shared diff `f90db93`

**Result: 7 confirmed bugs (1 High, 6 Low). There are no Critical, Medium or Doc findings.**

- **Slice A:** `src/waning.jl` has three bugs. The other 15 files are CLEAN.
- **Shared diff:** four of the 27 Round 28 fixes (H3, M9, M12, L2) are defective or incomplete. I found no defect in the other 23.
- **Fix A-H1 first.** It can make `simulate_waning` run effectively forever, and Round 28 added a second way to reach it.

**Nothing was executed.** I could not run Julia here, so every trace is worked out by hand from the source at `f90db93` and the package versions in `Manifest.toml`. Run the counterexamples before fixing, with a timeout for A-H1. I changed no files. One line of another reviewer's slice B report surfaced in a search, and I did not use it.

| ID | Severity | Location | Bug | Origin |
|---|---|---|---|---|
| A-H1 | High | `src/waning.jl:243-251`, `552-556` | Recursion doubles at every level when the integral underflows | Older code; R28-H3 added a second route |
| A-L1 | Low | `src/solvers/discrete.jl:3567-3583` | `MultiLayer` run crashes at zero hazard | Sibling missed by R28-L2 |
| A-L2 | Low | `src/laplace.jl:1452-1459` | NaN instead of `+Inf` | R28-M9(c) regression |
| A-L3 | Low | `src/laplace.jl:496` | NaN derivative instead of 0 | R28-M9(a) regression |
| A-L4 | Low | `src/observations.jl:593-598` | NaN derivative with respect to `background` | R28-M12 incomplete |
| A-L5 | Low | `src/waning.jl:974-983` | Window search oscillates; equilibrium 11.7% off | Older code |
| A-L6 | Low | `src/waning.jl:288` | Absolute tolerance gives a false "not endemic" | Older code, missed by R28-H3 |

Below, one "unit" means `nextfloat(0.0)` = 4.94e-324, the smallest positive Float64.

## Findings

### A-H1 (High): `_waning_adapt_gl4` recurses exponentially when the integral underflows

**Location:** `src/waning.jl:243-251`, with a new route in at `src/waning.jl:552-556`.

```julia
has_onset_kink = ((fa == 0.0) != (fb == 0.0)) ||
                 (i2 == 0.0 && (fa > 0.0 || fb > 0.0 || fm > 0.0)) ||   # line 244
                 (i1 == 0.0 && i2 > 0.0)
max_d = has_onset_kink ? 40 : 14
if depth >= max_d || (!has_onset_kink && abs(i2 - i1) <= tol) ||
   (b - a) <= 16.0 * eps(max(abs(a), abs(b), floatmin(Float64)))
    return i2
end
return _rec(a, mid, il, fa, fm, depth + 1) + _rec(mid, b, ir, fm, fb, depth + 1)
```

**Cause:** when the integrand is only a few units, every panel integral rounds to 0.0. Line 244 then reports a kink in every sub-panel, so both halves recurse to depth 40.

**Trigger (a), any seed:**

```julia
simulate_waning(0, 1, 2.0, Dirac(30.0), HillWaning(180.0, 100.0), (0.0, 30.0); R0_init = 1)
```

1. The first step integrates σ over [0, 0.25] in 8 panels. On the 4th, [0.09375, 0.125], σ goes from 0 to 1.5e-316.
2. Bisection reaches [0.10546875, 0.109375] at depth 3, where σ rises from 1 to 47 units and is never zero.
3. That panel's integral is at most 47 × 2⁻⁸ ≈ 0.18 units, which rounds to 0.0. Line 244 is true there and in every sub-panel.
4. The full binary tree has about 2^38 nodes with 9 evaluations each, so one `hazard_inc` call needs about 2.5e12 evaluations. The leaf width (2.8e-14) stays above the width guard (2.2e-16).

- **More natural input:** `CallableWaning(a -> cdf(LogNormal(log(180.0), 0.3), a))` needs about 4e10 cdf calls. Panel [1.770e-3, 1.831e-3] has σ of 4 to 296 units and integral 0.
- **Other callers:** `waning_flln` (line 1085) and `waning_endemic_equilibrium` (lines 975, 993, 995) use the same integrator and are affected.

**Trigger (b), a Round 28 regression, any seed:**

```julia
simulate_waning(0, 1, 1.0, Dirac(60.0), DelayedExponentialWaning(30.0, 10.0), (0.0, 60.0);
                R0_init = 1, infectivity = a -> exp(-a^2/2))
```

1. On step [38.5, 38.75] the integrand is 14 units at the left end and 0 at the right.
2. QuadGK's estimate and error both round to 0, so `val_q == 0.0`.
3. `g_inf(t_a) > 0`, so the new check at line 552 fails and line 556 calls `_waning_adapt_gl4`.
4. On the first panel, [38.5, 38.53125], the integrand falls from 14 to 4 units and the integral is 0. The tree has 2^38 leaves, about 5e12 evaluations.

**Expected:** no reinfection (its probability is about 1e-198) and a normal finish at t = 60. Before Round 28 the code returned QuadGK's 0.0 and finished.

**Fix:** in `_rec`, return 0.0 when `i2 == 0.0 && max(fa, fb, fm) * (b - a) < floatmin(Float64)`. This covers both triggers.

### A-L1 (Low): discrete `MultiLayer` infects at zero hazard, then crashes

**Location:** `src/solvers/discrete.jl:3567-3583`, with `3178-3179` and `3762-3763`.

```julia
(q_top < Inf && q_top <= A_glob) || break                  # 3570
...
if _net_disc_reached(i_top, false)                         # 3576
    ...
    push!(newly_infected, i_top)                           # 3579

return (has_glob ? A_glob : 0.0) + A[i] >= Q[i]            # 3179
```

**Cause:** line 3524 checks `λ_glob_v_cur > 0.0` only before updating `A_glob`. The loop itself always runs, so a host with threshold `Q = 0` is infected when there is no hazard. R28-L2 guarded this in `Households` (lines 4751 and 4817), and `src/solvers/network.jl` guards it at 556, 786, 1290 and 1519.

**Input** (the R28-L1 test model with two hosts):

```julia
ml = MultiLayer(2, [(groups = [[1, 2]], β = 0.0)]; β_global = 0.5)
rn = @reaction_network begin
    β, S + I --> 2I
    γ, I --> R
    δ, R --> S
end
sys = with_sellke(rn; species = [:S => SpeciesSellkeSpec(susceptibility = Dirac(Inf))],
                  exits = [(:I => :R) => Dirac(1.0), (:R => :S) => Dirac(1.0)])
prob = SellkeProblem(sys, [:S => 0, :I => 1, :R => 1], (0.0, 5.0), [:β => 1.0, :γ => 1.0, :δ => 1.0])
solve(prob, SellkeDiscrete(; dt = 0.5, contact = ml, initial_infected = [1, 2]); seed = 1)
```

**Trace:**
1. Two steps add 0.125 each, so `A_glob = 0.25` at t = 1.
2. At t = 1, host 1 recovers and the hazard becomes 0. Host 2 returns to S with `Q = 0`, `A = -0.25` and heap key 0.25.
3. On step [1.0, 1.5], `0.25 <= 0.25` and `0.25 - 0.25 >= 0.0` both hold, so host 2 is marked infected.

**Observed:** `ArgumentError: Internal error: failed to attribute an active infectious donor for node 2 at t=1.5.`

**Expected:** no infection, and both hosts end in S. Starting from `[:S => 2, :I => 0, :R => 0]` without `initial_infected` crashes on the first step.

**Fix:** infect only if `λ_glob_v_cur > 0.0 || λ_in_v[i_top] > 0.0 || inf_edge_cnt[i_top] > 0`. Otherwise set the key to `nextfloat(A_glob)`. The overflow loop at 3584-3597 deserves the same guard, though I have no failing input for it.

### A-L2 (Low): `remaining_susceptibility_var` returns NaN for Gamma shape below 1

**Location:** `src/laplace.jl:1452-1459`.

```julia
term_lin = -(αT - one(T)) * exp(log_h - log(HT))
term_sq = -exp(convert(T, 2.0) * log_h)
term_th = exp(log_h - log(θT))
return convert(T, term_lin + term_sq + term_th)
```

**Input:** `remaining_susceptibility_var(MultiHitThreshold(Gamma(0.01, 1e30)), 1e-300)`

**Trace:** H/θ = 1e-330 underflows to 0, which selects this branch, and `log_h` = 678.58. Then `term_lin = 0.99 * exp(1369.4) = +Inf` and `term_sq = -exp(1357.2) = -Inf`, so the sum is NaN.

**Expected:** `+Inf`, because the true value is about 5e594. The pre-Round 28 code returned `+Inf`, as does this function's own H = 0 branch (line 1409).

**Fix:** `exp(log_h - log(HT)) * ((one(T) - αT) - exp(log_h + log(HT)) + HT / θT)`.

### A-L3 (Low): Dual Weibull `survival_laplace` returns a NaN derivative

**Location:** `src/laplace.jl:496`.

```julia
return convert(T, exp(-exp(α * _log_ratio_near(convert(T, Hf), θ))))
```

**Input:** `survival_laplace(MultiHitThreshold(Weibull(2.0, 1.0)), ForwardDiff.Dual(1e200, 1.0))`

**Trace:** the inner exponent is 921.0 with derivative 2e-200. The inner `exp` gives value `Inf` and derivative `Inf`. The outer `exp(-Inf)` gives value 0 and derivative `0 * -Inf = NaN`.

**Expected:** derivative 0. The pre-Round 28 path through `Distributions.ccdf` had a finite inner derivative (2e200) and returned `-0.0`.

**Fix:** return `zero(T)` once the primal of the inner `exp` exceeds 746, where the survival is already exactly 0.

### A-L4 (Low): negative-binomial reporting still gives a NaN derivative for `background`

**Location:** `src/observations.jl:593-598`, fed by `897-898`.

```julia
log_prod + bg_T / max(_primal_val(prod_k), nextfloat(0.0))                                                       # 898
phi_neg_l1p = diff_lp < -36.0 ? (lμp < -750.0 ? zero(T) : -exp(lμ)) : (ϕf * neg_l1p)                            # 594
lμ_minus_sum = diff_lp >= 0 ? -log1p(exp(-diff_l)) : (diff_lp < -750.0 ? diff_l : (diff_l - log1p(exp(diff_l))))  # 598
```

**Input:**

```julia
Sellke._loglik_from_base(NegativeBinomialReporting(1e-155, 5.0; background = ForwardDiff.Dual(0.0, 1.0)), [1e-158], [2])
```

**Trace:** ρ·sig = 1e-313, so the derivative of `bg_T / prod` is `1/1e-313 = Inf`. `log_μ` = −720.7 and `diff_l` = −722.3 are both above the −750 cutoffs, so the Round 28 guards do not apply. Line 598 then has derivative `Inf - Inf = NaN`.

**Expected:** `+Inf`, since the true value 2e313 overflows. Round 28's own test requires a positive, non-NaN derivative at ρ·sig = 1e-400.

**Range:** ρ·sig from about 2e-326 to 5.6e-309. The Round 28 tests use 1e-305 and 1e-400, one on each side. `PoissonReporting` is correct.

**Fix:** for y > 0, use −36 instead of −750 as the cutoff at lines 593, 594 and 598. The dropped terms are below 2.4e-16.

### A-L5 (Low): `waning_endemic_equilibrium` window search oscillates and returns a wrong equilibrium

**Location:** `src/waning.jl:974-983`, with the tail at `1001-1004`.

```julia
for _ in 1:80
    val_int = λ * _waning_interval_integral(waning_curve, a_start, a_start + win)
    if val_int < 35.0 && win < win_cap
        win *= 2.0
    elseif val_int > 120.0 && win > 1e-15 * max(s_ref, μ_τ)
        win *= 0.5
```

**Input:** `waning_endemic_equilibrium(200.0, Exponential(1.0), CallableWaning(a -> a < 9.0 ? 0.0 : 1.0))`

**Trace at λ = 20:**
1. The window grows 2, 4, 8, 16. At 8 the integral is 0, so it doubles. At 16 it is 140, so it halves.
2. After 80 iterations the window stops at 8, before susceptibility starts at age 9. `σ_tail` is 0, so no tail is added.
3. The mean wait comes out as 8 instead of 9.05. The same happens for every λ between 17.78 and 22.22.
4. The root function therefore stays positive up to λ = 22.22, then jumps to about −2.3. Brent converges to that jump.

**Observed:** λ* ≈ 22.22 and I* ≈ 0.111. **Exact:** λ* = 19.9 and I* = 0.0995, an error of 11.7%.

**Scope:** needs a long fully protected period and R0 of roughly 160 or more.

**Fix:** keep the last too-small and too-large windows and bisect between them.

### A-L6 (Low): absolute tolerance in `_waning_asymptotic_sus` gives a false "not endemic"

**Location:** `src/waning.jl:288`.

```julia
if k >= 3 && isfinite(v_prev) && abs(vk - v_prev) <= 1e-12 * max(1.0, abs(vk))
```

**Input:** `waning_endemic_equilibrium(1.3e13, Exponential(1.0), CallableWaning(a -> 1e-13 * (1 - exp(-a/1e6))))`

**Trace:** probes at ages 1e3, 1e4, 1e5 and 1e6 give 1.0e-16, 9.95e-16, 9.52e-15 and 6.32e-14. The last difference, 5.4e-14, is under the fixed 1e-12 floor, so the search stops at 6.32e-14 instead of 1e-13.

**Observed:** `R0_reinf` ≈ 0.82 and `endemic = false`. **Expected:** 1.3 and endemic, which is what the rescaled model returns (β = 1.3, σ = 1 − exp(−a/1e6)).

**Fix:** use `1e-12 * max(abs(vk), abs(v_prev))`.

## Round 28 Fix Verification

| Round 28 fix | Verdict |
|---|---|
| H3 | Defective: new route into exponential recursion (A-H1) |
| M9 | Part (b) correct; parts (a) and (c) regress (A-L3, A-L2) |
| M12 | Incomplete for the negative binomial (A-L4); Poisson part correct |
| L2 | Correct for `Households`; missed the network/`MultiLayer` sibling (A-L1) |
| C1, H1, H2, H4–H8, M1–M8, M10, M11, M13, M14, L1, L3, L4 | No defect found |

## File-by-File Verdict Table

| File | Verdict |
|---|---|
| `ext/SellkeGraphsExt.jl` | CLEAN |
| `ext/SellkeJumpProcessesExt.jl` | CLEAN |
| `ext/SellkeOrdinaryDiffEqExt.jl` | CLEAN |
| `ext/SellkePDMPExt.jl` | CLEAN |
| `ext/SellkePhylodynamicsExt.jl` | CLEAN |
| `ext/SellkeQuadGKExt.jl` | CLEAN |
| `ext/SellkeReproductiveNumbersExt.jl` | CLEAN |
| `src/Sellke.jl` | CLEAN |
| `src/convert.jl` | CLEAN |
| `src/deterministic.jl` | CLEAN |
| `src/discrete_methods.jl` | CLEAN |
| `src/lowrank_epn.jl` | CLEAN |
| `src/plotting.jl` | CLEAN |
| `src/tree.jl` | CLEAN |
| `src/volterra_limits.jl` | CLEAN |
| `src/waning.jl` | 1 High, 2 Low: A-H1, A-L5, A-L6 |
| Shared diff `f90db93` | 1 High, 4 Low: A-H1 trigger (b), A-L1, A-L2, A-L3, A-L4 |

## Non-Bug Performance / Hygiene Notes

- **Narrow infectivity pulses (`src/waning.jl:552`):** the zero check samples only the two ends and the midpoint. With `infectivity = a -> (0.10 <= a <= 0.11) ? 1e3 : 0.0` and the default step, QuadGK's nodes at 0.0990 and 0.125 straddle the pulse, so the hazard comes out as 0. Behaviour before Round 28 was the same; a smaller `dt_max` resolves it.
- **Onset detection (`src/waning.jl:243-245`):** it relies on exact zeros, so a curve with a 1e-9 baseline and a narrow late ramp can be treated as smooth.
- **Cancellation threshold (`src/lowrank_epn.jl:291-300`):** hazards are recomputed only below about 1e-12 of their peak, so a relative error of about 1e-4 can remain just above that.
- **Probe state (`src/rare_events.jl:639-642`):** `_extract_single_sir_params` still probes at S = I = 1 when the dynamic population is below 2. This is harmless, because one host cannot transmit.
- **Plot recipe (`src/plotting.jl:17`):** `for s in species` means a bare `species = :I` throws a `MethodError`; only collections work.
- **Gaps in `test/test_review_v28_regressions.jl`:**
  - H3 has no subnormal integrand.
  - M9(a) tests only H equal to the scale.
  - M9(c) tests only shape 1.5.
  - M12 skips the range between 1e-400 and 1e-305.
  - L1 always has an infective present, so it never reaches zero hazard.
