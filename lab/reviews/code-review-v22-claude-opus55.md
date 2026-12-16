# Round 22 audit: Round 21 diff + Slice B (`HEAD = ecac7af`)

## 1. Executive summary

| Critical | High | Medium | Low | Doc | Total |
|---|---|---|---|---|---|
| 0 | 0 | 2 | 9 | 0 | **11** |

**Verdict: Round 21 introduced four regressions, none Critical or High.**
- **Regressions:** one Medium (C22-M1) and three Low (C22-L3, L4, L9).
- **Incomplete Round 21 fixes:** C22-L1, L2, L7 and L8.
- **Older, unrelated bugs:** C22-M2, L5 and L6.

**This was a static audit.** The session's permission mode blocked Julia, so I ran no reproducers and no tests. Expected outputs come from reading the code (including pinned dependency source) and hand arithmetic, so run each reproducer before fixing.

Eleven of the 15 Slice B files are clean. C22-L7, L8 and L9 only matter at extreme scales. I changed nothing in the repo.

## 2. Findings

| ID | Location | Defect | Origin |
|---|---|---|---|
| C22-M1 | `src/convert.jl:L2434-L2446` | Initial state saved twice under `FunctionMap()` with a user callback | R21 regression |
| C22-M2 | `src/solvers/hybrid.jl` (4 inverters) | `[threshold = …]` agents infected at zero hazard | Older |
| C22-L1 | `src/solvers/discrete.jl:L1607-L1620`, `L3159-L3172`, `L4073-L4086` | False `MaxIters` in the partial final step | Incomplete R21 fix |
| C22-L2 | `src/solvers/discrete.jl:L1051-L1054`, `L2855-L2858`, `L3902-L3905` | Eager `MaxIters` in zero-duration drains | Incomplete R21 fix |
| C22-L3 | `src/convert.jl:L2087-L2101`, `L2440-L2446` | Stale `last_t` gives an oversized first step | R21 regression |
| C22-L4 | `src/deterministic.jl:L400-L428` | `qmc_ensemble` returns mean `NaN` with `se = 0.0` | R21 regression |
| C22-L5 | `src/dsl.jl:L1132-L1149` | `@species S(t) = 99, [susceptibility = …]` fails to expand | Older |
| C22-L6 | `src/solvers/rtc.jl:L196`, `L245-L251`, `L294-L303` | "Negative residual" error on valid large budgets | Older |
| C22-L7 | `src/solvers/discrete.jl:L618-L655` | Donor-reaction pick biased when weights overflow | Incomplete R21 fix |
| C22-L8 | `src/discrete_methods.jl:L83-L92` | Subnormal `exp(-h)` loses precision | Incomplete R21 fix |
| C22-L9 | `src/solvers/discrete.jl:L34-L40` | Final step time becomes `NaN` | R21 regression |

### Medium

**C22-M1: initial state saved twice**
- **Mechanism:**
  - Round 21 added `init_cb`, whose custom `initialize` never clears the integrator's discontinuity flag.
  - `initialize_callbacks!` (OrdinaryDiffEqCore 4.20.0, `src/solve.jl:L1477-L1509`) sets that flag to `true` first. If it is still set and any callback has `save_positions[2] == true` (the default), it force-saves `t0` again.
  - SciMLBase's default `initialize` clears the flag, so this didn't happen before Round 21.
- **Reproducer:**
```julia
user_cb = DiscreteCallback((u, t, i) -> false, i -> nothing)
sol = solve(DiscreteProblem(prob; dt = 1.0), FunctionMap(); callback = user_cb)
sol.t    # [0.0, 0.0, 1.0, …]; expected [0.0, 1.0, …]
```
- **Impact:** `sol.u` is duplicated too, so every index shifts by one. Passing the callback to `DiscreteProblem` does the same. `SellkeChainBinomial()` is unaffected.
- **Why tests miss it:** `FunctionMap()` is documented (docstring L2347-L2348, `vignettes/15_problem_converters.qmd:280`), but no test uses it.
- **Fix:** in `initialize`, set `integrator.p.last_t[] = Float64(t)`, then call `SciMLBase.u_modified!(integrator, false)` as L1924 already does. The current name is `derivative_discontinuity!`.

**C22-M2: infections at zero hazard in `SellkeHybrid`**
- **CHV (worst case):** at a segment end, L2163-L2184 accepts any threshold within `tol_g = 1.01e-7` of the accrued pressure, even if that pressure is zero.
- **Other inverters:** a remaining threshold of exactly 0 counts as an immediate crossing without checking the hazard.
  - Calendar time: L1959-L1963, L1613-L1633, with the hit at L430-L432.
  - Analytic: L2744-L2766.
  - Quadrature: L2817-L2857.
- **Reproducer (CHV):** `β/N, S + I --> 2I, [threshold = Gamma(0.1, 1.0)]` with S=10, I=0, tspan `(0.0, 10.0)`, `SellkeHybrid(CHVInversion())`. P(Q ≤ 1.01e-7) ≈ 0.21 per susceptible, so about 90% of seeds show an infection at t=10. Expected: none.
- **Reproducer (calendar time):** the same model with `[threshold = Geometric(0.3)]` and `SellkeHybrid()` infects about 30% of susceptibles at t0.
- **Why it is a bug:**
  - `SellkeIndividual` (L1483) and `SellkeDiscrete` (L1337, L1458) require positive pressure, so engines disagree on the same noise.
  - `Sellke_Catalyst_Implementation_Specification.md:62` says zero pressure "cannot cross a new threshold until a positive source of hazard appears".
- **Fix:**
  - Treat a zero remainder as crossed only if the group's hazard at `t` is positive. Otherwise wait for positive accrued pressure.
  - In CHV, also require `y_end[1 + n_xc + gk] > 0.0`, except for a zero remainder with positive hazard.
  - Don't floor every remainder at `floatmin`; that would break exact ties for `[threshold = Dirac(tau)]` cohorts.

### Low

**C22-L1: false `MaxIters` in the partial final step**
- **Mechanism:** the `n_events >= maxevents` check runs before the code that defers events beyond `t_end`. This breaks Round 21's rule that `MaxIters` requires another event to actually fire by `t_end`.
- **Reproducer:** `β/N, S + I --> 2I`; `~ Dirac(1.0), I --> R`; `~ Dirac(3.0), J --> R`, with S=0, I=1, J=1, tspan `(0.0, 2.5)`, `SellkeDiscrete(dt = 1.0)`, `maxevents = 1`.
- **Result:** `MaxIters` with `t = [0,1,2]`; expected `Success` with `t = [0,1,2,2.5]`. Remaining `saveat` points are also lost.
- **Fix:** pop and defer first, then check `maxevents`, at all three sites.

**C22-L2: eager `MaxIters` in zero-duration drains**
- **Mechanism:** all three drains abort right after the `maxevents`-th event, although the loop-top checks already cover this.
- **Reproducer:** `~ Dirac(0.0), I --> R` with S=0, I=1, tspan `(0.0, 3.0)`, `dt = 1.0`, `maxevents = 1`.
- **Result:** `MaxIters` with `t = [0.0]`; expected `Success` with `t = [0,1,2,3]`.
- **Fix:** delete the three blocks. `src/waning.jl:L498-L501` has a similar eager check.

**C22-L3: stale `last_t`**
- **Mechanism:** the step now trusts any finite earlier `last_t`, so it depends on `init_cb` resetting it. `callback = nothing`, or `remake(dprob; callback = my_cb)`, drops `init_cb`.
- **Reproducer** (original tspan `(0.0, 10.0)`):
```julia
dp = DiscreteProblem(prob; dt = 1.0, callback = nothing)
solve(dp, FunctionMap())
solve(remake(dp; tspan = (20.0, 30.0)), FunctionMap())   # first step uses dt = 11
```
- **Fix:** strip a `nothing` callback before splatting, as L1934 does, and reset through `integrator.p`. `remake` with a new callback would still drop `init_cb`, so document that or detect it. Don't restore the old upper bound on the step; Round 21 removed it as a bug (R21-M2).

**C22-L4: `qmc_ensemble` reports zero error on a `NaN` mean**
- **Mechanism:** in the new running mean, an `Inf` followed by any other value becomes `NaN`. `NaN > 0.0` is false, so `se` and `mc_se` become 0.0 and `vrf` becomes 1.0.
- **Reproducer:** a first-passage-time summary that returns `Inf` when the level is never reached. The old code gave mean `Inf`, `se = NaN`.
- **Fix:** use plain sums when any value is non-finite, and propagate `NaN` into `se`.

**C22-L5: `@species` default plus metadata**
- **Mechanism:** Julia wraps the right-hand side of `S(t) = …` in a `:block`, which neither branch handles. The item goes unchanged to Catalyst, which rejects `susceptibility`. `infectivity` and `sellke_species` fail the same way.
- **Reproducer:** `@species S(t) = 99, [susceptibility = Gamma(2.0, 0.5)]`. The `@parameters` equivalent works (L1055-L1060). The failure is loud, but L1658 promises a "Strict superset" of Catalyst.
- **Fix:** unwrap the single-expression `:block`, then handle `:tuple` + `:vect` as `@parameters` does.

**C22-L6: absolute residual tolerance in RTC**
- **Mechanism:** `const_tol = 1e-12` is smaller than one rounding step for budgets of about 8192 or more. Only injected tapes reach that size.
- **Reproducer:** `k, 0 --> X`, `k = 7.0`, `InjectedRTCTape([[28674.0, 1e9]])`, tspan `(0.0, 5000.0)`. The residual is −2⁻³⁸ ≈ −3.64e-12, which throws.
- **Fix:** set the firing channel's residual to 0 directly, and use a relative tolerance for the others.

**C22-L7: donor pick overflow (extreme scale)**
- **Mechanism:** `tot_w += hv` can reach `Inf`. Round 21 rescaled the same pick in `individual.jl` (L1688-L1714), but not here.
- **Reproducer:** two same-stoichiometry infection reactions with hazards near 1e308, `SellkeDiscrete(dt = 1e-308)`, `save_transmission_tree = true`. It always picks the second reaction instead of 50/50.
- **Fix:** divide by the largest weight first.

**C22-L8: subnormal exponential (extreme scale)**
- **Mechanism:** `if eh > 0.0` accepts subnormal `exp(-h)` for h between about 708.4 and 745.1.
- **Reproducer:** `_dm_safe_exp_prod(1.0, 1e300, 744.9)` gives about 4.94e-24; the true value is 3.12e-24.
- **Fix:** test `eh >= floatmin(Float64)`.

**C22-L9: `NaN` step time (extreme scale)**
- **Mechanism:** when `step_idx * dt` overflows, Base's range indexing returns `NaN` (`twiceprecision.jl:L480-L486`), and `min(t_end, NaN)` is `NaN`. The old expression gave `Inf`, so `min` returned `t_end`.
- **Reproducer:** `SellkeDiscrete(dt = 1e308)` on tspan `(0.0, 1.5e308)`. The final time is `NaN`, no error is raised, and exits due in that step don't fire.
- **Fix:** `return isfinite(t_cand) ? min(t_end, t_cand) : t_end`.

## 3. Per-file coverage ledger

| File | Result |
|---|---|
| `src/adapter.jl` | CLEAN (0 correctness bugs) |
| `src/classify.jl` | CLEAN (0 correctness bugs) |
| `src/contact.jl` | CLEAN (0 correctness bugs) |
| `src/dsl.jl` | C22-L5 |
| `src/interventions.jl` | CLEAN (0 correctness bugs) |
| `src/metadata.jl` | CLEAN (0 correctness bugs) |
| `src/problem.jl` | CLEAN (0 correctness bugs) |
| `src/stratify.jl` | CLEAN (0 correctness bugs) |
| `src/solvers/discrete.jl` | C22-L1, C22-L2, C22-L7, C22-L9 |
| `src/solvers/final_size.jl` | CLEAN (0 correctness bugs) |
| `src/solvers/hybrid.jl` | C22-M2 |
| `src/solvers/individual.jl` | CLEAN (0 correctness bugs) |
| `src/solvers/network.jl` | CLEAN (0 correctness bugs) |
| `src/solvers/order_stat.jl` | CLEAN (0 correctness bugs) |
| `src/solvers/rtc.jl` | C22-L6 |
| Shared diff (29 files) | C22-M1, C22-L3, C22-L4, C22-L8, C22-L9; incomplete fixes C22-L1, C22-L2, C22-L7 |

**Checked and not filed:**
- **`dsl.jl:L79-L93`:** `_safe_scaled_div` overflows for a subnormal denominator, but its only call site (L1393) passes one between about 1 and the number of branches.
- **`final_size.jl:L1499, L1653`:** only `Skellam` could reach the `k_lo = -Inf` case, and it has no `quantile` method.
- **`problem.jl:L538-L549`:** `sol[1:3]` misbehaves, but only symbolic indexing is documented.
- **`discrete.jl:L4072`:** recomputes the households partial-step flag with the old formula. I found no case where the result changes.

## 4. Non-bug performance notes

- **`discrete.jl:L950, L2717, L3352, L3796, L4253`:** allocates a new `Dict` about twice per step, even when nothing is due.
- **`discrete.jl:L38`:** builds a new range every step when `t_end = Inf`.
- **`adapter.jl:L85`:** allocates `Float64.(u)` on every integer-state propensity call.
- **`final_size.jl:L1361-L1362`:** draws a full sample only to use the mass.
- **`individual.jl:L171-L182`:** allocates a buffer on every hazard evaluation.
- **`hybrid.jl:L771-L817`:** rebuilds the whole event heap on each transfer pulse. `_apply_init_state_pulses!` (L704-L732) is dead code.
- **`waning.jl:L405-L423`:** defines recursive closures inside the per-individual integral.
- **`lowrank_epn.jl`:** single-threshold mode rescans every entry after each tied infection.
