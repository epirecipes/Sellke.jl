# Round 27 audit: Slice C and shared diff `65c597d`

**I found 14 bugs: 3 Medium and 11 Low, with no Critical, High or Doc findings.** Fix C-M1, C-M2 and C-M3 first; C-M2 and C-M3 are regressions from Round 26.

**This was a static audit.** My early attempt to use Julia was denied, so none of the triggers below has been run. The numbers come from reading the code and from hand calculation. I re-checked every cited line against `HEAD`. Most Low findings need extreme parameter scales, but Round 26 accepted bugs of the same kind.

I changed no files and did not open the other reviewers' v27 reports.

## 1. Coverage

| File | Status |
|---|---|
| `src/diagnostics.jl` | CLEAN — 0 bugs found |
| `src/distributions.jl` | C-M1, C-L1, C-L2 |
| `src/experimental.jl` | CLEAN — 0 bugs found |
| `src/gradients.jl` | C-L3 |
| `src/inference_ncp.jl` | CLEAN — 0 bugs found |
| `src/laplace.jl` | C-L4, C-L5, C-L6 |
| `src/noise.jl` | CLEAN — 0 bugs found |
| `src/observations.jl` | CLEAN — 0 bugs found |
| `src/oracles.jl` | C-L7 (plus a minor site of C-M1) |
| `src/rare_events.jl` | CLEAN — 0 bugs found |
| `src/sensitivity.jl` | C-L8 |
| Shared diff `65c597d` (26 files) | C-M2, C-M3, C-L9, C-L10, C-L11 outside Slice C |

## 2. Summary counts

| Severity | Part 1 (Slice C) | Part 2 (shared diff) | Total |
|---|---|---|---|
| Critical | 0 | 0 | 0 |
| High | 0 | 0 | 0 |
| Medium | 1 | 2 | 3 |
| Low | 8 | 3 | 11 |
| Doc | 0 | 0 | 0 |

- **Round 26 regressions:** C-M2, C-M3, C-L5 (underflow case), C-L9 (for the trigger shown).
- **Incomplete Round 26 fixes:** C-M1 (R26-C1/H4/M14), C-L1 (the `_safe_midpoint` sweep), C-L2 (R26-M5), C-L3 (R26-M19), C-L4 (R26-M10/M11), C-L7 (R26-L8), C-L10 (R26-M26), C-L11 (R26-M24).
- **Older bugs:** C-L6, C-L8.

## 3. Detailed findings

### Part 1: Slice C

#### C-M1 (Medium): `LogNormal(μ, 0)` is not treated as a fixed dwell when carried through an intervention
- **Where:** `carry_conditional_residual` at `src/distributions.jl:2670–2697` special-cases only `Dirac`. The snapping helpers at `:610–715` and `:717–765` have no `LogNormal` branch.
- **Traces:** the expected value is what the equivalent `Dirac` gives.

| Call | Observed | Expected |
|---|---|---|
| `carry_conditional_residual(LogNormal(0.0,0.0), LogNormal(-1.0,0.0), 0.7, 1.0)` | 1.0 | 0.7 |
| `carry_conditional_residual(Exponential(10.0), LogNormal(0.0,0.0), 2.0, 7.0)` | 7.0 | 2.0 |
| `carry_conditional_residual(LogNormal(0.0,0.0), Gamma(2.0,1.0), 0.5, 1.0+eps())` | `Inf` (never exits) | ≈1.83 |

- **Cause:**
  - `_dist_has_atoms` (`:1551`) and `_atom_prob_comp` (`:1475`) recognise the atom, but a dwell that has drifted by one ULP is never snapped back to it.
  - `maximum(LogNormal)` is `Inf`, so the "already past the new support" exit never fires.
- **Reachability:** `src/solvers/hybrid.jl:4429` and `:4497` compute `ev.raw_time - t_birth`, so one-ULP drift is routine when `t_birth > 0`. Nothing upstream converts the distribution to `Dirac`.
- **Minor related site:** `_ball_laplace_bigfloat` (`src/oracles.jl:742`, fallback `:807`) has the same gap. `ball_final_size_exact` therefore throws for n > 25 where the equivalent `Dirac` works.
- **Fix:**
  - Rewrite a zero-σ `LogNormal` to `Dirac(exp(μ))` at the top of both functions, as `surrogate_rates_competing` already does at `:1862`.
  - Add the matching branch to the two snap helpers for nested cases.

#### C-L1 (Low): midpoint overflow in `surrogate_rates_competing`
- **Where:** `src/distributions.jl:2123` and `:1598`.
- **Trigger:** `surrogate_rates_competing([Exponential(1e308), Dirac(1.7e308)])`
- **Observed:** probabilities ≈[0.732, 0.268] and `mean_min` ≈0.50e308. **Expected:** ≈[0.817, 0.183] and ≈0.817e308.
- **Cause:** `0.5 * (a + b)` overflows to `Inf` on the last two panels, so they are skipped and the rest is renormalised. At `:1598` the same overflow makes `_adapt_gl_quad` return `NaN`, for example with `[Exponential(1e308), Weibull(2.0, 1e308)]`.
- **Fix:** use `_safe_midpoint` (`:2776`) at both lines.

#### C-L2 (Low): `_safe_ccdf(::Truncated)` loses precision in a deep lower tail
- **Where:** `src/distributions.jl:1116–1118`.
- **Trigger:** `Sellke._safe_ccdf(truncated(Gamma(50.0, 1.0), 0.0, 16.0), 15.9)`
- **Observed:** absolute error up to about 1.3e-5 on a true value of ≈0.195. **Expected:** near full precision, as `_safe_logccdf` gives for the same input.
- **Cause:** the total mass is ≈8.6e-12, just above the 1e-12 cutoff for the log-space path. The code then subtracts two survival values that are within 1e-11 of 1. This mirrors R26-M5.
- **Fix:** when `s_hi >= 0.5`, return `exp(_safe_logccdf(d, t))`.

#### C-L3 (Low): `network_sir_message_passing` still rejects feasible steps with huge rates
- **Where:** `src/gradients.jl:1483–1488`.
- **Trigger:** `network_sir_message_passing([0. 0. 0.; 1e308 0. 0.; 0. 1e308 0.], zeros(3), [1], (0., 1e-309))`
- **Observed:** `ArgumentError: … pass a smaller dt`. **Expected:** a solution with final expected infected ≈0.0998.
- **Cause:** the rates for edge 2→3 sum to `Inf` before they are multiplied by `h`. `max_rate` is `Inf` for every `dt`, so the suggested remedy cannot work.
- **Fix:** sum `_lr_safe_prod2(h, rate)` terms instead of raw rates.

#### C-L4 (Low): new Gamma/Erlang branches drop the derivative at H = 0
- **Where:** `src/laplace.jl:893`, `:479`, `:1341–1342`.
- **Trigger:** `ForwardDiff.derivative(h -> effective_hazard(MultiHitThreshold(Gamma(2.0, 3.0)), h), 0.0)`
- **Observed:** 0.0. **Expected:** 1/θ² = 1/9. `remaining_susceptibility_var` returns −1/θ² at the same point, which contradicts a zero slope. The Weibull α=2 branch at `:873` keeps the term.
- **Other affected slopes (all returned as 0):**
  - `survival_laplace`, α=1: should be −1/θ.
  - `remaining_susceptibility_var`, α=2: should be 2/θ³.
  - `remaining_susceptibility_var`, α=3: should be −1/θ³.
- **Fix:** return the leading-order terms in `H` instead of constants.

#### C-L5 (Low): `effective_hazard` returns `NaN` when `H/θ` underflows or overflows
- **Where:** `src/laplace.jl:899–904`.
- **Triggers:**
  - `effective_hazard(MultiHitThreshold(Gamma(1.0, 1e200)), 1e-200)` gives `NaN`; expected 1e-200.
  - `effective_hazard(MultiHitThreshold(Gamma(1.0, 1e-200)), 1e200)` gives `NaN`; expected 1e200.
- **Cause:** `(α − 1) * log(z)` becomes `0 * ±Inf`. The underflow case is a regression, because the old path used StatsFuns `gammalogpdf`, which handles it with `xlogy`. The overflow case was already wrong (it returned 0.0).
- **Fix:** skip the log term when α == 1, and return `inv(θ)` when `z` is `Inf`.

#### C-L6 (Low): `laplace_sellke_ode` silently caps its substeps and returns a wrong trajectory
- **Where:** `src/laplace.jl:1896`.
- **Trigger:** `laplace_sellke_ode(HomogeneousSusceptibility(), 0.6, 0.3, (0.0, 1e6); dt = 1e6)`
- **Observed:** final S ≈0.0436 and R ≈0.957, with no error. **Expected:** S ≈0.2025.
- **Cause:** the step rule asks for about 9.0e6 substeps but is capped at 10,000. Each RK4 step then has γ·hs = 30, far outside its stability range. After the first step `I_eff` clamps to 0 and the trajectory freezes.
- **Fix:** throw an `ArgumentError` when the capped step has γ·hs above about 2.5. Do not apply this test to β, because the Round 26 case with β = 1e300 must still return.

#### C-L7 (Low): `ctmc_sensitivity`'s BigFloat fallback misses the R26-L8 fix
- **Where:** `src/oracles.jl:701`, with the early return at `:470`.
- **Trigger:** `kf, I --> J`, `kb, J --> I`, `γ, I --> R` with kf = kb = 1e20, γ = 1 and one `I`, then `ctmc_sensitivity(oracle, 1.0, :γ)`.

| | `pmf` | `dpmf` |
|---|---|---|
| Observed | [0.5, 0.5, 0.5] (sums to 1.5) | [−0.25, −0.25, 0.375] |
| Expected | [0.303, 0.303, 0.393] | [−0.152, −0.152, 0.303] |

- **Cause:** the diagonal −(1e20 + 1) rounds to −1e20. `ctmc_transient` now rebuilds it in BigFloat, but this call omits `rebuild_diag`, which also skips the acceptance check.
- **Fix:** rebuild the diagonals block by block in BigFloat, then apply the same acceptance test to the first `n` entries.
- **Related crash:** on the same model, `ctmc_transient(oracle, 1.0; method = :uniformization)` throws `InexactError` at `:523`, because `ceil(Int, qt)` exceeds `Int64`. Throw a clear error or use the fallback.

#### C-L8 (Low): `compare_interventions` can give the two arms independent thresholds
- **Where:** `src/sensitivity.jl:543–556`; docstring at `:531–533`.
- **Trigger:** a homogeneous `:counts` SIR base against an alternative that adds `[susceptibility = Gamma(2.0, 0.5)]` on `S`.
- **Observed:** the base runs `SellkeOrderStat` (`LANE_Q_ORD`) and the alternative runs `SellkeIndividual` (`LANE_Q_IND`). Their thresholds are independent, so most of the variance reduction is lost. Estimates stay unbiased. **Expected:** per the docstring, `SellkeOrderStat` is used only "when both models qualify".
- **Cause:** each arm picks its own algorithm, and the alignment block handles only `SellkeHybrid` mismatches.
- **Fix:** on this mismatch, run both arms with `SellkeIndividual(; force_per_agent = true)`, as `compare_couplings` does at `:1214–1215`.

### Part 2: additional shared-diff findings outside Slice C

#### C-M2 (Medium, regression): several sites read a hazard's mantissa as the full hazard
- **Where the value is stored:** `src/solvers/individual.jl:1466–1474`. When a hazard over- or underflows, Round 26 puts only its mantissa in `h_buf` and the exponent in `h_exp_buf`.
- **Sites that ignore the exponent:**
  - Outcome choice: `individual.jl:2009–2027`.
  - Transmission-tree reaction choice: `individual.jl:2055–2086`.
  - `_pick_fired_rx` (`individual.jl:84–111`), called at `individual.jl:2109`, `order_stat.jl:336` and `hybrid.jl:3737`.
- **Trigger:** a two-strain SIRS model with `SellkeIndividual`. Strain I is `β1, S + I --> 2I` with β1·I = 1e-3. Strain J is `β2, S + J --> 2J` with β2 = 1e-200 and `J` infectivity `Dirac(1e-150)`.
- **Observed:** J's hazard of 1e-350 is stored as ≈0.626, so J is chosen about 99.8% of the time. **Expected:** essentially never, which is what happened before Round 26.
- **Overflow case:** a hazard of 1e310 is stored as ≈0.869. Against a hazard of 1 it wins only about 47% of the time instead of always.
- **Effect:** the trajectory changes in `SellkeIndividual`. In `SellkeHybrid` the wrong reaction can reach `jump_affect!` (`hybrid.jl:3753–3755`). Elsewhere event or donor labels are wrong.
- **Fix:** rescale by the largest exponent, as `order_stat.jl:304–330` and `hybrid.jl:3698–3724` already do, and pass `h_exp_buf` into `_pick_fired_rx`.

#### C-M3 (Medium, regression): R26-H5 reuses the random number that picks the reaction label
- **Where:** `src/solvers/individual.jl:2004` and `_pick_fired_rx` (`:106`, `:110`, called at `:2109`).
- **Cause:** both draws use the coordinate `(LANE_BRANCH, eid, 2, 1)`, so they see the same uniform. `src/inference_ncp.jl:167–168` reserves `sub_id = 2` for the reaction label.
- **Trigger:** a Level-1 model with `save_events = true`, no tree, a counter `C`, and equal hazards for:
  - R1: `S + I --> 2I + C`
  - R2: `S + I --> 2I`
  - R3: `S + A --> I + A`
- **Observed:** event-log frequencies of 1/3, 1/6 and 1/2. **Expected:** 1/3 each. The state trajectory is unaffected.
- **Fix:** use an unused sub-id (for example 3) at `:2004`, and add a fourth slot in `GaussianSellkeNoise` (`inference_ncp.jl:26`, `:169`, `:286`).

#### C-L9 (Low, regression for this trigger): network donor choice still overflows in `SellkeDiscrete`
- **Where:** `src/solvers/discrete.jl:3525`; helper at `:2781–2813`, product at `:2811`.
- **Trigger:** `NetworkContact(3, [(1,3,1e10),(2,3,1e10)]; directed = true)` with nodes A, B and S. The reactions are `β, S + A --> 2A` and `β, S + B --> 2B`, with β = 1e300, infectivity `Dirac(1e-300)` and `Dirac(10.0)` recoveries.
- **Observed:** strain A always infects S. **Expected:** 50/50, since both true hazards are 1e10.
- **Cause:** R26-M22 made the total weight finite, but this loop recomputes `κ_c * w * ι`, which overflows, so the first neighbour always wins. If the product underflows, the fallback at `:3574–3584` also picks the first neighbour.
- **Fix:** use `edge_step_hazard_me` scaled by `loc_e`, as at `:3550–3563`, and delete `edge_step_hazard`.

#### C-L10 (Low): `SellkeDiscrete` was missed by R26-M26
- **Where:** `src/solvers/discrete.jl:503–505`; also `:544–546` and `:1390–1392`.
- **Trigger:** `β, S + I --> 2I; γ, I --> R; ω, R --> S` with `I` infectivity `Dirac(1e120)`, β = 1e200 and initial state [1, 1, 0], solved with `SellkeDiscrete(dt = 0.1)`.
- **Observed:** error "Invalid per-capita hazard Inf" (`:517–518`). **Expected:** infection in the first step; the other three engines now accept this model. Hazards that underflow are silently lost.
- **Fix:** pass an exponent buffer to `_eval_driven_hazards_het!`, and fold it into `ΔΛ_val`, `ΔΛ_exp` and the outcome weights.

#### C-L11 (Low): a tiny `MultiLayer` layer β underflows to a missing edge
- **Where:** `src/solvers/network.jl:1866`, and `:1893` in probability mode. Zero weights are dropped at `src/contact.jl:54`.
- **Trigger:** SIR with `SellkeNetwork(MultiLayer(2, [(groups = [[1, 2]], β = 5e-324)]))`, `I` infectivity `Dirac(1e308)`, β = 1, γ = 1e-25, initial state [1, 1, 0] and `tspan = (0., 1e18)`.
- **Observed:** infection never happens, because `5e-324 / 2` rounds to 0. **Expected:** hazard ≈2.47e-16, so exposure over the window is ≈247 and infection is essentially certain.
- **Cause:** R26-M24 fixed only `β_global / N`. `build_epn` already guards both quantities (`src/lowrank_epn.jl:1210–1211`).
- **Fix:** carry a shared power-of-two exponent for the layer weights, or throw when a positive `β_l` gives a zero `w_pair`.

## 4. Non-bug performance notes
- `src/solvers/hybrid.jl:2211–2224`: with individual infectivity and no flow, kernel or time dependence, hazards are evaluated one extra time per step just to test `gh_exp`.
- `src/solvers/discrete.jl:2974–2989`: `_sample_glob_donor_me` scans all N nodes whenever any donor weight is not representable in `Float64`.
