# Round 21 audit: `Sellke.jl` at `bb21fd7`

**Result: 18 findings (0 Critical, 1 High, 5 Medium, 10 Low, 2 Doc).** Thirteen come from the Round 20 commit and five were already in Slice C. Five of the 11 Slice C files are clean, and two more have only a doc issue. Every other hunk in the `src`/`ext` diff held up.

**Nothing was executed.** Julia was blocked in this session, so all findings come from reading source, and all numbers were worked out by hand. Run each trigger before accepting a finding. I changed no files and did not read the other two Round 21 reports.

**One premise in the brief is wrong.** In the pinned ForwardDiff 1.5.0, `Dual(0.0, 1.0) == 0.0` and `iszero(Dual(0.0, 1.0))` are both **false**. `dual.jl:419-430` also requires zero partials; only `<` and `<=` behave as the brief says.
- The same error is in `lab/reviews/code-review-v20-combined.md:27` and in the `_R20Dual` mock (`test/test_review_v20_regressions.jl:11, 25, 26, 34`).
- It matters because *constant* Duals used to take the `==` shortcuts that R20 replaced with `isa AbstractFloat`. That contributes to C21-M4 and C21-L1.

Triggers assume `using Sellke, Distributions; using ForwardDiff: Dual`. Boundary `Binomial` and `DiscreteNonParametric` examples need `check_args = false`.

## Critical

None.

## High

### C21-H1: Affine discrete dwells are scored one atom off at the censoring time
**Shared Diff (`bb21fd7`)**, regression from R20-H5. `src/diagnostics.jl:671-672`, exposed at `1232-1235` and `1407-1410`.

- **Trigger:** `Sellke._logccdf_ad(1.0 + 0.1*Poisson(3.0), 1.2, 0.0)` returns log P(K>1) = −0.2221. The correct value is log P(K>2) = −0.5502.
- **In a model:** with `tspan = (0.0, 1.2)` and entry at 0, the simulator fires K=2 at exactly 1.2. Outcome probabilities then sum to 1.224. An `InitialHistory` age of 1.2 has the same mismatch.
- **Cause:** `(1.2 - 1.0)/0.1 == 1.9999999999999996`. R20 removed the snap for `tol == 0`, but `_safe_ccdf` still snaps (`test/test_review_v18_regressions.jl:351`). The R20 test covers only unscaled distributions.
- **Fix:** in the `LocationScale` branches, take `a = _affine_inv_snap(x, μ, σ, d.ρ)` on primals, then apply the simulator's own comparison. Pass `a` if `μ + σ*a <= x`, otherwise `prevfloat(a)`. The inclusive form needs the matching `>=` test.
- **Caution:** nearest-atom snapping alone is wrong. For `0.1*Poisson(3.0)` at `x = 0.3`, atom 3 is `0.30000000000000004` and does not fire; the current code is right there.

## Medium

### C21-M1: Reflected (σ < 0) affine discrete dwells ignore `tol` and the affine snap
**Slice C**, pre-existing. `src/diagnostics.jl:1236-1239, 1411-1414`, through the Float64 paths at `780-784` and `939-942`.

- **Trigger:** `Sellke._logccdf_ad(2.0 + (-0.1)*Binomial(5, 0.5), 1.7, tol)` returns log 0.8125 = −0.2076 for `tol = 0.0` and also for `tol = 1e-9`. The correct value is log 0.5 = −0.6931.
- **Effect:** this hits censored scoring and the tie terms in `_score_autonomous_exit` (1769, 1772, 1808, 1816, 1818, 1822). The Dual path honours `tol > 0`, so Float64 and Dual values disagree.
- **Cause:** the quotient is `3.0000000000000004`, and `_safe_logcdf_strict` and `_safe_cdf` receive it raw.
- **Fix:** use the C21-H1 helper, with `nextfloat(a)` when the atom has not fired. When `tol > 0`, snap with `tol_z` before delegating.

### C21-M2: Large-shape `_log_incbeta_ad` loses the left tail and the explicit complement
**Shared Diff (`bb21fd7`)**, regression from R20-H4. `src/diagnostics.jl:883-928`.

- **Trigger (left tail):** `Sellke._logcdf_inclusive_ad(Binomial(10_000, Dual(0.5, 1.0)), 4500.0)` returns `-Inf`; the correct value is about −53.2. `_logcdf_strict_ad` and `_trunc_logZ_ad` inherit this. Precision degrades once the tail is below about 1e-13.
- **Trigger (complement):** `Sellke._logccdf_ad(NegativeBinomial(500.0, Dual(1e-17, 1.0)), 5e19)` returns primal 0.0; the correct value is about −0.705.
- **Cause:** `log(p0)` is taken after `p0` rounds to 1.0, and the 3-argument `beta_inc` discards `omzp`. The earlier continued fraction handled the left-tail case.
- **Fix:** `p0, q0 = beta_inc(ap, bp, zp, omzp)` and `logp0 = p0 > 0.5 ? log1p(-q0) : log(p0)`, with the same form in the Richardson calls. `_gamma_logq_ad` (541-551) has the same left-tail loss, pre-existing.

### C21-M3: `SellkeDiscrete` saves the previous step's state when `tspan[2] == Inf`
**Shared Diff (`bb21fd7`)**, regression from R20-M14. `src/solvers/discrete.jl:38-39`; comparisons at `1295`, `2908` and `3953` (all three engines).

- **Trigger:** `tspan = (0.0, Inf)`, `dt = 0.1`, `saveat = [0.1, 0.2, 0.3]`. The state stored at t = 0.3 is the one from t = 0.2. Steps 3, 6, 7, 12, 14, 17 and 19 are among those affected.
- **Cause:** finite horizons use the exact `t0:dt:t_end` range. Infinite ones use `t0 + k*dt = 0.30000000000000004`, and R20 removed the save tolerance that hid this.
- **Fix:** in the fallback branch, use `Float64(range(t0; step = dt, length = step_idx + 1)[end])`.

### C21-M4: `DegreePGF(Binomial(n, p))` returns NaN for Dual `p` at 1 and large finite `H`
**Shared Diff (`bb21fd7`)**, regression and incomplete R20-H2. `src/laplace.jl:398-402, 494-498, 591-598, 868-877, 1099-1109`.

- **Trigger 1:** `effective_hazard(DegreePGF(Binomial(10, Dual(1.0, 1.0))), 800.0)` has primal `NaN`; before R20 it was 10.0. `remaining_susceptibility_var` is also `NaN` instead of 0.
- **Trigger 2:** `survival_laplace_deriv(DegreePGF(Binomial(1, Dual(1.0, 0.0))), 40.0)` has primal `NaN`; before R20 it was −4.25e-18.
- **Trigger 3:** `survival_laplace(DegreePGF(Binomial(1, Dual(1.0, 1.0))), 40.0)` has partial `NaN`; the correct value is −1.0. This one predates R20, whose new guard covers only `H = Inf`.
- **Cause:** `expm1(-H)` rounds to −1 for H > 37.4, giving `log1p(-1)`. `exp(-H)` underflows for H > 745, giving 0/0.
- **Fix:** for `p >= 0.5`, use powers of `(one(p) - p) + p*exp(-Hf)`. When `exp(-Hf)` underflows at p = 1, return `n` for the hazard and 0 for the variance.

### C21-M5: Censored affine discrete distributions lose the lower-bound atom
**Slice C**, pre-existing. `src/distributions.jl:1003, 1150`; `src/solvers/final_size.jl:1361`.

- **Trigger:** `Sellke._atom_prob_comp(censored(1.0 + 0.1*Poisson(3.0); lower = 1.2), 1.2)` returns 0.19915 instead of 0.42319. Inclusive survival at the bound, and the Rao–Blackwell prior mass on `[0, Inf)`, come out as 0.776 instead of 1.
- **Line 1150:** with base `1.0 + 0.1*DiscreteNonParametric([2.0, 5.0], [0.5, 0.5])`, the atom at 1.2 is never collected by `surrogate_rates_competing`.
- **Cause:** raw `Distributions.cdf` sees `1.9999999999999996`.
- **Fix:** use `_safe_cdf(d.uncensored, lo)` at both `distributions.jl` sites, as `laplace.jl:1995` already does.
- **Different fix at `final_size.jl:1361`:** use `first(_prior_interval_mass_and_sample(prior.uncensored, -Inf, nextfloat(lo_c), u))`. `_safe_cdf` there would double-count an atom one ulp above the bound.

## Low

### C21-L1: Zero-weight Dual atoms give NaN in `DegreePGF(DiscreteNonParametric)`
**Shared Diff (`bb21fd7`)**, regression. `src/laplace.jl:922-929, 1156-1166`.

- **Trigger:** support `[1.0, 100.0]`, probabilities `[Dual(0.0, 0.0), Dual(1.0, 0.0)]`, `effective_hazard(…, 8.0)` returns `NaN`; before R20 it was 100.0.
- **Cause:** `0 * exp(792)` is `0 * Inf`.
- **Fix:** skip atoms where `iszero(psi)`, and cap the exponent near 709 for other zero-primal weights.

### C21-L2: `excess_degree_pgf` throws for every Dual parameter
**Shared Diff (`bb21fd7`)**, incomplete R20-H2. `src/laplace.jl:685`, through `262`.

- **Trigger:** `excess_degree_pgf(DegreePGF(Binomial(3, Dual(0.3, 1.0))), 0.5)` throws a `MethodError` for `Float64(::Dual)`.
- **Cause:** `mean_susceptibility` converts to `Float64`, so the new Dual handling at 692-707 is unreachable.
- **Fix:** `μ = Distributions.mean(m.dist)`, then test `_primal_f64(μ) > 0.0`.

### C21-L3: Gamma and Tweedie frailty give NaN partials at `H = Inf`
**Slice C**, pre-existing. `src/laplace.jl:344, 369-370, 448-449, 462-463, 535-536, 552-555, 1018`.

- **Trigger:** `survival_laplace(GammaFrailty(Dual(2.0, 1.0)), Inf)` returns `Dual(0.0, NaN)` instead of `Dual(0.0, 0.0)`. `survival_laplace(TweedieFrailty(Dual(0.3, 1.0), 2.0), Inf)` returns `Dual(0.3, NaN)` instead of `Dual(0.3, 1.0)`.
- **Cause:** these methods lack the `isinf(H)` guard that the inverse-Gaussian and leaky-vaccine methods have.
- **Fix:** return the limit (0, or `p_immune` for Tweedie survival) when `H` is `Inf`.

### C21-L4: `dsa_survival_curve` reports a false step underflow
**Slice C**. `src/experimental.jl:186, 194-195, 213-216`.

- **Trigger:** `Sellke.Experimental.dsa_survival_curve(Sellke.Experimental.DSASpec(1.0, 1.0, 0.1), [prevfloat(2.0), 2.0, 3.0])` throws "step size underflowed at t=2.0".
- **Cause:** a step shortened to reach a grid point also shrinks `h_cur`, here to 2.2e-16.
- **Fix:** leave `h_cur` unchanged when `h == rem`.

### C21-L5: Well-mixed `SellkeDiscrete` drops the state of a step cut short by `maxevents`
**Shared Diff (`bb21fd7`)**, regression from R20-M15. `src/solvers/discrete.jl:1801-1804`.

- **Trigger:** SIR with S=99, I=1, β=1e3, N=100, `dt = 1.0`, `tspan = (0.0, 10.0)`, `maxevents = 5`, `save_events = true`. The ledger has 5 events at t = 1.0, but `sol.t == [0.0]` and `sol.u == [[99, 1, 0]]`.
- **Cause:** the `MaxIters` return comes before "Record step state" (1811-1821).
- **Fix:** record first, as the network and household engines do.

### C21-L6: Overflow rescaling is missing from the final segment and the outcome weights
**Shared Diff (`bb21fd7`)**, incomplete R20-M12.

- **Final segment** (`src/solvers/individual.jl:1523`, `src/solvers/order_stat.jl:200`): for `pb_t` in `test/test_review_v20_regressions.jl:328-335`, `final_pressure[:S]` is 2e-310 instead of 0.02. `group_h_scale[g_id]` is not applied.
- **Outcome weights** (`individual.jl:1635-1641`, `order_stat.jl:295-301`, `discrete.jl:586-597`): take two `S + I --> 2I` routes and one `S + I --> R + I` route, all at 1e308. The first weight sums to `Inf`, and `draw_categorical` errors with "requires strictly positive weight sum".
- **Fix:** apply the scale in the final segment, and divide weights by the group maximum before summing.

### C21-L7: The converted `DiscreteProblem` keeps `last_t` between solves
**Shared Diff (`bb21fd7`)**, regression from R20-M6. `src/convert.jl:2080-2098, 2422`.

- **Trigger:** model `γ, I --> ∅`, I=1000, γ=1.0, `dp = DiscreteProblem(prob; dt = 1.0, hazard_mode = :probability)`. Calling `dp.f(u, [1000], dp.p, 0.5)` then `dp.f(u, [1000], dp.p, 1.0)` leaves `u == [1000]`; a fresh problem gives `[0]`.
- **In practice:** solving `remake(dp; tspan = (0.0, 0.5))` and then `dp` with `FunctionMap()` corrupts the first step of the second solve.
- **Cause:** remade problems share the same mutable `Ref`. `SellkeChainBinomial` resets it and is unaffected.
- **Fix:** set `last_t[] = integrator.t` when each integration starts, for example in a callback's `initialize` hook.

### C21-L8: The censoring cutoff does not match the simulator for founders with an initial age
**Shared Diff (`bb21fd7`)**, incomplete R20-H5. `src/diagnostics.jl:1875-1900, 1912`; simulator at `src/solvers/individual.jl:2177, 2259`.

- **Trigger:** `Sellke._score_autonomous_censored(gs, 100.3 - (100.0 - 0.1), 0.1, Float64; t_ent = 100.0 - 0.1, t_end = 100.3)`, with `gs` shaped as in `test_review_v20_regressions.jl:123-125` and dwell `DiscreteNonParametric([0.4, 5.0], [0.5, 0.5])`. It returns 0.0 instead of −0.6931, so outcomes sum to 1.5.
- **Cause:** the simulator tests `t0 + (D - age) <= t_end`, but the scorer tests `(t0 - age) + D <= t_end`.
- **Fix:** pass `t0` for founders and bisect on the simulator's expression.

### C21-L9: A zero-weight branch with infinite mean zeroes the active branch's surrogate rate
**Shared Diff (`bb21fd7`)**, incomplete R20-M9. `src/dsl.jl:47-67, 73-84`, used at `1380-1384`.

- **Trigger:** `@branch I` with weight 1 on `Exponential(5.0)` and weight 0 on `Weibull(k2, 1.0)`, k2 = 0.005 (mean `gamma(201) = Inf`). Branch 1's rate is 0.0 instead of 0.2. Directly, `Sellke._safe_scaled_prod(0.0, Inf, log(5.0))` is `NaN`.
- **Scope:** only the Catalyst surrogate rate is wrong. Dwell sampling is unaffected, because `classify.jl:794` protects positive-weight arms from pruning.
- **Fix:** return zero from `_safe_scaled_prod` when the weight's primal is `<= 0` and the mean is not finite.

### C21-L10: The PDMP extension throws on flows that are valid over the whole horizon
**Shared Diff (`bb21fd7`)**, regression from R20-M5. `ext/SellkePDMPExt.jl:150-153`.

- **Trigger:** `@flow V(t) = 1.0 => -1.0`, rate `β * V, S --> I`, `tspan = (0.0, 0.5)`, plus another active channel. If the last proposal lands at t = 2, then V = −1 and a `DomainError` is thrown. Before R20 the value was clamped to 0.
- **Cause:** CHV evaluates `R(…, false)` before checking `t < tf` (`chvdiffeq.jl:52-53`). The fixed 1e-12 tolerance is also tighter than CHV's default `abstol = 1e-9`.
- **Fix:** enforce the check only when `t <= prob.tspan[2]`, with a tolerance near `100*abstol`.
- **Caveat:** this extension cannot load in the repo's pinned environment. PDMP 0.0.12 needs JumpProcesses 9.2+, and the manifest has 10.2.0.

## Doc

### C21-D1: Two public docstrings are now attached to private helpers
**Shared Diff (`bb21fd7`)**, the same class as R20-D1.

- **Trigger:** `?resolve_parameters` and `?build_discrete_sir_oracle` no longer show their documentation.
- **Cause:** `src/adapter.jl:452-458` now documents `_symmap_to_varmap` (459), and `src/discrete_methods.jl:68-76` documents `_dm_safe_prod3` (77).
- **Fix:** move both helpers above the docstrings.

### C21-D2: The documented `fd_eps` keyword has no effect
**Slice C**. `auxiliary_path_gradient` (`src/gradients.jl:704, 721`) and `build_ctmc_oracle` (`src/oracles.jl:153, 164`).

- **Trigger:** any `fd_eps` value gives identical results.
- **Cause:** the keyword is accepted but never read.
- **Fix:** remove it from the docs, or mark it as ignored.

## Slice C File-by-File Status

| File | Status | Findings |
|---|---|---|
| `src/diagnostics.jl` | Bugs | C21-H1, M1, M2, L8 |
| `src/distributions.jl` | Bug | C21-M5 |
| `src/experimental.jl` | Bug | C21-L4 |
| `src/gradients.jl` | Doc issue only | C21-D2 |
| `src/inference_ncp.jl` | **CLEAN** | None |
| `src/laplace.jl` | Bugs | C21-M4, L1, L2, L3 |
| `src/noise.jl` | **CLEAN** | None |
| `src/observations.jl` | **CLEAN** | None |
| `src/oracles.jl` | Doc issue only | C21-D2 |
| `src/rare_events.jl` | **CLEAN** | None |
| `src/sensitivity.jl` | **CLEAN** | None |

## Performance Notes (Non-Bug)

- **`src/experimental.jl:213-217`:** after two nearly equal grid times, the step regrows by only 1.5× per step, which can take about 70 steps. The C21-L4 fix removes this.
- **`ext/SellkeJumpProcessesExt.jl:112-115`:** `_validate_jump_hm` allocates a new vector on every accepted step for stage-expanded problems. A reusable buffer would avoid it.
