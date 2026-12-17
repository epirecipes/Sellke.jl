# Round 26 audit: Slice A and the shared diff of `4f65553`

**27 bugs confirmed by reading the code: 0 Critical, 3 High, 9 Medium, 15 Low, 0 Doc.** Ten are regressions from the Round 25 fixes, fourteen are cases or sibling sites those fixes missed, and three are older. Fix A-H3 and A-H1 first: they give wrong results at ordinary parameter values without any error. Most of the Lows need extreme magnitudes.

- **Static audit only:** my permission mode blocked running Julia, so no trigger has been executed. Traces and numbers are worked out by hand from the code at HEAD.
- **Independence:** a search result showed me line 299 of `lab/reviews/code-review-v26-gemini4-carbon.md`, about `Inf` weights in `glob_fenwick`. I read nothing else in the v26 reports and have not reported that issue. A-M5 is in the same `tree.jl` function, but it is a different defect that I found separately.
- **Repository:** I changed no files.
- **IDs:** `R25-xx` means the combined Round 25 IDs used in the code comments.

## Coverage

### Slice A (16 files, 6 findings)

| File | Status |
|---|---|
| `src/Sellke.jl` | CLEAN (0 bugs found) |
| `src/convert.jl` | CLEAN (0 bugs found); passes on wrong rates from A-H1 |
| `src/deterministic.jl` | CLEAN (0 bugs found) |
| `src/discrete_methods.jl` | 2: A-H2, A-L1 |
| `src/lowrank_epn.jl` | CLEAN (0 bugs found) |
| `src/plotting.jl` | CLEAN (0 bugs found) |
| `src/tree.jl` | 1: A-M5 |
| `src/volterra_limits.jl` | 1: A-L3; also a site of A-L2 |
| `src/waning.jl` | 2: A-M6, A-L2 |
| `ext/SellkeGraphsExt.jl` | CLEAN (0 bugs found) |
| `ext/SellkeJumpProcessesExt.jl` | CLEAN (0 bugs found) |
| `ext/SellkeOrdinaryDiffEqExt.jl` | CLEAN (0 bugs found) |
| `ext/SellkePDMPExt.jl` | CLEAN (0 bugs found) |
| `ext/SellkePhylodynamicsExt.jl` | CLEAN (0 bugs found) |
| `ext/SellkeQuadGKExt.jl` | CLEAN (0 bugs found) |
| `ext/SellkeReproductiveNumbersExt.jl` | CLEAN (0 bugs found) |

### Shared diff audit (25 modified files, none in `ext/`; 21 further findings)

| Modified file | Findings |
|---|---|
| `solvers/discrete.jl` | 2: A-H3, A-M9 |
| `distributions.jl` | 4: A-H1, A-M1, A-L7, A-L10 |
| `diagnostics.jl` | 3: A-M2, A-M3, A-M7 (A-M7 predates this commit) |
| `laplace.jl` | 5: A-M8, A-L4, A-L5, A-L6, A-L11; also a site of A-L15 |
| `observations.jl` | 1: A-M4 |
| `sensitivity.jl`, `inference_ncp.jl` | 1 shared: A-L8 |
| `gradients.jl` | 1: A-L9; also sites of A-L1 and A-L15 |
| `oracles.jl` | 3: A-L12, A-L13, A-L14 |
| `experimental.jl` | 1: A-L15 |
| `waning.jl`, `discrete_methods.jl` | counted under Slice A |
| `contact.jl`, `convert.jl`, `deterministic.jl`, `interventions.jl`, `lowrank_epn.jl`, `noise.jl`, `problem.jl`, `rare_events.jl`, `solvers/{final_size,hybrid,individual,network,order_stat}.jl` | 0 bugs found |

- **R25 regressions (10):** A-H1, A-H3, A-M1, A-M2, A-M3, A-L4, A-L5, A-L7, A-L8, A-L11
- **Missed or incomplete R25 fixes (14):** A-H2, A-M4, A-M6, A-M8, A-M9, A-L1, A-L2, A-L6, A-L9, A-L10, A-L12, A-L13, A-L14, A-L15
- **Older (3):** A-M5, A-M7, A-L3

## High

### A-H3. `SellkeDiscrete` charges re-entrant susceptibles for global pressure from before they re-entered S
`src/solvers/discrete.jl:3337-3341` (offset set at 2974-2998, used at 2964-2965 and 3350-3357) · **High** · regression from R25-H5

- **Defect:** On re-entry, `_net_set_reentrant!` stores past global pressure as a negative offset, `A[j] = -A_glob` (line 2981). The old step update, `A[i] += λ_in[i] * scale_dt`, kept that offset. The new one, `A[i] = _lr_me_to_f64(A_val[i], A_exp[i])` (line 3339), overwrites it with the local dose the first time the node has an infectious local neighbour.
- **Trigger:**
  ```julia
  rn = @sellke_network begin
      β, S + I --> 2I
      ~ Dirac(1.0), I --> S
  end
  ml = MultiLayer(500, [(groups = [collect(1:500)], β = 1e-9)]; β_global = 2.0)
  prob = SellkeProblem(rn, [:S => 450, :I => 50], (0.0, 40.0), [:β => 1.0])
  solve(prob, SellkeDiscrete(dt = 0.1, contact = ml); seed = 1)
  ```
- **Trace:**
  - `_net_disc_reached` tests `A_glob + A[i] >= Q[i]`, with `A_glob` counted from the start of the run.
  - Without the offset, the infection probability on the first step after re-entry is `1 - exp(-A_glob)` instead of `1 - exp(-increment)`.
  - Once `A_glob` reaches a few units, every re-entrant is infected on the next step. Each node then spends 10 steps in I and 1 in S, so prevalence goes to about 0.91.
  - The correct endemic level solves `i = 10(1-i)(1-exp(-0.2i))`, about 0.48.
- **Reach:** SIRS models and `hazard_mode = :probability` are also affected. `SellkeNetwork` and discrete households are fine because they keep the offset in `Q` (`src/solvers/network.jl:1052`, `src/solvers/discrete.jl:4097`).
- **Test gap:** existing tests check only success, conservation and loose bounds on S (`test/test_review_v7_regressions.jl:620-633`, `test/test_review_v24_regressions.jl:505-510`).
- **Fix:** use `A[i] += _lr_me_to_f64(dlv, dle)` in the `has_glob` branch.

### A-H1. `surrogate_rates_competing` counts atoms twice for tightly censored dwell times
`src/distributions.jl:2060-2083` (atom loop at 1974-1986) · **High** · regression from R25-H9

- **Defect:** The new quantile-space integral covers all the mass of `dk`, including atoms that the atom loop has already added to `probs[k]`. The narrow-distribution test passes whenever the 1e-6, 0.5 and 1−1e-6 quantiles all clamp to the same censoring bound.
- **Trigger:** `surrogate_rates_competing([censored(Gamma(20.0, 0.5); upper = 2.0), Exponential(10.0)])`, for example "isolate after 2 days".
- **Trace:** P(Gamma ≤ 2) is about 1e-8, so all three quantiles equal 2.0.
  - `probs[1]` = 0.81873 (atom) + 0.81873 (integral) = 1.63746, and `probs[2]` = 0.18127.
  - After normalisation, probs are [0.900, 0.100] and rates are [0.497, 0.055]. The correct values are [0.819, 0.181] and [0.452, 0.100].
  - A second case, `[censored(LogNormal(0, 0.3); lower = 5.0), Exponential(5.0)]`, gives [0.538, 0.462] instead of [0.368, 0.632].
- **Reach:** ODE, SDE, jump and next-generation-matrix conversions, through `src/convert.jl:391, 425, 452, 502, 591`.
- **Fix:** skip the narrow path when `_dist_has_atoms(dk)`, or zero the integrand where `_atom_prob_comp(dk, xq) > 0`.

### A-H2. `discrete_episode_mcmc` still sums log terms before differencing
`src/discrete_methods.jl:792` · **High** (same rating as R25-H11) · missed twin of R25-H11

- **Defect:** `log_α = (ll_prop + lp_prop + lj_prop) - (ll_cur + lp_cur + lj_cur)` is the last site in `src/` with this form. In practice it matters once the log-likelihood magnitude exceeds about 1e14.
- **Trigger:** `discrete_episode_mcmc(prob, [:β => Uniform(0.2, 0.8)], sol -> -1e18)`
- **Trace:** Float64 spacing at 1e18 is 128, so the prior and Jacobian terms are absorbed. `log_α` is exactly 0.0 and every θ proposal is accepted. The chain should sample the prior; instead the unconstrained parameter does a free random walk.
- **Fix:** `(ll_prop - ll_cur) + (lp_prop - lp_cur) + (lj_prop - lj_cur)`.

## Medium

### A-M1. `carry_conditional_residual` keeps the old exit time when a clock is switched off
`src/distributions.jl:2706-2714` (line 2711) · **Medium** · regression from R25-M27

- **Defect:** the guard `(isfinite(s_old) && s_old > 0.0 && isfinite(s_new)) || return max(a, τ_old)` also catches `s_new = Inf`.
- **Trigger:** `carry_conditional_residual(Exponential(10.0), Exponential(Inf), 3.0, 13.0)`
- **Trace:** this returns 13.0. The correct value is `Inf`, which the pre-R25 code gave and the sibling paths (2651-2653, 2694-2696, 2726-2728) still give.
- **Reach:** time-dependent exits such as `~ Exponential(1/(γ*f(t)))` are re-evaluated at `src/solvers/hybrid.jl:4269-4278`. After an intervention sets γ = 0, people already in the compartment still leave at their old times instead of going to `dropped_occ` (4321-4322).
- **Fix:** add `isinf(s_new) && return Inf` before the guard.

### A-M2. Pre-aged founders lose the shape derivative at Weibull shape 1
`src/diagnostics.jl:1914-1916` (used at 1934-1942 and 2113-2121) · **Medium** · regression from R25-M22

- **Defect:** `_is_memoryless_exit_dist` checks only the primal shape. A Dual shape equal to 1 takes the memoryless shortcut and loses its age-dependent tangent.
- **Trigger:** `loglikelihood_sellke_path(sol, pmap)` with `I --> R ~ Weibull(k, 5)`, `k = ForwardDiff.Dual(1.0, 1.0)`, and an `InitialHistory` founder aged 10 who exits or is censored 2 time units later.
- **Trace:** the value is right but the derivative in k is wrong. For an observed exit it is 0.4502 instead of 1.1606. For a censored one it is +0.3665 instead of −0.7148. An optimiser started at k = 1 hits this on its first step.
- **Fix:** require `Distributions.shape(d) isa Union{AbstractFloat, Integer}` as well as `== 1`.

### A-M3. `_logsurv_at_inf_ad` throws `UndefVarError` for `LogNormal(μ, 0)`
`src/diagnostics.jl:2025-2029` · **Medium** · regression from R25-H14 (paste error)

- **Defect:** the σ = 0 block uses `xp` and `tol`, which are defined neither in this function nor at module level.
- **Trigger:** `Sellke._logsurv_at_inf_ad(LogNormal(log(5.0), 0.0), Float64)`. The public route is `loglikelihood_sellke_path` with `tspan = (0.0, Inf)` and `@branch` arms `Dirac(Inf)` and `LogNormal(log(5), 0.0)` while a carrier remains (2144, 2166).
- **Trace:** `isfinite(vp)` is true, so execution reaches `tol > 0.0` and throws. The pre-R25 code correctly returned `-Inf`.
- **Fix:** `return (isinf(vp) && vp > 0) ? zero(T) : T(-Inf)`.

### A-M4. `NegativeBinomialReporting` gives an infinite gradient for subnormal means
`src/observations.jl:881-893` (line 883) · **Medium** · missed twin of R25-M34

- **Defect:** the log-space path runs only when the mean is exactly 0. The fixed Poisson version uses `<= floatmin(Float64) * 1e6` (line 851).
- **Trigger:** `ForwardDiff.derivative(t -> observation_loglikelihood(NegativeBinomialReporting(t, 10.0), [1e-320], [1]), 1.0)`
- **Trace:** the mean is a nonzero Dual, so `log` is taken directly and its derivative uses `inv(1e-320) = Inf`. The result is `Inf`; the correct value is 1.0. `DelayedReporting` with a negative-binomial base inherits the problem.
- **Fix:** use the line 851 threshold here too.

### A-M5. Donor sampling can lose a donor after a series of removals
`src/tree.jl:134-161` (threshold at 153, sampling at 166-236) · **Medium** · older, incomplete R23-H15 fix

- **Defect:** `_fenwick_remove!` rebuilds only when a single removal cuts the total by a factor of 1e4. Cancellation error builds up over several smaller drops.
- **Trigger:** insert nodes 1-8 with weights `[1e16, 1, 1e13, 1e10, 1e7, 1e4, 10, 1]`, then remove 1, 3, 4, 5, 6, 7.
- **Trace:**
  - Node 2 is absorbed when `1e16 + 1` rounds to 1e16.
  - Each removal leaves about 1e-3 or more of the previous total, so nothing is rebuilt.
  - The tree ends with `tree[1..7] = 0` and root 2, so `_fenwick_sample` always returns node 8. Nodes 2 and 8 should each have probability 1/2.
  - The empty-slot guard does not fire, because node 8 is occupied.
- **Reach:** donor attribution in the individual, discrete and network solvers.
- **Fix:** track the peak total since the last rebuild and rebuild when `total <= 1e-4 * peak`, as `src/gradients.jl:1051-1060` does.

### A-M6. `_exp_waning_span` still underflows to 0 for subnormal ω
`src/waning.jl:183-211` (lines 184, 205, 209) · **Medium** · incomplete R25-M2, whose own second trigger still fails

- **Defect:** the exponent-safe path runs only if `wu0` and `wdu` are both exactly 0. A subnormal but nonzero `wdu` goes to the ordinary series.
- **Trigger:** `Sellke._exp_waning_span(1e300, nextfloat(0.0), 0.0, 1.0)`
- **Trace:** `wdu = 5e-324`, `0.5 * wdu` rounds to 0, `avg_fac = 0`, and the function returns 0.0. The correct value is 2.47e-24. With `u1 = 0.5` it returns 6.2e-25, so the shorter interval gives the larger integral.
- **Fix:** take the exponent-safe path whenever `wu0` and `wdu` are below about 1e-17.

### A-M7. The path likelihood drops role-tagged branch arms that the simulator accepts
`src/diagnostics.jl:1792-1809` (line 1796) against `src/distributions.jl:4553-4573` (line 4561) · **Medium** · older, from Round 17 (`e865c05`)

- **Defect:** for an unmatched arm, the compiler falls back to the destination, skips only reactions bound to another spec, and throws if nothing matches. `_eval_auto_spec_generic` skips every tagged reaction and drops the arm. `@sellke_network` tags every `[sellke_role = …]` reaction (`src/dsl.jl:1590-1596`), so the two disagree.
- **Trigger:** `γ, I --> R, [sellke_role = :recovery]` and `δ, I --> D`, with `with_sellke(rn; branches = [BranchSpec(:I, [:b_R, :b_D], Union{Nothing,Symbol}[:R, :D], Any[0.9, 0.1], Any[Dirac(5.0), Dirac(8.0)], Symbol[], "")])`. Solve with `SellkeIndividual(); save_events = true`, then call `loglikelihood_sellke_path(sol)`.
- **Trace:** arm `:b_R` is dropped, `I --> R` is scored as an Exponential(γ) clock, and D's branch probability becomes 1.0. With γ = 0.2, an `I --> R` exit after 5 time units contributes −2.609 instead of log 0.9 = −0.105.
- **Fix:** apply the same `bound_rx_tags` rule in the likelihood matcher, and throw when an arm matches nothing.

### A-M8. The `MultiHitThreshold(Weibull)` variance still uses the raw power form
`src/laplace.jl:1286-1287` (also 864 and 1282) · **Medium** · missed twin of R25-M23, fixed at line 869

- **Trigger:** `remaining_susceptibility_var(MultiHitThreshold(Weibull(0.25, 1e-200)), 1e200)`
- **Trace:** `θ*θ` underflows to 0, so the prefactor is `Inf`. The power term is 0, and the product is `NaN`. The correct value is 1.875e-301. Similarly, `effective_hazard(MultiHitThreshold(Weibull(2.0, 1e-200)), 0.0)` gives `NaN` instead of 0.0.
- **Fix:** `-sign(α-1) * exp(log(α) + log(abs(α-1)) - 2log(θ) + (α-2)*(log(H) - log(θ)))`. At H = 0, form `Hf/θ` before the remaining divisions.

### A-M9. `SellkeDiscrete` still treats finite hazards that overflow Float64 as certain infection
`src/solvers/discrete.jl:2931-2934` (used at 3047, 3158, 3170, 3656, 3670, 3712, 3790, 3804; acted on at 3286-3306) and `3404-3449` · **Medium** · incomplete R25-H5

- **Global donors:** `glob_step_hazard` returns `κ_c * ι * h_glob_base` in Float64. An overflowed product is read as a probability-one donor.
  - **Trigger:** S has `[susceptibility = Dirac(1e-308)]`; A and B have `[infectivity = Dirac(1e304)]`. The reactions are `β, S + A --> 2A`, `β, S + B --> 2B`, and `~ Dirac(10.0)` recovery for both. Use S = 400, A = B = 1, β = 1, and `SellkeDiscrete(dt = 0.01, contact = MultiLayer(402, NamedTuple[]; β_global = 1e7))`.
  - **Trace:** 1e7/402 × 1e304 = 2.49e308 overflows. The true hazard is 4.975 per unit time, about 19 infections in the first step. HEAD infects all 400.
- **Donor attribution:** `isinf(edge_step_hazard(...))` (3411-3413, 3434) picks uniformly among overflowed edges and ignores finite ones.
  - **Trigger:** `NetworkContact(3, [(1, 3, 2.0), (2, 3, 8.0)]; directed = true)` with nodes A, B, S, infectivity `Dirac(1e308)`, susceptibility `Dirac(1e-308)`, β = 1.
  - **Trace:** 2e308 and 8e308 both overflow, so the strain is chosen 50/50 instead of 20/80. Whether infection happens is unaffected.
- **Fix:** return a mantissa and exponent from `glob_step_hazard`, reserving `Inf` for `isinf(h_glob_base)`. Use `edge_step_hazard_me` for the donor block's tests and sums.

## Low

### A-L1. Gradient estimators overflow when subtracting large outcomes
`src/discrete_methods.jl:546-552`; same form at `src/gradients.jl:737, 752` · **Low** · missed twin of R25-M12

- **Trigger:** `discrete_weak_derivative_gradient(1, 1, 1.0, 0.0, 1; dt = 1e-3, f = st -> st[1] == 0 ? 1.2e308 : -1.2e308, n_replicates = 1).gradient`
- **Trace:** `f(X⁺) - f(X⁻)` overflows before the small weight is applied, giving `Inf` instead of about 1.2e305. In `gradients.jl` it matters only for h of about 0.5 or more.
- **Fix:** halve both terms before subtracting, and add 1 to the exponent.

### A-L2. Age-grid midpoints overflow for horizons near 1e308
`src/waning.jl:1064`, `src/volterra_limits.jl:322`; same form at `waning.jl:224, 500, 520, 529, 985` and `volterra_limits.jl:286` · **Low** · missed twins of R25-M19

- **Trigger:** `waning_flln(1e-308, Dirac(1.1e308), ExponentialWaning(0.0), (0.0, 1.2e308); dt = 1.6e307, S0 = 0.5, I0 = 0.5)`
- **Trace:** the last two midpoints become `Inf`, so `S_mid[7]` is 0 instead of 1 and cohorts recover a step early. Final I is about 0.190. The same problem in rescaled time units gives about 0.227.
- **Fix:** `_safe_midpoint`.

### A-L3. Competing-exit Volterra kernels lose very small exit probabilities
`src/volterra_limits.jl:400-459` (420-422, 437-439, 454-455) and `171-179`, `297-304` · **Low** · older, missed twin of R24-M21

- **Trigger:** `to_volterra_flln` with two I exits, each `~ Exponential(1e18)`, I0 = 1e6, tspan (0, 10).
- **Trace:** every survival value rounds to 1.0, so their differences are 0 and R and D stay exactly 0.0. The correct values are about 1e-11 each, so the absolute error is tiny. The single-route path (389-396) already uses `_dist_interval_mass`.
- **Fix:** use `_dist_interval_mass` per route and sum for the total.

### A-L4. The Erlang susceptibility variance is `NaN` at small accumulated hazard
`src/laplace.jl:1303-1315` · **Low** · regression from R25-M17

- **Trigger:** `remaining_susceptibility_var(MultiHitThreshold(Erlang(25, 1.0)), 1e-12)`
- **Trace:** R(z) contains z^-(k-1), so R and R² overflow and the ratio is `NaN`. The correct value is about −3.9e-299, and the pre-R25 formula was finite. `Erlang(3, 1.0)` at H = 1e-104 fails the same way. A related older case is `Erlang(2, 1e-200)` at H = 1.0, which gives `NaN` instead of −1.
- **Fix:** multiply through by z^(k-1) for small z, and divide by θ one factor at a time.

### A-L5. `dwell_laplace` is `NaN` for a truncated exponential with a tiny scale
`src/laplace.jl:2384-2401` · **Low** · regression from R25-M49

- **Trigger:** `dwell_laplace(truncated(Exponential(1e-300), 0, 1e10), 1.0)`
- **Trace:** `Δ/θ` overflows, both log terms are `-Inf`, and their difference is `NaN`. The correct value is 1.0, as before Round 25.
- **Fix:** treat `isinf(λΔ)` as the untruncated case.

### A-L6. `LogNormal(μ, 0)` is treated as heavy-tailed instead of a point mass
`src/laplace.jl:2590-2592` and `2465-2467` · **Low** · missed twin of R25-H14

- **Trigger:** `euler_lotka_r(LogNormal(log(5.0), 0.0), 0.8)`
- **Trace:** this throws `DomainError` (2675-2676), while `Dirac(5.0)` gives about −0.0862. `dwell_laplace(LogNormal(log(5.0), 0.0), -0.1)` returns `Inf` instead of 1.6487.
- **Fix:** replace σ = 0 with `Dirac(exp(μ))` on entry.

### A-L7. `_safe_cdf(::Truncated)` cancels when the lower bound is far in the upper tail
`src/distributions.jl:1176-1189` · **Low** · regression from R25-M18

- **Trigger:** `Sellke._safe_cdf(truncated(Exponential(1.0), 27.0, nothing), 27.00001)`
- **Trace:** the truncated mass is 1.88e-12, just above the 1e-12 cut-off. Both CDFs round to the same Float64, so the result is 0.0. The correct value is 9.99995e-6, and the old `1 - s` was accurate here.
- **Fix:** when `c_lo >= 0.5`, difference the survival functions or keep `1 - s`.

### A-L8. Scaling by a reciprocal fails for subnormal maxima
`src/sensitivity.jl:68, 292` and `src/inference_ncp.jl:554` · **Low** · regression from R25-M37 and R25-M55

- **Trigger:** `sellke_sobol(prob, [:β => Uniform(0.5, 1.0)], _ -> 1e-310; n_samples = 16, bootstrap = 0)`
- **Trace:** `1.0 / y_scale` is `Inf` below about 5.6e-309, so the mean is non-finite and the variance and indices are `NaN`. Before Round 25 the mean was 1e-310 and the variance 0. `Sellke._mcmc_ess(repeat([1e-310, -1e-310], 4))` returns `NaN`, while the same chain at normal scale gives 8.0.
- **Fix:** divide by the maximum instead of multiplying by its reciprocal.

### A-L9. `dyT_dη` overflows where `dyT_dβ` was fixed
`src/gradients.jl:199` · **Low** · missed twin of R25-M40 (190-198)

- **Trigger:** `hybrid_saltation_sensitivity(0.0, 1e-100, 1e-200, 0.0, 1.0, 0.0, 1.0; y0 = 1e200, T = 1e201)`
- **Trace:** `dt_star_dη` overflows to `-Inf`, so `jump_vel * dt_star_dη` is `+Inf`. The correct value is 1e300.
- **Fix:** multiply `jump_vel` into the factors before forming the product.

### A-L10. Initial-age sampling throws for discrete dwell laws when `r*Δ` underflows
`src/distributions.jl:3881-3886` (also 3922 and 3966) · **Low** · missed twin of R25-M30, fixed only for `Dirac`

- **Trigger:** `Sellke._sample_euler_lotka_single(SellkeNoise(1, 1), DiscreteNonParametric([1e-100], [1.0]), 1e-300, UInt64(1), 0)`
- **Trace:** the only interval gets weight 0 and the function throws "zero or non-finite normalizing integral". The correct value is about 1.634e-101, which `Dirac(1e-100)` gives. `_integrate_exp_surv` returns 0.0 instead of 1e-100, so `@branch` arms with `GrowthAge` also throw (4125-4128).
- **Fix:** use the same small-product expansion when `r*Δ < 1e-8`.

### A-L11. The Weibull threshold hazard is `NaN` at shape 1 and infinite H
`src/laplace.jl:869` · **Low** · regression from R25-M23

- **Trigger:** `effective_hazard(MultiHitThreshold(Weibull(1.0, 2.0)), Inf)`
- **Trace:** `(α - 1) * (log(Hf) - log(θ))` is 0 times `Inf`, which is `NaN`. The correct value is 0.5, as before Round 25. A related older gap is that Gamma and Erlang return 0 at H = `Inf` instead of 1/θ (871-880).
- **Fix:** return `inv(θ)` when α is a non-Dual 1.

### A-L12. `build_ctmc_oracle` accepts rates whose row total overflows
`src/oracles.jl:54-95` (87-92) and `268-289` · **Low** · missed twin of R25-M44

- **Trigger:** SIR with S = 1, I = 2, γ = 1e308, then `ctmc_transient(o, 1e-309)`.
- **Trace:** the recovery propensity is 2e308, so `Q` contains `Inf` and `-Inf` and the constructor accepts it. The call then fails inside `exp` with a matrix error. The check at 412-414 covers only the network oracle.
- **Fix:** add the same finite-row-total check and `ArgumentError`.

### A-L13. The BigFloat fallback exponentiates a generator whose rows do not sum to zero
`src/oracles.jl:425-453` (used at 476-478 and 664-668) · **Low** · incomplete R25-M45

- **Trigger:** `kf, I --> J; kb, J --> I; γ, I --> R` with kf = kb = 1e20, γ = 1, one I, then `ctmc_transient(o, 1.0)`.
- **Trace:** the diagonal was already rounded in Float64, so the first row is `[-1e20, 1e20, 1.0]`. The result is about [0.5, 0.5, 0.5], total 1.5, with no error. The correct result is [0.303, 0.303, 0.393]. The fallback's own mass is never rechecked.
- **Fix:** rebuild the diagonal in BigFloat from the off-diagonal entries, and recheck the mass afterwards.

### A-L14. `ball_final_size_exact` precision covers P(Z = 1) but not larger sizes
`src/oracles.jl:804-813` · **Low** · incomplete R25-M46

- **Trigger:** `ball_final_size_exact(2, 1, 1e-100, 2.0, Dirac(1.0))`
- **Trace:** it picks 590 bits, so rounding noise in `1 - p0 - p1` is about 5e-178. The true P(Z = 2) is 7.5e-201, so the third entry is noise or 0. `bits = 1024` is enough to resolve it.
- **Fix:** `max(bits, min(4096, ceil(Int, min(n * -log2_prob, 1100)) + 256 + n))`, without the `< -64` gate.

### A-L15. Stage sums and rate estimates overflow although every step increment is finite
`src/experimental.jl:216-217`, `src/gradients.jl:1453-1456`, `src/laplace.jl:1796-1797` · **Low** · missed twins of R25-M42; all three throw rather than return wrong values

- **Trigger and trace:**
  - `Sellke.Experimental.dsa_survival_curve(DSASpec(5e307, 1.0, 1.0), [1e-309])` (qualify `DSASpec` with the same module): the RK4 stage sum is `Inf` at every halved step, so it throws "step size underflowed". The correct S is about 0.950.
  - `network_sir_message_passing([0. 0. 0.; 1e308 0. 0.; 0. 1e308 0.], zeros(3), [1], (0., 1e-309))`: `ceil(Int, Inf)` throws `InexactError`. The correct final infected count is about 0.0998.
  - `laplace_sellke_ode(HomogeneousSusceptibility(), 1e308, 1.0, (0.0, 1e-309); I0 = 1.0)`: the same `InexactError`, from `rate_est`. The correct final S is about 0.900.
- **Fix:** multiply each term by the step before summing.

## Non-Bug Performance & Cleanup Notes (Informational Only)

- `src/diagnostics.jl:1190-1194`: unreachable second `LogNormal` branch in `_logpdf_ad`; the branch at 1173 catches every case.
- `src/waning.jl:145-164`: `_waning_integral` has no callers in `src/`, `ext/` or `test/`.
- `src/waning.jl:54-57`: the two-term series has relative error up to 1.7e-9 near ωa = 1e-4, where `expm1` is already accurate.
- `src/tree.jl:194-206`: repeats `_fenwick_rebuild_total!`.
- `src/volterra_limits.jl:156-158`: `_has_discrete_atoms_dist` only forwards to `_dist_has_atoms`.
- `src/volterra_limits.jl:738-764`: allocates two `Dict`s per predictor-corrector pass.
- `src/volterra_limits.jl:718`: the comment claims O(h²), but inflow from one driven species to another is not added to `src_inflow` (871-873), so those chains are first order.
- `src/laplace.jl:1293`: `θp` is unused.
- `src/distributions.jl:1959-1960`: `elseif t_cap > 0.0` cannot be reached inside `if t_cap <= 0.0`.
- `src/lowrank_epn.jl`: `simulate_lowrank` with `mode = :single_threshold` is O(N²R).
- `src/deterministic.jl:66-76`: `@branch` specs leave `dists` empty, so pure-`@branch` models get `dwell_sub = -1`, not the 0 described at `src/noise.jl:1048`. Half their QMC dwell dimensions go unused.
- `src/noise.jl:652-658`: `_harmonic_threshold` sums k terms per call, so per-agent deterministic thresholds cost O(N²) in total.
- `src/solvers/hybrid.jl:2386-2457`: the R25-H4 overflow handling for CHV and thinning can never take effect. Heterogeneous susceptibility is rejected for both (4914-4920), and thresholds are rejected for thinning (4907-4909).
- `src/solvers/discrete.jl:2745, 2779`: `edge_step_hazard` and `edge_step_hazard_me` are parallel versions of one function. Keeping only the second would remove the cause of the donor-attribution half of A-M9.
- `test/test_review_v25_regressions.jl:230-281`: the R25-H4 and R25-H5 tests assert only the return code and finiteness, so they cannot catch errors like A-H3 or A-M9.
