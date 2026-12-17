## Summary

**19 findings: 0 Critical, 1 High, 7 Medium, 9 Low, 2 Doc.**

The High is a Round 22 regression. `simulate_correlated_traits` now returns its cumulative hazard `H` in the wrong units, 8 times too large for β = 2, N = 100. Trajectories and final sizes are still right.

**This was a static audit: no reproducer or test was run**, because this session's permissions blocked Julia. I checked each finding by reading the code in context and by hand or exact-integer arithmetic. Where it mattered, I also read the Julia 1.13.4 and Distributions 0.25.136 sources. Values marked ≈ are hand calculations, so run the reproducers before fixing. No files were changed.

By origin:
- **Regressions from `46d1c24` (7):** A-H1, A-M1, A-M2, A-M6, A-L1, A-D1, A-D2
- **Incomplete Round 22 fixes (10):** A-M3, A-M4, A-M7, A-L2 to A-L8
- **Pre-existing (2):** A-M5, A-L9

| Scope | Status |
|---|---|
| **HEAD diff (`46d1c24`)** | A-H1, A-M1, A-M2, A-M3, A-M4, A-M6, A-M7, A-L1, A-L2, A-L3, A-L4, A-L5, A-L6, A-L7, A-L8, A-D1, A-D2 |
| `ext/SellkeGraphsExt.jl` | CLEAN |
| `ext/SellkeJumpProcessesExt.jl` | A-L9 |
| `ext/SellkeOrdinaryDiffEqExt.jl` | CLEAN |
| `ext/SellkePDMPExt.jl` | CLEAN |
| `ext/SellkePhylodynamicsExt.jl` | CLEAN |
| `ext/SellkeQuadGKExt.jl` | CLEAN |
| `ext/SellkeReproductiveNumbersExt.jl` | CLEAN |
| `src/Sellke.jl` | CLEAN |
| `src/convert.jl` | A-M5, A-L3 |
| `src/deterministic.jl` | CLEAN |
| `src/discrete_methods.jl` | A-M4 |
| `src/lowrank_epn.jl` | A-H1, A-M1 |
| `src/plotting.jl` | CLEAN |
| `src/tree.jl` | A-L2 |
| `src/volterra_limits.jl` | A-L4 |
| `src/waning.jl` | A-L4 |

The remaining findings are in files outside Slice A that the commit touched:
- `src/distributions.jl`: A-M6, A-M7, A-L6, A-L7, A-L8, A-D1
- `src/sensitivity.jl`: A-M2, A-M4
- `src/laplace.jl`: A-M3
- `src/gradients.jl`: A-L1
- `src/inference_ncp.jl`: A-L5
- `src/experimental.jl`: A-D2

**Note for triangulation:** one of my searches returned a few lines of the Gemini v23 report, about its C-M6 on `auxiliary_path_gradient`. I did not open any other v23 report. C-M6 looks like a false positive. Its example, `k, S --> I, [only_use_rate = true]`, is rejected when the model is built, because `_check_boundary_vanishing!` (`src/adapter.jl:179-196`) requires every propensity to vanish at forbidden substrate counts.

## Findings

### Critical

None.

### High

#### A-H1: `simulate_correlated_traits` returns `H` in shifted units
**Location:** `src/lowrank_epn.jl:870-901`, `simulate_correlated_traits`. Regression from the R22-H7 fix.

**Reproducer**
```julia
tr  = DiscreteTraitMixture([1.0], [1.0], [1.0])
sol = simulate_correlated_traits(tr, 99, 1, 2.0, Dirac(1.0), (0.0, 1000.0))
fs  = final_size_correlated_traits(tr, 99, 1, 2.0, Dirac(1.0))
sol.H[1] / fs.total_hazard    # ≈ 8, should be ≈ 1
```

**Trace**
1. `frexp(2.0) = (0.5, 2)` and `frexp(100.0) = (0.78125, 7)`, so `m_ratio = 0.64` and `e_ratio = -5`. That gives `k_sus = fld(-5, 2) = -3` and `k_inf = -2`.
2. The weights become `W_sus = 0.125` and `W_inf = 0.16`. Their product is still β/N = 0.02, so infection times and final size are right.
3. `simulate_lowrank` accumulates `H` from `W_inf`, which is 8 times β/N. Line 614 undoes only its own `col_shifts`, which are 0 here.
4. `H[1]` is therefore the true hazard times `2^(-k_sus)`. The docstring (lines 851-852) promises `W_sus[i,1] = A_i` and `W_inf[j,1] = (β/N) * B_j`.

The factor depends on β, N and the largest traits, so it changes between parameter sets. No test checks `.H` on this path.

**Fix:** run `sol.H .= ldexp.(sol.H, k_sus)` before returning, with `k_sus = 0` in the `βf == 0.0` branch.

### Medium

#### A-M1: `draw_correlated_traits` reports correlation 1.0 for constant traits
**Location:** `src/lowrank_epn.jl:751-761`, `draw_correlated_traits`; also returned by `final_size_correlated_traits` (line 839). Regression from the R22-M3 fix.

**Reproducer:** `draw_correlated_traits(DiscreteTraitMixture([1.0], [1.0], [1.0]), 10).emp_corr` returns 1.0; expected 0.0.

**Trace**
1. `ma = sum(a / Nf for a in A)` left-folds ten copies of 0.1 and gives 0.9999999999999999.
2. `max_da` is then 1.1e-16 rather than 0, so the constant-trait guard is skipped. The same happens for `B`.
3. Every scaled deviation is 1.0, so `va_s = vb_s = cov_s = 10` and `corr = 1.0`.
4. The old `sum(A) / Nf` was exactly 1.0, which gave 0.0.

**Fix:** divide by the maximum before averaging and multiply back afterwards, as `_scaled_mean_se` does (`src/deterministic.jl:405-421`).

#### A-M2: `_summarize_counterfactual` reports zero uncertainty for non-finite data
**Location:** `src/sensitivity.jl:385-424`, `_summarize_counterfactual`. Regression from the R22-M12 fix.

**Reproducer:** `Sellke._summarize_counterfactual([1.0, 2.0, Inf], [1.0, 2.0, 3.0])` gives `mean_diff = -Inf`, `se_diff = 0.0`, `ci95_diff = (-Inf, -Inf)` and `vrf = Inf`. The old code gave NaN for the uncertainty.

**Trace**
1. For any non-finite input, line 387 returns `(mean, NaN, 0.0)`: the variance is NaN but the standard deviation is 0.0.
2. Line 403 computes `se = 0.0 / sqrt(M) = 0.0`, so the interval collapses to a point.
3. Lines 404 and 418 test `sd > 0.0`, so `corr = 0.0` and `vrf = Inf` (or 1.0 if both arms are non-finite).

This reaches users through `compare_interventions`, `retrospective_counterfactual` and `compare_couplings` whenever the summary can be `Inf` or `NaN`, such as a time to extinction. Finite values whose difference overflows also trigger it. R22-M5 fixed the same defect in `qmc_ensemble`.

**Fix:** return `(mean, NaN, NaN)` at line 387, and return NaN for `corr` and `vrf` when any standard deviation is NaN.

#### A-M3: The small-`I0` fix misses several susceptibility maps and the whole renewal solver
**Location:** `src/laplace.jl:1606-1617` (`laplace_sellke_ode`, inner `_surv_drop`) and `src/laplace.jl:1776-1777, 1783, 1789-1790, 1799, 1802` (`laplace_renewal_trajectory`). Incomplete R22-M10 fix.

**Reproducer**
```julia
laplace_sellke_ode(InverseGaussianFrailty(1.0), 2.0, 1.0, (0.0, 60.0); S0 = 1.0, I0 = 1e-18)
# S stays 1.0; expected S(60) ≈ 0.46
laplace_renewal_trajectory(HomogeneousSusceptibility(), 2.0, Exponential(1.0), (0.0, 60.0); I0 = 1e-18)
# S stays 1.0; expected S(60) ≈ 0.20
```

**Trace**
1. Maps without a closed form in `_surv_drop` fall through to line 1617, which subtracts `survival_laplace(m, h)` from `survival_laplace(m, 0)`. These are `InverseGaussianFrailty`, `MultiHitThreshold`, and `DegreePGF` over `NegativeBinomial`, `Geometric` or `DiscreteNonParametric`.
2. With `H` near 1e-18 both terms round to 1.0, so the drop is 0.
3. Prevalence then only decays, `H` never exceeds 2e-18, and no epidemic starts. The true growth rate is 1, with take-off near t ≈ 41.
4. `laplace_renewal_trajectory` uses `s0f * (1.0 - survival_laplace(m, H_cur))` for every map, so it fails even for the homogeneous one.

The Round 22 test covers only `HomogeneousSusceptibility` in the ODE solver.

**Fix:** add `expm1`-based drops for the missing maps and share the helpers between both solvers. Also make the convergence test on line 1783 relative instead of `1e-12 * max(1.0, H_next)`.

#### A-M4: Duplicate priors are still accepted by two functions
**Location:** `src/discrete_methods.jl:585-587` (`discrete_episode_mcmc`) and `src/sensitivity.jl:189-194` (`sellke_sobol`). Incomplete R22-H12 fix.

**Reproducer:** pass `[:β => Uniform(0, 1), :β => Uniform(0, 10)]` as the priors to either function. No error is raised.

**Trace**
1. The `allunique(p_names)` guard exists only at `src/inference_ncp.jl:809, 1031, 1479`.
2. Both functions call `remake(prob; p = ...)` with two `:β` pairs. `_merge_remake_params` (`src/problem.jl:113-125`) keeps the last one, so the first never reaches the model.
3. In `discrete_episode_mcmc`, the first `:β` column is sampled from its prior alone. The posterior summaries are keyed by name and keep only the last column.
4. In `sellke_sobol`, the first `:β` factor gets S1 ≈ ST ≈ 0 although β drives the output.

**Fix:** add the same guard to both functions.

#### A-M5: `solve(::DiscreteProblem, ::SellkeChainBinomial)` ignores callbacks and unknown keywords
**Location:** `src/convert.jl:2494-2510`, `SciMLBase.solve`; callbacks are stored at lines 2446-2448. Pre-existing.

**Reproducer**
```julia
dp = DiscreteProblem(prob; dt = 1.0)               # prob: any Markovian SIR SellkeProblem
cb = DiscreteCallback((u, t, i) -> t == 2.0, i -> (i.u[1] = 0))
solve(dp, SellkeChainBinomial(); callback = cb)    # runs as if cb were absent
```

**Trace**
1. The method accepts `kwargs...` but reads only `save_events`, `save_transmission_tree` and `maxevents`.
2. `callback`, `tstops` and misspelled names are dropped without an error.
3. A callback passed to `DiscreteProblem(prob; callback = cb)` is stored in a `CallbackSet`, but the stepping loop (lines 2607-2654) never consults callbacks.
4. The `SellkeProblem` entry point does reject these keywords (`src/problem.jl:745-753`).

**Fix:** throw `ArgumentError` for unknown keywords and for any user callback, passed or stored. The internal `init_cb` must still be allowed.

#### A-M6: `_snap_atom_t` does not snap a drifted time that already divides onto the atom
**Location:** `src/distributions.jl:710-717`, `_snap_atom_t`; it acts through `_affine_inv_snap` (lines 623-638) and `carry_conditional_residual` (lines 2103-2133). Regression from the R22-H9 fix.

**Reproducer**
```julia
d = 0.7 * Poisson(4.0)
carry_conditional_residual(d, Exponential(2.0), 1.0, prevfloat(3.5); u_carry = 0.5)  # ≈ 2.408
carry_conditional_residual(d, Exponential(2.0), 1.0, 3.5; u_carry = 0.5)             # ≈ 3.263
```
Both should be ≈ 3.263, because 3.5 is the atom at N = 5.

**Trace**
1. `prevfloat(3.5) / 0.7` rounds to exactly 5.0, so `u_raw` and `u_snap` are both 5.0.
2. Line 717 snaps only when they differ, so it returns the drifted time unchanged.
3. With `tol = 0`, `_affine_inv_snap` has been exact since Round 22. It sees that `0.7 * 5` is greater than `t` and returns `prevfloat(5.0)`.
4. The atom probability is therefore 0, and the survival used is P(N ≥ 5) = 0.371 instead of P(N ≥ 6) = 0.215.
5. The residual exponent is 0.704 instead of 1.132. Before Round 22, the 16-eps tolerance recognised the atom.

Solvers reach this through `_carry_dist_eval` (`src/solvers/hybrid.jl:3478-3490`), which recomputes the dwell as `raw_time - t_birth`. For birth times between 0.5 and 4.5, about a quarter of in-flight clocks at this atom drift down by one ULP.

**Fix:** compute `y = μ_ls + σ_ls * u_snap` and return it whenever `abs(y - t) <= tol` and the inner law has mass at `u_snap`.

#### A-M7: `_collect_discrete_atoms!` drops affine atoms that lie exactly on a bound
**Location:** `src/distributions.jl:1358-1367`, `_collect_discrete_atoms!`. Incomplete R22-H9 fix; the code itself is older.

**Reproducer**
```julia
surrogate_rates_competing(UnivariateDistribution[1.0 + 0.1 * Binomial(2, 0.5), Exponential(1.0)]).probs
# ≈ [0.279, 0.721]; expected ≈ [0.334, 0.666]
```

**Trace**
1. `t_cap` is the affine law's own maximum, 1.2.
2. `sub_cap = (1.2 - 1.0) / 0.1 = 1.9999999999999996`, and `floor` gives `k_cap = 1`.
3. The atom at 1.2 (mass 0.25) is never enumerated, so `probs[1]` is 0.2584 before normalising instead of 0.3337.
4. Normalising hides the missing mass. The first exit rate becomes 0.419 instead of 0.501.

Lower bounds fail the same way. With `AffineDistribution(-2.1, 0.3, DiscreteNonParametric([7.0, 8.0], [0.5, 0.5]))` against `Dirac(0.1)`, the atom at 0.0 is lost and the result is [0, 1] instead of [0.5, 0.5].

Users reach this through `approximate = :markov_surrogate` (`src/convert.jl:335, 369, 396, 446, 535`). `sample_conditional_residual` loses atoms the same way for truncated affine laws.

**Fix:** widen the inner bounds outward by about `16 * eps(max(abs(bound), abs(μ_ls))) / abs(σ_ls)`. One ULP is not enough, since the miss here is two. The forward check at lines 1369-1370 already removes any extra atoms.

### Low

#### A-L1: `auxiliary_path_gradient` returns zeros when a propensity is infinite
**Location:** `src/gradients.jl:798-850`, `auxiliary_path_gradient`. Regression from the R22-M12 fix.

**Reproducer:** take `k, A --> B` with A(0) = 2, k = 1e308 and tspan (0, 1). `auxiliary_path_gradient(prob, :k, u -> u[2])` returns value 0.0 and gradient 0.0. The old code gave value 2.0.

**Trace**
1. `k * A` overflows, so `r_max = Inf` and `scale_r = 1 / r_max = 0.0`.
2. `tot_s = Inf * 0.0 = NaN`, so `dt` and then `t` are NaN.
3. No segment is stored, no reaction is selected, and the `while t < t_end` loop ends silently.
4. `_run_split_coupled_ctmc` (lines 576-581) and `simulate_split_coupled` (`src/sensitivity.jl:960-963`) throw `DomainError` on the same input.

**Fix:** throw the same `DomainError` when an enabled reaction has a non-finite propensity. Disabled reactions can legitimately give NaN, as in the Round 16 extinction test.

#### A-L2: Fenwick donor sampling loses small weights after a much larger donor leaves
**Location:** `src/tree.jl:134-167`, `_fenwick_remove!` and `_fenwick_sample`. Incomplete R22-H4 fix.

**Reproducer (internal pool functions)**
- (a) Insert nodes 1 to 3 with weights `[1e16, 0.9, 1.1]`, remove node 1, then sample. Node 2 has probability 0 on that draw; expected 0.45.
- (b) Insert `[1e308, 1e308, 3e-11, 1e-11]` and remove nodes 1 and 2. Node 4 has probability 0; expected 0.25.

**Trace for (a)**
1. The spacing of doubles at 1e16 is 2, so adding 0.9 to `tree[2]` is lost, while adding 1.1 to `tree[4]` rounds up to 2.
2. After node 1 is removed, `tree[2] = 0` but the root is 2.0.
3. Every `u > 0` steps past slot 2. For `u <= 0.55` the result is node 3. For `u > 0.55` the search hits empty slot 4, rebuilds, and also returns node 3.

**Trace for (b)**
1. The large weights set `scale_exp = -1039`, so node 4 is stored as 0.
2. After both large donors leave, the rebuilt total is 5e-324. That is above 0, so the rescale from `raw_weights` never runs.

**Fix:** when the remaining total falls below a small fraction (say 2^-20) of the total before removal, rebuild the tree. Rescale from `raw_weights` as well if `scale_exp != 0`.

#### A-L3: `approximate = :erlang` accepts infinite rates and picks wrong stage counts at extreme scales
**Location:** `src/convert.jl:231-248`, `_moment_matched_erlang`, used at lines 357-367 and 501-532; also `_dist_var_safe` (`src/distributions.jl:3147-3149`). Incomplete R22-M6 fix.

**Reproducer:** `ODEProblem(prob; approximate = :erlang)` with an `Exponential(1e-320)` dwell builds without error, and its right-hand side evaluates to NaN.

**Trace**
1. `1 / 1e-320` overflows, so neither `_is_finite_exp` nor `_is_exact_erlang` accepts the law.
2. The variance θ² underflows to 0.0, so `k = 50` and `rate = 50 / 1e-320 = Inf`.
3. The `:erlang` branches have no finite-rate check, although every `:markov_surrogate` branch does. The ODE then computes `Inf * 0.0`.
4. The same raw variance gives wrong stage counts at finite rates. `Weibull(0.5, 1e-170)` gets 50 stages instead of 1, and `Uniform(0.9e200, 1.1e200)` gets 1 instead of 50.

**Fix:** compute the coefficient of variation in a scale-free way, and throw the same `ArgumentError` on non-finite rates.

#### A-L4: Product grids remain next to the new `range` grids
**Location:** `src/waning.jl:951, 973, 975` (`waning_flln`) and `src/volterra_limits.jl:290-291, 431, 434` (`_build_auto_volterra_kernel`). Incomplete Round 22 grid fix.

**Reproducer:** `waning_flln(β, Dirac(0.9), curve, (0.0, 30.0); dt = 0.3)`.

**Trace**
1. `h = 0.3`, and `3 * h = 0.8999999999999999`, which is below 0.9.
2. `S_init[4]` is 1 instead of 0, so the initial cohort infects for four steps (1.2 time units) instead of three (0.9). That is 33% too much hazard from `I0`.
3. In the Volterra kernels, survival now uses `range` grids (lines 335-336), but infectivity is still evaluated at `d * h` and `(d - 0.5) * h`. An `@infectivity` cutoff at 0.9 with h = 0.3 therefore takes effect one node late.

`laplace_renewal_trajectory` has the same pattern (`src/laplace.jl:1714, 1731-1734`).

**Fix:** evaluate all of these on the shared `range` grid.

#### A-L5: `_to_unconstrained` overflows on very wide finite priors
**Location:** `src/inference_ncp.jl:625-631`, `_to_unconstrained`. Incomplete R22-H12 fix.

**Reproducer:** `Sellke._to_unconstrained(Sellke._make_bijection(Uniform(-1e308, 1e308)), 9e307)` returns `Inf`; expected log(19) ≈ 2.944.

**Trace**
1. `dx_lo = 9e307 + 1e308` overflows, so the log-odds are infinite. The inverse, `_from_unconstrained`, already handles such spans.
2. In `ncp_smc` (lines 1086-1152), prior draws with an infinite coordinate fail the `ok_p` check and are redrawn.
3. With the prior `truncated(Normal(0, 1e308), -1e308, 1e308)`, this silently removes |x| > 7.98e307, about 16% of the prior mass.

**Fix:** when the span overflows, halve both terms before subtracting. The factor cancels in the difference of logs.

#### A-L6: `_affine_inv_snap` leaves the order inverted when division rounds past an atom
**Location:** `src/distributions.jl:591-610`, `_match_or_order` inside `_affine_inv_snap`. Incomplete R22-H9 fix.

**Reproducer**
```julia
d0 = AffineDistribution(-2.0, 0.3, DiscreteNonParametric([7.0, 10.0], [0.5, 0.5]))
Sellke._safe_cdf(d0, 0.1)    # 0.5; expected 0.0, since the first atom is at 0.10000000000000009
dc = censored(d0; lower = 0.1)
sum(Sellke._atom_prob_comp(dc, t) for t in (0.1, 0.10000000000000009, 1.0))    # 1.5; expected 1.0
```

**Trace**
1. `(0.1 + 2.0) / 0.3` rounds to 7.000000000000001, just past the atom at 7.
2. The forward image of 7 is 0.10000000000000009, so 0.1 actually lies before the atom.
3. `_match_or_order` corrects the order only when `u == a` (line 600). Here `u > a`, so `u` is returned unchanged and the atom counts as passed.
4. The integer-lattice branch (lines 624-638) handles this case with `u >= kr` and `u <= kr`.

**Fix:** apply the same directional tests to the atom nearest `u`.

#### A-L7: `surrogate_rates_competing` drops heavy Pareto tails
**Location:** `src/distributions.jl:1722-1757`, `surrogate_rates_competing`. Incomplete R22-H10 fix.

**Reproducer:** `surrogate_rates_competing([Pareto(0.505), Pareto(0.505)]).mean_min` gives ≈ 43.1; the exact value is 101.

**Trace**
1. The shapes sum to 1.01, so the mean is finite: 1 + 1/0.01 = 101.
2. The last knot is `t_hi` ≈ 10^23.76, where joint survival is 1e-24.
3. The tail integral runs only when `tail_surv > 1e-15`, so it is skipped. The missing part is ≈ 57.9.
4. The surrogate rates come out about 2.3 times too high.

The opposite error also occurs. The probe at lines 1734-1742 returns `Inf` for shape sums in (1, 1.003], such as `[Pareto(1.002), Dirac(Inf)]`, whose exact mean is 501.

**Fix:** when the shape sum is finite and above 1, add `t_hi * tail_surv / (alpha_sum - 1)` whatever the size of `tail_surv`, and skip the probe. This is exact for plain Pareto clocks. Count never-firing clocks such as `Dirac(Inf)` as shape 0, so they do not make the sum infinite.

#### A-L8: Atoms in far-lower-tail truncation windows are lost
**Location:** `src/distributions.jl:1408-1421` (`_collect_discrete_atoms!`) and `src/distributions.jl:1186-1199` (`_atom_prob_comp`). Incomplete R22-H11 fix.

**Reproducer**
```julia
surrogate_rates_competing(UnivariateDistribution[truncated(Poisson(100.0), 0, 10), Exponential(100.0)]).probs
# [0.0, 1.0]; expected ≈ [0.906, 0.094]
Sellke._atom_prob_comp(truncated(Poisson(1000.0), 0, 2), 2.0)    # 0.0; expected ≈ 0.998
```

**Trace**
1. The truncated branch calls the collector on the untruncated `Poisson(100)` with a cap of 10.
2. Enumeration starts at `quantile(d, 1e-15) - 1` ≈ 31, which is above the cap, so no atom is collected.
3. `probs[1]` stays 0, and normalising gives the exponential clock all the probability.
4. In the second call, the untruncated pmf at 2 underflows to 0. Line 1192 returns before the log-space normalisation is reached.

**Fix:** start from the window's lower bound when the quantile start exceeds the cap. Normalise atom masses in log space, as `_bounded_discrete_trunc_logccdf` does.

#### A-L9: The JumpProcesses `solve` silently drops five Sellke keywords
**Location:** `ext/SellkeJumpProcessesExt.jl:265-268, 309-312`, `SciMLBase.solve`. Pre-existing.

**Reproducer**
```julia
rn = @sellke_network begin
    β, S + I --> 2I
    ~ Gamma(3.0, 1.0), I --> R
end
prob = SellkeProblem(rn, [:S => 100, :I => 5, :R => 0], (0.0, 50.0), [:β => 0.01])
solve(prob, SortingDirect(); expand_erlang = true, initial_condition = :equilibrium)
```
This runs without error, with every founder in the first Erlang stage, as if `:fresh` had been requested.

**Trace**
1. The loop at lines 309-312 skips every name in `sellke_only_kws`.
2. Most of those names are rejected or used earlier. `initial_condition`, `equivalence`, `exit_grouping`, `counter_species` and `allow_shed_species` are not, so they vanish.
3. Asking for the same thing through `remake(prob; initial_condition = :equilibrium)` throws (`src/convert.jl:1046-1047`).
4. Native solvers also reject the keyword (`src/problem.jl:745-748`).

**Fix:** throw `ArgumentError` for these five keywords and point the user to `remake`.

### Doc

#### A-D1: The `_sample_autonomous_hop_int` docstring is attached to the wrong function
**Location:** `src/distributions.jl:1915-1941`, `_div_total_rate` and `_sample_autonomous_hop_int`. Regression.

**Reproducer:** `?Sellke._div_total_rate` shows the hop sampler's documentation.

**Trace:** Round 22 inserted `_div_total_rate` (line 1922) between the docstring and `_sample_autonomous_hop_int` (line 1941), leaving the sampler undocumented.

**Fix:** move `_div_total_rate` above the docstring.

#### A-D2: The exported `dsa_survival_curve` has lost its docstring
**Location:** `src/experimental.jl:165-173, 268-272`, `dsa_survival_curve`. Regression.

**Reproducer:** `?dsa_survival_curve` finds no documentation.

**Trace:** the docstring now precedes the internal `_dsa_survival_curve_internal` (line 173), and the public wrapper at line 268 has none.

**Fix:** move the docstring to the wrapper.
