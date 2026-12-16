# Round 20 audit: `Sellke.jl` at `ac4bfd8` (Claude Opus 5.5, shared diff + Slice A)

## Summary

**14 findings confirmed against the source, 0 Critical.** All but O20-M3 come from the Round 19 commit or are siblings it left unfixed. Fix O20-H1 and O20-M1 first: both are Round 19 regressions that return wrong numbers without an error.

| Severity | Count | IDs |
|---|---:|---|
| Critical | 0 | – |
| High | 1 | O20-H1 |
| Medium | 4 | O20-M1 to O20-M4 |
| Low | 8 | O20-L1 to O20-L8 |
| Doc | 1 | O20-D1 |

**Nothing was executed.** Julia was blocked in this session, so I read the source and worked out every expected value by hand. Please run the reproducers before accepting a finding. I changed no files.

**O20-M1 is not a blind vote.** A repo search showed me a few lines of the other two Round 20 reports: Codex's low-rank reproducer and the headline of Gemini's G20-M1 (underflow in `_balance_lowrank_factors`). I had already queued O20-M1 and then confirmed it from source. I left the underflow out.

**Slice A files with findings (5):**
- `src/convert.jl` (M2, M3, L1, L2)
- `ext/SellkeJumpProcessesExt.jl` and `ext/SellkePDMPExt.jl` (M2)
- `src/lowrank_epn.jl` (M1)
- `src/volterra_limits.jl` (L3)

**Slice A files audited and clean (11):** `ext/SellkeGraphsExt.jl`, `ext/SellkeOrdinaryDiffEqExt.jl`, `ext/SellkePhylodynamicsExt.jl`, `ext/SellkeQuadGKExt.jl`, `ext/SellkeReproductiveNumbersExt.jl`, `src/Sellke.jl`, `src/deterministic.jl`, `src/discrete_methods.jl`, `src/plotting.jl`, `src/tree.jl`, `src/waning.jl`.

## Shared Diff Audit (HEAD ac4bfd8)

Five shared-diff findings are in Slice A files and appear in the next section: O20-M1 (from R19-M13), O20-M2 (R19-H1), O20-L1 (R19-L1), O20-L2 (R19-L5) and O20-L3 (R19-M5). The rest are here.

### O20-H1 (High): boundary shortcuts silently drop ForwardDiff partials

**Sites**
- `src/laplace.jl:299` (`_log1p_ratio_safe`, zero numerator), called from 308, 334, 356, 397, 407, 421, 446, 480, 490, 510, 537, 584, 605, 626, 651, 709, 717
- `src/laplace.jl:354, 442, 533, 649`: NegativeBinomial at `p = 1`
- `src/laplace.jl:543, 545, 817, 818, 1034`: Binomial at `p = 0` or `1`
- `src/laplace.jl:564, 852, 1069`: DiscreteNonParametric, probability with zero primal
- `src/laplace.jl:854, 1071`: DiscreteNonParametric, partial of the smallest support value
- `src/diagnostics.jl:850`: `_log_incbeta_ad` at `b = 1`, reached from the NegativeBinomial tail at 1239

Lines 484–585 are `_survival_laplace_d2`, which only tests reach, so those sites matter less. The other `laplace.jl` sites are reached through exported functions.

**Mechanism.** Each shortcut compares only the primal with 0 or 1 and returns a constant. A `Dual` on the boundary keeps its value and loses its derivative.
- R15-H1 fixed this same bug for `InverseGaussianFrailty` (see the comment at `test/test_review_v15_regressions.jl:50-53`).
- Lines 299, 354, 442, 533, 564 and 649, and `diagnostics.jl:850`, are regressions.
- The other sites used to throw or give NaN and now return a wrong number.

| `ForwardDiff.derivative(...)` | Truth | Code |
|---|---:|---:|
| `H -> survival_laplace(GammaFrailty(2.0), H)` at 0 | −1 | 0 |
| `μ -> survival_laplace(DegreePGF(NegativeBinomial(2.0, 2.0/(2.0+μ))), 1.0)` at 0 | −0.632 | 0 |
| `p -> effective_hazard(DegreePGF(Binomial(3, p)), 1.0)` at 0 | 1.104 | 0 |
| `ε -> effective_hazard(DegreePGF(DiscreteNonParametric([1.0, 2.0], [1-ε, ε])), 1.0)` at 0 | 0.368 | 0 |
| `r -> Sellke._logccdf_ad(NegativeBinomial(r, 0.5), 0.0)` at 1 | 0.693 | 0 |

**Fix**
- Use `iszero(nf)` on line 299, and partial-aware tests (`p == one(p)`, `iszero(p)`) at the parameter boundaries.
- For Binomial, use forms that are finite at both ends, e.g. `n*p*x/(1-p+p*x)` for the hazard while `x = exp(-H) > 0`.
- For discrete weights, accumulate linearly in `p_i` instead of through `log(p_i)`, and drop the `dx_i == 0` shortcut.
- In `_log_incbeta_ad`, test `ap == 1.0` first, then `b == one(b)`.

### O20-M4 (Medium): censored discrete dwells still misjudge the atom at the horizon

**Site:** `src/diagnostics.jl:1768`, used at 1784, 1794, 1814 and 1816 (caller 2140-2143).

R19-H4 asked for inclusive survival only if an *atom* `a` satisfies `t_ent + a > t_end`. The code tests `τ_c` instead, and `_logccdf_ad(d, τ_c, 0.0)` then snaps to atoms within `8eps(|x|)` (657-712). The simulator fires an exit only if `t_ent + a <= t_end`.
- **`tspan = (100.0, 100.3)`, dwell `DiscreteNonParametric([0.3, 5.0], [0.5, 0.5])`:** atom 0.3 fires, but `τ_c = 0.29999999999999716`. A censored host scores log 1 instead of log 0.5, so the two outcomes sum to probability 1.5.
- **`tspan = (0.1, 0.3)`, atoms `[0.2, 5.0]`:** `0.1 + 0.2 > 0.3`, so atom 0.2 has not fired. `τ_c` snaps to 0.2 and scores log 0.5 instead of log 1.

**Fix.** For atoms within the time-scale tolerance of `τ_c`, count atom `a` as surviving only if `t_ent + a > t_end`. Otherwise use strict survival without snapping. The current test covers only `Poisson(2.0)` on `(0, 1)`.

### O20-L4 (Low): incomplete-beta continued fraction stops at 400 terms with no convergence check

**Site:** `src/diagnostics.jl:818`. Missed sibling of R19-H6, which gave the Poisson series (1198) a √a-scaled budget and made `_gamma_logq_ad` error if it does not converge.

Near the mean I estimate the truncation factor at `exp(-(4/3)·sqrt(q/a)·400^1.5)`. For p = 0.5 that is about 2e-5 at n = 1e6 and 0.34 at n = 1e8. Only the AD path is affected.

**Fix.** Scale the cap with `sqrt(max(a, b))` and error if not converged.

### O20-L5 (Low): wrong tail exponent for a reflected distribution inside a censored one

**Site:** `src/distributions.jl:2106`, new in this commit. `_safe_quantile` expects `e = -log(1-u)`. With `u = 1-q` that is `-logq`, but the code passes `-log(1-q)`.

```julia
d = 10.0 + (-1.0)*censored(5.0 + (-1.0)*Exponential(1.0), 0.0, 4.0)
Sellke._safe_quantile(d, 0.9; e = -log(0.1))   # 6.0; correct value, and the result without `e`, is 7.3026
```

The code returns the quantile at `1-u`, so ordinary random draws keep the right distribution. Stratified or QMC dwells and common-random-number coupling do not.

**Fix.** `e_back = -logq`.

### O20-L6 (Low): frailty formulas overflow for very large shape `k`

**Sites:** `src/laplace.jl:629` (`infectivity_laplace_deriv`), `688, 727` (`effective_hazard`), and `490, 509, 584` in the test-only `_survival_laplace_d2`. Regression from R19-M9, which fixed tiny `k`.

The first needs `k` above about 1e154; `effective_hazard` needs `mean * k` above 1.8e308.

```julia
infectivity_laplace_deriv(BivariateTraitLaplace(; sus_shape = 1e160), 1.0)   # -Inf; should be -0.368
effective_hazard(GammaFrailty(1e308; mean_a = 10.0), 1.0)                    # Inf; should be 10
```

**Fix.** Reorder the products, e.g. `(k*inv_d) * ((k+1)*inv_d)` and `mean_a * (k/(k + mean_a*H))`.

### O20-L7 (Low): `gaussian_noise_dim` reserves too few threshold groups

**Sites:** `src/inference_ncp.jl:116-119`. The older `:combined` branch at 114-115 has the same gap.

Round 19's `:by_role` → `:role` change activated a count that merges `@flow` infections with ordinary ones. `_build_driven_exit_groups` (`src/solvers/individual.jl:421-423`) gives each `@flow` reaction its own group.

Example: `β, S + I --> 2I` and `λ*V, S --> I`, with `β = 0` in the base problem.
- `n_groups_per_class` is 1; it was 2 before Round 19.
- After `remake` with `β > 0`, the flow group's thresholds have no coordinate. They silently come from the fixed fallback tape, or error if `strict`.

The NCP samplers avoid this through `_make_prior_ref_prob`; direct users of the exported function do not.

**Fix.** Count each flow-tagged reaction as its own group.

### O20-L8 (Low): `_safe_div` derivative rules are never used, and infinite means give NaN

**Sites:** `src/dsl.jl:13-24`, used at 1316-1320 (R19-M3).
- **Derivatives.** Lines 19-24 extend `Symbolics.derivative`, but Symbolics 7 looks rules up through `derivative_rule`.
  - `∂rate/∂w` stays an unevaluated `Differential`. Compiled, it yields a `Num` that cannot be stored in a `Vector{Float64}`.
  - Inside the package this needs all branch weights at 0 with exponential remaining exits. `build_ctmc_oracle(prob)` then throws, where the old formula differentiated to 0.
  - Symbolic differentiation of the returned Catalyst rates is affected generally.
- **Infinite means.** If one arm's mean overflows (e.g. `LogNormal(0.0, s)` with `s = 40`), `_safe_div(Inf, Inf)` is NaN and every arm's surrogate rate becomes NaN. It was 0 before. Sellke's own solvers sample the arms directly, and I did not trace whether the NaN reaches a converter.

**Fix.** Use `Symbolics.@register_derivative _safe_div(a, b) 1 _safe_div(1.0, b)` and `... 2 -_safe_div(_safe_div(a, b), b)`. Return 0 when the largest mean is infinite.

### O20-D1 (Doc): `survival_laplace` lost its docstring

**Site:** `src/laplace.jl:291-296`. `_log1p_ratio_safe` was inserted between the docstring and `survival_laplace` (307), so the public docstring now documents the private helper. Same class as R19-D1.

**Fix.** Move the helper above the docstring.

## Slice A Correctness Findings

### Critical
None.

### High
None in Slice A files (O20-H1 is in the shared diff).

### Medium

#### O20-M1: low-rank recoveries subtract the unbalanced loading

**Sites:** `src/lowrank_epn.jl:391, 422`. Regression from R19-M13.

`V` now accumulates the balanced `W_inf` (211, 253, 267, 373), but these two lines still subtract `lr.W_inf[j, r]`. Balancing is active when a column's two maxima differ by about 2^130 or more.
- **`W_sus ≫ W_inf`:** the subtraction does nothing. Recovered people keep transmitting until nobody is infected, so final size and `H` are wrong in both modes.
- **`W_inf ≫ W_sus`:** `V` drops to 0 and `_recompute_V!` happens to rescue it. This is the only case the R19 test covers.

```julia
lr  = LowRankContact(fill(2.0^100, 2, 1), fill(2.0^-100, 2, 1))   # every pairwise rate is 1
sol = simulate_lowrank(lr, [1, 2], Exponential(1.0), (0.0, 1e3))
ldexp(sol.H[1], 100)   # 2*maximum(sol.recovery_times); should be sum(sol.recovery_times)
```

**Fix.** Use `W_inf[j, r]` on both lines, as line 267 does.

#### O20-M2: `@flow` hazard validation is too strict, can be switched off, and is missing from two converters

R19-H1 is incomplete in three ways:
- **Too strict:** `src/convert.jl:1860`, called from 1908-1915. An accepted step throws if a multiplier is below −1e-12, far tighter than the default `abstol = 1e-6`. Rosenbrock23's stability function is negative for `λh < -2.414`. So R19-H1's own model (`@flow V(t) = 1.0 => -20.0*V`) under `solve(ODEProblem(prob), Rosenbrock23())` should reach roughly −1e-8 to −1e-7 and throw.
- **Switched off:** `src/convert.jl:1908`. Passing any `callback` to `ODEProblem(prob; ...)` drops the check, while the RHS (1898) still clamps negative rates to 0.
- **Missing:** `ext/SellkeJumpProcessesExt.jl:155-159` and `ext/SellkePDMPExt.jl:150-155` check only `t0` (111-125, 94-106). A truly negative flow such as `@flow V(t) = 1.0 => -1.0` is silently clamped. `ODEProblem` and `SellkeHybrid` (`src/solvers/hybrid.jl:2291-2294`) throw.

**Fix.** Tie the tolerance to the integrator's `abstol`/`reltol`, combine callbacks with `CallbackSet`, and check accepted states in both extensions.

#### O20-M3: the documented `FunctionMap()` route applies a full step on a shortened one

**Sites:** `src/convert.jl:2054-2065, 2095, 2196`. The route is recommended at `src/convert.jl:830, 834, 2305` and `vignettes/15_problem_converters.qmd:280`. Missed sibling of R14-M10, which fixed the native solver.

`_chain_binomial_step!` always uses the stored `cb.dt`. OrdinaryDiffEq shortens the last step, and any step before a `tstop`, to land on the stop time.
- **Example:** `γ, I --> ∅` with γ = 1, I₀ = 10⁶, `tspan = (0, 1.5)`, `dt = 1.0`. `FunctionMap()` gives E[I] = 10⁶e⁻² ≈ 135,335. `SellkeChainBinomial()` gives the correct 10⁶e⁻¹·⁵ ≈ 223,130.
- **`:probability` mode:** it runs a whole extra generation, which the native solver skips (2537-2541).
- **User-set step:** `solve(dprob, FunctionMap(); dt = 0.1)` applies full `cb.dt` hazards every 0.1.

**Fix.** Derive the actual step from the grid, e.g. `k = ceil((t - t0 - tol)/dt) - 1`, `h = t - (t0 + k*dt)`, and skip partial generations in `:probability` mode.

### Low

#### O20-L1: `DiscreteProblem(prob)` ignores non-PRNG noise

**Site:** `src/convert.jl:2365`. Missed sibling of R19-L1.

With QMC, Gaussian, deterministic or split noise, the converter seeds a plain `Xoshiro` from `_noise_seed`, silently dropping the supplied tape. `src/problem.jl:869` and `ext/SellkeJumpProcessesExt.jl:254` reject the same input.

**Fix.** Throw the same `ArgumentError` when `rng === nothing && !(prob.noise isa SellkeNoise)`. Pass `rng = cb_rng` at `src/problem.jl:872` so explicit `seed`/`rng` still work.

#### O20-L2: converters crash on very large Gamma shapes

**Site:** `src/convert.jl:213`. Same class as R19-L5.

`round(Int, kf)` runs before any range check, so shapes above about 9.2e18 raise `InexactError`. An example is `Sellke._is_exact_erlang(gamma_mean_cv(5.0, 1e-10))` (shape 1e20). This breaks `convertible_types`, `explain` and every converter, even with `approximate = :markov_surrogate`.

**Fix.** Check `isfinite(kf) && kf < 2.0^53` first.

#### O20-L3: Volterra routing loses an atom that falls on a step edge

**Sites:** `src/volterra_limits.jl:153-161` with `src/distributions.jl:1122-1147`. Missed sibling of R19-M5.

Survival at a step edge snaps `LocationScale` atoms within 16 eps, but the atom filter compares exactly. Take `LocationScale(0.0, 0.1, Poisson(3.0))` competing with `Exponential(1.0)`, `tspan = (0.0, 0.3)`, `dt = 0.1`. The step is 0.09999999999999999, so the atom at 0.1 leaves in step 1 but gets no routing weight. About 13.5% of the cohort goes to the wrong destination.

**Fix.** Snap the interval ends to nearby atoms with the same tolerance before filtering.

### Doc
None in Slice A files.

## Non-Bug Performance Observations

1. **`src/convert.jl:1908-1915`:** the validation callback runs on every step and never clears the discontinuity flag. That forces an extra RHS evaluation per step, and BDF solvers restart at order 1 every step. Call `SciMLBase.derivative_discontinuity!(integrator, false)` (formerly `u_modified!`) in the affect.
2. **`src/lowrank_epn.jl:247-259`:** when `W_inf ≫ W_sus`, `_recompute_V!` runs an O(N·R) pass after every recovery. The O20-M1 fix removes this.
3. **Still open from Round 19:** the per-step `Dict` at `src/volterra_limits.jl:630` and the per-step allocations at 1057 and 1127.
