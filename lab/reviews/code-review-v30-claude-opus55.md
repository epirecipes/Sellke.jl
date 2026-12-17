# Round 30 audit: Slice C and shared diff `d25b42c`

## 1. Executive Summary

**Nothing here has been executed.** Julia was blocked in this session, so every counterexample is a hand trace from the repo source and the pinned dependency sources. Run the counterexamples before merging fixes.

| Critical | High | Medium | Low | Doc | Total |
|---|---|---|---|---|---|
| 0 | 4 | 3 | 7 | 0 | 14 |

**Regressions introduced by `d25b42c`:** C-H1, C-H3, C-M1, C-L1.

**CLEAN Slice C files (6):**
- `src/observations.jl`
- `src/oracles.jl` (affected only through C-M3)
- `src/rare_events.jl` (affected only through C-H2)
- `src/noise.jl`
- `src/sensitivity.jl`
- `src/experimental.jl`

**Files with findings (5):**

| File | Findings |
|---|---|
| `src/distributions.jl` | C-H2, C-H4, C-L4, C-L7 |
| `src/diagnostics.jl` | C-H2, C-H3, C-H4, C-L3, C-L4 |
| `src/laplace.jl` | C-H2, C-M1, C-M2, C-M3, C-L2, C-L5 |
| `src/gradients.jl` | C-L6 |
| `src/inference_ncp.jl` | C-L1 |

C-H1 is outside Slice C, in `src/solvers/`, and comes from the shared diff.

**`d25b42c` checklist (all hunks read):**

| Item | Verdict |
|---|---|
| `enter_time` founder priority | Correct in the continuous solvers; breaks the discrete ones (C-H1) |
| `_gamma_logq_ad` | C-L3, C-L4 |
| `_safe_inv_ad` | Helper correct; three sites not converted (C-L2) |
| `_safe_mean_sd` | C-L1 |
| `_ball_laplace_bigfloat(LocationScale)` | Correct; the fault is in its callee (C-M3) |
| `_signed_log_add`, `_saltation_dη_scaled` | Correct; C-L6 is upstream of them |
| `_log_affine_mean_ad`, `_stirling_log_poisson_pdf_ad`, `_log_dwell_lr` | No defect found |
| `_step_chv!`, `_fs_pressure_reaches_het`, `_run_hybrid_loop!` drain and `AnalyticInversion` probe | No defect found |
| `MultiLayer`/`Households` zero hazard and underflowed `Q[i]`, `_waning_adapt_gl4` | No defect found |

## 2. Findings

### Critical

None.

### High

#### C-H1: Discrete network and household solvers drop autonomous exits in a partial final step
- **Where:** `src/solvers/network.jl:44-45`. Ten callers in `src/solvers/discrete.jl`: 3314, 3383, 3831, 3896, 4019, 4482, 4613, 4901, 4975, 5033. Consumers at 3845-3850 and 4866-4871.
- **`d25b42c`:** introduced.
- **Code:**
```julia
# network.jl:44-45 (new): the 9th positional argument is now enter_time
_NetAutoEvent(time::Float64, seq::Int, node::Int, src_u::Int, dest_v::Int, rx_idx::Int, hop_step::Int, infectivity::Float64, enter_time::Float64 = -Inf) =
    _NetAutoEvent(time, seq, node, src_u, dest_v, rx_idx, hop_step, infectivity, time, enter_time)

# discrete.jl:3831 (unchanged): still passes the unquantised exit time 9th
push!(pending_auto_events, _NetAutoEvent(t_next + τ_d, ev_seq, i_star, dest, u_next, rx_next, 1, ι_new, t_next + τ_raw))

# discrete.jl:3845-3848
if is_partial_final_net && ev.time > t_next + tol_t_net
    if !(ev.raw_time <= t_end + tol_t_net)
        push!(deferred_partial_net::Vector{_NetAutoEvent}, ev)
        continue
```
- **Mechanism:** a 9-argument call used to be the default constructor, with `raw_time` last. Now `raw_time` silently becomes the quantised `time`, so every event that reaches the inner check is deferred.
- **Trace:**
  - Take `I → R ~ Dirac(2.2)`, `dt = 1.0`, `tspan = (0.0, 2.5)`, `contact = complete_network(2)` or `Households`.
  - The raw exit is 2.2, quantised to 3.0. The last step ends at 2.5.
  - The check needs `raw_time = 2.2 <= 2.5`, but it sees 3.0 and defers. The run ends with I=1, R=0.
  - The well-mixed path (`discrete.jl:1957-1960`) correctly gives R=1.
- **Scope:** this hits the default `:exp_survival` mode whenever the horizon is not a multiple of `dt`. Markov exits get probability 0 in the last step instead of `1 - exp(-γ·step_dt)`. Existing partial-step tests are all well-mixed.
- **Fix:** pass both values at the ten sites (`..., ι_new, t_next + τ_raw, t_next)`), or make `enter_time` a keyword. Add a structured version of the R14-M10 test.

#### C-H2: Gamma/Erlang `logccdf` throws in the far tail for shape > 51
- **Where:** `src/distributions.jl:1470`, `src/diagnostics.jl:1410-1412`, `src/laplace.jl:994-996`.
- **`d25b42c`:** pre-existing. The line directly above the `laplace.jl` site was edited.
- **Code:**
```julia
return Float64(Distributions.logccdf(d, t))                  # distributions.jl:1470
return Distributions.logccdf(d, xp)                          # diagnostics.jl:1411
convert(T, Float64(Distributions.logccdf(d, Hp))) :          # laplace.jl:995
```
- **Dependency chain:**
  - StatsFuns `gamma.jl:75-76` switches to `loggamma(k, xdθ) - loggamma(k)` once the survival drops below `floatmin`.
  - SpecialFunctions `gamma_inc.jl:1195` then calls `expintx(1 - a, x)`.
  - `expint.jl:399-400` throws `ArgumentError("Unsupported order |ν| > 50 off the positive real axis")`. With ν = 1−k, that is every k > 51.
- **Counterexamples:**

| Call | Actual | Expected |
|---|---|---|
| `Sellke._safe_logccdf(Gamma(100.0, 1.0), 1200.0)` | `ArgumentError` | ≈ −857.13 |
| `effective_hazard(MultiHitThreshold(Gamma(100.0, 1.0)), 1200.0)` | `ArgumentError` | ≈ 0.9176 |
| `laplace_sellke_ode(MultiHitThreshold(Gamma(100.0, 0.01)), 12.0, 1.0, (0.0, 30.0); S0=0.9, I0=0.1)` | throws once H passes ≈10.4 | completes, H → 12 |

- **Most natural trigger:** `to_volterra_flln`, `to_volterra_fclt` or `waning_flln` with dwell `Gamma(100.0, 0.05)` (mean 5, sd 0.5) over `(0.0, 60.0)`. Past a lag of about 54 the survival is exactly 0.0, so `_dist_interval_mass` reaches `src/volterra_limits.jl:131` and throws every time.
- **Same root cause:** the Poisson lower tail, because `poislogcdf` calls `gammalogccdf`. It is unguarded at `distributions.jl:956` and rethrown at `diagnostics.jl:940-945`.
- **Fix:** add a Gamma/Erlang branch to `_safe_logccdf` that returns `_gamma_logq_ad(k, t/θ)` when k > 50 and the survival is below `floatmin`. Route the other two sites through it.

#### C-H3: `_is_atom_at_ad(Censored)` throws `MethodError` for Dual parameters
- **Where:** `src/diagnostics.jl:810-815`.
- **`d25b42c`:** introduced (R29-M9 fix).
- **Code:**
```julia
if isfinite(lo) && abs(xp - lo) <= tol_lo
    return _safe_cdf(d.uncensored, lo) > 0.0
end
if isfinite(hi) && abs(xp - hi) <= tol_hi
    return _safe_ccdf(d.uncensored, hi) > 0.0 || _surv_inclusive_comp(d.uncensored, hi) > 0.0
end
```
- **Mechanism:** these helpers end in `Float64(Distributions.ccdf(d, t))`, and ForwardDiff defines no `Float64(::Dual)`. The repo's test duals define `Base.Float64`, which hides this in the suite.
- **Counterexample:** `Sellke._logpdf_ad(0.5 + censored(Exponential(ForwardDiff.Dual(1.0, 1.0)), nothing, 5.0), 5.5, 1e-12)`. It was `Dual(-5.0, 5.0)` before the commit and is now a `MethodError`.
- **Reach:** gradients of `loglikelihood_sellke_path` for a shifted or mixture dwell with a capped component, whenever an exit lands on the cap.
- **Fix:** test `isfinite(_primal_f64(_logcdf_inclusive_ad(d.uncensored, lo, 0.0)))` and `isfinite(_primal_f64(_logsurv_ge_ad(d.uncensored, hi, 0.0)))`.

#### C-H4: `_dist_has_atoms` and `_atom_prob_comp` crash on Dual parameters from AD callers
- **Where:** `src/distributions.jl:1609-1612`, also 1601 and 591. AD callers: `src/diagnostics.jl:831, 905, 908, 1284, 1328`.
- **`d25b42c`:** pre-existing.
- **Code:**
```julia
elseif d isa LogNormal
    return Float64(d.σ) == 0.0
elseif d isa Distributions.LocationScale
    return Float64(d.σ) == 0.0 || _dist_has_atoms(d.ρ)
```
- **Counterexamples (all `MethodError`):**
  - `Sellke._logccdf_ad(2.0 + LogNormal(Dual(1.0, 1.0), 0.5), 10.0, 0.0)`. `LogNormal` promotes both parameters, so ∂/∂μ alone crashes. Any right-censored occupant reaches this through `diagnostics.jl:2238`.
  - `Sellke._logpdf_ad(censored(LogNormal(Dual(1.0, 1.0), 0.5), nothing, 30.0), 10.0, 0.0)`. Every interior exit of a capped LogNormal dwell hits this.
  - `Sellke._logccdf_ad(1.0 + Poisson(Dual(3.0, 1.0)), 5.0, 0.0)`, through line 1601.
- **Fix:** use `_primal_f64` in place of `Float64` at these sites.

### Medium

#### C-M1: `survival_laplace` returns NaN partials at `H = 0` for shape < 1
- **Where:** `src/laplace.jl:503-504` (Gamma) and `519-520` (Weibull).
- **`d25b42c`:** introduced (R29-L3 fix).
- **Code:**
```julia
elseif αp < 1.0 && !(Hf isa AbstractFloat)
    return convert(T, one(T) - (convert(T, Hf) / convert(T, _primal_f64(θ)))^convert(T, αp))
```
- **Mechanism:** ForwardDiff's `Dual^Dual` multiplies the base partial by `α·0^(α-1) = Inf`. A zero partial becomes `0 * Inf = NaN`.
- **Counterexamples:**
  - `survival_laplace(MultiHitThreshold(Gamma(0.5, 1.0)), Dual(0.0, 0.0))` gives `Dual(1.0, NaN)`; it was `Dual(1.0, 0.0)`. An AD loop that starts from `H = zero(T)` hits this.
  - `ForwardDiff.gradient(p -> survival_laplace(MultiHitThreshold(Gamma(0.5, p[2])), p[1]), [0.0, 2.0])` gives `[-Inf, NaN]`; expected `[-Inf, 0.0]`.
- **Fix:** return `one(T)` when `iszero(Hf)`. For mixed gradients, set `-Inf` only in slots where H's partial is positive and 0 elsewhere.

#### C-M2: `MultiHitThreshold` has no `H = 0` guard on its generic paths
- **Where:** `src/laplace.jl:529` and `633-634`.
- **`d25b42c`:** pre-existing. Missed sibling of R29-L3, which changed only the Gamma and Weibull branches.
- **Code:**
```julia
return convert(T, Distributions.ccdf(m.dist, Hf))            # line 529

survival_laplace_deriv(m::MultiHitThreshold, H::Real) =
    _primal_f64(H) < 0.0 ? zero(float(H)) : -Distributions.pdf(m.dist, H)
```
- **Counterexamples:**
  - `ForwardDiff.derivative(H -> survival_laplace(MultiHitThreshold(LogNormal(0.0, 1.0)), H), 0.0)` gives NaN; expected 0. `log(Dual(0, 1))` is `Dual(-Inf, Inf)`, and `erfc` then forms `0 * Inf`.
  - `ForwardDiff.gradient(p -> survival_laplace(MultiHitThreshold(LogNormal(p[1], p[2])), 0.0), [0.0, 1.0])` gives `[NaN, NaN]`; expected `[0, 0]`.
  - `ForwardDiff.derivative(H -> survival_laplace_deriv(MultiHitThreshold(Gamma(2.0, 1.0)), H), 0.0)` gives NaN; expected −1. Here `gammalogpdf` evaluates `xlogy(k-1, 0)`.
- **Fix:** handle `Hp == 0.0` before both fallbacks.
  - LogNormal: survival 1, derivative 0.
  - Gamma derivative: 0 for α > 2, `-H/θ²` for α = 2, `-(1/θ)(1 - H/θ)` for α = 1, and `-Inf` for other α < 2 only where the true limit diverges (α < 1 in value, 1 < α < 2 in slope).

#### C-M3: `dwell_laplace(LocationScale)` returns `Inf` when one factor is subnormal
- **Where:** `src/laplace.jl:2487-2496`.
- **`d25b42c`:** touched. The R29-H16/M11 fix is incomplete.
- **Code:**
```julia
pref = exp(-sf * μ_ls)
...
if (pref == 0.0 && isinf(inner)) || (isinf(pref) && inner == 0.0)
    return _dwell_laplace_generic(d, sf)
end
return pref * inner
```
- **Mechanism:** for `|s·μ|` between about 709.8 and 745.1, one factor is `Inf` and the other is subnormal but nonzero. The guard misses that case.
- **Counterexamples:**
  - `dwell_laplace(LocationScale(-720.0, 1.0, Uniform(720.0, 721.0)), 1.0)` gives `Inf`; true value 0.632.
  - The mirror case `Distributions.AffineDistribution(720.0, -1.0, Uniform(719.0, 720.0))` at `s = 1` also gives `Inf`.
  - `ball_final_size_exact(1, 1, 0.145, 1.0, LocationScale(-5000.0, 1.0, Uniform(5000.0, 5001.0)))` throws "numerical instability" instead of returning P(Z=0) ≈ 0.931.
- **Fix:** use the generic path unless both factors are finite and at least `floatmin(Float64)`.

### Low

#### C-L1: `_safe_mean_sd` returns `Inf` for subnormal spread
- **Where:** `src/inference_ncp.jl:605-611`.
- **`d25b42c`:** introduced (R29-L7 fix).
- **Code:** `inv_m = inv(max_d)`, then `r = (Float64(x) - μ) * inv_m`.
- **Trace:** `inv` overflows below about 5.6e-309. `_safe_mean_sd([0.0, 1e-310])` gives sd = `Inf`; expected 7.07e-311. The old code gave 0.0.
- **Fix:** divide directly: `r = (Float64(x) - μ) / max_d`.

#### C-L2: Three `inv(θ)` sites were not converted to `_safe_inv_ad`
- **Where:** `src/laplace.jl:908`, `917`, `925`.
- **`d25b42c`:** pre-existing; missed siblings of R29-H4.
- **Code:** `return convert(T, inv(Distributions.scale(d)))` (908) and `return convert(T, inv(θT))` (917, 925).
- **Trace:** `effective_hazard(MultiHitThreshold(Weibull(1.0, 1e-200)), Dual(0.0, 1.0))` gives `Dual(1e200, NaN)`; expected `Dual(1e200, 0.0)`.
- **Fix:** use `_safe_inv_ad` at all three.

#### C-L3: A large derivative is dropped when `H/θ` underflows with `H > 0`
- **Where:** `src/diagnostics.jl:537-539`.
- **`d25b42c`:** touched. The result was NaN before and is now a silent 0.
- **Code:**
```julia
if z_primal == 0.0
    return a_primal == 1.0 ? -zz : zero(T)
end
```
- **Trace:** `survival_laplace(MultiHitThreshold(Gamma(0.5, 1e30)), Dual(1e-300, 1.0))` has derivative 0; the true value is ≈ −5.6e134.
- **Fix:** in `survival_laplace`, when z underflows with H > 0 and α < 1, return `1 - exp(α*(log H - log θ) - loggamma(α + 1))`.

#### C-L4: Subnormal `H` gives NaN parameter gradients
- **Where:** `src/diagnostics.jl:652` (also 620) and `src/distributions.jl:1125`.
- **`d25b42c`:** pre-existing.
- **Code:** `log_pref = -zz + aa * log(zz) - SpecialFunctions.loggamma(aa)` and `return log(x) - log(ref)`.
- **Trace:** for `log(Dual(1e-310, 0.0))`, `inv(1e-310) = Inf` and `Inf * 0.0 = NaN`. So `survival_laplace(MultiHitThreshold(Gamma(Dual(2.0, 1.0), 1.0)), 1e-310)` has a NaN partial; expected 0.
- **Fix:** rescale subnormal arguments by an exact power of two before `log`, then subtract the offset.

#### C-L5: `diagnose_frailty_vs_multihit` depends on the units of `H`
- **Where:** `src/laplace.jl:3041-3042`.
- **`d25b42c`:** pre-existing.
- **Code:** `scale_h = max(1.0, abs(ym)) / max(1e-12, H_mid[end] - H_mid[1])`
- **Trace:** for `Gamma(3, 1e4)` survival on `H = 0:2000:60000`, the tolerance is ≈1.7e-8 but the largest slope is ≈2e-9. The result is `:homogeneous`. The same curve at θ = 1 on `0:0.2:6` is correctly `:multihit_violation`.
- **Fix:** replace the unit floor with a data-derived scale such as `maximum(abs, heff)`.

#### C-L6: `hybrid_saltation_sensitivity` misses the crossing when `η·a` overflows
- **Where:** `src/gradients.jl:182`, used at 203 and 215-216.
- **`d25b42c`:** pre-existing.
- **Code:** `k = ηf * af`, later `t_star = u / k`.
- **Trace:** `hybrid_saltation_sensitivity(1e160, 0.0, 1.0, 1e160, 1.0, 0.0, 1.0; y0=0.0, T=2.0)` forms `Inf/Inf = NaN`. It returns `crossed = false` and `y_T = 2e160`. The true crossing is at t* ≈ 7e-318, with `y_T ≈ 0`.
- **Fix:** carry `log|k| = log|η| + log|a|` and compute `t_star = exp(log(abs(u)) - log|k|)`.

#### C-L7: The `AgeDensity(f)` table cache goes stale when `f` reads mutable state
- **Where:** `src/distributions.jl:4326-4328`, with the cache at 3836-3848.
- **`d25b42c`:** pre-existing; missed sibling of R15-L13, which covered only redefinition of `f`.
- **Code:** `cache_key = (:age_fn, ic.source, ic.max_age, s_hint, Base.get_world_counter())`
- **Trace:** set `θ = Ref(1.0)` and `ic = AgeDensity(a -> exp(-a/θ[]); max_age = 50.0)`, then solve. Set `θ[] = 10.0` and solve again. The closure is the same object and the world counter has not moved, so the second solve still draws ages with mean 1 instead of about 10.
- **Fix:** build the table once per solve for user callables instead of caching it globally.

### Doc

None.

## 3. Optional Non-Bug Performance / Code-Quality Notes

- **`src/noise.jl:652-658`:** `_harmonic_threshold(k, S0)` re-sums k terms for each agent (called at 895 and 897), so `:harmonic` thresholds cost O(S0²) overall. A cached prefix sum makes it O(S0).
- **`src/diagnostics.jl:1350-1351`, `1502-1503`, `1680-1681`:** the `MixtureModel` branches collect terms in `Any[]`, which boxes on every path-likelihood call.
