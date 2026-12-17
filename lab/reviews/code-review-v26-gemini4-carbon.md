# Sellke.jl — Adversarial Correctness Audit (Round 26, Slice C + Shared Diff Audit of `4f65553`)

- **Repository:** `/Users/sdwfrost/Projects/sellke`
- **Audited Commit:** `HEAD = 4f65553` (Round 25)
- **Reviewer Scope:** Shared diff audit of `git show 4f65553 -- src ext` (all 25 modified files) + full line-by-line audit of Slice C (11 files)
- **Total Confirmed Bugs:** **16** (`1 Critical`, `4 High`, `9 Medium`, `2 Low`, `0 Doc`)

---

## Coverage Table

| Scope / File | Status | Critical | High | Medium | Low | Doc | Finding IDs |
|---|---|---:|---:|---:|---:|---:|---|
| **Shared Diff Audit (`4f65553` non-Slice-C files)** | 1 finding | 0 | 0 | 1 | 0 | 0 | `C-M9` (`src/waning.jl`) |
| `src/diagnostics.jl` | 4 findings | 1 | 2 | 0 | 1 | 0 | `C-C1`, `C-H1`, `C-H2`, `C-L1` |
| `src/distributions.jl` | 3 findings | 0 | 1 | 2 | 0 | 0 | `C-H3`, `C-M1`, `C-M2` |
| `src/experimental.jl` | `CLEAN` (0 bugs found) | 0 | 0 | 0 | 0 | 0 | — |
| `src/gradients.jl` | 1 finding | 0 | 0 | 1 | 0 | 0 | `C-M8` *(shared with `src/laplace.jl`)* |
| `src/inference_ncp.jl` | `CLEAN` (0 bugs found) | 0 | 0 | 0 | 0 | 0 | — |
| `src/laplace.jl` | 4 findings | 0 | 0 | 4 | 0 | 0 | `C-M3`, `C-M4`, `C-M5`, `C-M8` |
| `src/noise.jl` | `CLEAN` (0 bugs found) | 0 | 0 | 0 | 0 | 0 | — |
| `src/observations.jl` | 2 findings | 0 | 0 | 1 | 1 | 0 | `C-M6`, `C-L2` |
| `src/oracles.jl` | 1 finding | 0 | 1 | 0 | 0 | 0 | `C-H4` |
| `src/rare_events.jl` | `CLEAN` (0 bugs found) | 0 | 0 | 0 | 0 | 0 | — |
| `src/sensitivity.jl` | 1 finding | 0 | 0 | 1 | 0 | 0 | `C-M7` |

*(Note: `C-M8` appears in both `src/gradients.jl` and `src/laplace.jl` and is counted once in the total of 16 unique bugs.)*

### Shared Diff Audit Summary (`git show 4f65553 -- src ext`)
- **Non-Slice-C modified files with confirmed bugs:** `src/waning.jl` (`C-M9`).
- **Non-Slice-C modified files audited clean (0 confirmed correctness bugs):** `src/contact.jl`, `src/convert.jl`, `src/deterministic.jl`, `src/discrete_methods.jl`, `src/lowrank_epn.jl`, `src/solvers/discrete.jl`, `src/solvers/hybrid.jl`, `src/solvers/network.jl`, `src/solvers/order_stat.jl` *(see Informational Notes for a non-bug performance degradation in `src/solvers/network.jl` + `src/tree.jl`)*.
- **Slice-C files with Round 25 diff regressions or missed symmetric call sites:** `src/diagnostics.jl` (`C-C1`, `C-H1`, `C-H2`, `C-L1`), `src/distributions.jl` (`C-H3`, `C-M1`, `C-M2`), `src/gradients.jl` (`C-M8`), `src/laplace.jl` (`C-M3`, `C-M4`, `C-M5`), `src/observations.jl` (`C-M6`), `src/oracles.jl` (`C-H4`), `src/sensitivity.jl` (`C-M7`).

---

## Confirmed Findings

### Critical

#### `C-C1` — Copy-paste `UndefVarError` crash and wrong return type in `_logsurv_at_inf_ad` for `LogNormal(μ, 0.0)`
- **Location:** `src/diagnostics.jl:2025-2029`
- **Severity:** Critical *(Round 25 Diff Regression)*
- **Trigger & Failure Trace:**
  Call `loglikelihood_sellke_path(sol)` on an infinite-horizon trajectory (`tspan = (0.0, Inf)`) where a censored occupant has autonomous exit distribution `LogNormal(0.0, 0.0)` (or `LogNormal(1000.0, 0.0)`).
  1. `_score_autonomous_censored` calls `_logsurv_at_inf_ad(d, T)` (`src/diagnostics.jl:2020`).
  2. Round 25 pasted lines 765–769 from `_is_atom_at_ad` verbatim into `_logsurv_at_inf_ad`:
     ```julia
     elseif d isa LogNormal && _primal_f64(d.σ) == 0.0
         vp = exp(Float64(_primal_f64(d.μ)))
         isfinite(vp) || return (isinf(vp) && isinf(xp) && sign(vp) == sign(xp))
         t_use = tol > 0.0 ? tol : 8.0 * eps(max(abs(vp), abs(xp), 0.0))
         return abs(vp - xp) <= t_use
     ```
  3. Neither `xp` nor `tol` is a parameter or local variable of `_logsurv_at_inf_ad(d, ::Type{T})`. Execution immediately throws `UndefVarError: \`tol\` not defined` (when `isfinite(vp)`) or `UndefVarError: \`xp\` not defined` (when `exp(μ) == Inf`). Even if those variables existed, it returns `Bool` instead of `T`.
- **Minimal Fix Sketch:**
  Replace `src/diagnostics.jl:2025-2029` with:
  ```julia
  elseif d isa LogNormal && _primal_f64(d.σ) == 0.0
      vp = exp(Float64(_primal_f64(d.μ)))
      return (isinf(vp) && vp > 0.0) ? zero(T) : T(-Inf)
  ```

---

### High

#### `C-H1` — Missing `LogNormal(μ, 0.0)` degenerate-atom branches in `_logsurv_ge_ad` and `_logcdf_inclusive_ad`
- **Location:** `src/diagnostics.jl:1530-1623` and `src/diagnostics.jl:884-910`
- **Severity:** High *(Round 25 Missed Symmetric Call Sites)*
- **Trigger & Failure Trace:**
  Round 25 added `LogNormal(μ, 0.0)` handling to `_is_atom_at_ad`, `_logpdf_ad`, and `_logccdf_ad`, but missed both `_logsurv_ge_ad` and `_logcdf_inclusive_ad`:
  1. **Competing-clock tie failure (`_logsurv_ge_ad`, `lines 1530-1623`):** Consider a competing-exit species with higher-priority clock `Dirac(1.0)` and lower-priority clock `LogNormal(0.0, 0.0)`. Under first-index tie-breaking, the first clock wins at `τ = 1.0`, and `_score_autonomous_exit` scores the lower-priority clock with `_logsurv_ge_ad(LogNormal(0.0, 0.0), 1.0, τ_tol)`. Because `_logsurv_ge_ad` has no `LogNormal(μ, 0.0)` branch, it falls through to `_logccdf_ad` (`line 1621`), which tests `xp < vp - t_use` (`1.0 < 1.0 - 8eps`, false) and returns `-Inf` instead of `0.0`, falsely declaring an exact simulated trajectory impossible (`loglikelihood_sellke_path == -Inf`).
  2. **ForwardDiff `NaN` failure (`_logcdf_inclusive_ad`, `lines 884-910`):** Evaluating `_logcdf_inclusive_ad(LogNormal(ForwardDiff.Dual(0.0, 1.0), 0.0), 1.0)` (e.g., via `Truncated(LogNormal(μ, 0.0), ...)` or `LocationScale` with negative scale) reaches line 892 `nz = (T(μ) - log(T(x))) / (T(σ) * T(sqrt(2.0))) = 0.0 / 0.0 = NaN`, returning `NaN` instead of `zero(T)`.
- **Minimal Fix Sketch:**
  - In `_logsurv_ge_ad` (alongside `if d isa Dirac`), add:
    ```julia
    elseif d isa LogNormal && _primal_f64(d.σ) == 0.0
        T = promote_type(typeof(d.μ), typeof(d.σ), typeof(float(x)))
        vp = exp(Float64(_primal_f64(d.μ)))
        if isinf(vp)
            return vp > 0.0 ? zero(T) : T(-Inf)
        end
        t_use = tol > 0.0 ? tol : 8.0 * eps(max(abs(vp), abs(xp), 0.0))
        return xp <= vp + t_use ? zero(T) : T(-Inf)
    ```
  - At the top of `if d isa LogNormal` in `_logcdf_inclusive_ad` (`line 889`), add:
    ```julia
    if _primal_f64(σ) == 0.0
        vp = exp(Float64(_primal_f64(μ)))
        isinf(vp) && return (isinf(xp) && xp > 0.0) ? zero(T) : T(-Inf)
        t_use = tol > 0.0 ? tol : 8.0 * eps(max(abs(vp), abs(xp), 0.0))
        return xp >= vp - t_use ? zero(T) : T(-Inf)
    end
    ```

#### `C-H2` — `_is_memoryless_exit_dist` breaks ForwardDiff derivatives w.r.t. Weibull shape at `k = 1.0` for pre-aged founders
- **Location:** `src/diagnostics.jl:1914-1916`, `1934-1942`, `2113-2121`
- **Severity:** High *(Round 25 Diff Regression — ForwardDiff)*
- **Trigger & Failure Trace:**
  Differentiate `loglikelihood_sellke_path` w.r.t. Weibull shape `k` at `k = 1.0` (`ForwardDiff.derivative(k -> loglikelihood_sellke_path(sol, Dict(:k => k)), 1.0)`) on a trajectory containing a pre-aged founder (`init_age = a = 2.0`) with exit clock `Weibull(k, 1.0)` that survives to `Δτ_c = 1.0` (censored at `t_end = t0 + 1.0`).
  1. `_is_memoryless_exit_dist` (`line 1915`) tests `d isa Weibull && _primal_f64(Distributions.shape(d)) == 1.0`, which returns `true` even though `shape(d) = Dual(1.0, 1.0)` has a nonzero tangent.
  2. `_score_autonomous_censored` (`lines 2113-2121`) takes the memoryless shortcut and evaluates `log S(Δτ_c; k, 1.0) = -(1.0)^k` instead of `log S(a + Δτ_c; k, 1.0) - log S(a; k, 1.0) = -3^k + 2^k`.
  3. Exact derivative at `k = 1`: `-3 log 3 + 2 log 2 ≈ -1.90954`. Returned derivative: `-(1.0) log(1.0) = 0.0` (100% wrong). The same corruption occurs in `_score_autonomous_exit` (`lines 1934-1942`) for exiting pre-aged founders.
- **Minimal Fix Sketch:**
  In `src/diagnostics.jl:1915`, restrict the `Weibull` check to plain non-Dual scalars:
  ```julia
  @inline function _is_memoryless_exit_dist(d)::Bool
      return d isa _ExpRateExit || d isa Exponential ||
             (d isa Weibull && Distributions.shape(d) isa Union{AbstractFloat, Integer} &&
              Float64(Distributions.shape(d)) == 1.0)
  end
  ```

#### `C-H3` — `surrogate_rates_competing` `narrow_cont` path double-counts atoms of mixed/censored clocks and infinite tails
- **Location:** `src/distributions.jl:2062-2083`, `2230-2261`, `2317-2337`
- **Severity:** High *(Round 25 Diff Regression)*
- **Trigger & Failure Trace:**
  1. **Atom double-counting (`lines 2063-2083`):** Call `surrogate_rates_competing([Censored(Exponential(1.0), 1.0, 1.0 + 1e-10), Exponential(1.0)])` (or `MixtureModel([Dirac(1.0), LogNormal(0.0, 1e-10)], [0.5, 0.5])` competing with `Exponential(1.0)`).
     - `dists[1]` is in `cont_idxs` (it has a continuous component) AND has atoms at `1.0` (mass `1 - e^{-1}`) and `1.0 + 1e-10` (mass `e^{-1}`).
     - Step 1 (`lines 1975-1986`) adds `dists[1]`'s exact atom winning probability `≈ e^{-1} ≈ 0.36788` into `probs[1]`.
     - Lines 2065–2070 compute `q_lo = 1.0`, `q_md = 1.0`, `q_hi = 1.0 + 1e-10`, satisfy `(q_hi - q_lo) < 1e-6 * q_md`, set `narrow_cont[1] = true`, and integrate `s_other(_safe_quantile(dk, q))` over ALL `q ∈ (0, 1)` — including the flat atom plateaus! This adds `≈ 0.36788` a SECOND time (`probs[1] ≈ 0.73576`, `probs[2] ≈ 0.63212`).
     - Normalization at line 2342 yields `probs[1] ≈ 0.5379` instead of exact `0.3679` (+46% relative error).
  2. **Infinite-tail double-counting (`lines 2230-2261`, `2317-2337`):** When a `narrow_cont` clock has an unbounded support (`t_cap == Inf`), lines 2071–2081 already integrate `q ∈ (0, 1)` across the full support `[0, ∞)`, yet both infinite-tail loops (`lines 2230` and `2317`) iterate `for k in cont_idxs` without skipping `narrow_cont[k]`, double-counting any winning mass on `(t_hi, ∞)`.
- **Minimal Fix Sketch:**
  - At line 2065, guard `narrow_cont` against distributions with atoms: `_dist_has_atoms(dk) && continue`.
  - At lines 2231 and 2318, add `narrow_cont[k] && continue`.

#### `C-H4` — `_expm_row_bigfloat` throws `InexactError` on `t * norm1 > floatmax`, and `ctmc_transient` / `ctmc_sensitivity` crash before reaching it
- **Location:** `src/oracles.jl:437`, `474`, `663`
- **Severity:** High *(Round 25 Diff Regression / Incomplete Overflow Guard)*
- **Trigger & Failure Trace:**
  Construct a 2-state `ExactCTMCOracle` with transition rate `1e200` (`Q = [-1e200 1e200; 0 0]`) and call `ctmc_transient(oracle, 1e200; method = :expm)` or `ctmc_sensitivity(oracle, :γ, 1e200)`:
  1. `ctmc_transient` (`line 474`) computes `exp(tf * oracle.Q)` unguarded before the fallback check on line 476. Since `tf * oracle.Q` contains `±Inf`, `LinearAlgebra.exp` throws `ArgumentError`/`LAPACKException` and never reaches `_expm_row_bigfloat`. Identical unguarded `exp(tf * M)` occurs in `ctmc_sensitivity` (`line 663`).
  2. Even when `_expm_row_bigfloat(Q, 1e200, 1)` is invoked directly, `norm1 ≈ 2e400` in `BigFloat`, and line 437 narrows it back to `Float64`: `s = norm1 > BigFloat(0.25) ? max(0, ceil(Int, log2(Float64(norm1))) + 2) : 0`. `Float64(norm1)` overflows to `Inf`, and `ceil(Int, Inf)` throws `InexactError(:Int64, Inf)`.
- **Minimal Fix Sketch:**
  - On `src/oracles.jl:437`, replace `ceil(Int, log2(Float64(norm1))) + 2` with `exponent(norm1) + 3` (operates directly on `BigFloat` without `Float64` narrowing).
  - On `src/oracles.jl:474` and `663`, form `B = tf * oracle.Q` (or `tf * M`) and only call `exp(B)` if `all(isfinite, B)` (wrapping in `try ... catch` or routing non-finite `B` straight to `_expm_row_bigfloat`).

---

### Medium

#### `C-M1` — `surrogate_rates_competing` Pareto fast path overflows `expm1` for `α_act < 1` and underflows `s_last`
- **Location:** `src/distributions.jl:1894-1898`, `1915`
- **Severity:** Medium *(Round 25 Diff Regression)*
- **Trigger & Failure Trace:**
  1. **Overflow (`line 1897`):** Call `surrogate_rates_competing([Pareto(0.1, 1e-300), Pareto(2.0, 1e300)])`.
     - On segment `[a, b] = [1e-300, 1e300]`, `α_act = 0.1`, `sa = 1.0`, `dl = log(1e300) - log(1e-300) ≈ 1381.55`.
     - `(1.0 - α_act) * dl ≈ 1243.4 > 709.78`, so `expm1((1.0 - α_act) * dl)` overflows to `+Inf`, making `mean_p = Inf` and `rates = [0.0, 0.0]`.
     - Exact integral on `[a, b]`: `exp(la + log_sa + (1 - α_act) * dl) / (1 - α_act) ≈ 1.111e240` (completely finite, as is the tail since `α_tot = 2.1 > 1`).
  2. **Underflow (`line 1915`):** Call `surrogate_rates_competing([Pareto(0.55, 1e-300), Pareto(2.0, 1e300)])`.
     - At `t_last = 1e300`, `log_slast = 0.55 * (-1381.55) ≈ -759.85 < -745.13`, so `s_last = exp(log_slast)` underflows to `0.0` at line 1908, dropping `(t_last * s_last) / (α_tot - 1.0) = exp(690.78 - 759.85) / 1.55 ≈ 6.5e-31` to `0.0` (and for `t_last = 1e300, log_slast = -746`, dropping a finite `≈ 6e-25` tail).
- **Minimal Fix Sketch:**
  - Replace line 1897 with a log-space overflow guard when `(1.0 - α_act) * dl > 500.0`:
    ```julia
    arg_m = (1.0 - α_act) * dl
    if arg_m > 500.0
        mean_p += exp(la + log_sa + arg_m) / (1.0 - α_act)
    else
        mean_p += exp(la + log_sa) * (-expm1(arg_m)) / (α_act - 1.0)
    end
    ```
  - Replace line 1915 with `mean_p += exp(lt_last + log_slast) / (α_tot - 1.0)`.

#### `C-M2` — `_sample_euler_lotka_single` Pareto `:equilibrium` path overflows intermediates for extreme `θ_p`
- **Location:** `src/distributions.jl:3848`, `3851`
- **Severity:** Medium *(Round 25 Diff Regression)*
- **Trigger & Failure Trace:**
  1. **Large `θ_p` (`line 3848`):** `d = Pareto(2.0, 1e308)`, `r = 0.0`, uniform draw `u = 0.1 <= p_lo = 0.5`.
     - Line 3848 evaluates `θ_p * (α_p / (α_p - 1.0)) = 1e308 * 2.0 = Inf`, then `u * Inf = Inf`, so `min(prevfloat(θ_p), Inf)` clamps EVERY `u ∈ (0, 0.5]` to `prevfloat(1e308)` instead of exact `(u / p_lo) * θ_p = 2e307`.
  2. **Small `θ_p` (`line 3851`):** `d = Pareto(1.01, 1e-300)`, `r = 0.0`, uniform draw `u = 0.9995 > p_lo ≈ 0.0099`.
     - `-log(α_p * rem_u) / (α_p - 1.0) = -log(1.01 * 0.0005) / 0.01 ≈ 759.1 > 709.78`.
     - `exp(759.1)` overflows to `Inf`, so `θ_p * Inf = Inf` (causing downstream `_sample_given_age` to throw `DomainError(Inf)`), whereas the exact value `exp(log(1e-300) + 759.1) ≈ 4.7e29` is completely finite.
- **Minimal Fix Sketch:**
  - Line 3848: `return min(prevfloat(θ_p), (u / p_lo) * θ_p)`
  - Line 3851: `return exp(log(θ_p) - log(α_p * rem_u) / (α_p - 1.0))`

#### `C-M3` — `remaining_susceptibility_var(MultiHitThreshold, H)` returns wrong zero ForwardDiff derivative at Gamma `α = 1` and overflows/underflows for `Weibull`
- **Location:** `src/laplace.jl:1287`, `1300`
- **Severity:** Medium *(Round 25 Diff Regression + Missed Symmetric Fix)*
- **Trigger & Failure Trace:**
  1. **Gamma Dual `α = 1` (`line 1300`, R25-M17 regression):** Call `ForwardDiff.derivative(α -> remaining_susceptibility_var(MultiHitThreshold(Gamma(α, 1.0)), 1.0), 1.0)`.
     - Line 1300 checks `αp == 1.0 && return zero(T)` without requiring `α isa Union{AbstractFloat, Integer}` (unlike line 1303 immediately below).
     - Exact value: for `Gamma(α, 1)`, `-h'(H; α) = -h(H; α) ((α - 1)/H - 1 + h(H; α))`. At `α = 1`, `h(H; 1) ≡ 1` and `∂h/∂α |_{α=1} = -e^H E_1(H)`, so `∂(-h'(H))/∂α |_{α=1} = e^H E_1(H) - 1/H`. At `H = 1.0`, the true derivative is `e^1 E_1(1) - 1 ≈ -0.403653`, whereas line 1300 returns `0.0`.
  2. **Weibull overflow/underflow (`line 1287`, missed symmetric fix for R25-M15):** Round 25 moved `effective_hazard(MultiHitThreshold{Weibull}, H)` (`line 869`) to log-space, but left `remaining_susceptibility_var` (`line 1287`) computing `-(α * (α - one(α)) / (θ * θ)) * (Hf / θ)^(α - 2)`.
     - Trigger: `remaining_susceptibility_var(MultiHitThreshold(Weibull(0.5, 1e-200)), 1e150)`. `θ * θ` underflows to `0.0`, `Hf / θ` overflows to `Inf`, `(Inf)^(-1.5) = 0.0`, and `(-0.25 / 0.0) * 0.0 = -Inf * 0.0 = NaN` (exact value: `2.5e-126`).
- **Minimal Fix Sketch:**
  - Line 1300: `α isa Union{AbstractFloat, Integer} && αp == 1.0 && return zero(T)`
  - Line 1287:
    ```julia
    return convert(T, -(α * (α - one(α))) * exp(-T(2) * log(T(θ)) + (T(α) - T(2)) * (log(T(Hf)) - log(T(θ)))))
    ```

#### `C-M4` — `dwell_laplace` for `Truncated(Exponential(θ), lo, hi)` returns `NaN` when `Δ / θ` overflows `Float64`
- **Location:** `src/laplace.jl:2384-2401`
- **Severity:** Medium *(Round 25 Diff Regression)*
- **Trigger & Failure Trace:**
  Call `dwell_laplace(Truncated(Exponential(1e-200), 0.0, 1e200), 1.0)`:
  1. `Δ = 1e200`, `λΔ = Δ / θ = Inf`, `αΔ = Inf + 1e200 = Inf`.
  2. Line 2391 (`isfinite(αΔ) && αΔ >= -700.0 && isfinite(λΔ)`) is `false`.
  3. Line 2399: `log_num = log(_phi_expm1(Inf)) = log(1.0 / Inf) = -Inf`.
  4. Line 2400: `log_den = -log(Inf) = -Inf`.
  5. Line 2401: `exp(0.0 + (-Inf) - (-Inf)) = exp(NaN) = NaN` instead of the exact value `1.0 / (1.0 + 1e-200) = 1.0`. (Similarly, `s = -1e200` on the same distribution forms `αΔ = Inf + (-Inf) = NaN` at line 2385.)
- **Minimal Fix Sketch:**
  Before line 2391, compute `one_p_sθ = 1.0 + sf * θ`. Whenever `one_p_sθ > 0.0 && λΔ > 750.0 && (isinf(λΔ) || λΔ * one_p_sθ > 750.0)`, both `exp(-λΔ)` and `exp(-αΔ)` are identically `0.0`, so return the exact untruncated shifted-exponential Laplace transform (reusing lines 2373–2380). When `one_p_sθ < 0.0` and `!isfinite(λΔ)`, compute `-αΔ = Δ * (-one_p_sθ / θ)` and `log_num - log_den = (-αΔ) - log(-one_p_sθ)`.

#### `C-M5` — `_has_zero_mgf_radius` and `_dwell_laplace_generic` misclassify degenerate `LogNormal(μ, 0.0)` as heavy-tailed
- **Location:** `src/laplace.jl:2465`, `2590-2593`
- **Severity:** Medium *(Round 25 Diff Regression)*
- **Trigger & Failure Trace:**
  `LogNormal(0.0, 0.0)` is a point mass at `exp(0.0) = 1.0` (equivalent to `Dirac(1.0)`), whose MGF `exp(-s)` is finite for all `s ∈ ℝ`.
  1. `euler_lotka_r(LogNormal(0.0, 0.0), 0.5)`: line 2675 calls `_has_zero_mgf_radius(LogNormal(0.0, 0.0))` (`line 2591`), which unconditionally returns `true` for any `LogNormal`, throwing `DomainError` instead of returning the exact negative root `r ≈ -1.25643` (matching `euler_lotka_r(Dirac(1.0), 0.5)`).
  2. `dwell_laplace(LogNormal(0.0, 0.0), -1.0)`: `_dwell_laplace_generic` (`line 2465`) returns `Inf` instead of `exp(1.0)`.
- **Minimal Fix Sketch:**
  - In `_has_zero_mgf_radius` (`line 2591`) and `_dwell_laplace_generic` (`line 2465`), guard `LogNormal` with `Float64(d.σ) > 0.0`.
  - In `dwell_laplace`, add an explicit branch `elseif d isa LogNormal && Float64(d.σ) == 0.0; return exp(-sf * exp(Float64(d.μ)))`.

#### `C-M6` — `_loglik_from_base(::NegativeBinomialReporting, ...)` misses R25-M34 subnormal-mean guard
- **Location:** `src/observations.jl:883`
- **Severity:** Medium *(Round 25 Missed Symmetric Call Site)*
- **Trigger & Failure Trace:**
  Round 25 (R25-M34) guarded `_loglik_from_base(::PoissonReporting, ...)` (`line 851`) with `_primal_val(λ_k) <= floatmin(Float64) * 1e6` to prevent subnormal precision loss and corrupted ForwardDiff derivatives in `log(ρ * sig)`. The sibling method for `NegativeBinomialReporting` (`line 883`) still checks only `_primal_val(μ_k) == 0`.
  - Trigger: `observation_loglikelihood(NegativeBinomialReporting(ForwardDiff.Dual(3e-162, 1.0), 10.0), [1e-162], [1])`.
  - Exact `μ = 3e-324`, `log(μ) = -744.9403`, `∂ℓ/∂ρ = 1/ρ ≈ 3.3333e161`.
  - `μ_k = 3e-162 * 1e-162 = 4.9406564584124654e-324` (subnormal, `!= 0.0`), so `is_unf` is `false`.
  - Falls through to `_logpmf_negbin_mean_disp(1, μ_k, 10.0)`: evaluates `log(4.94e-324) = -744.4401` (**+0.500 absolute log-likelihood error**) and `∂log(μ_k)/∂ρ = 1e-162 / 4.940656e-324 = 2.0240e161` (**-39.3% gradient error**), whereas routing to `_logpmf_negbin_logmean` with `log(ρ_T) + log(sig_T)` is exact to machine precision.
- **Minimal Fix Sketch:**
  On `src/observations.jl:883`, replace `_primal_val(μ_k) == 0` with `_primal_val(μ_k) <= floatmin(Float64) * 1e6`.

#### `C-M7` — `_janon_s1` and `_jansen_st` silently return `0.0` instead of `NaN` on `NaN` response vectors
- **Location:** `src/sensitivity.jl:58-83`, `85-95`
- **Severity:** Medium *(Round 25 Diff Regression)*
- **Trigger & Failure Trace:**
  Call `sellke_sobol` where any simulation summary returns `NaN` (or call `_janon_s1([1.0, NaN, 2.0], [1.0, 2.0, 3.0])`):
  1. In `_janon_s1` (`lines 61-67`, rewritten in R25-M37): `abs(NaN) > s_max` is `false`, so `s_max = 3.0` passes `isfinite(s_max)`.
  2. Lines 70–81 accumulate `m = NaN`, `num = NaN`, `den = NaN`.
  3. Line 82 (`return den > 0.0 ? num / den : 0.0`) evaluates `NaN > 0.0` (`false`) and silently returns **`0.0`** instead of `NaN` (inconsistent with `Inf`, where `s_max == Inf` returns `NaN` on line 67).
  4. In `_jansen_st` (`line 87`): `total_var > 0.0 || return 0.0` likewise returns **`0.0`** when `total_var` is `NaN` (as produced by `t_var_s` at line 305 when `yA` or `yB` contains `NaN`).
- **Minimal Fix Sketch:**
  - In `_janon_s1`: inside the scan loop (`lines 62-66`), add `(!isfinite(a) || !isfinite(b)) && return NaN`; on line 82 return `isnan(den) ? NaN : (den > 0.0 ? num / den : 0.0)`.
  - In `_jansen_st`: add `isnan(total_var) && return NaN` before line 87.

#### `C-M8` — Unclamped `ceil(Int, ...)` throws `InexactError` on large `h * rate` in `network_sir_message_passing` and `laplace_sir_ode`
- **Location:** `src/gradients.jl:1456` and `src/laplace.jl:1797`
- **Severity:** Medium *(Round 25 Diff Regression + Symmetric Pre-existing Site)*
- **Trigger & Failure Trace:**
  1. `src/gradients.jl:1456`: Call `network_sir_message_passing` with `dt = 1.0` and an edge weight or recovery rate `1e20` (`max_rate >= 1e20`). `_lr_safe_prod2(h, max_rate) / 0.2 = 5e20 > typemax(Int)`, so `ceil(Int, ...)` throws `InexactError(:Int64, 5.0e20)` BEFORE line 1457 can raise its intended `ArgumentError` (`n_sub <= 1_000_000`).
  2. `src/laplace.jl:1797`: Call `laplace_sir_ode` with `β = 1e20, S0 = 1.0, I0 = 1.0, tspan = (0.0, 1.0)`. `h_grid * rate_est / 0.1 = 2e19 > typemax(Int)`, so `ceil(Int, ...)` throws `InexactError` BEFORE `clamp(..., 1, 10_000)` executes.
- **Minimal Fix Sketch:**
  - `src/gradients.jl:1456`:
    ```julia
    n_sub_f = max_rate > 0.0 ? ceil(_lr_safe_prod2(h, max_rate) / 0.2) : 1.0
    (isfinite(n_sub_f) && n_sub_f <= 1_000_000.0) ||
        throw(ArgumentError("network_sir_message_passing: step size dt=$dt requires $n_sub_f RK4 substeps per output step (max_rate=$max_rate); pass a smaller dt."))
    n_sub = max(1, Int(n_sub_f))
    ```
  - `src/laplace.jl:1797`:
    ```julia
    sub_f = h_grid * rate_est / 0.1
    sub = (!isfinite(sub_f) || sub_f >= 10_000.0) ? 10_000 : max(1, ceil(Int, sub_f))
    ```

#### `C-M9` — Subnormal midpoint guard `u_mid > 0.0` in `src/waning.jl` incurs up to 33.3% error on tiny subnormals
- **Location:** `src/waning.jl:191-202`, `481-490`
- **Severity:** Medium *(Shared Diff Audit — Round 25 Regression)*
- **Trigger & Failure Trace:**
  In `_exp_waning_span` (`lines 191-202`, entered when `wu0 == 0.0 && wdu == 0.0`) and `simulate_waning` (`lines 481-490`, entered when `ω_eff == 0.0`):
  - Trigger: `u0 = nextfloat(0.0)` (`4.9406564584124654e-324`), `u1 = 2 * u0` (`9.881312916824931e-324`).
  - `0.5 * u0` flushes to `0.0`, while `0.5 * u1 = u0`, so `u_mid = 0.5 * u0 + 0.5 * u1 = 4.94e-324 > 0.0`.
  - The guard `if u_mid > 0.0` takes the fast branch instead of the `frexp`/`ldexp` subnormal branch, returning a midpoint of `1.0 * u0` instead of exact `1.5 * u0` (**-33.3% relative error** in the waning susceptibility integral).
- **Minimal Fix Sketch:**
  In both `src/waning.jl:192` and `482`, guard the fast branch with `if u0 >= 4.0 * floatmin(Float64)` (or unconditionally use the `frexp`/`ldexp` subnormal averaging already present in the `else` branch).

---

### Low

#### `C-L1` — Unreachable copy-paste `LogNormal` branch returning `Bool` in `_logpdf_ad`
- **Location:** `src/diagnostics.jl:1190-1194`
- **Severity:** Low *(Round 25 Diff Regression)*
- **Trigger & Failure Trace:**
  Lines 1190–1194 (`elseif d isa LogNormal && _primal_f64(d.σ) == 0.0 ... return abs(vp - xp) <= t_use`) immediately follow `elseif d isa LogNormal` (`lines 1173-1189`), which already handles `_primal_f64(σ) == 0.0` on lines 1177–1185. Lines 1190–1194 are unreachable dead code pasted from `_is_atom_at_ad` and return `Bool` instead of `T`.
- **Minimal Fix Sketch:**
  Delete `src/diagnostics.jl:1190-1194`.

#### `C-L2` — Unreachable Poisson-limit branch and unguarded `ϕ * log1p(μ/ϕ)` in `_logpmf_negbin_mean_disp`
- **Location:** `src/observations.jl:640-650`, `691-693`
- **Severity:** Low *(Pre-existing Slice C Bug)*
- **Trigger & Failure Trace:**
  1. Line 691 (`elseif log(ϕp) > log(1e12) + 2.0 * log(max(1.0, yp, μp))`) is unreachable dead code: any input reaching line 691 has `isinteger(yp)` (`line 624`), `1 <= yp <= 1024` (`lines 635, 651`), and `ϕp > 1e12 * max(1.0, yp, μp)^2 >= 1e12 * yp > 1e5 * max(1.0, yp)`, which is already captured by line 640.
  2. Inside line 640's rising-factorial branch, line 646 computes `-(ϕf + yf) * _log1p_ratio(μf, ϕf)` rather than `-_phi_log1p_ratio(μf, ϕf) - yf * _log1p_ratio(μf, ϕf)` (R25-M35 only applied `_phi_log1p_ratio` to the `yp == 0` branch on line 636). For `y = 1, μ = 1e-20, ϕ = 1e308` (or `μ = Dual(1e-20, 1e-20), ϕ = 1e308`), `μ / ϕ` flushes to `0.0`, dropping the `-μ` term (and its ForwardDiff partial `-∂μ`).
- **Minimal Fix Sketch:**
  Replace `-(ϕf + yf) * l1p_r` on `src/observations.jl:646` with `-_phi_log1p_ratio(μf, ϕf) - yf * l1p_r`, and remove the unreachable `elseif` at lines 691–693.

---

## Non-Bug Performance & Cleanup Notes (Informational Only)

1. **`src/solvers/network.jl:482-483` & `src/tree.jl:145-158` (`glob_fenwick` `NaN` latching after `Inf` removal):**
   When an infected node's global weight overflows `Float64` (`_fenwick_insert!(glob_fenwick, j, Inf)`), subsequent removal (`_fenwick_remove!`) adds `-Inf` to `fp.tree` and computes `fp.total = max(0.0, Inf - Inf) = NaN`, and line 153 (`NaN <= 1e-4 * Inf` is `false`) skips rebuilding. Correctness is preserved because `src/solvers/network.jl:932` (`if isfinite(gf.total) && gf.total > 0.0`) falls back to the exact `O(N)` mantissa-exponent donor scan, so all transmission probabilities remain exact — however, `glob_fenwick` stays stuck in `O(N)` fallback until `inf_nodes` becomes completely empty or a new insertion triggers `_fenwick_rescale_from_raw!`. Adding `!isfinite(fp.total) || !isfinite(fp.tree[end])` to the rebuild condition on `src/tree.jl:153` restores `O(log N)` sampling as soon as the overflowing node recovers.
2. **`src/inference_ncp.jl:606-607` (`_summarize_ncp`):**
   `sd = sqrt(sum((c - μ)^2) / (ns - 1))` can overflow to `Inf` if parameter posterior samples have magnitude `> 1e154`; scaling by `max_abs` (as already done in `_mcmc_ess` on line 552) would harden summary statistics at extreme parameter scales.
