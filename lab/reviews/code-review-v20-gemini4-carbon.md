# Round 20 Correctness Audit Report — Gemini 4 Carbon

**Target:** `Sellke.jl` at `/Users/sdwfrost/Projects/sellke` (`HEAD = ac4bfd8`)  
**Scope:**
1. **Shared Diff Review:** `git show ac4bfd8 -- src ext` (all 25 changed files).
2. **Owned Deep-Audit Slice (Slice C — 11 files):** `src/diagnostics.jl`, `src/distributions.jl`, `src/experimental.jl`, `src/gradients.jl`, `src/inference_ncp.jl`, `src/laplace.jl`, `src/noise.jl`, `src/observations.jl`, `src/oracles.jl`, `src/rare_events.jl`, `src/sensitivity.jl`.

**Summary of Verified Findings:** 0 Critical, **4 High**, **4 Medium**, **3 Low** (11 grouped findings total; 6 of 11 directly introduced or regressed in Round 19 `ac4bfd8`).

---

## High Severity Findings

### `G20-H1` (Round 19 Regression) — Primal-equality early returns in `_log1p_ratio_safe` and `DegreePGF` zero out `ForwardDiff.Dual` derivatives
**Files & Lines:**
- `src/laplace.jl:296-305` (`_log1p_ratio_safe`)
- `src/laplace.jl:354, 359-360` (`survival_laplace(DegreePGF)`)
- `src/laplace.jl:442, 449-450, 462` (`survival_laplace_deriv(DegreePGF)`)
- `src/laplace.jl:533, 543-545, 564` (`_survival_laplace_d2(DegreePGF)`)
- `src/laplace.jl:817-818, 854` (`effective_hazard(DegreePGF)`)
- `src/laplace.jl:1034, 1071` (`remaining_susceptibility_var(DegreePGF)`)

**Root Cause:**
1. `_log1p_ratio_safe(num, den)` at line 299 executes:
   ```julia
   _primal_f64(nf) == 0.0 && return zero(T)
   ```
   When differentiating with respect to `H` at `H = ForwardDiff.Dual(0.0, 1.0)`, `nf = m.mean_a * H = Dual(0.0, mean_a)` has `_primal_f64(nf) == 0.0`, so `_log1p_ratio_safe` returns `Dual(0.0, 0.0)` instead of `Dual(0.0, mean_a / k)`. This silently zeroes `ForwardDiff.derivative(..., 0.0)` across every caller of `_log1p_ratio_safe`:
   - `GammaFrailty`: `survival_laplace` (L308, returns `0.0` instead of `-mean_a`), `survival_laplace_deriv` (L407, returns `0.0` instead of `mean_a^2 * (k + 1) / k`), `_survival_laplace_d2` (L490).
   - `TweedieFrailty`: `survival_laplace` (L334), `survival_laplace_deriv` (L421), `_survival_laplace_d2` (L510), `_tweedie_active_prob` (L709, L717 → `effective_hazard`, `remaining_susceptibility_var`).
   - `BivariateTraitLaplace` (`:gamma_linear`): `survival_laplace` (L397), `survival_laplace_deriv` (L480), `_survival_laplace_d2` (L584), `infectivity_laplace` (L605), `infectivity_laplace_deriv` (L626).
   - `DegreePGF(NegativeBinomial)`: `survival_laplace` (L356), `survival_laplace_deriv` (L446), `_survival_laplace_d2` (L537), `excess_degree_pgf` (L651).
2. Sibling `DegreePGF` primal-equality shortcuts drop `∂/∂p` (and `∂/∂xs[i]`/`∂/∂ps[i]`):
   - `NegativeBinomial` at L354, L442, L533: `_primal_f64(p) == 1.0 && return ...` zeroes `∂/∂p` at `p = Dual(1.0, 1.0)` (true `∂L/∂p|_{p=1} = r * (1 - exp(-H))`, `∂L'/∂p|_{p=1} = r * exp(-H)`, `∂L''/∂p|_{p=1} = -r * exp(-H)`).
   - `Binomial` at L359–360, L449–450, L543–545, L817–818, L1034: `p == zero(p)` / `p == one(p)` (which compare primals only on `ForwardDiff.Dual`) and `_primal_f64(p) == 0.0` / `== 1.0` drop `∂/∂p` at `p = 0` and `p = 1` (e.g., in `effective_hazard`, true `∂/∂p|_{p=0} = n * exp(-H)` and `∂/∂p|_{p=1} = n * exp(H)`; in `remaining_susceptibility_var`, true `∂/∂p|_{p=0} = n * exp(-H)` and `∂/∂p|_{p=1} = -n * exp(H)`).
   - `DiscreteNonParametric` at L854 & L1071: `_primal_f64(dx_i) == 0.0 ? convert(T, log(ps[i])) : ...` drops `-dx_i * Hf` partials when `xs[i]` is a `Dual` at the minimum support value; L462 & L564 skip `ps[i] == 0` / `_primal_f64(ps[i]) == 0.0`, dropping `∂/∂ps[i]` (and `∂/∂xs[i]` at L462).

**Fix:**
- In `_log1p_ratio_safe` (L299), replace `_primal_f64(nf) == 0.0` with `iszero(nf)` (or `nf isa AbstractFloat && nf == 0.0`).
- Guard boundary shortcuts in `DegreePGF` with `p isa AbstractFloat` (matching `TweedieFrailty` L704 / `LeakyVaccine` L771). For `Binomial` `effective_hazard` / `remaining_susceptibility_var`, fall back to the direct ratio `w1 = p * exp(-Hf); w0 = one(p) - p; pt = w1 / (w1 + w0)` when `!(p isa AbstractFloat)` and `_primal_f64(p)` is `0.0` or `1.0`. Replace `_primal_f64(dx_i) == 0.0` with `iszero(dx_i)` at L854/L1071 and `iszero(ps[i])` at L462/L564.

---

### `G20-H2` (Round 19 Regression) — `Inf * 0 = NaN` and overflow/underflow in `GammaFrailty`, `TweedieFrailty`, and `BivariateTraitLaplace`
**Files & Lines:**
- `src/laplace.jl:487-491` (`_survival_laplace_d2(GammaFrailty)`)
- `src/laplace.jl:506-511` (`_survival_laplace_d2(TweedieFrailty)`)
- `src/laplace.jl:581-585` (`_survival_laplace_d2(BivariateTraitLaplace)`)
- `src/laplace.jl:629` (`infectivity_laplace_deriv(BivariateTraitLaplace)`)
- `src/laplace.jl:688` (`effective_hazard(GammaFrailty)`)
- `src/laplace.jl:727` (`effective_hazard(TweedieFrailty)`)

**Root Cause:**
1. Round 19 refactored `_survival_laplace_d2` and `infectivity_laplace_deriv` into `k * (k + 1) * (a_over_d * a_over_d)` / `k * (k + 1.0) * (inv_d * inv_d)`. For large shape `k` (e.g., `GammaFrailty(1e200; mean_a = 1.0)` at `H = 0.0`), `k * (k + 1)` overflows to `Inf` while `a_over_d * a_over_d = (1e-200)^2` underflows to `0.0`, producing **`Inf * 0.0 = NaN`** instead of `1.0`. The exact same `Inf * 0 = NaN` hits:
   - `_survival_laplace_d2(TweedieFrailty(0.2, 1e200; mean_active = 1.0), 0.0)` → `NaN` (true `0.8`),
   - `_survival_laplace_d2(BivariateTraitLaplace(1e200, 0.5), 0.0)` → `NaN` (true `1.0`),
   - `infectivity_laplace_deriv(BivariateTraitLaplace(1e200, 0.5), 0.0)` → `NaN` (true `-1.0`).
2. `effective_hazard(GammaFrailty)` (L688) and `effective_hazard(TweedieFrailty)` (L727) compute `(m.mean_a * m.k) / (m.k + m.mean_a * H)`. At `k = 1e200, mean_a = 1e200, H = 0.0`, `m.mean_a * m.k = Inf` so `effective_hazard` returns **`Inf`** (true `1e200`); at `k = 1e-200, mean_a = 1e-200, H = 0.0`, `m.mean_a * m.k = 0.0` so it returns **`0.0`** (true `1e-200`).

**Fix:**
- Group second-derivative factors symmetrically: `(m.k * a_over_d) * ((m.k + one(m.k)) * a_over_d)` (and `(k * inv_d) * ((k + 1.0) * inv_d)`), which remains `O(mean_a^2)` across both `k = 1e-300` and `k = 1e300`.
- Rewrite `effective_hazard` as `m.mean_a / (one(T) + (m.mean_a / m.k) * H)` (or `m.mean_a * (m.k / (m.k + m.mean_a * H))` with scale-safe ratio when `mean_a * H` risks overflow).

---

### `G20-H3` (Round 19 New Code Bug) — `_log_incbeta_ad` & `_log_incbeta_cf_ad` corrupt `ForwardDiff.Dual` derivatives for `NegativeBinomial(r, p)` (and fail convergence at large `n`)
**Files & Lines:**
- `src/diagnostics.jl:818-836` (`_log_incbeta_cf_ad`)
- `src/diagnostics.jl:847-851` (`_log_incbeta_ad`)
- Sibling: `src/diagnostics.jl:1204` (`_logccdf_ad(Poisson)`)

**Root Cause:**
1. **`_log_incbeta_ad` L850–851:**
   ```julia
   bp == 1.0 && return a * log(z)
   ap == 1.0 && return _log1mexp_ad(b * log(omz))
   ```
   When `_logccdf_ad(NegativeBinomial(r, p), x)` (L1239) differentiates with respect to `r` at `r = Dual(1.0, 1.0)` (the Geometric `r = 1` case), it calls `_log_incbeta_ad(q, p, T(k + 1), rt)` with `b = rt = Dual(1.0, 1.0)`. Line 850 matches `bp == 1.0` and returns `a * log(z)`, which has zero dependence on `b = rt`, returning **`∂/∂r = 0.0`** instead of the true derivative (e.g., for `k = 0, p = 0.5`, true `∂/∂r log P(X > 0) = log(2) ≈ +0.6931`; for `k = 2, p = 0.5`, true `+1.3520`). Same bug at L851 if `a` is Dual with primal `1.0`.
2. **`_log_incbeta_cf_ad` L835:**
   ```julia
   abs(_primal_f64(del) - 1.0) < 1e-15 && break
   ```
   At any positive integer `b = Dual(k, 1.0)` (including `b = Dual(1.0, 1.0)` once L850 is fixed), on iteration `m = k`, `aa = T(m) * (b - T(m)) * z / ...` (L820) has primal `0.0` and nonzero partial. Consequently `d` and `c` after the even half-step both have primal `1.0`, so the odd half-step computes `d_2 = 1 / (1 + aa_2)` and `c_2 = 1 + aa_2`, making **`del = d_2 * c_2` have primal identically `1.0`**! The primal-only check at L835 terminates the loop immediately at `m = k`, discarding all `m > k` derivative terms of `∂h/∂b` (for `b = Dual(1.0, 1.0)`, `m = 1` stops before `m = 2, 3, ...`, producing wrong `∂/∂r`). Additionally, the fixed `1:400` cap with no convergence check can exit unconverged near the mean `z ≈ a / (a + b)` for large `Binomial(10^6, 0.5)` / `NegativeBinomial`.
3. **Sibling (`src/diagnostics.jl:1204`):** `_logccdf_ad(Poisson)` terminates its tail series using `abs(_primal_f64(term)) <= 1e-16 * abs(_primal_f64(s))` instead of `_dual_abs_le`, risking partial truncation when `∂term/∂λ` is larger than `term` at large `m`.

**Fix:**
- Guard L848/L850/L851 with `iszero(b - one(T))` / `iszero(a - one(T))` (or `b isa AbstractFloat && bp == 1.0`).
- Replace L835 with `_dual_abs_le(del - one(T), 1e-15)` (matching `_gamma_logq_ad` at L624), and scale the iteration limit with `max(400, ceil(Int, 10 * sqrt(ap * bp / (ap + bp))))`.
- Replace L1204 with `_dual_abs_le(term, 1e-16 * abs(_primal_f64(s)))`.

---

### `G20-H4` (Round 19 New Code Bug) — `_logpmf_negbin_logmean` returns `NaN` (`Inf - Inf`) or drops `y * log(ϕ)` when `ϕ` is large
**Files & Lines:** `src/observations.jl:545-557` (invoked by `_loglik_from_base(NegativeBinomialReporting)` at `src/observations.jl:793-799`)

**Root Cause:**
When `obs.ρ * sig[k] + obs.background` overflows to `Inf`, `_loglik_from_base` switches to `_logpmf_negbin_logmean(y, log_μ, ϕ)`, which unconditionally computes:
```julia
SpecialFunctions.loggamma(ϕf + yf) - SpecialFunctions.loggamma(ϕf) -
SpecialFunctions.loggamma(yf + one(T)) + ϕf * (lϕ - log_sum) + yf * (lμ - log_sum)
```
This bypasses the large-`ϕ` protections that exist in `_logpmf_negbin_mean_disp` (L589–602):
- **Counterexample 1 (`NaN`):** `y = 0, ϕ = 1e306, ρ = 1e200, sig = [1e200]` → `loggamma(1e306) = Inf`, giving `Inf - Inf = NaN` (true `-ϕ * log1p(μ / ϕ)`).
- **Counterexample 2 (catastrophic silent error):** `y = 5, ϕ = 1e200, ρ = 1e200, sig = [1e200]` → `ϕf + 5.0 == ϕf` in `Float64`, so `loggamma(ϕf + 5) - loggamma(ϕf) == 0.0` instead of `5 * log(1e200) ≈ 2302.585`, producing a finite log-likelihood off by **`-2302.6`**.

**Fix:**
Mirror `_logpmf_negbin_mean_disp`: return `ϕf * (lϕ - log_sum)` directly when `yp == 0`; for `1 <= yp <= 1024 && ϕp > 1e5 * max(1.0, yp)` compute `yf * lϕ + sum(log1p(j / ϕf) for j in 0:yi-1) - loggamma(yf + 1)`; and for `yp > 1024 && ϕp > 1e5 * yp` use the asymptotic Stirling difference (with `loggamma` only when `ϕp <= 1e5 * max(1.0, yp)`).

---

## Medium Severity Findings

### `G20-M1` (Round 19 New Code Bug) — `_balance_lowrank_factors` can underflow smaller positive factor entries to `0.0`
**Files & Lines:** `src/lowrank_epn.jl:124-163` (called from `src/experimental.jl:61` and `src/lowrank_epn.jl:403, 535, 811`)

**Root Cause:**
`_balance_lowrank_factors(Ws, Wi)` computes a per-rank power-of-two shift `sh = div(exponent(mi) - exponent(ms), 2)` using only the column maxima `ms, mi`, ignoring the column minima.
- **Counterexample:** `W_sus = [1e-10; 1e-10;;]`, `W_inf = [1e300; 1e-200;;]`. The true pairwise hazard between node 1 and node 2 is `W[1, 2] = 1e-10 * 1e-200 = 1e-210` (a completely normal `Float64`). However, `exponent(1e300) = 996`, `exponent(1e-10) = -34`, so `sh = div(996 - (-34), 2) = +515`, which scales `Wi_b[2, 1] = ldexp(1e-200, -515) = 0.0` (since `-665 - 515 = -1180 < -1074`), completely erasing node 2's infectivity! Symmetrically, `W_sus = [1e300; 1e-200;;]`, `W_inf = [1e-10; 1e-10;;]` (`sh = -515`) erases `Ws_b[2, 1]` to `0.0`.

**Fix:**
Track the minimum positive entry exponents `min_es`, `min_ei` in each column `r` and clamp `sh` to `[-(min_es + 1020), min_ei + 1020]` so balancing can never underflow any positive entry to `0.0`.

---

### `G20-M2` — Missing tail-safe `Truncated` branch in `_safe_logcdf_strict`; `LocationScale(σ < 0)` tail/atomic failures in `_safe_quantile_right` and `sample_conditional_residual`
**Files & Lines:**
- `src/distributions.jl:669-724` (`_safe_logcdf_strict`)
- `src/distributions.jl:2126-2137` (`_safe_quantile_right`, added in Round 19)
- `src/distributions.jl:2385-2399` (`sample_conditional_residual` for `LocationScale` with `σ < 0`)

**Root Cause:**
1. **`_safe_logcdf_strict` (L669–724)** has explicit branches for `LocationScale`, `MixtureModel`, and `DiscreteNonParametric`, but **no branch for `Distributions.Truncated`**. For `d = truncated(Exponential(1.0), 100.0, 200.0)` (`tp = 3.72e-44`, `lcdf = ucdf = 1.0`), line 719 delegates to `Distributions.logcdf(d, 101.0)`, which returns `-Inf` instead of `log(1 - exp(-1))`; for `truncated(Exponential(1.0), 800.0, 900.0)` (`tp == 0.0`), it returns **`NaN`**. Same `NaN` at L721 for far-tail truncated discrete distributions. This directly breaks `_safe_ccdf`, `_safe_logccdf`, and `_logccdf_ad` for `LocationScale(μ, σ < 0, Truncated(...))`.
2. **`_safe_quantile_right` (L2126–2137, Round 19 new code):** For `_is_integer_lattice_dist(d)` in deep left tails (`isfinite(logq)` with `logq < -745`, so `qc = exp(logq) == 0.0`, e.g. `Poisson(1000.0)` at `logq = -800.0`), line 2129 computes the exact log-tail quantile `k ≈ 100`, then line 2134 checks `_safe_cdf(d, k) <= qc` (`0.0 <= 0.0`) in linear space and erroneously marches `k` upward past `k ≈ 140` until `cdf` becomes nonzero.
3. **`sample_conditional_residual` for `LocationScale(μ, σ < 0, ρ)` (L2385–2399):** Lines 2393–2398 call `Distributions.invlogcdf` / `Distributions.quantile` directly instead of `_safe_quantile`. When `d.ρ` is a far-tail `Truncated` distribution where `invlogcdf` returns `NaN` without throwing, `sample_conditional_residual` returns **`NaN`**; when `d.ρ` is an atomic `MixtureModel`, `Distributions.quantile` fails.

**Fix:**
- Add a log-domain `elseif d isa Distributions.Truncated` branch to `_safe_logcdf_strict` (mirroring `_safe_logcdf` L584–639, using `_safe_logcdf_strict(d.untruncated, x)`).
- In `_safe_quantile_right` L2134, compare `_safe_logcdf(d, k) <= logq` when `isfinite(logq)` (falling back to `_safe_cdf(d, k) <= qc` only when `!isfinite(logq)`).
- In `sample_conditional_residual` L2393–2398, use `_safe_quantile_right(d.ρ, exp(log_q); logq = log_q)` (or `_safe_quantile` with `logp = log_q`) instead of raw `Distributions.invlogcdf` / `quantile`.

---

### `G20-M3` — `:auto` Esscher tilting overflows `θ_new = θ0 * ratio` to `Inf`, producing `NaN` in `rare_event_final_size`
**Files & Lines:** `src/rare_events.jl:226-243` (`_compute_esscher_tilt`), `src/rare_events.jl:251-265` (`_log_dwell_lr`)

**Root Cause:**
In `_compute_esscher_tilt` with `tilt = :auto`, for `Exponential` (L228), `Gamma` (L232), and `Weibull` (L237), when `R_eff < 1.0` so `ratio > 1.0`, `θ_new = θ0 * ratio` can overflow to `Inf`.
- **Counterexample:** `rare_event_final_size(10, 1, 1e-308, Exponential(1e308), 3; N = 11)` has `R_eff = (10/11) * 1e-308 * 1e308 ≈ 0.909 < 1.0`, so `ratio > 1.0`, `θ_new = 1e308 * ratio = Inf`, and `d_tilt = Exponential(Inf)` with `tilted = true`. Every draw returns `τ = Inf`, and `_log_dwell_lr` (L253) evaluates `log(Inf / 1e308) - ((Inf / 1e308) - (Inf / Inf)) = NaN`. Same overflow for `Gamma(α, 1e308)` / `Weibull(α, 1e308)` (and `d.μ + δ` overflowing for `LogNormal`).

**Fix:**
Before constructing `d_tilt`, check `isfinite(θ_new)` (and `isfinite(d.μ + δ)` for `LogNormal`). If non-finite, cap `θ_new` (e.g. `floatmax(Float64) / 4`) or fall back to `(d_tilt = d, tilt_param = 0.0, tilted = false)`.

---

### `G20-M4` — `loglikelihood_jump_path` silently ignores negative/`NaN` propensities on unfired enabled reactions and leaves `a_tot * dt` unguarded at `dt == 0.0`
**Files & Lines:** `src/diagnostics.jl:364-370, 385-390, 395-400, 419-424, 444-449`

**Root Cause:**
Unlike `loglikelihood_sellke_path` (which checks `!isfinite(rp) || rp < 0.0` and returns `-Inf` on every reaction at L2036–2039, L2094–2096, L2117–2120), `loglikelihood_jump_path(sol, pmap)` filters rates with:
```julia
rj > 0.0 && (a_tot += rj)
```
and unconditionally executes `ll -= a_tot * dt` (L369). Consequently:
1. If an unfired enabled reaction evaluates to a negative or `NaN` propensity (e.g., evaluating `loglikelihood_jump_path(sol, [:β => -1.0, :γ => 1.0])` on a trajectory with 0 infection events), `rj > 0.0` is `false`, so the invalid rate is silently treated as `0.0` and a finite log-likelihood is returned instead of `-Inf`.
2. If `a_tot == Inf` on a zero-duration interval `dt == 0.0` (e.g., simultaneous jump timestamps), `a_tot * dt` evaluates `Inf * 0.0 = NaN` (unlike `loglikelihood_sellke_path`, which guards with `dt > 0.0`).

**Fix:**
Reject any reaction where `!isfinite(_primal_f64(rj)) || _primal_f64(rj) < 0.0` by returning `T(-Inf)` (matching `loglikelihood_sellke_path`), and guard `ll -= a_tot * dt` with `if dt > 0.0`.

---

## Low Severity Findings

### `G20-L1` (Round 19 Regression) — `_sample_euler_lotka_single` and `_integrate_exp_surv` underflow to `0.0` for `Exponential` when `r * sc_d` overflows to `Inf`
**Files & Lines:** `src/distributions.jl:2880` (`_sample_euler_lotka_single`), `src/distributions.jl:2994` (`_integrate_exp_surv`)

**Root Cause:**
Round 19 rewrote `1 / (r + 1/sc_d)` to `sc_d / (1.0 + r * sc_d)` (and `(e_draw * sc_d) / (1.0 + r * sc_d)`) to fix small `sc_d`, which introduced the dual failure mode when `r * sc_d` overflows: for `GrowthAge(1e200)` with `Exponential(1e200)`, `r * sc_d = Inf`, so both return `0.0` instead of `e_draw / r` and `1.0 / r`.

**Fix:**
Branch on `r * sc_d > 1.0` (or `r > inv(sc_d)`): use `1.0 / (r + 1.0 / sc_d)` when `r * sc_d > 1.0` and `sc_d / (1.0 + r * sc_d)` otherwise.

---

### `G20-L2` — Zero-age `InitialHistory` founder tracking misclassifies `Dirac(0.0)` upstream transitions at `t0`, uses wrong bit shift `>> 32`, and `_score_autonomous_exit` does not reject `τ <= init_age` when `conditioned = true`
**Files & Lines:** `src/diagnostics.jl:1631-1714` (`_score_autonomous_exit`), `src/diagnostics.jl:2059-2063, 2129-2132` (`loglikelihood_sellke_path`)

**Root Cause:**
1. At L2059–2060, `is_zero_ih_founder` checks `(ev_eid[k] >> 32) == 0 && t_ent == t0_prob`. First, `pack_entity_id(class_id, seq)` packs `class_id` in the top 16 bits (`>> 48`), not `>> 32` (though non-founder `class_id >= 1` still makes `>> 32` nonzero, any founder with `seq >= 2^32` would falsely fail). Second, in a multi-stage model such as `E --> I ~ Dirac(0.0)`, `I --> R ~ DiscreteNonParametric([0.0, 2.0], [0.5, 0.5])` with `u0 = [E => 1, I => 1]` and `InitialHistory(:I => [0.0])`, an `E` founder (`class_id == 0`) transitions instantaneously into `I` at `t_ent = t0_prob` as an *unconditioned* entity. If it exits `I` at `τ = 0.0`, L2059 misclassifies it as the conditioned `I` founder and consumes `rem_zero_init_founders[I]`.
2. In `_score_autonomous_exit` (L1631–1714), when `conditioned = true` and `τ <= init_age` (impossible for a strictly conditioned founder with `T > init_age`), the function still evaluates `logpdf - logccdf` instead of returning `T(-Inf)` (e.g., returning a finite score for a discrete atom at `τ = 0.0` when `init_age = 0.0, conditioned = true`).

**Fix:**
Reject `conditioned && τ <= init_age + τ_tol` with `return T(-Inf)` in `_score_autonomous_exit`, use `ev_eid[k] >> 48 == 0`, and only flag an exit as a zero-age `InitialHistory` founder if that `ev_eid` did not previously arrive in `src` via an earlier event at `t0_prob` (or track founder `eid`s directly).

---

### `G20-L3` (Round 19 Shared Diff) — Declarative `_FlowHazardMult` negative-value rejection is skipped after `t0` in `JumpProcesses`/`PDMP` extensions (and in `ODEProblem` when user supplies `callback`)
**Files & Lines:**
- `ext/SellkeJumpProcessesExt.jl:111-125, 156`
- `ext/SellkePDMPExt.jl:94-106, 151`
- `src/convert.jl:1908`

**Root Cause:**
1. Round 19 added negative-value rejection (`DomainError`) for declarative `_FlowHazardMult` in `SellkeHybrid` and `ODEProblem`, and added `t0` validation in `ext/SellkeJumpProcessesExt.jl:111-125` and `ext/SellkePDMPExt.jl:94-106`. However, during rate/RHS evaluation at `t > t0`, both extensions explicitly exempt `hm isa Sellke._FlowHazardMult` from the `mv < -1e-12` check (L156 and L151), silently clamping negative `@flow` hazard multipliers at `t > t0` to `0.0` instead of throwing `DomainError`.
2. In `src/convert.jl:1908`, the negative-multiplier validation callback `hm_cb` is only attached when `!haskey(kwargs, :callback)`, silently disabling negative-multiplier checking whenever the user passes any `callback` kwarg instead of merging with `SciMLBase.CallbackSet(hm_cb, kwargs[:callback])`.

**Fix:**
Check `mv < -1e-12` for `_FlowHazardMult` inside the `JumpProcesses` and `PDMP` rate/RHS wrappers as well (or use a callback matching `ODEProblem`), and merge `hm_cb` via `SciMLBase.CallbackSet` in `src/convert.jl:1908`.

---

## Convergence Status — Clean Files Audited

### Slice C (Owned 11 Files)
- **`src/gradients.jl`** — **Clean** (zero correctness bugs found).
- **`src/inference_ncp.jl`** — **Clean** (zero correctness bugs found).
- **`src/noise.jl`** — **Clean** (zero correctness bugs found).
- **`src/oracles.jl`** — **Clean** (zero correctness bugs found).
- **`src/sensitivity.jl`** — **Clean** (zero correctness bugs found).
- **`src/experimental.jl`** — **Clean** in itself (delegates low-rank balancing to `_balance_lowrank_factors` in `src/lowrank_epn.jl`, reported under `G20-M1`).
- Files with findings: `src/laplace.jl` (`G20-H1`, `G20-H2`), `src/diagnostics.jl` (`G20-H3`, `G20-M4`, `G20-L2`), `src/observations.jl` (`G20-H4`), `src/distributions.jl` (`G20-M2`, `G20-L1`), `src/rare_events.jl` (`G20-M3`).

### Non-Slice-C Files Changed in Round 19 (`ac4bfd8`)
- **`src/deterministic.jl`**, **`src/discrete_methods.jl`**, **`src/dsl.jl`**, **`src/problem.jl`**, **`src/solvers/discrete.jl`**, **`src/solvers/final_size.jl`**, **`src/solvers/hybrid.jl`**, **`src/solvers/individual.jl`**, **`src/solvers/network.jl`**, **`src/waning.jl`** — **Clean** (no regressions or missed siblings found in the Round 19 diff).
- Non-Slice-C diff files with findings: `src/lowrank_epn.jl` (`G20-M1`), `src/convert.jl` / `ext/SellkeJumpProcessesExt.jl` / `ext/SellkePDMPExt.jl` (`G20-L3`).

---

## Non-Bug Performance Observations
- **`src/diagnostics.jl:1900-1935, 1975`:** `ll_struct.grouped_map` is constructed, cached, and unpacked in `loglikelihood_sellke_path` despite having zero remaining consumers after Round 19's refactor.
- **`src/diagnostics.jl:1077`:** `_logccdf_ad(Gamma, x)` promotes `k` to `T(k)` before calling `_gamma_logq_ad`, bypassing the `(a isa Float64 || a isa Integer)` fast path at L536 whenever `k` is constant and only `θ` is a `Dual` (causing 4 extra `gamma_inc` evaluations for `k > 400`).
- **`src/gradients.jl:298-301, 734`:** `h`, `p_hi`, `p_lo` in `score_function_gradient` and `h` in `auxiliary_path_gradient` are unused dead precomputations.
