# Round 23 Adversarial Audit Report — Shared Diff (`46d1c24`) + Slice C

## Summary

- **Critical**: 0
- **High**: 7 (`C-H1`–`C-H7`)
- **Medium**: 7 (`C-M1`–`C-M7`)
- **Low**: 4 (`C-L1`–`C-L4`)
- **Doc**: 0
- **Total**: 18 confirmed bugs

| File | Status | Findings |
|---|---|---|
| `HEAD diff (46d1c24)` (outside Slice C) | BUGS | `C-H7` (`src/tree.jl`), `C-M1` (`src/solvers/individual.jl`), `C-M2` (`src/lowrank_epn.jl`), `C-L3` (`src/volterra_limits.jl`) |
| `src/diagnostics.jl` | BUGS | `C-M4`, `C-L2` |
| `src/distributions.jl` | BUGS | `C-H1`, `C-H2` (incl. `46d1c24`), `C-L1` |
| `src/experimental.jl` | BUGS | `C-H3` (`46d1c24`), `C-M3` (`46d1c24`) |
| `src/gradients.jl` | BUGS | `C-M6` |
| `src/inference_ncp.jl` | CLEAN | — |
| `src/laplace.jl` | BUGS | `C-H6` (`46d1c24` asymmetry) |
| `src/noise.jl` | CLEAN | — |
| `src/observations.jl` | BUGS | `C-H4` |
| `src/oracles.jl` | BUGS | `C-L4` (`46d1c24`) |
| `src/rare_events.jl` | BUGS | `C-M5`, `C-M7` |
| `src/sensitivity.jl` | BUGS | `C-H5` (`46d1c24`) |

---

## Findings

### High

#### `C-H1`: `_safe_logsurv_inclusive` evaluates point-mass atoms in linear space, silently dropping far-tail atoms and breaking `sample_conditional_residual`, `Truncated`, and `rare_event_exceedance_posterior`
- **Location**: `src/distributions.jl:830-842` (`_safe_logsurv_inclusive`); callers at `src/distributions.jl:752, 775, 777, 1062, 1133, 1196, 1425, 2254, 2703, 2782` and `src/rare_events.jl:989`
- **Reproducer**:
  1. `sample_conditional_residual(SellkeNoise(1, 1), Binomial(1000, 0.01), 1000.0, LANE_INIT, UInt64(1), 0, 1; inclusive = true)`
  2. `_safe_logsurv_inclusive(Poisson(1.0), 200.0)` and `_safe_logccdf(truncated(Poisson(1.0), 200, Inf), 200.0)`
- **Execution Trace**:
  1. Line 832 computes `pa = _dist_has_atoms(d) ? _atom_prob_comp(d, t) : 0.0`, which calls linear-space `Distributions.pdf(d, t)`.
  2. For `Binomial(1000, 0.01)` at `t = 1000.0`: exact $P(X = 1000) = 10^{-2000} > 0$ ($\log P = -4605.17$) and $P(X > 1000) = 0$ (`lc = -Inf`). In Float64, `pdf` underflows to `pa = 0.0`, so `if pa > 0.0` is false and `_safe_logsurv_inclusive` returns **`-Inf`**. Consequently, `sample_conditional_residual(..., inclusive = true)` throws `DomainError` ("`P(D >= a) = 0`") instead of returning `0.0`.
  3. For `Poisson(1.0)` at `t = 200.0`: $P(X = 200) = e^{-1}/200! \approx 4.66 \times 10^{-376}$ ($\log = -864.287$) is $200/201 \approx 99.5\%$ of $P(X \ge 200)$, while $\log P(X > 200) \approx -869.591$. Because `pa == 0.0` in Float64, `_safe_logsurv_inclusive` drops the atom at `200`, returning `lc` (off by $\log(202) \approx 5.31$, or `-Inf` if `logccdf` underflows). This causes `_safe_logccdf(truncated(Poisson(1.0), 200, Inf), 200.0)` to return `0.0` ($S = 1.0$) instead of `-5.308` ($S \approx 0.00495$), `sample_conditional_residual(..., Poisson(1.0), 200.0; inclusive = true)` to draw `0.0` with probability `0%` instead of `99.5%`, and `rare_event_exceedance_posterior` with a discrete `beta_prior` to underestimate `P(β >= 200)` by 202×.
- **Fix Direction**: Implement `_log_atom_prob_comp(d::UnivariateDistribution, t::Float64)::Float64` using `Distributions.logpdf` for discrete/integer-lattice distributions (and log-space recursion for `Dirac`, `Censored`, `Truncated`, `LocationScale`, `MixtureModel`, `DiscreteNonParametric`), and combine `lc` and `lp` via log-sum-exp in `_safe_logsurv_inclusive`.

#### `C-H2`: `Truncated` `_safe_logccdf` & `_inv_logccdf_safe` fail on deep left-tail truncations and bypass the Round 22 `_bounded_discrete_trunc_*` helpers on far-tail discrete truncations
- **Location**: `src/distributions.jl:1052-1085` (`_safe_logccdf`), `src/distributions.jl:2251-2290` (`_inv_logccdf_safe`)
- **Reproducer**:
  1. Left tail: `d = truncated(Normal(50.0, 1.0), 0.0, 10.0)` (or nonnegative `truncated(Gamma(20.0, 1.0), 0.0, 1e-20)`): call `_safe_logccdf(d, 9.99)` and `_inv_logccdf_safe(d, -0.5)` / `draw_dwell(SellkeNoise(1, 1), d, 1, 0, 1)`.
  2. Far-tail discrete (`46d1c24` regression): `d = truncated(Binomial(1000, 0.01), 1000, 1000)` or `truncated(Poisson(1.0), 200, 205)`: call `_safe_logccdf(d, 200.0)` and `_inv_logccdf_safe(d, -0.5)`.
- **Execution Trace**:
  1. **Deep left tail**: For `d = truncated(Normal(50.0, 1.0), 0.0, 10.0)`, $F(10) = \Phi(-40) \approx 1.4 \times 10^{-349}$ underflows Float64 (`d.tp == 0.0`), while $\log F(10) \approx -804.64$, $\log F(9.99) \approx -805.04$ are finite. In `_safe_logccdf(d, 9.99)`, `lc_t = lc_lo = lc_hi = 0.0` (all underflow `-F` to `-0.0`), `l_tp = 0.0`, and `diff_hi = lc_hi - lc_t = 0.0 >= 0.0` returns **`-Inf`** (true $\log S \approx -1.11$, $S \approx 0.330$). In `_inv_logccdf_safe(d, -0.5)`, `a_t = -0.5, b_t = 0.0` yields `target_untrunc = log1p(exp(-0.5)) = +0.474 > 0`, `invlogccdf` returns `NaN`, `_bracket_logccdf_root` sees `_safe_logccdf == -Inf` everywhere and collapses to `lo = 0.0` — so **every** quantile/dwell draw returns `0.0` instead of $\approx 9.983$.
  2. **Round 22 `_bounded_discrete_trunc_*` bypass**: In `_safe_logccdf`, lines 1060-1061 (`lc_t = _safe_logccdf(d.untruncated, t); isfinite(lc_t) || return -Inf`) execute *before* the new line 1065 `if tp <= 1e-12 ... _bounded_discrete_trunc_logccdf(...)`. In `_inv_logccdf_safe`, line 2260 (`elseif isfinite(hi) && isfinite(lc_lo)`) gates the new line 2266 `_bounded_discrete_trunc_inv_logccdf(...)`. Whenever `lc_t` or `lc_lo` is `-Inf` (e.g. `truncated(Binomial(1000, 0.01), 1000, 1000)` unconditionally, or `truncated(Poisson(1.0), 200, 205)` when `logccdf` underflows), both Round 22 helpers are skipped.
- **Fix Direction**:
  1. Check `tp <= 1e-12` and `_bounded_discrete_trunc_bounds(d)` *before* `isfinite(lc_t)` / `isfinite(lc_lo)` early-returns in both `_safe_logccdf` and `_inv_logccdf_safe`.
  2. For general `Truncated` with finite `hi` when `lc_t > -0.5` (or `lc_hi >= lc_t` / `lc_hi >= lc_lo`), mirror `_safe_logcdf_strict` by computing `log S_trunc(t)` and its inverse in `logcdf`-space using `Distributions.logcdf` and `Distributions.invlogcdf`.

#### `C-H3`: Round 22 DSA log-space rewrite left `S` in linear space with `tol_abs = 1e-9`, causing `S -> 0.0` clamping and `-Inf` in `dsa_loglikelihood`
- **Location**: `src/experimental.jl:185-263` (`_dsa_survival_curve_internal`, `dsa_loglikelihood`) [Round 22 `46d1c24` incomplete fix]
- **Reproducer**:
  1. `dsa_loglikelihood(DSASpec(10.0, 1.0, 100.0), [0.5, 1.0], 2.0)` (high initial prevalence / high $H > 745$, where $S(t) = e^{-H(t)}$ underflows Float64).
  2. `dsa_loglikelihood(DSASpec(25.0, 1.0, 0.1), [4.0, 5.0], 6.0)` (moderate $R_0 = 25$, where $S(\infty) \approx e^{-27.5} \approx 1.14 \times 10^{-12} \ll \text{tol\_abs} = 10^{-9}$).
- **Execution Trace**:
  1. Commit `46d1c24` switched `I` to `logI` so `dsa_loglikelihood` stays finite when $I < 10^{-308}$, but kept `S` in linear space (`k1s = -β * s * i1`), used an absolute-scale RK4 error criterion `err <= 1e-9 * max(1.0, S, I_now)` with `s_acc = clamp(s2, 0.0, S)` (lines 236-239), and set `logf_out[idx] = (β > 0.0 && S > 0.0) ? (log(β) + log(S) + logI) : -Inf` (line 262).
  2. Whenever $H(t) > 745$, `S` necessarily underflows to `0.0`, so `logf_out[idx]` becomes `-Inf` and `dsa_loglikelihood` returns **`-Inf`** despite the exact Sellke identity $\log f_T(t) = \log\beta - H(t) + \log I(t)$ being finite.
  3. Even at $R_0 = 25$ ($S \approx 1.14 \times 10^{-12}$), step errors of $10^{-10} < 10^{-9}$ pass `valid_phys` (`s2 >= -1e-9`) and `err <= tol_abs * scale`, clamping `S` to `0.0` (or losing all relative accuracy in `log(S)`), again returning `-Inf` or severely corrupted log-likelihoods.
- **Fix Direction**: Eliminate `S` as a separate linear ODE state using the exact identity $S(t) = \exp(-H(t))$: integrate `(H, logI)` with `dH/dt = β * exp(logI)`, `d(logI)/dt = β * exp(-H) - γ`, set `S_out[idx] = exp(-H)`, `logf_out[idx] = β > 0.0 ? (log(β) - H + logI) : -Inf`, and `f_out[idx] = β > 0.0 ? exp(log(β) - H + logI) : 0.0`.

#### `C-H4`: `_logpmf_binomial` Stirling branch drops $(n - y)\log\frac{n(1-p)}{n-y}$ via `1 - p` and `log(n*q) - log(n-y)` cancellation
- **Location**: `src/observations.jl:476-485` (`_logpmf_binomial`)
- **Reproducer**: `observation_loglikelihood(BinomialReporting(1e-17), [1e20], [2000.0])` (or `Sellke._logpmf_binomial(2000.0, 1e20, 1e-17)`).
- **Execution Trace**:
  1. `yp = 2000 > 1024`, `nyp = 1e20 - 2000 == 1e20 > 1024` enters line 476.
  2. `δ = nf * pf - yf = 1000.0 - 2000.0 = -1000.0`; `abs(δ) = 1000 >= 1e-3 * 2000 = 2.0` enters the `else` branch (line 482).
  3. `qf = 1.0 - 1e-17 == 1.0` in Float64, and `nyf = 1e20`, so `nyf * (log(nf * qf) - log(nyf)) = 1e20 * (log(1e20) - log(1e20)) = 0.0`.
  4. True value of $(n - y)\log\frac{n(1-p)}{n-y} = (n - y)\log\left(1 - \frac{\delta}{n - y}\right) \approx +1000.0$.
  5. `_logpmf_binomial(2000.0, 1e20, 1e-17)` returns **`-1391.0139`** instead of the exact **`-390.9625`** (error of `-1000.0` in log-likelihood, i.e., $e^{-1000}$!). Even at `n = 1e14, y = 2000, p = 1e-11`, 11 digits are lost to cancellation. The symmetric case ($y = n - 2000, 1 - p = 10^{-17}$) has the identical bug in `yf * (log(nf * pf) - log(yf))`.
- **Fix Direction**: In line 482, avoid forming `1 - p` / `log(a) - log(b)` near 1 by using the exact `log1p` identities:
  ```julia
  t1 = _primal_f64(δ) > -0.5 * yp ? yf * log1p(δ / yf) : yf * (log(nf * pf) - log(yf))
  t2 = _primal_f64(-δ) > -0.5 * nyp ? nyf * log1p(-δ / nyf) : nyf * (log(nf * qf) - log(nyf))
  t1 + t2
  ```

#### `C-H5`: Round 22 rewrite of `_summarize_counterfactual` returns `se_diff = 0.0` / bogus `vrf` on nonfinite inputs and overflows `corr` / `diffs` on large finite inputs
- **Location**: `src/sensitivity.jl:382-425` (`_summarize_counterfactual`, called by `compare_interventions` and `compare_couplings`) [Round 22 `46d1c24` regression]
- **Reproducer**:
  1. `Sellke._summarize_counterfactual([NaN, 1.0], [1.0, 2.0])`
  2. `Sellke._summarize_counterfactual([1.5e308, -1.5e308, -1.5e308, -1.5e308], [1.5e308, -1.5e308, -1.5e308, -1.5e308])`
  3. `Sellke._summarize_counterfactual([1e308, -1e308], [-1e308, 1e308])`
- **Execution Trace**:
  1. Line 387 returns `(sum(xs)/n, NaN, 0.0)` when `xs` has any non-finite element — setting `sd = 0.0` instead of `NaN`. For Reproducer 1, `sdd = 0.0`, so `se_diff = 0.0` (claiming zero standard error on `NaN`!) and `vrf` returns `Inf` (since `sda > 0.0`) instead of `NaN`.
  2. For Reproducer 2 (identical finite vectors, true `corr = 1.0`), `mb = -7.5e307`, `sdb = 1.5e308` (finite), but line 405 computes unscaled `x - mb = 1.5e308 - (-7.5e307) = Inf`, giving `max_db = Inf`, `(x - mb) / max_db = NaN`, `sb_s = NaN`, and **`corr = 0.0`** instead of **`1.0`**.
  3. For Reproducer 3 (anti-correlated finite vectors, true `vrf = 0.5`), line 384 overflows `diffs = alt_vals .- base_vals = [-Inf, Inf]`, hitting line 387 (`sdd = 0.0`), so `se_diff = 0.0` and line 421 returns **`vrf = Inf`** instead of **`0.5`**.
- **Fix Direction**: Return `(m, sd_scaled, max_a)` from `_cf_mean_var_scale` (returning `(sum/n, NaN, NaN)` on non-finite inputs); compute `corr` from the already-scaled `(x / max_a - m_s) / max_d` deviations; compute `diffs` statistics using a shared scale `max(max_ab, max_aa)` so `alt - base` and `sd` ratios in `vrf` never overflow; propagate `NaN` to `se_diff`, `corr`, and `vrf` when any input is non-finite.

#### `C-H6`: `laplace_renewal_trajectory` still computes `1 - L_A(H)` and `E[B] - Φ(H)` directly, extinguishing supercritical epidemics for small `I0`
- **Location**: `src/laplace.jl:1775-1803` (`laplace_renewal_trajectory`) [Asymmetric Round 22 `46d1c24` fix]
- **Reproducer**: `laplace_renewal_trajectory(HomogeneousSusceptibility(), 2.0, Exponential(1.0), (0.0, 50.0); S0 = 1.0, I0 = 1e-18, dt = 0.05)`
- **Execution Trace**:
  1. Commit `46d1c24` fixed catastrophic `1 - L_A(H)` cancellation in `laplace_sellke_ode` (`src/laplace.jl:1583-1636`) via `_surv_drop` and `_inf_drop`, but left `laplace_renewal_trajectory` using `C_count_cur = s0f * (1.0 - Float64(survival_laplace(m, H_cur)))` (lines 1776, 1789) and `C_eff_cur = s0f * (eb - Float64(infectivity_laplace(m, H_cur)))` (lines 1777, 1790).
  2. At step 1, `H_cur = 0.05 * 2.0 * 1e-18 = 1e-19`. `exp(-1e-19) == 1.0` in Float64, so `1.0 - 1.0 == 0.0` gives `C_count_cur = dCc = dCe = 0.0` at every single step.
  3. The supercritical $R_0 = 2.0$ epidemic produces zero secondary infections (`S[end] == 1.0`, `I[end] ≈ 0.0`) instead of reaching its true final size $\approx 0.797$.
- **Fix Direction**: Hoist `_surv_drop` and `_inf_drop` to module-level helpers (adding cancellation-free `expm1` branches for `InverseGaussianFrailty` and `DegreePGF` `Geometric`/`NegativeBinomial`/`DiscreteNonParametric`), use them in `laplace_renewal_trajectory`, and compute `R_vec[n+1] = max(0.0, r0f + (i0f + C_count_cur) - I_vec[n+1])`.

#### `C-H7`: `_FenwickPool` fails to rescale upward when `tree_tot` drops into subnormals, silently zeroing active donor weights
- **Location**: `src/tree.jl:155-167` (`_fenwick_sample`) [Round 22 `46d1c24` incomplete fix — Shared Diff Audit]
- **Reproducer**:
  ```julia
  fp = Sellke._FenwickPool(8)
  Sellke._fenwick_insert!(fp, 1, 1e308); Sellke._fenwick_insert!(fp, 2, 1e308)
  Sellke._fenwick_insert!(fp, 3, 2e-11); Sellke._fenwick_insert!(fp, 4, 2e-12)
  Sellke._fenwick_remove!(fp, 1); Sellke._fenwick_remove!(fp, 2)
  # Remaining raw weights: node 3 => 2e-11 (prob 10/11), node 4 => 2e-12 (prob 1/11)
  Sellke._fenwick_sample(fp, 0.95)  # returns 3 for ALL u ∈ (0, 1); node 4 is never sampled!
  ```
- **Execution Trace**:
  1. Inserting nodes 1 & 2 (`1e308`) triggers `_fenwick_rescale_from_raw!`, setting `fp.scale_exp = -exponent(1e308) - 16 = -1039` ($2^{-1039} \approx 7.98 \times 10^{-313}$).
  2. Node 3 scales to `ldexp(2e-11, -1039) ≈ 1.60e-323` (~3 subnormal ULPs > 0), while node 4 scales to `ldexp(2e-12, -1039) ≈ 1.60e-324 < 0.5 * 2^-1074`, which underflows to **`0.0`**.
  3. After removing nodes 1 & 2, `_fenwick_sample` reads `tree_tot = fp.tree[n] ≈ 1.60e-323 > 0.0`. Because line 161 only rescales when `tree_tot <= 0.0`, `_fenwick_rescale_from_raw!` is never invoked.
  4. Node 4 retains scaled weight `0.0` and is **never sampled** (probability `0.0` instead of `1/11`), and node 3's weight only has 2 bits of precision.
- **Fix Direction**: In `_fenwick_sample`, trigger `_fenwick_rescale_from_raw!(fp)` whenever `fp.scale_exp != 0 && tree_tot < 1e-100` (after rescaling, `tree_tot >= 2^-16 ≈ 1.5e-5`, so no thrashing occurs and normal precision is restored well before subnormal underflow).

---

### Medium

#### `C-M1`: `_individual_inner_loop!` overflows `group_h[a]` when `b_c * u_eff` has binary exponent `2047`
- **Location**: `src/solvers/individual.jl:1426-1431` (`_individual_inner_loop!`) [Round 22 `46d1c24` regression — Shared Diff Audit]
- **Reproducer**: Level-1 model with `l1_B[a, c_col] = 1e308` and `u_eff[l1_inf[c_col]] = 1e308` (e.g. extreme infectivity multiplier `Dirac(1e308)`).
- **Execution Trace**:
  1. `frexp(1e308) = (0.556268..., 1024)`, so `e_max = 2048`, `mb * mu ≈ 0.30943`, `frexp(s_tot) = (0.61887..., -1)`, giving `e_tot = 2047`.
  2. Line 1428 clamps `e1 = clamp(2047 ÷ 2, -1020, 1022) = 1022`, so `e2 = 2047 - 1022 = 1025`.
  3. Line 1430 evaluates `ldexp(0.61887..., 1025) = 1.2377 * 2^1024 == Inf` (overflows `floatmax(Float64)`!), even though `ldexp(1.0, 1023) ≈ 8.99e307` and `ldexp(0.61887..., 1024) ≈ 1.11e308` are both finite.
- **Fix Direction**: Clamp `e1` to `(-1020, 1023)` (since `ldexp(1.0, 1023) < floatmax(Float64)` and `ldexp(ms, 1024) <= floatmax(Float64)` for all `ms ∈ [0.5, 1.0)`), keeping `group_h[a]` and `group_h_scale[a]` finite for all `e_tot <= 2047`.

#### `C-M2`: `simulate_correlated_traits` multiplies `m_ratio * tr.B[i]` before `ldexp`, overflowing large finite infectivity traits
- **Location**: `src/lowrank_epn.jl:1912-1915` (`simulate_correlated_traits`) [Round 22 `46d1c24` regression — Shared Diff Audit]
- **Reproducer**: `simulate_correlated_traits(DiscreteCorrelatedTraits([0.5, 0.5], [1.0, 1.0], [1.5e308, 1.5e308]), 1, 1, 1.5, Exponential(1.0), (0.0, 1.0); N = 1.0)`
- **Execution Trace**:
  1. `mβ, eβ = frexp(1.5) = (0.75, 1)`, `mN, eN = frexp(1.0) = (0.5, 1)`, so `m_ratio = 0.75 / 0.5 = 1.5`, `e_ratio = 0`.
  2. `ea_max = 0`, `eb_max = 1023`, `k_sus = 511`, `k_inf = -511`.
  3. Line 1914 computes `W_inf[i, 1] = ldexp(m_ratio * tr.B[i], k_inf)`. Because `m_ratio * tr.B[i] = 1.5 * 1.5e308 = 2.25e308 == Inf` is evaluated *before* `ldexp(..., -511)`, `W_inf[i, 1]` becomes `Inf` and `LowRankContact(W_sus, W_inf)` throws `ArgumentError`.
- **Fix Direction**: Apply `ldexp` before multiplying by `m_ratio`: `W_inf[i, 1] = ldexp(tr.B[i], k_inf) * m_ratio` (since `eb_max + k_inf <= 1020`, `ldexp(tr.B[i], k_inf) <= 2^1021` and multiplying by `m_ratio < 2.0` cannot overflow).

#### `C-M3`: `_add_scaled_h!` in `lowrank_final_size` erases `Inf` dwell hazards when combined with large finite hazards
- **Location**: `src/experimental.jl:67-90` (`_add_scaled_h!` inside `lowrank_final_size`) [Round 22 `46d1c24` regression]
- **Reproducer**: `LowRankMixing([1.0; 1.0;;], [1e200; 1.0;;])` with `initial_infected = [1, 2]` and `dwell_dist = DiscreteNonParametric([1e200, Inf], [0.5, 0.5])` (whenever one initial infective draws `1e200` and the other draws `Inf`).
- **Execution Trace**:
  1. In Julia Base, `frexp(Inf) === (Inf, 0)`.
  2. For the `Inf` draw (`w = 1.0, τ = Inf`): `mp = Inf`, `e_new = 1`.
  3. For the large finite draw (`w = 1e200, τ = 1e200`): `e_new = 1329`.
  4. Whichever order they are added:
     - `Inf` first (`he[r] = 1`), then `1e400` (`e_new = 1329 >= 1`): `sh = 1 - 1329 = -1328 < -1074`, so line 78 (`sh >= -1074 ? ldexp(hv[r], sh) : 0.0`) drops `hv[r] == Inf` to `0.0` and overwrites `hv[r]` with finite `mp`!
     - `1e400` first (`he[r] = 1329`), then `Inf` (`e_new = 1 < 1329`): `sh = 1 - 1329 = -1328 < -1074`, so line 84 drops `mp == Inf` to `0.0`!
- **Fix Direction**: Add `isinf(hv[r]) && return nothing` and `if isinf(w) || isinf(τ); hv[r] = Inf; he[r] = 0; return nothing; end` at the top of `_add_scaled_h!`.

#### `C-M4`: `_gamma_logq_ad` returns `-Inf` (with zero Dual derivative) for very small shape `a` when `z < a + 1`
- **Location**: `src/diagnostics.jl:600-620` (`_gamma_logq_ad`)
- **Reproducer**: `Sellke._gamma_logq_ad(1e-18, ForwardDiff.Dual(0.5, 1.0))` (triggered via `loglikelihood_sellke_path` with `Gamma(1e-18, θ)` dwell on a right-censored sojourn `τ_c = 0.5`).
- **Execution Trace**:
  1. `a_primal = 1e-18 <= 400.0` and `z_primal = 0.5 < a_primal + 1.0 = 1.0` enters the `P(a, z)` series branch (lines 600-620).
  2. Exact $P(10^{-18}, 0.5) = 1 - 10^{-18} E_1(0.5) + O(10^{-36}) \approx 1 - 5.60 \times 10^{-19}$, which rounds to `1.0` in Float64 (`p_val >= one(T)`).
  3. Line 620 returns **`Dual(-Inf, 0.0)`** instead of the true $\log Q(10^{-18}, 0.5) \approx \text{Dual}(-42.0268, -2.1671)$ (and even at `a = 1e-10, z = 0.5`, `log1p(-p_val)` loses ~10 digits of precision).
- **Fix Direction**: Fall back to the Lentz continued fraction branch (lines 622-652, which converges rapidly for all `z > 0` when `a << 1` without `1 - P` cancellation) whenever `z_primal < a_primal + 1.0` produces `_primal_f64(p_val) > 0.9` (or directly when `a_primal < 0.25 && z_primal > 0.1`).

#### `C-M5`: `_summarize_rare_estimates` underflows `se * se` to `0.0`, returning `vrf = Inf` for finite rare-event probabilities below `~1e-162`
- **Location**: `src/rare_events.jl:343-349` (`_summarize_rare_estimates`)
- **Reproducer**: `Sellke._summarize_rare_estimates(vcat(fill(log(1e-165), 1000), fill(log(1.2e-165), 1000)), :rb_esscher, 0.5, 20)` (or any `rare_event_final_size` run whose estimate is $\sim 10^{-165}$ with finite relative error $\sim 0.1$).
- **Execution Trace**:
  1. `prob ≈ 1.1e-165 > 0`, `se ≈ 2.2e-167 > 0`, `rel_err = se / prob ≈ 0.002` (all normal Float64s).
  2. Line 344 computes `(prob * (1.0 - prob)) / (M * se * se)`.
  3. `se * se ≈ 5e-334` underflows to **`0.0`**, so `M * se * se == 0.0` and `vrf` becomes **`Inf`** instead of the finite true value $(1 - p) / (M \cdot \text{rel\_err} \cdot \text{se}) \approx 1.1 \times 10^{166}$.
- **Fix Direction**: Compute `vrf = (1.0 - prob) / (Float64(M) * rel_err * se)` (or `exp(-lmax) * (1.0 - prob) * s_mean / (Float64(M) * s_se * s_se)`).

#### `C-M6`: `auxiliary_path_gradient` does not check `_is_rx_enabled` on base-trajectory propensities, allowing disabled reactions to fire and drive species counts negative
- **Location**: `src/gradients.jl:798-813` (`auxiliary_path_gradient`)
- **Reproducer**: An autonomous Markovian Catalyst model with a non-mass-action / `only_use_rate = true` reaction (e.g. `k, S --> I, [only_use_rate = true]`) passed to `auxiliary_path_gradient`.
- **Execution Trace**:
  1. Unlike `_run_split_coupled_ctmc` (lines 572-581) and `simulate_split_coupled` (`src/sensitivity.jl:956-965`), line 799 computes `rj = ra[j] > 0.0 ? ra[j] : 0.0` without gating on `_is_rx_enabled(ad.reactions[j], u)` or rejecting negative/non-finite propensities.
  2. Once `u[S] == 0`, `ra[j] == k > 0` remains positive, so lines 844-847 execute reaction `j` anyway, driving `u[S]` negative (`-1, -2, ...`) and launching corrupted continuation states `u_pert_s` on line 884.
- **Fix Direction**: Gate `ra[j]` with `_is_rx_enabled(ad.reactions[j], u)` and validate `isfinite(raw) && raw >= -1e-12` (matching `_run_split_coupled_ctmc` lines 572-581).

#### `C-M7`: `_log_dwell_lr` produces `Inf - Inf = NaN` for underflowing small-shape `Weibull` dwells, which `_summarize_rare_estimates` silently converts into `prob = 0.0`
- **Location**: `src/rare_events.jl:272-286` (`_log_dwell_lr`), `src/rare_events.jl:325-331` (`_summarize_rare_estimates`)
- **Reproducer**: `rare_event_final_size(10, 1, 0.1, Weibull(0.04, 1.0), 3; method = :rb_esscher, tilt = 0.5, n_samples = 100)` (whenever any draw produces `x == 0.0`, e.g. `u = 2^-53 => e^(1/0.04) = (1.1e-16)^25 == 0.0` in Float64).
- **Execution Trace**:
  1. `_log_dwell_lr` falls through to line 284 (`logpdf(d_orig, x) - logpdf(d_tilt, x)`).
  2. For `Weibull(0.04, θ)` at `x == 0.0`, `logpdf` is `+Inf` for both `d_orig` and `d_tilt`, yielding `Inf - Inf == NaN`, so `log_est[rep] = NaN`.
  3. In `_summarize_rare_estimates`, `lmax = maximum(log_est)` returns `NaN`; line 326 (`if !isfinite(lmax)`) treats `NaN` identically to `-Inf` ("zero observed hits") and silently returns **`prob = 0.0`**.
- **Fix Direction**: Add the exact `log(x)`-free `Weibull` closed form to `_log_dwell_lr`:
  `α * log(θ1 / θ0) - ((x / θ0)^α - (x / θ1)^α)`, and explicitly handle `any(isnan, log_est)` in `_summarize_rare_estimates` (returning `NaN` or throwing rather than reporting `prob = 0.0`).

---

### Low

#### `C-L1`: `weibull_mean_cv` loses ~8 digits of accuracy (`~5.7e-5` relative error) and jumps discontinuously below `cv = 1e-4`
- **Location**: `src/distributions.jl:242-246, 268-270` (`weibull_mean_cv`)
- **Reproducer**: `w = weibull_mean_cv(1.0, 9.99e-5); abs(std(w)/mean(w) - 9.99e-5) / 9.99e-5` (and `ForwardDiff.derivative(cv -> shape(weibull_mean_cv(1.0, cv)), 9.99e-5)`).
- **Execution Trace**: For `cv < 1e-4`, lines 245 & 269 use only the 1-term asymptotic $k = \pi / (\sqrt{6}\,\text{cv})$, omitting the $O(\text{cv})$ correction $\frac{\zeta(3)}{\zeta(2)} \frac{\sqrt{6}}{\pi} \text{cv} \approx 0.570\,\text{cv}$ from $\log\Gamma(1 + 2/k) - 2\log\Gamma(1 + 1/k) = \zeta(2)/k^2 - 2\zeta(3)/k^3 + \cdots$. At `cv = 9.99e-5`, relative error jumps from `< 1e-12` (at `cv = 1.001e-4`) to `5.7e-5`.
- **Fix Direction**: Include the $O(\text{cv})$ and $O(\text{cv}^2)$ asymptotic terms ($x = x_0 (1 + c_1 x_0 + c_2 x_0^2)$ with $x_0 = \sqrt{6}\,\text{cv}/\pi$, $c_1 = \zeta(3)/\zeta(2)$, $c_2 = \frac{5}{2} c_1^2 - \frac{7\zeta(4)}{2\zeta(2)}$) and/or lower the switchover threshold to `cv < 1e-6`.

#### `C-L2`: `_logcdf_inclusive_ad` underflows deep left-tail Float64 CDFs to `-Inf`
- **Location**: `src/diagnostics.jl:838-843` (`_logcdf_inclusive_ad`)
- **Reproducer**: `Sellke._logcdf_inclusive_ad(Normal(50.0, 1.0), 10.0)` or `_logpdf_ad(censored(Normal(50.0, 1.0), 10.0, Inf), 10.0)` (or `censored(Gamma(20.0, 1.0), 1e-20, Inf)` at `x = 1e-20`).
- **Execution Trace**: Line 841 computes `p = _safe_cdf(d, x_eff)` in linear space. For `Normal(50.0, 1.0)` at `10.0`, $\Phi(-40) \approx 1.4 \times 10^{-349}$ underflows to `p = 0.0`, so line 842 returns **`-Inf`** instead of `logcdf(Normal(50.0, 1.0), 10.0) ≈ -804.64`.
- **Fix Direction**: When `p == 0.0` (for non-compound or unwrapped distributions, or via a `_safe_logcdf` helper), fall back to `Float64(Distributions.logcdf(d, x_eff))`.

#### `C-L3`: `_atom_interval_prob_volterra` returns `0.0` for far-tail `Truncated` discrete distributions where `d.tp == 0.0`
- **Location**: `src/volterra_limits.jl:165-170` (`_atom_interval_prob_volterra`) [Round 22 `46d1c24` — Shared Diff Audit]
- **Reproducer**: Competing Volterra FLLN/FCLT kernel with `d = truncated(Poisson(1.0), 200, 205)` competing against another clock.
- **Execution Trace**: `d.tp` underflows to `0.0` in Float64, so line 169 (`tp > 0.0 || return 0.0`) returns `0.0` for every atom in `[200, 205]` even though `_dist_surv_at` drops from `1.0` to `0.0` across `[200, 205]`, triggering the `"Volterra competing-clock weights vanished despite positive initial-cohort exit mass"` `ErrorException`.
- **Fix Direction**: When `tp <= 1e-200`, compute the truncated atom probability in log-space (reusing `_bounded_discrete_trunc_bounds` / `_log_atom_prob_comp`).

#### `C-L4`: `_ball_laplace_bigfloat` computes `0 * Inf = NaN` for degenerate `LocationScale(μ, 0.0, Dirac(Inf))`
- **Location**: `src/oracles.jl:694-700` (`_ball_laplace_bigfloat`) [Round 22 `46d1c24` — Shared Diff Audit]
- **Reproducer**: `ball_final_size_exact(5, 1, 2.0, 6, LocationScale(1.0, 0.0, Dirac(Inf)))`
- **Execution Trace**: Line 699 computes `vb = BigFloat(1.0) + BigFloat(0.0) * BigFloat(Inf) = NaN`, so `ϕ(θ) = NaN` and `ball_final_size_exact` throws a numerical-instability `ErrorException` instead of returning the exact `Dirac(1.0)` final-size PMF (unlike `dwell_laplace`, which checks `σ_ls == 0.0` first on `src/laplace.jl:2062`).
- **Fix Direction**: Add `σb == zero(BigFloat) && return (θ -> (θ == zero(BigFloat) ? one(BigFloat) : (isinf(μb) ? zero(BigFloat) : exp(-θ * μb))), true)` at the start of the `LocationScale` branch in `_ball_laplace_bigfloat`.

---

## Performance Inefficiencies (Non-Bug)

1. **`src/distributions.jl:1649-1689` (`surrogate_rates_competing`)**: Runs `K + 1` independent adaptive Gauss–Legendre quadratures per knot subinterval (`mean_min` plus each of the `K` continuous routes), re-evaluating the exact same survival products `_surv_strict_comp(dists[j], t)` up to `K + 1` times per quadrature node instead of computing all integrands jointly in one pass.
2. **`src/gradients.jl:905-1019, 1207-1234` (`_sim_network_sir_markov` / `randomized_cavity_gradient`)**: Scans all `N` nodes linearly at every event ($O(N^2)$ per cavity simulation, $O(k_{\text{use}} N^2)$ per replicate) even for sparse contact matrices `W`, instead of maintaining sparse adjacency lists and a min-heap of pending events.
