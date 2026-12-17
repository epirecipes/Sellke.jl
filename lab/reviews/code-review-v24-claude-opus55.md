# Sellke.jl Round 24 audit: HEAD diff (`b61ab69`) and Slice C

## Summary

| Critical | High | Medium | Low | Doc | Total |
|---|---|---|---|---|---|
| 0 | 1 | 1 | 10 | 0 | 12 |

- **No reproducer has been run:** Julia execution was denied in this session. Every "traced" value comes from reading the source (including Distributions 0.25.136) and hand arithmetic, so run each reproducer before making it a regression test.
- **Origin:** nine findings are gaps or regressions in `b61ab69`. C-L4 and C-L8 are strict regressions, where the code before Round 23 was correct. C-H1, C-L1 and C-L6 predate the commit.
- **Severity:** I graded by how likely the triggering input is. Several Low items are leftovers of fixes that earlier rounds graded High or Medium, so you may want to regrade them when merging.
- **Scope:** I did not open the other two Round 24 reports, and I changed nothing in the repository.

| Scope | Status |
|---|---|
| HEAD diff (`src` + `ext`) | C-M1, C-L2, C-L3, C-L4, C-L5, C-L7, C-L8, C-L9, C-L10 |
| `src/diagnostics.jl` | C-L1 |
| `src/distributions.jl` | C-H1, C-M1, C-L4, C-L5, C-L8 |
| `src/experimental.jl` | CLEAN |
| `src/gradients.jl` | CLEAN |
| `src/inference_ncp.jl` | C-L9 |
| `src/laplace.jl` | C-L3, C-L6 |
| `src/noise.jl` | CLEAN |
| `src/observations.jl` | CLEAN |
| `src/oracles.jl` | CLEAN |
| `src/rare_events.jl` | CLEAN |
| `src/sensitivity.jl` | CLEAN |

C-L7 is in `src/convert.jl`; C-L2 and C-L10 are in `src/solvers/`. Those files are in scope only through the HEAD diff.

## Findings

### Critical

None.

### High

#### C-H1: Truncated shifted-lattice laws are normalized with the wrong mass
- **Where:**
  - `src/distributions.jl`: `_safe_ccdf` 1021-1028, `_atom_prob_comp` 1368-1372, `_log_atom_prob_comp` 941-943, `_safe_logcdf_strict` 771-773, `_safe_logccdf` 1249-1262, `_prob_at_inf` 1306-1308, `_inv_logccdf_safe` 2547-2568.
  - The same pattern is in `src/solvers/final_size.jl:1519-1525` and `src/volterra_limits.jl:168-170`.
- **Reproducer:** `d = truncated(1.0 + 0.1*Poisson(3.0), 1.0, 1.2)`. Atoms 1.0, 1.1 and 1.2 are all inside the window, because `1.0 + 0.1*2 == 1.2` in Float64.

| Quantity | Traced | Expected |
|---|---|---|
| Normalizer `d.tp` | 0.199148 | 0.423190 |
| `_safe_ccdf(d, 1.0)` | 1.0 (clamped from 1.875) | 0.882353 |
| `_safe_ccdf(d, 1.1)` | 1.0 (clamped from 1.125) | 0.529412 |
| `_atom_prob_comp` at 1.0, 1.1, 1.2 | 0.25, 0.75, 1.0 (sum 2.0) | 0.117647, 0.352941, 0.529412 |
| `draw_dwell` | 1.2 on every draw | mean 1.141176 |
| Rate of `d` in `surrogate_rates_competing([d, Dirac(100.0)])` | 0.8333 | 0.8763 |

- **Cause:**
  - Upstream `truncated` computes `tp` from the raw `z = (x-μ)/σ` (`truncate.jl:63-79`, `locationscale.jl:177-180`). Here `z = 1.9999999999999996`, so the atom at 1.2 is left out of `tp`.
  - The package's own helpers snap `z` to 2 (`_affine_inv_snap`) and include that atom, so numerator and denominator describe different windows.
  - In the sampler, the target survival always falls between S(2) = 0.5768 and 0.7760, below S(1) = 0.8009. That forces k = 2 on every draw.
- **Reach:**
  - `upper = 1.4` gives 0.647232 instead of 0.815263. `lower = 1.1` alone gives 0.800852 instead of 0.950213.
  - `AgeDensity` with a shifted-lattice source and finite `max_age` builds the same kind of law.
  - `loglikelihood_sellke_path` uses its own snapped normalizer, so it disagrees with the simulator.
  - R22-H9 concerned the same lattice and was graded High. Existing truncated-lattice tests use only dyadic σ.
- **Fix:** when `_dist_has_atoms(d.untruncated)`, compute the normalizer as `_surv_inclusive_comp(u, lo) - _safe_ccdf(u, hi)`, or use the log form already there for `tp <= 1e-200`. Do not read `d.tp`.

### Medium

#### C-M1: Low-mass discrete windows lose atoms below the 1e-15 quantile
- **Where:** `src/distributions.jl:1588-1601`, `_collect_discrete_atoms!` (incomplete R23-H9).
- **Reproducer:** `surrogate_rates_competing([truncated(Poisson(100.0), 0, 31), Exponential(1000.0)])`

| Quantity | Traced | Expected |
|---|---|---|
| Probabilities | 0.95662, 0.04338 | 0.969894, 0.030106 |
| Mean minimum | 30.5244 | 30.1056 |
| Rates | 0.031340, 1.4212e-3 | 0.0322165, 1.0e-3 |

- **Cause:** enumeration starts at `quantile(d, 1e-15) - 1`, and falls back to the support minimum only if that exceeds `k_cap`. Here the quantile is 32, so the start is 31, equal to `k_cap`. Only atom 31 is kept, and 30.6% of the window's mass is dropped. An upper bound of 32 loses 9.6% and 33 loses 3.1%; 30 is correct.
- **Second site:** `sample_conditional_residual` (2937-2972). With `truncated(LocationScale(0.0, 0.5, Poisson(100.0)), 0.0, 15.5)` at age 1.0, it always picks 15.5, whose true probability is 69.4%.
- **Fix:** take the quantile relative to window mass, e.g. `invlogcdf(d, logcdf(d, k_cap) + log(1e-15))`. Alternatively, start at the support minimum whenever `cdf(d, k_cap)` is tiny.

### Low

#### C-L1: Path likelihood is `-Inf` for deep-left-tail truncated dwells
- **Where:** `src/diagnostics.jl:1080-1081`, `_trunc_logZ_ad`. It propagates through the Truncated branches of `_logpdf_ad` (1180-1181), `_logccdf_ad` (1333-1343) and `_logsurv_ge_ad` (1508-1518). R22-H11 and R23-H9 did not cover this site.
- **Reproducers:**
  - `_logpdf_ad(truncated(Poisson(1000.0), 0, 2), 2.0)` gives `-Inf`; expected about -0.0020.
  - `_logpdf_ad(truncated(Normal(50.0, 1.0), 0.0, 10.0), 9.99)` gives `-Inf`; expected about 3.289.
- **Effect:** the simulator draws these dwells correctly, but `loglikelihood_sellke_path` then returns `-Inf` for every path it produced.
- **Cause:** both log-survivals round to 0.0, so `lbp >= lap` returns `-Inf` without trying log-cdf space.
- **Fix:** before returning `-Inf`, use a log-cdf difference, plus bounded log-PMF normalization for discrete bases, as `_safe_logccdf` does.

#### C-L2: Overflow of `e/α` for tiny susceptibility is still mishandled
This is an incomplete R23-M7. The base model is that fix's own test: `S [susceptibility = Dirac(1e-310)]`, `β*I, S --> I`, `~ Dirac(1.0), I --> R`, S=5, I=1000, β=1e308.

- **(a) Instant reinfection:** `_insert_reentrant!`, `src/solvers/individual.jl:1107-1113`; consumers `individual.jl:1637-1647` and `discrete.jl:1527-1546`.
  - Add `ω, R --> S` to the model. The overflow record stores `(e, α)` but not the pressure at re-entry, so re-entrants are charged all pressure since `t0`.
  - By t=1 that is at least 10, so re-entrants with 0.018 < e < 10 (about 98%) are reinfected with zero delay while I > 0.
  - The correct hazard is 0.01·I, so instant reinfection should have probability zero.
- **(b) `SellkeNetwork` with `MultiLayer` global mixing:** `network.jl:563-571, 624-629, 661-669, 907-912`.
  - A node with `Q = Inf` and no infectious neighbour gets heap key `Inf`, so global pressure can never infect it.
  - After re-entry, `_node_dt_from_hazard` (486-498) subtracts global pressure accrued since `t0`.
- **(c) Permanent immunity remains** in three places:
  - `SellkeNetwork` households: `network.jl:1024, 1060, 1230, 1411`.
  - `SellkeDiscrete` network graphs: `discrete.jl:2615, 2829, 3269, 3469`.
  - `SellkeDiscrete` households: `discrete.jl:3662, 3949, 4298, 4398`.
- **(d) `SellkeHybrid`:** its pools fill `overflow_heaps`, but `hybrid.jl` never reads them, so those individuals are immune.
- **(e) `beta_interval` contradicts `final_size`:** `final_size.jl:1102` and `1204` still use `e/α`.
  - With `z_obs = 5` it returns `BetaInterval(Inf, Inf, false, …)`.
  - The exact lower bound is finite, about e·1e307.
- **Fix:**
  - Store the pressure offset (value and exponent) at re-entry.
  - Use `(e, α)` records with `_fs_pressure_reaches_het` and `_fs_div_scaled_denom` in the remaining engines.
  - Use scaled division in `beta_interval`.

#### C-L3: Laplace final size loses precision for small outbreaks
- **Where:** `src/laplace.jl:1323-1328` (`delta_phi`), `1339, 1366, 1398, 1432, 1459, 1490, 1497` (`xatol`) and `1500-1501`, all in `_solve_laplace_fixed_point`. R23-H14 fixed the ODE and renewal solvers but not this one.
- **Reproducer:** `laplace_final_size(GammaFrailty(2.0), 0.5; i0 = 1e-17)` gives a `final_size` of 0 or at least 1.1e-16; expected 1e-17. With `i0 = 0` and R0 = 1 + 1e-8, rounding noise (5.5e-17) exceeds the signal (3.3e-17), so the relative error is of order 1.
- **Cause:** `eb - infectivity_laplace(m, h)` and `s0f - s_fin` cancel, and `xatol = 1e-14` is absolute.
- **Fix:** use `_laplace_inf_drop` and `_laplace_surv_drop` for both differences, with a purely relative root tolerance.

#### C-L4: Left-censored lattice atoms lose mass in log space (strict regression)
- **Where:** `src/distributions.jl:883-889`, `_log_atom_prob_comp`, Censored branch (from R23-H8).
- **Reproducer:** `Sellke._safe_logsurv_inclusive(censored(1.0 + 0.1*Poisson(3.0); lower = 1.2), 1.2)` gives log(0.775958) = -0.2537; expected 0.0.
- **Effect:** take `MixtureModel([that law, Dirac(2.0)], [0.5, 0.5])` at age 1.2. `sample_conditional_residual(...; inclusive = true)` picks the censored component with probability 0.437 instead of 0.5. `hybrid.jl:3915` and `4022` can pass `inclusive = true`.
- **Cause:** line 884 uses raw `Distributions.logcdf`, which misses the atom at 1.2. The earlier code used the snapped `_safe_cdf`.
- **Fix:** use `log(_safe_cdf(...))` first, and raw `logcdf` only when that underflows to 0.

#### C-L5: Scaled Pareto tail is cut off at `floatmax`
- **Where:** `src/distributions.jl:1952-1988` (cut-offs at 1958 and 1973), `surrogate_rates_competing` (incomplete R23-H10).
- **Reproducer:** `surrogate_rates_competing([LocationScale(0.0, 2.0, Pareto(1.001, 1.0)), Dirac(Inf)])` gives a mean minimum of about 1017.8; expected 2002.0. The rate is 1.97 times too high. The error is negligible for shape above about 1.01, and the plain `Pareto` closed form is correct.
- **Cause:** after the power substitution, `isfinite(t) || return 0.0` discards every node with `t > floatmax`. That is 51% of the tail integral here.
- **Fix:** for overflowing `t`, use the limiting constant integrand, or add the analytic remainder.

#### C-L6: `remaining_susceptibility_var` uses a step with a unit floor
- **Where:** `src/laplace.jl:1273-1277`, `MultiHitThreshold` method (pre-existing, exported).
- **Reproducer:** `remaining_susceptibility_var(MultiHitThreshold(Gamma(2.0, 1e-6)), 1e-6)` gives -8.33e10; expected -2.5e11.
- **Cause:** `δ = max(1e-6, 1e-5*max(1.0, abs(Hp)))` is 1e-5 here, ten times the distribution's scale.
- **Fix:** scale δ to `Hp` and the distribution's scale. For Gamma, use the analytic form -h·(h + (α-1)/H - 1/θ).

#### C-L7: Nearly deterministic Weibull becomes a single exponential stage
- **Where:** `src/convert.jl:238-242` (`_dist_cv2_safe`) with `277-278` (`_moment_matched_erlang`) (incomplete R23-L5).
- **Reproducer:** `_moment_matched_erlang(Weibull(5e8, 1.0))` gives `k = 1` (CV 1); expected `k = 50`, since the true CV is about 2.6e-9.
- **Cause:** `1 + 2/α` and `1 + 1/α` round inconsistently, so the squared CV comes out as -1.2e-16 and `cv2 < 0.0` selects one stage. This affects only some shapes above about 1e8.
- **Fix:** use (π²/6)/α² for large α, or treat a tiny negative value as 0.

#### C-L8: `weibull_mean_cv` returns infinite shape for tiny CV (strict regression)
- **Where:** `src/distributions.jl:250, 280` (from R23-L9).
- **Reproducer:** `weibull_mean_cv(1.0, 1e-170)` gives `Weibull(Inf, 1.0)`; expected shape 1.2825e170, as before Round 23. `cv = 2e-162` gives 4.5e161 instead of 6.41e161. The Dual path takes the square root of a zero primal, so its derivative is non-finite.
- **Cause:** `sqrt(log1p(cv0*cv0)/ζ2)` underflows through `cv²`.
- **Fix:** `x0 = cv0*(1 - cv0^2/4)/sqrt(ζ2)`, and the same on the Dual path.

#### C-L9: One-sided prior bijection does not round-trip at wide spans
- **Where:** `src/inference_ncp.jl:638-641, 645-648` (`_to_unconstrained`) vs `718-723` (`_from_unconstrained`) (incomplete R23-L7).
- **Reproducer:** for `_PriorBijection(-1.5e308, Inf)` and x = 1.5e308, the forward map gives η ≈ 710.295 and the inverse returns `(Inf, -Inf)`. Expected `(1.5e308, 710.295)`.
- **Effect:** under `truncated(Normal(0.0, 1e308), -1.5e308, Inf)`, everything above 2.98e307 (about 41% of prior mass) is unreachable.
- **Cause:** the new branches produce η above log(floatmax) by construction, and the inverse treats an overflowing `exp(η)` as infinite.
- **Fix:** when `exp(η)` overflows, use `x = 2*(0.5*lo + exp(η - log(2)))` while finite, and mirror it for the upper bound.

#### C-L10: Infectivity totals still overflow in household and global-mixing engines
- **Where** (incomplete R23-M8):
  - `_simulate_households`: `network.jl:1129-1133, 1204, 1214, 1226, 1372`.
  - `MultiLayer` global mixing: `network.jl:443, 654, 665-666`.
  - Discrete households: `discrete.jl:3764-3770, 4063, 4067, 4118`.
- **Reproducer:** R23-M8's donors, `I [infectivity = Dirac(1e308)]`, with `β*I, S --> I`, `~ Dirac(1.0), I --> R`, S=5, I=2, β=1.0, tspan (0,1). Solve with `SellkeNetwork(Households(fill(1, 7); β_global = 7e-310, β_local = 0.0); initial_infected = [1, 2])`.
- **Traced:** all five susceptibles are infected at t = 0.0.
- **Expected:** a per-person hazard of 0.02, so the two founders infect nobody over [0,1] with probability 0.905.
- **Cause:** `I_eff_tot` = 1e308 + 1e308 = `Inf`, so `λ_glob = Inf` and every waiting time is 0.
- **Fix:** carry a scale exponent for these totals (reuse `_add_u_eff_scaled!` and `_scaled_prod_exp`), or accumulate infectivity relative to its maximum.

### Doc

None.

## Performance Inefficiencies (Non-Bug)

- **Repeated log-PMF tables:** `_bounded_discrete_trunc_logccdf` (`distributions.jl:1109-1137`) and `_log_atom_prob_comp` (916-937) rebuild up to 10,001 terms per call, the latter twice. Enumerating the atoms of a window with `tp <= 1e-12` is therefore quadratic. Cache the table once per distribution.
- **Forced rescans:** `_sub_u_eff_exact!` (`individual.jl:157`) compares against `1e-12*max(1.0, w_s)`. When total remaining infectivity is below 1e-12, every removal rescans the whole event heap. The result stays correct; a relative floor would avoid it.
- **Redundant simulation:** `_centered_or_asis_mcmc` (`inference_ncp.jl:1640-1641`) re-simulates the full trajectory after each ESS step, although the accepted point was just simulated. Returning that solution from the step would save one simulation per iteration.
