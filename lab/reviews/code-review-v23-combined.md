# Round 23 Combined Triangulated Audit Report (`HEAD = 46d1c24`)

## Panel & Partition

- **Gemini 4 Carbon** (`lab/reviews/code-review-v23-gemini4-carbon.md`): Shared `46d1c24` diff + **Slice C** (11 files) — 0C, 7H, 7M, 4L, 0D
- **Claude Opus 5.5 (`--effort max`)** (`lab/reviews/code-review-v23-claude-opus55.md`): Shared `46d1c24` diff + **Slice A** (16 files) — 0C, 1H, 7M, 9L, 2D (**9/16 Slice A files CLEAN**, only 2 pre-existing Slice A bugs)
- **Codex GPT-6.3 Astra (`high`, live Julia 1.13.4)** (`lab/reviews/code-review-v23-codex-gpt63astra.md`): Shared `46d1c24` diff + **Slice B** (15 files) — 0C, 7H, 18M, 4L, 1D

## Deduplicated Confirmed Summary

Every finding was independently audited against exact source lines and verified in live Julia 1.13.4.

| Severity | Confirmed Unique Bugs |
|---|---:|
| Critical | **0** |
| High | **15** (`R23-H1`–`R23-H15`) |
| Medium | **24** (`R23-M1`–`R23-M24`) |
| Low | **12** (`R23-L1`–`R23-L12`) |
| Doc | **3** (`R23-D1`–`R23-D3`) |
| **Total** | **54** |

- **Rejected / Partial False Positives (1):** Gemini's `C-M6` reproducer (`k, S --> I, [only_use_rate = true]`) is already rejected at model construction by `_check_boundary_vanishing!` (`src/adapter.jl:179-196`); its remaining propensity-validation gap (disabled-reaction guard + `DomainError` on non-finite/negative propensities) is real and merged with Claude's `A-L1` into `R23-M24`.
- **Clean files (12/42):** `ext/SellkeGraphsExt.jl`, `ext/SellkeOrdinaryDiffEqExt.jl`, `ext/SellkePDMPExt.jl`, `ext/SellkePhylodynamicsExt.jl`, `ext/SellkeQuadGKExt.jl`, `ext/SellkeReproductiveNumbersExt.jl`, `src/Sellke.jl`, `src/contact.jl`, `src/deterministic.jl`, `src/metadata.jl`, `src/noise.jl`, `src/plotting.jl`.

---

## Deduplicated Findings by Batch

### Batch 1 — Slice B & Core Solvers (`src/{adapter,classify,dsl,interventions,problem,stratify}.jl`, `src/solvers/{discrete,final_size,hybrid,individual,network,order_stat,rtc}.jl`)

- **`R23-H1` (`B-H1`)** — `src/classify.jl:674-692, 1160-1213`: Nonsmooth species-dependent hazard (`ifelse(I > 20, 100.0, 0.0)`) certified `:proved` Level-1 with empty `B` matrix. Reject nonsmooth species-dependent expressions before granting Level-1 linearity proof and verify symbolic reconstruction.
- **`R23-H2` (`B-H2`)** — `src/classify.jl:1042-1054`: Non-infection exits (e.g. `:vaccination`) with infectivity-heterogeneous catalysts incorrectly get Level-1 acceleration and read `u_eff[I]` instead of raw `u[I]`. Disqualify Level-1 acceleration when a non-infection exit depends on an infectivity-weighted species.
- **`R23-H3` (`B-H3`)** — `src/stratify.jl:78-100, 155-169`: `stratify` / `stratify_map` silently merges distinct species/parameters on `Symbol(base, :_, label)` collisions. Validate uniqueness of all generated names against each other and retained names.
- **`R23-H4` (`B-H4`)** — `src/solvers/{individual,order_stat,hybrid,discrete,network,rtc}.jl`: Unchecked stoichiometric `u[k] += ns[k]` overflows `typemax(Int)` silently to `typemin(Int)` while returning `Success`. Use `Base.Checked.checked_add` across all stoichiometric updates, pulses, and transfers.
- **`R23-H5` (`B-H5`)** — `src/solvers/hybrid.jl:2184-2211`: `CHVInversion` fires threshold events 11 orders of magnitude too early because `scale_q = max(1.0, abs(rq))` with `1e-9` tol misclassifies calendar stops as threshold hits. Distinguish stopping surface and scale tolerance to threshold/pressure error.
- **`R23-H6` (`B-H6`)** — `src/solvers/hybrid.jl:2722-2777, 2941-2949`: `SellkeHybrid` drops simultaneous tied threshold events at exact terminal time `t == t_limit`. Drain already-reached thresholds before exiting at `t_limit` while honoring zero-hazard guards and `maxevents`.
- **`R23-M1` (`B-M1`)** — `src/solvers/hybrid.jl:423-436, 2024-2042`: `CalendarTimeInversion` misses exact terminal threshold crossing due to 1-ULP DOPRI5 pressure deficit. Add tight endpoint crossing check scaled to local pressure spacing/error.
- **`R23-M2` (`B-M2`)** — `src/classify.jl:1234-1259`: Rank-one certification accepts conflicting destination supports (structural zero vs `1e-11`). Require matching zero/nonzero support plus relative tolerance.
- **`R23-M3` (`B-M3`)** — `src/dsl.jl:79-120`: `_safe_scaled_div` overflows representable rates and Dual partials by restoring exponent before fractional scaling. Incorporate fractional factor in normalized mantissa and normalize quotient-rule Dual terms independently.
- **`R23-M4` (`B-M4`)** — `src/dsl.jl:1409-1432`: Zero-weight infinite-duration branch (`0.0, ~ Dirac(Inf)`) sets `has_lit_inf_br` and zeros all branches. Exclude zero-weight branches from infinite-mean zeroing.
- **`R23-M5` (`B-M5`)** — `src/solvers/rtc.jl:149-156, 274-283, 340-347`: `simulate_rtc` can return empty or stale `(t, u)` on `MaxIters` with `saveat`. Append last valid `(t, u)` on early termination if absent.
- **`R23-M6` (`B-M6`)** — `src/solvers/network.jl:495-512`: `κ_c * ι > 0.0` underflows before multiplying by large edge weight `w`. Test factors individually and use scaled 3-factor products.
- **`R23-M7` (`B-M7`)** — `src/solvers/{final_size,individual,network,discrete}.jl`: Subnormal susceptibility (`1e-310`) materializes `Q / α == Inf` and becomes permanent immunity. Preserve scaled thresholds or compare via exponent-scaled pressure.
- **`R23-M8` (`B-M8` + `C-M1`)** — `src/solvers/{individual,order_stat,hybrid,discrete}.jl`: Unscaled donor infectivity sum `u_eff` overflows before rate rescaling (`1e308 + 1e308`), and `individual.jl:1428` clamps `e1` to `1022` instead of `1023` (overflowing `e_tot = 2047`). Track scaled effective infectivity and clamp `e1` to `1023`.
- **`R23-M9` (`B-M9`)** — `src/solvers/discrete.jl:445-465`: `(bc * step_dt) * ue` underflows before multiplying by `ue`. Use `_fs_safe_prod3`.
- **`R23-M10` (`B-M10`)** — `src/solvers/final_size.jl:1231-1277`: `beta_interval` fallback search caps at `1e300` instead of saturating to `floatmax(Float64)`.
- **`R23-M11` (`B-M11`)** — `src/solvers/final_size.jl:1384-1411`: `_prior_interval_mass_and_sample` returns sample outside `[lo, hi)` on far-tail truncated discrete prior. Reuse bounded discrete log-PMF normalization restricted to `[lo, hi)`.
- **`R23-M15` (`B-M18`)** — `src/interventions.jl:478-495, 533-534`: Commutative `AddEffect` deltas are order-dependent under catastrophic cancellation. Use exact/compensated summation for `AddEffect` deltas and base value.
- **`R23-L1` (`B-L1`)** — `src/adapter.jl:549-556`, `src/problem.jl:65-70`: `_is_valid_nonneg_int` rejects exact `BigFloat(typemax(Int))`. Compare in original representation before converting.
- **`R23-L2` (`B-L2`)** — `src/problem.jl:359-371`, `src/solvers/rtc.jl:128-136`: `sol(-0.0)` throws `BoundsError` in `searchsortedlast`. Canonicalize `-0.0` to `+0.0`.
- **`R23-L3` (`B-L3`)** — `src/solvers/discrete.jl:226-236`: `_quantize_dwell_to_grid(1.0, 1e-310, :ceil)` yields `NaN` from `eps(Inf)`. Guard non-finite `τ / dt`.
- **`R23-L4` (`B-L4`)** — `src/problem.jl:469-487`: `_eval_observed_series` applies interventions early at `prevfloat(t_iv)` due to `+ 16eps(tk)`. Use exact `iv.time <= tk`.
- **`R23-D3` (`B-D1`)** — `src/dsl.jl:1706-1708`: `@sellke_network` docstring overstates surrogate guarantee for simultaneous competing exits.

### Batch 2 — Slice A, Tree, Converters & Extensions (`src/{tree,lowrank_epn,convert,discrete_methods,volterra_limits,waning}.jl`, `ext/SellkeJumpProcessesExt.jl`)

- **`R23-H7` (`A-H1`)** — `src/lowrank_epn.jl:870-901`: `simulate_correlated_traits` returns `sol.H` shifted by `2^(-k_sus)`. Rescale `sol.H .= ldexp.(sol.H, k_sus)` before returning.
- **`R23-H15` (`C-H7` + `A-L2` + `B-M13`)** — `src/tree.jl:134-185`: `_FenwickPool` fails to rebuild/rescale from `raw_weights` on subnormal `tree_tot` or cancellation-corrupted positive totals after dominant donor removal. Rebuild/rescale from `raw_weights` when removal significantly reduces total or `tree_tot < 1e-100` with `scale_exp != 0`.
- **`R23-M16` (`A-M1`)** — `src/lowrank_epn.jl:751-761`: `draw_correlated_traits` reports `emp_corr = 1.0` on constant traits due to `sum(a / Nf)` rounding. Compute max-scaled mean first.
- **`R23-M17` (`C-M2`)** — `src/lowrank_epn.jl:895`: `ldexp(m_ratio * tr.B[i], k_inf)` overflows before `ldexp`. Reorder to `ldexp(tr.B[i], k_inf) * m_ratio`.
- **`R23-M18` (`A-M4`)** — `src/discrete_methods.jl:585-587` (+ `src/sensitivity.jl:189-194`): Enforce `allunique(p_names)` on prior lists.
- **`R23-M19` (`A-M5`)** — `src/convert.jl:2494-2510`: `solve(::DiscreteProblem, ::SellkeChainBinomial)` silently drops user callbacks and unknown kwargs. Reject both with `ArgumentError` (while allowing internal `init_cb`).
- **`R23-L5` (`A-L3`)** — `src/convert.jl:231-248, 357-367, 501-532`, `src/distributions.jl:3147-3149`: `approximate = :erlang` accepts infinite rates and picks wrong stage counts at extreme scales. Compute scale-free CV and validate finite rates.
- **`R23-L6` (`A-L4`)** — `src/waning.jl:951, 973, 975`, `src/volterra_limits.jl:290-291, 431, 434`, `src/laplace.jl:1714, 1731-1734`: Replace remaining `d * h` / `(d - 0.5) * h` product grids with shared `TwicePrecision` `range` grids.
- **`R23-L8` (`A-L9`)** — `ext/SellkeJumpProcessesExt.jl:265-268, 309-312`: Reject 5 silently dropped Sellke kwargs (`initial_condition`, `equivalence`, `exit_grouping`, `counter_species`, `allow_shed_species`) with `ArgumentError`.
- **`R23-L11` (`C-L3`)** — `src/volterra_limits.jl:165-170`: `_atom_interval_prob_volterra` returns `0.0` on far-tail `Truncated` discrete distributions where `d.tp == 0.0`. Use log-space normalization.

### Batch 3 — Slice C Math, Distributions, Laplace, Observations, Diagnostics, DSA & AD (`src/{distributions,laplace,observations,diagnostics,experimental,sensitivity,gradients,rare_events,inference_ncp,oracles}.jl`)

- **`R23-H8` (`C-H1`)** — `src/distributions.jl:830-842`: `_safe_logsurv_inclusive` drops far-tail atoms via linear `pdf`. Add log-space `_log_atom_prob_comp` + log-sum-exp.
- **`R23-H9` (`C-H2` + `B-M12` + `A-L8`)** — `src/distributions.jl:983-1085, 1186-1199, 1408-1421, 2251-2290`: Deep left-tail `Truncated` `logcdf`-space path, reorder bounded-discrete checks before `isfinite(lc_t)`/`isfinite(lc_lo)`, log-sum-exp reverse accumulation in `_bounded_discrete_trunc_inv_logccdf`, and far-lower-tail truncated discrete atom collection + log-space mass normalization.
- **`R23-H10` (`B-H7` + `A-L7`)** — `src/distributions.jl:1691-1757`: Exact analytical Pareto tail integral when `1 < alpha_sum < Inf` (never-firing clocks have shape `0.0`), fixing both 18x drop and false `Inf` for `(1, 1.003]`.
- **`R23-H11` (`C-H3`)** — `src/experimental.jl:185-263`: Integrate `(H, logI)` directly with `S = exp(-H)` and `logf = log(β) - H + logI`.
- **`R23-H12` (`C-H4`)** — `src/observations.jl:476-485`: Use cancellation-free `log1p(δ / yf)` and `log1p(-δ / nyf)` in `_logpmf_binomial` Stirling branch.
- **`R23-H13` (`C-H5` + `A-M2` + `B-M17`)** — `src/sensitivity.jl:382-425`: Scale-separated `_summarize_counterfactual` returning `NaN` uncertainty/corr/vrf on non-finite inputs and avoiding overflow in `corr`, `diffs`, `se_diff`, and `vrf`.
- **`R23-H14` (`C-H6` + `A-M3`)** — `src/laplace.jl:1606-1617, 1775-1803`: Hoist `_surv_drop` / `_inf_drop` with cancellation-free `expm1` formulas for all frailty/PGF maps, share with `laplace_renewal_trajectory`, and use relative fixed-point convergence tolerance.
- **`R23-M12` (`B-M14`)** — `src/laplace.jl:334-347, 368-373`: Avoid differentiating `log(H)` at subnormal primal in `_log1p_prod_ratio_safe`.
- **`R23-M13` (`B-M15`)** — `src/laplace.jl:478-483`: Combine `log(mean_a)` inside exponent in `survival_laplace_deriv(::GammaFrailty)` so large `mean_a` does not lose to `exp` underflow.
- **`R23-M14` (`B-M16`)** — `src/observations.jl:823-847, 852-875`: Preserve `-λ_k` / small-mean Dual partial for zero observations in `PoissonReporting` / `NegativeBinomialReporting` underflow paths.
- **`R23-M20` (`A-M6` + `A-M7` + `A-L6`)** — `src/distributions.jl:591-610, 710-717, 1358-1367`: Fix `_snap_atom_t` (`abs(y - t) <= tol`), `_collect_discrete_atoms!` bound widening (`16*eps/abs(σ)`), and `_affine_inv_snap` `_match_or_order` directional check on nearest atom.
- **`R23-M21` (`C-M3`)** — `src/experimental.jl:67-90`: Short-circuit `isinf(hv[r])` / `isinf(w) || isinf(τ)` at top of `_add_scaled_h!`.
- **`R23-M22` (`C-M4`)** — `src/diagnostics.jl:600-620`: Fall back to Lentz CF in `_gamma_logq_ad` when `p_val > 0.9` for tiny shape `a`.
- **`R23-M23` (`C-M5` + `C-M7`)** — `src/rare_events.jl:272-286, 325-349`: Add closed-form `log(x)`-free `Weibull` branch in `_log_dwell_lr`, propagate `NaN` in `_summarize_rare_estimates`, and avoid `se * se` underflow in `vrf`.
- **`R23-M24` (`A-L1` + partial `C-M6`)** — `src/gradients.jl:798-850`: Gate base propensities in `auxiliary_path_gradient` with `_is_rx_enabled` and throw `DomainError` on non-finite/negative enabled propensities.
- **`R23-L7` (`A-L5`)** — `src/inference_ncp.jl:625-631`: Halve terms on wide-span overflow in `_to_unconstrained`.
- **`R23-L9` (`C-L1`)** — `src/distributions.jl:242-246, 268-270`: Add 2-term higher-order asymptotic expansion + lower switchover to `cv < 1e-6` in `weibull_mean_cv`.
- **`R23-L10` (`C-L2`)** — `src/diagnostics.jl:838-843`: Fall back to `logcdf` when `_safe_cdf` underflows to `0.0` in `_logcdf_inclusive_ad`.
- **`R23-L12` (`C-L4`)** — `src/oracles.jl:694-700`: Handle `σb == zero(BigFloat)` at start of `LocationScale` branch in `_ball_laplace_bigfloat`.
- **`R23-D1` (`A-D1`)** — `src/distributions.jl:1915-1941`: Move `_div_total_rate` above `_sample_autonomous_hop_int` docstring.
- **`R23-D2` (`A-D2`)** — `src/experimental.jl:165-173, 268-272`: Move `dsa_survival_curve` docstring to public wrapper.

---

## Tracked Non-Bug Performance Inefficiencies (Deferred)

1. **`P1` (`src/distributions.jl:1649-1689`)**: `surrogate_rates_competing` runs `K + 1` separate quadratures per knot subinterval instead of one joint pass.
2. **`P2` (`src/gradients.jl:905-1019, 1207-1234`)**: `_sim_network_sir_markov` scans all `N` nodes linearly ($O(N^2)$) instead of sparse adjacency + min-heap.
3. **`P3` (`src/solvers/final_size.jl:363-423`)**: `_compute_closed_noninf_scc` runs $O(V(V+E))$ per-vertex BFS and stores $O(V^2)$ membership copies instead of single-pass Tarjan/Kosaraju SCC.
