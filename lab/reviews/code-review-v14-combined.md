# Sellke.jl — Combined Triangulated Audit Report (Round 14, HEAD `3546359`)

## Review Panel & Coverage
- **Gemini 4 Carbon** (`lab/reviews/code-review-v14-gemini4-carbon.md`): 15 findings (`0 Critical, 6 High, 5 Medium, 4 Low`) — **15/15 confirmed** (`0` false positives).
- **Codex CLI (GPT-6.3 Astra, `high` effort)** (`lab/reviews/code-review-v14-codex-gpt63astra.md`): 33 findings (`0 Critical, 13 High, 15 Medium, 5 Low`) — **33/33 confirmed** (`0` false positives).
- **Claude Code CLI (Opus 5.5, `max` effort)** (`lab/reviews/code-review-v14-claude-opus55.md`): 20 findings (`0 Critical, 1 High, 7 Medium, 12 Low`) — **20/20 confirmed** (`0` false positives).

**Combined Deduplicated Confirmed Bugs:** **46** (`0 Critical, 16 High, 18 Medium, 12 Low`; `0` Critical across all three reviewers; `0` false positives).

---

## Confirmed High Bugs (16)

1. **R14-H1** *(Gemini H5 + Codex H1 + Claude H1)* — `src/distributions.jl:2239-2245, 2372-2381`, `src/solvers/hybrid.jl`, `src/solvers/discrete.jl`: Infinite-scale / zero-finite-mass exits (e.g., `~ Exponential(1/γ)` at `γ = 0`) are not dropped in competing/external compilation, and `from_inact::Bool` strands chronic occupants when new competing exits are enabled (`carry_autonomous = true`) or paused exits resume. **Fix:** Drop non-time-dependent zero-finite-mass competing/external exits (`cdf(d, floatmax(Float64)) == 0.0`) in `compile_autonomous_exits`, AND replace `from_inact::Bool` with `spec_epoch::Int` in `absorbing_occ`/`dropped_occ` so chronic occupants ignore unchanged specs (`_auto_specs_equal`) while receiving newly enabled competing exits under `carry_autonomous = true` (and reactivating when transitioning from inactive to active).
2. **R14-H2** *(Gemini H1 + Codex H8 + Claude M2)* — `src/volterra_limits.jl:746-763, 895-961`: `to_volterra_fclt` ignores `p_init0` zero-atom cascades, still divides `K_init[1] / S_init[1]`, and omits `t = 0+` binomial/multinomial cohort variance. **Fix:** Share the post-`p_init0` initial cohort helper with `to_volterra_flln`, fix `u_eff_bar[1][a] = u0_f[a] * k.K_init[1]`, and propagate `t = 0+` zero-atom survival and multinomial routing perturbations into `δS_init`, `δu`, `δu_eff`, and `paths[1, :, m_idx]`.
3. **R14-H3** *(Gemini H2 + Codex H7 + Claude L2)* — `src/volterra_limits.jl:480-501`: Single-pass `p_init0` cascade destroys mass on cyclic autonomous graphs. **Fix:** Solve the exact `t = 0` instantaneous balance `(I - P_0^T) x_0 = u0_raw` for cumulative arrivals (throwing `ArgumentError` on singular probability-1 zero-time loops), then compute surviving `u_cur` and route to non-autonomous destinations and counters.
4. **R14-H4** *(Codex H6 + Claude L1)* — `src/volterra_limits.jl:135-141, 289`: First-interval competing-clock weights `w_i` include `ta == 0.0` even though `p_init0` already routed the zero atom. **Fix:** Add `include_zero::Bool = true` to `_competing_interval_weights!` and pass `include_zero = false` for `p_init`.
5. **R14-H5** *(Gemini H3 + Claude L5)* — `src/solvers/discrete.jl:2407, 2417`: `_simulate_discrete_network_graph` double-counts neighbor hazard `λ_in[nb]` on `I1 -> I2` transitions during fallback recomputation. **Fix:** Skip `src_nb == j` in both recompute loops.
6. **R14-H6** *(Gemini H4 + Codex H3 + Claude L3)* — `src/solvers/discrete.jl:781-819`, `src/classify.jl:1213-1218, 1279-1284`: `_rx_has_explicit_dwell` mismatches compiler tag-binding rules, and `SellkeDiscrete(:probability)` misinterprets explicit `~ Exponential(θ)` (`:markov` policy) rates as per-step probabilities. **Fix:** Match compiler lookup (`_build_auto_spec_indices`, tag-first then unbound pair fallback) in `_rx_has_explicit_dwell` and `classify.jl`, and also reject explicit continuous `PassageSpec` exits under `:markov` in `_validate_discrete_prob_auto_exits` (consistent with `DiscreteProblem(:probability)`).
7. **R14-H7** *(Gemini H6)* — `ext/SellkeReproductiveNumbersExt.jl:48`, `src/oracles.jl:113-127`: `SellkeReproductiveNumbersExt` and `build_ctmc_oracle` silently ignore `with_sellke(..., Exponential(θ))` rate overrides. **Fix:** Verify Catalyst vs. Sellke rates even when `spec.policy === :markov` in `SellkeReproductiveNumbersExt`, and require `!_get_cached_has_nonexp(prob.report)` (or exact rate agreement) in `_is_pure_markov`.
8. **R14-H8** *(Codex H2)* — `src/solvers/hybrid.jl:3774-3796`, `src/solvers/discrete.jl:1589-1611`: Inactive autonomous compartments discard non-`InitialHistory` supplied initial ages (e.g., `AgeDensity(Dirac(2.0))`). **Fix:** Sample initial ages for `AgeDensity` (and `InitialHistory`) even when the compartment is inactive.
9. **R14-H9** *(Codex H4)* — `src/solvers/final_size.jl:174-222`: Infinite latent dwell (`Dirac(Inf)`) follows `u_next` and generates infections in `final_size`. **Fix:** Stop progression (`isfinite(τ) || break`) before advancing to `u_next`, and guard `0 * Inf` severity/pressure products.
10. **R14-H10** *(Codex H5 + Claude L6)* — `src/classify.jl:1155-1235`: L1.7 certifies closed infectious cycles whose only competing escape has zero winning probability (e.g., `Dirac(2)` vs `Dirac(1)`). **Fix:** Compute exact competing-clock positive winning probability (respecting supports and first-index tie-breaking) when building `eff_auto_rates`.
11. **R14-H11** *(Codex H9)* — `src/solvers/final_size.jl:422-545`: `_extract_unit_beta_scale` (`beta_interval`) accepts programmatic `with_sellke` closures that inspect `param` outside the 3 probe points. **Fix:** Evaluate programmatic closures through a read-tracking `_ParamReadTracker <: AbstractDict{Symbol, Float64}` and reject any closure that queries `param` or iterates all parameter keys/values.
12. **R14-H12** *(Codex H10)* — `src/solvers/final_size.jl:842-904`: Multitype `beta_interval` fixed 120-iteration bisection terminates unconverged on tiny crossings (`< 2^-120`). **Fix:** Perform exponent bracketing when `a_b == 0.0` before linear bisection (with sufficient iterations to reach tolerance or adjacent floats).
13. **R14-H13** *(Codex H11 + Claude M6)* — `src/distributions.jl:1385-1505, 1600-1870`: Age quadrature rational map loses long-lived branches (`[0, 1e12]` with `s = 1`) and `min(mean, median)` loses heavy tails. **Fix:** Replace single-scale rational panels with multi-decade geometric-panel quadrature plus explicit component support knots, and use `mean(d)` first (with `median(d)` fallback only when `mean` is unavailable/non-finite) in `_dist_scale_hint`.
14. **R14-H14** *(Codex H12)* — `src/solvers/network.jl:74-90`, `src/solvers/discrete.jl:1959-1975, 2280-2315`: Network probability mode sums competing transmission probabilities before applying `-log1p(-p)`. **Fix:** Convert per-reaction probabilities `p_r = coeff_r * w` to per-reaction log-survival hazards `-log1p(-p_r)` (handling `p_r == 1.0`) and sum hazards for both edge rate and destination attribution.
15. **R14-H15** *(Codex H13)* — `src/observations.jl:450-495`: Negative-binomial (and Poisson) log-PMF returns huge positive values at large `y, μ, ϕ` due to `loggamma` subtraction cancellation. **Fix:** Evaluate large-count log-PMF via the centered Stirling deviance formula (zero cancellation, strictly `<= 0`, generic-`Real`/AD-safe).
16. **R14-H16** *(Claude M3)* — `src/convert.jl:1353-1367`, `src/distributions.jl:2212-2220`, `ext/SellkeReproductiveNumbersExt.jl:81-91`: Zero-weight `with_sellke` branches still fire after conversion and bias `R0`. **Fix:** Include all matched branch reactions (even weight 0) in `replaced_rx_idxs`, and require zero Catalyst rate on zero-weight branches in `SellkeReproductiveNumbersExt`.

---

## Confirmed Medium Bugs (18)

1. **R14-M1** *(Gemini M1 + Codex M9)* — `src/laplace.jl:1541-1567`: `euler_lotka_r(::InverseGaussian, R0)` overflows/underflows `var(d) = μ^3/λ`, and `euler_lotka_r(Pareto(1,1), 1.0)` returns `0.0` before validating finite positive mean.
2. **R14-M2** *(Gemini M2 + Claude L4)* — `src/distributions.jl:1545-1615`: `_sample_euler_lotka_single` returns `-5e-324` for `Dirac(0.0)` and accepts infinite-mean `Dirac(Inf)` and `DiscreteNonParametric` at `r == 0.0`.
3. **R14-M3** *(Gemini M3)* — `src/contact.jl:280`: `SpatialKernel` cell-list drops edges at distance `<= cutoff` across cell boundaries.
4. **R14-M4** *(Gemini M4 + Codex M13)* — `src/gradients.jl:136-157`: `hybrid_saltation_sensitivity` overflows `k * Q` before `log` and loses precision in `log(-expm1(L))` for `k < 0, L < -log(2)`.
5. **R14-M5** *(Gemini M5)* — `src/deterministic.jl:185-221`, `src/rare_events.jl:486-520`: `continuum_sellke` and `_extract_single_sir_params` silently ignore `:general_rtc` reactions.
6. **R14-M6** *(Codex M1)* — `src/solvers/final_size.jl:574-616, 825-873`: `beta_interval(; max_beta = 0.0)` loops forever.
7. **R14-M7** *(Codex M2 + Claude M1)* — `src/volterra_limits.jl:729-747`: `to_volterra_fclt` recomputes grid from `flln.dt` and hits `BoundsError`.
8. **R14-M8** *(Codex M3)* — `src/solvers/hybrid.jl:3876`: Fixed `<= st.t + 1e-13` intervention drain merges distinct short-horizon interventions.
9. **R14-M9** *(Codex M4)* — `src/solvers/discrete.jl:821-822, 894, 1213-1214, 2091, 2329-2330, 2812, 2921-2922`: `_discrete_time_tol` reaches `0.25 * dt` at small scales, skipping horizons or draining future exits past `t_end`.
10. **R14-M10** *(Codex M5)* — `src/solvers/discrete.jl:894-907, 1213-1214`, `vignettes/15_problem_converters.qmd:16`: Native `SellkeDiscrete` vs `SellkeChainBinomial` disagree on partial final steps (`dt_step < dt`).
11. **R14-M11** *(Codex M6)* — `src/solvers/discrete.jl:151-155, 904-909, 1213-1214`: Zero-duration infectious founders transmit before their `t = t0` exit fires.
12. **R14-M12** *(Codex M7)* — `src/inference_ncp.jl:584-596, 989-1005`: `ncp_smc` collapses narrow priors (`1e-300` clamp) and retains infinite log-priors (`Beta(1, 0.01)`).
13. **R14-M13** *(Codex M8)* — `src/distributions.jl:1566-1586`: Equilibrium `DiscreteNonParametric` forward subtraction loses tiny tail mass (`1e-18 * 1e18`).
14. **R14-M14** *(Codex M10)* — `src/laplace.jl:294-305, 361-364, 425-430, 587, 653-654`: `InverseGaussianFrailty` survival/derivatives/hazard/variance overflow or return `NaN` at extreme scales / `H = 0`.
15. **R14-M15** *(Codex M11 + M12)* — `src/laplace.jl:1264-1277, 1465-1474`: `dwell_laplace` fails on `Geometric(1e-20)`/`NegativeBinomial(2,1e-20)`/`Binomial(10^18, 0.5)` and generic `Beta(1,1)` at `s = 1e12`.
16. **R14-M16** *(Codex M14)* — `src/gradients.jl:1227-1267`: `network_sir_message_passing` RK4 silently clamps instability to `1.0`.
17. **R14-M17** *(Codex M15)* — `src/waning.jl:793-811, 845-852`: `waning_flln` throws `InexactError` on tiny horizons `(0, 1e-18)` and evaluates `S_eff[1]` at `σ_age[1]` instead of `waning_curve(0.0)`.
18. **R14-M18** *(Claude M4 + M5 + M7)* — `src/convert.jl:780-783` (label Erlang `DiscreteProblem` `:approximate` + update `test_convert.jl:151` and vignette 15), `src/solvers/individual.jl:519-537` (multi-donor `[infectivity]` denominator preservation), `src/distributions.jl:2381` & `src/classify.jl:1257, 1289` (`_dist_mean_safe` for `truncated(Gamma/LogNormal/Weibull)` dwells).

---

## Confirmed Low Bugs & Doc/Vignette Errors (12)

1. **R14-L1** *(Gemini L1 + Codex L4)* — `src/rare_events.jl:830-867`: Domain validation + inclusive discrete upper tail in `rare_event_exceedance_posterior`.
2. **R14-L2** *(Gemini L2)* — `src/oracles.jl:287-296, 405, 531`: Finite non-negative `W, γ` in `build_network_sir_ctmc_oracle`, finite `t >= 0` in `ctmc_transient`/`ctmc_sensitivity`.
3. **R14-L3** *(Gemini L3 + Codex L2)* — `src/experimental.jl:248-258`: Empty `infection_times` returns `0.0`, and `log(fi) - log(τ_T)` avoids overflow.
4. **R14-L4** *(Gemini L4)* — `src/waning.jl:808-809`: Validate finite `a_max > 0` in `waning_flln`.
5. **R14-L5** *(Codex L1)* — `src/contact.jl:277, 305-344`: Scaled Euclidean distance and row-max weight normalization in `SpatialKernel`.
6. **R14-L6** *(Codex L3)* — `src/observations.jl:455-456`: Overflow-free softplus for `y == 0` in `_logpmf_negbin_mean_disp`.
7. **R14-L7** *(Claude L7)* — `src/solvers/discrete.jl:2093, 2814`: Stop on `(0, Inf)` when `event_heap` is empty and no susceptible has a finite threshold.
8. **R14-L8** *(Claude L8)* — `src/inference_ncp.jl:766, 1420`, `src/discrete_methods.jl:594`: Fall back to `quantile(prior, 0.5)` when `mean(prior)` is undefined or non-finite.
9. **R14-L9** *(Claude L9)* — `src/distributions.jl:2478-2561`: Reject `with_sellke` `exits`/`branches` entries that match no reaction in `rn`.
10. **R14-L10** *(Claude L10)* — Move 7 misplaced docstrings directly above their target definitions (`sensitivity.jl`, `adapter.jl`, `metadata.jl`, `distributions.jl`, `convert.jl`, `final_size.jl`).
11. **R14-L11** *(Claude L11 + Codex L5)* — Fix feedback sign in `vignettes/11_ecological_resilience_hybrid_abm.qmd:119` and multi-founder root wording in `vignettes/24_transmission_trees_and_diagnostics.qmd:47`.
12. **R14-L12** *(Claude L12)* — Fix `SellkeNetwork` per-edge rate example in `docs/src/vignette_networks_hybrid.md:25-34` and define `u0`/`p` in `docs/src/vignette_nonmarkovian.md:38-43`.

---

## Highlighted Non-Bug Inefficiencies (For Future Reference)

1. `src/lowrank_epn.jl:779-784` (`build_epn(::MultiLayer)`): Dense $O(N^2)$ global edge expansion when `β_global > 0`; could reuse geometric skip sampling from `build_epn(::Households)`.
2. `src/volterra_limits.jl:136-145, 289-291`: Re-enumerates discrete atoms from `0` per step (`O(n^2)` atom scans); precomputing sorted atoms once per kernel reduces to `O(n)`.
3. `src/distributions.jl:1822-1823`: Recomputes `@branch` `GrowthAge` weights per founder; caching weights removes redundant quadrature.
4. `src/volterra_limits.jl:729-730`: `to_volterra_fclt` builds kernels twice (resolved automatically by **R14-M7**).
