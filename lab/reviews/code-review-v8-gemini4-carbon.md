# Sellke.jl Round 8 Code & Vignette Review — Gemini 4 Carbon (`f29eb34`)

## Part A — Codebase Audit (`src/` and `Project.toml`)

### Critical Findings

1. **C1 — Coordinate Collision Between Initial Founders (`cls = 0`) and Newly Infected Agents (`cls = 1`) in `QMCSellkeNoise` and `GaussianSellkeNoise`**
   - `src/noise.jl:669-689` (`_qmc_coord`), `src/inference_ncp.jl:73-101` (`_gaussian_coord`).
   - Initial founders use `cls = 0, lo = 1..I0` while newly infected individuals use `cls = 1, lo = 1, 2, ...`. Both `_qmc_coord` and `_gaussian_coord` ignore `cls` on `LANE_DWELL`, assigning identical coordinates to founder `j` and infectee `j` (`τ_founder_j == τ_infectee_j`). Biases `qmc_ensemble` and corrupts priors/posteriors in `ncp_elliptical_slice`, `ncp_smc`, `centered_da_mcmc`, `asis_sellke_mcmc`, and `discrete_episode_mcmc`.
   - **Fix:** Include `cls` / explicit `n_founders` offset in both `_qmc_coord` and `_gaussian_coord` so `cls == 0` and `cls >= 1` occupy strictly disjoint coordinate ranges.

2. **C2 — Broken MCMC Detailed Balance in `centered_da_mcmc` and `asis_sellke_mcmc` When Inferring Autonomous/Dwell Parameters**
   - `src/inference_ncp.jl:789-865` (`_reconstruct_orderstat_thresholds!`), `src/inference_ncp.jl:981-1005`.
   - Centered step accepts `θ_prop` using complete-path likelihood `path_ll_prop`, then only reconstructs `LANE_Q_ORD` (`z[1:n_thresh]`), never `LANE_DWELL`. Updating any dwell parameter (`γ`) alters recovery/infection times and `ll_cur` without MH correction.
   - **Fix:** Invert autonomous dwell coordinates as well, OR reject autonomous/dwell parameters in `priors` at construction time with an `ArgumentError` and assert trajectory invariance after reconstruction.

### High Findings

- **H1 (`src/inference_ncp.jl:923,930` vs `src/diagnostics.jl:1131-1133`):** `centered_da_mcmc` and `asis_sellke_mcmc` hardcode `SellkeOrderStat()` then call `loglikelihood_sellke_path` on non-Markovian models, which explicitly rejects `SellkeOrderStat` with `ArgumentError`.
- **H2 (`src/noise.jl:578-637` vs `src/distributions.jl:906-908`):** `DeterministicSellkeNoise` `draw_exp` has no `LANE_DWELL` branch, so `dwell_mode = :mean` and `:median` are silently ignored on Markovian models (falling back to `:stratified`). Breaks Vignette 15 lines 67–82.
- **H3 (`src/laplace.jl:51, 281-285`):** `InverseGaussianFrailty` `survival_laplace` uses `c = m.mean_a / m.σ2` instead of `c = (m.mean_a^2) / m.σ2`, inconsistent with its derivatives whenever `mean_a != 1.0`.
- **H4 (`src/dsl.jl:1199`, `src/classify.jl`, `src/problem.jl`, `src/volterra_limits.jl`):** `@susceptibility` (`SusceptibilityKernel`) is silently ignored by `SellkeAuto()`, `classify`, `explain`, `final_size`, and `can_convert_volterra`.
- **H5 (`src/volterra_limits.jl:500-517, 580-605, 687-695`):** `to_volterra_fclt` linearizes around unweighted `flln.u` instead of infectivity-weighted `u_eff`, producing wrong fluctuation variances for `@infectivity` models.
- **H6 (`src/sensitivity.jl:804-821`, `src/solvers/individual.jl:647`):** `compare_couplings` runs identical `SellkeHybrid()` for both `:order_stat` and `:individual` on intervention/flow models, and identical `:lazy_ord` (`LANE_Q_ORD`) on homogeneous Markov `:counts` SIR.

### Medium Findings

- **M1 (`src/laplace.jl:246, 592-613, 627-670`):** `herd_immunity_threshold` and `laplace_final_size` silently return `0.0` for increasing-hazard `MultiHitThreshold` (`Gamma(k>1)`, `Weibull(α>1)`) because `pdf(dist, 0.0) == 0.0`.
- **M2 (`src/laplace.jl:120-126, 619-670, 690-750`):** `laplace_final_size(DegreePGF(d), R0)` treats degree `D` as well-mixed frailty (`A=D, B=1`), not configuration-model excess-degree percolation (`1 - θ = T(1 - G_1(θ))`).
- **M3 (`src/laplace.jl:923-931, 981-1017`):** `dwell_laplace` 64-point quadrature returns finite values for `s < 0` on `LogNormal` / `Weibull(α < 1)`, yielding spurious finite `euler_lotka_r` when `R0 < 1`.
- **M4 (`src/gradients.jl:281-282, 889, 899-901`; `src/discrete_methods.jl:274-275`):** In-sample mean subtraction creates `-1/n` control-variate shrinkage bias (severe in `randomized_cavity_gradient` when `node_cnt[node] == 1`, zeroing the cavity score term). Fix with leave-one-out baselines.
- **M5 (`src/oracles.jl:114-118`, `src/volterra_limits.jl:114-118,213-237`, `src/deterministic.jl:150-218`, `src/rare_events.jl:327-371,632-639`, `src/sensitivity.jl:476,549-588`):** Missing heterogeneity/composite guards across `_is_pure_markov`, `can_convert_volterra`, `continuum_sellke`, `_extract_single_sir_params` (also sums non-absorbing stages into `I0`, assumes `β/N` in `rare_event_exceedance_posterior`), and `retrospective_counterfactual` (founder ID reset per autonomous compartment).
- **M6 (`src/noise.jl:684` vs `src/distributions.jl:916`):** `QMCSellkeNoise._qmc_coord` requires `sub == 0`, so non-Markovian `:competing` dwells (`sub_id = 1`) never receive QMC coordinates.
- **M7 (`src/lowrank_epn.jl:679-718`, `src/waning.jl:691-754`):** Duplicate directed edges in `build_epn(::Households)` inflate `n_edges`/`mean_out_deg`; `waning_flln` lacks division by `N = S0 + I0 + R0_init`.

### Low & Performance/API Findings

- **L1 (`src/deterministic.jl:30,43`):** Docstring lists `engine = :discrete` but constructor rejects it.
- **L2 (`src/noise.jl:310-318,545-550`):** `philox_word(::DeterministicSellkeNoise)` `<< 12` breaks `draw_permutation` modulo powers of 2.
- **L3 (`src/lowrank_epn.jl:629,664,375`):** `build_epn(::Households)` docstring says `β_global = 0.0` (code `1.0`); stray `"(Wait: ...)"` in `GammaLinearTraits` docstring.
- **L4 (`src/oracles.jl:484,510`):** `ball_final_size_exact` falls back to 64-point `Float64` `dwell_laplace`, blowing up under Ball's alternating-sign recursion for `n >= 20`.
- **L5 (`src/gradients.jl:791-799`, `src/discrete_methods.jl:882-890`):** `n_replicates == 1` yields `NaN` SE.
- **L6 (`src/discrete_methods.jl:619-621`):** `discrete_episode_mcmc` stores pCN acceptance rate inside `mean_ess_evals`.
- **L7 (`Project.toml:10,56,62`):** `LinearAlgebra` duplicated in `[deps]`, `[extras]`, and `[targets].test`.
- **L8 (`src/waning.jl:145-154`):** 4-point GL quadrature in `CallableWaning` has `O(dt_max)` error on discontinuous piecewise `@susceptibility`.
- **P1 (`src/sensitivity.jl`):** `CounterfactualResult` (`mean_alt`, `mean_diff`, `se_diff`) vs `CouplingComparisonRow` (`diff_mean`, `diff_se`) naming mismatch caused Vignette 29 crash.
- **P2 (`src/waning.jl:574`):** Hoist `compile_autonomous_exits` outside `findfirst`.
- **P3 (`src/waning.jl:754-798`):** `waning_flln` is 1st-order Euler on `λ_n`, not `O(h^2)` predictor-corrector.
- **P4 (`src/gradients.jl:632-649`):** `_sim_network_sir_markov` is `O(N^2)` per trajectory (document as small-network oriented).

---

## Part B — 30-Vignette Audit Summary

### 1. Broken Runtime Code & Misleading Demos
- **Vignette 29 (lines 95–99) — CRASH:** `cf.alt_mean`, `cf.diff_mean`, `cf.diff_se` on `CounterfactualResult` (fields are `mean_alt`, `mean_diff`, `se_diff`).
- **Vignette 18 (lines 146–147) — CRASH:** `retro.residuals.uncensored` (no such field; use `n_events` / `n_censored`).
- **Vignette 18 (line 95) & Vignette 27 (line 73) — CRASH:** `transfer_pop(:S, :R, 30; at = TimeInstant(8.0))` violates signature `transfer_pop(:S => :R, 30; at = 8.0)`.
- **Vignette 15 (lines 67–82):** `dwell_mode = :mean` vs `:stratified` outputs identical peak on Markov SIR due to **H2**; Section 4 `qmc_ensemble` biased by **C1**.
- **Vignette 18 (lines 104–108):** Summary function subtracts 30 from both baseline and vaccinated runs, biasing `mean_diff` by `+30`.
- **Vignette 27 (lines 39–51, 77–86):** `:order_stat` and `:individual` run identical `LANE_Q_ORD` (**H6**); Section 2 fails to subtract the 25 vaccinated individuals from `R`.
- **Vignette 21 (lines 70–75):** 1% denominator mismatch (`fs_exact.final_size` is fraction of `N` vs `attack_rate` fraction of `S0 = 0.99 N`).
- **Vignette 26 (lines 100–102):** Redundant double simulation per replicate.
- **Vignette 28 (lines 19 vs 37, 56–72):** Prose says 7-day bins while code uses 6-day bins; reimplements `ess_per_param`.
- **Vignettes 23, 25, 26, 30 & 02, 04, 05, 08, 12:** Leak private `lab/reviews/*.md` filenames and internal ADR/test IDs (`T10`, `T18`, `ADR-006`).
- **Missing feature demos:** `ReproductiveNumbers.jl` ext, `OrdinaryDiffEqCore` ext, `draw_truncated_exp` (advertised in Vignette 30 index, never called), `SellkeRenewal`.

### 2. Prior Art & Citation Audit
- **10 vignettes missing `## References` completely:** `01`, `02`, `03`, `04`, `05`, `07`, `08`, `12`, `13`, `14`.
- **Paraphrased/incorrect title:** Vignette 21 (`arXiv:2502.04225` actual title is *Stochastic SIR model with individual heterogeneity and infection-age dependent infectivity on large non-homogeneous random graphs*).
- **Unverified citation:** Vignette 18 `Kouye, H. M., Prieur, C., & Vergu, E. (2025)` not in audited `lab/reviews/*.md`; missing Sobol' (1993), Jansen (1999), Janon et al. (2014).
- **Orphan / incomplete / mismatched citations:** `arXiv:2510.22791` orphan in Vignette 16; authorless Rippler (`20, 28, 30`) and prison-testing (`29`) entries; `Ball & Critcher, C.` initial unverified; `Xiang & Neal (2016)` vs `(2014)` in Vignette 20; missing `KhudaBukhsh et al. (2020)` in Vignette 10; missing Salmon et al. (2011), Kypraios et al. (2017), Abbey (1952), Steck (1971), Asmussen & Glynn (2007), Van Loan (1978), Pflug (1996), Cotter et al. (2013), Lau et al. (2014).

### 3. Pedagogical Ordering & Reorganization Plan
Reorganize the 30 chronological vignettes into a cohesive **6-part, 24–26 vignette curriculum**:
- **Part I — Foundations & Core Engines (01–04):** `01`, `02`, `03` (+`13` §1–2), `04`.
- **Part II — Modern DSL, Hybrid PDMPs, Waning & Structured Populations (05–10):** `14` (elevated early), `08` (+`13` §3), `05`, `19` (paired with `05`), `09`, `21` (absorbing `10`'s low-rank note).
- **Part III — Deterministic Limits, Laplace Calculus & SciML Converters (11–14):** `12`, `15`, `16`, `22`.
- **Part IV — Coupling, Sensitivity, Differentiation & Oracles (15–19):** `06` §1–2 + `27`, `18`, `23`, `24`, `25`.
- **Part V — Diagnostics, Rare Events & Bayesian Inference (20–22):** `07` (+`13` §4), `17` (+`06` §3 `beta_interval` + `10` §2 `DSASpec`), `20` + `28`.
- **Part VI — Discrete-Time Sellke & Applied Case Studies (23–26):** `11`, `30` (consecutive!), `13` §5 + `26` (Ecological ABMs), `29` (Mass Asymptomatic Facility Testing).
