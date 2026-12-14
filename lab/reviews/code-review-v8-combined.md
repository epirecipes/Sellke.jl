# Sellke.jl Round 8 Combined Review — Codebase & All 30 Vignettes (`f29eb34`)

**Reviewed Commit:** `f29eb34` (delta vs. Round 7 baseline `1528ac5`: 27 changed files, +9,492 lines, 30 vignettes, `32,746 / 32,746` tests passing)
**Audit Sources:**
- **Gemini 4 Carbon** ([code-review-v8-gemini4-carbon.md](code-review-v8-gemini4-carbon.md)): `2 Critical`, `6 High`, `7 Medium`, `8 Low`, `4 Performance/API` + full 30-vignette audit.
- **Codex CLI (GPT-6.3 Astra, `reasoning_effort = high`)** ([code-review-v8-codex-gpt63astra.md](code-review-v8-codex-gpt63astra.md)): `3 Critical` (incl. 3 sub-defects), `21 High`, `14 Medium`, `5 Low`, `8 Performance/API` + live Julia execution of all 135 code chunks across all 30 vignettes + live counterexamples + external bibliographic verification.
- **Claude Code CLI (Opus 5.5, max effort)** ([code-review-v8-claude-opus55.md](code-review-v8-claude-opus55.md)): Hit the user's 5-hour Claude Code quota (`resets 1am America/Los_Angeles`) after 20m15s while running 12 parallel audit subagents.

> **Why `QuartoNotebookRunner` missed 4 vignette crashes:** `QuartoNotebookRunner.run!(server, file)` embeds Julia exceptions into cell `"error"` outputs rather than throwing an exception to the caller unless cell outputs are explicitly checked for `"output_type" == "error"`. All future vignette checks must assert **zero cell error outputs**.

---

# Part A — Deduplicated Codebase Findings (`src/` & `Project.toml`)

## Critical (3)

1. **`R8-C1` `[Both: Gemini C1 + Codex C1]` — `GaussianSellkeNoise` aliases independent random variables (founders `cls=0` collide with secondary cases `cls=1`; competing `sub_id=1` falls back to fixed Philox)**
   - **Where:** `src/inference_ncp.jl:49-58, 73-114, 361-370, 568-577, 907-923`; `src/discrete_methods.jl:507-527`
   - **Failure:** `_gaussian_coord` masks `lo = entity_id & 0x0000_ffff_ffff_ffff`, discarding the packed class bits `cls`. Thus founder `j` (`pack_entity_id(0, j)`) and secondary case `j` (`pack_entity_id(1, j)`) read the **exact same Gaussian coordinate** (`τ_founder_j == τ_infectee_j` identically — confirmed live on $S_0=I_0=1$ where both durations equaled `log(2)` and secondary-first recovery probability dropped from `0.5` to `0.0`). In addition, non-Markovian competing exits draw with `sub_id = 1`, overflowing `n_dwell` after just 20 cases in Vignette 20 and freezing remaining randomness onto the fixed Philox `fallback`; extra lanes also use modulo hashing. Corrupts priors/posteriors in `ncp_elliptical_slice`, `ncp_smc`, `centered_da_mcmc`, `asis_sellke_mcmc`, and `discrete_episode_mcmc`.
   - **Fix:** Compile an injective model-specific coordinate layout reserving disjoint ranges for `cls == 0` founders (`n_founders`), driven classes, infection ranks, autonomous stages, competing `sub_id`, and branch draws; remove modulo hashing from exact-inference paths and reject unsupported unbounded layouts.

2. **`R8-C2` `[Both: Gemini C1 + Codex C2]` — `QMCSellkeNoise` aliases founder (`cls=0`) and infectee (`cls=1`) dwell coordinates, biasing `qmc_ensemble`**
   - **Where:** `src/noise.jl:669-689, 701-717`; `src/deterministic.jl:272-286`
   - **Failure:** `_qmc_coord` ignores `cls` on `LANE_DWELL`, assigning `d = 2 * lo` to both founder `j` and infectee `j` (confirmed live with `QMCSellkeNoise(1, 4)`: both durations equaled `1.2482987254`). Also requires `sub == 0`, so non-Markovian `:competing` dwells (`sub_id = 1`) never receive QMC coordinates (`Gemini M6`). Cranley–Patterson randomization cannot fix aliased joint laws, invalidating the unbiasedness claim of `qmc_ensemble`.
   - **Fix:** Use the same injective semantic coordinate layout (`n_founders` + `cls` + `sub_id`) so distinct variables receive distinct Halton dimensions, falling back to independently keyed Philox beyond `max_qmc_dim`.

3. **`R8-C3` `[Both: Gemini C2, H1 + Codex C3a, C3b, C3c]` — `centered_da_mcmc` and `asis_sellke_mcmc` violate posterior invariance on dwell params, crash on non-Markovian models, and conflate species vs. driven-class indices**
   - **Where:** `src/inference_ncp.jl:789-865, 919-931, 981-1005`; `src/diagnostics.jl:1131-1155`
   - **Failures:**
     - *(a)* `_reconstruct_orderstat_thresholds!` only inverts `LANE_Q_ORD` (`z[1:n_thresh]`), leaving `LANE_DWELL` untouched; accepting any dwell-parameter proposal (`γ`) alters recovery/infection times and `ll_cur` without MH correction.
     - *(b)* Hardcodes `SellkeOrderStat()` then calls `loglikelihood_sellke_path` when `!is_markov`, unconditionally throwing `ArgumentError`.
     - *(c)* Line `800` indexes `plan.groups_by_class[s_idx]` using a species index instead of the local driven-class index (OOB if `:S` is not species 1).
   - **Fix:** Resolve local driven-class index explicitly; reject non-Markovian models and dwell-affecting parameters upfront (or implement complete dwell/censoring inversion with `SellkeIndividual`) and assert trajectory invariance after reconstruction.

---

## High (21)

4. **`R8-H1` `[Codex H1]` — `ncp_smc` returns a bogus degenerate posterior (`ESS = P`) when every observation likelihood is `-Inf`**
   - `src/inference_ncp.jl:623-637, 665-697, 741-747`. Confirmed live: everywhere-`-Inf` likelihood returned `β = 1.9095 ± 0.0, ESS = 16.0`. Abort with explicit degeneracy error on nonfinite normalizing constant and report pre-resampling / genealogical ESS.
5. **`R8-H2` `[Both: Gemini H2 + Codex H2]` — `DeterministicSellkeNoise` silently ignores `dwell_mode = :mean` / `:median` on all Markovian models**
   - `src/noise.jl:578-637` vs `src/distributions.jl:906-910`. Markovian exits call `draw_exp(noise, LANE_DWELL, ...)` which lacks a `LANE_DWELL` branch and always uses `:stratified`. Confirmed live in Vignette 15 (both modes gave `attack = 872, peak I = 239`). Add `LANE_DWELL` dispatch in `draw_exp(::DeterministicSellkeNoise, ...)`.
6. **`R8-H3` `[Both: Gemini H3 + Codex H3]` — `InverseGaussianFrailty` `survival_laplace` uses `mean_a / σ2` instead of `mean_a^2 / σ2`**
   - `src/laplace.jl:48-51, 281-285`. Inconsistent with `survival_laplace_deriv` whenever `mean_a != 1.0`. Fix `c = (m.mean_a^2) / m.σ2`.
7. **`R8-H4` `[Codex H4]` — `laplace_final_size` returns unconverged root near criticality (`248×` too large at `R0 = 1.00001`)**
   - `src/laplace.jl:635-669`. Fixed-point cap (400 iters) + Brent lower bracket `h / 2` stays above true root (`0.00496` vs `0.000020`). Build a true positive-root bracket with `expm1` and check residual before returning.
8. **`R8-H5` `[Both: Gemini M1 + Codex H5]` — `MultiHitThreshold` with `Gamma(k > 1)` / `Weibull(α > 1)` silently returns `0.0` in `herd_immunity_threshold` and `laplace_final_size`**
   - `src/laplace.jl:246, 266, 592-670`. Because `pdf(dist, 0.0) == 0.0`, `R0`-normalized scaling divides/short-circuits to zero even for `i0 > 0`. Reject singular `R0` normalization and provide a direct transmission-scale solver.
9. **`R8-H6` `[Both: Gemini M3, L4 + Codex H6]` — `dwell_laplace` 64-point quadrature returns finite values for divergent MGFs (`dwell_laplace(LogNormal(), -0.1) == 1.2004`) and degrades `ball_final_size_exact`**
   - `src/laplace.jl:891-931, 963-1017`; `src/oracles.jl:484-524`. Return `Inf` for `s < 0` outside MGF domain (`LogNormal`, `Weibull(α < 1)`), reject uncertified distributions in `ball_final_size_exact`, and check PMF normalization/negativity before clamping.
10. **`R8-H7` `[Both: Gemini M5 + Codex H7]` — `_extract_single_sir_params` (rare events) and `continuum_sellke` silently accept incompatible multi-stage / nonlinear / heterogeneous models**
    - `src/rare_events.jl:327-371, 564-573, 632-639`; `src/deterministic.jl:150-218`. Sums non-infectious autonomous stages (e.g. `H` in `I -> H -> R`) into `I0`, ignores saturating/time-dep/heterogeneity/interventions, and `rare_event_exceedance_posterior` assumes `β/N` scaling (factor-of-`N` error on mass-action `β*S*I`). Add strict shared structural validation.
11. **`R8-H8` `[Codex H8]` — `continuum_sellke` / `laplace_renewal_trajectory` drops initial recovered mass `R0_init`**
    - `src/deterministic.jl:164-168, 206-217`; `src/laplace.jl:819-824, 870-874`. For `(S0, I0, R0) = (0.7, 0.1, 0.2)`, returned fractions sum to `0.8`. Pass `R0_init` explicitly.
12. **`R8-H9` `[Both: Gemini H4 + Codex H9]` — `@susceptibility` (`SusceptibilityKernel`) is silently ignored by `SellkeAuto()`, `classify`, `final_size`, and `can_convert_volterra`, and `SellkeWaning` doesn't bind the kernel to its declared species**
    - `src/dsl.jl:1198-1201`; `src/classify.jl`; `src/problem.jl:604-625`; `src/waning.jl:541-592`; `src/volterra_limits.jl:213-236`. Add a Pass-1 structural flag, auto-route to `SellkeWaning()`, bind to declared species, and reject in unsupported engines/converters.
13. **`R8-H10` `[Codex H10]` — `waning_endemic_equilibrium` finite integration cutoff gives impossible wait `< d` on long refractory curves**
    - `src/waning.jl:629-655`. Confirmed live: `DelayedExponentialWaning(1200.0, 0.1)` returned `mean_wait_R = 1000.0 < 1200.0`. Integrate deterministic refractory intervals analytically and extend domain dynamically until tail is bounded.
14. **`R8-H11` `[Codex H11]` — `simulate_waning` and `simulate_lowrank` drop the first requested `saveat` point (`t > t0`), and `simulate_lowrank` mis-handles tied simultaneous events**
    - `src/waning.jl:378-395`; `src/lowrank_epn.jl:201-213, 292-320`. Confirmed live: `saveat = [1.0, 2.0, 3.0]` returned `[0.0, 2.0, 3.0]`; two simultaneous `Dirac(1.0)` recoveries saved `I = [2, 1, 0]` instead of `[2, 0, 0]`. Initialize save cursor to first grid point `> t0` and drain all tied events before saving.
15. **`R8-H12` `[Codex H12]` — `epn_ensemble_stats` computes unweighted average over qualifying graphs instead of seed-weighted `E[p_g m_g] / E[p_g]`**
    - `src/lowrank_epn.jl:794-800, 825-839`. Also deduplicate local+global edges in `build_epn(::Households)` (`Gemini M7`).
16. **`R8-H13` `[Both: Gemini M5 + Codex H13]` — `can_convert_volterra` / `to_volterra_flln` silently accepts unsupported models (births/entries, heterogeneity, `[threshold]`, `@susceptibility`, `~ Dist(t)`, and `:composite` external competing exits)**
    - `src/volterra_limits.jl:110-118, 213-237, 253-263, 355-417`. Build one strict shared eligibility check rejecting every unsupported trait.
17. **`R8-H14` `[Both: Gemini H5 + Codex H14]` — `to_volterra_fclt` ignores `@infectivity` kernels (linearizes around unweighted counts `u` instead of `u_eff`)**
    - `src/volterra_limits.jl:421-445, 500-517, 579-605, 685-699`. Confirmed counterexample: `K(a) ≡ 0` yields nonzero transmission Jacobian! Propagate kernel-weighted `δu_eff` or reject nonconstant `@infectivity` in `to_volterra_fclt`.
18. **`R8-H15` `[Codex H15]` — `to_volterra_fclt` pools routing variance across cohorts, inflating variance by `∑ n_c (p_c - p̄)²`**
    - `src/volterra_limits.jl:619-672`. Generate cohort-specific multinomial routing noise and sum across cohorts.
19. **`R8-H16` `[Both: Gemini M5 + Codex H16]` — `retrospective_counterfactual` silently falls back to fresh restarts / FIFO ages / swallowed residual errors, and resets founder IDs per autonomous compartment**
    - `src/sensitivity.jl:456-477, 497-525, 549-588`. Require entity-level histories for exact reconstruction, preserve nonfresh founder ages, reject heterogeneous/non-exponential thresholds, and expose approximate reconstruction only via explicit opt-in.
20. **`R8-H17` `[Both: Gemini M5 + Codex H17]` — `simulate_split_coupled` uses baseline propensities/stoichiometry for both arms without validating matching reactions/propensities/horizons, and `_is_pure_markov` misses heterogeneity/flows/interventions**
    - `src/sensitivity.jl:633-650, 667-673`; `src/oracles.jl:114-133`; `src/gradients.jl:401-414, 455-470`. Use separate compiled evaluators per problem (or verify full structural equality) and harden `_is_pure_markov` to check heterogeneity, flows, interventions, and kernels.
21. **`R8-H18` `[Codex H18]` — `build_ctmc_oracle` / `ctmc_sensitivity` fails at support-changing parameter boundaries (`β = 0` gives `0.0` instead of `1 - e^{-1}`)**
    - `src/oracles.jl:74-90, 155-159, 182-205, 447-465`. Confirmed live: at `β = 0` returned `0.0000` (true `0.6321`); at `β = 1e-8` returned `0.3192` due to negative-rate clipping in central FD. Enumerate structural/union support and use analytic/one-sided boundary derivatives.
22. **`R8-H19` `[Both: Gemini M4 + Codex H19]` — Same-sample control-variate mean subtraction biases `score_function_gradient`, `discrete_score_gradient`, and `randomized_cavity_gradient` (severe when `node_cnt == 1`)**
    - `src/gradients.jl:275-283, 874-904`; `src/discrete_methods.jl:270-276`. Shrinks expected score by `(n-1)/n` (zeroing singleton nodes in randomized cavity!). Switch to exact leave-one-out baselines `b_loo` and compute proper variance.
23. **`R8-H20` `[Codex H20]` — Continuous `score_function_gradient` and `auxiliary_path_gradient` differentiate via finite differences (not exact for nonlinear propensities)**
    - `src/gradients.jl:259-278, 499-516`. Use analytic/AD propensity & path-likelihood derivatives (or label as FD-score/FD-generator approximation).
24. **`R8-H21` `[Codex H21]` — `discrete_score_gradient` silently returns `0.0 ± 0.0` at probability boundaries (`p = 0` or `p = 1`)**
    - `src/discrete_methods.jl:255-265`. Confirmed live: at `β = 0` returned `0.0 ± 0.0` instead of right derivative `0.5`. Reject singular score configurations or dispatch to boundary/weak derivatives.

*(Also note `R8-H22` / `[Both: Gemini H6 + Codex M14]`: `compare_couplings` runs identical `SellkeHybrid()` or identical `:lazy_ord` `LANE_Q_ORD` for both `:order_stat` and `:individual` — must force true per-agent `LANE_Q_IND` for `:individual` and report the actual coupling mechanism used!)*

---

## Medium (15), Low (12) & Performance/API (10) Highlights
- **Medium:**
  - `M1`: `_mcmc_ess(ones(100)) == 100` (constant chain gets full ESS; return `NaN`/`0.0` with warning, `src/inference_ncp.jl:163-169`).
  - `M2`: `_from_unconstrained` clamps half-line transforms at `±50` creating improper flat tails (`src/inference_ncp.jl:238-253`).
  - `M3`: `next_replicate(::SplitSellkeNoise, rep)` overwrites both component replicate IDs, collapsing distinct streams (`src/noise.jl:412-413`).
  - `M4`: `sellke_sobol` accepts overlapping lane groups like `[:thresholds, :q_ord]` (`src/sensitivity.jl:159-168`).
  - `M5`: `rare_event_final_size(:naive_mc)` with 0 hits reports `0 ± 0`, CI `[0, 0]`, `rel_error = 0` (use Clopper–Pearson / Rule-of-3 upper bound, `src/rare_events.jl:297-324`).
  - `M6`: `excess_degree_pgf` `exp(H) * (-L'(H))` overflows `Inf * 0` at large `H` (`src/laplace.jl:521-525`); `DegreePGF` in `laplace_final_size` is annealed frailty, not configuration-model percolation (`Gemini M2`).
  - `M7`: `is_completely_monotone` defaults `true` for unknown maps; `diagnose_frailty_vs_multihit` labels nonmonotone curves `:homogeneous` (`src/laplace.jl:222-232, 1042-1075`).
  - `M8`: `GaussianCopulaTraits` silently censors negative marginals at zero (`src/lowrank_epn.jl:430-450`).
  - `M9`: `GammaLinearTraits.corr` is a mixing weight `ρ`, not Pearson correlation `ρ / √(ρ² + (1-ρ)²)` (`src/lowrank_epn.jl:442-450`).
  - `M10`: `local_event_sensitivities` checks stability via `reaction_ids` alone (misses swapped labelled recoveries, `src/gradients.jl:72-87`).
  - `M11`: `discrete_competing_exit([0.0, 1.0], 1.0, 0.0)` picks zero-probability dest 1 (`src/discrete_methods.jl:445-460`).
  - `M12`: 2-arg `loglikelihood_jump_path(sol, pmap)` requires complete `pmap` (unlike `loglikelihood_sellke_path` which merges partial overrides, `src/diagnostics.jl:299`).
  - `M13`: `DeterministicSellkeNoise` uses a single pooled `n_sus` across multi-class driven compartments (`src/deterministic.jl:55-59`).
  - `M14`: `waning_flln` lacks `1 / N` normalization when passed raw counts (`src/waning.jl:691-754`).
  - `M15`: `SellkeProblem` constructor still constrains `noise` to `SellkeNoise` rather than `AbstractSellkeNoise` (`src/problem.jl:111-117`).
- **Low / Perf / API:** Field-name mismatch `CounterfactualResult` (`mean_diff`/`se_diff`) vs `CouplingComparisonRow` (`diff_mean`/`diff_se`); `DeterministicSellke` docstring lists rejected `:discrete`; `philox_word(::DeterministicSellkeNoise)` `<< 12` breaks `draw_permutation` mod powers of 2; `median` threshold mode is `:median_spacing` (not exact order-statistic median); `hybrid_saltation_sensitivity` inconsistent return schema (`saltation_y` vs `saltation_matrix`); `discrete_boundary_gradient` survival subtraction (`exp(-H[k]) * p_vec[k]` avoids cancellation); `qmc_ensemble` silent round-down & normal 1.96 CI for small `n_shifts` (use Student-$t$); `uniformization` remainder roundoff; `n_replicates == 1` `NaN` SE in cavity; `discrete_episode_mcmc` overloading `mean_ess_evals` with pCN accept rate; duplicate `LinearAlgebra` in `Project.toml` `[extras]`/`[targets]`; `build_discrete_sir_oracle` needs `max_states` guard; `rare_events` DP is $O(k^3)$ (document accurately).

---

# Part B — Comprehensive Audit of All 30 Vignettes

## 1. Confirmed Execution Blockers (4 API Errors + 2 Script-Scope Issues)

| Vignette | Line(s) | Confirmed Failure | Fix |
|---|---|---|---|
| **18** | `95` | `transfer_pop(:S, :R, 30; at = TimeInstant(8.0))` (wrong signature) | `transfer_pop(:S => :R, 30; at = 8.0)` |
| **18** | `146–147` | `retro.residuals.uncensored` (no such field) | `retro.residuals.n_events`, `retro.residuals.n_censored` |
| **27** | `73` | `transfer_pop(:S, :R, 25; at = TimeInstant(6.0))` (wrong signature) | `transfer_pop(:S => :R, 25; at = 6.0)` |
| **29** | `96–98` | `cf.alt_mean`, `cf.diff_mean`, `cf.diff_se` (wrong field names) | `cf.mean_alt`, `cf.mean_diff`, `cf.se_diff` |
| **24 & 26** | `24:21-48`, `26:132-162` | Soft-scope global loop assignments fail outside REPL | Wrap in functions |

## 2. Empirical & Mathematical Discrepancies Found by Live Execution

| Vignette | Claim in Prose | Actual Live Output / Defect |
|---|---|---|
| **06** | "dramatically reducing Monte Carlo variance" | Measured VRF = `1.3x` (modest!). |
| **10** | `I0 = round(ρ_true * N_big)` with `ρ = I0 / S0 = 0.02` | Yields `40/1960 = 0.020408` instead of `0.02`. |
| **12** | Unconditional speedup claim | One timing favored `JumpProcesses` (`0.112 ms` vs `0.176 ms`). |
| **13** | "Bit-for-bit invariance" on no-op carry | Max time diff = `1.1e-7`. |
| **15** | `dwell_mode = :mean` gives "distorted sharper peak!"; QMC unbiased | Both modes give identical `peak I = 239` (**H2**); QMC is biased (**C2**). |
| **16** | Correlated Gamma drops HIT below `30.7%`; peaked kernel at `R0 = 2.5` | Correlated HIT = `31.8%` (different shape `k=1` vs `0.5`); peaked kernel actually has `R0 = 3.571` (unnormalized!). |
| **17** | Deep probabilities needing `$10^9+$` naive runs | Executed values are `1.06e-5` to `1.14e-4` (~`10^4`–`10^5` runs); LogNormal/Weibull tilts are location/scale shifts, not Esscher. |
| **18** | Vaccination summary counts natural infections averted; clean Sobol table | Subtracts 30 from **both** arms (bias `+30`!); `N_base=128` produces `S1 > ST` on threshold/dwell lanes. |
| **20 & 30** | Persuasive posterior recovery & Bayes factor (`20`) / discrete MCMC (`30`) | `20`: `ESS = 6.7`, CI `[0.54, 0.85]` misses `0.42`, `log BF = 0.069`; `30`: `ESS = 6.8`, CI `[0.21, 0.38]` misses `0.42` (affected by **C1**); `draw_truncated_exp` advertised in `30` index but never called. |
| **21** | Finite-`N` attack rate vs `laplace_final_size` | 1% denominator mismatch (`Z / S0` vs `Z / N`). |
| **24** | "Three derivatives" replaces #3 (approximation sensitivity) with oracle; table labels 1-run error as "Bias" | Align taxonomy with `Differentiable_Sellke_Agent_Based_Models.md` §2; fix in-sample CV bias (**H19**). |
| **26** | "Strong variance reduction" on heatwave counterfactual | Measured `Corr = 0.0064`, `VRF = 1.0x`! Double-solves `prob_heat` per replicate. |
| **27** | 4 distinct couplings; natural infections averted; negative-correlation rebound (`amp=0.7`, day `35`) | `:order_stat` & `:individual` identical (`VRF = 2.88`); Sec 2 doesn't subtract 25 vaccinated; Sec 3 uses `amp=0.65`, day `38` and yields `Corr = +0.094, VRF = 1.03x` (positive, not negative!). |
| **28** | "7-day bins" and "exact theoretical pattern" mixing crossover | Uses 6-day bins; tight-data `Centered` (`ESS=7.4`) & `ASIS` (`7.9`) had **lower** ESS than `NCP` (`10.2`), and means disagreed (`0.453` vs `0.552` vs `0.599`, corrupted by **C1**). |
| **29** | 6 compartments; 4-person cells nested in 30-person wings; simultaneous screening | Has **7** compartments; `30 % 4 != 0` so cells 29–32 & 89–92 cross wings (disabling `β_global` doesn't isolate wings!); `set_param` defaults `carry_autonomous=false` and approximates continuous isolation rather than collection-delay-isolation. |
| **23, 25, 26, 30 & 02, 04, 05, 08, 12** | User-facing documentation hygiene | Leak private `lab/reviews/*.md` filenames and internal ADR/test IDs (`T10`, `T18`, `ADR-006`). |

## 3. Prior Art & Confirmed Bibliographic Corrections

- **10 vignettes missing `## References` completely:** `01`, `02`, `03`, `04`, `05`, `07`, `08`, `12`, `13`, `14`.
- **14 confirmed incorrect, incomplete, or unverified bibliography entries (verified against live publisher/arXiv/medRxiv records by Codex):**

| Vignette(s) | Current Entry Defect | Verified Correction |
|---|---|---|
| **09, 21, 29** | `Ball, F., & Critcher, C. (2026)` | **Liam Critcher** (`Critcher, L.`), *J. Math. Biol.* **92**, article 77 (2026). |
| **11, 30** | `Frost, S. D. W., et al. (2026)` | **Montes-Olivas, S., Abbott, S., Funk, S., Gravenor, M. B., & Frost, S. D. W. (2026)** (`medRxiv 10.64898/2026.11.10.26367756`). |
| **15, 22** | Reinert (1995) missing DOI | Add `https://doi.org/10.1214/aoap/1177004606`. |
| **16** | Orphan `arXiv:2510.22791` in prose | **Mohammed, I., Robertson, C., & Gomes, M. G. M. (2025)** (`arXiv:2510.22791`). |
| **18** | `Kouye, H. M., Prieur, C., & Vergu, E. (2025), MMNP` unverified | Verified source includes **Gildas Mazo**: **Kouye, H. M., Mazo, G., Prieur, C., & Vergu, E.** (`arXiv:2202.07277`); also add Sobol' (1993), Jansen (1999), Janon et al. (2014). |
| **20** | Text cites `Xiang & Neal (2016)`, References only list `(2014)` | Add full 2016 reference or align year. |
| **20, 28, 30** | Authorless Malawi Rippler (*Stat. Comput.* 2026) | **Neill, A., Lester, R., Bakali, W., Roberts, A. P., Feasey, N. A., Chapman, L. A. C., & Jewell, C. P. (2026)** (`10.1007/s11222-026-10956-z`, `arXiv:2504.11836`). |
| **30** | Authorless Rippler methodology (`arXiv:2602.10924`) | **Neill, A., Chapman, L. A. C., & Jewell, C. P. (2026)** (`arXiv:2602.10924`). |
| **21** | Wrong title for `arXiv:2502.04225` | ***Stochastic heterogeneous SIR model with infection-age dependent infectivity on large random graphs*** (Pang, Pardoux & Velleret, 2025). |
| **22** | Wrong DOI for Pang & Pardoux (2022) (`AAP1718`) | Correct DOI: **`10.1214/21-AAP1717`**. |
| **22** | Wrong DOI for Forien, Pang & Pardoux (2022) (`puqr.2022014`) | Correct DOI: **`10.3934/puqr.2022019`**. |
| **24, 26** | Kong et al. (2024) missing volume/pages | *Proceedings of the IEEE*, **112(6)**, 585–608 (2024). |
| **29** | Authorless prison testing preprint (`10.64898/2026.03.13.26348273`) | **Brooks, J., et al. (..., Pellis, L.) (2026)** (`medRxiv 10.64898/2026.03.13.26348273`). |
| **30** | McVinish & Pollett (2012) wrong issue/pages (`49(3), 779–794`) | *Journal of Applied Probability*, **49(2), 521–530** (`10.1239/jap/1339878802`). |

## 4. Consensus Vignette Reorganization & Curriculum Plan

Both Gemini 4 Carbon (26-vignette / 6-part plan) and Codex GPT-6.3 Astra (32-vignette / 8-part plan) converged on the **exact same structural principles**:
1. **Retire standalone `10_experimental_extensions.qmd`:** Fold `Experimental.LowRankMixing` into the Low-Rank Mixing chapter (`21`), move `DSASpec` into the Inference track, and mark individual research features' maturity explicitly rather than grouping unrelated topics by namespace.
2. **Promote core modern ergonomics & validation early:** Move `14` (modern `@for`, `@flow`, `@interventions`, `stratify`, `observe`) and small-population exact CTMC validation (`23`) into **Part I (Foundations)** so all later vignettes share one modern API and one exact oracle.
3. **Unite split pairs consecutively:**
   - `03` + `13` (clocks) together; `13` (ecological delays) + `26` (ecological resilience) together.
   - `05` (jump SIRS/demography) + `19` (continuous `@susceptibility` waning) consecutively.
   - `09` (networks/households/space) -> `21` (low-rank/correlated traits/EPNs) -> `25` (cavity & message passing).
   - `12` (converters) -> `15` (deterministic/QMC) -> `16` (Laplace frailty/renewal) -> `22` (Volterra FLLN/FCLT).
   - `06` + `27` (coupling & split coupling) -> `18` (Sobol GSA & retrospective counterfactuals) -> `24` (three derivatives) -> `25` (cavity).
   - `07` + `10` (DSA) + `17` (rare events + `beta_interval`) -> `20` (NCP-ESS & SMC) -> `28` (Centered & ASIS).
   - `11` (discrete core) + `30` (split or consecutive: discrete oracles/weak derivatives/DKW + discrete episode MCMC).
   - `29` (mass asymptomatic testing) as the **applied policy capstone** at the end.
4. **Fix `_quarto.yml` & single-source index:** Include `index.qmd` in `vignettes/_quarto.yml` `render:`, generate both `vignettes/index.qmd` and `docs/src/vignettes.md` from one manifest, and enforce an automated CI script asserting **zero cell error outputs** across all vignettes.
