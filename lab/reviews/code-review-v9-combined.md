# Sellke.jl — Round 9 Combined Triangulated Review (HEAD `968bfc1`)

**Reviewers (independent, single-session, read-only):**
- **Gemini 4 Carbon** ([`code-review-v9-gemini4-carbon.md`](code-review-v9-gemini4-carbon.md)) — code audit, 29-vignette audit, external web bibliography verification
- **Claude Opus 5.5 (`--effort max`, 33m10s)** ([`code-review-v9-claude-opus55.md`](code-review-v9-claude-opus55.md)) — deep hand-verified math, code, and 29-vignette audit
- **Codex GPT-6.3 Astra (`high`, 17m38s, 333k tokens)** ([`code-review-v9-codex-gpt63astra.md`](code-review-v9-codex-gpt63astra.md)) — live execution of `Pkg.test()` (`32,912/32,912` PASS) & all 135 vignette cells, executable counterexamples, external DOI/record verification

---

## 1. Executive Summary

- **Zero Critical bugs across all three reviewers.** Almost all Round 8 & Opus 5.5 fixes landed cleanly (18/20 verified in full by Opus; `32,912/32,912` tests passing and `135/135` vignette cells executing under Codex).
- **Primary remaining theme:** *precondition enforcement & edge-case boundaries*. Core solvers and primary examples are mathematically sound, but several public APIs silently accept inputs slightly outside their proved scope, and two silent vignette defects + several verified bibliography/DOI errors remain.
- **Curriculum consensus (3/3):** Keep the **1–29 vignette numbering frozen** (avoid disruptive renumbering); split Part VII into **Part VII: Discrete-Time Sellke (`27–28`)** and **Part VIII: Applied Case Studies (`29`)**, deduplicate the Damselfly model between `06` and `07`, and add `prereqs` / forward signposts and executable `@assert` invariants.

### Triangulated Severity Tally (Deduplicated Root Causes)

| Severity | Codebase | Vignettes & Docs | Total |
|---|---:|---:|---:|
| **CRITICAL** | 0 | 0 | **0** |
| **HIGH** | 9 | 2 | **11** |
| **MEDIUM** | 9 | 6 | **15** |
| **LOW** | 7 | 7 | **14** |
| **Total** | **25** | **15** | **40** |

---

## 2. Part A — Codebase Findings (Deduplicated & Severity-Ranked)

### Critical
None (0/3 reviewers).

### High (`R9-H1` through `R9-H9`)

| ID | Consensus | Location | Root Cause & Concrete Fix |
|---|---|---|---|
| **R9-H1** | **3/3** (Gemini H2, Opus B-M3, Codex B-H4) | `src/noise.jl:549–568` | **`_det_draw_index` collisions & `Int64` overflow.** Shortcut `lo` for `(cls=0, sub=0, s=0)` overlaps nested Cantor pairing (`(0,5)` collides with `(1,1)` at index 5), and quartic signed pairing overflows `Int64` (`14,746 / 100,000` class-1 IDs collapse to index 1). **Fix:** Replace unchecked nested Cantor pairing with a bounded, checked mixed-radix / per-class disjoint layout (using `n_founders` / `n_classes` or odd/even disjoint bands, zero overflow). |
| **R9-H2** | **3/3** (Codex B-H1, Gemini M4, Opus B-M2) | `src/inference_ncp.jl:100–372, 634–654, 853–865`, `src/discrete_methods.jl:542–563`, `src/problem.jl:825–837` | **Gaussian latent inference can still freeze unobserved draws at runtime.** Pilot dry-run (`z = 0`, baseline `p`) misses: (a) higher-`β` proposals consuming more coordinates than `latent_dim`; (b) `StatePulse` (`LANE_PULSE`) and `carry_autonomous` (`LANE_CARRY`) interventions that don't fire on the pilot; (c) `SellkeChainBinomial` which reads `Xoshiro(seed, rep)` and ignores `z` completely; (d) `LANE_DWELL` `sub` unbounded between `n_sub_comp` and `1000`. **Fix:** Enforce runtime error on unmapped coordinates during exact inference (opt-in `allow_frozen_fallback = true` only), add static guards rejecting `StatePulse`/`carry_autonomous` and whitelisting Gaussian-compatible solvers, and bound `1 <= sub <= n_sub_comp`. |
| **R9-H3** | **2/3** (Opus B-H1, Codex B-M5) | `src/sensitivity.jl:396–406, 633, 861–868`, `src/solvers/hybrid.jl:3691–3710` | **Pulse interventions break coupling between arms (`LANE_Q_ORD` vs. `LANE_Q_IND`).** `compare_interventions` aligns algorithm type (`SellkeHybrid`) but does not propagate `force_per_agent = true` to the baseline arm when the alternative arm has a `transfer_pop` pulse. Baseline uses `LANE_Q_ORD` while alt uses `LANE_Q_IND`, dropping Vignette 21's vaccination VRF to ~1.4×. **Fix:** Set `force_per_agent = true` on **both** arms whenever either arm requires per-agent thresholds; add regression test asserting `cf_vax.vrf > 3`. |
| **R9-H4** | **2/3** (Codex B-H2, Opus Low) | `src/inference_ncp.jl:1091–1188, 1342–1348`, `src/problem.jl:143, 688–692` | **Centered/ASIS `saveat` escape & incomplete replay check.** Problem-level `saveat` in `prob.kwargs` bypasses the `kwargs` check; replay verification only checks `(n_events, u[end])`, which distinct event histories can match with different observation likelihoods. **Fix:** Inspect effective merged `prob.kwargs` + call `kwargs` (or strip/override to full event saving internally), and verify full event times, reaction IDs, and states on replay. |
| **R9-H5** | **2/3** (Codex B-H7 & B-H8, Gemini H1) | `src/rare_events.jl:357–429, 698–714`, `src/deterministic.jl:190–258`, `src/waning.jl:535–598` | **Automatic SIR reductions accept invalid topologies & mis-scale `I --> ∅`.** (a) `I --> ∅` (no `R`) leaves `abs_sp === nothing` (`sum(u_probe) == 2`), silently underestimating `β` by `N/2`; (b) `SellkeWaning` reuses `_extract_single_sir_params` which folds latent `E -> I` founders into `I0`, erasing latency; (c) non-reproducing `S + I --> R + I` passes linearity probing (`P = 0.49` vs. exact `0.0859`). **Fix:** Validate complete SIR/SEIR stoichiometry (susceptible depletion must enter the infectious lifecycle), give `SellkeWaning` a dedicated time-resolved SIR validator rejecting latent stages, handle `abs_sp === nothing` via `u_probe[s_idx] = N - 1`, and verify `rare_event_exceedance_posterior` parameter does not alter dwells. |
| **R9-H6** | **1/3** (Codex B-H3, verified counterexample) | `src/gradients.jl:266–334, 371–415` | **`score_function_gradient` fails at support-changing boundaries (`β = 0`).** At `β = 0`, returns `0 ± 0` vs. exact `0.883516` (`0.9(1 - e^{-4})`). **Fix:** Detect zero-rate active reactions whose symbolic derivative is nonzero at `pvec` and throw `DomainError` directing users to `auxiliary_path_gradient` / `coupled_fd_gradient` (matching `discrete_score_gradient`). |
| **R9-H7** | **1/3** (Codex B-H5, verified counterexample) | `src/laplace.jl:680–703` | **Multi-hit smallest-root solver can stall near a fold and return a non-root.** At `MultiHitThreshold(Gamma(3,1))`, `scale_β = 13.500135`, `s0 = 0.97702`, 400 monotone iterations stall at `H = 0.4991` (residual `6.2e-6`) while the true physical root is `13.4982`. **Fix:** Scan for the first sign change of $g(h) = F(h) - h$ (smallest positive root where $g$ crosses from $> 0$ to $\le 0$) using adaptive bracketing + derivative/fold detection, verify residual `|g(h)| < 1e-10`, and error if uncertified. |
| **R9-H8** | **1/3** (Codex B-H6, verified counterexample) | `src/volterra_limits.jl:440–475, 757–813` | **Stiff cyclic Volterra stages lose mass under 12-sweep cap.** `I -> R -> I` with `Gamma(2, 0.001)` at `dt = 0.1` drops total mass from `100` to `79.87` in one step. **Fix:** Solve the small linear within-step system `(I - M_1) * auto_influx[n, :] = rhs` directly via dense linear solve (exact to machine precision in $O(k^3)$ for $k$ cyclic nodes, zero iteration stall!), and explicitly reject autonomous cycles in `to_volterra_fclt` until within-step cyclic covariance is implemented. |
| **R9-H9** | **1/3** (Gemini M1 — promoted to High impact on centered/ASIS stability) | `src/inference_ncp.jl:155–158, 1077–1079, 1144–1158` | **`GaussianSellkeNoise` tail clamping (`Dk <= 34.54`) can break centered/ASIS replay.** `_std_norm_invcdf(-expm1(-Dk))` clamps `u <= 1 - 1e-15`, capping `Dk` at `34.54`; proposals with `acc_B > 34.54` trigger spurious replay infections. **Fix:** Overload `draw_exp(::GaussianSellkeNoise, ...)` with `-Distributions.logccdf(Normal(), z[idx])` and use `Distributions.invlogccdf(Normal(), -Dk)` in `_reconstruct_orderstat_thresholds!`. |

### Medium (`R9-M1` through `R9-M9`)

| ID | Consensus | Location | Issue & Fix |
|---|---|---|---|
| **R9-M1** | **3/3** (Gemini M5, Opus B-M5, Codex B-L2) | `Project.toml:3, 21–28, 39–61` | Missing `[compat]` bounds for all 7 `[weakdeps]`; `Phylodynamics` and `ReproductiveNumbers` UUIDs are unregistered local packages; tight patch-level compat floors; `0.1.0-DEV` version; `vignettes/Project.toml` `[sources]` requires Julia 1.11+. **Fix:** Add `[compat]` for registered weakdeps, audit/resolve unregistered weakdeps before General registration, relax patch floors. |
| **R9-M2** | **2/3** (Opus B-M4, Codex V17) | `src/laplace.jl:119–127, 663–790` | **`DegreePGF` computes annealed degree-as-frailty, not configuration-model percolation.** Clarify docstring/V17 prose (or add explicit configuration-model bond-percolation final size via `excess_degree_pgf`). |
| **R9-M3** | **2/3** (Gemini L3, Codex B-M3) | `src/observations.jl:435–472, 553–568`, `src/inference_ncp.jl:767–779` | **Irregular incidence bin reconstruction (`[0,2,3]` → `[1,2,3]`) + `observation_loglikelihood(::PrevalenceSurvey)` skips `species` check.** Store `bin_edges` in `observe(...)` output, consume directly in `_resolve_obs_times`, and mirror `species` check into `observation_loglikelihood`. |
| **R9-M4** | **1/3** (Codex B-M1) | `src/solvers/order_stat.jl:257–262`, `src/inference_ncp.jl:193–207` | **Gaussian census rejects valid complete susceptible exhaustion** because `order_stat.jl` eagerly draws sentinel spacing `S0 + 1` after the last susceptible is infected. **Fix:** Only draw the next `group_B` spacing when `u[grp.src_sp] > 0` (or reserve sentinel slot). |
| **R9-M5** | **1/3** (Codex B-M2) | `src/laplace.jl:626–638, 1044–1104` | `herd_immunity_threshold` returns `0.0` for `R0 <= 1` before checking finite positive initial hazard; `dwell_laplace(Weibull(1.1, 1.0), -1.2)` falsely returns `Inf` from fixed `t_hi = 28` tail panel heuristic. **Fix:** Validate initial hazard first; for super-exponential tails (`Weibull(α > 1)`), use adaptive `QuadGK`/extended `t_hi` instead of returning `Inf`. |
| **R9-M6** | **1/3** (Gemini M2) | `src/laplace.jl:845` | `laplace_sellke_ode` throws `InexactError` (`ceil(Int, Inf)`) on `MultiHitThreshold(shape < 1)`. **Fix:** Guard `isfinite(eab)` and clamp `sub`. |
| **R9-M7** | **1/3** (Opus B-M1, Gemini M3) | `src/gradients.jl:277–281, 312–314, 396–408` | `score_function_gradient` hits `0 * Inf = NaN` / `InexactError` when `tspan[2] == Inf`, and silently falls back to `SellkeIndividual()` for unsupported `@flow`/`@interventions`/`@infectivity`/`@susceptibility` models. **Fix:** Require finite `tspan[2]` (or skip terminal integral when absorbed) and throw explicit `ArgumentError` on unsupported features. |
| **R9-M8** | **1/3** (Codex B-M4) | `src/sensitivity.jl:465–565, 607–631` | `retrospective_counterfactual` loses realized founder ages under `GrowthAge` / `:equilibrium` / `AgeDensity`, reads coarse `observed_sol(t_int)` instead of event ledger, and doesn't restore `@flow` continuous state. **Fix:** Reject non-`:fresh`/non-`InitialHistory` and `@flow` models upfront unless supported, and verify full-event state at `t_int`. |
| **R9-M9** | **1/3** (Codex B-M6, B-M7) | `src/volterra_limits.jl:151–190`, `src/deterministic.jl:303–359` | Competing coincident `Dirac` atoms split 50/50 in Volterra vs. deterministic priority in simulator; `qmc_ensemble` silently truncates `M` to `(M ÷ n_shifts) * n_shifts` and overstates SE unbiasedness / VRF baseline. **Fix:** Reject competing distributions with coincident atoms in Volterra (or match simulator tie-breaking); document/validate `M` divisibility and variance vs. SE unbiasedness in `qmc_ensemble`. |

### Low (`R9-L1` through `R9-L7`)
- **R9-L1:** Replace remaining `UInt64(seed)` with `seed % UInt64` across `inference_ncp.jl`, `gradients.jl`, `discrete_methods.jl`, `volterra_limits.jl`, `sensitivity.jl` (Gemini L1).
- **R9-L2:** `discrete_episode_mcmc` missing `(ns >= 4, nb >= 0, np >= 1)` guards, hardcoded `hazard_mode`, and storing `z` accept rate in `mean_ess_evals` (Gemini L2, Opus Low).
- **R9-L3:** `auxiliary_path_gradient` non-negative state feasibility check when `rates[j] == 0 && dra[j] > 0` (Gemini L4).
- **R9-L4:** Stale `NCPInferenceResult` docstring saying "unbiased" log evidence (`inference_ncp.jl:405`), "Chemical Langevin" wording in `volterra_limits.jl:542`, and internal ADR tags in docstrings (Opus Low).
- **R9-L5:** `PrevalenceSurvey` `mode = :incidence` silent acceptance (`observations.jl:441`) (Opus Low).
- **R9-L6:** Unify `SellkeWaning` `kwargs...` / replicate-override handling and SMC particle-weight ESS labeling (Codex B-L1).
- **R9-L7:** Stale "14-part" vignette references in `README.md:26` and `docs/src/index.md:7–9, 26` + legacy `docs/src/vignette_*.md` titles (Gemini L5, Opus A.3).

---

## 3. Part B — Vignettes Audit (Content, Citations & Curriculum)

### B.1 Must-Fix Vignette Bugs & Accuracy Issues

1. **Vignette 08 (`vignettes/08_waning_demography_and_shedding.qmd:71, 80–81`) — HIGH (3/3 consensus):**
   - `rn_shed` orders species `[:S, :W, :I, :R]`; `u0_shed = [:S => 38, :I => 2, :W => 0, :R => 0]` is never used, and lines 80–81 pass `[38, 2, 0, 0]`, initializing `W = 2, I = 0` (2 environmental particles, 0 infectives). Fix: use `resolve_u0(..., u0_shed)` + symbolic `s_idx` and add an `@assert` on `I == 2, W == 0` and Level-1 vs. RTC agreement (`17.06` vs. `17.57`).
2. **Vignette 28 (`vignettes/28_discrete_oracles_gradients_and_fluctuations.qmd:74` vs. `92–116`) — HIGH/MED (3/3 consensus):**
   - Prose line 74 still describes the old `(0.5, 0)` vs. `(0, 0.5)` zero-variance coupling and says stepwise draws are independent, whereas lines 92–116 run `(0.45, 0.15)` vs. `(0.15, 0.35)` with exact variances **0.0778** (persistent) vs. **0.2978** (shared stepwise) vs. **0.4962** (independent), theoretical **VRF = 3.83×**. Fix prose and add analytic variance assertions.
3. **Vignette 21 (`vignettes/21_global_sensitivity_and_coupled_counterfactuals.qmd:108–119`) & Vignette 20 (§2) — HIGH via `R9-H3` (2/3):**
   - Line 119's claim that `transfer_pop` locks every remaining susceptible's threshold across the coupled pair is currently broken because baseline uses `LANE_Q_ORD` while the pulse arm uses `LANE_Q_IND`. Fixing `R9-H3` restores true coupling (`VRF > 3×`); also align vaccination sign/label (`-34.78` change vs. `+34.78` averted).
4. **Vignette 06 (`vignettes/06_dsl_interventions_stratification_observations.qmd:72–73, 128–163, 241`) — MEDIUM (2/3: Opus + Codex):**
   - Behavioral SIR `β(1-c)/N` with `c' = α I/N - δ c` can exceed `c > 1` on stochastic paths → `DomainError`! Fix to bounded `c' = α (I/N) (1 - c) - δ c` (or `exp(-c)`). Use dedicated `V` compartment for vaccination pulse, rename "Profile log-likelihood" to "Conditional log-likelihood slice", and deduplicate Damselfly against Vignette 07.
5. **Vignette 29 (`vignettes/29_mass_asymptomatic_testing_and_control.qmd`) — MEDIUM refinement (Codex):**
   - Both Round 8 fixes (`carry_autonomous = true` and `32×4` nested cells/wings) verified mathematically sound! Remaining polish: move the screening-window hazard caveat up to Section 2; add a clean factorial / ceteris-paribus comparison so frequency, sensitivity, and turnaround aren't confounded (and isolate `β_global = 0` separately from halving `β_wing`); guard `t_trig + 1.0 < 80.0`; add structural + `<= 30` secondary-case assertions; replace `0.8862269254527579` with `SpecialFunctions.gamma(1.5)`.
6. **Additional prose/precision fixes across vignettes (Medium/Low):**
   - **05:49,99:** Soften `"dramatically smaller"` (`148.9 / 143.4 / 139.7`) and change `"endemic/final size"` → `"final size"`.
   - **07:106,119,170:** Clarify FD (not ForwardDiff) and β-only loop; avoid internal `_DrivenClassPool`.
   - **11:25,104–109,119,157,176:** Remove `"seasonal"` (it's constant + step heatwave); label midpoint integration accurately; print `E[R | Alive == 0]`; fix the inaccurate order-statistic interleaving caveat on L176.
   - **12:9, 27:122:** Don't credit `MutableBinaryMinHeap` to Bootsma & van Boven; fix `"Ring + shortcuts"` comment in V27 (pure ring).
   - **13:** Actually compare `LowRankMixing` vs. `LowRankContact` in the comparison section; avoid internal `LANE_HET_SUS`.
   - **14:39,140,150:** Fix `3^5` comment, change `"(exact!)"` on MC estimate to `"(unbiased!)"`, tighten cavity caveat & unit (`O(k_cavity)` trajectories).
   - **16:38–47,148–156:** Clarify stratified moments are approximate (not exact) and explain internal pooled-variance VRF vs. external MC SE.
   - **17:15,38–39,60,81:** Clarify `DegreePGF` is annealed degree-as-frailty (not configuration-model bond percolation) and `corr` is a mixing weight.
   - **18:11,13:** Clarify $\bar{u}(t)$ count scale and linear-noise Gaussian limit (not nonlinear Chemical Langevin SDE).
   - **22:20,115,121:** Fix `"10 tapes"` → `12`; qualify `"strictly unbiased"` for non-Markov FD / time-dependent GL4 branches.
   - **23:13–15,95,115,125:** Update branching-process factor (`~7.4×`, finite-population exact `10.6×`), match mean `β = 0.55` in uncertain-β demo, qualify LogNormal tilt & upper-tail complexity.
   - **25:105 & 26:11:** Refine posterior-geometry explanation (marginal count likelihood has plateaus, full joint posterior is not piecewise constant); soften `"mixes effortlessly"` in V26.
   - **Manifest/index maturity table:** Replace unconditional `"exact"` / `"strictly unbiased"` / `"enforced by lane census"` claims with precise model-specific scope guarantees, and fix the subtitle referencing discrete-time control for V29.

### B.2 Verified Bibliographic Corrections (All Independently Checked)

| Vignette(s) | Required Correction |
|---|---|
| **25, 26, 28** | **`Neill, A.` → `Neill, J.`** (James Neill, both `arXiv:2504.11836` and `arXiv:2602.10924`) and **`Roberts, A. P.` → `Roberts, G. O.`** (Gareth O. Roberts, *Stat. Comput.* 36(5), article 208, 2026). |
| **09, 18** | **Forien, Pang, Pardoux & Zotsa-Ngoufack (2025)** published title is *"Stochastic epidemic models with varying infectivity and **waning immunity**"* (*Ann. Appl. Probab.* 35(3), 2175–2216, `10.1214/25-AAP2170`). |
| **17** | **Mohammed, Robertson & Gomes (2025)** (`arXiv:2510.22791`) actual title is *"On the simultaneous inference of susceptibility distributions and intervention effects from epidemic curves"*. |
| **18:122** | **Prescott & Baker (2020)** DOI → `10.1137/18M1229742`. |
| **19:115** | **Neal (2012)** DOI → `10.1007/s11222-010-9216-x`. |
| **21:178** | **Le Maître, Knio & Moraes (2015)** DOI → `10.1063/1.4922922`. |
| **21:14, 180** | **Kouye, Mazo, Prieur & Vergu (2024)** published in *Comput. Appl. Math.* 43(7), 409 (`10.1007/s40314-024-02897-y`), title *"...continuous-time Markov chain model motivated by epidemiology"*. |
| **22:162** | **Gao, Li & An (2026)** DEpiABS: add AAMAS 2026 venue alongside `arXiv:2602.12102`. |
| **28:215** | **McVinish & Pollett (2012)** JAP 49(2) (`10.1239/jap/1339878802`) is *"A central limit theorem for a discrete-time SIS model with individual variation"*, NOT patch occupancy (which is *J. Math. Biol.* 67, 2013). |
| **Missing canonical refs** | Add **Beentjes & Baker (2019)** (QMC for stochastic simulation, V16), **Heidergott & Vázquez-Abad (2008)** (weak derivatives, V28), **Gurney, Blythe & Nisbet (1980)** (blowflies, V07), **Britton, Ball & Trapman (2020)** / **Bernstein (1928)** (V17), **Gillespie (1977, 2000)** (V02/V15), and prune or cite unreferenced entries (ideally centralizing into `vignettes/references.bib`). |

### B.3 Curriculum & Pedagogical Ordering Consensus
- **Keep 1–29 file numbering frozen** (3/3 consensus).
- **Split Part VII** in `vignettes/manifest.jl` into **Part VII: Discrete-Time Sellke (`27`–`28`)** and **Part VIII: Applied Case Studies (`29`)** (zero file renames).
- **Deduplicate Damselfly** between Vignettes `06` and `07`, **retitle Vignette `19`** cleanly, add a `prereqs` / `"Builds on:"` callout in `manifest.jl`, and retire the stale `"14-part"` text in `README.md` and `docs/src/index.md`.

---

## 4. Prioritized Action Plan

- **P0 (Correctness & Must-Fix Vignettes):** `R9-H1` through `R9-H9` (codebase + regression tests for every counterexample), Vignette 08 (`u0_shed`), Vignette 28 (L74 prose + analytic variance assertions), Vignette 21/20 (pulse coupling via `R9-H3`), Vignette 06 (bounded caution ODE), and the 9 verified bibliography/DOI fixes.
- **P1 (Statistical Precision, Maturity Claims & Packaging):** `R9-M1` through `R9-M9` (`Project.toml` weakdeps `[compat]` & unregistered extensions, `DegreePGF` clarification, `observe` bin edges, `order_stat` exhaustion sentinel, `dwell_laplace` super-exponential tail, `laplace_sellke_ode` guard, `score_function_gradient` `Inf`/scope guards, `retrospective_counterfactual` guards, Volterra competing `Dirac` & `qmc_ensemble` clarity), Vignette 29 factorial/assertions polish, manifest maturity table & Part VIII split, and `README.md` / `docs/src/index.md` updates.
- **P2 (Hardening & Ergonomics):** `R9-L1`–`R9-L7`, remaining minor vignette prose/positional-index cleanups, executable sanity `@assert`s in `vignettes/` + `verify_vignettes.jl` checks, and optional centralization to `vignettes/references.bib`.
