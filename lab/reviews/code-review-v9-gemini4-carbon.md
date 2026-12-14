# Round 9 Independent Technical Review of `Sellke.jl` (`HEAD 968bfc1`) — Gemini 4 Carbon

## 1. Executive Summary

**Overall Verdict: Strong, mathematically mature pre-release codebase — ready for release after a small, targeted polish pass (zero Critical bugs; 2 High codebase bugs + 1 High silent vignette bug).**

Commit `968bfc1` cleanly resolves the major Round 8 / Opus 5.5 issues: `QMCSellkeNoise` multi-class injectivity, `SplitSellkeNoise` Weyl replicate offsets, `GaussianSellkeNoise` lane census and `sub_id`-disjoint `LANE_BRANCH`, `saveat` rejection and trajectory replay verification in centered/ASIS MCMC, Geyer (1992) IMSE ESS, `laplace.jl` singular-hazard and `dwell_laplace` tail-divergence guards, composite 4-point Gauss–Legendre quadrature in `score_function_gradient`, and the single-source `vignettes/manifest.jl` + strict `vignettes/verify_vignettes.jl` infrastructure.

### Issue Counts by Severity

| Area | Critical | High | Medium | Low | Total |
|---|---:|---:|---:|---:|---:|
| **Part A — Vignettes (Content, Citations, Curriculum)** | 0 | 1 | 5 | 8 | **14** |
| **Part B — Codebase & Packaging (`src/`, `Project.toml`, `docs/`)** | 0 | 2 | 5 | 5 | **12** |
| **Combined** | **0** | **3** | **10** | **13** | **26** |

### Biggest Remaining Gaps

1. **Silent `N/2` scaling bug in `_extract_single_sir_params` (`src/rare_events.jl:374–390`) and `continuum_sellke` (`src/deterministic.jl:210–236`):** Any closed SIR model written with `I --> ∅` (no explicit absorbing `R` species) yields `abs_sp === nothing` and `sum(u_probe) == 2.0`, silently underestimating `β` by a factor of `N/2`.
2. **Non-injective `_det_draw_index` in `DeterministicSellkeNoise` (`src/noise.jl:554–568`):** The shortcut `cls == 0 && sub == 0 && s == 0 && lo >= 1 => return lo` surjects onto all of $\mathbb{Z}_{\ge 1}$, causing every secondary infectee (`cls >= 1`), competing (`sub >= 1`), or multi-stage (`step >= 2`) draw to collide with a founder draw.
3. **Silent initial-condition species-order bug in Vignette 08 (`vignettes/08_waning_demography_and_shedding.qmd:80–81`):** `rn_shed` has Catalyst species order `[:S, :W, :I, :R]`, `u0_shed = [:S => 38, :I => 2, :W => 0, :R => 0]` is defined on line 71 and never used, and lines 80–81 pass raw `[38, 2, 0, 0]`, silently simulating `(S=38, W=2, I=0, R=0)`.
4. **Prose–code mismatch in Vignette 28 (`vignettes/28_discrete_oracles_gradients_and_fluctuations.qmd:74` vs. `92–116`):** Line 74 still describes the old `(0.5, 0)` vs. `(0, 0.5)` zero-variance coupling example while the code below runs the revised `(0.45, 0.15)` vs. `(0.15, 0.35)` shifted-exposure benchmark.
5. **Four verified bibliographic errors across Vignettes 09, 17, 18, 21, 25, 26, 28:** Wrong author initials (`Neill, A.` → `Neill, J.`; `Roberts, A. P.` → `Roberts, G. O.`) in Vignettes 25/26/28; wrong published titles for Forien et al. (2025) in Vignettes 09/18 and Mohammed et al. (2025) in Vignette 17; stale 2022 preprint entry for Kouye et al. (published 2024 in *Comput. Appl. Math.*) in Vignette 21.
6. **Registry readiness (`Project.toml`):** Missing `[compat]` bounds for all 7 `[weakdeps]`, two unregistered/local weakdep packages (`Phylodynamics`, `ReproductiveNumbers`), and stale "14-part" vignette counts in `README.md:26` and `docs/src/index.md:26`.

---

## 2. Part A — Vignettes Deep Audit (`01`–`29`, `index.qmd`, `manifest.jl`, `verify_vignettes.jl`, `docs/src/vignettes.md`)

### A.1 Content & Mathematical/Empirical Accuracy

#### Verification of Key Round 8 Fixes
- **Vignette 29 (`carry_autonomous = true` + nested 32×4 cells/wings): SOUND.** Verified directly against `src/solvers/hybrid.jl:3334–3392` (`_carry_event_heap`) and `src/problem.jl:152,225` (`keep_params` retains `:τ_screen`). Opening a 1-day screening window (`τ_screen: 0 -> iso_rate`) triggers the new-exit branch (`d_old_k === nothing`, line 3371) for all currently infectious hosts; closing the window (`iso_rate -> 0`) conditionally resamples any losing `Gamma`/`Weibull` recovery clock given survival past the winning screening clock `τ_old_exact` (lines 3351–3369), which by the tower property preserves the **exact** marginal distribution of non-exponential recovery times. The `MultiLayer` geometry (`32` cells of `4` strictly nested inside `4` wings of `32`, `N = 128`) and the day-0 cohorting bound caveat (line 158) and testing-pulse caveat (line 208) are all mathematically accurate.
- **Vignette 14 (clamping vs. deletion): SOUND.** Lines 115–144 cleanly compare `W_full` (`β/4`), `W_clamped_3` (`β/4`), and `W_deleted_3` (`β/3`) against exact labelled CTMC oracles (`build_network_sir_ctmc_oracle`), unambiguously demonstrating why clamping a node susceptible leaves pairwise hazards intact while deleting it inflates `β/(N-1)`.
- **Vignette 28 (shifted-exposure persistent coupling): NEEDS PROSE FIX.** The code in lines 92–116 (`(0.45, 0.15)` vs. `(0.15, 0.35)`, $H_A = 0.7603$, $H_B = 0.5933$) is mathematically exact and yields a well-defined positive variance and VRF, **but line 74 in the prose above still describes the old schedule $p^A = (0.5, 0)$ vs. $p^B = (0, 0.5)$ with $\mathrm{Var}(Y_A - Y_B) = 0$**. All other formulas (`discrete_boundary_gradient`, Binomial weak derivative, `discrete_competing_exit`, truncated-exponential mean $a + 1 - w/\mathrm{expm1}(w)$, Massart DKW radius, fluctuation covariance recursion) are exact.
- **Vignette 23 (tail log-prob & Dirac/Exponential ratio): SOUND.** Analytically verified: (i) `k = 2, n = 2` formula $(1 - e^{-h_1})(1 + e^{-h_1} - 2e^{-h_2})$ is exact; (ii) extreme tail `H_j = 1e-4 * j` (`k = 10, n = 50`) gives $\ln(\frac{50!}{40!}\frac{11^9}{10!}10^{-40}) \approx -47.49$ ($p \approx 2.37 \times 10^{-21}$), matching line 39 (`~ -47.5`, `~ 2.4e-21`); (iii) joint Cramér–Chernoff saddlepoint $\mu^*/\mu_0 = (\alpha_{\mathrm{eff}} + 1)/(\alpha_{\mathrm{eff}} + R_{\mathrm{eff}})$ is exact for Gamma/Exponential dwells; (iv) Dirac vs. Exponential tail ratio at $R_0 = 0.40, k = 20$ is $\approx 7.9\times$ in the branching-process limit (and ~6–8x at $N=100$), matching line 95.
- **Vignette 22 (coupled-FD bias vs. unbiased estimators): SOUND.** Cleanly separates local fixed-tape event-time/saltation derivatives (Derivative 1) from expectation gradients (Derivative 2: strictly unbiased LOO-CV `score_function_gradient` and `auxiliary_path_gradient` vs. $O(h^2)$-biased `coupled_fd_gradient`) and smooth surrogates (Derivative 3), benchmarked against `ctmc_sensitivity`.
- **Vignette 25 (multi-seed SMC Bayes factor): SOUND (citation errors only).** Lines 77–96 run 5 independent SMC seeds (`9:13`) and report mean ± SE of the log Bayes factor; line 15 accurately notes that under adaptive tempering $\widehat{Z}$ is consistent rather than strictly unbiased and $\log \widehat{Z}$ has downward Jensen bias.
- **Vignette 11 (surviving vs. collapsed resource averages): MOSTLY SOUND.** Lines 157–170 cleanly distinguish unconditional `E[R(25)]` (elevated above `R_mf(25)` by collapse `Alive == 0`) from persistence-conditioned `E[R(25) | Alive > 0]` (held below `R_mf(25)`). Minor prose–code mismatch on line 25 ("seasonal environment $E(t)$" when `E_env = 0.5` is constant outside the step heatwave).
- **Vignette 21 (history-conditioned contrast): SOUND.** Lines 16 & 125–129 accurately present `retrospective_counterfactual` as a residual-audited, `InitialHistory`-conditioned prospective policy contrast and explicitly distinguish it from full Pearlian abduction of post-`t_intervene` latent traits.

#### Per-Vignette Audit Table (`01`–`29`)

| # | Vignette | Verdict | Findings (Exact Lines) |
|--:|---|---|---|
| 1 | `01_sir_basics.qmd` | **PASS** | Clean. Minor: positional `st[1..3]` on L81; `Exp(γ)` rate notation in prose (L12) vs. `Distributions.Exponential(θ)` scale convention elsewhere. |
| 2 | `02_classification_and_engines.qmd` | **PASS** | Clean. Verified `total_infected == ∑ Z_a` (`src/solvers/final_size.jl:24`), matching "mean Z" on L92. |
| 3 | `03_exact_ctmc_and_gradient_oracles.qmd` | **PASS** | Clean & exact. Minor: positional `st[1], st[2]` on L43,47,58,59,90 (safe here since `sir` has `[:S,:I,:R]`). |
| 4 | `04_non_exponential_dsl.qmd` | **PASS** | Clean & exact. Minor: positional `rates[2], rates[3]` and state vector `[100.0,1.0,1.0,0.0]` on L46–49. |
| 5 | `05_initial_conditions_and_heterogeneity.qmd` | **PASS (minor)** | L40 label `"ages ≈ 4.5"` for exact `fill(4.5, 20)`. L99 says `"endemic/final size"` for a closed SIR epidemic (no endemic equilibrium). |
| 6 | `06_dsl_interventions_stratification_observations.qmd` | **PASS (minor)** | §2.2 duplicates Damselfly model from Vignette 07 with a different (logistic) food ODE and uses `SellkeHybrid(CalendarTimeInversion())` / `CHVInversion` before Vignette 10 introduces them (L106–107). L8 mentions `CategoricalInterventions.jl` and `ecorecipes` without references. |
| 7 | `07_stochastic_ng_and_clocks.qmd` | **PASS (minor)** | Math exact. Uses `ContinuousFlow` + `CHVInversion` before Vignette 10 (L221–238); L218,259 reach into internal `prob.report.structural.adapted.species_names`; L240,274 assume `(A, L)` order; L10,30 mention `CompetingClocks.jl`/`AlgebraicABMs.jl` without formal refs. |
| 8 | `08_waning_demography_and_shedding.qmd` | **FAIL (HIGH)** | **Silent modeling bug (L71, 80–81):** `rn_shed` orders species `[:S, :W, :I, :R]` (first appearance in `S + W --> I + W`). `u0_shed = [:S => 38, :I => 2, :W => 0, :R => 0]` is never used; L80–81 pass `[38, 2, 0, 0]`, silently initializing `S=38, W=2, I=0, R=0` (2 pathogen particles, 0 infectives!). Fix: `u0_vec = resolve_u0(rep_shed.structural.adapted, u0_shed)` + symbolic `s_idx` (cf. `test/test_m2b.jl:286–292`). |
| 9 | `09_continuous_waning_immunity.qmd` | **NEEDS FIX (MED)** | Endemic equilibrium math (L47) verified exact. **Citation title error (L120):** Forien et al. (2025) title is *"varying infectivity and **waning immunity**"*, not *"and susceptibility"*. Minor scientific note (L102): `s_het` adds an unnormalized `infectivity` kernel alongside `waning_rate_dist`, changing effective $R_0$ simultaneously without noting this in prose. |
| 10 | `10_continuous_hazards_and_pdmp.qmd` | **PASS** | Exact inversion math & assertions. Minor: positional `u_vec[2]`, `u[1]*u[2]`, `xd[2]` (L45,55,96). |
| 11 | `11_ecological_resilience_hybrid_abm.qmd` | **PASS (minor)** | Exogenous survival/sensitivity and surviving-vs-collapsed resource analysis are sound. Minor prose–code mismatch (L25): mentions `"seasonal environment E(t)"` when `E_env = 0.5` is constant outside the step heatwave. Forward-calls `compare_interventions` (L52, introduced in Vignette 21). Unused ref: Cook et al. (2008). |
| 12 | `12_networks_and_households.qmd` | **PASS** | Clean. Forward-calls `secondary_cases` (L42, Vignette 24). 3 uncited refs in bibliography. |
| 13 | `13_lowrank_correlated_traits_and_epn.qmd` | **PASS (minor)** | Verified `R0_eff` + `laplace_final_size` (L92–93) exact against `src/laplace.jl:781`. Forward-calls 4 Laplace functions from Vignette 17 (L90–93,115) and `LANE_HET_SUS` (L38). Minor: `complete_network(50; weight=1/50)` has $R_0 = 2.45$ (49 neighbors) vs. `branching_extinction_prob` $R_0 = 2.50$. |
| 14 | `14_exact_cavity_and_message_passing.qmd` | **PASS** | Pathwise identity, DMP tree vs. loop, randomized cavity gradient, and clamping-vs-deletion section all sound. Minor: L39 comment says `(3^5 reachable configurations)` (actual reachable count with node 1 infected is strictly $< 3^5$). |
| 15 | `15_problem_converters.qmd` | **PASS (minor)** | Assertions and Erlang/ODE/SDE/PDMP/ChainBinomial conversions sound. Forward-uses `SellkeDiscrete` 12 vignettes before Vignette 27 (L281–313). Minor positional `.u[end][1]`, `xd[2]` (L109,166,197,296,322). |
| 16 | `16_deterministic_and_qmc_sellke.qmd` | **PASS** | Clean and accurate (note underlying `_det_draw_index` collision bug in `src/noise.jl` reported in Part B; Vignette 16's own single-stream examples are unaffected except in multi-cohort runs). |
| 17 | `17_laplace_transform_frailty_and_renewal.qmd` | **NEEDS FIX (MED)** | All math (`HIT = 1 - 3^{-1/3} = 30.7%`, `DegreePGF`, Bernstein diagnostic, normalized renewal kernel) exact. **Citation title error (L188):** Mohammed et al. (2025) `arXiv:2510.22791` actual title is *"On the simultaneous inference of susceptibility distributions and intervention effects from epidemic curves"*. Minor: clarify `corr`/`ρ` (L54,81) is the linear mixing weight (as in Vignette 13 L96), not Pearson correlation. |
| 18 | `18_volterra_flln_fclt_limits.qmd` | **NEEDS FIX (MED)** | Cohort survival covariance $\bar{F}(t\vee s)(1-\bar{F}(t\wedge s))$ exact. **Citation title error (L120):** Forien et al. (2025) *"waning immunity"*, not *"susceptibility"*. Minor (L11): clarify $\bar{u}(t)$ is on count scale (i.e. $N\bar{x}(t)$) in $\hat{U}^N(t) = N^{-1/2}(U^N(t) - \bar{u}(t))$. |
| 19 | `19_coupling_and_inference.qmd` | **PASS** | Clean, well-caveated, exact `beta_interval` / `rao_blackwell_posterior`. |
| 20 | `20_coupling_strategies_and_split_coupling.qmd` | **PASS** | Clean head-to-head benchmark and honest non-monotone rebound caveat. Minor positional `u[1]`, `u[2]+u[3]-5`, `sb(38.0)[2]` (L39,59,86,125). |
| 21 | `21_global_sensitivity_and_coupled_counterfactuals.qmd` | **PASS (minor)** | Sobol' GSA, `LANE_PULSE`, and history-conditioned `retrospective_counterfactual` all sound. Minor: positional `retro.u_at_intervention[1..3]` (L150–151); update Kouye et al. (2022) ref (L180) to 2024 published paper. |
| 22 | `22_differentiable_sellke_three_derivatives.qmd` | **PASS** | Sound three-derivative taxonomy and exact CTMC oracle benchmarks. Minor positional `u[1]` / `sol.u[end][1]` (L83–84). |
| 23 | `23_rare_event_rao_blackwell_importance_sampling.qmd` | **PASS** | All four variance-reduction layers, saddlepoint formula, extreme-tail log-prob, and Dirac/Exp ratio verified exact. |
| 24 | `24_transmission_trees_and_diagnostics.qmd` | **PASS** | Clean. `DSA` scaling `β_sir = β_true * N_big / S0` (L111) matches `S(0)=1, I(0)=I0/S0` exactly. |
| 25 | `25_noncentered_sellke_inference.qmd` | **NEEDS FIX (MED)** | Content & 5-seed SMC Bayes factor sound. **Citation author errors (L116–117):** `Neill, A.` → `Neill, J.` (both papers) and `Roberts, A. P.` → `Roberts, G. O.` (`arXiv:2504.11836`). |
| 26 | `26_centered_ncp_and_asis_inference.qmd` | **NEEDS FIX (MED)** | Content & weak-vs-tight surveillance benchmark sound. **Same citation author errors (L120–121):** `Neill, A.` → `Neill, J.` and `Roberts, A. P.` → `Roberts, G. O.`. |
| 27 | `27_discrete_time_sellke.qmd` | **PASS** | Clean, exact Reed–Frost identity, continuous coupling, discrete renewal, open demography, networks/households. |
| 28 | `28_discrete_oracles_gradients_and_fluctuations.qmd` | **NEEDS FIX (MED)** | **Prose–code mismatch (L74 vs. L92–116):** L74 describes old `(0.5, 0)` vs. `(0, 0.5)` ($\mathrm{Var}=0$) while code runs `(0.45, 0.15)` vs. `(0.15, 0.35)`. **Same citation author errors (L219–220):** `Neill, A.` → `Neill, J.` and `Roberts, A. P.` → `Roberts, G. O.`. |
| 29 | `29_mass_asymptomatic_testing_and_control.qmd` | **PASS** | Sound `carry_autonomous = true` screening windows, stopping-time state-triggered control, strictly nested `32×4` cells/wings, and caveats. Minor: replace hardcoded `0.8862269254527579` (L37) with `SpecialFunctions.gamma(1.5)` or `weibull_mean_cv` for readability. |

#### Infrastructure Files (`index.qmd`, `manifest.jl`, `verify_vignettes.jl`, `docs/src/vignettes.md`, `_quarto.yml`)
- `vignettes/manifest.jl`, `vignettes/index.qmd`, and `docs/src/vignettes.md` are fully synchronized (29 entries, 7 parts, matching titles and file stems).
- `vignettes/verify_vignettes.jl` strictly catches all Quarto error cells; however, it cannot catch silent modeling bugs like Vignette 08 without `@assert` checks inside vignettes.
- Cosmetic: 9 vignettes (`01, 02, 04, 05, 08, 10, 12, 19, 24`) declare `engine: julia` in frontmatter while the other 20 rely on `vignettes/_quarto.yml:7`.
- Stale documentation: `docs/src/index.md:26` still refers to a `"14-part progressive tutorial series"`, and `README.md:26` still cites `01_sir_basics.qmd` through `14_dsl_interventions_stratification_observations.qmd`.

---

### A.2 Prior Art & Citations Audit

#### 1. Verified Bibliographic Errors to Fix (4 Concrete Errors)

1. **Wrong author initials on Neill et al. (2026) — Vignettes 25 (L116–117), 26 (L120–121), 28 (L219–220):**
   - Current: `Neill, A., Lester, R., Bakali, W., Roberts, A. P., Feasey, N. A., Chapman, L. A. C., & Jewell, C. P. (2026)` and `Neill, A., Chapman, L. A. C., & Jewell, C. P. (2026)`.
   - Verified ground truth (`arXiv:2504.11836` / `10.1007/s11222-026-10956-z` and `arXiv:2602.10924`): First author is **James Neill (`Neill, J.`)**, NOT `Neill, A.`; fourth author on `2504.11836` is **Gareth O. Roberts (`Roberts, G. O.`)**, NOT `Roberts, A. P.`.
2. **Wrong published title on Forien et al. (2025) — Vignettes 09 (L120), 18 (L120):**
   - Current: *"Stochastic epidemic models with varying infectivity and susceptibility."*
   - Verified ground truth (*Ann. Appl. Probab.* 35(3), 2175–2216, `10.1214/25-AAP2170`): *"Stochastic epidemic models with varying infectivity and **waning immunity**."*
3. **Wrong title on Mohammed et al. (2025) — Vignette 17 (L188):**
   - Current: *"Distinguishing individual variation in susceptibility from time-varying contact rates in epidemic models."*
   - Verified ground truth (`arXiv:2510.22791`): *"On the simultaneous inference of susceptibility distributions and intervention effects from epidemic curves."*
4. **Outdated preprint entry for Kouye et al. (2022) — Vignette 21 (L180):**
   - Current: 2022 arXiv preprint with old title.
   - Verified published venue: Kouye, H. M., Mazo, G., Prieur, C., & Vergu, E. (2024). *Performing global sensitivity analysis on simulations of a continuous-time Markov chain model motivated by epidemiology*. *Computational and Applied Mathematics*, 43(7), 409. `https://doi.org/10.1007/s40314-024-02897-y` (also update prose citation on L14 from `2022` to `2024`).

*(All other recent 2025–2026 citations were independently web-verified as genuine and accurate: Forien & Pardoux 2026 `arXiv:2606.11845`; Bootsma & van Boven 2026 `10.64898/2026.07.16.26358219`; Ball & Critcher 2026 *J. Math. Biol.* 92, 77; Pang, Pardoux & Velleret 2025 `arXiv:2502.04225`; Ball 2026 *J. Appl. Probab.* 63(4), 1458–1480; Izyumtseva et al. 2026 `arXiv:2608.22122`; Steele & Warne 2026 *PLOS Comput. Biol.* 22(8), e1014687; Quera-Bofarull et al. 2025 `arXiv:2509.03303`; Gao, Li & An 2026 `arXiv:2602.12102`; Montes-Olivas et al. 2026 `10.64898/2026.11.10.26367756`; Brooks et al. 2026 `10.64898/2026.03.13.26348273`.)*

#### 2. Uncited Bibliography Entries & Missing Canonical References
- **Listed in References but never cited in vignette prose:** Cook et al. (2008) in Vignette 11; Ball & Critcher (2026), Janson et al. (2017), Benincà et al. (2020) in Vignette 12; House (2014), Ball & Clancy (1993), Ball & Critcher (2026), Pang et al. (2025) in Vignette 13; Wilkinson, Ball & Sharkey (2017) in Vignette 14; Pflug (1996), Asmussen & Glynn (2007), Arya et al. (2022), Quera-Bofarull et al. (2025), Gao et al. (2026) in Vignette 22; Steck (1971), Asmussen & Glynn (2007) in Vignette 23; Lau et al. (2014) in Vignette 24; Buckley & Pollett (2010), Cotter et al. (2013) in Vignette 28; Ball & Neal (2002), Ball & Critcher (2026) in Vignette 29. (Either cite them in a brief sentence or prune unreferenced entries.)
- **Missing canonical references worth adding:** Gillespie (1977) in Vignettes 02 & 15; Davis (1984) in Vignette 11; Bernstein (1928) / Widder (1941) in Vignette 17; Kaplan & Meier (1958) in Vignette 24; Pflug (1996) / Heidergott & Vázquez-Abad (2008) for weak derivatives in Vignette 28; formal package/repo links for `CompetingClocks.jl` and `AlgebraicABMs.jl` in Vignette 07.

#### 3. Attribution Taxonomy: Literature vs. Engineering vs. Novel Extensions

| Category | Examples in `Sellke.jl` |
|---|---|
| **Established Mathematical Literature** | Sellke (1983) threshold construction; Ball (1986) / Ball & Clancy (1993) final-size theory; Ball–Mollison–Scalia-Tomba (1997) households; Anderson (2007, 2012) MNRM & split coupling; Veltz (2015) CHV; Lewis–Shedler (1979) thinning; Kenah & Miller (2011) EPNs; Karrer & Newman (2010) / Wilkinson & Sharkey (2014) DMP; Novozhilov (2008) / House (2014) / Izyumtseva et al. (2026) Laplace frailty closures; Pang & Pardoux (2022) / Forien et al. (2025) Volterra FLLN/FCLT & continuous waning; Glynn (1990) / Gupta & Khammash (2013, 2014) / Kong et al. (2024) stochastic & saltation derivatives; Neal & Roberts (2005) / Murray et al. (2010) / Yu & Meng (2011) / Neill et al. (2026) NCP-ESS & ASIS; Massart (1990) DKW; Bootsma & van Boven (2026) heap-based network Sellke. |
| **Sellke.jl Engineering & Ecosystem Integration** | `@sellke_network` superset of `Catalyst.@reaction_network` with moment-and-routing-matched Markovian surrogate lowering; unified `SellkeProblem`/`SciMLBase` dispatch across 8+ engines; `convertible_types` & exact Erlang/ODE/SDE/PDMP/ChainBinomial converters; 384-bit Philox4x64 zero-allocation semantic lanes (`SellkeNoise`) & `EnsembleThreads` bit-for-bit invariance; Fenwick `TransmissionTree` (`LANE_DONOR` invariance) + `Phylodynamics.jl` bridge; declarative AD-safe observation models + `stratify` / `@interventions` algebra. |
| **Genuinely Novel Methodological Extensions** | (1) Two-pass symbolic structural/parametric classifier (`L1.0`–`L1.7`) with proved compound-Poisson environmental shed-species Level-1 reduction; (2) zero-allocation per-lane `SplitSellkeNoise` enabling Pick-Freeze epistemic–aleatoric Sobol' GSA across distinct stochastic mechanisms (`:thresholds`, `:dwell`, `:branch`, `:het_sus`, `:het_inf`); (3) strictly nonnegative log-space Binomial DP (`rb_order_stat_logprob`) stacked with joint Cramér–Chernoff saddlepoint Esscher dwell tilting for non-Markovian rare-event final sizes; (4) exact multi-exit competing-risk & `@branch` mid-flight quantile-carry (`_carry_event_heap`) preserving marginal non-exponential sojourn laws across intervention windows; (5) exact `O(R N log N)` competing-channel `LowRankContact` solver paired with `GaussianSellkeNoise` lane-census-verified NCP/ASIS inference. |

---

### A.3 Pedagogical Ordering & Curriculum Critique

The 7-part, 29-vignette progression is a major structural improvement over a flat list, with a clean beginner-to-expert arc. However, five concrete prerequisite/grouping friction points remain:

1. **Part VII groups two discrete-time methodology vignettes (`27`–`28`) with an unrelated continuous-time applied case study (`29`).** Vignette 29 uses `@sellke_network`, `SellkeHybrid`, `@interventions` with `carry_autonomous = true`, and `SellkeNetwork(MultiLayer)` — zero discrete-time APIs!
2. **Part II internal ordering (`06`, `07`, `10`, `11`):** Vignettes 06 (§2.2) and 07 (§5 Model 3) call `SellkeHybrid(CalendarTimeInversion())`, `CHVInversion`, and `ContinuousFlow` *before* Vignette 10 introduces them, and duplicate the Damselfly example with two incompatible food ODEs. Vignette 11 also calls `compare_interventions` before Part V (Vignettes 19–21) introduces coupling.
3. **Part III → Part IV forward references (`13` → `17`):** Vignette 13 uses `BivariateTraitLaplace`, `mean_sus_inf_product`, `laplace_final_size`, and `branching_extinction_prob` four vignettes before Vignette 17 introduces the Laplace calculus.
4. **Part IV → Part VII forward reference (`15` → `27`):** Vignette 15 (§5) validates `SellkeChainBinomial` against `SellkeDiscrete(; hazard_mode = :probability)` twelve vignettes before Vignette 27 introduces `SellkeDiscrete`.
5. **Part V → Part VI forward references (`21`, `22` → `24`):** Vignette 21 depends on `sellke_residuals` and Vignette 22 depends on `loglikelihood_jump_path`, both formally introduced in Vignette 24; meanwhile Vignette 19 straddles coupling (Part V) and exact `beta_interval` / `rao_blackwell_posterior` Bayesian inference (Part VI).

#### Actionable Ordering Recommendations
- **Do now (zero file renumbering, high clarity gain):**
  1. **Split Part VII into Part VII: Discrete-Time Sellke (`27`–`28`) and Part VIII: Applied Case Studies (`29`)** in `vignettes/manifest.jl` (zero `.qmd` renames, cleaner thematic boundary, natural home for future applied case studies).
  2. **Deduplicate Damselfly across `06` and `07`:** Remove the redundant logistic Damselfly §2.2 from Vignette 06 (keeping `@flow` demonstrated cleanly via §2.1 Behavioral-Feedback SIR, or replacing §2.2 with a compact `(rate, ~ Dirac(m))` snippet), so Vignette 07 owns the canonical Nisbet–Gurney Type-5 Damselfly model (and can show `@flow` alongside `ContinuousFlow`).
  3. **Add one-line forward signposts** where light cross-references remain (`11`→`21`, `13`→`17`, `15`→`27`, `21`→`24`).
- **Optional (only if willing to renumber files before v0.1.0 tag):** Move `10` ahead of `07` (introducing `SellkeHybrid`/`ContinuousFlow`/`CHVInversion` before Nisbet–Gurney and Ecological PDMPs) and move `24` (Trees & Diagnostics) ahead of `21`–`22` (so `sellke_residuals` and `loglikelihood_jump_path` precede their use in counterfactual auditing and score gradients). Not strictly necessary if you prefer to freeze numbering now.

---

## 3. Part B — Codebase Findings (`src/`, `test/`, `Project.toml`)

All Round 8 + Opus 5.5 fixes requested in the review scope were audited directly in `src/` and verified sound, except for the remaining issues below:

### High Severity

#### H1. Silent `N/2` transmission-rate underestimate in `_extract_single_sir_params` and `continuum_sellke` when no absorbing `R` species exists (`I --> ∅`)
- **Locations:** `src/rare_events.jl:374–390`, `src/deterministic.jl:210–236`
- **Root cause:** Both functions build a probe state `u_probe` with `u_probe[s_idx] = 1.0`, `u_probe[i_idx] = 1.0`, and put `N - 2` into an absorbing species `abs_sp`. If a valid closed SIR model writes `γ, I --> ∅` instead of `γ, I --> R` (e.g. `β / N_tot, S + I --> 2I; γ, I --> ∅`), `abs_sp === nothing`, so `sum(u_probe) == 2.0`. Then `h_tot = β / N_tot`, and `β_unit = h_tot * sum(u_probe) = 2β / N_tot` (instead of `β`). Passing `β_unit` and `N = sum(prob.u0)` into `rare_event_final_size` or `laplace_renewal_trajectory` divides by `N` again, **silently shrinking the transmission rate by a factor of `N/2`** (50× error at $N = 100$)!
- **Concrete fix:**
  1. When `abs_sp === nothing`, set `u_probe[s_idx] = max(1.0, Float64(N - 1))` (so `sum(u_probe) == N`), and verify `h_tot` is unchanged when `S` changes (rejecting non-conserved `β / (S + I)` denominators when `I --> ∅` destroys mass conservation).
  2. Compute `β_unit = h_tot * Float64(N)` (and in the linearity probe for `I = 2`, set `u_probe2[s_idx] = max(1.0, Float64(N - 2))` when `abs_sp === nothing` and `N >= 3`).
  3. Add regression tests in `test/` for `I --> ∅` models with `rare_event_final_size(prob, k)` and `continuum_sellke(prob)`.

#### H2. `_det_draw_index` in `DeterministicSellkeNoise` is non-injective: all secondary-infectee, competing, and multi-stage draws collide with founder draws
- **Location:** `src/noise.jl:554–568`
- **Root cause:** Line 561 returns `lo` whenever `cls == 0 && sub == 0 && s == 0 && lo >= 1`, covering all of $\mathbb{Z}_{\ge 1}$. Lines 564–566 then map every other `(cls, lo, sub, s)` via Cantor pairing `_cantor_pair(p1, p2) + 1 ∈ ℤ_{≥ 1}`. By pigeonhole, **every** non-founder or multi-stage draw aliases a founder index on the exact same Halton prime base:
  - Secondary infectee 1 `(cls=1, lo=1, sub=0, step=1)` → `p1 = _cantor_pair(1,0) = 1`, `p2 = _cantor_pair(1,0) = 1`, `idx = _cantor_pair(1,1) + 1 = 5`, colliding identically with founder 5 `(cls=0, lo=5, sub=0, step=1)`!
  - Competing exit `(cls=0, lo=1, sub=1, step=1)` → `idx = 9`, colliding identically with founder 9 `(cls=0, lo=9, sub=0, step=1)`!
- **Concrete fix:** Store `n_founders::Int` on `DeterministicSellkeNoise` (populated in `solve(prob, DeterministicSellke(...))` just like `_infer_qmc_layout`) or avoid sharing the same prime base: map `(cls=0, sub=0, s=0)` to base `dim` with index `lo`, and map `(cls, sub, s) != (0, 0, 0)` onto a disjoint prime base (e.g., `dim + 15` with injective Cantor index `_cantor_pair(p1, p2) + 1`, or for `cls >= 1, sub == 0, s == 0` continue sequentially at `n_founders + (lo - 1) * n_classes + cls` on the same base so all primary dwells form a single unbroken, collision-free van der Corput prefix!).

---

### Medium Severity

#### M1. `GaussianSellkeNoise` tail clamping (`u <= 1 - 1e-15`, `D_k <= 34.54`) can break exact replay in `centered_da_mcmc` / `asis_sellke_mcmc`
- **Locations:** `src/inference_ncp.jl:155–158, 1077–1079, 1144–1158`
- **Root cause:** `_reconstruct_orderstat_thresholds!` converts `Dk` via `_std_norm_invcdf(-expm1(-Dk))`, which clamps `u` to `1 - 1e-15` (capping `Dk` at `34.54`), and `draw_exp(::GaussianSellkeNoise, ...)` goes through `draw_uniform` -> `-log1p(-_std_norm_cdf(z))` (capped at `36.04`). If a centered MH proposal produces `acc_B > 34.54` (e.g., on the right-censored susceptible tail), `D_tail` is clamped below `acc_B`, triggering a spurious extra infection on replay and crashing `centered_da_mcmc`/`asis_sellke_mcmc` at line 1346.
- **Concrete fix:** Add a specialized `draw_exp(noise::GaussianSellkeNoise, lane, entity_id, sub_id, step)` using `-Distributions.logccdf(Distributions.Normal(), z[idx])` (exact via `erfcx` for arbitrarily large $z$), and replace `_std_norm_invcdf(-expm1(-Dk))` in lines 1145 & 1157 with `Distributions.invlogccdf(Distributions.Normal(), -Dk)` (likewise in `_CensusNoiseWrapper` if `draw_exp` is overloaded).

#### M2. `laplace_sellke_ode` crashes with `InexactError` on singular `MultiHitThreshold` maps (`shape < 1`)
- **Location:** `src/laplace.jl:845`
- **Root cause:** `sub = max(1, ceil(Int, h_grid * (βf * (s0f * mean_sus_inf_product(m) + i0f * eb) + γf) / 0.1))` evaluates `ceil(Int, Inf)` when `m = MultiHitThreshold(Gamma(0.5, 1.0))` or `MultiHitThreshold(Weibull(0.5, 1.0))` (`pdf(dist, 0.0) == Inf`), throwing `InexactError`.
- **Concrete fix:** Guard `eab = let v = mean_sus_inf_product(m); isfinite(v) ? v : 1.0; end` and cap `sub` (e.g. `clamp(..., 1, 10_000)`).

#### M3. `score_function_gradient` falls back to `SellkeIndividual()` for `@flow` / `@interventions` / `@infectivity` models without an explicit scope guard
- **Location:** `src/gradients.jl:277–281, 396–408`
- **Root cause:** When a problem has `@flow`, `@interventions`, `@infectivity`, or `@susceptibility`, both `is_markov` and `is_markov_inhom` are `false`, so `use_alg` defaults to `SellkeIndividual()` — which does not execute `@flow` or `@interventions` (or errors/silently drops them).
- **Concrete fix:** Explicitly reject unsupported features (`_has_problem_flow`, `_has_problem_interventions`, `_has_infectivity_kernels`, `_has_susceptibility_kernels`) with clear `ArgumentError` messages in `score_function_gradient` (and route supported time-dependent non-Markovian models to `SellkeHybrid()`).

#### M4. `_validate_gaussian_lane_census!` lacks static guards for `StatePulse` (`LANE_PULSE`) and `carry_autonomous = true` (`LANE_CARRY`), and `_gaussian_coord` lacks upper bound on `sub` in `LANE_DWELL`
- **Locations:** `src/inference_ncp.jl:214–220, 326–371`
- **Root cause:**
  1. If `prob.interventions` contains `transfer_pop` (`LANE_PULSE`) or `carry_autonomous = true` (`LANE_CARRY`), and the `z = 0` dry run finishes or empties the source pool before the intervention fires, the dry-run census passes silently and subsequent MCMC proposals freeze those lanes on `fallback`.
  2. In `_gaussian_coord` (`LANE_DWELL`, line 218), an unexpected `sub` with `noise.n_sub_comp < sub < 1000` falls into `else; sub` and can collide with external exit slots `noise.n_sub_comp + (sub - 1000)` when `n_sub_ext > 0`.
- **Concrete fix:** Add static checks in `_validate_gaussian_lane_census!` rejecting `StatePulse` / `carry_autonomous` interventions (unless `allow_frozen_fallback = true`); in line 218, require `1 <= sub <= noise.n_sub_comp ? sub : -1`.

#### M5. `Project.toml` registry readiness gaps (`[weakdeps]` missing `[compat]`, unregistered weakdeps, overly tight patch floors)
- **Location:** `Project.toml:21–51`
- **Root cause:**
  1. None of the 7 `[weakdeps]` (`Graphs`, `JumpProcesses`, `OrdinaryDiffEqCore`, `Phylodynamics`, `PiecewiseDeterministicMarkovProcesses`, `QuadGK`, `ReproductiveNumbers`) have `[compat]` entries, which Julia General registry AutoMerge requires.
  2. `Phylodynamics` (`7a4e8c92-3b1f-4d8a-9c56-1e8f0a2b3c4d`) and `ReproductiveNumbers` (`b9a1f4c2-6d3e-4f8a-9c0b-2e7d5a1f3c68`) appear to be unregistered local packages; General registry registration will fail until they are registered or removed from `[weakdeps]`.
  3. Patch-pinned compat floors (`Distributions = "0.25.136"`, `ModelingToolkitBase = "1.84.0"`, `SciMLBase = "3.59.0"`, `Symbolics = "7.52.0"`) are unnecessarily tight.
- **Concrete fix:** Add `[compat]` entries for all registered `[weakdeps]`; ensure any package in `[weakdeps]` is registered in General before registering `Sellke.jl`; relax patch-level compat bounds where minor-version compatibility holds.

---

### Low Severity

#### L1. `UInt64(seed)` crashes with `InexactError` on negative integer seeds
- **Locations:** `src/inference_ncp.jl:1213`, `src/gradients.jl:546,556,621,1001`, `src/discrete_methods.jl:263,354,729`, `src/volterra_limits.jl:688`, `src/sensitivity.jl:180,181,709,882`
- **Fix:** Replace `UInt64(seed)` with `seed % UInt64` uniformly (matching `SellkeNoise`, `ncp_elliptical_slice`, `ncp_smc`, and `discrete_episode_mcmc`).

#### L2. `discrete_episode_mcmc` missing argument guards, hardcoded `hazard_mode`, and overloaded `mean_ess_evals`
- **Location:** `src/discrete_methods.jl:528–541, 656`
- **Fix:** Validate `(ns >= 4 && nb >= 0 && np >= 1)` as in `ncp_elliptical_slice`; accept `hazard_mode::Symbol = :exp_survival` and `within_step::Symbol = :ordered` kwargs for `SellkeDiscrete`; document (or add a dedicated field for) the pCN acceptance rate currently stored in `NCPInferenceResult.mean_ess_evals`.

#### L3. `observation_loglikelihood(::PrevalenceSurvey, sol, y_obs; ...)` silently ignores mismatched `species` keyword
- **Location:** `src/observations.jl:561–566` (unlike `observe` at lines 436–440, which throws `ArgumentError` if `species != obs.species`)
- **Fix:** Mirror the `species` validation check from `observe` into `observation_loglikelihood`.

#### L4. `auxiliary_path_gradient` does not verify non-negative state feasibility when `rates[j] == 0 && dra[j] > 0`
- **Location:** `src/gradients.jl:645, 709`
- **Fix:** Check `all(k -> u[k] + net_stoich[j][k] >= 0, 1:n_sp)` before including `dra[j]` in `w_seg` (mirroring `src/oracles.jl:240–248`).

#### L5. Stale vignette counts in `README.md` and `docs/src/index.md`
- **Locations:** `README.md:26` (`vignettes/01_...` through `vignettes/14_...`), `docs/src/index.md:26` (`"14-part progressive tutorial series"`).
- **Fix:** Update both to reflect the 29-vignette curriculum and newly added capabilities (`SellkeWaning`, `LowRankContact`, `Volterra FLLN/FCLT`, `ncp_elliptical_slice`/`ncp_smc`/`asis_sellke_mcmc`, `ExactCTMCOracle`, `rare_event_final_size`, `sellke_sobol`, `discrete_weak_derivative_gradient`).

---

## 4. Part C — Prioritized Action Plan

### P0 — Fix Immediately (Silent Wrong Answers & High-Impact Vignette/Citation Bugs)
1. **Fix `src/rare_events.jl:374–390` & `src/deterministic.jl:210–236` (H1):** Handle `abs_sp === nothing` (`I --> ∅`) by setting `u_probe[s_idx] = max(1.0, Float64(N - 1))` and checking non-conserved `S + I` denominators; add unit tests.
2. **Fix `src/noise.jl:554–568` (H2):** Make `_det_draw_index` / `DeterministicSellkeNoise` strictly injective across `(cls, lo, sub, step)` with regression tests verifying founder vs. secondary vs. competing draws never collide.
3. **Fix `vignettes/08_waning_demography_and_shedding.qmd:80–81`:** Replace positional `[38, 2, 0, 0]` with `u0_vec = resolve_u0(rep_shed.structural.adapted, u0_shed)` and symbolic `s_idx` (and add an `@assert` checking `z_l1` vs. `z_rtc` agreement).
4. **Fix `vignettes/28_discrete_oracles_gradients_and_fluctuations.qmd:74`:** Update prose item 2 to match the `(0.45, 0.15)` vs. `(0.15, 0.35)` code in lines 92–116.
5. **Fix the 4 verified bibliographic errors:** `Neill, J.` & `Roberts, G. O.` (Vignettes 25, 26, 28); Forien et al. (2025) title *"waning immunity"* (Vignettes 09, 18); Mohammed et al. (2025) title (Vignette 17); Kouye et al. (2024) published journal citation (Vignette 21).

### P1 — Fix Before Tagging `v0.1.0` (Numerical Edge Cases, Guards & Packaging)
6. **Fix `GaussianSellkeNoise` tail bijection (M1):** Overload `draw_exp(::GaussianSellkeNoise, ...)` via `-logccdf(Normal(), z)` and use `invlogccdf(Normal(), -Dk)` in `_reconstruct_orderstat_thresholds!`.
7. **Fix `laplace_sellke_ode` `InexactError` guard (M2)** and **`score_function_gradient` scope guard (M3)** and **`_validate_gaussian_lane_census!` `StatePulse`/`carry_autonomous` static checks + `LANE_DWELL` `sub` bound (M4)**.
8. **Prepare `Project.toml` for General Registry (M5):** Add `[compat]` for all registered `[weakdeps]`, resolve unregistered weakdeps (`Phylodynamics`, `ReproductiveNumbers`), and review tight patch floors.
9. **Update `vignettes/manifest.jl` (zero renumbering):** Split Part VII into **Part VII: Discrete-Time Sellke (`27`–`28`)** and **Part VIII: Applied Case Studies (`29`)**, deduplicate the Damselfly model between Vignettes 06 and 07, and update stale vignette counts in `README.md` and `docs/src/index.md` (L5).

### P2 — Polish & Hardening
10. **Standardize `seed % UInt64` (L1)**, harden `discrete_episode_mcmc` (L2), align `observation_loglikelihood(::PrevalenceSurvey)` `species` check (L3), and add feasibility guard in `auxiliary_path_gradient` (L4).
11. **Clean up minor vignette nits:** Replace remaining fragile positional state indexing (`01`, `03`, `10`, `15`, `20`, `21`, `22`) with symbolic lookups where practical; fix Vignette 11 L25 `"seasonal"` wording, Vignette 05 L40/L99 wording, Vignette 09 L102 unnormalized-kernel caveat, Vignette 17 L54/L81 mixing-weight note, and Vignette 14 L39 `3^5` comment; reconcile uncited references and standardize YAML `engine: julia` frontmatter.
12. **Strengthen `vignettes/verify_vignettes.jl`:** Add lightweight numerical sanity `@assert`s in key vignettes (like `08`, `11`, `14`, `28`) so future regressions fail loudly during verification.
