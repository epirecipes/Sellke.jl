# Sellke.jl Round 9 review (HEAD `968bfc1`)

**How this was done:** I read the code and vignettes only. Running Julia, rendering the vignettes, and web search were all blocked in this session, so nothing was executed. Every number below is my own hand calculation, and items marked *verify* need a render to confirm. I did not open the other Round 9 review files in `lab/reviews/`, so this review is independent of them.

## 1. Executive summary

**Verdict:** Most of the Round 8 and Opus 5.5 fixes landed: 18 of the 20 items I checked are in the code, one is only partly done and one was not done (table in Part B). I found no critical bugs. One new high-severity coupling flaw affects the counterfactual API and makes a claim in Vignette 21 false. The vignettes still have two other must-fix problems: stale prose in V28 and a silent positional-indexing error in V08. The package is not ready to register because the weak dependencies have packaging problems.

| Severity | Count | Items |
|---|---|---|
| Critical | 0 | — |
| High | 3 | B-H1 pulse counterfactuals lose their coupling (shows up in V20 and V21); V28 stale prose; V08 positional `u0` |
| Medium | 12 | 5 in code (B-M1 to B-M5) and 7 in vignettes/docs (V06, V05, V11, V12, V22, V13, legacy docs pages) |
| Low | about 20 | wording, docstrings, labels, conventions |

**Biggest remaining gaps:**
1. In `compare_interventions`, adding a pulse intervention moves the threshold draws to a different noise lane in one arm only, so the two arms stop sharing thresholds.
2. `verify_vignettes.jl` only catches cells that throw errors. It can't catch prose that contradicts the code, positional-indexing mistakes, or coupling claims that have stopped being true.
3. The weak dependencies have no `[compat]` entries, and two of them have UUIDs that don't resolve to anything.

## 2. Part A — Vignettes

### A.1 Content and accuracy

| # | Verdict | Key findings | Status of recent fix |
|---|---|---|---|
| 01 | OK | The `@assert` at l.69 only holds if the epidemic is over by t=100. Positional `st[1..3]` at l.81 | — |
| 02 | OK | — | — |
| 03 | Minor | §4 uses `~ Dirac`/`~ Gamma` before V04 introduces them. The TV distance estimated from M=6000 draws is biased upward by about 0.01; say so | — |
| 04 | OK | Surrogate rates and the ordering of extinction probabilities check out | — |
| 05 | Minor | l.49 says "dramatically smaller" epidemics, but my calculation gives about 149 / 144 / 140 (a few percent). l.99 says "endemic" for an SIR model | — |
| 06 | **Must-fix (Medium)** | The transmission rate `β(1−c)/N` with `c′ = αI/N − δc` (l.72–73) can go negative. The deterministic path peaks at c ≈ 0.97, so stochastic paths can cross 1, and `hybrid.jl:1278` then throws `DomainError`. The rendered seed (101) apparently survives, but other seeds can crash. §5 is labelled "Profile log-likelihood" but is a conditional slice. The damselfly example duplicates V07's with a different food model | — |
| 07 | Minor | The comment at l.119 says the profile is over β and k, but the loop only varies β. l.106 claims ForwardDiff but the demo uses central finite differences. l.170 exposes the internal `_DrivenClassPool`. Missing citation: Gurney, Blythe & Nisbet (1980) | — |
| 08 | **Must-fix (High)** | l.80–81 pass the positional vector `[38,2,0,0]`. Catalyst orders species by first appearance, giving `[S,W,I,R]`, so the run starts with 2 environmental particles and **0 infectives**. The intended `u0_shed` (l.71) is never used. *Verify* with `species(rn_shed)` | — |
| 09 | Minor | `sol.I[160:end]` at l.76 is a positional slice and doesn't check that equilibrium has been reached | `infectivity=` is now used (`waning.jl:320–360`) — fixed |
| 10 | Minor | The "exact" inversion backends are exact only up to the ODE solver's tolerance. "Final infected" at t=25 may be reported before the epidemic is over | — |
| 11 | Minor | Outputs labelled "Exact analytical" / "Exact sensitivity" (~l.104–109) are actually midpoint-integrated. The caveat at l.176 blames reduced correlation on order-statistic interleaving across the two classes, but that doesn't happen in the code: each class has its own `LANE_Q_ORD` stream and the heatwave raises every hazard, so the coupling is monotone. Assert `cf.vrf > 1` instead | Surviving vs. collapsed split — fixed |
| 12 | Minor | l.9 still credits the indexed `MutableBinaryMinHeap` algorithm to Bootsma & van Boven (2026). Two references are never cited in the text | — |
| 13 | Minor | The "Comparison with Time-Free Geometric Hyperplane Clocks" section never actually compares anything. User code uses the internal `LANE_HET_SUS` | — |
| 14 | OK | l.140 labels a Monte Carlo estimate "(exact!)"; it is unbiased, not exact | Clamping vs. deletion — fixed and sound |
| 15 | OK | — | — |
| 16 | Minor | The stratification claims depend on the deterministic noise indexing being injective, which it isn't (B-M3). Missing prior art: Beentjes & Baker (2019) | `:mean` dwell — fixed; Student-t CI — fixed |
| 17 | Minor (Medium) | The "network PGF" rows (l.38–39) compute an annealed degree-as-frailty model, not a configuration-model epidemic (B-M4). l.15 and l.60 overstate this as "unification" | HIT values correct |
| 18 | Minor | l.13 says the limit "reduces to the Chemical Langevin SDE"; it reduces to the linear-noise Gaussian limit. "Sharper wave" is claimed but not shown | Covariance — fixed |
| 19 | Minor | Title still promises "Bayesian Inference" | — |
| 20 | Minor | In §2, the `:order_stat` row's low VRF comes from the two arms using different noise lanes (B-H1), not from order-statistic coupling itself | `:individual` now forced per-agent — fixed |
| 21 | **Must-fix (High, via B-H1)** | The l.119 claim is false on this code path: the baseline draws thresholds from `LANE_Q_ORD` and the pulse arm from `LANE_Q_IND` | History-conditioned framing — fixed (function name unchanged) |
| 22 | Minor | l.20 says "10 tapes" but the code uses `n_tapes = 12` (l.34). "Strictly unbiased" overstates the score estimator: the non-Markov branch uses finite differences of the log-likelihood and the time-dependent branch uses Gauss–Legendre quadrature | Coupled-FD bias wording — fixed |
| 23 | OK | "~6×" — my estimate is about 7–8×; "roughly an order of magnitude" is safer | Tail log-prob −47.47 — correct |
| 24 | OK | — | — |
| 25 | Minor | Neill et al. author list and arXiv IDs not verified. The result docstring still calls the log evidence "unbiased" | Multi-seed log Bayes factor — fixed |
| 26 | Minor | l.11 "mixes effortlessly" is an overclaim | `saveat` rejection and replay check — fixed |
| 27 | Minor | §2 claims pathwise coupling of discretization error but only compares means. The comment at l.122 says "Ring + shortcuts" but the network is a pure ring | `infector` indexing is valid (`tree.jl:185–196`) |
| 28 | **Must-fix (High)** | Prose at l.74 is stale (details below). McVinish & Pollett title/venue look mixed up | Code fixed; prose not |
| 29 | OK | l.111 says "re-simulated from t_trig"; the code re-runs from 0 on the same noise, which is equivalent | `carry_autonomous` and nested cells/wings — fixed; zero-rate `τ_screen` channels are protected from pruning (`hybrid.jl:3584–3606`) |

**V28 l.74 corrected numbers.** The code uses A = (0.45, 0.15) and B = (0.15, 0.35), but the prose still describes (0.5, 0) vs (0, 0.5), claims Var = 0, and says the stepwise sets are "independent". The exact variances of Y_A − Y_B are:
- persistent thresholds: 0.085 × 0.915 = **0.0778**
- stepwise shared draws: **0.2978**
- independent draws: **0.4962**

So persistent coupling is about 3.8× better than stepwise, and stepwise is still far from independent.

### A.2 Prior art and citations

- **Corrections needed:**
  - V12:9 — the heap algorithm is credited to Bootsma & van Boven.
  - V28 — McVinish & Pollett: as far as I recall, JAP 49(2) 2012 is the "Hanski incidence function" paper, and "…stochastic patch occupancy model" is J. Math. Biol. 67 (2013). Please verify.
  - V17 — citing Ball (2026) for correlated traits is questionable.
  - Unused references: V22 (Pflug, Asmussen–Glynn, Arya, Quera-Bofarull, Gao), V12, V16 (Ball 1986), V20/V21 (Cook 2008).
- **Could not verify** (no web access): Forien–Pang–Pardoux–Zotsa-Ngoufack, AAP 35(3) 2025; Neill et al. (Stat. Comput. DOI, arXiv 2504.11836 / 2602.10924); Forien & Pardoux arXiv:2606.11845; and every 2026 reference. A Crossref/arXiv check in CI would catch these.
- **Missing standard references:**
  - V16: Beentjes & Baker 2019 (QMC for stochastic simulation) — the most relevant omission.
  - V17: Britton, Ball & Trapman 2020; Gomes et al. 2022; Vaupel–Manton–Stallard 1979; Hougaard 1986.
  - V21: Navarro Jimenez, Le Maître & Knio 2016 (per-reaction-noise sensitivity analysis).
  - V22: IPA (Ho & Cao; Glasserman) and SPA (Fu & Hu); the Mohamed et al. 2020 survey.
  - V25: Del Moral, Doucet & Jasra 2006.
  - V07: Gurney, Blythe & Nisbet 1980.
  - V12: Ball, Mollison & Scalia-Tomba 1997; Watts & Strogatz 1998.
  - V15: Gillespie 2000; the linear chain trick.
  - V28: Dvoretzky–Kiefer–Wolfowitz 1956 / Massart 1990.
- **What is new and what isn't:**
  - Established literature: the Sellke construction and order statistics, Ball's final-size results, MNRM and split coupling, the auxiliary-path and score estimators, cavity/message passing, Laplace/frailty herd-immunity thresholds, Volterra limits, elliptical slice sampling/SMC/ASIS/Rippler, QMC for stochastic simulation.
  - Sellke.jl engineering: semantic Philox lanes, the Catalyst classifier, the lane-checked Gaussian noise maps, per-lane noise mixing.
  - Plausibly new (state the assumptions and validate): the exact shed-species Level-1 reduction, Rao–Blackwellised order-statistic tail plus Esscher tilting, randomized cavity score gradients, and inverse-Sellke threshold reconstruction for centered/ASIS sampling.

### A.3 Curriculum

- **Do now (manifest or content only, no renumbering):**
  - Move V29 into a new "Part VIII: Capstone". It runs in continuous time and draws on Parts I–VI; Part VII then becomes purely discrete-time.
  - Retitle V19.
  - Keep one damselfly model (V07) and have V06 point to it.
  - Add a `prereqs` field to the manifest and render a prerequisites callout in each vignette.
  - Retire the legacy docs pages titled "Vignette 1/2/3" and the "14-part" text (`docs/src/index.md:7–9, 26`).
- **Defer to one batched renumbering:** swap 03↔04 (or move V03 §4 into V04); introduce path likelihoods (currently V24) before V22; V07 uses mid-flight carry before V10 introduces it.

## 3. Part B — Codebase

**Round 8 fixes verified in the code:**

| Fix | Location | Status |
|---|---|---|
| QMC noise injective across classes | `noise.jl:754–823` | Fixed |
| Deterministic noise injective across classes | `noise.jl:549–568` | Only partly fixed (B-M3) |
| Distinct prime bases per lane; `:mean` dwell mode honoured | `noise.jl:582–709` | Fixed |
| Split-noise replicate offset | `noise.jl:412–422` | Fixed |
| Gaussian noise: `LANE_BRANCH` sub-ids disjoint; `class_stride` bounds | `inference_ncp.jl:128–245` | Fixed |
| Lane check: dry run plus static guards | `inference_ncp.jl:318–372` | Fixed (gap: B-M2) |
| `saveat` rejection and replay check | `inference_ncp.jl:1183–1188, 1345` | Fixed |
| Geyer ESS | `inference_ncp.jl:434–462` | Fixed |
| Laplace guards, smallest root, tail guard | `laplace.jl:636–639, 683–704, 777–780, 1044–1104` | Fixed |
| `_is_pure_markov` checks time dependence | `oracles.jl:115` | Fixed |
| Gauss–Legendre quadrature in score estimator | `gradients.jl:298–335` | Fixed |
| Student-t CI in `qmc_ensemble` | `deterministic.jl:356` | Fixed |
| Waning model uses the infectivity kernel | `waning.jl:320–360` | Fixed |
| `:individual` coupling forced per-agent | `sensitivity.jl:870–879` | Fixed |
| `[compat]` for weak deps; real UUIDs | `Project.toml:21–28` | **Not fixed** |

### High

- **B-H1 — Pulse interventions break the coupling between arms.**
  - Where: `sensitivity.jl:400–406` only makes the two arms use the same algorithm type; the `force_per_agent` setting is not shared. `hybrid.jl:3692–3710` switches a susceptible class to per-agent thresholds only in the arm that has the `transfer_pop` pulse. `individual.jl:650–658` (rank-based thresholds, `LANE_Q_ORD`) and `individual.jl:659–676` (per-agent thresholds, `LANE_Q_IND`) draw from different lanes and label infected agents differently.
  - Effect: in V21 (`cf_vax`, l.108–119), in `retrospective_counterfactual` (`sensitivity.jl:633`), and in the `:order_stat` row of `compare_couplings` (`sensitivity.jl:861–868`), the two arms no longer share thresholds or dwell times. The paired estimate stays unbiased, but VRF falls toward 1, so the confidence intervals are much wider than the vignettes claim.
  - Fix: whenever alignment switches either arm to `SellkeHybrid`, use `SellkeHybrid(inv; force_per_agent = true)` on **both** arms. Add a regression test asserting `cf_vax.vrf > 3`.

### Medium

- **B-M1 — `score_function_gradient` fails with an infinite time horizon.** With `tspan[2] = Inf`, `gradients.jl:312` computes `0 * Inf = NaN` once the epidemic is absorbed, and `:314` throws `InexactError` (`ceil(Int, Inf)`). Fix: skip the terminal integral when all propensities are zero, or require a finite horizon.
- **B-M2 — The lane check misses lanes that are only used on some paths.** The static guards (`inference_ncp.jl:326–356`) don't reject `@interventions`. `LANE_CARRY` and `LANE_PULSE` (`hybrid.jl:3043–3468`, `individual.jl:752`) are only drawn when an intervention fires, which the single z = 0 dry run can miss. Those draws then come from a fixed fallback stream, so the sampler silently targets a conditional posterior. Fix: reject interventions with pulses or carry statically, or map those lanes.
- **B-M3 — Deterministic noise index collides between its two branches** (`noise.jl:554–568`). For example, (entity 9, sub 0, step 1) and (entity 1, sub 1, step 1) both map to index 9, and founder 5 shares an index with the first secondary case of class 1. This contradicts the "strictly injective" comment. Fix: send the two branches to disjoint ranges (e.g. 2k−1 and 2k).
- **B-M4 — `DegreePGF` is not a configuration-model epidemic** (`laplace.jl:119–127` with `663–790`). It treats degree as a susceptibility frailty with infectivity fixed at 1. A true configuration-model final size needs the excess-degree equation (Newman 2002 / Miller 2011). Fix: either rename and re-document it, or implement the network equation; relabel V17 accordingly.
- **B-M5 — Packaging.** None of the 7 weak dependencies has a `[compat]` entry (`Project.toml:21–28` vs `39–51`). The Phylodynamics and ReproductiveNumbers UUIDs look hand-written and don't appear as package entries in `Manifest.toml`. This will block General registration, and the extensions will never load against the real packages.

### Low

- The `NCPInferenceResult` docstring calls the log evidence "unbiased" (`inference_ncp.jl:405`).
- The replay check compares only the event count and end state (`:1345`).
- `discrete_episode_mcmc` stores the z acceptance rate in the `mean_ess_evals` field (`discrete_methods.jl:655`).
- The gradient standard error treats leave-one-out terms as independent (`gradients.jl:222–233`).
- `next_replicate` on split noise uses a different replicate offset than splitting the two parent tapes separately would (`noise.jl:412–422`).
- `LANE_Q_IND` is keyed three different ways across engines (`(i,0,1)` vs `(1,0,i)` vs `(c,g,ag)`), so paths can't be coupled across engines on the same tape. There is also a latent single-class alias (`noise.jl:767–777`).
- The Laplace fixed-point iteration doesn't warn when it fails to converge (`laplace.jl:688–703`).
- `PrevalenceSurvey` silently accepts `mode = :incidence` (`observations.jl:441`).
- Docstrings use the "Chemical Langevin" wording (`volterra_limits.jl:542`).
- Internal ADR/Milestone tags appear in user-facing docstrings.
- `vignettes/Project.toml` uses `[sources]`, which needs Julia 1.11+, while the package claims Julia 1.10 support.
- The final step of `ncp_smc` can be degenerate without a warning.

## 4. Part C — Action plan

**P0 (before the next tag or docs publish)**
1. Fix B-H1, add the VRF regression test, and re-render V20 and V21.
2. Rewrite V28 l.74 using the exact variances above.
3. In V08 l.80–81, pass `u0_shed` instead of the positional vector and assert that the two methods agree.
4. In V06, bound the caution variable, e.g. `c′ = α(I/N)(1−c) − δc`, so the hazard can't go negative.
5. Add `[compat]` entries for the weak dependencies and confirm (or drop) the two unregistered extensions.

**P1**
1. Fix B-M1 (infinite horizon), B-M2 (lane check), B-M3 (deterministic index) and B-M4 (`DegreePGF`).
2. Fix the vignette prose: V05:49/99, V11 labels and caveat, V12:9, V22:20 and its unbiasedness wording, V13 comparison section, V14:140, V07:119, V27 §2 and l.122, V26:11, V18:13.
3. Clean up the legacy docs pages.
4. Extend `verify_vignettes.jl` with:
   - assertions on key claims (VRF thresholds, exact constants);
   - a lint for positional `u0` vectors;
   - a check that numbers quoted in the prose match the code.

**P2**
1. Fill the citation gaps and add an automated DOI/arXiv check.
2. Make the curriculum changes: Part VIII capstone, `prereqs` field, retitle V19, merge the damselfly examples, then do one batched renumbering with link checking.
3. Clear the low-severity code items.
