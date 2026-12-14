# Sellke.jl technical review

**Scope:** I reviewed branch `main` at `f29eb34` together with the uncommitted round-8 working tree. All line numbers refer to that working tree and will shift after you commit.

- **Read in depth:** `noise`, `inference_ncp`, `sensitivity`, `waning`, `lowrank_epn`, `laplace`, `deterministic`, `volterra_limits`, `rare_events`, `oracles`, `gradients` and `discrete_methods`.
- **Spot-checked:** `convert.jl`, `interventions.jl`, `observations.jl`, `contact.jl`, the `solvers/*` sections those files call into, `Project.toml` and `test/`.
- **Vignettes:** all 29, plus `index.qmd`, `manifest.jl` and `docs/src/vignettes.md`.

**Method:** read-only. I couldn't run a shell, so nothing was executed or rendered. Every numeric claim below was checked by hand against the code and the maths, not against rendered output. No files were modified.

## Executive Summary

- **The core is sound.** I checked these and found them correct:
  - Philox key/counter layout and lane isolation, and the Rényi order-statistic engine.
  - The CTMC/DTMC oracles: union support, symbolic dQ, Van Loan block matrix exponential, and the μ̇ recursion.
  - All gradient maths: score function with leave-one-out baseline, Anderson split coupling, the Gupta–Khammash auxiliary path, the saltation matrix, the cavity identity and Karrer–Newman message passing.
  - The discrete-time methods: weak-derivative and boundary gradients, the DKW band and the discrete LNA covariance.
  - Laplace calculus for completely monotone maps, the rare-event order-statistic DP, Volterra FCLT thinning, EPN and low-rank channels, and chain-binomial/Erlang lowering.
- **Findings:** no Critical, 6 High, 10 Medium and 12 Low. Every High finding is a silently wrong answer that appears just outside the tested case. The pattern is "single-class / Markov / constant-rate / completely monotone works; the general case quietly doesn't."
- **Most consequential (H2):** the Gaussian (non-centred) noise map only covers the threshold, dwell and branch lanes. All other randomness stays fixed at a single draw: heterogeneity, re-entry, non-fresh initial ages, channels, thresholds and so on. So `ncp_elliptical_slice`, `ncp_smc`, `asis_sellke_mcmc` and `discrete_episode_mcmc` return posteriors and evidence conditional on that fixed draw, not marginal over it. The maturity table nonetheless advertises "general non-Markovian" support.
- **Vignettes are mathematically careful overall.** There are nine must-fix content items:
  - Vignette 29's headline policy conclusion is an artefact: its testing interventions never screen people who are already infectious.
  - Vignette 23 has a wrong tail-probability comment and a false "orders of magnitude" claim.
  - Coupled finite differences are labelled unbiased, and the SMC evidence is called an "unbiased log evidence".
  - Vignette 14's node-deletion demo compares the wrong things.
- **Citations need a pass:**
  - 2 probable title errors and an inconsistent attribution of the Rippler algorithm.
  - About 25 missing canonical references across 11 vignettes.
  - 4 references cited but never used.
  - 14 references from 2026 that I can't verify.
- **Curriculum:** the 7-part arc is good. I recommend five structural moves: vignette 03 is too early, 07 relies on material from 10, 27 is too late, 19's title promises inference it doesn't contain, and 29 sits in the wrong part.

**Severity scale:**
- **Critical:** wrong results on the default path of a production API.
- **High:** silently wrong results for an advertised use case.
- **Medium:** wrong in edge cases, wrong uncertainty or diagnostics, or wrong secondary outputs.
- **Low:** docs, naming or API hygiene.

---

## Part A — Codebase Findings

### Critical
None found. The earlier fixes I re-checked still hold: the discrete boundary gradient and the discrete competing-exit fix.

### High

**H1 — QMC noise gives every agent in class ≥ 2 the same threshold**
- **Where:** `src/noise.jl:725-730` (`_qmc_coord`). The engines key per-agent thresholds as (entity = class, sub = g−1, step = agent) at `src/solvers/individual.jl:671` and `src/solvers/final_size.jl:337,720`.
- **Root cause:** the line `k = (s > 1 && lo <= 1) ? s : lo` collapses that key. Every class-2 agent reads Halton dimension 2, so they all get the same threshold.
- **Impact:** `qmc_ensemble` is biased, not just less efficient, for multi-class models, heterogeneous susceptibility and `force_per_agent`. Both tests use single-class SIR (`test/test_review_v8_regressions.jl:95`, `test/test_theory_advances.jl:128`), and so does vignette 16.
- **Fix:**
  - Build one injective map from (lane, entity, sub, step) to a QMC dimension, with per-class offsets taken from `class_n_sus`. Share it with `DeterministicSellkeNoise` (see M7).
  - Fall back to Philox for any coordinate the map doesn't cover.
  - Add a two-class test checking that agents within a class get distinct thresholds and that the mean matches the CTMC oracle.

**H2 — The Gaussian noise map is incomplete and not injective, which biases NCP, SMC, ASIS and episode MCMC**
- **Where:** `src/inference_ncp.jl:153-253`, and `src/discrete_methods.jl:508-648`.
- **Root causes:**
  1. **Frozen lanes** (`_gaussian_coord`, lines 176–253). HET_SUS, HET_INF, THRESH, REENTRY, CHANNEL, non-fresh INIT, DONOR, PERM and CARRY all fall back to a fixed `SellkeNoise(seed, 1)`, as does any coordinate beyond `class_stride`. The sampler never moves them. It therefore targets p(θ, z | y, frozen draw), and the SMC evidence Ẑ is conditional on that draw.
  2. **BRANCH ignores `sub_id`** (lines 225–234). The driven-outcome draw (eid, 1, 1) and the autonomous first hop (eid, 0, 1) land on the same Gaussian coordinate. The draw sites are `order_stat.jl:275`, `individual.jl:1320`, `hybrid.jl:2723`, `discrete.jl:955,1079` and `distributions.jl:910,924,928`.
  3. **Slot overflow** (`_gaussian_agent_slot`, lines 153–174). Nothing checks that `lo ≤ class_stride`. Three sources overflow into the next class's slots: births and re-entry, the packed order-statistic ids `pack(g_star, rank_g)` at `order_stat.jl:262`, and legacy founder ids.
  4. **`discrete_episode_mcmc` inherits problem 1.** It wraps `GaussianSellkeNoise(z, dims; fallback = SellkeNoise(seed, 1))`, but `SellkeDiscrete` draws from DONOR, HET_INF, HET_SUS, REENTRY, CHANNEL and INIT.
- **Also:** the docstring at lines 20–26 is stale, and the `extra` dimensions allocated at line 123 are never read.
- **Docs conflict:** `vignettes/index.qmd:97`, `vignettes/manifest.jl:255` and `docs/src/vignettes.md:98` say `ncp_elliptical_slice` and `ncp_smc` "support general non-Markovian models". Vignette 25's model only uses mapped lanes, so it isn't affected.
- **Fix:**
  - Add a "lane census": a dry-run solve through a recording wrapper that lists every (lane, entity, sub, step) the model consumes.
  - Size the Gaussian blocks from the census so the map is injective, or throw an error naming the unmapped lanes.
  - Include `sub_id` in the BRANCH mapping and bounds-check the slots.
  - Add regression tests: a heterogeneity + SIRS model must either throw or match a long centred-chain reference, and the census coordinates must be pairwise distinct.

**H3 — Centred DA-MCMC and ASIS reconstruction assume `sol.t` holds every event**
- **Where:** `src/inference_ncp.jl:934-1018`, `1103-1110` and `1184`.
- **Root cause:** the inverse-Sellke reconstruction reads event times from `sol.t`/`sol.u`. A user-supplied `saveat` is passed through to the internal solves, so the grid gets coarsened. Nothing checks that the reconstructed noise actually reproduces the path.
- **Impact:** silently wrong thresholds, hence a wrong path likelihood and a biased posterior.
- **Fix:** strip or reject `saveat` and `save_everystep=false` in the internal solves. After reconstruction, re-solve with the reconstructed noise and assert the same event sequence. That check is cheap and turns silent bias into an error.

**H4 — `laplace_final_size` returns 0 for decreasing-hazard multi-hit maps**
- **Where:** `src/laplace.jl:254` and `744-765`. `herd_immunity_threshold` at `626-649` returns NaN for the same maps.
- **Root cause:** the guard catches `eab ≤ 0` but not `eab = Inf`. With Gamma shape < 1 or Weibull shape < 1 the density at 0 is infinite. That makes eab infinite and the scale β zero, and a final size of 0 is returned as if valid.
- **Why it matters:** `MultiHitThreshold(Gamma(0.7,1))` is explicitly classified as completely monotone (`test/test_theory_advances.jl:194`), so it is an advertised valid input. No test calls `laplace_final_size` on it.
- **Fix:** throw unless `eab` is finite and positive. Better, normalise these maps by solving z = 1 − ψ(R₀z) directly, without the derivative-based scale. Add tests for shape < 1.

**H5 — The final-size equation can return the wrong root for maps that are not completely monotone**
- **Where:** `src/laplace.jl:679-681`.
- **Root cause:** Brent's method on one bracket assumes a unique root, which only holds for completely monotone transforms. Multi-hit maps can have several roots when i₀ > 0, and the bracket may contain the wrong one. When i₀ = 0 the code picks the largest root. That convention is undocumented, and for S-shaped maps it is not the root a small seed actually reaches.
- **Fix:** for maps that are not completely monotone, return the limit of the iteration z ← F(z) started at z = 0, i.e. the smallest root, which is the one an epidemic actually reaches. Document the i₀ = 0 convention.

**H6 — The score-function gradient's Markov branch ignores time-dependent rates**
- **Where:** `src/gradients.jl:303-362`, which evaluates propensities at the left endpoint (lines 318–319, 328 and 338). The routing check is in `src/oracles.jl:113-126`.
- **Root cause:** `_is_pure_markov` doesn't check whether rates depend on time. The score then treats propensities as constant between events, so both the ∫∂a₀ ds term and the event terms are wrong under seasonal forcing or interventions.
- **How users hit it:** the default `SellkeAuto` routes such models to OrderStat, which throws (`order_stat.jl:421-423`). The obvious workaround is `alg = SellkeHybrid()`, and that gives a silently biased gradient. Vignette 22 (line 115) calls this estimator "strictly unbiased".
- **Fix:** add a time-dependence check to `_is_pure_markov` and fall back to the `loglikelihood_sellke_path` score. Alternatively, integrate ∂a₀ by quadrature between events. Add a seasonal-β test against coupled finite differences with a small step.

### Medium

- **M1 — `waning_flln` reports an unnormalised force of infection** (`src/waning.jl:824`). The line `foi_vec[n+1] = βf * I_cur` is missing `/N_tot`, whereas lines 764 and 767 normalise.
  - The dynamics use the correct value. Only the returned `foi` is N times too large from the second entry on.
  - No test checks `foi` (`test/test_waning.jl:48`).
  - Fix: `βf * (I_cur / N_tot)`, plus a test.
- **M2 — Volterra limit mismatches the engines** (`src/volterra_limits.jl:380, 547-557`).
  - With `@infectivity`, the kernel-weighted infectious mass enters the frequency-dependent denominators. The engines use raw counts (`het_rx_mode`, `individual.jl:460-547`), so this limit isn't the limit of the simulated process.
  - Separately, at lines 313–318 cyclic autonomous chains lose the `p_mid[1]` mass, so mass conservation fails for cycles such as SIRS.
  - Fix: use raw counts in the denominators, fix the first-bin mass, and test mass conservation on a cycle.
- **M3 — No parameter validation in `rare_event_exceedance_posterior`** (`src/rare_events.jl:689-708`).
  - An unknown parameter name falls through to N_eff = N, which is off by a factor of N.
  - The function also assumes the rate is linear in the parameter without checking.
  - Fix: validate the name and assert the linear structure.
- **M4 — Probe-species heuristic can pick a counter species** (`src/rare_events.jl:372`, `src/deterministic.jl:210`). Fix: exclude counter species or require `species=` explicitly.
- **M5 — Rare-event error bars and comments** (`src/rare_events.jl:303-305`, `488-492`).
  - The zero-hit Clopper–Pearson / "rule of 3" bound is applied to weighted importance-sampling estimators. It isn't valid there because the weights aren't Bernoulli.
  - The comments at 488–492 claim "100% exact" saddlepoint optimality; the tilt is only asymptotically efficient.
  - The Weibull/LogNormal "Esscher" tilts are really scale/location shifts. Vignette 23 (line 15) says this correctly; align the code comments.
- **M6 — `dwell_laplace` truncates the tail for s < 0** (`src/laplace.jl:1036-1071`).
  - Quantile quadrature cuts off the upper tail, which underestimates E[e^{−sτ}] when s < 0. That biases `euler_lotka_r` when R₀ < 1.
  - For LogNormal, and Weibull with shape < 1, this expectation is infinite for every s < 0. The right answer there is "no growth-rate root", so any finite value returned is spurious.
  - Fix: use closed forms where they exist, and check existence and throw otherwise.
- **M7 — `DeterministicSellkeNoise` fallbacks are inconsistent** (`src/noise.jl:607-639`, docstring at 485).
  - Thresholds duplicate for class ≥ 2 when `class_n_sus` is empty (the same failure as H1).
  - `:midpoint` with zero susceptibles returns log 3, contradicting the docstring.
  - Lane bases collide in `draw_uniform`: PERM and BRANCH share base 3, and CHANNEL collides with the threshold lanes at base 19. `_det_draw_index` is not injective.
  - `_infer_class_susceptibles` indexes `sc.driven`, while the pools use `active_driven`.
  - Fix: share H1's injective map, and throw when class sizes can't be inferred.
- **M8 — `SplitSellkeNoise` replicate streams can overlap** (`src/noise.jl:412-416`).
  - When seeds are shared and rep_b = rep_a + 1, `next_replicate` makes one replicate's group-B stream identical to the next replicate's group-A stream.
  - `sellke_sobol` is unaffected.
  - Fix: derive each group's key by hashing (seed, group, replicate) instead of adding offsets.
- **M9 — `retrospective_counterfactual` is not a retrospective counterfactual** (`src/sensitivity.jl:569-621`).
  - It conditions only on the state and infection ages at the intervention time, then runs `compare_interventions` with fresh random numbers for both arms. Thresholds and dwells after the intervention time are never inferred from the observed path, and the "baseline" is a new simulation, not the observed outbreak.
  - So it answers "what is the expected effect of intervening now, given the history so far", not "what would have happened in this outbreak". Vignette 21 (lines 16 and 125) claims the latter.
  - Fix: rename it (e.g. `history_conditioned_contrast`), or implement the inference step. Sellke coordinates make that unusually clean:
    - reuse Q̂ᵢ = A(Tᵢ) for infections observed after the intervention;
    - draw Qᵢ conditional on Qᵢ > A_obs(T_end) for people never infected;
    - keep completed dwells, and draw censored dwells from their conditional residual;
    - replay only the alternative arm and compare it with the observed outcome.
- **M10 — `_mcmc_ess` overstates effective sample size** (`src/inference_ncp.jl:307`).
  - It cuts the autocorrelation sum at lag 100. For slowly mixing centred chains that overstates ESS, and that is exactly the regime vignette 26 compares.
  - Fix: use Geyer's initial monotone sequence estimator with an adaptive lag.

### Low

| ID | Location | Issue | Fix |
|---|---|---|---|
| L1 | `src/laplace.jl:51` and nearby docstrings | The InverseGaussian docstring's parametrisation doesn't match the constructor. `diagnose_frailty_vs_multihit` doesn't document `:nonmonotone`. `BivariateTraitLaplace`'s `corr` is a mixing weight, not a correlation (at 0.8 the actual correlation is about 0.97). `remaining_susceptibility_var` can be negative for multi-hit maps | Fix the docstrings; rename `corr` to something like `mix` |
| L2 | `src/lowrank_epn.jl:654` vs `689-690` | `build_epn(::Households)` docstring says `β_global = 0.0`, but the code default is 1.0 | Align them |
| L3 | `src/sensitivity.jl:368` vs `886` | When both variances are 0, one function returns VRF = 1.0 and the other Inf. Result fields are named `diff_mean`/`diff_se` in one place and `mean_diff`/`se_diff` in another | Pick one convention |
| L4 | `src/inference_ncp.jl:20-26`, `123`, other docstrings | Stale docstring; unused `extra` dimensions; "unbiased log evidence"; the "empirical-covariance" proposal actually uses diagonal standard deviations; ESS is labelled "Geyer" but isn't | Correct the docs |
| L5 | `src/waning.jl` | t₀ is always prepended to the output; initially recovered hosts start at immunity age 0; the fixed 4-point Gauss–Legendre quadrature is undocumented; `@infectivity` is ignored | Document these, or throw when `@infectivity` is present |
| L6 | `src/deterministic.jl`, `src/gradients.jl:482-537`, `513`, `523`, `556-686` | Negative seeds throw an `InexactError`. Halton points are unscrambled (correlated in higher dimensions). `coupled_fd_gradient` uses a fixed absolute step of 1e-2 with no guard against θ − h < 0. `auxiliary_path_gradient` accepts `h` and `fd_eps` but never uses them | Hash seeds; use scrambled QMC; use a relative step with clamping; drop the unused arguments |
| L7 | `src/discrete_methods.jl:328-340`, `908-916`, `508-648` | No input validation for the weak-derivative gradient; the standard error divides by zero when `n_replicates = 1`; reported acceptance rates include burn-in | Validate; guard; report post-burn-in rates |
| L8 | `src/observations.jl:435-436` | `observe` on a `PrevalenceSurvey` silently ignores its `species` and `mode` arguments. It also samples with replacement (Binomial), which matters when testing 50 of 128 people as in vignette 29 | Throw if they conflict; offer Hypergeometric sampling |
| L9 | `src/contact.jl:170-171` | `Households` divides the within-household rate by household size including the person themself, which matches neither BMST's per-pair rate nor the usual size − 1 convention | Document it, or add a normalisation option |
| L10 | `src/solvers/order_stat.jl:418` | A user-facing error message contains the internal tag "(ADR-002)" | Remove it |
| L11 | `src/gradients.jl:388-462` | A rare floating-point case where an event fails to fire (negligible) | Optional |
| L12 | `Project.toml:21-28`, `39-51` | The 7 weak dependencies have no `[compat]` entries, which blocks automatic General-registry merging. The `Phylodynamics` and `ReproductiveNumbers` UUIDs look hand-written (e.g. `7a4e8c92-3b1f-4d8a-9c56-1e8f0a2b3c4d`) and don't appear as installed packages in any Manifest | Add compat bounds. Check the UUIDs match the real packages, otherwise those extensions never load |

**Tests missing for the findings above:**
- **H1:** no multi-class QMC test.
- **H2:** NCP tests only cover founder/infectee coordinates (`test_review_v8_regressions.jl:15-61`), not the heterogeneity or SIRS lanes.
- **H3:** no centred/ASIS test with `saveat`.
- **H4 and H5:** no `laplace_final_size` test with shape < 1, and no root-selection test with i₀ > 0 for multi-hit maps.
- **H6:** no time-dependent score-gradient test.
- **M1:** no check on `waning_flln(...).foi`.

---

## Part B — Vignettes Review

### B.1 Content & Mathematical Accuracy

**Must fix (false, or changes the conclusion)**

1. **Vignette 29: the testing model never tests people who are already infectious** (lines 62–79, 103, 206).
   - `set_param` defaults to `carry_autonomous = false` (`src/interventions.jl:185-199`). In `SellkeHybrid`, each person's exit from a compartment is drawn on entry and kept unless carry is on (`hybrid.jl:3878-3885`; the epoch tag is only read inside the carry code at `hybrid.jl:3201`). The consequences are:
     - People who are already infectious when a testing window opens are never screened.
     - People who become infectious during a one-day window get an isolation clock for their whole infectious period, because closing the window doesn't cancel it.
     - The "turnaround delay" only shifts which group of new cases gets screened.
   - **How little sensitivity matters:** with `iso_rate = −log(1−sens)`, the chance of isolation for someone entering during a window is 1 − (1+λθ)^{−k}. That is about 0.98–0.99 for asymptomatic cases and 0.81–0.91 for presymptomatic cases, for sensitivities between 0.65 and 0.85.
   - **The conclusion is an artefact:** the ranking at line 103 comes purely from the number of windows per week (two versus one), not from sensitivity or turnaround. The caveat at line 206 half-admits this, but the comment at 64 and the text at 59 and 103 contradict it.
   - **Fix:**
     - Set `carry_autonomous = true`. The carry code handles a newly switched-on Markov exit exactly (`hybrid.jl:3370-3372`) and removes it when the window closes. This gives P(detected | infectious throughout window) = sens. Expect a lower VRF.
     - Better still, model the swab-day snapshot directly: a "positive, awaiting result" compartment, entered on test day, that keeps transmitting and moves to isolation after the delay.
     - Then re-derive the claim at line 103 and cite Larremore et al. (2021).
2. **Vignette 23, line 39.** The comment says "log probability ~ −58 (p ~ 1e-25)". The leading-order value is (n!/(n−k)!)·δᵏ·(k+1)^{k−1}/k! ≈ 2.4e-21, i.e. log ≈ −47.5. The DP itself is correct; only the comment is wrong.
3. **Vignette 23, line 95.** It claims "several orders of magnitude" between constant and exponential infectious periods (R₀ = 0.4, chains of 20 or more). The branching approximation gives a Borel tail of about 7e-5 against a geometric-offspring tail of about 4e-4, roughly a sixfold difference. Check the rendered output and fix the prose.
4. **Coupled finite differences are called unbiased.** This appears in vignette 22 (lines 3 and 11–13), `index.qmd:65,96`, `manifest.jl:184,254` and `docs/src/vignettes.md:66,97`. `coupled_fd_gradient` has O(h²) bias, as vignette 22 itself says at lines 114 and 144.
5. **"Unbiased log marginal evidence" is wrong.** This appears in vignette 25 (line 15), `index.qmd:75`, `manifest.jl:209` and `docs/src/vignettes.md:76`.
   - The log of the evidence estimate is biased downward (Jensen).
   - The evidence estimate itself is only unbiased for a fixed tempering schedule; with adaptive tempering it is consistent but not unbiased.
   - Line 15 also garbles the statement ("exact marginal likelihood Z is unbiased").
6. **The "general non-Markovian" claim for NCP/SMC** (`index.qmd:97`, `manifest.jl:255`, `docs/src/vignettes.md:98`) is false until H2 is fixed.
7. **Vignette 14, lines 117–139: the deletion demo compares the wrong things.**
   - It compares node 3 in the full four-node process, where node 4 can infect node 3, against a three-node process with rates scaled by 1/(N−1). That mixes "node 4 is no longer a source of infection" with "rates are rescaled", and the two effects can cancel.
   - Fix: compare node 4 clamped susceptible (three active nodes, rates β/N) against node 4 deleted (three nodes, rates β/(N−1)).
8. **Vignette 21, lines 16 and 125,** describe "what would have happened in this specific observed outbreak", which overclaims (see M9).
9. **Vignette 11.**
   - Line 167 says "surviving cohorts persist at higher resource levels". The quantity measured (lines 138 and 160) averages over all runs, including total collapses (line 163) where the resource simply recovers to capacity. Report the average over surviving runs, or rephrase.
   - Lines 18 and 70 call a step-size-0.02 midpoint integration (line 73) "exact".

**Should fix (imprecise or misleading)**
- **01:69.** The `@assert` comparing trajectory and final size only holds if the epidemic has died out by t = 100. Say so, or compare at the absorption time.
- **05:99.** "endemic/final size": SIR has no endemic state, so say "final size".
- **06:241.** The "profile" log-likelihood is really a slice conditional on a fixed latent path; nothing is maximised.
- **07:**
  - Line 73: "strict pathwise monotonicity" under quantile carry needs the new cumulative hazard to dominate the old one from the current age onward. A shorter mean dwell is not enough.
  - Line 106 claims ForwardDiff support but the demo uses finite differences.
  - Line 119 says it varies "β and Gamma shape k" but only varies β.
- **09:45.** Check that the endemic fixed-point result is actually in FPPZ (2025) and not a companion paper.
- **12:**
  - Line 9: `MutableBinaryMinHeap` is a DataStructures.jl type, not "the algorithm of Bootsma & van Boven".
  - Lines 45–61: state the household-normalisation convention from L9 wherever results are compared with BMST.
- **13:**
  - Lines 89–96 print `corr = 0.8` as "ρ = 0.8", but it's a mixing weight (actual correlation ≈ 0.97).
  - Line 53 (and 24:104): `const Exp = Sellke.Experimental` reads like "Exponential"; rename it.
- **14:**
  - Line 67: "strictly overestimates" should be "is an upper bound on" (equality holds on trees and at t = 0).
  - Line 8: credit Karrer & Newman (2010) for the cavity argument as well as Wilkinson & Sharkey (2014).
- **16:10.** "exact expected inter-infection waiting time" should be "expected threshold spacing"; the waiting time in calendar time depends on the hazard.
- **18:**
  - Line 13: Cov(1{τ>t}, 1{τ>s}) = F̄(t)(1−F̄(s)) only holds for t ≥ s. Write it as F̄(t∨s)(1−F̄(t∧s)).
  - Line 10: "zero discretisation error" is fair for the Erlang approximation, but quadrature error remains.
  - Line 111: Anderson (2007) is the modified next-reaction method. It has nothing to do with Julia or multifidelity methods.
- **20:**
  - Line 23: the heading says "Three Couplings", but four are compared.
  - Lines 85–86: the outcome `u[3] − 5` uses a positional index and leaves out people still infectious at the end. Compare 21:113, which correctly uses R + I − 10.
- **22:**
  - Line 8: the "taxonomy in the differentiable Sellke literature" is the package's own framing; say so.
  - Line 79 says "four" estimators, but five are listed.
- **23:**
  - Line 13: "optimal tilt" should be "asymptotically efficient".
  - Line 16: "zero tail weight variance" only applies to the final crossing.
  - Line 125: "only k steps" should say k outer iterations and O(k²)–O(k³) total work.
- **25:77-88.** The log Bayes factor comes from 64 particles and a single seed with no Monte Carlo error. Report the spread over about 10 seeds.
- **26:51-95.** `chain_mixing_stats` computes an ESS that is never printed; the table uses `res.ess_per_param`, which has the M10 problem. Use one estimator.
- **28:99-101.** The persistent-threshold demo is circular: `yA_p` and `yB_p` are the same expression, so their difference is always 0. Compare two different hazards under persistent versus per-step redrawn thresholds.
- **29:**
  - Line 15 promises `DelayedReporting`, which is never used.
  - Line 109 says "first symptomatic case" but the trigger is Is ≥ 2. It also says only β_p and β_s are scaled, but line 132 scales β_a too.
  - Line 123 uses the positional index `u[5]`; use `sol_b[:Is]`.
  - Line 156's API (`sens=`, `spec=`) doesn't match the code at line 195 (`sensitivity=`, `specificity=`).
  - Section 3's title promises a comparison with proactive screening that never happens.
  - Section 4 applies cohorting from day 0 and seeds both cases in cell 1 (line 182) with no cross-wing mixing. The outbreak can never leave wing 1, so the "cases averted" figure mostly reflects where the seeds were placed. Say so, or randomise seeds across wings.
  - Line 37: the mean of Weibull(2, 1/γ_s) is about 0.886/γ_s, not 1/γ_s.

**Per-vignette verdicts** (✅ accurate · ⚠️ minor fixes · ❗ must fix; numbers are line references)

| # | Verdict | # | Verdict | # | Verdict |
|---|---|---|---|---|---|
| 01 | ✅ (69 caveat) | 11 | ❗ 167; ⚠️ 18/70 | 21 | ❗ 16/125; ⚠️ 14 |
| 02 | ✅ | 12 | ⚠️ 9, 45–61 | 22 | ❗ 3/11–13; ⚠️ 8/79 |
| 03 | ⚠️ 154; placement | 13 | ⚠️ 53/89–96 | 23 | ❗ 39/95; ⚠️ 13/16/125 |
| 04 | ✅ | 14 | ❗ 117–139; ⚠️ 8/67 | 24 | ✅ (104 alias) |
| 05 | ⚠️ 99 | 15 | ✅ (references only) | 25 | ❗ 15; ⚠️ 77–88/102 |
| 06 | ⚠️ 8/241; duplicate 89–105 | 16 | ⚠️ 10/171 | 26 | ⚠️ 51–95 |
| 07 | ⚠️ 73/106/119 | 17 | ⚠️ 16 | 27 | ✅ |
| 08 | ✅ | 18 | ⚠️ 10/13/111 | 28 | ⚠️ 99–101/202/208/215 |
| 09 | ⚠️ 45/120/123 | 19 | ⚠️ references, title | 29 | ❗ 62–79/103/206; ⚠️ many |
| 10 | ✅ | 20 | ⚠️ 23/85–86 | | |

I checked these formulas against the code and found them correct:
- **03:** absorption sensitivities and block matrix exponential.
- **04:** exact R₀ and the `@branch` surrogate.
- **08:** compound-Poisson shed-species reduction.
- **09:** endemic λ* and effective susceptibility S_eff* = 1/R₀.
- **10:** cumulative-hazard inverters.
- **17:** herd-immunity threshold 1 − 3^{−1/3} and E[AB] = E[B](1 + ρ/k).
- **19:** `beta_interval` exactness.
- **24:** residual martingale, Kaplan–Meier and DSA likelihood.
- **28:** boundary, weak-derivative, DKW and LNA formulas, and the truncated-exponential mean.

No internal lab or ADR IDs appear in any vignette.

### B.2 Prior Art & Citations

**Probable errors**
- **FPPZ (2025)**, cited at 09:120 and 18:120. As far as I know, arXiv:2210.04667 is titled "…with varying infectivity and *susceptibility*". "…and waning immunity" looks copied from the Forien & Pardoux (2026) title on 09:121. Check the title, volume, pages and DOI.
- **Neal & Roberts (2005)**, at 25:102 and 26:123. The title is "A case study **in** non-centering…", not "of".
- **The Rippler algorithm is attributed inconsistently.** Vignettes 25 (line 96) and 26 (lines 8 and 118) credit arXiv:2504.11836, the Statistics and Computing paper. Vignette 28 (lines 202 and 213) credits arXiv:2602.10924. Pick the paper that actually introduces the algorithm and use it everywhere.
- **Kurtz (1970)**, at 16:171 and 18:115. Confirm that 10.1017/S0021900200026929 resolves to this article; the JSTOR DOI is 10.2307/3212147.

**Framing and attribution**
- **22:8.** The three-derivative taxonomy is the package's own synthesis.
- **21:14.** It describes "variance-based *Sellke* global sensitivity analysis (Kouye et al. 2022)", but Kouye et al. did not do Sellke-specific work.
- **14:8.** Add Karrer & Newman (2010).
- **18:111.** If multifidelity methods were meant, cite Prescott & Baker (2020) or Warne et al. (2022).
- **17:16.** It's unclear why Ball (2026) is cited for correlated traits.
- **28:208.** McVinish & Pollett (2012) is about patch-occupancy models. Buckley & Pollett (2010, *Probab. Surveys* 7:53–83) fits the discrete-time limit theorems better.

**Missing canonical references** (check the details before adding)

| Vignette | Add | Why |
|---|---|---|
| 29 | Larremore et al. 2021 *Sci. Adv.* 7:eabd5393; Paltiel, Zheng & Walensky 2020 *JAMA Netw. Open*; Ball & Neal 2002 *Math. Biosci.* 180:73–102 | Source of the "frequency and turnaround matter more than sensitivity" finding; overlapping-group mixing |
| 19 | Neal 2012 *Stat. Comput.* 22:1239–1256 | Primary source for coupled ABC with exact parameter intervals (`beta_interval`); currently only the Kypraios et al. tutorial is cited |
| 21 | Le Maître, Knio & Moraes 2015 *J. Chem. Phys.*; Navarro Jimenez, Le Maître & Knio 2016 *J. Chem. Phys.*; Hart, Alexanderian & Gremaud 2017 | Per-mechanism Sobol' decomposition of intrinsic noise predates this work |
| 25 | Del Moral, Doucet & Jasra 2006 *JRSS-B*; Jasra et al. 2011; Zhou, Johansen & Aston 2016; Beskos et al. 2016 *AAP*; O'Neill & Roberts 1999; Gibson & Renshaw 1998 | SMC samplers, adaptive tempering and its bias, epidemic data-augmentation MCMC |
| 26 | Papaspiliopoulos, Roberts & Sköld 2007 *Stat. Sci.* 22:59–73 | General centred/non-centred theory |
| 07 | Gurney, Blythe & Nisbet 1980 *Nature* 287:17–21 | Origin of the blowfly model; also give a source for the Type-2/3/5 taxonomy (lines 3 and 16–18) |
| 20, 22 | Glasserman & Yao 1992; Rathinam, Sheppard & Khammash 2010; Glynn 1990; Chopra et al. 2023 | Common-random-number guarantees, coupled finite differences, likelihood-ratio gradients, differentiable ABMs |
| 23 | Lefèvre & Picard 1990; Siegmund 1976; Bucklew 2004 | Final-size theory via Gontcharoff polynomials; efficiency of exponential tilting |
| 15 | Gillespie 2000; Hurtado & Kirosingh 2019; MacDonald 1978 | Chemical Langevin equation; the linear chain trick |
| 16 | Halton 1960; van der Corput 1935 | The sequences actually used |
| 17 | Volz 2008; Newman 2002; Gomes et al. 2022; Feller vol. II | Network generating-function closure; herd immunity under heterogeneity; Bernstein's theorem |
| 12, 13 | Perra et al. 2012; Holland, Laskey & Leinhardt 1983; Watts & Strogatz 1998; Kiss, Miller & Simon 2017 | Generators and models used |

**Cited but never used:**
- Ball (2026) at 03:154, 09:123 and 23:136;
- Kong et al. (2024) at 11:180;
- Bootsma & van Boven (2026) at 19:116;
- Lynch et al. (2026) at 28:215.

**References I can't verify** (that doesn't mean they're wrong; please spot-check):
- Ball (2026) *J. Appl. Probab.* 63(4).
- Bootsma & van Boven (2026) and Brooks et al. (2026). Both use the DOI prefix 10.64898 rather than medRxiv's historical 10.1101.
- Forien & Pardoux, arXiv:2606.11845; Izyumtseva et al., arXiv:2608.22122.
- Steele & Warne (2026) *PLOS Comput. Biol.*; Gao, Li & An, arXiv:2602.12102.
- Neill, Chapman & Jewell, arXiv:2602.10924; Neill et al. (2026) *Stat. Comput.*
- Lynch et al., arXiv:2603.29573; Ball & Critcher (2026) *J. Math. Biol.*
- Montes-Olivas et al. (2026); Quera-Bofarull et al., arXiv:2509.03303; Mohammed et al., arXiv:2510.22791.

### B.3 Pedagogical Order & Curriculum

The arc works well: simulation, then non-Markovian dynamics, structure, approximations and limits, coupling and derivatives, inference, and finally discrete time with an applied case study. Most dependencies point forward (12→13→14, 16→17→18, 20→22, 25→26→28). Every vignette has a references section and a scope-and-caveats section, and `manifest.jl` keeps the index and docs in sync. The friction points:

1. **Vignette 03 comes too early.** It uses Gamma, Erlang and Dirac final-size oracles (lines 12 and 108–113) before vignette 04 introduces non-exponential distributions. Its sensitivity material is only used again in vignette 22. Swap 03 and 04, and move `ctmc_sensitivity` into 22.
2. **Vignette 07 relies on 10.** It uses the mid-flight `ScheduledIntervention` carry, which vignette 10 presents as new material. Either put 10 first or move the carry section into 10. Link the carry discussion from 06 and 29; vignette 29's bug is exactly a misunderstanding of carry.
3. **The damselfly model appears twice,** at 06:89–105 and 07:189–274, with different parameters. Keep it in 07 and point to it from 06.
4. **Vignette 27 (discrete-time basics) comes too late.** `SellkeDiscrete` is a production engine (index line 93), and 27 doesn't depend on Parts III–VI. Move it to the end of Part II; keep 28 where it is, since it builds on 22, 25 and 26.
5. **Vignette 19's title promises Bayesian inference,** but it sits in Part V. Retitle it ("…& coupled-ABC exact intervals"), or move that section to open Part VI.
6. **Vignette 29 is continuous-time** but sits under "Part VII: Discrete-Time…". Give it its own capstone part, or rename Part VII.
7. **Vignette 22 uses `loglikelihood_jump_path` (line 12) before vignette 24 introduces it.** Add a one-line pointer.
8. **Navigation aids.** Add a `prereqs` field to `manifest.jl`, rendered as "Builds on: …" at the top of each vignette, and a short "which engine or method should I use?" map in `index.qmd`.

---

## Part C — Priority Action List

**P0: before the next release, or before promoting the vignettes**
1. **H2:** add the lane census and either an injective Gaussian map or a hard error. Correct the claim at `index.qmd:97`, `manifest.jl:255` and `docs/src/vignettes.md:98`.
2. **H1 + M7:** one shared injective coordinate map for QMC and deterministic noise, with two-class tests.
3. **H6:** add the time-dependence guard to the score Markov branch, plus a seasonal test.
4. **H4 + H5:** add the infinite-value guard and smallest-root selection, with shape < 1 and i₀ > 0 tests.
5. **H3:** forbid `saveat` inside the centred/ASIS internals, and add the replay assertion after reconstruction.
6. **Vignette 29:** switch to `carry_autonomous = true` or explicit snapshot testing, rerun it, rewrite lines 59, 64, 103 and 206, and cite Larremore et al. (2021).
7. **Correct the false claims:**
   - vignette 23, lines 39 and 95;
   - "unbiased" coupled finite differences in vignette 22 and in index/manifest/docs;
   - "unbiased log evidence" in vignette 25 and in index/manifest/docs;
   - the demos at 14:117–139 and 28:99–101.

**P1**

8. **M9:** rename `retrospective_counterfactual` or implement the abduction step, and fix vignette 21 lines 16 and 125.
9. **Remaining Medium code fixes:**
   - M1 (waning force of infection);
   - M2 (Volterra denominators and cycles);
   - M6 (`dwell_laplace` for s < 0, with an existence check);
   - M10 (ESS estimator);
   - M3–M5 (rare-event validation, error bars and comments);
   - M8 (split-noise keys).
10. **Citations:** fix the FPPZ and Neal & Roberts titles, make the Rippler attribution consistent, check the Kurtz DOI, add the missing references, remove unused ones, and spot-check the 2026 list.

**P2**

11. The curriculum moves in B.3.
12. Low items L1–L12. Do L12 (compat bounds and UUIDs) before any registry submission, and L10 (the internal tag in an error message).
13. A regression test for every High finding, as listed under "Tests missing" above.

**Not done:** because I couldn't run anything, I didn't execute code or render vignettes. The numeric vignette claims were checked by hand, so look over the rendered outputs again after the P0 fixes. I can save this report to `lab/reviews/` if you want it on file.
