---
type: specification
title: Statistical & Analytical Verification Matrix (Frozen)
description: Milestone-aligned four-layer verification suite covering adapter parity, T1-T21 classification (separate T7a/T7b), independent exact oracles, shared-noise pathwise identity, and properly calibrated statistical gates.
tags:
  - specification
  - testing
  - verification
  - validation
status: frozen
updated: 2026-12-09
---

# Statistical & Analytical Verification Matrix (Frozen)

See [ADR-008](../decisions/adr-008-verification-strategy.md). Every gate is strictly assigned to the first milestone that implements the required feature. Probabilistic gates pre-declare test families, effect-size equivalence bounds, Monte Carlo SE, power, and Holm multiplicity correction under fixed `StableRNGs` seeds (treating fixed seeds as reproducibility aids, not infallibility).

## 1. Canonical 21-Model Classification Corpus (`T1`–`T21`, Distinct `T7a`/`T7b`)

Every fixture asserts **`level`**, **`classic`**, and specific **`reasons`**:

| ID | Model | Expected Classification | First Tested In | Key Check Exercised |
|---|---|---|---|---|
| `T1` | SIR density-dependent (`β, S + I --> 2I`) | `:final_size`, `classic=true` | M1 (classify/RTC), M2 (L1/L2) | Baseline mass action |
| `T2` | SIR frequency-dependent (`β/N, S + I --> 2I`) | `:final_size`, `classic=true` | M1, M2 | `N == sum(u0)` check |
| `T3` | Custom linear rate (`β*I/N, S --> I`) | `:final_size`, `classic=true` | M1, M2 | Symbolic linear form + `classic` from propensity deps |
| `T4` | SEIR with Erlang(2) infectious period | `:final_size`, `classic=true` | M1, M2 | Multi-stage autonomous path |
| `T5` | Infectious latent stage (`S+E-->2E`, `S+I-->E+I`) | `:final_size`, `classic=true` | M1, M2 | Multiple infectious compartments |
| `T6` | Asymptomatic/symptomatic split after latency | `:final_size`, `classic=true` | M1, M2 | Autonomous branching |
| `T7a` | Split at infection, independent of infector | `:final_size`, `classic=true` | M1, M2 | L1.5 verified `rank(K_S) == 1` |
| `T7b` | Split at infection, dependent on infector | `:trajectory`, `classic=true` | M1 (classify/RTC), M2 (L2 only) | L1.5 fails (`rank == 2`); **excluded** from L1 replay |
| `T8` | Two age classes with WAIFW mixing matrix | `:final_size`, `classic=true` | M1, M2 | Multitype Level-1 least closure |
| `T9` | Closed host–vector with infected-vector death | `:final_size`, `classic=true` | M1, M2 | L1.7 sink exit (`Iv --> ∅`) renders singleton transient |
| `T10` | SIRS (`ω, R --> S`) | `:trajectory`, `classic=true` | M1, M2 | L1.3 fails (re-entry into $D$) |
| `T11` | Seasonal forcing (`β*(1+ε*cos(ν*t))/N`) | `:trajectory`, `classic=true` | M1 (classify only), **M3 (sim)** | L1.4 fails (`t`-dependence) |
| `T12` | Saturating incidence (`β*I/(1+α*I), S --> I`) | `:trajectory`, `classic=true` | M1, M2 | L1.4 fails (nonlinear in $I$) |
| `T13` | Competing vaccination (`ν, S --> V`) | `:trajectory`, `classic=true` | M1, M2 | L1.1/L1.4 fails (spontaneous exit from $D$) |
| `T14` | Births & deaths with `β/(S+I+R)` | `:trajectory`, `classic=true` | M1, M2 | L1.1 fails (`∅ --> S`); `classic=true` |
| `T15` | Two strains with strain-specific `E1`, `E2` | `:trajectory`, `classic=true` | M1, M2 | L1.5 fails (`rank == 2`) |
| `T16` | Treatment capacity (`γ*K/(K+I), I --> R`) | `:trajectory`, `classic=false` | M1, M2 | `I` is driven via propensity dep (`P2` fails) |
| `T17` | Pair formation (`κ, S + I --> P`) | `:rtc` (`:counts`) / `:unsupported` (`:labelled`) | M1 | Multi-individual consumption |
| `T18` | Dimerisation (`k, 2X --> Y`) | `:rtc` (`:counts`) / `:unsupported` (`:labelled`) | M1 | Combinatoric falling factorial |
| `T19` | Environmental shedding (`I-->I+W`, `W-->∅`, `S+W-->I+W`) | `:trajectory` (base); `:final_size` (M2b shed ext.) | M1, M2b | Shed-species exception proof |
| `T20` | Absorbing infectious compartment (no recovery) | `:trajectory`, `classic=true` | M1 | L1.7 fails (closed SCC on $U \cup \{\varnothing\}$) |
| `T21` | Non-exponential SEIR (`@sellke_network` & `[misc]`) | `:final_size`, `classic=true` | **M2** | Semi-Markov dwell progression + macro hygiene |

**Adversarial fixtures (M1/M2):** false linearity (agrees at sampled integers, nonlinear elsewhere), nearly rank-1 routing, `only_use_rate` positive at zero source, zero-pruned channel reactivated via `remake`, zero founder pressure, $\beta$ exactly on a `beta_interval` breakpoint, and duplicate/namespaced subsystems.

## 2. Per-Milestone Deterministic CI Gates

- **M0 (Adapter & Metadata Spike):** Exact parity of generated propensities **and net updates** against Catalyst's generated jumps (`MassActionJump` & custom rates, both combinatoric flags, `2A`, `3A`, repeated substrates, catalysts, `only_use_rate`, boundary populations $x \in \{0,1,2,3\}$, namespaced subsystem); `ModelingToolkitBase.setmetadata` survival through `complete`/`flatten`/`compose`/`extend`/`remake`; structured rejection diagnostics.
- **M1 (Two-Pass Classifier & `SellkeRTC`):** `T1`–`T20` (`T11` classify-only at M1) + adversarial fixtures; hand-worked injected-tape RTC traces; **homogeneous CTMC** inverse time scaling ($\times c \implies t/c$ verified outside an $\epsilon$-margin / via `BigFloat`); `saveat` & thread invariance.
- **M2 (v0.1 Core):** Random123 KAT golden vectors for **Philox4x64**; **floating-point-aware pathwise identity** between `SellkeFinalSize` and `SellkeIndividual` on `T1`–`T7a`, `T8`, `T9`, `T21` run to completion (shared canonical accumulation or exact discrete match outside $\epsilon$-margin checked via `BigFloat`); closed-form single-type `beta_interval` exact containment & endpoint checks; SciMLBase executable interface tests (`remake`, `EnsembleProblem`, symbolic indexing, piecewise-constant interpolation, `retcode`); deterministic event-count rebasing; conservation invariants, latent-only ($I=0, E>0$) non-termination, `maxevents` $\to$ `:MaxIters`.
- **M3 (Hybrid & CHV):** M3a calendar-time augmented-ODE reference parity vs. `JumpProcesses` `VariableRateJump` / `Coevolve`; M3b CHV parity across zero-rate plateaus, finite total hazard without crossing, scheduled preemption, and null jumps; candidate-point thinning bound-violation failure test; count-law vs. coupling tests strictly separated.

## 3. Independent Exact Oracles (Never Built via `Sellke.jl`'s Compiler)

| Oracle | Models & Grid | Milestone & Acceptance Check |
|---|---|---|
| Embedded-chain DP exact SIR final size | $N \in \{10, 50, 200\}$, $m \in \{1, 5\}$, $R_0 \in \{0.8, 1.5, 3.0\}$ | M2: $\chi^2$ (pooled bins $\ge 5$) + TV distance within MC SE for both Level 1 & Level 2. |
| Exact `Rational{BigInt}` / 1024-bit `BigFloat` Ball (1986) triangular system | $n \le 30$: exact rationals for integer-shape Gamma; `BigFloat` for `Dirac` (cross-checked on small exact cases) | M2: $\chi^2$ + TV distance for `@sellke_network` (and M2b `[misc]`). |
| Independent dense CTMC matrix-exp / uniformisation + **Erlang / phase-type CTMC** | Small-$N$ ($N = 5, 10, 20$) Markov SIR/SIS/SEIR/vaccination (M1); Erlang-chain `BranchingSojourn` & `CompetingRisks` (M2) | M1 (`SellkeRTC`), M2 (`SellkeIndividual`): transient joint PMFs (incl. non-exponential trajectories!) + absorption $(I - P_{TT})B = P_{TA}$. |
| Analytic closed-form laws | Pure death, immigration-death, competing constant exits, non-homogeneous Poisson, Weibull residual life $G(a+t)/G(a)$ | M1 (autonomous), M2b (residual age), M3 (time-varying): exact distributions & injected-threshold times. |
| Small-graph ($N \le 10$, $2^N$-state) dense CTMC | Small contact graphs | M4: exact transient & final-size PMFs before `SellkeNetwork` closes. |

## 4. Calibrated Statistical, Non-Markovian, CHV & Network Gates

- **Upstream SSA parity:** Autonomous exponential `T1`–`T16` (excluding `T11`) match `JumpProcesses.jl` (`SSAStepper()`) in M1/M2; seasonal `T11` matches `VariableRateJump`/`Coevolve` in M3. Account explicitly for **atoms and right-censoring** when comparing peak and extinction times.
- **Erlang equivalence, Ball invariance & exponential exit mapping (M2):** `T21` integer-shape Gamma matches explicit $k$-stage Erlang chain; `T4` final size invariant across $\sigma \in \{0.01, 1.0, 100.0\}$; `CompetingRisks` with rates $q_k$ matches `BranchingSojourn` with $p_k = q_k/\sum q_j$ and **total-rate dwell** $\mathrm{Exp}(\sum q_j)$ on every branch.
- **Rao–Blackwellised `beta_interval` inference & censored residuals (M2 / M2b):** Monotonicity $Z(\beta_1) \le Z(\beta_2)$ for 100% of coupled replicates on `T2`, `T4`, `T8`; Rao–Blackwellised interval-mass weighting $\Pi([\text{lo}, \text{hi}])$ verified in Layer 3 (plus exact enumeration at small $N$), checking unbiasedness of evidence mean $\Pi(A)$ and ESS reporting; `sellke_residuals` validated via right-censored survival / independent null calibration.
- **CHV & Renewal convergence (M3):** Deterministic error envelopes and replicated convergence checks (not requiring strict step-by-step error decrease at every tolerance setting); finite-$N$ Gamma infectivity kernel compared to McKendrick–von Foerster PDE within sampling-uncertainty bounds.
- **Networks & Households (M4):** `Network(complete_graph(N))` matches `WellMixed()`; exact small-household final sizes match Ball et al. (1997) / House et al. (2013); benchmarks report scaling in **both** degree $\bar{d}$ and population size $N$.

## Related Notes

- [ADR-008: Multi-Oracle Verification Strategy](../decisions/adr-008-verification-strategy.md)
- [Phased Implementation Plan](implementation-phases.md)
- [Edge Cases & Mathematical Invariants](../architecture/edge-cases-and-invariants.md)
