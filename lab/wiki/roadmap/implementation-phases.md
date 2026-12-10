---
type: plan
title: Phased Implementation Plan for Sellke.jl (Frozen)
description: Frozen Milestone 0-5 engineering roadmap with resolvable Catalyst v17.1+ spike baseline, tight v0.1 core scope, independent ecosystem deliverables, and runnable per-milestone gates.
tags:
  - plan
  - roadmap
  - julia
  - milestones
status: frozen
updated: 2026-12-10
---

# Phased Implementation Plan for `Sellke.jl` (Frozen)

## 1. Target Compatibility & Dependency Strategy

- **Julia:** Minimum `1.10` (LTS), tested on latest stable. Exact compatible dependency tuple recorded in Milestone 0's manifest.
- **Core dependencies (`[deps]` — exact resolved tuple & Julia floor pinned in Milestone 0):**
  - `Catalyst`, `ModelingToolkitBase`, `Symbolics`, `SymbolicIndexingInterface`, `RuntimeGeneratedFunctions`, `SciMLBase`
  - `Distributions`, `SpecialFunctions`
  - `DataStructures` (`BinaryMinHeap`, `MutableBinaryMinHeap`)
  - In-house zero-allocation Philox4x64 kernel (validated against Random123 KATs) + `Random` (stdlib)
  - `Roots` (1D bracketing root-finder)
  - `RecipesBase` (lightweight plot recipes)
- **Weak dependencies (`[weakdeps]` + `[extensions]` — independent deliverables):**
  - `Graphs` $\to$ `ext/SellkeGraphsExt.jl`
  - `Phylodynamics` $\to$ `ext/SellkePhylodynamicsExt.jl`
  - `ReproductiveNumbers` $\to$ `ext/SellkeReproductiveNumbersExt.jl`
  - `OrdinaryDiffEqCore` / `OrdinaryDiffEqTsit5` $\to$ `ext/SellkeOrdinaryDiffEqExt.jl` (calendar-time augmented-ODE reference & `CHVInversion`, resolving `ode_alg = nothing`)
  - `PiecewiseDeterministicMarkovProcesses` $\to$ `ext/SellkePDMPExt.jl` (optional `PDMPProblem` interop using `F!`, `R`, `Delta!`)
  - `QuadGK` $\to$ `ext/SellkeQuadGKExt.jl` (`QuadratureInversion`, $x_c$-free hazards only)
- **Test dependencies:** `JumpProcesses`, `OrdinaryDiffEq`, `QuadGK`, `Graphs`, `HypothesisTests`, `StableRNGs`, `LinearAlgebra`, `BenchmarkTools`.

## 2. Package Layout

```text
Sellke.jl/
├── Project.toml
├── src/
│   ├── Sellke.jl                  # Module exports & public API
│   ├── adapter.jl                 # Versioned Catalyst adapter (jumpratelaw, updates, flatten, L1.0)
│   ├── metadata.jl                # SellkeMetadata, [misc] parser, precedence, with_sellke, sellke_extend
│   ├── dsl.jl                     # @sellke_network AST pre-pass & Markovian-surrogate rate synthesis
│   ├── distributions.jl           # PassageSpec, CompetingRisks, BranchingSojourn, initial_sojourn
│   ├── classify.jl                # driven/autonomous, L1.0-L1.7 least-closure, proof-or-fallback, classic, CompilationReport
│   ├── ir.jl                      # Guarded hazard compilation, SellkeModelIR
│   ├── contact.jl                 # WellMixed, MultiType, Households, Network, MultiLayer, SpatialKernel
│   ├── problem.jl                 # SellkeProblem, SellkeSolution, final_size query, remake, SciMLBase interface
│   ├── noise.jl                   # Fixed-width Philox4x64 SellkeNoise, unified threshold streams, beta_interval
│   ├── tree.jl                    # TransmissionTree & cause-conditioned Fenwick infector sampler
│   ├── solvers/
│   │   ├── common.jl              # ScheduledEvent, SellkeAuto(), rebasing, saveat recorder
│   │   ├── rtc.jl                 # SellkeRTC() — supported Markov pure-jump reference backend
│   │   ├── final_size.jl          # SellkeFinalSize() — Level-1 least closure + severity
│   │   ├── order_stat.jl          # SellkeOrderStat() — single-exit-group Rényi cohort + re-entrant heap
│   │   ├── individual.jl          # SellkeIndividual() — multi-group driven exits, heterogeneity, SIRS
│   │   ├── network.jl             # SellkeNetwork() — Bootsma & van Boven (2026) indexed heap + two-level households
│   │   └── hybrid.jl              # SellkeHybrid() — calendar-time ODE reference, Analytic, CHV, Thinning, Quadrature
│   ├── diagnostics.jl             # sellke_residuals (with censoring), loglikelihood_jump_path
│   └── plotting.jl                # RecipesBase step-trajectory & ensemble recipes
├── ext/
├── test/
│   ├── runtests.jl
│   ├── fixtures/models_t1_t21.jl  # T1-T21 (with separate T7a, T7b) + adversarial fixtures
│   ├── oracles.jl                 # Independent DP SIR, precision-refined 1024-bit BigFloat Ball, dense CTMC matrix-exp
│   └── ...
├── benchmark/
└── docs/
```

## 3. Frozen Delivery Milestones (Self-Contained Gates)

### Milestone 0 — Technical Spike, Resolvable Adapter & Metadata Survival ✅
- [x] Resolve and pin exact compatible package tuple (`Catalyst 17.2.0`, `ModelingToolkitBase 1.84.0`, `JumpProcesses 10.2.0`, `SciMLBase 3.59.0` on Julia `1.13.4`) in `Project.toml`/`Manifest.toml`; scaffold package and tests.
- [x] Run **metadata-survival spike**: verified `ModelingToolkitBase.setmetadata` survives `complete`/`flatten` (dropped by `extend`/child `compose`), while per-reaction `[misc]` metadata survives all transforms—locking reaction-level storage for per-reaction Sellke specs + `sellke_extend` for system metadata.
- [x] Freeze narrow versioned adapter (`src/adapter.jl`): `jumpratelaw`, `Catalyst.flatten`, normalized channel identity, symbolic zero-source vanishing check (rejecting positive-at-zero `only_use_rate` for all engines), and structured rejection of unsupported constructs (`isspatial`, `nonreactions`, events, non-integer stoichiometry).
- **Exit gate (PASSED — 283/283 tests in `Pkg.test()`):** Adapter parity comparing generated propensities **and net updates** against Catalyst's generated jumps (`MassActionJump` & custom rates, both combinatoric settings, `2A`, `3A`, repeated substrates, catalysts, `only_use_rate`, boundary counts $x \in \{0,1,2,3\}$, and one namespaced subsystem) + metadata-survival test + structured rejection diagnostics.

### Milestone 1 — Two-Pass Classifier, `SellkeRTC` Reference & Exact Oracles ✅
- [x] Implement `classify.jl` (Pass 1 structural + `conservationlaws` normalizer proof; Pass 2 parametric + `remake` revalidation; concrete symbolic L1.4/L1.5 proofs with probes diagnostic-only; sink exits in L1.7; strict proof-status gating; `CompilationReport`).
- [x] Implement `SellkeRTC()` (supported pure-jump Markov subset, residual budgets $B_j$, deterministic tape injection, event ledger) and `test/oracles.jl` (DP SIR, exact `Rational{BigInt}` / 1024-bit `BigFloat` Ball system, independent dense CTMC matrix-exponential oracle).
- **Exit gate (PASSED — 20,490/20,490 total tests in `Pkg.test()`):** `T1`–`T20` classification (distinct `T7a`/`T7b`, **`T11` classify-only at M1**, asserting `level`, `classic`, `reasons`) + adversarial fixtures; 4-way exact oracle self-consistency (`DP == Rational{BigInt} Ball == BigFloat Ball == CTMC`); `SellkeRTC` matches exact CTMC, analytic laws, and `JumpProcesses.jl` (`M = 25,000` on `T2`, `T10`, `T16`, `T18`); hand-worked traces, `saveat`/`Threads.@threads` invariance, `:MaxIters` guard, and homogeneous CTMC $t/c$ scaling pass.

### Milestone 2 — v0.1 Core Release: `SellkeFinalSize`, `SellkeIndividual`, `@sellke_network` & Philox4x64 Coupling ✅
- [x] Implement zero-allocation **Philox4x64** `SellkeNoise` (Random123 KAT golden vectors, `invlogccdf` dwell mapping, rank/agent_id dwell keying, unified `LANE_Q_ORD`/`LANE_Q_IND`).
- [x] Implement `SellkeFinalSize()` (least-closure fixed point + severity + closed-form single-type `beta_interval` + Rao–Blackwellised evidence/ESS) and **`SellkeIndividual()`** (explicit v0.1 trajectory engine, deterministic event-count rebasing, `:fresh` initial conditions, `LANE_Q_ORD` + `LANE_PERM` for homogeneous replay).
- [x] Implement `@sellke_network` AST pre-pass macro (moment-and-routing-matched Markovian surrogates, `@branch`, heterogeneity, strict mixed-tier conflict errors, macro hygiene tests) + programmatic `with_sellke` / `sellke_extend`.
- [x] Add **Erlang/phase-type CTMC** trajectory oracle in `test/oracles.jl` and executable `SciMLBase` interface tests.
- **Exit gate (PASSED — 22,853/22,853 total tests in `Pkg.test()`):** Exact match against DP SIR, `Rational{BigInt}`/`BigFloat` Ball system, and Erlang/phase-type CTMC trajectories (`Gamma(3)`, `@branch`, `CompetingRisks`); **floating-point-aware pathwise Level-1/Level-2 identity** (`1,552/1,552` across `T1`–`T7a`, `T8`, `T9`, `T21`, `HetSIR`, `CompositeBranchDeath`); exponential `CompetingRisks` vs. total-rate `BranchingSojourn` equivalence; closed-form `beta_interval` & exact DP-quadrature verified Rao–Blackwellised evidence; $O(Z)$ final-size scaling at $N = 10^6, R_0 = 0.5$; executable `SciMLBase` (`remake`, `EnsembleProblem`, `SymbolicIndexingInterface`, `RecipesBase`) tests pass.

### Milestone 2b — Independent Post-Core Deliverables (Decoupled from v0.1 Gate) ✅
- [x] `SellkeOrderStat()` (`:counts`-contract $O(1)$-threshold-memory optimization using memoryless scaled Rényi clocks, including species-independent competing exits `T13` and re-entry `T10` under `:counts`; strictly rejects `:labelled`/`:coupled`/heterogeneous models).
- [x] Optional zero-macro `[misc = (dwell = ...)]` tier (`:exponential`, `:gamma`, `:weibull`, `:lognormal`, `:fixed`, with strict multi-exit disagreement & mixed-tier conflict errors).
- [x] Non-`:fresh` initializers: `GrowthAge(r)` (Euler–Lotka), `AgeDensity`, `:equilibrium`, `InitialHistory`, exact `invlogccdf` conditional residuals, independent `CompetingRisks` residuals, and composite `@branch` + external exit initialization ([ADR-006](../decisions/adr-006-initial-conditions.md)).
- [x] `TransmissionTree` (cause-conditioned $O(\log I)$ Fenwick infector attribution + dated `to_newick`), right-censored `sellke_residuals` (martingale + Kaplan–Meier calibration) & `loglikelihood_jump_path`, proved shed-species Level-1 extension (`T19` compound-Poisson exact pressure), and weak-dependency extensions (`SellkePhylodynamicsExt`, `SellkeReproductiveNumbersExt`).
- **Exit gate (PASSED — 24,350/24,350 total tests in `Pkg.test()`):** `test_m2b.jl` (`1,497/1,497`) verifies `[misc]` against exact Rational/BigFloat Ball oracles, Weibull/Dirac/BranchingSojourn non-`:fresh` laws & Level-1/Level-2 pathwise identity, `SellkeOrderStat` parity & $N = 10^7$ scaling, `T19` exact final-size parity vs. `SellkeRTC`, bit-for-bit trajectory-invariant `TransmissionTree` & Newick bijection, right-censored martingale calibration, and exact CTMC path log-likelihood.

### Milestone 3 — Continuous-Hazard Inversion (M3a Reference, M3b Specialized) ✅
- [x] **M3a (Reference):** Scheduled piecewise-constant interventions (`ScheduledIntervention`), `@infectivity` DSL directive (`InfectivityKernel`), decoupled `(xc, xd)` `SellkeHybrid` / `SellkeRenewal` (`ContinuousFlow`), **calendar-time augmented-ODE reference** (`CalendarTimeInversion` with 5th-order DOPRI5 + safeguarded root refinement and `SellkeOrdinaryDiffEqExt` on `OrdinaryDiffEqCore`), and `AnalyticInversion`, cross-validated against `JumpProcesses.jl`'s `VariableRateJump` and `Coevolve`.
- [x] **M3b (Specialized, post-M3a):** Count-law `CHVInversion` (mandatory horizon cutoff when `phantom_rate > 0`), `ThinningInversion` (enforced candidate-point bound violation failure), `QuadratureInversion` ($x_c$-free hazards only via live-tested `SellkeQuadGKExt`), and optional `SellkePDMPExt` (`F!`, `R`, `Delta!`).
- **Exit gate (PASSED — `test_hybrid.jl`: 87/87 tests in `Pkg.test()`):** Non-homogeneous Poisson exact tests across CalendarTime/CHV/Thinning; seasonal `T11` pathwise parity (`CalendarTime == Analytic == Quadrature(QuadGK)`) and statistical parity vs. `JumpProcesses.Coevolve`; CHV zero-rate plateau, finite total hazard, scheduled preemption, thinning bound violation, decoupled `(xc, xd)` PDMP convergence, and `@infectivity` renewal kernel verified.

### Milestone 4 — Structured Populations (Households, Networks & Multi-Layer) ✅
- [x] Built independent small-graph ($N \le 6$, $3^N$-state) exact dense CTMC oracle (`network_sir_ctmc_oracle`) in `test/oracles.jl`.
- [x] Implemented `AbstractContactStructure` (`WellMixed`, `NetworkContact` + live-tested `SellkeGraphsExt`, `Households`, `MultiLayer`, `SpatialKernel`) and `SellkeNetwork()` (`MutableBinaryMinHeap` SoA Bootsma & van Boven 2026 engine + exact two-level global/household $O(H_{\text{active}})$ mixing + `TransmissionTree`).
- **Exit gate (PASSED — `test_network.jl`: 44/44 tests in `Pkg.test()`):** Small-graph exact CTMC transient & absorption parity; `NetworkContact(Graphs.complete_graph(N))` matches `WellMixed()` & exact DP SIR; exact 2-household two-level CTMC + Ball Rational Gamma(3) isolated household + $H = 2,000$ ($N = 8,000$) scaling; `MultiLayer` exact CTMC; `SpatialKernel` + `TransmissionTree`; SIRS on `Graphs.watts_strogatz`; benchmarks report scaling in both degree $\bar{d}$ and population size $N$.

### Milestone 5 — Documentation, Benchmarks & Experimental Research Modules ✅
- [x] Documenter.jl setup (`docs/make.jl`, `docs/src/index.md`, 3 comprehensive vignettes) + `README.md` + reproducible benchmark suite (`benchmark/benchmarks.jl`).
- [x] Experimental modules explicitly namespaced under `Sellke.Experimental` (`src/experimental.jl`): low-rank separable geometric clocks (`LowRankMixing`, `lowrank_final_size`) and mean-field Dynamic Survival Analysis (`DSASpec`, `dsa_survival_curve`, `dsa_loglikelihood`).
- **Exit gate (PASSED — `test_experimental.jl`: 84/84 tests; full `Pkg.test()`: 24,565/24,565 passing across all 11 test suites):** Namespace isolation verified; rank-1 & rank-2 `LowRankMixing` exact parity against DP SIR and multitype `SellkeFinalSize`; `DSASpec` exact first-integral conservation (`< 1e-9`) & MLE recovery on $N = 2,000$ SIR; all docs, benchmarks, and 6 weak-dependency extensions verified.

## Related Notes

- [Statistical & Analytical Verification Matrix](verification-matrix.md)
- [ADR-001](../decisions/adr-001-catalyst-dsl-and-adapter.md) through [ADR-008](../decisions/adr-008-verification-strategy.md)
