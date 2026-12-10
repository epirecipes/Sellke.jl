# Architecture & DSL Design (Frozen Plan)

Frozen technical specifications for `Sellke.jl`, targeting **Catalyst.jl (v17.1+ spike-pinned)**, **ModelingToolkitBase.jl**, **SciMLBase.jl**, and optional **PiecewiseDeterministicMarkovProcesses.jl** / **OrdinaryDiffEq.jl** hybrid integration.

## Specifications

- [Catalyst DSL Extension (`@sellke_network`)](catalyst-dsl-extension.md) — Superset macro syntax (`~ Dist`, `@branch`, `@infectivity`, heterogeneity metadata), native `[misc = (dwell = ...)]` support, AST pre-pass lowering to a Markovian-surrogate `ReactionSystem`, and explicit precedence rules.
- [Model IR, Structural Classifier & Compilation](model-ir-and-compilation.md) — Pinned Catalyst `jumpratelaw` adapter, driven/autonomous partition, least-closure L1.0–L1.7 checklist, proof-or-fallback certification, `classic` flag, equivalence contracts (`:counts`, `:labelled`, `:coupled`), and compilation reports.
- [Solver Suite, PDMP/CHV & Data Structures](solver-suite.md) — Exact algorithms (`SellkeRTC` for supported Markov pure-jump networks, `SellkeFinalSize`, `SellkeOrderStat`, `SellkeIndividual`, `SellkeNetwork`, `SellkeHybrid` with calendar-time reference + CHV / Thinning / Quadrature, and `SellkeAuto`).
- [Coupling, Transmission Trees & Ecosystem Bridges](coupling-and-trees.md) — Fixed-width Philox `SellkeNoise` with unified threshold streams for pathwise identity, ABC-weighted `beta_interval`, `TransmissionTree`, and weak-dependency extensions.
- [Edge Cases & Mathematical Invariants](edge-cases-and-invariants.md) — Staged non-exponential initial-condition conventions (`:fresh` first, then joint `:equilibrium` / `InitialHistory`), Rényi single-exit-group rule, total-rate exponential equivalence, `Dirac` ties, endemic rebasing, shed-species exception proof, and nonlinear guards.
