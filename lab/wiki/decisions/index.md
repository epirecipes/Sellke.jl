# Architecture Decision Records (Frozen)

Numbered design decisions recording the context, options evaluated, final frozen choices, and consequences for **Sellke.jl** (hardened after both Codex CLI and Claude Code CLI reviews).

## Decisions

- [ADR-001: Extending Catalyst DSL via `@sellke_network`, Routing-Matched Surrogates & Versioned Adapter](adr-001-catalyst-dsl-and-adapter.md)
- [ADR-002: Tiered Engine Hierarchy (`SellkeRTC`, `SellkeFinalSize`, `SellkeIndividual`, post-v0.1 Specializations)](adr-002-engine-hierarchy.md)
- [ADR-003: Explicit `CompetingRisks` vs. `BranchingSojourn` Semantics & Role-Based Driven Grouping](adr-003-competing-vs-branching.md)
- [ADR-004: Philox4x64 Keyed Quantile Noise Tape (`SellkeNoise`), Exact Likelihood-Free `beta_interval` & Replay Contract](adr-004-quantile-noise-tape.md)
- [ADR-005: Two-Pass Structural/Parametric Classification, Symbolic Proofs & Explicit Equivalence Contracts](adr-005-classification-and-equivalence.md)
- [ADR-006: Non-Exponential Initial-Condition Semantics (`:fresh`, `:growth(r)`, `:equilibrium`, `InitialHistory`)](adr-006-initial-conditions.md)
- [ADR-007: Continuous-Hazard Inversion via Calendar-Time Reference, `CHV`, Thinning & Quadrature](adr-007-chv-and-pdmp.md)
- [ADR-008: Multi-Oracle Verification Strategy (Milestone-Aligned Gates, Erlang CTMC & Valid Calibration)](adr-008-verification-strategy.md)
- [ADR-009: Marked Parent-Linked Population Processes & Integrated Clocks in `Sellke.Experimental` (`SK-01` / `SK-02`)](adr-009-marked-population-events.md)
- [ADR-010: ReMASTER-Style `:tag` Parent–Child Lineage Syntax in `@sellke_network` and `Sellke.Experimental`](adr-010-remaster-lineage-syntax.md)
- [ADR-011: Discrete Surveillance Contracts, Episode Views, Keyed First-Report Marks & Checkpointed Branching (`S0`–`S3`)](adr-011-discrete-surveillance-and-branching.md)
- [ADR-012: Action-Indexed Discrete Oracles, Reward Moments & Structured Discrete Control (`S4`–`S5`)](adr-012-discrete-oracles-and-structured-control.md)
- [ADR-013: Individual State-Probability Solvers, Cutset Rao–Blackwellized Message Passing & Exact RBPF in `Sellke.Experimental`](adr-013-experimental-state-probabilities.md)
- [ADR-014: Compositional Dual Trajectories (Open Epidemic Machines, Stateful Observation Channels & Belief/Control Feedback) in `Sellke.Experimental`](adr-014-compositional-dual-trajectories.md)
