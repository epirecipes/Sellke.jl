# Sellke.jl Lab Wiki

Frozen architecture plan, literature synthesis, decision records, and verification specifications for **Sellke.jl** — a Julia package compiling **Catalyst.jl** reaction networks into generalized Sellke constructions, reference random time-change (RTC) clocks, and PDMP/CHV hybrid simulations within the `epirecipes` / SciML ecosystem.

This wiki follows the [Open Knowledge Format (OKF)](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md) specification.

## Sections

- [Changelog & Lab Log](log.md) — Chronological record of research updates, review syntheses, and milestones.
- [Literature Review](literature/index.md) — Sellke (1983) through Ball (2026) and Bootsma & van Boven (2026), Veltz (2015) CHV PDMPs, Anderson MNRM, exact likelihood-free `beta_interval`, NCP MCMC, and DSA.
- [Architecture & DSL Design (Frozen)](architecture/index.md) — Catalyst `@sellke_network` DSL with routing-matched surrogates, `jumpratelaw` adapter, two-pass structural/parametric least-closure classifier (`L1.0–L1.7`), v0.1 engine trio (`SellkeRTC`, `SellkeFinalSize`, `SellkeIndividual`), Philox4x64 `SellkeNoise`, and invariants.
- [Architecture Decision Records (Frozen)](decisions/index.md) — ADR-001 through ADR-014 locking all core design choices (including `Sellke.Experimental` marked parent-linked population processes, ReMASTER-style `:tag` lineage syntax, discrete surveillance/oracle/branching/structured control contracts `S0`–`S5`, experimental individual state-probability solvers, cutset DMP & RBPF, and compositional dual trajectories).
- [Roadmap & Verification (Frozen)](roadmap/index.md) — Milestone-aligned 0–5 engineering roadmap, `T1`–`T21` classification corpus, and calibrated multi-oracle verification matrix.
- [Future Theoretical Advances](research/future-theory.md) — Research agenda & mathematical notes on deterministic/QMC Sellke trajectories, Laplace-transform frailty/network/multi-hit duality, Rao–Blackwellized rare-event importance sampling, epistemic–aleatoric Sobol' GSA & coupled counterfactuals, and `epirecipes/EpiPapers.jl` manuscript ideas (with DSA deferred to dedicated `epirecipes` DSA libraries).
