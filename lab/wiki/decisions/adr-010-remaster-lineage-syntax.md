---
type: decision
title: ADR-010 — ReMASTER-Style :tag Parent–Child Lineage Syntax in @sellke_network and Sellke.Experimental
description: Adding declarative ReMASTER-style :id and :(p1, p2) parent–child lineage annotations to @sellke_network (stripping tags cleanly for Catalyst while persisting LineageRule metadata and guiding TransmissionTree donor attribution) and to @marked_rules in Sellke.Experimental.
tags:
  - decision
  - dsl
  - lineage
  - phylogeny
  - marked-events
  - remaster
status: frozen
updated: 2026-12-20
---

# ADR-010: ReMASTER-Style `:tag` Parent–Child Lineage Syntax in `@sellke_network` and `Sellke.Experimental`

## Context

In chemistry-style reaction notation such as `S + I --> 2I` or `X --> 2X`, stoichiometry specifies count changes but leaves individual parent–child lineage relationships implicit:
- In compartmental epidemic models, `SellkeIndividual`'s `TransmissionTree` previously relied solely on symbolic donor heuristics (`_analyze_donor_linearity`), which cannot distinguish a true pathogen donor from a catalytic modifier species when two autonomous species appear in the same reaction.
- In continuous-time marked population processes (`ADR-009` / `MarkedPopulationProblem`), distinguishing **parent continuation** (parent retains its `IndividualRecord` and remaining intrinsic/crowding clocks) from **offspring creation** (child receives fresh clocks and a derived `LineageKey`), as well as **biparental pedigrees** (two parents retained, one child linked to both), is essential.

Tim Vaughan's **ReMASTER** (BEAST 2) solves parent–child ambiguity with a compact `:id` suffix on reactants and products (e.g., `S + I:1 -> I:1 + I:1`, `X:1 -> X:1 + X:1`, `I:1 -> R:1`). Crucially, in Julia, `I:1`, `I:p`, and even two-parent `X:(p1, p2)` parse natively as valid Julia AST (`Expr(:call, :(:), species, tag)`) inside macros.

## Decision

1. **Unified ReMASTER-Style `:tag` Grammar (`LineageAtom` & `LineageRule`):**
   - Any reactant or product species atom inside `@sellke_network` or `@marked_rules` may carry a suffix:
     - Single lineage tag: `I:1`, `I:p`, `X:parent` (normalized to `Symbol` tag).
     - Biparental / multi-parent product tag: `X:(p1, p2)` (all referenced tags must appear on the LHS).
   - Reject ambiguous stoichiometric multipliers on tagged atoms (e.g., `2I:p` — require `I:p + I:p`), duplicate tags on the LHS, undefined tags on the RHS, and tagged bidirectional arrows (`<-->`).
   - **Continuation vs. Offspring Semantics:**
     - For each tagged LHS reactant `(sp_in, [tag])`:
       - If `tag` appears on the RHS as a single tag, prefer the first **same-species** match `sp_out == sp_in` as the **continuing individual** (preserving identity and active Sellke clocks); otherwise, the first single-tag occurrence is a **continuation/transition** (`sp_in → sp_out`).
       - Every additional single-tag RHS occurrence of `tag` is a **newborn offspring** linked to parent `tag` (e.g., in `S + I:p --> I:p + E:p`, `I:p` continues and `E:p` is a newborn child of `I:p`; in `X:p --> X:p + X:p`, the first `X:p` continues and the second is a child of `X:p`).
       - Every multi-parent product `X:(p1, p2)` is a **biparental offspring** linked to both parents `(p1, p2)` (pedigree DAG).
       - Tagged LHS reactants absent from the RHS (`X:p --> 0`) are **deaths/removals**.
       - Untagged LHS reactants (`S` in `S + I:p --> I:p + I:p`) are recorded as non-lineage **resources**.

2. **Integration into `@sellke_network` & `SellkeSystemMetadata`:**
   - Extend `SellkeSystemMetadata` with an optional `lineage_rules::Dict{Symbol, LineageRule}` field (defaulting to an empty dict; all existing constructors and `sellke_extend` remain 100% backwards-compatible).
   - In `_parse_sellke_block`, strip `:tag` suffixes before forwarding clean Catalyst reactions (`S + I:p --> I:p + I:p` $\to$ `S + I --> I + I`), prevent tag symbols from being harvested as undeclared parameters, attach a reaction `misc` tag when needed, and store `tag => LineageRule(...)` in `SellkeSystemMetadata.lineage_rules`.
   - Expose `get_lineage_rules(rn)` and `lineage_rule(rn, tag)` for programmatic inspection.
   - In `SellkeIndividual`'s `_analyze_donor_linearity`, honor any explicit `LineageRule.donor_species` attached to an infection reaction: validate linearity in the declared donor species and disambiguate multi-catalyst reactions where a second autonomous species modulates rate without serving as the pathogen donor.

3. **Declarative `@marked_rules` Macro in `Sellke.Experimental`:**
   - Export `MarkedRule`, `MarkedRuleSet`, `@marked_rules`, and a convenience constructor `MarkedPopulationProblem(rules::MarkedRuleSet; ...)` in `Sellke.Experimental`.
   - Reuse the exact same ReMASTER `:tag` parser so clonal (`b, X:p --> X:p + X:p`) and biparental (`b, X:p1 + X:p2 --> X:p1 + X:p2 + X:(p1, p2)`) birth–death specifications declare parent retention and pedigree linkage directly alongside `MarkedPopulationProblem`.

## Consequences

- **Positive:** Explicit, readable, BEAST2/ReMASTER-familiar parent–child lineage specification across both compartmental `@sellke_network` epidemics and continuous-mark `MarkedPopulationProblem` models; eliminates heuristic donor ambiguity in multi-species `TransmissionTree` reactions; zero breaking changes to untagged networks.
- **Trade-off:** Tagged reactions require unidirectional arrows (`-->`) and explicit repeated terms (`I:p + I:p` instead of `2I:p`) to avoid continuation ambiguity.

## Related Notes

- [ADR-001: Extending Catalyst DSL via `@sellke_network`](adr-001-catalyst-dsl-and-adapter.md)
- [ADR-009: Marked Parent-Linked Population Processes & Integrated Clocks in `Sellke.Experimental`](adr-009-marked-population-events.md)
