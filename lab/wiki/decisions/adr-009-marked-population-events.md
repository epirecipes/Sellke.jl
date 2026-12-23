---
type: decision
title: ADR-009 — Marked Parent-Linked Population Processes & Integrated Clocks in Sellke.Experimental (SK-01 / SK-02)
description: Placing MarkedPopulationProblem in Sellke.Experimental, widening SplitSellkeNoise lane masks to UInt64 with 8 marked-process lanes, 128-bit Philox lineage keys, SeparableClock vs GeneralClock traits, and piecewise-linear quadratic ramp hazard inversion.
tags:
  - decision
  - marked-events
  - quantitative-genetics
  - coupling
  - integrated-clocks
  - experimental
status: frozen
updated: 2026-12-19
---

# ADR-009: Marked Parent-Linked Population Processes & Integrated Clocks in `Sellke.Experimental` (`SK-01` / `SK-02`)

## Context

`QuantitativeGenetics.jl` (see `lab/reviews/QuantitativeGenetics_implementation_plan.md`, Section 8) requires a continuous-time, individual-based stochastic event simulator for eco-evolutionary birth–death processes with:
1. **Parent-linked births** where a reproducing parent remains alive and creates a child whose continuous mark $z'$ depends on its parent(s), pre-event state, and keyed randomness (as opposed to compartmental `∅ → X` arrivals).
2. **Time-varying intrinsic hazards** (e.g., quadratic stabilizing selection around a piecewise-linear moving optimum $\theta(t)$) combined with **shared crowding hazards** $C(t) = \int_0^t c(N(s), s)\,ds$, where a newborn entering at $\tau_i$ receives target $C(\tau_i) + E_i^C$ and never inherits pre-birth crowding pressure.
3. **Stable, thread-invariant, reordering-invariant coupling** across policy arms using `SellkeNoise`.

Meanwhile, `Sellke.jl`'s core API revolves around `Catalyst.ReactionSystem` $\to$ `SellkeProblem` $\to$ compartmental solvers (`SellkeFinalSize`, `SellkeIndividual`, `SellkeHybrid`, `SellkeDiscrete`, `SellkeRTC`, `SellkeOrderStat`). Placing `MarkedPopulationProblem` in `Sellke.Experimental` keeps the hardened compartmental epidemic core untouched while housing all keyed Sellke/integrated-hazard event engines in one package and enabling future marked epidemic models (e.g., continuous antigenic evolution).

## Decision

1. **Namespace & Ownership (`Sellke.Experimental`):**
   - Implement `MarkedPopulationProblem`, individual/event/action records, clock traits, hazard integrators, and solvers in `src/marked_events.jl` and `src/solvers/marked_individual.jl`, exported from `Sellke.Experimental` (alongside existing `LowRankMixing` and `DSASpec` in `src/experimental.jl`).
   - Keep quantitative-genetics domain types (`TraitMark`, environmental trajectories, mating kernels, trait summaries) downstream in `QuantitativeGeneticsSellkeExt`; `Sellke.Experimental` owns only generic marked-event scheduling, clock operations, lineage keying, and generic callback contracts.
   - Preserve 100% backwards compatibility with all existing `SellkeProblem` solvers, lanes `1..15`, and seeded replay test vectors.

2. **`SellkeNoise` Lane Mask Widening & Marked-Process Lanes (`SK-01`):**
   - Widen `SplitSellkeNoise.lane_mask` and `_lanes_to_mask` from `UInt32` (lanes `1:31`) to `UInt64` (lanes `1:63`), preserving `SplitSellkeNoise(sa, ra, sb, rb, mask::Integer)` backwards compatibility.
   - Allocate 8 dedicated non-overlapping lanes (`16..23`) without altering lanes `1..15`:
     - `LANE_MARK_BIRTH = UInt64(16)` — per-parent birth-opportunity thresholds / thinning candidates
     - `LANE_MARK_DEATH_INTRINSIC = UInt64(17)` — per-individual intrinsic-hazard death thresholds
     - `LANE_MARK_DEATH_CROWDING = UInt64(18)` — per-individual shared-crowding death thresholds
     - `LANE_MARK_MUTATION = UInt64(19)` — offspring mutation / continuous mark increments
     - `LANE_MARK_SEGREGATION = UInt64(20)` — Mendelian / segregation draws
     - `LANE_MARK_MATE = UInt64(21)` — mate-choice draws conditioned on sorted eligible pool
     - `LANE_MARK_ENV = UInt64(22)` — stochastic environment draws
     - `LANE_MARK_OBS = UInt64(23)` — survey / observation noise draws
   - Add corresponding `SELLKE_LANE_GROUPS` entries (`:marked`, `:mark_birth`, `:mark_death_intrinsic`, `:mark_death_crowding`, `:mark_mutation`, `:mark_segregation`, `:mark_mate`, `:mark_env`, `:mark_obs`) and include them in `:all`.
   - Add `draw_normal(noise, lane, entity_id, sub_id, step)` using `Distributions.quantile(Normal(), draw_uniform(...))` for signed Gaussian mark increments (leaving `draw_dwell` / `draw_from_dist` non-negative checks untouched).

3. **Collision-Resistant 128-Bit Philox Lineage Keys (`SK-01`):**
   - `pack_entity_id` (`UInt16` class + `UInt48` rank) cannot injectively represent arbitrary-depth genealogical paths `(founder, [k_1, k_2, ...])`.
   - Define `LineageKey(hi::UInt64, lo::UInt64)` mapped directly to Philox `(entity_id = key.hi, sub_id = key.lo)`:
     - Founder `k` (`k >= 1`): `founder_lineage_key(k)` = literal pair `LineageKey(UInt64(0), UInt64(k))` (deterministically disjoint from folded keys with `hi != 0`, and strictly ordered by `k` when comparing founders).
     - `j`-th offspring (`j >= 1`) of parent `p`: `child_lineage_key(p, j)` folds `(p.hi, p.lo, UInt64(j))` through `philox4x64_10` under a fixed domain-separation key, yielding a deterministic, $O(1)$-time, $O(1)$-space, thread-invariant 128-bit key with idealized pairwise collision probability $p_{\text{same}} = 2^{-128} + 2^{-191}$ (same-class pairs) or $p_{\text{mix}} = 2^{-128} + 2^{-192}$ (mixed offspring/action-introduction pairs) and union-bound population collision risk $\le \binom{n}{2} p_{\text{same}}$ (matching the Poisson birthday approximation $1 - e^{-\binom{n}{2} p_{\text{same}}}$ for $n \ll 2^{64}$)—requiring no shared mutable ID map across coupled arms or threads. Automatic action introductions derive keys from `(FNV1a(act.id), occurrence_of_id, intro_ordinal)` so unrelated actions with distinct `id`s do not perturb coupled introduction tapes.
   - Key birth opportunities by `(parent.lineage, opportunity_ordinal)` and child mark/mutation/segregation/mate draws by `(child.lineage, draw_step)`.
   - Optionally record exact lineage paths `(founder_index, Tuple/Vector of local ordinals)` when requested for small oracle diagnostics.
   - Store biological identity in `IndividualRecord{ID, M}` (`id`, `lineage`, `parent1`, `parent2`, `birth_time`, `mark`, `birth_count`, `alive`) and never equate vector storage slot with biological identity. Two-parent events record both `parent1` (primary reproductive parent) and `parent2` (selected from a stable-key-sorted eligible pool) as a pedigree DAG rather than forcing a single-parent transmission tree.

4. **Clock Structure Traits, Ramp Inversion & Dual Solvers (`SK-02`):**
   - Separate clock regimes via explicit traits:
     - `SeparableClock()` — per-parent birth rate/hazard depending only on `(mark, env)` between actions, analytic/piecewise intrinsic hazard, and shared crowding rate/integral depending only on scalar census $N$ and time $t$ (selected automatically for built-in primitives only when `hazard_knots_fn === nothing`). Solved via `MarkedHeapSolver` (min-heaps with versioned lazy invalidation including birth-opportunity ordinals, $O(\log H)$ per heap operation where $H$ is the stored heap size—bounded by $O(N)$ after periodic compaction, though scheduled culls can temporarily leave stale entries—$O(B \log H)$ queue-only capture of a frozen simultaneous tie batch of size $B$ excluding stale cleanup/compaction/callbacks, $O(S_{\text{alloc}} + N)$ deferred bottom-up heapification compaction, $O(K_u)$ user-knot enumeration per step when `hazard_knots_fn` is provided, and scalar shared crowding clock $C(t)$; detached callback snapshots scan allocated slots in $O(S_{\text{alloc}})$ plus mark-copy cost, i.e., $\Omega(B S_{\text{alloc}})$ across $B$ birth opportunities, and canonical mating/cull sorting adds $O(N \log N)$).
     - `GeneralClock()` — arbitrary state-dependent birth/death/mate rates (the safe default for arbitrary user closures and whenever `hazard_knots_fn !== nothing`). Solved via `MarkedScanSolver` (transparent linear-scan reference oracle whose slot traversal is $O(S_{\text{alloc}})$ per step before adding hazard evaluations, $O(K_u)$ user-knot enumeration, and any tied-batch sorting).
   - Provide `QuadraticRampHazard` implementing the completed-square piecewise-linear ramp integral
     $$H_i(t, t + u) = (b - r) u + \frac{u}{24w}\left[12\left(x - \frac{vu}{2}\right)^2 + (vu)^2\right]$$
     split at active optimum slope breakpoints via $O(\log K + K_{\text{active}})$ indexed traversal ($K$ knots, with cached `has_value_lo` flag), inverted in $O(1)$ per segment via compensated 106-bit relative arithmetic on constant segments and extended-exponent Newton + ordered-bit bisection with adaptive-precision `BigFloat` + symmetric exact `Rational{BigInt}` boundary tie-breaking for multi-segment, shifted-scale, near-endpoint, and near-stationary regimes (plus 64-step IEEE ordered-bit bisection over evaluated integrals for arbitrary user-supplied monotone `intrinsic_hazard`, `birth_hazard`, and `crowding_integral` callables). Validate $b \ge \max(r, 0)$ across active epochs.
   - Provide `supports(problem, algorithm, equivalence)` certifying `SellkeNoise` and `SplitSellkeNoise` (revalidating founder `id` and `lineage` uniqueness, detaching `prob.environment` before calling `hazard_knots_fn`, rejecting uncertified tapes such as `DeterministicSellkeNoise` / `QMCSellkeNoise` for stochastic coupling, rejecting abstract `ID` types, rejecting callables lacking native compensated relative-time support on sub-ULP intervals within the active epoch, and rejecting `MarkedHeapSolver` on `GeneralClock` problems).
   - **Tie-breaking & absorbing-zero semantics:** At any scheduled time $t$: (1) pre-action census if $t \in \text{saveat}$, (2) scheduled actions in declared order (invalidating affected cached clocks and carrying unused threshold residuals), (3) frozen simultaneous stochastic batches (captured once within $[t_{\min}, \min(t_{\min} + \text{tie\_tol}, t_h)]$ without admitting newly scheduled future opportunities, executed in canonical `(LineageKey, rank)` order while skipping any member killed earlier in the batch), (4) post-action census. Zero abundance is absorbing when no future scheduled action can add individuals; if future actions exist (e.g., reintroduction), advance through them while preserving `first_extinction_time`. `saveat` never redraws noise or alters event timing.

## Consequences

- **Positive:** Zero disruption to the hardened compartmental `SellkeProblem` core; $O(1)$ thread-invariant arbitrary-depth lineage coupling with $\le \binom{n}{2}(2^{-128} + 2^{-191})$ union-bound collision risk; $O(\log K + K_{\text{active}})$ piecewise-linear moving-optimum hazard evaluation and inversion; clean scan-vs-heap differential testing; directly reusable by both `QuantitativeGenetics.jl` and future marked epidemic models.
- **Trade-off:** `MarkedPopulationProblem` remains explicitly namespaced under `Sellke.Experimental` until downstream `QuantitativeGeneticsSellkeExt` integration and real-world pedigree workloads validate its public API stability.

## Related Notes

- [ADR-004: Philox4x64 Keyed Quantile Noise Tape (`SellkeNoise`)](adr-004-quantile-noise-tape.md)
- [ADR-007: Continuous-Hazard Inversion via Calendar-Time Reference, `CHV`, Thinning & Quadrature](adr-007-chv-and-pdmp.md)
- [ADR-008: Multi-Oracle Verification Strategy](adr-008-verification-strategy.md)
