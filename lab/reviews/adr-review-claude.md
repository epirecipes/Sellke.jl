# Critical review: Sellke.jl ADR-001 to ADR-008

**Bottom line.** The mathematics is mostly sound, and several earlier bugs are now fixed: the L1.7 sink handling, the exponential-equivalence parameterization, and the ABC interval-mass weighting. Five problems still block Milestone 0:

- **The Philox key layout does not fit Philox4x32.**
- **The Markovian surrogate is defined in a way that needlessly breaks R₀.**
- **The "pathwise identity" gate is fragile under floating-point arithmetic.**
- **Several Catalyst/MTK API claims are unverified in a "frozen" ADR.**
- **The v0.1 trajectory engine is never chosen**, while ADR-008 needs a specific one.

Scope is still too wide for v0.1: 7 engines, 4 inverters, 3 authoring tiers, plus network/household, ABC, trees and bridges.

---

## 1. Mathematical and statistical soundness

### Sellke / Rényi (ADR-002, ADR-004)

- **The Rényi restriction is too strict for `:counts`.**
  - A species-independent competing exit (vaccination, death) removes a susceptible that is independent of the thresholds. That individual is uniformly random among the unreached ones.
  - By memorylessness, the residual thresholds above the current pressure stay iid Exp(1).
  - So decrementing `n` and continuing the lazy stream gives the correct **count law**. What breaks is the `:labelled` and `:coupled` identity with `SellkeIndividual`.
  - ADR-002 should restrict `SellkeOrderStat` by *contract* (ADR-005), not by model class.
- **Single-type `beta_interval` has a closed form, so bisection is unnecessary.**
  - With ordered thresholds Q₍ₖ₎ and cumulative pressure Sₖ = Σ_{i≤k+m} Iᵢ, Z(β) ≥ z holds iff β ≥ L_z := max_{k<z} N·Q₍ₖ₊₁₎/Sₖ.
  - Therefore {β : Z = z} = [L_z, L_{z+1}), with the endpoint inclusion set by the `<=` convention.
  - Use this as the implementation and as the test oracle. Keep bisection for multitype only; monotonicity there comes from the least fixed point of a monotone map, which is correct.
- **The ABC weighting is correct and slightly undersold.**
  - With exact matching on discrete z, sampling a tape, drawing β ~ π|A, and weighting by Π(A) targets the exact posterior.
  - The mean of Π(A) is an unbiased evidence estimate.
  - Call it exact likelihood-free / Rao–Blackwellised, not ABC. Document that weight degeneracy appears when Π(A) is small.
- **Rank-keyed dwell draws are what make Level-1/Level-2 identity and β-monotonicity hold.**
  - Infectious periods must be keyed by *infection rank* in the homogeneous case and by agent_id in the heterogeneous case. They must never be keyed by event time or by heap order.
  - ADR-004 §2 implies this but does not state it.

### Competing risks vs branching (ADR-003)

- **The exponential equivalence is correct**: total rate Exp(Σq) and pₖ = qₖ/Σq.
- **The `[misc]` multi-exit rule is underspecified.** "BranchingSojourn with total-rate mean" does not say:
  - whether the routing pₖ comes from the Catalyst rate constants;
  - whether the shared dwell's mean is taken from the misc spec or forced to 1/Σkₖ;
  - what happens if the per-reaction misc specs disagree. This should be an error.
- **The composite "`@branch` plus an external competing exit" has no definition.** It needs:
  - whether the branch mark is drawn at entry, and therefore consumed even if death wins (this matters for trees and labelled output);
  - its initial-condition law, which ADR-006 omits.
- **The driven grouping criterion ("species-dependent") is a proxy for "infection".**
  - A density-dependent death (e.g. μ·N·S) would join the infection group.
  - The β-dependent cause mark then couples infection to death, which is exactly what the grouping was meant to prevent.
  - Group by declared or kernel-derived role, and require rank-1 routing (L1.5) only within the infection group.

### Markovian surrogate (ADR-001 §3)

**This is avoidable error.** "Reciprocal-mean" rates (rateₖ = 1/E[τₖ]) give the wrong routing under CompetingRisks. Use a moment-and-routing-matched surrogate instead:

| Exit mechanism | Surrogate rates |
|---|---|
| Single exit | q = 1/E[D] |
| BranchingSojourn | qₖ = pₖ / Σⱼ pⱼE[Dⱼ] |
| CompetingRisks | qₖ = πₖ/E[min τ], with πₖ = ∫ fₖ ∏_{j≠k} F̄ⱼ (computed by quadrature at compile time) |

- NGM entries for a linear infection subsystem depend only on embedded routing probabilities and mean sojourns.
- So this surrogate reproduces R₀ exactly, including with competing mortality, whenever infectivity is constant within each compartment. It also reproduces the deterministic final size.
- Only the growth rate r, and models with age-dependent infectivity, differ.
- The current disclaimer gives up a guarantee that is available at no extra cost.

### Classification (ADR-005)

- **"Pure structural" is inaccurate.**
  - κ ≥ 0 (L1.4), positive-support reachability (L1.7) and zero-pruning all depend on `pvals`.
  - Split classification into a structural pass and a parametric pass. This is also what §3 (revalidation on `remake`) already requires.
- **L1.4 needs a concrete symbolic procedure.**
  - Steps: compute h = a_r/x_a; prove that ∂²h/∂xᵢ∂xⱼ ≡ 0, that ∂h/∂t ≡ 0, that h|ₓ₌₀ ≡ 0, and that ∂h/∂x_d ≡ 0 for d ∈ D.
  - L1.5 is then "all 2×2 minors of K_a are symbolically zero."
  - Classification must use `jumpratelaw`, not `oderatelaw`, for consistency with ADR-001.
- **"Declared normalizers" must be *proved* conserved.** Check that the normalizer is a conservation law of `netstoichmat` (e.g. via Catalyst's `conservationlaws`), not just accepted as declared.
- **L1.6's finite-mean requirement is stronger than least closure needs.** Least closure needs only a.s.-finite total pressure. Keep finite mean, but say it is there for the surrogate and `:equilibrium`.
- **ADR-001's `only_use_rate` rejection probes x ∈ {0,…,3}.** That contradicts ADR-005's proof-or-fallback rule. The rule should be: prove that the propensity vanishes whenever x_src < stoich, or else reject.
- **Two items read as scope creep:** the "shed-species extension" (L1.1) and the purpose of `classic`. Define them or cut them.

### Initial conditions (ADR-006)

- **The branch reweighting is correct**: pₖF̄ₖ(a) at known age, and pₖE[Dₖ] with residual density F̄ₖ/E[Dₖ] at equilibrium.
- **The CompetingRisks case is simpler than stated.**
  - With independent latent times, {min > a} = ∩{τₖ > a}, so the conditional residuals are **independent** τₖ − a | τₖ > a.
  - At equilibrium, draw the age from ∝ ∏F̄ₖ(a), then draw the residuals independently.
  - There is no genuinely "joint" sampler to build.
- **`:equilibrium` is the wrong default target for epidemics.**
  - An ongoing outbreak is not stationary. Under exponential growth at rate r, the age density is ∝ e^{−ra}F̄(a) (Euler–Lotka).
  - Add `:growth(r)` or a user-supplied age density, and rename the trade-off note ("stationary initialization" for outbreaks is a misnomer).
- **`:fresh` with many initial occupants creates synchronized-cohort artifacts.** Document this.

### Hazard inversion (ADR-007)

- **The CHV form is correct**: dt/ds = 1/λ, ẋ_c = F/λ, s ∈ [0, Δ].
  - With phantom ε > 0 and λ ≡ 0 thereafter, null events continue indefinitely. A horizon cutoff is mandatory, not optional.
- **Thinning cannot "fail explicitly" on every bound violation.** Violations are only detectable at evaluated candidate points. Reword this.
- **`QuadratureInversion` is valid only when there is no continuous state x_c.** Between jumps, λ must be a function of (x_d, t) only. State this restriction.
- **Phantom-lane coupling language is moot.** CHV is already rejected for `:coupled`, so keep only the replay-determinism claim.

### Verification statistics (ADR-008)

- **The Ball (1986) triangular system** is ill-conditioned; 1024-bit precision is reasonable.
  - For Gamma with integer shape and rational parameters, the Laplace transform is rational, so use exact `Rational{BigInt}`.
  - For Dirac, keep BigFloat and cross-check against the DP oracle at small N.
- **Missing oracle with high value: Erlang / phase-type chains.**
  - Gamma with integer shape, run as a BranchingSojourn or CompetingRisks of Erlangs, is *exactly* a CTMC.
  - The dense-CTMC oracle can then validate non-exponential **trajectory** laws at M2, not just final sizes.
- **Missing network oracle**: exact dense CTMC on 2^N states for N ≤ 10 graphs.

---

## 2. Catalyst / MTK / SciML ecosystem accuracy and risks

Treat every item below as **unverified until checked in M0**.

- **Version identity.**
  - The filename says `catalyst-v16`; the text says "17.1.0 at design freeze."
  - Neither the release nor the `ModelingToolkitBase` backing can be confirmed from these documents.
  - A "frozen" ADR should not embed an unresolved version fact. Freeze the *policy* and record the resolved tuple in a lockfile/compat entry.
- **`Catalyst.get_combinatoric_ratelaws` is not exported** (namespace-qualified).
  - The JumpProblem parity test inspects generated `MassActionJump` and custom-rate jump internals, which are not public either.
  - Both contradict "zero dependence on private internals." Reword to "isolated in a versioned adapter module with parity tests."
- **`setmetadata` on systems** (`ModelingToolkitBase.setmetadata`):
  - The API's existence and its survival through `complete`, `flatten`, `compose`, `extend`, `remake` and `structural_simplify` (or its successor) are the backbone of tiers 1–2.
  - ADR-001 defers these tests to M2. They should be an **M0 spike**, with a fallback: an out-of-band `SellkeMetadata` keyed by reaction identity, or a wrapper type.
- **`hasmisc` / `getmisc`** match Catalyst's reaction-metadata API as of v14+.
  - `[misc]` cannot carry symbolic parameters. Combined with ADR-005's revalidation, a misc-specified model cannot be swept via `remake` on dwell parameters. Document this.
- **`only_use_rate` (`=>`) in `jumpratelaw`** is handled by Catalyst. A positive propensity at zero source count is a *model* error that would also produce negative counts in Catalyst itself, so reject it for all engines, not only for lifts.
- **PDMP.jl naming.**
  - `PiecewiseDeterministicMarkovProcesses.jl` uses `F!(ẋ, xc, xd, p, t)`, `R(rate, xc, xd, p, t, issum)` and `Delta!(...)`, not `dxdt!`, `rate!`, `affect!`. Verify against the pinned version.
  - "Adopt PDMP.jl's state split inside SellkeHybrid" conflicts with it being a weakdep. Mirror the layout in Sellke's own types and use PDMP.jl only as an optional backend.
  - PDMP.jl's maintenance cadence is a risk. Do not let a core engine depend on it.
- **JumpProcesses already implements much of this.**
  - `VariableRateJump` with continuous callbacks is the calendar-time reference.
  - `Coevolve` implements bounded thinning (`urate`, `lrate`, `rateinterval`).
  - Use both as cross-oracles even if Sellke keeps its own keyed-noise implementations.
- **Weakdeps.** Depend on `OrdinaryDiffEqTsit5` (or `OrdinaryDiffEqCore`) sublibraries rather than full `OrdinaryDiffEq`. Default `ode_alg = nothing`, resolved by an extension method.
- **Julia floor.** "1.10+" must follow whatever the resolved Catalyst and ModelingToolkitBase require. Do not assert it independently.
- **Citations.** "Bootsma & van Boven 2026" could not be verified here. Confirm the reference before freezing.

---

## 3. Internal consistency, contradictions and scope

| # | Conflict | Where |
|---|---|---|
| C1 | **Philox layout overflow.** Fields total 64+32+8+32+32+32 = **200 bits**, but Philox4x32 offers a 64-bit key plus a 128-bit counter = 192 bits. "Collision-free" is false as specified. | ADR-004 §1 |
| C2 | v0.1 has "one trajectory engine," never named. The M2 gate requires heterogeneous replay (`LANE_Q_IND`), which needs `SellkeIndividual`. | ADR-002 vs ADR-008 |
| C3 | Precedence (kwargs > macro > misc) silently resolves cases where the two tiers define *different* laws (CompetingRisks vs BranchingSojourn). | ADR-001 vs ADR-003 |
| C4 | Grid-probe rejection vs proof-or-fallback. | ADR-001 §4 vs ADR-005 |
| C5 | "Pure structural" vs `pvals`-dependent classification. | ADR-005 |
| C6 | `T11` lies inside the M1 "T1–T20" corpus but is also scheduled as an M3 feature. Clarify as "classify-only at M1." | ADR-008 |
| C7 | The ABC weighting test sits in the "deterministic, zero-flakiness" layer but is Monte Carlo. Move it to layer 3, or test deterministically against exact enumeration at small N. | ADR-008 |
| C8 | "Exact pathwise identity": least closure compares Q against β/N·ΣIᵢ, while the trajectory engine compares against an incrementally accumulated Λ(t). Different summation order means ulp-level boundary flips. The same applies to the time-scaling t/c test. | ADR-004 §2, ADR-008 M1/M2 |
| C9 | The `SellkeOrderStat` restriction is by model class, but ADR-005 dispatches by contract. | ADR-002 vs ADR-005 |
| C10 | Initial conditions for the composite (branch + external exit) are undefined. | ADR-003 vs ADR-006 |
| C11 | Stale names: `adr-002-dual-wellmixed-engines` describes six to seven engines; `adr-001-catalyst-v16`. | filenames |
| C12 | `assumed` and `runtime_checked` proof statuses are not tied to which contracts may accept them, which risks a back door around "never certify by probing." | ADR-005 §4 |
| C13 | Periodic rebasing in `SellkeIndividual` changes floating-point results unless its schedule is deterministic (event-count-based, not adaptive). This affects replay. | ADR-002 / ADR-004 |

**Remaining scope creep:**

- engines: `OrderStat`, `Network` + households, `Hybrid`/`Renewal`;
- inversion backends: CHV + Quadrature on top of the calendar reference;
- authoring: the `[misc]` tier;
- extras: shed-species entry, `TransmissionTree`, and the ReproductiveNumbers/Phylodynamics bridges.

None is needed to validate the v0.1 claim of exact Sellke non-Markovian final size plus a trajectory engine under shared noise.

---

## 4. Prioritized recommendations

### Must-Fix before Milestone 0

1. **Fix the noise key layout.**
   - Switch to Philox4x64 (128-bit key, 256-bit counter), or shrink the fields to fit 192 bits.
   - Specify: block→word→variate mapping; 53-bit open-interval uniforms (e.g. `((w>>11)+0.5)·2⁻⁵³`); `step` semantics per block.
   - Golden vectors should come from the Random123 reference KATs, ideally with a small in-house Philox implementation to avoid per-draw RNG-object allocation.
2. **Run an M0 spike on metadata survival** (`setmetadata` through complete/flatten/compose/extend/remake), with a committed fallback design. Record the *resolved* version tuple and drop version numbers from the frozen text.
3. **Name the v0.1 trajectory engine: `SellkeIndividual`.**
   - In the homogeneous case it consumes `LANE_Q_ORD` plus a permutation lane.
   - Demote `SellkeOrderStat` to a post-v0.1 `:counts`-contract optimization (C2, C9).
4. **Replace reciprocal-mean surrogates** with the routing-and-mean-matched rates from §1. Update the R₀ disclaimer to cover only age-dependent infectivity and dynamics (r).
5. **Make mixed specification an error.** Specifying the same compartment's exits via more than one tier with differing semantics should fail rather than resolve by precedence (C3). Specify the `[misc]` multi-exit law fully.
6. **Unify the rejection rule**: `only_use_rate` vanishing and L1.4/L1.5 use the symbolic proof procedure from §1, and probes are diagnostic only (C4). Split classification into structural and parametric passes (C5).

### Should-Fix (before the milestone that uses it)

7. **(pre-M2)** Define the identity contract under floating point:
   - compute pressure in one canonical form shared by both engines, *or*
   - assert identity except on a pre-declared ε-margin set, verified against BigFloat replay.
   
   Apply the same treatment to the t/c scaling test (C8).
8. **(pre-M2)** Key dwell draws by infection rank or agent_id explicitly. Implement the closed-form single-type `beta_interval`.
9. **(pre-M2)** Add Erlang/phase-type CTMC oracles for non-exponential trajectory and final-size laws. Use exact rationals in Ball (1986) where possible.
10. **(pre-M2)** Map dwell quantiles via `invlogccdf(d, -E)` to avoid upper-tail cancellation in `quantile(d, U)`.
11. **(ADR-003)** Redefine driven grouping by infection role rather than species-dependence. Specify when the composite branch mark is drawn.
12. **(ADR-006)**
    - Add `:growth(r)` or a supplied age density for outbreaks.
    - Simplify CompetingRisks initialization to independent conditional residuals.
    - Cover the composite branch + external exit case.
13. **(ADR-007)**
    - Make the JumpProcesses `VariableRateJump` / `Coevolve` cross-oracles.
    - Correct the PDMP.jl API names.
    - Restrict `QuadratureInversion` to x_c-free hazards.
    - Reword the thinning-violation guarantee.
    - Defer CHV and Quadrature until after the calendar reference has shipped.
14. Fix C6, C7, C11 and C12. Tie the `assumed` status to explicit user opt-in, and make it unacceptable for `:coupled` and Level-1 claims.

### Nice-to-Have

15. Defer the `[misc]` tier, `SellkeNetwork`, shed-species entry and the bridges to post-v0.1.
16. Give rebasing a deterministic, event-count schedule (C13). Report rebasing epochs in the solution.
17. Add a small-graph (N ≤ 10) exact CTMC oracle before `SellkeNetwork` lands.
18. Publish the evidence estimate (mean Π(A)) and effective sample size from the coupled-ABC routine.
19. Verify or replace the Bootsma & van Boven (2026) citation.
