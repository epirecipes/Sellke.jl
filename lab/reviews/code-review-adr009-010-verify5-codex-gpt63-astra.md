# Sellke.jl — Pass 5 verification audit

**Commit:** `42f22b57bc1783a22c119681fed3c8becbb3e61b`  
**Baseline:** `fce98e0`  
**Verdict: NEEDS FIXES**

## 1. Executive summary

The remediation substantially improves the solver implementation, particularly frozen batch handling, heap compaction, compensated historical timestamps, and integrated-hazard inversion. However, independent Julia probes reproduced **17 remaining findings**, including an exact Scan/Heap discrepancy with ordinary parameters.

| Severity | Count |
|---|---:|
| Critical | 1 |
| High | 6 |
| Medium | 6 |
| Low | 2 |
| Doc | 2 |
| **Total** | **17** |

### Pass 4 disposition

| Status | Count |
|---|---:|
| FIXED | 13 |
| PARTIAL | 10 |
| OPEN | 0 |
| **Total** | **23** |

The most important remaining defects are:

- **Z01:** Scan records a birth that Heap suppresses at an environment-changing action, with both zero and positive tie tolerances.
- **Z02:** Equivalent constant and quadratic hazards produce different biological outcomes at an exact simultaneous birth/death tie.
- **Z03:** Redundant knots and no-op actions can still suppress mathematically exact endpoint events.
- **Z04:** GeneralClock can throw a `FieldError` at a terminal knot or terminal action.
- **Z08:** Default Newick export can omit an extant child at a completed `MaxIters` horizon.
- **Z10:** Numerically equivalent Catalyst reactions can still produce argument-order-dependent composition.

All numerical counterexamples below use ordinary scientific parameter scales. No finding depends on extreme floating-point limits, subnormal quantities, overflow, underflow, or extreme exponent separation.

### Executed Julia verification

I used `/Users/sdwfrost/.juliaup/bin/julia --project=.` with Julia **1.13.4**, existing compiled modules, and startup files disabled.

| Verification | Result |
|---|---|
| `test_adr009_010_audit_regressions.jl` | 263/263 PASS |
| `test_marked_individual.jl` | 1,789/1,789 PASS |
| `test_remaster_lineage.jl` | 452/452 PASS |
| `test_dsl.jl`, `test_dsl_v2.jl`, `test_individual.jl`, `test_noise.jl` | 2,003/2,003 PASS |
| **Combined seven-file regression suite** | **4,507/4,507 PASS** |
| Independent 96-case solver/clock sweep | 96/96 Scan–Heap and Scan–General matches |
| Independent quadratic cubic-root checks | 27/27 PASS |
| Frozen 186-founder batch and compaction fixture | Correct execution and surviving birth count |
| Historical introductions, removals, events-only and pedigree-only reconstruction | PASS on ordinary completed histories |
| Incomplete simultaneous `MaxIters` guard | PASS in both engines |
| Targeted adversarial ordinary-scale probes | Confirmed findings below |

The 96-case sweep varied noise seeds, census timing, event limits, and tie tolerances, with culls, introductions, redundant knots, terminal actions, slot reuse, and all three clock channels. It compared event streams, population records, lifecycle timestamps, pedigree edges, return codes, and completed Newick exports.

The passing suite confirms the logged regression count. It does not establish universal pathwise parity.

**Read-only compliance:** The audited HEAD was verified, the seven previously certified files were unchanged between the commits, and the scoped tracked files remained unchanged. No repository files were created, edited, deleted, or staged. No pre-existing untracked review files were accessed.

---

## 2. Verification matrix for Y01–Y23

| ID | Status | Verification |
|---|---|---|
| Y01 | **FIXED** | Scalar save-grid construction switches to `BigInt` and exact rational index arithmetic when successive grid values coincide. Ordinary grids verified. Extreme-step stress is outside this audit's reporting scope. |
| Y02 | **PARTIAL** | Relative inversion avoids the former absolute-time round trip, but its fast path still discards the low component of the relative root. Exact biological ordering remains incorrect. Z01–Z02. |
| Y03 | **FIXED** | Analytic upper bounds, geometric bracketing, and safeguarded iteration are implemented. Independent ordinary-scale cubic inversions passed. Extreme-slope convergence is outside scope. |
| Y04 | **FIXED** | Local sub-epoch rebasing and heap shifting are implemented for collapsed positive waits. No ordinary-scale reproduction of the original collapse remained. |
| Y05 | **FIXED** | Opportunity ordinals, clearing captured flags, and deferred compaction address resurrection. The original 186-founder reproduction passed. A test-specific coverage limitation remains in Z15. |
| Y06 | **PARTIAL** | Original separable terminal birth reproductions pass. GeneralClock terminal handling and action residual parity remain defective. Z01, Z04. |
| Y07 | **PARTIAL** | Original built-in redundant-knot examples pass. Constant user rate callbacks and unchanged integrated hazards across actions still lose endpoint events. Z03. |
| Y08 | **PARTIAL** | Initial and dynamic user-knot partitions are checked. Custom hazard subtypes evade the check, and inactive future knots cause false rejection. Z11–Z12. |
| Y09 | **FIXED** | Direct trait-relative displacement and cancellation escalation are implemented. Ordinary stationary and displacement calculations were consistent. |
| Y10 | **FIXED** | Adaptive precision replaces the fixed-precision assumption. The original extreme-exponent aspect is outside scope. |
| Y11 | **FIXED** | Rational ramp endpoint construction and compensated hold values are implemented. No ordinary-scale hold defect was established. |
| Y12 | **FIXED** | Symmetric rational endpoint comparison is implemented on the ordinary relative path. The remaining fast-root ordering problem is separately identified under Y02. |
| Y13 | **FIXED** | Authoritative compensated removal timestamps supersede rounded removal records when lifecycle history is saved. |
| Y14 | **FIXED** | Epoch-origin-preserving timestamps are retained for saved births, introductions, removals, and branch-length calculations. |
| Y15 | **PARTIAL** | The compensated default horizon works with recorded lifecycle history. Without either saving option, a completed living child can still disappear. Z08. |
| Y16 | **PARTIAL** | The specific terminal `birth_rate` callback regression passes. GeneralClock can still evaluate an integrated birth clock without its environment at the terminal knot. Z04. |
| Y17 | **PARTIAL** | Directly mutable vector marks are detached. Immutable containers holding mutable data still expose authoritative state. Environment and cross-callback isolation also remain incomplete. Z05–Z07. |
| Y18 | **FIXED** | Identical annotated reaction duplicates are pruned on both single-metadata return paths. The original mixed-component cases pass in both orders. |
| Y19 | **PARTIAL** | Identical textual signatures are rejected symmetrically. Numerically equivalent Catalyst reactions with different textual representations bypass detection. Z10. |
| Y20 | **FIXED** | Metadata-free composition returns early, and genuine fractional stoichiometries compose successfully in both ordinary mixed-component orders tested. |
| Y21 | **FIXED** | The replacement compaction fixture genuinely reaches the rebuilding threshold. The deep-chain test verifies complete label membership and multiplicity. Z15 concerns the separate frozen-batch regression. |
| Y22 | **PARTIAL** | Cached optimum precision flags, allocated-slot compaction bounds, and queue-only batch qualifications are correct improvements. Remaining solver-level complexity qualifications are needed. Z16. |
| Y23 | **PARTIAL** | The logged test count was independently reproduced. Several broader documentation and remediation claims still exceed the observed behavior. Z16–Z17. |

---

## 3. New or remaining findings

### Reproduction conventions

The following shared Julia setup applies to the snippets throughout this report.

```julia
using Sellke, Sellke.Experimental, SciMLBase, Catalyst

const X = Sellke.Experimental
noise = SellkeNoise(1, 1)

E(lane, i=1, j=1) =
    draw_exp(noise, lane, founder_lineage_key(i), j)

B = E(LANE_MARK_BIRTH)
D = E(LANE_MARK_DEATH_INTRINSIC)
C = E(LANE_MARK_DEATH_CROWDING)

Q(b) = QuadraticRampHazard(
    b=b, r=0.0, w=1.0, optimum=ramp_hold_optimum()
)

f(m=0.0) = IndividualRecord(1, founder_lineage_key(1), m)

P(; m=0.0, kw...) = MarkedPopulationProblem(;
    initial_individuals=[f(m)],
    tspan=(0.0, 1.0),
    offspring_mark=(args...) -> 0.0,
    noise=noise,
    kw...
)

both = (MarkedScanSolver(), MarkedHeapSolver())
```

The relevant deterministic thresholds are:

| Threshold | Value |
|---|---:|
| `B` | 0.7413478623407801 |
| `D` | 1.602561400444967 |
| `C` | 2.04352041392065 |

File abbreviations used below:

- **ME** — `src/marked_events.jl`
- **MI** — `src/solvers/marked_individual.jl`
- **MD** — `src/metadata.jl`
- **DSL** — `src/dsl.jl`
- **TEST** — `test/test_adr009_010_audit_regressions.jl`
- **VG** — `vignettes/30_marked_populations_and_remaster_lineages.qmd`
- **ADR** — `lab/wiki/decisions/adr-009-marked-population-events.md`
- **LOG** — `lab/wiki/log.md`

### A. Critical solver parity failure

#### Z01 — Critical — Heap discards an exactly exhausted birth at an environment-changing action

**ME:1481–1494; MI:1428–1449, 1583–1592, 2679–2696, 2831–2840**

**Related:** Y02, Y06, Y07.

```julia
z = 4E(LANE_MARK_BIRTH, 25)

p = P(
    initial_individuals=[founder_individual(25, z)],
    birth_hazard=QuadraticRampHazard(b=0.0, r=0.0, w=z),
    environment=(optimum=ramp_hold_optimum(),),
    offspring_mark=(args...) -> z,
    actions=[
        MarkedAction(0.5, c -> set_environment!(
            c, (optimum=ramp_hold_optimum(initial=z),)
        ))
    ]
)

for tol in (0.0, 0.01)
    for alg in (MarkedScanSolver(tie_tol=tol),
                MarkedHeapSolver(tie_tol=tol))
        s = solve(p, alg; save_events=true,
                  saveat=0.5, census_timing=:post_action)
        @show alg s.n [(e.kind, e.time) for e in s.events]
    end
end
```

**Observed:**

| `tie_tol` | Solver | Population | Event sequence |
|---:|---|---|---|
| 0 | Scan | `[1,2,2]` | action, birth |
| 0 | Heap | `[1,1,1]` | action |
| 0.01 | Scan | `[1,2,2]` | action, birth |
| 0.01 | Heap | `[1,1,1]` | action |

Both events in the Scan result occur at `0.5`.

The founder has \(z=3.204766095179484\). Before the action, its birth intensity is

\[
h=\frac{z^2}{2z}=\frac z2.
\]

Consequently,

\[
H(0,0.5)=\frac z4=E_{\mathrm{birth}}.
\]

The birth clock is exactly exhausted when the action changes the optimum and reduces future intensity to zero.

The relative fast inversion returns:

```julia
(true, 0.5000000000000001, 0.0)
```

Reintegrating to the action returns exactly:

```julia
(0.801191523794871, 0.0)
```

The engines then disagree on zero residual treatment. Scan preserves zero at MI:1441–1447. Heap replaces zero with a positive residual at MI:2692–2694 because its condition includes equality.

**Recommended fix:** Share a single residual-update implementation between both engines. Reconcile the deadline and integrated-exposure calculation before classifying an exhausted threshold, and never turn a certified zero residual into a positive wait.

---

### B. High-severity mathematical, solver, and isolation failures

#### Z02 — High — Equivalent quadratic and constant clocks break exact simultaneous ordering

**ME:549–557, 585–606, 1465–1513; MI:311–325, 1130–1136, 1188–1197, 2528–2562**

**Related:** Y02.

```julia
b = E(LANE_MARK_BIRTH, 10)
d = E(LANE_MARK_DEATH_INTRINSIC, 10)

@assert fma(3.0, b, -3b) == 0.0
@assert fma(3.0, d, -3d) == 0.0

for h in (Q(3b), ConstantHazard(3b)), alg in both
    p = P(
        initial_individuals=[founder_individual(10, 0.0)],
        birth_hazard=h,
        intrinsic_hazard=ConstantHazard(3d)
    )
    s = solve(p, alg; save_events=true)
    @show typeof(h) alg [e.kind for e in s.events]
end
```

Both multiplications by three are exact for these thresholds. The two deadlines are mathematically identical:

\[
t_b=\frac{b}{3b}=\frac13
=\frac{d}{3d}=t_d.
\]

The specified tie rank gives intrinsic death priority.

**Observed in both solvers:**

| Birth representation | Events |
|---|---|
| `ConstantHazard(3b)` | `[:death_intrinsic]` |
| `Q(3b)` | `[:birth, :death_intrinsic, :death_intrinsic]` |

The quadratic path inserts the rounded Float64 quotient into its compensated timestamp with a zero low component. The constant path computes a compensated quotient. Their deadline comparison therefore interprets a mathematical tie as an earlier birth.

The same problem affects historical extancy:

```julia
for h in (Q(5.0), ConstantHazard(5.0))
    s = solve(P(intrinsic_hazard=h);
              save_pedigree=true, saveat=[D/5],
              census_timing=:post_action)

    @show s.n to_newick(s; t_end=D/5, extant_only=true)
end
```

The quadratic version returns `[0]` and `"();"`; the constant version returns `[1]` and `"(ind_1:0.3205122800889934);"`.

Since `fma(5.0, D/5, -D) < 0`, the threshold has not yet been reached at that representable query time.

**Recommended fix:** Retain a compensated relative root for the quadratic fast path. Constant quadratic segments should use the same certified quotient and exposure machinery as their constant-hazard equivalents. Refine uncertain competing deadlines before applying the canonical tie order.

---

#### Z03 — High — Redundant knots and no-op actions still suppress endpoint events

**ME:532–546, 598–606, 1420–1440; MI:485–505, 516–529, 585–592, 1314–1342, 1354–1371, 1455–1472, 2582–2609, 2699–2714**

**Related:** Y07.

The original regression cases now pass. Equivalent ordinary rate callbacks still fail.

```julia
for model in (
    (birth_rate=(r,s,t) -> B,),
    (crowding_rate=(s,t) -> C,)
)
    for ks in ((), (0.17,), (0.01,))
        p = P(; model..., hazard_knots_fn=e -> ks,
              clock_structure=SeparableClock())

        @show keys(model) ks [solve(p,a).n_events for a in both]
    end
end
```

**Observed:**

| Constant intensity | No knots | Knot `0.17` | Knot `0.01` |
|---|---:|---:|---:|
| Birth rate `B` | 1 | **0** | 1 |
| Crowding rate `C` | 1 | 1 | **0** |

Both engines agree on the incorrect results. GeneralClock reproduces the respective missing events as well.

These callbacks return constant scalars. They perform no integration or floating-point subtraction themselves. The residual discrepancy originates in the solver.

There is also a built-in-only reproduction:

```julia
for model in (
    (intrinsic_hazard=Q(D),),
    (crowding_integral=ConstantHazard(C),)
)
    for acts in (MarkedAction[],
                 [MarkedAction(0.01, c -> nothing)])
        p = P(; model..., actions=acts)
        @show keys(model) [solve(p,a).n_events for a in both]
    end
end
```

| Model | No action | No-op action |
|---|---:|---:|
| Quadratic intrinsic hazard | 1 | **0** |
| Constant integrated crowding | 1 | **0** |

The constant crowding failure also occurs with `invalidates=:none`.

In all four examples, cumulative exposure at `1.0` equals the threshold exactly. A mathematically redundant partition must preserve the event.

**Recommended fix:** Preserve invariant clock references across unchanged epochs, including unchanged scalar intensity values. Use an independently certified accumulated-exposure comparison when the final residual is ambiguous. Avoid an unconditional numerical tolerance that could invent genuinely insufficient crossings.

---

#### Z04 — High — GeneralClock loses the environment at terminal knots and actions

**ME:1196–1204, 1457–1462, 1896–1902; MI:1103–1109, 1191–1197, 1349–1402, 1644–1661**

**Related:** Y06, Y16.

```julia
for mode in (:plain, :knot, :action)
    p = P(
        birth_hazard=QuadraticRampHazard(
            b=0.0, r=0.0, w=1.0
        ),
        environment=(optimum=ramp_hold_optimum(),),
        hazard_knots_fn=e -> mode == :knot ? (1.0,) : (),
        actions=mode == :action ?
            [MarkedAction(1.0, c -> nothing;
                          invalidates=:none)] :
            MarkedAction[]
    )

    try
        @show mode solve(p).n
    catch err
        @show mode err
    end
end
```

**Observed:**

| Case | Result |
|---|---|
| Plain | `[1,1]` |
| Terminal knot | `FieldError: type Nothing has no field optimum` |
| Terminal action | Same `FieldError` |

The supplied knot callback selects GeneralClock automatically.

After consuming the terminal breakpoint, `has_future_time` is false, so `state_cur` is `nothing`. The GeneralClock reference-based birth path nevertheless reinverts from the previous reference time. It consequently calls `_resolve_quad_params` with `nothing` as the environment.

The model has zero birth intensity throughout and should complete without any stochastic event.

**Recommended fix:** At the terminal instant, process exhausted deadlines using the already-established current-epoch state. Avoid reevaluating a positive-duration reference interval with an absent snapshot.

---

#### Z05 — High — Immutable mark containers can expose mutable authoritative data

**ME:813–815, 1426–1427, 1461–1462, 1763–1764, 1784–1785; MI:735–737, 1961–1963**

**Related:** Y17.

```julia
h = QuadraticRampHazard(
    b=0.0, r=0.0, w=1.0,
    optimum=ramp_hold_optimum(),
    trait_of=m -> (m.x[1] = 7.0; 0.0)
)

for alg in both
    p = P(m=(x=[1.0],), intrinsic_hazard=h)
    @show solve(p, alg).individuals[1].mark
end
```

Both solvers return:

```julia
(x = [7.0],)
```

The same defect occurs with a raw intrinsic callback:

```julia
p = P(
    m=(x=[1.0],),
    intrinsic_hazard=(m,a,b,e) -> (m.x[1] = 7.0; 0.0),
    clock_structure=SeparableClock()
)
```

The implementation uses:

```julia
mk = isimmutable(mark) ? mark : deepcopy(mark)
```

An immutable `NamedTuple` can contain mutable vectors, dictionaries, arrays, or mutable objects. `isimmutable` establishes only the mutability of the outer object.

This is a realistic representation for multidimensional phenotype data.

**Recommended fix:** Deep-copy callback inputs unless the representation is known to contain no mutable references, for example through a suitable `isbits` fast path. Apply the rule consistently to quadratic and generic intrinsic callbacks.

---

#### Z06 — High — Hazard callbacks and support checks can mutate authoritative environments

**ME:1715–1719, 1763–1764, 1784–1785, 2301–2311; MI:237, 263, 290, 735–737, 1133–1146, 1961–1963**

**Related:** Y08, Y17.

**Simulation environment mutation:**

```julia
p = P(
    environment=[1],
    intrinsic_hazard=(m,a,b,e) -> (e[1] = 9; 0.0),
    census_fn=s -> s.environment[1]
)

@show solve(p).census
```

Observed:

```julia
[9, 9]
```

The initial environment is already corrupted by hazard evaluation before the first census.

**Problem mutation during support checking:**

```julia
p = P(
    environment=[1],
    intrinsic_hazard=(m,a,b,e) -> 0.0,
    hazard_knots_fn=e -> (e[1] += 1; ())
)

@show p.environment
@show X.supports(p, MarkedScanSolver())
@show p.environment
```

Observed:

```julia
[1]
SupportReport(true, String[])
[2]
```

The new support-check path invokes `hazard_knots_fn` directly on `prob.environment`. Runtime knot enumeration and intrinsic callbacks likewise receive the active environment directly.

As a result, merely inspecting support can change subsequent solves and break replay.

**Recommended fix:** Pass detached environments to observational callbacks, including support-time and runtime knot enumeration. Reserve mutation of the live environment for the scheduled action interface.

---

#### Z07 — Medium — Detached snapshots remain shared across independent callbacks

**ME:189–202; MI:1104–1118, 1204–1218, 719–731, 1940–1956**

**Related:** Y17.

```julia
for change in (false, true)
    p = P(
        environment=[0.0],
        crowding_rate=(s,t) -> begin
            change && (s.environment[1] = 1.0)
            0.0
        end,
        birth_rate=(r,s,t) -> s.environment[1]
    )

    @show change solve(p).n
end
```

Observed:

| Crowding callback mutates its snapshot | Population |
|---|---|
| No | `[1,1]` |
| Yes | `[1,2]` |

The crowding callback always returns zero. The birth rate should therefore remain zero because no action changes the environment.

The crowding and birth callbacks share `state_cur`. Although detached from the live slots, one callback can change the data consumed by another.

The initial separable callback loop also reuses `st_init` across founders.

**Recommended fix:** Provide independent callback views or an enforceably read-only snapshot representation. Isolation should cover contamination between callbacks as well as writes to the authoritative population.

---

### C. Pedigree and Newick failures

#### Z08 — High — Default Newick drops a completed living child without saved lifecycle history

**ME:2411–2428, 2774–2778, 3179–3196, 3217–3228; MI:743–746, 1735–1739, 1974–1977, 3046–3056**

**Related:** Y15.

```julia
p = P(birth_rate=ConstantBirthRate(5.0))

for alg in (MarkedScanSolver(max_events=1),
            MarkedHeapSolver(max_events=1))
    for ped in (false, true)
        s = solve(p, alg; save_pedigree=ped)

        @show s.retcode s.t_reached_complete
        @show length(s.individuals)
        @show to_newick(s; extant_only=true)
    end
end
```

Both engines return `MaxIters`, with `t_reached_complete == true` and two living individuals.

| Saving mode | Default extant Newick |
|---|---|
| Neither history option | `"(ind_1:0.14826957246815603);"` |
| `save_pedigree=true` | `"(ind_2:0.0,ind_1:0.0);"` |

The recorded reached timestamp is:

```julia
_ExactTS(0.0, 0.14826957246815603,
         -1.1102230246251566e-17, nothing)
```

Without lifecycle recording, the child is reconstructed from its rounded `birth_time`. That rounded timestamp lies slightly after the newly introduced compensated horizon.

The historical inclusion check consequently excludes an individual explicitly present in `sol.individuals`.

**Recommended fix:** Preserve compensated birth timestamps for final living individuals independently of optional event and pedigree logging. At the completed default horizon, enforce consistency between extant tree tips and the authoritative final living population.

---

#### Z09 — Medium — Newick fabricates removal dates and can bypass the biparental guard without history

**ME:2769–2778, 2796–2875, 3160–3172, 3194–3208, 3222–3228, 3255–3259**

A founder culled at `0.25` receives a full-length branch:

```julia
p = P(actions=[
    MarkedAction(0.25, c -> cull!(c, r -> true))
])

@show to_newick(solve(p))
@show to_newick(solve(p; save_pedigree=true))
```

Observed:

```julia
"(ind_1:1.0);"
"(ind_1:0.25);"
```

The first output assigns the simulation horizon to a known-dead founder whose removal date was never recorded.

There is also a biparental guard failure:

```julia
p = P(
    birth_rate=ConstantBirthRate(2B),
    mate_selector=(p,l,s,t,d) -> p,
    require_mate=true,
    actions=[
        MarkedAction(0.75,
            c -> cull!(c, r -> r.parent2 !== nothing))
    ]
)

s = solve(p)
@show s.n_events pedigree_summary(s) to_newick(s)

sp = solve(p; save_pedigree=true)
@show pedigree_summary(sp)
to_newick(sp)
```

The unsaved solution reports a clonal one-founder tree. The saved solution correctly identifies a biparental birth and rejects Newick export.

Selfing is explicitly supported by the parental-edge semantics documented at ME:2948–2951, so this is a valid biparental example.

**Recommended fix:** Preserve sufficient minimal lifecycle and biparental-history information for accurate export, or reject complete dated-tree export when the necessary history is unavailable. Do not substitute the horizon for an unknown mortality date.

---

### D. Composition, support validation, and API compatibility

#### Z10 — Medium — String-based signatures leave tagged/untagged composition asymmetric

**MD:260–264, 308–364; DSL:2099–2104**

**Related:** Y19, Y20, Y23.

```julia
tagged = @sellke_component begin
    β, S + I:p --> I:p + E:p
end

plain = Catalyst.@network_component begin
    β, 1.0S + I --> I + E
end

for (a,b) in ((tagged,plain), (plain,tagged))
    try
        m = complete(sellke_extend(a,b))
        @show length(reactions(m)) keys(get_lineage_rules(m))
    catch err
        @show err
    end
end
```

Observed:

| Argument order | Result |
|---|---|
| `tagged, plain` | `ArgumentError` reporting lost reaction linkage |
| `plain, tagged` | Success, one reaction and one lineage rule |

Catalyst deduplicates the reactions. Sellke's signature distinguishes `"1"` from `"1.0"`.

The same asymmetry occurs with identical stoichiometry and literal rates `1` versus `1.0`.

```julia
a = @sellke_component begin
    1, S + I:p --> I:p + E:p
end

b = Catalyst.@network_component begin
    1.0, S + I --> I + E
end
```

Genuinely fractional stoichiometries such as `0.5Xx --> Yy` composed successfully in the separate non-conflicting probes. The remaining defect concerns equivalence detection.

**Recommended fix:** Use a structural equivalence relation consistent with Catalyst's deduplication semantics. Preserve numeric stoichiometries and rates in canonical comparable form instead of using their display strings.

---

#### Z11 — Medium — Custom `AbstractIntrinsicHazard` subtypes bypass absolute-time resolution checks

**ME:410–418, 1755–1786, 2185–2191, 2290–2295; MI:224–230, 585–592**

**Related:** Y08.

```julia
struct UserH <: X.AbstractIntrinsicHazard end
(h::UserH)(m,a,b,e) = b-a

for h in (UserH(), (m,a,b,e) -> b-a)
    p = P(
        tspan=(500000.0, 500003.0),
        intrinsic_hazard=h,
        hazard_knots_fn=e -> (500000.5, 500000.50001)
    )

    @show X.supports(p, MarkedScanSolver())
end
```

Observed:

| Implementation | Supported |
|---|---|
| Raw callable | `false` |
| Callable subtype | `true` |

The subtype uses the generic relative helper, which converts its endpoints back to absolute Float64 values. It has no specialized compensated-time capability.

The support check assumes every subtype of `AbstractIntrinsicHazard` supports that capability. The runtime guard repeats the same assumption.

The times and interval sizes here are ordinary. The discrepancy is against the package's own resolution policy.

**Recommended fix:** Use an explicit relative-time capability trait or restrict automatic exemption to implementations that actually provide compensated-time inversion and integration.

---

#### Z12 — Medium — Future inactive environment knots cause false support rejection

**ME:2295–2324; MI:224–253, 1560–1565, 2801–2807**

**Related:** Y08.

```julia
p = P(
    tspan=(500000.0, 500003.0),
    intrinsic_hazard=(m,a,b,e) -> 0.0,
    environment=true,
    hazard_knots_fn=e ->
        e ? (500002.0, 500002.00001) : (),
    actions=[
        MarkedAction(500001.0,
            c -> set_environment!(c, false))
    ]
)

@show X.supports(p, MarkedScanSolver())
```

Observed:

```julia
SupportReport(false, ...)
```

The reported bad interval is `(500002.0, 500002.00001)`.

The current environment ceases to exist at `500001.0`. Neither reported knot will ever be reached under that environment.

An equivalent initialization through an action at `t0` passes the initial check but throws the same false rejection during runtime validation.

**Recommended fix:** Validate environment-dependent knots only through the next scheduled environment epoch boundary. Reevaluate the next environment's partition after executing its actions. Static action-time validation can be handled separately.

---

#### Z13 — Medium — `supports` does not revalidate founder identity uniqueness

**ME:2193–2211, 2248–2274; MI:671–677, 1890–1896**

The keyword constructor checks unique founder identities, but the publicly accessible founder vector remains mutable.

```julia
p = P()
push!(p.initial_individuals, deepcopy(p.initial_individuals[1]))

@show X.supports(p, MarkedHeapSolver())

s = solve(p; save_pedigree=true)
@show s.n pedigree_summary(s)
```

Observed:

```julia
SupportReport(true, String[])
[2, 2]
```

The pedigree summary reports `n_total=1` and `n_alive=1`.

Both founder records share the same identity and noise coordinates. Initial solver registration silently inserts the duplicates into sets without checking whether they already exist. Pedigree reconstruction subsequently collapses them into one dictionary entry.

**Recommended fix:** Revalidate ID and lineage uniqueness in `supports` or in checked solver initialization. This protects the coupling invariant even when a problem's publicly accessible records have changed after construction.

---

#### Z14 — Low — Previous 16-argument solution construction is no longer compatible

**ME:2411–2466; baseline `fce98e0`, ME:2029–2048**

The previous solution type contained 16 fields. The remediation adds `t_reached_dd` and changes the lifecycle timestamp representation.

Compatibility constructors exist for several earlier arities, but the immediately preceding 16-argument form is missing.

```julia
s = solve(P())

old_args = ntuple(i -> getfield(s, i), 16)

typeof(s)(old_args...)
```

Observed:

```julia
MethodError
```

This reproduction uses `lifecycle_dd === nothing`, eliminating any ambiguity about conversion of older timestamp tuple data.

Existing code constructing synthetic `MarkedPopulationSolution` objects using the previous complete positional interface can no longer run.

**Recommended fix:** Provide a 16-argument compatibility constructor that derives an appropriate reached timestamp and converts legacy lifecycle tuples when supplied. Alternatively, document the intentional experimental API break.

---

### E. Regression coverage

#### Z15 — Low — The Y05 regression does not establish that the frozen batch actually occurred

**TEST:542–559, 1174–1187; MI:2217–2224, 2236–2263, 2518–2569**

**Related:** Y05, Y21.

The 186-founder fixture is a genuine improvement. I independently verified that the maximum founder death time is approximately `0.0634934` and that the surviving founder's next opportunity is beyond the horizon.

However, the Y05 assertions examine only the total event count and the survivor's birth count.

```julia
p = P(
    initial_individuals=[
        founder_individual(i, i == 186 ? 0.0 : 100.0)
        for i in 1:186
    ],
    birth_rate=(r,s,t) ->
        E(LANE_MARK_BIRTH, Int(r.lineage.lo)) *
        (r.mark == 0.0 ? 2.0 : 1.0),
    offspring_mark=(args...) -> nothing,
    intrinsic_hazard=(z,a,b,e) -> z*(b-a),
    clock_structure=SeparableClock()
)

for tol in (0.0, 0.6)
    s = solve(p, MarkedHeapSolver(tie_tol=tol);
              save_events=true)

    @show tol s.n_events only(s.individuals).birth_count
    @show length(unique(e.time for e in s.events))
end
```

Observed:

| `tie_tol` | Events | Survivor birth count | Distinct recorded death times |
|---:|---:|---:|---:|
| 0 | 186 | 1 | 185 |
| 0.6 | 186 | 1 | 1 |

Both satisfy the existing Y05 assertions. A regression that disables frozen batching entirely could therefore pass this particular test.

The separate Y21 deep-tree multiset test at TEST:984–1000 is correct.

**Recommended fix:** Assert that all captured deaths occur at the independently calculated minimum time and in canonical lineage order. Record the rejected birth callback's execution time and verify it occurs exactly once at that same frozen instant.

---

### F. Documentation and complexity

#### Z16 — Doc — Solver complexity and automatic clock-selection claims remain incomplete

**ME:16–22, 37–38, 52–54, 71–78, 2115–2124, 2181–2192; MI:257–283, 401–413, 1088–1093, 1124–1236, 1292, 2109–2155, 2405–2410, 2732–2767; VG:150; ADR:59–63, 69**

**Related:** Y22.

The revised documentation correctly separates several costs:

- Cached `has_value_lo` removes the former full-vector precision check.
- Bottom-up compaction scans allocated slots.
- Queue capture excludes stale cleanup and callback snapshots.
- Birth snapshots can cost at least \(\Omega(BS_{\mathrm{alloc}})\).

Three qualifications remain.

**1. User-knot traversal**

Both engines enumerate every user knot at each new selection step.

```julia
function knotcost(k)
    visits = Ref(0)

    p = P(hazard_knots_fn=e ->
        ((visits[] += 1; i/(k+1)) for i in 1:k))

    s = solve(p)
    @show k visits[] s.n_events
end

knotcost(10)
knotcost(100)
```

Observed:

| User knots | Knot visits | Stochastic events |
|---:|---:|---:|
| 10 | 110 | 0 |
| 100 | 10,100 | 0 |

For \(K_u\) fixed user knots and no events, this implementation performs \(K_u(K_u+1)\) knot visits.

This is separate from the indexed traversal of `PiecewiseLinearOptimum`, whose cached precision flag and indexed geometric traversal are correctly improved.

**2. Heap size and complete scan costs**

A scheduled cull can leave a heap with many stale entries relative to the surviving population. The action path does not necessarily compact the crowding heap immediately.

An individual heap operation is bounded by \(O(\log H)\), where \(H\) is the stored heap size. A bound in terms of current living population \(N\) requires an applicable heap-size invariant or an amortized qualification.

Likewise, the `O(S_alloc)` Scan statement describes the slot traversal. Complete selection work also includes hazard evaluations, knot enumeration, and potentially sorting a tied batch.

**3. Automatic clock selection**

```julia
@show typeof(P(hazard_knots_fn=e -> ()).clock_structure)
```

Observed:

```julia
GeneralClock
```

Even with entirely built-in rates and an empty knot callback, automatic separable selection requires `hazard_knots_fn === nothing`.

VG:150 omits this condition.

**Recommended fix:** Document geometric hazard traversal, user-knot traversal, heap storage size, and full solver work separately. Include the knot-callback restriction in the vignette's clock-selection description.

---

#### Z17 — Doc — Remediation and certification statements still exceed verified behavior

**DSL:2099–2104; MD:287–296; VG:146–150, 223; ADR:59–65, 69; LOG:8–21**

**Related:** Y23.

The regression results recorded in the log are accurate. I independently reproduced all 4,507 passing assertions.

The following behavioral claims require narrower wording or implementation fixes.

| Claim | Counterexample |
|---|---|
| Exact Scan–Heap oracle behavior | Z01 |
| Fully compensated integrated inversion | Z02 |
| Preserved endpoint events across redundant partitions | Z03 |
| Complete terminal action/knot handling | Z04 |
| Safe mutable trait extraction | Z05 |
| Callback and replay isolation | Z06–Z07 |
| Correct default compensated historical export | Z08–Z09 |
| Symmetric tagged/untagged rejection | Z10 |
| Complete raw-callback support protection | Z11–Z12 |
| Complete solver complexity qualifications | Z16 |

A compact reproduction of the certification discrepancy is:

```julia
p = P(
    crowding_integral=ConstantHazard(C),
    actions=[MarkedAction(0.01, c -> nothing)]
)

@show [solve(p, a).n_events for a in both]
```

Observed:

```julia
[0, 0]
```

An unchanged integrated intensity of `C` over one time unit exhausts threshold `C`. Both implementations miss the event while the documented regression suite remains green.

**Recommended fix:** Retain the historical test counts and distinguish them from mathematical certification. Qualify the remaining limitations until the corresponding ordinary-scale counterexamples have independent regression coverage.

---

## 4. Clean files certification

| Scoped file | Verdict | Findings |
|---|---|---|
| `src/marked_events.jl` | **NEEDS FIXES** | Z01–Z14, Z16, as applicable to hazard, support, isolation, and history paths |
| `src/solvers/marked_individual.jl` | **NEEDS FIXES** | Z01–Z08, Z11–Z13, Z16 |
| `src/metadata.jl` | **NEEDS FIXES** | Z10, Z17 |
| `src/dsl.jl` | **DOC FIX** | Z10, Z17 |
| `vignettes/30_marked_populations_and_remaster_lineages.qmd` | **DOC FIX** | Z16–Z17 |
| `test/test_adr009_010_audit_regressions.jl` | **COVERAGE FIX** | Z15 and missing ordinary-scale counterexamples |
| `lab/wiki/decisions/adr-009-marked-population-events.md` | **DOC FIX** | Z16–Z17 |
| `lab/wiki/log.md` | **DOC FIX** | Z17 |

**Scoped certification:** 0/8 CLEAN, 3 NEEDS FIXES, 4 DOC FIX, 1 COVERAGE FIX.

The seven previously certified files were unchanged in `fce98e0..42f22b5`. Their previous certification is carried forward within the requested scope.

### Recommended remediation order

1. **Restore exact action and tie semantics** — Z01–Z03.
2. **Correct terminal GeneralClock evaluation** — Z04.
3. **Complete callback and environment isolation** — Z05–Z07.
4. **Make historical export consistent with available information** — Z08–Z09.
5. **Repair composition equivalence and support validation** — Z10–Z13.
6. **Restore compatibility and strengthen independent regression coverage** — Z14–Z15.
7. **Update documentation and verification claims** — Z16–Z17.

**Final verdict: NEEDS FIXES.** The remediation resolves the original compaction and several historical reconstruction defects, and the existing regression suite is fully green. The independently reproduced biological divergence at time `0.5` is sufficient to withhold mathematical and pathwise parity certification on ordinary scientific parameter scales.