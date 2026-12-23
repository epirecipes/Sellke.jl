# Sellke.jl — Pass 6 verification audit

## 1. Executive summary

| Item | Result |
|---|---|
| Audited HEAD | `04db3e4094c3cefdbe607da720568ef5dea552fa` |
| Baseline | `42f22b57bc1783a22c119681fed3c8becbb3e61b` |
| Julia | 1.13.4 |
| Modified files | 10, independently verified |
| Previously certified files | 7/7 unchanged |
| **Verdict** | **NEEDS FIXES** |

The remediation resolves the original Pass 5 numerical examples and substantially improves isolation, support validation, and regression coverage. Nevertheless, independent Julia probes reproduced **10 ordinary-scale findings**, including incorrect biological event ordering, lost threshold crossings, environment-dependent solver discrepancies, and asymmetric reaction composition.

All reported numerical counterexamples use ordinary scientific parameters.

### Severity counts

| Severity | Count |
|---|---:|
| Critical | 0 |
| High | 6 |
| Medium | 3 |
| Low | 1 |
| **Total** | **10** |

Documentation and coverage consequences are included in the corresponding findings and file certification, without double-counting them.

### Pass 5 disposition

| Status | Count |
|---|---:|
| FIXED | 7 |
| PARTIAL | 10 |
| OPEN | 0 |
| **Total** | **17** |

`PARTIAL` means that the original counterexample was repaired but an independently reproduced variation still violates the requested semantics.

### Executed Julia verification

All Julia execution used `/Users/sdwfrost/.juliaup/bin/julia --project=. --startup-file=no` with existing compiled modules. Targeted probes also used `--compile=min` where appropriate.

| Verification | Result |
|---|---|
| `test_adr009_010_audit_regressions.jl` | 386/386 PASS |
| New Z01–Z14 testset, separately executed | 109/109 PASS |
| `test_remaster_lineage.jl` | 452/452 PASS |
| `test_marked_individual.jl` | 1,789/1,789 PASS |
| `test_dsl.jl` | 34/34 PASS |
| `test_dsl_v2.jl` | 95/95 PASS |
| `test_individual.jl` | 1,604/1,604 PASS |
| `test_noise.jl` | 270/270 PASS |
| **Combined seven-file suite** | **4,630/4,630 PASS** |
| Vignette 30, executed in memory | 7/7 cells PASS |
| Independent 96-case Scan/Heap/General sweep | 96/96 exact matches |
| Initial partition and action grid | 1,296/1,296 PASS |
| Terminal callback and built-in grid | 156/156 PASS |
| Active-epoch and custom-hazard support grid | 108/108 PASS |
| Constant-segment and historical-extancy grid | 66/66 PASS |
| Additional zero-origin constant quotient comparisons | 2,378/2,378 PASS |
| Independent 186-founder frozen-batch verification | PASS |
| Additional targeted adversarial probes | A01–A10 reproduced |

The initial partition grid included terminal knots in several action configurations. Subsequent removal of those knots exposed A03. This distinction is important when interpreting the passing counts.

**Read-only compliance.** HEAD, the complete commit diff, the seven carry-forward files, the tracked working tree, and the index were checked. No repository files were created, edited, deleted, or staged. None of the six excluded untracked reviews was accessed. The Documenter build was inspected statically because `docs/make.jl` writes into the checkout.

---

## 2. Verification matrix for Z01–Z17

| ID | Status | Verification |
|---|---|---|
| Z01 | **PARTIAL** | Original founder-25 example passes at both tolerances. Replacement-environment cases pass across all three channels, coincident knots, terminal actions and rebased epochs. In-place environment changes still lose exhausted events. A04. |
| Z02 | **PARTIAL** | Original `1/3` tie and `D/5` historical query pass. Nonzero-displacement and nonzero-`r` constant segments still break ties after introduction. Moving ramps also retain a rounded-root problem. A01–A02. |
| Z03 | **PARTIAL** | Ordinary redundant knots and simple no-op actions pass. A cull matching nobody or an introduction followed by immediate removal can suppress exact crowding exhaustion. A03. |
| Z04 | **PARTIAL** | Original terminal knot/action crash is repaired. Terminal environment clearing with `invalidates=:none` and initial environment initialization expose remaining epoch-resolution errors. A05. |
| Z05 | **FIXED** | Immutable containers holding mutable marks remain detached from authoritative records, including quadratic trait extraction, raw intrinsic callbacks and post-solve mutation. |
| Z06 | **FIXED** | Support-time and runtime knot callbacks and intrinsic callbacks preserve authoritative environments. Scheduled-action aliasing is separately identified in A04. |
| Z07 | **PARTIAL** | Original crowding-to-birth contamination and multi-founder initialization pass. Repeated integrated-hazard evaluations and multiple cull predicates still share mutable views. A06–A07. |
| Z08 | **PARTIAL** | Completed `MaxIters` exports match saved-history results for ordinary living descendants. A missing extinct intermediate ancestor still prevents default extant export. A08. |
| Z09 | **PARTIAL** | Dead-founder rejection, biparental founders, selfing and culled biparental children pass in both engines. Unsaved dead clonal descendants can disappear silently from complete exports. A08. |
| Z10 | **PARTIAL** | Literal `1`/`1.0`, `0.5`/`1//2`, `S`/`1.0S`, fractional stoichiometry, identical rules and conflicts were tested in both orders. Equivalent numeric coefficients inside symbolic expressions remain asymmetric. A09. |
| Z11 | **FIXED** | Raw callables and custom `AbstractIntrinsicHazard` subtypes obey the resolution guard across birth, intrinsic and crowding channels. |
| Z12 | **FIXED** | Inactive future knots are ignored. Initial, post-action, repeated-action and reactivated environments were correctly validated in the tested partitions. |
| Z13 | **FIXED** | Duplicate IDs, duplicate lineage keys and fully duplicated records are rejected by `supports` and `solve` in both engines. |
| Z14 | **PARTIAL** | Explicitly parameterized constructors work for the historical 16- and 17-field representations, including applicable nonempty lifecycle data. Previously generated type-inferred constructors remain missing. A10. |
| Z15 | **FIXED** | Strengthened arbitration assertions establish the frozen instant, canonical lineage order and single rejected-birth callback. All 109 new Z assertions pass. Additional coverage is needed for A01–A10. |
| Z16 | **FIXED** | Heap-size, allocated-slot, user-knot and automatic clock-selection qualifications agree with inspected behavior. Independently observed 110 and 10,100 visits for 10 and 100 knots respectively. |
| Z17 | **PARTIAL** | Logged suite counts and vignette execution are verified. Claims of complete tie parity, callback isolation, historical protection, composition symmetry and constructor compatibility remain too broad. |

---

## 3. New or remaining ordinary-scale findings

### Shared reproduction setup

The following Julia setup applies to every reproduction below.

```julia
using Sellke, Sellke.Experimental, SciMLBase, Catalyst

noise = SellkeNoise(1, 1)

F(i) = IndividualRecord(i, founder_lineage_key(i), 0.0)
E(l, i=1) = draw_exp(noise, l, founder_lineage_key(i), 1)

B(i) = E(LANE_MARK_BIRTH, i)
D(i) = E(LANE_MARK_DEATH_INTRINSIC, i)
C = E(LANE_MARK_DEATH_CROWDING)

Q(b=0.; kw...) = QuadraticRampHazard(;
    b, r=0., w=1., optimum=ramp_hold_optimum(), kw...
)

P(; kw...) = MarkedPopulationProblem(;
    initial_individuals=[F(1)],
    tspan=(0., 1.),
    offspring_mark=(args...) -> 0.,
    noise,
    clock_structure=SeparableClock(),
    kw...
)

S, H = MarkedScanSolver(), MarkedHeapSolver()

events(p, a=S) =
    [(e.kind, e.time) for e in solve(p, a; save_events=true).events]
```

File abbreviations used below:

- **ME** — `src/marked_events.jl`
- **MI** — `src/solvers/marked_individual.jl`
- **MD** — `src/metadata.jl`

### A01 — High — Equivalent constant quadratic hazards still break ties after introduction

**ME:554–562, 590–605, 1496–1510, 1647–1652, 1714–1720; MI:1250–1282, 1308–1317, 1416–1434, 2788–2829**

```julia
b, d = B(10), D(10)

@assert fma(5., b, -5b) == 0
@assert fma(5., d, -5d) == 0

act = MarkedAction(.1, c -> begin
    cull!(c, r -> true)
    introduce!(c, 10b; founder_id=10)
end; can_introduce=true)

for h in (Q(w=10b), ConstantHazard(5b)), a in (S, H)
    p = P(
        tspan=(0., .31),
        actions=[act],
        birth_hazard=h,
        intrinsic_hazard=ConstantHazard(5d)
    )
    @show events(p, a)
end
```

Both birth intensities equal \(5b\), since

\[
\frac{(10b)^2}{2(10b)}=5b.
\]

Both stochastic deadlines are exactly the introduction time plus \(1/5\).

| Birth representation | Observed stochastic events |
|---|---|
| `ConstantHazard(5b)` | `death_intrinsic` |
| `Q(w=10b)` | `birth`, `death_intrinsic` |

The discrepancy occurs in both separable engines and GeneralClock.

The compensated deadlines independently obtained from the inversion helpers were:

```julia
quadratic = (0.3, 1.6653345369377347e-17)
constant  = (0.3, 1.6653345369377350e-17)
```

The same failure occurs with `Q(10b; r=5b, trait_of=x->0.)`, a constant segment followed by a ramp, and a hold-phase segment.

**Expected:** Intrinsic death wins the exact tie, suppressing birth.

**Recommended fix:** Use a common correctly rounded deadline construction for equivalent constant segments, including addition to nonzero reference times. Certify ambiguous competing deadlines before applying biological rank.

### A02 — High — A genuinely moving quadratic ramp can create a spurious birth

**ME:1511–1533; MI:1250–1282, 1308–1317, 1413–1434, 2785–2829**

```julia
b, d = B(22), D(22)

@assert fma(9., b, -9b) == 0
@assert fma(3., d, -3d) == 0

p = P(
    initial_individuals=[F(22)],
    birth_hazard=Q(
        w=b/2,
        optimum=ramp_hold_optimum(speed=9b)
    ),
    intrinsic_hazard=ConstantHazard(3d)
)

@show events(p, MarkedScanSolver(max_events=2))
```

The cumulative birth hazard is

\[
H_b(t)=\int_0^t \frac{(9bs)^2}{b}\,ds=27bt^3.
\]

Consequently \(H_b(1/3)=b\), while \(H_d(1/3)=d\).

**Observed in all three solver configurations:**

```julia
[(:birth, 0.3333333333333333),
 (:death_intrinsic, 0.3333333333333333)]
```

**Expected:** Only intrinsic death.

The moving-segment fast path still returns a Float64 relative root with a zero low component. In this example the internal birth deadline is `(0.3333333333333333, 0.0)`.

Adding a redundant knot at `nextfloat(1/3)` also makes GeneralClock select death alone while SeparableClock retains the spurious birth.

**Recommended fix:** Refine moving-segment roots in compensated or higher precision before deadline comparison. Preserve a certified crossing bracket whenever competing clocks or deterministic boundaries are close.

### A03 — High — A no-effect cull suppresses exact crowding exhaustion

**ME:537–545, 603–605; MI:608–625, 907–916, 1454–1459, 1616–1618, 2849–2854, 3016–3018**

```julia
for ks in ((), (1.,))
    p = P(
        crowding_integral=ConstantHazard(C),
        hazard_knots_fn=e -> ks,
        actions=[MarkedAction(.01, c -> cull!(c, r -> false))]
    )

    @show ks solve(p, S).n_events solve(p, H).n_events
end
```

| Partition | Scan | Heap | GeneralClock |
|---|---:|---:|---:|
| No terminal knot | 0 | 0 | 0 |
| Redundant terminal knot | 1 | 1 | 1 |

No individual is culled. The crowding intensity remains \(C\) throughout, so the threshold must be exhausted at `1.0`.

The independently calculated residual excess following the forced crowding commitment is approximately \(2.31\times10^{-33}\). It originates from compensated subtraction of ordinary-sized inputs.

The same missing event occurs with:

- `crowding_rate=(s,t)->C`
- `crowding_integral=Q(C; trait_of=x->0.)`
- All four requested invalidation modes
- An introduction and immediate cull at the same action time

**Recommended fix:** Preserve the invariant crowding reference across unchanged effective regimes. Certify cumulative exposure against the original threshold when partitioned residual arithmetic is ambiguous.

### A04 — High — In-place environment updates corrupt pre-action exposure

**ME:1214–1242; MI:1562–1566, 1610–1612, 1699–1739, 2963–2967, 3010–3012, 3099–3139**

```julia
mutable struct Env
    b::Float64
    optimum::PiecewiseLinearOptimum
end

for cs in (SeparableClock(), GeneralClock())
    p = P(
        clock_structure=cs,
        intrinsic_hazard=Q(optimum=nothing),
        environment=Env(0., ramp_hold_optimum()),
        actions=[MarkedAction(.5, c -> (c.environment.b = 4.))]
    )
    @show cs events(p)
end
```

The intended hazard is zero before `0.5` and four afterwards.

| Configuration | Observed intrinsic death |
|---|---|
| Separable Scan | Missing |
| Separable Heap | Missing |
| General Scan | `0.5` |
| Environment replacement using `set_environment!` | `0.9006403501112418` |

The mathematically correct death time is

\[
0.5+D(1)/4=0.9006403501112418.
\]

The assignment `old_env = env` aliases the mutable environment. Applying the action changes both references, defeating `_quad_params_equal` and potentially recomputing previous exposure under the new regime.

A further exhaustion probe initialized `b=2D(1)` and assigned `b=0` at `0.5`. Both separable engines preserved the death, whereas GeneralClock discarded it, at both zero and positive tie tolerances. Equivalent crowding exhaustion disappeared in all three configurations.

**Recommended fix:** Capture a detached pre-action environment or immutable resolved hazard parameters before executing the action batch. Use those preserved values for exposure reconciliation and invalidation decisions.

### A05 — High — Quadratic initialization and terminal clearing still resolve inactive environments

**ME:1222, 1237–1241, 1492, 2314–2328; MI:1254–1257, 1312–1317, 1691–1715, 3091–3115**

```julia
env = (optimum=ramp_hold_optimum(),)

for (t, e, v, inv) in (
    (0., nothing, env, :all),
    (1., env, nothing, :none)
)
    p = P(
        clock_structure=GeneralClock(),
        intrinsic_hazard=Q(optimum=nothing),
        environment=e,
        actions=[MarkedAction(
            t, c -> set_environment!(c, v);
            invalidates=inv
        )]
    )

    @show Sellke.Experimental.supports(p, S).supported

    try
        @show solve(p, S).n
    catch ex
        @show ex
    end
end
```

Both support checks return `true`. Both solves throw:

```julia
FieldError(Nothing, :optimum)
```

The initial-action failure also occurs in both separable engines, with either quadratic birth or intrinsic hazards.

At initialization, `_quad_params_equal` resolves the old environment despite the absence of a preceding active interval. At the terminal boundary, GeneralClock can reinvert an earlier reference interval against the cleared environment when the action requests no refresh.

**Expected:** Successful completion with `[1,1]` and no stochastic event.

**Recommended fix:** Skip old-parameter comparison before initial clock initialization. At terminal actions, reconcile outstanding reference exposures against the preceding active environment before processing exhausted deadlines.

### A06 — High — Integrated callback snapshots still cause Scan/Heap divergence

**ME:1760–1769, 1809–1811, 1885–1894, 2002–2011; MI:1220–1221, 1285–1289, 1457–1459, 2682–2683, 2719–2723, 2805–2808**

```julia
function ci(s, x, y)
    v = s.environment[1]
    s.environment[1] = 4.
    v * (y - x)
end

p = P(
    initial_individuals=F.([1,2]),
    environment=[0.],
    crowding_integral=ci
)

@show events(p, S) events(p, H)
```

**Observed:**

```julia
Scan = [(:death_crowding, 0.010664678801542808)]
Heap = []
```

GeneralClock agrees with Scan. Both engines additionally report a terminal crowding clock of `4.0` when queried through a census callback.

**Expected under the promised snapshot isolation:** Both individuals survive with zero crowding exposure. Each independent callback should encounter the original zero-valued environment.

Scan reuses `state_ci` across founder inversions. Heap initially evaluates only the smallest crowding threshold. Both reuse callback state during additional exposure calculations.

The same underlying problem affects repeated bisection evaluations. An intrinsic callback reading a detached mark initialized to `2D(1)` and then assigning `4.0` produces death at `0.40064035011124177` instead of `0.5`.

**Recommended fix:** Isolate each observational evaluation, including repeated inversion probes, candidate comparisons, census integration and exposure commitment. An enforceably read-only view could avoid repeated deep-copy costs.

### A07 — Medium — Independent cull predicates share a mutable record

**MI:1622–1630, 3022–3030**

```julia
p = P(
    initial_individuals=[
        IndividualRecord(1, founder_lineage_key(1), (x=[1],))
    ],
    actions=[MarkedAction(.5, c -> begin
        cull!(c, r -> (r.mark.x[1] = 9; false))
        cull!(c, r -> r.mark.x[1] == 9)
    end)]
)

@show events(p)
```

All three solver configurations produce a cull at `0.5`. The recorded authoritative mark remains `(x=[1],)`.

The first predicate mutates the detached record, returns false, and contaminates the second predicate's input.

**Expected:** Neither predicate matches the authoritative individual.

**Recommended fix:** Detach the record separately for each predicate or provide immutable observational views.

### A08 — Medium — Unsaved extinct descendants undermine Newick completeness

**ME:2860–2876, 2951–2965, 2983–2986, 3292–3306; MI:1998–2003, 3434–3439**

#### Complete export silently omits a dead child

```julia
p = P(
    birth_rate=ConstantBirthRate(2B(1)),
    actions=[MarkedAction(
        .75, c -> cull!(c, r -> r.parent1 !== nothing)
    )]
)

@show to_newick(solve(p))
@show to_newick(solve(p; save_pedigree=true))
```

Both engines produce:

```julia
"(ind_1:1.0);"
"(ind_2:0.25,ind_1:0.5);"
```

The new missing-removal-date guard only examines reconstructed nodes. The extinct child is absent from that table, so the incomplete export succeeds silently.

**Expected:** Reject complete export when unsaved removals prevent reconstruction.

#### Completed `MaxIters` export can lose an intermediate ancestor

```julia
p = P(
    birth_rate=(r,s,t) -> r.mark < 2 ?
        4draw_exp(noise, LANE_MARK_BIRTH, r.lineage, 1) : 0.,
    offspring_mark=(r,args...) -> r.mark + 1,
    actions=[MarkedAction(.51, c -> cull!(c, r -> r.mark == 1))]
)

s = solve(p, MarkedHeapSolver(max_events=2))
@show s.t_reached_complete s.retcode
to_newick(s; extant_only=true)
```

The reached horizon is complete at `0.51`. Individuals 1 and 3 survive. Individual 2 was the parent of 3 and was culled.

Both engines throw:

```text
ArgumentError: Pedigree references missing parent ID 2 for individual 3.
```

With pedigree history, the correct export is:

```julia
"(ind_3:0.26,ind_1:0.26);"
```

**Recommended fix:** Track whether unrecorded removals occurred and reject incomplete complete-tree exports. Retain the ancestry needed by surviving individuals, or explicitly document and enforce the history requirement for extant trees containing extinct ancestors.

### A09 — Medium — Numeric equivalence inside symbolic rates remains asymmetric

**MD:260–271, 323–372; `src/dsl.jl`:2099–2105**

```julia
tag = @sellke_component begin
    2β, S + I:p --> I:p + E:p
end

plain = Catalyst.@network_component begin
    2.0β, S + I --> I + E
end

for (x,y) in ((tag,plain), (plain,tag))
    try
        m = complete(sellke_extend(x,y))
        @show length(reactions(m)) length(get_lineage_rules(m))
    catch ex
        @show ex
    end
end
```

| Argument order | Observed |
|---|---|
| Tagged, plain | `ArgumentError` reporting lost reaction linkage |
| Plain, tagged | Success, one reaction and one lineage rule |

Also reproduced with `β+1` versus `β+1.0`, `β^2` versus `β^2.0`, and `β+0.5` versus `β+(1//2)`.

Equivalent identically annotated reactions can fail in both orders as well.

`_canon_sig_val` canonicalizes top-level real numbers but continues to stringify symbolic expressions, preserving textual differences inside numerically equivalent expressions.

**Expected:** Symmetric mixed-rule rejection, successful identical-rule deduplication, and symmetric conflicting-rule rejection.

**Recommended fix:** Use structural symbolic equivalence consistent with Catalyst's reaction deduplication, including numeric leaves, instead of display-string signatures.

### A10 — Low — Type-inferred positional constructor compatibility remains broken

**ME:2467–2486, 2510–2541; baseline `42f22b5` ME:2411–2429; earlier `fce98e0` ME:2029–2046**

```julia
s = solve(P())

for n in (16,17)
    args = ntuple(i -> i == 16 ? nothing : getfield(s,i), n)

    @show applicable(typeof(s), args...)
    @show applicable(MarkedPopulationSolution, args...)

    try
        MarkedPopulationSolution(args...)
    catch ex
        @show typeof(ex)
    end
end
```

| Constructor | 16 arguments | 17 arguments |
|---|---|---|
| `typeof(s)(args...)` | PASS | PASS |
| `MarkedPopulationSolution(args...)` | `MethodError` | `MethodError` |

I independently evaluated the historical struct definitions in memory under temporary type names. Their generated type-inferred constructors accept both applicable historical forms, including nonempty lifecycle vectors.

The current explicitly parameterized 16-argument constructor correctly converts legacy four-element lifecycle tuples. The 17-argument constructor accepts its historical `_ExactTS` representation. Four-element tuples were not the native 17-field representation.

**Recommended fix:** Restore type-inferred outer constructors for both historical arities, forwarding to the existing parameterized conversion implementations.

---

## 4. Scoped file certification

### Files modified in `42f22b5..04db3e4`

| File | Verdict | Basis |
|---|---|---|
| `docs/make.jl` | **CLEAN** | Correct 600 KiB configuration change. Static inspection only. |
| `lab/reviews/code-review-adr009-010-verify5-codex-gpt63-astra.md` | **CLEAN** | Accurate historical audit artifact for its designated commit. |
| `lab/wiki/decisions/adr-009-marked-population-events.md` | **CLEAN** | Revised complexity qualifications and intended tie semantics are appropriate. Implementation discrepancies are identified separately. |
| `lab/wiki/log.md` | **DOC FIX** | Lines 7–21 overstate constant-segment equivalence, isolation, history, composition symmetry and constructor compatibility. Recorded regression counts verified. |
| `src/dsl.jl` | **DOC FIX** | Lines 2099–2105 overstate symmetric composition. A09. |
| `src/marked_events.jl` | **NEEDS FIXES** | A01–A06, A08, A10, as applicable to inversion, parameter comparison, isolation and reconstruction. |
| `src/metadata.jl` | **NEEDS FIXES** | A09. |
| `src/solvers/marked_individual.jl` | **NEEDS FIXES** | A01–A08, as applicable to scheduling, residuals, environment epochs, callbacks and history. |
| `test/test_adr009_010_audit_regressions.jl` | **COVERAGE FIX** | Existing regressions pass. Add A01–A10 and independently vary terminal-knot presence. |
| `vignettes/30_marked_populations_and_remaster_lineages.qmd` | **DOC FIX** | All seven cells pass. Line 223 needs qualifications concerning unsaved extinct descendants and ancestors. |

| Certification | Count |
|---|---:|
| CLEAN | 3 |
| NEEDS FIXES | 3 |
| DOC FIX | 3 |
| COVERAGE FIX | 1 |
| **Total** | **10** |

### Carry-forward certification

The following files were unchanged in the requested commit range. Their previous certification carries forward within this audit's scope.

| File | Verdict |
|---|---|
| `src/experimental.jl` | **CLEAN** |
| `src/Sellke.jl` | **CLEAN** |
| `src/stratify.jl` | **CLEAN** |
| `src/solvers/individual.jl` | **CLEAN** |
| `src/noise.jl` | **CLEAN** |
| `test/test_marked_individual.jl` | **CLEAN** |
| `test/test_remaster_lineage.jl` | **CLEAN** |

### Recommended remediation order

1. Restore exact biological ordering and invariant crowding exposure — A01–A03.
2. Correct environment ownership and active-epoch handling — A04–A05.
3. Complete independent callback isolation — A06–A07.
4. Protect historical reconstruction and symbolic composition — A08–A09.
5. Restore inferred constructors and extend regression coverage — A10.
6. Update certification claims after independently rerunning the counterexamples.

**Final verdict: NEEDS FIXES.** The complete regression suite passes, but ordinary-scale biological counterexamples remain reproducible at HEAD.