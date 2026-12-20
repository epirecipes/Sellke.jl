# Sellke.jl — Pass 3 verification audit

## 1. Executive Summary

| Item | Result |
|---|---|
| Audited commit | `b749c565405533e3c747efedd4ac2f6144c303bc` |
| Comparison commit | `e4f8f2e` |
| Julia version | 1.13.4 |
| Files audited | 10 |
| Previous findings verified | 37 |
| Confirmed new or remaining findings | 26 |
| **Verdict** | **NEEDS FIXES** |

The commit substantially improves numerical robustness, clock handling, callback isolation, pedigree validation, and transmission attribution. Several previously critical reproductions now pass.

However, **incorrect stochastic trajectories, missed mathematical crossings, fictitious birth opportunities, inconsistent historical phylogenies, and order-dependent lineage composition remain reproducible.** I also confirmed a newly introduced effectively nonterminating public hazard inversion.

### Previous finding disposition

| FIXED | PARTIAL | OPEN | Total |
|---:|---:|---:|---:|
| 17 | 20 | 0 | **37** |

`FIXED` means the previous correctness requirement holds within the verified contract. `PARTIAL` means the original reproduction was corrected but a confirmed related failure remains. `OPEN` would mean the principal original reproduction remains unresolved.

### New or remaining findings by severity

| Critical | High | Medium | Low | Doc | Total |
|---:|---:|---:|---:|---:|---:|
| 3 | 11 | 8 | 2 | 2 | **26** |

### CLEAN files

- `src/solvers/individual.jl`
- `src/noise.jl`

### Executed verification

| Verification | Result |
|---|---:|
| Current audit regression suite | **138/138 passed** |
| Vignette 30 Julia cells, executed in memory | **7/7 completed** |
| Clonal Scan/Heap event parity | 1,738 matching events |
| Maximum paired timestamp difference | 0 |
| Sexual Scan/Heap event parity | 281 matching events |
| Complete/extant Newick tips | 912 / 56 |
| Maximum complete-tree date error | \(5.33\times10^{-15}\) |
| Extant ultrametric spread | \(1.78\times10^{-15}\) |
| Biparental contributions | 294 from 147 births |
| Observed coupled variance reduction | 1.87× |

I inspected the current implementation, commit diff, previous verification report, supporting solver and metadata paths, and regression assertions. I executed independent Julia counterexamples using existing compiled modules.

The audit remained read-only. The tracked working tree remained identical to `b749c56`, and the pre-existing untracked files were untouched. The vignette verification used its Julia cells directly, without generating rendered files. I did not independently rerun the entire seven-file suite described in `lab/wiki/log.md`.

---

## 2. Verification Matrix for W01–W37

| ID | Status | Brief verification note |
|---|---|---|
| W01 | PARTIAL | Original stationary root returns exactly 1. Rational-slope stationary inversion remains incorrect. X06 |
| W02 | PARTIAL | Original overflow, subnormal, and shifted examples pass. Constant inversion can effectively hang, and both public inversion paths still misclassify crossings. X01, X09–X10 |
| W03 | PARTIAL | Original collinear optima and ramp integral pass. Rounded hold endpoints still discard the ramp displacement. X08 |
| W04 | PARTIAL | Built-in knots and scheduled actions canonicalize zero correctly. Public generic birth/crowding helpers still expose signed zero. X23 |
| W05 | PARTIAL | Both original exact endpoints pass. Another exactly attainable integer endpoint is rejected. X07 |
| W06 | PARTIAL | Original shifted quadratic example produces three opportunities. Late introductions, raw callbacks, and extreme relative roots still fail. X03–X05 |
| W07 | PARTIAL | Original terminal introduction and large elapsed example pass. Two-component elapsed time can still lose positive waits. X02 |
| W08 | PARTIAL | Scheduled action timestamps and distinct actions are preserved. Integrated callbacks still receive incorrectly reconstructed endpoints. X05 |
| W09 | PARTIAL | Original redundant-knot and `2.7` cases pass. New endpoint and redundant-breakpoint counterexamples remain. X10–X11 |
| W10 | FIXED | Rebased crowding targets prevent the reported pre-introduction exposure from killing newborns. |
| W11 | FIXED | Pending introduction entries carry generations. The tied introduction/cull/reintroduction reproduction passes. |
| W12 | FIXED | Heap enumerates equal represented crowding crossings and selects the same biological winner as Scan. |
| W13 | FIXED | The separate rounded exposure cap was removed. The sole positive-tolerance crowding death is retained. |
| W14 | PARTIAL | Original two-founder symmetry test passes. Batch membership remains dynamic and admits repeated newly scheduled opportunities. X12 |
| W15 | PARTIAL | Original three zero-duration reproductions pass. Terminal crowding callbacks still execute. X15 |
| W16 | PARTIAL | Original large and `nextfloat` scalar grids pass. Indexed multiplication still loses representable grid points. X16 |
| W17 | FIXED | Initial quadratic parameter validation covers intrinsic, birth, and crowding channels, with initialization-action deferral. |
| W18 | PARTIAL | BigInt IDs and checked opportunity execution work. Abstract integer IDs remain falsely supported. X20 |
| W19 | FIXED | Founder-path inference requires `hi == 0 && lo >= 1`. |
| W20 | FIXED | Parent and pre-event population snapshots precede counter increment. |
| W21 | FIXED | Mate selection uses a separate snapshot and authoritative identity lookup. Vignette self-exclusion uses biological IDs. |
| W22 | PARTIAL | Piecewise rate and cull records are detached. Integrated birth callbacks retain authoritative records, and offspring snapshots can contaminate subsequent scheduling. X18–X19 |
| W23 | FIXED | Stable action ID, occurrence, and introduction ordinal preserve coupling across unrelated distinct-ID actions. |
| W24 | PARTIAL | Original dangling-parent reproduction is rejected with either logging configuration. Removal-created placeholders remain admissible in reconstructed solutions. X21 |
| W25 | FIXED | Parent cardinality, parent birth chronology, known death chronology, and DAG validation are enforced. |
| W26 | FIXED | Historical completeness and future-time guards execute before empty-graph return. |
| W27 | PARTIAL | Interrupted exact batches are rejected. Rounded historical timestamps and missing completed-time censuses remain. X14, X17 |
| W28 | PARTIAL | Original conflicting two-component example rejects both orders. Duplicate signatures within one component bypass the check. X13 |
| W29 | FIXED | Both original net-entry counterexamples disable unsupported transmission trees. |
| W30 | FIXED | Autonomous transitions inside the represented subsystem require continuation across all three exit lists. |
| W31 | FIXED | Explicit removal of the consumed susceptible source is accepted, with actual nonzero infectors verified. |
| W32 | FIXED | Biparental cardinality is checked before indexing. Malformed rules raise `ArgumentError`. |
| W33 | PARTIAL | Noncollinear endpoints, nonempty births, tie timestamps, indexed tags, and deep chains improved. Weak assertions and removed independent coverage remain. X24 |
| W34 | PARTIAL | Bottom-up compaction is implemented. Knot-complexity and whole-solver claims remain inaccurate. X25 |
| W35 | FIXED | All four lifted reaction checks, exact tip sets, and per-tip date assertions executed successfully. |
| W36 | FIXED | Literal founder encoding, pairwise probabilities, union bound, and small-risk Poisson qualification are correct. |
| W37 | PARTIAL | Newick lifecycle and completion documentation improved. Numerical certification and remediation claims remain too broad. X26 |

---

## 3. New or Remaining Findings

### Reproduction conventions

The following file abbreviations apply throughout.

| Abbreviation | File |
|---|---|
| ME | `src/marked_events.jl` |
| MI | `src/solvers/marked_individual.jl` |
| MD | `src/metadata.jl` |
| DSL | `src/dsl.jl` |
| TR | `test/test_adr009_010_audit_regressions.jl` |
| VG | `vignettes/30_marked_populations_and_remaster_lineages.qmd` |
| ADR | `lab/wiki/decisions/adr-009-marked-population-events.md` |
| LOG | `lab/wiki/log.md` |

The numerical and marked-solver examples below use these definitions.

```julia
using Sellke, Sellke.Experimental, SciMLBase

const X = Sellke.Experimental

B(i, j=1) = draw_exp(
    SellkeNoise(1, 1), LANE_MARK_BIRTH,
    founder_lineage_key(i), j
)

Q(opt, b=0., w=1.) =
    QuadraticRampHazard(b=b, r=0., w=w, optimum=opt)

O = ramp_hold_optimum()

reject(args...) = nothing
child(args...) = 0.

P(; kw...) = MarkedPopulationProblem(;
    initial_individuals = [founder_individual(1, 0.)],
    tspan = (0., 1.),
    clock_structure = SeparableClock(),
    offspring_mark = reject,
    kw...
)
```

Unless specified otherwise, solver results were reproduced with both `MarkedScanSolver()` and `MarkedHeapSolver()`.

The first founder's cumulative birth thresholds are

\[
0.7413478623407801,\quad
1.6392783998204559,\quad
1.8886738474770228,\quad
2.446108351634962,\quad
2.8466480810787154.
\]

### A. Critical numerical and stochastic failures

#### X01 — Critical — Constant-hazard inversion can require more than \(4\times10^{18}\) iterations

**ME:428–451**

```julia
invert_hazard(ConstantHazard(1.), 0., -1., 1., 1., nothing)
```

The unique mathematical crossing is zero. The initial candidate is also zero.

The new predecessor certification loop repeatedly calls `prevfloat` while the rounded exposure remains at least one.

For every representable

\[
-2^{-54}\le t\le0,
\]

the rounded subtraction used by `_ef_sub` gives

\[
\operatorname{fl}(t-(-1))=1.
\]

I verified both sides of this rounding boundary directly. The number of predecessor steps from zero to \(-2^{-54}\) is

```julia
Int(reinterpret(UInt64, 2.0^-54))
# 4363988038922010624
```

The full hanging call was deliberately not executed. The iteration count follows directly from its loop and the verified predicate.

**Recommended fix.** Replace unbounded predecessor/successor walks with bounded ordered-bit search and an error-controlled exposure comparison.

#### X02 — Critical — Double-double elapsed time still generates fictitious opportunities

**ME:455–478; MI:284–304, 1127–1135, 2028–2035**

```julia
p = P(
    initial_individuals = IndividualRecord{LineageKey,Float64}[],
    tspan = (-1e16, nextfloat(1.)),
    birth_rate = ConstantBirthRate(1e16),
    actions = [
        MarkedAction(1.,
            c -> introduce!(c, 0.; founder_id=1);
            can_introduce=true)
    ]
)
```

| Solver | Opportunities | Correct |
|---|---:|---:|
| Scan | 6 | 3 |
| Heap | 6 | 3 |

The available exposure is exactly

\[
10^{16}\operatorname{eps}(1)
=2.220446049250313.
\]

Only the first three cumulative thresholds fit.

The introduction's elapsed coordinate is `(1e16, 1.)`. The first positive wait disappears even from the low component.

```julia
X._dd_add(1e16, 1., B(1)/1e16, 0.)
# (1.0e16, 1.0)
```

The solver draws subsequent thresholds without consuming the corresponding elapsed time.

**Recommended fix.** Rebase at scheduled epochs, preserve local elapsed coordinates, and detect positive waits that fail to advance the represented clock.

#### X03 — Critical — Fixed 110-step relative bisection reverses biological event ordering

**ME:1134–1166; MI:518–525, 1351–1360**

```julia
p = P(
    tspan = (1e16, 1e16+2.),
    birth_hazard = Q(O, 1e60),
    intrinsic_hazard = ConstantHazard(1e50),
    offspring_mark = child
)
```

With `max_events=1`, both solvers execute an intrinsic death. Replacing the constant-valued quadratic birth hazard with `ConstantHazard(1e60)` makes both execute a birth.

The correct deadlines are approximately

\[
t_b=7.41348\times10^{-61},\qquad
t_d=1.60256\times10^{-50}.
\]

The birth must occur first.

The quadratic inversion instead returns

```julia
X._invert_hazard_rel_dd(
    Q(O,1e60), 0., 1e16, 0., 0., 2., 0., B(1), nothing
)
# (true, 1.5407439555097887e-33, 0.0)
```

That value is \(2/2^{110}\), the smallest positive upper endpoint reachable by the fixed arithmetic bisection.

**Recommended fix.** Use exponent-aware relative inversion with a termination criterion based on the represented bracket or a certified residual. Provide an analytic constant-rate path.

---

### B. High-severity hazard, scheduling, and lineage failures

#### X04 — High — Late introductions bypass the integrated-clock resolution protection

**ME:1093–1098, 1118–1129, 1324–1338, 1678–1690**

```julia
a = MarkedAction(1e16,
    c -> introduce!(c, 0.; founder_id=2);
    can_introduce=true)

p = P(
    initial_individuals = IndividualRecord{LineageKey,Float64}[],
    tspan = (0., 1e16+2.),
    actions = [a],
    birth_hazard = Q(O,1.)
)
```

| Birth hazard | Scan | Heap |
|---|---:|---:|
| `ConstantHazard(1.)` | 2 | 2 |
| `Q(O,1.)` | 1 | 1 |
| `(p,s,a,b)->b-a` | 1 | 1 |

All three receive positive support.

Founder 2's first cumulative waits are approximately `0.83925`, `0.91824`, and `2.23290`. Exactly two opportunities fit.

The quadratic fast path tests the original `t0`, which is zero, while the callback support check considers the entire simulation span. Neither protects the late two-unit interval.

**Recommended fix.** Evaluate time resolution against the current epoch and remaining exposure. Keep quadratic inversion relative whenever absolute conversion cannot preserve the local clock.

#### X05 — High — Integrated callbacks receive incorrect absolute interval endpoints

**ME:1214–1233, 1311–1333, 1406–1428**

The scheduled-time fix does not extend to all integrated callback arguments.

```julia
p = P(
    tspan = (.05, .21),
    birth_hazard = (p,s,a,b) ->
        max(0., b-max(a,prevfloat(.21))) / eps(.21)
)
```

Both solvers return zero opportunities. GeneralClock also returns zero.

The integrated exposure over this interval is exactly one, exceeding \(B_{1,1}\).

The elapsed representation is correct.

```julia
X._dd_sub(.21, 0., .05, 0.)
# (0.15999999999999998, 1.3877787807814457e-17)
```

However, the callback receives

```julia
(.05 + 0.15999999999999998) + 1.3877787807814457e-17
# 0.20999999999999996
```

This excludes the entire positive-exposure interval. The existing compensated `_dd_add` reconstructs `.21` correctly.

**Recommended fix.** Use compensated absolute reconstruction consistently, preserving original scheduled and horizon timestamps whenever available.

#### X06 — High — Stationary-point certification promotes an already-rounded slope

**ME:619–620, 854–867, 1063–1084**

```julia
h = Q(PiecewiseLinearOptimum([0,6], [0,2]), 0., .5)

invert_hazard(h, 1., 0., 6., 1., nothing)
# (true, 2.9999885559082036)
```

The exact optimum is \(\theta(t)=t/3\), giving

\[
H(u)=\int_0^u(1-t/3)^2\,dt
=1-(1-u/3)^3.
\]

The unique crossing of one occurs at \(u=3\).

The high-precision fallback constructs `v_bf` from the rounded `_EF` representation of \(1/3\). Higher precision subsequently solves a perturbed polynomial.

**Recommended fix.** Reconstruct the slope from the original knot coordinates in high precision whenever escalating, including stationary-point certification.

#### X07 — High — A mathematically exact integer endpoint is rejected by the 256-bit fallback

**ME:663–679, 961–977, 1013–1025, 1067–1070**

```julia
h = Q(PiecewiseLinearOptimum([0,19], [0,45]), 0., .5)

hazard_integral(h, 0., 0., 19., nothing)
# 12825.0

invert_hazard(h, 0., 0., 19., 12825., nothing)
# (false, 12825.0)
```

Exactly,

\[
H(19)=\frac{19\cdot45^2}{3}=12825.
\]

The internally evaluated 256-bit integral differs from the exact target by approximately

\[
-4.24485\times10^{-73}.
\]

The strict comparison rejects the endpoint before bisection.

**Recommended fix.** Use a certified comparison with directed bounds and an exact rational fallback for unresolved endpoint equality. Fixed precision alone cannot establish equality.

#### X08 — High — The hold phase loses the preserved ramp displacement

**ME:588–594, 607–610, 641–644**

```julia
h = Q(ramp_hold_optimum(
    initial=1e16, speed=1., stop=1.
))

hazard_integral(h, 1e16, 1., 2., nothing)
# 0.0

hazard_integral(h, 1e16, 0., 2., nothing)
# 0.16666666666666666
```

The mathematical hold optimum is \(10^{16}+1\). The squared mismatch remains one throughout `[1,2]`.

The correct integrals are

\[
H(1,2)=\frac12,\qquad
H(0,2)=\frac16+\frac12=\frac23.
\]

The stored exact slope protects the rising segment. The right-hand hold uses the rounded value `opt.values[end]`, which equals `1e16`.

**Recommended fix.** Preserve the endpoint's affine displacement or compensated value through the hold segment and use it when computing trait differences.

#### X09 — High — Quadratic absolute inversion returns a point before its crossing

**ME:1075–1084**

```julia
invert_hazard(Q(O,1.), 0., 1., 2., 1.25*eps(1.), nothing)
# (true, 1.0000000000000002)

invert_hazard(ConstantHazard(1.), 0., 1., 2.,
              1.25*eps(1.), nothing)
# (true, 1.0000000000000004)
```

The quadratic result accumulates only `eps(1.)`, strictly less than the target.

The fast path checks whether adding the offset returns exactly to `t0`. It omits verification of other downward-rounded absolute candidates.

**Recommended fix.** Certify the final absolute candidate and its predecessor against the original hazard.

#### X10 — High — Rounded constant exposure still creates nonexistent endpoint events

**ME:284–304, 435–450, 494–508; MI:293–304, 346–357**

```julia
r = 1.1
T = B(1)/r

BigFloat(T)*BigFloat(r) - BigFloat(B(1))
# -5.116328675143384...e-17
```

The available exposure is strictly insufficient.

| Configuration | Scan | Heap | Correct |
|---|---:|---:|---:|
| `birth_rate=ConstantBirthRate(1.1)` | 1 | 1 | 0 |
| `birth_hazard=Q(O,1.1)` | 0 | 0 | 0 |

Both problems use `tspan=(0.,T)`.

A separate public reproduction is

```julia
invert_hazard(ConstantHazard(1.), 0., 1., 1e16, 1e16, nothing)
# (true, 1.0e16)
```

The exact exposure is \(10^{16}-1\).

The `_EF` representation extends the exponent range but retains a rounded Float64 significand. The threshold comparison consequently accepts rounded equality.

**Recommended fix.** Retain product and subtraction residuals during comparisons, with adaptive precision for uncertain signs.

#### X11 — High — Redundant breakpoints still suppress exact endpoint opportunities

**MI:720–730, 839–855, 909–925, 1792–1809**

Two independent reproductions were executed.

**GeneralClock**

```julia
P(
    birth_rate = ConstantBirthRate(B(1)),
    hazard_knots_fn = e -> (.07,),
    clock_structure = GeneralClock()
)
```

Without the knot, the result is one opportunity. With the knot, the result is zero.

The exact cumulative exposure is \(B_{1,1}\). The separately rounded quantities are

```julia
B(1)*(1-.07)       # 0.6894535119769254
B(1)-B(1)*.07      # 0.6894535119769255
```

**SeparableClock**

```julia
P(
    tspan = (0., B(1)),
    birth_rate = ConstantBirthRate(1.),
    actions = [
        MarkedAction(i/10, c -> nothing) for i in 1:7
    ]
)
```

Both engines return zero opportunities instead of one.

The first case loses information before compensated accumulation. The second repeatedly subtracts rounded exposure during default `:all` clock invalidation.

**Recommended fix.** Preserve reference deadlines for unchanged clocks and carry accurate exposure residuals across actual parameter changes.

#### X12 — High — Positive tolerance admits repeated future events into the same batch

**MI:746–790, 1127–1135, 1598–1647, 2028–2035**

```julia
p = P(
    tspan = (0., 2.),
    birth_rate = ConstantBirthRate(1.)
)
```

| `tie_tol` | Scan opportunities | Heap opportunities |
|---:|---:|---:|
| `0` | 3 | 3 |
| `1` | 5 | 5 |

There is only one reproductive individual, and all offspring are rejected. No second candidate exists when the initial batch is formed.

The solvers retain the batch's time cap, then admit freshly generated deadlines into the same batch. Subsequent waits are scheduled from the unchanged execution time.

With accepted offspring and `max_events=6`, both engines executed six births at exactly `0.7413478623407801`.

The previous GeneralClock case also persists. With rates

```julia
(p,s,t) -> s.n_alive == 2 ? p.mark : 0.
```

and founder marks `B(1)/.99` and `B(2)`, tolerance `.02` produces only one birth.

**Recommended fix.** Capture the original batch membership using biological identity, channel, generation, and opportunity ordinal. Exclude newly scheduled opportunities from that batch and specify the revalidation semantics.

#### X13 — High — Duplicate reaction signatures bypass composition conflict detection

**MD:295–335, 382–395; DSL:2099–2102**

```julia
a = @sellke_component begin
    β, S + I:p --> I:p + E:p
    β, S:s + I:p --> I:p + E:(s,p)
end

b = @sellke_component begin
    β, S:s + I:p --> I:p + E:(s,p)
end
```

Both composition orders complete successfully.

| Operation | Adapted reactions | Stored rules | Linked rule |
|---|---:|---:|---|
| `complete(sellke_extend(a,b))` | 1 | 2 | Biparental |
| `complete(sellke_extend(b,a))` | 1 | 1 | Transmission |

The signature maps store one `(tag, rule)` tuple per structural signature. The second same-signature reaction overwrites the first before cross-component validation.

Consequently, incompatible lineage metadata can still be silently discarded, contradicting the updated DSL guarantee.

**Recommended fix.** Group every tagged reaction by structural signature, validate all rules within and across components, and verify one-to-one linkage after merging.

#### X14 — High — Historical Newick still includes births occurring after the requested instant

**MI:361–367, 822–823, 1147–1177, 1721–1722, 2047–2070; ME:2399–2411**

```julia
p = P(
    tspan = (1e16, 1e16+2.),
    initial_individuals = [
        founder_individual(1, 1.; birth_time=1e16)
    ],
    birth_rate = (p,s,t) -> p.mark,
    offspring_mark = child
)
```

With pedigree and event logging enabled, and `census_timing=:post_action`, both solvers produce

```julia
s.n
# [1, 4]

to_newick(s; t_end=1e16, extant_only=true)
# "(ind_2:0.0,ind_1:0.0);"
```

The first child is born after approximately `0.74135` elapsed time. Its stored absolute birth time rounds back to `1e16`.

The historical export includes two individuals at an instant when the solver's census correctly contains one.

**Recommended fix.** Preserve compensated relative birth, introduction, and removal coordinates for historical comparisons. Convert to Float64 only when formatting output.

---

### C. Medium-severity API, lifecycle, and observation failures

#### X15 — Medium — Terminal crowding-rate evaluation still accesses a nonexistent epoch

**MI:656–670, 1017–1027, 1540–1553, 1900–1909**

```julia
p = P(
    environment = 0.,
    crowding_rate = (s,t) -> Float64(s.environment),
    actions = [
        MarkedAction(1., c -> set_environment!(c,nothing))
    ]
)
```

Both solvers throw

```text
MethodError: no method matching Float64(::Nothing)
```

The entire positive-duration interval has zero crowding. The terminal action clears the environment after all exposure has elapsed.

Post-action validation correctly skips the terminal epoch, but the next loop iteration still evaluates `crowding_rate`.

**Recommended fix.** Guard all future-rate evaluations with positive remaining duration, while still processing already-exhausted thresholds and final censuses.

#### X16 — Medium — Scalar save-grid multiplication loses an exactly representable observation

**MI:75–99**

```julia
X._resolve_saveat(3333333333333333., -1e16, 1.)
```

Observed

```julia
[-1e16, -6666666666666667., -3333333333333334., 0., 1.]
```

The fourth point should be `-1.` because

\[
-10^{16}+3(3333333333333333)=-1.
\]

The product rounds to `1e16` before addition.

**Recommended fix.** Use fused multiply-add for indexed grid construction, supplemented by compensated or exact indexing when necessary.

#### X17 — Medium — A completed `MaxIters` instant loses its requested post-action census

**MI:813–818, 828–832, 1714–1718, 1727–1731**

```julia
p = P(
    tspan = (0.,2.),
    birth_rate = ConstantBirthRate(1.),
    offspring_mark = child
)

solve(p, MarkedHeapSolver(max_events=1);
      saveat=[0.,B(1),2.],
      census_timing=:post_action)
```

Both engines return

```julia
s.t                  # [0.0]
s.n                  # [1]
s.t_reached          # 0.7413478623407801
s.t_reached_complete # true
s.retcode            # MaxIters
```

The population at the completed first event is two. Its explicitly requested observation is absent.

The following candidate is strictly later, but the iteration-limit check exits before flushing the pending inclusive census.

**Recommended fix.** Emit outstanding observations through the current instant whenever `t_reached_complete` is true before returning `MaxIters`.

#### X18 — Medium — Integrated birth callbacks still receive authoritative records

**ME:1258–1268, 1311–1316, 1324–1333; MI:518–520, 723–724, 845–847, 1351–1353**

```julia
p = P(
    birth_hazard = (p,s,a,b) -> begin
        p.alive = false
        b-a
    end
)
```

Both solvers returned

```julia
s.n                     # [1, 1]
s.individuals[1].alive   # false
```

The authoritative mask and returned biological record disagree.

A nonmutating callback retaining its first record also observes `birth_count` change from zero to one later in the simulation.

The W22 fix detaches piecewise rate arguments, but the integrated branch passes the original slot record.

**Recommended fix.** Supply detached or immutable records consistently to every user-integrated birth callback.

#### X19 — Medium — Offspring callback mutations alter subsequent parent scheduling

**MI:1122–1135, 2023–2035**

```julia
p = P(
    environment = [1.],
    tspan = (0.,2.),
    birth_hazard = (p,s,a,b) -> s.environment[1]*(b-a),
    offspring_mark = (p,q,s,t,d) -> begin
        s.environment[1] = 0.
        nothing
    end
)
```

Both engines return one opportunity. With an otherwise identical rejection callback that leaves the detached environment untouched, three opportunities fit.

The authoritative environment remains `[1.]`. The solver reuses the offspring callback's `pre_state` to schedule the parent's next integrated birth.

**Recommended fix.** Construct scheduling state independently from callback-exposed snapshots or compute the next parent deadline using an isolated authoritative environment.

#### X20 — Medium — `supports` certifies abstract integer IDs that fail during allocation

**ME:1644–1646; MI:29–53, 458, 1139, 1291, 2039**

```julia
r = IndividualRecord{Integer,Float64}(
    1, founder_lineage_key(1), nothing, nothing,
    0., 0., 0, true, nothing
)

p = P(
    initial_individuals = [r],
    birth_rate = ConstantBirthRate(1.),
    offspring_mark = child
)
```

Both support checks return

```julia
SupportReport(true, String[])
```

Both solves subsequently throw `ArgumentError` during child allocation.

`_init_id_counter(Integer, ...)` produces `RefValue{Int64}`, while the allocator requires `RefValue{Integer}`. Parametric invariance prevents the intended method from matching.

**Recommended fix.** Require supported concrete integer ID types or explicitly construct a correctly typed counter.

#### X21 — Medium — Removal-created pedigree placeholders still receive invented birth times

**ME:2073–2082, 2104–2113, 2118–2159**

This reproduction concerns the public solution reconstruction constructors and incomplete event histories.

Construct a solution with one surviving child, ID 2, whose declared parent is ID 1. Supply a removal event for ID 1 at `.9`, without any authoritative birth, introduction, or founder record for that parent.

```julia
e = EventRecord{Int,Float64}(
    .9, :cull, 1, nothing, nothing, 0, 2, 1, :cull, 0.
)

r = IndividualRecord(
    2, founder_lineage_key(2), 0.;
    parent1=1, birth_time=.3
)
```

Using the ten-argument `MarkedPopulationSolution{Int,Float64,Int}` constructor with `[e]` and `[r]`, reconstruction produces

```julia
[(n.id,n.birth_time,n.birth_authoritative)
 for n in X._reconstruct_pedigree_nodes(sol)]

# [(1, 0.0, false), (2, 0.3, true)]
```

Nevertheless,

```julia
to_newick(sol; t_end=.1, extant_only=true)
# "(ind_1:0.1);"
```

The missing birth time is silently assigned `t0`. The topological validation checks membership without requiring authoritative origin.

**Recommended fix.** Reject unresolved `birth_authoritative=false` records for exact dated reconstruction or explicitly expose incomplete ancestry.

#### X22 — Medium — Initially dead individuals receive fabricated complete-tree lifetimes

**ME:1591–1599, 2033–2041, 2402–2408, 2434–2437**

```julia
p = P(initial_individuals=[
    IndividualRecord(
        1, founder_lineage_key(1), 0.; alive=false
    )
])

s = solve(p, MarkedHeapSolver(); save_pedigree=true)
```

Both engines produce

```julia
s.n
# [0, 0]

to_newick(s)
# "(ind_1:1.0);"
```

The individual is already dead at simulation start. Reconstruction gives it `death_time=Inf`, then substitutes the query horizon as its terminal date.

A one-unit lifetime extending through the entire simulation contradicts the known initial status.

**Recommended fix.** Require known death dates for initially dead records when exporting exact dated histories, or reject that export with an explicit incomplete-history diagnostic.

---

### D. Low-severity API and regression deficiencies

#### X23 — Low — Signed-zero canonicalization remains incomplete in public integrated helpers

**ME:1258–1268, 1281–1304, 1352–1362, 1375–1397**

For a single-record state `st`, use a callback selecting the rate epoch through `searchsortedlast`.

```julia
bh = (p,s,a,b) -> searchsortedlast([0.],a)*(b-a)
ci = (s,a,b)   -> searchsortedlast([0.],a)*(b-a)
```

Executed results for target `.5` and endpoint `1.`:

| Start | `invert_birth_hazard` | `invert_crowding_hazard` |
|---|---|---|
| `-0.0` | `(false, 0.0)` | `(false, 0.0)` |
| `+0.0` | `(true, 0.5)` | `(true, 0.5)` |

These public generic helpers forward raw initial endpoints to callbacks. The generic intrinsic-hazard implementation already canonicalizes them.

**Recommended fix.** Apply `_canon_time` consistently at the public birth and crowding integral/inversion boundaries.

#### X24 — Low — Regression and vignette assertions still accept demonstrably incorrect outputs

**TR:290–304, 670–684, 703–708; VG:394–414**

Four concrete verification gaps remain.

| Assertion | Incorrect implementation that passes |
|---|---|
| TR:304 | Both constant representations return one event instead of the mathematically required zero. |
| TR:684 | A deep-tree exporter returning `"();"` passes the balanced-parenthesis and terminator checks. |
| TR:708 | A merged system with one stored rule and no reaction linkage passes the dictionary-length assertion. |
| VG:394–414 | Two empty sexual streams satisfy parity, and a missing biparental Newick rejection does not fail the cell. |

The diff also removes independent prior checks for the 130-founder endpoint compaction example, state-dependent default solver selection, detached historical environments, and distinct-component stratification linkage.

**Recommended fix.** Restore independent regression oracles. Assert expected event counts, exact deep-tree leaf coverage, reaction-to-rule linkage, positive sexual birth counts, parental contribution identities, and the expected Newick exception.

---

### E. Documentation and algorithmic complexity

#### X25 — Doc — Hazard and solver complexity claims remain understated

**ME:14–19, 28–29, 51–53, 70–71, 612–620, 646–656, 941–977; MI:240–251, 1621–1685; VG:147–150; ADR:59–63**

The bottom-up heapification correction is valid. I verified that the vector constructor uses `heapify`.

Three separate complexity problems remain.

**Optimum traversal.** `_active_opt_breaks` visits knots and performs a binary search for each interior breakpoint. `_quad_ramp_interval_bf` likewise performs a binary segment lookup for successive knots.

With \(K\) active knots, the current worst-case traversal is

\[
\Theta(K\log K),
\]

rather than the documented \(O(K)\).

**Living snapshots.** `_build_state_snapshot` scans `eachindex(slots)`. After a large cull, one living individual may remain among \(S_{\rm alloc}\) slots. ADR's \(O(N)\) snapshot claim therefore fails.

**Tie enumeration.** With \(N\) equal represented deadlines, Heap removes and reinserts the tied candidates for successive winners. The number of candidate visits alone is at least

\[
N+(N-1)+\cdots+1=\Theta(N^2).
\]

The unqualified `O(log N)` solver docstrings omit this behavior as well as snapshot costs.

**Recommended fix.** Distinguish heap-operation, allocated-slot, knot-traversal, and batch-processing costs. Traverse optimum segments by index and retain explicit batches if stronger bounds are desired.

#### X26 — Doc — Certification and remediation guarantees exceed verified behavior

**ME:884–889, 1012–1015, 1067–1070, 1274–1275, 1368–1369; ADR:4, 63–69; VG:147–150; LOG:8–17**

The revised documentation correctly describes lifecycle-based historical reconstruction, actual simulation completion, literal founder encoding, and small-risk collision approximations.

The remaining inaccurate claims include:

| Claim | Confirmed contradiction |
|---|---|
| Certified leftmost constant inversion | X01, X10 |
| Exact or certified quadratic inversion | X03, X06–X09 |
| Fully protected relative integrated clocks | X02–X05 |
| Persistent simultaneous batching | X12 |
| Deferred terminal rate evaluation | X15 |
| Exact indexed scalar grids | X16 |
| Complete callback isolation | X18–X19 |
| Elimination of pedigree placeholders | X21 |
| Independent mathematical oracles for all W01–W33 | X24 |

The logged passing test results are compatible with these counterexamples. Passing the selected regressions does not establish the broader guarantees.

**Recommended fix.** Document the verified numerical regimes, remaining precision limitations, actual batching semantics, and history completeness requirements. Reserve certification language for comparisons with established error bounds.

---

## 4. Clean Files Certification

The following disposition covers all ten requested files.

| File | Verdict | Confirmed findings |
|---|---|---|
| `src/marked_events.jl` | NEEDS FIXES | X01–X10, X14, X18, X20–X23, X25–X26 |
| `src/solvers/marked_individual.jl` | NEEDS FIXES | X02–X04, X10–X12, X14–X20, X25 |
| `src/metadata.jl` | NEEDS FIXES | X13 |
| `src/dsl.jl` | DOC FIX | X13 |
| `src/solvers/individual.jl` | **CLEAN** | None |
| `src/noise.jl` | **CLEAN** | None |
| `vignettes/30_marked_populations_and_remaster_lineages.qmd` | COVERAGE / DOC FIX | X24–X26 |
| `test/test_adr009_010_audit_regressions.jl` | COVERAGE FIX | X24 |
| `lab/wiki/decisions/adr-009-marked-population-events.md` | DOC FIX | X25–X26 |
| `lab/wiki/log.md` | DOC FIX | X26 |

**CLEAN certification:** Within the requested scope, I found no remaining confirmed issue in `src/solvers/individual.jl` or `src/noise.jl`. The transmission guards resolve W29–W31, and the revised collision probability discussion resolves W36 under its stated mathematical assumptions.

**Release recommendation:** Retain the experimental designation. Prioritize X01–X03, followed by the remaining crossing, clock, batching, composition, and historical reconstruction defects before asserting unconditional numerical correctness or lineage-replay guarantees.