# Sellke.jl — Pass 4 verification audit

## 1. Executive Summary

| Item | Result |
|---|---|
| Audited commit | `fce98e054cc1bb15e7c09b00b23a743957991b8f` |
| Comparison commit | `b749c56` |
| Julia version | 1.13.4 |
| Files audited | 8 |
| Previous findings verified | 26 |
| Confirmed new or remaining findings | 23 |
| **Verdict** | **NEEDS FIXES** |

The commit resolves the original constant-inversion hang, several exact endpoint failures, the original late-introduction examples, and multiple callback and pedigree defects.

However, independent verification reproduces **nontermination, incorrect biological event ordering, Scan/Heap divergence, fictitious opportunities, missed exact crossings, and inconsistent historical phylogenies**.

### Previous finding disposition

| FIXED | PARTIAL | OPEN | Total |
|---:|---:|---:|---:|
| 8 | 18 | 0 | **26** |

`FIXED` means the previous correctness requirement holds within the verified contract. `PARTIAL` means the original reproduction was corrected but a confirmed related failure remains. `OPEN` means the principal original reproduction remains unresolved.

### New or remaining findings by severity

| Critical | High | Medium | Low | Doc | Total |
|---:|---:|---:|---:|---:|---:|
| 4 | 10 | 6 | 1 | 2 | **23** |

### CLEAN files

None of the eight scoped files qualifies for unconditional `CLEAN` certification in this pass. Three files have documentation-only findings.

### Executed verification

| Verification | Result |
|---|---:|
| Current audit regression suite | **201/201 passed** |
| Vignette 30 Julia cells, executed in memory with notebook-style soft scope | **7/7 completed** |
| Clonal Scan/Heap parity | 1,738 matching events |
| Maximum paired timestamp difference | 0 |
| Sexual Scan/Heap parity | 281 matching events |
| Complete/extant Newick tips | 912 / 56 |
| Maximum complete-tree date error | \(5.33\times10^{-15}\) |
| Extant ultrametric spread | \(1.78\times10^{-15}\) |
| Biparental contributions | 294 from 147 births |
| Independent terminal-action parity reproduction | **Scan 1, Heap 0** |
| Independent frozen-batch compaction reproduction | **Scan 186, Heap 187** |

I inspected the current source, the `b749c56..fce98e0` diff, the complete Pass 3 report, and the associated regression assertions. Numerical findings below were checked with Julia probes, mathematical derivations, or both.

**Read-only compliance:** No repository files were created, edited, or deleted. The tracked working tree remained identical to `HEAD`, and the pre-existing untracked files remained untouched. The audit report is delivered here in Markdown. I did not rerun the entire seven-file suite or documentation build recorded in `lab/wiki/log.md`.

---

## 2. Verification Matrix for X01–X26

| ID | Status | Brief verification note |
|---|---|---|
| X01 | FIXED | Constant inversion now uses bounded ordered-bit search and exact comparison. The original zero crossing returns immediately. |
| X02 | PARTIAL | Scheduled rebasing restores the original three opportunities. Positive waits can still disappear following stochastic births. Y04 |
| X03 | PARTIAL | Original constant-valued shifted quadratic reproduction passes. Absolute dispatch and the new 160-iteration relative inversion still reverse event ordering. Y02–Y03 |
| X04 | PARTIAL | Original late introduction returns two opportunities, and its raw callable is rejected. User-knot subintervals bypass the resolution check. Y08 |
| X05 | FIXED | Compensated absolute reconstruction reaches `.21` correctly. Generic integrated paths consistently use `_dd_abs_f64`. |
| X06 | PARTIAL | Original rational-slope stationary crossing returns exactly `3.0`. Rounded trait displacement can prevent stationary escalation entirely. Y09 |
| X07 | PARTIAL | Original integer endpoint `12825` succeeds. Another exact integer endpoint is rejected, and relative comparisons can accept insufficient exposure. Y09, Y12 |
| X08 | PARTIAL | The `1e16 + 1` hold is preserved. Larger exponent separation still destroys an exactly representable displacement. Y11 |
| X09 | PARTIAL | Original `1.25eps(1.)` candidate is corrected. Fixed-precision cancellation can still produce a crossing when no crossing exists. Y10 |
| X10 | PARTIAL | Both original constant endpoint reproductions pass. Integrated constant crowding still produces nonexistent endpoint events after a redundant knot. Y07 |
| X11 | PARTIAL | Original GeneralClock and SeparableClock examples pass. Quadratic birth and integrated crowding clocks still lose residual information. Y07 |
| X12 | PARTIAL | Frozen membership resolves both original scenarios. Heap compaction can reinsert an already captured opportunity. Y05 |
| X13 | PARTIAL | Original intra-component conflicts reject both orders. Duplicate linkage and tagged/untagged composition remain inconsistent. Y18–Y19 |
| X14 | PARTIAL | Original rounded birth is correctly excluded. Rounded removals, rebased births, branch lengths, and truncated solves remain inconsistent. Y13–Y15 |
| X15 | PARTIAL | Terminal crowding evaluation is guarded. A terminal user knot still invokes a future birth-rate callback. Y16 |
| X16 | PARTIAL | FMA restores the missing `-1.0` observation. The scalar grid can still loop indefinitely after integer-index overflow. Y01 |
| X17 | FIXED | Both solvers flush the requested completed-instant post-action census before returning `MaxIters`. |
| X18 | PARTIAL | Generic integrated birth records are detached. User trait callbacks under `QuadraticRampHazard` can still modify authoritative marks. Y17 |
| X19 | FIXED | Fresh scheduling snapshots prevent the original offspring-environment contamination. Both solvers execute three opportunities. |
| X20 | FIXED | Abstract integer IDs are rejected by `supports`. The allocation counter also uses `Ref{ID}` explicitly. |
| X21 | FIXED | Dated Newick reconstruction rejects removal-only placeholders lacking authoritative birth information. |
| X22 | FIXED | Initially dead founders without recorded death dates are rejected by `to_newick`. |
| X23 | FIXED | Generic birth and crowding helpers canonicalize signed-zero endpoints and inversion results. |
| X24 | PARTIAL | Numerical endpoint oracles, linkage checks, and sexual vignette assertions improved. The restored compaction test cannot exercise compaction, and deep-tip validation remains incomplete. Y21 |
| X25 | PARTIAL | Indexed segment traversal and frozen queues improve complexity. Full-vector precision checks and several solver costs remain omitted. Y22 |
| X26 | PARTIAL | Documentation is more qualified, but numerical certification, lifecycle completeness, and remediation claims still exceed verified behavior. Y23 |

---

## 3. New or Remaining Findings

### Reproduction conventions

The following abbreviations identify files throughout the findings.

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

The numerical examples use these definitions.

```julia
using Sellke, Sellke.Experimental, SciMLBase

const X = Sellke.Experimental

B(i=1, j=1) = draw_exp(
    SellkeNoise(1, 1), LANE_MARK_BIRTH,
    founder_lineage_key(i), j
)

D = draw_exp(
    SellkeNoise(1, 1), LANE_MARK_DEATH_INTRINSIC,
    founder_lineage_key(1), 1
)

C = draw_exp(
    SellkeNoise(1, 1), LANE_MARK_DEATH_CROWDING,
    founder_lineage_key(1), 1
)

Q(opt=ramp_hold_optimum(), b=0., w=1.) =
    QuadraticRampHazard(b=b, r=0., w=w, optimum=opt)

child(args...) = 0.
reject(args...) = nothing

P(; kw...) = MarkedPopulationProblem(;
    initial_individuals = [founder_individual(1, 0.)],
    tspan = (0., 1.),
    clock_structure = SeparableClock(),
    offspring_mark = reject,
    kw...
)
```

The verified first-founder thresholds are

\[
B=0.7413478623407801,\quad
D=1.602561400444967,\quad
C=2.04352041392065.
\]

Unless otherwise specified, solver reproductions were checked with both `MarkedScanSolver()` and `MarkedHeapSolver()`.

### A. Critical numerical and stochastic failures

#### Y01 — Critical — Scalar save-grid construction can loop indefinitely

**MI:75–104**

```julia
X._resolve_saveat(1e-20, 1e16, 1e16 + 2.)
```

The correct representable output contains only the two endpoints.

The loop increments a machine `Int` index and terminates when `k * dt` reaches the span or the rounded observation reaches the endpoint.

Even the largest positive machine integer cannot achieve either condition.

```julia
fma(Float64(typemax(Int)), 1e-20, 1e16)
# 1.0e16

X._exact_rate_span_cmp(
    1e-20, Float64(typemax(Int)), 0.,
    1e16 + 2., -1e16
)
# -1

typemax(Int) + 1
# -9223372036854775808
```

The maximum positive offset is approximately `0.09223`, below half an absolute ULP at `1e16`. Every machine-integer index therefore leaves the represented observation unchanged. The index wraps and repeats.

I verified the boundary predicates mathematically and with Julia. The infinite call itself was deliberately excluded.

**Recommended fix.** Jump directly to the next distinguishable observation using exact index arithmetic, and detect index overflow before incrementing.

---

#### Y02 — Critical — Absolute quadratic dispatch reverses event ordering on ordinary time spans

**ME:1339–1353; MI:552–559, 1572–1581**

```julia
p = P(
    tspan = (1., 3.),
    birth_hazard = Q(ramp_hold_optimum(), 1e60),
    intrinsic_hazard = ConstantHazard(1e50),
    offspring_mark = child
)
```

Run with `max_events=1` and `save_events=true`.

| Birth hazard | Scan first event | Heap first event |
|---|---|---|
| Constant-valued quadratic | Intrinsic death | Intrinsic death |
| `ConstantHazard(1e60)` | Birth | Birth |

The mathematical deadlines relative to the start are approximately

\[
u_b=7.41348\times10^{-61},\qquad
u_d=1.60256\times10^{-50}.
\]

The birth is earlier.

The quadratic path returns

```julia
X._invert_hazard_rel_dd(
    Q(ramp_hold_optimum(), 1e60),
    0., 1., 0., 0., 2., 0., B(), nothing
)
# (true, 2.220446049250313e-16, 0.0)
```

The fast-path eligibility test examines the entire interval's resolution. It does not establish whether the actual crossing offset survives conversion to absolute Float64 time.

**Recommended fix.** Keep solver deadlines relative through inversion. Dispatch to absolute arithmetic only when the actual crossing and its ordering can be preserved.

---

#### Y03 — Critical — The replacement 160-iteration relative solver can still return an unconverged upper bound

**ME:1408–1462**

```julia
o = ramp_hold_optimum(
    initial = 1.,
    speed = 1e150,
    t0 = 1e16
)

p = P(
    tspan = (1e16, 1e16 + 2.),
    birth_hazard = Q(o),
    intrinsic_hazard = ConstantHazard(1e50),
    offspring_mark = child
)
```

With `max_events=1`, both solvers execute an intrinsic death.

The integrated birth hazard is

\[
H(u)=\frac{u}{2}
+\frac{10^{150}u^2}{2}
+\frac{10^{300}u^3}{6}.
\]

Its first crossing is approximately

\[
u_b\approx(6B/10^{300})^{1/3}
\approx1.64\times10^{-100}.
\]

The intrinsic death deadline is approximately \(1.60\times10^{-50}\).

The internal quadratic inverse instead returns

```julia
(true, 2.0062343102998063e-38,
       1.1994752907947764e-54)
```

The positive initial derivative produces a poor linear seed. While the lower bracket remains zero, the geometric-bisection condition is unavailable. Alternating Newton and arithmetic bisection exhausts the fixed budget.

The implementation returns `hi_u` without checking whether convergence was achieved.

**Recommended fix.** Establish an exponent-aware bracket using the polynomial coefficients. Require a verified convergence condition or escalate before returning a crossing.

---

#### Y04 — Critical — Positive newborn waits disappear from the compensated clock

**ME:530–558, 1458–1466; MI:299–329, 1368–1399, 2421–2449**

```julia
p = P(
    birth_rate = (p,s,t) ->
        p.mark == 0 ? 1.1 : 1e60,
    offspring_mark = (args...) -> 1.,
    intrinsic_hazard = QuadraticRampHazard(
        b=0., r=0., w=1.,
        optimum=ramp_hold_optimum(),
        trait_of=x -> x*1e25
    )
)
```

Run with `max_events=2` and `save_events=true`.

Both solvers execute a birth followed by that child's intrinsic death at exactly the same compensated coordinate.

```julia
(0.6739526021279818, 4.651207886493985e-17)
```

The child's actual keyed thresholds are

```julia
birth_threshold = 0.9225634454522185
death_threshold = 0.09053824797983417
```

Consequently,

\[
u_b=9.22563\times10^{-61},
\qquad
u_d=\frac{0.09053825}{5\times10^{49}}
\approx1.81076\times10^{-51}.
\]

The child must reproduce before dying.

Both waits disappear when added to the existing double-double coordinate. The resulting artificial tie is resolved using the death-before-birth channel rank.

Scheduled epoch rebasing does not protect stochastic newborns.

**Recommended fix.** Detect every positive wait that fails to advance the clock. Rebase locally or retain a higher-precision deadline representation before comparing such events.

---

### B. High-severity solver, hazard, and historical reconstruction failures

#### Y05 — High — Heap compaction resurrects an opportunity already captured by a frozen batch

**MI:1656–1703, 1772–1854, 2022–2071**

```julia
p = P(
    initial_individuals = [
        founder_individual(i, i == 186 ? 0. : 100.)
        for i in 1:186
    ],
    birth_rate = (r,s,t) ->
        B(Int(r.lineage.lo)) * (r.mark == 0 ? 2 : 1),
    intrinsic_hazard = (z,a,b,e) -> z*(b-a)
)
```

Use `tie_tol=.6`.

| Result | Scan | Heap |
|---|---:|---:|
| Stochastic events | 186 | 187 |
| Surviving founder's `birth_count` | 1 | 2 |

The first 185 founders have intrinsic deadlines below `0.064`. Founder 186 has its first birth deadline at `.5`.

All belong to the initial batch. The remaining founders' birth deadlines are at `1.0`, outside that batch.

During batch removal processing, the declining population triggers heap compaction. The rebuild considers `birth_hit[186]` still valid and reinserts its already captured `.5` deadline.

The queued opportunity then executes and schedules a fresh clock without invalidating the reinserted entry.

The second genuine waiting time is

\[
\frac{2.448810861436008}
     {2(0.5431555519843088)}
>2.25,
\]

which cannot fit in the remaining simulation.

**Recommended fix.** Remove captured deadlines from the authoritative scheduling registry or defer compaction until the frozen batch has drained. Validate heap entries against opportunity ordinals as well as slot generations.

---

#### Y06 — High — Terminal actions discard tied Heap deadlines

**MI:401–408, 1603–1633, 2135–2188, 2273–2352**

```julia
p = P(
    birth_hazard = Q(ramp_hold_optimum(), B()),
    offspring_mark = child,
    actions = [MarkedAction(1., c -> nothing)]
)
```

Use `save_events=true` and `census_timing=:post_action`.

| Result | Scan | Heap |
|---|---|---|
| Event kinds | `[:action, :birth]` | `[:action]` |
| Census | `[1,2]` | `[1,1]` |

The birth threshold is exhausted exactly at the terminal action.

The same discrepancy occurs with

```julia
birth_rate = (r,s,t) -> B()
```

Terminal rebasing resets the current relative coordinate to zero. Because the action invalidates births, `maybe_rebase_epoch!` suppresses rebuilding the birth heap.

The subsequent replacement is guarded by `has_future_duration`, which is false.

The heap therefore retains the old deadline coordinate while the solver uses the new origin.

**Recommended fix.** Preserve and reinsert already exhausted deadlines during terminal rebasing, independently of future-rate initialization.

---

#### Y07 — High — Integrated residual rounding still creates and suppresses endpoint events

**ME:605–610, 1310–1329; MI:316–317, 342–344, 369–371, 1033–1048, 1063–1066, 2100–2103**

Three independent reproductions demonstrate the remaining defect.

**Quadratic birth**

```julia
P(
    birth_hazard = Q(ramp_hold_optimum(), B()),
    hazard_knots_fn = e -> (.01,)
)
```

**Integrated constant crowding**

```julia
P(
    crowding_integral = ConstantHazard(C),
    hazard_knots_fn = e -> (.01,)
)
```

**Insufficient constant crowding exposure**

```julia
P(
    tspan = (0., C/1.1),
    crowding_integral = ConstantHazard(1.1),
    hazard_knots_fn = e -> (.01,)
)
```

| Case | Without knot | With knot | Correct |
|---|---:|---:|---:|
| Quadratic birth | 1 | 0 | 1 |
| Constant crowding at exact endpoint | 1 | 0 | 1 |
| Constant crowding below threshold | 0 | 1 | 0 |

Both engines reproduce all three discrepancies.

For the third case,

\[
1.1\,T-C\approx-3.48392\times10^{-17}.
\]

There is insufficient exposure.

GeneralClock additionally loses an exact intrinsic death at `1.0` with `ConstantHazard(D)` and the redundant knot `.09`.

Integrated helper results are reduced to one Float64 before accumulation. Several inversion calls also collapse the residual using `hi + lo`.

**Recommended fix.** Carry both residual components through integrated exposure and inversion, including intrinsic and crowding channels. Preserve immutable deadlines across redundant breakpoints.

---

#### Y08 — High — User hazard knots bypass raw-callback resolution protection

**ME:1633–1644, 1986–2019; MI:114–137, 1056–1089, 2093–2131**

```julia
p = P(
    initial_individuals = [founder_individual(2, 0.)],
    tspan = (0., 1e16 + 2.),
    birth_hazard = (p,s,a,b) ->
        max(0., b-max(a,1e16)),
    hazard_knots_fn = e -> (1e16,)
)
```

Both support checks return

```julia
SupportReport(true, String[])
```

Both solvers execute one opportunity.

Founder 2's first two cumulative thresholds are approximately `.83925` and `.91824`. Its third exceeds two. The mathematically correct count is two.

`supports` constructs its resolution partition exclusively from scheduled actions and the simulation endpoints. The explicit hazard knot is omitted.

The terminal positive-exposure interval consequently uses an absolute-time callable with only its two endpoint values representable.

**Recommended fix.** Validate user-knot subintervals when they become known, including after environment changes. Reject insufficiently resolved absolute callbacks before scheduling them.

---

#### Y09 — High — Rounded optimum displacement defeats endpoint and stationary-point escalation

**ME:710–739, 1166–1195, 1258–1285**

```julia
h = Q(
    ramp_hold_optimum(initial=1., speed=2.0^-54),
    0., 2.0^-109
)

hazard_integral(h, 1., 1., 4., nothing)
# 9.0

invert_hazard(h, 1., 1., 4., 21., nothing)
# (false, 9.0)
```

The exact hazard is \(t^2\), because

\[
\frac{(2^{-54}t)^2}{2\cdot2^{-109}}=t^2.
\]

Therefore,

\[
H(1,4)=\frac{4^3-1}{3}=21.
\]

A separate stationary-endpoint reproduction is

```julia
h = Q(
    ramp_hold_optimum(initial=1., speed=eps(1.)),
    0., eps(1.)^2/2
)

invert_hazard(
    h, nextfloat(1.,3), 1.5, 3., 1.125, nothing
)
# (false, 0.375)
```

The exact hazard is \((3-t)^2\), and the stationary crossing occurs at `3.0`.

The fast path constructs the optimum itself with a rounded `_EF` significand before subtracting the trait. The resulting displacement error makes the computed integral appear far from the target, bypassing escalation.

**Recommended fix.** Compute the trait-relative affine displacement directly. Escalate when cancellation threatens that displacement, before deciding that the endpoint is insufficient.

---

#### Y10 — High — Fixed 256-bit coordinate cancellation invents an absolute crossing

**ME:744–773, 1202–1226**

```julia
h = Q(ramp_hold_optimum(
    initial = -1e100,
    t0 = -1e100,
    speed = 1.
))

invert_hazard(h, 1.5, 1., 2., .1, nothing)
# (true, 1.8434326653017494)
```

The mathematical optimum is exactly \(\theta(t)=t\).

Hence,

\[
H(1,2)
=\frac12\int_1^2(1.5-t)^2\,dt
=\frac1{24}
<0.1.
\]

The implementation's own rational integral independently confirms `1//24`.

The 256-bit evaluation loses the small displacement when subtracting quantities of order \(10^{100}\). Its incorrect result differs substantially from the target, so the near-equality rational fallback is never invoked.

**Recommended fix.** Use cancellation-aware precision selection or exact affine displacement evaluation. Bound errors in the original coordinate calculation before trusting a target comparison.

---

#### Y11 — High — Compensated hold construction still loses the entire ramp displacement

**ME:690–705**

```julia
o = ramp_hold_optimum(
    initial = 1e100,
    speed = 1.,
    stop = 1.
)

o.value_lo
# [0.0, 0.0]

hazard_integral(Q(o), 1e100, 1., 2., nothing)
# 0.0

invert_hazard(Q(o), 1e100, 1., 2., .5, nothing)
# (false, 0.0)
```

The exact hold displacement is one, so the correct integral is `.5`.

The constructor computes the combined endpoint at 256-bit precision before extracting the low component. Adding one to `1e100` already loses that displacement.

A two-component representation could store `(1e100, 1.)`, but the construction never recovers the second component.

**Recommended fix.** Preserve the affine displacement separately or derive the endpoint residual using exact arithmetic before conversion.

---

#### Y12 — High — Relative quadratic endpoint certification accepts a mathematically insufficient target

**ME:1357–1406**

```julia
h = QuadraticRampHazard(
    b = B()/2,
    r = 1e-100,
    w = 1.,
    optimum = ramp_hold_optimum()
)

p = P(
    tspan = (1e16, 1e16 + 2.),
    birth_hazard = h
)
```

| Operation | Result |
|---|---|
| Public absolute inversion | `(false, 0.7413478623407801)` |
| Scan opportunities | 1 |
| Heap opportunities | 1 |

The exact total exposure is

\[
2(B/2-10^{-100})=B-2\times10^{-100}<B.
\]

The relative implementation rounds `b-r` back to `b` at 256-bit precision.

Its segment search accepts `acc + dH >= target_bf` immediately. The rational fallback appears only inside the unsuccessful-search branch.

**Recommended fix.** Apply exact or rigorously bounded comparisons on both sides of uncertain segment boundaries, including apparent equality and apparent successful crossings.

---

#### Y13 — High — Rounded removal timestamps override accurate compensated death times

**ME:2427–2436, 2460–2469, 2475–2487, 2793–2798**

```julia
p = P(
    tspan = (1e16, 1e16 + 2.),
    initial_individuals = [
        founder_individual(1, 0.; birth_time=1e16)
    ],
    intrinsic_hazard = ConstantHazard(4.)
)

s = solve(p, MarkedHeapSolver();
          save_pedigree=true,
          census_timing=:post_action)
```

Both engines produce

```julia
s.n
# [1, 0]

s.lifecycle_dd
# [(:removal, ..., 0.40064035011124177, 0.0)]

to_newick(s; t_end=1e16, extant_only=true)
# "();"

to_newick(s)
# "(ind_1:0.0);"
```

The death occurs after approximately `.40064` elapsed units.

Reconstruction initially derives a zero elapsed death time from the rounded absolute removal timestamp. The compensated overlay replaces that timestamp only when its value is **earlier**.

The accurate positive death time is discarded.

**Recommended fix.** Make the compensated timestamp authoritative for its matching removal record. Resolve duplicate records at a consistent precision.

---

#### Y14 — High — Rebasing loses historical birth distinctions and corrupts branch lengths

**MI:395–399, 1396–1399, 2446–2449; ME:2776–2798, 2822–2827, 2871–2897**

```julia
a = MarkedAction(
    1.,
    c -> introduce!(c, 0.; founder_id=1);
    can_introduce=true
)

p = P(
    initial_individuals = IndividualRecord{LineageKey,Float64}[],
    tspan = (-1e16, nextfloat(1.)),
    birth_rate = ConstantBirthRate(1e16),
    offspring_mark = child,
    actions = [a]
)
```

With pedigree logging, post-action census, and `saveat=[1.,nextfloat(1.)]`, both solvers return

```julia
s.n
# [1, 11]

to_newick(s; t_end=1., extant_only=true)
# "(ind_2:0.0,ind_1:0.0);"
```

The first child is born strictly after the introduction. The census correctly reports one individual at `1.0`.

The lifecycle recording path converts local elapsed coordinates back to the original global origin.

```julia
X._dd_add(1e16, 1., B()/1e16, 0.)
# (1.0e16, 1.0)
```

That conversion loses the birth displacement.

A second reproduction uses the same introduction, zero birth rate, and `tspan=(-1e16,2.)`.

```julia
to_newick(s)
# "(ind_1:2.0);"
```

The true lifetime is exactly one. Reconstruction rounds the two relative timestamps separately before subtracting them.

**Recommended fix.** Store lifecycle times with their local epoch origins. Compute branch differences in compensated or exact coordinates before rounding the resulting duration.

---

### C. Medium-severity API, lifecycle, and composition failures

#### Y15 — Medium — Default Newick export loses a completed birth at a truncated horizon

**MI:1405–1414, 2455–2464; ME:2042–2045, 2748–2759, 2776–2792**

```julia
p = P(
    tspan = (1e16, 1e16 + 2.),
    initial_individuals = [
        founder_individual(1, 0.; birth_time=1e16)
    ],
    birth_rate = ConstantBirthRate(1.),
    offspring_mark = child
)

s = solve(p, MarkedHeapSolver(max_events=1);
          save_pedigree=true)
```

Both solvers return

```julia
s.t_reached
# 1.0e16

s.t_reached_complete
# true

length(s.individuals)
# 2

to_newick(s; extant_only=true)
# "(ind_1:0.0);"
```

The first completed birth has a positive relative timestamp. The solution stores the reached horizon only as a rounded absolute Float64.

Default export reconstructs the rounded horizon and excludes the completed child.

**Recommended fix.** Preserve the compensated reached coordinate in `MarkedPopulationSolution` and use it for default exports and completion checks.

---

#### Y16 — Medium — Terminal hazard knots still evaluate a nonexistent future birth-rate epoch

**MI:1056–1086, 2093–2128**

```julia
p = P(
    birth_rate = (r,s,t) ->
        t == 1. ? error("terminal") : 0.,
    hazard_knots_fn = e -> (1.,)
)
```

Both solvers throw

```text
ErrorException("terminal")
```

The rate is zero throughout the positive-duration interval.

The user-knot branch refreshes the birth rate unconditionally after reaching the terminal breakpoint. The newly added `has_future_time` guards protect other branches.

**Recommended fix.** Skip future birth-rate evaluation at terminal knots while retaining exhausted thresholds and pending censuses.

---

#### Y17 — Medium — Integrated quadratic trait callbacks mutate authoritative marks

**ME:1252–1254, 1355–1356, 1610–1614, 1623–1628; MI:552–558, 1572–1579**

```julia
p = P(
    initial_individuals = [founder_individual(1, [0.])],
    birth_hazard = QuadraticRampHazard(
        b=0., r=0., w=1.,
        optimum=ramp_hold_optimum(),
        trait_of=x -> (x[1]=7.; 0.)
    )
)
```

Both engines return

```julia
solve(p, alg).individuals[1].mark
# [7.0]
```

The original generic birth-callback reproduction is fixed through `_detach_record`.

The specialized `AbstractIntrinsicHazard` dispatch still passes `rec.mark` directly into the user-supplied `trait_of` function. A mutable biological mark escapes the intended isolation boundary.

**Recommended fix.** Evaluate user trait functions against detached marks or provide an immutable trait-extraction interface. Apply the same protection consistently across birth and intrinsic channels.

---

#### Y18 — Medium — Duplicate lineage rules survive composition with a metadata-free component

**MD:320–350, 389–402; DSL:2095–2103**

```julia
using Catalyst

a = @sellke_component begin
    β, S + I:p --> I:p + E:p
    β, S + I:p --> I:p + E:p
end

b = Catalyst.@network_component begin
    γ, I --> R
end
```

Both composition orders produce two stored lineage rules with only one surviving tagged reaction.

```julia
m = complete(sellke_extend(a,b))

length(get_lineage_rules(m))
# 2

[Sellke._rx_sellke_tag(r) for r in Catalyst.reactions(m)]
# [nothing, :sellke_lin_rx_1]
```

The exact generated symbol suffix depends on the session.

The conflict-detection pass correctly identifies the discarded duplicate tag. The early `m1 === nothing` or `m2 === nothing` return then copies the unfiltered metadata.

**Recommended fix.** Filter discarded duplicate tags before every return path and verify the surviving reaction-to-rule linkage.

---

#### Y19 — Medium — Tagged/untagged duplicate composition remains argument-order dependent

**MD:299–343; DSL:2099–2103**

```julia
a = @sellke_component begin
    β, S + I:p --> I:p + E:p
end

b = @sellke_component begin
    β, S + I --> I + E
end
```

Executed results:

| Operation | Result |
|---|---|
| `sellke_extend(a,b)` | `ArgumentError` for lost linkage |
| `complete(sellke_extend(b,a))` | One reaction and one linked lineage rule |

The two reactions have the same structural signature. Only one carries a lineage annotation.

Validation depends on which reaction metadata survives the underlying Catalyst merge.

**Recommended fix.** Define a symmetric policy for mixed tagged/untagged signatures. Either transfer the unique annotation to the merged reaction or reject both orders consistently.

---

#### Y20 — Medium — Structural signature construction breaks metadata-free Catalyst composition

**MD:260–264, 290–305, 345–350**

```julia
a = Catalyst.@network_component begin
    k0, 0.5Xx --> Yy
end

b = Catalyst.@network_component begin
    γ, I --> R
end

sellke_extend(a,b)
```

The current implementation throws

```text
InexactError(:Int64, (Int64, 0.5))
```

The underlying operation succeeds.

```julia
length(Catalyst.reactions(
    Sellke.ModelingToolkitBase.extend(a,b)
))
# 2
```

The new survivor-grouping pass computes `_rx_structural_sig` for every merged reaction before determining whether any lineage metadata exists. Its `Int(st)` conversion rejects fractional stoichiometry.

This is a regression in the metadata-free composition path. The previous implementation inspected surviving tags without requiring integer conversion for every reaction.

**Recommended fix.** Return early when both metadata objects are absent, and preserve Catalyst's stoichiometric representation when constructing signatures.

---

### D. Low-severity regression deficiencies

#### Y21 — Low — Restored compaction coverage cannot trigger compaction, and deep-tip coverage is incomplete

**TR:542–554, 979–995; MI:1657–1702**

The restored 130-founder test uses

```julia
birth_rate = ConstantBirthRate(0.)
crowding_rate = LinearCrowdingRate(10.)
```

I independently verified 123 deaths and seven survivors.

The birth and intrinsic heaps contain no scheduled entries. Every death consumes its own crowding entry. Consequently, the crowding heap size tracks the living count.

The compaction trigger is

```julia
length(heap) > max(128, 4*max(n_alive,1))
```

It cannot become true in this reproduction. The test passes even if heap rebuilding is broken, including the confirmed Y05 defect.

The deep-chain assertion also checks only:

```julia
length(deep_labels) == 25_000 &&
"ind_1" in deep_labels &&
"ind_25000" in deep_labels
```

A result replacing `ind_2` with `ind_25001` satisfies all three conditions.

**Recommended fix.** Construct a population with substantial stale heap entries and an independently calculated expected stream. Compare the entire deep-tree label set against the expected set and verify multiplicities.

---

### E. Documentation and algorithmic complexity

#### Y22 — Doc — Hazard and solver complexity claims remain understated

**ME:37–38, 52–54, 71–76, 1057–1060, 1166–1169, 1317–1319, 1343–1345; MI:252–265, 1657–1702, 2022–2062; VG:147–150; ADR:59–63, 69; LOG:8–15**

The indexed segment traversal is improved. Three complexity qualifications remain necessary.

**Optimum precision checks**

The implementation performs

```julia
any(!iszero, opt.value_lo)
```

over the complete vector.

For an ordinary `PiecewiseLinearOptimum`, every low component defaults to zero. An interval entirely inside one segment therefore scans all \(K\) entries even when \(K_{\mathrm{active}}=0\).

Worst-case complete-call complexity is at least

\[
\Omega(K),
\]

contradicting the unqualified \(O(\log K+K_{\mathrm{active}})\) evaluation and inversion claims.

**Heap compaction**

The `MarkedHeapSolver` docstring still describes `O(N)` compaction. Every rebuild scans `eachindex(slots)`, including unoccupied slots.

The applicable bound is

\[
O(S_{\mathrm{alloc}}+N).
\]

**Batch and event processing**

Heap capture removes stale entries in addition to live members. Draining births also constructs detached population snapshots.

For a batch containing \(B\) successful or rejected birth opportunities with population size remaining proportional to \(N\), the snapshot work alone is at least

\[
\Omega(BS_{\mathrm{alloc}}).
\]

The `O(B log N)` claim requires explicit restriction to the applicable queue operations, excluding stale-entry cleanup, compaction, and callback preparation.

**Recommended fix.** Cache whether compensated optimum values exist, qualify heap-operation bounds, and distinguish geometric traversal costs from complete solver and callback costs.

---

#### Y23 — Doc — Certification and remediation claims exceed verified behavior

**ME:441–442, 690–691, 894–919, 1057–1060, 1198–1199, 1342–1345, 2729–2741, 2776–2779; DSL:2099–2103; VG:147–150; ADR:59–69; LOG:8–16**

The new documentation accurately describes several implemented mechanisms. The following stronger claims remain contradicted by current behavior.

| Claim | Confirmed contradiction |
|---|---|
| Reliable exponent-aware relative quadratic inversion | Y02–Y03 |
| Protected positive waits through epoch rebasing | Y04 |
| Frozen opportunities captured and executed once | Y05 |
| Preserved terminal action and stochastic ordering | Y06 |
| Accurate integrated residuals across redundant knots | Y07 |
| Protected absolute-time callback subintervals | Y08 |
| Exact quadratic endpoint and stationary certification | Y09–Y12 |
| Exact compensated historical inclusion and branch lengths | Y13–Y15 |
| Consistent callback isolation | Y17 |
| Complete reaction-level metadata retention | Y18–Y19 |
| Restored independent compaction coverage | Y21 |
| Complete \(O(\log K+K_{\mathrm{active}})\) hazard evaluation | Y22 |

The logged passing regression results are compatible with these counterexamples. I reproduced the current audit suite's successful result independently.

**Recommended fix.** Document the actual precision limits, residual representation, batch-registry invariants, support-check partition, and historical timestamp requirements. Reserve certification terminology for comparisons with established error bounds.

---

## 4. Clean Files Certification

The following disposition covers every requested file.

| File | Verdict | Confirmed findings |
|---|---|---|
| `src/marked_events.jl` | NEEDS FIXES | Y02–Y04, Y07–Y15, Y17, Y22–Y23 |
| `src/solvers/marked_individual.jl` | NEEDS FIXES | Y01–Y08, Y14–Y17, Y22 |
| `src/metadata.jl` | NEEDS FIXES | Y18–Y20 |
| `src/dsl.jl` | DOC FIX | Y18–Y19, Y23 |
| `vignettes/30_marked_populations_and_remaster_lineages.qmd` | DOC FIX | Y22–Y23 |
| `test/test_adr009_010_audit_regressions.jl` | COVERAGE FIX | Y21 |
| `lab/wiki/decisions/adr-009-marked-population-events.md` | DOC FIX | Y22–Y23 |
| `lab/wiki/log.md` | DOC FIX | Y22–Y23 |

**CLEAN certification:** None of the eight scoped files has zero remaining confirmed issues under the requested mathematical, numerical, algorithmic, API, regression, and documentation criteria.

**Release recommendation:** Retain the experimental designation. Prioritize Y01–Y06, particularly nontermination and the independently reproduced Scan/Heap discrepancies, followed by the remaining numerical crossing and historical reconstruction defects. The existing 201 passing regression assertions provide a useful baseline for the next remediation pass.