# Follow-up verification audit — `e4f8f2e`

**Repository** `/Users/sdwfrost/Projects/sellke`  
**Commit** `e4f8f2ee0421708f86cc0e2ee26f6f3d87ca8431`  
**Julia** 1.13.4  
**Verdict — NEEDS FIXES**

## 1. Executive summary

The commit materially improves numerical range, clock handling, identity registration, pedigree reconstruction, and lineage metadata. Several examples that previously failed now produce mathematically correct results.

However, **the implementation still admits incorrect stochastic trajectories, nonexistent births and deaths, inconsistent Scan/Heap results, incorrect historical phylogenies, and transmission trees that contradict declared parentage.**

I reproduced all of the following.

- Five birth opportunities where exactly three fit in the simulation interval.
- Three births following a founder introduction at the final instant, with zero remaining exposure.
- A Scan/Heap population discrepancy caused by duplicate heap entries.
- A crowding death silently discarded by Heap under positive `tie_tol`.
- A quadratic hazard inverse throwing an internal numerical error at an exactly attainable endpoint.
- A sevenfold integral discrepancy caused by inserting a redundant, exactly collinear knot.
- A biparental reaction generating a fourteen-node transmission tree whose infectors are all zero.
- Component composition silently retaining different lineage semantics depending on argument order.

### Prior finding disposition

Severity follows the original V01–V40 report.

| Severity | FIXED | PARTIAL | OPEN | Total |
|---|---:|---:|---:|---:|
| Critical | 1 | 3 | 0 | 4 |
| High | 7 | 13 | 0 | 20 |
| Medium | 4 | 5 | 0 | 9 |
| Low | 1 | 2 | 0 | 3 |
| Doc | 2 | 2 | 0 | 4 |
| **Total** | **15** | **25** | **0** | **40** |

The original reproductions generally succeed. The `PARTIAL` classifications reflect surviving counterexamples to the corresponding broader correctness requirements.

### New and remaining findings

The following count treats the W findings as distinct failure mechanisms. Several address overlapping prior findings.

| Critical | High | Medium | Low | Doc | Total |
|---:|---:|---:|---:|---:|---:|
| 4 | 14 | 12 | 3 | 4 | **37** |

### Executed verification

| Verification | Result |
|---|---:|
| `test/test_adr009_010_audit_regressions.jl` | 117/117 passed |
| `test/test_marked_individual.jl` | 2,323/2,323 passed |
| `test/test_remaster_lineage.jl` | 452/452 passed |
| **Total targeted assertions** | **2,892/2,892 passed** |
| Vignette 30 Julia blocks | Completed |
| Clonal event parity | 1,738 matching events |
| Maximum paired timestamp difference | 0 |
| Sexual event parity | 281 matching events |
| Complete/extant parsed Newick tips | 912 / 56 |
| Extant ultrametric spread | \(1.78\times10^{-15}\) |
| Sexual parental contributions | 294 from 147 births |
| Coupled variance reduction | 1.87× |

I inspected the commit diff, prior report, current implementation, regression suites, relevant ADRs, and supporting classification and attribution paths. Counterexamples were executed in memory using existing compiled Julia modules.

The audit was strictly read-only. The tracked working tree remained identical to the audited commit. Existing untracked files were untouched.

---

## 2. Prior finding verification matrix

`FIXED` means the original correctness requirement passes within its stated contract. `PARTIAL` means a concrete related failure remains. `OPEN` would mean the principal original reproduction remains directly unresolved.

| ID | Status | Notes |
|---|---|---|
| V01 | PARTIAL | Iteration exhaustion fixed, mathematical crossing certification still fails. W01 |
| V02 | FIXED | Both extreme constant quadratic-rate examples pass. Public absolute-time reconstruction has a separate defect. |
| V03 | PARTIAL | Segment scaling works, but ramp construction and interpolation still lose finite differences. W03 |
| V04 | PARTIAL | Extreme slopes work internally. Signed-zero knots and endpoint construction remain incorrect. W03–W04 |
| V05 | PARTIAL | Constant redundant knots pass. Exact endpoint misses and inconsistent residual inversion remain. W03, W05 |
| V06 | FIXED | Ordered-bit search reaches adjacent representable endpoints for monotone finite callbacks. |
| V07 | FIXED | NaN rejected and positive infinity misses. Negative targets follow the zero-target convention. |
| V08 | PARTIAL | Integrated interfaces work at ordinary scales, but lose exposure at large epochs. W06, W09–W10, W17 |
| V09 | PARTIAL | Ordinary coincident knots pass. Reconstructed times and residual rounding can suppress events. W08–W09 |
| V10 | FIXED | Arbitrary closures default to GeneralClock. Default solver selection verified. |
| V11 | PARTIAL | Original endpoint reproduction passes. Nonzero epochs still permit different biological winners. W12 |
| V12 | PARTIAL | Separable ConstantBirthRate fast path works. GeneralClock and ConstantHazard remain knot-sensitive. W09 |
| V13 | FIXED | Cached deadline compaction preserves the original 130-founder endpoint example. |
| V14 | PARTIAL | Original constant-rate example passes. Integrated hazards and large elapsed epochs remain unsafe. W06–W07 |
| V15 | PARTIAL | Backward motion corrected. Exact and tolerant tie selection still disagree. W12–W14 |
| V16 | FIXED | Accepted births and introductions use checked registration. |
| V17 | FIXED | Historical environment snapshots are detached. |
| V18 | FIXED | Observable custom crowding integration continues during extinction. Its large accumulated value exposes W10. |
| V19 | PARTIAL | Earlier introductions are visible to later culls, but reused slots duplicate clocks. W04, W11 |
| V20 | PARTIAL | Initial rate deferral works. Knot callbacks and terminal epochs remain prematurely evaluated. W15 |
| V21 | PARTIAL | Original tiny grid passes. Other representable observations disappear. W16 |
| V22 | FIXED | `set_environment!` deep-copies replacements. |
| V23 | PARTIAL | High UInt64 and checked fixed-width allocation work. BigInt remains falsely certified. W18 |
| V24 | FIXED | Duplicate biparental tags rejected. Malformed single-parent shape has a diagnostic defect. W32 |
| V25 | PARTIAL | Returned mate record is authoritative, but callback-controlled snapshots remain shared. W21–W22 |
| V26 | PARTIAL | Lifecycle recording works with pedigree enabled. Empty reconstructed histories bypass guards. W26 |
| V27 | PARTIAL | Singleton cycle detection works. Placeholder ancestors and malformed parental relationships remain. W24–W25 |
| V28 | PARTIAL | Folded non-founder keys preserve unknown paths. Invalid founder-domain zero keys still fabricate paths. W19 |
| V29 | FIXED | Same-class and mixed-class pair formulas are correct. Large-population approximation needs qualification. W36 |
| V30 | FIXED | Both reported ambiguous cross-stratum reactions rejected. Ordinary lifted multisets verified. |
| V31 | PARTIAL | Distinct reactions compose correctly. Structurally identical reactions can lose incompatible lineage rules. W28 |
| V32 | PARTIAL | Driven infection catalyst swap rejected. Entry and autonomous paths bypass equivalent validation. W29–W31 |
| V33 | PARTIAL | Original driven-role bypass fixed. Net-entry biparental reactions remain accepted. W29 |
| V34 | FIXED | Both vignette comparisons check lengths and all event fields. |
| V35 | PARTIAL | Snapshot and sorting costs acknowledged, but compaction complexity remains understated. W34 |
| V36 | PARTIAL | Catalyst multiset checks improved. Newick identities and dated distances remain unchecked. W35 |
| V37 | PARTIAL | Ordinary future queries rejected. Interrupted simultaneous batches and empty graphs remain problematic. W26–W27 |
| V38 | FIXED | Structural equality, hash consistency, and dictionary retrieval verified. |
| V39 | PARTIAL | Four original examples strengthened, but vacuous assertions and removed coverage remain. W33 |
| V40 | FIXED | Unrepresentable elapsed spans rejected during construction. Representable spans still have W08. |

---

## 3. New or remaining findings

### Reproduction conventions

For compactness, the following abbreviations are used throughout.

| Abbreviation | File |
|---|---|
| `ME` | `src/marked_events.jl` |
| `MI` | `src/solvers/marked_individual.jl` |
| `SI` | `src/solvers/individual.jl` |
| `MD` | `src/metadata.jl` |
| `DSL` | `src/dsl.jl` |
| `ST` | `src/stratify.jl` |
| `NO` | `src/noise.jl` |
| `VG` | `vignettes/30_marked_populations_and_remaster_lineages.qmd` |
| `ADR` | `lab/wiki/decisions/adr-009-marked-population-events.md` |
| `TR` | `test/test_adr009_010_audit_regressions.jl` |

Unless otherwise specified, marked-solver examples use `SellkeNoise(1,1)`, zero background hazards, zero-mark offspring, and explicitly certified `SeparableClock()` when comparing both engines.

Let \(B_{i,j}\) denote founder \(i\)'s \(j\)-th birth threshold, \(D_i\) its intrinsic threshold, and \(C_i\) its crowding threshold.

Measured values include

\[
\begin{aligned}
B_{1,1}&=0.7413478623407801,\\
B_{2,1}&=0.8392547277978415,\\
B_{3,1}&=0.040895397406467214,\\
D_1&=1.602561400444967,\\
C_1&=2.04352041392065,\\
C_2&=0.04265871520617123.
\end{aligned}
\]

### A. Extended-exponent arithmetic and hazard inversion

The completed-square identity is algebraically correct. With \(a=b-r\),

\[
H(u)=au+\frac{u}{2w}
\left[\left(x-\frac{vu}{2}\right)^2+\frac{(vu)^2}{12}\right].
\]

The `_EF` representation extends exponent range while retaining a Float64 significand. It does not provide exact multiplication, division, interpolation, or comparison against the mathematical polynomial.

I found no independent defect in normalized finite `_ef_cmp` or the basic `_ef_twosum` decomposition. The 128-iteration alternating bisection bound is sufficient to reach adjacent positive Float64 offsets. The remaining errors arise from the evaluated functions and their use.

#### W01 — High — Certified quadratic inversion uses a nonmonotone floating-point predicate

**ME:553–564, 583–605, 655–695**

```julia
_invert_quad_ramp_seg(2., 3., 3., 0., 1., 1.5)
# (true, 0.9999959349474142)
```

Exactly,

\[
H(u)=\frac32[1-(1-u)^3].
\]

Consequently, \(H(u)=1.5\) has the unique root \(u=1\).

The computed integral at the returned value is `1.5`, while at its immediate successor it is `1.4999999999999998`. The numerical crossing predicate actually reverses.

The bracket certifies a rounded evaluation, and even that predicate lacks the monotonicity required by bisection.

**Fix.** Use an error-bounded comparison with adaptive higher precision near uncertain crossings and stationary points.

#### W02 — Critical — Absolute inversion can overflow a finite root or return a zero-exposure crossing

**ME:422–435, 842–845, 878–881**

Executed examples:

| Hazard and arguments | Returned time | Required time |
|---|---:|---:|
| Constant rate `0.5`, interval `[-1e308,1e308]`, target `9.5e307` | `1e308` | approximately `9e307` |
| Constant rate `2`, interval `[0,1]`, target `nextfloat(0.)` | `0` | `nextfloat(0.)` |
| Unit rate, interval `[1e16,1e16+2]`, target `1` | `1e16` | `1e16+2` |

The first interval has a finite crossing because

\[
-10^{308}+\frac{9.5\times10^{307}}{0.5}=9\times10^{307}.
\]

The intermediate offset overflows before adding the negative start time. In the other examples, rounding returns a point with zero accumulated hazard.

A constant-valued `QuadraticRampHazard` reproduces the third failure.

**Fix.** Perform inversion directly in ordered absolute-time coordinates when offset conversion loses range or precision. Verify the returned crossing and its predecessor.

#### W03 — High — Interpolation cancellation breaks redundant-knot invariance

**ME:280–294, 489–490, 514–516, 521–537, 766–808**

Construct two mathematically identical optima:

```julia
a = PiecewiseLinearOptimum([-1e16, 1.], [-1e16, 1.])
b = PiecewiseLinearOptimum([-1e16, 0., 1.], [-1e16, 0., 1.])
```

Both describe \(\theta(t)=t\).

For \(z=a_{\rm hazard}=0,w=1\), integrating over `[0.5,1]` gives

| Optimum | Computed integral |
|---|---:|
| `a` | `0.020833333333333332` |
| `b` | `0.14583333333333334` |

The correct answer is \(7/48\). The first representation evaluates `a(0.5)` as zero because the intermediate displacement loses `0.5`.

Two further failures:

- `ramp_hold_optimum(initial=1e16,speed=1.,stop=1.)` loses the entire ramp and returns zero matching-trait hazard instead of \(1/6\).
- `ramp_hold_optimum(t0=-1e308,stop=1e308,speed=.1)` throws despite the finite mathematical endpoint \(2\times10^{307}\).

**Fix.** Preserve affine displacement and slope independently, evaluate from the nearer endpoint, and use compensated differences before squaring.

#### W04 — High — Signed zero changes knot interpretation and action ordering

**ME:364–372, 533–536, 766–781, 1282–1284**

```julia
opt = PiecewiseLinearOptimum([-1.,0.,1.], [0.,0.,1.])
```

For zero baseline and trait, with `w=1`:

| Interval | Integral |
|---|---:|
| `[-0.0,1.0]` | `0.0` |
| `[+0.0,1.0]` | `1/6` |

`searchsortedlast` distinguishes the signed zeros, while the breakpoint comparison treats them as equal. The correct segment is skipped.

Separately, declaring an introduction at `+0.0` followed by a cull at `-0.0` leaves one survivor in both engines. Sorting reverses their declared order.

The ordered-bit mapping also canonicalizes `-0.0` to `+0.0`, so its documented bijection is false.

**Fix.** Canonicalize all temporal zeros at API boundaries and use a consistent numerical ordering throughout.

#### W05 — High — Exact endpoint crossings can miss or throw

**ME:357–361, 553–564, 837–845, 870–881**

Two independent reproductions with \(z=a=0\).

**Single segment.** Knots `[0,15]`, optimum values `[0,7]`, `w=1`.

\[
H(15)=\frac{15(7^2)}6=122.5.
\]

Julia returned `122.49999999999999` and rejected target `122.5`.

**Two segments.** Knots `[0,1,2]`, values `[0,15,12]`, `w=43`.

\[
H(2)=\frac{225+225+180+144}{6(43)}=3.
\]

The forward integral returns exactly `3.0`. Inversion at target `3.0` throws:

```text
Internal numerical error inverting QuadraticRampHazard segment [1.0, 2.0].
```

The rounded second-segment integral is `2.127906976744186`, while subtraction of the first segment from the target gives `2.1279069767441863`.

Compensated summation cannot recover errors already introduced by segment evaluation or inconsistent residual rounding.

**Fix.** Use the same compensated cumulative comparison during inversion, with adaptive precision for ambiguous endpoint comparisons.

---

### B. Integrated clocks and stochastic solver mechanics

#### W06 — Critical — Nonconstant integrated hazards revert to lossy absolute time

**ME:940–950, 1020–1036, 1101–1117; MI:259–267, 550–583, 909–945, 1121–1128, 1673–1704**

Use `[1e16,1e16+2]`, one unit-rate founder, and reject every offspring so only the original parent reproduces.

The first cumulative birth waits are

\[
0.74135,\quad1.63928,\quad1.88867,\quad2.44611,\quad2.84665.
\]

Exactly three opportunities fit.

| Birth representation | Scan | Heap |
|---|---:|---:|
| Integrated callable `b-a` | 1 | 1 |
| Constant-valued `QuadraticRampHazard` | 5 | 5 |
| Mathematically required | 3 | 3 |

The generic callable rounds the first crossing to the endpoint. The quadratic implementation repeatedly rounds crossings back to the start.

With unit birth rate and a constant-valued quadratic intrinsic rate of two, both engines also kill the founder before its first birth. The correct ordering is \(0.74135< D_1/2=0.80128\).

**Fix.** Provide genuinely relative integrated hazard evaluation and inversion. Reject intervals whose user callback representation cannot resolve the required simulation times.

#### W07 — Critical — Large elapsed clocks and endpoint introductions generate fictitious events

**MI:254–268, 284–299, 575–584, 831–848, 1578–1599, 1670–1677**

Introduce founder 2 at `1e16` in a simulation starting at zero and ending at `1e16+2`. Give it unit birth rate and sterile children.

Its first three cumulative waits are approximately `0.83925`, `0.91824`, and `2.23290`.

Both solvers execute **four births instead of two**.

A smaller-time reproduction is even more decisive. Start empty, introduce an individual exactly at `t_end=1`, and use `ConstantBirthRate(1e20)`.

Both engines execute three births and return `MaxIters` when limited to three events. The correct birth count is zero.

The computation `τ_ref + E_b / bi` rounds back to `τ_ref`, even when no positive-duration interval remains. The crowding-rate path similarly kills a terminal introduction with no exposure.

**Fix.** Compare residual exposure with remaining duration before adding deadlines. Use local epoch rebasing or compensated time for positive waits that round away.

#### W08 — High — Relative conversion changes scheduled times and merges distinct actions

**MI:104–129, 302–305, 330–331, 406–407, 660–696, 1017–1018, 1097–1098, 1409–1447**

Use `tspan=(0.05,1.)`, a knot and no-op action at `0.21`, and birth rate

```julia
(p,s,t) -> t < 0.21 ? 0.0 : 1.0
```

The reconstructed time is

```julia
0.05 + (0.21 - 0.05)
# 0.20999999999999996
```

Both engines evaluate the old rate and produce no birth. The required first birth is `0.9513478623407801`. Default GeneralClock also fails.

With `tspan=(-1e16,1.)`, separate actions at zero and one both execute at one. A post-action census requested at zero already reflects the later cull.

**Fix.** Preserve original absolute action and knot timestamps alongside compensated elapsed coordinates. Never infer equality of scheduled instants solely from rounded offsets.

#### W09 — High — Redundant knots and inconsistent crossing arithmetic still delete or create events

**MI:254–299, 643–683, 708–733, 1412–1435, 1457–1482**

Executed cases:

| Configuration | Observed | Correct |
|---|---:|---:|
| `birth_hazard=ConstantHazard(1.)`, horizon \(B_{1,1}\), knots `.1` through `.7` | 0 births | 1 |
| Default GeneralClock, `ConstantBirthRate(1.)`, founder 9, horizon \(B_{9,1}\), same knots | 0 births | 1 |
| Unit crowding, founder 19, horizon \(C_{19}\), knot \(C_{19}/3\) | 0 deaths | 1 |

The final example satisfies

```julia
C19 = 1.9182807142859153
C19/3 + (C19 - C19/3)
# 1.9182807142859155
```

Another discrepancy arises with rate `2.7` and horizon \(B_{1,1}/2.7\). The exact represented exposure is below the threshold by \(6.22\times10^{-17}\). `ConstantBirthRate` fires and `ConstantHazard` misses.

**Fix.** Preserve reference deadlines for unchanged rates and use a common exposure-based crossing predicate across all channels and representations.

#### W10 — High — Large accumulated crowding exposure kills newborns immediately

**MI:289–293, 645, 786, 928, 1407, 1533, 1692**

Start empty with

```julia
crowding_rate = (s,t) -> s.n_alive == 0 ? 1e20 : 0.
```

Introduce founder 2 at `0.5`.

At introduction, \(C=5\times10^{19}\), so

\[
\operatorname{fl}(C+C_2)=C.
\]

Both solvers register an immediate crowding death, although the individual experiences zero crowding hazard throughout its lifetime.

The equivalent integrated callable reproduces the failure.

**Fix.** Store crowding targets relative to a rebased shared clock, or retain compensated high/low components for both exposure and targets.

#### W11 — Critical — Tied introduction, cull, and reintroduction duplicate heap births

**MI:1198–1208, 1485–1486, 1508–1514, 1534–1535, 1584–1599, 1622–1625, 1657–1677**

Use three actions at `0.1`, all with `invalidates=:none`:

1. Introduce founder 2.
2. Cull everyone.
3. Introduce founder 3.

Set the constant birth rate to \(B_{3,1}/0.8\).

| Solver | Birth times | Final population |
|---|---|---:|
| Scan | `[0.9]` | 2 |
| Heap | `[0.9,0.9]` | 3 |

The pending introduction array stores slot indices. A culled slot is recycled and appears twice. Both entries receive the replacement individual's current generation.

The first parent birth does not invalidate the duplicate entry, which fires again immediately.

**Fix.** Store `(slot,generation)` in the pending list, discard stale generations, and enforce one valid clock entry per individual per channel.

#### W12 — High — Zero-tolerance crowding ties select different biological winners

**MI:565–570, 596–610, 1285–1313**

Use founders 1 and 2 with

```julia
crowding_integral =
    (s,a,b) -> 1e18 * max(0., b - max(a,0.5))
```

Both thresholds cross at the first representable time after `0.5`.

| Solver | Death order |
|---|---|
| Scan | 1, 2 |
| Heap | 2, 1 |

Scan orders equal represented deadlines by lineage. Heap exposes only the smallest exposure threshold.

With `max_events=1`, the engines retain different surviving individuals. I reproduced the disagreement at nonzero and negative initial epochs as well.

**Fix.** Enumerate all crowding entries mapping to the earliest represented crossing, including when `tie_tol == 0`.

#### W13 — High — Positive tie tolerance can discard the only stochastic candidate

**MI:284–299, 1315–1335, 1377–1388**

Use founder 2, constant crowding rate `5.3`, horizon one, and `tie_tol=1e-20`.

```julia
t = C2 / 5.3
# 0.008048814189843628

t * 5.3
# 0.042658715206171226

C2
# 0.04265871520617123
```

The candidate calculation identifies a death. The heap's separate `C_cap` test excludes it because the recomputed exposure is one rounding unit smaller.

| Solver | Deaths | Final population |
|---|---:|---:|
| Scan | 1 | 0 |
| Heap | 0 | 1 |

Heap returns `Success`.

**Fix.** Include the established minimum candidate unconditionally and use one consistent crossing test for collecting additional candidates.

#### W14 — Medium — Tolerance selection does not implement a persistent simultaneous batch

**MI:596–615, 633–635, 1300–1373, 1397–1398**

For two founders with deadlines `0.99` and `1.0`, and tolerance `0.02`:

| Lower-lineage deadline | Observed timestamps |
|---|---|
| `1.0` | `[0.99,0.99]` |
| `0.99` | `[0.99,1.0]` |

The algorithm selects one winner, then recomputes the minimum. It does not retain the original batch.

With a GeneralClock birth rate dropping to zero after the first birth, the second member can disappear altogether.

**Fix.** Specify whether tolerance defines simultaneous events or an approximate priority rule. For simultaneous semantics, retain the anchored batch and revalidate its identities under that definition.

#### W15 — Medium — Zero-duration environments are still evaluated

**MI:504–521, 690–692, 808–814, 1246–1262, 1440–1442, 1555–1561**

Three executed failures:

- An action initializes `environment=(knots=[],)` at `t0`, with `hazard_knots_fn=e->e.knots`. Both solvers throw `FieldError` before initialization.
- A final-time action clears the environment after a valid quadratic epoch. Both throw while validating the nonexistent subsequent epoch.
- A zero-length problem with `birth_rate=(p,s,t)->Float64(s.environment)` and `environment=nothing` evaluates the rate and throws.

**Fix.** Defer knot lookup as well as rate initialization. Evaluate future-epoch parameters only when positive exposure remains.

#### W16 — Medium — The revised scalar save grid still removes valid observations

**MI:64–94**

```julia
_resolve_saveat(2., 1e16, 1e16+8.)
# [1e16, 1e16+8.]
```

All five points are representable. The three interior points disappear because the eight-ULP tolerance is `16`, larger than the entire span.

Likewise,

```julia
_resolve_saveat(1., 0., nextfloat(1.))
# [0., nextfloat(1.)]
```

The exactly representable observation at one is lost.

**Fix.** Generate indexed grid times and remove duplicates only when the rounded grid point equals an existing timestamp or actually exceeds the horizon.

#### W17 — Medium — `supports` fails to validate the new integrated hazard channels

**ME:1255–1261, 1318–1354**

Construct an environment-backed `QuadraticRampHazard` with no environment, using it separately as `birth_hazard` and `crowding_integral`.

Both configurations receive

```julia
SupportReport(true, String[])
```

Both subsequently throw `FieldError` when resolving `optimum`.

The same validation currently exists only for `intrinsic_hazard`.

**Fix.** Apply the initial epoch validation consistently to all three managed integrated-hazard channels, respecting initialization actions.

#### W18 — Medium — Unbounded integer IDs remain falsely supported

**ME:1326–1328; MI:21–25, 34–41, 395, 896–898, 1087, 1660–1662**

With `id=big(1)`, valid founder lineage and unit birth rate, both solvers receive positive support and then throw:

```text
MethodError: no method matching typemax(::Type{BigInt})
```

Fixed-width `UInt8(255)` correctly throws `OverflowError` on allocation.

Separately, `birth_count=typemax(Int)` is accepted and overflows to `typemin(Int)` at the next opportunity.

**Fix.** Handle unbounded integers without `typemax`, validate supported concrete ID implementations, and use checked arithmetic for opportunity ordinals.

#### W19 — Low — Invalid zero founder keys still receive fabricated paths

**ME:1270–1281; MI:343–345, 1028–1030; NO:501–503**

```julia
IndividualRecord(1, LineageKey(0,0), 1.)
```

This record is supported. Tracking produces `(0, Int[])`, although `founder_lineage_key(0)` is expressly invalid.

**Fix.** Infer a founder path only when `hi == 0 && lo >= 1`, or reject invalid founder-domain keys.

---

### C. Callback state, identity and historical reconstruction

#### W20 — Medium — Birth callbacks receive an incremented pre-event birth count

**MI:895–904, 1660–1668; ADR:21**

For a first birth, use

```julia
offspring_mark = (p,m,s,t,d) ->
    Float64(s.individuals[1].birth_count)
```

Both solvers give the child mark `1.0`. The pre-event parent's count is zero.

The count is incremented before constructing `pre_state`. The upcoming opportunity is already separately available through `draws.opportunity`.

**Fix.** Construct the pre-event snapshot before incrementing the parent counter, while retaining the next ordinal in `MarkedDraws`.

#### W21 — Medium — Mate selection can contaminate the offspring snapshot

**ME:193–196; MI:237–247, 900–904, 1664–1668**

```julia
mate_selector = (p,l,s,t,d) -> begin
    l[1].mark = 99.
    l[1]
end

offspring_mark = (p,m,s,t,d) -> s.individuals[1].mark
```

Starting with mark one, both engines produce a child with mark 99.

The authoritative mate lookup correctly recovers the real selected record. However, the eligible vector contains references into the snapshot subsequently passed to `offspring_mark`.

Also, `candidate !== parent` includes the biological parent because it is separately detached. A one-founder selector using that test produced a selfing edge.

**Fix.** Isolate the selector's snapshot from the offspring callback and document self-exclusion using biological IDs.

#### W22 — Medium — Rate and cull callbacks can retain or mutate authoritative records

**MI:428, 581, 756, 1118, 1503**

A birth-rate callback that merely retains its first record argument observes its `birth_count` changing later in the simulation.

A culling predicate

```julia
r -> (r.alive = false; false)
```

leaves the authoritative mask reporting a living individual while `living_individuals_sorted` excludes it. Both solvers subsequently allow it to reproduce.

This mutation violates normal predicate usage, but demonstrates that the claimed callback isolation does not extend to the supplied record itself.

**Fix.** Pass detached records or immutable views to callbacks that are contractually read-only.

#### W23 — Medium — Automatic introductions are coupled to unrelated action positions

**MI:11–15, 406–407, 779–782, 1097–1098, 1526–1529; ADR:23, 51–54**

Use an initially empty population and the same introduction at `0.5` with `id=:seed`. Insert an unrelated no-op at `0.1` in the second arm.

| Arm | First birth threshold | Opportunities by `t=1` |
|---|---:|---:|
| Introduction alone | `0.027992554494975064` | 2 |
| Preceding no-op | `0.3745221632916694` | 1 |

The introduction key depends on the filtered action index rather than the action's stable identity. The biological introduction consequently receives a different noise tape.

**Fix.** Provide stable explicit introduction identifiers for coupling, or derive automatic keys from unique persistent action identifiers and local ordinals. Document the current dependency.

#### W24 — High — Saving events bypasses dangling-parent validation

**ME:1706–1713, 1763–1784, 1799–1815**

Initialize a single individual with `id=2,parent1=1`, then cull it at `0.1`. Parent 1 never existed.

| Configuration | Result |
|---|---|
| `save_pedigree=true, save_events=false` | Correctly rejects missing parent |
| `save_pedigree=true, save_events=true` | Invents parent 1 and accepts |

The second configuration produces

```text
n_total = 2
n_founders = 1
(ind_2:0.1,ind_1:1.0);
```

The event merger inserts an inferred placeholder. The subsequent graph check tests dictionary membership without checking authoritative provenance.

**Fix.** Reject unresolved placeholders after all sources are merged, or explicitly represent and report incomplete ancestry.

#### W25 — Medium — Parent cardinality and chronology remain unchecked

**ME:108–120, 1799–1815, 1843–1858, 1886–1892, 2064–2070**

A record with `parent1=nothing,parent2=1` and a valid parent 1 yields

```text
n_biparental_births = 1
sum(values(offspring_counts(sol))) = 1
```

This contradicts the documented two-contribution identity.

Separately, a child born at `-1` with a parent born at zero passes the topological check. Historical Newick at `-0.5` promotes the child to a founder.

**Fix.** Validate parent cardinality, parental birth times, and known parental survival at each child's birth.

#### W26 — High — Empty reconstructed pedigrees bypass all historical guards

**ME:2026–2042**

Start empty, introduce an individual at `0.1`, and cull it at `0.8`. Save neither pedigree nor events.

```julia
to_newick(sol; t_end=.5, extant_only=true)
# "();"
```

With pedigree logging enabled, the same simulation produces

```text
(ind_1:0.4);
```

The early return on an empty node table also accepts `t_end=2` when simulation ends at one.

**Fix.** Validate the requested time and historical completeness before returning an empty tree.

#### W27 — Medium — `t_reached` can certify a partially processed simultaneous instant

**MI:627–630, 960–968, 1391–1395, 1716–1724; ME:2033–2042**

Give two sterile-lineage founders respective rates \(B_{1,1}\) and \(B_{2,1}\). Both first births are due at one. Set `max_events=1`.

Both solvers return `MaxIters`, `t_reached=1`, and three biological records. The complete simulation has four records at the post-event instant.

Newick accepts `t_end=1` for the interrupted solution and silently exports the partially processed population.

Additionally, for the large-epoch example in W06, post-action census at `1e16` reports one individual, while historical Newick at the same timestamp reports two because the first birth rounded back to the initial time.

**Fix.** Track whether the final time batch completed and retain sufficient event-time precision for historical queries.

---

### D. ReMASTER composition and transmission attribution

#### W28 — High — Composition silently loses lineage semantics for identical Catalyst reactions

**MD:257–265, 305–313; DSL:1951–1957, 2091–2112; ST:435–449**

```julia
a = @sellke_component begin
    β, S + I:p --> I:p + E:p
end

b = @sellke_component begin
    β, S:s + I:p --> I:p + E:(s,p)
end
```

Both lower to the same Catalyst reaction. Their lineage semantics are different.

Executed results:

| Operation | Result |
|---|---|
| `complete(sellke_extend(a,b))` | Two stored rules, one adapted reaction |
| Stratify the result over two strata | Four biparental rules |
| Reverse component order and stratify | Four uniparental transmission rules |

`ModelingToolkitBase.extend` merges structurally equal reactions. The separate dictionary merge retains both rule keys despite only one remaining reaction linkage.

**Fix.** Detect incompatible lineage annotations on structurally merged reactions and reject composition, or preserve distinct reaction channels explicitly. Verify linkage completeness after composition.

#### W29 — High — Net-entry reactions bypass both new transmission guards

**SI:1298–1317, 1475–1481, 2360–2405, 2592–2616**

```julia
rn = @sellke_network begin
    β, I:p + M:q --> I:p + M:q + I:(p,q),
        [sellke_role=:birth]
    γ, I --> R
    μ, M --> ∅
end
```

Use `I=2,M=1,R=0`, rates `β=5,γ=μ=.1`, horizon `0.8`.

Julia returned a **fourteen-node transmission tree with fourteen zero infectors**. Twelve newly created individuals explicitly have two parents.

A second reproduction,

```julia
β, I:p + M:q --> M:p + I:q + E:p,
    [sellke_role=:birth]
```

with `E --> I` progression, produced three zero-infector `E` nodes despite the catalyst swap.

Both are classified as net entries. The new compatibility pass iterates driven groups, while the entry-event path unconditionally records donor zero.

**Fix.** Validate every active `entry_rxs` lineage rule before constructing a tree. Reject unsupported parentage and catalyst identity changes.

#### W30 — High — Autonomous transitions silently continue explicitly removed identities

**DSL:597–612, 637–648; SI:1483–1505, 2289–2318, 2595–2616**

```julia
rn = @sellke_network begin
    β, S + I:p --> I:p + E:p
    δ, E:p --> I
    γ, I --> R
end
```

The parser classifies `E:p --> I` as a removal of `E:p`, with no continuing tagged product.

With `S=5,I=1,E=3`, `β=1,δ=10,γ=.1`, horizon `.5`, Julia returned a nine-node tree. Node 2, an initial `E`, subsequently appears as an `I` donor.

The autonomous event path transfers the same node into the destination Fenwick pool irrespective of explicit removal metadata.

**Fix.** Validate autonomous reactions within the represented subsystem. Require an identity-preserving continuation for node transfer or disable incompatible trees.

#### W31 — Medium — The catalyst guard rejects compatible source removals

**SI:1372–1375, 2218–2245**

```julia
β, S:s + I:p --> I:p + I:p
γ, I --> R
```

The declared `I:p` catalyst continues unchanged. The susceptible `S:s` is explicitly consumed and removed, matching the actual net update.

The new guard disables transmission tracking solely because `lr.removals` is nonempty.

This is a regression for explicit source-removal annotations that do not require a catalyst identity swap.

**Fix.** Distinguish the net-consumed source from retained catalysts. Validate removals against actual stoichiometric roles.

#### W32 — Low — Malformed biparental rules raise `BoundsError`

**ME:1463–1469**

```julia
@marked_rules begin
    1., X:p --> X:p + X:(p,p)
end
```

Julia raises `BoundsError` because `lr.lhs[2]` is accessed before checking that the LHS has two atoms.

The malformed rule is rejected, so the original duplicate-tag acceptance is fixed.

**Fix.** Check cardinality before indexing parental atoms.

---

### E. Regression coverage and documentation

#### W33 — Low — Regression assertions still permit incorrect implementations

**TR:71–76, 287–302, 456–473, 630–640**

Concrete gaps remain:

- The compensated-sum example contains only collinear knots. Coalescing reduces it to one segment, so it does not exercise compensated multi-segment accumulation.
- The tie test accepts two empty event streams because `issorted([])` and equality both succeed.
- The forged-mate test uses `all(...)` without asserting that a birth occurred.
- The indexed `@for` test checks donor species and resources without verifying the actual substituted lineage tags.
- The replacement suite removed earlier direct coverage of zero-length intervals, large grids, deep Newick chains, and several callback and compatibility cases.

W05, W11–W14, and W21 are concrete examples of incorrect behavior escaping the passing suite.

**Fix.** Restore the removed independent oracles and assert expected event counts, times, biological identities, tag values, and genuinely noncollinear segment totals.

#### W34 — Doc — Heap and hazard complexity remain overstated

**VG:144–147; ADR:59–63, 69; ME:14–19, 28–29, 70–71, 766–808; MI:215–226, 1165–1195**

The vignette quotes compaction as \(O(S_{\rm alloc})\). Compaction scans allocated slots and repeatedly calls heap `push!`.

Descending inserted deadlines require

\[
\sum_{j=1}^{N}\Theta(\log j)=\Theta(N\log N)
\]

comparisons in the worst case. The implementation does not use bottom-up linear heap construction.

Furthermore, every accepted birth constructs a snapshot by scanning allocated slots. An event therefore need not cost \(O(\log N)\).

`_active_opt_breaks` scans the knot vector and performs binary searches. Whole-trajectory inversion is not constant-time in the number of knots.

**Fix.** State per-operation, per-segment, and end-to-end complexity separately. Use linear heapification if claiming linear rebuild cost.

#### W35 — Doc — Vignette Newick validation still does not verify identities or dates

**VG:106–117, 229–295**

The improved parser checks:

- tip count;
- uniqueness;
- spread of extant root-to-tip distances.

Replacing `ext_1` with a previously unused `ext_999999` preserves these assertions. Adding one unit to every extant terminal branch also preserves ultrametric spread.

No complete-tree distance is compared with reconstructed death or cull time. The stratification loop additionally skips reactions missing their linkage, allowing a vacuous pass if annotations disappear.

**Fix.** Assert exact expected tip-label sets, coverage of all expected lifted transmission reactions, and per-tip distances derived independently from the reconstructed dates and root convention.

#### W36 — Doc — Collision approximation and founder descriptions remain misleading

**NO:479–485, 495–504; ADR:51–52, 69**

The corrected same-class and mixed-class pair probabilities are mathematically sound under the stated independent-uniform model.

The union bound and birthday approximation are nevertheless equated without a small-risk qualification. For \(n=2^{64}\), their leading values are approximately

\[
0.5\qquad\text{and}\qquad1-e^{-1/2}=0.393469.
\]

The difference is material.

ADR-009 also describes a founder as a Philox hash, whereas implementation returns the literal pair `(0,UInt64(k))`.

**Fix.** Distinguish the union bound from the Poisson approximation and specify its regime. Document literal founder encoding.

#### W37 — Doc — Historical-query and remediation claims contradict implementation

**ME:2009–2019, 2033–2042; VG:144–147; ADR:63, 69; `lab/wiki/log.md`:5–19**

The Newick docstring still says exact historical queries require event logging and default to the requested horizon. The implementation supports lifecycle-only reconstruction and defaults to `t_reached`.

The successful lifecycle-only historical query in V26 directly contradicts the old docstring.

The broader claims of guaranteed hazard certification, complete remediation, and unconditional solver parity are contradicted by W01–W14 and W24–W30.

**Fix.** Update the documentation to describe the implemented lifecycle contract and restrict numerical and parity guarantees to verified regimes.

---

## 4. File-level disposition

| File | Verdict | Findings |
|---|---|---|
| `src/marked_events.jl` | NEEDS FIXES | W01–W06, W17–W19, W21, W24–W27, W32, W34, W37 |
| `src/solvers/marked_individual.jl` | NEEDS FIXES | W06–W16, W18–W23, W27, W34 |
| `src/experimental.jl` | **CLEAN** | New exports resolve correctly. |
| `src/metadata.jl` | NEEDS FIXES | W28. Structural hashing is correct. |
| `src/dsl.jl` | NEEDS FIXES | W28. Component linkage guarantee is too broad. |
| `src/Sellke.jl` | **CLEAN** | `@sellke_component` exported correctly. |
| `src/stratify.jl` | **CLEAN** | V30 resolved for valid linked inputs. W28 originates upstream. |
| `src/solvers/individual.jl` | NEEDS FIXES | W29–W31 |
| `src/noise.jl` | DOC FIX | W36 |
| `lab/wiki/decisions/adr-009-marked-population-events.md` | DOC FIX | W23, W34, W36–W37 |
| `vignettes/30_marked_populations_and_remaster_lineages.qmd` | DOC FIX | W34–W35, W37 |
| `test/test_adr009_010_audit_regressions.jl` | COVERAGE FIX | W33 |
| `test/test_marked_individual.jl` | **CLEAN** | Modified tests pass. |
| `test/test_remaster_lineage.jl` | **CLEAN** | Modified tests pass. |
| `lab/wiki/log.md` | DOC FIX | W37 |
| Prior verification report | **CLEAN** | Historical audit artifact. |

## 5. Recommended remediation order

1. **Critical clock correctness** — W02, W06–W07, W11. Prevent fictitious events and duplicate heap registrations.
2. **Numerical crossing correctness** — W01, W03–W05, W08–W10. Establish consistent exposure and crossing comparisons.
3. **Solver equivalence** — W12–W16. Define canonical tie semantics and preserve scheduled instants.
4. **Pedigree and transmission integrity** — W24–W31. Validate provenance and every reaction path entering or continuing the represented subsystem.
5. **Isolation, coupling, compatibility, and regression coverage** — W17–W23, W32–W37.

**Release recommendation:** Retain the experimental designation. Withhold unconditional numerical exactness, event-by-event solver equivalence, and lineage-replay guarantees until the critical and high-severity counterexamples are resolved and covered by independent regression oracles.