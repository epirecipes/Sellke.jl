# Verification audit of `edeb582`

**Repository** `/Users/sdwfrost/Projects/sellke`  
**Commit** `edeb5823e647ec870d94d9befc91f7d20b20881b`  
**Verdict — NEEDS FIXES**

## 1. Executive summary

The remediation substantially improves ordinary numerical stability, callback state, pedigree reconstruction, and lineage validation. However, the general exactness and replay guarantees remain unsound.

I reproduced successful inversions with hazard errors exceeding \(10^{91}\), scan/heap disagreements on final population counts, backward stochastic timestamps, duplicate biological identities, incorrect historical phylogenies, and accepted transmission trees inconsistent with declared lineage continuations.

### Prior finding disposition

Severity follows the original audit.

| Severity | FIXED | PARTIAL / OPEN | Total |
|---|---:|---:|---:|
| Critical | 1 | 4 | 5 |
| High | 4 | 17 | 21 |
| Medium | 9 | 7 | 16 |
| Low | 1 | 1 | 2 |
| **Total** | **15** | **29** | **44** |

The follow-up identifies **40 distinct remaining or additional findings**, including related failures grouped under the same remediation.

| Critical | High | Medium | Low | Doc |
|---:|---:|---:|---:|---:|
| 4 | 20 | 9 | 3 | 4 |

### Verification performed

I inspected the commit diff, prior report, current source, regression tests, relevant ADR contracts, and supporting implementation paths. I ran Julia 1.13.4 using existing compiled modules and in-memory counterexamples.

| Executed verification | Result |
|---|---:|
| `test/test_adr009_010_audit_regressions.jl` | 74/74 passed |
| `test/test_marked_individual.jl` | 2,323/2,323 passed |
| `test/test_remaster_lineage.jl` | 452/452 passed |
| Vignette 30 Julia code blocks | Completed |
| Clonal example | 1,738 matching events, maximum timestamp difference 0 |
| Sexual example | 281 identical event records |
| Sexual parental contributions | 294 from 147 births |
| Complete and extant Newick, 100,000-node chain | Both completed |
| Coupled variance reduction | 1.87× |

All **2,849 targeted assertions passed**. The counterexamples below demonstrate gaps in their coverage.

The audit was read-only. No repository files were modified.

---

## 2. Prior finding verification matrix

`FIXED` means the original defect is resolved within its stated contract. `PARTIAL` means the original reproduction may pass while a related valid counterexample remains. `OPEN` means the principal defect remains directly reproducible.

| ID | Status | Notes |
|---|---|---|
| F01 | PARTIAL | Unverified iteration exhaustion remains. V01 |
| F02 | PARTIAL | Scaling starts too late and constant-rate division fails. V02–V04 |
| F03 | PARTIAL | Forward summation still misses exact boundaries. V05 |
| F04 | PARTIAL | Generalized inverse has insufficient refinement. V06 |
| F05 | FIXED | Resolved epoch parameters and traits are checked. Derived slopes remain a separate issue. |
| F06 | PARTIAL | Knots implemented, continuous rates still frozen. V08–V09 |
| F07 | FIXED | Heap callbacks receive living records. |
| F08 | OPEN | Both solvers now cache incompatible default callbacks. V10 |
| F09 | PARTIAL | Different deadline arithmetic and rebuild policies remain. V11–V13 |
| F10 | FIXED | Original zero-length reproduction passes. Positive-length large-time failure remains in V14. |
| F11 | PARTIAL | Nonzero tolerance produces inconsistent ordering. V15 |
| F12 | PARTIAL | Introductions checked, ordinary births unchecked. V16 |
| F13 | PARTIAL | Individual snapshots detached, environment and extinction clocks remain incorrect. V17–V18 |
| F14 | PARTIAL | Ordinary extinction actions execute, extreme finite time spans can suppress them. V40 |
| F15 | PARTIAL | Deferred introductions bypass subsequent tied culls. V19–V20 |
| F16 | FIXED | Ordinary simultaneous-event post-census reproduction passes. |
| F17 | PARTIAL | Short-scale grids still lose valid points. V21 |
| F18 | PARTIAL | Replacement environments can reintroduce shared state. V22 |
| F19 | FIXED | Both solvers consistently reject overflowed crowding rates. |
| F20 | PARTIAL | Guarantee matrix works, supported ID representations remain overstated. V23 |
| F21 | PARTIAL | Repeated parental tags bypass exact-shape validation. V24 |
| F22 | PARTIAL | Missing mates rejected, returned mate records remain forgeable. V25 |
| F23 | FIXED | Executed culls record subject, ancestry, time and cause. |
| F24 | PARTIAL | Introductions without event logs retain incorrect inferred times. V26 |
| F25 | PARTIAL | Historical guard misses entirely absent individuals. V26 |
| F26 | PARTIAL | Kahn ordering works, singleton cycles escape validation. V27 |
| F27 | FIXED | Selfing contributes two parental edges. |
| F28 | FIXED | Both exporters completed the 100,000-node test. |
| F29 | PARTIAL | Explicit founder paths fixed, non-founder initial keys receive false paths. V28 |
| F30 | PARTIAL | Corrected offspring formula does not cover all folded-key pairs. V29 |
| F31 | FIXED | Shared coordinates explicitly documented. |
| F32 | FIXED | Structural `LineageAtom` hashing and ordinary tagged lifting work. |
| F33 | PARTIAL | Cross-stratum replacement and transition cases remain inconsistent. V30 |
| F34 | FIXED | Matched untagged multiplicities cancel correctly. |
| F35 | FIXED | Original `X[g]:g` symbol-valued reproduction succeeds. |
| F36 | PARTIAL | Documentation narrowed, usable linked composition remains incomplete. V31 |
| F37 | FIXED | Driven-dependency guard now precedes tagged donor acceptance. |
| F38 | PARTIAL | Destination check does not validate catalyst continuations. V32 |
| F39 | PARTIAL | Non-infection role annotations bypass rejection. V33 |
| F40 | PARTIAL | Examples agree, comparison and general parity claims remain incomplete. V34 |
| F41 | PARTIAL | Ordinary births materialize snapshots, sorting costs understated. V35 |
| F42 | FIXED | Correct covariance qualification and empirical estimate. |
| F43 | FIXED | Sexual example rejects missing mates. |
| F44 | PARTIAL | Membership and tip counts do not establish structural correctness. V36 |

---

## 3. New or remaining findings

### A. Integrated hazards and numerical inversion

For a quadratic segment, write \(a=b-r\). The exact baseline is

\[
H(u)=au+\frac{u}{2w}
\left[\left(x-\frac{vu}{2}\right)^2+\frac{(vu)^2}{12}\right],
\qquad
H'(u)=a+\frac{(x-vu)^2}{2w}.
\]

The completed-square formula is algebraically correct. Its floating-point evaluation and inversion remain problematic.

The notation `inv(L,x,v,a,w,U)` below denotes `_invert_quad_ramp_seg`.

#### V01 — Critical — Unconverged inverse reports success

`src/marked_events.jl:479–533`

Reproduced for either sign of \(v\).

```julia
inv(1., 0., 1e200, 0., 1e-200, 1.)
# (true, 7.287194921293266e-170)
```

The returned offset gives

\[
H(u)=6.44955734852327\times10^{91}.
\]

The correct root is

\[
u=(6\times10^{-600})^{1/3}
  \approx1.8171205928\times10^{-200}.
\]

The analytic candidate is disabled, the linear estimate is infinite, and 80 iterations are insufficient. Lines 532–533 nevertheless return success.

**Fix.** Maintain a certified bracket across the full exponent range. Require verified convergence or report numerical failure. Use exponent-space bisection without forming potentially underflowing products.

#### V02 — Critical — Constant-rate scaling loses finite, representable roots

`src/marked_events.jl:413–451, 644–651`

Two independent reproductions:

| `inv` arguments | Observed | Correct |
|---|---:|---:|
| `(1e308,1e-165,0,0,1,1e-24)` | Miss | \(u=2\times10^{306}\) |
| `(1,1.5e154,0,1e308,1,1)` | \(8.889\times10^{-309}\) | \(4.706\times10^{-309}\) |

In the first case the instantaneous rate underflows, although \(H(L)=5\times10^{-23}\). Public `invert_hazard` converts the internal miss into a successful hit at \(10^{308}\), fifty times too late.

In the second case the overflow fallback discards \(a\), although the quadratic term is only \(1.125\times10^{308}\). The returned offset integrates to approximately `1.88889`.

**Fix.** Divide by an exponent-scaled sum of both rate components. Never convert an unexplained local inversion failure into an endpoint hit.

#### V03 — High — Products and differences overflow before scaling

`src/marked_events.jl:391–420, 597–611, 620–645`

Reproduced:

```julia
_quad_ramp_seg_integral(2., 0., 1e308, 0., 1.7e308)
# Inf

_quad_ramp_seg_rate(2., 1e308, 1e308, 0., 1.7e308)
# Inf
```

The correct results are approximately \(7.8431\times10^{307}\) and \(2.9412\times10^{307}\), respectively.

`v*u` overflows before `frexp`. Similarly, finite `b=1e308, r=-1e308` produces an infinite `bm_r`, even though its integral over \(10^{-300}\) is approximately \(2\times10^8\).

**Fix.** Scale the original multiplicands and differences before evaluation, including `b-r` and `z-θ`.

#### V04 — High — Valid knot arrays create invalid derived slopes

`src/marked_events.jl:316–334, 351–355, 373–384`

With knots `[0.,1e-310]` and values `[0.,1.]`, the stored slope is `Inf`.

For \(z=a=0,w=1\), the correct segment integral is

\[
H(L)=L/6\approx1.667\times10^{-311}.
\]

The implementation returns `Inf` and reports a hit at `2e-323` for target `1e-310`, which should miss.

Conversely, knots `[0.,1e160]` and values `[0.,1e-165]` produce a zero slope and zero integral, although the true integral is approximately \(1.667\times10^{-171}\).

`ramp_hold_optimum(stop=NaN)` also silently constructs an indefinitely moving optimum.

**Fix.** Parameterize finite segments by endpoint differences and normalized fractions, or reject unrepresentable slopes. Reject NaN stopping times.

#### V05 — High — Forward cumulative summation still misses exact endpoints

`src/marked_events.jl:601–612, 624–651`

Reproduced with eight unit segments, constant optimum zero, `b=0.1`, `r=0`, and mark zero.

```julia
hazard_integral(h, 0., 0., 8., nothing)
# 0.7999999999999999

invert_hazard(h, 0., 0., 8., 0.8, nothing)
# (false, 0.7999999999999999)
```

Multiplication of the represented rate by eight is exact. Sequential accumulation loses one ULP.

**Fix.** Use compensated accumulation and a consistent, bounded endpoint policy. Test invariance under insertion of redundant knots.

#### V06 — High — Generic generalized inverse remains inaccurate

`src/marked_events.jl:668–690`

```julia
h = (z,a,b,e) -> min(b,1e-40) - min(a,1e-40)
invert_hazard(h, 0., 0., 1., 1e-40, nothing)
# (true, 8.271806125530277e-25)
```

The leftmost crossing is `1e-40`. The returned time is \(2^{-80}\), over fifteen orders of magnitude too large.

Additionally, the four-ULP termination test cannot guarantee a leftmost representable crossing.

**Fix.** Bisect the ordered floating-point representation until adjacent endpoints bracket the crossing. Remove the unconditional 80-iteration success path.

#### V07 — Medium — Nonfinite targets generate successful events

`src/marked_events.jl:294–299, 440–446, 615–651, 669–690`

Reproduced:

```julia
invert_hazard(ConstantHazard(1.), 0., 0., 1., NaN, nothing)
# (true, NaN)

invert_hazard(ConstantHazard(1e308), 0., 0., 2., Inf, nothing)
# (true, 2.0)
```

Quadratic and generic inverses also report successful hits for NaN targets. The second example mistakes floating-point overflow of a mathematically finite integral for an infinite-threshold crossing.

The zero-target convention correctly returns `t0`.

**Fix.** Reject NaN targets explicitly. Define a common infinite-target convention and avoid treating overflow as proof of crossing.

---

### B. Marked stochastic solvers

Unless specified otherwise, reproductions use `SellkeNoise(1,1)`, zero intrinsic and crowding hazards, and zero-mark offspring.

Write \(B_i\) for founder \(i\)'s first birth threshold. In particular,

\[
B_1=0.7413478623407801,\qquad
B_2=0.8392547277978415.
\]

#### V08 — Critical — Continuous birth and crowding intensities remain frozen

`src/marked_events.jl:14–21, 34–37, 733–747`  
`src/solvers/marked_individual.jl:365–371, 414–429, 977–982`

The original continuous-rate examples still fail.

- `GeneralClock()` with birth intensity \(2t\) produces no birth on `[0,1]`. The correct crossing is \(\sqrt{B_1}\approx0.8610\).
- Founder 2 with crowding intensity \(2t\) survives under both solvers. Its correct death time is approximately `0.20654`.

Knot handling only addresses explicitly supplied piecewise-constant changes.

**Fix.** Implement integrated birth/crowding interfaces or explicitly restrict the public API and compatibility certification to piecewise-constant intensities.

#### V09 — High — Coincident actions suppress rate knots and exhausted thresholds

`src/solvers/marked_individual.jl:85–95, 420–426, 442–444, 485–499, 1043–1045, 1072–1095`

Set birth rate to zero before `0.5` and two thereafter. Supply a knot at `0.5` and a no-op action at `0.5` with `invalidates=:none`.

Both solvers produce no birth by `1.0`. The correct first birth is

\[
0.5+B_1/2=0.8706739311703901.
\]

The action wins the tie, then `_next_user_knot` excludes the current time.

A second reproduction sets rate \(B_1\) until a knot at `1`, then zero. Both solvers discard the already-exhausted threshold.

**Fix.** Process coincident actions and knots as one invalidation batch. Preserve exhausted clocks independently of the newly evaluated rate.

#### V10 — High — Default separability now corrupts the reference solver too

`src/marked_events.jl:779, 860–862, 1105`  
`src/solvers/marked_individual.jl:286–293, 415–425, 681–704, 1304–1313`

```julia
birth_rate = (p,s,t) -> s.n_alive == 1 ? 2. : 0.
```

For one founder on `[0,1]`, both solvers now finish with **four individuals**. The correct population is two.

The parent retains its original cached rate after the first birth. The previous scan implementation exposed this discrepancy. The new scan reproduces it.

**Fix.** Default arbitrary callbacks to `GeneralClock()` or require affirmative separability certification. Retain automatic separability for trusted built-in rates.

#### V11 — High — Nonzero epochs break exact scan/heap parity

`src/solvers/marked_individual.jl:384–395, 421–429, 831–832, 996–1002, 1026–1031, 1312`

Reproduced with one founder, no births, `tspan=(0.01,0.08)`, constant intrinsic rate `22.893734292070956`, and a no-op action at `0.02` with `invalidates=:none`.

| Solver | Final population | Death |
|---|---:|---|
| Scan | 0 | `0.08` |
| Heap | 1 | Missing |

The scan compares `0.08-0.02 = 0.06`. The heap computes

```julia
(0.08-0.01) - (0.02-0.01)
# 0.060000000000000005
```

and rejects the event.

Ordinary births with `t0=0.1` also diverge by one ULP at the fifth birth.

**Fix.** Share one deadline representation, crossing predicate and absolute-time reconstruction across both solvers.

#### V12 — High — Redundant knots change constant-rate scan results

`src/solvers/marked_individual.jl:485–499, 1072–1095`

Use `_ConstantBirthRate(1.)`, horizon \(B_1\), and knots `0.1,0.2,…,0.7`.

| Solver | Births |
|---|---:|
| Scan | 0 |
| Heap | 1 |

The scan repeatedly subtracts exposure. The heap skips rebuilding constant birth rates and retains the original deadline.

**Fix.** Use the same constant-rate fast path in both solvers and preserve unchanged epoch references.

#### V13 — High — Heap compaction deletes simultaneous endpoint births

`src/solvers/marked_individual.jl:893–909, 1276–1291`

Reproduced using 130 founders with rates \(B_i\), horizon `1`, and these conditions:

- All first births are due at `1`.
- An action at `1` culls founders 4–130 with `invalidates=:none`.
- Founder 1 also has an intrinsic death at `1`.

| Solver | Stochastic events | Final population |
|---|---:|---:|
| Scan | 3 | 4 |
| Heap | 1 | 2 |

After the death, compaction rebuilds the birth heap. Line 903 tests the original positive threshold even though the computed residual wait is zero. Both surviving endpoint births disappear.

**Fix.** Rebuild using residual exhaustion and the same endpoint predicate as ordinary candidate selection.

#### V14 — Critical — Large absolute times cause exposure to be consumed repeatedly

`src/solvers/marked_individual.jl:389–429, 457–483, 682–683, 996–1031, 1058–1070, 1304–1312`

One founder with unit birth rate, zero-mark children, and `tspan=(1e16,1e16+2)` produces **five births** under both solvers.

The cumulative birth waits are approximately

\[
0.74135,\ 1.63928,\ 1.88867,\ 2.44611,\ 2.84665.
\]

Only three births fit within two time units.

Each of the first five individual waits rounds away when added to `1e16`. The parent clock resets without advancing represented time.

With constant crowding rate `0.001`, the observed final clock is `0.004846648081078715`, although its integral should be `0.002`.

A competing constant intrinsic rate of two also incorrectly kills the founder before its first birth because the intrinsic deadline rounds to `t0`.

**Fix.** Maintain a relative or compensated simulation clock throughout event selection, exposure consumption, deadline storage and horizon comparison.

#### V15 — High — `tie_tol` permits backward time and inconsistent ordering

`src/solvers/marked_individual.jl:73–82, 106–112, 421–429, 457–483, 990–1036`

Give founders 1 and 2 respective birth rates \(B_1\) and \(B_2/0.99\), horizon `1`, and `tie_tol=0.02`.

| Solver | Reproduced birth timestamps |
|---|---|
| Scan | `[1.0, 0.99]` |
| Heap | `[0.99, 1.0]` |

The scan prefers the lower lineage within tolerance. Its next candidate retains the earlier absolute deadline, moving simulation time backward. The heap only exposes the earliest entry from each heap.

Pairwise tolerance comparisons are also nontransitive.

**Fix.** Anchor a simultaneous batch at the minimum deadline, collect every eligible candidate within tolerance, order that batch canonically, and prohibit time regression.

#### V16 — High — Birth registration silently accepts duplicate identities

`src/solvers/marked_individual.jl:250–260, 583–587, 685–688, 788–798, 1315–1319`

Initialize founder 1 and another record whose ID and lineage equal

```julia
child_lineage_key(founder_lineage_key(1), 1)
```

Give founder 1 unit birth rate and the second record zero rate.

Reproduced after the first birth:

```julia
length(sol.individuals)       # 3
pedigree_summary(sol).n_total # 2
```

The ordinary birth paths insert into `seen_ids` and `seen_keys` without checking membership.

**Fix.** Route every accepted birth and introduction through one checked registration function before insertion.

#### V17 — Medium — Historical environments remain mutable

`src/solvers/marked_individual.jl:170–181, 315–324, 877–886`

Use `environment=[0]`, `census_fn=s->s.environment`, and an in-place increment at `0.5`.

Both solvers return `[[1],[1]]` instead of `[[0],[1]]`.

The snapshot detaches individuals but directly retains the environment reference.

**Fix.** Detach mutable census results or snapshot their environments before they escape.

#### V18 — Medium — The shared clock stops during extinction

`src/solvers/marked_individual.jl:357–371, 856–864, 969–982`

For `crowding_rate=(s,t)->1.`, cull the only founder at `0.25` and save every `0.25`.

Both solvers return crowding clocks

```text
[0, 0.25, 0.25, 0.25, 0.25]
```

The declared \(C(t)=\int_0^t1\,ds\) requires `[0,0.25,0.5,0.75,1]`.

**Fix.** Continue integrating observable shared clocks during extinction or explicitly require \(c(0,t)=0\).

#### V19 — High — Tied culls cannot remove earlier introductions

`src/solvers/marked_individual.jl:541–616, 1137–1210`

Schedule two actions at `t0`, first introducing an individual and then culling everyone.

Both solvers retain the introduced individual. The correct final population is zero under ADR-009's declared action ordering.

Introductions increment `n_alive` immediately but remain outside `slots` until every tied action has executed.

**Fix.** Allocate biological records immediately. Defer only rate evaluation and heap insertion.

#### V20 — Medium — Zero-duration environments are still evaluated

`src/solvers/marked_individual.jl:277–290, 551–553, 815–832, 1148–1150`

Two reproductions:

- An initial birth callback using `Float64(s.environment)` fails with `environment=nothing` even when a `t0` action initializes it before any positive-duration interval.
- With a valid environment-backed quadratic hazard, tied actions temporarily setting the environment to `nothing` and then restoring it throw `FieldError` during intermediate validation.

**Fix.** Establish the final effective epoch before evaluating stochastic rates and validating environment-backed hazard parameters.

#### V21 — Medium — Scalar `saveat` still discards legitimate observations

`src/solvers/marked_individual.jl:38–64`

```julia
_resolve_saveat(1e-15, 0., 2.25e-15)
# [0., 1e-15, 2.25e-15]
```

The representable grid point `2e-15` disappears because the tolerance is half the requested spacing.

**Fix.** Use correctly rounded integer-indexed grid points with an endpoint adjustment bounded by local floating-point spacing.

#### V22 — Medium — Replacement environments break replay and isolation

`src/solvers/marked_individual.jl:128–130, 221, 545–547, 757, 1142–1144`

```julia
m = [0]
actions = [
    MarkedAction(.1, c -> set_environment!(c,m)),
    MarkedAction(.5, c -> (c.environment[1] += 1))
]
```

Solving twice with scalar environment censuses produces `[0,1]`, then `[0,2]`.

The initial environment is deep-copied, but its replacement is assigned directly. Concurrent solves can consequently mutate the same array.

**Fix.** Establish ownership of replacement environments through copying or a documented immutable replacement contract.

#### V23 — Medium — `supports` accepts unusable integer identities

`src/marked_events.jl:829–862`  
`src/solvers/marked_individual.jl:21–23, 254–259, 792–797, 1357–1362`

An `IndividualRecord` with `id=UInt64(1)<<63` and a valid founder key receives `SupportReport(true, String[])`. Both solvers throw `InexactError` converting it to `Int`, even without births.

The guarantee matrix and `_default_equivalence_for_guarantee` otherwise reproduced the intended ordering.

**Fix.** Validate actual ID ranges and allocation capacity, or use checked allocation in the declared ID type.

---

### C. Marked rules, mating and pedigree reconstruction

#### V24 — High — Duplicate offspring tags bypass biparental validation

`src/dsl.jl:585–595, 615–625`  
`src/marked_events.jl:972–985`

The following declaration is accepted:

```julia
@marked_rules begin
    1., X:p + X:q --> X:p + X:q + X:(p,p)
end
```

The rule explicitly assigns both contributions to `p`. The solver instead records the primary parent and whichever mate the selector returns.

Validation checks tuple length without checking the parental-tag multiset.

**Fix.** Require the offspring tags to correspond exactly to the two declared parental roles, or explicitly implement repeated-role selfing semantics.

#### V25 — High — Mate validation trusts callback-controlled records

`src/solvers/marked_individual.jl:184–201, 676–689, 1299–1320`

I reproduced both bypasses:

1. Return a dead copied record with a living individual's ID/key but mark `99`. The actual living individual's mark is zero. The offspring receives mark `99`.
2. Append founder 999 to the supplied `eligible` vector and return it. The solver accepts the nonexistent parent and constructs a spurious pedigree founder.

The equality check examines callback-controlled data and returns the untrusted record.

Detached snapshots also make `candidate !== parent` an unreliable self-exclusion test.

**Fix.** Resolve the selected identity against an independent authoritative living registry and pass the canonical record to the offspring callback. Specify self-exclusion by biological identity.

#### V26 — High — Missing introduction history defeats reconstruction and historical guards

`src/marked_events.jl:1176–1210, 1495–1516`  
`src/solvers/marked_individual.jl:593–598, 1189–1194`

With `save_pedigree=true, save_events=false`:

- Introduce an individual at `0.2`, allow reproduction, then cull it. Its reconstructed birth time is `0.0`.
- Introduce a childless individual at `0.2` and cull it at `0.8`, leaving the original founder alive. At `t_end=0.5`, extant Newick returns only `(ind_1:0.5);`.

The second individual is absent from the reconstructed node table, so `any(!alive)` is false and the guard never fires.

Complete-tree historical queries can likewise extend unknown death times to the requested horizon.

**Fix.** Persist introductions and removals independently of general event logging. Otherwise reject queries whenever historical completeness cannot be established.

#### V27 — High — Singleton cycles and dangling parents escape pedigree validation

`src/marked_events.jl:1180–1209, 1257–1277, 1310–1321, 1356–1373`

A single initial record with `id=1,parent1=1` produces:

```text
n_founders = 0
max_depth = 1
to_newick = "();"
```

The early return at line 1261 bypasses cycle detection.

A separate record with `id=2,parent1=1` and no parent record produces one clonal birth but zero parental contributions. This violates the documented offspring-count identity.

**Fix.** Validate every node, including singleton graphs. Reject unresolved parent references or explicitly represent missing ancestors and their completeness status.

#### V28 — Low — Initial non-founder lineage paths are fabricated

`src/solvers/marked_individual.jl:225–230, 759–764`

Initialize a record with the key of founder 1's first offspring and no explicit path. Enable `track_lineage_paths`.

The solver reconstructs `(Int128(key.lo), Int[])`. That describes a founder, whose high word must be zero. The supplied key has a nonzero high word.

**Fix.** Infer founder paths only for founder-domain keys. Require explicit paths or preserve an unknown-path marker for folded keys.

---

### D. Noise and coupling

#### V29 — Doc — Mixed folded-key collision probabilities remain misstated

`src/noise.jl:476–482, 511–517`  
`src/solvers/marked_individual.jl:11–15`

Offspring remap high word zero to one. Automatic introductions remap it to two.

Under the stated idealized independent-uniform model, let \(m=2^{64}\). The same-remapping pair probability is correctly given by

\[
\frac{m+2}{m^3}.
\]

For an offspring/automatic-introduction pair, however, the probability is

\[
\frac{m+1}{m^3}
=2^{-128}+2^{-192}.
\]

The quoted pairwise formula therefore does not apply uniformly to all folded keys. ADR-009 lines 52 and 69 also retain the original incorrect strict bound.

**Fix.** Qualify the formula by derivation class and use a population-wide birthday estimate or upper bound covering both classes.

The marked lane mask, ordinary/split coordinate selection, open-interval midpoint uniform and documented normal/uniform coordinate sharing otherwise passed inspection.

---

### E. ReMASTER DSL, metadata, stratification and donor attribution

#### V30 — High — Cross-stratum transitions still contradict Catalyst stoichiometry

`src/stratify.jl:45–95, 445–453, 518–552`

I reproduced the following cross-stratum expansion with recipient `c` and donor `a`.

```julia
S:s + I:p --> I:s + E:p
```

| Representation | Products |
|---|---|
| Catalyst | `I_a + E_c` |
| Lifted metadata | `I_c:s + E_a:p` |

The lift assigns the donor's species-changing continuation to the donor stratum. Catalyst instead retains the original catalyst species there.

The partially untagged reaction `S:s + I --> I:s + E` also produces `I_c + E_c` in metadata and incorrectly lists `I_c` as a resource despite the LHS containing `I_a`.

**Fix.** Validate the lifted LHS/RHS multisets against each actual expanded reaction. Reject ambiguous cross-stratum identity transfers unless their semantics are explicitly implemented.

#### V31 — Medium — `sellke_extend` composition loses reaction linkage

`src/metadata.jl:231–240, 287–295`  
`src/dsl.jl:2080–2089`  
`src/stratify.jl:398–407`  
`test/test_remaster_lineage.jl:183–201`

Direct composition of the two original `@sellke_network` outputs still fails because both systems are complete.

I also reproduced the documented regression-test workaround using incomplete components and manually attached rule dictionaries.

```text
Merged lineage rules                    2
Adapted reaction misc                    [nothing, nothing]
Lineage rules after stratification       0
```

The dictionary merge succeeds but the rules are disconnected from their reactions.

**Fix.** Provide a tagged incomplete-component constructor or a tested conversion retaining reaction-level `sellke_rx` identifiers. Verify composition through subsequent adaptation, stratification and donor attribution.

#### V32 — High — Matching offspring destination does not establish valid donor identity

`src/solvers/individual.jl:1358–1387, 2190–2196, 2214–2241`  
`src/dsl.jl:597–635`

Reproduced with:

```julia
β, S + I:p + M:q --> M:p + I:q + E:p
γ, I --> R
δ, E --> I
μ, M --> ∅
```

The parser establishes:

- `I:p → M:p`
- `M:q → I:q`
- Newborn `E:p`
- Declared donor `I`

The net reaction consumes `S` and creates `E`. Its hazard is homogeneous-linear in `I`, and the offspring destination matches `E`, so the new guard accepts it.

The simulation applies only net stoichiometry. It never transfers the retained `I` and `M` identities or their clocks. I obtained a nonempty transmission tree under this configuration.

**Fix.** Validate that every retained catalyst has a compatible identity-preserving continuation before accepting the tagged shortcut. Reject transitions requiring unsupported identity swaps.

#### V33 — High — Non-infection roles bypass biparental rejection

`src/solvers/individual.jl:482–503, 674–685, 1350–1371, 2585–2596`

Reproduced with:

```julia
β, S:s + I:p --> I:p + I:(s,p), [sellke_role = :birth]
α, A + I --> 2I
γ, I --> R
```

Using initial `S=5,I=2,A=1,R=0`, rates `β=10, α=1e-8, γ=0.1`, and horizon `1`, the solver returned a seven-node transmission tree with

```text
infector = [0,0,0,0,0,0,0]
```

The explicit biparental rule is skipped during donor analysis, then reintroduced as donor `0` by the later infectious-subsystem completion pass.

**Fix.** Validate explicit lineage rules for every reaction entering the represented infectious subsystem, including reactions subsequently classified as external imports.

---

### F. Vignette 30

#### V34 — Doc — Event parity comparison is incomplete

`vignettes/30_marked_populations_and_remaster_lineages.qmd:17, 174–187, 300–307`

The clonal comparison uses `zip`, which truncates to the shorter input. `[A]` and `[A,B]` therefore pass the paired identity test.

The sexual example prints event counts without comparing records. V11–V15 refute the unrestricted solver parity implication.

**Fix.** Assert equal event-vector lengths, compare all corresponding event records, and distinguish empirical agreement on the examples from general equivalence.

#### V35 — Doc — Heap complexity remains understated

`vignettes/30_marked_populations_and_remaster_lineages.qmd:131–137`  
`src/marked_events.jl:193–196`  
`src/solvers/marked_individual.jl:170–181, 893–925, 1298–1303`

Even a clonal birth with built-in constant rates constructs a detached population snapshot at line 1299. This costs at least \(\Omega(N)\) for \(N\) living individuals.

Mate selection additionally sorts candidates. Culls sort living slot indices. Compaction visits allocated slots, which can greatly exceed the current living population.

**Fix.** Separate heap-operation complexity from actual event complexity. State snapshot, sorting, historical slot-capacity and mark-copy costs explicitly.

#### V36 — Doc — Structural validation remains insufficient

`vignettes/30_marked_populations_and_remaster_lineages.qmd:92–110, 204–217`

The stratification assertion only checks that two stored atoms belong to `lr.rhs`. It never compares the metadata with Catalyst's actual reaction.

The Newick calculations count delimiters. A tree with a substituted tip identity or an incorrect branch length preserves both delimiter counts.

The displayed example does reproduce 912 complete tips and 56 extant tips.

**Fix.** Compare complete stoichiometric multisets, parse the exported trees, check tip identities, and verify root-to-tip distances against reconstructed dates.

---

### G. Additional residual defects and regression coverage

#### V37 — Medium — Truncated solves export fictitious future histories

`src/solvers/marked_individual.jl:648–651, 719–724, 1268–1271, 1345–1350`  
`src/marked_events.jl:1495–1515`

With a unit-rate founder, horizon `10`, and `max_events=1`, I obtained `ReturnCode.MaxIters`, only the initial saved observation, and

```text
(ind_2:9.25865213765922,ind_1:9.25865213765922);
```

The solution stores the requested horizon as its completed simulation bound. Newick consequently assumes both individuals survive through an unsimulated interval.

**Fix.** Persist the actual completed time and reject or truncate queries extending beyond it.

#### V38 — Low — Structural hashing remains inconsistent for `LineageRule`

`src/metadata.jl:89–111`

Independently parsing identical reactions produces:

```julia
a == b                 # true
isequal(a,b)           # true
hash(a) == hash(b)     # false
haskey(Dict(a=>1),b)   # false
```

`LineageAtom` now has structural hashing, but the enclosing structurally comparable `LineageRule` does not.

**Fix.** Implement matching structural hashing for `LineageRule` and document immutability requirements for dictionary keys.

#### V39 — Low — Regression assertions can certify incorrect results

`test/test_adr009_010_audit_regressions.jl:79–115, 350–375, 470–477`

Concrete coverage gaps include:

- F09 checks equality between solvers without asserting the mathematically required two births.
- F24's comment claims an authoritative introduction test, but that case contains no introduction.
- F35 uses literal `S_g` and `I_g` species rather than indexed `S[g]` and `I[g]`, and checks only dictionary length.
- F08's original incompatible-default callback has no regression test.

The F08 reproduction demonstrates why agreement-only tests are insufficient. Both engines agree on an incorrect population.

**Fix.** Add independent mathematical oracles and explicit expected identities, times, counts and metadata for these cases.

#### V40 — High — Finite time bounds can overflow elapsed-time arithmetic

`src/marked_events.jl:782–784`  
`src/solvers/marked_individual.jl:365–368, 439–453, 977–980, 1040–1054`

Use one zero-rate founder born at `-1e308`, `tspan=(-1e308,1e308)`, and a cull at the final time.

Both solvers reproduce:

```text
retcode = Success
final population = 1
events = []
final crowding clock = NaN
```

The duration overflows to `Inf`. The action is then excluded by `isfinite(dt_act)`, and the clock update evaluates `0*Inf`.

**Fix.** Reject unrepresentable elapsed-time spans during validation or use scaled interval arithmetic. Determine whether an action exists independently of finite subtraction.

---

## 4. File-level disposition

| File | Verdict | Findings |
|---|---|---|
| `src/marked_events.jl` | NEEDS FIXES | V01–V08, V10, V23–V28, V35, V37, V40 |
| `src/solvers/marked_individual.jl` | NEEDS FIXES | V08–V23, V25–V29, V35, V37, V40 |
| `src/metadata.jl` | NEEDS FIXES | V31, V38 |
| `src/dsl.jl` | NEEDS FIXES | V24, V31–V32 |
| `src/stratify.jl` | NEEDS FIXES | V30–V31 |
| `src/solvers/individual.jl` | NEEDS FIXES | V32–V33 |
| `src/noise.jl` | DOC FIX | V29 |
| `vignettes/30_marked_populations_and_remaster_lineages.qmd` | DOC FIX | V34–V36 |
| `test/test_adr009_010_audit_regressions.jl` | COVERAGE FIX | V39 |

No requested file qualifies for an unconditional `CLEAN` designation under this audit. The additional test-registration change in `test/runtests.jl` is **CLEAN**.

## 5. Recommended remediation order

1. **Numerical correctness** — V01–V07, V14, V40.
2. **Stochastic process and solver parity** — V08–V15, V19–V20.
3. **Identity, state isolation and pedigree completeness** — V16–V28, V37.
4. **Lineage lifting and transmission attribution** — V30–V33, V38.
5. **Regression oracles and documentation** — V29, V34–V36, V39.

**Release recommendation:** Retain the experimental designation and withhold unconditional mathematical exactness, event-by-event parity, and lineage-replay guarantees until the critical and high-severity counterexamples are resolved.

The current vignette results are reproducible. The broader guarantees remain unverified and, in several cases, demonstrably false.