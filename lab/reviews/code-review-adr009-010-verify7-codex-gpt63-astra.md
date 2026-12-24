# Sellke.jl — Pass 7 verification audit

## 1. Executive summary

| Item | Result |
|---|---|
| Audited HEAD | `d8843c9abb9ee80e95592fb66919c0374120bf28` |
| Baseline | `04db3e4094c3cefdbe607da720568ef5dea552fa` |
| Julia | 1.13.4 |
| Modified files | 8, independently verified |
| Carry-forward files | 10/10 unchanged |
| **Verdict** | **NEEDS FIXES** |

The remediation fixes every original Pass 6 counterexample. Independent adversarial verification nevertheless reproduced **seven remaining ordinary-scale findings**, including incorrect biological event ordering, lost crowding deaths, Scan/Heap divergence, duplicate symbolic reactions, and incomplete historical exports.

The most important remaining problem is that exact comparison of already-rounded residuals does not necessarily recover the exact mathematical ordering of the original clocks.

### Severity counts

| Severity | Count |
|---|---:|
| Critical | 0 |
| High | 4 |
| Medium | 2 |
| Low | 1 |
| **Total** | **7** |

### Pass 6 disposition

| Status | Count |
|---|---:|
| FIXED | 5 |
| PARTIAL | 5 |
| OPEN | 0 |
| **Total** | **10** |

`PARTIAL` means the original reproduction passes but an independently reproduced variation still violates the relevant requirement.

### Executed Julia verification

All Julia processes used `/Users/sdwfrost/.juliaup/bin/julia --project=. --startup-file=no` with existing compiled modules. Some runs additionally used `--compile=min` or `-O0`.

| Verification | Result |
|---|---:|
| `test_adr009_010_audit_regressions.jl` | 514/514 PASS |
| A01–A10 testset, separately executed | 128/128 PASS |
| `test_remaster_lineage.jl` | 452/452 PASS |
| `test_marked_individual.jl` | 1,789/1,789 PASS |
| `test_dsl.jl` | 34/34 PASS |
| `test_dsl_v2.jl` | 95/95 PASS |
| `test_individual.jl` | 1,604/1,604 PASS |
| `test_noise.jl` | 270/270 PASS |
| **Combined seven-file total** | **4,758/4,758 PASS** |
| Vignette 30, in-memory notebook-scope execution | 7/7 PASS |
| Independent constant/quadratic tie grid | 282/288 PASS |
| Moving-ramp introduction and partition grid | 108/108 PASS |
| Independent high-precision moving-root comparisons | 319/319 PASS |
| No-effect crowding action grid | 540/540 PASS |
| Environment initialization, mutation and exhaustion grid | 216/216 PASS |
| Introduction and competing crowding-clock grid | 465/486 PASS |
| Population replacement grid | 26/48 PASS |
| Simultaneous rate-change grid, in-place mutation | 192/216 PASS |
| Same grid, environment replacement | 192/216 PASS |
| Callback isolation grid | 36/36 PASS |
| Historical constructor grid | 32/32 PASS |
| Independent three-configuration stochastic parity grid | 32/32 PASS |
| Additional targeted adversarial probes | B01–B07 reproduced |

The seven-file total aggregates completed file runs. I interrupted redundant, slower test executions and corrected an initial standalone harness that omitted `test/oracles.jl`. The completed runs establish the reported counts.

The independent root comparisons used high-precision bisection and a separately expressed integrated polynomial. The maximum observed relative error among the 319 ordinary, nonstationary crossings was `2.40534e-32`. The A02 fast-path helper also demonstrated zero allocated bytes after compilation.

**Read-only compliance.** I verified HEAD, the complete commit-range filename diff, the ten carry-forward paths, the tracked working tree and the index. No repository files were created, edited, deleted or staged. None of the six excluded reviews was accessed. The Documenter build was inspected statically because it writes into the checkout. The existing `docs/build/api.html` measures 410,272 bytes, consistent with the logged 400.66 KiB.

---

## 2. Verification matrix for A01–A10

| ID | Status | Verification |
|---|---|---|
| A01 | **PARTIAL** | Original founder-10 constant-segment examples pass, including nonzero displacement, nonzero `r`, hold phases and multiple segments. Exact ordering still fails for introduced crowding thresholds and proportionally changed clocks. B03. |
| A02 | **PARTIAL** | Original founder-22 moving ramp passes across all three configurations, both tolerances and redundant partitions. Stationary crossings of genuinely moving hazards still produce spurious births and incorrect action precedence. B04. |
| A03 | **PARTIAL** | No-effect culls and introduction/immediate-cull batches pass with all five accepted invalidation values, three crowding representations and both terminal-knot configurations. Population replacement and persistent introductions expose remaining failures. B01–B02. |
| A04 | **FIXED** | In-place changes, multiple same-time actions and exhaustion at action boundaries pass across intrinsic, birth and crowding channels. B03 reproduces equally with environment replacement, establishing a separate residual-arithmetic problem. |
| A05 | **FIXED** | Initialization from `nothing` and terminal clearing with `invalidates=:none` pass across all three channels and configurations. Invalid active environments are rejected. Same-time initialization followed by replacement succeeds. |
| A06 | **FIXED** | Mutating integrated crowding, birth and intrinsic callbacks remain isolated across founders, repeated bisection evaluations, census calculations and combined callbacks. The original intrinsic example returns exactly `0.5`. |
| A07 | **FIXED** | Multiple predicates receive independently detached records. Mutating nested marks and record liveness in one predicate does not affect subsequent predicates or authoritative records. |
| A08 | **PARTIAL** | The original unsaved dead child is rejected. Missing extinct intermediate ancestors produce the improved diagnostic. Saved event and pedigree histories agree. Legacy reconstruction can bypass the guard, and the history qualification omits extinct introduced founders. B06–B07. |
| A09 | **PARTIAL** | The four original symbolic examples, `1.0β` versus `β`, and `-β` versus `-1.0β` pass in both orders. `β/2` versus `0.5β` retains duplicate identically annotated reactions. B05. |
| A10 | **FIXED** | Inferred and parameterized constructors accept arities 10, 12, 14, 15, 16, 17, 18 and 19, including nonempty historical lifecycle data. B06 concerns the resulting history guarantee. |

---

## 3. New or remaining ordinary-scale findings

### Shared Julia reproduction setup

The following setup applies to every reproduction below. The examples use ordinary biological rates, thresholds and simulation times.

```julia
using Sellke, Sellke.Experimental, SciMLBase, Catalyst

N = SellkeNoise(1, 1)
E(l, i) = draw_exp(N, l, founder_lineage_key(i), 1)

B(i) = E(LANE_MARK_BIRTH, i)
D(i) = E(LANE_MARK_DEATH_INTRINSIC, i)
C(i) = E(LANE_MARK_DEATH_CROWDING, i)

Q(b=0.; kw...) = QuadraticRampHazard(;
    b, r=0., w=1., optimum=ramp_hold_optimum(), kw...
)

P(i=1; kw...) = MarkedPopulationProblem(;
    initial_individuals=[
        IndividualRecord(i, founder_lineage_key(i), 0.)
    ],
    tspan=(0., 1.),
    noise=N,
    offspring_mark=(args...) -> 0.,
    clock_structure=SeparableClock(),
    kw...
)

function show3(i=1; tol=0., kw...)
    for (cs, alg) in (
        (SeparableClock(), MarkedScanSolver),
        (SeparableClock(), MarkedHeapSolver),
        (GeneralClock(), MarkedScanSolver)
    )
        p = P(i; kw..., clock_structure=cs)
        s = solve(p, alg(max_events=2, tie_tol=tol);
                  save_events=true)
        println([(e.kind, e.time) for e in s.events])
    end
end

swap(t, i) = MarkedAction(t, c -> begin
    cull!(c, r -> true)
    introduce!(c, 0.; founder_id=i)
end; can_introduce=true)
```

File abbreviations used below:

- **ME** — `src/marked_events.jl`
- **MI** — `src/solvers/marked_individual.jl`
- **MD** — `src/metadata.jl`

### B01 — High — Replacement individuals inherit previous crowding exposure

**MI:608–613, 1670–1675, 1864–1882, 1916–1929, 3192–3197, 3391–3409, 3443–3456, 3641–3647**

```julia
show3(
    actions=[swap(1., 2)],
    crowding_integral=ConstantHazard(1.)
)
```

| Configuration | Observed after introduction |
|---|---|
| Separable Scan | `death_crowding` at `1.0` |
| Separable Heap | Survives |
| General Scan | `death_crowding` at `1.0` |

The replacement individual enters at the terminal instant. Its positive crowding threshold is approximately `0.04265871520617123`. Its subsequent exposure is exactly zero.

**Expected:** The replacement survives in all configurations.

The defect also occurs away from the terminal boundary.

```julia
show3(
    actions=[swap(.5, 2)],
    crowding_integral=(s, x, y) -> y-x
)
```

All three configurations report crowding death at `0.5`.

The correct death time is

\[
0.5+C(2)=0.5426587152061712.
\]

The introduction logic uses zero as the new threshold origin when the intermediate population is empty and crowding has already been committed. The authoritative relative crowding clock still contains the previous population's exposure.

**Recommended fix:** Reset the shared relative clock and introduction threshold origin consistently, or retain the existing clock and initialize every introduced threshold relative to its actual current value. Test replacement within one action and across consecutive same-time actions.

---

### B02 — High — Persistent introduction suppresses exact crowding exhaustion

**MI:598–625, 1413–1427, 1916–1925, 2949–2962, 3443–3452**

```julia
act = MarkedAction(.01, c ->
    introduce!(c, 0.; founder_id=6);
    can_introduce=true
)

for ks in ((), (1.,))
    show3(
        actions=[act],
        crowding_rate=(s, t) -> C(1),
        hazard_knots_fn=e -> ks
    )
end
```

| Crowding representation | No terminal knot | Terminal knot |
|---|---:|---:|
| `ConstantHazard(C(1))` | 1 death | 1 death |
| `crowding_rate=(s,t)->C(1)` | **0 deaths** | 1 death |
| `Q(C(1); trait_of=x->0.)` | **0 deaths** | 1 death |

All three solver configurations reproduce the discrepancy.

The founder experiences constant intensity \(C(1)\) for exactly one time unit. The introduced individual's threshold is larger than the founder's, so it cannot interfere with the expected crossing.

**Expected:** Founder 1 dies at `1.0` in every case.

The changed population size forces commitment even when the effective intensity remains unchanged. Independent rational reconstruction confirmed that the resulting compensated residual exceeds the mathematically exact remaining exposure by approximately `2.31112e-33`.

**Recommended fix:** Preserve the reference interval when effective crowding intensity remains invariant. Whenever a commitment is necessary, certify ambiguous terminal crossings against the original threshold and cumulative exposure.

---

### B03 — High — Exact near-tie certification operates on rounded residuals

**ME:537–562, 1467–1471; MI:532–539, 553–567, 736–765, 806–825, 1575–1583, 1880, 1992–1997, 3082–3094, 3407, 3518–3523**

#### Introduced crowding versus birth

```julia
for tol in (0., 1e-10)
    show3(
        tol=tol,
        actions=[swap(.01, 8)],
        birth_hazard=ConstantHazard(2B(8)),
        crowding_integral=ConstantHazard(2C(8))
    )
end
```

Both biological deadlines equal the introduction time plus \(1/2\).

| `tie_tol` | Observed stochastic events |
|---|---|
| `0.0` | `birth`, `death_crowding` |
| `1e-10` | `death_crowding` |

All three configurations agree on these results.

**Expected:** Crowding death alone at both tolerances.

The stored crowding target implies a deadline approximately `1.42897e-33` later than the exact mathematical deadline. Conversion of that stored value to `Rational{BigInt}` preserves the discrepancy.

#### Proportional rate change

```julia
mutable struct Env
    b::Float64
    optimum::PiecewiseLinearOptimum
end

show3(
    environment=Env(2D(1), ramp_hold_optimum()),
    intrinsic_hazard=Q(optimum=nothing),
    birth_rate=(r,s,t) ->
        s.environment.b == 2D(1) ? 2B(1) : B(1),
    actions=[MarkedAction(
        .01, c -> (c.environment.b = D(1))
    )]
)
```

All three configurations produce:

```julia
[(:action, 0.01),
 (:birth, 0.99),
 (:death_intrinsic, 0.99)]
```

Both normalized cumulative hazards are identical throughout the simulation. Each reaches its threshold at \(1-0.01\).

**Expected:** Intrinsic death alone.

Replacing the environment using `set_environment!` reproduces exactly the same failures. The original mutable-environment aliasing defect has been fixed.

**Recommended fix:** Retain sufficient information to reconstruct original exposure equations during near-tie certification. Exact rationalization of compensated residuals cannot reverse rounding introduced by earlier subtraction or threshold-offset addition.

---

### B04 — High — Stationary moving-ramp crossings violate biological and action precedence

**ME:1653–1666, 1740–1816; MI:771–825, 1511–1516, 1544–1556, 2985–2990, 3019–3032**

```julia
b = B(22)

@assert fma(3., b, -3b) == 0
@assert fma(6., b, -6b) == 0
@assert fma(12., b, -12b) == 0

h = Q(
    w=3b,
    trait_of=x -> 6b,
    optimum=ramp_hold_optimum(speed=12b)
)

show3(
    22;
    birth_hazard=h,
    intrinsic_hazard=Q(2D(22))
)
```

The birth intensity is

\[
h_b(t)=6b(1-2t)^2.
\]

Consequently,

\[
H_b(1/2)=b,\qquad h_b(1/2)=0.
\]

The intrinsic death hazard is constant \(2D(22)\), giving exactly the same crossing time.

**Observed in all three configurations:**

```julia
[(:birth, 0.5), (:death_intrinsic, 0.5)]
```

**Expected:** Intrinsic death alone.

The internal 512-bit comparison returned a birth-minus-death root difference of approximately `-1.71303e-52` and classified birth as strictly earlier. The mathematical difference is zero.

The same hazard also defeats deterministic action precedence.

```julia
show3(
    22;
    tol=1e-10,
    birth_hazard=h,
    actions=[MarkedAction(.5, c -> cull!(c, r -> true))]
)
```

All three configurations produce:

```julia
[(:birth, 0.5),
 (:cull, 0.5),
 (:cull, 0.5),
 (:action, 0.5)]
```

**Expected:** One cull followed by the action record. The founder must be removed before its simultaneous birth opportunity.

The relative inversion helper returned `(true, 0.5, -9.132357565845709e-27)` over `[0,1]`. The inaccurate low component makes the stochastic event appear strictly earlier than the action.

**Recommended fix:** Detect stationary roots and certify their ordering using the exact integrated polynomial. Apply exact boundary certification before choosing between deterministic and stochastic candidates. A fixed root-distance tolerance is insufficient when the derivative vanishes.

---

### B05 — Medium — Equivalent symbolic rates retain duplicate identical lineage rules

**MD:299–325, 334–337, 373–395, 414–435; `src/dsl.jl`:2099–2106**

```julia
x = @sellke_component begin
    β/2, S + I:p --> I:p + E:p
end

y = @sellke_component begin
    0.5β, S + I:p --> I:p + E:p
end

for (u, v) in ((x,y), (y,x))
    m = complete(sellke_extend(u,v))
    @show length(Catalyst.reactions(m))
    @show length(get_lineage_rules(m))
end
```

Both orders return two reactions and two lineage rules.

| Symbolic pair | Identical rules | Conflicting rules | Mixed tagging |
|---|---|---|---|
| `2β`, `2.0β` | 1 reaction | Rejected | Rejected |
| `β+1`, `β+1.0` | 1 reaction | Rejected | Rejected |
| `β^2`, `β^2.0` | 1 reaction | Rejected | Rejected |
| `β+0.5`, `β+(1//2)` | 1 reaction | Rejected | Rejected |
| `β/2`, `0.5β` | **2 reactions** | Rejected | Rejected |
| `1.0*β`, `β` | 1 reaction | Rejected | Rejected |
| `-β`, `-1.0*β` | 1 reaction | Rejected | Rejected |

Every table entry was verified in both argument orders.

The additional pair `β/2+1` versus `0.5β+1.0` also reproduces duplication.

The canonical signatures recognize the equivalence for conflict detection. However, when Catalyst retains both reactions, the metadata-pruning implementation retains both surviving tags.

**Expected under the requested deduplication semantics:** One reaction and one lineage rule.

**Recommended fix:** Reconcile canonical reaction groups with the actual surviving Catalyst reactions. Deduplicate equivalent identical-rule reactions consistently, or explicitly reject ambiguous duplicates before returning a model with doubled reaction intensity.

---

### B06 — Medium — Historical constructors bypass complete-tree removal protection

**ME:2632–2658, 2711–2739, 3477–3483**

```julia
p = P(actions=[
    MarkedAction(
        .25, c -> introduce!(c, 0.; founder_id=2);
        can_introduce=true
    ),
    MarkedAction(.75, c -> cull!(c, r -> r.id == 2))
])

s = solve(p; saveat=[0., .5, 1.])

r = MarkedPopulationSolution(
    ntuple(i -> getfield(s,i), 18)...
)

@show s.n
@show s.has_unrecorded_removals
@show r.has_unrecorded_removals
@show to_newick(r)
@show to_newick(solve(p; save_pedigree=true))
```

Observed:

```julia
s.n = [1, 2, 1]
s.has_unrecorded_removals = true
r.has_unrecorded_removals = false

"(ind_1:1.0);"
"(ind_1:1.0,ind_2:0.75);"
```

The original solution correctly rejects complete export. Reconstruction through the historical constructor accepts the incomplete tree despite the recorded population decline.

The original A08 dead-child example also reproduces this bypass through inferred and parameterized 16-, 17- and 18-argument constructors. The 19-argument representation preserves the flag correctly.

**Expected:** Historical reconstruction should reject complete export when completeness cannot be established.

**Recommended fix:** Represent unknown historical completeness explicitly or conservatively reject incomplete legacy representations. Preserve positional constructor compatibility while avoiding a default assertion that no unrecorded removals occurred.

---

### B07 — Low — Extant-history documentation omits extinct introduced founders

**ME:3042–3052, 3165–3171, 3267–3271, 3448–3452; `vignettes/30_marked_populations_and_remaster_lineages.qmd`:223**

```julia
p = P(
    birth_rate=(r,s,t) -> r.mark == 1 ? 4B(2) : 0.,
    actions=[
        MarkedAction(
            .25, c -> introduce!(c, 1.; founder_id=2);
            can_introduce=true
        ),
        MarkedAction(.51, c -> cull!(c, r -> r.mark == 1))
    ]
)

for flag in (true, false)
    s = solve(p; save_events=flag)
    try
        @show to_newick(s; extant_only=true)
    catch ex
        @show ex
    end
end
```

Saved history produces:

```julia
"(ind_1:1.0,ind_3:1.0);"
```

Unsaved history produces an `ArgumentError` identifying missing parent ID 2.

The improved diagnostic correctly recommends saving history. However, individual 2 is an introduced founder with no parents. The saved `pedigree_summary` confirms `n_founders == 2`.

Both the docstring and vignette currently qualify the history requirement using extinct **non-founder** ancestors.

**Expected documentation:** Saved history is required whenever a surviving individual's ancestry includes an extinct individual absent from `initial_founders`, including an introduced founder.

**Recommended fix:** Replace the non-founder qualification with the actual reconstruction requirement.

A separate label-stability observation is excluded from the defect count. Newick labels use reconstructed node indices, as explicitly demonstrated by the vignette at lines 292–299. Saving additional extinct individuals can therefore renumber surviving tips. Documenting this behavior would help consumers comparing exports across save configurations.

---

## 4. Scoped file certification

### Files modified in `04db3e4..d8843c9`

| File | Verdict | Basis |
|---|---|---|
| `lab/reviews/code-review-adr009-010-verify6-codex-gpt63-astra.md` | **CLEAN** | Accurate historical audit artifact for its designated commit. |
| `lab/wiki/log.md` | **DOC FIX** | Lines 7–18 overstate complete remediation, exact certification, effective crowding invariance and historical protection. Regression counts verified. |
| `src/dsl.jl` | **DOC FIX** | Lines 2099–2106 need qualification concerning canonical equivalence and actual reaction deduplication. B05. |
| `src/marked_events.jl` | **NEEDS FIXES** | Stationary inversion, historical completeness defaults and extant-history documentation. B03–B04, B06–B07. |
| `src/metadata.jl` | **NEEDS FIXES** | Canonical reaction groups can retain duplicate identical-rule reactions. B05. |
| `src/solvers/marked_individual.jl` | **NEEDS FIXES** | Replacement exposure, partition invariance, rounded-residual certification and deterministic precedence. B01–B04. |
| `test/test_adr009_010_audit_regressions.jl` | **COVERAGE FIX** | All 514 assertions pass. Add B01–B07, particularly stationary roots and persistent population changes. |
| `vignettes/30_marked_populations_and_remaster_lineages.qmd` | **DOC FIX** | All seven cells pass. Line 223 omits extinct introduced founders from the history requirement. B07. |

| Certification | Count |
|---|---:|
| CLEAN | 1 |
| NEEDS FIXES | 3 |
| DOC FIX | 3 |
| COVERAGE FIX | 1 |
| **Total** | **8** |

### Carry-forward certification

The explicit ten-path comparison returned Git exit status `0`. Every previously certified file was unchanged in the requested range.

| File | Verdict |
|---|---|
| `src/experimental.jl` | **CLEAN** |
| `src/Sellke.jl` | **CLEAN** |
| `src/stratify.jl` | **CLEAN** |
| `src/solvers/individual.jl` | **CLEAN** |
| `src/noise.jl` | **CLEAN** |
| `test/test_marked_individual.jl` | **CLEAN** |
| `test/test_remaster_lineage.jl` | **CLEAN** |
| `docs/make.jl` | **CLEAN** |
| `lab/wiki/decisions/adr-009-marked-population-events.md` | **CLEAN** |
| `lab/reviews/code-review-adr009-010-verify5-codex-gpt63-astra.md` | **CLEAN** |

### Recommended remediation order

1. Correct replacement crowding origins and persistent-introduction invariance — B01–B02.
2. Preserve exact exposure information across clock transformations — B03.
3. Certify stationary roots and deterministic action precedence — B04.
4. Reconcile symbolic deduplication and historical completeness — B05–B06.
5. Extend regression coverage and correct documentation — B07 and associated qualifications.

**Final verdict: NEEDS FIXES.** All original Pass 6 reproductions and all 4,758 regression assertions pass. Four high-severity ordinary-scale biological defects remain independently reproducible at `d8843c9`.