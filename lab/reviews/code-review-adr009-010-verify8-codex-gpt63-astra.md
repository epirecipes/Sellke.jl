# Sellke.jl — Pass 8 verification audit

## 1. Executive summary

| Item | Result |
|---|---|
| Audited commit | `75e50cae6bfd8d13d13a9ce1df912eee5eb41d73` |
| Baseline | `d8843c9` |
| Julia | 1.13.4 |
| Modified files | 8, independently verified |
| Carry-forward certification | 11/11 unchanged |
| Regression assertions | **4,930/4,930 PASS** |
| Vignette 30 | **7/7 cells PASS** |
| Overall verdict | **NEEDS FIXES** |

The remediation fixes all seven original Pass 7 reproductions. Independent adversarial verification identified **seven remaining ordinary-scale findings**, including a heap exception, lost terminal events, incorrect biological precedence, and incomplete historical tree export.

The central mathematical issue is that exact rational exposure information is now available, but several downstream scheduling and inversion paths still make decisions using rounded residuals.

### Severity counts

| Severity | Count |
|---|---:|
| Critical | 0 |
| High | 4 |
| Medium | 1 |
| Low | 2 |
| **Total** | **7** |

### Pass 7 disposition

| Status | Findings | Count |
|---|---|---:|
| FIXED | B01, B05, B07 | 3 |
| PARTIAL | B02, B03, B04, B06 | 4 |
| OPEN | — | 0 |

`PARTIAL` means the original reproduction passes, but an independently reproduced variation still violates the relevant requirement.

### Executed Julia verification

All Julia runs used `/Users/sdwfrost/.juliaup/bin/julia --project=. --startup-file=no`, with `-O0` or `--compile=min -O0`. The principal counterexamples were reconfirmed with normal compilation at `-O0`.

| Verification | Result |
|---|---:|
| `test_adr009_010_audit_regressions.jl` | 686/686 PASS |
| ↳ Pass 7 B01–B07 testset, included above | 172/172 PASS |
| `test_marked_individual.jl` | 1,789/1,789 PASS |
| `test_remaster_lineage.jl` | 452/452 PASS |
| `test_dsl.jl`, `test_dsl_v2.jl`, `test_individual.jl`, `test_noise.jl` combined | 2,003/2,003 PASS |
| **Seven-file regression total** | **4,930/4,930 PASS** |
| Vignette 30, in-memory notebook execution | 7/7 PASS |
| Independent replacement grid | 216/216 PASS |
| Persistent introductions and changing crowding controls | 360/360 PASS |
| Persistent introduction with additional rate breakpoint | 238/252 PASS |
| Replacement with additional rate breakpoint | 400/420 PASS |
| Introduced crowding versus birth | 108/108 PASS |
| Proportional environment and multi-step rate changes | 1,744/1,800 PASS |
| Stochastic child-clock ties | 174/174 PASS |
| Successive crowding deaths | 198/198 PASS |
| Stationary and nonstationary ramp controls | 192/192 PASS |
| Competing genuinely moving quadratic hazards | 144/144 PASS |
| Restarted stationary ramps | 66/126 PASS |
| Symbolic composition and preservation checks | 86/86 PASS |
| Legacy constructor and historical export controls | 94/94 PASS |
| Legacy interrupted-batch protection, arities below 19 | 126/168 PASS |
| Extinct introduced-founder diagnostics | 12/12 PASS |
| Independent stochastic three-configuration parity | 48/48 PASS |

The independent grids overlap in purpose and are reported separately. The shipped regression suite was executed intact. All findings below use ordinary-scale inputs.

**Read-only compliance.** The complete commit-range diff contained eight files and 84 hunks. Explicit comparison of the 11 carry-forward files returned Git exit status `0`. The final scoped working-tree comparison also returned `0`. No repository files were created, edited, deleted or staged. None of the six excluded reviews was accessed. `docs/make.jl` was not executed.

---

## 2. Verification matrix for B01–B07

| ID | Verdict | Independent verification |
|---|---|---|
| B01 | **FIXED** | Terminal and intermediate swaps, consecutive same-time actions, and separated extinction/reintroduction pass across all three configurations, both tolerances and six crowding representations. Replacement origins are correct. |
| B02 | **PARTIAL** | Original invariant-intensity cases pass. Exact changing-intensity controls also pass for `LinearCrowdingRate`, state-dependent scalar rates and trait-dependent quadratic hazards. Additional rate breakpoints expose a heap exception and lost terminal deaths. C01–C02. |
| B03 | **PARTIAL** | Original introduced-clock and proportional mutation/replacement ties pass. Multi-step changes expose lost intrinsic deaths, incorrect births and missing heap deadlines at knots. C01–C03. |
| B04 | **PARTIAL** | Original stationary and nonstationary controls, multi-segment ramps and competing moving quadratics pass. Restarting an equivalent moving ramp defeats exact stationary-root certification and action precedence. C04. The new nonstationary regression also misidentifies a strict ordering as simultaneity. C06. |
| B05 | **FIXED** | All three requested symbolic pairs deduplicate in both orders. Conflicting rules and mixed tagging are rejected, including floating stoichiometries and within-component duplicates. Multi-reaction composition preserves species, defaults, a differential equation and one-to-one surviving reaction linkage. |
| B06 | **PARTIAL** | Unsaved legacy reconstruction rejects complete export. Saved event and lifecycle histories support valid historical export in the tested completed solutions. Arity 10, 12 and 14 constructors still erase incomplete-batch status. C05, C07. |
| B07 | **FIXED** | The extinct introduced-founder reproduction, missing-parent diagnostic, `to_newick` docstring and Vignette 30 line 223 are corrected. Tip renumbering is documented. The broader remediation claims in `lab/wiki/log.md` require qualification. |

The implemented historical positional arities below 19 are **10, 12, 14, 15, 16, 17 and 18**. Both inferred and parameterized forms were exercised. Arity 11 and 13 remain unsupported, consistent with the historical constructor set.

---

## 3. New or remaining ordinary-scale findings

### Shared runnable Julia setup

The following definitions apply to the reproductions below.

```julia
using Sellke, Sellke.Experimental, SciMLBase

N = SellkeNoise(1, 1)

E(l, i) = draw_exp(N, l, founder_lineage_key(i), 1)
B(i) = E(LANE_MARK_BIRTH, i)
D(i) = E(LANE_MARK_DEATH_INTRINSIC, i)
C(i) = E(LANE_MARK_DEATH_CROWDING, i)

F(i) = IndividualRecord(i, founder_lineage_key(i), 0.)

P(i=1; kw...) = MarkedPopulationProblem(;
    initial_individuals=[F(i)],
    noise=N,
    tspan=(0., 1.),
    offspring_mark=(args...) -> 0.,
    clock_structure=SeparableClock(),
    kw...
)

function probe(i=1; kw...)
    for (cs, A) in (
        (SeparableClock(), MarkedScanSolver),
        (SeparableClock(), MarkedHeapSolver),
        (GeneralClock(), MarkedScanSolver)
    ), tol in (0., 1e-10)
        try
            s = solve(
                P(i; kw..., clock_structure=cs),
                A(max_events=2, tie_tol=tol);
                save_events=true
            )
            println([(e.kind, e.time) for e in s.events])
        catch err
            println(err)
        end
    end
end
```

File abbreviations used below:

- **MI** — `src/solvers/marked_individual.jl`
- **ME** — `src/marked_events.jl`
- **TR** — `test/test_adr009_010_audit_regressions.jl`

### C01 — High — Exact crowding horizon recovery produces an empty heap batch

**MI:3514–3538, 3634–3652, 3776–3779**

```julia
add = MarkedAction(.15, c ->
    introduce!(c, 0.; founder_id=2);
    can_introduce=true
)

cr(s, t) = s.n_alive == 1 ? 1. :
           t < .3 ? 2C(2) : C(2)

probe(
    actions=[add],
    crowding_rate=cr,
    hazard_knots_fn=e -> (.3,)
)
```

| Configuration | Observed at both tolerances |
|---|---|
| Separable Scan | `death_crowding` at `1.0` |
| Separable Heap | `BoundsError` |
| General Scan | `death_crowding` at `1.0` |

The exception is:

```julia
BoundsError(Sellke.Experimental._BatchMember[], (1,))
```

The introduced individual's mathematical exposure is exactly

\[
2C(2)(0.3-0.15)+C(2)(1-0.3)=C(2).
\]

This equality also holds for the exact binary values of the supplied times because `0.3 == 2*0.15`.

**Expected:** One crowding death at `1.0` in every configuration.

The initial heap candidate selection recovers the missed deadline through `_check_crowd_horizon_hit`. Batch collection subsequently repeats `_crowding_candidate_rel_dd` without that recovery. It discards the certified candidate and accesses `batch_queue[1]` on an empty vector.

**Recommended fix:** Use a shared certified crowding-candidate routine for heap selection and batch collection. Preserve recovered deadlines through batch construction and enforce the nonempty-batch invariant.

### C02 — High — Deterministic knots discard exact exhaustion and change biological outcomes

**MI:1832–1839, 1863–1872, 1908–1924, 1950–1958, 2000–2017, 2164–2170, 2255–2275, 3525–3535, 3798–3803, 3893–3914**

#### Crowding death

Reuse `add` and `cr` from C01.

```julia
probe(
    actions=[add],
    crowding_rate=cr,
    hazard_knots_fn=e -> (.3, 1.)
)
```

All six runs return only:

```julia
[(:introduction, 0.15), (:action, 0.15)]
```

**Expected:** The same two records followed by `(:death_crowding, 1.0)`.

Adding a redundant terminal knot suppresses the exact death across all three configurations.

A nonterminal variation demonstrates that the error can be macroscopically large.

```julia
probe(
    tspan=(0., 1.5),
    actions=[add],
    crowding_rate=(s,t) ->
        s.n_alive == 1 ? 1. :
        t < .3 ? 2C(2) :
        t < 1. ? C(2) : 0.,
    hazard_knots_fn=e -> (.3, 1.)
)
```

Both scan configurations delay the death until **`1.5`**, despite zero crowding intensity after `1.0`. Heap encounters C01.

#### Intrinsic death versus birth

```julia
env(a) = (b=a*D(1), optimum=ramp_hold_optimum())

change(t, a) = MarkedAction(
    t, c -> set_environment!(c, env(a))
)

probe(
    environment=env(2),
    actions=[change(.01, 0), change(.02, 1)],
    intrinsic_hazard=QuadraticRampHazard(
        b=0., r=0., w=1., optimum=nothing
    ),
    birth_rate=(r,s,t) ->
        s.environment.b == 0 ? 0. :
        s.environment.b == D(1) ? B(1) : 2B(1),
    hazard_knots_fn=e -> (1.,)
)
```

| Configuration | Observed stochastic event |
|---|---|
| Separable Scan | `birth` at `1.0` |
| Separable Heap | `death_intrinsic` at `1.0` |
| General Scan | `birth` at `1.0` |

Both normalized exposures equal

\[
2(0.01)+0(0.02-0.01)+(1-0.02)=1.
\]

**Expected:** Intrinsic death alone at `1.0`, at both tolerances.

The rationally recovered candidate can lose priority to a deterministic knot. The next selection step then relies on rounded residuals or cached deadlines, with horizon recovery disabled when `has_future_time == false`. Exact exhaustion is no longer reliably represented.

**Recommended fix:** Carry certified exhaustion across actions and knots, explicitly preserving exhausted clocks at the current coordinate. Resolve them after deterministic processing and before advancing time, including when future intensity becomes zero.

### C03 — High — Heap birth deadlines rebuilt at rate knots omit exact terminal crossings

**MI:3824–3855, 3893–3909; compare MI:4178–4190**

```julia
probe(
    2;
    birth_rate=(r,s,t) ->
        t < .01 ? 2B(2) :
        t < .02 ? 0. : B(2),
    hazard_knots_fn=e -> (.01, .02)
)
```

| Configuration | Observed at both tolerances |
|---|---|
| Separable Scan | `[(:birth, 1.0)]` |
| Separable Heap | `[]` |
| General Scan | `[(:birth, 1.0)]` |

The cumulative birth exposure is exactly

\[
2B(2)(0.01)+B(2)(1-0.02)=B(2).
\]

**Expected:** One birth at `1.0`.

The heap knot-rebuild path updates `E_birth_rat`, but reconstructs the deadline using `_compute_birth_deadline_rel_dd` alone. The equivalent action-rebuild path includes additional exact horizon recovery.

Adding a terminal knot also suppresses the birth in both scan configurations, consistent with C02.

**Recommended fix:** Centralize certified deadline construction across initialization, action invalidation, rate-knot rebuilding and terminal exhaustion. Apply the exact residual check before removing a deadline from the heap.

### C04 — High — Restarted stationary ramps bypass exact root and boundary certification

**ME:1645–1649, 1782–1799; MI:1977–1995, 2034–2046, 2463–2474, 3561–3580, 3625–3629, 4098–4109**

```julia
b = B(22)

opt(t) = (
    optimum=ramp_hold_optimum(speed=12b, stop=t),
)

h = QuadraticRampHazard(
    b=0., r=0., w=3b,
    trait_of=x -> 6b,
    optimum=nothing
)

a = MarkedAction(
    .03, c -> set_environment!(c, opt(1.))
)

probe(
    22;
    environment=opt(2.),
    birth_hazard=h,
    actions=[a],
    intrinsic_hazard=ConstantHazard(2D(22))
)
```

The environment replacement changes the future hold time. The moving optimum is identical throughout the relevant interval.

The birth intensity remains

\[
h_b(t)=6b(1-2t)^2,
\qquad H_b(1/2)=b,\qquad h_b(1/2)=0.
\]

All three configurations produce the following stochastic records.

| `tie_tol` | Observed |
|---|---|
| `0.0` | `birth` at `0.4999999999961692`, then `death_intrinsic` at `0.5` |
| `1e-10` | `death_intrinsic` at `0.4999999999961692` |

**Expected:** Intrinsic death alone at exactly `0.5`.

Deterministic precedence also fails.

```julia
probe(
    22;
    environment=opt(2.),
    birth_hazard=h,
    actions=[
        a,
        MarkedAction(.5, c -> cull!(c, r -> true))
    ]
)
```

All six runs produce:

```julia
[(:action, 0.03),
 (:birth, 0.4999999999961692),
 (:cull, 0.5),
 (:cull, 0.5),
 (:action, 0.5)]
```

**Expected:** The environment action followed by one cull and its action record.

Direct internal verification established:

| Quantity | Observed |
|---|---:|
| Stored rational residual equals \(b(1-2x)^3\), \(x=0.03\) | `true` |
| Rational denominator bit length | 211 |
| Rounded residual minus exact residual | `-5.774500160165581e-34` |
| `_make_exact_clock_spec` root | `1//2` |
| Inversion result | `0.4999999999961692` |

The exact residual fits the implemented 256-bit denominator limit. `_invert_hazard_rel_dd2` nevertheless compares the stationary-point integral with the rounded two-component target. Cubic inversion amplifies the residual error sufficiently to escape the `1e-24` certification window.

**Recommended fix:** Pass the available exact residual into stationary-root inversion itself. Certify stationary crossings before relying on a root-distance filter for stochastic or deterministic precedence.

### C05 — Medium — Legacy constructors certify interrupted simultaneous batches as complete

**ME:2658–2679, 2729–2736, 3544–3550**

```julia
p = P(
    initial_individuals=[F(1), F(2)],
    birth_rate=(r,s,t) -> B(r.id)
)

s = solve(
    p, MarkedScanSolver(max_events=1);
    save_events=true
)

@show s.retcode s.t_reached_complete

for n in (10, 12, 14)
    args = ntuple(i -> getfield(s, i), n)
    r = MarkedPopulationSolution(args...)
    @show r.t_reached_complete to_newick(r)
end
```

The original solution reports:

```julia
s.retcode = SciMLBase.ReturnCode.MaxIters
s.t_reached_complete = false
```

All three reconstructed solutions report:

```julia
r.t_reached_complete = true
```

and export:

```text
((ind_3:0.0,ind_1:0.0):1.0,ind_2:1.0);
```

Founder 1 and founder 2 both have birth opportunities at exactly `1.0`. The solver stopped after processing only one.

**Expected:** Complete export at the interrupted horizon throws `ArgumentError`, as it does for the original solution.

Both inferred and parameterized constructors reproduce the issue. Arity 15 and higher preserve the supplied completion flag.

**Recommended fix:** Treat completion as uncertified for historical constructors lacking `t_reached_complete` when the return code indicates truncation. Preserve valid completed historical exports and reject claims about incomplete simultaneous batches.

### C06 — Low — The nonstationary action regression does not exercise exact simultaneity

**TR:2082–2086**

```julia
q = Rational{BigInt}
b = B(22)

@show q(1/3) < 1//3
@show q(9b)^2 * q(1/3)^3 / (3q(b)) < q(b)
```

Observed:

```julia
true
true
```

The test describes a simultaneous deterministic action and nonstationary moving-ramp crossing at `1/3`. Its supplied Float64 action time is strictly earlier than the mathematical crossing.

The exact exposure deficit at the action is approximately `2.138229017504059e-16`.

**Expected:** An exact-simultaneity regression uses a representable common crossing.

**Recommended fix:** Retain this case as a strict-before control and add a genuine nonstationary tie, such as `w=3b`, `speed=12b`, zero trait and an action at `0.5`. That construction passed independent verification.

### C07 — Low — Conservative legacy rejection falsely asserts that removals occurred

**ME:2665–2670, 2698–2744, 3554–3557**

```julia
s = solve(P())

r = MarkedPopulationSolution(
    ntuple(i -> getfield(s, i), 18)...
)

@show s.n s.n_events
@show s.has_unrecorded_removals
@show r.has_unrecorded_removals
@show to_newick(s)

try
    to_newick(r)
catch err
    @show err
end
```

Observed:

```julia
s.n = [1, 1]
s.n_events = 0
s.has_unrecorded_removals = false
r.has_unrecorded_removals = true
to_newick(s) = "(ind_1:1.0);"
```

The reconstructed solution rejects export with a diagnostic stating that removals occurred without saved history.

**Expected:** Conservative rejection is appropriate when historical completeness cannot be established. The diagnostic should distinguish uncertainty from known removals.

**Recommended fix:** Represent unknown completeness explicitly, or change the error to explain that removals occurred or cannot be ruled out from the retained history.

---

## 4. Scoped file certification

### Eight modified files

| File | Verdict | Basis |
|---|---|---|
| `lab/reviews/code-review-adr009-010-verify7-codex-gpt63-astra.md` | **CLEAN** | Historical audit accurately records its designated baseline and reproductions. |
| `lab/wiki/log.md` | **DOC FIX** | Lines 7–17 and 22–24 require qualification concerning complete remediation, exact exhaustion, stationary roots and legacy completeness. Logged test counts verified. |
| `src/dsl.jl` | **CLEAN** | Updated composition documentation agrees with independently verified canonical deduplication. |
| `src/marked_events.jl` | **NEEDS FIXES** | Rounded stationary targets, historical completion defaults and misleading completeness diagnostic. C04, C05, C07. |
| `src/metadata.jl` | **CLEAN** | Canonical grouping, symmetric conflict detection, survivor linkage and tested system reconstruction pass. |
| `src/solvers/marked_individual.jl` | **NEEDS FIXES** | Inconsistent horizon recovery, deterministic-knot exhaustion, heap rebuilding and restarted stationary crossings. C01–C04. |
| `test/test_adr009_010_audit_regressions.jl` | **COVERAGE FIX** | All 686 assertions pass. Add C01–C07 and correct the nonstationary simultaneity oracle. |
| `vignettes/30_marked_populations_and_remaster_lineages.qmd` | **CLEAN** | Corrected history qualification at line 223. All seven cells execute successfully. |

The existing `docs/build/api.html` measures 410,916 bytes, consistent with the logged 401.29 KiB. The Documenter build itself was not rerun.

### Eleven carry-forward files

The explicit eleven-path comparison returned exit status `0`. All retain their previous certification.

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
| `lab/reviews/code-review-adr009-010-verify6-codex-gpt63-astra.md` | **CLEAN** |

### Overall certification

| Certification | Count |
|---|---:|
| CLEAN | 15 |
| NEEDS FIXES | 2 |
| DOC FIX | 1 |
| COVERAGE FIX | 1 |
| **Total** | **19** |

## Recommended remediation order

1. **C01–C03:** Unify exact candidate recovery across selection, heap collection, knot rebuilding and exhaustion processing.
2. **C04:** Supply exact residuals directly to stationary-root inversion.
3. **C05 and C07:** Preserve historical uncertainty about completion and removals.
4. **C06:** Strengthen the independent mathematical regression oracles and update the remediation log.

**Final verdict: NEEDS FIXES.** All 4,930 regression assertions and seven vignette cells pass. Four high-severity ordinary-scale solver defects remain independently reproducible at `75e50ca`.