# Sellke.jl — Pass 9 verification audit

## 1. Executive summary

| Item | Result |
|---|---|
| Audited commit | `eb6ccc12b00995600f90a51ead52b93ab1fb2f72` |
| Baseline | `75e50cae6bfd8d13d13a9ce1df912eee5eb41d73` |
| Julia | 1.13.4 |
| Modified files | 5, independently verified |
| Carry-forward certification | 15/15 unchanged |
| Regression assertions | **5,001/5,001 PASS** |
| Vignette 30 | **7/7 cells PASS** |
| Overall verdict | **NEEDS FIXES** |

All seven original Pass 8 reproductions pass. Independent adversarial verification identified **five remaining ordinary-scale findings**, including incorrect biological outcomes, inconsistent censuses, and incorrect historical phylogeny exports.

The most consequential defect allows a founder to reproduce after its mathematically exact crowding death, despite zero subsequent crowding intensity.

### Severity counts

| Severity | Count |
|---|---:|
| Critical | 0 |
| High | 2 |
| Medium | 2 |
| Low | 1 |
| **Total** | **5** |

### Pass 8 disposition

| Status | Findings | Count |
|---|---|---:|
| FIXED | C06 | 1 |
| PARTIAL | C01, C02, C03, C04, C05, C07 | 6 |
| OPEN | — | 0 |

`PARTIAL` means the original reproduction passes, but an independently reproduced variation still violates the relevant requirement.

### Executed Julia verification

All Julia verification used `/Users/sdwfrost/.juliaup/bin/julia --project=. --startup-file=no`, with `-O0` or `--compile=min -O0`. Principal counterexamples were reconfirmed using normal compilation at `-O0`.

| Verification | Result |
|---|---:|
| `test_adr009_010_audit_regressions.jl` | 757/757 PASS |
| ↳ Pass 8 C01–C07 testset, included above | 65/65 PASS |
| `test_marked_individual.jl` | 1,789/1,789 PASS |
| `test_remaster_lineage.jl` | 452/452 PASS |
| `test_dsl.jl` | 34/34 PASS |
| `test_dsl_v2.jl` | 95/95 PASS |
| `test_individual.jl` | 1,604/1,604 PASS |
| `test_noise.jl` | 270/270 PASS |
| **Seven-file regression total** | **5,001/5,001 PASS** |
| Vignette 30, in-memory execution | 7/7 PASS |
| Simultaneous crowding deaths, two independent grids | 3,024/3,024 PASS |
| Multi-breakpoint rate and hazard grid, event checks | 6,480/6,480 PASS |
| Same grid, census checks | 6,480/6,480 PASS |
| Additional single-clock boundary grid | 1,047/1,050 PASS |
| Targeted census counterexamples | 0/18 PASS |
| Restarted stationary ramp controls | 360/360 PASS |
| Additional early-action stationary ramps | 21/72 PASS |
| Piecewise stationary ramps within rational size limit | 774/774 PASS |
| Piecewise stationary ramps exceeding rational size limit | 24/90 PASS |
| Stationary crowding after stochastic birth, horizon variations | 6/24 PASS |
| Nonstationary action controls | 12/12 PASS |
| Legacy default and explicit-horizon export checks | 984/1,008 PASS |
| Legacy successful solves with different save grids | 156/168 PASS |
| Conservative removal diagnostics | 84/84 PASS |
| Conservative completion diagnostics | 0/36 PASS |

The independent grids overlap in purpose and are reported separately.

**Read-only compliance.** The complete commit-range diff contained five files and 56 hunks. Explicit comparison of the 15 carry-forward files returned exit status `0`. The final scoped working-tree and index comparisons against `eb6ccc1` also returned `0`. No repository files were created, edited, deleted or staged. None of the six excluded reviews was accessed. `docs/make.jl` was not executed.

All findings below use ordinary scientific inputs. No extreme IEEE-754 constructions are included.

---

## 2. Verification matrix for C01–C07

| ID | Verdict | Independent verification |
|---|---|---|
| C01 | **PARTIAL** | Original empty-batch `BoundsError` resolved. Shared crowding certification is present in Heap selection, batch collection and deterministic-boundary comparison. All 3,024 simultaneous crowding controls passed. Stationary crowding after a stochastic birth still loses exact horizon crossings. D01–D02. |
| C02 | **PARTIAL** | Original terminal and nonterminal exhaustion cases pass, including zero and nonzero post-knot intensities and intrinsic-versus-birth ties. Additional single-clock cases expose incorrect pre/post censuses and historical timestamps. D01–D02. |
| C03 | **PARTIAL** | Original missing Heap birth resolved. Multi-step scalar rates, environment actions, `ConstantHazard` and `QuadraticRampHazard` controls pass. Successful scalar deadline construction can still return a coordinate on the wrong side of an exact boundary. D02. |
| C04 | **PARTIAL** | Original `.03` replacement and ordinary restart controls pass across all three channels, both tolerances and all configurations. The 256-bit rational denominator limit still permits stationary-root drift, missing events and incorrect precedence. D01. |
| C05 | **PARTIAL** | All seven implemented historical arities, inferred and parameterized, reject default export of interrupted batches. Arity 12 permits explicit export at and beyond an earlier interrupted batch. Arity 10 can truncate successful historical exports. D03–D04. |
| C06 | **FIXED** | Independently verified the strict exposure deficit at Float64 `1/3` and exact nonstationary equality at `0.5`. All 12 action-precedence controls passed. |
| C07 | **PARTIAL** | Removal-uncertainty wording is corrected. The completion diagnostic now makes a similarly unjustified assertion for legacy `MaxIters` reconstructions. The remediation log requires qualification. D05. |

All principal solver grids covered Separable Scan, Separable Heap and General Scan with `tie_tol` equal to `0.0` and `1e-10`.

---

## 3. New or remaining ordinary-scale findings

### Shared runnable Julia setup

The following definitions apply to every reproducer below.

```julia
using Sellke, Sellke.Experimental, SciMLBase

N = SellkeNoise(1, 1)

F(i, z=0.) = IndividualRecord(i, founder_lineage_key(i), z)
E(l, i) = draw_exp(N, l, founder_lineage_key(i), 1)

B(i) = E(LANE_MARK_BIRTH, i)
C(i) = E(LANE_MARK_DEATH_CROWDING, i)
D(i) = E(LANE_MARK_DEATH_INTRINSIC, i)

P(fs; kw...) = MarkedPopulationProblem(;
    initial_individuals=fs,
    noise=N,
    tspan=(0., 1.),
    clock_structure=SeparableClock(),
    offspring_mark=(args...) -> 0.,
    kw...
)

legacy(s, n) = MarkedPopulationSolution(
    ntuple(i -> getfield(s, i), n)...
)

events(s) = [(e.kind, e.time) for e in s.events]
```

File abbreviations used below:

- **MI** — `src/solvers/marked_individual.jl`
- **ME** — `src/marked_events.jl`
- **TR** — `test/test_adr009_010_audit_regressions.jl`

### D01 — High — Rational size cutoff defeats stationary-root certification

**MI:723–724, 752–761, 809–811, 846–848, 1175–1193, 1566–1574, 3185–3193**  
**ME:1722–1724, 1794–1805**

#### A. Extraneous offspring after exact crowding death

```julia
ramp(b, opt) = QuadraticRampHazard(
    b=0., r=0., w=3b,
    trait_of=x -> 6b,
    optimum=opt
)

p = P(
    [F(7, 1.)];
    birth_rate=(r,s,t) -> 7r.mark,
    crowding_integral=ramp(
        C(7),
        ramp_hold_optimum(speed=12C(7), stop=.5)
    )
)

s = solve(
    p, MarkedHeapSolver();
    save_events=true,
    saveat=[0., .5, 1.],
    census_timing=:post_action
)

@show events(s) s.n
```

**Observed in all six configurations/tolerance combinations**

```julia
[(:birth, 0.27335395225111675),
 (:birth, 0.6827783893322944),
 (:death_crowding, 0.6827783893322944)]

s.n = [1, 2, 2]
```

**Expected**

```julia
[(:birth, 0.27335395225111675),
 (:death_crowding, 0.5)]

s.n = [1, 1, 1]
```

Writing \(b=C(7)\), the founder's crowding intensity is

\[
h(t)=6b(1-2t)^2,\qquad 0\leq t\leq 0.5.
\]

Consequently,

\[
H(t)=b[1-(1-2t)^3],\qquad H(0.5)=b.
\]

The intensity is identically zero thereafter. The first offspring has zero mark and therefore zero birth rate. The founder must die at `0.5` before its second birth opportunity.

The first stochastic birth commits a crowding exposure whose exact rational denominator has **372 bits**. `_rat_size_ok` rejects that exposure, losing the exact target required by the new stationary-root certification.

The following variations were independently verified.

| Horizon | Knot at `0.5` | Passed |
|---|---|---:|
| `0.5` | No | 0/6 |
| `0.5` | Yes | 6/6 |
| `1.0` | No | 0/6 |
| `1.0` | Yes | 0/6 |

A redundant terminal knot changes the result.

#### B. Environment replacement independently reproduces the defect

Reuse `ramp` from D01-A.

```julia
opt(b,t) = (
    optimum=ramp_hold_optimum(speed=12b, stop=t),
)

for b in (B(22), D(22))
    a = MarkedAction(
        .000001,
        c -> set_environment!(c, opt(b, .5))
    )

    h = ramp(b, nothing)

    kw = b == B(22) ?
        (; birth_hazard=h, actions=[a]) :
        (; intrinsic_hazard=h,
           actions=[a, MarkedAction(.5, c -> cull!(c, r -> true))])

    @show events(solve(
        P([F(22)]; environment=opt(b, 2.), kw...),
        MarkedHeapSolver();
        save_events=true
    ))
end
```

| Channel | Observed | Expected |
|---|---|---|
| Birth | Only the environment action | Environment action, then birth at `0.5` |
| Intrinsic | Death at `0.49999999999722533`, then action | Cull at `0.5`, then action |

The restarted exact residuals require 262 and 260 denominator bits respectively. The corresponding `.03` controls pass.

A separate crowding-versus-birth variation produced an erroneous birth at `0.5` with zero tolerance.

**Recommended fix.** Preserve sufficient exact exposure information across ordinary-scale quadratic segments. If bounded rational storage is retained, implement a correctness-preserving fallback capable of certifying the stationary integral against the original accumulated threshold. Never silently substitute a rounded residual when that substitution can change exhaustion or event precedence.

Add stochastic interruption, stationary plateau and denominator-limit regressions across all three channels.

---

### D02 — High — Successful scalar deadlines can cross the wrong side of an exact census boundary

**MI:481–491, 643–652, 1135–1144, 1186–1208, 1605–1619, 2268–2272, 2318–2339, 3224–3238, 3911–3915, 3939–3965**

```julia
for (f,i,x,T) in (
    (B,4,.04,1.),
    (C,1,.015,1.),
    (B,7,.05,1.01)
)
    v = f(i)
    rate = t -> t < x ? 2v : t < 2x ? 0. : v

    k = T == 1. ? [x,2x] : [x,2x,1.]

    kw = f === B ?
        (; birth_rate=(r,s,t) -> rate(t)) :
        (; crowding_rate=(s,t) -> rate(t))

    p = P(
        [F(i)];
        tspan=(0.,T),
        hazard_knots_fn=e -> k,
        kw...
    )

    s = solve(
        p, MarkedHeapSolver();
        saveat=[0.,1.],
        save_events=true,
        save_pedigree=true,
        census_timing=T == 1. ? :pre_action : :post_action
    )

    @show events(s) s.n to_newick(s; t_end=1.)
end
```

Every case has the exact mathematical exposure

\[
2vx+0(2x-x)+v(1-2x)=v.
\]

The crossing is exactly `1.0`, including under the exact binary representations of the supplied inputs.

| Case | Recorded event | Observed census | Expected census |
|---|---|---|---|
| Birth, founder 4 | `birth` at `1.0` | `[1,2]` | `[1,1]` |
| Crowding, founder 1 | `death_crowding` at `1.0` | `[1,0]` | `[1,1]` |
| Birth, founder 7, nonterminal knot | `birth` at `1.0` | `[1,1]` | `[1,2]` |

All **18/18** targeted configuration/tolerance combinations reproduce the errors.

For founder 7, historical export additionally returns:

```text
(ind_1:1.0);
```

The child born exactly at `1.0` should be included.

Inspection of the retained compensated lifecycle timestamps established:

| Case | Internal offset from `1.0` |
|---|---:|
| Birth, founder 4 | `-6.162975822039155e-33` |
| Crowding, founder 1 | `-6.162975822039155e-33` |
| Birth, founder 7 | `+3.0814879110195774e-33` |

These are internally generated arithmetic errors from ordinary inputs. Their observable consequences are whole-individual census errors and missing tree tips.

The certified helpers recover certain missed candidates, but a successful rounded candidate can bypass exact coordinate reconciliation. Furthermore, the exact stochastic comparison path generally activates only when multiple nearby candidates exist.

**Recommended fix.** Reconstruct scalar deadlines from the available rational residual and rate, including successful singleton candidates. Preserve the exact crossing coordinate consistently through selection, Heap storage, census emission and lifecycle recording. Apply the same rule when an unchanged rate preserves a cached deadline across a redundant knot.

---

### D03 — Medium — Arity 12 permits historical export at and beyond an interrupted batch

**ME:2687–2695, 2771–2778, 3552–3569**

```julia
p = P(
    [F(1), F(2)];
    birth_rate=(r,s,t) -> 2B(r.id)
)

s = solve(
    p, MarkedScanSolver(max_events=1);
    save_events=true
)

z = legacy(s, 12)

@show s.t_reached z.t_reached
@show to_newick(z; t_end=.5)
@show to_newick(z; t_end=.75)
```

**Observed**

```julia
s.t_reached = 0.5
z.t_reached = 1.0
```

Both exports succeed.

```text
((ind_3:0.0,ind_1:0.0):0.5,ind_2:0.5);
((ind_3:0.25,ind_1:0.25):0.5,ind_2:0.75);
```

**Expected.** Both queries throw `ArgumentError`, as they do for the original solution.

The reconstructed solution correctly sets `t_reached_complete=false`, but assigns `tspan[2]` as its reached coordinate. The incomplete-batch guard then applies only at the scheduled end time.

Both inferred and parameterized arity-12 constructors reproduce this defect across all three configurations and both tolerances, giving **24/24 incorrect explicit exports**.

**Recommended fix.** Treat the reached coordinate as uncertified when a historical truncated constructor lacks that information. Recover a defensible historical boundary from retained records where possible and reject exports whose completeness cannot be established.

---

### D04 — Medium — Arity 10 silently truncates successful solves with sparse `saveat`

**ME:2672–2685, 2764–2769, 3552–3560, 3595–3605**

```julia
s = solve(
    P([F(1)]; birth_rate=(r,s,t) -> B(1)),
    MarkedScanSolver();
    saveat=[0.,.5],
    save_events=true
)

z = legacy(s, 10)

@show s.retcode events(z) z.t_reached
@show to_newick(z) to_newick(s)
```

**Observed**

```julia
s.retcode = SciMLBase.ReturnCode.Success
events(z) = [(:birth, 1.0)]
z.t_reached = 0.5
```

```text
Reconstructed: (ind_1:0.5);
Original:      (ind_2:0.0,ind_1:0.0);
```

The constructor derives its simulation horizon from `t[end]`, even though the saved event history explicitly contains a later birth.

**Expected.** A completed reconstruction must preserve the recorded birth or reject default complete export when the actual simulation horizon cannot be established.

Both constructor forms reproduce the defect in all six solver/tolerance combinations. The corresponding full-save-grid controls pass.

**Recommended fix.** Distinguish the last requested census from the completed simulation time. Validate inferred horizons against retained event and individual histories, and conservatively reject ambiguous default exports.

---

### D05 — Low — Conservative completion rejection falsely asserts batch interruption

**ME:2672–2695, 2744–2752, 3564–3566**  
**MI:2131–2135, 3723–3728**

```julia
p = P(
    [F(1), F(2)];
    birth_rate=(r,s,t) -> r.id == 1 ? 2B(1) : B(2)
)

s = solve(
    p, MarkedScanSolver(max_events=1);
    saveat=[0.,.5,1.],
    save_events=true
)

@show s.retcode s.t_reached s.t_reached_complete

try
    to_newick(legacy(s, 14))
catch e
    @show e
end
```

**Observed**

```julia
s.retcode = SciMLBase.ReturnCode.MaxIters
s.t_reached = 0.5
s.t_reached_complete = true
```

The reconstructed solution throws:

```text
Cannot export phylogeny at t_end = 0.5: simulation stopped
with MaxIters before completing simultaneous events at t = 0.5.
```

The original solution completed its only event at `0.5`. The event budget prevents advancement to a later event.

Arity 10, 12 and 14 constructors, in both forms, produced misleading diagnostics in **36/36** checks.

**Expected.** Conservative rejection is reasonable where completion information is absent. The diagnostic must distinguish unknown completion from a known interrupted batch.

**Recommended fix.** Represent completion explicitly as known-complete, known-incomplete or unknown, or adopt uncertainty-aware wording analogous to the corrected removal diagnostic.

### Documentation accuracy

`lab/wiki/log.md:7–15,19,23–25` requires qualification.

- The descriptions of shared certification helpers and constructor defaults accurately describe the implementation.
- The broader claims of complete remediation, stationary-root certification without drift and protection of truncated historical exports are contradicted by D01–D05.
- The logged **5,001 regression assertions** and **65 new Pass 8 testset assertions** are accurate. C06 adds six further assertions to the previous testset.
- All seven Vignette 30 cells passed independently.
- The existing `docs/build/api.html` measures 410,916 bytes, consistent with the logged 401.29 KiB. The historical Documenter build exit status was not independently reverified.

---

## 4. Scoped file certification

### Five modified files

| File | Verdict | Basis |
|---|---|---|
| `lab/reviews/code-review-adr009-010-verify8-codex-gpt63-astra.md` | **CLEAN** | Historical audit accurately records its designated baseline and reproductions. |
| `lab/wiki/log.md` | **DOC FIX** | Qualify remediation and completeness claims in light of D01–D05. Test counts verified. |
| `src/marked_events.jl` | **NEEDS FIXES** | Stationary-target fallback and legacy horizon/completion handling. D01, D03–D05. |
| `src/solvers/marked_individual.jl` | **NEEDS FIXES** | Rational exposure cutoff and successful deadline coordinate reconciliation. D01–D02. |
| `test/test_adr009_010_audit_regressions.jl` | **COVERAGE FIX** | All 757 assertions pass. C06 is correctly repaired. Add D01–D05 controls. |

### Fifteen carry-forward files

The explicit 15-path comparison confirmed every file exists at the target commit and is unchanged from `75e50ca`.

| File | Verdict |
|---|---|
| `src/experimental.jl` | **CLEAN** |
| `src/Sellke.jl` | **CLEAN** |
| `src/stratify.jl` | **CLEAN** |
| `src/solvers/individual.jl` | **CLEAN** |
| `src/noise.jl` | **CLEAN** |
| `src/dsl.jl` | **CLEAN** |
| `src/metadata.jl` | **CLEAN** |
| `vignettes/30_marked_populations_and_remaster_lineages.qmd` | **CLEAN** |
| `test/test_marked_individual.jl` | **CLEAN** |
| `test/test_remaster_lineage.jl` | **CLEAN** |
| `docs/make.jl` | **CLEAN** |
| `lab/wiki/decisions/adr-009-marked-population-events.md` | **CLEAN** |
| `lab/reviews/code-review-adr009-010-verify5-codex-gpt63-astra.md` | **CLEAN** |
| `lab/reviews/code-review-adr009-010-verify6-codex-gpt63-astra.md` | **CLEAN** |
| `lab/reviews/code-review-adr009-010-verify7-codex-gpt63-astra.md` | **CLEAN** |

### Overall certification

| Certification | Count |
|---|---:|
| CLEAN | 16 |
| NEEDS FIXES | 2 |
| DOC FIX | 1 |
| COVERAGE FIX | 1 |
| **Total** | **20** |

## Recommended remediation order

1. **D01** — Preserve stationary-root certification when rational exposure storage exceeds its current bound.
2. **D02** — Reconcile successful scalar deadlines with exact mathematical crossing coordinates.
3. **D03–D04** — Prevent historical constructors from fabricating simulation horizons.
4. **D05** — Correct completion-uncertainty diagnostics and qualify the remediation log.

**Final verdict: NEEDS FIXES.** All 5,001 regression assertions and seven vignette cells pass. Two independently reproducible high-severity ordinary-scale solver defects remain at `eb6ccc1`.