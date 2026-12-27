# ADR-011 S0–S3 — Pass 2 verification audit

## 1. Executive summary

**Verdict — NEEDS FIXES**

The remediation substantially improves ADR-011, but independent adversarial verification uncovered **10 remaining ordinary-scale findings**, including five high-severity defects.

| Audit item | Result |
|---|---|
| Branch | `feat/ddsa-surveillance-s0-s3` |
| Baseline | `6c9de9a` — verified |
| Audited HEAD | `c1d169e` — verified |
| Modified/added files inspected | 13/13 |
| Carry-forward files verified unchanged | 4/4 |
| Julia | 1.13.4 |
| Repository assertions | **3,937/3,937 passed** |
| Independent additional assertions | **208 passed** |
| In-memory S0 mutations | 5 detected, 4 survived |
| Pass 1 dispositions | **9 FIXED, 10 PARTIAL, 0 OPEN** |

### Remaining findings

| Severity | Count | Findings |
|---|---:|---|
| Critical | 0 | — |
| High | 5 | F01–F05 |
| Medium | 3 | F06–F08 |
| Low | 2 | F09–F10 |
| **Total** | **10** | |

The most consequential failures concern counterfactual branch isolation, intervention composition across the simulation start, infectious episode membership, stable identity certification, and execution-budget consistency.

### Executed Julia verification

All four requested files were executed together and individually with `--check-bounds=yes`.

| Test file | Passed | Failed | Errors |
|---|---:|---:|---:|
| `discrete_surveillance_parity.jl` | 3,406 | 0 | 0 |
| `test_episodes.jl` | 155 | 0 | 0 |
| `test_first_reports.jl` | 275 | 0 | 0 |
| `test_discrete_branching.jl` | 101 | 0 | 0 |
| **Total** | **3,937** | **0** | **0** |

Independent verification additionally included 60 exact multi-destination replay comparisons, 20,000-cohort marginal experiments, 40,000-cohort covariance experiments, checkpoint mutation probes, and nine isolated S0 mutations. Counterexamples were examined separately from passing assertion counts.

### Audit integrity

- Verified `git diff --name-only 6c9de9a..c1d169e` contains exactly the 13 specified paths.
- Verified all four carry-forward files remain unchanged.
- Confirmed the scoped working tree and index match `c1d169e` after verification.
- Created, modified, deleted, and staged **zero repository files**.
- Never accessed the seven excluded review files.
- Did not run `docs/make.jl`.
- Excluded extreme floating-point scenarios throughout.

---

## 2. Verification matrix — E01–E19

| ID | Disposition | Independent verification |
|---|---|---|
| E01 | **FIXED** | All three APIs accepted `Base.Slice(0:1)` safely. Invalid offset inputs produced `DomainError` under bounds checking. |
| E02 | **FIXED** | 60/60 exact comparisons passed across recording modes, uninterrupted execution, scheduled and dynamic changes, β deactivation/reactivation, and autonomous carry policies. |
| E03 | **PARTIAL** | Live finite/infinite prefixes, sampled prefixes and ordinary `MaxIters` cases passed. Completed infinite runs can still report a fictitious attained horizon. F07. |
| E04 | **PARTIAL** | Requested outer containers and intervention update vectors are isolated. Nested compiled exit vectors, Level-1 matrices and other mutable metadata remain shared. F01. |
| E05 | **PARTIAL** | Overlaps, mid-run insertion, repeated IDs, carry policy, repeated effects, earlier insertion and support rejection passed. Pre-start active spans are applied twice during recompilation. F02. |
| E06 | **PARTIAL** | Both requested extinction reproducers passed. Finite reviews bypass the infinite-run step budget, and some terminated runs consume an unexecuted step. F05. |
| E07 | **PARTIAL** | Activated imports and waning, structured multi-visits, ordinary labelled/per-agent execution and observed recruitment passed. Initially pruned driven classes and zero-valued intervention epochs remain problematic. F04, F06. |
| E08 | **PARTIAL** | Ordinary zero-transmission SIR and SEIR founders passed under both solvers. A competing noninfection exit produces false episodes and invalid censoring. F03. |
| E09 | **FIXED** | Problem defaults, recording buffers, `maxevents`, sampled observation mode and direct replay matched. |
| E10 | **FIXED** | Six ambiguous time-zero transfer-associated records classified `:unknown`. Two additive pulse records classified `:pulse`. |
| E11 | **FIXED** | One-way `J → S` recruitment correctly distinguished from SIRS and SEIRS return cycles. |
| E12 | **PARTIAL** | Positive-index marginals, covariance and beyond-64-lag fallback passed. Negative cohort indices and packed entity classes expose key collisions and systematic bias. F08. |
| E13 | **FIXED** | Positive and negative normalization residuals, with and without tail mass, passed across all three marking methods and cohort allocation at α = 1. |
| E14 | **PARTIAL** | Ordinary boundaries and mid-run zero-exit drains matched exactly. Time-zero intervention drains still disagree on rebase count. F09. |
| E15 | **FIXED** | Three successive snapshots preserved every tested live per-agent heap entry. Subsequent replay matched. |
| E16 | **FIXED** | Pruned autonomous, driven and entry reactions rejected without permission. Declared activation and compiled deactivation/reactivation matched replay. |
| E17 | **FIXED** | `2^31`, `UInt32(2^31)` and `typemax(UInt32)` succeeded on deterministic and QMC tapes. |
| E18 | **PARTIAL** | Timestamp, multiplicity, donor corruption and unilateral infection/recovery changes detected. Four other mutations survived. F10. |
| E19 | **PARTIAL** | Origin, tail and cutoff vocabulary corrected. The ADR and log still overstate isolation, exact sampling, replay and regression coverage. F01–F10. |

### Independent statistical results

For ten entrants with cell probabilities `(0.16, 0.40, 0.24, 0.20)`, the target covariance is

\[
\operatorname{Cov}(Z_0,Z_1)
=-10(0.16)(0.40)=-0.64.
\]

| Deterministic experiment | Observed covariance |
|---|---:|
| Positive cohorts, 40,000 | −0.640131 |
| Negative cohorts, 40,000 | −0.621113 |
| Beyond-64-lag fallback, 40,000 | −0.638945 |

The original positive-index single-entrant experiment returned exactly `5,000 / 10,000 / 5,000` across 20,000 cohorts. The negative-index failure is independently reproducible through direct key inspection in F08.

---

## 3. New or remaining ordinary-scale findings

### Shared Julia setup

The following definitions are shared by the reproducers below. Run from the repository root with the requested Julia executable and `--check-bounds=yes`.

```julia
using Sellke, Catalyst, SciMLBase, Distributions, Test

sir = @sellke_network begin
    β/N, S + I --> 2I
    γ, I --> R
end

u0 = [:S=>30, :I=>4, :R=>0]
pars = [:β=>.5, :γ=>.2, :N=>34.]

P(; b=.5, g=.2, t=(0.,10.), seed=1, kw...) =
    SellkeProblem(sir, u0, t,
        [:β=>b, :γ=>g, :N=>34.]; seed, kw...)

A(; kw...) = SellkeDiscrete(dt=1.; kw...)
opt = (save_events=true, save_transmission_tree=true)

st(q=P(), a=A(); kw...) =
    start_discrete(q, a; opt..., kw...)

sol(q=P(), a=A()) = solve(q, a; opt...)
adv(x,t=10) = advance_to!(x,t)
F(x) = finalize_solution(x)
cap = episode_capabilities
sch = schedule_effect!

iv(t,k,v,c=true) =
    ScheduledIntervention(t,[k=>v];carry_autonomous=c)
```

### F01 — High — Nested checkpoint state remains mutable across branches

**Locations:** `src/solvers/discrete_branching.jl:288–337`, particularly `319–335`.

```julia
x = st()
cp = checkpoint(x)
a = fork_state(cp)
b = fork_state(cp)

rates = a.auto_exits_vec[2].rates
B = a.l1_arg.B
old_rates, old_B = copy(rates), copy(B)

try
    rates[1] = .9
    @show [z.epoch_specs[1][2].rates[1]
           for z in (x,cp._state,a,b)]

    B[1] = 0.
    @show adv(b).u
finally
    rates .= old_rates
    B .= old_B
end

@show adv(x).u
```

**Observed**

```text
[0.9, 0.9, 0.9, 0.9]
Sibling final state: [30,0,4]
Parent final state:  [13,10,11]
```

**Expected:** The sibling and parent retain their original recovery rates and produce identical trajectories.

The outer vectors are copied correctly. Their `CompiledAutonomousExit` elements still contain shared mutable arrays. The Level-1 transmission matrix is shared directly. I also confirmed aliasing of `driven_h_exprs` and `alg.interventions` update payloads.

**Recommended fix:** Deep-copy nested simulation-owned compiled data, including Level-1 matrices and exit specification payloads. Alternatively, enforce genuinely immutable shared compiled representations. Add mutation tests that verify subsequent trajectories.

---

### F02 — High — Pre-start intervention spans are applied twice

**Locations:** `src/solvers/discrete_branching.jl:599–634,1076–1109`.

```julia
a = scale_param(:β,.5; during=(-2.,6.))
q = remake(P(seed=3);
    interventions=InterventionProgram([a]))

x = st(q)
sch(x,set_param(:γ,.2;at=3.))

@show [(v.time,v.updates) for v in x.ivs]
@show adv(x).u sol(q).u[end]
```

| Quantity | Observed | Expected |
|---|---|---|
| β at day 3 | 0.125 | 0.25 |
| β at day 6 | 0.25 | 0.50 |
| Final state | `[26,0,8]` | `[16,9,9]` |

The newly scheduled γ update is a no-op.

`base_p_sym` already incorporates the pre-start β scaling. Recompilation retains the original atom and scales that adjusted baseline again.

**Recommended fix:** Compile retained declarative atoms against the original unmodified parameter dictionary. Keep the effective initialization parameters separate from the algebraic baseline.

---

### F03 — High — Zero transmission fabricates episodes from noninfection exits

**Locations:** `src/solvers/individual.jl:1505–1530`; `src/episodes.jl:321–342`.

```julia
mg = @sellke_network begin
    β/N, S + I --> 2I
    γ, I --> R
    .15, S --> R
end

q = SellkeProblem(mg,u0,(0.,10.),
    [:β=>0.,:γ=>.2,:N=>34.];seed=1)

for a in (A(),SellkeIndividual())
    l = sol(q,a)
    e = each_episode(l)
    @show l.u[end] length(e)
    @show count(z->z.compartment==:R,e)
    @show count(z->z.censored,e)
end
```

Both solvers produced the same defect.

| Quantity | Observed | Expected |
|---|---:|---:|
| Final infectious population | 0 | 0 |
| Episodes | 27 | 4 |
| Episodes entering R | 23 | 0 |
| Censored episodes | 27 | 0 |

The structural fallback includes every non-driven destination of a driven reaction. Consequently, the unrelated `S → R` exit places R inside the infectious subsystem.

A separate probe with no initial infectives and four initial recovered individuals incorrectly rejected a legitimately empty infection tree.

**Recommended fix:** Restrict structural fallback and coverage validation to genuine infection reactions, their infectious catalysts and appropriate exposed predecessors. Use one consistent subsystem definition for recording and capability validation.

---

### F04 — High — Dynamically activated transmission certifies anonymous ranks as stable identities

**Locations:** `src/episodes.jl:249–268,271–288`; `src/solvers/discrete_branching.jl:1348–1351`.

```julia
x = st(P(b=0.);mutable_params=[:β])
sch(x,:β=>1.,1.)
l = F(adv(x))

@show x.pools[1].mode
@show x.pools[1].label_perm
@show length(each_episode(l))
@show cap(l).has_stable_entity_id
```

**Observed**

```text
:lazy_ord
nothing
33
true
```

**Expected:** `has_stable_entity_id == false`.

The helper accepts `epoch_reps` but reconstructs the driven plan from the original pruned report. Its empty-plan shortcut incorrectly grants stable identity.

The equivalent pre-scheduled full replay exhibits the same defect.

**Recommended fix:** Persist actual initialized pool identity semantics in solution metadata. At minimum, reconstruct the effective initial plan using intervention-touched parameters and distinguish anonymous ranks from labelled permutations.

---

### F05 — High — Finite reviews bypass infinite-run execution limits

**Locations:** `src/solvers/discrete.jl:1515–1544,1599–1605,2195–2209`; `src/solvers/discrete_branching.jl:1207–1226`.

```julia
q = P(t=(0.,Inf),b=.05,g=.05,maxevents=3)
x = st(q)

adv(x,8)
@show x.st.t x.st.retcode

adv(x,Inf)
r = sol(q)

@show x.st.t x.u x.st.n_events
@show r.t[end] r.u[end] r.n_events
```

| Result | Reviewed branch | Full replay |
|---|---|---|
| Terminal time | 8 | 3 |
| Final state | `[30,2,2]` | `[30,3,1]` |
| Events | 2 | 1 |
| Terminal retcode | `MaxIters` | `MaxIters` |

The finite review reaches day 8 with `Success` before the subsequent unbounded advance reports `MaxIters`.

A separate counterexample demonstrates an unexecuted step being consumed.

```julia
x = adv(st(P(t=(0.,Inf));maxevents=3),Inf)
@show x.st.t x.st.step_idx x.ts
```

```text
t = 2.0
step_idx = 3
ts = [0.0,1.0,2.0]
```

**Expected:** Review partitioning preserves the original execution budget. An abandoned transition with zero committed events does not increment `step_idx`.

**Recommended fix:** Separate the unbounded-problem budget check from extinction gating. Apply the original budget consistently across finite reviews and commit the step counter only when the transition is committed.

---

### F06 — Medium — Zero-valued updates create fictitious reinfection and entry capabilities

**Locations:** `src/episodes.jl:115–144,174–216,219–233`.

```julia
dyn = @sellke_network begin
    β/N, S + I --> 2I
    γ, I --> R
    η, 0 --> I
    ω, R --> S
end

q = SellkeProblem(dyn,u0,(0.,10.),
    [pars;:η=>0.;:ω=>0.];
    equivalence=:labelled,seed=1)

for vs in (ScheduledIntervention[],
           [iv(1.,:ω,0.)],
           [iv(1.,:η,0.)])
    c = cap(sol(q,A(interventions=vs)))
    @show c.has_reinfection c.has_stable_entity_id
end
```

| Schedule | Reinfection | Stable identity |
|---|---|---|
| None | false | true |
| ω → 0 | **true** | **false** |
| η → 0 | false | **false** |

**Expected:** All three return `(false,true)`.

The compiled reaction set retains intervention-touched parameters even when their effective rates remain zero. Capability reporting treats this structural retention as realized model capability.

I also reproduced future waning activation being included after a `MaxIters` termination that occurred before the intervention.

**Recommended fix:** Evaluate effective nonzero reaction support over attained epochs. Exclude future unattained epochs and distinguish compile-time retention from dynamically enabled reactions.

---

### F07 — Medium — Infinite-horizon save-grid padding becomes a false observation horizon

**Locations:** `src/episodes.jl:291–317,378–380`; `src/solvers/discrete_branching.jl:1285–1294`; `src/solvers/discrete.jl:2759–2766`.

```julia
x = st(P(t=(0.,Inf),b=0.,g=0.);
       saveat=[0.,30.])

adv(x,Inf)
l = F(x)

@show x.st.t l.t
@show cap(l).horizon_time cap(l).reasons
@show first(each_episode(l))
```

**Observed**

```text
Attained time: 0.0
Saved times: [0.0,30.0]
Reported horizon: 30.0
First founder: censored@30.0
```

The diagnostic describes day 30 as a lower bound on the attained stopping horizon.

An ordinary SIR extinction at day 47 similarly reports horizon 100 when `saveat=[0.,100.]`.

**Expected:** The attained stopping horizon and extrapolated absorbing-state save points remain distinguishable. A padded day 100 cannot be a lower bound on an attained stopping time of day 47.

**Recommended fix:** Persist explicit attained simulation time separately from requested observation-grid endpoints. Use attained time for stopping-horizon diagnostics and define any absorbing-state extrapolation separately.

---

### F08 — Medium — Deterministic observation keys collapse for negative cohorts and packed entity IDs

**Locations:** `src/noise.jl:945–959,968–970`; `src/observations.jl:1628–1636`.

```julia
n = DeterministicSellkeNoise()

f(k) = Sellke.draw_uniform(n,
    Sellke.LANE_OBS_DELAY,
    reinterpret(UInt64,k),
    (UInt64(1)<<32)|1,1)

@show length(unique(f.(-1000:-1)))
@show length(unique(f.(1:1000)))
@show f(-1)==f(0)

@show sum(allocate_first_reports(
    n,k,1,.01,[1.]).lag_counts[1]
    for k=-20000:-1)

@show [Sellke.draw_uniform(n,
    Sellke.LANE_OBS_DELAY,
    Sellke.pack_entity_id(c,1),1,1)
    for c in (0,1,2,20000)]
```

**Observed**

```text
Distinct negative-cohort uniforms: 65
Distinct positive-cohort uniforms: 1000
f(-1) == f(0): true
Captured negative cohorts: 0
```

All four packed entity classes produced the identical uniform `0.12325875140946163`.

The 20,000 single-entrant cohorts at 1% ascertainment should approximate 200 captures. The observed allocation has zero.

This occurs with ordinary negative calendar indices. The implementation masks away the entity class and transforms negative indices into large positive sequence coordinates internally.

**Recommended fix:** Preserve all semantic key components. Use a signed-index-safe deterministic mapping with class-specific scrambling or a full-key Philox fallback. Restrict exact multinomial-law claims to noise implementations that support the requisite independence.

---

### F09 — Low — Time-zero autonomous drains still violate rebase parity

**Locations:** `src/solvers/discrete.jl:2664–2679`; `src/solvers/discrete_branching.jl:898–913,1155–1172`.

```julia
dr = @sellke_network begin
    β/N, S + I --> 2I
    ~ Dirac(τ), I --> R
end

q = SellkeProblem(dr,u0,(0.,10.),
    [:β=>.5,:τ=>5.,:N=>34.];seed=1)

v = iv(0.,:τ,0.)
x = st(q,A(rebase_interval=3))
sch(x,v)

l = F(adv(x))
r = sol(q,A(rebase_interval=3,interventions=[v]))

@show l.n_events r.n_events
@show l.rebase_count r.rebase_count
```

**Observed:** Both executed four events. Dynamic scheduling returned `rebase_count=1` and pre-scheduled replay returned `0`.

**Expected:** Identical rebase counts.

Normal review boundaries and a post-intervention day-two drain passed, including exact `min_margin` and `final_pressure` comparisons.

**Recommended fix:** Route initialization, scheduled intervention and immediate dynamic drains through the same rebase-accounting helper.

---

### F10 — Low — S0 regression assertions still admit corrupted histories

**Locations:** `test/discrete_surveillance_parity.jl:222–247,345–354,371–376`.

The following combined mutation runs entirely in memory.

```julia
c = read("test/discrete_surveillance_parity.jl",String)

c = replace(c,
    "tr = sol.transmission_tree" =>
    """tr = sol.transmission_tree
       replace!(tr.infection_time,2.0 => 3.0)""",

    "p_rec = 0.4" => "p_rec = 0.0",

    "ev_r = sol.events.reaction_ids" =>
    """ev_r = sol.events.reaction_ids
       for t in (1.,2.)
           reverse!(view(ev_r,findall(==(t),ev_t)))
       end""")

Base.include_string(Main,c,"survivors")
```

**Observed:** All **3,406 S0 assertions passed**.

#### Isolated mutation results

| Mutation | Detected? |
|---|---|
| Replace ledger timestamps with zero | Yes |
| Replace all reaction IDs with recovery | Yes |
| Remove all donor IDs | Yes |
| Reverse within-step reaction ordering | **No** |
| Move generation-two infections to day three | **No** |
| Suppress requested transmission trees | **No** |
| Remove recovery from probability solver only | Yes |
| Set shared recovery fixture to zero | **No** |
| Change infection probability in one solver | Yes |

**Expected:** The fixture rejects missing requested trees, out-of-horizon generation records and corruption of its intended within-step order. The positive-recovery fixture should explicitly protect its nondegenerate recovery coverage.

**Recommended fix:** Require tree availability for the selected replicates, validate complete generation membership and counts, reject unexpected timestamps, assert ordered reaction sequences, and independently anchor the intended recovery probability.

---

## 4. Scoped file certification

Certification covers ordinary-scale correctness and regression adequacy. Test files receive `NEEDS FIXES` when they leave an independently reproduced contract violation unguarded.

| # | File | Certification | Findings |
|---:|---|---|---|
| 1 | `lab/reviews/code-review-adr011-s0-s3-codex-gpt63-astra.md` | CLEAN | Accurate historical archive |
| 2 | `lab/wiki/decisions/adr-011-discrete-surveillance-and-branching.md` | **NEEDS FIXES** | F01–F09 |
| 3 | `lab/wiki/log.md` | **NEEDS FIXES** | F01–F10 |
| 4 | `src/episodes.jl` | **NEEDS FIXES** | F03, F04, F06, F07 |
| 5 | `src/noise.jl` | **NEEDS FIXES** | F08 |
| 6 | `src/observations.jl` | **NEEDS FIXES** | F08 guarantee |
| 7 | `src/solvers/discrete.jl` | **NEEDS FIXES** | F05, F07, F09 |
| 8 | `src/solvers/discrete_branching.jl` | **NEEDS FIXES** | F01, F02, F04, F05, F07, F09 |
| 9 | `src/solvers/individual.jl` | **NEEDS FIXES** | F03 |
| 10 | `test/discrete_surveillance_parity.jl` | **NEEDS FIXES** | F10 |
| 11 | `test/test_discrete_branching.jl` | **NEEDS FIXES** | F01, F02, F05, F07, F09 |
| 12 | `test/test_episodes.jl` | **NEEDS FIXES** | F03, F04, F06, F07 |
| 13 | `test/test_first_reports.jl` | **NEEDS FIXES** | F08 |
| 14 | `lab/wiki/decisions/index.md` | CLEAN | Carry-forward |
| 15 | `lab/wiki/index.md` | CLEAN | Carry-forward |
| 16 | `src/Sellke.jl` | CLEAN | Carry-forward |
| 17 | `test/runtests.jl` | CLEAN | Carry-forward |

**Certification total — 5 CLEAN, 12 NEEDS FIXES.**

### Documentation reconciliation

The recorded **3,937/3,937** ADR-011 result in `lab/wiki/log.md:19` is independently confirmed. The additional core-suite and documentation-build results were outside this execution scope and remain unverified by Pass 2.

The closure claims in `lab/wiki/log.md:7–18` require qualification. In particular, ADR-011 lines 45–50, 84–85 and 94–99 describe guarantees that the present implementation does not universally satisfy.

## Final assessment

**Do not certify ADR-011 S0–S3 as complete at `c1d169e`.**

Prioritize F01–F05 before relying on checkpointed counterfactual experiments or individual-level surveillance analyses. F08 also requires correction before using deterministic observation tapes with negative calendar cohorts.

The remediation resolves nine Pass 1 findings completely and materially improves the remaining ten. The passing repository suite establishes meaningful progress, while the independent counterexamples prevent certification.

**No repository changes were made.**