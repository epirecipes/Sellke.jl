# ADR-011 verification audit — S0–S3

## 1. Executive summary

**Verdict — NEEDS FIXES**

| Audit item | Result |
|---|---|
| Branch | `feat/ddsa-surveillance-s0-s3` |
| Baseline | `7511c82` — `main`, verified |
| Audited HEAD | `6c9de9a`, verified |
| Scoped files inspected | 15/15 |
| Julia | 1.13.4 |
| New test assertions | **3,840/3,840 passed** |
| Critical | 0 |
| High | 9 |
| Medium | 6 |
| Low | 4 |
| Total findings | **19** |

The principal defects concern replay equivalence, episode provenance, observation horizons, checkpoint isolation, intervention composition, and observation sampling. Several produce materially incorrect epidemiological results at ordinary population sizes and parameter values.

The S0 transition mathematics passed independent verification. The S2 stochastic samplers generally matched their intended laws under standard Philox noise, subject to the exceptions below.

### Independently executed tests

| Test file | Passed | Failed | Errors |
|---|---:|---:|---:|
| `discrete_surveillance_parity.jl` | 3,388 | 0 | 0 |
| `test_episodes.jl` | 121 | 0 | 0 |
| `test_first_reports.jl` | 263 | 0 | 0 |
| `test_discrete_branching.jl` | 68 | 0 | 0 |
| **Total** | **3,840** | **0** | **0** |

I also ran the four files together through `test/runtests.jl`, independently confirming the same total.

### Audit integrity

- Inspected the actual `7511c82..6c9de9a` diff.
- Ran Julia using the requested executable and project.
- Created, modified, deleted, and staged **zero repository files**.
- Left all seven excluded files untouched.
- Did not run `docs/make.jl`.
- Verified the scoped working tree and index still match `6c9de9a` after execution.
- Excluded the requested extreme floating-point scenarios.

One bounds-checking probe encountered a sandbox restriction on Julia's compilation cache. The escalation request failed, and I completed the check by evaluating the unchanged relevant source in memory with compilation caching disabled.

---

## 2. Findings

### Shared Julia setup

The following definitions are shared by the minimal reproducers. All examples use ordinary scientific scales.

```julia
using Sellke, Catalyst, Distributions, SciMLBase, Statistics

sir = @sellke_network begin
    β/N, S + I --> 2I
    γ, I --> R
end

u0 = [:S=>30, :I=>4, :R=>0]
pars = [:β=>0.5, :γ=>0.2, :N=>34.0]

P(; b=0.5, g=0.2, t=(0.0,10.0), kw...) =
    SellkeProblem(sir, u0, t,
        [:β=>b, :γ=>g, :N=>34.0]; seed=1, kw...)

A(; kw...) = SellkeDiscrete(dt=1.0; kw...)
opt = (save_events=true, save_transmission_tree=true)

st(q=P(), a=A(); kw...) = start_discrete(q, a; opt..., kw...)
F(x) = finalize_solution(x)
iv(t,k,v) = ScheduledIntervention(t, [k=>v];
                                carry_autonomous=true)
```

### High severity

#### E01 — Unsafe indexing of non-one-based observation vectors

**Location:** `src/observations.jl:1315–1323,1520–1526`

```julia
h = Base.Slice(0:1)
@show collect(eachindex(h))  # [0, 1]

mark_first_report(SellkeNoise(1,1), 0, 1.0, h;
                  entity_id=1)

mark_first_report_hazard(SellkeNoise(1,1), 0, h;
                         entity_id=1)
```

Run this reproducer with `--check-bounds=yes`.

**Observed:** Both validation loops attempt to write index `0` of a newly allocated two-element `Vector{Float64}`. Both independently produced `BoundsError` with bounds checking enabled.

The production loops use `@inbounds`, creating a potential out-of-bounds write.

**Expected:** Valid `AbstractVector` inputs are copied safely, or unsupported axes are explicitly rejected.

**Fix:** Populate destination vectors using `enumerate`, or call `Base.require_one_based_indexing` before entering either loop.

---

#### E02 — Uninterrupted branching diverges from `solve` for multiple infection destinations

**Location:** `src/solvers/discrete_branching.jl:1075–1079`; `src/solvers/discrete.jl:1606–1662,1824–1880,2658–2661`

```julia
rn = @sellke_network begin
    @species S(t) I(t) E(t) R(t)
    β/N, S + I --> E + I
    β/N, S + I --> 2I
    0.5, E --> I
    γ, I --> R
end

q = SellkeProblem(rn, [:S=>30,:I=>4,:E=>0,:R=>0],
                  (0.0,10.0), pars; seed=1)

x = st(q)
advance_to!(x, 10)
l = F(x)
r = solve(q, A(); opt...)

@show l.u[2] r.u[2] l.u[end] r.u[end]
```

| Time | Branch | Full replay |
|---|---|---|
| 1 | `[29,3,1,1]` | `[29,4,0,1]` |
| 10 | `[1,14,1,18]` | `[3,12,6,13]` |

Event counts, event ledgers, transmission trees, severity and final pressure also diverged.

**Cause:** Branching always passes `nothing` for `l1_arg`. Full replay can select the Level-1 destination sampler, which uses a different destination ordering and draw mapping.

**Fix:** Unify destination selection and semantic noise keys between the two execution paths. Add a multi-destination Level-1 regression covering both recording modes.

---

#### E03 — Prefix solutions certify unobserved future time

**Location:** `src/solvers/discrete_branching.jl:1141–1154,1186–1189`; `src/episodes.jl:177–198,213–215,328–330`

```julia
x = st()
advance_to!(x, 2)
l = F(x)

@show l.t episode_capabilities(l)
@show filter(e -> e.censored, each_episode(l))[1]

y = st(P(t=(0.0,Inf)); saveat=[0.,2.,5.,15.])
advance_to!(y, 2)
@show F(y).t F(y).u
```

**Observed:**

- The finite prefix ends at day 2, yet reports `horizon_time=10`, `has_exact_horizon=true`, `is_complete_save=true`.
- Ongoing episodes are censored at day 10.
- The infinite-horizon prefix contains `[0,2,5,15]`, with the day-2 state copied into days 5 and 15.

Additionally, this independent probe exposes an incorrect exact-horizon claim without a tree.

```julia
l = solve(P(t=(0.,Inf)), A();
          saveat=[0.,1.], save_events=true)

@show episode_capabilities(l) l.events.times[end]
```

Observed exact horizon `1.0`, despite the final recorded event occurring at `47.0`.

**Expected:** A prefix exposes observations only through the actual simulation time. An unavailable exact stopping time must be reported honestly.

**Fix:** Persist an explicit attained simulation horizon and completion indicator. Use them for censoring, save-grid flushing and capability reporting. Do not extend a finite horizon using later recovery timestamps.

---

#### E04 — Checkpoints and forks share mutable containers

**Location:** `src/solvers/discrete_branching.jl:260–266,278–299,320–321`

```julia
x = st(P(), A(interventions=[iv(5.,:β,.3)]);
       saveat=[0.,3.,10.])

cp = checkpoint(x)
l = fork_state(cp)
r = fork_state(cp)

l.save_grid[2] = 4.
l.ivs[1].updates[1] = :β=>.1

@show r.save_grid cp._state.save_grid x.ivs[1].updates
```

**Observed:**

```text
r.save_grid         = [0.0, 4.0, 10.0]
cp._state.save_grid = [0.0, 4.0, 10.0]
x.ivs[1].updates    = [:β => 0.1]
```

Additional shared mutable objects include `auto_exits_vec`, `sus_dists`, `inf_dists`, probability-mode `prob_info`, open-population `entry_key`, and inner epoch-specification vectors.

**Expected:** Mutating a child cannot change its checkpoint, parent or siblings.

**Fix:** Deep-copy mutable simulation-owned vectors and nested intervention payloads. Make genuinely shared compiled metadata immutable, or protect it behind a read-only representation.

---

#### E05 — Dynamic `InterventionAtom` scheduling violates intervention algebra

**Location:** `src/solvers/discrete_branching.jl:863–875,916–940,986–1024`

```julia
x = st()
schedule_effect!(x, scale_param(:β,.5; during=(2.,6.)), 2)
schedule_effect!(x, scale_param(:β,.5; during=(4.,8.)), 4)

@show [(v.time, v.updates) for v in x.ivs]
```

| Epoch | Observed β | Expected β |
|---|---:|---:|
| 2 | 0.25 | 0.25 |
| 4 | 0.125 | 0.125 |
| 6 | **0.50** | **0.25** |
| 8 | **0.25** | **0.50** |

The existing `InterventionProgram` compiler produced the expected values.

A separate carry-policy probe produced materially different trajectories.

```julia
atom = scale_param(:γ, 3.; during=(1.,6.),
                   carry_autonomous=false)

x = st()
schedule_effect!(x, atom, 1)
advance_to!(x, 10)

q = remake(P(); interventions=InterventionProgram([atom]))
@show F(x).u[end] solve(q,A()).u[end]
```

Observed `[29,0,5]` versus `[19,4,11]`. The dynamic API discarded the atom's `carry_autonomous=false`.

I also reproduced acceptance of an expired `(1,3)` atom scheduled at time 6, incorrect composition of repeated same-parameter effects in a vector, and stale future scale values after inserting an earlier update.

**Fix:** Retain declarative effects, recompute affected future epochs using the existing intervention algebra, respect atom carry metadata, and validate support against the explicit scheduling timestamp.

---

#### E06 — Extinction consumes an unexecuted grid step

**Location:** `src/solvers/discrete.jl:1463–1466,1508–1529`; `src/solvers/discrete_branching.jl:1073–1093`

```julia
q = P(b=0., g=0., t=(0.,Inf))
x = st(q; mutable_params=[:β])

advance_to!(x, 1)
@show x.st.t x.st.step_idx

schedule_effect!(x, :β=>2., 1)
advance_to!(x, 2)

r = solve(q, A(interventions=[iv(1.,:β,2.)]); opt...)
@show x.ts x.u r.u[3]
```

**Observed:**

```text
After extinction check: t=0.0, step_idx=1
Branch times: [0.0, 2.0]
Branch day 2: [30,4,0]
Replay day 2: [24,10,0]
```

Repeated `advance_to!(x,Inf)` on an extinct ordinary SIR also increased `step_idx` despite unchanged time.

**Expected:** An unexecuted transition consumes neither time nor step index.

**Fix:** Commit the step counter only after extinction checks succeed. Define explicit paused/extinct state semantics for subsequent dynamic scheduling.

---

#### E07 — Stable identity and reinfection capabilities ignore effective model changes

**Location:** `src/episodes.jl:102–144,153–174,309–314`

```julia
rn = @sellke_network begin
    β/N, S + I --> 2I
    γ, I --> R
    η, 0 --> I
    ω, R --> S
end

q = SellkeProblem(rn,u0,(0.,10.),
    [pars; :η=>0.; :ω=>0.];
    equivalence=:labelled, seed=1)

for k in (:η,:ω)
    l = solve(q,A(interventions=[iv(1.,k,1.)]);opt...)
    @show k episode_capabilities(l)
    @show unique(l.transmission_tree.entity_ids .>> 48)
end
```

**Observed:**

- Activating `η` produced five imported cases, while stable identity remained `true`.
- Activating `ω` produced re-entry entity classes, while `has_reinfection=false` and stable identity remained `true`.

The helpers inspect the original pruned reaction set.

Structured reinfection has a second identity problem.

```julia
rn = @sellke_network begin
    β/N, S + I --> 2I
    γ, I --> R
    0.5, R --> S
end

q = SellkeProblem(rn,u0,(0.,10.),
    [:β=>34.,:γ=>.2,:N=>34.]; seed=1)

l = solve(q,A(contact=complete_network(34));opt...)
ids = l.transmission_tree.entity_ids

@show episode_capabilities(l)
@show length(unique(ids))
@show length(unique(ids .& 0x0000ffffffffffff))
```

Observed **45 distinct entity IDs for 34 nodes**, with stable identity certified. `SellkeNetwork` similarly yielded 50 visit IDs for 34 nodes.

**Fix:** Inspect effective reaction epochs and actual identity encoding. Separate structured person/node identity from visit identity. Determine well-mixed eligibility from actual pool mode and provenance, including genuine `:per_agent` execution.

---

#### E08 — Pruned transmission silently erases founder episodes

**Location:** `src/episodes.jl:208–212,240–243,305–318`; `src/solvers/discrete_branching.jl:663–686,741–752`

```julia
for a in (A(), SellkeIndividual())
    l = solve(P(b=0.), a; opt...)
    @show l.u[1] l.u[end]
    @show episode_capabilities(l) length(each_episode(l))
end
```

**Observed:** Both solvers reported an available episode source with zero episodes, despite four initial infectives. The discrete trajectory progressed from `[30,4,0]` to `[30,0,4]`.

Keeping `β` structurally active using `mutable_params=[:β]` restored all four founder records.

**Expected:** Zero transmission preserves the four existing infectious episodes and their recovery history, or explicitly diagnoses insufficient tree coverage.

**Fix:** Determine the infectious subsystem independently of parameter-induced pruning. Validate tree coverage before certifying episode availability.

---

#### E09 — Branch initialization ignores problem-level solve defaults

**Location:** `src/solvers/discrete_branching.jl:483–490,783–784,787–792`

```julia
q = P(saveat=[0.,2.,4.], save_events=true,
      save_transmission_tree=true, maxevents=1)

l = F(advance_to!(start_discrete(q,A()),10))
r = solve(q,A())

@show l r l.t r.t
```

| Result | Branch | Replay |
|---|---|---|
| Retcode | `Success` | `MaxIters` |
| Events | 28 | 1 |
| Saved points | 11 | 2 |
| Final saved time | 10 | 1 |

Even explicitly matching `saveat` produces different observation-mode metadata, `:saveat` versus `:sampled`.

**Fix:** Share keyword-default resolution with `solve`, including problem-level recording options and `maxevents`. Use the same observation-mode vocabulary.

---

### Medium severity

#### E10 — A time-zero transfer pulse is misclassified as founder infection

**Location:** `src/episodes.jl:246–272,315,332–333`

```julia
q = remake(P(); u0=[:S=>30,:I=>4,:R=>4])

pulse = ScheduledIntervention(0., [:β=>.4];
    state_pulses=[StatePulse(:transfer,:R,:I,2,false)])

l = solve(q,A(interventions=[pulse]);opt...)
@show count(e -> e.origin == :founder, each_episode(l))
```

**Observed:** Six founders.

**Expected:** Four founders and two pulse-derived cases, or `:unknown` where provenance cannot be recovered.

The transfer reuses autonomous occupant keys. The unconditional class-zero founder rule overrides pulse ambiguity.

**Fix:** Record creation provenance in the transmission tree, or conservatively classify ambiguous time-zero transfers.

---

#### E11 — Reinfection detection mistakes a one-way precursor for a cycle

**Location:** `src/episodes.jl:111–132`

```julia
rn = @sellke_network begin
    β/N, S + I --> 2I
    γ, I --> R
    0.4, J --> S
end

q = SellkeProblem(rn,[u0; :J=>5],(0.,10.),pars; seed=1)
@show episode_capabilities(solve(q,A();opt...))
```

**Observed:** `has_reinfection=true`.

**Expected:** `false`. No path returns from infection through recovery to susceptibility. `J → S` is one-way recruitment.

**Fix:** Use directed reachability from the infectious subsystem, or strongly connected components, to distinguish genuine return cycles from recruitment.

---

#### E12 — Deterministic cohort draws violate the claimed multinomial law

**Location:** `src/observations.jl:1583–1589,1630–1647`; `src/noise.jl:946–963`

```julia
n = DeterministicSellkeNoise()

z = [allocate_first_reports(n,k,1,.75,[1/3,2/3])
     for k in 1:20_000]

@show sum(a -> a.lag_counts[1],z)
@show sum(a -> a.lag_counts[2],z)
@show sum(a -> a.never_count,z)
```

| Category | Observed | Target |
|---|---:|---:|
| Lag 0 | 4,908 | 5,000 |
| Lag 1 | 8,352 | 10,000 |
| Never | 6,740 | 5,000 |

For ten entrants and cell probabilities `[0.16,0.40,0.24,0.20]`, the independently measured first-two-cell covariance was `−1.107` against the target `−0.640`. Standard Philox yielded `−0.650`.

**Cause:** Successive conditional-binomial uniforms share the same deterministic Weyl coordinate and shift, creating strong inter-cell dependence.

**Fix:** Assign independently scrambled deterministic coordinates to conditional cells. Alternatively, explicitly restrict the exact multinomial guarantee to suitable stochastic tapes and reject unsupported tapes.

---

#### E13 — Accepted PMF rounding residual becomes impossible never-capture mass

**Location:** `src/observations.jl:1324–1327,1433–1474,1628–1651`

```julia
h = [.3, .6999999995]

a = allocate_first_reports(
    SellkeNoise(1,529723), 1, 10_000, 1., h)

@show a.never_count sum(a.lag_counts)
```

**Observed:** `never_count=1`, with 9,999 captured entrants.

**Expected:** Exactly zero never-captured entrants when `α=1`.

The PMF passes the documented `1e-9` normalization tolerance. The unallocated residual subsequently becomes never-capture probability.

The same residual can cause `:hazard` to return `:never` where inverse-CDF methods guarantee capture.

**Fix:** Normalize accepted conditional masses, including the tail. Allocate the final positive cell deterministically when no remaining never-capture probability exists. Apply the equivalent terminal hazard guard.

---

#### E14 — Dynamic review scheduling changes hazard rebasing

**Location:** `src/solvers/discrete.jl:2200–2221`; `src/solvers/discrete_branching.jl:1026–1043,1093–1124`

```julia
q = P(t=(0.,4.))
x = st(q,A(rebase_interval=5))

advance_to!(x,4)
schedule_effect!(x,:β=>.25,4)

r = solve(q,A(rebase_interval=5,
    interventions=[iv(4.,:β,.25)]);opt...)

@show F(x).rebase_count r.rebase_count
```

**Observed:** Branch `2`, replay `0`, with ten executed events.

Longer ordinary runs also produced unequal `min_margin` and `final_pressure` values.

**Cause:** A pre-existing intervention pauses the inner loop before rebasing. An intervention added after reaching that boundary encounters already-rebased state.

**Fix:** Perform rebasing at the same deterministic phase of every completed step, independently of whether a review or intervention occurs.

---

#### E15 — `finalize_solution` mutates live per-agent heaps

**Location:** `src/solvers/discrete_branching.jl:1159–1164`; supporting helper `src/solvers/individual.jl:1063–1083`

```julia
rn = @sellke_network begin
    β/N, S + I --> 2I
    γ, I --> R
    0.15, S --> R
end

q = SellkeProblem(rn,u0,(0.,10.),pars; seed=1)
x = st(q)
advance_to!(x,4)

@show length.(x.pools[1].group_heaps)
F(x)
@show length.(x.pools[1].group_heaps)
```

**Observed:** Heap lengths changed from `[22,19]` to `[22,18]`.

The supposedly read-only operation invokes `_peek_group_threshold`, which removes inactive heap entries.

**Expected:** Snapshot extraction leaves every live simulation container unchanged.

**Fix:** Implement a non-mutating threshold query or evaluate the query on a private heap copy.

---

### Low severity

#### E16 — Pruned autonomous reactions bypass the declared scheduling guard

**Location:** `src/solvers/discrete_branching.jl:1006–1016`

```julia
q = P(g=0.)
x = st(q)

@show q.report.active_reactions
schedule_effect!(x,:γ=>.7,2)
@show x.ivs
```

**Observed:** Only reaction 1 was initially active. The previously pruned recovery reaction was activated without `mutable_params`.

**Expected:** The documented pruning guard applies consistently, or the contract explicitly permits safe autonomous reactivation.

The tested reactivation itself matched replay.

**Fix:** Include autonomous reaction compatibility in validation, or document and test the supported exception.

---

#### E17 — Valid observation stream IDs fail on deterministic and QMC tapes

**Location:** `src/observations.jl:1295–1303,1622–1623`; `src/noise.jl:865–869,1116–1122`

```julia
for n in (DeterministicSellkeNoise(), QMCSellkeNoise(7))
    try
        allocate_first_reports(n,-1,12,.75,[.2,.3];
            tail_prob=.5, stream_id=2^31)
    catch err
        @show err
    end
end
```

**Observed:** Both throw `InexactError` converting packed sub-ID `0x8000000000000001` to `Int64`.

**Expected:** Every accepted `UInt32` stream ID works consistently across supported noise tapes.

**Fix:** Preserve unsigned packed keys through observation-lane dispatch. Avoid conversion to signed `Int` before selecting the observation fallback.

---

#### E18 — S0 assertions permit corrupted ledgers and untested recovery semantics

**Location:** `test/discrete_surveillance_parity.jl:216–220,261–265,295–308,311–333`

The following mutation test runs entirely in memory.

```julia
code = read("test/discrete_surveillance_parity.jl", String)

code = replace(code,
    "u1 = sol(1.0)" =>
    """if sol.events !== nothing
           fill!(sol.events.reaction_ids, 2)
           fill!(sol.events.times, 0.0)
       end
       u1 = sol(1.0)""",
    "p_rec = 0.4" => "p_rec = 0.0")

Base.include_string(Main, code, "memory_s0")
```

**Observed:** All **3,388 assertions still passed**.

The Dirac checks validate aggregate states and ledger length, but never inspect ledger timestamps or reaction ordering. The probability/rate equivalence fixture checks only mean susceptibility, which is insensitive to recovery in the first step.

**Fix:** Assert ordered reaction IDs, exact timestamps, per-step reaction multiplicities, donor-generation consistency, and the joint infection/recovery distribution. Check successful retcodes in the non-unit-step empirical fixture.

---

#### E19 — Frozen ADR omits implemented origin and reporting statuses

**Location:** `lab/wiki/decisions/adr-011-discrete-surveillance-and-branching.md:54,75–81`

```julia
m = mark_first_report(SellkeNoise(1,1),0,1.,[0.];
                      tail_prob=1.,entity_id=1)
@show m.status
```

**Observed:** `:tail`. The implementation also produces `:pulse` origins, as independently verified using additive state pulses.

**Expected:** The frozen ADR enumerates all public statuses and origins.

**Fix:** Add `:tail` and `:pulse`, specify tail visibility and cutoff semantics, and clarify stable person identity versus visit identity.

---

## 3. Independent mathematical verification

The following checks passed within the stated scientific scope.

| Area | Independent result |
|---|---|
| S0 transition probabilities | Individual-outcome enumeration agreed with the oracle. Maximum absolute error `6.66e-16`. |
| S0 analytical derivatives | Independent complex-step differentiation, including zero-rate boundaries, agreed within `8.88e-16`. |
| S0 deterministic dwell | `Dirac(1.0)` recovery timing and donor-generation checks passed. |
| S0 probability semantics | 20,000 paired simulations produced zero one-step state mismatches after rate conversion. |
| S1 ordinary trajectories | Closed SIR, SEIR, SIRS and SEIRS extraction exercised. Ordinary SIR reaggregation and horizon-equal exits passed. |
| S1 unsupported sources | EventLedger-only, RTC and Hybrid episode extraction refused correctly. Households tree requests were explicitly rejected. |
| S1 structured contacts | NetworkContact, SpatialKernel and MultiLayer exercised. Structured spontaneous-entry models correctly rejected by existing solver restrictions. |
| S2 isolation | All six lanes were distinct. `mix_noise(...; lanes=:obs)` preserved epidemic draws across lanes 1–23. |
| S2 defective marks | 100,000 draws per method with zero-mass support, negative entry times, positive tail and cutoff agreed with target probabilities. |
| S2 direct hazards | Empirical survival `0.47808` against exact `0.48` for `[0.2,0,0.4]`. Empty hazards and absorbing hazards passed. |
| S2 aggregation | Negative calendar ranges, row permutations, visibility filtering and tail separation passed. |
| S2 compatibility | `DelayedReporting` rejection of binomial reporting and prevalence surveys preserved. |
| S3 ordinary replay | Nonzero start, half-step grid, partial final steps, both hazard modes, both ordering modes, both rounding modes and pre-existing schedules exercised. |
| S3 extended models | Heterogeneity, infectivity kernels, generalized thresholds, labelled populations, open demography, reinfection and competing exit groups exercised. |
| S3 intervention handling | Ordinary zero-rate reactivation, carry on/off, instantaneous Dirac exits, unchanged effects and future same-parameter no-op scheduling exercised. |
| S3 state isolation | Core event heaps, re-entry heaps, tree buffers and Fenwick storage independently copied. Remaining shared containers are identified in E04. |
| S3 explicit rejections | Structured branching, state pulses, unknown parameters, stale timestamps, backward advances and beyond-horizon targets rejected correctly. |

The independent S0 derivative calculation used the transition law

\[
P_{(s,i,r),(s-c,i+c-d,r+d)}
=
\binom{s}{c}p_I^c(1-p_I)^{s-c}
\binom{i}{d}p_R^d(1-p_R)^{i-d},
\]

with \(p_I=1-e^{-\beta i\Delta t/N}\) and \(p_R=1-e^{-\gamma\Delta t}\). The hand-coded derivative identity is mathematically correct, including the zero-rate boundaries.

For S2, the independent stochastic covariance check used

\[
\operatorname{Cov}(Z_d,Z_e\mid C_k)
=-C_k p_d p_e,\qquad d\ne e.
\]

The standard Philox results supported this law. E12 and E13 delimit the failed guarantees.

---

## 4. Scoped file certification

Certification applies to the inspected diff and ordinary-scale verification performed here. Test files are marked `NEEDS FIXES` where their assertions fail to guard a reproduced contract violation.

| # | File | Certification | Findings |
|---:|---|---|---|
| 1 | `lab/wiki/decisions/adr-011-discrete-surveillance-and-branching.md` | **NEEDS FIXES** | E19 |
| 2 | `lab/wiki/decisions/index.md` | CLEAN | — |
| 3 | `lab/wiki/index.md` | CLEAN | — |
| 4 | `lab/wiki/log.md` | CLEAN | — |
| 5 | `src/Sellke.jl` | CLEAN | — |
| 6 | `src/episodes.jl` | **NEEDS FIXES** | E03, E07, E08, E10, E11 |
| 7 | `src/noise.jl` | **NEEDS FIXES** | E12, E17 |
| 8 | `src/observations.jl` | **NEEDS FIXES** | E01, E12, E13, E17 |
| 9 | `src/solvers/discrete.jl` | **NEEDS FIXES** | E02, E06, E14 |
| 10 | `src/solvers/discrete_branching.jl` | **NEEDS FIXES** | E02–E06, E08, E09, E14–E16 |
| 11 | `test/runtests.jl` | CLEAN | — |
| 12 | `test/discrete_surveillance_parity.jl` | **NEEDS FIXES** | E18 |
| 13 | `test/test_episodes.jl` | **NEEDS FIXES** | E03, E07, E08, E10, E11 |
| 14 | `test/test_first_reports.jl` | **NEEDS FIXES** | E01, E12, E13, E17 |
| 15 | `test/test_discrete_branching.jl` | **NEEDS FIXES** | E02–E06, E09, E14–E16 |

**Certification total — 5 CLEAN, 10 NEEDS FIXES.**

## 5. Final assessment

**Do not certify ADR-011 S0–S3 as complete at `6c9de9a`.**

Prioritize E01–E09 before relying on these APIs for adaptive-surveillance experiments. In particular, E02, E03, E04 and E05 directly undermine counterfactual replay, observation validity and branch independence.

The existing **3,840 passing assertions** establish a useful baseline. The independently reproduced failures demonstrate that the advertised guarantees require further implementation work and regression coverage.

**No repository changes were made.**