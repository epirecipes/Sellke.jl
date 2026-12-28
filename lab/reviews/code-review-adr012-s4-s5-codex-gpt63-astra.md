# ADR-012 audit — Work Packages S4 and S5

## 1. Executive summary

**Verdict — Changes required before accepting ADR-012 as mathematically and algorithmically verified.**

The core finite-state SIR oracle, chronological kernel composition, incidence augmentation, Bellman reward recursions and analytical reward sensitivities are mathematically sound. The principal defects are in the Catalyst moment extractor, structured intervention handling, autonomous clock reactivation, and household donor attribution.

Several defects produce **silently incorrect scientific results at ordinary parameter values**, despite both new test suites passing.

### Severity counts

| Severity | Count |
|---|---:|
| Critical | 0 |
| High | 10 |
| Medium | 11 |
| Low | 5 |
| **Total** | **26** |

High severity denotes incorrect epidemic laws, materially incorrect moments, missing transmission histories, or failures of explicitly supported configurations. Medium severity includes incorrect boundary behavior, misleading capability reporting, resource exhaustion and substantive verification gaps.

### Per-file assessment

| File | Verdict | Findings |
|---|---|---|
| `lab/wiki/decisions/adr-012-discrete-oracles-and-structured-control.md` | FINDINGS | G05–G10, G19, G21, G26 |
| `src/discrete_oracle_control.jl` | FINDINGS | G01–G03, G11–G13, G20–G21, G23–G24, G26 |
| `src/discrete_structured_control.jl` | FINDINGS | G04–G05, G18, G22 |
| `src/solvers/discrete.jl` | FINDINGS | G04–G10, G14–G18 |
| `src/episodes.jl` | FINDINGS | G14–G16 |
| `src/problem.jl` | **CLEAN** | S5 forwarding verified |
| `src/Sellke.jl` | **CLEAN** | Include order and exports verified |
| `test/test_discrete_s4.jl` | FINDINGS | G19, G24 |
| `test/test_discrete_structured_s5.jl` | FINDINGS | G19 |
| `vignettes/31_discrete_oracles_rewards_and_moments.qmd` | FINDINGS | G21, G24 |
| `vignettes/32_structured_discrete_control_and_households.qmd` | FINDINGS | G22, G25 |

### Execution evidence

I ran the repository's Julia environment with existing compiled modules and package images, with history recording disabled.

| Check | Result |
|---|---|
| `test/test_discrete_s4.jl` | **175/175 passed** |
| `test/test_discrete_structured_s5.jl` | **106/106 passed** |
| Additional augmented-kernel boundary and reset checks | Passed |
| Additional weighted, mixed-`dt` composition checks | Passed |
| Independent augmented score covariance calculation | Passed |
| 400 paired Households/MultiLayer simulations | Identical trajectories |
| 100 paired SIRS tree-on/tree-off simulations | Identical trajectories and event ledgers |
| 100 paired multi-infectious-stage simulations | Identical trajectories and event ledgers |
| Ordinary-scale counterexamples below | Multiple failures reproduced |

The audit was read-only. I made no repository edits. I excluded extreme floating-point limits, subnormal arithmetic, extreme exponents and overflow scenarios.

---

## 2. High-severity findings

### G01 — `discrete_model_moments` implements the wrong probability-mode transition law

**Severity — High**

**Locations:** `src/discrete_oracle_control.jl:227–268`, `src/solvers/discrete.jl:135–217, 265–343, 568–717`.

The moment extractor interprets each evaluated per-capita propensity directly as a mutually exclusive transition probability.

The simulator implements two different probability constructions that the extractor fails to reproduce.

**Reed–Frost infection.** For a pairwise infection probability \(p\) and \(I\) infectious donors, the simulator uses

\[
q_I=1-(1-p)^I.
\]

The extractor uses \(q_I=pI\).

For \(S=9998,\ I=2,\ p=0.2\), the correct infection probability is \(0.36\). The extractor returns \(0.4\).

I reproduced the following one-step results.

| Quantity | Result |
|---|---:|
| Exact expected remaining susceptibles | 6398.72 |
| Simulator realization | 6405 |
| Moment extractor prediction | 5998.8 |

Larger ordinary donor counts can produce a `DomainError` from the extractor for valid Reed–Frost models.

**Competing autonomous exits.** For exit probabilities \(p_j\), the simulator uses independent log-survival clocks, giving

\[
\lambda_j=-\log(1-p_j),\qquad
q_j=\frac{\lambda_j}{\sum_\ell\lambda_\ell}
  \left[1-\prod_\ell(1-p_\ell)\right].
\]

For two exits with \(p_1=p_2=0.5\), the correct probabilities are \(0.375,0.375\), with probability \(0.25\) of remaining.

Starting from 5,000 infectious individuals, the simulator retained 1,291. The extractor predicted **zero** remaining.

This contaminates reaction means, innovation covariances, Jacobians, state covariances and score variances.

**Fix:** Reuse the simulator's probability-mode decomposition, including linear donor recognition, log-survival aggregation, competing exits and probability-one cases. Alternatively, reject probability mode until exact parity is implemented.

---

### G02 — Markovian surrogate propensities are mistaken for actual passage-time laws

**Severity — High**

**Locations:** `src/discrete_oracle_control.jl:155–182, 214–224`, `src/distributions.jl:5038–5049, 5110–5209`.

Two distinct failures arise from using Catalyst propensities after inspecting Sellke passage metadata.

#### Exponential branches with unequal means

Consider

```julia
@branch I begin
    0.5, ~ Exponential(1.0), I --> R
    0.5, ~ Exponential(5.0), I --> D
end
```

Both component distributions are exponential. Their mixture is generally non-memoryless.

The true survival function is

\[
S(t)=0.5e^{-t}+0.5e^{-t/5}.
\]

At \(dt=1\), the correct exit probability is approximately \(0.406695\). The extracted Catalyst surrogate uses total rate \(1/3\), giving \(0.283469\).

The extractor accepted this model and returned the surrogate moments.

#### Explicit passage overrides

For a nominal recovery parameter \(\gamma=0.8\), attach

```julia
with_sellke(rn;
    exits = Dict((:I => :R) => Exponential(4.0)))
```

The compiled recovery rate is \(0.25\). The extractor continued to evaluate the original \(0.8I\) propensity.

I reproduced an extracted recovery probability of \(0.550671\), versus the correct \(0.221199\).

**Fix:** Derive autonomous rates from `CompiledAutonomousExit`. Reject branching mixtures unless an exact memoryless reduction has been proved. Apply the simulator's explicit-passage restrictions in probability mode.

---

### G03 — Unsupported dynamics can silently enter the moment extractor

**Severity — High**

**Locations:** `src/discrete_oracle_control.jl:134–153, 188–224`, `src/classify.jl:401–452`, `src/problem.jl:611–619, 783–785`.

The existing guards omit several unsupported model classes.

**Higher-order reaction classification.** The extractor checks negative net stoichiometry, but does not reject `report.level === :rtc` or `:general_rtc`.

For

```julia
@ sellke_network begin
    α, A --> 2B
end
```

with the macro written normally as `@sellke_network`, \(A_0=10,\alpha=0.1\), the report classifies the reaction as `:rtc`.

The extractor accepted it and returned

\[
x_A(1)=0.367879.
\]

It treated the full propensity \(0.1A=1\) as the per-capita hazard. The correct independent first-order survival proportion would be \(e^{-0.1}=0.904837\).

**Waning immunity.** A model containing

```julia
@susceptibility R(a) = 1 - exp(-ω * a)
```

was accepted and evaluated as an ordinary SIR model. `SellkeDiscrete` itself explicitly rejects this unsupported kernel.

**Structured contacts.** ADR-012 promises rejection of structured models. The extractor accepts only `prob`, while contact structure resides on the algorithm. A `contact` keyword stored in `prob.kwargs` is silently ignored by the extractor.

**Fix:** Require a supported compilation level, validate `reaction_kinds`, reject susceptibility kernels, and explicitly establish the well-mixed contract. Reject unsupported structural metadata before compiling hazards.

---

### G04 — Autonomous reactivation reuses conditioned random draws and mishandles `carry_autonomous=false`

**Severity — High**

**Locations:** `src/discrete_structured_control.jl:143–185`, `src/solvers/discrete.jl:3544–3555, 5073–5084`. Compare `src/solvers/hybrid.jl:4790–4959`.

This is the most consequential structured scheduling defect.

When an active recovery clock is disabled, the occupant is moved to `absorbing_nodes`. On reactivation, the helper samples using the original `eid` and **the original hop number**.

The keyed noise tape consequently reproduces the dwell draw that was already conditioned on surviving the first active period.

For a recovery rate \(\gamma=0.5\) and one completed active step, surviving occupants have already satisfied \(E>0.5\). Reusing \(E\) guarantees that none can recover in the first step after restoration to the same rate.

I reproduced this with 1,000 initially infectious individuals, \(dt=1\), switching recovery off at day 1 and restoring it at day 2.

| Mode | Initial I | Day 1 | Day 2 | Day 3 | Day 4 |
|---|---:|---:|---:|---:|---:|
| `:exp_survival` | 1000 | 595 | 595 | **595** | 362 |
| `:probability` | 1000 | 475 | 475 | **475** | 254 |

In rate mode, conditional expected day-3 occupancy was approximately 361. In probability mode it was 237.5.

There is a second defect. The unconditional `carry_autonomous || continue` prevents occupants initially in a genuinely inactive compartment from becoming active when the intervention uses the default `carry_autonomous=false`.

For two initially infectious people, \(\gamma=0\), followed by \(\gamma=1\) at day 1 in probability mode, the structured solver retained both indefinitely. The well-mixed solver recovered both at day 2.

A later unrelated carry-enabled parameter update can then unexpectedly activate these occupants.

The helper also clears the whole waiting list even when a newly sampled dwell remains inactive.

**Fix:** Share the complete `_reactivate_or_carry_absorbing_occ!` logic through a structured adapter. Advance the hop key for fresh activation, distinguish genuinely inactive origins from chronic draws, and retain occupants whose new clock remains inactive.

---

### G05 — Adding an intervention changes baseline normalized infectiousness

**Severity — High**

**Locations:** `src/discrete_structured_control.jl:53–84`, `src/solvers/discrete.jl:2874–2886, 2923–2930, 4496–4507, 4541–4549`. Compare `src/solvers/network.jl:269–293`.

The existing normalized contact implementation normalizes by the largest **summed coefficient per donor compartment**.

The S5 helper instead takes the largest individual reaction coefficient.

For donor compartment \(c\), the correct fixed baseline normalization is

\[
\kappa_{\mathrm{base}}
=\max_c\sum_{r\in\mathcal R_c}\kappa_r^{(0)}.
\]

The S5 implementation uses

\[
\max_{c,r}\kappa_r^{(0)}.
\]

Consider two infection reactions from the same donor compartment.

```julia
β, S + I --> 2I
α, S + I --> I + E
```

Set \(\alpha=\beta=0.5\). The baseline relative infectiousness changes from 1 to 2 whenever `has_param_ivs` becomes true.

I reproduced this using 1,000 susceptibles, one infectious founder, one density-dependent household, \(\beta_{\rm local}=0.5\), and a one-day horizon.

| Configuration | Remaining S at day 1 |
|---|---:|
| No intervention | 616 |
| Unchanged recovery parameter scheduled at day 2 | **355** |

The intervention occurred **after the simulation horizon**.

Both `Households` and `MultiLayer` are affected. The problem is compounded by constructing `iv_touched_params` from the entire schedule.

**Fix:** Compute the normalization denominator from summed baseline compartment coefficients. Use the same normalization path regardless of whether interventions exist. Exclude unattained future interventions from numerical initialization.

---

### G06 — Scheduled transmission shutdown and activation through zero can throw

**Severity — High**

**Locations:** `src/solvers/discrete.jl:2874–2898, 2919–2960, 3535–3540, 4496–4539, 5064–5069`; dependency `src/solvers/network.jl:111–130`.

The intervention compiler preserves reactions involving touched parameters, even if their current coefficient is zero.

The network coefficient extractor then substitutes numerical parameter values before identifying the donor species. A zero coefficient eliminates the symbolic dependency.

For

```julia
β, S + I --> 2I
γ, I --> R
```

these ordinary schedules failed during testing.

- Initial \(\beta=0\), followed by \(\beta=1\) at day 1.
- Initial \(\beta=1\), followed by \(\beta=0\) at day 0 and restoration at day 1.
- Initial \(\beta=0\) with a transmission update scheduled beyond the horizon.

The resulting error reports that the infection reaction depends on `Symbol[]`.

This also prevents otherwise legitimate normalized-contact shutdowns from reaching the zero-valued relative-infectivity logic.

For normalized structures, a zero original baseline raises a separate normalization issue. That limitation is partly documented. It does not justify rejecting shutdown from a positive baseline.

**Fix:** Identify donor species and reaction destinations from the structural symbolic expressions before numerical substitution. Preserve zero-weight candidate entries and maintain a stable donor-compartment ordering across epochs.

---

### G07 — The infectious subsystem is frozen before scheduled activation

**Severity — High**

**Locations:** `src/solvers/discrete.jl:2960, 3441–3451, 3535–3557, 4107–4117, 4539, 4976–4986, 5064–5086, 5673–5685`; dependency `src/solvers/network.jl:214–260`.

`in_inf_sub` is computed once using initial positive transmission coefficients and initial autonomous exit specifications.

Subsequent interventions can activate a previously inactive progression pathway, but the tree subsystem is never extended accordingly.

I reproduced this with SEIR.

```julia
β, S + I --> E + I
σ, E --> I
γ, I --> R
```

Use \(S_0=1,E_0=1,I_0=0\), \(\beta=1,\sigma=0,\gamma=0\), and activate \(\sigma=1\) at day 1 with carry enabled.

Under deterministic transmission in probability mode:

- The exposed founder progresses to infectious.
- The susceptible becomes infected.
- Both eventually occupy `I`.
- The returned transmission tree is **empty**.

This occurred on both `Households` and `NetworkContact`.

`episode_capabilities` subsequently reports unavailable episodes.

**Fix:** Compute infectious-subsystem reachability from the union of structurally possible, schedule-relevant donor and progression pathways before founder initialization. Preserve membership across temporary shutdowns.

---

### G08 — Household tree recording crashes when both transmission channels are certain

**Severity — High**

**Locations:** `src/solvers/discrete.jl:4905–4914`; dependency `src/tree.jl:14–25`.

The donor selector reads

```julia
hh_glob_fenwick_by_c[ci].size
```

`_FenwickPool` has no `size` field.

Minimal reproducer:

```julia
hh = Households([2]; β_global=2.0, β_local=2.0)
```

Use one susceptible, one infectious founder, `hazard_mode=:probability`, and `save_transmission_tree=true`.

Both per-contact probabilities equal one.

The tree-disabled simulation succeeds. The tree-enabled simulation throws a `FieldError`.

This directly violates the zero-perturbation guarantee.

**Fix:** Obtain active donor cardinality using `length(pool.node_to_slot)` or a dedicated pool accessor. Add a deterministic regression test covering simultaneous probability-one local and global channels.

---

### G09 — Household probability-one donor ties are biased across infectious compartments

**Severity — High**

**Locations:** `src/solvers/discrete.jl:5115–5146, 4893–4947`. Compare `src/solvers/discrete.jl:3965–3998`.

When more than one infectious compartment produces a certain infection, the household implementation selects uniformly among qualifying **compartments**.

The equivalent network implementation selects uniformly among qualifying donor contacts.

Consider one household with:

- One susceptible.
- One infectious individual in `I`.
- Three infectious individuals in `J`.
- Equal individual infectivity.
- Certain local transmission.
- No global transmission.

Under symmetric donor attribution, the probability of an `I` donor is \(1/4\).

I ran 1,000 replicates.

| Engine | Observed `I` donor fraction |
|---|---:|
| Households | **0.502** |
| Equivalent MultiLayer | 0.253 |
| Symmetric reference | 0.250 |

This discrepancy can also change epidemic dynamics if the competing donor compartments produce different infection destinations.

**Fix:** Define an explicit probability-one tie convention shared across structured engines. Weight qualifying compartments by eligible donor-contact multiplicity before selecting the individual donor.

---

### G10 — Partial final probability steps skip scheduled interventions

**Severity — High**

**Locations:** `src/solvers/discrete.jl:3767–3781, 5347–5361`. Compare `1503–1522, 2749–2778`.

Holding the epidemic state constant over an incomplete probability-mode generation is appropriate. The structured implementations also bypass all due interventions and instantaneous exits at that terminal boundary.

I tested a deterministic recovery dwell:

```julia
~ Dirac(τ), I --> R
```

with two infectious founders, \(\tau=4\), \(dt=1\), horizon \(1.5\), and a carry-enabled update to \(\tau=0\) at \(t=1.25\).

| Engine | Infectious at 1.5 | Removed at 1.5 |
|---|---:|---:|
| WellMixed | 0 | 2 |
| NetworkContact | **2** | **0** |
| Households | **2** | **0** |

An update at exactly \(t=1\) worked in all three engines.

**Fix:** Preserve the incomplete-generation hold, then process due interventions and drain instantaneous autonomous exits before recording the final endpoint, matching the well-mixed implementation.

---

## 3. Medium-severity findings

### G11 — The augmented state-space guard runs too late

**Severity — Medium**

**Location:** `src/discrete_oracle_control.jl:495–527`.

The builder populates the full base state vector and dictionary before checking `max_states`.

For \(S_0=99999,I_0=1\), it attempts approximately **5 billion base-state insertions** before rejecting the augmented system.

The exact augmented enumeration size is

\[
n_{\rm aug}=\sum_{m=0}^{S_0}(m+1)(m+I_0+1).
\]

Even accepted default configurations are expensive. \(S_0=37,I_0=1\) produces 19,760 augmented states, requiring approximately **9.37 GB** for the three dense matrices alone.

**Fix:** Compute the closed-form state count before allocation, or terminate counting immediately when the limit is exceeded. Add a dense-memory budget and consider sparse matrices.

---

### G12 — Fixed finite differences can materially distort Jacobians

**Severity — Medium**

**Location:** `src/discrete_oracle_control.jl:1198–1227`.

The perturbation is essentially \(10^{-7}\) in proportion coordinates. In count coordinates it is \(N10^{-7}\).

At \(N=100000\), a zero-occupancy species is perturbed by 0.01 individuals.

For density-dependent infection \(h=\beta I\), \(\beta=1\), \(dt=10\), \(x_I=0,x_S=1\),

\[
\frac{\partial F_S}{\partial x_I}=-10^6.
\]

The implementation returned \(-951625.82\), an error of approximately **4.84%**.

There is also an ordinary boundary-domain failure. For \(2I\rightarrow I+R\) at \(I=1\), a central difference evaluates the falling-factorial propensity below its feasible count boundary and throws a negative-hazard `DomainError`.

**Fix:** Prefer symbolic or automatic differentiation of the supported mean-field map. Otherwise use rate-aware adaptive differences, feasible one-sided stencils and explicit rejection of unsupported count-domain hazards.

---

### G13 — Counter species inflate the population normalization

**Severity — Medium**

**Location:** `src/discrete_oracle_control.jl:184–186, 229–232, 1150`.

The extractor defines `N = sum(prob.u0)`, including auxiliary counters.

For

```julia
β / N, S + I --> 2I + C
γ, I --> R
```

with `counter_species=[:C]` and initial counts \(S=9,I=1,C=10,R=0\), the epidemiological population is 10.

The extractor returned `N=20`, susceptible proportion 0.45 and infectious proportion 0.05.

The state-fluctuation normalization and score interpretation consequently depend on the arbitrary initial counter value.

The structured population initializer already excludes counters.

**Fix:** Calculate `N` from non-counter species, retaining counter rows in the stoichiometry and covariance matrices where supported. Alternatively reject declared counters explicitly.

---

### G14 — A structured visit tag greater than one does not prove reinfection

**Severity — Medium**

**Locations:** `src/episodes.jl:235–250, 277–302`; `src/solvers/discrete.jl:3340–3344, 4717–4721, 5630`.

The new condition

```julia
cls > 1 && return true
```

assumes that a second susceptible-pool visit implies a previous infection episode.

A one-way precursor transition \(J\rightarrow S\) also increments `reentry_count`.

I tested a two-person household initially containing one `I` and one `J`, with deterministic \(J\rightarrow S\) followed by infection.

The second individual's first infection received visit class 2. The result reported `has_reinfection=true` despite there being no directed reinfection cycle and no previous episode for that person.

This conflicts with the existing one-way-precursor invariant in `test/test_episodes.jl:307–316`.

**Fix:** Distinguish susceptible-pool visits from infection-episode counts. Use repeated underlying node IDs and directed-cycle analysis for reinfection detection. Evaluate the stable-identity restriction separately.

---

### G15 — Episode capabilities use nominal intervention times instead of effective discrete boundaries

**Severity — Medium**

**Location:** `src/episodes.jl:164–231`.

The effective reaction set is updated whenever `iv.time < horizon_t`, without mapping intervention times to the actual discrete boundary where they take effect.

For SIRS with initial \(\omega=0\), \(dt=1\), horizon 2, and an update to \(\omega=0.5\) at 1.5, the intervention becomes effective at time 2.

No completed transition uses positive waning. Nevertheless, `episode_capabilities` returned:

```julia
has_reinfection = true
has_stable_entity_id = false
```

A related issue arises when multiple updates become effective at the same boundary and an intermediate parameter configuration never governs a generation.

**Fix:** Reconstruct effective discrete epochs using the solver's boundary convention, or persist applied epoch information. Include only configurations governing attained transitions, accounting separately for instantaneous boundary events.

---

### G16 — `MaxIters` can leave saved timestamps beyond `attained_time`

**Severity — Medium**

**Locations:** `src/solvers/discrete.jl:3782–3788, 4404–4406, 5362–5368, 5828–5830, 5854–5865`; `src/episodes.jl:131–143, 446–448`.

Intermediate `saveat` points are emitted before the solver establishes whether the next transition can be committed.

I reproduced the problem using a two-person deterministic household outbreak, a two-day recovery dwell and `maxevents=1`.

```julia
saveat = [0.0, 1.0, 1.5, 2.0]
```

The result contained

```julia
sol.t             == [0.0, 1.0, 1.5]
sol.attained_time == 1.0
sol.retcode       == ReturnCode.MaxIters
```

The episode diagnostic then described the extra point as absorbing-state extrapolation, although the epidemic was still active.

**Fix:** Buffer intermediate saves until the step's stopping status is known, or remove timestamps beyond the established attained horizon on early termination.

---

### G17 — Probability-bound validation depends on epidemic realization and initialization order

**Severity — Medium**

**Locations:** `src/solvers/discrete.jl:3107–3154, 3421–3439, 3477–3518, 3709–3714, 5382–5394, 5489–5501, 5921–5924`.

Network edge probabilities are validated only when an infectious donor has an eligible susceptible neighbor.

For \(\beta=0.6\), edge weight 1 and scheduled `edge_scale=2`, the invalid probability 1.2 produced a `DomainError` when a susceptible neighbor remained. The same invalid schedule succeeded when that neighbor had already become infected.

There is also an initialization inconsistency. With \(\beta=0.8\), edge weight 2, and a contact scale of 0.5:

- Applying the scale before \(t_0\) succeeded.
- Applying it at \(t_0\) failed while constructing the unscaled initial hazard.

The first effective generation has probability 0.8 in both scenarios.

**Fix:** Define and enforce a consistent validation policy for effective contact configurations, independent of current occupancy. Apply initial contact settings before constructing the first generation's hazards.

---

### G18 — Contact intervention validation can be bypassed

**Severity — Medium**

**Locations:** `src/discrete_structured_control.jl:10–49, 218–263`, `src/solvers/discrete.jl:5893–5895`. Related integration `src/solvers/discrete_branching.jl:556–576`.

The public keyword constructor validates nonnegative contact fields, while the generated positional constructor bypasses those checks.

For example,

```julia
ContactIntervention(0.0, nothing, nothing, -0.5, nothing)
```

was accepted by `Households` and silently disabled local transmission.

The mutable `layer_scales` vector can similarly be modified after validation.

A second integration issue affects checkpointed initialization. `start_discrete` accepts a well-mixed algorithm containing forbidden contact interventions, reconstructs it using the eight-argument constructor, then silently drops those interventions.

I verified that the resulting state's `alg.contact_interventions` was empty.

**Fix:** Validate values through an inner constructor or the common solve-time validator. Call the same validation function from checkpoint initialization before reconstructing the algorithm.

---

### G19 — Independent verification is materially narrower than ADR-012 claims

**Severity — Medium**

**Locations:** `lab/wiki/decisions/adr-012-discrete-oracles-and-structured-control.md:33–37, 80–83`; `test/test_discrete_s4.jl:205–300`; `test/test_discrete_structured_s5.jl:14–84, 189–253, 316–395`.

The new test suites are useful, but their passing status overstates coverage.

| Area | Missing or weak verification |
|---|---|
| S4 probability-mode moments | No direct parity tests |
| Explicit exponential passages | No override or unequal-mean branching tests |
| Unsupported dynamics | No RTC, susceptibility-kernel or initialized-counter tests |
| Independent household simulation | Household parity uses another Sellke engine |
| Structured zero-rate transitions | No transmission shutdown/reactivation or recovery restart tests |
| Spatial reopening | Comment describes reopening, test only closes |
| MultiLayer school closure | Comment describes day 2, implementation closes at day 0 |
| Household donor probabilities | No exact conditional probability benchmark |
| SIRS | Checks capability flags without requiring an actual reinfection |
| Structured truncation | No partial-horizon or `MaxIters` regression cases |

The independent network reference also treats every `p_edge >= 1` as certain, so it cannot detect invalid probabilities exceeding one.

Several Monte Carlo assertions employ fixed absolute tolerances without accounting for sampling uncertainty, multiple time comparisons or dependent transmission observations.

**Fix:** Add deterministic counterexamples from this audit to the regression suite. Supplement them with independent household Bernoulli simulation and analytical donor-probability tests. Use explicit Monte Carlo uncertainty bounds and paired differences where the simulations share noise.

---

### G20 — Constant rewards can acquire a spurious correlation of one

**Severity — Medium**

**Location:** `src/discrete_oracle_control.jl:885–925`.

The covariance recursion is mathematically correct. Its correlation postprocessing treats any positive computed variance as evidence of a nondegenerate random variable.

For \(S_0=4,I_0=1,\beta=0.1,\gamma=0.2,K=1\), give both rewards a constant value of one.

I obtained

```julia
var1        = 1.1093356479670474e-31
correlation = 1.0
```

The mathematical variance is zero, and correlation is undefined.

The artifact results from ordinary row-sum rounding when computing the conditional mean and centering a constant reward.

**Fix:** Use reference-shifted conditional means or explicitly detect constant conditional outcomes. Return `NaN` for genuinely degenerate reward correlations. Avoid an arbitrary absolute threshold that would erase legitimate small variances.

---

### G21 — Documentation overstates the exactness of the linear-noise extractor

**Severity — Medium**

**Locations:** `src/discrete_oracle_control.jl:1053–1060, 1093–1102`; `vignettes/31_discrete_oracles_rewards_and_moments.qmd:14–16, 193–217`; ADR-012 lines 52–53.

The `DiscreteModelMoments` documentation identifies the deterministic trajectory with

\[
x_k=\mathbb E[u_k]/N.
\]

For nonlinear epidemic dynamics, the deterministic mean-field recursion generally satisfies

\[
x_{k+1}=F(x_k),\qquad
\mathbb E[F(X_k)]\ne F(\mathbb E[X_k]).
\]

For \(S_0=4,I_0=1,\beta=0.7,\gamma=0.2,N=5\), I compared the two-day prediction against the exact finite-state oracle.

| Method | Susceptible proportion |
|---|---:|
| Deterministic extractor | 0.576416 |
| Exact finite-population expectation | 0.589835 |

Vignette 31 also promises machine-precision covariance agreement. Its own example produced maximum covariance error approximately \(1.7\times10^{-9}\), consistent with numerical differentiation.

**Fix:** Describe `means` as the deterministic mean-field trajectory, `reaction_covs` as conditional innovation covariances evaluated along that trajectory, and `state_covs` as linear-noise approximations. State a numerical tolerance for Jacobian-based agreement.

---

## 4. Low-severity findings

### G22 — Stable-identity capability flags conflate defaults and supported configurations

**Severity — Low**

**Locations:** `src/discrete_structured_control.jl:285–291, 337–385`; `vignettes/32_structured_discrete_control_and_households.qmd:10–16, 35–53`.

`WellMixed` reports `supports_stable_entity_id=false`.

A labelled well-mixed problem produced `episode_capabilities(sol).has_stable_entity_id=true` during the audit.

Conversely, structured contacts report unconditional support even though realized identity depends on reinfection, recruitment and tree completeness.

The existing notes partially explain these distinctions, particularly for well-mixed simulations.

**Fix:** Document whether each flag means default availability, possible availability or guaranteed availability. Add a problem-aware overload or distinguish conditional support explicitly.

---

### G23 — S4 input validation is inconsistent across reward and propagation APIs

**Severity — Low**

**Locations:** `src/discrete_oracle_control.jl:58–101, 118–131, 588–610, 737–743, 802–815`.

Reproduced examples include:

- An all-zero `init_dist` is accepted and produces a zero-mass PMF.
- An invalid parameter symbol at \(K=0\) returns a zero derivative.
- Incorrect `param_weights` length at \(K=0\) is ignored.
- An active `NaN` reward-matrix entry propagates `NaN`, whereas callable rewards reject nonfinite values.
- A reward callable is evaluated on derivative-only transitions even when the corresponding `param_weights[k]` is zero.

The last case follows from passing the unweighted `dPk` to `_s4_step_reward_matrix`.

**Fix:** Validate probability mass, nonnegativity, derivative-vector finiteness and zero total derivative mass. Apply consistent parameter and matrix validation across all overloads. Use effective derivative support when the parameter weight is zero.

---

### G24 — Epoch-reset sensitivity propagation is correct but insufficiently documented

**Severity — Low**

**Locations:** `src/discrete_oracle_control.jl:554–617`; `test/test_discrete_s4.jl:101–109`; `vignettes/31_discrete_oracles_rewards_and_moments.qmd:101–115`.

The reset operator is linear. It must be applied to both the probability distribution and its parameter sensitivity.

Let \(B\) collapse the incidence coordinate. Then

\[
\mu_{\rm reset}=\mu B,\qquad
\dot\mu_{\rm reset}=\dot\mu B.
\]

Passing only `init_dist` implicitly resets the sensitivity to zero.

For \(S_0=3,I_0=1,\beta=0.7,\gamma=0.2\), using two successive two-day epochs, I obtained:

| Propagation | Second-epoch incidence gradient |
|---|---:|
| Reset PMF only | 0.698332 |
| Reset PMF and sensitivity | 0.538922 |

The correct existing API usage is:

```julia
e1 = discrete_augmented_propagate(aug, 2; param=:β)

e2 = discrete_augmented_propagate(
    aug, 2;
    param=:β,
    init_dist=reset_epoch_incidence(aug, e1.pmf),
    init_ddist=reset_epoch_incidence(aug, e1.dpmf),
    f=st -> st[4],
)
```

**Fix:** Add this example and a finite-difference regression covering both epochs. A convenience reset overload accepting the propagation result would reduce accidental gradient loss.

---

### G25 — Vignette 32 contains a schedule discrepancy and a Julia scope error

**Severity — Low**

**Location:** `vignettes/32_structured_discrete_control_and_households.qmd:93–107, 229–249`.

The spatial-control narrative specifies days 5–15. The code schedules the reduction at day 3.

The household transmission-share example also mutates global scalar counters inside nested loops.

When I executed the Julia chunks in a fresh module using ordinary `include_string` semantics, the example emitted soft-scope warnings and failed with:

```text
UndefVarError: pre_out not defined in local scope
```

Interactive or notebook soft-scope behavior may conceal the problem. I did not render the complete Quarto document.

**Fix:** Align the narrative with the schedule and wrap the transmission-share calculation in a function or `let` block.

---

### G26 — Common oracle metadata and augmented reachability guarantees are weaker than described

**Severity — Low**

**Locations:** `src/discrete_oracle_control.jl:23–31, 339–361, 495–521`; ADR-012 lines 49–51.

The common-oracle validator compares `states` and `initial_index`, but never verifies `state_index`.

The action builder independently constructs equal state vectors and dictionaries for each action. They are not canonical shared objects. Mutating one dictionary can therefore create inconsistent metadata without detection.

The augmented enumeration also contains unreachable states in `:step` mode. Since newly infected individuals cannot recover during their infection step,

\[
C_k\le I_k.
\]

For example, `(0,0,3,2)` exists in the `:step` oracle for \(S_0=2,I_0=1\), although it cannot be reached through valid synchronous SIR dynamics.

I confirmed that an externally supplied PMF concentrated on that state is accepted.

These extra states do not corrupt normal propagation from the canonical initial condition.

**Fix:** Validate index-map consistency and clarify whether canonical sharing means equality or object identity. Restrict `:step` enumeration to feasible incidence values where practical, or explicitly document the overcomplete state space.

---

## 5. Explicitly verified clean behavior and invariants

### S4 — Epoch composition

**Verified correct.**

`compose_epoch_kernel` implements chronological row-stochastic multiplication:

\[
P_{1:m}=P_1P_2\cdots P_m.
\]

Its derivative update correctly uses the previous accumulated kernel:

\[
D_{1:r}=D_{1:r-1}P_r+
P_{1:r-1}w_rD_r.
\]

I verified:

- Noncommuting chronological products.
- Independent \(\beta\) and \(\gamma\) weights.
- Zero and nonunit weights.
- Mixed time steps, including \(0.2+1.0=1.2\).
- Identity and zero derivatives for an empty action schedule.
- Appropriate rejection of an empty bare oracle vector lacking a reference state space.

Mixed `dt` values are mathematically legitimate for composed transition kernels.

### S4 — Augmented incidence kernels

**Verified correct under canonical initialization.**

The transitions implement independent conditional binomial infection and recovery counts,

\[
C\sim\operatorname{Binomial}(S,p_I),\qquad
D\sim\operatorname{Binomial}(I,p_R),
\]

with destination

\[
(S-C,\ I+C-D,\ R+D).
\]

The fourth coordinate is correctly overwritten in `:step` mode and accumulated in `:epoch` mode.

I checked both parameter derivatives, including:

- \(S_0=0\).
- \(I_0=0\).
- \(S_0=I_0=0,\ N=1\).
- Positive initially removed populations.
- Zero infection and recovery rates.
- Two-epoch propagation with both PMF and derivative resets.

The resulting marginalized distributions and gradients agreed with the base oracle.

### S4 — Reward DP and derivatives

**Verified correct for parameter-independent reward functions.**

Writing \(T_{ij}=R_{ij}+m'_j\), the implementation correctly evaluates

\[
m_i=\sum_jP_{ij}T_{ij},
\]

\[
v_i=\sum_jP_{ij}
\left[v'_j+(T_{ij}-m_i)^2\right].
\]

Its differentiated variance recursion correctly eliminates the centering derivative through

\[
\sum_jP_{ij}(T_{ij}-m_i)=0.
\]

The covariance recursion is the corresponding bilinear identity.

I explicitly checked the boundary case \(\beta=\gamma=0\), \(S_0=3,I_0=1\), with one-step reward \(C+2D\).

| Parameter | Calculated derivative of mean | Calculated derivative of variance |
|---|---:|---:|
| \(\beta\) | 0.75 | 0.75 |
| \(\gamma\) | 2.0 | 4.0 |

These are the analytical values. The implementation correctly evaluates derivative-only transitions even when their probability is zero.

I also compared mixed-time-step covariance with independent double enumeration. The results were \(-0.31140249562078615\) and \(-0.3114024956207859\).

Zero-horizon deterministic terminal rewards, covariance, path count and second moments behaved correctly.

### S4 — Innovation and score covariance algebra

**Verified correct conditional on correct extracted hazards.**

The reaction covariance block

\[
R_s=x_s\left[\operatorname{diag}(q_s)-q_sq_s^\top\right]
\]

is correct for mutually exclusive conditional exits from source species \(s\).

The implementation appropriately forms

\[
V=\nu R\nu^\top,\qquad
F'=I+\nu J_\mu.
\]

For an independently assembled augmented \((Z,Y)\) covariance recursion with varying positive and negative score weights, both calculations returned

\[
\operatorname{Var}(Y_4)=0.9613469407400757.
\]

Additional checks confirmed:

- `2I --> R` is rejected.
- `A+B --> C` consuming both reactants is rejected.
- Ordinary catalytic infection reactions are accepted.
- Smooth Hill-type infection hazards are evaluated at count-scale occupancy.
- Zero-rate inactive reactions are pruned. An entirely inactive model is explicitly rejected.
- The adapter generates indexed reaction IDs, so ordinary parallel Catalyst reactions do not introduce duplicate `rx.id` values.
- The extractor requires a `SellkeProblem` constructed from a `ReactionSystem`. Direct `MassActionJump` objects are outside that API.

### S5 — Contact scheduling, heap synchronization and donor attribution

**Verified within the limitations recorded above.**

The normal keyword constructors sort intervention schedules. I confirmed pre-start application, time-zero application, interior off-grid updates, and last-update-wins behavior for same-boundary contact updates.

For single-transmission-reaction models, I ran 400 paired `Households` and equivalent `MultiLayer` simulations covering:

- Both hazard modes.
- Both frequency-dependent and density-dependent local mixing.
- Unsorted parameter interventions.
- Simultaneous parameter and contact interventions.
- Local shutdown and reopening.
- Global transmission changing from zero to positive, back to zero, and positive again.

All paired count trajectories matched.

I found no ordinary-scale failure in the corresponding global pressure accumulators, global susceptible heaps, or household infectiousness rebuilds in these configurations.

For finite local and global donor hazards, the household donor decomposition also matched an analytical three-person example.

| Mode | Expected same-household donor fraction | Observed |
|---|---:|---:|
| `:exp_survival` | 0.7500 | 0.7515 |
| `:probability` | 0.7669 | 0.7702 |

Each comparison used 4,000 simulations.

### S5 — Deferred donor updates and reinfection bookkeeping

**Verified for the tested ordinary regimes.**

The Step-4 deferred donor-pool updates preserve the beginning-of-step donor population until Step-5 attribution is complete.

I found no uncommitted deferred-update defect when `MaxIters` interrupted Step 4 or Step 5. The commit block executes before the outer early-return checks.

Additional successful checks included:

- `Dirac(0.0)` founder recovery.
- `Dirac(0.0)` exposed-to-infectious progression.
- Simultaneous donor recovery and transmission.
- Sequential infectious compartments with different coefficients.
- SIRS reinfection with unique visit-specific entity IDs.
- Identical tree-enabled and tree-disabled event times, reaction identifiers and count trajectories across the additional paired simulations.

The `_NetAutoEvent` to `_AutoEvent` conversion preserves sequence numbers, scheduled times and raw times. I found no ordinary-scale sequence collision or simultaneous duplicate-EID problem. The reactivation law remains defective as described in G04.

### Clean files

**`src/problem.jl:852–872` — CLEAN for the requested S5 changes.**

I verified that solving with problem-level scheduled interventions and algorithm-level contact interventions preserves both schedules, forwards the effective algorithm, and persists structured `attained_time`.

**`src/Sellke.jl:33–38, 53–54, 109, 153–159` — CLEAN.**

The structured helper definitions precede `SellkeDiscrete`, the oracle extensions follow their dependencies, and the new public types and functions are exported, including `reset_epoch_incidence`.

---

## 6. Recommended remediation order

| Priority | Findings | Acceptance criterion |
|---|---|---|
| 1 | G01–G03 | Extracted moments reproduce supported simulator transition laws and reject unsupported dynamics |
| 2 | G04–G07 | Scheduled intervention trajectories remain correct across zero-rate epochs, inactive progression and normalized contacts |
| 3 | G08–G10 | Deterministic donor ties and partial final intervention boundaries behave consistently |
| 4 | G11–G18 | Resource limits, Jacobians, counters, identity and stopping semantics are reliable |
| 5 | G19–G26 | Independent regression coverage and documentation accurately reflect verified behavior |

**Bottom line:** The S4 exact finite-state machinery is a strong foundation. The Catalyst extraction layer and structured intervention extensions still require substantive corrections before their outputs can serve as trusted independent scientific validation oracles.