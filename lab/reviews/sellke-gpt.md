# Sellke.jl: Compiling Catalyst reaction networks into generalised Sellke constructions

**Research background, mathematical specification and agent implementation plan**  
**Status:** proposed design, not an existing package or tested implementation  
**Literature checked:** 9 December 2026  
**Target ecosystem:** Julia, Catalyst.jl, Symbolics.jl, ModelingToolkit, JumpProcesses.jl, SciMLBase, OrdinaryDiffEq.jl; optional AlgebraicPetri.jl and Lean 4 integration.

## 0. Instructions to the implementing agent

Implement a Julia library that takes a Catalyst `ReactionSystem` and compiles its stochastic semantics into explicit integrated-hazard clocks and random thresholds. Treat the classical Sellke construction as a specialised, individual-level representation of epidemic dynamics, not as the universal representation of all reaction networks. Use a reaction-level random time-change (RTC) backend as the reference semantics for general Markovian networks.

The key deliverable is not merely an alternative SSA: it is a **symbolic compiler that exposes latent randomness, discovers shared hazard structure, and provides explicit guarantees about equivalence and coupling**. The initial package should be usable for generic compartmental epidemiological models, and later extend to non-Markovian disease progression, dynamic survival analysis (DSA), and compositional model specification.

Suggested package name: `Sellke.jl` (working title; check registry and naming conflicts). The following API and file names are proposals, not existing Catalyst features. Adapt them to the installed, pinned versions of the dependencies. Do not change upstream packages to make the prototype work. Begin with a small vertical slice of a complete compiler and test suite before performance optimisations.

### 0.1 Non-negotiable requirements

1. Match Catalyst **stochastic** propensities, stoichiometry, combinatorial conventions, and feasibility semantics, not its deterministic rate equations.
2. Do not infer biological identities, transmission ancestry, or independent residence times from count stoichiometry alone. Report the assumptions required for an individual lift.
3. Preserve the intended generator for Markovian models. Distinguish exact mathematical constructions from numerically approximated hazard integrals/root finding and from approximate models.
4. Provide a reference RTC implementation that is simple enough to audit. Optimisations must be validated against exact or independent reference solutions.
5. Allow users to select the required level of equivalence: count law, labelled-process law, or a particular common-randomness coupling. Never silently downgrade that level.
6. Make unsupported model features explicit at compile time. Do not silently drop events, constraints, continuous dynamics, delays, parameter dependencies, or reaction metadata.
7. Include reproducible tests, documentation, a benchmark environment, and a compiler analysis report for each model. A passing simulation that happens to produce plausible epidemic curves is insufficient.

## 1. Background and research motivation

Sellke [R1] gives an alternative representation of a stochastic epidemic by assigning susceptibles independent exponential resistance thresholds and integrating the force of infection until these thresholds are crossed. This is particularly powerful for final-size calculations, latent-variable inference, and paired intervention simulations. Generalisations to multitype epidemics [R2], extreme heterogeneity [R3], and retrospective intervention evaluation [R4] show that neither homogeneous SIR structure nor exponentially distributed infectious periods is fundamental to the idea.

The chemical reaction network literature provides a more general representation: independent unit-rate Poisson processes evaluated at integrated stochastic propensities [R5]. Classical SSA [R6], the Gibson–Bruck next reaction method [R7], and Anderson's modified next reaction method [R8] provide established simulation algorithms. They already cover much of the mathematical groundwork. Do not claim that integrated hazard clocks, random time changes, or the next reaction method are new.

Catalyst [R9] is a symbolic front end to ODE, SDE and jump-process representations. JumpProcesses already offers several efficient SSA algorithms, including NRM. The proposed research contribution is compilation into **structure-aware individual and grouped threshold semantics, with explicit randomness and controllable couplings**, not the existence of a stochastic simulator. A 2026 Sellke simulation preprint [R10] and recent work on non-Markovian reaction networks [R11] should be reviewed carefully before making novelty claims. The former is a preprint and its full text was not accessible during preparation of this specification; indexed excerpts and abstract were available. The latter is a published article. The agent should retrieve both in full during a dedicated related-work review.

Other intended uses are efficient counterfactual comparisons [R4, R12], final-size analysis [R13, R14], and automated derivation of survival representations [R15]. Compositional model specifications may be developed using AlgebraicPetri [R16].

### 1.1 Scope and terminology

| Construction | Integrated quantity | Randomness | Principal applicability |
|---|---|---|---|
| Classical Sellke | Per-susceptible common force of infection | One exponential threshold per initially susceptible individual, plus progression marks | Closed, exchangeable susceptible cohort with irreversible single exit |
| Grouped Sellke | Per-group transition hazards | Group- or episode-specific thresholds and marks | Exchangeable compartment transitions, including competing exits and replenishment |
| Individual Sellke | Per-person, per-episode or cause-specific hazard | Labelled exponential thresholds and other marks | Heterogeneity, histories, contact networks |
| Reaction RTC | Total propensity of each reaction | Independent Poisson arrival sequences | General valid, non-explosive jump networks |
| Hybrid clock model | Integrated hazards plus deterministic/continuous evolution and scheduled events | Thresholds, scheduled durations, possibly additional exogenous randomness | Explicitly specified hybrid and non-Markovian models |

The term “generalised Sellke” is used here for the family of individual/group threshold constructions. Call the generic reaction backend RTC rather than claiming that every jump process is a classical Sellke epidemic. The distinctions matter for latent-variable meaning, storage complexity, and counterfactual coupling.

## 2. Mathematical foundations

### 2.1 Classical SIR

Consider the stochastic SIR model with fixed population $N$:

$$S+I\xrightarrow{\beta/N}2I,\qquad I\xrightarrow{\gamma}R.$$

Its infection propensity is $a_{SI}(x)=S\beta I/N$. The per-susceptible hazard and cumulative infection pressure are

$$\lambda(t)=\beta I(t-)/N,\qquad H(t)=\int_0^t\lambda(u)\,du.$$

Let $Q_i\overset{iid}{\sim}\operatorname{Exp}(1)$ for the $S_0$ initially susceptible individuals, with $T_i=\inf\{t:H(t)\ge Q_i\}$ (use infinity if the crossing never occurs). Assign each infected individual an infectious duration $D_i\sim F_D$, with $D_i\sim\operatorname{Exp}(\gamma)$ for the Markovian SIR. When $D_i$ is drawn on infection, it schedules removal at $T_i+D_i$. Initial infectives need residual infectious periods, not necessarily fresh complete periods: specify infection ages or a distribution for remaining duration. With an exponential law these coincide by memorylessness.

The count propensity follows because, conditional on the event history that has not revealed future thresholds, the residual threshold of each uninfected individual is independent unit exponential, and hence the next infection hazard is $S\lambda$. Between events the cumulative hazard is nondecreasing. If infection pressure is zero it cannot cross a new threshold until a positive source of hazard appears.

This argument does **not** require constant $\beta$, linear incidence, or exponentially distributed infectious periods. It requires valid predictable hazards, a well-defined initial history, independent threshold randomness (or an explicitly specified alternative model), and non-explosive dynamics. For a shared static cohort each individual must experience the same hazard for the duration of susceptibility.

### 2.2 Final-size specialisation

In the closed, homogeneous, time-independent SIR with no other exits from $S$, sorted thresholds $Q_{(1)},\ldots,Q_{(S_0)}$ can be used to compute final size without simulating the event times. Let $D^0_1,\ldots,D^0_{I_0}$ be residual infectious durations of initial infectives and let $D_{(k)}$ denote the duration mark of the $k$th newly infected person in threshold order. Define the potential total pressure after $k$ new infections:

$$C_k=\frac{\beta}{N}\left(\sum_{j=1}^{I_0}D^0_j+\sum_{j=1}^kD_{(j)}\right).$$

Starting at $k=0$, include the next person if $Q_{(k+1)}< C_k$ and continue until no additional threshold is reachable or all susceptibles are infected. This is exact under the stated assumptions, since every infected individual's complete remaining infectiousness contributes eventually. Equality has probability zero for continuous independent thresholds; define a consistent tie convention. General nonnegative, integrable infectivity profiles can replace $\beta D_i/N$ by integrated lifetime infectivity if the conditions for the final-size reduction hold.

Do not apply this algorithm indiscriminately to interventions depending on calendar time, seasonal transmission, waning immunity, competing vaccination, finite observation windows, or infection-dependent changes to infectiousness. Extensions to multitype final size require their own proof or a literature-supported algorithm [R2, R13, R14].

### 2.3 Random time change: universal Markovian backend

For $M$ count-valued species, $J$ reactions, net changes $\nu_j\in\mathbb Z^M$ and stochastic propensities $a_j(x,t)$, the jump system is

$$X(t)=X(0)+\sum_{j=1}^J\nu_jY_j(A_j(t)),\qquad A_j(t)=\int_0^t a_j(X(s-),s)\,ds,$$

where $Y_j$ are independent unit-rate Poisson processes. Let $E_{jk}\overset{iid}{\sim}\operatorname{Exp}(1)$ and $P_{jn}=\sum_{k=1}^n E_{jk}$. The $n$th firing of reaction $j$ occurs at the first time its integrated intensity reaches $P_{jn}$. Clocks are measured in dimensionless cumulative hazard; $a_j$ has units of inverse time (events per time).

For time-homogeneous Markovian propensities the generator is

$$\mathcal L f(x)=\sum_j a_j(x)[f(x+\nu_j)-f(x)].$$

For explicitly time-dependent rates use the corresponding time-inhomogeneous generator $\mathcal L_t$. Require rates to be finite where evaluated, nonnegative and predictable, cumulative intensities locally integrable up to any explosion time, and transitions to remain in the valid state space. A globally non-explosive model is required for a full finite-horizon trajectory. General explosion freedom is not decidable by the compiler; a bounded finite state space and bounded rates on a finite horizon are sufficient in common cases. Detect invalid states/rates and report event-budget exhaustion as possible explosion or resource exhaustion, not as successful completion.

A no-net-change reaction can still have observable event counts or affect future scheduled events. Preserve such a channel unless there is an explicit proof that removing it preserves all requested observables and coupling semantics.

### 2.4 Single-individual lifting theorem

Let a reaction have net change $\nu_j=-e_i+e_k$ (movement) or $-e_i$ (removal). Suppose $a_j(x,t)\ge0$ and $a_j(x,t)=0$ when $x_i=0$, and any further reaction feasibility conditions are respected. Define the exchangeable cause-specific hazard for each current member of source compartment $i$:

$$h_j(x,t)=\begin{cases}a_j(x,t)/x_i & x_i>0,\\0 & x_i=0.\end{cases}$$

Assign an independent exponential clock to each eligible labelled person for each eligible exit cause, or use one total-exit clock with a mark selecting the cause. Each event moves/removes the selected person. The aggregate intensity is $\sum_{\ell:X_\ell=i}h_j=x_i h_j=a_j$. Birth/immigration can be represented by a reaction clock generating a new label. Thus, given a well-defined lift and non-explosion, the projected count process has the original generator. The corresponding time-inhomogeneous statement follows from equality of conditional intensities and well-posedness.

**Limit of the theorem:** This is a count-equivalent exchangeable lift; it is not proof that it recovers a particular individual process, transmission tree, parentage or counterfactual interpretation. For example, a reaction requiring a catalyst that is unchanged in net stoichiometry may need a catalyst identity or pair-selection rule if ancestry is requested. A reaction that both moves a person and increments a case counter has a non-unit net stoichiometry but may admit a valid lift if the counter is explicitly declared auxiliary. For reactions with both participants changing state, a joint event is required. The compiler must not misclassify them as independent individual exits.

For an ordinary count model, symbolic factorisation of $a_j=X_i h_j$ is convenient but not necessary: the guarded quotient is sufficient. A symbolic cancellation must not extend the hazard outside its original domain or ignore a feasibility guard. For $2S\to S+I$, the eligible individual hazard is $k(S-1)/2$ under the binomial convention, but it vanishes when $S<2$; the net movement alone does not encode which second person was involved.

### 2.5 Competing exits

For a compartment with outgoing reactions $j\in J_i$, define $h_i=\sum_{j\in J_i}h_j$. On entry at time $b$, the individual can be assigned $Q\sim\operatorname{Exp}(1)$ and an independent $U\sim\operatorname{Uniform}(0,1)$ for cause selection. Exit at the first $t$ satisfying

$$\int_b^t h_i(X(s-),s)\,ds\ge Q.$$

Select cause $j$ at exit with probability $h_j(X(t-),t)/h_i(X(t-),t)$ using a fixed documented order. The alternative is independent thresholds $Q_j$ per cause and first crossing of the individual cause-specific cumulative hazards. Both constructions give cause-specific intensity $h_j$ in the reference process. They do not generally produce identical paired intervention trajectories.

For a newly entered individual, only the hazards accumulated after entry are relevant. If different causes have different eligibility, assign a zero hazard while the cause is disabled, unless the model explicitly specifies a reset on eligibility change. A clock with a zero hazard is not resampled merely because an intervention changes its hazard.

### 2.6 Recurrent episodes, demographic events and movement

For a shared hazard $H_i(t)$, an individual entering compartment $i$ at $b$ receives the global-coordinate target $H_i(b)+Q$. Maintain a min-heap of targets instead of a static sorted array. Pop the next valid target when crossed. On departure invalidate every other clock associated with that episode. For re-entry assign a new episode ID and thresholds. Birth creates an ID, death invalidates all active clocks, and movement changes eligibility and target coordinates according to the defined semantics. Use version tokens in heaps to ignore cancelled entries, with periodic compaction if needed.

If a process uses persistent individual frailty $w_i$, retain it across episodes but generally renew the stochastic threshold conditional on that frailty. Reusing the exact same threshold on reinfection imposes dependence and is not the standard Markovian SIS or SIRS model. Migration is particularly delicate: restarting an exponential clock is marginally valid under suitable memoryless semantics but not necessarily coupling-preserving; a persistent individual clock may need to carry residual exposure across locations.

### 2.7 Non-Markovian residence times

For an individual entering at $b$, let residence age be $u=t-b$, with a nonnegative age-specific hazard $r(u)$. Define $R(u)=\int_0^u r(v)\,dv$. For an absolutely continuous survival distribution with $S_D(u)=\exp[-R(u)]$, set

$$D=\inf\{u:R(u)\ge Q\},\qquad Q\sim\operatorname{Exp}(1).$$

For Weibull scale $\eta$ and shape $k$, $D=\eta Q^{1/k}$. More generally use a quantile function $F_D^{-1}(U)$, including atom-bearing distributions, and schedule $b+D$. Allow $D=\infty$ for defective distributions, if explicitly supported. Deterministic delays are scheduled events, not ordinary finite-intensity threshold crossings. For an individual already in a state at age $a$, sample $D-a$ conditional on $D>a$ (using an appropriate convention for atoms); unknown age requires a supplied model, not an automatic stationary assumption.

If progression hazards depend on changing population state or covariates, a duration sampled at entry generally cannot remain fixed. Integrate the changing hazard and retain its residual clock. For mutually competing non-exponential exits, independent candidate durations implement independent latent failure times; dependent durations require a specified joint model. Cancel scheduled progression if a competing event exits that episode. Specify whether delayed reactions consume reactants at initiation, completion, both, or reserve them. Do not infer this choice.

### 2.8 Low-rank and geometric Sellke representation

Suppose persistent individual weights $w_{ir}\ge0$ yield separable hazards

$$\lambda_i(t)=\sum_{r=1}^R w_{ir}g_r(X(t-),t),\qquad H_r(t)=\int_0^t g_r(X(s-),s)\,ds.$$

For episode entry $b_i$, accumulated hazard is

$$A_i(t)=w_i^\top[H(t)-H(b_i)].$$

The threshold crossing is $w_i^\top H(t)\ge Q_i+w_i^\top H(b_i)$, a hyperplane in shared hazard coordinates. If each $g_r\ge0$, every shared coordinate is monotone. Rank one with positive $w_i$ reduces to a scalar sorted target $H(b_i)+Q_i/w_i$. Zero-weight individuals have no such hazard. If $R>1$ and clocks are affine between events, compute candidate waiting time for each active individual as residual divided by $w_i^\top g$, with infinity when the rate is zero. An $O(nR)$ scan is a correct initial implementation; heap order does not remain invariant under arbitrary direction changes. More sophisticated geometric data structures require research and benchmarks, not an assumption of sublinear cost.

Examples: proportionate mixing, discrete susceptibility classes, fixed frailty, separable transmission kernels, nonnegative low-rank contact matrices. For a time-varying weight matrix use piecewise epochs and carry individual accumulated exposure; do not apply the fixed-weight formula across changing weights. Approximate matrix factorisation changes the hazard and hence the model unless proven exact. Signed factorisations can have nonmonotone components even when total hazard is nonnegative; treat as a later extension with a separate correctness argument.

## 3. Admissible model classes and compiler decisions

| Model/feature | Representation | Restrictions and required information |
|---|---|---|
| SIR | Static shared infection thresholds; scheduled or reaction recoveries | Single irreversible exit from S, equal hazard within cohort |
| SEIR, multi-stage SIR | Shared infection clock and progression clocks/marks | Stage-specific rates or explicit duration metadata |
| SIS, SIRS, SEIRS | Renewing episode clocks | Re-entry creates a new threshold; label policy |
| Age or risk stratification | One or more clocks per group | Equal hazard within group; explicit mobility semantics |
| Vaccination and waning | Competing exits and new episodes | Rate changes, priority at intervention events |
| Multi-strain infection | Cause-specific thresholds or total hazard with marks | Cross-immunity and coinfection represented by explicit states |
| Vector-borne system | Host/vector group clocks, RTC for births/deaths | Correct denominator, state-space constraints |
| Spatial metapopulations | Location clocks, moving individuals or count RTC | Movement/identity conventions |
| Network epidemics | Individual or edge hazards | Explicit adjacency and label information absent from most aggregate models |
| Environmental dynamics | PDMP-style continuous hazard integration | Environmental ODEs, discontinuities and units explicitly defined |
| General count-valued chemical or ecological reactions | RTC | Valid propensities, feasible events and non-explosion |
| History-dependent and delayed reactions | Hybrid | Explicit state, history and delay semantics |
| SDE/algebraic constrained systems | Initially reject or explicit future extension | Cannot pretend that continuous noisy paths are exactly represented by a pure jump network |

The automatic mode should select only transformations that meet the requested guarantees. A useful hierarchy is `static_group`, `renewing_group`, `labelled`, `reaction_rtc`, `unsupported`. These are per reaction or per mutually dependent group, not necessarily a single classification for the whole model.

### 3.1 Examples of structural checks

- A net change `-e_S + e_E` with `S + I --> E + I` is a candidate individual move; `I` is a catalyst and count semantics do not identify which infective transmitted.
- `2A --> B` and `A + B --> C + D` require joint reaction events unless a domain-specific mapping is explicitly supplied.
- `A --> 3B` is a branching event, not three independent births. Preserve joint stoichiometry.
- `S + I --> I + I + C` may be lifted if `C` is a declared incidence counter, with the counter update atomically tied to infection. Without the annotation use RTC.
- `0 --> S` can create an individual via an immigration clock; `I --> 0` removes one. Do not infer parentage for population-dependent births.
- A custom propensity that is positive when a required reactant is missing should be rejected or guarded only if the upstream model semantics call for the guard. Do not silently modify an invalid model.
- Identical symbolic rates are not sufficient for clock sharing if eligibility, episode origin, units, or coupling contract differ.

## 4. Compiler architecture

```mermaid
flowchart TD
    A[Catalyst ReactionSystem] --> B[Versioned Catalyst adapter]
    B --> C[Canonical stochastic reaction IR]
    C --> D[Validation and dependency analysis]
    D --> E[Individual-lift and shared-hazard analysis]
    E --> F[Integrated hazard IR and equivalence report]
    F --> G[Reaction RTC reference backend]
    F --> H[Grouped and labelled Sellke backend]
    F --> I[Hybrid hazard and scheduled-event backend]
    G --> J[Trajectory and event ledger]
    H --> J
    I --> J
    J --> K[Coupling, inference and DSA extensions]
```

### 4.1 Versioned Catalyst adapter

Read the stable Catalyst API [S1–S3] and inspect the installed version at implementation time. Current documentation exposes `Catalyst.jumpratelaw(rx; combinatoric_ratelaw=true)`, while model conversion APIs may use the plural keyword `combinatoric_ratelaws`; do not confuse them. Newer Catalyst uses `jump_model` and related conversion functions rather than relying on older `convert(JumpSystem, ...)` patterns. The actual compatibility policy must be determined by running Julia and recording versions in the manifest.

For a mass-action reaction with reactant stoichiometries $s_{ij}$, the default stochastic convention is

$$a_j(x)=k_j\prod_i {x_i\choose s_{ij}},$$

where combinatorial factors can be disabled or included in the supplied rate constant according to Catalyst settings. The falling-factorial propensity with combinatorial factors disabled is not the ODE rate $k_j\prod_i x_i^{s_{ij}}$. Custom full-rate expressions (`only_use_rate=true`, or the corresponding DSL syntax) must not be multiplied by mass-action factors again. Use the actual upstream exported stochastic rate law, rather than reconstructing it from the displayed DSL. Ensure that feasibility rules for mass action and custom rates match the upstream target; fail clearly if an upstream model is ill-defined.

Adapter outputs: ordered species/parameters, reaction IDs, reactant/product/net stoichiometry, resolved stochastic propensity, rate dependencies, explicit time dependencies, continuous variables and equations, callback/event declarations, metadata, and source provenance. Preserve flattened hierarchical names and stable reaction identity where possible. Refuse symbolic stoichiometric coefficients in the first release unless validated integer-valued resolution is implemented. Never reorder reactions without retaining an explicit mapping.

At minimum, implement tests comparing generated propensity functions to the actual Catalyst jump target for `2A`, `3A`, repeated reactants, catalysts, custom full-rate expressions, state-dependent coefficients, and both combinatorial conventions. Test $x=0,1,2,3$ as appropriate, not only large counts where discrepancies can be small.

### 4.2 Canonical reaction intermediate representation

Suggested data fields (Julia types are illustrative):

```julia
struct ReactionIR{R}
    id::Symbol                 # stable semantic identifier, not array position
    reactants::Vector{Pair{Int,Int}}
    products::Vector{Pair{Int,Int}}
    net::Vector{Pair{Int,Int}}
    rate_expr::R
    dependencies::Vector{Int}
    time_dependent::Bool
    metadata::NamedTuple
end
```

Use a model-level species table with roles `:population`, `:counter`, `:continuous`, `:unknown`. Keep symbolic expressions separate from compiled numerical functions. An immutable compiled model is reusable across trajectories, whereas all mutable clocks, state vectors, heaps, parameter changes and event records belong to a per-run state. Avoid abstractly typed vectors in hot loops; use concrete parametric structs or a generated vector-valued propensity kernel. Do not put arbitrary Julia `eval` in the simulation loop.

For each reaction retain feasibility constraints, parameter assumptions, and dependency sets (including rate dependencies on counters or external states). Distinguish read dependencies from write effects. If a symbolic expression uses an opaque registered function, conservatively depend on all its arguments, or on all state if dependency analysis is not trustworthy. Include explicit time/callback dependencies that cannot be inferred solely from the stoichiometric graph.

### 4.3 Analysis and proof obligations

1. Validate dimensions, initial integer counts, valid species identifiers and parameters; reject unsupported continuous components in the pure jump MVP.
2. Extract net stoichiometry and original reactants/products; identify population movement candidates by net population change after projecting out explicitly annotated auxiliary species.
3. Check nonnegative feasible propensities. Symbolically simplify under integer-domain and parameter assumptions when possible. Record `proved`, `assumed`, `runtime_checked`, or `unknown` rather than claiming global positivity from sampled inputs.
4. Construct guarded per-individual hazards, use algebraic factorisation as an optimisation, and verify symbolic equality $x_i h_j=a_j$ on eligible states. Never evaluate $0/0$; use a real branch.
5. Build outgoing transition groups and incoming-edge sets; static group eligibility requires no later entry and no alternative exits, unless a more detailed labelled cancellation algorithm is used. Establish whether other reaction events can remove group members or otherwise modify membership.
6. Classify autonomous, explicitly time-dependent and continuously coupled clocks. Discover exactly shared symbolic hazard expressions, or rank-one scaling by fixed covariates. Do not merge distinct random streams simply because hazards match.
7. Identify constant, single-exit individual progression with entry-independent parameters; only then consider presampling durations automatically. An intervention that later changes progression hazard invalidates this optimisation unless model semantics say the sampled duration is fixed.
8. Choose clocks, allocate stable stream IDs, and emit a guarantee report. If labels or coupling are requested and a fallback cannot supply them, fail rather than silently fall back.

### 4.4 Integrated hazard IR

Each clock descriptor must encode: clock ID and kind; integrated-rate expression; stochastic channel or source group; eligibility and membership rules; threshold renewal policy; reset/cancellation rules; event effect and selection mark; dependency set; numerical integration policy; provenance; required randomness stream key. Candidate kinds:

- `ReactionClock`: one residual exponential budget per reaction and firing index.
- `StaticGroupClock`: shared per-member hazard, sorted explicit thresholds or lazy order-statistic gaps.
- `RenewingGroupClock`: per-episode targets in a shared coordinate, priority queue and invalidation.
- `IndividualClock`: person/episode/cause-specific integrated intensity and threshold.
- `ScheduledEvent`: timestamp, label/episode token, transition, priority, cancellation and payload.
- `LowRankClock`: shared hazard coordinates and individual weights/offsets.

The scheduling kernel must compare *physical event times*, not raw threshold values across different integrated-hazard coordinates. All clocks advance consistently to the next event; then execute a single atomic state update, invalidate/cancel as specified, and recalculate affected rates.

### 4.5 Equivalence levels and compilation report

Expose at least three explicit user intents:

- `:counts`: preserve the distribution of the projected counts and declared reaction events/observables. Optimisations that change latent couplings are allowed and recorded.
- `:labelled`: preserve a specified labelled stochastic law, including identity and episode-level marks. Requires individual-lift metadata or acceptance of an exchangeable lift.
- `:coupled`: preserve a declared mapping of random variables across scenarios and permitted transformations. A mathematically count-equivalent rewrite may be forbidden here.

Coupling preservation is relative to a chosen source representation, not to a unique coupling inherent in a Catalyst model. The report must state which guarantee is actually established, scope of numerical error, assumptions, and unsupported features. For example:

```text
Reaction infection: -S + E
  propensity: beta*S*I/N
  lift: exchangeable single-person transition
  clock: renewing group S (competing with vaccination)
  hazards: beta*I/N, nu
  proof: sum of cause-specific member rates equals source propensity
  label guarantee: exchangeable lift only, no transmission parent
  coupling: total-exit threshold + uniform cause mark
  optimisation: blocked static thresholds (incoming waning transitions)
```

## 5. Algorithms and implementation details

### 5.1 Reference RTC simulator (MVP)

Use residual clock budgets $B_j=P_j-A_j$ to avoid cancellation of two large accumulated hazard values. Initialise $B_j\sim\operatorname{Exp}(1)$ independently. For autonomous rates, at state $x$ and time $t$ compute

$$\Delta_j=\begin{cases}B_j/a_j(x)&a_j(x)>0,\\+\infty&a_j(x)=0.\end{cases}$$

Let $\Delta=\min_j\Delta_j$. If the next event would lie beyond the observation horizon, advance only to the horizon and return; define endpoint inclusion consistently. If all candidates are infinite and there are no future external or scheduled events, the state is absorbing for the rest of that autonomous interval. Otherwise do not mistake zero current propensity for permanent absorption.

For an ordinary reaction event, subtract $a_j(x)\Delta$ from every residual, update the count by $\nu_{j^*}$, and replace only the fired clock with a new independent exponential. Rates are evaluated on the pre-event state for clock advancement. If another clock is disabled, retain its residual. Do not redraw all clocks unless implementing a different, documented SSA that is count-equivalent but changes the RTC coupling.

```text
while time < endtime:
    rates = evaluate_all_rates(state, params, time)
    validate rates and state
    candidate = residual / rate, Inf if zero rate
    dt = minimum(candidate, next_external_event-time, endtime-time)
    advance all residuals with PRE-event rates for dt
    time += dt
    if at horizon and no event due: break
    if scheduled/external event due:
        execute according to documented priority; re-evaluate
    else:
        j = argmin(candidate)
        validate original reaction feasibility
        state += net_change[j]             # atomic
        firing_index[j] += 1
        residual[j] = randexp(stream(j, firing_index[j]))
    record event, update dependencies, check event budget
```

The MVP can restrict external events away and use $O(J)$ scans/updates. Provide test hooks to supply deterministic residual sequences so event order and exact path calculations can be checked. Use nonnegative floating-point checks with scale-aware tolerances; clip only roundoff-sized negative residuals and treat significant negativity as an error. Document tie ordering for zero-time simultaneous scheduled events. Guard against zero-time loops and integer overflow. A consistent endpoint convention (e.g. include events at `tspan[2]`, return right-continuous state) is required.

Proof sketch: conditional on the ordinary event history, each active residual exponential clock is memoryless in its internal time. The chance that channel $j$ fires in $(t,t+dt]$ is $a_j(x,t)dt+o(dt)$ and the probability of multiple ordinary firings is $o(dt)$ under locally bounded rates. Thus the generator agrees. Alternatively invoke the RTC pathwise construction [R5, R8]. The proof applies before exposing future latent values; conditioning on the full tape makes the path deterministic.

### 5.2 Grouped Sellke implementation

If $n$ independent unit exponentials are sorted, the $k$th gap has rate $n-k+1$, independently of prior gaps:

$$Q_{(k)}-Q_{(k-1)}=E_k/(n-k+1),\qquad E_k\sim\operatorname{Exp}(1).$$

Derivation: the minimum of $n$ independent unit exponentials has survival $e^{-nq}$; after the minimum, the $n-1$ residuals are unit exponential by memorylessness. Induction yields independent spacings. This eliminates sorting and reduces explicit storage to $O(1)$ for the gap sequence. With labels, the identity ordering is an independent uniform permutation, which can be generated lazily using a swap-delete array. Explicit independent per-label thresholds and ordered spacings share the same joint law if the random permutation is independent, but a tape indexed by individual ID and a tape indexed by rank are different couplings.

For replenishment or competing exits, implement explicit heaps first. A single total exit clock with group membership supports threshold insertion at entry. Each valid exit draws or reads the cause mark and moves the selected individual; other member targets remain unchanged. For independent cause-specific clocks, maintain per-cause heaps and invalidate all clocks for departing labels. Maintain current shared $H$ even while the group is empty, using a documented extension for the per-member hazard; when an individual enters, set its target relative to the current $H$. An arbitrary extension of $H$ while nobody is present does not affect marginal counts, but may affect numerical stability or explicit absolute-coordinate coupling conventions.

For count-only dynamics, aggregate group hazard $n(t)h_i(t)$ can be treated as one RTC channel with a cause mark. This gives a correct count law even as membership changes, but no longer preserves the explicit per-person threshold coupling. Do not implement dynamic lazy gaps by simply dividing an old residual by a new population size; use the RTC formulation or a proved update rule.

### 5.3 Hybrid time-dependent hazards and delays

For explicit time dependence, solve for each candidate $\tau_j$:

$$\int_t^{t+\tau_j} a_j(x,s)\,ds=B_j.$$

Analytic inverse solutions are desirable for piecewise constant hazards, simple exponential hazards, etc. Otherwise use numerical quadrature and bracketed root-finding (monotone accumulated intensity). Do not conclude a channel never fires from its instantaneous rate being zero. Step to known future discontinuities and preserve residual budgets. A state-dependent intervention triggered by a continuous guard must be integrated as an event, not ignored.

For an environmental variable $z$, integrate

$$\dot z=g(x,z,t),\qquad \dot A_j=a_j(x,z,t)$$

with the count state frozen between jumps. Use OrdinaryDiffEq/SciML callbacks to detect the earliest root $A_j=B_j$; reset accumulators or update residuals at the event. Restart/reinitialise the integrator when a jump changes the state or an intervention changes parameters. Use root finding robust to flat portions and close event times. Integrate only to the earliest scheduled event/discontinuity; avoid integrating across discontinuous rates without notifying the solver. Validate that clocks never accumulate negative hazard. Report ODE/quadrature tolerances, and provide convergence tests with progressively tighter tolerances. Exact in law in the ideal continuous algorithm does not mean exact finite precision simulation.

For deterministic or sampled delays, use an event heap keyed by `(time, priority, stable_id)`, with cancellation tokens and a clear initiation/completion protocol. If multiple scheduled completions occur at exactly the same time, the model must define simultaneous batch semantics or deterministic order. If a scheduled and random event tie numerically, use the documented policy and log it. For zero durations, process the closure of same-time events with a guard against infinite loops. Initial age and pending events are part of initial conditions.

### 5.4 Performance stages

Start with readable full-rate recomputation and clock advancement; this is a baseline for correctness. Then implement sparse dependency graph updates, lazy clock advancement by storing each clock's last update time, and indexed priority queues for autonomous rates [R7, R8]. A hazard rate that changes at an event must first advance to that time with the old rate. With unchanged rates the absolute scheduled firing time can remain in the heap. Affected dependency count $d$ may permit $O(d\log J)$ work per jump; worst-case dense systems still require many updates. Compare with JumpProcesses Direct, NRM and other applicable algorithms. Do not promise a speed advantage: reaction-level RTC may be slower than highly tuned SSA for small systems.

Store full individual histories only on request; a static count-only group should not allocate $O(N)$ threshold arrays. Use heap cancellation compaction, nonallocating propensity kernels and typed event buffers. Provide `saveat` and terminal-only recording without changing random streams. Benchmark compilation separately from simulation, include allocations and peak memory, and test threaded ensembles with independent per-replicate stream namespaces.

## 6. Proposed Julia API and package layout

The examples are **design sketches**; the implementation agent must adjust for the pinned Catalyst version and run them in CI. No Julia code was executed in preparing this specification.

```julia
using Catalyst, Sellke

rn = @reaction_network begin
    β / N, S + I --> E + I
    σ, E --> I
    γ, I --> R
    ω, R --> S
    ν, S --> V
    δ, V --> S
end

# Resolve symbolic names through the actual reaction-system API.
report = analyze_sellke(rn; equivalence=:counts)
model = compile_sellke(rn; backend=:auto, equivalence=:counts)
prob = SellkeProblem(model,
    [:S => 990, :E => 0, :I => 10, :R => 0, :V => 0],
    (0.0, 200.0),
    [:β => 0.5, :σ => 0.4, :γ => 0.25, :ω => 0.01,
     :ν => 0.005, :δ => 0.002, :N => 1000])
sol = solve(prob, SellkeSSA(); seed=42, saveat=0.0:1.0:200.0)
```

Define name resolution explicitly (reject ambiguous symbols after flattening; support actual symbolic variable keys). Decide whether to integrate with `SciMLBase.solve` via a proper subtype/interface or initially use a stand-alone API; do not type-pirate existing SciML definitions. Provide `backend=:rtc` for oracle comparisons, `backend=:auto`, and forced specialised modes which fail on unsupported structures. Add keyword policy objects for `coupling`, `labels`, `numeric_tolerances`, and `maxevents` rather than dozens of loosely interacting booleans. Return the compilation report, event ledger, right-continuous count trajectory, optional labels, RNG tape metadata and termination status.

Non-Markovian configuration should be explicit, e.g.:

```julia
# Proposed extension syntax, not Catalyst DSL.
spec = SellkeSpec(rn;
    progression = [
        DurationSpec(:latent_progression, Gamma(3.0, 1.0)),
        DurationSpec(:recovery, Weibull(2.0, 5.0))
    ],
    reaction_ids = Dict(:latent_progression => 2, :recovery => 3),
    initial_history = InitialHistory(...))
```

Here durations override the exponential progression transitions, hence define a different stochastic model from the original Catalyst jump process. Do not run the original reaction clock and the replacement scheduled duration simultaneously. Replace ordinal indices by stable IDs in production; use an explicit mapping if the source lacks IDs. Parameter-dependent duration distributions should be built using supplied parameters at the defined sampling time. Joint marks may specify correlated latent and infectious durations. Clearly document all parameterisations (e.g. Gamma shape/scale, exponential mean versus rate).

Suggested repository layout:

```text
Sellke.jl/
  Project.toml
  src/Sellke.jl
  src/ir/{reactions,clocks,metadata,report}.jl
  src/compiler/{validate,dependencies,lift,specialise}.jl
  src/backends/{rtc,grouped,individual,hybrid}.jl
  src/randomness/{tape,streams,coupling}.jl
  src/solution.jl
  ext/SellkeCatalystExt.jl
  test/{adapter,rtc,analytic,grouped,labels,hybrid,coupling}/
  test/fixtures/
  benchmark/{Project.toml,benchmarks.jl,results}/
  docs/src/{theory,compiler,examples,limitations,coupling}.md
  examples/{sir,seir,sis,multigroup,vaccination,environment}.jl
  formal/                         # optional Lean development
```

Consider a weak-dependency package extension for Catalyst after the core interface is stable, or make Catalyst a direct dependency in the first release if that simplifies development. Candidate dependencies: Catalyst, Symbolics, SciMLBase, JumpProcesses (test/reference), OrdinaryDiffEq (hybrid extension), DataStructures (priority queues), Distributions (marks), StableRNGs or a counter-based random generator (reproducible tests/streams), BenchmarkTools. Use standard Julia libraries where sufficient. Pin a working environment and avoid promising compatibility with untested versions.

## 7. Explicit randomness and counterfactual semantics

Represent the output as $X(\cdot)=\Phi(\theta,x_0,U)$, with $U$ a parameter-independent collection of base random variables. Use keys such as `(replicate, kind, semantic_channel_id, firing_index)` for RTC or `(replicate, individual_id, episode_id, cause_id, mark_kind)` for labelled thresholds. Birth identities may derive from a semantic birth channel and firing index; across structurally different models no canonical identity correspondence is guaranteed. Use explicit shared-key maps for corresponding reactions or people. Use stable deterministic key encoding and a well-defined random generator; avoid Julia's process-dependent generic hash as a persistent seed protocol. A stream abstraction should permit both lazy generation and replay from recorded draws. Never allow logging/saving or iteration order to consume the simulation's random stream.

For parameter-dependent durations, a shared uniform $U$ and scenario-specific quantile $F_\theta^{-1}(U)$ preserve the correct marginal laws while providing a specified rank-preserving coupling. Holding the realised duration constant instead defines a different intervention interpretation. Likewise, independently generated cause clocks and a total-exit clock with mark are valid but different couplings; make this a deliberate API choice.

### 7.1 Counterfactual comparisons and sensitivity

For interventions $\theta_0,\theta_1$ with specified shared random variables, estimate the difference in a functional $f$ by

$$\widehat\Delta=M^{-1}\sum_{m=1}^M[f(\Phi(\theta_1,U_m))-f(\Phi(\theta_0,U_m))].$$

Its variance is $(\operatorname{Var}f_1+\operatorname{Var}f_0-2\operatorname{Cov}(f_1,f_0))/M$. Common randomness helps if covariance is positive, but can hurt if negative. Compare against independently simulated pairs with equal cost. For finite differences use $[f(\Phi(\theta+\epsilon,U))-f(\Phi(\theta,U))]/\epsilon$ and evaluate bias versus variance for several step sizes. Consider split coupling with common propensity $\min(a_j(x),a_j(y))$ and residual intensities for each process [R12] as a competing design. This differs from shared Poisson time-change coupling. Do not assume monotone infection counts under interventions in feedback systems.

Retrospective counterfactuals require posterior draws of latent variables conditioned on observed historical data, not merely unconditional simulations with common seeds [R4]. Counterfactual claims also rely on the chosen structural coupling; observed marginal models do not generally identify the joint distribution of potential outcomes. Event-order switches make naive pathwise automatic differentiation inappropriate for general jump trajectories. Parameter-independent base randomness is helpful for inference, but does not guarantee smooth posterior geometry or straightforward HMC.

### 7.2 Optional likelihood and inference support

For a fully observed ordinary jump path on $[0,T]$, with event times $t_k$ and reaction identities $j_k$, the log likelihood (conditional on initial state, and omitting observation-model terms) is

$$\ell(\theta)=\sum_k \log a_{j_k}(X(t_k-),t_k;\theta)-\sum_j\int_0^T a_j(X(s-),s;\theta)\,ds.$$

When only the net state jumps are observed and multiple reactions share the same change, sum their compatible propensities rather than using a guessed reaction identity. For scheduled or non-Markovian events include the appropriate density, mass, survival and censoring factors, not the finite-rate CTMC formula. Track integrated intensities and event marks for verification and inference. Use a separate observation model for line-list cases or aggregated counts. Threshold-based augmentation can support ABC, SMC or bespoke MCMC, but inference algorithms are not required for the core release.

## 8. Dynamic survival analysis extension

A compelling application is automatic generation of survival representations for general compartmental models. Under density-dependent scaling $a_j^{(N)}(Nx,t)/N\to\alpha_j(x,t)$ and suitable regularity/initial conditions, the population fractions converge to a deterministic mean-field limit [R17]:

$$\dot x=\sum_j\nu_j\alpha_j(x,t).$$

If the compartment $i$ is a single-individual source with hazard $h_j(x(t),t)$, a tagged individual's residence survival in the deterministic hazard environment is

$$G_i(t\mid b)=\exp\left[-\int_b^t\sum_{j\in J_i}h_j(x(s),s)\,ds\right],$$

and the cause-specific exit density is

$$f_{ij}(t\mid b)=h_j(x(t),t)G_i(t\mid b).$$

Generate the total-exit hazard, cause-specific density, cumulative incidence $\int_b^t f_{ij}(s\mid b)ds$, and censoring probability. For an initially susceptible cohort with irreversible exit, $S(t)/S(0)$ corresponds to the probability of remaining in that compartment in the deterministic mean-field model. For SIRS or migration, occupancy includes later entrants and is not cohort survival. Track tagged cohorts or a separate survival equation. With non-exponential residence times, age-structured integral or transport equations may replace finite-dimensional ODEs; arbitrary age dependence cannot be recovered from a count-only reaction system. DSA [R15] provides relevant context.

**Important finite-population caveat:** an endogenous hazard depends on the epidemic, potentially including the tagged individual's event. The expression $\exp[-H(t)]$ evaluated on an arbitrary realised epidemic path is not automatically the tagged individual's conditional or marginal survival probability, and taking its naive expectation is not generally justified. Use a deterministic or suitably exogenous environment, a rigorously defined held-at-risk/cavity construction, or solve a joint augmented-state survival problem. The stochastic compensator identity remains valid with the at-risk indicator. A likelihood generator must specify the conditioning and sampling scheme, including epidemic ascertainment and censoring; do not equate count occupancies to survival automatically.

Possible discrete-time extension: if a hazard is held constant over an interval of width $\Delta$, total exit probability is $1-\exp(-h_i\Delta)$ and cause probability $h_j/h_i$ conditional on exit. This yields a discrete-time transition model with binomial/multinomial cohort updates under frozen hazards, **not** generally the exact sampled CTMC transition kernel because within-step feedback and multiple transitions are omitted. For exact finite-state sampling at grid times use the CTMC matrix exponential or event simulation. Keep discrete DSA derivations and approximations explicit. DSA compilation is a later research module rather than a condition for initial release.

## 9. Compositional modelling and formal verification

### 9.1 AlgebraicPetri integration

Open Petri nets and stratification provide compositional representations of epidemic models [R16, S6]. Consider importing a labelled open Petri net, assigning rate laws and individual-lift annotations, and composing before compilation. A research question is whether compilation commutes with composition:

$$\operatorname{compile}(P\circ Q)\simeq \operatorname{compose}(\operatorname{compile}(P),\operatorname{compile}(Q)).$$

Specify the equivalence relation: generator equality, projected distribution, labelled law or pathwise coupling. A composition can merge species or add competing exits and thus invalidate a static cohort optimisation; the naive composition of previously compiled specialised clocks may not be valid. A safe first result is preservation of summed channel generators for composition with shared species and consistent rate semantics. Preserve provenance IDs across composition, then rerun dependency and clock analysis. Stratification must preserve hazard normalisations and parameters; it is not merely cloning compartment names. Defer categorical claims until definitions and tests exist.

### 9.2 Lean 4 and symbolic checking

A useful formalisation roadmap, independent of the Julia implementation:

1. Define finite species/reaction sets, integer states with nonnegativity, stoichiometric updates, and nonnegative real rates on admissible states.
2. Define the generator as a finite sum. Prove that if $a_j(x)=x_i h_j(x)$ and each label in $i$ has the same transition effect, summing the labelled generator on functions of projected counts equals the count generator. This is an algebraic finite-sum theorem, an achievable first Lean target.
3. Prove that merging exit causes via total rate plus mark probabilities preserves cause-specific intensities, treating zero total hazard separately.
4. Prove generator equality for reaction splitting or merging only when update maps and observables match. Specify that coupling may change.
5. Formalise heap/episode invariants and the correctness of selecting the minimum physical event time under constant rates. Prove that every reachable event preserves nonnegative counts under feasibility assumptions.
6. Pursue memorylessness/order-statistic spacing and stochastic-process uniqueness/non-explosion separately. These require probability theory beyond the initial algebraic proof; don't claim a full mechanised stochastic theorem if only generator identities are proven.

Use Mathlib where appropriate and pin Lean/toolchain versions. Symbolics simplification is not a formal proof of a global domain identity; emit explicit assumptions and optionally generate small algebraic certificates checked independently. Do not claim that the compiled Julia code is verified by Lean unless there is an actual refinement proof linking the implementation to the formal semantics. The numeric root solver and floating-point behaviour require separate validation.

## 10. Verification and validation plan

Use a layered strategy. Deterministic unit tests and mathematical invariants are the primary CI gates. Exact probability calculations and independent simulator comparisons test distributional correctness. Benchmarks and methodological experiments are distinct from correctness tests. Do not rely on identical seed output from two different SSA implementations: same seed is not a specification of common random variables.

### 10.1 Deterministic compiler and scheduler tests

| Test | Required assertion |
|---|---|
| Reaction parsing | Stoichiometry, propensity, rate-law conventions and reaction identity match Catalyst's stochastic target |
| Rate factorisation | Guarded per-member rate times source count equals the original rate on admissible states, including boundary cases |
| Invalid models | Negative, non-finite, infeasible propensities and unsupported dynamics are rejected with actionable diagnostics |
| Dependency analysis | Cached rates and full recomputation agree at every event on an injected deterministic tape |
| Clocks | Disabled channel retains residual; re-enabled channel resumes accumulation, not a fresh draw |
| Threshold crossing | Integrated hazard at an event equals the threshold to documented numerical tolerance |
| Membership | One active episode per label; heap entries with obsolete episode tokens cannot fire |
| Competing causes | Exit cancels all other episode clocks; auxiliary counters update atomically |
| Re-entry | New threshold is based on new entry exposure, not the original entry time |
| Scheduled delays | Correct cancellation, completion, initial age, simultaneous event and zero-duration policies |
| Output | Right-continuity, endpoint behaviour, `saveat`, and event logs agree |
| Replay | Same tape and model yields identical results in supported deterministic execution mode |
| Threading | Replicate identity, not thread assignment, determines random draws |

Hand-worked RTC example: two independent immigration channels with rates 2 and 1, initial residuals 1 and 0.75. The first event occurs at 0.5 on channel 1; channel 2 has residual 0.25. If channel 1's next residual is 1, channel 2 fires at 0.75. Assert event times, counts, and residual budgets exactly to floating-point tolerance. Repeat with a state change that disables and later re-enables the second channel. Include scheduled parameter changes that occur before a candidate event. Test an initially inactive time-varying rate that becomes positive later.

### 10.2 Analytic stochastic tests

**Pure death.** For $A\to\varnothing$ at propensity $\mu A$, $A(t)\sim\operatorname{Binomial}(A_0,e^{-\mu t})$. Compare full PMFs for small $A_0$, mean and variance for larger populations, and individual lifetime survival.

**Immigration-death.** With $\varnothing\to A$ at rate $\lambda$ and $A\to\varnothing$ at rate $\mu A$, the transient distribution is the convolution of independent $\operatorname{Binomial}(A_0,e^{-\mu t})$ and $\operatorname{Poisson}[(\lambda/\mu)(1-e^{-\mu t})]$ variables. Stationary distribution is Poisson with mean $\lambda/\mu$. Test birth labels and cancellation at death.

**Competing constant exits.** For $S\to I$ at rate $\alpha S$ and $S\to V$ at rate $\nu S$, initial $n$ individuals lead to a multinomial distribution with probabilities $p_S=e^{-(\alpha+\nu)t}$, $p_I=\alpha(1-p_S)/(\alpha+\nu)$, and $p_V=\nu(1-p_S)/(\alpha+\nu)$. Include zero-hazard special cases. Test independent cause-specific clocks and total-exit plus marks separately.

**Nonhomogeneous Poisson.** With $\varnothing\to A$ at rate $a(t)=c t$ for $t\ge0$, $A(t)-A(0)\sim\operatorname{Poisson}(ct^2/2)$. The first event with injected threshold $Q$ occurs at $\sqrt{2Q/c}$. Test seasonal rate $a(t)=c[1+\epsilon\sin(\omega t)]$, $|\epsilon|\le1$, using analytic cumulative hazard $ct+c\epsilon[1-\cos(\omega t)]/\omega$.

**Non-Markovian survival.** For an isolated stage with Weibull duration use survival $\exp[-(t/\eta)^k]$ and compare initial-age residual survival $G(a+t)/G(a)$. Include a fixed deterministic duration and an atom-containing distribution to test tie handling. For independent competing durations verify the survival product and appropriate cause probabilities; separately test a specified correlated joint distribution against direct sampling.

**Conservation.** For a closed SIR/SEIR/SIS system check $S+E+I+R=N$ at every event (as appropriate). For general networks check all supplied or automatically derived linear invariants $c^\top\nu_j=0$. Include counters and joint creation/consumption to ensure no incorrect inference of conserved population.

### 10.3 Exact finite-state CTMC oracle

Build an independent state enumerator for small bounded networks. Enumerate reachable states using original stoichiometry and independently specified rate laws, not the compiler's specialised IR. Let $Q_{xy}=\sum_{j:x+\nu_j=y}a_j(x)$ for $y\ne x$, and $Q_{xx}=-\sum_{y\ne x}Q_{xy}$. With a row-vector initial distribution $p(0)$, $p(t)=p(0)e^{tQ}$. Use `LinearAlgebra.exp` on a small dense matrix or an independently validated uniformisation implementation. For uniformisation choose $q\ge\max_x(-Q_{xx})$ and $P=I+Q/q$; then $e^{tQ}=\sum_{k\ge0}e^{-qt}(qt)^kP^k/k!$. Use a Poisson-tail bound for truncation error. Self-events with no count change are not represented by off-diagonal terms; augment the state or test event counts separately when observable.

For SIR choose $N=5,10,20$, $I_0=1$, and several $\beta/\gamma$ ratios. Enumerate nonnegative $(S,I,R)$ summing to $N$. Compare joint state distributions over time, absorption probabilities and final-size distributions. Obtain final-size probabilities from the embedded absorbing chain: partition its transient/absorbing transition matrix and solve $(I-P_{TT})B=P_{TA}$ for absorption probabilities. Treat zero-exit states as absorbing; do not use an arbitrary large terminal time as an exact final-size oracle. Compare to the direct Sellke final-size reduction in Section 2.2.

For SIS with fixed $N$, infected count is a birth-death chain with birth rate $\beta i(N-i)/N$ and death rate $\gamma i$. Verify transient extinction probability, full infected-count PMF, and the fact that 0 is absorbing without importation. Add importation for an irreducible variant and check stationary probabilities against the birth-death product formula. For small SEIR and competing-vaccination models, use the same enumeration procedure.

### 10.4 Cross-backend comparisons and model bake-off

Use the following model suite with standard Catalyst DSL fixtures and documented independent reference implementations:

| Model | Compiled backends | Reference |
|---|---|---|
| Homogeneous SIR | RTC, static Sellke, final-size-only | Exact CTMC, JumpProcesses, absorption calculation |
| SEIR and Erlang stage chains | RTC, grouped, labelled | Exact small CTMC, JumpProcesses |
| SIS / SIRS | RTC, renewing group, labelled | Birth-death oracle (SIS), SSA |
| SEIR + vaccination + waning | RTC, competing groups | Small CTMC, SSA |
| Two-strain model | RTC, cause-specific and total-exit clocks | CTMC/SSA; per-cause incidence |
| Multigroup transmission | RTC, multiple shared hazards | SSA, explicit individual simulator |
| Host/vector population | RTC and grouped hybrid | SSA |
| Migration/metapopulation | RTC, episode-labelled | SSA, identity and movement invariants |
| Nonlinear incidence | RTC, factorised or guarded group clocks | SSA |
| Seasonal or piecewise rate | Time-dependent RTC, grouped | Analytic special cases and independent integration |
| Environmental PDMP | Hybrid | Analytic exogenous special case; independent reference simulation |
| Gamma/Weibull latent and infectious periods | Scheduled, individual | Direct independent agent simulation |
| High-order chemical reactions | RTC | Catalyst stochastic target, exact bounded examples |
| Zero-net and marked events | RTC | Event-count analytic laws or augmented reference |
| Rank-one frailty | Scalar weighted Sellke and per-person | Injected thresholds, independent per-person reference |
| Low-rank contacts | Shared vector clock and per-person | Identical labelled tapes and event-time agreement for exact factorisation |

The independent individual simulator should be conceptually simple, using direct individual hazard scans and a separate code path. Never call the candidate compiler to create the reference rates. For event-dependent disease progression, compare against an independently implemented integrated-hazard algorithm, not a simulator that freezes hazards at entry.

### 10.5 Statistical validation procedure

For each primary model prespecify parameter sets, time points, event summaries and statistical accuracy. Run independent replicates for comparison of marginals; use paired tapes only when explicitly testing a common representation. For a probability $p$ estimated from $M$ runs, Monte Carlo SE is $\sqrt{p(1-p)/M}$. For two independent estimates use the variance of their difference. Use exact binomial intervals or appropriately pooled multinomial cells for rare states; report confidence intervals for errors. A starting experiment of 20,000 replicates gives worst-case SE about 0.00354 for a single probability, not a universal guarantee of detecting errors of that size. Choose $M$ by power/error requirements. A small preselected suite can run in CI; extensive stochastic tests run in a separate reproducible validation job.

Prespecify tolerances and multiplicity handling (e.g. Holm correction for a modest suite of primary goodness-of-fit tests); do not require hundreds of uncorrected 5% tests to pass. Better, define practically meaningful equivalence bounds and demonstrate that error intervals are sufficiently narrow. Do not interpret a nonsignificant test as proof of equivalence. Record actual distributions, total variation estimates with sampling uncertainty, moments, event-specific cumulative incidence, and extinction/final-size probabilities. Re-run anomalous tests with additional independent replicates and inspect deterministic traces. Report failures; don't tune parameters to obtain a passing result.

### 10.6 Coupling and metamorphic tests

- Same parameters and same complete tape under the same backend: same event history, independent of logging or storage options.
- Reordering reactions with stable semantic IDs and a fixed tie policy: preserves the declared RTC coupling up to floating-point differences; verify explicitly.
- Split/merge two reaction channels with identical update maps: count law unchanged when marks are not observed; shared-channel identity coupling need not be preserved.
- Relabel species or individuals consistently: preserve projected count distributions and appropriately mapped tapes.
- Multiply all autonomous rates by $c>0$: the same RTC tape produces the same reaction sequence with event times divided by $c$ if there are no calendar-time inputs/delays.
- Set one competing rate to zero: remaining cause law reduces to single-exit model without invalid marks or thresholds.
- Add an unused parameter: no change to rates or tape keys.
- Reuse labelled rank-one thresholds between scalar and individual implementations: identical paths up to numerical tolerance, given identical tie policy and progression marks.
- Compare variance of paired intervention differences across independent simulation, shared Poisson, individual Sellke and split coupling. Report empirical covariance and variance ratios; no mandatory variance reduction in arbitrary scenarios.

### 10.7 Numerical and robustness tests

Use time-varying hazards with known integrals to measure event-time error. Test tolerance refinement for numerical quadrature and continuous environmental models. Include very large rates, very small rates, nearly coincident events, long simulations with many renewals, empty groups, time horizon zero, disabled/re-enabled channels, extremely small exponential residuals, and overflow/underflow risks. Record solver termination reasons, not only returned trajectories. Include deliberately invalid rate expressions, missing parameters, unsupported metadata, negative counts and potentially explosive birth processes. A finite `maxevents` termination is not proof of an explosion; classify it as a resource guard and expose the last valid state.

## 11. Benchmark and research experiment design

Benchmark model compilation latency, first-run Julia compilation overhead, warmed simulation wall time, events per second, allocations, peak resident memory, and total cost of a paired intervention estimator at a specified Monte Carlo precision. Compare Catalyst/JumpProcesses Direct, NRM and appropriate rejection/composition algorithms, reference RTC, optimised RTC, static threshold, grouped and labelled approaches. Use matched model semantics and output/storage settings. Report random stream generation overhead separately if useful.

Suggested scales: SIR population $N=10^2,10^3,10^4,10^5,10^6$ where feasible; group counts $K=2,10,50,100$ with sparse versus dense mixing; varying reaction channel count and sparsity; rare outbreaks versus large outbreaks; one-off versus amortised repeated simulations; constant versus time-varying hazards; low-rank $R=1,2,5,10$ versus full rank. Record actual event counts, hardware, Julia and package versions, number of threads and random seeds. Benchmark stochastic simulation on CPU first; avoid GPU development until there is evidence of a useful ensemble workload.

Research questions:

1. How often do realistic Catalyst compartmental networks admit static or renewing shared-hazard compilation? Build a corpus of annotated fixtures and measure classification coverage, with no silent fallback.
2. Which optimisation delivers measurable benefits: lazy order statistics, scheduled progression, dependency updates, grouping, or low rank? Perform ablation experiments.
3. When are individual-level Sellke couplings more efficient for estimating intervention effects than common reaction-level RTC or split coupling? Examine parameter changes, vaccination, seasonal interventions and structural changes; report when coupling worsens variance.
4. Can the compiler automatically produce correct cohort survival components for recurrent and multi-stage epidemics? Compare to manually derived equations and finite-population simulations across increasing $N$.
5. What are the limits of the compositional semantics? Construct examples where composition adds an exit and invalidates a specialised clock; compare compiling before and after composition at each equivalence level.

## 12. Delivery roadmap and acceptance criteria

### Milestone 0 — Reproducible technical spike

- Inspect installed Catalyst and JumpProcesses APIs, including stochastic propensity functions, flattening, variable mappings, `only_use_rate` and combinatorial conventions.
- Create a pinned Julia environment; choose package name and licence; write a short architecture decision record.
- Demonstrate extraction of reactions and rate functions for SIR, a custom full-rate reaction and a high-order mass-action reaction.
- Record unsupported features and dependency constraints. Review [R10, R11] and search for overlapping software.

**Exit gate:** independently checked propensities agree with upstream stochastic semantics on a grid of valid integer states. No simulator work should hide a failed adapter.

### Milestone 1 — Universal Markovian reaction-clock compiler

Implement canonical IR, validation, full-scan RTC solver, deterministic injected randomness, event ledger and basic trajectory query. Restrict to autonomous pure jump networks; reject unsupported callbacks/continuous state explicitly. Implement exact finite-state tests and JumpProcesses comparisons.

**Exit gate:** analytic and exact CTMC tests pass with prespecified precision, event invariants hold, documented examples run in clean CI. The library can already generate a useful explicit RTC representation for generic valid Catalyst networks.

### Milestone 2 — Classical and grouped Sellke specialisation

Implement net stoichiometry analysis, guarded factorisation, source/exit graph, equivalence report, static groups, lazy gaps and the classical final-size algorithm. Then add renewing groups and competing risks. Include explicit labelled threshold backend for reference and cancellation tests.

**Exit gate:** all supported models match count laws of RTC and independent references; forced unsupported modes fail; selected coupling contract is tested; memory scaling of count-only static groups is demonstrated.

### Milestone 3 — Hybrid and non-Markovian models

Support piecewise external rates first, then smooth time-varying hazards, environmental ODE coupling, and explicit duration annotations. Document initial history and delay semantics. Add quadrature/root-finding convergence and deterministic event-order tests. Treat changes to the underlying stochastic model as opt-in.

**Exit gate:** known cumulative hazards and duration distributions are recovered; mixed event scheduling is consistent; unsupported Catalyst features remain explicitly rejected.

### Milestone 4 — Randomness, inference and performance

Stable key streams, cross-scenario maps, replay, common-randomness estimator examples, sparse dependencies and prioritised event selection. Benchmark against established algorithms. Optional jump-path likelihood interface.

**Exit gate:** coupling invariants and replay hold; performance report includes cases with no improvement; no unsupported counterfactual interpretation is claimed.

### Milestone 5 — Research extensions

Low-rank/geometric hazards, DSA generation, AlgebraicPetri integration and Lean proofs. Establish a distinct experimental module for methods not yet validated. Investigate symbolic discovery of exact separable hazards and correctness of structural composition.

**Exit gate:** each extension has a mathematical contract, reference implementation, independent validation and a clearly scoped novelty statement.

### Required final repository artefacts

- Working Julia package, Project/compat metadata, reproducible validation/benchmark environment, CI configuration and a versioned user-facing API.
- A README with complete runnable examples for SIR, SEIR, SIS/SIRS, competing vaccination, multigroup and generic non-epidemic reaction networks.
- `docs/src/theory.md` with derivations, assumptions and explicit equivalence levels; `docs/src/limitations.md` with unsupported features and fallback behaviour.
- Compiler reports for all example models, exact-oracle test code, raw benchmark data, and scripts generating plots/tables.
- A machine-readable validation report listing package versions, commands run, passed/failed tests, stochastic error intervals, numerical tolerances, and unresolved issues.
- A short related-work/novelty assessment identifying overlap with JumpProcesses and the recent Sellke/non-Markovian literature; no claims of first-of-kind status without supporting evidence.

**Definition of done for the first release:** compile a documented subset of ordinary autonomous Catalyst stochastic reaction networks to RTC, automatically recognise and compile classical and renewing exchangeable epidemic structures, expose explicit latent randomness and a useful analysis report, and establish generator/distribution correctness with reproducible independent tests. Do not make non-Markovian, low-rank, DSA, or categorical research extensions blockers for the first release.

## 13. Bibliography and prior art

The following DOI links were checked against indexed bibliographic or publisher records during preparation. This is a targeted literature review rather than an exhaustive systematic search. For the two 2026 papers, use the DOI to retrieve the latest available version and verify the full bibliographic metadata before citing in a manuscript; R10 is a preprint. The proposal's algorithms, compiler architecture and proof obligations are synthesis, not claims that all of these features already exist in the cited works.

| ID | Reference and persistent link | Relevance |
|---|---|---|
| R1 | Sellke, T. (1983). On the asymptotic distribution of the size of a stochastic epidemic. *Journal of Applied Probability*, 20(2), 390–394. [doi:10.2307/3213811](https://doi.org/10.2307/3213811) | Original Sellke construction and final-size analysis. |
| R2 | Ball, F. & Clancy, D. (1993). The final size and severity of a generalised stochastic multitype epidemic model. *Advances in Applied Probability*, 25(4). [doi:10.2307/1427788](https://doi.org/10.2307/1427788) | Multitype epidemic final size. |
| R3 | House, T. (2014). Non-Markovian stochastic epidemics in extremely heterogeneous populations. *Mathematical Modelling of Natural Phenomena*, 9(2). [doi:10.1051/mmnp/20149210](https://doi.org/10.1051/mmnp/20149210); [arXiv:1403.2878](https://arxiv.org/abs/1403.2878) | Generalised Sellke construction for heterogeneous populations. |
| R4 | *Constructing the effect of alternative intervention strategies on historic epidemics* (2008). *Journal of the Royal Society Interface*. [doi:10.1098/rsif.2008.0030](https://doi.org/10.1098/rsif.2008.0030); [open article](https://pmc.ncbi.nlm.nih.gov/articles/PMC3227033/) | Latent-variable linkage between historical and alternative epidemics. |
| R5 | Anderson, D. F. & Kurtz, T. G. (2011). Continuous time Markov chain models for chemical reaction networks. In *Design and Analysis of Biomolecular Circuits*. Springer. [doi:10.1007/978-1-4419-6766-4_1](https://doi.org/10.1007/978-1-4419-6766-4_1) | RTC, generator and reaction-network theory. |
| R6 | Gillespie, D. T. (1977). Exact stochastic simulation of coupled chemical reactions. *Journal of Physical Chemistry*, 81, 2340–2361. [doi:10.1021/j100540a008](https://doi.org/10.1021/j100540a008) | Standard SSA reference. |
| R7 | Gibson, M. A. & Bruck, J. (2000). Efficient exact stochastic simulation of chemical systems with many species and many channels. *Journal of Physical Chemistry A*, 104, 1876–1889. [doi:10.1021/jp993732q](https://doi.org/10.1021/jp993732q) | Next reaction method, dependency graphs and event scheduling. |
| R8 | Anderson, D. F. (2007). A modified next reaction method for simulating chemical systems with time dependent propensities and delays. *Journal of Chemical Physics*, 127, 214107. [doi:10.1063/1.2799998](https://doi.org/10.1063/1.2799998); [arXiv:0708.0370](https://arxiv.org/abs/0708.0370) | Internal clocks, variable rates and delays. |
| R9 | Loman, T. E. et al. (2023). Catalyst: Fast and flexible modeling of reaction networks. *PLOS Computational Biology*, 19, e1011530. [doi:10.1371/journal.pcbi.1011530](https://doi.org/10.1371/journal.pcbi.1011530) | Catalyst design and stochastic simulation. |
| R10 | *Efficient stochastic epidemic simulation via the Sellke construction* (2026). medRxiv preprint, posted July 2026. [doi:10.64898/2026.07.16.26358219](https://doi.org/10.64898/2026.07.16.26358219) | Recent event-driven Sellke simulation and counterfactual analysis; important novelty comparison. |
| R11 | *Simulation and inference methods for non-Markovian stochastic reaction networks* (2026). *PLOS Computational Biology*, 22(8), e1014687. [doi:10.1371/journal.pcbi.1014687](https://doi.org/10.1371/journal.pcbi.1014687) | Non-Markovian extensions to next reaction and tau-leaping methods. |
| R12 | Anderson, D. F. (2012). An efficient finite difference method for parameter sensitivities of continuous time Markov chains. *SIAM Journal on Numerical Analysis*. [doi:10.1137/110849079](https://doi.org/10.1137/110849079) | Coupled CTMCs and sensitivity estimation. |
| R13 | House, T., Ross, J. V. & Sirl, D. (2013). How big is an outbreak likely to be? Methods for epidemic final-size calculation. *Proceedings of the Royal Society A*, 469, 20120436. [doi:10.1098/rspa.2012.0436](https://doi.org/10.1098/rspa.2012.0436) | Exact final-size methods and reference calculations. |
| R14 | Ball, F. (2026). The final outcome of SIR epidemics with infectivity profiles. *Journal of Applied Probability*. [doi:10.1017/jpr.2026.10085](https://doi.org/10.1017/jpr.2026.10085) | Modern treatment of individual infectivity profiles and final outcome. |
| R15 | Di Lauro, F., KhudaBukhsh, W. R., Kiss, I. Z., Kenah, E., Jensen, M. & Rempała, G. A. (2022). Dynamic survival analysis for non-Markovian epidemic models. *Journal of the Royal Society Interface*, 19, 20220124. [doi:10.1098/rsif.2022.0124](https://doi.org/10.1098/rsif.2022.0124) | Sellke, mean-field limits and survival analysis. |
| R16 | Libkind, S. et al. (2022). An algebraic framework for structured epidemic modelling. *Philosophical Transactions of the Royal Society A*. [doi:10.1098/rsta.2021.0309](https://doi.org/10.1098/rsta.2021.0309) | Compositional and stratified Petri-net epidemic modelling. |
| R17 | Kurtz, T. G. (1970). Solutions of ordinary differential equations as limits of pure jump Markov processes. *Journal of Applied Probability*, 7(1), 49–58. [doi:10.1017/S0021900200026929](https://doi.org/10.1017/S0021900200026929) | Fluid limits underpinning mean-field survival representations. |
| R18 | Kurtz, T. G. (1978). Strong approximation theorems for density dependent Markov chains. *Stochastic Processes and their Applications*. [doi:10.1016/0304-4149(78)90020-0](https://doi.org/10.1016/0304-4149%2878%2990020-0) | Scaling and strong approximations for population models. |
| R19 | Loman et al. (2023). Catalyst paper benchmark and figure scripts. [doi:10.5281/zenodo.8364792](https://doi.org/10.5281/zenodo.8364792) | Existing reproducible benchmark assets for the Catalyst ecosystem. |

### Software documentation and repositories

Software documentation is version-sensitive; capture the exact versions and commit identifiers used by the implementation agent.

| ID | Resource |
|---|---|
| S1 | [Catalyst stable documentation](https://docs.sciml.ai/Catalyst/stable/) and [GitHub repository](https://github.com/SciML/Catalyst.jl) |
| S2 | [Catalyst core API, including stochastic rate laws](https://docs.sciml.ai/Catalyst/stable/api/core_api/) |
| S3 | [Catalyst mathematical models](https://docs.sciml.ai/Catalyst/stable/introduction_to_catalyst/math_models_intro/) and [introduction](https://docs.sciml.ai/Catalyst/stable/introduction_to_catalyst/introduction_to_catalyst/) |
| S4 | [JumpProcesses jump types and aggregators](https://docs.sciml.ai/JumpProcesses/stable/jump_types/) and [repository](https://github.com/SciML/JumpProcesses.jl) |
| S5 | [Symbolics documentation](https://symbolics.juliasymbolics.org/stable/), [ModelingToolkit](https://docs.sciml.ai/ModelingToolkit/stable/) and [OrdinaryDiffEq repository](https://github.com/SciML/OrdinaryDiffEq.jl) |
| S6 | [AlgebraicPetri.jl](https://github.com/AlgebraicJulia/AlgebraicPetri.jl) and [documentation](https://algebraicjulia.github.io/AlgebraicPetri.jl/dev/) |
| S7 | [DiscreteDynamicSurvivalAnalysis.jl](https://github.com/epirecipes/DiscreteDynamicSurvivalAnalysis.jl), potential integration target; not inspected in detail for this specification |
| S8 | [Catalyst paper benchmark repository](https://github.com/SciML/Catalyst_PLOS_COMPBIO_2023) |

## 14. Final guidance to the agent

The most important decision is the semantic split between general RTC and specialised Sellke. General RTC gives a robust reference for any supported stochastic reaction network; the compiler earns its value by discovering individual and grouped survival structure and preserving explicit, user-chosen random-variable semantics. Start with mathematical equivalence and correctness. A fast but incorrectly coupled simulator is not a valid solution, and a count-equivalent individual lift must never be represented as an identified biological counterfactual model.

This document is a proposed implementation and research plan. The code examples are untested API sketches, the package name is provisional, and the recent literature has not been subjected to an exhaustive full-text novelty review. The first action is to establish the working Catalyst adapter and independent reference tests, then incrementally implement and validate each optimisation.
