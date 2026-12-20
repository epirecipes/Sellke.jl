# Audit of ADR-009, ADR-010 and Vignette 30

**Verdict — the additions are not ready for an unconditional exactness or lineage-replay guarantee.** I found reproducible failures affecting stochastic trajectories, numerical inversion, donor attribution, pedigree reconstruction and stratified lineage metadata.

I audited commit `023aa3790d51576400976a2d2605889e924aa6d5` against `5e70658`, restricting repository inspection to the nine requested files. I ran isolated Julia 1.13.4 reproductions using the inspected definitions and installed dependencies. No repository files were modified.

| File | Verdict |
|---|---|
| `src/marked_events.jl` | Critical, High, Medium, Low |
| `src/solvers/marked_individual.jl` | Critical, High, Medium |
| `src/experimental.jl` | **CLEAN** |
| `src/noise.jl` | Medium, Low |
| `src/metadata.jl` | High, Medium |
| `src/dsl.jl` | High, Medium |
| `src/solvers/individual.jl` | High |
| `src/stratify.jl` | High |
| `vignettes/30_marked_populations_and_remaster_lineages.qmd` | High, Medium |

Severity reflects the impact of a failure on simulation results or the advertised mathematical contract.

---

# 1. Integrated hazards and numerical inversion

## Mathematical baseline — correct in exact arithmetic

**`src/marked_events.jl:378–444`**

Writing \(a=b-r\), \(x=z-\theta(t_0)\), and \(u=t-t_0\), the segment integral is

\[
\begin{aligned}
H(u)
&=au+\frac{1}{2w}\int_0^u(x-vs)^2\,ds\\
&=au+\frac{u}{2w}
 \left[\left(x-\frac{vu}{2}\right)^2+\frac{(vu)^2}{12}\right].
\end{aligned}
\]

The completed-square implementation is algebraically correct and avoids the obvious cancellation in the expanded quadratic integral.

For \(v\ne0\), setting \(y=vu-x\), \(y_0=-x\) gives

\[
y^3+6way=y_0^3+6way_0+6wvH.
\]

The depressed cubic, signed Cardano construction and Newton derivative are correct in exact arithmetic, including negative slopes. The failures below arise from floating-point evaluation and termination.

### F01 — Critical — Inversion can return a grossly incorrect successful root

**`src/marked_events.jl:393–444`**

The absolute residual tolerance, minimum bracket tolerance and unconditional twelve-iteration termination can individually invalidate the inverse.

I reproduced the following calls to `_invert_quad_ramp_seg(L,x,v,bm_r,w,target)`.

| Input `(L,x,v,bm_r,w,target)` | Returned offset | Correct offset, approximately |
|---|---:|---:|
| `(1,1,1e-20,0,1,1e-16)` | `0.0` | `2e-16` |
| `(1,1,1e-20,1,1,1e-16)` | `0.0` | `6.667e-17` |
| `(1,1,1,1,1e-15,0.1)` | `2.220446049e-16` | `2e-16` |
| `(1,1,1,0,1e-310,0.1)` | `0.000244140625` | `2e-311` |

In the third case the returned time integrates to `0.11102230246251583`, an **11% hazard error**.

In the fourth case the returned time integrates to approximately \(1.22\times10^{306}\) for a target of \(0.1\).

The causes are identifiable.

- Line 422 loses significant digits in `(y+x)/v`.
- Line 426 permits residuals exceeding the entire target when the target is small.
- Line 435 accepts a bracket of width approximately \(1.42\times10^{-14}\) even when the root is much smaller.
- Lines 427–443 return success after twelve iterations regardless of convergence.

**Fix.** Nondimensionalize the inversion, use a local linear estimate when the cubic reconstruction is ill-conditioned, enforce a target-relative residual or representable-time bracket, and continue safeguarded refinement until a verified convergence condition holds.

### F02 — Critical — Intermediate overflow produces false misses and NaN event times

**`src/marked_events.jl:379–389,397–422`**

For \(x=10^{154}\), \(w=10^{308}\), \(v=a=0\), and \(L=1\),

\[
H(1)=\frac{10^{308}}{2\times10^{308}}=0.5.
\]

The implementation evaluates `2.0*w` as `Inf`.

```julia
_invert_quad_ramp_seg(1., 1e154, 0., 0., 1e308, 0.1)
# (false, 0.0)
```

The correct result is a hit at approximately `0.2`.

A second reproduction is

```julia
_invert_quad_ramp_seg(1., 1., 1., 1., 1e308, 0.1)
# (true, NaN)
```

Here `6*w` overflows and contaminates the cubic coefficients. `hypot` cannot repair already-overflowed arguments.

Conversely, `w=1e-310`, `x=v=0`, `a=1` produces `Inf*0` in the integral even though the mathematical answer is simply \(u\).

**Fix.** Use exponent-scaled products and ratios for the integral, rate and cubic coefficients. Fall back to a scaled monotone inversion whenever the analytic candidate is nonfinite. Never return `(true, NaN)`.

### F03 — High — Knot subtraction can miss an exact endpoint crossing

**`src/marked_events.jl:495–543`**

```julia
opt = PiecewiseLinearOptimum(0.:4., zeros(5))
h = QuadraticRampHazard(b=0.05, r=0., w=1., optimum=opt)

hazard_integral(h, 0., 0., 4., nothing)
# 0.2

invert_hazard(h, 0., 0., 4., 0.2, nothing)
# (false, 0.2)
```

The true segment integrals are all `0.05`, and multiplication by four is exact for this represented rate.

Repeated subtraction instead gives

```julia
0.2 - 0.05 - 0.05 - 0.05
# 0.05000000000000002
```

The final segment therefore incorrectly fails its crossing test.

**Fix.** Compare the target against consistently accumulated cumulative hazard at each boundary. Compute the within-segment residual from that cumulative value, with a small rounding-aware endpoint correction.

### F04 — High — Generic inversion returns the wrong end of a hazard plateau

**`src/marked_events.jl:560–572`**  
**`src/solvers/marked_individual.jl:289–306,622–623,830–863`**

A cumulative hazard uses the generalized inverse

\[
T=\inf\{t:H(t)\ge E\}.
\]

Consider

```julia
h = (z, a, b, env) -> min(b, 1.) - min(a, 1.)
invert_hazard(h, 0., 0., 2., 1., nothing)
# (true, 2.0)
```

The crossing occurs at `1.0`. Line 567 returns `t1` because the total equals the target.

This also breaks solver equivalence. With founder 1, default noise, hazard

```julia
(z,a,b,e) -> 1.602561400444967 * (min(b,1.) - min(a,1.))
```

and a no-op action at `1.0` with `invalidates=:none`, I obtained

| Solver | Intrinsic death |
|---|---:|
| Scan | `1.0` |
| Heap | `2.0` |

**Fix.** Implement a leftmost-crossing search maintaining \(H(l)<E\le H(r)\). An arbitrary zero from Brent is insufficient on non-strictly increasing cumulative hazards.

### F05 — Medium — Environment overrides bypass finite-parameter validation

**`src/marked_events.jl:462–487,714–722`**  
**`src/solvers/marked_individual.jl:774–802`**

The constructor checks finite parameters, but `_resolve_quad_params` only checks inequalities.

An environment containing

```julia
(
    optimum = ramp_hold_optimum(speed=1.),
    b = 3.,
    r = 0.,
    w = Inf,
)
```

passes `supports` when the hazard uses `optimum=nothing`.

Using founder 1 with mark `1`, birth rate `p.mark`, child mark `0`, and horizon `1`, the scan records a birth while the heap records no events. The nonfinite intrinsic candidate prevents the heap from selecting the valid birth.

**Fix.** Apply the constructor's complete finiteness and domain checks to every resolved epoch, validate the optimum type and reject nonfinite trait values.

---

# 2. Marked stochastic solvers

The correct clock updates over an interval without events are

\[
E_i^B\gets E_i^B-\int_t^{t'}b_i(s)\,ds,
\qquad
E_i^D\gets E_i^D-\int_t^{t'}h_i(s)\,ds,
\]

\[
C(t')=C(t)+\int_t^{t'}c(N(s),s)\,ds.
\]

A newly introduced or newborn individual receives a crowding threshold \(C(t_{\rm birth})+E_i^C\).

The implementations correctly use the pre-event population for ordinary piecewise-constant rates and correctly offset newborn crowding thresholds. The following cases violate those assumptions or their implementation.

### F06 — Critical — Time-dependent birth and crowding intensities are frozen

**`src/marked_events.jl:14–21,34–39,612–614`**  
**`src/solvers/marked_individual.jl:292–295,317–335,373–383,647–661,761–781,824–827`**

For a single founder, let

```julia
birth_rate = (p,s,t) -> 2t
clock_structure = GeneralClock()
tspan = (0.,1.)
```

The first exponential threshold under `SellkeNoise(1,1)` is `0.7413478623407801`.

The correct first birth time satisfies

\[
\int_0^T2s\,ds=T^2=0.7413478623407801,
\]

so \(T\approx0.8610\).

The scan evaluates `birth_rate` at zero, obtains zero and finishes without a birth.

The same problem affects both solvers for `crowding_rate=(s,t)->2t`. Founder 2 has crowding threshold `0.04265871520617123`, so it should die at approximately `0.20654`. Both solvers retain it.

`hazard_knots_fn` is stored but never consulted. A step birth rate changing from zero to two at `0.5` also fails when that knot is supplied.

**Fix.** Either implement integrated birth and crowding interfaces with inversion and breakpoint handling, or explicitly restrict the supported interface to rates constant between discrete events and actions. Remove unsupported exactness claims.

### F07 — Critical — Heap callbacks receive a fictitious empty population

**`src/marked_events.jl:164–176`**  
**`src/solvers/marked_individual.jl:293–294,480–482,645–662,982–986`**

The state contract says `individuals` contains living records. The heap substitutes `empty_indivs` for several callbacks.

A strictly separable birth model already fails.

```julia
birth_rate = (p,s,t) -> Float64(p.mark)
offspring_mark = (p,q,s,t,d) ->
    isempty(s.individuals) ? nothing : 0
```

With founder 1 of mark `1`, default noise and horizon `1`:

| Solver | Final population |
|---|---:|
| Scan | 2 |
| Heap | 1 |

A custom crowding callback `3length(s.individuals)` likewise kills the scan founder at `0.6811734713068834`, while the heap retains it.

**Fix.** Supply a valid living-population view to callbacks. Introduce a distinct lightweight callback interface if avoiding population materialization is necessary. Never represent a nonempty population with an empty `individuals` vector.

### F08 — High — Default separability silently accepts incompatible birth rates

**`src/marked_events.jl:16–21,648–649,698–710`**  
**`src/solvers/marked_individual.jl:615–620,714–734,987–995,1047–1056`**

```julia
birth_rate = (p,s,t) -> s.n_alive == 1 ? 2. : 0.
```

With one founder and horizon `1`, the population must stop growing immediately after its first birth.

I reproduced

| Solver | Final population |
|---|---:|
| Scan | 2 |
| Heap | 4 |

The heap retains the parent's old rate at line 991. Initial evaluation uses a full state, while subsequent evaluation can use the empty state described in F07.

This callback violates the stated `SeparableClock` assumption. The API problem is that separability is the default and `supports` certifies it without requiring an affirmative assertion from the caller.

**Fix.** Default arbitrary callbacks to `GeneralClock`, or require an explicit separable-rate wrapper or certification. Retain the efficient heap path for genuinely separable callbacks.

### F09 — High — Even separable constant-rate models can disagree on final counts

**`src/solvers/marked_individual.jl:331–335,375–383,618–620,790–802`**

The scan repeatedly subtracts consumed hazard. The heap retains absolute deadlines. These operations are mathematically equivalent but produce different floating-point results.

A minimal reproduction uses

```julia
initial_individuals = [founder_individual(i,1) for i in 1:2]
noise = SellkeNoise(1,29)
birth_rate = (p,s,t) -> Float64(p.mark)
offspring_mark = (p,q,s,t,d) -> 0
tspan = (0., 0.1917054951670151)
census_timing = :post_action
```

The founder deadlines are

```julia
a = 0.04131228977508504
b = 0.1917054951670151
a + (b-a)  # 0.19170549516701513
```

Consequently the second birth falls outside the scan horizon.

| Solver | Births | Final population |
|---|---:|---:|
| Scan | 1 | 3 |
| Heap | 2 | 4 |

**Fix.** Use identical epoch-reference arithmetic in both solvers for separable clocks. Define a common endpoint-crossing policy and test one-ULP perturbations around event horizons.

### F10 — High — Rounded event times can generate stochastic events on a zero-length interval

**`src/solvers/marked_individual.jl:317–335,347–365,618–620,780–802,989–994`**

With

```julia
tspan = (1e16, 1e16)
birth_rate = (p,s,t) -> p.mark
offspring_mark = (p,q,s,t,d) -> 0
```

and one founder of mark `1`, both solvers generated **five births**.

At this magnitude the floating-point spacing is `2.0`. Positive waiting times smaller than one round away when added to the current time.

The integrated birth hazard on this interval is exactly zero.

**Fix.** Test whether the residual can be consumed over the available interval before forming an absolute deadline. Distinguish already-exhausted thresholds from strictly positive waits rounded to zero.

### F11 — High — Crowding tie-breaking differs between the scan and heap

**`src/solvers/marked_individual.jl:64–78,317–328,780–788`**

For two founders with default noise,

```julia
tspan = (1e16, 1e16+4)
crowding_rate = LinearCrowdingRate(0.5)
birth_rate = (p,s,t) -> 0.
```

the initial crowding thresholds are approximately `2.04352` and `0.04266`. Both absolute candidate times round to `1e16`.

The scan compares rounded times and resolves the tie by lineage. The heap selects the smaller unrounded crowding threshold.

I obtained

| Solver | First death | Second death |
|---|---|---|
| Scan | Founder 1 at `1e16` | Founder 2 at `1e16` |
| Heap | Founder 2 at `1e16` | Founder 1 at `1e16+2` |

Moreover, `tie_tol` is accepted by both constructors at `src/marked_events.jl:55–82` but is never read by either solver.

**Fix.** Define one ordering using relative waiting times or a shared higher-precision time representation. Implement `tie_tol` consistently or reject nonzero values.

### F12 — High — Scheduled introductions can duplicate biological identities and noise streams

**`src/marked_events.jl:662–670`**  
**`src/solvers/marked_individual.jl:421–429,896–905`**

Initial founders are checked for duplicate IDs and keys. Introductions receive no equivalent check.

```julia
initial_individuals = [founder_individual(1,1)]
actions = [
    MarkedAction(0., c -> introduce!(c,1; founder_id=1);
                 can_introduce=true)
]
```

Both living records now have the same lineage key, identical birth and death thresholds, and identical derived child keys.

With birth rate `p.mark`, child mark `0`, and horizon `1`, both solvers produced four living records. `pedigree_summary` reconstructed only two individuals.

**Fix.** Maintain a persistent registry of all assigned biological IDs and lineage keys, including extinct individuals. Reject reuse before slot insertion.

### F13 — High — Historical census values have incorrect crowding clocks and mutable records

**`src/solvers/marked_individual.jl:122–135,233–245,351–383,664–676,804–827`**

For one founder with no births,

```julia
crowding_rate = LinearCrowdingRate(1.)
census_fn = s -> s.crowding_clock
saveat = 0.5
tspan = (0.,1.)
```

both solvers return

```julia
[0.0, 0.0, 1.0]
```

The correct result is `[0.0,0.5,1.0]`. Intermediate saves receive the clock at the previous event.

There is a second snapshot failure. With `census_fn=s->copy(s.individuals)` and a cull at `0.5`, the record saved at `0.0` subsequently has `alive=false`. The snapshot contains references to mutable solver records.

**Fix.** Evaluate \(C(t_{\rm save})\) without mutating the simulation clock. Make saved individual snapshots immutable or detach their mutable contents when they escape through census results.

### F14 — High — Extinction optimization suppresses valid scheduled actions

**`src/solvers/marked_individual.jl:272–287,745–759`**

Consider

```julia
environment = 0
census_fn = s -> s.environment

actions = [
    MarkedAction(0.5, c -> cull!(c, r -> true)),
    MarkedAction(0.75, c -> set_environment!(c,1))
]
```

The population is extinct after `0.5`. The second action cannot introduce individuals, so both solvers terminate early.

The final environmental census is `0`, although the scheduled value is `1`. The second action is also absent from the event log.

**Fix.** Skip stochastic searches during extinction while continuing to execute scheduled actions and emit censuses. Enforce the declared `can_introduce` contract when an action requests an introduction.

### F15 — High — Heap evaluates introduced individuals against transient tied-action environments

**`src/solvers/marked_individual.jl:388–449,712–739,865–945`**

```julia
environment = nothing
birth_rate = (p,s,t) -> p.mark == 0 ? 0. : s.environment

actions = [
    MarkedAction(0., c -> introduce!(c,1); can_introduce=true),
    MarkedAction(0., c -> set_environment!(c,0.))
]
```

Start with an existing founder of mark `0`.

The scan completes with two individuals. The heap throws `MethodError(Float64, (nothing,))`.

The inserted individual is evaluated before the remaining tied environmental action executes, even though the transient environment has zero duration.

**Fix.** Allocate introduced records and thresholds during the tied-action batch, then evaluate their rates and intrinsic deadlines once against the final environment.

### F16 — Medium — Post-action census can capture an intermediate simultaneous-event state

**`src/solvers/marked_individual.jl:445–448,513–515,945–948,1021–1023`**

Give founders 1 and 2 their respective first birth thresholds as constant birth rates, and give newborns zero rate.

Both first births then occur exactly at `1.0`.

With `census_timing=:post_action` and horizon `1.0`, both solvers produce

```julia
sol.n[end]             # 3
length(sol.individuals) # 4
```

The two birth events have post-event populations 3 and 4. The first event consumes the census timestamp permanently.

**Fix.** Define pre/post timing for the complete simultaneous-event batch. Emit the right-continuous census after all events at that timestamp have been resolved.

### F17 — Medium — Scalar `saveat` discards legitimate observation times

**`src/solvers/marked_individual.jl:38–55`**

```julia
tspan = (1e12, 1e12+2)
saveat = 0.25
```

The endpoint tolerance is approximately `1.0`. The implementation returns five timestamps instead of nine, omitting `+1`, `+1.25`, `+1.5` and `+1.75`.

**Fix.** Construct the grid in elapsed-time coordinates using integer indexing. Use an ULP-scale endpoint adjustment bounded relative to the requested spacing.

### F18 — Medium — Mutable environments break repeat-solve replay

**`src/solvers/marked_individual.jl:161–162,393–395,555–556,869–871`**

```julia
environment = [0]
census_fn = s -> s.environment[1]
actions = [MarkedAction(0.5, c -> (c.environment[1] += 1))]
```

Solving the same problem twice produced `[0,1]` and `[1,2]`.

The environment is shared by reference across solves, unlike founder marks.

**Fix.** Copy mutable problem environments at solve initialization, or require immutable environments and reject unsupported mutation.

### F19 — Medium — `LinearCrowdingRate` has inconsistent overflow handling

**`src/marked_events.jl:581–589`**  
**`src/solvers/marked_individual.jl:294,647–655`**

`LinearCrowdingRate(1e-310)` passes construction. With one founder, the rate overflows.

The scan throws a nonfinite-rate `DomainError`. The heap bypasses validation in its specialized branch and records a death at `0.0`.

**Fix.** Apply identical validation in both paths. For extreme valid \(K\), calculate waiting times using the scaled form \((T-C)K/N\).

### F20 — Medium — Compatibility reports overstate equivalence certification

**`src/marked_events.jl:653–654,698–722`**  
**`src/solvers/marked_individual.jl:1047–1066`**

```julia
prob = MarkedPopulationProblem(
    # ordinary valid arguments
    coupling_guarantee = :marginal_only,
)

supports(prob, MarkedHeapSolver(), :lineage_replay)
# SupportReport(true, String[])
```

The requested equivalence is checked only for membership in a list. It is never compared with the declared guarantee.

Additionally, founders with a future `birth_time` are treated as immediately living. A founder born at `5.0` can generate a birth at `0.7413478623407801` during `(0.,1.)`.

**Fix.** Implement an explicit equivalence compatibility matrix and validate founder temporal consistency and supported identity representations before solving.

---

# 3. Marked-rule and pedigree semantics

### F21 — Critical — `@marked_rules` accepts rules whose simulated stoichiometry differs from the declaration

**`src/dsl.jl:575–625`**  
**`src/marked_events.jl:798–845,936–969`**

The validator counts tagged removals and offspring but does not validate the complete reaction.

These declarations all pass rule construction.

```julia
@marked_rules begin
    1., X:p --> X
end
```

This has net stoichiometry zero. It is simulated as a death.

```julia
@marked_rules begin
    1., X:p --> X:p + X:p + X
end
```

This has net stoichiometry \(+2\). It is simulated as a single birth.

```julia
@marked_rules begin
    1., X:p + X:q --> X:p + X:q + X:p
end
```

This requires two reactants, but the solver can execute it with one founder.

**Fix.** Validate exact supported reaction shapes, including all untagged atoms, reactant multiplicity, retained parent identities, child multiplicity and parent-tag membership.

### F22 — High — Biparental rules can silently generate clonal offspring

**`src/marked_events.jl:806–810,929–934`**  
**`src/solvers/marked_individual.jl:137–143,481–505,985–1016`**

The constructor requires a callback, but the callback may return `nothing`.

```julia
mate_selector = (args...) -> nothing
offspring_mark = (p,q,s,t,d) -> 0
```

With a biparental rule, this generates offspring with `parent2_id === nothing`. The resulting pedigree is classified as clonal.

The solver also does not verify that a returned mate is living or belongs to the current population.

**Fix.** Preserve the biparental requirement in the problem. Treat absent mates as rejected birth opportunities and validate returned mates before creating a child. Define an explicit selfing policy.

### F23 — High — Culls are irrecoverable from the saved history

**`src/solvers/marked_individual.jl:399–439,875–915`**  
**`src/marked_events.jl:1004–1068,1257–1266`**

```julia
actions = [MarkedAction(0.5, c -> cull!(c, r -> true))]
```

Starting from one founder with zero stochastic rates, even with both `save_events=true` and `save_pedigree=true`:

```julia
pedigree_summary(sol).n_total
# 0
```

The correct total is one extinct founder.

The action event has no subject ID. Culled parents recoverable through descendants have no recorded death time, so their complete-tree tips are extended to the horizon. Historical extant-only queries can omit them before their actual cull.

**Fix.** Record one individual removal event per cull with its ID, parents, time and action cause. Merge these events into the pedigree death-time table.

### F24 — High — Reconstructed founders and introductions acquire incorrect birth times

**`src/marked_events.jl:1004–1053,1249–1266`**

The reconstruction sets

```julia
t0 = sol.t[1]
```

but the first observation need not be the simulation start.

For a founder dying at `1.602561400444967` with `saveat=[5.,10.]`, the reconstructed birth time is `5.0`, later than its death.

There is a separate introduction error. An introduced individual born at `1.0` that subsequently reproduces and dies is first reconstructed as a missing parent at `t0=0`. Lines 1040–1042 only replace its birth time if the recorded placeholder is *later* than the introduction.

The incorrect birth time therefore remains `0`.

**Fix.** Store actual simulation bounds and initial founder records independently of `saveat`. Treat explicit birth and introduction events as authoritative over inferred placeholders.

### F25 — High — Historical Newick queries silently rely on insufficient death information

**`src/marked_events.jl:1013–1028,1226–1235,1257–1266`**

With `save_pedigree=true` and `save_events=false`, consider a founder reproducing at `1`, dying at `3`, with a surviving descendant at final time `5`.

At `t_end=2`, both individuals should be extant.

The reconstructed founder has `death_time=Inf` and `alive=false`. Line 1265 therefore excludes it even at time `2`.

The default horizon also becomes incorrect for an empty observation grid. I reproduced an extant tree with zero-length tips because `saveat=[]` caused line 1249 to substitute the last birth time for the actual simulation end.

**Fix.** Persist simulation bounds and removal times independently of observation output. Reject historical extant queries when the required history is unavailable.

### F26 — High — Birth-time ordering is not a topological ordering

**`src/marked_events.jl:1070–1073,1129–1144,1317–1329`**

Consider this pedigree.

| ID | Parent | Birth | Final status |
|---:|---:|---:|---|
| 1 | — | 0 | Dead |
| 3 | 1 | 1 | Dead |
| 2 | 3 | 1 | Alive |

Sorting by `(birth_time,id)` produces `[1,2,3]`.

The depth calculation reads node 3's uninitialized depth while processing node 2. The reverse extant-propagation loop visits node 3 before learning that node 2 survives.

I reproduced

```julia
pedigree_summary(sol).max_depth
# 1, expected 2

to_newick(sol; extant_only=true)
# "();"
```

I also reproduced this using generated lineage keys and births whose waiting times round to the same timestamp.

**Fix.** Perform an actual topological sort of the pedigree DAG. Use its forward order for depth, reverse order for extant propagation, and explicitly detect cycles.

### F27 — Medium — Selfing contradicts the documented parent-contribution count

**`src/marked_events.jl:1076–1094,1145–1156`**

For a single accepted selfed child,

```julia
parent1_id == parent2_id
```

the pedigree contains two parental contributions. Line 1090 suppresses the second.

I reproduced

```julia
n_biparental_births == 1
sum(values(offspring_counts(sol))) == 1
mean_offspring == 0.5
```

The documented contribution interpretation gives two and `1.0`, respectively.

**Fix.** Count both parental contributions, or explicitly define this statistic as distinct offspring per parent and provide a separate parental-edge count.

### F28 — Medium — Deep extant trees overflow the Julia stack

**`src/marked_events.jl:1162–1218,1344–1389`**

An extant clonal chain of 100,000 individuals, where each individual produces the next and remains alive, caused `StackOverflowError` in the recursive extant exporter.

Unary extinct chains are collapsed iteratively, but chains with continuing living parents recurse once per generation.

**Fix.** Replace recursive subtree emission with an explicit traversal stack containing node, child position, incoming time and closing-branch information.

### F29 — Low — Tracked introduction paths disagree with their lineage keys

**`src/solvers/marked_individual.jl:168–170,422–425,561–563,897–900`**

```julia
introduce!(ctx, 0; founder_id=3)
```

At introduction ordinal one, the stored lineage path is `(3,[1])`, while the key is `founder_lineage_key(3)`.

The path describes the first child of founder 3. Its corresponding key would be `child_lineage_key(founder_lineage_key(3),1)`.

Additionally, `founder_individual(UInt64(1)<<63,1)` is accepted, but enabling `track_lineage_paths` throws `InexactError` when converting the founder index to `Int`.

**Fix.** Store explicitly numbered introduced founders as `(fid,Int[])`. Use an index representation capable of carrying the supported founder domain.

---

# 4. Noise, lineage keys and Philox separation

### F30 — Medium — The claimed collision bound is mathematically incorrect

**`src/noise.jl:473–479,500–514`**  
**`src/solvers/marked_individual.jl:7–15`**

The documentation states a collision risk below \(2^{-128}\).

Even under ideal independent uniform 128-bit output, the probability of at least one collision among \(n\) derived keys is approximately

\[
1-\exp\left(-\frac{n(n-1)}{2^{129}}\right).
\]

At \(n=10^7\), this is approximately \(1.47\times10^{-25}\), substantially larger than \(2^{-128}\).

There is also a small distributional bias from mapping high word zero to one. With \(m=2^{64}\), the idealized pairwise collision probability after that remapping is

\[
\frac{m+2}{m^3}
=2^{-128}+2^{-191}.
\]

Finally, automatically introduced keys and offspring keys both occupy the nonzero-high-word domain. Different derivation inputs do not make their resulting key ranges disjoint.

**Fix.** Document the distinction between founder separation, probabilistic folding and population-wide collision risk. Use explicit namespace bits if deterministic domain separation is required.

### F31 — Low — Normal and uniform mark helpers reuse the same random variate

**`src/noise.jl:139–142,166–169,517–522`**  
**`src/marked_events.jl:148–155`**

For the same child and step,

\[
\texttt{draw\_mutation\_normal}(d,k)
=
\Phi^{-1}(\texttt{draw\_mutation\_uniform}(d,k)).
\]

For one reproduced draw, the two values were `-1.6129857615800136` and `0.053373800607990796`.

A mutation model using the default uniform for occurrence and the default normal for effect receives a conditioned effect distribution. For instance, accepting mutations when \(U<0.5\) guarantees \(Z<0\).

The same alias exists for segregation.

**Fix.** Document the common-step semantics explicitly and demonstrate distinct steps for independent draws, or provide separate occurrence and effect coordinates.

**Checks that passed.** The UInt64 mask for `:marked` is `0x0000000000ff0000`. Lanes 16–23 are distinct, the ordinary and split tape paths select consistent coordinates, and the midpoint uniform excludes both normal-quantile domain endpoints. I found no independent `draw_normal` domain error on the certified tapes.

---

# 5. ReMASTER parsing, metadata and stratification

### F32 — High — Missing structural hashing corrupts cross-stratum lineage metadata

**`src/metadata.jl:57–62`**  
**`src/dsl.jl:644–660`**  
**`src/stratify.jl:51–70,505–539`**

`LineageAtom` defines structural `==` but lacks a corresponding structural `hash`. Its `tags` field is a mutable vector.

I reproduced

```julia
a = LineageAtom(:I, [:p])
b = LineageAtom(:I, [:p])

isequal(a,b)          # true
hash(a) == hash(b)    # false
haskey(Dict(a=>1),b) # false
```

The macro emits separately constructed atoms for the RHS and continuation lists. `_lift_lineage_rule` then uses one as a dictionary key to look up the other.

For the vignette reaction

```julia
S + I:p --> I:p + E:p
```

lifting from an adult donor into a child recipient produced

```text
lhs            S_child + I_adult:p
rhs            I_child:p + E_child:p
continuation   I_adult:p => I_adult:p
offspring      E_child:p
donor_species  I_adult
```

The RHS contradicts both the continuation and the actual Catalyst reaction.

**Fix.** Implement structural hashing consistent with equality, preferably using immutable tag tuples. More robustly, persist continuation RHS indices and lift by occurrence index, avoiding structural matching altogether.

### F33 — High — Untagged catalysts are lifted into the wrong stratum

**`src/stratify.jl:41–65,76–82,516–537`**

Consider

```julia
S:s + I --> E:s + I
```

The Catalyst expansion correctly creates

\[
S_{\rm child}+I_{\rm adult}
\longrightarrow E_{\rm child}+I_{\rm adult}.
\]

The metadata lift only recognizes a donor when its atom is tagged. It consequently assigns both untagged `I` atoms to the recipient stratum.

This failure remains after repairing F32.

**Fix.** Identify catalyst occurrences from stoichiometry and the actual expanded reaction. Lift those occurrences into the donor stratum regardless of whether they have lineage tags.

### F34 — Medium — `resources` includes unconsumed catalysts

**`src/metadata.jl:80–82`**  
**`src/dsl.jl:546–552,615–625`**

For

```julia
S + I:p + M --> I:p + I:p + M
```

the parser produces

```julia
resources == [:S, :M]
```

But \(M\) is retained with zero net consumption.

A stronger counterexample is

```julia
X:p + M --> X:p + X:p + M
```

which is classified as `:transmission` solely because the unconsumed modifier appears in `resources`.

**Fix.** Cancel matched untagged reactant/product multiplicities before constructing consumed resources. Store retained modifiers separately if needed.

### F35 — Medium — Symbol-valued `@for` variables fail as lineage tags

**`src/dsl.jl:441–463,918–955,991–1029`**

```julia
@for g in (:child,:adult) begin
    1., X[g]:g --> X[g]:g + X[g]:g
end
```

The loop substitution produces `QuoteNode(:child)` for the tag. `_parse_lineage_tag_token` accepts symbols and integers but rejects the resulting quoted symbol.

I reproduced `ArgumentError("Invalid lineage tag ...")`. The corresponding integer-valued loop succeeds.

**Fix.** Normalize `QuoteNode` values containing symbols before validating individual or tuple tag tokens.

### F36 — Medium — `sellke_extend` cannot directly compose the advertised macro outputs

**`src/metadata.jl:230–245,284–292`**  
**`src/dsl.jl:2058–2067`**  
**`vignettes/30_marked_populations_and_remaster_lineages.qmd:305–308`**

I constructed

```julia
a = @sellke_network begin
    β, S + I:p --> I:p + I:p
end

b = @sellke_network begin
    γ, I:p --> R:p
end

sellke_extend(a,b)
```

The installed Catalyst/ModelingToolkit implementation rejects the complete reaction systems before the lineage metadata merge executes.

The merge loop itself correctly detects incompatible rules with the same key. The advertised direct composition path is unusable with these macro outputs.

**Fix.** Support composition of incomplete reaction-system components before completion, or provide and document a tested conversion and extension workflow. This is an existing composition limitation exposed by the new guarantee.

---

# 6. TransmissionTree donor attribution

### F37 — High — The tagged donor shortcut bypasses the driven-dependency guard

**`src/solvers/individual.jl:1350–1379`**

The tagged branch checks that the declared donor is autonomous, unshed and homogeneous-linear in the hazard, then executes `continue` at line 1368.

The driven-dependency guard at lines 1376–1379 is consequently unreachable for accepted tagged donors.

For a reaction with per-capita hazard

\[
h_S=\beta IM,
\]

where `I` is autonomous and `M` is another driven species, the tagged rule

```julia
S + I:p + M --> I:p + I:p + M
```

passes the `I` linearity test because

\[
h_S=I(\beta M).
\]

The untagged branch rejects the same driven dependency.

A genuinely exogenous modifier may be mathematically admissible. The current shortcut makes no check establishing that status.

**Fix.** Perform the common driven-dependency validation before entering the donor-specific branch. Permit additional dependencies only through an explicit supported modifier classification.

### F38 — High — A declared offspring donor can be unrelated to the net infection destination

**`src/dsl.jl:575–613`**  
**`src/solvers/individual.jl:1354–1372,2174–2180,2215–2223`**

Consider

```julia
S + I:p + M:q --> I:p + M:p + I:q
```

The parser correctly constructs the written relationships:

- `I:p` continues as `I:p`.
- `M:q` continues as `I:q`.
- The offspring from `p` is `M:p`.

It records `donor_species=:I`.

The net stoichiometry nevertheless consumes `S` and creates `I`. The transmission-tree shortcut accepts `I` as donor for that net-created infection, although the tagged `I:q` is a continuation from `M`.

The implementation never verifies that the declared offspring species equals the actual infection destination.

**Fix.** Require an unambiguous offspring corresponding to `sc.reaction_dests[r_idx]`. Validate that all retained catalysts have compatible continuations before accepting a tagged transmission rule.

### F39 — High — Explicit biparental infection metadata falls through to single-donor inference

**`src/dsl.jl:606–619`**  
**`src/solvers/individual.jl:1358–1397`**

```julia
S:s + I:p --> I:p + I:(s,p)
```

The resulting rule has

```julia
role == :biparental_birth
donor_species === nothing
```

The donor shortcut is skipped. For a mass-action infection with autonomous `I`, the heuristic branch sees one autonomous dependency and selects `I`.

A two-parent lineage declaration has therefore been reduced to a single-parent transmission edge.

**Fix.** Distinguish missing lineage metadata from present metadata that cannot be represented by `TransmissionTree`. Reject the latter explicitly or route it to a pedigree-DAG representation.

---

# 7. Vignette 30

### F40 — High — Exact scan/heap parity is overstated

**`vignettes/30_marked_populations_and_remaster_lineages.qmd:17,129–133,170–176,286–293`**

I ran the clonal and sexual marked-process examples.

| Diagnostic | Reproduced result |
|---|---:|
| Clonal heap events | 1,738 |
| Clonal scan events | 1,738 |
| Maximum census-count difference | 0 |
| First unequal clonal event timestamp | Event 5 |
| Maximum paired timestamp difference | \(1.954\times10^{-14}\) |
| Sexual heap and scan events | 281 each |
| Sexual biparental births | 147 |
| Sexual parent-edge sum | 294 |

The displayed count comparisons reproduce successfully. They do not establish exact event-by-event parity. F09 demonstrates that the discrepancy can change event counts.

**Fix.** Describe the example as observed agreement in counts. Compare event kind, subject, parent identities and timestamps directly, with a stated numerical tolerance.

### F41 — Medium — The complexity and integrated-clock statements omit necessary qualifications

**`vignettes/30_marked_populations_and_remaster_lineages.qmd:17,129–133`**  
**`src/marked_events.jl:503–511,526–539`**  
**`src/solvers/marked_individual.jl:137–142,679–709,843–863,923–944`**

The cubic inverse is constant-time per linear segment. The complete piecewise inversion scans knots, including earlier knots, and performs segment searches.

The heap also has costs outside its ordinary heap operations:

- Mate selection materializes and sorts eligible individuals.
- Invalidating actions traverse the population and rebuild heaps.
- Census snapshots traverse the slot pool.
- Compaction traverses allocated slots, including previously occupied slots.

The unrestricted \(O(\log N)\) per-event and \(O(1)\) intrinsic-inversion descriptions are therefore inaccurate.

**Fix.** State the heap bound for ordinary separable events with bounded-cost callbacks and a fixed number of hazard segments. Describe knot traversal, action rebuilding, census and mate-selection costs separately.

### F42 — Medium — Dramatic variance reduction is presented as a consequence of keying

**`vignettes/30_marked_populations_and_remaster_lineages.qmd:211–251`**

For coupled measurements \(X,Y\),

\[
\operatorname{Var}(X-Y)
=\operatorname{Var}(X)+\operatorname{Var}(Y)
-2\operatorname{Cov}(X,Y).
\]

Variance reduction requires positive covariance. Key sharing alone does not guarantee this.

I reproduced the vignette's 40-replicate example.

| Statistic | Result |
|---|---:|
| Slow-ramp mean final \(N\) | 65.7 |
| Fast-ramp mean final \(N\) | 49.3 |
| Mean difference | 16.4 |
| Paired standard error | 2.04 |
| Estimated variance reduction | 1.87× |
| Sample correlation | 0.4754 |

The estimated ratio is legitimate for this example. The general causal claim is stronger than the evidence.

**Fix.** Report the observed estimate, identify the positive covariance mechanism and qualify the result as model-dependent.

### F43 — Medium — The sexual example permits the clonal fallback it claims to reject

**`vignettes/30_marked_populations_and_remaster_lineages.qmd:254–275,289–293`**

The selector returns `nothing` when only one individual remains. The offspring callback then substitutes `p1.mark` for the missing second parent's mark.

Thus the declaration

```julia
X:p1 + X:p2 --> X:p1 + X:p2 + X:(p1,p2)
```

can generate a child with one recorded parent.

For a mixed pedigree the displayed identity becomes

\[
\sum_i k_i=B_{\rm clonal}+2B_{\rm biparental},
\]

assuming distinct parents. It need not equal \(2B_{\rm biparental}\).

**Fix.** Return `nothing` from the offspring callback when the mate is absent and enforce the biparental requirement in the solver as described in F22.

### F44 — Medium — Pedigree and stratification claims exceed what the examples verify

**`vignettes/30_marked_populations_and_remaster_lineages.qmd:90–109,193–205,305–308`**

The stratification example prints `continuations` and `offspring` but never verifies that the lifted RHS agrees with them. Consequently it misses F32.

The full-history claim also fails for culled individuals, missing observation endpoints and historical queries without removal times, as demonstrated in F23–F25.

**Fix.** Add assertions comparing lifted atom multiplicities against reaction stoichiometry. Verify tree tip identities, reconstructed removal times and root-to-tip distances rather than reporting only Newick string lengths.

---

# 8. Checks with no verified defect

### `src/experimental.jl:6–42,389–392` — CLEAN

The marked imports, exports, shared `to_newick` generic and inclusion order are internally consistent in the inspected scope.

### Additional passing checks

- **Hazard algebra.** The completed-square integral and depressed-cubic equation are correct.
- **Zero-duration intrinsic integration.** Positive targets correctly miss on `t0 == t1`. The separate absolute-deadline failure is F10.
- **Ordinary knot selection.** The segment selector uses the right-hand slope at an interior knot.
- **Slot recycling.** The heap's generation increments and lazy invalidation correctly reject stale entries in the inspected insertion, death and culling paths.
- **Ordinary crowding offsets.** Newborns receive `C + E`, preserving the intended post-birth cumulative hazard.
- **Basic lineage syntax.** Documented integer tags, symbol tags, parenthesized atoms, biparental tuples, and the vignette's tagged `@branch` lowering parsed correctly.
- **Single-stratum lifting.** The direct same-stratum atom and continuation mappings are consistent.
- **Extant-tree telescoping.** For valid, topologically ordered, fully reconstructed clonal histories, the inspected extant exporter correctly accumulates successive split-time differences. Unary extinct ancestor collapse preserves the incoming time anchor. Complete trees with dated extinct tips are generally non-ultrametric, as expected.
- **Prior art.** The bibliographic attributions are consistent with [Vaughan (2024)](https://pubmed.ncbi.nlm.nih.gov/38195927/), the [ReMASTER lineage-tag documentation](https://tgvaughan.github.io/remaster/), [Sellke (1983)](https://www.cambridge.org/core/journals/journal-of-applied-probability/article/abs/on-the-asymptotic-distribution-of-the-size-of-a-stochastic-epidemic/C9168C45FF11EAF1127F3088026B0530) and [Anderson (2007)](https://arxiv.org/abs/0708.0370). I found no incorrect publication year or substantive prior-art misattribution.

## Verification limits

The existing `_write_newick_host!`, `_write_newick_bl!`, `_escape_newick_label` and `_linear_factor_in` implementations reside outside the requested inspection scope. I did not inspect them. Extant-tree structural reproductions used minimal formatting substitutes. The donor findings follow from the inspected parser, guard ordering and attribution paths. I have not certified the external Newick writer's internal branch arithmetic or the external symbolic factorization implementation.

## Recommended repair order

1. **Repair numerical inversion and stochastic clock semantics** — F01–F11.
2. **Enforce biological identity and exact reaction shapes** — F12, F21–F22.
3. **Restore complete pedigree history and correct DAG traversal** — F23–F28.
4. **Repair structural hashing, stratification and donor validation** — F32–F39.
5. **Strengthen replay certification and correct Vignette 30's guarantees** — F18–F20, F40–F44.

The principal release blocker is that several accepted configurations silently produce a different stochastic process from the one declared. The ordinary vignette examples reproduce their displayed counts, but those examples do not establish the broader exactness guarantees.