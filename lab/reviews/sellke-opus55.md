# Compiling Catalyst.jl reaction networks to Sellke constructions

*A design brief for an implementing agent.*

> **Provenance and caveats.** Prepared 2026-12-09.
> - Catalyst API names in this brief were checked against the Catalyst.jl source at **v17.2.0** (released 2026-12-09; built on ModelingToolkitBase). Earlier Catalyst versions differ in places.
> - Every DOI in §11 was resolved against Crossref.
> - **None of the Julia code below has been run.** Treat it as a sketch. Verify every call against the installed package versions before relying on it.
> - Where this brief states a mathematical result, it gives a reference. Where it proposes a design choice (for example the metadata convention in §7.7), it says so.

---

## 0. Summary

### 0.1 Goal

Take a stochastic compartmental model written as a Catalyst `ReactionSystem`. Each species is a compartment, and each unit of a species count is an individual. Decide automatically whether the model admits a Sellke-type construction. If it does, produce a sampler that uses that construction:

- **Final-size sampler (Level 1).** Returns the final size, and optionally the severity, with no time simulation. It needs the strongest conditions.
- **Trajectory sampler (Level 2).** An exact event-driven simulation. Each individual in a "driven" compartment gets an Exp(1) threshold on the cumulative per-capita hazard. Individuals in "autonomous" compartments get sojourns sampled up front. Level 2 needs much weaker conditions.
- **Everything else** is reported as unsupported, with reasons, and falls back to Catalyst's own `JumpProblem` (Gillespie-type stochastic simulation algorithm, SSA).

### 0.2 Why bother (versus Gillespie)

1. **Arbitrary durations.** Latent and infectious periods need not be exponential. Each individual's post-infection course is sampled as one random object.
2. **Common random numbers.** Thresholds and durations belong to individuals, not to reaction channels. Rerunning with different parameters on the same random numbers therefore gives tightly coupled outputs, and often monotone ones: at Level 1, final size never decreases as β increases. This supports likelihood-free inference (coupled ABC), finite-difference sensitivities and variance reduction.
3. **Final size without time.** At Level 1 the final size is a deterministic function of the thresholds and of each case's total infectiousness. Latent periods and the order of events drop out.
4. **Cost.** Generating threshold order statistics lazily (Rényi representation, §3.3) makes a final-size draw cost O(Z) for final size Z, times the number of classes and the path length per case. That is independent of the susceptible population size n.

### 0.3 Deliverables

1. `classify(rn, pvals; options...) -> SellkeClassification`. Fields: `level ∈ (:final_size, :trajectory, :unsupported)`, the `classic::Bool` flag (§4.2), the driven/autonomous partition, and a list of human-readable reasons for every condition that failed.
2. `compile(rn, pvals) -> SellkeModel`. Numeric data for the samplers (§7.5).
3. `final_size(model, u0, rng_or_randomness)`. Level 1 only (§3.3).
4. `simulate(model, u0, tspan, rng_or_randomness; saveat)`. Levels 1 and 2 (§4.3).
5. A common-random-numbers interface. `draw_randomness(model, u0, seed)` returns a lazily extended store of thresholds and standardised durations, so the samplers can be re-evaluated at new parameter values on the same random numbers (§7.6). Optional: `beta_interval` for single-type Level-1 models (§3.4).
6. A test suite (§8, §9). It validates against exact final-size distributions and against Catalyst `JumpProblem` simulations.

### 0.4 Suggested milestones

| # | Milestone | Done when |
|---|---|---|
| M1 | Reaction analysis and classification (§2, §7.3–7.4) | All models in §8 get their expected classification and reasons |
| M2 | Level-1 final size (§3.3) | Matches the exact SIR distribution (§9.2) and Ball's triangular system (§9.3) |
| M3 | Level-2 engine with time-independent hazards (§4.3) | Matches `JumpProblem` SSA on every Level-1 and Level-2 test model (§9.4); pathwise identity with M2 (§9.5) |
| M4 | Time-dependent hazards (§4.4) | Seasonal-forcing model matches the SSA with time-dependent rates |
| M5 | Non-exponential dwell times through metadata (§7.7) | Gamma with integer shape k matches the k-stage Erlang chain (§9.7) |
| M6 | Common-random-numbers API and `beta_interval` (§7.6, §3.4) | Monotonicity property tests pass (§9.6) |
| M7 | Optional extensions (§6) | — |

### 0.5 Classification at a glance

| Model feature | Example reaction (Catalyst DSL) | Level |
|---|---|---|
| Infection linear in the susceptible and in each infectious compartment (mass action) | `β/N, S + I --> E + I` | 1 |
| Custom rate that is still linear in infectious compartments | `β*I/N, S --> I` | 1 |
| Several stages, branching, Erlang chains, infectious latent stage | `p*σ, E --> Ia`, `2γ, I1 --> I2` | 1 |
| Several susceptible classes (mixing matrix, "who acquires infection from whom" or WAIFW) | `β12/N, S1 + I2 --> E1 + I2` | 1 |
| Deaths of infected individuals | `μ, I --> ∅` | 1 |
| Infection outcome independent of the infector | `p*β/N, S + I --> A + I` with the same `p` for every infector | 1 |
| Infection outcome depends on the infector | strain-specific latent compartments | 2 |
| Time-varying transmission | `β*(1 + ε*cos(ν*t))/N, S + I --> 2I` | 2 |
| Nonlinear incidence | `β*I/(1 + α*I), S --> I` | 2 |
| Competing exits from susceptibles | `ν, S --> V`, `μ, S --> ∅` | 2 |
| Return to susceptibility | `ω, R --> S` | 2 |
| Births and immigration | `μ*(S + I + R), ∅ --> S` | 2 |
| Time-varying progression | `γ*(1 + sin(t)), I --> R` | 2 |
| Progression that depends on the population state | `γ*K/(K + I), I --> R` | 2, with `classic = false` (§4.2) |
| A reaction that moves or consumes more than one individual | `κ, S + I --> P`, `k, 2X --> Y` | unsupported |
| Non-integer or symbolic stoichiometry; spatial systems; events; non-reaction equations | — | unsupported |

---

## 1. Background

### 1.1 Sellke's construction for the general stochastic epidemic

Sellke (1983) introduced the construction and Ball (1986) generalised it. Consider a closed population of size N with n initial susceptibles and m initial infectives (N = n + m for simplicity). The model is the "general stochastic epidemic" with frequency-dependent infection: each susceptible is infected at rate β I(t)/N.

Sample the following, all mutually independent:

- **Infectious periods.** $T_{-m+1},\dots,T_0$ for the initial infectives and $T_1,\dots,T_n$ for the others, iid from an arbitrary distribution F. F = Exp(γ) gives the Markov SIR model, but F is unrestricted.
- **Thresholds.** $Q_1,\dots,Q_n$, iid Exp(1), one per initial susceptible. Write $Q_{(1)} < \dots < Q_{(n)}$ for their order statistics, and set $Q_{(n+1)} := \infty$.

Define the **infection pressure**

$$\Lambda(t) = \frac{\beta}{N}\int_0^t I(u)\,du .$$

Susceptible i becomes infected at $\tau_i = \inf\{t : \Lambda(t) \ge Q_i\}$. Because Λ is non-decreasing and shared by everyone, susceptibles are infected in threshold order. The k-th person infected is assigned infectious period $T_k$.

**Final size.**

$$Z = \min\Big\{k \ge 0 : Q_{(k+1)} > \frac{\beta}{N}\sum_{j=-m+1}^{k} T_j\Big\}.$$

The epidemic stops after k new infections exactly when the total pressure from the m + k people ever infected cannot reach the next threshold. Calendar time never enters this formula.

**Why the law is correct.** Condition on the history up to time t. The residual thresholds $Q_i - \Lambda(t)$ of those not yet infected are iid Exp(1), by memorylessness and because the thresholds are independent of the infectious periods. Each remaining susceptible therefore has hazard $\Lambda'(t) = \beta I(t)/N$, so the total infection rate is $\beta S(t) I(t)/N$. This holds for any F (Andersson & Britton 2000, ch. 2).

**Time course.** Between events I(t) is constant, so Λ is piecewise linear. The next infection would occur at $t + (Q_{(k+1)} - \Lambda(t))/(\beta I(t)/N)$, unless a recovery comes first.

**Final-size distribution.** Let $\phi(\theta) = E[e^{-\theta T}]$ be the Laplace transform of the infectious period. Ball (1986), via Sellke, shows the final-size distribution solves the triangular system

$$\sum_{k=0}^{l} \binom{n-k}{l-k}\frac{P(Z=k)}{\phi\big(\beta(n-l)/N\big)^{k+m}} = \binom{n}{l}, \qquad l = 0,\dots,n.$$

See also Andersson & Britton (2000, Thm 2.2), who scale by n instead of N. The system is numerically unstable for moderate n, so solve it in high precision (§9.3). Lefèvre & Picard (1990) give the related Gontcharoff-polynomial representation.

### 1.2 Relation to random time changes and next-reaction methods

Any counting process with intensity λ(t) can be written as $Y\big(\int_0^t \lambda(u)\,du\big)$, where Y is a unit-rate Poisson process (Anderson & Kurtz 2015). Different exact simulators are different couplings with the same law:

- **Gillespie's direct method** (Gillespie 1977) and the next-reaction method (Gibson & Bruck 2000) draw fresh randomness for each reaction channel.
- **Anderson's modified next-reaction method** (Anderson 2007) uses one unit-rate Poisson process per reaction channel, with internal time equal to the integrated propensity.
- **Sellke** uses one Exp(1) threshold per individual, with internal time equal to the integrated per-capita hazard.

All three give the same law when hazards are exchangeable within a compartment, which mass action guarantees. Only the per-individual coupling gives individual identities, histories sampled in advance, final sizes without time and monotone couplings.

### 1.3 The three properties that make it work

- **P1 — shared per-capita hazard.** Everyone in a compartment has the same exit hazard h(x, t). Compartment-level rate laws guarantee this, so it holds automatically for any Catalyst model. It makes "one threshold per individual on a shared cumulative hazard" exact.
- **P2 — autonomous post-infection histories.** The per-capita exit hazards of the compartments people pass through after infection do not depend on the population state. Each case's course is then an independent random object that can be sampled at infection or earlier.
- **P3 — additive, time-invariant pressure.** The per-capita infection hazard on each susceptible class is a fixed linear combination of the occupancies of autonomous compartments, with time-independent coefficients. Then $\Lambda_a(\infty) = \sum_j c_{j,a}$, a sum of independent per-case contributions, and the final size can be computed without time.

**P1 alone** gives an exact threshold engine. **P1 + P2** gives classic Sellke trajectories. **P1 + P2 + P3**, with no re-entry and no competing exits, gives final size without time.

### 1.4 Known generalisations in the literature

| Topic | References |
|---|---|
| General infectious periods and random infectivity; joint law of final size and area under the I(t) curve | Ball (1986); Andersson & Britton (2000) |
| Several kinds of susceptibles | Ball (1985) |
| Multitype epidemics; final size and severity | Ball & Clancy (1993) |
| General "final state" random variables | Ball & O'Neill (1999) |
| Households / two levels of mixing | Ball, Mollison & Scalia-Tomba (1997); Ball & Lyne (2001); Ball & Neal (2002) |
| Coupling to branching processes | Ball & Donnelly (1995) |
| Final size through a random-graph (percolation) argument, an alternative to Sellke for networks | Ludwig (1975); Kenah & Robins (2007) |
| Final-size computation surveys | House, Ross & Sirl (2013); Black & Ross (2015) |
| Coupled ABC built on Sellke | Neal (2012); Kypraios, Neal & Prangle (2017) |
| General surveys | Britton (2010); Diekmann, Heesterbeek & Britton (2013) |
| Erlang chains / linear chain trick for non-exponential durations | Lloyd (2001); Hurtado & Kirosingh (2019) |

---

## 2. Vocabulary: reaction networks as individual-based models

### Reaction kinds

Classify each reaction r by its net stoichiometry $\nu_r$. In Catalyst this is `rx.netstoich`, a `Vector{Pair}`; zero entries are already dropped.

| Kind | Net stoichiometry | Meaning |
|---|---|---|
| **move** X → Y | exactly {X ⇒ −1, Y ⇒ +1} | One individual changes compartment |
| **exit** X → ∅ | exactly {X ⇒ −1} | One individual leaves the system |
| **entry** ∅ → Y | exactly {Y ⇒ +1} | One individual enters (birth, immigration, shedding) |
| **unsupported** | anything else | e.g. `S + I --> P` (two −1), `2X --> Y` (−2), non-integer stoichiometry |

**Source.** For a move or exit, the source is the species with −1.

**Catalysts.** These are substrates beyond what is consumed. For each substrate C, the multiplicity is $m_C$ = substoich(C) − (1 if C is the source else 0), and C is a catalyst when $m_C > 0$. Examples:
- `S + I --> 2I`: source S, catalyst I with m = 1.
- `S + I --> E + I`: catalyst I with m = 1.
- `2S --> S + I`: source S, catalyst S with m = 1.
- `S + 2I --> E + 2I`: catalyst I with m = 2, which is quadratic.

**Dependencies.** The species that appear in the propensity, including those that appear only in the rate expression. `dependents(rx, rn)` returns the substrates plus the unknowns in `rx.rate`.

### Hazards

**Propensity.** $a_r(x,t)$ is the stochastic rate law. Use `jumpratelaw(rx; combinatoric_ratelaw = Catalyst.get_combinatoric_ratelaws(rn))` with parameter values substituted. For integer stoichiometry s = 1 this multiplies the rate by the species count; for s ≥ 2 it multiplies by $X(X-1)\cdots(X-s+1)/s!$. For `only_use_rate` reactions (arrows `=>`/`⇒`) the rate is used as given.

**Per-capita hazard.** For a move or exit with source X, $h_r(x,t) = a_r(x,t)/x_X$.

**Linear in the source.** Reaction r is linear in its source if $a_r = x_X\, g_r(x_{-X}, t)$. Then $h_r = g_r$, which does not depend on $x_X$.

### Compartment types

- **Autonomous compartment.** Every exit has a per-capita hazard that depends on no species; it may depend on t. A compartment with no exits is autonomous (absorbing). An individual's future in an autonomous compartment can be sampled independently of everyone else.
- **Driven compartment.** At least one exit has a per-capita hazard that depends on some species. Such individuals wait on Sellke thresholds.
- **Infectious compartment.** An autonomous compartment that some driven compartment's exit hazard depends on.

"Susceptible" in the epidemiological sense means "driven" here, and "infected" means "autonomous". The classifier works only with the structural notions.

---

## 3. Level 1: final-size Sellke

### 3.1 Conditions

Let D be the driven compartments, U the autonomous ones, and t the independent variable.

- **L1.0 Global preconditions** (these also apply at Level 2):
  - not spatial (`isspatial(rn) == false`)
  - no non-reaction equations (`isempty(nonreactions(rn))`)
  - no events, extra jumps, Poissonians or Brownians
  - integer stoichiometry everywhere
  - no constant or boundary-condition species among reactants (`Catalyst.isconstant`, `Catalyst.isbc`); alternatively, substitute them as parameters
  - hierarchical systems flattened first
- **L1.1 Closed population.** There are no entry reactions. Exit reactions come only from autonomous compartments, so infected deaths are allowed.
- **L1.2 Driven exits are infections into U.** Every exit from a driven compartment is a move into an autonomous compartment, or an exit to ∅, which contributes zero pressure. There are no moves from one driven compartment to another (for example, two-stage susceptibility).
- **L1.3 No re-entry.** No move goes from U to D. Equivalently, D cannot be reached from U.
- **L1.4 Linear, time-invariant infection hazard.** For each driven compartment a and each of its exits r,
  $$h_r(x,t) = \sum_{c\in U}\kappa_{r,c}\,x_c ,$$
  with numeric constants $\kappa_{r,c} \ge 0$ after parameter substitution. This rules out:
  - dependence on t
  - dependence on any driven species, including the source itself
  - a constant term (that would be a spontaneous exit such as vaccination, which competes in calendar time)
  - products or other nonlinearity
- **L1.5 Destination independent of infector.** For driven compartment a, define $K_a[c,d] = \sum_{r: a\to d}\kappa_{r,c}$ over infectious compartments c and destinations d. Require rank$(K_a) \le 1$, so that $K_a[c,d] = \beta_{ac}\,p_{ad}$ with $\sum_d p_{ad} = 1$. Then $\beta_{ac} = \sum_d K_a[c,d]$, and $p_{ad} = K_a[c,d]/\beta_{ac}$ for any c with $\beta_{ac} > 0$. Each susceptible's destination can then be sampled ahead of time from $p_{a\cdot}$, independently of who infects it. Check the rank numerically with a relative tolerance (e.g. 1e-10) after dropping zero rows and columns.
- **L1.6 Time-homogeneous progression.** Every exit from an autonomous compartment has a constant per-capita rate, with no t. Together these rates define a continuous-time Markov chain (CTMC) on U ∪ {∅}. Alternatively they define a semi-Markov process with non-exponential dwell times through metadata (§7.7).
- **L1.7 Finite infectiousness.** No infectious compartment (one with $\beta_{ac} > 0$ for some a) lies in a closed communicating class of that CTMC. In particular it must not be absorbing. Otherwise a case contributes infinite pressure with positive probability, and the trajectory never ends. Check with strongly connected components of the U-graph: a class is closed if no edge leaves it. Reject with a clear reason, or warn if the user opts in.

If L1.0–L1.7 all hold, then `level = :final_size`. Such models also run at Level 2.

**Initial conditions.** People initially in driven compartments are susceptibles with thresholds Exp(1), since Λ(0) = 0. People initially in autonomous compartments are cases already in progress. Under Markov progression their residual paths are just CTMC paths from their current compartment. Under non-exponential dwell times you must choose a residual-time convention (§10).

### 3.2 Compiled quantities

- **Susceptible classes** a = 1..A, one per driven compartment, with initial sizes $n_a$.
- **Infectious compartments** C ⊆ U, and the A × |C| matrix $B = (\beta_{ac})$.
- **Destination probabilities** $p_{ad}$, with d ∈ U ∪ {∅}.
- **Progression.** Rates $q_{u\to v}$ and $q_{u\to\varnothing}$ on U, or dwell distributions plus exit probabilities (§7.7).
- **Contribution of a case** j that enters U at compartment d. Simulate its path to absorption or exit. Let $T_{j,c}$ be the total time spent in compartment c, counting repeated visits, which are allowed. The contribution to class a is
  $$c_{j,a} = \sum_{c\in C}\beta_{ac}\,T_{j,c}.$$

### 3.3 Final-size algorithm (multitype)

Person i in class a is ever infected iff $Q_i \le \Lambda_a(\infty)$, where $\Lambda_a(\infty) = \sum_{j\ \text{ever infected}} c_{j,a}$. The final infected set F is therefore the **smallest** fixed point of

$$F = F_0 \,\cup\, \{\,i : Q_i \le \textstyle\sum_{j\in F} c_{j,\text{class}(i)}\,\}.$$

Here $F_0$ is the set of initial cases. "Smallest" holds by induction on infection order: each person infected in the real process crossed a threshold using only pressure from people infected earlier. Iterating from $F_0$ reaches it, because pressure only increases. Each case is processed exactly once, and the processing order does not matter.

Attach contributions by **rank within class**: the k-th person infected in class a gets the contribution drawn from stream (a, k). This is valid because contributions are iid and independent of the thresholds. It is what makes the result pathwise reproducible across parameter values and across engines (§7.6, §9.5).

Generate threshold order statistics lazily with the **Rényi representation**:
$$Q_{(1)} = E_1/n,\qquad Q_{(k+1)} = Q_{(k)} + E_{k+1}/(n-k),\qquad E_k \stackrel{\text{iid}}{\sim} \text{Exp}(1).$$

```julia
# Sketch — not run.
function final_size(m::Level1Model, u0, R::Randomness)
    A  = nclasses(m)
    n  = [u0[m.class_index[a]] for a in 1:A]
    k  = zeros(Int, A)
    Qn = [n[a] > 0 ? spacing(R, a, 1) / n[a] : Inf for a in 1:A]   # Q_(1) per class
    Λ  = zeros(A)
    stack = Vector{Vector{Float64}}()
    for (u, cnt) in initial_autonomous(m, u0), i in 1:cnt
        push!(stack, contribution(m, u, case_rng(R, :init, u, i)))      # A-vector
    end
    while !isempty(stack)
        Λ .+= pop!(stack)
        for a in 1:A
            while k[a] < n[a] && Qn[a] <= Λ[a]
                k[a] += 1
                rng = case_rng(R, :case, a, k[a])
                d   = sample_destination(m, a, rng)        # from p[a, :]
                push!(stack, contribution(m, d, rng))      # zero vector if d == ∅
                Qn[a] = k[a] < n[a] ? Qn[a] + spacing(R, a, k[a] + 1) / (n[a] - k[a]) : Inf
            end
        end
    end
    return k            # optionally also counts per destination and the severity Σ T
end
```

`contribution(m, d, rng)` simulates the CTMC (or semi-Markov) path from d, accumulates $T_{j,c}$ for c ∈ C, and returns $B\,T_{j,\cdot}$.

**Severity.** Also return the total time cases spend in each infectious compartment (Ball & Clancy 1993). It costs nothing extra.

### 3.4 Single-type fast path and the β-interval

With one class and one infectious "total" $T_j = \sum_c \beta_c T_{j,c}/\beta$, the fixed point reduces to Sellke's formula in §1.1. Write $S_k = \sum_{j=-m+1}^{k} T_j$. For fixed random numbers $(Q_{(\cdot)}, T_\cdot)$, Z(β) is a non-decreasing step function of β. The set of β giving Z = z is the interval

$$\Big[\max_{0\le k<z} \frac{N\,Q_{(k+1)}}{S_k},\ \frac{N\,Q_{(z+1)}}{S_z}\Big),$$

which is empty if the left end exceeds the right; the right end is ∞ when z = n. This underlies coupled ABC (Neal 2012; Kypraios, Neal & Prangle 2017). Implement it as `beta_interval(model, R, z)`. For multitype models with a common scalar multiplier on B, the same reasoning gives an interval in that multiplier; compute it by bisection on the monotone map.

### 3.5 Trajectories for Level-1 models

Use the Level-2 engine (§4.3). For a Level-1 model it reduces to the classic Sellke time course.

### 3.6 Worked example

```julia
seir = @reaction_network begin
    β/N, S + I1 --> E + I1
    β/N, S + I2 --> E + I2
    σ,   E --> I1
    2γ,  I1 --> I2
    2γ,  I2 --> R
end
```

How each condition plays out:

- **Partition.** D = {S}, because its exit hazard depends on I1 and I2. U = {E, I1, I2, R}.
- **L1.1–L1.3.** No entries or exits; S → E is D → U; there is no U → D move.
- **L1.4.** $h = (\beta/N)\,I_1 + (\beta/N)\,I_2$.
- **L1.5.** The only destination is E, so $K_S$ has one column, rank 1, and $p_{S,E} = 1$.
- **L1.6.** The progression CTMC is E → I1 (rate σ) → I2 (rate 2γ) → R (rate 2γ), with R absorbing.
- **L1.7.** I1 and I2 are transient.

The result is `level = :final_size`, with $B = [0, \beta/N, \beta/N, 0]$ over (E, I1, I2, R). A case contributes $(\beta/N)(T_{I1} + T_{I2})$, where $T_{I1} + T_{I2} \sim \text{Gamma}(2, \text{scale} = 1/(2\gamma))$. The final-size distribution therefore equals that of SIR with a Gamma(2) infectious period, whatever σ is (§9.8).

---

## 4. Level 2: Sellke-type exact trajectories

### 4.1 Conditions

- **L2.0.** Same global preconditions as L1.0.
- **L2.1.** Every reaction is a move, exit or entry.

That is all. Any such network can be simulated exactly by the engine in §4.3:
- Driven compartments use per-individual thresholds.
- Autonomous compartments use sojourns sampled up front, with destinations.
- Entry reactions use channel-level internal clocks (Anderson 2007).

What Level 2 allows beyond Level 1:

- **Any per-capita infection hazard.** It may depend on time and on any species: seasonal forcing, saturating incidence, prevalence-triggered interventions, frequency dependence with changing N, and dependence on the source count (e.g. `2S --> S + I`).
- **Competing exits from driven compartments** (vaccination, death of susceptibles).
- **Infector-dependent destinations.** At a threshold crossing, choose the reaction with probability proportional to the instantaneous hazards.
- **Re-entry** (waning immunity, R → S). Someone who enters driven compartment a at time t gets threshold $\Lambda_a(t) + \text{Exp}(1)$, by memorylessness.
- **Entries** with any propensity (births, immigration, shedding).
- **Time-dependent progression** in autonomous compartments. The sojourn is sampled at entry by inverting the cumulative hazard.

### 4.2 The `classic` flag

"Classic" Sellke means every infectious compartment is autonomous, so each case's infectious history is fixed at infection (P2). The engine is exact either way. The flag only says whether that stronger property holds.

A proposed heuristic:

- Let $\mathcal{C}$ be the set of species that appear as **mass-action catalysts** of exits from driven compartments, plus any species the user lists in the `infectious` keyword.
- Then `classic = isempty(driven ∩ 𝒞)`.

| Model | Result |
|---|---|
| Treatment capacity, `β/N, S + I --> 2I` with `γ*K/(K + I), I --> R` | I is a catalyst and is driven, so `classic = false` ✓ |
| Frequency dependence with births/deaths, `β/(S + I + R), S + I --> 2I` | The only catalyst is I, which is autonomous; S and R appear only in the rate as normalisers. `classic = true` ✓ |
| Custom rate `β*I/N, S --> I` together with treatment capacity | No catalysts, so `classic = true` ✗. A known limitation; the user can pass `infectious = [I]`. Document it. |

### 4.3 Event-driven engine

**Exit groups.** Split the exits of each driven compartment d into groups. Each person in d holds one Exp(1) threshold per group. The person leaves through the first group whose cumulative per-capita hazard crosses their threshold; within that group, the specific reaction is chosen with probability $h_r(x,t)/\sum_{r'\in g} h_{r'}(x,t)$.

This is exact: independent competing thresholds give $P(\text{no exit in } dt) = \prod_g e^{-H_g dt} = e^{-\sum_g H_g\,dt}$.

Recommended default grouping:
- one group holding all species-dependent exits (the "infection" group), and
- one group for each species-independent exit (vaccination, death).

This keeps the infection order determined by the infection thresholds alone, which gives better coupling across β. Grouping everything into a single group is also exact; offer it as an option.

**State.**
- time t and counts x
- for each driven group g: the cumulative per-capita hazard $\Lambda_g$, and a min-heap of absolute thresholds of current members
- for the initial cohort of a driven compartment with exactly one group: a lazy Rényi stream instead of explicit thresholds (§10)
- a global event queue of autonomous hops: (time, individual, from, to)
- for each entry channel e: internal time $T_e$ and next firing $P_e$ (Anderson 2007)

**Main loop.**

```
loop
    t_next ← min(time at top of event queue, t_max); winner ← :auto
    for each driven group g with members:
        Δ ← (smallest threshold in g) − Λ_g
        τ ← crossing_time(g, x, t, Δ, t_next)      # ∞ if no crossing before t_next
        if τ < t_next: t_next ← τ; winner ← g
    for each entry channel e:
        τ ← crossing_time(e, x, t, P_e − T_e, t_next)
        if τ < t_next: t_next ← τ; winner ← e
    if t_next == t_max: advance integrals to t_max; record; stop
    advance every Λ_g and T_e by ∫_t^{t_next} (hazard or propensity)(x, s) ds;  t ← t_next
    apply winner:
      :auto → pop the hop; move the individual; handle_arrival(individual, destination)
      g     → pop the minimum threshold of g; pick a reaction r ∈ g with prob ∝ h_r(x, t);
              remove the individual from its other groups (lazy deletion);
              move it to the destination of r (or remove it); handle_arrival(...)
      e     → create an individual in the destination of e; P_e += Exp(1); handle_arrival(...)
    record (at event times, or interpolate to saveat; counts are piecewise constant)
end

handle_arrival(i, d):
    if d is autonomous: sample sojourn and next destination (§7.7) and push the hop
    if d is driven: for each group g of d, push threshold Λ_g + Exp(1) for i
```

**Cost.** O(G + log n) per event, where G is the number of driven groups. That is fine for compartmental models.

**Correctness invariant.** Every driven group's Λ must be advanced to the event time before any update, not just the winner's.

### 4.4 Integrating and inverting hazards

- **No explicit t.** Hazards are constant between events, so $\tau = t + \Delta/H_g(x)$, and τ = ∞ if $H_g = 0$.
- **Explicit t.** With x fixed between events, $H_g(x, s)$ is a function of s alone. Solve $\int_t^\tau H_g(x,s)\,ds = \Delta$ by adaptive quadrature (QuadGK.jl) inside a bracketing root-finder (Roots.jl). The bracket is $[t, t_{\text{next}}]$, where $t_{\text{next}}$ is the earliest candidate found so far. If $\int_t^{t_{\text{next}}} H_g < \Delta$, there is no crossing in that window, so skip the root-finding.
- **Closed forms.** Where available (e.g. sinusoidal forcing integrates in closed form), use them. The root still has to be found numerically.
- **Exactness.** With numerical inversion the method is exact up to quadrature and root-finding tolerances. Expose those tolerances as options.

### 4.5 Who infected whom (optional)

Sellke does not attribute infections to infectors, but you can sample an attribution with the correct law. At an infection crossing in class a at time τ, when the hazard is linear in the infectious compartments, attribute the infection to a currently infectious person j with probability proportional to $\beta_{a,c(j)}$, where c(j) is j's current compartment. This needs individual identities for autonomous compartments, which the engine already keeps. For nonlinear hazards, attribution is not well-defined; return `nothing`.

---

## 5. Unsupported models and fallback

Return `level = :unsupported` with reasons when:
- any reaction moves or consumes more than one individual (pair formation, `A + B --> C`, `2X --> Y`)
- stoichiometry is non-integer or symbolic
- a global precondition in L1.0 fails.

The fallback is Catalyst's own SSA:

```julia
using Catalyst, JumpProcesses
jprob = JumpProblem(rn, [:S => 990, :I => 10, :R => 0], (0.0, 200.0),
                    [:β => 0.3, :γ => 0.1, :N => 1000])
sol = solve(jprob, SSAStepper())
```

Catalyst turns explicitly time-dependent rates into variable-rate jumps. Those need a time-stepping ODE solver (e.g. `Tsit5()` from OrdinaryDiffEq) rather than `SSAStepper()`. Follow the current Catalyst/JumpProcesses documentation for that case.

---

## 6. Extensions (optional)

### 6.1 Individual heterogeneity in susceptibility

Catalyst cannot express heterogeneity within a compartment, because individuals in a species are exchangeable. The compiler can accept it as an option, `susceptibility = Dict(S => dist)`:
- Person i gets a random susceptibility $s_i$ and threshold $Q_i/s_i$.
- At Level 1, i is infected iff $Q_i \le s_i\Lambda_a(\infty)$, so order people by $Q_i/s_i$. Rényi no longer applies; sort explicitly or use a heap.
- The finite-class version is the "several kinds of susceptibles" model of Ball (1985), which can also be written as separate driven compartments.

### 6.2 Shed or environmental species: a linear sub-network

```julia
env = @reaction_network begin
    ξ, I --> I + W        # shedding: an entry catalysed by I
    δ, W --> ∅            # decay
    β, S + W --> I + W    # environmental infection
    γ, I --> R
end
```

This fails L1.1, because shedding is an entry, so the base classifier gives Level 2. The engine treats W particles as autonomous individuals, and the shedding entry as a channel clock with propensity ξI. Here `classic = true`, because W is autonomous.

Level 1 still holds in substance. Each W particle can be attributed to its shedder, decays independently, and contributes β × its lifetime of pressure. Contributions are therefore still additive and independent per case.

Extension rule for a species W treated as **shed**:
1. W is created only by entries whose propensity is linear in autonomous species, e.g. ξ·I.
2. W is removed only by exits with constant per-capita rates.
3. W appears elsewhere only as a catalyst.

Under these conditions, a case's contribution gains a term $\beta_{aW} L_j$. Here $L_j$ is the total particle-time of particles shed by j: particles are shed as a Poisson process at rate ξ while j is in I, and each lives Exp(δ). Classify such models as `:final_size` with a note.

Exact trajectory simulation still has to process every particle's decay. That is expensive when W is large; warn the user.

### 6.3 Non-exponential durations

See §7.7. This is the main practical gain from Sellke.

### 6.4 Households, networks and other structured contacts

These are out of scope for Catalyst models, because the contact structure is not expressible as compartments. Pointers:
- Households: per-pair thresholds within households and Sellke between households (Ball, Mollison & Scalia-Tomba 1997; Ball & Neal 2002; Ball & Lyne 2001).
- Networks: per-edge transmission and percolation (Kenah & Robins 2007).

---

## 7. Catalyst implementation guide

### 7.1 API (checked against Catalyst v17.2.0 source)

| Need | Call | Notes |
|---|---|---|
| Flatten hierarchical models | `Catalyst.flatten(rn)` | Imported from ModelingToolkitBase |
| Reactions, species, parameters | `reactions(rn)`, `species(rn)`, `parameters(rn)` | |
| Net change | `rx.netstoich` | `Vector{Pair{species, stoich}}`; zeros dropped |
| Substrates and products | `rx.substrates`, `rx.substoich`, `rx.products`, `rx.prodstoich` | Check `eltype(rx.substoich) <: Integer` |
| Rate expression | `rx.rate`, `rx.only_use_rate` | `only_use_rate` is true for `=>`/`⇒` arrows |
| Stochastic propensity | `jumpratelaw(rx; combinatoric_ratelaw = Catalyst.get_combinatoric_ratelaws(rn))` | Use the system's setting so results match the SSA |
| Mass action? | `ismassaction(rx, rn)` | False if the rate contains species or t |
| Dependencies | `dependents(rx, rn)` | Substrates ∪ unknowns in the rate |
| Independent variable | `Catalyst.get_iv(rn)` | Test `t ∈ Symbolics.get_variables(expr)` with `isequal` |
| System-wide t-dependence | `isautonomous(rn)` | |
| Conservation laws | `conservationlaws(rn)` | For warnings about `N` versus the actual total |
| Constant / boundary species | `Catalyst.isconstant(s)`, `Catalyst.isbc(s)` | Public, not exported |
| Non-reaction equations | `nonreactions(rn)` | Must be empty |
| Spatial | `isspatial(rn)` | Must be false |
| Reaction metadata | `Catalyst.hasmisc(rx)`, `Catalyst.getmisc(rx)` | Not exported. Symbolic variables inside `misc` are **not** tracked by Catalyst |
| Symbol → variable maps | `Catalyst.symmap_to_varmap(rn, map)` | Public |
| Symbolic utilities | `Symbolics.get_variables`, `Symbolics.substitute`, `Symbolics.derivative`, `Symbolics.build_function` | |
| SSA reference | `JumpProblem(rn, u0, tspan, p)`; `solve(jprob, SSAStepper())`; `EnsembleProblem` | |

**Pitfall.** Never compare symbolic values with `==`, which builds an equation. Use `isequal`. Symbolic values used as `Dict` keys hash consistently with `isequal`.

The `ReactionSystem` struct in v17 has `continuous_events`, `discrete_events`, `jumps`, `poissonians` and `brownians` fields. All must be empty; use the corresponding accessors.

### 7.2 Preprocessing and rejection

1. `rn = Catalyst.flatten(rn)` if it has subsystems.
2. Check L1.0. Collect every failure as a reason; do not stop at the first one.
3. Turn user parameter maps into a variable map, `pvals = Dict(param => value)`. Warn on missing parameters.
4. Drop reactions whose rate is identically zero after substitution. This avoids spurious rank and dependency results.
5. If a parameter named like `N` appears in rate denominators, compare it with the total population implied by `u0` and warn on mismatch (§10).

### 7.3 Reaction analysis (sketch — not run)

```julia
using Catalyst, Symbolics

function reaction_kind(rx)
    neg = [(s, n) for (s, n) in rx.netstoich if n < 0]
    pos = [(s, n) for (s, n) in rx.netstoich if n > 0]
    if length(neg) == 1 && neg[1][2] == -1 && length(pos) == 1 && pos[1][2] == 1
        return (:move, neg[1][1], pos[1][1])
    elseif length(neg) == 1 && neg[1][2] == -1 && isempty(pos)
        return (:exit, neg[1][1], nothing)
    elseif isempty(neg) && length(pos) == 1 && pos[1][2] == 1
        return (:entry, nothing, pos[1][1])
    else
        return (:unsupported, nothing, nothing)
    end
end

function catalysts(rx, src)
    cats = Pair{Any,Int}[]
    for (s, st) in zip(rx.substrates, rx.substoich)
        m = st - ((src !== nothing && isequal(s, src)) ? 1 : 0)
        m > 0 && push!(cats, s => m)
    end
    return cats
end

function propensity(rx, rn, pvals)
    a = jumpratelaw(rx; combinatoric_ratelaw = Catalyst.get_combinatoric_ratelaws(rn))
    return Symbolics.substitute(a, pvals)
end

# Species and time dependence of an expression
function deps(expr, rn)
    vs  = Symbolics.get_variables(expr)
    sps = species(rn)
    iv  = Catalyst.get_iv(rn)
    (species = [v for v in vs if any(isequal(v), sps)],
     tdep    = any(isequal(iv), vs))
end
```

**Numeric functions.** Build fast functions once:

```julia
afun = Symbolics.build_function(a, species(rn), Catalyst.get_iv(rn); expression = Val(false))
```

At run time, the per-capita hazard is `afun(x, t) / x[src]` for `x[src] > 0`.

**Linearity tests (L1.4 and "linear in the source").** Use numeric probing as the primary method; it is robust to symbolic-simplification quirks. Let X be the source, U the autonomous set, and $a(x)$ evaluated with t = 0 (only after confirming there is no t-dependence).

1. The symbolic dependencies (excluding t) must be a subset of {X} ∪ U, and t must not appear.
2. No spontaneous term: $a(x_X = s, x_U = 0) = 0$ for s ∈ {1, 2, 5}.
3. Coefficients: $\kappa_c = a(x_X = 1, x_c = 1, \text{others } 0)$ for each c ∈ U.
4. Linearity: for about 20 random integer points x (entries in 0..50), check $a(x) \approx x_X\sum_c \kappa_c x_c$ with relative tolerance about 1e-10. Rational rate laws that are not linear fail this with probability essentially 1.

As a symbolic cross-check, first replace each species `S(t)` with a plain variable, then apply `Symbolics.derivative`. Do not rely on the symbolic route alone.

### 7.4 Partition and classification

```
for each species X:
    exits(X) ← moves and exits with source X
    driven(X) ← any r ∈ exits(X) whose per-capita hazard depends on a species
                (its dependencies minus {X} are non-empty, or a_r is not linear in x_X)
autonomous ← species that are not driven

reasons ← []
check L1.0 (also required for Level 2)
if any reaction is unsupported: level ← :unsupported
else if L1.1–L1.7 all hold: level ← :final_size
else: level ← :trajectory
classic ← isempty(driven ∩ 𝒞)        # §4.2
```

Record a reason string for every failed L1 condition, naming the reaction and the specific failure. For example: "L1.4: reaction `β*(1+ε*cos(ν*t))/N, S + I --> 2I` depends on t". These reasons are the main user-facing output.

### 7.5 Numeric compilation (sketch of data structures)

```julia
struct Level1Data
    classes::Vector{Int}          # species indices of driven compartments
    infectious::Vector{Int}       # species indices c ∈ C
    B::Matrix{Float64}            # A × |C|
    P::Matrix{Float64}            # A × (|U| + 1); last column = ∅
    rates::Matrix{Float64}        # |U| × (|U| + 1) progression rates; last column = exit
    dwell::Dict{Int,Any}          # optional non-exponential dwell specs (§7.7)
end

struct DrivenGroup
    compartment::Int
    reactions::Vector{Int}
    dests::Vector{Union{Int,Nothing}}  # one per reaction; `nothing` = exit to ∅
    hazards::Vector{Function}          # h_r(x, t)
    tdep::Bool
end

struct SellkeModel
    level::Symbol                 # :final_size or :trajectory
    classic::Bool
    species::Vector{Any}
    driven::Vector{Int}
    autonomous::Vector{Int}
    level1::Union{Nothing,Level1Data}
    groups::Vector{DrivenGroup}
    auto_rates::Vector{Any}       # per autonomous compartment: exits, with rates or t-dependent rate functions
    entries::Vector{Any}          # entry channels: destination and propensity a_e(x, t)
    reasons::Vector{String}
end
```

### 7.6 Randomness and coupling

Couple runs by indexing random numbers by **who and which**, never by the order in which the simulation consumes them.

| Random quantity | Keyed by |
|---|---|
| Threshold spacings $E_k$ for the initial cohort of class a | (`:Q`, a, k) — or one sequential stream per class, consumed in rank order |
| Destination and path of the k-th case in class a | (`:case`, a, k) |
| Path of the i-th initial occupant of autonomous compartment u | (`:init`, u, i) |
| Level 2: thresholds of re-entering individuals | (individual id, entry count, group) |
| Level 2: entry-channel firings | (`:entry`, e, firing index) |

**Implementation.** Use a counter-based generator keyed by (seed, key...), e.g. Philox from Random123.jl. Seeding `Random.Xoshiro` from `hash((seed, key...))` is acceptable for prototyping.

**Standardised durations.** Store $E \sim \text{Exp}(1)$ per sojourn and set $T = E/q$. Store $U \sim \text{Uniform}(0,1)$ per exit choice and pick the exit by inverting the cumulative exit probabilities. For non-exponential dwell times use $T = F^{-1}(U;\theta)$. Changing a rate then rescales durations monotonically.

**Monotonicity guarantees** (Level 1, fixed randomness):
- Final size is non-decreasing in every $\beta_{ac}$.
- Final size is non-increasing in an infectious compartment's exit rate *when that compartment has a single exit*. With several exits, changing rate ratios can switch exit choices and break monotonicity.

**API.**
- `R = draw_randomness(model, u0, seed)` returns a lazy store.
- `final_size(model_at_θ, u0, R)` and `simulate(model_at_θ, u0, tspan, R)` reuse R.
- `beta_interval(model, u0, R, z)` (§3.4).

### 7.7 Dwell-time metadata convention (a proposed design choice)

Catalyst rates are exponential. To get non-exponential sojourns in autonomous compartments, attach a dwell spec through the free-form `misc` metadata. Keep the Catalyst rate as the mean-matching exponential rate, so that the model still makes sense as a Markov model.

```julia
rn = @reaction_network begin
    β/N, S + I --> E + I
    σ,   E --> I, [misc = (dwell = :gamma, shape = 3.0)]   # Gamma, mean 1/σ, shape 3
    γ,   I --> R, [misc = (dwell = :fixed,)]               # deterministic 1/γ
end
```

Proposed semantics:

- **The spec belongs to the source compartment.**
  - `:exponential` (the default) means Exp(rate).
  - `:gamma` with `shape = k` means Gamma(shape = k, scale = 1/(k·rate)).
  - `:lognormal` with `cv` means a lognormal with mean 1/rate and that coefficient of variation.
  - `:fixed` means 1/rate.
  - `:weibull` with `shape` uses a scale chosen to match the mean.
- **Several exits.** If a compartment has several exits, they must all carry an identical spec, or none. The sojourn is drawn from the spec, using the total exit rate for the mean. The exit is chosen with probability proportional to the rates. This is a semi-Markov process.
- **Where specs are allowed.** Only in autonomous compartments. A spec on a driven compartment's exit is an error.
- **Parameter values in specs.** `misc` values are not tracked symbolically, so keep parameter values out of them: put shapes and CVs as literal numbers, and take the mean from the Catalyst rate. If the DSL does not evaluate the NamedTuple as expected, build the reaction programmatically with `Reaction(...; metadata = [:misc => ...])`.
- **Validation consequence.** With non-exponential specs, the Catalyst model is only the mean-matched Markov approximation, so the SSA of the same `rn` is **not** a valid reference. Validate against Erlang chains instead (§9.7).

### 7.8 Suggested package layout and dependencies

```
SellkeCatalyst/
  Project.toml
  src/SellkeCatalyst.jl     # module, exports
  src/analyse.jl            # §7.3 reaction analysis
  src/classify.jl           # §7.4 partition, L1/L2 checks, reasons
  src/compile.jl            # §7.5 numeric data
  src/randomness.jl         # §7.6 keyed streams, lazy store
  src/dwell.jl              # §7.7 dwell specs
  src/finalsize.jl          # §3.3–3.4
  src/engine.jl             # §4.3–4.5
  test/runtests.jl
  test/models.jl            # §8
  test/validation.jl        # §9
```

**Runtime dependencies:** Catalyst (≥ 17.2), Symbolics, Distributions, DataStructures (heaps), Random, Random123 (optional), QuadGK and Roots (for time-dependent hazards).

**Test dependencies:** JumpProcesses, OrdinaryDiffEq (for time-dependent SSA references), HypothesisTests, StableRNGs.

---

## 8. Test models and expected classification

All in the Catalyst DSL. Parameters are inferred by the macro. "L1" means `:final_size`, "L2" means `:trajectory`.

```julia
# T1 SIR, density dependent                                      → L1
@reaction_network begin
    β, S + I --> 2I
    γ, I --> R
end

# T2 SIR, frequency dependent                                    → L1
@reaction_network begin
    β/N, S + I --> 2I
    γ, I --> R
end

# T3 Custom rate law that is still linear in I                   → L1 (not mass action, still linear)
@reaction_network begin
    β*I/N, S --> I
    γ, I --> R
end

# T4 SEIR with Erlang(2) infectious period (§3.6)                → L1
@reaction_network begin
    β/N, S + I1 --> E + I1
    β/N, S + I2 --> E + I2
    σ, E --> I1
    2γ, I1 --> I2
    2γ, I2 --> R
end

# T5 Infectious latent stage                                     → L1
@reaction_network begin
    βE/N, S + E --> 2E
    βI/N, S + I --> E + I
    σ, E --> I
    γ, I --> R
end

# T6 Asymptomatic/symptomatic split after latency                → L1
@reaction_network begin
    κ*β/N, S + Ia --> E + Ia
    β/N,   S + Is --> E + Is
    p*σ,     E --> Ia
    (1-p)*σ, E --> Is
    γ, Ia --> R
    γ, Is --> R
end

# T7 Split at infection, independent of infector                 → L1 (K_S has rank 1)
@reaction_network begin
    p*β/N,       S + I --> A + I
    (1-p)*β/N,   S + I --> 2I
    p*κ*β/N,     S + A --> 2A
    (1-p)*κ*β/N, S + A --> I + A
    γ, I --> R
    γ, A --> R
end
# T7b Same, but anyone infected by A becomes A                   → L2 (L1.5 fails: rank 2)
@reaction_network begin
    p*β/N,     S + I --> A + I
    (1-p)*β/N, S + I --> 2I
    κ*β/N,     S + A --> 2A
    γ, I --> R
    γ, A --> R
end

# T8 Two age classes with a mixing matrix                        → L1
@reaction_network begin
    β11/N, S1 + I1 --> 2I1
    β12/N, S1 + I2 --> I1 + I2
    β21/N, S2 + I1 --> I2 + I1
    β22/N, S2 + I2 --> 2I2
    γ, I1 --> R1
    γ, I2 --> R2
end

# T9 Closed host–vector model with infected-vector death         → L1
@reaction_network begin
    βhv/Nh, Sh + Iv --> Ih + Iv
    βvh/Nh, Sv + Ih --> Iv + Ih
    γ, Ih --> Rh
    μ, Iv --> ∅
end

# T10 SIRS                                                       → L2, classic
@reaction_network begin
    β/N, S + I --> 2I
    γ, I --> R
    ω, R --> S
end

# T11 Seasonal forcing                                           → L2, classic (needs §4.4)
@reaction_network begin
    β*(1 + ε*cos(ν*t))/N, S + I --> 2I
    γ, I --> R
end

# T12 Saturating incidence                                       → L2, classic
@reaction_network begin
    β*I/(1 + α*I), S --> I
    γ, I --> R
end

# T13 Vaccination                                                → L2, classic
@reaction_network begin
    β/N, S + I --> 2I
    γ, I --> R
    ν, S --> V
end

# T14 Births and deaths, frequency dependence                    → L2, classic
@reaction_network begin
    μ*(S + I + R), ∅ --> S
    β/(S + I + R), S + I --> 2I
    γ, I --> R
    μ, S --> ∅
    μ, I --> ∅
    μ, R --> ∅
end

# T15 Two strains with strain-specific latent compartments       → L2 (L1.5 fails)
@reaction_network begin
    β1/N, S + I1 --> E1 + I1
    β2/N, S + I2 --> E2 + I2
    σ, E1 --> I1
    σ, E2 --> I2
    γ, I1 --> R
    γ, I2 --> R
end

# T16 Treatment capacity                                         → L2, classic = false
@reaction_network begin
    β/N, S + I --> 2I
    γ*K/(K + I), I --> R
end

# T17 Pair formation                                             → unsupported
@reaction_network begin
    κ, S + I --> P
end

# T18 Dimerisation                                               → unsupported
@reaction_network begin
    k, 2X --> Y
end

# T19 Environmental reservoir (§6.2)                             → L2, classic; L1 with the extension
@reaction_network begin
    ξ, I --> I + W
    δ, W --> ∅
    β, S + W --> I + W
    γ, I --> R
end

# T20 Absorbing infectious compartment                           → L2; reasons must name L1.7
@reaction_network begin
    β/N, S + I --> 2I
end

# T21 Non-exponential dwell (§7.7)                               → L1, with a semi-Markov progression
@reaction_network begin
    β/N, S + I --> E + I
    σ, E --> I, [misc = (dwell = :gamma, shape = 3.0)]
    γ, I --> R, [misc = (dwell = :gamma, shape = 2.0)]
end
```

Every model also needs a unit test asserting the **reasons** list, not just the level.

---

## 9. Validation plan

Use fixed seeds (StableRNGs.jl for tests). For statistical tests use a small α (1e-3), chosen up front, so that runs with fixed seeds are not flaky.

### 9.1 Classification

Every model in §8 gets its expected level, `classic` flag and reasons.

### 9.2 Exact SIR final size (Markov, frequency dependent)

Compute the exact distribution on the embedded jump chain, with $R_0 = \beta/\gamma$. From state (s, i), the probability that the next event is an infection is $\beta s/(\beta s + \gamma N)$.

```julia
# Sketch — not run.
function sir_final_size_exact(n, m, R0)      # N = n + m, no initial removed
    N  = n + m
    P  = zeros(n + 1, n + m + 1)             # P[s+1, i+1] = P(visit state (s, i))
    P[n + 1, m + 1] = 1.0
    pz = zeros(n + 1)                        # pz[z+1] = P(Z = z)
    for s in n:-1:0
        pinf = R0 * s / (R0 * s + N)
        for i in (n + m - s):-1:1
            w = P[s + 1, i + 1]; w == 0 && continue
            P[s + 1, i] += w * (1 - pinf)             # recovery:  (s, i) → (s, i-1)
            s > 0 && (P[s, i + 2] += w * pinf)        # infection: (s, i) → (s-1, i+1)
        end
        pz[n - s + 1] = P[s + 1, 1]
    end
    return pz
end
```

- **Grid:** N ∈ {10, 50, 200}; m ∈ {1, 5}; R0 ∈ {0.8, 1.5, 3}.
- **Replicates:** 10^5 per setting.
- **Test:** χ² goodness of fit (HypothesisTests `ChisqTest(counts, probs)`), merging bins with expected count below 5. Also report total-variation distance.

Run this for both the Level-1 fixed point and the Level-2 engine.

### 9.3 General infectious periods: Ball's triangular system

For n ≤ 30, solve the system in §1.1 in `BigFloat` (e.g. `setprecision(BigFloat, 1024)`). Do it for:
- Gamma(k) with $\phi(\theta) = (1 + \theta/(k\gamma))^{-k}$
- fixed duration with $\phi(\theta) = e^{-\theta/\gamma}$.

Compare with Sellke final sizes from models that use the §7.7 dwell specs.

### 9.4 Comparison with Catalyst's SSA

For each L1 and L2 test model with exponential durations, simulate 10^4 to 10^5 trajectories from `JumpProblem` and from the Sellke engine. Compare:

| Quantity | Test |
|---|---|
| Final size (L1, closed models) | Two-sample χ² on a contingency table |
| I(t) at fixed times, e.g. t ∈ {5, 10, 20} | Two-sample χ² (counts are discrete) |
| Peak prevalence | Two-sample χ² |
| Peak time, extinction time (continuous) | `ApproximateTwoSampleKSTest` or `KSampleADTest` |

T11 needs the SSA with time-dependent rates (§5).

### 9.5 Pathwise identity across engines

For Level-1 models with randomness keyed as in §7.6, the Level-1 fixed point and the Level-2 engine must return **identical** final sizes for the same seed. This is a strong test of indexing and of the engine.

### 9.6 Coupling properties

For fixed randomness and a grid of β values, final size must be non-decreasing in β. Test this for T2, T4 and T8, with B scaled by a common factor and also entry by entry. `beta_interval` must contain β exactly when the simulated final size equals z.

### 9.7 Erlang equivalence

T21 with integer shapes must match, in distribution, the model where each gamma stage is replaced by an explicit chain of k exponential compartments with rate k·rate. Test final sizes (χ²) and peak times (KS).

### 9.8 Latent-period invariance

The final-size distribution of T4 must not depend on σ, and must equal SIR with a Gamma(2, scale = 1/(2γ)) infectious period. Test several σ values, including very small and very large ones.

### 9.9 Conservation and sanity

- In closed models, $\sum_X x_X$ is constant at every recorded time.
- Counts are never negative.
- With no infectious individuals, no infections occur.

### 9.10 Performance

- Final size for N = 10^6 and R0 < 1 must take time proportional to Z, not N (Rényi).
- Report events per second for the Level-2 engine against `SSAStepper` on T2 and T14.

---

## 10. Pitfalls and edge cases

1. **`N` as a parameter.** Frequency dependence written as `β/N` with `N` a parameter is only correct if N equals the actual total. Warn when `N ≠ sum(u0)` for closed models. In open models use `β/(S + I + R)` (Level 2).
2. **Combinatoric rate laws.** `2X` substrates get X(X−1)/2 when combinatoric rate laws are on. Always use the system's setting (`Catalyst.get_combinatoric_ratelaws(rn)`) so that results match the SSA.
3. **Symbolic equality.** Use `isequal`, never `==`.
4. **Symbolic simplification is fragile.** Use numeric probing for linearity (§7.3).
5. **`misc` metadata and parameters.** Symbolic parameters stored in `misc` are invisible to Catalyst (§7.7).
6. **Non-exponential initial conditions.** For people who start in a compartment with a non-exponential dwell time, offer two conventions:
   - `:fresh`: full dwell from t = 0.
   - `:equilibrium`: residual-life distribution with density $\bar F(r)/E[T]$.

   Default to `:fresh` and document it. Exponential dwell times need no choice.
7. **Initial cohort with several groups.** The Rényi stream is valid only when the driven compartment has a single exit group. Otherwise give each cohort member explicit thresholds. Re-entrants with threshold Λ + Exp(1) can be merged with a cohort stream through a heap: the cohort's remaining order statistics are unaffected by entrants.
8. **Zero hazards.** If every hazard is 0 and the event queue is empty, the run has finished. Treat ∞ consistently and never divide by zero.
9. **Precision of Λ.** In long Level-2 runs with re-entry, Λ grows without bound. Float64 is fine for typical horizons. Optionally subtract the group's minimum threshold from all stored thresholds every so often.
10. **Absorbing infectious compartments** (L1.7) cause infinite pressure; reject them.
11. **Duplicate reactions** with the same (source, destination, catalysts) are allowed; their κ values add.
12. **Zero-rate reactions** after substitution must be dropped before rank and dependency checks.
13. **Integer initial conditions.** `u0` must contain non-negative integers.
14. **Shed species (§6.2).** Trajectory cost grows with the number of particles.
15. **Classic-flag heuristic.** The limitation in §4.2 must appear in the docstring.

---

## 11. References (DOIs checked against Crossref)

- Anderson, D. F. (2007). A modified next reaction method for simulating chemical systems with time dependent propensities and delays. *Journal of Chemical Physics* 127(21):214107. https://doi.org/10.1063/1.2799998
- Anderson, D. F. & Kurtz, T. G. (2015). *Stochastic Analysis of Biochemical Systems.* Springer. https://doi.org/10.1007/978-3-319-16895-1
- Andersson, H. & Britton, T. (2000). *Stochastic Epidemic Models and Their Statistical Analysis.* Lecture Notes in Statistics 151. Springer. https://doi.org/10.1007/978-1-4612-1158-7
- Ball, F. (1985). Deterministic and stochastic epidemics with several kinds of susceptibles. *Advances in Applied Probability* 17(1):1–22. https://doi.org/10.2307/1427049
- Ball, F. (1986). A unified approach to the distribution of total size and total area under the trajectory of infectives in epidemic models. *Advances in Applied Probability* 18(2):289–310. https://doi.org/10.2307/1427301
- Ball, F. & Clancy, D. (1993). The final size and severity of a generalised stochastic multitype epidemic model. *Advances in Applied Probability* 25(4):721–736. https://doi.org/10.2307/1427788
- Ball, F. & Donnelly, P. (1995). Strong approximations for epidemic models. *Stochastic Processes and their Applications* 55(1):1–21. https://doi.org/10.1016/0304-4149(94)00034-Q
- Ball, F. & Lyne, O. D. (2001). Stochastic multi-type SIR epidemics among a population partitioned into households. *Advances in Applied Probability* 33(1):99–123. https://doi.org/10.1239/aap/999187899
- Ball, F., Mollison, D. & Scalia-Tomba, G. (1997). Epidemics with two levels of mixing. *Annals of Applied Probability* 7(1):46–89. https://doi.org/10.1214/aoap/1034625252
- Ball, F. & Neal, P. (2002). A general model for stochastic SIR epidemics with two levels of mixing. *Mathematical Biosciences* 180(1–2):73–102. https://doi.org/10.1016/S0025-5564(02)00125-6
- Ball, F. & O'Neill, P. (1999). The distribution of general final state random variables for stochastic epidemic models. *Journal of Applied Probability* 36(2):473–491. https://doi.org/10.1239/jap/1032374466
- Black, A. J. & Ross, J. V. (2015). Computation of epidemic final size distributions. *Journal of Theoretical Biology* 367:159–165. https://doi.org/10.1016/j.jtbi.2014.11.029
- Britton, T. (2010). Stochastic epidemic models: a survey. *Mathematical Biosciences* 225(1):24–35. https://doi.org/10.1016/j.mbs.2010.01.006
- Diekmann, O., Heesterbeek, H. & Britton, T. (2013). *Mathematical Tools for Understanding Infectious Disease Dynamics.* Princeton University Press. https://doi.org/10.23943/princeton/9780691155395.001.0001
- Gibson, M. A. & Bruck, J. (2000). Efficient exact stochastic simulation of chemical systems with many species and many channels. *Journal of Physical Chemistry A* 104(9):1876–1889. https://doi.org/10.1021/jp993732q
- Gillespie, D. T. (1977). Exact stochastic simulation of coupled chemical reactions. *Journal of Physical Chemistry* 81(25):2340–2361. https://doi.org/10.1021/j100540a008
- House, T., Ross, J. V. & Sirl, D. (2013). How big is an outbreak likely to be? Methods for epidemic final-size calculation. *Proceedings of the Royal Society A* 469(2150):20120436. https://doi.org/10.1098/rspa.2012.0436
- Hurtado, P. J. & Kirosingh, A. S. (2019). Generalizations of the 'Linear Chain Trick': incorporating more flexible dwell time distributions into mean field ODE models. *Journal of Mathematical Biology* 79(5):1831–1883. https://doi.org/10.1007/s00285-019-01412-w
- Kenah, E. & Robins, J. M. (2007). Second look at the spread of epidemics on networks. *Physical Review E* 76(3):036113. https://doi.org/10.1103/PhysRevE.76.036113
- Kypraios, T., Neal, P. & Prangle, D. (2017). A tutorial introduction to Bayesian inference for stochastic epidemic models using Approximate Bayesian Computation. *Mathematical Biosciences* 287:42–53. https://doi.org/10.1016/j.mbs.2016.07.001
- Lefèvre, C. & Picard, P. (1990). A non-standard family of polynomials and the final size distribution of Reed–Frost epidemic processes. *Advances in Applied Probability* 22(1):25–48. https://doi.org/10.2307/1427595
- Lloyd, A. L. (2001). Realistic distributions of infectious periods in epidemic models: changing patterns of persistence and dynamics. *Theoretical Population Biology* 60(1):59–71. https://doi.org/10.1006/tpbi.2001.1525
- Loman, T. E., Ma, Y., Ilin, V., Gowda, S., Korsbo, N., Yewale, N., Rackauckas, C. & Isaacson, S. A. (2023). Catalyst: Fast and flexible modeling of reaction networks. *PLOS Computational Biology* 19(10):e1011530. https://doi.org/10.1371/journal.pcbi.1011530
- Ludwig, D. (1975). Final size distribution for epidemics. *Mathematical Biosciences* 23(1–2):33–46. https://doi.org/10.1016/0025-5564(75)90119-4
- Neal, P. (2012). Efficient likelihood-free Bayesian computation for household epidemics. *Statistics and Computing* 22(6):1239–1256. https://doi.org/10.1007/s11222-010-9216-x
- Rackauckas, C. & Nie, Q. (2017). DifferentialEquations.jl – a performant and feature-rich ecosystem for solving differential equations in Julia. *Journal of Open Research Software* 5(1):15. https://doi.org/10.5334/jors.151
- Sellke, T. (1983). On the asymptotic distribution of the size of a stochastic epidemic. *Journal of Applied Probability* 20(2):390–394. https://doi.org/10.2307/3213811
