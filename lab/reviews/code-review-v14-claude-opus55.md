# Sellke.jl Round 14 audit (HEAD `3546359`)

**Result: 0 Critical, 1 High, 7 Medium, 12 Low.** Five are regressions from Round 13: H1(a), M2, M6, L1 and L2. M1, M2, L1 and L2 are all in `volterra_limits.jl` and could be fixed together.

- **Not executed:** this was a read-only session, so every number below is hand-derived and no reproducer has been run.
- **Coverage:** the Round 13 source diff, all of `src/`, `ext/` and `docs/src/`, the README and all 29 vignettes.
- **Novelty:** I searched the v1–v13 reviews, and findings already raised are marked. I did not read the other v14 reports, but one search displayed a single line of the Gemini one. It concerned the code in L4, which I had already recorded.

Reproducers assume `using Catalyst, Distributions, Sellke`.

## Critical Bugs

None.

## High Bugs

### H1. Dwell exits with zero rate are not treated as switched off, so people stay stuck after the exit is turned on

**Where:** `src/solvers/hybrid.jl:704-709`, with the exit compiled at `src/distributions.jl:2372-2381`.

**Cause:** `_is_auto_spec_inactive` recognises only `nothing`, `:absorbing` and zero-rate `:markov`. With γ = 0, `~ Exponential(1/γ)` (also `Gamma(k, 1/γ)` and `Weibull(k, 1/γ)`) compiles to `:competing` with an infinite-scale distribution and total rate 0. A plain zero rate is dropped at line 2386. Exits touched by an intervention are not pruned (`classify.jl:741-750`), so the two spellings behave differently:

- **(a) Regression from R13-H1.**
  - The draw is τ = Inf, so occupants are stored with `from_inactive = false` (`hybrid.jl:3775-3784`, `discrete.jl:1589-1599`).
  - The activation loops then skip them for good (`hybrid.jl:3931-3951`, `discrete.jl:1734-1754`).
  - On→off→on with `carry_autonomous = true` sticks the same way (`hybrid.jl:3435, 3532`).
- **(b) Pre-existing.**
  - With `carry_autonomous = true`, switching on such an exit beside a finite one does nothing for people already in the compartment.
  - `_carry_event_heap` (`hybrid.jl:3392-3413`, composite `3493-3510`) treats the old `Exponential(Inf)` as a running clock.
  - `logccdf(Exponential(Inf), Inf)` is NaN, so the carried time is Inf (`distributions.jl:1180-1184`). A plain rate takes the "brand-new exit" path at 3416 and works.

**Reproducer:**
```julia
rn = @sellke_network begin
    @parameters γ
    @species I(t) R(t)
    (~ Exponential(1/γ)), I --> R
end
prob = SellkeProblem(rn, [:I => 50, :R => 0], (0.0, 60.0), [:γ => 0.0];
                     interventions = [ScheduledIntervention(5.0, :γ => 1.0)])
solve(prob, SellkeHybrid()).u[end][1]              # 50; should be 0
solve(prob, SellkeDiscrete(; dt = 0.5)).u[end][1]  # 50; should be 0

rn2 = @sellke_network begin
    @parameters τ
    @species I(t) R(t) Q(t)
    (~ Gamma(3.0, 5.0)), I --> R
    (~ Exponential(1/τ)), I --> Q
end
prob2 = SellkeProblem(rn2, [:I => 1000, :R => 0, :Q => 0], (0.0, 30.0), [:τ => 0.0];
    interventions = [ScheduledIntervention(1.0, :τ => 5.0; carry_autonomous = true)])
solve(prob2, SellkeHybrid()).u[end][3]             # 0; a plain `τ, I --> Q` gives ≈ 998
```

**Fix:** in the compiler (2372-2381, and external exits at 2239-2245), skip non-time-dependent exits with no finite mass, as line 2386 does for zero rates. `cdf(d, floatmax(Float64)) == 0` is a suitable test. This fixes both (a) and (b). Do not reuse `_dist_has_finite_mass` (`classify.jl:1155-1170`) unchanged, because it returns true for `Exponential(Inf)`.

## Medium Bugs

### M1. `to_volterra_fclt` throws `BoundsError` for many ordinary step sizes

**Where:** `src/volterra_limits.jl:730, 747`, with `392-393`.

**Cause:** line 730 rebuilds the grid from `flln.dt`, which is already (t1−t0)/n, and recomputing the ceiling can give n+1. For n = 49, fl(1/49) is low by a relative 23·2⁻⁵⁸. Its reciprocal therefore rounds to 49.00000000000001 and the ceiling gives 50.

**Reproducer:**
```julia
rn = @reaction_network begin
    β / N, S + I --> 2I
    γ, I --> R
end
prob = SellkeProblem(rn, [:S => 95, :I => 5, :R => 0], (0.0, 1.0),
                     [:β => 0.5, :γ => 0.2, :N => 100.0])
to_volterra_fclt(prob; dt = 0.0205)   # reads index 51 of a 50-element vector
```
`dt = 0.165` on (0, 8) and `dt = 0.33` on (0, 16) fail the same way.

**Fix:** `st = _extract_volterra_setup(prob, dt)`, using the original `dt`.

### M2. The FCLT gives zero variance for people who leave through an atom at t = 0 (regression from R13-M3)

**Where:** `src/volterra_limits.jl:746-752, 899, 947, 959`.

**Cause:** the FLLN now routes zero-atom mass at t = 0 and uses an adjusted cohort vector (479-501). The FCLT still uses the raw `prob.u0`, and it adds no variance for the random split at t = 0.

**Reproducer:** `E --> I ~ Dirac(0.0)`, `I --> R` at rate 0.2, E(0) = 100, S(0) = 0.
- `sd[:I]` is 0 at all times. I(t) is Binomial(100, e^(−0.2t)), so the sd should be 5 at t = 5·ln 2.
- With a single exit `DiscreteNonParametric([0, 3], [0.3, 0.7])` and 100 people, the sd on (0, 3) should be 4.58, and the code gives 0.

**Fix:** return the adjusted cohort vector from the FLLN and use it here. Seed `δS_init` and the destination cohorts with the t = 0 binomial or multinomial noise.

### M3. Zero-weight branches still fire after conversion, and bias R0

**Where:** `src/convert.jl:1353-1367`, `src/distributions.jl:2212-2220`, `ext/SellkeReproductiveNumbersExt.jl:81-91`.

**Cause:** a branch with weight 0 is matched but left out of `branch_rx_idxs`. `replaced_rx_idxs` is built from that list, so the original reaction is emitted again at its Catalyst rate. DSL `@branch` sets that rate to 0, but `with_sellke(...; branches)` keeps the original. ODE, SDE, Jump, PDMP and Discrete conversions are all affected.

**Reproducer:**
```julia
rn = @reaction_network begin
    β / N, S + I --> 2I
    γ1, I --> R
    γ2, I --> D
end
rn2 = with_sellke(rn; branches = BranchSpec(:I, [:a, :b], Union{Symbol,Nothing}[:R, :D],
    Any[p -> 1.0, p -> 0.0], Any[p -> Gamma(2.0, 1.0), p -> Gamma(2.0, 1.0)], Symbol[], ""))
```
- With γ2 = 0.2, native solvers give D = 0. `ODEProblem(prob; expand_erlang = true)` sends 1 − (1/1.2)² = 30.6% of cases to D.
- With γ1 = 0.5, the next-generation-matrix check passes and R0 comes out as β/0.7 instead of β/0.5.

**Fix:** add every matched branch reaction to `replaced_rx_idxs`. In the extension, require a zero Catalyst rate on zero-weight branches.

### M4. The Erlang chain binomial is labelled exact but is not

**Where:** `src/convert.jl:780-783`, docstring `2155-2157`, step function `1950-2066`.

**Cause:** with `expand_erlang = true`, the status is `:exact_erlang`, "matching `SellkeDiscrete`". `SellkeDiscrete` rounds the whole dwell up once (`discrete.jl:151-160`). The chain moves each person at most one stage per step, so it rounds up k times.

| Dwell, dt = 1 (default) | `SellkeDiscrete` mean steps | Chain mean steps |
|---|---|---|
| `Gamma(2,1)` | 2.50 | 3.16 (+26%) |
| `Gamma(5,1)` | 5.50 | 7.91 (+44%) |

For small dt the excess is about (k−1)·dt/2. The label feeds `can_convert(...; allow_approximate = false)`, and vignette 15 (line 283) recommends this route for Erlang models.

**Reproducer:** `Gamma(2.0, 1.0)` dwell for `I --> R`, S(0) = 0, I(0) = 100_000, tspan (0, 1), dt = 1.
- `last(solve(prob, SellkeDiscrete(; dt = 1.0)).u[end])` is about 26,400.
- `last(solve(prob, SellkeChainBinomial(; dt = 1.0, expand_erlang = true)).u[end])` is 0.

**Fix:** report `:approximate` with an O(dt) caveat and correct the docstring (`test_convert.jl:151` pins the current status). Alternatively, allow several stage moves per step.

### M5. One infection rate with several donors uses infectivity-weighted counts in the denominator

**Where:** `src/solvers/individual.jl:519-537, 989-995`.

**Cause:** for `β*(I1 + κ*I2)/(S + I1 + I2 + R), S --> I1`, no single donor factor can be extracted, so `het_rx_mode` falls back to −1. The whole hazard, denominator included, is then evaluated on `u_eff`. The comment at 460-462 says denominators keep true counts.

**Reproducer:** put `[infectivity = Dirac(0.2)]` on I2, with S = 500, I1 = 0, I2 = 400, R = 100. The denominator is 680 instead of 1000, so the force of infection is 1.47× too high.

**Scope:**
- `SellkeOrderStat` and `SellkeHybrid` are always affected.
- `SellkeIndividual` and `SellkeDiscrete` are affected only off their Level-1 path (`individual.jl:1791-1794`, `discrete.jl:1628-1632`), so solvers disagree on the same model.
- Separate reactions per donor, or a constant `N`, are fine. Round 3 fixed only the single-donor case.

**Fix:** substitute `u_eff` only in the numerator donor terms, or throw when they cannot be separated.

### M6. The age quadrature misses very heavy tails (regression from R13-H7)

**Where:** `src/distributions.jl:1490-1500`, used at 1621, 1667, 1805, 1835 and 1866.

**Cause:** the scale hint is now `min(mean, median)`. With infinite support, all panels sit near the median and the tail falls beyond the last nodes.

**Reproducer:**
```julia
d = MixtureModel([Exponential(0.01), Exponential(1000.0)], [0.9, 0.1])
Sellke._build_age_density_table(a -> ccdf(d, a), Inf, Sellke._dist_scale_hint(d)).total_mass
# ≈ 46.3; should equal mean(d) = 100.009
Sellke._integrate_exp_surv(d, 1e-3)   # ≈ 18.1; exact 50.009
```
The median `:equilibrium` age is about 345 instead of 693, and `@branch` weights under `GrowthAge` are off by about 2.8×.

**Scope:** only extreme tails are affected. `LogNormal(0, 3)` gives 80.2 instead of 90.0, while a mixture with a scale ratio of 2500 is off by only 0.35%.

**Fix:** use the mean whenever it is finite, and the median only as a fallback. By hand, the R13-H7 cases still work: `truncated(Gamma)` has no `mean` method, so it still uses the median, and for `Uniform` the two are equal.

### M7. `truncated(Gamma/LogNormal/Weibull)` dwells crash every solver

**Where:** `src/distributions.jl:2381`; misreported at `src/classify.jl:1257, 1289`.

**Cause:** the compiler calls `mean(d)` unguarded. Distributions 0.25.136 has no `mean` method for these truncated types, so it throws a `MethodError`, even with a `mean_rate` override. The classifier catches the error but then reports "infinite mean sojourn time". Round 13's own `truncated(Gamma)` test calls only an internal function (`test_review_v13_regressions.jl:169-173`). `@branch` dwells are unaffected.

**Reproducer:** `(~ truncated(Gamma(5.0, 1.0), 0.0, 1e6)), I --> R` with any solver.

**Fix:** use `_dist_mean_safe` in all three places. Treat a mean that is still NaN as unknown, not infinite, and store a finite rate, because NaN breaks `_auto_specs_equal`.

## Low Bugs & Doc/Vignette Errors

**L1. The FLLN misroutes initial cohorts when a competing exit has an atom at 0 (regression from R13-M3).** `src/volterra_limits.jl:140, 289`
- **Cause:** step-1 routing weights still include the atom that `p_init0` already routed, but the mass being split excludes it.
- **Reproducer:** I(0) = 100, `I --> R ~ DiscreteNonParametric([0, 10], [0.5, 0.5])`, `I --> D` at rate 1, dt = 0.05. D(5) ≈ 47.34 instead of 49.66.
- **Fix:** exclude atoms at 0 from the `w_i` call only.

**L2. The FLLN loses mass on autonomous cycles with atoms at 0 (regression from R13-M3).** `src/volterra_limits.jl:482-501`
- **Cause:** mass routed back into an already processed compartment is multiplied by its t = 0 survival a second time.
- **Reproducer:** I1 ⇄ I2, both `DiscreteNonParametric([0, 2], [0.5, 0.5])`, I1(0) = 100. The total is 100 at t = 0 and 87.5 from step 1. The correct split is 66.67/33.33.
- **Fix:** solve (I − P₀ᵀ)x = u₀ for the t = 0 throughput, where P₀ holds the t = 0 routing probabilities.

**L3. `_rx_has_explicit_dwell` still differs from the compiler (R13-H3 incomplete).** `src/solvers/discrete.jl:793-794` vs `src/distributions.jl:2067-2069, 2368-2371`
- **Cause:** the compiler also tries the (source, destination) pair for tagged reactions, and ignores pair specs bound to another reaction's tag. This helper does neither. The first mismatch is also at `classify.jl:1213-1218, 1279-1284`.
- **Reproducer (false reject):** take `γ, I --> R, [sellke_role = :recovery]` and add `with_sellke(rn; exits = [(:I => :R) => Geometric(0.3)])`. It compiles, but `SellkeDiscrete(; hazard_mode = :probability)` throws.
- **Reproducer (false accept):** an untagged `μ, I --> R` beside `(~ Geometric(0.3)), I --> R` is accepted, and μ is used as a continuous rate.
- **Fix:** look specs up through `_build_auto_spec_indices` (`diagnostics.jl:886`), tag first and then pair.

**L4. `:equilibrium` silently accepts dwells with infinite mean.** `src/distributions.jl:1545-1553, 1571-1583`
- **Cause:** the generic path throws (1615-1619). The discrete path skips the interval ending at Inf, and `Dirac(Inf)` returns an age of 1.8e308.
- **Reproducer:** `DiscreteNonParametric([2.0, Inf], [0.8, 0.2])` with `initial_condition = :equilibrium` runs, with ages uniform on [0, 2).
- **Fix:** apply the same finite-mean check in both branches when `r == 0`.

**L5. Network hazard is counted twice in a rare recompute path.** `src/solvers/discrete.jl:2401-2423, 2427-2446`
- **Cause:** node j's new compartment is written first (2366-2370). The fallback recompute therefore already includes its new hazard, and line 2438 adds it again.
- **Reproducer:** directed edges 1→3 (w = 1.0) and 2→3 (w = 1e-17), nodes 1 and 2 in I1, `I1 --> I2 ~ Dirac(1.0)`, `I2 --> R ~ Dirac(1000.0)`, β1 = β2 = 0.1, dt = 0.1. Node 3's hazard becomes 0.2 instead of 0.1, so P(still susceptible at t = 11) is 0.122 instead of 0.333.
- **Fix:** skip `src_nb == j` in both recompute loops.

**L6. L1.7 certifies a loop nobody can leave.** `src/classify.jl:1219-1225`
- **Cause:** any finite exit counts as an escape, even one that can never win.
- **Reproducer:** `I1 --> R ~ Dirac(2.0)`, `I1 --> I2 ~ Dirac(1.0)`, `I2 --> I1 ~ Dirac(1.0)` is certified `:final_size`. `final_size` then errors after 10 million hops.
- **Fix:** ignore exits whose minimum exceeds the maximum of a competing exit.

**L7. Household and multilayer discrete solvers never stop on `(0, Inf)` with permanent infectives.** `src/solvers/discrete.jl:2814, 2093`
- **Cause:** the stop test requires no infectious people. Otherwise the loop runs 10,000,000 steps, stores `u` each step and returns `MaxIters`. Well-mixed `SellkeDiscrete` and `SellkeNetwork` stop with `Success`.
- **Reproducer:** `β, S + I --> 2I`, `[:S => 9, :I => 1]`, `(0.0, Inf)`, `[:β => 1.0]`, `SellkeDiscrete(; dt = 1.0, contact = Households([5, 5]; β_global = 0.5, β_local = 1.0))`.
- **Fix:** also stop when the event heap is empty and no susceptible has a finite threshold left.

**L8. MCMC samplers crash on priors without a `mean` method.** `src/inference_ncp.jl:766, 1420`, `src/discrete_methods.jl:594`
- **Cause:** the default start is `mean(prior)`, although `_make_bijection` (`inference_ncp.jl:577-582`) accepts any continuous prior.
- **Reproducer:** a `truncated(Cauchy(0, 1), 0, Inf)` prior in `ncp_elliptical_slice`, `centered_da_mcmc`, `asis_sellke_mcmc` or `discrete_episode_mcmc`. Passing `init_params` avoids it.
- **Fix:** fall back to `quantile(prior, 0.5)`.

**L9. `with_sellke` silently ignores specs that match no reaction (partly known: R1 #1.39, R7-H12).** `src/distributions.jl:2478-2504, 2549-2561`
- **Cause:** only species names are checked. Unmatched branches are skipped (2203) and the remaining weights rescaled (2281).
- **Reproducer:** weights 0.7 to R and 0.3 to D with no `I --> D` reaction send everyone to R.
- **Fix:** throw, as keyed tags already do (2528-2530).

**L10. Docstrings are attached to the wrong function.** Round 10 reported four others.
- **Exported, so `?name` finds nothing:**
  - `compare_interventions` (`sensitivity.jl:383-398`)
  - `adapt_reaction_system` (`adapter.jl:190-205`)
  - `CompiledPropensities` (`adapter.jl:78-85`)
  - `sellke_extend` (`metadata.jl:89-95`)
- **Internal:** `distributions.jl:1502-1507` (from Round 13), `convert.jl:998-1010`, `final_size.jl:140-146`.
- **Cause:** another definition sits between the docstring and its function.
- **Reproducer:** `?compare_interventions`.
- **Fix:** move each docstring directly above its function.

**L11. Vignette 11 has the wrong feedback sign (raised by Codex in Round 9, never fixed).** `vignettes/11_ecological_resilience_hybrid_abm.qmd:119`
- **Cause:** it says resource exhaustion "creates strong positive feedback". In its own equations, more animals mean less resource, higher mortality and fewer animals, which is a stabilising loop.
- **Reproducer:** read line 119 against the equations at line 117.
- **Fix:** write "strong negative (density-dependent) feedback".

**L12. Two docs examples are wrong.**
- **`docs/src/vignette_networks_hybrid.md:25-34`:**
  - **Cause:** it uses `β / N` with β = 0.4 and N = 500, but `SellkeNetwork` treats the coefficient as the per-edge hazard (`network.jl:74-85`).
  - **Reproducer:** the edge hazard is 0.0008, so R0 ≈ 0.03 and the example almost never spreads.
  - **Fix:** use a separate network model with `β, S + I --> 2I` and β ≈ 0.08.
- **`docs/src/vignette_nonmarkovian.md:38-43`:**
  - **Cause:** `u0` and `p` are never defined, so running the block throws `UndefVarError`.
  - **Fix:** define them first.

## Performance & Inefficiencies

1. **Branch weights are recomputed for every initial occupant** (`src/distributions.jl:1822-1823`). Under `GrowthAge(r > 0)` with `@branch`, each non-analytic branch costs 384 survival evaluations per person, although the weights depend only on the spec and r. The age tables are cached, but these weights are not. Cache them the same way.
2. **`to_volterra_fclt` builds all its kernels twice** (`src/volterra_limits.jl:729-730`), once inside `to_volterra_flln` and once directly. Sharing one setup removes the duplicate and also fixes M1.
