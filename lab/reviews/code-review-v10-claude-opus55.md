Four source sweeps are still running. The fifth (vignettes and docs) finished, and I've confirmed its findings against the files:

- **`README.md:26`** points to `vignettes/29_case_study_hospital_outbreak.qmd`, which doesn't exist. The actual file is `29_mass_asymptomatic_testing_and_control.qmd`.
- **`docs/src/index.md:27-30`** groups the vignettes into Parts that don't match `vignettes/manifest.jl`. For example, it lists vignettes 9, 10, 14, 16, 17, 18, 19 and 24 under the wrong Parts, and calls vignette 29 a "hospital outbreak case study".
- **Vignette 21, line 15** says `compare_interventions` reports "exact paired CIs". The code computes a normal approximation (mean ± 1.96·SE).

My own checks since the last update add these, all from reading the code (Julia is blocked here):

- **New, existed before Round 9:** in deterministic mode, an agent gets the same infection threshold and the same threshold for any other exit from S (e.g. vaccination or death). As a result, `deterministic_sellke` can report zero vaccinations in an SIR-plus-vaccination model when it runs through the individual or hybrid engine. That happens with `engine = :individual`, with heterogeneous susceptibility, or with interventions present. The default engine for the same model gives a substantial number.
- **New, existed before Round 9:** `retrospective_counterfactual` applies a population pulse twice if the pulse falls exactly at `t_intervene`.
- **Confirmed:** the `compare_interventions` coupling fix only takes effect when the method is left on auto. With an explicit `SellkeHybrid()` and a pulse in one arm, the two arms stop sharing randomness. The estimate stays unbiased but loses its variance reduction.
- **Confirmed:** the earlier findings on the deterministic noise index (dwell draws collapsing, and crashes past 256 steps), the `coupled_fd_gradient` guard, and vignette 29 saying "four regimes" when it has five.
- **Checked, no bugs:** the gradient, cavity and message-passing code, the discrete-time methods, and the Sobol and split-coupling code.

I'll write the full report once the remaining four sweeps finish and I've checked what they find.

The DSL/adapter/convert sweep has finished. I checked each of its findings against the code, and all four hold:

- **Medium:** in `src/adapter.jl:125`, `_species_symbol` cuts the name at the wrong byte offset. Any species whose name ends in a non-ASCII character before `(t)` (`I₁`, `Eα`) throws a `StringIndexError` when the problem is built. No test or vignette uses such names.
- **Medium:** in `src/convert.jl:2159–2231`, `DiscreteProblem(prob; dt)` stores `dt` only for its own solver and never passes it on. The docstring and vignette 15 suggest `FunctionMap()`, which then steps with its default `dt = 1`. Any `dt ≠ 1` silently runs on the wrong time scale.
- **Medium:** in `src/convert.jl:481–492`, the Markov surrogate for `@branch` plus an external exit ignores the race between the two clocks. For a fixed 10-day period against a 0.1/day exit, it routes 50/50 instead of 37/63 and has mean stay 5.0 instead of 6.32. The same model written as two competing exits gets the exact rates.
- **Low:** in `src/problem.jl:247`, `remake(prob; u0 = [:I => 20])` fills the unspecified species from the model's declared defaults, not from `prob.u0`.

Its performance notes also check out: a global lock is held while the age table is built (`distributions.jl:1369`), and the ODE right-hand side allocates on every call (`convert.jl:1761/1764`).

Three sweeps are still running: the individual/hybrid/interventions solvers, the discrete/network/RTC/final-size solvers, and diagnostics/tree/oracles/low-rank/ext. I'll check their findings and then write the full report.

The diagnostics/tree/oracles/low-rank/ext sweep has finished. I checked its claims against the code:

- **Confirmed, Medium:** an empty transmission tree, with no error, under `exit_grouping = :combined` whenever the susceptible class also has a non-infection exit. In that mode every such class is grouped with `is_infection_group = false`, so founders and every infection are skipped (`individual.jl:286`, `:1331`, `:1388`, `:1728`; the same pattern is in `discrete.jl`). There is no guard against it.
- **Confirmed, Low:** `ext/SellkeJumpProcessesExt.jl:212` reads `prob.noise.seed` and `prob.noise.replicate` directly. Those fields exist only on `SellkeNoise`, so the other noise types (`Split`, `QMC`, `Deterministic`, `Gaussian`) crash there. The core code uses the `_noise_seed` and `_noise_replicate` accessors instead.
- **Confirmed, Low:** in `src/lowrank_epn.jl:735`, `floor(Int, log(u)/-rate_j)` throws `InexactError` when the global edge rate is about 1e-19 or smaller. This only happens on the N > 500 path.
- **Confirmed, Low:** four public docstrings sit above private helpers, so `?sellke_residuals`, `?build_ctmc_oracle`, `?to_newick` and `?next_generation_matrix` show nothing. The locations are `diagnostics.jl:65`, `oracles.jl:97`, `tree.jl:224` and `SellkeReproductiveNumbersExt.jl:6`.
- **Partly confirmed, packaging:** the installed `PiecewiseDeterministicMarkovProcesses` 0.0.12 requires `JumpProcesses = "^9.2"`, while the resolved Catalyst 17.2.0 requires `JumpProcesses = "10"`. So the PDMP extension can't be loaded in the repo's own environment. I couldn't check whether Catalyst 17.0 or 17.1 would allow a downgrade.
- **Plausible but not filed:** the `sellke_residuals` misclassification under `:combined` when an import reaction has the same stoichiometry as an infection. The configuration is too narrow to file.

Two sweeps are still running: the individual/hybrid/interventions solvers, and the discrete/network/RTC/final-size solvers.

The discrete/network/RTC/final-size sweep has finished. I checked all four of its findings against the code, and they hold:

- **F1, Medium:** with `SellkeDiscrete(hazard_mode = :probability)` on a `MultiLayer`, a layer whose pair probability is 1 gives an infinite hazard (`network.jl:1321`). With `β_global > 0` that becomes an infinite exposure `A[i]`, and the heap key `Q[i] − A[i] = −Inf` (`discrete.jl:2085–2087`). The pop loop then breaks on `!isfinite(q_top)` (`:2094`). That node is never infected, and the `−Inf` stays at the top of the heap, so every later infection in the run is blocked. The branch without global mixing (`:2113`) handles this correctly.
- **F2, Medium:** network founders are assigned from the first classification pass, `sc.autonomous` (`network.jl:276`, `:854`; `discrete.jl:1819`, `:2510`). A class whose only infection reaction is dropped at a zero rate, such as a perfect vaccine `(1−VE)β, V + I --> 2I` with VE = 1, is in neither list. Its individuals are therefore labelled S and can be infected, which drives u[S] negative.
- **F3, Low:** when a node recovers straight back to S (SIS) on the continuous network engine, `update_neighbors!` runs before `node_comp[j] = s_sp` (`network.jl:725` vs `:731`). If a neighbour's in-rate cancels to zero or below, `_recompute_λ_in` adds the recovering node's hazard back. The other two branches set `node_comp` first.
- **F4, Medium:** event times are computed as `t_next + τ_d` (`discrete.jl:1211`) and compared against `t0 + k·dt` with an absolute tolerance of `1e-12` (`:1157`, `:2262`, `:2850`). For |t| ≥ 2¹⁴, half a ulp is about 1.8e-12, so the tolerance does nothing. An event that lands one ulp late is then deferred by a whole step. This matters with calendar-time origins such as t0 = 20000.

One sweep is still running: the individual/hybrid/interventions solvers.

No repository files were modified.

Julia, Bash (beyond early `git show`/`ls`) and web access were all denied in this session, so none of the counterexamples below has been run. I confirmed each one by tracing the code at HEAD `b709b20` and computing the expected values by hand. Findings from sub-agents were re-read against the source before inclusion, and any I couldn't confirm were dropped. Where a result depends on the seed or on floating-point rounding, I say so.

## Critical Bugs

None.

## High Bugs

**H1. Round 9 regression: deterministic dwell draws are identical within each agent** (`src/noise.jl:563–573`, `:590–593`)
- **Cause:** `_det_draw_index` puts the agent rank `lo` in bits 0–27 and `cls`/`step`/`sub_id` at bit 28 and above. `LANE_DWELL` uses the base-2 radical inverse (`:592–593`), which mirrors the bits, so everything at bit 28 and up changes the result by less than 2⁻²⁸.
- **Effect:** under `DeterministicSellke`'s default `dwell_mode = :stratified` (`deterministic.jl:37`), all dwell draws for one agent get the same uniform. That covers every competing clock (sub = k, `distributions.jl:916`), every Markov hop (step = hop_step, `:907`), and the `:composite` branch and external clocks (sub 0 vs 1000+e). Clocks that should be independent become perfectly correlated.
- **Repro A:** `~Gamma(2, 2.0), I --> R` plus `~Gamma(2, 4.0), I --> D` under `deterministic_sellke`. With the same uniform, T_D = 2·T_R, so D stays at 0. The correct answer is P(D) = P(Beta(2,2) < 1/3) = 7/27 ≈ 0.26.
- **Repro B:** SEIR with σ = γ = 0.2 and R₀ = 2.5. The E and I dwells come out identical, so the growth rate solves (1+5r)(1+10r) = 2.5, giving r ≈ 0.079. The correct equation is (1+5r)² = 2.5, giving r ≈ 0.116.
- Single-dwell SIR (vignette 16) is unaffected. `test/test_review_v9_regressions.jl:13–48` only checks that the index is unique for steps 1–4, which is why this got through.
- **Fix:** scramble the tag into the index before taking the radical inverse.

**H2. Round 9 regression: `DeterministicSellke` throws once any `step` passes 256** (`src/noise.jl:559–560`)
- **Cause:** several callers pass a running counter or an agent rank as `step`:
  - entry counter `entry_fire_idx`: `order_stat.jl:357`, `individual.jl:1502`, `hybrid.jl:2788`
  - agent rank in the heterogeneous-susceptibility draw: `individual.jl:664`
  - re-entry counters: `individual.jl:763`, `:778`
  - pulse draws: `:752`
  - CHV budget counter: `hybrid.jl:1971`, `:2004`
  - the `:midpoint` fallback when k > S₀: `noise.jl:648`
- **Repro A:** SIR with births (`μ*N, ∅ --> S`) under `deterministic_sellke`. On the 256th entry it throws `ArgumentError: stage index 257 exceeds 8-bit limit (256)`.
- **Repro B:** `S(t) [susceptibility = Gamma(2.0, 0.5)]` with S₀ = 300. This routes to SellkeIndividual (`deterministic.jl:98–107`) and throws at agent 257.
- The previous Cantor pairing had no such limit.

**H3. Round 9 regression: `coupled_fd_gradient` rejects models it supports** (`src/gradients.jl:533–538`)
- **Cause:** a guard copied from `score_function_gradient` throws on `@flow`, any interventions, infectivity/susceptibility kernels, and an infinite `tspan[2]`. The `:sellke`/`:independent` paths (`:570–582`) only re-solve under shared `SellkeNoise` and handle all of these. The docstring (`:515`) still promises non-Markovian support.
- The error message names `score_function_gradient` and tells the user to "use `coupled_fd_gradient`", which is the function that just threw.
- **Repro:** an SIR problem with `interventions = [ScheduledIntervention(5.0, [:β => 0.2])]`, then `coupled_fd_gradient(prob, :γ, sol -> sol[:R][end])` throws ArgumentError.
- **Fix:** delete the guard; `:split` keeps its own check at `:552–553`.

**H4. Existed before Round 9: deterministic thresholds are shared across exit groups** (`src/noise.jl:651–677`)
- **Cause:** the closed-form `LANE_Q_IND` threshold uses `k = step` and `S0 = class_n_sus[lo]` and never reads `sub_id`. Per-agent pools call `draw_exp(noise, LANE_Q_IND, c_idx, g_loc−1, ag)` (`individual.jl:671`; the hybrid and discrete engines use the same code). Each agent therefore gets the same threshold for infection and for every non-infection exit, and whichever cumulative hazard is larger always wins.
- **Repro:** `β/(S+I+R+V), S + I --> 2I; γ, I --> R; ν, S --> V` with S = 200, I = 5, β = 0.5, γ = 0.25, ν = 0.01, tspan (0, 100), solved with `deterministic_sellke(prob; engine = :individual)`.
  - The infection hazard stays above νt throughout: its initial slope is 0.0122 > 0.01, and its final value ≈ 1.59 exceeds ν·100 = 1.0.
  - So V(100) = 0 exactly. The default OrderStat engine gives V ≈ ∫νS dt, which is several dozen.
- The default `engine = :auto` hits this too whenever the model has interventions (routed to the hybrid engine) or heterogeneous susceptibility.
- **Fix:** use the closed form only for sub = 0, or permute k per group.

**H5. Existed before Round 9: `CHVInversion` silently drops `[threshold]` crossings** (`src/solvers/hybrid.jl:1985`, `:1998`; root finder at `:461–468`)
- **Cause:** the root finder reports a hit once |g| ≤ abstol + reltol·|g₁−g₀|. With the defaults (`:132–133`) that is about 3e-6, so it can stop with g slightly negative. `_step_chv!` then accepts the crossing only if v ≥ −1e-9·max(1, |rq|), about −2.8e-8. Anything in between falls through to `(t_limit, :limit)`. Time jumps to t_limit, the hazard is integrated only up to `y_end[1]`, and the transition never fires. When t_limit = t_end the run still reports Success.
- **Repro:** the larval model in `test/test_clocks_and_ng.jl:282–291` (q = 0, τ = 28, α = 0, μA = 0, L = 5, tspan (0, 35)) with `SellkeHybrid(CHVInversion())`. On seeds where the root-finder iterate lands below zero, L stays at 5; SellkeIndividual matures every larva at t = 28. I couldn't run a seed sweep to measure how often this happens.
- **Fix:** accept v ≥ −tol_g, matching the root finder.

## Medium Bugs

**M1. `DiscreteProblem(prob; dt)` drops `dt` for SciML solvers** (`src/convert.jl:2231`)
- `dt` is stored only in `cb.dt`, where it converts hazards to probabilities. The returned problem doesn't carry it.
- `SellkeChainBinomial` is correct. But `FunctionMap()`, which the docs recommend (`:2156–2157`, `:779`, `:782`, vignette 15:283), steps with dt = 1 and evaluates rates at integer t.
- **Repro:** `γ, I --> ∅` with γ = 1, I₀ = 1000, tspan (0, 10), dt = 0.1. FunctionMap gives E[I(10)] = 1000e⁻¹ ≈ 368; the correct value is 1000e⁻¹⁰ ≈ 0.045.
- **Fix:** forward `dt = dtf` into the returned problem.

**M2. Network founders are misassigned when a driven class's only infection reaction is pruned** (`src/solvers/network.jl:127–160`; callers `:276`, `:854`, `discrete.jl:1819`, `:2510`)
- Only species in the structural autonomous list are placed on nodes; every other node is labelled S.
- A class whose infection rate is zero (βr = 0, or a VE = 1 vaccinated class) is in neither list, so its members become infectable S nodes.
- **Repro:** `β, S+I-->2I; βr, R+I-->2I; γ, I-->R` with βr = 0, `complete_network(10)`, S = 6, I = 1, R = 3. If all nine S-labelled nodes are infected, the run ends with S = −3 and R = 13.

**M3. A probability-1 `MultiLayer` layer plus global mixing blocks all later infections** (`src/solvers/discrete.jl:2085–2094`)
- A layer with probability 1 gives an infinite pair hazard (`network.jl:1310–1330`), so the node's heap key becomes −Inf.
- The pop loop breaks on a non-finite key, so that node is never infected. The −Inf entry stays at the top of the heap and blocks every later pop. The branch without global mixing (`:2113`) handles this correctly.
- **Repro:** `MultiLayer(2, [(groups=[[1,2]], β=1.0, freq_dep=false)]; β_global=0.4)` with S = 1, I = 1, dt = 1. S stays at 1 forever; with β_global = 0 it drops to 0 at step 1.

**M4. `retrospective_counterfactual` applies a pulse at `t_intervene` twice** (`src/sensitivity.jl:639`, `:655–659`)
- `observed_sol(t_int)` takes the value just after t_int (`problem.jl:343`), so it already includes the saved post-pulse state (`hybrid.jl:3926–3928`).
- The baseline arm keeps `prob.interventions`, and the hybrid engine re-applies pulses scheduled at the start time (`:3576–3579`).
- **Repro:** `pulse_pop(:I, 5; at = 30.0)` with `t_intervene = 30.0`. The baseline arm gets +10 I and the alternative arm +5, so the estimated effect is biased.

**M5. Transmission tree is empty under `exit_grouping = :combined`** (`src/solvers/individual.jl:222`, `:286`)
- If S has any non-infection exit, its combined group is not flagged as an infection group. `_compute_infectious_subsystem` (`:900–932`) then has nothing to seed from, and tree recording is skipped (gates at `:1331`, `:1388`, `:1728`; the discrete engine has the same gates).
- **Repro:** `β/N, S+I-->2I; ν, S-->V; γ, I-->R` with `:combined` and `save_transmission_tree = true`. The tree is empty and no warning is raised.

**M6. The `:composite` Markov surrogate doesn't match exit probabilities or mean stay** (`src/convert.jl:481–492`)
- It appends 1/mean(ext) for each external exit to branching rates that were computed as if there were no external exits. This contradicts the docstring's claim of "exact routing / R₀" (`distributions.jl:431–434`).
- **Repro:** `@branch I begin 1.0, ~Dirac(10.0), I --> R end` plus `0.1, I --> D`.
  - Surrogate: q_R = q_D = 0.1, so P(D) = 0.5 and the mean stay is 5.
  - Truth: P(D) = 0.632 and the mean stay is 6.32, so R₀ comes out 21% low.
  - The competing-exit construction gives the exact rates (q_R = 0.058, q_D = 0.1).

**M7. The fixed 1e-12 event tolerance does nothing at calendar-scale times** (`src/solvers/discrete.jl:1157`, `:2262`, `:2850`)
- Grid times are `t0 + step_idx·dt` (`:855`) and event times are `t_next + τ` (`:1211`).
- For |t| ≥ 2¹⁴ = 16384, half an ulp is larger than 1e-12, so adding the tolerance has no effect. An event that rounds one ulp past its grid point is deferred a whole step, lengthening its dwell by dt.
- Time axes counted in days since 1970 (t₀ ≈ 20000 for 2024–26) are affected, e.g. t₀ = 20000, dt = 0.1, `Dirac(0.4)`. Which agents are hit depends on rounding, which I couldn't enumerate without running it.

**M8. `QuadratureInversion` with an `@infectivity` kernel throws `UndefVarError`** (`src/solvers/hybrid.jl:2087`)
- `_eval_kernel_ueff!` isn't defined anywhere in `src/` or `ext/`; only `_update_kernel_u_eff!` exists.
- No guard excludes kernels from Quadrature (the existing guards are at `:3553`, `:3613`, `:3640`).
- **Repro:** the km_sir kernel model from `test/test_hybrid.jl` §4b with `SellkeHybrid(QuadratureInversion())`.

**M9. Non-ASCII species names crash problem construction** (`src/adapter.jl:125`)
- `str[1:(idx-1)]` uses a byte index. For `"I₁(t)"`, the slice `str[1:4]` ends inside the 3-byte `₁` and throws `StringIndexError`.
- **Fix:** `prevind(str, idx)`.

**M10. The Round 9 coupling fix only applies under `SellkeAuto`** (`src/sensitivity.jl:413–425`, `hybrid.jl:3703–3704`)
- With an explicit `alg = SellkeHybrid()`, the arm with a transfer pulse uses per-agent thresholds for the source class, while the other arm uses lazy order-statistic thresholds. The two arms share no thresholds.
- **Repro:** `compare_interventions(prob, nothing, InterventionProgram([transfer_pop(:S => :R, 50; at = 15.0)]), f; alg = SellkeHybrid())` gives a variance-reduction factor of about 1.
- The estimate stays unbiased; only the variance reduction is lost.

## Low Bugs & Doc/Vignette Errors

- `vignettes/29_…qmd:109` says "the four regimes", but `policies` (`:86–92`) has five.
- `README.md:26` links `vignettes/29_case_study_hospital_outbreak.qmd`, which doesn't exist (the file is `29_mass_asymptomatic_testing_and_control.qmd`), and calls it a hospital outbreak case study.
- `docs/src/index.md:27–30` groups vignettes 10, 19 and 24 under Parts III–IV and 9, 14 and 16–18 under Parts V–VI. `manifest.jl` puts 9–10 in II, 14 in III, 16–18 in IV, 19 in V and 24 in VI. Line 30 repeats the "hospital outbreak" label.
- `vignettes/21_…qmd:15` says "exact paired CIs", but `sensitivity.jl:356–371` computes mean ± 1.96·SE, a normal approximation.
- `src/problem.jl:247`: a partial `remake(prob; u0 = [:I => 10])` fills the other species from system defaults (`adapter.jl:505–538`), not from `prob.u0`.
- `ext/SellkeJumpProcessesExt.jl:212` reads `prob.noise.seed` directly. Deterministic, QMC and split noise types have no `seed` field, so this throws FieldError. The core code uses `_noise_seed` (`convert.jl:2217`).
- `src/lowrank_epn.jl:735`: `floor(Int, log(u)/log1mp)` throws InexactError when rate_j ≲ 7e-20 (only on the N > 500 path).
- `src/solvers/network.jl:725` vs `:731`: in the SIS recover-to-S branch, `update_neighbors!` runs before `node_comp[j] = s_sp`. The fallback recompute at `:439–451` can then add back the recovering node's own hazard. This needs zero or ulp-level residual rates to trigger.
- `src/solvers/hybrid.jl:2955–2964`: if the `maxevents`-th event absorbs the system, the run returns `MaxIters` and leaves the trailing `saveat` points unfilled. `individual.jl:1200–1245` checks absorption first and is correct.
- `src/solvers/hybrid.jl:195–196`: the positional `SellkeHybrid(inv, cf, ivs)` constructor doesn't sort interventions (the keyword constructor does, at `:202`), and `:3580` processes them in list order. With `[ScheduledIntervention(8.0, [:β=>0.8]), ScheduledIntervention(2.0, [:β=>0.0])]`, both fire at t = 8 and β ends at 0.
- `src/solvers/hybrid.jl:2695`, `:2700`: under CHV or Thinning with `[threshold]` groups, the ID `pack_entity_id(g_star, rk)` can equal a pooled agent's `pack_entity_id(class_idx, ag)`. Two individuals then share every draw keyed by ID.
- Four public docstrings sit above a private helper, so `?name` shows nothing:
  - `sellke_residuals`: `diagnostics.jl:65–77`
  - `build_ctmc_oracle`: `oracles.jl:97–106`
  - `to_newick`: `tree.jl:224–236`
  - `next_generation_matrix`: `ext/SellkeReproductiveNumbersExt.jl:6–17`
- `Project.toml:47`: PiecewiseDeterministicMarkovProcesses 0.0.12 requires JumpProcesses ^9.2, but the resolved Catalyst 17.2.0 requires JumpProcesses 10. `SellkePDMPExt` can't load in the repo's resolved environment. I couldn't check whether Catalyst 17.0 or 17.1 would accept JumpProcesses 9.

## Performance & Inefficiencies

- `_harmonic_threshold` (`noise.jl:541–547`) is O(k), so setting up deterministic per-agent pools is O(S₀²). A `digamma` difference or a prefix table would make it O(1) per call.
- `network_sir_message_passing` (`gradients.jl:1137–1160`) costs O(Σ indeg²) per right-hand-side call. Leave-one-out prefix/suffix products would make it O(E).
- `QuadratureInversion` allocates a breakpoint vector and a closure on every iteration, and runs up to about 80 quadratures per event during bisection (`hybrid.jl:2517–2580`).
- `_update_kernel_u_eff!` costs O(active infectives) on every ODE right-hand-side call (`hybrid.jl:1078–1221`).
- `_coupled_ode_rhs!` allocates on every call (`convert.jl:1755–1769`), and the PDMP extension does the same.
- `_get_cached_age_table` takes a global lock and flushes the whole cache once it exceeds 256 entries (`distributions.jl:1369–1381`).
- With global mixing, the network engine scans `active_local_nodes` twice per event (`network.jl:523–533`, `:585–588`).
- `_remove_auto_occupants_random!` scans the whole heap and allocates on every pulse (`hybrid.jl:703–742`).

## Summary Verdict

Round 9 introduced three regressions:
- **H1:** the new `_det_draw_index` packing silently gives wrong deterministic results for any model where an agent has more than one dwell time (SEIR, competing or composite exits).
- **H2:** the same packing makes `DeterministicSellke` crash once a counter passes 256: entries, agents with susceptibility draws, re-entries or CHV budget redraws.
- **H3:** a copy-pasted guard turns off `coupled_fd_gradient` for exactly the models it exists for.

All three are small, local fixes. H4 and H5 are older silent wrong answers, and M1–M7 are the most consequential Medium findings.

The default stochastic path (`SellkeNoise` with the OrderStat, Individual or Hybrid/CalendarTime engines) showed no critical defects. These Round 9 changes traced clean:
- strict Gaussian lanes, census and threshold reconstruction in `inference_ncp.jl`
- lazy `group_B` in `order_stat.jl`
- `observations.jl`, `rare_events.jl`, `waning.jl` and `laplace.jl`
- the cyclic solve in `volterra_limits.jl`
- `discrete_methods.jl`, `sellke_sobol` and split coupling
