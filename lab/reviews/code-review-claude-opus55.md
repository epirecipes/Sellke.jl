# Sellke.jl review: correctness, API/DSL, and performance

I read all of `src/` (including `solvers/*`), all seven `ext/*.jl` files and `Project.toml`. I also spot-checked `test/` (network, hybrid, discrete and individual tests) and `vignettes/`. I didn't run any code or tests, so every finding comes from reading the source. Findings that depend on an upstream API I couldn't inspect are marked *(verify)*. I changed no files.

**Checked and correct (no action needed):**
- **Random numbers:** Philox4x64-10 keying, `uniform53` and `draw_exp` (`src/noise.jl:105-107`).
- **Final size:**
  - Rényi spacings and the least-closure fixed point (`src/solvers/final_size.jl:335-367`).
  - The single-type `beta_interval` bracket formulas.
  - The Rao–Blackwell evidence is unbiased (`final_size.jl:618-657`).
- **Hybrid integrator:** the DOPRI5 tableau and embedded error coefficients (`src/solvers/hybrid.jl:285-325`, `hybrid.jl:367-368`), and monotone-crossing root finding on the Hermite interpolant.
- **Initial ages:** the Euler–Lotka / equilibrium age samplers for competing, branching and composite exits.
- **Discrete time:**
  - `:substep` fractional crossings (`src/solvers/discrete.jl:799-807`).
  - Chain-binomial and Reed–Frost step maths (`src/convert.jl:1521-1652`).
  - The discrete Households engine safely re-checks `q_s <= A_glob + A_hh`.
- **Other engines:** the aggregated OrderStat MNRM and Fenwick slot reuse.
- **Diagnostics and experimental:**
  - Sorted `rx.net` (`src/adapter.jl:289`), which makes `net_jump` likelihood matching correct.
  - The censored Kaplan–Meier calibration (`src/diagnostics.jl:28-63`).
  - The DSA ODE (`src/experimental.jl:132-171`).
- **No type piracy found.** Every extension method dispatches on a Sellke-owned type (`SellkeProblem`, `TransmissionTree`) or extends a Sellke function.

---

## 1. Correctness, Mathematical & Statistical Soundness, and Bugs

### 1A. Classification / certification

**1.1 [Critical] The L1.5 rank-1 check is effectively an absolute test, so density-dependent models get falsely certified** — `src/classify.jl:831-834`

- **What the code does:** `m1 = K[r1,c1]*K[r2,c2]`, `m2 = K[r1,c2]*K[r2,c1]`, `scale = max(|m1|,|m2|,1.0)`. Because of the `1.0` floor, the test reduces to `|m1−m2| > 1e-12` in absolute terms.
- **Why that fails:** K entries are per-pair coefficients (β, or β/N with a fixed-N parameter). For N ≳ 10⁵–10⁶ these are ≲ 10⁻⁶, so every 2×2 minor is below 10⁻¹² and the check always passes.
- **Example:** a two-strain model (`β1, S+I1 --> I1+E1`; `β2, S+I2 --> I2+E2`) has K = diag(β1, β2), which is rank 2. It is certified as rank-1, and `final_size` then routes new infections independently of the infector. The answer is silently wrong.
- **Why it matters:** Level-1 is mainly reachable in exactly this regime (see 1.3).
- **Fix:** use a scale-free test on row-normalised routing vectors, and add a test with β ≈ 10⁻⁷.
  ```julia
  p1 = K[r1, cols] ./ sum(K[r1, cols]); p2 = K[r2, cols] ./ sum(K[r2, cols])
  maximum(abs.(p1 .- p2)) <= 1e-10 || (rank1_ok = false)
  ```

**1.2 [Medium] `_extract_const_float` evaluates expressions by `eval`-ing them inside `Sellke`** — `classify.jl:192-223`

- `Base.invokelatest(eval, ex)` runs inside the `Sellke` module, so functions the user registers or defines in their own module don't resolve. The result is `nothing`, and the model is silently downgraded to a slower engine (a false negative).
- `eval` into a closed module also fails if this runs while a downstream package is precompiling.
- **Fix:** use Symbolics value extraction (`Symbolics.value`/`unwrap` after `substitute`), or compile with an RGF in the caller's context.

**1.3 [Medium] `conserved_normalizers` is computed but never used in Pass 2** — the field is at `classify.jl:53`; Pass 2 is `classify.jl:576-933`.

- `β*S*I/(S+I+R)` never reaches Level-1, even when S+I+R is provably conserved.
- This is a false negative: users of the most common (frequency-dependent) parameterisation lose the closed-form path.
- **Fix:** substitute `N → N(u0)` when a proved normaliser matches the denominator.

**1.4 [Low] Smaller classification issues** — `classify.jl:578, 487-513`
- `allow_assumed` is unused, and `proof_status` is always `:proved`.
- `linear_in_source` comes from the unsubstituted pass, so parameter values can cause false negatives.
- The recursive Tarski SCC (`strongconnect`) uses a boxed counter and can overflow the stack on very long Erlang-expanded chains.

**1.5 [Low] `_ReportCache` reads non-atomic fields outside its lock** (double-checked locking) — `classify.jl:65-78, 118-160`. This is a formal data race under `EnsembleThreads`. Use `@atomic` fields or always take the lock.

### 1B. Final size / inference

**1.6 [High] `beta_interval` ignores `initial_condition`** — `src/solvers/final_size.jl:426-434`

- It validates the IC but never passes it on. The inner `beta_interval(report, …)` (`final_size.jl:442-599`) always uses `:fresh` founders. The multitype path calls `final_size(rep_c, u0; noise)` with the default IC.
- By contrast, `final_size(prob)` does forward the IC (`src/problem.jl:344`).
- **Consequence:** with non-exponential dwell and `:equilibrium` or `GrowthAge` ICs, the interval is computed for a different model than the one being estimated.
- **Fix:** pass the IC (and the `first_hop` construction) through both paths.

**1.7 [High] Multitype `z_of_c` drops shedding and recompiles on every call** — `final_size.jl:540-547`

- It rebuilds `Level1Data(...)` with 6 arguments, which sets `shedding = nothing`, so Z(c) is wrong for shed-species models.
- Each call also creates a new `CompilationReport` with a fresh `_ReportCache`. Every bisection step (~50–100 per call) therefore re-runs symbolic autonomous-exit compilation, likely seconds per call.
- **Fix:** keep the compiled `Level1Data` and apply c as a scalar multiplier inside the closure.

**1.8 [Medium] `_extract_unit_beta_scale` calls `classify` without `counter_species` or `allow_shed_species`** — `final_size.jl:392-412`. Shed and counter models fail or are reclassified differently.

**1.9 [Low] The Rao–Blackwell posterior has no IC keyword and no handling of discrete prior atoms** — `final_size.jl:618-657`.

### 1C. Households / network engines

**1.10 [Critical] Continuous Households: E→I activation leaves a stale key in `global_heap`** — `src/solvers/network.jl:844-849`

- **What happens:** when an autonomous transition makes an inactive household infectious, the code does `push!(active_hhs, h)` without calling `sync_inactive_key!(h)`. The global-infection path does call it (`network.jl:778` followed by `789`).
- **Effect:**
  1. The household keeps its finite key `Q[i_next] − A_hh[h]`.
  2. After the next within-household infection (active branch, `network.jl:791-821`, also no sync), A_glob + A_hh_now = Q[i_old].
  3. The stale key now sits only `A_hh_now − A_hh_at_activation` above `A_glob`. The inactive branch (`network.jl:755-760`) therefore fires almost immediately and infects the next susceptible regardless of its threshold.
  4. If that household's susceptible list is used up, `hh_susc_lists[h][hh_cursor[h]]` at `network.jl:758` throws a `BoundsError`.
- **Scope:** every SEIR-type household model takes this path. Infection lands in E (κ = 0), so activation is always autonomous. The household tests are SIR-only (`test/test_network.jl:141-183`).
- **Fix:** one line, plus an SEIR CTMC oracle test on households of size 3.
  ```julia
  if rk_new > 0.0
      I_eff_hh[h] += rk_new * ι_new; I_eff_tot += rk_new * ι_new
      push!(active_hhs, h)
      sync_inactive_key!(h)        # missing
  end
  ```

**1.11 [High] Households always use the first infection reaction and destination** — `network.jl:762-764, 796-798`; `discrete.jl:1730-1731`

- The code is `c_ref = first(keys(rx_for_comp)); fired_rx,_,dest = cands[1]`.
- With several infectious compartments (asymptomatic and symptomatic, or two strains) or several destinations, routing ignores who exerted the pressure and depends on `Dict` iteration order.
- **Fix:** track per-compartment `I_eff_hh[h,c]`. At each crossing, pick the source compartment with probability proportional to its share of global plus local pressure (one Philox uniform on a dedicated lane), then pick the destination by reaction weight.

**1.12 [High] Households treat waning back to S as removal** — `network.jl:859-861`; `discrete.jl:1872-1874`

- S is not autonomous, so the code sets `node_comp[j] = 0` while `u[S]` is still incremented.
- The node never re-enters `hh_susc_lists`. SIRS/SIS household runs therefore report susceptibles that can never be infected.
- **Fix:** draw a fresh threshold `Q[j] = A_glob + A_hh[h] + E` (Philox key including the re-entry count), insert it into the household's sorted list after the cursor, then call `sync_inactive_key!`. Alternatively, reject such models with a clear error.

**1.13 [Medium] Households ignore the size of the Catalyst infection rate** — `network.jl:566-567` rescales κ so its maximum is 1, so only `β_global` and `β_local` matter. The tests pass `:β => 1.0` (`test_network.jl:146`). This is inconsistent with `NetworkContact`, which uses κ×w. At minimum, warn when the model's coefficient isn't 1.

**1.14 [Medium] Graph engine: rate drift, repeated draws and biased seeding**
- `network.jl:264`: λ_in is updated incrementally with an absolute 1e-15 cutoff. With `t_end = Inf`, leftover drift produces phantom infections at astronomically late times.
- `network.jl:385`: the reinfection destination is keyed by `pack_entity_id(1, i_star)` with no re-entry index, so every reinfection gets the same draw.
- `network.jl:133-137`: the default initial infected are nodes 1..k, which is biased on ordered graphs (household-ordered or degree-sorted).
- **Fix:** recompute λ_in exactly when the infected-neighbour weight changes, add the re-entry index to the key, and seed with `draw_permutation`.

**1.15 [Low] `save_transmission_tree` silently returns `nothing` for continuous Households** (`network.jl:897`). The discrete engine throws an error instead.

**1.16 [Low] Contact constructors don't check their input**
- `NetworkContact(N, edges; directed=false)` (`src/contact.jl:77`) doubles the weight of duplicated undirected edges.
- The raw constructor (`contact.jl:38`) accepts self-loops.
- `MultiLayer` (`contact.jl:166`) doesn't check for duplicate members.

### 1D. Hybrid / PDMP engines

**1.17 [High] CHV jumps to `t_limit` whenever the hazard is zero at the current instant** — `hybrid.jl:809-813`

- The default is `phantom_rate = 0.0` (`hybrid.jl:116`). If λ_tot(t) = 0 at the current instant, the engine jumps straight to `t_limit`, even if λ becomes positive before then.
- This happens with infectivity kernels where k(0) = 0 (Gamma-shaped generation intervals), seasonal forcing with zero troughs, or delayed onset. A single fresh founder with such a kernel can never transmit, so the epidemic always dies out.
- Separately, `ε_floor = 1e-14` (`hybrid.jl:821`) makes dt/ds = 10¹⁴ near λ ≈ 0, which is a near-singular ODE.
- The tests always pass `phantom_rate > 0` (`test/test_hybrid.jl:29,85`).
- **Fix:** only take the early return when hazards are provably time-invariant. Otherwise integrate in calendar time until λ > 0, or require `phantom_rate > 0` for time-varying hazards.

**1.18 [High] DOPRI5 running out of steps ends the run silently** — `max_steps = 200_000` (`hybrid.jl:350`)

- On exhaustion the integrator returns `hit = false` with t < t1.
- The CalendarTime path treats this as `:limit`. Its `:limit` branch (`hybrid.jl:1375-1444`) then ends the run with `ReturnCode.Success` and pads the saved output with stale state.
- In CHV (`hybrid.jl:848-903`), the truncated integration is treated as an event at the early time.
- **Fix:** propagate a status flag. Either continue from the point reached, or end with `ReturnCode.MaxIters`.

**1.19 [High] Analytic and Quadrature inversion never fire entry reactions** — `hybrid.jl:1109-1139`, `hybrid.jl:1141-1187`

- `e_star` is never set, so births, immigration and shedding are silently disabled.
- Analytic inversion also ignores `ContinuousFlow` without any check.
- **Fix:** validate and throw, or include entries in the inverted total and pick categorically, as CHV does (`hybrid.jl:876-898`).

**1.20 [High] CHV and Thinning ignore heterogeneous susceptibility** — `hybrid.jl:621-631, 1252-1256, 1554-1555`. Rates are aggregated as `u[src]*gh` with no α pools, so a homogeneous model is simulated without warning. Validate and throw, or reuse the CalendarTime pooled order statistics.

**1.21 [Medium] Entity-id collisions** — `hybrid.jl:1255` and `src/solvers/order_stat.jl:234`
- `hybrid.jl:1255` uses `pack_entity_id(grp.class_idx, rk)`, so the k-th individual infected via route 1 and via route 2 share dwell draws. Each individual's marginal distribution is right, but the joint distribution is wrong (spurious correlation).
- `order_stat.jl:234` uses `class_idx + 100*(group_local-1)`, which runs into other classes once there are more than 100 classes.
- `pack_entity_id` (`noise.jl:288-290`) silently overflows class ids ≥ 2¹⁶. The `+10000`/`20000` offsets in `individual.jl` rely on that space.
- **Fix:** assert ranges in `pack_entity_id`, and carry the group id in `sub_id` or a dedicated lane.

**1.22 [Medium] `_eval_hybrid_hazards!` silently drops NaN or negative hazards** (`hr > 0`, `hybrid.jl:569-619`). Other engines throw. It should throw `DomainError`.

**1.23 [Medium] Interventions**
- They recompile propensity RGFs (`hybrid.jl:1714-1717`) but not autonomous exits or heterogeneity distributions. Interventions on recovery or dwell parameters therefore do nothing, without warning.
- Interventions at exactly `t0` are dropped because the check is `t0 < iv.time` (`hybrid.jl:1655`; `discrete.jl:580`).
- **Fix:** apply interventions with `iv.time <= t0` at start-up, and recompile exits or reject interventions that touch their parameters.

**1.24 [Medium] OrdinaryDiffEq bridge** — `ext/SellkeOrdinaryDiffEqExt.jl`
- Any `ode_alg` that isn't an `OrdinaryDiffEqAlgorithm` (Sundials, wrappers) silently falls back to the built-in DOPRI5 (`hybrid.jl:237-241`).
- Implicit methods are advertised (`Rodas5P`, docstring at L8-9), but they will try ForwardDiff through an `rhs!` that writes into Float64 workspaces *(verify; likely a MethodError)*.
- Minor: the integration tolerances are also passed as the callback's root-finding tolerances (`ext/SellkeOrdinaryDiffEqExt.jl:22-28`), which loosens crossing-time precision.

**1.25 [Low] Smaller hybrid issues** — Thinning has hard-coded 1e-9/1e-7 tolerances for `xc` (`hybrid.jl:945-963`). Hybrid metadata reports an empty `severity` and `min_margin = Inf`.

### 1E. Individual / RTC engines

**1.26 [High] The individual engine evaluates every hazard on infectivity-weighted `u_eff`** — `src/solvers/individual.jl:541, 566`

- With heterogeneous infectivity, the N = S+I+R denominator in frequency-dependent transmission, births proportional to N, and any non-pressure use of I all see Σι instead of head counts.
- The error scales with (Σι − I)/N. It is large in small populations with overdispersed ι, which is where exact simulation is typically used.
- **Fix:** compile hazards with separate inputs for counts and effective counts, and map infectives to `u_eff` only in the coefficient that is linear in the infective (the pressure term).

**1.27 [Medium] `:labelled` equivalence does nothing** — `individual.jl:1036-1038` and `discrete.jl:453-455` compute `_ = draw_permutation(...)` and discard it. Apply it to the rank→identity mapping, or remove the mode.

**1.28 [Medium] Absorbing infectious compartments never enter the Fenwick pool** — `individual.jl:775-785` (and the initial occupants at `individual.jl:1093-1103`) only insert when `policy !== :absorbing`. SI-type models therefore produce empty trees or "import" attributions. Insert whenever κ > 0.

**1.29 [Low] Smaller individual-engine issues**
- Donor attribution is keyed by `n_events + 1` (`individual.jl:737, 751`) rather than entity id.
- `:combined` grouping scales non-infection exits by α (`individual.jl:1029-1049`).
- The 3-argument `_insert_reentrant!` is dead code (`individual.jl:330-349`).
- `inf_dists` on driven species are never updated (`individual.jl:513-519`); validate this case.

**1.30 [Low] Negative seeds throw `InexactError`** — `src/solvers/rtc.jl:55` and `problem.jl:100, 339`. Use `seed % UInt64`.

### 1F. Discrete engines & converters

**1.31 [High] The chain-binomial `DiscreteProblem` shares its RNG and scratch buffers across solves** — `src/convert.jl:1740` (Xoshiro stored in `p`), `convert.jl:1745-1749` (buffers)

- `solve` reuses `p` unless a different `rng` or `dt` is passed (`convert.jl:1817-1833`).
- Under `EnsembleThreads` this is a data race that corrupts counts without any error. Serial ensembles depend on execution order.
- **Fix:** allocate per-solve state, with the RNG derived from (seed, replicate, sim_id).

**1.32 [Medium] The discrete engine can loop forever with `t_end = Inf`**
- The termination check requires `!has_entries` (`discrete.jl:621-632`).
- Network exposed nodes keep a residual λ (`discrete.jl:1315-1317`; cutoff at `discrete.jl:1506`).
- **Fix:** stop when all rates are zero and no autonomous events are pending, and add `maxsteps`.

**1.33 [Medium] The fluid Erlang `:equilibrium` IC is split uniformly across stages** — `convert.jl:1011-1012`

- A uniform split is only correct with no competing exits. The chain also emits per-stage exponential exits (`convert.jl:1252-1256`); with those, the stationary stage weights are w_j ∝ (κ/(κ+μ))^{j−1}.
- The multi-branch weights (`convert.jl:1043`) share the same assumption.

**1.34 [Low] `SellkeChainBinomial` edge cases** — `convert.jl:1837, 1870`
- If `tspan` isn't a multiple of `dt`, the final partial step is dropped.
- `tspan[2] = Inf` throws `InexactError`.
- `FunctionMap()` with a different `dt` silently uses the baked-in `cb.dt`.

**1.35 [Medium] The PDMP bridge's rate function returns a scalar** — `ext/SellkePDMPExt.jl:88-104`. PDMP.jl's documented `R!` returns a `(total, bound)` tuple *(verify against the pinned version)*. A scalar works with CHV only if CHV indexes `[1]`, and rejection algorithms would break. Use `return issum ? (tot, 0.0) : (0.0, 0.0)`.

**1.36 [Medium] Two weak-dependency UUIDs look unregistered** — `Project.toml:24` (Phylodynamics) and `Project.toml:27` (ReproductiveNumbers). If they don't match the real packages, those extensions never load and registration in General fails *(verify)*.

### 1G. DSL, distributions, diagnostics

**1.37 [High] The DSL treats `gamma`, `beta`, `pi`, `min` and `max` as reserved, not as parameters** — `src/dsl.jl:13-20`

- A parameter named `gamma` inside `~ Gamma(3, 1/(3gamma))` isn't captured by the generated closure (`dsl.jl:194-199`). It resolves in the caller's module instead.
- If it resolves to `Sellke.gamma` (exported, `Sellke.jl:40`), the result is a `MethodError`.
- If it resolves to a script global such as `gamma = 0.2`, the dwell is silently frozen and ignores `remake(prob; p=…)` and parameter sweeps.
- **Fix:** harvest names declared in `@parameters` first.

**1.38 [Medium] DSL surrogates for competing `~ Dist` exits use 1/E[D_k]** — `dsl.jl:502-512`

- The rate should be routing-matched (π_k/E[min D]), which is what `surrogate_rates_competing` computes (`distributions.jl:285-370`).
- Unknown distribution families fall back to rate 1.0 with only a note (`dsl.jl:435, 507`).
- This affects ODE/SDE conversion and R₀ via `ext/SellkeReproductiveNumbersExt.jl:18-30`.

**1.39 [Medium] Dwell metadata that names an unknown species or reaction tag is silently ignored** — `distributions.jl:917-1192`. `with_sellke` (`distributions.jl:1218-1293`) doesn't validate species either. A typo silently yields an exponential dwell. Validate, with "did you mean" suggestions.

**1.40 [Medium] `sellke_residuals` is not Exp(1)-distributed under the true model outside closed, homogeneous populations** — `diagnostics.jl:99-150`
- Only the primary group's hazard enters Λ, but every drop in S counts as an infection (deaths, vaccination, other routes).
- All residuals and censored values use Λ accumulated from t₀, even for susceptibles that entered later (births, waning).
- Susceptibility multipliers α are ignored.
- Time-varying hazards use a left Riemann sum (L124-131).
- Nothing guards against `saveat`-coarsened solutions.
- **Result:** false misfit signals.
- **Fix:** require `sol.events`, attribute drops by reaction id, and track Λ offsets per entry.

**1.41 [Low] `loglikelihood_jump_path` doesn't reject heterogeneity, and `net_jump` mode can't see zero-net events** — `diagnostics.jl:170-241`, `diagnostics.jl:226`.

**1.42 [Low] Leftovers**
- An unused `beta` array in `_gl_nodes_weights` (`distributions.jl:227-260`).
- `_extract_misc_dwell_spec` is called twice (`distributions.jl:960`).
- `lowrank_final_size` double-counts duplicate founders (`experimental.jl:63-70`).
- `sellke_ensemble_prob_func` ignores `repeat`, so reruns are identical (`problem.jl:386-391`).

---

## 2. API, DSL, and Ergonomics Improvements

**2.1 [High] Make `EnsembleProblem(prob)` give independent replicates by default** — `problem.jl:347-350, 386-391`

Today you get N copies of the same path unless `prob_func` is passed; the vignettes have to remember it (`vignettes/06_coupling_and_inference.qmd:58`). This also fixes the `repeat` issue in 1.42.
```julia
# before: EnsembleProblem(prob)  → identical trajectories, silently
# after (SellkeProblem is owned, so this is not piracy)
function SciMLBase.EnsembleProblem(prob::SellkeProblem; prob_func = sellke_ensemble_prob_func, kw...)
    invoke(SciMLBase.EnsembleProblem, Tuple{SciMLBase.AbstractDEProblem}, prob; prob_func, kw...)
end
sellke_ensemble_prob_func(prob, i, repeat) =
    remake(prob; noise = next_replicate(prob.noise, i + (repeat - 1) << 32))
```

**2.2 [Medium] Make `SellkeSolution` a real SciML solution** — `problem.jl:122`

It's currently a plain struct, so `EnsembleSummary`, `timeseries_*` helpers, Tables/`DataFrame(sol)`, `sol(t; idxs)` and `sol[S+I]` don't work. Sketch:
```julia
struct SellkeSolution{...} <: SciMLBase.AbstractTimeseriesSolution{Int, 2, Vector{Vector{Int}}}
    u; t; prob; alg; retcode; interp   # interp = ConstantInterpolation(t, u) (right-continuous)
    ...
end
```
Implement `symbolic_container(sol) = sol.prob` and `variable_index` using the adapted species order. This also closes the gaps in symbolic indexing: `parameter_values` currently returns the raw pmap.

**2.3 [Medium] `solve` returns different types depending on the algorithm** — `problem.jl:313-323`. `SellkeChainBinomial` returns a raw `ODESolution` over Erlang-expanded stages and drops `stage_map` (`convert.jl:1289`). Wrap it in a `SellkeSolution`, sum the stages back into the original species, and keep the stage trajectory as `sol.stages`.

**2.4 [Medium] Remove the lossy `Base.convert` methods**
- Locations: `convert.jl:1398, 1440, 1764`; `ext/SellkeJumpProcessesExt.jl:131-132`; `ext/SellkePDMPExt.jl:123-124`.
- Julia calls `convert` implicitly (typed fields, `push!` into typed vectors). A stochastic problem can therefore silently become a deterministic mean-field `ODEProblem`.
- Keep the explicit `ODEProblem(prob; …)` and `to_*_problem` routes.

**2.5 [Medium] Parameter and initial-state handling** — `adapter.jl:368-419`, `problem.jl:85-88`
- `resolve_parameters` ignores Catalyst defaults (`adapter.jl:368-393`).
- `resolve_u0` rejects `990.0` (`adapter.jl:401-419`).
- `remake` needs the full `p` and drops `allow_shed_species`, which isn't stored in the struct (`problem.jl:21-35`).
```julia
# after
SellkeProblem(rn, [:S => 990.0, :I => 10, :R => 0], (0, 100))  # p from @parameters defaults; integral floats OK
remake(prob; p = [:β => 0.3])                                   # merge into prob.p; keep classify kwargs
```

**2.6 [Medium] Keyword handling**
- `solve` silently drops unknown keyword arguments (`problem.jl:223-329`), so a typo like `save_event = true` does nothing.
- `prob.kwargs` is stored but never used (`problem.jl:34`).
- **Fix:** merge `prob.kwargs` into the solve call and warn or error on unknown keys, following SciML.
- Also, `SellkeAuto` never selects `SellkeOrderStat`.

**2.7 [Medium] DSL parsing gaps and a less fragile design**
- `=>`/`⇒` arrows are skipped (`dsl.jl:141-144`).
- `@reactions` blocks aren't traversed.
- `@species S(t)=999 [...]` fails.
- Kernels are stored in a mixed-type `species_specs` Dict.

Proposal: make Catalyst's own DSL plus the existing `[misc]` reaction metadata the primary path. Store the distribution family together with symbolic arguments, and instantiate it by `substitute` when the problem is built. This removes the generated closures, and with them the `gamma`/`beta` bug in 1.37.
```julia
# before
rn = @sellke_network begin
    @parameters β γ
    β, S + I --> 2I
    ~ Gamma(3.0, 1/(3γ)), I --> R
end
# after
rn = @reaction_network begin
    @parameters β γ
    β, S + I --> 2I
    γ, I --> R, [misc = SellkeDwell(Gamma, 3.0, 1/(3γ))]   # γ stays symbolic; rate = surrogate
end
```

**2.8 [Medium] Namespace** — `Sellke.jl:40` exports `gamma`, which collides with the most common recovery-rate name. The package also exports internals (`philox_word`, `uniform53`, `LANE_*`, `pack_entity_id`, `AdaptedReaction`). Use `public` for these (via `Compat.@compat public …` on Julia 1.10), and refer to `SpecialFunctions.gamma` with a `GlobalRef` in generated code.

**2.9 [Low] Symbolic indexing gaps** — `sol[[S,I]]` and expression indexing don't work, and `prob.system` (unflattened) is in a different order from the adapted state. Covered by the 2.2 sketch.

**2.10 [Low] Extension ergonomics**
- The ReproductiveNumbers methods forward `prob.system` without `prob.p` or the disease-free state (`ext/SellkeReproductiveNumbersExt.jl:18-30`).
- The Graphs constructor ignores edge weights (`ext/SellkeGraphsExt.jl:12-23`); use `Graphs.weights(g)`.
- `solve(prob, ::AbstractAggregatorAlgorithm)` ignores `prob.noise`, and its `save_positions` default differs from `JumpProblem(prob, agg)` (`ext/SellkeJumpProcessesExt.jl:14` vs `:155`).

**2.11 [Low] Bypassing the SciML solve pipeline** — `convert.jl:1798` and `problem.jl` override `SciMLBase.solve` directly. Implement only `__solve` so that `solve`'s preprocessing (keyword checks, u0/p overrides) applies.

**2.12 [Enhancement] Discoverability** — add `Sellke.explain(prob)`, which would print the classification reasons, the engine `SellkeAuto` would pick, and why. Also state the κ semantics in the `Households`/`NetworkContact` docstrings.

---

## 3. Algorithmic, Performance, and Memory Optimizations

The impact figures below are order-of-magnitude estimates from reading the code; I didn't measure them.

**3.1 [High] Parameters are baked into RuntimeGeneratedFunctions, so every new parameter set recompiles** — `adapter.jl:427-438`

- Numeric parameter values are substituted before `build_function`. Each `remake(p=…)`, each intervention (`hybrid.jl:1714-1717`) and each bisection step therefore creates new function types, which forces the inner loops (`_rtc_inner_loop!`, `_hybrid_inner_loop!`) to be specialised and compiled again.
- That is roughly 0.1–1 s per parameter set, which dominates ABC, MCMC or parameter sweeps.
```julia
# before:  f = build_function(substitute(exprs, pvals), sps, t; expression=Val(false))[2]; f(rates, u, t)
# after:   f = build_function(exprs, sps, ps, t; expression=Val(false))[2];               f(rates, u, pvec, t)
```
Compile once per model structure. `remake` and interventions then just change `pvec`. This also removes the per-reaction RGF in `_diagnostic_linearity_probe` (`classify.jl:547-565`).

**3.2 [High] `MultiLayer` with `β_global` expands into a complete graph** — `network.jl:904-928`

- It builds O(N²) `Dict`-based adjacency and rebuilds it on every solve (`network.jl:956-961`, `discrete.jl:1993-1994`). N = 10⁴ means 10⁸ arcs, about 1.6 GB.
- This contradicts `vignettes/09_networks_and_households.qmd:50`.
- **Fix:** reuse the Households two-level scheme (global cumulative pressure plus per-group pressure), and cache the lowering.

**3.3 [High] Renewal kernels are evaluated through a `Dict{Int,Any}` of closures** — `hybrid.jl:539-563`

- Every right-hand-side evaluation does dynamic dispatch per active infective, at least 6 times per DOPRI5 step.
- **Fix:** store infection time, ι and kernel id as struct-of-arrays, keep kernels in a `Tuple` for type stability, and accumulate with SIMD.
- For exponential-sum or phase-type kernels, add the kernel states to `xc` so each update is O(1).

**3.4 [High] `solve(prob, SellkeChainBinomial(...))` redoes the conversion on every call** — `problem.jl:313-323` → `convert.jl:1693-1708`

- With `expand_erlang = true`, every trajectory builds a new `ReactionSystem` and a full `SellkeProblem`, including classification, symbolic differentiation and RGF compilation. That is likely seconds per replicate.
- **Fix:** cache the lowered problem in the report, keyed on (hazard_mode, expand_erlang, approximate, max_stages).

**3.5 [Medium] Quadrature inversion runs a full adaptive quadrature inside every bisection step** — `hybrid.jl:1142-1181`. Use safeguarded Newton (the derivative is h(t), which is already computable) and cache panel integrals so each iteration only integrates the increment. Expect roughly 10–50× fewer hazard evaluations.

**3.6 [Medium] `_sample_age_from_density` is expensive per initial occupant** — `distributions.jl:544-612`. Each sample runs bisection over a 32×32-node Gauss–Legendre CDF and allocates, about 5×10⁴ density evaluations per occupant. Tabulate the CDF once per (spec, parameters), then invert with binary search plus one Newton step.

**3.7 [Medium] Heap rebasing pops and pushes every key** — `individual.jl:351-389` does this every 10k events, O(n log n) plus allocations. A uniform shift preserves heap order, so shift keys in place in O(n), or store keys relative to a running offset.

**3.8 [Medium] The `:per_agent` active set is a `Dict{Int,Float64}` behind a `Union` field** — `individual.jl:250-254, 1040`, with type assertions at every use. Use a dense `Vector` plus a `BitVector` mask and build the heap with `heapify!` in O(n).

**3.9 [Medium] Every event copies the full state** — `push!(us, copy(u))` (e.g. `individual.jl:919-923`, `network.jl:877-879`). For 10⁶ events × 10 species that is about 80 MB plus 10⁶ allocations per trajectory. Record (t, reaction id) instead and reconstruct state on demand, or use a geometrically grown `Matrix{Int32}`. Default to sparse saving in ensembles.

**3.10 [Medium] Households scheduling is O(|active|) per event** — `network.jl:697-707` and `network.jl:747-749` iterate a `Set{Int}`. Use a dense vector with swap-remove and lazy per-household (A_hh, t_last, rate) values. For very large H, a kinetic heap gives O(log H).

**3.11 [Medium] Hybrid metadata records `xc` at every integrator step, whatever `saveat` is** — `hybrid.jl:1237-1240`.

**3.12 [Medium] The JumpProcesses PDMP bridge computes all propensities to return one** — `ext/SellkeJumpProcessesExt.jl:73-87`. That is O(n_rx²) per rate sweep, and the shared `rates_buf` is not thread-safe. Compile per-reaction propensities.

**3.13 [Medium] The OrdinaryDiffEq bridge builds a new `ODEProblem` and integrator for every inter-event interval** — `ext/SellkeOrdinaryDiffEqExt.jl:17-31`. Call `init` once and use `reinit!(integ, y0; t0, tf)`.

**3.14 [Medium] `to_newick` uses recursion and string concatenation** — `src/tree.jl:220-270`. That is O(n²) copying with recursion depth equal to tree height, so it can overflow the stack. Rewrite as an iterative DFS into an `IOBuffer`. The Phylodynamics bridge round-trips through this string (`ext/SellkePhylodynamicsExt.jl:19-24`).

**3.15 [Low] Final-size hot paths**
- Heterogeneous thresholds are fully sorted per replicate, though only Z+1 order statistics are needed; use a heap or `partialsort!`.
- The RB loop (`final_size.jl:618-657`) is serial, although Philox-keyed replicates are trivially parallel.
- Shedding hops use `findfirst` per hop (`final_size.jl:183-208`).

**3.16 [Low] Type instability and boxing**
- `Q_prev` is boxed in a closure (`final_size.jl:494-503`).
- `idx_counter` is boxed (`classify.jl:487-513`).
- `driven_h_eval` is rebound after interventions (`discrete.jl:1079-1088`).
- `initial_condition::Any` (`problem.jl:29`).

**3.17 [Low] `_inv_dwell` uses try/catch for distributions without `quantile`** — `noise.jl:200-212`. Enhancement: a counter-based `PhiloxStream <: AbstractRNG`, keyed like the current draws, so any `rand(rng, d)` is reproducible without inversion.

**3.18 [Low] The coupled ODE converter's Float64 buffer breaks ForwardDiff (stiff solvers) and is shared across threads** — `convert.jl:1363-1386`. Use `PreallocationTools.DiffCache`.

**3.19 [Enhancement] Contact construction is O(N²)** — `SpatialKernel` (`contact.jl:203`) should use cell lists or a KD-tree with a cutoff. `complete_network` (`contact.jl:98`) should be a special-cased mean-field contact rather than N² arcs.

**3.20 [Enhancement] Fenwick tree cleanup** — `_fenwick_grow!` has a dead first loop (`tree.jl:38-68`). The O(n) backward-scan fallback is caused by drift in the running total; recompute the total periodically.

---

## 4. Prioritized Summary Table

| ID | Sev | Location | Issue | Recommended action |
|---|---|---|---|---|
| 1.1 | Critical | `classify.jl:831-834` | Rank-1 test is absolute for small rates → false Level-1 certification | Row-normalised relative test; test at β ≈ 1e-7 |
| 1.10 | Critical | `network.jl:844-849`, `755-760` | Households E→I stale heap key → premature infections / BoundsError | Call `sync_inactive_key!(h)`; SEIR household oracle test |
| 1.6 | High | `final_size.jl:426-434, 442-599` | `beta_interval` ignores IC | Pass IC / first_hop through |
| 1.7 | High | `final_size.jl:540-547` | Multitype Z(c) drops shedding; recompiles per bisection step | Scale the compiled closure; reuse cache |
| 1.11 | High | `network.jl:762-764, 796-798`; `discrete.jl:1730-1731` | Households always use the first infection reaction | Pick by per-compartment pressure |
| 1.12 | High | `network.jl:859-861`; `discrete.jl:1872-1874` | Waning to S treated as removal | Re-insert with fresh threshold, or reject |
| 1.17 | High | `hybrid.jl:809-813, 116, 821` | CHV skips events when hazard is momentarily zero | Early return only for time-invariant hazards |
| 1.18 | High | `hybrid.jl:350, 1375-1444, 848-903` | DOPRI5 step-budget exhaustion → silent Success | Propagate status / `MaxIters` |
| 1.19 | High | `hybrid.jl:1109-1187` | Analytic/Quadrature never fire entries | Validate, or include entries |
| 1.20 | High | `hybrid.jl:621-631, 1252-1256, 1554-1555` | CHV/Thinning ignore susceptibility heterogeneity | Validate, or add pools |
| 1.26 | High | `individual.jl:541, 566` | All hazards evaluated on `u_eff` | Separate count and effective-count inputs |
| 1.31 | High | `convert.jl:1740-1749, 1817-1833` | Shared RNG and buffers → threaded data race | Per-solve state |
| 1.37 | High | `dsl.jl:13-20, 194-199` | `gamma`/`beta` parameters not captured | Harvest declared `@parameters` |
| 2.1 | High | `problem.jl:347-350, 386-391` | `EnsembleProblem(prob)` gives identical replicates | Default `prob_func` |
| 3.1 | High | `adapter.jl:427-438`; `hybrid.jl:1714-1717` | Parameters baked into RGFs → recompile per parameter set | Pass parameters as runtime arguments |
| 3.2 | High | `network.jl:904-928, 956-961`; `discrete.jl:1993-1994` | MultiLayer builds O(N²) graph per solve | Two-level global pressure |
| 3.3 | High | `hybrid.jl:539-563` | Kernel `Dict{Int,Any}` dispatch per RHS | Struct-of-arrays + tuple kernels |
| 3.4 | High | `problem.jl:313-323`; `convert.jl:1693-1708` | ChainBinomial reconverts per solve | Cache the lowering |
| 1.2 | Medium | `classify.jl:192-223` | `eval` in Sellke module → false negatives | Symbolics value extraction |
| 1.3 | Medium | `classify.jl:53, 576-933` | Conserved normalisers unused | Substitute N(u0) |
| 1.8 | Medium | `final_size.jl:392-412` | classify called without shed/counter kwargs | Forward kwargs |
| 1.13 | Medium | `network.jl:566-567` | Catalyst κ magnitude ignored | Document / warn / apply |
| 1.14 | Medium | `network.jl:264, 385, 133-137` | λ drift; repeated reinfection key; biased seeding | Exact recompute; re-entry index; random seeding |
| 1.21 | Medium | `hybrid.jl:1255`; `order_stat.jl:234`; `noise.jl:288-290` | Entity-id collisions / overflow | Range asserts; group id in `sub_id` |
| 1.22 | Medium | `hybrid.jl:569-619` | NaN/negative hazards silently dropped | Throw `DomainError` |
| 1.23 | Medium | `hybrid.jl:1714-1717, 1655`; `discrete.jl:580` | Interventions miss dwell parameters; t0 interventions dropped | Recompile exits; use `<=` |
| 1.24 | Medium | `ext/SellkeOrdinaryDiffEqExt.jl:8-28`; `hybrid.jl:237-241` | Silent fallback; AD-incompatible RHS; loose root-finding tolerances | Dispatch/error; default callback tolerances |
| 1.27 | Medium | `individual.jl:1036-1038`; `discrete.jl:453-455` | `:labelled` does nothing | Apply permutation or remove |
| 1.28 | Medium | `individual.jl:775-785, 1093-1103` | Absorbing infectious states missing from tree | Insert whenever κ > 0 |
| 1.32 | Medium | `discrete.jl:621-632, 1315-1317, 1506` | Can hang with `t_end = Inf` | Zero-rate termination; `maxsteps` |
| 1.33 | Medium | `convert.jl:1011-1012, 1043` | Uniform equilibrium stage split | Geometric stage weights |
| 1.35 | Medium | `ext/SellkePDMPExt.jl:88-104` | Rate function returns scalar, not `(sum, bound)` | Return a tuple *(verify)* |
| 1.36 | Medium | `Project.toml:24, 27` | Weak-dependency UUIDs look unregistered | Verify UUIDs, or remove |
| 1.38 | Medium | `dsl.jl:502-512, 435, 507` | Competing-exit surrogates not routing-matched; unknown families → rate 1 | Use `surrogate_rates_competing`; throw on unknown |
| 1.39 | Medium | `distributions.jl:917-1192, 1218-1293` | Misspelled metadata silently ignored | Validate ids |
| 1.40 | Medium | `diagnostics.jl:99-150` | Residuals invalid for open, heterogeneous or forced models | Event attribution; per-entry offsets |
| 2.2 | Medium | `problem.jl:122` | `SellkeSolution` not a SciML solution type | Subtype `AbstractTimeseriesSolution` |
| 2.3 | Medium | `problem.jl:313-323` | Inconsistent return type; stage map dropped | Wrap and aggregate stages |
| 2.4 | Medium | `convert.jl:1398, 1440, 1764`; ext `convert` methods | Lossy implicit `convert` | Remove |
| 2.5 | Medium | `adapter.jl:368-419`; `problem.jl:85-88` | No defaults, Float u0 rejected, full `p` required, shed flag lost | Defaults, merging, store kwargs |
| 2.6 | Medium | `problem.jl:223-329, 34` | Unknown keyword arguments silently dropped | Validate; merge `prob.kwargs` |
| 2.7 | Medium | `dsl.jl:141-144` | DSL parsing gaps | Catalyst DSL + `[misc]` metadata |
| 2.8 | Medium | `Sellke.jl:40` | Exports `gamma` and internals | Use `public`; trim exports |
| 3.5 | Medium | `hybrid.jl:1142-1181` | Bisection × full quadrature | Newton + panel caching |
| 3.6 | Medium | `distributions.jl:544-612` | Costly per-occupant age sampling | Tabulated CDF |
| 3.7 | Medium | `individual.jl:351-389` | O(n log n) heap rebasing | In-place shift / offsets |
| 3.8 | Medium | `individual.jl:250-254, 1040` | Dict-based active set | Dense vectors + `heapify!` |
| 3.9 | Medium | `individual.jl:919-923`; `network.jl:877-879` | Full state copy per event | Event log; sparse saving |
| 3.10 | Medium | `network.jl:697-707, 747-749` | O(\|active\|) per event | Dense vector; lazy pressures |
| 3.11 | Medium | `hybrid.jl:1237-1240` | `xc` saved every step | Respect `saveat` |
| 3.12 | Medium | `ext/SellkeJumpProcessesExt.jl:73-87` | O(n_rx²) rate evaluation; shared buffer | Per-reaction propensities |
| 3.13 | Medium | `ext/SellkeOrdinaryDiffEqExt.jl:17-31` | New ODEProblem per interval | `init` once + `reinit!` |
| 3.14 | Medium | `tree.jl:220-270` | O(n²) Newick building with recursion | Iterative `IOBuffer` |
| 1.4 | Low | `classify.jl:578, 487-513` | Unused flags; recursive SCC | Clean up; make iterative |
| 1.5 | Low | `classify.jl:65-78, 118-160` | Non-atomic double-checked lock | `@atomic` fields / always lock |
| 1.9 | Low | `final_size.jl:618-657` | RB: no IC keyword; discrete prior atoms | Extend |
| 1.15 | Low | `network.jl:897` | Silent `nothing` tree for Households | Throw |
| 1.16 | Low | `contact.jl:38, 77, 166` | Duplicate edges and self-loops accepted | Dedupe and validate |
| 1.25 | Low | `hybrid.jl:945-963` | Hard-coded tolerances | Expose as options |
| 1.29 | Low | `individual.jl:330-349, 513-519, 737, 751, 1029-1049` | Attribution keying; dead code; α scaling of non-infection exits | Key by entity id; tidy |
| 1.30 | Low | `rtc.jl:55`; `problem.jl:100, 339` | Negative seed → `InexactError` | `seed % UInt64` |
| 1.34 | Low | `convert.jl:1837, 1870` | Partial step dropped; Inf tspan; dt mismatch | Final partial step; validate |
| 1.41 | Low | `diagnostics.jl:170-241, 226` | Likelihood with heterogeneity / zero-net events | Reject / document |
| 1.42 | Low | `distributions.jl:227-260, 960`; `experimental.jl:63-70`; `problem.jl:386-391` | Dead code; duplicate founders; `repeat` ignored | Tidy |
| 2.9 | Low | `problem.jl` symbolic-indexing methods | Incomplete symbolic indexing | Implement `getu` / observed |
| 2.10 | Low | `ext/SellkeReproductiveNumbersExt.jl:18-30`; `ext/SellkeGraphsExt.jl:12-23`; `ext/SellkeJumpProcessesExt.jl:14, 155` | Extension ergonomics | Forward p/DFE; use edge weights; use seed |
| 2.11 | Low | `convert.jl:1798` | `solve` overridden directly | Implement `__solve` only |
| 3.15 | Low | `final_size.jl:183-208, 618-657` | Full sorts; serial RB loop | Partial sort; threads |
| 3.16 | Low | `final_size.jl:494-503`; `classify.jl:487-513`; `discrete.jl:1079-1088`; `problem.jl:29` | Boxing and type instability | `Ref` / barriers; parameterise IC type |
| 3.17 | Low | `noise.jl:200-212` | try/catch on hot path | Philox `AbstractRNG` |
| 3.18 | Low | `convert.jl:1363-1386` | Float64 buffer blocks AD; not thread-safe | `DiffCache` |
| 2.12 | Enhancement | — | Discoverability | `Sellke.explain(prob)` |
| 3.19 | Enhancement | `contact.jl:98, 203` | O(N²) contact construction | Cell lists; mean-field special case |
| 3.20 | Enhancement | `tree.jl:38-68` | Fenwick dead loop; drift fallback | Recompute total periodically |

**Suggested order:**
1. Fix 1.1 and 1.10 first. Both are one-to-five-line changes, and each needs a regression test: a two-strain model at β ≈ 1e-7, and an SEIR household CTMC oracle.
2. Then fix the silent-wrong-answer High items (1.6, 1.7, 1.11, 1.12, 1.17–1.20, 1.26, 1.31, 1.37, 2.1). Most can be closed by adding validation that throws until a full fix lands.
3. Then refactor 3.1 (parameters as runtime arguments). It unlocks most of the inference-loop performance and removes the intervention recompilation behind 1.23.
