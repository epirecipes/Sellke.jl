# Sellke.jl Round 7 Code Review — Combined 3-Model Triangulated Audit (`d352243`)

**Reviewed Commit:** `d352243` (post–Round 6 convergence, `31,941 / 31,941` tests, `14 / 14` vignettes)
**Audit Sources:**
- **Gemini 4 Carbon** ([code-review-v7-gemini4-carbon.md](code-review-v7-gemini4-carbon.md)): `2 Critical`, `5 High`, `5 Medium`, `4 Low`, `3 Performance`
- **Claude Code CLI (Opus 5.5)** ([code-review-v7-claude-opus55.md](code-review-v7-claude-opus55.md)): `0 Critical`, `1 High`, `1 Medium`, `2 Low`, `1 Performance`
- **Codex CLI (GPT-6.3 Astra, `reasoning_effort = high`)** ([code-review-v7-codex-gpt63astra.md](code-review-v7-codex-gpt63astra.md)): `1 Critical`, `17 High`, `14 Medium`, `5 Low`, `5 Performance` *(verified with live Julia reproductions)*

Every finding below is deduplicated and verified against actual source lines at `d352243` (**0 false positives**).

---

## Critical (2)

1. **`R7-C1` *(Gemini C1)* — Unconditional crash in `next_generation_matrix` / `basic_reproduction_number`: `SellkeProblem` has no field `contact`**
   - `ext/SellkeReproductiveNumbersExt.jl:22-24` (vs `src/problem.jl:27-44`)
   - `_validate_ngm_support` unconditionally evaluates `if !(prob.contact isa Sellke.WellMixed)`, crashing every call with `ErrorException("type SellkeProblem has no field contact")`.
   - **Fix:** Remove lines 22–24.

2. **`R7-C2` *(Gemini C2 + Codex C1)* — Uninitialized `h_buf` (`undef`) read for Level-1 heterogeneous-susceptibility multi-outcome models in `SellkeDiscrete`**
   - `src/solvers/discrete.jl:366-382, 483, 865-873, 1064-1068, 1418, 1556-1560`
   - When `use_l1_B == true` and `pool.mode === :per_agent`, `h_buf` is never populated unless `tree !== nothing`, yet the `:per_agent` branch calls `_select_outcome_weights!(outcome_w, grp, rpos, h_buf)` instead of branching on `if use_l1_B` like `:lazy_ord` (`discrete.jl:940-949`). Reproduced non-deterministic seeded outcomes (`32, 100, 38, 42, 42`) and zero-weight crashes.
   - **Fix:** Mirror `discrete.jl:940-949` at `discrete.jl:1064-1068` (`if use_l1_B` -> `_choose_entry_compartment`).

---

## High (19)

3. **`R7-H1` *(Gemini H3 + Claude H1)* — `SellkeOrderStat` rebase wipes out `u_eff` for absorbing infectious compartments carrying `[infectivity = ...]`**
   - `src/solvers/order_stat.jl:364-376`
   - Absorbing occupants are not in `event_heap`, so zeroing `u_eff` and summing only `event_heap.valtree` permanently freezes force of infection after `rebase_interval` events.
   - **Fix:** Guard both loops with `spec = auto_exits_vec[u_idx]; spec !== nothing && spec.policy !== :absorbing` (matching `individual.jl:1512-1525`).

4. **`R7-H2` *(All 3 models: Gemini H4 + Claude M1 + Codex M10)* — `MultiLayer` certainty transmission (`p_pair == 1.0`) crashes `SellkeDiscrete(hazard_mode = :probability)`**
   - `src/solvers/network.jl:1313-1324`, `src/contact.jl:48-49`, `src/solvers/discrete.jl:1884`
   - `_multilayer_to_prob_network` converts `p_pair == 1.0` to `h_pair = Inf` and passes it to `NetworkContact(N, out_nb)` which rejects non-finite weights.
   - **Fix:** Add an internal `NetworkContact` constructor allowing `w == Inf` (`!isnan(w) && w >= 0.0`) exclusively for `_multilayer_to_prob_network`.

5. **`R7-H3` *(Gemini H5 + Codex H7)* — Incomplete tag-bound metadata isolation in `loglikelihood_sellke_path` mis-scores competing exits**
   - `src/diagnostics.jl:711-729, 770-775, 790-802, 1108-1114`
   - `_build_auto_spec_indices` puts tag-bound `PassageSpec`s into `passage_by_pair` and `_eval_auto_spec_generic` falls back to `bspec.dests` without checking tag resolution; reproduced `-0.01` instead of `-0.015` on a censored competing trajectory.
   - **Fix:** Precollect `all_rx_tags` in `_build_auto_spec_indices` and share exact tag-first / one-to-one untagged fallback matching with `distributions.jl`.

6. **`R7-H4` *(Gemini H6)* — `approximate = :erlang` on `:general_rtc` consuming a non-exponential compartment emits removed species and crashes `Catalyst.ReactionSystem`**
   - `src/convert.jl:595-626, 921-943, 1425-1444`
   - `_validate_conversion_common` skips `can_er` when `approximate === :erlang`, allowing `general_consumes_expanded` / `multi_prod_into_branch` to emit removed species `ad.species[si]`.
   - **Fix:** Reject `approximate === :erlang` when `general_consumes_expanded` or `multi_prod_into_branch` is true (directing to `:markov_surrogate`), and assert `length(stage_syms[si]) == 1`.

7. **`R7-H5` *(Gemini H7 + Codex H14)* — Shared mutable closure scratch buffers race under `EnsembleThreads()` or re-entrant callbacks in converted `ODEProblem`, `JumpProblem`, and `PDMPProblem`**
   - `src/convert.jl:1639-1668`, `ext/SellkeJumpProcessesExt.jl:92, 101-103, 120, 127-129`, `ext/SellkePDMPExt.jl:92-100, 110-112`
   - Reproduced derivative corruption (`[-1,0.9,0.1,1]` -> `[-1,0.5,0.5,1]`) on re-entrant evaluation.
   - **Fix:** Replace single shared closure scratch arrays with invocation-local or exclusively owned thread-safe buffers.

8. **`R7-H6` *(Gemini M12 + Codex H3)* — Philox4x64 `LANE_DONOR` key collision couples `transfer_pop` (`StatePulse`) to `TransmissionTree` donor selection**
   - `src/solvers/individual.jl:701`, `src/solvers/discrete.jl:641-642, 963, 1081`, `src/solvers/hybrid.jl:804, 2490`
   - Both draw `(LANE_DONOR, 1, 1, 1)`; reproduced recipient-by-donor table `[0 424; 422 0]` over 1,000 seeds!
   - **Fix:** Use a dedicated disjoint lane/sub_id namespace for `_pop_random_active!` pulse selection.

9. **`R7-H7` *(Codex H1)* — Simultaneous events lost at `t == t_end` and mis-sampled at interior `saveat` points**
   - `src/solvers/individual.jl:1037, 1501`, `src/solvers/order_stat.jl:83, 385`, `src/solvers/hybrid.jl:2271, 2751`, `src/solvers/network.jl:485, 778, 1053, 1256`, `src/solvers/rtc.jl:198, 308`
   - Loops terminate on `t == t_end` and flush equal-time `saveat` after the first tied event (e.g., two `Dirac(1)` exits save `I = 1` at `t = 1` instead of `I = 0`, and `OrderStat` stops at `I = 1` with `Success`).
   - **Fix:** Drain all enabled events at the current timestamp before equal-time `saveat` flushes or `t >= t_end` termination (preserving `maxevents` guard for zero-time cycles).

10. **`R7-H8` *(Codex H2)* — `exit_grouping = :combined` silently defeats `[susceptibility]` heterogeneity in `SellkeHybrid` and `SellkeDiscrete`**
    - `src/solvers/individual.jl:211-214, 277, 595-621, 1626-1635`
    - A mixed infection/vaccination group has `is_infection_group = false`, bypassing susceptibility scaling; `SellkeIndividual` rejects it, but `SellkeHybrid` and `SellkeDiscrete` accept it (reproduced infecting 5/5 susceptibles with `Dirac(0)` susceptibility!).
    - **Fix:** Move the `exit_grouping === :combined` + `[susceptibility]` + non-infection competing exit validation into shared `_build_driven_plan` construction.

11. **`R7-H9` *(Codex H4)* — Quantile carry uses the wrong generating distribution after mixed `carry_autonomous = false -> true` interventions**
    - `src/solvers/hybrid.jl:2962-2970, 3070, 3584-3586, 3604-3605`, `src/solvers/discrete.jl:1629-1631, 1648-1652`
    - An uncarried parameter update replaces `auto_exits_vec` without rescaling existing clocks, so a subsequent carry rescales old clocks using the wrong intervening distribution (reproduced `7.0509` instead of `3.5355` for `0.1 -> 0.2 (no carry) -> 0.4 (carry)`).
    - **Fix:** Tag each `_AutoEvent` with its generating epoch index `spec_epoch::Int` (indexing a small `epoch_specs::Vector{Vector{Union{Nothing, CompiledAutonomousExit}}}`) and update `spec_epoch` only when the event is actually carried.

12. **`R7-H10` *(Codex H5)* — Competing-clock ties (`Dirac(4)` vs `Dirac(4)`) invalidate both carry and path likelihood**
    - `src/distributions.jl:654-664, 675-681`, `src/solvers/hybrid.jl:3097-3104, 3184-3191`, `src/diagnostics.jl:899-903, 925-934`
    - Simulation breaks ties by first-index priority, while carry and likelihood require strict survival `T_loser > τ` for all losers (scoring deterministic tied paths as `-Inf` and dropping lower-priority tied losers during carry).
    - **Fix:** Use strict survival `P(T > τ)` for higher-priority (`k < winner`) losers and inclusive survival `P(T >= τ)` for lower-priority (`k > winner`) losers in both carry and `loglikelihood_sellke_path`.

13. **`R7-H11` *(Codex H6)* — Non-`:fresh` occupants evaluate enabling-time-dependent `~ Dist(t)` at `t0` instead of true entry time `t0 - init_age`**
    - `src/distributions.jl:35, 1139-1142, 1187-1190, 1226, 1241-1243, 1272-1274`, `src/solvers/hybrid.jl:2973, 3092-3094, 3179-3181`, `src/diagnostics.jl:1195, 1236`
    - Reproduced `t0 = 10`, age `2`, `Dirac(t < 9 ? 5 : 12)` recording entry `8` and exit `20` instead of `13`.
    - **Fix:** Consistently evaluate `~ Dist(t)` at `t_birth = enter_time - init_age` in initial sampling, carry, and likelihood (and reject `:equilibrium`/`GrowthAge` on time-dependent `~ Dist(t)` since stationary age distribution is undefined).

14. **`R7-H12` *(Codex H8)* — Documented `with_sellke(exits = [:heal => PassageSpec(...)])` syntax silently keeps `rx_tag = :direct`**
    - `src/distributions.jl:52-55, 1507-1511, 1866, 1927-1935`
    - Passing `:heal => PassageSpec(Dirac(5.0))` stores it under `:heal`, but compilation indexes `spec.rx_tag == :direct`, silently ignoring the override.
    - **Fix:** Rebind `rx_tag = key` when constructing/storing in `with_sellke` (validating conflicting explicit tags and rejecting unmatched keys).

15. **`R7-H13` *(Codex H9)* — `stratify` silently drops partially tagged `@branch` specs**
    - `src/stratify.jl:442-460`
    - When some branch routes have explicit tags and others resolve by destination, `new_tags` is partial and the length mismatch drops the entire `BranchSpec`.
    - **Fix:** Resolve or synthesize each route's tag independently in route order.

16. **`R7-H14` *(Codex H10)* — Nested AD loses second derivatives at zero-valued hazards (`β = b^2` at `b = 0`)**
    - `src/diagnostics.jl:781, 1161-1165, 1176-1180, 1221-1225`
    - Positive-primal guards (`_primal_f64(rv) > 0.0`) discard zero-primal dual numbers carrying nonzero derivatives (reproduced `0` instead of `-0.2` for `β = b^2` at `b = 0`).
    - **Fix:** Accumulate validated nonnegative rates including zero-primal duals, and represent autonomous exponential survival directly via `-r * Δt` instead of `Exponential(inv(r))` when `r` has zero primal.

17. **`R7-H15` *(Codex H11)* — Markov conversion discards attached `Exponential` `PassageSpec` overrides**
    - `src/convert.jl:296-313, 1268-1284`
    - All-exponential `:competing` returns `:unchanged`, reusing original Catalyst rates (reproduced `1.0` instead of `0.2` for `Exponential(5)` override).
    - **Fix:** Emit compiled exponential rates whenever an attached `PassageSpec` overrides the Catalyst rate.

18. **`R7-H16` *(Codex H12)* — Erlang lowering drops declared counter increments (`I --> R + C`)**
    - `src/convert.jl:1251-1262, 1268-1275, 1468-1475, 1488-1491`
    - Terminal replacement reactions emit only `I_k --> R`, losing counter `+ C` products.
    - **Fix:** Preserve all extra non-source products (including counters) from the original reaction on terminal/competing Erlang transitions.

19. **`R7-H17` *(Codex H13)* — Coupled `ODEProblem` conversion uses falling-factorial jump propensities instead of deterministic ODE drift for higher-order reactions (`2A --> B`)**
    - `src/adapter.jl:343`, `src/convert.jl:1596-1609, 1648-1664`
    - Reproduced `[0, 0, 1]` instead of `[-2, 1, 1]` for `2A --> B` at `A = 1` with `ContinuousFlow`.
    - **Fix:** Compile Catalyst `oderatelaw` expressions for the coupled ODE drift (while keeping `jumpratelaw` for stochastic converters).

20. **`R7-H18` *(Codex H15)* — `surrogate_rates_competing` fixed quadrature fails catastrophically on multi-scale (`[Dirac(1e6), Exponential(1)]`) and discrete (`[Geometric(0.5), Geometric(0.5)]`) competitors**
    - `src/distributions.jl:502-530, 551-573`, `src/convert.jl:362-364`
    - Reproduced mean `2.366e-72` (expected `1.0`) and routing `[0, 0]`.
    - **Fix:** Use scale-aware adaptive integration (handling continuous + `Dirac` deadlines + discrete atoms with exact first-index tie semantics).

21. **`R7-H19` *(Codex H16)* — Multitype `beta_interval` `Inf <= Inf` bug truncates infinite intervals when a class has `Dirac(0)` susceptibility**
    - `src/solvers/final_size.jl:356, 707-723, 786-793`
    - `Q_next_buf[a] <= Λ_buf[a]` evaluates `Inf <= Inf` as `true` inside `z_of_c(Inf)` for immune (`Q = Inf`) individuals.
    - **Fix:** Require `isfinite(Q_next_buf[a]) && Q_next_buf[a] <= Λ_buf[a]` in both closure loops.

22. **`R7-H20` *(Codex H17)* — `ThinningInversion` changes seeded trajectory when `saveat` is added**
    - `src/solvers/hybrid.jl:2058-2059, 2101-2112, 2275-2277`
    - Output-only `saveat` checkpoints truncate thinning windows and discard outstanding proposals (reproduced infection shifting from `0.6546` to `0.2984`).
    - **Fix:** Preserve thinning proposal state / remaining Poisson budget across output-only `saveat` boundaries (or flush `saveat` points inside the thinning loop without truncating windows).

---

## Medium (17)

- **`R7-M1` *(Gemini M8)*:** Generic/Dual `_CalTimeRHS` & `_CHVRHS` omit `f.u[src_sp] == 0` guard and pass raw `f.u` instead of `ue_T` to `hazard_multiplier` (`src/solvers/hybrid.jl:1431-1444, 1630-1643`).
- **`R7-M2` *(Gemini M9)*:** `compile_autonomous_exits` omits `flow_tags`, `thresh_tags`, and kept-zero driven checks when `report.level1 === nothing` (`src/distributions.jl:1554-1563`).
- **`R7-M3` *(Gemini M10)*:** `DiscreteProblem(prob; hazard_mode = :probability)` with `expand_erlang`/`approximate` treats continuous stage rates `k/μ` directly as per-step probabilities (`src/convert.jl:1784-1791, 1956-1987`).
- **`R7-M4` *(Gemini M11 + Perf 1 + Codex Perf 3)*:** `rao_blackwell_posterior(...; threads = true)` calls unlocked `resolve_u0` `M` times across worker threads (`src/solvers/final_size.jl:556, 880-921`).
- **`R7-M5` *(Codex M1)*:** `SellkeHybrid` fabricates future `saveat` grid points after `ReturnCode.Failure` (`src/solvers/hybrid.jl:2442-2445, 3661-3667`).
- **`R7-M6` *(Codex M2)*:** `ThinningInversion` infinite-loops if `t + window == t` in `Float64` (`src/solvers/hybrid.jl:158-160, 2058-2059, 2098, 2112`).
- **`R7-M7` *(Gemini L13 + Codex M3)*:** `SellkeHybrid` omits driven `entity_id` (`fired_eid = eid`) from `EventLedger` (`src/solvers/hybrid.jl:2476-2505, 2743`).
- **`R7-M8` *(Codex M4)*:** Reported `final_pressure` is `0` under CHV, Thinning, and probability-one Discrete events (`src/solvers/hybrid.jl:1940-1942, 2422-2436, 3684-3689`, `src/solvers/discrete.jl:913-917, 1741-1745`).
- **`R7-M9` *(Codex M5)*:** `sellke_residuals` treats vaccination as infection under `exit_grouping = :combined` (`src/diagnostics.jl:135-147, 189-193`).
- **`R7-M10` *(Codex M6)*:** Discrete-prior Rao–Blackwell weights underflow to `(0.0, NaN)` in the upper tail (`src/solvers/final_size.jl:819-828`).
- **`R7-M11` *(Codex M7)*:** Discrete `carry_conditional_residual` underflows `ccdf` for `Poisson(1)` at age 180 (`src/distributions.jl:801-812`) -> compute in log-space.
- **`R7-M12` *(Codex M8)*:** Age-zero conditional sampling/logccdf ignores atoms at zero (`Dirac(0)`, `Poisson(1)` at `0`) (`src/distributions.jl:894-906`, `src/diagnostics.jl:595-597`).
- **`R7-M13` *(Codex M9)*:** `Dirac(Inf)` infinite tolerance & `Gamma(1, 2)` at `0` boundary in `_logpdf_ad`/`_logccdf_ad` (`src/diagnostics.jl:564-593`).
- **`R7-M14` *(Codex M11)*:** `SellkeJumpProcessesExt` & `SellkePDMPExt` silently zero negative/nonfinite `hazard_multiplier` instead of throwing like `SellkeHybrid` (`ext/SellkeJumpProcessesExt.jl:129-133`, `ext/SellkePDMPExt.jl:119-122`).
- **`R7-M15` *(Codex M12)*:** `PrevalenceSurvey` log-likelihood accepts `prevalence > 1` (`1.2`) due to all-success shortcut before probability validation (`src/observations.jl:301-310, 527-531`).
- **`R7-M16` *(Codex M13)*:** `Experimental.lowrank_final_size` loses infections via `0 * Inf = NaN` (`src/experimental.jl:70, 82, 89`).
- **`R7-M17` *(Codex M14)*:** `Experimental.dsa_survival_curve` fixed-step RK4 can explode to unphysical susceptible fractions (`3.45e10`) without adaptive step control (`src/experimental.jl:153-170`).

---

## Low (9)

- **`R7-L1` *(Gemini L14)*:** `_extract_unit_beta_scale` fails when `param` declares `[bounds = (lo, hi)]` with `hi < 3.0` (`src/solvers/final_size.jl:432-437`).
- **`R7-L2` *(Gemini L15)*:** `dsa_survival_curve` infinite-loops when `t + dt_max == t` (`src/experimental.jl:167-171`).
- **`R7-L3` *(Gemini L16 + Claude L1)*:** `SpatialKernel` cell-list `Int` overflow on tiny cutoffs (`src/contact.jl:253-262`).
- **`R7-L4` *(Claude L2)*:** Multitype `beta_interval` caps `hi` at `max_beta` even when `z_of_c(Inf) > z_obs` (`src/solvers/final_size.jl:762-763, 786-791`).
- **`R7-L5` *(Codex L1)*:** `SellkeGraphsExt` fails on `SimpleGraph{Int32}` because `nv(g)` is `Int32` (`ext/SellkeGraphsExt.jl:16, 36`).
- **`R7-L6` *(Codex L2)*:** Coarsened `loglikelihood_jump_path(sol; net_jump = true)` returns `0.0` before validating full-event mode when `length(ts) < 2` (`src/diagnostics.jl:343-346`).
- **`R7-L7` *(Codex L3)*:** Unknown parameter names in `loglikelihood_sellke_path(sol, pmap)` are silently ignored (`src/diagnostics.jl:682-707`).
- **`R7-L8` *(Codex L4)*:** Raw `StatePulse` constructor allows negative amounts / unknown kinds (`src/interventions.jl:125-131`).
- **`R7-L9` *(Codex L5)*:** `carry_conditional_residual` propagates `NaN` old dwell and silently clamps `old_total_dwell < elapsed_age` (`src/distributions.jl:766-773, 824-827`).

---

## Performance (8)

- **`R7-P1` *(Claude P1)*:** Lazily cache per-case `ΔΛ` vectors and cumulative `Q` thresholds in multitype `beta_interval` (`src/solvers/final_size.jl:707-750`) — eliminates ~280× redundant Philox/quantile replays (**~50–200× speedup**).
- **`R7-P2` *(Gemini Perf 1 + Codex Perf 3)*:** Hoist `resolve_u0` and IC validation out of the `1:M` Monte Carlo loop in `rao_blackwell_posterior` (`src/solvers/final_size.jl:556-560, 883-921`).
- **`R7-P3` *(Gemini Perf 2)*:** Replace `O(N)` per-step global scan in `_simulate_discrete_network_graph` (`MultiLayer` with `β_global > 0`) with scalar `Λ_glob` + min-heap (`src/solvers/discrete.jl:2034-2048`).
- **`R7-P4` *(Gemini Perf 3)*:** Non-allocating per-group integrand struct in `QuadratureInversion` (`O(nG^2)` -> `O(nG)`) (`src/solvers/hybrid.jl:2334-2378`).
- **`R7-P5` *(Codex Perf 1)*:** Eliminate per-infection routing weight vector allocations in `network.jl:628, 1023` and `discrete.jl:2171, 2666`.
- **`R7-P6` *(Codex Perf 2)*:** Serialize cold `MultiLayer` network construction inside `ml._lock` with double-checked locking (`src/solvers/network.jl:1327-1336`).
- **`R7-P7` *(Codex Perf 4)*:** Cache parameter-independent structural likelihood grouping & metadata indexes outside repeated `loglikelihood_sellke_path` AD evaluations (`src/diagnostics.jl:1063-1114`).
- **`R7-P8` *(Codex Perf 5)*:** Precompute Markov competing-exit carry probability transformations once per intervention epoch instead of per occupant (`src/solvers/hybrid.jl:2980-2996, 3024-3032`).
