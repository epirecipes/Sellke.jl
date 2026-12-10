# Deep Code, Mathematical, API/DSL, and Performance Review of `Sellke.jl` (Gemini 4 Carbon)

Reviewed directly from `/Users/sdwfrost/Projects/sellke` (`Project.toml`, `src/*.jl`, `src/solvers/*.jl`, `ext/*.jl`, and spot-checks across `test/*.jl`, `vignettes/*.qmd`, and `benchmark/*.jl`).  
*Note: `julia` execution is blocked by the read-only sandbox environment (`operation not permitted: julia`), so all findings below are derived from direct static inspection of the codebase.*

Overall, `Sellke.jl` has an unusually clear and principled architecture: the Philox4x64 counter-based noise tape (`src/noise.jl`), two-pass structural/parametric certification (`src/classify.jl`), Catalyst `jumpratelaw` isolation (`src/adapter.jl`), shared autonomous hop samplers (`src/distributions.jl`), and two-level `Households` decomposition (`src/solvers/network.jl`) are thoughtfully engineered. However, deep inspection uncovered several genuine mathematical/soundness bugs, subtle equivalence/coupling breaks, silent parameter drops, DSL/API rough edges, and major performance bottlenecks.

---

## 1. Correctness, Mathematical & Statistical Soundness, and Bugs

### 1.1 Classification & Catalyst Adapter (`src/adapter.jl`, `src/classify.jl`)

1. **[High] L1.5 2×2 minor rank-1 check silently passes rank-2 models at realistic population sizes (`N >= 10^6`)** — `src/classify.jl:831-835`
   - In `_check` for L1.5:
     ```julia
     m1 = K[r1, c1] * K[r2, c2]
     m2 = K[r1, c2] * K[r2, c1]
     scale = max(abs(m1), abs(m2), 1.0)
     if abs(m1 - m2) > 1e-12 * scale
     ```
     Because `scale` is floored at `1.0`, whenever per-capita transmission rates satisfy $\beta / N \lesssim 10^{-6}$ (e.g., standard $R_0 = 2, \gamma = 0.2 \implies \beta/N = 4 \times 10^{-8}$ at $N = 10^7$), all $2 \times 2$ minors have magnitude $\sim 10^{-15} \le 10^{-12} \cdot 1.0$. Rank-2 infection matrices (like T7b/T15 scaled to $N = 10^7$) are **silently certified as `:final_size` (`:proved`)** and `P_mat` silently uses `K[nz_rows[1], :]` only (`src/classify.jl:852`).
   - **Fix**: Compare normalized row probability vectors (`K[r, :] / row_sum`) against the highest-magnitude nonzero row `ref_row = argmax(B_full[a_local, :])`, or drop the `1.0` floor (`scale = max(abs(m1), abs(m2))`) after row-normalization.

2. **[High] `classic` (Property P2) false positive when a driven species' own per-capita hazard depends on itself** — `src/classify.jl:427-434, 654-661`
   - Both Pass 1 and Pass 2 skip `si == src` unless `src` is a stoichiometric catalyst (`is_self_cat`). For frequency-dependent transmission `β * S * I / (S + I + R), S + I => 2I` (e.g. `T14` in `test/fixtures/models_t1_t20.jl:215-228`) or `β * S^2, S => I`, `S` is consumed (not a catalyst), so `is_self_cat == false`, `S` is omitted from `ext_drivers`, and `classic` is reported as `true` even though $h_S$ explicitly depends on $S \in D$! When $S$ changes via births, deaths, or infections, $h_S(x)$ changes, breaking classic Sellke independence from $D$.
   - **Fix**: Check `vars` of `h_exprs[r]` against all $d \in D$ including `src` (only ignoring `src` if symbolic cancellation genuinely failed when `lin_src[r] == true`, in which case `lin_src[r]` already guarantees $\partial h_r / \partial x_{\text{src}} \equiv 0$).

3. **[Medium] `:coupled` equivalence allowed on `allow_shed_species = true` (`T19`) despite broken pathwise coupling** — `src/classify.jl:927`, `src/solvers/final_size.jl:192-196`, `src/solvers/individual.jl:870-908`
   - `classify(rn, pmap; equivalence = :coupled, allow_shed_species = true)` certifies `:final_size` with `equivalence = :coupled`. However, `SellkeFinalSize` simulates environmental shedding via compound-Poisson draws (`Poisson(ρ*ι*τ)` + `Gamma(K, 1/δ)` on `LANE_DWELL`), whereas `SellkeIndividual` simulates individual `∅ --> W` entry events on `LANE_CHANNEL` + `Exponential(1/δ)` clearance. Their trajectories do not couple pathwise (only `:counts` distribution matches).
   - **Fix**: Reject `equivalence === :coupled` (or `:labelled`) when `shed_spec !== nothing`, or implement compound-Poisson shedding equivalence guard in Pass 2.

4. **[Low] `_extract_const_float` evaluates expressions in `Sellke` module scope and swallows errors** — `src/classify.jl:192-223`
   - `Base.invokelatest(eval, ex)` runs in `Sellke`'s namespace; user-defined pure math functions in custom propensities fail `UndefVarError` inside the `try ... catch` and silently fall back to `nothing` (misreporting constant parameters as non-constant). Also `src/classify.jl:533` has dead variable `inf_set = Set(inf_local_indices)`, and `src/adapter.jl:201` accesses internal field `getfield(flat, :poissonians)` directly without `hasfield`.

### 1.2 Quantile Noise Tape, Distributions, DSL, & Initial Conditions (`src/noise.jl`, `src/distributions.jl`, `src/dsl.jl`, `src/metadata.jl`)

5. **[High] `beta_interval` and `rao_blackwell_posterior` silently drop `initial_condition` (and multitype `beta_interval` drops `shedding`)** — `src/solvers/final_size.jl:426-443, 474-475, 540-547, 618-631`
   - `beta_interval(rn, u0map, pmap, z_obs, noise; initial_condition = ...)` validates `initial_condition` on line 431 and then calls the 4-argument method `beta_interval(r1, u0map, z_obs, noise)` which does **not accept `initial_condition`**. Both single-type (`first_hop = nothing` at line 474) and multitype (`final_size(rep_c, u0)` at line 546) always compute the `:fresh` interval. `rao_blackwell_posterior` similarly lacks `initial_condition` and `allow_shed_species`.
   - Furthermore, multitype `beta_interval` constructs `Level1Data(l1.classes, l1.infectious, l1.autonomous, c .* l1.B, l1.P, l1.rates)` (6-arg constructor, line 541), silently setting `shedding = nothing`.
   - **Fix**: Thread `initial_condition` into 4-arg `beta_interval` and `rao_blackwell_posterior`, pass `first_hop = sample_initial_autonomous_hop(...)` in single-type, and preserve `l1.shedding` in multitype `Level1Data`.

6. **[High] Multitype `beta_interval` scale-bug at small `β` and narrow-interval misclassification** — `src/solvers/final_size.jl:553-597`
   - Bisection stopping criterion `b_b - a_b > tol * max(1.0, b_b)` (lines 561, 584) enforces an **absolute** floor `tol = 1e-12` when `b_b < 1.0`. If the true multiplier is $\lesssim 10^{-12}$ (or even $10^{-8}$), relative precision collapses (`hi_search = 1.0` terminates immediately at `lo = 1e-12` even if true $c^* = 10^{-14}$). Also, if an interval has width $< \text{tol}$, `lo` and `hi` can both round past $c_2$, causing line 596 (`z_of_c(mid) == z_obs`) to falsely mark a nonempty interval as `nonempty = false`.
   - Additionally, `_extract_unit_beta_scale` (`src/solvers/final_size.jl:392-412`) verifies `B2 ≈ 2 * B1` but does **not** check that `P` and `rates` are invariant to `param`; if `param` also appears in recovery or branching weights, `beta_interval` silently holds `P` and `rates` frozen at `param = 1.0`.

7. **[Medium] `rao_blackwell_posterior` tail clamp can sample outside `[iv.lo, iv.hi)`** — `src/solvers/final_size.jl:645`
   - `quantile(prior, clamp(q_prob, 1e-15, 1.0 - 1e-15))` clamps `q_prob` to `[1e-15, 1 - 1e-15]`. When `cdf(prior, iv.lo) > 1 - 1e-15` (upper tail) or `cdf(prior, iv.hi) < 1e-15` (lower tail), the returned posterior draw falls **outside** `[iv.lo, iv.hi)`. Also uses `LANE_INIT` with `(0, 0, 1)` instead of a dedicated sub-id/lane.
   - **Fix**: Clamp within `[cdf_lo, cdf_hi]` (or use `invlogcdf`/`Truncated(prior, iv.lo, iv.hi)`).

8. **[High] `InitialHistory` silently ignores unknown compartment keys, extra ages, and unvalidated direct construction** — `src/distributions.jl:170-185, 732-741`
   - Constructing `InitialHistory(Dict(:Inf => [1.0]))` (typo for `:I`) silently returns `ages_vec === nothing` at line 733 and initializes every occupant with age `0.0` with no error or warning. Direct `InitialHistory(dict)` (line 170) bypasses non-negativity checks, and providing more ages than `u0[comp]` is silently ignored.

9. **[Medium] `AgeDensity` ignores `max_age` for `UnivariateDistribution` and hardcodes `scale_hint = 1.0` for functions** — `src/distributions.jl:154-162, 544-612, 800-806`
   - When `ic.source isa UnivariateDistribution`, line 802 draws directly from `ic.source` without truncating to `[0, ic.max_age]`. When `ic.source` is a `Function` with `max_age = Inf` and mean age $10^3$ or $10^{-3}$, `scale_hint = 1.0` (line 804) maps $>99\%$ of mass into the single extreme panel of the 32-panel rational transform `u / (1 - u)`.
   - Additionally, in `_sample_age_from_density` (line 605-611) and `_sample_euler_lotka_single` (line 623), when `t_cap = Dirac(τ).value` is finite, Float64 rounding can yield `age == τ` (e.g., `prevfloat(1.0) * 0.5000000000000001 == 0.5000000000000001`), triggering a spurious `DomainError` in `sample_conditional_residual` (`age >= tau`, line 498).

10. **[Medium] `with_sellke` silently ignores untagged `PassageSpec(dist)` and forbids incremental/composite specification** — `src/distributions.jl:1218-1293`
    - Line 1252: `ps = val isa PassageSpec ? val : ...` leaves `val.source == :_` and `val.rx_tag == :direct` intact when passed via `(:I => :R) => PassageSpec(Gamma(2, 1))`. In `compile_autonomous_exits` (line 934), `if v.source !== :_` skips indexing it, so the specification is **silently ignored**.
    - Tracking `existing_compartments` prevents calling `with_sellke` sequentially for two exits from the same compartment (`I --> R1`, then `I --> R2`) or combining `exits` + `branches` on the same compartment (`:composite`), even though `@sellke_network` and `compile_autonomous_exits` allow both.

11. **[Medium] `@sellke_network` reaction tags collide across `sellke_extend` & AST parser gaps** — `src/dsl.jl:253, 423, 494, 528`, `src/metadata.jl:64`
    - `rx_counter` starts at `0` per `@sellke_network` invocation, generating `:sellke_rx_1`, `:sellke_rx_2`, etc. Calling `sellke_extend(rn1, rn2)` on two `@sellke_network` models with `~ Dist` immediately collides on key `:sellke_rx_1` and throws `Conflicting Sellke reaction metadata`.
    - `_collect_species_names_from_block!` (`dsl.jl:146-168`) and `_collect_declared_params!` (`dsl.jl:170-192`) do not unwrap `:block` inside multi-line `@species begin ... end` / `@parameters begin ... end` or handle default initial values `@species S(t) = 100 [susceptibility = ...]`; `_parse_sellke_block` (`dsl.jl:296-312`) also fails to parse species metadata when `= u0` is present.
    - `_symbolic_mean_expr` (`dsl.jl:86-118`) breaks on keyword distribution arguments and silently emits fallback rate `1.0` (only logging a `note`, no `@warn`) for distributions without closed-form symbolic mean rules (e.g., `Pareto`, `MixtureModel`, `Truncated`).
    - `_build_param_closure` (`dsl.jl:194-199`) evaluates distribution constructors in caller scope (`esc`), failing with `UndefVarError: Gamma` if the user loaded only `using Sellke` without `using Distributions`.
    - `noise.jl:179,188,197,211`: `_inv_dwell` silently clamps negative quantiles (`q < 0.0 ? 0.0 : q`) instead of throwing `DomainError` when a distribution has negative support. `pack_entity_id` (`noise.jl:288-290`) silently wraps/truncates if `class_id > 65535` or `rank_or_agent >= 2^48`.

12. **[Medium] `surrogate_rates_competing` quadrature accuracy & infinite-mean / discrete distribution bugs** — `src/distributions.jl:285-370`
    - Fixed 8-panel Gauss-Legendre on `[0, t_cap]` converges slowly ($O(h^{1/2})$) on integrable density singularities at $t = 0$ (e.g., `Gamma(0.5, 1.0)`), misestimating routing probabilities `probs`. If all distributions have infinite mean (`mean(d) == Inf`), `s = Inf` at line 335 produces `NaN` in `s * u / om`. Discrete distributions other than `Dirac` return `probs = 0` because `pdf` vanishes off the integers.

### 1.3 Trajectory Engines (`individual.jl`, `order_stat.jl`, `hybrid.jl`, `network.jl`, `discrete.jl`, `rtc.jl`, `tree.jl`)

13. **[Critical] `SellkeIndividual` and `SellkeDiscrete` discard `draw_permutation` on `equivalence === :labelled`** — `src/solvers/individual.jl:284, 1036-1038`, `src/solvers/discrete.jl:453-455`
    - Both engines execute:
      ```julia
      if report.equivalence === :labelled && na > 0
          _ = draw_permutation(noise, c_idx, na)
      end
      ```
      The permutation is **never stored or used** (`eid = pack_entity_id(pool.class_idx, k)` uses unpermuted rank `k`). Thus: (a) under `:labelled`, agent #1 is always infected first instead of an exchangeable uniformly random label (`LANE_PERM`), violating labelled equivalence whenever individuals carry downstream identity/tree linkage; (b) `O(N)` memory and RNG work is allocated and thrown away on every solve.

14. **[Critical] `TransmissionTree` bugs in `individual.jl`, `discrete.jl`, and `tree.jl`** — `src/solvers/individual.jl:836-843, 885-907`, `src/solvers/discrete.jl:965-972, 1024-1044`, `src/tree.jl:105-137, 202-270`
    - **Omitted `:entry` imports (`0 --> I`)**: When an infected case enters an autonomous compartment via a spontaneous `:entry` reaction (e.g., case importation `∅ --> I`), neither `individual.jl` (`885-907`) nor `discrete.jl` (`1024-1044`) inserts the case into `TransmissionTree` or `tree.fenwick_pools[dest]`. Secondary infections caused by imported cases are silently misattributed to other active infectives in `I` (or get `infector = 0`), even though `TransmissionTree`'s docstring promises `0` for external `:import` cases.
    - **SIRS recovery time recorded at waning (`R --> S`) instead of recovery (`I --> R`)**: In `individual.jl:837-842` (`discrete.jl:966-971`), because `R` is non-absorbing in SIRS (`R --> S`), `I --> R` re-inserts the recovered individual into `fenwick_pools[R]` and leaves `t_rec_time = Inf` until `R --> S` fires! `to_newick` then uses immunity-waning time as the tip sampling time.
    - **Zero-weight overshoot in `_fenwick_sample`**: `_fenwick_sample` (`src/tree.jl:105-137`) uses `fp.total` (which can drift above `fp.tree[end]` after cancellations) and line 122 checks `fp.slot_to_node[slot] == 0` without checking `fp.weights[slot] <= 0.0`. Floating-point overshoot can attribute transmission to a zero-infectivity individual (`ι == 0`). Also `_fenwick_insert!` lacks a duplicate `node_id` guard, and `_build_newick_host` (`tree.jl:202-218`) uses linear recursion over `child_idx` (risking `StackOverflowError` on large superspreading clusters) while rounding branch lengths to 8 digits.

15. **[High] `SellkeHybrid`: `AnalyticInversion` & `QuadratureInversion` ignore `:entry` reactions (and `AnalyticInversion` ignores `ContinuousFlow`)** — `src/solvers/hybrid.jl:1109-1188`
    - Neither `AnalyticInversion` nor `QuadratureInversion` inspects `entry_rxs` or `entry_residuals`. Any model with `∅ --> X` (births, immigration, shedding) solved with these backends silently drops all entry reactions. `AnalyticInversion` also passes `u` to `cum_hazard_fn` without integrating `ContinuousFlow` or rejecting `cflow !== nothing`.

16. **[High] `SellkeHybrid`: `CHVInversion` plateau stiffness (`ε_floor = 1e-14`) and `t_limit` budget bug** — `src/solvers/hybrid.jl:821-866`
    - When `phantom_rate == 0.0` and $\lambda_{\text{tot}}(t)$ drops to $0$ (e.g., seasonal threshold or zero-infective plateau), `ε_floor = 1e-14` sets $dt/ds = 10^{14}$. `_dopri5_integrate!` hits `max_steps = 200_000` inside $\Delta t \approx 2 \times 10^{-9}$, returning `hit = false` with `y_end[1] < t_limit`; lines 858-903 then treat the step-limit abort as a real CHV event jump and consume the budget!
    - At line 848: `if res_chv.hit || y_end[1] >= t_limit - 1e-13`, if the CHV budget expired *right before* `t_limit` (`hit == false`), line 849 sets `chv_budget_new = 0.0` and returns `:limit` without drawing a new budget, producing a zero-budget step (`t1 <= t0`) on the next iteration.

17. **[High] `SellkeHybrid`: DOPRI5 root-finding tolerance floored at `reltol` (`1e-7`) and discards Hermite work** — `src/solvers/hybrid.jl:387-437`
    - Line 413 sets `tol_g = max(abstol, reltol * max(1.0, abs(g1 - g0)))`. Because `max(1.0, ...) >= 1.0`, `tol_g` is **never smaller than `reltol`** (`1e-7` by default), even if the user sets `abstol = 1e-12`! Meanwhile lines 388-407 run 34 cubic Hermite bisection evaluations and then throw away the bracket `[hlo, hhi]` by resetting `lo = 0.0, hi = 1.0` at line 411.
    - Also `stop_cond` requires `g0 <= 0.0 && g1 >= 0.0` (line 380); any slight numerical overshoot `g0 > 0` misses the root completely.

18. **[High] `SellkeHybrid`: `@infectivity` kernels discard initial age on non-`InitialHistory` ICs and `CHV`/`Thinning` `eid` collides across groups** — `src/solvers/hybrid.jl:1252-1255, 1609-1615, 1701-1721`
    - Line 1610 sets `init_age = 0.0` for `:equilibrium`, `GrowthAge(r)`, and `AgeDensity(f)` on `@infectivity` renewal models, throwing away the initial age sampled inside `sample_initial_autonomous_hop` and evaluating $\lambda_I(t - t_0)$ instead of $\lambda_I(a_0 + t - t_0)$.
    - In aggregate inverters (`CHVInversion`, `ThinningInversion`), line 1255 computes `eid = pack_entity_id(grp.class_idx, agg_rank[g_star])`. When one driven class has two exit groups (`g_star = 1, 2`), both produce `(class_idx, 1)`, **colliding in `active_inf_map[eid]`** (overwriting active infectives!) and correlating dwell draws.
    - In `ThinningInversion` (`line 943`), when `upper_bound` returns `0.0`, it skips the window without checking $\lambda_{\text{true}} = 0.0$, silently missing bound violations.
    - In `ScheduledIntervention` (`lines 1701-1721`), interventions at `t == t0` are silently dropped (`t0 < iv.time`), and updating a parameter used in autonomous dwell/heterogeneity specs is silently ignored (only driven/entry hazards and kernels are recompiled).

19. **[High] `SellkeNetwork` & `SellkeDiscrete` (`Households` and `NetworkContact`) critical correctness bugs** — `src/solvers/network.jl:264, 345-387, 474, 566-898`, `src/solvers/discrete.jl:1371, 1402, 1479, 1724, 1730-1731, 1796, 1873`
    - **`Households` unordered `Dict` bug** (`network.jl:762-764, 796-798`; `discrete.jl:1730-1731`): Infection destination is chosen via `c_ref = first(keys(rx_for_comp)); cands[1]`, iterating an unordered `Dict` and always taking the first reaction! Multi-destination/multi-strain household models silently drop all other infection destinations and become `Dict`-hash non-deterministic.
    - **`Households` silently breaks `R --> S` (SIRS) re-entry** (`network.jl:860`; `discrete.jl:1873`): Autonomous transitions whose destination is `s_sp` fall into `else node_comp[j] = 0`, incrementing `u[S]` while removing the node from `hh_susc_lists` forever.
    - **`_simulate_households` silently ignores `save_transmission_tree = true`** (`network.jl:897`) instead of throwing an informative `ArgumentError` like `SellkeDiscrete` does.
    - **`_simulate_discrete_households` `NaN` heap corruption** (`discrete.jl:1724, 1796`): When `hazard_mode === :probability` and `p_l == 1.0`, `A_hh[h]` becomes `Inf`. If the household later becomes inactive while containing an immune member (`Q[i_next] == Inf`), `sync_inactive_key!` computes `Q[i_next] - A_hh[h] = Inf - Inf = NaN` and pushes `NaN` into `MutableBinaryMinHeap`.
    - **`_simulate_network_graph` `1e-15` clamp and `KeyError(0)`** (`network.jl:264, 353-380`): `λ_new <= 1e-15 ? 0.0 : λ_new` silently kills genuinely small edge hazards $\le 10^{-15}$ (e.g., `SpatialKernel` tails or large `complete_network`). Conversely, if floating-point subtraction leaves `λ_in[i_star] > 1e-15` after all neighbors have recovered, `tot_w == 0.0`, `donor_c` remains `0`, and `rx_for_comp[0]` throws `KeyError(0)`.
    - **Founder `eid` switch & missed `reentry_count` on networks** (`network.jl:385, 474`; `discrete.jl:1402, 1479`): Founders start with `eid = (0, j)` at `t0` and switch to `eid = (1, j)` on autonomous hop $\ge 2$; multi-outcome re-infections use `pack_entity_id(1, i_star)` ignoring `reentry_count[i_star]`.
    - **`SellkeNetwork` silently ignores `:entry` reactions and `@infectivity` kernels** (`network.jl:44-78`), and `_select_initial_infected_nodes` (`network.jl:129`) does not check `allunique(explicit)`.
    - **`SellkeDiscrete` `t_end == Inf` premature stop** (`discrete.jl:621-632`): On time-dependent hazards that start at `0` at `t0` (turning positive later), `ΔΛ == 0` causes premature termination at `t0`.

20. **[High] `SellkeIndividual` `:per_agent` heterogeneity bug, counter outcome collision, and `u_eff` drift** — `src/solvers/individual.jl:324, 345, 700-703, 809-811, 1047`
    - Lines 324, 345, 1047 apply susceptibility `α` to `g_loc == 1` instead of `groups[g_ids[g_loc]].is_infection_group`; if a driven class has only non-infection exits (`2S --> S + V`), `g_loc = 1` is wrongly scaled by `α`.
    - Lines 700-703 (`use_l1_B`): `findfirst(==(u_entry), grp.outcome_dests)` collapses distinct reactions that share the same autonomous destination `dest` but have different counter stoichiometries (`C1` vs `C2`), always firing only the first reaction.
    - Line 810: `u_eff[ev.src_u] -= ev.infectivity` accumulates floating-point drift on long endemic heterogeneous-infectivity runs.

21. **[Medium] `SellkeOrderStat` `eid` collision for `>= 101` driven classes** — `src/solvers/order_stat.jl:234`
    - `pack_entity_id(grp.class_idx + 100 * (grp.group_local - 1), rank_g)` collides if a multi-type/spatial model has $\ge 101$ driven compartments (`class_idx = 101, group_local = 1` collides with `class_idx = 1, group_local = 2`).

### 1.4 Problem Converters & Diagnostics (`src/convert.jl`, `src/problem.jl`, `src/diagnostics.jl`, `src/experimental.jl`)

22. **[High] `SciMLBase.remake` drops `allow_shed_species` and `solve(prob, SellkeChainBinomial(); seed=...)` drops `noise`** — `src/problem.jl:72-109, 313-323`
    - `SellkeProblem` does not store `allow_shed_species`, so `remake(prob; p = new_p)` calls `classify_params` with `allow_shed_species = false`, breaking `T19` shedding models on `remake`.
    - `solve(prob::SellkeProblem, SellkeChainBinomial(); seed = 999)` computes `tape` at lines 233-240 and then **never forwards it** at line 323 (`DiscreteProblem` uses `prob.noise` instead).
    - Also, `DiscreteProblem(prob)` (`src/convert.jl:1740`) embeds a mutable `Random.Xoshiro` inside `dprob.p` (`_ChainBinomialParams`), so calling `solve(dprob, SellkeChainBinomial())` twice without `rng=` mutates `dprob.p.rng` and yields non-reproducible trajectories across calls.
    - `SellkeChainBinomial` (`src/convert.jl:1837`) uses `n_steps = floor(Int, (t1 - t0) / dt_use + 1e-12)`, **truncating the final partial step** whenever `t1 - t0` is not an integer multiple of `dt_use` (unlike `SellkeDiscrete`).

23. **[High] Erlang `:equilibrium` initial condition wrong with competing exponential exits; `@branch` multi-unit production bug** — `src/convert.jl:1011-1015, 1042-1046, 1115, 1212`
    - Under `initial_condition = :equilibrium` (`for_fluid = true`), `_lower_to_markov_system` sets `u0_new` uniformly across stages (`u0[i] / k` for `:single_chain`, `br.prob / br.rate / eq_tot` for `:multi_branch_chains`). When competing exponential exits exist (`!isempty(pl.exp_exit_rates)`, e.g. `Gamma(k)` recovery competing with `Exponential` mortality $\mu$), the stationary age/stage distribution decays geometrically as $(r / (r + \mu))^{j-1}$, not uniformly!
    - At lines 1115 and 1212, if a reaction produces `dn >= 2` units of a `@branch` species (e.g., `∅ --> 2I`), `dn == 1` excludes it from `multi_br_prods`, silently routing 100% of units to branch 1 instead of throwing or splitting.
    - Also, `_lower_to_markov_system` bakes numeric `Float64` stage/surrogate rates into Catalyst reactions while keeping `ad.parameters`, so `remake(ode_prob; p = ...)` silently fails to update Erlang chain rates.

24. **[High] `sellke_residuals` misclassifies non-infection exits and fails on SIRS, heterogeneity, and hybrid solutions** — `src/diagnostics.jl:115-158`
    - Line 135 treats **every** decrease `u_pre[d_sp] - u_post[d_sp] > 0` as an infection event (`censored = false`), misclassifying vaccination (`S --> V`) or death (`S --> ∅`) as infections instead of right-censored exits!
    - Re-entrant models (`SIRS` `R --> S`) are broken because `residuals` records $\Lambda(T_i)$ from $t_0$ instead of $\Lambda(T_i) - \Lambda(T_{\text{enter}})$.
    - `ContinuousFlow`, `@infectivity` kernels, `ScheduledIntervention`, and `[susceptibility]`/`[infectivity]` heterogeneity are ignored (`h_eval` receives raw `u_pre` on a left-Euler step `h(ts[k]) * dt`), and `saveat`-coarsened solutions are not rejected.

25. **[Low] Minor bugs in `problem.jl`, `experimental.jl`, `convert.jl`, `rtc.jl`**
    - `src/problem.jl:54`: `u0map isa AbstractVector{<:Integer}` skips length and non-negativity checks (`simulate_rtc` checks them, `SellkeProblem` constructor does not).
    - `src/experimental.jl:63-70`: `lowrank_final_size` double-counts duplicate indices in `initial_infected`.
    - `src/convert.jl:1343-1388`: `ODEProblem(prob; continuous_flow = cf)` silently drops `cf.jump_affect!` and leaves `oprob.p = NullParameters()`.
    - `src/convert.jl:1634` vs `1587`: in `DiscreteProblem(..., hazard_mode = :probability)`, `entry_rxs` multiplies rate by `dt` while `out_rxs` treats `p` as `dt`-independent per step.
    - `src/solvers/rtc.jl:305` & `individual.jl:933`: hitting `n_events == maxevents` exactly at `t == t_end` returns `:MaxIters` instead of `:Success`.

---

## 2. API, DSL, and Ergonomics Improvements

1. **[High] Remove `export gamma` and eliminate `Distributions` leakage in `@sellke_network`** (`src/Sellke.jl:11, 40`, `src/dsl.jl:108-110, 194-199`)
   - Exporting `SpecialFunctions.gamma` pollutes user `Main` scope and collides directly with the most common parameter name in epidemiology (`γ`/`gamma` recovery rate). Users writing `using Sellke; gamma = 0.2` or `@reaction_network begin gamma, I --> R end` hit assignment/redefinition errors.
   - `_symbolic_mean_expr` should emit `$(GlobalRef(SpecialFunctions, :gamma))` (or precompute/wrap outside Catalyst's bare AST symbol lookup), and `_build_param_closure` should resolve standard `Distributions` constructors (`Gamma`, `Weibull`, `Exponential`, `LogNormal`, `Dirac`, etc.) against `Distributions` via `GlobalRef` when unqualified, so `@sellke_network` works with `using Sellke` alone without requiring `using Distributions`.

2. **[Medium] Fix `@sellke_network` syntax coverage and `with_sellke` ergonomics** (`src/dsl.jl:146-357`, `src/distributions.jl:1218-1293`)
   - Support Catalyst's `@species begin ... end`, `@parameters begin ... end`, and inline initial defaults `@species S(t) = 100 [susceptibility = Gamma(2, 1)]` inside `@sellke_network`.
   - Allow incremental `with_sellke` calls across multiple exits/branches on the same compartment (e.g., attaching `:I => :R1` and `:I => :R2` sequentially or combining with `BranchSpec`), and automatically bind `source`/`dest` when a user passes `(:I => :R) => PassageSpec(Gamma(2, 1))` instead of silently ignoring `:_'` tags.
   - Provide a readable `PassageSpec` / `with_sellke` constructor for the `[misc]` tier options (`:gamma`, `:weibull`, `:lognormal`, `:fixed`), and emit `@warn` (not just silent `notes`) when `_symbolic_mean_expr` falls back to `1.0`.
   - Accept keyword arguments like `initial_condition`, `allow_shed_species`, and `equivalence` consistently across `beta_interval`, `rao_blackwell_posterior`, and `remake`, and preserve `allow_shed_species` as a field on `SellkeProblem`.

3. **[Medium] Fix `SymbolicIndexingInterface` on hierarchical systems & `SellkeSolution` ergonomics** (`src/problem.jl:162-194`, `src/adapter.jl:368-419`)
   - `SymbolicIndexingInterface.symbolic_container(prob::SellkeProblem)` returns unflattened `prob.system`, whereas `prob.u0` and `sol.u` match `prob.report.structural.adapted.system`. Pointing `symbolic_container` to `adapted.system` and implementing `variable_index`, `is_variable`, `parameter_index`, and `is_parameter` makes SciML `SII` tooling (`getp`, `getu`, `sol[sys.sub.S]`) work uniformly.
   - `resolve_u0` (`adapter.jl:405`) should accept exact integer-valued floats (e.g. `[:S => 99.0]`, very common in SciML) with `isinteger(v)` and optionally fall back to `ModelingToolkitBase.defaults(adapted.system)` for omitted defaults in `u0map` / `pmap`.
   - Unify `RTCSolution` (`src/solvers/rtc.jl:98`) with `SellkeSolution` (currently `simulate_rtc` returns `RTCSolution` while `solve(prob, SellkeRTC())` wraps it in `SellkeSolution`, duplicating `getindex` and `(sol)(t)`).
   - Add a `seed`/`replicate`/`noise` forwarding path to `solve(prob, SellkeChainBinomial(); ...)` (`problem.jl:323`) and support `t_query` vector / matrix output helpers (`sol[[:S, :I]]` or `hcat(sol.u...)`) cleanly.

4. **[Medium] Unify `SellkeHybrid` diagnostics & `DiscreteProblem` / `Network` error clarity** (`src/solvers/hybrid.jl:1755`, `src/solvers/network.jl:897`)
   - `SellkeHybrid` returns an empty `severity = Dict()` even on `xc`-free time-varying models where severities are trivially tracked.
   - `SellkeNetwork(Households(...))` should throw an explicit `ArgumentError` on `save_transmission_tree = true` (matching `SellkeDiscrete`), and should reject unsupported `:entry` reactions or `@infectivity` kernels rather than silently ignoring them.
   - `SellkeOrderStat` stores an unused `rebase_interval::Int` field (`order_stat.jl:18`); either omit it or document it as a no-op compatibility kwarg on the constructor only.

---

## 3. Algorithmic, Performance, and Memory Optimizations

1. **[High] Eliminate per-`remake` LLVM JIT recompilation in `classify_params` & `_compile_hazard_functions`**
   - *Where*: `src/classify.jl:547-565, 805`; `src/problem.jl:86-88`; `src/solvers/individual.jl:66-77`; `src/solvers/hybrid.jl:1714-1715`.
   - *Issue*: `_diagnostic_linearity_probe` compiles a fresh `RuntimeGeneratedFunction` via `Symbolics.build_function` for **every driven reaction on every `classify_params` / `remake(prob; p = θ)` call**, and `_get_cached_propensities` / `_build_driven_plan` compile new `RGF`s for every `CompilationReport`. In parameter sweeps, ABC, or MCMC loops using `remake(prob; p = θ)`, this causes milliseconds-to-seconds of compilation latency and unbounded `RGF` cache growth per parameter evaluation.
   - *Strategy*: Compile `(out, u, p_vec, t)` **once** in `classify_structure` (Pass 1) and keep a parameter-vector buffer `p_vec::Vector{Float64}` per `CompilationReport` / `ScheduledIntervention`. Pass 2 and `ScheduledIntervention` then become **zero-codegen, zero-allocation** vector updates.
   - *Estimated impact*: **10×–100× speedup** on `remake`-based inference/parameter-sweep workflows and eliminates memory leaks from generated functions.

2. **[High] Fix `SellkeHybrid` DOPRI5 closure allocations & redundant root-finding RHS evaluations**
   - *Where*: `src/solvers/hybrid.jl:387-437, 682-720, 823-844, 936, 1121-1174`; `ext/SellkeOrdinaryDiffEqExt.jl:11-33`.
   - *Issue*: `_step_calendar_time!`, `_step_chv!`, and `_step_thinning!` construct new closures (`aug_rhs!`, `stop_fn`, `chv_rhs!`, `chv_stop`, `xc_rhs!`) on **every discrete event step**, boxing captured locals. Inside `_dopri5_integrate!`, root localization executes 34 cubic Hermite bisections, discards the tight bracket `[hlo, hhi]`, resets `lo = 0, hi = 1`, and performs up to 30 full 7-stage DOPRI5 trial steps ($\sim 180$ RHS calls per event). `SellkeOrdinaryDiffEqExt` similarly constructs a new `ODEProblem` + `ContinuousCallback` every jump instead of `SciMLBase.init` + `reinit!`. `QuadratureInversion` re-integrates from `t` to `s` inside every bisection step.
   - *Strategy*: Replace per-step closures with concrete callable workspace structs; use the Shampine 4th/5th-order dense DOPRI5 interpolation polynomial (or refine starting from the `[hlo, hhi]` Hermite bracket with 1–2 final DOPRI5 evaluations); cache cumulative quadrature panels in `QuadratureInversion`; reuse an `ODEIntegrator` via `reinit!` in `SellkeOrdinaryDiffEqExt`.
   - *Estimated impact*: **5×–20× speedup** and near-zero per-step GC pressure on `SellkeHybrid`.

3. **[High] Replace `Dict` iteration in `@infectivity` kernels (`_ActiveInfective`) & `final_size` linear lookups**
   - *Where*: `src/solvers/hybrid.jl:511-563`; `src/solvers/final_size.jl:186, 540-547`.
   - *Issue*: `_update_kernel_u_eff!` iterates `active_inf_map::Dict{UInt64, _ActiveInfective}` (`mutable struct` heap nodes) on **every DOPRI5 stage** (6+ times per step). In `final_size.jl`, `findfirst(==(u), l1.autonomous)` scans linearly on every shedding hop, and multitype `beta_interval` allocates a fresh `CompilationReport` + re-sorts `het_pairs` + re-accumulates founders on every bisection call (~60×).
   - *Strategy*: Store immutable `_ActiveInfective` structs in a dense swap-remove `Vector` indexed by a `Dict{UInt64, Int}` (or slot array); precompute `auto_pos::Vector{Int}` once; hoist founder accumulation and `het_pairs` outside `z_of_c` in multitype `beta_interval`.
   - *Estimated impact*: **3×–10× speedup** on `@infectivity` renewal models and **10×–50×** on multitype `beta_interval`.

4. **[High] Precompute panel CDFs once in `_sample_age_from_density` (ADR-006 initial conditions)**
   - *Where*: `src/distributions.jl:544-612, 745-806`.
   - *Issue*: Every single initial occupant in `:equilibrium`, `GrowthAge(r)`, or `AgeDensity(f)` on non-`Exponential`/`Dirac` compartments runs 32-panel × 32-pt Gauss-Legendre quadrature (1,024 `ccdf` calls) plus ~45 bisection sub-integrals (~1,440 `ccdf` calls) from scratch! For $I_0 = 1{,}000$, that is **~2.5 million `ccdf` calls** at `t = t0`.
   - *Strategy*: Precompute and cache the 32-panel cumulative weights once per `(CompiledAutonomousExit, initial_condition)` on `CompilationReport._ReportCache`, and consider 1D Gauss-Kronrod/Chebyshev or Hermite interpolation within the hit panel.
   - *Estimated impact*: **100×–1000× speedup** for non-exponential `:equilibrium` / `GrowthAge` initialization when $I_0 \ge 50$.

5. **[Medium] Eliminate `try/catch` in `draw_from_dist` / `_draw_dwell_fast` (`Poisson`, `DiscreteNonParametric`, `Erlang`, `Dirac{Int}`)**
   - *Where*: `src/noise.jl:142-230`; `src/solvers/final_size.jl:192`; `src/solvers/discrete.jl:1006`.
   - *Issue*: `_draw_dwell_fast` only specializes on `{Float64}` concrete subtypes (`Gamma{Float64}`, `Dirac{Float64}`, etc.), missing `Dirac{Int}` and `Erlang{Float64}`. Worse, discrete distributions (`Poisson`, `DiscreteNonParametric`, `Geometric`) fall into generic `_inv_dwell` which calls `try Distributions.invlogccdf(d, -e) catch`, throwing and catching a `MethodError` on every single draw (e.g., every `discrete.jl` entry step and every `T19` shedding event).
   - *Strategy*: Dispatch `_inv_dwell(d::DiscreteUnivariateDistribution, e, u)` directly to `quantile(d, u)` (bypassing `try/catch`), add `Erlang{Float64}` and `Dirac{<:Real}` / `Exponential{<:Real}` / `Gamma{<:Real}` type patterns in `_draw_dwell_fast` and `_inv_dwell`.
   - *Estimated impact*: **5×–20× speedup** on `T19` shedding and `SellkeDiscrete` entry-heavy models.

6. **[Medium] Optimize `_DrivenClassPool` (`BitVector`/flat arrays, `O(N)` heapify, in-place rebase) & `SellkeOrderStat` Markov compartments**
   - *Where*: `src/solvers/individual.jl:237-389, 1040-1055`; `src/solvers/order_stat.jl:24-370`; `src/solvers/discrete.jl:457-473`.
   - *Issue*: `:per_agent` mode stores `active_agents::Dict{Int, Float64}` (hash lookup on every heap clean/pop), pushes `na` elements one-by-one (`O(N log N)` with vector reallocations) instead of `O(N)` `heapify`, and `_rebase_pools!` pops/re-pushes every element using a temporary `Vector` (`O(M log M)` + allocations) instead of subtracting `shift` from `h.valtree` in place (`O(M)`, preserving heap invariant!). In `individual.jl:508-520` and `order_stat.jl:78-90`, `u_eff` is copied across all `n_sp` entries on every jump even when `!has_het_inf`. And `SellkeOrderStat` maintains an individual `BinaryMinHeap{_AutoEvent}` for pure `:markov` autonomous compartments even though `:counts` only requires one `O(1)` compartment clock per Markov species.
   - *Strategy*: Replace `Dict{Int, Float64}` with a `Vector{Float64}` + `BitVector` (or `NaN`/`<0` sentinel); use `O(N)` `BinaryMinHeap` construction; shift `h.valtree .-= shift` in place on rebase; skip `u_eff` copy when `!has_het_inf`; optionally aggregate pure `:markov` autonomous compartments in `SellkeOrderStat`.
   - *Estimated impact*: **2×–4× speedup** and lower memory on `:per_agent`, rebasing, and large-`I` `SellkeOrderStat` runs.

7. **[Medium] Avoid `O(N^2)` `MultiLayer` global expansion, optimize `Households` active scan & `_chain_binomial_step!`**
   - *Where*: `src/solvers/network.jl:630, 697, 747, 919-925`; `src/solvers/convert.jl:1566-1575`; `ext/SellkeJumpProcessesExt.jl:78-87`.
   - *Issue*: `_multilayer_to_network` expands `β_global > 0` into a dense $O(N^2)$ `NetworkContact` graph; `_simulate_households` iterates `active_hhs::Set{Int}` per event; `_chain_binomial_step!` invokes `Distributions.Multinomial` (re-validating `isprobvec` every step); `SellkeJumpProcessesExt` re-evaluates all `n_rx` propensities inside each of `n_rx` `VariableRateJump` closures ($O(n_{\text{rx}}^2)$ work per evaluation).
   - *Strategy*: Keep `β_global` separate from sparse local edges in `MultiLayer` (just like `Households`); replace `Set{Int}` in `Households` with a swap-remove `Vector{Int}` + `BitVector` (or two-level heap if `β_global == 0`); replace `Multinomial` in `_chain_binomial_step!` with sequential conditional `Binomial` draws; compile scalar propensity functions per reaction in `SellkeJumpProcessesExt`.

---

## 4. Prioritized Summary Table

| Severity | Component & Location | Issue Summary | Recommended Action |
| :--- | :--- | :--- | :--- |
| **Critical** | `individual.jl:1036-1038`, `discrete.jl:453-455` | `equivalence === :labelled` draws `O(N)` permutation and discards it; unpermuted ranks used as `eid` | Either map `eid` via lazy Fisher–Yates/Feistel permutation on `LANE_PERM` or enforce count-only vs lazy labelled bijection |
| **Critical** | `individual.jl:836-843, 885-907`, `discrete.jl:965-972, 1024-1044`, `tree.jl:105-137, 202-270` | `TransmissionTree` omits `:entry` imports (`0 --> I`), sets SIRS recovery time at `R --> S` waning, `_fenwick_sample` can pick `ι == 0` nodes, recursive Newick overflows stack | Insert `:entry` cases into tree & Fenwick pool, close `t_rec_time` on leaving infectious set, clamp `target` to `fp.tree[end]` & check `weights[slot] > 0`, make Newick builder iterative |
| **High** | `classify.jl:831-835, 852` | L1.5 `scale = max(..., 1.0)` silently passes rank-2 models as `:final_size` when $\beta / N \lesssim 10^{-6}$ (`N >= 10^6`) | Normalize nonzero rows of `K` before minor checks and drop `1.0` floor; pick `argmax` row for `P_mat` |
| **High** | `final_size.jl:426-443, 474-475, 540-597` | `beta_interval` & `rao_blackwell_posterior` drop `initial_condition`; multitype drops `shedding`, has `tol` floor at `1.0`, and can misclassify narrow intervals; `_extract_unit_beta_scale` ignores `P`/`rates` | Forward `initial_condition` and `shedding`; fix relative bisection tolerance; hoist founders/`het_pairs`; verify `P` and `rates` invariance |
| **High** | `network.jl:762-764, 796-798, 860, 897`, `discrete.jl:1724, 1730-1731, 1873` | `Households` picks `first(keys(rx_for_comp))` from unordered `Dict`, drops `R --> S` re-entrants to `0`, ignores `save_transmission_tree`, and hits `Inf - Inf = NaN` heap corruption in `:probability` mode | Draw reaction outcome proportionally from sorted keys; handle `dest == s_sp` re-entry in `Households`; error on `save_transmission_tree`; track `p == 1.0` without `A_hh = Inf` |
| **High** | `network.jl:264, 353-387, 474`, `discrete.jl:1371, 1402, 1479` | `NetworkContact` clamps valid rates `<= 1e-15` to `0`, can `KeyError(0)` when `tot_w == 0`, switches founder `eid` on hop 2, ignores `reentry_count` on multi-outcome, ignores `:entry`/`@infectivity` | Remove fixed `1e-15` clamp (recompute `λ_in` on zeroing), guard `tot_w == 0`, preserve founder `eid` across hops, reject unsupported `:entry`/`@infectivity` |
| **High** | `hybrid.jl:387-437, 821-903, 1109-1188, 1255, 1609-1615, 1701-1721` | `Analytic`/`QuadratureInversion` drop `:entry` (& `ContinuousFlow`); `CHV` stalls at zero plateaus (`1e-14`) & mishandles near-`t_limit` expiry; DOPRI5 `tol_g >= reltol`; `eid` collides in `active_inf_map`; `@infectivity` resets initial age to `0` | Support `:entry` or explicitly reject; handle zero-plateau segments & `hit` check in CHV; fix `tol_g` and dense DOPRI5 root-finding; key `agg_rank` by class/group; preserve sampled initial age for kernels |
| **High** | `individual.jl:324, 345, 700-703, 810, 1047` | `:per_agent` scales `g_loc == 1` even if non-infection; `use_l1_B` collapses distinct counter nets; `u_eff` accumulates drift | Check `is_infection_group`; key `outcome_nets` properly; recompute `u_eff` on rebase |
| **High** | `problem.jl:72-109, 313-323`, `convert.jl:1740, 1837` | `remake` drops `allow_shed_species`; `solve(prob, SellkeChainBinomial(); seed=...)` drops `tape`; `DiscreteProblem` mutates shared `rng`; `SellkeChainBinomial` drops partial final step | Store `allow_shed_species` on `SellkeProblem`; forward `noise` and isolate RNG per solve; handle partial final step `t1 - t_cur` |
| **High** | `convert.jl:1011-1015, 1042-1046, 1115, 1212` | Erlang `:equilibrium` `1/k` wrong with competing exponential exits; `dn > 1` into `@branch` silently routes 100% to branch 1 | Compute truncated geometric equilibrium weights `(r/(r+μ))^(j-1)`; reject or split `dn > 1` into `@branch` |
| **High** | `diagnostics.jl:115-158` | `sellke_residuals` misclassifies non-infection `S` exits (`S --> V`, `S --> ∅`) as infections and breaks on SIRS, heterogeneity, and hybrid models | Filter events by infection reaction IDs (`sol.events`), track entry hazards for re-entrants, integrate hybrid/heterogeneous hazards properly |
| **High** | `Sellke.jl:40`, `dsl.jl:108-110, 194-199` | `export gamma` conflicts with SIR `gamma` recovery parameter; `@sellke_network` requires `using Distributions` in caller scope | Stop exporting `gamma`; emit `GlobalRef`s for `SpecialFunctions.gamma` and standard `Distributions` types |
| **High** | `classify.jl:547-565, 805`, `individual.jl:66-77`, `hybrid.jl:682-720, 1714` | Per-`remake` `Symbolics.build_function` JIT recompilation + per-step DOPRI5 closure allocations | Compile parameter-indexed `(out, u, p_vec, t)` RGFs once in Pass 1; replace closures with workspace functors |
| **High** | `distributions.jl:544-612`, `hybrid.jl:511-563` | 2,500 `ccdf` quadrature evals per initial occupant in `GrowthAge`/`:equilibrium`/`AgeDensity`; `Dict` scan per ODE stage in `@infectivity` | Cache normalized panel CDF once per `(spec, ic)`; store `_ActiveInfective` in dense swap-remove `Vector` |
| **Medium** | `classify.jl:427-434, 654-661, 927` | `classic` false positive on `S`-self-dependent rates (`T14`); `:coupled` allowed on `T19` shedding | Include `src` in `ext_drivers` when nonlinear in `src`; disallow `:coupled` on `shed_spec !== nothing` |
| **Medium** | `distributions.jl:170-185, 285-370, 732-741, 800-806, 1218-1293` | `InitialHistory` ignores typos/extra ages; `AgeDensity` ignores `max_age` on distributions & uses `scale_hint=1`; `surrogate_rates_competing` quadrature issues; `with_sellke` drops default `PassageSpec` & forbids incremental exits | Validate `InitialHistory` keys/lengths; truncate `UnivariateDistribution` to `max_age` & adapt `scale_hint`; handle `t=0` singularities & `Inf` mean; bind `source`/`dest` in `with_sellke` |
| **Medium** | `dsl.jl:86-118, 146-357` | `@sellke_network` tag collision across `sellke_extend`, missing multi-line `@species`/`@parameters` & `= u0` metadata syntax, keyword dist args, silent `1.0` surrogate fallback | Generate collision-free tags; support Catalyst block/default syntax; warn on fallback mean `1.0` |
| **Medium** | `final_size.jl:645`, `order_stat.jl:234`, `problem.jl:189`, `adapter.jl:405` | `rao_blackwell_posterior` tail clamp out of bounds; `OrderStat` `eid` collides for `>= 101` classes; `SII` `symbolic_container` points to unflattened system; `resolve_u0` rejects `99.0` | Clamp inside `[cdf_lo, cdf_hi]`; widen bit packing for `(class_idx, group_local)`; point `SII` to `adapted.system`; accept `isinteger` floats & defaults |
| **Medium** | `noise.jl:142-230`, `individual.jl:364-386`, `network.jl:630, 919`, `convert.jl:1566`, `ext/SellkeJumpProcessesExt.jl:78` | `try/catch` on discrete/Erlang `_inv_dwell`; `Dict` & heap reallocation on rebase; `O(N^2)` `MultiLayer` global matrix; `Multinomial` overhead; `O(n_rx^2)` `VariableRateJump` closures | Fast-path discrete/Erlang in `_inv_dwell`; flat `BitVector` + in-place rebase; separate global rate in `MultiLayer`; sequential `Binomial`s; per-rx propensity functions |
| **Low** | `noise.jl:179, 288`, `tree.jl:48-66`, `experimental.jl:63`, `rtc.jl:305`, `contact.jl:77, 166`, `problem.jl:54`, `convert.jl:1343, 1634`, `classify.jl:192, 533`, `adapter.jl:201` | Negative quantile clamping, unchecked `pack_entity_id` overflow, dead `_fenwick_grow!` loop, duplicate `initial_infected`, `:MaxIters` at `t == t_end`, unvalidated vector `u0`, dead `inf_set` | Add targeted bounds/uniqueness checks, remove dead loops/vars, validate vector `u0` length/non-negativity, align `dt` scaling & `jump_affect!` handling |
| **Enhancement** | `order_stat.jl`, `distributions.jl`, `ext/SellkeOrdinaryDiffEqExt.jl`, `convert.jl` | Aggregate pure-Markov autonomous clocks in `SellkeOrderStat`; `reinit!` ODE integrator reuse in `SellkeOrdinaryDiffEqExt`; symbolic-parameter Erlang lowering so `remake` updates rates | Implement compartment-level Markov clock for `:counts` `OrderStat`; reuse `ODEIntegrator`; preserve symbolic parameters in `_lower_to_markov_system` |
