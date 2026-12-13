# Round 7 Code Review — Sellke.jl (HEAD `d352243`) — Gemini 4 Carbon

## Critical

### 1. Unconditional crash in `next_generation_matrix` / `basic_reproduction_number`: `SellkeProblem` has no field `contact`
- **Location**: `ext/SellkeReproductiveNumbersExt.jl:22-24` (vs `src/problem.jl:27-44`)
- **Failure mechanism**: `_validate_ngm_support` unconditionally evaluates `if !(prob.contact isa Sellke.WellMixed)`, but `SellkeProblem` defines no `contact` field (nor a `getproperty` override) — structured contact topologies live on solver algorithms (`SellkeNetwork(contact)` / `SellkeDiscrete(; contact = ...)`), not on `SellkeProblem`. Every call to `next_generation_matrix(prob)` or `basic_reproduction_number(prob)` throws `ErrorException("type SellkeProblem has no field contact")`.
- **Minimal fix**: Remove lines 22–24 from `_validate_ngm_support` (only guard contact structure if a `contact` field or keyword argument is actually introduced).

### 2. Uninitialized memory (`undef`) read in `h_buf` for Level-1 heterogeneous-susceptibility multi-outcome models in `SellkeDiscrete`
- **Location**: `src/solvers/discrete.jl:1064-1068` (interacting with `src/solvers/discrete.jl:366-382`, `865-873`, `1418`, `1556-1560`)
- **Failure mechanism**: For any Level-1 `:final_size` model with `[susceptibility = ...]` on a driven compartment (`pool.mode === :per_agent`) and `>= 2` distinct destination outcomes (e.g., `S + I --> E + I` and `S + I --> A + I`, so `n_out > 1` and `allunique(g.outcome_dests)`), under default `SellkeDiscrete` settings (`hazard_mode = :exp_survival`, `exit_grouping = :role`, `save_tree = false`), `use_l1_B` evaluates to `true` (`discrete.jl:1556-1560`). In that mode:
  1. `h_buf` is allocated uninitialized (`Vector{Float64}(undef, length(driven_rx_list))` at `discrete.jl:1418`).
  2. `_eval_discrete_step_hazards!` takes the `L1 !== Nothing` fast path (`discrete.jl:366-382`) and never writes `h_buf`.
  3. Lines `865-873` only populate `h_buf` when `tree !== nothing`.
  4. Unlike the `:lazy_ord` branch (`discrete.jl:940-949`, which branches on `if use_l1_B` and uses `_choose_entry_compartment`), the `:per_agent` branch (`discrete.jl:1064-1068`) unconditionally calls `_select_outcome_weights!(outcome_w, grp, rpos, h_buf)` and `draw_categorical(...)`, reading uninitialized RAM from `h_buf` — causing non-deterministic outcome routing, silent statistical corruption or crashes, and broken Level-1 coupling.
- **Minimal fix**: Mirror `discrete.jl:940-949` at `discrete.jl:1064-1068`.

---

## High

### 3. Rebase permanently zeroes `u_eff` for absorbing infectious compartments carrying `[infectivity = ...]` in `SellkeOrderStat`
- **Location**: `src/solvers/order_stat.jl:364-376` (compare `src/solvers/individual.jl:1512-1525`)
- **Failure mechanism**: Occupants of an absorbing autonomous compartment (`spec.policy === :absorbing`) add their drawn `ι` to `u_eff[u_idx]` (`order_stat.jl:283, 316, 350, 499`) but are never pushed onto `event_heap`. Whenever `n_events % rebase_every == 0`, lines 365–374 zero `u_eff[u_idx] = 0.0` for every `u_idx in auto_list` with `inf_dists[u_idx] !== nothing` and recompute `u_eff` solely by summing `event_heap.valtree`.
- **Minimal fix**: Guard both loops at `order_stat.jl:365-374` with `spec = auto_exits_vec[u_idx]; spec !== nothing && spec.policy !== :absorbing`.

### 4. `MultiLayer` certainty transmission (`p_pair == 1.0`) crashes `SellkeDiscrete(hazard_mode = :probability)`
- **Location**: `src/solvers/network.jl:1316-1324` interacting with `src/contact.jl:48`
- **Failure mechanism**: `_multilayer_to_prob_network` explicitly maps `p_pair == 1.0` to `h_pair = Inf` (`network.jl:1316`) for downstream certainty handling (`discrete.jl:1884-1886`), then passes `out_nb` containing `Inf` edge weights to `NetworkContact(N, out_nb)` (`network.jl:1324`), which asserts `isfinite(w) && w >= 0.0`.
- **Minimal fix**: Add an internal constructor/helper on `NetworkContact` used exclusively by `_multilayer_to_prob_network` that allows `w == Inf`.

### 5. Incomplete tag-bound metadata isolation in `loglikelihood_sellke_path` mis-scores competing exits
- **Location**: `src/diagnostics.jl:711-729`, `770-773`, `790-796`, `1108-1114`
- **Failure mechanism**: `_build_auto_spec_indices` unconditionally inserts every `PassageSpec` into `passage_by_pair[(v.source, v.dest)]`, and `_eval_auto_spec_generic` unconditionally falls back to `bspec.dests` for untagged reactions, mis-scoring competing untagged exponential exits that share `(source, dest)` with a tagged `@sellke_network` `PassageSpec` or `@branch`.
- **Minimal fix**: Precollect `all_rx_tags` over `adapted.reactions` in `_build_auto_spec_indices` and gate pair/dest fallback strictly on untagged specs (`!(rx_tag in all_rx_tags)`).

### 6. `approximate = :erlang` on a `:general_rtc` reaction consuming a non-exponential compartment emits removed species and crashes `Catalyst.ReactionSystem`
- **Location**: `src/convert.jl:921-943`, `1425-1444` (with `595-626`)
- **Failure mechanism**: `_validate_conversion_common` skips the `can_er` check when `approximate === :erlang`, allowing `general_consumes_expanded` and `multi_prod_into_branch` through to `_lower_to_markov_system_impl`, which inserts removed unexpanded species `ad.species[si]` into `Catalyst.Reaction`.
- **Minimal fix**: Explicitly reject `approximate === :erlang` whenever `general_consumes_expanded` or `multi_prod_into_branch` is true (directing callers to `approximate = :markov_surrogate`), and assert `length(stage_syms[si]) == 1` before pushing `ad.species[si]`.

### 7. Data races on shared mutable closure scratch buffers in converted SciML `ODEProblem`, `JumpProblem`, and `PDMPProblem` under `EnsembleThreads()`
- **Location**:
  - `src/convert.jl:1639-1668` (`ODEProblem(prob)` with `ContinuousFlow`: `rates_f64`, `xd_o_f64`)
  - `ext/SellkeJumpProcessesExt.jl:92, 101, 120, 127` (`JumpProblem(prob; expand_erlang = true)` with `ContinuousFlow`: `xd_o_ode`, `xd_o_r`)
  - `ext/SellkePDMPExt.jl:92-93, 99, 111` (`PDMPProblem(prob; expand_erlang = true)`: `xd_o_F`, `xd_o_R`)
- **Failure mechanism**: Shared mutable scratch vectors captured in problem closures are concurrently overwritten under `EnsembleThreads()`.
- **Minimal fix**: Replace single shared mutable closure scratch arrays with thread-safe per-call or task-local buffers.

---

## Medium

### 8. `_CalTimeRHS` and `_CHVRHS` generic/Dual overloads omit `u[src_sp] == 0` guard and pass raw `f.u` to `hazard_multiplier`
- **Location**: `src/solvers/hybrid.jl:1431-1444`, `1630-1643`
- **Minimal fix**: Skip groups with `f.u[f.groups[g].src_sp] == 0` and pass `(f.has_het_inf || K !== Nothing) ? ue_T : f.u` to `hm`.

### 9. `compile_autonomous_exits` miscompiles `@flow`-driven and `[threshold = ...]`-driven compartments when `report.level1 === nothing`
- **Location**: `src/distributions.jl:1554-1563`
- **Minimal fix**: Align with `classify.jl:769-796` by also checking `flow_tags`, `thresh_tags`, and kept-zero driven reactions before adding `u_i` to `auto_comp_list`.

### 10. `DiscreteProblem(prob; hazard_mode = :probability)` with `expand_erlang = true` or `approximate ∈ (:erlang, :markov_surrogate)` misinterprets continuous-time stage rates as per-step probabilities
- **Location**: `src/convert.jl:1784-1791`, `1956-1987`, `2046-2073`
- **Minimal fix**: Reject `hm === :probability` in `DiscreteProblem` when `tr.has_nonexp` (or convert lowered stage rates via `1 - exp(-r * dt)`).

### 11. `rao_blackwell_posterior(...; threads = true)` invokes unsynchronized `Catalyst.symmap_to_varmap` across worker threads
- **Location**: `src/solvers/final_size.jl:880-921`, `556`
- **Minimal fix**: Resolve `u0::Vector{Int}` once under `_SYMBOLICS_LOCK` before the threaded loop.

### 12. Philox4x64 `LANE_DONOR` stream collision between `transfer_pop` (`_pop_random_active!`) and `TransmissionTree` donor sampling in `SellkeDiscrete`
- **Location**: `src/solvers/discrete.jl:642` vs `963, 1081` (via `src/solvers/individual.jl:701`)
- **Minimal fix**: Use disjoint `sub_id` values (`10`/`11`) for `_pop_random_active!`.

---

## Low

### 13. `SellkeHybrid` records `entity_id = 0` for all `:driven` events in `sol.events`
- **Location**: `src/solvers/hybrid.jl:2476-2505`, `2743`

### 14. `_extract_unit_beta_scale` fails when `param` declares an upper bound `< 3.0`
- **Location**: `src/solvers/final_size.jl:432-437`

### 15. `dsa_survival_curve` can infinite-loop when `t + dt_max == t` in floating point
- **Location**: `src/experimental.jl:167-171`

### 16. `SpatialKernel` cell-list hashing can throw `InexactError` for extreme coordinates or tiny cutoffs
- **Location**: `src/contact.jl:253-262`

---

## Performance

### 1. `rao_blackwell_posterior` re-runs `resolve_u0` (`Catalyst.symmap_to_varmap`) `M` times in the Monte Carlo loop
- **Location**: `src/solvers/final_size.jl:883-921`

### 2. `_simulate_discrete_network_graph` executes an `O(N)` full-population scan on every step whenever a global layer is active (`has_glob`)
- **Location**: `src/solvers/discrete.jl:2034-2048`

### 3. `QuadratureInversion` in `SellkeHybrid` allocates a capturing closure per segment and evaluates all `nG` groups and `nE` entries inside every single-group integrand call
- **Location**: `src/solvers/hybrid.jl:2334-2378`
