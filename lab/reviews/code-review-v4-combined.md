# Combined Adversarial Code Review v4 — `Sellke.jl` (`HEAD 94d1fc6`)

Triangulated from:
1. **Gemini 4 Carbon** ([code-review-v4-gemini4-carbon.md](code-review-v4-gemini4-carbon.md)) — full static audit across `src/`, `ext/`, `Project.toml`
2. **Codex CLI (`GPT-6.2 Astra`)** ([code-review-v4-codex-gpt62astra.md](code-review-v4-codex-gpt62astra.md)) — independent deep witness-driven static audit
3. **Live Profiling & Allocation Micro-Probes** (`profile_v4.jl`, `profile_allocs_v4.jl`) — Julia 1.12 runtime benchmarks across 22 workloads

*(Note: Claude Opus 5.5 CLI timed out in headless `-p` mode on Round 4 and will run with bounded `--max-turns` in the Round 5 convergence sweep.)*

---

## Independent Multi-Reviewer Convergence (Confirmed by >= 2 Sources)

| ID | Severity | Sources | Finding |
|---|---|---|---|
| **C3** | **Critical** | Codex + Gemini | `_carry_event_heap` rescales already-quantized discrete step counts in `SellkeDiscrete`, creating exact 0-probability step gaps |
| **C4** | **Critical** | Codex + Gemini | `_gamma_logq_ad` hard 400-iteration cap silently returns unconverged `logccdf` and ForwardDiff gradients for shape `a >= 300–400` |
| **H1** | **High** | Codex + Gemini | Philox4x64 RNG counter collisions on reactivation (`hop_step = 1`), autonomous `transfer_pop`, and `salt + iv_seq` carry draws |
| **H3** | **High** | Codex + Gemini | `SellkeDiscrete(hazard_mode = :probability)` inconsistencies: `Households` vs `MultiLayer`/`NetworkContact` on fractional `κ_c * w * ι`, non-`:fresh` IC continuous-rate fallback, overlapping `MultiLayer` weight sum |
| **P1** | **High Perf** | Profiler + Gemini | `@infectivity` kernels allocate 96 B/infective/stage (`13.7 ms / 8.87 MiB` for `N=300`) due to untyped `kfn::Any` + `Dict` lookups (and full `Dict` copy per evaluation after `stratify`) |
| **P3** | **Medium Perf** | Codex + Gemini | `O(N^2)` global donor attribution scan in `SellkeDiscrete` (`MultiLayer`) and `O(N · I)` scan in `SellkeNetwork` |
| **M10 / L3** | **Medium** | Codex + Gemini | `to_newick(..., t_end)` / `to_phylotree` emits post-horizon transmissions with clamped-zero branch lengths |

---

## Complete Verified Action List for v4 Hardening

### Critical (4)
- **C1 (`individual.jl`, `classify.jl`, `convert.jl`, `network.jl`, `discrete.jl`, `final_size.jl`):** Fix AB-BA deadlock (`c.lock -> _SYMBOLICS_LOCK` vs `_SYMBOLICS_LOCK -> c.lock`) and unguarded `Symbolics.*` calls under `c.lock` across all 6 cache getters using uniform double-checked locking (`c.lock` fast read -> release -> `_SYMBOLICS_LOCK` -> re-check under `c.lock` -> compute outside `c.lock` -> store under `c.lock`).
- **C2 (`individual.jl`, `hybrid.jl`, `discrete.jl`, `order_stat.jl`):** Store `active_auto::Vector{Int}` on `_DrivenPlan` (including zero-pruned Pass-1 driven species promoted to `level1.autonomous`), populate `plan.is_auto` from `plan.active_auto`, and iterate `plan.active_auto` everywhere instead of `sc.autonomous`.
- **C3 (`hybrid.jl`, `discrete.jl`):** In `_carry_event_heap` for `dt !== nothing`, conditionally de-quantize the latent continuous residual inside `((m - 1)dt, m*dt]` (exact truncated Exponential for `:markov` and conditional continuous draw for continuous distributions) before rescaling and re-quantizing to the discrete grid.
- **C4 (`diagnostics.jl`):** Remove the hard 400-iteration cap in `_gamma_logq_ad` by scaling iteration budgets dynamically (`max(400, ceil(Int, a_primal) + 800)` for Lentz CF, `max(400, ceil(Int, 12 * sqrt(max(1.0, a_primal))) + 600)` for series), using Temme/large-shape handling or raising an explicit error on non-convergence instead of silently returning garbage.

### High (12)
- **H1 (`hybrid.jl`, `discrete.jl`):** Track `hop_step::Int` in 5-tuple `absorbing_occ` (`(eid, ι, enter_t, init_age, hop_step)`), increment `hop_step + 1` on reactivation and autonomous `transfer_pop`, and pass `(salt, iv_seq)` (not `(salt + iv_seq, 1)`) in `_draw_cat_carry` / `_carry_dist_eval` / `_carry_event_heap`.
- **H2 (`distributions.jl`):** Do not short-circuit `spec.policy === :markov` in `_sample_initial_autonomous_hop_with_age` when `ic !== :fresh`; compute/sample the actual initial age (`InitialHistory`, `Exponential(1/(r + total_rate))` for `:equilibrium`/`GrowthAge`, `AgeDensity`) so `@infectivity` kernels receive exact initial ages.
- **H3 (`discrete.jl`, `network.jl`):** Fix all 3 `hazard_mode = :probability` bugs:
  1. Handle non-`:fresh` IC with Reed–Frost log-escape rates `-log1p(-p_j)` (and `dt` for `p_j == 1.0`).
  2. Unify `edge_step_hazard` with `Households`/`WellMixed`: validate `p_base = κ_c * w ∈ [0, 1]` and return `ι * (p_base == 1.0 ? Inf : -log1p(-p_base))` (handling `ι == 0` -> `0.0`).
  3. Combine overlapping `MultiLayer` layers in probability mode via independent log-escape accumulation `-log1p(-p_layer)` (and validate each `p_layer ∈ [0, 1]`).
- **H4 (`rtc.jl`):** Reject `[susceptibility]` / `[infectivity]` heterogeneity in `simulate_rtc`.
- **H5 (`final_size.jl`):** Replace the 3-point numeric probe in `beta_interval` with symbolic verification that every active infection hazard factors linearly in `b_sym` (`_linear_factor_in`) and that routing, autonomous dwells, and shedding/clearance expressions are symbolically independent of `b_sym` (while keeping numeric consistency checks).
- **H6 (`convert.jl`):** Fix `ODEProblem` crash on `@flow` + `expand_erlang` + `:equilibrium` (compile propensities directly without integer-only `SellkeProblem`), and handle `approximate = :erlang` on `@branch` with `u0 > 0` cleanly (reject or allocate initial occupants proportionally across branch entry stages in both `_lower_to_markov_system` and `DiscreteProblem`).
- **H7 (`individual.jl`):** Track `absorbing_occ` when `save_events == true` for compartments with structurally outgoing reactions and append them to `EventLedger.censored_sojourns` (matching `SellkeHybrid`).
- **H8 (`diagnostics.jl`):** Build `grouped_map` in `loglikelihood_sellke_path` from ALL structurally non-autonomous reactions sharing identical net stoichiometry (not `sol.report`'s pruned `plan`), and fix `loglikelihood_jump_path` (`!net_jump`) `length(ts) >= 2` early return and `t_end` under `saveat`.
- **H9 (`ext/SellkeReproductiveNumbersExt.jl`):** Reject `@flow`, `interventions`, time-dependent reactions/passages, mismatched `with_sellke` rates, and non-exponential multi-exit `CompetingRisks`.
- **H10 (`dsl.jl`, `classify.jl`, `final_size.jl`):** Guard zero-weight `@branch` surrogate denominator (`ifelse(denom > 0, w_k / denom, 0.0)`), check finite mean of compiled `PassageSpec` distributions in L1.7, and reject `[infectivity]` on shed species `W` and multi-stage shedding chains `W1 -> W2`.
- **H11 (`classify.jl`, `hybrid.jl`, `discrete.jl`, `individual.jl`):** Propagate `allow_shed_species` into `_get_cached_iv_epoch_report`, update `pools[c].sus_dist` / `group_thresh_dists` on intervention epochs, and classify pure `@flow` driven reactions as `:infection` in `_rx_is_infection_kind`.
- **H12 (`distributions.jl`):** Fix `carry_conditional_residual` for `DiscreteUnivariateDistribution` at its upper support atom (`logccdf == -Inf`).

### Medium & Performance (14)
- **P1 (`dsl.jl`, `distributions.jl`, `stratify.jl`, `hybrid.jl`):** Compile `@infectivity` kernels via a `bind_fn(p_sym) -> (τ::Float64 -> Float64)` closure unpacking scalar `Float64` params once at epoch compile time + parametric `_BoundKernel{F}` fallback + compile-time param remap in `stratify.jl` → **0 bytes allocated per ODE stage**.
- **P2 (`hybrid.jl`, `discrete.jl`, `individual.jl`):** Only track `absorbing_occ` for compartments with structurally outgoing reactions or in `transfer_srcs` (`track_absorbing::BitVector`).
- **P3 (`discrete.jl`, `network.jl`):** `O(log I)` `_FenwickPool` for global donor attribution in `SellkeNetwork` and `SellkeDiscrete` (`MultiLayer`) + `O(1)` vector of certain global donors.
- **P4 (`hybrid.jl`):** Evict single oldest entry (FIFO) instead of `empty!` on `iv_epoch_reports` cache cap.
- **M1 (`ext/SellkeOrdinaryDiffEqExt.jl`, `hybrid.jl`):** Support AD/stiff solvers like `Rodas5P()` cleanly by handling non-`Float64` `y` in `_CalTimeRHS` / `_CHVRHS` / `_ThinningXCRHS`.
- **M2 (`hybrid.jl`):** Fix `_step_thinning!` 1-ULP rounding fallback (track last positive-weight channel instead of `:limit`).
- **M3 (`distributions.jl`):** Return `nothing` (not `0`) for sink exits in `_sample_initial_autonomous_hop_with_age` / `sample_initial_autonomous_hop`.
- **M4 (`distributions.jl`):** Delegate `sample_conditional_residual` fallback to `_bracket_logccdf_root` for `target_lc < -1.0`.
- **M5 (`individual.jl`, `convert.jl`):** Verify remaining `Mul` factors are donor-free in `_extract_donor_factor` and only scale infection exits by `sus_means[src]` in `_het_mean_scale_for_rx`.
- **M6 (`stratify.jl`):** Handle/reject `only_use_rate = true` bimolecular reactions depending on another species when `K > 1`.
- **M7 (`ext/SellkeJumpProcessesExt.jl`, `ext/SellkePDMPExt.jl`, `convert.jl`):** Clamp `max(0.0, Float64(hm(...)))` in extensions and reject `jump_affect!` in `ODEProblem` even when `!low.expanded`.
- **M8 (`final_size.jl`):** Guard 1-ULP `clamp` inversion in `_prior_interval_mass_and_sample` and check `z_of_c(Inf)` reachability in multitype `beta_interval`.
- **M9 (`contact.jl`, `network.jl`, `discrete.jl`):** Sort `MultiLayer` `out_nb[j]` by neighbor index and synchronize/eagerly cache local `NetworkContact` (fixing unlocked data race and hash-order dependence).
- **M10 (`discrete.jl`, `tree.jl`):** Do not flush future `saveat` points past `t_cur` on `MaxIters` truncation in `SellkeDiscrete`; prune/validate `t_end` in `to_newick` / `to_phylotree`.

### Low (4)
- **L1 (`plotting.jl`):** Support symbolic variables, `@observables`, and `@flow` via `sol[s]`.
- **L2 (`experimental.jl`, `dsl.jl`, `order_stat.jl`):** Add `isfinite` guards in `LowRankMixing` & `DSASpec`; reject unknown/duplicate `@infectivity` species in `@sellke_network`; implement `rebase_interval` rebasing of `u_eff` in `SellkeOrderStat`.
- **L3 (`diagnostics.jl`):** Fix `_logccdf_ad(Dirac(0.0), 0.0) == -Inf`.
- **L4 (`ext/SellkeGraphsExt.jl`):** Validate graph edge weights are finite and `>= 0` (and scaled product finite) before skipping `0.0`.
