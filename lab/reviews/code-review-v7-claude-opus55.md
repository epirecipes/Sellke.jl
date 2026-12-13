# Sellke.jl Round 7 Code Review (HEAD d352243)

I read `src/` and `ext/` read-only, using 23 tool calls. The most closely read files were `noise.jl`, `contact.jl`, `tree.jl`, `experimental.jl`, `solvers/rtc.jl`, `solvers/order_stat.jl`, `ext/SellkePDMPExt.jl`, the `beta_interval` and `rao_blackwell_posterior` code in `final_size.jl`, and the structured-contact, StatePulse and observation code paths. Every finding below was checked against the source lines it cites.

## Critical

None.

## High

**H1. SellkeOrderStat rebase wipes out the infectivity of people in absorbing infectious compartments**
- **Where:** `src/solvers/order_stat.jl:364-376`
- **What happens:** When `has_het_inf` is true, every `rebase_interval` events (default 10 000) the loop sets `u_eff[u_idx] = 0.0` for every compartment in `plan.active_auto` that has an infectivity distribution. It then adds back infectivity only from entries in `event_heap.valtree`.
  - People whose compartment has `spec === nothing` or `spec.policy === :absorbing` are never put in the heap. This is guarded at lines 286, 319, 353 and 501.
  - Their infectivity `ι` was still added to `u_eff`, at lines 283, 316, 350 and 499.
  - So after a rebase, the effective infectious load for that compartment drops to zero, apart from people infected after the rebase. The force of infection collapses without any error.
- **Example:** An SI model `S + I --> 2I` with `[infectivity = Gamma(...)]` on `I`, where `I` has no exit, and N > 10 000. After event 10 000, `u_eff[I] = 0`, the per-capita hazard in `_eval_driven_hazards_het!` drops to roughly zero, and the counts trajectory is badly biased.
- **Comparison:** `SellkeIndividual` handles this correctly at `src/solvers/individual.jl:1512-1525`. It skips absorbing compartments both when zeroing and when re-adding.
- **Minimal fix:** Use the same guard as Individual:
  ```julia
  for u_idx in auto_list
      spec = auto_exits_vec[u_idx]
      if inf_dists[u_idx] !== nothing && spec !== nothing && spec.policy !== :absorbing
          u_eff[u_idx] = 0.0
      end
  end
  for ev_h in event_heap.valtree
      spec = auto_exits_vec[ev_h.src_u]
      if inf_dists[ev_h.src_u] !== nothing && spec !== nothing && spec.policy !== :absorbing
          u_eff[ev_h.src_u] += ev_h.infectivity
      end
  end
  ```

## Medium

**M1. `MultiLayer` with `SellkeDiscrete(hazard_mode = :probability)` throws when a layer's per-pair probability is exactly 1**
- **Where:** `src/solvers/network.jl:1316`; `src/contact.jl:48`; `src/solvers/discrete.jl:1884` and `3015`
- **What happens:**
  - `_multilayer_to_prob_network` explicitly accepts `p_pair ∈ [0, 1]` (line 1314) and turns `p_pair == 1.0` into `h_pair = Inf` (line 1316).
  - It then calls `NetworkContact(N, out_nb)`. That constructor rejects any edge weight that is not finite (`isfinite(w) && w >= 0.0`, contact.jl:48) with `ArgumentError("Invalid edge … non-finite weights are disallowed")`.
  - The consumer, `edge_step_hazard`, is written to accept infinite pre-converted hazards (`return isinf(w) ? Inf : …`, discrete.jl:1884), so the `Inf` case was meant to work but can never reach it.
- **Example:** `MultiLayer(4, [(groups = [[1,2],[3,4]], β = 1.0, freq_dep = false)])` run with `SellkeDiscrete(contact = ml, hazard_mode = :probability)` gives an `ArgumentError`. The same happens with `β = 2.0, freq_dep = true` on groups of size 2.
- **Minimal fix (either one):**
  - Build the `NetworkContact` directly in `_multilayer_to_prob_network`, using an internal constructor or a `allow_inf::Bool = false` keyword that lets `w == Inf` through.
  - Or store a large finite sentinel and map it back to `Inf` in `edge_step_hazard`.

## Low

**L1. The `SpatialKernel` cell-list path overflows `Int` for very small cutoffs**
- **Where:** `src/contact.jl:259-261`
- **What happens:** The code computes `floor(Int, C[k, i] * inv_c)` with `inv_c = 1/cut`. A valid finite positive cutoff that is small compared with the coordinates makes this exceed `typemax(Int)` and throws `InexactError`.
- **Example:** N > 64, d ≤ 3, coordinates around 1e3 and `cutoff = 1e-20` give 1e23, which is larger than 9.2e18, so it crashes. The same input with N ≤ 64 runs fine through the O(N²) path.
- **Minimal fix:** Compute `maximum(abs, C) * inv_c` first. If it is not below about `2.0^62`, fall back to the brute-force branch.

**L2. Multitype `beta_interval` silently caps `hi` at `max_beta`**
- **Where:** `src/solvers/final_size.jl:786-791` (and `762-763` for `lo`)
- **What happens:**
  - Line 788 checks `z_of_c(Inf) > z_obs`, which proves the true upper bound is finite but larger than `max_beta`. Lines 790-791 then return `hi = max_beta` anyway.
  - Likewise, when `z_of_c(max_beta) < z_obs`, lines 762-763 return an empty interval even though a non-empty one exists above `max_beta`.
  - `rao_blackwell_posterior` therefore under-counts prior mass for priors with weight beyond `max_beta`.
  - This differs from the single-type path, which ignores `max_beta` and returns the exact values.
- **Minimal fix (either one):**
  - Keep doubling until `z_of_c(hi) > z_obs`. This is guaranteed to stop, because `z_of_c(Inf) > z_obs` has already been confirmed.
  - Or emit a `@warn` and record a `truncated` flag on `BetaInterval`.

## Performance

**P1. Multitype `beta_interval` recomputes the same per-case draws on every bisection step**
- **Where:** `src/solvers/final_size.jl:707-750`
- **What happens:** Each call to `z_of_c(c)` replays the whole cascade. For each infection `(a, k)` it calls `_choose_entry_compartment` and `_accumulate_autonomous_case!`, which means Philox draws, dwell quantile inversions and hop walks. None of these depend on `c`:
  - `B_scale = 1.0`.
  - `eid` depends only on `(a, k)`.
  - `c` is applied only afterwards, at line 734.
  - The non-heterogeneous threshold increments (`draw_exp(LANE_Q_ORD, …)`, lines 714 and 741) also do not depend on `c`.
- **Cost:** Up to about 20 doubling steps plus 120 bisection steps for each of `lo` and `hi`, i.e. roughly 280 full cascade replays per tape, times M tapes in `rao_blackwell_posterior`.
- **Minimal fix:** Cache each case's `ΔΛ` vector (an `nD`-vector) and the cumulative `Q` thresholds per class, filling them lazily the first time `(a, k)` is reached. Later `z_of_c` calls then only do `Λ_buf[b] += c * cached[a][k][b]` and threshold comparisons. This removes all repeated quantile and Philox work and should give roughly a 50–200× speedup on non-exponential multitype models.
