# Round 27 Correctness Audit Report — Slice B + Shared Diff `65c597d` (Gemini 4 Carbon)

**Target:** `Sellke.jl` at `HEAD = 65c597d` (`/Users/sdwfrost/Projects/sellke`)  
**Scope:** End-to-end audit of all 15 Slice B files + full Round 26 shared diff (`git show 65c597d -- src ext`, all 26 modified files).

---

## 1. Coverage Table

| File / Target | Status | Finding IDs |
|---|---|---|
| `src/adapter.jl` | `CLEAN — 0 bugs found` | — |
| `src/classify.jl` | Findings | `B-M2` |
| `src/contact.jl` | `CLEAN — 0 bugs found` | — |
| `src/dsl.jl` | `CLEAN — 0 bugs found` | — |
| `src/interventions.jl` | `CLEAN — 0 bugs found` | — |
| `src/metadata.jl` | `CLEAN — 0 bugs found` | — |
| `src/problem.jl` | `CLEAN — 0 bugs found` | — |
| `src/stratify.jl` | `CLEAN — 0 bugs found` | — |
| `src/solvers/discrete.jl` | `CLEAN — 0 bugs found` | — |
| `src/solvers/final_size.jl` | `CLEAN — 0 bugs found` | — |
| `src/solvers/hybrid.jl` | Findings | `B-H2`, `B-H3`, `B-M1` |
| `src/solvers/individual.jl` | Findings | `B-H1`, `B-H2` |
| `src/solvers/network.jl` | `CLEAN — 0 bugs found` | — |
| `src/solvers/order_stat.jl` | Findings | `B-H2` |
| `src/solvers/rtc.jl` | `CLEAN — 0 bugs found` | — |
| **Shared Diff `65c597d` (outside Slice B)** | Findings | `B-H4` (`src/laplace.jl`), `B-H5` (`src/oracles.jl`), `B-M3` (`src/laplace.jl`), `B-L1` (`src/gradients.jl`) |

---

## 2. Summary Counts by Severity

| Severity | Slice B | Shared Diff (outside Slice B) | Total |
|---|---:|---:|---:|
| **Critical** | 0 | 0 | **0** |
| **High** | 3 (`B-H1`, `B-H2`, `B-H3`) | 2 (`B-H4`, `B-H5`) | **5** |
| **Medium** | 2 (`B-M1`, `B-M2`) | 1 (`B-M3`) | **3** |
| **Low** | 0 | 1 (`B-L1`) | **1** |
| **Doc** | 0 | 0 | **0** |
| **Total** | **5** | **4** | **9** |

---

## 3. Detailed Findings

### Part 1 — Slice B

#### `B-H1` [High] `src/solvers/individual.jl` (lines 2009–2028, 2045–2086) — Ignored `h_exp_buf` / `Inf / Inf = NaN` in `!use_l1_B` multi-outcome and `track_tree` donor-reaction selection
*Missed symmetric siblings of Round 26 `h_exp_buf` mantissa-exponent fix.*

- **Mechanism:** In Round 26 (`65c597d`), `_eval_driven_hazards_het!` (`src/solvers/individual.jl:1452–1474`) stores **only the normalized mantissa `mv ∈ [0.5, 1.0)`** in `h_buf[k]` and the binary exponent `me` in `h_exp_buf[k]` whenever a reaction's `b * u_eff` overflows (`Inf`) or underflows (`0.0`) Float64, while finite reactions store their full Float64 value in `h_buf[k]` with `h_exp_buf[k] == 0`. Round 26 updated `individual.jl:1971–2002` (`use_l1_B && n_match > 1`), `order_stat.jl:305–330`, and `hybrid.jl:3699–3724` to recombine `frexp(hv)` with `h_exp_buf`, but missed two adjacent blocks in `_individual_inner_loop!`:
  1. **`!use_l1_B` multi-outcome selection (`lines 2009–2028`):** Line 1690 evaluates `h_buf` *with* `h_exp_buf`, yet lines 2010–2026 read raw `h_buf[rpos[local_ri]]` without `h_exp_buf`.
  2. **`save_transmission_tree = true` donor-reaction selection (`lines 2045–2086`):**
     - Under `!use_l1_B`, `h_buf` already holds unscaled mantissas from line 1690, and lines 2059–2084 ignore `h_exp_buf`.
     - Under `use_l1_B`, line 2049 calls `_eval_driven_hazards_het!` **without `h_exp_buf`**, so overflowing hazards write `Inf` into `h_buf`. Line 2062 sets `h_max_d = Inf`, line 2068 computes `hv / h_max_d = Inf / Inf = NaN`, `tot_w = NaN`, `u_r = NaN`, `u_r <= acc_w` is always `false`, and line 2073 falls through to `picked = grp.rx_idxs[rx_cands[end]]`.
- **Concrete failing input & proof trace:**
  - *State corruption (`!use_l1_B`):* SIRS model (`use_l1_B == false`) with `S + I1 --> I1 + E1` (`β1 = 1e50`, `I1` has `[infectivity = Dirac(1e300)]`), `S + I2 --> I2 + E2` (`β2 = 100.0`, `I2` has `[infectivity = Dirac(1.0)]`), `u0 = [S => 10, I1 => 1, I2 => 1, E1 => 0, E2 => 0]`. Line 1690 writes `h_buf[1] ≈ 0.525, h_exp_buf[1] = 1163` (true hazard `1e350`) and `h_buf[2] = 100.0, h_exp_buf[2] = 0`. Lines 2010–2027 compute `h_max_o = 100.0`, `outcome_w = [0.00525, 1.0]`, routing **99.48%** of infections into `E2` instead of `1e-348` (0%) and **0.52%** into `E1` instead of **100%**. On underflow (`1e-400` vs `1e-10`), `h_buf = [0.95, 1e-10]` routes **~100%** to the `1e-400` outcome instead of **0%**.
  - *Tree corruption (`use_l1_B` + `save_transmission_tree = true`):* Closed SIR with `S + I1 --> I1 + I` (`1e350`) and `S + I2 --> I2 + I` (`100.0`). Line 2049 produces `h_buf = [Inf, 100.0]`; `Inf / Inf = NaN` causes `picked = rx_cands[end]` to attribute **100%** of infections to `I2` instead of `I1`.
- **Minimal surgical fix:**
  - In `src/solvers/individual.jl:2009–2027`, replace raw `h_max_o` scaling with exponent-aware scaling (`max_he = maximum(ev + h_exp_buf[idx_k])`, `ldexp(mv, ev + h_exp_buf[idx_k] - max_he)`), identical to `individual.jl:1971–2002`.
  - At `individual.jl:2045–2054`, pass `h_exp_buf` to `_eval_driven_hazards_het!` (and `fill!(h_exp_buf, 0)` when `!has_het_inf`), skip redundant re-evaluation if line 1960 already evaluated `h_buf`, and update lines 2059–2085 to weight `rx_cands` using `frexp(hv)` + `h_exp_buf[idx_k]`.

---

#### `B-H2` [High] `src/solvers/individual.jl` (lines 84–111, 2100–2110), `src/solvers/order_stat.jl` (line 336), `src/solvers/hybrid.jl` (line 3737) — `_pick_fired_rx` ignores `h_exp_buf` across all three solvers
*Round 26 regression / missed symmetric sibling affecting `save_events` and PDMP `ContinuousFlow.jump_affect!`.*

- **Mechanism:** `_pick_fired_rx(noise, grp, rxs_oi, rpos, h_buf, eid, out_idx)` (`src/solvers/individual.jl:84–111`) accepts only `h_buf` and has no `h_exp` parameter. Yet in Round 26, all three callers (`individual.jl:1690 -> 2109`, `order_stat.jl:116 -> 336`, `hybrid.jl:3695,3730 -> 3737`) populate `h_buf` via `_eval_driven_hazards_het!(..., h_exp_buf)` with mantissa-only entries whenever `h_exp_buf[k] != 0`. (Additionally, `individual.jl:2104` under `use_l1_B` omits `h_exp_buf`, collapsing any two overflowing hazards `1e350` vs `1e310` to `Inf` with equal 50%/50% weight, or any two underflowing hazards to `0.0`.)
- **Concrete failing input & proof trace:**
  - Two reactions sharing the same net outcome: `S + I1 --> I1 + I` (`β1 = 1e50`, `I1 ~ Dirac(1e300)`, true hazard `1e350`) and `S + I2 --> I2 + I` (`β2 = 100.0`, `I2 ~ Dirac(1.0)`, true hazard `100.0`).
  - In `SellkeOrderStat` (`order_stat.jl:336`), `SellkeHybrid` (`hybrid.jl:3737`), and `SellkeIndividual` (`!use_l1_B`, `individual.jl:2109`), `h_buf` holds `[0.525, 100.0]` with `h_exp_buf = [1163, 0]`. `_pick_fired_rx` builds `rx_ws = [0.525, 100.0]` and picks reaction 2 (`100.0`) with **99.48% probability** instead of **0%**.
  - In `SellkeHybrid` with `ContinuousFlow(; jump_affect! = ...)`, `fired_rx` is passed directly to `cflow.jump_affect!(xc, u, fired_rx, t)` (`hybrid.jl:3754`), so this also corrupts the continuous ODE state `xc`, not just `sol.events.rx_idxs`.
- **Minimal surgical fix:**
  - Add `h_exp::Union{Nothing, Vector{Int}} = nothing` to `_pick_fired_rx` (`individual.jl:84–111`); when `h_exp !== nothing`, compute `max_e = maximum(ev + h_exp[idx])` over positive finite entries and weight each reaction by `ldexp(mv, ev + h_exp[idx] - max_e)`.
  - Pass `h_exp_buf` to `_pick_fired_rx` at `individual.jl:2109`, `order_stat.jl:336`, and `hybrid.jl:3737`, and pass `h_exp_buf` to `_eval_driven_hazards_het!` at `individual.jl:2104` (with `fill!(h_exp_buf, 0)` on the `!has_het_inf` branch).

---

#### `B-H3` [High] `src/solvers/hybrid.jl` (lines 2281–2287, 2430–2436) — Round 26 regression in `_step_calendar_time!`: snapping `Λ[g]` without syncing `(Λ_val[g], Λ_exp[g])` makes `Λ[g]` jump backwards
*Regression introduced in Round 26 `R26-M26`.*

- **Mechanism:** In `_step_calendar_time!` (`src/solvers/hybrid.jl:2263–2287`), when `any(!=(0), gh_exp)` is true and `dt_adv == 0.0` (which happens whenever `gh * 2^gh_exp > 2^1074` so `_lr_me_div_rate` underflows Float64 to `0.0`), the `if dt_adv > 0.0` block (lines 2263–2280) is skipped, leaving `(Λ_val[g_win], Λ_exp[g_win])` unchanged. Lines 2281–2287 then snap `Λ[g_win] = q_w` **without updating `Λ_val[g_win]` and `Λ_exp[g_win]`**. On any subsequent step with `dt_adv > 0.0` in this fast path, lines 2269–2270 add `iv` to the stale `Λ_val[g_win]` and **overwrite `Λ[g_win] = _lr_me_to_f64(Λ_val[g_win], Λ_exp[g_win])`**, causing `Λ[g_win]` to jump backwards! (Line 2434 in the ODE branch has the same unsynced snap `Λ[g_star] = q_s`.)
- **Concrete failing input & proof trace:**
  - `SellkeHybrid(CalendarTimeInversion())` on a 2-group model:
    - Group 1 (`S1`): `S1 + I1 --> R` (`β1 = 1e50`, `I1 ~ Dirac(1e300)`, so `h1 = 1e350`, `gh_exp[1] = 1163`) and `S1 + I2 --> I2 + R` (`β2 = 1.0`, `I2 ~ Dirac(1.0)`), `u0[S1] = 3` with thresholds `q_1 = 10.0, q_2 = 10.1, q_3 = 10.2`, `u0[I1] = 1, u0[I2] = 1`.
    - Group 2 (`S2`): `S2 + I3 --> I3 + R` (`β3 = 1e-200`, `I3 ~ Dirac(1e-200)`, `gh_exp[2] = -1329`), `u0[S2] = 1, u0[I3] = 1`.
  - **Step 1 (`t = 0`):** `dt_g = _lr_me_div_rate(10.0, hv, 1163) = 0.0`, so `dt_adv = 0.0`. `if dt_adv > 0.0` is skipped (`Λ_val[1] = 0.0, Λ_exp[1] = 0`). Line 2285 snaps `Λ[1] = 10.0`. Reaction `S1 + I1 --> R` fires (`u[I1]` drops to `0`).
  - **Step 2 (`t = 0`):** Now `hg[1] = 1.0, gh_exp[1] = 0`, while `gh_exp[2] = -1329 != 0` keeps execution in the `any(!=(0), gh_exp)` fast path. `rem_Q[1] = 10.1 - 10.0 = 0.1`, so `dt_adv = 0.1 > 0.0`. Line 2269 computes `Λ_val[1], Λ_exp[1] = _lr_me_add(0.0, 0, 0.1, 0)` (value `0.1`), and **line 2270 overwrites `Λ[1] = 0.1`**! If another event (e.g. autonomous recovery or entry) wins at `t = 0.05` before `S1_2`, `Λ[1]` drops from `10.0` to `0.05`, delaying `S1_2`'s crossing from `t = 0.1` to `t = 10.1` (100× error and wrong counts at `t_end = 1.0`).
- **Minimal surgical fix:** Immediately after `Λ[g_win] = q_w` (line 2285) and `Λ[g_star] = q_s` (line 2434), add:
  ```julia
  if Λ_val !== nothing && Λ_exp !== nothing
      Λ_val[g_win], Λ_exp[g_win] = _lr_me_norm(q_w, 0)
  end
  ```
  (with `g_star` / `q_s` at line 2434).

---

#### `B-M1` [Medium] `src/solvers/hybrid.jl` (lines 952, 1013, 2292, 2442, 3319, 3472, 3793, 3831, 3961, 5446, 5464) — `SellkeHybrid` omits `total_Λ` on every rebase, resetting `sol.final_pressure` to `0.0` after overflow/rebase
- **Mechanism:** Unlike `SellkeIndividual` (`individual.jl:2451, 1902, 2658`) and `SellkeDiscrete` (`discrete.jl:2134, 1938, 2552`), `_simulate_hybrid` never allocates `total_Λ`, passes `total_Λ = nothing` to every `_rebase_pool_group!` (lines 2292, 2442, 3319, 3472) and `_insert_reentrant!` (lines 952, 1013, 3793, 3831, 3961), hardcodes `rebase_count = 0` (line 5464), and returns `final_Λ[key] = Λ[g_id]` (line 5446).
- **Concrete failing input & proof trace:**
  - Closed SIR with `β = 1e200`, `I` having `[infectivity = Dirac(1e200)]`, `I --> R` with `Dirac(1.0)`, `S` having `[susceptibility = Dirac(1e-320)]` (`overflow_heap`), `u0 = [S => 1, I => 1, R => 0]`, `tspan = (0.0, 2.0)` under `SellkeHybrid(CalendarTimeInversion())`.
  - Crossing occurs at `dt_adv = e_ov / (1e400 * 1e-320) ≈ 1e-80`, producing `Λ[1] = Inf`. Line 2292 calls `_rebase_pool_group!(..., Λ, nothing, Λ_val, Λ_exp)`, resetting `Λ[1] = 0.0` while discarding `shift = Inf`.
  - Line 5446 returns `sol.final_pressure[:S] == 0.0` instead of `Inf` (disagreeing with `SellkeIndividual`, `SellkeDiscrete`, and `SellkeFinalSize`, all of which report `Inf`). Any finite re-entry rebase in SIRS likewise discards all pre-rebase cumulative pressure.
- **Minimal surgical fix:** Allocate `total_Λ = zeros(Float64, nG)` in `_simulate_hybrid`, pass `total_Λ` to all `_rebase_pool_group!` and `_insert_reentrant!` calls (tracking `rebase_count` in `_HybridLoopCounters`), and report `final_Λ[key] = total_Λ[g_id] + Λ[g_id]` at line 5446.

---

#### `B-M2` [Medium] `src/classify.jl` (line 789) — Negative `@branch` weights are silently pruned as zero-weight reactions, bypassing negative-weight validation
- **Mechanism:** In `classify_params` (`src/classify.jl:789`), `@branch` arm weights are classified via `is_pos = !isfinite(wv) || wv > 0.0`. Notice `!isfinite(wv)` was included specifically so invalid `NaN`/`Inf` weights are kept in `protected_dwell_rxs` and rejected downstream by `_eval_scalar` (`src/distributions.jl:175`). However, finite negative weights (`wv < 0.0`) evaluate `is_pos = false`, get pushed to `zero_branch_rxs` (lines 795, 807), and are pruned from `report.active_reactions` (line 834).
- **Concrete failing input & proof trace:**
  - Any `@sellke_network` with `@branch I begin w1, ~ Gamma(2, 1), I --> R1; w2, ~ Gamma(2, 1), I --> R2 end` and parameters `[:w1 => -1.0, :w2 => -1.0]` (or `[:w1 => -1.0, :w2 => 0.0]`).
  - `classify_params` prunes both branch reactions into `report.pruned_reactions`.
  - `_compile_autonomous_exits_impl` (`src/distributions.jl:4542–4567`) finds `isempty(out_rxs) == true` and immediately returns `CompiledAutonomousExit(..., :absorbing, ...)` without ever calling `_eval_scalar` (line 4630).
  - Solving succeeds silently and treats `I` as absorbing (0 exits ever) instead of throwing `ArgumentError("Sellke weight/rate must be finite and non-negative; got -1.0.")`.
- **Minimal surgical fix:** At `src/classify.jl:789`, change `is_pos = !isfinite(wv) || wv > 0.0` to `is_nonzero = !isfinite(wv) || wv != 0.0`, so negative weights stay in `protected_dwell_rxs` (not falsely zero-pruned) and are always rejected by `_eval_scalar`.

---

### Part 2 — Additional Shared Diff `65c597d` Findings Outside Slice B

#### `B-H4` [High] `src/laplace.jl` (lines 1474–1518) — Round 26 regression (`R26-H12`) in `_solve_laplace_fixed_point`: inflating `h_fin_cap` by `1.01` jumps over the root into the blowup region
- **Mechanism:** Round 26 (`R26-H12`) added lines 1480–1496 so that when `h_bound == Inf` and `g(floatmax) > 0.0` on a non-completely-monotone map (`!is_completely_monotone(m)`), `_solve_laplace_fixed_point` probes `h_try = t2_base * 2^k` to find a finite upper bracket `h_fin_cap` satisfying `g(h_fin_cap) <= 0.0`, and sets `h_bound = h_fin_cap` (line 1496). However, line 1505 immediately inflates `h_bound` by `1.01` (`h_max_raw = h_bound * 1.01 + 4.0 * eps(h_bound)`). Because `g` is non-monotone and blows up to `+Inf` above the finite root, `1.01 * h_fin_cap` can step past the threshold into `g(h_max) > 0.0`, causing lines 1507–1518 to double `h_max` all the way to `floatmax(Float64)` and erroneously return `total_hazard = Inf` (100% epidemic)!
- **Concrete failing input & proof trace:**
  - `m = MultiHitThreshold(Dirac(1.005))` (`eb = 1.0`, `delta_phi(h) = 0.0` for `h < 1.005`, `1.0` for `h >= 1.005`), `s0f = 10.0`, `i0f = 1e-308`, `scale_β = 1e308`.
  - Exact fixed point: `t2_base = 1.0 < 1.005` -> `g(1.0) = 0.0`, exact solution is `total_hazard = 1.0, final_size = 0.0`.
  - Trace: `h_bound = Inf`, `g(floatmax) = Inf > 0`; line 1485 probes `h_try = 1.0`, sees `g(1.0) == 0.0 <= 0.0`, sets `h_fin_cap = 1.0` and `h_bound = 1.0`. Then **line 1505** sets `h_max = 1.01`; line 1507 evaluates `g(1.01) = +Inf > 0.0`, doubles `h_max` to `floatmax`, and **line 1517 returns `(final_size = 10.0, total_hazard = Inf, susceptible_final = 0.0)`** (100% infected instead of 0%). The same failure also occurs on smooth `MultiHitThreshold(Gamma(3.0, θ))` when `g(h_fin_cap) < 0 < g(1.01 * h_fin_cap)`.
- **Minimal surgical fix:** Track `has_verified_cap = isfinite(h_fin_cap)`; when `has_verified_cap` is true, set `h_max = h_fin_cap` directly instead of applying the `* 1.01` inflation at line 1505.

---

#### `B-H5` [High] `src/oracles.jl` (lines 429–476, 697–702) — Missed symmetric sibling of Round 26 `R26-H9`: `ctmc_sensitivity` omits `rebuild_diag` and adaptive precision doubling on stiff CTMC generators
- **Mechanism:** In Round 26 (`R26-H9`), `ctmc_transient` (`src/oracles.jl:505`) was fixed to call `_expm_row_bigfloat(oracle.Q, tf, ...; bits = 256, rebuild_diag = true)`, which both (a) rebuilds exact zero-row-sum diagonals `B[i,i] = -∑_{j≠i} B[i,j]` in `BigFloat` (eliminating Float64 row-sum drift from stiff rate ratios `> 1e16`), and (b) activates adaptive precision doubling `256 -> 512 -> 1024 -> 2048` bits at lines 470–474. However, `ctmc_sensitivity` (`src/oracles.jl:701`) still calls `_expm_row_bigfloat(M, tf, oracle.initial_index; bits = 256)` with `rebuild_diag = false`!
- **Concrete failing input & proof trace:**
  - Any stiff `ExactCTMCOracle` where a recurrent/transient state `i` has fast outgoing rate `1e18` (e.g., reversible fast transition `(1,1,0) <-> (0,2,0)` at `1e18`) and slow exit `1.0` (`(1,1,0) -> (1,0,1)` at `1.0`), evaluated at `t = 50.0`.
  - In Float64, `Q[i,i] = -(1e18 + 1.0) == -1e18` (`eps(1e18) = 128.0`), so row `i` of `Q` has exact sum `+1.0` instead of `0.0`.
  - `ctmc_transient(oracle, 50.0)` rebuilds exact BigFloat diagonals and returns accurate `pmf` with `sum(pmf) == 1.0`.
  - `ctmc_sensitivity(oracle, 50.0, param)` exponentiates `M = [Q Qk; 0 Q]` with Float64 row sum `+1.0` in both `Q` blocks (and any Float64 row-sum drift in `Qk`), causing mass growth `~exp(+0.5 * 50) ≈ 7e10` (clamping `pmf` entries to `1.0` and producing `O(1e10)` corrupted `dpmf` violating `sum(dpmf) == 0`). Moreover, `!rebuild_diag` short-circuits line 470 so `cur_bits` never doubles past 256 even when lines 698–700 fail.
- **Minimal surgical fix:** Extend `_expm_row_bigfloat` (or add a `block_n::Int = 0` option) so `ctmc_sensitivity` rebuilds exact BigFloat zero-row-sum diagonals independently for each `n × n` block (`M[1:n,1:n]`, `M[1:n,(n+1):2n]`, `M[(n+1):2n,(n+1):2n]`) and retries with doubled `cur_bits` up to `2048` until `all(isfinite, row) && minimum(view(row, 1:n)) >= -1e-6 && abs(sum(view(row, 1:n)) - 1.0) <= 1e-6 && abs(sum(view(row, (n+1):2n))) <= 1e-5`.

---

#### `B-M3` [Medium] `src/laplace.jl` (lines 889–896, 1339–1344) — Missed symmetric sibling of Round 26 AD fixes: `MultiHitThreshold(Gamma/Erlang)` drops `ForwardDiff` `H`-derivatives at `H = 0.0`
- **Mechanism:** Round 26 fixed `ForwardDiff.Dual` tangents w.r.t. `H` at `H = 0.0` for `MultiHitThreshold(Weibull(2.0, θ))` in `effective_hazard` (line 873) and `MultiHitThreshold(Weibull(3.0, θ))` in `remaining_susceptibility_var` (line 1317), but missed the adjacent `Gamma`/`Erlang` branches right below them:
  1. `effective_hazard(MultiHitThreshold(Gamma(2.0, θ)), H)` (`line 893`): $h(H) = \frac{H/\theta^2}{1 + H/\theta} = \frac{H}{\theta^2} + O(H^2)$, so $h'(0) = 1/\theta^2 \ne 0$. Line 893 returns `zero(T)` for all `αp > 1.0`.
  2. `remaining_susceptibility_var(MultiHitThreshold(Gamma(2.0, θ)), H)` (`line 1341`): $-h'(H) = -\frac{1}{\theta^2 (1 + H/\theta)^2} = -\frac{1}{\theta^2} + \frac{2H}{\theta^3} + O(H^2)$, so $\frac{d}{dH}(-h'(H))\big|_{H=0} = +\frac{2}{\theta^3} \ne 0$. Line 1341 returns constant `-exp(-2*log(θ))` (independent of `Hf`).
  3. `remaining_susceptibility_var(MultiHitThreshold(Gamma(3.0, θ)), H)` (`line 1342`): $-h'(H) = -\frac{H}{\theta^3} + O(H^2)$, so $\frac{d}{dH}(-h'(H))\big|_{H=0} = -\frac{1}{\theta^3} \ne 0$. Line 1342 returns `zero(T)` for all `αp > 2.0`.
- **Concrete failing input & proof trace:**
  - `ForwardDiff.derivative(H -> effective_hazard(MultiHitThreshold(Gamma(2.0, 2.5)), H), 0.0)` returns `0.0` instead of `1 / 2.5^2 = 0.16`.
  - `ForwardDiff.derivative(H -> remaining_susceptibility_var(MultiHitThreshold(Gamma(2.0, 2.5)), H), 0.0)` returns `0.0` instead of `2 / 2.5^3 = 0.128`.
  - `ForwardDiff.derivative(H -> remaining_susceptibility_var(MultiHitThreshold(Gamma(3.0, 2.5)), H), 0.0)` returns `0.0` instead of `-1 / 2.5^3 = -0.064`.
- **Minimal surgical fix:**
  - Line 893: for `αp == 2.0`, return `convert(T, exp(-convert(T, 2.0) * log(convert(T, θ))) * convert(T, Hf))`.
  - Lines 1341–1342:
    - `αp == 2.0 && return convert(T, -exp(-convert(T, 2.0) * log(convert(T, θ))) + convert(T, 2.0) * exp(-convert(T, 3.0) * log(convert(T, θ))) * convert(T, Hf))`
    - `αp == 3.0 && return convert(T, -exp(-convert(T, 3.0) * log(convert(T, θ))) * convert(T, Hf))`

---

#### `B-L1` [Low] `src/gradients.jl` (lines 221–227) — Overflow & sign inversion in Round 26 `R26-L6` (`hybrid_saltation_sensitivity`) when `|1/η| = |af/k|` exceeds `floatmax(Float64)`
- **Mechanism:** In `hybrid_saltation_sensitivity` (`src/gradients.jl:222–226`), the Round 26 `R26-L6` log-domain fallback for `dyT_dη` computes `c_qoh = y0f - af / k` directly in Float64. Because `k = ηf * af`, `af / k == 1 / ηf` overflows to `±Inf` whenever `|ηf| < 1 / floatmax(Float64)` even when `k = ηf * af` and `t_star = u / k` are finite. Forming `term1 = sj * sign(c_qoh) * exp(lj + log(abs(c_qoh)) + ...)` then evaluates `exp(Inf) = Inf`, turning a finite `dyT_dη` into an opposite-sign `Inf`.
- **Concrete failing input & proof trace:**
  - `hybrid_saltation_sensitivity(1e10, -1e-315, 1.0, 1e-315, 0.0, 0.0, 1e303; y0 = 0.0, T = 1e307)`.
  - Valid inputs (`β = 1 > 0, Q = 1e303 > 0, T = 1e307 > 0`): `k = 1e-305`, `u = log1p(0.01) ≈ 0.00995033 >= 1e-3`, `t_star ≈ 9.95033e302 < T` (`crossed = true`), `jump_vel = +1e-315`, `Q / h_dot = 1e303 / 1.01 ≈ 9.90099e302`, `t_star - Q / h_dot ≈ 4.934e300 > 0`.
  - Exact `dyT_dη = jump_vel * (-(1/η) * (t_star - Q/h_dot)) = 1e-315 * (-1e315 * 4.934e300) ≈ -4.934e300` (finite negative Float64).
  - Lines 222–226 compute `c_qoh = 0.0 - 1e10 / 1e-305 = -Inf`, `term1 = -Inf`, `term2 = +9.95e302`, `-(term1 + term2) = +Inf` (wrong sign and infinite).
- **Minimal surgical fix:** In lines 221–227, never form `af / k` directly in Float64; instead compute the two components in log-domain as `term_y0 = y0f == 0.0 ? 0.0 : (sj * sign(y0f) * exp(lj + log(abs(y0f)) + log(Qf) - log_hdot))` and `term_a = (af == 0.0 || diff_tq == 0.0) ? 0.0 : (sj * sign(af) * sign(k) * sign(diff_tq) * exp(lj + log(abs(af)) - log(abs(k)) + log(abs(diff_tq))))` where `diff_tq = t_star - exp(log(Qf) - log_hdot)` (using log-domain `t_star` vs `Q/hdot` when `exp(log(Qf) - log_hdot)` overflows), and return `-(term_y0 + term_a)`.

---

## 4. Non-Bug Hygiene / Defensive Notes (Not Counted Above)

1. **`src/solvers/discrete.jl:1339–1347`:** The defensive `_drain_discrete_zero_exits!` call at the top of `_discrete_wellmixed_inner_loop!` omits the 4 optional tail arguments `u_eff_exp, total_Λ, Λ_val, Λ_exp` passed at the other 3 call sites (`1960`, `2435`, `2495`). Currently unreachable in practice because all due zero-duration exits are already drained at `t0` (line 2435), end-of-step (lines 1770–1850 + 1960), and post-intervention (line 2495), but passing those 4 arguments keeps all call sites symmetric.
2. **`src/solvers/discrete.jl:4654` vs `4503`:** `is_partial_final_hh` is recomputed at line 4654 without checking `step_range_hh` (unlike `wellmixed` line 1360 and `network_graph` line 3306); equivalent in runtime effect for `:exp_survival` drains since `step_dt >= dt - tol_t_hh` implies `t_next + tol_t_hh >= t + dt`.
3. **`src/laplace.jl:868–871`:** Duplicate adjacent branches `if αp == 1.0 && α isa Union{AbstractFloat, Integer}` and `elseif αp == 1.0` both return `convert(T, inv(θ))` (harmless dead duplication).
