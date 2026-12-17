# Round 24 Correctness Audit Report — Slice B + `HEAD` (`b61ab69`) Diff

## Summary

- **Critical**: 0
- **High**: 9 (`B-H1`–`B-H9`)
- **Medium**: 5 (`B-M1`–`B-M5`)
- **Low**: 2 (`B-L1`–`B-L2`)
- **Doc**: 0
- **Total**: 16 verified bugs (0 speculative / 0 style nits)

### Per-File Audit Status Table

| Scope / File | Status | Findings |
|---|---|---|
| `HEAD diff (b61ab69)` (non-Slice-B files) | Bugs found | `B-H1` (`src/convert.jl`), `B-H2` (`src/distributions.jl`), `B-M1` (`src/laplace.jl`) |
| `src/adapter.jl` | `CLEAN` | — |
| `src/classify.jl` | `CLEAN` | — |
| `src/contact.jl` | Bugs found | `B-M2` |
| `src/dsl.jl` | `CLEAN` | — |
| `src/interventions.jl` | `CLEAN` | — |
| `src/metadata.jl` | `CLEAN` | — |
| `src/problem.jl` | `CLEAN` | — |
| `src/stratify.jl` | `CLEAN` | — |
| `src/solvers/discrete.jl` | Bugs found | `B-H4`, `B-H6`, `B-H9`, `B-M5`, `B-L1` |
| `src/solvers/final_size.jl` | Bugs found | `B-H3`, `B-M3` |
| `src/solvers/hybrid.jl` | Bugs found | `B-H7`, `B-H8` |
| `src/solvers/individual.jl` | Bugs found | `B-H4`, `B-H5`, `B-L1`, `B-L2` |
| `src/solvers/network.jl` | Bugs found | `B-H9`, `B-M4` |
| `src/solvers/order_stat.jl` | Bugs found | `B-L2` |
| `src/solvers/rtc.jl` | `CLEAN` | — |

*(Note: `B-H3`, `B-H4`, `B-H6`, `B-H7`, `B-H8`, `B-M3`, and `B-M5` are also regressions or incomplete/asymmetric extensions of fixes introduced in `b61ab69`.)*

---

## Findings

### High

#### `B-H1`: Near-deterministic `Weibull(α, θ)` yields negative `cv2` and silently collapses to `k = 1` (Exponential) in Erlang approximation *(regression in `b61ab69`)*
- **Location**: `src/convert.jl:238-242, 277-278` (`_dist_cv2_safe`, `_moment_matched_erlang`)
- **Reproducer & Trace**:
  Call `_moment_matched_erlang(Weibull(3.3333333333333335e15, 1.0); max_stages = 50)` (e.g., via `to_jump_problem` / `to_ode_problem` with `approximate = true` on a model with a steep Weibull dwell).
  - `1/α = 3.0e-16`. In IEEE-754 Float64 (`eps(1.0) ≈ 2.220446e-16`), `1.0 + 1/α` rounds to `1.0 + 1*eps`, whereas `1.0 + 2/α = 1.0 + 6e-16` rounds to `1.0 + 3*eps`.
  - Since `loggamma(1 + δ) ≈ -γδ` (`γ ≈ 0.5772`), `g2 - 2*g1 ≈ -3γ*eps - (-2γ*eps) = -γ*eps ≈ -1.28e-16 < 0`, so `_dist_cv2_safe` returns `cv2 ≈ -1.28e-16 < 0.0` (this occurs for ~25% of all `α > sqrt(π^2 / (6 * γ * eps(1.0))) ≈ 1.13e8`).
  - `_moment_matched_erlang` line 277 checks `if !isfinite(cv2) || cv2 < 0.0; k = 1`, returning **`k = 1` (Exponential, CV = 1)** instead of **`k = 50` (`max_stages`, near-deterministic)**.
- **Root Cause**: `_dist_cv2_safe` evaluates `expm1(loggamma(1 + 2/α) - 2*loggamma(1 + 1/α))` without a large-`α` asymptotic branch or non-negativity clamp.
- **Minimal Fix**: For `α > 1e4`, compute `cv2` via the asymptotic expansion `inv_a = 1.0 / α; (π^2 / 6.0) * inv_a * inv_a` (or `expm1((π^2/6)*inv_a^2 - 2*ζ3*inv_a^3)`), and clamp tiny negative cancellation noise `max(0.0, expm1(...))`.

---

#### `B-H2`: `surrogate_rates_competing` drops >50%–93% of heavy Pareto tails for wrapped Pareto distributions *(incomplete fix in `b61ab69`)*
- **Location**: `src/distributions.jl:1951-1988` (`surrogate_rates_competing`)
- **Reproducer & Trace**:
  `dists = [truncated(Pareto(0.501, 1.0), 2.0, Inf), Pareto(0.5, 1.0)]` (`alpha_sum = 1.001`, `am1 = 0.001`, `inv_am1 = 1000.0`).
  - Because `dists[1]` is `Truncated{Pareto}`, `_is_plain_pareto_or_never` is `false`, entering lines 1951–1988 with `t_hi ≈ 1.8e24`.
  - Lines 1957–1958 and 1972–1973 compute `t = t_hi * u^(-inv_am1)` and return `0.0` whenever `!isfinite(t)`.
  - `t` overflows `floatmax(Float64) ≈ 1.7977e308` for every `u < (t_hi / floatmax)^(alpha_sum - 1) ≈ 0.520` (and for `alpha_sum = 1.0001`, for every `u < 0.937`).
  - Because the transformed tail integrand in `u = (t_hi / t)^(alpha_sum - 1)` is nearly constant on `[0, 1]`, returning `0.0` on `[0, 0.520]` silently drops >52% of the tail integral, yielding `mean_min ≈ 721` vs exact `1416.04` (nearly 2× wrong rates; >15× wrong at `alpha_sum = 1.0001`).
- **Root Cause**: The `[0, 1]` power substitution still materializes `t = t_hi * u^(-1/(α-1))` in `Float64`, overflowing across a macroscopic subinterval `[0, u_ovf]` when `α - 1` is small.
- **Minimal Fix**: Compute `u_ovf = (t_hi / (0.5 * floatmax(Float64)))^am1`; if `u_ovf > 0.0`, integrate numerically over `[u_ovf, 1.0]` and add the analytic asymptotic Pareto tail `(t_ovf * S(t_ovf)) / am1` (and corresponding `α_k / alpha_sum * S(t_ovf)` probability mass) for `t > t_ovf` (or extend the closed-form branch to `Truncated`/`Censored`/`LocationScale` Pareto wrappers once `t_hi` exceeds lower bounds/shifts).

---

#### `B-H3`: Deep left-tail continuous `Truncated` priors fail in `_prior_interval_mass_and_sample` (and far-tail clamp can escape `[lo, hi)`) *(asymmetric with `b61ab69`)*
- **Location**: `src/solvers/final_size.jl:1581-1597` (`_prior_interval_mass_and_sample`)
- **Reproducer & Trace**:
  Call `_prior_interval_mass_and_sample(truncated(Normal(50.0, 1.0), 0.0, 10.0), 0.0, 10.0, 0.5)` (e.g., via `final_size_likelihood` / `beta_posterior_exact` with a truncated prior supported in a deep left tail).
  - `prior.tp == 0.0` (Float64 underflow), so execution enters the log-space fallback at line 1581.
  - Lines 1582–1583 evaluate only right-tail log-survival: `lc_lo_t = _safe_logsurv_inclusive(Normal(50,1), 0.0) == 0.0` and `lc_hi_t = _safe_logccdf(Normal(50,1), 10.0) == 0.0`.
  - Line 1585 sees `lc_hi_t >= lc_lo_t` (`0.0 >= 0.0`) and sets `log_tp = -Inf`, returning **`(0.0, NaN)`** instead of **`(1.0, sample ∈ [0.0, 10.0))`**.
  - Additionally, on line 1597, `clamp(..., lo_t, hi_t)` clamps `s_far` to the full prior support `[lo_t, hi_t]` instead of the queried sub-interval `[eff_lo, isinf(eff_hi) ? hi_t : prevfloat(eff_hi)]`, allowing boundary rounding to return a sample outside `[lo, hi)`.
- **Root Cause**: `b61ab69` added deep left-tail `logcdf`/`invlogcdf` handling for `Truncated` in `src/distributions.jl`, but left `final_size.jl:1581-1597` using right-tail `logccdf` exclusively.
- **Minimal Fix**: When `isfinite(hi_t) && lc_hi_t >= lc_lo_t`, switch to `logcdf`-space (`lf_hi_t = _safe_logcdf(untrunc, hi_t)`, `lf_lo_t = isfinite(lo_t) ? _safe_logcdf(untrunc, lo_t) : -Inf`, and `invlogcdf`) matching `src/distributions.jl`, and clamp the returned sample to `(eff_lo, isinf(eff_hi) ? hi_t : prevfloat(eff_hi))`.

---

#### `B-H4`: Overflow-threshold (`e / α == Inf`) re-entrants and post-overflow `Λ` break in `_insert_reentrant!`, `SellkeIndividual`, and `SellkeDiscrete` *(regression in `b61ab69`)*
- **Location**: `src/solvers/individual.jl:1108-1115, 1629-1648`; `src/solvers/discrete.jl:1527-1547` (`_insert_reentrant!`, `_individual_inner_loop!`, `_discrete_inner_loop!`)
- **Reproducer & Trace**:
  Three coupled failures in a SIRS or birth-entry model (`S + I --> 2I`, `I --> S`, `β = 1e308`, `I0 = 1`, `S` with `[susceptibility = DiscreteNonParametric([1e-309, 1.0], [0.5, 0.5])]`, or pure `Dirac(1e-309)`):
  1. **Pre-entry pressure credited to overflow re-entrants**: When a re-entrant draws `α = 1e-309, raw_draw = 1.0`, `inc_q = Inf`, `_insert_reentrant!` (lines 1109–1113) pushes `(raw_draw, α)` into `overflow_heaps`/`overflow_draw` **without** offsetting by the cumulative pressure `(Λ_val, Λ_exp)` at entry time. On the next step, `individual.jl:1639` computes `acc_dose = α * Λ_total` (entire pressure since `t0`) and `e_rem = max(0.0, raw_draw - acc_dose)`, and `discrete.jl:1538` calls `_fs_pressure_reaches_het(Λ_val[g_id], Λ_exp[g_id], α_ov, e_ov)`. Whenever `α * Λ_entry >= raw_draw`, the re-entrant is **instantaneously re-infected at `dt = 0.0`** (or on the first discrete step) instead of waiting `raw_draw / (α * h)`.
  2. **Normal re-entrants become permanently immune after `Λ[g_id]` overflows**: Once `Λ[g_id]` overflows to `Inf` (while `(Λ_val, Λ_exp)` remains finite/scaled), a normal re-entrant with `α = 1.0, raw_draw = 1.0` (`inc_q = 1.0`) gets `q = Inf + 1.0 = Inf` at line 1108, fails `isinf(inc_q)` at line 1109, is NOT added to `overflow_heaps`, and is **permanently immune forever**.
  3. **Out-of-order crossing when finite-`q` and overflow agents coexist (`individual.jl:1629-1648`)**: `_peek_overflow_agent` is only consulted in the `else` branch of `if isfinite(q_next)`. If a group holds both a finite-`q` agent (e.g., a re-entrant added after rebasing with `inc_q = 1e308`) and an overflow agent whose remaining dose requires only `1e307`, `SellkeIndividual` ignores `overflow_heaps` and fires the finite-`q` agent first.
- **Root Cause**: `_insert_reentrant!` does not receive `(Λ_val, Λ_exp)` to record entry dose (or route `isinf(q)` re-entrants into `overflow_heaps`), and `individual.jl:1629-1648` treats finite and overflow heaps as mutually exclusive rather than taking `min(dt_fin, dt_ov)`.
- **Minimal Fix**: Pass `(Λ_val, Λ_exp)` into `_insert_reentrant!`; route any agent with `isinf(q) && α > 0.0 && isfinite(raw_draw)` into `overflow_heaps` with entry-adjusted total dose `e_eff = raw_draw + α * Λ_entry` (stored in scaled form `(e_val, e_exp)` if needed, and keyed by `log(e_eff) - log(α)`); in `individual.jl:1629-1648`, evaluate `_peek_overflow_agent` independently of `isfinite(q_next)` and pick the minimum `dt_g`.

---

#### `B-H5`: `_rebase_pools!` corrupts `BinaryMinHeap` with `NaN` keys when `Λ[g_id] == Inf` and any `q == Inf` agent exists
- **Location**: `src/solvers/individual.jl:1133-1150` (`_rebase_pools!`, used by both `SellkeIndividual` and `SellkeDiscrete`)
- **Reproducer & Trace**:
  In any model with `rebase_every` triggered (or manual `_rebase_pools!`) while `Λ[g_id] == Inf` (e.g. after high-hazard pressure accumulation) and any immune (`α = 0.0`, `q = Inf`) or overflow (`q = Inf`) susceptible resides in `group_heaps` or `reentry_heap`:
  - Line 1124 sets `shift = Λ[g_id] = Inf`.
  - Line 1130 guards `if isfinite(pool.init_Q_next)`, **but** line 1136 (`reentry_heap`) and line 1146 (`group_heaps`) unconditionally compute `vt[i] = (q - shift, ...)`.
  - `Inf - Inf` evaluates to **`NaN`**, silently poisoning the `BinaryMinHeap` invariant (`NaN` comparisons break heap ordering and threshold peeking).
- **Root Cause**: Missing `isfinite` guard on `shift` and `q` in the `reentry_heap` and `group_heaps` loops.
- **Minimal Fix**: Skip shifting when `!isfinite(shift)` (or only rebase finite `shift`), and guard `isfinite(q) ? (q - shift) : q` on lines 1136 and 1146.

---

#### `B-H6`: `_apply_discrete_state_pulses!` and `_drain_discrete_zero_exits!` ignore `u_eff_exp`, corrupting infectivity by `2^64` / `Inf` *(incomplete fix in `b61ab69`)*
- **Location**: `src/solvers/discrete.jl:721-1095` (specifically lines 792, 806, 844, 891, 920, 962, 1015, 1035, 1076; callers at lines 1263, 1869, 2171) (`_apply_discrete_state_pulses!`, `_drain_discrete_zero_exits!`)
- **Reproducer & Trace**:
  `SellkeDiscrete` on an SEIR or SIR model where `I` has `[infectivity = Dirac(1e308)]`, `β = 1e-308`, `I0 = 2` (so `_add_u_eff_scaled!` sets `u_eff_exp[I] = 64`, `u_eff[I] = 2 * ldexp(1e308, -64) ≈ 1.08e289`):
  - **On `pulse_pop(:I, 1)` or `transfer_pop(:E => :I, 1)`** (lines 844, 891, 920, 962), or **zero-duration `E --> I`** (`Dirac(0.0)`, lines 1035, 1076): executes unscaled `u_eff[dst] += 1e308` while `u_eff_exp[dst] == 64`. The effective infectivity becomes `ldexp(1e308, 64) = Inf` (magnified by `2^64 ≈ 1.84e19`).
  - **On `transfer_pop(:I => :R, 1)`** (lines 792, 806) or **zero-duration `I --> R`** (line 1015): calls `_sub_u_eff_exact!` without `u_eff_exp`. Inside `_sub_u_eff_exact!`, `e_cur = 0` computes `ue_new = max(0.0, 1.08e289 - 1e308) = 0.0`, triggers the unscaled `else` rebuild (`u_eff[I] = 1e308`), and leaves `u_eff_exp[I] == 64` — again magnifying remaining infectivity by `2^64` to `Inf`!
- **Root Cause**: `b61ab69` added `u_eff_exp` scaling to `_discrete_inner_loop!` and `_simulate_discrete`, but did not thread `u_eff_exp` into `_apply_discrete_state_pulses!` or `_drain_discrete_zero_exits!`.
- **Minimal Fix**: Pass `u_eff_exp::Vector{Int}` into both functions; replace every heterogeneous `u_eff[dst] += ι` / `ι_d` with `_add_u_eff_scaled!(u_eff, u_eff_exp, dst, ...)` and pass `u_eff_exp` as the 10th argument to every `_sub_u_eff_exact!` call.

---

#### `B-H7`: `SellkeHybrid` drops `u_eff_exp` in state pulses, driven-compartment arrivals, and AD/generic ODE RHS (`_CalTimeRHS`, `_CHVRHS`) *(incomplete fix in `b61ab69`)*
- **Location**: `src/solvers/hybrid.jl:871, 885, 924, 954, 984, 1014, 4842` (`_apply_hybrid_state_pulses!`); `3259, 3296, 3421` (`_hybrid_inner_loop!`); `1522, 1579` (`_CalTimeRHS`); `1790, 1847` (`_CHVRHS`)
- **Reproducer & Trace**:
  Model with `[infectivity = Dirac(1e308)]`, `β = 1e-308`, initial `u0 >= 2` (so `u_eff_exp[sp] == 64`, `u_eff[sp] = 2 * ldexp(1e308, -64)`):
  1. **State pulses (`_apply_hybrid_state_pulses!`)**: Identical to `B-H6` — `u_eff_exp` is not passed; `pulse_pop` / `transfer_pop` adds unscaled `ι` or rebuilds `u_eff` unscaled while leaving `u_eff_exp == 64`, overflowing hazards by `2^64` -> `DomainError("Invalid per-capita hazard Inf")`.
  2. **Driven compartment arrivals (`_hybrid_inner_loop!` lines 3259, 3296, 3421)**: Initial driven founders (line 4624) use `_add_u_eff_scaled!` and driven exits (line 3202) pass `u_eff_exp` to `_sub_u_eff_exact!`, but driven/entry/autonomous arrivals into a driven infectious compartment execute raw `u_eff[dest] += ι_d`, magnifying the newcomer's infectivity by `2^64` -> `Inf`.
  3. **Stiff/AD ODE RHS (`_CalTimeRHS` lines 1522, 1579 and `_CHVRHS` lines 1790, 1847)**: When `CalendarTimeInversion(ode_alg = Rodas5P())` or `CHVInversion(ode_alg = Rosenbrock23())` evaluates Jacobians with `ForwardDiff.Dual`, the generic `AbstractVector` RHS method sets `ue_T[i] = T(f.u_eff[i])` without scaling by `2^(f.u_eff_exp[i])`, returning rates and Jacobians off by `2^64` (`1.84e19×`) relative to the `Float64` RHS method.
- **Root Cause**: Incomplete propagation of `u_eff_exp` added in `b61ab69`.
- **Minimal Fix**: Thread `u_eff_exp` into `_apply_hybrid_state_pulses!`; replace lines 3259, 3296, 3421 with `u_eff_exp === nothing ? (u_eff[dest] += ι_d) : _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι_d)`; in `_CalTimeRHS` and `_CHVRHS` generic methods, apply `f.u_eff_exp[m]` when computing `h_T[k]` (via dual-safe power-of-two scaling of `h_alt[k]` / `ue_T[m]`).

---

#### `B-H8`: `SellkeHybrid` completely ignores `overflow_heaps`, silently making tiny-susceptibility (`e / α == Inf`) agents immune under finite hazards *(asymmetric with `b61ab69`)*
- **Location**: `src/solvers/hybrid.jl:2010-2410, 2850-3078` (`_step_calendar_time!`, `_step_chv!`, `_hybrid_inner_loop!` for `AnalyticInversion` and `QuadratureInversion`)
- **Reproducer & Trace**:
  SIR model `S + I --> 2I` (absorbing `I`, `γ = 0`), `β = 1e308`, `S0 = 10, I0 = 1`, `tspan = (0.0, 100.0)`, `S` with `[susceptibility = Dirac(1e-309)]`.
  - Per-capita hazard `h = β * I = 1e308` is completely finite (`< floatmax(Float64)`). Each susceptible has effective infection rate `α * h = 0.1`, so expected time to first infection is `1.0` and all 10 should infect by `t = 100` (`P(0 infections) = e^-100 ≈ 3.7e-44`).
  - `_init_driven_pools` places all 10 agents into `overflow_heaps` and pushes `(Inf, ag)` into `group_heaps`.
  - `SellkeIndividual`, `SellkeDiscrete`, and `final_size` inspect `overflow_heaps` and infect all 10 agents.
  - `SellkeHybrid(CalendarTimeInversion())`, `QuadratureInversion()`, and `AnalyticInversion()` only call `_peek_group_threshold` (which returns `Inf` and is skipped by `isfinite(q_next)`), producing **0 infections**.
- **Root Cause**: `b61ab69` added `overflow_heaps` support to `SellkeIndividual`, `SellkeDiscrete`, and `final_size`, but not to `SellkeHybrid`.
- **Minimal Fix**: Track scaled `(Λ_val, Λ_exp)` alongside `Λ` in `SellkeHybrid` and check `_peek_overflow_agent` in the driven-group stopping conditions (integrating scaled dose `α_ov * gh[g]` in `_CalTimeRHS`/`_QuadGroupIntegrand` or comparing against `e_ov` when `overflow_heaps` is non-empty), popping via `_pop_overflow_individual!` when an overflow agent fires.

---

#### `B-H9`: Incremental donor-hazard totals stay stuck at `Inf` after overflowed donors recover across network/household solvers, and `discrete.jl` rebuilds from scaled Fenwick `.weights` instead of `.raw_weights`
- **Location**:
  - `src/solvers/discrete.jl:2589-2598` (`_glob_donor_remove!` in `_simulate_discrete_network_graph`)
  - `src/solvers/discrete.jl:3888, 3896, 3900, 3910` (`_drain_hh_due!` in `_simulate_discrete_households`)
  - `src/solvers/network.jl:443, 463` (`_set_glob_inf!`), `613-615` (`update_neighbors!`), `1351, 1359, 1363, 1373` (`_simulate_households`)
- **Reproducer & Trace**:
  1. **Stuck-`Inf` hazard across all 5 sites**: Consider a `MultiLayer`, `ContactNetwork`, or `Households` model with 3 initially infected nodes having infectivities `[1e308, 1e308, 1.0]` (`β = 1.0`). The running total (`λ_glob_tot_ref[]`, `I_glob_tot_ref[]`, `λ_in[i]`, `I_eff_hh[h]`, `I_eff_tot`) overflows to `Inf`. When the two `1e308` donors recover (leaving only the `1.0` donor), `Inf - 1e308 = Inf`, which **fails** the cancellation guard `<= 1e-12 * max(1.0, w_old)` (unlike `discrete.jl:2867`, which explicitly checks `isfinite(λ_in[nb]) && isfinite(h_old)`). The hazard stays permanently stuck at **`Inf`**, instantaneously infecting all remaining susceptibles instead of using rate `1.0`.
  2. **Wrong scaling in `discrete.jl:2592`**: In `_glob_donor_remove!`, the rebuild loop sums `(glob_fenwick::_FenwickPool).weights` instead of `.raw_weights`. Because `_fenwick_rescale_from_raw!` (`src/tree.jl:89-93`) scales `.weights` by `2^scale_exp` (e.g., `scale_exp = -16` once only the `1.0` donor remains), summing `.weights` sets `λ_glob_tot_ref[] = 2^(-16) ≈ 1.526e-5` instead of `1.0` (wrong by a factor of `2^16`).
- **Root Cause**: Missing `!isfinite(...)` trigger on incremental subtraction rebuilds, and reading scaled `.weights` instead of `.raw_weights` in `discrete.jl:2592`.
- **Minimal Fix**: Guard all 5 rebuild checks with `!isfinite(val_new) || val_new <= 1e-12 * max(1.0, w_old)` (matching `discrete.jl:2867`), and change `discrete.jl:2592` to sum `(glob_fenwick::_FenwickPool).raw_weights`.

---

### Medium

#### `B-M1`: `laplace_renewal_trajectory` initializes `S_vec[1] = s0f` while setting `S_vec[n+1] = s0f * survival_laplace(m, H_cur)`, violating mass conservation for zero-atom thresholds *(regression in `b61ab69`)*
- **Location**: `src/laplace.jl:1791, 1809, 1860` (`laplace_renewal_trajectory`)
- **Reproducer & Trace**:
  `m = MultiHitThreshold(censored(Normal(0.0, 1.0), 0.0, Inf))` (valid `ContinuousUnivariateDistribution` with `minimum == 0.0` and `cdf(0.0) == 0.5`, so `survival_laplace(m, 0.0) == 0.5`). Call `laplace_renewal_trajectory(m, Exponential(1.0); β = 0.0, S0 = 1.0, I0 = 0.0, R0 = 0.0, tspan = (0.0, 1.0), dt = 0.1)`.
  - At `n = 0` (line 1809): `S_vec[1] = 1.0`, `I_vec[1] = 0.0`, `R_vec[1] = 0.0` (`S + I + R = 1.0`).
  - At `n = 1` with `β = 0.0` (`H_cur = 0.0`, `C_count_cur = 0.0`): line 1860 sets `S_vec[2] = 1.0 * survival_laplace(m, 0.0) = 0.5`, while `I_vec[2] = 0.0`, `R_vec[2] = 0.0` (`S + I + R = 0.5` — half the population vanishes with zero transmission, and `S_vec` disagrees with `laplace_sellke_ode` line 1714 which uses `s0f * survival_laplace(m, 0.0)` at `n = 0`).
  - *(Secondary edge case at line 1791)*: When `n_steps == 1` and `t1 - t0 == nextfloat(0.0)`, `0.5 * h == 0.0` while `(t1 - t0) - 0.5 * h == nextfloat(0.0)`, so `range(0.5*h, (t1-t0) - 0.5*h; length = 1)` throws `ArgumentError("start and stop must be equal when length == 1")`.
- **Root Cause**: `b61ab69` changed line 1860 to `s0f * survival_laplace(m, H_cur)` without updating line 1809 (and initial `I_vec[1]`/`R_vec[1]` or `_laplace_surv_drop` baseline) to match `laplace_sellke_ode`.
- **Minimal Fix**: Initialize `s_drop0 = s0f * (1.0 - Float64(survival_laplace(m, 0.0)))`, set `S_vec[1] = s0f - s_drop0` (consistent with `laplace_sellke_ode`), and account for `s_drop0` in initial `I`/`R` (or ensure `S_vec[n+1]` and `C_count_cur` use the same `t=0` baseline). Replace line 1791 with `Float64[0.5 * (a_grid[d] + a_grid[d + 1]) for d in 1:n_steps]`.

---

#### `B-M2`: `SpatialKernel` cell-list silently drops valid edges at `dist <= cut` for large coordinate offsets (`N > 64`)
- **Location**: `src/contact.jl:310-325` (`SpatialKernel`)
- **Reproducer & Trace**:
  1D coordinates (`d = 1`, `N = 65`, `cut = 3.0`) with `x1 = 3.0 * 2.0^49 + 1688.75`, `x2 = x1 + 3.0` (exact Euclidean distance `dist = 3.0 == cut`).
  - `cell_w = 3.0 * (1.0 + 1e-12)`, `inv_c = 1.0 / cell_w`.
  - `abs(x * inv_c) ≈ 5.6295e14 < 1e15`, so `use_cell_list == true`.
  - Near the power-of-two boundary `2^49`, `ulp(2^49) = 0.125` (so `0.5 * ulp = 0.0625 >> 1e-12`): `x1 * inv_c ≈ 2^49 - 0.03329` rounds to `2^49 - 0.0625` (`cx1 = floor = 2^49 - 1`), while `x2 * inv_c ≈ 2^49 + 0.96671` rounds to `2^49 + 1.0` (`cx2 = floor = 2^49 + 1`).
  - Thus `cx2 - cx1 = 2 > 1`: the neighbor search `dx in -1:1` **never visits `cx2`**, silently dropping edge `(1, 2)` for `N = 65` while including it for `N = 64` (this mechanism can trigger whenever `abs(x * inv_c) >= 2^18 ≈ 2.62e5`).
- **Root Cause**: Dividing raw unshifted coordinates by `cut * (1 + 1e-12)` allows `0.5 * ulp(x * inv_c)` to exceed `1e-12` across the entire `[2^18, 1e15)` range accepted by `use_cell_list`.
- **Minimal Fix**: Subtract the per-dimension minimum coordinate `c_min[m]` before scaling (`(C[m, i] - c_min[m]) * inv_c`), and tighten the cell-list coordinate span guard (e.g., `(c_max[m] - c_min[m]) * inv_c < 1e9` or inflate `cell_w = cut * (1.0 + 1e-6)`).

---

#### `B-M3`: `beta_interval` overflows `e / α` to `Inf` (contradicting `final_size`) and produces `Inf / Inf = NaN` with chronic founders + immune susceptibles *(asymmetric with `b61ab69`)*
- **Location**: `src/solvers/final_size.jl:1096-1140, 1198-1208` (`beta_interval`)
- **Reproducer & Trace**:
  1. **Overflow `e / α == Inf` (`nD == 1` line 1102, `nD > 1` line 1204)**: With `S` having `[susceptibility = Dirac(1e-309)]`, `beta_interval` computes `e / α = Inf` directly, treating positive-susceptibility agents as permanently immune (`BetaInterval(0.0, Inf, true, 0, ...)` for `z_obs = 0` and infeasible for `z_obs >= 1`), directly contradicting `final_size` (which `b61ab69` upgraded to log-key sorting and `_fs_pressure_reaches_het`).
  2. **`Inf / Inf = NaN` (`nD == 1` lines 1124, 1138)**: Model `S + I --> 2I`, absorbing (chronic) `I` (`τ = Inf`, `S_cur = Inf`), `S0 = 1` with `[susceptibility = Dirac(0.0)]` (100% immune, `q1 = Inf`), `z_obs = 0`. Line 1124 computes `hi = q1 / S_cur = Inf / Inf = NaN`, so `0.0 < hi` is `false`, returning **`BetaInterval(0.0, NaN, false, 0, noise)` (infeasible)** instead of **`BetaInterval(0.0, Inf, true, 0, noise)`** (feasible for all `β >= 0`). Similarly at line 1138, `qk / S_cur = NaN` poisons `lo` with `NaN`.
- **Root Cause**: `b61ab69` upgraded `final_size` to avoid `e / α` overflow and handle `Inf` pressures safely, but left `beta_interval` using direct `e / α` and unguarded `q / S_cur`.
- **Minimal Fix**: Guard `isinf(qk) ? Inf : qk / S_cur` (and `qk == 0.0 && S_cur == 0.0` already handled above), and mirror `final_size`'s `(log_key, e, α, ag)` tuple representation with `_fs_div_scaled_denom(e, α, S_cur, 1.0)` in `beta_interval`.

---

#### `B-M4`: `_simulate_network_graph` with `MultiLayer` (`has_global = true`) ignores inactive-local overflow (`e / α == Inf`) nodes and credits pre-reentry `A_glob` on SIRS re-entry
- **Location**: `src/solvers/network.jl:486-498, 563-572, 661-682, 883-913` (`_simulate_network_graph`)
- **Reproducer & Trace**:
  `MultiLayer` contact structure (`β_global > 0`) with `S` having `[susceptibility = Dirac(1e-309)]` (`Q[i] = e / α = Inf` for all susceptibles) and `β_global = 1e308`:
  1. **Inactive-local nodes can never be infected globally**: Lines 568, 628, and 911 insert nodes with `inf_nb_count[i] == 0` into `heap` with key `Q[i] = Inf`. Line 664 checks `if isfinite(q_top)`, so no inactive-local node ever fires under global mixing regardless of `α * λ_glob`.
  2. **Spurious `dt = 0` re-infection on SIRS re-entry**: When a node `j` recovers `I --> S` at time `t > t0` (lines 883–888) and is active-local (`inf_nb_count[j] > 0`), `Q[j] = Inf` cannot store the `+ A_glob` offset (only finite `Q[j]` adds `A_glob` at line 886). Then `_node_dt_from_hazard` (line 493) subtracts `_fs_safe_prod3(node_α[j], A_glob, 1.0)` — the **entire pre-reentry global pressure since `t0`** — from `node_e[j]`, immediately re-infecting `j` at `dt = 0.0` whenever `α * A_glob >= node_e[j]`.
- **Root Cause**: No overflow-threshold heap for inactive-local nodes under `has_global`, and no per-node `A_glob_base[i]` (or scaled `A_glob` baseline) recorded on SIRS re-entry.
- **Minimal Fix**: Store per-node `A_glob_base[i]` (0.0 initially, `A_glob` on re-entry; or track scaled `(A_glob_val, A_glob_exp)`) and subtract `max(0.0, A_glob - A_glob_base[i])` in `_node_dt_from_hazard`; maintain a small overflow-agent list/heap for inactive-local nodes with `isinf(Q[i]) && node_α[i] > 0.0` when `has_global` is true.

---

#### `B-M5`: `_eval_discrete_step_hazards!` ignores `u_eff_exp` in `:probability` mode *(asymmetric with `b61ab69`)*
- **Location**: `src/solvers/discrete.jl:562-579` (`_eval_discrete_step_hazards!`)
- **Reproducer & Trace**:
  `SellkeDiscrete(dt = 1.0, hazard_mode = :probability)` on an SIR model with `[infectivity = Dirac(1e308)]`, `β = 1e-308`, `I0 = 2` (so `u_eff_exp[I] == 64`, `u_eff[I] = 2 * ldexp(1e308, -64) ≈ 1.08e289`).
  - Line 563 reads `ue = u_eff[pi.donor_sps[j]]` and line 565 multiplies `pi.log_escapes[j] * ue` (and line 577 multiplies `(-log1p(-pj_c)) * ue`) without applying `u_eff_exp[pi.donor_sps[j]]`.
  - The per-step infection hazard is underestimated by `2^64 ≈ 1.84e19×` (yields `≈ 1.08e-19` instead of `≈ 2.0`), whereas `:exp_survival` mode (lines 477, 503) applies `u_eff_exp` accurately.
- **Root Cause**: `b61ab69` updated `:exp_survival` mode in `_eval_discrete_step_hazards!` to use `_fs_safe_prod3_exp` / `u_eff_exp`, but did not update the `:probability` mode linear-donor branch.
- **Minimal Fix**: Use `_scaled_prod_exp(pi.log_escapes[j], ue, ue_e)` on line 565 and `_scaled_prod_exp(-log1p(-pj_c), ue, ue_e)` on line 577 (and propagate scaled `ue_e` into `_fs_add_prod4!` for `ΔΛ_val`/`ΔΛ_exp`).

---

### Low

#### `B-L1`: Zero-weight donor / reaction can be selected when `u_pick` underflows to `0.0` (or `QMCSellkeNoise` yields `0.0`)
- **Location**: `src/solvers/discrete.jl:3134-3148` (`_simulate_discrete_network_graph`); `src/solvers/individual.jl:1860-1873` (`_individual_inner_loop!`)
- **Reproducer & Trace**:
  In `SellkeDiscrete` on a `ContactNetwork` with `save_transmission_tree = true`, suppose susceptible node `i_star` has two infected neighbors: `j1` with `[infectivity = 0.0]` (`edge_step_hazard == 0.0`) and `j2` with `[infectivity = 1e-323]` (`edge_step_hazard == 1e-323`, subnormal).
  - `tot_w = 1e-323`. Whenever `draw_uniform(...) < 0.5`, `u_pick = u * 1e-323` underflows to `0.0`.
  - On iteration 1 (`j1`), `acc = 0.0`, so `u_pick <= acc` (`0.0 <= 0.0`) is `true` — attributing **`j1` (zero infectivity)** as the infector in `TransmissionTree`!
  - Similarly in `individual.jl:1864-1871`, if `draw_uniform` returns `0.0` (possible under `QMCSellkeNoise` when `x + shift == 1.0`), `u_r == 0.0 <= acc_w == 0.0` picks a zero-hazard reaction `rx_cands[1]` with `hv == 0.0` (and line 1862 initializes fallback `picked = grp.rx_idxs[rx_cands[end]]` even if `hv == 0.0`).
- **Root Cause**: Missing `ew > 0.0 || continue` / `hv > 0.0 || continue` guards before `u <= acc` (contrast `network.jl:1171` which already checks `&& comp_w_buf[ci] > 0.0`).
- **Minimal Fix**: Skip zero-weight candidates (`ew > 0.0 || continue` in `discrete.jl:3141`; `hv > 0.0 || continue` and track `last_pos` fallback in `individual.jl:1865-1872`).

---

#### `B-L2`: `chronic_u_eff` is an unscaled `Float64` accumulator that overflows to `Inf` with `>= 2` huge-infectivity chronic occupants
- **Location**: `src/solvers/individual.jl:2009, 2093, 2129, 2368` (`_individual_inner_loop!`, `_simulate_individual`); `src/solvers/order_stat.jl:355, 389, 422, 435, 584` (`_order_stat_inner_loop!`, `_simulate_order_stat`)
- **Reproducer & Trace**:
  SIR model with `I --> R ~ DiscreteNonParametric([1.0, Inf], [0.5, 0.5])`, `[infectivity = Dirac(1e308)]`, `β = 1e-308`, `I0 = 3` (two chronic founders drawing `τ = Inf`, one drawing `τ = 1.0`), and `rebase_every = 1` (or after `rebase_every` events).
  - Initially `_add_u_eff_scaled!` keeps `u_eff[I]` finite (`u_eff_exp[I] = 64`), so `h = 3.0` is finite.
  - However, `chronic_u_eff[I] += 1e308` runs twice and overflows `chronic_u_eff[I]` to `Inf`.
  - On rebase (`individual.jl:2129`, `order_stat.jl:435`) or `_sub_u_eff_exact!` rebuild, `_add_u_eff_scaled!(u_eff, u_eff_exp, I, Inf)` poisons `u_eff[I] = Inf`, turning the finite hazard `2.0` into `Inf` (throwing `Invalid per-capita hazard Inf`).
- **Root Cause**: `chronic_u_eff` lacks a companion exponent vector `chronic_u_eff_exp` (unlike `u_eff`/`u_eff_exp`).
- **Minimal Fix**: Add `chronic_u_eff_exp = zeros(Int, n_sp)`, accumulate chronic weights via `_add_u_eff_scaled!(chronic_u_eff, chronic_u_eff_exp, sp, ι)`, and combine `(chronic_u_eff[sp], chronic_u_eff_exp[sp])` on rebuild/rebase.
