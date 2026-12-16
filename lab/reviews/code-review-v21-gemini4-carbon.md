# Round 21 Correctness Audit Report (`HEAD = bb21fd7`) — Gemini 4 Carbon

Scope:
- **Part 1 — Shared Diff Regression Audit**: All 27 modified `src/` and `ext/` files in `git show bb21fd7 -- src ext`.
- **Part 2 — Exhaustive Deep Audit of Slice B**: All 15 Slice B files read and audited line-by-line.

---

## Critical

*(None found.)*

---

## High

### `G21-H1` [Shared Diff (`bb21fd7`)] — `DegreePGF(Binomial)` returns `Dual(0.0, NaN)` for `H >= 37.0` when `p = Dual(1.0, 1.0)`
- **Location**: `src/laplace.jl:398-402`, `src/laplace.jl:494-498`, `src/laplace.jl:591-598`, `src/laplace.jl:703-707`
- **Trigger / Counterexample**:
  ```julia
  d = DegreePGF(Binomial(1, ForwardDiff.Dual(1.0, 1.0)))
  survival_laplace(d, 40.0)        # => Dual(0.0, NaN); exact: Dual(exp(-40.0), exp(-40.0) - 1.0)
  survival_laplace_deriv(d, 40.0)  # => Dual(-4.248e-18, -4.248e-18) for n=1, Dual(0.0, NaN) for n=2
  _survival_laplace_d2(d, 40.0)    # => Dual(0.0, NaN)
  excess_degree_pgf(DegreePGF(Binomial(2, ForwardDiff.Dual(1.0, 1.0))), 40.0) # => Dual(0.0, NaN)
  ```
- **Root Cause**: `bb21fd7` restricted the `p == 1.0` fast path to `p isa AbstractFloat`, so `Dual` `p` falls through to `exp(n * log1p(p * expm1(-Hf)))`. For any finite `H >= 37.0`, `expm1(-H) == -1.0` in `Float64`, giving `p * expm1(-H) = Dual(-1.0, -1.0)`, `log1p(...) = Dual(-Inf, -Inf)`, and `exp(n * Dual(-Inf, -Inf)) = Dual(0.0, NaN)` (with wrong primal `0.0` instead of `exp(-n*H)`).
- **Surgical Fix**: For `_primal_f64(Hf) > 0.693` (where `exp(-Hf) < 0.5`, avoiding cancellation), evaluate `base = (one(T) - pt) + pt * exp(-Hf)` and return `n == 1 ? base : (iszero(_primal_f64(base)) ? zero(T) : exp(n * log(base)))` (and use the same cancellation-free `base` in `survival_laplace_deriv`, `_survival_laplace_d2`, and `excess_degree_pgf`).

---

### `G21-H2` [Shared Diff (`bb21fd7`)] — `_log_incbeta_ad` large-shape path loses `omz` (`zp == 1.0`), overflows `df_dz * 0 = NaN`, under-resolves `ha`, and misses `Integer` `r`
- **Location**: `src/diagnostics.jl:871-873`, `src/diagnostics.jl:883-928`, `src/diagnostics.jl:1337`
- **Trigger / Counterexample**:
  1. `NegativeBinomial(500, 1e-20)` at `x = 5e22` (with dual `p` or `r`): `z = 1 - 1e-20` rounds to `zp == 1.0`, `omzp = 1e-20`. Line 884 calls `SpecialFunctions.beta_inc(5e22, 500.0, 1.0)`, which returns `p0 = 1.0` (`logp0 = 0.0` instead of `≈ -0.681`) and zero FD derivatives at lines 903–906, 915–918.
  2. `_log_incbeta_ad(2e-306, 1.0, 1000.0, 1e308)` (or with dual `a`/`b` and constant `z`): `p0 ≈ 1e-208 > 1e-250`, `log_dz > 709.78`, so `df_dz = Inf` and line 896 computes `Inf * (zt - zp) = Inf * 0.0 = NaN`.
  3. Dual `a` with `ap >= 1e22`: line 902 sets `ha = 1e-5 * sqrt(ap) < eps(ap)`, so `ap + ha == ap` and `df_da == 0.0`.
  4. `omzp <= 0.0` with `b = Dual(1.0, 0.0)` and `z = Dual(1.0, 1.0)` (line 872): returns `zero(T)` instead of `at * log1p(-omzt)`, dropping the exact derivative `∂/∂z = a`.
  5. `NegativeBinomial(500, ForwardDiff.Dual(0.5, 1.0))` (line 1337): `r isa AbstractFloat` is `false` for `r::Int`, promoting `rt` to `Dual(500.0, 0.0)` and defeating `b_const` at line 894 (triggering 4 unnecessary `beta_inc` FD calls).
- **Root Cause**: Line 884 ignores `omzp` when `zp ≈ 1`; line 896 multiplies by `df_dz` without checking `z_const`/`isfinite(df_dz)`; line 902 ignores `eps(ap)`; line 872 gates on `b isa Union{AbstractFloat, Integer}`; line 1337 omits `Integer`.
- **Surgical Fix**:
  - Use symmetry `q0, p0 = omzp < 0.5 ? SpecialFunctions.beta_inc(bp, ap, omzp) : reverse(SpecialFunctions.beta_inc(ap, bp, zp))` (same in Richardson FD) and `logp0 = q0 < 0.5 ? log1p(-q0) : log(p0)`.
  - Track `z_const = (z isa Union{AbstractFloat, Integer})`, skip `df_dz * (zt - zp)` when `z_const`, and fall back to Lentz CF if `!z_const && !isfinite(df_dz)`.
  - Use `ha = max(1e-5, 1e-5 * sqrt(ap), 64.0 * eps(ap))` (and same for `hb`).
  - At line 872, return `at * (omzp < 0.5 ? log1p(-omzt) : log(zt))` whenever `bp == 1.0` (since `∂/∂b log I_z(a, b)|_{z=1,b=1} = 0`).
  - At line 1337, use `r isa Union{AbstractFloat, Integer}`.

---

### `G21-H3` [Shared Diff (`bb21fd7`) + Slice B] — `_prior_interval_mass_and_sample` mishandles `±Inf` bounds on `LocationScale` discrete-lattice priors
- **Location**: `src/solvers/final_size.jl:1453`, `src/solvers/final_size.jl:1493`, `src/solvers/final_size.jl:1600`, `src/solvers/final_size.jl:1640`
- **Trigger / Counterexample**:
  1. `d = LocationScale(0.0, 1e-200, Poisson(5.0))`, interval `[1e200, Inf)`: `a_raw = 1e200 / 1e-200 = +Inf`. Line 1453 (`!isfinite(a_raw)`) treats `+Inf` like `-Inf` and sets `k_lo = min_s = 0.0`, returning mass `1.0` instead of `0.0`!
  2. `d = LocationScale(1e200, 1e-200, Poisson(5.0))`, interval `[0.0, 0.5e200)`: `b_raw = -0.5e200 / 1e-200 = -Inf`. Line 1493 (`isfinite(b_raw)` is `false`) sets `hi_s = Inf`, returning mass `1.0` instead of `0.0`!
  3. `d = LocationScale(1e200, -1e-200, Poisson(5.0))`, interval `[0.0, Inf)`: `b_raw = (0.0 - 1e200) / (-1e-200) = +Inf`. Line 1640 computes `k_est_hi = Inf`, `μ_ls + σ_ls * Inf = -Inf < lo`, returns `k_hi = -Inf`, yielding `(0.0, NaN)` instead of mass `1.0`!
  4. `d = LocationScale(-1e200, -1e-200, Poisson(5.0))`, interval `[-2e200, -1.5e200)`: `a_raw = +Inf` hits line 1600 (`!isfinite(a_raw)`) and sets `k_lo = min_s` instead of `Inf`.
- **Root Cause**: The `σ_ls > 0` and `σ_ls < 0` integer-lattice branches use `!isfinite(a_raw)` / `isfinite(b_raw)` without distinguishing `-Inf` from `+Inf`, and line 1640 omits an `isfinite(b_raw)` check altogether.
- **Surgical Fix**: Explicitly branch on `a_raw == -Inf` (`k_lo = min_s`), `a_raw == +Inf` (return `(0.0, NaN)`), `b_raw == -Inf` (return `(0.0, NaN)`), and `b_raw == +Inf` (`hi_s = Inf` / `k_hi = max_s`) in both the `σ_ls > 0` and `σ_ls < 0` lattice paths.

---

### `G21-H4` [Shared Diff (`bb21fd7`) + Slice B] — `_safe_scaled_prod` produces `NaN` via `0.0 * Inf` / `Inf * 0.0` in `@branch` surrogate rates
- **Location**: `src/dsl.jl:47-67`
- **Trigger / Counterexample**:
  1. Two `@branch` arms: arm 1 has `w = 0.0`, `m = Inf` (e.g. `p = 0.0`, `LogNormal(0, 1000)`), arm 2 has `w = 1.0`, `m = 2.0`. `L_max = log(2.0)`. `_safe_scaled_prod(0.0, Inf, log(2.0))` evaluates `0.0 * Inf = NaN`, corrupting `denom` to `NaN` and turning arm 2's surrogate rate into `0.0` instead of `0.5`.
  2. Arm 1 has `w = 1e-308`, `m = 1e-308` (`L_max ≈ -1418.4`, `e_tot = -2046`); arm 2 has `w = 1.0`, `m = 0.0` (`Dirac(0.0)`). `_safe_scaled_prod(1.0, 0.0, L_max)` computes `sh_m = 1020`, `sh_w = 1026`, `_safe_ldexp_scale(1.0, 1026) = Inf`, and returns `Inf * 0.0 = NaN`!
- **Root Cause**: `_safe_scaled_prod` does not short-circuit exact zeros before scaling `w` or multiplying `w * m`, so `ldexp` overflow on the non-zero factor (or an infinite non-zero factor) collides with `0.0`.
- **Surgical Fix**: At the top of `_safe_scaled_prod`, return `zero(T)` immediately when `(w isa Union{AbstractFloat, Integer} && wp == 0.0) || (m isa Union{AbstractFloat, Integer} && mp == 0.0)`.

---

### `G21-H5` [Shared Diff (`bb21fd7`) + Slice B] — Incomplete `group_h_scale` overflow handling in `individual.jl`, `order_stat.jl`, and `hybrid.jl`
- **Location**:
  - `src/solvers/individual.jl:1402-1418`, `src/solvers/individual.jl:1523`, `src/solvers/individual.jl:1638`, `src/solvers/individual.jl:1676`
  - `src/solvers/order_stat.jl:200`, `src/solvers/order_stat.jl:298`
  - `src/solvers/hybrid.jl:2999-3006`
- **Trigger / Counterexample**:
  1. **Missing `group_h_scale` on horizon termination** (`individual.jl:1523`, `order_stat.jl:200`): Two driven reactions sharing one group with per-capita hazards `1e308` each, `tspan = (0.0, 1e-310)` (no event fires). `group_h[1] = 2.0`, `group_h_scale[1] = 1e308`, but horizon accumulation computes `Λ[1] += group_h[1] * dt_rem` = `2e-310` instead of `2e-2` (off by `1e308`x, also corrupting `min_margin`).
  2. **Multi-outcome / donor weight overflow crash** (`individual.jl:1638, 1676`, `order_stat.jl:298`, `hybrid.jl:3002`): Two reactions sharing an outcome (or donor candidates for `save_transmission_tree = true`) each with `h_buf = 1e308`. Unscaled sum `w += h_buf[...]` overflows to `Inf`; `draw_categorical` (`src/noise.jl:355`) computes `Inf / Inf = NaN` and throws `ErrorException("draw_categorical requires strictly positive weight sum.")`.
  3. **`use_l1_B` single-term overflow** (`individual.jl:1402-1418`): `l1_B[a, c_col] = 1e308`, `u_eff[c] = 2.0`. `t_c = 1e308 * 2.0 = Inf`, so `isfinite(t_c)` skips it, leaving `h_max = 0.0` and setting `group_h[a] = Inf` (firing immediately at `dt = 0.0` with `Λ = 0`) instead of scaling by `b_max = max_c l1_B[a, c_col]`.
- **Root Cause**: `bb21fd7` introduced `group_h_scale` for the event-advancement branch (`individual.jl:1583`, `order_stat.jl:250`) but missed the horizon-termination branch, the multi-outcome/donor `h_buf` sums, and single-term `l1_B * u_eff` overflow.
- **Surgical Fix**:
  - In `individual.jl:1523` and `order_stat.jl:200`, accumulate `(group_h[g_id] * dt_rem) * group_h_scale[g_id]` (ordering small × large to avoid intermediate overflow/underflow).
  - In `individual.jl:1638, 1676`, `order_stat.jl:298`, and `hybrid.jl:3002`, scale `h_buf` by `inv(h_scale)` (using `group_h_scale[g_star]` or max `h_buf` across the group) before summing into `outcome_w` / `tot_w`.
  - In `individual.jl:1402-1418`, when `overflow_l1` triggers, scale by `b_max = max_c l1_B[a, c_col]` and sum `(l1_B[a, c_col] / b_max) * u_eff[c]` into `group_h[a]` with `group_h_scale[a] = b_max`.

---

## Medium

### `G21-M1` [Shared Diff (`bb21fd7`) + Slice B] — `_discrete_step_time` loses `TwicePrecision` alignment when `t_end = Inf`, causing off-by-one `saveat` snapshots
- **Location**: `src/solvers/discrete.jl:24-40`, `src/solvers/discrete.jl:1295`, `src/solvers/discrete.jl:2908`, `src/solvers/discrete.jl:3953`
- **Trigger / Counterexample**:
  ```julia
  # SIR with S=10, I=10, β=1.0, γ=0.0, tspan = (0.0, Inf)
  solve(prob, SellkeDiscrete(dt = 0.1); saveat = [0.3])
  ```
  Because `t_end = Inf`, `_build_discrete_step_range` returns `nothing`, and `_discrete_step_time` falls back to `t0 + Float64(step_idx) * dt`. At `step_idx = 3`, `t_next = 0.30000000000000004 > 0.3`. Because `bb21fd7` removed `tol_t_sv` from `save_grid[cursor] < t_next`, `0.3 < t_next` is `true`, flushing the **pre-step-3** state (`t = 0.2`) at `t = 0.3` instead of the post-step-3 state.
- **Root Cause**: `_discrete_step_time` uses plain `Float64` multiplication when `step_range === nothing`, whereas `save_grid` (`0.3`) and `StepRangeLen` use `Base.TwicePrecision`.
- **Surgical Fix**: In `_discrete_step_time` (line 39), replace `t0 + Float64(step_idx) * dt` with `Float64(Base.TwicePrecision(t0) + Base.TwicePrecision(dt) * step_idx)`.

---

### `G21-M2` [Shared Diff (`bb21fd7`) + Slice B] — `SellkeDiscrete` `MaxIters` drops fired mid-step events in well-mixed, records phantom step on `maxevents = 0` in network/households, and aborts eagerly on absorbed runs
- **Location**: `src/solvers/discrete.jl:1802-1804`, `src/solvers/discrete.jl:1829`, `src/solvers/discrete.jl:2320`, `src/solvers/discrete.jl:3477-3492`, `src/solvers/discrete.jl:4337-4351`
- **Trigger / Counterexample**:
  1. **Well-mixed dropped events**: `S = 10, I = 10, β = 2.0, γ = 0.0`, `tspan = (0.0, 5.0)`, `solve(prob, SellkeDiscrete(dt = 1.0); maxevents = 1, save_events = true)`. Step 1 fires event 1 (`u` mutates to `[9, 11, 0]`, `st.n_events = 1`, `ev_times = [1.0]`), hits `MaxIters` on event 2 (line 1482), and returns `false` at line 1802 **before** lines 1812–1821 record `(1.0, u)`. Result: `sol.t == [0.0], sol.u == [[10, 10, 0]]`, contradicting `sol.n_events == 1` and `sol.events.times == [1.0]`.
  2. **Network/households `maxevents = 0` phantom step**: `solve(net_prob, SellkeDiscrete(dt = 1.0); maxevents = 0)` hits `MaxIters` on the first event attempt at step 1 with `n_events == 0`, yet lines 3477–3487 (and 4337–4347 for households) still advance `t = t_next` and push `(1.0, u)` before breaking at line 3489/4348.
  3. **Premature `MaxIters` on absorbed run**: `S = 0, I = 1, R = 0`, `I --> R ~ Dirac(1.0)`, `tspan = (0.0, 2.0)`, `SellkeDiscrete(dt = 1.0)`, `maxevents = 1`. Step 1 fires the sole recovery (`u = [0, 0, 1]`, absorbed), then line 1829 (`st.n_events >= maxevents && t_next < t_end - tol_t_step`) sets `retcode = MaxIters` and stops at `t = 1.0` instead of reaching `t = 2.0` with `Success`.
- **Root Cause**: Line 1802 exits before recording state even when `step_events > 0`; network/households record `(t_next, u)` even when `retcode == MaxIters && step_events == 0`; lines 1829/2320/3489/4348 eagerly set `MaxIters` on `n_events >= maxevents` before any `(maxevents + 1)`-th event is attempted.
- **Surgical Fix**:
  - In well-mixed (`1802-1804`), if `st.retcode == MaxIters`, still record `(t_next, copy(u))` / flush `save_grid <= t_next` when `step_events > 0` before returning `false`.
  - In network (`3478-3487`) and households (`4338-4347`), skip pushing `(t, u)` when `retcode == MaxIters && step_events == 0`.
  - Remove the eager `|| (n_events >= maxevents && t < t_end - tol)` clause at lines 1829, 2320, 3489, 4348 (all event-firing sites already check `n_events >= maxevents` before firing the `(maxevents + 1)`-th event, and `step_idx > maxevents` guards `t_end = Inf`).

---

### `G21-M3` [Slice B] — `SellkeHybrid` removes exiting infective from `u_eff` / `active_inf_pool` before evaluating multi-outcome hazards
- **Location**: `src/solvers/hybrid.jl:2980-3018`
- **Trigger / Counterexample**:
  A model where compartment `I` has `[infectivity = Gamma(2.0, 0.5)]` (or `@infectivity I ...`) and two driven exits marked `[role = :infection]`, e.g. `b1 * I, I --> R1` and `b2 * I, I --> R2`, with `u0 = [I => 1, R1 => 0, R2 => 0]`, solved with `SellkeHybrid()`. When the sole `I` exits, lines 2980–2987 remove it from `u_eff[I]` (setting `u_eff[I] = 0.0`) and `active_inf_pool` **before** line 2993 calls `_eval_hybrid_hazards!`. Both `outcome_w[1]` and `outcome_w[2]` evaluate to `0.0`, and line 3006 (`draw_categorical`) crashes with `ErrorException("draw_categorical requires strictly positive weight sum.")`. For `u[I] >= 2`, outcome weights are biased because `u_eff[I]` is post-removal while `u[I]` is pre-removal.
- **Root Cause**: Lines 2980–2987 mutate `u_eff` / `active_inf_pool` before lines 2989–3020 evaluate pre-event hazards for outcome/reaction selection (unlike `SellkeIndividual`, which uses pre-event `h_buf`).
- **Surgical Fix**: Move lines 2980–2987 down to immediately after `out_idx` and `fired_rx` are chosen (right alongside `u[si] += dn` at line 3023).

---

### `G21-M4` [Shared Diff (`bb21fd7`) + Slice B] — `SellkeHybrid` eagerly returns `MaxIters` when `n_events == maxevents` even if no further event occurs before `t_end`
- **Location**: `src/solvers/hybrid.jl:3303-3340`
- **Trigger / Counterexample**:
  ```julia
  rn = @sellke_network begin
      (I --> E) ~ Dirac(0.5)
      (E --> R) ~ Dirac(2.0)
  end
  prob = SellkeProblem(rn, [:I => 1, :E => 0, :R => 0], (0.0, 1.0))
  solve(prob, SellkeHybrid(); maxevents = 1)
  ```
  Exactly 1 event occurs in `[0.0, 1.0]` (at `t = 0.5`; the next event is at `t = 2.5 > 1.0`). `SellkeIndividual(; maxevents = 1)` returns `ReturnCode.Success` with `sol.t = [0.0, 0.5, 1.0]`. `SellkeHybrid(; maxevents = 1)` hits line 3303 (`st.n_events >= 1 && t < t_end`), sees `!isempty(event_heap)` (`absorbed_now == false`), and aborts with `ReturnCode.MaxIters` at `t = 0.5`.
- **Root Cause**: `bb21fd7` added pre-fire `maxevents` guards at lines 2937 and 3165 (matching `individual.jl:1562`), making the legacy post-fire eager abort at lines 3303–3340 redundant and overly eager whenever the `maxevents`-th event is the final event on `[t0, t_end]`.
- **Surgical Fix**: Remove the post-fire eager `MaxIters` block at lines 3303–3340; lines 2937 and 3165 already halt cleanly with `MaxIters` if and only if a `(maxevents + 1)`-th event attempts to fire at `t <= t_end`.

---

### `G21-M5` [Shared Diff (`bb21fd7`) + Slice B] — `_apply_param_atoms_to_value` returns `NaN` when `v == 0.0` and overlapping `ScaleEffect` factors overflow
- **Location**: `src/interventions.jl:497-504`
- **Trigger / Counterexample**:
  Base parameter `β = 0.0` with two overlapping `scale_param(:β, 1e200; during = (0.0, 10.0))` interventions. At line 497, `v == 0.0` enters the `else` branch, `scale_prod = 1e200 * 1e200 = Inf`, and line 502 computes `v = 0.0 * Inf = NaN`.
- **Root Cause**: `ScaleEffect` factors are always validated finite `>= 0.0`, so scaling an exact `0.0` parameter is mathematically `0.0`, yet line 497 multiplies `0.0` by an unguarded product that can overflow to `Inf`.
- **Surgical Fix**: Return `0.0` directly when `v == 0.0` (after checking no subsequent `SetEffect` overrides it, which is already handled by the preceding loop resetting `v` on `SetEffect`).

---

### `G21-M6` [Shared Diff (`bb21fd7`)] — `_logpmf_negbin_logmean` returns `NaN` for `log_μ = +Inf` (and `ϕ = Inf`)
- **Location**: `src/observations.jl:550`, `src/observations.jl:566`
- **Trigger / Counterexample**:
  ```julia
  Sellke._logpmf_negbin_logmean(5, Inf, 1e6) # => NaN; exact: -Inf
  ```
  `lμp = +Inf` is not rejected at line 550; since `1 <= 5 <= 1024 && 1e6 > 1e5 * 5`, the code enters the Stirling/l1p branch where `neg_l1p = -Inf` and line 566 computes `5 * (+Inf) - loggamma(6) + (1e6 + 5) * (-Inf) = Inf - Inf = NaN`. Similarly, `ϕ = Inf` produces `NaN` via `Inf * (-0.0)` / `Inf - Inf`.
- **Root Cause**: Line 550 only checks `ϕp <= 0.0 || isnan(ϕp) || isnan(lμp)`, missing `isinf(lμp) && lμp > 0.0` and `isinf(ϕp)`.
- **Surgical Fix**: When `isinf(lμp) && lμp > 0.0`, return `convert(T, -Inf)`; when `isinf(ϕp) && ϕp > 0.0`, delegate to the Poisson limit `_logpmf_poisson_logmean(y, log_μ)` (or reject non-finite `ϕ`).

---

### `G21-M7` [Shared Diff (`bb21fd7`)] — `_chain_binomial_step!` ignores custom `FunctionMap(; dt = ...)` when `dt > dt_nom`
- **Location**: `src/convert.jl:2081-2087`
- **Trigger / Counterexample**:
  ```julia
  dprob = DiscreteProblem(prob; dt = 1.0)
  solve(dprob, FunctionMap(); dt = 2.0)
  ```
  On step 1 (`t_f = 2.0`, `prev_t = 0.0`, `dt_nom = 1.0`), `(t_f - prev_t) <= dt_nom + tol_t` (`2.0 <= 1.0`) is `false`, so line 2084 falls back to `t_eval = max(0.0, 2.0 - 1.0) = 1.0` and steps with `dt = 1.0` instead of `dt = 2.0`, contradicting the comment at lines 2076–2077 (`so shortened final steps, tstops, and custom FunctionMap(; dt=...) steps stay exact!`).
- **Root Cause**: The `<= dt_nom + tol_t` upper guard rejects legitimate forward steps larger than `dt_nom`.
- **Surgical Fix**: Use `t_eval = t_f > prev_t ? prev_t : (t_f > cb.t0 ? max(cb.t0, t_f - dt_nom) : cb.t0)`.

---

### `G21-M8` [Slice B] — Network solver `inf_nb_count` underflow leak & `MultiLayer` empty-group division by zero
- **Location**: `src/solvers/network.jl:504, 795, 831-832`, `src/solvers/network.jl:1462-1466`
- **Trigger / Counterexample**:
  1. **Underflow leak**: Network SIR with `κ = 1e-200`, individual `[infectivity = Dirac(1e-200)]` (`κ * ι == 0.0` due to underflow). Lines 504 and 795 check `κ_c > 0.0 && ι > 0.0` and increment `inf_nb_count[i] += 1`, while line 831–832 checks `old_out = κ_old * ev.infectivity; was_inf = old_out > 0.0` (which is `false`) and never decrements `inf_nb_count[i]`, leaving `inf_nb_count[i]` permanently positive after recovery.
  2. **Empty `MultiLayer` group**: `MultiLayer([GroupLayer([[1, 2], Int[]], 0.5)])` solved with `SellkeDiscrete(hazard_mode = :probability)`. `_multilayer_to_prob_network` (line 1463) computes `denom = Float64(length(grp)) = 0.0` and `p_pair = β_l / 0.0 = Inf`, throwing `DomainError(Inf)` despite the empty group having zero edges.
- **Root Cause**: Inconsistent positivity predicate (`κ > 0 && ι > 0` vs `κ * ι > 0`) between increment and decrement; missing `length(grp) < 2 && continue` before dividing by `length(grp)` in `_multilayer_to_prob_network`.
- **Surgical Fix**:
  - Use `κ_c * ι > 0.0` (consistent with `λ_in` accumulation and line 832) at lines 504 and 795.
  - Add `length(grp) < 2 && continue` at the top of the `for grp in layer.groups` loop at line 1462.

---

## Low

### `G21-L1` [Shared Diff (`bb21fd7`)] — `discrete_fluctuation_covariance` produces `NaN` in zero-variance `R` row/column when `DF` is zero and `Σ` overflows
- **Location**: `src/discrete_methods.jl:873-884`
- **Trigger / Counterexample**:
  ```julia
  res = discrete_fluctuation_covariance(0.5, 1e-323, 4.0, 0.0, 670)
  res.cov[end]  # row 3 and col 3 contain NaN even though γ = 0.0 (R is identically constant!)
  ```
  By step ~665, `Σ[1:2, 1:2]` overflows to `±Inf` while `i` is still `~6e-7` and row/col 3 of `Σ` are `0.0`. At step 666, `DF[3, 1] == 0.0` and `DF[3, 2] == 0.0` are not skipped at line 873/882, so `0.0 * Inf = NaN` and `Inf * 0.0 = NaN` contaminate row/col 3.
- **Root Cause**: `bb21fd7` added `Σ[b, c] == 0.0 && continue` (line 873) and `tmp[a, c] == 0.0 && continue` (line 882), but omitted `DF[a, b] == 0.0` and `DF[d, c] == 0.0`.
- **Surgical Fix**: Change line 873 to `(DF[a, b] == 0.0 || Σ[b, c] == 0.0) && continue` and line 882 to `(tmp[a, c] == 0.0 || DF[d, c] == 0.0) && continue`.

---

### `G21-L2` [Slice B] — `sol(NaN)` silently returns `sol.u[end]`; `_eval_observed_series` throws `BoundsError` on empty `sol.t` with interventions
- **Location**: `src/problem.jl:359-371`, `src/problem.jl:468`, `src/solvers/rtc.jl:128-136`
- **Trigger / Counterexample**:
  1. `sol(NaN)` on either `SellkeSolution` or `RTCSolution`: `NaN < t0` and `NaN > t_end` are both `false`, and `searchsortedlast(sol.t, NaN)` returns `length(sol.t)`, silently returning `sol.u[end]` instead of throwing `DomainError`.
  2. `sol = solve(prob, SellkeHybrid(interventions = [set_param(:β, 0.5; at = 1.0)]); saveat = Float64[])`; accessing an observable (`sol[:N]`) enters `_eval_observed_series` with `has_param_ivs == true` and empty `sol.t`, throwing `BoundsError` at `sol.t[1]` (line 468).
- **Root Cause**: Missing `isnan(tq)` guard in solution interpolation; missing `isempty(sol.t) && return Float64[]` guard in `_eval_observed_series`.
- **Surgical Fix**: Add `isnan(tq) && throw(DomainError(tq, "Query time must not be NaN."))` in `problem.jl:360` and `rtc.jl:129`; add `isempty(sol.t) && return Float64[]` before line 468 in `problem.jl`.

---

### `G21-L3` [Slice B] — Huge integral `Float64` initial counts (`1e20`) throw uncaught `InexactError` instead of `AdapterError` / `ArgumentError`
- **Location**: `src/adapter.jl:567, 577`, `src/problem.jl:69, 95`
- **Trigger / Counterexample**:
  ```julia
  SellkeProblem(rn, [:S => 1e20, :I => 1, :R => 0], (0.0, 10.0), [:β => 0.3, :γ => 0.1])
  ```
  `1e20` passes `isfinite(v) && v >= 0 && v == floor(v)` and then throws `InexactError(:Int64, Int64, 1.0e20)` instead of `AdapterError` / `ArgumentError`.
- **Root Cause**: Missing upper-bound check `v < ldexp(1.0, 63)` before `Int(v)`.
- **Surgical Fix**: Require `v < ldexp(1.0, 63)` alongside `v >= 0 && isinteger(v)` before converting with `Int(v)`.

---

## Doc

### `G21-D1` [Shared Diff (`bb21fd7`)] — Error message in `SellkeJumpProcessesExt.jl` contradicts `problem.jl` on `SellkeHybrid` transmission trees
- **Location**: `ext/SellkeJumpProcessesExt.jl:285` (vs `src/problem.jl:797-798`)
- **Trigger / Counterexample**: Passing `save_transmission_tree = true` to `solve(jprob, ...)` through the JumpProcesses extension prints `"use SellkeIndividual(), SellkeHybrid(), SellkeNetwork(), or SellkeDiscrete()"`, even though `src/problem.jl:797-798` explicitly throws `ArgumentError("`save_transmission_tree = true` is not yet supported on `SellkeHybrid`...")`.
- **Root Cause**: `bb21fd7` added `SellkeHybrid()` to the suggestion string at `ext/SellkeJumpProcessesExt.jl:285` by mistake.
- **Surgical Fix**: Remove `SellkeHybrid(), ` from the error message at `ext/SellkeJumpProcessesExt.jl:285`.

---

## Slice B File-by-File Status

| # | File | Status | Findings |
|---|---|---|---|
| 1 | `src/adapter.jl` | Issues found | `G21-L3` |
| 2 | `src/classify.jl` | **CLEAN** | — |
| 3 | `src/contact.jl` | **CLEAN** | — |
| 4 | `src/dsl.jl` | Issues found | `G21-H4` |
| 5 | `src/interventions.jl` | Issues found | `G21-M5` |
| 6 | `src/metadata.jl` | **CLEAN** | — |
| 7 | `src/problem.jl` | Issues found | `G21-L2`, `G21-L3` |
| 8 | `src/stratify.jl` | **CLEAN** | — |
| 9 | `src/solvers/discrete.jl` | Issues found | `G21-M1`, `G21-M2` |
| 10 | `src/solvers/final_size.jl` | Issues found | `G21-H3` |
| 11 | `src/solvers/hybrid.jl` | Issues found | `G21-H5`, `G21-M3`, `G21-M4` |
| 12 | `src/solvers/individual.jl` | Issues found | `G21-H5` |
| 13 | `src/solvers/network.jl` | Issues found | `G21-M8` |
| 14 | `src/solvers/order_stat.jl` | Issues found | `G21-H5` |
| 15 | `src/solvers/rtc.jl` | Issues found | `G21-L2` |

---

## Performance Notes (Non-Bug)

- `src/solvers/hybrid.jl:2775`: `QuadratureInversion` allocates a new `Float64[bp for bp in inv_alg.breakpoints if t < bp < t_limit]` vector on every outer loop iteration even when `inv_alg.breakpoints` is empty; gating with `isempty(inv_alg.breakpoints)` avoids the per-step allocation.
- `src/solvers/hybrid.jl:947, 1007`: Under `CHVInversion` with `has_thresh == true` (so `use_pools == true`), `:transfer` / `:add` `StatePulse`s into a non-threshold, non-`track_active_list` driven class still call `_insert_reentrant!` even though that pool is never popped on driven events.
- `src/solvers/hybrid.jl:2838`: `mid = 0.5 * (lo + hi)` can be written `lo + 0.5 * (hi - lo)` to avoid overflow if `lo, hi > 0.9e308`.
