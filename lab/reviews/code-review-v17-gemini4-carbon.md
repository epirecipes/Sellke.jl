# Round 17 Adversarial Correctness Audit — `Sellke.jl` (`HEAD e8e64b1`)

## Critical

None

---

## High

### H1. Round 16 regression: `_carry_cured_chronic_dwell` leaves cured chronic occupants permanently immortal (`Inf`) when `a >= maximum(d_new)` or when `ccdf(d_new, a)` underflows to `0.0`
- **Location**: `src/solvers/hybrid.jl:3736-3775` (called from `_reactivate_or_carry_absorbing_occ!` at `src/solvers/hybrid.jl:3856` and `src/solvers/hybrid.jl:3903`).
- **Concrete trigger**:
  1. Model with `I --> R` having `d_old = Dirac(Inf)` (or `DiscreteNonParametric([1.0, Inf], [0.5, 0.5])`), initial `I(0) = 5`, and `ScheduledIntervention(3.0, :p => ...; carry_autonomous = true)` switching `I --> R` to `d_new = Dirac(2.0)` or `Uniform(0.0, 2.0)` or `DiscreteNonParametric([1.0, 2.0], [0.5, 0.5])` at age `a = 3.0 >= maximum(d_new)`.
  2. Same chronic `d_old = Dirac(Inf)` cured at `t = 800.0` (`a = 800.0`) to `d_new = Exponential(1.0)` (where `_safe_ccdf(Exponential(1.0), 800.0) == 0.0` due to `Float64` underflow, while `_safe_logccdf(Exponential(1.0), 800.0) == -800.0` is finite).
- **Incorrect vs. expected behavior**:
  - **Incorrect**: Line `3741` executes `(s_old_a > 0.0 && s_new_a > 0.0) || return Inf`. In both triggers `s_new_a == 0.0`, so `_carry_cured_chronic_dwell` returns `Inf` and every cured occupant remains stuck in `absorbing_occ` forever.
  - **Expected**:
    - When `a >= maximum(d_new)` and `_prob_at_inf(d_new) == 0.0`, the conditional survival CDF is already exhausted at age `a`, so the cured occupant must exit immediately (residual `0.0`).
    - When `_safe_ccdf(d_new, a)` underflows to `0.0` but `lc_new_a = _safe_logccdf(d_new, a)` is finite (and `p_inf_new == 0.0`), the mapping must work in log-survival space: `target_lc = lc_new_a + log(v_surv)`, `τ_tot = _inv_logccdf_safe(d_new, target_lc)`, returning `max(0.0, τ_tot - a)`.
- **Minimal fix sketch**:
  ```julia
  p_inf_old = _prob_at_inf(d_old); p_inf_new = _prob_at_inf(d_new)
  lc_old_a = _safe_logccdf(d_old, a); lc_new_a = _safe_logccdf(d_new, a)
  s_old_a = isfinite(lc_old_a) ? exp(lc_old_a) : 0.0
  # q_old = P(D_old = Inf | D_old > a) in log-space if needed
  q_old = p_inf_old <= 0.0 ? 0.0 : (isfinite(lc_old_a) ? clamp(exp(log(p_inf_old) - lc_old_a), 0.0, 1.0) : 1.0)
  q_old <= 0.0 && return Inf
  if !isfinite(lc_new_a)
      return p_inf_new > 0.0 ? Inf : 0.0  # past finite upper bound of d_new -> exit immediately
  end
  q_new = p_inf_new <= 0.0 ? 0.0 : clamp(exp(log(p_inf_new) - lc_new_a), 0.0, 1.0)
  u_c = draw_uniform(noise, LANE_CARRY, eid, salt, iv_seq)
  v_surv = u_c * q_old
  v_surv <= q_new && return Inf
  # Handle DiscreteNonParametric using finite atoms > a, otherwise:
  target_lc = lc_new_a + log(v_surv)
  τ_tot = _inv_logccdf_safe(d_new, target_lc)
  return isfinite(τ_tot) ? max(0.0, τ_tot - a) : Inf
  ```

---

### H2. Round 16 regression: `SellkeHybrid` and `SellkeDiscrete` skip tracking pruned-driven founders in `absorbing_occ`, silently breaking `ScheduledIntervention` reactivation of autonomous exits
- **Location**: `src/solvers/hybrid.jl:4295-4300` and `src/solvers/discrete.jl:1978-1999`.
- **Concrete trigger**: Model with driven reaction `β, S + I --> 2I` (with `β = 0.0` untouched by interventions, so Pass-2 prunes it and `S` is placed in `active_auto`) AND autonomous exit `μ, S --> R` (with `μ = 0.0` initially, turned on at `t = 5.0` by `ScheduledIntervention(5.0, :μ => 1.0; carry_autonomous = true)`), with `u0 = [:S => 10, :I => 1, :R => 0]`.
- **Incorrect vs. expected behavior**:
  - **Incorrect**: Because `S in struct_driven_set` and at `t0` `auto_exits_vec[S].policy === :absorbing`, `_should_skip_pruned_driven_founder(...)` returns `true` and `continue` skips populating `absorbing_occ[S]` (even though `track_absorbing[S] == true`). At `t = 5.0`, `_reactivate_or_carry_absorbing_occ!` sees `absorbing_occ[S]` empty, so **0 of the 10 `S` founders ever exit** via `μ, S --> R`. (In `discrete.jl:1982-1997`, tree nodes are created for pruned-driven founders without populating `absorbing_occ[u_idx]`, so `StatePulse(:transfer, ...)` also cannot match/remove them from `tree`.)
  - **Expected**: All 10 `S` founders must be tracked in `absorbing_occ[S]` whenever `track_absorbing[u_idx]` is true and `!isempty(ivs)`, so interventions (reactivation or transfer pulses) act on them accurately while preserving founder RNG stream parity (`founder_seq` unchanged).
- **Minimal fix sketch**: Inside the `if _should_skip_pruned_driven_founder(...)` block in both `hybrid.jl:4298` and `discrete.jl:1981`, before `continue`, if `track_absorbing[u_idx] && !isempty(ivs)`, populate `absorbing_occ[u_idx]` with `(pack_entity_id(s_cls, occ_idx), 1.0, t0, 0.0, 1, 1)` for `occ_idx in 1:u0[u_idx]` (where `s_cls = something(findfirst(==(u_idx), sc.driven), 1)`).

---

### H3. Round 16 incomplete fix: ForwardDiff `Dual` crashes with `InexactError` and returns wrong derivative at `efficacy = 1.0` in `src/laplace.jl`
- **Location**: `src/laplace.jl:321-326`, `376-380`, `445-449`, `614-623`, `654-678`, `738-772`.
- **Concrete trigger**:
  1. `ForwardDiff.derivative(v -> effective_hazard(LeakyVaccine(v, 0.5), 1.0), 0.3)` (and `AllOrNothingVaccine`, `remaining_susceptibility_var` for both).
  2. `ForwardDiff.derivative(e -> survival_laplace(LeakyVaccine(0.5, e), 1.0), 1.0)` (also `ForwardDiff.derivative(v -> survival_laplace(LeakyVaccine(v, 1.0), 1.0), 0.5)`).
  3. `ForwardDiff.derivative(ma -> effective_hazard(InverseGaussianFrailty(1.0; mean_a = ma), 0.0), 2.0)` (and `survival_laplace_deriv`, `_survival_laplace_d2`, `remaining_susceptibility_var` at `H = 0.0::Float64`).
- **Incorrect vs. expected behavior**:
  - **Incorrect**:
    - Lines `656-657, 669, 750-751, 763` explicitly cast `Float64(m.coverage)` / `Float64(m.efficacy)`, throwing `InexactError` when differentiating w.r.t. vaccine parameters.
    - Line `324` checks `av == zero(av)` (which is `true` for `Dual(0.0, -1.0)` at `efficacy = 1.0`) and returns `convert(typeof(Hf), m.coverage)`, dropping the derivative of `exp(-av * Hf)` (returns `0.0` instead of `0.5` w.r.t. `efficacy`, and throws `InexactError` when `m.coverage` is `Dual` and `H::Float64`).
    - Lines `379, 448, 617, 741` check `Hf == zero(Hf) && Hf isa AbstractFloat` and execute `convert(typeof(Hf), m.mean_a)` / `convert(typeof(Hf), m.σ2)`, which attempts to convert `Dual` to `Float64` and throws `InexactError`.
  - **Expected**: Exact finite ForwardDiff primal and derivative values for all parameter-bearing `AbstractSusceptibilityMap` types at all valid parameter values and `H >= 0`.
- **Minimal fix sketch**:
  - In `effective_hazard` / `remaining_susceptibility_var` for `LeakyVaccine` and `AllOrNothingVaccine`, remove `Float64(...)` casts; promote `T = promote_type(typeof(Hf), typeof(m.coverage), typeof(m.efficacy))`, use `_primal_f64(c)` / `_primal_f64(p0)` for branch guards, and evaluate `log(c) - av * Hf` directly unless `isinf(_primal_f64(Hf)) && _primal_f64(av) == 0.0`.
  - In `survival_laplace(m::LeakyVaccine, H)` (`line 324`), only short-circuit `av == 0` when `isinf(_primal_f64(Hf))` (otherwise `m.coverage * exp(-av * Hf)` is exact and AD-safe), and promote to `promote_type(typeof(Hf), typeof(m.coverage), typeof(m.efficacy))`.
  - In `InverseGaussianFrailty` (`lines 379, 448, 617, 741`), convert to `T = promote_type(typeof(Hf), typeof(m.mean_a), typeof(m.σ2))` instead of `typeof(Hf)`.

---

### H4. Round 16 regression: `retrospective_counterfactual` falsely rejects valid `carry_autonomous = true` parameter shifts whenever any unrelated `carry_autonomous = false` intervention occurred before `t_intervene`
- **Location**: `src/sensitivity.jl:721-763` (compounded by `src/interventions.jl:558-566`).
- **Concrete trigger**: SIR model with `ScheduledIntervention(5.0, [:γ => 0.5]; carry_autonomous = true)` and an unrelated lockdown `ScheduledIntervention(10.0, [:β => 0.2]; carry_autonomous = false)` (or `InterventionProgram([scale_param(:γ, 2.0; during = (5.0, 40.0), carry_autonomous = true), scale_param(:β, 0.5; during = (10.0, 30.0))])`), followed by `retrospective_counterfactual(prob, obs_sol, alt_ivs; t_intervene = 15.0)` while `I(15.0) > 0`.
- **Incorrect vs. expected behavior**:
  - **Incorrect**: The `:β` shift at `t = 10.0` sets `has_noncarry_pre_update = true` (and in `compile_interventions`, `interventions.jl:558-566` also re-emits unchanged parameters as `carry_autonomous = false`). Lines `738-762` then compare `auto_base` (with initial `γ`) against `auto_final` (with carried `γ = 0.5`), observe `!_auto_specs_equal(s_ep, s_fin)`, and throw `ArgumentError("... after a pre-t_intervene carry_autonomous = false parameter shift; use carry_autonomous = true ...")` even though `:γ` **was** shifted with `carry_autonomous = true`.
  - **Expected**: Only flag a compartment `sp_i` as mixed-epoch if a `!iv.carry_autonomous` intervention actually changed `sp_i`'s `CompiledAutonomousExit` without a subsequent `carry_autonomous = true` unification before `t_intervene`.
- **Minimal fix sketch**: In `src/sensitivity.jl:732-763`, track per-species `is_mixed = falses(length(ad_chk.species))` and `auto_prev = auto_base` across pre-`t_int` interventions:
  - When `iv.carry_autonomous == true`, set `is_mixed[sp_i] = false` for compartments carried into the unified new epoch.
  - When `iv.carry_autonomous == false`, set `is_mixed[sp_i] = true` only if `!_auto_specs_equal(s_prev, s_cur)` (with both non-absorbing or transitioning out of absorbing).
  - Throw only for `sp_i` with `u_int[sp_i] > 0 && is_mixed[sp_i]`.

---

### H5. `sample_conditional_residual` ignores `inclusive = true` on continuous distributions with point atoms (e.g., `Censored`), crashing `SellkeHybrid` mid-flight carry with `DomainError`
- **Location**: `src/distributions.jl:1645-1854` (specifically `src/distributions.jl:1801-1820`), invoked with `inclusive = true` from `src/solvers/hybrid.jl:3603` and `3700`.
- **Concrete trigger**:
  1. Direct call: `sample_conditional_residual(noise, censored(Exponential(2.0), 1.0, 5.0), 5.0, LANE_CARRY, UInt64(1), 1, 1; inclusive = true)` or at `age = 1.0, inclusive = true`.
  2. Competing autonomous exits where clock 1 is `Dirac(5.0)` and clock 2 is `censored(Exponential(2.0), 1.0, 5.0)` carried mid-flight under `carry_autonomous = true` when clock 1 won at `τ_old_exact = 5.0` (`loser_inclusive = true`).
- **Incorrect vs. expected behavior**:
  - **Incorrect**: Because `Censored{Exponential, Continuous}` is a `ContinuousUnivariateDistribution` (not `DiscreteUnivariateDistribution`), line `1801` skips the `inclusive` atom check, computes `lc_age = _safe_logccdf(d, 5.0) == -Inf`, and throws `DomainError(5.0, "P(D >= 5.0) = 0")` despite `P(D >= 5.0) = exp(-2.5) > 0`. At `age = 1.0, inclusive = true`, it ignores the lower atom `P(D == 1.0) = 1 - exp(-0.5)` and never returns residual `0.0`. The same applies to degenerate `LocationScale(5.0, 0.0, Exponential(1.0))` at `age = 5.0`.
  - **Expected**: When `inclusive == true` and `_dist_has_atoms(d)`, compute `p_eq = _atom_prob_comp(d, age)` and `lc_gt = _safe_logccdf(d, age)`; if `p_eq > 0.0`, return `0.0` with probability `p_eq / (p_eq + exp(lc_gt))` (or `1.0` when `!isfinite(lc_gt)`), and otherwise sample `D - age | D > age`.
- **Minimal fix sketch**: Replace the `d isa DiscreteUnivariateDistribution` guard at `src/distributions.jl:1801` with `_dist_has_atoms(d)` using `_atom_prob_comp(d, age)` and log-domain `logaddexp(log(p_eq), lc_gt)` to compute `p_zero = exp(log(p_eq) - log_surv_ge)` cleanly even in deep tails.

---

### H6. Non-integer discrete wrapper distributions are forced onto an integer-only grid in `sample_conditional_residual` and `_prior_interval_mass_and_sample`, and `LocationScale` with negative sub-support throws `DomainError`
- **Location**: `src/distributions.jl:1788-1800`, `1823-1845`; `src/solvers/final_size.jl:1190-1237`.
- **Concrete trigger**:
  1. `sample_conditional_residual(noise, censored(DiscreteNonParametric([0.5, 1.5, 2.5], [0.3, 0.4, 0.3]), 0.5, 2.0), 0.0, LANE_DWELL, UInt64(1), 1, 1)` (or `censored(Poisson(3.0), 0.5, 5.5)`).
  2. `_prior_interval_mass_and_sample(truncated(DiscreteNonParametric([0.5, 1.5, 2.5], [0.3, 0.4, 0.3]), 0.5, 2.5), 0.2, 0.8, 0.5)` (triggered by `SellkeFinalSize` / `final_size` with a truncated/censored non-integer `DiscreteNonParametric` susceptibility prior).
  3. `sample_conditional_residual(noise, LocationScale(10.0, 1.0, DiscreteUniform(-5, 5)), 8.0, LANE_DWELL, UInt64(1), 1, 1)` (valid non-negative support `[5, 15]`, `age = 8.0`).
- **Incorrect vs. expected behavior**:
  - **Incorrect**:
    - Trigger 1 falls into `d isa DiscreteUnivariateDistribution` (`distributions.jl:1823`), computes `k_min = floor(0.0) + 1.0 = 1.0` and `round(q)`, returning integer values `{1.0, 2.0}` not in `{0.5, 1.5, 2.0}` (and for `censored(Poisson(3.0), 0.5, 5.5)`, rounds upper atom `5.5` up to `6.0 > maximum(d)`).
    - Trigger 2 falls into `prior isa DiscreteUnivariateDistribution` (`final_size.jl:1190`), computes `k_lo_f = ceil(0.2) = 1.0`, `k_hi_f = floor(0.8) = 0.0`, and returns `(0.0, NaN)` instead of `(0.3, 0.5)`.
    - Trigger 3 computes `age_sub = (8.0 - 10.0) / 1.0 = -2.0` (`distributions.jl:1792`) and recurses into `sample_conditional_residual`, immediately throwing `DomainError(-2.0, "Initial age must be non-negative.")` at line `1648`.
  - **Expected**: Unwrap `Censored`, `Truncated`, and `MixtureModel` (or use `Distributions.quantile` without `round` for non-integer-supported discrete wrappers, and handle `Censored`/`Truncated` explicitly in `_prior_interval_mass_and_sample`); for `LocationScale` with `age_sub < minimum(d.ρ)`, sample unconditionally from `d.ρ` (or allow internal negative `age_sub` when recursing inside `LocationScale` with `age >= 0`).
- **Minimal fix sketch**:
  - Add `Censored` and `Truncated` explicit branches in `sample_conditional_residual` and `_prior_interval_mass_and_sample` (recursing onto `d.untruncated` clamped to `[lo, hi]`), and in `sample_conditional_residual`'s `LocationScale` branch (`distributions.jl:1788`), handle `age_sub < Distributions.minimum(d.ρ)` by drawing unconditionally from `d.ρ` and returning `max(0.0, μ + σ * x - age)` (or pass an internal `_allow_neg_age = true` flag).

---

### H7. `SellkeRTC`, `SellkePDMPExt`, and `SellkeChainBinomial` (`_chain_binomial_step!`) omit substrate/catalyst enablement checks before evaluating propensities, crashing with `NaN` or violating stoichiometry
- **Location**: `src/solvers/rtc.jl:199-219`, `ext/SellkePDMPExt.jl:108-128`, `src/convert.jl:1993-2110` (and `ext/SellkeJumpProcessesExt.jl:121` for `only_use_rate = true` with `ContinuousFlow`).
- **Concrete trigger**:
  1. Frequency-dependent model `β / (S + I), S + I --> 2I; γ, I --> R` reaching `S == 0 && I == 0` (or `β / (I + E), S + I --> 2I` at `S > 0, I == 0, E == 0`), solved with `SellkeRTC()`, `to_pdmp_problem(...)`, or `SellkeChainBinomial()`.
  2. `only_use_rate = true` reaction `k * X, 2X --> Y` (or catalyzed reaction with `0/0` when catalyst count is 0) at `X == 1`.
- **Incorrect vs. expected behavior**:
  - **Incorrect**: Propensities are evaluated unconditionally without `_is_rx_enabled(rx, u)`. At `0/0`, `rates[j] == NaN`: `rtc.jl:206` throws `"Invalid propensity NaN"`; `SellkePDMPExt.jl:118` computes `max(0.0, NaN) == NaN` poisoning total jump rate `tot`; `_chain_binomial_step!` (`convert.jl:2008`) computes `max(0.0, NaN) == NaN` and crashes inside `Binomial(us, NaN)`. For `only_use_rate = true` below substrate stoichiometry, `rtc.jl` fires and errors on negative stoichiometry while `SellkePDMPExt` / `SellkeJumpProcessesExt` (`ContinuousFlow` path) drive counts negative.
  - **Expected**: Any reaction with `u[si] < st` for any `(si, st) in rx.substrates` must have propensity forced to `0.0` before `NaN` validation / `max(0.0, ...)` / firing.
- **Minimal fix sketch**: Guard propensity usage with `_is_rx_enabled(rx, u)` (returning `0.0` immediately when any substrate/catalyst `u[si] < st`) in `rtc.jl:203`, `SellkePDMPExt.jl:115`, `convert.jl:2008, 2059, 2105`, and `SellkeJumpProcessesExt.jl:121`.

---

### H8. `SellkeHybrid` and `SellkeDiscrete` fail to re-check `active_report.level` after reclassifying with `alg.interventions`, silently dropping `:general_rtc` reactions activated from zero
- **Location**: `src/solvers/hybrid.jl:4109` vs `4149-4152`; `src/solvers/discrete.jl:1793` vs `1836-1839`.
- **Concrete trigger**: Model containing `k, 2A --> B` (`:general_rtc`) and `γ, A --> R` constructed with `prob = SellkeProblem(rn, [:A => 10, :B => 0, :R => 0], (0.0, 10.0), [:k => 0.0, :γ => 0.1])` (no problem-level `interventions`, so `k = 0.0` prunes `2A --> B` and `prob.report.level === :trajectory`), then solved with `solve(prob, SellkeHybrid(interventions = [ScheduledIntervention(2.0, :k => 1.0)]))` or `solve(prob, SellkeDiscrete(dt = 1.0, interventions = [ScheduledIntervention(2.0, :k => 1.0)]))`.
- **Incorrect vs. expected behavior**:
  - **Incorrect**: Both solvers check `report.level === :rtc || report.level === :unsupported` **before** calling `_get_cached_iv_epoch_report(report, ..., iv_touched_params)`. The resulting `active_report` has `active_report.level === :rtc` (or `:unsupported` under `:labelled`/`:coupled`), which is never checked. `_build_driven_plan(active_report, ...)` ignores reactions with `reaction_sources[r] === nothing && reaction_kinds[r] === :general_rtc`, so `2A --> B` is **silently dropped** and never fires.
  - **Expected**: Throw `ArgumentError` immediately after computing `active_report` whenever `active_report.level === :rtc || active_report.level === :unsupported`.
- **Minimal fix sketch**: Re-run the `if active_report.level === :rtc || active_report.level === :unsupported; throw(ArgumentError(...)); end` check immediately after line `4152` in `src/solvers/hybrid.jl` and line `1839` in `src/solvers/discrete.jl`.

---

## Medium

### M1. `dwell_laplace` drops non-integer atoms on `Censored` discrete distributions with integer endpoints
- **Location**: `src/laplace.jl:1648-1658`.
- **Concrete trigger**: `dwell_laplace(censored(DiscreteNonParametric([0.0, 1.5, 3.0], [0.2, 0.5, 0.3]), 0.0, 2.0), 1.0)` (or `censored(LocationScale(0.0, 0.5, Binomial(4, 0.5)), 0.0, 2.0)`).
- **Incorrect vs. expected behavior**:
  - **Incorrect**: `_dwell_laplace_generic` checks `d isa DiscreteUnivariateDistribution && !(d isa Truncated) && !(d isa MixtureModel)` and integer `lo_d = 0.0`, `hi_d = 2.0`, then sums `pdf(d, k) * exp(-s * k)` only over integers `k ∈ 0:2`, completely dropping the `0.5` mass at `1.5` (returns `0.2 + 0.3 * exp(-2)` instead of `0.2 + 0.5 * exp(-1.5) + 0.3 * exp(-2)`).
  - **Expected**: Evaluate `Censored` explicitly using `d.untruncated` (plus boundary point masses at `d.lower` and `d.upper`), preserving all non-integer support points.
- **Minimal fix sketch**: Add an explicit `elseif d isa Distributions.Censored` branch in `dwell_laplace` (before `_dwell_laplace_generic`), handling `d.untruncated` on `(lo, hi)` plus point masses `cdf(u, lo) * exp(-s * lo)` and `ccdf(u, hi) * exp(-s * hi)` (with discrete support enumeration when `u` is `DiscreteNonParametric` or `LocationScale`).

---

### M2. `dwell_laplace` returns `0.0 * Inf = NaN` for shifted or negative-scale `LocationScale`
- **Location**: `src/laplace.jl:1593-1597`.
- **Concrete trigger**: `dwell_laplace(LocationScale(1000.0, -1.0, Uniform(0.0, 1000.0)), 1.0)` or `dwell_laplace(LocationScale(-1000.0, 1.0, Uniform(1000.0, 1001.0)), 1.0)` (both supported on `[0, 1000]` / `[0, 1]`).
- **Incorrect vs. expected behavior**:
  - **Incorrect**: Evaluates `exp(-s * μ) * dwell_laplace(d.ρ, s * σ)`: in trigger 1, `exp(-1000.0)` underflows to `0.0` while `dwell_laplace(Uniform(0, 1000), -1.0)` overflows to `Inf`, giving `0.0 * Inf = NaN`; in trigger 2, `exp(1000.0) = Inf` while `dwell_laplace(Uniform(1000, 1001), 1.0) = 0.0`, giving `Inf * 0.0 = NaN`.
  - **Expected**: Exact finite Laplace transforms `(1 - exp(-1000)) / 1000 ≈ 0.001` and `1 - exp(-1) ≈ 0.63212`.
- **Minimal fix sketch**: Fall back to `_dwell_laplace_generic(d, s)` whenever `!isfinite(exp(-s * μ))` or `exp(-s * μ) == 0.0` or `σ < 0` with large `|s * μ|`, or compute in log-space for standard `d.ρ` (`Uniform`, `Exponential`, `Gamma`, `DiscreteNonParametric`).

---

### M3. `_safe_logccdf` and `_surv_inclusive_comp` mishandle `MixtureModel` tails and `Truncated` atoms
- **Location**: `src/distributions.jl:552-607`, `644-652` (and `src/volterra_limits.jl:109-130` for `_is_purely_discrete_dist` / `_has_discrete_atoms_dist`).
- **Concrete trigger**:
  1. `_safe_logccdf(MixtureModel([Exponential(1.0), Exponential(2.0)], [0.5, 0.5]), 1000.0)`.
  2. `_safe_logccdf(truncated(censored(Exponential(1.0), 1.0, 3.0), 1.0, 3.0), 1.0)` and `_surv_inclusive_comp(truncated(censored(Exponential(1.0), 1.0, 3.0), 1.0, 3.0), 1.0)`.
- **Incorrect vs. expected behavior**:
  - **Incorrect**:
    - `_safe_logccdf` has no `MixtureModel` branch and delegates to `Distributions.logccdf`, which computes `log(ccdf(d, 1000.0)) = log(0.0) = -Inf` instead of `-500.0 - log(2)`.
    - `_safe_logccdf` at line `562` returns `0.0` whenever `t <= lo` on `Truncated`, ignoring any point atom of `d.untruncated` at `t == lo` (where `P(D > lo | lo <= D <= hi) < 1`).
    - `_surv_inclusive_comp` (`lines 644-652`) lacks a `Distributions.Truncated` branch, dropping atoms on `truncated(censored(...))`. (Similarly, `volterra_limits.jl:109-130` misses `LocationScale(..., 0.0, ...)` in `_is_purely_discrete_dist` and `Truncated{Censored}` in `_has_discrete_atoms_dist`.)
  - **Expected**: Log-sum-exp over mixture components in `_safe_logccdf`; strict `< lo` check on `Truncated` when `d.untruncated` has an atom at `lo`; recursive `Truncated` handling in `_surv_inclusive_comp`.
- **Minimal fix sketch**: Add a `MixtureModel` log-sum-exp branch to `_safe_logccdf`; in the `Truncated` branch use `t < lo` (not `<=`) when `_atom_prob_comp(d.untruncated, lo) > 0`; add a `Distributions.Truncated` branch to `_surv_inclusive_comp` (and `_has_discrete_atoms_dist` / `_is_purely_discrete_dist` in `volterra_limits.jl`).

---

### M4. `loglikelihood_sellke_path` AD helpers return wrong values/gradients at `x = 0.0` on `Censored`/degenerate `LocationScale`, wrong `P(D = Inf)` on degenerate `LocationScale`, and ignore atoms on wrapped `Censored`
- **Location**: `src/diagnostics.jl:802-804`, `876-921`, `1295-1298`.
- **Concrete trigger**:
  1. `_logccdf_ad(censored(Normal(0.0, 1.0), 0.0, 5.0), 0.0)` (or `InitialHistory(:I => [0.0])` / competing tie at `τ == 0` in `loglikelihood_sellke_path`).
  2. `_logsurv_at_inf_ad(LocationScale(5.0, 0.0, Dirac(Inf)))`.
  3. `_logsurv_ge_ad(MixtureModel([censored(Exponential(1.0), 1.0, 3.0), Exponential(2.0)], [0.5, 0.5]), 3.0)`.
- **Incorrect vs. expected behavior**:
  - **Incorrect**:
    - `diagnostics.jl:802-804` short-circuits `x == 0.0 && d isa ContinuousUnivariateDistribution` to `0.0` *before* checking `Censored` / degenerate `LocationScale`, returning `0.0` instead of `log(0.5)` (and zero Dual derivative w.r.t. location/scale).
    - `diagnostics.jl:1295-1298` forwards `LocationScale` directly to `_logsurv_at_inf_ad(d.ρ)` without checking `d.σ > 0`, returning `0.0` (`P(D = Inf) = 1`) instead of `-Inf` for `LocationScale(5.0, 0.0, Dirac(Inf))` (which is identically `5.0`).
    - `diagnostics.jl:876-921` only unwraps `Censored` at top level in `_logsurv_ge_ad`, dropping point atoms inside continuous `MixtureModel`, `LocationScale`, or `Truncated` wrapping `Censored`.
  - **Expected**: Exact log-survival and Dual derivatives respecting lower atoms at `0.0`, `σ <= 0` in `_logsurv_at_inf_ad`, and recursive unwrapping of `MixtureModel`/`LocationScale`/`Truncated` in `_logsurv_ge_ad`.
- **Minimal fix sketch**: Guard line `802` with `!_dist_has_atoms(d)` (or move `Censored`/`LocationScale`/`MixtureModel`/`Truncated` branches above it); in `_logsurv_at_inf_ad(d::LocationScale)` check `d.σ > 0` (returning `isinf(d.μ) && d.μ > 0 ? zero(...) : -Inf` when `d.σ == 0`); add `MixtureModel`, `LocationScale`, and `Truncated` branches to `_logsurv_ge_ad`.

---

### M5. `_inv_dwell` returns `Inf` for far-tail `Truncated` continuous distributions
- **Location**: `src/noise.jl:234-245`.
- **Concrete trigger**: `draw_dwell(noise, truncated(Exponential(1.0), lower = 800.0), ...)` or `sample_conditional_residual(noise, truncated(Exponential(1.0), lower = 800.0), 0.0, ...)` (where `d.tp == ccdf(Exponential(1.0), 800.0) == 0.0` in `Float64`).
- **Incorrect vs. expected behavior**:
  - **Incorrect**: `_inv_dwell` falls through directly to `Distributions.quantile(d, u)`, which uses `d.tp == 0.0` and returns `Inf` (even though `_inv_logccdf_safe` in `src/distributions.jl` handles far-tail `Truncated` in log-space).
  - **Expected**: Exact truncated sample `800.0 + E` (`E ~ Exponential(1.0)`).
- **Minimal fix sketch**: In `_inv_dwell` (`src/noise.jl:234`), when `d isa Distributions.Truncated && !(d.untruncated isa DiscreteUnivariateDistribution)` and `Float64(d.tp) <= 1e-200`, delegate to `_inv_logccdf_safe(d, log1p(-u))` (or compute `target_lc` in log-survival space from `_safe_logccdf(d.untruncated, lo)` and `_safe_logccdf(d.untruncated, hi)`).

---

### M6. `_carry_event_heap` delays expired/zero-residual carried dwells by `+ dt` in `SellkeDiscrete`
- **Location**: `src/solvers/hybrid.jl:3625` and `3722`.
- **Concrete trigger**: `SellkeDiscrete(dt = 1.0)` with `I --> R` having `~ Dirac(10.0)` shifted at `t_iv = 5.0` via `ScheduledIntervention(5.0, :d => 2.0; carry_autonomous = true)` to `Dirac(2.0)` (or `Dirac(0.0)`), where `best_τ = a = 5.0` and `rem_new = max(0.0, best_τ - a) = 0.0`.
- **Incorrect vs. expected behavior**:
  - **Incorrect**: Lines `3625` and `3722` compute `t_iv + (rem_new == 0.0 ? dt : _quantize_dwell_to_grid(rem_new, dt, ...))`, artificially delaying an already-expired (`rem_new == 0.0`) dwell by a full step `dt` to `t_iv + dt` instead of exiting immediately at `t_iv` (inconsistent with `SellkeHybrid` where `t_new = t_iv`, and preventing `_drain_discrete_zero_exits!` at `discrete.jl:2218` from draining it).
  - **Expected**: Schedule `t_new = t_iv` when `rem_new == 0.0` (consistent with `_quantize_dwell_to_grid(0.0, dt, ...) == 0.0`), so `_drain_discrete_zero_exits!` drains expired occupants at `t_iv`.
- **Minimal fix sketch**: Replace `rem_new == 0.0 ? dt : _quantize_dwell_to_grid(rem_new, dt, ...)` with `_quantize_dwell_to_grid(rem_new, dt, ...)` at lines `3625` and `3722` (only keeping `+ dt` for positive `rem_new > 0.0`, which `_quantize_dwell_to_grid` already enforces).

---

### M7. `_compile_het_base_for_rx_list` omits the `!_is_driven_rx_infection` guard, applying `u_eff` instead of raw counts `u_counts` to non-infection driven reactions after interventions
- **Location**: `src/solvers/hybrid.jl:3959-4026` (compare `src/solvers/individual.jl:581`).
- **Concrete trigger**: Model with `[infectivity = Gamma(2.0, 0.5)]` (or `@infectivity` kernel) on `I`, a driven non-infection reaction on `S` referencing `I` (e.g., density-dependent vaccination or role-tagged `:vaccination` exit `ν * I / (S + I), S --> V`) AND a `ScheduledIntervention` that modifies parameters (triggering `_compile_het_base_for_rx_list` on the new epoch).
- **Incorrect vs. expected behavior**:
  - **Incorrect**: Unlike `_build_driven_plan` (`individual.jl:581`), `_compile_het_base_for_rx_list` never checks `_is_driven_rx_infection(sc, adapted, r_idx)`, so post-intervention epochs classify the non-infection reaction as `het_rx_mode[k] = c_sp` or `-2` and multiply by weighted infectivity `u_eff[I]` instead of raw count `u_counts[I]`.
  - **Expected**: Non-infection driven reactions must always use `het_rx_mode[k] = 0` and raw counts `u_counts`, identically before and after interventions.
- **Minimal fix sketch**: At the top of the `for (k, r_idx) in enumerate(driven_rx_list)` loop in `src/solvers/hybrid.jl:3959`, add:
  ```julia
  if !_is_driven_rx_infection(sc, adapted, r_idx)
      het_rx_mode[k] = 0
      het_base_exprs[k] = sc.per_capita_hazards[r_idx]
      continue
  end
  ```

---

### M8. `draw_correlated_traits` (`GaussianCopulaTraits`) does not clamp `v2 = _std_norm_cdf(z2)` away from `0.0`/`1.0`, yielding `Inf` infectivity loadings
- **Location**: `src/lowrank_epn.jl:469-471`.
- **Concrete trigger**: `GaussianCopulaTraits(Gamma(2, 0.5), Gamma(2, 0.5), 0.9)` when a draw produces `z2 > 8.3` (e.g., large `N` or skewed `u1` with high `ρ`), so `_std_norm_cdf(z2) == 1.0` in `Float64`.
- **Incorrect vs. expected behavior**:
  - **Incorrect**: Line `471` evaluates `Distributions.quantile(traits.inf_dist, 1.0) == Inf` (or `-Inf` at `0.0` if unbounded below), which causes `LowRankContact` in `simulate_correlated_traits` to throw `DomainError("Non-finite loadings")` and turns `emp_corr`/`emp_eab` into `NaN`.
  - **Expected**: Clamp `v2` identically to `u1`: `v2 = clamp(_std_norm_cdf(z2), 1e-15, 1.0 - 1e-15)` so `quantile(traits.inf_dist, v2)` is always finite.
- **Minimal fix sketch**: Change line `470` in `src/lowrank_epn.jl` to `v2 = clamp(_std_norm_cdf(z2), 1e-15, 1.0 - 1e-15)`.

---

### M9. Structured `SellkeDiscrete` (`Network`/`Households`), `simulate_waning`, and `simulate_lowrank` record the `t0` snapshot before draining `Dirac(0.0)` founder exits
- **Location**: `src/solvers/discrete.jl:2569-2578` vs `2595` (network), `3624-3633` vs `3648` (households); `src/waning.jl:418-429`; `src/lowrank_epn.jl:205-216`.
- **Concrete trigger**: Any model with `I --> R ~ Dirac(0.0)` (or zero-atom discrete dwell hitting `0.0`) and `I(0) > 0`, solved on `tspan = (0.0, 5.0)` or `tspan = (0.0, 0.0)` with structured `SellkeDiscrete`, `SellkeWaning()`, or `simulate_lowrank`.
- **Incorrect vs. expected behavior**:
  - **Incorrect**: `ts`/`us` records the pre-drain `u0` at `t0`; on `tspan = (0.0, 0.0)` the main loop never runs so zero-duration founder exits never drain at all; on `tspan = (0.0, 5.0)` `sol.u[1]` at `t0` shows stale pre-drain counts (and in `simulate_waning`/`simulate_lowrank` produces duplicate `t0` timestamps when `saveat === nothing`, or stale `saveat` values at `t0`). Inconsistent with well-mixed `SellkeDiscrete` (`discrete.jl:2159-2190`) and `SellkeIndividual`.
  - **Expected**: Drain all `t <= t0` zero-duration founder exits **before** recording the initial `t0` state (and any `save_grid <= t0` points).
- **Minimal fix sketch**: Move the `t0` zero-duration founder drain loop ahead of the initial `ts`/`us` push in all four solvers (`discrete.jl:2569`, `discrete.jl:3624`, `waning.jl:418`, `lowrank_epn.jl:205`).

---

## Low

### L1. Missing `MaxIters` stop guards after end-of-step zero-duration drains in `SellkeDiscrete`
- **Location**: `src/solvers/discrete.jl:1735-1750` (well-mixed), `3192-3193` (network), `4023-4024` (households).
- **Concrete trigger**: `SellkeDiscrete(dt = 1.0)` with `Dirac(0.0)` cascade and small `maxevents` reached during Step 5b `_drain_discrete_zero_exits!` at a step where a `ScheduledIntervention` is also due at `t_next` (well-mixed), or during the end-of-step zero-duration drain in network/households.
- **Incorrect vs. expected behavior**:
  - **Incorrect**: In well-mixed (`discrete.jl:1748`), `_drain_discrete_zero_exits!` sets `st.retcode = MaxIters`, but the loop does not check `st.retcode == MaxIters && return false` before `if st.iv_cursor <= length(ivs) ... return true`, so the outer loop still applies `_apply_due_ivs!` and runs another drain past `maxevents`. In structured network/households (`3192, 4023`), the end-of-step drain `while` loop never checks `n_events < maxevents`.
  - **Expected**: Stop immediately once `maxevents` is reached, returning `retcode = MaxIters` without applying further interventions or drains.
- **Minimal fix sketch**: Add `st.retcode == SciMLBase.ReturnCode.MaxIters && return false` right after `discrete.jl:1743`, and add `n_events < maxevents` (setting `retcode = MaxIters`) to the end-of-step drain loops at `discrete.jl:3192` and `4023`.

---

### L2. `_logpmf_negbin_mean_disp` overflows `y + ϕ` / `μ + ϕ` to `Inf` for extreme finite inputs (`~1e308`)
- **Location**: `src/observations.jl:535-557`.
- **Concrete trigger**: `_logpmf_negbin_mean_disp(1e308, 1e308, 1e308)` or `_logpmf_negbin_mean_disp(2000, 1e308, 1e308)` (or `loglik_observations` with huge `ϕ` and `μ`).
- **Incorrect vs. expected behavior**:
  - **Incorrect**: `μ + ϕ` and `y + ϕ` overflow to `Inf`. At `y = μ = ϕ = 1e308`, line `541` computes `Inf * 0.0 = NaN`; at `y = 2000, μ = ϕ = 1e308`, `log(ϕ / (μ + ϕ)) = log(0.0) = -Inf` instead of `-log(2)`.
  - **Expected**: Finite log-PMF computed without intermediate overflow.
- **Minimal fix sketch**: Normalize by `m = max(μ, ϕ)` (`log(ϕ / (μ + ϕ)) = log(ϕ / m) - log(μ / m + ϕ / m)` and `log(μ / (μ + ϕ)) = log(μ / m) - log(μ / m + ϕ / m)`), and evaluate `lgamma(y + ϕ) - lgamma(ϕ) - lgamma(y + 1)` via Stirling's difference when `y + ϕ` overflows `Float64`.

---

### L3. `SellkeNetwork` throws `ArgumentError` on valid zero-transmission models (`β = 0.0`)
- **Location**: `src/solvers/network.jl:82-85`.
- **Concrete trigger**: Standard SIR `SellkeProblem` with `[:β => 0.0, :γ => 0.5]` solved with `SellkeNetwork(contact = NetworkContact(...))`.
- **Incorrect vs. expected behavior**:
  - **Incorrect**: Pass-2 prunes `β, S + I --> 2I`, leaving `active_driven` empty; `_extract_network_infection_params` throws `ArgumentError("SellkeNetwork requires exactly 1 active driven (susceptible) compartment; got 0.")` instead of running pure autonomous recovery like `SellkeIndividual`/`SellkeDiscrete`.
  - **Expected**: When `active_driven` is empty but `length(sc.driven) == 1` (pruned due to `β = 0`), simulate autonomous exits with zero transmission hazard (`κ_vec = zeros`).
- **Minimal fix sketch**: In `_extract_network_infection_params`, fall back to `s_sp = sc.driven[1]` with zero `κ_vec` when `isempty(active_driven) && length(sc.driven) == 1`.

---

### L4. Incomplete interior-atom detection in `_make_bijection` and L1.7 `_dist_atom_prob_at`
- **Location**: `src/inference_ncp.jl:600-604`; `src/classify.jl:1213-1231`.
- **Concrete trigger**:
  1. `_make_bijection(MixtureModel([censored(Exponential(1.0), 0.5, 2.0), Uniform(0.0, 5.0)], [0.5, 0.5]))` (or `LocationScale(1.0, 1.0, censored(Exponential(1.0), 0.0, 2.0))`).
  2. L1.7 classification of a compartment with competing exits `d_1 = censored(Exponential(1.0), 1.0, 2.0)` and `d_2 = Dirac(1.0)`.
- **Incorrect vs. expected behavior**:
  - **Incorrect**: `_make_bijection` only checks top-level `Censored` or boundary atoms at `minimum(d)`/`maximum(d)`, silently accepting continuous mixtures/shifts with interior atoms where the smooth CDF bijection is non-invertible. In `classify.jl:1229`, `_dist_atom_prob_at` returns `0.0` for all `ContinuousUnivariateDistribution` including `Censored`, so `_competing_clock_can_win([d_1, d_2], 1)` falsely returns `false` despite `P(d_1 == 1.0) = 1 - exp(-1) > 0` winning ties against `d_2 = Dirac(1.0)`.
  - **Expected**: `_make_bijection` rejects any distribution with `_dist_has_atoms(d)`; `classify.jl` delegates `_dist_atom_prob_at` to `_atom_prob_comp(d, x)`.
- **Minimal fix sketch**: Replace the top-level `Censored`/boundary check in `src/inference_ncp.jl:600-604` with `_dist_has_atoms(d)`, and replace `_dist_atom_prob_at` in `src/classify.jl:1213-1231` with `_atom_prob_comp(d, x)`.

---

### L5. `waning_endemic_equilibrium` fails to bracket tiny `λ_star`, and `final_size_correlated_traits` omits input validation
- **Location**: `src/waning.jl:767-771`; `src/lowrank_epn.jl:518-527`.
- **Concrete trigger**:
  1. `waning_endemic_equilibrium(ExponentialWaning(1e-10), 1.000001, 1.0)` (where `R0_reinf > 1` so an endemic equilibrium exists, but `λ_star < 1e-15 * β`).
  2. `final_size_correlated_traits(traits, -1.0, 1.0, 100, 99, 1)` or `N = 0` or `S0 = -5`.
- **Incorrect vs. expected behavior**:
  - **Incorrect**: `waning_endemic_equilibrium` initializes `lo = 1e-15 * max(β, 1.0)` without shrinking `lo` when `g(lo) <= 0.0`, throwing `ArgumentError("Failed to bracket positive endemic equilibrium")` despite `R0_reinf > 1`. `final_size_correlated_traits` silently proceeds with negative `β`, `N <= 0`, or negative `S0`/`I0`, producing nonsensical or `NaN` results.
  - **Expected**: Halve/scale down `lo` (down to e.g. `1e-300`) when `g(lo) <= 0.0` before failing; validate `β >= 0`, `γ > 0`, `N > 0`, `S0 >= 0`, `I0 >= 0`, `S0 + I0 <= N` in `final_size_correlated_traits`.
- **Minimal fix sketch**: Add a geometric down-bracketing loop `while lo > 1e-300 && g(lo) <= 0.0; lo *= 1e-3; end` at `src/waning.jl:767`; add `ArgumentError` domain guards at `src/lowrank_epn.jl:520`.

---

## Performance Inefficiencies (Non-Bugs)

1. **Per-step heap allocation in `_eval_dual_het_entries!`** (`src/solvers/individual.jl:105`): Allocates a fresh `Vector{eltype(out)}(undef, length(e.dual_idxs))` on every hazard and ODE RHS evaluation in `SellkeIndividual`, `SellkeHybrid`, and `SellkeDiscrete` when dual-argument heterogeneity rewriting (`het_rx_mode == -2`) is active. Can be eliminated by storing a reusable buffer (or per-thread/Float64 buffer with fallback for Dual eltypes) on `_DualHetBaseEval`.
2. **Per-RHS heap allocations in `expand_erlang = true` / `ContinuousFlow` converters** (`ext/SellkePDMPExt.jl:97, 110`, `ext/SellkeJumpProcessesExt.jl:100, 126`, `src/convert.jl:1824, 1827, 1834`): Allocate fresh `xd_o`, `rates_local`, and `xd_cf_eff` vectors on every ODE RHS and jump rate evaluation. Can be eliminated for `Float64` states via preallocated scratch buffers (falling back to typed allocation only for AD `Dual` eltypes).
