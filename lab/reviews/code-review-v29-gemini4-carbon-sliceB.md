# Round 29 Adversarial Correctness Audit — Slice B + Shared Diff `f90db93`

**Commit audited:** `HEAD = f90db93` (`Fix all 27 confirmed bugs from Round 28 triangulated audit`)
**Scope:** Full shared regression diff (`git show f90db93 -- src ext`) + all 15 Slice B files.
**Verification note:** All findings below are mathematically and code-trace verified line-by-line against `HEAD = f90db93` (Julia executable is unavailable in this read-only sandbox; every counterexample is proven directly from the source code and IEEE 754 Float64 semantics).

---

## Executive Summary

**17 confirmed correctness bugs** (2 **Critical**, 8 **High**, 6 **Medium**, 1 **Low**), including **1 Critical regression** and **6 High / 1 Medium / 1 Low** bugs directly introduced by or missed as immediate siblings of `f90db93`.
**7 of 15 Slice B files are `CLEAN`** (`adapter.jl`, `contact.jl`, `dsl.jl`, `interventions.jl`, `metadata.jl`, `problem.jl`, `rtc.jl`).

---

## Findings

### Critical

#### [C1] `src/solvers/hybrid.jl:2511-2516, 2710-2734` — Regression in `f90db93`: `_step_chv!` passes `gh_exp = gh_exp_buf` to `_eval_hybrid_hazards!` but ignores `gh_exp_buf`, inflating underflowing hazards by `2^1100+`
- **Introduced in `f90db93`** (`_step_chv!` lines 2515, 2604, 2714).
- **Exact code:**
  - `src/solvers/hybrid.jl:1476-1483` (inside `_eval_hybrid_hazards!`):
    ```julia
    fval = _lr_me_to_f64(gv, ge)
    if isfinite(fval) && fval > 0.0
        gh[g_id] = fval
        gh_exp[g_id] = 0
    else
        gh[g_id] = gv
        gh_exp[g_id] = ge
    end
    ```
  - `src/solvers/hybrid.jl:2511-2516`:
    ```julia
    _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, t,
                          driven_h_eval, driven_het_base_eval, het_rx_mode, entry_eval,
                          cflow, groups, grp_rx_pos, has_driven_rxs, has_entries,
                          inf_dists, has_het_inf, kernel_vec, active_inf_pool, u_eff_exp;
                          h_exp = h_exp_buf, gh_exp = gh_exp_buf)
    λ0 = _total_hybrid_rate(u, groups, gh_tmp, er_tmp, pr)
    ```
  - `src/solvers/hybrid.jl:2710-2734`:
    ```julia
    _eval_hybrid_hazards!(gh_tmp, er_tmp, h_buf, h_alt_buf, u_counts, u_eff, u, xc, t_cross,
                          ...
                          h_exp = h_exp_buf, gh_exp = gh_exp_buf)
    λ_tot = _total_hybrid_rate(u, groups, gh_tmp, er_tmp, pr_eff)
    ...
    w = Float64(u[groups[g].src_sp]) * gh_tmp[g]
    ```
- **Failure trace / counterexample:**
  Consider a homogeneous-susceptibility SIR model with `[infectivity = Dirac(1e-320)]`, `β = 1e-20`, `γ = 1.0`, `u0 = [:S => 100, :I => 1, :R => 0]`, `tspan = (0.0, 10.0)`, solved with `SellkeHybrid(CHVInversion(; phantom_rate = 1.0))` (or with time-dependent `β(t)` activating dynamic `pr_eff > 0`).
  1. True per-capita infection hazard is `1e-20 * 1e-320 = 1e-340 ≈ 0.562 * 2^-1129`, so expected infections on `[0, 10]` is `~1e-337` (identically `0`).
  2. At line 2515, `_eval_hybrid_hazards!` computes `fval = _lr_me_to_f64(0.562, -1129) == 0.0`, so it writes the **unscaled mantissa `gh_tmp[1] ≈ 0.562`** and `gh_exp_buf[1] = -1129`.
  3. Line 2516 calls `_total_hybrid_rate`, which ignores `gh_exp_buf`, computing `λ0 = 1.0 + 100 * 0.562 = 57.2` (breaking the zero-rate fast path at line 2519 when `pr == 0` and mis-sizing `pr_eff` at line 2533).
  4. Inside the CHV ODE (`_CHVRHS`, line 1900), `gh_exp` is NOT passed, so the ODE sees `gh_tmp[1] = 0.0` and finishes the `chv_budget` via `pr_eff = 1.0` around `t_cross ~ 1.0`.
  5. At line 2714, `_eval_hybrid_hazards!` again writes `gh_tmp[1] ≈ 0.562, gh_exp_buf[1] = -1129`. Lines 2715 & 2727 ignore `gh_exp_buf`, computing `w = 100 * 0.562 = 56.2` and `λ_tot = 57.2`.
  6. CHV fires a `:driven` infection with probability **`56.2 / 57.2 = 98.25%`** instead of `1e-338`, triggering a catastrophic false epidemic! Symmetrically, an overflowing hazard (`gh_exp_buf[g] > 0`) is shrunk down to mantissa `∈ [0.5, 1.0)` during event selection at line 2727.

---

#### [C2] `src/solvers/final_size.jl:241-251` — `_fs_pressure_reaches_het` fails on `susceptibility = Dirac(Inf)` (`frexp(Inf)`) AND falsely fires on `e == 0.0` when `λ_v == 0.0`
- **Exact code (`src/solvers/final_size.jl:241-251`):**
  ```julia
  @inline function _fs_pressure_reaches_het(λ_v::Float64, λ_e::Int, α::Float64, e::Float64)::Bool
      α > 0.0 || return false
      e <= 0.0 && return true
      isinf(λ_v) && return true
      λ_v > 0.0 || return false
      mα, eα = frexp(α)
      mp, ep = frexp(mα * λ_v)
      e_lhs = eα + λ_e + ep
      me, ee = frexp(e)
      return e_lhs > ee || (e_lhs == ee && mp >= me)
  end
  ```
- **Failure trace / counterexamples (two distinct bugs in this function, affecting `final_size.jl:671, 694` and all callers in `discrete.jl:1771, 3183, 4235`):**
  1. **`susceptibility = Dirac(Inf)` (`α == Inf`):** Suppose an SIR model has `@species S(t) [susceptibility = Dirac(Inf)]`, `u0 = [:S => 10, :I => 1, :R => 0]`, `β = 0.1, γ = 2.0, N = 11`. Founder infectiousness produces positive cumulative pressure `Λ = 0.25` (`λ_v = 0.5, λ_e = -1`). For any susceptible drawing `e = 1.0` (`me = 0.5, ee = 1`):
     - `frexp(Inf)` returns `(Inf, 0)` (`mα = Inf, eα = 0`).
     - `frexp(Inf * 0.5)` returns `(Inf, 0)` (`mp = Inf, ep = 0`).
     - `e_lhs = 0 + (-1) + 0 = -1 < ee = 1`.
     - Line 250 evaluates `-1 > 1 || (-1 == 1 && Inf >= 0.5)` = **`false`**!
     - `final_size()` fails to infect `Dirac(Inf)` susceptibles whenever `λ_e < ee` (`Λ < e`, ~60%+ of draws), breaking total-outbreak law and pathwise parity with `SellkeIndividual`.
  2. **Zero-pressure firing (`[threshold = Dirac(0)]` with `I0 = 0`):** Line 243 (`e <= 0.0 && return true`) precedes line 245 (`λ_v > 0.0 || return false`). When `I0 = 0` (`Λ_val[a] == 0.0, Λ_exp[a] == 0`) and `S` has `[threshold = Dirac(0)]` (`e == 0.0` or `Q_next[a] == 0.0`), `final_size.jl:671` and `694` call `_fs_pressure_reaches_het(0.0, 0, α, 0.0)` which returns **`true`**, infecting ALL `S0` susceptibles (`Z = S0`) under zero infectives and zero pressure!

---

### High

#### [H1] `src/observations.jl:593-594, 598, 898` — Incomplete guard in `f90db93`: `NegativeBinomialReporting` ForwardDiff `Dual` produces `NaN` tangent when `log_μ` or `log_μ - log_ϕ ∈ (-750.0, -745.1332)`
- **Introduced/incomplete in `f90db93`** (`_logpmf_negbin_logmean` and `_loglik_from_base`).
- **Exact code:**
  - `src/observations.jl:593-594, 598`:
    ```julia
    neg_l1p = diff_lp >= 0 ? -(diff_l + log1p(exp(-diff_l))) : (diff_lp < -750.0 ? zero(T) : -log1p(exp(diff_l)))
    phi_neg_l1p = diff_lp < -36.0 ? (lμp < -750.0 ? zero(T) : -exp(lμ)) : (ϕf * neg_l1p)
    ...
    lμ_minus_sum = diff_lp >= 0 ? -log1p(exp(-diff_l)) : (diff_lp < -750.0 ? diff_l : (diff_l - log1p(exp(diff_l))))
    ```
  - `src/observations.jl:898`:
    ```julia
    elseif !(obs.background isa Union{AbstractFloat, Integer})
        log_prod + bg_T / max(_primal_val(prod_k), nextfloat(0.0))
    ```
- **Failure trace / counterexample:**
  In IEEE 754 Float64, `exp(x)` underflows to `0.0` at `x <= -1075 * ln(2) ≈ -745.1332191`, **not** `-750.0`.
  Take `ForwardDiff.derivative(bg -> observation_loglikelihood(NegativeBinomialReporting(1e-200, 1.0; background = bg), [1e-124], [1]), 0.0)`:
  1. `prod_k = 1e-200 * 1e-124 = 0.0`, `is_unf == true`.
  2. `log_prod = log(1e-200) + log(1e-124) = -746.03757 ∈ (-750.0, -745.1332)`.
  3. Line 898 computes `bg_T / nextfloat(0.0) = Dual(0.0, 1.0 / 2^-1074) = Dual(0.0, +Inf)`, so `log_μ = Dual(-746.03757, +Inf)` and `diff_l = Dual(-746.03757, +Inf)`.
  4. Neither `diff_lp < -750.0` nor `lμp < -750.0` triggers. `exp(Dual(-746.03757, +Inf))` evaluates `Dual(0.0, 0.0 * Inf) = Dual(0.0, NaN)` in lines 593, 594, and 598, returning **`NaN`** instead of `+Inf`.
  5. Also triggers on nonzero subnormal `prod_k`: `ρ = 1e-200, sig = [1e-120]` (`prod_k = 1e-320`, `1/prod_k = Inf`), `ϕ = 1e4`, `y = [1]` gives `diff_lp = -746.03757 ∈ (-750.0, -745.1332)` -> `NaN`. Similarly, the `diff_lp >= 0` branch has no upper guard (`diff_lp > 745.1332`) on `exp(-diff_l)`.

---

#### [H2] `src/laplace.jl:1452-1459` — New in `f90db93`: `remaining_susceptibility_var(MultiHitThreshold(Gamma(α, θ)), H)` returns `NaN` via `(+Inf) + (-Inf)` when `z = H / θ` underflows
- **Introduced in `f90db93`**.
- **Exact code (`src/laplace.jl:1452-1459`):**
  ```julia
  elseif zp == 0.0
      # Underflowed z = H / θ (H << θ): compute -h'(H) = -h(H)*(h(H) + (α-1)/H - 1/θ) in log space
      log_z = log(HT) - log(θT)
      log_h = (αT - one(T)) * log_z - log(θT) - SpecialFunctions.loggamma(αT)
      term_lin = -(αT - one(T)) * exp(log_h - log(HT))
      term_sq = -exp(convert(T, 2.0) * log_h)
      term_th = exp(log_h - log(θT))
      return convert(T, term_lin + term_sq + term_th)
  ```
- **Failure trace / counterexample:**
  `remaining_susceptibility_var(MultiHitThreshold(Gamma(0.1, 1e20)), 1e-310)`:
  1. `z = 1e-310 / 1e20 = 0.0` (underflows Float64), entering `elseif zp == 0.0`.
  2. `log_z = -759.853`, `log_h = (-0.9)(-759.853) - 46.052 - 2.253 = +635.563`.
  3. `log_h - log(H) = +1349.365 > 709.78` -> `term_lin = +0.9 * Inf = +Inf`.
  4. `2.0 * log_h = +1271.127 > 709.78` -> `term_sq = -Inf`.
  5. `term_lin + term_sq + term_th = (+Inf) + (-Inf) + 1.05e256 = NaN`!
  Analytically, `term_lin` dominates `|term_sq|` by `exp(115.08) ≈ 10^50` and the true variance `-h'(H)` is strictly `+Inf`.

---

#### [H3] `src/distributions.jl:797-803` — New in `f90db93`: `_safe_logcdf(Weibull(α, θ), t)` returns `-Inf` whenever `_safe_logccdf` underflows to `-0.0`
- **Introduced in `f90db93`**.
- **Exact code (`src/distributions.jl:797-803` and `1447-1453`):**
  ```julia
  elseif d isa Weibull
      t <= 0.0 && return -Inf
      isinf(t) && return 0.0
      lc = _safe_logccdf(d, t)
      isfinite(lc) || return 0.0
      lc == 0.0 && return -Inf
      return lc < -0.6931471805599453 ? log1p(-exp(lc)) : log(-expm1(lc))
  ```
  where `_safe_logccdf` returns `-exp(α * _log_ratio_near(t, θ))`.
- **Failure trace / counterexample:**
  `d = Weibull(2.0, 1e200)`, `t = 1.0`:
  1. `_safe_logccdf(d, 1.0)` computes `-exp(2.0 * (-460.517)) = -exp(-921.034) = -0.0 == 0.0`.
  2. Line 802 hits `lc == 0.0 && return -Inf`, returning **`-Inf`**.
  3. True `logcdf(Weibull(2.0, 1e200), 1.0) = log(1 - exp(-10^-400)) ≈ 2 * (log(1) - log(1e200)) = -921.034` (strictly finite!).
  4. Breaks left-tail conditioning, `Truncated(Weibull(...))`, `LocationScale(μ, -1.0, Weibull(...))` (via `_safe_logcdf_strict`), and `carry_conditional_residual` by reporting zero mass on positive-probability intervals.

---

#### [H4] `src/solvers/hybrid.jl:3554-3663` — New/modified in `f90db93`: simultaneous drain at `t == t_limit` fires `q_next == Λ[g]` driven events BEFORE simultaneous `t_iv == t` (`ScheduledIntervention`) or `t_auto == t` (`Dirac(0)` exits)
- **Exact code (`src/solvers/hybrid.jl:3265-3274, 3554-3625, 3962-3984`):**
  When `t_limit == t` (which occurs whenever `t_iv == t` or `t_auto == t`), `if t_limit > t` (line 3274) is skipped and `elseif use_pools` (line 3554) executes **before** the intervention pause (`t_iv <= ...`, line 3962) and autonomous event pop (`t_auto <= ...`, line 3968).
- **Failure trace / counterexamples:**
  1. **Intervention at `t = t0` (or `t = t_iv`) turning off transmission:** SIR with `@species S(t) [threshold = Dirac(0)]` (or `[susceptibility = Dirac(Inf)]`), `β = 1.0, u0 = [:S => 10, :I => 1, :R => 0]`, `ScheduledIntervention(0.0, [:β => 0.0])`. At `t = 0.0`, `t_iv == 0.0 == t`, so `t_limit == t`. Line 3554 runs BEFORE applying `β => 0.0`, sees `q_next == 0.0 <= Λ[1] == 0.0` and pre-intervention `gh_tmp[1] = 1.0 > 0.0`, and **infects all 10 susceptibles at `t = 0.0`** even though `β(t) ≡ 0` on `[0, t_end]`!
  2. **Zero-dwell founder `I --> R ~ Dirac(0)`:** At `t = 0.0`, `t_auto == 0.0 == t`, so `t_limit == t`. Line 3554 sees `q_next == 0.0 <= Λ[1] == 0.0` and pre-exit `gh_tmp[1] > 0.0`, infecting all `S0` susceptibles BEFORE the `Dirac(0)` founder exits `I` (despite `∫ I(t) dt = 0`)!

---

#### [H5] `src/solvers/hybrid.jl:3627-3636` — New in `f90db93`: `AnalyticInversion` probes PAST `t_end` when `t == t_end`, causing both false firing and missed tied drains at `t_end`
- **Exact code (`src/solvers/hybrid.jl:3627-3636`):**
  ```julia
  δ_probe = max(1e-12 * max(abs(t), 1.0), 16.0 * eps(max(abs(t), 1.0)))
  t_probe = (t < t_end) ? min(t_end, max(nextfloat(t), t + δ_probe)) : max(nextfloat(t), t + δ_probe)
  for g in cand_gids
      u[groups[g].src_sp] > 0 || continue
      h_pos = try
          Float64(inv_alg.cum_hazard_fn(u, g, t, t_probe)) > 0.0
      catch
          try Float64(inv_alg.cum_hazard_fn(u, g, prevfloat(t), t)) > 0.0 catch; false end
      end
  ```
- **Failure trace / counterexamples:**
  1. **False firing at `t == t_end`:** `tspan = (0.0, 1.0)`, `cum_hazard_fn(u, g, a, b) = 0.5 * (max(0.0, b - 1.0)^2 - max(0.0, a - 1.0)^2)` (hazard `h(t) = max(0, t - 1.0)`, identically `0` on `[0, 1]`, positive for `t > 1`), `S` with `[threshold = Dirac(0)]`. On `[0, 1]`, `tot_inc == 0.0`, reaching `t = 1.0 = t_end` with `Λ[1] = 0.0, q_next = 0.0`. At `t == t_end`, line 3628 sets `t_probe = 1.0 + 1e-12 > t_end`, line 3632 gets `0.5e-24 > 0.0`, and **fires ALL `S` agents at `t = t_end`** despite identically zero hazard on `[t0, t_end]`!
  2. **Missed tied drain at `t == t_end`:** `h(t) = t < 1.0 ? 1.0 : 0.0`, two agents with `q = 1.0` (`threshold = Dirac(1.0)`). The first fires at `t = 1.0` (`Λ = 1.0`). At `t == t_end`, line 3632 probes `[1.0, 1.0 + 1e-12]`, returning `0.0` (does NOT throw, so the `catch` fallback to `[prevfloat(t), t]` is dead when `cum_hazard_fn` is defined past `t_end`), failing to drain the second tied agent!

---

#### [H6] `src/solvers/discrete.jl:3568-3583` — Missed sibling of `f90db93` `Households` fix: `_simulate_discrete_network_graph` (`MultiLayer`) drains `gh` when global hazard is zero, crashing or firing under zero hazard
- **Exact code (`src/solvers/discrete.jl:3568-3583`):**
  ```julia
  # Pop all susceptibles whose total exposure reaches Q[i]
  while !isempty(gh)
      q_top, i_top = top_with_handle(gh)
      (q_top < Inf && q_top <= A_glob) || break
      if node_comp[i_top] != s_sp
          update!(gh, i_top, Inf)
          update!(ogh, i_top, Inf)
          continue
      end
      if _net_disc_reached(i_top, false)
          update!(gh, i_top, Inf)
          update!(ogh, i_top, Inf)
          push!(newly_infected, i_top)
      else
          update!(gh, i_top, nextfloat(A_glob))
      end
  end
  ```
- **Failure trace / counterexample:**
  `MultiLayer(ContactNetwork(...); global_weight = 0.5)` on SIR with `@species S(t) [susceptibility = Dirac(Inf)]`, `u0 = [:S => 5, :I => 0, :R => 0]` (or an infective with `[infectivity = Dirac(0.0)]`), solved with `SellkeDiscrete(1.0)`.
  1. `Q[i] = e / Inf = 0.0`, `A_glob = 0.0`, `λ_glob_v_cur = 0.0`.
  2. On step 1, `A_glob` stays `0.0`, `exposed_nodes` is empty, yet line 3568 unconditionally enters `while !isempty(gh)` because `q_top = 0.0 <= A_glob = 0.0`.
  3. `_net_disc_reached(i_top, false)` checks `0.0 + 0.0 >= 0.0` (`true`), pushing all 5 susceptibles into `newly_infected`!
  4. With `I0 = 0`, line 3763 **crashes with `ArgumentError("Internal error: failed to attribute an active infectious donor ...")`**. With an `I` node having `ι = 0.0`, line 3755 picks that zero-infectivity node as `donor_j` (checking only `κ_vec[c_j] > 0.0`), **silently infecting all 5 susceptibles under zero hazard**!

---

#### [H7] `src/solvers/discrete.jl:3178-3179, 4229-4230` — Underflowed `Q[i] = e / α == 0.0` bypasses mantissa-exponent check in `_net_disc_reached` and `_hh_disc_reached`
- **Exact code:**
  - `src/solvers/discrete.jl:3178-3184` and `4229-4236`.
- **Failure trace / counterexample:**
  `ContactNetwork`, `MultiLayer`, or `Households` under `SellkeDiscrete` with `susceptibility = Dirac(1e308)` (`α = 1e308`), a node drawing `e = 1e-20`, and tiny exposure `β = 1e-320` (or `β = 1e-200, ι = 1e-150`, true exposure `1e-350`):
  1. `Q[i] = 1e-20 / 1e308` underflows Float64 to `0.0`, which satisfies `isfinite(Q[i]) == true`!
  2. Both `_net_disc_reached` and `_hh_disc_reached` take the Float64 fast path `A_glob + A[i] >= 0.0` (always `true`!) instead of the mantissa-exponent branch `_fs_pressure_reaches_het`, infecting node `i` on step 1 even when true dose `α * A_true = 1e308 * 1e-350 = 1e-42 << e = 1e-20` (or even at `A_true == 0.0`)!

---

#### [H8] `src/solvers/individual.jl:1949` & `src/solvers/network.jl:888, 1634` — Zero-dwell founder `Dirac(0)` + zero-threshold / `Dirac(Inf)` susceptibility fires infections before founder exits (`∫ I(t) dt = 0`)
- **Exact code:**
  - `src/solvers/individual.jl:1949`: `if g_star != 0 && dt_drv <= dt_auto && dt_drv <= dt_ent`
  - `src/solvers/network.jl:888`: `if t_inf <= t_auto && i_star > 0`
  - `src/solvers/network.jl:1634-1635`: `if (dt_inact <= dt_auto && dt_inact <= dt_act && h_inact > 0) || (dt_act <= dt_auto && h_act > 0)`
- **Failure trace / counterexample:**
  SIR model with `I --> R ~ Dirac(0)` (founder exits at `t = 0.0`, so `∫ I(t) dt = 0` identically) and `S` having `[susceptibility = Dirac(Inf)]` or `[threshold = Dirac(0)]`, `u0 = [:S => 10, :I => 1, :R => 0]`, `β = 1.0`.
  All three `<=` checks (`0.0 <= 0.0`) let driven infections win BEFORE the `Dirac(0)` founder is popped from `I`, infecting ALL 10 susceptibles at `t = 0.0` under zero integrated force of infection — violating mathematical measure-zero semantics and pathwise parity with `final_size()` (`Z = 0`) and `SellkeDiscrete` (`Z = 0`).

---

### Medium

#### [M1] `src/solvers/hybrid.jl:3573, 3610, 3645` — New/modified in `f90db93`: `elseif !isempty(pool_g.overflow_heaps)` skips strictly crossed overflow agents when a regular agent has `q_next == Λ[g]`
- When a regular agent has `q_next == Λ[g]` while an overflow agent has `e_ov < acc_dose` and `h(t) == 0.0`, Pass 1 skips the `elseif !isempty(pool_g.overflow_heaps)` branch and Pass 2 skips because `gh_tmp[g] == 0.0`, dropping the strictly crossed overflow agent.

#### [M2] `src/solvers/discrete.jl:2985-3004` — Missed sibling of `f90db93` `:probability` tiny-`p` fix: `edge_step_hazard_me` underflows tiny edge probability to `0.0`
- Materializes `p_base` / `p_r` in Float64 before `-log1p(-p)`, losing `(pv, pe)` for `p < 5e-324` when paired with large `ι` or `α`.

#### [M3] `src/solvers/individual.jl:1029-1035, 1251-1255` — Underflowed `q = raw_draw / α == 0.0` is not placed in `overflow_heaps`, causing premature `t = 0` firing
- When `raw_draw > 0.0` and `α > 0.0` is finite (e.g., `1e308`) so `q = raw_draw / α` underflows to `0.0`, `isinf(q)` is false, putting `(0.0, ag)` into `group_heaps` instead of `overflow_heaps` (`q == 0.0 && raw_draw > 0.0 && isfinite(α)`).

#### [M4] `src/solvers/individual.jl:1849-1852` & `src/solvers/order_stat.jl:208-211` — Missing `if u[u_idx] > 0` guard in terminal severity update causes `0.0 * Inf = NaN` on wide finite `tspan`
- `tspan = (-1e308, 1e308)` gives `dt_rem = Inf` and `0.0 * Inf = NaN` for empty compartments.

#### [M5] `src/solvers/final_size.jl:1487, 1700, 2103-2135` — `_prior_interval_mass_and_sample` returns `(NaN, NaN)` for degenerate continuous `LocationScale(μ, 0.0, ρ)` and `LogNormal(μ, 0.0)`
- Uses raw `Distributions.cdf(prior, lo/hi)` instead of `_safe_cdf(prior, ...)`, producing `NaN` at the atom.

#### [M6] `src/classify.jl:1320-1379` — `_dist_support_lo`/`_dist_support_hi` returns `NaN` for `LocationScale(μ, 0.0, ρ)` with unbounded `ρ`, causing BOTH false L1.7 rejection and false Level-1 certification of infinite-severity cycles
- `maximum(LocationScale(2.0, 0.0, Exponential(1.0)))` returns `NaN`, breaking comparisons in `_competing_clock_can_win`.

#### [M7] `src/stratify.jl:265-272` — Symbolic `mixing` matrix containing independent variable `t` (or species) pushes `t` into `new_ps`
- `Symbolics.get_variables(v)` includes `adapted.iv` (`t`), which is pushed into `new_ps`.

---

### Low

#### [L1] `src/laplace.jl:481-486, 492-494` — `survival_laplace(MultiHitThreshold(Gamma/Weibull), Dual(0.0, 1.0))` drops the `-Inf` derivative at `H = 0` when `0 < α < 1`
- Returns `one(T)` (zero tangent) for all `α != 1.0` at `Hp == 0.0`, instead of only `α > 1.0`.

---

## File-by-File Verdict Table

| File / Diff | Verdict | Confirmed Findings |
|---|---|---|
| Shared diff `f90db93` (`src`, `ext`) | **BUGS FOUND** | **C1**, **H1**, **H2**, **H3**, **H4**, **H5**, **H6**, **M1**, **M2**, **L1** |
| `src/adapter.jl` | **CLEAN** | 0 |
| `src/classify.jl` | **BUGS FOUND** | **M6** |
| `src/contact.jl` | **CLEAN** | 0 |
| `src/dsl.jl` | **CLEAN** | 0 |
| `src/interventions.jl` | **CLEAN** | 0 |
| `src/metadata.jl` | **CLEAN** | 0 |
| `src/problem.jl` | **CLEAN** | 0 |
| `src/stratify.jl` | **BUGS FOUND** | **M7** |
| `src/solvers/discrete.jl` | **BUGS FOUND** | **H6**, **H7**, **M2** |
| `src/solvers/final_size.jl` | **BUGS FOUND** | **C2**, **M5** |
| `src/solvers/hybrid.jl` | **BUGS FOUND** | **C1**, **H4**, **H5**, **M1** |
| `src/solvers/individual.jl` | **BUGS FOUND** | **H8**, **M3**, **M4** |
| `src/solvers/network.jl` | **BUGS FOUND** | **H8** |
| `src/solvers/order_stat.jl` | **BUGS FOUND** | **M4** |
| `src/solvers/rtc.jl` | **CLEAN** | 0 |

---

## Non-Bug Performance / Hygiene Notes

1. `src/solvers/hybrid.jl:704-732` (`_apply_init_state_pulses!`) & `:5095`: unused helper + `n_ivs_applied` counting pre-`t0` pulse-only interventions.
2. `src/solvers/individual.jl:1919-1922`: overflow rebase of `Λ[g_id]` does not increment `rebase_count`.
