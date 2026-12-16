# Round 22 Correctness Audit Report — Slice A + Shared Diff (`ecac7af`)

## 1. Executive Summary

- **Commit Audited:** `HEAD = ecac7af` (`Fix all 47 confirmed bugs from Round 21 triangulated audit`)
- **Findings by Severity:**
  - **Critical:** 0
  - **High:** 8 (`G22-H1` – `G22-H8`)
  - **Medium:** 9 (`G22-M1` – `G22-M9`)
  - **Low:** 1 (`G22-L1`)
  - **Doc:** 0
  - **Total:** 18 verified correctness bugs
- **Round 21 (`ecac7af`) Regression Verdict:** **REGRESSIONS FOUND (4 direct regressions + 3 incomplete/broken new hunks).**
  - **Direct regressions introduced by `ecac7af`:**
    1. `G22-H1` (`src/dsl.jl:88-92`): `_safe_scaled_div` normalizes only `a` and not `b`, causing valid subnormal ratios like `_safe_scaled_div(1e-315, 1e-315, 0.0)` to overflow to `Inf` (previously returned `1.0`).
    2. `G22-H2` (`src/solvers/individual.jl:1402-1420`): replacing `h_max` with `b_max` in `use_l1_B` overflow scaling breaks multi-column `u_eff` overflow (e.g., `l1_B = [1.0, 1.0]`, `u_eff = [1e308, 1e308]`), yielding `group_h[a] = Inf` where pre-`ecac7af` succeeded cleanly.
    3. `G22-H3` (`src/volterra_limits.jl:155-195`): `_atom_fired_at_volterra` evaluates `MixtureModel` via `any_c(fired_1) && !any_c(fired_0)` instead of per-component interval firing, crashing with `ErrorException` when two mixture components share an atom `ta` that snaps differently across a grid boundary.
    4. `G22-M1` (`src/convert.jl:2440-2446`): `DiscreteProblem(prob; dt = 1.0, callback = nothing)` forwards `callback = nothing` in `kwargs...` after `callback = init_cb`, silently clobbering the new `init_cb` callback.
  - **Incomplete fixes / defects in `ecac7af` hunks:** `G22-H4` (`src/tree.jl:93-153`), `G22-H5` (`src/convert.jl:2556-2600`), `G22-M2` (`src/lowrank_epn.jl:751, 762`).

---

## 2. Detailed Findings

### High Severity

#### `G22-H1` — `_safe_scaled_div` normalizes `a` without normalizing `b`, causing `Inf` overflow on tiny/subnormal ratios (`ecac7af` Regression)
- **Location:** `src/dsl.jl:88-92`
- **Mechanism & Counterexample:**
  `ecac7af` added exponent normalization for `a` (`a_norm = _safe_ldexp_scale(convert(T, a), -ea)`), then divided directly by unnormalized `b`: `q = a_norm / convert(T, b)`.
  - Counterexample: `_safe_scaled_div(1e-315, 1e-315, 0.0)`.
    - Exact value: `(1e-315 / 1e-315) * exp(0.0) = 1.0` (pre-`ecac7af` returned `1.0`).
    - Current code: `ea = exponent(1e-315) = -1047`, `a_norm ≈ 1.66`, `q = 1.66 / 1e-315 = Inf`, `_safe_ldexp_scale(Inf, -1047) = Inf`.
  - Secondary precision loss: `_safe_scaled_div(1e308, 1.7e308, 0.0)` produces subnormal `q ≈ 6.5e-309`, losing ~20 bits of mantissa precision.
- **Surgical Fix Sketch:**
  Normalize both `a` and `b` so `q = a_norm / b_norm ∈ (0.5, 2.0)`.

#### `G22-H2` — `use_l1_B` overflow scaling in `_individual_inner_loop!` regresses when `u_eff` terms overflow sum (`ecac7af` Regression)
- **Location:** `src/solvers/individual.jl:1402-1420`
- **Mechanism & Counterexample:**
  `ecac7af` replaced `h_max = max(l1_B[a, c] * u_eff[c])` with `b_max = max(l1_B[a, c])` and accumulated `acc_s += (l1_B[a, c] / b_max) * u_eff[c]`. When `l1_B[a, :] = [1.0, 1.0]` and `u_eff = [1e308, 1e308]`, `acc_s = Inf`, collapsing `dt_g = 0.0`.
- **Surgical Fix Sketch:**
  Use binary-exponent scaling across `l1_B[a, c] * u_eff[l1_inf[c]]` via `frexp`/`ldexp`.

#### `G22-H3` — `_atom_fired_at_volterra` misclassifies `MixtureModel` atoms spanning a snapped grid boundary, crashing `to_volterra_flln` (`ecac7af` Regression)
- **Location:** `src/volterra_limits.jl:155-195, 200-211`
- **Mechanism & Counterexample:**
  `_atom_fired_at_volterra(d::MixtureModel, ta, t)` checks `any` component, so when two components share `ta` with different snapping across `a0`, `fired_1 && !fired_0` drops the atom and crashes `to_volterra_flln` at line 363; also `LocationScale` with `σ_ls < 0` does not recurse into `d.ρ`.
- **Surgical Fix Sketch:**
  Replace with recursive `_atom_interval_prob_volterra(d, ta, a0, a1, include_zero)` returning exact interval atom mass per component.

#### `G22-H4` — `_FenwickPool` permanently zeroes active normal-weight nodes after an overflow rescale, corrupting `TransmissionTree` (`ecac7af` Incomplete Fix)
- **Location:** `src/tree.jl:93-153`
- **Mechanism & Counterexample:**
  Inserting `1e308`, `1e308` sets `scale_exp = -1039`; inserting `1e-12` stores `ldexp(1e-12, -1039) == 0.0`; removing the `1e308` nodes leaves `1e-12` permanently zeroed, causing `_fenwick_sample` to return `0`.
- **Surgical Fix Sketch:**
  Store `raw_weights::Vector{Float64}` alongside scaled `weights` and rescale from `raw_weights` on overflow or `tree_tot <= 0.0`.

#### `G22-H5` — `SellkeChainBinomial` silently executes zero-`dt` / wrong-size steps when `dt < eps(t0)` and hangs when `step_range_cb === nothing` (`ecac7af` Regression / Defect)
- **Location:** `src/convert.jl:2556-2600`
- **Mechanism & Counterexample:**
  For `tspan = (1e16, 1e16 + 4.0)` with `dt = 0.5`, steps 1–2 become `dt = 0` and step 3 becomes `dt = 2.0`; with `dt = 1e-16`, `while t0 + Float64(n_full + 1) * dt_use <= t1` loops `~1e16` times; with `dt = 1e-30`, `floor(Int, ...)` throws `InexactError`.
- **Surgical Fix Sketch:**
  Reject `t0 + dt_use <= t0 || t1 - dt_use >= t1` with `DomainError`, guard `ΔT / dt_use >= Float64(typemax(Int))`, and check `t_next <= t_cur`.

#### `G22-H6` — `to_volterra_fclt` produces `NaN` on stiff driven rates via `Inf - Inf` in `J_raw` and `0.0 * Inf` in `phi1 * lin_h`
- **Location:** `src/volterra_limits.jl:948-967, 1106-1120`
- **Mechanism & Counterexample:**
  On stiff SIR (`β = 1e308`), `p0 = p1 = Inf` yields `J_raw = NaN`, and `x_diag = Inf` gives `phi1 = 0.0`, `lin_h = Inf`, `phi1 * lin_h = NaN`.
- **Surgical Fix Sketch:**
  Use product rule for `J_raw` and scaled `r_diag_max`/`r_diag_scaled` limit for `phi1 * lin_h`.

#### `G22-H7` — `final_size_correlated_traits` skips susceptible nodes when `q / A[i]` overflows to `Inf` while `H == Inf`; `simulate_correlated_traits` overflows/underflows `W_inf`
- **Location:** `src/lowrank_epn.jl:798-831, 864-866`
- **Mechanism & Counterexample:**
  `q / 1e-308 = Inf` fails `isfinite(sus_pairs[ptr][1])` even when `H = Inf`; `(βf / Nf) .* tr.B` overflows/underflows `W_inf`.
- **Surgical Fix Sketch:**
  Sort on `log(q) - log(A[i])` and compare `isinf(H) || _lr_safe_prod2(ai, H) >= qi`; exponent-balance `βf / Nf` across `W_sus` and `W_inf`.

#### `G22-H8` — `simulate_waning` flags premature `ReturnCode.MaxIters` when `n_events == maxevents` and no further events occur before `t1`
- **Location:** `src/waning.jl:498-501`
- **Mechanism & Counterexample:**
  Top-of-loop `if n_events >= maxevents` aborts before checking whether any further event occurs inside `(t, t1]`.
- **Surgical Fix Sketch:**
  Move `maxevents` check right before committing an actual infection (matching recoveries and `SellkeHybrid`/`SellkeDiscrete`).

---

### Medium Severity

#### `G22-M1` — `DiscreteProblem(prob; callback = nothing)` silently overwrites `init_cb` (`ecac7af` Regression)
- **Location:** `src/convert.jl:2440-2446`
- **Surgical Fix Sketch:** Strip `:callback` from `kwargs` before splatting via `Base.structdiff`.

#### `G22-M2` — `draw_correlated_traits` overflows `ma = sum(A) / Nf` to `Inf`, producing `emp_corr = NaN` (`ecac7af` Incomplete Fix)
- **Location:** `src/lowrank_epn.jl:751, 762`
- **Surgical Fix Sketch:** Compute `ma = sum(a / Nf for a in A)`, `mb = sum(b / Nf for b in B)`, and `eab = sum(_lr_safe_prod3(A[i], B[i], 1.0 / Nf) ...)`.

#### `G22-M3` — `build_epn(::Households, ...)` overflows/underflows intermediate `bl`, `bg`, and `w_loc * dwells[j]`
- **Location:** `src/lowrank_epn.jl:991-992, 1007, 1015`
- **Surgical Fix Sketch:** Use `_lr_safe_prod4`.

#### `G22-M4` — `simulate_waning` flushes `save_grid <= t` before draining simultaneous tied infections and drops tied infections at `t == t1`
- **Location:** `src/waning.jl:539-608`
- **Surgical Fix Sketch:** Drain all simultaneous `q_rem == 0.0` crossings before tied recoveries and `save_grid` flush.

#### `G22-M5` — `SciMLBase.solve(prob, ::SellkeWaning)` rejects `save_events = false` / `save_transmission_tree = false` and ignores explicit overrides of `prob.kwargs`
- **Location:** `src/waning.jl:669-682`, `src/deterministic.jl:130-139`, `src/problem.jl:755-760`
- **Surgical Fix Sketch:** Accept `save_events = nothing, save_transmission_tree = nothing` and forward from `problem.jl`/`deterministic.jl`.

#### `G22-M6` — `_waning_interval_integral` for `ExponentialWaning`/`DelayedExponentialWaning` suffers catastrophic cancellation and returns negative values for `a1 < a0`
- **Location:** `src/waning.jl:119-149`
- **Surgical Fix Sketch:** Compute interval integral directly over `du = u1 - u0` with `du <= 0` guard and Taylor branch for small `ω * du`.

#### `G22-M7` — `_resolve_deterministic_engine` routes `DeterministicSellke(engine = :auto)` to `SellkeOrderStat()` even when `save_transmission_tree = true`
- **Location:** `src/deterministic.jl:81-111, 129-147`
- **Surgical Fix Sketch:** Skip `SellkeOrderStat()` shortcut when effective `save_transmission_tree` is `true`.

#### `G22-M8` — Subnormal `Exponential(1e-320)` emits `Inf` Catalyst reaction rates in `_lower_to_markov_system`
- **Location:** `src/convert.jl:306-322, 424-431, 630, 666`
- **Surgical Fix Sketch:** Guard `d isa Exponential` with `isfinite(1.0 / scale) && rate > 0.0`.

#### `G22-M9` — `discrete_fluctuation_covariance` underflows `dp_di` to `0.0` when `exp(-hI)` underflows despite finite `β * dt * exp(-hI)`
- **Location:** `src/discrete_methods.jl:869-870`
- **Surgical Fix Sketch:** Use `_dm_safe_exp_prod(βf, dtf, hI)`.

---

### Low Severity

#### `G22-L1` — Missing `isfinite` / domain validation in `src/discrete_methods.jl` produces silent `NaN` results
- **Location:** `src/discrete_methods.jl:106, 289, 785-792, 842`
- **Surgical Fix Sketch:** Add `isfinite` and domain checks.

---

## 3. Per-File Coverage Ledger

| Scope Item | Status / Finding IDs |
|---|---|
| **Shared Diff (`ecac7af -- src ext`)** | `G22-H1` (`src/dsl.jl`), `G22-H2` (`src/solvers/individual.jl`), `G22-H3` (`src/volterra_limits.jl`), `G22-H4` (`src/tree.jl`), `G22-H5` (`src/convert.jl`), `G22-M1` (`src/convert.jl`), `G22-M2` (`src/lowrank_epn.jl`) |
| `ext/SellkeGraphsExt.jl` | CLEAN (0 correctness bugs) |
| `ext/SellkeJumpProcessesExt.jl` | CLEAN (0 correctness bugs) |
| `ext/SellkeOrdinaryDiffEqExt.jl` | CLEAN (0 correctness bugs) |
| `ext/SellkePDMPExt.jl` | CLEAN (0 correctness bugs) |
| `ext/SellkePhylodynamicsExt.jl` | CLEAN (0 correctness bugs) |
| `ext/SellkeQuadGKExt.jl` | CLEAN (0 correctness bugs) |
| `ext/SellkeReproductiveNumbersExt.jl` | CLEAN (0 correctness bugs) |
| `src/Sellke.jl` | CLEAN (0 correctness bugs) |
| `src/convert.jl` | `G22-H5`, `G22-M1`, `G22-M8` |
| `src/deterministic.jl` | `G22-M5`, `G22-M7` |
| `src/discrete_methods.jl` | `G22-M9`, `G22-L1` |
| `src/lowrank_epn.jl` | `G22-H7`, `G22-M2`, `G22-M3` |
| `src/plotting.jl` | CLEAN (0 correctness bugs) |
| `src/tree.jl` | `G22-H4` |
| `src/volterra_limits.jl` | `G22-H3`, `G22-H6` |
| `src/waning.jl` | `G22-H8`, `G22-M4`, `G22-M5`, `G22-M6` |

---

## 4. Non-Bug Performance Notes (Separate from Correctness Findings)

- `src/volterra_limits.jl:665, 675`: `_solve_volterra_flln` allocates two fresh `Dict{Int, Float64}`s per predictor-corrector pass per step.
- `src/discrete_methods.jl:186-188`: `discrete_oracle_propagate` allocates `vec(μ' * P)` each step.
- `src/waning.jl:399-433`: `hazard_inc` recomputes `foi_at(t)` on quadrature panel nodes across individuals.
