# Round 25 Adversarial Correctness Audit Report — Slice A & Shared HEAD Diff (`3042319`)

**Commit audited:** `3042319` (`Fix all 53 confirmed bugs from Round 24 triangulated audit`)
**Scopes:** Shared HEAD diff (`git show 3042319 -- src ext`) + all 16 Slice A files (read in full).
**Summary:** **13 confirmed correctness findings** (**1 Critical**, **5 High**, **5 Medium**, **1 Low**, **1 Doc**). 11 of the 13 findings are regressions or incomplete/asymmetric fixes introduced directly in Round 24 commit `3042319`; 2 (`A-M5`, and the `DelayedExponentialWaning` omission `A-M3`) are pre-existing/unpatched Slice A bugs. All 7 extension files (`ext/*`) and `Sellke.jl`, `plotting.jl`, `tree.jl`, `volterra_limits.jl` are `CLEAN`.

---

## Per-File Audit Status Table

| Scope / File | Status | Finding IDs |
|---|---|---|
| **HEAD diff (`3042319 -- src ext`)** | **BUGS FOUND** | `A-C1`, `A-H1`, `A-H2`, `A-H3`, `A-H4`, `A-H5`, `A-M1`, `A-M2`, `A-M3`, `A-M4`, `A-L1`, `A-D1` |
| `src/Sellke.jl` | `CLEAN` | — |
| `src/convert.jl` | **BUGS FOUND** | `A-M4`, `A-M5`, `A-D1` |
| `src/deterministic.jl` | **BUGS FOUND** | `A-L1` |
| `src/discrete_methods.jl` | **BUGS FOUND** | `A-H1` |
| `src/lowrank_epn.jl` | **BUGS FOUND** | `A-C1` |
| `src/plotting.jl` | `CLEAN` | — |
| `src/tree.jl` | `CLEAN` | — |
| `src/volterra_limits.jl` | `CLEAN` | — |
| `src/waning.jl` | **BUGS FOUND** | `A-H3`, `A-M1`, `A-M2`, `A-M3` |
| `ext/SellkeGraphsExt.jl` | `CLEAN` | — |
| `ext/SellkeJumpProcessesExt.jl` | `CLEAN` | — |
| `ext/SellkeOrdinaryDiffEqExt.jl` | `CLEAN` | — |
| `ext/SellkePDMPExt.jl` | `CLEAN` | — |
| `ext/SellkePhylodynamicsExt.jl` | `CLEAN` | — |
| `ext/SellkeQuadGKExt.jl` | `CLEAN` | — |
| `ext/SellkeReproductiveNumbersExt.jl` | `CLEAN` | — |

*(HEAD-diff-only files outside Slice A affected by findings above: `src/laplace.jl` (`A-H2`), `src/solvers/hybrid.jl` (`A-C1`, `A-H4`), `src/solvers/network.jl` (`A-C1`, `A-H5`), `src/solvers/discrete.jl` (`A-C1`), `src/solvers/final_size.jl` (`A-C1`).)*

---

## Detailed Findings

### `A-C1` [Critical] — `_lr_me_add` / `_lr_me_sub_nonneg` silently corrupt sums and differences whenever called with unnormalized `(x, 0)` values (23+ new call sites in `3042319`)

- **Locations:**
  - Root cause: `src/lowrank_epn.jl:228-274` (`_lr_me_add`, `_lr_me_sub_nonneg`, `_lr_me_gt`, `_lr_me_small_ratio`)
  - Regression call sites added in `3042319`:
    - `src/solvers/discrete.jl:2664, 2697, 2701, 3408`
    - `src/solvers/final_size.jl:1093, 1168, 1209`
    - `src/solvers/hybrid.jl:2143, 2151, 3040`
    - `src/solvers/network.jl:455, 492, 495, 763, 1302, 1306, 1532, 1536, 1579, 1586, 1592, 1618, 1622`
- **Root Cause:**
  `_lr_me_add(v1, e1, v2, e2)` and `_lr_me_sub_nonneg(v1, e1, v2, e2)` assume BOTH `(v1, e1)` and `(v2, e2)` are already normalized (`v1, v2 ∈ [0.5, 1.0)`) and compare raw `e1` against `e2` directly (dropping the "smaller" term when `|e1 - e2| > 60`, or returning `(0.0, 0)` in `_lr_me_sub_nonneg` whenever `e2 > e1`). In contrast, `_lr_me_mul`, `_lr_me_ge_f64`, and `_lr_me_div_rate` normalize both inputs with `frexp`. Commit `3042319` reused `_lr_me_add` / `_lr_me_sub_nonneg` across 4 solvers passing raw unnormalized `Float64` quantities with `e2 = 0` (and in `hybrid.jl:2143` passing `my / mα ∈ (0.5, 2.0)`). Furthermore, if `v1` or `v2` is `Inf`, `frexp(Inf) == (Inf, 0)` would still miscompare exponents if not guarded.
- **Concrete Reproducers & Traced Wrong Output vs Expected Output:**
  ```julia
  # 1. Ordinary subtraction (< 1.0) wipes accumulator to 0!
  va, ea = Sellke._lr_me_add(0.0, 0, 0.3, 0)          # (0.6, -1)
  vs, es = Sellke._lr_me_sub_nonneg(va, ea, 0.1, 0)   # e2=0 > e1=-1 => returns (0.0, 0) == 0.0!
  # Expected: 0.2 (got 0.0)

  # 2. Large addition drops the larger term completely!
  v1, e1 = Sellke._lr_me_add(0.0, 0, 1e20, 0)         # (0.6776263578034403, 67)
  v2, e2 = Sellke._lr_me_add(v1, e1, 1e25, 0)         # e1=67 >= e2=0, de=-67 < -60 => drops 1e25!
  Sellke._lr_me_to_f64(v2, e2)                        # 1.0e20 (expected 1.0e25)

  # 3. Tiny addition replaces accumulator with a 10^5x smaller term!
  v3, e3 = Sellke._lr_me_add(0.0, 0, 1e-20, 0)        # (0.737869762948382, -66)
  v4, e4 = Sellke._lr_me_add(v3, e3, 1e-25, 0)        # e1=-66 < e2=0, de=-66 < -60 => drops 1e-20!
  Sellke._lr_me_to_f64(v4, e4)                        # 1.0e-25 (expected 1.0e-20)

  # 4. Large subtraction leaves a recovered donor as a permanent ghost infective!
  vs1, es1 = Sellke._lr_me_sub_nonneg(v1, e1, 1e20, 0) # e1=67 >= e2=0, de=-67 < -60 => unchanged!
  Sellke._lr_me_to_f64(vs1, es1)                       # 1.0e20 (expected 0.0; _lr_me_small_ratio is false so NO rebuild!)
  ```
- **Surgical Fix:**
  Normalize both operands with `frexp` (and guard `isinf`) inside `_lr_me_add`, `_lr_me_sub_nonneg`, `_lr_me_gt`, and `_lr_me_small_ratio` in `src/lowrank_epn.jl:228-274`.

---

### `A-H1` [High] — `_dm_me_exp_prod` crashes with `InexactError` in `discrete_weak_derivative_gradient` for `h > 6.39e18`

- **Location:** `src/discrete_methods.jl:127-133` (and callers at lines `469, 471`), introduced in `3042319` (R24-M11).
- **Root Cause:**
  Line 130 computes `eh = floor(Int, -h / log(2.0))`. Whenever finite `h > typemax(Int) * log(2.0) ≈ 6.393e18`, `floor(Int, ...)` throws `InexactError`.
- **Minimal Concrete Reproducer:**
  `discrete_weak_derivative_gradient(10, 5, 1.0, 1.0, 2; dt = 1e20, param = :γ, n_replicates = 4)` -> throws `InexactError` instead of `grad == 0.0`.
- **Surgical Fix:**
  Return `(0.0, 0)` whenever `h > 2500.0`.

---

### `A-H2` [High] — `_solve_laplace_fixed_point` returns `final_size = 0.0` when `h_bound` overflows to `Inf`

- **Location:** `src/laplace.jl:1347-1352` (HEAD diff `3042319`, R24-M30).
- **Root Cause:**
  `if !(isfinite(h_bound) && h_bound > 0.0)` conflates `h_bound == 0.0` with `h_bound == Inf`, returning `final_size = 0.0` when `h_bound` overflows.
- **Minimal Concrete Reproducer:**
  `laplace_final_size(BivariateTraitLaplace(; sus_shape = 2.0, inf_mean = 10.0), 1e308, 1.0; S0 = 0.99, I0 = 0.01)` -> returns `final_size = 0.0` instead of `0.99`.
- **Surgical Fix:**
  Separate `h_bound <= 0.0 || isnan(h_bound)` from `isinf(h_bound)`.

---

### `A-H3` [High] — `simulate_waning` returns `hazard_inc = Inf` (instantaneous reinfection) for `ExponentialWaning` when `ω * sp` overflows to `Inf`

- **Location:** `src/waning.jl:451-462` (HEAD diff `3042319`, R24-M5).
- **Root Cause:**
  When `ω * sp` overflows to `Inf`, `isfinite(ω_eff)` is `false` and execution enters the small-argument Taylor `else` branch, returning `Inf` instead of `max_sus * (u1 - u0)`.
- **Minimal Concrete Reproducer:**
  `simulate_waning(0, 1, 1.0, Dirac(1.0), ExponentialWaning(1e200), (0.0, 1.0); R0_init = 1, waning_rate_dist = Dirac(1e200), noise = SellkeNoise(1, 1))` -> instantaneous reinfection at `t = nextfloat(0.0)`.
- **Surgical Fix:**
  Add `elseif isinf(ω_eff); waning_curve.max_sus * (u1 - u0)` before `else`.

---

### `A-H4` [High] — `SellkeHybrid(CHVInversion())` and `SellkeHybrid(ThinningInversion())` omit R24-H10 `overflow_heaps` support

- **Location:** `src/solvers/hybrid.jl:2240` (`_step_chv!`) and `_hybrid_inner_loop!` (`CHVInversion` & `ThinningInversion` branches), HEAD diff `3042319`.
- **Root Cause:**
  Commit `3042319` added `overflow_heaps` peeking, `ov_scale`, and `(Λ_val, Λ_exp)` updates to `CalendarTimeInversion`, `AnalyticInversion`, and `QuadratureInversion`, but omitted `CHVInversion` and `ThinningInversion`.
- **Surgical Fix:**
  Propagate `Λ_val, Λ_exp`, `ov_scale` / `_peek_overflow_agent`, and `g_star_is_ov` into `_step_chv!` and `ThinningInversion`.

---

### `A-H5` [High] — `_simulate_households` in `network.jl` overflows/underflows `rk * ι` in `Float64` before mantissa-exponent accumulation

- **Location:** `src/solvers/network.jl:1299, 1338, 1529, 1579, 1615` (HEAD diff `3042319`, R24-H15).
- **Root Cause:**
  `_simulate_households` computes raw `rk * ι` in `Float64` before `_lr_me_add`/`_lr_me_sub_nonneg` (unlike `discrete.jl:3204, 3252` which uses `_lr_me_mul(rk, 0, ι, 0)`).
- **Surgical Fix:**
  Use `_lr_me_mul(rk, 0, ι, 0)` and exponent-normalized donor-compartment weights matching `discrete.jl`.

---

### `A-M1` [Medium] — `ExponentialWaning(ω)(Inf)` returns `Inf` instead of `max_sus` for all `ω < 2^-20 ≈ 9.54e-7`

- **Location:** `src/waning.jl:38-58` (HEAD diff `3042319`, R24-M23).
- **Root Cause:**
  `frexp(Inf) == (Inf, 0)` causes `e_wa = eω + 0 < -20` to be `true`, returning `Inf` instead of `w.max_sus`.
- **Surgical Fix:**
  Add `isinf(af) && return w.max_sus` at `src/waning.jl:41`.

---

### `A-M2` [Medium] — `_exp_waning_span` drops `u0` in the subnormal small-argument branch

- **Location:** `src/waning.jl:181-185` (HEAD diff `3042319`, R24-M23).
- **Root Cause:**
  Computes `0.5 * max_sus * ω * du^2` instead of `max_sus * ω * du * 0.5 * (u0 + u1)`.
- **Surgical Fix:**
  Multiply by `0.5 * (u0 + u1)` via `frexp`/`ldexp`.

---

### `A-M3` [Medium] — `DelayedExponentialWaning(a)` underflows `ω * (a - delay)` to `0.0` before multiplying `max_sus`

- **Location:** `src/waning.jl:111-115` (omitted in R24-M23).
- **Surgical Fix:**
  Delegate to `ExponentialWaning(w.ω; max_sus = w.max_sus)(af - w.delay)` for `af > w.delay`.

---

### `A-M4` [Medium] — `_lower_to_markov_system_impl` produces `NaN` or 100%-inverted equilibrium `u0` for `:multi_branch_chains` with widely separated branch rates

- **Location:** `src/convert.jl:1365-1383` (HEAD diff `3042319`, R24-M2).
- **Root Cause:**
  Dividing slow branch rate by global max `m_rate_mb` causes `br.prob / (r_bn + μ_ext_n)` to become `Inf` (`Inf / Inf = NaN`) or `r_bn == 0.0` (0 mass in slow branch, 100% in fast branch).
- **Surgical Fix:**
  Compute branch weights in log-space and subtract `max_log_w` before exponentiating.

---

### `A-M5` [Medium] — `ODEProblem(::SellkeProblem; continuous_flow = ...)` crashes under stiff/Rosenbrock solvers on time-varying models (`ForwardDiff.Dual` `t` vs `Vector{eltype(u)}`)

- **Location:** `src/convert.jl:1951-1958`.
- **Root Cause:**
  `rates_local = Vector{eltype(u)}(undef, n_rx)` ignores `typeof(t)` and `eltype(du)`.
- **Surgical Fix:**
  Use `Tr = promote_type(eltype(u), eltype(du), typeof(t)); rates_local = Vector{Tr}(undef, n_rx)`.

---

### `A-L1` [Low] — `qmc_ensemble` `_scaled_mean_se` overflows `2.0 * max_dh` to `Inf` before multiplying by `sqrt(...) < 1`

- **Location:** `src/deterministic.jl:427-432` (HEAD diff `3042319`, R24-M20).
- **Surgical Fix:**
  Evaluate `max_dh * (2.0 * sqrt(ss / (Float64(n_x - 1) * Float64(n_x))))`.

---

### `A-D1` [Doc] — `can_convert` docstring contradicts `convertible_types` for non-Erlang `ODEProblem`/`SDEProblem`

- **Location:** `src/convert.jl:127-132` vs `src/convert.jl:981-983, 1019-1021`.
- **Surgical Fix:**
  Clarify stochastic (`:unsupported`) vs fluid (`:approximate`) status and target constructor API.

---

## Notable Non-Bug Performance / Cleanup Notes (Informational Only)

1. `src/convert.jl:2322`: `_chain_binomial_step!` allocates a fresh `u_acc = Vector{Int128}(undef, n_sp)` on every discrete step; storing a preallocated scratch `Vector{Int128}` inside `_ChainBinomialParams` would restore zero-allocation stepping.
2. `src/discrete_methods.jl:450`: `dpR_dγ = _dm_safe_exp_prod(dtf, 1.0, γf * dtf)` in `discrete_weak_derivative_gradient` is dead/unused after R24-M11 switched to `_dm_me_exp_prod`.
