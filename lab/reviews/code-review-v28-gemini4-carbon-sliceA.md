# Round 28 Correctness Audit Report — Slice A & Shared Round 27 Diff (`HEAD = 577ab27`) (Gemini 4 Carbon)

---

## 1. Coverage Table

| # | Scope / File | Status | Findings |
|---|---|---|---|
| 1 | `src/Sellke.jl` | `CLEAN — 0 bugs found` | — |
| 2 | `src/convert.jl` | Bugs found | `A-H3` |
| 3 | `src/deterministic.jl` | Bugs found | `A-M1` |
| 4 | `src/discrete_methods.jl` | `CLEAN — 0 bugs found` | — |
| 5 | `src/lowrank_epn.jl` | `CLEAN — 0 bugs found` | — |
| 6 | `src/plotting.jl` | `CLEAN — 0 bugs found` | — |
| 7 | `src/tree.jl` | `CLEAN — 0 bugs found` | — |
| 8 | `src/volterra_limits.jl` | Bugs found | `A-H1`, `A-L2` |
| 9 | `src/waning.jl` | Bugs found | `A-H2`, `A-M2` |
| 10 | `ext/SellkeGraphsExt.jl` | `CLEAN — 0 bugs found` | — |
| 11 | `ext/SellkeJumpProcessesExt.jl` | Bugs found | `A-L1` |
| 12 | `ext/SellkeOrdinaryDiffEqExt.jl` | `CLEAN — 0 bugs found` | — |
| 13 | `ext/SellkePDMPExt.jl` | `CLEAN — 0 bugs found` | — |
| 14 | `ext/SellkePhylodynamicsExt.jl` | `CLEAN — 0 bugs found` | — |
| 15 | `ext/SellkeQuadGKExt.jl` | `CLEAN — 0 bugs found` | — |
| 16 | `ext/SellkeReproductiveNumbersExt.jl` | `CLEAN — 0 bugs found` | — |
| 17 | Shared Round 27 Diff (`git show 577ab27 -- src ext`, 14 files outside Slice A) | Bugs found in `src/laplace.jl`; other 13 diff files clean | `A-H4`, `A-M3` |

---

## 2. Summary Counts Table

| Severity | Part 1: Slice A | Part 2: Shared Diff Outside Slice A | Total |
|---|---:|---:|---:|
| **Critical** | 0 | 0 | **0** |
| **High** | 3 (`A-H1`, `A-H2`, `A-H3`) | 1 (`A-H4`) | **4** |
| **Medium** | 2 (`A-M1`, `A-M2`) | 1 (`A-M3`) | **3** |
| **Low** | 2 (`A-L1`, `A-L2`) | 0 | **2** |
| **Doc** | 0 | 0 | **0** |
| **Total** | **7** | **2** | **9** |

---

## 3. Detailed Findings

### Part 1 — Slice A

#### `A-H1` (High) — Missing interior-vs-endpoint binomial split noise in `to_volterra_fclt` (`auto_influx_end`)
- **Location:** `src/volterra_limits.jl:1485-1491`, `src/volterra_limits.jl:1543-1549`
- **Classification:** Round 27 regression (`R27-H8`)
- **Minimal failing input & proof trace:** Two-stage DAG `E --> I --> R` with `E ~ Censored(Exponential(1.0), upper = 1.0)`, `I ~ Dirac(0.5)`, `u0 = [:E => 1000, :I => 0, :R => 0]`, `tspan = (0.0, 1.0)`, `to_volterra_fclt(prob; dt = 1.0)`: `qi = 1.0 => var_i = 0.0 => tmp_δ[1] = 0.0`, deterministic split `ef * tmp_δ` omits orthogonal binomial split variance `bar_d * ef * (1 - ef)`, yielding `sd == 0.0` instead of `sqrt(1000 * exp(-1) * (1 - exp(-1))) ≈ 15.2494`.
- **Minimal surgical fix:** Add `z_split = (0.0 < ef < 1.0 && bar_d > 0.0) ? sqrt(bar_d * ef * (1.0 - ef)) * randn(rng) : 0.0` to `tot_δ_out_end[di]` and subtract from `tot_δ_out_int[di]` in both loops.

#### `A-H2` (High) — `_waning_adapt_gl4` (and `infectivity` `_adapt_gl4` sibling) stops refining early due to unscaled absolute tolerance and `1.0` step-width floor
- **Location:** `src/waning.jl:241, 248` (and pre-existing sibling `src/waning.jl:568`)
- **Classification:** Round 27 regression (`R27-H7`, plus pre-existing sibling at line 568)
- **Minimal failing inputs:** (1) `CallableWaning(a -> a < 0.99 ? 1e-17 : 1e-15)` on `[0, 1]` hits `tol = 1e-14 * (b-a)` (4.33% error); (2) `CallableWaning(a -> a < 0.999e-15 ? 0.0 : 1.0)` on `[0, 1e-15]` hits `16.0 * eps(max(..., 1.0))` (100% error -> 0.0).
- **Minimal surgical fix:** Use purely relative tolerance `1e-11 * abs(i2)` (and `1e-9 * abs(i2)` at line 568) and `16.0 * eps(max(abs(a), abs(b), floatmin(Float64)))`.

#### `A-H3` (High) — `_lower_to_markov_system_impl` silently drops pure catalyst substrates in the general-rate lowering branch
- **Location:** `src/convert.jl:1691-1721`
- **Classification:** Pre-existing bug
- **Minimal failing input:** `k * S, S + C --> E + C` (`only_use_rate = true`) or `β, S + 2I --> E + 2I` (`combinatoric_ratelaws = false`) with `E ~ Erlang(2, 1.0)` and `C = 0` (or `I = 1`): `else` branch iterates only over `rx.net`, dropping catalyst `C >= 1` (`I >= 2`).
- **Minimal surgical fix:** Retain `min(st, get(prod_dict, si, 0))` for unexpanded catalysts in `r_subs`/`r_prods` and guard expanded catalysts with `ifelse(sum_expr[si] >= st, r_rate, 0.0)` when `rx.only_use_rate || !ad.combinatoric_ratelaws` and `!for_fluid`.

#### `A-M1` (Medium) — `continuum_sellke` probes `u_probe` with total population `N + 1` when `N_dyn < 2`, halving `β_eff` and `H(t)` on `N = 1`
- **Location:** `src/deterministic.jl:288-304`
- **Classification:** Pre-existing bug
- **Minimal failing input:** Frequency-dependent SIR with `u0 = [:S => 0, :I => 1, :R => 0]` (`N = N_dyn = 1.0`): `u_probe = [1.0, 1.0, 0.0]` has sum `2.0 != 1.0`, giving `β_eff = 0.5 * β`.
- **Minimal surgical fix:** When `abs_sp !== nothing && 0.0 < N_dyn < 2.0`, set `i_probe = 0.5 * N_dyn`, `u_probe[s_idx] = 0.5 * N_dyn`, `u_probe[i_idx] = i_probe`, `u_probe[abs_sp] = 0.0`, and divide `h_tot` by `i_probe`.

#### `A-M2` (Medium) — `simulate_waning` unclamped `t + q_rem[i] / λ_c` can round strictly past `t_step_end` (`t1` or `t_next_rec`)
- **Location:** `src/waning.jl:664-665`
- **Classification:** Pre-existing bug
- **Minimal surgical fix:** `clamp(t + q_rem[i] / λ_c, t, t_step_end)`.

#### `A-L1` (Low) — `SellkeJumpProcessesExt.jl` drops ForwardDiff Dual tangent when `rv_p == 0.0`
- **Location:** `ext/SellkeJumpProcessesExt.jl:147`
- **Classification:** Round 27 missed sibling
- **Minimal surgical fix:** `rv = rv_p >= 0.0 ? rv_raw : zero(rv_raw)`.

#### `A-L2` (Low) — `_volterra_ineligible_reason` misses degenerate `LogNormal(μ, 0.0)` in coincident-atom competing-exit guard
- **Location:** `src/volterra_limits.jl:556-561`
- **Classification:** Round 27 missed sibling
- **Minimal surgical fix:** Include `exp(Float64(d.μ))` for `d isa LogNormal && Float64(d.σ) == 0.0` in `dirac_vals`.

### Part 2 — Additional Shared Round 27 Diff (`577ab27`) Outside Slice A

#### `A-H4` (High) — Primal-only termination in `Gamma`/`Erlang` large-`z` asymptotic series truncates `ForwardDiff` shape derivatives `∂_α` at integer `α`
- **Location:** `src/laplace.jl:948`, `src/laplace.jl:1456`
- **Classification:** Round 27 bug (`R27-M9`)
- **Minimal failing input:** `ForwardDiff.derivative(a -> effective_hazard(MultiHitThreshold(Gamma(a, 1.0)), 51.0), 1.0)` breaks at `m_i = 1` because `_primal_f64(term) == 0.0`, giving 1.92% error (and 3.85% error in `remaining_susceptibility_var`).
- **Minimal surgical fix:** Replace `abs(_primal_f64(term)) <= 1e-16 * abs(_primal_f64(R_val))` with `_dual_abs_le(term, 1e-16 * abs(_primal_f64(R_val)))` (and check `S_large` term in `remaining_susceptibility_var`).

#### `A-M3` (Medium) — `inv(z)` in `remaining_susceptibility_var(MultiHitThreshold(Gamma/Erlang))` produces `NaN` ForwardDiff tangent when `z = H / θ` overflows to `Inf`
- **Location:** `src/laplace.jl:1429, 1443`
- **Classification:** Round 27 regression / incomplete overflow protection (`R27-M9`)
- **Minimal failing input:** `ForwardDiff.derivative(H -> remaining_susceptibility_var(MultiHitThreshold(Gamma(2.0, 1e-300)), H), 1e20)` returns `NaN` tangent because `inv(Dual(Inf, Inf)) = Dual(0.0, NaN)`.
- **Minimal surgical fix:** Replace `inv_z = inv(z)` with `inv_z = θT / HT` at lines 1429, 1443 (and 929, 938).

## 4. Non-Bug Hygiene / Performance Notes
1. `src/solvers/hybrid.jl:2606-2725`: `_step_chv!` does not call `_rebase_pool_group!` / increment `st.rebase_count` on `!isfinite(Λ[g])`.
2. `src/discrete_methods.jl:513`: track `last_pos` in `discrete_weak_derivative_gradient`.
3. `src/discrete_methods.jl:157`: use `widemul` in `est_states` check in `build_discrete_sir_oracle`.
4. `src/waning.jl:1000-1009`: bracket & bisect `win` in `waning_endemic_equilibrium` to avoid oscillation on delayed steps.
