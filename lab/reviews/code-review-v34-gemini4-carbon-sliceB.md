# Round 34 Adversarial Correctness Audit — Slice B Report (`HEAD = 06afb9c`)

---

## Part 1: Shared-Diff (`06afb9c`) Findings

- **`B-H1` [High]** — `src/diagnostics.jl:915-959`: `_combine_ratio_partials_2` silently erases non-dominant partial components to `0.0` in multi-partial Duals.
- **`B-H2` [High]** — `src/diagnostics.jl:1680-1688`: Catastrophic cancellation in `log_pdf_z - logq0` in `_logccdf_ad(Gamma/Erlang)` when `zp > 1e16`.
- **`B-H3` [High]** — `src/distributions.jl:1185-1193`: `_safe_div_ad` zeroes O(1) second derivatives for nested Duals when `|bp| < 3.05e-301` or `|bp| > 3.27e300` even when `b * s_lin` has finite partials.
- **`B-H4` [High]** — `src/laplace.jl:557-572`: `survival_laplace(MultiHitThreshold(Gamma/Erlang), H)` drops `∂S/∂α` when `zp == 0.0`.
- **`B-H5` [High]** — `src/laplace.jl:1361-1378, 2077-2131`: `NaN` derivatives (`(+Inf)+(-Inf)` / `(-Inf)-(-Inf)`) in `MultiHitThreshold(LogNormal)` `remaining_susceptibility_var` (`np == 0.0` `t1 + t2`, subnormal `H`) and `effective_hazard` (subnormal `H`, coupled `H, μ`).
- **`B-M1` [Medium]** — `src/observations.jl:718-752`: `(+Inf) + (-Inf) = NaN` in `_logpmf_negbin_logmean` when `log_μ` and `ϕ` share an AD variable.

---

## Part 2: Slice B Findings

- **`B-H6` [High]** — `src/solvers/hybrid.jl:4493-4508, 4903-4909`: Missed siblings of `06afb9c`'s `discrete.jl` overflow fix in `hybrid.jl` Markov `:probability` carry & reactivation.
- **`B-M2` [Medium]** — `src/solvers/hybrid.jl:4530`: Rate-ratio overflow/underflow in `rem_cont * (old_sp.total_rate / new_sp.total_rate)` in `_carry_event_heap`.
- **`B-M3` [Medium]** — `src/lowrank_epn.jl:765-770, 826`: `draw_correlated_traits(GammaLinearTraits(1e-310), N)` overflows `1.0 / sus_shape` to `Inf` and crashes with `DomainError(NaN)`.

---

## Slice B Clean Files (13 / 15)
`src/contact.jl`, `src/noise.jl`, `src/solvers/final_size.jl`, `src/solvers/individual.jl`, `src/solvers/order_stat.jl`, `src/solvers/network.jl`, `src/solvers/rtc.jl`, `src/solvers/discrete.jl`, `src/tree.jl`, `src/plotting.jl`, `src/sensitivity.jl`, `src/deterministic.jl`, `src/experimental.jl`.
