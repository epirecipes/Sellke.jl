# Round 33 Adversarial Correctness Audit — Slice B Report (`HEAD = bc06ff9`)

Repository: `/Users/sdwfrost/Projects/sellke` at `HEAD = bc06ff9`

---

## Part 1: Shared Diff Audit (`git show bc06ff9 -- src ext`)

7 confirmed correctness bugs (1 High, 6 Medium):

### `B-H1` [High] — `src/laplace.jl:1908-1911` (`remaining_susceptibility_var` for `MultiHitThreshold{LogNormal}`): Unconditional `-Inf` overflow return has wrong sign (`-Inf` instead of `+Inf`)

### `B-M1` [Medium] — `src/laplace.jl:1886-1902` (`remaining_susceptibility_var` for `MultiHitThreshold{LogNormal}`, `zp_ln > 1e9` branch): Asymptotic formula drops `O(1/H^2)` term, giving 100% error (`0.0`) and wrong sign near `log(H) - μ = 1`

### `B-M2` [Medium] — `src/laplace.jl:1187, 1197, 1211` (`effective_hazard` for `MultiHitThreshold{Gamma}`): Missed sibling overflow guards produce `Inf * 0.0 = NaN` in ForwardDiff gradient slots

### `B-M3` [Medium] — `src/diagnostics.jl:972-992` & `1561-1584` (`_logcdf_ad` and `_logccdf_ad` for `LogNormal`): Missing negative-`z` guard produces `Dual(0.0, NaN)` from `erfc(Dual(< -27.5, Inf))`

### `B-M4` [Medium] — `src/observations.jl:557-558` (`_log1p_ratio`): Unchecked `exp(-d_log)` produces `0.0 * Inf = NaN` in ForwardDiff gradient

### `B-M5` [Medium] — `src/observations.jl:913-914` (`_draw_from_base` for `NegativeBinomialReporting`): Missed `isfinite(λ_g)` guard crashes `rand(rng, Poisson(Inf))`

### `B-M6` [Medium] — `src/rare_events.jl:326-327` (`_log_lr_dist` for `LogNormal`): Brand-new Round 32 formula yields `0.0 * Inf = NaN` at the midpoint `log(x) == mid`

---

## Part 2: Disjoint Slice B Audit (15 Files)

5 confirmed correctness bugs across 3 files (`src/solvers/discrete.jl`, `src/solvers/final_size.jl`, `src/solvers/network.jl`); **12 / 15 Slice B files CLEAN**.

### `B-H2` [High] — `src/solvers/discrete.jl:3511, 3542, 3570, 3648` (`_simulate_discrete_network_graph`): `scale_dt = step_dt * κ_scale` overflows to `Inf`, corrupting finite O(1) hazards into probability-1 infection

### `B-M7` [Medium] — `src/solvers/final_size.jl:339-341` (`_accumulate_autonomous_case!`): Environmental shedding `Poisson(λ_shed)` / `round(Int, ...)` crashes with `DomainError` / `InexactError`

### `B-M8` [Medium] — `src/solvers/network.jl:1891, 1957, 1969` (`_get_multilayer_net_scaled` / `_multilayer_to_network`): Overlapping `MultiLayer` edge-weight sum overflows to `Inf` and crashes `NetworkContact`

### `B-M9` [Medium] — `src/solvers/discrete.jl:265-267, 309, 323, 330-333` (`_sample_discrete_hop_with_raw`): `τ_cont / dt` overflows to `Inf` for finite `τ_cont`, misclassifying Markovian occupants as chronic and orphaning them across `carry_autonomous = true` interventions

### `B-M10` [Medium] — `src/solvers/discrete.jl:2054-2055` (`_discrete_wellmixed_inner_loop!` entry arrivals): `Poisson(rk * step_dt)` / `round(Int, ...)` crashes with `DomainError` / `InexactError` before `maxevents` guard

---

## Slice B Files Verified CLEAN (12 / 15)

`src/contact.jl`, `src/noise.jl`, `src/solvers/individual.jl`, `src/solvers/order_stat.jl`, `src/solvers/hybrid.jl`, `src/solvers/rtc.jl`, `src/tree.jl`, `src/plotting.jl`, `src/sensitivity.jl`, `src/deterministic.jl`, `src/experimental.jl`, `src/lowrank_epn.jl`.
