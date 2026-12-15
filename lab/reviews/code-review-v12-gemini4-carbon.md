# Sellke.jl Round 12 Adversarial Audit Report (`894ca72`)

## Critical Bugs

### 1. `_sample_multinomial_seq!` in `SellkeChainBinomial` / `DiscreteProblem` can fire zero-rate reactions due to Float64 subtraction drift
- **Location:** `src/convert.jl:1914-1940` (called from `_chain_binomial_step!` at `src/convert.jl:1978, 2033`)
- **Cause & Derivation:**
  `_sample_multinomial_seq!` draws competing reaction counts sequentially across `k in 1:(nr - 1)` by updating `h_rem -= hk` and dumping any remaining `rem > 0` into the last slot `counts[rxs[nr]] = rem` (`src/convert.jl:1936-1938`) **without checking whether `h_buf[nr] > 0.0`**.
  Because of IEEE-754 Float64 rounding, `H_tot - h_buf[1]` can exceed `h_buf[2]` even when `h_buf[3] == 0.0`:
  - Take `h_buf = [1.0, 1e-15, 0.0]` (e.g., two-strain SIR where strain 2 has `I2 == 0` so `S + I2 --> 2I2` has rate `0.0`).
  - `H_tot = 1.0 + 1e-15 + 0.0 = 1.0000000000000011102230246251565` (`1.0 + 5*eps(1.0)`).
  - After `k = 1`, `h_rem = H_tot - 1.0 = 1.1102230246251565e-15`.
  - At `k = 2`, `hk = 1e-15 < h_rem`, so `if hk >= h_rem` is **false** and `pk = 1e-15 / 1.1102230246251565e-15 ≈ 0.90072`.
  - Roughly **9.93%** of remaining exits are assigned to `counts[rxs[3]]`, spontaneously firing the zero-rate reaction `S + I2 --> 2I2` (`I2 = 0 -> I2 >= 1`) and violating absorbing-state invariance. Even for `[0.3, 0.1, 0.0]`, `0.4 - 0.3 = 0.10000000000000003 > 0.1`, making `pk < 1.0`.
- **Reproducer:**
  ```julia
  using Sellke, Catalyst, Random
  rn2 = @reaction_network begin
      μ, S --> V
      β1 / N, S + I1 --> 2I1
      β2 / N, S + I2 --> 2I2
  end
  prob = SellkeProblem(rn2, [:S => 10_000, :I1 => 1, :I2 => 0, :V => 0], (0.0, 1.0),
                       [:μ => 1.0, :β1 => 1e-11, :β2 => 0.5, :N => 10_000.0])
  ```
- **Minimal Fix:** Find `last_pos = findlast(k -> h_buf[k] > 0.0, 1:nr)` (`last_pos === nothing && return nothing`), loop `for k in 1:(last_pos - 1)`, and assign remaining `rem > 0` to `counts[rxs[last_pos]]`.

---

## High Bugs

### 2. `continuum_sellke(prob)` silently ignores `@sellke_network` `@infectivity` kernels AND crashes with `UndefVarError` on `SpeciesSellkeSpec` infectivity kernels
- **Location:** `src/deterministic.jl:263-271`
- **Cause:**
  1. `@sellke_network` stores `@infectivity I(a) = ...` in `meta.species_specs[:infectivity_kernel_I] => InfectivityKernel(...)` (`src/dsl.jl:1151`), NOT under `meta.species_specs[:I]`. `_species_spec(ad, i_idx)` looks up `meta.species_specs[:I]`, gets `nothing`, and silently leaves `inf_fn = nothing`, returning the wrong constant-infectivity (`k(a) ≡ 1`) renewal trajectory.
  2. When `InfectivityKernel` *is* stored in `SpeciesSellkeSpec` under `meta.species_specs[:I]`, line 269 calls `_compile_infectivity_kernel(ik, ad, p_vals)`, which does not exist anywhere in `Sellke.jl` (`UndefVarError`).
- **Minimal Fix:** Replace `src/deterministic.jl:264-271` with `_get_cached_infectivity_kernels(prob.report)`.

### 3. `SellkeHybrid(CHVInversion()/ThinningInversion(); force_per_agent = true)` crashes on `StatePulse` transfers due to outer/inner `use_pools` mismatch
- **Location:** `src/solvers/hybrid.jl:3736` vs `src/solvers/hybrid.jl:2449`
- **Minimal Fix:** Change `src/solvers/hybrid.jl:3736` to `use_pools_outer = !is_aggregate_inverter || has_thresh`.

### 4. `ctmc_absorption(oracle; param = ...)` silently returns wrong finite derivatives when a reachable absorbing state has nonzero exit derivative `dQ[a, :] != 0`
- **Location:** `src/oracles.jl:498-504`
- **Minimal Fix:** Check `probs[a_pos] > 0.0 && any(!iszero, @view dQ[a_idx, :])` for every `a_idx in A` before solving `dB`.

### 5. `loglikelihood_sellke_path` misses `tspan[2] == Inf` non-absorption check (returns finite log-likelihood instead of `-Inf`)
- **Location:** `src/diagnostics.jl:1396-1431`
- **Minimal Fix:** Check terminal non-autonomous rates and score `censored_sojourns` at `τ_c = Inf` when `sol.retcode === ReturnCode.Success && isinf(sol.prob.tspan[2])`. Also reject `ReturnCode.Failure`.

### 6. `SellkeDiscrete(; hazard_mode = :probability)` silently treats Markovian exits inside `:competing` / `:composite` autonomous specs as continuous-time rates instead of per-step probabilities
- **Location:** `src/solvers/discrete.jl:253-256, 314-318`, `src/solvers/hybrid.jl:3366-3424`
- **Minimal Fix:** Reject or convert rate-specified Markovian exits inside `:competing` / `:composite` under `hazard_mode === :probability`.

---

## Medium Bugs

### 7. `deterministic_sellke(prob)` / `solve(prob, DeterministicSellke())` crashes on `@susceptibility` waning models
- **Location:** `src/deterministic.jl:132-144`

### 8. `solve(prob, SellkeWaning())` silently drops `maxevents`, `prob.kwargs[:saveat]`, `prob.kwargs[:maxevents]`, and unknown keywords
- **Location:** `src/waning.jl:560-634`, `src/problem.jl:748-751`

### 9. `simulate_waning` and `simulate_lowrank` unconditionally prepend `t0` when `t0 ∉ saveat`
- **Location:** `src/waning.jl:383-393`, `src/lowrank_epn.jl:201-209`

### 10. `retrospective_counterfactual` discards compiled `alt_interventions` when `inherited` is empty, mis-scaling `InterventionProgram` relative edits after pre-`t_int` parameter shifts
- **Location:** `src/sensitivity.jl:680-720` (specifically line 711)

### 11. `centered_da_mcmc` and `asis_sellke_mcmc` do not guard against re-entry into `S` (SIRS), causing mid-MCMC threshold reconstruction failures
- **Location:** `src/inference_ncp.jl:1243-1256, 1292-1307`

### 12. Catastrophic cancellation in `survival_laplace(m::InverseGaussianFrailty, H)` for small variance `σ2`
- **Location:** `src/laplace.jl:294-298`

### 13. Artificial discontinuity in `euler_lotka_r` near `R0 = 1` returns growth rates off by up to 1000x
- **Location:** `src/laplace.jl:1413, 1419-1422`

---

## Low Bugs & Doc/Vignette Errors

### 14. `simulate_waning` zeroes hazard increment for `w_speed[i] == 0` even when `waning_curve(0.0) > 0`
- **Location:** `src/waning.jl:364-367`

### 15. `DeterministicSellkeNoise` `is_legacy_lo` heuristic breaks stratification for `lo == 1` and `simulate_lowrank(..., mode = :channel_exact)` (`sub >= 1`)
- **Location:** `src/noise.jl:675-701`

### 16. `lift_interventions` turns anonymous `:anon` atoms into colliding named IDs when lifting across `K > 1` strata
- **Location:** `src/interventions.jl:596`

### 17. `simulate_split_coupled(..., save_path = true)` appends `Inf` to `ts` when `tspan[2] == Inf`
- **Location:** `src/sensitivity.jl:886-890`

### 18. `_dopri5_integrate!` scales minimum step, rootfinding time tolerance, and failure check by `abs(t)` / `abs(t1)`
- **Location:** `src/solvers/hybrid.jl:420, 462, 500`

### 19. Stale `driven_flux[n, pos]` in `to_volterra_flln` when pass-2 total rate drops to `0.0`
- **Location:** `src/volterra_limits.jl:533-543`

### 20. Documentation inaccuracy in `docs/src/vignette_nonmarkovian.md`
- **Location:** `docs/src/vignette_nonmarkovian.md:5`

---

## Performance & Inefficiencies

1. `src/lowrank_epn.jl:770` (`build_epn(::MultiLayer, ...)`): materializes `O(N^2)` dense graph when `β_global > 0`.
2. `src/waning.jl:494, 532` (`simulate_waning`): `O(I)` `findfirst` linear scan per recovery.
3. `src/volterra_limits.jl:524` (`to_volterra_flln`): per-step `Dict{Int, Float64}` allocation.
4. `src/convert.jl:1761, 1764`, `ext/SellkePDMPExt.jl:97, 110`, `ext/SellkeJumpProcessesExt.jl:100, 125`: per-RHS vector allocations.
5. `src/waning.jl:801-802` (`waning_flln`): duplicate `N_tot` computation/check.
