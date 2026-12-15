## Round 13 audit report — Sellke.jl at `92e28c6`

I found no Critical or High bugs, one Medium bug, one Low bug and no doc or vignette errors.

The Medium bug is that the Round 12 fix R12-H9 is incomplete. It made `DiscreteNonParametric` ages exact on the single-exit path only. The sibling paths still silently get initial ages and `@branch` choices wrong when a dwell has a large finite upper cap. The Low bug is a small regression from the Round 12 `ncp_smc` change.

**How this was checked:** I could not run Julia in this session (running `julia` was denied). Every finding comes from reading the code and working the math by hand. The snippets show the values I expect from that working; I have not run them, so please confirm each one before fixing. I did not modify any files.

**Coverage:**
- **Round 12 diff:** every file in it.
- **Read in full:** `diagnostics.jl`, `individual.jl`, `distributions.jl`, `waning.jl`, `lowrank_epn.jl`, `inference_ncp.jl`, `observations.jl`, `noise.jl`, `order_stat.jl`, `rtc.jl`, `final_size.jl`, `network.jl`, `contact.jl`, `gradients.jl`, `discrete_methods.jl`, `laplace.jl`, `oracles.jl`, `deterministic.jl`, `volterra_limits.jl`, `rare_events.jl`, `experimental.jl`, `tree.jl`, all of `ext/`, and all of `docs/src/`.
- **Read in part:** `hybrid.jl`, `discrete.jl` (lines 1–565 and 821–1618), `sensitivity.jl`, `convert.jl`, `problem.jl` and `interventions.jl`.
- **Vignettes:** I read vignette 16 in full and checked the formulas and numerical claims in 01, 04, 09, 16, 17, 23, 27 and 28.
- **Not read in depth:** `classify.jl`, `adapter.jl`, `dsl.jl`, `stratify.jl`, `metadata.jl`, `plotting.jl`, the network and household sections of `discrete.jl` (about lines 1620–3148), and most vignette prose.

## Critical Bugs

None found.

## High Bugs

None found.

## Medium Bugs

### M1. R12-H9 is only partly fixed: with a finite cap, the age quadrature ignores the scale hint, so it never sees mass near age zero

This is the same kind of defect as R12-H9, which Round 12 rated High. You may want to rate it the same way.

**Where:**
- `src/distributions.jl:1387-1388`, in `_build_age_density_table`. When the cap is finite, the code uses `u -> t_cap * density_fn(t_cap * u)` on 32 equal panels. The scale hint `s_eff` (line 1385) is only used when the cap is infinite. The inverse step at 1446–1448 matches this.
- `src/distributions.jl:1601-1603`, in `_integrate_exp_surv`. It computes `t_cap * _quad_01(u -> exp(-r*t_cap*u) * ccdf(d, t_cap*u), 12)`. It has no exact `DiscreteNonParametric` branch, unlike the R12-fixed sampler at 1515–1574.
- Callers that are still affected:
  - the generic single-exit path (1581–1585)
  - multi-clock `:competing` (1742–1755)
  - `:branching` weights (1760–1761)
  - `:composite` (1770–1791)
  - `AgeDensity(f)` with a finite `max_age` (1810, and `src/solvers/discrete.jl:306`)

**Why it fails:**
- The first Gauss–Legendre node on [0, 1] is `_GL32_NODES[1] = (1 − z₁)/2 ≈ 1.368e-3` (lines 450–482).
- So the smallest age the table ever samples is about `t_cap · 1.368e-3 / 32 ≈ 4.3e-5 · t_cap`. For `_quad_01(·, 12)` it is about `1.14e-4 · t_cap`.
- With `t_cap = 1e6`, nothing below age ≈ 43 (or ≈ 114) is ever looked at.

**Example A — `:branching` weights under `GrowthAge(0.1)`:**
- Branch 1 is `DNP([1, 1e6], [1-1e-9, 1e-9])`, the exact distribution used in R12-H9. Branch 2 is `Exponential(1)`. Both have probability 0.5.
- The true integral for branch 1 is ∫e^{−0.1a}S₁(a)da ≈ (1 − e^{−0.1})/0.1 = 0.9516.
- The code computes about e^{−11.4}·1e-9·(weight) ≈ 3e-12.
- So the true chance of branch 1 is 0.476/(0.476 + 0.455) ≈ 51%. The code gives about 3e-12, so every founder is silently routed to branch 2.
```julia
d = DiscreteNonParametric([1.0, 1e6], [1 - 1e-9, 1e-9])
Sellke._integrate_exp_surv(d, 0.1)   # expected ≈ 3e-12; true ≈ 0.9516
```

**Example C — single exit, not DNP:**
- The dwell is `truncated(Gamma(5,1), 0, 1e6)` with `:equilibrium` initial ages.
- Panel 1 only sees ccdf(42.75) ≈ 4e-14, and the ccdf underflows to zero in panels 2–32. The table's total mass is about 4.5e-12, which is small but positive, so no error is raised.
- The bisection then lands at age ≲ 1e-7. The equilibrium start silently becomes a `:fresh` start: the mean residual dwell is E[D] = 5 instead of E[D²]/(2E[D]) = 3.
- The same distribution without truncation, `Gamma(5,1)`, has an infinite cap and works correctly.
```julia
d = truncated(Gamma(5.0, 1.0), 0.0, 1e6)
ages = [Sellke._sample_euler_lotka_single(SellkeNoise(1, 1), d, 0.0, UInt64(i), 0) for i in 1:1000]
maximum(ages)   # expected ≲ 1e-7; true equilibrium ages have mean 3
```

The multi-clock `:competing` path fails the same way. For example, `[DNP([1,1e6],…), Exponential(1e9)]` puts about 97% of founder ages in [31250, 1e6), when 99.9% of the true mass is in [0, 1).

**Fix:**
1. In `_build_age_density_table`, also use the rational map `a = s_eff·u/(1−u)` when the cap is finite, restricted to `u ≤ u_cap = t_cap/(t_cap + s_eff)`. Spread the panels over `[0, u_cap]`, and use the same inverse in `_sample_from_age_table`, clamped to `prevfloat(t_cap)`.
2. In `_integrate_exp_surv`, add the exact DNP sum Σ_k S_k·e^{−r·a_k}·(−expm1(−rΔ_k))/r, which is the same `w_v` sum as at 1527–1550. Send other finite-cap distributions through the capped rational map.

## Low Bugs & Doc/Vignette Errors

### L1. `ncp_smc` starting particles pair the exact prior log-density with the clamped point's Jacobian (Round 12 regression)

**Where:** `src/inference_ncp.jl:989-1003`. The clamp is at 586/590. The mismatched values are used in the MH acceptance at 1133–1134.

**Why it fails:**
- For a prior draw θ in `(lo, lo+1e-300)`, `_to_unconstrained` clamps to η = log(1e-300), so `eval_lp_jac` maps back to θ_rt = lo + 1e-300.
- Lines 996–998 keep `lps = logpdf(θ_exact)` but use `ljs = lj_rt` at the clamped η.
- So the stored target is too high by Δ = logpdf(θ_exact) − logpdf(lo + 1e-300).
- For Gamma(α, ·) with α < 1, Δ ≈ (1−α)·log(1e-300/θ). With α = 0.001 and θ = 1e-305, Δ ≈ 11.5. Every move away from that particle has its acceptance cut by about e^{−11.5}, which breaks detailed balance.

**How often:** For `Gamma(0.001, ·)`, about 50% of draws are below 1e-300. Most of those underflow to exactly 0.0, which gives `logpdf = Inf` and takes the consistent fallback branch. Only about 2–3% of starting particles land in the inconsistent window. Such particles usually have negligible likelihood and get resampled away.

**Fix:** In the `isfinite(lp_exact)` branch, fall back to `(θ_rt, lp_rt, lj_rt)` whenever θ_rt does not round-trip to `θs[p]`. Alternatively, lower the clamp floor to `nextfloat(0.0)`.

### Doc and vignette errors

None found within the coverage above. These all check out:
- The `GammaFrailty(0.5)` herd-immunity threshold 1 − 3^{−1/3} = 30.7%.
- The waning fixed-point equation for λ*.
- The P(major outbreak) ordering across Exponential, Gamma and Dirac dwells.
- The rare-event likelihood ratios.
- The DSA likelihood.
- The Ball (1986) recursion.
- The R₀ values stated in the vignettes.

### Checked and dismissed

- **`SellkeDiscrete(:probability)` with several exits** (`discrete.jl:187-240`): it uses independent `−log(1−p_j)` clocks. That is the documented meaning; vignettes 27 and 28 point users to `discrete_competing_exit` for mutually exclusive exits.
- **`waning_endemic_equilibrium` root bracketing** (`waning.jl:743-747`): it could only fail for `R0_reinf` between about 1+1e-12 and 1+1e-6, depending on quadrature error. I can't confirm that without running it.
- **Absolute `+1e-12` flush tolerances** in `waning.jl` and `lowrank_epn.jl`: harmless, because the save-grid points are hit exactly.
- **Retrospective counterfactual ages for random initial conditions:** already guarded at `sensitivity.jl:651-653`.

## Performance & Inefficiencies

These are new; none of them is on the Round 12 list of 7.

1. **Dense matrix exponentials in the CTMC oracle** (`src/oracles.jl:529-546` and `412-413`). `ctmc_sensitivity` builds a dense 2n×2n block matrix and computes the full `exp(tf*M)`, then uses only one row `[p₀, 0]·exp(tM)`. That costs about 8n³ operations and at least 800 MB per matrix at the default `max_states = 5000`. `ctmc_transient(:expm)` also builds the full n×n exponential to read one row. Computing just the row, by uniformization on the block matrix or with a Krylov `expv`, would cost O(nnz·qt).
2. **Repeated `loggamma` calls in `rb_order_stat_logprob`** (`src/rare_events.jl:28-35, 153-161`). It makes about k³/2 `loggamma` calls per call, and it runs once per noise sample (2000 by default). At k = 100 that is about 10⁹ calls. A log-factorial table computed once per call would remove almost all of them.
3. **Allocations in `to_volterra_fclt`'s inner loop** (`src/volterra_limits.jl:867-868, 876, 892, 919, 972`). New arrays and `Dict`s are allocated for every sample path and time step. Allocating the buffers once outside the loops would fix this.
4. **`ball_final_size_exact`** (`src/oracles.jl:603-613`). It builds O(n²) `BigInt` binomials and computes each power `ϕθ^(k+m)` from scratch inside the double loop. Carrying the powers and binomials forward incrementally would be much cheaper; this only matters for n of a few hundred or more.
