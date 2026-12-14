I found no Critical bugs. There is 1 High and 1 Medium regression, both in Round 10's rewrite of `DeterministicSellkeNoise` (`src/noise.jl`), plus 3 Low items.

**How this was verified:** running Julia (`/Users/sdwfrost/.juliaup/bin/julia --project=.`) was refused by this session's permission mode, so nothing was run live. Every counterexample below comes from tracing the exact code path line by line, and each has a snippet you can run to confirm it. L2 is the exception: it is a numerical-analysis estimate. No files were modified and no subagents were used.

## Critical Bugs

None.

## High Bugs

### H1. `DeterministicSellkeNoise`: Round 10's Halton remap stops almost every non-dwell lane from being stratified (regression from `4b2782e`)

**Where:** `src/noise.jl:624–680` (which lane uses which Halton dimension) and `noise.jl:681–687` (the added Cranley–Patterson shift).

**What changed:**
- Round 10 moved most lanes to high prime bases:

  | Lane | Bases |
  |---|---|
  | BRANCH | 137–173 |
  | HET_INF | 179–193 |
  | INIT | 197–223 |
  | THRESH | 227–239 |
  | DONOR | 241–263 |
  | HET_SUS | 269/271 |
  | PERM, REENTRY, CHANNEL, CARRY, PULSE | 277–307 |

- The sequence index is only the within-class rank (`lo`) or the `step`.
- The shift depends only on (class, sub, stage) or (entity, sub, lane), so it is the same for every rank or step.

**Why that breaks stratification:**
- In base p, the radical inverse of n is just n/p for n < p.
- So the first n < p draws in a class are `u_n = frac(u_1 + (n−1)/p)`.
- That is a monotone sweep in infection/agent order, confined to an arc of length (n−1)/p. An interval of length ≈ 1 − n/p gets no points at all.
- The shift only moves the arc around.

**Before Round 10:** these lanes used bases 3–47 with an injective packed index. Consecutive ranks were consecutive integers, and consecutive steps had strides coprime to the base, so the leading digits cycled and the sample was stratified. The old code did throw for more than 256 steps, which Round 10 fixed.

**This is reached on the default path** of `deterministic_sellke(prob)` / `solve(prob, DeterministicSellke())`:
- **Heterogeneous susceptibility:** `deterministic.jl:98–107` → `SellkeIndividual` (`problem.jl:682–683`) → `individual.jl:664`, which draws `LANE_HET_SUS` with entity = class and step = agent (base 269, constant shift).
  - Also `final_size.jl:339`, now that Round 10 lets `final_size` accept any `AbstractSellkeNoise`.
- **Heterogeneous infectivity:** `order_stat.jl:303` (entity = `pack_entity_id(g_star, rank_g)`, line 265) and founders at `order_stat.jl:510`.
- **`@branch` and multi-route Markov exits:**
  - `distributions.jl:957/971/975` → `draw_categorical` (`noise.jl:288`) → base 137.
  - Choosing a driven outcome (`order_stat.jl:278`, `individual.jl:1320`, `hybrid.jl:2725`) → base 139.
- **Also affected:**
  - generalized thresholds (`individual.jl:668`)
  - donor attribution (`individual.jl:1352/1368`)
  - re-entry thresholds (`individual.jl:763/778`)
  - later dwell stages (bases 13–127) and composite external clocks (bases ≥ 67), to a lesser degree

**Counterexamples:**
```julia
d = DeterministicSellkeNoise()
u = [draw_uniform(d, LANE_HET_SUS, 1, 0, ag) for ag in 1:100]                 # layout of individual.jl:664
maximum(abs.(mod.(u .- u[1], 1.0) .- (0:99) ./ 269))                          # ≈ 0 → one arc of length 0.368
b = [draw_uniform(d, LANE_BRANCH, pack_entity_id(1, r), 0, 1) for r in 1:137]  # branch marks in infection order
maximum(abs.(mod.(b .- b[1], 1.0) .- (0:136) ./ 137))                         # ≈ 0 → monotone sweep
f = [draw_uniform(d, LANE_HET_INF, pack_entity_id(0, k), 2, 1) for k in 1:5]   # 5 founders (order_stat.jl:510)
# all within an arc of 4/191 ≈ 0.02 → every founder gets the same infectivity quantile
```

**Impact:**
- **Frailty mean:** with `[susceptibility = Gamma(2.0, 0.5)]` (mean 1) and S0 = 100, the frailty sample covers only a 37% quantile arc. Its mean lands anywhere from ≈0.38 to ≈1.73, decided by the hash `_det_cp_shift(1, 0, LANE_HET_SUS, 0)`. R0 and the final size scale with it.
- **Death counts:** an SIR with a 10% death route and about 50 infections gets its deaths as one contiguous block of infection ranks. The count can be anywhere from 0 to 14 (expected 5).
- **Founders:** with over-dispersed infectivity, all initial infectives share one quantile.
- **Larger populations:** for large N the overall sample recovers once a class has several multiples of p draws. The first ~p cases per class are still swept in order, so the early epidemic is distorted.

**Why tests miss it:** Round 10's own test (`test/test_review_v10_regressions.jl:66–75`) runs exactly this heterogeneous-susceptibility path at S0 = 300, but only checks the return code and conservation.

**Variant from the same remap:** when the entity is the agent and step = 1, the shift is keyed on the agent's id. Each agent then gets its own hashed shift, so draws behave like independent random numbers instead of a stratified set. Before Round 10 this was a stratified sequence φ_b(i). This shows up when a `DeterministicSellkeNoise` is passed explicitly:
- `waning.jl:284`: `LANE_HET_SUS`, where seq_idx is 1 for every agent.
- `waning.jl:294`: `LANE_Q_IND`, when `n_sus = 0`, or when `class_n_sus` is set and i is past its end.
- `waning.jl:310`.
- `lowrank_epn.jl:190/507/672/701`.

**Fix direction:** use digit-scrambled Halton or Sobol' sequences per lane (or restore low bases for lanes that only need one dimension), and never key the shift on the agent index.

## Medium Bugs

### M1. `LANE_Q_IND` fallback gives two agents identical thresholds for secondary exit groups (the Round 10 `sub_id ≠ 0` fix is incomplete)

**Where:** `noise.jl:645` sets `seq_idx = (s == 1 && lo > 1) ? lo : max(1, s)`. The dimension and shift (`646–647`) don't depend on `step`.

**What goes wrong:**
- Round 10 sends sub_id ≥ 1 to this fallback (`noise.jl:718`, `746–748`).
- Per-agent pools call `draw_exp(noise, LANE_Q_IND, c_idx, g_loc−1, ag)` (`individual.jl:671`).
- For class c ≥ 2, agents 1 and c both get seq_idx = c, and index 1 is never used.
- So those two agents get bit-identical thresholds for every secondary exit group. This contradicts the comments at `noise.jl:715–717` ("clocks never collapse onto identical thresholds") and `noise.jl:746` ("Injective").

```julia
d2 = DeterministicSellkeNoise(; class_n_sus = [10, 10])   # what DeterministicSellke builds (deterministic.jl:55–58)
draw_exp(d2, LANE_Q_IND, 2, 1, 1) == draw_exp(d2, LANE_Q_IND, 2, 1, 2)   # true (seq_idx 2, base 29, same shift)
```

**When it triggers:** two or more driven classes where class ≥ 2 has an extra `:role` exit group. Each non-infection exit gets its own group (`individual.jl:226–231`), e.g. S1/S2 with vaccination. It occurs under any of these:
- `engine = :individual` or `engine = :hybrid` (`deterministic.jl:84–87`).
- `:auto` whenever there is any `@flow`, `@interventions`, `@infectivity` or time-dependent rate. That routes to `SellkeHybrid(CalendarTimeInversion())` (`deterministic.jl:90–93`), whose per-agent pools are built at `hybrid.jl:3578, 3733–3739`.

**Effect:** forced simultaneous exits. For classes under 29 agents, the vaccination quantiles also sit on one arc (the H1 mechanism).

## Low Bugs & Doc/Vignette Errors

### L1. `waning_flln` zero-length run reports the wrong force of infection (Round 10 regression)

- The `t1 == t0` early return (`waning.jl:720–725`) gives `foi = β·I0`. The normal path uses `β·I/N_tot` (`waning.jl:777, 837`).
- It also skips the `N_tot > 0` check at `waning.jl:769`.

```julia
waning_flln(0.5, Exponential(5.0), ExponentialWaning(0.1), (0.0, 0.0); S0 = 990, I0 = 10).foi    # [5.0]
waning_flln(0.5, Exponential(5.0), ExponentialWaning(0.1), (0.0, 1.0); S0 = 990, I0 = 10).foi[1] # 0.005
```

### L2. Weibull `dwell_laplace` loses accuracy for small shape α (estimated analytically, not executed)

**Where:** `laplace.jl:1192–1213`.

**Why:**
- The trapezoid step `h_z = clamp(0.2σ_z, 1e-3, 0.2)` is chosen from the curvature at the peak.
- But the integrand `exp(z − e^z − sθ e^{z/α})` is only analytic in the strip |Im z| < απ/2.
- So the aliasing error scales like e^{−π²α/h}.

**Estimated errors:**

| Case | Step h | Absolute error |
|---|---|---|
| `Weibull(0.1, 1)`, s = 0.01 | ≈ 0.163 | ≈ 2e-4 (rigorous bound ≤ 5e-3) |
| `Weibull(0.05, 1)`, s = 1e-6 | 0.2 | ≈ 5e-3 |
| α ≥ 0.3 | — | negligible |

The Round 9 Gauss–Legendre code it replaced did not have this limit.

**Check and fix:** compare against `quadgk`. Capping the step at about h ≤ 0.25α fixes it.

### L3. Docs: `docs/src/index.md:29` puts the cavity vignette in the wrong part

Round 10's rewrite lists "network cavity" under Parts V–VI (vignettes 19–26). It is vignette 14, in Part III (`vignettes/index.qmd:43`), and line 28 (Parts III–IV) leaves it out.

## Performance & Inefficiencies

- **P1. Building deterministic thresholds costs O(N²).**
  - `_harmonic_threshold(k, N)` (`noise.jl:541–547`) is O(k) and runs once per agent: `noise.jl:737/739`, called via `individual.jl:663–671` and `final_size.jl:338–340`.
  - That is about N²/2 operations, roughly 5·10⁹ at N = 10⁵.
  - Use `digamma(N+1) − digamma(N−k+1)` or cumulative sums instead. This was flagged in Round 10 and is still present.
- **P2. `simulate_waning` scans every agent at every step.**
  - The crossing scan (`waning.jl:431–454`), the threshold decrement (`458–461`) and `total_s_eff` (`342–350`) are all O(N) per step or event.
  - With an infectivity kernel, `hazard_inc` evaluates `foi_at`, itself an O(n_I) loop, at 4 points per agent (`320–329`, `369–376`), giving O(N·n_I) per step.
  - Naive susceptibles all share one hazard, so they could sit in a sorted pool against one shared clock instead.

## Summary Verdict

**Round 10 is largely sound outside `noise.jl`.** These fixes checked out:
- **`laplace.jl`:** golden-section valley refinement; slope-based `diagnose_frailty_vs_multihit`.
- **`hybrid.jl`:**
  - `_QuadGroupIntegrand`
  - CHV `tol_g`
  - aggregate entity ids (ranks start at 1, so there is no aliasing)
  - absorption check before MaxIters
  - intervention sorting
- **Network / discrete / individual solvers:** MultiLayer `q_top < Inf`, ULP tolerances, initial-node selection, SIS ordering, `:combined` tree gating.
- **`volterra_limits.jl`:** reaction counters and competing-exit weights.
- **Inference and oracle guards:** NCP guards; the 3-argument `discrete_oracle_propagate`; `_verify_linear_sir_hazard`.
- **`deterministic.jl` / `waning.jl`:** the `qmc_ensemble` guard; the `SellkeWaning` β scaling and `next_replicate`; `ExponentialWaning(0)`; `_build_save_grid`.
- **`convert.jl` / `problem.jl` / `adapter.jl`:** `surrogate_rates_composite`; `DiscreteProblem` `dt`; partial `remake(u0 = …)`; `_species_symbol`.
- **Classification and low-rank:** the `@susceptibility` guards in `classify` and `final_size`; the `build_epn` skip.
- **`sensitivity.jl`:** retrospective pulse stripping; `compare_interventions` / `compare_couplings`; `observed_signal` replay; the `coupled_fd_gradient` guard.
- **`gradients.jl`:** the saltation ψ Taylor coefficients.
- **`oracles.jl`:** the feasibility search, negative boundary derivatives, and the uniformization tail bound.
- **Docs and vignettes:** the `ext/` docstring moves; vignette 29's "five regimes".

**Candidates ruled out:**
- The cross-group grouping in `loglikelihood_jump_path` is a coherent net-change likelihood.
- `DeterministicSellke` on `@susceptibility` models throws cleanly rather than giving a wrong answer.

**Main risk:** H1. The remap fixed the >256-step crash and the competing-dwell collapse, but `deterministic_sellke` is no longer representative for models with heterogeneity, branching or multiple routes when classes are smaller than ~300, and the early epidemic is distorted at any size. Stochastic `SellkeNoise`, `QMCSellkeNoise` and the Gaussian NCP noise are not affected.

**Before triage:** please run the snippets above, since none of them ran here. A grep also briefly showed three constructor lines from the untracked `lab/reviews/code-review-v11-codex-gpt63astra.md`. I didn't read that report, so these findings are independent of it.
