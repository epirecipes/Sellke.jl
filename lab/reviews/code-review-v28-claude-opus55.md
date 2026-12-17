# Round 28 audit: Slice B and shared diff `577ab27`

**I confirmed nine bugs: 1 High, 4 Medium and 4 Low.**
- **Most serious:** B-H1. `SellkeHybrid(ThinningInversion(...))` can infect every remaining susceptible when two events share a time.
- **R27 regressions:** B-M3, B-M4 and B-L3.
- **Siblings R27 missed:** B-M2 and B-L4.

**Nothing has been run.** Julia and Python were both blocked in this session. Every trace is worked out by hand from the source at `HEAD` and the installed Distributions/StatsFuns source, so run the reproducers before merging fixes. I changed no files and did not open the other Round 28 reports.

## 1. Coverage

| File | Status |
|---|---|
| `src/adapter.jl` | CLEAN — 0 bugs found |
| `src/classify.jl` | CLEAN — 0 bugs found |
| `src/contact.jl` | CLEAN — 0 bugs found |
| `src/dsl.jl` | CLEAN — 0 bugs found |
| `src/interventions.jl` | CLEAN — 0 bugs found |
| `src/metadata.jl` | CLEAN — 0 bugs found |
| `src/problem.jl` | CLEAN — 0 bugs found |
| `src/stratify.jl` | CLEAN — 0 bugs found |
| `src/solvers/discrete.jl` | B-M2, B-L1, B-L2 |
| `src/solvers/final_size.jl` | CLEAN — 0 bugs found |
| `src/solvers/hybrid.jl` | B-H1, B-M1 |
| `src/solvers/individual.jl` | CLEAN — 0 bugs found |
| `src/solvers/network.jl` | CLEAN — 0 bugs found |
| `src/solvers/order_stat.jl` | CLEAN — 0 bugs found |
| `src/solvers/rtc.jl` | CLEAN — 0 bugs found |
| Shared Diff `577ab27` (22 files) | B-M3 (`distributions.jl`), B-M4 (`laplace.jl`), B-L3 (`gradients.jl`), B-L4 (`waning.jl`); B-M2 is an incomplete R27 fix |

**R27 items you asked me to check**

| Item | Result |
|---|---|
| `h_exp_buf` threading, `Λ_val/Λ_exp` sync, `total_Λ` rebasing, `local_w_exp` | No defect found |
| `sub_id = 3` coordinates | Correct in `SellkeIndividual`, never ported to `SellkeDiscrete` (B-M2) |
| `auto_influx_end` in FLLN/FCLT | No defect found |
| `_waning_adapt_gl4` | Sound, but one path still bypasses it (B-L4) |
| `MultiHitThreshold` branches | Plain-float values check out; the Dual shape tangent is truncated in the tail (B-M4) |
| `_expm_row_bigfloat`, `_safe_mh_log_alpha`, `orig_rx_idxs` | No defect found |

## 2. Summary counts

| Severity | Slice B | Additional Shared Diff | Total |
|---|---|---|---|
| Critical | 0 | 0 | 0 |
| High | 1 | 0 | 1 |
| Medium | 2 | 2 | 4 |
| Low | 2 | 2 | 4 |
| Doc | 0 | 0 | 0 |
| **Total** | **5** | **4** | **9** |

## 3. Detailed findings

### Part 1: Slice B

#### B-H1 (High): ThinningInversion infects all remaining susceptibles when events tie

- **Location:** `src/solvers/hybrid.jl:3534` (candidate list), `3540–3546` (fires directly), `3686–3690` (firing path never pops the pool).
- **Origin:** pre-existing. The R23-H6 drain was restricted for `CHVInversion` but not for `ThinningInversion`.
- **Root cause:**
  - Thinning picks events by rejection, so pool thresholds are never consumed, yet `_accum_thinning_Λ!` keeps growing `Λ[g]`.
  - Pools exist whenever a driven species has `[infectivity]` or a kernel (`5165–5180`).
  - When an iteration starts with `t_limit == t`, the drain compares an unconsumed threshold with `Λ[g]` and fires. The threshold never advances, so it fires again.

```julia
rn = @sellke_network begin
    @species I(t) [infectivity = Dirac(1.0)]
    β / N, S + I --> E + I
    ~ Dirac(1.0), E --> I
    γ / (1 + I), I --> R
end
p = SellkeProblem(rn, [:S => 100, :E => 2, :I => 10, :R => 0], (0.0, 1.5),
                  [:β => 1.12, :γ => 1e-6, :N => 112.0])
solve(p, SellkeHybrid(ThinningInversion((xc, u, a, b) -> 200.0)); seed = 1)
```

The bound is valid: the total rate never exceeds about 31.4.

**Trace**
1. Both E founders are due at t = 1.0. S is a `:lazy_ord` pool with `init_Q_next = Exp(1)/100` (`individual.jl:1005`).
2. Thinning runs correctly on (0, 1), and `Λ_S(1) = 0.01 × 10 = 0.1`.
3. The first E→I fires at t = 1.0. The next iteration has `t_auto = 1.0 = t`, so it enters the drain.
4. `init_Q_next ≤ 0.1` with probability 1 − e⁻¹⁰ ≈ 0.99995. S→E fires, the threshold stays put, and this repeats until S = 0.

- **Observed:** S(1.0) = 0.
- **Expected:** S(1.0) ≈ 100e^(−0.1) ≈ 90.5, with only the two E→I moves at t = 1.0.
- **Also triggered by:** one E founder with `t_end = 1.0`.

**Fix:** `thresh_gids` is always empty under Thinning (`5095–5097`), so this turns the drain off there.
```julia
cand_gids = is_aggregate_inverter ? thresh_gids : (1:nG)
```

#### B-M1 (Medium): a re-entrant with a zero threshold draw is infected at zero hazard

- **Location:** `src/solvers/hybrid.jl:3540–3546`, with `src/solvers/individual.jl:1261`.
- **Origin:** pre-existing gap in the R22-M1 / R23-H6 zero-hazard guard.
- **Root cause:** `_insert_reentrant!` sets `q = Λ[gid] + inc_q`, so a zero draw gives `q == Λ[g] > 0`. The test `q_next > 0.0 || Λ[g] > 0.0` then fires without evaluating the hazard. `SellkeIndividual` skips zero-hazard groups (`individual.jl:1781–1796`).

```julia
rn = @sellke_network begin
    β / N, S + I --> 2I, [threshold = Geometric(0.3)]
    ~ Dirac(1.0), I --> R
    ~ Dirac(1.0), R --> S
end
p = SellkeProblem(rn, [:S => 1, :I => 1, :R => 0], (0.0, 2.0), [:β => 1.0, :N => 2.0])
solve(p, SellkeHybrid(CalendarTimeInversion()))
```

**Trace** (founder draws ≥ 1, p = 0.7; re-entrant draws 0, p = 0.3)
1. `Λ(1) = 0.5`, and I→R at t = 1 leaves no infectives.
2. R→S at t = 2 = `t_end` inserts `q = 0.5 = Λ`.
3. The next iteration has `t_limit == t`, so S→I fires with I = 0.

- **Observed:** (S, I, R) = (1, 1, 0).
- **Expected:** (2, 0, 0). The same tape with `t_end = 3` does give S = 2.
- **Wider effect:** with two founders re-entering together, the tie occurs for any `t_end`, and a finished epidemic restarts.
- **Scope:** CalendarTime, Quadrature, Analytic, and CHV threshold groups. This breaks the contract in `test_review_v22_regressions.jl:74–92`.

**Fix:** fire directly only when `q_next < Λ[g]`. On equality set `need_h_eval = true`, so the existing check at 3576–3601 decides. Line 3570 skips that check for `AnalyticInversion`, which should instead probe `cum_hazard_fn(u, g, t, nextfloat(t)) > 0`.

#### B-M2 (Medium): SellkeDiscrete never received the R27-H2 two-stage outcome draw

- **Location:** `src/solvers/discrete.jl:2522–2525` (gate), `1568–1578` and `1739–1749` (selection).
- **Origin:** incomplete R27-H2 fix. `code-review-v27-combined.md:37` asks to "port counter-distinct `use_l1_B` selection to `discrete.jl:1495,1666`", but `577ab27` leaves the gate unchanged.
- **Root cause:** the `allunique(g.outcome_dests)` condition turns off canonical selection when two reactions share a destination. Discrete then draws in reaction order, while `SellkeIndividual` (`1963–2028`) draws the destination first and the counter variant at `sub_id = 3`.

**Failing input:** the repo's own network (`test_review_v26_regressions.jl:157–173`), comparing `SellkeIndividual()` with `SellkeDiscrete(dt = …)` on the same seed. Discrete's weights are [I+C: 1/4, R: 1/2, I: 1/4]; Individual's are [I: 1/2, R: 1/2].

| Branch draw u | Individual | Discrete |
|---|---|---|
| 0 to 1/4 | I | I (with C) |
| 1/4 to 1/2 | I | **R** |
| 1/2 to 3/4 | R | R |
| 3/4 to 1 | R | **I** |

- **Observed:** half of all infections are routed differently, for every `dt`.
- **Expected:** the docstring (`discrete.jl:57–58`) promises Discrete "converges pathwise to continuous-time `SellkeIndividual()` as `dt -> 0`". The outcome probabilities are correct; only the coupling is broken.

**Fix:** drop the `allunique` condition and port the two-stage draw to both sites. `h_buf` must then also be evaluated when a group has duplicate destinations, not only for trees or saved events.

#### B-L1 (Low): MultiLayer permanently drops a re-entrant from the global heap

- **Location:** `src/solvers/discrete.jl:3452–3460`, with `3058–3070` and `3079–3086`.
- **Origin:** pre-existing.
- **Root cause:** the re-entry key `Q − A = e/α + A_glob` can round to `A_glob`. The node is then popped and fails the reached test, and both of its keys stay `Inf`.

**Failing input:** S→E by infection, then `~ Dirac(3.0)` E→I, `~ Dirac(1.0)` I→R, `~ Dirac(1.0)` R→S. S has `[susceptibility = Dirac(1e30)]`, as in `test_review_v23_regressions.jl:204`. Use N = 2, node 1 infected, `dt = 1`, and `MultiLayer(2, [(groups=[[1],[2]], β=1.0)]; β_global=1.0)`.

**Trace**
1. Step 0→1: `A_glob = 0.5`, node 2 enters E, node 1 recovers.
2. t = 2: node 1 re-enters with key `0.5 + ~1e-30 = 0.5`.
3. Step 2→3: there is no new pressure, but 0.5 ≤ 0.5 pops it. The test `0 ≥ ~1e-30` fails and the node is lost.
4. Step 4→5: node 2 is infectious and `A_glob = 1.0`.

- **Observed:** node 1 is never infected.
- **Expected:** node 1 is infected, since its dose of 5e29 far exceeds e. `SellkeNetwork` handles this case (`network.jl:786–801`).

**Fix:** when the reached test fails, set the node's `gh` key to `nextfloat(A_glob)`. The loop still terminates, and the node is rechecked once pressure grows.

#### B-L2 (Low): Households infects a re-entrant with zero force of infection

- **Location:** `src/solvers/discrete.jl:4626–4637`, with `4107` and `4192`.
- **Origin:** pre-existing sibling of B-L1.
- **Root cause:** `Q[j] = A_glob + A_hh[h] + e/α` can round to the current pressure. The pop loop is not conditioned on new pressure, so equality counts as a crossing.

**Failing input:** the B-L1 model with `Households([1, 1]; β_global = 1.0)`.

**Trace**
1. Node 1 re-enters at t = 2 with `Q = 0.5 = A_glob`.
2. Step 2→3: node 2 is still in E, so no pressure is added.
3. `val_top ≤ A_glob` and `qi ≤ A_glob + A_hh[h]` both hold by equality, so node 1 is infected.

- **Observed at t = 3:** S = 0, E = 2.
- **Expected:** S = 1, E = 1.

**Fix:** run the loop only if global pressure was added this step (the condition at 4581). Changing only the reached test would make the outer `while` spin, because `sync_inactive_key!` restores the same key.

### Part 2: Additional Shared Diff outside Slice B

#### B-M3 (Medium): `LogNormal(μ, 0)` mass is counted twice in the Volterra and waning limits

- **Location:** `src/distributions.jl:1109–1111` and `1168–1170`, versus the fallthroughs at `846`, `943–948` and `1439`.
- **Origin:** R27 regression (R27-M3 / R27-L10).
- **Root cause:** R27 made `_safe_ccdf` and `_safe_cdf` put the atom at `exp(μ)`. `_safe_logcdf`, `_safe_logcdf_strict` and `_safe_logccdf` still use Distributions' rule, `log(t) == μ`. Float64 `log(3.0)` is slightly high, so `exp(μ) = 3.0000000000000004`. At t = 3.0, `_safe_ccdf` says "not yet" (1.0) while `_safe_logcdf` says "already" (0.0).

```julia
waning_flln(0.0, LogNormal(log(3.0), 0.0), ExponentialWaning(0.0), (0.0, 4.0);
            S0 = 0.0, I0 = 1.0, dt = 1.0)
```

**Trace:** `_dist_interval_mass` (`volterra_limits.jl:113–140`) uses the log-CDF branch on [2, 3] and the survival difference on [3, 4]. Each returns 1.

| t | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| `S_init` | 1 | 1 | 1 | 1 | 0 |
| Recovery mass in interval ending at t | – | 0 | 0 | **1** | **1** |
| I + R | 1 | 1 | 1 | **2** | **2** |

- **Observed:** total mass 2.0 from t = 3.
- **Expected:** 1.0 throughout. The docstring (`waning.jl:1064`) says it "Conserves total population mass". Before R27 it did.
- **Same error in `to_volterra_flln`:** `~ LogNormal(log(3.0), 0.0), I --> R` from I = 10 ends with R(4) = 20.

**Other symptoms of mismatched helpers**
- `_logcdf_strict_ad` (`diagnostics.jl:1063–1067`) returns 0.0 for Float64 but −Inf for Dual at x = 3.0.
- R27-M10 improved Weibull `_safe_ccdf` but not `_safe_cdf`. For `Weibull(1e16, 1e100)` at `prevfloat(1e100)` the two sum to 0.969. This only matters for extreme shapes.

**Fix:** add this branch to the three log helpers, and derive Weibull `_safe_cdf` and `_safe_logcdf` from `_safe_logccdf`.
```julia
elseif d isa LogNormal && Float64(d.σ) == 0.0
    return t >= exp(Float64(d.μ)) ? 0.0 : -Inf   # strict version: t > v; logccdf: t < v
```

#### B-M4 (Medium): the `MultiHitThreshold` Gamma tail branch truncates the shape derivative

- **Location:** `src/laplace.jl:937–951` (break at 948).
- **Origin:** R27 regression (R27-M9). The same break at `1456` in `remaining_susceptibility_var` is pre-existing.
- **Root cause:** the convergence test looks only at the primal. For a Dual α with an integer primal, a term can have primal 0 but a nonzero tangent, so the loop stops early.

```julia
ForwardDiff.derivative(a -> effective_hazard(MultiHitThreshold(Gamma(a, 1.0)), 60.0), 1.0)
```

**Trace**
1. α = Dual(1, 1) skips the exact fast paths, which require a plain number.
2. z = 60 > 50 selects the asymptotic branch.
3. At m = 1, `term = Dual(0, 1/60)`. Its primal is 0, so the loop breaks with `R = Dual(1, 1/60)`.

| Function | Observed | Expected | Error |
|---|---|---|---|
| `effective_hazard` | −0.0166667 | −e⁶⁰E₁(60) = −0.0163977 | 1.6% |
| `remaining_susceptibility_var` | −2.77778e-4 | −2.68953e-4 | 3.3% |

Before R27, `effective_hazard` went through `_gamma_logq_ad`, which was correct.

**Fix:** use `_dual_abs_le(term, 1e-16 * abs(_primal_f64(R_val)))` at both breaks, as `diagnostics.jl:1494` already does.

#### B-L3 (Low): message passing silently returns "no infection" when rates overflow

- **Location:** `src/gradients.jl:1462` and `1465`; guard at `1500–1513`.
- **Origin:** R27 regression (R27-L3). The old guard summed raw rates, got `Inf` and threw. R27 fixed the guard but not `rhs!`.

```julia
network_sir_message_passing([0.0 0.0; 1e308 0.0], [1e308, 0.0], [1], (0.0, 1e-309))
```

**Trace**
1. The guard computes 0.1 + 0.1 = 0.2 and passes.
2. Line 1465 computes `-(1e308 + 1e308) = -Inf`. Later RK4 stages mix ±Inf, so `y` becomes NaN.
3. In `record_row!`, both comparisons with NaN are false, so `log_S` stays 0.

- **Observed:** S = 1.0, `expected_infected = 0.0`.
- **Expected:** S = 1 − ½(1 − e^(−0.2)) = 0.909365, `expected_infected = 0.090635`.
- **Why the test misses it:** the R27 test (`test_review_v27_regressions.jl:415–419`) uses zero γ and single in-edges.

**Fix:** pass `rhs!` pre-scaled rates (`_lr_safe_prod2(h_sub, w)` and `_lr_safe_prod2(h_sub, γ)`) and take a unit RK4 step. Also throw if `y` is non-finite.

#### B-L4 (Low): `simulate_waning` with `infectivity` still misses late onsets

- **Location:** `src/waning.jl:547–583`.
- **Origin:** missed sibling of R27-H7.
- **Root cause:** this path keeps its own quadrature (or the QuadGK backend) and never checks panel endpoints, unlike `_waning_adapt_gl4`.

```julia
simulate_waning(0, 1, 1e6, Dirac(1.0),
    CallableWaning(a -> clamp(1000.0 * (a - 0.2495), 0.0, 1.0)), (0.0, 0.25);
    R0_init = 1, dt_max = 0.25, infectivity = a -> 1.0)
```

**Trace**
1. The last panel [0.21875, 0.25] has its largest node at 0.24783. The refined half-panel reaches 0.248915, and QuadGK's first rule reaches 0.248932.
2. All are below the onset at 0.2495, so the integral is 0.
3. The true hazard is 5e5 × 1.25e-4 = 62.5.

- **Observed:** `total_reinfections = 0`.
- **Expected:** 1 (almost surely). You get 1 with `dt_max = 0.01`, or with `infectivity = nothing`, which is the same model.
- **Limits:** R27-H7's own ramp (onset 0.24) is not missed here. The onset must fall in roughly the last 0.4% of a step.

**Fix:** use `_waning_adapt_gl4(g_inf, t_a, t_b)` for this path, and as a fallback when a backend returns 0.

## 4. Non-bug performance and hygiene notes

- **Repeated work:** `_pick_fired_rx` allocates a temporary vector per call (`individual.jl:105–110`). `hybrid.jl:2211–2224` does an extra hazard evaluation. `_sample_glob_donor_me` scans all N nodes while exponent overflow is active.
- **Caching:** the result of `_get_multilayer_net_scaled` is not cached when scaling applies.
- **Duplicate logic:** `discrete.jl:4698` recomputes `is_partial_final_hh` with a different formula from line 4547. I found no input where they disagree.
- **Tolerance:** the absolute tolerance in `_waning_adapt_gl4`, `1e-14 * (b - a)`, does not scale with the integrand.
- **Coupling:** `SellkeHybrid` uses a plain outcome draw instead of the canonical Level-1 one (`hybrid.jl:3717–3743`). Its docstring makes no pathwise promise, so I did not count this as a bug.
