# Round 14 Adversarial Correctness Audit — `Sellke.jl` (`HEAD 3546359`)

## Critical Bugs

None.

---

## High Bugs

### H1. `to_volterra_fclt` ignores `p_init0` zero-atom cascades, uses the old `K_init[1] / S_init[1]` formula, and omits `t = 0+` cohort variance
- **Location:** `src/volterra_limits.jl:746-763`, `src/volterra_limits.jl:899-904`, `src/volterra_limits.jl:944-961`
- **Root cause:** Round 13 added instantaneous `t = 0` zero-atom exit propagation (`p_init0`) and fixed `u_eff[a] = u0_f[a] * k.K_init[1]` in `to_volterra_flln` (`src/volterra_limits.jl:482-510`), but `to_volterra_fclt` was not updated:
  1. Line 746 sets `u0_f = Float64.(prob.u0)` directly without cascading `p_init0` downstream. If an upstream stage `E` has `~ Dirac(0.0)` into `I` (`u0 = [S=90, E=10, I=0, R=0]`), `to_volterra_flln` moves 10 into `u0_f[I]`, whereas `to_volterra_fclt` leaves `u0_f[I] == 0.0`, producing **zero** cohort survival variance (`var_i = u0_f[I] * si * qi * (1 - qi) = 0.0`) and **zero** `u_eff_bar` contribution for the entire initial cohort that jumped into `I` at `t = 0`.
  2. Line 752 still computes `u_eff_bar[1][a] = u0a * (k.S_init[1] > 0.0 ? k.K_init[1] / k.S_init[1] : 0.0)`. Because `K_init[1] = inf_fn(0.0) * S_init[1]`, dividing by `S_init[1]` cancels the survival factor and overstates `u_eff_bar[1][a]` by `1 / S_init[1]` whenever `0 < S_init[1] < 1` (e.g., `DiscreteNonParametric([0.0, 2.0], [0.5, 0.5])` doubles initial effective infectivity).
  3. Lines 899–904 initialize `δS_init[a] = 0.0` and `paths[1, :, m_idx] = flln.u[1]` with zero variance at `t = 0+`, missing the exact `t = 0+` binomial survival fluctuation `Var = u0_f[a] * S_init[1] * (1 - S_init[1])` and multinomial zero-atom routing covariance across `p_init0` when `0 < S_init[1] < 1` (yielding `Var(I(t)) = u0 * S(t) * (1 - S(t)/S(0+))` instead of `u0 * S(t) * (1 - S(t))`).
- **Minimal reproducer:**
  ```julia
  using Catalyst, Distributions, Sellke
  rn = @sellke_network begin
      β / N, S + I --> E + I
      ~ Dirac(0.0), E --> I
      ~ Exponential(1.0), I --> R
  end
  prob = SellkeProblem(rn, [:S => 90, :E => 10, :I => 0, :R => 0], (0.0, 5.0), [:β => 0.0, :N => 100.0])
  fclt = to_volterra_fclt(prob; dt = 0.1, n_paths = 400, seed = 1)
  # fclt.sd[:I][11] == 0.0 (and fclt.sd[:R][11] == 0.0), whereas true sd at t=1 is sqrt(10 * exp(-1) * (1 - exp(-1))) ≈ 1.524
  ```
- **Minimal fix:** Extract the `p_init0` cascade into a shared helper used by both `to_volterra_flln` and `to_volterra_fclt` to produce post-cascade `u0_f`; change line 752 to `u_eff_bar[1][a] = u0_f[a] * k.K_init[1]`; in `to_volterra_fclt`, sample the `t = 0+` zero-atom survival and multinomial routing perturbations in topological order over `auto_list` into `δS_init`, `δu`, and `δu_eff` before recording `paths[1, sp, m_idx] = flln.u[1][sp] + δu[sp]`.

---

### H2. `to_volterra_flln` single-pass `p_init0` cascade violates mass conservation on autonomous cycles
- **Location:** `src/volterra_limits.jl:482-501`
- **Root cause:** `to_volterra_flln` explicitly supports cyclic autonomous subgraphs via the within-step linear solve `(I - M_1) x = rhs` (`src/volterra_limits.jl:520-533`). However, the `t = 0` zero-atom loop at lines 482–501 makes only a single pass over `auto_list` (which orders cyclic nodes arbitrarily by species index). If a later node `b` routes `out0 = u0_f[b] * p_init0 > 0` back to an earlier node `a` (or self-loop) that also has `S_init[1] < 1.0`, lines 492–494 add `out0` to both `u0_f[a]` and `u_cur[a]` *after* `a` has already been processed. Then `u_cur[a]` keeps `out0` un-exited at `t = 0`, while at step `n = 1` line 675 evaluates `u0_f[a] * S_init[2]` and `p_init[1, :]` only routes `S_init[1] - S_init[2]` — permanently losing `out0 * (1 - S_init[1])` of total mass.
- **Minimal reproducer:**
  ```julia
  using Catalyst, Distributions, Sellke
  rn = @sellke_network begin
      β / N, S + I1 --> 2I1
      @branch I1 begin
          0.5, ~ Dirac(0.0), I1 --> I2
          0.5, ~ Exponential(1.0), I1 --> R
      end
      @branch I2 begin
          0.5, ~ Dirac(0.0), I2 --> I1
          0.5, ~ Exponential(1.0), I2 --> R
      end
  end
  prob = SellkeProblem(rn, [:S => 80, :I1 => 10, :I2 => 10, :R => 0], (0.0, 2.0), [:β => 0.0, :N => 100.0])
  sol = to_volterra_flln(prob; dt = 0.1)
  # sum(sol.u[1]) == 100.0, but sum(sol.u[2]) == 96.25 (3.75 mass permanently destroyed!)
  ```
- **Minimal fix:** When `has_auto_cycle` (or whenever any `k.S_init[1] < 1.0` on a cycle), solve the exact `t = 0` instantaneous balance `(I - M_0) x_0 = u0_raw[auto_list]` where `M_0[auto_pos[dest], src_i] = k.p_init0[di]` (throwing `ArgumentError` if `abs(det(I - M_0)) <= 1e-12`, i.e., a probability-1 zero-time loop), set `u0_f[a] = x_0[i_a]`, `u_cur[a] = x_0[i_a] * k.S_init[1]`, and route `x_0[i_a] * k.p_init0[di]` to non-autonomous destinations and counters.

---

### H3. `_simulate_discrete_network_graph` double-counts neighbor hazard `λ_in[nb]` on multi-stage infectious transitions (`I1 -> I2`)
- **Location:** `src/solvers/discrete.jl:2366-2445`
- **Root cause:** In Step 3 of `_simulate_discrete_network_graph`, when an infectious node `j` transitions from infectious compartment `src_u` (`κ_old > 0`) to another infectious compartment `dest` (`κ_vec[dest] > 0`):
  1. Line 2366–2370 immediately overwrites `node_comp[j] = dest` and `node_ι[j] = ι_new`.
  2. Lines 2392–2424 remove `j`'s old outgoing hazard from susceptible neighbors `nb`. Whenever `λ_in[nb]` is recomputed from `net.in_neighbors[nb]` — which ALWAYS triggers when `λ_in[nb] == Inf` (e.g., a probability-one edge in `hazard_mode = :probability`) or on floating-point cancellation `λ_in[nb] - h_old <= 0.0` (lines 2406–2423) — the recomputation iterates over all `src_nb` in `net.in_neighbors[nb]`, *including `src_nb == j`*, which ALREADY has `node_comp[j] == dest` and `node_ι[j] == ι_new`, so `λ_in[nb]` already includes `j`'s new hazard `h_new`.
  3. Lines 2427–2445 then unconditionally add `h_new = edge_step_hazard(κ_new, w, ι_j)` to `λ_in[nb]` a **second** time, permanently inflating `λ_in[nb]` by `+h_new` until `inf_nb_count[nb]` hits zero.
- **Minimal reproducer:**
  ```julia
  using Catalyst, Distributions, Sellke
  rn = @sellke_network begin
      p1, S + I1 --> 2I1
      p2, S + I2 --> I1 + I2
      ~ Dirac(1.0), I1 --> I2
      ~ Dirac(2.0), I2 --> R
  end
  # Node 1 (I1, p1=1.0 -> h=Inf) and Node 2 (I1, p1=0.2) both connect to susceptible Node 3
  net = NetworkContact(3, [(1, 3, 1.0), (2, 3, 1.0)]; directed = true)
  prob = SellkeProblem(rn, [:S => 1, :I1 => 2, :I2 => 0, :R => 0], (0.0, 5.0),
                       [:p1 => 1.0, :p2 => 0.3])
  # When Node 1 moves I1 -> I2 while Node 2 is still infectious, λ_in[3] gets Node 1's I2 hazard twice!
  ```
- **Minimal fix:** Exclude `j` in both recompute loops at `src/solvers/discrete.jl:2407` and `2417`:
  ```julia
  for (src_nb, w_nb) in net.in_neighbors[nb]
      src_nb == j && continue
      ...
  ```

---

### H4. `SellkeDiscrete(; hazard_mode = :probability)` misinterprets explicit `~ Exponential(θ)` dwells as per-step probabilities, and `_rx_has_explicit_dwell` mismatches parallel untagged Markov reactions
- **Location:** `src/solvers/discrete.jl:170-243`, `src/solvers/discrete.jl:781-819`
- **Root cause:**
  1. `_validate_discrete_prob_auto_exits` (`src/solvers/discrete.jl:809`) only inspects `pol === :competing || pol === :composite`, skipping `pol === :markov`. However, explicit continuous-time exponential dwells (`~ Exponential(θ), I --> R` or `with_sellke(rn, (:I, :R) => Exponential(θ))`) compile to `spec.policy === :markov` with `spec.rates = [1.0 / θ]` (a continuous-time hazard rate, NOT a per-step probability). Then `_sample_discrete_hop_with_raw` (`src/solvers/discrete.jl:171-242`) interprets `spec.rates[j] = 1.0 / θ` as a per-step probability `p ∈ [0, 1]`: throwing a spurious `DomainError` whenever `θ < 1.0` (`rate > 1`), and silently simulating `Geometric(1/θ)` instead of quantized `Exponential(θ)` whenever `θ >= 1.0` (wrong even at `dt = 1.0` since `1/θ != 1 - exp(-1/θ)`, and off by `1/dt` for `dt != 1.0`). Compare `DiscreteProblem(:probability)` in `src/convert.jl:2184`, which Round 13 fixed using `tr.has_any_auto_override`.
  2. In `_rx_has_explicit_dwell` (`src/solvers/discrete.jl:793-795`), the untagged fallback `(tag === nothing && v.source === src_nm && v.dest === dst_nm)` does NOT check `!(v.rx_tag in all_rx_tags)`. If a compartment has a tagged `~ Gamma(2, 1), I --> R` (`v.rx_tag = :sellke_rx_1`) in parallel with an untagged Markov rate exit `γ, I --> R` (`tag === nothing`), `_rx_has_explicit_dwell` falsely returns `true` for the Markov exit, bypassing `_validate_discrete_prob_auto_exits`.
- **Minimal reproducer:**
  ```julia
  using Catalyst, Distributions, Sellke
  rn = @sellke_network begin
      p_inf / N, S + I --> 2I
      ~ Exponential(0.5), I --> R
  end
  prob = SellkeProblem(rn, [:S => 50, :I => 5, :R => 0], (0.0, 10.0), [:p_inf => 0.3, :N => 55.0])
  solve(prob, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability))
  # Throws DomainError(2.0, "... exit probability must lie in [0, 1]") for ~ Exponential(0.5);
  # for ~ Exponential(2.0) at dt = 0.5, silently uses p_step = 0.5 instead of 1 - exp(-0.25) ≈ 0.2212!
  ```
- **Minimal fix:**
  1. In `_rx_has_explicit_dwell`, compute `all_rx_tags` (or pass it in) and require `!(v.rx_tag in all_rx_tags)` on the `tag === nothing` fallback at line 794.
  2. In `_validate_discrete_prob_auto_exits`, also check `pol === :markov`: if any reaction in `spec.rx_idxs` satisfies `_rx_has_explicit_dwell(adapted, sc, r_idx)`, either throw `ArgumentError` (consistent with `DiscreteProblem(:probability)`) or handle `:markov` with explicit `PassageSpec` by sampling and quantizing `spec.dists` directly in `_sample_discrete_hop_with_raw`.

---

### H5. `from_inact` permanently strands `absorbing_occ` occupants in `SellkeHybrid` / `SellkeDiscrete` when a `:competing`/`:branching`/`:composite` compartment starts all-infinite, gains a competing exit, or pauses and resumes
- **Location:** `src/solvers/hybrid.jl:704-709, 3435, 3532, 3775-3794, 3931-3951` and `src/solvers/discrete.jl:1589-1609, 1734-1754`
- **Root cause:** Round 13 tagged `absorbing_occ` entries with `from_inact::Bool`, setting it `true` only when `_is_auto_spec_inactive(spec)` is true (`spec === nothing`, `:absorbing`, or `:markov` with `total_rate <= 0.0`) and setting it `false` for all other `τ == Inf` draws (including `_carry_event_heap` lines 3435 and 3532). At every intervention, lines 3936–3939 (`hybrid.jl`) and 1739–1742 (`discrete.jl`) skip all entries with `from_inact == false`. This causes three concrete bugs:
  1. A `:competing` exit `~ Dirac(τ_p), I --> R` initialized with `τ_p = Inf` (so `_is_auto_spec_inactive` is `false` and occupants enter `absorbing_occ[I]` with `from_inact = false`) and changed to `τ_p = 2.0` at `t = 5.0` never wakes any initial occupant.
  2. A `:competing` or `:composite` compartment with a chronic exit (`~ Dirac(Inf), I --> R1`) plus a Markov treatment exit `γ, I --> T` initially at `γ = 0.0`: occupants who enter `absorbing_occ[I]` have `from_inact = false` and are permanently immune when an intervention activates `γ = 1.0` (`carry_autonomous = true`), whereas non-chronic occupants in `event_heap` are carried against `γ = 1.0`.
  3. A `:competing`/`:composite` compartment whose exits are paused to `Inf` at intervention 1 (`_carry_event_heap` emits `dropped_occ` with `from_inact = false` at lines 3435/3532) and later restored at intervention 2 never resumes any paused occupant.
- **Minimal reproducer:**
  ```julia
  using Catalyst, Distributions, Sellke
  rn = @sellke_network begin
      β / N, S + I --> 2I
      ~ Dirac(Inf), I --> R
      γ, I --> T
  end
  iv = ScheduledIntervention(5.0, [:γ => 1.0]; carry_autonomous = true)
  prob = SellkeProblem(rn, [:S => 0, :I => 20, :R => 0, :T => 0], (0.0, 20.0),
                       [:β => 0.0, :γ => 0.0, :N => 20.0]; interventions = [iv])
  sol = solve(prob, SellkeHybrid(CalendarTimeInversion()))
  # sol[:I][end] == 20, sol[:T][end] == 0 (all 20 occupants permanently stranded despite γ = 1.0 for 15 time units!)
  ```
- **Minimal fix:** Replace `from_inact::Bool` in `absorbing_occ` and `dropped_occ` with `spec_epoch::Int` (recording the epoch when the occupant entered `absorbing_occ`, matching `_AutoEvent.spec_epoch`). At an intervention: if `_auto_specs_equal(epoch_specs[occ_epoch][u_idx], new_sp)`, skip the occupant (preserving Round 13's guarantee that unrelated interventions never resample chronic `τ == Inf` draws). Otherwise, when `iv.carry_autonomous` (or `old_sp` was inactive), carry the occupant from `old_sp` to `new_sp` (applying newly activated/changed exits from age `t_cur - (t_ent - init_a)` or drawing fresh if `old_sp` had no finite-mass exit), updating its stored `spec_epoch = st.cur_epoch` if still `Inf`.

---

### H6. `SellkeReproductiveNumbersExt` and `build_ctmc_oracle` silently ignore `with_sellke(..., Exponential(θ))` rate overrides
- **Location:** `ext/SellkeReproductiveNumbersExt.jl:48` and `src/oracles.jl:113-127`
- **Root cause:** `with_sellke(rn, (:I, :R) => Exponential(10.0))` attaches a `PassageSpec` that `compile_autonomous_exits` compiles to `spec.policy === :markov` with `spec.rates = [0.1]`, while `prob.system` retains the original Catalyst reaction rate (e.g., `γ = 1.0`).
  1. In `ext/SellkeReproductiveNumbersExt.jl:48`, `spec.policy === :markov && continue` bypasses the Catalyst-vs-Sellke rate verification (lines 61–69), so `basic_reproduction_number(prob)` and `next_generation_matrix(prob)` silently evaluate `prob.system` using `γ = 1.0` instead of `0.1` (10× wrong `R_0`).
  2. In `src/oracles.jl:113-127`, `_is_pure_markov(prob)` checks `all(sp -> sp.policy === :markov || sp.policy === :absorbing, values(auto_specs))` without checking `_get_cached_has_nonexp(prob.report)` or rate agreement. `build_ctmc_oracle(prob)` then evaluates `ad.reactions` directly via `_get_param_propensity_rgf(ad)`, silently building the exact CTMC generator with the overridden Catalyst rate `γ = 1.0` instead of `0.1`.
- **Minimal reproducer:**
  ```julia
  using Catalyst, Distributions, Sellke, ReproductiveNumbers
  rn = @reaction_network begin
      β / N, S + I --> 2I
      γ, I --> R
  end
  rn_ov = with_sellke(rn, (:I, :R) => Exponential(10.0)) # true recovery rate = 0.1, true R0 = 3.0
  prob = SellkeProblem(rn_ov, [:S => 9, :I => 1, :R => 0], (0.0, 10.0), [:β => 0.3, :γ => 1.0, :N => 10.0])
  basic_reproduction_number(prob) # returns 0.3 instead of throwing / returning 3.0!
  oracle = build_ctmc_oracle(prob) # builds Q with recovery rate 1.0 instead of 0.1!
  ```
- **Minimal fix:**
  1. In `ext/SellkeReproductiveNumbersExt.jl:48`, before `continue`, verify for each `(k, r_idx)` in `spec.rx_idxs` that the Catalyst `per_capita_hazards[r_idx]` matches `spec.rates[k]` (throwing `ArgumentError` on mismatch, identical to lines 61–69).
  2. In `src/oracles.jl:124-126`, require `!_get_cached_has_nonexp(prob.report)` in `_is_pure_markov(prob)` (matching `simulate_rtc` at `src/solvers/rtc.jl:350` and `loglikelihood_jump_path` at `src/diagnostics.jl:291`), or reject whenever any `PassageSpec` rate disagrees with the Catalyst propensity.

---

## Medium Bugs

### M1. `euler_lotka_r(::InverseGaussian, R0)` overflows/underflows `var(d) = μ^3 / λ` to `NaN` or `0.0` at large/small time scales
- **Location:** `src/laplace.jl:1547-1567`
- **Root cause:** Lines 1547–1552 compute `cv2_opt = Float64(Distributions.var(dwell_dist)) / (μ * μ)`, and lines 1564–1567 use `u = 2.0 * cv2_opt * x` for `InverseGaussian`. Because `Distributions.var(InverseGaussian(μ, λ))` evaluates `μ^3 / λ`:
  - At `InverseGaussian(1e110, 1e110)` (exact dimensionless `cv² = μ / λ = 1.0`), `μ^3` overflows to `Inf`, so `cv2_opt = NaN`, `u = NaN`, `(1 + u) >= 0` is `false`, `Lg_x(x)` returns `Inf` for all `x`, and `Roots.find_zero` crashes with a bracket error.
  - At `InverseGaussian(1e-120, 1e-120)` (still exact `cv² = 1.0`), `μ^3` underflows to `0.0`, so `cv2_opt = 0.0` and `euler_lotka_r` silently solves the `Dirac` equation (`u = 0`), returning a ~18% wrong `r * μ` at `R0 = 2.0` — violating the time-scale invariance documented on lines 1544–1545.
- **Minimal reproducer:**
  ```julia
  using Distributions, Sellke
  euler_lotka_r(InverseGaussian(1e110, 1e110), 2.0)   # crashes in Roots.find_zero!
  euler_lotka_r(InverseGaussian(1e-120, 1e-120), 2.0) * 1e-120 # ≈ 1.5936 (Dirac) instead of 1.8256 (IG cv²=1)
  ```
- **Minimal fix:** For `dwell_dist isa InverseGaussian`, compute `log_cv2 = log(Float64(Distributions.mean(dwell_dist))) - log(Float64(Distributions.shape(dwell_dist)))` directly (bypassing `μ^3`), and handle `log_u = log(2.0) + log_cv2 + log(abs(x)) > 60.0` in log-domain (`exp(0.5 * (log(2.0) + log(x) - log_cv2))`) just like `dwell_laplace`.

---

### M2. `_sample_euler_lotka_single` returns negative age for `Dirac(0.0)` and fails to reject infinite-mean `Dirac(Inf)` and `DiscreteNonParametric` under `:equilibrium`
- **Location:** `src/distributions.jl:1545-1614`
- **Root cause:**
  1. For `d = Dirac(0.0)` (any `r >= 0`), `tau = 0.0`, `age = 0.0`, and line 1553 (`age >= tau ? prevfloat(tau) : age`) evaluates `0.0 >= 0.0` as `true` and returns `prevfloat(0.0) == -5.0e-324` (a negative age!) instead of throwing `ArgumentError` (normalizing integral is 0).
  2. For `d = Dirac(Inf)` with `r == 0.0` (`:equilibrium`), `age = u * Inf = Inf` and line 1553 returns `prevfloat(Inf) ≈ 1.8e308` instead of throwing `ArgumentError` (`E[D] = Inf`, contradicting `_integrate_exp_surv(Dirac(Inf), 0.0)`).
  3. For `d = DiscreteNonParametric([1.0, Inf], [0.5, 0.5])` with `r == 0.0` (`:equilibrium`), the `r == 0.0` finite-mean check only runs in the `else` branch (line 1615). Line 1579 (`if wk > 0.0 && isfinite(wk)`) silently skips the infinite `[1.0, Inf)` interval (`wk = 0.5 * Inf = Inf`) and samples uniformly on `[0, 1)` as if `d` were `Dirac(1.0)`.
- **Minimal reproducer:**
  ```julia
  using Distributions, Sellke
  n = SellkeNoise(1, 1)
  Sellke._sample_euler_lotka_single(n, Dirac(0.0), 0.0, UInt64(1), 1)                                # returns -5.0e-324!
  Sellke._sample_euler_lotka_single(n, Dirac(Inf), 0.0, UInt64(1), 1)                                # returns 1.7976931348623157e308!
  Sellke._sample_euler_lotka_single(n, DiscreteNonParametric([1.0, Inf], [0.5, 0.5]), 0.0, UInt64(1), 1) # returns ∈ [0, 1) instead of throwing!
  ```
- **Minimal fix:** In the `Dirac` branch, guard `tau > 0.0 || throw(ArgumentError(...))` and `(r > 0.0 || isfinite(tau)) || throw(ArgumentError(...))`. In the `DiscreteNonParametric` branch, when `r == 0.0` check `(isfinite(m) && m > 0.0)` via `mean(d)` (or throw `ArgumentError` if any interval has `surv > 0.0 && isinf(xi)` at `r == 0.0`).

---

### M3. `SpatialKernel` cell-list acceleration silently drops edges at distance `<= cutoff` across cell boundaries
- **Location:** `src/contact.jl:280-310`
- **Root cause:** When `N > 64 && d <= 3`, `SpatialKernel` bins nodes with `inv_c = 1.0 / cut`, `cx = floor(Int, C[1, i] * inv_c)`, and scans only `dx in -1:1`. If `C[1, j] = -1e-20` (`cx_j = -1`) and `C[1, i] = cut` (`cx_i = 1`, e.g. `cut = 1.0`), then in Float64 `abs(C[1, i] - C[1, j]) == 1.0 <= cut` (`dist2 <= cut2` is `true`), yet `cx_i - cx_j == 2`, so `(j, i)` is never inspected. The brute-force path (`N <= 64`) includes `(j, i)`, creating a silent divergence between `N = 64` and `N = 65`.
- **Minimal reproducer:**
  ```julia
  using Sellke
  C = zeros(1, 65)
  C[1, 1] = -1e-20
  C[1, 2] = 1.0
  C[1, 3:end] .= 100.0
  sk = SpatialKernel(C, r -> 1.0; cutoff = 1.0)
  # (2, 1.0) is missing from sk.network.out_neighbors[1], even though dist(1, 2) == 1.0 <= cutoff!
  ```
- **Minimal fix:** Inflate the cell width slightly at `src/contact.jl:280`: `inv_c = (isfinite(cut) && cut > 0.0) ? (1.0 / (cut * (1.0 + 1e-12))) : NaN` (so `|x_i - x_j| <= cut` strictly implies `|floor(x_i * inv_c) - floor(x_j * inv_c)| <= 1`).

---

### M4. `hybrid_saltation_sensitivity` loses precision in `log(-expm1(L))` for `k < 0, L < -log(2)` and overflows/underflows in `log(abs(k) * Qf)`
- **Location:** `src/gradients.jl:146-157`
- **Root cause:**
  1. At line 156 (`k < 0, L < 0`), `u = log(-expm1(L))` is used for all `L < 0` instead of Mächler's split `L < -log(2.0) ? log1p(-exp(L)) : log(-expm1(L))`. For `L = -27.0` (`|k*Q/rate0| ≈ 1.88e-12 > 1e-12`, so line 136 is bypassed), `-expm1(-27.0)` loses ~12 of 16 mantissa digits (`log(-expm1(-27.0))` has relative error `~1e-4`), and when `rate0 = Inf` (`log_rate0 = 800, L = -100`), `-expm1(-100) == 1.0`, giving `u = 0.0` and `t_star = 0.0` (100% error instead of exact `exp(-100) / (-k)`).
  2. Lines 146 & 149 compute `log(k * Qf)` / `log((-k) * Qf)` instead of `log(abs(k)) + log(Qf)`, causing premature overflow to `Inf` or underflow to `-Inf` when `|k|` and `Q` are both extreme (e.g., `1e200, 1e200` or `1e-200, 1e-200`).
- **Minimal reproducer:**
  ```julia
  using Sellke
  r = hybrid_saltation_sensitivity(-1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0; y0 = 27.0, T = 1.0)
  # r.t_star has ~1e-4 relative error vs exact -log1p(-exp(-27.0)) ≈ 1.8795288165390832e-12;
  # with y0 = 800.0, Q = 1e200, a = -1e100: r.t_star == -0.0 instead of ≈ 3.7e-148!
  ```
- **Minimal fix:** Replace `log(k * Qf)` / `log((-k) * Qf)` with `log(abs(k)) + log(Qf)` at lines 146 and 149, and replace line 156 with `u = L < -log(2.0) ? log1p(-exp(L)) : log(-expm1(L))`.

---

### M5. `continuum_sellke`, `rare_event_final_size(prob, k)`, and `rare_event_exceedance_posterior(prob, k, prior)` silently ignore `:general_rtc` reactions
- **Location:** `src/deterministic.jl:185-221` and `src/rare_events.jl:486-520`
- **Root cause:** Unlike `to_volterra_flln` (`src/volterra_limits.jl:338`), neither `continuum_sellke` nor `_extract_single_sir_params` checks `prob.report.level in (:final_size, :trajectory)` or rejects active `:general_rtc` reactions (`sc.reaction_kinds[r] === :general_rtc`). Because `:general_rtc` reactions have `reaction_sources[r] === nothing`, they do not appear in `sc.driven`, `sc.autonomous`, or `auto_specs`, and are silently dropped while the solver returns plain SIR output.
- **Minimal reproducer:**
  ```julia
  using Catalyst, Sellke
  rn = @reaction_network begin
      β / N, S + I --> 2I
      γ, I --> R
      μ, 2I --> 2R
  end
  prob = SellkeProblem(rn, [:S => 45, :I => 5, :R => 0], (0.0, 10.0), [:β => 0.5, :γ => 0.2, :μ => 1.0, :N => 50.0])
  continuum_sellke(prob)          # silently ignores `2I --> 2R`!
  rare_event_final_size(prob, 5)  # silently ignores `2I --> 2R`!
  ```
- **Minimal fix:** Add `(prob.report.level === :final_size || prob.report.level === :trajectory) || throw(ArgumentError(...))` (or reject `any(r -> sc.reaction_kinds[r] === :general_rtc, prob.report.active_reactions)`) at the top of `continuum_sellke` and `_extract_single_sir_params`.

---

## Low Bugs & Doc/Vignette Errors

### L1. `rare_event_exceedance_posterior` lacks domain validation on `S0`, `I0`, `N`, `n_samples`
- **Location:** `src/rare_events.jl:830-845`
- **Root cause:** Unlike `rare_event_final_size` (line 648), `rare_event_exceedance_posterior` does not check `s0 >= 0 && i0 >= 0 && isfinite(Nf) && Nf > 0.0 && M >= 1`. Passing `N <= 0` makes `Nf * Q_m / cum_τ <= 0`, leaving `β_crit == 0.0` and silently returning `prob = 1.0`; passing `n_samples = 0` crashes with an internal `ArgumentError` in `maximum(log_est)`.
- **Minimal reproducer:** `rare_event_exceedance_posterior(10, 1, Exponential(1.0), 3, Exponential(1.0); N = -5.0)` returns `prob = 1.0`.
- **Minimal fix:** Add `(s0 >= 0 && i0 >= 0 && isfinite(Nf) && Nf > 0.0 && M >= 1) || throw(ArgumentError("Invalid parameters for rare_event_exceedance_posterior."))` at line 842.

### L2. `build_network_sir_ctmc_oracle`, `ctmc_transient`, and `ctmc_sensitivity` lack finiteness / non-negativity guards
- **Location:** `src/oracles.jl:287-296`, `src/oracles.jl:405`, `src/oracles.jl:531`
- **Root cause:**
  1. `build_network_sir_ctmc_oracle` does not validate `all(x -> isfinite(x) && x >= 0.0, Wf)` or `all(x -> isfinite(x) && x >= 0.0, γf)` (unlike `network_sir_cavity_exact` in `src/gradients.jl:947-948`), allowing negative/NaN weights to corrupt the generator `Q`.
  2. `ctmc_transient` (`src/oracles.jl:405`) and `ctmc_sensitivity` (`src/oracles.jl:531`) check `tf >= 0.0` without `isfinite(tf)`; passing `t = Inf` computes `exp(Inf * Q)` and returns `NaN`.
- **Minimal reproducer:** `ctmc_transient(build_network_sir_ctmc_oracle([0.0 0.5; 0.5 0.0], [0.2, 0.2], [1]), Inf)` returns a `NaN` vector.
- **Minimal fix:** Validate finite non-negative `Wf` and `γf` in `build_network_sir_ctmc_oracle`, and require `isfinite(tf) && tf >= 0.0` in `ctmc_transient` and `ctmc_sensitivity`.

### L3. `Experimental.dsa_loglikelihood` returns `-Inf` for empty `infection_times` when `β == 0`
- **Location:** `src/experimental.jl:248-252`
- **Root cause:** When `infection_times` is empty and `spec.β == 0.0`, `res.cum_hazard[end] == 0.0`, so `τ_T == 0.0` and line 252 returns `-Inf` instead of the empty log-likelihood sum `0.0`.
- **Minimal reproducer:** `Sellke.Experimental.dsa_loglikelihood(Sellke.Experimental.DSASpec(0.0, 0.2, 0.1), Float64[], 10.0)` returns `-Inf` (expected `0.0`).
- **Minimal fix:** Add `isempty(times) && return 0.0` right after line 247.

### L4. `waning_flln` does not validate `a_max`
- **Location:** `src/waning.jl:808-809`
- **Root cause:** `amax_f = Float64(a_max)` is not validated before `n_age = max(2, ceil(Int, amax_f / h))`: passing `a_max = Inf` or `NaN` throws `InexactError` in `ceil(Int, ...)`, and passing `a_max <= 0` silently clamps to `n_age = 2`.
- **Minimal reproducer:** `waning_flln(0.5, Exponential(1.0), ExponentialWaning(0.1), (0.0, 10.0); a_max = Inf)` throws `InexactError`.
- **Minimal fix:** Validate `(isfinite(amax_f) && amax_f > 0.0) || throw(ArgumentError("a_max must be finite and > 0; got $a_max."))` before line 809.

---

## Performance & Inefficiencies

### P1. `build_epn(::MultiLayer, ...)` expands `β_global > 0` into an $O(N^2)$ dense graph
- **Location:** `src/lowrank_epn.jl:779-784`
- **Detail:** `build_epn(contact::MultiLayer, dwell_dist; ...)` calls `_multilayer_to_network(contact; include_global = true)`, materializing an $O(N^2)$ complete `NetworkContact` whenever `contact.β_global > 0`, whereas `build_epn(::Households, ...)` (`src/lowrank_epn.jl:744-775`) samples global edges in $O(N + E_{\text{global}})$ via exact geometric skip sampling. Reusing that sparse global edge sampler on top of `_multilayer_to_network(contact; include_global = false)` avoids $O(N^2)$ memory/time for large multi-layer populations.
