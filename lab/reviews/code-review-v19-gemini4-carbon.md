# Round 19 Adversarial Correctness Audit Report — Slice A & Shared Diff (`HEAD 224b001`)

## Shared Diff Audit (HEAD 224b001)

Audited the full diff of commit `224b001` across all 28 modified files (`src/`, `ext/`, `README.md`, `docs/src/vignette_nonmarkovian.md`). Most Round 18 fixes are mathematically sound and clean (including `README.md`/`vignette_nonmarkovian.md` scope clarifications, `_FlowHazardMult` negative-value validation in `SellkeJumpProcessesExt`/`SellkePDMPExt`/`convert.jl`, `_sub_u_eff_exact!` across all solvers, `_normalize_weights_safe`, `_het_mean_scale_for_rx` split between `rate_expr` and `propensity_expr`, `_compute_closed_noninf_scc` reverse-BFS verification, `beta_interval` `:labelled` permutations, `discrete_methods.jl` exact binomial derivative & `surv_p`/`surv_q`, `volterra_limits.jl` `p_init_end`, `waning.jl` `maxevents` & `r_bins` age indexing, and `laplace.jl` `log1p`/discrete `BivariateTraitLaplace` stability).

However, **5 genuine regressions / missed siblings / newly introduced bugs** were identified directly in commit `224b001` (detailed below under High and Medium):
1. **Missed sibling + shared bug in `_carry_event_heap`** (`src/solvers/hybrid.jl:3709-3746` and `3820-3851`): Round 18 fixed `t_en_k` hoisting for `:composite` (`3820-3824`) but missed the identical `:competing` loop (`3709-3712`); additionally, in *both* `:competing` and `:composite`, a brand-new `~ Dist(t)` exit enabled for the first time at `t_iv` (`d_old_k === nothing`) is evaluated at `t_birth` (or an earlier `epoch_times[ev_ep]`) instead of `t_iv`.
2. **Upper-tail catastrophic cancellation & series truncation + ForwardDiff 1.5.0 `min` derivative clobbering in new `_logccdf_ad` branches** (`src/diagnostics.jl:1148-1203`): `NegativeBinomial` computes `1 - cdf` via `0:k`, returning `-Inf` on moderate upper tails; `Poisson` hard-caps the series at `m = 400`; `Binomial`/`NegativeBinomial` use `min(zero(T), ...)` which clobbers positive partials at primal `0.0` under ForwardDiff 1.5.0.
3. **Crash on `InterventionProgram` in `ext/SellkeJumpProcessesExt.jl:224`**: `!isempty(kwargs[:interventions])` throws `MethodError` because `InterventionProgram` does not implement `isempty`/`iterate`.
4. **Wrong quantile at atomic jump points & tail cancellation in new `_safe_quantile` for `LocationScale` with `σ < 0`** (`src/distributions.jl:2046-2049`, sibling `src/noise.jl:276-280`).
5. **ForwardDiff 1.5.0 `Dual(0.0, NaN)` regression in rewritten `@branch` Catalyst rate** (`src/dsl.jl:1295-1305`) when differentiating w.r.t. a zero branch weight `w_i = 0.0`.

---

## Critical

None.

---

## High

### H1. `_carry_event_heap`: Missed `:competing` sibling for `t_en_k` AND wrong enabling time for brand-new `~ Dist(t)` exits in both `:competing` and `:composite` (Shared Diff Regression / Missed Sibling)
- **Sites:**
  - `src/solvers/hybrid.jl:3708-3747` (`:competing` / `:markov` branch)
  - `src/solvers/hybrid.jl:3819-3852` (`:composite` branch)
- **Mechanism:**
  1. **Missed sibling (`3708-3712`):** Commit `224b001` hoisted `t_en_k = _find_rx_enable_time(...)` before evaluating `d_new_k` and `d_old_k` in `:composite` (`3820-3824`), but left `:competing` (`3709-3712`) evaluating both `d_new_k` and `d_old_k` at `t_birth` while lines `3714-3740` compute `a_k = t_iv - t_en_k` and `τ_k = ev.raw_time - t_en_k` relative to `t_en_k`.
  2. **Brand-new `~ Dist(t)` exit bug in BOTH `:competing` (`3709-3711, 3746`) and `:composite` (`3820-3824, 3851`):** When `rx_k` was disabled in `old_sp` (`d_old_k === nothing`) and is enabled for the first time at `t_iv`, `_find_rx_enable_time(epoch_specs, epoch_times, ev_ep, ev.src_u, rx_k, t_birth)` searches backward from the *old* epoch `ev_ep` (where `rx_k` is absent) and returns `t_birth` (when `ev_ep == 1`) or `epoch_times[ev_ep] < t_iv` (when `ev_ep > 1`). Thus `d_new_k` is evaluated at `t_birth` / `epoch_times[ev_ep]` instead of the actual enabling time `t_iv` (unlike `_reactivate_or_carry_absorbing_occ!` at `src/solvers/hybrid.jl:4047`, which correctly evaluates at `t_cur`).
- **Concrete failing scenarios:**
  - **(a) Missed `:competing` sibling:** An occupant enters `I` at `t_birth = 0.0` while exit `rx_k ~ Dirac(2.0 + t)` is disabled. Intervention 1 at `t = 5.0` enables `rx_k` (`t_en_k = 5.0`, true dwell `7.0`, firing at `t = 12.0`). An unrelated intervention at `t_iv = 7.0` (e.g. scaling `β`) runs `_carry_event_heap`: lines `3709-3712` evaluate `d_old_k` and `d_new_k` at `t_birth = 0.0` (`Dirac(2.0)`) while passing `a_k = 7.0 - 5.0 = 2.0`, prematurely expiring/corrupting the `Dirac(7.0)` clock at `t = 7.0` instead of `t = 12.0`.
  - **(b) Brand-new exit in `:competing` or `:composite`:** Occupant enters `I` at `t = 0.0` with active exit `I --> R1 ~ Dirac(20.0)` and disabled exit `I --> R2 ~ Dirac(1.0 + t)`. Intervention at `t_iv = 5.0` enables `I --> R2`. True dwell from `t_iv = 5.0` is `Dirac(1.0 + 5.0) = Dirac(6.0)` (firing at `t = 11.0`), but lines `3710`/`3822` evaluate `Dirac(1.0 + 0.0) = Dirac(1.0)`, firing at `t = 6.0`.

### H2. `_logccdf_ad` (Round 18 additions): Upper-tail `-Inf` cancellation for `NegativeBinomial`, premature truncation at `m = 400` for `Poisson`, and ForwardDiff 1.5.0 `min` derivative clobbering for `Binomial`
- **Sites:**
  - `src/diagnostics.jl:1184-1203` (`NegativeBinomial`)
  - `src/diagnostics.jl:1148-1155` (`Poisson`)
  - `src/diagnostics.jl:1183, 1203` (`Binomial`, `NegativeBinomial`)
- **Mechanism & Concrete Failing Inputs:**
  1. **`NegativeBinomial` (`1193-1203`):** Computes `logccdf` as `_log1mexp_ad(log(sum_{j=0}^k pmf(j)))`. Whenever the upper tail $P(X > k) \lesssim \epsilon_{\text{mach}}$, `m_val + log(acc)` rounds to `0.0` in `Float64`, so `_log1mexp_ad` returns `-Inf` with derivative `0.0`.
     - *Failing input:* `d = NegativeBinomial(5.0, ForwardDiff.Dual(0.5, 1.0))`, `x = 70.0`: true `logccdf ≈ -40.71` with finite non-zero derivative, but `_logccdf_ad(d, 70.0)` returns `Dual(-Inf, 0.0)`. Even at `x = 10.0` with `p = Dual(0.99, 1.0)` (true `logccdf ≈ -43.5`), it returns `Dual(-Inf, 0.0)`.
  2. **`Poisson` (`1148-1155`):** When `λp < Float64(k + 1)`, the positive-term series for $P(k + 1, \lambda)$ is hard-capped at `for m in 1:400` with no dynamic cap or continued-fraction fallback.
     - *Failing input:* `d = Poisson(ForwardDiff.Dual(50_000.0, 1.0))`, `x = 50_000.0`: at `m = 400`, `term ≈ exp(-400^2 / 100000) ≈ 0.20` (still far from converged), silently underestimating the survival probability by ~7.4% (and ~69% at `k = 10^6, λ = 10^6 - 1`).
  3. **`Binomial` / `NegativeBinomial` (`1183`, `1203`):** `min(zero(T), m_val + log(acc))` uses lexicographical comparison on ForwardDiff 1.5.0 `Dual`.
     - *Failing input:* `d = Binomial(1, ForwardDiff.Dual(1.0, 1.0))`, `x = 0.0`: `m_val + log(acc)` is `Dual(0.0, 1.0)`. Since `Dual(0.0, 0.0) < Dual(0.0, 1.0)` in ForwardDiff 1.5.0, `min(zero(T), Dual(0.0, 1.0))` returns `Dual(0.0, 0.0)`, clobbering the exact derivative $\frac{d}{dp}\log P(\text{Bin}(1, p) > 0)\big|_{p=1} = 1.0$ to `0.0`.

---

## Medium

### M1. `ext/SellkeJumpProcessesExt.jl:224`: `isempty(kwargs[:interventions])` crashes with `MethodError` on `InterventionProgram` (Shared Diff Regression, Slice A)
- **Site:** `ext/SellkeJumpProcessesExt.jl:224`
- **Mechanism:** Round 18 added `if haskey(kwargs, :interventions) && kwargs[:interventions] !== nothing && !isempty(kwargs[:interventions])`. `InterventionProgram` does not implement `Base.isempty` or `Base.iterate` (compare `src/problem.jl:131`, `src/problem.jl:607`, and `src/observations.jl:421`, which check `ivs isa InterventionProgram ? !isempty(ivs.atoms) : !isempty(ivs)`).
- **Concrete failing input:** `solve(prob, Direct(); interventions = InterventionProgram([scale_param(:β, 0.5, TimeSpan(10.0, 20.0))]))` (or even empty `InterventionProgram()`) throws `MethodError: no method matching iterate(::InterventionProgram)` instead of `ArgumentError` (or succeeding for empty `InterventionProgram()`).

### M2. `_safe_quantile` & `_inv_dwell`: Wrong quantile at atomic jump points and tail cancellation for `LocationScale` with `σ < 0` (Shared Diff Regression)
- **Sites:**
  - `src/distributions.jl:2026-2029, 2046-2049` (`_safe_quantile`)
  - `src/noise.jl:276-280` (`_inv_dwell(::DiscreteUnivariateDistribution, ...)`)
- **Mechanism:**
  1. For $Y = \mu + \sigma X$ with $\sigma < 0$, the left-continuous quantile is $Q_Y(u) = \inf\{y : P(Y \le y) \ge u\} = \mu + \sigma \cdot Q_X^+((1 - u)^+)$ (the *right-continuous* inverse of $X$), NOT $\mu + \sigma \cdot Q_X(1 - u)$. At every jump point $u = 1 - F_X(x_k)$ of a discrete/atomic `ρ`, `_safe_quantile(ρ, 1.0 - u)` returns $x_k$ instead of $x_{k+1}$, returning the upper atom instead of the true quantile.
  2. When called with an explicit tail exponent `e` (e.g. `src/laplace.jl:1898, 2067`: `_safe_quantile(d, -expm1(-t); e = t)` up to `t = 35.0`), computing `u_flip = clamp(1.0 - uc, ...)` suffers catastrophic cancellation (up to ~15% relative error at `t = 34.9`) instead of using `exp(-e_use)`; and line `2026` (`elseif uc >= 1.0`) returns `maximum(d)` before checking `isfinite(e)`.
- **Concrete failing input:** `d = LocationScale(2.0, -1.0, DiscreteNonParametric([0.0, 1.0], [0.5, 0.5]))` (or `LocationScale(2.0, -1.0, Bernoulli(0.5))`), which is supported on `{1.0, 2.0}` with equal probabilities `0.5, 0.5`. True median $Q_d(0.5) = 1.0$, but `_safe_quantile(d, 0.5)` returns `2.0`, directly corrupting `DeterministicSellke(; dwell_mode = :median)` (`src/noise.jl:880`) and the first van der Corput point `u = 0.5` in `DeterministicSellke(; dwell_mode = :stratified)` (`src/noise.jl:277-279`).

### M3. `src/dsl.jl:1295-1305`: ForwardDiff 1.5.0 `Dual(0.0, NaN)` when differentiating lowered `@branch` Catalyst rate w.r.t. a zero branch weight `w_i = 0` (Shared Diff Regression)
- **Site:** `src/dsl.jl:1295-1305`
- **Mechanism:** Commit `224b001` replaced `w_i / sum_j(w_j * m_j)` with `ifelse(w_i > 0.0, 1.0 / (m_i + sum_{j≠i} ((1.0 * w_j) / (1.0 * w_i)) * m_j), 0.0)`. Under ForwardDiff 1.5.0 lexicographical ordering, `Dual(0.0, 1.0) > 0.0` is `true`, so the true branch executes `(1.0 * w_j) / Dual(0.0, 1.0) = Dual(Inf, -Inf)` and `1.0 / Dual(Inf, -Inf) = Dual(0.0, NaN)`.
- **Concrete failing input:** A 2-branch `@branch` with `w1 => (I --> R1) ~ Exponential(1.0)` and `w2 => (I --> R2) ~ Exponential(1.0)`, differentiating the lowered Catalyst rate (or `ODEProblem` trajectory) w.r.t. `w1` at `w1 = 0.0, w2 = 1.0`: true derivative is `1 / (w2 * m2) = 1.0`, but `Dual(0.0, 1.0)` evaluates to `Dual(0.0, NaN)`.

### M4. Silent clamping of `NaN` / invalid negative propensities to `0.0` (and unhandled `Inf` rates) in `JumpProblem`, `PDMPProblem`, and `DiscreteProblem` converters (Slice A)
- **Sites:**
  - `ext/SellkeJumpProcessesExt.jl:125-126` (VRJ rate with `ContinuousFlow`)
  - `ext/SellkePDMPExt.jl:131` (`PDMPProblem` `R`)
  - `src/convert.jl:2045, 2147` (`_chain_binomial_step!` in `DiscreteProblem` / `SellkeChainBinomial`)
- **Mechanism:**
  - At `ext/SellkeJumpProcessesExt.jl:126`, `rv = rv_raw > zero(rv_raw) ? rv_raw : zero(rv_raw)` silently replaces *both* `NaN` (since `NaN > 0` is `false`) and strongly negative propensities (e.g. `-10.0`) with `0.0` instead of throwing `DomainError`.
  - At `ext/SellkePDMPExt.jl:131` and `src/convert.jl:2045, 2147`, `max(0.0, rate)` silently clamps negative propensities (e.g. `-10.0`) to `0.0` (inconsistent with `SellkeDiscrete`, `SellkeIndividual`, `SellkeHybrid`, and `SellkeRTC`, which reject `< -1e-12` or `!isfinite`), and leaves `NaN` unchecked (poisoning `tot` in PDMP or throwing an internal `Distributions` error in `Binomial`/`Poisson`). Furthermore, in `_chain_binomial_step!` (`:exp_survival` mode), if multiple competing exits from the same compartment evaluate to `Inf`, `_sample_multinomial_seq!` (`src/convert.jl:1991`, `if hk >= h_rem`) dumps 100% of transitions into the first infinite-rate exit rather than throwing `DomainError`.
- **Concrete failing input:** A `@sellke_network` with rate expression `β * I / (S + I + R)` and `@flow` (or `DiscreteProblem` / `PDMPProblem`) where a negative parameter or `0/0` denominator yields `-10.0` or `NaN`: `SellkeJumpProcessesExt` silently simulates zero jumps instead of reporting a `DomainError`.

---

## Low

### L1. Silent ignoring of custom Sellke noise tapes stored on `prob.noise` in `JumpProcesses` & `SellkeChainBinomial` (plus `rng = nothing` shadowing `seed` in `SellkeChainBinomial`) (Slice A)
- **Sites:**
  - `ext/SellkeJumpProcessesExt.jl:227-244`
  - `src/problem.jl:860-874`
- **Mechanism:**
  - `ext/SellkeJumpProcessesExt.jl:227` rejects `noise` passed as a `solve` keyword, but if `prob.noise` itself is a `QMCSellkeNoise`, `GaussianSellkeNoise`, or `DeterministicSellkeNoise` and the user calls `solve(prob, Direct())`, line `243` silently ignores the tape and seeds `Xoshiro` from `_noise_seed(prob.noise)`.
  - Sibling `solve(prob::SellkeProblem, alg::SellkeChainBinomial)` (`src/problem.jl:860-874`) does not reject `QMCSellkeNoise`/`GaussianSellkeNoise`/`DeterministicSellkeNoise` even when passed via `noise = ...` to `solve`. Additionally, `cb_rng = get(kwargs, :rng, ...)` at `src/problem.jl:872` returns `nothing` if a caller explicitly passes `rng = nothing` alongside `seed = 99`, causing `solve(dprob, resolved_alg; rng = nothing)` to ignore `seed = 99` and draw from `dprob.p.rng` (seeded from `prob.noise`).
- **Concrete failing input:** `prob = SellkeProblem(rn, u0, tspan, p; noise = QMCSellkeNoise(1, 42)); solve(prob, Direct())` silently runs plain pseudo-random `Xoshiro` without error; `solve(prob, SellkeChainBinomial(dt = 1.0); seed = 99, rng = nothing)` ignores `seed = 99`.

### L2. `src/waning.jl:855-856`: `waning_flln` at `t1 == t0` calls `Distributions.ccdf(dwell_dist, 0.0)` instead of `_safe_ccdf(dwell_dist, 0.0)` (Slice A)
- **Site:** `src/waning.jl:855-856`
- **Mechanism:** When `t1 == t0`, `waning_flln` evaluates `Distributions.ccdf(dwell_dist, 0.0)` instead of `_safe_ccdf(dwell_dist, 0.0)` (used for `t1 > t0` on line `887`). For `LocationScale(μ, σ, ρ)` with `σ < 0` and discrete `ρ` having an atom at `-μ/σ`, `Distributions.ccdf` evaluates `cdf(ρ, -μ/σ)` (inclusive of the atom at `0.0`), overcounting survival `P(D > 0)`.
- **Concrete failing input:** `d = LocationScale(2.0, -1.0, DiscreteNonParametric([1.0, 2.0], [0.5, 0.5]))` (support `{0.0, 1.0}`, equal weights, `P(D > 0) = 0.5`). `waning_flln(0.5, d, ExponentialWaning(0.1), (0.0, 0.0); I0 = 0.1).I[1]` returns `0.1` instead of `0.05`, disagreeing with `waning_flln(..., (0.0, 1.0)).I[1] == 0.05`.

### L3. `src/convert.jl:2216-2228`: Fragile regex `r"_b\d+_1$"` in `_get_cached_discrete_template` breaks `u0` branch apportionment under species-name collision (Slice A)
- **Site:** `src/convert.jl:2216-2228`
- **Mechanism:** `_lower_to_markov_system_impl` (`src/convert.jl:1319`) creates multi-branch Erlang stage names with `_make_fresh_species(Symbol(sname, :_b, b_idx, :_, j), used_names, t_iv)`. If an original species is already named `I_b1_1`, the fresh stage is suffixed to `I_b1_1_1`. `_get_cached_discrete_template` rediscovers branch entries via `occursin(r"_b\d+_1$", String(ad_low.species_names[idx]))`, which fails to match `I_b1_1_1`, making `length(b_firsts) != length(aex.branch_probs)` and leaving `branch_entry_stages[i]` empty. All `prob.u0[i]` individuals are then dumped into `first_stage_idx[i]` (branch 1 only) instead of Hamilton apportionment across branches.
- **Concrete failing input:** A `@sellke_network` with a multi-branch Erlang compartment `I` (`u0[I] = 100`) and another species named `I_b1_1`, converted via `DiscreteProblem(prob; approximate = :erlang)`.

---

## Doc

None. (`README.md` and `docs/src/vignette_nonmarkovian.md` diffs are accurate.)

---

## Verified Clean Files / Subsystems

Every line of the following Slice A files was read and verified clean (zero genuine correctness bugs):
- `ext/SellkeGraphsExt.jl`
- `ext/SellkeOrdinaryDiffEqExt.jl`
- `ext/SellkePhylodynamicsExt.jl`
- `ext/SellkeQuadGKExt.jl`
- `ext/SellkeReproductiveNumbersExt.jl`
- `src/deterministic.jl`
- `src/volterra_limits.jl`
- `src/lowrank_epn.jl`
- `src/discrete_methods.jl`
- `src/plotting.jl`
- `src/tree.jl`
- `src/Sellke.jl`

---

## Performance Inefficiencies (Non-Bug)

1. **`src/convert.jl:1847, 1850, 1857` (`_coupled_ode_rhs!`), `ext/SellkeJumpProcessesExt.jl:100, 130`, `ext/SellkePDMPExt.jl:99, 112`:** Allocate fresh `Vector{eltype(u)}` buffers (`rates_local`, `xd_o`, `xd_cf_eff`) on every ODE RHS / jump rate evaluation when `ContinuousFlow` or Erlang expansion is active (pre-allocating Float64 scratch buffers with fallback for `Dual` / non-Float64 `eltype(u)` eliminates per-step heap allocations).
2. **`src/volterra_limits.jl:630, 650` (`_solve_volterra_flln`):** Allocates a fresh `Dict{Int, Float64}()` (`src_tot_rate`) on every predictor-corrector pass of every time step (a pre-allocated `Vector{Float64}` of length `n_sp` zeroed with `fill!` is faster and allocation-free).
3. **`src/volterra_limits.jl:1022, 1057, 1127` (`to_volterra_fclt`):** Allocates `δ_rx = zeros(Float64, n_drx)` and `tot_δ_out_dest = zeros(Float64, nd)` inside the inner `(m_idx, n)` simulation loop instead of reusing pre-allocated scratch vectors per path.
