# Sellke.jl — Adversarial Correctness Audit (Round 13, HEAD `92e28c6`)

All findings below were verified directly against the source at commit `92e28c6` (including all Round 12 diffs across `src/`, `ext/`, `docs/src/`, and `vignettes/`). Every bug cites exact `file:line`, a concrete mathematical derivation or minimal reproducing snippet, and a minimal, tightly scoped fix.

---

## Critical Bugs

**None.** No critical bugs (silent corruption on standard/everyday core workflows, memory/thread-safety data races, or catastrophic core solver failures) were found at `92e28c6`.

---

## High Bugs

### H1. `SellkeHybrid` and `SellkeDiscrete` spuriously resample chronic (`τ == Inf`) autonomous occupants on every parameter-updating `ScheduledIntervention`
- **Locations:** `src/solvers/hybrid.jl:3923-3939` and `src/solvers/discrete.jl:1734-1750`
- **Root cause:** When an autonomous compartment `u_idx` has a non-absorbing exit policy that can draw `τ == Inf` (e.g., `@branch` with a `Dirac(Inf)` chronic/cured branch, or `DiscreteNonParametric([2.0, Inf], [0.8, 0.2])`), any individual who draws `τ == Inf` is stored in `absorbing_occ[u_idx]` (because `track_absorbing[u_idx] == true` for every reaction source). Later, whenever **any** parameter-updating `ScheduledIntervention` fires—even on an unrelated parameter such as `:β` and even with `carry_autonomous = false`—both loops iterate unconditionally over `u_idx in plan.active_auto` and **resample** every occupant in `absorbing_occ[u_idx]` whenever `new_sp.policy !== :absorbing`.
- **Reproducer:**
  ```julia
  using Catalyst, Distributions, Sellke
  rn = @sellke_network begin
      β / N, S + I --> 2I
      @branch I begin
          0.8, ~ Exponential(2.0), I --> R
          0.2, ~ Dirac(Inf),       I --> R   # 20% permanently chronic
      end
  end
  # Five unrelated lockdown/reopen interventions on :β (carry_autonomous = false)
  ivs = [ScheduledIntervention(Float64(k), :β => (isodd(k) ? 0.1 : 0.4)) for k in 1:5]
  prob = SellkeProblem(rn, [:S => 0, :I => 1000, :R => 0], (0.0, 50.0),
                       [:β => 0.4, :N => 1000.0]; interventions = ivs)
  sol = solve(prob, SellkeHybrid()) # or SellkeDiscrete(; dt = 0.5)
  # Expected chronic I(50) ≈ 200; actual I(50) ≈ 1000 * 0.2^6 ≈ 0.064 (99.97% spuriously recovered!)
  ```
- **Minimal fix:** Capture `prev_auto_specs = epoch_specs[end]` before pushing the new `auto_exits_vec`, and only activate `absorbing_occ[u_idx]` when the compartment transitions from inactive/zero-rate (`prev_sp === nothing || prev_sp.policy === :absorbing || (prev_sp.policy === :markov && prev_sp.total_rate <= 0.0)`) to active (`new_sp !== nothing && new_sp.policy !== :absorbing && !(new_sp.policy === :markov && new_sp.total_rate <= 0.0)`). (Optionally, track a `Bool` flag on `absorbing_occ` entries distinguishing "entered while inactive" from "drew `τ == Inf` from an active policy" so even an active-to-active parameter shift never resamples chronic occupants.)

### H2. Periodic `u_eff` rebasing in `SellkeIndividual` and `SellkeOrderStat` permanently erases chronic (`τ == Inf`) infectives with heterogeneous `[infectivity]`
- **Locations:** `src/solvers/individual.jl:1573-1589` and `src/solvers/order_stat.jl:385-399`
- **Root cause:** When an infectious compartment `u_idx` has `inf_dists[u_idx] !== nothing` and a non-absorbing exit policy that can draw `τ == Inf` (e.g., `@branch` with a `Dirac(Inf)` branch or `DiscreteNonParametric([2.0, Inf], [0.8, 0.2])`), entering individuals add their infectivity multiplier `ι` to `u_eff[u_idx]`, but `τ == Inf` individuals are **not** pushed onto `event_heap`. Every `rebase_interval` events, `u_eff[u_idx]` is zeroed and recomputed solely by summing `ev.infectivity` over `event_heap.valtree`, permanently dropping all `τ == Inf` infectives from `u_eff[u_idx]` (silently reducing the force of infection to zero once all finite-dwell infectives recover).
- **Reproducer:**
  ```julia
  using Catalyst, Distributions, Sellke
  rn = @sellke_network begin
      @species S(t) I(t) [infectivity = Gamma(2.0, 0.5)] R(t)
      β / N, S + I --> 2I
      @branch I begin
          0.5, ~ Exponential(1.0), I --> R
          0.5, ~ Dirac(Inf),       I --> R
      end
  end
  prob = SellkeProblem(rn, [:S => 500, :I => 20, :R => 0], (0.0, 50.0), [:β => 0.4, :N => 520.0])
  sol = solve(prob, SellkeIndividual(; rebase_interval = 10))
  # After 10 events, all chronic I agents' infectivity is silently zeroed out in u_eff!
  ```
- **Minimal fix:** Maintain a per-species accumulator `chronic_u_eff = zeros(Float64, n_sp)` incremented by `ι` whenever a non-absorbing compartment draws `!isfinite(τ)` (and never popped), and initialize `u_eff[u_idx] = chronic_u_eff[u_idx]` instead of `0.0` during rebasing in both `individual.jl` and `order_stat.jl`.

### H3. Round 12 regression in `_rx_has_explicit_dwell` rejects valid `with_sellke` competing-risks models in `SellkeDiscrete(; hazard_mode = :probability)`
- **Location:** `src/solvers/discrete.jl:781-800` (interacting with `src/distributions.jl:2426`)
- **Root cause:** Round 12 added `_validate_discrete_prob_auto_exits` calling `_rx_has_explicit_dwell`, which checks `(tag !== nothing && v.rx_tag === tag) || (v.rx_tag === :direct && v.source === src_nm && v.dest === dst_nm)` at line 793–794. However, `with_sellke(rn; exits = [(:I => :R) => Geometric(0.3), (:I => :D) => Geometric(0.1)])` (`src/distributions.jl:2426`) assigns `v.rx_tag = :prog_I_to_R` (not `:direct`), while the Catalyst reactions themselves have `tag === nothing`. Thus `_rx_has_explicit_dwell` returns `false` and `_validate_discrete_prob_auto_exits` falsely throws `ArgumentError` on valid all-explicit-discrete `with_sellke` models.
- **Reproducer:**
  ```julia
  using Catalyst, Distributions, Sellke
  rn = @reaction_network begin
      p_c, S + I --> 2I
      γ,   I --> R
      μ,   I --> D
  end
  rn2 = with_sellke(rn; exits = [(:I => :R) => Geometric(0.3), (:I => :D) => Geometric(0.1)])
  prob = SellkeProblem(rn2, [:S => 50, :I => 5, :R => 0, :D => 0], (0.0, 20.0),
                       [:p_c => 0.05, :γ => 0.3, :μ => 0.1])
  solve(prob, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability))
  # Throws ArgumentError even though BOTH I exits have explicit Geometric dwell distributions!
  ```
- **Minimal fix:** Mirror `compile_autonomous_exits`'s fallback lookup at `src/solvers/discrete.jl:793-795`:
  ```julia
  if (tag !== nothing && v.rx_tag === tag) ||
     (tag === nothing && v.source === src_nm && v.dest === dst_nm)
      return true
  end
  ```
  (Also fix the invalid mode name in the error message on line 813; see L6.)

### H4. Severe catastrophic cancellation in `_logpmf_negbin_mean_disp` for `y > 1024` and `1e5 * y < ϕ <= 1e12 * max(y^2, μ^2)` (Round 12 incomplete fix)
- **Location:** `src/observations.jl:464-480`
- **Root cause:** Round 12 added an exact loop for `yp <= 1024.0 && ϕp > 1e5 * max(1, yp, μp)` and a Poisson-limit fallback for `ϕp > 1e12 * max(1, yp^2, μp^2)`. In the wide intermediate regime `y > 1024` and `1e5 * y < ϕ <= 1e12 * max(y^2, μ^2)` (for example, `y = 2000, μ = 2000.0, ϕ = 1e18`, where `1e12 * y^2 = 4e18`), both branches are skipped and execution falls through to `loggamma(y + ϕ) - loggamma(ϕ)` at line 476. Since `loggamma(1e18) ≈ 4.0445e19` has `ulp(4.0445e19) = 8192.0`, the subtraction loses all precision and produces log-likelihood errors of order **±4,000** (for `ϕ = 1e15`, `ulp = 8.0`, still corrupting MCMC/optimization acceptance ratios by orders of magnitude).
- **Reproducer:**
  ```julia
  using Sellke
  obs = NegativeBinomialReporting(1.0, 1e18)
  ll_nb = observation_loglikelihood(obs, [2000.0], [2000])
  ll_p  = observation_loglikelihood(PoissonReporting(1.0), [2000.0], [2000])
  # True difference |ll_nb - ll_p| ≈ 2000 / (2 * 1e18) = 1e-15;
  # actual |ll_nb - ll_p| is O(10^3) due to ulp(loggamma(1e18)) = 8192.0!
  ```
- **Minimal fix:** When `ϕp > 1e5 * max(1.0, yp, μp)` and `yp > 1024.0` (and `ϕp <= 1e12 * max(1.0, yp^2, μp^2)`), evaluate `loggamma(ϕ + y) - loggamma(ϕ) - y * log(ϕ + μ)` via Stirling's exact difference formula in `x = y / ϕ` (`< 1e-5`) and `z = μ / ϕ`:
  $$\log\frac{\Gamma(\phi+y)}{\Gamma(\phi)} - y\log(\phi+\mu) - \phi\log\!\left(1+\frac{\mu}{\phi}\right) = \left(\phi + y - \tfrac{1}{2}\right)\log\!\left(1 + \frac{y}{\phi}\right) - y - y\log\!\left(1 + \frac{\mu}{\phi}\right) - \phi\log\!\left(1 + \frac{\mu}{\phi}\right) + B(\phi+y) - B(\phi)$$
  where $B(w) = \frac{1}{12 w} - \frac{1}{360 w^3} + \frac{1}{1260 w^5}$ has difference $B(\phi+y) - B(\phi) = -\frac{y}{12\phi(\phi+y)} + \dots$, which is $O(1)$, AD-safe in `T`, and accurate to machine precision for all `y` and `ϕ`.

### H5. `dwell_laplace(::InverseGaussian, s)` returns silent wrong `1.0` or `NaN` when `2 μ^2 s / λ` overflows (Round 12 incomplete fix; same pattern in `InverseGaussianFrailty`)
- **Locations:** `src/laplace.jl:1226-1240` (and `src/laplace.jl:294-297` for `InverseGaussianFrailty`)
- **Mathematical derivation:** For $T \sim \mathrm{InverseGaussian}(\mu, \lambda)$,
  $$L_T(s) = \exp\!\left(\frac{\lambda}{\mu}\left(1 - \sqrt{1 + \frac{2\mu^2 s}{\lambda}}\right)\right) = \exp\!\left(\frac{-2 s\mu}{1 + \sqrt{1 + u}}\right), \qquad u = \frac{2\mu^2 s}{\lambda}.$$
  At `InverseGaussian(1e200, 1.0)` and `s = 1.0`: `sμ = 1e200` (finite), while `log_u ≈ 921.7 > 709.78`, so line 1237 sets `u = Inf`. Line 1240 then evaluates `exp(-2e200 / (1.0 + Inf)) = exp(-0.0) = 1.0`, whereas the exact value is $\exp(10^{-200} - \sqrt{10^{-400} + 2}) = \exp(-\sqrt{2}) \approx 0.2431167344342142$ (over 4× wrong!). When both `sμ` and `u` overflow (e.g., `InverseGaussian(1e200, 1e-200)` at `s = 1e200`, where exact value is again $\exp(-\sqrt{2})$), line 1240 evaluates `exp(-Inf / Inf) = NaN`.
- **Reproducer:**
  ```julia
  using Distributions, Sellke
  dwell_laplace(InverseGaussian(1e200, 1.0), 1.0)      # returns 1.0; exact is exp(-sqrt(2)) ≈ 0.243117
  dwell_laplace(InverseGaussian(1e200, 1e-200), 1e200) # returns NaN; exact is exp(-sqrt(2)) ≈ 0.243117
  ```
- **Minimal fix:** Compute `log_u = log(2.0) + 2.0 * log(μ) + log(abs(sf)) - log(λ)`. Whenever `sf > 0.0 && log_u > 60.0` (so $u > e^{60} > 10^{26}$ and $\sqrt{1+u} = \sqrt{u}(1 + O(10^{-26}))$), use the exact overflow-free log-domain exponent:
  ```julia
  log_term = 0.5 * (log(2.0) + log(λ) + log(sf))
  log_term > 709.78 && return 0.0
  return exp(λ / μ - exp(log_term))
  ```
  Apply the identical `2 * m.σ2 * H / m.mean_a` overflow guard in `survival_laplace(::InverseGaussianFrailty, H)` at `src/laplace.jl:294-297`.

### H6. `euler_lotka_r` returns up to 400% wrong growth rate for high-$\mathrm{CV}^2$ dwell distributions (and fails to reject infinite-mean distributions)
- **Location:** `src/laplace.jl:1521-1547`
- **Mathematical derivation:** Line 1543 switches to the linear Taylor approximation `1.0 - 0.5 * (1.0 + cv2_opt) * x` whenever `abs(x) < 1e-5 && isfinite(cv2_opt)`, without scaling by `(1 + cv2_opt)`. The actual expansion parameter is `(1 + cv2_opt) * |x|`, not `|x|`.
  For `d = InverseGaussian(1.0, 1e-6)` ($\mu = 1$, $\mathrm{CV}^2 = 10^6$) and $R_0 = 2.0$:
  - Exact generation-time Laplace transform: $L_g(x) = \frac{1 - \exp(10^{-6}(1 - \sqrt{1 + 2\cdot 10^6 x}))}{x} \approx \frac{\sqrt{1 + 2\cdot 10^6 x} - 1}{10^6 x}$.
  - Solving $2 L_g(x) = 1$ gives exact $r^* = x^* = 4.0 \times 10^{-6}$ (and $L_g(x) > 0$ for all $x$).
  - Because $x^* < 10^{-5}$, line 1544 instead solves $2(1 - 0.5\cdot 10^6 x) = 1$, returning $r = 1.0 \times 10^{-6}$ (off by **4×**!). At $x = 9\times 10^{-6}$, line 1544 even returns negative `Lg_x = -3.5`.
  - Additionally, line 1522 checks `μ > 0.0` without `isfinite(μ)`: for infinite-mean distributions such as `Pareto(1.0, 1.0)`, `x / μ == 0.0` yields `Lg_x(x) == 0.0` and silently returns `0.0` instead of throwing `DomainError`.
- **Reproducer:**
  ```julia
  using Distributions, Sellke
  euler_lotka_r(InverseGaussian(1.0, 1e-6), 2.0) # returns ≈ 1.0e-6; exact is 4.0e-6!
  euler_lotka_r(Pareto(1.0, 1.0), 2.0)           # silently returns 0.0 instead of DomainError
  ```
- **Minimal fix:**
  1. Line 1522: `(isfinite(μ) && μ > 0.0) || throw(DomainError(μ, "dwell_dist must have finite positive mean."))`.
  2. Line 1543: replace `abs(x) < 1e-5 && isfinite(cv2_opt)` with `isfinite(cv2_opt) && abs(x) * (1.0 + cv2_opt) < 1e-6`.

### H7. `_integrate_exp_surv` loses >20 orders of magnitude in `GrowthAge(r)` branch weights for finite-support distributions with large `r * t_cap`
- **Location:** `src/distributions.jl:1589-1613`
- **Root cause:** For finite-support distributions (`isfinite(t_cap)`), `_integrate_exp_surv` evaluates $\int_0^{t_{\text{cap}}} e^{-r t} \bar F(t)\,dt$ using a fixed 12-panel Gauss–Legendre rule (`_quad_01`) uniformly on $[0, 1]$ with $t = t_{\text{cap}} u$. When $r \cdot t_{\text{cap}} \gg 1$ (e.g., `Uniform(0, 1000)` or `DiscreteNonParametric([1.0, 1000.0], [0.5, 0.5])` under `GrowthAge(10.0)`), the integrand $e^{-10^4 u}$ is negligible past $u = 10^{-3}$, so it lies entirely below the smallest quadrature node and returns `~1e-22` instead of exact `~0.1`. This severely corrupts `:branching` posterior branch weights (`w_k = p_k * _integrate_exp_surv(d_k, r)`).
- **Reproducer:**
  ```julia
  using Distributions, Sellke
  # Exact integral ∫_0^1000 exp(-10 t) * (1 - t/1000) dt = (1 - (1 - exp(-10000))/10000) / 10 ≈ 0.09999
  Sellke._integrate_exp_surv(Uniform(0.0, 1000.0), 10.0) # ≈ 0.0 (off by >20 orders of magnitude!)
  ```
- **Minimal fix:** Use the exact identity $\int_0^\infty e^{-r t} \bar F(t)\,dt = (1 - L_D(r)) / r$ (with `dwell_laplace(d, r)`), or for `r * t_cap > 4.0` transform via $t = -\log(1 - u(1 - e^{-r t_{\text{cap}}})) / r$ (so the $e^{-r t}$ weight is absorbed analytically and the integrand is simply $\bar F(t) \in [0, 1]$ on $[0, 1]$), plus an exact finite sum for `DiscreteNonParametric`.

### H8. `DiscreteProblem(prob; hazard_mode = :probability)` misinterprets `with_sellke` all-`Exponential` dwell overrides as per-step probabilities
- **Location:** `src/convert.jl:614-618, 657, 2184`
- **Root cause:** `_analyze_conversion_traits` sets `has_nonexp = false` when all `PassageSpec` overrides are `Exponential` (line 617 & 657), while recording `has_any_auto_override = true`. At line 2184, `DiscreteProblem` only checks `if hm === :probability && tr.has_nonexp`. Consequently, a model with `with_sellke(rn; exits = [(:I => :R) => Exponential(2.0)])` passes line 2184, gets lowered by `_lower_to_markov_system` (which checks `_get_cached_has_nonexp(rep) == true`) to continuous rate `1 / 2.0 = 0.5`, and then `_build_all_discrete_prob_info` silently treats that continuous rate `0.5` as a **per-step exit probability `p = 0.5`** (`Geometric(0.5)` instead of quantized `Exponential(2.0)` with `p = 1 - exp(-0.5) ≈ 0.3935`), and crashes with `DomainError` whenever `scale < 1.0` (e.g. `Exponential(0.2)` -> rate `5.0`).
- **Reproducer:**
  ```julia
  using Catalyst, Distributions, Sellke
  rn = @reaction_network begin
      p_c, S + I --> 2I
      γ,   I --> R
  end
  rn2 = with_sellke(rn; exits = [(:I => :R) => Exponential(0.2)])
  prob = SellkeProblem(rn2, [:S => 50, :I => 5, :R => 0], (0.0, 20.0), [:p_c => 0.05, :γ => 0.2])
  DiscreteProblem(prob; dt = 1.0, hazard_mode = :probability)
  # Crashes with DomainError(5.0); for Exponential(2.0) silently uses wrong p = 0.5 instead of 1 - exp(-0.5)!
  ```
- **Minimal fix:** Change `src/convert.jl:2184` from `if hm === :probability && tr.has_nonexp` to `if hm === :probability && (tr.has_nonexp || tr.has_any_auto_override)`.

---

## Medium Bugs

### M1. `hybrid_saltation_sensitivity` returns `NaN` / `-Inf` sensitivities on valid extreme-scale `log_rate0` crossings (Round 12 incomplete fix)
- **Location:** `src/gradients.jl:127-185`
- **Mathematical derivation:**
  1. When `k == 0.0` (`a == 0` or `η == 0`) and `log_rate0 < -745.13` so `rate0 == 0.0` while `t_star = exp(log(Q) - log_rate0) < T` (e.g., `a = 0, β = 1, η = -10, y0 = 75, Q = 5e-324, T = 1000`): `h_dot = rate0 = 0.0`, so lines 183–184 divide by `0.0` and return `dt_star_dβ = -Inf`, `dt_star_dη = -Inf` instead of exact `-t_star / β` and `-(y0 + 0.5 * a * t_star) * t_star`.
  2. When `k != 0.0`, `log_rate0 > 709.78` (`rate0 == Inf`), and `abs(u) < 1e-3` (e.g., `a = 1, β = 1, η = 10, y0 = 80, Q = 1, T = 2`, where `t_star = 0.0`, `crossed = true`, or `Q = 1e300` where `t_star > 0`): line 166 computes `af * rate0 * (t_star * t_star) * ψ` which produces `Inf * 0.0 = NaN` (or `Inf` leading to `-Inf / Inf = NaN` at line 184).
- **Minimal fix:** Eliminate `rate0` using the exact crossing identity $r_0 (e^u - 1) = k Q$:
  - For `k == 0.0`: compute `dt_star_dβ = -t_star / βf` and `dt_star_dη = -(y0f + 0.5 * af * t_star) * t_star` directly without forming `dH / rate0`.
  - For `k != 0.0`: compute `dt_star_dβ = -(Qf / βf) * exp(-(log_rate0 + u))` via `exp(log(Qf) - log(βf) - log_rate0 - u)`, and for `|u| < 1e-3`, note that $\frac{r_0 t_*^2 \psi}{\dot h} = \frac{t_*^2 \psi}{e^u}$ and $Q / \dot h = \frac{u}{k} \frac{1 - e^{-u}}{u} = t_* \frac{-{\rm expm1}(-u)}{u}$, completely avoiding `rate0` and `h_dot` overflow/underflow!

### M2. `dwell_laplace` returns `NaN` / wrong `Inf` on degenerate discrete distributions & extreme negative `s`, and loses accuracy for `Weibull(α < 0.5)` when `t_c << 1e-15` (Round 12 new code)
- **Location:** `src/laplace.jl:1241-1279, 1316-1326`
- **Failures:**
  1. `Poisson(0.0)` at `s = -1000.0`: `0.0 * expm1(1000.0) = 0.0 * Inf = NaN` (exact: `1.0`).
  2. `Bernoulli(0.0)` and `Binomial(n, 0.0)` at `s = -1000.0`: `0.0 * Inf = NaN` (exact: `1.0`).
  3. `Geometric(1.0)` and `NegativeBinomial(r, 1.0)` at `s = -1000.0`: `q = (1.0 - 1.0) * Inf = NaN`, `q < 1.0` is `false` -> returns `Inf` (exact: `1.0`).
  4. `Uniform(0.0, 2.0)` at `s = -1e308`: `x = sf * Δ = -Inf`, line 1270 evaluates `Inf * 1.0 / Inf = NaN` (exact: `Inf`).
  5. `DiscreteNonParametric([0.0, 1.0], [1.0, 0.0])` at `s = -1000.0`: `0.0 * Inf = NaN` (exact: `1.0`).
  6. `Weibull(α < 0.5)` at large `s` where `t_c = (sθ)^(-α) << 1e-15` (e.g., `Weibull(0.25, 1.0)` at `s = 1e80`, `t_c = 1e-20`): lines 1317–1325 pass fixed `atol = 1e-15` to `_adapt_gl_quad`, which immediately accepts depth-0 quadrature because the true integral `~ t_c = 1e-20 < atol = 1e-15`, disabling adaptive refinement completely.
- **Minimal fix:**
  - Short-circuit `λ == 0.0 && return 1.0` (`Poisson`), `p == 0.0 && return 1.0` (`Bernoulli`, `Binomial`), `p == 1.0 && return 1.0` (`Geometric`, `NegativeBinomial`), `ps[i] == 0.0 && continue` (`DiscreteNonParametric`), and `!isfinite(x) && return (sf > 0.0 ? (a == 0.0 ? 0.0 : 0.0) : Inf)` (`Uniform`).
  - For `Weibull(α < 0.5)`, pass `atol = 0.0` (or `atol = 1e-15 * t_c`) to `_adapt_gl_quad` in lines 1317–1325.

### M3. `to_volterra_flln` produces wrong $t = 0$ survival and spurious infections for `Dirac(0.0)` / zero-atom dwells; `waning_flln` skips `surv_τ(0.0)` when `t1 == t0`
- **Locations:** `src/volterra_limits.jl:103-109` and `src/waning.jl:788-793`
- **Root cause:** Round 12 fixed `waning_flln` (for `t1 > t0`) and `laplace_renewal_trajectory` so `surv(0.0) = ccdf(d, 0.0)` (equals `0.0` for `Dirac(0.0)`), but missed two places:
  1. `src/volterra_limits.jl:104`: `_dist_surv_at` still has `a <= 0.0 && return 1.0`. For an SIR model with `I --> R ~ Dirac(0.0)`, `S_init[1] = 1.0`, so `I(0) = I0` instead of `0`, and step 1's trapezoidal predictor-corrector (`0.5 * (u_cur + u_next)`) generates spurious infections `≈ 0.5 * β * S0 * I0 / N * h` despite zero infectious period.
  2. `src/waning.jl:788-793`: when `t1 == t0`, `waning_flln` returns raw `I = [i0f], R_waning = [r0f]` instead of applying `S_init[1] = surv_τ(0.0)` (inconsistent with `t1 > t0` at lines 837–843).
- **Minimal fix:** Change `a <= 0.0 && return 1.0` to `a < 0.0 && return 1.0` in `src/volterra_limits.jl:104` (keeping `ccdf(d, 0.0)` for `a == 0.0`), and in `src/waning.jl:788-793` compute `s0_tau = (dwell_dist isa Dirac && Float64(dwell_dist.value) == 0.0) ? 0.0 : clamp(Float64(Distributions.ccdf(dwell_dist, 0.0)), 0.0, 1.0)` and return `I = [i0f * s0_tau], R_waning = [r0f + i0f * (1.0 - s0_tau)]`.

### M4. Unscaled absolute `1e-12` / `1e-13` `saveat` tolerances swallow saved points or prematurely terminate `SellkeHybrid`, `simulate_lowrank`, and `simulate_waning`
- **Locations:** `src/solvers/hybrid.jl:2848, 2917-2942`, `src/lowrank_epn.jl:208, 322, 344`, `src/waning.jl:398, 517, 557`
- **Root cause:**
  1. In `SellkeHybrid` (`src/solvers/hybrid.jl:2917-2918`), when `n_xc > 0` (`@flow` / `ContinuousFlow`) and `saveat` has a point within `1e-13` of `t_end` (or `t_end - t0 <= 1e-13`, e.g., `tspan = (0.0, 1e-14)`, `saveat = [0.0, 5e-15, 1e-14]`), `save_grid[st.save_cursor] < t_end - 1e-13` evaluates to `false`, causing `_hybrid_inner_loop!` to fall into the `else` branch (line 2927) and **terminate the entire simulation early** at `t = 5e-15`, dropping all remaining dynamics and events up to `t_end`. Similarly, line 2848 (`t >= ivs[st.iv_cursor].time - 1e-13`) can fire an intervention at `t_save` before recording the `saveat` snapshot if `0 < t_iv - t_save < 1e-13`.
  2. In `simulate_lowrank` (`src/lowrank_epn.jl:208, 322, 344`) and `simulate_waning` (`src/waning.jl:398, 517, 557`), `tol_sv0 = max(1e-12, ...)` and `save_grid[save_idx] <= t + 1e-12` swallow all `saveat` points on short horizons `t1 - t0 <= 1e-12` (recording the initial state for the entire trajectory before the simulation loop starts) or prematurely flush future `saveat` points ahead of events within `1e-12`.
- **Minimal fix:** Scale tolerances strictly by `min(1e-12, 0.25 * span)` / `min(1e-13, 16.0 * eps(max(abs(t), abs(t_end), 1.0)), 0.01 * (t_end - t0))` (matching the segment-scaled pattern used in `_step_chv!` and `_eval_solution_states_exact`), and flush `saveat` points using `<= t` (not `<= t + 1e-12`) when an event occurs strictly before the next `saveat`.

### M5. `_extract_unit_beta_scale` (`beta_interval` / `rao_blackwell_posterior`) misses `with_sellke` closure specs whose mean is invariant in `param`
- **Location:** `src/solvers/final_size.jl:422-531`
- **Root cause:** Lines 422–434 check `param in v.param_syms` on `PassageSpec`, `BranchSpec`, and `SpeciesSellkeSpec`. While `@sellke_network` populates `param_syms`, programmatic `with_sellke(rn; exits = [(:I => :R) => p -> Gamma(p[:β], 1 / p[:β])])` or `SpeciesSellkeSpec(susceptibility = p -> Gamma(p[:β], 1 / p[:β]))` leaves `param_syms = Symbol[]` by default. Because the mean (`1.0`) is independent of `β`, `l1.rates` and `l1.B / β` appear identical across probes `r1, r2, r3`, silently violating the assumption that `β` only scales `B`.
- **Minimal fix:** After classifying `r1, r2, r3` at line 459, also verify that compiled autonomous exit specs (`_auto_specs_equal`) and heterogeneity distributions (`_get_cached_het_dists`) are identical across `r1, r2, r3`, throwing `ArgumentError` otherwise.

### M6. L1.7 finite-infectiousness check bypassed by `with_sellke(..., Dirac(Inf))` on cyclic autonomous graphs, causing infinite loop in `final_size`
- **Location:** `src/classify.jl:1147-1230`
- **Root cause:** On a cyclic autonomous subgraph `I1 <-> I2` with exit `I1 --> R` overridden via `with_sellke(rn; exits = [(:I1 => :R) => Dirac(Inf)])`, the Catalyst reaction `I1 --> R` still carries a positive rate in `auto_rates` (passing the Markov SCC escape check), AND the internal edge `I1 --> I2` has a finite dwell (setting `has_finite_exit = true`). L1.7 therefore classifies the model as `:final_size`, after which `final_size(prob)` enters an infinite loop bouncing `I1 -> I2 -> I1 -> ...` forever (`I1 --> R` draws `τ = Inf` and never wins).
- **Minimal fix:** In the L1.7 check (`src/classify.jl:1170-1225`), build the reachability/escape graph using only autonomous transitions that have **positive probability of finite dwell** (excluding transitions whose compiled `PassageSpec`/`BranchSpec` distribution is `Dirac(Inf)` or has `ccdf(d, Inf) == 1.0`, i.e., zero mass on `[0, Inf)`), and verify every SCC in that filtered graph has an escape edge with positive finite-exit probability.

### M7. `solve(prob, SellkeAuto(); save_events = true, save_transmission_tree = true)` silently drops both flags on `@susceptibility` waning models
- **Location:** `src/problem.jl:748-751`
- **Root cause:** When `alg === SellkeAuto()` resolves to `SellkeWaning()`, `solve` calls `solve(prob, eff_alg; saveat = saveat_eff, maxevents = maxevents_eff, ...)` without forwarding `save_events_eff` or `save_tree_eff`. Direct `solve(prob, SellkeWaning(); save_events = true)` explicitly rejects unsupported `save_events` / `save_transmission_tree` (as `DeterministicSellke` does at `src/deterministic.jl:137-139`), whereas `SellkeAuto()` silently ignores them and returns `WaningSellkeSolution` with no error.
- **Minimal fix:** Forward `save_events = save_events_eff, save_transmission_tree = save_tree_eff` (or throw `ArgumentError` at line 748 when `eff_alg isa SellkeWaning && (save_events_eff || save_tree_eff)`).

### M8. `discrete_score_gradient` suffers avoidable `1 - pI` precision loss and premature `DomainError` for $h_I \in [34, 37]$
- **Location:** `src/discrete_methods.jl:281-288`
- **Mathematical derivation:** Since $p_I = 1 - e^{-h_I}$ and $\frac{\partial p_I}{\partial \beta} = \frac{i\,\Delta t}{N} e^{-h_I}$, the factor $e^{-h_I} / (1 - p_I) \equiv 1$ cancels identically:
  $$\left(\frac{c}{p_I} - \frac{s - c}{1 - p_I}\right)\frac{\partial p_I}{\partial \beta} = \frac{i\,\Delta t}{N}\left(\frac{c\,e^{-h_I}}{-\mathrm{expm1}(-h_I)} - (s - c)\right).$$
  The current code computes `(s - c) / (1.0 - pI) * exp(-hI)` instead, causing ~5% rounding error at $h_I = 36$ (where `1.0 - pI` has only ~1 bit of precision) and throwing `DomainError` at $h_I \ge 37$ where `pI == 1.0` in `Float64`, even though $e^{-37} \approx 8.5\times 10^{-17}$ is completely non-degenerate and exact! The same cancellation applies to the `:γ` branch on line 287 (`pR`, `dpR_dγ`).
- **Minimal fix:** Replace lines 284–287 with the algebraically cancelled form:
  - `:β`: `sc += (i * dtf / N) * (c * exp(-hI) / pI - (s - c))` (and only guard `pI == 0.0` or `c > 0 && hI > 745.0` where $e^{-h_I}$ truly underflows to 0—in fact when $h_I > 745$, $c e^{-h_I}/p_I = 0$ is exact to 53 bits!).
  - `:γ`: `sc += dtf * (d * exp(-γf * dtf) / pR - (i - d))`.

### M9. `ext/SellkeOrdinaryDiffEqExt.jl` throws `BoundsError` instead of returning `status = :failed` on empty `OrdinaryDiffEq` solution
- **Location:** `ext/SellkeOrdinaryDiffEqExt.jl:34-37`
- **Root cause:** `_integrate_ode_step` passes `save_everystep = false, save_start = false` to `SciMLBase.solve(prob, ode_alg; ...)` and then unconditionally indexes `sol.t[end]` and `sol.u[end]` on lines 34–35 before checking `sol.retcode`. If the solver fails at initialization (`ReturnCode.InitialFailure` or `Unstable` on step 0), `sol.t` and `sol.u` are empty, causing an uncaught `BoundsError` instead of cleanly returning `(t = t0, y = copy(y0), hit = false, status = :failed)`.
- **Minimal fix:** Check `isempty(sol.t) || isempty(sol.u)` before indexing:
  ```julia
  if isempty(sol.t) || isempty(sol.u)
      return (t = t0, y = copy(y0), hit = false, status = :failed)
  end
  ```

---

## Low Bugs & Doc/Vignette Errors

### L1. `_step_chv!` uses `λ_tot` instead of `max(λ_tot, ε_floor)` as thinning denominator when `0 < λ_tot < ε_floor`
- **Location:** `src/solvers/hybrid.jl:2014-2020`
- **Details:** When `pr_eff == 0.0`, `_CHVRHS` (line 1544) clamps the CHV clock rate from below at `ε_floor = 1e-14`, so the effective phantom rate is `max(0.0, ε_floor - λ_tot)`. However, when the exponential budget expires, line 2020 draws `u_pick = draw_uniform(...) * λ_tot` instead of `* max(λ_tot, ε_floor)`, accepting with probability `1.0` instead of `λ_tot / ε_floor`. Only noticeable at ultra-low hazards `0 < λ_tot < 1e-14` over huge horizons `T >= 1e12` (inflating expected jump count by `ε_floor / λ_tot`).
- **Minimal fix:** Change line 2020 to `u_pick = draw_uniform(noise, LANE_NULL, null_draw_seq, 0, 1) * max(λ_tot, ε_floor)`.

### L2. Missing `init_infected` / parameter / `n_replicates` validations in network cavity, message passing, EPN, waning, and coupling helpers
- **Locations:**
  1. `src/discrete_methods.jl:891-905` (`discrete_network_sir_cavity`): Round 12 added `unique` and bounds validation on `init_infected` in `network_sir_cavity_exact` and `randomized_cavity_gradient`, but missed `discrete_network_sir_cavity` (missing `1 <= j <= N`, `unique`, `K >= 0`, `n_replicates >= 1`, `0 <= P[i, j] <= 1`, `0 <= p_rec <= 1`).
  2. `src/gradients.jl:943-955, 1042-1056, 1094, 1155-1165`:
     - `network_sir_cavity_exact` and `randomized_cavity_gradient`: missing validation for `W >= 0`, `γ >= 0`, `isfinite(T) && T >= 0`, and `n_replicates >= 1`. Additionally, at line 1094 (`randomized_cavity_gradient`), if `T == Inf` and an infected neighbor has `γ[j] == 0.0`, `Hi == Inf` causes `exp(-Hi) * Hi = 0.0 * Inf = NaN`.
     - `network_sir_message_passing`: missing `1 <= j <= N` bounds check on `init_infected` (out-of-range indices are silently ignored), and missing `W >= 0` / `γ >= 0` validation.
  3. `src/lowrank_epn.jl:715-720` (`build_epn(::Households, ...)`): missing `isfinite` and `>= 0.0` checks on `β_local` and `β_global` (unlike `build_epn(::NetworkContact)` at line 695).
  4. `src/waning.jl:188-199, 286-290` (`SellkeWaning` / `simulate_waning`): `waning_rate_dist` is not checked for non-negative support (`Distributions.minimum(waning_rate_dist) >= 0.0`); negative draws invert the age direction and divide by negative `sp` in `hazard_inc` (line 372).
  5. `src/sensitivity.jl:973` (`compare_couplings`): missing `M >= 2` validation (`n_replicates = 0` produces `NaN`).
- **Minimal fix:** Add the corresponding `ArgumentError` / `BoundsError` guards at function entry (and guard `isfinite(Hi) ? exp(-Hi) * Hi : 0.0` at `src/gradients.jl:1094`).

### L3. `lift_interventions` docstring contradicts its actual signature and default behavior
- **Location:** `src/interventions.jl:580-590`
- **Details:** The docstring signature omits `split_counts::Bool = true` and explicitly claims: *"by default copies the atom per mapped stratum"*. In the actual implementation (`src/interventions.jl:591`), `split_counts::Bool = true` is the default, which **splits** integer `TransferEffect` and `PulseAddEffect` counts evenly across strata rather than copying them.
- **Minimal fix:** Update the docstring signature to include `split_counts::Bool = true` and accurately document that `split_counts = true` (default) splits integer `transfer_pop`/`pulse_pop` counts across mapped strata while `split_counts = false` copies the full count per stratum.

### L4. Invalid `hazard_mode` symbol in `SellkeDiscrete` error message
- **Location:** `src/solvers/discrete.jl:813`
- **Details:** The error message instructs users to pass `hazard_mode = :hazard`, which is not a valid option (passing `:hazard` throws `ArgumentError`; the valid mode names are `:exp_survival` and its alias `:rate`).
- **Minimal fix:** Replace `hazard_mode = :hazard` with `hazard_mode = :exp_survival` on line 813.

*(All 6 `docs/src/*.md` files and the 29 `vignettes/*.qmd` files were also checked; no factual contradictions or stale API errors were found after Round 12.)*

---

## Performance & Inefficiencies

*(Genuine algorithmic/allocation inefficiencies kept strictly separate from correctness bugs.)*

1. **`src/gradients.jl:1198-1212` (`network_sir_message_passing`):** Inside `rhs!`, computing `ds_cav = d/dt ∏_{k != i} θ_{j ← k}` uses an $O(d_j^2)$ nested loop for *each* outgoing edge $e = (j \to i)$, giving $O(\sum_j d_j^3)$ work per RK4 stage (e.g., $10^6$ operations per stage for a hub of degree 100). Precomputing per-node prefix/suffix products of `yv[e]` over `in_edges[j]` once per `rhs!` call reduces each stage from $O(\sum_j d_j^3)$ to $O(\sum_j d_j)$ with exact handling of zero entries.
2. **`src/convert.jl:1761-1769` (`ODEProblem` with `ContinuousFlow` / `@flow`):** `_coupled_ode_rhs!` allocates `Vector{eltype(u)}(undef, n_rx)` (and `Vector{eltype(u)}(undef, n_orig)` when Erlang-expanded) on every single ODE RHS evaluation. Preallocating `Float64` scratch buffers when `eltype(u) === Float64` (falling back to generic allocation only for `Dual` / non-`Float64` types) eliminates all per-evaluation heap allocations during standard ODE solves.
3. **`src/solvers/hybrid.jl:747` (`_remove_auto_occupants_random!`):** Rebuilds the entire `BinaryMinHeap` in $O(|\text{heap}|)$ whenever a `transfer_pop` pulse removes an autonomous occupant; acceptable for occasional pulses, though tracking a lazy-deletion mask (matching `_DrivenClassPool`) would make frequent pulses $O(k \log |\text{heap}|)$.
