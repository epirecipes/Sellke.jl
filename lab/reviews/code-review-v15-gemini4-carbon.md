# Round 15 Adversarial Code Review Report (`Sellke.jl` @ `2e107df`)

## Critical Bugs

None.

---

## High Bugs

### H1. `InverseGaussianFrailty` AD crash (`InexactError`) for `H > 0` and wrong derivatives at `H == 0`
- **Location:** `src/laplace.jl:301-317`, `src/laplace.jl:372-377`, `src/laplace.jl:442-446`, `src/laplace.jl:609-612`, `src/laplace.jl:684-688`
- **Root Cause:**
  1. Round 14 introduced a local helper `_primal_f64_lap(x::Real) = Float64(x)` (lines 316–317) instead of reusing the dual-unwrapping `_primal_f64` from `src/distributions.jl:205`. In `survival_laplace(m::InverseGaussianFrailty, H)` (line 307), `_primal_f64_lap(log_neg_exp)` calls `Float64(Dual(...))`, which throws `InexactError` for any `ForwardDiff.Dual` with nonzero derivative at any `H > 0`. This also breaks `survival_laplace_deriv` and `_survival_laplace_d2` for `InverseGaussianFrailty` at `H > 0`.
  2. At `H == 0`, unnecessary `if Hf == zero(Hf)` short-circuits return truncated low-order approximations even though the `Hf <= 0` analytic formulas (`r = sqrt(one(Hf) + 2 * (m.σ2 / m.mean_a) * Hf)`) are already smooth and exact at `H == 0` to all derivative orders:
     - `remaining_susceptibility_var` (lines 686–687) returns constant `convert(typeof(Hf), m.σ2)` ⇒ **wrong 1st derivative** `0.0` instead of `-3 * σ²² / μ`.
     - `_survival_laplace_d2` (lines 444–446) returns constant `μ² + σ²` ⇒ **wrong 1st derivative** `0.0` instead of `L'''(0) = -E[A³]`.
     - `survival_laplace` (lines 301–302) returns `exp(-m.mean_a * Hf)` ⇒ **wrong 2nd derivative** `μ²` instead of `μ² + σ²`.
     - `effective_hazard` (lines 611–612) returns linear `m.mean_a - m.σ2 * Hf` ⇒ **wrong 2nd derivative** `0.0` instead of `3 * σ⁴ / μ`.
- **Minimal Reproducer:**
```julia
using ForwardDiff, Sellke
m = InverseGaussianFrailty(1.0, 2.0)

# 1. Crashes with InexactError(:Float64, Float64, Dual{...}) at H > 0:
ForwardDiff.derivative(H -> survival_laplace(m, H), 1.0)

# 2. Wrong 1st derivative at H = 0 (returns 0.0 instead of -12.0):
ForwardDiff.derivative(H -> remaining_susceptibility_var(m, H), 0.0)

# 3. Wrong 2nd derivative at H = 0 (returns 1.0 instead of 3.0):
ForwardDiff.derivative(h -> ForwardDiff.derivative(x -> survival_laplace(m, x), h), 0.0)
```

### H2. `_lower_to_markov_system_impl` fails to suppress infinite-dwell (`Dirac(Inf)` / `Exponential(Inf)`) autonomous exits
- **Location:** `src/convert.jl:1355-1375`
- **Root Cause:** When an autonomous exit carries an infinite-dwell `PassageSpec` (such as `Dirac(Inf)`, `Exponential(Inf)`, or `DiscreteNonParametric([Inf], [1.0])`), `compile_autonomous_exits` (`src/distributions.jl:2418, 2558`) drops the reaction because `!_dist_has_finite_mass_strict(d)` — so the dropped reaction index is NOT present in `spec.rx_idxs`, `spec.branch_rx_idxs`, `spec.ext_rx_idxs`, or `spec.zero_branch_rx_idxs`. In `_lower_to_markov_system_impl` (`src/convert.jl:1355-1369`), `replaced_rx_idxs` only collects `spec.zero_branch_rx_idxs` and (for `pl.mode !== :unchanged`) `spec.rx_idxs`/`branch_rx_idxs`/`ext_rx_idxs`. Consequently, every suppressed infinite-dwell autonomous reaction escapes `replaced_rx_idxs` and is emitted verbatim at its raw Catalyst rate into `to_ode_problem`, `to_sde_problem`, `to_jump_problem`, `to_discrete_problem`, and `to_pdmp_problem` (whether the compartment compiles to `:absorbing`, `:markov`, or `:competing`/`:single_chain`).
- **Minimal Reproducer:**
```julia
using Catalyst, Distributions, Sellke
rn = @reaction_network begin
    β / N, S + I --> 2I
    γ, I --> R
end
rn_chronic = with_sellke(rn; exits = Dict((:I => :R) => Dirac(Inf)))
prob = SellkeProblem(rn_chronic, [:S => 0, :I => 20, :R => 0], (0.0, 20.0),
                     [:β => 0.0, :γ => 0.5, :N => 20.0])

# Native Sellke: I never recovers (I(20) == 20, R(20) == 0).
sol_s = solve(prob, SellkeIndividual(); seed = 1)   # sol_s[:I][end] == 20

# Lowered DiscreteProblem / ODEProblem leaks `γ = 0.5, I --> R` at full rate:
dprob = DiscreteProblem(prob; dt = 0.5)
sol_d = solve(dprob, SellkeChainBinomial())         # sol_d[:R][end] ≈ 20 instead of 0!
```

### H3. `loglikelihood_sellke_path` returns `-Inf` on valid infinite-horizon chronic-carrier trajectories
- **Location:** `src/diagnostics.jl:720`, `src/diagnostics.jl:733`, `src/diagnostics.jl:1168-1190`, `src/diagnostics.jl:1491-1503`
- **Root Cause:** For an infinite-horizon simulation (`tspan = (0.0, Inf)`, `sol.retcode === Success`), line 1493 sets `τ_c = Inf` for right-censored occupants in `ledger.censored_sojourns` (i.e., chronic occupants who never exit on `[0, ∞)`) and calls `_score_autonomous_censored(gspec, Inf, init_a, T)`. Inside `_score_autonomous_censored`, every branch calls `_logccdf_ad(d, Inf)` (`log P(D > Inf)`), which returns `-Inf` for `Dirac(Inf)` (line 720: `x < Inf` is `false`), `Exponential(Inf)` (line 733: `isinf(x)` returns `-Inf` without checking `isinf(θ)`, unlike `_ExpRateExit(0.0)` on line 634), and `DiscreteNonParametric([1.0, Inf], [0.5, 0.5])` (line 779: `Distributions.logccdf(d, Inf) == -Inf`). Surviving on `[0, ∞)` is the event `{D == Inf}` (`P(D >= Inf)`), so `_score_autonomous_censored` should use inclusive survival (`_logsurv_ge_ad` / `isinf(θ)` check) when `isinf(τ_c)`.
- **Minimal Reproducer:**
```julia
using Catalyst, Distributions, Sellke
rn = @sellke_network begin
    β / N, S + I --> 2I
    @branch I begin
        0.5, ~ Gamma(2.0, 1.0), I --> R
        0.5, ~ Dirac(Inf),      I --> C
    end
end
prob = SellkeProblem(rn, [:S => 0, :I => 2, :R => 0, :C => 0], (0.0, Inf),
                     [:β => 0.0, :N => 2.0])
sol = solve(prob, SellkeIndividual(); save_events = true, seed = 1)
# Whenever at least one founder draws the chronic Dirac(Inf) branch (75% of seeds),
# sol.retcode == Success with finite true path log-likelihood, yet:
loglikelihood_sellke_path(sol)   # returns -Inf instead of finite log-likelihood!
```

---

## Medium Bugs

### M1. `_collect_discrete_atoms!` fails to exclude `Dirac` and has unguarded `floor(Int, ...)` overflows
- **Location:** `src/distributions.jl:575`, `src/distributions.jl:590-599`
- **Root Cause:** `Dirac <: DiscreteUnivariateDistribution`, yet line 590 checks only `d isa DiscreteUnivariateDistribution && !(d isa Distributions.DiscreteNonParametric)` without `!(d isa Dirac)`.
  1. When `Dirac(Inf)` competes with a large-mean discrete clock (e.g., `Poisson(500_000.0)`), `quantile(Dirac(Inf), 1e-15) = Inf` triggers `!isfinite(ql) -> d_lo = 0`, resetting `k_start = 0` instead of `494_389`. The integer loop then hits `max_steps = 100_000` with `surv_last == 1.0` and throws a spurious `DomainError`.
  2. When `t_cap > Float64(typemax(Int))` (e.g., `Dirac(1e20)` competing with `Poisson(5.0)`), line 575 (`floor(Int, t_cap)`) and lines 593 & 596 (`floor(Int, ql)` / `floor(Int, ml)`, where line 596 is outside the `try`) throw uncaught `InexactError(:trunc, Int64, 1.0e20)`.
- **Minimal Reproducer:**
```julia
using Distributions, Sellke
# 1. Spurious DomainError despite Poisson(500_000) spanning only ~11k atoms:
Sellke.surrogate_rates_competing([Dirac(Inf), Poisson(500_000.0)])

# 2. Uncaught InexactError on floor(Int, 1e20):
Sellke.surrogate_rates_competing([Dirac(1e20), Poisson(5.0)])
```

### M2. `:equilibrium` initial condition crashes on `@branch` compartments containing a `Dirac(0.0)` branch
- **Location:** `src/distributions.jl:1788-1792`, `src/distributions.jl:1986-1989`
- **Root Cause:** In `_sample_initial_autonomous_hop_with_age` for `pol === :branching` with `initial_condition = :equilibrium` (`r == 0.0`), line 1987 evaluates `_integrate_exp_surv(spec.branch_dists[k], 0.0)` for every branch. `_integrate_exp_surv` throws `ArgumentError` whenever `m <= 0.0` for *any* individual branch, even when the mixture sojourn $D$ has a strictly positive finite mean $E[D] = \sum_k p_k E[D_k] > 0$ (where the equilibrium age density $f_A(a) = S(a)/E[D]$ assigns probability $0$ to the instantaneous branch and is well-defined — as `GrowthAge(r)` and `:composite` already handle). `_integrate_exp_surv` should allow `m == 0.0` (returning `0.0`), and the `:branching` caller should validate `sum(w) > 0.0` instead.
- **Minimal Reproducer:**
```julia
using Catalyst, Distributions, Sellke
rn = @sellke_network begin
    β / N, S + I --> 2I
    @branch I begin
        0.5, ~ Dirac(0.0),      I --> R1
        0.5, ~ Gamma(2.0, 1.0), I --> R2
    end
end
prob = SellkeProblem(rn, [:S => 10, :I => 5, :R1 => 0, :R2 => 0], (0.0, 10.0),
                     [:β => 0.3, :N => 15.0]; initial_condition = :equilibrium)
solve(prob, SellkeIndividual(); seed = 1)
# Throws ArgumentError("`:equilibrium` initial condition requires finite positive mean sojourn E[D]; got 0.0 for Dirac{Float64}(0.0).")
```

### M3. `_sample_from_age_table` infinite-tail bisection can fail with non-bracketing interval `ArgumentError`
- **Location:** `src/distributions.jl:1511-1528`, `src/distributions.jl:1561-1569`
- **Root Cause:** In `_build_age_density_table`, `panel_mass[n_panels]` for an infinite tail is integrated over `u ∈ [0, 1.0]` using `x = _GL32_NODES[i]` (`u_val = 1.0`). In `_sample_from_age_table`, `sub_cdf_tail(u_val)` integrates over `[0, u_val]` (`x = u_val * _GL32_NODES[i]`), and bisects on `(0.0, u_hi)` with `u_hi = 1.0 - 1e-13`. Because `u_hi < 1.0`, the integral at `u_hi` is strictly smaller than `panel_mass[n_panels]` (for any positive tail density, `sub_cdf_tail(u_hi) + rem_mass < panel_mass[n_panels]`). Whenever `rem_mass` lies in `(integral(u_hi), panel_mass[n_panels])`, `sub_cdf_tail(0.0) < 0` AND `sub_cdf_tail(u_hi) < 0`, causing `Roots.find_zero(sub_cdf_tail, (0.0, u_hi), Roots.Bisection())` to throw `ArgumentError("The interval [a, b] is not a bracketing interval.")`. Checking `sub_cdf_tail(u_hi) <= 0.0 && return u_hi` before bisection eliminates this crash.
- **Minimal Reproducer:**
```julia
using Distributions, Sellke
tbl = Sellke._build_age_density_table(a -> ccdf(Pareto(1.05, 1.0), a), Inf, 21.0)
t_tail = tbl.knots[end]
p_full = tbl.panel_mass[end]
u_hi = 1.0 - 1e-13
# integral at u_hi is strictly < p_full, so for rem_mass = prevfloat(p_full) < p_full,
# sub_cdf_tail(0.0) < 0 and sub_cdf_tail(u_hi) < 0 -> Roots.Bisection() throws ArgumentError.
```

### M4. `with_sellke` silently accepts nonexistent sink overrides `(:I => nothing)` when any non-catalytic `I --> R` reaction exists
- **Location:** `src/distributions.jl:2670-2683`
- **Root Cause:** In the Round 14 validation helper `_has_matching_single_src_rx(src, dst)`, the `dst === nothing` branch checks `all(pr -> _species_symbol(pr) !== src, rx.products) && return true` without verifying that `rx.products` consists solely of declared counter species. For an ordinary move reaction `I --> R`, `rx.products = [R]` trivially satisfies `:R !== :I`, so `_has_matching_single_src_rx(:I, nothing)` falsely returns `true`. `with_sellke` therefore silently accepts an orphaned `(:I => nothing) => Gamma(2.0, 1.0)` specification on a standard SIR network with no `I --> ∅` sink reaction, which is then silently ignored by `compile_autonomous_exits`.
- **Minimal Reproducer:**
```julia
using Catalyst, Distributions, Sellke
sir = @reaction_network begin
    β / N, S + I --> 2I
    γ, I --> R
end
rn_bad = with_sellke(sir; exits = Dict((:I => nothing) => Gamma(2.0, 1.0)))
rep = classify(rn_bad, [:β => 0.4, :γ => 0.2, :N => 100.0])
ae = Sellke.compile_autonomous_exits(rep)
# ae[i_idx].policy == :markov (Gamma(2, 1) was silently dropped!)
```

### M5. `_logpmf_negbin_mean_disp` overflows to `-Inf` for large `y`, small `ϕ`, and tiny `μ`
- **Location:** `src/observations.jl:532`
- **Root Cause:** In the Round 14 Stirling branch (`yp > 1024.0`, `ϕp < 16.0`), line 532 evaluates `- ϕf * _log1p_ratio(μf, ϕf) - yf * log1p(ϕf / μf)`. While the first term uses `_log1p_ratio` to guard against `μf / ϕf` overflow, the second term uses raw `log1p(ϕf / μf)`. When `ϕ / μ > floatmax(Float64)` (e.g. `y = 2000, μ = 1e-308, ϕ = 5.0`), `ϕf / μf` overflows to `Inf` and the function returns `-Inf` instead of the exact finite log-PMF (`≈ -1.4226e6`). Using `_log1p_ratio(ϕf, μf)` matches the first term and prevents overflow.
- **Minimal Reproducer:**
```julia
using Sellke
obs = NegativeBinomialReporting(1.0, 5.0)
observation_loglikelihood(obs, [1e-308], [2000])
# Returns -Inf instead of the finite log-PMF ≈ -1.42258e6.
```

### M6. `score_function_gradient` `is_markov_inhom` bypasses Catalyst-vs-Sellke rate parity and suppressed-exit checks
- **Location:** `src/gradients.jl:293-301`
- **Root Cause:** Round 14 hardened `_is_pure_markov(prob)` (`src/oracles.jl:122-149`) to verify that every active outgoing reaction dropped by Sellke metadata (e.g., `Dirac(Inf)` or zero-weight `@branch`) has zero Catalyst rate and that kept Markov exit rates match Catalyst propensities. However, `score_function_gradient` defines `is_markov_inhom` (lines 293–301) using only `all(sp -> (sp.policy === :markov || sp.policy === :absorbing), values(compile_autonomous_exits(prob.report)))`. On any time-varying hazard model where an autonomous exit is suppressed via `Dirac(Inf)` or zero-weight `@branch`, `is_markov_inhom` evaluates to `true` and scores trajectories with raw Catalyst `rgf!` / `deriv_rgf!` — including the suppressed exit's non-zero propensity in `_int_da_tot`, producing biased/wrong gradients.
- **Minimal Reproducer:**
```julia
using Catalyst, Distributions, Sellke
rn = @reaction_network begin
    β * (1 + 0.2 * cos(t)) / N, S + I --> 2I
    γ, I --> R1
    μ, I --> R2
end
rn_s = with_sellke(rn; exits = Dict((:I => :R1) => Dirac(Inf)))
prob = SellkeProblem(rn_s, [:S => 20, :I => 5, :R1 => 0, :R2 => 0], (0.0, 5.0),
                     [:β => 0.4, :γ => 0.5, :μ => 0.2, :N => 25.0])
est = score_function_gradient(prob, :γ, sol -> Float64(sol[:S][end]); n_replicates = 200, seed = 1)
# Returns nonzero biased estimate instead of 0.0 (or rejecting/using Sellke path likelihood).
```

### M7. `_reactivate_or_carry_absorbing_occ!` fails to carry chronic `τ == Inf` occupants when an existing mixed-support exit or `@branch` chronic branch is cured under `carry_autonomous = true`
- **Location:** `src/solvers/hybrid.jl:3620-3664`
- **Root Cause:** When an occupant enters an active compartment with a mixed finite/infinite exit distribution (e.g. `DiscreteNonParametric([0.5, Inf], [0.5, 0.5])`) or a `@branch` with a chronic branch (`0.5, ~ Gamma(2, 1), I --> R1; 0.5, ~ Dirac(Inf), I --> R2`) and draws `τ == Inf`, it is stored in `absorbing_occ[u_idx]` with `occ_epoch`. If a later `ScheduledIntervention(..., carry_autonomous = true)` replaces that exit with a strictly finite cure (e.g., changing the exit distribution to `Exponential(1.0)`), `_reactivate_or_carry_absorbing_occ!` handles `elseif carry_autonomous` by:
  1. Setting `cand_rxs = Int[]` whenever `new_sp.policy === :branching` (lines 3627–3628), so cured `@branch` chronic occupants are never carried.
  2. Filtering `if d_old_k === nothing || !_dist_has_finite_mass_strict(d_old_k)` (line 3635), which is `false` for `DiscreteNonParametric([0.5, Inf], [0.5, 0.5])` (since `0.5` is finite mass), so 100% of chronic survivors past age `0.5` remain permanently trapped in `absorbing_occ` even after `I --> R` changes to `Exponential(1.0)`.
- **Minimal Reproducer:**
```julia
using Catalyst, Distributions, Sellke
rn = @sellke_network begin
    @parameters β N p_cure
    β / N, S + I --> 2I
    ~ (p_cure > 0.5 ? Exponential(1.0) : DiscreteNonParametric([0.5, Inf], [0.5, 0.5])), I --> R
end
iv = ScheduledIntervention(2.0, [:p_cure => 1.0]; carry_autonomous = true)
prob = SellkeProblem(rn, [:S => 0, :I => 40, :R => 0], (0.0, 20.0),
                     [:β => 0.0, :N => 40.0, :p_cure => 0.0]; interventions = [iv])
sol = solve(prob, SellkeHybrid(CalendarTimeInversion()); seed = 1)
# sol[:I][end] stays ≈ 20 instead of ≈ 0!
```

---

## Low Bugs & Doc/Vignette Errors

### L1. Broken code snippet in `docs/src/vignette_nonmarkovian.md` (unknown species `:D` and mismatched parameters)
- **Location:** `docs/src/vignette_nonmarkovian.md:39-46` (vs `hosp_seir` definition on lines 10–19)
- **Root Cause:** The Round 14 edit added `u0` and `p` for `hosp_seir`, but `hosp_seir` defines species `S, E, I, H, R` (mortality is `I --> ∅`, not `I --> D`) and `@parameters β σ k_E p_H μ_H σ_H k_R γ_R μ_D N`. Lines 39–46 pass nonexistent species `:D => 0` in `u0` and nonexistent parameters `:p_hosp, :θ_E, :μ_I, :σ_I` while omitting required parameters `:σ, :p_H, :σ_H, :k_R, :μ_D`. Running the snippet throws `ArgumentError`.
- **Minimal Reproducer:** Copy and execute lines 8–19 followed by lines 39–46 of `docs/src/vignette_nonmarkovian.md`.

---

## Performance & Inefficiencies

1. **Per-evaluation heap allocation in `_eval_dual_het_entries!` (`src/solvers/individual.jl:104-115`):** Every call allocates `buf = Vector{eltype(out)}(undef, length(d.dual_idxs))` inside hot hazard-evaluation loops across `SellkeIndividual`, `SellkeOrderStat`, `SellkeHybrid`, `SellkeDiscrete`, and `to_volterra_flln`/`to_volterra_fclt`.
2. **Uncached `dual_fn!` RGF compilation in `_build_driven_plan` (`src/solvers/individual.jl:655-664`):** Unlike `base_compiled`, `dual_fn!` calls `Symbolics.build_function(...)` fresh for every new `CompilationReport`.
3. **$O(d_{\text{in}}(j)^2)$ nested loop in `network_sir_message_passing` `rhs!` (`src/gradients.jl:1210-1225`):** For each directed edge `e = (j -> i)`, `ds_cav` is computed with a quadratic nested loop over `in_edges[j]` on every RK4 stage.
