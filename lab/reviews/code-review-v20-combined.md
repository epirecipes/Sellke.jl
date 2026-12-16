# Round 20 Combined Triangulated Audit — `Sellke.jl` (`HEAD = ac4bfd8`)

**Reviewers (Rotated-Slice Partitioned + Shared-Diff Audit across all 42 `src/` and `ext/` files):**
1. **Claude Opus 5.5 (`--effort max`):** Shared diff `ac4bfd8` + Slice A (16 files) — [`code-review-v20-claude-opus55.md`](code-review-v20-claude-opus55.md) (**11 / 16 Slice A files clean**; 14 findings).
2. **Codex GPT-6.3 Astra (`high`, live Julia 1.13.4 probing):** Shared diff `ac4bfd8` + Slice B (15 files) — [`code-review-v20-codex-gpt63astra.md`](code-review-v20-codex-gpt63astra.md) (31 findings with live reproducers).
3. **Gemini 4 Carbon (`research` subagent):** Shared diff `ac4bfd8` + Slice C (11 files) — [`code-review-v20-gemini4-carbon.md`](code-review-v20-gemini4-carbon.md) (**6 / 11 Slice C files clean**; 11 findings).

## Executive Summary

Every finding was independently audited against exact source lines. Zero false positives were found. Deduplicating overlapping shared-diff findings across all three reviewers yields **39 confirmed bugs (0 Critical, 7 High, 18 Medium, 11 Low, 3 Doc)**, of which 13 are direct Round 19 regressions/incomplete fixes (`R19-*`) and 26 are newly surfaced deep edge cases across Slices A–C.

| Severity | Confirmed Deduplicated | Breakdown |
|---|---:|---|
| Critical | **0** | — |
| High | **7** | `R20-H1`–`R20-H7` |
| Medium | **18** | `R20-M1`–`R20-M18` |
| Low | **11** | `R20-L1`–`R20-L11` |
| Doc | **3** | `R20-D1`–`R20-D3` |
| **Total** | **39** | **0 false positives** |

---

## Deduplicated Confirmed Findings

### High (7)
- **`R20-H1`** (`X20-H1`, `O20-M1`; R19 regression) — `src/lowrank_epn.jl:391, 422`: Ordinary and simultaneous recovery paths subtract unbalanced `lr.W_inf[j, r]` instead of balanced `W_inf[j, r]`.
- **`R20-H2`** (`G20-H1`, `X20-H2`, `O20-H1`; R19 regression) — `src/laplace.jl:299, 354, 359-360, 442, 449-450, 462, 533, 543-545, 564, 649, 817-818, 852-854, 1034, 1069-1071`: Primal-equality shortcuts in `_log1p_ratio_safe` and `DegreePGF` (`NegativeBinomial`, `Binomial`, `DiscreteNonParametric`) drop `ForwardDiff.Dual` partials at boundary values `0` / `1` (note: must guard with `isa AbstractFloat`, NOT `iszero`/`==`, because `ForwardDiff.Dual(0.0, 1.0) == 0.0` is `true`).
- **`R20-H3`** (`G20-H2`, `X20-M3`, `O20-L6`; R19 regression) — `src/laplace.jl:487-491, 506-511, 581-585, 626-630, 688, 727`: Large shape `k` overflows `k*(k+1)` to `Inf` while `a_over_d^2` underflows to `0` (`Inf * 0 = NaN`) in `_survival_laplace_d2`/`infectivity_laplace_deriv`, and overflows `mean_a * k` in `effective_hazard` (`GammaFrailty`, `TweedieFrailty`, `BivariateTraitLaplace`).
- **`R20-H4`** (`G20-H3`, `X20-H4`, `O20-H1`, `O20-L4`, `X20-M1`; R19 regression) — `src/diagnostics.jl:807-855, 1191-1206, 1227, 1239`: `_log_incbeta_ad`/`_log_incbeta_cf_ad` drops `∂/∂b` at `bp == 1.0`, loses precision via `log(omz)` when `z = 1e-18` (`ap == 1.0`), uses primal-only `abs(_primal_f64(del) - 1.0)` (stopping early at integer `b` Duals), and truncates at 400 iterations without scaling or convergence check; sibling `_logccdf_ad(Poisson)` overflows `ceil(Int, 12*sqrt(a))` before `min`, uses primal-only stop check, and truncates near large means `λ = 1e12` (delegate large-`a` / near-mean regime cleanly via `_gamma_logp_ad`/`_gamma_logq_ad` and scale CF budget with convergence fallback).
- **`R20-H5`** (`X20-H3`, `O20-M4`; R19 regression) — `src/diagnostics.jl:657-712, 1110-1241, 1768-1816, 2140-2143`: Passing `tol = 0.0` to `_logccdf_ad` still snaps within `8*eps` (wrong for `prevfloat(1.0)` on discrete/censored/truncated dwells), and `_score_autonomous_censored` tests `t_ent + τ_c > t_end` instead of testing whether a boundary atom `a` near `τ_c` satisfies `t_ent + a > t_end`.
- **`R20-H6`** (`G20-H4`, `X20-M6`; R19 regression) — `src/observations.jl:545-557`: `_logpmf_negbin_logmean` lacks the `yp == 0` and large-`ϕ` gamma-ratio guards from `_logpmf_negbin_mean_disp`, causing `Inf - Inf = NaN` or silently dropping `y * log(ϕ)`.
- **`R20-H7`** (`X20-H5`) — `src/solvers/hybrid.jl:1700, 1843, 2111, 2189-2196`: `CHVInversion` with `phantom_rate > 0` uses unfloored `λ_tot` for time integration but `max(λ_tot, 1e-14)` for event selection, discarding genuine small-rate events.

### Medium (18)
- **`R20-M1`** (`G20-M1`, `X20-M4`; R19 regression) — `src/lowrank_epn.jl:124-163`: `_balance_lowrank_factors` shifts columns by column maxima only, underflowing smaller positive entries to `0.0`.
- **`R20-M2`** (`G20-M2`, `O20-L5`; partial R19 regression) — `src/distributions.jl:669-724, 2106, 2126-2137, 2385-2399`: Missing `Truncated` branch in `_safe_logcdf_strict`; wrong `e_back` (should be `-logq`) at L2106 and linear `_safe_cdf <= qc` comparison in deep left tails at L2134 of `_safe_quantile_right`; raw `Distributions.invlogcdf`/`quantile` in `sample_conditional_residual(::LocationScale)` (`σ < 0`).
- **`R20-M3`** (`G20-M3`) — `src/rare_events.jl:226-243, 251-265`: `_compute_esscher_tilt` `:auto` overflows `θ_new = θ0 * ratio` (or `d.μ + δ`) to `Inf`, producing `NaN` in `_log_dwell_lr`.
- **`R20-M4`** (`G20-M4`) — `src/diagnostics.jl:364-449`: `loglikelihood_jump_path` silently ignores negative/`NaN` propensities on unfired enabled reactions and evaluates `a_tot * dt` without `dt > 0.0` guard (`Inf * 0 = NaN`).
- **`R20-M5`** (`G20-L3`, `X20-M2`, `O20-M2`; partial R19 fix) — `src/convert.jl:1860, 1908-1916`, `ext/SellkeJumpProcessesExt.jl:155-159`, `ext/SellkePDMPExt.jl:150-155`: Compose `_FlowHazardMult` validation callback via `CallbackSet` with user `callback` (plus `u_modified!(integrator, false)` and integrator-`abstol`-scaled tolerance so `Rosenbrock23` decaying flows don't false-throw), attach the same accepted-step callback to `JumpProblem`'s inner `ODEProblem`, and validate `_FlowHazardMult` at accepted jump evaluation (`!issum`) in `SellkePDMPExt`.
- **`R20-M6`** (`O20-M3`) — `src/convert.jl:2054-2065, 2095, 2196`: `_chain_binomial_step!` (used by `FunctionMap()`) applies full `cb.dt` on shortened final/`tstop`/custom-`dt` steps and executes an extra generation in `:probability` mode.
- **`R20-M7`** (`X20-M7`) — `src/discrete_methods.jl:108-112, 279-285, 368-378, 411, 430-431, 770-779, 841-854`: Recoverable overflow in precomputed `β * dt` and derivative products (`discrete_fluctuation_covariance`, `discrete_weak_derivative_gradient`) and `NaN` covariance on extinct `i0 = 0` when `β * dt = Inf`.
- **`R20-M8`** (`X20-M8`) — `src/solvers/hybrid.jl:413, 421, 462-469, 2820-2842`: Hardcoded `1e-14` / `eps(1.0)` time-bracket floors exceed subunit horizons `(0.0, 1e-18)` in `CalendarTimeInversion` / `QuadratureInversion`.
- **`R20-M9`** (`X20-M9`, `O20-L8`; R19 regression) — `src/dsl.jl:13-24, 1313-1320`: `@branch` Catalyst surrogate scaling underflows/overflows when weights & means span opposite extremes or `m_max = Inf`, and `Symbolics.derivative(::typeof(_safe_div), ...)` is ignored by Symbolics 7 (needs `Symbolics.@register_derivative`).
- **`R20-M10`** (`X20-M10`; R19 regression) — `src/solvers/final_size.jl:1416-1506`: Bounded 8-step lattice adjustment in `_prior_interval_mass_and_sample` returns excluded samples (`>= hi`) and wrong mass when >8 integer lattice points map to the same `Float64`.
- **`R20-M11`** (`X20-M11`) — `src/solvers/final_size.jl:197-215`: Final-size pressure forms `ι * τ` before multiplying by `B_coeff`, overflowing/underflowing intermediate severity.
- **`R20-M12`** (`X20-M12`) — `src/classify.jl:1211-1230` & solvers (`individual.jl`, `order_stat.jl`, `discrete.jl`, `network.jl`, `final_size.jl`, `hybrid.jl`): Overflowing hazard sums/products (`a = 1e308, b = 1e308`, `2 * 1e308`) corrupt `P`, `Inf/Inf` normalized contact weights, zero-length horizon spurious fires, and finite-rate pressure/waiting times.
- **`R20-M13`** (`X20-M13`) — `src/solvers/discrete.jl:41-43, 2476-2512`: Graph `:probability` validation returns early on `p == 1.0`, admitting subsequent `p > 1.0` candidates instead of throwing `DomainError`.
- **`R20-M14`** (`X20-M14`) — `src/solvers/discrete.jl:1100-1102, 1271, 1776, 2273, 2842, 3408, 3882, 4263` & `src/convert.jl:2494-2495, 2562-2571`: Discrete `saveat` uses grid-rounding tolerance on user observation timestamps, exposing post-transition states at `prevfloat(t_step)` (and `0.875` before a step at `t0 = 1e14`).
- **`R20-M15`** (`X20-M15`) — `src/solvers/discrete.jl` & `src/solvers/hybrid.jl:3254, 3270`: `maxevents` budget can be exceeded while returning `Success` (and `SellkeHybrid(; maxevents = 0)` executes 1 event).
- **`R20-M16`** (`X20-M16`) — `src/interventions.jl:22-36, 432, 445-449, 530, 545, 570`: Signed-zero (`0.0` vs `-0.0`) intervention times duplicate state pulses.
- **`R20-M17`** (`X20-M17`) — `src/stratify.jl:568-576`: `stratify` only drops direct split-param observables, leaving transitive dependent observables (`Bar ~ Foo + I`) referencing deleted symbols.
- **`R20-M18`** (`X20-M18`) — `src/solvers/hybrid.jl:2410-2419, 2448-2466`: `ThinningInversion` with declared `λ_bar == 0.0` tolerates positive hazards up to `1e-12` instead of throwing `DomainError`.

### Low (11)
- **`R20-L1`** (`G20-L1`, `X20-M5`; R19 regression) — `src/distributions.jl:2876-2880, 2993-2994`: `_sample_euler_lotka_single` and `_integrate_exp_surv` underflow to `0.0` when `r * sc_d` overflows to `Inf`.
- **`R20-L2`** (`G20-L2`) — `src/diagnostics.jl:1631-1714, 2059-2063, 2129-2132`: Zero-age `InitialHistory` founder check uses `>> 32` instead of `>> 48`, misclassifies `Dirac(0.0)` upstream transitions at `t0`, and `_score_autonomous_exit` does not reject `conditioned && τ <= init_age`.
- **`R20-L3`** (`X20-L1`) — `src/distributions.jl:312-322, 336`: `lognormal_mean_cv` (`Float32` `1f25`, `1e-200`) and `lognormal_mean_sd(1e-300, 1e300)` overflow/underflow.
- **`R20-L4`** (`O20-L1`) — `src/convert.jl:2365`, `src/problem.jl:872`: `DiscreteProblem(prob)` silently ignores non-PRNG `prob.noise` when `rng === nothing`.
- **`R20-L5`** (`O20-L2`) — `src/convert.jl:213`: `_is_exact_erlang` calls `round(Int, kf)` before checking `kf < 2.0^53`, throwing `InexactError` on large Gamma shapes.
- **`R20-L6`** (`O20-L3`) — `src/volterra_limits.jl:153-161`: Volterra competing-exit atom filtering omits the `16*eps` `LocationScale` snap tolerance used by survival evaluation.
- **`R20-L7`** (`O20-L7`) — `src/inference_ncp.jl:114-119`: `gaussian_noise_dim` undercounts `n_groups_per_class` when `@flow` reactions coexist with ordinary reactions on the same driven species.
- **`R20-L8`** (`X20-L2`) — `src/interventions.jl:482-491`: Composed `scale_param` multipliers underflow `scale_prod` before multiplying by base parameter.
- **`R20-L9`** (`X20-L3`) — `src/solvers/final_size.jl:1683-1687`: `rao_blackwell_posterior` ESS underflows to `0.0` for equal tiny nonzero weights.
- **`R20-L10`** (`X20-L4`) — `src/solvers/individual.jl:1969`, `src/solvers/rtc.jl:409`: Population-consistency warning calls `round(Int, N_val)`, throwing `InexactError` for large finite `N = 1e30`.
- **`R20-L11`** (`X20-L5`) — `src/adapter.jl:459-475, 527-538, 611-615`, `src/problem.jl:85-95, 107-119`: `Dict{Any, Float64}` with `Symbol` keys breaks `resolve_u0`/`remake`/`compile_propensities`, and `compile_propensities(ad, ::Dict{Any, Float64})` skips `NaN`/non-finite validation.

### Doc (3)
- **`R20-D1`** (`X20-D1`, `O20-D1`; R19 regression) — `src/laplace.jl:291-307`: `survival_laplace` docstring attached to private `_log1p_ratio_safe`.
- **`R20-D2`** (`X20-D2`) — `ext/SellkeJumpProcessesExt.jl:260`: Error recommends `SellkeOrderStat()` for `save_transmission_tree = true`.
- **`R20-D3`** (`X20-D3`) — `src/contact.jl:12-13, 184-187, 230`: Docstrings advertise nonexistent positional `Households(sizes, β_global, β_local)` and 1-arg `MultiLayer(layers)` constructors.

---

## Non-Bug Performance Cleanups (Tracked & Applied Where Trivial)
1. Remove unused `grouped_map` construction/caching in `loglikelihood_sellke_path` (`src/diagnostics.jl:1900-1935, 1975`).
2. Call `SciMLBase.u_modified!(integrator, false)` in `ODEProblem`'s `_FlowHazardMult` validation callback (`src/convert.jl:1908-1915`).
3. Avoid promoting constant `Float64` `k` to `Dual` in `_logccdf_ad(Gamma, x)` (`src/diagnostics.jl:1077`) so `_gamma_logq_ad` keeps its fast path when only `θ` is Dual.
4. Remove unused dead `h`/`p_hi`/`p_lo` precomputations in `src/gradients.jl:298-301, 734`.
5. Still open (deferred, non-bug): per-step allocations in `src/volterra_limits.jl:630, 1057, 1127`.
