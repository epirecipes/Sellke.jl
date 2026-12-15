# Sellke.jl — Combined Adversarial Audit Report (Round 13, HEAD `92e28c6`)

## Review Panel & Coverage
- **Gemini 4 Carbon** (`lab/reviews/code-review-v13-gemini4-carbon.md`): 21 findings (`0 Critical, 8 High, 9 Medium, 4 Low`) — **21/21 confirmed** (`0` false positives).
- **Claude Code CLI (Opus 5.5, `max` effort)** (`lab/reviews/code-review-v13-claude-opus55.md`): 2 findings (`0 Critical, 0 High, 1 Medium, 1 Low`) — **2/2 confirmed** (`0` false positives); Claude M1 overlaps with and generalizes Gemini H7.
- **Codex CLI (GPT-6.3 Astra):** Hit API usage limit during Round 13 (reset at 6:47 PM); no Round 13 Codex report was produced.

**Combined Deduplicated Confirmed Bugs:** **22** (`0 Critical, 8 High, 9 Medium, 5 Low`; `0` false positives, `0` doc/vignette factual errors).

---

## Confirmed High Bugs (8)

1. **R13-H1** *(Gemini H1)* — `src/solvers/hybrid.jl:3923-3939`, `src/solvers/discrete.jl:1734-1750`: Chronic (`τ == Inf`) autonomous occupants stored in `absorbing_occ` are spuriously resampled on every parameter-updating `ScheduledIntervention` (even unrelated `:β`, even `carry_autonomous = false`). **Fix:** Track `from_inactive::Bool` per `absorbing_occ` occupant (true only when entering an inactive/zero-rate compartment or paused by `_carry_event_heap` on deactivation), and activate only `from_inactive == true` entries when `new_sp` is active.
2. **R13-H2** *(Gemini H2)* — `src/solvers/individual.jl:1573-1589`, `src/solvers/order_stat.jl:385-399`: Periodic `u_eff` rebasing sums only `event_heap.valtree`, permanently erasing chronic (`τ == Inf`) infectives with heterogeneous `[infectivity]`. **Fix:** Maintain per-species `chronic_u_eff` accumulator incremented whenever a non-absorbing compartment draws `!isfinite(τ)`, and initialize `u_eff[u_idx] = chronic_u_eff[u_idx]` during rebasing.
3. **R13-H3** *(Gemini H3)* — `src/solvers/discrete.jl:781-800`: Round 12 regression in `_rx_has_explicit_dwell` checks `v.rx_tag === :direct` instead of `tag === nothing`, falsely rejecting valid `with_sellke(rn; exits = [...])` competing-risks models (whose `v.rx_tag` is `:prog_<src>_to_<dst>`) under `SellkeDiscrete(; hazard_mode = :probability)`. **Fix:** Mirror `compile_autonomous_exits` matching `(tag !== nothing && v.rx_tag === tag) || (tag === nothing && v.source === src_nm && v.dest === dst_nm)`.
4. **R13-H4** *(Gemini H4)* — `src/observations.jl:464-480`: Catastrophic cancellation in `_logpmf_negbin_mean_disp` for `y > 1024` and `1e5 * y < ϕ <= 1e12 * max(y^2, μ^2)`. **Fix:** Evaluate `loggamma(ϕ + y) - loggamma(ϕ) - y * log(ϕ + μ)` via cancellation-free Stirling difference in `x = y / ϕ` using `log1p_minus_x(x) = ln(1+x) - x` series and Bernoulli difference `B(ϕ+y) - B(ϕ)` (AD-safe in `T`).
5. **R13-H5** *(Gemini H5)* — `src/laplace.jl:1226-1240, 294-297`: `dwell_laplace(::InverseGaussian, s)` returns silent wrong `1.0` or `NaN` when `2μ²s/λ` overflows; same overflow vulnerability in `survival_laplace(::InverseGaussianFrailty, H)`. **Fix:** Compute `log_u` in log-domain and use exact asymptotic `exp(λ / μ - exp(0.5 * (log(2) + log(λ) + log(s))))` when `s > 0 && log_u > 60.0` (and AD-safe large-`u` guard in `InverseGaussianFrailty`).
6. **R13-H6** *(Gemini H6)* — `src/laplace.jl:1521-1547`: `euler_lotka_r` switches to linear Taylor at `|x| < 1e-5` without scaling by `(1 + cv2_opt)` (4× error on high-CV² dwells like `InverseGaussian(1, 1e-6)`), and fails to reject infinite-mean distributions (`Pareto(1, 1)`). **Fix:** Require `isfinite(μ) && μ > 0.0`, add cancellation-free exact `InverseGaussian` branch, and guard Taylor fallback with `isfinite(cv2_opt) && abs(x) * (1.0 + cv2_opt) < 1e-6`.
7. **R13-H7** *(Gemini H7 + Claude M1)* — `src/distributions.jl:1387-1452, 1476-1482, 1589-1613`: Finite-cap age quadrature in `_build_age_density_table` and `_integrate_exp_surv` ignores `scale_hint` / `1/r` and lacks an exact `DiscreteNonParametric` sum, losing >20 orders of magnitude on large `t_cap / s_eff` or `r * t_cap` (affecting single-exit, `:competing`, `:branching`, `:composite`, and `AgeDensity(f)`). **Fix:** Use the overflow-free, cancellation-free capped rational map `t(v) = s_eff * u_cap * v / ((1 - v) + v * om_cap)` in `_build_age_density_table`, `_sample_from_age_table`, and `_integrate_exp_surv`; add exact `DiscreteNonParametric` finite sum in `_integrate_exp_surv`; refine `_dist_scale_hint` with `median` when smaller than `mean`.
8. **R13-H8** *(Gemini H8)* — `src/convert.jl:2184`: `DiscreteProblem(prob; hazard_mode = :probability)` checks only `tr.has_nonexp`, allowing `with_sellke` all-`Exponential` dwell overrides (`tr.has_any_auto_override == true`) to slip through and be misinterpreted as per-step exit probabilities. **Fix:** Reject when `hm === :probability && (tr.has_nonexp || tr.has_any_auto_override)`.

---

## Confirmed Medium Bugs (9)

1. **R13-M1** *(Gemini M1)* — `src/gradients.jl:127-185`: `hybrid_saltation_sensitivity` returns `-Inf`/`NaN` sensitivities on valid extreme-scale `log_rate0` crossings (`k == 0 && rate0 == 0` or `k != 0 && rate0 == Inf && |u| < 1e-3`). **Fix:** Compute `dt_star_dβ` and `dt_star_dη` directly using crossing identities eliminating `rate0` and `h_dot` overflow/underflow.
2. **R13-M2** *(Gemini M2)* — `src/laplace.jl:1241-1279, 1316-1326`: `dwell_laplace` returns `NaN`/wrong `Inf` on degenerate discrete cases (`Poisson(0)`, `Bernoulli(0)`, `Binomial(n,0)`, `Geometric(1)`, `NegativeBinomial(r,1)`, zero-weight `DiscreteNonParametric`, `Uniform` at `-1e308`), and fixed `atol = 1e-15` disables adaptive refinement for `Weibull(α < 0.5)` when `t_c << 1e-15`. **Fix:** Short-circuit degenerate parameters and zero weights, guard `!isfinite(x)` for `Uniform`, and set `atol = 0.0` (relative-only) for `Weibull(α < 0.5)`.
3. **R13-M3** *(Gemini M3)* — `src/volterra_limits.jl:104`, `src/waning.jl:788-793`: `_dist_surv_at` returns `1.0` at `a == 0.0` (`Dirac(0)` phantom exposure in `to_volterra_flln`); `waning_flln` skips `surv_τ(0.0)` when `t1 == t0`. **Fix:** Change `a <= 0.0` to `a < 0.0` in `_dist_surv_at`, and apply `surv_τ(0.0)` in `waning_flln`'s `t1 == t0` branch.
4. **R13-M4** *(Gemini M4)* — `src/solvers/hybrid.jl:2848, 2917-2925`, `src/lowrank_epn.jl:208, 322, 344`, `src/waning.jl:398, 517, 557`: Unscaled `1e-12`/`1e-13` `saveat` tolerances prematurely terminate `SellkeHybrid` (`n_xc > 0`) on short horizons or swallow/prematurely flush `saveat` points in `simulate_lowrank` and `simulate_waning`. **Fix:** Scale tolerances by horizon span and flush `saveat` at exact `<= t` (with span-scaled `tol_sv0` at `t0`).
5. **R13-M5** *(Gemini M5)* — `src/solvers/final_size.jl:422-531`: `_extract_unit_beta_scale` misses `with_sellke` closure specs whose mean is invariant in `param` (`param_syms = Symbol[]`). **Fix:** Verify compiled autonomous exit specs and heterogeneity distributions are identical across `r1, r2, r3`.
6. **R13-M6** *(Gemini M6)* — `src/classify.jl:1147-1230`: L1.7 finite-infectiousness check bypassed by `with_sellke(..., Dirac(Inf))` (or zero-finite-mass exits) on cyclic autonomous graphs, causing infinite loop in `final_size`. **Fix:** Build an effective escape rate matrix excluding autonomous edges with zero probability of finite dwell (or zero branch weight) before running `_check_l1_7_finite_infectiousness`.
7. **R13-M7** *(Gemini M7)* — `src/problem.jl:748-751`: `solve(prob, SellkeAuto(); save_events = true, save_transmission_tree = true)` silently drops both flags on `@susceptibility` waning models. **Fix:** Throw `ArgumentError` when `resolved_alg isa SellkeWaning && (save_events_eff || save_tree_eff)`.
8. **R13-M8** *(Gemini M8)* — `src/discrete_methods.jl:261-288`: `discrete_score_gradient` suffers avoidable `1 - pI` / `1 - pR` precision loss and premature `DomainError` for `hI ∈ [34, 37]` / `γ*dt ∈ [34, 37]`. **Fix:** Cancel `exp(-h) / (1 - p) == 1` algebraically in both `:β` and `:γ` branches.
9. **R13-M9** *(Gemini M9)* — `ext/SellkeOrdinaryDiffEqExt.jl:34-37`: Unconditionally indexes `sol.t[end]`/`sol.u[end]` before checking `isempty`, throwing `BoundsError` on `InitialFailure`. **Fix:** Guard `isempty(sol.t) || isempty(sol.u)` and return `(t = t0, y = copy(y0), hit = false, status = :failed)`.

---

## Confirmed Low Bugs (5)

1. **R13-L1** *(Claude L1)* — `src/inference_ncp.jl:989-1003`: Round 12 regression where `ncp_smc` pairs exact `logpdf(θ_exact)` with clamped `η`'s Jacobian `lj_rt` when `_to_unconstrained` clamps `θ` near a boundary. **Fix:** Use `(θ_rt, lp_rt, lj_rt)` whenever `!isfinite(lp_exact)` or `θ_rt` does not match `θs[p]`.
2. **R13-L2** *(Gemini L1)* — `src/solvers/hybrid.jl:2020`: `_step_chv!` thinning uses `λ_tot` instead of `max(λ_tot, ε_floor)` when `0 < λ_tot < ε_floor`. **Fix:** Use `max(λ_tot, 1e-14)`.
3. **R13-L3** *(Gemini L2)* — `src/discrete_methods.jl:891-905`, `src/gradients.jl:943-955, 1042-1056, 1094, 1155-1165`, `src/lowrank_epn.jl:715-720`, `src/waning.jl:188-199, 286-290`, `src/sensitivity.jl:973`: Missing input bounds/sign/replicate/support validations and `0.0 * Inf = NaN` at `gradients.jl:1094`. **Fix:** Add entry validations and `isfinite(Hi) ? exp(-Hi) * Hi : 0.0`.
4. **R13-L4** *(Gemini L3)* — `src/interventions.jl:580-590`: `lift_interventions` docstring contradicts its `split_counts::Bool = true` signature and default behavior. **Fix:** Update docstring to match signature and default.
5. **R13-L5** *(Gemini L4)* — `src/solvers/discrete.jl:813`: Error message says `hazard_mode = :hazard` instead of `:exp_survival`. **Fix:** Update symbol name in error string.

---

## Highlighted Non-Bug Inefficiencies (For Future Reference)

1. `src/gradients.jl:1198-1212` (`network_sir_message_passing`): $O(\sum_j d_j^3)$ per RK4 stage; prefix/suffix products reduce to $O(\sum_j d_j)$.
2. `src/convert.jl:1761-1769` (`_coupled_ode_rhs!`): Per-evaluation scratch vector allocations for `Float64` solves.
3. `src/solvers/hybrid.jl:747` (`_remove_auto_occupants_random!`): $O(|\text{heap}|)$ heap rebuild on `transfer_pop` pulse; lazy-deletion mask would make it $O(k \log |\text{heap}|)$.
4. `src/oracles.jl:412-413, 529-546` (`ctmc_sensitivity`, `ctmc_transient(:expm)`): Dense matrix exponential where only one row `[p₀, 0] * exp(tM)` is needed; uniformization or Krylov `expv` is $O(\text{nnz}\cdot qt)$.
5. `src/rare_events.jl:28-35, 153-161` (`rb_order_stat_logprob`): $O(k^3)$ repeated `loggamma` calls per sample; precomputed log-factorial table removes them.
6. `src/volterra_limits.jl:867-972` (`to_volterra_fclt`): Per-step/path buffer and `Dict` allocations inside inner loop.
7. `src/oracles.jl:603-613` (`ball_final_size_exact`): Repeated `BigInt` binomials and power computations inside double loop.
