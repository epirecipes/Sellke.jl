## Critical

None

## High

**R18-H1. `@infectivity` on a driven species crashes `SellkeHybrid` and `SellkeDiscrete`** (Round 17 regression, loud)
- **Where:** calls at `src/solvers/hybrid.jl:4439` and `src/solvers/discrete.jl:1949`; definition at `src/solvers/hybrid.jl:746-747`.
- **Trace:** Both new calls pass seven positional arguments, but the only method takes five. They run once per initial member of a driven species that has a kernel, and nothing rejects such models earlier.
- **Trigger:** the fixture at `test/test_review_v17_regressions.jl:372-377` (`@infectivity S(a) = exp(-a)`, 20 initial `S`), then `solve(p_dik, SellkeHybrid())` or `solve(p_dik, SellkeDiscrete(; dt = 0.1))`. That test only calls `can_convert_volterra`.
- **Expected / actual:** a solution / `MethodError`. `SellkeAuto` also picks `SellkeHybrid` for these models.
- **Fix:** drop the trailing `d_sp, t0` at both calls and add a solve test.

**R18-H2. Declaring a pure counter makes the problem impossible to construct** (Round 17 regression, loud)
- **Where:** `src/classify.jl:1021`, reached from the new branch at `src/classify.jl:414-418`.
- **Trace:** The new branch sets `rx_dests[r] = nothing` for a reaction that only increments a declared counter. Line 1021 then builds its message with `sp_names[nothing]`.
- **Trigger:** `β/N, S + I --> 2I; γ, I --> R; θ, I --> I + Tests` with `SellkeProblem(...; counter_species = [:Tests])`.
- **Expected / actual:** a `:trajectory` model / `ArgumentError` (invalid index `nothing`). Before Round 17 this model was `:rtc` and solvable. The Round 17 test (lines 142-148) never declares `Tests` as a counter.
- **Fix:** handle `nothing` when building the message. The solvers already handle it (`hybrid.jl:3079`, `discrete.jl:1676`, `individual.jl:1738`).

**R18-H3. The sampled reaction label in `SellkeHybrid` corrupts path likelihoods and score gradients** (Round 17 regression, silent)
- **Where:** `src/diagnostics.jl:374-376` (used at 396) and `src/gradients.jl:433-436` (used at 465). The cause is `src/solvers/hybrid.jl:2986-2998`.
- **Trace:** When driven reactions share a source and net change, `save_events = true` now records a randomly drawn member instead of always the first. Both scorers key `grouped_map` on the first member only. Events carrying any other label are scored with that reaction's rate alone, not the group total.
- **Trigger 1:** solve `β1/N, S + I --> 2I; β2/N, S + A --> I + A; γ, I --> R; δ, A --> R` with `SellkeHybrid()` and `save_events = true`, then call `loglikelihood_jump_path(sol)`. With equal rates, each event labelled 2 is off by log(1/2) = −0.693.
- **Trigger 2:** the same network with `β1*(1 + 0.2*cos(t))/N`, then `score_function_gradient(prob, :β2, f)`, which auto-selects `SellkeHybrid`. With equal rates the mean event score is 0.75/β2, but the integral term it must cancel averages 0.5/β2. The documented unbiased estimator is therefore biased.
- **Fix:** register every member, `for r in rxs_in_grp; grouped_map[r] = rxs_in_grp; end`, as `diagnostics.jl:1799-1804` already does.
- **Same cause:** the label draw uses `LANE_BRANCH` with `sub_id = 2`, but `src/inference_ncp.jl:265-266` maps only 0 and 1. On these models `ncp_elliptical_slice` and `ncp_smc` throw "unmapped … lane(s)" with `alg = SellkeHybrid(), save_events = true`. Reserve a third slot and update the docstring at lines 25-26.

## Medium

**R18-M1. `simulate_split_coupled` throws at total extinction** (Round 17 regression, loud)
- **Where:** `src/sensitivity.jl:926-932`.
- **Trace:** The old code turned a `NaN` propensity into 0; the new code throws on it. The sibling at `src/gradients.jl:586-589` checks `_is_rx_enabled` first, but this function does not.
- **Trigger:** `β/(S + I), S + I --> 2I; γ, I --> D` from `S=0, I=1, D=0` on (0, 20), with β=0.5 and γ=2. After the death, the first rate is 0/0.
- **Expected / actual:** final state `[0, 0, 1]` / `DomainError`. `compare_couplings` also fails, because `:split` is in its default list.
- **Fix:** set the rate to 0 when the reaction is not enabled, before validating.

**R18-M2. `_inv_dwell` on a discrete `Censored` rejects the draw before clamping it** (Round 17 regression, loud)
- **Where:** `src/noise.jl:252-255`.
- **Trigger:** `Sellke._inv_dwell(censored(Poisson(5.0) - 2.0; lower = 0.0), -log1p(-0.01), 0.01)`.
- **Expected / actual:** 0.0 / `DomainError(-1.0)`. As a dwell law this fails on 4.0% of draws.
- **Fix:** `clamp(_inv_dwell_unvalidated(d.uncensored, e, u), lo, hi)`.

**R18-M3. Boundary checks on raw dual numbers fail with real ForwardDiff** (Round 17 fix incomplete, silent and loud)
- **Where (wrong result at a valid boundary):** `src/observations.jl:446, 450, 499, 550, 809`. Lines 455, 460, 501 and 552 have the same pattern but still give the right value.
- **Where (constructor throws):** `src/laplace.jl:77, 95, 113`.
- **Trace:** ForwardDiff 1.5.0 breaks value ties using the partials (`dual.jl:399-417`), so `Dual(1.0, 1.0) <= 1` is false.
- **Triggers:**
  - `ForwardDiff.derivative(ρ -> observation_loglikelihood(BinomialReporting(ρ), [5.0], [5]), 1.0)` gives value −Inf and derivative 0; expected 0 and 5. Round 17 made this constructor accept the dual, so a loud error became silent.
  - `ForwardDiff.derivative(sp -> observation_loglikelihood(PrevalenceSurvey(100; sensitivity = 0.9, specificity = sp), [0.0], [0]), 1.0)` gives 0; expected 100.
  - `ForwardDiff.derivative(e -> survival_laplace(LeakyVaccine(0.5, e), 2.0), 1.0)` throws; expected 1.0. The Round 17 test of this case passes only because `_R17Dual` compares values alone (test lines 40-42).
- **Fix:** compare `_primal_f64(...)` at every line above.

**R18-M4. Affine discrete dwells still use an unsnapped `(t - μ)/σ` in survival functions** (Round 17 fix incomplete, silent)
- **Where:** `src/distributions.jl:516, 518, 607, 609-611, 695, 697`; residual sampling at `2085-2091`; carry at `1695`. The carry snap at `1657-1688` also skips mixtures with a censored component.
- **Trigger:** `d = 1.0 + 0.1*Poisson(3.0)` at `t = 1.2`. Here `(1.2 - 1.0)/0.1` is 1.9999999999999996, so the atom at 2 is not counted as passed.
- **Expected / actual:**
  - `Sellke._safe_ccdf(d, 1.2)`: 0.577 / 0.801.
  - `surrogate_rates_competing([d, Dirac(100.0)]).mean_min`: 1.3 / 1.3395. This feeds the conversions at `convert.jl:321, 355, 382`.
  - `sample_conditional_residual` at age 1.2 returns about 4e-17 with probability 0.28, although `D > 1.2` excludes that atom.
- The likelihood side does snap (`diagnostics.jl:692`), so simulator and likelihood disagree.
- **Fix:** use one shared affine inverse that snaps to the lattice point whose image is `t`.

**R18-M5. Discrete mixtures inside `Truncated` or affine wrappers give off-lattice dwells** (Round 17 fix incomplete, silent)
- **Where:** `src/noise.jl:262, 266, 269-279, 289`; `src/distributions.jl:1762-1774, 1850`.
- **Trace:** Distributions has no `quantile` for discrete mixtures, so these branches fall back to `_inv_logccdf_safe`. Its integer search excludes mixtures, so it returns a bracket midpoint about 1e-13 below the atom. The likelihood tolerance is 8 ulps of the event time (`diagnostics.jl:1942`).
- **Trigger:** `~ 1.0 + MixtureModel([Poisson(2.0), Poisson(6.0)]), I --> R` on (0, 30), solved with `SellkeIndividual()` and `save_events = true`, then `loglikelihood_sellke_path(sol)`.
- **Expected / actual:** finite / `-Inf` once any recovery is recorded.
- **Fix:** round the root to the nearest atom with positive mass.

**R18-M6. `Distributions.quantile` is still called unguarded on truncated and mixture laws** (missed siblings, loud and silent)
- **Where (throws):** `src/laplace.jl:1821, 1840, 1940, 1985`; `src/noise.jl:909`; `src/sensitivity.jl:211-212`; `src/lowrank_epn.jl:517-518`.
- **Where (silently wrong):** the `laplace.jl` lines above and `src/noise.jl:269-276, 294-321`.
- **Trace:** `quantile(::Truncated)` converts its bounds to the base quantile's type, so a left-truncated Poisson attempts `Int(Inf)`. It also evaluates the base at `lcdf + p*tp`, so once `lcdf` rounds to 1.0 it returns the upper bound for every `p`. The guard at `noise.jl:298` covers only a top-level continuous `Truncated`.
- **Loud triggers:**
  - `dwell_laplace(truncated(Poisson(3.0); lower = 1), 0.5)` throws `InexactError`; expected 0.2709. Its callers at `laplace.jl:2030, 2095` and `oracles.jl:704` are affected too.
  - `dwell_laplace(censored(MixtureModel([Poisson(2.0), Poisson(5.0)]); lower = 1), 0.5)` throws `MethodError`.
- **Silent triggers:**
  - `dwell_laplace(truncated(Gamma(2.0, 1.0); lower = 50.0), 0.1)` gives about 4e-5; exact value 6.11e-3.
  - `Sellke._inv_dwell(truncated(Geometric(0.5), 60, 70), e, u)` is 70 for every `u`.
  - `1.0 + truncated(Exponential(1.0), 40.0, 60.0)` always draws 61.
- **Fix:** add one `_safe_quantile(d, u)` that uses `_inv_logccdf_safe` when precision is lost or `quantile` throws. It also needs the atom rounding from R18-M5.

**R18-M7. `_prob_at_inf` ignores infinite-scale `Gamma`, `Erlang` and `Weibull`** (older, silent)
- **Where:** `src/distributions.jl:711-751`; used at `distributions.jl:1127, 1630`, `hybrid.jl:3874-3875, 3976, 3993, 4039` and `rare_events.jl:632`.
- **Trigger:** κ = 0 and `ScheduledIntervention(10.0, :κ => 0.2; carry_autonomous = true)` with:
```julia
@branch I begin
    0.5, ~ Gamma(2.0, 1.0),      I --> R
    0.5, ~ Gamma(3.0, 1 / (3κ)), I --> C
end
```
- **Expected / actual:** people parked on the second arm start leaving after t = 10, as they do with `Exponential(1/κ)` / they never leave, because `hybrid.jl:3976-3977` skips the arm.
- **Fix:** return 1.0 for these families when the scale is infinite, as `diagnostics.jl:1606-1607` does.

**R18-M8. Dual-valued parameters reach CDFs that accept only floats** (Round 17 fix incomplete, loud)
- **Where:** `src/diagnostics.jl:1123` (`Poisson`, `Binomial`, `NegativeBinomial`), `1125`, and `800` (`Gamma`/`Erlang` CDF, reached from 826, 913, 1197).
- **Trace:** ForwardDiff has a `gamma_inc` rule for the second argument only, and SpecialFunctions has no dual method.
- **Trigger:** `~ Poisson(λ), I --> R` with one person still infectious at the end, then `ForwardDiff.derivative(λ -> loglikelihood_sellke_path(sol, [:λ => λ]), 3.0)`.
- **Expected / actual:** a finite score, as the docstring promises / `MethodError`.
- **Fix:** for `Gamma`/`Erlang` use `log1mexp(_logccdf_ad(d, x))`; for `Poisson` use the complement of `_gamma_logq_ad(k + 1, λ)`; for the other two use a finite log-sum of `logpdf`.

**R18-M9. The default `:prevalence` signal returns recovered counts when `I` is driven** (Round 17 fix incomplete, silent)
- **Where:** `src/observations.jl:318-327`, exposed by `src/classify.jl:496-507`.
- **Trace:** If no autonomous species has an exit, the code falls back to `sc.autonomous[1]`. Round 17 now classes a species with a time-dependent exit rate as driven, which leaves only the absorbing `R`. Density-dependent recovery such as `γ*K/(K + I)` already had this problem.
- **Trigger:** `β/N, S + I --> 2I; γ*(1 + 0.3*cos(0.1*t)), I --> R`, then `observed_signal(sol, [0.0, 5.0, 10.0]; mode = :prevalence)`.
- **Expected / actual:** counts of `I`, or an ambiguity error / counts of `R`.
- **Fix:** throw the same kind of error as line 344 when no non-absorbing autonomous species exists.

**R18-M10. The default `:incidence` guard misses interventions set on the algorithm** (Round 17 fix incomplete, silent)
- **Where:** `src/observations.jl:338`, which checks only `sol.prob.interventions`.
- **Trigger:** in a model with a `V` species, solve with `SellkeHybrid(CalendarTimeInversion(); interventions = [ScheduledIntervention(5.0, Pair{Symbol, Float64}[]; state_pulses = [StatePulse(:transfer, :S, :V, 20, true)])])`, then call `observed_signal(sol, [0.0, 4.0, 6.0, 10.0])`.
- **Expected / actual:** the "Ambiguous default" error, as for problem-level pulses / 20 vaccinated people counted as infections.
- **Fix:** pass `_solution_interventions(sol)`, as line 159 does.

## Low

**R18-L1. Censoring exactly at a dwell atom scores `-Inf`** (older, silent)
- **Where:** `src/diagnostics.jl:1655, 1665, 1684, 1686`, through the tolerance at 996-997.
- **Trigger:** tspan (0.1, 0.3), one founder, `~ Dirac(0.2), I --> R`. The exit is scheduled at 0.30000000000000004, so the person is censored at age 0.19999999999999998.
- **Expected / actual:** `loglikelihood_sellke_path` = 0.0 / `-Inf`.
- **Fix:** use inclusive survival when the censoring age is within tolerance of an atom.

**R18-L2. `BivariateTraitLaplace` still loses precision at extreme values** (older, silent)
- **Where:** generic methods at `src/laplace.jl:660-663, 844-850`; power forms at `385, 468, 563, 584-585, 605-607`, plus `476` and `494`.
- **Triggers:**
  - `remaining_susceptibility_var(BivariateTraitLaplace([1.0], [1.0], [1.0]), 400.0)` is `NaN`; expected 0.0.
  - `effective_hazard(BivariateTraitLaplace([0.5, 0.5], [1.0, 2.0], [1.0, 1.0]), 800.0)` is 0.0; expected 1.0.
  - With `sus_shape = 1e12`, `survival_laplace(m, 1.0)` has a relative error of about 9e-5.
- **Fix:** use max-shifted log weights, as at lines 821-832, and `exp(-k*log1p(H/k))`.

**R18-L3. `beta_interval` no longer inverts `final_size` under `:labelled`** (Round 17 regression, silent)
- **Where:** `src/solvers/final_size.jl:956, 1055`, against the new permutation at `492-520`.
- **Trigger:** `iv = beta_interval(classify(sir, p_unit; equivalence = :labelled), u0, 10, noise)`, then `final_size` at a β inside `iv` with the same noise and contract.
- **Expected / actual:** `total_infected == 10` / generally different, because the k-th infection uses entity `perm[k]` in one function and `k` in the other.
- **Fix:** apply the same `label_perms` in `beta_interval`.

**R18-L4. A transient recovered cycle is given infinite severity** (Round 17 fix incomplete, silent)
- **Where:** `src/solvers/final_size.jl:347-371`, used at 177-182.
- **Trace:** The helper treats any species that can reach itself as a closed cycle and never checks for a way out.
- **Trigger:** `I --> R1`, `R1 <--> R2`, `R1 --> R3`, `R3 <--> R4`, then read `final_size(prob).severity[:R1]`.
- **Expected / actual:** finite for `R1` and `R2` / `Inf`.
- **Fix:** accept the set only if every member can reach the starting species.

**R18-L5. `convertible_types` advertises conversions that Round 17 made throw** (Round 17 regression, loud on use)
- **Where:** the ODE and SDE blocks at `src/convert.jl:887-962` have no blocker for `~ Dist(t)`. The advice at 776, 821 and 862 cannot work, because 1014-1016 rejects it.
- **Trigger:** `convertible_types(p_td)[ODEProblem].status` for the fixture at `test_review_v17_regressions.jl:411-417`.
- **Expected / actual:** `:unsupported` / `:approximate`, with a suggested option that throws.
- **Fix:** add a `tr.has_time_dep_auto` blocker to all five targets.

## Documentation / Vignettes

**R18-D1. Error text names features that do not exist** (Round 17 regression)
- **Where:** `src/observations.jl:340` suggests an `@counter` species or `reaction = :...`.
- **Actual API:** counters are declared with `[sellke_species = :counter]` or `counter_species`, and no observation function takes `reaction`.
- **Fix:** suggest `species = (:S => :I)` with `save_events = true`.

I did not review the vignettes.

## Performance Inefficiencies (Non-Bugs)

- `src/solvers/discrete.jl:2614-2758, 3684-3786`: the new drain closures capture and reassign `n_events`, `retcode` and `ev_seq`. Julia boxes such variables, which makes the per-step loops type-unstable.
- `src/lowrank_epn.jl:203-215`: `_recompute_V!` boxes `n_I` in the same way.
- `src/solvers/rtc.jl:199`: allocates `Float64.(u)` on every event.
- `src/distributions.jl:526, 647`: allocate a vector per mixture survival call, including inside bisection.
- `src/diagnostics.jl:962-963, 1109-1110, 1202-1203`: build `Any[]` vectors on every mixture evaluation.
- `src/solvers/final_size.jl:881`: `beta_interval` computes `closed_noninf_scc` and never uses it.

## Summary

| Severity | Count |
|---|---|
| Critical | 0 |
| High | 3 |
| Medium | 10 |
| Low | 5 |
| Documentation | 1 |
| Performance (non-bugs) | 6 |

**My slice has not converged.** Of the 18 bugs:
- **Seven are Round 17 regressions:** H1, H2, H3, M1, M2, L3, L5.
- **Eight are Round 17 fixes that missed sibling code or cases:** M3, M4, M5, M6, M8, M9, M10, L4.
- **Three are older:** M7, L1, L2.

**Why the tests missed them:** several new tests stop short of the code they were added for. H1's fixture is never solved, H2's counter is never declared, and M3's dual type does not compare the way ForwardDiff does. I would fix H1 to H3 first, then re-run the suite with real ForwardDiff and a solve for each new branch.

**No bugs found in:** the rare-event estimators, the CTMC oracles, ASIS, the Sobol estimators apart from prior sampling (M6), `sellke_residuals`, `retrospective_counterfactual` and `experimental.jl`.

**Limits of this review:**
- **Nothing was executed.** Julia was blocked in this session, so every finding comes from reading the source, including the installed dependency versions. Numeric values were worked out by hand.
- `src/utils.jl` is in my assigned slice but does not exist at `HEAD`.
- **Overlap:** a repo-wide search showed that the Gemini v18 report also lists H2. I had already flagged it, and I did not open either of the other v18 reports.
- No files were edited.
