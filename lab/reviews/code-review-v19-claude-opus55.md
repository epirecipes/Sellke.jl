# Round 19 adversarial audit of `Sellke.jl` at `224b001`: Slice B and shared diff

**Not converged: 0 Critical, 1 High, 2 Medium, 5 Low, 1 Doc.** Every finding traces at least partly to a Round 18 change, either as a regression or as an incomplete fix.

**Nothing was executed.** Running Julia was denied in this session, so every failing input and number below is derived by hand from the source. Run each reproduction before fixing it. I edited no files and did not read the other Round 19 reports in `lab/reviews`.

## Shared Diff Audit (HEAD 224b001)

| Round 18 change | Problem | Finding |
|---|---|---|
| R18-M10 | The new multiplier check also fires at ODE trial stages | R19-H1 |
| R18-L2 | Inclusive survival is applied to every integer dwell law | R19-M1 |
| R18-H3(b) | The new reaction-label draw cannot take infinite weights | R19-M2 |
| R18-H12 | The recompute helper double-subtracts, skips zero residues, and misses five sites | R19-L1 |
| `dwell_laplace` lattice sum | It stops at 100,000 terms without a convergence check | R19-L2 |
| R18-M5 | `LocationScale` atoms ignore the caller's tolerance | R19-L3 |
| R18-H3(c) | The label coordinate can exceed the reserved range | R19-L4 |
| R18-H2 | `isempty` is called on types that do not support it | R19-L5 |
| New helper functions | Two were inserted between a docstring and its function | R19-D1 |

I read every other Round 18 change in `src` and `ext` and found no defect, including no new `Dual`-comparison breakage. The changes in `volterra_limits.jl`, `lowrank_epn.jl` and `observations.jl` got one read and no second pass.

## Critical

None.

## High

### R19-H1: Decaying `@flow` models crash in the ODE, Jump and PDMP converters (R18-M10 regression)

**Sites:** `src/convert.jl:1866-1869`, `ext/SellkeJumpProcessesExt.jl:136-137`, `ext/SellkePDMPExt.jl:134-135`

**Mechanism:**
- All three now throw `DomainError` when the flow multiplier is below `-1e-12`. The check sits inside the rate function, which the ODE solver also calls at Runge–Kutta trial stages.
- A decaying flow variable routinely goes slightly negative at a trial stage even when the accepted solution stays positive.
- Round 18 removed the `_FlowHazardMult` exemption from both extensions and added a new throw to the ODE path.
- `SellkeHybrid` handles this correctly: it rejects the trial step and throws only at accepted states (`src/solvers/hybrid.jl:1389-1396`).

**Failing input:** this is the model from the existing R15-H13 test (`test/test_review_v15_regressions.jl:370-378`), which protects only `SellkeHybrid`.

```julia
rn = @sellke_network begin
    @flow V(t) = 1.0 => -20.0 * V
    β * V, S --> I
    γ, I --> R
end
prob = SellkeProblem(rn, [:S => 10, :I => 0, :R => 0], (0.0, 5.0), [:β => 0.5, :γ => 0.2])
solve(ODEProblem(prob), Tsit5())   # DomainError near t ≈ 0.6
```

**Derivation:**
- With z = λh, Tsit5 stage 4 scales V by `1 + 0.9z + 0.4026z² + 0.2356z³`, which is negative for z below about −1.29.
- I stepped the default step-size controller by hand. The step grows once V falls below about 1e-3, reaching z ≈ −1.49 at V ≈ 6.4e-6.
- Stage 4 then gives V ≈ −1.4e-6 and a multiplier of about −7e-7, far beyond the tolerance.

**Test gap:** the R18-M10 test evaluates the rate functions once, at a constant `W = -1.0`, and never integrates.

**Why High:** it is a deterministic crash on ordinary valid models. R18-M10's own fix text also asked for tiny trial-stage undershoots to be tolerated.

**Fix:** clamp negative multipliers inside the rate functions and validate accepted states only.

## Medium

### R19-M1: Censored integer-valued dwells are scored with the wrong survival probability (R18-L2 regression, silent)

**Sites:** `src/diagnostics.jl:1742`, `:1753`, `:1774`, `:1776`, through `_is_atom_at_ad` (`:753-756`) and `_logsurv_ge_ad` (`:1213`)

**Mechanism:**
- An event scheduled exactly at `t_end` fires, so a censored occupant must have D > τ_c strictly.
- `_is_atom_at_ad` returns `true` for every discrete distribution. At an integer τ_c the code therefore scores P(D ≥ τ_c), which adds the mass at τ_c.

**Failing input:** `~ Poisson(3.0), I --> R`, one fresh founder, tspan `(0.0, 5.0)`, still infectious at the end.
- Correct: log P(D > 5) = −2.478.
- Code: log P(D ≥ 5) = −1.689.
- Outcome probabilities then sum to about 1.10.

A path simulated with `Dirac(6.0)` and scored under `Dirac(5.0)` likewise gives 0.0 instead of `-Inf`.

**Reach:** `loglikelihood_sellke_path`, and through it `src/gradients.jl:541-542` and `src/inference_ncp.jl:1538`. The existing Poisson test uses tspan `(0, 0.5)`, so it misses this.

**Fix:** use inclusive survival only when `t_ent + atom > t_end` in floating point, which is the rounding case R18-L2 was meant to cover.

### R19-M2: `SellkeDiscrete` probability mode crashes when a step probability is 1 and reactions share an outcome (R18-H3(b) regression)

**Sites:** `_pick_fired_rx` (`src/solvers/individual.jl:84-95`), called from `src/solvers/discrete.jl:1357` and `:1503`

**Mechanism:**
- In `hazard_mode = :probability`, a probability of 1 is stored as an infinite hazard (`discrete.jl:510`, `:522`, `:532`).
- `_pick_fired_rx` passes it to `draw_categorical`, where `Inf/Inf` gives `NaN`. That throws "draw_categorical requires strictly positive weight sum."
- Before Round 18 this code returned the first reaction. The neighbouring helpers `_select_outcome_weights!` and `_pick_donor_rx_from_cands` handle `Inf` explicitly.

**Failing input:**

```julia
rn = @reaction_network begin
    p1, S + I --> 2I
    p2, S + A --> I + A
    g1, I --> R
    g2, A --> R
end
prob = SellkeProblem(rn, [:S => 10, :I => 1, :A => 1, :R => 0], (0.0, 5.0),
                     [:p1 => 1.0, :p2 => 0.3, :g1 => 0.5, :g2 => 0.5])
solve(prob, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability); save_events = true)
```

It does not need p = 1 exactly. A step probability written as `1 - (1 - p)^I` rounds to 1.0 at p = 0.1 once I ≥ 356.

**Scope:** the callers at `individual.jl:1660` and `order_stat.jl:290` are safe, because those solvers reject non-finite hazards first (`individual.jl:1406`, `order_stat.jl:123`).

**Fix:** if any weight is infinite, draw among the infinite ones only.

## Low

### R19-L1: Infectivity totals are wrong after removing a dominant weight (R18-H12, silent)

This needs infectivity weights spanning about 12 orders of magnitude. It mostly shows in models that regain susceptibles, because a weight that large infects everyone present at once.

1. **Bulk pulse removal double-subtracts (regression).** Sites: `hybrid.jl:862-865`, `discrete.jl:694-697`.
   - All removed occupants have already left the heap, so one recompute gives the final sum. Later iterations then subtract again.
   - Example: remove weights 1e13 and 1 while 0.5 remains. The total becomes 0 instead of 0.5; the old code gave 0.5.
2. **The `> 0.0 &&` guard skips an exactly-zero residue (incomplete fix).** Example: weights 1e17 and 1 sum to 1e17, so removing 1e17 leaves 0 with a live infective. `network.jl:525` handles this correctly. Sites:
   - `individual.jl:105`, and so all its callers: `individual.jl:1571, 1734`; `order_stat.jl:336`; `hybrid.jl:864, 883, 2959, 3154`; `discrete.jl:696, 730, 939, 1311, 1457, 1586`
   - `network.jl:1262, 1270, 1274, 1284`
   - `discrete.jl:3716, 3724, 3728, 3738, 3991, 3999, 4003, 4013, 4164, 4172, 4176, 4186`
3. **Positive rounding residue is kept (missed sibling of `network.jl:525`).** Sites: `discrete.jl:2693-2695`, `:3133-3135`, `:3319-3321`. Example: incoming hazards 5e15 and 1.3 leave 1.0 instead of 1.3.
4. **There is no recompute at all (missed sibling).** Sites: `network.jl:387`, `discrete.jl:2426`, for `MultiLayer` with `β_global > 0` and `[infectivity = ...]`. Weights 1e17 and 1 leave 0.

**Fix:** recompute once after a bulk removal, drop the `> 0.0` guard, and apply the `network.jl:525` rule at the sites in items 3 and 4.

### R19-L2: `dwell_laplace` returns an unconverged sum for long-tailed integer laws (regression, silent)

**Site:** `_dwell_laplace_generic`, `src/laplace.jl:1979-2013`

**Mechanism:** infinite-support lattice laws are now summed directly, but the loop stops at 100,000 steps and returns whatever has accumulated. Before Round 18 these laws went to quadrature.

**Failing input:** `dwell_laplace(truncated(Geometric(1e-5); lower = 1), 1e-6)` should be about 0.909; the code gives about 0.606. `truncated(Poisson(2e5); lower = 1)` gives about 0.

**Scope:** plain `Geometric` and `Poisson` use closed forms. Geometric-type tails converge fully only for means below about 2,400.

**Fix:** fall back to quadrature if the tail has not converged at the cap.

### R19-L3: Atoms inside `LocationScale` mixture components are not snapped (incomplete R18-M5 fix, silent)

**Sites:** `_snap_atom_t` (`src/distributions.jl:623-630`) and `_affine_inv_snap` (`:543-597`)

**Mechanism:** the caller passes a tolerance of about 1e-11 to match its root-finding accuracy. The `LocationScale` branch ignores it and uses a fixed 16-eps tolerance.

**Failing input:**

```julia
MixtureModel([LocationScale(0.0, 2.0, censored(Exponential(1.0); upper = 3.0)),
              Gamma(2.0, 1.0)], [0.5, 0.5])
```

- The atom at 6.0 has mass 0.0249, but draws there land slightly off 6.0.
- `loglikelihood_sellke_path` (8-eps tolerance, `diagnostics.jl:2032`) then scores a density: about −4.90 just above 6.0, or −3.92 just below. The correct log mass is −3.69.

**Fix:** pass `tol` through to `_affine_inv_snap`.

### R19-L4: Gaussian-noise inference rejects valid models with grouped reactions (R18-H3(c), loud)

**Site:** `src/inference_ncp.jl:269`, with the range set at `:134` and `:151`

**Mechanism:** the label draw uses `step = out_idx`, but the coordinate map requires `step <= n_stages`, the number of active autonomous compartments.

**Failing input:** `β, S + I --> 2I`; `ν1, S --> V`; `ν2, S --> V`; `γ, I --> R`, with `exit_grouping = :combined` and `save_events = true`, passed to `ncp_elliptical_slice` or `ncp_smc`.
- Outcome V has index 2 while `n_stages` is 1.
- The dry-run check (`:429-437`) throws "unmapped/out-of-range noise lane(s) [:branch]". If the dry run misses it, strict mode throws mid-chain.

**Fix:** use a constant step for the label draw, or reserve slots by outcome count.

### R19-L5: `JumpProblem(...; interventions = program)` throws `MethodError` (R18-H2, loud but misleading)

**Site:** `ext/SellkeJumpProcessesExt.jl:224`

**Mechanism:** the check calls `isempty` on the keyword value. Neither `InterventionProgram` nor `ScheduledIntervention` defines `isempty` or `iterate`, so the intended `ArgumentError` never appears. Vectors work.

**Fix:** follow `_has_problem_interventions` (`src/problem.jl:604-615`). This is the only such site.

## Doc

### R19-D1: Four exported functions have their docstring on a different function

I compared the documented name with the definition below it for the docstrings in `src` that open with a signature line. These are the only mismatches.

| Documented name | Docstring now sits on | Real function | Origin |
|---|---|---|---|
| `surrogate_rates_branching` | `_normalize_weights_safe`, `distributions.jl:436` | `:457` | Round 18 |
| `remaining_susceptibility_var` | `effective_hazard(::BivariateTraitLaplace, ...)`, `laplace.jl:844` | `:869` | Round 18 |
| `sample_initial_autonomous_hop` | `_sample_initial_autonomous_hop_with_age`, `distributions.jl:2975` | `:3112` | Older |
| `deterministic_sellke` | `SciMLBase.solve(prob, ::DeterministicSellke)`, `deterministic.jl:119` | `:164` | Older |

The two Round 18 names are not referenced in `docs/src`, so a clean docs build does not catch them.

## Verified Clean Files / Subsystems

All 15 Slice B files were read in full.

**No findings (11):** `classify.jl`, `dsl.jl`, `interventions.jl`, `adapter.jl`, `stratify.jl`, `metadata.jl`, `problem.jl`, `contact.jl`, `solvers/final_size.jl`, `solvers/rtc.jl`, `solvers/order_stat.jl`. The last has no defect of its own but calls the shared helper in R19-L1.

**With findings (4):**
- `solvers/individual.jl`: shared helpers only (R19-M2, R19-L1)
- `solvers/discrete.jl`: R19-M2, R19-L1
- `solvers/hybrid.jl`: R19-L1
- `solvers/network.jl`: R19-L1

**Checked and dismissed:**
- `pending_auto_events` and `deferred_partial` are neither double-counted nor dropped in the `SellkeDiscrete` recompute.
- A time-dependent passage exit cannot first appear in a later intervention epoch, because such exits are compiled into every epoch.
- An explicit dwell on a compartment made driven by a time-dependent exit is rejected with an `ArgumentError`.
- The `MaxIters` exits in `waning.jl` stop the outer loop and save correctly.
- The non-infection role list is shared at every site.

## Performance Inefficiencies (Non-Bug)

- **`src/inference_ncp.jl:116`:** this tests `prob.exit_grouping === :by_role`, but the package only uses `:role` and `:combined`, so the branch never runs. Default problems reserve one threshold block per reaction instead of per exit group, which makes the latent vector larger than needed. Results are unaffected.
