# Sellke.jl Round 12 audit (HEAD `894ca72`)

I found no Critical or High bugs. There are 4 Medium bugs and 1 Low bug, and three of the five are in code Round 11 touched. I checked the docs and vignettes I read and found no factual errors.

This audit is static only. Running Julia was denied in this session, so every reproduction below is worked out by hand and none was executed. I modified no files and spawned no subagents. The empty `lab/reviews/code-review-v12-*.md` placeholders were left alone; the report is here in chat only.

---

## Critical Bugs

None found.

## High Bugs

None found.

## Medium Bugs

### M1. `retrospective_counterfactual` computes the alternative's parameters from two different baselines (regression from the R11-H6 fix)
**Where:** `src/sensitivity.jl:683-719`

**What goes wrong:**
- When `alt_interventions isa InterventionProgram` and the base problem changed parameters before `t_int`, the alternative is compiled against `p_sym_int`. That is the original parameters overwritten with the base's pre-`t_int` values (lines 689-693).
- That compiled vector is only used when `inherited` is non-empty (lines 713-718).
- Otherwise line 711 returns the raw program. `remake` then compiles it against the original `prob.report.param_values`.
- `compile_interventions` re-emits every touched parameter at every epoch start (`interventions.jl:556-560`). So `scale_param` values, and the values restored at the end of an alternative's time span, depend on whether the base happened to change some *unrelated* parameter before `t_int`.

**Example** (β = 1.0, γ = 0.5, `t_int = 20`; alternative is `InterventionProgram([scale_param(:β, 0.8; during = (5.0, Inf))])`):

| Base program | `pre_param_updates` | `inherited` | Path taken | β in alternative |
|---|---|---|---|---|
| `scale_param(:β, 0.5; during = (10.0, Inf))` | {β⇒0.5} | empty | raw program | 0.8 × 1.0 = **0.8** |
| same, plus `scale_param(:γ, 2.0; during = (12.0, Inf))` | {β⇒0.5, γ⇒1.0} | [γ⇒1.0] | `alt_compiled` | 0.8 × 0.5 = **0.4** |

**Fix:** delete the overwrite at lines 690-692 and compile against unmodified `prob.report.param_values`. `alt_compiled` then matches what `remake` produces on the other two paths (line 681 and line 711), and the `inherited` logic is unchanged.

### M2. `loglikelihood_jump_path` adds together the rates of distinct non-infection driven reactions under the default `:role` grouping
**Where:** `src/diagnostics.jl:336-349`, used at `364-368`

**What goes wrong:**
- In `:role` mode, each non-infection driven reaction gets its own exit group and its own threshold (`src/solvers/individual.jl:229-231`).
- The solvers record that reaction's own id (`individual.jl:1324`, `order_stat.jl:281`, `hybrid.jl:2730`).
- The loop at 338-346, meant to pull in zero-pruned reactions, adds *every* other reaction with the same source, same net change and same infection/non-infection kind. For two separate singleton groups this means each group absorbs the other.
- So with `ν1, S --> V` and `ν2, S --> V`, a recorded ν1 event is scored `log((ν1+ν2)·S)` instead of `log(ν1·S)`.
- `score_function_gradient` (`gradients.jl:364-374`, whose comment says it "mirrors loglikelihood_jump_path") and `loglikelihood_sellke_path` (its `(src, :other, r)` key at `diagnostics.jl:1247`) do not merge these reactions. So the three functions disagree, and the docstring claim at `diagnostics.jl:1166-1169` (the difference between the two likelihoods is parameter-independent) fails.

**Derivation:** with n1 and n2 events of each kind,
- correct: ∂ℓ/∂ν1 = n1/ν1 − ∫S dt
- returned: ∂ℓ/∂ν1 = (n1+n2)/(ν1+ν2) − ∫S dt

ν1 and ν2 therefore can't be told apart even though the events are labelled.

**Fix:** at 342-343, use
`sol.prob.exit_grouping === :combined || (grp.is_infection_group && _is_driven_rx_infection(sc, adapted, r_all))`.
This matches how the solver actually builds its groups.

### M3. `loglikelihood_sellke_path` is missing the R11-M5 infinite-horizon end-of-path check
**Where:** `src/diagnostics.jl:1326-1328`, `1396-1433`

**What goes wrong:**
- With `tspan[2] = Inf` and `Success`, the code sets `t_end = sol.t[end]`. No survival term follows the last event, and there is no end-state check.
- When a different `pmap` makes some hazard positive in the final state, the probability of "no further events, ever" is 0, so ℓ should be −Inf.
- That applies to a driven or entry hazard switched on by `pmap`, or to a positive exit rate for an occupant still in an autonomous compartment.
- R11-M5 added exactly this check to `loglikelihood_jump_path` (lines 384-389). Its sibling was missed.

**Example** (unexecuted):
```julia
rn = @reaction_network begin
    β/N, S + I --> 2I
    ε, S --> I
    γ, I --> R
end
prob = SellkeProblem(rn, [:S=>49, :I=>1, :R=>0], (0.0, Inf), [:β=>1.5, :ε=>0.0, :γ=>1.0, :N=>50.0])
sol = solve(prob, SellkeIndividual(); save_events = true)   # stops when I == 0, typically with S > 0 left
loglikelihood_jump_path(sol, [:ε => 0.01])    # -Inf (correct)
loglikelihood_sellke_path(sol, [:ε => 0.01])  # finite (should be -Inf)
```
This also affects the finite-difference use at `gradients.jl:431-432`.

**Fix:** copy the R11-M5 check. When `Success && isinf(tspan[2])`, return `T(-Inf)` if any non-autonomous rate at `u_cur` is positive, or if any censored occupant's exit has a positive rate (zero chance of never leaving). Watch the `0 * Inf = NaN` case for zero rates.

### M4. `ctmc_absorption` only guards the initial state against the boundary case (R11-M9 fix is incomplete)
**Where:** `src/oracles.jl:476-504`

**What goes wrong:**
- The new `DomainError` fires only when the *initial* state is absorbing while ∂Q/∂θ has nonzero exits.
- Any other absorbing state that is reached with positive probability and has a nonzero `dQ` row has the same discontinuity.
- The function still returns a finite `dprobs`. That number is the derivative of where the chain first hits the fixed set A, not of the eventual absorption probabilities the docstring describes.

**Example** (worked by hand): `β/N, S+I-->2I`; `γ, I-->R`; `ε, S-->I` with β = γ = 1, N = 2, ε = 0, starting at (S, I, R) = (1, 1, 0).
- The absorbing set is A = [(1,0,1), (0,0,2)], with `probs = (2/3, 1/3)`.
- The returned `dprobs` are (−4/9, +4/9).
- But for every ε > 0, (1,0,1) is no longer absorbing, so the true probabilities are (0, 1): a jump, with no derivative at ε = 0.

**Fix:** after line 496, throw `DomainError` if `probs[ai] > 0 && any(!iszero, @view dQ[A[ai], :])` for any `ai`. The existing initial-state guard is the special case of this.

## Low Bugs & Doc/Vignette Errors

### L1. Deterministic noise: agent 1 is left out of the R11 single-population shift convention
**Where:** `src/noise.jl:677`, `687`, `697`; related `772-774`

**What goes wrong:**
- The single-population simulators call with `(entity = j, step = 1)` and an empty `class_n_sus` (e.g. `waning.jl:284, 294, 310, 499, 538`).
- The `lo > 1` condition sends agent j = 1 down the non-legacy branch. Its sequence index is still 1, but its shift is keyed on `u_eid = 1` instead of `cls = 0`.
- So agent 1 gets frac(α + sh(1,…)) instead of frac(α + sh(0,…)). One point is misplaced and frac(α + sh(0,…)) is missing, which can add up to 1/N to the discrepancy.
- This always happens on `LANE_REENTRY` and `LANE_HET_SUS` (waning reinfection thresholds and waning speeds). It happens on `LANE_Q_IND` when `n_sus` is unset or smaller than S0.
- The same ambiguity also affects per-agent pools that receive a `DeterministicSellkeNoise` with an empty `class_n_sus`. In class c ≥ 2, agent 1 uses (sequence c, shift tag 0), and `draw_exp` returns the closed-form rank-c threshold (772-774). Agents ≥ 2 in that class use (sequence k, shift tag c).

**Impact:** only the quality of the deterministic approximation, not stochastic correctness.

**Fix:** use `lo >= 1` in all three `is_legacy_lo` conditions. Then require a non-empty `class_n_sus` for multi-class per-agent pools; `DeterministicSellke` already always supplies it via `_infer_class_susceptibles`.

### Docs and vignettes
No factual errors found. I checked the R11 edits (`docs/src/index.md`, `vignette_nonmarkovian.md`, vignette 16) and claims in vignettes 07, 09, 17 and 23, including:
- herd-immunity threshold 1 − 3^(−1/3) = 30.7% for gamma frailty with k = 0.5
- G1 = G0² < G0 for NegativeBinomial(1, 0.2)
- E[AB] = μ_B(1 + ρ/k), and the Pearson correlation formula
- the endemic λ* fixed point with S_eff* = 1/R0
- the Rényi midpoint/harmonic identities
- the Ball triangular final-size system

## Performance & Inefficiencies
These are not bugs.

- **`src/noise.jl:541-547`:** `_harmonic_threshold` still costs O(k) per call, so per-agent pools are O(S0²) (prior P1). Cache per-class prefix sums.
- **`src/solvers/hybrid.jl:2522`:** the `bps` list is reallocated every step. At **2541-2555** a closure and a `_QuadGroupIntegrand` are built on every `quad_seg` call (prior P6).
- **`src/gradients.jl:587-588`:** `remake(prob; p = …)` runs inside the replicate loop, re-classifying the model each time (prior P4). Hoist `prob_hi`/`prob_lo` and only swap the noise. Lines 380 and 428 also `remake` just to change the noise.
- **`src/gradients.jl:670`:** `da` is allocated on every simulation step even when the segment is thrown away; `copy(u)` at 693.
- **`src/oracles.jl:448` and `src/discrete_methods.jl:153-155`:** `vec(v' * P)` allocates each iteration (prior P3). Use `mul!` with two buffers.
- **`src/sensitivity.jl:971-972, 981-982, 990-991`:** `remake` per replicate in `compare_couplings` (prior P6).
- **`src/waning.jl`** (prior P5):
  - O(N) scans every step at 431-461 and 514-517
  - `total_s_eff` is O(N) for every saved point (342-350)
  - `findfirst(==(j), active_inf)` is O(I) per recovery (494, 532)
- **`src/volterra_limits.jl`:** in the FLLN loop, a `copy`, `zeros` and `Dict` are allocated every step (508-510, 524). In the FCLT loop, allocations occur per path per step at 868, 884, 911 and 964.
- **`src/diagnostics.jl`:** building `grouped_map` costs O(groups × reactions) per call (338-346), and the `net_jump` mode allocates a `du` vector on every jump (406).

## What I checked and found clean
- **Round 11 changes:**
  - `hybrid.jl` CHV/Quadrature root tolerances
  - `individual.jl:444`
  - `volterra_limits.jl` competing interval weights and FCLT noise
  - all of `laplace.jl`
  - `deterministic.jl`
  - `observations.jl` and `problem.jl`
  - `gradients.jl`
  - `rare_events.jl` probes and estimators
  - waning and low-rank tie handling
  - the inference save_events guard and bijection change
  - discrete time tolerance
  - the stratify and RTC guards
- **Other files:**
  - `interventions.jl`
  - `tree.jl`
  - `contact.jl`
  - the final-size code and beta-interval logic
  - the AD gamma/lognormal tail functions
  - split coupling and Sobol estimators
  - the ReproductiveNumbers, PDMP, JumpProcesses, OrdinaryDiffEq, Graphs and Phylodynamics extensions
