# ADR-015: Sellke Structural Causal Models — Rung-3 Counterfactuals, Guided Truncated-Sellke Bridge, Mechanistic Interference Decomposition & Causal Attribution

- **Status:** Accepted
- **Date:** 2026-12-31
- **Scope:** Top-level `Sellke` module (`src/causal_scm.jl`), exported alongside `sensitivity.jl`, `inference_ncp.jl`, and `rare_events.jl`.

## Context & Methodological Jump

Standard Markov / Gillespie epidemic simulators entangle exogenous randomness with state-dependent event rates and ordering, making Pearl's Rung-3 counterfactuals (*Abduction–Action–Prediction*: conditioning latent noise on an observed outbreak and replaying an alternative intervention on those exact latent worlds) ill-defined or computationally intractable. Existing `retrospective_counterfactual` in `src/sensitivity.jl` explicitly performs only history-conditioned prospective contrasts (fresh post-$t_{\text{int}}$ draws given `InitialHistory`), rather than full Rung-3 abduction of latent thresholds and infectious periods.

By contrast, the Sellke construction *is* a canonical **Structural Causal Model (SCM)** $(U, V, F, P(U))$:
- Exogenous background noise $U = (Q, D, B, U_{\text{obs}})$ consists of individual resistance thresholds $Q_i \sim \mathrm{Exp}(1)$, intrinsic sojourn/duration quantiles $D_j$, clinical routing quantiles $B_j$, and surveillance noise $U_{\text{obs}}$—invariant to interventions `do(a)`.
- Structural equations $F$ are the deterministic Sellke solvers mapping $(U, \theta, \text{do}(a)) \mapsto (X(t), Y(t))$.

This ADR establishes four unified capabilities in `src/causal_scm.jl`:

## 1. Exact Zero-Rejection Sellke Threshold Bridge (Log-Space Binomial FFBS)

For any closed homogeneous single-driven-class epidemic with $S_0$ susceptibles, $I_0$ founders, and arbitrary non-exponential infectious periods $D_1, \dots, D_{I_0+z}$ generating non-decreasing cumulative pressure levels
$$0 \le H_1 \le H_2 \le \dots \le H_z \le H_{\text{stop}}$$
(where $H_k = L_{k-1} = \frac{\beta}{N}\sum_{j=1}^{I_0+k-1} D_j$ and $H_{\text{stop}} = L_z = \frac{\beta}{N}\sum_{j=1}^{I_0+z} D_j$), the exact final-size event
$$\mathcal{E}_z = \{Q_{(1)} \le H_1, \dots, Q_{(z)} \le H_z,\; Q_{(z+1)} > H_{\text{stop}}\}$$
is evaluated and sampled **with zero rejection** in $O(z^3)$ time:

- **Forward DP (`sellke_bridge_logprob`):** Strictly non-negative log-space Binomial interval DP over $N(H_j) \in \{j, \dots, z\}$ with transition probabilities $\mathrm{Binom}(S_0 - r_{\text{prev}}, r - r_{\text{prev}}; 1 - e^{-\Delta H_j})$, multiplied at termination by the survivor factor $e^{-(S_0 - z)(H_{\text{stop}} - H_z)}$. For $z = 0$, $\log P(\mathcal{E}_0) = -S_0 H_{\text{stop}}$.
- **Backward Sampling (`sample_sellke_bridge_thresholds`):** Samples interval counts $(d_1, \dots, d_z)$ exactly from the forward table, then draws $d_j$ i.i.d. $\mathrm{TruncatedExp}(1)$ values on $(H_{j-1}, H_j]$ (sorted) and $S_0 - z$ i.i.d. shifted $\mathrm{Exp}(1)$ values on $(H_{\text{stop}}, \infty)$ (sorted).
- **Exact Replay (`AbductedSellkeNoise <: AbstractSellkeNoise`):**
  - Stores exact Rényi order-statistic spacings $E_k = (S_0 - k + 1)(Q_{(k)} - Q_{(k-1)})$ for `LANE_Q_ORD`, sorted thresholds $Q_{(1:S_0)}$ for `LANE_Q_IND` in exchangeable homogeneous `abduct_final_size` (preserving exact entity-ID alignment across all solvers) and node-indexed $Q_1, \dots, Q_N$ in `abduct_network_trajectory`, plus tail-safe negative log-survival quantiles $E_{\text{dwell}} = -\log \bar{F}_{D_{\text{fact}}}(d)$ for `LANE_DWELL` (enabling exact identity replay on $D_{\text{fact}}$ AND exact comonotonic quantile-coupled counterfactual replay when an intervention alters dwell distributions!).
  - Delegates `philox_word` to `fallback` so labelled permutation draws (`LANE_PERM`) work cleanly.
  - Respects multi-stage autonomous hop counts (e.g. `hop_step = 2` for secondary `E --> I` entries in SEIR while drawing latent `E` dwells independently from their prior).

## 2. Rung-3 Abduction–Action–Prediction

- `abduct_final_size(prob, z_obs; param_priors, obs_model, n_particles, esscher_tilt, seed)`: Exact FFBS Sellke bridge abduction for exact final size $Z = z_{\text{obs}}$ or noisy final-size reporting (e.g., `BinomialReporting`, `PoissonReporting`, `NegativeBinomialReporting`), with fixed or prior-distributed parameters $\theta$ and optional automatic Esscher dwell tilting for rare outbreaks.
- `abduct_timeseries(prob, obs_model, obs_times, y_obs; param_priors, alg, n_particles, ess_target, n_rejuv, seed)`: Adaptively tempered non-centered SMC over $(\theta, z)$ returning weighted `AbductedWorld`s backed by `GaussianSellkeNoise` for posterior counterfactual trajectory replay (enforcing `LANE_Q_IND` compatibility when replaying `StatePulse` interventions).
- `abduct_network_trajectory(prob_net, contact, infection_times, recovery_times; T_end, dt, n_draws, seed)`: Exact per-node Sellke threshold abduction on time-homogeneous `NetworkContact` and `Households` (point-mass $Q_i = \Lambda_i(t_i)$ in continuous time, exact truncated exponential on $[\Lambda_i(t_i - \Delta), \Lambda_i(t_i)]$ in discrete time, and shifted $\Lambda_i(T) + \mathrm{Exp}(1)$ for survivors; sets `log_evidence = NaN` since continuous-time exact event paths have zero Lebesgue probability).
- `counterfactual_replay(abduction, prob_cf, summary_fn; alg, event_fn, kwargs...)`: Replays every weighted abducted world under `prob_cf` (any alternative parameters or `@interventions`), returning posterior factual/counterfactual expectations, causal effect credible intervals, probability of improvement, and posterior Probability of Necessity / prevention.

**Exact Verification Invariant (Abduction Consistency / Law of Total Counterfactual Expectation):**
$$\sum_{z=0}^{S_0} P_{a_0}(Z = z)\,\mathbb{E}\bigl[f(X(a_1; U)) \mid Z(a_0) = z\bigr] = \mathbb{E}\bigl[f(X(a_1; U))\bigr].$$

## 3. Exact Mechanistic Direct vs. Indirect (Herd-Immunity) Interference Decomposition

`decompose_direct_indirect` solves the classic Halloran–Struchiner / Hudgens–Halloran causal interference decomposition mechanistically in finite well-mixed (Markovian & non-exponential) and structured (`NetworkContact`, `Households`) populations:

For susceptibility multipliers $s_i^{(0)}, s_i^{(1)}$ (e.g. leaky $\text{VE}_S$ and/or all-or-nothing $\text{VE}_{\text{AoN}}$) and infectivity multipliers $\iota_i^{(0)}, \iota_i^{(1)}$ (e.g. $\text{VE}_I$) applied to any subset $V$ of individuals:
- Compute exact realized **external** cumulative hazards $\Lambda_{-i}^{(0)}$ and $\Lambda_{-i}^{(1)}$ on shared exogenous $(Q, D)$ (excluding individual $i$'s own infectious contribution so an individual never infects itself in finite populations).
- Evaluate $Y_i^{(0,0)} = \mathbf{1}\{s_i^{(0)}\Lambda_i^{(0)} \ge Q_i\}$, $Y_i^{(1,0)} = \mathbf{1}\{s_i^{(1)}\Lambda_i^{(0)} \ge Q_i\}$, $Y_i^{(0,1)} = \mathbf{1}\{s_i^{(0)}\Lambda_i^{(1)} \ge Q_i\}$, and $Y_i^{(1,1)} = \mathbf{1}\{s_i^{(1)}\Lambda_i^{(1)} \ge Q_i\}$.
- Exact pathwise identities:
  $$\text{TE}_i = \text{NDE}_i + \text{NIE}_i = \text{PIE}_i + \text{TDE}_i,$$
  with $\text{NDE}_i \equiv 0$ identically for untreated individuals $i \notin V$ (100% pure herd spillover), and exact partition into four causal principal strata (`always_escaper`, `directly_protected`, `indirectly_protected`, `always_infected`) with zero defiers under monotone protection.

## 4. Probabilities of Causation (PN, PS, PNS) & SCM Coupling-Sensitivity Audit

- `probabilities_of_causation(e0, e1; weights)`: Computes $(p_0, p_1, \text{ATE}, \text{PNS}, \text{PN}, \text{PS}, P(\text{defier}))$ together with exact Tian–Pearl / Fréchet–Hoeffding partial-identification intervals from $(p_0, p_1)$ alone, certifying whether monotonicity collapses PNS/PN/PS to their exact lower bounds.
- `causal_coupling_audit(prob_base, prob_alt, event_fn; couplings, n_replicates, seed)`: Runs paired counterfactuals across `:order_stat`, `:individual`, `:split`, and `:independent` couplings, verifying Rung-2 invariance ($p_0, p_1, \text{ATE}$) while transparently exposing Rung-3 sensitivity relative to Tian–Pearl bounds.

## Scope & Honest Guardrails

- `abduct_final_size` targets Level-1 homogeneous single-driven-class models (SIR, SEIR, multi-stage acyclic chains with arbitrary non-exponential dwells) where final size is determined by a single cumulative hazard functional; models with heterogeneous susceptibility, multiple driven classes, or time-dependent `@interventions` during the factual period are explicitly rejected with actionable error messages (directing users to `abduct_timeseries`).
- `abduct_timeseries` inherits `ncp_smc`'s strict `GaussianSellkeNoise` lane census (closed homogeneous models mapped onto threshold, dwell, and branch lanes).
- `decompose_direct_indirect` enforces monotone-check reporting (`defier` fraction) rather than silently assuming monotonicity when a user passes non-monotone multipliers or competing hazards.
