---
type: decision
title: ADR-013 — Individual State-Probability Solvers, Cutset Rao–Blackwellized Message Passing & Exact RBPF in Sellke.Experimental
description: Prototype three complementary individual-level state-probability methods inside Sellke.Experimental — Sharkey (2008) node/pair ODEs and discrete dynamic message passing (with cycle-closure bias auditing), sparse ForwardSIR / CTForwardSIR and exact Ancestral-Cutset Rao–Blackwellized Message Passing, and an exact Rao–Blackwellized Particle Filter (RBPF) for individual diagnostic surveillance — validated against exact 3^N Markov/HMM oracles and audited by GPT-6.3 Astra.
tags:
  - decision
  - experimental
  - state-probabilities
  - sharkey
  - message-passing
  - rao-blackwell
  - cutset
  - particle-filter
  - rbpf
status: frozen
updated: 2026-12-29
---

# ADR-013: Individual State-Probability Solvers, Cutset Rao–Blackwellized Message Passing & Exact RBPF in `Sellke.Experimental`

## Context

Standard individual-based epidemic Monte Carlo (plain Gillespie, plain Sellke, or bootstrap particle filtering) tracks discrete binary indicators $X_i(t) \in \{S, I, R\}$ per individual. On contact networks and under individual-level surveillance testing, binary indicators incur high Monte Carlo variance and rapid particle weight degeneracy whenever many individuals are tested simultaneously.

Two complementary traditions address individual-level state probabilities $(S_i(t), I_i(t), R_i(t))$:

1. **Deterministic individual-level moment closures & message passing (Sharkey 2008; Karrer & Newman 2010; Wilkinson & Sharkey 2014; Lokhov et al. 2015):**
   - Sharkey (2008, *J. Math. Biol.* 57:311–331) derives $O(N + |E|)$ continuous-time individual-level pair-closure ODEs tracking $\langle S_i \rangle, \langle I_i \rangle, \langle R_i \rangle, \langle S_i S_j \rangle, \langle S_i I_j \rangle$ (exact on undirected trees/polytrees via the conditional-independence triple identity $\langle X_i S_j Z_k \rangle = \langle X_i S_j \rangle \langle S_j Z_k \rangle / \langle S_j \rangle$, and approximate with optional Kirkwood triangle closure on clustered graphs).
   - Discrete-time Dynamic Message Passing (DMP) provides the exact tree-level discrete analogue for synchronous SIR with arbitrary multi-step recovery $r_j \in [0, 1]$ and independent uncertain initial priors.
   - Both closures are deterministic (zero variance), fast ($O(N + |E|)$), and **exact on trees**, but incur unquantified **cycle-closure bias** on cyclic networks.
2. **Forward Rao–Blackwell probability-valued agents (`ForwardSIR` / `CTForwardSIR`):**
   - Conditioning on an auxiliary *potential-offer* filtration $\mathcal{F}_t$ maintains an **exact conditional product factorization** $\Pr(X(t) = x \mid \mathcal{F}_t) = \prod_{i=1}^N \pi_i(x_i)$ across all nodes, integrating certainly-infectious transmissions analytically, sampling potential offers only from uncertain sources (with exact Bayesian silence/hit updates), and yielding unbiased probability-valued estimators on arbitrary cyclic graphs.
   - However, on tree-like regions `ForwardSIR` still samples uncertain sources unnecessarily, whereas on individual surveillance data its conditional-product invariant unlocks exact $O(1)$ per-observation Bayesian filtering.

Because these three methods form a tightly coupled research prototype stack targeting finite-graph SIR (rather than the full Catalyst non-Markovian DSL), they belong inside **`Sellke.Experimental`** (preserving strict namespace isolation of core `Sellke`).

## Decision

Implement and export three integrated prototypes inside `Sellke.Experimental` (`src/state_probabilities.jl`, included from `src/experimental.jl`):

### 1. Sharkey (2008) Individual-Level Node & Pair Closures + Cycle-Closure Bias Audit

Export:
- `SharkeySolution` (including `valid_simplex::Bool` flagging probability-simplex violations)
- `sharkey_node_ode`, `sharkey_pair_ode` (`triangle_closure = false | true`)
- `sharkey_discrete_node`, `sharkey_discrete_dmp` (with validated `external_survival`)
- `sharkey_bias_audit`, `sharkey_ct_bias_audit`

**Contracts:**
- `sharkey_pair_ode` tracks exact singles and unordered-edge pairs $\langle S_u S_v \rangle, \langle S_u I_v \rangle, \langle S_v I_u \rangle$ (plus $\langle I_u I_v \rangle$ when `triangle_closure = true`). Tree triple denominators use exact zero guards (`p_b <= 0.0`) rather than an artificial `1e-15` cutoff, preserving tree exactness down to deep survival tails (`S_2(25) ≈ exp(-50)`).
- Because Kirkwood triangle closure (`triangle_closure = true`) is a moment approximation that does not guarantee global joint realizability (verified via a 4-node counterexample yielding $S_2(20) \approx -5.35 \times 10^{-4}$ independent of `dt`), `SharkeySolution.valid_simplex` explicitly reports whether all saved entries remain within the probability simplex.
- `sharkey_discrete_dmp` tracks cumulative message probabilities $q_{j \to i}(t) = 1 - \theta_{j \to i}(t)$ and cumulative log-survival hazards $H = -\log Q^{\text{ext}} - \sum \log(1 - q)$, eliminating rare-event subtractive cancellation (exact even at $p = 10^{-17}$). Optional `external_survival` accepts any `AbstractMatrix{<:Real}` (materialized to dense `Matrix{Float64}`) and enforces $Q_i^{\text{ext}}(0) = 1$ and non-increasing survival in time; exactness requires conditionally independent external first-offer processes across nodes.

### 2. Sparse `ForwardSIR` / `CTForwardSIR` & Exact Ancestral-Cutset Rao–Blackwellized Message Passing

Export:
- `ForwardSIR`, `CTForwardSIR`, `state_probabilities`, `advance_state!`, `advance_ct_to!`
- `forward_sir_estimate`, `ct_forward_sir_estimate`, `plain_discrete_sir_estimate`
- `find_ancestral_cutset`, `cutset_dmp_estimate`

**Contracts:**
- `ForwardSIR` uses sparse adjacency, zero-allocation per-step scratch buffers, log-survival accumulation (`log1p`/`expm1`) for rare-event precision, analytical integration of certainly-infectious sources, and rejection-free $O(d)$ sequential conditioning for non-empty potential-offer sets $A_j \ne \varnothing$.
- `CTForwardSIR` implements the exact Wonham/Zakai PDMP filter via lazy analytic silence evolution and a `BinaryMinHeap` next-offer queue (`O(\log N)` per jump, version-stamped lazy invalidation, exact degenerate-rate handling for $\gamma = 0$ or $\lambda = 0$).
- **Exact Ancestral-Cutset Theorem (`find_ancestral_cutset` + `cutset_dmp_estimate`):** partitions $V = C \sqcup F$ so that $G[F]$ has no undirected cycles (empty undirected 2-core) and no directed edge enters $C$ from $F$ ($P[C, F] = 0$).
  - When $C = \varnothing$ (any tree/polytree): runs `sharkey_discrete_dmp` once with exact zero variance (`replicates_used = 1`, `se = 0`).
  - When $C \ne \varnothing$ and $F \ne \varnothing$: supports `cutset_mode = :forward` (`ForwardSIR` on $C$ with combined $C \to (C \cup F)$ outgoing offers driving exact deterministic DMP on $F$) and `cutset_mode = :state` (exact discrete trajectory on $C$ keeping all $C \to F$ transmissions analytically Rao–Blackwellized inside `log_Q_ext`). Because the two filtrations are not universally nested, neither dominates every estimand globally (`:state` can lower variance on downstream forest sinks such as `diamond()`, while `:forward` keeps cutset marginals Rao–Blackwellized).
  - Stochastic estimators report `NaN` standard errors when `replicates == 1` (reserving exact `0.0` SE strictly for the deterministic empty-cutset path).

### 3. Exact Rao–Blackwellized Particle Filter (`rbpf_filter`) & Exact $3^N$ Oracles

Export:
- `IndividualTestObs`, `RBPFResult`
- `rbpf_filter`, `bootstrap_sir_filter`
- `exact_discrete_sir_states`, `exact_discrete_hmm_filter`

**Contracts:**
- `IndividualTestObs` supports general per-node state likelihoods `(L_S, L_I, L_R)` as well as binary diagnostic tests (`target = :I` PCR/antigen, `:R` serology, `:IR` ever-infected) parameterized by `(sensitivity, specificity)`.
- Exploiting `ForwardSIR`'s conditional-product law $\prod_i \pi_i^{(m)}(t)$, each observation updates node `i` in $O(1)$ via exact Bayes' rule and increments particle log-weight by $\log Z_i^{(m)}$, preserving exact product invariance across arbitrary repeated same-node tests and yielding an unbiased marginal likelihood estimator $\mathbb{E}[\exp(\texttt{log\_evidence})] = p(y_{0:K})$.
- Systematic resampling enforces strict inverse-CDF crossing $j = \min\{k : F_k > u\}$ capped at the last positive-weight index, preventing resurrection of zero-weight particles even when `rand(rng) == 0.0`.
- Complete particle collapse (`lse == -Inf`) records `collapsed_at = k`, sets `log_evidence = -Inf`, and marks posterior rows from step `k` onward as `NaN` (matching `exact_discrete_hmm_filter`).
- Exact $3^N$ oracles use overflow-safe checked exponentiation (`_sp_checked_pow3`) so large `N` (e.g., `N = 40`) throws a clean `ArgumentError` instead of wrapping `Int64`.

### 4. Follow-Ups: Exact RBPF-PMMH & Online Adaptive Targeted Testing (`src/state_probabilities_followup.jl`)

Export:
- `RBPFPMMHResult`, `rbpf_pmmh`, `rbpf_pmmh_sir`
- `OnlineRBPFSurveillance`, `isolate_nodes!`, `step_predict!`, `assimilate_tests!`, `posterior_marginals`, `node_risk_scores`, `select_next_tests`
- `AdaptiveTestingResult`, `simulate_adaptive_testing`

**Contracts:**
- `rbpf_pmmh` / `rbpf_pmmh_sir` implement exact Andrieu–Roberts (2009) pseudo-marginal Metropolis–Hastings using independent `UInt64` particle seeds per proposal, retaining incumbent `log_evidence` on rejection, exact logit-Beta Jacobians on `(0, 1)`, validated fixed-length finite `transform` outputs (`param_names` matched to `d_out`), and post-burnin `min_ess` tracking.
- `advance_state!(st::ForwardSIR, rng; isolated)` enforces exact two-way isolation (`DimensionMismatch` guard on mask length), preserving the exact physical marginal law and conditional product invariance even when unisolated uncertain sources emit ghost offers toward isolated neighbors.
- `OnlineRBPFSurveillance` validates observations and isolation indices atomically before mutating state, normalizes marginal triples, guards ESS/entropy roundoff boundaries, and computes exact particle-wise expected immediate onward infections prevented (`downstream_risk`) accounting for both posterior dependence and competing infection sources via $O(M(N + |E|))$ prefix/suffix products.
- `simulate_adaptive_testing` uses domain-separated RNG streams for truth, filter, and policy (eliminating hidden seed-collision leakage) and enforces exact $\mathcal{F}_k$-adapted isolation parity between ground truth and online filter.

### 5. Inference Extensions: Multi-Stage Erlang SEIR, Correlated PMMH & Online SMC² (`src/state_probabilities_extensions.jl`)

Export:
- `StageTestObs`, `ForwardSEIR`, `RBPFSEIRResult`, `rbpf_seir_filter`, `exact_discrete_seir_hmm_filter`
- `correlated_rbpf_pmmh`, `correlated_rbpf_pmmh_sir`
- `OnlineSMC2Surveillance`, `smc2_parameter_posterior`

**Contracts:**
- `ForwardSEIR` / `rbpf_seir_filter` extend the exact conditional-product invariant to the $(2 + n_E + n_I)$-simplex (discrete-time Erlang/negative-binomial stage residence times), preserving relative internal infectious-stage ratios on non-empty offers, revalidating `StageTestObs` likelihood entries at filter entry, and using `Vector{Int}` state decoding + log-survival branching (`lsurv == 0.0` / `-Inf`) in `exact_discrete_seir_hmm_filter` (with `NaN` future `step_log_evidence` after collapse).
- `correlated_rbpf_pmmh` / `correlated_rbpf_pmmh_sir` implement exact Deligiannidis–Doucet–Pitt (2018) Crank–Nicolson correlated PMMH over a fixed-dimension standard normal auxiliary vector $U \sim \mathcal{N}(0, I_D)$ aligned to a declared `support_mask`, with sorted systematic resampling preserving exact unbiasedness and detailed balance.
- `OnlineSMC2Surveillance` implements online SMC² (Chopin, Jacob & Papaspiliopoulos 2013) with exact unclipped log-Gamma logit-Beta initialization, snapshotted initial priors, ordered batch-level replay history `(obs_batch, iso_batch)`, exact sequential leave-one-out (or fixed `rejuvenate_proposal_sd`) PMMH rejuvenation, separated `resampled`/`rejuvenated` diagnostics, post-collapse inner clock/isolation alignment, and duplicate-parameter-grouped BALD `param_info_gain` in `node_risk_scores(smc2)`.

## Verification & Audit Summary

- **Independent mathematical audit (`codex` / `GPT-6.3 Astra`):** confirmed soundness of all core conditional-independence arguments, verified `find_ancestral_cutset` exhaustively across all 4,096 directed 4-node graphs, verified `sharkey_discrete_dmp` against the $3^N$ oracle to `5.55e-16`, and verified both cutset modes on mixed cyclic/forest/uncertain-prior graphs. All concrete numerical/edge-case findings (Kirkwood `valid_simplex` flagging, exact zero-denominator tree triple guard, `external_survival` validation & dense materialization, log-survival non-cancellation at `p = 1e-17`, zero-weight-proof systematic resampling, `collapsed_at` + `NaN` collapse rows, `NaN` single-replicate SEs, and `3^N` overflow guard) were fixed and covered by explicit regression tests in `test/test_state_probabilities_exp.jl`.
- **Novelty note:** Sharkey (2008) pair closures, discrete DMP (Karrer–Newman / Lokhov et al.), and general RBPFs (Doucet et al.) are established foundations; the specific synthesis of **exact ancestral-cutset Rao–Blackwellized DMP** (bridging `ForwardSIR` auxiliary-offer filtrations with deterministic cavity propagation) and **exact product-factorized `ForwardSIR` RBPF for individual network testing** is a compelling methodological synthesis suitable for a dedicated vignette (`Vignette 33`) and potential follow-up methodological study once extended beyond Markovian SIR.

## Consequences

- `Sellke.Experimental` gains a unified, oracle-verified testbed connecting deterministic individual-level closures, exact partial-Rao–Blackwellization on cyclic networks, and individual-level Bayesian surveillance filtering.
- Core `Sellke` exports and solvers remain completely unchanged.
- Future promotion to core `Sellke` (if warranted) can build directly on these validated contracts, adding non-exponential dwell support and Catalyst `@sellke_network` lowering.
