# Vignettes

**Sellke.jl** lets you write an epidemic model once and reuse it across exact verification, fast continuous- and discrete-time simulation, deterministic limits, counterfactual policy comparisons, parameter gradients, Bayesian inference, and real-time surveillance control.

These **37 executable Quarto documents** (in `vignettes/`) walk through the full framework in nine parts. They are rendered by the documentation workflow and bundled into this site; the links below open the rendered HTML pages. To render them locally:

```sh
cd vignettes
julia --project=. -e 'using Pkg; Pkg.develop(path=".."); Pkg.instantiate()'
quarto render
```

### Part I: Foundations, Solver Selection & Model Building

Write one epidemic model and run exact final-size calculations, fast stochastic trajectories, small-population checks, realistic non-exponential waiting times, age/group mixing, timed interventions, and noisy surveillance reporting.

| # | Vignette | Key Tools & Topics |
|--:|---|---|
| 1 | [The SIR Model & Sellke Basics](vignettes/01_sir_basics.html) | `Catalyst.@reaction_network`, `SellkeProblem`, `SellkeAuto`, `final_size`, `SellkeIndividual`, `saveat`, `sol(t)`, symbolic indexing, plotting |
| 2 | [Automatic Model Classification & Solver Selection](vignettes/02_classification_and_engines.html) | `classify` / `analyze_sellke`, `CompilationReport`, fast order-statistic vs. individual vs. random-time-change solvers, equivalence guarantees (`:counts`, `:labelled`, `:coupled`), large-population scaling |
| 3 | [Exact Small-Population Checks & Parameter Sensitivities](vignettes/03_exact_ctmc_and_gradient_oracles.html) | Exact finite-state Markov chain checks (`build_ctmc_oracle`, `build_network_sir_ctmc_oracle`), transient distributions (`ctmc_transient`), exact `BigFloat` Ball (1986) final-size probabilities (`ctmc_absorption`, `ball_final_size_exact`), exact parameter derivatives (`ctmc_sensitivity`) |
| 4 | [Realistic Non-Exponential Waiting Times (`@sellke_network`)](vignettes/04_non_exponential_dsl.html) | `@sellke_network` (`~ Gamma`, `~ Weibull`, `~ LogNormal`, `~ Dirac`), `@branch` (`BranchingSojourn`) vs. `CompetingRisks`, zero-macro `[misc = (dwell = ...)]`, moment- and routing-matched surrogates |
| 5 | [Initial Conditions, Multi-Group Mixing & Individual Variation](vignettes/05_initial_conditions_and_heterogeneity.html) | Mid-outbreak initialization (`:fresh`, `GrowthAge(r)`, `:equilibrium`, `InitialHistory`, `AgeDensity`), age/contact-matrix WAIFW mixing, continuous individual `[susceptibility]` & `[infectivity]` |
| 6 | [Structured Models, Interventions, Stratification & Surveillance Reporting](vignettes/06_dsl_interventions_stratification_observations.html) | `@for` loops, `@flow` continuous variables, `(rate, ~ Dist)` stage delays, `[bounds]` & `@observables`, composable `@interventions` (`scale_param`, `set_param`, `transfer_pop`, `pulse_pop`), `stratify` & `lift_interventions`, noisy surveillance (`observe`, AD-safe `observation_loglikelihood`) |

### Part II: Non-Exponential Dynamics, Waning Immunity & Hybrid Continuous–Discrete Models

Extend the exact same modeling interface to time-dependent stage durations, waning immunity and immune boosting, seasonal forcing, viral-load curves, and coupled ecological ODE–event models.

| # | Vignette | Key Tools & Topics |
|--:|---|---|
| 7 | [Time-Dependent Waiting Times, Mid-Flight Treatments & Ecological Delay Models](vignettes/07_stochastic_ng_and_clocks.html) | `gamma_mean_cv`/`weibull_mean_sd`/`lognormal_mean_sd`, time-dependent `~ Dist(t)` durations, mid-flight `ScheduledIntervention` (`carry_autonomous`), exact non-Markovian `loglikelihood_sellke_path`, driven `[threshold = Dist]` clocks, Nicholson's Blowflies, Larval Competition & Damselfly |
| 8 | [Waning Immunity, Demography & Environmental Shedding](vignettes/08_waning_demography_and_shedding.html) | SIRS reinfection, open-population births and deaths, saturating incidence, event-count rebasing, exact final-size calculation with environmental shedding (`allow_shed_species = true`) |
| 9 | [Continuous Waning Immunity, Immune Boosting & Reinfection](vignettes/09_continuous_waning_immunity.html) | `@susceptibility R(a) = ...`, `SellkeWaning`, `ExponentialWaning`, `HillWaning`, `DelayedExponentialWaning`, host-to-host waning heterogeneity, immune boosting, large-population PDE limit (`waning_flln`, `waning_endemic_equilibrium`) |
| 10 | [Time-Varying Hazards, Interventions, Renewal & Coupled ODEs](vignettes/10_continuous_hazards_and_pdmp.html) | Seasonal forcing, `ScheduledIntervention`, `@infectivity` viral-load curves, `ContinuousFlow` coupled ODEs, `CalendarTimeInversion`, `AnalyticInversion`, `QuadratureInversion`, `CHVInversion`, `ThinningInversion` |
| 11 | [Beyond Epidemics: Ecological Resilience & Resource-Feedback Models](vignettes/11_ecological_resilience_hybrid_abm.html) | Continuous energy/stress ODEs (`@flow` + `SellkeHybrid`), genotype-dependent mortality hazards, exact conditional survival & sensitivities, heatwave `@interventions`, stochastic shared-resource feedback vs. mean-field approximations |

### Part III: Structured Populations & Contact Networks

Run the same reaction-network models on graphs, households, multi-layer workplaces, spatial kernels, fast low-rank contact matrices, percolation graphs, and cavity/message-passing approximations.

| # | Vignette | Key Tools & Topics |
|--:|---|---|
| 12 | [Structured Populations: Contact Networks, Households & Space](vignettes/12_networks_and_households.html) | `SellkeNetwork`, `NetworkContact` (`Graphs.jl`), two-level `Households`, `MultiLayer`, `SpatialKernel`, network transmission trees |
| 13 | [Fast Dense Networks, Correlated Traits & Percolation Graphs](vignettes/13_lowrank_correlated_traits_and_epn.html) | Fast `O(R N log N)` `LowRankContact` (`activity_driven_contact`, `sbm_lowrank_contact`, `simulate_lowrank`), correlated susceptibility/infectivity (`GaussianCopulaTraits`, `GammaLinearTraits`, `DiscreteTraitMixture`), directed `EpidemicPercolationNetwork` (`build_epn`, `epn_component_summary`, `epn_ensemble_stats`) |
| 14 | [Exact Cavity Probabilities & Network Message Passing](vignettes/14_exact_cavity_and_message_passing.html) | Exact individual cavity infection probability (`network_sir_cavity_exact`), unbiased randomized-index network gradients (`randomized_cavity_gradient`), dynamic message passing (`network_sir_message_passing`) on trees vs. loopy graphs |

### Part IV: SciML Converters, Deterministic Approximations & Large-Population Limits

Reuse your model without rewriting it: convert to SciML solvers, eliminate simulation noise with deterministic or quasi-Monte Carlo Sellke curves, or compute exact large-population renewal equations and uncertainty bands.

| # | Vignette | Key Tools & Topics |
|--:|---|---|
| 15 | [Converting to Other SciML Solvers (`JumpProcesses`, ODEs & SDEs)](vignettes/15_problem_converters.html) | `convertible_types`, `ConversionReport`, `can_convert`, `JumpProblem` (`JumpProcesses.jl`), exact Erlang stage expansion (`expand_erlang = true`), `ODEProblem`, `SDEProblem`, `DiscreteProblem` & `SellkeChainBinomial`, `to_pdmp_problem` |
| 16 | [Deterministic & Low-Noise (Quasi-Monte Carlo) Outbreak Curves](vignettes/16_deterministic_and_qmc_sellke.html) | `DeterministicSellke` (`:harmonic`, `:midpoint`, `:median` thresholds), stratified van der Corput durations, `continuum_sellke`, finite-population convergence, deterministic `@interventions`, randomized Halton `qmc_ensemble` |
| 17 | [Heterogeneous Susceptibility, Vaccines & Renewal Curves via Laplace Transforms](vignettes/17_laplace_transform_frailty_and_renewal.html) | `AbstractSusceptibilityMap` (`GammaFrailty`, `InverseGaussianFrailty`, `TweedieFrailty`, `AllOrNothingVaccine`, `LeakyVaccine`, `DegreePGF`, `BivariateTraitLaplace`, `MultiHitThreshold`), `diagnose_frailty_vs_multihit`, `herd_immunity_threshold`, `laplace_final_size`, `laplace_sellke_ode`, `laplace_renewal_trajectory`, `branching_extinction_prob`, `euler_lotka_r` |
| 18 | [Large-Population Mean Curves & Fluctuation Bands for Non-Exponential Models](vignettes/18_volterra_flln_fclt_limits.html) | Exact multi-compartment renewal curves (`to_volterra_flln`, `can_convert_volterra`) for branching, non-exponential, and `@infectivity` models without artificial Erlang stages, plus Gaussian fluctuation bands (`to_volterra_fclt`) |

### Part V: Counterfactuals, Sensitivity Analysis, Parameter Gradients & Rare Events

Exploit Sellke.jl's keyed random-number architecture to compare interventions on identical outbreaks, separate parameter uncertainty from randomness, compute unbiased gradients, and estimate ultra-rare spillover probabilities.

| # | Vignette | Key Tools & Topics |
|--:|---|---|
| 19 | [Keyed Random Numbers, Paired Counterfactuals & Exact Final-Size Inference](vignettes/19_coupling_and_inference.html) | Keyed `SellkeNoise`, pathwise solver equivalence, monotone paired counterfactuals, thread-invariant `EnsembleProblem`, exact `beta_interval`, Rao–Blackwellized `rao_blackwell_posterior` |
| 20 | [Comparing Coupling Strategies for Intervention Contrasts](vignettes/20_coupling_strategies_and_split_coupling.html) | Head-to-head comparison (`compare_couplings`, `simulate_split_coupled`) of `:independent`, `:order_stat`, `:individual`, and Anderson (2012) `:split` couplings across monotone interventions, vaccination pulses, and seasonal rebounds |
| 21 | [Global Sensitivity Analysis & Coupled Policy Counterfactuals](vignettes/21_global_sensitivity_and_coupled_counterfactuals.html) | Zero-allocation `SplitSellkeNoise` (`mix_noise`, `SELLKE_LANE_GROUPS`), Sobol' sensitivity (`sellke_sobol`) separating parameter uncertainty from stochastic randomness, prospective `compare_interventions`, `InitialHistory`-conditioned `retrospective_counterfactual` |
| 22 | [Parameter Gradients for Stochastic Epidemics](vignettes/22_differentiable_sellke_three_derivatives.html) | Local fixed-noise event-time and hybrid derivatives (`local_event_sensitivities`, `hybrid_saltation_sensitivity`), why naive automatic differentiation of counts returns zero, unbiased expectation gradients (`score_function_gradient`, `auxiliary_path_gradient`) vs. coupled finite differences (`coupled_fd_gradient`) |
| 23 | [Estimating Very Rare Outbreak & Spillover Probabilities](vignettes/23_rare_event_rao_blackwell_importance_sampling.html) | Exact log-space order-statistic DP (`rb_order_stat_logprob`, `rb_order_stat_prob`), saddlepoint importance sampling (`rare_event_final_size` `:rb_esscher`, `:rb_plain`, `:stopping_is`, `:naive_mc`), exact fixed-duration evaluation, tail probabilities down to 10⁻¹⁰, `rare_event_exceedance_posterior` |

### Part VI: Transmission Trees, Diagnostics & Bayesian Inference

Record who-infected-whom trees, check model fit with exact residuals, and fit stochastic non-exponential models directly to noisy, delayed surveillance counts.

| # | Vignette | Key Tools & Topics |
|--:|---|---|
| 24 | [Transmission Trees, Goodness-of-Fit Diagnostics & Survival Likelihoods](vignettes/24_transmission_trees_and_diagnostics.html) | Zero-perturbation `TransmissionTree`, `secondary_cases`, dated `to_newick` & `Phylodynamics.jl` export, right-censored `sellke_residuals`, exact `loglikelihood_jump_path`, Dynamic Survival Analysis (`DSASpec`, `dsa_survival_curve`, `dsa_loglikelihood`) |
| 25 | [Bayesian Inference from Noisy, Delayed Case Counts](vignettes/25_noncentered_sellke_inference.html) | `GaussianSellkeNoise` with lane accounting, tuning-free Elliptical Slice Sampling (`ncp_elliptical_slice`), adaptively tempered SMC with marginal likelihoods (`ncp_smc`), direct `observe(...)` integration, Bayesian model comparison |
| 26 | [Choosing an MCMC Parameterization: Noisy vs. Tight Surveillance Data](vignettes/26_centered_ncp_and_asis_inference.html) | Direct comparison of `ncp_elliptical_slice`, `centered_da_mcmc`, and interwoven `asis_sellke_mcmc` (Yu & Meng 2011) under weak/noisy vs. tight/high-precision surveillance data |

### Part VII: Discrete-Time Simulation, Exact Checks & Inference

Run exact discrete-time and Reed–Frost chain-binomial simulations from the same model specification, verified with exact transition-matrix checks, discrete gradients, finite-sample error bounds, and discrete MCMC.

| # | Vignette | Key Tools & Topics |
|--:|---|---|
| 27 | [Discrete-Time Epidemics with the Same Sellke Model](vignettes/27_discrete_time_sellke.html) *(Builds on: 1–2, 4, 12)* | `SellkeDiscrete`, `reed_frost_rate`, `:exp_survival` & `:probability` Reed–Frost modes, continuous-vs-discrete coupling, discrete renewal, open demography, discrete networks & households |
| 28 | [Discrete-Time Exact Checks, Unbiased Gradients & Inference](vignettes/28_discrete_oracles_gradients_and_fluctuations.html) *(Builds on: 3, 22, 25, 27)* | Exact transition-matrix and sensitivity checks (`build_discrete_sir_oracle`, `discrete_oracle_propagate`), discrete gradients (`discrete_boundary_gradient`, `discrete_score_gradient`, `discrete_weak_derivative_gradient`), competing exits, Massart (1990) DKW bands (`discrete_dkw_band`), fluctuation covariance, discrete cavity, discrete MCMC (`discrete_episode_mcmc`) |

### Part VIII: Applied Outbreak Modeling & Lineage Tracking

Put the full framework to work on realistic congregate-facility testing policies and individual lineage/trait tracking.

| # | Vignette | Key Tools & Topics |
|--:|---|---|
| 29 | [Mass Asymptomatic Testing & Outbreak Control in Facilities](vignettes/29_mass_asymptomatic_testing_and_control.html) *(Builds on: 4, 6–7, 12, 21)* | Non-exponential presymptomatic/asymptomatic outbreaks (`@branch`), scheduled vs. state-triggered mass testing and isolation (`@interventions`), frequency vs. sensitivity vs. turnaround delay, `MultiLayer` facility cohorting, imperfect `PrevalenceSurvey` screening |
| 30 | [Individual Lineages, Continuous Traits & Pedigrees](vignettes/30_marked_populations_and_remaster_lineages.html) *(Builds on: 4, 6, 24)* | ReMASTER-style `:tag` & `:(p1, p2)` parent–child lineage syntax in `@sellke_network` and `@marked_rules`, multi-catalyst `TransmissionTree` disambiguation, `stratify` lineage lifting, `MarkedPopulationProblem` (`MarkedHeapSolver`, `MarkedScanSolver`, `QuadraticRampHazard`), `LineageKey` coupling, `to_newick` & `pedigree_summary` |

### Part IX: Decision Oracles, Structured Control & Real-Time Closed-Loop Surveillance

Evaluate exact multi-day control policies and losses, apply channel-specific interventions on discrete networks and households, and close the loop between true outbreaks, delayed/corrupted lab reporting, and real-time Bayesian testing and isolation.

| # | Vignette | Key Tools & Topics |
|--:|---|---|
| 31 | [Exact Discrete Decision Oracles, Policy Losses & Staged Moments](vignettes/31_discrete_oracles_rewards_and_moments.html) *(Builds on: 27, 28)* | `ActionIndexedDiscreteOracle`, `compose_epoch_kernel`, `AugmentedDiscreteOracle`, exact Bellman reward means, variances & covariances (`discrete_transition_reward_moments`, `discrete_path_reward_moments`), staged model fluctuations (`discrete_model_moments`), checkpoint branching (`start_discrete`/`fork_state`), delayed reporting (`allocate_first_reports`) |
| 32 | [Targeted Interventions & Household Trees in Structured Discrete Populations](vignettes/32_structured_discrete_control_and_households.html) *(Builds on: 6, 12, 27, 31)* | `structured_discrete_capabilities`, `ScheduledIntervention` / `@interventions` & channel-specific `ContactIntervention` (`edge_scale`, `β_global`, `β_local`, `layer_scales`) across `NetworkContact`, `SpatialKernel`, `MultiLayer`, and `Households`, exact `Households` `TransmissionTree`, `each_episode`, keyed `mark_first_report` surveillance |
| 33 | [Individual Infection Probabilities, Cutset Message Passing & Network Particle Filtering](vignettes/33_state_probabilities_sharkey_cutset_rbpf.html) *(Builds on: 3, 14, 27, 28)* | Sharkey (2008) `sharkey_node_ode` / `sharkey_pair_ode` (with Kirkwood `triangle_closure`), `sharkey_discrete_dmp`, `sharkey_bias_audit`, sparse `ForwardSIR` / `CTForwardSIR`, exact ancestral-cutset `find_ancestral_cutset` & `cutset_dmp_estimate`, exact individual-surveillance `rbpf_filter` & `rbpf_seir_filter`, `rbpf_pmmh_sir` & `correlated_rbpf_pmmh_sir`, adaptive `OnlineRBPFSurveillance` & `OnlineSMC2Surveillance` |
| 34 | [Coupled True & Observed Outbreak Trajectories (Closed-Loop Surveillance)](vignettes/34_compositional_dual_trajectories.html) *(Builds on: 6, 21, 27, 33)* | Modular epidemic, surveillance, and controller wiring (`AbstractEpidemicMachine`, `AbstractObservationChannel`, `AbstractBeliefController`, `DualTrajectory`, `run_dual_trajectory`), exact `SellkeDiscreteMachine`, keyed CRN `compare_surveillance_counterfactuals`, `CoupledPopulationsMachine`, `DelayedCaseChannel`, `IndividualTestingChannel`, `ObservedThresholdController`, `DelayedTriageController`, `RBPFTestIsolateController`, `SMC2TestIsolateController` |
| 35 | [Real-Time Bayesian Surveillance Under Delayed & Dropped Lab Tests](vignettes/35_lag_aware_rbpf_smc2_surveillance.html) *(Builds on: 33, 34)* | Exact fixed-lag `LagAwareRBPF` & zero-reweight-bias `LagAwareSMC2` (`commit_finalized!`), stochastic turnaround `delay_weights` & missing-at-random `drop_prob` in `IndividualTestingChannel`, non-retroactive causal isolation replay, `exclude_pending` lab-queue deduplication, `:posterior_threshold` vs. `:positive_on_release` counterfactuals |
| 36 | [Counterfactual Outbreak Replay, Direct vs. Herd Effects & Causal Attribution](vignettes/36_structural_causal_counterfactuals.html) *(Builds on: 3, 6, 12, 19–20, 25)* | Exact zero-rejection threshold bridge (`sellke_bridge_pmf`, `sample_sellke_bridge_thresholds`), Rung-3 abduction & replay (`abduct_final_size`, `abduct_timeseries`, `abduct_network_trajectory`, `counterfactual_replay`), finite-population direct vs. herd-immunity decomposition (`decompose_direct_indirect`), Probabilities of Causation & coupling audits (`probabilities_of_causation`, `causal_coupling_audit`) |
| 37 | [Gradient-Based Bayesian Inference for Non-Markovian Outbreaks](vignettes/37_differentiable_bayesian_inference.html) *(Builds on: 3–4, 12, 22, 25, 36)* | Exact threshold-marginalized HMC/NUTS (`SellkeBridgePosterior`, `sellke_nuts`, `sellke_hmc`, `sellke_advi`) with analytic Gamma/Weibull dwell derivatives on Providence measles households, Rényi-reparameterized time-varying wave gradients (`SellkeSaltationPosterior`), unbiased zero-background-hazard cyclic-network VI (`sellke_network_abm_advi`), and Vehtari et al. (2021) rank-normalized folded `vehtari_rhat` |


## Scope & Accuracy Guarantees

| Capability Area | Vignettes | Accuracy & Scope Notes |
|---|---|---|
| Core continuous & discrete simulation (`SellkeOrderStat`, `SellkeIndividual`, `SellkeHybrid`, `SellkeRTC`, `SellkeNetwork`, `SellkeDiscrete`, `SellkeChainBinomial`) | 1–2, 4–12, 15, 27, 29, 32 | Exact stochastic simulation on their documented model classes, verified against exact small-population transition-matrix checks (`03`, `28`, `31`) |
| Exact small-population checks, Ball (1986) final sizes & policy-loss oracles | 3, 28, 31 | Exact finite-state probability distributions, sensitivities, and Bellman reward moments (`BigFloat` support for Ball final size) |
| Continuous waning (`SellkeWaning`), low-rank mixing (`LowRankContact`, `build_epn`), Volterra limits | 9, 13, 18 | Validated individual-based solvers and large-population mean/Gaussian limits on their documented model classes (acyclic pathways for fluctuation bands; finite-step `dt`/`dt_max` numerical discretization) |
| Coupling, Sobol' sensitivity, parameter gradients, cavities, rare-event sampling & structural causal counterfactuals | 14, 19–23, 36 | Unbiased score (autonomous Markov), auxiliary-path, cavity, and Rao–Blackwellized importance-sampling estimators, `O(h²)`-biased coupled finite differences, exact zero-rejection threshold-bridge abduction, mechanistic direct/indirect interference decomposition, and Fréchet–Hoeffding / Tian–Pearl attribution bounds |
| Bayesian inference (non-centered, centered, interwoven MCMC/SMC & gradient-based HMC/NUTS/ADVI) | 25, 26, 28, 37 | `centered_da_mcmc` and `asis_sellke_mcmc` target closed single-driven-class Markovian models (`SellkeOrderStat`); `ncp_elliptical_slice`, `ncp_smc`, and `discrete_episode_mcmc` target closed homogeneous models mapped onto threshold, dwell, and branch random streams; `SellkeBridgePosterior`, `SellkeSaltationPosterior`, `sellke_nuts`, `sellke_hmc`, `sellke_advi`, and `sellke_network_abm_advi` add exact gradient-based inference for non-Markovian clusters, waves, and cyclic networks |
| Marked lineages, network state-probability solvers & closed-loop delayed surveillance | 13, 24, 30, 33, 34, 35 | Specialized extensions for continuous-trait lineages, Dynamic Survival Analysis, Sharkey closures, ancestral-cutset message passing, exact network particle filtering, and coupled true/observed surveillance trajectories |

## Which Solver Should I Use?

- **Well-mixed counts only (exponential or non-exponential waiting times):** `SellkeOrderStat()` (or `SellkeAuto()`; Vignettes 1–2, 4).
- **Exact time-free final size without simulating event times:** `final_size(prob)` (Vignettes 1–2, 5).
- **Tracked individuals, continuous heterogeneity, or transmission trees:** `SellkeIndividual()` (Vignettes 5, 24).
- **Seasonal/time-varying rates, coupled ODEs (`@flow`), viral-load curves (`@infectivity`), or timed `@interventions`:** `SellkeHybrid()` (Vignettes 6–7, 10–11, 29).
- **Gradual post-recovery waning immunity (`@susceptibility`):** `SellkeWaning()` (Vignette 9).
- **Contact networks, households, multi-layer settings, spatial kernels, or large dense matrices:** `SellkeNetwork(...)` or `simulate_lowrank(...)` (Vignettes 12–13).
- **Daily/discrete-time or Reed–Frost chain-binomial outbreaks:** `SellkeDiscrete()` or `SellkeChainBinomial()` (Vignettes 15, 27–28, 31–32).
- **Fast deterministic curves or Gaussian fluctuation bands for large populations:** `to_volterra_flln` / `to_volterra_fclt`, `laplace_sellke_ode`, `DeterministicSellke`, or `qmc_ensemble` (Vignettes 16–18).
- **Real-time network filtering and closed-loop testing/isolation under delayed lab results:** `rbpf_filter`, `DualTrajectory`, `LagAwareRBPF`, or `LagAwareSMC2` (Vignettes 33–35).
- **Retrospective outbreak counterfactuals, direct vs. herd-immunity decomposition & causal attribution:** `abduct_final_size`, `abduct_timeseries`, `counterfactual_replay`, `decompose_direct_indirect`, or `causal_coupling_audit` (Vignette 36).
- **Gradient-based Bayesian inference for non-Markovian households, time-varying waves & zero-background cyclic networks:** `SellkeBridgePosterior`, `SellkeSaltationPosterior`, `sellke_nuts`, `sellke_hmc`, `sellke_advi`, `sellke_network_abm_advi`, and `vehtari_rhat` (Vignette 37).

