module Sellke

using Catalyst
using ModelingToolkitBase
using Symbolics
using SymbolicIndexingInterface
using RuntimeGeneratedFunctions
using SciMLBase
using Distributions
using SpecialFunctions
using DataStructures
using Roots
using RecipesBase
using Random
using LinearAlgebra

RuntimeGeneratedFunctions.init(@__MODULE__)

include("metadata.jl")
include("adapter.jl")
include("noise.jl")
include("classify.jl")
include("distributions.jl")
include("dsl.jl")
include("interventions.jl")
include("tree.jl")
include("contact.jl")
include("solvers/rtc.jl")
include("solvers/final_size.jl")
include("solvers/individual.jl")
include("solvers/order_stat.jl")
include("solvers/hybrid.jl")
include("solvers/network.jl")
include("discrete_structured_control.jl")
include("solvers/discrete.jl")
include("problem.jl")
include("solvers/discrete_branching.jl")
include("episodes.jl")
include("stratify.jl")
include("observations.jl")
include("convert.jl")
include("diagnostics.jl")
include("laplace.jl")
include("deterministic.jl")
include("rare_events.jl")
include("sensitivity.jl")
include("waning.jl")
include("inference_ncp.jl")
include("lowrank_epn.jl")
include("volterra_limits.jl")
include("oracles.jl")
include("gradients.jl")
include("discrete_methods.jl")
include("discrete_oracle_control.jl")
include("causal_scm.jl")
include("plotting.jl")
include("experimental.jl")

export SellkeMetadataKey, SellkeSystemMetadata, FlowSpec,
       LineageAtom, LineageRule, get_lineage_rules, lineage_rule, parse_lineage_reaction,
       has_sellke_metadata, get_sellke_metadata, set_sellke_metadata, sellke_extend,
       AdapterError, AdaptedReaction, AdaptedSystem, CompiledPropensities,
       adapt_reaction_system, resolve_parameters, resolve_u0, compile_propensities,
       philox4x64_10, AbstractSellkeNoise, SellkeNoise, SplitSellkeNoise, mix_noise,
       SELLKE_LANE_GROUPS, DeterministicSellkeNoise, QMCSellkeNoise,
       van_der_corput, halton_point,
       next_replicate, philox_word, uniform53,
       draw_uniform, draw_exp, draw_normal, draw_dwell, draw_from_dist, draw_categorical,
       draw_permutation, pack_entity_id, LineageKey, founder_lineage_key, child_lineage_key,
       LANE_Q_ORD, LANE_PERM, LANE_Q_IND, LANE_DWELL, LANE_BRANCH, LANE_INIT,
       LANE_REENTRY, LANE_CHANNEL, LANE_DONOR, LANE_NULL, LANE_HET_SUS, LANE_HET_INF,
       LANE_THRESH, LANE_CARRY, LANE_PULSE,
       LANE_MARK_BIRTH, LANE_MARK_DEATH_INTRINSIC, LANE_MARK_DEATH_CROWDING,
       LANE_MARK_MUTATION, LANE_MARK_SEGREGATION, LANE_MARK_MATE,
       LANE_MARK_ENV, LANE_MARK_OBS,
       LANE_OBS_CAPTURE, LANE_OBS_DELAY, LANE_OBS_LINKAGE,
       LANE_OBS_REVISION, LANE_OBS_AVAIL, LANE_OBS_TEST,
       AbstractExitPolicy, CompetingRisks, BranchingSojourn,
       AbstractInitialCondition, GrowthAge, AgeDensity, InitialHistory,
       PassageSpec, ThresholdSpec, BranchSpec, InfectivityKernel, SusceptibilityKernel, SpeciesSellkeSpec, CompiledAutonomousExit,
       gamma_mean_cv, gamma_mean_sd, weibull_mean_cv, weibull_mean_sd,
       lognormal_mean_cv, lognormal_mean_sd, carry_conditional_residual,
       validate_initial_condition, surrogate_rates_branching, surrogate_rates_competing,
       sample_autonomous_hop, sample_conditional_residual, sample_initial_autonomous_hop,
       compile_autonomous_exits, with_sellke,
       @sellke_network, @sellke_component,
       AbstractInterventionSupport, TimeSpan, TimeInstant,
       AbstractInterventionEffect, ScaleEffect, SetEffect, AddEffect, CapEffect, FloorEffect,
       TransferEffect, PulseAddEffect, StatePulse,
       InterventionAtom, InterventionConflictError, InterventionProgram,
       scale_param, set_param, add_param, cap_param, floor_param, transfer_pop, pulse_pop,
       @interventions, compose_interventions, epochize, compile_interventions, lift_interventions,
       stratify, stratify_map,
       AbstractObservationModel, BinomialReporting, PoissonReporting,
       NegativeBinomialReporting, PrevalenceSurvey, DelayedReporting,
       observe, observed_signal, observation_loglikelihood,
       FirstReportMark, mark_first_report, mark_first_report_hazard,
       CohortFirstReportAllocation, allocate_first_reports, aggregate_report_totals,
       SheddingSpec, Level1Data, StructuralClassification, CompilationReport,
       classify_structure, classify_params, classify, analyze_sellke,
       TransmissionTree, secondary_cases, to_newick, to_phylotree,
       EpisodeCapabilities, EpisodeRecord, episode_capabilities, each_episode,
       AbstractContactStructure, WellMixed, NetworkContact, complete_network,
       Households, MultiLayer, SpatialKernel,
       AbstractSellkeAlgorithm, SellkeRTC, InjectedRTCTape, KeyedRTCStream, EventLedger, RTCSolution,
       simulate_rtc,
       SellkeFinalSize, FinalSizeResult, BetaInterval, RaoBlackwellResult,
       final_size, beta_interval, rao_blackwell_posterior,
       SellkeIndividual, SellkeOrderStat, SellkeNetwork, SellkeDiscrete, SellkeAuto,
       ContactIntervention, StructuredDiscreteCapabilities, structured_discrete_capabilities,
       DiscreteSimulationState, DiscreteCheckpoint,
       start_discrete, advance_to!, checkpoint, fork_state, schedule_effect!, finalize_solution,
       reed_frost_rate,
       ScheduledIntervention, ContinuousFlow, AbstractHazardInversion,
       CalendarTimeInversion, AnalyticInversion, CHVInversion, ThinningInversion,
       QuadratureInversion, SellkeHybrid, SellkeRenewal, HybridMetadata, to_pdmp_problem,
       SellkeProblem, SellkeSolution, sellke_ensemble_prob_func, explain, driven_group_id,
       ConversionCandidate, ConversionReport,
       convertible_types, can_convert, exact_targets, approximate_targets,
       to_ode_problem, to_sde_problem, to_discrete_problem, to_jump_problem,
       SellkeChainBinomial,
       SellkeResidualResult, sellke_residuals, loglikelihood_jump_path, loglikelihood_sellke_path,
       AbstractSusceptibilityMap, HomogeneousSusceptibility, GammaFrailty,
       InverseGaussianFrailty, TweedieFrailty, AllOrNothingVaccine, LeakyVaccine,
       DegreePGF, MultiHitThreshold, BivariateTraitLaplace,
       is_completely_monotone, mean_susceptibility, mean_infectivity, mean_sus_inf_product,
       survival_laplace, survival_laplace_deriv, infectivity_laplace, infectivity_laplace_deriv,
       excess_degree_pgf, effective_hazard, remaining_susceptibility_var,
       herd_immunity_threshold, laplace_final_size, laplace_final_size_by_scale, laplace_sellke_ode, laplace_renewal_trajectory,
       dwell_laplace, branching_extinction_prob, euler_lotka_r, diagnose_frailty_vs_multihit,
       DeterministicSellke, deterministic_sellke, continuum_sellke, QMCEnsembleResult, qmc_ensemble,
       rb_order_stat_logprob, rb_order_stat_prob, RareEventResult,
       rare_event_final_size, rare_event_exceedance_posterior,
       SellkeSobolResult, sellke_sobol, CounterfactualResult, compare_interventions,
       RetrospectiveResult, retrospective_counterfactual,
       SplitCoupledResult, simulate_split_coupled, CouplingComparisonRow, compare_couplings,
       AbstractWaningCurve, ExponentialWaning, HillWaning, DelayedExponentialWaning, CallableWaning,
       SellkeWaning, WaningSellkeSolution, simulate_waning, waning_endemic_equilibrium, waning_flln,
       GaussianSellkeNoise, gaussian_noise_dim, NCPInferenceResult,
       ncp_elliptical_slice, ncp_smc, centered_da_mcmc, asis_sellke_mcmc,
       LowRankContact, activity_driven_contact, sbm_lowrank_contact, LowRankSolution, simulate_lowrank,
       AbstractCorrelatedTraits, GaussianCopulaTraits, GammaLinearTraits, DiscreteTraitMixture,
       draw_correlated_traits, final_size_correlated_traits, simulate_correlated_traits,
       EpidemicPercolationNetwork, build_epn, epn_out_component, epn_in_component,
       epn_component_summary, epn_ensemble_stats,
       VolterraFLLNSolution, VolterraFCLTSolution, can_convert_volterra,
       to_volterra_flln, to_volterra_fclt,
       ExactCTMCOracle, build_ctmc_oracle, build_network_sir_ctmc_oracle,
       ctmc_transient, ctmc_absorption, ctmc_sensitivity, ball_final_size_exact,
       EventSensitivityResult, local_event_sensitivities, hybrid_saltation_sensitivity,
       GradientEstimate, score_function_gradient, coupled_fd_gradient, auxiliary_path_gradient,
       CavityResult, network_sir_cavity_exact, randomized_cavity_gradient,
       MessagePassingSolution, network_sir_message_passing,
       ExactDiscreteOracle, build_discrete_sir_oracle, discrete_oracle_propagate,
       ActionIndexedDiscreteOracle, build_action_indexed_sir_oracle, compose_epoch_kernel,
       AugmentedDiscreteOracle, build_incidence_augmented_sir_oracle,
       reset_epoch_incidence, discrete_augmented_propagate,
       TransitionRewardMoments, discrete_transition_reward_moments,
       discrete_transition_reward_covariance, discrete_path_reward_moments,
       DiscreteModelMoments, discrete_model_moments,
       discrete_boundary_gradient, discrete_score_gradient, discrete_weak_derivative_gradient,
       draw_truncated_exp, discrete_competing_exit, discrete_episode_mcmc,
       discrete_dkw_band, verify_discrete_dkw_coverage, discrete_fluctuation_covariance,
       discrete_network_sir_cavity,
       sellke_bridge_logprob, sellke_bridge_pmf, sample_sellke_bridge_thresholds,
       AbductedSellkeNoise, AbductedWorld, AbductionResult, Rung3CounterfactualResult,
       abduct_final_size, abduct_timeseries, abduct_network_trajectory,
       counterfactual_replay,
       InterferenceDecompositionResult, decompose_direct_indirect,
       CausationProbabilitiesResult, CouplingCausalRow,
       probabilities_of_causation, causal_coupling_audit

end # module Sellke
