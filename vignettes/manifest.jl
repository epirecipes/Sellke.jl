#!/usr/bin/env julia
# Single-source manifest for the Sellke.jl 8-part, 29-vignette curriculum.
# Running `julia vignettes/manifest.jl` validates file presence and regenerates
# both `vignettes/index.qmd` and `docs/src/vignettes.md`.

struct VignetteEntry
    num::Int
    stem::String
    title::String
    capabilities::String
    prereqs::String
end

VignetteEntry(num::Int, stem::String, title::String, capabilities::String) =
    VignetteEntry(num, stem, title, capabilities, "")

struct VignettePart
    numeral::String
    name::String
    summary::String
    entries::Vector{VignetteEntry}
end

const VIGNETTE_PARTS = [
    VignettePart(
        "Part I",
        "Foundations, Classification & Core DSL",
        "Core Sellke construction, exact small-population validation, non-exponential sojourn times, initialization, heterogeneity, and the declarative high-level DSL.",
        [
            VignetteEntry(
                1,
                "01_sir_basics",
                "The SIR Model & Sellke Basics",
                "`Catalyst.@reaction_network`, `SellkeProblem`, `SellkeAuto`, `final_size`, `SellkeIndividual`, `saveat`, `sol(t)`, symbolic indexing, `RecipesBase`",
            ),
            VignetteEntry(
                2,
                "02_classification_and_engines",
                "Structural Classification & Engine Selection",
                "`classify` / `analyze_sellke`, `CompilationReport`, Level-1 vs. Level-2 vs. `SellkeRTC`, equivalence contracts (`:counts`, `:labelled`, `:coupled`), `SellkeOrderStat` scaling",
            ),
            VignetteEntry(
                3,
                "03_exact_ctmc_and_gradient_oracles",
                "Exact Small-Population Distributional & Gradient Oracles",
                "Independent finite-state CTMC enumeration (`build_ctmc_oracle`, `build_network_sir_ctmc_oracle`), matrix exponential vs. uniformization (`ctmc_transient`), exact absorbing-chain & Ball (1986) `BigFloat` final-size oracles (`ctmc_absorption`, `ball_final_size_exact`), exact block-exponential sensitivities (`ctmc_sensitivity`)",
            ),
            VignetteEntry(
                4,
                "04_non_exponential_dsl",
                "Non-Exponential Passage Times & `@sellke_network`",
                "`@sellke_network` (`~ Gamma`, `~ Weibull`, `~ LogNormal`, `~ Dirac`), `@branch` (`BranchingSojourn`) vs. `CompetingRisks`, zero-macro `[misc = (dwell = ...)]`, moment- and routing-matched surrogates",
            ),
            VignetteEntry(
                5,
                "05_initial_conditions_and_heterogeneity",
                "Initial Conditions, Multi-Type Mixing & Heterogeneity",
                "`:fresh`, `GrowthAge(r)` (Euler–Lotka), `:equilibrium`, `InitialHistory`, `AgeDensity`, WAIFW multi-type models, individual `[susceptibility]` & `[infectivity]`",
            ),
            VignetteEntry(
                6,
                "06_dsl_interventions_stratification_observations",
                "High-Level DSL, Composable Interventions, Stratification & Observation Models",
                "`@for` loops, `@flow` blocks, `(rate, ~ Dist)` physiological delays, `[bounds]` & `@observables`, categorical `@interventions` (`scale_param`, `set_param`, `transfer_pop`, `pulse_pop`, conflict checking), `stratify` & `lift_interventions`, declarative surveillance observation models (`observe`, AD-safe `observation_loglikelihood`)",
            ),
        ],
    ),
    VignettePart(
        "Part II",
        "Non-Markovian Dynamics, Waning Immunity & Hybrid PDMPs",
        "Physiological-delay population models, compartmental and continuous waning immunity, time-varying hazards, infectivity kernels, and ecological hybrid ABMs.",
        [
            VignetteEntry(
                7,
                "07_stochastic_ng_and_clocks",
                "Competing-Clock Extensions & Stochastic Nisbet–Gurney Models",
                "`gamma_mean_cv`/`weibull_mean_sd`/`lognormal_mean_sd`, enabling-time `~ Dist(t)` dwells, mid-flight quantile-carry `ScheduledIntervention`, differentiable non-Markovian `loglikelihood_sellke_path`, driven `[threshold = Dist]` clocks, Nicholson's Blowflies, Larval Competition & Damselfly",
            ),
            VignetteEntry(
                8,
                "08_waning_demography_and_shedding",
                "Waning Immunity, Demography & Environmental Shedding",
                "SIRS re-entry, open-population births/deaths, saturating incidence, event-count rebasing, proved shed-species Level-1 extension (`allow_shed_species = true`)",
            ),
            VignetteEntry(
                9,
                "09_continuous_waning_immunity",
                "Continuous Waning Immunity, Immune Boosting & Repeat-Infection Dynamics",
                "`@susceptibility R(a) = ...`, `SellkeWaning`, `ExponentialWaning`, `HillWaning`, `DelayedExponentialWaning`, stochastic host waning speeds, repeat-infection boosting, Forien–Pang–Pardoux–Zotsa-Ngoufack (2025) `waning_flln` PDE limit & `waning_endemic_equilibrium`",
            ),
            VignetteEntry(
                10,
                "10_continuous_hazards_and_pdmp",
                "Continuous Hazards, Interventions, Renewal & PDMPs",
                "Seasonal forcing, `ScheduledIntervention`, `@infectivity` kernels, `ContinuousFlow` PDMPs, `CalendarTimeInversion`, `AnalyticInversion`, `QuadratureInversion` (`QuadGK`), `CHVInversion`, `ThinningInversion`",
            ),
            VignetteEntry(
                11,
                "11_ecological_resilience_hybrid_abm",
                "Ecological Resilience Hybrid ABMs: Continuous Physiology, Exogenous Forcing & Resource Feedback",
                "Continuous energy/stress ODEs (`@flow` + `SellkeHybrid`), genotype-dependent mortality hazards, exact exogenous conditional survival & sensitivities, heatwave `@interventions`, stochastic shared-resource feedback vs. naive mean-field closure",
            ),
        ],
    ),
    VignettePart(
        "Part III",
        "Structured Populations & Networks",
        "Graphs, households, spatial kernels, exact O(R N log N) low-rank graphons, Epidemic Percolation Networks, exact individual cavities, and dynamic message passing.",
        [
            VignetteEntry(
                12,
                "12_networks_and_households",
                "Structured Populations: Networks, Households & Space",
                "`SellkeNetwork`, `NetworkContact` (`Graphs.jl`), two-level `Households`, `MultiLayer`, `SpatialKernel`, network transmission trees",
            ),
            VignetteEntry(
                13,
                "13_lowrank_correlated_traits_and_epn",
                "Dynamic Low-Rank Graphon Mixing, Correlated Traits & Epidemic Percolation Networks",
                "Exact `O(R N log N)` competing-channel `LowRankContact` (`activity_driven_contact`, `sbm_lowrank_contact`, `simulate_lowrank`), `Experimental.LowRankMixing` prototype comparison, correlated `(A_i, B_i)` traits (`GaussianCopulaTraits`, `GammaLinearTraits`, `DiscreteTraitMixture`) vs. `BivariateTraitLaplace`, directed `EpidemicPercolationNetwork` (`build_epn`, `epn_component_summary`, `epn_ensemble_stats`)",
            ),
            VignetteEntry(
                14,
                "14_exact_cavity_and_message_passing",
                "Exact Individual Cavity Marginalization & Network Message Passing",
                "Pathwise SIR cavity identity (`network_sir_cavity_exact`), unbiased randomized-index cavity score gradients (`randomized_cavity_gradient`), Karrer–Newman / Wilkinson–Sharkey dynamic message passing (`network_sir_message_passing`) on trees vs. loops, clamping vs. node-removal caveats",
            ),
        ],
    ),
    VignettePart(
        "Part IV",
        "Converters, Deterministic/QMC Approximations & Asymptotic Limits",
        "Ecosystem converters, deterministic and randomized-QMC Sellke trajectories, Laplace susceptibility calculus, and exact non-Markovian Volterra FLLN/FCLT limits.",
        [
            VignetteEntry(
                15,
                "15_problem_converters",
                "Problem Converters & Ecosystem Interoperability",
                "`convertible_types`, `ConversionReport`, `can_convert`, `JumpProblem` (`JumpProcesses.jl`), exact Erlang linear-chain expansion (`expand_erlang = true`), `ODEProblem`, `SDEProblem`, `O(1)`-in-`N` `DiscreteProblem` & `SellkeChainBinomial`, coupled `ContinuousFlow` & `to_pdmp_problem`",
            ),
            VignetteEntry(
                16,
                "16_deterministic_and_qmc_sellke",
                "Truly Deterministic & Quasi-Monte Carlo Sellke Trajectories",
                "`DeterministicSellke` (`:harmonic`, `:midpoint`, `:median` thresholds), van der Corput `:stratified` vs. `:mean` sojourns, `continuum_sellke`, finite-`N` convergence, deterministic `@interventions`, Cranley–Patterson randomized Halton `qmc_ensemble`",
            ),
            VignetteEntry(
                17,
                "17_laplace_transform_frailty_and_renewal",
                "Laplace-Transform Susceptibility, Frailty, Network PGFs & Renewal Calculus",
                "`AbstractSusceptibilityMap` (`GammaFrailty`, `InverseGaussianFrailty`, `TweedieFrailty`, `AllOrNothingVaccine`, `LeakyVaccine`, `DegreePGF` & `excess_degree_pgf`, `BivariateTraitLaplace`, `MultiHitThreshold`), Bernstein `diagnose_frailty_vs_multihit`, `herd_immunity_threshold`, `laplace_final_size`, `laplace_final_size_by_scale`, `laplace_sellke_ode`, `laplace_renewal_trajectory`, `dwell_laplace`, `branching_extinction_prob`, `euler_lotka_r`",
            ),
            VignetteEntry(
                18,
                "18_volterra_flln_fclt_limits",
                "Non-Markovian Fluid & Diffusion Limits: Volterra FLLN & Stochastic Volterra FCLT",
                "Exact multi-compartment renewal FLLN (`to_volterra_flln`, `can_convert_volterra`) for branching/non-exponential/`@infectivity` models without Erlang approximation, Gaussian SVIE FCLT fluctuation bands (`to_volterra_fclt`)",
            ),
        ],
    ),
    VignettePart(
        "Part V",
        "Coupling, Sensitivity, Gradients & Rare Events",
        "Common random numbers, split coupling, epistemic–aleatoric Sobol' sensitivity, prospective/retrospective counterfactuals, unbiased expectation gradients, and Rao–Blackwellized rare-event importance sampling.",
        [
            VignetteEntry(
                19,
                "19_coupling_and_inference",
                "Philox4x64 Coupling, Counterfactuals & Bayesian Inference",
                "Keyed `SellkeNoise`, pathwise Level-1/Level-2 identity, monotone counterfactuals, `EnsembleProblem`, exact `beta_interval`, Rao–Blackwellised `rao_blackwell_posterior`",
            ),
            VignetteEntry(
                20,
                "20_coupling_strategies_and_split_coupling",
                "Coupling Strategies: Order-Statistic, Individual & Anderson Split Coupling",
                "Head-to-head benchmark (`compare_couplings`, `simulate_split_coupled`) of `:independent`, `:order_stat`, `:individual`, and Anderson (2012) `:split` couplings across monotone interventions, `StatePulse` vaccination, and non-monotone seasonal rebounds",
            ),
            VignetteEntry(
                21,
                "21_global_sensitivity_and_coupled_counterfactuals",
                "Epistemic–Aleatoric Global Sensitivity Analysis & Coupled Counterfactuals",
                "Zero-allocation `SplitSellkeNoise` (`mix_noise`, `SELLKE_LANE_GROUPS`), Pick-Freeze Janon/Jansen `sellke_sobol` across parameters & stochastic lanes, pure-aleatoric branching decomposition, prospective `compare_interventions`, residual-audited `InitialHistory`-conditioned `retrospective_counterfactual`",
            ),
            VignetteEntry(
                22,
                "22_differentiable_sellke_three_derivatives",
                "The Three Derivatives of a Stochastic Epidemic (Differentiable Sellke ABMs)",
                "Local fixed-tape event-time & saltation derivatives (`local_event_sensitivities`, `hybrid_saltation_sensitivity`), why naive discrete-count AD returns zero, expectation gradients (strictly unbiased `score_function_gradient` & `auxiliary_path_gradient` vs. `O(h²)`-biased `coupled_fd_gradient`) benchmarked against exact CTMC oracles",
            ),
            VignetteEntry(
                23,
                "23_rare_event_rao_blackwell_importance_sampling",
                "Rao–Blackwellized Rare-Event Sellke Importance Sampling",
                "Exact nonnegative log-space order-statistic DP (`rb_order_stat_logprob`, `rb_order_stat_prob`), joint Cramér–Chernoff saddlepoint Esscher dwell tilting (`rare_event_final_size` `:rb_esscher`, `:rb_plain`, `:stopping_is`, `:naive_mc`), exact 1-step `Dirac` evaluation, deep non-Markovian tail risk, `rare_event_exceedance_posterior`",
            ),
        ],
    ),
    VignettePart(
        "Part VI",
        "Diagnostics, Phylogenies & Bayesian Inference",
        "Transmission trees, phylogenetics, Sellke residual diagnostics, Dynamic Survival Analysis, and non-centered, centered, and interwoven (ASIS) Bayesian inference.",
        [
            VignetteEntry(
                24,
                "24_transmission_trees_and_diagnostics",
                "Transmission Trees, Diagnostics & Dynamic Survival Analysis",
                "Cause-conditioned `O(log I)` Fenwick `TransmissionTree`, `secondary_cases`, dated `to_newick` & `Phylodynamics.jl` bridge, right-censored `sellke_residuals`, exact CTMC `loglikelihood_jump_path`, mean-field `Experimental.DSASpec` (`dsa_survival_curve`, `dsa_loglikelihood`)",
            ),
            VignetteEntry(
                25,
                "25_noncentered_sellke_inference",
                "Non-Centered Sellke Bayesian Inference from Partially Observed Outbreaks",
                "Injective `GaussianSellkeNoise` with lane census, tuning-free Elliptical Slice Sampling (`ncp_elliptical_slice`), adaptively tempered SMC with consistent log marginal likelihood (`ncp_smc`), direct `observe(...)` integration, Bayesian model comparison on delayed non-Markovian incidence",
            ),
            VignetteEntry(
                26,
                "26_centered_ncp_and_asis_inference",
                "Centered vs. Non-Centered vs. Interwoven (ASIS) Inference Under Weak vs. Tight Surveillance Data",
                "Mixing crossover between `ncp_elliptical_slice`, `centered_da_mcmc` (exact path likelihood + inverse-Sellke threshold reconstruction), and Yu–Meng (2011) `asis_sellke_mcmc` under weak/noisy vs. tight/high-precision surveillance data",
            ),
        ],
    ),
    VignettePart(
        "Part VII",
        "Discrete-Time Sellke",
        "Exact discrete-time Sellke and Reed–Frost simulation, exact DTMC sensitivity oracles, weak derivatives, empirical-process bounds, and native discrete episode MCMC.",
        [
            VignetteEntry(
                27,
                "27_discrete_time_sellke",
                "Discrete-Time Sellke Simulation",
                "`SellkeDiscrete`, `reed_frost_rate`, `:exp_survival` & `:probability` Reed–Frost modes, continuous-vs-discrete coupling, discrete renewal, open demography, discrete networks & households",
                "1–2, 4, 12",
            ),
            VignetteEntry(
                28,
                "28_discrete_oracles_gradients_and_fluctuations",
                "Discrete-Time Sellke Oracles, Weak Derivatives, Empirical-Process Bounds & Episode MCMC",
                "Exact DTMC transition-matrix & sensitivity oracle (`build_discrete_sir_oracle`, `discrete_oracle_propagate`), single-episode boundary & Binomial local weak-derivative gradients (`discrete_boundary_gradient`, `discrete_score_gradient`, `discrete_weak_derivative_gradient`), mutually exclusive competing exits (`discrete_competing_exit`), Massart (1990) DKW band (`discrete_dkw_band`), discrete fluctuation covariance (`discrete_fluctuation_covariance`), discrete network cavity, native discrete episode pCN MCMC (`discrete_episode_mcmc`)",
                "3, 22, 25, 27",
            ),
        ],
    ),
    VignettePart(
        "Part VIII",
        "Applied Case Studies",
        "End-to-end continuous-time operational outbreak modeling combining non-Markovian natural history, structured congregate contact layers, reactive interventions, and imperfect surveillance.",
        [
            VignetteEntry(
                29,
                "29_mass_asymptomatic_testing_and_control",
                "State-Triggered & Mass Asymptomatic Testing Control in Structured Settings",
                "Non-Markovian presymptomatic/asymptomatic facility outbreaks (`@branch`), scheduled vs. state-triggered mass testing & isolation (`@interventions`), frequency vs. sensitivity vs. turnaround delay, `MultiLayer` nested cell-and-wing cohorting, imperfect `PrevalenceSurvey` screening",
                "4, 6–7, 12, 21",
            ),
            VignetteEntry(
                30,
                "30_marked_populations_and_remaster_lineages",
                "Marked Population Processes & ReMASTER-Style Lineage Syntax",
                "ReMASTER-style `:tag` & `:(p1, p2)` parent–child lineage rules in `@sellke_network` and `Sellke.Experimental.@marked_rules`, multi-catalyst `TransmissionTree` disambiguation, `stratify` lineage lifting, `MarkedPopulationProblem` (`MarkedHeapSolver` vs. `MarkedScanSolver`, `QuadraticRampHazard`), lineage-keyed coupling (`LineageKey`), clonal ultrametric `to_newick` & biparental `pedigree_summary`",
                "4, 6, 24",
            ),
        ],
    ),
    VignettePart(
        "Part IX",
        "Discrete-Time Control, Decision Oracles & State-Probability Solvers",
        "Action-indexed exact DTMC oracles, multi-day epoch composition, incidence-augmented kernels, Bellman transition-reward moments, Catalyst staged discrete model moments, scheduled parameter/channel control on structured discrete populations with exact household transmission trees, and experimental individual state-probability closures, cutset message passing, and exact RBPF surveillance.",
        [
            VignetteEntry(
                31,
                "31_discrete_oracles_rewards_and_moments",
                "Action-Indexed Discrete Oracles, Transition-Reward Moments & Staged Model Fluctuations",
                "`ActionIndexedDiscreteOracle`, `compose_epoch_kernel`, `AugmentedDiscreteOracle` (`:step` & `:epoch` + `reset_epoch_incidence`), cancellation-free Sobel DP `discrete_transition_reward_moments` & `discrete_transition_reward_covariance`, `discrete_path_reward_moments`, Catalyst `discrete_model_moments` (staged SEIRD & score-variance decomposition), integration with `start_discrete`/`fork_state` & `allocate_first_reports`",
                "27, 28",
            ),
            VignetteEntry(
                32,
                "32_structured_discrete_control_and_households",
                "Structured Discrete-Time Control, Channel Interventions & Household Transmission Trees",
                "`structured_discrete_capabilities`, scheduled `ScheduledIntervention` / `@interventions` & channel-specific `ContactIntervention` (`edge_scale`, `β_global`, `β_local`, `layer_scales`) across `NetworkContact`, `SpatialKernel`, `MultiLayer`, and `Households`, exact cause-conditioned `Households` `TransmissionTree`, `episode_capabilities`/`each_episode`, and keyed `mark_first_report` surveillance",
                "6, 12, 27, 31",
            ),
            VignetteEntry(
                33,
                "33_state_probabilities_sharkey_cutset_rbpf",
                "Individual State-Probability Solvers, Cutset Message Passing & Exact RBPF",
                "`Sellke.Experimental`: Sharkey (2008) `sharkey_node_ode` / `sharkey_pair_ode` (with Kirkwood `triangle_closure` & `valid_simplex`), `sharkey_discrete_dmp`, `sharkey_bias_audit` / `sharkey_ct_bias_audit`, sparse `ForwardSIR` / `CTForwardSIR`, exact ancestral-cutset `find_ancestral_cutset` & `cutset_dmp_estimate` (`:forward` & `:state`), exact individual-surveillance `rbpf_filter` & multi-stage `rbpf_seir_filter` vs. `exact_discrete_hmm_filter`, exact `rbpf_pmmh_sir` & Crank–Nicolson `correlated_rbpf_pmmh_sir`, closed-loop `OnlineRBPFSurveillance` / `simulate_adaptive_testing`, and `OnlineSMC2Surveillance` with BALD `param_info_gain`",
                "3, 14, 27, 28",
            ),
            VignetteEntry(
                34,
                "34_compositional_dual_trajectories",
                "Compositional Dual Trajectories: True States, Stateful Surveillance & Closed-Loop Control",
                "`Sellke.Experimental`: three-machine open wiring (`AbstractEpidemicMachine`, `AbstractObservationChannel`, `AbstractBeliefController`, `DualTrajectory`, `run_dual_trajectory`), exact event-ledger `SellkeDiscreteMachine` (bit-for-bit core replay & SIRS waning incidence), keyed CRN `compare_surveillance_counterfactuals`, synchronous parallel `LocalSIRPop` / `CoupledPopulationsMachine`, `DelayedCaseChannel`, `IndividualTestingChannel` (lab turnaround delay), `ObservedThresholdController`, `DelayedTriageController`, `RBPFTestIsolateController`, and `SMC2TestIsolateController`",
                "6, 21, 27, 33",
            ),
            VignetteEntry(
                35,
                "35_lag_aware_rbpf_smc2_surveillance",
                "Lag-Aware RBPF & Online SMC² Under Delayed, Corrupted Surveillance Streams",
                "`Sellke.Experimental`: exact fixed-lag `LagAwareRBPF` & zero-reweight-bias `LagAwareSMC2` (`commit_finalized!`), stochastic turnaround `delay_weights` & MCAR `drop_prob` in `IndividualTestingChannel` (`max_turnaround_delay`), non-retroactive causal isolation replay, `exclude_pending` lab-queue deduplication, and `:posterior_threshold` vs. `:positive_on_release` closed-loop surveillance counterfactuals",
                "33, 34",
            ),
        ],
    ),
]

const MATURITY_TABLE = """
## Scope & Feature Maturity

| Capability | Vignettes | Scope / Guarantees |
|---|---|---|
| Core continuous & discrete Sellke engines (`SellkeOrderStat`, `SellkeIndividual`, `SellkeHybrid`, `SellkeRTC`, `SellkeNetwork`, `SellkeDiscrete`, `SellkeChainBinomial`) | 1–2, 4–12, 15, 27, 29, 32 | Production core; validated against exact CTMC/DTMC oracles (`03`, `28`, `31`) |
| Exact small-population CTMC/DTMC, Ball (1986) & action-indexed reward oracles | 3, 28, 31 | Exact finite-state reference benchmarks (`BigFloat` support for Ball final size; Sobel DP & path-enumeration verification) |
| Continuous waning (`SellkeWaning`), low-rank mixing (`LowRankContact`, `build_epn`), Volterra FLLN/FCLT | 9, 13, 18 | Validated individual-based solvers and mean-field/Gaussian scaling limits on their documented model classes (acyclic DAGs for FCLT; finite-step `dt`/`dt_max` numerical discretization) |
| Coupling, Sobol' GSA, expectation gradients, cavity, rare-event IS | 14, 19–23 | Unbiased score (autonomous Markov), auxiliary-path, cavity, and RB-IS estimators plus `O(h²)`-biased coupled FD and non-Markov FD score on supported model families; see each vignette for scope guards |
| Non-centered, centered & ASIS Sellke MCMC / SMC | 25, 26, 28 | Research-grade inference workflows; `centered_da_mcmc` & `asis_sellke_mcmc` target single-driven-class closed Markovian models (`SellkeOrderStat`), while `ncp_elliptical_slice`, `ncp_smc` & `discrete_episode_mcmc` target closed homogeneous models mapped onto threshold, dwell & branch lanes (with strict runtime lane enforcement) |
| `Sellke.Experimental` (`LowRankMixing`, `DSASpec`, `MarkedPopulationProblem`, `@marked_rules`, Sharkey closures, `ForwardSIR`/`CTForwardSIR`, `cutset_dmp_estimate`, `rbpf_filter`, `DualTrajectory` / `LagAwareRBPF` / `LagAwareSMC2`) | 13, 24, 30, 33, 34, 35 | Prototype, mean-field, continuous-mark, individual state-probability, and compositional/lag-aware dual-trajectory modules (clearly namespaced under `Sellke.Experimental`) |

## Which Engine or Method Should I Use?

- **Well-mixed counts only, autonomous (Markovian or non-exponential):** `SellkeOrderStat()` (or `SellkeAuto()`; Vignettes 1–2, 4).
- **Exact time-free final size on Level-1 models:** `final_size(prob)` (Vignettes 1–2, 5).
- **Labelled individuals, heterogeneity, `[threshold]`, or transmission trees:** `SellkeIndividual()` (Vignettes 5, 24).
- **Time-varying hazards, `@flow` PDMPs, `@infectivity` kernels, or `@interventions`:** `SellkeHybrid()` (Vignettes 6–7, 10–11, 29).
- **Continuous waning immunity `@susceptibility`:** `SellkeWaning()` (Vignette 9).
- **Graphs, households, multi-layer, spatial, or rank-R mixing:** `SellkeNetwork(...)` or `simulate_lowrank(...)` (Vignettes 12–13).
- **Discrete-time / Reed–Frost models:** `SellkeDiscrete()` or `SellkeChainBinomial()` (Vignettes 15, 27–28).
- **Large-`N` deterministic/Gaussian limits:** `to_volterra_flln` / `to_volterra_fclt`, `laplace_sellke_ode`, `DeterministicSellke`, or `qmc_ensemble` (Vignettes 16–18).
"""

function validate_manifest(vignettes_dir::AbstractString)
    all_entries = [e for p in VIGNETTE_PARTS for e in p.entries]
    expected_nums = collect(1:length(all_entries))
    actual_nums = [e.num for e in all_entries]
    actual_nums == expected_nums || error("Vignette numbering gap/mismatch: $(actual_nums)")

    expected_files = Set(e.stem * ".qmd" for e in all_entries)
    disk_files = Set(filter(f -> occursin(r"^\d\d_.*\.qmd$", f), readdir(vignettes_dir)))

    missing_files = setdiff(expected_files, disk_files)
    extra_files = setdiff(disk_files, expected_files)
    isempty(missing_files) || error("Manifest references missing .qmd files: $(sort!(collect(missing_files)))")
    isempty(extra_files) || error("Unlisted numbered .qmd files in vignettes/: $(sort!(collect(extra_files)))")
    return length(all_entries)
end

function render_tables(; link_prefix::AbstractString, link_ext::AbstractString)
    io = IOBuffer()
    for part in VIGNETTE_PARTS
        println(io, "### $(part.numeral): $(part.name)\n")
        println(io, "$(part.summary)\n")
        println(io, "| # | Vignette | Core Capabilities Covered |")
        println(io, "|--:|---|---|")
        for e in part.entries
            href = "$(link_prefix)$(e.stem)$(link_ext)"
            pr_str = isempty(e.prereqs) ? "" : " *(Builds on: $(e.prereqs))*"
            println(io, "| $(e.num) | [$(e.title)]($(href))$(pr_str) | $(e.capabilities) |")
        end
        println(io)
    end
    return String(take!(io))
end

function generate_all()
    vignettes_dir = @__DIR__
    repo_root = normpath(joinpath(vignettes_dir, ".."))
    n = validate_manifest(vignettes_dir)

    index_qmd = """
    ---
    title: "Sellke.jl Vignettes"
    subtitle: "A 9-Part Curriculum from Stochastic SIR Basics to Non-Markovian Inference, Networks, Discrete-Time Control, and Applied Outbreak Modeling"
    ---

    Welcome to the **Sellke.jl** vignette series ($(n) executable Quarto `.qmd` notebooks using the Julia engine). The series is organized into nine thematic parts progressing from foundational simulation and exact oracle validation through non-Markovian dynamics, structured populations, asymptotic limits, coupling/differentiation, Bayesian inference, discrete-time Sellke theory, applied outbreak & evolutionary modeling, and discrete-time control & decision oracles.

    ## Curriculum

    $(render_tables(; link_prefix = "", link_ext = ".qmd"))
    $(MATURITY_TABLE)
    ## Rendering Locally

    ```bash
    cd vignettes
    julia --project=. -e 'using Pkg; Pkg.develop(path=".."); Pkg.instantiate()'
    quarto render
    ```
    """

    docs_md = """
    # Vignettes

    The vignettes are $(n) executable Quarto documents (Julia engine) in the `vignettes/` directory of the repository, organized into nine parts. They are rendered by the Documentation workflow and bundled into this site; the links below open the rendered HTML pages. To render them locally:

    ```sh
    cd vignettes
    julia --project=. -e 'using Pkg; Pkg.develop(path=".."); Pkg.instantiate()'
    quarto render
    ```

    $(render_tables(; link_prefix = "vignettes/", link_ext = ".html"))
    $(MATURITY_TABLE)
    """

    write(joinpath(vignettes_dir, "index.qmd"), index_qmd)
    write(joinpath(repo_root, "docs", "src", "vignettes.md"), docs_md)
    println("Manifest validated ($(n) vignettes across $(length(VIGNETTE_PARTS)) parts).")
    println("Wrote vignettes/index.qmd and docs/src/vignettes.md.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    generate_all()
end
