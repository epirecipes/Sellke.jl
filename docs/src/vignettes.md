# Vignettes

The vignettes are executable Quarto documents (Julia engine) in the `vignettes/` directory of the repository. They are rendered by the Documentation workflow and bundled into this site; the links below open the rendered HTML pages. To render them locally:

```sh
cd vignettes
julia --project=. -e 'using Pkg; Pkg.develop(path=".."); Pkg.instantiate()'
quarto render
```

| # | Vignette | Core Capabilities Covered |
|:-- |:--- |:--- |
| 1 | [The SIR Model & Sellke Basics](vignettes/01_sir_basics.html) | `Catalyst.@reaction_network`, `SellkeProblem`, `SellkeAuto`, `final_size`, `SellkeIndividual`, `saveat`, `sol(t)`, symbolic indexing |
| 2 | [Structural Classification & Engine Selection](vignettes/02_classification_and_engines.html) | `classify` / `analyze_sellke`, `CompilationReport`, Level-1 vs. Level-2 vs. `SellkeRTC`, equivalence contracts (`:counts`, `:labelled`, `:coupled`), `SellkeOrderStat` scaling |
| 3 | [Non-Exponential Passage Times & `@sellke_network`](vignettes/03_non_exponential_dsl.html) | `@sellke_network` (`~ Gamma`, `~ Weibull`, `~ LogNormal`, `~ Dirac`), `@branch` vs. `CompetingRisks`, zero-macro `[misc = (dwell = ...)]`, Markovian surrogates |
| 4 | [Initial Conditions, Multi-Type Mixing & Heterogeneity](vignettes/04_initial_conditions_and_heterogeneity.html) | `:fresh`, `GrowthAge(r)` (Euler–Lotka), `:equilibrium`, `InitialHistory`, `AgeDensity`, WAIFW multi-type models, individual `[susceptibility]` & `[infectivity]` |
| 5 | [Waning Immunity, Demography & Environmental Shedding](vignettes/05_waning_demography_and_shedding.html) | SIRS re-entry, births/deaths, saturating incidence, periodic rebasing, proved shed-species Level-1 extension (`allow_shed_species = true`) |
| 6 | [Philox4x64 Coupling, Counterfactuals & Bayesian Inference](vignettes/06_coupling_and_inference.html) | Keyed `SellkeNoise`, pathwise Level-1/Level-2 identity, monotone counterfactuals, `EnsembleProblem`, exact `beta_interval`, `rao_blackwell_posterior` |
| 7 | [Transmission Trees, Phylogenies & Diagnostics](vignettes/07_transmission_trees_and_diagnostics.html) | Cause-conditioned Fenwick `TransmissionTree`, `secondary_cases`, `to_newick` & `Phylodynamics.jl` bridge, right-censored `sellke_residuals`, CTMC `loglikelihood_jump_path` |
| 8 | [Continuous Hazards, Interventions, Renewal & PDMPs](vignettes/08_continuous_hazards_and_pdmp.html) | Seasonal forcing, `ScheduledIntervention`, `@infectivity` kernels, `ContinuousFlow` PDMPs, `CalendarTimeInversion`, `AnalyticInversion`, `QuadratureInversion` (`QuadGK`), `CHVInversion`, `ThinningInversion` |
| 9 | [Structured Populations: Networks, Households & Space](vignettes/09_networks_and_households.html) | `SellkeNetwork`, `NetworkContact` (`Graphs.jl`), two-level `Households`, `MultiLayer`, `SpatialKernel`, network transmission trees |
| 10 | [Experimental Research Modules](vignettes/10_experimental_extensions.html) | `Sellke.Experimental`: rank-$R$ `LowRankMixing` geometric clocks and mean-field Dynamic Survival Analysis (`DSASpec`, `dsa_survival_curve`, `dsa_loglikelihood`) |
| 11 | [Discrete-Time Sellke Simulation](vignettes/11_discrete_time_sellke.html) | `SellkeDiscrete`, `reed_frost_rate`, `:exp_survival` & `:probability` Reed–Frost modes, continuous-vs-discrete coupling, discrete renewal, open demography, discrete networks & households |
| 12 | [Problem Converters & Ecosystem Interoperability](vignettes/12_problem_converters.html) | `convertible_types`, `ConversionReport`, `can_convert`, `JumpProblem` (`JumpProcesses.jl`), exact Erlang linear-chain expansion (`expand_erlang = true`), `ODEProblem`, `SDEProblem`, $O(1)$-in-$N$ `DiscreteProblem` & `SellkeChainBinomial`, coupled `ContinuousFlow` & `to_pdmp_problem` |
| 13 | [Competing-Clock Extensions & Stochastic Nisbet–Gurney Models](vignettes/13_stochastic_ng_and_clocks.html) | `gamma_mean_cv`/`weibull_mean_sd`/`lognormal_mean_sd`, enabling-time `~ Dist(t)` dwells, mid-flight quantile-carry `ScheduledIntervention`, differentiable non-Markovian `loglikelihood_sellke_path`, generalized driven `[threshold = Dist]` clocks, Nicholson's Blowflies, Larval Competition, and DDE-free Damselfly (`CalendarTimeInversion` & `CHVInversion`) |
| 14 | [High-Level DSL, Composable Interventions, Stratification & Observation Models](vignettes/14_dsl_interventions_stratification_observations.html) | `@for` indexed loops, `@flow` continuous states, `(rate, ~ Dist)` physiological delays, `[bounds]` & `@observables`, categorical `@interventions` (`scale_param`, `set_param`, `transfer_pop`, `pulse_pop`, conflict checking), programmatic `stratify` & `lift_interventions`, and declarative observation models (`BinomialReporting`, `PoissonReporting`, `NegativeBinomialReporting`, `PrevalenceSurvey`, `DelayedReporting`, AD-safe `observation_loglikelihood`) |
| 15 | [Deterministic Sellke, Laplace-Transform Frailty, Rare-Event RB & Global Sensitivity](vignettes/15_deterministic_laplace_rare_events_gsa.html) | `DeterministicSellke`, `continuum_sellke`, `qmc_ensemble`, Laplace-transform susceptibility/frailty/vaccine/PGF/multi-hit/bivariate maps & Bernstein diagnostics, Rao–Blackwellized rare-event IS (`rb_order_stat_logprob`, `rare_event_final_size`, `rare_event_exceedance_posterior`), per-lane Philox `sellke_sobol`, prospective `compare_interventions`, and `retrospective_counterfactual` |
