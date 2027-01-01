# Sellke.jl

**One integrated computational framework for stochastic epidemic modeling in Julia**—built on **Catalyst.jl** and **SciMLBase.jl** using the Sellke construction and its modern extensions.

Most epidemic modeling projects end up split across incompatible scripts: one simulator for stochastic runs, another ODE or renewal solver for large populations, ad-hoc glue code for interventions and noisy surveillance, and a completely separate codebase for Bayesian inference or real-time control. **Sellke.jl** lets you **write your epidemic model once** and reuse that exact specification across every stage of an analysis—without rewriting equations or silently breaking assumptions.

## What You Can Do With One Model

- **Write realistic models concisely (`@sellke_network`):** A strict superset of `Catalyst.@reaction_network` with Gamma, Weibull, LogNormal, fixed, or time-dependent waiting times (`~ Dist`, `~ Dist(t)`), explicit outcome branching (`@branch`), age/group loops (`@for`) and programmatic stratification (`stratify`), individual susceptibility and infectivity variation, continuous waning immunity (`@susceptibility`), viral-load curves (`@infectivity`), coupled continuous ODE variables (`@flow`), scheduled or state-triggered interventions (`@interventions`), ReMASTER-style parent–child lineage syntax, and noisy delayed surveillance models (`observe`, AD-safe `observation_loglikelihood`). Standard Catalyst models also work directly via `[misc = (dwell = ...)]`.
- **Automatic solver selection & exact verification:** `SellkeAuto()` inspects your model (`explain(prob)`) and picks the fastest exact solver—from time-free exact final sizes (`final_size`), large-population count solvers (`SellkeOrderStat`, scaling to $N = 10^7+$), and individual-tracking solvers (`SellkeIndividual`), to time-varying/coupled-ODE hybrid solvers (`SellkeHybrid`), continuous waning (`SellkeWaning`), contact networks/households/spatial kernels/low-rank dense matrices (`SellkeNetwork`, `simulate_lowrank`), and exact discrete-time or Reed–Frost outbreaks (`SellkeDiscrete`). Small-population exact CTMC, DTMC, Ball (1986) final-size, and Bellman policy-loss checks let you verify every simulator directly against exact probability distributions.
- **Deterministic limits & SciML interoperability without rewriting:** Derive exact large-population mean curves and Gaussian fluctuation bands for non-exponential models (`to_volterra_flln`, `to_volterra_fclt`), compute herd immunity and vaccine impact via Laplace transforms (`laplace_final_size`, `laplace_sellke_ode`), eliminate simulation noise with deterministic or quasi-Monte Carlo Sellke trajectories (`DeterministicSellke`, `qmc_ensemble`), or inspect and convert safely (`convertible_types(prob)`) to `JumpProblem` (`JumpProcesses.jl`), `ODEProblem`, `SDEProblem`, `DiscreteProblem` (`SellkeChainBinomial`), and `PDMPProblem`.
- **Paired counterfactuals, causal attribution, sensitivity, gradients & rare events:** Keyed Philox4x64 random numbers (`SellkeNoise`) make ensembles thread-invariant and turn any `SellkeProblem` into a Structural Causal Model—letting you compare interventions on identical simulated outbreaks (`compare_interventions`, split coupling), abduct latent worlds from observed final sizes or noisy time series to answer retrospective *"what if we had acted earlier?"* counterfactuals (`abduct_final_size`, `abduct_timeseries`, `counterfactual_replay`), separate direct vaccine protection from herd-immunity spillover (`decompose_direct_indirect`), audit Probabilities of Causation against Fréchet–Hoeffding / Tian–Pearl bounds (`causal_coupling_audit`), separate parameter uncertainty from intrinsic outbreak randomness (`sellke_sobol`), compute unbiased parameter gradients (`score_function_gradient`, `auxiliary_path_gradient`, `discrete_weak_derivative_gradient`), and estimate ultra-rare spillover or tail probabilities down to $10^{-10}$ in seconds (`rare_event_final_size`).
- **Transmission trees, Bayesian inference & real-time closed-loop surveillance:** Record who-infected-whom transmission trees without perturbing simulations (`to_newick`, `Phylodynamics.jl`), check model fit with right-censored residuals (`sellke_residuals`), and fit stochastic non-exponential models directly to noisy, delayed case counts (`rao_blackwell_posterior`, `ncp_elliptical_slice`, `ncp_smc`, `centered_da_mcmc`, `asis_sellke_mcmc`, `discrete_episode_mcmc`). On contact networks, bridge fast individual infection-probability closures (Sharkey ODEs and ancestral-cutset message passing) with exact network particle filtering (`rbpf_filter`, `LagAwareRBPF`, `LagAwareSMC2`) and modular coupled true-vs-observed surveillance trajectories (`DualTrajectory`) that handle delayed, out-of-order, or missing lab tests.

## Quick Start

Write an SEIR model with realistic Gamma latent and Weibull infectious periods once, then run exact final-size calculation, full individual simulation with a transmission tree, and exact Bayesian inference on the same model:

```julia
using Catalyst, Distributions, Sellke

# 1. Define the non-exponential SEIR model once
seir = @sellke_network begin
    @parameters β σ k_E α_I λ_I N
    β / N, S + I --> E + I
    ~ Gamma(k_E, 1 / (k_E * σ)), E --> I
    ~ Weibull(α_I, λ_I), I --> R
end

u0 = [:S => 95, :E => 0, :I => 5, :R => 0]
p  = [:β => 0.5, :σ => 0.3, :k_E => 3.0, :α_I => 2.0, :λ_I => 4.0, :N => 100.0]

# 2. Exact time-free final size (no need to simulate event times)
noise = SellkeNoise(42, 1)
fs = final_size(seir, u0, p; noise = noise)

# 3. Pathwise-identical full outbreak trajectory + transmission tree
prob = SellkeProblem(seir, u0, (0.0, Inf), p; noise = noise, equivalence = :coupled)
sol  = solve(prob, SellkeIndividual(); save_transmission_tree = true)
nwk  = to_newick(sol.transmission_tree)

# 4. Exact Bayesian posterior on β from an observed final size (zero ABC tolerance error)
rb = rao_blackwell_posterior(seir, u0, p, fs.total_infected, Uniform(0.05, 1.5), 2_000)
```

## Technical Guarantees & Ecosystem Integration

- **Exactness & guardrails:** `@sellke_network` lowers to a genuine `Catalyst.ReactionSystem` whose rates form a moment-and-routing-matched Markovian surrogate (preserving exact $R_0$ and deterministic final size for single-exit and `@branch` compartments without external competing exits under constant within-compartment infectivity and closed homogeneous mixing). Converters (`convertible_types(prob)`) enforce strict semantic checks before exporting to `JumpProcesses.jl`, `ODEProblem`, `SDEProblem`, or `DiscreteProblem`, with explicit opt-in for exact Erlang stage expansion (`expand_erlang = true`) or Markov surrogates.
- **Reproducible keyed randomness:** Every native solver consumes a zero-allocation 384-bit Philox4x64 random stream (`SellkeNoise`, verified bit-for-bit against Random123 test vectors) with tail-safe quantile inversion, enabling exact solver-to-solver coupling and thread-invariant `EnsembleProblem` runs.
- **SciML & Julia ecosystem bridges:** Integrates cleanly with `SciMLBase` (`SellkeProblem`, `solve`, `remake`, `EnsembleProblem`), `SymbolicIndexingInterface` (`sol[:S]`, `sol[[:S, :I]]`), `RecipesBase`, and weak-dependency extensions for `JumpProcesses.jl`, `Graphs.jl`, `QuadGK.jl`, `OrdinaryDiffEqCore.jl`, `Phylodynamics.jl`, `ReproductiveNumbers.jl`, and `PiecewiseDeterministicMarkovProcesses.jl`.

## Vignettes (37 Executable Quarto Notebooks)

A **37-vignette, 9-part** executable Quarto curriculum (`vignettes/01_sir_basics.qmd` through `vignettes/37_differentiable_bayesian_inference.qmd`) walks step by step through the entire framework:

- **Part I (01–06):** Foundations, automatic solver selection, exact small-population checks, realistic non-exponential waiting times, heterogeneity, interventions, stratification & surveillance reporting.
- **Part II (07–11):** Time-dependent waiting times, mid-flight treatments, waning immunity, demography, environmental shedding, continuous waning & immune boosting, time-varying hazards, coupled ODEs & ecological resilience.
- **Part III (12–14):** Contact networks, households, multi-layer workplaces, spatial kernels, fast low-rank dense matrices, correlated traits, percolation graphs, exact cavities & message passing.
- **Part IV (15–18):** Converting to other SciML solvers (`JumpProcesses`, ODEs, SDEs), deterministic & quasi-Monte Carlo outbreak curves, Laplace-transform susceptibility & vaccine calculus, and large-population Volterra mean curves & fluctuation bands.
- **Part V (19–23):** Keyed random numbers, paired policy counterfactuals, coupling strategies, global sensitivity analysis, unbiased parameter gradients & rare-event probabilities down to $10^{-10}$.
- **Part VI (24–26):** Transmission trees, goodness-of-fit diagnostics, survival likelihoods & Bayesian inference from noisy, delayed case counts (non-centered, centered, and interwoven MCMC / SMC).
- **Part VII (27–28):** Discrete-time and Reed–Frost epidemics from the same model, exact discrete checks, unbiased discrete gradients, finite-sample bounds & discrete MCMC.
- **Part VIII (29–30):** Applied facility mass-testing & reactive control workflows, and individual lineages, continuous traits & pedigrees.
- **Part IX (31–37):** Exact discrete decision oracles & policy losses, targeted interventions on discrete networks and households, individual infection-probability closures & network particle filtering, coupled true-vs-observed surveillance trajectories, real-time Bayesian surveillance under delayed and dropped lab tests, retrospective Rung-3 counterfactual replay & direct vs. herd-immunity decomposition, and gradient-based Bayesian inference (TM-NUTS, Rényi-Saltation gradients, zero-background-hazard network VI & Vehtari rank-normalized $\widehat{R}$).

See `vignettes/index.qmd` for the full curriculum table and solver guide. To render the vignettes locally:

```bash
cd vignettes
julia --project=. -e 'using Pkg; Pkg.develop(path=".."); Pkg.instantiate()'
quarto render
```

## Running Tests & Benchmarks

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=. -e 'using Pkg; Pkg.test(; test_args = ["../benchmark/benchmarks.jl"])'
julia --project=. -e 'using Pkg; Pkg.test(; test_args = ["../benchmark/sciml_comparison.jl"])'

# External reference benchmarks (isolated environments for PDMP.jl & DelaySSAToolkit.jl; instantiate once):
julia --project=benchmark/env_pdmp  -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmark/env_pdmp  benchmark/run_pdmp_ref.jl
julia --project=benchmark/env_delay -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmark/env_delay benchmark/run_delay_ref.jl
julia --project=. -e 'using Pkg; Pkg.test(; test_args = ["../benchmark/run_sellke_ref.jl"])'
```

## License

MIT License (c) Simon Frost.
