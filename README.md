# Sellke.jl

Stochastic epidemic simulation, exact coupling, and likelihood-free inference in Julia via the **Sellke construction** and its modern extensions (non-exponential passage times, multi-type populations, households/networks, continuous-hazard PDMPs & CHV, transmission trees, and Rao–Blackwellised inference), extending **Catalyst.jl** and integrating with **SciMLBase.jl**.

## Key Features

- **`@sellke_network` DSL extension of Catalyst.jl:** Strict superset of `Catalyst.@reaction_network` supporting multi-line `@parameters`/`@species` blocks (including numeric defaults, `[bounds = (lo, hi)]` validation, and parameters named `gamma`), compile-time `@for` indexed loops, `@description`, `@observables` indexing (`sol[:obs]`), declarative `@flow` continuous ODE states, `=>` (`only_use_rate`) arrows, non-exponential passage times (`~ Gamma`, `~ Weibull`, `~ LogNormal`, `~ Dirac`, mean/SD & mean/CV helpers `gamma_mean_cv`/`weibull_mean_sd`/`lognormal_mean_sd`, enabling-time-dependent `~ Dist(t)`, custom distributions), unified `(rate, ~ Dist)` / `[threshold = Dist]` physiological clocks, explicit branching-then-sojourn (`@branch`), species susceptibility/infectivity heterogeneity (`[susceptibility = ...]`, `[infectivity = ...]`), auxiliary counters (`[sellke_species = :counter]`), embedded `@interventions`, and age-of-infection kernels (`@infectivity`). Outputs a genuine `Catalyst.ReactionSystem` whose rates form a **moment-and-routing-matched Markovian surrogate** (preserving exact $R_0$ and deterministic final size for single-exit and `@branch` compartments without external competing exits, under constant within-compartment infectivity and closed homogeneous mixing—excluding age-dependent `@infectivity` kernels).
- **Composable interventions, programmatic stratification & observation models:** Categorical-style `@interventions` / `InterventionProgram` (`scale_param`, `set_param`, `add_param`, `cap_param`, `floor_param`, `transfer_pop`, `pulse_pop`, algebraic overlap conflict checking with `compose_interventions`, automatic baseline restoration, and `lift_interventions`), programmatic multi-stratum model lifting (`stratify`, `stratify_map`) preserving non-exponential metadata and `@branch` routing, and declarative surveillance observation models (`BinomialReporting`, `PoissonReporting`, `NegativeBinomialReporting`, `PrevalenceSurvey`, `DelayedReporting`, `observe`, and AD-safe `observation_loglikelihood`).
- **Zero-macro `[misc = (dwell = ...)]` tier:** Attach `:gamma`, `:weibull`, `:lognormal`, `:fixed`, or `:exponential` dwells directly on standard Catalyst `@reaction_network` models.
- **Two-pass structural & parametric classifier (`classify` / `analyze_sellke` / `explain`):** Symbolically certifies Level-1 final-size eligibility (`L1.0`–`L1.7`), conservation-law normalizers, zero-pruning with `remake` revalidation (supporting partial parameter updates like `remake(prob; p = [:β => 0.8])`), proved shed-species extensions (`allow_shed_species = true`), non-downgraded equivalence contracts (`:counts`, `:labelled`, `:coupled`), and one-call diagnostic reports via `explain(prob)`.
- **Seven exact simulation engines:**
  1. `SellkeFinalSize()` — time-free $O(Z)$ lazy Rényi least-closure final size, severity, closed-form `beta_interval`, and unbiased Rao–Blackwellised `rao_blackwell_posterior`.
  2. `SellkeIndividual()` — general well-mixed / multi-type trajectory engine with exact Level-1/Level-2 shared-noise replay, deterministic event-count rebasing, cause-conditioned Fenwick `TransmissionTree` (`to_newick`), and non-`:fresh` initial conditions (`GrowthAge(r)`, `:equilibrium`, `AgeDensity`, `InitialHistory`).
  3. `SellkeOrderStat()` — $O(1)$-threshold-memory `:counts`-contract engine scaling to $N = 10^7+$.
  4. `SellkeRTC()` — reference Anderson MNRM Random Time Change backend for general autonomous pure-jump Markov networks (`2X --> Y`, etc.).
  5. `SellkeHybrid(inv)` / `SellkeRenewal(inv)` — continuous-hazard / PDMP / Kermack–McKendrick renewal engine with `CalendarTimeInversion`, `AnalyticInversion`, Veltz (2015) `CHVInversion`, `ThinningInversion`, `QuadratureInversion`, `ContinuousFlow`, and `ScheduledIntervention`.
  6. `SellkeNetwork(contact)` — Bootsma & van Boven (2026) indexed min-heap engine for `NetworkContact` (`Graphs.jl`), `SpatialKernel`, `MultiLayer`, and exact two-level `Households`.
  7. `SellkeDiscrete(; dt, hazard_mode, contact)` — exact discrete-time Sellke engine (Reed–Frost / chain-binomial `:probability` mode and `:exp_survival` mode with guaranteed nonnegative populations $u(t) \ge 0$, discrete renewal, open demography, `ScheduledIntervention`, `TransmissionTree`, and structured networks/households).
- **Philox4x64 keyed quantile noise tape (`SellkeNoise`):** Zero-allocation 384-bit counter-based PRNG verified bit-for-bit against official Random123 KAT golden vectors with tail-safe `invlogccdf(d, -E)` dwell mapping.
- **Problem converters & compatibility inspection (`convertible_types`):** Inspect which faster external SciML/ecosystem problem types a `SellkeProblem` can be converted to (`convertible_types(prob)` / `can_convert(prob, Target)`), with strict semantic guardrails and optional exact Erlang linear-chain (`expand_erlang = true`, for continuous-time targets) or moment-matched surrogate lowering via explicit constructors: `JumpProblem(prob, alg)` + `solve(prob, SortingDirect())` (via `JumpProcesses.jl` weakdep extension), `ODEProblem(prob)` (mean-field fluid limit + optional `ContinuousFlow`), `SDEProblem(prob)` (chemical Langevin), `DiscreteProblem(prob; dt)` + thread-safe `SellkeChainBinomial()` ($O(1)$-in-$N$ vectorized chain-binomial / Reed–Frost; $O(\mathrm{dt})$ negative-binomial approximation under `expand_erlang = true`), and `to_pdmp_problem(prob)` (with `phantom_rate` regularization via `PiecewiseDeterministicMarkovProcesses.jl`).
- **Diagnostics & ecosystem bridges:** Right-censored `sellke_residuals`, exact CTMC `loglikelihood_jump_path`, differentiable non-Markovian individual-labelled `loglikelihood_sellke_path`, mid-flight quantile-carry `ScheduledIntervention(...; carry_autonomous = true)`, `SciMLBase` (`SellkeProblem`, `solve`, `remake`, zero-boilerplate `EnsembleProblem(prob)` with automatic Philox4x64 replicate advancement), `SymbolicIndexingInterface` (including multi-species indexing `sol[[:S, :I]]`), `RecipesBase`, and weak-dependency extensions for `JumpProcesses.jl`, `Graphs.jl`, `QuadGK.jl`, `OrdinaryDiffEqCore.jl`, `Phylodynamics.jl`, `ReproductiveNumbers.jl`, and `PiecewiseDeterministicMarkovProcesses.jl`.
- **Experimental research modules (`Sellke.Experimental`):** Explicitly namespaced low-rank separable geometric clocks (`LowRankMixing`, `lowrank_final_size`) and mean-field Dynamic Survival Analysis (`DSASpec`, `dsa_survival_curve`, `dsa_loglikelihood`).

## Vignettes (Quarto + Julia)

A 29-vignette, 8-part progressive executable Quarto curriculum (`vignettes/01_sir_basics.qmd` through `vignettes/29_mass_asymptomatic_testing_and_control.qmd`) walks from basic SIR modeling, non-exponential DSLs, heterogeneity, waning immunity, and hybrid PDMPs/CHV to structured networks & households, converters, deterministic/QMC & Laplace-Sellke theory, Volterra FLLN/FCLT scaling limits, coupling & global sensitivity, gradient estimation & cavity marginalization, rare-event importance sampling, transmission trees, non-centered Bayesian inference (`ncp_elliptical_slice`, `ncp_smc`, `centered_da_mcmc`, `asis_sellke_mcmc`), discrete-time Sellke theory & inference, and an applied congregate-facility mass asymptomatic testing & state-triggered control case study. See `vignettes/index.qmd` for the full curriculum and prerequisites. To render locally:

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

## Quick Start

```julia
using Catalyst, Distributions, Sellke

# Non-exponential SEIR via @sellke_network
seir = @sellke_network begin
    @parameters β σ k_E α_I λ_I N
    β / N, S + I --> E + I
    ~ Gamma(k_E, 1 / (k_E * σ)), E --> I
    ~ Weibull(α_I, λ_I), I --> R
end

u0 = [:S => 95, :E => 0, :I => 5, :R => 0]
p  = [:β => 0.5, :σ => 0.3, :k_E => 3.0, :α_I => 2.0, :λ_I => 4.0, :N => 100.0]

# 1. Exact O(Z) final size & severity
noise = SellkeNoise(42, 1)
fs = final_size(seir, u0, p; noise = noise)

# 2. Pathwise-identical individual trajectory + transmission tree
prob = SellkeProblem(seir, u0, (0.0, Inf), p; noise = noise, equivalence = :coupled)
sol  = solve(prob, SellkeIndividual(); save_transmission_tree = true)
nwk  = to_newick(sol.transmission_tree)

# 3. Exact Rao–Blackwellised Bayesian inference on β given observed final size z_obs
rb = rao_blackwell_posterior(seir, u0, p, fs.total_infected, Uniform(0.05, 1.5), 2_000)
```

## License

MIT License (c) Simon Frost.
