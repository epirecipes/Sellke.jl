# Sellke.jl Documentation

**Sellke.jl** implements the Sellke construction and its modern extensions for exact stochastic epidemic simulation, variance-reduced coupling, and likelihood-free Bayesian inference on top of **Catalyst.jl** and **SciMLBase.jl**.

## Overview Guides

1. [Non-Markovian Models, `@sellke_network` & Initial Conditions](vignette_nonmarkovian.md)
2. [Philox4x64 Coupling, `beta_interval`, Transmission Trees & Diagnostics](vignette_coupling_inference.md)
3. [Continuous-Hazard Hybrid/CHV Inversion & Structured Populations](vignette_networks_hybrid.md)

## Problem Converters & Target Inspection

When a model permits a faster non-Sellke representation (such as a well-mixed Markov CTMC via `JumpProcesses.jl`, an $O(1)$-in-$N$ chain-binomial `DiscreteProblem`, a mean-field `ODEProblem`, a chemical Langevin `SDEProblem`, or a `PDMPProblem`), inspect eligible targets with `convertible_types(prob)`:

```julia
rep = convertible_types(prob)          # displays exact, exact (Erlang), approximate & unsupported targets
jprob = JumpProblem(prob, SortingDirect(); expand_erlang = true)  # requires `using JumpProcesses`
dprob = DiscreteProblem(prob; dt = 1.0)                           # O(1)-in-N chain-binomial
sol_d = solve(dprob, SellkeChainBinomial())
oprob = ODEProblem(prob; expand_erlang = true)                    # mean-field ODE limit
sprob = SDEProblem(prob; expand_erlang = true)                    # chemical Langevin SDE
```

## Executable Quarto Vignettes

Browse the full 29-vignette, 8-part progressive curriculum on the [Vignettes](vignettes.md) page—covering:
- **Parts I–II (Core Modeling, DSL & Hybrid PDMPs, 01–11):** basic SIR, structural classification, non-exponential DSLs, heterogeneity, `@for`/`@flow`/`@interventions`/`stratify`/observations, open populations & shedding, continuous waning immunity, continuous-hazard PDMPs/CHV, and competing clocks & stochastic Nisbet–Gurney models.
- **Parts III–IV (Structured Networks, Converters & Scaling Limits, 12–18):** structured networks & households, low-rank mixing & EPNs, network cavity / message passing & exact deterministic scaling, problem converters, deterministic & QMC Sellke, Laplace-Sellke susceptibility calculus, and non-Markovian Volterra FLLN/FCLT.
- **Parts V–VI (Coupling, Gradients, Rare Events & Inference, 19–26):** Philox4x64 coupling & Rao–Blackwellised final-size inference, global sensitivity & coupled counterfactuals, stochastic gradients & pathwise sensitivities, rare-event importance sampling, transmission trees, diagnostics & residuals, and non-centered Bayesian inference (`NCP-ESS`, `NCP-SMC`, `ASIS`).
- **Parts VII–VIII (Discrete-Time Sellke & Applied Case Study, 27–29):** exact discrete-time Sellke & chain-binomial duality, discrete oracles, gradients, DKW bands & episode MCMC, and a congregate-facility mass asymptomatic testing & state-triggered control case study (`29_mass_asymptomatic_testing_and_control.qmd`).
