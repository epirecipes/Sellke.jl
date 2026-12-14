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
- **Parts I–II (Core Modeling & DSL):** basic SIR, structural classification, non-exponential DSLs, heterogeneity, `@for`/`@flow`/`@interventions`/`stratify`/observations, competing clocks & stochastic Nisbet–Gurney models, and open populations & shedding.
- **Parts III–IV (Coupling, Hybrid Engines & Converters):** Philox4x64 coupling & Rao–Blackwellised final-size inference, transmission trees, continuous-hazard PDMPs/CHV, structured networks & households, problem converters, and experimental modules.
- **Parts V–VI (Theory, Scaling Limits, Inference & Gradients):** deterministic & QMC Sellke, Laplace-Sellke susceptibility calculus, non-Markovian Volterra FLLN/FCLT, non-centered Bayesian inference (`NCP-ESS`, `NCP-SMC`, `ASIS`), epistemic–aleatoric Sobol' sensitivity, coupled counterfactuals, Rao–Blackwellised rare-event IS, stochastic gradients & network cavity, and continuous waning immunity.
- **Parts VII–VIII (Discrete-Time Sellke & Case Study):** exact discrete-time Sellke & chain-binomial duality, discrete oracles, gradients, DKW bands & episode MCMC, and an end-to-end non-Markovian hospital outbreak case study.
