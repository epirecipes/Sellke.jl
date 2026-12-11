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

Browse the full 14-part progressive tutorial series on the [Vignettes](vignettes.md) page—covering basic SIR, structural classification, non-exponential DSLs, heterogeneity, open populations & shedding, Philox4x64 coupling & Rao–Blackwellised inference, transmission trees, continuous-hazard PDMPs/CHV, networks & households, experimental modules, discrete-time Sellke simulation, problem converters, competing-clock extensions & stochastic Nisbet–Gurney models, and the high-level DSL v2 (`@for`, `@flow`, `@interventions`, `stratify`, and declarative observation models).
