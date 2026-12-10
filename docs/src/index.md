# Sellke.jl Documentation

**Sellke.jl** implements the Sellke construction and its modern extensions for exact stochastic epidemic simulation, variance-reduced coupling, and likelihood-free Bayesian inference on top of **Catalyst.jl** and **SciMLBase.jl**.

## Overview Guides

1. [Non-Markovian Models, `@sellke_network` & Initial Conditions](vignette_nonmarkovian.md)
2. [Philox4x64 Coupling, `beta_interval`, Transmission Trees & Diagnostics](vignette_coupling_inference.md)
3. [Continuous-Hazard Hybrid/CHV Inversion & Structured Populations](vignette_networks_hybrid.md)

## Executable Quarto Vignettes

Browse the full 11-part progressive tutorial series on the [Vignettes](vignettes.md) page—covering basic SIR, structural classification, non-exponential DSLs, heterogeneity, open populations & shedding, Philox4x64 coupling & Rao–Blackwellised inference, transmission trees, continuous-hazard PDMPs/CHV, networks & households, experimental modules, and discrete-time Sellke simulation.
