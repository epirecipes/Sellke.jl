# Sellke.jl Documentation

**Sellke.jl** provides **one integrated computational framework** for stochastic epidemic modeling in Julia—built on **Catalyst.jl** and **SciMLBase.jl** using the Sellke construction and its modern extensions.

Instead of maintaining separate codebases for stochastic simulation, deterministic limits, policy counterfactuals, parameter gradients, Bayesian inference, and real-time surveillance control, **Sellke.jl** lets you write your epidemic model once and reuse that exact specification across every analysis.

## Quick Overview Guides

Start here for compact, copy-paste examples of the core workflows:

1. [Non-Exponential Models, `@sellke_network` & Mid-Outbreak Initialization](vignette_nonmarkovian.md)
2. [Keyed Random Numbers, Paired Counterfactuals, Transmission Trees & Exact Inference](vignette_coupling_inference.md)
3. [Time-Varying Hazards, Coupled ODEs, Contact Networks & Households](vignette_networks_hybrid.md)

## Converting to Other SciML Solvers

Whenever your model can also run on a faster external SciML solver—such as a well-mixed Markov jump process (`JumpProcesses.jl`), an $O(1)$-in-$N$ chain-binomial `DiscreteProblem`, a mean-field `ODEProblem`, a chemical Langevin `SDEProblem`, or a `PDMPProblem`—inspect eligible targets with `convertible_types(prob)` without rewriting your equations:

```julia
rep = convertible_types(prob)          # lists exact, exact (Erlang), approximate & unsupported targets
jprob = JumpProblem(prob, SortingDirect(); expand_erlang = true)  # requires `using JumpProcesses`
dprob = DiscreteProblem(prob; dt = 1.0)                           # O(1)-in-N chain-binomial
sol_d = solve(dprob, SellkeChainBinomial())
oprob = ODEProblem(prob; expand_erlang = true)                    # mean-field ODE limit
sprob = SDEProblem(prob; expand_erlang = true)                    # chemical Langevin SDE
```

## Executable Quarto Vignettes (37 Notebooks in 9 Parts)

Browse the complete **37-vignette, 9-part** executable curriculum and solver-selection guide on the [Vignettes](vignettes.md) page:

- **Parts I–II (01–11) — Model Building, Automatic Solvers, Waning & Hybrid Models:** SIR basics, automatic solver selection, exact small-population checks, realistic non-exponential waiting times, age/group mixing and individual variation, timed interventions and noisy surveillance, time-dependent durations and mid-flight treatments, waning immunity and shedding, continuous waning and immune boosting, seasonal forcing and coupled ODEs, and ecological resilience models.
- **Parts III–IV (12–18) — Structured Populations, SciML Converters & Large-Population Limits:** Contact networks, households, multi-layer workplaces, spatial kernels, fast low-rank dense networks, correlated traits and percolation graphs, exact cavities and message passing, SciML converters, deterministic and quasi-Monte Carlo outbreak curves, Laplace-transform susceptibility and vaccine calculus, and exact non-exponential Volterra mean curves and Gaussian fluctuation bands.
- **Parts V–VI (19–26) — Counterfactuals, Sensitivity, Gradients, Rare Events & Bayesian Inference:** Keyed random numbers and paired counterfactuals, comparing coupling strategies, global sensitivity analysis separating parameter uncertainty from intrinsic randomness, unbiased parameter gradients, rare-event tail probabilities down to $10^{-10}$, transmission trees and goodness-of-fit diagnostics, and Bayesian inference from noisy, delayed case counts (non-centered, centered, and interwoven MCMC / SMC).
- **Parts VII–VIII (27–30) — Discrete-Time Epidemics, Applied Facility Control & Lineages:** Exact discrete-time and Reed–Frost epidemics from the same model, discrete exact checks, unbiased discrete gradients and discrete MCMC, congregate-facility mass asymptomatic testing and reactive control, and ReMASTER-style individual lineages, continuous traits, and pedigrees.
- **Part IX (31–37) — Decision Oracles, Structured Control, Real-Time Surveillance, Counterfactuals & Gradient-Based Bayesian Inference:** Action-indexed discrete decision oracles and policy losses, targeted channel interventions and exact household transmission trees, individual infection-probability closures (Sharkey ODEs and ancestral-cutset message passing) and exact network particle filtering, coupled true-vs-observed surveillance trajectories, lag-aware real-time Bayesian surveillance under delayed or dropped lab tests, retrospective Rung-3 outbreak counterfactuals and direct vs. herd-immunity decomposition, and exact gradient-based Bayesian inference (TM-NUTS, Rényi-Saltation waves, zero-background-hazard cyclic-network VI, and Vehtari rank-normalized $\widehat{R}$).
