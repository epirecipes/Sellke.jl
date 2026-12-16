# Vignette 1: Non-Markovian Epidemics, `@sellke_network` & Initial Conditions

## 1. Non-Exponential SEIR & `@branch` Routing

`@sellke_network` extends `Catalyst.@reaction_network` with `~ Dist` passage times and `@branch` (`BranchingSojourn`) blocks while lowering to a genuine `Catalyst.ReactionSystem`. For single-exit and `@branch` compartments (without additional external competing exits, under constant within-compartment infectivity and closed homogeneous mixing—excluding age-dependent `@infectivity` kernels), the lowered Markovian surrogate rates preserve exact $R_0$ and deterministic final size; when a compartment has simultaneously active competing exits, exact surrogate rates are computed by `surrogate_rates_competing`, and when a `@branch` block also competes with external exits (such as background mortality `I --> ∅` below), exact surrogate rates are computed by `Sellke.surrogate_rates_composite` and the problem converters when explicitly opting into approximation on `:fresh` or `:equilibrium` initial conditions (e.g. `ODEProblem(remake(prob_grow; initial_condition = :fresh); approximate = :markov_surrogate)`, noting that switching from `GrowthAge` to `:fresh` replaces the ongoing-outbreak initial age distribution):

```julia
using Catalyst, Distributions, SciMLBase, Sellke

hosp_seir = @sellke_network begin
    @parameters β σ k_E p_H μ_H σ_H k_R γ_R μ_D N
    β / N, S + I --> E + I
    ~ Gamma(k_E, 1 / (k_E * σ)), E --> I
    @branch I begin
        p_H,     ~ LogNormal(μ_H, σ_H),          I --> H
        1 - p_H, ~ Gamma(k_R, 1 / (k_R * γ_R)),  I --> R
    end
    ~ Exponential(1 / μ_D), I --> ∅
end
```

## 2. Zero-Macro `[misc = (dwell = ...)]` Tier

For standard `@reaction_network` users:

```julia
rn = @reaction_network begin
    β / N, S + I --> E + I
    σ, E --> I, [misc = (dwell = :gamma, shape = 3.0)]
    γ, I --> R, [misc = (dwell = :fixed,)]
end
```

## 3. Ongoing Outbreak Initialization (`GrowthAge(r)`, `:equilibrium`, `InitialHistory`)

Under peaked or deterministic infectious periods, `:fresh` initialization of a large initial cohort (`I0 >> 1`) induces cohort synchronization. For ongoing outbreaks, pass an explicit ADR-006 policy:

```julia
u0 = [:S => 90, :E => 5, :I => 5, :H => 0, :R => 0]
p  = [:β => 0.5, :σ => 0.3, :k_E => 3.0, :p_H => 0.2, :μ_H => 1.5,
      :σ_H => 0.4, :k_R => 4.0, :γ_R => 0.2, :μ_D => 0.01, :N => 100.0]
prob_grow = SellkeProblem(hosp_seir, u0, (0.0, 100.0), p;
                          initial_condition = GrowthAge(0.15))
prob_hist = SellkeProblem(hosp_seir, [:S => 98, :E => 0, :I => 2, :H => 0, :R => 0],
                          (0.0, 100.0), p;
                          initial_condition = InitialHistory([:I => [1.0, 2.5]]))
```
