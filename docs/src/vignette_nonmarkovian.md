# Vignette 1: Non-Markovian Epidemics, `@sellke_network` & Initial Conditions

## 1. Non-Exponential SEIR & `@branch` Routing

`@sellke_network` extends `Catalyst.@reaction_network` with `~ Dist` passage times and `@branch` (`BranchingSojourn`) blocks while lowering to a genuine `Catalyst.ReactionSystem` whose Markovian surrogate rates preserve exact $R_0$ and deterministic final size:

```julia
using Catalyst, Distributions, Sellke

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
prob_grow = SellkeProblem(hosp_seir, u0, (0.0, 100.0), p;
                          initial_condition = GrowthAge(0.15))
prob_hist = SellkeProblem(hosp_seir, u0, (0.0, 100.0), p;
                          initial_condition = InitialHistory([:I => [1.0, 2.5]]))
```
