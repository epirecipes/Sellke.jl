# Vignette 3: Continuous-Hazard Hybrid/CHV Inversion & Structured Populations

## 1. Seasonal Forcing, Scheduled Interventions & Continuous PDMP Flows

```julia
using Catalyst, Distributions, QuadGK, Sellke

seasonal_sir = @reaction_network begin
    β * (1 + ε * cos(ν * t)) / N, S + I --> 2I
    γ, I --> R
end
prob = SellkeProblem(seasonal_sir, [:S => 90, :I => 10, :R => 0], (0.0, 20.0),
                     [:β => 0.5, :ε => 0.6, :ν => 0.5, :γ => 0.2, :N => 100.0])

sol_cal  = solve(prob, SellkeHybrid(CalendarTimeInversion()))
sol_quad = solve(prob, SellkeHybrid(QuadratureInversion()))
sol_chv  = solve(prob, SellkeHybrid(CHVInversion(phantom_rate = 0.2)))
```

## 2. Structured Populations: Networks, Two-Level Households & Spatial Kernels

```julia
using Graphs

# Contact network (Bootsma & van Boven 2026 indexed min-heap)
g = watts_strogatz(500, 8, 0.1)
sol_net = solve(prob_net, SellkeNetwork(NetworkContact(g)); save_transmission_tree = true)

# Two-level Households (never expands global mixing into O(N^2)!)
hh = Households(fill(4, 1_000); β_global = 0.08, β_local = 0.6)
sol_hh = solve(prob_hh, SellkeNetwork(hh; initial_infected = [1]))
```
