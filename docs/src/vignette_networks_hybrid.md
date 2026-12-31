# Guide 3: Time-Varying Hazards, Contact Networks & Households

## 1. Seasonal Forcing, Scheduled Interventions & Continuous Coupled ODEs

The same reaction-network syntax handles time-varying transmission rates (such as seasonal forcing), scheduled interventions, and coupled continuous ODE variables via `SellkeHybrid`—choosing between exact analytic/calendar inversion, numerical quadrature, or CHV inversion:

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

## 2. Structured Populations: Contact Networks & Two-Level Households

Attach a `Graphs.jl` contact network, spatial kernel, multi-layer workplace/school structure, or two-level household structure to the exact same reaction network using `SellkeNetwork`:

```julia
using Graphs

sir_net = @reaction_network begin
    β, S + I --> 2I
    γ, I --> R
end

# Contact network (Bootsma & van Boven 2026 indexed min-heap; β is the per-edge transmission rate)
g = watts_strogatz(500, 8, 0.1)
prob_net = SellkeProblem(sir_net, [:S => 495, :I => 5, :R => 0], (0.0, 50.0),
                         [:β => 0.05, :γ => 0.2])
sol_net = solve(prob_net, SellkeNetwork(NetworkContact(g)); save_transmission_tree = true)

# Two-level Households (never expands global mixing into O(N^2)!)
sir = @reaction_network begin
    β / N, S + I --> 2I
    γ, I --> R
end
hh = Households(fill(4, 1_000); β_global = 0.08, β_local = 0.6)
prob_hh = SellkeProblem(sir, [:S => 3_999, :I => 1, :R => 0], (0.0, 50.0),
                        [:β => 0.4, :γ => 0.2, :N => 4_000.0])
sol_hh = solve(prob_hh, SellkeNetwork(hh; initial_infected = [1]))
```
