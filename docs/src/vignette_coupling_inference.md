# Guide 2: Keyed Random Numbers, Paired Counterfactuals, Transmission Trees & Exact Inference

## 1. Exact Final-Size & Full-Trajectory Replay on the Same Random Stream

Every native Sellke solver draws from a deterministic, zero-allocation keyed random stream (`SellkeNoise(seed, replicate)` using Philox4x64). Passing the same `SellkeNoise` lets you run a fast time-free final-size calculation and then replay the exact same outbreak in full individual detail—or compare two interventions on the exact same simulated outbreak:

```julia
using Catalyst, Distributions, Sellke

sir = @reaction_network begin
    β / N, S + I --> 2I
    γ, I --> R
end
u0 = [:S => 45, :I => 5, :R => 0]
p  = [:β => 0.45, :γ => 0.2, :N => 50.0]

tape = SellkeNoise(42, 1)
fs   = final_size(sir, u0, p; noise = tape)
prob = SellkeProblem(sir, u0, (0.0, Inf), p; noise = tape, equivalence = :coupled)
sol  = solve(prob, SellkeIndividual(); save_transmission_tree = true)

@assert (45 - sol[:S][end]) == fs.final_size[:S]
```

## 2. Exact Final-Size Posterior Without ABC Tolerance Error

Because the Sellke final size is monotone in the transmission rate `β` for a fixed noise stream, `beta_interval` solves in closed form for the exact interval of `β` values that yield an observed final size, and `rao_blackwell_posterior` averages those exact intervals to produce an unbiased posterior and marginal likelihood:

```julia
iv = beta_interval(sir, u0, p, 25, tape; param = :β)
rb = rao_blackwell_posterior(sir, u0, p, 25, Uniform(0.05, 1.5), 4_000; seed = 7)
println("Unbiased marginal likelihood P(Z=25) = ", rb.evidence_mean, " ± ", rb.evidence_se, " (ESS=", rb.ess, ")")
```

## 3. Transmission Trees & Goodness-of-Fit Residuals

Record who infected whom without altering the simulation, export to Newick format for phylogenetic analysis, and check model calibration with exact right-censored Sellke residuals:

```julia
nwk = to_newick(sol.transmission_tree)   # compatible with Phylodynamics.read_newick
rr  = sellke_residuals(sol)              # exact right-censored martingale & KM calibration
```
