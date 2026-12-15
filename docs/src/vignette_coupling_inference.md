# Vignette 2: Philox4x64 Coupling, `beta_interval`, Transmission Trees & Diagnostics

## 1. Pathwise Level-1 / Level-2 Replay & Monotone Coupling

Every native Sellke simulation consumes a deterministic, zero-allocation 384-bit **Philox4x64** tape (`SellkeNoise(seed, replicate)`):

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

## 2. Closed-Form `beta_interval` & Exact Rao–Blackwellised Inference

```julia
iv = beta_interval(sir, u0, p, 25, tape; param = :β)
rb = rao_blackwell_posterior(sir, u0, p, 25, Uniform(0.05, 1.5), 4_000; seed = 7)
println("Unbiased marginal likelihood P(Z=25) = ", rb.evidence_mean, " ± ", rb.evidence_se, " (ESS=", rb.ess, ")")
```

## 3. Transmission Trees & Right-Censored `sellke_residuals`

```julia
nwk = to_newick(sol.transmission_tree)   # compatible with Phylodynamics.read_newick
rr  = sellke_residuals(sol)              # exact right-censored martingale & KM calibration
```
