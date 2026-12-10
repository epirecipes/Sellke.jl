# ===========================================================================
# Reproducible Benchmark Suite for Sellke.jl (Milestone 5)
# Run with: julia --project=. -e 'using Pkg; Pkg.test(; test_args = ["../benchmark/benchmarks.jl"])'
# ===========================================================================

using Catalyst
using Distributions
using Graphs
using JumpProcesses
using Random
using Statistics
using Sellke

function bench_median_ms(f::Function; reps::Int = 5)
    f() # warm up
    times = Float64[]
    for _ in 1:reps
        t0 = time_ns()
        f()
        push!(times, (time_ns() - t0) / 1e6)
    end
    return median(times)
end

println("=== Sellke.jl Reproducible Benchmark Suite ===")

# 1. O(Z) Final-Size Scaling across N = 10^3 .. 10^6 (subcritical R0 = 0.6)
sir = @reaction_network begin
    β / N, S + I --> 2I
    γ, I --> R
end
println("\n[1] SellkeFinalSize O(Z) scaling (100 replicates, R0 = 0.6):")
for N in (1_000, 10_000, 100_000, 1_000_000)
    rep = classify(sir, [:β => 0.12, :γ => 0.2, :N => Float64(N)])
    u0 = [N - 1, 1, 0]
    ms = bench_median_ms() do
        for r in 1:100
            final_size(rep, u0; noise = SellkeNoise(1, r))
        end
    end
    println("  N = $(lpad(N, 9)): $(round(ms; digits=2)) ms / 100 reps")
end

# 2. SellkeOrderStat vs SellkeIndividual vs SellkeRTC vs JumpProcesses.SSAStepper (SIR, N = 500)
println("\n[2] Trajectory engines on SIR (N = 500, R0 = 2.0, 50 replicates):")
N_sir = 500
u0_sir = [:S => N_sir - 5, :I => 5, :R => 0]
p_sir = [:β => 0.4, :γ => 0.2, :N => Float64(N_sir)]
prob_sir = SellkeProblem(sir, u0_sir, (0.0, 80.0), p_sir; equivalence = :counts)
jprob_sir = JumpProblem(sir, u0_sir, (0.0, 80.0), p_sir; save_positions = (false, false))

for (label, fn) in [
    ("SellkeOrderStat",    () -> [solve(prob_sir, SellkeOrderStat();  noise = SellkeNoise(2, r), saveat = [80.0]) for r in 1:50]),
    ("SellkeIndividual",   () -> [solve(prob_sir, SellkeIndividual(); noise = SellkeNoise(2, r), saveat = [80.0]) for r in 1:50]),
    ("SellkeRTC",          () -> [solve(prob_sir, SellkeRTC();        noise = SellkeNoise(2, r), saveat = [80.0]) for r in 1:50]),
    ("JumpProcesses SSA",  () -> begin rng = Xoshiro(2); [solve(jprob_sir, SSAStepper(); rng = rng) for _ in 1:50] end),
]
    ms = bench_median_ms(fn)
    println("  $(rpad(label, 20)): $(round(ms; digits=2)) ms / 50 reps")
end

# 3. SellkeNetwork scaling in BOTH population size N and mean degree d_bar (Verification Matrix §4)
println("\n[3] SellkeNetwork (Bootsma & van Boven 2026) scaling in N and degree d_bar (20 reps):")
rn_net = @reaction_network begin
    β, S + I --> 2I
    γ, I --> R
end
for N_g in (200, 1_000), d_bar in (4, 16)
    g = Graphs.watts_strogatz(N_g, d_bar, 0.2; seed = 42)
    net = NetworkContact(g)
    β_e = 1.8 * 0.2 / d_bar # keep R0 ~ 1.8 constant across d_bar!
    prob_g = SellkeProblem(rn_net, [:S => N_g - 5, :I => 5, :R => 0], (0.0, 80.0), [:β => β_e, :γ => 0.2])
    alg_g = SellkeNetwork(net)
    ms = bench_median_ms() do
        for r in 1:20
            solve(prob_g, alg_g; noise = SellkeNoise(3, r), saveat = [80.0])
        end
    end
    println("  N = $(lpad(N_g, 5)), d_bar = $(lpad(d_bar, 2)): $(round(ms; digits=2)) ms / 20 reps")
end

# 4. Two-level Households scaling (H = 500..2,000 households of size 4)
println("\n[4] SellkeNetwork two-level Households scaling (20 reps, size-4 households):")
for H in (500, 2_000)
    hh = Households(fill(4, H); β_global = 0.08, β_local = 0.6)
    prob_h = SellkeProblem(rn_net, [:S => 4H - 2, :I => 2, :R => 0], (0.0, 80.0), [:β => 1.0, :γ => 0.25])
    alg_h = SellkeNetwork(hh; initial_infected = [1, 5])
    ms = bench_median_ms() do
        for r in 1:20
            solve(prob_h, alg_h; noise = SellkeNoise(4, r), saveat = [80.0])
        end
    end
    println("  H = $(lpad(H, 5)) (N = $(lpad(4H, 6))): $(round(ms; digits=2)) ms / 20 reps")
end
