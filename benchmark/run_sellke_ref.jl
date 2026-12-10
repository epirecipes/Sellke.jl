# ===========================================================================
# Sellke.jl Counterpart Benchmarks + Statistical Parity Check Against:
#   - PiecewiseDeterministicMarkovProcesses.jl (P1, P2, P3)
#   - DelaySSAToolkit.jl (D1, D2, D3)
# Run with:
#   julia --project=. -e 'using Pkg; Pkg.test(; test_args = ["../benchmark/run_sellke_ref.jl"])'
# ===========================================================================

using Catalyst
using Distributions
using QuadGK
using Random
using SciMLBase
using Statistics
using Test
using Sellke

function bench_stats(f::Function; reps::Int = 5, inner::Int = 1)
    f() # warm up
    GC.gc()
    times_ms = Float64[]
    allocs_kb = Float64[]
    for _ in 1:reps
        t0 = time_ns()
        bytes = @allocated f()
        push!(times_ms, (time_ns() - t0) / (1e6 * inner))
        push!(allocs_kb, bytes / (1024.0 * inner))
    end
    return (ms = median(times_ms), kb = median(allocs_kb))
end

function read_hist(path::String)
    lines = readlines(path)
    counts = parse.(Int, split(lines[1], ","))
    extra = length(lines) >= 2 ? parse.(Float64, split(lines[2], ",")) : Float64[]
    return counts, extra
end

function print_bench(label::String, st)
    println("  ", rpad(label, 38), " : ", lpad(string(round(st.ms; digits = 4)), 9),
            " ms/rep | ", lpad(string(round(st.kb; digits = 1)), 8), " KiB/rep")
end

println("==========================================================================")
println("  Sellke.jl Benchmarks & Statistical Parity vs. PDMP.jl & DelaySSAToolkit")
println("==========================================================================")

@testset "External Reference Parity (PDMP.jl & DelaySSAToolkit.jl)" begin

# ===========================================================================
# PART A: vs. PiecewiseDeterministicMarkovProcesses.jl (P1, P2, P3)
# ===========================================================================
println("\n--- PART A: SellkeHybrid vs. PiecewiseDeterministicMarkovProcesses.jl ---")

# P1. Seasonal Forcing SIR (T11, N = 200, I0 = 10, T = 15)
println("\n[P1] Seasonal Forcing SIR (T11, N = 200, I0 = 10, T = 15)")
seasonal_sir = @reaction_network begin
    β * (1 + ε * cos(ν * t)) / N, S + I --> 2I
    γ, I --> R
end
β_s, ε_s, ν_s, γ_s, N_s, T_s = 0.5, 0.7, 0.8, 0.2, 200.0, 15.0
prob_p1 = SellkeProblem(seasonal_sir, [:S => 190, :I => 10, :R => 0], (0.0, T_s),
                        [:β => β_s, :ε => ε_s, :ν => ν_s, :γ => γ_s, :N => N_s];
                        equivalence = :counts)
cum_p1 = (u, g, t1, t2) -> u[2] == 0 ? 0.0 : (β_s * u[2] / N_s) * ((t2 - t1) + (ε_s / ν_s) * (sin(ν_s * t2) - sin(ν_s * t1)))

alg_p1_thin = SellkeHybrid(ThinningInversion((xc, u, t1, t2) -> (β_s * (1 + ε_s) / N_s) * u[1] * u[2] + 1e-9))
alg_p1_ana  = SellkeHybrid(AnalyticInversion(cum_p1))
alg_p1_cal  = SellkeHybrid(CalendarTimeInversion(abstol = 1e-8, reltol = 1e-6))
alg_p1_chv  = SellkeHybrid(CHVInversion(phantom_rate = 0.2, abstol = 1e-8, reltol = 1e-6))

print_bench("SellkeHybrid(ThinningInversion)", bench_stats(() -> [solve(prob_p1, alg_p1_thin; noise = SellkeNoise(11, r), saveat = [T_s]) for r in 1:25]; inner = 25))
print_bench("SellkeHybrid(AnalyticInversion)", bench_stats(() -> [solve(prob_p1, alg_p1_ana;  noise = SellkeNoise(11, r), saveat = [T_s]) for r in 1:25]; inner = 25))
print_bench("SellkeHybrid(CalendarTime)",      bench_stats(() -> [solve(prob_p1, alg_p1_cal;  noise = SellkeNoise(11, r), saveat = [T_s]) for r in 1:25]; inner = 25))
print_bench("SellkeHybrid(CHVInversion)",      bench_stats(() -> [solve(prob_p1, alg_p1_chv;  noise = SellkeNoise(11, r), saveat = [T_s]) for r in 1:25]; inner = 25))

if isfile("/tmp/sellke_ref_pdmp_p1.csv")
    c_ref_p1, _ = read_hist("/tmp/sellke_ref_pdmp_p1.csv")
    c_sk_p1 = zeros(Int, 201)
    for r in 1:3_000
        c_sk_p1[solve(prob_p1, alg_p1_thin; noise = SellkeNoise(1101, r), saveat = [T_s]).u[end][1] + 1] += 1
    end
    res_p1 = two_sample_chisq(c_sk_p1, c_ref_p1)
    ks_p1 = maximum(abs.(cumsum(c_sk_p1 ./ sum(c_sk_p1)) .- cumsum(c_ref_p1 ./ sum(c_ref_p1))))
    println("  Parity vs PDMP.Rejection (M=3000): pval = $(round(res_p1.pval; digits=4)), KS = $(round(ks_p1; digits=4))")
    @test res_p1.pval > 1e-3
    @test ks_p1 < 0.035
end

# P2. Coupled Environmental Reservoir PDMP (N = 23, I0 = 3, T = 8)
println("\n[P2] Coupled (xc, xd) Environmental Reservoir PDMP (N = 23, I0 = 3, T = 8)")
sir = @reaction_network begin
    β / N, S + I --> 2I
    γ, I --> R
end
prob_p2 = SellkeProblem(sir, [:S => 20, :I => 3, :R => 0], (0.0, 8.0),
                        [:β => 0.25, :γ => 0.2, :N => 23.0]; equivalence = :counts)
cf_p2 = ContinuousFlow(
    [1.0],
    (dxc, xc, xd, t) -> (dxc[1] = 0.4 * xd[2] - 0.3 * xc[1]);
    hazard_multiplier = (xc, xd, g_id, t) -> max(0.0, xc[1]),
)
alg_p2_cal = SellkeHybrid(CalendarTimeInversion(abstol = 1e-7, reltol = 1e-5); continuous_flow = cf_p2)
alg_p2_chv = SellkeHybrid(CHVInversion(phantom_rate = 0.1, abstol = 1e-7, reltol = 1e-5); continuous_flow = cf_p2)

print_bench("SellkeHybrid(CalendarTime) + Flow", bench_stats(() -> [solve(prob_p2, alg_p2_cal; noise = SellkeNoise(21, r), saveat = [8.0]) for r in 1:30]; inner = 30))
print_bench("SellkeHybrid(CHV) + Flow",          bench_stats(() -> [solve(prob_p2, alg_p2_chv; noise = SellkeNoise(21, r), saveat = [8.0]) for r in 1:30]; inner = 30))

if isfile("/tmp/sellke_ref_pdmp_p2.csv")
    c_ref_p2, xc_ref_p2 = read_hist("/tmp/sellke_ref_pdmp_p2.csv")
    c_sk_p2 = zeros(Int, 24)
    xc_sk_p2 = Float64[]
    for r in 1:3_000
        s = solve(prob_p2, alg_p2_cal; noise = SellkeNoise(2101, r), saveat = [8.0])
        c_sk_p2[s.u[end][1] + 1] += 1
        push!(xc_sk_p2, s.hybrid_metadata.xc[end][1])
    end
    res_p2 = two_sample_chisq(c_sk_p2, c_ref_p2)
    println("  Parity vs PDMP.CHV (M=3000): S(8) pval = $(round(res_p2.pval; digits=4)), TV = $(round(res_p2.tv; digits=4))")
    println("  xc(8) mean: Sellke = $(round(mean(xc_sk_p2); digits=3)) vs PDMP.jl = $(round(xc_ref_p2[1]; digits=3))")
    @test res_p2.pval > 1e-3
    @test abs(mean(xc_sk_p2) - xc_ref_p2[1]) < 4.0 * xc_ref_p2[2] / sqrt(3_000)
end

# P3. Coupled Behavioral-Dampening PDMP (N = 200, I0 = 10, T = 20)
println("\n[P3] Coupled Behavioral-Feedback PDMP (N = 200, I0 = 10, T = 20)")
prob_p3 = SellkeProblem(sir, [:S => 190, :I => 10, :R => 0], (0.0, 20.0),
                        [:β => 0.55, :γ => 0.2, :N => 200.0]; equivalence = :counts)
cf_p3 = ContinuousFlow(
    [1.0],
    (dxc, xc, xd, t) -> (dxc[1] = 0.15 * (1.0 - xc[1]) - 0.008 * xd[2] * xc[1]);
    hazard_multiplier = (xc, xd, g_id, t) -> max(0.0, xc[1]),
)
alg_p3_cal = SellkeHybrid(CalendarTimeInversion(abstol = 1e-7, reltol = 1e-5); continuous_flow = cf_p3)
alg_p3_chv = SellkeHybrid(CHVInversion(phantom_rate = 0.1, abstol = 1e-7, reltol = 1e-5); continuous_flow = cf_p3)

print_bench("SellkeHybrid(CalendarTime) + Flow", bench_stats(() -> [solve(prob_p3, alg_p3_cal; noise = SellkeNoise(31, r), saveat = [20.0]) for r in 1:20]; inner = 20))
print_bench("SellkeHybrid(CHV) + Flow",          bench_stats(() -> [solve(prob_p3, alg_p3_chv; noise = SellkeNoise(31, r), saveat = [20.0]) for r in 1:20]; inner = 20))

if isfile("/tmp/sellke_ref_pdmp_p3.csv")
    c_ref_p3, xc_ref_p3 = read_hist("/tmp/sellke_ref_pdmp_p3.csv")
    c_sk_p3 = zeros(Int, 201)
    xc_sk_p3 = Float64[]
    for r in 1:2_000
        s = solve(prob_p3, alg_p3_cal; noise = SellkeNoise(3101, r), saveat = [20.0])
        c_sk_p3[s.u[end][1] + 1] += 1
        push!(xc_sk_p3, s.hybrid_metadata.xc[end][1])
    end
    res_p3 = two_sample_chisq(c_sk_p3, c_ref_p3)
    println("  Parity vs PDMP.CHV (M=2000): S(20) pval = $(round(res_p3.pval; digits=4)), TV = $(round(res_p3.tv; digits=4))")
    println("  xc(20) mean: Sellke = $(round(mean(xc_sk_p3); digits=4)) vs PDMP.jl = $(round(xc_ref_p3[1]; digits=4))")
    @test res_p3.pval > 1e-3
    @test abs(mean(xc_sk_p3) - xc_ref_p3[1]) < 4.0 * xc_ref_p3[2] / sqrt(2_000)
end

# ===========================================================================
# PART B: vs. DelaySSAToolkit.jl (D1, D2, D3 — Non-Exponential Passage Times)
# ===========================================================================
println("\n--- PART B: Sellke.jl vs. DelaySSAToolkit.jl (Non-Exponential Dwells) ---")

# D1. Fixed / Dirac(5.0) Infectious Period SIR (N = 100 and N = 500, I0 = 5, β = 0.45)
sir_dirac = @sellke_network begin
    @parameters β τ N
    β / N, S + I --> 2I
    ~ Dirac(τ), I --> R
end

for (N_d, n_in) in ((100, 60), (500, 30))
    println("\n[D1] Fixed/Dirac(5.0) SIR (N = $N_d, I0 = 5, β = 0.45)")
    u0_d = [:S => N_d - 5, :I => 5, :R => 0]
    p_d  = [:β => 0.45, :τ => 5.0, :N => Float64(N_d)]
    prob_d_cnt = SellkeProblem(sir_dirac, u0_d, (0.0, 150.0), p_d; equivalence = :counts)
    prob_d_cpl = SellkeProblem(sir_dirac, u0_d, (0.0, 150.0), p_d; equivalence = :coupled)
    rep_d      = classify(sir_dirac, p_d)

    print_bench("SellkeFinalSize() ~ Dirac(5)",  bench_stats(() -> [final_size(rep_d, [N_d - 5, 5, 0]; noise = SellkeNoise(41, r)) for r in 1:n_in]; inner = n_in))
    print_bench("SellkeOrderStat() ~ Dirac(5)",  bench_stats(() -> [solve(prob_d_cnt, SellkeOrderStat();  noise = SellkeNoise(41, r), saveat = [150.0]) for r in 1:n_in]; inner = n_in))
    print_bench("SellkeIndividual() ~ Dirac(5)", bench_stats(() -> [solve(prob_d_cpl, SellkeIndividual(); noise = SellkeNoise(41, r), saveat = [150.0]) for r in 1:n_in]; inner = n_in))

    if N_d == 100 && isfile("/tmp/sellke_ref_delay_d1.csv")
        c_ref_d1, _ = read_hist("/tmp/sellke_ref_delay_d1.csv")
        c_sk_d1 = zeros(Int, 96)
        for r in 1:5_000
            c_sk_d1[final_size(rep_d, [95, 5, 0]; noise = SellkeNoise(4101, r)).total_infected + 1] += 1
        end
        res_d1 = two_sample_chisq(c_sk_d1, c_ref_d1)
        ks_d1 = maximum(abs.(cumsum(c_sk_d1 ./ sum(c_sk_d1)) .- cumsum(c_ref_d1 ./ sum(c_ref_d1))))
        println("  Parity vs DelaySSAToolkit (M=5000): pval = $(round(res_d1.pval; digits=4)), KS = $(round(ks_d1; digits=4))")
        @test res_d1.pval > 1e-3
        @test ks_d1 < 0.035
    end
end

# D2. Weibull(2.5, 5.0) Infectious Period SIR (N = 500, I0 = 5, β = 0.45)
println("\n[D2] Continuous Weibull(2.5, 5.0) SIR (N = 500, I0 = 5, β = 0.45)")
sir_weib = @sellke_network begin
    @parameters β α λ N
    β / N, S + I --> 2I
    ~ Weibull(α, λ), I --> R
end
u0_d2 = [:S => 495, :I => 5, :R => 0]
p_d2  = [:β => 0.45, :α => 2.5, :λ => 5.0, :N => 500.0]
prob_d2_cnt = SellkeProblem(sir_weib, u0_d2, (0.0, 150.0), p_d2; equivalence = :counts)
prob_d2_cpl = SellkeProblem(sir_weib, u0_d2, (0.0, 150.0), p_d2; equivalence = :coupled)
rep_d2      = classify(sir_weib, p_d2)

print_bench("SellkeFinalSize() ~ Weibull",  bench_stats(() -> [final_size(rep_d2, [495, 5, 0]; noise = SellkeNoise(42, r)) for r in 1:30]; inner = 30))
print_bench("SellkeOrderStat() ~ Weibull",  bench_stats(() -> [solve(prob_d2_cnt, SellkeOrderStat();  noise = SellkeNoise(42, r), saveat = [150.0]) for r in 1:30]; inner = 30))
print_bench("SellkeIndividual() ~ Weibull", bench_stats(() -> [solve(prob_d2_cpl, SellkeIndividual(); noise = SellkeNoise(42, r), saveat = [150.0]) for r in 1:30]; inner = 30))

if isfile("/tmp/sellke_ref_delay_d2.csv")
    c_ref_d2, _ = read_hist("/tmp/sellke_ref_delay_d2.csv")
    # Parity at N = 100 (M = 5000)
    rep_d2_100 = classify(sir_weib, [:β => 0.45, :α => 2.5, :λ => 5.0, :N => 100.0])
    c_sk_d2 = zeros(Int, 96)
    for r in 1:5_000
        c_sk_d2[final_size(rep_d2_100, [95, 5, 0]; noise = SellkeNoise(4201, r)).total_infected + 1] += 1
    end
    res_d2 = two_sample_chisq(c_sk_d2, c_ref_d2)
    ks_d2 = maximum(abs.(cumsum(c_sk_d2 ./ sum(c_sk_d2)) .- cumsum(c_ref_d2 ./ sum(c_ref_d2))))
    println("  Parity vs DelaySSAToolkit (N=100, M=5000): pval = $(round(res_d2.pval; digits=4)), KS = $(round(ks_d2; digits=4))")
    @test res_d2.pval > 1e-3
    @test ks_d2 < 0.035
end

# D3. Chained Non-Exponential SEIR (~ Gamma(3) latent + ~ Weibull(2, 5) infectious, N = 500)
println("\n[D3] Chained Non-Exponential SEIR (Gamma(3) latent + Weibull(2, 5) infectious, N = 500)")
seir_nw = @sellke_network begin
    @parameters β σ k_E α_I λ_I N
    β / N, S + I --> E + I
    ~ Gamma(k_E, 1 / (k_E * σ)), E --> I
    ~ Weibull(α_I, λ_I), I --> R
end
u0_d3 = [:S => 495, :E => 0, :I => 5, :R => 0]
p_d3  = [:β => 0.45, :σ => 0.25, :k_E => 3.0, :α_I => 2.0, :λ_I => 5.0, :N => 500.0]
prob_d3_cnt = SellkeProblem(seir_nw, u0_d3, (0.0, 200.0), p_d3; equivalence = :counts)
prob_d3_cpl = SellkeProblem(seir_nw, u0_d3, (0.0, 200.0), p_d3; equivalence = :coupled)
rep_d3      = classify(seir_nw, p_d3)

print_bench("SellkeFinalSize() SEIR",  bench_stats(() -> [final_size(rep_d3, [495, 0, 5, 0]; noise = SellkeNoise(43, r)) for r in 1:30]; inner = 30))
print_bench("SellkeOrderStat() SEIR",  bench_stats(() -> [solve(prob_d3_cnt, SellkeOrderStat();  noise = SellkeNoise(43, r), saveat = [200.0]) for r in 1:30]; inner = 30))
print_bench("SellkeIndividual() SEIR", bench_stats(() -> [solve(prob_d3_cpl, SellkeIndividual(); noise = SellkeNoise(43, r), saveat = [200.0]) for r in 1:30]; inner = 30))

if isfile("/tmp/sellke_ref_delay_d3.csv")
    c_ref_d3, _ = read_hist("/tmp/sellke_ref_delay_d3.csv")
    prob_d3_100 = SellkeProblem(seir_nw, [:S => 95, :E => 0, :I => 5, :R => 0], (0.0, 200.0),
                                [:β => 0.45, :σ => 0.25, :k_E => 3.0, :α_I => 2.0, :λ_I => 5.0, :N => 100.0];
                                equivalence = :counts)
    c_sk_d3 = zeros(Int, 96)
    for r in 1:5_000
        # Transient check at t = 25.0 (exercises BOTH latent Gamma AND infectious Weibull timing!)
        s = solve(prob_d3_100, SellkeOrderStat(); noise = SellkeNoise(4301, r), saveat = [25.0])
        c_sk_d3[(95 - s.u[end][1]) + 1] += 1
    end
    res_d3 = two_sample_chisq(c_sk_d3, c_ref_d3)
    ks_d3 = maximum(abs.(cumsum(c_sk_d3 ./ sum(c_sk_d3)) .- cumsum(c_ref_d3 ./ sum(c_ref_d3))))
    println("  Transient Parity at t=25 vs DelaySSAToolkit (N=100, M=5000): pval = $(round(res_d3.pval; digits=4)), KS = $(round(ks_d3; digits=4))")
    @test res_d3.pval > 1e-3
    @test ks_d3 < 0.035
end

end # @testset
