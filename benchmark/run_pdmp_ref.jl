# ===========================================================================
# Reference Benchmarks & Parity Histograms: PiecewiseDeterministicMarkovProcesses.jl
# Run with:
#   julia --project=benchmark/env_pdmp benchmark/run_pdmp_ref.jl
# ===========================================================================

using PiecewiseDeterministicMarkovProcesses
using OrdinaryDiffEqTsit5
using Random
using Statistics

const PDMP = PiecewiseDeterministicMarkovProcesses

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

function write_hist(path::String, counts::Vector{Int}, extra::String = "")
    open(path, "w") do io
        println(io, join(counts, ","))
        !isempty(extra) && println(io, extra)
    end
end

println("=== PiecewiseDeterministicMarkovProcesses.jl (v0.0.12) Reference Benchmarks ===")

# ---------------------------------------------------------------------------
# P1. Seasonal Forcing SIR (T11): N = 200, I0 = 10, T = 15
# ---------------------------------------------------------------------------
println("\n[P1] Seasonal Forcing SIR (T11, N = 200, I0 = 10, T = 15)")
β_s, ε_s, ν_s, γ_s, N_s, T_s = 0.5, 0.7, 0.8, 0.2, 200.0, 15.0
nu_sir = [-1 1 0; 0 -1 1]

F_p1!(dxc, xc, xd, parms, t) = (dxc[1] = 0.0; nothing)

function R_p1_chv!(rate, xc, xd, parms, t, issum::Bool)
    β, ε, ν, γ, N = parms
    rate[1] = (β * (1.0 + ε * cos(ν * t)) / N) * xd[1] * xd[2]
    rate[2] = γ * xd[2]
    return issum ? (rate[1] + rate[2]) : 0.0
end

function R_p1_rej!(rate, xc, xd, parms, t, issum::Bool)
    β, ε, ν, γ, N = parms
    rate[1] = (β * (1.0 + ε * cos(ν * t)) / N) * xd[1] * xd[2]
    rate[2] = γ * xd[2]
    if !issum
        return 0.0, 0.0
    else
        return rate[1] + rate[2], (β * (1.0 + ε) / N) * xd[1] * xd[2] + γ * xd[2]
    end
end

parms_p1 = (β_s, ε_s, ν_s, γ_s, N_s)

# Note: PDMPProblem mutates internal caches, so benchmark constructing/solving cleanly
function run_p1_chv(n::Int, seed::Int)
    rng = Xoshiro(seed)
    c = zeros(Int, 201)
    for _ in 1:n
        prob = PDMPProblem(F_p1!, R_p1_chv!, nu_sir, [0.0], [190, 10, 0], parms_p1, (0.0, T_s); rng = rng)
        sol = PDMP.solve(prob, CHV(Tsit5()); save_positions = (false, true))
        c[sol.xd[1, end] + 1] += 1
    end
    return c
end

function run_p1_rej(n::Int, seed::Int)
    rng = Xoshiro(seed)
    c = zeros(Int, 201)
    for _ in 1:n
        prob = PDMPProblem(F_p1!, R_p1_rej!, nu_sir, [0.0], [190, 10, 0], parms_p1, (0.0, T_s); rng = rng)
        sol = PDMP.solve(prob, Rejection(Tsit5()); save_positions = (false, true))
        c[sol.xd[1, end] + 1] += 1
    end
    return c
end

st_p1_chv = bench_stats(() -> run_p1_chv(25, 101); inner = 25)
st_p1_rej = bench_stats(() -> run_p1_rej(25, 102); inner = 25)
println("  PDMP.CHV(Tsit5())       : $(round(st_p1_chv.ms; digits=4)) ms/rep | $(round(st_p1_chv.kb; digits=1)) KiB/rep")
println("  PDMP.Rejection(Tsit5()) : $(round(st_p1_rej.ms; digits=4)) ms/rep | $(round(st_p1_rej.kb; digits=1)) KiB/rep")

c_p1 = run_p1_rej(3_000, 1001)
write_hist("/tmp/sellke_ref_pdmp_p1.csv", c_p1)

nu_sir_ph = [-1 1 0; 0 -1 1; 0 0 0]  # row 3 = phantom null jump (prevents 1/0 CHV singularity at extinction I=0!)

# ---------------------------------------------------------------------------
# P2. Coupled Environmental Reservoir PDMP: dx_c/dt = 0.4*I - 0.3*x_c
# ---------------------------------------------------------------------------
println("\n[P2] Coupled (xc, xd) Environmental Reservoir PDMP (N = 23, I0 = 3, T = 8)")
function F_p2!(dxc, xc, xd, parms, t)
    dxc[1] = 0.4 * xd[2] - 0.3 * xc[1]
    nothing
end
function R_p2!(rate, xc, xd, parms, t, issum::Bool)
    β, γ, N, ρ_ph = parms
    rate[1] = max(0.0, xc[1]) * (β / N) * xd[1] * xd[2]
    rate[2] = γ * xd[2]
    rate[3] = ρ_ph
    return issum ? (rate[1] + rate[2] + rate[3]) : 0.0
end
parms_p2 = (0.25, 0.2, 23.0, 0.1)

function run_p2_chv(n::Int, seed::Int)
    rng = Xoshiro(seed)
    c = zeros(Int, 24)
    xc_end = Float64[]
    sizehint!(xc_end, n)
    for _ in 1:n
        prob = PDMPProblem(F_p2!, R_p2!, nu_sir_ph, [1.0], [20, 3, 0], parms_p2, (0.0, 8.0); rng = rng)
        sol = PDMP.solve(prob, CHV(Tsit5()); save_positions = (false, true))
        c[sol.xd[1, end] + 1] += 1
        push!(xc_end, sol.xc[1, end])
    end
    return c, xc_end
end

st_p2_chv = bench_stats(() -> run_p2_chv(30, 201); inner = 30)
println("  PDMP.CHV(Tsit5()) + ph  : $(round(st_p2_chv.ms; digits=4)) ms/rep | $(round(st_p2_chv.kb; digits=1)) KiB/rep")

c_p2, xc_p2 = run_p2_chv(3_000, 2001)
write_hist("/tmp/sellke_ref_pdmp_p2.csv", c_p2, "$(mean(xc_p2)),$(std(xc_p2))")

# ---------------------------------------------------------------------------
# P3. Coupled Behavioral-Dampening PDMP: dx_c/dt = 0.15*(1-xc) - 0.008*I*xc
# ---------------------------------------------------------------------------
println("\n[P3] Coupled Behavioral-Feedback PDMP (N = 200, I0 = 10, T = 20)")
function F_p3!(dxc, xc, xd, parms, t)
    dxc[1] = 0.15 * (1.0 - xc[1]) - 0.008 * xd[2] * xc[1]
    nothing
end
function R_p3!(rate, xc, xd, parms, t, issum::Bool)
    β, γ, N, ρ_ph = parms
    rate[1] = max(0.0, xc[1]) * (β / N) * xd[1] * xd[2]
    rate[2] = γ * xd[2]
    rate[3] = ρ_ph
    return issum ? (rate[1] + rate[2] + rate[3]) : 0.0
end
parms_p3 = (0.55, 0.2, 200.0, 0.1)

function run_p3_chv(n::Int, seed::Int)
    rng = Xoshiro(seed)
    c = zeros(Int, 201)
    xc_end = Float64[]
    sizehint!(xc_end, n)
    for _ in 1:n
        prob = PDMPProblem(F_p3!, R_p3!, nu_sir_ph, [1.0], [190, 10, 0], parms_p3, (0.0, 20.0); rng = rng)
        sol = PDMP.solve(prob, CHV(Tsit5()); save_positions = (false, true))
        c[sol.xd[1, end] + 1] += 1
        push!(xc_end, sol.xc[1, end])
    end
    return c, xc_end
end

st_p3_chv = bench_stats(() -> run_p3_chv(20, 301); inner = 20)
println("  PDMP.CHV(Tsit5()) + ph  : $(round(st_p3_chv.ms; digits=4)) ms/rep | $(round(st_p3_chv.kb; digits=1)) KiB/rep")

c_p3, xc_p3 = run_p3_chv(2_000, 3001)
write_hist("/tmp/sellke_ref_pdmp_p3.csv", c_p3, "$(mean(xc_p3)),$(std(xc_p3))")

println("\nPDMP.jl reference run complete.")
