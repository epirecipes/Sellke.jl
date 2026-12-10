# ===========================================================================
# Reference Benchmarks & Parity Histograms: DelaySSAToolkit.jl (v0.2.6)
# Run with:
#   julia --project=benchmark/env_delay benchmark/run_delay_ref.jl
# ===========================================================================

using DelaySSAToolkit
using Distributions
using JumpProcesses
using Random
using Statistics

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

function write_hist(path::String, counts::Vector{Int})
    open(path, "w") do io
        println(io, join(counts, ","))
    end
end

println("=== DelaySSAToolkit.jl (v0.2.6) Reference Benchmarks ===")

# ---------------------------------------------------------------------------
# D1. Fixed / Dirac(5.0) Infectious Period SIR (N = 100 & N = 500, I0 = 5, β = 0.45)
# ---------------------------------------------------------------------------
for (N_d, n_in) in ((100, 60), (500, 30))
    println("\n[D1] Fixed/Dirac(5.0) SIR (N = $N_d, I0 = 5, β = 0.45)")
    β_d, τ_d = 0.45, 5.0
    maj = MassActionJump([β_d / N_d], [[1 => 1, 2 => 1]], [[1 => -1, 2 => 1]])
    jset = JumpSet(maj)
    dprob = DiscreteProblem([N_d - 5, 5, 0], (0.0, 150.0))

    delay_trigger = Dict(1 => [1 => τ_d])
    delay_complete = Dict(1 => [2 => -1, 3 => 1])
    delay_interrupt = Dict{Int, Any}()
    djs = DelayJumpSet(delay_trigger, delay_complete, delay_interrupt)
    de_chan0 = [fill(τ_d, 5)]

    for (name, agg) in [("DelayRejection()", DelayRejection()),
                        ("DelayDirect()",    DelayDirect()),
                        ("DelayMNRM()",      DelayMNRM())]
        djprob = DelayJumpProblem(dprob, agg, jset, djs, de_chan0; save_positions = (false, false), save_delay_channel = false, rng = Xoshiro(41))
        st = bench_stats(() -> begin
            for _ in 1:n_in
                solve(djprob, SSAStepper())
            end
        end; inner = n_in)
        println("  ", rpad(name, 26), ": ", lpad(string(round(st.ms; digits = 4)), 9),
                " ms/rep | ", lpad(string(round(st.kb; digits = 1)), 8), " KiB/rep")
    end

    if N_d == 100
        djprob = DelayJumpProblem(dprob, DelayDirect(), jset, djs, de_chan0; save_positions = (false, false), save_delay_channel = false, rng = Xoshiro(4109))
        c_d1 = zeros(Int, 96)
        for _ in 1:5_000
            sol = solve(djprob, SSAStepper())
            c_d1[(95 - Int(sol.u[end][1])) + 1] += 1
        end
        write_hist("/tmp/sellke_ref_delay_d1.csv", c_d1)
    end
end

# ---------------------------------------------------------------------------
# D2. Continuous Weibull(2.5, 5.0) Infectious Period SIR (N = 500 & parity at N = 100)
# ---------------------------------------------------------------------------
println("\n[D2] Continuous Weibull(2.5, 5.0) SIR (N = 500, I0 = 5, β = 0.45)")
dist_w = Weibull(2.5, 5.0)

function make_weibull_sir_djprob(N_d::Int, agg, rng_init::AbstractRNG)
    maj = MassActionJump([0.45 / N_d], [[1 => 1, 2 => 1]], [[1 => -1, 2 => 1]])
    dprob = DiscreteProblem([N_d - 5, 5, 0], (0.0, 150.0))
    trig_fn = (integrator, rng) -> begin
        append!(integrator.de_chan[1], rand(rng, dist_w))
        nothing
    end
    djs = DelayJumpSet(Dict(1 => trig_fn), Dict(1 => [2 => -1, 3 => 1]), Dict{Int, Any}())
    de_chan0 = [rand(rng_init, dist_w, 5)]
    return DelayJumpProblem(dprob, agg, JumpSet(maj), djs, de_chan0; save_positions = (false, false), save_delay_channel = false, rng = rng_init)
end

for (name, agg) in [("DelayRejection()", DelayRejection()),
                    ("DelayDirect()",    DelayDirect()),
                    ("DelayMNRM()",      DelayMNRM())]
    st = bench_stats(() -> begin
        rng = Xoshiro(42)
        for _ in 1:30
            djprob = make_weibull_sir_djprob(500, agg, rng)
            solve(djprob, SSAStepper())
        end
    end; inner = 30)
    println("  ", rpad(name, 26), ": ", lpad(string(round(st.ms; digits = 4)), 9),
            " ms/rep | ", lpad(string(round(st.kb; digits = 1)), 8), " KiB/rep")
end

# Parity histogram at N = 100 (M = 5,000, fresh random Weibull initial infectives per replicate!)
let rng = Xoshiro(4209)
    c_d2 = zeros(Int, 96)
    for _ in 1:5_000
        djprob = make_weibull_sir_djprob(100, DelayDirect(), rng)
        sol = solve(djprob, SSAStepper())
        c_d2[(95 - Int(sol.u[end][1])) + 1] += 1
    end
    write_hist("/tmp/sellke_ref_delay_d2.csv", c_d2)
end

# ---------------------------------------------------------------------------
# D3. Chained Non-Exponential SEIR (Gamma(3) latent + Weibull(2, 5) infectious)
# ---------------------------------------------------------------------------
println("\n[D3] Chained Non-Exponential SEIR (Gamma(3) latent + Weibull(2, 5) infectious, N = 500)")
dist_e = Gamma(3.0, 1.0 / (3.0 * 0.25))
dist_i = Weibull(2.0, 5.0)

function make_seir_djprob(N_d::Int, t_end::Float64, agg, rng_init::AbstractRNG)
    # Species order: [S=1, E=2, I=3, R=4]
    maj = MassActionJump([0.45 / N_d], [[1 => 1, 3 => 1]], [[1 => -1, 2 => 1]])
    dprob = DiscreteProblem([N_d - 5, 0, 5, 0], (0.0, t_end))

    trig_e = (integrator, rng) -> begin
        append!(integrator.de_chan[1], rand(rng, dist_e))
        nothing
    end
    comp_e_to_i = (integrator, rng) -> begin
        integrator.u[2] -= 1
        integrator.u[3] += 1
        append!(integrator.de_chan[2], rand(rng, dist_i))
        nothing
    end
    djs = DelayJumpSet(
        Dict(1 => trig_e),
        Dict(1 => comp_e_to_i, 2 => [3 => -1, 4 => 1]),
        Dict{Int, Any}(),
    )
    de_chan0 = [Float64[], rand(rng_init, dist_i, 5)]
    return DelayJumpProblem(dprob, agg, JumpSet(maj), djs, de_chan0; save_positions = (false, false), save_delay_channel = false, rng = rng_init)
end

for (name, agg) in [("DelayRejection()", DelayRejection()),
                    ("DelayDirect()",    DelayDirect()),
                    ("DelayMNRM()",      DelayMNRM())]
    st = bench_stats(() -> begin
        rng = Xoshiro(43)
        for _ in 1:30
            djprob = make_seir_djprob(500, 200.0, agg, rng)
            solve(djprob, SSAStepper())
        end
    end; inner = 30)
    println("  ", rpad(name, 26), ": ", lpad(string(round(st.ms; digits = 4)), 9),
            " ms/rep | ", lpad(string(round(st.kb; digits = 1)), 8), " KiB/rep")
end

# Transient parity histogram at N = 100, t = 25.0 (M = 5,000)
let rng = Xoshiro(4309)
    c_d3 = zeros(Int, 96)
    for _ in 1:5_000
        djprob = make_seir_djprob(100, 25.0, DelayDirect(), rng)
        sol = solve(djprob, SSAStepper())
        c_d3[(95 - Int(sol.u[end][1])) + 1] += 1
    end
    write_hist("/tmp/sellke_ref_delay_d3.csv", c_d3)
end

println("\nDelaySSAToolkit.jl reference run complete.")
