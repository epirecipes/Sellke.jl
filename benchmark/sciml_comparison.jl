# ===========================================================================
# Apples-to-Apples Benchmark: Sellke.jl vs. SciML (Catalyst + JumpProcesses)
# Run with:
#   julia --project=. -e 'using Pkg; Pkg.test(; test_args = ["../benchmark/sciml_comparison.jl"])'
# ===========================================================================

using Catalyst
using Distributions
using Graphs
using JumpProcesses
using Random
using SciMLBase
using Statistics
using Sellke

function bench_stats(f::Function; reps::Int = 5, inner::Int = 1)
    f() # warm up / compile
    GC.gc()
    times_ms = Float64[]
    allocs_kb = Float64[]
    for _ in 1:reps
        t0 = time_ns()
        bytes = @allocated f()
        dt = (time_ns() - t0) / 1e6
        push!(times_ms, dt / inner)
        push!(allocs_kb, bytes / (1024.0 * inner))
    end
    return (ms = median(times_ms), kb = median(allocs_kb))
end

function print_row(name::String, st; ref_ms::Union{Nothing, Float64} = nothing)
    ms_s = lpad(string(round(st.ms; digits = 4)), 9)
    kb_s = lpad(string(round(st.kb; digits = 1)), 8)
    ratio_str = ref_ms === nothing ? "" : "  ($(lpad(string(round(st.ms / ref_ms; digits = 2)), 6))x vs ref)"
    println("  ", rpad(name, 38), " : ", ms_s, " ms/rep | ", kb_s, " KiB/rep", ratio_str)
end

println("==========================================================================")
println("  Sellke.jl vs. SciML (Catalyst.jl + JumpProcesses.jl) Benchmark Suite")
println("==========================================================================")

# ---------------------------------------------------------------------------
# 1. Markov SIR Trajectory Scaling (N = 100, 1000, 10000; R0 = 2.0)
# ---------------------------------------------------------------------------
println("\n[1] Markov SIR Trajectory Scaling (R0 = 2.0, tspan = (0, 80), saveat = [80.0])")
sir = @reaction_network begin
    β / N, S + I --> 2I
    γ, I --> R
end

for (N, n_inner) in ((100, 100), (1_000, 40), (10_000, 10))
    println("\n  --- N = $N (I0 = 5, $n_inner inner reps) ---")
    u0 = [:S => N - 5, :I => 5, :R => 0]
    p  = [:β => 0.4, :γ => 0.2, :N => Float64(N)]

    jprob_dir  = JumpProblem(sir, u0, (0.0, 80.0), p; aggregator = Direct(), save_positions = (false, false))
    jprob_nrm  = JumpProblem(sir, u0, (0.0, 80.0), p; aggregator = NRM(),    save_positions = (false, false))
    prob_cnt   = SellkeProblem(sir, u0, (0.0, 80.0), p; equivalence = :counts)
    prob_cpl   = SellkeProblem(sir, u0, (0.0, 80.0), p; equivalence = :coupled)
    rep_fs     = classify(sir, p)
    u0_vec     = [N - 5, 5, 0]

    s_dir = bench_stats(() -> begin rng = Xoshiro(1); for _ in 1:n_inner; solve(jprob_dir, SSAStepper(); rng = rng); end end; inner = n_inner)
    s_nrm = bench_stats(() -> begin rng = Xoshiro(1); for _ in 1:n_inner; solve(jprob_nrm, SSAStepper(); rng = rng); end end; inner = n_inner)
    s_os  = bench_stats(() -> begin for r in 1:n_inner; solve(prob_cnt, SellkeOrderStat();  noise = SellkeNoise(1, r), saveat = [80.0]); end end; inner = n_inner)
    s_ind = bench_stats(() -> begin for r in 1:n_inner; solve(prob_cpl, SellkeIndividual(); noise = SellkeNoise(1, r), saveat = [80.0]); end end; inner = n_inner)
    s_rtc = bench_stats(() -> begin for r in 1:n_inner; solve(prob_cnt, SellkeRTC();        noise = SellkeNoise(1, r), saveat = [80.0]); end end; inner = n_inner)
    s_fs  = bench_stats(() -> begin for r in 1:n_inner; final_size(rep_fs, u0_vec;          noise = SellkeNoise(1, r)); end end; inner = n_inner)

    print_row("JumpProcesses Direct() [ref]", s_dir)
    print_row("JumpProcesses NRM()",          s_nrm; ref_ms = s_dir.ms)
    print_row("SellkeRTC()",                  s_rtc; ref_ms = s_dir.ms)
    print_row("SellkeOrderStat() (:counts)",  s_os;  ref_ms = s_dir.ms)
    print_row("SellkeIndividual() (:coupled)",s_ind; ref_ms = s_dir.ms)
    print_row("SellkeFinalSize() (time-free)",s_fs;  ref_ms = s_dir.ms)
end

# ---------------------------------------------------------------------------
# 2. Subcritical Large-N Scaling (N = 1,000,000, R0 = 0.6, I0 = 1)
# ---------------------------------------------------------------------------
println("\n[2] Large-N Subcritical Outbreaks (N = 1,000,000, R0 = 0.6, I0 = 1)")
N_sub = 1_000_000
u0_sub = [:S => N_sub - 1, :I => 1, :R => 0]
p_sub  = [:β => 0.12, :γ => 0.2, :N => Float64(N_sub)]
jprob_sub = JumpProblem(sir, u0_sub, (0.0, 200.0), p_sub; aggregator = Direct(), save_positions = (false, false))
prob_sub  = SellkeProblem(sir, u0_sub, (0.0, 200.0), p_sub; equivalence = :counts)
rep_sub   = classify(sir, p_sub)
u0_sub_v  = [N_sub - 1, 1, 0]

s_sub_jp  = bench_stats(() -> begin rng = Xoshiro(2); for _ in 1:200; solve(jprob_sub, SSAStepper(); rng = rng); end end; inner = 200)
s_sub_os  = bench_stats(() -> begin for r in 1:200; solve(prob_sub, SellkeOrderStat(); noise = SellkeNoise(2, r), saveat = [200.0]); end end; inner = 200)
s_sub_rtc = bench_stats(() -> begin for r in 1:200; solve(prob_sub, SellkeRTC();       noise = SellkeNoise(2, r), saveat = [200.0]); end end; inner = 200)
s_sub_fs  = bench_stats(() -> begin for r in 1:200; final_size(rep_sub, u0_sub_v;      noise = SellkeNoise(2, r)); end end; inner = 200)

print_row("JumpProcesses Direct() [ref]", s_sub_jp)
print_row("SellkeRTC()",                  s_sub_rtc; ref_ms = s_sub_jp.ms)
print_row("SellkeOrderStat() (O(1) mem)", s_sub_os;  ref_ms = s_sub_jp.ms)
print_row("SellkeFinalSize() (O(Z))",     s_sub_fs;  ref_ms = s_sub_jp.ms)

# ---------------------------------------------------------------------------
# 3. Non-Exponential Gamma(k) Infectious Period:
#    SciML requires explicit k-stage Erlang chain vs. Sellke single dwell!
# ---------------------------------------------------------------------------
println("\n[3] Non-Exponential Gamma(k) SIR (N = 500, R0 = 2.0): SciML Erlang(k) chain vs. Sellke ~ Gamma(k)")

function make_erlang_sir(k::Int)
    @parameters β γ N
    @variables t
    @species S(t) R(t)
    I_sp = [only(@species $(Symbol(:I, j))(t)) for j in 1:k]
    rxs = Reaction[]
    # S + I_j --> I_1 + I_j for j = 1..k
    for j in 1:k
        if j == 1
            push!(rxs, Reaction(β / N, [S, I_sp[1]], [I_sp[1]], [1, 1], [2]))
        else
            push!(rxs, Reaction(β / N, [S, I_sp[j]], [I_sp[1], I_sp[j]], [1, 1], [1, 1]))
        end
    end
    # I_1 --> I_2 --> ... --> I_k --> R each at rate k * γ
    for j in 1:(k - 1)
        push!(rxs, Reaction(k * γ, [I_sp[j]], [I_sp[j + 1]], [1], [1]))
    end
    push!(rxs, Reaction(k * γ, [I_sp[k]], [R], [1], [1]))
    @named rn = ReactionSystem(rxs, t, vcat([S], I_sp, [R]), [β, γ, N])
    return complete(rn), I_sp
end

sir_gam = @sellke_network begin
    @parameters β γ k_sh N
    β / N, S + I --> 2I
    ~ Gamma(k_sh, 1 / (k_sh * γ)), I --> R
end

for k in (3, 10, 20)
    println("\n  --- Gamma(k = $k) infectious period (N = 500, I0 = 5, 30 inner reps) ---")
    rn_er, I_sp = make_erlang_sir(k)
    u0_er = Pair{Any, Int}[rn_er.S => 495, I_sp[1] => 5, rn_er.R => 0]
    for j in 2:k
        push!(u0_er, I_sp[j] => 0)
    end
    p_er = [:β => 0.4, :γ => 0.2, :N => 500.0]

    jprob_er_dir  = JumpProblem(rn_er, u0_er, (0.0, 100.0), p_er; aggregator = Direct(),        save_positions = (false, false))
    jprob_er_sdir = JumpProblem(rn_er, u0_er, (0.0, 100.0), p_er; aggregator = SortingDirect(), save_positions = (false, false))

    p_sk = [:β => 0.4, :γ => 0.2, :k_sh => Float64(k), :N => 500.0]
    u0_sk = [:S => 495, :I => 5, :R => 0]
    prob_sk_cnt = SellkeProblem(sir_gam, u0_sk, (0.0, 100.0), p_sk; equivalence = :counts)
    prob_sk_cpl = SellkeProblem(sir_gam, u0_sk, (0.0, 100.0), p_sk; equivalence = :coupled)
    rep_sk      = classify(sir_gam, p_sk)

    s_er_dir  = bench_stats(() -> begin rng = Xoshiro(3); for _ in 1:30; solve(jprob_er_dir,  SSAStepper(); rng = rng); end end; inner = 30)
    s_er_sdir = bench_stats(() -> begin rng = Xoshiro(3); for _ in 1:30; solve(jprob_er_sdir, SSAStepper(); rng = rng); end end; inner = 30)
    s_sk_os   = bench_stats(() -> begin for r in 1:30; solve(prob_sk_cnt, SellkeOrderStat();  noise = SellkeNoise(3, r), saveat = [100.0]); end end; inner = 30)
    s_sk_ind  = bench_stats(() -> begin for r in 1:30; solve(prob_sk_cpl, SellkeIndividual(); noise = SellkeNoise(3, r), saveat = [100.0]); end end; inner = 30)
    s_sk_fs   = bench_stats(() -> begin for r in 1:30; final_size(rep_sk, [495, 5, 0];        noise = SellkeNoise(3, r)); end end; inner = 30)

    print_row("JumpProcesses Erlang($k) Direct [ref]", s_er_dir)
    print_row("JumpProcesses Erlang($k) SortingDir",   s_er_sdir; ref_ms = s_er_dir.ms)
    print_row("SellkeOrderStat() ~ Gamma($k)",         s_sk_os;   ref_ms = s_er_dir.ms)
    print_row("SellkeIndividual() ~ Gamma($k)",        s_sk_ind;  ref_ms = s_er_dir.ms)
    print_row("SellkeFinalSize() ~ Gamma($k)",         s_sk_fs;   ref_ms = s_er_dir.ms)
end

# ---------------------------------------------------------------------------
# 4. Multi-Type Stratified WAIFW Mixing (K = 5 age classes, 25 inf + 5 rec rxns)
# ---------------------------------------------------------------------------
println("\n[4] Multi-Type WAIFW Model (K = 5 age classes, N = 1,000, 30 reactions)")
function make_waifw(K::Int)
    @parameters β γ N_c
    @variables t
    S_sp = [only(@species $(Symbol(:S, j))(t)) for j in 1:K]
    I_sp = [only(@species $(Symbol(:I, j))(t)) for j in 1:K]
    R_sp = [only(@species $(Symbol(:R, j))(t)) for j in 1:K]
    rxs = Reaction[]
    for a in 1:K, b in 1:K
        w = a == b ? 0.6 : 0.4 / max(1, K - 1)
        if a == b
            push!(rxs, Reaction((w * β) / N_c, [S_sp[a], I_sp[b]], [I_sp[a]], [1, 1], [2]))
        else
            push!(rxs, Reaction((w * β) / N_c, [S_sp[a], I_sp[b]], [I_sp[a], I_sp[b]], [1, 1], [1, 1]))
        end
    end
    for a in 1:K
        push!(rxs, Reaction(γ, [I_sp[a]], [R_sp[a]], [1], [1]))
    end
    @named rn = ReactionSystem(rxs, t, vcat(S_sp, I_sp, R_sp), [β, γ, N_c])
    return complete(rn), S_sp, I_sp, R_sp
end

K_w = 5
rn_w, Sw, Iw, Rw = make_waifw(K_w)
u0_w = Pair{Any, Int}[]
for a in 1:K_w
    push!(u0_w, Sw[a] => (a == 1 ? 195 : 200))
    push!(u0_w, Iw[a] => (a == 1 ? 5 : 0))
    push!(u0_w, Rw[a] => 0)
end
p_w = [:β => 0.45, :γ => 0.2, :N_c => 200.0]

jp_w_dir  = JumpProblem(rn_w, u0_w, (0.0, 100.0), p_w; aggregator = Direct(),        save_positions = (false, false))
jp_w_sdir = JumpProblem(rn_w, u0_w, (0.0, 100.0), p_w; aggregator = SortingDirect(), save_positions = (false, false))
prob_w_cnt = SellkeProblem(rn_w, u0_w, (0.0, 100.0), p_w; equivalence = :counts)
prob_w_cpl = SellkeProblem(rn_w, u0_w, (0.0, 100.0), p_w; equivalence = :coupled)

s_w_dir  = bench_stats(() -> begin rng = Xoshiro(4); for _ in 1:25; solve(jp_w_dir,  SSAStepper(); rng = rng); end end; inner = 25)
s_w_sdir = bench_stats(() -> begin rng = Xoshiro(4); for _ in 1:25; solve(jp_w_sdir, SSAStepper(); rng = rng); end end; inner = 25)
s_w_rtc  = bench_stats(() -> begin for r in 1:25; solve(prob_w_cnt, SellkeRTC();        noise = SellkeNoise(4, r), saveat = [100.0]); end end; inner = 25)
s_w_os   = bench_stats(() -> begin for r in 1:25; solve(prob_w_cnt, SellkeOrderStat();  noise = SellkeNoise(4, r), saveat = [100.0]); end end; inner = 25)
s_w_ind  = bench_stats(() -> begin for r in 1:25; solve(prob_w_cpl, SellkeIndividual(); noise = SellkeNoise(4, r), saveat = [100.0]); end end; inner = 25)
s_w_fs   = bench_stats(() -> begin for r in 1:25; final_size(prob_w_cpl;                noise = SellkeNoise(4, r)); end end; inner = 25)

print_row("JumpProcesses Direct() [ref]", s_w_dir)
print_row("JumpProcesses SortingDirect()",s_w_sdir; ref_ms = s_w_dir.ms)
print_row("SellkeRTC()",                  s_w_rtc;  ref_ms = s_w_dir.ms)
print_row("SellkeOrderStat()",            s_w_os;   ref_ms = s_w_dir.ms)
print_row("SellkeIndividual()",           s_w_ind;  ref_ms = s_w_dir.ms)
print_row("SellkeFinalSize() (time-free)",s_w_fs;   ref_ms = s_w_dir.ms)

# ---------------------------------------------------------------------------
# 5. Endemic SIRS (N = 500, T = 200)
# ---------------------------------------------------------------------------
println("\n[5] Endemic SIRS (N = 500, R0 = 2.5, ω = 0.05, tspan = (0, 200))")
sirs = @reaction_network begin
    β / N, S + I --> 2I
    γ, I --> R
    ω, R --> S
end
u0_sirs = [:S => 480, :I => 20, :R => 0]
p_sirs  = [:β => 0.5, :γ => 0.2, :ω => 0.05, :N => 500.0]

jp_sirs   = JumpProblem(sirs, u0_sirs, (0.0, 200.0), p_sirs; aggregator = Direct(), save_positions = (false, false))
prob_sirs = SellkeProblem(sirs, u0_sirs, (0.0, 200.0), p_sirs; equivalence = :counts)

s_sirs_jp  = bench_stats(() -> begin rng = Xoshiro(5); for _ in 1:15; solve(jp_sirs, SSAStepper(); rng = rng); end end; inner = 15)
s_sirs_rtc = bench_stats(() -> begin for r in 1:15; solve(prob_sirs, SellkeRTC();        noise = SellkeNoise(5, r), saveat = [200.0]); end end; inner = 15)
s_sirs_os  = bench_stats(() -> begin for r in 1:15; solve(prob_sirs, SellkeOrderStat();  noise = SellkeNoise(5, r), saveat = [200.0]); end end; inner = 15)
s_sirs_ind = bench_stats(() -> begin for r in 1:15; solve(prob_sirs, SellkeIndividual(); noise = SellkeNoise(5, r), saveat = [200.0]); end end; inner = 15)

print_row("JumpProcesses Direct() [ref]", s_sirs_jp)
print_row("SellkeRTC()",                  s_sirs_rtc; ref_ms = s_sirs_jp.ms)
print_row("SellkeOrderStat()",            s_sirs_os;  ref_ms = s_sirs_jp.ms)
print_row("SellkeIndividual()",           s_sirs_ind; ref_ms = s_sirs_jp.ms)

# ---------------------------------------------------------------------------
# 6. Time-Varying Seasonal SIR (T11):
#    JumpProcesses.Coevolve (VariableRateJump) vs. SellkeHybrid inverters
# ---------------------------------------------------------------------------
println("\n[6] Seasonal Forcing SIR (T11: β(1 + ε cos(ν t)), N = 200, T = 15)")
seasonal_sir = @reaction_network begin
    β * (1 + ε * cos(ν * t)) / N, S + I --> 2I
    γ, I --> R
end
β_s, ε_s, ν_s, γ_s, N_s = 0.5, 0.7, 0.8, 0.2, 200.0
T_s = 15.0
u0_s = [:S => 190, :I => 10, :R => 0]
p_s  = [:β => β_s, :ε => ε_s, :ν => ν_s, :γ => γ_s, :N => N_s]
prob_seas = SellkeProblem(seasonal_sir, u0_s, (0.0, T_s), p_s; equivalence = :counts)

dprob_coev = DiscreteProblem([190, 10, 0], (0.0, T_s))
vrj_inf = VariableRateJump(
    (u, p, t) -> (β_s * (1.0 + ε_s * cos(ν_s * t)) / N_s) * u[1] * u[2],
    integrator -> (integrator.u[1] -= 1; integrator.u[2] += 1);
    lrate = (u, p, t) -> (β_s * (1.0 - ε_s) / N_s) * u[1] * u[2],
    urate = (u, p, t) -> (β_s * (1.0 + ε_s) / N_s) * u[1] * u[2],
    rateinterval = (u, p, t) -> T_s,
)
crj_rec = ConstantRateJump(
    (u, p, t) -> γ_s * u[2],
    integrator -> (integrator.u[2] -= 1; integrator.u[3] += 1),
)
jp_coev = JumpProblem(dprob_coev, Coevolve(), vrj_inf, crj_rec;
                      dependencies = JumpDependencies(; dep_graph = [[1, 2], [1, 2]]),
                      save_positions = (false, false))

cum_h_s = (u, g_id, t1, t2) -> u[2] == 0 ? 0.0 : (β_s * u[2] / N_s) * ((t2 - t1) + (ε_s / ν_s) * (sin(ν_s * t2) - sin(ν_s * t1)))
alg_cal  = SellkeHybrid(CalendarTimeInversion(abstol = 1e-8, reltol = 1e-6))
alg_ana  = SellkeHybrid(AnalyticInversion(cum_h_s))
alg_quad = SellkeHybrid(QuadratureInversion(abstol = 1e-8, reltol = 1e-6))
alg_chv  = SellkeHybrid(CHVInversion(phantom_rate = 0.2, abstol = 1e-8, reltol = 1e-6))
alg_thin = SellkeHybrid(ThinningInversion((xc, u, t1, t2) -> (β_s * (1 + ε_s) / N_s) * u[1] * u[2] + 1e-9))

s_coev = bench_stats(() -> begin rng = Xoshiro(6); for _ in 1:25; solve(jp_coev, SSAStepper(); rng = rng); end end; inner = 25)
s_thin = bench_stats(() -> begin for r in 1:25; solve(prob_seas, alg_thin; noise = SellkeNoise(6, r), saveat = [T_s]); end end; inner = 25)
s_ana  = bench_stats(() -> begin for r in 1:25; solve(prob_seas, alg_ana;  noise = SellkeNoise(6, r), saveat = [T_s]); end end; inner = 25)
s_cal  = bench_stats(() -> begin for r in 1:25; solve(prob_seas, alg_cal;  noise = SellkeNoise(6, r), saveat = [T_s]); end end; inner = 25)
s_chv  = bench_stats(() -> begin for r in 1:25; solve(prob_seas, alg_chv;  noise = SellkeNoise(6, r), saveat = [T_s]); end end; inner = 25)
s_quad = bench_stats(() -> begin for r in 1:25; solve(prob_seas, alg_quad; noise = SellkeNoise(6, r), saveat = [T_s]); end end; inner = 25)

print_row("JumpProcesses Coevolve() [ref]", s_coev)
print_row("SellkeHybrid(ThinningInversion)",s_thin; ref_ms = s_coev.ms)
print_row("SellkeHybrid(AnalyticInversion)",s_ana;  ref_ms = s_coev.ms)
print_row("SellkeHybrid(CalendarTime)",     s_cal;  ref_ms = s_coev.ms)
print_row("SellkeHybrid(CHVInversion)",     s_chv;  ref_ms = s_coev.ms)
print_row("SellkeHybrid(Quadrature/QuadGK)",s_quad; ref_ms = s_coev.ms)

# ---------------------------------------------------------------------------
# 7. Contact Network SIR (Watts–Strogatz graph):
#    Explicit per-edge MassActionJump (JumpProcesses) vs. SellkeNetwork
# ---------------------------------------------------------------------------
println("\n[7] Contact Network SIR (Watts–Strogatz, mean degree = 6, R0 ≈ 2.0)")
rn_net = @reaction_network begin
    β, S + I --> 2I
    γ, I --> R
end

function build_network_jumpproblem(g::SimpleGraph, β_e::Float64, γ_n::Float64, init_inf::Vector{Int}, agg)
    N = nv(g)
    # State vector of length 2N: u[1:N] = S_i ∈ {0,1}, u[N+1:2N] = I_i ∈ {0,1}
    u0 = zeros(Int, 2N)
    for i in 1:N
        u0[i] = 1
    end
    for j in init_inf
        u0[j] = 0
        u0[N + j] = 1
    end

    rates = Float64[]
    react_stoich = Vector{Vector{Pair{Int, Int}}}()
    net_stoich   = Vector{Vector{Pair{Int, Int}}}()

    # Directed transmission jump for each oriented edge (j -> i): S_i + I_j -> 2 I (S_i: -1, I_i: +1)
    for e in edges(g)
        u, v = src(e), dst(e)
        push!(rates, β_e)
        push!(react_stoich, [v => 1, N + u => 1])
        push!(net_stoich,   [v => -1, N + v => 1])
        push!(rates, β_e)
        push!(react_stoich, [u => 1, N + v => 1])
        push!(net_stoich,   [u => -1, N + u => 1])
    end
    # Recovery jump per node: I_i -> R_i
    for i in 1:N
        push!(rates, γ_n)
        push!(react_stoich, [N + i => 1])
        push!(net_stoich,   [N + i => -1])
    end

    maj = MassActionJump(rates, react_stoich, net_stoich)
    dprob = DiscreteProblem(u0, (0.0, 100.0))
    return JumpProblem(dprob, agg, maj; save_positions = (false, false))
end

for N_g in (100, 500)
    println("\n  --- Watts–Strogatz N = $N_g, d_bar = 6 (20 inner reps) ---")
    g = Graphs.watts_strogatz(N_g, 6, 0.15; seed = 77)
    β_e = 2.0 * 0.2 / 6.0
    γ_n = 0.2
    init_inf = [1, 2, 3]

    t_setup_jp = @elapsed jp_g_sdir = build_network_jumpproblem(g, β_e, γ_n, init_inf, SortingDirect())
    jp_g_rssa = build_network_jumpproblem(g, β_e, γ_n, init_inf, RSSA())

    t_setup_sk = @elapsed begin
        net_c = NetworkContact(g)
        prob_g = SellkeProblem(rn_net, [:S => N_g - 3, :I => 3, :R => 0], (0.0, 100.0), [:β => β_e, :γ => γ_n])
        alg_g  = SellkeNetwork(net_c; initial_infected = init_inf)
    end
    println("  Setup time: JumpProblem(SortingDirect) = $(round(1000 * t_setup_jp; digits = 2)) ms  vs.  SellkeNetwork = $(round(1000 * t_setup_sk; digits = 2)) ms")

    s_g_sdir = bench_stats(() -> begin rng = Xoshiro(7); for _ in 1:20; solve(jp_g_sdir, SSAStepper(); rng = rng); end end; inner = 20)
    s_g_rssa = bench_stats(() -> begin rng = Xoshiro(7); for _ in 1:20; solve(jp_g_rssa, SSAStepper(); rng = rng); end end; inner = 20)
    s_g_sk   = bench_stats(() -> begin for r in 1:20; solve(prob_g, alg_g; noise = SellkeNoise(7, r), saveat = [100.0]); end end; inner = 20)

    print_row("JumpProcesses MassAction SortingDir [ref]", s_g_sdir)
    print_row("JumpProcesses MassAction RSSA()",          s_g_rssa; ref_ms = s_g_sdir.ms)
    print_row("SellkeNetwork() (Bootsma-van Boven)",      s_g_sk;   ref_ms = s_g_sdir.ms)
end

println("\n==========================================================================")
println("  Benchmark Suite Complete.")
println("==========================================================================")
