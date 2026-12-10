# ===========================================================================
# Independent Exact Analytical & Finite-State CTMC Oracles (ADR-008)
# Never calls Sellke.jl internals.
# ===========================================================================

using LinearAlgebra
using Distributions

"""
Exact Markov frequency-dependent SIR final-size PMF via embedded jump chain DP.
`n` initial susceptibles, `m` initial infectives, `N = n + m`, `R0 = β / γ`.
Returns `pz` of length `n + 1` where `pz[z + 1] = P(Z = z)`.
"""
function sir_final_size_exact_dp(n::Int, m::Int, R0::Float64)
    N = n + m
    P = zeros(Float64, n + 1, N + 1) # P[s+1, i+1] = P(visit state (s, i))
    P[n + 1, m + 1] = 1.0
    pz = zeros(Float64, n + 1)
    for s in n:-1:0
        pinf = (R0 * s) / (R0 * s + N)
        for i in (N - s):-1:1
            w = P[s + 1, i + 1]
            w == 0.0 && continue
            P[s + 1, i] += w * (1.0 - pinf)        # recovery: (s, i) -> (s, i - 1)
            s > 0 && (P[s, i + 2] += w * pinf)     # infection: (s, i) -> (s - 1, i + 1)
        end
        pz[n - s + 1] = P[s + 1, 1]
    end
    return pz
end

"""
Exact `Rational{BigInt}` Ball (1986) triangular system solver for Gamma(k, scale = 1/(k*γ))
infectious periods with rational parameters. Zero floating-point ill-conditioning!
"""
function ball_final_size_exact_rational(n::Int, m::Int, β_in::Rational,
                                        N_in::Rational, k_shape::Int,
                                        γ_in::Rational)
    β = Rational{BigInt}(β_in)
    N = Rational{BigInt}(N_in)
    γ = Rational{BigInt}(γ_in)
    # ϕ(θ) = (1 + θ / (k * γ))^(-k)
    ϕ(θ::Rational{BigInt}) = (1 + θ // (BigInt(k_shape) * γ))^(-k_shape)
    pz = Vector{Rational{BigInt}}(undef, n + 1)
    for l in 0:n
        θ = β * Rational{BigInt}(n - l) // N
        ϕθ = ϕ(θ)
        rhs = Rational{BigInt}(binomial(BigInt(n), BigInt(l)))
        acc = Rational{BigInt}(0)
        for k in 0:(l - 1)
            acc += Rational{BigInt}(binomial(BigInt(n - k), BigInt(l - k))) * pz[k + 1] // (ϕθ^(k + m))
        end
        pz[l + 1] = (rhs - acc) * (ϕθ^(l + m))
    end
    return Float64.(pz), pz
end

"""
High-precision `BigFloat` Ball (1986) triangular system solver for arbitrary Laplace
transform `ϕ(θ::BigFloat) -> BigFloat` (e.g., Dirac(1/γ): `θ -> exp(-θ / γ)`).
"""
function ball_final_size_exact_bigfloat(n::Int, m::Int, β::Real, N::Real, ϕ;
                                        bits::Int = 1024)
    return setprecision(BigFloat, bits) do
        βb = BigFloat(β)
        Nb = BigFloat(N)
        pz = Vector{BigFloat}(undef, n + 1)
        for l in 0:n
            θ = βb * BigFloat(n - l) / Nb
            ϕθ = ϕ(θ)
            rhs = BigFloat(binomial(BigInt(n), BigInt(l)))
            acc = zero(BigFloat)
            for k in 0:(l - 1)
                acc += BigFloat(binomial(BigInt(n - k), BigInt(l - k))) * pz[k + 1] / (ϕθ^(k + m))
            end
            pz[l + 1] = (rhs - acc) * (ϕθ^(l + m))
        end
        return Float64.(pz)
    end
end

"""
Build an independent finite-state dense CTMC generator `Q` over `states`.
`transitions(state)` returns an iterable of `(next_state, rate)` pairs.
"""
function build_ctmc_generator(states::Vector{S}, transitions) where {S}
    n = length(states)
    idx = Dict{S, Int}(s => i for (i, s) in enumerate(states))
    Q = zeros(Float64, n, n)
    for (i, st) in enumerate(states)
        row_sum = 0.0
        for (nxt, rate) in transitions(st)
            rate <= 0.0 && continue
            j = idx[nxt]
            if j != i
                Q[i, j] += rate
                row_sum += rate
            end
        end
        Q[i, i] = -row_sum
    end
    return Q, idx
end

"""
Exact transient state distribution `p(t) = p0' * exp(t * Q)` via dense matrix exponential.
"""
function ctmc_transient_pmf(Q::Matrix{Float64}, p0::Vector{Float64}, t::Float64)
    P = exp(t * Q)
    return vec(p0' * P)
end

"""
Exact absorption probabilities `(I - P_TT) \\ P_TA` from the embedded discrete-time jump chain
of generator `Q`. Returns `(absorbing_indices, B)` where `B[i, a]` is the probability of
eventually absorbing in `absorbing_indices[a]` starting from state `i`.
"""
function ctmc_absorption_probs(Q::Matrix{Float64})
    n = size(Q, 1)
    exit_rates = [-Q[i, i] for i in 1:n]
    abs_idx = [i for i in 1:n if exit_rates[i] == 0.0]
    tr_idx  = [i for i in 1:n if exit_rates[i] > 0.0]
    nT = length(tr_idx)
    nA = length(abs_idx)

    P_TT = zeros(Float64, nT, nT)
    P_TA = zeros(Float64, nT, nA)
    for (ti, i) in enumerate(tr_idx)
        r = exit_rates[i]
        for (tj, j) in enumerate(tr_idx)
            i != j && (P_TT[ti, tj] = Q[i, j] / r)
        end
        for (ai, a) in enumerate(abs_idx)
            P_TA[ti, ai] = Q[i, a] / r
        end
    end

    B_T = (Matrix{Float64}(I, nT, nT) - P_TT) \ P_TA
    B_full = zeros(Float64, n, nA)
    for (ti, i) in enumerate(tr_idx)
        B_full[i, :] .= B_T[ti, :]
    end
    for (ai, a) in enumerate(abs_idx)
        B_full[a, ai] = 1.0
    end
    return abs_idx, B_full
end

"""
Exact small-N Markov SIR CTMC oracle over `(S, I)` with `R = N - S - I`.
"""
function sir_ctmc_oracle(N::Int, β::Float64, γ::Float64)
    states = Tuple{Int, Int}[]
    for s in 0:N, i in 0:(N - s)
        push!(states, (s, i))
    end
    transitions = function ((s, i),)
        out = Tuple{Tuple{Int, Int}, Float64}[]
        if s > 0 && i > 0
            push!(out, ((s - 1, i + 1), β * s * i / N))
        end
        if i > 0
            push!(out, ((s, i - 1), γ * i))
        end
        return out
    end
    Q, idx = build_ctmc_generator(states, transitions)
    return states, Q, idx
end


"""
Exact small-N Markov SIS birth-death CTMC oracle on `I ∈ 0:N` (with optional external
importation rate `μ_ext * (N - I)`).
"""
function sis_ctmc_oracle(N::Int, β::Float64, γ::Float64; μ_ext::Float64 = 0.0)
    states = collect(0:N)
    transitions = function (i::Int)
        out = Tuple{Int, Float64}[]
        if i < N
            rate_up = (β * i / N + μ_ext) * (N - i)
            rate_up > 0.0 && push!(out, (i + 1, rate_up))
        end
        if i > 0
            push!(out, (i - 1, γ * i))
        end
        return out
    end
    Q, idx = build_ctmc_generator(states, transitions)
    return states, Q, idx
end


"""
Exact immigration-death transient PMF at time `t` for `∅ --λ--> A`, `A --μ--> ∅`:
convolution of `Binomial(A0, exp(-μt))` and `Poisson((λ/μ)*(1 - exp(-μt)))`.
"""
function immigration_death_pmf(A0::Int, λ::Float64, μ::Float64, t::Float64, kmax::Int)
    p_surv = exp(-μ * t)
    pois_mean = (λ / μ) * (1.0 - p_surv)
    bdist = Binomial(A0, p_surv)
    pdist = Poisson(pois_mean)
    pmf = zeros(Float64, kmax + 1)
    for k in 0:kmax
        s = 0.0
        for b in 0:min(A0, k)
            s += pdf(bdist, b) * pdf(pdist, k - b)
        end
        pmf[k + 1] = s
    end
    return pmf
end

"""
Pooled Pearson chi-squared goodness-of-fit p-value and total variation distance against
exact `probs` (pooling tail/low-count bins until every expected count >= `min_expected`).
"""
function pooled_chisq_gof(counts::Vector{Int}, probs::Vector{Float64}; min_expected::Float64 = 5.0)
    M = sum(counts)
    @assert length(counts) == length(probs)
    # Total variation distance on unpooled bins
    emp = counts ./ M
    tv = 0.5 * sum(abs.(emp .- probs))

    # Pool bins with expected count < min_expected
    pooled_obs = Float64[]
    pooled_exp = Float64[]
    acc_o = 0.0
    acc_e = 0.0
    for i in eachindex(counts)
        acc_o += counts[i]
        acc_e += M * probs[i]
        if acc_e >= min_expected
            push!(pooled_obs, acc_o)
            push!(pooled_exp, acc_e)
            acc_o = 0.0
            acc_e = 0.0
        end
    end
    if acc_e > 0.0
        if isempty(pooled_exp)
            push!(pooled_obs, acc_o)
            push!(pooled_exp, acc_e)
        else
            pooled_obs[end] += acc_o
            pooled_exp[end] += acc_e
        end
    end

    df = length(pooled_exp) - 1
    if df <= 0
        return (pval = 1.0, stat = 0.0, df = 0, tv = tv)
    end
    stat = sum((pooled_obs[i] - pooled_exp[i])^2 / pooled_exp[i] for i in eachindex(pooled_exp))
    pval = ccdf(Chisq(df), stat)
    return (pval = pval, stat = stat, df = df, tv = tv)
end

"""
Two-sample pooled Pearson chi-squared test comparing two empirical count histograms
(e.g., `SellkeRTC` vs. `JumpProcesses` `SSAStepper`).
"""
function two_sample_chisq(c1::Vector{Int}, c2::Vector{Int}; min_expected::Float64 = 5.0)
    @assert length(c1) == length(c2)
    N1 = sum(c1)
    N2 = sum(c2)
    Ntot = N1 + N2
    tv = 0.5 * sum(abs.(c1 ./ N1 .- c2 ./ N2))

    # Pool columns where min expected count across the two rows < min_expected
    p1 = Float64[]
    p2 = Float64[]
    a1 = 0.0
    a2 = 0.0
    for i in eachindex(c1)
        a1 += c1[i]
        a2 += c2[i]
        col = a1 + a2
        e1 = col * N1 / Ntot
        e2 = col * N2 / Ntot
        if min(e1, e2) >= min_expected
            push!(p1, a1)
            push!(p2, a2)
            a1 = 0.0
            a2 = 0.0
        end
    end
    if a1 + a2 > 0.0
        if isempty(p1)
            push!(p1, a1)
            push!(p2, a2)
        else
            p1[end] += a1
            p2[end] += a2
        end
    end

    df = length(p1) - 1
    df <= 0 && return (pval = 1.0, stat = 0.0, df = 0, tv = tv)
    stat = 0.0
    for i in eachindex(p1)
        col = p1[i] + p2[i]
        e1 = col * N1 / Ntot
        e2 = col * N2 / Ntot
        stat += (p1[i] - e1)^2 / e1 + (p2[i] - e2)^2 / e2
    end
    return (pval = ccdf(Chisq(df), stat), stat = stat, df = df, tv = tv)
end

# ---------------------------------------------------------------------------
# Independent Erlang / Phase-Type CTMC Trajectory Oracles (Milestone 2 / ADR-008)
# Never call Sellke.jl's compiler or DSL!
# ---------------------------------------------------------------------------

"""
Independent exact dense CTMC generator for small-N SIR with Erlang(k, 1/(k*γ))
infectious period: explicit k-stage chain I_1 -> I_2 -> ... -> I_k -> R, each at
rate k*γ, infection rate (β/N) * S * (I_1 + ... + I_k).
State tuple is `(S, I_1, ..., I_k)` with `S + sum(I_j) <= N`.
"""
function erlang_sir_ctmc_oracle(N::Int, k::Int, β::Float64, γ::Float64)
    states = Vector{NTuple{k + 1, Int}}()
    function gen!(cur::Vector{Int}, rem::Int, depth::Int)
        if depth > k + 1
            push!(states, NTuple{k + 1, Int}(cur))
            return
        end
        for v in 0:rem
            cur[depth] = v
            gen!(cur, rem - v, depth + 1)
        end
    end
    gen!(zeros(Int, k + 1), N, 1)

    stage_rate = k * γ
    function transitions(st)
        s = st[1]
        tot_i = 0
        for j in 2:(k + 1)
            tot_i += st[j]
        end
        out = Tuple{NTuple{k + 1, Int}, Float64}[]
        if s > 0 && tot_i > 0
            nxt = collect(st)
            nxt[1] -= 1
            nxt[2] += 1
            push!(out, (NTuple{k + 1, Int}(nxt), (β / N) * s * tot_i))
        end
        for j in 1:k
            cnt = st[j + 1]
            cnt > 0 || continue
            nxt = collect(st)
            nxt[j + 1] -= 1
            if j < k
                nxt[j + 2] += 1
            end
            push!(out, (NTuple{k + 1, Int}(nxt), stage_rate * cnt))
        end
        return out
    end

    Q, idx = build_ctmc_generator(states, transitions)
    return states, Q, idx
end


"""
Independent exact dense CTMC generator for SIR with `BranchingSojourn` (@branch):
Each infected individual chooses branch A (prob pA, Erlang(2, 1/(2γA))) or
branch B (prob 1 - pA, Exponential(1/γB)) upon entering I, remaining infectious
throughout its chosen branch before moving to R (or H).
State tuple: `(S, IA1, IA2, IB)` with `S + IA1 + IA2 + IB <= N`.
"""
function erlang_branching_ctmc_oracle(N::Int, β::Float64, pA::Float64, γA::Float64, γB::Float64)
    states = NTuple{4, Int}[]
    for s in 0:N, ia1 in 0:(N - s), ia2 in 0:(N - s - ia1), ib in 0:(N - s - ia1 - ia2)
        push!(states, (s, ia1, ia2, ib))
    end
    function transitions((s, ia1, ia2, ib))
        tot_i = ia1 + ia2 + ib
        out = Tuple{NTuple{4, Int}, Float64}[]
        if s > 0 && tot_i > 0
            r_inf = (β / N) * s * tot_i
            pA > 0.0 && push!(out, ((s - 1, ia1 + 1, ia2, ib), r_inf * pA))
            pA < 1.0 && push!(out, ((s - 1, ia1, ia2, ib + 1), r_inf * (1.0 - pA)))
        end
        if ia1 > 0
            push!(out, ((s, ia1 - 1, ia2 + 1, ib), 2.0 * γA * ia1))
        end
        if ia2 > 0
            push!(out, ((s, ia1, ia2 - 1, ib), 2.0 * γA * ia2))
        end
        if ib > 0
            push!(out, ((s, ia1, ia2, ib - 1), γB * ib))
        end
        return out
    end
    Q, idx = build_ctmc_generator(states, transitions)
    return states, Q, idx
end


"""
Independent exact dense CTMC generator for SIR with `CompetingRisks`:
Erlang(2, 1/(2γR)) recovery competing against independent Exp(1/μD) mortality.
Every stage I1, I2 exits to ∅ at rate μD, while I1 -> I2 -> R at rate 2γR.
State tuple: `(S, I1, I2, R)` with `S + I1 + I2 + R <= N`.
"""
function erlang_competing_ctmc_oracle(N::Int, β::Float64, γR::Float64, μD::Float64)
    states = NTuple{4, Int}[]
    for s in 0:N, i1 in 0:(N - s), i2 in 0:(N - s - i1), r in 0:(N - s - i1 - i2)
        push!(states, (s, i1, i2, r))
    end
    function transitions((s, i1, i2, r))
        tot_i = i1 + i2
        out = Tuple{NTuple{4, Int}, Float64}[]
        if s > 0 && tot_i > 0
            push!(out, ((s - 1, i1 + 1, i2, r), (β / N) * s * tot_i))
        end
        if i1 > 0
            push!(out, ((s, i1 - 1, i2 + 1, r), 2.0 * γR * i1))
            push!(out, ((s, i1 - 1, i2, r), μD * i1))
        end
        if i2 > 0
            push!(out, ((s, i1, i2 - 1, r + 1), 2.0 * γR * i2))
            push!(out, ((s, i1, i2 - 1, r), μD * i2))
        end
        return out
    end
    Q, idx = build_ctmc_generator(states, transitions)
    return states, Q, idx
end

# ---------------------------------------------------------------------------
# Independent Small-Graph (3^N-State) Dense CTMC Oracle (Milestone 4 / ADR-008)
# Never calls Sellke.jl!
# ---------------------------------------------------------------------------

"""
Independent exact 3^N-state dense CTMC generator for SIR on an arbitrary weighted
contact graph `W` (`W[j, i]` = transmission rate from infectious node `j` to
susceptible node `i`, recovery rate `γ`).
State tuple `(s_1, ..., s_N)` with `s_i ∈ {0=S, 1=I, 2=R}`.
Exact for small graphs `N <= 6` (`3^5 = 243`, `3^6 = 729` states).
"""
function network_sir_ctmc_oracle(W::Matrix{Float64}, γ::Float64)
    N = size(W, 1)
    @assert size(W, 2) == N && N <= 6
    states = Vector{NTuple{N, Int}}()
    function gen!(cur::Vector{Int}, depth::Int)
        if depth > N
            push!(states, NTuple{N, Int}(cur))
            return
        end
        for v in 0:2
            cur[depth] = v
            gen!(cur, depth + 1)
        end
    end
    gen!(zeros(Int, N), 1)

    function transitions(st)
        out = Tuple{NTuple{N, Int}, Float64}[]
        for i in 1:N
            if st[i] == 0
                rate = 0.0
                for j in 1:N
                    if st[j] == 1 && W[j, i] > 0.0
                        rate += W[j, i]
                    end
                end
                if rate > 0.0
                    nxt = collect(st)
                    nxt[i] = 1
                    push!(out, (NTuple{N, Int}(nxt), rate))
                end
            elseif st[i] == 1
                nxt = collect(st)
                nxt[i] = 2
                push!(out, (NTuple{N, Int}(nxt), γ))
            end
        end
        return out
    end

    Q, idx = build_ctmc_generator(states, transitions)
    return states, Q, idx
end
