# ===========================================================================
# S0: Discrete Surveillance Conventions & Exact Chain-Binomial Parity Suite
# (ADR-011 / DDSA Five-Manuscript Programme Section 5.3)
# ===========================================================================
#
# Uses only Sellke and existing test dependencies. Independently verifies:
#   1. Synchronous chain-binomial SIR one-step transitions & multi-step propagation
#   2. Analytical boundary and interior derivatives (∂P/∂β, ∂P/∂γ) & row-sum invariants
#   3. Absorbing, pre-removed, non-unit dt, and near-certain-exit regimes
#   4. Deterministic 1-step duration (Dirac(1.0)) tie ordering & event totals
#   5. Empirical SellkeDiscrete(:exp_survival) distribution parity vs. ExactDiscreteOracle
#      with declared binomial Monte Carlo tolerances, plus :probability semantics check.

using Test
using Catalyst
using Distributions
using LinearAlgebra
using SciMLBase
using Sellke

# Independent hand-enumerated synchronous binomial SIR transition matrix and derivatives
function _hand_enum_sir_oracle(S0::Int, I0::Int, β::Float64, γ::Float64;
                               N::Int = S0 + I0, dt::Float64 = 1.0)
    R0 = N - S0 - I0
    states = Tuple{Int, Int, Int}[]
    idx_of = Dict{Tuple{Int, Int, Int}, Int}()
    for s in 0:S0
        for i in 0:(S0 + I0 - s)
            r = N - s - i
            r >= R0 || continue
            push!(states, (s, i, r))
            idx_of[(s, i, r)] = length(states)
        end
    end
    n_st = length(states)
    P = zeros(Float64, n_st, n_st)
    dP_β = zeros(Float64, n_st, n_st)
    dP_γ = zeros(Float64, n_st, n_st)

    # Exact binomial PMF & ∂/∂h where p = 1 - exp(-h), q = exp(-h):
    #   B(n, k; p) = binomial(n, k) * p^k * q^(n - k)
    #   ∂_h B(n, k; p) = q * n * (B(n-1, k-1; p) - B(n-1, k; p))
    function binom_h(n::Int, k::Int, h::Float64)
        n == 0 && return (k == 0 ? 1.0 : 0.0, 0.0)
        p = -expm1(-h)
        q = exp(-h)
        pmf = Float64(binomial(n, k)) * (p^k) * (q^(n - k))
        bm1 = k > 0 ? Float64(binomial(n - 1, k - 1)) * (p^(k - 1)) * (q^(n - k)) : 0.0
        b0  = k < n ? Float64(binomial(n - 1, k)) * (p^k) * (q^(n - 1 - k)) : 0.0
        dh = q * Float64(n) * (bm1 - b0)
        return (pmf, dh)
    end

    hR = γ * dt
    for (row, (s, i, r)) in enumerate(states)
        hI = (N > 0 && i > 0) ? (β * Float64(i) * dt / Float64(N)) : 0.0
        dhI_dβ = (N > 0 && i > 0) ? (Float64(i) * dt / Float64(N)) : 0.0
        for c in 0:s
            pc, dpc_dhI = binom_h(s, c, hI)
            for d in 0:i
                pd, dpd_dhR = binom_h(i, d, hR)
                col = idx_of[(s - c, i + c - d, r + d)]
                P[row, col] += pc * pd
                dP_β[row, col] += dpc_dhI * dhI_dβ * pd
                dP_γ[row, col] += pc * dpd_dhR * dt
            end
        end
    end
    return (states = states, idx_of = idx_of, P = P, dP_β = dP_β, dP_γ = dP_γ)
end

function _assert_oracle_matches_hand(S0::Int, I0::Int, β::Float64, γ::Float64;
                                     N::Int = S0 + I0, dt::Float64 = 1.0,
                                     atol::Float64 = 1e-13)
    o = build_discrete_sir_oracle(S0, I0, β, γ; N = N, dt = dt)
    h = _hand_enum_sir_oracle(S0, I0, β, γ; N = N, dt = dt)
    @test Set(o.states) == Set(h.states)
    @test length(o.states) == length(h.states)
    @test o.states[o.initial_index] == (S0, I0, N - S0 - I0)

    # Row-sum invariants
    @test all(isapprox(s, 1.0; atol = 1e-13) for s in sum(o.P; dims = 2))
    @test all(o.P .>= 0.0)
    @test maximum(abs, sum(o.dP[:β]; dims = 2)) < 1e-12
    @test maximum(abs, sum(o.dP[:γ]; dims = 2)) < 1e-12

    # Entrywise parity aligned by state tuple
    for (r_o, st_r) in enumerate(o.states)
        r_h = h.idx_of[st_r]
        for (c_o, st_c) in enumerate(o.states)
            c_h = h.idx_of[st_c]
            @test isapprox(o.P[r_o, c_o], h.P[r_h, c_h]; atol = atol)
            @test isapprox(o.dP[:β][r_o, c_o], h.dP_β[r_h, c_h]; atol = atol)
            @test isapprox(o.dP[:γ][r_o, c_o], h.dP_γ[r_h, c_h]; atol = atol)
        end
        # Absorbing state check: whenever I == 0, no further transitions occur
        if st_r[2] == 0
            @test o.P[r_o, r_o] == 1.0
            @test all(o.P[r_o, c] == (c == r_o ? 1.0 : 0.0) for c in 1:length(o.states))
            @test all(o.dP[:β][r_o, c] == 0.0 for c in 1:length(o.states))
            @test all(o.dP[:γ][r_o, c] == 0.0 for c in 1:length(o.states))
        end
    end
    return o
end

@testset "S0: Discrete Surveillance Conventions & Chain-Binomial Parity" begin
    @testset "E0 exact one-step & multi-step fixture (n=2, m=1, dt=1)" begin
        n, m, dt = 2, 1, 1.0
        N = n + m
        β, γ = 3 * log(2.0), log(2.0)
        o = _assert_oracle_matches_hand(n, m, β, γ; N = N, dt = dt)

        row = o.P[o.initial_index, :]
        # Exact rational one-step probabilities from (2, 1, 0)
        expected_row = Dict(
            (2, 1, 0) => 1 / 8,
            (2, 0, 1) => 1 / 8,
            (1, 2, 0) => 1 / 4,
            (1, 1, 1) => 1 / 4,
            (0, 3, 0) => 1 / 8,
            (0, 2, 1) => 1 / 8,
        )
        for (st, p_exp) in expected_row
            @test row[o.state_index[st]] ≈ p_exp atol = 1e-14
        end
        for (j, st) in enumerate(o.states)
            haskey(expected_row, st) || @test row[j] == 0.0
        end

        # One-step expected infections matches N * τ = 3 * (1/3) = 1.0
        exp_c1 = sum(row[j] * (n - st[1]) for (j, st) in enumerate(o.states))
        @test exp_c1 ≈ 1.0 atol = 1e-14

        # Interior central-difference check on ∂P/∂β and ∂P/∂γ
        ε = 1e-6
        o_bp = build_discrete_sir_oracle(n, m, β + ε, γ; N = N, dt = dt)
        o_bm = build_discrete_sir_oracle(n, m, β - ε, γ; N = N, dt = dt)
        o_gp = build_discrete_sir_oracle(n, m, β, γ + ε; N = N, dt = dt)
        o_gm = build_discrete_sir_oracle(n, m, β, γ - ε; N = N, dt = dt)
        @test maximum(abs, o.dP[:β] .- (o_bp.P .- o_bm.P) ./ (2ε)) < 1e-8
        @test maximum(abs, o.dP[:γ] .- (o_gp.P .- o_gm.P) ./ (2ε)) < 1e-8

        # Multi-step propagation parity against P^K
        for K in (1, 2, 3)
            prop = discrete_oracle_propagate(o, K)
            p0 = zeros(Float64, length(o.states))
            p0[o.initial_index] = 1.0
            pmf_ref = vec(p0' * (o.P^K))
            @test prop.pmf ≈ pmf_ref atol = 1e-14
            @test sum(prop.pmf) ≈ 1.0 atol = 1e-14
        end
    end

    @testset "Edge cases: pre-removed, absorbing, boundary derivatives, non-unit dt, near-certain exits" begin
        # Pre-removed R0 = 2 (S0=2, I0=1, N=5)
        _assert_oracle_matches_hand(2, 1, 2.4, 0.6; N = 5, dt = 1.0)

        # Absorbing I0 = 0
        o_i0 = _assert_oracle_matches_hand(3, 0, 1.8, 0.5; N = 3, dt = 1.0)
        @test o_i0.P[o_i0.initial_index, o_i0.initial_index] == 1.0

        # S0 = 0 (recovery-only)
        o_s0 = _assert_oracle_matches_hand(0, 3, 1.8, 0.5; N = 3, dt = 1.0)
        @test o_s0.dP[:β] == zeros(size(o_s0.P))

        # β = 0.0 boundary derivative (exact right-hand derivative at β = 0)
        o_b0 = _assert_oracle_matches_hand(2, 1, 0.0, 0.5; N = 3, dt = 1.0)
        ε = 1e-7
        o_bε = build_discrete_sir_oracle(2, 1, ε, 0.5; N = 3, dt = 1.0)
        @test maximum(abs, o_b0.dP[:β] .- (o_bε.P .- o_b0.P) ./ ε) < 1e-6

        # γ = 0.0 boundary derivative
        o_g0 = _assert_oracle_matches_hand(2, 1, 1.2, 0.0; N = 3, dt = 1.0)
        o_gε = build_discrete_sir_oracle(2, 1, 1.2, ε; N = 3, dt = 1.0)
        @test maximum(abs, o_g0.dP[:γ] .- (o_gε.P .- o_g0.P) ./ ε) < 1e-6

        # Non-unit step sizes
        _assert_oracle_matches_hand(3, 2, 1.4, 0.7; N = 5, dt = 0.25)
        _assert_oracle_matches_hand(2, 2, 0.8, 0.3; N = 4, dt = 2.5)

        # Near-certain exits (hR = 10 and hR = 50 where 1 - exp(-50) == 1.0 in Float64)
        _assert_oracle_matches_hand(2, 2, 1.2, 10.0; N = 4, dt = 1.0)
        o_hi = build_discrete_sir_oracle(2, 1, 1.2, 50.0; N = 3, dt = 1.0)
        @test all(isapprox(s, 1.0; atol = 1e-13) for s in sum(o_hi.P; dims = 2))
        # Escape probability exp(-50) preserved without zeroing out
        @test o_hi.P[o_hi.initial_index, o_hi.state_index[(2, 1, 0)]] ≈
              exp(-2 * 1.2 / 3) * exp(-50.0) rtol = 1e-12
        @test o_hi.P[o_hi.initial_index, o_hi.state_index[(2, 0, 1)]] ≈
              exp(-2 * 1.2 / 3) * (-expm1(-50.0)) rtol = 1e-12
    end

    @testset "Deterministic 1-step duration (Dirac(1.0)): tie order, timing & event totals" begin
        rn_dirac = @sellke_network begin
            β / N, S + I --> 2I
            ~ Dirac(1.0), I --> R
        end
        S0, I0, N = 4, 2, 6
        β = 1.8
        pI_exact = -expm1(-β * I0 * 1.0 / N)
        prob_d = SellkeProblem(rn_dirac, [:S => S0, :I => I0, :R => 0], (0.0, 2.0),
                               [:β => β, :N => Float64(N)])
        alg_d = SellkeDiscrete(; dt = 1.0, hazard_mode = :exp_survival)

        M = 12_000
        c1_counts = zeros(Int, S0 + 1)
        all_ok_dirac = true
        for rep in 1:M
            sol = solve(remake(prob_d; noise = SellkeNoise(9101, rep)), alg_d;
                        save_events = true)
            u1 = sol(1.0)
            s1, i1, r1 = u1[1], u1[2], u1[3]
            c1 = S0 - s1
            u2 = sol(2.0)
            s2, i2, r2 = u2[1], u2[2], u2[3]
            ok = (sol.retcode == SciMLBase.ReturnCode.Success) &&
                 (s1 + i1 + r1 == N) && (r1 == I0) && (i1 == c1) &&
                 (s2 + i2 + r2 == N) && (r2 == I0 + c1) && (i2 == s1 - s2) &&
                 (sol.n_events == (S0 - s2) + r2) &&
                 (sol.events !== nothing && length(sol.events.times) == sol.n_events)
            all_ok_dirac &= ok
            c1_counts[c1 + 1] += 1
        end
        @test all_ok_dirac

        # Empirical C1 law matches Binomial(S0, 1 - exp(-β I0 / N)) within 4 SE
        for k in 0:S0
            p_true = Distributions.pdf(Binomial(S0, pI_exact), k)
            p_hat = c1_counts[k + 1] / M
            se = sqrt(max(p_true * (1.0 - p_true), 1e-6) / M)
            @test abs(p_hat - p_true) <= 4.0 * se + 1e-3
        end
    end

    @testset "Empirical SellkeDiscrete(:exp_survival) parity vs ExactDiscreteOracle" begin
        rn_sir = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end

        # 1. E0 fixture (n=2, m=1, dt=1.0) at K = 1 and K = 3
        S0, I0, N = 2, 1, 3
        β, γ, dt = 3 * log(2.0), log(2.0), 1.0
        oracle = build_discrete_sir_oracle(S0, I0, β, γ; N = N, dt = dt)
        pmf_k1 = discrete_oracle_propagate(oracle, 1).pmf
        pmf_k3 = discrete_oracle_propagate(oracle, 3).pmf

        prob = SellkeProblem(rn_sir, [:S => S0, :I => I0, :R => 0], (0.0, 3.0),
                             [:β => β, :γ => γ, :N => Float64(N)])
        alg = SellkeDiscrete(; dt = dt, hazard_mode = :exp_survival)

        M = 20_000
        cnt_k1 = zeros(Int, length(oracle.states))
        cnt_k3 = zeros(Int, length(oracle.states))
        all_ok_e0 = true
        for rep in 1:M
            sol = solve(remake(prob; noise = SellkeNoise(20260, rep)), alg;
                        save_events = (rep <= 200))
            u1 = sol(1.0)
            u3 = sol(3.0)
            ok = (sol.retcode == SciMLBase.ReturnCode.Success) && (sum(u1) == N) && (sum(u3) == N)
            if rep <= 200
                ok &= (sol.n_events == (S0 - u3[1]) + u3[3]) &&
                      (sol.events !== nothing && length(sol.events.times) == sol.n_events)
            end
            all_ok_e0 &= ok
            cnt_k1[oracle.state_index[(u1[1], u1[2], u1[3])]] += 1
            cnt_k3[oracle.state_index[(u3[1], u3[2], u3[3])]] += 1
        end
        @test all_ok_e0

        for j in eachindex(oracle.states)
            for (cnts, pmf_true) in ((cnt_k1, pmf_k1), (cnt_k3, pmf_k3))
                p_hat = cnts[j] / M
                p_true = pmf_true[j]
                if p_true == 0.0
                    @test cnts[j] == 0
                else
                    se = sqrt(p_true * (1.0 - p_true) / M)
                    @test abs(p_hat - p_true) <= 4.0 * se + 1e-3
                end
            end
        end

        # 2. Non-unit dt = 0.5 parity at K = 2 (t = 1.0)
        dt2 = 0.5
        β2, γ2 = 1.5, 0.7
        o2 = build_discrete_sir_oracle(S0, I0, β2, γ2; N = N, dt = dt2)
        pmf2 = discrete_oracle_propagate(o2, 2).pmf
        prob2 = SellkeProblem(rn_sir, [:S => S0, :I => I0, :R => 0], (0.0, 1.0),
                              [:β => β2, :γ => γ2, :N => Float64(N)])
        alg2 = SellkeDiscrete(; dt = dt2, hazard_mode = :exp_survival)
        M2 = 15_000
        cnt2 = zeros(Int, length(o2.states))
        for rep in 1:M2
            sol = solve(remake(prob2; noise = SellkeNoise(20261, rep)), alg2)
            u_end = sol(1.0)
            cnt2[o2.state_index[(u_end[1], u_end[2], u_end[3])]] += 1
        end
        for j in eachindex(o2.states)
            p_hat = cnt2[j] / M2
            p_true = pmf2[j]
            if p_true == 0.0
                @test cnt2[j] == 0
            else
                se = sqrt(p_true * (1.0 - p_true) / M2)
                @test abs(p_hat - p_true) <= 4.0 * se + 1e-3
            end
        end

        # 3. Documented semantics difference: :probability uses per-contact probability p
        #    while :exp_survival uses rate β = reed_frost_rate(p) * N
        p_contact = 0.25
        p_rec = 0.4
        prob_p = SellkeProblem(rn_sir, [:S => 2, :I => 1, :R => 0], (0.0, 1.0),
                               [:β => p_contact * 3.0, :γ => p_rec, :N => 3.0])
        prob_r = SellkeProblem(rn_sir, [:S => 2, :I => 1, :R => 0], (0.0, 1.0),
                               [:β => reed_frost_rate(p_contact) * 3.0,
                                :γ => reed_frost_rate(p_rec), :N => 3.0])
        M3 = 10_000
        s1_prob = 0.0
        s1_rate = 0.0
        for rep in 1:M3
            sp = solve(remake(prob_p; noise = SellkeNoise(20262, rep)),
                       SellkeDiscrete(; dt = 1.0, hazard_mode = :probability))
            sr = solve(remake(prob_r; noise = SellkeNoise(20262, rep)),
                       SellkeDiscrete(; dt = 1.0, hazard_mode = :exp_survival))
            s1_prob += sp(1.0)[1]
            s1_rate += sr(1.0)[1]
        end
        # Both match exact E[S_1] = 2 * (1 - p_contact) = 1.5
        @test abs(s1_prob / M3 - 1.5) < 0.03
        @test abs(s1_rate / M3 - 1.5) < 0.03
    end
end
