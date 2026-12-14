using Test
using Catalyst
using Distributions
using LinearAlgebra
using Random
using SciMLBase
using Statistics
using Sellke

@testset "Generalized Discrete Sellke Methods (Oracles, Weak Derivatives, DKW/CLT, Episode MCMC, Cavity)" begin
    @testset "ExactDiscreteOracle & Matrix Sensitivity Recursion" begin
        S0, I0, N, β, γ, dt, K = 7, 1, 8, 0.55, 0.25, 1.0, 8
        orc = build_discrete_sir_oracle(S0, I0, β, γ; N = N, dt = dt)
        @test maximum(abs.(sum(orc.P; dims = 2) .- 1.0)) < 1e-12
        @test minimum(orc.P) >= -1e-15
        @test maximum(abs.(sum(orc.dP[:β]; dims = 2))) < 1e-12
        @test maximum(abs.(sum(orc.dP[:γ]; dims = 2))) < 1e-12

        f_cases = st -> Float64(S0 - st[1])
        f_ext   = st -> (st[2] == 0 ? 1.0 : 0.0)
        res_β = discrete_oracle_propagate(orc, K; param = :β, f = f_cases)
        res_γ = discrete_oracle_propagate(orc, K; param = :γ, f = f_cases)
        res_e = discrete_oracle_propagate(orc, K; param = :β, f = f_ext)

        @test isapprox(sum(res_β.pmf), 1.0; atol = 1e-12)
        @test isapprox(sum(res_β.dpmf), 0.0; atol = 1e-12)

        # Verify exact matrix recursion against central FD of build_discrete_sir_oracle
        eps = 1e-6
        e_bhi = discrete_oracle_propagate(build_discrete_sir_oracle(S0, I0, β + eps, γ; N = N, dt = dt), K; f = f_cases).expectation
        e_blo = discrete_oracle_propagate(build_discrete_sir_oracle(S0, I0, β - eps, γ; N = N, dt = dt), K; f = f_cases).expectation
        e_ghi = discrete_oracle_propagate(build_discrete_sir_oracle(S0, I0, β, γ + eps; N = N, dt = dt), K; f = f_cases).expectation
        e_glo = discrete_oracle_propagate(build_discrete_sir_oracle(S0, I0, β, γ - eps; N = N, dt = dt), K; f = f_cases).expectation
        @test isapprox(res_β.gradient, (e_bhi - e_blo) / (2eps); rtol = 1e-6)
        @test isapprox(res_γ.gradient, (e_ghi - e_glo) / (2eps); rtol = 1e-6)
        @test res_β.gradient > 0.0
        @test res_γ.gradient < 0.0
        @test res_e.gradient < 0.0
    end

    @testset "Discrete Stochastic Differentiation: Boundary, Score & Local Weak Derivative" begin
        # 1. Exact single-episode boundary gradient vs central FD
        θ = 0.6
        p_of(x) = [1 - exp(-0.2 * x), 1 - exp(-0.5 * x), 1 - exp(-0.3 * x), 1 - exp(-0.1 * x)]
        dp_of(x) = [0.2 * exp(-0.2 * x), 0.5 * exp(-0.5 * x), 0.3 * exp(-0.3 * x), 0.1 * exp(-0.1 * x)]
        L_of(x) = [10.0 + x, 6.0 + 0.5x, 3.0, 1.0, 0.0]
        dL_of(x) = [1.0, 0.5, 0.0, 0.0, 0.0]
        bg = discrete_boundary_gradient(p_of(θ), dp_of(θ), L_of(θ); dL_vec = dL_of(θ))
        eps = 1e-6
        J_hi = discrete_boundary_gradient(p_of(θ + eps), dp_of(θ + eps), L_of(θ + eps)).value
        J_lo = discrete_boundary_gradient(p_of(θ - eps), dp_of(θ - eps), L_of(θ - eps)).value
        @test isapprox(sum(bg.probs), 1.0; atol = 1e-12)
        @test isapprox(bg.gradient, (J_hi - J_lo) / (2eps); rtol = 1e-6)

        # 2. Score & Local Weak Derivative vs ExactDiscreteOracle (both β and γ, smooth & discontinuous f)
        S0, I0, N, β, γ, dt, K = 7, 1, 8, 0.55, 0.25, 1.0, 6
        orc = build_discrete_sir_oracle(S0, I0, β, γ; N = N, dt = dt)
        f_cases = st -> Float64(S0 - st[1])
        f_ext   = st -> (st[2] == 0 ? 1.0 : 0.0)
        ex_β   = discrete_oracle_propagate(orc, K; param = :β, f = f_cases)
        ex_γ   = discrete_oracle_propagate(orc, K; param = :γ, f = f_cases)
        ex_ext = discrete_oracle_propagate(orc, K; param = :β, f = f_ext)

        g_sc_β  = discrete_score_gradient(S0, I0, β, γ, K; param = :β, N = N, dt = dt, f = f_cases, n_replicates = 5000, seed = 301)
        g_wd_β  = discrete_weak_derivative_gradient(S0, I0, β, γ, K; param = :β, N = N, dt = dt, f = f_cases, n_replicates = 3000, seed = 302)
        g_wd_γ  = discrete_weak_derivative_gradient(S0, I0, β, γ, K; param = :γ, N = N, dt = dt, f = f_cases, n_replicates = 3000, seed = 303)
        g_wd_ex = discrete_weak_derivative_gradient(S0, I0, β, γ, K; param = :β, N = N, dt = dt, f = f_ext,   n_replicates = 3000, seed = 304)

        @test abs(g_sc_β.gradient  - ex_β.gradient)   < 3.5 * g_sc_β.se
        @test abs(g_wd_β.gradient  - ex_β.gradient)   < 3.5 * g_wd_β.se
        @test abs(g_wd_γ.gradient  - ex_γ.gradient)   < 3.5 * g_wd_γ.se
        @test abs(g_wd_ex.gradient - ex_ext.gradient) < 3.5 * g_wd_ex.se
        @test g_wd_β.se < g_sc_β.se   # Local weak derivative beats complete-path score in variance!
    end

    @testset "Truncated Exponential & Mutually Exclusive Competing Exits (§4, §8, §12.1)" begin
        # Cancellation-free narrow interval (10.0, 10.001]
        rng = Random.Xoshiro(305)
        qs = [draw_truncated_exp(10.0, 10.001, rng) for _ in 1:2000]
        @test all(q -> 10.0 <= q <= 10.001, qs)
        @test isapprox(mean(qs), 10.0005; atol = 5e-5)

        # Right-censored b = Inf -> exact mean a + 1
        qs_inf = [draw_truncated_exp(4.0, Inf, rng) for _ in 1:4000]
        @test all(>=(4.0), qs_inf)
        @test abs(mean(qs_inf) - 5.0) < 0.08

        # Competing exits probs = [0.2, 0.3] => stay = 0.5, dest1 = 0.2, dest2 = 0.3
        M = 20_000
        cnts = zeros(Int, 3)  # [stay, dest1, dest2]
        naive_cnts = zeros(Int, 3)
        for _ in 1:M
            q = -log(rand(rng))
            u = rand(rng)
            r = discrete_competing_exit([0.2, 0.3], q, u)
            cnts[r.exited ? (r.dest + 1) : 1] += 1

            # Negative test (§12.1): naive independent clocks -log(1-p_1), -log(1-p_2) give stay = 0.8*0.7 = 0.56 != 0.50!
            q1 = -log(rand(rng)); q2 = -log(rand(rng))
            e1 = q1 <= -log1p(-0.2); e2 = q2 <= -log1p(-0.3)
            if !e1 && !e2
                naive_cnts[1] += 1
            elseif e1 && !e2
                naive_cnts[2] += 1
            elseif !e1 && e2
                naive_cnts[3] += 1
            else
                naive_cnts[rand(rng) < 0.5 ? 2 : 3] += 1
            end
        end
        @test abs(cnts[1] / M - 0.50) < 0.015
        @test abs(cnts[2] / M - 0.20) < 0.015
        @test abs(cnts[3] / M - 0.30) < 0.015
        @test abs(naive_cnts[1] / M - 0.56) < 0.015   # proves naive independent clocks are WRONG for mutually exclusive rows!
    end

    @testset "Hazard-Indexed Empirical Process: DKW-Massart Band & Fluctuation Covariance (§7)" begin
        eps = discrete_dkw_band(200; alpha = 0.05)
        @test isapprox(eps, sqrt(log(40.0) / 400.0); atol = 1e-12)
        dkw = verify_discrete_dkw_coverage(200, 10, 0.45, 0.20, 25; alpha = 0.05, n_replicates = 600, seed = 306)
        @test dkw.empirical_coverage >= 0.94  # exact finite-sample bound >= 0.95 (conservative due to discrete grid)

        # Verify exact discrete Gaussian fluctuation covariance recursion against N = 2000 simulation
        N_big = 2000; S0 = 1800; I0 = 200; β = 0.45; γ = 0.20; K = 15
        fl = discrete_fluctuation_covariance(S0 / N_big, I0 / N_big, β, γ, K; dt = 1.0)
        @test isapprox(fl.s[end] + fl.i[end] + fl.r[end], 1.0; atol = 1e-12)
        @test isapprox(fl.s[end], (S0 / N_big) * exp(-fl.H[end]); atol = 1e-12)

        M_clt = 1200
        zs = Matrix{Float64}(undef, M_clt, 2)
        pR = -expm1(-γ)
        for r in 1:M_clt
            rng = Random.Xoshiro(UInt64(307) * 0x9e3779b97f4a7c15 + UInt64(r))
            s, i = S0, I0
            for _ in 1:K
                pI = -expm1(-β * i / N_big)
                c = (s > 0 && pI > 0.0) ? rand(rng, Distributions.Binomial(s, pI)) : 0
                d = (i > 0 && pR > 0.0) ? rand(rng, Distributions.Binomial(i, pR)) : 0
                s -= c; i += c - d
            end
            zs[r, 1] = sqrt(N_big) * (s / N_big - fl.s[end])
            zs[r, 2] = sqrt(N_big) * (i / N_big - fl.i[end])
        end
        emp_var_s = var(zs[:, 1])
        emp_var_i = var(zs[:, 2])
        @test isapprox(emp_var_s, fl.cov[end][1, 1]; rtol = 0.18)
        @test isapprox(emp_var_i, fl.cov[end][2, 2]; rtol = 0.18)
    end

    @testset "Discrete Network SIR Cavity Marginalization (§10)" begin
        P_net = [0.0  0.30 0.25 0.0  0.0;
                 0.30 0.0  0.20 0.35 0.0;
                 0.25 0.20 0.0  0.0  0.30;
                 0.0  0.35 0.0  0.0  0.25;
                 0.0  0.0  0.30 0.25 0.0]
        p_rec = fill(0.25, 5)
        cav = discrete_network_sir_cavity(P_net, p_rec, [1], 8; n_replicates = 1000, seed = 308)
        @test cav.pathwise_identity_matches == cav.pathwise_identity_total
        @test abs(cav.expected_infected_cavity - cav.expected_infected_indicator) < 3.5 * hypot(cav.se_cavity, cav.se_indicator)
        @test cav.se_cavity < cav.se_indicator
    end

    @testset "Native Discrete Episode Non-Centered MCMC (§8)" begin
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(sir, [:S => 70, :I => 8, :R => 0], (0.0, 25.0),
                             [:β => 0.42, :γ => 0.20, :N => 78.0])
        sol_d = solve(prob, SellkeDiscrete(; dt = 1.0); seed = 309)
        obs_m = PoissonReporting(0.75; background = 0.05)
        y_obs = observe(obs_m, sol_d; times = collect(0.0:5.0:25.0), mode = :incidence, rng = Random.Xoshiro(310))

        res_ep = discrete_episode_mcmc(prob, [:β => Uniform(0.15, 0.85)], obs_m, y_obs;
                                       dt = 1.0, n_samples = 180, burnin = 80, pcn_rho = 0.85, seed = 311)
        @test res_ep.method === :discrete_episode_mcmc
        @test isfinite(res_ep.param_means[:β]) && 0.15 < res_ep.param_means[:β] < 0.85
        @test isfinite(res_ep.ess_per_param[:β]) && res_ep.ess_per_param[:β] >= 1.0
        @test res_ep.param_ci95[:β][1] <= 0.42 <= res_ep.param_ci95[:β][2] ||
              abs(res_ep.param_means[:β] - 0.42) < 0.18
    end
end
