using Test
using Catalyst
using JumpProcesses
using Distributions
using Statistics
using Random
using Sellke

@testset "Milestone 1 — Reference SellkeRTC Engine & Exact Oracles" begin

    @testset "1. Hand-worked deterministic injected-tape traces" begin
        # 1a. Two independent immigration channels: rates 2.0 and 1.0
        # Initial residuals: [1.0, 0.75]; next draws: ch1 = 1.2, ch2 = 10.0
        # Event 1: ch1 fires at t = 1.0/2.0 = 0.5; ch2 residual drops to 0.75 - 1.0*0.5 = 0.25
        # Event 2: ch2 fires at t = 0.5 + 0.25/1.0 = 0.75; ch1 residual drops to 1.2 - 2.0*0.25 = 0.7
        # Horizon t = 1.0: ch1 residual drops to 0.7 - 2.0*0.25 = 0.2; ch2 residual drops to 10.0 - 0.25 = 9.75
        rn_imm = @reaction_network begin
            λ1, ∅ --> A
            λ2, ∅ --> B
        end
        tape = InjectedRTCTape([[1.0, 1.2, 10.0], [0.75, 10.0]])
        sol = simulate_rtc(rn_imm, [:A => 0, :B => 0], (0.0, 1.0), [:λ1 => 2.0, :λ2 => 1.0];
                           tape = tape, save_events = true)

        @test sol.retcode == :Success
        @test sol.n_events == 2
        @test sol.events.reaction_ids == [1, 2]
        @test isapprox(sol.events.times, [0.5, 0.75]; atol = 1e-14)
        @test sol(0.0) == [0, 0]
        @test sol(0.499) == [0, 0]
        @test sol(0.5) == [1, 0]
        @test sol(0.749) == [1, 0]
        @test sol(0.75) == [1, 1]
        @test sol(1.0) == [1, 1]
        @test isapprox(sol.final_residuals[1], 0.2; atol = 1e-13)
        @test isapprox(sol.final_residuals[2], 9.75; atol = 1e-13)

        # 1b. Disabled channel retains residual and resumes without resampling!
        # ch1: ∅ --1.0--> X (arrivals), ch2: X --2.0--> ∅ (death)
        # Initial X = 1, residuals: ch1 = 0.6, ch2 = 0.4
        # Event 1: ch2 fires at t = 0.4/2.0 = 0.2 -> X = 0; ch1 residual = 0.6 - 0.2 = 0.4; ch2 draws 0.5 (disabled!)
        # Event 2: ch1 fires at t = 0.2 + 0.4/1.0 = 0.6 -> X = 1; ch2 STILL has residual 0.5! ch1 draws 10.0
        # Event 3: ch2 fires at t = 0.6 + 0.5/2.0 = 0.85 -> X = 0!
        rn_bd = @reaction_network begin
            λ, ∅ --> X
            μ, X --> ∅
        end
        tape_bd = InjectedRTCTape([[0.6, 10.0], [0.4, 0.5, 10.0]])
        sol_bd = simulate_rtc(rn_bd, [:X => 1], (0.0, 1.0), [:λ => 1.0, :μ => 2.0];
                              tape = tape_bd, save_events = true)
        @test sol_bd.events.reaction_ids == [2, 1, 2]
        @test isapprox(sol_bd.events.times, [0.2, 0.6, 0.85]; atol = 1e-14)
        @test sol_bd(0.5) == [0]
        @test sol_bd(0.7) == [1]
        @test sol_bd(0.9) == [0]
    end

    @testset "2. Metamorphic invariants (t/c scaling, saveat, threading, guards)" begin
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        u0 = [:S => 45, :I => 5, :R => 0]
        c = 2.5
        sol1 = simulate_rtc(sir, u0, (0.0, 100.0), [:β => 0.4, :γ => 0.15, :N => 50.0];
                            seed = 777, replicate = 1, save_events = true)
        sol2 = simulate_rtc(sir, u0, (0.0, 100.0 / c), [:β => 0.4 * c, :γ => 0.15 * c, :N => 50.0];
                            seed = 777, replicate = 1, save_events = true)
        @test sol1.n_events == sol2.n_events
        @test sol1.events.reaction_ids == sol2.events.reaction_ids
        @test isapprox(sol2.events.times, sol1.events.times ./ c; atol = 1e-11, rtol = 1e-11)

        # saveat invariance: event ledger and state evaluations match exactly
        grid = collect(0.0:2.0:50.0)
        sol_full = simulate_rtc(sir, u0, (0.0, 50.0), [:β => 0.4, :γ => 0.15, :N => 50.0];
                                seed = 999, replicate = 3, save_events = true)
        sol_grid = simulate_rtc(sir, u0, (0.0, 50.0), [:β => 0.4, :γ => 0.15, :N => 50.0];
                                seed = 999, replicate = 3, saveat = grid, save_events = true)
        @test sol_full.events.reaction_ids == sol_grid.events.reaction_ids
        @test sol_full.events.times == sol_grid.events.times
        for (k, tq) in enumerate(grid)
            @test sol_grid.u[k] == sol_full(tq)
        end

        # Conservation invariant at every recorded step
        @test all(st -> sum(st) == 50, sol_full.u)

        # Thread invariance: replicate ID determines draws independent of thread scheduling
        serial_res = [simulate_rtc(sir, u0, (0.0, 50.0), [:β => 0.4, :γ => 0.15, :N => 50.0];
                                   seed = 42, replicate = rep).u[end] for rep in 1:20]
        threaded_res = Vector{Vector{Int}}(undef, 20)
        Threads.@threads for rep in 1:20
            threaded_res[rep] = simulate_rtc(sir, u0, (0.0, 50.0), [:β => 0.4, :γ => 0.15, :N => 50.0];
                                             seed = 42, replicate = rep).u[end]
        end
        @test serial_res == threaded_res

        # maxevents resource guard returns :MaxIters (not :Success)
        sol_cap = simulate_rtc(sir, u0, (0.0, 100.0), [:β => 0.4, :γ => 0.15, :N => 50.0];
                               seed = 777, replicate = 1, maxevents = 5)
        @test sol_cap.retcode == :MaxIters
        @test sol_cap.n_events == 5
        @test sum(sol_cap.u[end]) == 50

        # Time-dependent model (T11) explicitly rejected by SellkeRTC
        rn_t11 = @reaction_network begin
            β * (1 + ε * cos(ν * t)) / N, S + I --> 2I
            γ, I --> R
        end
        @test_throws ArgumentError simulate_rtc(rn_t11, u0, (0.0, 10.0),
                                                [:β => 0.4, :ε => 0.2, :ν => 0.1, :γ => 0.2, :N => 50.0])
    end

    @testset "3. Exact analytic stochastic laws (death, immigration-death, competing exits)" begin
        M = 15_000

        # 3a. Pure death: A(t) ~ Binomial(A0, exp(-μt))
        rn_death = @reaction_network begin
            μ, A --> ∅
        end
        A0, μ, t_obs = 12, 0.35, 2.0
        counts_d = zeros(Int, A0 + 1)
        for rep in 1:M
            sol = simulate_rtc(rn_death, [:A => A0], (0.0, t_obs), [:μ => μ];
                               seed = 101, replicate = rep, saveat = [t_obs])
            counts_d[sol.u[end][1] + 1] += 1
        end
        probs_d = [pdf(Binomial(A0, exp(-μ * t_obs)), k) for k in 0:A0]
        gof_d = pooled_chisq_gof(counts_d, probs_d)
        @test gof_d.pval > 1e-3
        @test gof_d.tv < 0.02

        # 3b. Immigration-death: Binomial * Poisson convolution
        rn_id = @reaction_network begin
            λ, ∅ --> A
            μ, A --> ∅
        end
        A0_id, λ_id, μ_id, t_id = 6, 1.5, 0.4, 2.5
        kmax = 25
        counts_id = zeros(Int, kmax + 1)
        for rep in 1:M
            sol = simulate_rtc(rn_id, [:A => A0_id], (0.0, t_id), [:λ => λ_id, :μ => μ_id];
                               seed = 202, replicate = rep, saveat = [t_id])
            k = min(sol.u[end][1], kmax)
            counts_id[k + 1] += 1
        end
        probs_id = immigration_death_pmf(A0_id, λ_id, μ_id, t_id, kmax)
        probs_id[end] += max(0.0, 1.0 - sum(probs_id))
        gof_id = pooled_chisq_gof(counts_id, probs_id)
        @test gof_id.pval > 1e-3
        @test gof_id.tv < 0.02

        # 3c. Competing constant exits: S -> I (α), S -> V (ν) -> Multinomial
        rn_comp = @reaction_network begin
            α, S --> I
            ν, S --> V
        end
        n_c, α_c, ν_c, t_c = 10, 0.3, 0.2, 1.5
        pS = exp(-(α_c + ν_c) * t_c)
        pI = α_c * (1.0 - pS) / (α_c + ν_c)
        pV = ν_c * (1.0 - pS) / (α_c + ν_c)
        cI = zeros(Int, n_c + 1)
        cV = zeros(Int, n_c + 1)
        for rep in 1:M
            sol = simulate_rtc(rn_comp, [:S => n_c, :I => 0, :V => 0], (0.0, t_c),
                               [:α => α_c, :ν => ν_c]; seed = 303, replicate = rep, saveat = [t_c])
            cI[sol.u[end][2] + 1] += 1
            cV[sol.u[end][3] + 1] += 1
        end
        @test pooled_chisq_gof(cI, [pdf(Binomial(n_c, pI), k) for k in 0:n_c]).pval > 1e-3
        @test pooled_chisq_gof(cV, [pdf(Binomial(n_c, pV), k) for k in 0:n_c]).pval > 1e-3
    end

    @testset "4. Exact small-N dense CTMC matrix-exponential & absorption oracles" begin
        M = 20_000

        # 4a. Small-N SIR: transient joint PMF at t=5.0 AND final-size absorption PMF
        N, n0, m0 = 10, 9, 1
        β, γ = 0.45, 0.2
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        states, Q, idx = sir_ctmc_oracle(N, β, γ)
        p0 = zeros(Float64, length(states))
        p0[idx[(n0, m0)]] = 1.0
        pt_exact = ctmc_transient_pmf(Q, p0, 5.0)
        pz_exact = sir_final_size_exact_dp(n0, m0, β / γ)

        rep_sir = classify(sir, [:β => β, :γ => γ, :N => Float64(N)])
        counts_t5 = zeros(Int, length(states))
        counts_z  = zeros(Int, n0 + 1)
        for rep in 1:M
            sol = simulate_rtc(rep_sir, [n0, m0, 0], (0.0, 200.0);
                               seed = 404, replicate = rep, saveat = [5.0, 200.0])
            s5, i5, _ = sol.u[1]
            counts_t5[idx[(s5, i5)]] += 1
            sf, i_f, _ = sol.u[2]
            @test i_f == 0
            counts_z[(n0 - sf) + 1] += 1
        end
        gof_t5 = pooled_chisq_gof(counts_t5, pt_exact)
        gof_z  = pooled_chisq_gof(counts_z, pz_exact)
        @test gof_t5.pval > 1e-3
        @test gof_t5.tv < 0.02
        @test gof_z.pval > 1e-3
        @test gof_z.tv < 0.02

        # 4b. Irreducible small-N SIS with external importation
        N_sis, β_sis, γ_sis, μ_ext = 8, 0.5, 0.25, 0.05
        rn_sis = @reaction_network begin
            β / N, S + I --> 2I
            μ_ext, S --> I
            γ, I --> S
        end
        _, Q_sis, idx_sis = sis_ctmc_oracle(N_sis, β_sis, γ_sis; μ_ext = μ_ext)
        p0_sis = zeros(Float64, N_sis + 1)
        p0_sis[idx_sis[1]] = 1.0
        pt_sis = ctmc_transient_pmf(Q_sis, p0_sis, 10.0)

        rep_sis = classify(rn_sis, [:β => β_sis, :N => Float64(N_sis), :μ_ext => μ_ext, :γ => γ_sis])
        counts_sis = zeros(Int, N_sis + 1)
        for rep in 1:M
            sol = simulate_rtc(rep_sis, [N_sis - 1, 1], (0.0, 10.0);
                               seed = 505, replicate = rep, saveat = [10.0])
            counts_sis[sol.u[end][2] + 1] += 1
        end
        gof_sis = pooled_chisq_gof(counts_sis, pt_sis)
        @test gof_sis.pval > 1e-3
        @test gof_sis.tv < 0.02
    end

    @testset "5. Upstream JumpProcesses.jl (SSAStepper) parity on autonomous Markov models" begin
        M = 25_000
        rn_t2 = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        rn_t10 = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            ω, R --> S
        end
        rn_t16 = @reaction_network begin
            β / N, S + I --> 2I
            γ * K / (K + I), I --> R
        end
        rn_t18 = @reaction_network begin
            k, 2X --> Y
        end

        models = [
            (:T2_SIR, rn_t2, [:S => 45, :I => 5, :R => 0], [:β => 0.4, :γ => 0.15, :N => 50.0], 10.0, 2, 50),
            (:T10_SIRS, rn_t10, [:S => 45, :I => 5, :R => 0], [:β => 0.45, :γ => 0.2, :ω => 0.1, :N => 50.0], 15.0, 2, 50),
            (:T16_TreatmentCap, rn_t16, [:S => 45, :I => 5, :R => 0], [:β => 0.4, :γ => 0.3, :K => 8.0, :N => 50.0], 10.0, 2, 50),
            (:T18_Dimer, rn_t18, [:X => 20, :Y => 0], [:k => 0.02], 5.0, 2, 10),
        ]

        for (label, rn, u0_map, p_map, t_obs, obs_idx, max_val) in models
            @testset "$label" begin
                rep_m = classify(rn, p_map; equivalence = :counts)
                u0_vec = resolve_u0(rep_m.structural.adapted, u0_map)
                c_rtc = zeros(Int, max_val + 1)
                for r in 1:M
                    sol = simulate_rtc(rep_m, u0_vec, (0.0, t_obs);
                                       seed = 606, replicate = r, saveat = [t_obs])
                    c_rtc[sol.u[end][obs_idx] + 1] += 1
                end

                jprob = JumpProblem(rn, u0_map, (0.0, t_obs), p_map; save_positions = (false, false))
                rng_ssa = Xoshiro(707)
                c_ssa = zeros(Int, max_val + 1)
                for r in 1:M
                    sol_j = solve(jprob, SSAStepper(); rng = rng_ssa)
                    c_ssa[Int(sol_j.u[end][obs_idx]) + 1] += 1
                end

                res = two_sample_chisq(c_rtc, c_ssa)
                cdf_diff = maximum(abs.(cumsum(c_rtc ./ M) .- cumsum(c_ssa ./ M)))
                @test res.pval > 1e-3
                @test res.tv < 0.03
                @test cdf_diff < 0.02
            end
        end
    end

end
