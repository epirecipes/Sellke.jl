using Test
using Catalyst
using Distributions
using SciMLBase
using RecipesBase
using Statistics
using Sellke

@isdefined(ModelFixture) || include("fixtures/models_t1_t20.jl")

@testset "Milestone 2 — SellkeIndividual, Pathwise Identity, Erlang CTMC & SciMLBase" begin

    @testset "1. Floating-point-aware pathwise Level-1 == Level-2 identity (T1–T7a, T8, T9, T21, Het)" begin
        fixs = build_t1_t20_fixtures()
        by_id = Dict(f.id => f for f in fixs)

        # Build test cases using canonical fixture u0 & p directly for T1–T7a, T8, T9
        l1_cases = [
            (id, by_id[id].rn, by_id[id].u0, by_id[id].p)
            for id in (:T1, :T2, :T3, :T4, :T5, :T6, :T7a, :T8, :T9)
        ]

        # T21: Non-exponential SEIR (@sellke_network)
        seir_t21 = @sellke_network begin
            @parameters β σ k_E α_I λ_I N
            β / N, S + I --> E + I
            ~ Gamma(k_E, 1 / (k_E * σ)), E --> I
            ~ Weibull(α_I, λ_I), I --> R
        end
        push!(l1_cases, (:T21, seir_t21, [:S => 25, :E => 1, :I => 2, :R => 0],
                         [:β => 0.45, :σ => 0.3, :k_E => 3.0, :α_I => 2.0, :λ_I => 4.0, :N => 28.0]))

        # Heterogeneous susceptibility & infectivity SIR
        het_sir = @sellke_network begin
            @parameters β γ k_s k_i N
            @species S(t) [susceptibility = Gamma(k_s, 1 / k_s)]
            @species I(t) [infectivity = Gamma(k_i, 1 / k_i)]
            @species R(t)
            β / N, S + I --> 2I
            ~ Gamma(3.0, 1 / (3 * γ)), I --> R
        end
        push!(l1_cases, (:HetSIR, het_sir, [:S => 25, :I => 2, :R => 0],
                         [:β => 0.5, :γ => 0.2, :k_s => 1.5, :k_i => 2.0, :N => 27.0]))

        # BranchingSojourn (@branch) + composite (@branch + external competing death)
        br_comp = @sellke_network begin
            @parameters β p_H μ_H σ_H k_R γ_R μ_D N
            β / N, S + I --> 2I
            @branch I begin
                p_H,     ~ LogNormal(μ_H, σ_H),          I --> H
                1 - p_H, ~ Gamma(k_R, 1 / (k_R * γ_R)),  I --> R
            end
            ~ Exponential(1 / μ_D), I --> ∅
        end
        push!(l1_cases, (:CompositeBranchDeath, br_comp, [:S => 25, :I => 2, :H => 0, :R => 0],
                         [:β => 0.45, :p_H => 0.3, :μ_H => 1.2, :σ_H => 0.4,
                          :k_R => 3.0, :γ_R => 0.25, :μ_D => 0.05, :N => 27.0]))

        eps_margin = 1e-11
        for (label, rn, u0map, pmap) in l1_cases
            @testset "$label" begin
                prob = SellkeProblem(rn, u0map, (0.0, Inf), pmap; equivalence = :coupled)
                l1 = prob.report.level1
                sps = prob.report.structural.adapted.species_names
                checked = 0
                for r in 1:35
                    tape = SellkeNoise(8001, r)
                    fs = final_size(prob; noise = tape)
                    sol = solve(prob, SellkeIndividual(); noise = tape)
                    @test sol.retcode == SciMLBase.ReturnCode.Success

                    # Assert exact discrete identity on all trajectories outside ε-margin (ADR-004)
                    if min(fs.min_margin, sol.min_margin) > eps_margin
                        checked += 1
                        for d_sp in l1.classes
                            cname = sps[d_sp]
                            z_l2 = prob.u0[d_sp] - sol.u[end][d_sp]
                            @test z_l2 == fs.final_size[cname]
                        end
                        for c_sp in l1.infectious
                            iname = sps[c_sp]
                            @test isapprox(sol.severity[iname], fs.severity[iname];
                                           rtol = 1e-10, atol = 1e-10)
                        end
                    end
                end
                @test checked >= 30
            end
        end
    end

    @testset "2. Independent Erlang / phase-type CTMC trajectory oracles (ADR-008)" begin
        M = 20_000

        # 2a. Non-exponential Gamma(3, 1/(3γ)) SIR transient joint PMF at t = 3.0
        N, n0, m0 = 7, 6, 1
        k_stage = 3
        β, γ = 0.6, 0.25
        t_obs = 3.0
        states, Q, idx = erlang_sir_ctmc_oracle(N, k_stage, β, γ)
        p0 = zeros(Float64, length(states))
        p0[idx[(n0, m0, 0, 0)]] = 1.0
        pt_full = ctmc_transient_pmf(Q, p0, t_obs)

        # Collapse (S, I1, I2, I3) -> observable (S, I_tot) PMF
        obs_states = [(s, i) for s in 0:N for i in 0:(N - s)]
        obs_idx = Dict(st => j for (j, st) in enumerate(obs_states))
        pt_obs = zeros(Float64, length(obs_states))
        for (j, st) in enumerate(states)
            pt_obs[obs_idx[(st[1], st[2] + st[3] + st[4])]] += pt_full[j]
        end

        rn_g3 = @sellke_network begin
            @parameters β γ k N
            β / N, S + I --> 2I
            ~ Gamma(k, 1 / (k * γ)), I --> R
        end
        prob_g3 = SellkeProblem(rn_g3, [:S => n0, :I => m0, :R => 0], (0.0, t_obs),
                                [:β => β, :γ => γ, :k => Float64(k_stage), :N => Float64(N)])
        counts_g3 = zeros(Int, length(obs_states))
        for r in 1:M
            sol = solve(prob_g3, SellkeIndividual(); noise = SellkeNoise(9001, r), saveat = [t_obs])
            s_t, i_t, _ = sol.u[end]
            counts_g3[obs_idx[(s_t, i_t)]] += 1
        end
        gof_g3 = pooled_chisq_gof(counts_g3, pt_obs)
        @test gof_g3.pval > 1e-3
        @test gof_g3.tv < 0.02

        # 2b. Non-exponential @branch (BranchingSojourn: Erlang(2) vs Exponential) transient PMF
        N_b, n_b, m_b = 6, 5, 1
        β_b, pA, γA, γB = 0.65, 0.55, 0.3, 0.2
        t_b = 2.5
        st_b, Q_b, idx_b = erlang_branching_ctmc_oracle(N_b, β_b, pA, γA, γB)
        # Initial founder starts in branch A with prob pA, branch B with prob 1 - pA
        p0_b = zeros(Float64, length(st_b))
        p0_b[idx_b[(n_b, 1, 0, 0)]] = pA
        p0_b[idx_b[(n_b, 0, 0, 1)]] = 1.0 - pA
        pt_b_full = ctmc_transient_pmf(Q_b, p0_b, t_b)
        obs_b = [(s, i) for s in 0:N_b for i in 0:(N_b - s)]
        obs_b_idx = Dict(st => j for (j, st) in enumerate(obs_b))
        pt_b_obs = zeros(Float64, length(obs_b))
        for (j, st) in enumerate(st_b)
            pt_b_obs[obs_b_idx[(st[1], st[2] + st[3] + st[4])]] += pt_b_full[j]
        end

        rn_br = @sellke_network begin
            @parameters β pA γA γB N
            β / N, S + I --> 2I
            @branch I begin
                pA,     ~ Gamma(2.0, 1 / (2 * γA)), I --> A_out
                1 - pA, ~ Exponential(1 / γB),      I --> B_out
            end
        end
        prob_br = SellkeProblem(rn_br, [:S => n_b, :I => m_b, :A_out => 0, :B_out => 0], (0.0, t_b),
                                [:β => β_b, :pA => pA, :γA => γA, :γB => γB, :N => Float64(N_b)])
        c_br = zeros(Int, length(obs_b))
        for r in 1:M
            sol = solve(prob_br, SellkeIndividual(); noise = SellkeNoise(9002, r), saveat = [t_b])
            c_br[obs_b_idx[(sol.u[end][1], sol.u[end][2])]] += 1
        end
        gof_br = pooled_chisq_gof(c_br, pt_b_obs)
        @test gof_br.pval > 1e-3
        @test gof_br.tv < 0.02

        # 2c. Non-exponential CompetingRisks (Erlang(2) recovery vs Exp mortality) transient PMF
        N_c, n_c, m_c = 6, 5, 1
        β_c, γR, μD = 0.7, 0.25, 0.15
        t_c = 2.5
        st_c, Q_c, idx_c = erlang_competing_ctmc_oracle(N_c, β_c, γR, μD)
        p0_c = zeros(Float64, length(st_c))
        p0_c[idx_c[(n_c, m_c, 0, 0)]] = 1.0
        pt_c_full = ctmc_transient_pmf(Q_c, p0_c, t_c)
        # Marginalize to (S, I_tot, R)
        obs_c = [(s, i, r) for s in 0:N_c for i in 0:(N_c - s) for r in 0:(N_c - s - i)]
        obs_c_idx = Dict(st => j for (j, st) in enumerate(obs_c))
        pt_c_obs = zeros(Float64, length(obs_c))
        for (j, st) in enumerate(st_c)
            pt_c_obs[obs_c_idx[(st[1], st[2] + st[3], st[4])]] += pt_c_full[j]
        end

        rn_cr = @sellke_network begin
            @parameters β γR μD N
            β / N, S + I --> 2I
            ~ Gamma(2.0, 1 / (2 * γR)), I --> R
            ~ Exponential(1 / μD),      I --> ∅
        end
        prob_cr = SellkeProblem(rn_cr, [:S => n_c, :I => m_c, :R => 0], (0.0, t_c),
                                [:β => β_c, :γR => γR, :μD => μD, :N => Float64(N_c)])
        c_cr = zeros(Int, length(obs_c))
        for r in 1:M
            sol = solve(prob_cr, SellkeIndividual(); noise = SellkeNoise(9003, r), saveat = [t_c])
            c_cr[obs_c_idx[(sol.u[end][1], sol.u[end][2], sol.u[end][3])]] += 1
        end
        gof_cr = pooled_chisq_gof(c_cr, pt_c_obs)
        @test gof_cr.pval > 1e-3
        @test gof_cr.tv < 0.025
    end

    @testset "3. Level-2 models (T7b, T10, T12, T13, T14, T15, T16) parity vs SellkeRTC" begin
        fixs = build_t1_t20_fixtures()
        by_id = Dict(f.id => f for f in fixs)
        M = 20_000

        l2_specs = [
            (:T7b, 6.0, 1, 100),
            (:T10, 10.0, 2, 100),
            (:T12, 8.0, 1, 100),
            (:T13, 8.0, 4, 100),
            (:T14, 6.0, 2, 140),
            (:T15, 6.0, 1, 100),
            (:T16, 8.0, 2, 100),
        ]

        raw_pvals = Float64[]
        for (idx_m, (id, t_obs, obs_idx, max_val)) in enumerate(l2_specs)
            @testset "$id" begin
                f = by_id[id]
                prob = SellkeProblem(f.rn, f.u0, (0.0, t_obs), f.p)
                c_ind = zeros(Int, max_val + 1)
                c_rtc = zeros(Int, max_val + 1)
                for r in 1:M
                    s_ind = solve(prob, SellkeIndividual(); noise = SellkeNoise(10000 + 2 * idx_m, r), saveat = [t_obs])
                    s_rtc = simulate_rtc(prob.report, prob.u0, (0.0, t_obs);
                                         tape = SellkeNoise(10001 + 2 * idx_m, r), saveat = [t_obs])
                    c_ind[min(s_ind.u[end][obs_idx], max_val) + 1] += 1
                    c_rtc[min(s_rtc.u[end][obs_idx], max_val) + 1] += 1
                end
                res = two_sample_chisq(c_ind, c_rtc)
                cdf_diff = maximum(abs.(cumsum(c_ind ./ M) .- cumsum(c_rtc ./ M)))
                push!(raw_pvals, res.pval)
                @test cdf_diff < 0.025
            end
        end

        # Holm–Bonferroni multiplicity-corrected family-wise check (ADR-008)
        sorted_p = sort(raw_pvals)
        n_fam = length(sorted_p)
        holm_min = minimum(min(1.0, sorted_p[k] * (n_fam - k + 1)) for k in 1:n_fam)
        @test holm_min > 1e-3
    end

    @testset "4. Edge cases: latent-only start, rebasing invariance, maxevents, saveat, SciMLBase" begin
        # 4a. Latent-only start (I = 0, E > 0) must NOT terminate prematurely!
        seir = @sellke_network begin
            @parameters β σ γ N
            β / N, S + I --> E + I
            ~ Gamma(3.0, 1 / (3 * σ)), E --> I
            ~ Gamma(2.0, 1 / (2 * γ)), I --> R
        end
        prob_lat = SellkeProblem(seir, [:S => 45, :E => 5, :I => 0, :R => 0], (0.0, 100.0),
                                 [:β => 0.6, :σ => 0.5, :γ => 0.2, :N => 50.0]; seed = 11001)
        sol_lat = solve(prob_lat, SellkeAuto())
        @test sol_lat.retcode == SciMLBase.ReturnCode.Success
        @test sol_lat.n_events >= 10
        @test sol_lat[:E][end] == 0
        @test sol_lat[:R][end] > 5
        @test all(st -> sum(st) == 50, sol_lat.u)

        # 4b. Deterministic event-count rebasing invariance (ADR-002)
        sir_sirs = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            ω, R --> S
        end
        prob_rb = SellkeProblem(sir_sirs, [:S => 40, :I => 10, :R => 0], (0.0, 30.0),
                                [:β => 0.6, :γ => 0.25, :ω => 0.15, :N => 50.0]; seed = 11002)
        sol_no_rb = solve(prob_rb, SellkeIndividual(rebase_interval = 100_000); save_events = true)
        sol_fr_rb = solve(prob_rb, SellkeIndividual(rebase_interval = 15); save_events = true)
        @test sol_no_rb.rebase_count == 0
        @test sol_fr_rb.rebase_count >= 5
        @test sol_no_rb.events.reaction_ids == sol_fr_rb.events.reaction_ids
        @test isapprox(sol_no_rb.events.times, sol_fr_rb.events.times; atol = 1e-11, rtol = 1e-11)
        @test sol_no_rb.u == sol_fr_rb.u

        # 4c. maxevents resource guard -> SciMLBase.ReturnCode.MaxIters
        sol_cap = solve(prob_rb, SellkeIndividual(); maxevents = 7)
        @test sol_cap.retcode == SciMLBase.ReturnCode.MaxIters
        @test sol_cap.n_events == 7

        # 4d. saveat invariance & piecewise-constant interpolation sol(t)
        grid = collect(0.0:2.5:30.0)
        sol_grid = solve(prob_rb, SellkeIndividual(); saveat = grid, save_events = true)
        @test sol_grid.events.reaction_ids == sol_no_rb.events.reaction_ids
        @test sol_grid.events.times == sol_no_rb.events.times
        for (k, tq) in enumerate(grid)
            @test sol_grid.u[k] == sol_no_rb(tq)
        end

        # 4e. Symbolic indexing (sol[:S] and sol[rn.S]) & RecipesBase plot recipe
        @test sol_lat[:S] == sol_lat[seir.S]
        @test sol_lat[:I] == sol_lat[seir.I]
        @test length(sol_lat) == length(sol_lat.t)
        @eval RecipesBase is_key_supported(::Symbol) = true
        r_data = RecipesBase.apply_recipe(Dict{Symbol, Any}(), sol_lat)
        @test length(r_data) == 4  # 4 species series

        # 4f. SciMLBase.remake with Pass-2 revalidation (ADR-005):
        # Start with ω = 0.0 -> :final_size; remake with ω = 0.1 -> :trajectory!
        prob_w0 = SellkeProblem(sir_sirs, [:S => 45, :I => 5, :R => 0], (0.0, 20.0),
                                [:β => 0.4, :γ => 0.2, :ω => 0.0, :N => 50.0])
        @test prob_w0.report.level === :final_size
        prob_w1 = SciMLBase.remake(prob_w0; p = [:β => 0.4, :γ => 0.2, :ω => 0.1, :N => 50.0])
        @test prob_w1.report.level === :trajectory

        # 4g. SciMLBase.EnsembleProblem (EnsembleSerial == EnsembleThreads via Philox4x64)
        eprob = SciMLBase.EnsembleProblem(prob_lat; prob_func = sellke_ensemble_prob_func)
        esol_ser = solve(eprob, SellkeIndividual(), SciMLBase.EnsembleSerial(); trajectories = 16)
        esol_thr = solve(eprob, SellkeIndividual(), SciMLBase.EnsembleThreads(); trajectories = 16)
        @test length(esol_ser) == 16
        @test [s.u[end] for s in esol_ser] == [s.u[end] for s in esol_thr]

        # 4h. Calling solve(..., SellkeFinalSize()) cleanly directs user to final_size(prob)
        @test_throws ArgumentError solve(prob_w0, SellkeFinalSize())

        # 4i. SellkeAuto dispatches :rtc models (T18 dimer) to SellkeRTC cleanly
        rn_dim = @reaction_network begin
            k, 2X --> Y
        end
        prob_dim = SellkeProblem(rn_dim, [:X => 10, :Y => 0], (0.0, 5.0), [:k => 0.05])
        sol_dim = solve(prob_dim, SellkeAuto())
        @test sol_dim.alg isa SellkeRTC
        @test sol_dim.retcode == SciMLBase.ReturnCode.Success
    end

end
