using Test
using Catalyst
using Distributions
using Statistics
using Sellke

@testset "Milestone 5 — Experimental Modules, Documentation & Packaging" begin

    # -----------------------------------------------------------------------
    # 1. Explicit namespace isolation: Experimental stays under Sellke.Experimental
    # -----------------------------------------------------------------------
    @testset "1. Experimental namespace hygiene" begin
        @test isdefined(Sellke, :Experimental)
        @test !(:LowRankMixing in names(Sellke))
        @test !(:DSASpec in names(Sellke))
        @test :LowRankMixing in names(Sellke.Experimental)
        @test :DSASpec in names(Sellke.Experimental)
    end

    # -----------------------------------------------------------------------
    # 2. LowRankMixing / lowrank_final_size:
    #    (a) Rank-1 homogeneous matches exact DP SIR final-size oracle!
    #    (b) Rank-2 two-group proportionate/assortative mixing matches multitype SellkeFinalSize!
    # -----------------------------------------------------------------------
    @testset "2. Experimental.LowRankMixing exact final-size parity" begin
        Exp = Sellke.Experimental

        # 2a. Rank-1 homogeneous SIR (N = 12, I0 = 1, β = 0.45, γ = 0.25 => R0 = 1.8)
        N = 12
        β, γ = 0.45, 0.25
        W_sus = fill(1.0, N, 1)
        W_inf = fill(β / N, N, 1)
        lr = Exp.LowRankMixing(W_sus, W_inf)

        dwell = Exponential(1.0 / γ)
        M = 15_000
        counts = zeros(Int, N)
        for r in 1:M
            res = Exp.lowrank_final_size(lr, [1], dwell; noise = SellkeNoise(51001, r))
            counts[res.final_size + 1] += 1
        end
        p_exact = sir_final_size_exact_dp(N - 1, 1, β / γ)
        g = pooled_chisq_gof(counts, p_exact)
        tv = 0.5 * sum(abs.(counts ./ M .- p_exact))
        @test g.pval > 1e-3
        @test tv < 0.02

        # 2b. Rank-2 two-group assortative mixing vs exact multitype SellkeFinalSize!
        # Group A: nodes 1..6 (initial infected: node 1)
        # Group B: nodes 7..12
        # Mixing matrix B = [b_AA b_AB; b_BA b_BB] = W_sus_grp * W_inf_grp' (rank 2!)
        rn_2g = @reaction_network begin
            b11, S1 + I1 --> 2I1
            b12, S1 + I2 --> I1 + I2
            b21, S2 + I1 --> I2 + I1
            b22, S2 + I2 --> 2I2
            γ, I1 --> R1
            γ, I2 --> R2
        end
        b11, b12, b21, b22 = 0.06, 0.02, 0.015, 0.05
        rep_2g = classify(rn_2g, [:b11 => b11, :b12 => b12, :b21 => b21, :b22 => b22, :γ => γ])
        u0_2g = [5, 1, 0, 6, 0, 0]

        # W_sus = [e_1 (for group 1); e_2 (for group 2)], W_inf[j, r] = B[r, group(j)]
        W_s2 = zeros(Float64, 12, 2)
        W_i2 = zeros(Float64, 12, 2)
        for j in 1:6
            W_s2[j, 1] = 1.0
            W_i2[j, 1] = b11
            W_i2[j, 2] = b21
        end
        for j in 7:12
            W_s2[j, 2] = 1.0
            W_i2[j, 1] = b12
            W_i2[j, 2] = b22
        end
        lr2 = Exp.LowRankMixing(W_s2, W_i2)

        M2 = 12_000
        c_lr2 = zeros(Int, 12)
        c_fs2 = zeros(Int, 12)
        for r in 1:M2
            res_lr = Exp.lowrank_final_size(lr2, [1], dwell; noise = SellkeNoise(51002, r))
            c_lr2[res_lr.final_size + 1] += 1
            res_fs = final_size(rep_2g, u0_2g; noise = SellkeNoise(51003, r))
            c_fs2[res_fs.total_infected + 1] += 1
        end
        cmp2 = two_sample_chisq(c_lr2, c_fs2)
        @test cmp2.pval > 1e-3

        # Validation guards
        @test_throws ArgumentError Exp.LowRankMixing(ones(3, 2), ones(4, 2))
        @test_throws ArgumentError Exp.LowRankMixing([-1.0 0.0; 0.0 1.0], ones(2, 2))
    end

    # -----------------------------------------------------------------------
    # 3. Dynamic Survival Analysis (DSA — KhudaBukhsh et al. 2020–2023):
    #    (a) Exact SIR first integral invariant: I(t) + S(t) - (γ/β) log S(t) == 1 + ρ
    #    (b) ∫_0^T f_T(t) dt == 1 - S(T)
    #    (c) dsa_loglikelihood peaks near true β on simulated large-N SIR infection times!
    # -----------------------------------------------------------------------
    @testset "3. Experimental.DSASpec ODE invariants & likelihood recovery" begin
        Exp = Sellke.Experimental

        β_true, γ_true, ρ_true = 0.6, 0.2, 0.02
        spec = Exp.DSASpec(β_true, γ_true, ρ_true)
        grid = collect(0.0:0.5:25.0)
        res = Exp.dsa_survival_curve(spec, grid; dt_max = 1e-3)

        # First integral conservation across all t ∈ [0, 25]
        inv0 = 1.0 + ρ_true
        for k in eachindex(grid)
            inv_k = res.I[k] + res.S[k] - (γ_true / β_true) * log(res.S[k])
            @test isapprox(inv_k, inv0; atol = 1e-9)
        end
        # Monotone survival & nonnegative density
        @test all(diff(res.S) .<= 0.0)
        @test all(res.infection_density .>= 0.0)

        # Verify large-N SIR Sellke simulation infection times peak DSA log-likelihood near β_true
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        N_big = 2_000
        I0 = round(Int, ρ_true * N_big)
        S0 = N_big - I0
        # Rescale β so β_sir * (S0/N_big) matches mean-field DSA β_true (where S(0)=1, I(0)=ρ)
        # In DSA: dS/dt = -β S I with S(0)=1, I(0)=ρ, so total pop is S0(1+ρ); β_sir = β_true * N_big / S0
        β_sir = β_true * N_big / S0
        prob = SellkeProblem(sir, [:S => S0, :I => I0, :R => 0], (0.0, 20.0),
                             [:β => β_sir, :γ => γ_true, :N => Float64(N_big)];
                             equivalence = :counts)
        sol = solve(prob, SellkeOrderStat(); noise = SellkeNoise(52001, 1), save_events = true)
        inf_times = [sol.events.times[k] for k in eachindex(sol.events.times)
                     if sol.events.reaction_ids[k] == 1 && 0.0 < sol.events.times[k] <= 20.0]
        @test length(inf_times) > 500

        ll_low  = Exp.dsa_loglikelihood(Exp.DSASpec(0.35, γ_true, ρ_true), inf_times, 20.0)
        ll_true = Exp.dsa_loglikelihood(Exp.DSASpec(0.60, γ_true, ρ_true), inf_times, 20.0)
        ll_high = Exp.dsa_loglikelihood(Exp.DSASpec(0.95, γ_true, ρ_true), inf_times, 20.0)
        @test isfinite(ll_true)
        @test ll_true > ll_low
        @test ll_true > ll_high

        # Validation guards
        @test_throws ArgumentError Exp.DSASpec(-0.1, 0.2, 0.01)
        @test_throws ArgumentError Exp.dsa_loglikelihood(spec, [0.0, 1.0], 5.0)
        @test_throws ArgumentError Exp.dsa_loglikelihood(spec, [6.0], 5.0)
    end

    # -----------------------------------------------------------------------
    # 4. Documentation, Benchmark & Extension File Integrity
    # -----------------------------------------------------------------------
    @testset "4. Documentation, benchmark & extension files present" begin
        root = dirname(@__DIR__)
        for rel in [
            "README.md",
            "LICENSE",
            "docs/make.jl",
            "docs/src/index.md",
            "docs/src/vignette_nonmarkovian.md",
            "docs/src/vignette_coupling_inference.md",
            "docs/src/vignette_networks_hybrid.md",
            "docs/src/vignettes.md",
            "vignettes/_quarto.yml",
            "vignettes/Project.toml",
            "vignettes/manifest.jl",
            "vignettes/verify_vignettes.jl",
            "vignettes/index.qmd",
            "vignettes/01_sir_basics.qmd",
            "vignettes/02_classification_and_engines.qmd",
            "vignettes/03_exact_ctmc_and_gradient_oracles.qmd",
            "vignettes/04_non_exponential_dsl.qmd",
            "vignettes/05_initial_conditions_and_heterogeneity.qmd",
            "vignettes/06_dsl_interventions_stratification_observations.qmd",
            "vignettes/12_networks_and_households.qmd",
            "vignettes/15_problem_converters.qmd",
            "vignettes/24_transmission_trees_and_diagnostics.qmd",
            "vignettes/27_discrete_time_sellke.qmd",
            "vignettes/29_mass_asymptomatic_testing_and_control.qmd",
            "benchmark/benchmarks.jl",
            "ext/SellkeGraphsExt.jl",
            "ext/SellkeQuadGKExt.jl",
            "ext/SellkeOrdinaryDiffEqExt.jl",
            "ext/SellkePDMPExt.jl",
            "ext/SellkePhylodynamicsExt.jl",
            "ext/SellkeReproductiveNumbersExt.jl",
        ]
            @test isfile(joinpath(root, rel))
        end
    end
end
