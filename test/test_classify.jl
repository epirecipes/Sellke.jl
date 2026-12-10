using Test
using Catalyst
using Sellke

@isdefined(ModelFixture) || include("fixtures/models_t1_t20.jl")

@testset "Milestone 1 — Two-Pass Structural & Parametric Classification" begin

    @testset "1. Canonical T1–T20 corpus (level, classic, reasons)" begin
        fixtures = build_t1_t20_fixtures()
        @test length(fixtures) == 21  # T1..T20 with distinct T7a and T7b

        for fx in fixtures
            rep = classify(fx.rn, fx.p; equivalence = :counts)
            @testset "$(fx.id): $(fx.description)" begin
                @test rep.level == fx.expected_level
                @test rep.classic == fx.expected_classic
                if fx.expected_level == :final_size
                    @test rep.level1 !== nothing
                    @test isempty(rep.reasons)
                else
                    @test !isempty(rep.reasons)
                    joined = join(rep.reasons, "\n")
                    for sub in fx.reason_substrings
                        @test occursin(sub, joined)
                    end
                end
            end
        end
    end

    @testset "2. Non-downgraded equivalence contracts (:counts vs :labelled vs :coupled)" begin
        fixtures = Dict(fx.id => fx for fx in build_t1_t20_fixtures())
        for id in (:T17, :T18)
            fx = fixtures[id]
            rep_counts = classify(fx.rn, fx.p; equivalence = :counts)
            rep_label  = classify(fx.rn, fx.p; equivalence = :labelled)
            rep_coup   = classify(fx.rn, fx.p; equivalence = :coupled)
            @test rep_counts.level == :rtc
            @test rep_label.level == :unsupported
            @test rep_coup.level == :unsupported
            @test any(r -> occursin("Contract `:labelled`", r), rep_label.reasons)
            @test any(r -> occursin("Contract `:coupled`", r), rep_coup.reasons)
        end
    end

    @testset "3. Adversarial fixtures (false linearity, nearly rank-1, custom classic=false)" begin
        # 3a. False linearity: agrees with β*S*I/N at I = 0, 1, 2, nonlinear elsewhere!
        rn_false_lin = @reaction_network begin
            β * I / N + c * I * (I - 1) * (I - 2), S --> I
            γ, I --> R
        end
        rep_fl = classify(rn_false_lin, [:β => 0.3, :N => 100.0, :c => 1e-3, :γ => 0.1])
        @test rep_fl.level == :trajectory
        @test any(r -> occursin("L1.4", r), rep_fl.reasons)

        # 3b. Nearly rank-1 routing (p1 = 0.5 vs p2 = 0.5 + 1e-4) must NOT certify as rank 1!
        rn_near_r1 = @reaction_network begin
            p1 * β / N,       S + I --> A + I
            (1 - p1) * β / N, S + I --> 2I
            p2 * κ * β / N,   S + A --> 2A
            (1 - p2) * κ * β / N, S + A --> I + A
            γ, I --> R
            γ, A --> R
        end
        rep_nr1 = classify(rn_near_r1, [:p1 => 0.5, :p2 => 0.5001, :β => 0.4, :κ => 0.5, :γ => 0.2, :N => 100.0])
        @test rep_nr1.level == :trajectory
        @test any(r -> occursin("L1.5", r), rep_nr1.reasons)

        # 3c. Custom rate (no stoichiometric catalyst) + treatment capacity -> classic = false!
        rn_custom_tc = @reaction_network begin
            β * I / N, S --> I
            γ * K / (K + I), I --> R
        end
        rep_ctc = classify(rn_custom_tc, [:β => 0.4, :N => 100.0, :γ => 0.2, :K => 10.0])
        @test rep_ctc.level == :trajectory
        @test rep_ctc.classic == false
    end

    @testset "4. Zero-pruning & Pass-2 revalidation on parameter change (`remake`)" begin
        sirs = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            ω, R --> S
        end
        adapted = adapt_reaction_system(sirs)
        sc = classify_structure(adapted)

        # When ω = 0.0, R --> S is pruned => closes population => Level 1!
        rep_closed = classify_params(sc, [:β => 0.4, :γ => 0.2, :ω => 0.0, :N => 100.0])
        @test rep_closed.level == :final_size
        @test :rx_3 in rep_closed.pruned_reactions

        # Reactivating ω = 0.05 immediately reclassifies to :trajectory (L1.3)!
        rep_open = classify_params(sc, [:β => 0.4, :γ => 0.2, :ω => 0.05, :N => 100.0])
        @test rep_open.level == :trajectory
        @test isempty(rep_open.pruned_reactions)
        @test any(r -> occursin("L1.3", r), rep_open.reasons)
    end

    @testset "5. Conservation-law normalizer proofs & auxiliary counter projection" begin
        sir_closed = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        sc_ok = classify_structure(adapt_reaction_system(sir_closed);
                                   declared_normalizers = [[1, 1, 1]])
        @test isempty(sc_ok.structural_reasons)
        @test sc_ok.conserved_normalizers == [[1, 1, 1]]

        # Non-conserved normalizer on open system MUST be rejected
        sir_open = @reaction_network begin
            μ * (S + I + R), ∅ --> S
            β / (S + I + R), S + I --> 2I
            γ, I --> R
            μ, S --> ∅
            μ, I --> ∅
            μ, R --> ∅
        end
        sc_bad = classify_structure(adapt_reaction_system(sir_open);
                                    declared_normalizers = [[1, 1, 1]])
        @test any(r -> occursin("NOT a conservation law", r), sc_bad.structural_reasons)

        # Pure incidence counter projected cleanly; rate-referenced counter rejected
        sir_cnt = @reaction_network begin
            β / N, S + I --> 2I + C
            γ, I --> R
        end
        rep_cnt_noproj = classify(sir_cnt, [:β => 0.4, :γ => 0.2, :N => 100.0])
        @test rep_cnt_noproj.level == :rtc  # without counter declaration, netstoich has +2 products!

        rep_cnt_proj = classify(sir_cnt, [:β => 0.4, :γ => 0.2, :N => 100.0];
                                counter_species = [:C])
        @test rep_cnt_proj.level == :final_size

        # Counter used in a rate cannot be projected out
        sir_cnt_used = @reaction_network begin
            β / (N + C), S + I --> 2I + C
            γ, I --> R
        end
        sc_cnt_bad = classify_structure(adapt_reaction_system(sir_cnt_used);
                                        counter_species = [:C])
        @test any(r -> occursin("appears in a reaction propensity", r), sc_cnt_bad.structural_reasons)
    end

    @testset "6. Exact oracle self-consistency (DP == Rational Ball == BigFloat Ball == CTMC)" begin
        n, m = 9, 1
        N = n + m
        β, γ = 0.3, 0.1
        R0 = β / γ

        pz_dp = sir_final_size_exact_dp(n, m, R0)
        pz_rat, pz_exact = ball_final_size_exact_rational(n, m, 3//10, Rational{BigInt}(N), 1, 1//10)
        @test sum(pz_exact) == 1//1
        pz_bf = ball_final_size_exact_bigfloat(n, m, β, N, θ -> (1 + θ / BigFloat(γ))^(-1))

        states, Q, idx = sir_ctmc_oracle(N, β, γ)
        abs_idx, B = ctmc_absorption_probs(Q)
        init_row = idx[(n, m)]
        pz_ctmc = zeros(Float64, n + 1)
        for (ai, st_i) in enumerate(abs_idx)
            s_fin, i_fin = states[st_i]
            @test i_fin == 0
            if s_fin > n
                @test B[init_row, ai] == 0.0
            else
                z = n - s_fin
                pz_ctmc[z + 1] = B[init_row, ai]
            end
        end

        @test isapprox(pz_dp, pz_rat; atol = 1e-13)
        @test isapprox(pz_dp, pz_bf;  atol = 1e-13)
        @test isapprox(pz_dp, pz_ctmc; atol = 1e-13)
    end

end
