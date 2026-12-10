using Test
using Catalyst
using Distributions
using SpecialFunctions
using Sellke

@testset "Milestone 2 — @sellke_network DSL, Surrogates & Strict Conflict Rules" begin

    @testset "1. T21 Non-exponential SEIR (@sellke_network) classification & surrogate rates" begin
        seir_t21 = @sellke_network begin
            @parameters β σ k_E α_I λ_I N
            β / N, S + I --> E + I
            ~ Gamma(k_E, 1 / (k_E * σ)), E --> I
            ~ Weibull(α_I, λ_I), I --> R
        end

        @test seir_t21 isa Catalyst.ReactionSystem
        @test has_sellke_metadata(seir_t21)

        p_t21 = [:β => 0.5, :σ => 0.25, :k_E => 3.0, :α_I => 2.0, :λ_I => 5.0, :N => 100.0]
        rep = classify(seir_t21, p_t21)
        @test rep.level === :final_size
        @test rep.classic == true
        @test rep.level1 !== nothing

        # Verify lowered Catalyst surrogate rates equal 1 / E[D] exactly!
        adapted = rep.structural.adapted
        cp = compile_propensities(adapted, p_t21)
        rates = cp([50.0, 1.0, 1.0, 0.0], 0.0)
        # Reaction 2 (E --> I): Gamma(3, 1/(3*0.25)) has mean 1/0.25 = 4.0 -> rate 0.25
        @test isapprox(rates[2], 0.25; rtol = 1e-12)
        # Reaction 3 (I --> R): Weibull(2, 5) has mean 5 * gamma(1.5) -> rate 1 / (5 * gamma(1.5))
        @test isapprox(rates[3], 1.0 / (5.0 * SpecialFunctions.gamma(1.5)); rtol = 1e-12)

        # SellkeRTC MUST refuse to silently run Sellke dwell metadata on CTMC surrogate (ADR-002)
        @test_throws ArgumentError simulate_rtc(seir_t21, [:S => 99, :E => 0, :I => 1, :R => 0],
                                                (0.0, 10.0), p_t21)
    end

    @testset "2. @branch moment-and-routing-matched Markovian surrogate (ADR-001)" begin
        br_sys = @sellke_network begin
            @parameters β p_H μ_H σ_H k_R γ_R N
            β / N, S + I --> 2I
            @branch I begin
                p_H,     ~ LogNormal(μ_H, σ_H),          I --> H
                1 - p_H, ~ Gamma(k_R, 1 / (k_R * γ_R)),  I --> R
            end
        end

        p_br = [:β => 0.4, :p_H => 0.3, :μ_H => 1.5, :σ_H => 0.4,
                :k_R => 4.0, :γ_R => 0.2, :N => 100.0]
        rep = classify(br_sys, p_br)
        @test rep.level === :final_size
        @test rep.classic == true

        # Verify surrogate rates match q_k = p_k / (p_H * E[D_H] + (1 - p_H) * E[D_R])
        dH = LogNormal(1.5, 0.4)
        dR = Gamma(4.0, 1.0 / (4.0 * 0.2))
        expected = surrogate_rates_branching([0.3, 0.7], [dH, dR])
        cp = compile_propensities(rep.structural.adapted, p_br)
        rates = cp([50.0, 1.0, 0.0, 0.0], 0.0)
        @test isapprox(rates[2], expected.rates[1]; rtol = 1e-12)
        @test isapprox(rates[3], expected.rates[2]; rtol = 1e-12)
        # Routing ratio preserved identically
        @test isapprox(rates[2] / (rates[2] + rates[3]), 0.3; rtol = 1e-12)
        # Total mean sojourn preserved identically -> R0 preserved identically!
        @test isapprox(1.0 / (rates[2] + rates[3]), expected.mean_sojourn; rtol = 1e-12)
    end

    @testset "3. CompetingRisks surrogate quadrature accuracy" begin
        # 3a. Two exponentials: exact
        res_exp = surrogate_rates_competing([Exponential(2.0), Exponential(5.0)])
        @test isapprox(res_exp.rates, [0.5, 0.2]; rtol = 1e-13)
        @test isapprox(res_exp.probs, [0.5 / 0.7, 0.2 / 0.7]; rtol = 1e-13)

        # 3b. Erlang(2, scale=1/2) competing with Exponential(scale=1/μ), μ=0.5:
        # Analytic: P(Exp wins) = 1 - (2/(2 + μ))^2; E[min] = (1/μ) * P(Exp wins)
        μ = 0.5
        d1 = Gamma(2.0, 0.5)   # Erlang(2, rate=2)
        d2 = Exponential(1.0 / μ)
        res_ge = surrogate_rates_competing([d1, d2])
        p_exp_exact = 1.0 - (2.0 / (2.0 + μ))^2
        mean_min_exact = p_exp_exact / μ
        @test isapprox(res_ge.probs[2], p_exp_exact; atol = 1e-10)
        @test isapprox(res_ge.probs[1], 1.0 - p_exp_exact; atol = 1e-10)
        @test isapprox(res_ge.mean_min, mean_min_exact; atol = 1e-10)

        # 3c. Exponential(rate=λ) competing with Dirac(τ):
        # Analytic: P(Exp wins) = 1 - exp(-λτ), E[min] = (1 - exp(-λτ))/λ
        λ, τ = 0.4, 3.0
        res_ed = surrogate_rates_competing([Exponential(1.0 / λ), Dirac(τ)])
        @test isapprox(res_ed.probs[1], 1.0 - exp(-λ * τ); atol = 1e-10)
        @test isapprox(res_ed.probs[2], exp(-λ * τ); atol = 1e-10)
        @test isapprox(res_ed.mean_min, (1.0 - exp(-λ * τ)) / λ; atol = 1e-10)
    end

    @testset "4. Macro hygiene (local custom distribution + explicit mean_rate + heterogeneity)" begin
        # Local custom distribution builder inside @testset scope
        local_shape = 3.0
        my_gamma(θ) = Gamma(local_shape, θ)

        rn_custom = @sellke_network begin
            @parameters β θ N k_s k_i
            @species S(t) [susceptibility = Gamma(k_s, 1 / k_s)]
            @species I(t) [infectivity = Gamma(k_i, 1 / k_i)]
            @species R(t)
            @species C(t) [sellke_species = :counter]
            β / N, S + I --> 2I + C
            (~ my_gamma(θ), mean_rate = 1 / (3 * θ)), I --> R
        end

        p_c = [:β => 0.5, :θ => 1.0, :N => 50.0, :k_s => 2.0, :k_i => 2.0]
        rep = classify(rn_custom, p_c)
        @test rep.level === :final_size
        @test rep.classic == true
        # Counter C automatically detected from DSL tag
        @test length(rep.structural.counter_indices) == 1
        exits = compile_autonomous_exits(rep)
        i_idx = findfirst(==(:I), rep.structural.adapted.species_names)
        @test exits[i_idx].dists[1] == Gamma(3.0, 1.0)
    end

    @testset "5. Strict conflict & domain rejections (ADR-001, ADR-006)" begin
        # 5a. Conflicting multi-tier spec: @sellke_network + programmatic with_sellke on same compartment
        rn_g = @sellke_network begin
            β / N, S + I --> 2I
            ~ Gamma(3.0, 1 / (3 * γ)), I --> R
        end
        @test_throws ArgumentError with_sellke(rn_g; exits = [(:I => :R) => Weibull(2.0, 5.0)])

        # 5b. Non-exponential ~ Dist placed on a DRIVEN compartment is rejected
        rn_bad_driven = @sellke_network begin
            β / N, S + I --> 2I
            ~ Gamma(2.0, 1.0), S --> V
            γ, I --> R
        end
        rep_bad = classify(rn_bad_driven, [:β => 0.4, :γ => 0.2, :N => 50.0])
        @test_throws ArgumentError compile_autonomous_exits(rep_bad)

        # 5c. Initial-condition validation (ADR-006: valid M2b policies accepted, bogus rejected)
        @test validate_initial_condition(:fresh) === :fresh
        @test validate_initial_condition(:equilibrium) === :equilibrium
        @test validate_initial_condition(GrowthAge(0.1)) == GrowthAge(0.1)
        @test_throws ArgumentError validate_initial_condition(:bogus_ic)
        @test_throws ArgumentError GrowthAge(-0.5)
        @test_throws ArgumentError SellkeProblem(rn_g, [:S => 49, :I => 1, :R => 0], (0.0, 50.0),
                                                 [:β => 0.4, :γ => 0.2, :N => 50.0];
                                                 initial_condition = :bogus_ic)
    end

end
