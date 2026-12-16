using Test
using Sellke
using Catalyst
using Distributions
using Graphs
using JumpProcesses
using Random
using SciMLBase
using SpecialFunctions
using Statistics

# Nested-AD-capable minimal Dual type for testing R7-H14 (2nd derivatives at zero-primal hazards)
struct _DualV7{T <: Real} <: Real
    val::T
    der::T
end
_DualV7(v::Real, d::Real) = begin
    T = promote_type(typeof(v), typeof(d))
    _DualV7{T}(convert(T, v), convert(T, d))
end
(::Type{_DualV7{T}})(x::Real) where {T <: Real} = _DualV7{T}(convert(T, x), zero(T))
(::Type{_DualV7{T}})(x::_DualV7{T}) where {T <: Real} = x
Base.convert(::Type{_DualV7{T}}, x::Real) where {T <: Real} = _DualV7{T}(convert(T, x), zero(T))
Base.convert(::Type{_DualV7{T}}, x::_DualV7{T}) where {T <: Real} = x
Base.convert(::Type{_DualV7{T}}, x::_DualV7) where {T <: Real} = _DualV7{T}(convert(T, x.val), convert(T, x.der))
Base.promote_rule(::Type{_DualV7{T}}, ::Type{S}) where {T <: Real, S <: Real} = _DualV7{promote_type(T, S)}
Base.promote_rule(::Type{_DualV7{T}}, ::Type{_DualV7{S}}) where {T <: Real, S <: Real} = _DualV7{promote_type(T, S)}
Base.float(x::_DualV7) = _DualV7(float(x.val), float(x.der))
Base.zero(::Type{_DualV7{T}}) where {T <: Real} = _DualV7{T}(zero(T), zero(T))
Base.one(::Type{_DualV7{T}}) where {T <: Real} = _DualV7{T}(one(T), zero(T))
Base.isfinite(x::_DualV7) = isfinite(x.val) && isfinite(x.der)
Base.isnan(x::_DualV7) = isnan(x.val) || isnan(x.der)
Base.isless(a::_DualV7, b::_DualV7) = isless(a.val, b.val)
Base.:<(a::_DualV7, b::_DualV7) = a.val < b.val
Base.:<=(a::_DualV7, b::_DualV7) = a.val <= b.val
Base.:(==)(a::_DualV7, b::_DualV7) = a.val == b.val
Base.abs(x::_DualV7) = x.val < zero(x.val) ? _DualV7(-x.val, -x.der) : x
Base.:-(x::_DualV7) = _DualV7(-x.val, -x.der)
Base.:+(a::_DualV7, b::_DualV7) = _DualV7(a.val + b.val, a.der + b.der)
Base.:-(a::_DualV7, b::_DualV7) = _DualV7(a.val - b.val, a.der - b.der)
Base.:*(a::_DualV7, b::_DualV7) = _DualV7(a.val * b.val, a.der * b.val + a.val * b.der)
Base.:/(a::_DualV7, b::_DualV7) = _DualV7(a.val / b.val, (a.der * b.val - a.val * b.der) / (b.val * b.val))
Base.inv(a::_DualV7) = _DualV7(inv(a.val), -a.der / (a.val * a.val))
Base.log(a::_DualV7) = _DualV7(log(a.val), a.der / a.val)
Base.log1p(a::_DualV7) = _DualV7(log1p(a.val), a.der / (one(a.val) + a.val))
Base.exp(a::_DualV7) = (e = exp(a.val); _DualV7(e, e * a.der))
Base.sqrt(a::_DualV7) = (s = sqrt(a.val); _DualV7(s, a.der / (2 * s)))
Base.:^(a::_DualV7, b::_DualV7) = exp(b * log(a))
Base.:^(a::_DualV7, n::Integer) = n == 0 ? one(a) : (n == 1 ? a : (n == 2 ? a * a : exp(n * log(a))))
SpecialFunctions.loggamma(a::_DualV7) = _DualV7(SpecialFunctions.loggamma(a.val), SpecialFunctions.digamma(a.val) * a.der)
SpecialFunctions.digamma(a::_DualV7) = _DualV7(SpecialFunctions.digamma(a.val), SpecialFunctions.trigamma(a.val) * a.der)

# Primal extractor for nested _DualV7
Sellke._primal_f64(x::_DualV7) = Sellke._primal_f64(x.val)

@testset "Round 7 Code Review Regressions" begin

    # =========================================================================
    # R7-C1 & R7-C2: Critical fixes
    # =========================================================================
    @testset "R7-C1 & R7-C2: ReproductiveNumbers ext field & Discrete :per_agent L1 parity" begin
        # R7-C1: Verify SellkeReproductiveNumbersExt does not touch nonexistent prob.contact
        ext_src = read(joinpath(@__DIR__, "..", "ext", "SellkeReproductiveNumbersExt.jl"), String)
        @test !occursin("prob.contact", ext_src)
        @test !(:contact in fieldnames(SellkeProblem))

        # R7-C2: Discrete :per_agent (heterogeneous susceptibility) multi-outcome Level-1 pathwise parity
        rn_2out = @sellke_network begin
            @parameters β1 β2 γ N
            @species S(t) [susceptibility = Gamma(2.0, 0.5)] I1(t) I2(t) R(t)
            β1 / N, S + I1 --> 2I1
            β2 / N, S + I1 --> I2 + I1
            β1 / N, S + I2 --> I1 + I2
            β2 / N, S + I2 --> 2I2
            γ, I1 --> R
            γ, I2 --> R
        end
        prob_2out = SellkeProblem(rn_2out, [:S => 40, :I1 => 2, :I2 => 1, :R => 0], (0.0, 200.0),
                                  [:β1 => 0.35, :β2 => 0.25, :γ => 0.2, :N => 43.0];
                                  equivalence = :coupled, seed = 701)
        for rep in 1:8
            fs = final_size(prob_2out; replicate = rep)
            sol_d = solve(prob_2out, SellkeDiscrete(dt = 0.05); replicate = rep)
            @test (40 - sol_d[:S][end]) == fs.total_infected
        end
    end

    # =========================================================================
    # R7-H1, R7-H2, R7-H6, R7-H8, R7-L5, R7-L8, R7-P6: Solvers, Contact, Pools
    # =========================================================================
    @testset "R7-H1/H2/H6/H8/L5/L8/P6: OrderStat rebase, MultiLayer p=1, LANE_PULSE, combined guard" begin
        # R7-H1: SellkeOrderStat rebase preserves absorbing heterogeneous-infectivity u_eff
        rn_abs_het = @sellke_network begin
            @parameters β N
            @species S(t) I(t) [infectivity = Dirac(2.0)]
            β / N, S + I --> 2I
        end
        prob_ah = SellkeProblem(rn_abs_het, [:S => 30, :I => 2], (0.0, 50.0),
                                [:β => 0.5, :N => 32.0]; equivalence = :counts, seed = 702)
        sol_no_rb = solve(prob_ah, SellkeOrderStat(; rebase_interval = 10_000))
        sol_rb    = solve(prob_ah, SellkeOrderStat(; rebase_interval = 2))
        @test sol_rb[:S][end] == 0
        @test sol_rb[:S][end] == sol_no_rb[:S][end]
        @test isapprox(sol_rb.t[end], sol_no_rb.t[end]; rtol = 1e-10)

        # R7-H2 & R7-P6: Probability-one MultiLayer edge & thread-safe cold cache
        ml_p1 = MultiLayer(2, [(groups = [[1, 2]], β = 1.0, freq_dep = false)])
        rn_rf = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        prob_ml1 = SellkeProblem(rn_rf, [:S => 1, :I => 1, :R => 0], (0.0, 2.0),
                                 [:β => 1.0, :γ => 1.0]; seed = 703)
        sol_ml1 = solve(prob_ml1, SellkeDiscrete(dt = 1.0, hazard_mode = :probability, contact = ml_p1))
        @test sol_ml1[:S][2] == 0
        @test sol_ml1[:I][2] == 1

        # Concurrent cold MultiLayer network build (R7-P6)
        ml_cold = MultiLayer(10, [(groups = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], β = 0.5, freq_dep = true)])
        nets = Vector{NetworkContact}(undef, 4)
        Threads.@threads for k in 1:4
            nets[k] = Sellke._get_cached_multilayer_net(ml_cold; prob_mode = true)
        end
        @test all(n -> n === nets[1], nets)

        # R7-H6: Dedicated LANE_PULSE distinct from LANE_DONOR
        @test Sellke.LANE_PULSE != Sellke.LANE_DONOR

        # R7-H8: exit_grouping = :combined + [susceptibility] + non-infection competing exit rejected everywhere
        rn_comb_het = @sellke_network begin
            @parameters β ν γ N
            @species S(t) [susceptibility = Gamma(2.0, 0.5)] I(t) R(t) V(t)
            β / N, S + I --> 2I
            ν,     S --> V, [role = :vaccination]
            γ,     I --> R
        end
        prob_ch = SellkeProblem(rn_comb_het, [:S => 20, :I => 2, :R => 0, :V => 0], (0.0, 10.0),
                                [:β => 0.4, :ν => 0.1, :γ => 0.2, :N => 22.0];
                                exit_grouping = :combined, seed = 704)
        @test_throws ArgumentError solve(prob_ch, SellkeIndividual())
        @test_throws ArgumentError solve(prob_ch, SellkeHybrid())
        @test_throws ArgumentError solve(prob_ch, SellkeDiscrete(dt = 0.5))

        # R7-L5: SellkeGraphsExt accepts non-Int vertex types (SimpleGraph{Int32})
        g32 = SimpleGraph{Int32}(4)
        add_edge!(g32, Int32(1), Int32(2))
        add_edge!(g32, Int32(2), Int32(3))
        nc32 = NetworkContact(g32)
        @test nc32.N == 4
        @test length(nc32.out_neighbors[1]) == 1

        # R7-L8: StatePulse inner constructor validation
        @test_throws ArgumentError StatePulse(:invalid, :S, :I, 5, false)
        @test_throws ArgumentError StatePulse(:transfer, :S, :I, -1, false)
        @test_throws ArgumentError StatePulse(:transfer, nothing, :I, 5, false)
        @test_throws ArgumentError StatePulse(:add, :S, :I, 5, false)
        @test StatePulse(:add, nothing, :I, 5, false).amount == 5
    end

    # =========================================================================
    # R7-H7: Simultaneous tied events at t == t_end and equal-time saveat
    # =========================================================================
    @testset "R7-H7: Tied events at t == t_end and equal-time saveat across all continuous solvers" begin
        rn_tied = @sellke_network begin
            @parameters β τ_d N
            @species S(t) I(t) R(t)
            β / N, S + I --> 2I
            (~ Dirac(τ_d)), I --> R
        end
        # All 3 initial I exit deterministically at t = 5.0 (tiny β keeps S active with 0 infections)
        prob_t5 = SellkeProblem(rn_tied, [:S => 10, :I => 3, :R => 0], (0.0, 5.0),
                                [:β => 1e-12, :τ_d => 5.0, :N => 13.0]; seed = 705)
        prob_t10 = SellkeProblem(rn_tied, [:S => 10, :I => 3, :R => 0], (0.0, 10.0),
                                 [:β => 1e-12, :τ_d => 5.0, :N => 13.0]; seed = 705)
        for alg in (SellkeIndividual(), SellkeOrderStat(), SellkeHybrid())
            sol5 = solve(prob_t5, alg)
            @test sol5[:I][end] == 0
            @test sol5[:R][end] == 3

            sol5_sv = solve(prob_t5, alg; saveat = [0.0, 5.0])
            @test sol5_sv[:I][end] == 0
            @test sol5_sv[:R][end] == 3

            sol10_sv = solve(prob_t10, alg; saveat = [0.0, 5.0, 10.0])
            @test sol10_sv[:I][2] == 0
            @test sol10_sv[:R][2] == 3
            @test sol10_sv[:I][3] == 0
            @test sol10_sv[:R][3] == 3
        end

        # Same check for SellkeNetwork (NetworkContact & Households)
        nc13 = complete_network(13)
        hh13 = Households([6, 7]; β_local = 0.0, β_global = 1e-12)
        for c in (nc13, hh13)
            sol_n5 = solve(prob_t5, SellkeNetwork(c))
            @test sol_n5[:I][end] == 0 && sol_n5[:R][end] == 3
            sol_n10 = solve(prob_t10, SellkeNetwork(c); saveat = [0.0, 5.0, 10.0])
            @test sol_n10[:I][2] == 0 && sol_n10[:R][2] == 3
        end
    end

    # =========================================================================
    # R7-H9, R7-H10, R7-H11: Multi-epoch carry, competing ties, ~ Dist(t) birth time
    # =========================================================================
    @testset "R7-H9/H10/H11: Epoch-tracked carry, competing-clock ties, ~ Dist(t) birth time" begin
        # R7-H9: Epoch-tracked carry across carry_autonomous=false followed by carry_autonomous=true
        rn_ep = @sellke_network begin
            @parameters d_rec
            @species I(t) R(t)
            (~ Dirac(d_rec)), I --> R
        end
        ivs_ep = [
            ScheduledIntervention(2.0, [:d_rec => 3.0]; carry_autonomous = false),
            ScheduledIntervention(5.0, [:d_rec => 12.0]; carry_autonomous = true),
        ]
        # Occupant entered at t=0 under Dirac(10). At t=2 (no carry) it remains at t=10 (epoch 1).
        # At t=5 (carry=true), carrying from epoch 1 (Dirac(10) -> Dirac(12)) yields exit at t=12!
        # (Without epoch tracking, old_sp was Dirac(3) with dv_old=3 <= age=5 -> premature exit at t=5!)
        prob_ep = SellkeProblem(rn_ep, [:I => 1, :R => 0], (0.0, 15.0), [:d_rec => 10.0];
                                interventions = ivs_ep, seed = 706)
        sol_ep_h = solve(prob_ep, SellkeHybrid(); save_events = true)
        @test length(sol_ep_h.events.times) == 1
        @test isapprox(sol_ep_h.events.times[1], 12.0; atol = 1e-9)
        sol_ep_d = solve(prob_ep, SellkeDiscrete(dt = 1.0); save_events = true)
        @test length(sol_ep_d.events.times) == 1
        @test isapprox(sol_ep_d.events.times[1], 12.0; atol = 1e-9)

        # R7-H10: Competing-clock ties (Dirac(4) vs Dirac(4)) in carry AND likelihood
        rn_tie = @sellke_network begin
            @parameters d1 d2
            @species I(t) R1(t) R2(t)
            (~ Dirac(d1)), I --> R1
            (~ Dirac(d2)), I --> R2
        end
        # Unchanged tied model: first exit wins at t = 4 and path likelihood is 0.0 (NOT -Inf!)
        prob_tie_unch = SellkeProblem(rn_tie, [:I => 1, :R1 => 0, :R2 => 0], (0.0, 10.0),
                                      [:d1 => 4.0, :d2 => 4.0]; seed = 707)
        sol_tie_unch = solve(prob_tie_unch, SellkeIndividual(); save_events = true)
        @test sol_tie_unch[:R1][end] == 1 && sol_tie_unch[:R2][end] == 0
        @test isapprox(loglikelihood_sellke_path(sol_tie_unch), 0.0; atol = 1e-12)

        # Carrying first deadline from 4 -> 8 at t = 2 lets the second deadline win at t = 4!
        iv_tie = [ScheduledIntervention(2.0, [:d1 => 8.0]; carry_autonomous = true)]
        prob_tie_iv = SellkeProblem(rn_tie, [:I => 1, :R1 => 0, :R2 => 0], (0.0, 10.0),
                                    [:d1 => 4.0, :d2 => 4.0]; interventions = iv_tie, seed = 707)
        sol_tie_h = solve(prob_tie_iv, SellkeHybrid(); save_events = true)
        @test sol_tie_h[:R2][end] == 1 && sol_tie_h[:R1][end] == 0
        @test isapprox(sol_tie_h.events.times[1], 4.0; atol = 1e-9)
        sol_tie_d = solve(prob_tie_iv, SellkeDiscrete(dt = 1.0); save_events = true)
        @test sol_tie_d[:R2][end] == 1 && sol_tie_d[:R1][end] == 0
        @test isapprox(sol_tie_d.events.times[1], 4.0; atol = 1e-9)

        # R7-H11: Non-fresh occupant evaluates ~ Dist(t) at true birth time t_birth = t0 - age
        rn_td = @sellke_network begin
            @parameters d_lo d_hi
            @species I(t) R(t)
            (~ Dirac(t < 9.0 ? d_lo : d_hi)), I --> R
        end
        # t0 = 10, initial age = 2 => t_birth = 8 < 9 => dwell = 5 => exit at 8 + 5 = 13!
        prob_td = SellkeProblem(rn_td, [:I => 1, :R => 0], (10.0, 25.0),
                                [:d_lo => 5.0, :d_hi => 12.0];
                                initial_condition = InitialHistory([:I => [2.0]]), seed = 708)
        sol_td = solve(prob_td, SellkeIndividual(); save_events = true)
        @test length(sol_td.events.times) == 1
        @test isapprox(sol_td.events.times[1], 13.0; atol = 1e-9)
        @test isapprox(loglikelihood_sellke_path(sol_td), 0.0; atol = 1e-12)

        # Reject :equilibrium and GrowthAge on entry-time-dependent ~ Dist(t)
        prob_td_eq = SellkeProblem(rn_td, [:I => 1, :R => 0], (0.0, 20.0),
                                   [:d_lo => 5.0, :d_hi => 12.0]; initial_condition = :equilibrium)
        @test_throws ArgumentError solve(prob_td_eq, SellkeIndividual())
        prob_td_gr = SellkeProblem(rn_td, [:I => 1, :R => 0], (0.0, 20.0),
                                   [:d_lo => 5.0, :d_hi => 12.0]; initial_condition = GrowthAge(0.1))
        @test_throws ArgumentError solve(prob_td_gr, SellkeIndividual())
    end

    # =========================================================================
    # R7-H3, R7-H12, R7-H13, R7-H14, R7-M9, R7-M12, R7-M13, R7-L6, R7-L7, R7-P7
    # =========================================================================
    @testset "R7-H3/H12/H13/H14/M9/M12/M13/L6/L7/P7: Metadata, stratify, likelihoods, nested AD" begin
        # R7-H12: Documented with_sellke tag syntax `exits = [:heal => PassageSpec(Dirac(5.0))]`
        rn_tag = @reaction_network begin
            γ, I --> R, [misc = (sellke_rx = :heal,)]
        end
        rn_tag_w = with_sellke(rn_tag; exits = [:heal => PassageSpec(Dirac(5.0))])
        sol_tw = solve(SellkeProblem(rn_tag_w, [:I => 1, :R => 0], (0.0, 10.0), [:γ => 1.0]),
                       SellkeIndividual(); save_events = true)
        @test isapprox(sol_tw.events.times[1], 5.0; atol = 1e-12)
        @test_throws ArgumentError with_sellke(rn_tag; exits = [:missing_tag => PassageSpec(Dirac(5.0))])
        @test_throws ArgumentError with_sellke(rn_tag; exits = [:heal => PassageSpec(Dirac(5.0); rx_tag = :other)])

        # R7-H3 & R7-P7: Tagged Exponential(2) exit alongside ordinary rate-1 exit to same destination
        rn_same_dest = @reaction_network begin
            γ1, I --> R, [misc = (sellke_rx = :slow_rec,)]
            γ2, I --> R
        end
        rn_sd_w = with_sellke(rn_same_dest; exits = [:slow_rec => PassageSpec(Exponential(2.0); source = :I, dest = :R)])
        prob_sd = SellkeProblem(rn_sd_w, [:I => 1, :R => 0], (0.0, 0.01), [:γ1 => 1.0, :γ2 => 1.0]; seed = 709)
        sol_sd = solve(prob_sd, SellkeIndividual(); save_events = true)
        if isempty(sol_sd.events.times)
            # Rate 0.5 (tagged) + Rate 1.0 (untagged) = 1.5 -> log-survival over 0.01 is -0.015!
            @test isapprox(loglikelihood_sellke_path(sol_sd), -0.015; atol = 1e-12)
            # Repeated call hits cached structural likelihood metadata
            @test haskey(sol_sd.report.cache.sellke_ll_struct, :role)
            @test isapprox(loglikelihood_sellke_path(sol_sd), -0.015; atol = 1e-12)
        end

        # R7-H13: stratify preserves partially tagged BranchSpec
        rn_pbr = @reaction_network begin
            p1, I --> R1, [misc = (sellke_rx = :br1,)]
            p2, I --> R2
        end
        bs_part = BranchSpec(:I, [:br1, :untagged_r2], [:R1, :R2],
                             Any[p -> p[:p1], p -> p[:p2]],
                             Any[_ -> Gamma(2.0, 1.0), _ -> Gamma(3.0, 1.0)],
                             [:p1, :p2], "partial_tag_branch")
        rn_pbr_w = with_sellke(rn_pbr; branches = bs_part)
        rn_strat = stratify(rn_pbr_w, :age => [:y, :o])
        rep_st = classify(rn_strat, [:p1 => 0.4, :p2 => 0.6])
        aex_st = compile_autonomous_exits(rep_st)
        idx_Iy = findfirst(==(:I_y), rep_st.structural.adapted.species_names)
        idx_Io = findfirst(==(:I_o), rep_st.structural.adapted.species_names)
        @test aex_st[idx_Iy].policy === :branching
        @test aex_st[idx_Io].policy === :branching

        # R7-H14: Nested AD preserves 2nd derivative at zero-valued driven AND autonomous hazards
        rn_ad0 = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        prob_ad0 = SellkeProblem(rn_ad0, [:S => 10, :I => 1, :R => 0], (0.0, 0.01),
                                 [:β => 0.0, :γ => 0.0]; seed = 710)
        sol_ad0 = solve(prob_ad0, SellkeIndividual(); save_events = true)
        @test isempty(sol_ad0.events.times)
        # Nested dual for b = 0: b_2 = _DualV7(_DualV7(0.0, 1.0), _DualV7(1.0, 0.0)) => b_2^2 has d²/db² = 2.0
        b2 = _DualV7(_DualV7(0.0, 1.0), _DualV7(1.0, 0.0))
        ll_b = loglikelihood_sellke_path(sol_ad0, [:β => b2 * b2, :γ => 0.0])
        @test isapprox(ll_b.val.val, 0.0; atol = 1e-12)
        @test isapprox(ll_b.der.der, -0.2; atol = 1e-12)  # d²/db²(-10 * b² * 0.01) = -0.2
        ll_g = loglikelihood_sellke_path(sol_ad0, [:β => 0.0, :γ => b2 * b2])
        @test isapprox(ll_g.der.der, -0.02; atol = 1e-12) # d²/db²(-1 * b² * 0.01) = -0.02

        # R7-M9: sellke_residuals under exit_grouping = :combined never scores vaccination as infection
        rn_v = @sellke_network begin
            @parameters β ν γ N
            @species S(t) I(t) R(t) V(t)
            β / N, S + I --> 2I
            ν,     S --> V, [role = :vaccination]
            γ,     I --> R
        end
        prob_v = SellkeProblem(rn_v, [:S => 10, :I => 1, :R => 0, :V => 0], (0.0, 5.0),
                               [:β => 1e-9, :ν => 1.0, :γ => 0.1, :N => 11.0];
                               exit_grouping = :combined, seed = 711)
        sol_v = solve(prob_v, SellkeIndividual(); save_events = true)
        @test sol_v[:V][end] > 0
        res_v = sellke_residuals(sol_v; class = :S)
        @test count(!, res_v.censored) == 0   # zero infections; all vaccinations are right-censored!

        # R7-M12 & R7-M13: Age-zero atomic conditioning/logccdf, Dirac(Inf), Gamma(1,2) at 0
        noise_m = SellkeNoise(712, 1)
        @test_throws DomainError sample_conditional_residual(noise_m, Dirac(0.0), 0.0, Sellke.LANE_DWELL, UInt64(1), 0, 1)
        @test sample_conditional_residual(noise_m, Dirac(0.0), 0.0, Sellke.LANE_DWELL, UInt64(1), 0, 1; inclusive = true) == 0.0
        for r in 1:30
            @test sample_conditional_residual(SellkeNoise(712, r), Poisson(1.0), 0.0, Sellke.LANE_DWELL, UInt64(1), 0, 1) >= 1.0
        end
        @test isapprox(Sellke._logccdf_ad(Poisson(1.0), 0.0), logccdf(Poisson(1.0), 0.0); atol = 1e-12)
        @test Sellke._logpdf_ad(Dirac(Inf), 1.0) == -Inf
        @test Sellke._logccdf_ad(Dirac(Inf), 1.0) == 0.0
        @test isapprox(Sellke._logpdf_ad(Gamma(1.0, 2.0), 0.0), -log(2.0); atol = 1e-12)
        @test Sellke._logpdf_ad(Gamma(0.5, 2.0), 0.0) == Inf
        @test Sellke._logpdf_ad(Gamma(2.0, 2.0), 0.0) == -Inf

        # R7-L6 & R7-L7: Validation ordering in loglikelihood_jump_path & unknown param in loglikelihood_sellke_path
        sol_1pt = solve(prob_ad0, SellkeIndividual(); saveat = [0.0])
        @test_throws ArgumentError loglikelihood_jump_path(sol_1pt; net_jump = true)
        @test_throws ArgumentError loglikelihood_sellke_path(sol_ad0, [:bogus_param => 1.0])
    end

    # =========================================================================
    # R7-H4, R7-H5, R7-H15, R7-H16, R7-H17, R7-M3, R7-M14: Converters & Extensions
    # =========================================================================
    @testset "R7-H4/H5/H15/H16/H17/M3/M14: Converters, counters, oderatelaw, re-entrancy" begin
        # R7-H15: Exponential with_sellke override preserved in ODEProblem & DiscreteProblem
        rn_ov = @reaction_network begin
            γ, I --> R
        end
        rn_ov_w = with_sellke(rn_ov; exits = [(:I => :R) => Exponential(5.0)])
        prob_ov = SellkeProblem(rn_ov_w, [:I => 100, :R => 0], (0.0, 1.0), [:γ => 1.0])
        op_ov = ODEProblem(prob_ov)
        du_ov = zeros(2)
        op_ov.f(du_ov, [100.0, 0.0], op_ov.p, 0.0)
        @test isapprox(du_ov[1], -20.0; rtol = 1e-10) # rate 0.2 * 100 = 20, NOT 1.0 * 100 = 100!
        dp_ov = DiscreteProblem(prob_ov; dt = 1.0, hazard_mode = :exp_survival)
        @test dp_ov isa SciMLBase.DiscreteProblem

        # R7-H16: Erlang lowering preserves declared counters on autonomous exits
        rn_cnt_base = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R + C
        end
        rn_cnt = with_sellke(rn_cnt_base; exits = [(:I => :R) => Gamma(2, 1.0)])
        prob_cnt = SellkeProblem(rn_cnt, [:S => 10, :I => 5, :R => 0, :C => 0], (0.0, 5.0),
                                 [:β => 0.0, :γ => 0.5, :N => 15.0]; counter_species = [:C])
        op_cnt = ODEProblem(prob_cnt; expand_erlang = true)
        # Terminal I_2 -> R + C must increment C alongside R!
        low_cnt = Sellke._lower_to_markov_system(prob_cnt; expand_erlang = true, for_fluid = true)
        sp_names_cnt = low_cnt.species_names
        u_test_cnt = zeros(length(op_cnt.u0))
        idx_I2 = findfirst(==(:I_2), sp_names_cnt)
        idx_R  = findfirst(==(:R), sp_names_cnt)
        idx_C  = findfirst(==(:C), sp_names_cnt)
        u_test_cnt[idx_I2] = 10.0
        du_cnt = zeros(length(u_test_cnt))
        op_cnt.f(du_cnt, u_test_cnt, op_cnt.p, 0.0)
        @test isapprox(du_cnt[idx_R], 10.0; rtol = 1e-10)
        @test isapprox(du_cnt[idx_C], 10.0; rtol = 1e-10)

        # R7-H17: Coupled ODEProblem uses deterministic oderatelaw (NOT stochastic falling factorial)
        rn_2a = @reaction_network begin
            k, 2A --> B
        end
        cf_indep = ContinuousFlow([0.0], (dxc, xc, xd, t) -> (dxc[1] = 1.0))
        prob_2a = SellkeProblem(rn_2a, [:A => 1, :B => 0], (0.0, 1.0), [:k => 2.0])
        op_2a = ODEProblem(prob_2a; continuous_flow = cf_indep)
        du_2a = zeros(3)
        op_2a.f(du_2a, [1.0, 0.0, 0.0], nothing, 0.0)
        # Catalyst oderatelaw for `2A --> B` with combinatoric_ratelaws=true: rate = k * A^2 / 2 = 1.0 => dA=-2, dB=+1, dxc=+1
        @test isapprox(du_2a, [-2.0, 1.0, 1.0]; atol = 1e-12)

        # R7-H5: Coupled ODEProblem re-entrant RHS callback does NOT corrupt outer derivative
        rn_re = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        prob_re = SellkeProblem(rn_re, [:S => 1, :I => 1, :R => 0], (0.0, 1.0), [:β => 1.0, :γ => 0.1])
        op_re_ref = Ref{Any}(nothing)
        reentered = Ref(false)
        cf_re = ContinuousFlow(
            [0.0],
            (dxc, xc, xd, t) -> (dxc[1] = 1.0);
            hazard_multiplier = (xc, xd, g, t) -> begin
                if !reentered[] && op_re_ref[] !== nothing
                    reentered[] = true
                    du_inner = zeros(4)
                    op_re_ref[].f(du_inner, [0.5, 1.0, 0.0, 0.0], nothing, t)
                end
                return 1.0
            end
        )
        op_re = ODEProblem(prob_re; continuous_flow = cf_re)
        op_re_ref[] = op_re
        du_outer = zeros(4)
        op_re.f(du_outer, [1.0, 1.0, 0.0, 0.0], nothing, 0.0)
        @test isapprox(du_outer, [-1.0, 0.9, 0.1, 1.0]; atol = 1e-12)

        # R7-M14 & R19-H1: JumpProblem throws DomainError on negative hazard_multiplier (at init & runtime)
        cf_bad = ContinuousFlow([1.0], (dxc, xc, xd, t) -> (dxc[1] = 0.0);
                                hazard_multiplier = (xc, xd, g, t) -> -1.0)
        @test_throws DomainError JumpProblem(prob_re, SortingDirect(); continuous_flow = cf_bad)
        cf_bad_later = ContinuousFlow([1.0], (dxc, xc, xd, t) -> (dxc[1] = 0.0);
                                      hazard_multiplier = (xc, xd, g, t) -> t > 0.0 ? -1.0 : 1.0)
        jprob_bad = JumpProblem(prob_re, SortingDirect(); continuous_flow = cf_bad_later)
        vrj = jprob_bad.variable_jumps[1]
        @test_throws DomainError vrj.rate([1.0, 1.0, 0.0, 1.0], nothing, 1.0)

        # R7-H4: approximate = :erlang rejects :general_rtc consuming expanded compartment
        rn_mb = @sellke_network begin
            @parameters k
            @species I(t) R(t)
            k, 2I --> R
            (~ Weibull(2.0, 3.0)), I --> R
        end
        prob_mb = SellkeProblem(rn_mb, [:I => 4, :R => 0], (0.0, 5.0), [:k => 0.1])
        @test_throws ArgumentError ODEProblem(prob_mb; approximate = :erlang)
        @test ODEProblem(prob_mb; approximate = :markov_surrogate) isa SciMLBase.ODEProblem

        # R7-M3: DiscreteProblem(hazard_mode = :probability) rejects non-exponential lowering
        rn_ne = @sellke_network begin
            @parameters β N
            @species S(t) I(t) R(t)
            β / N, S + I --> 2I
            (~ Gamma(2, 1.0)), I --> R
        end
        prob_ne = SellkeProblem(rn_ne, [:S => 10, :I => 2, :R => 0], (0.0, 5.0), [:β => 0.3, :N => 12.0])
        @test_throws ArgumentError DiscreteProblem(prob_ne; dt = 1.0, hazard_mode = :probability, expand_erlang = true)
        @test DiscreteProblem(prob_ne; dt = 1.0, hazard_mode = :exp_survival, expand_erlang = true) isa SciMLBase.DiscreteProblem
    end

    # =========================================================================
    # R7-H18, R7-H19, R7-M4, R7-M10, R7-M11, R7-L1, R7-L4, R7-L9, R7-P1, R7-P2
    # =========================================================================
    @testset "R7-H18/H19/M4/M10/M11/L1/L4/L9/P1/P2: Surrogates, final_size, RB posterior, carry" begin
        # R7-H18: Scale-aware adaptive quadrature & exact discrete atom summation in surrogate_rates_competing
        sr_big = surrogate_rates_competing([Dirac(1e6), Exponential(1.0)])
        @test isapprox(sr_big.mean_min, 1.0; rtol = 1e-6)
        @test isapprox(sr_big.rates[2], 1.0; rtol = 1e-6)
        @test sr_big.probs[1] < 1e-12

        sr_geom = surrogate_rates_competing([Geometric(0.5), Geometric(0.5)])
        @test isapprox(sr_geom.mean_min, 1.0 / 3.0; rtol = 1e-10)
        @test isapprox(sr_geom.probs[1], 2.0 / 3.0; rtol = 1e-10)
        @test isapprox(sr_geom.probs[2], 1.0 / 3.0; rtol = 1e-10)

        sr_sharp = surrogate_rates_competing([Gamma(1000.0, 0.01), Exponential(10.0)])
        @test isapprox(sum(sr_sharp.probs), 1.0; atol = 1e-12)
        @test isapprox(sr_sharp.mean_min, 10.0 * (1.0 - exp(-1.0)); rtol = 1e-2)

        # R7-H19, R7-L4, R7-P1: Multitype beta_interval with immune Dirac(0) susceptibility returns hi == Inf
        rn_imm = @sellke_network begin
            @parameters β γ N
            @species S1(t) S2(t) [susceptibility = Dirac(0.0)] I(t) R(t)
            β / N, S1 + I --> 2I
            β / N, S2 + I --> 2I
            γ,     I --> R
        end
        iv_imm = beta_interval(rn_imm, [:S1 => 1, :S2 => 1, :I => 1, :R => 0],
                               [:β => 1.0, :γ => 1.0, :N => 3.0], 1, SellkeNoise(713, 1))
        @test iv_imm.nonempty
        @test isinf(iv_imm.hi)
        # Finite upper bound larger than max_beta expands instead of clamping to max_beta!
        rn_2c = @reaction_network begin
            β / N, S1 + I --> 2I
            β / N, S2 + I --> 2I
            γ,     I --> R
        end
        iv_small_cap = beta_interval(rn_2c, [:S1 => 2, :S2 => 2, :I => 1, :R => 0],
                                     [:β => 1.0, :γ => 1.0, :N => 5.0], 1, SellkeNoise(714, 1);
                                     max_beta = 0.01)
        iv_big_cap = beta_interval(rn_2c, [:S1 => 2, :S2 => 2, :I => 1, :R => 0],
                                   [:β => 1.0, :γ => 1.0, :N => 5.0], 1, SellkeNoise(714, 1);
                                   max_beta = 1e6)
        @test isapprox(iv_small_cap.lo, iv_big_cap.lo; rtol = 1e-10)
        @test isapprox(iv_small_cap.hi, iv_big_cap.hi; rtol = 1e-10)

        # R7-L1: beta_interval respects @parameters bounds (0, 1)
        rn_bnd = @sellke_network begin
            @parameters β [bounds = (0.0, 1.0)] γ N
            @species S(t) I(t) R(t)
            β / N, S + I --> 2I
            γ,     I --> R
        end
        iv_bnd = beta_interval(rn_bnd, [:S => 10, :I => 1, :R => 0],
                               [:β => 0.4, :γ => 0.2, :N => 11.0], 3, SellkeNoise(715, 1))
        @test iv_bnd.nonempty && iv_bnd.lo < iv_bnd.hi
        mid_b = 0.5 * (iv_bnd.lo + iv_bnd.hi)
        if mid_b <= 1.0
            fs_b = final_size(SellkeProblem(rn_bnd, [:S => 10, :I => 1, :R => 0], (0.0, Inf),
                                            [:β => mid_b, :γ => 0.2, :N => 11.0]; noise = SellkeNoise(715, 1)))
            @test fs_b.total_infected == 3
        end

        # R7-M4 & R7-P2: Threaded rao_blackwell_posterior matches serial bit-for-bit
        rb_ser = rao_blackwell_posterior(rn_2c, [:S1 => 5, :S2 => 5, :I => 1, :R => 0],
                                         [:β => 1.0, :γ => 0.5, :N => 11.0], 3,
                                         Uniform(0.0, 5.0), 40; seed = 716, threads = false)
        rb_thr = rao_blackwell_posterior(rn_2c, [:S1 => 5, :S2 => 5, :I => 1, :R => 0],
                                         [:β => 1.0, :γ => 0.5, :N => 11.0], 3,
                                         Uniform(0.0, 5.0), 40; seed = 716, threads = true)
        @test rb_ser.weights == rb_thr.weights
        @test rb_ser.evidence_mean == rb_thr.evidence_mean

        # R7-M10: Discrete-prior upper-tail Rao-Blackwell weight does not underflow
        w_tail, s_tail = Sellke._prior_interval_mass_and_sample(Poisson(1.0), 20.0, Inf, 0.5)
        @test isapprox(w_tail, ccdf(Poisson(1.0), 19); rtol = 1e-10)
        @test isfinite(s_tail) && s_tail >= 20.0

        # R7-M11 & R7-L9: Log-space discrete carry at extreme age & DomainError validation
        τ_p = carry_conditional_residual(Poisson(1.0), Exponential(10.0), 180.0, 181.0; u_carry = 0.5)
        @test τ_p > 185.0 && isfinite(τ_p)
        @test_throws DomainError carry_conditional_residual(Exponential(1.0), Exponential(2.0), 5.0, 3.0)
        @test_throws DomainError carry_conditional_residual(Exponential(1.0), Exponential(2.0), 5.0, NaN)
        @test_throws DomainError carry_conditional_residual(Exponential(1.0), Exponential(2.0), NaN, 5.0)
    end

    # =========================================================================
    # R7-H20, R7-M1, R7-M5, R7-M7, R7-M8, R7-P3, R7-P4: Hybrid & Discrete details
    # =========================================================================
    @testset "R7-H20/M1/M5/M7/M8/P3/P4: Thinning saveat invariance, CHV/Thinning Λ, fired_eid, MultiLayer heap" begin
        # R7-H20: ThinningInversion seeded trajectory invariant to output-only saveat!
        rn_th = @sellke_network begin
            @parameters β γ
            @species S(t) I(t) R(t)
            @flow w(t) = 1.0 => 0.0
            β, S + I --> 2I
            γ, I --> R
        end
        prob_th = SellkeProblem(rn_th, [:S => 1, :I => 1, :R => 0], (0.0, 10.0),
                                [:β => 1.0, :γ => 0.0]; seed = 2)
        alg_th = SellkeHybrid(ThinningInversion((xc, u, t0, t1) -> 2.0; window = 10.0))
        sol_th_raw = solve(prob_th, alg_th; save_events = true)
        sol_th_sv  = solve(prob_th, alg_th; saveat = 0.1, save_events = true)
        @test sol_th_raw.events.times == sol_th_sv.events.times

        # R7-M8: Diagnostic final_pressure populated for CHVInversion, ThinningInversion, and Discrete p=1
        @test sol_th_raw.final_pressure[:S] > 0.0
        sol_chv_p = solve(prob_th, SellkeHybrid(CHVInversion()); save_events = true)
        @test sol_chv_p.final_pressure[:S] > 0.0

        rn_p1 = @reaction_network begin
            p_inf, S + I --> 2I
            p_rec, I --> R
        end
        sol_dp1 = solve(SellkeProblem(rn_p1, [:S => 5, :I => 1, :R => 0], (0.0, 2.0),
                                      [:p_inf => 1.0, :p_rec => 1.0]),
                        SellkeDiscrete(dt = 1.0, hazard_mode = :probability))
        @test isinf(sol_dp1.final_pressure[:S])

        # R7-M7: EventLedger.entity_ids non-zero for :driven and autonomous-destination :entry in SellkeHybrid
        rn_ent = @reaction_network begin
            β, S + I --> 2I
            μ, 0 --> I
            γ, I --> R
        end
        sol_ent = solve(SellkeProblem(rn_ent, [:S => 10, :I => 0, :R => 0], (0.0, 5.0),
                                      [:β => 0.5, :μ => 1.5, :γ => 0.2]; seed = 717),
                        SellkeHybrid(); save_events = true)
        @test !isempty(sol_ent.events.entity_ids)
        @test all(>(UInt64(0)), sol_ent.events.entity_ids)

        # R7-P3: MultiLayer global-exposure O(log N) heap in SellkeDiscrete (with SIRS re-entry & p=1 global)
        rn_sirs = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
            ω, R --> S
        end
        ml_g = MultiLayer(80, [(groups = [collect((4k-3):(4k)) for k in 1:20], β = 0.3, freq_dep = true)];
                          β_global = 0.4)
        prob_mlg = SellkeProblem(rn_sirs, [:S => 75, :I => 5, :R => 0], (0.0, 20.0),
                                 [:β => 1.0, :γ => 0.2, :ω => 0.1]; seed = 718)
        sol_mlg = solve(prob_mlg, SellkeDiscrete(dt = 0.5, contact = ml_g))
        @test sol_mlg.retcode == SciMLBase.ReturnCode.Success
        @test all(sum(u) == 80 for u in sol_mlg.u)
        @test sol_mlg[:S][end] < 75

        # R7-P4: QuadratureInversion concrete non-allocating integrand gives exact seasonal trajectory
        rn_seas = @reaction_network begin
            β * (1.0 + 0.5 * sin(t)) / N, S + I --> 2I
            γ, I --> R
        end
        prob_seas = SellkeProblem(rn_seas, [:S => 30, :I => 3, :R => 0], (0.0, 10.0),
                                  [:β => 0.4, :γ => 0.2, :N => 33.0]; seed = 719)
        sol_cal = solve(prob_seas, SellkeHybrid(CalendarTimeInversion()); save_events = true)
        sol_q   = solve(prob_seas, SellkeHybrid(QuadratureInversion()); save_events = true)
        @test sol_q[:S][end] == sol_cal[:S][end]
        @test isapprox(sol_q.events.times, sol_cal.events.times; atol = 1e-5)
    end

    # =========================================================================
    # R7-M15, R7-M16, R7-M17, R7-L2, R7-L3: Observations, Experimental, SpatialKernel
    # =========================================================================
    @testset "R7-M15/M16/M17/L2/L3: PrevalenceSurvey, lowrank 0*Inf, adaptive DSA, SpatialKernel" begin
        # R7-M15: PrevalenceSurvey rejects impossible prevalence > 1 even when y == n
        @test observation_loglikelihood(PrevalenceSurvey(10), [1.2], [10]) == -Inf
        @test observation_loglikelihood(PrevalenceSurvey(10), [-0.1], [0]) == -Inf
        @test observation_loglikelihood(PrevalenceSurvey(10), [NaN], [0]) == -Inf

        # R7-M16: Experimental.lowrank_final_size handles 0 * Inf cleanly
        lr = Sellke.Experimental.LowRankMixing(ones(2, 2), [1.0 0.0; 1.0 0.0])
        res_lr = Sellke.Experimental.lowrank_final_size(lr, [1], Dirac(Inf); noise = SellkeNoise(720, 1))
        @test res_lr.final_size == 1

        # R7-M17 & R7-L2: Adaptive DSA stays physical on stiff parameters & guards step underflow
        dsa_stiff = Sellke.Experimental.dsa_survival_curve(Sellke.Experimental.DSASpec(10_000.0, 1.0, 1.0),
                                                           [0.0, 0.001])
        @test 0.0 <= dsa_stiff.S[2] <= 1.0
        @test isfinite(dsa_stiff.I[2]) && dsa_stiff.I[2] >= 0.0
        @test_throws ArgumentError Sellke.Experimental.dsa_survival_curve(
            Sellke.Experimental.DSASpec(1.0, 1.0, 0.1), [0.0, 1e16]; dt_max = 1e-3)

        # R7-L3: SpatialKernel with extreme coordinates falls back gracefully without Int64 overflow
        coords_ext = fill(1e16, 2, 70)
        for i in 1:70
            coords_ext[1, i] = 1e16 + 0.01 * i
        end
        sk_ext = SpatialKernel(coords_ext, d -> exp(-d); cutoff = 1.0)
        @test sk_ext.network.N == 70
    end

end
