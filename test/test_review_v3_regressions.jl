using Test
using Sellke
using Catalyst
using Distributions
using SpecialFunctions
using Random
using SciMLBase

# Minimal ForwardDiff.Dual-shaped number (`.value`, `.partials`) for zero-dep AD tests
struct _V3Dual <: Real
    value::Float64
    partials::Tuple{Float64}
end
_V3Dual(x::Real) = _V3Dual(Float64(x), (0.0,))
_V3Dual(x::_V3Dual) = x
Base.promote_rule(::Type{_V3Dual}, ::Type{T}) where {T <: Real} = _V3Dual
Base.float(x::_V3Dual) = x
Base.zero(::Type{_V3Dual}) = _V3Dual(0.0, (0.0,))
Base.one(::Type{_V3Dual}) = _V3Dual(1.0, (0.0,))
Base.isfinite(x::_V3Dual) = isfinite(x.value) && isfinite(x.partials[1])
Base.isless(a::_V3Dual, b::_V3Dual) = isless(a.value, b.value)
Base.:<(a::_V3Dual, b::_V3Dual) = a.value < b.value
Base.:<=(a::_V3Dual, b::_V3Dual) = a.value <= b.value
Base.:(==)(a::_V3Dual, b::_V3Dual) = a.value == b.value
Base.abs(x::_V3Dual) = x.value >= 0.0 ? x : _V3Dual(-x.value, (-x.partials[1],))
Base.:-(x::_V3Dual) = _V3Dual(-x.value, (-x.partials[1],))
Base.:+(a::_V3Dual, b::_V3Dual) = _V3Dual(a.value + b.value, (a.partials[1] + b.partials[1],))
Base.:-(a::_V3Dual, b::_V3Dual) = _V3Dual(a.value - b.value, (a.partials[1] - b.partials[1],))
Base.:*(a::_V3Dual, b::_V3Dual) = _V3Dual(a.value * b.value, (a.value * b.partials[1] + a.partials[1] * b.value,))
Base.:/(a::_V3Dual, b::_V3Dual) = _V3Dual(a.value / b.value, ((a.partials[1] * b.value - a.value * b.partials[1]) / (b.value * b.value),))
Base.inv(x::_V3Dual) = _V3Dual(inv(x.value), (-x.partials[1] / (x.value * x.value),))
Base.log(x::_V3Dual) = _V3Dual(log(x.value), (x.partials[1] / x.value,))
Base.log1p(x::_V3Dual) = _V3Dual(log1p(x.value), (x.partials[1] / (1.0 + x.value),))
Base.exp(x::_V3Dual) = (e = exp(x.value); _V3Dual(e, (e * x.partials[1],)))
Base.sqrt(x::_V3Dual) = (s = sqrt(x.value); _V3Dual(s, (x.partials[1] / (2.0 * s),)))
SpecialFunctions.loggamma(x::_V3Dual) = _V3Dual(SpecialFunctions.loggamma(x.value), (SpecialFunctions.digamma(x.value) * x.partials[1],))
SpecialFunctions.erfc(x::_V3Dual) = _V3Dual(SpecialFunctions.erfc(x.value), (-2.0 / sqrt(π) * exp(-x.value * x.value) * x.partials[1],))
_v3_deriv(f, x::Float64) = f(_V3Dual(x, (1.0,))).partials[1]

@testset "Code Review v3 Regressions" begin

    @testset "CRIT-1: @infectivity kernels disqualified from Level-1 & incompatible solvers" begin
        rn_infk = @sellke_network begin
            @parameters β γ N
            @species S(t) I(t) R(t)
            @infectivity I(τ) = 2.0 * exp(-0.5 * τ)
            β / N, S + I --> 2I
            γ, I --> R
        end
        u0 = [:S => 40, :I => 2, :R => 0]
        p = [:β => 1.2, :γ => 0.5, :N => 42.0]
        rep = classify(rn_infk, p)
        @test rep.level === :trajectory
        prob = SellkeProblem(rn_infk, u0, (0.0, 20.0), p)
        @test_throws ArgumentError final_size(prob)
        @test_throws ArgumentError solve(prob, SellkeIndividual())
        @test_throws ArgumentError solve(prob, SellkeOrderStat())
        @test_throws ArgumentError solve(prob, SellkeRTC())
        sol_auto = solve(prob; seed = 7)
        @test sol_auto.alg isa SellkeHybrid
        @test sol_auto.retcode == SciMLBase.ReturnCode.Success
        @test all(>=(0), sol_auto[:S]) && all(>=(0), sol_auto[:I]) && all(>=(0), sol_auto[:R])
    end

    @testset "CRIT-2 & HIGH-3: on->off->on interventions never duplicate exits or leak zombies" begin
        rn = @sellke_network begin
            @parameters β γ N
            @species S(t) I(t) [infectivity = Gamma(2.0, 0.5)] R(t)
            β / N, S + I --> 2I
            γ, I --> R
        end
        u0 = [:S => 0, :I => 1, :R => 0]
        p = [:β => 0.0, :γ => 1.0, :N => 1.0]
        for carry in (false, true)
            ivs = [
                ScheduledIntervention(0.05, [:γ => 0.0]; carry_autonomous = carry),
                ScheduledIntervention(0.10, [:γ => 1.0]; carry_autonomous = carry),
            ]
            prob = SellkeProblem(rn, u0, (0.0, 50.0), p; interventions = ivs)
            for alg in (SellkeHybrid(CalendarTimeInversion()), SellkeDiscrete(dt = 0.02))
                sol = solve(prob, alg; seed = 42)
                @test sol.retcode == SciMLBase.ReturnCode.Success
                @test all(st -> all(>=(0), st) && sum(st) == 1, sol.u)
                @test sol[:I][end] == 0
                @test sol[:R][end] == 1
            end
        end

        # Start absorbing (γ = 0.0) with @infectivity kernel, activate at t = 1.0 -> founder exits cleanly
        rn_k = @sellke_network begin
            @parameters β γ N
            @species S(t) I(t) R(t)
            @infectivity I(τ) = 1.0 + 0.5 * exp(-τ)
            β / N, S + I --> 2I
            γ, I --> R
        end
        ivs_act = [ScheduledIntervention(1.0, [:γ => 2.0]; carry_autonomous = true)]
        prob_k = SellkeProblem(rn_k, [:S => 10, :I => 1, :R => 0], (0.0, 40.0),
                               [:β => 0.0, :γ => 0.0, :N => 11.0]; interventions = ivs_act)
        for alg in (SellkeHybrid(CalendarTimeInversion()), SellkeDiscrete(dt = 0.1))
            sol = solve(prob_k, alg; seed = 11)
            @test all(st -> all(>=(0), st) && sum(st) == 11, sol.u)
            @test sol[:I][end] == 0
            @test sol[:R][end] == 1
        end
    end

    @testset "CRIT-3 & CRIT-4: ~ Dist(t) carry and newly-enabled competing exit carry" begin
        # CRIT-3: enabling-time-dependent ~ Dist(t) with carry_autonomous = true
        rn_td = @sellke_network begin
            @parameters β N
            @species S(t) I(t) R(t)
            β / N, S + I --> 2I
            (~ Gamma(2.0, 1.0 + 0.1 * t)), I --> R
        end
        ivs_td = [ScheduledIntervention(0.5, [:β => 0.5]; carry_autonomous = true)]
        prob_td = SellkeProblem(rn_td, [:S => 20, :I => 3, :R => 0], (0.0, 15.0),
                                [:β => 1.5, :N => 23.0]; interventions = ivs_td)
        for alg in (SellkeHybrid(CalendarTimeInversion()), SellkeDiscrete(dt = 0.1))
            sol = solve(prob_td, alg; seed = 13)
            @test sol.retcode == SciMLBase.ReturnCode.Success
            @test all(st -> all(>=(0), st) && sum(st) == 23, sol.u)
        end

        # CRIT-4: brand-new competing exit turned on mid-run with carry_autonomous = true
        rn_comp = @sellke_network begin
            @parameters μ
            @species I(t) R(t) D(t)
            (~ Gamma(2.0, 3.0)), I --> R
            μ, I --> D
        end
        ivs_comp = [ScheduledIntervention(0.5, [:μ => 1.0]; carry_autonomous = true)]
        prob_comp = SellkeProblem(rn_comp, [:I => 30, :R => 0, :D => 0], (0.0, 20.0),
                                  [:μ => 0.0]; interventions = ivs_comp)
        for alg in (SellkeHybrid(CalendarTimeInversion()), SellkeDiscrete(dt = 0.1))
            sol = solve(prob_comp, alg; seed = 19)
            @test sol.retcode == SciMLBase.ReturnCode.Success
            @test all(st -> all(>=(0), st) && sum(st) == 30, sol.u)
            @test sol[:D][end] > 0
            @test sol[:I][end] == 0
        end
    end

    @testset "CRIT-5: keep_params retains zero-rate driven reactions for 0 -> positive interventions" begin
        rn2 = @sellke_network begin
            @parameters β1 β2 γ N
            @species S1(t) S2(t) I(t) R(t)
            β1 / N, S1 + I --> 2I
            β2 / N, S2 + I --> 2I
            γ, I --> R
        end
        u0 = [:S1 => 50, :S2 => 50, :I => 10, :R => 0]
        p = [:β1 => 1.0, :β2 => 0.0, :γ => 0.15, :N => 110.0]
        ivs = [ScheduledIntervention(0.5, [:β2 => 2.5])]
        prob = SellkeProblem(rn2, u0, (0.0, 25.0), p; interventions = ivs)
        @test prob.report.level === :trajectory
        for alg in (SellkeHybrid(CalendarTimeInversion()), SellkeDiscrete(dt = 0.1))
            sol = solve(prob, alg; seed = 23)
            @test sol.retcode == SciMLBase.ReturnCode.Success
            @test sol[:S2][end] < 50
            @test all(st -> all(>=(0), st) && sum(st) == 110, sol.u)
        end
    end

    @testset "HIGH-1 & HIGH-2: @branch disable, :composite carry, no-op :markov, Reed-Frost carry" begin
        # Disabled @branch exit redraws surviving branch
        rn_br = @sellke_network begin
            @parameters w1 w2
            @species I(t) R1(t) R2(t)
            @branch I begin
                w1, ~ Gamma(2.0, 2.0), I --> R1
                w2, ~ Gamma(2.0, 2.0), I --> R2
            end
        end
        ivs_br = [ScheduledIntervention(0.5, [:w1 => 0.0]; carry_autonomous = true)]
        prob_br = SellkeProblem(rn_br, [:I => 40, :R1 => 0, :R2 => 0], (0.0, 50.0),
                                [:w1 => 1.0, :w2 => 1.0]; interventions = ivs_br)
        sol_br = solve(prob_br, SellkeHybrid(CalendarTimeInversion()); seed = 31)
        @test sol_br[:I][end] == 0
        @test sol_br[:R1][end] + sol_br[:R2][end] == 40
        @test sol_br[:R2][end] > 0

        # :composite external winner slowed down allows surviving internal @branch to win
        rn_cmp = @sellke_network begin
            @parameters μ
            @species I(t) R1(t) D(t)
            @branch I begin
                1.0, ~ Dirac(2.0), I --> R1
            end
            μ, I --> D
        end
        ivs_cmp = [ScheduledIntervention(0.01, [:μ => 0.0]; carry_autonomous = true)]
        prob_cmp = SellkeProblem(rn_cmp, [:I => 30, :R1 => 0, :D => 0], (0.0, 10.0),
                                 [:μ => 5.0]; interventions = ivs_cmp)
        sol_cmp = solve(prob_cmp, SellkeHybrid(CalendarTimeInversion()); seed = 37)
        @test sol_cmp[:I][end] == 0
        @test sol_cmp[:R1][end] > 0
        @test sol_cmp[:R1][end] + sol_cmp[:D][end] == 30

        # No-op :markov carry preserves exact destinations when unrelated parameter changes
        rn_mk = @sellke_network begin
            @parameters β γ1 γ2
            @species S(t) I(t) R1(t) R2(t)
            β, S + I --> 2I
            γ1, I --> R1
            γ2, I --> R2
        end
        p_mk = [:β => 0.0, :γ1 => 0.5, :γ2 => 0.5]
        u0_mk = [:S => 0, :I => 20, :R1 => 0, :R2 => 0]
        sol_base = solve(SellkeProblem(rn_mk, u0_mk, (0.0, 20.0), p_mk),
                         SellkeHybrid(CalendarTimeInversion()); seed = 41)
        sol_noop = solve(SellkeProblem(rn_mk, u0_mk, (0.0, 20.0), p_mk;
                                       interventions = [ScheduledIntervention(0.2, [:β => 0.1]; carry_autonomous = true)]),
                         SellkeHybrid(CalendarTimeInversion()); seed = 41)
        @test sol_noop[:R1][end] == sol_base[:R1][end]
        @test sol_noop[:R2][end] == sol_base[:R2][end]

        # HIGH-2: Reed-Frost hazard_mode = :probability carry to p = 1.0 fires on exact next step
        rn_rf = @sellke_network begin
            @parameters γ
            @species I(t) R(t)
            γ, I --> R
        end
        ivs_rf = [ScheduledIntervention(1.0, [:γ => 1.0]; carry_autonomous = true)]
        prob_rf = SellkeProblem(rn_rf, [:I => 25, :R => 0], (0.0, 5.0), [:γ => 0.1]; interventions = ivs_rf)
        sol_rf = solve(prob_rf, SellkeDiscrete(dt = 1.0, hazard_mode = :probability); seed = 43)
        @test sol_rf(2.0)[1] == 0
        @test sol_rf(2.0)[2] == 25
    end

    @testset "HIGH-4 & HIGH-11: loglikelihood_sellke_path zero-rate re-scoring & Gamma/Erlang/LogNormal AD" begin
        # Zero-rate competing death re-scored at μ' > 0 shifts log-likelihood by exact -μ' * τ
        rn_ll = @sellke_network begin
            @parameters β γ μ
            @species S(t) I(t) R(t) D(t)
            β, S + I --> 2I
            γ, I --> R
            μ, I --> D
        end
        prob_ll = SellkeProblem(rn_ll, [:S => 0, :I => 1, :R => 0, :D => 0], (0.0, 30.0),
                                [:β => 0.0, :γ => 1.0, :μ => 0.0])
        sol_ll = solve(prob_ll, SellkeIndividual(); seed = 51, save_events = true)
        @test length(sol_ll.events.times) == 1
        τ_exit = sol_ll.events.times[1]
        ll0 = loglikelihood_sellke_path(sol_ll, [:β => 0.0, :γ => 1.0, :μ => 0.0])
        ll1 = loglikelihood_sellke_path(sol_ll, [:β => 0.0, :γ => 1.0, :μ => 0.35])
        @test isapprox(ll1 - ll0, -0.35 * τ_exit; atol = 1e-11)

        # Negative parameter returns -Inf cleanly
        @test loglikelihood_sellke_path(sol_ll, [:β => 0.0, :γ => 1.0, :μ => -0.1]) == -Inf

        # HIGH-11: _gamma_logq_ad derivative at integer shapes k = 2, 3 matches central FD
        for k_int in (2.0, 3.0)
            z_val = 6.0
            ad_dk = _v3_deriv(k -> Sellke._gamma_logq_ad(k, z_val), k_int)
            h = 1e-6
            fd_dk = (Sellke._gamma_logq_ad(k_int + h, z_val) - Sellke._gamma_logq_ad(k_int - h, z_val)) / (2 * h)
            @test isapprox(ad_dk, fd_dk; rtol = 1e-6, atol = 1e-7)
        end

        # Erlang AD derivative
        ad_er = _v3_deriv(θ -> Sellke._logccdf_ad(Erlang(3, θ), 4.0), 1.5)
        h = 1e-6
        fd_er = (logccdf(Erlang(3, 1.5 + h), 4.0) - logccdf(Erlang(3, 1.5 - h), 4.0)) / (2 * h)
        @test isapprox(ad_er, fd_er; rtol = 1e-6, atol = 1e-7)

        # LogNormal extreme right tail (z > 25) AD derivative without underflow
        x_tail = exp(30.0)
        ad_ln = _v3_deriv(σ -> Sellke._logccdf_ad(LogNormal(0.0, σ), x_tail), 0.8)
        fd_ln = (logccdf(LogNormal(0.0, 0.8 + h), x_tail) - logccdf(LogNormal(0.0, 0.8 - h), x_tail)) / (2 * h)
        @test isfinite(ad_ln)
        @test isapprox(ad_ln, fd_ln; rtol = 1e-6, atol = 1e-6)
    end

    @testset "HIGH-5: @branch SEIR TransmissionTree records secondary infections" begin
        rn_seir_br = @sellke_network begin
            @parameters β γ N
            @species S(t) E(t) I1(t) I2(t) R(t)
            β / N, S + I1 --> E + I1
            β / N, S + I2 --> E + I2
            @branch E begin
                0.5, ~ Gamma(2.0, 0.5), E --> I1
                0.5, ~ Gamma(2.0, 0.5), E --> I2
            end
            γ, I1 --> R
            γ, I2 --> R
        end
        u0 = [:S => 40, :E => 5, :I1 => 0, :I2 => 0, :R => 0]
        p = [:β => 2.5, :γ => 0.4, :N => 45.0]
        prob = SellkeProblem(rn_seir_br, u0, (0.0, 30.0), p)
        sol_ind = solve(prob, SellkeIndividual(); seed = 61, save_transmission_tree = true)
        @test sol_ind.transmission_tree !== nothing
        @test any(>(0), sol_ind.transmission_tree.infector)

        sol_disc = solve(prob, SellkeDiscrete(dt = 0.1); seed = 61, save_transmission_tree = true)
        @test sol_disc.transmission_tree !== nothing
        @test any(>(0), sol_disc.transmission_tree.infector)

        # Complete network on N = 45
        adj = [[(j, 1.0) for j in 1:45 if j != i] for i in 1:45]
        net = NetworkContact(45, adj)
        sol_net = solve(prob, SellkeNetwork(net); seed = 61, save_transmission_tree = true)
        @test sol_net.transmission_tree !== nothing
        @test any(>(0), sol_net.transmission_tree.infector)
    end

    @testset "HIGH-6: @infectivity preserves raw head-count denominators" begin
        rn_k = @sellke_network begin
            @parameters β γ
            @species S(t) I(t) R(t)
            @infectivity I(τ) = 5.0
            β * I / (S + I + R), S --> I
            γ, I --> R
        end
        rn_ref = @sellke_network begin
            @parameters β γ
            @species S(t) I(t) R(t)
            5.0 * β * I / (S + I + R), S --> I
            γ, I --> R
        end
        u0 = [:S => 80, :I => 5, :R => 0]
        p = [:β => 0.3, :γ => 0.5]
        for alg in (SellkeHybrid(CalendarTimeInversion()), SellkeDiscrete(dt = 0.1))
            s1 = solve(SellkeProblem(rn_k, u0, (0.0, 15.0), p), alg; seed = 71)
            s2 = solve(SellkeProblem(rn_ref, u0, (0.0, 15.0), p), alg; seed = 71)
            @test s1.u == s2.u
            @test isapprox(s1.t, s2.t; atol = 1e-10)
        end
    end

    @testset "HIGH-7, HIGH-9, HIGH-10, HIGH-14: :composite μ=0, MultiLayer β scaling & O(N) discrete, SpatialKernel 0xN" begin
        # HIGH-7: :composite with zero external rate degrades cleanly to :branching
        rn_c0 = @sellke_network begin
            @parameters μ
            @species I(t) R1(t) R2(t) D(t)
            @branch I begin
                0.4, ~ Gamma(2.0, 1.0), I --> R1
                0.6, ~ Gamma(2.0, 1.0), I --> R2
            end
            μ, I --> D
        end
        prob_c0 = SellkeProblem(rn_c0, [:I => 10, :R1 => 0, :R2 => 0, :D => 0], (0.0, 20.0), [:μ => 0.0])
        sol_c0 = solve(prob_c0, SellkeIndividual(); seed = 73)
        @test sol_c0[:D][end] == 0
        @test sol_c0[:R1][end] + sol_c0[:R2][end] == 10

        # HIGH-9: MultiLayer normalizes κ like Households at β != 1.0
        rn_sir = @sellke_network begin
            @parameters β γ
            @species S(t) I(t) R(t)
            β, S + I --> 2I
            γ, I --> R
        end
        N_ml = 60
        groups = [collect((4 * (h - 1) + 1):(4 * h)) for h in 1:15]
        hh = Households(fill(4, 15); β_local = 0.8, β_global = 0.3, freq_dep_local = false)
        ml = MultiLayer(N_ml, [(name = :hh, groups = groups, β = 0.8, freq_dep = false)]; β_global = 0.3)
        u0_ml = [:S => 56, :I => 4, :R => 0]
        # Same MultiLayer at β = 1.0 vs β = 2.5 MUST have identical transmission hazard (normalized κ)!
        sol_ml_1 = solve(SellkeProblem(rn_sir, u0_ml, (0.0, 20.0), [:β => 1.0, :γ => 0.5]),
                         SellkeNetwork(ml); seed = 79)
        sol_ml_2 = solve(SellkeProblem(rn_sir, u0_ml, (0.0, 20.0), [:β => 2.5, :γ => 0.5]),
                         SellkeNetwork(ml); seed = 79)
        @test sol_ml_1.u == sol_ml_2.u
        sol_dml_1 = solve(SellkeProblem(rn_sir, u0_ml, (0.0, 20.0), [:β => 1.0, :γ => 0.5]),
                          SellkeDiscrete(dt = 0.2, contact = ml); seed = 79)
        sol_dml_2 = solve(SellkeProblem(rn_sir, u0_ml, (0.0, 20.0), [:β => 2.5, :γ => 0.5]),
                          SellkeDiscrete(dt = 0.2, contact = ml); seed = 79)
        @test sol_dml_1.u == sol_dml_2.u

        # HIGH-10: SellkeDiscrete + MultiLayer(N=500, β_global=0.2) runs O(N) cleanly
        N_big = 500
        g_big = [collect((5 * (h - 1) + 1):(5 * h)) for h in 1:100]
        ml_big = MultiLayer(N_big, [(name = :hh, groups = g_big, β = 0.4, freq_dep = false)]; β_global = 0.2)
        prob_big = SellkeProblem(rn_sir, [:S => 490, :I => 10, :R => 0], (0.0, 10.0), [:β => 1.0, :γ => 0.5])
        sol_big = solve(prob_big, SellkeDiscrete(dt = 0.5, contact = ml_big); seed = 83)
        @test sol_big.retcode == SciMLBase.ReturnCode.Success
        @test ml_big._cached_net[] !== nothing

        # HIGH-14: SpatialKernel rejects 0 × N coordinate matrix
        @test_throws ArgumentError SpatialKernel(zeros(0, 10), (d -> exp(-d)))
    end

    @testset "HIGH-12: @flow + expand_erlang rx_gid mapping & allow_heterogeneity mean scaling" begin
        # allow_heterogeneity = true scales ODE rate by mean(sus) * mean(inf)
        rn_het = @sellke_network begin
            @parameters β γ N
            @species S(t) [susceptibility = Gamma(2.0, 1.5)] I(t) [infectivity = Gamma(2.0, 1.0)] R(t)
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_het = SellkeProblem(rn_het, [:S => 90, :I => 10, :R => 0], (0.0, 5.0),
                                 [:β => 0.2, :γ => 0.5, :N => 100.0])
        oprob_het = ODEProblem(prob_het; allow_heterogeneity = true)
        du_het = zeros(3)
        oprob_het.f(du_het, oprob_het.u0, oprob_het.p, 0.0)
        # mean(Gamma(2, 1.5)) = 3.0, mean(Gamma(2, 1.0)) = 2.0 => effective rate = 6 * 0.2 / 100 * 90 * 10 = 10.8
        @test isapprox(du_het[1], -10.8; rtol = 1e-10)

        # @flow + expand_erlang = true preserves exact rx_gid mapping for hazard_multiplier
        rn_fl_er = @sellke_network begin
            @parameters β N κ
            @species S(t) I(t) R(t)
            @flow V(t) = 2.0 => I - κ * V
            β * (1.0 + 0.5 * V) / N, S + I --> 2I
            (~ Erlang(2, 1.0)), I --> R
        end
        prob_fe = SellkeProblem(rn_fl_er, [:S => 90, :I => 10, :R => 0], (0.0, 2.0),
                                [:β => 0.5, :N => 100.0, :κ => 1.0])
        oprob_fe = ODEProblem(prob_fe; expand_erlang = true)
        du_fe = zeros(length(oprob_fe.u0))
        oprob_fe.f(du_fe, oprob_fe.u0, oprob_fe.p, 0.0)
        # At t=0: V = 2.0 => multiplier = 1 + 0.5*2 = 2.0; rate = 0.5/100 * 90 * 10 * 2.0 = 9.0
        @test isapprox(du_fe[1], -9.0; rtol = 1e-10)
    end

    @testset "HIGH-15: Scalar saveat = 1.0 expands to full grid across all solvers" begin
        rn_s = @sellke_network begin
            @parameters β γ N
            @species S(t) I(t) R(t)
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_s = SellkeProblem(rn_s, [:S => 25, :I => 5, :R => 0], (0.0, 5.0),
                               [:β => 1.0, :γ => 0.5, :N => 30.0])
        expected_t = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        adj30 = [[(j, 1.0) for j in 1:30 if j != i] for i in 1:30]
        algs = [
            SellkeIndividual(),
            SellkeOrderStat(),
            SellkeRTC(),
            SellkeHybrid(CalendarTimeInversion()),
            SellkeDiscrete(dt = 0.2),
            SellkeNetwork(NetworkContact(30, adj30)),
            SellkeChainBinomial(dt = 0.2),
        ]
        for alg in algs
            sol = solve(prob_s, alg; seed = 91, saveat = 1.0)
            @test sol.t == expected_t
        end
    end

    @testset "MED-2, MED-3, MED-6, MED-8, MED-9, MED-10, LOW-3: Edge cases & validation" begin
        # MED-3: Finite-support carry past maximum & randomized Dirac carry
        @test carry_conditional_residual(Uniform(0.0, 3.0), Uniform(0.0, 3.0), 5.0, 5.0) == 5.0
        c1 = carry_conditional_residual(Dirac(2.0), Gamma(2.0, 1.0), 1.0, 2.0; u_carry = 0.25)
        c2 = carry_conditional_residual(Dirac(2.0), Gamma(2.0, 1.0), 1.0, 2.0; u_carry = 0.75)
        @test c1 > 1.0 && c2 > 1.0 && c1 != c2

        # MED-6: Observation validation & overflow-safe DelayedReporting
        @test_throws DomainError PoissonReporting(0.5; background = Inf)
        @test_throws DomainError PoissonReporting(Inf)
        @test_throws DomainError NegativeBinomialReporting(0.5, Inf)
        @test_throws DomainError NegativeBinomialReporting(0.5, 1.0; background = Inf)
        dr = DelayedReporting(PoissonReporting(0.5), [floatmax(Float64), floatmax(Float64)])
        @test isapprox(dr.delay_weights, [0.5, 0.5]; atol = 1e-12)
        @test observation_loglikelihood(BinomialReporting(0.5), [10.5], [5]) == -Inf

        # MED-8: allow_shed_species rejects non-exponential clearance on shed species
        rn_shed = @sellke_network begin
            @parameters β σ γ N
            @species S(t) I(t) V(t) R(t)
            β / N, S + V --> I + V
            σ, I --> I + V
            (~ Gamma(2.0, 1.0)), V --> ∅
            γ, I --> R
        end
        rep_shed = classify(rn_shed, [:β => 1.0, :σ => 2.0, :γ => 0.5, :N => 100.0]; allow_shed_species = true)
        @test rep_shed.level === :trajectory

        # MED-8: exit_grouping = :combined with [susceptibility] + non-infection exit rejected cleanly
        rn_sus = @sellke_network begin
            @parameters β ν γ N
            @species S(t) [susceptibility = Gamma(2.0, 0.5)] I(t) R(t)
            β / N, S + I --> 2I
            ν, S --> R
            γ, I --> R
        end
        prob_sus = SellkeProblem(rn_sus, [:S => 20, :I => 2, :R => 0], (0.0, 5.0),
                                 [:β => 1.0, :ν => 0.1, :γ => 0.5, :N => 22.0]; exit_grouping = :combined)
        @test_throws ArgumentError solve(prob_sus, SellkeIndividual())

        # MED-9: classify(..., keep_params=...), with_sellke conflict, alg_ivs param_bounds, lift_interventions default
        rn_kp = @sellke_network begin
            @parameters β γ N
            @species S(t) I(t) R(t)
            β / N, S + I --> 2I
            γ, I --> R
        end
        rep_kp = classify(rn_kp, [:β => 0.0, :γ => 0.5, :N => 10.0]; keep_params = Set([:β]))
        @test rep_kp.level === :trajectory
        @test isempty(rep_kp.pruned_reactions)

        rn_plain = @reaction_network begin
            γ1, I --> R1
            γ2, I --> R2
        end
        bs_conflict = BranchSpec(:I, [:b1, :b2], Union{Symbol, Nothing}[:R1, :R2],
                                 Any[_ -> 0.5, _ -> 0.5], Any[_ -> Gamma(2, 1), _ -> Gamma(2, 1)],
                                 Symbol[], "test_branch")
        @test_throws ArgumentError with_sellke(rn_plain;
            exits = [(:I => :R1) => Gamma(2, 1)],
            branches = [bs_conflict])

        rn_bnd = @sellke_network begin
            @parameters β [bounds = (0.0, 2.0)] γ N
            @species S(t) I(t) R(t)
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_bnd = SellkeProblem(rn_bnd, [:S => 10, :I => 1, :R => 0], (0.0, 5.0),
                                 [:β => 1.0, :γ => 0.5, :N => 11.0])
        @test_throws DomainError solve(prob_bnd,
            SellkeHybrid(CalendarTimeInversion(); interventions = [ScheduledIntervention(1.0, [:β => 5.0])]))

        prog_l = InterventionProgram([transfer_pop(:S => :R, 10; at = 1.0)])
        lifted_l = lift_interventions(prog_l, Dict(:S => [:S_1, :S_2], :R => [:R_1, :R_2]))
        @test sum(a.effect.amount for a in lifted_l.atoms) == 10

        # MED-10: @for with if/elseif/else & duplicate @interventions composition
        rn_ef = @sellke_network begin
            @parameters β γ N
            @species S(t) I(t) R(t)
            @for k in 1:3 begin
                if k == 1
                    β / N, S + I --> 2I
                elseif k == 2
                    γ, I --> R
                else
                    0.0, R --> S
                end
            end
        end
        @test length(Catalyst.reactions(rn_ef)) == 3

        rn_dup_iv = @sellke_network begin
            @parameters β γ N
            @species S(t) I(t) R(t)
            β / N, S + I --> 2I
            γ, I --> R
            @interventions begin
                scale_param(:β, 0.5; during = (1.0, 5.0))
            end
            @interventions begin
                set_param(:γ, 1.0; at = 2.0)
            end
        end
        meta_dup = get_sellke_metadata(rn_dup_iv)
        @test meta_dup !== nothing && meta_dup.interventions isa InterventionProgram
        @test length(meta_dup.interventions.atoms) == 2

        # LOW-3: Unknown kwargs on SellkeChainBinomial rejected
        @test_throws ArgumentError solve(prob_bnd, SellkeChainBinomial(dt = 0.5); nonexistent_kw = 123)
    end
end
