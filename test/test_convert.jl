using Test
using Sellke
using Catalyst
using Distributions
using JumpProcesses
using Random
using SciMLBase
using Statistics

@testset "Problem Converters & convertible_types" begin
    # Helper: simple 4th-order Runge-Kutta for verifying ODEProblem RHS & solutions
    function rk4_integrate(oprob::SciMLBase.ODEProblem; n_steps::Int = 400)
        t0, t1 = oprob.tspan
        h = (t1 - t0) / n_steps
        u = copy(oprob.u0)
        k1 = similar(u); k2 = similar(u); k3 = similar(u); k4 = similar(u); tmp = similar(u)
        t = t0
        for _ in 1:n_steps
            oprob.f(k1, u, oprob.p, t)
            @. tmp = u + 0.5 * h * k1
            oprob.f(k2, tmp, oprob.p, t + 0.5 * h)
            @. tmp = u + 0.5 * h * k2
            oprob.f(k3, tmp, oprob.p, t + 0.5 * h)
            @. tmp = u + h * k3
            oprob.f(k4, tmp, oprob.p, t + h)
            @. u = u + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t += h
        end
        return u
    end

    # Helper: two-sample chi-squared test on discrete counts (binned if needed)
    function two_sample_chisq_pval(x::Vector{Int}, y::Vector{Int}; n_bins::Int = 6)
        lo = min(minimum(x), minimum(y))
        hi = max(maximum(x), maximum(y))
        if hi == lo
            return 1.0
        end
        edges = collect(range(lo - 0.5, hi + 0.5; length = n_bins + 1))
        cx = zeros(Int, n_bins)
        cy = zeros(Int, n_bins)
        for v in x
            b = clamp(searchsortedlast(edges, v), 1, n_bins)
            cx[b] += 1
        end
        for v in y
            b = clamp(searchsortedlast(edges, v), 1, n_bins)
            cy[b] += 1
        end
        nx = length(x); ny = length(y)
        stat = 0.0
        df = 0
        for b in 1:n_bins
            tot = cx[b] + cy[b]
            tot < 5 && continue
            ex = tot * nx / (nx + ny)
            ey = tot * ny / (nx + ny)
            stat += (cx[b] - ex)^2 / ex + (cy[b] - ey)^2 / ey
            df += 1
        end
        df <= 1 && return 1.0
        return ccdf(Chisq(df - 1), stat)
    end

    # Common reaction networks
    sir = @reaction_network begin
        β / N, S + I --> 2I
        γ, I --> R
    end
    u0_sir = [:S => 45, :I => 5, :R => 0]
    p_sir  = [:β => 0.4, :γ => 0.2, :N => 50.0]

    gamma3_sir = @sellke_network begin
        @parameters β γ N
        β / N, S + I --> 2I
        ~ Gamma(3, 1 / (3 * γ)), I --> R
    end

    weibull_sir = @sellke_network begin
        @parameters β N
        β / N, S + I --> 2I
        ~ Weibull(2.5, 5.0), I --> R
    end

    het_sir = @sellke_network begin
        @species S(t) [susceptibility = Gamma(2.0, 0.5)] I(t) R(t)
        β / N, S + I --> 2I
        γ, I --> R
    end

    renewal_sir = @sellke_network begin
        @parameters β N
        @infectivity I(τ) = τ * exp(-0.5 * τ)
        β / N, S + I --> 2I
        ~ Gamma(3, 2.0), I --> R
    end

    # -----------------------------------------------------------------------
    # 1. convertible_types() & ConversionReport Inspection API
    # -----------------------------------------------------------------------
    @testset "convertible_types & ConversionReport" begin
        prob = SellkeProblem(sir, u0_sir, (0.0, 60.0), p_sir)
        rep = convertible_types(prob)
        @test rep isa ConversionReport
        @test length(rep) == 5
        @test :JumpProblem in rep
        @test JumpProblem in rep
        @test ODEProblem in rep
        @test SDEProblem in rep
        @test DiscreteProblem in rep
        @test :PDMPProblem in rep

        @test rep[JumpProblem].status === :exact
        @test rep[JumpProblem].available == true
        @test rep[JumpProblem].target_type === JumpProblem
        @test rep[DiscreteProblem].status === :exact
        @test rep[DiscreteProblem].available == true
        @test rep[:PDMPProblem].status === :exact
        @test rep[ODEProblem].status === :approximate
        @test rep[SDEProblem].status === :approximate

        @test length(exact_targets(rep)) == 3
        @test length(approximate_targets(rep)) == 2
        @test can_convert(prob, JumpProblem; allow_approximate = false)
        @test can_convert(prob, DiscreteProblem; allow_approximate = false)
        @test !can_convert(prob, ODEProblem; allow_approximate = false)
        @test can_convert(prob, ODEProblem; allow_approximate = true)

        # Filtering options
        rep_exact_only = convertible_types(prob; include_approximate = false, include_unsupported = false)
        @test length(rep_exact_only) == 3

        # Pretty-printing smoke test
        txt = sprint(show, rep)
        @test occursin("Sellke ConversionReport", txt)
        @test occursin("JumpProblem", txt)
        @test occursin("ODEProblem", txt)
        @test occursin("DiscreteProblem", txt)
        @test occursin("exact", txt)

        # Coupled equivalence contract caveat
        prob_cpl = SellkeProblem(sir, u0_sir, (0.0, 60.0), p_sir; equivalence = :coupled)
        rep_cpl = convertible_types(prob_cpl)
        @test any(r -> occursin("force_counts = true", r), rep_cpl[JumpProblem].reasons)

        # Exact Erlang Gamma(3) model
        prob_g3 = SellkeProblem(gamma3_sir, u0_sir, (0.0, 60.0), p_sir)
        rep_g3 = convertible_types(prob_g3)
        @test rep_g3[JumpProblem].status === :exact_erlang
        @test rep_g3[JumpProblem].requires_option == "expand_erlang = true"
        @test rep_g3[DiscreteProblem].status === :approximate
        @test rep_g3[DiscreteProblem].requires_option == "expand_erlang = true"
        @test rep_g3[ODEProblem].status === :approximate
        @test rep_g3[ODEProblem].requires_option == "expand_erlang = true"
        @test can_convert(prob_g3, JumpProblem; allow_approximate = false)

        # Non-Erlang Weibull model
        prob_wb = SellkeProblem(weibull_sir, u0_sir, (0.0, 60.0), [:β => 0.4, :N => 50.0])
        rep_wb = convertible_types(prob_wb)
        @test rep_wb[JumpProblem].status === :unsupported
        @test rep_wb[DiscreteProblem].status === :unsupported
        @test rep_wb[:PDMPProblem].status === :unsupported
        @test rep_wb[ODEProblem].status === :approximate
        @test rep_wb[SDEProblem].status === :approximate
        @test !can_convert(prob_wb, JumpProblem; allow_approximate = false)
        @test !(JumpProblem in rep_wb)
        @test ODEProblem in rep_wb

        # Heterogeneity model
        prob_het = SellkeProblem(het_sir, u0_sir, (0.0, 60.0), p_sir)
        rep_het = convertible_types(prob_het)
        @test all(c -> c.status === :unsupported, rep_het)

        # @infectivity kernel model
        prob_ren = SellkeProblem(renewal_sir, u0_sir, (0.0, 60.0), [:β => 0.4, :N => 50.0])
        rep_ren = convertible_types(prob_ren)
        @test all(c -> c.status === :unsupported, rep_ren)

        # Structured contact model
        rep_net = convertible_types(prob; contact = complete_network(50))
        @test all(c -> c.status === :unsupported, rep_net)

        # ContinuousFlow model
        cf = ContinuousFlow([1.0], (dxc, xc, xd, t) -> (dxc[1] = -0.1 * xc[1]))
        rep_cf = convertible_types(prob; continuous_flow = cf)
        @test rep_cf[JumpProblem].status === :exact
        @test rep_cf[:PDMPProblem].status === :exact
        @test rep_cf[ODEProblem].status === :approximate
        @test rep_cf[SDEProblem].status === :unsupported
        @test rep_cf[DiscreteProblem].status === :unsupported

        # Non-:fresh initial condition: Markov is memoryless (still exact), Gamma(3) restricts stochastic targets
        prob_markov_eq = SellkeProblem(sir, u0_sir, (0.0, 60.0), p_sir; initial_condition = :equilibrium)
        @test convertible_types(prob_markov_eq)[JumpProblem].status === :exact
        prob_g3_eq = SellkeProblem(gamma3_sir, u0_sir, (0.0, 60.0), p_sir; initial_condition = :equilibrium)
        rep_g3_eq = convertible_types(prob_g3_eq)
        @test rep_g3_eq[JumpProblem].status === :unsupported
        @test rep_g3_eq[ODEProblem].status === :approximate
        @test rep_g3_eq[SDEProblem].status === :approximate
        prob_g3_ga = SellkeProblem(gamma3_sir, u0_sir, (0.0, 60.0), p_sir; initial_condition = GrowthAge(0.1))
        @test all(c -> c.status === :unsupported, convertible_types(prob_g3_ga))
    end

    # -----------------------------------------------------------------------
    # 2. ODEProblem & SDEProblem Converters
    # -----------------------------------------------------------------------
    @testset "ODEProblem & SDEProblem conversion" begin
        prob = SellkeProblem(sir, [:S => 990, :I => 10, :R => 0], (0.0, 200.0),
                             [:β => 0.4, :γ => 0.2, :N => 1000.0])
        oprob = ODEProblem(prob)
        @test oprob isa SciMLBase.ODEProblem
        @test to_ode_problem(prob) isa SciMLBase.ODEProblem
        # Implicit lossy Base.convert is intentionally omitted (use explicit ODEProblem(prob))
        @test_throws MethodError convert(ODEProblem, prob)

        # Exact RHS check at t = 0: dS = -0.4*990*10/1000 = -3.96, dI = 3.96 - 2.0 = 1.96, dR = 2.0
        du = zeros(3)
        oprob.f(du, [990.0, 10.0, 0.0], oprob.p, 0.0)
        @test isapprox(du[1], -3.96; atol = 1e-12)
        @test isapprox(du[2], 1.96; atol = 1e-12)
        @test isapprox(du[3], 2.0; atol = 1e-12)

        # Integrate to t = 100 and check conservation + Kermack-McKendrick final-size equation
        u_end = rk4_integrate(oprob; n_steps = 1000)
        @test isapprox(sum(u_end), 1000.0; atol = 1e-8)
        r_inf = u_end[3] / 1000.0
        @test isapprox(u_end[1] / 1000.0, 0.99 * exp(-2.0 * r_inf); atol = 1e-4)

        # Exact Erlang Gamma(3) ODEProblem
        prob_g3 = SellkeProblem(gamma3_sir, [:S => 990, :I => 10, :R => 0], (0.0, 200.0),
                                [:β => 0.4, :γ => 0.2, :N => 1000.0])
        @test_throws ArgumentError ODEProblem(prob_g3)
        oprob_g3 = ODEProblem(prob_g3; expand_erlang = true)
        @test length(oprob_g3.u0) == 5 # S, I_1, I_2, I_3, R
        @test oprob_g3.u0 == [990.0, 10.0, 0.0, 0.0, 0.0]
        du5 = zeros(5)
        oprob_g3.f(du5, [990.0, 4.0, 3.0, 3.0, 0.0], oprob_g3.p, 0.0)
        # Stage rate = 3 * 0.2 = 0.6; total I = 10 -> infection = 3.96
        @test isapprox(du5[1], -3.96; atol = 1e-12)
        @test isapprox(du5[2], 3.96 - 0.6 * 4.0; atol = 1e-12)
        @test isapprox(du5[3], 0.6 * (4.0 - 3.0); atol = 1e-12)
        @test isapprox(du5[4], 0.6 * (3.0 - 3.0); atol = 1e-12)
        @test isapprox(du5[5], 0.6 * 3.0; atol = 1e-12)
        # Same R0 = 2.0 -> same deterministic final size!
        u_end_g3 = rk4_integrate(oprob_g3; n_steps = 2000)
        @test isapprox(u_end_g3[5], u_end[3]; atol = 1e-3)

        # Equilibrium initial condition on Erlang ODE splits uniformly across stages
        prob_g3_eq = SellkeProblem(gamma3_sir, [:S => 990, :I => 12, :R => 0], (0.0, 50.0),
                                   [:β => 0.4, :γ => 0.2, :N => 1000.0]; initial_condition = :equilibrium)
        oprob_g3_eq = ODEProblem(prob_g3_eq; expand_erlang = true)
        @test isapprox(oprob_g3_eq.u0, [990.0, 4.0, 4.0, 4.0, 0.0]; atol = 1e-12)

        # Coupled ContinuousFlow ODEProblem
        cf = ContinuousFlow([2.0],
                            (dxc, xc, xd, t) -> (dxc[1] = -0.5 * xc[1] + 0.01 * xd[2]);
                            hazard_multiplier = (xc, xd, g_id, t) -> 0.5)
        oprob_cf = ODEProblem(prob; continuous_flow = cf)
        @test length(oprob_cf.u0) == 4
        du4 = zeros(4)
        oprob_cf.f(du4, [990.0, 10.0, 0.0, 2.0], oprob_cf.p, 0.0)
        @test isapprox(du4[1], -0.5 * 3.96; atol = 1e-12)
        @test isapprox(du4[4], -0.5 * 2.0 + 0.01 * 10.0; atol = 1e-12)

        # Weibull approximate ODEProblem (:markov_surrogate and :erlang)
        prob_wb = SellkeProblem(weibull_sir, [:S => 990, :I => 10, :R => 0], (0.0, 100.0),
                                [:β => 0.4, :N => 1000.0])
        @test_throws ArgumentError ODEProblem(prob_wb)
        @test_throws ArgumentError ODEProblem(prob_wb; expand_erlang = true)
        op_wb_m = ODEProblem(prob_wb; approximate = :markov_surrogate)
        op_wb_e = ODEProblem(prob_wb; approximate = :erlang)
        @test length(op_wb_m.u0) == 3
        @test length(op_wb_e.u0) > 3 # Weibull(2.5, 5) has CV^2 < 1 -> k > 1 stages

        # Nonlinear only_use_rate incidence with Erlang expansion
        nl_g3 = @sellke_network begin
            @parameters β N
            β * S * I / (N + 0.5 * I), S => I
            ~ Gamma(2, 2.5), I --> R
        end
        prob_nl = SellkeProblem(nl_g3, [:S => 90, :I => 10, :R => 0], (0.0, 40.0), [:β => 0.5, :N => 100.0])
        op_nl = ODEProblem(prob_nl; expand_erlang = true)
        @test length(op_nl.u0) == 4 # S, I_1, I_2, R
        du_nl = zeros(4)
        op_nl.f(du_nl, [90.0, 6.0, 4.0, 0.0], op_nl.p, 0.0)
        expected_inf = 0.5 * 90.0 * 10.0 / (100.0 + 0.5 * 10.0)
        @test isapprox(du_nl[1], -expected_inf; atol = 1e-12)
        @test isapprox(du_nl[2], expected_inf - 0.4 * 6.0; atol = 1e-12)

        # SDEProblem (pure Markov & Erlang)
        sprob = SDEProblem(prob)
        @test sprob isa SciMLBase.SDEProblem
        @test to_sde_problem(prob) isa SciMLBase.SDEProblem
        @test_throws MethodError convert(SDEProblem, prob)
        @test size(sprob.noise_rate_prototype) == (3, 2)
        G = zeros(3, 2)
        sprob.g(G, [990.0, 10.0, 0.0], sprob.p, 0.0)
        # Diffusion matrix G*G' should equal ∑ a_r ν_r ν_r'
        GGt = G * G'
        @test isapprox(GGt[1, 1], 3.96; atol = 1e-10)
        @test isapprox(GGt[1, 2], -3.96; atol = 1e-10)
        @test isapprox(GGt[2, 2], 3.96 + 2.0; atol = 1e-10)
        @test isapprox(GGt[3, 3], 2.0; atol = 1e-10)

        sprob_g3 = SDEProblem(prob_g3; expand_erlang = true)
        @test length(sprob_g3.u0) == 5
        @test size(sprob_g3.noise_rate_prototype) == (5, 6)

        # Heterogeneity guard
        prob_het = SellkeProblem(het_sir, u0_sir, (0.0, 50.0), p_sir)
        @test_throws ArgumentError ODEProblem(prob_het)
        @test ODEProblem(prob_het; allow_heterogeneity = true) isa SciMLBase.ODEProblem
        @test_throws ArgumentError SDEProblem(prob_het)
        @test SDEProblem(prob_het; allow_heterogeneity = true) isa SciMLBase.SDEProblem
    end

    # -----------------------------------------------------------------------
    # 3. JumpProcesses Extension: JumpProblem & solve(prob, alg)
    # -----------------------------------------------------------------------
    @testset "JumpProcesses converter & parity" begin
        prob = SellkeProblem(sir, u0_sir, (0.0, 80.0), p_sir)
        jprob = JumpProblem(prob, SortingDirect())
        @test jprob isa JumpProcesses.JumpProblem
        @test JumpProblem(prob) isa JumpProcesses.JumpProblem
        @test to_jump_problem(prob, Direct()) isa JumpProcesses.JumpProblem
        @test_throws MethodError convert(JumpProblem, prob)

        # Direct solve(prob, alg) dispatch
        jsol = solve(prob, SortingDirect(); rng = Xoshiro(42))
        @test jsol.retcode == SciMLBase.ReturnCode.Success
        @test sum(jsol.u[end]) == 50

        # Exact statistical parity: JumpProblem vs SellkeIndividual (Markov SIR)
        M = 1500
        rng = Xoshiro(101)
        z_jp = [begin
            s = solve(jprob, SSAStepper(); rng = rng)
            45 - s.u[end][1] # newly infected (S0 - S_end)
        end for _ in 1:M]
        z_sk = [final_size(prob; seed = 101, replicate = r).total_infected for r in 1:M]
        @test two_sample_chisq_pval(z_jp, z_sk) > 0.01
        @test abs(mean(z_jp) - mean(z_sk)) < 1.5

        # Exact Erlang Gamma(3) JumpProblem parity vs SellkeFinalSize
        prob_g3 = SellkeProblem(gamma3_sir, u0_sir, (0.0, 120.0), p_sir)
        @test_throws ArgumentError JumpProblem(prob_g3)
        jp_g3 = JumpProblem(prob_g3, SortingDirect(); expand_erlang = true)
        rng2 = Xoshiro(202)
        z_jp_g3 = [begin
            s = solve(jp_g3, SSAStepper(); rng = rng2)
            s.u[end][5] - 5 # newly infected (R_end - I0)
        end for _ in 1:M]
        z_sk_g3 = [final_size(prob_g3; seed = 202, replicate = r).total_infected for r in 1:M]
        @test two_sample_chisq_pval(z_jp_g3, z_sk_g3) > 0.01
        @test abs(mean(z_jp_g3) - mean(z_sk_g3)) < 1.5

        # Exact Erlang + competing exponential exit (I --> R ~ Gamma(3), I --> ∅ at rate δ)
        g3_comp = @sellke_network begin
            @parameters β γ δ N
            β / N, S + I --> 2I
            ~ Gamma(3, 1 / (3 * γ)), I --> R
            δ, I --> ∅
        end
        prob_gc = SellkeProblem(g3_comp, [:S => 45, :I => 5, :R => 0], (0.0, 120.0),
                                [:β => 0.45, :γ => 0.2, :δ => 0.05, :N => 50.0])
        @test convertible_types(prob_gc)[JumpProblem].status === :exact_erlang
        jp_gc = JumpProblem(prob_gc, Direct(); expand_erlang = true)
        rng3 = Xoshiro(303)
        r_jp_gc = [solve(jp_gc, SSAStepper(); rng = rng3).u[end][5] for _ in 1:1000]
        r_sk_gc = [solve(prob_gc, SellkeIndividual(); seed = 303, replicate = r, saveat = [120.0])[:R][end] for r in 1:1000]
        @test two_sample_chisq_pval(r_jp_gc, r_sk_gc) > 0.01

        # Exact @branch SEIR with distinct Erlang branch chains (u0[E] == 0)
        branch_seir = @sellke_network begin
            @parameters β p_a γ N
            β / N, S + Ia --> E + Ia
            β / N, S + Is --> E + Is
            @branch E begin
                p_a,     ~ Gamma(2, 1.5), E --> Ia
                1 - p_a, ~ Gamma(3, 1.0), E --> Is
            end
            γ, Ia --> R
            γ, Is --> R
        end
        prob_br = SellkeProblem(branch_seir,
                                [:S => 45, :E => 0, :Ia => 3, :Is => 2, :R => 0],
                                (0.0, 120.0),
                                [:β => 0.5, :p_a => 0.4, :γ => 0.2, :N => 50.0])
        @test convertible_types(prob_br)[JumpProblem].status === :exact_erlang
        jp_br = JumpProblem(prob_br, SortingDirect(); expand_erlang = true)
        rng4 = Xoshiro(404)
        s_jp_br = [solve(jp_br, SSAStepper(); rng = rng4).u[end][1] for _ in 1:1000]
        s_sk_br = [solve(prob_br, SellkeIndividual(); seed = 404, replicate = r, saveat = [120.0])[:S][end] for r in 1:1000]
        @test two_sample_chisq_pval(s_jp_br, s_sk_br) > 0.01

        # Distinct @branch with u0[E] > 0 is blocked for exact stochastic JumpProblem (but allowed for ODE)
        prob_br_nz = SellkeProblem(branch_seir,
                                   [:S => 45, :E => 2, :Ia => 2, :Is => 1, :R => 0],
                                   (0.0, 120.0),
                                   [:β => 0.5, :p_a => 0.4, :γ => 0.2, :N => 50.0])
        @test convertible_types(prob_br_nz)[JumpProblem].status === :unsupported
        @test convertible_types(prob_br_nz)[ODEProblem].status === :approximate
        @test_throws ArgumentError JumpProblem(prob_br_nz; expand_erlang = true)
        @test ODEProblem(prob_br_nz; expand_erlang = true) isa SciMLBase.ODEProblem

        # Coupled equivalence guard
        prob_cpl = SellkeProblem(sir, u0_sir, (0.0, 60.0), p_sir; equivalence = :coupled)
        @test_throws ArgumentError JumpProblem(prob_cpl)
        @test JumpProblem(prob_cpl; force_counts = true) isa JumpProcesses.JumpProblem

        # Weibull explicit approximations
        prob_wb = SellkeProblem(weibull_sir, u0_sir, (0.0, 80.0), [:β => 0.4, :N => 50.0])
        @test_throws ArgumentError JumpProblem(prob_wb)
        jp_wb_m = JumpProblem(prob_wb, Direct(); approximate = :markov_surrogate)
        jp_wb_e = JumpProblem(prob_wb, Direct(); approximate = :erlang)
        @test solve(jp_wb_m, SSAStepper(); rng = Xoshiro(1)).retcode == SciMLBase.ReturnCode.Success
        @test solve(jp_wb_e, SSAStepper(); rng = Xoshiro(1)).retcode == SciMLBase.ReturnCode.Success

        # Seasonal time-varying JumpProblem builds cleanly; SSAStepper error is clear
        seasonal = @reaction_network begin
            β * (1 + 0.3 * cos(0.5 * t)) / N, S + I --> 2I
            γ, I --> R
        end
        prob_seas = SellkeProblem(seasonal, u0_sir, (0.0, 20.0), p_sir)
        @test convertible_types(prob_seas)[JumpProblem].status === :exact
        @test JumpProblem(prob_seas, Coevolve()) isa JumpProcesses.JumpProblem
        @test_throws ArgumentError solve(prob_seas, Direct())

        # Coupled ContinuousFlow JumpProblem builds cleanly
        cf = ContinuousFlow([1.0], (dxc, xc, xd, t) -> (dxc[1] = -0.2 * xc[1] + 0.05 * xd[2]);
                            jump_affect! = (xc, xd, rx, t) -> (xc[1] += 0.1),
                            hazard_multiplier = (xc, xd, g_id, t) -> 1.0 + 0.1 * xc[1])
        jp_cf = JumpProblem(prob, Direct(); continuous_flow = cf)
        @test jp_cf isa JumpProcesses.JumpProblem
    end

    # -----------------------------------------------------------------------
    # 4. O(1)-in-N Chain-Binomial DiscreteProblem & SellkeChainBinomial
    # -----------------------------------------------------------------------
    @testset "DiscreteProblem & SellkeChainBinomial" begin
        # 4a. Exact analytical Reed-Frost PMF test (N = 6, S0 = 5, I0 = 1, p = 0.25)
        rf_rn = @reaction_network begin
            p_inf, S + I --> 2I
            p_rec, I --> R
        end
        prob_rf = SellkeProblem(rf_rn, [:S => 5, :I => 1, :R => 0], (0.0, 10.0),
                                [:p_inf => 0.25, :p_rec => 1.0])
        dprob_rf = DiscreteProblem(prob_rf; dt = 1.0, hazard_mode = :probability)
        @test dprob_rf isa SciMLBase.DiscreteProblem
        @test to_discrete_problem(prob_rf; dt = 1.0) isa SciMLBase.DiscreteProblem
        @test_throws MethodError convert(DiscreteProblem, prob_rf)

        # Exact Reed-Frost final-size DP (S0 = 5, I0 = 1, p = 0.25)
        exact_pmf = zeros(Float64, 6) # z ∈ 0:5 newly infected
        dp_cur = Dict((5, 1) => 1.0)
        while !isempty(dp_cur)
            dp_nxt = Dict{Tuple{Int, Int}, Float64}()
            for ((s, inf), pr) in dp_cur
                if inf == 0
                    exact_pmf[5 - s + 1] += pr
                else
                    p_inf_step = 1.0 - (1.0 - 0.25)^inf
                    for k in 0:s
                        pk = pdf(Binomial(s, p_inf_step), k)
                        pk == 0.0 && continue
                        key = (s - k, k)
                        dp_nxt[key] = get(dp_nxt, key, 0.0) + pr * pk
                    end
                end
            end
            dp_cur = dp_nxt
        end

        M_rf = 5000
        counts_rf = zeros(Int, 6)
        rng_rf = Xoshiro(777)
        for _ in 1:M_rf
            sol = solve(dprob_rf, SellkeChainBinomial(); rng = rng_rf)
            z = 5 - sol.u[end][1]
            counts_rf[z + 1] += 1
        end
        chi2 = sum((counts_rf[i] - M_rf * exact_pmf[i])^2 / (M_rf * exact_pmf[i]) for i in 1:6)
        @test ccdf(Chisq(5), chi2) > 0.01

        # 4b. Survival-linked (:exp_survival) parity vs SellkeDiscrete
        prob_sir = SellkeProblem(sir, u0_sir, (0.0, 60.0), p_sir)
        dprob_surv = DiscreteProblem(prob_sir; dt = 1.0, hazard_mode = :exp_survival)
        M_d = 1200
        rng_d = Xoshiro(888)
        z_cb = [50 - solve(dprob_surv, SellkeChainBinomial(); rng = rng_d, saveat = [60.0]).u[end][1] for _ in 1:M_d]
        z_sd = [50 - solve(prob_sir, SellkeDiscrete(dt = 1.0); seed = 888, replicate = r, saveat = [60.0])[:S][end] for r in 1:M_d]
        @test two_sample_chisq_pval(z_cb, z_sd) > 0.01

        # Direct solve(prob, SellkeChainBinomial(dt = 1.0))
        sol_direct = solve(prob_sir, SellkeChainBinomial(dt = 1.0); saveat = [0.0, 30.0, 60.0])
        @test length(sol_direct.t) == 3
        @test all(u -> all(>=(0), u) && sum(u) == 50, sol_direct.u)

        # 4c. Extreme-rate non-negativity stress test
        prob_ext = SellkeProblem(sir, [:S => 100, :I => 5, :R => 0], (0.0, 20.0),
                                 [:β => 500.0, :γ => 200.0, :N => 105.0])
        sol_ext = solve(prob_ext, SellkeChainBinomial(dt = 5.0))
        @test all(u -> all(>=(0), u) && sum(u) == 105, sol_ext.u)

        # 4d. O(1)-in-N scaling at N = 10,000,000!
        prob_huge = SellkeProblem(sir, [:S => 9_999_900, :I => 100, :R => 0], (0.0, 120.0),
                                  [:β => 0.4, :γ => 0.2, :N => 10_000_000.0])
        dprob_huge = DiscreteProblem(prob_huge; dt = 1.0)
        sol_huge = solve(dprob_huge, SellkeChainBinomial(); rng = Xoshiro(999))
        @test all(u -> all(>=(0), u) && sum(u) == 10_000_000, sol_huge.u)
        @test sol_huge.u[end][3] > 7_000_000 # major outbreak completes cleanly at N = 10^7

        # 4e. Open demography (births + deaths + SIRS)
        sirs_demo = @reaction_network begin
            μ_b, ∅ --> S
            β / N, S + I --> 2I
            γ, I --> R
            ω, R --> S
            μ_d, S --> ∅
            μ_d, I --> ∅
            μ_d, R --> ∅
        end
        prob_demo = SellkeProblem(sirs_demo, [:S => 450, :I => 50, :R => 0], (0.0, 40.0),
                                  [:μ_b => 2.0, :β => 0.4, :γ => 0.15, :ω => 0.05, :μ_d => 0.004, :N => 500.0])
        sol_demo = solve(prob_demo, SellkeChainBinomial(dt = 0.5))
        @test all(u -> all(>=(0), u), sol_demo.u)

        # 4f. Exact Erlang Gamma(3) DiscreteProblem
        prob_g3 = SellkeProblem(gamma3_sir, u0_sir, (0.0, 60.0), p_sir)
        @test_throws ArgumentError DiscreteProblem(prob_g3)
        dprob_g3 = DiscreteProblem(prob_g3; dt = 0.5, expand_erlang = true)
        sol_g3 = solve(dprob_g3, SellkeChainBinomial(); rng = Xoshiro(321))
        @test all(u -> all(>=(0), u) && sum(u) == 50, sol_g3.u)
    end
end
