using Test
using Catalyst
using Distributions
using JumpProcesses
using QuadGK
using SciMLBase
using Statistics
using Random
using Sellke

@testset "Milestone 3 — Continuous-Hazard Inversion, SellkeHybrid, CHV & Renewal" begin

    @testset "1. Non-homogeneous Poisson exact law across CalendarTime, CHV & Thinning" begin
        # ∅ -- λ(t) --> X, λ(t) = 2.0 + 1.5 * sin(t) on [0, 2π] => X(2π) ~ Poisson(4π)
        rn_nhp = @reaction_network begin
            a + b * sin(t), ∅ --> X
        end
        T_end = 2.0 * pi
        Λ_exact = 4.0 * pi
        kmax = 35
        probs_exact = [pdf(Poisson(Λ_exact), k) for k in 0:kmax]
        probs_exact[end] += max(0.0, 1.0 - sum(probs_exact))

        prob = SellkeProblem(rn_nhp, [:X => 0], (0.0, T_end), [:a => 2.0, :b => 1.5])
        M = 6_000

        algs = [
            (:CalendarTime, SellkeHybrid(CalendarTimeInversion())),
            (:CHV,          SellkeHybrid(CHVInversion(; phantom_rate = 0.25))),
            (:Thinning,     SellkeHybrid(ThinningInversion((xc, u, t1, t2) -> 3.6))),
        ]
        for (label, alg) in algs
            @testset "$label" begin
                counts = zeros(Int, kmax + 1)
                for r in 1:M
                    sol = solve(prob, alg; noise = SellkeNoise(31001, r), saveat = [T_end])
                    counts[min(sol.u[end][1], kmax) + 1] += 1
                end
                gof = pooled_chisq_gof(counts, probs_exact)
                @test gof.pval > 1e-3
                @test gof.tv < 0.03
            end
        end
    end

    @testset "2. Seasonal T11: CalendarTime == Analytic == Quadrature (QuadGK) == CHV == Thinning == JumpProcesses Coevolve" begin
        rn_t11 = @reaction_network begin
            β * (1 + ε * cos(ν * t)) / N, S + I --> 2I
            γ, I --> R
        end
        β, ε, ν, γ, N = 0.5, 0.7, 0.8, 0.2, 25.0
        u0 = [:S => 22, :I => 3, :R => 0]
        p = [:β => β, :ε => ε, :ν => ν, :γ => γ, :N => N]
        T_obs = 8.0

        prob = SellkeProblem(rn_t11, u0, (0.0, T_obs), p; equivalence = :counts)

        # 2a. SellkeAuto automatically selects SellkeHybrid(CalendarTimeInversion()) on T11
        sol_auto = solve(prob, SellkeAuto(); noise = SellkeNoise(32001, 1))
        @test sol_auto.alg isa SellkeHybrid
        @test sol_auto.hybrid_metadata.inverter === :calendar_time

        # 2b. Pathwise identity between CalendarTimeInversion, AnalyticInversion, and QuadratureInversion (QuadGK)!
        cum_h = (u_vec, g_id, t1, t2) -> begin
            i_cnt = u_vec[2]
            i_cnt == 0 && return 0.0
            (β * i_cnt / N) * ((t2 - t1) + (ε / ν) * (sin(ν * t2) - sin(ν * t1)))
        end
        alg_cal  = SellkeHybrid(CalendarTimeInversion(abstol = 1e-11, reltol = 1e-9))
        alg_ana  = SellkeHybrid(AnalyticInversion(cum_h))
        alg_quad = SellkeHybrid(QuadratureInversion(abstol = 1e-11, reltol = 1e-9))

        for r in 1:15
            tape = SellkeNoise(32002, r)
            s_cal  = solve(prob, alg_cal;  noise = tape, save_events = true)
            s_ana  = solve(prob, alg_ana;  noise = tape, save_events = true)
            s_quad = solve(prob, alg_quad; noise = tape, save_events = true)
            @test s_cal.u == s_ana.u == s_quad.u
            @test isapprox(s_cal.events.times, s_ana.events.times; atol = 1e-6, rtol = 1e-6)
            @test isapprox(s_cal.events.times, s_quad.events.times; atol = 1e-6, rtol = 1e-6)
        end

        # 2c. Statistical parity: CalendarTime vs CHV vs Thinning vs upstream JumpProcesses.Coevolve!
        M = 5_000
        alg_chv  = SellkeHybrid(CHVInversion(phantom_rate = 0.2, abstol = 1e-8, reltol = 1e-6))
        alg_thin = SellkeHybrid(ThinningInversion((xc, u_vec, t1, t2) -> (β * (1 + ε) / N) * u_vec[1] * u_vec[2] + 1e-9))

        c_cal  = zeros(Int, 26)
        c_chv  = zeros(Int, 26)
        c_thin = zeros(Int, 26)
        for r in 1:M
            c_cal[solve(prob, alg_cal;  noise = SellkeNoise(32010, r), saveat = [T_obs]).u[end][1] + 1] += 1
            c_chv[solve(prob, alg_chv;  noise = SellkeNoise(32011, r), saveat = [T_obs]).u[end][1] + 1] += 1
            c_thin[solve(prob, alg_thin; noise = SellkeNoise(32012, r), saveat = [T_obs]).u[end][1] + 1] += 1
        end

        # Independent upstream JumpProcesses.jl Coevolve (bounded time-varying thinning oracle!)
        dprob = DiscreteProblem([22, 3, 0], (0.0, T_obs))
        vrj_inf = VariableRateJump(
            (u_v, p_v, t) -> (β * (1.0 + ε * cos(ν * t)) / N) * u_v[1] * u_v[2],
            integrator -> (integrator.u[1] -= 1; integrator.u[2] += 1);
            lrate = (u_v, p_v, t) -> (β * (1.0 - ε) / N) * u_v[1] * u_v[2],
            urate = (u_v, p_v, t) -> (β * (1.0 + ε) / N) * u_v[1] * u_v[2],
            rateinterval = (u_v, p_v, t) -> T_obs,
        )
        crj_rec = ConstantRateJump(
            (u_v, p_v, t) -> γ * u_v[2],
            integrator -> (integrator.u[2] -= 1; integrator.u[3] += 1),
        )
        jprob_coev = JumpProblem(dprob, Coevolve(), vrj_inf, crj_rec;
                                 dep_graph = [[1, 2], [1, 2]], save_positions = (false, false))
        rng_coev = Xoshiro(32099)
        c_coev = zeros(Int, 26)
        for r in 1:M
            sj = solve(jprob_coev, SSAStepper(); rng = rng_coev)
            c_coev[Int(sj.u[end][1]) + 1] += 1
        end

        for (name, hist) in ((:CalendarTime, c_cal), (:CHV, c_chv), (:Thinning, c_thin))
            res = two_sample_chisq(hist, c_coev)
            cdf_d = maximum(abs.(cumsum(hist ./ M) .- cumsum(c_coev ./ M)))
            @test res.pval > 1e-3
            @test cdf_d < 0.03
        end
    end

    @testset "3. CHV zero-rate plateau, finite total hazard, scheduled interventions & contract guards" begin
        # 3a. Zero-rate plateau [2, 6]: CHV with phantom_rate > 0 obeys mandatory horizon cutoff!
        rn_plat = @reaction_network begin
            β * ifelse((t >= 2.0) & (t <= 6.0), 0.0, 1.0) / N, S + I --> 2I
            γ, I --> R
        end
        prob_pl = SellkeProblem(rn_plat, [:S => 20, :I => 2, :R => 0], (0.0, 8.0),
                                [:β => 0.4, :γ => 0.15, :N => 22.0])
        sol_chv_pl = solve(prob_pl, SellkeHybrid(CHVInversion(phantom_rate = 0.5));
                           noise = SellkeNoise(33001, 1), save_events = true)
        @test sol_chv_pl.retcode == SciMLBase.ReturnCode.Success
        @test sol_chv_pl.t[end] == 8.0
        @test sol_chv_pl.hybrid_metadata.n_null_jumps >= 0
        # Verify NO infection occurred during zero-rate plateau (2, 6)
        for (et, er) in zip(sol_chv_pl.events.times, sol_chv_pl.events.reaction_ids)
            if er == 1
                @test !(2.0 + 1e-6 < et < 6.0 - 1e-6)
            end
        end

        # 3b. Finite total hazard λ(t) = β * exp(-2t): terminates cleanly without crossing
        rn_fin = @reaction_network begin
            β * exp(-2.0 * t) / N, S + I --> 2I
            γ, I --> R
        end
        prob_fin = SellkeProblem(rn_fin, [:S => 20, :I => 2, :R => 0], (0.0, 10.0),
                                 [:β => 0.3, :γ => 0.2, :N => 22.0])
        for inv_alg in (CalendarTimeInversion(), CHVInversion(phantom_rate = 0.1), QuadratureInversion())
            s = solve(prob_fin, SellkeHybrid(inv_alg); noise = SellkeNoise(33002, 1))
            @test s.retcode == SciMLBase.ReturnCode.Success
            @test s.t[end] == 10.0
        end

        # 3c. ScheduledIntervention preempts pending crossing cleanly
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_iv = SellkeProblem(sir, [:S => 45, :I => 5, :R => 0], (0.0, 12.0),
                                [:β => 0.8, :γ => 0.15, :N => 50.0])
        iv_lockdown = ScheduledIntervention(2.0, [:β => 0.0])
        sol_iv = solve(prob_iv, SellkeHybrid(CalendarTimeInversion(); interventions = [iv_lockdown]);
                       noise = SellkeNoise(33003, 1), save_events = true)
        @test sol_iv.hybrid_metadata.n_interventions == 1
        # Zero infections after lockdown at t = 2.0!
        for (et, er) in zip(sol_iv.events.times, sol_iv.events.reaction_ids)
            if er == 1
                @test et <= 2.0 + 1e-9
            end
        end

        # 3d. ThinningInversion enforced candidate-point bound-violation failure (ADR-007)
        rn_t11_bad = @reaction_network begin
            β * (1 + ε * cos(ν * t)) / N, S + I --> 2I
            γ, I --> R
        end
        prob_bad_thin = SellkeProblem(rn_t11_bad, [:S => 30, :I => 5, :R => 0], (0.0, 10.0),
                                      [:β => 2.0, :ε => 0.5, :ν => 1.0, :γ => 0.1, :N => 35.0])
        # Deliberately tiny upper bound -> guaranteed candidate violation!
        alg_bad_thin = SellkeHybrid(ThinningInversion((xc, u_v, t1, t2) -> 0.5))
        @test_throws DomainError solve(prob_bad_thin, alg_bad_thin; noise = SellkeNoise(33004, 1))

        # 3e. Strict ADR-007 contract & xc-free guards
        prob_cpl = SellkeProblem(sir, [:S => 20, :I => 2, :R => 0], (0.0, 5.0),
                                 [:β => 0.4, :γ => 0.2, :N => 22.0]; equivalence = :coupled)
        @test_throws ArgumentError solve(prob_cpl, SellkeHybrid(CHVInversion()))

        cf_dummy = ContinuousFlow([1.0], (dxc, xc, xd, t) -> (dxc[1] = -0.1 * xc[1]))
        @test_throws ArgumentError solve(prob_iv, SellkeHybrid(QuadratureInversion(); continuous_flow = cf_dummy))
    end

    @testset "4. Decoupled (xc, xd) PDMP ContinuousFlow & @infectivity Renewal Kernel" begin
        # 4a. Continuous environmental reservoir dx_c/dt = 0.5 * I - 0.3 * x_c driving infection via hazard_multiplier
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_pdmp = SellkeProblem(sir, [:S => 20, :I => 3, :R => 0], (0.0, 8.0),
                                  [:β => 0.25, :γ => 0.2, :N => 23.0])
        cflow = ContinuousFlow(
            [1.0],
            (dxc, xc, xd, t) -> (dxc[1] = 0.4 * xd[2] - 0.3 * xc[1]);
            hazard_multiplier = (xc, xd, g_id, t) -> max(0.0, xc[1]),
        )

        # Replicated tolerance convergence check on CalendarTimeInversion (ADR-008)
        s_coarse = solve(prob_pdmp, SellkeHybrid(CalendarTimeInversion(abstol = 1e-5, reltol = 1e-4); continuous_flow = cflow);
                         noise = SellkeNoise(34001, 1), save_events = true)
        s_fine   = solve(prob_pdmp, SellkeHybrid(CalendarTimeInversion(abstol = 1e-10, reltol = 1e-8); continuous_flow = cflow);
                         noise = SellkeNoise(34001, 1), save_events = true)
        @test s_coarse.u == s_fine.u
        @test isapprox(s_coarse.events.times, s_fine.events.times; atol = 1e-3)
        @test length(s_fine.hybrid_metadata.xc) >= 2

        # Statistical parity between CalendarTimeInversion and CHVInversion on coupled (xc, xd) PDMP!
        M_p = 3_000
        alg_p_cal = SellkeHybrid(CalendarTimeInversion(abstol = 1e-7, reltol = 1e-5); continuous_flow = cflow)
        alg_p_chv = SellkeHybrid(CHVInversion(phantom_rate = 0.1, abstol = 1e-7, reltol = 1e-5); continuous_flow = cflow)
        c_p_cal = zeros(Int, 24)
        c_p_chv = zeros(Int, 24)
        for r in 1:M_p
            c_p_cal[solve(prob_pdmp, alg_p_cal; noise = SellkeNoise(34010, r), saveat = [8.0]).u[end][1] + 1] += 1
            c_p_chv[solve(prob_pdmp, alg_p_chv; noise = SellkeNoise(34011, r), saveat = [8.0]).u[end][1] + 1] += 1
        end
        res_p = two_sample_chisq(c_p_cal, c_p_chv)
        @test res_p.pval > 1e-3
        @test maximum(abs.(cumsum(c_p_cal ./ M_p) .- cumsum(c_p_chv ./ M_p))) < 0.035

        # 4b. Kermack–McKendrick @infectivity renewal kernel (Ball 2026)
        km_sir = @sellke_network begin
            @parameters R0_k k_shape θ_scale N
            @infectivity I(τ) = R0_k * pdf(Gamma(k_shape, θ_scale), τ)
            1 / N, S + I --> 2I
            ~ Dirac(20.0), I --> R
        end
        prob_km = SellkeProblem(km_sir, [:S => 45, :I => 5, :R => 0], (0.0, 25.0),
                                [:R0_k => 2.5, :k_shape => 3.0, :θ_scale => 1.5, :N => 50.0]; seed = 34020)
        sol_km = solve(prob_km, SellkeAuto())
        @test sol_km.alg isa SellkeHybrid
        @test sol_km.retcode == SciMLBase.ReturnCode.Success
        # Substantial outbreak driven purely by peaked Gamma(3, 1.5) age-of-infection kernel!
        @test (45 - sol_km[:S][end]) > 15

        # 4c. Verify M3 extension files parse cleanly
        for extfile in ("ext/SellkeQuadGKExt.jl", "ext/SellkeOrdinaryDiffEqExt.jl", "ext/SellkePDMPExt.jl")
            fullpath = joinpath(dirname(@__DIR__), extfile)
            @test isfile(fullpath)
            ex = Meta.parseall(read(fullpath, String))
            @test ex.head === :toplevel
        end
    end

end
