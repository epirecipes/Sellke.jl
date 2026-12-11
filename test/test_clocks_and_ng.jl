using Test
using Sellke
using Catalyst
using Distributions
using SpecialFunctions
using SciMLBase
using Statistics

# Minimal self-contained forward-mode dual number to verify generic Real / ForwardDiff AD
# compatibility of `loglikelihood_sellke_path` with zero extra test dependencies!
struct _TestDual64 <: Real
    val::Float64
    der::Float64
end
_TestDual64(x::Real) = _TestDual64(Float64(x), 0.0)
_TestDual64(x::_TestDual64) = x
Base.promote_rule(::Type{_TestDual64}, ::Type{T}) where {T <: Real} = _TestDual64
Base.float(x::_TestDual64) = x
Base.Float64(x::_TestDual64) = x.der == 0.0 ? x.val : throw(InexactError(:Float64, Float64, x))
Base.zero(::Type{_TestDual64}) = _TestDual64(0.0, 0.0)
Base.one(::Type{_TestDual64})  = _TestDual64(1.0, 0.0)
Base.isfinite(x::_TestDual64) = isfinite(x.val) && isfinite(x.der)
Base.isnan(x::_TestDual64) = isnan(x.val) || isnan(x.der)
Base.isless(x::_TestDual64, y::_TestDual64) = x.val < y.val
Base.:<(x::_TestDual64, y::_TestDual64) = x.val < y.val
Base.:<=(x::_TestDual64, y::_TestDual64) = x.val <= y.val
Base.:(==)(x::_TestDual64, y::_TestDual64) = x.val == y.val
Base.abs(x::_TestDual64) = x.val >= 0.0 ? x : _TestDual64(-x.val, -x.der)
Base.:-(x::_TestDual64) = _TestDual64(-x.val, -x.der)
Base.:+(x::_TestDual64, y::_TestDual64) = _TestDual64(x.val + y.val, x.der + y.der)
Base.:-(x::_TestDual64, y::_TestDual64) = _TestDual64(x.val - y.val, x.der - y.der)
Base.:*(x::_TestDual64, y::_TestDual64) = _TestDual64(x.val * y.val, x.der * y.val + x.val * y.der)
Base.:/(x::_TestDual64, y::_TestDual64) = _TestDual64(x.val / y.val, (x.der * y.val - x.val * y.der) / (y.val * y.val))
Base.inv(x::_TestDual64) = _TestDual64(1.0 / x.val, -x.der / (x.val * x.val))
Base.:^(x::_TestDual64, y::_TestDual64) = begin
    v = x.val^y.val
    d = v * (y.der * log(x.val) + y.val * x.der / x.val)
    _TestDual64(v, d)
end
Base.log(x::_TestDual64) = _TestDual64(log(x.val), x.der / x.val)
Base.log1p(x::_TestDual64) = _TestDual64(log1p(x.val), x.der / (1.0 + x.val))
Base.exp(x::_TestDual64) = (e = exp(x.val); _TestDual64(e, e * x.der))
Base.sqrt(x::_TestDual64) = (s = sqrt(x.val); _TestDual64(s, x.der / (2.0 * s)))
SpecialFunctions.gamma(x::_TestDual64) =
    (g = SpecialFunctions.gamma(x.val); _TestDual64(g, g * SpecialFunctions.digamma(x.val) * x.der))
SpecialFunctions.loggamma(x::_TestDual64) =
    _TestDual64(SpecialFunctions.loggamma(x.val), SpecialFunctions.digamma(x.val) * x.der)
SpecialFunctions.erfc(x::_TestDual64) =
    _TestDual64(SpecialFunctions.erfc(x.val), -(2.0 / sqrt(π)) * exp(-x.val^2) * x.der)

@testset "Competing-Clock Extensions & Stochastic Nisbet–Gurney Models" begin

    @testset "1. Mean/SD & Mean/CV distribution helpers" begin
        for (μ, cv) in ((10.0, 0.5), (3.5, 0.2), (25.0, 1.4))
            dg = gamma_mean_cv(μ, cv)
            @test mean(dg) ≈ μ atol = 1e-10
            @test std(dg) / mean(dg) ≈ cv atol = 1e-10
            @test gamma_mean_sd(μ, μ * cv) == dg

            dw = weibull_mean_cv(μ, cv)
            @test mean(dw) ≈ μ atol = 1e-10
            @test std(dw) / mean(dw) ≈ cv atol = 1e-10
            @test weibull_mean_sd(μ, μ * cv) == dw

            dl = lognormal_mean_cv(μ, cv)
            @test mean(dl) ≈ μ atol = 1e-10
            @test std(dl) / mean(dl) ≈ cv atol = 1e-10
            @test lognormal_mean_sd(μ, μ * cv) == dl
        end

        @test_throws DomainError gamma_mean_cv(-1.0, 0.5)
        @test_throws DomainError gamma_mean_cv(5.0, 0.0)
        @test_throws DomainError weibull_mean_sd(0.0, 1.0)
        @test_throws DomainError lognormal_mean_sd(5.0, -0.1)

        # Inside @sellke_network with automatic Markovian surrogate mean synthesis
        rn_h = @sellke_network begin
            @parameters β μ_I σ_I N
            β / N, S + I --> 2I
            ~ weibull_mean_sd(μ_I, σ_I), I --> R
        end
        prob_h = SellkeProblem(rn_h, [:S => 45, :I => 5, :R => 0], (0.0, 80.0),
                               [:β => 0.3, :μ_I => 10.0, :σ_I => 2.0, :N => 50.0]; seed = 91001)
        @test prob_h.report.level === :final_size
        sol_h = solve(prob_h, SellkeIndividual())
        @test sol_h.retcode == SciMLBase.ReturnCode.Success
    end

    @testset "2. Enabling-time-dependent dwells ~ Dist(t)" begin
        rn_td = @sellke_network begin
            @parameters β μ_early μ_late cv N
            β / N, S + I --> 2I
            ~ gamma_mean_cv(t < 10.0 ? μ_early : μ_late, cv), I --> R
        end
        p_td = [:β => 0.3, :μ_early => 20.0, :μ_late => 2.0, :cv => 0.25, :N => 100.0]
        prob_td = SellkeProblem(rn_td, [:S => 90, :I => 10, :R => 0], (0.0, 60.0), p_td; seed = 91002)
        # Must disqualify Level-1 final size & Erlang converter expansion
        @test prob_td.report.level === :trajectory
        @test !can_convert(prob_td, JumpProblem; allow_approximate = false)

        # Verify early entrants (t < 10) vs late entrants (t >= 10) have distinctly different sojourns
        early_d = Float64[]
        late_d  = Float64[]
        for r in 1:25
            sol = solve(prob_td, SellkeIndividual(); noise = SellkeNoise(91002, r), save_events = true)
            ev = sol.events
            for k in eachindex(ev.times)
                if ev.reaction_ids[k] == 2 && ev.enter_times[k] > 0.0
                    τ = ev.times[k] - ev.enter_times[k]
                    if ev.enter_times[k] < 10.0
                        push!(early_d, τ)
                    else
                        push!(late_d, τ)
                    end
                end
            end
        end
        @test !isempty(early_d) && !isempty(late_d)
        @test 15.0 < mean(early_d) < 25.0
        @test 1.0 < mean(late_d) < 3.5

        # Also works in SellkeHybrid and SellkeDiscrete
        sol_td_hyb = solve(prob_td, SellkeHybrid(CalendarTimeInversion()))
        sol_td_dis = solve(prob_td, SellkeDiscrete(; dt = 0.5))
        @test sol_td_hyb.retcode == SciMLBase.ReturnCode.Success
        @test sol_td_dis.retcode == SciMLBase.ReturnCode.Success
    end

    @testset "3. Mid-flight quantile-carry interventions (carry_autonomous = true)" begin
        # 3a. Unit tests on carry_conditional_residual
        dg1 = gamma_mean_cv(20.0, 0.4)
        dg2 = gamma_mean_cv(8.0, 0.4)
        @test carry_conditional_residual(dg1, dg1, 5.0, 18.0) == 18.0

        # Exact memoryless rescaling for Exponential
        de1 = Exponential(10.0)
        de2 = Exponential(4.0)
        @test carry_conditional_residual(de1, de2, 3.0, 13.0) ≈ 3.0 + (4.0 / 10.0) * (13.0 - 3.0) atol = 1e-12

        # Exact Dirac cutoff
        @test carry_conditional_residual(Dirac(10.0), Dirac(6.0), 4.0, 10.0) == 6.0
        @test carry_conditional_residual(Dirac(10.0), Dirac(3.0), 4.0, 10.0) == 4.0

        # Monotone shortening for Gamma & Weibull
        τ_short = carry_conditional_residual(dg1, dg2, 5.0, 18.0)
        @test 5.0 < τ_short < 18.0
        dw1 = Weibull(2.5, 15.0)
        dw2 = Weibull(2.5, 6.0)
        τ_w_short = carry_conditional_residual(dw1, dw2, 4.0, 14.0)
        @test 4.0 < τ_w_short < 14.0

        # 3b. End-to-end SellkeHybrid & SellkeDiscrete integration
        rn_av = @sellke_network begin
            @parameters β μ_I cv N
            β / N, S + I --> 2I
            ~ gamma_mean_cv(μ_I, cv), I --> R
        end
        prob_av = SellkeProblem(rn_av, [:S => 0, :I => 60, :R => 0], (0.0, 45.0),
                                [:β => 0.0, :μ_I => 20.0, :cv => 0.35, :N => 60.0]; seed = 91003)
        sol_base = solve(prob_av, SellkeHybrid(CalendarTimeInversion()))
        sol_noop = solve(prob_av, SellkeHybrid(CalendarTimeInversion();
                         interventions = [ScheduledIntervention(5.0, [:μ_I => 20.0]; carry_autonomous = true)]))
        sol_new  = solve(prob_av, SellkeHybrid(CalendarTimeInversion();
                         interventions = [ScheduledIntervention(5.0, [:μ_I => 7.0]; carry_autonomous = false)]))
        sol_car  = solve(prob_av, SellkeHybrid(CalendarTimeInversion();
                         interventions = [ScheduledIntervention(5.0, [:μ_I => 7.0]; carry_autonomous = true)]))

        @test sol_base.t == sol_noop.t
        @test sol_base.severity[:I] == sol_new.severity[:I]  # no new entrants -> carry=false unchanged
        @test sol_car.severity[:I] < 0.7 * sol_base.severity[:I]

        # Discrete engine mid-flight carry
        sol_d_base = solve(prob_av, SellkeDiscrete(; dt = 0.5))
        sol_d_car  = solve(prob_av, SellkeDiscrete(; dt = 0.5,
                           interventions = [ScheduledIntervention(5.0, [:μ_I => 7.0]; carry_autonomous = true)]))
        @test sol_d_car.severity[:I] < 0.75 * sol_d_base.severity[:I]
    end

    @testset "4. Non-Markovian differentiable loglikelihood_sellke_path" begin
        # 4a. Exact Markov combinatorial identity: ll_jump - ll_sellke == sum(log u_I(t_k^-))
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        p_sir = [:β => 0.5, :γ => 0.2, :N => 50.0]
        prob_sir = SellkeProblem(sir, [:S => 45, :I => 5, :R => 0], (0.0, 12.0), p_sir; seed = 91004)
        sol_sir = solve(prob_sir, SellkeIndividual(); save_events = true)
        ll_jump = loglikelihood_jump_path(sol_sir)
        ll_ind  = loglikelihood_sellke_path(sol_sir)

        # Compute exact combinatorial term ∑ log(I_pre) over recovery events (rx 2)
        u_cur = copy(prob_sir.u0)
        comb_term = 0.0
        for rk in sol_sir.events.reaction_ids
            if rk == 2
                comb_term += log(Float64(u_cur[2]))
            end
            for (si, dn) in sol_sir.report.structural.adapted.reactions[rk].net
                u_cur[si] += dn
            end
        end
        @test (ll_jump - ll_ind) ≈ comb_term atol = 1e-11

        # Exact log-likelihood ratio parity at shifted parameters
        p_alt = [:β => 0.65, :γ => 0.28, :N => 50.0]
        ll_ind_alt = loglikelihood_sellke_path(sol_sir, p_alt)
        prob_alt = SciMLBase.remake(prob_sir; p = p_alt)
        sol_alt_view = SellkeSolution(sol_sir.t, sol_sir.u, prob_alt, sol_sir.alg, sol_sir.retcode,
                                      sol_sir.species_names, sol_sir.events, sol_sir.n_events,
                                      0, Inf, sol_sir.severity, sol_sir.final_pressure,
                                      sol_sir.noise, prob_alt.report, nothing, nothing, :full_events)
        @test (loglikelihood_jump_path(sol_alt_view) - ll_jump) ≈ (ll_ind_alt - ll_ind) atol = 1e-11

        # 4b. Exact dual-number AD gradient vs central finite differences on Gamma SIR (β, k, θ)
        rn_g = @sellke_network begin
            @parameters β k θ N
            β / N, S + I --> 2I
            ~ Gamma(k, θ), I --> R
        end
        p_g = [:β => 0.5, :k => 3.2, :θ => 1.4, :N => 45.0]
        prob_g = SellkeProblem(rn_g, [:S => 40, :I => 5, :R => 0], (0.0, 10.0), p_g; seed = 91005)
        sol_g = solve(prob_g, SellkeIndividual(); save_events = true)
        @test !isempty(sol_g.events.censored_sojourns)  # ensures right-censored Gamma terms are exercised!

        h = 1e-6
        for (sym, val) in ((:β, 0.5), (:k, 3.2), (:θ, 1.4))
            d_res = loglikelihood_sellke_path(sol_g, [sym => _TestDual64(val, 1.0)])
            fd = (loglikelihood_sellke_path(sol_g, [sym => val + h]) -
                  loglikelihood_sellke_path(sol_g, [sym => val - h])) / (2h)
            @test d_res.val ≈ loglikelihood_sellke_path(sol_g) atol = 1e-12
            @test d_res.der ≈ fd rtol = 1e-5 atol = 1e-6
        end

        # 4c. Exact AD gradient on @branch (BranchingSojourn) + Weibull + LogNormal + InitialHistory
        rn_br = @sellke_network begin
            @parameters β w1 w2 k1 λ1 μ2 σ2 N
            β / N, S + I --> 2I
            @branch I begin
                w1, ~ Weibull(k1, λ1), I --> R
                w2, ~ LogNormal(μ2, σ2), I --> H
            end
        end
        p_br = [:β => 0.4, :w1 => 0.7, :w2 => 0.3, :k1 => 2.2, :λ1 => 5.0, :μ2 => 1.5, :σ2 => 0.4, :N => 50.0]
        ic_br = InitialHistory(:I => [0.5, 1.2, 2.0])
        prob_br = SellkeProblem(rn_br, [:S => 47, :I => 3, :R => 0, :H => 0], (0.0, 8.0), p_br;
                                initial_condition = ic_br, seed = 91006)
        sol_br = solve(prob_br, SellkeIndividual(); save_events = true)
        for (sym, val) in ((:w1, 0.7), (:k1, 2.2), (:λ1, 5.0), (:μ2, 1.5), (:σ2, 0.4))
            d_res = loglikelihood_sellke_path(sol_br, [sym => _TestDual64(val, 1.0)])
            fd = (loglikelihood_sellke_path(sol_br, [sym => val + h]) -
                  loglikelihood_sellke_path(sol_br, [sym => val - h])) / (2h)
            @test d_res.der ≈ fd rtol = 1e-5 atol = 1e-6
        end
    end

    @testset "5. slwu89/stochastic_ng Models (Type-2 Blowflies, Type-3 Competition, Type-5 Damselfly)" begin
        # 5a. Type-2 Nicholson's Blowflies: exact juvenile survival probability exp(-muJ * tau)
        bf_surv = @sellke_network begin
            @parameters q A0 muA muJ tau
            q * A * exp(-A / A0), A => A + J
            ~ Dirac(tau), J --> A
            muJ, J --> ∅
            muA, A --> ∅
        end
        tau_s, muJ_s = 10.0, 0.05
        p_surv = [:q => 0.0, :A0 => 100.0, :muA => 0.0, :muJ => muJ_s, :tau => tau_s]
        prob_surv = SellkeProblem(bf_surv, [:A => 0, :J => 2000], (0.0, 12.0), p_surv; seed = 91010)
        sol_surv = solve(prob_surv, SellkeIndividual())
        p_emp = sol_surv[:A][end] / 2000.0
        p_th  = exp(-muJ_s * tau_s)
        @test abs(p_emp - p_th) < 4.0 * sqrt(p_th * (1 - p_th) / 2000.0)
        @test sol_surv[:J][end] == 0

        # Full Blowflies run with density-dependent oviposition
        p_bf = [:q => 8.5, :A0 => 600.0, :muA => 0.27, :muJ => 0.0057, :tau => 15.6]
        prob_bf = SellkeProblem(bf_surv, [:A => 100, :J => 0], (0.0, 60.0), p_bf; seed = 91011)
        sol_bf = solve(prob_bf, SellkeIndividual())
        @test sol_bf.retcode == SciMLBase.ReturnCode.Success
        @test all(st -> all(>=(0), st), sol_bf.u)

        # 5b. Type-3 Larval Competition: exact Dirac(tau) maturation when alpha = 0, plus quadratic mortality when alpha > 0
        lc = @sellke_network begin
            @parameters q tau alpha muA
            q * A, A => A + L
            alpha * L^2, L => ∅
            1.0, L --> A, [threshold = Dirac(tau)]
            muA, A --> ∅
        end
        # With alpha = 0, q = 0, muA = 0, initial L0 = 5 must all mature at exact t = tau = 28.0!
        prob_lc0 = SellkeProblem(lc, [:A => 0, :L => 5], (0.0, 35.0),
                                 [:q => 0.0, :tau => 28.0, :alpha => 0.0, :muA => 0.0]; seed = 91012)
        sol_lc0 = solve(prob_lc0, SellkeIndividual(); save_events = true)
        @test sol_lc0[:A][end] == 5 && sol_lc0[:L][end] == 0
        @test all(tk -> isapprox(tk, 28.0; atol = 1e-11), sol_lc0.events.times)

        # With quadratic larval mortality alpha > 0, larvae are thinned before reaching age tau
        prob_lc = SellkeProblem(lc, [:A => 40, :L => 0], (0.0, 80.0),
                                [:q => 9.4, :tau => 28.0, :alpha => 1e-5, :muA => 0.2]; seed = 91013)
        sol_lc = solve(prob_lc, SellkeIndividual())
        @test sol_lc.retcode == SciMLBase.ReturnCode.Success
        @test sol_lc.n_events > 100
        @test all(st -> all(>=(0), st), sol_lc.u)
        @test_throws ArgumentError solve(prob_lc, SellkeOrderStat())

        # 5c. Type-5 Nisbet & Gurney Damselfly Model (exact physiological integral & CalTime vs CHV parity!)
        df = @sellke_network begin
            @parameters q muL muA m
            q * A, A => A + L
            muL, L --> ∅
            muA, A --> ∅
            1.0, L --> A, [sellke_role = :maturation, threshold = Dirac(m)]
        end
        Af, m_df, eps_df, F0, G_df, Kf = 1.0, 1.0, 1.0, 0.1, 3.0, 0.05

        # Exact single-larva deterministic maturation check: ∫_0^{t_mat} g(f(s)) ds == m!
        prob_df1 = SellkeProblem(df, [:A => 0, :L => 1], (0.0, 10.0),
                                 [:q => 0.0, :muL => 0.0, :muA => 0.0, :m => m_df]; seed = 91014)
        L_idx = findfirst(==(:L), prob_df1.report.structural.adapted.species_names)
        mat_gid = driven_group_id(prob_df1, :L => :A)
        cflow_df = ContinuousFlow(
            [F0],
            (dxc, xc, xd, t) -> begin
                f = max(0.0, xc[1])
                dxc[1] = G_df - Af * (f / (Kf + f)) * xd[L_idx]
            end;
            hazard_multiplier = (xc, xd, g_id, t) -> begin
                g_id == mat_gid ? eps_df * Af * (max(0.0, xc[1]) / (Kf + max(0.0, xc[1]))) : 1.0
            end
        )
        sol_cal1 = solve(prob_df1, SellkeHybrid(CalendarTimeInversion(); continuous_flow = cflow_df); save_events = true)
        sol_chv1 = solve(prob_df1, SellkeHybrid(CHVInversion(); continuous_flow = cflow_df); save_events = true)
        @test length(sol_cal1.events.times) == 1 && length(sol_chv1.events.times) == 1
        t_mat_cal = sol_cal1.events.times[1]
        t_mat_chv = sol_chv1.events.times[1]
        # Both CalendarTime and CHV must hit the exact same deterministic maturation instant!
        @test abs(t_mat_cal - t_mat_chv) < 1e-5
        @test sol_cal1[:A][end] == 1 && sol_chv1[:A][end] == 1

        # Verify against independent dense RK4 integration of (df/dt, dΦ/dt) that Φ(t_mat) == m!
        f_rk = F0
        phi_rk = 0.0
        n_rk = 2000
        dt_rk = t_mat_cal / n_rk
        for _ in 1:n_rk
            g1 = eps_df * Af * (f_rk / (Kf + f_rk)); k1 = G_df - Af * (f_rk / (Kf + f_rk))
            f2 = f_rk + 0.5 * dt_rk * k1; g2 = eps_df * Af * (f2 / (Kf + f2)); k2 = G_df - Af * (f2 / (Kf + f2))
            f3 = f_rk + 0.5 * dt_rk * k2; g3 = eps_df * Af * (f3 / (Kf + f3)); k3 = G_df - Af * (f3 / (Kf + f3))
            f4 = f_rk + dt_rk * k3;       g4 = eps_df * Af * (f4 / (Kf + f4)); k4 = G_df - Af * (f4 / (Kf + f4))
            f_rk += (dt_rk / 6.0) * (k1 + 2k2 + 2k3 + k4)
            phi_rk += (dt_rk / 6.0) * (g1 + 2g2 + 2g3 + g4)
        end
        @test phi_rk ≈ m_df atol = 1e-5

        # Statistical parity between CalendarTimeInversion and CHVInversion on full stochastic Damselfly!
        prob_df_full = SellkeProblem(df, [:A => 8, :L => 0], (0.0, 25.0),
                                     [:q => 0.8, :muL => 1/12, :muA => 1/20, :m => m_df]; seed = 91015)
        mat_gid_full = driven_group_id(prob_df_full, :L => :A)
        cflow_df_full = ContinuousFlow(
            [F0],
            (dxc, xc, xd, t) -> begin
                f = max(0.0, xc[1])
                dxc[1] = G_df - Af * (f / (Kf + f)) * xd[L_idx]
            end;
            hazard_multiplier = (xc, xd, g_id, t) -> begin
                g_id == mat_gid_full ? eps_df * Af * (max(0.0, xc[1]) / (Kf + max(0.0, xc[1]))) : 1.0
            end
        )
        M_df = 80
        cal_A = Vector{Float64}(undef, M_df)
        chv_A = Vector{Float64}(undef, M_df)
        cal_L = Vector{Float64}(undef, M_df)
        chv_L = Vector{Float64}(undef, M_df)
        for r in 1:M_df
            sc_r = solve(prob_df_full, SellkeHybrid(CalendarTimeInversion(); continuous_flow = cflow_df_full);
                         noise = SellkeNoise(91015, r))
            sh_r = solve(prob_df_full, SellkeHybrid(CHVInversion(); continuous_flow = cflow_df_full);
                         noise = SellkeNoise(91016, r))
            cal_A[r] = sc_r[:A][end]; cal_L[r] = sc_r[:L][end]
            chv_A[r] = sh_r[:A][end]; chv_L[r] = sh_r[:L][end]
        end
        se_A = sqrt(var(cal_A) / M_df + var(chv_A) / M_df)
        se_L = sqrt(var(cal_L) / M_df + var(chv_L) / M_df)
        @test abs(mean(cal_A) - mean(chv_A)) <= 3.5 * se_A + 0.5
        @test abs(mean(cal_L) - mean(chv_L)) <= 3.5 * se_L + 0.5

        # Guard: ThinningInversion rejects generalized [threshold = ...]
        @test_throws ArgumentError solve(prob_df_full, SellkeHybrid(ThinningInversion((xc, xd, a, b) -> 100.0);
                                         continuous_flow = cflow_df_full))

        # 5d. Blythe, Nisbet & Gurney (1984) distributed maturation periods
        df_bng = @sellke_network begin
            @parameters q muL muA m cv
            q * A, A => A + L
            muL, L --> ∅
            muA, A --> ∅
            1.0, L --> A, [sellke_role = :maturation, threshold = gamma_mean_cv(m, cv)]
        end
        prob_bng = SellkeProblem(df_bng, [:A => 8, :L => 0], (0.0, 25.0),
                                 [:q => 0.8, :muL => 1/12, :muA => 1/20, :m => 1.0, :cv => 0.3]; seed = 91017)
        sol_bng_cal = solve(prob_bng, SellkeHybrid(CalendarTimeInversion(); continuous_flow = cflow_df_full))
        sol_bng_chv = solve(prob_bng, SellkeHybrid(CHVInversion(); continuous_flow = cflow_df_full))
        @test sol_bng_cal.retcode == SciMLBase.ReturnCode.Success
        @test sol_bng_chv.retcode == SciMLBase.ReturnCode.Success
    end
end
