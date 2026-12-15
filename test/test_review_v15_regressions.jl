using Test
using Catalyst
using Distributions
using JumpProcesses
using Random
using SciMLBase
using Statistics
using SymbolicIndexingInterface
using Sellke

# Minimal Dual number for testing AD paths without external ForwardDiff dependency
struct _Dual15 <: Real
    val::Float64
    der::Float64
end
Base.promote_rule(::Type{_Dual15}, ::Type{T}) where {T <: Real} = _Dual15
Base.convert(::Type{_Dual15}, x::Real) = _Dual15(Float64(x), 0.0)
Base.convert(::Type{_Dual15}, x::_Dual15) = x
Base.float(x::_Dual15) = x
Base.isfinite(x::_Dual15) = isfinite(x.val) && isfinite(x.der)
Base.isnan(x::_Dual15) = isnan(x.val) || isnan(x.der)
Base.isinf(x::_Dual15) = isinf(x.val)
Base.zero(::Type{_Dual15}) = _Dual15(0.0, 0.0)
Base.one(::Type{_Dual15}) = _Dual15(1.0, 0.0)
Base.:+(a::_Dual15, b::_Dual15) = _Dual15(a.val + b.val, a.der + b.der)
Base.:-(a::_Dual15, b::_Dual15) = _Dual15(a.val - b.val, a.der - b.der)
Base.:-(a::_Dual15) = _Dual15(-a.val, -a.der)
Base.:*(a::_Dual15, b::_Dual15) = _Dual15(a.val * b.val, a.der * b.val + a.val * b.der)
Base.:/(a::_Dual15, b::_Dual15) = _Dual15(a.val / b.val, (a.der * b.val - a.val * b.der) / (b.val * b.val))
Base.inv(a::_Dual15) = _Dual15(inv(a.val), -a.der / (a.val * a.val))
Base.sqrt(a::_Dual15) = (s = sqrt(a.val); _Dual15(s, a.der / (2.0 * s)))
Base.exp(a::_Dual15) = (e = exp(a.val); _Dual15(e, e * a.der))
Base.expm1(a::_Dual15) = _Dual15(expm1(a.val), exp(a.val) * a.der)
Base.log(a::_Dual15) = _Dual15(log(a.val), a.der / a.val)
Base.log1p(a::_Dual15) = _Dual15(log1p(a.val), a.der / (1.0 + a.val))
Base.abs(a::_Dual15) = a.val < 0.0 ? -a : a
Base.:<(a::_Dual15, b::_Dual15) = a.val < b.val
Base.:<=(a::_Dual15, b::_Dual15) = a.val <= b.val
Base.:(==)(a::_Dual15, b::_Dual15) = a.val == b.val && a.der == b.der
Base.:^(a::_Dual15, b::Real) = _Dual15(a.val^b, b * a.val^(b - 1) * a.der)
Sellke._primal_f64(x::_Dual15) = x.val

@testset "Review v15 Regressions" begin
    @testset "R15-H1/L16/M24/M10: Laplace Frailty AD, DegreePGF, LocationScale, Truncated" begin
        f_ig = InverseGaussianFrailty(0.5; mean_a = 1.0)
        # AD at H = 1.0 (formerly threw InexactError)
        d1 = survival_laplace(f_ig, _Dual15(1.0, 1.0))
        @test isfinite(d1.val) && isfinite(d1.der)
        @test isapprox(d1.der, survival_laplace_deriv(f_ig, 1.0); rtol = 1e-10)
        # AD at H = 0.0 (formerly returned 0 derivative due to Hf == 0 short-circuit)
        d0 = survival_laplace(f_ig, _Dual15(0.0, 1.0))
        @test isapprox(d0.val, 1.0; atol = 1e-12)
        @test isapprox(d0.der, -1.0; rtol = 1e-10)
        # 2nd derivative via AD of deriv at H = 0.0: E[A^2] = mean_a^2 + σ2 = 1.5
        dd0 = survival_laplace_deriv(f_ig, _Dual15(0.0, 1.0))
        @test isapprox(dd0.val, -1.0; rtol = 1e-10)
        @test isapprox(dd0.der, 1.5; rtol = 1e-10)

        # R15-L16: DegreePGF cancellation-free evaluation at tiny p and H
        pg = DegreePGF(Geometric(1e-20))
        @test isapprox(survival_laplace(pg, 1e-20), 0.5; rtol = 1e-10)
        @test isfinite(survival_laplace_deriv(pg, 1e-20))

        # R15-M24: dwell_laplace on LocationScale discrete distribution
        ls_d = 0.5 * Binomial(10, 0.5)
        @test isapprox(dwell_laplace(ls_d, 1e-9), 1.0; rtol = 1e-6)
        @test isapprox(dwell_laplace(0.5 + Poisson(3.0), 0.2), exp(-0.2 * 0.5) * exp(3.0 * (exp(-0.2) - 1.0)); rtol = 1e-10)

        # R15-M10: branching_extinction_prob on truncated distribution
        q_ext = branching_extinction_prob(truncated(Gamma(2.0, 1.0), 0.0, 5.0), 1.0)
        @test 0.0 < q_ext < 1.0
    end

    @testset "R15-H2/H3/H9/L34/L35: Suppressed Inf Exits, Infinite Horizon LL, Surrogate Zero Pruning" begin
        # R15-H2 & R15-L34: Dirac(Inf) exit suppressed in converters and CTMC oracle
        rn_inf = @sellke_network begin
            β / N, S + I --> 2I
            ~ Dirac(Inf), I --> R
        end
        prob_inf = SellkeProblem(rn_inf, [:S => 4, :I => 1, :R => 0], (0.0, Inf), [:β => 0.5, :N => 5.0]; seed = 1501)
        op_inf = ODEProblem(prob_inf; approximate = :markov_surrogate)
        du_inf = zeros(3)
        op_inf.f(du_inf, [4.0, 1.0, 0.0], op_inf.p, 0.0)
        @test du_inf[3] == 0.0  # R must not receive flux from suppressed Dirac(Inf) exit

        # R15-H3: loglikelihood_sellke_path finite on infinite horizon with permanent occupants
        sol_inf = solve(prob_inf, SellkeIndividual(); save_events = true)
        @test sol_inf.retcode === SciMLBase.ReturnCode.Success
        ll_inf = loglikelihood_sellke_path(sol_inf)
        @test isfinite(ll_inf)

        rn_exp_inf = @sellke_network begin
            β / N, S + I --> 2I
            ~ Exponential(1 / γ), I --> R
        end
        prob_e0 = SellkeProblem(rn_exp_inf, [:S => 4, :I => 1, :R => 0], (0.0, Inf), [:β => 0.5, :γ => 0.0, :N => 5.0]; seed = 1502)
        sol_e0 = solve(prob_e0, SellkeIndividual(); save_events = true)
        @test isfinite(loglikelihood_sellke_path(sol_e0))

        # R15-H9: @branch with one infinite-mean arm is NOT zero-pruned in Pass 2
        rn_br_inf = @sellke_network begin
            @parameters β γ δ p_rec N
            β / N, S + I --> 2I
            @branch I begin
                p_rec,     ~ Exponential(1 / γ), I --> R
                1 - p_rec, ~ Exponential(1 / δ), I --> D
            end
        end
        prob_br_inf = SellkeProblem(rn_br_inf, [:S => 10, :I => 20, :R => 0, :D => 0], (0.0, 50.0),
                                    [:β => 0.0, :γ => 0.5, :δ => 0.0, :p_rec => 0.5, :N => 30.0]; seed = 1503)
        sol_br_inf = solve(prob_br_inf, SellkeIndividual())
        @test sol_br_inf[:R][end] > 0  # finite recovery arm must remain active!
        @test sol_br_inf[:D][end] == 0

        # R15-L35: literal Dirac(0.0) compiles cleanly without boundary feasibility error
        rn_d0 = @sellke_network begin
            β / N, S + I --> E + I
            ~ Dirac(0.0), E --> I
            γ, I --> R
        end
        prob_d0 = SellkeProblem(rn_d0, [:S => 10, :E => 0, :I => 2, :R => 0], (0.0, 10.0),
                                [:β => 0.5, :γ => 0.2, :N => 12.0]; seed = 1504)
        sol_d0 = solve(prob_d0, SellkeIndividual())
        @test sol_d0[:E][end] == 0
    end

    @testset "R15-H4: Driven [infectivity] & @infectivity Across Engines" begin
        rn_drv_inf = @sellke_network begin
            @species I(t) [infectivity = Dirac(3.0)]
            β / N, S + I --> 2I
            γ * K / (K + I), I --> R
        end
        prob_di = SellkeProblem(rn_drv_inf, [:S => 100, :I => 10, :R => 0], (0.0, 2.0),
                                [:β => 0.5, :γ => 0.2, :K => 20.0, :N => 110.0]; seed = 1505)
        @test_throws ArgumentError solve(prob_di, SellkeOrderStat())
        sol_di_ind = solve(prob_di, SellkeIndividual())
        sol_di_hyb = solve(prob_di, SellkeHybrid())
        sol_di_dis = solve(prob_di, SellkeDiscrete(dt = 0.2))
        @test sol_di_ind.retcode === SciMLBase.ReturnCode.Success
        @test sol_di_hyb.retcode === SciMLBase.ReturnCode.Success
        @test sol_di_dis.retcode === SciMLBase.ReturnCode.Success

        # Compare driven infectivity Dirac(3.0) with β = 0.2 against neutral Dirac(1.0) with β = 0.6 (must match pathwise!)
        rn_drv_neut = @sellke_network begin
            @species I(t) [infectivity = Dirac(1.0)]
            β / N, S + I --> 2I
            γ * K / (K + I), I --> R
        end
        p1 = SellkeProblem(rn_drv_inf, [:S => 40, :I => 5, :R => 0], (0.0, 10.0),
                           [:β => 0.2, :γ => 0.1, :K => 50.0, :N => 45.0]; seed = 1506)
        p2 = SellkeProblem(rn_drv_neut, [:S => 40, :I => 5, :R => 0], (0.0, 10.0),
                           [:β => 0.6, :γ => 0.1, :K => 50.0, :N => 45.0]; seed = 1506)
        @test solve(p1, SellkeIndividual())[:S][end] == solve(p2, SellkeIndividual())[:S][end]
        @test solve(p1, SellkeHybrid())[:S][end] == solve(p2, SellkeHybrid())[:S][end]
        @test solve(p1, SellkeDiscrete(dt = 0.5))[:S][end] == solve(p2, SellkeDiscrete(dt = 0.5))[:S][end]
    end

    @testset "R15-H5/H6/H7/M1-M4/M11/M23-M28/L12-L15: Distributions & Age Densities" begin
        # R15-H5: Normal with -Inf lower bound is NOT absorbing
        @test Sellke._dist_has_finite_mass_strict(Normal(10.0, 1.0))

        # R15-H6: MixtureModel :equilibrium ages must not blow up to > 1e12
        dmix = MixtureModel([Exponential(1.0), Exponential(2.0)], [0.5, 0.5])
        ns = SellkeNoise(1507, 1)
        ages_mix = [Sellke._sample_euler_lotka_single(ns, dmix, 0.0, UInt64(i), 0) for i in 1:200]
        @test maximum(ages_mix) < 100.0

        # R15-H7: narrow AgeDensity works cleanly
        ad_narrow = AgeDensity(a -> (4.9 <= a <= 5.1) ? 5.0 : 0.0; max_age = 10.0)
        rn_ad = @sellke_network begin
            β / N, S + I --> 2I
            ~ Gamma(5.0, 2.0), I --> R
        end
        prob_ad = SellkeProblem(rn_ad, [:S => 10, :I => 10, :R => 0], (0.0, 20.0),
                                [:β => 0.0, :N => 20.0]; initial_condition = ad_narrow, seed = 1508)
        @test solve(prob_ad, SellkeIndividual()).retcode === SciMLBase.ReturnCode.Success

        # R15-M1/M27: Geometric(1e-17) and long Geometric(1/14401)
        a_geo = Sellke._sample_euler_lotka_single(SellkeNoise(1, 1), Geometric(1 / 14401), 0.0, UInt64(1), 0)
        @test isfinite(a_geo) && a_geo >= 0.0
        sr_big = surrogate_rates_competing([Poisson(3.0), Dirac(1e20)])
        @test isapprox(sr_big.probs[1], 1.0; atol = 1e-6)

        # R15-M2: :equilibrium on @branch with Dirac(0.0) arm
        rn_b0 = @sellke_network begin
            β / N, S + I --> 2I
            @branch I begin
                0.3, ~ Dirac(0.0), I --> R
                0.7, ~ Exponential(2.0), I --> H
            end
        end
        prob_b0 = SellkeProblem(rn_b0, [:S => 5, :I => 5, :R => 0, :H => 0], (0.0, 10.0),
                                [:β => 0.0, :N => 10.0]; initial_condition = :equilibrium, seed = 1509)
        @test solve(prob_b0, SellkeIndividual()).retcode === SciMLBase.ReturnCode.Success

        # R15-M4: with_sellke rejects (:I => nothing) on I --> R
        rn_sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        @test_throws ArgumentError with_sellke(rn_sir; exits = [(:I => nothing) => Gamma(2.0, 1.0)])

        # R15-M11: lower-truncated Gamma has finite mean and works in final_size & :equilibrium
        d_lt = truncated(Gamma(2.0, 1.0); lower = 1.0)
        @test isfinite(Sellke._dist_mean_safe(d_lt)) && Sellke._dist_mean_safe(d_lt) > 1.0
        rn_lt = with_sellke(rn_sir; exits = [(:I => :R) => d_lt])
        prob_lt = SellkeProblem(rn_lt, [:S => 20, :I => 2, :R => 0], (0.0, 50.0),
                                [:β => 0.5, :γ => 0.3, :N => 22.0]; initial_condition = :equilibrium, seed = 1510)
        @test solve(prob_lt, SellkeIndividual()).retcode === SciMLBase.ReturnCode.Success

        # R15-M23: deep-tail residual sampling for bounded truncated Gamma does not stick to cap 60.0
        r_deep = carry_conditional_residual(Gamma(20.0, 1.0), truncated(Gamma(2.0, 0.5), 0.0, 60.0), 25.0, 30.0)
        @test 25.0 < r_deep < 40.0

        # R15-M24/M25/M26/L14/L15: LocationScale, Truncated{Discrete}, Censored, Inf competing, Pareto
        @test isapprox(surrogate_rates_competing([0.5 + Poisson(3.0), Dirac(10.0)]).probs[1], 0.9989; atol = 2e-3)
        @test isapprox(surrogate_rates_competing([truncated(Poisson(1.0), 1, Inf), Dirac(10.0)]).mean_min, 1.582; atol = 2e-3)
        @test isapprox(surrogate_rates_competing([censored(Exponential(5.0); upper = 2.0), Exponential(10.0)]).probs[1], 0.850; atol = 5e-3)
        @test isinf(surrogate_rates_competing([Dirac(Inf), DiscreteNonParametric([1.0, Inf], [0.5, 0.5])]).mean_min)
        @test isapprox(Sellke._integrate_exp_surv(Pareto(1.0, 1.0), 1e-6), 14.238; rtol = 2e-2)

        # R15-L12: tiny support Uniform(0.0, 1e-14) under :equilibrium
        a_tiny = Sellke._sample_euler_lotka_single(SellkeNoise(1, 1), Uniform(0.0, 1e-14), 0.0, UInt64(1), 0)
        @test 0.0 <= a_tiny <= 1e-14

        # R15-M28: time-dependent dwell not failing at t=0 when tspan starts at 10.0
        ps_td = PassageSpec((p, t) -> Gamma(2.0, 0.1 * t); time_dependent = true)
        rn_td = with_sellke(rn_sir; exits = [(:I => :R) => ps_td])
        prob_td = SellkeProblem(rn_td, [:S => 5, :I => 2, :R => 0], (10.0, 50.0), [:β => 0.2, :γ => 0.2, :N => 7.0]; seed = 1511)
        @test solve(prob_td, SellkeIndividual()).retcode === SciMLBase.ReturnCode.Success
    end

    @testset "R15-H8/M20/M21/M29/M30/H19: FinalSize, RTC, Coupling & Tx Tree" begin
        # R15-H8: beta_interval works with @parameters defaults and stratify split_params
        rn_bi = @sellke_network begin
            @parameters γ = 0.2
            β / N, S + I --> 2I
            ~ Gamma(2.0, 1 / (2 * γ)), I --> R
        end
        iv_bi = beta_interval(rn_bi, [:S => 10, :I => 2, :R => 0], [:β => 0.5, :N => 12.0], 5, SellkeNoise(1512, 1))
        @test isfinite(iv_bi.lo) && isfinite(iv_bi.hi)

        # R15-M29: final_size terminates on closed post-recovery cycle R1 <--> R2
        rn_cyc = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R1
            a, R1 --> R2
            b, R2 --> R1
        end
        fs_cyc = final_size(rn_cyc, [:S => 20, :I => 2, :R1 => 0, :R2 => 0],
                            [:β => 0.5, :γ => 0.2, :a => 1.0, :b => 1.0, :N => 22.0]; noise = SellkeNoise(1513, 1))
        @test 0 <= fs_cyc.final_size[:S] <= 20

        # R15-M20: simulate_rtc and final_size reject embedded @interventions
        rn_iv = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
            @interventions begin
                ld = scale_param(:β, 0.5; during = (5.0, 20.0))
            end
        end
        @test_throws ArgumentError simulate_rtc(rn_iv, [:S => 10, :I => 2, :R => 0], (0.0, 20.0), [:β => 0.5, :γ => 0.2, :N => 12.0])
        @test_throws ArgumentError final_size(rn_iv, [:S => 10, :I => 2, :R => 0], [:β => 0.5, :γ => 0.2, :N => 12.0])

        # R15-M21: coupling preserved between β = 1e-12 and β = 0.0
        rn_sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        p_eps = SellkeProblem(rn_sir, [:S => 50, :I => 5, :R => 0], (0.0, 30.0), [:β => 1e-12, :γ => 0.2, :N => 55.0]; seed = 1514)
        p_zer = SellkeProblem(rn_sir, [:S => 50, :I => 5, :R => 0], (0.0, 30.0), [:β => 0.0, :γ => 0.2, :N => 55.0]; seed = 1514)
        s_eps = solve(p_eps, SellkeIndividual(); save_events = true)
        s_zer = solve(p_zer, SellkeIndividual(); save_events = true)
        @test s_eps.events.times == s_zer.events.times

        # R15-H19 & R15-M30: transmission tree with driven donor and spontaneous imports
        rn_drv_tx = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            τ, I + T --> R + T
        end
        prob_dtx = SellkeProblem(rn_drv_tx, [:S => 30, :I => 3, :R => 0, :T => 5], (0.0, 30.0),
                                 [:β => 0.6, :γ => 0.2, :τ => 0.0, :N => 33.0]; seed = 1515)
        sol_dtx = solve(prob_dtx, SellkeIndividual(); save_transmission_tree = true)
        @test length(sol_dtx.transmission_tree) >= 3

        rn_imp = @reaction_network begin
            β / N, S + I --> 2I
            ε, S --> I
            γ, I --> R
        end
        prob_imp = SellkeProblem(rn_imp, [:S => 30, :I => 0, :R => 0], (0.0, 30.0),
                                 [:β => 0.5, :ε => 0.1, :γ => 0.2, :N => 30.0]; seed = 1516)
        sol_imp = solve(prob_imp, SellkeIndividual(); save_transmission_tree = true)
        @test length(sol_imp.transmission_tree) > 0
    end

    @testset "R15-H10/H11/M34/L20: Volterra FLLN/FCLT Limits" begin
        rn_sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        # R15-L20: infinite tspan returns false
        @test !can_convert_volterra(SellkeProblem(rn_sir, [:S => 90, :I => 10, :R => 0], (0.0, Inf), [:β => 0.4, :γ => 0.2, :N => 100.0]))

        # R15-H10: compartment made autonomous by zero-pruning gets Volterra kernel
        rn_p2 = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            τ, I + T --> R + T
        end
        prob_p2 = SellkeProblem(rn_p2, [:S => 90, :I => 10, :R => 0, :T => 5], (0.0, 10.0),
                                [:β => 0.4, :γ => 0.2, :τ => 0.0, :N => 100.0])
        vf_p2 = to_volterra_flln(prob_p2; dt = 0.2)
        @test vf_p2.u[end][3] > 5.0

        # R15-H11: permanent compartment with @infectivity kernel retains time-varying infectivity
        rn_ik_perm = @sellke_network begin
            @infectivity I(a) = exp(-0.5 * a)
            β / N, S + I --> 2I
        end
        prob_ikp = SellkeProblem(rn_ik_perm, [:S => 90, :I => 10], (0.0, 10.0), [:β => 0.4, :N => 100.0])
        vf_ikp = to_volterra_flln(prob_ikp; dt = 0.2)
        @test vf_ikp.u[end][1] > 40.0  # infectivity decays -> far fewer infections than constant k(a)=1

        # R15-M34: stiff driven exit ν*dt > 2 does not blow up in FCLT
        rn_stiff = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            ν, S --> V
        end
        prob_st = SellkeProblem(rn_stiff, [:S => 1000, :I => 10, :R => 0, :V => 0], (0.0, 20.0),
                                [:β => 0.5, :γ => 0.2, :ν => 10.0, :N => 1010.0])
        fclt_st = to_volterra_fclt(prob_st; dt = 0.25, n_paths = 50, seed = 1517)
        @test all(isfinite, fclt_st.sd[:S]) && fclt_st.sd[:S][end] < 1.0
    end

    @testset "R15-H12-H15/H17/H18/M8/M18/M41/L8/L9: Hybrid, Flows & Retrospective" begin
        # R15-H14: DOPRI5 step cap does not skip narrow time window
        rn_win = @reaction_network begin
            ifelse((t >= 32.0) & (t < 42.0), 1.0, 0.0), S + I --> R + I
        end
        prob_win = SellkeProblem(rn_win, [:S => 50, :I => 1, :R => 0], (0.0, 100.0), Pair{Symbol, Float64}[]; seed = 1518)
        sol_win = solve(prob_win, SellkeHybrid(CalendarTimeInversion()))
        @test sol_win[:R][end] > 40

        # R15-M41: CHVInversion accurate & origin-invariant at large calendar origin t0 = 738000
        rn_chv0 = @reaction_network begin
            ifelse(t < 0.5, 1.0, 2.0), S + I --> R + I
        end
        rn_chv1 = @reaction_network begin
            ifelse(t < 738000.5, 1.0, 2.0), S + I --> R + I
        end
        prob_chv0 = SellkeProblem(rn_chv0, [:S => 1, :I => 1, :R => 0], (0.0, 5.0), Pair{Symbol, Float64}[]; seed = 1519)
        prob_chv1 = SellkeProblem(rn_chv1, [:S => 1, :I => 1, :R => 0], (738000.0, 738005.0), Pair{Symbol, Float64}[]; seed = 1519)
        sol_chv0 = solve(prob_chv0, SellkeHybrid(CHVInversion()); save_events = true)
        sol_chv1 = solve(prob_chv1, SellkeHybrid(CHVInversion()); save_events = true)
        @test sol_chv0.retcode === SciMLBase.ReturnCode.Success && sol_chv1.retcode === SciMLBase.ReturnCode.Success
        @test isapprox(sol_chv1.events.times[1] - 738000.0, sol_chv0.events.times[1]; atol = 1e-6)

        # R15-H15: @flow on non-driven reaction is rejected cleanly
        rn_bad_flow = @sellke_network begin
            @flow f(t) = 0.5 => -0.1 * f
            ρ * f, A --> A + L
            γ, A --> R
        end
        prob_bf = SellkeProblem(rn_bad_flow, [:A => 5, :L => 0, :R => 0], (0.0, 5.0), [:ρ => 1.0, :γ => 0.2])
        @test_throws ArgumentError solve(prob_bf, SellkeHybrid())

        # R15-H13: DOPRI5 trial step driving @flow temporarily negative does not throw DomainError
        rn_neg_trial = @sellke_network begin
            @flow V(t) = 1.0 => -20.0 * V
            β * V, S --> I
            γ, I --> R
        end
        prob_nt = SellkeProblem(rn_neg_trial, [:S => 10, :I => 0, :R => 0], (0.0, 5.0), [:β => 0.5, :γ => 0.2]; seed = 1520)
        @test solve(prob_nt, SellkeHybrid()).retcode === SciMLBase.ReturnCode.Success

        # R15-M18: reactivated clock carried from reactivation time, not t=0
        rn_re = @sellke_network begin
            β / N, S + I --> 2I
            ~ Dirac(1 / γ), I --> R
        end
        ivs_re = [
            ScheduledIntervention(10.0, [:γ => 0.2]; carry_autonomous = true),
            ScheduledIntervention(12.0, [:γ => 0.25]; carry_autonomous = true),
        ]
        prob_re = SellkeProblem(rn_re, [:S => 0, :I => 1, :R => 0], (0.0, 20.0),
                                [:β => 0.0, :γ => 0.0, :N => 1.0]; interventions = ivs_re, seed = 1521)
        sol_re = solve(prob_re, SellkeHybrid(); save_events = true)
        @test length(sol_re.events.times) == 1
        @test isapprox(sol_re.events.times[1], 14.0; atol = 1e-6)

        # R15-L8: unrelated β intervention does not redraw chronic ~ Dist(t) occupant
        rn_chr = @sellke_network begin
            β / N, S + I --> 2I
            (~ Dirac(t < 5.0 ? Inf : 3.0), mean_rate = 1.0), I --> R
        end
        prob_chr = SellkeProblem(rn_chr, [:S => 0, :I => 2, :R => 0], (0.0, 20.0),
                                 [:β => 0.1, :N => 2.0];
                                 interventions = [ScheduledIntervention(10.0, [:β => 0.2]; carry_autonomous = true)],
                                 seed = 1522)
        sol_chr = solve(prob_chr, SellkeHybrid())
        @test sol_chr[:I][end] == 2 && sol_chr[:R][end] == 0

        # R15-H18: retrospective_counterfactual checks (a) at-t_int non-carry, (b) markov pre-shift guard, (c) @infectivity save_events guard
        rn_rc = @sellke_network begin
            β / N, S + I --> 2I
            ~ Dirac(1 / γ), I --> R
        end
        prob_rc = SellkeProblem(rn_rc, [:S => 0, :I => 2, :R => 0], (0.0, 20.0), [:β => 0.0, :γ => 0.1, :N => 2.0]; seed = 1523)
        sol_rc = solve(prob_rc, SellkeIndividual(); save_events = true)
        rc_res = retrospective_counterfactual(prob_rc, sol_rc, 5.0,
                                              [ScheduledIntervention(5.0, [:γ => 1.0]; carry_autonomous = false)],
                                              s -> Float64(s[:R][end]); n_replicates = 5, seed = 1524)
        @test rc_res.counterfactual.mean_alt == 2.0  # founders exit at t=10 under baseline γ=0.1, not t=6!

        rn_mk = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_mk_pre = SellkeProblem(rn_mk, [:S => 10, :I => 5, :R => 0], (0.0, 20.0),
                                    [:β => 0.2, :γ => 0.05, :N => 15.0];
                                    interventions = [ScheduledIntervention(2.0, [:γ => 0.2]; carry_autonomous = false)],
                                    seed = 1525)
        sol_mk_pre = solve(prob_mk_pre, SellkeHybrid(); save_events = true)
        if sol_mk_pre(5.0)[2] > 0
            @test_throws ArgumentError retrospective_counterfactual(prob_mk_pre, sol_mk_pre, 5.0, nothing, s -> Float64(s[:R][end]); n_replicates = 5)
        end

        rn_ik_exp = @sellke_network begin
            @infectivity I(a) = exp(-0.5 * a)
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_ike = SellkeProblem(rn_ik_exp, [:S => 20, :I => 5, :R => 0], (0.0, 20.0), [:β => 0.4, :γ => 0.2, :N => 25.0]; seed = 1526)
        sol_ike_noev = solve(prob_ike, SellkeHybrid(); save_events = false)
        @test_throws ArgumentError retrospective_counterfactual(prob_ike, sol_ike_noev, 2.0, nothing, s -> Float64(s[:R][end]); n_replicates = 5)
    end

    @testset "R15-H16/M12-M17/L1-L4: Discrete Engine Fixes" begin
        # R15-M12: large calendar origin parity
        rn_cal = @sellke_network begin
            p_c, S + I --> 2I
            ~ Dirac(0.05), I --> R
        end
        s0_cal = solve(SellkeProblem(rn_cal, [:S => 1, :I => 1, :R => 0], (0.0, 0.25), [:p_c => 1.0]),
                       SellkeDiscrete(dt = 0.05, hazard_mode = :probability))[:I]
        s1_cal = solve(SellkeProblem(rn_cal, [:S => 1, :I => 1, :R => 0], (737791.0, 737791.25), [:p_c => 1.0]),
                       SellkeDiscrete(dt = 0.05, hazard_mode = :probability))[:I]
        @test s0_cal == s1_cal

        # R15-M13: zero-duration exits drained at end of step
        rn_z0 = @sellke_network begin
            β, S + I --> E + I
            ~ Dirac(0.0), E --> I
        end
        sol_z0 = solve(SellkeProblem(rn_z0, [:S => 1, :E => 0, :I => 1], (0.0, 1.0), [:β => 1.0]),
                       SellkeDiscrete(dt = 1.0, hazard_mode = :probability))
        @test sol_z0[:E][end] == 0 && sol_z0[:I][end] == 2

        # R15-M14: shortened final step consistency (no impossible [0,2,0] state in :probability; ~Exponential parity in :exp_survival)
        rn_sf = @reaction_network begin
            p, S + I --> 2I
            q, I --> R
        end
        prob_sf = SellkeProblem(rn_sf, [:S => 1, :I => 1, :R => 0], (0.0, 0.5), [:p => 1.0, :q => 1.0])
        sol_sf = solve(prob_sf, SellkeDiscrete(dt = 1.0, hazard_mode = :probability))
        sol_sf_cb = solve(DiscreteProblem(prob_sf; dt = 1.0, hazard_mode = :probability), SellkeChainBinomial())
        @test sol_sf.u[end] == [1, 1, 0] && sol_sf_cb.u[end] == [1, 1, 0]
        rn_sf_exp = @sellke_network begin
            β, S + I --> 2I
            ~ Exponential(0.01), I --> R
        end
        sol_sf_exp = solve(SellkeProblem(rn_sf_exp, [:S => 1, :I => 1, :R => 0], (0.0, 0.5), [:β => 100.0]; seed = 1527),
                           SellkeDiscrete(dt = 1.0, hazard_mode = :exp_survival))
        @test sol_sf_exp[:R][end] == 1

        # R15-M15: saveat tolerance at step time
        rn_sv = @sellke_network begin
            ~ Dirac(0.3), I --> R
        end
        sol_sv = solve(SellkeProblem(rn_sv, [:I => 10, :R => 0], (0.0, 0.5), Pair{Symbol, Float64}[]),
                       SellkeDiscrete(dt = 0.1); saveat = 0.1)
        idx_03 = findfirst(t -> isapprox(t, 0.3; atol = 1e-12), sol_sv.t)
        @test sol_sv[:I][idx_03] == 0

        # R15-M16: empty source in :probability mode does not throw DomainError(NaN)
        rn_emp = @reaction_network begin
            p / (S + I), S + I --> 2I
            g, I --> ∅
        end
        sol_emp = solve(SellkeProblem(rn_emp, [:S => 0, :I => 1], (0.0, 5.0), [:p => 0.9, :g => 1.0]),
                        SellkeDiscrete(dt = 1.0, hazard_mode = :probability))
        @test sol_emp.retcode === SciMLBase.ReturnCode.Success

        # R15-H16: multi-donor linear sum in :probability mode
        rn_md = @reaction_network begin
            @species S(t) A(t) I(t) R(t)
            p * (A + I), S --> I
            q, I --> R
        end
        sol_md = solve(SellkeProblem(rn_md, [:S => 10, :A => 1, :I => 1, :R => 0], (0.0, 5.0), [:p => 0.8, :q => 0.5]; seed = 1527),
                       SellkeDiscrete(dt = 1.0, hazard_mode = :probability))
        @test sol_md.retcode === SciMLBase.ReturnCode.Success && sol_md[:S][end] < 10

        # R15-M17: household p=1 with zero-infectivity case does not get NaN
        rn_hh0 = @sellke_network begin
            @species I1(t) [infectivity = Dirac(0.0)]
            β, S + I1 --> 2I1
            β, S + I2 --> 2I2
            ~ Dirac(1.0), I1 --> R
        end
        prob_hh0 = SellkeProblem(rn_hh0, [:S => 2, :I1 => 1, :I2 => 1, :R => 0], (0.0, 20.0), [:β => 1.0]; seed = 1528)
        sol_hh0 = solve(prob_hh0, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability, initial_infected = [1, 3],
                                                 contact = Households([2, 2]; β_global = 1.0, β_local = 1.0, freq_dep_local = false)))
        @test sol_hh0[:S][end] == 0

        # R15-L1: well-mixed SellkeDiscrete terminates on (0, Inf) with immune susceptibles
        rn_imm = @sellke_network begin
            @species S(t) [susceptibility = Dirac(0.0)]
            β / N, S + I --> 2I
            γ, I --> R
        end
        sol_imm = solve(SellkeProblem(rn_imm, [:S => 5, :I => 2, :R => 0], (0.0, Inf), [:β => 0.5, :γ => 0.5, :N => 7.0]; seed = 1529),
                        SellkeDiscrete(dt = 1.0))
        @test sol_imm.retcode === SciMLBase.ReturnCode.Success && sol_imm[:I][end] == 0
    end

    @testset "R15-H20/H21/M47/M48/L33/L36-L40: DSL, Metadata, Stratify, Interventions" begin
        # R15-M47: ordinary Catalyst metadata works in @sellke_network
        rn_meta = @sellke_network begin
            @parameters β [description = "transmission rate"] γ N
            β / N, S + I --> 2I
            γ, I --> R
        end
        @test length(Catalyst.reactions(rn_meta)) == 2

        # R15-M48: undeclared `gamma` inside ~ Dist is treated as model parameter, not SpecialFunctions.gamma
        rn_gam_p = @sellke_network begin
            β / N, S + I --> 2I
            ~ Exponential(1 / gamma), I --> R
        end
        prob_gp = SellkeProblem(rn_gam_p, [:S => 0, :I => 50, :R => 0], (0.0, 2.0), [:β => 0.0, :gamma => 2.0, :N => 50.0]; seed = 1530)
        @test solve(prob_gp, SellkeIndividual())[:R][end] > 35

        # R15-L33: bounds inside @parameters begin ... end
        rn_bnd = @sellke_network begin
            @parameters begin
                β = 0.5, [bounds = (0.0, 1.0)]
                γ = 0.2
                N = 100.0
            end
            β / N, S + I --> 2I
            γ, I --> R
        end
        @test_throws DomainError SellkeProblem(rn_bnd, [:S => 90, :I => 10, :R => 0], (0.0, 10.0), [:β => 5.0])

        # R15-L36: typed @parameters γ::Float64 does not double-declare
        rn_typed = @sellke_network begin
            @parameters β::Float64 γ::Float64 N::Float64
            β / N, S + I --> 2I
            ~ Exponential(1 / γ), I --> R
        end
        @test length(Catalyst.parameters(rn_typed)) == 3

        # R15-H20: stratify works with @parameters default
        base_def = @reaction_network begin
            @parameters γ = 0.2
            β / N, S + I --> 2I
            γ, I --> R
        end
        st_def = stratify(base_def, :age => [:child, :adult])
        @test length(Catalyst.species(st_def)) == 6

        # R15-H21: stratify rejects ambiguous non-linear rate donors and higher-order catalysts under K > 1
        rn_nl = @reaction_network begin
            β * I / N + ε, S --> I
            γ, I --> R
        end
        @test_throws ArgumentError stratify(rn_nl, :age => [:a, :b])
        rn_2i = @reaction_network begin
            β, S + 2I --> 3I
            γ, I --> R
        end
        @test_throws ArgumentError stratify(rn_2i, :age => [:a, :b])

        # R15-L38: @interventions conflict_policy = pol variable escaping
        pol_var = :latest_wins
        prog_esc = @interventions conflict_policy = pol_var begin
            a1 = set_param(:β, 0.2; at = 5.0)
            a2 = set_param(:β, 0.3; at = 5.0)
        end
        @test prog_esc.conflict_policy === :latest_wins

        # R15-L39: sellke_extend rejects distinct parametric closures on same reaction
        rn_inc = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        rn_inc = ReactionSystem(Catalyst.reactions(rn_inc), Catalyst.get_iv(rn_inc),
                                Catalyst.unknowns(rn_inc), Catalyst.parameters(rn_inc); name = :sir_inc)
        rn_e1 = with_sellke(rn_inc; exits = [(:I => :R) => PassageSpec(p -> Gamma(2.0, 1 / p[:γ]))])
        rn_e2 = with_sellke(rn_inc; exits = [(:I => :R) => PassageSpec(p -> Weibull(2.0, 1 / p[:γ]))])
        @test_throws ErrorException sellke_extend(rn_e1, rn_e2)
    end

    @testset "R15-M5/M6/M7/M9/M22/M31-M46/L17-L32: Converters, Gradients, Inference, Waning, Rare Events" begin
        # R15-M5: Binomial and NegBin large-count log-PMF without cancellation
        @test isapprox(Sellke._logpmf_binomial(2^51, 2^52, 0.5), -18.250; atol = 0.02)
        @test isapprox(Sellke._logpmf_negbin_mean_disp(2^50, 1.5 * Float64(2^50), 16.0), -35.35; atol = 0.05)

        # R15-M7: weighted counts kept out of complex denominators like 2*(S+I+R)
        rn_den = @sellke_network begin
            @species I(t) [infectivity = Dirac(0.2)]
            β * I / (2 * (S + I + R)), S --> I
            γ, I --> R
        end
        prob_den = SellkeProblem(rn_den, [:S => 500, :I => 400, :R => 100], (0.0, 1.0), [:β => 1.0, :γ => 0.0])
        plan_den = Sellke._get_cached_driven_plan(prob_den.report, prob_den.exit_grouping)
        sps_den = prob_den.report.structural.adapted.species_names
        u_raw_den = Float64[s === :S ? 500.0 : (s === :I ? 400.0 : 100.0) for s in sps_den]
        u_eff_den = Float64[s === :S ? 500.0 : (s === :I ? 80.0 : 100.0) for s in sps_den]
        h_out = zeros(1); h_alt = zeros(1)
        Sellke._eval_driven_hazards_het!(h_out, h_alt, plan_den.driven_h_eval, plan_den.driven_het_base_eval,
                                         plan_den.het_rx_mode, u_raw_den, u_eff_den, 0.0)
        @test isapprox(h_out[1], 80.0 / 2000.0; rtol = 1e-12)

        # R15-M9: ODEProblem(allow_heterogeneity = true) denominator & @flow scaling
        rn_fh = @sellke_network begin
            @species I(t) [infectivity = Dirac(3.0)]
            @flow W(t) = 0.0 => -κ * W
            β * exp(-W) * I / N, S --> I
            γ, I --> R
        end
        prob_fh = SellkeProblem(rn_fh, [:S => 90, :I => 10, :R => 0], (0.0, 10.0),
                                [:β => 0.2, :γ => 0.1, :κ => 0.5, :N => 100.0])
        op_fh = ODEProblem(prob_fh; allow_heterogeneity = true)
        sps_fh = prob_fh.report.structural.adapted.species_names
        idx_S_fh = findfirst(==(:S), sps_fh)
        u_fh = vcat(Float64[s === :S ? 90.0 : (s === :I ? 10.0 : 0.0) for s in sps_fh], [0.0])
        du_fh = zeros(4)
        op_fh.f(du_fh, u_fh, op_fh.p, 0.0)
        @test isapprox(du_fh[idx_S_fh], -5.4; rtol = 1e-10)

        # R15-M22: SymbolicIndexingInterface.is_timeseries
        rn_sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_sir = SellkeProblem(rn_sir, [:S => 20, :I => 3, :R => 0], (0.0, 10.0), [:β => 0.4, :γ => 0.2, :N => 23.0]; seed = 1531)
        sol_sir = solve(prob_sir, SellkeIndividual())
        @test SymbolicIndexingInterface.is_timeseries(typeof(sol_sir)) === SymbolicIndexingInterface.Timeseries()
        @test length(SymbolicIndexingInterface.getsym(sol_sir, :I)(sol_sir)) == length(sol_sir.t)

        # R15-M43: 2-arg EnsembleProblem solve
        esol = solve(EnsembleProblem(prob_sir), SellkeIndividual(); trajectories = 4)
        @test length(esol) == 4

        # R15-M42/M44/M45: DiscreteProblem + SellkeChainBinomial distinct ensemble, seed, ConstantInterpolation
        dprob_sir = DiscreteProblem(prob_sir; dt = 1.0)
        esol_cb = solve(EnsembleProblem(dprob_sir), SellkeChainBinomial(), EnsembleSerial(); trajectories = 12)
        @test length(unique([s.u[end] for s in esol_cb.u])) > 1
        s_cb1 = solve(dprob_sir, SellkeChainBinomial(); seed = 42)
        s_cb2 = solve(dprob_sir, SellkeChainBinomial(); seed = 42)
        @test s_cb1.u == s_cb2.u
        @test s_cb1(0.5) == s_cb1.u[1]  # left-endpoint constant interpolation

        # R15-M46: approximate = :markov_surrogate works on Gamma(2,1) with 2I --> Q
        rn_2ig = @sellke_network begin
            β / N, S + I --> 2I
            ~ Gamma(2.0, 1.0), I --> R
            κ, 2I --> Q
        end
        prob_2ig = SellkeProblem(rn_2ig, [:S => 20, :I => 4, :R => 0, :Q => 0], (0.0, 10.0),
                                 [:β => 0.4, :κ => 0.05, :N => 24.0])
        @test ODEProblem(prob_2ig; approximate = :markov_surrogate) isa SciMLBase.ODEProblem

        # R15-L26/L27/L30/L31: convertible_types & Erlang overflow & Dirac(0) surrogate rejection
        rn_g2 = @sellke_network begin
            β / N, S + I --> 2I
            ~ Gamma(2.0, 1.0), I --> R
        end
        prob_g2 = SellkeProblem(rn_g2, [:S => 20, :I => 2, :R => 0], (0.0, 10.0), [:β => 0.4, :N => 22.0])
        ct_noapprox = convertible_types(prob_g2; include_approximate = false, include_unsupported = false)
        @test all(c -> c.status !== :approximate, ct_noapprox.candidates)
        @test Sellke._moment_matched_erlang(Uniform(4.999999999, 5.000000001); max_stages = 20).k == 20

        # R15-M31/M38: QMCSellkeNoise distinct classes & DeterministicSellkeNoise LANE_Q_IND
        q = QMCSellkeNoise(1; shift_seed = 7)
        @test draw_exp(q, Sellke.LANE_Q_IND, 1, 0, 2) != draw_exp(q, Sellke.LANE_Q_IND, 2, 0, 1)
        dh = DeterministicSellkeNoise(:harmonic, :stratified, 10, 0, [10])
        dm = DeterministicSellkeNoise(:median, :stratified, 10, 0, [10])
        @test draw_exp(dh, Sellke.LANE_Q_IND, 2, 0, 1) != draw_exp(dm, Sellke.LANE_Q_IND, 2, 0, 1)

        # R15-M35 & R15-L17: ctmc_absorption closed recurrent class & ball_final_size_exact Inf atom
        rn_rec = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            a, S --> P
            b, P --> S
        end
        prob_rec = SellkeProblem(rn_rec, [:S => 1, :I => 1, :R => 0, :P => 0], (0.0, 10.0),
                                 [:β => 1.0, :γ => 1.0, :a => 0.5, :b => 0.5, :N => 2.0])
        orc_rec = build_ctmc_oracle(prob_rec)
        abs_rec = ctmc_absorption(orc_rec)
        @test length(abs_rec.probs) == 1 && isapprox(abs_rec.probs[1], 3 / 11; atol = 1e-10)
        @test isapprox(ball_final_size_exact(1, 1, 1.0, 1.0, DiscreteNonParametric([log(2), Inf], [0.5, 0.5])), [0.25, 0.75]; atol = 1e-10)

        # R15-M32/M33/L21: score_function_gradient & coupled_fd_gradient(split)
        rn_uni = @sellke_network begin
            β / N, S + I --> 2I
            ~ Uniform(0.0, b), I --> R
        end
        prob_uni = SellkeProblem(rn_uni, [:S => 0, :I => 2, :R => 0], (0.0, 5.0), [:β => 0.0, :b => 2.0, :N => 2.0])
        @test_throws DomainError score_function_gradient(prob_uni, :b, s -> s.t[end]; n_replicates = 5)
        prob_z0b = SellkeProblem(rn_sir, [:S => 2, :I => 1, :R => 0], (0.0, 1.0), [:β => 0.0, :γ => 1.0, :N => 3.0])
        @test_throws DomainError coupled_fd_gradient(prob_z0b, :β, u -> Float64(2 - u[1]); h = 0.01, coupling = :split, n_replicates = 5)

        # R15-M36/L18/L19: CallableWaning time-unit invariance, max_sus, waning_flln R0 exact age
        w_sec = CallableWaning(a -> 1.0 - exp(-a / (180.0 * 86400.0)))
        @test waning_endemic_equilibrium(0.4 / 86400.0, Exponential(5.0 * 86400.0), w_sec).endemic
        @test CallableWaning(a -> 2.0; max_sus = 0.7)(1.0) == 0.7
        wf_r0 = waning_flln(0.0, Dirac(0.0), ExponentialWaning(1.0), (0.0, 1.0); S0 = 0.0, I0 = 0.0, R0_init = 1.0, dt = 0.5)
        @test isapprox(wf_r0.S_eff, [0.0, 1 - exp(-0.5), 1 - exp(-1.0)]; atol = 1e-12)

        # R15-M39: _auto_sobol_lanes includes :channel for entry model
        rn_ent = @reaction_network begin
            μ, ∅ --> I
            γ, I --> R
        end
        prob_ent = SellkeProblem(rn_ent, [:I => 0, :R => 0], (0.0, 5.0), [:μ => 1.0, :γ => 0.5])
        @test :channel in Sellke._auto_sobol_lanes(prob_ent)

        # R15-M37/M40/L23: inference with zero base param & bimodal mixture prior
        rn_vac0 = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            ν, S --> V
        end
        pv0 = SellkeProblem(rn_vac0, [:S => 10, :I => 2, :R => 0, :V => 0], (0.0, 5.0),
                            [:β => 0.4, :γ => 0.2, :ν => 0.0, :N => 12.0])
        res_es = ncp_elliptical_slice(pv0, [:ν => Uniform(0.0, 0.1)], s -> 0.0; n_samples = 4, burnin = 0, seed = 1532)
        @test size(res_es.samples) == (4, 1)
        bm_prior = MixtureModel([Uniform(0.1, 0.3), Uniform(0.7, 0.9)], [0.5, 0.5])
        @test isfinite(Distributions.logpdf(bm_prior, Sellke._prior_init_point(bm_prior)))

        # R15-M10/L24/L25: rare_events truncated dwell, infinite precursor rejection, naive_mc CI at p̂=1
        re_tr = rare_event_final_size(20, 1, 0.5, truncated(Gamma(2.0, 1.0), 0.0, 5.0), 5; n_samples = 50, seed = 1533)
        @test 0.0 <= re_tr.prob <= 1.0
        re_1 = rare_event_final_size(30, 5, 3.0, Exponential(1.0), 1; method = :naive_mc, n_samples = 50, seed = 1534)
        @test re_1.ci95[1] < 1.0
        rn_einf = @sellke_network begin
            β / N, S + I --> E + I
            ~ DiscreteNonParametric([1.0, Inf], [0.5, 0.5]), E --> I
            γ, I --> R
        end
        prob_einf = SellkeProblem(rn_einf, [:S => 1, :E => 1, :I => 0, :R => 0], (0.0, 10.0), [:β => 2.0, :γ => 1.0, :N => 2.0])
        @test_throws ArgumentError rare_event_final_size(prob_einf, 1; method = :rb_plain, n_samples = 20)

        # R15-L32: JumpProcesses solve(prob, SortingDirect(); seed=...) honors seed & stored saveat
        prob_jp = SellkeProblem(rn_sir, [:S => 30, :I => 3, :R => 0], (0.0, 20.0), [:β => 0.5, :γ => 0.2, :N => 33.0]; saveat = [0.0, 10.0, 20.0])
        sj1 = solve(prob_jp, SortingDirect(); seed = 101)
        sj2 = solve(prob_jp, SortingDirect(); seed = 102)
        @test sj1.t == [0.0, 10.0, 20.0]
        @test sj1.u != sj2.u || solve(prob_jp, SortingDirect(); seed = 103).u != sj1.u
    end
end
