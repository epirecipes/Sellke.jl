using Test
using Sellke
using Catalyst
using Distributions
using SciMLBase
using Statistics

@testset "Review v11 Regressions" begin

    @testset "R11-C1: Mixed :combined group preserves [infectivity] heterogeneity" begin
        rn_mix = @sellke_network begin
            @parameters β γ δ N
            @species S(t) I(t) [infectivity = Dirac(5.0)] R(t) V(t)
            β / N, S + I --> 2I
            δ,     S --> V
            γ,     I --> R
        end
        u0 = [:S => 50, :I => 2, :R => 0, :V => 0]
        p = [:β => 0.5, :γ => 0.2, :δ => 0.01, :N => 52.0]
        prob_hi = SellkeProblem(rn_mix, u0, (0.0, 50.0), p)

        rn_base = @sellke_network begin
            @parameters β γ δ N
            @species S(t) I(t) [infectivity = Dirac(1.0)] R(t) V(t)
            β / N, S + I --> 2I
            δ,     S --> V
            γ,     I --> R
        end
        prob_lo = SellkeProblem(rn_base, u0, (0.0, 50.0), p)

        for alg in (SellkeIndividual(), SellkeOrderStat(), SellkeHybrid(), SellkeDiscrete(dt = 0.25))
            mean_hi = mean(solve(prob_hi, alg; seed = 10, replicate = r)[:R][end] for r in 1:25)
            mean_lo = mean(solve(prob_lo, alg; seed = 10, replicate = r)[:R][end] for r in 1:25)
            # With 5x infectivity (R0 = 12.5 vs 2.5), final R must be markedly higher
            @test mean_hi > mean_lo + 10.0
        end
    end

    @testset "R11-H1: DeterministicSellkeNoise Weyl coordinates & secondary LANE_Q_IND" begin
        dn = DeterministicSellkeNoise(; threshold_mode = :harmonic, dwell_mode = :stratified, n_sus = 20)
        # Canonical single-stage dwell still uses exact base-2 van der Corput
        @test [draw_uniform(dn, LANE_DWELL, i, 0, 1) for i in 1:8] ==
              [van_der_corput(i, 2) for i in 1:8]

        # Non-primary lanes (e.g. LANE_BRANCH, LANE_HET_SUS, competing dwell sub=1) must NOT collapse
        # to a monotone arc for small N (e.g., N = 12): range must span > 0.7 and be non-monotone
        for (lane, sub, stg) in ((LANE_BRANCH, 0, 1), (LANE_HET_SUS, 0, 1), (LANE_DWELL, 1, 1))
            us = [draw_uniform(dn, lane, i, sub, stg) for i in 1:12]
            @test all(u -> 0.0 < u < 1.0, us)
            @test (maximum(us) - minimum(us)) > 0.7
            @test !issorted(us)
        end

        # Multi-class LANE_Q_IND must not collide across classes c=1,2,3 (entity_id = c, step = ag)
        dn_mc = DeterministicSellkeNoise(; threshold_mode = :midpoint,
                                         class_n_sus = [10, 10, 10])
        q_c1 = [draw_uniform(dn_mc, LANE_Q_IND, 1, 0, i) for i in 1:10]
        q_c2 = [draw_uniform(dn_mc, LANE_Q_IND, 2, 0, i) for i in 1:10]
        q_c3 = [draw_uniform(dn_mc, LANE_Q_IND, 3, 0, i) for i in 1:10]
        @test length(unique(q_c2)) == 10
        @test length(unique(q_c3)) == 10
        @test q_c2 != q_c1
        @test q_c3 != q_c2
    end

    @testset "R11-H2: Volterra competing Dirac(0) & discrete tie-breaking" begin
        # Competing Dirac(0.0) vs Exponential(1.0): Dirac(0) wins with probability 1 (not dropped!)
        rn_d0 = @sellke_network begin
            @parameters β N
            β / N, S + I --> 2I
            (~ Dirac(0.0), mean_rate = 1.0), I --> R1
            ~ Exponential(1.0), I --> R2
        end
        prob_d0 = SellkeProblem(rn_d0, [:S => 90, :I => 10, :R1 => 0, :R2 => 0], (0.0, 2.0),
                                [:β => 0.0, :N => 100.0])
        sol_d0 = to_volterra_flln(prob_d0; dt = 0.1)
        @test sol_d0[:R1][end] ≈ 10.0 atol = 1e-10
        @test sol_d0[:R2][end] ≈ 0.0 atol = 1e-10
        @test sol_d0[:I][end] ≈ 0.0 atol = 1e-10

        # Tied discrete atoms on DiscreteNonParametric: first-index tie-breaking
        rn_tie = @sellke_network begin
            @parameters β N
            β / N, S + I --> 2I
            (~ DiscreteNonParametric([1.0], [1.0]), mean_rate = 1.0), I --> R1
            (~ DiscreteNonParametric([1.0], [1.0]), mean_rate = 1.0), I --> R2
        end
        prob_tie = SellkeProblem(rn_tie, [:S => 90, :I => 10, :R1 => 0, :R2 => 0], (0.0, 3.0),
                                 [:β => 0.0, :N => 100.0])
        sol_tie = to_volterra_flln(prob_tie; dt = 0.2)
        @test sol_tie[:R1][end] ≈ 10.0 atol = 1e-8
        @test sol_tie[:R2][end] ≈ 0.0 atol = 1e-8
    end

    @testset "R11-H3: CHVInversion & QuadratureInversion at large calendar origins" begin
        rn_t = @reaction_network begin
            β * (1 + 0.0 * sin(t)) / N, S + I --> 2I
            γ, I --> R
        end
        t0 = 1e9
        u0 = [:S => 40, :I => 5, :R => 0]
        p = [:β => 0.8, :γ => 0.2, :N => 45.0]
        prob_hi = SellkeProblem(rn_t, u0, (t0, t0 + 15.0), p)
        prob_0  = SellkeProblem(rn_t, u0, (0.0, 15.0), p)

        for inv in (CHVInversion(), QuadratureInversion())
            s_hi = solve(prob_hi, SellkeHybrid(inv); seed = 7, replicate = 1)
            s_0  = solve(prob_0,  SellkeHybrid(inv); seed = 7, replicate = 1)
            @test s_hi.retcode === SciMLBase.ReturnCode.Success
            @test s_hi[:S][end] == s_0[:S][end]
            @test s_hi[:R][end] == s_0[:R][end]
            @test s_hi[:S][end] < 40
        end
    end

    @testset "R11-H4: Nonlinear SIR hazard interaction & zero-at-u0 rejection" begin
        rn_inter = @reaction_network begin
            β * (1 + (S - 1) * (I - 1)) / N, S + I --> 2I
            γ, I --> R
        end
        prob_inter = SellkeProblem(rn_inter, [:S => 20, :I => 1, :R => 0], (0.0, 20.0),
                                   [:β => 0.5, :γ => 0.2, :N => 21.0])
        @test_throws ArgumentError continuum_sellke(prob_inter)
        @test_throws ArgumentError rare_event_final_size(prob_inter, 5; n_samples = 20)

        rn_zero = @reaction_network begin
            β * (I - 1)^2 / N, S + I --> 2I
            γ, I --> R
        end
        prob_zero = SellkeProblem(rn_zero, [:S => 20, :I => 1, :R => 0], (0.0, 20.0),
                                  [:β => 0.5, :γ => 0.2, :N => 21.0])
        @test_throws ArgumentError continuum_sellke(prob_zero)
    end

    @testset "R11-H5: Waning @susceptibility models in sensitivity & compare_couplings" begin
        rn_w = @sellke_network begin
            @parameters β γ ω N
            β / N, S + I --> 2I
            ~ Exponential(1 / γ), I --> R
            @susceptibility R(a) = 1 - exp(-ω * a)
        end
        prob_w = SellkeProblem(rn_w, [:S => 45, :I => 5, :R => 0], (0.0, 20.0),
                               [:β => 0.6, :γ => 0.25, :ω => 0.1, :N => 50.0])
        prob_w2 = remake(prob_w; p = [:β => 0.8, :γ => 0.25, :ω => 0.1, :N => 50.0])

        cf = compare_interventions(prob_w, prob_w2, sol -> Float64(sol.total_infections);
                                   n_replicates = 6, seed = 1)
        @test isfinite(cf.mean_diff)
        @test_throws ArgumentError compare_couplings(prob_w, prob_w2, u -> Float64(u[1]); n_replicates = 4)
    end

    @testset "R11-H6: retrospective_counterfactual preserves pre-t_int parameter shifts" begin
        rn = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        iv_pre = ScheduledIntervention(2.0, [:β => 0.0])
        prob_iv = SellkeProblem(rn, [:S => 40, :I => 5, :R => 0], (0.0, 20.0),
                                [:β => 1.0, :γ => 0.2, :N => 45.0];
                                interventions = [iv_pre])
        sol_obs = solve(prob_iv, SellkeHybrid(); seed = 3, save_events = true)
        # With alt_interventions = nothing after t_int = 5.0, β must STAY 0.0 (not revert to 1.0!)
        res = retrospective_counterfactual(prob_iv, sol_obs, 5.0, nothing,
                                           s -> Float64(s[:S][end]);
                                           n_replicates = 12, seed = 1)
        @test abs(res.counterfactual.mean_diff) < 1e-12
    end

    @testset "R11-H7: Observation extraction (MaxIters, alg pulses, unsorted times, large t)" begin
        rn = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 50, :I => 5, :R => 0], (0.0, 30.0),
                             [:β => 0.8, :γ => 0.2, :N => 55.0])
        sol_trunc = solve(prob, SellkeIndividual(); seed = 1, maxevents = 2, save_events = true)
        @test sol_trunc.retcode === SciMLBase.ReturnCode.MaxIters
        @test_throws ArgumentError observed_signal(sol_trunc, [0.0, 10.0, 20.0]; mode = :incidence)
        @test_throws ArgumentError observed_signal(sol_trunc, [0.0, 10.0, 20.0];
                                                   species = (:S => :I), mode = :incidence)

        # Algorithm-level StatePulse must block off-grid event-only replay
        iv_pulse = ScheduledIntervention(5.0, Pair{Symbol, Float64}[];
                                         state_pulses = [StatePulse(:transfer, :S, :R, 10, false)])
        sol_p = solve(prob, SellkeHybrid(; interventions = [iv_pulse]);
                      seed = 1, saveat = [0.0, 10.0, 20.0], save_events = true)
        @test_throws ArgumentError observed_signal(sol_p, [0.0, 6.0, 20.0]; mode = :prevalence)

        # Unsorted PrevalenceSurvey times on off-grid saveat + save_events
        sol_s = solve(prob, SellkeIndividual(); seed = 1, saveat = [0.0, 10.0, 20.0, 30.0], save_events = true)
        sol_full = solve(prob, SellkeIndividual(); seed = 1, save_events = true)
        ps = PrevalenceSurvey(20; species = :I)
        ll_unsorted = observation_loglikelihood(ps, sol_s, [2, 1]; times = [15.0, 5.0])
        ll_full = observation_loglikelihood(ps, sol_full, [2, 1]; times = [15.0, 5.0])
        @test ll_unsorted ≈ ll_full atol = 1e-12

        # Large calendar origin t = 1e12 with dt = 1.0 must NOT snap off-grid t + 0.5 onto grid
        t0 = 1e12
        prob_big = SellkeProblem(rn, [:S => 10, :I => 2, :R => 0], (t0, t0 + 3.0),
                                 [:β => 0.5, :γ => 0.2, :N => 12.0])
        sol_big = solve(prob_big, SellkeIndividual(); seed = 1, saveat = [t0, t0 + 1.0, t0 + 2.0, t0 + 3.0])
        @test_throws ArgumentError observed_signal(sol_big, [t0, t0 + 0.5]; mode = :prevalence)
    end

    @testset "R11-H8, R11-H9, R11-H10: deterministic & rare_events guards" begin
        rn = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 40, :I => 5, :R => 0], (0.0, 20.0),
                             [:β => 0.6, :γ => 0.2, :N => 45.0])
        @test_throws ArgumentError qmc_ensemble(prob, s -> Float64(s[:R][end]), 4;
                                                n_shifts = 2, replicate = 99)
        @test_throws ArgumentError qmc_ensemble(prob, s -> Float64(s[:R][end]), 4;
                                                n_shifts = 2,
                                                noise = SellkeNoise(1, 1))
        @test_throws ErrorException qmc_ensemble(prob, s -> Float64(s[:R][end]), 4;
                                                n_shifts = 2, maxevents = 2)

        # Non-:fresh initial_condition rejected by continuum_sellke
        prob_eq = SellkeProblem(rn, [:S => 40, :I => 5, :R => 0], (0.0, 20.0),
                                [:β => 0.6, :γ => 0.2, :N => 45.0];
                                initial_condition = :equilibrium)
        @test_throws ArgumentError continuum_sellke(prob_eq)

        # Enabling-time-dependent dwell ~ Dist(t) rejected by continuum_sellke and rare_event_final_size
        rn_td = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> 2I
            ~ Exponential(1 / (γ * (1 + 0.1 * t))), I --> R
        end
        prob_td = SellkeProblem(rn_td, [:S => 40, :I => 5, :R => 0], (0.0, 20.0),
                                [:β => 0.6, :γ => 0.2, :N => 45.0])
        @test_throws ArgumentError continuum_sellke(prob_td)
        @test_throws ArgumentError rare_event_final_size(prob_td, 10; n_samples = 20)
    end

    @testset "R11-H11 & R11-L6: Small-scale bijection & save_events=false guard in NCP/ASIS" begin
        b_pos = Sellke._PriorBijection(0.0, Inf)
        x_small = 1e-18
        η = Sellke._to_unconstrained(b_pos, x_small)
        x_back, _ = Sellke._from_unconstrained(b_pos, η)
        @test x_back ≈ x_small rtol = 1e-12

        rn = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 15, :I => 2, :R => 0], (0.0, 10.0),
                             [:β => 0.5, :γ => 0.2, :N => 17.0])
        @test_throws ArgumentError asis_sellke_mcmc(prob, [:β => Uniform(0.1, 1.0)],
                                                    s -> 0.0; n_samples = 6, burnin = 2,
                                                    save_events = false)
    end

    @testset "R11-H12 & R11-L4: score_function_gradient dispatch & saltation dimensionless k" begin
        rn = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_lbl = SellkeProblem(rn, [:S => 20, :I => 3, :R => 0], (0.0, 15.0),
                                 [:β => 0.5, :γ => 0.2, :N => 23.0];
                                 equivalence = :labelled)
        g = score_function_gradient(prob_lbl, :β, s -> Float64(s[:R][end]);
                                    n_replicates = 10, seed = 1)
        @test isfinite(g.value)
        @test_throws ArgumentError score_function_gradient(prob_lbl, :β, s -> Float64(s[:R][end]);
                                                           alg = SellkeDiscrete(dt = 0.5),
                                                           n_replicates = 5)
        # Dimensionless small-slope threshold in hybrid_saltation_sensitivity
        # k = 1e-13, Q/rate0 = 1e12 => x = 0.1 (NOT small!)
        hs = hybrid_saltation_sensitivity(1e-13, 0.0, 1e-12, 1.0, 1.0, 0.0, 1.0; T = 2e12)
        @test hs.t_star ≈ log1p(0.1) / 1e-13 rtol = 1e-10
    end

    @testset "R11-M1, R11-M2, R11-M3, R11-L1, R11-L2, R11-L3: Laplace accuracy & edge cases" begin
        # R11-M1: Weibull stretched exponential α=0.0001, huge s=1e100, large negative s=-53
        w_tiny = dwell_laplace(Weibull(0.0001, 1.0), 1.0)
        @test isapprox(w_tiny, 1.0 - exp(-1.0); atol = 2e-4)
        w_huge = dwell_laplace(Weibull(2.0, 1.0), 1e100)
        @test isfinite(w_huge) && w_huge > 0.0
        # Exact large-s asymptotic for Weibull(2, 1): Γ(3/2) / s^2? Wait: E[e^{-sT}] = ∫ 2t e^{-t^2 - s t} dt ~ 2/s^2
        @test isapprox(w_huge, 2.0 / 1e200; rtol = 1e-6)
        w_neg = dwell_laplace(Weibull(2.0, 1.0), -53.0)
        @test isfinite(w_neg) && w_neg > 1e300

        # R11-M2: Narrow supercritical multi-hit peak at i0 = 0 (Codex M3 counterexample)
        m_mh = MultiHitThreshold(Gamma(2.0, 1.0))
        res_mh = laplace_final_size_by_scale(m_mh, 3.352; s0 = 1.0, i0 = 0.0)
        @test res_mh.total_hazard > 0.0
        @test res_mh.final_size > 0.0

        # R11-M3: Monotonically non-decreasing [1, 1, 3] classified as :multihit_violation
        H_g = [0.0, 1.0, 2.0, 3.0]
        S_inc = [1.0, exp(-1.0), exp(-2.0), exp(-5.0)]
        @test diagnose_frailty_vs_multihit(H_g, S_inc).classification === :multihit_violation
        S_dec = [1.0, exp(-3.0), exp(-4.0), exp(-5.0)]
        @test diagnose_frailty_vs_multihit(H_g, S_dec).classification === :frailty_consistent

        # R11-L1: Weibull effective_hazard at H=30 & remaining_susceptibility_var at H=0
        m_w2 = MultiHitThreshold(Weibull(2.0, 1.0))
        @test effective_hazard(m_w2, 30.0) ≈ 60.0 rtol = 1e-12
        @test remaining_susceptibility_var(m_w2, 0.0) ≈ -2.0 atol = 1e-12
        m_w3 = MultiHitThreshold(Weibull(3.0, 2.0))
        @test remaining_susceptibility_var(m_w3, 0.0) == 0.0

        # R11-L2: Gamma & InverseGaussian small-s precision
        d_ig = InverseGaussian(1.0, 1e10)
        @test isapprox(dwell_laplace(d_ig, 1e-10), exp(-1e-10); rtol = 1e-14)
        @test isapprox(dwell_laplace(Gamma(1e6, 1e-6), 1e-8), exp(-1e-8); rtol = 1e-12)

        # R11-L3: euler_lotka_r time-unit invariance
        r_base = euler_lotka_r(Gamma(3.0, 1.0), 2.5)
        r_scaled = euler_lotka_r(Gamma(3.0, 1e6), 2.5)
        @test isapprox(r_scaled * 1e6, r_base; rtol = 1e-10)
    end

    @testset "R11-M4: Discrete solver at large calendar origin t0 = 1e12" begin
        rn = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        t0 = 1e12
        dt = 1.0 / 1024.0
        prob_hi = SellkeProblem(rn, [:S => 30, :I => 5, :R => 0], (t0, t0 + 10.0 * dt),
                                [:β => 0.8, :γ => 0.2, :N => 35.0])
        prob_0  = SellkeProblem(rn, [:S => 30, :I => 5, :R => 0], (0.0, 10.0 * dt),
                                [:β => 0.8, :γ => 0.2, :N => 35.0])
        sol_hi = solve(prob_hi, SellkeDiscrete(dt = dt); seed = 5)
        sol_0  = solve(prob_0,  SellkeDiscrete(dt = dt); seed = 5)
        @test sol_hi.retcode === SciMLBase.ReturnCode.Success
        @test sol_hi.t[end] ≈ t0 + 10.0 * dt atol = 1e-4
        @test sol_hi[:S][end] == sol_0[:S][end]
        @test sol_hi[:I][end] == sol_0[:I][end]
    end

    @testset "R11-M5: Infinite-horizon loglikelihood_jump_path terminal exit check" begin
        rn_open = @reaction_network begin
            μ, ∅ --> S
            β / N, S + I --> 2I
            γ, I --> R
        end
        # Simulate with μ = 0 so epidemic absorbs cleanly at I = 0
        prob0 = SellkeProblem(rn_open, [:S => 10, :I => 2, :R => 0], (0.0, Inf),
                              [:μ => 0.0, :β => 0.5, :γ => 0.5, :N => 12.0])
        sol0 = solve(prob0, SellkeIndividual(); seed = 1, save_events = true)
        @test sol0.retcode === SciMLBase.ReturnCode.Success
        # Under μ = 0.5, terminal state has positive birth rate μ = 0.5 over [t_last, Inf) => ll = -Inf
        @test loglikelihood_jump_path(sol0, [:μ => 0.5, :β => 0.5, :γ => 0.5, :N => 12.0]) == -Inf
        @test loglikelihood_jump_path(sol0, [:μ => 0.5, :β => 0.5, :γ => 0.5, :N => 12.0];
                                      net_jump = true) == -Inf
    end

    @testset "R11-M6: DeterministicSellke observable evaluation with parameter interventions" begin
        rn_obs = @reaction_network begin
            @parameters β γ N
            @observables begin
                FOI ~ β * I / N
            end
            β / N, S + I --> 2I
            γ, I --> R
        end
        iv = ScheduledIntervention(2.0, [:β => 0.0])
        prob = SellkeProblem(rn_obs, [:S => 40, :I => 5, :R => 0], (0.0, 5.0),
                             [:β => 1.0, :γ => 0.2, :N => 45.0];
                             interventions = [iv])
        sol = solve(prob, DeterministicSellke(); saveat = [0.0, 1.0, 3.0, 5.0])
        foi = sol[:FOI]
        @test foi[1] > 0.0
        @test foi[3] == 0.0
        @test foi[4] == 0.0
    end

    @testset "R11-M7 & R11-M8: Waning zero-duration FLLN & simultaneous terminal recoveries" begin
        # R11-M7: waning_flln zero duration normalizes by N_tot and validates N_tot > 0
        flln0 = waning_flln(0.8, Exponential(1.0), ExponentialWaning(0.1), (0.0, 0.0);
                            S0 = 80.0, I0 = 20.0, R0_init = 0.0)
        @test flln0.foi[1] ≈ 0.8 * (20.0 / 100.0) atol = 1e-12
        @test_throws ArgumentError waning_flln(0.8, Exponential(1.0), ExponentialWaning(0.1), (0.0, 0.0);
                                               S0 = 0.0, I0 = 0.0, R0_init = 0.0)

        # R11-M8: Simultaneous infection + recovery at t == t1 in simulate_waning and simulate_lowrank
        # With Dirac(1.0) dwell, t1 = 1.0, initial I0 = 1 recovers at t = 1.0 while new infections can hit t = 1.0
        sol_w = simulate_waning(1, 1, 1.0, Dirac(1.0), ExponentialWaning(0.0), (0.0, 1.0);
                                noise = DeterministicSellkeNoise(; threshold_mode = :midpoint, n_sus = 1),
                                saveat = [0.0, 1.0])
        # Initial infective MUST have recovered by t = 1.0 (not left stuck in I!)
        @test sol_w.R_waning[end] >= 1

        lr = LowRankContact(ones(2, 1), ones(2, 1))
        sol_lr = simulate_lowrank(lr, [1], Dirac(1.0), (0.0, 1.0);
                                  noise = DeterministicSellkeNoise(; threshold_mode = :midpoint, n_sus = 1),
                                  saveat = [0.0, 1.0])
        @test sol_lr.R[end] >= 1
    end

    @testset "R11-M9: ctmc_absorption DomainError on boundary-absorbing initial state" begin
        rn = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 4, :I => 1, :R => 0], (0.0, 10.0),
                             [:β => 0.0, :γ => 0.0, :N => 5.0])
        oracle = build_ctmc_oracle(prob; params = [:β, :γ])
        @test_throws DomainError ctmc_absorption(oracle; param = :γ)
    end

    @testset "R11-M10: @susceptibility rejected in stratify and direct simulate_rtc" begin
        rn_w = @sellke_network begin
            @parameters β γ ω N
            β / N, S + I --> 2I
            ~ Exponential(1 / γ), I --> R
            @susceptibility R(a) = 1 - exp(-ω * a)
        end
        @test_throws ArgumentError stratify(rn_w, :age => [:y, :o])
        rep = classify(rn_w, [:β => 0.5, :γ => 0.2, :ω => 0.1, :N => 20.0])
        @test_throws ArgumentError simulate_rtc(rep, [:S => 18, :I => 2, :R => 0], (0.0, 10.0))
    end

    @testset "R11-L5: discrete_methods boundary validation" begin
        o0 = build_discrete_sir_oracle(0, 0, 0.5, 0.2; N = 0, dt = 1.0)
        @test o0.P == ones(1, 1)
        @test o0.dP[:β] == zeros(1, 1)
        @test o0.dP[:γ] == zeros(1, 1)

        @test_throws ArgumentError discrete_score_gradient(0, 0, 0.5, 0.2, 5; N = 0)
        @test_throws ArgumentError discrete_fluctuation_covariance(0.9, 0.1, -0.5, 0.2, 5)
        @test_throws ArgumentError discrete_fluctuation_covariance(0.9, 0.1, 0.5, -0.2, 5)
    end

end
