using Test
using Sellke
using Catalyst
using Distributions
using SciMLBase
using Statistics
using Random
using LinearAlgebra

@testset "Review v12 Regressions" begin

    rn_sir = @reaction_network begin
        β / N, S + I --> 2I
        γ, I --> R
    end
    u0_sir = [:S => 50, :I => 5, :R => 0]
    p_sir = [:β => 0.8, :γ => 0.2, :N => 55.0]
    prob_sir = SellkeProblem(rn_sir, u0_sir, (0.0, 30.0), p_sir)

    @testset "R12-C1 & R12-M12: Chain-binomial zero-rate drift & short interval" begin
        # R12-C1: _sample_multinomial_seq! must NEVER assign exits to zero-rate final reaction
        counts = zeros(Int, 3)
        rxs = [1, 2, 3]
        h_buf = [1.0, 1e-15, 0.0]
        H_tot = sum(h_buf)
        rng = Random.Xoshiro(42)
        for _ in 1:500
            fill!(counts, 0)
            Sellke._sample_multinomial_seq!(counts, rxs, h_buf, H_tot, 1000, 3, rng)
            @test counts[3] == 0
            @test counts[1] + counts[2] == 1000
        end

        # R12-M12: Positive short interval (0, 1e-13) with dt = 1e-12 must not be dropped
        prob_short = SellkeProblem(rn_sir, u0_sir, (0.0, 1e-13),
                                   [:β => 1e16, :γ => 1e15, :N => 55.0])
        dprob = DiscreteProblem(prob_short; dt = 1e-12)
        sol_cb = solve(dprob, SellkeChainBinomial(); seed = 1)
        @test length(sol_cb.t) == 2
        @test sol_cb.t[end] ≈ 1e-13 atol = 1e-25
    end

    @testset "R12-H1, R12-H2, R12-M1, R12-M2: Path log-likelihoods" begin
        # R12-H1: Infinite-horizon loglikelihood_sellke_path rejects impossible terminal paths
        rn_open = @reaction_network begin
            μ, ∅ --> S
            β / N, S + I --> 2I
            γ, I --> R
        end
        po = SellkeProblem(rn_open, u0_sir, (0.0, Inf), [p_sir; :μ => 0.0])
        so = solve(po, SellkeIndividual(); seed = 1, save_events = true)
        @test loglikelihood_sellke_path(so, [:μ => 0.5]) == -Inf

        # Infinite-horizon active autonomous occupant under nonzero recovery rate -> -Inf
        p_abs = SellkeProblem(rn_sir, [:S => 5, :I => 1, :R => 0], (0.0, Inf),
                              [:β => 0.0, :γ => 0.0, :N => 6.0])
        s_abs = solve(p_abs, SellkeIndividual(); seed = 1, save_events = true)
        @test loglikelihood_sellke_path(s_abs, [:β => 0.5, :γ => 0.5]) == -Inf

        # R12-H2: DiscreteNonParametric self-trajectory is finite; Dirac rejects outside support
        rn_dn = @sellke_network begin
            @parameters β N
            β / N, S + I --> 2I
            (~ DiscreteNonParametric([1.0], [1.0]), mean_rate = 1.0), I --> R
        end
        pdn = SellkeProblem(rn_dn, u0_sir, (0.0, 30.0), [:β => 3.0, :N => 55.0])
        sdn = solve(pdn, SellkeIndividual(); seed = 1, save_events = true)
        @test isfinite(loglikelihood_sellke_path(sdn))
        @test Sellke._logpdf_ad(Dirac(1e-14), 9e-11) == -Inf
        @test Sellke._logpdf_ad(Dirac(1e12), 1e12 + 50.0) == -Inf

        # R12-M1: Distinct non-infection :role driven reactions must not merge in loglikelihood_jump_path
        rn_two_v = @reaction_network begin
            ν1, S --> V
            ν2, S --> V
        end
        p_tv = SellkeProblem(rn_two_v, [:S => 20, :V => 0], (0.0, 2.0), [:ν1 => 0.4, :ν2 => 0.6])
        s_tv = solve(p_tv, SellkeIndividual(); seed = 2, save_events = true)
        ll_j1 = loglikelihood_jump_path(s_tv, [:ν1 => 0.3, :ν2 => 0.7])
        ll_s1 = loglikelihood_sellke_path(s_tv, [:ν1 => 0.3, :ν2 => 0.7])
        ll_j2 = loglikelihood_jump_path(s_tv, [:ν1 => 0.7, :ν2 => 0.3])
        ll_s2 = loglikelihood_sellke_path(s_tv, [:ν1 => 0.7, :ν2 => 0.3])
        # Difference between loglikelihood_jump_path and loglikelihood_sellke_path must be parameter-independent
        @test (ll_j1 - ll_s1) ≈ (ll_j2 - ll_s2) atol = 1e-10

        # R12-M2: Invisible self-transitions excluded from net_jump survival rate
        rn_self = @reaction_network begin
            a, A --> A
            b, A --> B
        end
        p_self = SellkeProblem(rn_self, [:A => 1, :B => 0], (0.0, 1.0), [:a => 2.0, :b => 0.0])
        s_self = solve(p_self, SellkeRTC(); seed = 1)
        @test loglikelihood_jump_path(s_self; net_jump = true) ≈ 0.0 atol = 1e-12
    end

    @testset "R12-H3 & R12-M3: continuum_sellke @infectivity & deterministic_sellke @susceptibility" begin
        rn_inf = @sellke_network begin
            @parameters β N
            β / N, S + I --> 2I
            ~ Gamma(3.0, 1.0), I --> R
            @infectivity I(a) = 2.0 * a * exp(-a)
        end
        p_inf = SellkeProblem(rn_inf, [:S => 990, :I => 10, :R => 0], (0.0, 20.0),
                              [:β => 0.5, :N => 1000.0])
        res_inf = continuum_sellke(p_inf; dt = 0.2)
        @test maximum(abs.(res_inf.I_eff .- res_inf.I)) > 1.0

        rn_w = @sellke_network begin
            @parameters β γ ω N
            β / N, S + I --> 2I
            ~ Gamma(2.0, 1.0), I --> R
            @susceptibility R(a) = 1 - exp(-ω * a)
        end
        p_w = SellkeProblem(rn_w, [:S => 90, :I => 10, :R => 0], (0.0, 15.0),
                            [:β => 0.4, :γ => 0.5, :ω => 0.05, :N => 100.0])
        sol_dw = deterministic_sellke(p_w)
        @test sol_dw isa WaningSellkeSolution
        @test sol_dw.retcode === SciMLBase.ReturnCode.Success
    end

    @testset "R12-H4, R12-H16, R12-L4: Hybrid use_pools, QuadratureInversion & DOPRI5 tolerances" begin
        # R12-H4: CHVInversion + force_per_agent=true + StatePulse transfer after entries
        rn_ent = @reaction_network begin
            μ, ∅ --> S
            β / N, S + I --> 2I
            γ, I --> R
        end
        ivs_p = [ScheduledIntervention(5.0, Pair{Symbol, Float64}[];
                                       state_pulses = [StatePulse(:transfer, :S, :R, 15, false)])]
        p_ent = SellkeProblem(rn_ent, [:S => 5, :I => 1, :R => 0], (0.0, 10.0),
                              [:μ => 5.0, :β => 0.1, :γ => 0.1, :N => 100.0];
                              interventions = ivs_p)
        s_chv = solve(p_ent, SellkeHybrid(CHVInversion(); force_per_agent = true); seed = 1)
        @test s_chv.retcode === SciMLBase.ReturnCode.Success

        # R12-H16: QuadratureInversion accurate for early crossing on huge horizon (0, 1e10)
        p_huge = SellkeProblem(rn_sir, [:S => 1, :I => 1, :R => 0], (0.0, 1e10),
                               [:β => 2.0, :γ => 1e-12, :N => 2.0])
        sq = solve(p_huge, SellkeHybrid(QuadratureInversion()); seed = 4, save_events = true)
        si = solve(p_huge, SellkeIndividual(); seed = 4, save_events = true)
        @test sq.events.times[1] ≈ si.events.times[1] rtol = 1e-6

        # R12-L4: CalendarTimeInversion at t0 = 1e12 keeps accurate crossing
        rn_td = @reaction_network begin
            β * (1 + 0.0 * sin(t)) / N, S + I --> 2I
            γ, I --> R
        end
        t0_big = 1e12
        p_c1 = SellkeProblem(rn_td, [:S => 20, :I => 3, :R => 0], (t0_big, t0_big + 10.0),
                             [:β => 0.8, :γ => 0.2, :N => 23.0])
        p_c0 = SellkeProblem(rn_td, [:S => 20, :I => 3, :R => 0], (0.0, 10.0),
                             [:β => 0.8, :γ => 0.2, :N => 23.0])
        sc1 = solve(p_c1, SellkeHybrid(CalendarTimeInversion()); seed = 3)
        sc0 = solve(p_c0, SellkeHybrid(CalendarTimeInversion()); seed = 3)
        @test sc1.retcode === SciMLBase.ReturnCode.Success
        @test sc1[:S][end] == sc0[:S][end]
    end

    @testset "R12-H5: ctmc_absorption rejects reachable absorbing state with nonzero dQ" begin
        rn_chain = @reaction_network begin
            a, A --> B
            b, B --> C
        end
        pc = SellkeProblem(rn_chain, [:A => 1, :B => 0, :C => 0], (0.0, 10.0),
                           [:a => 1.0, :b => 0.0])
        oc = build_ctmc_oracle(pc; params = [:b])
        @test_throws DomainError ctmc_absorption(oc; param = :b)
    end

    @testset "R12-H6 & R12-H17: SellkeDiscrete probability-mode competing & unrepresentable dt" begin
        rn_mix_p = @sellke_network begin
            @parameters p_inf p_die
            p_inf, S + I --> 2I
            ~ Gamma(2.0, 1.0), I --> R
            p_die, I --> ∅
        end
        pm = SellkeProblem(rn_mix_p, [:S => 0, :I => 10, :R => 0], (0.0, 2.0),
                           [:p_inf => 0.0, :p_die => 1.0])
        @test_throws ArgumentError solve(pm, SellkeDiscrete(dt = 1.0, hazard_mode = :probability))

        p_unrep = SellkeProblem(rn_sir, u0_sir, (1e12, 1e12 + 1.0), p_sir)
        @test_throws DomainError solve(p_unrep, SellkeDiscrete(dt = 1e-5); seed = 1)
    end

    @testset "R12-H7: Rao-Blackwell posterior with non-integer Dirac(0.5) prior" begin
        w, x = Sellke._prior_interval_mass_and_sample(Dirac(0.5), 0.0, 1.0, 0.2)
        @test w == 1.0 && x == 0.5
        rb = rao_blackwell_posterior(rn_sir, [:S => 1, :I => 1, :R => 0],
                                     [:β => 0.5, :γ => 1.0, :N => 2.0],
                                     1, Dirac(0.5), 500; seed = 1)
        @test 0.14 < rb.evidence_mean < 0.26
    end

    @testset "R12-H8 & R12-M6: NCP-SMC bounded prior precision & SIRS guard in ASIS" begin
        r_smc = ncp_smc(prob_sir, [:β => Beta(0.01, 1.0)], s -> 0.0;
                        n_particles = 128, n_rejuv = 0, seed = 1)
        frac_tiny = count(x -> x < 1e-16, r_smc.samples[:, 1]) / size(r_smc.samples, 1)
        @test frac_tiny > 0.45

        rn_sirs = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            ω, R --> S
        end
        p_sirs = SellkeProblem(rn_sirs, [:S => 15, :I => 3, :R => 0], (0.0, 10.0),
                               [:β => 0.6, :γ => 0.3, :ω => 0.2, :N => 18.0])
        @test_throws ArgumentError asis_sellke_mcmc(p_sirs, [:β => Uniform(0.2, 1.0)], s -> 0.0;
                                                    n_samples = 6, burnin = 2)
    end

    @testset "R12-H9 & R12-H15: Equilibrium-age DiscreteNonParametric & competing discrete cap" begin
        # R12-H9: DiscreteNonParametric([1, 1e6], [1-1e-9, 1e-9]) equilibrium age mostly in [0, 1]
        d_tail = DiscreteNonParametric([1.0, 1e6], [1.0 - 1e-9, 1e-9])
        ages = [Sellke._sample_euler_lotka_single(SellkeNoise(1, r), d_tail, 0.0, UInt64(r), 1) for r in 1:100]
        @test count(a -> 0.0 <= a <= 1.0, ages) >= 95

        # Tiny continuous scale Gamma(2, 1e-15) succeeds
        a_tiny = Sellke._sample_euler_lotka_single(SellkeNoise(1, 1), Gamma(2.0, 1e-15), 0.0, UInt64(1), 1)
        @test isfinite(a_tiny) && a_tiny > 0.0

        # R12-H15: Binomial(100001, 1.0) vs Dirac(100002.0) exact [1.0, 0.0]
        sr = surrogate_rates_competing(UnivariateDistribution[Binomial(100001, 1.0), Dirac(100002.0)])
        @test sr.probs ≈ [1.0, 0.0] atol = 1e-12
    end

    @testset "R12-H10: Symbolic linearity rejects nonlinear I/E/β expressions" begin
        rn_max = @reaction_network begin
            β * (1 + max(I - 3, 0)) / N, S + I --> 2I
            γ, I --> R
        end
        p_max = SellkeProblem(rn_max, [:S => 54, :I => 1, :R => 0], (0.0, 30.0), p_sir)
        @test_throws ArgumentError continuum_sellke(p_max)
        @test_throws ArgumentError rare_event_final_size(p_max, 5; n_samples = 10)

        rn_e = @reaction_network begin
            β * (1 + E) / N, S + I --> E + I
            γ, I --> R
            σ, E --> I
        end
        p_e = SellkeProblem(rn_e, [:S => 50, :E => 4, :I => 1, :R => 0], (0.0, 30.0),
                            [:β => 0.8, :γ => 0.2, :σ => 0.5, :N => 55.0])
        @test_throws ArgumentError rare_event_final_size(p_e, 5; n_samples = 10)

        rn_nlb = @reaction_network begin
            β * (1 + max(β - 1, 0)) / N, S + I --> 2I
            γ, I --> R
        end
        p_nlb = SellkeProblem(rn_nlb, [:S => 1, :I => 1, :R => 0], (0.0, 30.0),
                              [:β => 0.8, :γ => 1.0, :N => 2.0])
        @test_throws ArgumentError rare_event_exceedance_posterior(p_nlb, 1, Dirac(2.0); n_samples = 20)
    end

    @testset "R12-H11, R12-M10, R12-M11: Observations grid-consistency, horizon & NB Poisson limit" begin
        # R12-H11: Query at b + 0.125 must not depend on companion queries
        b = 1e12
        sb = solve(SellkeProblem(rn_sir, u0_sir, (b, b + 2.0), [:β => 0.0, :γ => 100.0, :N => 55.0]),
                   SellkeIndividual(); seed = 1, saveat = b .+ [0.0, 1.0, 2.0], save_events = true)
        s1 = observed_signal(sb, [b + 0.125]; species = :I, mode = :prevalence)
        s2 = observed_signal(sb, [b + 0.125, b + 0.5]; species = :I, mode = :prevalence)
        @test s1[1] == s2[1] == 0.0

        # R12-M10: Reaction-pair observation rejects out-of-horizon times
        sol_ev = solve(prob_sir, SellkeIndividual(); seed = 1, save_events = true)
        @test_throws DomainError observed_signal(sol_ev, [0.0, 31.0]; species = (:S => :I))

        # R12-M11: NegativeBinomialReporting Poisson limit at ϕ = 1e18
        nb = NegativeBinomialReporting(1.0, 1e18)
        @test observation_loglikelihood(nb, [1.0], [1]) ≈ -1.0 atol = 1e-10
        obs_draws = [observe(nb, sol_ev; times = [0.0, 30.0], rng = Random.Xoshiro(r)).counts[1] for r in 1:20]
        @test maximum(obs_draws) > 0
    end

    @testset "R12-H12, R12-H13, R12-H14, R12-M9, R12-L3: Gradients & Sensitivity guards" begin
        # R12-H12: Algorithm-level interventions rejected in score_function_gradient
        ag = SellkeHybrid(; interventions = [ScheduledIntervention(0.0, [:β => 0.0])])
        @test_throws ArgumentError score_function_gradient(prob_sir, :β, s -> 1.0; alg = ag, n_replicates = 5)

        # R12-H13: Algorithm-level intervention history preserved in retrospective_counterfactual
        sa = solve(prob_sir, ag; seed = 1, save_events = true)
        ra = retrospective_counterfactual(prob_sir, sa, 1.0, nothing, s -> Float64(s[:S][end]);
                                          n_replicates = 5, seed = 1)
        @test ra.counterfactual.mean_base ≈ 50.0 atol = 1e-12
        @test ra.counterfactual.mean_alt ≈ 50.0 atol = 1e-12

        # R12-H13: Pre-t_int carry_autonomous=false dwell parameter change rejected
        rn_dirac = @sellke_network begin
            @parameters β τ N
            β / N, S + I --> 2I
            ~ Dirac(τ), I --> R
        end
        p_dc = SellkeProblem(rn_dirac, u0_sir, (0.0, 30.0), [:β => 0.0, :τ => 10.0, :N => 55.0];
                             interventions = [ScheduledIntervention(1.0, [:τ => 6.0]; carry_autonomous = false)])
        s_dc = solve(p_dc, SellkeHybrid(); seed = 1, save_events = true)
        @test_throws ArgumentError retrospective_counterfactual(p_dc, s_dc, 4.0, nothing,
                                                                s -> Float64(s(8.0)[2]); n_replicates = 2)

        # R12-H14: MaxIters & noise kwarg guards
        scut = solve(prob_sir, SellkeIndividual(); seed = 1, maxevents = 2, save_events = true)
        @test_throws ArgumentError retrospective_counterfactual(prob_sir, scut, 20.0, nothing,
                                                                s -> Float64(s[:S][end]); n_replicates = 2)
        @test_throws ArgumentError compare_interventions(prob_sir, prob_sir, s -> Float64(s[:S][end]);
                                                         noise = SellkeNoise(1, 1), n_replicates = 2)
        @test_throws ErrorException compare_interventions(prob_sir, prob_sir, s -> Float64(s[:S][end]);
                                                          maxevents = 1, n_replicates = 2)
        @test_throws ErrorException score_function_gradient(SellkeProblem(rn_sir, u0_sir, (0.0, 30.0), p_sir; maxevents = 1),
                                                            :β, s -> Float64(s[:S][end]); n_replicates = 3)

        # R12-M9: Moving deterministic dwell support rejected in score_function_gradient
        p_dm = SellkeProblem(rn_dirac, u0_sir, (0.0, 30.0), [:β => 0.8, :τ => 2.0, :N => 55.0])
        @test_throws DomainError score_function_gradient(p_dm, :τ, s -> Float64(s[:S][end]); n_replicates = 3)

        # R12-L3: simulate_split_coupled with Inf horizon does not push Inf into ts
        p_inf_h = SellkeProblem(rn_sir, [:S => 5, :I => 1, :R => 0], (0.0, Inf),
                                [:β => 0.3, :γ => 0.5, :N => 6.0])
        sr_inf = simulate_split_coupled(p_inf_h, p_inf_h; save_path = true, seed = 1)
        @test all(isfinite, sr_inf.t)
    end

    @testset "R12-H18, R12-M18, R12-M21, R12-L7: Cavity & hybrid saltation" begin
        # R12-H18: Dimension check in randomized_cavity_gradient
        @test_throws ArgumentError randomized_cavity_gradient(zeros(2, 2), ones(3), [1], 1.0)
        # R12-M18: Non-Matrix AbstractMatrix (adjoint/view) & duplicate seeds
        W_adj = LowerTriangular([0.0 0.0; 1.0 0.0])
        c1 = network_sir_cavity_exact(W_adj, [0.0, 0.0], [1], 1.0; n_replicates = 2, seed = 1)
        c2 = network_sir_cavity_exact(W_adj, [0.0, 0.0], [1, 1], 1.0; n_replicates = 2, seed = 1)
        @test c1.node_probs_cavity[2] ≈ c2.node_probs_cavity[2] atol = 1e-12
        # R12-L7: Tiny hazard preserved via -expm1(-H)
        c_tiny = network_sir_cavity_exact([0.0 0.0; 1e-18 0.0], zeros(2), [1], 1.0; n_replicates = 2, seed = 1)
        @test c_tiny.node_probs_cavity[2] ≈ 1e-18 rtol = 1e-10
        # R12-M21: Hybrid saltation crossing when rate0 underflows
        hs = hybrid_saltation_sensitivity(1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0; y0 = -1000.0, T = 2000.0)
        @test hs.crossed
        @test hs.t_star ≈ 1000.0 atol = 1e-10
        @test hs.dt_star_dη ≈ 1.0 atol = 1e-10
    end

    @testset "R12-M4, R12-M5, R12-M13, R12-M14, R12-M15, R12-M16, R12-M17, R12-L6: Waning & LowRank" begin
        # R12-M4: Solve-level maxevents & unknown kwargs on SellkeWaning
        rn_w = @sellke_network begin
            @parameters β γ ω N
            β / N, S + I --> 2I
            ~ Exponential(1 / γ), I --> R
            @susceptibility R(a) = 1 - exp(-ω * a)
        end
        pw = SellkeProblem(rn_w, u0_sir, (0.0, 30.0), [p_sir; :ω => 0.1])
        sw_cut = solve(pw; maxevents = 1, seed = 1)
        @test sw_cut.retcode === SciMLBase.ReturnCode.MaxIters
        @test_throws ArgumentError solve(pw, SellkeWaning(); nonexistent_kw = 1)

        # R12-M5: saveat without t0 does not prepend t0
        sw_sv = simulate_waning(10, 2, 0.4, Exponential(2.0), ExponentialWaning(0.1), (0.0, 10.0);
                                saveat = [5.0, 10.0], noise = SellkeNoise(1, 1))
        @test sw_sv.t == [5.0, 10.0]
        lr = LowRankContact(ones(4, 1), ones(4, 1))
        slr_sv = simulate_lowrank(lr, [1], Exponential(2.0), (0.0, 10.0); saveat = [5.0, 10.0], noise = SellkeNoise(1, 1))
        @test slr_sv.t == [5.0, 10.0]

        # R12-M13: waning_endemic_equilibrium time-unit invariance
        e1 = waning_endemic_equilibrium(1.0, Exponential(2.0), ExponentialWaning(1.0)).I_star
        e6 = waning_endemic_equilibrium(1e6, Exponential(2e-6), ExponentialWaning(1e6)).I_star
        @test e6 ≈ e1 rtol = 1e-6

        # R12-M14: Zero waning speed still uses waning_curve(0.0)
        sw_z = simulate_waning(0, 1, 100.0, Dirac(10.0), CallableWaning(a -> 1.0), (0.0, 1.0);
                               R0_init = 1, waning_rate_dist = Dirac(0.0), noise = SellkeNoise(1, 1))
        @test sw_z.I[end] == 2

        # R12-M15: Recovery scheduled after t1 (t1 = 1 - 5e-14) must not fire early
        sw_t1 = simulate_waning(0, 1, 0.0, Dirac(1.0), ExponentialWaning(1.0), (0.0, 1.0 - 5e-14))
        @test sw_t1.I[end] == 1

        # R12-H17: Unrepresentable dt_max throws DomainError instead of hanging
        @test_throws DomainError simulate_waning(0, 1, 0.0, Dirac(1.0), ExponentialWaning(1.0),
                                                 (1e12, 1e12 + 2.0); dt_max = 1e-5)

        # R12-M16: Dirac(0.0) has zero exposure in laplace_renewal_trajectory and waning_flln
        tr0 = laplace_renewal_trajectory(HomogeneousSusceptibility(), 10.0, Dirac(0.0), (0.0, 1.0);
                                         dt = 1.0, S0 = 0.9, I0 = 0.1)
        @test tr0.S[end] ≈ 0.9 atol = 1e-12
        wf0 = waning_flln(10.0, Dirac(0.0), ExponentialWaning(0.1), (0.0, 1.0);
                          dt = 1.0, S0 = 0.9, I0 = 0.1)
        @test wf0.S_naive[end] ≈ 0.9 atol = 1e-12

        # R12-M17: Zero susceptibility never gets infected under H == Inf
        fs_zero = final_size_correlated_traits(DiscreteTraitMixture([1.0], [0.0], [1.0]),
                                               2, 1, 1.0, Dirac(Inf))
        @test fs_zero.final_size == 0

        # R12-L6: HillWaning overflow-safe saturation
        @test HillWaning(1.0, 10.0)(1e40) ≈ 1.0 atol = 1e-12
    end

    @testset "R12-M7, R12-M8, R12-M19, R12-M20: Laplace numerical stability" begin
        # R12-M7: Nearly homogeneous GammaFrailty & InverseGaussianFrailty
        @test survival_laplace(GammaFrailty(1e18), 1.0) ≈ exp(-1.0) rtol = 1e-12
        @test survival_laplace(InverseGaussianFrailty(1e-18), 1.0) ≈ exp(-1.0) rtol = 1e-12
        @test laplace_final_size(GammaFrailty(1e18), 2.0).final_size ≈ 0.79681213 rtol = 1e-6
        @test laplace_final_size(InverseGaussianFrailty(1e-18), 2.0).final_size ≈ 0.79681213 rtol = 1e-6

        # R12-M8: Near-critical euler_lotka_r (exact root for Float64 R0 = 1 + δ is R0 - 1)
        r0_11 = 1.0 + 1e-11
        r0_12 = 1.0 + 1e-12
        @test euler_lotka_r(Exponential(1.0), r0_11) ≈ (r0_11 - 1.0) rtol = 1e-12
        @test euler_lotka_r(Exponential(1.0), r0_12) ≈ (r0_12 - 1.0) rtol = 1e-12

        # R12-M19: Deep survival tail effective_hazard / remaining_susceptibility_var & extreme HIT
        @test effective_hazard(MultiHitThreshold(Gamma(2.0, 1.0)), 800.0) ≈ 800.0 / 801.0 rtol = 1e-10
        v_lv = remaining_susceptibility_var(LeakyVaccine(0.5, 0.5), 800.0)
        @test isfinite(v_lv) && v_lv >= 0.0
        @test herd_immunity_threshold(MultiHitThreshold(Exponential(1e15)), 2.0) ≈ 0.5 rtol = 1e-10

        # R12-M20: Generic dwell_laplace lower tail, discrete jumps, Poisson MGF, extreme-scale overflow
        @test dwell_laplace(Uniform(0.0, 1.0), 1e6) ≈ 1e-6 rtol = 1e-10
        @test dwell_laplace(Bernoulli(0.5), 1.0) ≈ 0.5 + 0.5 * exp(-1.0) rtol = 1e-12
        @test dwell_laplace(Poisson(1.0), -2.0) ≈ exp(expm1(2.0)) rtol = 1e-12
        @test dwell_laplace(Gamma(0.001, 1e200), 1e200) ≈ 10.0^(-0.4) rtol = 1e-10
        @test dwell_laplace(InverseGaussian(1e200, 1e200), 1e-200) ≈ exp(1.0 - sqrt(3.0)) rtol = 1e-10
        w_ext = dwell_laplace(Weibull(0.001, 1e200), 1e200)
        @test isfinite(w_ext) && w_ext > 0.12
    end

    @testset "R12-L1 & R12-L2: Deterministic noise lo==1 / sub>=1 & lift_interventions :anon" begin
        # R12-L1: Single-population LANE_Q_IND & LANE_REENTRY use consistent shift for lo=1..N and sub>=1
        dn = DeterministicSellkeNoise(; threshold_mode = :harmonic, dwell_mode = :stratified, n_sus = 10)
        u_re = [draw_uniform(dn, LANE_REENTRY, i, 0, 1) for i in 1:10]
        # Consecutive differences mod 1 must all equal the same Weyl generator α!
        diffs = [mod(u_re[i + 1] - u_re[i], 1.0) for i in 1:9]
        @test all(d -> isapprox(d, diffs[1]; atol = 1e-12), diffs)

        u_ch = [draw_uniform(dn, LANE_Q_IND, i, 2, 1) for i in 1:10]
        diffs_ch = [mod(u_ch[i + 1] - u_ch[i], 1.0) for i in 1:9]
        @test all(d -> isapprox(d, diffs_ch[1]; atol = 1e-12), diffs_ch)

        # R12-L2: Lifting two anonymous atoms across K > 1 strata must not collide
        prog = InterventionProgram([
            InterventionAtom(:anon, :β, :parameter, TimeSpan(5.0, 10.0), ScaleEffect(0.5), false),
            InterventionAtom(:anon, :β, :parameter, TimeSpan(15.0, 20.0), ScaleEffect(0.8), false),
        ])
        lifted = lift_interventions(prog, Dict(:β => [:β_c, :β_a]))
        @test length(lifted.atoms) == 4
        @test all(a -> a.id === :anon, lifted.atoms)
    end

end
