using Test
using Catalyst
using Distributions
using Random
using SciMLBase
using Sellke

@testset "Round 9 Review Regressions" begin

    # -----------------------------------------------------------------------
    # R9-H1: _det_draw_index bit-packed injectivity & zero overflow
    # -----------------------------------------------------------------------
    @testset "R9-H1: DeterministicSellkeNoise _det_draw_index injectivity" begin
        # Exact Codex counterexample: (cls=0, lo=5) vs (cls=1, lo=1)
        idx_c0_5 = Sellke._det_draw_index(pack_entity_id(0, 5), 0, 1)
        idx_c1_1 = Sellke._det_draw_index(pack_entity_id(1, 1), 0, 1)
        @test idx_c0_5 == 5
        @test idx_c1_1 != idx_c0_5
        @test idx_c1_1 > 0

        # Zero overflow & zero collisions up to 100,000 class-1 agents
        seen = Set{Int}()
        for lo in 1:100_000
            idx = Sellke._det_draw_index(pack_entity_id(1, lo), 0, 1)
            @test idx > 0
            push!(seen, idx)
        end
        @test length(seen) == 100_000

        # Full multi-class, multi-stage, multi-sub_id (including external 1001) injectivity
        seen_all = Set{Int}()
        n_expected = 0
        for cls in 0:3, lo in 1:50, sub in (0, 1, 2, 1001), st in 1:4
            idx = Sellke._det_draw_index(pack_entity_id(cls, lo), sub, st)
            @test idx >= 1
            push!(seen_all, idx)
            n_expected += 1
        end
        @test length(seen_all) == n_expected

        # Exact base-2 van der Corput stratification preserved for class-1 draws
        n_det = DeterministicSellkeNoise(; dwell_mode = :stratified)
        us_c1 = [draw_uniform(n_det, LANE_DWELL, pack_entity_id(1, k), 0, 1) for k in 1:64]
        @test abs(sum(us_c1) / 64 - 0.5) < 0.02

        # Bounds validation
        @test_throws ArgumentError Sellke._det_draw_index(pack_entity_id(0, 1 << 28), 0, 1)
    end

    # -----------------------------------------------------------------------
    # R9-H2, R9-M4, R9-L2: Strict GaussianSellkeNoise, census whitelist, OrderStat S0+1 fix
    # -----------------------------------------------------------------------
    @testset "R9-H2 & R9-M4 & R9-L2: GaussianSellkeNoise strictness, census & OrderStat" begin
        sir = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> 2I
            γ, I --> R
        end
        u0 = [:S => 10, :I => 2, :R => 0]
        p_high = [:β => 4.0, :γ => 0.1, :N => 12.0]
        prob_hi = SellkeProblem(sir, u0, (0.0, 40.0), p_high)

        # R9-M4: OrderStat must NOT draw a spurious S0+1 threshold when S hits 0
        dims = gaussian_noise_dim(prob_hi)
        gn_strict = GaussianSellkeNoise(zeros(Float64, dims.total_dim), dims; strict = true)
        sol_hi = solve(prob_hi, SellkeOrderStat(); noise = gn_strict)
        @test sol_hi[:S][end] == 0

        # R9-H2: strict=true rejects unmapped lanes and philox_word directly
        @test_throws ArgumentError draw_uniform(gn_strict, LANE_HET_SUS, 1, 0, 1)
        @test_throws ArgumentError draw_exp(gn_strict, LANE_REENTRY, 1, 0, 1)
        @test_throws ArgumentError philox_word(gn_strict, LANE_PERM, UInt64(1), UInt64(0), 1)

        # R9-H2: LANE_DWELL sub_id between n_sub_comp+1 and 999 must NOT collide with external 1001
        gn_sub = GaussianSellkeNoise(zeros(Float64, 200), 10, 150;
                                     n_founders = 2, n_classes = 1, class_stride = 5,
                                     n_agents = 10, n_stages = 1, n_sub_comp = 1, n_sub_ext = 2)
        @test Sellke._gaussian_coord(gn_sub, LANE_DWELL, 1, 1, 1) > 0
        @test Sellke._gaussian_coord(gn_sub, LANE_DWELL, 1, 2, 1) == 0
        @test Sellke._gaussian_coord(gn_sub, LANE_DWELL, 1, 1001, 1) > 0
        @test Sellke._gaussian_coord(gn_sub, LANE_DWELL, 1, 1003, 1) == 0

        # R9-H2: Reject non-Gaussian-tape solvers in ncp_elliptical_slice / ncp_smc
        obs_ll = sol -> -0.1 * (sol[:R][end] - 8.0)^2
        priors = [:β => Uniform(0.2, 3.0)]
        @test_throws ArgumentError ncp_elliptical_slice(prob_hi, priors, obs_ll;
                                                        alg = SellkeChainBinomial(), n_samples = 8, burnin = 2)
        @test_throws ArgumentError ncp_elliptical_slice(prob_hi, priors, obs_ll;
                                                        alg = DeterministicSellke(), n_samples = 8, burnin = 2)
        @test_throws ArgumentError ncp_smc(prob_hi, priors, obs_ll;
                                           alg = SellkeFinalSize(), n_particles = 16)

        # R9-H2: Statically reject StatePulse (:pulse) and carry_autonomous (:carry) interventions
        iv_pulse = InterventionProgram([transfer_pop(:S => :R, 3; at = 5.0, id = :vax)])
        prob_pulse = SellkeProblem(sir, u0, (0.0, 20.0), [:β => 0.6, :γ => 0.2, :N => 12.0];
                                   interventions = iv_pulse)
        @test_throws ArgumentError ncp_elliptical_slice(prob_pulse, priors, obs_ll;
                                                        n_samples = 8, burnin = 2)

        iv_carry = [ScheduledIntervention(5.0, [:γ => 0.4]; carry_autonomous = true)]
        prob_carry = SellkeProblem(sir, u0, (0.0, 20.0), [:β => 0.6, :γ => 0.2, :N => 12.0];
                                   interventions = iv_carry)
        @test_throws ArgumentError ncp_elliptical_slice(prob_carry, priors, obs_ll;
                                                        n_samples = 8, burnin = 2)

        # R9-L2: discrete_episode_mcmc input validation & kwargs forwarding
        prob_d = SellkeProblem(sir, [:S => 15, :I => 2, :R => 0], (0.0, 10.0), [:β => 0.5, :γ => 0.2, :N => 17.0])
        @test_throws ArgumentError discrete_episode_mcmc(prob_d, priors, obs_ll; n_samples = 2, burnin = 1)
        @test_throws ArgumentError discrete_episode_mcmc(prob_d, priors, obs_ll; n_samples = 6, burnin = -1)
        res_dm = discrete_episode_mcmc(prob_d, priors, obs_ll;
                                       dt = 1.0, hazard_mode = :exp_survival, within_step = :ordered,
                                       n_samples = 6, burnin = 2, seed = 7)
        @test size(res_dm.samples) == (6, 1)
    end

    # -----------------------------------------------------------------------
    # R9-H9: Exact upper-tail Gaussian exponential transform (no 34.54 cap!)
    # -----------------------------------------------------------------------
    @testset "R9-H9: Exact upper-tail draw_exp & inverse-Sellke reconstruction" begin
        for Dk in (1e-6, 0.5, 5.0, 35.0, 50.0, 80.0)
            z_val = Float64(Distributions.invlogccdf(Distributions.Normal(), -Dk))
            gn = GaussianSellkeNoise([z_val, 0.0], 1, 1; n_founders = 1, class_stride = 1)
            e_got = draw_exp(gn, LANE_Q_ORD, 1, 0, 1)
            @test isapprox(e_got, Dk; rtol = 1e-12, atol = 1e-12)
        end
    end

    # -----------------------------------------------------------------------
    # R9-H3: compare_interventions shares LANE_Q_IND under StatePulse
    # -----------------------------------------------------------------------
    @testset "R9-H3: compare_interventions pulse vaccination coupling parity" begin
        sir = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> 2I
            γ, I --> R
        end
        u0 = [:S => 195, :I => 5, :R => 0]
        p = [:β => 0.35, :γ => 0.14, :N => 200.0]
        prob_base = SellkeProblem(sir, u0, (0.0, 60.0), p)
        iv_vax = InterventionProgram([transfer_pop(:S => :R, 60; at = 10.0, id = :vax)])
        prob_vax = remake(prob_base; interventions = iv_vax)

        cf = compare_interventions(prob_base, prob_vax, sol -> Float64(195 - sol[:S][end]);
                                   n_replicates = 120, seed = 42)
        @test cf.corr > 0.70
        @test cf.vrf > 3.0
    end

    # -----------------------------------------------------------------------
    # R9-H4: centered_da_mcmc / asis_sellke_mcmc reject prob.kwargs saveat
    # -----------------------------------------------------------------------
    @testset "R9-H4: centered_da_mcmc rejects prob.kwargs saveat" begin
        sir = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_sv = SellkeProblem(sir, [:S => 20, :I => 2, :R => 0], (0.0, 15.0),
                                [:β => 0.5, :γ => 0.2, :N => 22.0]; saveat = 1.0)
        obs_ll = sol -> -0.1 * (sol[:R][end] - 10.0)^2
        @test_throws ArgumentError centered_da_mcmc(prob_sv, [:β => Uniform(0.1, 1.5)], obs_ll;
                                                    n_samples = 6, burnin = 2)
        @test_throws ArgumentError asis_sellke_mcmc(prob_sv, [:β => Uniform(0.1, 1.5)], obs_ll;
                                                    n_samples = 6, burnin = 2)
    end

    # -----------------------------------------------------------------------
    # R9-H5: Complete SIR stoichiometry, I-->∅, Waning SEIR, dwell-changing param
    # -----------------------------------------------------------------------
    @testset "R9-H5: SIR reduction validation, I-->∅, Waning SEIR & dwell param" begin
        # Wrong stoichiometry: S + I --> R + I (moves S to R instead of I!)
        bad_stoich = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> R + I
            γ, I --> R
        end
        prob_bad = SellkeProblem(bad_stoich, [:S => 50, :I => 2, :R => 0], (0.0, 20.0),
                                 [:β => 0.5, :γ => 0.2, :N => 52.0])
        @test_throws ArgumentError rare_event_final_size(prob_bad, 5; n_samples = 20)
        @test_throws ArgumentError continuum_sellke(prob_bad; dt = 0.5)

        # Non-conserved denominator β/(S+I) when R exists
        noncons = @sellke_network begin
            @parameters β γ
            β / (S + I), S + I --> 2I
            γ, I --> R
        end
        prob_nc = SellkeProblem(noncons, [:S => 50, :I => 2, :R => 0], (0.0, 20.0),
                                [:β => 0.5, :γ => 0.2])
        @test_throws ArgumentError rare_event_final_size(prob_nc, 5; n_samples = 20)
        @test_throws ArgumentError continuum_sellke(prob_nc; dt = 0.5)

        # Valid SIR with I --> ∅ (no absorbing R compartment)
        sir_open_exit = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> 2I
            γ, I --> ∅
        end
        prob_noR = SellkeProblem(sir_open_exit, [:S => 98, :I => 2], (0.0, 40.0),
                                 [:β => 0.5, :γ => 0.2, :N => 100.0])
        cs_noR = continuum_sellke(prob_noR; dt = 0.1)
        @test isapprox(cs_noR.β_eff, 0.5; rtol = 1e-10)
        re_noR = rare_event_final_size(prob_noR, 10; method = :rb_plain, n_samples = 200, seed = 3)
        @test 0.0 < re_noR.prob < 1.0

        # Non-conserved β/(S+I) with I --> ∅ must be rejected
        noncons_noR = @sellke_network begin
            @parameters β γ
            β / (S + I), S + I --> 2I
            γ, I --> ∅
        end
        prob_nc_noR = SellkeProblem(noncons_noR, [:S => 50, :I => 2], (0.0, 20.0),
                                    [:β => 0.5, :γ => 0.2])
        @test_throws ArgumentError continuum_sellke(prob_nc_noR; dt = 0.5)

        # Waning solver must reject SEIR (latent stage E -> I) instead of folding E0 into I0
        seir_wan = @sellke_network begin
            @parameters β σ γ ω N
            @susceptibility R(a) = 1 - exp(-ω * a)
            β / N, S + I --> E + I
            σ, E --> I
            γ, I --> R
        end
        prob_seir_w = SellkeProblem(seir_wan, [:S => 45, :E => 3, :I => 2, :R => 0], (0.0, 20.0),
                                    [:β => 0.5, :σ => 0.3, :γ => 0.2, :ω => 0.05, :N => 50.0])
        @test_throws ArgumentError solve(prob_seir_w, SellkeWaning())

        # rare_event_exceedance_posterior must reject parameter that alters dwell_dist
        coupled_param = @sellke_network begin
            @parameters β N
            β / N, S + I --> 2I
            β, I --> R
        end
        prob_cp = SellkeProblem(coupled_param, [:S => 30, :I => 1, :R => 0], (0.0, 20.0),
                                [:β => 0.5, :N => 31.0])
        @test_throws ArgumentError rare_event_exceedance_posterior(prob_cp, 5, Uniform(0.2, 1.0);
                                                                   param = :β, n_samples = 50)
    end

    # -----------------------------------------------------------------------
    # R9-H6 & R9-M7: score_function_gradient boundary & domain guards
    # -----------------------------------------------------------------------
    @testset "R9-H6 & R9-M7: score_function_gradient guards" begin
        sir = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> 2I
            γ, I --> R
        end
        # Support-changing boundary β = 0.0 must throw DomainError
        prob_zero = SellkeProblem(sir, [:S => 10, :I => 2, :R => 0], (0.0, 5.0),
                                  [:β => 0.0, :γ => 0.2, :N => 12.0])
        @test_throws DomainError score_function_gradient(prob_zero, :β, sol -> Float64(10 - sol[:S][end]);
                                                         n_replicates = 20, seed = 1)

        # Infinite horizon tspan[2] = Inf must throw ArgumentError
        prob_inf = SellkeProblem(sir, [:S => 10, :I => 2, :R => 0], (0.0, Inf),
                                 [:β => 0.5, :γ => 0.2, :N => 12.0])
        @test_throws ArgumentError score_function_gradient(prob_inf, :β, sol -> Float64(10 - sol[:S][end]);
                                                           n_replicates = 10)

        # Interventions must throw ArgumentError
        iv = InterventionProgram([scale_param(:β, 0.5; during = (2.0, 5.0), id = :lock)])
        prob_iv = SellkeProblem(sir, [:S => 10, :I => 2, :R => 0], (0.0, 10.0),
                                [:β => 0.5, :γ => 0.2, :N => 12.0]; interventions = iv)
        @test_throws ArgumentError score_function_gradient(prob_iv, :β, sol -> Float64(10 - sol[:S][end]);
                                                           n_replicates = 10)
    end

    # -----------------------------------------------------------------------
    # R9-H7, R9-M5, R9-M6: Laplace near-fold, HIT, Weibull MGF & ODE sub-stepping
    # -----------------------------------------------------------------------
    @testset "R9-H7 & R9-M5 & R9-M6: Laplace near-fold, HIT, Weibull MGF & ODE" begin
        # Exact Codex near-fold counterexample
        m_mh = MultiHitThreshold(Gamma(3.0, 1.0))
        s0 = 0.9770200122667427
        i0 = 1.0 - s0
        scale_β = 13.500135
        res_fold = laplace_final_size_by_scale(m_mh, scale_β; s0 = s0, i0 = i0)
        @test isapprox(res_fold.total_hazard, 13.49822207; rtol = 1e-6)
        resid = scale_β * (s0 * (1.0 - survival_laplace(m_mh, res_fold.total_hazard)) + i0) - res_fold.total_hazard
        @test abs(resid) < 1e-10

        # R9-M5: herd_immunity_threshold rejects singular initial hazard even when R0 <= 1
        @test_throws ArgumentError herd_immunity_threshold(m_mh, 0.8)

        # R9-M5: dwell_laplace(Weibull(α > 1), s < 0) is finite and accurate (not false Inf!)
        dw_w = dwell_laplace(Weibull(1.1, 1.0), -1.2)
        @test isfinite(dw_w) && dw_w > 10.0
        # Cross-check Weibull(2, 1) MGF against exact closed-form: 1 - s * sqrt(π)/2 * exp(s^2/4) * erfc(s/2)
        s_neg = -1.5
        dw_w2 = dwell_laplace(Weibull(2.0, 1.0), s_neg)
        exact_w2 = 1.0 - s_neg * (sqrt(π) / 2.0) * exp(s_neg^2 / 4.0) * (2.0 - 2.0 * Distributions.cdf(Normal(), s_neg / sqrt(2.0)))
        @test isapprox(dw_w2, exact_w2; rtol = 1e-8)

        # R9-M6: laplace_sellke_ode handles infinite initial hazard (Weibull shape < 1) without InexactError
        ode_w = laplace_sellke_ode(MultiHitThreshold(Weibull(0.5, 1.0)), 0.4, 0.2, (0.0, 5.0);
                                   S0 = 0.99, I0 = 0.01, dt = 0.2)
        @test all(isfinite, ode_w.S) && all(isfinite, ode_w.I)
    end

    # -----------------------------------------------------------------------
    # R9-H8 & R9-M9: Volterra FLLN exact cycle solve, FCLT rejection, Dirac tie guard
    # -----------------------------------------------------------------------
    @testset "R9-H8 & R9-M9: Volterra cycles & coincident Dirac competing exits" begin
        cyc = @sellke_network begin
            @parameters k θ
            ~ Gamma(k, θ), A --> B
            ~ Gamma(k, θ), B --> A
        end
        # Stiff resolved cycle (p_mid[1] ≈ 0.96, where 12 fixed-point sweeps previously dropped >40% mass)
        prob_cyc = SellkeProblem(cyc, [:A => 50, :B => 50], (0.0, 1.0), [:k => 2.0, :θ => 0.01])
        flln_cyc = to_volterra_flln(prob_cyc; dt = 0.1)
        tot_mass = [sum(u) for u in flln_cyc.u]
        @test maximum(abs.(tot_mass .- 100.0)) < 1e-10
        @test_throws ArgumentError to_volterra_fclt(prob_cyc; dt = 0.1, n_paths = 16)

        # Severely under-resolved cycle (dwell 0.002 vs dt = 0.1 => singular within-step matrix) throws clearly
        prob_cyc_ultra = SellkeProblem(cyc, [:A => 50, :B => 50], (0.0, 1.0), [:k => 2.0, :θ => 0.001])
        @test_throws ArgumentError to_volterra_flln(prob_cyc_ultra; dt = 0.1)
        flln_cyc_fine = to_volterra_flln(prob_cyc_ultra; dt = 0.005)
        @test maximum(abs.([sum(u) for u in flln_cyc_fine.u] .- 100.0)) < 1e-10

        # R9-M9: Competing Dirac exits with coincident atoms rejected
        comp_dirac = @sellke_network begin
            @parameters d
            ~ Dirac(d), I --> R1
            ~ Dirac(d), I --> R2
        end
        prob_cd = SellkeProblem(comp_dirac, [:I => 20, :R1 => 0, :R2 => 0], (0.0, 5.0), [:d => 2.0])
        @test !can_convert_volterra(prob_cd)
        @test_throws ArgumentError to_volterra_flln(prob_cd; dt = 0.2)
    end

    # -----------------------------------------------------------------------
    # R9-M3 & R9-L5: Irregular bin_edges preservation & PrevalenceSurvey species check
    # -----------------------------------------------------------------------
    @testset "R9-M3 & R9-L5: observe bin_edges & PrevalenceSurvey species validation" begin
        sir = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(sir, [:S => 50, :I => 3, :R => 0], (0.0, 20.0),
                             [:β => 0.4, :γ => 0.15, :N => 53.0])
        sol = solve(prob, SellkeOrderStat(); seed = 5)
        irreg_edges = [0.0, 2.0, 3.0, 10.0, 20.0]
        obs_m = PoissonReporting(0.5)
        obs_d = observe(obs_m, sol; times = irreg_edges, mode = :incidence, rng = MersenneTwister(1))
        @test obs_d.bin_edges == irreg_edges
        resolved = Sellke._resolve_obs_times(prob, obs_m, obs_d, obs_d.counts, :incidence)
        @test resolved == irreg_edges

        ps = PrevalenceSurvey(20; species = :I)
        @test_throws ArgumentError observation_loglikelihood(ps, sol, [1, 2]; times = [2.0, 5.0], species = :S)
    end

    # -----------------------------------------------------------------------
    # R9-M8: retrospective_counterfactual guards (@flow, non-fresh IC, sampled sol)
    # -----------------------------------------------------------------------
    @testset "R9-M8: retrospective_counterfactual domain guards" begin
        sir = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(sir, [:S => 40, :I => 3, :R => 0], (0.0, 20.0),
                             [:β => 0.4, :γ => 0.15, :N => 43.0])
        iv_alt = InterventionProgram([scale_param(:β, 0.5; during = (5.0, 20.0), id = :lock)])

        # Sampled solution rejected unless allow_approximate_ages = true
        sol_samp = solve(prob, SellkeIndividual(); saveat = 1.0, save_events = true, seed = 2)
        @test_throws ArgumentError retrospective_counterfactual(prob, sol_samp, 5.0, iv_alt,
                                                                s -> Float64(40 - s[:S][end]); n_replicates = 10)
        r_approx = retrospective_counterfactual(prob, sol_samp, 5.0, iv_alt,
                                                s -> Float64(40 - s[:S][end]);
                                                n_replicates = 10, allow_approximate_ages = true)
        @test isfinite(r_approx.counterfactual.mean_diff)

        # @flow model rejected
        flow_rn = @sellke_network begin
            @parameters β γ α δ N
            @flow c(t) = 0.0 => α * (I / N) * (1 - c) - δ * c
            β * (1 - c) / N, S + I --> 2I
            γ, I --> R
        end
        prob_fl = SellkeProblem(flow_rn, [:S => 40, :I => 3, :R => 0], (0.0, 20.0),
                                [:β => 0.4, :γ => 0.15, :α => 0.2, :δ => 0.1, :N => 43.0])
        sol_fl = solve(prob_fl, SellkeHybrid(); save_events = true, seed = 2)
        @test_throws ArgumentError retrospective_counterfactual(prob_fl, sol_fl, 5.0, iv_alt,
                                                                s -> Float64(40 - s[:S][end]); n_replicates = 10)

        # GrowthAge initial condition rejected unless allow_approximate_ages = true
        sir_nm = @sellke_network begin
            @parameters β N
            β / N, S + I --> 2I
            ~ Gamma(3.0, 2.0), I --> R
        end
        prob_ga = SellkeProblem(sir_nm, [:S => 40, :I => 3, :R => 0], (0.0, 20.0),
                                [:β => 0.4, :N => 43.0]; initial_condition = GrowthAge(0.1))
        sol_ga = solve(prob_ga, SellkeIndividual(); save_events = true, seed = 2)
        @test_throws ArgumentError retrospective_counterfactual(prob_ga, sol_ga, 5.0, iv_alt,
                                                                s -> Float64(40 - s[:S][end]); n_replicates = 10)
    end

    # -----------------------------------------------------------------------
    # R9-L1: Negative integer seeds handled safely everywhere
    # -----------------------------------------------------------------------
    @testset "R9-L1: Negative integer seeds accepted cleanly" begin
        sir = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(sir, [:S => 20, :I => 2, :R => 0], (0.0, 10.0),
                             [:β => 0.4, :γ => 0.2, :N => 22.0])
        @test isfinite(coupled_fd_gradient(prob, :β, sol -> Float64(20 - sol[:S][end]);
                                           n_replicates = 10, seed = -7).gradient)
        @test isfinite(auxiliary_path_gradient(prob, :β, u -> Float64(20 - u[1]);
                                               n_replicates = 10, seed = -7).gradient)
        @test isfinite(to_volterra_fclt(prob; dt = 0.5, n_paths = 8, seed = -7).mean[:I][end])
        @test isfinite(verify_discrete_dkw_coverage(20, 2, 0.4, 0.2, 5; n_replicates = 10, seed = -7).empirical_coverage)
        @test isfinite(discrete_score_gradient(20, 2, 0.4, 0.2, 5; param = :β, n_replicates = 10, seed = -7).gradient)
        @test isfinite(discrete_weak_derivative_gradient(20, 2, 0.4, 0.2, 5; param = :β, n_replicates = 10, seed = -7).gradient)
        @test isfinite(sellke_sobol(prob, [:β => Uniform(0.2, 0.6)], sol -> Float64(20 - sol[:S][end]);
                                    n_samples = 16, seed = -7, bootstrap = 0).total_mean)
    end

end
