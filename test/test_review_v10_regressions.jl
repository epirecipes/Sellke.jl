using Test
using Catalyst
using Distributions
using Random
using SciMLBase
using Sellke

@testset "Round 10 Review Regressions" begin

    # -----------------------------------------------------------------------
    # R10-C1: QuadratureInversion with @infectivity kernel
    # -----------------------------------------------------------------------
    @testset "R10-C1: QuadratureInversion with @infectivity kernel" begin
        rn = @sellke_network begin
            @parameters β N
            @infectivity I(τ) = exp(-0.5 * τ)
            β / N, S + I --> 2I
            ~ Gamma(2.0, 2.0), I --> R
        end
        prob = SellkeProblem(rn, [:S => 40, :I => 2, :R => 0], (0.0, 20.0), [:β => 0.6, :N => 42.0])
        sol = solve(prob, SellkeHybrid(QuadratureInversion()); seed = 1)
        @test sol.retcode === SciMLBase.ReturnCode.Success
        @test sol[:S][end] <= 40
        @test sum(sol.u[end]) == 42
    end

    # -----------------------------------------------------------------------
    # R10-C2: Probability-1 MultiLayer local edge + β_global > 0
    # -----------------------------------------------------------------------
    @testset "R10-C2: MultiLayer p_pair == 1.0 with β_global > 0 in SellkeDiscrete" begin
        ml = MultiLayer(10, [(groups = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]], β = 2.0, freq_dep = true)];
                        β_global = 0.5)
        sir = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(sir, [:S => 9, :I => 1, :R => 0], (0.0, 20.0), [:β => 1.0, :γ => 0.2])
        sol = solve(prob, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability,
                                         contact = ml, initial_infected = [1]); seed = 1)
        @test sol.retcode === SciMLBase.ReturnCode.Success
        # Node 2 has probability-1 transmission from node 1 at step 1!
        @test sol[:S][2] <= 8
        @test sol[:S][end] < 9
    end

    # -----------------------------------------------------------------------
    # R10-H1: DeterministicSellkeNoise dispersion, step > 256, and LANE_Q_IND sub_id
    # -----------------------------------------------------------------------
    @testset "R10-H1: DeterministicSellkeNoise competing dispersion, >256 steps, multi-group Q_IND" begin
        # 1. Competing risks dispersion (Codex H1): P(A) = 0.8, P(B) = 0.2
        rn_comp = @sellke_network begin
            ~ Weibull(2.0, 1.0), I --> A
            ~ Weibull(2.0, 2.0), I --> B
        end
        p_comp = SellkeProblem(rn_comp, [:I => 1000, :A => 0, :B => 0], (0.0, 10.0), [])
        sol_comp = deterministic_sellke(p_comp)
        @test sol_comp[:I][end] == 0
        @test abs(sol_comp[:A][end] / 1000 - 0.8) < 0.03
        @test abs(sol_comp[:B][end] / 1000 - 0.2) < 0.03

        # 2. Competing dwell draws for same agent are genuinely distinct
        dn = DeterministicSellkeNoise(; dwell_mode = :stratified)
        us_sub = [draw_uniform(dn, LANE_DWELL, 1, k, 1) for k in (1, 2, 3, 4)]
        @test length(unique(round.(us_sub; digits = 6))) == 4

        # 3. Step > 256 no longer crashes (heterogeneous susceptibility S0 = 300)
        rn_het = @sellke_network begin
            @species S(t) [susceptibility = Gamma(2.0, 0.5)] I(t) R(t)
            0.01, S + I --> 2I
            1.0, I --> R
        end
        p_het = SellkeProblem(rn_het, [:S => 300, :I => 2, :R => 0], (0.0, 5.0), [])
        sol_het = deterministic_sellke(p_het)
        @test sol_het.retcode === SciMLBase.ReturnCode.Success
        @test sum(sol_het.u[end]) == 302

        # 4. Labelled permutation with S0 = 300
        rn_sir = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> 2I
            γ, I --> R
        end
        p_lab = SellkeProblem(rn_sir, [:S => 300, :I => 5, :R => 0], (0.0, 10.0),
                              [:β => 0.4, :γ => 0.2, :N => 305.0]; equivalence = :labelled)
        sol_lab = deterministic_sellke(p_lab)
        @test sol_lab.retcode === SciMLBase.ReturnCode.Success

        # 5. Multiple driven exit groups (Claude H4): S --> V vaccinations must occur in :individual mode
        rn_vac = @sellke_network begin
            @parameters β γ ν
            β / (S + I + R + V), S + I --> 2I
            γ, I --> R
            ν, S --> V
        end
        p_vac = SellkeProblem(rn_vac, [:S => 200, :I => 5, :R => 0, :V => 0], (0.0, 100.0),
                              [:β => 0.5, :γ => 0.25, :ν => 0.01])
        sol_vac = deterministic_sellke(p_vac; engine = :individual)
        @test sol_vac[:V][end] > 10
    end

    # -----------------------------------------------------------------------
    # R10-H2 & R10-H3 & R10-M8: Laplace Weibull quadrature, fold root, frailty diagnostic
    # -----------------------------------------------------------------------
    @testset "R10-H2, R10-H3, R10-M8: Laplace Weibull, MultiHit fold, Frailty diagnostic" begin
        # R10-H2: Sharp Weibull(100, 1) and Weibull(1.5, 1)
        d100 = Weibull(100.0, 1.0)
        lt100 = dwell_laplace(d100, 1e-6)
        @test 0.999998 < lt100 <= 1.0
        @test isapprox(branching_extinction_prob(d100, 2.0), 0.206382; atol = 1e-3)
        @test isapprox(euler_lotka_r(d100, 2.0), 1.602576; atol = 1e-3)

        d15 = Weibull(1.5, 1.0)
        @test dwell_laplace(d15, 1e-6) <= 1.0
        @test isapprox(dwell_laplace(d15, 1e-6), 1.0 - 1e-6 * mean(d15); atol = 1e-9)

        # Negative s for Weibull(2, 1): exact closed form E[exp(1.5 T)] = 1 + 0.75 * sqrt(pi) * exp(9/16) * erfc(-0.75)
        d2 = Weibull(2.0, 1.0)
        ref_neg = 4.992237385095097
        @test isapprox(dwell_laplace(d2, -1.5), ref_neg; rtol = 1e-12)

        # R10-H3: MultiHit fold equilibrium selection
        m = MultiHitThreshold(Gamma(2, 1))
        A = exp(0.5) / 0.5
        B = 0.5 - (exp(0.5) - 1.5) / 0.5 - 1e-7
        res_fold = laplace_final_size_by_scale(m, A + B; s0 = A / (A + B), i0 = B / (A + B))
        @test isapprox(res_fold.total_hazard, 0.4995528863670674; atol = 1e-5)
        @test isapprox(res_fold.final_size, 0.08485586750083159; atol = 1e-5)

        # R10-M8: Grid-resolution invariance of diagnose_frailty_vs_multihit
        H_coarse = range(0.0, 2.0; length = 11)
        H_fine = range(0.0, 2.0; length = 10001)
        d_coarse = diagnose_frailty_vs_multihit(H_coarse, exp.(-H_coarse.^2))
        d_fine = diagnose_frailty_vs_multihit(H_fine, exp.(-H_fine.^2))
        @test d_coarse.classification === :multihit_violation
        @test d_fine.classification === :multihit_violation
        @test d_fine.frac_increasing > 0.99
    end

    # -----------------------------------------------------------------------
    # R10-H4, R10-H5, R10-H15, R10-M6, R10-L1, R10-L4: Gaussian NCP Inference
    # -----------------------------------------------------------------------
    @testset "R10-H4/H5/H15/M6/L1/L4: NCP inference validation & Gaussian Exponential dwell" begin
        sir = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> 2I
            γ, I --> R
        end
        p = SellkeProblem(sir, [:S => 10, :I => 2, :R => 0], (0.0, 10.0), [:β => 0.6, :γ => 0.2, :N => 12.0])
        ll0 = s -> 0.0

        # R10-H4: Reject forwarded noise/seed/replicate kwargs
        @test_throws ArgumentError ncp_smc(p, [:β => Uniform(0.5, 0.7)], ll0;
                                           n_particles = 16, noise = SellkeNoise(1, 1))
        @test_throws ArgumentError ncp_elliptical_slice(p, [:β => Uniform(0.5, 0.7)], ll0;
                                                        n_samples = 4, burnin = 1, noise = SellkeNoise(1, 1))
        @test_throws ArgumentError discrete_episode_mcmc(p, [:β => Uniform(0.5, 0.7)], ll0;
                                                         n_samples = 4, burnin = 1, noise = SellkeNoise(1, 1))

        # R10-H5: Reject discrete priors
        @test_throws ArgumentError ncp_smc(p, [:β => DiscreteUniform(1, 2)], ll0; n_particles = 16)
        @test_throws ArgumentError ncp_elliptical_slice(p, [:β => DiscreteUniform(1, 2)], ll0;
                                                        n_samples = 4, burnin = 1)
        @test_throws ArgumentError centered_da_mcmc(p, [:β => DiscreteUniform(1, 2)], ll0;
                                                    n_samples = 4, burnin = 1)

        # R10-L4: Reject nonpositive max_temps
        @test_throws ArgumentError ncp_smc(p, [:β => Uniform(0.1, 1.0)], s -> -3.0;
                                           n_particles = 16, max_temps = 0)

        # R10-M6: Reject truncated trajectories (MaxIters) in inference
        p_fast = SellkeProblem(sir, [:S => 10, :I => 2, :R => 0], (0.0, 100.0), [:β => 4.0, :γ => 0.2, :N => 12.0])
        @test_throws ErrorException ncp_smc(p_fast, [:β => Uniform(3.0, 4.0)], ll0;
                                            n_particles = 16, maxevents = 1)

        # R10-H15: Reject SellkeRTC, SellkeNetwork, structured SellkeDiscrete, and multi-outcome centered_da_mcmc
        @test_throws ArgumentError ncp_smc(p, [:β => Uniform(0.5, 0.7)], ll0;
                                           alg = SellkeRTC(), n_particles = 16)
        p2 = SellkeProblem(sir, [:S => 1, :I => 1, :R => 0], (0.0, 10.0), [:β => 0.6, :γ => 0.2, :N => 2.0])
        alg_net = SellkeNetwork(NetworkContact([0.0 1.0; 1.0 0.0]); initial_infected = [1])
        @test_throws ArgumentError ncp_smc(p2, [:β => Uniform(0.5, 0.7)], ll0;
                                           alg = alg_net, n_particles = 16)
        rn_mo = @sellke_network begin
            @parameters β1 β2 γ N
            β1 / N, S + I1 --> 2I1
            β2 / N, S + I1 --> I2 + I1
            γ, I1 --> R
            γ, I2 --> R
        end
        p_mo = SellkeProblem(rn_mo, [:S => 10, :I1 => 2, :I2 => 0, :R => 0], (0.0, 10.0),
                             [:β1 => 0.4, :β2 => 0.2, :γ => 0.2, :N => 12.0])
        @test_throws ArgumentError centered_da_mcmc(p_mo, [:β1 => Uniform(0.1, 0.8)], ll0;
                                                    n_samples = 4, burnin = 1)

        # R10-L1: Gaussian draw_dwell(Exponential) matches draw_exp without tail clipping
        g = GaussianSellkeNoise(fill(10.0, 4), 1, 3; strict = true)
        @test isapprox(draw_dwell(g, Exponential(), 1, 0, 1), draw_exp(g, LANE_DWELL, 1, 0, 1); rtol = 1e-12)
        @test draw_dwell(g, Exponential(), 1, 0, 1) > 50.0
    end

    # -----------------------------------------------------------------------
    # R10-H6 & R10-H7: Volterra counters & competing Dirac ordering
    # -----------------------------------------------------------------------
    @testset "R10-H6 & R10-H7: Volterra autonomous counters & competing Dirac ordering" begin
        rn_cnt = @sellke_network begin
            1.0, S + I --> 2I
            1.0, I --> R + C
        end
        p_cnt = SellkeProblem(rn_cnt, [:S => 0, :I => 10, :R => 0, :C => 0], (0.0, 1.0), [];
                              counter_species = [:C])
        flln = to_volterra_flln(p_cnt; dt = 0.02)
        @test isapprox(flln.u[end][4], flln.u[end][3]; atol = 1e-10)
        @test isapprox(flln.u[end][4], 10.0 * (1.0 - exp(-1.0)); atol = 1e-2)
        fclt = to_volterra_fclt(p_cnt; dt = 0.02, n_paths = 5, seed = 1)
        @test isapprox(fclt.mean[:C][end], fclt.mean[:R][end]; atol = 1e-10)

        # R10-H7: Distinct competing Dirac atoms in same grid cell
        rn_dir = @sellke_network begin
            ~ Dirac(1.01), I --> R1
            ~ Dirac(1.02), I --> R2
        end
        p_dir = SellkeProblem(rn_dir, [:I => 20, :R1 => 0, :R2 => 0], (0.0, 2.0), [])
        flln_d = to_volterra_flln(p_dir; dt = 0.05)
        @test isapprox(flln_d.u[end][2], 20.0; atol = 1e-12)
        @test isapprox(flln_d.u[end][3], 0.0; atol = 1e-12)
        fclt_d = to_volterra_fclt(p_dir; dt = 0.05, n_paths = 10, seed = 1)
        @test isapprox(fclt_d.sd[:R1][end], 0.0; atol = 1e-12)
        @test isapprox(fclt_d.sd[:R2][end], 0.0; atol = 1e-12)
    end

    # -----------------------------------------------------------------------
    # R10-H8, R10-L3, R10-L8, R10-L9, R10-M4: Waning fixes
    # -----------------------------------------------------------------------
    @testset "R10-H8/L3/L8/L9/M4: Waning zero rate, zero duration, N scaling, saveat" begin
        w0 = ExponentialWaning(0.0)
        eq = waning_endemic_equilibrium(2.0, Exponential(), w0)
        @test eq.R0_reinf == 0.0
        @test !eq.endemic
        @test eq.I_star == 0.0

        wf = waning_flln(2.0, Dirac(100.0), w0, (0.0, 3.0); dt = 0.5, a_max = 1.0,
                         S0 = 0.0, I0 = 0.5, R0_init = 0.5)
        @test all(x -> isapprox(x, 0.5; atol = 1e-12), wf.I)

        # Zero-duration waning_flln
        wf0 = waning_flln(2.0, Exponential(), ExponentialWaning(1.0), (0.0, 0.0))
        @test length(wf0.t) == 1 && wf0.t[1] == 0.0

        # Extra absorbing compartment V does not inflate SellkeWaning β
        rn_wv = @sellke_network begin
            @parameters β γ N
            @susceptibility R(a) = 1 - exp(-0.05 * a)
            β / N, S + I --> 2I
            γ, I --> R
            0.0, V --> V
        end
        p_wv = SellkeProblem(rn_wv, [:S => 90, :I => 10, :R => 0, :V => 20], (0.0, 10.0),
                             [:β => 0.4, :γ => 0.2, :N => 100.0]; noise = QMCSellkeNoise(1; shift_seed = 7))
        sol_wv = solve(p_wv, SellkeWaning(); replicate = 2, saveat = [0.0, 5.0, 10.0, 50.0])
        @test sol_wv.t[end] <= 10.0
        @test sol_wv.noise isa QMCSellkeNoise
        @test sol_wv.noise.replicate == UInt64(2)
    end

    # -----------------------------------------------------------------------
    # R10-H9, R10-H10, R10-H13, R10-M3, R10-M4, R10-M7: SIR extraction, @branch, continuum_sellke, QMC
    # -----------------------------------------------------------------------
    @testset "R10-H9/H10/H13/M3/M4/M7: SIR guards, @branch blind spot, continuum & QMC" begin
        # R10-H9: Autonomous reinfection cycle I -> E -> I rejected
        rn_cyc = @sellke_network begin
            1.0, S + I --> 2I
            1.0, I --> E
            1.0, E --> I
        end
        p_cyc = SellkeProblem(rn_cyc, [:S => 1, :I => 1, :E => 0], (0.0, 20.0), [])
        @test_throws ArgumentError rare_event_final_size(p_cyc, 1; n_samples = 100)

        # R10-H10: Nonlinear (1 + (I-1)*(I-2)) rejected by both rare_events & continuum_sellke
        rn_nl = @sellke_network begin
            (1.0 + (I - 1.0) * (I - 2.0)), S + I --> 2I
            1.0, I --> R
        end
        p_nl = SellkeProblem(rn_nl, [:S => 1, :I => 3, :R => 0], (0.0, 1.0), [])
        @test_throws ArgumentError rare_event_final_size(p_nl, 1; n_samples = 100)
        @test_throws ArgumentError continuum_sellke(p_nl)

        # R10-H13: @branch compartment NOT treated as absorbing
        rn_br = @sellke_network begin
            0.5 / 100.0, S + I --> 2I
            0.2, I --> H
            @branch H begin
                0.5, ~ Gamma(2.0, 1.0), H --> S
                0.5, ~ Gamma(2.0, 1.0), H --> R
            end
        end
        p_br = SellkeProblem(rn_br, [:S => 95, :I => 5, :H => 0, :R => 0], (0.0, 20.0), [])
        @test_throws ArgumentError rare_event_final_size(p_br, 10; n_samples = 100)
        @test_throws ArgumentError continuum_sellke(p_br)
        # gaussian_noise_dim counts @branch compartments in n_stages
        rn_2br = @sellke_network begin
            0.5 / 100.0, S + I --> E + I
            @branch E begin
                0.8, ~ Gamma(2.0, 1.0), E --> I
                0.2, ~ Gamma(2.0, 1.0), E --> R
            end
            @branch I begin
                0.3, ~ Gamma(2.0, 1.0), I --> H
                0.7, ~ Gamma(2.0, 1.0), I --> R
            end
        end
        p_2br = SellkeProblem(rn_2br, [:S => 20, :E => 1, :I => 1, :H => 0, :R => 0], (0.0, 10.0), [])
        @test gaussian_noise_dim(p_2br).n_stages == 2

        # R10-M3: continuum_sellke rejects custom [threshold]
        rn_th = @sellke_network begin
            (1.0 * I, ~ Dirac(5.0)), S --> I
            1.0, I --> R
        end
        p_th = SellkeProblem(rn_th, [:S => 1, :I => 1, :R => 0], (0.0, 1.0), [])
        @test_throws ArgumentError continuum_sellke(p_th)

        # R10-M4: continuum_sellke excludes counters from N and R0_init
        rn_cc = @sellke_network begin
            1.0 / 3.0, S + I --> 2I
            1.0, I --> R + C
        end
        p_cc = SellkeProblem(rn_cc, [:S => 2, :I => 1, :R => 0, :C => 5], (0.0, 1.0), [];
                             counter_species = [:C])
        cs = continuum_sellke(p_cc)
        @test isapprox(cs.R[1], 0.0; atol = 1e-12)

        # R10-M7: qmc_ensemble rejects DeterministicSellke
        sir = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> 2I
            γ, I --> R
        end
        p_qmc = SellkeProblem(sir, [:S => 10, :I => 1, :R => 0], (0.0, 5.0), [:β => 1.0, :γ => 0.5, :N => 11.0])
        @test_throws ArgumentError qmc_ensemble(p_qmc, s -> s[:S][end], 16; alg = DeterministicSellke())
    end

    # -----------------------------------------------------------------------
    # R10-H11, R10-M5, R10-M11, R10-M19: Sensitivity & Counterfactuals
    # -----------------------------------------------------------------------
    @testset "R10-H11/M5/M11/M19: Counterfactual pulse, Sobol driven branch, compare_couplings" begin
        sir = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> 2I
            γ, I --> R
        end
        # R10-H11: Pulse at t_intervene not double-applied
        iv = InterventionProgram([transfer_pop(:S => :R, 3; at = 2.0)])
        p_iv = SellkeProblem(sir, [:S => 10, :I => 0, :R => 0], (0.0, 10.0),
                             [:β => 0.6, :γ => 0.2, :N => 10.0]; interventions = iv)
        s_obs = solve(p_iv, SellkeHybrid())
        rc = retrospective_counterfactual(p_iv, s_obs, 2.0, ScheduledIntervention[],
                                          x -> Float64(x[:S][end]); n_replicates = 4)
        @test rc.counterfactual.mean_base == 7.0
        @test rc.counterfactual.mean_alt == 7.0
        @test rc.counterfactual.mean_diff == 0.0

        # R10-M19: Explicit SellkeHybrid() preserves pulse VRF coupling
        p_base = SellkeProblem(sir, [:S => 195, :I => 5, :R => 0], (0.0, 50.0),
                               [:β => 0.45, :γ => 0.2, :N => 200.0])
        cf_exp = compare_interventions(p_base, nothing, InterventionProgram([transfer_pop(:S => :R, 50; at = 10.0)]),
                                       s -> Float64(195 - s[:S][end]);
                                       alg = SellkeHybrid(), n_replicates = 40, seed = 11)
        @test cf_exp.vrf > 2.0

        # R10-M5: Automatic Sobol includes :branch for multi-outcome driven exits
        rn_db = @sellke_network begin
            1.0, S + I --> A + I
            1.0, S + I --> B + I
        end
        p_db = SellkeProblem(rn_db, [:S => 1, :I => 1, :A => 0, :B => 0], (0.0, 50.0), [])
        sb = sellke_sobol(p_db, Pair{Symbol, Uniform{Float64}}[], s -> Float64(s[:A][end]);
                          n_samples = 64, bootstrap = 0, seed = 1)
        @test :branch in sb.factors
        idx_b = findfirst(==(:branch), sb.factors)
        @test sb.ST[idx_b] > 0.7

        # R10-M11: compare_couplings works with @infectivity kernel
        rn_ik = @sellke_network begin
            @parameters β N
            @infectivity I(τ) = exp(-0.3 * τ)
            β / N, S + I --> 2I
            ~ Gamma(2.0, 2.0), I --> R
        end
        p_ik1 = SellkeProblem(rn_ik, [:S => 20, :I => 2, :R => 0], (0.0, 15.0), [:β => 0.5, :N => 22.0])
        p_ik2 = remake(p_ik1; p = [:β => 0.3])
        rows = compare_couplings(p_ik1, p_ik2, u -> Float64(20 - u[1]);
                                 couplings = [:independent, :order_stat, :individual], n_replicates = 5)
        @test length(rows) == 3
    end

    # -----------------------------------------------------------------------
    # R10-H12, R10-M1, R10-M2, R10-L2, R10-L7 & Oracle P1
    # -----------------------------------------------------------------------
    @testset "R10-H12/M1/M2/L2/L7 & P1: Gradients & Oracles" begin
        sir = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> 2I
            γ, I --> R
        end
        # R10-H12: coupled_fd_gradient supports interventions & Inf horizon
        p_iv = SellkeProblem(sir, [:S => 20, :I => 2, :R => 0], (0.0, 20.0), [:β => 0.5, :γ => 0.2, :N => 22.0];
                             interventions = [ScheduledIntervention(5.0, [:β => 0.2])])
        g_iv = coupled_fd_gradient(p_iv, :γ, s -> Float64(s[:R][end]); n_replicates = 10, seed = 1)
        @test isfinite(g_iv.gradient)

        # R10-M1: Negative boundary derivative (1 - θ at θ = 1)
        rn_bd = @sellke_network begin
            @parameters θ
            (1.0 - θ), S + I --> 2I
            1.0, I --> R
        end
        p_bd = SellkeProblem(rn_bd, [:S => 1, :I => 1, :R => 0], (0.0, 1.0), [:θ => 1.0])
        ora = build_ctmc_oracle(p_bd)
        ex_sens = ctmc_sensitivity(ora, 1.0, :θ; f = u -> Float64(u[1]))
        @test isapprox(ex_sens.gradient, 1.0 - exp(-1.0); atol = 1e-10)
        aux_g = auxiliary_path_gradient(p_bd, :θ, u -> Float64(u[1]); n_replicates = 200, seed = 1)
        @test isapprox(aux_g.gradient, 1.0 - exp(-1.0); atol = 0.1)

        # R10-L7: auxiliary_path_gradient rejects infinite horizon
        p_inf = SellkeProblem(rn_bd, [:S => 1, :I => 1, :R => 0], (0.0, Inf), [:θ => 1.0])
        @test_throws ArgumentError auxiliary_path_gradient(p_inf, :θ, u -> Float64(u[1]); n_replicates = 5)

        # R10-M2: hybrid_saltation_sensitivity stability for tiny η
        hs = hybrid_saltation_sensitivity(1.0, 0.0, 1.0, 1e-9, 1.0, 0.0, 1.0)
        @test isapprox(hs.dt_star_dη, -0.5; atol = 1e-6)

        # R10-L2: randomized_cavity_gradient when all nodes initially infected
        cg = randomized_cavity_gradient(zeros(1, 1), [1.0], [1], 1.0; n_replicates = 4)
        @test cg.value == 0.0 && cg.gradient == 0.0

        # P1: Uniformization terminates cleanly at t = 200 without stalling
        p200 = ctmc_transient(ora, 200.0; method = :uniformization)
        @test isapprox(sum(p200), 1.0; atol = 1e-10)
    end

    # -----------------------------------------------------------------------
    # R10-H14, R10-H16, R10-M9..M18, R10-L5, R10-L6, R10-L10..L16
    # -----------------------------------------------------------------------
    @testset "R10-H14/H16/M9-M18/L5/L6/L10-L16: Remaining core fixes" begin
        # R10-H14: classify & final_size reject @susceptibility, and final_size accepts AbstractSellkeNoise
        rn_w = @sellke_network begin
            @parameters β γ N
            @susceptibility R(a) = 1 - exp(-0.05 * a)
            β / N, S + I --> 2I
            γ, I --> R
        end
        rep_w = classify(rn_w, [:β => 0.4, :γ => 0.2, :N => 100.0])
        @test rep_w.level !== :final_size
        @test_throws ArgumentError final_size(rn_w, [:S => 95, :I => 5, :R => 0], [:β => 0.4, :γ => 0.2, :N => 100.0])

        sir = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> 2I
            γ, I --> R
        end
        p_qfs = SellkeProblem(sir, [:S => 50, :I => 2, :R => 0], (0.0, Inf), [:β => 0.4, :γ => 0.2, :N => 52.0];
                              noise = QMCSellkeNoise(1; shift_seed = 2))
        fs = final_size(p_qfs)
        @test 0 <= fs.final_size[:S] <= 50

        # R10-L5: Documented QMCSellkeNoise(rep; shift_seed=...)
        qn = QMCSellkeNoise(1; shift_seed = 2)
        @test qn.replicate == UInt64(1) && qn.shift_seed == UInt64(2)

        # R10-L6: discrete_oracle_propagate accepts 3-arg (S, I, R) -> Real
        do_o = build_discrete_sir_oracle(1, 1, 0.2, 0.1)
        res3 = discrete_oracle_propagate(do_o, 1; f = (s, i, r) -> i)
        res1 = discrete_oracle_propagate(do_o, 1; f = st -> st[2])
        @test isapprox(res3.expectation, res1.expectation; atol = 1e-14)

        # R10-M9: observed_signal off-grid saveat replays exact events or errors without events
        p_obs = SellkeProblem(sir, [:S => 1, :I => 1, :R => 0], (0.0, 1.0), [:β => 1.0, :γ => 1.0, :N => 2.0])
        s_ev = solve(p_obs, SellkeOrderStat(); seed = 3, saveat = [0.0, 0.5], save_events = true)
        @test observed_signal(s_ev, [0.0, 1.0]; species = :R) == observed_signal(s_ev, [0.0, 1.0]; species = :I => :R)
        s_noev = solve(p_obs, SellkeOrderStat(); seed = 3, saveat = [0.0, 0.5], save_events = false)
        @test_throws ArgumentError observed_signal(s_noev, [0.0, 1.0]; species = :R)

        # R10-M12 & R19-H3: loglikelihood_jump_path(; net_jump=true) includes newly activated zero-pruned reaction sharing net,
        # while reaction-labeled (!net_jump) returns -Inf when the fired rx_1 now has rate 0
        rn_2d = @sellke_network begin
            @parameters β1 β2 γ N
            β1 / N, S + I1 --> I1 + E
            β2 / N, S + I2 --> I2 + E
            γ, E --> R
        end
        p_2d = SellkeProblem(rn_2d, [:S => 10, :I1 => 2, :I2 => 2, :E => 0, :R => 0], (0.0, 5.0),
                             [:β1 => 0.8, :β2 => 0.0, :γ => 0.1, :N => 14.0])
        s_2d = solve(p_2d, SellkeOrderStat(); seed = 1, save_events = true)
        ll_swap_net = loglikelihood_jump_path(s_2d, [:β1 => 0.0, :β2 => 0.8, :γ => 0.1, :N => 14.0]; net_jump = true)
        @test isfinite(ll_swap_net)
        @test loglikelihood_jump_path(s_2d, [:β1 => 0.0, :β2 => 0.8, :γ => 0.1, :N => 14.0]) == -Inf

        # R10-M13: DiscreteProblem(prob; dt) carries dt in kwargs
        dprob = DiscreteProblem(p_obs; dt = 0.1)
        @test dprob.kwargs[:dt] == 0.1

        # R10-M14: Network founders preserve zero-pruned driven classes (no negative u[S])
        rn_ve = @sellke_network begin
            @parameters β βr γ
            β, S + I --> 2I
            βr, R + I --> 2I
            γ, I --> R
        end
        p_ve = SellkeProblem(rn_ve, [:S => 6, :I => 1, :R => 3], (0.0, 10.0), [:β => 1.0, :βr => 0.0, :γ => 0.1])
        sol_ve = solve(p_ve, SellkeNetwork(complete_network(10)); seed = 1)
        @test all(u -> all(>=(0), u), sol_ve.u)

        # R10-M15: Transmission tree populated under exit_grouping = :combined with vaccination exit
        rn_tv = @sellke_network begin
            @parameters β ν γ N
            β / N, S + I --> 2I
            ν, S --> V
            γ, I --> R
        end
        p_tv = SellkeProblem(rn_tv, [:S => 30, :I => 3, :V => 0, :R => 0], (0.0, 20.0),
                             [:β => 0.8, :ν => 0.02, :γ => 0.2, :N => 33.0]; exit_grouping = :combined)
        sol_tv = solve(p_tv, SellkeIndividual(); seed = 1, save_transmission_tree = true)
        @test sol_tv.transmission_tree !== nothing
        @test length(sol_tv.transmission_tree.node_ids) > 3

        # R10-M16: Composite Markov surrogate exact mean sojourn & routing
        sr_comp = Sellke.surrogate_rates_composite([1.0], [Dirac(10.0)], [Exponential(10.0)])
        @test isapprox(sr_comp.mean_sojourn, 10.0 * (1.0 - exp(-1.0)); rtol = 1e-6)
        @test isapprox(sr_comp.branch_probs[1], exp(-1.0); rtol = 1e-6)
        @test isapprox(sr_comp.ext_probs[1], 1.0 - exp(-1.0); rtol = 1e-6)
        @test isapprox(sr_comp.ext_rates[1], 0.1; rtol = 1e-6)

        # R10-M17: Calendar-scale t0 = 20000 in SellkeDiscrete
        rn_cal = @sellke_network begin
            ~ Dirac(0.4), I --> R
        end
        p_cal = SellkeProblem(rn_cal, [:I => 10, :R => 0], (20000.0, 20001.0), [])
        sol_cal = solve(p_cal, SellkeDiscrete(; dt = 0.1))
        # After 4 steps (t = 20000.4), all 10 must have recovered (not deferred to 20000.5)
        @test sol_cal(20000.4)[2] == 10

        # R10-M18: Non-ASCII species name
        @test Sellke._species_symbol("I₁(t)") === :I₁

        # R10-L10: Partial remake(prob; u0 = [:I => 5]) preserves other species from prob.u0
        p_rem = remake(p_obs; u0 = [:I => 5])
        @test p_rem.u0 == [1, 5, 0]

        # R10-L11: build_epn handles tiny global rate without InexactError
        hh_tiny = Households(fill(1, 600); β_local = 0.0, β_global = 1e-22)
        epn_tiny = build_epn(hh_tiny, Exponential(1.0); noise = SellkeNoise(1, 1))
        @test epn_tiny.N == 600

        # R10-L14: Positional SellkeHybrid sorts interventions
        sh_pos = SellkeHybrid(CalendarTimeInversion(), nothing,
                              [ScheduledIntervention(8.0, [:β => 0.8]), ScheduledIntervention(2.0, [:β => 0.0])])
        @test sh_pos.interventions[1].time == 2.0 && sh_pos.interventions[2].time == 8.0

        # R10-L13: Hybrid maxevents on exact absorbing event returns Success and fills trailing saveat
        p_abs = SellkeProblem(sir, [:S => 0, :I => 1, :R => 0], (0.0, 20.0), [:β => 0.0, :γ => 2.0, :N => 1.0])
        sol_abs = solve(p_abs, SellkeHybrid(); maxevents = 1, saveat = [0.0, 10.0, 20.0], seed = 1)
        @test sol_abs.retcode === SciMLBase.ReturnCode.Success
        @test sol_abs.t == [0.0, 10.0, 20.0]

        # R10-H16: CHVInversion with [threshold] Dirac(28) does not silently drop crossings
        rn_chv = @sellke_network begin
            (1.0, ~ Dirac(28.0)), L --> A
        end
        p_chv = SellkeProblem(rn_chv, [:L => 5, :A => 0], (0.0, 35.0), [])
        for sd in 1:5
            s_chv = solve(p_chv, SellkeHybrid(CHVInversion()); seed = sd)
            @test s_chv[:L][end] == 0 && s_chv[:A][end] == 5
        end
    end
end
