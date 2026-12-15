using Test
using Catalyst
using Distributions
using Random
using Statistics
using SciMLBase
using Sellke

@testset "Round 13 Adversarial Review Regressions" begin
    @testset "R13-H1: Chronic (τ == Inf) autonomous occupants not resampled on parameter interventions" begin
        rn_base = @reaction_network begin
            β / N, S + I --> 2I
            γ,     I --> R
        end
        rn = with_sellke(rn_base; exits = [(:I => :R) => DiscreteNonParametric([2.0, Inf], [0.8, 0.2])])
        ivs = [ScheduledIntervention(Float64(k), :β => (isodd(k) ? 0.1 : 0.4)) for k in 1:6]
        prob = SellkeProblem(rn, [:S => 0, :I => 400, :R => 0], (0.0, 40.0),
                             [:β => 0.4, :γ => 0.5, :N => 400.0]; interventions = ivs)
        prob_noiv = SellkeProblem(rn, [:S => 0, :I => 400, :R => 0], (0.0, 40.0),
                                  [:β => 0.4, :γ => 0.5, :N => 400.0])

        sol_h_iv = solve(prob, SellkeHybrid(); noise = SellkeNoise(1301, 1))
        sol_h_base = solve(prob_noiv, SellkeHybrid(); noise = SellkeNoise(1301, 1))
        @test sol_h_iv.u[end][2] == sol_h_base.u[end][2]
        @test 50 <= sol_h_iv.u[end][2] <= 110

        sol_d_iv = solve(prob, SellkeDiscrete(; dt = 0.5); noise = SellkeNoise(1301, 1))
        sol_d_base = solve(prob_noiv, SellkeDiscrete(; dt = 0.5); noise = SellkeNoise(1301, 1))
        @test sol_d_iv.u[end][2] == sol_d_base.u[end][2]
        @test 50 <= sol_d_iv.u[end][2] <= 110

        # Meanwhile, occupants entering a genuinely inactive (γ = 0) compartment ARE activated when γ turns on!
        rn_act = @reaction_network begin
            γ, I --> R
        end
        prob_act = SellkeProblem(rn_act, [:I => 50, :R => 0], (0.0, 30.0), [:γ => 0.0];
                                 interventions = [ScheduledIntervention(5.0, :γ => 1.0)])
        sol_act_h = solve(prob_act, SellkeHybrid(); noise = SellkeNoise(1302, 1))
        sol_act_d = solve(prob_act, SellkeDiscrete(; dt = 0.5); noise = SellkeNoise(1302, 1))
        @test sol_act_h.u[end][1] == 0
        @test sol_act_d.u[end][1] == 0
    end

    @testset "R13-H2: Periodic u_eff rebasing preserves chronic (τ == Inf) infectives" begin
        rn_base = @sellke_network begin
            @species S(t) I(t) [infectivity = Gamma(2.0, 0.5)] R(t)
            β / N, S + I --> 2I
            γ,     I --> R
        end
        rn = with_sellke(rn_base; exits = [(:I => :R) => DiscreteNonParametric([0.5, Inf], [0.5, 0.5])])
        prob = SellkeProblem(rn, [:S => 80, :I => 20, :R => 0], (0.0, 40.0), [:β => 0.6, :γ => 2.0, :N => 100.0])

        # With rebase_interval = 5 vs rebase_interval = 100_000 on identical noise tape, paths must match identically!
        sol_ind_r5 = solve(prob, SellkeIndividual(; rebase_interval = 5); noise = SellkeNoise(1303, 1))
        sol_ind_r0 = solve(prob, SellkeIndividual(; rebase_interval = 100_000); noise = SellkeNoise(1303, 1))
        @test sol_ind_r5.u[end] == sol_ind_r0.u[end]
        @test sol_ind_r5.u[end][1] < 10  # chronic infectives keep driving S -> 0

        prob_c = SellkeProblem(rn, [:S => 80, :I => 20, :R => 0], (0.0, 40.0), [:β => 0.6, :γ => 2.0, :N => 100.0];
                               equivalence = :counts)
        sol_os_r5 = solve(prob_c, SellkeOrderStat(; rebase_interval = 5); noise = SellkeNoise(1304, 1))
        sol_os_r0 = solve(prob_c, SellkeOrderStat(; rebase_interval = 100_000); noise = SellkeNoise(1304, 1))
        @test sol_os_r5.u[end] == sol_os_r0.u[end]
        @test sol_os_r5.u[end][1] < 10
    end

    @testset "R13-H3 & R13-L5: with_sellke competing discrete exits in SellkeDiscrete(:probability)" begin
        rn = @reaction_network begin
            p_c, S + I --> 2I
            γ,   I --> R
            μ,   I --> D
        end
        rn2 = with_sellke(rn; exits = [(:I => :R) => Geometric(0.3), (:I => :D) => Geometric(0.1)])
        prob = SellkeProblem(rn2, [:S => 50, :I => 5, :R => 0, :D => 0], (0.0, 20.0),
                             [:p_c => 0.05, :γ => 0.3, :μ => 0.1])
        sol = solve(prob, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability); noise = SellkeNoise(1305, 1))
        @test sol.retcode == SciMLBase.ReturnCode.Success
        @test sum(sol.u[end]) == 55

        # Mixed explicit + implicit Markovian exit still throws ArgumentError mentioning `:exp_survival` (not `:hazard`)
        rn_mix = with_sellke(rn; exits = [(:I => :R) => Geometric(0.3)])
        prob_mix = SellkeProblem(rn_mix, [:S => 50, :I => 5, :R => 0, :D => 0], (0.0, 20.0),
                                 [:p_c => 0.05, :γ => 0.3, :μ => 0.1])
        err = try
            solve(prob_mix, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability))
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin(":exp_survival", sprint(showerror, err))
        @test !occursin(":hazard", sprint(showerror, err))
    end

    @testset "R13-H4: NegativeBinomialReporting loglikelihood precision for y > 1024 and large ϕ" begin
        obs_nb = NegativeBinomialReporting(1.0, 1e18)
        obs_p = PoissonReporting(1.0)
        ll_nb = observation_loglikelihood(obs_nb, [2000.0], [2000])
        ll_p = observation_loglikelihood(obs_p, [2000.0], [2000])
        @test isfinite(ll_nb)
        @test abs(ll_nb - ll_p) < 1e-10

        # Intermediate regime ϕ = 1e12, y = 2000, μ = 1800: compare against BigFloat exact formula
        y_i, μ_v, ϕ_v = 2000, 1800.0, 1e12
        ll_f64 = observation_loglikelihood(NegativeBinomialReporting(1.0, ϕ_v), [μ_v], [y_i])
        # Exact BigFloat NB log-PMF
        yb, μb, ϕb = big(y_i), big(μ_v), big(ϕ_v)
        ll_exact = Float64(
            sum(log(ϕb + k) for k in 0:(y_i - 1)) -
            sum(log(big(k)) for k in 1:y_i) +
            yb * log(μb / (ϕb + μb)) +
            ϕb * log(ϕb / (ϕb + μb))
        )
        @test isapprox(ll_f64, ll_exact; rtol = 1e-12, atol = 1e-10)
        # Generic Real (BigFloat) and finite-difference derivative consistency in μ
        ll_big = Sellke._logpmf_negbin_mean_disp(2000, big(1800.0), big(1e15))
        @test isfinite(ll_big) && isapprox(Float64(ll_big), Sellke._logpmf_negbin_mean_disp(2000, 1800.0, 1e15); rtol = 1e-12)
        h_fd = 1e-4
        g_fd = (Sellke._logpmf_negbin_mean_disp(2000, 1800.0 + h_fd, 1e15) -
                Sellke._logpmf_negbin_mean_disp(2000, 1800.0 - h_fd, 1e15)) / (2 * h_fd)
        @test isfinite(g_fd)
        @test isapprox(g_fd, (2000.0 / 1800.0) - (1e15 + 2000.0) / (1e15 + 1800.0); rtol = 1e-6)
    end

    @testset "R13-H5 & R13-M2: dwell_laplace & InverseGaussianFrailty overflow and degenerate edge cases" begin
        @test isapprox(dwell_laplace(InverseGaussian(1e200, 1.0), 1.0), exp(-sqrt(2.0)); rtol = 1e-12)
        @test isapprox(dwell_laplace(InverseGaussian(1e200, 1e-200), 1e200), exp(-sqrt(2.0)); rtol = 1e-12)
        @test dwell_laplace(InverseGaussian(1e200, 1e300), 1e110) == 0.0

        igf2 = InverseGaussianFrailty(1e300; mean_a = 1e100) # λ = μ^3/σ^2 = 1.0, u = 2e200 * H
        @test isapprox(survival_laplace(igf2, 1.0), exp(-sqrt(2.0)); rtol = 1e-12)
        @test isfinite(survival_laplace(igf2, big(1.0)))

        # Degenerate discrete cases at extreme negative s
        @test dwell_laplace(Poisson(0.0), -1000.0) == 1.0
        @test dwell_laplace(Bernoulli(0.0), -1000.0) == 1.0
        @test dwell_laplace(Binomial(5, 0.0), -1000.0) == 1.0
        @test dwell_laplace(Geometric(1.0), -1000.0) == 1.0
        @test dwell_laplace(NegativeBinomial(3.0, 1.0), -1000.0) == 1.0
        @test dwell_laplace(DiscreteNonParametric([0.0, 1.0], [1.0, 0.0]), -1000.0) == 1.0
        @test dwell_laplace(Uniform(0.0, 2.0), -1e308) == Inf
        @test dwell_laplace(Uniform(0.0, 2.0), 1e308) == 0.0

        # Weibull(α < 0.5) at large s where t_c << 1e-15: asymptotic Γ(1 + α) * (sθ)^(-α)
        # For Weibull(0.25, 1.0) at s = 1e80: t_c = 1e-20, L(s) = Γ(1.25) * 1e-20
        val_w = dwell_laplace(Weibull(0.25, 1.0), 1e80)
        exact_w = 0.9064024770554771 * 1e-20 # gamma(1.25) * 1e-20
        @test isapprox(val_w, exact_w; rtol = 1e-10)
    end

    @testset "R13-H6: euler_lotka_r high-CV^2 accuracy & infinite-mean rejection" begin
        d_ig = InverseGaussian(1.0, 1e-6)
        r_ig = euler_lotka_r(d_ig, 2.0)
        @test isapprox(r_ig, 4.0e-6; rtol = 1e-4)
        @test isapprox(2.0 * (1.0 - dwell_laplace(d_ig, r_ig)) / r_ig, 1.0; rtol = 1e-10)
        @test_throws DomainError euler_lotka_r(Pareto(1.0, 1.0), 2.0)
    end

    @testset "R13-H7: Finite-cap age quadrature and _integrate_exp_surv scale resolution" begin
        # Uniform(0, 1000) under GrowthAge(10.0)
        exact_u = (1.0 - (1.0 - exp(-10000.0)) / 10000.0) / 10.0
        @test isapprox(Sellke._integrate_exp_surv(Uniform(0.0, 1000.0), 10.0), exact_u; rtol = 1e-12)

        # DiscreteNonParametric([1, 1e6], [1-1e-9, 1e-9]) under GrowthAge(0.1)
        d_dnp = DiscreteNonParametric([1.0, 1e6], [1.0 - 1e-9, 1e-9])
        exact_dnp = (1.0 - 1e-9) * (-expm1(-0.1)) / 0.1 + 1e-9 * (-expm1(-1e5)) / 0.1
        @test isapprox(Sellke._integrate_exp_surv(d_dnp, 0.1), exact_dnp; rtol = 1e-12)

        # truncated(Gamma(5, 1), 0, 1e6) equilibrium ages must have mean ≈ 3.0 (not 0!)
        d_tr = truncated(Gamma(5.0, 1.0), 0.0, 1e6)
        ages = [Sellke._sample_euler_lotka_single(SellkeNoise(1306, 1), d_tr, 0.0, UInt64(i), 0) for i in 1:1500]
        @test 2.7 < mean(ages) < 3.3
        @test maximum(ages) > 5.0
    end

    @testset "R13-H8: DiscreteProblem(:probability) rejects with_sellke Exponential overrides" begin
        rn = @reaction_network begin
            p_c, S + I --> 2I
            γ,   I --> R
        end
        rn2 = with_sellke(rn; exits = [(:I => :R) => Exponential(0.2)])
        prob = SellkeProblem(rn2, [:S => 50, :I => 5, :R => 0], (0.0, 20.0), [:p_c => 0.05, :γ => 0.2])
        @test_throws ArgumentError DiscreteProblem(prob; dt = 1.0, hazard_mode = :probability)
    end

    @testset "R13-M1: hybrid_saltation_sensitivity extreme log_rate0 crossings" begin
        # k == 0 with rate0 == 0.0 underflow
        res1 = hybrid_saltation_sensitivity(0.0, 0.0, 1.0, -10.0, 1.0, 0.0, 5e-324; y0 = 75.0, T = 1000.0)
        @test res1.crossed
        @test isfinite(res1.dt_star_dβ) && isapprox(res1.dt_star_dβ, -res1.t_star; rtol = 1e-12)
        @test isfinite(res1.dt_star_dη) && isapprox(res1.dt_star_dη, -75.0 * res1.t_star; rtol = 1e-12)
        @test all(isfinite, res1.saltation_matrix)

        # k != 0 with rate0 == Inf overflow and |u| < 1e-3
        res2 = hybrid_saltation_sensitivity(1.0, 0.5, 1.0, 10.0, 1.0, 0.0, 1.0; y0 = 80.0, T = 2.0)
        @test res2.crossed
        @test isfinite(res2.dt_star_dβ) && res2.dt_star_dβ == 0.0
        @test isfinite(res2.dt_star_dη) && res2.dt_star_dη == 0.0
        @test all(isfinite, res2.saltation_matrix)

        res3 = hybrid_saltation_sensitivity(1.0, 0.5, 1.0, 10.0, 1.0, 0.0, 1e300; y0 = 80.0, T = 2.0)
        @test res3.crossed
        @test isfinite(res3.dt_star_dβ) && res3.dt_star_dβ < 0.0
        @test isfinite(res3.dt_star_dη) && res3.dt_star_dη < 0.0
    end

    @testset "R13-M3: Dirac(0.0) t=0 survival in to_volterra_flln and waning_flln(t1 == t0)" begin
        rn_base0 = @reaction_network begin
            β / N, S + I --> 2I
            γ,     I --> R
        end
        rn0 = with_sellke(rn_base0; exits = [(:I => :R) => Dirac(0.0)])
        prob0 = SellkeProblem(rn0, [:S => 90, :I => 10, :R => 0], (0.0, 5.0), [:β => 2.0, :γ => 1.0, :N => 100.0])
        vf = to_volterra_flln(prob0; dt = 0.1)
        @test vf.u[1][2] == 0.0
        @test vf.u[end][1] == 90.0

        wf0 = waning_flln(2.0, Dirac(0.0), ExponentialWaning(0.1), (0.0, 0.0); S0 = 90.0, I0 = 10.0)
        @test wf0.I[1] == 0.0
        @test wf0.R_waning[1] == 10.0
        @test wf0.foi[1] == 0.0
    end

    @testset "R13-M4: Short-horizon saveat accuracy in SellkeHybrid, simulate_lowrank, simulate_waning" begin
        # SellkeHybrid with ContinuousFlow on tspan = (0.0, 1e-14)
        rn_h = @reaction_network begin
            γ, I --> R
        end
        cf = ContinuousFlow([0.0], (dx, x, u, t) -> (dx[1] = 1e14))
        prob_h = SellkeProblem(rn_h, [:I => 1, :R => 0], (0.0, 1e-14), [:γ => 0.0]; continuous_flow = cf)
        sol_h = solve(prob_h, SellkeHybrid(); saveat = [0.0, 5e-15, 1e-14], noise = SellkeNoise(1307, 1))
        @test sol_h.t == [0.0, 5e-15, 1e-14]
        @test sol_h.hybrid_metadata.xc_t[end] == 1e-14
        @test isapprox(sol_h.hybrid_metadata.xc[end][1], 1.0; rtol = 1e-6)

        # simulate_lowrank on short horizon with Dirac(5e-14) recovery
        lr = LowRankContact(ones(4, 1), zeros(4, 1))
        sol_lr = simulate_lowrank(lr, [1], Dirac(5e-14), (0.0, 1e-13);
                                  saveat = [0.0, 2e-14, 8e-14, 1e-13], noise = SellkeNoise(1308, 1))
        @test sol_lr.t == [0.0, 2e-14, 8e-14, 1e-13]
        @test sol_lr.I == [1, 1, 0, 0]

        # simulate_waning on short horizon with Dirac(5e-14) recovery
        sol_w = simulate_waning(3, 1, 0.0, Dirac(5e-14), ExponentialWaning(0.1), (0.0, 1e-13);
                                dt_max = 1e-13, saveat = [0.0, 2e-14, 8e-14, 1e-13], noise = SellkeNoise(1309, 1))
        @test sol_w.t == [0.0, 2e-14, 8e-14, 1e-13]
        @test sol_w.I == [1, 1, 0, 0]
    end

    @testset "R13-M5: beta_interval catches with_sellke closures whose mean is invariant in β" begin
        rn = @reaction_network begin
            β / N, S + I --> 2I
            γ,     I --> R
        end
        rn_bad = with_sellke(rn; exits = [(:I => :R) => p -> Gamma(p[:β], 1.0 / p[:β])])
        @test_throws ArgumentError beta_interval(rn_bad, [:S => 90, :I => 10, :R => 0],
                                                 [:β => 1.5, :γ => 1.0, :N => 100.0], 50,
                                                 SellkeNoise(1310, 1); param = :β)
    end

    @testset "R13-M6: L1.7 rejects cyclic autonomous graph whose only escape is Dirac(Inf)" begin
        rn_cyc = @reaction_network begin
            β / N, S + I1 --> I1 + I1
            k12,   I1 --> I2
            k21,   I2 --> I1
            γ,     I1 --> R
        end
        rn_trap = with_sellke(rn_cyc; exits = [(:I1 => :R) => Dirac(Inf)])
        rep = classify(rn_trap, [:β => 0.4, :N => 100.0, :k12 => 1.0, :k21 => 1.0, :γ => 0.5])
        @test rep.level !== :final_size
        @test any(r -> occursin("L1.7", r), rep.reasons)
    end

    @testset "R13-M7: SellkeAuto rejects save_events/save_transmission_tree on @susceptibility models" begin
        rn_w = @sellke_network begin
            β / N, S + I --> 2I
            γ,     I --> R
            @susceptibility R(a) = 1 - exp(-ω * a)
        end
        prob_w = SellkeProblem(rn_w, [:S => 50, :I => 2, :R => 0], (0.0, 10.0), [:β => 0.5, :γ => 0.2, :ω => 0.1, :N => 52.0])
        @test_throws ArgumentError solve(prob_w, SellkeAuto(); save_events = true)
        @test_throws ArgumentError solve(prob_w, SellkeAuto(); save_transmission_tree = true)
    end

    @testset "R13-M8: discrete_score_gradient exact cancellation for large hI and γ*dt" begin
        # hI = 40 -> pI == 1.0 in Float64, previously threw DomainError; now exact and finite!
        g_β = discrete_score_gradient(10, 10, 80.0, 0.2, 2; param = :β, N = 20, dt = 1.0, n_replicates = 20, seed = 1311)
        @test isfinite(g_β.gradient)
        g_γ = discrete_score_gradient(10, 10, 0.5, 40.0, 2; param = :γ, N = 20, dt = 1.0, n_replicates = 20, seed = 1312)
        @test isfinite(g_γ.gradient)
    end

    @testset "R13-L1: ncp_smc initial particle round-trip consistency on extreme boundary draws" begin
        rn_smc = @reaction_network begin
            β / N, S + I --> 2I
            γ,     I --> R
        end
        prob_smc = SellkeProblem(rn_smc, [:S => 10, :I => 1, :R => 0], (0.0, 2.0), [:β => 0.5, :γ => 0.5, :N => 11.0])
        res_smc = ncp_smc(
            prob_smc,
            [:β => Gamma(0.05, 1.0)],
            sol -> -0.5 * Float64(sol.u[end][1] - 8)^2;
            n_particles = 30,
            n_rejuv = 1,
            seed = 1313,
        )
        @test isfinite(res_smc.log_evidence)
        @test all(isfinite, res_smc.logliks)
        @test all(isfinite, res_smc.logpriors)
    end

    @testset "R13-L3: Entry validations in network cavity, message passing, EPN, waning, and compare_couplings" begin
        @test_throws BoundsError discrete_network_sir_cavity([0.0 0.2; 0.2 0.0], [0.1, 0.1], [3], 5; n_replicates = 2)
        @test_throws ArgumentError discrete_network_sir_cavity([0.0 1.5; 0.2 0.0], [0.1, 0.1], [1], 5; n_replicates = 2)
        @test_throws ArgumentError discrete_network_sir_cavity([0.0 0.2; 0.2 0.0], [0.1, 0.1], [1], -1; n_replicates = 2)
        @test_throws ArgumentError discrete_network_sir_cavity([0.0 0.2; 0.2 0.0], [0.1, 0.1], [1], 5; n_replicates = 0)

        @test_throws ArgumentError network_sir_cavity_exact([0.0 -0.1; 0.1 0.0], [0.2, 0.2], [1], 1.0; n_replicates = 2)
        @test_throws ArgumentError network_sir_cavity_exact([0.0 0.1; 0.1 0.0], [-0.2, 0.2], [1], 1.0; n_replicates = 2)
        @test_throws ArgumentError network_sir_cavity_exact([0.0 0.1; 0.1 0.0], [0.2, 0.2], [1], Inf; n_replicates = 2)
        @test_throws ArgumentError network_sir_cavity_exact([0.0 0.1; 0.1 0.0], [0.2, 0.2], [1], 1.0; n_replicates = 0)

        @test_throws ArgumentError randomized_cavity_gradient([0.0 -0.1; 0.1 0.0], [0.2, 0.2], [1], 1.0; n_replicates = 2)
        @test_throws ArgumentError randomized_cavity_gradient([0.0 0.1; 0.1 0.0], [0.2, 0.2], [1], Inf; n_replicates = 2)
        @test_throws ArgumentError randomized_cavity_gradient([0.0 0.1; 0.1 0.0], [0.2, 0.2], [1], 1.0; n_replicates = 0)

        @test_throws BoundsError network_sir_message_passing([0.0 0.1; 0.1 0.0], [0.2, 0.2], [3], (0.0, 1.0))
        @test_throws ArgumentError network_sir_message_passing([0.0 -0.1; 0.1 0.0], [0.2, 0.2], [1], (0.0, 1.0))

        hh = Households([3, 3]; β_local = 0.5, β_global = 0.2)
        @test_throws ArgumentError build_epn(hh, Exponential(1.0); β_local = -1.0)
        @test_throws ArgumentError build_epn(hh, Exponential(1.0); β_global = NaN)

        @test_throws ArgumentError SellkeWaning(; waning_rate_dist = Normal(1.0, 0.5))
        @test_throws ArgumentError simulate_waning(10, 1, 0.5, Exponential(1.0), ExponentialWaning(0.1), (0.0, 5.0);
                                                   waning_rate_dist = Normal(1.0, 0.5))

        rn_cc = @reaction_network begin
            β / N, S + I --> 2I
            γ,     I --> R
        end
        p1 = SellkeProblem(rn_cc, [:S => 20, :I => 2, :R => 0], (0.0, 5.0), [:β => 0.5, :γ => 0.2, :N => 22.0])
        @test_throws ArgumentError compare_couplings(p1, p1, u -> u[1]; n_replicates = 1)
    end
end
