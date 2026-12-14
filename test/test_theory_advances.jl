using Test
using Catalyst
using Distributions
using SciMLBase
using Statistics
using Sellke

@testset "Theoretical Advances (Deterministic, Laplace, Rare Events & GSA)" begin

    # =======================================================================
    # 1. AbstractSellkeNoise: SplitSellkeNoise, Deterministic, QMC
    # =======================================================================
    @testset "Noise Tapes (Split, Deterministic, QMC)" begin
        @test isbits(SellkeNoise(1, 1))
        @test isbits(mix_noise(SellkeNoise(1, 1), SellkeNoise(2, 1); lanes = :dwell))
        @test DeterministicSellkeNoise() isa AbstractSellkeNoise
        @test isbits(QMCSellkeNoise(1, 42))

        a = SellkeNoise(10, 3)
        b = SellkeNoise(99, 7)
        m = mix_noise(a, b; lanes = [:dwell, :branch])
        @test draw_uniform(m, LANE_DWELL, 5, 0, 1) == draw_uniform(b, LANE_DWELL, 5, 0, 1)
        @test draw_uniform(m, LANE_BRANCH, 5, 0, 1) == draw_uniform(b, LANE_BRANCH, 5, 0, 1)
        @test draw_uniform(m, LANE_Q_ORD, 1, 0, 4) == draw_uniform(a, LANE_Q_ORD, 1, 0, 4)
        @test draw_uniform(m, LANE_Q_IND, 5, 0, 1) == draw_uniform(a, LANE_Q_IND, 5, 0, 1)
        @test draw_uniform(m, LANE_HET_SUS, 5, 0, 1) == draw_uniform(a, LANE_HET_SUS, 5, 0, 1)
        @test_throws ArgumentError mix_noise(a, b; lanes = :nonexistent_lane)

        # van der Corput & Halton exact values
        @test van_der_corput(1, 2) == 0.5
        @test van_der_corput(2, 2) == 0.25
        @test van_der_corput(3, 2) == 0.75
        @test van_der_corput(4, 2) == 0.125
        @test isapprox(halton_point(1, 2), 1 / 3; atol = 1e-15)
        @test isapprox(halton_point(2, 2), 2 / 3; atol = 1e-15)
        @test all(0.0 < halton_point(k, d) < 1.0 for k in 1:20, d in 1:10)
        @test_throws ArgumentError van_der_corput(0, 2)
        @test_throws ArgumentError halton_point(1, 0)

        # Harmonic & midpoint deterministic order-statistic thresholds
        S0 = 50
        dn_h = DeterministicSellkeNoise(; threshold_mode = :harmonic, dwell_mode = :stratified, n_sus = S0)
        q_cum = 0.0
        for k in 1:S0
            ek = draw_exp(dn_h, LANE_Q_ORD, 1, 0, k)
            @test ek == 1.0
            q_cum += ek / (S0 - k + 1)
            q_exact = sum(1.0 / (S0 - j + 1) for j in 1:k)
            @test isapprox(q_cum, q_exact; atol = 1e-13)
        end

        dn_m = DeterministicSellkeNoise(; threshold_mode = :midpoint, dwell_mode = :stratified, n_sus = S0)
        q_cum = 0.0
        for k in 1:S0
            ek = draw_exp(dn_m, LANE_Q_ORD, 1, 0, k)
            q_cum += ek / (S0 - k + 1)
            q_mid = -log1p(-(k - 0.5) / S0)
            @test isapprox(q_cum, q_mid; atol = 1e-12)
        end

        # Stratified van der Corput dwells preserve distribution dispersion vs :mean
        d_gam = Gamma(2.0, 2.5)  # mean = 5, var = 12.5
        strat_draws = [draw_dwell(dn_h, d_gam, UInt64(i), 0, 1) for i in 1:256]
        @test isapprox(mean(strat_draws), mean(d_gam); rtol = 0.03)
        @test isapprox(var(strat_draws), var(d_gam); rtol = 0.08)

        dn_mean = DeterministicSellkeNoise(; threshold_mode = :harmonic, dwell_mode = :mean, n_sus = S0)
        @test draw_dwell(dn_mean, d_gam, UInt64(1), 0, 1) == mean(d_gam)
        @test draw_dwell(dn_mean, d_gam, UInt64(7), 0, 1) == mean(d_gam)

        # QMC Cranley-Patterson shift lies strictly in (0, 1) and is unbiased
        q_u = [draw_uniform(QMCSellkeNoise(r, 12345), LANE_Q_ORD, 1, 0, 1) for r in 1:64]
        @test all(0.0 < u < 1.0 for u in q_u)
        @test isapprox(mean(q_u), 0.5; atol = 0.02)
    end

    # =======================================================================
    # 2. Deterministic & QMC Sellke Trajectories
    # =======================================================================
    @testset "Deterministic & QMC Sellke Trajectories" begin
        sir = @reaction_network begin
            β / (S + I + R), S + I --> 2I
            γ, I --> R
        end
        N = 1000
        prob = SellkeProblem(sir, [:S => N - 20, :I => 20, :R => 0], (0.0, 80.0),
                             [:β => 0.35, :γ => 0.14])  # R0 = 2.5

        sol_h1 = solve(prob, DeterministicSellke(; threshold_mode = :harmonic, dwell_mode = :stratified))
        sol_h2 = deterministic_sellke(prob; threshold_mode = :harmonic, dwell_mode = :stratified)
        @test sol_h1.t == sol_h2.t
        @test sol_h1.u == sol_h2.u
        @test sol_h1.retcode == SciMLBase.ReturnCode.Success

        sol_mid = deterministic_sellke(prob; threshold_mode = :midpoint, dwell_mode = :stratified)
        sol_med = deterministic_sellke(prob; threshold_mode = :median, dwell_mode = :mean)
        @test sol_mid.retcode == SciMLBase.ReturnCode.Success
        @test sol_med.retcode == SciMLBase.ReturnCode.Success

        # Continuum Sellke matches Laplace ODE & deterministic finite-N final size
        cont = continuum_sellke(prob; dt = 0.05)
        ode = laplace_sellke_ode(HomogeneousSusceptibility(), 0.35, 0.14, (0.0, 80.0);
                                 S0 = (N - 20) / N, I0 = 20 / N, dt = 0.05)
        @test maximum(abs.(cont.S ./ N .- ode.S)) < 2e-3
        @test maximum(abs.(cont.I ./ N .- ode.I)) < 2e-3
        # Deterministic harmonic Sellke at N=1000 closely tracks the continuum final size
        z_det = (N - 20) - sol_h1[:S][end]
        z_cont = (N - 20) - cont.S[end]
        @test abs(z_det - z_cont) / N < 0.03

        # Non-Markovian Gamma-SIR continuum & deterministic trajectory
        sir_gam = @sellke_network begin
            β / (S + I + R), S + I --> 2I
            (~ Gamma(4.0, 1.0 / (4.0 * γ))), I --> R
        end
        prob_gam = SellkeProblem(sir_gam, [:S => 500, :I => 10, :R => 0], (0.0, 80.0),
                                 [:β => 0.35, :γ => 0.14])
        sol_gam_det = deterministic_sellke(prob_gam)
        cont_gam = continuum_sellke(prob_gam; dt = 0.05)
        @test sol_gam_det.retcode == SciMLBase.ReturnCode.Success
        # Non-Markovian Gamma(4) has a sharper, higher peak than Markovian Exponential with same mean
        @test maximum(cont_gam.I) / 510 > maximum(ode.I)
        @test abs(((500 - sol_gam_det[:S][end]) / 510) - ((500 - cont_gam.S[end]) / 510)) < 0.04

        # Randomized QMC ensemble estimator
        prob_small = SellkeProblem(sir, [:S => 190, :I => 10, :R => 0], (0.0, 80.0),
                                   [:β => 0.30, :γ => 0.15])
        qres = qmc_ensemble(prob_small, sol -> 190 - sol[:S][end], 96; n_shifts = 8, seed = 7)
        @test qres.n_samples == 96
        @test qres.n_shifts == 8
        @test qres.se >= 0.0
        @test qres.ci95[1] <= qres.mean <= qres.ci95[2]
        @test qres.vrf_vs_mc > 0.0
        # Compare against plain MC mean (unbiasedness check)
        mc_vals = [190 - solve(prob_small, SellkeOrderStat(); seed = 99, replicate = r)[:S][end] for r in 1:300]
        @test abs(qres.mean - mean(mc_vals)) < 4.0 * sqrt(qres.se^2 + var(mc_vals) / 300)
    end

    # =======================================================================
    # 3. Laplace-Transform Susceptibility, Frailty, Network PGF & Renewal
    # =======================================================================
    @testset "Laplace-Transform Susceptibility & Renewal Calculus" begin
        maps = AbstractSusceptibilityMap[
            HomogeneousSusceptibility(),
            GammaFrailty(0.5),
            GammaFrailty(2.0; mean_a = 1.3),
            InverseGaussianFrailty(1.5; mean_a = 1.0),
            TweedieFrailty(0.25, 1.5; mean_active = 1.2),
            AllOrNothingVaccine(0.6, 0.8),
            LeakyVaccine(0.6, 0.7),
            DegreePGF(Poisson(4.0)),
            DegreePGF(NegativeBinomial(2.0, 0.4)),
            DegreePGF(Binomial(10, 0.3)),
            DegreePGF(Geometric(0.25)),
            DegreePGF(DiscreteNonParametric([0, 2, 8], [0.2, 0.5, 0.3])),
            MultiHitThreshold(Gamma(3.0, 0.5)),
            MultiHitThreshold(Weibull(2.5, 1.2)),
            BivariateTraitLaplace([0.7, 0.3], [0.5, 2.2], [0.6, 1.9]),
            BivariateTraitLaplace(; sus_shape = 1.0, inf_mean = 1.2, corr = 0.8),
        ]

        δ = 1e-6
        for m in maps
            @test isapprox(survival_laplace(m, 0.0), 1.0; atol = 1e-12)
            for H in (0.3, 1.2)
                L_hi = survival_laplace(m, H + δ)
                L_lo = survival_laplace(m, H - δ)
                fd1 = (L_hi - L_lo) / (2δ)
                @test isapprox(survival_laplace_deriv(m, H), fd1; rtol = 1e-5, atol = 1e-7)

                he_hi = effective_hazard(m, H + δ)
                he_lo = effective_hazard(m, H - δ)
                fd_var = -(he_hi - he_lo) / (2δ)
                @test isapprox(remaining_susceptibility_var(m, H), fd_var; rtol = 1e-4, atol = 1e-6)

                if is_completely_monotone(m)
                    @test remaining_susceptibility_var(m, H) >= -1e-10
                else
                    # Gamma(3) & Weibull(2.5) have strictly increasing hazard => negative -h_eff'(H)
                    @test remaining_susceptibility_var(m, H) < 0.0
                end

                # Bivariate infectivity transform derivative check
                phi_hi = infectivity_laplace(m, H + δ)
                phi_lo = infectivity_laplace(m, H - δ)
                @test isapprox(infectivity_laplace_deriv(m, H), (phi_hi - phi_lo) / (2δ); rtol = 1e-5, atol = 1e-7)
            end
        end

        # Bernstein classification checks
        @test is_completely_monotone(GammaFrailty(0.5))
        @test is_completely_monotone(DegreePGF(NegativeBinomial(2.0, 0.3)))
        @test is_completely_monotone(MultiHitThreshold(Exponential(1.0)))
        @test is_completely_monotone(MultiHitThreshold(Gamma(0.7, 1.0)))
        @test !is_completely_monotone(MultiHitThreshold(Gamma(3.0, 1.0)))
        @test !is_completely_monotone(MultiHitThreshold(Weibull(2.0, 1.0)))

        # Exact Herd-Immunity Thresholds
        @test isapprox(herd_immunity_threshold(HomogeneousSusceptibility(), 3.0), 2 / 3; atol = 1e-13)
        @test isapprox(herd_immunity_threshold(GammaFrailty(0.5), 3.0), 1 - 3.0^(-1 / 3); atol = 1e-13)
        @test herd_immunity_threshold(GammaFrailty(0.5), 3.0) < herd_immunity_threshold(HomogeneousSusceptibility(), 3.0)
        @test herd_immunity_threshold(HomogeneousSusceptibility(), 0.8) == 0.0

        # Correlated (A, B) amplifies E[A B] = E[B] * (1 + corr / k)
        bv0 = BivariateTraitLaplace(; sus_shape = 1.0, inf_mean = 1.0, corr = 0.0)
        bv1 = BivariateTraitLaplace(; sus_shape = 1.0, inf_mean = 1.0, corr = 0.8)
        @test isapprox(mean_sus_inf_product(bv0), 1.0; atol = 1e-13)
        @test isapprox(mean_sus_inf_product(bv1), 1.8; atol = 1e-13)
        # At matched R0 = 3.0, positive correlation lowers HIT even further
        @test herd_immunity_threshold(bv1, 3.0) < herd_immunity_threshold(bv0, 3.0)

        # Excess-degree PGF sanity: for Poisson(λ), G_1(x) == G_0(x)
        dp = DegreePGF(Poisson(3.5))
        @test isapprox(excess_degree_pgf(dp, 0.4), survival_laplace(dp, 0.4); atol = 1e-13)

        # Exact final-size fixed point & ODE / renewal agreement
        for m in (HomogeneousSusceptibility(), GammaFrailty(1.0), LeakyVaccine(0.5, 0.7), bv1)
            fs = laplace_final_size(m, 2.5; s0 = 0.999, i0 = 0.001)
            @test 0.0 < fs.final_size < 1.0
            γ = 0.2
            β = 2.5 * γ / mean_sus_inf_product(m)
            ode = laplace_sellke_ode(m, β, γ, (0.0, 200.0); S0 = 0.999, I0 = 0.001, dt = 0.05)
            ren = laplace_renewal_trajectory(m, β, Exponential(1.0 / γ), (0.0, 200.0);
                                             S0 = 0.999, I0 = 0.001, dt = 0.05)
            @test isapprox(0.999 - ode.S[end], fs.final_size; atol = 2e-3)
            @test maximum(abs.(ren.S .- ode.S)) < 3e-3
            @test maximum(abs.(ren.I .- ode.I)) < 3e-3
        end

        # Non-Markovian Gamma renewal preserves final size (same mean dwell => same final size!)
        fs_hom = laplace_final_size(GammaFrailty(1.5), 2.5; s0 = 0.999, i0 = 0.001)
        β_g = 2.5 * 0.2 / mean_sus_inf_product(GammaFrailty(1.5))
        ren_gam = laplace_renewal_trajectory(GammaFrailty(1.5), β_g, Gamma(4.0, 5.0 / 4.0),
                                             (0.0, 200.0); S0 = 0.999, I0 = 0.001, dt = 0.05)
        @test isapprox(0.999 - ren_gam.S[end], fs_hom.final_size; atol = 2e-3)

        # Dual dwell Laplace transform: extinction & Euler-Lotka
        @test isapprox(dwell_laplace(Exponential(5.0), 0.2), 0.5; atol = 1e-14)
        @test isapprox(dwell_laplace(Gamma(3.0, 2.0), 0.5), (1 + 1.0)^(-3.0); atol = 1e-14)
        @test isapprox(dwell_laplace(Dirac(4.0), 0.3), exp(-1.2); atol = 1e-14)
        @test isapprox(branching_extinction_prob(Exponential(5.0), 0.5), 1.0 / 2.5; atol = 1e-12)
        @test branching_extinction_prob(Dirac(5.0), 0.5) < branching_extinction_prob(Exponential(5.0), 0.5)
        @test branching_extinction_prob(Exponential(5.0), 0.15) == 1.0
        @test isapprox(euler_lotka_r(Exponential(5.0), 2.5), 0.2 * (2.5 - 1.0); atol = 1e-12)
        @test isapprox(euler_lotka_r(Exponential(5.0), 0.6), 0.2 * (0.6 - 1.0); atol = 1e-12)
        @test euler_lotka_r(Dirac(5.0), 2.5) > euler_lotka_r(Exponential(5.0), 2.5)

        # Non-parametric Bernstein diagnostic
        H_grid = collect(range(0.0, 2.5; length = 30))
        d_frail = diagnose_frailty_vs_multihit(H_grid, [survival_laplace(GammaFrailty(0.8), h) for h in H_grid])
        d_hom   = diagnose_frailty_vs_multihit(H_grid, [survival_laplace(HomogeneousSusceptibility(), h) for h in H_grid])
        d_mh    = diagnose_frailty_vs_multihit(H_grid, [survival_laplace(MultiHitThreshold(Weibull(2.5, 1.5)), h) for h in H_grid])
        @test d_frail.classification === :frailty_consistent
        @test d_hom.classification === :homogeneous
        @test d_mh.classification === :multihit_violation
    end

    # =======================================================================
    # 4. Rao–Blackwellized Rare-Event Importance Sampling
    # =======================================================================
    @testset "Rao–Blackwellized Rare-Event Importance Sampling" begin
        # Exact analytic checks on rb_order_stat_prob
        @test isapprox(rb_order_stat_prob([0.2], 10), 1 - exp(-2.0); atol = 1e-14)
        h1, h2 = 0.3, 0.7
        exact_k2_n2 = (1 - exp(-h1)) * (1 + exp(-h1) - 2 * exp(-h2))
        @test isapprox(rb_order_stat_prob([h1, h2], 2), exact_k2_n2; atol = 1e-14)
        # Uniform input equivalence
        @test isapprox(rb_order_stat_prob([1 - exp(-h1), 1 - exp(-h2)], 2; input = :uniform),
                       exact_k2_n2; atol = 1e-14)

        # Extreme tail stability: H = [1e-4, 2e-4, 3e-4], n = 5 => P ~ O(1e-10)
        lp_tiny = rb_order_stat_logprob([1e-4, 2e-4, 3e-4], 5)
        @test isfinite(lp_tiny) && lp_tiny < -20.0
        # Exact small-H leading asymptotic for n=5, k=3: P(U_(1)<=u1, U_(2)<=u2, U_(3)<=u3)
        # By exact formula for 3rd-order polynomial: check against brute-force at moderate H=[0.15, 0.35, 0.6]
        H3 = [0.15, 0.35, 0.60]
        p_exact3 = rb_order_stat_prob(H3, 5)
        hits = 0
        for rep in 1:40_000
            ns = SellkeNoise(77, rep)
            qs = sort([draw_exp(ns, LANE_Q_IND, i, 0, 1) for i in 1:5])
            if qs[1] <= H3[1] && qs[2] <= H3[2] && qs[3] <= H3[3]
                hits += 1
            end
        end
        @test abs(p_exact3 - hits / 40_000) < 4 * sqrt(p_exact3 * (1 - p_exact3) / 40_000)

        # Dirac dwell: exact 1-eval zero-SE rare-event probability
        res_dirac = rare_event_final_size(50, 1, 0.6, Dirac(1.0), 8; N = 51, method = :rb_esscher)
        @test res_dirac.se == 0.0
        @test res_dirac.n_samples == 1
        @test 0.0 < res_dirac.prob < 0.05

        # Subcritical Exponential SIR (R0 = 0.55, S0 = 60, I0 = 1, k = 10): all 4 methods agree!
        r_ess  = rare_event_final_size(60, 1, 0.55, Exponential(1.0), 10; N = 61, method = :rb_esscher, n_samples = 1500, seed = 11)
        r_pl   = rare_event_final_size(60, 1, 0.55, Exponential(1.0), 10; N = 61, method = :rb_plain,   n_samples = 1500, seed = 11)
        r_stop = rare_event_final_size(60, 1, 0.55, Exponential(1.0), 10; N = 61, method = :stopping_is, n_samples = 4000, seed = 11)
        r_mc   = rare_event_final_size(60, 1, 0.55, Exponential(1.0), 10; N = 61, method = :naive_mc,   n_samples = 20_000, seed = 11)
        @test r_ess.prob > 0.0
        @test abs(r_ess.prob - r_mc.prob) < 4.0 * sqrt(r_ess.se^2 + r_mc.se^2)
        @test abs(r_ess.prob - r_pl.prob) < 4.0 * sqrt(r_ess.se^2 + r_pl.se^2)
        @test abs(r_ess.prob - r_stop.prob) < 4.0 * sqrt(r_ess.se^2 + r_stop.se^2)
        @test r_ess.vrf_vs_mc > 8.0
        @test r_ess.rel_error < 0.10

        # Deep rare event (p < 1e-7) across non-Markovian Gamma, Weibull & LogNormal dwells
        for d_nm in (Gamma(3.0, 1.0 / 3.0), weibull_mean_cv(1.0, 0.52), LogNormal(-0.125, 0.5))
            r_deep = rare_event_final_size(100, 1, 0.40, d_nm, 20; N = 101,
                                           method = :rb_esscher, n_samples = 1500, seed = 5)
            @test 0.0 < r_deep.prob < 1e-4
            @test r_deep.rel_error < 0.25
            @test r_deep.vrf_vs_mc > 100.0
        end

        # SellkeProblem dispatch + parameter-space RB exceedance
        sir_sub = @reaction_network begin
            β / (S + I + R), S + I --> 2I
            γ, I --> R
        end
        prob_sub = SellkeProblem(sir_sub, [:S => 60, :I => 1, :R => 0], (0.0, 100.0),
                                 [:β => 0.55, :γ => 1.0])
        r_prob = rare_event_final_size(prob_sub, 10; method = :rb_esscher, n_samples = 1000, seed = 11)
        @test abs(r_prob.prob - r_ess.prob) < 4.0 * sqrt(r_prob.se^2 + r_ess.se^2)

        r_post = rare_event_exceedance_posterior(prob_sub, 8, Gamma(4.0, 0.15); n_samples = 1000, seed = 3)
        @test 0.0 < r_post.prob < 1.0
        @test r_post.method === :beta_rb
        @test r_post.rel_error < 0.15
    end

    # =======================================================================
    # 5. Global Sensitivity Analysis (Sobol') & Coupled Counterfactuals
    # =======================================================================
    @testset "Epistemic–Aleatoric Sobol' GSA & Coupled Counterfactuals" begin
        sir = @reaction_network begin
            β / (S + I + R), S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(sir, [:S => 190, :I => 10, :R => 0], (0.0, 80.0),
                             [:β => 0.35, :γ => 0.14])

        sob = sellke_sobol(prob,
                           [:β => Uniform(0.22, 0.50), :γ => Uniform(0.10, 0.18)],
                           sol -> 190 - sol[:S][end];
                           n_samples = 128, lanes = [:thresholds, :dwell],
                           seed = 42, bootstrap = 100)
        @test length(sob.factors) == 4
        @test sob.factors == [:β, :γ, :thresholds, :dwell]
        @test sob.kinds == [:epistemic, :epistemic, :aleatoric, :aleatoric]
        # Law of total variance: epistemic + aleatoric ≈ 1
        @test isapprox(sob.epistemic_share + sob.aleatoric_share, 1.0; atol = 0.15)
        @test sob.epistemic_share > 0.3
        @test all(st >= -0.05 for st in sob.ST)
        # Reproducible across calls
        sob2 = sellke_sobol(prob,
                            [:β => Uniform(0.22, 0.50), :γ => Uniform(0.10, 0.18)],
                            sol -> 190 - sol[:S][end];
                            n_samples = 128, lanes = [:thresholds, :dwell],
                            seed = 42, bootstrap = 100)
        @test sob.S1 == sob2.S1 && sob.ST == sob2.ST
        # Pretty printing works
        io = IOBuffer()
        show(io, sob)
        @test occursin("Aggregate Epistemic Share", String(take!(io)))

        # Pure aleatoric decomposition on non-Markovian branching model
        seir_br = @sellke_network begin
            β / (S + E + Ia + Is + R), S + Ia --> E + Ia
            β / (S + E + Ia + Is + R), S + Is --> E + Is
            @branch E begin
                p_a,     ~ Gamma(3.0, 1.0), E --> Ia
                1 - p_a, ~ Gamma(3.0, 1.0), E --> Is
            end
            (~ Gamma(2.0, 2.5)), Ia --> R
            (~ Weibull(2.0, 5.0)), Is --> R
        end
        prob_br = SellkeProblem(seir_br, [:S => 150, :E => 0, :Ia => 5, :Is => 5, :R => 0],
                                (0.0, 80.0), [:β => 0.35, :p_a => 0.5])
        sob_ale = sellke_sobol(prob_br, Pair{Symbol, UnivariateDistribution}[],
                               sol -> 150 - sol[:S][end];
                               n_samples = 64, lanes = :auto, seed = 7, bootstrap = 50)
        @test :branch in sob_ale.factors
        @test sob_ale.epistemic_share == 0.0
        @test sob_ale.aleatoric_share == 1.0

        # Prospective coupled counterfactual via @interventions
        iv_mitigate = @interventions begin
            scale_param(:β, 0.8; during = TimeSpan(5.0, 80.0))
        end
        cf = compare_interventions(prob, nothing, iv_mitigate,
                                   sol -> 190 - sol[:S][end];
                                   n_replicates = 80, seed = 19)
        @test cf.mean_diff < -5.0
        @test cf.ci95_diff[2] < 0.0
        @test cf.corr > 0.7
        @test cf.vrf > 3.0
        io_cf = IOBuffer()
        show(io_cf, cf)
        @test occursin("Empirical VRF", String(take!(io_cf)))

        # Retrospective conditioned counterfactual on a non-Markovian Gamma-SIR outbreak
        sir_gam = @sellke_network begin
            β / (S + I + R), S + I --> 2I
            (~ Gamma(4.0, 1.0 / (4.0 * γ))), I --> R
        end
        prob_obs = SellkeProblem(sir_gam, [:S => 300, :I => 8, :R => 0], (0.0, 80.0),
                                 [:β => 0.38, :γ => 0.14])
        obs_sol = solve(prob_obs, SellkeIndividual(); seed = 101, save_events = true)
        iv_early = @interventions begin
            scale_param(:β, 0.75; during = TimeSpan(10.0, 80.0))
        end
        retro = retrospective_counterfactual(prob_obs, obs_sol, 10.0, iv_early,
                                             sol -> sol[:R][end] + sol[:I][end];
                                             n_replicates = 60, seed = 55)
        @test retro.t_intervene == 10.0
        @test retro.u_at_intervention == obs_sol(10.0)
        @test retro.conditioned_ages isa InitialHistory
        @test retro.residuals isa SellkeResidualResult
        @test retro.counterfactual.mean_diff < 0.0
        @test retro.counterfactual.vrf > 2.0
        io_r = IOBuffer()
        show(io_r, retro)
        @test occursin("RetrospectiveResult", String(take!(io_r)))
    end

end
