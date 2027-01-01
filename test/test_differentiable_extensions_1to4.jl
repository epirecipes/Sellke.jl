using Test
using LinearAlgebra
using Distributions
using Random
using SpecialFunctions
using Statistics
using Sellke
using Sellke.Experimental

function _ext14_fd_grad(f, q::Vector{Float64}; eps_fd::Float64 = 1e-6)
    g = similar(q)
    qp = copy(q)
    qm = copy(q)
    for i in eachindex(q)
        h = eps_fd * max(1.0, abs(q[i]))
        qp[i] = q[i] + h
        qm[i] = q[i] - h
        g[i] = (f(qp) - f(qm)) / (2.0 * h)
        qp[i] = q[i]
        qm[i] = q[i]
    end
    return g
end

@testset "Differentiable Sellke Extensions 1-4 (SEIR, Delayed, Interop, Control)" begin

    # =========================================================================
    # 1. Structured SEIR, Asymmetric Beta(a,b) Shedding & Interval-Censored R
    # =========================================================================
    @testset "1. Structured SEIR, Asymmetric C^1 Shedding & Interval-Censored Removals" begin
        # 1a. General Beta(a,b) kernel endpoints, C^1 smoothness, and exact unit integral
        for (sa, sb) in ((3.0, 3.0), (4.5, 3.2), (3.0, 5.0), (5.0, 3.0))
            inv_B = exp(-logbeta(sa, sb))
            k0 = Sellke.Experimental._beta_ab_kernel(0.0, sa, sb, inv_B)
            k1 = Sellke.Experimental._beta_ab_kernel(1.0, sa, sb, inv_B)
            @test k0.ψ == 0.0 && k0.dψ == 0.0 && k0.Ψ == 0.0
            @test k1.ψ == 0.0 && k1.dψ == 0.0 && k1.Ψ == 1.0
            # Verify dΨ/du == ψ and dψ/du == dψ via FD at interior points
            for u in (0.15, 0.42, 0.78)
                h = 1e-6
                kp = Sellke.Experimental._beta_ab_kernel(u + h, sa, sb, inv_B)
                km = Sellke.Experimental._beta_ab_kernel(u - h, sa, sb, inv_B)
                ku = Sellke.Experimental._beta_ab_kernel(u, sa, sb, inv_B)
                @test isapprox((kp.Ψ - km.Ψ) / (2h), ku.ψ; rtol = 1e-7)
                @test isapprox((kp.ψ - km.ψ) / (2h), ku.dψ; rtol = 1e-6)
            end
        end

        # 1b. Exact finite-difference gradient check: two-level SEIR + asymmetric Beta(4.5, 3.2) + interval-censored tied removals
        sim_seir = simulate_structured_seir_outbreak(
            [4, 4, 4], [1], 0.35, 0.90, :weibull, 5.0, 3.0;
            latent_family = :gamma, latent_scale = 1.5, latent_shape = 2.5,
            shed_a = 4.5, shed_b = 3.2, λ_ext = 0.02, t0 = 0.0, T_end = 30.0,
            bin_width = 1.0, seed = 4101,
        )
        @test sim_seir.outbreak isa StructuredSEIROutbreak
        p_seir = SellkeStructuredSEIRPosterior(
            sim_seir.outbreak;
            inf_family = :weibull, latent_family = :gamma,
            shed_a = 4.5, shed_b = 3.2, two_level_mixing = true,
            infer_inf_scale = true, infer_inf_shape = true,
            infer_latent_scale = true, infer_latent_shape = true,
            λ_ext = 0.02,
        )
        @test p_seir isa AbstractSellkePosterior
        D_s = posterior_dim(p_seir)
        # Construct valid interior q near simulation truth
        q_s = zeros(Float64, D_s)
        q_s[1] = log(0.35); q_s[2] = log(0.90)
        q_s[3] = log(5.0);  q_s[4] = log(3.0)
        q_s[5] = log(1.5);  q_s[6] = log(2.5)
        n_cases = length(sim_seir.removal_times)
        off_zD = 6
        off_zE = off_zD + p_seir.n_zD
        off_ηR = off_zE + p_seir.n_zE
        for k in 1:n_cases
            di = p_seir.d_latent_idx[k]
            if di > 0
                q_s[off_zD + di] = quantile(Normal(), clamp(cdf(Weibull(3.0, 5.0), sim_seir.inf_durations[k]), 1e-3, 1 - 1e-3))
            end
            ei = p_seir.e_latent_idx[k]
            if ei > 0
                q_s[off_zE + ei] = quantile(Normal(), clamp(cdf(Gamma(2.5, 1.5), sim_seir.latent_durations[k]), 1e-3, 1 - 1e-3))
            end
            ri = p_seir.r_latent_idx[k]
            if ri > 0
                lo = sim_seir.outbreak.removal_lo[k]; hi = sim_seir.outbreak.removal_hi[k]
                frac = clamp((sim_seir.removal_times[k] - lo) / (hi - lo), 0.05, 0.95)
                q_s[off_ηR + ri] = log(frac / (1.0 - frac))
            end
        end
        r_seir = logdensity_and_gradient(p_seir, q_s)
        @test isfinite(r_seir.logp)
        g_fd = _ext14_fd_grad(x -> logdensity_and_gradient(p_seir, x).logp, q_s; eps_fd = 1e-6)
        @test isapprox(r_seir.grad, g_fd; rtol = 2e-5, atol = 1e-5)

        # 1c. Exact gradient check for unknown founder times (flat founder convention) + :gamma inf + :weibull latent
        ob_unk = StructuredSEIROutbreak(
            sim_seir.outbreak.S0_by_group,
            sim_seir.removal_times,
            sim_seir.groups;
            founder_indices = [1],
            founder_infection_times = nothing,
            founder_onset_times = nothing,
            t0 = -50.0, T_end = 30.0,
        )
        p_unk = SellkeStructuredSEIRPosterior(
            ob_unk;
            inf_family = :gamma, latent_family = :weibull,
            shed_a = 3.0, shed_b = 3.0, two_level_mixing = true,
            infer_inf_scale = true, infer_inf_shape = true,
            infer_latent_scale = true, infer_latent_shape = true,
            λ_ext = 0.02,
        )
        q_u = vcat([log(0.4), log(0.8), log(2.0), log(2.5), log(3.5), log(2.5)],
                   fill(0.1, p_unk.n_zD), fill(-0.1, p_unk.n_zE))
        r_u = logdensity_and_gradient(p_unk, q_u)
        @test isfinite(r_u.logp)
        g_u_fd = _ext14_fd_grad(x -> logdensity_and_gradient(p_unk, x).logp, q_u; eps_fd = 1e-6)
        @test isapprox(r_u.grad, g_u_fd; rtol = 2e-5, atol = 1e-5)

        # 1d. Exact continuous-time normalization check for SEIR + 2 groups (with asymmetric Beta(4,3) shedding!)
        # 1 founder in group 1 (onset -0.3, removal 0.7, D=1.0), 1 susceptible in group 1, 0 in group 2 -> integrates to 1.0
        pr_norm = logpdf(Normal(0.0, 2.0), log(0.6)) + logpdf(Normal(0.0, 2.0), log(1.2))
        ob_esc = StructuredSEIROutbreak([1, 0], [0.7], [1];
                                        founder_indices = [1], founder_infection_times = [-0.5],
                                        founder_onset_times = [-0.3], t0 = 0.0, T_end = 0.5)
        p_esc = SellkeStructuredSEIRPosterior(ob_esc; inf_family = :dirac, latent_family = :dirac,
                                              shed_a = 4.0, shed_b = 3.0, two_level_mixing = true,
                                              infer_inf_scale = false, fixed_inf_scale = 1.0,
                                              infer_latent_scale = false, fixed_latent_scale = 0.2,
                                              λ_ext = 0.3)
        prob_0 = exp(logdensity_and_gradient(p_esc, [log(0.6), log(1.2)]).logp - pr_norm)
        ts_g = range(1e-8, 0.5 - 1e-8; length = 601); dt_g = step(ts_g)
        vals_1 = [begin
            # Secondary infected at t2 => onset t2 + 0.2, removal R2 = t2 + 1.2
            ob1 = StructuredSEIROutbreak([1, 0], [0.7, t2 + 1.2], [1, 1];
                                         founder_indices = [1], founder_infection_times = [-0.5],
                                         founder_onset_times = [-0.3], t0 = 0.0, T_end = 0.5)
            p1 = SellkeStructuredSEIRPosterior(ob1; inf_family = :dirac, latent_family = :dirac,
                                               shed_a = 4.0, shed_b = 3.0, two_level_mixing = true,
                                               infer_inf_scale = false, fixed_inf_scale = 1.0,
                                               infer_latent_scale = false, fixed_latent_scale = 0.2,
                                               λ_ext = 0.3)
            exp(logdensity_and_gradient(p1, [log(0.6), log(1.2)]).logp - pr_norm)
        end for t2 in ts_g]
        tot_seir_norm = prob_0 + (0.5 * vals_1[1] + sum(vals_1[2:end-1]) + 0.5 * vals_1[end]) * dt_g
        @test isapprox(tot_seir_norm, 1.0; atol = 1e-4)

        # 1e. Exact tied-bin symmetry normalization check: S0 = 2 in 1 group, non-interacting λ_ext = 0.8 on (0, 0.5],
        # single daily bin covering ALL removals (1.0, 1.5] for Dirac D = 1.0!
        # Prob(0 inf) + Prob(1 inf in bin) + Prob(2 inf in same tied bin) == 1.0!
        # With exact tied-bin 1/2! factor, integrating over (η1, η2) ∈ R^2 matches binomial(2,2)*p^2 = p^2!
        q_ex = [log(1e-12)]
        pr_ex = logpdf(Normal(0.0, 2.0), q_ex[1])
        ob_b2 = StructuredSEIROutbreak([2], [0.5, 1.25, 1.25], [1, 1, 1];
                                       founder_indices = [1], founder_infection_times = [-0.5],
                                       founder_onset_times = [-0.5],
                                       removal_intervals = [(0.5, 0.5), (1.0, 1.5), (1.0, 1.5)],
                                       t0 = 0.0, T_end = 0.5)
        p_b2 = SellkeStructuredSEIRPosterior(ob_b2; inf_family = :dirac, latent_family = :none,
                                             two_level_mixing = false, infer_inf_scale = false,
                                             fixed_inf_scale = 1.0, λ_ext = 0.8)
        # Integrate over u1, u2 ∈ (0, 1)^2 via η = logit(u) -> exact ∫ du1 du2 = (1 - exp(-0.4))^2
        ng_u = 25
        us = [(i - 0.5) / ng_u for i in 1:ng_u]
        du = 1.0 / ng_u
        prob_2_num = 0.0
        for u1 in us, u2 in us
            η1 = log(u1 / (1.0 - u1)); η2 = log(u2 / (1.0 - u2))
            lp = logdensity_and_gradient(p_b2, [q_ex[1], η1, η2]).logp - pr_ex
            # Remove sigmoid Jacobian dη/du = 1/(u(1-u)) -> multiply by 1/(u1(1-u1)*u2(1-u2)) to integrate over du1 du2
            prob_2_num += exp(lp) / (u1 * (1.0 - u1) * u2 * (1.0 - u2)) * du * du
        end
        prob_2_exact = (1.0 - exp(-0.8 * 0.5))^2
        @test isapprox(prob_2_num, prob_2_exact; rtol = 5e-3)
    end

    # =========================================================================
    # 2. Scalable Delayed, Right-Truncated & Imperfectly Reported Multi-Lag Bridge
    # =========================================================================
    @testset "2. Delayed & Imperfectly Reported Multi-Lag Sellke Bridge" begin
        β_true = [2.2, 2.0, 1.6, 1.2, 1.0, 1.1, 1.4, 1.7, 1.5, 1.2]
        sim_d = simulate_delayed_outbreak(
            5000, 30, β_true;
            kernel = :gamma, L_max = 5, kernel_scale = 1.4, kernel_shape = 2.5,
            D_max = 3, delay_scale = 1.1, delay_shape = 2.0,
            ρ = 0.55, obs_model = :negbin, obs_bg = 0.2, obs_disp = 20.0, seed = 4201,
        )
        @test sim_d.outbreak isa DelayedTimeSeriesOutbreak

        # 2a. Exact FD gradient check: :mean_field mode (totals & triangle, Poisson & NegBin, Gamma & Weibull)
        for (use_tri, om, kern, tv) in (
            (false, :poisson, :gamma,   true),
            (true,  :negbin,  :gamma,   true),
            (true,  :poisson, :weibull, false),
        )
            pd = SellkeDelayedBridgePosterior(
                sim_d.outbreak;
                mode = :mean_field, use_triangle = use_tri, obs_model = om, kernel = kern,
                L_max = 5, D_max = 3, time_varying = tv,
                infer_rho = true, infer_kernel_scale = true, infer_kernel_shape = true,
                infer_delay_scale = true, infer_delay_shape = true,
                obs_bg = 0.2, obs_disp = 20.0,
            )
            @test pd isa AbstractSellkePosterior
            q_d = vcat(
                fill(log(1.5), pd.n_β),
                [0.2, log(1.4), log(2.5), log(1.1), log(2.0)],
            )
            r_d = logdensity_and_gradient(pd, q_d)
            @test isfinite(r_d.logp)
            g_fd = _ext14_fd_grad(x -> logdensity_and_gradient(pd, x).logp, q_d; eps_fd = 1e-6)
            @test isapprox(r_d.grad, g_fd; rtol = 1e-5, atol = 1e-5)
        end

        # 2b. Exact FD gradient check: :latent_incidence stick-breaking mode (both totals and triangle!)
        for use_tri in (false, true)
            pl = SellkeDelayedBridgePosterior(
                sim_d.outbreak;
                mode = :latent_incidence, use_triangle = use_tri, obs_model = :negbin,
                kernel = :gamma, L_max = 5, D_max = 3, time_varying = true,
                infer_rho = true, infer_kernel_scale = true, infer_kernel_shape = true,
                infer_delay_scale = true, infer_delay_shape = true,
                obs_bg = 0.2, obs_disp = 20.0,
            )
            q_l = vcat(
                fill(log(1.5), pl.n_β),
                [0.2, log(1.4), log(2.5), log(1.1), log(2.0)],
                fill(-4.0, length(β_true)),
            )
            r_l = logdensity_and_gradient(pl, q_l)
            @test isfinite(r_l.logp)
            g_fd = _ext14_fd_grad(x -> logdensity_and_gradient(pl, x).logp, q_l; eps_fd = 1e-6)
            @test isapprox(r_l.grad, g_fd; rtol = 2e-5, atol = 1e-5)
        end

        # 2c. End-to-end NUTS recovery of constant β, ρ, and delay scale on large N = 10,000 reporting triangle
        sim_big = simulate_delayed_outbreak(
            10000, 50, fill(1.8, 12);
            kernel = :gamma, L_max = 5, kernel_scale = 1.4, kernel_shape = 2.5,
            D_max = 3, delay_scale = 1.2, delay_shape = 2.0,
            ρ = 0.60, obs_model = :poisson, obs_bg = 0.1, seed = 4202,
        )
        p_big = SellkeDelayedBridgePosterior(
            sim_big.outbreak;
            mode = :mean_field, use_triangle = true, obs_model = :poisson,
            kernel = :gamma, L_max = 5, D_max = 3, time_varying = false,
            infer_rho = true, infer_delay_scale = true, infer_delay_shape = false,
            fixed_kernel_scale = 1.4, fixed_kernel_shape = 2.5, fixed_delay_shape = 2.0,
            obs_bg = 0.1, prior_log_β = (log(1.5), 1.0), prior_rho_beta = (2.0, 2.0),
            prior_log_delay_scale = (log(1.0), 1.0),
        )
        rn = sellke_nuts(p_big, [log(1.4), 0.0, log(1.0)]; n_samples = 250, n_warmup = 150, seed = 4203)
        β_hat = mean(exp.(view(rn.samples, :, 1)))
        ρ_hat = mean(1.0 ./ (1.0 .+ exp.(-view(rn.samples, :, 2))))
        dsc_hat = mean(exp.(view(rn.samples, :, 3)))
        @test abs(β_hat - 1.8) < 0.25
        @test abs(ρ_hat - 0.60) < 0.12
        @test abs(dsc_hat - 1.2) < 0.35
    end

    # =========================================================================
    # 3. Ecosystem Interop, Fast L-BFGS MAP, Laplace & Warm-Started NUTS
    # =========================================================================
    @testset "3. AbstractSellkePosterior, L-BFGS MAP, Laplace & Warm-Start NUTS" begin
        # 3a. Verify all 6 posteriors subtype AbstractSellkePosterior
        c1 = ClusterOutbreak(8, 1, 4)
        @test SellkeBridgePosterior([c1]; family = :dirac) isa AbstractSellkePosterior
        ts1 = simulate_time_indexed_outbreak(200, 5, fill(1.8, 8); seed = 4301).outbreak
        p_ti = SellkeTimeIndexedBridgePosterior(ts1; kernel = :gamma, L_max = 4,
                                                time_varying = false,
                                                infer_kernel_scale = true, infer_kernel_shape = true)
        @test p_ti isa AbstractSellkePosterior

        # 3b. L-BFGS MAP achieves near-zero gradient norm & improves logp
        q0 = [log(1.2), log(1.0), log(1.5)]
        r0 = logdensity_and_gradient(p_ti, q0)
        map_r = sellke_map(p_ti, q0; max_iters = 200, grad_tol = 1e-7)
        @test map_r.converged
        @test map_r.grad_norm < 1e-6
        @test map_r.logp >= r0.logp

        # 3c. Laplace approximation: SPD covariance, accurate vs. exact NUTS posterior
        lap = sellke_laplace(p_ti, q0; cov_type = :full)
        @test lap.converged
        @test isfinite(lap.log_marginal_approx)
        @test all(x -> x > 0.0, lap.std)
        @test isapprox(lap.chol_lower * lap.chol_lower', lap.cov; rtol = 1e-10)
        draws = sample_laplace(lap, 400; seed = 4302)
        @test size(draws) == (400, 3)

        # 3d. Warm-started multi-chain NUTS (Laplace & ADVI) converges cleanly
        ws_lap = sellke_warmstart_nuts(p_ti, q0; n_chains = 3, n_samples = 200, n_warmup = 100,
                                       init = :laplace, seed = 4303)
        @test ws_lap.max_rhat < 1.05
        @test size(ws_lap.samples) == (600, 3)
        # Mode should lie close to NUTS posterior mean
        @test norm(lap.mode .- ws_lap.mean) < 0.35

        ws_advi = sellke_warmstart_nuts(p_ti, q0; n_chains = 2, n_samples = 150, n_warmup = 100,
                                        init = :advi, seed = 4304)
        @test ws_advi.max_rhat < 1.06
    end

    # =========================================================================
    # 4. Differentiable Stochastic Optimal Control & Vaccine Allocation
    # =========================================================================
    @testset "4. Differentiable Stochastic Control, CVaR & Vaccine Allocation" begin
        # 4a. Exact FD gradient checks for all 4 stochastic bridge risk objectives
        S0 = 12; I0 = 1; β = 2.6; durs = vcat([1.2], fill(1.0, S0))
        v_cov = 0.3; eff = 0.85
        custom_c = [max(0.0, Float64(r - 4))^2 for r in 0:S0]

        for (obj, kw) in (
            (:expected_size, NamedTuple()),
            (:exceedance,    (r_crit = 6,)),
            (:cvar,          (cvar_alpha = 0.85,)),
            (:custom,        (custom_cost = custom_c,)),
        )
            r = sellke_bridge_risk_and_grad(S0, I0, β, durs;
                                            objective = obj, vaccine_coverage = v_cov,
                                            vaccine_efficacy = eff, kw...)
            @test isfinite(r.value)
            @test isapprox(sum(r.pmf), 1.0; atol = 1e-12)
            # Check grad_β
            h = 1e-6
            rp = sellke_bridge_risk_and_grad(S0, I0, β + h, durs; objective = obj, vaccine_coverage = v_cov, vaccine_efficacy = eff, kw...).value
            rm = sellke_bridge_risk_and_grad(S0, I0, β - h, durs; objective = obj, vaccine_coverage = v_cov, vaccine_efficacy = eff, kw...).value
            @test isapprox(r.grad_β, (rp - rm) / (2h); rtol = 1e-5, atol = 1e-6)
            # Check grad_v (increasing vaccination must strictly reduce or maintain risk => grad_v <= 0)
            vp = sellke_bridge_risk_and_grad(S0, I0, β, durs; objective = obj, vaccine_coverage = v_cov + h, vaccine_efficacy = eff, kw...).value
            vm = sellke_bridge_risk_and_grad(S0, I0, β, durs; objective = obj, vaccine_coverage = v_cov - h, vaccine_efficacy = eff, kw...).value
            @test isapprox(r.grad_v, (vp - vm) / (2h); rtol = 1e-5, atol = 1e-6)
            @test r.grad_v < 0.0
            # Check grad_durations
            gd_fd = _ext14_fd_grad(d -> sellke_bridge_risk_and_grad(S0, I0, β, d; objective = obj, vaccine_coverage = v_cov, vaccine_efficacy = eff, kw...).value, durs)
            @test isapprox(r.grad_durations, gd_fd; rtol = 1e-5, atol = 1e-6)
        end

        # 4b. Verify CVaR_α >= Expected Size >= 0 and monotonic in α
        r_e = sellke_bridge_risk_and_grad(S0, I0, β, durs; objective = :expected_size)
        r_c75 = sellke_bridge_risk_and_grad(S0, I0, β, durs; objective = :cvar, cvar_alpha = 0.75)
        r_c95 = sellke_bridge_risk_and_grad(S0, I0, β, durs; objective = :cvar, cvar_alpha = 0.95)
        @test r_c95.value >= r_c75.value >= r_e.value >= 0.0

        # 4c. Constrained vaccine allocation across 4 heterogeneous cohorts
        cohorts = [
            CohortControlSpec(15, 1, 3.2, 1.0; cost = 15.0, weight = 1.0, r_crit = 8, label = "High-R0 school"),
            CohortControlSpec(12, 1, 2.0, 1.0; cost = 12.0, weight = 1.0, r_crit = 6, label = "Moderate ward"),
            CohortControlSpec(10, 1, 1.3, 1.0; cost = 10.0, weight = 1.0, r_crit = 5, label = "Low-R0 ward"),
            CohortControlSpec(8,  1, 2.8, 1.0; cost = 8.0,  weight = 1.5, r_crit = 4, label = "Vulnerable care home"),
        ]
        budget = 18.0
        opt_exp = optimize_vaccine_allocation(cohorts, budget; objective = :expected_size)
        opt_cvar = optimize_vaccine_allocation(cohorts, budget; objective = :cvar, cvar_alpha = 0.90)
        opt_exc = optimize_vaccine_allocation(cohorts, budget; objective = :exceedance)

        for opt in (opt_exp, opt_cvar, opt_exc)
            @test all(v -> -1e-9 <= v <= 1.0 + 1e-9, opt.coverage)
            @test opt.budget_used <= budget + 1e-6
            @test opt.objective_value < opt.baseline_value
            @test opt.risk_reduction > 0.0
        end
        # Compare against uniform feasible coverage u_unif = budget / sum(costs)
        u_unif = budget / sum(c.cost for c in cohorts)
        unif_val = sum(c.weight * sellke_bridge_risk_and_grad(c.S0, c.I0, c.β, c.durations;
                                                              objective = :expected_size,
                                                              vaccine_coverage = u_unif).value for c in cohorts)
        @test opt_exp.objective_value <= unif_val + 1e-6

        # 4d. Time-varying NPI schedule: exact FD gradient check (single & multi-scenario ensemble + capacity overflow)
        sc1 = NPIScenario(1000, 20, 2.5; kernel = :gamma, L_max = 6, kernel_scale = 1.3, kernel_shape = 2.5, weight = 0.6)
        sc2 = NPIScenario(1000, 20, 3.1; kernel = :gamma, L_max = 6, kernel_scale = 1.6, kernel_shape = 2.2, weight = 0.4)
        u_test = [0.1, 0.3, 0.5, 0.4, 0.25, 0.2, 0.15, 0.1]
        r_npi = npi_schedule_objective_and_grad([sc1, sc2], u_test;
                                                w_inf = 1.0, w_peak = 0.2, capacity = 40.0,
                                                c_linear = 5.0, c_quad = 80.0, c_smooth = 30.0)
        g_npi_fd = _ext14_fd_grad(
            x -> npi_schedule_objective_and_grad([sc1, sc2], x;
                                                 w_inf = 1.0, w_peak = 0.2, capacity = 40.0,
                                                 c_linear = 5.0, c_quad = 80.0, c_smooth = 30.0).objective,
            u_test,
        )
        @test isapprox(r_npi.grad, g_npi_fd; rtol = 1e-5, atol = 1e-5)

        # 4e. Closed-loop Inference -> Posterior-Ensemble Robust NPI Optimization
        opt_npi = optimize_npi_schedule([sc1, sc2], 15; u_max = 0.7,
                                        w_inf = 1.0, w_peak = 0.25, capacity = 35.0,
                                        c_linear = 10.0, c_quad = 120.0, c_smooth = 40.0)
        @test all(u -> -1e-9 <= u <= 0.7 + 1e-9, opt_npi.schedule)
        @test opt_npi.objective_value < opt_npi.baseline_value
        @test maximum(opt_npi.expected_incidence) < maximum(opt_npi.baseline_incidence)
    end

    # =========================================================================
    # 5. Astra Audit Regression Tests (Exact Normalization, Boundaries & KKT)
    # =========================================================================
    @testset "5. Astra Audit Regressions (C1-C4, M1-M7, Slice B #1-#10)" begin
        # C1: Exact normalized Beta transition in :latent_incidence integrates identically to 1.0 over η ∈ R!
        # Construct 1-bin problem with S0 = 4, I0 = 1, y = [0], tiny ρ so obs likelihood is ~constant,
        # OR directly integrate exp(trans_logp(η)) over η ∈ [-15, 15] for S0 = 4, p = 1 - exp(-Δ)!
        for (S_val, Δ_val) in ((1.0, 0.5), (4.0, 0.8), (20.0, 0.25))
            p_m = -expm1(-Δ_val)
            q_m = exp(-Δ_val)
            α_m = S_val * p_m
            β_m = S_val * q_m
            η_grid = range(-35.0, 35.0; length = 4001)
            dη = step(η_grid)
            vals = [begin
                lp = Sellke.Experimental._ts_logit_logprobs(η)
                exp(loggamma(S_val) - loggamma(α_m) - loggamma(β_m) + α_m * lp.log_ρ + β_m * lp.log_1mρ)
            end for η in η_grid]
            integ = (0.5 * vals[1] + sum(vals[2:end-1]) + 0.5 * vals[end]) * dη
            @test isapprox(integ, 1.0; atol = 1e-4)
        end

        # C2: Known founder_infection_times without founder_onset_times under SEIR must throw
        ob_c2 = StructuredSEIROutbreak([2], [2.0], [1]; founder_indices = [1], founder_infection_times = [-1.0])
        @test_throws ArgumentError SellkeStructuredSEIRPosterior(ob_c2; inf_family = :exponential, latent_family = :exponential)

        # C3: Known-onset Dirac founder with interval-censored removal (1, 2] has 0 η_R and exact grad w.r.t. log inf_scale!
        ob_c3 = StructuredSEIROutbreak([2], [1.5, 2.5], [1, 1];
                                       founder_indices = [1], founder_onset_times = [0.0],
                                       removal_intervals = [(1.0, 2.0), (2.5, 2.5)],
                                       t0 = 0.0, T_end = 2.0)
        p_c3 = SellkeStructuredSEIRPosterior(ob_c3; inf_family = :dirac, latent_family = :none,
                                             two_level_mixing = false, infer_inf_scale = true,
                                             fixed_inf_scale = 1.5, λ_ext = 0.1)
        @test p_c3.n_ηR == 0
        q_c3 = [log(0.8), log(1.5)]
        r_c3 = logdensity_and_gradient(p_c3, q_c3)
        @test isfinite(r_c3.logp)
        g_c3_fd = _ext14_fd_grad(x -> logdensity_and_gradient(p_c3, x).logp, q_c3)
        @test isapprox(r_c3.grad, g_c3_fd; rtol = 1e-5, atol = 1e-5)

        # C4 & L3: Triangle diagonal mismatch rejected; exact cell-summed background for Poisson totals
        @test_throws ArgumentError DelayedTimeSeriesOutbreak(10, 1, [99, 0]; reporting_triangle = [1 0; 0 -1])
        # Poisson totals vs triangle must agree identically on 1-bin D_max=4 problem (bg/5)!
        ob_c4 = DelayedTimeSeriesOutbreak(100, 5, [3]; reporting_triangle = reshape([3, -1, -1, -1, -1], 1, 5))
        p_tri = SellkeDelayedBridgePosterior(ob_c4; mode = :mean_field, use_triangle = true,
                                             obs_model = :poisson, D_max = 4, obs_bg = 0.5,
                                             time_varying = false, infer_rho = false, fixed_rho = 0.5)
        p_tot = SellkeDelayedBridgePosterior(ob_c4; mode = :mean_field, use_triangle = false,
                                             obs_model = :poisson, D_max = 4, obs_bg = 0.5,
                                             time_varying = false, infer_rho = false, fixed_rho = 0.5)
        @test isapprox(logdensity_and_gradient(p_tri, [log(1.5)]).logp,
                       logdensity_and_gradient(p_tot, [log(1.5)]).logp; atol = 1e-12)

        # M1: Overlapping nonidentical secondary intervals rejected
        @test_throws ArgumentError StructuredSEIROutbreak(
            [3], [1.0, 2.0, 2.5], [1, 1, 1];
            founder_indices = [1], removal_intervals = [(1.0, 1.0), (1.0, 3.0), (2.0, 4.0)],
        )

        # M3: Simulator with deterministic D=0.5, bin_width=1.0 succeeds (onset 0.0 < Rhi 1.0)
        sim_m3 = simulate_structured_seir_outbreak([3], [1], 0.5, 0.5, :dirac, 0.5, 1.0;
                                                   bin_width = 1.0, t0 = 0.0, T_end = 5.0, seed = 99)
        @test sim_m3.outbreak.removal_lo[1] == 0.0 && sim_m3.outbreak.removal_hi[1] == 1.0

        # M4: Unsorted founder_indices preserves exact metadata association
        ob_m4 = StructuredSEIROutbreak([2], [3.0, 2.0], [1, 1];
                                       founder_indices = [2, 1], founder_onset_times = [0.5, 1.5])
        @test ob_m4.founder_indices == [2, 1] && ob_m4.founder_onset_times == [0.5, 1.5]

        # M5 & M6: Zero-force latent rejected; ηc = 37 stays finite (no 1-f cancellation!)
        ob_z = DelayedTimeSeriesOutbreak(20, 0, [0])
        @test_throws ArgumentError SellkeDelayedBridgePosterior(ob_z; mode = :latent_incidence, λ_ext = 0.0)
        ob_37 = DelayedTimeSeriesOutbreak(20, 1, [5])
        p_37 = SellkeDelayedBridgePosterior(ob_37; mode = :latent_incidence, time_varying = false,
                                            infer_rho = false, fixed_rho = 0.5, D_max = 0)
        @test isfinite(logdensity_and_gradient(p_37, [log(2.0), 37.0]).logp)

        # L1: Large-dispersion NegBin matches Poisson limit without cancellation
        r_nb_lim = Sellke.Experimental._delayed_obs_logp_and_dmu(:negbin, 1, 1.0, 1e12)
        @test isapprox(r_nb_lim.lp, -1.0; atol = 1e-9)

        # Slice B #1, #2, #4, #5, #9, #10
        sc_b = NPIScenario(9, 1, 2.0; kernel = :single_lag)
        @test_throws ArgumentError npi_schedule_objective_and_grad(sc_b, [1.2])
        @test_throws ArgumentError npi_schedule_objective_and_grad(sc_b, [0.2]; capacity_tau = 0.0)
        @test_throws ArgumentError NPIScenario(9, 1, 2.0; weight = Inf)
        # Slice B #2: KKT residual catches non-stationary point even when initial scale is huge
        opt_b2 = optimize_npi_schedule(sc_b, 2; u_max = 1.0, u_init = [1.0, 0.3], w_inf = 1e9, c_smooth = 0.0)
        @test opt_b2.objective_value <= 25.0 + 1e-6
        @test opt_b2.kkt_residual <= 1e-6
        # Slice B #4: CVaR multistart escapes [0.5, 0.5] plateau (CVaR=2.0) to concentrated [1.0, 0.0] (~1.2955)!
        co_cvar = CohortControlSpec(1, 1, 0.4, 1.0)
        opt_b4 = optimize_vaccine_allocation([co_cvar, co_cvar], 1.0; objective = :cvar, cvar_alpha = 0.9)
        @test opt_b4.objective_value < 1.35
    end
end
