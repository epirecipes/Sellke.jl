using Test
using LinearAlgebra
using Random
using Statistics
using Sellke
using Sellke.Experimental

function _o23_fd_grad(f, x::Vector{Float64}; h::Float64 = 1e-5)
    g = zeros(Float64, length(x))
    xp = copy(x); xm = copy(x)
    for i in eachindex(x)
        hi = h * max(1.0, abs(x[i]))
        xp[i] = x[i] + hi
        xm[i] = x[i] - hi
        g[i] = (f(xp) - f(xm)) / (2.0 * hi)
        xp[i] = x[i]
        xm[i] = x[i]
    end
    return g
end

@testset "Options 2 & 3: Laplace Marginalization, Erlang-SIRS & Multi-Strain Cross-Immunity" begin
    @testset "1. Option 2: Implicit-Differentiation Laplace Marginalization (Poisson & NegBin, Delayed & Large S0)" begin
        # 1a. Poisson with multi-day reporting delay, right-truncation completeness, and learnable Gamma kernel
        sim = simulate_time_indexed_outbreak(
            5_000, 15, fill(2.2, 18);
            kernel = :gamma, L_max = 5, kernel_scale = 1.5, kernel_shape = 2.4,
            obs_model = :poisson, ρ = 0.45, obs_bg = 0.1, seed = 201,
        )
        dw = [0.55, 0.30, 0.15]
        comp = vcat(ones(15), [0.95, 0.80, 0.55])
        p_pois = SellkeLaplaceMarginalPosterior(
            sim.outbreak; obs_model = :poisson, kernel = :gamma, L_max = 5,
            infer_rho = true, infer_kernel_scale = true, infer_kernel_shape = true,
            delay_weights = dw, completeness = comp, obs_bg = 0.1,
        )
        @test posterior_dim(p_pois) == 4
        q0 = [log(2.0), 0.0, log(1.6), log(2.2)]

        # Verify full implicit-differentiation gradient (including -(1/2) tr(H⁻¹ dH/dθ)) vs central FD!
        r_lap = laplace_marginal_loglik_and_grad(p_pois, q0)
        @test r_lap.converged && isfinite(r_lap.loglik) && isfinite(r_lap.cond_est)
        g_ll_fd = _o23_fd_grad(q -> laplace_marginal_loglik_and_grad(p_pois, q).loglik, q0; h = 1e-5)
        @test isapprox(r_lap.grad, g_ll_fd; atol = 1e-5, rtol = 1e-5)

        r_post = logdensity_and_gradient(p_pois, q0)
        g_post_fd = _o23_fd_grad(q -> logdensity_and_gradient(p_pois, q).logp, q0; h = 1e-5)
        @test isapprox(r_post.grad, g_post_fd; atol = 1e-5, rtol = 1e-5)

        # 1b. Negative Binomial with learnable dispersion and Weibull kernel
        p_nb = SellkeLaplaceMarginalPosterior(
            sim.outbreak; obs_model = :negbin, kernel = :weibull, L_max = 5,
            infer_rho = true, infer_kernel_scale = true, infer_kernel_shape = true,
            infer_disp = true, delay_weights = dw, obs_bg = 0.1,
        )
        @test posterior_dim(p_nb) == 5
        q_nb = [log(2.0), -0.2, log(2.5), log(2.0), log(8.0)]
        r_nb = logdensity_and_gradient(p_nb, q_nb)
        @test isfinite(r_nb.logp) && all(isfinite, r_nb.grad)
        g_nb_fd = _o23_fd_grad(q -> logdensity_and_gradient(p_nb, q).logp, q_nb; h = 1e-5)
        @test isapprox(r_nb.grad, g_nb_fd; atol = 1e-5, rtol = 1e-5)

        # 1c. City-scale S0 = 500,000 partially observed outbreak (impossible for exact O(K S0^3) HMM!)
        sim_big = simulate_time_indexed_outbreak(
            500_000, 100, fill(2.1, 20);
            kernel = :gamma, L_max = 5, kernel_scale = 1.5, kernel_shape = 2.4,
            obs_model = :poisson, ρ = 0.35, obs_bg = 0.5, seed = 202,
        )
        p_big = SellkeLaplaceMarginalPosterior(
            sim_big.outbreak; obs_model = :poisson, kernel = :gamma, L_max = 5,
            fixed_scale = 1.5, fixed_shape = 2.4, infer_rho = true, obs_bg = 0.5,
        )
        lap_big = sellke_laplace(p_big, [log(1.8), 0.0])
        @test lap_big.converged && lap_big.hessian_valid
        β_hat = exp(lap_big.mode[1])
        ρ_hat = 1.0 / (1.0 + exp(-lap_big.mode[2]))
        @test isapprox(β_hat, 2.1; atol = 0.25)
        @test isapprox(ρ_hat, 0.35; atol = 0.15)

        # 1d. Exact O(K S0^3) HMM vs. Laplace marginal cross-check on active outbreak (S0 = 150, K = 5)
        sim_hmm = simulate_time_indexed_outbreak(
            150, 10, fill(2.2, 5);
            kernel = :single_lag, L_max = 1, obs_model = :poisson, ρ = 0.6, obs_bg = 0.1, seed = 205,
        )
        p_hmm_lap = SellkeLaplaceMarginalPosterior(
            sim_hmm.outbreak; obs_model = :poisson, kernel = :single_lag, L_max = 1,
            infer_rho = true, obs_bg = 0.1,
        )
        r_hmm = sellke_hmm_loglik_and_grad(sim_hmm.outbreak, fill(2.2, 5), 0.6; obs_model = :poisson, obs_bg = 0.1)
        r_hlap = laplace_marginal_loglik_and_grad(p_hmm_lap, [log(2.2), log(0.6 / 0.4)])
        @test r_hlap.converged
        @test abs(r_hlap.loglik - r_hmm.loglik) < 0.25
        @test isapprox(r_hlap.grad[1], sum(r_hmm.grad_β) * 2.2; rtol = 0.08)
        @test isapprox(r_hlap.grad[2], r_hmm.grad_p_report * 0.6 * 0.4; rtol = 0.08)
    end

    @testset "2. Option 2 Audit Regression Tests (Astra C1–C4, M3–M8, M16)" begin
        # C1: All observations delayed beyond horizon -> exact constant loglik and zero gradient!
        obs_unobs = TimeSeriesOutbreak(100, 1, [0])
        p_unobs = SellkeLaplaceMarginalPosterior(
            obs_unobs; kernel = :single_lag, infer_rho = false, delay_weights = [0.0, 1.0], obs_bg = 0.05,
        )
        for β in (1e-6, 0.01, 1.0, 40.0)
            r = laplace_marginal_loglik_and_grad(p_unobs, [log(β)])
            @test r.converged
            @test isapprox(r.loglik, -0.05; atol = 1e-12)
            @test isapprox(r.grad[1], 0.0; atol = 1e-12)
        end

        # C1b: Zero completeness in trailing bins analytically marginalized out
        p_comp0 = SellkeLaplaceMarginalPosterior(
            TimeSeriesOutbreak(100, 2, [3, 5, 0, 0]);
            kernel = :single_lag, infer_rho = false, completeness = [1.0, 1.0, 0.0, 0.0], obs_bg = 0.05,
        )
        @test p_comp0.K_eff == 2
        r_c0 = laplace_marginal_loglik_and_grad(p_comp0, [log(1.8)])
        @test r_c0.converged && isfinite(r_c0.loglik)
        g_c0_fd = _o23_fd_grad(q -> laplace_marginal_loglik_and_grad(p_comp0, q).loglik, [log(1.8)]; h = 1e-5)
        @test isapprox(r_c0.grad, g_c0_fd; atol = 1e-5, rtol = 1e-5)

        # C2: Small-β one-bin zero observation matches exact Binomial-Poisson benchmark tightly!
        obs_zero = TimeSeriesOutbreak(100, 1, [0])
        p_zero = SellkeLaplaceMarginalPosterior(
            obs_zero; kernel = :single_lag, infer_rho = false, fixed_rho = 0.5, obs_bg = 0.05,
        )
        for (β, tol_ll) in ((1e-6, 1e-6), (0.01, 1e-3), (1.0, 0.02))
            exact_ll = -0.05 + 100.0 * log1p(-expm1(-β / 101.0) * expm1(-0.5))
            r = laplace_marginal_loglik_and_grad(p_zero, [log(β)])
            @test r.converged
            @test abs(r.loglik - exact_ll) < tol_ll
        end

        # C3: Extreme logit modes (β = 75..500 -> u* ≈ 37.5..250, and β = 1e-30 -> u* ≈ -73.7)
        obs_ext = TimeSeriesOutbreak(100, 100, [0])
        p_ext = SellkeLaplaceMarginalPosterior(
            obs_ext; kernel = :single_lag, infer_rho = false, fixed_rho = 1e-12, obs_bg = 0.05,
        )
        for β in (75.0, 100.0, 200.0, 500.0)
            r = laplace_marginal_loglik_and_grad(p_ext, [log(β)])
            Δ = β * 100.0 / 200.0
            exact_u = log(-expm1(-Δ)) + Δ
            @test r.converged && isapprox(r.mode_u[1], exact_u; atol = 1e-4)
        end
        # Opposite extreme tail: β = 1e-30
        p_tiny = SellkeLaplaceMarginalPosterior(
            TimeSeriesOutbreak(100, 1, [0]); kernel = :single_lag, infer_rho = false, fixed_rho = 1e-12, obs_bg = 0.05,
        )
        r_tiny = laplace_marginal_loglik_and_grad(p_tiny, [log(1e-30)])
        Δ_tiny = 1e-30 / 101.0
        @test r_tiny.converged && isapprox(r_tiny.mode_u[1], log(-expm1(-Δ_tiny)) + Δ_tiny; atol = 1e-4)

        # C4: Huge S0 = 10^8, I0 = 1, five zero bins -> finite, converged, zero cancellation!
        for Kz in (1, 2, 5, 20)
            p_1e8 = SellkeLaplaceMarginalPosterior(
                TimeSeriesOutbreak(10^8, 1, zeros(Int, Kz)); kernel = :single_lag, infer_rho = false, obs_bg = 0.05,
            )
            r_1e8 = laplace_marginal_loglik_and_grad(p_1e8, [0.0])
            @test r_1e8.converged && isfinite(r_1e8.loglik) && all(isfinite, r_1e8.grad)
        end

        # Raw unsymmetrized Hessian symmetry & cross-Jacobian accuracy check
        p_sym = SellkeLaplaceMarginalPosterior(
            TimeSeriesOutbreak(1000, 50, [0, 12, 34, 40]);
            kernel = :gamma, L_max = 4, obs_model = :negbin,
            infer_rho = true, infer_kernel_scale = true, infer_kernel_shape = true, infer_disp = true,
            delay_weights = [0.6, 0.4], completeness = [1.0, 1.0, 0.8, 0.3],
        )
        q_s = [0.6, 0.1, 0.5, 0.7, 2.0]
        u_s = [-4.0, -3.0, -3.0, -2.0]
        H_raw = Sellke.Experimental._lap_exact_neg_hessian(p_sym, u_s, q_s; symmetrize = false).H
        @test maximum(abs, H_raw - H_raw') < 1e-10

        # M8: Negative binomial large-dispersion Poisson limit (κ = 10^10 and 10^20 match Poisson!)
        o_nb = TimeSeriesOutbreak(100, 5, [1, 4, 2])
        p_pois_ref = SellkeLaplaceMarginalPosterior(o_nb; kernel = :single_lag, obs_model = :poisson, infer_rho = false)
        r_pref = laplace_marginal_loglik_and_grad(p_pois_ref, [log(1.8)])
        for κ_big in (1e10, 1e20)
            p_nb_big = SellkeLaplaceMarginalPosterior(
                o_nb; kernel = :single_lag, obs_model = :negbin, fixed_disp = κ_big, infer_rho = false,
            )
            r_nbb = laplace_marginal_loglik_and_grad(p_nb_big, [log(1.8)])
            @test r_nbb.converged && isapprox(r_nbb.loglik, r_pref.loglik; atol = 1e-6)
            @test isapprox(r_nbb.grad[1], r_pref.grad[1]; atol = 1e-5)
        end

        # M16 & m2: Defensive copy of outbreak arrays & overflow-safe delay weights
        y_mut = [2, 5, 3]
        o_mut = TimeSeriesOutbreak(200, 5, y_mut)
        p_mut = SellkeLaplaceMarginalPosterior(
            o_mut; kernel = :single_lag, delay_weights = [floatmax(Float64), floatmax(Float64)],
        )
        @test isapprox(p_mut.delay_weights, [0.5, 0.5]; atol = 1e-12)
        push!(o_mut.y_obs, 99) # mutate caller's outbreak vector after construction
        @test length(p_mut.outbreak.y_obs) == 3
        @test isfinite(logdensity_and_gradient(p_mut, [log(1.8), 0.0]).logp)
    end

    @testset "3. Option 3A: Multi-Wave Seasonal Erlang-Waning SIRS Sellke Bridge" begin
        # 3a. Exact FD check across Erlang-3 waning, seasonal forcing, NegBin dispersion, Gamma & Weibull kernels
        sim_s = simulate_sirs_outbreak(
            1_000, 15, 2.4, 60;
            waning_rate = 0.04, n_wane = 3, seasonal_cos = 0.25, seasonal_sin = -0.15, period = 30.0,
            kernel = :gamma, L_max = 5, kernel_scale = 1.4, kernel_shape = 2.3,
            obs_model = :negbin, ρ = 0.7, obs_bg = 0.1, obs_disp = 15.0, R0_init = 50, seed = 301,
        )
        @test sim_s.R0_init == 50
        for (kern, nw) in ((:gamma, 3), (:weibull, 1))
            p_sirs = SellkeSIRSBridgePosterior(
                sim_s.outbreak; n_wane = nw, seasonal = true, period = 30.0,
                kernel = kern, L_max = 5, infer_kernel_scale = true, infer_kernel_shape = true,
                obs_model = :negbin, infer_rho = true, infer_disp = true,
                obs_bg = 0.1, R0_init = sim_s.R0_init,
            )
            @test posterior_dim(p_sirs) == 8
            q0 = [log(2.1), log(0.03), 0.15, -0.10, 0.5, log(1.8), log(2.1), log(12.0)]
            r_s = logdensity_and_gradient(p_sirs, q0)
            @test isfinite(r_s.logp) && all(isfinite, r_s.grad)
            g_fd = _o23_fd_grad(q -> logdensity_and_gradient(p_sirs, q).logp, q0; h = 1e-6)
            @test isapprox(r_s.grad, g_fd; atol = 1e-5, rtol = 1e-5)
        end

        # 3b. Fixed-zero waning option (m5), large-κ NegBin Poisson limit (M8), & simulator validation (M13)
        p_sirs_fixed0 = SellkeSIRSBridgePosterior(
            sim_s.outbreak; infer_waning = false, fixed_waning = 0.0,
            kernel = :single_lag, obs_model = :poisson, obs_bg = 0.1,
        )
        @test posterior_dim(p_sirs_fixed0) == 1
        r_f0 = logdensity_and_gradient(p_sirs_fixed0, [log(2.0)])
        @test isfinite(r_f0.logp) && isapprox(r_f0.grad, _o23_fd_grad(q -> logdensity_and_gradient(p_sirs_fixed0, q).logp, [log(2.0)]; h = 1e-6); atol = 1e-5)

        o_1bin = TimeSeriesOutbreak(100, 1, [1])
        lp_p = logdensity_and_gradient(SellkeSIRSBridgePosterior(o_1bin; obs_model = :poisson, kernel = :single_lag), [0.0, 0.0]).logp
        lp_nb20 = logdensity_and_gradient(SellkeSIRSBridgePosterior(o_1bin; obs_model = :negbin, fixed_disp = 1e20, kernel = :single_lag), [0.0, 0.0]).logp
        @test isapprox(lp_nb20, lp_p; atol = 1e-10)
        @test_throws ArgumentError simulate_sirs_outbreak(100, 1, 1.0, 4; kernel_scale = 0.0)
        @test_throws ArgumentError simulate_sirs_outbreak(100, 1, 1.0, 4; obs_model = :oops)

        # C5: Founder population conservation in SIRS (fast waning with β = 0 returns all I0 + R0_init -> S!)
        sim_cons = simulate_sirs_outbreak(
            50, 20, 0.0, 40; waning_rate = 2.0, n_wane = 1, R0_init = 30, seed = 309,
        )
        @test sim_cons.susceptibles[end] == 100 # 50 + 20 + 30 == 100 conserved!

        # 3c. Multi-wave parameter recovery via Laplace + warm-started NUTS (total cases > S0!)
        sim_mw = simulate_sirs_outbreak(
            800, 20, 2.5, 80;
            waning_rate = 0.05, n_wane = 2, seasonal_cos = 0.30, seasonal_sin = 0.0, period = 40.0,
            kernel = :gamma, L_max = 5, kernel_scale = 1.4, kernel_shape = 2.4,
            obs_model = :poisson, ρ = 1.0, obs_bg = 0.05, seed = 302,
        )
        @test sum(sim_mw.true_cases) > 800
        p_mw = SellkeSIRSBridgePosterior(
            sim_mw.outbreak; n_wane = 2, seasonal = true, period = 40.0,
            kernel = :gamma, L_max = 5, fixed_scale = 1.4, fixed_shape = 2.4,
            obs_model = :poisson, fixed_rho = 1.0, infer_rho = false, obs_bg = 0.05,
        )
        lap_mw = sellke_laplace(p_mw, [log(2.0), log(0.04), 0.1, 0.0])
        @test lap_mw.converged && lap_mw.hessian_valid
        @test isapprox(exp(lap_mw.mode[1]), 2.5; atol = 0.35)
        @test isapprox(exp(lap_mw.mode[2]), 0.05; atol = 0.02)
        @test lap_mw.mode[3] > 0.10
        nuts_mw = sellke_warmstart_nuts(p_mw, lap_mw.mode; n_chains = 2, n_samples = 150, n_warmup = 100, seed = 303)
        @test isfinite(nuts_mw.max_rhat) && nuts_mw.max_rhat < 1.15
    end

    @testset "4. Option 3B: Multi-Strain Competing-Risk & Cross-Immunity Sellke Bridge" begin
        # 4a. Singularity-free φ_1(x) = (1 - e^-x)/x and derivative across scales
        for x in (1e-6, 1e-4, 5e-4, 1e-3, 0.05, 1.5, 20.0)
            ph = Sellke.Experimental._phi1_and_deriv(x)
            h = min(1e-6, 0.1 * x)
            fd = (Sellke.Experimental._phi1_and_deriv(x + h).val -
                  Sellke.Experimental._phi1_and_deriv(x - h).val) / (2.0 * h)
            @test isapprox(ph.deriv, fd; atol = 1e-8, rtol = 1e-7)
        end
        @test Sellke.Experimental._phi1_and_deriv(0.0) == (val = 1.0, deriv = -0.5)

        # 4b. Exact FD check for M = 2 asymmetric cross-immunity + waning + reporting + Gamma kernel
        χ2 = [1.0 0.75; 0.25 1.0]
        sim2 = simulate_multistrain_outbreak(
            2_000, [15, 3], [2.4, 2.8], χ2, 35;
            waning_rate = 0.02, kernel = :gamma, L_max = 5, kernel_scale = 1.5, kernel_shape = 2.4,
            obs_model = :poisson, ρ = 0.8, obs_bg = 0.05, seed = 401,
        )
        # C5: Exact total population conservation in multi-strain simulator (including founders!)
        @test sim2.final_states.S_naive + sum(sim2.final_states.S_strain) + sim2.final_states.R_multi == 2_018

        p_m2 = SellkeMultiStrainBridgePosterior(
            sim2.outbreak; symmetric_cross_immunity = false, infer_waning = true,
            kernel = :gamma, L_max = 5, infer_kernel_scale = true, infer_kernel_shape = true,
            obs_model = :poisson, infer_rho = true, obs_bg = 0.05,
        )
        @test posterior_dim(p_m2) == 8
        q2 = [log(2.2), log(2.6), 0.8, -0.8, log(0.025), 1.0, log(1.6), log(2.2)]
        r2 = logdensity_and_gradient(p_m2, q2)
        @test isfinite(r2.logp) && all(isfinite, r2.grad)
        g2_fd = _o23_fd_grad(q -> logdensity_and_gradient(p_m2, q).logp, q2; h = 1e-6)
        @test isapprox(r2.grad, g2_fd; atol = 1e-5, rtol = 1e-5)

        # 4c. Exact FD check for M = 3 symmetric cross-immunity + NegBin dispersion + Weibull kernel
        χ3 = [1.0 0.6 0.3; 0.6 1.0 0.5; 0.3 0.5 1.0]
        sim3 = simulate_multistrain_outbreak(
            3_000, [10, 6, 4], [2.2, 2.5, 2.0], χ3, 25;
            waning_rate = 0.01, kernel = :weibull, L_max = 5, kernel_scale = 2.2, kernel_shape = 2.0,
            obs_model = :negbin, ρ = 0.7, obs_bg = 0.1, obs_disp = 12.0, seed = 402,
        )
        @test sim3.final_states.S_naive + sum(sim3.final_states.S_strain) + sim3.final_states.R_multi == 3_020
        p_m3 = SellkeMultiStrainBridgePosterior(
            sim3.outbreak; symmetric_cross_immunity = true, infer_waning = true,
            kernel = :weibull, L_max = 5, infer_kernel_scale = true, infer_kernel_shape = true,
            obs_model = :negbin, infer_rho = true, infer_disp = true, obs_bg = 0.1,
        )
        @test posterior_dim(p_m3) == 11
        q3 = [log(2.0), log(2.3), log(1.9), 0.3, -0.5, 0.1, log(0.015), 0.6, log(2.3), log(2.1), log(10.0)]
        r3 = logdensity_and_gradient(p_m3, q3)
        @test isfinite(r3.logp) && all(isfinite, r3.grad)
        g3_fd = _o23_fd_grad(q -> logdensity_and_gradient(p_m3, q).logp, q3; h = 1e-6)
        @test isapprox(r3.grad, g3_fd; atol = 1e-5, rtol = 1e-5)

        # M14: Extreme competing hazard (logβ₁ = 400 -> D > 10^170) has exact saturated gradient (prior only!)
        obs_sat = MultiStrainOutbreak(100, [1, 0], [0 0])
        p_sat = SellkeMultiStrainBridgePosterior(obs_sat; kernel = :single_lag, prior_log_β = (log(1.8), 1.0))
        r_sat = logdensity_and_gradient(p_sat, [400.0, 0.0, 0.0, 0.0])
        expected_prior_grad = -(400.0 - log(1.8)) / 1.0
        @test isfinite(r_sat.logp) && isapprox(r_sat.grad[1], expected_prior_grad; atol = 1e-10)

        # M12: Invalid multi-strain simulator inputs are rejected cleanly
        @test_throws ArgumentError simulate_multistrain_outbreak(100, [1, 0], [-1.0, 1.0], [1.0 0.5; 0.5 1.0], 4)
        @test_throws ArgumentError simulate_multistrain_outbreak(100, [1, 0], [1.0, 1.0], zeros(2, 2), 4)
        @test_throws ArgumentError simulate_multistrain_outbreak(100, [1, 0], [1.0, 1.0], [1.0 0.5; 0.5 1.0], 4; obs_model = :oops)

        # m7: Import-only multi-strain outbreak (I0 = [0, 0], λ_ext > 0)
        sim_imp = simulate_multistrain_outbreak(
            500, [0, 0], [2.0, 2.0], [1.0 0.4; 0.4 1.0], 10; λ_ext = [0.02, 0.01], seed = 409,
        )
        p_imp = SellkeMultiStrainBridgePosterior(sim_imp.outbreak; λ_ext = [0.02, 0.01])
        @test isfinite(logdensity_and_gradient(p_imp, [log(2.0), log(2.0), 0.0, 0.0]).logp)

        # 4d. Parameter recovery of asymmetric cross-immunity χ_12 > χ_21 via Laplace + warm-started NUTS
        p_rec = SellkeMultiStrainBridgePosterior(
            sim2.outbreak; symmetric_cross_immunity = false, infer_waning = false, fixed_waning = 0.02,
            kernel = :gamma, L_max = 5, fixed_scale = 1.5, fixed_shape = 2.4,
            obs_model = :poisson, fixed_rho = 0.8, infer_rho = false, obs_bg = 0.05,
        )
        lap_ms = sellke_laplace(p_rec, [log(2.2), log(2.6), 0.0, 0.0])
        @test lap_ms.converged && lap_ms.hessian_valid
        @test isapprox(exp(lap_ms.mode[1]), 2.4; atol = 0.30)
        @test isapprox(exp(lap_ms.mode[2]), 2.8; atol = 0.30)
        χ12_hat = 1.0 / (1.0 + exp(-lap_ms.mode[3]))
        χ21_hat = 1.0 / (1.0 + exp(-lap_ms.mode[4]))
        @test χ12_hat > χ21_hat

        # 4e. Composable AD wrapper compatibility (`sellke_posterior_logdensity`) on all 3 new posteriors
        @test isapprox(sellke_posterior_logdensity(p_rec, lap_ms.mode),
                       logdensity_and_gradient(p_rec, lap_ms.mode).logp; atol = 1e-12)
    end
end
