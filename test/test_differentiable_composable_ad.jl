using Test
using LinearAlgebra
using Random
using Statistics
using Sellke
using Sellke.Experimental

function _cad_fd_grad(f, x::Vector{Float64}; h::Float64 = 1e-6)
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

@testset "Composable Autodiff Primitives, Covariate & Hierarchical Posteriors" begin
    @testset "1. Final-size log-likelihood & risk primitives" begin
        S0 = 12; I0 = 1; Z = 7; β = 2.1
        durs = vcat([1.2], [0.8 + 0.05 * k for k in 1:S0])
        r = sellke_finalsize_loglik_and_grad(S0, I0, Z, β, durs)
        @test isfinite(r.loglik) && r.loglik < 0.0
        @test sellke_finalsize_loglik(S0, I0, Z, β, durs) == r.loglik

        # FD check on (β, durations)
        x0 = vcat([β], durs)
        g_fd = _cad_fd_grad(x -> sellke_finalsize_loglik(S0, I0, Z, x[1], x[2:end]), x0)
        @test isapprox(r.grad_β, g_fd[1]; atol = 1e-6, rtol = 1e-6)
        @test isapprox(r.grad_durations, g_fd[2:end]; atol = 1e-6, rtol = 1e-6)

        # Scalar D0 overload
        rs = sellke_finalsize_loglik_and_grad(S0, I0, Z, β, 1.3)
        gs_fd = _cad_fd_grad(x -> sellke_finalsize_loglik(S0, I0, Z, x[1], x[2]), [β, 1.3])
        @test isapprox(rs.grad_β, gs_fd[1]; atol = 1e-6, rtol = 1e-6)
        @test isapprox(rs.grad_D0, gs_fd[2]; atol = 1e-6, rtol = 1e-6)

        # Boundary β = 0, Z = 0
        r0 = sellke_finalsize_loglik_and_grad(S0, I0, 0, 0.0, 1.0)
        @test isapprox(r0.loglik, 0.0; atol = 1e-12)
        @test isapprox(r0.grad_β, -Float64(S0 * I0) / Float64(S0 + I0); atol = 1e-10)

        # Out-of-support returns -Inf safely, invalid Z throws
        @test sellke_finalsize_loglik(S0, I0, Z, -0.5, 1.0) == -Inf
        @test sellke_finalsize_loglik(S0, I0, Z, β, -1.0) == -Inf
        @test_throws ArgumentError sellke_finalsize_loglik(S0, I0, S0 + 1, β, 1.0)

        # Final-size risk scalar wrapper matches bridge
        for obj in (:expected_size, :exceedance, :cvar)
            v_risk = sellke_finalsize_risk(S0, I0, β, 0.35, 1.0; objective = obj, r_crit = 6, cvar_alpha = 0.90)
            rb = sellke_bridge_risk_and_grad(S0, I0, β, 1.0; objective = obj, r_crit = 6, cvar_alpha = 0.90, vaccine_coverage = 0.35)
            @test v_risk == rb.value
        end
    end

    @testset "2. Time-indexed Sellke log-likelihood primitive (Gamma, Weibull, single_lag)" begin
        obs = simulate_time_indexed_outbreak(200, 3, fill(2.2, 16); kernel = :gamma, L_max = 6,
                                             kernel_scale = 1.6, kernel_shape = 2.4, seed = 42).outbreak
        K = length(obs.y_obs)
        β_vec = [1.5 + 0.05 * m for m in 1:K]

        for kern in (:gamma, :weibull, :single_lag)
            r = sellke_timeseries_loglik_and_grad(obs, β_vec, 1.7, 2.2; kernel = kern, L_max = 6, λ_ext = 0.01)
            @test isfinite(r.loglik)
            @test sellke_timeseries_loglik(obs, β_vec, 1.7, 2.2; kernel = kern, L_max = 6, λ_ext = 0.01) == r.loglik

            x0 = vcat(β_vec, [1.7, 2.2])
            g_fd = _cad_fd_grad(x -> sellke_timeseries_loglik(obs, x[1:K], x[K + 1], x[K + 2];
                                                              kernel = kern, L_max = 6, λ_ext = 0.01), x0)
            @test isapprox(r.grad_β, g_fd[1:K]; atol = 1e-5, rtol = 1e-6)
            if kern === :single_lag
                @test r.grad_scale == 0.0 && r.grad_shape == 0.0
            else
                @test isapprox(r.grad_scale, g_fd[K + 1]; atol = 1e-5, rtol = 1e-6)
                @test isapprox(r.grad_shape, g_fd[K + 2]; atol = 1e-5, rtol = 1e-6)
            end
        end

        # Scalar β overload
        rs = sellke_timeseries_loglik_and_grad(obs, 2.1, 1.7, 2.2; kernel = :gamma, L_max = 6)
        gs_fd = _cad_fd_grad(x -> sellke_timeseries_loglik(obs, x[1], x[2], x[3]; kernel = :gamma, L_max = 6),
                             [2.1, 1.7, 2.2])
        @test isapprox([rs.grad_β, rs.grad_scale, rs.grad_shape], gs_fd; atol = 1e-5, rtol = 1e-6)

        # Out-of-support returns -Inf safely
        @test sellke_timeseries_loglik(obs, -1.0, 1.7, 2.2) == -Inf
        @test sellke_timeseries_loglik(obs, 2.0, -0.5, 2.2) == -Inf
    end

    @testset "3. Log-space HMM log-likelihood primitive" begin
        obs_hmm = TimeSeriesOutbreak(25, 2, [2, 3, 2, 1, 0]; dt = 1.0)
        K = length(obs_hmm.y_obs)
        β_vec = [1.8, 2.0, 1.5, 1.3, 1.1]

        for om in (:binomial, :poisson, :negbin)
            r = sellke_hmm_loglik_and_grad(obs_hmm, β_vec, 0.72; obs_model = om)
            @test isfinite(r.loglik)
            @test sellke_hmm_loglik(obs_hmm, β_vec, 0.72; obs_model = om) == r.loglik

            x0 = vcat(β_vec, [0.72])
            g_fd = _cad_fd_grad(x -> sellke_hmm_loglik(obs_hmm, x[1:K], x[K + 1]; obs_model = om), x0)
            @test isapprox(r.grad_β, g_fd[1:K]; atol = 1e-5, rtol = 1e-5)
            @test isapprox(r.grad_p_report, g_fd[K + 1]; atol = 1e-5, rtol = 1e-5)
        end

        # Scalar β overload
        rs = sellke_hmm_loglik_and_grad(obs_hmm, 1.7, 0.68; obs_model = :binomial)
        gs_fd = _cad_fd_grad(x -> sellke_hmm_loglik(obs_hmm, x[1], x[2]; obs_model = :binomial), [1.7, 0.68])
        @test isapprox([rs.grad_β, rs.grad_p_report], gs_fd; atol = 1e-5, rtol = 1e-5)

        @test isapprox(sellke_hmm_loglik(obs_hmm, 1.7, 1.0; obs_model = :binomial),
                       sellke_timeseries_loglik(obs_hmm, 1.7, 1.0, 1.0; kernel = :single_lag); atol = 1e-12)
        @test sellke_hmm_loglik(obs_hmm, 1.7, 1.2) == -Inf
        @test sellke_hmm_loglik(obs_hmm, 0.0, 0.7) == -Inf
    end

    @testset "4. SellkeCovariateTimeSeriesPosterior (GLM + RW + learnable kernel)" begin
        K = 24
        # Covariates: intercept + intervention step + smooth mobility trend
        X = hcat(ones(K), [m >= 10 ? 1.0 : 0.0 for m in 1:K], [(m - 12.5) / 10.0 for m in 1:K])
        γ_true = [0.95, -0.75, -0.15]
        β_true = exp.(X * γ_true)
        obs = simulate_time_indexed_outbreak(400, 8, β_true; kernel = :gamma, L_max = 6,
                                             kernel_scale = 1.5, kernel_shape = 2.5, seed = 101).outbreak

        # Pure GLM + learnable Gamma kernel
        p_glm = SellkeCovariateTimeSeriesPosterior(
            obs, X; kernel = :gamma, L_max = 6,
            infer_kernel_scale = true, infer_kernel_shape = true, include_rw = false,
        )
        @test posterior_dim(p_glm) == 5
        q0 = [0.5, -0.3, 0.0, log(1.8), log(2.0)]
        r_glm = logdensity_and_gradient(p_glm, q0)
        g_fd = _cad_fd_grad(q -> sellke_posterior_logdensity(p_glm, q), q0)
        @test isapprox(r_glm.grad, g_fd; atol = 1e-5, rtol = 1e-6)

        # GLM + random walk residual + Weibull kernel
        p_rw = SellkeCovariateTimeSeriesPosterior(
            obs, X; kernel = :weibull, L_max = 6,
            infer_kernel_scale = true, infer_kernel_shape = true, include_rw = true,
        )
        @test posterior_dim(p_rw) == 3 + K + 2
        q_rw = vcat([0.6, -0.4, -0.1], 0.05 .* sin.(1:K), [log(2.5), log(2.0)])
        r_rw = logdensity_and_gradient(p_rw, q_rw)
        g_rw_fd = _cad_fd_grad(q -> sellke_posterior_logdensity(p_rw, q), q_rw)
        @test isapprox(r_rw.grad, g_rw_fd; atol = 1e-5, rtol = 1e-6)

        # MAP + Laplace recovery of negative intervention coefficient γ_2 < 0
        lap = sellke_laplace(p_glm, q0)
        @test lap.converged && lap.hessian_valid
        @test lap.mode[1] > 0.3
        @test lap.mode[2] < -0.2
    end

    @testset "5. SellkeHierarchicalTimeSeriesPosterior (non-centered partial pooling)" begin
        rng = MersenneTwister(2027)
        μ_true = log(1.9); τ_true = 0.25; G = 5
        β_groups = [exp(μ_true + τ_true * randn(rng)) for _ in 1:G]
        outbreaks = [simulate_time_indexed_outbreak(150, 3, fill(β_groups[g], 14);
                                                    kernel = :gamma, L_max = 5,
                                                    kernel_scale = 1.4, kernel_shape = 2.2,
                                                    seed = 500 + g).outbreak
                     for g in 1:G]

        p_hier = SellkeHierarchicalTimeSeriesPosterior(
            outbreaks; kernel = :gamma, L_max = 5,
            infer_kernel_scale = true, infer_kernel_shape = true,
        )
        @test posterior_dim(p_hier) == 2 + G + 2
        q0 = vcat([log(1.5), log(0.3)], zeros(G), [log(1.5), log(2.0)])
        r_h = logdensity_and_gradient(p_hier, q0)
        g_h_fd = _cad_fd_grad(q -> sellke_posterior_logdensity(p_hier, q), q0)
        @test isapprox(r_h.grad, g_h_fd; atol = 1e-5, rtol = 1e-6)

        # Fast MAP + warm-started NUTS sanity check
        lap_h = sellke_laplace(p_hier, q0)
        @test lap_h.converged && lap_h.hessian_valid
        @test isapprox(exp(lap_h.mode[1]), 1.9; atol = 0.6)
        res_nuts = sellke_warmstart_nuts(p_hier, q0; n_chains = 2, n_samples = 150, n_warmup = 100, seed = 77)
        @test isfinite(res_nuts.max_rhat) && res_nuts.max_rhat < 1.15
    end

    @testset "6. Astra audit boundary, stability & support regressions (C1-C4, M1-M5, M10, m2-m3)" begin
        # C1: Final-size log-space underflow/overflow (β = 1440, 1600; Z = 0 and Z > 0)
        for β_big in (1440.0, 1600.0)
            r_big = sellke_finalsize_loglik_and_grad(1, 1, 0, β_big, 1.0)
            @test isapprox(r_big.loglik, -0.5 * β_big; atol = 1e-10)
            @test isapprox(r_big.grad_β, -0.5; atol = 1e-12)
            @test isapprox(r_big.grad_D0, -0.5 * β_big; atol = 1e-10)
        end
        # Deep underflow with Z > 0 (log-space recursion stays finite and exact!)
        r_z1 = sellke_finalsize_loglik_and_grad(5, 1, 1, 500.0, 1.0)
        @test isfinite(r_z1.loglik) && r_z1.loglik < -300.0
        @test isfinite(r_z1.grad_β) && isfinite(r_z1.grad_D0)

        # m3: D0 == 0.0 consistent between scalar and vector
        r_d0_s = sellke_finalsize_loglik_and_grad(4, 1, 0, 2.0, 0.0)
        r_d0_v = sellke_finalsize_loglik_and_grad(4, 1, 0, 2.0, zeros(5))
        @test r_d0_s.loglik == 0.0 && r_d0_v.loglik == 0.0
        @test isapprox(r_d0_s.grad_D0, -4.0 * 1.0 * 2.0 / 5.0; atol = 1e-12)

        # C2: Time-series extreme lag-kernel tail (shape = 650, 700)
        obs_c2 = TimeSeriesOutbreak(2, 1, [1])
        for sh_big in (650.0, 700.0)
            r_c2 = sellke_timeseries_loglik_and_grad(obs_c2, 1.0, 1.0, sh_big; kernel = :gamma, L_max = 2)
            @test isfinite(r_c2.loglik) && isfinite(r_c2.grad_β)
            @test isfinite(r_c2.grad_scale) && isfinite(r_c2.grad_shape)
        end

        # C4: HMM binomial score near ρ = prevfloat(1.0)
        for s_cnt in (3, 5, 7)
            obs_c4 = TimeSeriesOutbreak(s_cnt, 1, [s_cnt])
            r_c4 = sellke_hmm_loglik_and_grad(obs_c4, 1.0, prevfloat(1.0); obs_model = :binomial)
            @test isapprox(r_c4.grad_p_report, Float64(s_cnt) / prevfloat(1.0); atol = 1e-10)
        end

        # M1 & M2: HMM near β = 1e-310 and exact boundary β = 0 / ρ = 1
        obs_m2 = TimeSeriesOutbreak(2, 1, [0])
        r_m2 = sellke_hmm_loglik_and_grad(obs_m2, 1e-310, 0.5; obs_model = :binomial)
        @test isfinite(r_m2.loglik) && isapprox(r_m2.grad_β, -2.0 / 3.0 * 0.5; atol = 1e-12)
        r_m1_b0 = sellke_hmm_loglik_and_grad(obs_m2, 0.0, 0.5; obs_model = :binomial)
        @test r_m1_b0.loglik == 0.0 && isfinite(r_m1_b0.grad_β)
        r_m1_r1 = sellke_hmm_loglik_and_grad(TimeSeriesOutbreak(3, 1, [3]), 1.5, 1.0; obs_model = :binomial)
        @test isfinite(r_m1_r1.loglik) && isapprox(r_m1_r1.grad_p_report, 3.0; atol = 1e-12)

        # M3: Impossible exact observation returns -Inf and zero gradients & rejected by posteriors
        obs_imp = TimeSeriesOutbreak(1, 1, [2])
        r_imp = sellke_timeseries_loglik_and_grad(obs_imp, 1.0, 1.0, 1.0)
        @test r_imp.loglik == -Inf && r_imp.grad_β == 0.0 && r_imp.grad_scale == 0.0 && r_imp.grad_shape == 0.0
        @test_throws ArgumentError SellkeCovariateTimeSeriesPosterior(obs_imp, ones(1, 1))
        @test_throws ArgumentError SellkeHierarchicalTimeSeriesPosterior([obs_imp])

        # M4 & m2: Non-finite hyperparameters and L_max == 1 kernel inference rejected
        obs_ok = TimeSeriesOutbreak(5, 1, [0, 0])
        @test_throws ArgumentError SellkeCovariateTimeSeriesPosterior(obs_ok, ones(2, 1); rw_sigma = Inf)
        @test_throws ArgumentError SellkeHierarchicalTimeSeriesPosterior([obs_ok]; prior_log_τ = (NaN, 1.0))
        @test_throws ArgumentError SellkeCovariateTimeSeriesPosterior(obs_ok, ones(2, 1); kernel = :gamma, L_max = 1, infer_kernel_scale = true)
        @test_throws ArgumentError SellkeHierarchicalTimeSeriesPosterior([obs_ok]; kernel = :gamma, L_max = 1, infer_kernel_shape = true)

        # M5: No arbitrary cutoff at log_β = -501 for zero-incidence outbreak
        p_zero = SellkeCovariateTimeSeriesPosterior(obs_ok, ones(2, 1); kernel = :single_lag)
        r_z501 = logdensity_and_gradient(p_zero, [-501.0])
        @test isfinite(r_z501.logp) && isfinite(r_z501.grad[1])

        # M10: Saturated last susceptible (λ_ext = floatmax()) avoids 0 * Inf -> NaN
        obs_sat = TimeSeriesOutbreak(1, 1, [1]; dt = 2.0)
        r_sat = sellke_timeseries_loglik_and_grad(obs_sat, 1.0, 1.0, 1.0; kernel = :single_lag, λ_ext = floatmax())
        @test isfinite(r_sat.loglik) && r_sat.loglik == 0.0 && all(isfinite, [r_sat.grad_β, r_sat.grad_scale, r_sat.grad_shape])
    end
end
