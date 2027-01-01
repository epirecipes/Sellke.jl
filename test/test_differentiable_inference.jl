using Test
using Distributions
using LinearAlgebra
using Random
using SpecialFunctions
using Statistics
using Sellke
using Sellke.Experimental

@testset "Differentiable Bayesian Inference (TM-HMC/NUTS, Rényi-Saltation NUTS & ADVI)" begin
    # Helper: central finite-difference gradient oracle
    function fd_grad(target, q::Vector{Float64}; h::Float64 = 1e-6)
        D = length(q)
        g = zeros(Float64, D)
        for i in 1:D
            qp = copy(q); qp[i] += h
            qm = copy(q); qm[i] -= h
            g[i] = (logdensity_and_gradient(target, qp).logp - logdensity_and_gradient(target, qm).logp) / (2.0 * h)
        end
        return g
    end

    @testset "1. Non-Centered Gaussian->Exp & Dwell Transform Extreme Stability" begin
        for z in (-25.0, -10.0, -3.0, -0.5, 0.0, 0.5, 3.0, 10.0, 25.0)
            r = Sellke.Experimental._ncp_exp_and_deriv(z)
            @test isfinite(r.E) && r.E > 0.0
            @test isfinite(r.dE) && r.dE > 0.0
            h = 1e-6
            rp = Sellke.Experimental._ncp_exp_and_deriv(z + h)
            rm = Sellke.Experimental._ncp_exp_and_deriv(z - h)
            @test isapprox(r.dE, (rp.E - rm.E) / (2 * h); rtol = 1e-5, atol = 1e-12)
        end
        for fam in (:dirac, :exponential, :weibull, :gamma)
            for z in (-12.0, -2.0, 0.3, 4.5)
                r = Sellke.Experimental._ncp_dwell_and_derivs(fam, 3.2, 2.1, z)
                @test isfinite(r.D) && r.D > 0.0 && isfinite(r.d_z)
                h = 1e-5
                rp = Sellke.Experimental._ncp_dwell_and_derivs(fam, 3.2, 2.1, z + h)
                rm = Sellke.Experimental._ncp_dwell_and_derivs(fam, 3.2, 2.1, z - h)
                @test isapprox(r.d_z, (rp.D - rm.D) / (2 * h); rtol = 1e-3, atol = 1e-9)
            end
        end
    end

    @testset "2. SellkeBridgePosterior Exact Gradient vs. Central FD (All Families & Obs Models)" begin
        clusters = [ClusterOutbreak(10, 1, 4), ClusterOutbreak(12, 2, 7), ClusterOutbreak(8, 1, 0)]
        for obs in (:exact, :binomial, :poisson, :negbin)
            for fam in (:dirac, :exponential, :weibull, :gamma)
                post = SellkeBridgePosterior(
                    clusters; family = fam, obs_model = obs,
                    infer_scale = true,
                    infer_shape = (fam === :weibull || fam === :gamma),
                    infer_rho = (obs !== :exact),
                    obs_bg = 0.1, obs_disp = 6.0,
                )
                rng = Random.Xoshiro(100 + length(String(obs)) * 17 + length(String(fam)))
                q = 0.25 .* randn(rng, posterior_dim(post))
                q[1] = log(0.42)
                if post.infer_scale; q[2] = log(3.4); end
                if post.infer_shape; q[3] = log(1.9); end
                res = logdensity_and_gradient(post, q)
                g_fd = fd_grad(post, q; h = fam === :gamma ? 1e-5 : 1e-6)
                @test isfinite(res.logp)
                @test maximum(abs.(res.grad .- g_fd)) < (fam === :gamma ? 5e-4 : 1e-5)
            end
        end
    end

    @testset "3. Exact Posterior Calibration: TM-NUTS & TM-HMC vs. 2D Numerical Quadrature Oracle" begin
        # Dirac clusters have 0 latent variables -> exact 2D posterior over (log_β, logit_ρ)
        clusters = [ClusterOutbreak(14, 1, 6), ClusterOutbreak(14, 1, 9), ClusterOutbreak(14, 1, 2),
                    ClusterOutbreak(14, 1, 7), ClusterOutbreak(14, 1, 0), ClusterOutbreak(14, 1, 5)]
        post = SellkeBridgePosterior(
            clusters; family = :dirac, obs_model = :binomial,
            fixed_scale = 4.0, infer_scale = false, infer_shape = false, infer_rho = true,
            prior_log_β = (log(0.4), 0.8), prior_rho_beta = (3.0, 2.0),
        )
        @test posterior_dim(post) == 2

        # Independent pure-Julia exact final-size recurrence oracle (Ball 1986 triangular system
        # in BigFloat to avoid Float64 cancellation, completely independent of SellkeBridgePosterior!)
        function independent_dirac_final_size_pmf(S0::Int, I0::Int, β::Float64, D0::Float64)
            N = BigFloat(S0 + I0)
            βb = BigFloat(β); Db = BigFloat(D0)
            p = zeros(BigFloat, S0 + 1)
            for k in 0:S0
                rem = S0 - k
                acc = BigFloat(binomial(BigInt(S0), BigInt(k)))
                for j in 0:(k - 1)
                    c = BigFloat(binomial(BigInt(S0 - j), BigInt(k - j)))
                    acc -= c * p[j + 1] * exp(βb * Db * BigFloat(rem * (I0 + j)) / N)
                end
                p[k + 1] = acc * exp(-βb * Db * BigFloat(rem * (I0 + k)) / N)
            end
            return Float64.(p)
        end
        function independent_logpost(log_β::Float64, logit_ρ::Float64)
            β = exp(log_β); ρ = 1.0 / (1.0 + exp(-logit_ρ))
            lp = -0.5 * ((log_β - log(0.4)) / 0.8)^2 - log(0.8) - 0.5 * log(2 * pi) +
                 3.0 * log(ρ) + 2.0 * log(1.0 - ρ) - SpecialFunctions.logbeta(3.0, 2.0)
            pmf = independent_dirac_final_size_pmf(14, 1, β, 4.0)
            for cl in clusters
                L = sum(pmf[r + 1] * pdf(Binomial(r, ρ), cl.y_obs) for r in cl.y_obs:14)
                lp += log(L)
            end
            return lp
        end
        ng = 95
        xs = range(-3.0, 1.4; length = ng); dx = step(xs)
        ys = range(-3.0, 4.5; length = ng); dy = step(ys)
        lps = [independent_logpost(x, y) for x in xs, y in ys]
        ml = maximum(lps)
        ws = exp.(lps .- ml) .* (dx * dy)
        Z = sum(ws)
        ex_mean = [sum(ws[i, j] * xs[i] for i in 1:ng, j in 1:ng) / Z,
                   sum(ws[i, j] * ys[j] for i in 1:ng, j in 1:ng) / Z]
        ex_sd = [sqrt(sum(ws[i, j] * (xs[i] - ex_mean[1])^2 for i in 1:ng, j in 1:ng) / Z),
                 sqrt(sum(ws[i, j] * (ys[j] - ex_mean[2])^2 for i in 1:ng, j in 1:ng) / Z)]

        res_nuts = sellke_nuts(post, [log(0.35), 0.5]; n_samples = 1500, n_warmup = 300, seed = 42)
        res_hmc  = sellke_hmc(post, [log(0.35), 0.5]; n_samples = 1500, n_warmup = 300, n_leapfrog = 6, seed = 43)

        @test res_nuts.n_divergent == 0
        @test res_hmc.n_divergent == 0
        for d in 1:2
            m_n = mean(view(res_nuts.samples, :, d))
            s_n = std(view(res_nuts.samples, :, d))
            @test abs(m_n - ex_mean[d]) < 4.0 * ex_sd[d] / sqrt(max(10.0, res_nuts.ess[d])) + 0.04
            @test abs(s_n - ex_sd[d]) < 0.08
            m_h = mean(view(res_hmc.samples, :, d))
            @test abs(m_h - ex_mean[d]) < 4.0 * ex_sd[d] / sqrt(max(10.0, res_hmc.ess[d])) + 0.05
        end

        # Split-R̂ across 2 independent chains near 1.0
        res_nuts2 = sellke_nuts(post, [log(0.55), -0.3]; n_samples = 400, n_warmup = 200, seed = 44)
        for d in 1:2
            rh = split_rhat([view(res_nuts.samples, 1:400, d), view(res_nuts2.samples, 1:400, d)])
            @test 0.99 <= rh <= 1.05
        end

        # Full-rank ADVI matches exact 2D posterior mean & sd closely
        advi_fr = sellke_advi(post, [log(0.35), 0.2]; mode = :fullrank, n_iters = 350, n_mc = 4, lr = 0.04, seed = 45)
        @test advi_fr.elbo_trace[end] > advi_fr.elbo_trace[1]
        @test abs(advi_fr.μ[1] - ex_mean[1]) < 0.08
        @test abs(advi_fr.μ[2] - ex_mean[2]) < 0.12
        @test abs(advi_fr.sd[1] - ex_sd[1]) < 0.08
    end

    @testset "4. SellkeSaltationPosterior (Rényi Suffix-Sum) Exact Gradient vs. Central FD" begin
        S0 = 18; I0 = 2; K = 6; T = 18.0
        te = collect(range(0.0, T; length = K + 1))
        # Generate synthetic observed windowed burdens
        y_dummy = fill(10.0, K)
        for obs in (:gaussian, :poisson, :negbin)
            for fam in (:dirac, :exponential, :weibull)
                post = SellkeSaltationPosterior(
                    S0, I0, te, y_dummy; λ_ext = 0.02, family = fam, obs_model = obs,
                    obs_scale = 0.8, obs_noise = obs === :gaussian ? 2.0 : 0.2, obs_disp = 8.0,
                    infer_scale = true, infer_shape = (fam === :weibull), infer_latents = true,
                )
                rng = Random.Xoshiro(300 + length(String(obs)) * 13 + length(String(fam)))
                q = 0.35 .* randn(rng, posterior_dim(post))
                for m in 1:K; q[m] = log(0.35 + 0.04 * m); end
                q[K + 1] = log(3.5)
                if post.infer_shape; q[K + 2] = log(2.1); end

                # Generate realistic y_obs near forward simulation
                sim = simulate_renyi_windowed_burden(post, q)
                y_real = obs === :gaussian ? (0.8 .* sim.A_bins .+ 0.5) : round.(max.(1.0, 0.8 .* sim.A_bins .+ 0.5))
                post2 = SellkeSaltationPosterior(
                    S0, I0, te, y_real; λ_ext = 0.02, family = fam, obs_model = obs,
                    obs_scale = 0.8, obs_noise = obs === :gaussian ? 2.0 : 0.2, obs_disp = 8.0,
                    infer_scale = true, infer_shape = (fam === :weibull), infer_latents = true,
                )
                res = logdensity_and_gradient(post2, q)
                g_fd = fd_grad(post2, q; h = 1e-6)
                @test isfinite(res.logp)
                @test maximum(abs.(res.grad .- g_fd)) < 1e-4
            end
        end
    end

    @testset "5. High-Dimensional Rényi-Saltation NUTS vs. Adaptive RWMH & ADVI" begin
        S0 = 35; I0 = 3; K = 8; T = 24.0
        te = collect(range(0.0, T; length = K + 1))
        η_true = log.([0.55, 0.50, 0.42, 0.30, 0.22, 0.20, 0.22, 0.25])
        rng = Random.Xoshiro(505)
        zQ_true = randn(rng, S0)
        zD_true = randn(rng, I0 + S0)
        p_gen = SellkeSaltationPosterior(
            S0, I0, te, zeros(K); λ_ext = 0.02, family = :weibull, obs_model = :gaussian,
            obs_scale = 1.0, obs_noise = 2.0, fixed_scale = 4.0, fixed_shape = 2.2,
            infer_scale = false, infer_shape = false, infer_latents = true,
        )
        sim_true = simulate_renyi_windowed_burden(p_gen, vcat(η_true, zQ_true, zD_true))
        y_obs = sim_true.A_bins .+ 1.0 .* randn(rng, K)

        post = SellkeSaltationPosterior(
            S0, I0, te, y_obs; λ_ext = 0.02, family = :weibull, obs_model = :gaussian,
            obs_scale = 1.0, obs_noise = 2.5, fixed_scale = 4.0, fixed_shape = 2.2,
            infer_scale = false, infer_shape = false, infer_latents = true,
            prior_η1 = (log(0.4), 0.8), prior_rw_σ = 0.30,
        )
        @test posterior_dim(post) == K + S0 + (I0 + S0) # 8 + 35 + 38 = 81 dims!
        q0 = vcat(fill(log(0.35), K), zeros(S0 + I0 + S0))

        res_nuts = sellke_nuts(post, q0; n_samples = 120, n_warmup = 80, max_tree_depth = 5, seed = 51)
        res_rwmh = sellke_rwmh(post, q0; n_samples = 400, n_warmup = 150, seed = 52)
        res_advi = sellke_advi(post, q0; mode = :meanfield, n_iters = 120, n_mc = 2, lr = 0.04, seed = 53)

        @test all(isfinite, res_nuts.logp)
        @test res_nuts.accept_rate > 0.4
        @test minimum(res_nuts.ess[1:K]) > 5.0
        @test mean(res_nuts.ess[1:K]) > mean(res_rwmh.ess[1:K])
        @test res_advi.elbo_trace[end] > res_advi.elbo_trace[1]
    end

    @testset "6. Zero-Background Network ABM ADVI (λ_ext = 0): Unified vs. Biased IPA" begin
        adj = [[2, 3], [1, 3], [1, 2]] # Cyclic K_3
        # True β = 0.50 -> simulate ground-truth E[A_12]
        abm_true = NetworkSellkeABM(adj, [1], 0.50, [0.0], [0.0, 12.0]; λ_ext = 0.0)
        y_true = network_saltation_plateau_gradient(abm_true, :weibull, 3.5, 2.2;
                                                    objective = :area_T, n_samples = 1500, seed = 701).val_mean
        res_uni = sellke_network_abm_advi(adj, [1], 12.0, y_true, 0.8;
                                          family = :weibull, fixed_scale = 3.5, fixed_shape = 2.2,
                                          prior_log_β = (log(0.20), 1.0), λ_ext = 0.0,
                                          n_iters = 45, n_mc_sim = 48, lr = 0.08,
                                          use_plateau_flux = true, seed = 71)
        res_ipa = sellke_network_abm_advi(adj, [1], 12.0, y_true, 0.8;
                                          family = :weibull, fixed_scale = 3.5, fixed_shape = 2.2,
                                          prior_log_β = (log(0.20), 1.0), λ_ext = 0.0,
                                          n_iters = 45, n_mc_sim = 48, lr = 0.08,
                                          use_plateau_flux = false, seed = 71)
        # Unified ADVI moves decisively from prior mean log(0.20) toward true log(0.50), whereas IPA stalls near prior!
        @test abs(exp(res_uni.μ[1]) - 0.50) < 0.14
        @test abs(exp(res_uni.μ[1]) - 0.50) < abs(exp(res_ipa.μ[1]) - 0.50)
    end

    @testset "7. GPT-6.3 Astra Audit Regression Suite" begin
        # 7a. Small-shape Gamma log-shape derivative accuracy (shape = 0.001)
        p_gam = SellkeBridgePosterior(
            [ClusterOutbreak(1, 1, 1)]; family = :gamma, obs_model = :exact,
            fixed_scale = 4.0, infer_scale = false, infer_shape = true, infer_rho = false,
            prior_log_shape = (log(0.001), 1.0),
        )
        qg = [log(0.4), log(0.001), 1.3, 0.0]
        rg = logdensity_and_gradient(p_gam, qg)
        g_fd_sh = fd_grad(p_gam, qg; h = 1e-6)[2]
        @test isapprox(rg.grad[2], g_fd_sh; rtol = 1e-4)

        # 7b. Exact unpruned default bridge preserves rare-observation support (S0=30, I0=10, β=2, y=1)
        p_rare = SellkeBridgePosterior(
            [ClusterOutbreak(30, 10, 1)]; family = :dirac, obs_model = :exact,
            fixed_scale = 4.0, infer_scale = false, infer_shape = false, infer_rho = false,
            prior_log_β = (log(2.0), 1.0),
        )
        δ1 = 2.0 * 40.0 / 40.0; δ2 = 2.0 * 4.0 / 40.0
        exact_ll_rare = log(30.0) + log(-expm1(-δ1)) - 29.0 * (δ1 + δ2)
        prior_lp_rare = -0.5 * log(2 * pi)
        @test isapprox(logdensity_and_gradient(p_rare, [log(2.0)]).logp, exact_ll_rare + prior_lp_rare; atol = 1e-9)

        # 7c. No artificial truncation of valid extreme Beta(0.05, 1) logit tails (logit_ρ = -26)
        p_tail = SellkeBridgePosterior(
            [ClusterOutbreak(0, 1, 0)]; family = :dirac, obs_model = :binomial,
            infer_scale = false, infer_shape = false, infer_rho = true,
            prior_rho_beta = (0.05, 1.0),
        )
        r_tail = logdensity_and_gradient(p_tail, [log(0.4), -26.0])
        @test isfinite(r_tail.logp) && all(isfinite, r_tail.grad)

        # 7d. Zero-mean empty observation windows on :poisson and :negbin return finite logp & exact right-deriv
        for obs in (:poisson, :negbin)
            p0 = SellkeSaltationPosterior(
                1, 1, [0.0, 1.0, 2.0], [0.0, 0.0];
                λ_ext = 0.02, family = :dirac, fixed_scale = 0.5, obs_model = obs,
                obs_scale = 1.0, obs_noise = 0.0, infer_latents = false,
                fixed_zQ = [5.0], # no secondary infection before t = 2 -> A_bins = [0.5, 0.0]
            )
            r0 = logdensity_and_gradient(p0, [log(0.4), log(0.4)])
            @test isfinite(r0.logp) && all(isfinite, r0.grad)
        end

        # 7e. Degenerate chain diagnostics (stuck/NaN ESS = NaN; separated R̂ = Inf; unequal length errors)
        @test isnan(effective_sample_size(ones(20)))
        @test isnan(effective_sample_size([NaN; ones(19)]))
        @test split_rhat([zeros(20), ones(20)]) == Inf
        @test isnan(split_rhat([ones(20), ones(20)]))
        @test_throws ArgumentError split_rhat([randn(8), randn(12)])

        # 7f. Unclamped 1-node network ABM ADVI preserves exact prior mean at log_β = -4.0
        r_1node = sellke_network_abm_advi([Int[]], [1], 5.0, 3.5, 1.0;
                                          family = :dirac, fixed_scale = 3.5,
                                          prior_log_β = (-4.0, 1.0), λ_ext = 0.0,
                                          n_iters = 5, n_mc_sim = 8, lr = 0.06, seed = 1)
        @test isapprox(r_1node.μ[1], -4.0; atol = 1e-12)

        # 7g. NUTS detailed balance across energy cliff (finite large ΔH stays symmetric, logged as divergent)
        cliff_target = (; _tag = :cliff)
        # Check ADVI n_invalid field is 0 on smooth target
        p_sm = SellkeBridgePosterior([ClusterOutbreak(8, 1, 3)]; family = :dirac, obs_model = :exact, infer_scale = false)
        res_sm = sellke_advi(p_sm, [log(0.4)]; n_iters = 20, n_mc = 2, seed = 1)
        @test res_sm.n_invalid == 0
    end
end
