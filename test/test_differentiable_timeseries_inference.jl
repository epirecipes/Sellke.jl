using Test
using Random
using Statistics
using Distributions
using SpecialFunctions: loggamma, logbeta
using Sellke
using Sellke.Experimental

function _ts_fd_grad(post, q::Vector{Float64}; h::Float64 = 1e-6)
    g = zeros(Float64, length(q))
    qp = copy(q)
    qm = copy(q)
    for i in eachindex(q)
        qp[i] = q[i] + h
        qm[i] = q[i] - h
        lp_p = logdensity_and_gradient(post, qp).logp
        lp_m = logdensity_and_gradient(post, qm).logp
        g[i] = (lp_p - lp_m) / (2.0 * h)
        qp[i] = q[i]
        qm[i] = q[i]
    end
    return g
end

@testset "Smooth Time-Series & Removal-Time Sellke Bayesian Inference" begin
    @testset "1. SellkeTimeIndexedBridgePosterior — Exact Daily Incidence & Log-Space Stability" begin
        β_sched = [2.6, 2.5, 2.2, 1.4, 1.0, 1.1, 1.8, 2.3, 2.4, 2.0]
        sim_g = simulate_time_indexed_outbreak(
            180, 6, β_sched; kernel = :gamma, L_max = 6, dt = 1.0,
            kernel_scale = 1.4, kernel_shape = 2.6, λ_ext = 0.0, obs_model = :exact, seed = 11,
        )
        p_g_const = SellkeTimeIndexedBridgePosterior(
            sim_g.outbreak; kernel = :gamma, L_max = 6, obs_model = :exact,
            time_varying = false, infer_kernel_scale = true, infer_kernel_shape = true,
            λ_ext = 0.0,
        )
        @test posterior_dim(p_g_const) == 3
        q_g = [log(2.1), log(1.3), log(2.4)]
        r_g = logdensity_and_gradient(p_g_const, q_g)
        @test isfinite(r_g.logp)
        @test maximum(abs.(r_g.grad .- _ts_fd_grad(p_g_const, q_g))) < 1e-6

        p_g_tv = SellkeTimeIndexedBridgePosterior(
            sim_g.outbreak; kernel = :gamma, L_max = 6, obs_model = :exact,
            time_varying = true, infer_kernel_scale = true, infer_kernel_shape = true,
            λ_ext = 0.005,
        )
        @test posterior_dim(p_g_tv) == length(β_sched) + 2
        q_tv = vcat(log.(β_sched) .+ 0.05, [log(1.5), log(2.2)])
        r_tv = logdensity_and_gradient(p_g_tv, q_tv)
        @test isfinite(r_tv.logp)
        @test maximum(abs.(r_tv.grad .- _ts_fd_grad(p_g_tv, q_tv))) < 1e-6

        # Weibull kernel + multi-cluster time series
        sim_w1 = simulate_time_indexed_outbreak(
            100, 4, fill(2.2, 8); kernel = :weibull, L_max = 6, dt = 1.0,
            kernel_scale = 2.8, kernel_shape = 2.1, λ_ext = 0.002, obs_model = :exact, seed = 12,
        )
        sim_w2 = simulate_time_indexed_outbreak(
            120, 5, fill(2.2, 8); kernel = :weibull, L_max = 6, dt = 1.0,
            kernel_scale = 2.8, kernel_shape = 2.1, λ_ext = 0.002, obs_model = :exact, seed = 13,
        )
        p_w = SellkeTimeIndexedBridgePosterior(
            [sim_w1.outbreak, sim_w2.outbreak]; kernel = :weibull, L_max = 6, obs_model = :exact,
            time_varying = true, infer_kernel_scale = true, infer_kernel_shape = true,
            λ_ext = 0.002,
        )
        q_w = vcat(fill(log(2.0), 8) .+ collect(range(-0.1, 0.1; length = 8)), [log(2.6), log(2.3)])
        r_w = logdensity_and_gradient(p_w, q_w)
        @test isfinite(r_w.logp)
        @test maximum(abs.(r_w.grad .- _ts_fd_grad(p_w, q_w))) < 1e-6

        # Astra Finding 3.2 regression: Weibull tail lag weight exp(-1296) stays finite & exact!
        ob_rare = TimeSeriesOutbreak(1, 1, [0, 0, 0, 0, 0, 0, 1])
        p_rare = SellkeTimeIndexedBridgePosterior(
            ob_rare; kernel = :weibull, L_max = 7,
            infer_kernel_scale = true, infer_kernel_shape = true,
            fixed_kernel_scale = 1.0, fixed_kernel_shape = 4.0,
            prior_log_β = (0.0, 1.0), prior_log_scale = (0.0, 1.0), prior_log_shape = (log(4.0), 1.0),
        )
        q_rare = [0.0, 0.0, log(4.0)]
        r_rare = logdensity_and_gradient(p_rare, q_rare)
        @test isfinite(r_rare.logp)
        @test maximum(abs.(r_rare.grad .- _ts_fd_grad(p_rare, q_rare))) < 1e-5
    end

    @testset "2. SellkeTimeIndexedBridgePosterior — Log-Space HMM Oracle, Stability & Gradients" begin
        # Brute-force exact path sum over all (c1, c2, c3) for S0 = 3, I0 = 1, K = 3, Binomial reporting
        S0 = 3; I0 = 1; N = Float64(S0 + I0)
        y_obs = [1, 0, 1]
        ob = TimeSeriesOutbreak(S0, I0, y_obs; dt = 1.0)
        p_hmm_b = SellkeTimeIndexedBridgePosterior(
            ob; kernel = :single_lag, obs_model = :binomial,
            time_varying = true, infer_rho = true, λ_ext = 0.02,
            prior_log_β = (log(2.0), 1.0), prior_rw_sd = 0.5, prior_rho_beta = (3.0, 2.0),
        )
        q_b = [log(1.8), log(2.4), log(1.5), 0.7]
        βs = exp.(q_b[1:3])
        ρ = 1.0 / (1.0 + exp(-q_b[4]))
        lik_bf = 0.0
        for c1 in 0:S0
            p1 = -expm1(-(0.02 + (βs[1] / N) * I0))
            pr1 = pdf(Binomial(S0, p1), c1) * (y_obs[1] <= c1 ? pdf(Binomial(c1, ρ), y_obs[1]) : 0.0)
            pr1 == 0.0 && continue
            s1 = S0 - c1
            for c2 in 0:s1
                p2 = -expm1(-(0.02 + (βs[2] / N) * c1))
                pr2 = pdf(Binomial(s1, p2), c2) * (y_obs[2] <= c2 ? pdf(Binomial(c2, ρ), y_obs[2]) : 0.0)
                pr2 == 0.0 && continue
                s2 = s1 - c2
                for c3 in 0:s2
                    p3 = -expm1(-(0.02 + (βs[3] / N) * c2))
                    pr3 = pdf(Binomial(s2, p3), c3) * (y_obs[3] <= c3 ? pdf(Binomial(c3, ρ), y_obs[3]) : 0.0)
                    lik_bf += pr1 * pr2 * pr3
                end
            end
        end
        prior_bf = logpdf(Normal(log(2.0), 1.0), q_b[1]) +
                   logpdf(Normal(0.0, 0.5), q_b[2] - q_b[1]) +
                   logpdf(Normal(0.0, 0.5), q_b[3] - q_b[2]) +
                   3.0 * log(ρ) + 2.0 * log(1.0 - ρ) - logbeta(3.0, 2.0)
        lp_bf = prior_bf + log(lik_bf)

        res_b = logdensity_and_gradient(p_hmm_b, q_b)
        @test abs(res_b.logp - lp_bf) < 1e-12
        @test maximum(abs.(res_b.grad .- _ts_fd_grad(p_hmm_b, q_b))) < 1e-6

        # Astra Finding 3.1 regression: S0=200, y=[200] (exact loglik ≈ -1199.79) does not underflow!
        ob_200 = TimeSeriesOutbreak(200, 1, [200])
        p_200 = SellkeTimeIndexedBridgePosterior(
            ob_200; kernel = :single_lag, obs_model = :binomial,
            prior_log_β = (0.0, 1.0), prior_rho_beta = (1.0, 1.0),
        )
        r_200 = logdensity_and_gradient(p_200, [0.0, 0.0])
        expected_ll_200 = 200 * log(-expm1(-1.0 / 201.0)) + 200 * log(0.5)
        expected_pr_200 = logpdf(Normal(0.0, 1.0), 0.0) + 2.0 * log(0.5)
        @test isfinite(r_200.logp)
        @test abs(r_200.logp - (expected_ll_200 + expected_pr_200)) < 1e-9
        @test maximum(abs.(r_200.grad .- _ts_fd_grad(p_200, [0.0, 0.0]))) < 1e-5

        # Astra Finding 3.3 regression: large finite reporting logit (η_ρ = 38.0) keeps hidden path valid!
        ob_hi = TimeSeriesOutbreak(2, 3, [0, 1]) # also tests I0 > S0!
        p_hi = SellkeTimeIndexedBridgePosterior(ob_hi; kernel = :single_lag, obs_model = :binomial)
        r_hi = logdensity_and_gradient(p_hi, [0.0, 38.0])
        @test isfinite(r_hi.logp)
        @test maximum(abs.(r_hi.grad .- _ts_fd_grad(p_hi, [0.0, 38.0]))) < 1e-5

        # Fixed reporting + all observation models + λ_ext ∈ {0, 0.03} + I0 > S0
        for om in (:binomial, :poisson, :negbin), tv in (false, true), lext in (0.0, 0.03), inf_r in (true, false)
            y_t = om === :binomial ? [1, 1, 0, 0] : [2, 1, 0, 1]
            ob_t = TimeSeriesOutbreak(4, 5, y_t; dt = 1.0)
            p_t = SellkeTimeIndexedBridgePosterior(
                ob_t; kernel = :single_lag, obs_model = om,
                time_varying = tv, infer_rho = inf_r, λ_ext = lext,
                obs_bg = 0.1, obs_disp = 6.0,
            )
            q_base = tv ? [log(2.2), log(1.7), log(1.3), log(2.0)] : [log(2.0)]
            q_t = inf_r ? vcat(q_base, [0.5]) : q_base
            r_t = logdensity_and_gradient(p_t, q_t)
            @test isfinite(r_t.logp)
            @test maximum(abs.(r_t.grad .- _ts_fd_grad(p_t, q_t))) < 1e-6
        end
    end

    @testset "3. SellkeSmoothHazardPosterior — Exact Posterior Normalization & Astra Regressions" begin
        # Astra Finding 4.2 exact counterexample: S0=1, I0=1, R1=1, T1=0, T_end=1, β=2 (α=1), Exp(s=1)
        # Exact likelihood is f_Exp(1)(1) * exp(-1) = exp(-2)
        ob_f = RemovalTimeOutbreak(1, [1.0]; founder_indices = [1], founder_infection_times = [0.0], t0 = 0.0, T_end = 1.0)
        p_f = SellkeSmoothHazardPosterior(
            ob_f; family = :exponential, infer_scale = true, infer_shape = false,
            prior_log_β = (log(2.0), 1.0), prior_log_scale = (0.0, 1.0),
        )
        @test posterior_dim(p_f) == 2 # ZERO founder latents!
        rf = logdensity_and_gradient(p_f, [log(2.0), 0.0])
        pr_f = logpdf(Normal(log(2.0), 1.0), log(2.0)) + logpdf(Normal(0.0, 1.0), 0.0)
        @test abs((rf.logp - pr_f) - (-2.0)) < 1e-12
        @test maximum(abs.(rf.grad .- _ts_fd_grad(p_f, [log(2.0), 0.0]))) < 1e-6

        # Astra Finding 4.2 Dirac founder check: D_f = 2 != fixed_scale = 1 is impossible (-Inf)!
        ob_dir_bad = RemovalTimeOutbreak(1, [2.0]; founder_indices = [1], founder_infection_times = [0.0], t0 = 0.0, T_end = 2.0)
        p_dir_bad = SellkeSmoothHazardPosterior(ob_dir_bad; family = :dirac, infer_scale = false, fixed_scale = 1.0)
        @test logdensity_and_gradient(p_dir_bad, [log(2.0)]).logp == -Inf

        # Astra Finding 4.4 counterexample: secondary infected AFTER T_end = 0.5 must return -Inf!
        ob_after = RemovalTimeOutbreak(1, [1.0, 1.75]; founder_indices = [1], founder_infection_times = [0.0], t0 = 0.0, T_end = 0.5)
        p_after = SellkeSmoothHazardPosterior(ob_after; family = :dirac, infer_scale = false, fixed_scale = 1.0, λ_ext = 1.0)
        @test logdensity_and_gradient(p_after, [log(2.0)]).logp == -Inf

        # Astra Finding 4.5 counterexample: founder T1 = -0.5 < t0 = 0, R1 = 0.5, D1 = 1, T_end = 0.5, λ_ext = 1
        # Exact escape probability on [0, 0.5] is exp(-(0.5 + 0.5)) = exp(-1)!
        ob_pre = RemovalTimeOutbreak(1, [0.5]; founder_indices = [1], founder_infection_times = [-0.5], t0 = 0.0, T_end = 0.5)
        p_pre = SellkeSmoothHazardPosterior(
            ob_pre; family = :exponential, infer_scale = false, fixed_scale = 1.0,
            λ_ext = 1.0, prior_log_β = (log(2.0), 1.0),
        )
        r_pre = logdensity_and_gradient(p_pre, [log(2.0)])
        pr_pre = logpdf(Normal(log(2.0), 1.0), log(2.0))
        # Observed founder density f_Exp(1)(1.0) = exp(-1), escape = exp(-1) => total loglik = -2.0
        @test abs((r_pre.logp - pr_pre) - (-2.0)) < 1e-12
        @test maximum(abs.(r_pre.grad .- _ts_fd_grad(p_pre, [log(2.0)]))) < 1e-6

        # Astra Finding 6 regression: simulator preserves T_end = 0.1 strictly (does not extend to 1.0)!
        sim_cut = simulate_smooth_hazard_outbreak(1, 1, 2.0, :dirac, 1.0, 1.0; λ_ext = 1.0, T_end = 0.1, seed = 3)
        @test sim_cut.outbreak.T_end == 0.1
        @test sim_cut.outbreak.founder_infection_times == [0.0]

        # Astra v2 regression checks:
        # 1. Known Dirac founder + infer_scale=true rejected as singular
        @test_throws ArgumentError SellkeSmoothHazardPosterior(ob_dir_bad; family = :dirac, infer_scale = true, fixed_scale = 1.0)
        # 2. Large-origin Dirac founder (t0 = 1e6, D = 0.1) accepts exact rounding, rejects 0.10005 mismatch
        sim_big_t0 = simulate_smooth_hazard_outbreak(1, 1, 0.1, :dirac, 0.1, 1.0; t0 = 1e6, T_end = 1e6 + 1.0, seed = 9)
        @test isfinite(logdensity_and_gradient(SellkeSmoothHazardPosterior(sim_big_t0.outbreak; family = :dirac, infer_scale = false, fixed_scale = 0.1), [log(0.1)]).logp)
        ob_big_bad = RemovalTimeOutbreak(1, [1e6 + 0.10005]; t0 = 1e6, T_end = 1e6 + 1.0, founder_infection_times = [1e6])
        @test logdensity_and_gradient(SellkeSmoothHazardPosterior(ob_big_bad; family = :dirac, infer_scale = false, fixed_scale = 0.1), [0.0]).logp == -Inf
        # 3. Exact boundary R = T_end + D (1.6 == 0.6 + 1.0) not falsely rejected by 1.6 - 1.0 > 0.6
        ob_bnd = RemovalTimeOutbreak(1, [1.0, 1.6]; T_end = 0.6)
        @test isfinite(logdensity_and_gradient(SellkeSmoothHazardPosterior(ob_bnd; family = :dirac, infer_scale = false, fixed_scale = 1.0, λ_ext = 0.4), [0.0]).logp)
        # 4. Discrete simulator rejects invalid kernel_shape <= 0
        @test_throws ArgumentError simulate_time_indexed_outbreak(5, 1, [1.0]; kernel = :weibull, kernel_shape = 0.0, L_max = 2)

        # Full-posterior numerical normalization check calling `logdensity_and_gradient` directly!
        # S0 = 1, I0 = 1, fixed founder T1 = -0.25, R1 = 0.75 (D1 = 1.0), t0 = 0.0, T_end = 0.6,
        # β = 2.0 (α = 1.0), λ_ext = 0.4, Dirac secondary duration D2 = 1.0 => R2 = T2 + 1.0 ∈ (1.0, 1.6].
        # Total probability P(esc) + ∫_{0}^{0.6} p(T2 | R1) dT2 must equal 1.000000!
        pr0 = logpdf(Normal(log(2.0), 1.0), log(2.0))
        ob_esc0 = RemovalTimeOutbreak(1, [0.75]; founder_indices = [1], founder_infection_times = [-0.25], t0 = 0.0, T_end = 0.6)
        p_esc0 = SellkeSmoothHazardPosterior(ob_esc0; family = :dirac, infer_scale = false, fixed_scale = 1.0, λ_ext = 0.4, prior_log_β = (log(2.0), 1.0))
        prob_esc = exp(logdensity_and_gradient(p_esc0, [log(2.0)]).logp - pr0)
        ts_grid = range(1e-9, 0.6 - 1e-9; length = 1001)
        dt_grid = step(ts_grid)
        vals_sec = Float64[]
        for t2 in ts_grid
            ob_s = RemovalTimeOutbreak(1, [0.75, t2 + 1.0]; founder_indices = [1], founder_infection_times = [-0.25], t0 = 0.0, T_end = 0.6)
            p_s = SellkeSmoothHazardPosterior(ob_s; family = :dirac, infer_scale = false, fixed_scale = 1.0, λ_ext = 0.4, prior_log_β = (log(2.0), 1.0))
            push!(vals_sec, exp(logdensity_and_gradient(p_s, [log(2.0)]).logp - pr0))
        end
        prob_sec = (0.5 * vals_sec[1] + sum(vals_sec[2:end-1]) + 0.5 * vals_sec[end]) * dt_grid
        @test abs((prob_esc + prob_sec) - 1.0) < 1e-6

        # Full-posterior gradient check with GUARANTEED nonzero escapees + truncated shedding + 2 founders!
        sim_esc = simulate_smooth_hazard_outbreak(12, 2, 0.55, :weibull, 4.0, 2.5; λ_ext = 0.02, T_end = 3.5, seed = 51)
        ob_esc = sim_esc.outbreak
        n_sec_esc = length(ob_esc.removal_times) - 2
        @test 1 <= n_sec_esc < 12 # strictly nonzero secondary cases AND strictly nonzero escapees!
        @test maximum(ob_esc.removal_times) > ob_esc.T_end # truncated shedding at T_end exercised!

        for fam in (:weibull, :gamma, :exponential)
            sc_f = fam === :gamma ? 1.5 : 4.0
            sh_f = 2.4
            dist_f = fam === :weibull ? Weibull(sh_f, sc_f) : fam === :gamma ? Gamma(sh_f, sc_f) : Exponential(sc_f)
            z_sec = [quantile(Normal(), clamp(cdf(dist_f, d), 1e-4, 1 - 1e-4)) for d in sim_esc.durations[3:end]]
            p_e = SellkeSmoothHazardPosterior(
                ob_esc; family = fam, infer_scale = true,
                infer_shape = (fam in (:weibull, :gamma)),
                fixed_scale = sc_f, fixed_shape = sh_f, λ_ext = 0.02,
            )
            @test posterior_dim(p_e) == (fam in (:weibull, :gamma) ? 3 : 2) + n_sec_esc
            q_g = fam in (:weibull, :gamma) ? [log(0.50), log(sc_f), log(sh_f)] : [log(0.50), log(sc_f)]
            q_e = vcat(q_g, z_sec)
            r_e = logdensity_and_gradient(p_e, q_e)
            @test isfinite(r_e.logp)
            @test maximum(abs.(r_e.grad .- _ts_fd_grad(p_e, q_e))) < 1e-6
        end
    end

    @testset "4. End-to-End Matched-Model NUTS Posterior Recovery & Vehtari R̂" begin
        # 4A. Time-varying β_1..β_8 rebound wave with exact daily incidence + Gamma kernel
        β_true = [2.8, 2.6, 1.8, 1.1, 1.0, 1.5, 2.4, 2.7]
        sim_wave = simulate_time_indexed_outbreak(
            400, 15, β_true; kernel = :gamma, L_max = 5, dt = 1.0,
            kernel_scale = 1.2, kernel_shape = 2.5, obs_model = :exact, seed = 77,
        )
        p_wave = SellkeTimeIndexedBridgePosterior(
            sim_wave.outbreak; kernel = :gamma, L_max = 5, obs_model = :exact,
            time_varying = true, infer_kernel_scale = false, infer_kernel_shape = false,
            fixed_kernel_scale = 1.2, fixed_kernel_shape = 2.5, prior_rw_sd = 0.4,
        )
        r1 = sellke_nuts(p_wave, fill(log(2.0), 8); n_samples = 250, n_warmup = 150, max_tree_depth = 5, seed = 101)
        r2 = sellke_nuts(p_wave, fill(log(1.5), 8); n_samples = 250, n_warmup = 150, max_tree_depth = 5, seed = 102)
        max_rh = maximum(vehtari_rhat([view(r1.samples, :, d), view(r2.samples, :, d)]).rhat for d in 1:8)
        @test max_rh < 1.05
        m_β = [mean(exp.(view(r1.samples, :, d))) for d in 1:8]
        @test mean(m_β[4:5]) < mean([m_β[1], m_β[8]])

        # 4B. Multi-cluster imperfectly reported generation chains (exact log-space HMM bridge)
        hmm_obs = [simulate_time_indexed_outbreak(
            10, 1, fill(2.4, 5); kernel = :single_lag, obs_model = :binomial, ρ = 0.75, seed = 200 + c
        ).outbreak for c in 1:10]
        p_hmm = SellkeTimeIndexedBridgePosterior(
            hmm_obs; kernel = :single_lag, obs_model = :binomial,
            time_varying = false, infer_rho = true,
            prior_log_β = (log(2.0), 1.0), prior_rho_beta = (3.0, 2.0),
        )
        rh1 = sellke_nuts(p_hmm, [log(2.0), 0.5]; n_samples = 250, n_warmup = 150, seed = 201)
        rh2 = sellke_nuts(p_hmm, [log(3.0), 1.2]; n_samples = 250, n_warmup = 150, seed = 202)
        @test vehtari_rhat([view(rh1.samples, :, 1), view(rh2.samples, :, 1)]).rhat < 1.05
        @test vehtari_rhat([view(rh1.samples, :, 2), view(rh2.samples, :, 2)]).rhat < 1.05
        β_hat = mean(exp.(view(rh1.samples, :, 1)))
        ρ_hat = mean(1.0 ./ (1.0 .+ exp.(-view(rh1.samples, :, 2))))
        @test 1.2 < β_hat < 4.5
        @test 0.45 < ρ_hat < 0.95

        # 4C. Exactly matched continuous-time removal-time NUTS recovery (λ_ext = 0.005 in BOTH simulator & posterior!)
        sims_sh = [simulate_smooth_hazard_outbreak(
            8, 1, 0.75, :weibull, 4.0, 3.0; λ_ext = 0.005, t0 = 0.0, T_end = 25.0, seed = 300 + c
        ) for c in 1:8]
        sh_obs = [s.outbreak for s in sims_sh]
        @test any(ob -> (length(ob.removal_times) - 1) < ob.S0, sh_obs)
        p_sh_m = SellkeSmoothHazardPosterior(
            sh_obs; family = :weibull, infer_scale = true, infer_shape = false,
            fixed_shape = 3.0, λ_ext = 0.005,
            prior_log_β = (log(0.75), 0.8), prior_log_scale = (log(4.0), 0.5),
        )
        D_sh = posterior_dim(p_sh_m)
        # Initialize secondary latents strictly inside causal support (T_j ∈ (0, T_end])
        z_init = Float64[]
        for s in sims_sh
            for d in s.durations[2:end]
                push!(z_init, quantile(Normal(), clamp(cdf(Weibull(3.0, 4.0), d), 1e-3, 1 - 1e-3)))
            end
        end
        @test length(z_init) == D_sh - 2
        rs1 = sellke_nuts(p_sh_m, vcat([log(0.65), log(3.8)], z_init .* 0.95);
                          n_samples = 200, n_warmup = 150, max_tree_depth = 5, seed = 301)
        rs2 = sellke_nuts(p_sh_m, vcat([log(0.95), log(4.3)], z_init .* 0.90);
                          n_samples = 200, n_warmup = 150, max_tree_depth = 5, seed = 302)
        @test vehtari_rhat([view(rs1.samples, :, 1), view(rs2.samples, :, 1)]).rhat < 1.06
        @test vehtari_rhat([view(rs1.samples, :, 2), view(rs2.samples, :, 2)]).rhat < 1.06
        β_sh_hat = mean(exp.(view(rs1.samples, :, 1)))
        sc_sh_hat = mean(exp.(view(rs1.samples, :, 2)))
        @test 0.45 < β_sh_hat < 1.25
        @test 3.0 < sc_sh_hat < 5.2
    end
end
