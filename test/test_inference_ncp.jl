using Test
using Catalyst
using Distributions
using Random
using SciMLBase
using Statistics
using Sellke

@testset "Pillar 2: Non-Centered Sellke Bayesian Inference (NCP-ESS & NCP-SMC)" begin
    sir = @reaction_network begin
        β / (S + I + R), S + I --> 2I
        γ, I --> R
    end
    prob = SellkeProblem(sir, [:S => 180, :I => 20, :R => 0], (0.0, 50.0),
                         [:β => 0.40, :γ => 0.16])

    # 1. GaussianSellkeNoise probability integral transform & solver compatibility
    dims = gaussian_noise_dim(prob)
    @test dims.n_thresh == 180
    @test dims.n_agents == 200
    @test dims.n_dwell >= 200
    rng = Random.Xoshiro(123)
    z = randn(rng, dims.total_dim)
    gn = GaussianSellkeNoise(z, dims.n_thresh, dims.n_dwell)
    u_draws = [draw_uniform(gn, LANE_Q_ORD, 1, 0, k) for k in 1:dims.n_thresh]
    @test all(0.0 < u < 1.0 for u in u_draws)
    @test isapprox(mean(u_draws), 0.5; atol = 0.1)

    sol_g1 = solve(prob, SellkeOrderStat(); noise = gn)
    sol_g2 = solve(prob, SellkeOrderStat(); noise = gn)
    @test sol_g1.t == sol_g2.t && sol_g1.u == sol_g2.u

    # 2. Generate synthetic partially observed Poisson surveillance incidence data
    obs_times = collect(0.0:5.0:45.0)
    obs_model = PoissonReporting(0.6; background = 0.05)
    sol_true = solve(prob, SellkeOrderStat(); seed = 77)
    y_obs = observe(obs_model, sol_true; times = obs_times, mode = :incidence,
                    rng = Random.Xoshiro(88))

    # 3. Non-centered Elliptical Slice Sampling recovers true β = 0.40 (accepts observe() NamedTuple directly!)
    res_ess = ncp_elliptical_slice(prob,
                                   [:β => Uniform(0.15, 0.85)],
                                   obs_model, y_obs;
                                   n_samples = 120, burnin = 60, seed = 11)
    @test res_ess isa NCPInferenceResult
    @test res_ess.method === :ncp_ess
    @test size(res_ess.samples) == (120, 1)
    @test 0.20 < res_ess.param_means[:β] < 0.65
    @test res_ess.param_ci95[:β][1] <= res_ess.param_means[:β] <= res_ess.param_ci95[:β][2]
    @test res_ess.accept_rate > 0.05
    @test res_ess.mean_ess_evals >= 1.0
    @test res_ess.ess_per_param[:β] >= 1.0
    io = IOBuffer(); show(io, res_ess)
    @test occursin("NCPInferenceResult", String(take!(io)))

    # 4. Adaptively tempered NCP-SMC on partially observed delayed Gamma-SIR
    sir_gam = @sellke_network begin
        β / (S + I + R), S + I --> 2I
        (~ Gamma(3.0, 1.0 / (3.0 * γ))), I --> R
    end
    prob_gam = SellkeProblem(sir_gam, [:S => 180, :I => 20, :R => 0], (0.0, 50.0),
                             [:β => 0.42, :γ => 0.16])
    sol_gam = solve(prob_gam, SellkeOrderStat(); seed = 55)
    obs_del = DelayedReporting(NegativeBinomialReporting(0.65, 8.0; background = 0.05), [0.7, 0.3])
    y_del = observe(obs_del, sol_gam; times = obs_times, mode = :incidence,
                    rng = Random.Xoshiro(66))

    res_smc = ncp_smc(prob_gam,
                      [:β => Uniform(0.15, 0.85)],
                      obs_del, y_del.counts, obs_times;
                      n_particles = 48, ess_target = 0.5, n_rejuv = 1, seed = 9)
    @test res_smc.method === :ncp_smc
    @test size(res_smc.samples) == (48, 1)
    @test isfinite(res_smc.log_evidence) && res_smc.log_evidence < 0.0
    @test res_smc.temperatures[1] == 0.0 && res_smc.temperatures[end] == 1.0
    @test 0.20 < res_smc.param_means[:β] < 0.70

    # 5. Custom loglik_fn interface (joint prevalence + final size)
    custom_ll = sol -> begin
        z_sim = 180 - sol[:S][end]
        z_true = 180 - sol_true[:S][end]
        return -0.5 * ((z_sim - z_true) / 10.0)^2
    end
    res_cust = ncp_elliptical_slice(prob, [:β => Gamma(4.0, 0.1)], custom_ll;
                                    n_samples = 60, burnin = 30, seed = 3)
    @test res_cust.param_means[:β] > 0.15 && res_cust.param_means[:β] < 0.80
end
