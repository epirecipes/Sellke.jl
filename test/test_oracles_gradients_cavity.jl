using Test
using Catalyst
using Distributions
using LinearAlgebra
using Random
using SciMLBase
using Statistics
using Sellke

@testset "Oracles, Differentiable Sellke, Cavity, Split-Coupling & ASIS" begin
    @testset "ExactCTMCOracle & Block-Exponential Sensitivities" begin
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(sir, [:S => 7, :I => 1, :R => 0], (0.0, 6.0),
                             [:β => 0.6, :γ => 0.25, :N => 8.0])
        orc = build_ctmc_oracle(prob; params = [:β, :γ])

        # Number of reachable states for SIR(7, 1, 0): (7+1)*(7+2)/2 + ... = 8*9/2 - 1 = 35? Check row sums & nonnegativity
        n_st = length(orc.states)
        @test n_st > 10
        @test maximum(abs.(sum(orc.Q; dims = 2))) < 1e-12
        @test maximum(abs.(sum(orc.dQ[:β]; dims = 2))) < 1e-11
        @test maximum(abs.(sum(orc.dQ[:γ]; dims = 2))) < 1e-11

        # Transient PMF: :expm vs :uniformization exact agreement
        p_expm = ctmc_transient(orc, 4.0; method = :expm)
        p_unif = ctmc_transient(orc, 4.0; method = :uniformization)
        @test isapprox(sum(p_expm), 1.0; atol = 1e-12)
        @test maximum(abs.(p_expm .- p_unif)) < 1e-11

        # Exact absorption PMF vs Ball (1986) BigFloat oracle
        abs_res = ctmc_absorption(orc; param = :β)
        @test isapprox(sum(abs_res.probs), 1.0; atol = 1e-12)
        @test isapprox(sum(abs_res.dprobs), 0.0; atol = 1e-10)
        pz_ball = ball_final_size_exact(7, 1, 0.6, 8.0, Exponential(1 / 0.25))
        @test isapprox(sum(pz_ball), 1.0; atol = 1e-12)
        for (k, st) in enumerate(abs_res.absorbing_states)
            z = 7 - st[1]
            @test isapprox(abs_res.probs[k], pz_ball[z + 1]; atol = 1e-11)
        end

        # Non-Markovian Ball (1986) oracles: Gamma & Dirac sum to 1
        @test isapprox(sum(ball_final_size_exact(10, 1, 0.5, 11.0, Gamma(4.0, 1.0))), 1.0; atol = 1e-12)
        @test isapprox(sum(ball_final_size_exact(10, 1, 0.5, 11.0, Dirac(4.0))), 1.0; atol = 1e-12)

        # Block-exponential sensitivity matches direct central FD of ctmc_transient
        f_sec = st -> Float64(7 - st[1])
        sens_β = ctmc_sensitivity(orc, 5.0, :β; f = f_sec)
        sens_γ = ctmc_sensitivity(orc, 5.0, :γ; f = f_sec)
        eps = 1e-6
        orc_hi = build_ctmc_oracle(remake(prob; p = [:β => 0.6 + eps, :γ => 0.25, :N => 8.0]); params = Symbol[])
        orc_lo = build_ctmc_oracle(remake(prob; p = [:β => 0.6 - eps, :γ => 0.25, :N => 8.0]); params = Symbol[])
        e_hi = sum(ctmc_transient(orc_hi, 5.0)[i] * f_sec(orc_hi.states[i]) for i in eachindex(orc_hi.states))
        e_lo = sum(ctmc_transient(orc_lo, 5.0)[i] * f_sec(orc_lo.states[i]) for i in eachindex(orc_lo.states))
        @test isapprox(sens_β.gradient, (e_hi - e_lo) / (2 * eps); rtol = 1e-6)
        @test sens_β.gradient > 0.0
        @test sens_γ.gradient < 0.0
    end

    @testset "Local Event Sensitivities & Hybrid Saltation Oracle" begin
        # Experiment C hybrid saltation sensitivity vs central finite differences
        a, b, β, η, c, d, Q, y0, T = 0.4, -0.3, 0.5, 0.8, 0.7, 0.25, 0.9, 0.1, 3.0
        hs = hybrid_saltation_sensitivity(a, b, β, η, c, d, Q; y0 = y0, T = T)
        @test hs.crossed
        eps = 1e-6
        @test isapprox(hs.dt_star_dβ,
            (hybrid_saltation_sensitivity(a, b, β + eps, η, c, d, Q; y0 = y0, T = T).t_star -
             hybrid_saltation_sensitivity(a, b, β - eps, η, c, d, Q; y0 = y0, T = T).t_star) / (2eps); rtol = 1e-6)
        @test isapprox(hs.dt_star_dη,
            (hybrid_saltation_sensitivity(a, b, β, η + eps, c, d, Q; y0 = y0, T = T).t_star -
             hybrid_saltation_sensitivity(a, b, β, η - eps, c, d, Q; y0 = y0, T = T).t_star) / (2eps); rtol = 1e-6)
        @test isapprox(hs.dyT_dβ,
            (hybrid_saltation_sensitivity(a, b, β + eps, η, c, d, Q; y0 = y0, T = T).y_T -
             hybrid_saltation_sensitivity(a, b, β - eps, η, c, d, Q; y0 = y0, T = T).y_T) / (2eps); rtol = 1e-6)
        @test isapprox(hs.dyT_dη,
            (hybrid_saltation_sensitivity(a, b, β, η + eps, c, d, Q; y0 = y0, T = T).y_T -
             hybrid_saltation_sensitivity(a, b, β, η - eps, c, d, Q; y0 = y0, T = T).y_T) / (2eps); rtol = 1e-6)
        @test isapprox(hs.dyT_dc,
            (hybrid_saltation_sensitivity(a, b, β, η, c + eps, d, Q; y0 = y0, T = T).y_T -
             hybrid_saltation_sensitivity(a, b, β, η, c - eps, d, Q; y0 = y0, T = T).y_T) / (2eps); rtol = 1e-6)
        @test isapprox(hs.dyT_dd,
            (hybrid_saltation_sensitivity(a, b, β, η, c, d + eps, Q; y0 = y0, T = T).y_T -
             hybrid_saltation_sensitivity(a, b, β, η, c, d - eps, Q; y0 = y0, T = T).y_T) / (2eps); rtol = 1e-6)

        # Local event sensitivities on SIR: stable trace has naive_count_deriv == 0.0 while event times differentiate smoothly!
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(sir, [:S => 15, :I => 2, :R => 0], (0.0, 20.0),
                             [:β => 0.5, :γ => 0.2, :N => 17.0])
        # Find a stable trace with >= 2 events
        ev_res = nothing
        for r in 1:20
            cand = local_event_sensitivities(prob, :β; noise = SellkeNoise(77, r))
            if cand.is_stable && length(cand.event_times) >= 2
                ev_res = cand
                break
            end
        end
        @test ev_res !== nothing
        @test ev_res.is_stable
        @test ev_res.naive_count_deriv == 0.0
        @test any(d -> abs(d) > 1e-6, ev_res.event_time_derivs)
    end

    @testset "Unbiased Stochastic Gradients vs Exact CTMC Oracle" begin
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(sir, [:S => 9, :I => 1, :R => 0], (0.0, 6.0),
                             [:β => 0.55, :γ => 0.25, :N => 10.0])
        orc = build_ctmc_oracle(prob; params = [:β, :γ])
        f_state = u -> Float64(9 - u[1])
        f_sol   = sol -> Float64(9 - sol.u[end][1])
        exact_β = ctmc_sensitivity(orc, 6.0, :β; f = f_state)

        g_score = score_function_gradient(prob, :β, f_sol; n_replicates = 4000, seed = 101)
        g_fd_s  = coupled_fd_gradient(prob, :β, f_sol; h = 1e-2, coupling = :sellke, n_replicates = 3000, seed = 102)
        g_fd_sp = coupled_fd_gradient(prob, :β, f_state; h = 1e-2, coupling = :split, n_replicates = 3000, seed = 103)
        g_aux   = auxiliary_path_gradient(prob, :β, f_state; n_replicates = 3000, seed = 104)

        @test abs(g_score.gradient - exact_β.gradient) < 3.5 * g_score.se
        @test abs(g_fd_s.gradient  - exact_β.gradient) < 3.5 * g_fd_s.se + 0.05
        @test abs(g_fd_sp.gradient - exact_β.gradient) < 3.5 * g_fd_sp.se + 0.05
        @test abs(g_aux.gradient   - exact_β.gradient) < 3.5 * g_aux.se
    end

    @testset "Exact Network SIR Cavity Identity, Cavity Gradients & Message Passing" begin
        # 5-node tree: 1-2, 1-3, 2-4, 2-5
        W_tree = zeros(Float64, 5, 5)
        for (u, v, w) in [(1, 2, 0.45), (1, 3, 0.35), (2, 4, 0.40), (2, 5, 0.30)]
            W_tree[u, v] = w
            W_tree[v, u] = w
        end
        γ_tree = fill(0.30, 5)
        T_net = 4.0

        orc_tree = build_network_sir_ctmc_oracle(W_tree, γ_tree, [1])
        f_sec_net = st -> Float64(count(i -> st[i] != 0, 2:5))
        ex_tree_β = ctmc_sensitivity(orc_tree, T_net, :β_scale; f = f_sec_net)
        ex_tree_γ = ctmc_sensitivity(orc_tree, T_net, :γ_scale; f = f_sec_net)

        # 1. Message passing is EXACT on trees!
        mp_tree = network_sir_message_passing(W_tree, γ_tree, [1], (0.0, T_net); dt = 0.01)
        @test isapprox(mp_tree.expected_infected[end], ex_tree_β.expectation; atol = 1e-4)

        # 2. Exact pathwise cavity identity (100% match) & Rao-Blackwell variance reduction
        cav_tree = network_sir_cavity_exact(W_tree, γ_tree, [1], T_net; n_replicates = 600, seed = 21)
        @test cav_tree.pathwise_identity_matches == cav_tree.pathwise_identity_total
        @test abs(cav_tree.expected_infected_cavity - ex_tree_β.expectation) < 3.5 * cav_tree.se_cavity
        @test cav_tree.se_cavity < cav_tree.se_indicator

        # 3. Randomized & all-agent cavity gradients match exact CTMC oracle
        cg_β = randomized_cavity_gradient(W_tree, γ_tree, [1], T_net;
                                          param = :β_scale, n_replicates = 1500, k_cavity = 4, seed = 22)
        cg_r = randomized_cavity_gradient(W_tree, γ_tree, [1], T_net;
                                          param = :β_scale, n_replicates = 2500, k_cavity = 1, seed = 23)
        cg_γ = randomized_cavity_gradient(W_tree, γ_tree, [1], T_net;
                                          param = :γ_scale, n_replicates = 1500, k_cavity = 4, seed = 24)
        @test abs(cg_β.gradient - ex_tree_β.gradient) < 3.5 * cg_β.se
        @test abs(cg_r.gradient - ex_tree_β.gradient) < 3.5 * cg_r.se
        @test abs(cg_γ.gradient - ex_tree_γ.gradient) < 3.5 * cg_γ.se

        # 4. Loopy triangle graph: message passing is an UPPER BOUND while cavity remains EXACT!
        W_tri = [0.0 0.6 0.6; 0.6 0.0 0.6; 0.6 0.6 0.0]
        γ_tri = fill(0.35, 3)
        orc_tri = build_network_sir_ctmc_oracle(W_tri, γ_tri, [1])
        ex_tri = ctmc_sensitivity(orc_tri, 4.0, :β_scale; f = st -> Float64(count(i -> st[i] != 0, 2:3)))
        mp_tri = network_sir_message_passing(W_tri, γ_tri, [1], (0.0, 4.0); dt = 0.01)
        cav_tri = network_sir_cavity_exact(W_tri, γ_tri, [1], 4.0; n_replicates = 1000, seed = 25)
        @test cav_tri.pathwise_identity_matches == cav_tri.pathwise_identity_total
        @test abs(cav_tri.expected_infected_cavity - ex_tri.expectation) < 3.5 * cav_tri.se_cavity
        @test mp_tri.expected_infected[end] > ex_tri.expectation + 0.005  # strict loop upper bound
    end

    @testset "Split-Coupled CTMC & Multi-Coupling Comparison" begin
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        p0 = SellkeProblem(sir, [:S => 50, :I => 3, :R => 0], (0.0, 30.0), [:β => 0.45, :γ => 0.20, :N => 53.0])
        p1 = SellkeProblem(sir, [:S => 50, :I => 3, :R => 0], (0.0, 30.0), [:β => 0.35, :γ => 0.20, :N => 53.0])

        sc_same = simulate_split_coupled(p0, p0; seed = 1, replicate = 1, save_path = true)
        @test sc_same.u_base == sc_same.u_alt
        @test sc_same.n_base_only_events == 0 && sc_same.n_alt_only_events == 0
        @test isinf(sc_same.first_divergence_time)

        rows = compare_couplings(p0, p1, u -> Float64(50 - u[1]); n_replicates = 250, seed = 11)
        @test length(rows) == 4
        by_name = Dict(r.coupling => r for r in rows)
        @test by_name[:order_stat].vrf > 2.0
        @test by_name[:split].vrf > 1.5
        @test abs(by_name[:order_stat].diff_mean - by_name[:split].diff_mean) <
              3.5 * hypot(by_name[:order_stat].diff_se, by_name[:split].diff_se)
    end

    @testset "Centered DA-MCMC & ASIS Interweaving vs NCP-ESS" begin
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(sir, [:S => 80, :I => 8, :R => 0], (0.0, 35.0),
                             [:β => 0.42, :γ => 0.18, :N => 88.0])

        # 1. Verify exact inverse-Sellke threshold reconstruction reproduces event times to < 1e-10
        dims = gaussian_noise_dim(prob)
        z1 = randn(Random.Xoshiro(11), dims.total_dim)
        gn1 = GaussianSellkeNoise(z1, dims.n_thresh, dims.n_dwell; fallback = SellkeNoise(1, 1))
        sol1 = solve(prob, SellkeOrderStat(); noise = gn1, save_events = true)
        prob2 = remake(prob; p = [:β => 0.55, :γ => 0.18, :N => 88.0])
        z2 = copy(z1)
        Sellke._reconstruct_orderstat_thresholds!(z2, dims.n_thresh, dims.n_dwell, prob2, sol1, Random.Xoshiro(12))
        gn2 = GaussianSellkeNoise(z2, dims.n_thresh, dims.n_dwell; fallback = SellkeNoise(1, 1))
        sol2 = solve(prob2, SellkeOrderStat(); noise = gn2, save_events = true)
        @test length(sol1.t) == length(sol2.t)
        @test maximum(abs.(sol1.t .- sol2.t)) < 1e-10

        # 2. Verify NCP-ESS, Centered DA-MCMC, and ASIS all match the SMC posterior mean
        obs_times = collect(0.0:5.0:35.0)
        obs_model = PoissonReporting(0.8; background = 0.05)
        sol_true = solve(prob, SellkeOrderStat(); seed = 31)
        y_obs = observe(obs_model, sol_true; times = obs_times, mode = :incidence,
                        rng = Random.Xoshiro(32))

        priors = [:β => Uniform(0.15, 0.85)]
        res_smc  = ncp_smc(prob, priors, obs_model, y_obs; n_particles = 64, seed = 5)
        res_ncp  = ncp_elliptical_slice(prob, priors, obs_model, y_obs; n_samples = 300, burnin = 100, seed = 5)
        res_cen  = centered_da_mcmc(prob, priors, obs_model, y_obs; n_samples = 300, burnin = 100, seed = 5)
        res_asis = asis_sellke_mcmc(prob, priors, obs_model, y_obs; n_samples = 300, burnin = 100, seed = 5)

        ref_mean = res_smc.param_means[:β]
        @test abs(res_ncp.param_means[:β]  - ref_mean) < 0.08
        @test abs(res_cen.param_means[:β]  - ref_mean) < 0.08
        @test abs(res_asis.param_means[:β] - ref_mean) < 0.08
        @test isfinite(res_cen.ess_per_param[:β]) && res_cen.ess_per_param[:β] >= 1.0
        @test isfinite(res_asis.ess_per_param[:β]) && res_asis.ess_per_param[:β] >= 1.0
    end
end
