using Test
using Sellke
using Catalyst
using Distributions
using LinearAlgebra
using Random
using SciMLBase
using Statistics

@testset "S4: Action-Indexed Discrete Oracles, Reward Moments & Model Moments (ADR-012)" begin
    @testset "ActionIndexedDiscreteOracle & compose_epoch_kernel" begin
        S0, I0, N, dt = 4, 1, 5, 1.0
        β0, γ0 = 0.7, 0.25
        actions = [
            :baseline => (β = β0,        γ = γ0),
            :moderate => (β = 0.5 * β0,  γ = γ0),
            :lockdown => (β = 0.2 * β0,  γ = γ0),
            :isolate  => (β = 0.5 * β0,  γ = 2.0 * γ0),
        ]
        ao = build_action_indexed_sir_oracle(S0, I0, actions; N = N, dt = dt)
        @test length(ao) == 4
        @test keys(ao) == [:baseline, :moderate, :lockdown, :isolate]
        @test haskey(ao, :lockdown)
        @test !haskey(ao, :nonexistent)
        @test_throws KeyError ao[:nonexistent]
        @test_throws ArgumentError build_action_indexed_sir_oracle(S0, I0, Pair{Symbol, Any}[]; N = N)
        @test_throws ArgumentError build_action_indexed_sir_oracle(S0, I0, [:a => (0.5, 0.2), :a => (0.3, 0.2)]; N = N)

        # Common state ordering across every action
        for a in keys(ao)
            @test ao[a].states == ao.states
            @test ao[a].state_index == ao.state_index
            @test ao[a].initial_index == ao.initial_index
            @test maximum(abs.(sum(ao[a].P; dims = 2) .- 1.0)) < 1e-13
        end

        # Empty schedule -> identity matrix & zero derivatives
        id_ep = compose_epoch_kernel(ao, Symbol[])
        @test id_ep.dt == 0.0
        @test id_ep.P == Matrix{Float64}(I, length(ao.states), length(ao.states))
        @test all(iszero, id_ep.dP[:β])
        @test all(iszero, id_ep.dP[:γ])

        # Chronological multi-day composition & non-commutativity
        sched = [:baseline, :moderate, :lockdown]
        wβ = [1.0, 0.5, 0.2]
        wγ = [1.0, 1.0, 1.0]
        ep = compose_epoch_kernel(ao, sched; dβ_weights = wβ, dγ_weights = wγ)
        @test ep.dt ≈ 3.0
        @test ep.P ≈ ao[:baseline].P * ao[:moderate].P * ao[:lockdown].P atol = 1e-13
        @test maximum(abs.(sum(ep.P; dims = 2) .- 1.0)) < 1e-13
        @test maximum(abs.(sum(ep.dP[:β]; dims = 2))) < 1e-13
        @test maximum(abs.(sum(ep.dP[:γ]; dims = 2))) < 1e-13

        ep_rev = compose_epoch_kernel(ao, reverse(sched))
        @test maximum(abs.(ep.P .- ep_rev.P)) > 1e-4

        # Finite-difference verification of chain-rule epoch derivatives w.r.t. shared (β0, γ0)
        h = 1e-6
        ao_bp = build_action_indexed_sir_oracle(S0, I0,
            [:baseline => (β0 + h, γ0), :moderate => (0.5 * (β0 + h), γ0), :lockdown => (0.2 * (β0 + h), γ0)]; N = N, dt = dt)
        ao_bm = build_action_indexed_sir_oracle(S0, I0,
            [:baseline => (β0 - h, γ0), :moderate => (0.5 * (β0 - h), γ0), :lockdown => (0.2 * (β0 - h), γ0)]; N = N, dt = dt)
        fd_β = (compose_epoch_kernel(ao_bp, sched).P .- compose_epoch_kernel(ao_bm, sched).P) ./ (2h)
        @test maximum(abs.(ep.dP[:β] .- fd_β)) < 1e-7

        ao_gp = build_action_indexed_sir_oracle(S0, I0,
            [:baseline => (β0, γ0 + h), :moderate => (0.5 * β0, γ0 + h), :lockdown => (0.2 * β0, γ0 + h)]; N = N, dt = dt)
        ao_gm = build_action_indexed_sir_oracle(S0, I0,
            [:baseline => (β0, γ0 - h), :moderate => (0.5 * β0, γ0 - h), :lockdown => (0.2 * β0, γ0 - h)]; N = N, dt = dt)
        fd_γ = (compose_epoch_kernel(ao_gp, sched).P .- compose_epoch_kernel(ao_gm, sched).P) ./ (2h)
        @test maximum(abs.(ep.dP[:γ] .- fd_γ)) < 1e-7
    end

    @testset "AugmentedDiscreteOracle (:step and :epoch incidence kernels)" begin
        S0, I0, N, β, γ, dt = 4, 1, 5, 0.8, 0.3, 1.0
        base = build_discrete_sir_oracle(S0, I0, β, γ; N = N, dt = dt)
        aug_step = build_incidence_augmented_sir_oracle(S0, I0, β, γ; N = N, dt = dt, mode = :step)
        aug_ep = build_incidence_augmented_sir_oracle(S0, I0, β, γ; N = N, dt = dt, mode = :epoch)

        @test maximum(abs.(sum(aug_step.P; dims = 2) .- 1.0)) < 1e-13
        @test maximum(abs.(sum(aug_ep.P; dims = 2) .- 1.0)) < 1e-13
        @test maximum(abs.(sum(aug_step.dP[:β]; dims = 2))) < 1e-13
        @test maximum(abs.(sum(aug_ep.dP[:γ]; dims = 2))) < 1e-13

        # Marginalizing augmented state distribution onto (S, I, R) matches ExactDiscreteOracle exactly
        for K in (1, 2, 4)
            p_base = discrete_oracle_propagate(base, K)
            p_st = discrete_augmented_propagate(aug_step, K; param = :β, f = st -> Float64(st[4]))
            p_ep = discrete_augmented_propagate(aug_ep, K; param = :β, f = st -> Float64(st[4]))
            @test p_st.state_pmf ≈ p_base.pmf atol = 1e-13
            @test p_ep.state_pmf ≈ p_base.pmf atol = 1e-13
            @test sum(p_st.incidence_pmf) ≈ 1.0 atol = 1e-13
            @test sum(p_ep.incidence_pmf) ≈ 1.0 atol = 1e-13
            # For :epoch without reset from t=0, C_K == S0 - S_K
            exp_tot_cases = discrete_oracle_propagate(base, K; param = :β, f = st -> Float64(S0 - st[1]))
            @test p_ep.expectation ≈ exp_tot_cases.expectation atol = 1e-12
            @test p_ep.gradient ≈ exp_tot_cases.gradient atol = 1e-12
        end

        # Two consecutive 2-day epochs using reset_epoch_incidence:
        # Epoch 1 cumulative incidence = S0 - S2, Epoch 2 cumulative incidence = S2 - S4
        e1 = discrete_augmented_propagate(aug_ep, 2)
        μ_reset = reset_epoch_incidence(aug_ep, e1.pmf)
        @test sum(μ_reset) ≈ 1.0 atol = 1e-13
        e2 = discrete_augmented_propagate(aug_ep, 2; init_dist = μ_reset, f = st -> Float64(st[4]))
        e_base2 = discrete_oracle_propagate(base, 2; f = st -> Float64(S0 - st[1]))
        e_base4 = discrete_oracle_propagate(base, 4; f = st -> Float64(S0 - st[1]))
        @test e2.expectation ≈ (e_base4.expectation - e_base2.expectation) atol = 1e-12

        # Finite-difference check on :step expected day-3 incidence derivative w.r.t. β and γ
        h = 1e-6
        p3_β = discrete_augmented_propagate(aug_step, 3; param = :β, f = st -> Float64(st[4]))
        p3_γ = discrete_augmented_propagate(aug_step, 3; param = :γ, f = st -> Float64(st[4]))
        ap_bp = build_incidence_augmented_sir_oracle(S0, I0, β + h, γ; N = N, dt = dt, mode = :step)
        ap_bm = build_incidence_augmented_sir_oracle(S0, I0, β - h, γ; N = N, dt = dt, mode = :step)
        fd_c3_β = (discrete_augmented_propagate(ap_bp, 3; f = st -> Float64(st[4])).expectation -
                   discrete_augmented_propagate(ap_bm, 3; f = st -> Float64(st[4])).expectation) / (2h)
        @test abs(p3_β.gradient - fd_c3_β) < 1e-7

        ap_gp = build_incidence_augmented_sir_oracle(S0, I0, β, γ + h; N = N, dt = dt, mode = :step)
        ap_gm = build_incidence_augmented_sir_oracle(S0, I0, β, γ - h; N = N, dt = dt, mode = :step)
        fd_c3_γ = (discrete_augmented_propagate(ap_gp, 3; f = st -> Float64(st[4])).expectation -
                   discrete_augmented_propagate(ap_gm, 3; f = st -> Float64(st[4])).expectation) / (2h)
        @test abs(p3_γ.gradient - fd_c3_γ) < 1e-7
    end

    @testset "Transition-Reward Moments, Cross-Covariances, Sensitivities & Path Enumeration" begin
        S0, I0, N, dt = 3, 1, 4, 1.0
        β0, γ0 = 0.85, 0.30
        ao = build_action_indexed_sir_oracle(S0, I0, [
            :high => (β = β0,       γ = γ0),
            :mid  => (β = 0.6 * β0, γ = γ0),
            :low  => (β = 0.25 * β0, γ = 1.5 * γ0),
        ]; N = N, dt = dt)
        sched = [:high, :mid, :low, :mid]
        wβ = [1.0, 0.6, 0.25, 0.6]
        wγ = [1.0, 1.0, 1.5,  1.0]

        # Non-stationary path-dependent transition reward + terminal cost
        step_r = (k, st_prev, st_next, c, d) -> Float64(k * c^2 + 0.5 * st_next[2] + 0.2 * d)
        term_r = st -> Float64(3.0 * (S0 - st[1]) + (st[2] > 0 ? 2.5 : 0.0))

        dp_β = discrete_transition_reward_moments(ao, sched;
            step_reward = step_r, terminal_reward = term_r, param = :β, param_weights = wβ)
        dp_γ = discrete_transition_reward_moments(ao, sched;
            step_reward = step_r, terminal_reward = term_r, param = :γ, param_weights = wγ)
        enum = discrete_path_reward_moments(ao, sched;
            step_reward = step_r, terminal_reward = term_r)

        @test enum.total_prob ≈ 1.0 atol = 1e-13
        @test dp_β.mean ≈ enum.mean atol = 1e-12
        @test dp_β.variance ≈ enum.variance atol = 1e-12
        @test dp_β.second_moment ≈ enum.second_moment atol = 1e-12
        @test dp_β.std ≈ enum.std atol = 1e-12

        # Exact analytical derivatives of BOTH mean and variance vs central FD
        h = 1e-6
        ao_bp = build_action_indexed_sir_oracle(S0, I0, [
            :high => (β0 + h, γ0), :mid => (0.6 * (β0 + h), γ0), :low => (0.25 * (β0 + h), 1.5 * γ0)]; N = N, dt = dt)
        ao_bm = build_action_indexed_sir_oracle(S0, I0, [
            :high => (β0 - h, γ0), :mid => (0.6 * (β0 - h), γ0), :low => (0.25 * (β0 - h), 1.5 * γ0)]; N = N, dt = dt)
        mp_β = discrete_transition_reward_moments(ao_bp, sched; step_reward = step_r, terminal_reward = term_r)
        mm_β = discrete_transition_reward_moments(ao_bm, sched; step_reward = step_r, terminal_reward = term_r)
        @test abs(dp_β.dmean - (mp_β.mean - mm_β.mean) / (2h)) < 1e-6
        @test abs(dp_β.dvariance - (mp_β.variance - mm_β.variance) / (2h)) < 1e-6

        ao_gp = build_action_indexed_sir_oracle(S0, I0, [
            :high => (β0, γ0 + h), :mid => (0.6 * β0, γ0 + h), :low => (0.25 * β0, 1.5 * (γ0 + h))]; N = N, dt = dt)
        ao_gm = build_action_indexed_sir_oracle(S0, I0, [
            :high => (β0, γ0 - h), :mid => (0.6 * β0, γ0 - h), :low => (0.25 * β0, 1.5 * (γ0 - h))]; N = N, dt = dt)
        mp_γ = discrete_transition_reward_moments(ao_gp, sched; step_reward = step_r, terminal_reward = term_r)
        mm_γ = discrete_transition_reward_moments(ao_gm, sched; step_reward = step_r, terminal_reward = term_r)
        @test abs(dp_γ.dmean - (mp_γ.mean - mm_γ.mean) / (2h)) < 1e-6
        @test abs(dp_γ.dvariance - (mp_γ.variance - mm_γ.variance) / (2h)) < 1e-6

        # Cancellation-free variance with huge constant shift (+1e6)
        shifted_r = (k, st_prev, st_next, c, d) -> (k == 1 ? 1.0e6 : 0.0) + step_r(k, st_prev, st_next, c, d)
        dp_sh = discrete_transition_reward_moments(ao, sched; step_reward = shifted_r, terminal_reward = term_r)
        @test dp_sh.mean ≈ dp_β.mean + 1.0e6 rtol = 1e-12
        @test dp_sh.variance ≈ dp_β.variance rtol = 1e-10

        # Cross-time incidence covariances: Var(C1 + C2 + C3) == Σ Var(Ck) + 2 Σ_{s<t} Cov(Cs, Ct)
        orc = ao[:high]
        c_day(day) = (k, _, _, c, _) -> (k == day ? Float64(c) : 0.0)
        v1 = discrete_transition_reward_moments(orc, 3; step_reward = c_day(1)).variance
        v2 = discrete_transition_reward_moments(orc, 3; step_reward = c_day(2)).variance
        v3 = discrete_transition_reward_moments(orc, 3; step_reward = c_day(3)).variance
        c12 = discrete_transition_reward_covariance(orc, 3; step_reward1 = c_day(1), step_reward2 = c_day(2))
        c13 = discrete_transition_reward_covariance(orc, 3; step_reward1 = c_day(1), step_reward2 = c_day(3))
        c23 = discrete_transition_reward_covariance(orc, 3; step_reward1 = c_day(2), step_reward2 = c_day(3))
        v_sum = discrete_transition_reward_moments(orc, 3; step_reward = (_, _, _, c, _) -> Float64(c)).variance
        @test v_sum ≈ (v1 + v2 + v3 + 2.0 * (c12.covariance + c13.covariance + c23.covariance)) atol = 1e-12
        @test c12.var1 ≈ v1 atol = 1e-12
        @test c12.var2 ≈ v2 atol = 1e-12

        # K = 0 boundary and max_paths guard
        dp0 = discrete_transition_reward_moments(orc, 0; terminal_reward = term_r, param = :β)
        @test dp0.mean == term_r((S0, I0, 0))
        @test dp0.variance == 0.0
        @test dp0.dmean == 0.0
        @test_throws ArgumentError discrete_path_reward_moments(ao, sched; step_reward = step_r, max_paths = 5)
    end

    @testset "Catalyst discrete_model_moments: SIR parity, Staged SEIR, Branching & Rejections" begin
        # 1. Exact parity against discrete_fluctuation_covariance on geometric SIR
        rn_sir = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        N_pop = 1000
        prob_sir = SellkeProblem(rn_sir, [:S => 980, :I => 20, :R => 0], (0.0, 20.0),
                                 [:β => 0.45, :γ => 0.20, :N => Float64(N_pop)]; seed = 7001)
        K = 15
        dmm = discrete_model_moments(prob_sir, K; dt = 1.0)
        ref = discrete_fluctuation_covariance(0.98, 0.02, 0.45, 0.20, K; dt = 1.0)
        @test dmm.species_names == [:S, :I, :R]
        @test length(dmm.means) == K + 1
        for k in 1:(K + 1)
            @test dmm.means[k] ≈ [ref.s[k], ref.i[k], ref.r[k]] atol = 1e-12
            @test dmm.state_covs[k] ≈ ref.cov[k] atol = 1e-13
        end

        # 2. Score weights: compare martingale innovation variance vs full endogenous feedback variance
        # Total cumulative infections: w_k = [1.0, 0.0] (weight 1 on S+I->2I, 0 on I->R)
        dmm_sc = discrete_model_moments(prob_sir, 10; dt = 1.0, score_weights = [1.0, 0.0])
        @test dmm_sc.score_innovation_variance > 0.0
        @test dmm_sc.score_total_variance > dmm_sc.score_innovation_variance
        # Identity check: ∑_{k=1}^{10} ΔN_inf(k) = S_0 - S_{10}, so Var(∑ ΔN_inf / √N) == Σ_{10}[S, S]!
        @test dmm_sc.score_total_variance ≈ dmm_sc.state_covs[11][1, 1] atol = 1e-8

        # 3. Staged Erlang SEIR (S -> E1 -> E2 -> I -> R) + branching competing exits (I -> R, I -> D)
        rn_staged = @sellke_network begin
            β / N, S + I --> E1 + I
            2σ, E1 --> E2
            2σ, E2 --> I
            γ_r, I --> R
            γ_d, I --> D
        end
        N_st = 2000
        prob_st = SellkeProblem(rn_staged,
                                [:S => 1940, :E1 => 20, :E2 => 10, :I => 30, :R => 0, :D => 0],
                                (0.0, 12.0),
                                [:β => 0.55, :σ => 0.30, :γ_r => 0.16, :γ_d => 0.04, :N => Float64(N_st)];
                                seed = 7002)
        dmm_st = discrete_model_moments(prob_st, 12; dt = 1.0)
        # Conservation: total population invariant => ones' * V_k * ones == 0 and ones' * Σ_k * ones == 0
        ones6 = ones(Float64, 6)
        for k in 1:12
            @test abs(dot(ones6, dmm_st.innovation_covs[k] * ones6)) < 1e-12
            @test abs(dot(ones6, dmm_st.state_covs[k + 1] * ones6)) < 1e-10
            # Off-diagonal competing-exit covariance between I->R (rx 4) and I->D (rx 5) is strictly negative!
            @test dmm_st.reaction_covs[k][4, 5] < 0.0
            @test dmm_st.reaction_covs[k][4, 5] ≈ dmm_st.reaction_covs[k][5, 4] atol = 1e-14
        end

        # Monte Carlo validation of staged SEIR mean trajectory and scaled fluctuation variance
        M_mc = 400
        alg_d = SellkeDiscrete(; dt = 1.0, hazard_mode = :exp_survival)
        end_props = Matrix{Float64}(undef, M_mc, 6)
        for r in 1:M_mc
            sol = solve(remake(prob_st; noise = SellkeNoise(7002, r)), alg_d; saveat = [12.0])
            end_props[r, :] .= sol.u[end] ./ Float64(N_st)
        end
        emp_mean = vec(mean(end_props; dims = 1))
        emp_scaled_var = Float64(N_st) .* vec(var(end_props; dims = 1))
        pred_mean = dmm_st.means[end]
        pred_var = diag(dmm_st.state_covs[end])
        @test maximum(abs.(emp_mean .- pred_mean)) < 0.015
        for j in 1:6
            @test isapprox(emp_scaled_var[j], pred_var[j]; rtol = 0.25, atol = 0.02)
        end

        # 4. Explicit rejections for unsupported models
        rn_gamma = @sellke_network begin
            β / N, S + I --> 2I
            ~ Gamma(3.0, 1.0), I --> R
        end
        prob_g = SellkeProblem(rn_gamma, [:S => 90, :I => 10, :R => 0], (0.0, 10.0), [:β => 0.4, :N => 100.0])
        @test_throws ArgumentError discrete_model_moments(prob_g, 5)

        rn_imp = @sellke_network begin
            β / N, S + I --> 2I
            η, ∅ --> I
            γ, I --> R
        end
        prob_imp = SellkeProblem(rn_imp, [:S => 90, :I => 10, :R => 0], (0.0, 10.0),
                                 [:β => 0.4, :η => 0.1, :γ => 0.2, :N => 100.0])
        @test_throws ArgumentError discrete_model_moments(prob_imp, 5)

        prob_iv = SellkeProblem(rn_sir, [:S => 90, :I => 10, :R => 0], (0.0, 10.0),
                                [:β => 0.4, :γ => 0.2, :N => 100.0];
                                interventions = [ScheduledIntervention(5.0, :β => 0.2)])
        @test_throws ArgumentError discrete_model_moments(prob_iv, 5)

        prob_eq = SellkeProblem(rn_sir, [:S => 90, :I => 10, :R => 0], (0.0, 10.0),
                                [:β => 0.4, :γ => 0.2, :N => 100.0];
                                initial_condition = :equilibrium)
        @test_throws ArgumentError discrete_model_moments(prob_eq, 5)
    end

    @testset "ADR-012 Codex Audit Regressions (G01-G03, G11-G13, G20, G23-G24, G26)" begin
        # G01: Exact probability-mode Reed-Frost 1 - (1 - p)^I and competing log-survival 1 - ∏(1 - p_l)
        rn_rf = @sellke_network begin
            p, S + I --> 2I
            q, I --> R
        end
        prob_rf = SellkeProblem(rn_rf, [:S => 9998, :I => 2, :R => 0], (0.0, 2.0), [:p => 0.2, :q => 0.1])
        dmm_rf = discrete_model_moments(prob_rf, 1; dt = 1.0, hazard_mode = :probability)
        @test dmm_rf.means[2][1] * dmm_rf.N ≈ 9998 * (1.0 - 0.2)^2 atol = 1e-10   # 6398.72 (NOT 5998.8!)

        rn_comp = @sellke_network begin
            p1, I --> R
            p2, I --> D
        end
        prob_comp = SellkeProblem(rn_comp, [:I => 5000, :R => 0, :D => 0], (0.0, 2.0), [:p1 => 0.5, :p2 => 0.5])
        dmm_comp = discrete_model_moments(prob_comp, 1; dt = 1.0, hazard_mode = :probability)
        @test dmm_comp.means[2][1] ≈ 0.25 atol = 1e-12
        @test dmm_comp.means[2][2] ≈ 0.375 atol = 1e-12
        @test dmm_comp.means[2][3] ≈ 0.375 atol = 1e-12

        # G02: Unequal-mean Exponential @branch mixture rejected; with_sellke override uses compiled rate
        rn_br_uneq = @sellke_network begin
            β / N, S + I --> 2I
            @branch I begin
                0.5, ~ Exponential(1.0), I --> R
                0.5, ~ Exponential(5.0), I --> D
            end
        end
        prob_br_uneq = SellkeProblem(rn_br_uneq, [:S => 90, :I => 10, :R => 0, :D => 0], (0.0, 5.0),
                                     [:β => 0.4, :N => 100.0])
        @test_throws ArgumentError discrete_model_moments(prob_br_uneq, 3)

        rn_sir_ov = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        rn_ov = with_sellke(rn_sir_ov; exits = Dict((:I => :R) => Exponential(4.0)))
        prob_ov = SellkeProblem(rn_ov, [:S => 0, :I => 100, :R => 0], (0.0, 2.0),
                                [:β => 0.4, :γ => 0.8, :N => 100.0])
        dmm_ov = discrete_model_moments(prob_ov, 1; dt = 1.0)
        @test dmm_ov.means[2][3] ≈ -expm1(-0.25) atol = 1e-12

        # G03: Reject :rtc, homodimer 2I->I+R, @susceptibility waning, and structured contact kwargs
        rn_rtc = @sellke_network begin
            α, A --> 2B
        end
        prob_rtc = SellkeProblem(rn_rtc, [:A => 10, :B => 0], (0.0, 2.0), [:α => 0.1])
        @test_throws ArgumentError discrete_model_moments(prob_rtc, 1)

        rn_homo = @sellke_network begin
            β, 2I --> I + R
        end
        prob_homo = SellkeProblem(rn_homo, [:I => 10, :R => 0], (0.0, 2.0), [:β => 0.1])
        @test_throws ArgumentError discrete_model_moments(prob_homo, 1)

        rn_wane = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
            @susceptibility R(a) = 1 - exp(-ω * a)
        end
        prob_wane = SellkeProblem(rn_wane, [:S => 90, :I => 10, :R => 0], (0.0, 5.0),
                                  [:β => 0.5, :γ => 0.2, :ω => 0.1, :N => 100.0])
        @test_throws ArgumentError discrete_model_moments(prob_wane, 3)

        prob_net_kw = SellkeProblem(rn_sir_ov, [:S => 9, :I => 1, :R => 0], (0.0, 5.0),
                                    [:β => 0.5, :γ => 0.2, :N => 10.0];
                                    contact = complete_network(10; weight = 0.1))
        @test_throws ArgumentError discrete_model_moments(prob_net_kw, 3)

        # G11 & G26: Pre-allocation max_states guard (instantaneous for S0=99999) + reachable :step states + canonical sharing
        @test_throws ArgumentError build_incidence_augmented_sir_oracle(99_999, 1, 0.5, 0.2; mode = :epoch)
        @test_throws ArgumentError build_incidence_augmented_sir_oracle(99_999, 1, 0.5, 0.2; mode = :step)
        aug2 = build_incidence_augmented_sir_oracle(2, 1, 0.6, 0.3; mode = :step)
        @test !haskey(aug2.state_index, (0, 0, 3, 2))
        @test all(st -> 0 <= st[4] <= min(2 - st[1], st[2]), aug2.states)

        ao_sh = build_action_indexed_sir_oracle(2, 1, [:a => (0.5, 0.2), :b => (0.3, 0.4)])
        @test ao_sh[:a].states === ao_sh[:b].states
        @test ao_sh[:a].state_index === ao_sh[:b].state_index
        bad_idx = copy(ao_sh[:b].state_index)
        bad_idx[(2, 1, 0)] = 999
        bad_orc = ExactDiscreteOracle(ao_sh[:b].states, bad_idx, ao_sh[:b].P, ao_sh[:b].dP, ao_sh[:b].initial_index, ao_sh[:b].dt)
        @test_throws ArgumentError compose_epoch_kernel([ao_sh[:a], bad_orc])

        # G12: Exact symbolic Jacobian at N = 100_000, x_I = 0, density-dependent h = β * I, dt = 10 -> DF[S, I] == -1e6
        rn_dens = @sellke_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        prob_dens = SellkeProblem(rn_dens, [:S => 100_000, :I => 0, :R => 0], (0.0, 20.0), [:β => 1.0, :γ => 0.1])
        dmm_dens = discrete_model_moments(prob_dens, 1; dt = 10.0)
        @test dmm_dens.jacobians[1][1, 2] ≈ -1.0e6 rtol = 1e-12

        # G13: Counter species excluded from epidemiological N
        rn_cnt = @sellke_network begin
            β / N, S + I --> 2I + C
            γ, I --> R
        end
        prob_cnt = SellkeProblem(rn_cnt, [:S => 9, :I => 1, :C => 10, :R => 0], (0.0, 5.0),
                                 [:β => 0.5, :γ => 0.2, :N => 10.0]; counter_species = [:C])
        dmm_cnt = discrete_model_moments(prob_cnt, 2; dt = 1.0)
        @test dmm_cnt.N == 10
        @test dmm_cnt.means[1][1] ≈ 0.9 atol = 1e-12
        @test dmm_cnt.means[1][2] ≈ 0.1 atol = 1e-12

        # G20: Constant rewards produce exact zero variance and NaN correlation
        orc_c = build_discrete_sir_oracle(4, 1, 0.1, 0.2; dt = 1.0)
        cov_const = discrete_transition_reward_covariance(orc_c, 1;
            step_reward1 = (_, _, _) -> 1.0, step_reward2 = (_, _, _) -> 1.0)
        @test cov_const.var1 == 0.0
        @test cov_const.var2 == 0.0
        @test cov_const.covariance == 0.0
        @test isnan(cov_const.correlation)

        # G23: Input validation consistency
        @test_throws ArgumentError discrete_augmented_propagate(aug2, 1; init_dist = zeros(length(aug2.states)))
        @test_throws ArgumentError discrete_transition_reward_moments(orc_c, 0; param = :bad)
        @test_throws ArgumentError discrete_transition_reward_moments(orc_c, 0; param = :β, param_weights = [1.0])
        R_nan = fill(0.0, length(orc_c.states), length(orc_c.states))
        R_nan[orc_c.initial_index, orc_c.initial_index] = NaN
        @test_throws ArgumentError discrete_transition_reward_moments(orc_c, 1; step_reward = R_nan)

        # G24: Two-epoch augmented sensitivity propagation with reset_epoch_incidence(aug, res) vs FD
        S_e, I_e, β_e, γ_e = 3, 1, 0.7, 0.2
        aug_e = build_incidence_augmented_sir_oracle(S_e, I_e, β_e, γ_e; mode = :epoch)
        e1_g = discrete_augmented_propagate(aug_e, 2; param = :β)
        rst_g = reset_epoch_incidence(aug_e, e1_g)
        e2_g = discrete_augmented_propagate(aug_e, 2; param = :β,
            init_dist = rst_g.pmf, init_ddist = rst_g.dpmf, f = st -> Float64(st[4]))
        h_fd = 1e-6
        aug_ep_p = build_incidence_augmented_sir_oracle(S_e, I_e, β_e + h_fd, γ_e; mode = :epoch)
        aug_ep_m = build_incidence_augmented_sir_oracle(S_e, I_e, β_e - h_fd, γ_e; mode = :epoch)
        ep2_p = discrete_augmented_propagate(aug_ep_p, 2;
            init_dist = reset_epoch_incidence(aug_ep_p, discrete_augmented_propagate(aug_ep_p, 2).pmf),
            f = st -> Float64(st[4])).expectation
        ep2_m = discrete_augmented_propagate(aug_ep_m, 2;
            init_dist = reset_epoch_incidence(aug_ep_m, discrete_augmented_propagate(aug_ep_m, 2).pmf),
            f = st -> Float64(st[4])).expectation
        @test abs(e2_g.gradient - (ep2_p - ep2_m) / (2 * h_fd)) < 1e-7
    end
end
