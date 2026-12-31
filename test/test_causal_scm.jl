using Test
using Sellke
using Catalyst
using Distributions
using Graphs
using Random
using Roots
using SciMLBase
using Statistics

@testset "ADR-015: Sellke Structural Causal Models" begin

    # -----------------------------------------------------------------------
    # 1. Exact Zero-Rejection Sellke Threshold Bridge (FFBS)
    # -----------------------------------------------------------------------
    @testset "Exact Sellke Bridge DP & FFBS Sampling" begin
        # Closed-form checks for z = 0, 1, 2
        S0 = 10
        L0 = 0.25
        L1 = 0.60
        L2 = 1.05

        @test isapprox(sellke_bridge_logprob(Float64[], L0, S0), -S0 * L0; atol = 1e-14)

        p1_exact = S0 * (1.0 - exp(-L0)) * exp(-(S0 - 1) * L1)
        @test isapprox(exp(sellke_bridge_logprob([L0], L1, S0)), p1_exact; rtol = 1e-13)

        p2_exact = (
            binomial(S0, 2) * (1.0 - exp(-L0))^2 +
            S0 * (S0 - 1) * (1.0 - exp(-L0)) * (exp(-L0) - exp(-L1))
        ) * exp(-(S0 - 2) * L2)
        @test isapprox(exp(sellke_bridge_logprob([L0, L1], L2, S0)), p2_exact; rtol = 1e-13)

        # Partition of unity & exact match against rb_order_stat_logprob across all tail cutoffs
        L_seq = cumsum(vcat([0.18], fill(0.14, S0)))
        logpmf = sellke_bridge_pmf(L_seq, S0)
        pmf = exp.(logpmf)
        @test isapprox(sum(pmf), 1.0; atol = 1e-12)
        for k in 1:S0
            tail_sum = sum(pmf[(k + 1):(S0 + 1)])
            tail_rb = rb_order_stat_prob(L_seq[1:k], S0)
            @test isapprox(tail_sum, tail_rb; rtol = 1e-11, atol = 1e-14)
        end

        # Zero-increment plateaus in L_seq (e.g. non-infectious asymptomatic branch ΔL = 0)
        L_plateau = [0.20, 0.20, 0.55, 0.55, 0.55, 0.90, 1.10]
        pmf_pl = exp.(sellke_bridge_pmf(L_plateau, 6))
        @test isapprox(sum(pmf_pl), 1.0; atol = 1e-12)

        # Extreme tail event (zero cancellation down to ~1e-40)
        L_tiny = collect(range(0.005, 0.05; length = 21))
        lp_rare = sellke_bridge_logprob(L_tiny[1:20], L_tiny[21], 20)
        @test isfinite(lp_rare) && lp_rare < -50.0

        # Exact FFBS sampling satisfies constraints 100% of the time & matches rejection sampling
        rng = Random.Xoshiro(101)
        H_steps = [0.25, 0.55, 0.95]
        H_stop = 1.20
        n_s = 6
        z_t = 3
        ffbs_q1 = Float64[]
        ffbs_q3 = Float64[]
        ffbs_q4 = Float64[]
        for _ in 1:4000
            res = sample_sellke_bridge_thresholds(H_steps, H_stop, n_s; rng = rng)
            Q = res.Q_ord
            @test length(Q) == n_s
            @test issorted(Q)
            @test all(k -> Q[k] <= H_steps[k] + 1e-14, 1:z_t)
            @test Q[z_t + 1] >= H_stop - 1e-14
            push!(ffbs_q1, Q[1])
            push!(ffbs_q3, Q[3])
            push!(ffbs_q4, Q[4])
        end

        # Independent brute-force rejection sampling reference
        rej_q1 = Float64[]
        rej_q3 = Float64[]
        rej_q4 = Float64[]
        rng_r = Random.Xoshiro(202)
        while length(rej_q1) < 3000
            q = sort!([-log(rand(rng_r)) for _ in 1:n_s])
            if q[1] <= H_steps[1] && q[2] <= H_steps[2] && q[3] <= H_steps[3] && q[4] > H_stop
                push!(rej_q1, q[1])
                push!(rej_q3, q[3])
                push!(rej_q4, q[4])
            end
        end
        @test abs(mean(ffbs_q1) - mean(rej_q1)) < 0.015
        @test abs(mean(ffbs_q3) - mean(rej_q3)) < 0.025
        @test abs(mean(ffbs_q4) - mean(rej_q4)) < 0.05
        # Survivor Q_(4) - H_stop has exact Exp(rate = n_s - z_t = 3) mean = 1/3
        @test abs(mean(ffbs_q4) - (H_stop + 1.0 / (n_s - z_t))) < 0.025

        # z = 0 and z = n_s boundary cases
        r0 = sample_sellke_bridge_thresholds(Float64[], 0.5, 5; rng = rng)
        @test length(r0.Q_ord) == 5 && minimum(r0.Q_ord) >= 0.5
        rall = sample_sellke_bridge_thresholds([0.3, 0.7, 1.2], 1.5, 3; rng = rng)
        @test length(rall.Q_ord) == 3 && rall.Q_ord[3] <= 1.2 + 1e-14
    end

    # -----------------------------------------------------------------------
    # 2. AbductedSellkeNoise Dwell Round-Trip & Comonotonic Counterfactual Replay
    # -----------------------------------------------------------------------
    @testset "AbductedSellkeNoise Exact Round-Trip & Comonotonic Dwell Replay" begin
        eid = pack_entity_id(1, 3)
        for (d_fact, val) in [
            (Exponential(4.0), 6.25),
            (Gamma(3.0, 1.5), 5.12),
            (Weibull(2.2, 3.8), 4.44),
            (LogNormal(1.1, 0.4), 3.77),
            (Dirac(2.5), 2.5),
        ]
            e_q = Sellke._dwell_to_exp_quantile(d_fact, val)
            ab = AbductedSellkeNoise(Float64[], Float64[];
                                     dwell_exp = Dict((eid, 1, 1) => e_q),
                                     fallback = SellkeNoise(7, 1))
            @test isapprox(draw_dwell(ab, d_fact, eid, 1, 1), val; rtol = 1e-11, atol = 1e-12)
        end

        # Comonotonic counterfactual dwell scaling: halving Exponential scale halves dwell exactly
        e_q = Sellke._dwell_to_exp_quantile(Exponential(5.0), 7.5)
        ab = AbductedSellkeNoise(Float64[], Float64[];
                                 dwell_exp = Dict((eid, 1, 1) => e_q),
                                 fallback = SellkeNoise(7, 1))
        @test isapprox(draw_dwell(ab, Exponential(2.5), eid, 1, 1), 3.75; rtol = 1e-13)
    end

    # -----------------------------------------------------------------------
    # 3. Exact Rung-3 Final-Size Abduction, Marginal Likelihood & Consistency Theorem
    # -----------------------------------------------------------------------
    @testset "Rung-3 Final-Size Abduction & Exact Consistency Theorem" begin
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        S0, I0 = 8, 1
        u0 = [:S => S0, :I => I0, :R => 0]
        p_base = [:β => 0.45, :γ => 0.25, :N => Float64(S0 + I0)]
        prob_base = SellkeProblem(sir, u0, (0.0, Inf), p_base)
        prob_cf = remake(prob_base; p = [:β => 0.25])

        # Exact Ball (1986) final-size distributions for base and counterfactual
        ball_base = ball_final_size_exact(S0, I0, 0.45, Float64(S0 + I0), Exponential(1.0 / 0.25))
        ball_cf = ball_final_size_exact(S0, I0, 0.25, Float64(S0 + I0), Exponential(1.0 / 0.25))
        exact_E_cf = sum(z * ball_cf[z + 1] for z in 0:S0)

        # Law of Total Counterfactual Expectation:
        # ∑_{z=0}^{S0} P_base(Z = z) * E[Z_cf | Z_base = z] == E[Z_cf]
        total_cf_expectation = 0.0
        for z in 0:S0
            abd = abduct_final_size(prob_base, z; n_particles = 250, esscher_tilt = false, seed = 100 + z)
            # Check marginal likelihood P(Z = z) against exact Ball (1986)
            @test isapprox(exp(abd.log_evidence), ball_base[z + 1]; atol = 0.03, rtol = 0.25)

            # Check 100% exact factual replay across SellkeOrderStat & SellkeIndividual
            for m in 1:20
                w = abd.worlds[m]
                fs = final_size(prob_base; noise = w.noise)
                @test fs.total_infected == z
                s_os = solve(prob_base, SellkeOrderStat(); noise = w.noise)
                @test (S0 - s_os[:S][end]) == z
                s_ind = solve(prob_base, SellkeIndividual(; force_per_agent = true); noise = w.noise)
                @test (S0 - s_ind[:S][end]) == z
            end

            cf_res = counterfactual_replay(abd, prob_cf, sol -> S0 - sol[:S][end];
                                           alg = SellkeOrderStat())
            @test isapprox(cf_res.factual_mean, Float64(z); atol = 1e-12)
            # Pathwise monotonicity: reducing β never increases final size on any abducted world
            @test all(d -> d <= 0.0, cf_res.effects)
            @test cf_res.prob_worsened == 0.0
            total_cf_expectation += ball_base[z + 1] * cf_res.counterfactual_mean
        end
        @test abs(total_cf_expectation - exact_E_cf) < 0.12

        # Noisy BinomialReporting final-size abduction vs exact marginal likelihood
        ρ_obs = 0.6
        y_obs = 4
        exact_noisy_ev = sum(ball_base[z + 1] * pdf(Binomial(z, ρ_obs), y_obs) for z in y_obs:S0)
        abd_noisy = abduct_final_size(prob_base, y_obs;
                                      obs_model = BinomialReporting(ρ_obs),
                                      n_particles = 400, seed = 55)
        @test isapprox(exp(abd_noisy.log_evidence), exact_noisy_ev; rtol = 0.12, atol = 0.01)
        @test all(w -> w.factual_final_size >= y_obs, abd_noisy.worlds)

        # Non-exponential Gamma-Weibull SEIR + Esscher tilting on rare outbreak + timed @interventions replay
        seir = @sellke_network begin
            @parameters β σ k_E α_I λ_I N
            β / N, S + I --> E + I
            ~ Gamma(k_E, 1 / (k_E * σ)), E --> I
            ~ Weibull(α_I, λ_I), I --> R
        end
        u0_s = [:S => 25, :E => 0, :I => 1, :R => 0]
        p_s = [:β => 0.18, :σ => 0.5, :k_E => 3.0, :α_I => 2.5, :λ_I => 4.0, :N => 26.0]
        prob_seir = SellkeProblem(seir, u0_s, (0.0, 200.0), p_s)
        abd_seir = abduct_final_size(prob_seir, 12; n_particles = 120, esscher_tilt = :auto, seed = 9)
        @test abd_seir.ess > 5.0
        for m in 1:15
            w = abd_seir.worlds[m]
            @test final_size(prob_seir; noise = w.noise).total_infected == 12
            s_os = solve(prob_seir, SellkeOrderStat(); noise = w.noise)
            @test (25 - s_os[:S][end]) == 12
        end

        # Replay abducted SEIR worlds under a day-5 lockdown @interventions
        iv_lock = @interventions begin
            lockdown = scale_param(:β, 0.35; during = (5.0, 200.0))
        end
        cf_seir = counterfactual_replay(abd_seir, iv_lock, sol -> 25 - sol[:S][end];
                                        event_fn = sol -> (25 - sol[:S][end]) >= 10)
        @test isapprox(cf_seir.factual_mean, 12.0; atol = 0.05)
        @test cf_seir.counterfactual_mean < 12.0
        @test cf_seir.effect_mean < 0.0
        @test 0.0 < cf_seir.prob_prevented <= 1.0

        # Uncertain parameter abduction (prior on β) with finite tspan for timed @interventions
        prob_base_fin = remake(prob_base; tspan = (0.0, 200.0))
        abd_unc = abduct_final_size(prob_base_fin, 6;
                                    param_priors = [:β => Uniform(0.15, 0.90)],
                                    n_particles = 300, seed = 77)
        @test abd_unc.param_names == [:β]
        @test size(abd_unc.param_samples) == (300, 1)
        @test abd_unc.ess > 20.0
        # Posterior mean β given large outbreak Z=6/8 should exceed prior mean 0.525
        post_β = sum(abd_unc.weights[i] * abd_unc.param_samples[i, 1] for i in 1:300)
        @test post_β > 0.52
        iv_unc = @interventions begin
            early_lock = scale_param(:β, 0.3; during = (2.0, 200.0))
        end
        cf_unc = counterfactual_replay(abd_unc, iv_unc, sol -> S0 - sol[:S][end])
        @test cf_unc.counterfactual_mean < cf_unc.factual_mean
    end

    # -----------------------------------------------------------------------
    # 4. Time-Series Surveillance Abduction (abduct_timeseries)
    # -----------------------------------------------------------------------
    @testset "Rung-3 Time-Series Abduction & Counterfactual Replay" begin
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        u0 = [:S => 24, :I => 2, :R => 0]
        p = [:β => 0.65, :γ => 0.20, :N => 26.0]
        prob = SellkeProblem(sir, u0, (0.0, 20.0), p)
        obs_model = BinomialReporting(0.75)
        edges = collect(0.0:4.0:20.0)

        sol_true = solve(prob, SellkeOrderStat(); noise = SellkeNoise(314, 1))
        obs_data = observe(obs_model, sol_true; times = edges, species = :S, mode = :incidence, rng = Random.Xoshiro(314))

        # Fixed-parameter latent trajectory abduction
        abd_ts = abduct_timeseries(prob, obs_model, obs_data;
                                   species = :S, mode = :incidence,
                                   n_particles = 48, n_rejuv = 1, seed = 11)
        @test abd_ts.method === :ncp_smc
        @test length(abd_ts.worlds) == 48
        @test isfinite(abd_ts.log_evidence)

        iv_early = @interventions begin
            early_npi = scale_param(:β, 0.30; during = (3.0, 20.0))
        end
        cf_ts = counterfactual_replay(abd_ts, iv_early, sol -> 24 - sol[:S][end])
        @test cf_ts.counterfactual_mean <= cf_ts.factual_mean
        @test cf_ts.prob_worsened == 0.0

        # Joint parameter + trajectory abduction
        abd_ts_p = abduct_timeseries(prob, obs_model, obs_data;
                                     param_priors = [:β => Uniform(0.2, 1.2)],
                                     species = :S, mode = :incidence,
                                     n_particles = 48, n_rejuv = 1, seed = 12)
        @test abd_ts_p.param_names == [:β]
        @test isfinite(abd_ts_p.log_evidence)
    end

    # -----------------------------------------------------------------------
    # 5. Network Trajectory Abduction (abduct_network_trajectory)
    # -----------------------------------------------------------------------
    @testset "Rung-3 Network Trajectory Abduction" begin
        sir_net = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        N = 12
        g = path_graph(N)
        contact = NetworkContact(g)
        prob_net = SellkeProblem(sir_net, [:S => N - 1, :I => 1, :R => 0], (0.0, 40.0),
                                 [:β => 0.35, :γ => 0.25])

        # Construct a valid continuous-time infection/recovery history on path graph
        t_inf = fill(Inf, N)
        t_rec = fill(Inf, N)
        t_inf[1] = 0.0; t_rec[1] = 4.0
        t_inf[2] = 1.5; t_rec[2] = 5.5
        t_inf[3] = 3.0; t_rec[3] = 7.0
        t_inf[4] = 5.0; t_rec[4] = 9.0

        abd_net = abduct_network_trajectory(prob_net, contact, t_inf, t_rec;
                                            T_end = 40.0, n_draws = 30, seed = 21)
        @test abd_net.method === :network_bridge
        @test length(abd_net.worlds) == 30

        # Replay on factual network vs reduced-β counterfactual network
        prob_net_cf = remake(prob_net; p = [:β => 0.10])
        alg_net = SellkeNetwork(contact; initial_infected = [1])
        cf_net = counterfactual_replay(abd_net, prob_net_cf, sol -> (N - 1) - sol[:S][end];
                                       alg = alg_net)
        # Factual replay must reproduce the 3 secondary infections exactly
        @test isapprox(cf_net.factual_mean, 3.0; atol = 1e-12)
        @test cf_net.counterfactual_mean < cf_net.factual_mean
        @test cf_net.prob_worsened == 0.0

        # Discrete-time network abduction (dt = 1.0)
        abd_net_d = abduct_network_trajectory(prob_net, contact, t_inf, t_rec;
                                              T_end = 40.0, dt = 1.0, n_draws = 20, seed = 22)
        @test length(abd_net_d.worlds) == 20
        @test all(w -> w.noise isa AbductedSellkeNoise, abd_net_d.worlds)
    end

    # -----------------------------------------------------------------------
    # 6. Exact Mechanistic Direct vs. Indirect (Herd-Immunity) Decomposition
    # -----------------------------------------------------------------------
    @testset "Mechanistic Direct vs. Indirect Interference Decomposition" begin
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        # Large-N analytical benchmark: R0 = 2.5, coverage v = 0.5, VE_S = 0.6, VE_I = 0.3
        R0 = 2.5
        v = 0.5
        ve_s = 0.6
        ve_i = 0.3
        N_big = 2000
        I0_big = 20
        S0_big = N_big - I0_big
        prob_big = SellkeProblem(sir, [:S => S0_big, :I => I0_big, :R => 0], (0.0, Inf),
                                 [:β => R0 * 0.2, :γ => 0.2, :N => Float64(N_big)])

        dec = decompose_direct_indirect(prob_big; coverage = v, ve_sus = ve_s, ve_inf = ve_i,
                                        n_replicates = 200, seed = 42)
        # Exact pathwise identities
        @test dec.max_identity_error < 1e-14
        @test isapprox(dec.total_effect, dec.natural_direct_effect + dec.natural_indirect_effect; atol = 1e-14)
        @test isapprox(dec.total_effect, dec.pure_indirect_effect + dec.total_direct_effect; atol = 1e-14)
        @test dec.untreated.nde == 0.0
        @test dec.untreated.tde == 0.0
        @test isapprox(dec.untreated.te, dec.untreated.nie; atol = 1e-14)
        @test dec.strata.defier == 0.0
        @test isapprox(dec.strata.always_escaper + dec.strata.directly_protected +
                       dec.strata.indirectly_protected + dec.strata.always_infected, 1.0; atol = 1e-14)

        # Exact large-N Sellke fixed-point solution (accounting for I0/N = 0.01 initial pressure)
        f_init = I0_big / N_big
        f_sus = S0_big / N_big
        Λ0_exact = find_zero(L -> L - R0 * (f_init + f_sus * (1.0 - exp(-L))), (0.01, 10.0))
        Λ1_exact = find_zero(L -> L - R0 * (f_init + f_sus * ((1.0 - v) * (1.0 - exp(-L)) +
                                           v * (1.0 - ve_i) * (1.0 - exp(-(1.0 - ve_s) * L)))), (0.01, 10.0))
        ar0_exact = 1.0 - exp(-Λ0_exact)
        ar1_tr_exact = 1.0 - exp(-(1.0 - ve_s) * Λ1_exact)
        ar1_un_exact = 1.0 - exp(-Λ1_exact)
        nde_tr_exact = (1.0 - exp(-(1.0 - ve_s) * Λ0_exact)) - ar0_exact
        nie_tr_exact = ar1_tr_exact - (1.0 - exp(-(1.0 - ve_s) * Λ0_exact))
        nie_un_exact = ar1_un_exact - ar0_exact

        @test abs(dec.attack_rate_base - ar0_exact) < 0.015
        @test abs(dec.treated.nde - nde_tr_exact) < 0.015
        @test abs(dec.treated.nie - nie_tr_exact) < 0.015
        @test abs(dec.untreated.nie - nie_un_exact) < 0.015

        # All-or-Nothing vaccine + non-exponential Gamma SEIR
        seir = @sellke_network begin
            @parameters β σ γ N
            β / N, S + I --> E + I
            ~ Gamma(3.0, 1.0 / (3.0 * σ)), E --> I
            ~ Weibull(2.0, 1.0 / γ), I --> R
        end
        prob_s = SellkeProblem(seir, [:S => 100, :E => 0, :I => 3, :R => 0], (0.0, Inf),
                               [:β => 0.6, :σ => 0.4, :γ => 0.2, :N => 103.0])
        dec_aon = decompose_direct_indirect(prob_s; coverage = 0.4, ve_sus = 0.8,
                                            all_or_nothing = true, n_replicates = 150, seed = 13)
        @test dec_aon.max_identity_error < 1e-14
        @test dec_aon.untreated.nde == 0.0
        @test dec_aon.strata.defier == 0.0
        @test dec_aon.total_effect < 0.0

        # Network hub-targeted vs random vaccination interference decomposition
        sir_net = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        N_hub = 30
        g_star = star_graph(N_hub)  # node 1 is central hub connected to 2..N_hub
        # Add ring edges so outbreak can still spread if hub is vaccinated
        for i in 2:(N_hub - 1)
            add_edge!(g_star, i, i + 1)
        end
        add_edge!(g_star, N_hub, 2)
        c_hub = NetworkContact(g_star)
        prob_hub = SellkeProblem(sir_net, [:S => N_hub - 1, :I => 1, :R => 0], (0.0, Inf),
                                 [:β => 0.35, :γ => 0.25])
        # Founder at node 2 (a spoke); compare vaccinating hub [1] vs vaccinating distant spoke [15]
        dec_hub = decompose_direct_indirect(prob_hub; contact = c_hub, initial_infected = [2],
                                            treated = [1], ve_sus = 0.9, n_replicates = 300, seed = 88)
        dec_spoke = decompose_direct_indirect(prob_hub; contact = c_hub, initial_infected = [2],
                                              treated = [15], ve_sus = 0.9, n_replicates = 300, seed = 88)
        @test dec_hub.max_identity_error < 1e-14
        @test dec_hub.untreated.nde == 0.0
        @test dec_hub.strata.defier == 0.0
        # Vaccinating the hub creates dramatically more herd spillover to untreated nodes!
        @test dec_hub.untreated.nie < dec_spoke.untreated.nie - 0.10

        # Households interference decomposition
        hh = Households(fill(4, 15); β_global = 0.12, β_local = 0.55)
        prob_hh = SellkeProblem(sir, [:S => 59, :I => 1, :R => 0], (0.0, Inf),
                                [:β => 0.4, :γ => 0.2, :N => 60.0])
        dec_hh = decompose_direct_indirect(prob_hh; contact = hh, initial_infected = [1],
                                           coverage = 0.5, ve_sus = 0.7, n_replicates = 150, seed = 99)
        @test dec_hh.max_identity_error < 1e-14
        @test dec_hh.untreated.nde == 0.0
        @test dec_hh.strata.defier == 0.0
        @test dec_hh.total_effect < 0.0
    end

    # -----------------------------------------------------------------------
    # 7. Probabilities of Causation (PN, PS, PNS) & SCM Coupling-Sensitivity Audit
    # -----------------------------------------------------------------------
    @testset "Probabilities of Causation & SCM Coupling-Sensitivity Audit" begin
        # Exact analytical checks on monotone & non-monotone pairs
        e0_m = Bool[true, true, true, false, false]
        e1_m = Bool[true, false, false, false, false]
        pc_m = probabilities_of_causation(e0_m, e1_m)
        @test isapprox(pc_m.p0, 0.6; atol = 1e-15) && isapprox(pc_m.p1, 0.2; atol = 1e-15) && isapprox(pc_m.ate, -0.4; atol = 1e-15)
        @test isapprox(pc_m.pns, 0.4; atol = 1e-15)
        @test isapprox(pc_m.pn, 2.0 / 3.0; atol = 1e-15)
        @test isapprox(pc_m.ps, 0.5; atol = 1e-15)
        @test pc_m.p_defier == 0.0 && pc_m.monotone_verified
        @test isapprox(pc_m.pns, pc_m.pns_bounds[1]; atol = 1e-15)

        # Non-monotone pair (1 defier)
        e0_nm = Bool[true, true, false, false]
        e1_nm = Bool[false, false, true, false]
        pc_nm = probabilities_of_causation(e0_nm, e1_nm)
        @test pc_nm.p_defier == 0.25 && !pc_nm.monotone_verified
        @test pc_nm.pns_bounds[1] <= pc_nm.pns <= pc_nm.pns_bounds[2]
        @test pc_nm.pn_bounds[1] <= pc_nm.pn <= pc_nm.pn_bounds[2]
        @test pc_nm.ps_bounds[1] <= pc_nm.ps <= pc_nm.ps_bounds[2]

        # Full SCM coupling-sensitivity audit across 4 couplings
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        u0 = [:S => 20, :I => 1, :R => 0]
        p_b = [:β => 0.55, :γ => 0.25, :N => 21.0]
        prob_b = SellkeProblem(sir, u0, (0.0, Inf), p_b)
        prob_a = remake(prob_b; p = [:β => 0.32])
        major_outbreak = u -> (20 - u[1]) >= 8

        audit = causal_coupling_audit(prob_b, prob_a, major_outbreak;
                                      couplings = [:order_stat, :individual, :split, :independent],
                                      n_replicates = 400, seed = 33)
        @test length(audit) == 4
        by_cpl = Dict(row.coupling => row.result for row in audit)

        # Monotone Sellke couplings achieve zero defiers and exact lower bound
        @test by_cpl[:order_stat].monotone_verified
        @test by_cpl[:order_stat].p_defier == 0.0
        @test isapprox(by_cpl[:order_stat].pns, by_cpl[:order_stat].pns_bounds[1]; atol = 1e-14)
        @test by_cpl[:individual].monotone_verified
        @test by_cpl[:individual].p_defier == 0.0

        # Independent coupling has non-zero defiers & strictly higher PNS (still inside Tian-Pearl bounds!)
        @test by_cpl[:independent].p_defier > 0.05
        @test by_cpl[:independent].pns > by_cpl[:order_stat].pns + 0.05
        for row in audit
            r = row.result
            @test r.pns_bounds[1] - 1e-12 <= r.pns <= r.pns_bounds[2] + 1e-12
            @test r.pn_bounds[1] - 1e-12 <= r.pn <= r.pn_bounds[2] + 1e-12
            @test r.ps_bounds[1] - 1e-12 <= r.ps <= r.ps_bounds[2] + 1e-12
        end

        # Rung-2 marginal invariance across all couplings (verify against exact Ball 1986)
        b0 = ball_final_size_exact(20, 1, 0.55, 21.0, Exponential(4.0))
        b1 = ball_final_size_exact(20, 1, 0.32, 21.0, Exponential(4.0))
        p0_ex = sum(b0[9:21])
        p1_ex = sum(b1[9:21])
        for row in audit
            @test abs(row.result.p0 - p0_ex) < 0.07
            @test abs(row.result.p1 - p1_ex) < 0.07
        end
    end

    # -----------------------------------------------------------------------
    # 8. Input Validation, Audit Regression Checks & Scope Guards
    # -----------------------------------------------------------------------
    @testset "Validation, Audit Regressions & Scope Guards" begin
        @test_throws ArgumentError sellke_bridge_logprob([0.5, 0.2], 0.6, 5)  # non-monotone
        @test_throws ArgumentError sellke_bridge_logprob([0.5], 0.3, 5)       # H_stop < H_steps[end]
        @test_throws ArgumentError sample_sellke_bridge_thresholds([0.0], 0.5, 5)  # zero prob
        @test_throws ArgumentError probabilities_of_causation(Bool[], Bool[])
        @test_throws ArgumentError probabilities_of_causation(Bool[true], Bool[true, false])

        # Audit regression 1: AbductedSellkeNoise supports draw_permutation & labelled replay
        ab_perm = AbductedSellkeNoise([1.0, 2.0, 3.0], [0.5, 1.2, 2.5]; fallback = SellkeNoise(7, 1))
        perm = draw_permutation(ab_perm, 1, 5)
        @test sort(perm) == collect(1:5)

        # Audit regression 2: Non-integer count rejected cleanly in abduct_final_size
        sir_v = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_v = SellkeProblem(sir_v, [:S => 5, :I => 1, :R => 0], (0.0, Inf), [:β => 0.5, :γ => 0.25, :N => 6.0])
        @test_throws ArgumentError abduct_final_size(prob_v, 2.5; n_particles = 10)
        @test_throws ArgumentError abduct_final_size(prob_v, 2.5; obs_model = BinomialReporting(0.5), n_particles = 10)

        # Audit regression 3: Exact self-hazard exclusion at small N=2 (S0=1, I0=1)!
        # With S0=1, I0=1, there is NO spillover possible (NIE == 0 identically!) because the
        # single susceptible's own infectious period cannot infect itself!
        prob_s1 = SellkeProblem(sir_v, [:S => 1, :I => 1, :R => 0], (0.0, Inf), [:β => 0.8, :γ => 0.2, :N => 2.0])
        dec_s1 = decompose_direct_indirect(prob_s1; coverage = 1.0, ve_sus = 0.5, n_replicates = 200, seed = 19)
        @test dec_s1.natural_indirect_effect == 0.0
        @test isapprox(dec_s1.total_effect, dec_s1.natural_direct_effect; atol = 1e-14)
        @test dec_s1.strata.indirectly_protected == 0.0
        @test dec_s1.strata.defier == 0.0

        # Audit regression 4: Intrinsic [susceptibility] heterogeneity supported in decompose_direct_indirect
        sir_het = @sellke_network begin
            @parameters β γ N
            @species S(t) [susceptibility = Gamma(2.0, 0.5)] I(t) R(t)
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_het = SellkeProblem(sir_het, [:S => 40, :I => 2, :R => 0], (0.0, Inf),
                                 [:β => 0.7, :γ => 0.25, :N => 42.0])
        dec_het = decompose_direct_indirect(prob_het; coverage = 0.5, ve_sus = 0.6,
                                            n_replicates = 120, seed = 23)
        @test dec_het.max_identity_error < 1e-14
        @test dec_het.untreated.nde == 0.0
        @test dec_het.strata.defier == 0.0
        @test dec_het.total_effect < 0.0

        # Audit regression 5: Network abduction reports NaN log_evidence (measure-zero continuous path)
        sir_n = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        g3 = path_graph(3)
        p_n3 = SellkeProblem(sir_n, [:S => 2, :I => 1, :R => 0], (0.0, 20.0), [:β => 0.4, :γ => 0.25])
        abd_n3 = abduct_network_trajectory(p_n3, NetworkContact(g3), [0.0, 1.0, Inf], [3.0, 4.0, Inf]; n_draws = 5)
        @test isnan(abd_n3.log_evidence)
    end

end
