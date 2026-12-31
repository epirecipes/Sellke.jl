using Test
using Distributions
using Random
using Statistics
using Sellke

# Independent brute-force 3^N exact HMM oracle supporting arbitrary step-indexed
# observations AND step-indexed real-time node isolations (D_t applied strictly on t -> t + 1).
function _exact_delayed_hmm_oracle(P::Matrix{Float64}, rec::Vector{Float64},
                                   founders::Vector{Int}, K::Int,
                                   obs_by_step::Vector{Vector{Sellke.Experimental.IndividualTestObs}},
                                   iso_by_step::Vector{BitVector})
    N = size(P, 1)
    n_states = 3^N
    # Decode/encode base-3 states: 0=S, 1=I, 2=R
    decode = Matrix{Int8}(undef, N, n_states)
    for idx in 1:n_states
        v = idx - 1
        for i in 1:N
            decode[i, idx] = Int8(v % 3)
            v ÷= 3
        end
    end

    # Initial distribution
    init_state = 1
    for f in founders
        init_state += 3^(f - 1)  # S(0) -> I(1)
    end
    dist = zeros(Float64, n_states)
    dist[init_state] = 1.0
    log_ev = 0.0

    for k in 0:K
        if k > 0
            # Transition k-1 -> k under iso_by_step[k] (cumulative isolations active during k-1 -> k)
            iso = iso_by_step[k]
            next_dist = zeros(Float64, n_states)
            for s_idx in 1:n_states
                ps = dist[s_idx]
                ps <= 0.0 && continue
                # Precompute per-node next-state probabilities given state s_idx
                p0 = Vector{Float64}(undef, N)
                p1 = Vector{Float64}(undef, N)
                p2 = Vector{Float64}(undef, N)
                for i in 1:N
                    xi = decode[i, s_idx]
                    if xi == 0
                        if iso[i]
                            p0[i] = 1.0; p1[i] = 0.0; p2[i] = 0.0
                        else
                            q_surv = 1.0
                            for j in 1:N
                                if !iso[j] && decode[j, s_idx] == 1 && P[i, j] > 0.0
                                    q_surv *= (1.0 - P[i, j])
                                end
                            end
                            p0[i] = q_surv; p1[i] = 1.0 - q_surv; p2[i] = 0.0
                        end
                    elseif xi == 1
                        p0[i] = 0.0; p1[i] = 1.0 - rec[i]; p2[i] = rec[i]
                    else
                        p0[i] = 0.0; p1[i] = 0.0; p2[i] = 1.0
                    end
                end
                for t_idx in 1:n_states
                    tp = 1.0
                    for i in 1:N
                        ti = decode[i, t_idx]
                        tp *= (ti == 0 ? p0[i] : (ti == 1 ? p1[i] : p2[i]))
                        tp == 0.0 && break
                    end
                    if tp > 0.0
                        next_dist[t_idx] += ps * tp
                    end
                end
            end
            dist = next_dist
        end

        # Assimilate observations collected at step k
        for o in obs_by_step[k + 1]
            ls, li, lr = o.likelihood
            for idx in 1:n_states
                dist[idx] <= 0.0 && continue
                xi = decode[o.node, idx]
                dist[idx] *= (xi == 0 ? ls : (xi == 1 ? li : lr))
            end
            Z = sum(dist)
            if Z <= 0.0
                return (S = fill(NaN, N), I = fill(NaN, N), R = fill(NaN, N), log_evidence = -Inf)
            end
            log_ev += log(Z)
            dist ./= Z
        end
    end

    S = zeros(Float64, N); I = zeros(Float64, N); R = zeros(Float64, N)
    for idx in 1:n_states
        p = dist[idx]
        p <= 0.0 && continue
        for i in 1:N
            xi = decode[i, idx]
            if xi == 0
                S[i] += p
            elseif xi == 1
                I[i] += p
            else
                R[i] += p
            end
        end
    end
    return (S = S, I = I, R = R, log_evidence = log_ev)
end

@testset "ADR-014 Extension: Lag-Aware RBPF/SMC² & Realistic Delayed Surveillance" begin
    Exp = Sellke.Experimental

    # -----------------------------------------------------------------------
    # 1. Namespace isolation
    # -----------------------------------------------------------------------
    @testset "1. Experimental namespace isolation" begin
        for sym in (:LagAwareRBPF, :LagAwareSMC2, :commit_finalized!, :max_turnaround_delay)
            @test !(sym in names(Sellke))
            @test sym in names(Exp)
        end
    end

    # -----------------------------------------------------------------------
    # 2. Exact 3^N Delayed-HMM Oracle Parity for LagAwareRBPF
    # -----------------------------------------------------------------------
    @testset "2. LagAwareRBPF exact 3^N oracle parity (fixed delay, stochastic delay, causal isolation)" begin
        P4 = [0.0 0.45 0.0  0.30;
              0.45 0.0 0.40 0.0;
              0.0 0.40 0.0  0.50;
              0.30 0.0 0.50 0.0]
        rec4 = [0.25, 0.20, 0.30, 0.25]

        # 2a. Fixed delay d = 2 with delayed isolation applied at step 3 -> 4 (NOT retroactively at step 1!)
        # Collected obs:
        #   step 1: node 2 positive -> released at step 3 (triggers isolation of node 2 at step 3 -> 4)
        #   step 2: node 3 negative -> released at step 4
        #   step 3: node 4 positive -> released at step 5
        o1 = Exp.IndividualTestObs(1, 2, true;  sensitivity = 0.9, specificity = 0.95)
        o2 = Exp.IndividualTestObs(2, 3, false; sensitivity = 0.9, specificity = 0.95)
        o3 = Exp.IndividualTestObs(3, 4, true;  sensitivity = 0.9, specificity = 0.95)

        obs_oracle = [Exp.IndividualTestObs[], [o1], [o2], [o3], Exp.IndividualTestObs[], Exp.IndividualTestObs[]]
        iso_none = falses(4)
        iso_n2   = BitVector([false, true, false, false])
        # iso_by_step[t] applies to transition (t-1) -> t:
        # 0->1: none, 1->2: none, 2->3: none, 3->4: {2}, 4->5: {2}
        iso_oracle = [iso_none, iso_none, iso_none, iso_n2, iso_n2]
        ex = _exact_delayed_hmm_oracle(P4, rec4, [1], 5, obs_oracle, iso_oracle)

        # Single high-particle LagAwareRBPF run matches exact marginals
        f_hi = Exp.LagAwareRBPF(P4, rec4, [1]; max_delay = 2, n_particles = 1024)
        rng_hi = MersenneTwister(8101)
        for k in 0:5
            k > 0 && Exp.step_predict!(f_hi, rng_hi)
            if k == 3
                Exp.assimilate_tests!(f_hi, [o1], rng_hi; isolate_nodes = [2])
            elseif k == 4
                Exp.assimilate_tests!(f_hi, [o2], rng_hi)
            elseif k == 5
                Exp.assimilate_tests!(f_hi, [o3], rng_hi)
            else
                Exp.assimilate_tests!(f_hi, Exp.IndividualTestObs[], rng_hi)
            end
        end
        m_hi = Exp.posterior_marginals(f_hi)
        @test maximum(abs.(m_hi.S .- ex.S)) < 0.03
        @test maximum(abs.(m_hi.I .- ex.I)) < 0.03
        @test maximum(abs.(m_hi.R .- ex.R)) < 0.03
        @test f_hi.committed_step == 2  # step 5 still open until commit_finalized! or step_predict!
        cf_hi = Exp.commit_finalized!(f_hi, rng_hi)
        @test cf_hi.committed_step == 3
        @test f_hi.committed_step == 3
        @test f_hi.isolated == iso_n2

        # Unbiased marginal likelihood across 60 independent replicates
        n_rep = 60
        z_est = Vector{Float64}(undef, n_rep)
        for r in 1:n_rep
            fr = Exp.LagAwareRBPF(P4, rec4, [1]; max_delay = 2, n_particles = 64)
            rng_r = MersenneTwister(8200 + r)
            for k in 0:5
                k > 0 && Exp.step_predict!(fr, rng_r)
                if k == 3
                    Exp.assimilate_tests!(fr, [o1], rng_r; isolate_nodes = [2])
                elseif k == 4
                    Exp.assimilate_tests!(fr, [o2], rng_r)
                elseif k == 5
                    Exp.assimilate_tests!(fr, [o3], rng_r)
                else
                    Exp.assimilate_tests!(fr, Exp.IndividualTestObs[], rng_r)
                end
            end
            z_est[r] = exp(fr.live_filt.log_evidence)
        end
        z_ex = exp(ex.log_evidence)
        @test abs(mean(z_est) - z_ex) < 3.5 * std(z_est) / sqrt(n_rep)

        # 2b. Out-of-order stochastic turnaround arrivals (step-2 arrives BEFORE late step-1!)
        o1a = Exp.IndividualTestObs(1, 2, false; sensitivity = 0.9, specificity = 0.95)  # arrives at step 1 (lag 0)
        o2a = Exp.IndividualTestObs(2, 3, true;  sensitivity = 0.9, specificity = 0.95)  # arrives at step 2 (lag 0)
        o1b = Exp.IndividualTestObs(1, 4, true;  sensitivity = 0.9, specificity = 0.95)  # arrives at step 3 (lag 2!)
        o3a = Exp.IndividualTestObs(3, 2, true;  sensitivity = 0.9, specificity = 0.95)  # arrives at step 3 (lag 0)

        obs_ooo = [Exp.IndividualTestObs[], [o1a, o1b], [o2a], [o3a]]
        iso_ooo = [iso_none, iso_none, iso_none]
        ex_ooo = _exact_delayed_hmm_oracle(P4, rec4, [1], 3, obs_ooo, iso_ooo)

        f_ooo = Exp.LagAwareRBPF(P4, rec4, [1]; max_delay = 2, n_particles = 1024)
        rng_ooo = MersenneTwister(8301)
        Exp.assimilate_tests!(f_ooo, Exp.IndividualTestObs[], rng_ooo)
        Exp.step_predict!(f_ooo, rng_ooo)
        Exp.assimilate_tests!(f_ooo, [o1a], rng_ooo)
        Exp.step_predict!(f_ooo, rng_ooo)
        Exp.assimilate_tests!(f_ooo, [o2a], rng_ooo)
        Exp.step_predict!(f_ooo, rng_ooo)
        Exp.assimilate_tests!(f_ooo, [o1b, o3a], rng_ooo)  # out-of-order arrival!

        m_ooo = Exp.posterior_marginals(f_ooo)
        @test maximum(abs.(m_ooo.S .- ex_ooo.S)) < 0.03
        @test maximum(abs.(m_ooo.I .- ex_ooo.I)) < 0.03
        @test abs(f_ooo.live_filt.log_evidence - ex_ooo.log_evidence) < 0.08

        # 2c. Exact causal non-retroactive isolation on deterministic chain 1 -> 2 -> 3
        P_det = [0.0 0.0 0.0;
                 1.0 0.0 0.0;
                 0.0 1.0 0.0]
        rec_det = zeros(3)
        f_det = Exp.LagAwareRBPF(P_det, rec_det, [1]; max_delay = 2, n_particles = 16)
        rng_det = MersenneTwister(8401)
        for k in 0:3
            k > 0 && Exp.step_predict!(f_det, rng_det)
            if k == 3
                Exp.assimilate_tests!(f_det,
                    [Exp.IndividualTestObs(1, 2, true; sensitivity = 0.95, specificity = 0.99)],
                    rng_det; isolate_nodes = [2])
            else
                Exp.assimilate_tests!(f_det, Exp.IndividualTestObs[], rng_det)
            end
        end
        # Node 2 was NOT isolated during 1 -> 2, so node 3 MUST have P(I) == 1.0!
        m_det = Exp.posterior_marginals(f_det)
        @test isapprox(m_det.I[3], 1.0; atol = 1e-12)
        @test f_det.isolated == BitVector([false, true, false])

        # 2d. Zero-delay parity: LagAwareRBPF(max_delay=0) matches OnlineRBPFSurveillance bit-for-bit
        f_z0 = Exp.LagAwareRBPF(P4, rec4, [1]; max_delay = 0, n_particles = 32)
        f_on = Exp.OnlineRBPFSurveillance(P4, rec4, [1]; n_particles = 32)
        rng1 = MersenneTwister(8501); rng2 = MersenneTwister(8501)
        for k in 0:3
            if k > 0
                Exp.step_predict!(f_z0, rng1)
                Exp.step_predict!(f_on, rng2)
            end
            obs_k = k == 1 ? [o1] : (k == 2 ? [o2] : Exp.IndividualTestObs[])
            iso_k = k == 1 ? [2] : Int[]
            Exp.assimilate_tests!(f_z0, obs_k, rng1; isolate_nodes = iso_k)
            Exp.assimilate_tests!(f_on, obs_k, rng2; isolate_nodes = iso_k)
        end
        @test f_z0.live_filt.log_evidence == f_on.log_evidence
        @test Exp.posterior_marginals(f_z0) == Exp.posterior_marginals(f_on)
    end

    # -----------------------------------------------------------------------
    # 3. Exact Quadrature Oracle Validation for LagAwareSMC2 (Zero Re-Weight Bias!)
    # -----------------------------------------------------------------------
    @testset "3. LagAwareSMC2 exact marginal evidence & posterior mean under fixed + stochastic lag" begin
        A3 = [0.0 1.0 0.0;
              1.0 0.0 1.0;
              0.0 1.0 0.0]
        rec3 = fill(0.25, 3)
        α_e, β_e = 2.0, 2.0

        # Stochastic-lag observations:
        #   step 1: node 2 positive -> arrives at step 3 (lag 2, triggers commit of step 1!)
        #   step 2: node 3 positive -> arrives at step 2 (lag 0, early lookahead!)
        #   step 3: node 2 negative -> arrives at step 3 (lag 0, early lookahead!)
        os1 = Exp.IndividualTestObs(1, 2, true;  sensitivity = 0.9, specificity = 0.95)
        os2 = Exp.IndividualTestObs(2, 3, true;  sensitivity = 0.9, specificity = 0.95)
        os3 = Exp.IndividualTestObs(3, 2, false; sensitivity = 0.9, specificity = 0.95)
        obs_all = [Exp.IndividualTestObs[], [os1], [os2], [os3]]
        iso_all = [falses(3), falses(3), falses(3)]

        # Exact 1D midpoint quadrature over p_edge ~ Beta(2, 2) using exact 3^N HMM oracle
        n_q = 400
        h_q = 1.0 / n_q
        z_exact_marg = 0.0
        e_pe_num = 0.0
        d_beta = Beta(α_e, β_e)
        for q in 1:n_q
            pe = (q - 0.5) * h_q
            ex_q = _exact_delayed_hmm_oracle(pe .* A3, rec3, [1], 3, obs_all, iso_all)
            w_q = pdf(d_beta, pe) * exp(ex_q.log_evidence) * h_q
            z_exact_marg += w_q
            e_pe_num += pe * w_q
        end
        pe_post_exact = e_pe_num / z_exact_marg

        # Run LagAwareSMC2 with max_delay = 2
        smc2 = Exp.LagAwareSMC2(A3, [1];
                                max_delay = 2, n_theta = 160, n_state = 32,
                                p_edge_prior = (α_e, β_e), fixed_rec = rec3,
                                ess_theta_threshold = 0.5, rejuvenate_steps = 1,
                                seed = 8601)
        rng_s = MersenneTwister(8602)
        Exp.assimilate_tests!(smc2, Exp.IndividualTestObs[], rng_s)
        Exp.step_predict!(smc2, rng_s)
        Exp.assimilate_tests!(smc2, Exp.IndividualTestObs[], rng_s)
        Exp.step_predict!(smc2, rng_s)
        # Early step-2 observation arrives in lookahead window while step 2 is still open!
        r2 = Exp.assimilate_tests!(smc2, [os2], rng_s)
        @test r2.committed_step == -1
        # Committed backbone still at step 0 with 0 observations -> committed log_evidence == 0.0
        @test smc2.committed_smc2.log_evidence == 0.0
        @test smc2.live_log_evidence < 0.0  # live cloud ALREADY assimilated early os2!

        Exp.step_predict!(smc2, rng_s)     # closes step 2 -> commits step 0!
        @test smc2.committed_step == 0
        # At step 3: step-1 test arrives AND step-3 test arrives in lookahead; then commit_finalized! commits step 1!
        r3 = Exp.assimilate_tests!(smc2, [os1, os3], rng_s)
        @test !r3.collapsed
        cf3 = Exp.commit_finalized!(smc2, rng_s)
        @test cf3.committed_step == 1

        pp = Exp.smc2_parameter_posterior(smc2)
        @test pp.param_names == [:p_edge]
        @test abs(pp.mean[1] - pe_post_exact) < 0.04
        @test abs(exp(smc2.live_log_evidence) - z_exact_marg) < 0.12 * z_exact_marg

        # Duplicate-grouped BALD inside LagAwareSMC2: identical parameters -> exact 0 param_info_gain!
        smc2_dup = Exp.LagAwareSMC2(A3, [1]; max_delay = 1, n_theta = 8, n_state = 8,
                                    fixed_rec = rec3, seed = 8650)
        smc2_dup.committed_smc2.thetas .= smc2_dup.committed_smc2.thetas[:, 1]
        Exp.step_predict!(smc2_dup, MersenneTwister(8651))
        sc_dup = Exp.node_risk_scores(smc2_dup)
        @test all(x -> abs(x) <= 1e-14, sc_dup.param_info_gain)
        sc_live = Exp.node_risk_scores(smc2)
        @test all(i -> 0.0 <= sc_live.param_info_gain[i] <= sc_live.info_gain[i] + 1e-14, 1:3)
    end

    # -----------------------------------------------------------------------
    # 4. IndividualTestingChannel stochastic delay_weights, drop_prob & CRN
    # -----------------------------------------------------------------------
    @testset "4. IndividualTestingChannel stochastic lag, specimen loss & CRN decoupling" begin
        P6 = zeros(Float64, 6, 6)
        for i in 1:5; P6[i + 1, i] = 0.5; P6[i, i + 1] = 0.5; end
        rec6 = fill(0.2, 6)

        # 4a. Conservation: collected == released + pending + dropped
        epi = Exp.NetworkSIRMachine(P6, rec6, [1]; init_seed = 8701)
        obs = Exp.IndividualTestingChannel(; sensitivity = 0.9, specificity = 0.98,
                                           delay_weights = [0.25, 0.50, 0.25],
                                           drop_prob = 0.25)
        @test Exp.max_turnaround_delay(obs) == 2
        ctrl = Exp.DelayedTriageController(6; budget = 2, test_steps = 1:8)
        tr = Exp.run_dual_trajectory(epi, obs, ctrl, 8;
                                     epi_seed = 8701, obs_seed = 8702, ctrl_seed = 8703)
        for k in 0:8
            os = tr.obs_states[k + 1]
            @test os.tests_collected == os.results_released + os.pending_in_lab + os.specimens_dropped
        end
        @test tr.obs_states[end].tests_collected == 16
        @test tr.obs_states[end].specimens_dropped >= 1

        # 4b. drop_prob = 1.0 drops every specimen cleanly
        obs_all_drop = Exp.IndividualTestingChannel(; delay_weights = [0.5, 0.5], drop_prob = 1.0)
        tr_drop = Exp.run_dual_trajectory(Exp.NetworkSIRMachine(P6, rec6, [1]; init_seed = 8701),
                                          obs_all_drop,
                                          Exp.DelayedTriageController(6; budget = 2, test_steps = 1:4),
                                          4; epi_seed = 8701, obs_seed = 8702, ctrl_seed = 8703)
        @test tr_drop.obs_states[end].tests_collected == 8
        @test tr_drop.obs_states[end].specimens_dropped == 8
        @test tr_drop.obs_states[end].results_released == 0
        @test tr_drop.obs_states[end].pending_in_lab == 0

        # 4c. CRN assay decoupling: same epidemic + same tests, different delay_weights ->
        #     identical assay outcomes on every (step, node) test!
        ch_a = Exp.IndividualTestingChannel(; sensitivity = 0.8, specificity = 0.9,
                                            delay_weights = [1.0, 0.0, 0.0], drop_prob = 0.0)
        ch_b = Exp.IndividualTestingChannel(; sensitivity = 0.8, specificity = 0.9,
                                            delay_weights = [0.0, 0.0, 1.0], drop_prob = 0.0)
        m_a = Exp.NetworkSIRMachine(P6, rec6, [1]; init_seed = 8710)
        m_b = Exp.NetworkSIRMachine(P6, rec6, [1]; init_seed = 8710)
        ctrl_a = Exp.DelayedTriageController(6; budget = 2, test_steps = 1:4, isolate_positive = false)
        ctrl_b = Exp.DelayedTriageController(6; budget = 2, test_steps = 1:4, isolate_positive = false)
        tr_a = Exp.run_dual_trajectory(m_a, ch_a, ctrl_a, 6; epi_seed = 8710, obs_seed = 8711, ctrl_seed = 8712)
        tr_b = Exp.run_dual_trajectory(m_b, ch_b, ctrl_b, 6; epi_seed = 8710, obs_seed = 8711, ctrl_seed = 8712)
        # Step k release of ch_a equals step k+2 release of ch_b identically!
        for k in 1:4
            @test tr_a.observations[k + 1].outcomes == tr_b.observations[k + 3].outcomes
            @test [o.node for o in tr_a.observations[k + 1].tests] == [o.node for o in tr_b.observations[k + 3].tests]
        end
    end

    # -----------------------------------------------------------------------
    # 5. Closed-Loop DualTrajectory Integration: Delayed RBPF, Delayed SMC²,
    #    exclude_pending, :posterior_threshold & Keyed CRN Counterfactuals
    # -----------------------------------------------------------------------
    @testset "5. Closed-loop delayed RBPF/SMC², exclude_pending & posterior-threshold isolation" begin
        N = 10
        A = zeros(Float64, N, N)
        for i in 1:(N - 1); A[i + 1, i] = 1.0; A[i, i + 1] = 1.0; end
        A[4, 1] = 1.0; A[1, 4] = 1.0
        A[8, 5] = 1.0; A[5, 8] = 1.0
        P = 0.45 .* A
        rec = fill(0.22, N)

        # 5a. Lag-aware RBPFTestIsolateController with stochastic lag + drop_prob + exclude_pending
        epi_r = Exp.NetworkSIRMachine(P, rec, [1]; init_seed = 8801)
        obs_r = Exp.IndividualTestingChannel(; sensitivity = 0.9, specificity = 0.99,
                                             delay_weights = [0.2, 0.5, 0.3], drop_prob = 0.1)
        ctrl_r = Exp.RBPFTestIsolateController(P, rec, [1];
                                               budget = 2, policy = :max_downstream_risk,
                                               sensitivity = 0.9, specificity = 0.99,
                                               max_delay = 2, exclude_pending = true,
                                               isolation_policy = :posterior_threshold,
                                               isolation_threshold = 0.6,
                                               test_steps = 1:7, n_particles = 64)
        tr_r = Exp.run_dual_trajectory(epi_r, obs_r, ctrl_r, 7;
                                       epi_seed = 8801, obs_seed = 8802, ctrl_seed = 8803)
        @test all(b -> b.collapsed_at === nothing, tr_r.belief_states)
        # Exact isolation parity between true epidemic and belief state at every step
        for k in 1:6
            @test tr_r.true_states[k + 2].isolated == tr_r.belief_states[k + 1].isolated
        end
        @test tr_r.belief_states[end].committed_step == 5

        # 5b. Verify exclude_pending never re-swabs an in-flight node under fixed lag d = 2,
        #     and DOES expire dropped swabs after max_delay steps!
        obs_fix2 = Exp.IndividualTestingChannel(; turnaround_delay = 2)
        ctrl_ep = Exp.RBPFTestIsolateController(P, rec, [1];
                                                budget = 2, policy = :max_prob_I,
                                                max_delay = 2, exclude_pending = true,
                                                isolation_policy = :none,
                                                test_steps = 1:5, n_particles = 32)
        tr_ep = Exp.run_dual_trajectory(Exp.NetworkSIRMachine(P, rec, [1]; init_seed = 8810),
                                        obs_fix2, ctrl_ep, 5;
                                        epi_seed = 8810, obs_seed = 8811, ctrl_seed = 8812)
        # Under fixed turnaround_delay = 2, swabs at step k are still pending at step k+1 and k+2
        # (results from step k arrive AFTER choose_test_action at step k+2!)
        for k in 1:3
            u_k  = Set(tr_ep.test_actions[k + 1])
            u_k1 = Set(tr_ep.test_actions[k + 2])
            u_k2 = Set(tr_ep.test_actions[k + 3])
            @test isempty(intersect(u_k, u_k1))
            @test isempty(intersect(u_k, u_k2))
        end

        # Under drop_prob = 1.0, swabs expire once step - s > max_delay so nodes become eligible again
        P3 = [0.0 0.5 0.0; 0.5 0.0 0.5; 0.0 0.5 0.0]
        obs_dr1 = Exp.IndividualTestingChannel(; turnaround_delay = 1, drop_prob = 1.0)
        ctrl_dr1 = Exp.RBPFTestIsolateController(P3, fill(0.2, 3), [1];
                                                 budget = 3, policy = :max_prob_I,
                                                 max_delay = 1, exclude_pending = true,
                                                 isolation_policy = :none,
                                                 test_steps = 1:4, n_particles = 16)
        tr_dr1 = Exp.run_dual_trajectory(Exp.NetworkSIRMachine(P3, fill(0.2, 3), [1]; init_seed = 8820),
                                         obs_dr1, ctrl_dr1, 4;
                                         epi_seed = 8820, obs_seed = 8821, ctrl_seed = 8822)
        @test length(tr_dr1.test_actions[2]) == 3  # step 1: all 3 swabbed
        @test isempty(tr_dr1.test_actions[3])      # step 2: all 3 still within max_delay=1
        @test length(tr_dr1.test_actions[4]) == 3  # step 3: step-1 swabs expired (3 - 1 = 2 > 1) -> eligible again!

        # 5c. :posterior_threshold refuses to isolate an already-recovered delayed positive
        #     when rec = 1.0 (every I at step 0 is guaranteed R by step 1!), whereas
        #     :positive_on_release isolates it on release!
        P2_rec = [0.0 0.0; 0.0 0.0]
        rec2_hi = [1.0, 1.0]
        prior_unc = [0.7 0.3 0.0; 1.0 0.0 0.0]  # P(I_1(0)) = 0.3 < 0.5 -> NOT isolated at step 0!
        # Find a seed where node 1 starts in I under prior_unc, tests positive at step 0,
        # recovers at 0 -> 1, and positive result arrives at step 1 when I_1(1) == 0!
        obs_rec_th = Exp.IndividualTestingChannel(; sensitivity = 0.99, specificity = 0.99, turnaround_delay = 1)
        ctrl_th = Exp.RBPFTestIsolateController(P2_rec, rec2_hi, Int[];
                                                prior = prior_unc,
                                                budget = 1, policy = :max_prob_I,
                                                sensitivity = 0.99, specificity = 0.99,
                                                max_delay = 1,
                                                isolation_policy = :posterior_threshold,
                                                isolation_threshold = 0.5,
                                                test_steps = [0], n_particles = 32)
        # True machine starts node 1 in I deterministically (still compatible with prior_unc support!)
        epi_th = Exp.NetworkSIRMachine(P2_rec, rec2_hi, [1]; init_seed = 8830)
        tr_th = Exp.run_dual_trajectory(epi_th, obs_rec_th, ctrl_th, 2;
                                        epi_seed = 8830, obs_seed = 8831, ctrl_seed = 8832)
        @test length(tr_th.observations[2].positive_nodes) == 1  # positive arrived at step 1
        @test tr_th.belief_states[2].I[1] == 0.0                 # exact belief: already recovered!
        @test !any(tr_th.belief_states[2].isolated)              # no wasted isolation!
        # Contrast: :positive_on_release DOES isolate node 1 at step 1 on release
        obs_rec_pr = Exp.IndividualTestingChannel(; sensitivity = 0.99, specificity = 0.99, turnaround_delay = 1)
        ctrl_pr = Exp.RBPFTestIsolateController(P2_rec, rec2_hi, Int[];
                                                prior = prior_unc,
                                                budget = 1, policy = :max_prob_I,
                                                sensitivity = 0.99, specificity = 0.99,
                                                max_delay = 1,
                                                isolation_policy = :positive_on_release,
                                                test_steps = [0], n_particles = 32)
        tr_pr = Exp.run_dual_trajectory(Exp.NetworkSIRMachine(P2_rec, rec2_hi, [1]; init_seed = 8830),
                                        obs_rec_pr, ctrl_pr, 2;
                                        epi_seed = 8830, obs_seed = 8831, ctrl_seed = 8832)
        @test tr_pr.belief_states[2].isolated == BitVector([true, false])

        # 5d. Lag-aware SMC2TestIsolateController inside run_dual_trajectory
        epi_s = Exp.NetworkSIRMachine(P, rec, [1]; init_seed = 8840)
        obs_s = Exp.IndividualTestingChannel(; sensitivity = 0.9, specificity = 0.99,
                                             delay_weights = [0.3, 0.4, 0.3], drop_prob = 0.1)
        ctrl_s = Exp.SMC2TestIsolateController(A, [1];
                                               budget = 2, policy = :max_param_info_gain,
                                               p_edge_prior = (2.0, 2.0), p_rec_prior = (2.0, 2.0),
                                               max_delay = 2, exclude_pending = true,
                                               isolation_policy = :positive_on_release,
                                               test_steps = 1:6, n_theta = 24, n_state = 16,
                                               init_seed = 8841)
        tr_s = Exp.run_dual_trajectory(epi_s, obs_s, ctrl_s, 6;
                                       epi_seed = 8840, obs_seed = 8842, ctrl_seed = 8843)
        @test tr_s.belief_states[end].committed_step == 4
        @test all(x -> 0.0 < x < 1.0, tr_s.belief_states[end].param_mean)
        for k in 1:5
            @test tr_s.true_states[k + 2].isolated == tr_s.belief_states[k + 1].isolated
        end

        # 5e. Keyed CRN counterfactual comparing delayed triage vs delayed RBPF vs delayed SMC²
        make_epi = s -> Exp.NetworkSIRMachine(P, rec, [1]; init_seed = s)
        scenarios = [
            :triage_2d => (
                s -> Exp.IndividualTestingChannel(; sensitivity = 0.9, specificity = 0.99,
                                                  delay_weights = [0.2, 0.5, 0.3], drop_prob = 0.1),
                s -> Exp.DelayedTriageController(N; budget = 2, test_steps = 1:6),
            ),
            :lag_rbpf_2d => (
                s -> Exp.IndividualTestingChannel(; sensitivity = 0.9, specificity = 0.99,
                                                  delay_weights = [0.2, 0.5, 0.3], drop_prob = 0.1),
                s -> Exp.RBPFTestIsolateController(P, rec, [1]; budget = 2, policy = :max_downstream_risk,
                                                   max_delay = 2, exclude_pending = true,
                                                   test_steps = 1:6, n_particles = 32),
            ),
            :lag_smc2_2d => (
                s -> Exp.IndividualTestingChannel(; sensitivity = 0.9, specificity = 0.99,
                                                  delay_weights = [0.2, 0.5, 0.3], drop_prob = 0.1),
                s -> Exp.SMC2TestIsolateController(A, [1]; budget = 2, policy = :max_downstream_risk,
                                                   max_delay = 2, exclude_pending = true,
                                                   test_steps = 1:6, n_theta = 16, n_state = 12, init_seed = s),
            ),
        ]
        cmp = Exp.compare_surveillance_counterfactuals(make_epi, scenarios, 6,
                                                       tr -> Float64(N - tr.true_states[end].counts.S);
                                                       replicates = 8, base_seed = 8900)
        @test cmp.names == [:triage_2d, :lag_rbpf_2d, :lag_smc2_2d]
        @test all(isfinite, cmp.means)
    end

    # -----------------------------------------------------------------------
    # 6. Validation & Edge-Case Guards
    # -----------------------------------------------------------------------
    @testset "6. Validation & edge-case guards" begin
        P2 = [0.0 0.5; 0.5 0.0]; r2 = [0.2, 0.2]; A2 = [0.0 1.0; 1.0 0.0]

        @test_throws ArgumentError Exp.LagAwareRBPF(P2, r2, [1]; max_delay = -1)
        @test_throws ArgumentError Exp.LagAwareSMC2(A2, [1]; max_delay = -1)
        @test_throws ArgumentError Exp.IndividualTestingChannel(; turnaround_delay = 1, delay_weights = [0.5, 0.5])
        @test_throws ArgumentError Exp.IndividualTestingChannel(; drop_prob = -0.1)
        @test_throws ArgumentError Exp.IndividualTestingChannel(; drop_prob = 1.1)
        @test_throws ArgumentError Exp.RBPFTestIsolateController(P2, r2, [1]; isolation_policy = :bogus)
        @test_throws ArgumentError Exp.RBPFTestIsolateController(P2, r2, [1]; isolation_threshold = 1.5)
        @test_throws ArgumentError Exp.SMC2TestIsolateController(A2, [1]; max_delay = -1)

        # Controller max_delay < channel max_turnaround_delay rejected upfront
        @test_throws ArgumentError Exp.run_dual_trajectory(
            Exp.NetworkSIRMachine(P2, r2, [1]),
            Exp.IndividualTestingChannel(; delay_weights = [0.2, 0.3, 0.5]),  # max_delay = 2
            Exp.RBPFTestIsolateController(P2, r2, [1]; max_delay = 1, n_particles = 16), 3)
        @test_throws ArgumentError Exp.run_dual_trajectory(
            Exp.NetworkSIRMachine(P2, r2, [1]),
            Exp.IndividualTestingChannel(; delay_weights = [0.2, 0.3, 0.5]),
            Exp.SMC2TestIsolateController(A2, [1]; max_delay = 1, n_theta = 8, n_state = 8), 3)

        # Observation older than active lag window rejected cleanly
        f_w = Exp.LagAwareRBPF(P2, r2, [1]; max_delay = 1, n_particles = 16)
        rng_w = MersenneTwister(9001)
        Exp.step_predict!(f_w, rng_w)  # step 1 (committed_step stays -1)
        Exp.step_predict!(f_w, rng_w)  # step 2 (step 0 finalized -> committed_step == 0!)
        @test f_w.committed_step == 0
        @test_throws ArgumentError Exp.assimilate_tests!(
            f_w, [Exp.IndividualTestObs(0, 2, true)], rng_w)

        # Same check for LagAwareSMC2 when step_predict! skips assimilate_tests!
        s_w = Exp.LagAwareSMC2(A2, [1]; max_delay = 1, n_theta = 8, n_state = 8, seed = 9002)
        Exp.step_predict!(s_w, rng_w)
        Exp.step_predict!(s_w, rng_w)
        @test s_w.committed_step == 0
        @test_throws ArgumentError Exp.assimilate_tests!(
            s_w, [Exp.IndividualTestObs(0, 2, true)], rng_w)

        # Codex Audit Regression 1 (CRITICAL): Multiple same-step assimilate_tests! calls
        # with split boundary max-lag observations (and empty-then-real) must succeed cleanly!
        o_b1 = Exp.IndividualTestObs(0, 1, true; sensitivity = 0.9, specificity = 0.95)
        o_b2 = Exp.IndividualTestObs(0, 2, false; sensitivity = 0.9, specificity = 0.95)
        f_split = Exp.LagAwareRBPF(P2, r2, [1]; max_delay = 2, n_particles = 32, ess_threshold = 1.0)
        s_split = Exp.LagAwareSMC2(A2, [1]; max_delay = 2, n_theta = 12, n_state = 12, seed = 9010)
        rng_sp = MersenneTwister(9011)
        for _ in 1:2
            Exp.step_predict!(f_split, rng_sp)
            Exp.step_predict!(s_split, rng_sp)
        end
        # Step k = 2, max_delay = 2 -> boundary lag is step 0!
        # Empty call, then o_b1 (step 0), then o_b2 (step 0) at the SAME step k = 2:
        Exp.assimilate_tests!(f_split, Exp.IndividualTestObs[], rng_sp)
        Exp.assimilate_tests!(f_split, [o_b1], rng_sp)
        r_sp2 = Exp.assimilate_tests!(f_split, [o_b2], rng_sp)
        @test r_sp2.committed_step == -1
        @test isfinite(r_sp2.log_evidence)
        # Codex Audit Regression 4: resampled flag propagates on rebuild when particles diverge!
        # (In ForwardSIR, step 0->1 from deterministic founder [1] is integrated analytically
        #  with zero variance; particles diverge across 1->2 once node 2 is uncertain!)
        Exp.step_predict!(f_split, rng_sp)  # closes step 2 (commits step 0) -> now at step 3!
        @test f_split.committed_step == 0
        @test_throws ArgumentError Exp.assimilate_tests!(f_split, [o_b1], rng_sp)  # step 0 now closed!
        o_late_step2 = Exp.IndividualTestObs(2, 1, true; sensitivity = 0.9, specificity = 0.95)
        r_sp_res = Exp.assimilate_tests!(f_split, [o_late_step2], rng_sp)
        @test r_sp_res.resampled

        Exp.assimilate_tests!(s_split, Exp.IndividualTestObs[], rng_sp)
        Exp.assimilate_tests!(s_split, [o_b1], rng_sp)
        rs2 = Exp.assimilate_tests!(s_split, [o_b2], rng_sp)
        @test rs2.committed_step == -1
        @test isfinite(rs2.log_evidence)
        Exp.commit_finalized!(s_split, rng_sp)
        @test s_split.committed_step == 0

        # Codex Audit Regression 2: Fixed-delay drop_prob = 0.0 vs drop_prob = 0.4 CRN assay coupling
        P4_crn = [0.0 0.5 0.0 0.3; 0.5 0.0 0.5 0.0; 0.0 0.5 0.0 0.5; 0.3 0.0 0.5 0.0]
        r4_crn = fill(0.2, 4)
        tr_d0 = Exp.run_dual_trajectory(
            Exp.NetworkSIRMachine(P4_crn, r4_crn, [1]; init_seed = 9020),
            Exp.IndividualTestingChannel(; sensitivity = 0.75, specificity = 0.85,
                                         turnaround_delay = 1, drop_prob = 0.0),
            Exp.DelayedTriageController(4; budget = 2, test_steps = 1:4, isolate_positive = false),
            5; epi_seed = 9020, obs_seed = 9021, ctrl_seed = 9022)
        tr_dp = Exp.run_dual_trajectory(
            Exp.NetworkSIRMachine(P4_crn, r4_crn, [1]; init_seed = 9020),
            Exp.IndividualTestingChannel(; sensitivity = 0.75, specificity = 0.85,
                                         turnaround_delay = 1, drop_prob = 0.4),
            Exp.DelayedTriageController(4; budget = 2, test_steps = 1:4, isolate_positive = false),
            5; epi_seed = 9020, obs_seed = 9021, ctrl_seed = 9022)
        # Every non-dropped test in tr_dp must have the EXACT same assay outcome as in tr_d0!
        d0_map = Dict{Tuple{Int, Int}, Bool}()
        for y in tr_d0.observations, (o, pos) in zip(y.tests, y.outcomes)
            d0_map[(o.step, o.node)] = pos
        end
        matched_n = 0
        for y in tr_dp.observations, (o, pos) in zip(y.tests, y.outcomes)
            @test d0_map[(o.step, o.node)] == pos
            matched_n += 1
        end
        @test matched_n > 0

        # Codex Audit Regression 3: Trailing-zero delay_weights don't inflate max_turnaround_delay
        ch_tz = Exp.IndividualTestingChannel(; delay_weights = [1.0, 0.0, 0.0])
        @test Exp.max_turnaround_delay(ch_tz) == 0
        tr_tz = Exp.run_dual_trajectory(
            Exp.NetworkSIRMachine(P2, r2, [1]; init_seed = 9030),
            ch_tz,
            Exp.RBPFTestIsolateController(P2, r2, [1]; max_delay = 0, n_particles = 16), 2)
        @test length(tr_tz.steps) == 3

        # Codex Audit Regression 5: Direct OnlineSMC2Surveillance isolate_nodes! deduplicates batch_history
        s_dir = Exp.OnlineSMC2Surveillance(A2, [1]; n_theta = 8, n_state = 8, seed = 9040)
        n_b0 = length(s_dir.batch_history[1])
        Exp.isolate_nodes!(s_dir, [2])
        @test length(s_dir.batch_history[1]) == n_b0 + 1
        Exp.isolate_nodes!(s_dir, [2])  # already isolated -> no duplicate batch!
        @test length(s_dir.batch_history[1]) == n_b0 + 1

        # Codex Audit Regression 6: IndividualTestingChannel rejects repeated/out-of-order steps
        ch_seq = Exp.IndividualTestingChannel(; turnaround_delay = 1)
        m_seq = Exp.NetworkSIRMachine(P2, r2, [1]; init_seed = 9050)
        snap0 = Exp.read_true_state(m_seq)
        Exp.observe_step!(ch_seq, snap0, [1], MersenneTwister(1))
        @test_throws ArgumentError Exp.observe_step!(ch_seq, snap0, [1], MersenneTwister(2))
        @test ch_seq.tests_collected == 1  # untouched by rejected call!

        # allow_misspecified_assay = true with delayed channel
        obs_md = Exp.IndividualTestingChannel(; sensitivity = 0.75, specificity = 0.90,
                                              delay_weights = [0.5, 0.5])
        ctrl_md = Exp.RBPFTestIsolateController(P2, r2, [1];
                                                sensitivity = 0.95, specificity = 0.99,
                                                max_delay = 1, allow_misspecified_assay = true,
                                                n_particles = 16)
        tr_md = Exp.run_dual_trajectory(Exp.NetworkSIRMachine(P2, r2, [1]), obs_md, ctrl_md, 3)
        @test length(tr_md.steps) == 4
    end
end
