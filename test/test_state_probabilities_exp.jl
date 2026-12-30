using Test
using Statistics
using Random
using Sellke

@testset "Experimental State Probabilities — Sharkey Closures, Cutset-DMP & RBPF" begin
    Exp = Sellke.Experimental

    # Helper graphs
    # Diamond: 1 -> 2 -> {3, 4} -> 5 (undirected cycle 2-3-5-4-2)
    function make_diamond(p::Float64 = 0.5)
        P = zeros(Float64, 5, 5)
        P[2, 1] = p
        P[3, 2] = p
        P[4, 2] = p
        P[5, 3] = p
        P[5, 4] = p
        return P
    end

    # Loopcase: bidirectional triangle 1 <-> 2 <-> 3 <-> 1
    function make_loopcase(p::Float64 = 0.4)
        P = zeros(Float64, 3, 3)
        P[2, 1] = p; P[1, 2] = p
        P[3, 2] = p; P[2, 3] = p
        P[1, 3] = p; P[3, 1] = p
        return P
    end

    # Helper: extract node marginals from Sellke.ExactCTMCOracle
    function ctmc_node_marginals(W, γ, founders, times)
        oracle = build_network_sir_ctmc_oracle(W, γ, founders)
        N = size(W, 1)
        n_t = length(times)
        S = zeros(Float64, n_t, N)
        I = zeros(Float64, n_t, N)
        R = zeros(Float64, n_t, N)
        for (ti, t) in enumerate(times)
            p = t == 0.0 ?
                [idx == oracle.initial_index ? 1.0 : 0.0 for idx in 1:length(oracle.states)] :
                ctmc_transient(oracle, t)
            for (idx, prob) in enumerate(p)
                prob == 0.0 && continue
                st = oracle.states[idx]
                for i in 1:N
                    if st[i] == 0
                        S[ti, i] += prob
                    elseif st[i] == 1
                        I[ti, i] += prob
                    else
                        R[ti, i] += prob
                    end
                end
            end
        end
        return (S = S, I = I, R = R)
    end

    # -----------------------------------------------------------------------
    # 1. Namespace isolation
    # -----------------------------------------------------------------------
    @testset "1. Experimental namespace isolation" begin
        for sym in (:SharkeySolution, :sharkey_node_ode, :sharkey_pair_ode,
                    :sharkey_discrete_node, :sharkey_discrete_dmp,
                    :sharkey_bias_audit, :sharkey_ct_bias_audit,
                    :ForwardSIR, :CTForwardSIR,
                    :find_ancestral_cutset, :cutset_dmp_estimate,
                    :IndividualTestObs, :RBPFResult,
                    :rbpf_filter, :bootstrap_sir_filter)
            @test !(sym in names(Sellke))
            @test sym in names(Exp)
        end
    end

    # -----------------------------------------------------------------------
    # 2. Prototype 1: Sharkey (2008) Continuous & Discrete Closures
    # -----------------------------------------------------------------------
    @testset "2. Sharkey (2008) continuous-time node vs pair ODEs" begin
        # 2a. 3-node bidirectional path (tree): pair closure is EXACT!
        W_path = [0.0 0.7 0.0;
                  0.9 0.0 0.6;
                  0.0 0.8 0.0]
        γ_path = [0.4, 0.5, 0.3]
        ts = [0.0, 0.5, 1.0, 2.0, 3.5]
        exact = ctmc_node_marginals(W_path, γ_path, [1], ts)
        pair_sol = Exp.sharkey_pair_ode(W_path, γ_path, [1], (0.0, 3.5); dt = 0.005, saveat = ts)
        node_sol = Exp.sharkey_node_ode(W_path, γ_path, [1], (0.0, 3.5); dt = 0.005, saveat = ts)

        @test pair_sol.closure === :pair_ode
        @test node_sol.closure === :node_ode
        @test maximum(abs.(pair_sol.S .- exact.S)) < 1e-6
        @test maximum(abs.(pair_sol.I .- exact.I)) < 1e-6
        @test maximum(abs.(pair_sol.R .- exact.R)) < 1e-6
        @test maximum(abs.(pair_sol.S .+ pair_sol.I .+ pair_sol.R .- 1.0)) < 1e-12
        # Node closure (NIMFA) overestimates infection (underestimates S) on trees
        @test maximum(abs.(node_sol.S .- exact.S)) > 1e-2
        @test node_sol.S[end, 2] < exact.S[end, 2]
        @test node_sol.S[end, 3] < exact.S[end, 3]

        # 2b. 4-node star graph (tree): pair closure is EXACT!
        W_star = zeros(Float64, 4, 4)
        for j in 2:4
            W_star[1, j] = 0.5; W_star[j, 1] = 0.7
        end
        γ_star = [0.4, 0.6, 0.5, 0.3]
        ex_star = ctmc_node_marginals(W_star, γ_star, [2], ts)
        pr_star = Exp.sharkey_pair_ode(W_star, γ_star, [2], (0.0, 3.5); dt = 0.005, saveat = ts)
        @test maximum(abs.(pr_star.S .- ex_star.S)) < 1e-6
        @test maximum(abs.(pr_star.I .- ex_star.I)) < 1e-6
        @test maximum(abs.(pr_star.R .- ex_star.R)) < 1e-6

        # 2c. Cyclic triangle (loopcase): pair & triangle-closure beat node closure
        W_tri = [0.0 0.8 0.8;
                 0.8 0.0 0.8;
                 0.8 0.8 0.0]
        γ_tri = [0.5, 0.5, 0.5]
        ex_tri = ctmc_node_marginals(W_tri, γ_tri, [1], ts)
        nd_tri = Exp.sharkey_node_ode(W_tri, γ_tri, [1], (0.0, 3.5); dt = 0.005, saveat = ts)
        pr_tri = Exp.sharkey_pair_ode(W_tri, γ_tri, [1], (0.0, 3.5); dt = 0.005, saveat = ts)
        kw_tri = Exp.sharkey_pair_ode(W_tri, γ_tri, [1], (0.0, 3.5); dt = 0.005, saveat = ts,
                                      triangle_closure = true)
        @test kw_tri.closure === :pair_triangle_ode
        @test maximum(abs.(kw_tri.S .+ kw_tri.I .+ kw_tri.R .- 1.0)) < 1e-11
        err_node = maximum(abs.(nd_tri.S .- ex_tri.S))
        err_pair = maximum(abs.(pr_tri.S .- ex_tri.S))
        err_kw   = maximum(abs.(kw_tri.S .- ex_tri.S))
        @test err_pair < err_node
        @test err_kw < err_node
    end

    @testset "3. Discrete-time Sharkey node vs exact tree DMP" begin
        # 4-node bidirectional tree with multi-step recovery (rec < 1) and uncertain prior
        P_tree = zeros(Float64, 4, 4)
        P_tree[2, 1] = 0.5; P_tree[1, 2] = 0.4
        P_tree[3, 2] = 0.6; P_tree[2, 3] = 0.3
        P_tree[4, 2] = 0.45; P_tree[2, 4] = 0.55
        rec_tree = [0.35, 0.4, 0.5, 0.3]
        prior_tree = [0.3 0.6 0.1;
                      0.8 0.2 0.0;
                      1.0 0.0 0.0;
                      0.9 0.1 0.0]

        ex = Exp.exact_discrete_sir_states(P_tree, rec_tree, Int[], 6; prior = prior_tree)
        dmp = Exp.sharkey_discrete_dmp(P_tree, rec_tree, Int[], 6; prior = prior_tree)
        nd  = Exp.sharkey_discrete_node(P_tree, rec_tree, Int[], 6; prior = prior_tree)

        @test dmp.closure === :discrete_dmp
        @test nd.closure === :discrete_node
        # Exact to machine precision on arbitrary multi-step trees with uncertain priors!
        @test maximum(abs.(dmp.S .- ex.S)) < 1e-13
        @test maximum(abs.(dmp.I .- ex.I)) < 1e-13
        @test maximum(abs.(dmp.R .- ex.R)) < 1e-13
        # Node closure has clear bias on multi-step trees
        @test maximum(abs.(nd.S .- ex.S)) > 1e-2
    end

    # -----------------------------------------------------------------------
    # 3. Prototype 2: ForwardSIR, CTForwardSIR & Exact Cutset-DMP
    # -----------------------------------------------------------------------
    @testset "4. ForwardSIR & CTForwardSIR exact unbiasedness & variance reduction" begin
        # 4a. Diamond with g = 1: exact Pr(X_5(3) = I) = 7/32 = 0.21875
        P_dia = make_diamond(0.5)
        rec_1 = ones(Float64, 5)
        ex_dia = Exp.exact_discrete_sir_states(P_dia, rec_1, [1], 3)
        @test isapprox(ex_dia.I[4, 5], 7 / 32; atol = 1e-14)

        fwd_dia = Exp.forward_sir_estimate(P_dia, rec_1, [1], 3; replicates = 6000, seed = 42)
        pln_dia = Exp.plain_discrete_sir_estimate(P_dia, rec_1, [1], 3; replicates = 6000, seed = 42)
        @test abs(fwd_dia.I[4, 5] - ex_dia.I[4, 5]) < 3.5 * max(fwd_dia.se_I[4, 5], 1e-3)
        @test abs(pln_dia.I[4, 5] - ex_dia.I[4, 5]) < 3.5 * max(pln_dia.se_I[4, 5], 1e-3)
        # ForwardSIR strictly reduces variance over plain indicator MC
        @test fwd_dia.se_I[4, 5] < pln_dia.se_I[4, 5]

        # 4b. Loopcase with multi-step recovery (rec = 0.4) & uncertain prior
        P_loop = make_loopcase(0.45)
        rec_loop = [0.4, 0.35, 0.5]
        prior_loop = [0.2 0.7 0.1; 0.9 0.1 0.0; 1.0 0.0 0.0]
        ex_loop = Exp.exact_discrete_sir_states(P_loop, rec_loop, Int[], 5; prior = prior_loop)
        fwd_loop = Exp.forward_sir_estimate(P_loop, rec_loop, Int[], 5;
                                            replicates = 6000, seed = 101, prior = prior_loop)
        for k in 1:6, i in 1:3
            @test abs(fwd_loop.S[k, i] - ex_loop.S[k, i]) < 4.0 * max(fwd_loop.se_S[k, i], 1e-3)
            @test abs(fwd_loop.I[k, i] - ex_loop.I[k, i]) < 4.0 * max(fwd_loop.se_I[k, i], 1e-3)
            @test abs(fwd_loop.R[k, i] - ex_loop.R[k, i]) < 4.0 * max(fwd_loop.se_R[k, i], 1e-3)
        end

        # 4c. Parity with core Sellke.discrete_network_sir_cavity on diamond
        cav = discrete_network_sir_cavity(P_dia, rec_1, [1], 3; n_replicates = 2000, seed = 7)
        @test abs(cav.node_probs_cavity[5] - (1.0 - ex_dia.S[4, 5])) < 4.0 * max(cav.node_se_cavity[5], 1e-3)

        # 4d. Continuous-time CTForwardSIR unbiasedness vs ExactCTMCOracle on cyclic triangle
        W_tri = [0.0 0.7 0.5;
                 0.8 0.0 0.6;
                 0.4 0.9 0.0]
        γ_tri = [0.4, 0.5, 0.3]
        ts = [0.0, 0.5, 1.5, 3.0]
        ex_ct = ctmc_node_marginals(W_tri, γ_tri, [1], ts)
        ct_est = Exp.ct_forward_sir_estimate(W_tri, γ_tri, [1], ts; replicates = 6000, seed = 99)
        @test maximum(abs.(ct_est.S .+ ct_est.I .+ ct_est.R .- 1.0)) < 1e-12
        for ti in eachindex(ts), i in 1:3
            @test abs(ct_est.S[ti, i] - ex_ct.S[ti, i]) < 4.0 * max(ct_est.se_S[ti, i], 1e-3)
            @test abs(ct_est.I[ti, i] - ex_ct.I[ti, i]) < 4.0 * max(ct_est.se_I[ti, i], 1e-3)
            @test abs(ct_est.R[ti, i] - ex_ct.R[ti, i]) < 4.0 * max(ct_est.se_R[ti, i], 1e-3)
        end

        # 4e. Continuous-time bias audit recovers true node-closure bias
        ct_audit = Exp.sharkey_ct_bias_audit(W_tri, γ_tri, [1], [1.5, 3.0];
                                             closure = :node, replicates = 4000, seed = 77)
        true_bias_S = ex_ct.S[3:4, :] .- ct_audit.deterministic.S
        for r in 1:2, i in 1:3
            @test abs(ct_audit.bias_S[r, i] - true_bias_S[r, i]) < 4.0 * max(ct_audit.se_S[r, i], 1e-3)
        end
    end

    @testset "5. Exact Ancestral-Cutset Rao–Blackwellized Message Passing" begin
        # 5a. Tree: empty cutset, 1 deterministic pass, ZERO variance, < 1e-13 exact!
        P_tree = zeros(Float64, 5, 5)
        P_tree[2, 1] = 0.6; P_tree[1, 2] = 0.5
        P_tree[3, 2] = 0.5; P_tree[2, 3] = 0.4
        P_tree[4, 2] = 0.7; P_tree[2, 4] = 0.3
        P_tree[5, 4] = 0.55; P_tree[4, 5] = 0.45
        rec_tree = [0.3, 0.4, 0.5, 0.35, 0.45]

        part_t = Exp.find_ancestral_cutset(P_tree)
        @test isempty(part_t.cutset)
        @test part_t.forest == [1, 2, 3, 4, 5]

        ex_t = Exp.exact_discrete_sir_states(P_tree, rec_tree, [1], 5)
        cs_t = Exp.cutset_dmp_estimate(P_tree, rec_tree, [1], 5; replicates = 1000, seed = 1)
        @test cs_t.replicates_used == 1
        @test all(==(0.0), cs_t.se_S)
        @test all(==(0.0), cs_t.se_I)
        @test all(==(0.0), cs_t.se_R)
        @test maximum(abs.(cs_t.S .- ex_t.S)) < 1e-13
        @test maximum(abs.(cs_t.I .- ex_t.I)) < 1e-13
        @test maximum(abs.(cs_t.R .- ex_t.R)) < 1e-13

        # 5b. Diamond (both g = 1 and g < 1): automatic cutset = [1, 2], forest = [3, 4, 5]
        P_dia = make_diamond(0.5)
        part_d = Exp.find_ancestral_cutset(P_dia)
        @test part_d.cutset == [1, 2]
        @test part_d.forest == [3, 4, 5]

        for rec_d in (ones(Float64, 5), [0.4, 0.5, 0.3, 0.6, 0.4])
            ex_d = Exp.exact_discrete_sir_states(P_dia, rec_d, [1], 4)
            cs_fwd = Exp.cutset_dmp_estimate(P_dia, rec_d, [1], 4;
                                             cutset_mode = :forward, replicates = 6000, seed = 11)
            cs_st  = Exp.cutset_dmp_estimate(P_dia, rec_d, [1], 4;
                                             cutset_mode = :state, replicates = 6000, seed = 12)
            for k in 1:5, i in 1:5
                @test abs(cs_fwd.S[k, i] - ex_d.S[k, i]) < 4.0 * max(cs_fwd.se_S[k, i], 1e-3)
                @test abs(cs_fwd.I[k, i] - ex_d.I[k, i]) < 4.0 * max(cs_fwd.se_I[k, i], 1e-3)
                @test abs(cs_st.S[k, i]  - ex_d.S[k, i]) < 4.0 * max(cs_st.se_S[k, i], 1e-3)
                @test abs(cs_st.I[k, i]  - ex_d.I[k, i]) < 4.0 * max(cs_st.se_I[k, i], 1e-3)
            end
        end

        # Verify strict variance ordering on diamond (g = 1):
        # :state (Var = 0.0479) < :forward (Var = 0.0850) < plain (Var = 0.1709)
        cs_st_1  = Exp.cutset_dmp_estimate(P_dia, ones(5), [1], 3; cutset_mode = :state, replicates = 4000, seed = 21)
        cs_fwd_1 = Exp.cutset_dmp_estimate(P_dia, ones(5), [1], 3; cutset_mode = :forward, replicates = 4000, seed = 21)
        pln_1    = Exp.plain_discrete_sir_estimate(P_dia, ones(5), [1], 3; replicates = 4000, seed = 21)
        @test cs_st_1.se_I[4, 5] < cs_fwd_1.se_I[4, 5] < pln_1.se_I[4, 5]

        # 5c. Cyclic core (1 <-> 2 <-> 3 <-> 1) feeding downstream tree (3 -> 4 -> {5, 6}, 5 -> 7)
        P_hyb = zeros(Float64, 7, 7)
        P_hyb[2, 1] = 0.45; P_hyb[1, 2] = 0.45
        P_hyb[3, 2] = 0.45; P_hyb[2, 3] = 0.45
        P_hyb[1, 3] = 0.45; P_hyb[3, 1] = 0.45
        P_hyb[4, 3] = 0.6
        P_hyb[5, 4] = 0.55; P_hyb[6, 4] = 0.5
        P_hyb[7, 5] = 0.65
        rec_hyb = fill(0.4, 7)

        part_h = Exp.find_ancestral_cutset(P_hyb)
        @test part_h.cutset == [1, 2, 3]
        @test part_h.forest == [4, 5, 6, 7]

        ex_h  = Exp.exact_discrete_sir_states(P_hyb, rec_hyb, [1], 5)
        cs_h  = Exp.cutset_dmp_estimate(P_hyb, rec_hyb, [1], 5; cutset_mode = :forward, replicates = 4000, seed = 33)
        fwd_h = Exp.forward_sir_estimate(P_hyb, rec_hyb, [1], 5; replicates = 4000, seed = 33)
        for k in 1:6, i in 1:7
            @test abs(cs_h.S[k, i] - ex_h.S[k, i]) < 4.0 * max(cs_h.se_S[k, i], 1e-3)
            @test abs(cs_h.I[k, i] - ex_h.I[k, i]) < 4.0 * max(cs_h.se_I[k, i], 1e-3)
        end
        # Downstream tree nodes {5, 6, 7} have strictly lower variance in Cutset-DMP than full ForwardSIR!
        @test cs_h.se_S[6, 7] < fwd_h.se_S[6, 7]
        @test cs_h.se_I[6, 7] < fwd_h.se_I[6, 7]

        # 5d. Discrete bias audit recovers exact diamond DMP bias (exact - dmp)
        audit = Exp.sharkey_bias_audit(P_dia, ones(5), [1], 3;
                                       closure = :dmp, method = :cutset, replicates = 4000, seed = 55)
        dmp_d = Exp.sharkey_discrete_dmp(P_dia, ones(5), [1], 3)
        ex_d1 = Exp.exact_discrete_sir_states(P_dia, ones(5), [1], 3)
        true_bias = ex_d1.I[4, 5] - dmp_d.I[4, 5]
        @test abs(true_bias) > 1e-2  # diamond cycle creates real DMP bias!
        @test abs(audit.bias_I[4, 5] - true_bias) < 4.0 * max(audit.se_I[4, 5], 1e-3)
    end

    # -----------------------------------------------------------------------
    # 4. Prototype 3: Exact Rao–Blackwellized Particle Filter (RBPF)
    # -----------------------------------------------------------------------
    @testset "6. Exact RBPF vs 3^N HMM oracle & Bootstrap PF dominance" begin
        # 6a. Exact HMM parity on diamond with multi-step PCR + serology observations
        P_dia = make_diamond(0.55)
        rec_dia = [0.4, 0.4, 0.4, 0.4, 0.4]
        obs_dia = [
            Exp.IndividualTestObs(1, 2, true;  sensitivity = 0.85, specificity = 0.95, target = :I),
            Exp.IndividualTestObs(2, 3, true;  sensitivity = 0.85, specificity = 0.95, target = :I),
            Exp.IndividualTestObs(2, 4, false; sensitivity = 0.85, specificity = 0.95, target = :I),
            Exp.IndividualTestObs(3, 5, true;  sensitivity = 0.90, specificity = 0.95, target = :I),
            Exp.IndividualTestObs(4, 2, true;  sensitivity = 0.90, specificity = 0.95, target = :R),
        ]
        hmm_dia = Exp.exact_discrete_hmm_filter(P_dia, rec_dia, [1], 4, obs_dia)
        rbpf_dia = Exp.rbpf_filter(P_dia, rec_dia, [1], 4, obs_dia;
                                   n_particles = 4000, ess_threshold = 0.5, seed = 101)

        @test rbpf_dia.method === :rbpf
        @test maximum(abs.(rbpf_dia.S .+ rbpf_dia.I .+ rbpf_dia.R .- 1.0)) < 1e-12
        @test abs(rbpf_dia.log_evidence - hmm_dia.log_evidence) < 0.05
        @test maximum(abs.(rbpf_dia.S .- hmm_dia.S)) < 0.03
        @test maximum(abs.(rbpf_dia.I .- hmm_dia.I)) < 0.03
        @test maximum(abs.(rbpf_dia.R .- hmm_dia.R)) < 0.03

        # 6b. Exact HMM parity on bidirectional cyclic loopcase + unbiasedness of exp(log_evidence)
        P_loop = make_loopcase(0.45)
        rec_loop = [0.35, 0.4, 0.45]
        obs_loop = [
            Exp.IndividualTestObs(1, 2, true;  sensitivity = 0.85, specificity = 0.95),
            Exp.IndividualTestObs(2, 3, false; sensitivity = 0.85, specificity = 0.95),
            Exp.IndividualTestObs(3, 3, true;  sensitivity = 0.85, specificity = 0.95),
            Exp.IndividualTestObs(4, 1, true;  sensitivity = 0.90, specificity = 0.95, target = :IR),
        ]
        hmm_loop = Exp.exact_discrete_hmm_filter(P_loop, rec_loop, [1], 4, obs_loop)
        rbpf_loop = Exp.rbpf_filter(P_loop, rec_loop, [1], 4, obs_loop;
                                    n_particles = 4000, seed = 202)
        @test abs(rbpf_loop.log_evidence - hmm_loop.log_evidence) < 0.05
        @test maximum(abs.(rbpf_loop.S .- hmm_loop.S)) < 0.03
        @test maximum(abs.(rbpf_loop.I .- hmm_loop.I)) < 0.03

        # Unbiasedness of marginal likelihood estimator exp(log_evidence) across 40 seeds
        evs = Float64[]
        for s in 1:40
            r = Exp.rbpf_filter(P_loop, rec_loop, [1], 4, obs_loop; n_particles = 128, seed = 1000 + s)
            push!(evs, exp(r.log_evidence))
        end
        true_ev = exp(hmm_loop.log_evidence)
        se_ev = std(evs) / sqrt(length(evs))
        @test abs(mean(evs) - true_ev) < 3.5 * se_ev

        # 6c. Impossible observation (founder 1 tested negative with sensitivity = 1.0 at step 0)
        obs_imp = [Exp.IndividualTestObs(0, 1, false; sensitivity = 1.0, specificity = 1.0)]
        hmm_imp = Exp.exact_discrete_hmm_filter(P_loop, rec_loop, [1], 1, obs_imp)
        rbpf_imp = Exp.rbpf_filter(P_loop, rec_loop, [1], 1, obs_imp; n_particles = 32, seed = 1)
        @test hmm_imp.log_evidence == -Inf
        @test hmm_imp.collapsed_at == 0
        @test all(isnan, hmm_imp.S)
        @test rbpf_imp.log_evidence == -Inf
        @test rbpf_imp.collapsed_at == 0
        @test all(isnan, rbpf_imp.S)
        @test all(isnan, rbpf_imp.I)
        @test all(isnan, rbpf_imp.R)

        # 6d. ESS & log-evidence variance dominance over Bootstrap PF on a 24-node ring + chords
        N_big = 24
        P_big = zeros(Float64, N_big, N_big)
        for i in 1:N_big
            nxt = mod1(i + 1, N_big)
            prv = mod1(i - 1, N_big)
            P_big[nxt, i] = 0.4
            P_big[prv, i] = 0.4
        end
        # Add 2 long-range chords
        P_big[13, 1] = 0.35; P_big[1, 13] = 0.35
        P_big[19, 7] = 0.35; P_big[7, 19] = 0.35
        rec_big = fill(0.3, N_big)

        # Simulate a synthetic ground-truth trajectory and generate 30 high-specificity tests (10 nodes x 3 steps)
        rng_sim = MersenneTwister(999)
        x_true = zeros(Int8, N_big); x_true[1] = 1
        obs_big = Exp.IndividualTestObs[]
        test_nodes = [2, 3, 4, 12, 13, 14, 18, 19, 23, 24]
        for k in 1:6
            xn = copy(x_true)
            for i in 1:N_big
                if x_true[i] == 0
                    surv = 1.0
                    for j in 1:N_big
                        if x_true[j] == 1 && P_big[i, j] > 0.0
                            surv *= (1.0 - P_big[i, j])
                        end
                    end
                    if surv < 1.0 && rand(rng_sim) >= surv
                        xn[i] = 1
                    end
                elseif x_true[i] == 1 && rand(rng_sim) < rec_big[i]
                    xn[i] = 2
                end
            end
            x_true = xn
            if k in (2, 4, 6)
                for nd in test_nodes
                    pos = x_true[nd] == 1 ? (rand(rng_sim) < 0.90) : (rand(rng_sim) < 0.01)
                    push!(obs_big, Exp.IndividualTestObs(k, nd, pos; sensitivity = 0.90, specificity = 0.99))
                end
            end
        end

        rb_les = Float64[]; bs_les = Float64[]
        rb_min_ess = Float64[]; bs_min_ess = Float64[]
        for s in 1:12
            r_rb = Exp.rbpf_filter(P_big, rec_big, [1], 6, obs_big; n_particles = 128, seed = 500 + s)
            r_bs = Exp.bootstrap_sir_filter(P_big, rec_big, [1], 6, obs_big; n_particles = 128, seed = 500 + s)
            push!(rb_les, r_rb.log_evidence)
            push!(bs_les, r_bs.log_evidence)
            push!(rb_min_ess, minimum(r_rb.ess))
            push!(bs_min_ess, minimum(r_bs.ess))
        end
        # RBPF achieves dramatically higher ESS and tighter log-evidence variance than Bootstrap PF
        @test mean(rb_min_ess) > mean(bs_min_ess)
        @test std(rb_les) < std(bs_les)
    end

    # -----------------------------------------------------------------------
    # 5. Input validation guards
    # -----------------------------------------------------------------------
    @testset "7. Validation guards" begin
        @test_throws ArgumentError Exp.sharkey_node_ode([0.5 0.0; 0.0 0.0], [0.2, 0.2], [1], (0.0, 1.0))
        @test_throws ArgumentError Exp.sharkey_pair_ode([-0.1 0.2; 0.2 0.0], [0.2, 0.2], [1], (0.0, 1.0))
        @test_throws ArgumentError Exp.sharkey_discrete_dmp([0.0 1.2; 0.0 0.0], [0.5, 0.5], [1], 2)
        @test_throws ArgumentError Exp.find_ancestral_cutset(make_loopcase(0.4); user_cutset = Int[])
        @test_throws ArgumentError Exp.cutset_dmp_estimate(make_diamond(), ones(5), [1], 2; cutset_mode = :bogus)
        @test_throws ArgumentError Exp.IndividualTestObs(1, 1, true; sensitivity = 1.5)
        @test_throws ArgumentError Exp.IndividualTestObs(1, 1, true; target = :bogus)
        @test_throws ArgumentError Exp.rbpf_filter(make_loopcase(), [0.4, 0.4, 0.4], [1], 2,
                                                   [Exp.IndividualTestObs(5, 1, true)])
        # External survival validation: Q_ext[1, :] must be 1.0 and non-increasing
        @test_throws ArgumentError Exp.sharkey_discrete_dmp(zeros(1, 1), [0.0], Int[], 2;
                                                            external_survival = reshape([0.9, 0.5, 0.5], 3, 1))
        @test_throws ArgumentError Exp.sharkey_discrete_dmp(zeros(1, 1), [0.0], Int[], 2;
                                                            external_survival = reshape([1.0, 0.0, 1.0], 3, 1))
        # Exact oracle overflow guard (3^40 overflows Int64 if unchecked)
        @test_throws ArgumentError Exp.exact_discrete_sir_states(zeros(40, 40), zeros(40), [1], 1)
        @test_throws ArgumentError Exp.exact_discrete_hmm_filter(zeros(40, 40), zeros(40), [1], 1,
                                                                 Exp.IndividualTestObs[])
    end

    # -----------------------------------------------------------------------
    # 6. Codex Mathematical Audit Regressions
    # -----------------------------------------------------------------------
    @testset "8. Codex mathematical audit regressions" begin
        # 8a. Kirkwood closure negative-probability detection via valid_simplex
        W_kw = [0.0 0.0 2.0 0.2;
                1.0 0.0 0.0 1.0;
                0.0 0.0 0.0 0.0;
                0.0 0.0 0.0 0.0]
        pr_kw = [1.0 0.0 0.0; 1.0 0.0 0.0; 0.0 1.0 0.0; 0.9 0.1 0.0]
        sol_kw = Exp.sharkey_pair_ode(W_kw, zeros(4), Int[], (0.0, 20.0);
                                      dt = 0.01, saveat = [20.0], prior = pr_kw,
                                      triangle_closure = true)
        @test !sol_kw.valid_simplex
        @test sol_kw.S[end, 2] < 0.0

        # 8b. Tree pair closure with no artificial 1e-15 cutoff: 1 -> 2 <- 3 permanent sources
        W_v = [0.0 0.0 0.0; 1.0 0.0 1.0; 0.0 0.0 0.0]
        sol_v = Exp.sharkey_pair_ode(W_v, zeros(3), [1, 3], (0.0, 25.0); dt = 0.01, saveat = [25.0])
        @test sol_v.valid_simplex
        @test sol_v.S[end, 2] > 0.0
        @test isapprox(sol_v.S[end, 2], exp(-50.0); rtol = 1e-3)

        # 8c. Rare-event non-cancellation (p = 1e-17) in DMP, ForwardSIR, Cutset-DMP & RBPF
        P_rare = [0.0 0.0; 1e-17 0.0]
        dmp_rare = Exp.sharkey_discrete_dmp(P_rare, zeros(2), [1], 1)
        @test isapprox(dmp_rare.I[2, 2], 1e-17; rtol = 1e-12)
        obs_rare = [Exp.IndividualTestObs(1, 2, (0.0, 1.0, 0.0))]
        rbpf_rare = Exp.rbpf_filter(P_rare, zeros(2), [1], 1, obs_rare; n_particles = 4, seed = 1)
        @test isfinite(rbpf_rare.log_evidence)
        @test isapprox(rbpf_rare.log_evidence, log(1e-17); rtol = 1e-12)

        # 8d. AbstractMatrix external_survival (view / non-Matrix) works in sharkey_discrete_dmp
        Q_buf = ones(Float64, 4, 3)
        Q_buf[2:4, 1] .= 0.8
        Q_view = @view Q_buf[1:3, 1:2]
        dmp_v = Exp.sharkey_discrete_dmp([0.0 0.0; 0.5 0.0], [0.5, 0.5], Int[], 2;
                                         external_survival = Q_view)
        @test dmp_v.valid_simplex
        @test isapprox(dmp_v.S[2, 1], 0.8; atol = 1e-14)

        # 8e. Systematic resampling never selects zero-weight particles even at u0 == 0
        struct ZeroRNG <: AbstractRNG end
        Random.rand(::ZeroRNG, ::Type{Float64}) = 0.0
        @test Exp._sp_systematic_resample([0.0, 1.0], ZeroRNG()) == [2, 2]
        @test Exp._sp_systematic_resample([0.5, 0.0, 0.5], ZeroRNG()) == [1, 1, 3]
        @test Exp._sp_systematic_resample([0.0, 0.0, 1.0], ZeroRNG()) == [3, 3, 3]

        # 8f. Repeated same-node observations at the same step match exact HMM oracle
        P_rep = [0.0 0.0; 0.6 0.0]
        obs_rep = [
            Exp.IndividualTestObs(1, 2, true;  sensitivity = 0.85, specificity = 0.95),
            Exp.IndividualTestObs(1, 2, false; sensitivity = 0.80, specificity = 0.90),
        ]
        hmm_rep = Exp.exact_discrete_hmm_filter(P_rep, [0.4, 0.4], [1], 1, obs_rep)
        rb_rep  = Exp.rbpf_filter(P_rep, [0.4, 0.4], [1], 1, obs_rep; n_particles = 16, seed = 1)
        # Node 1 is deterministic founder, so every particle produces the EXACT posterior!
        @test isapprox(rb_rep.log_evidence, hmm_rep.log_evidence; atol = 1e-13)
        @test maximum(abs.(rb_rep.I .- hmm_rep.I)) < 1e-13

        # 8g. Single-replicate standard errors are NaN for stochastic estimators, 0 for deterministic tree DMP
        f1 = Exp.forward_sir_estimate(make_diamond(), ones(5), [1], 3; replicates = 1, seed = 1)
        p1 = Exp.plain_discrete_sir_estimate(make_diamond(), ones(5), [1], 3; replicates = 1, seed = 1)
        c1 = Exp.cutset_dmp_estimate(make_diamond(), ones(5), [1], 3; replicates = 1, seed = 1)
        ct1 = Exp.ct_forward_sir_estimate([0.0 0.5; 0.5 0.0], [0.4, 0.4], [1], [1.0]; replicates = 1, seed = 1)
        @test all(isnan, f1.se_S) && all(isnan, p1.se_S) && all(isnan, c1.se_S) && all(isnan, ct1.se_S)
        # Positive-probability RBPF collapse marks posterior rows NaN and records collapsed_at
        obs_col = [Exp.IndividualTestObs(1, 2, (0.0, 1.0, 0.0))]
        rb_col = Exp.rbpf_filter([0.0 0.0; 1.0 0.0], zeros(2), Int[], 2, obs_col;
                                 prior = [0.5 0.5 0.0; 1.0 0.0 0.0], n_particles = 1, seed = 2)
        if rb_col.collapsed_at !== nothing
            @test rb_col.log_evidence == -Inf
            @test all(isnan, rb_col.S[(rb_col.collapsed_at + 1):end, :])
        end
    end

    # -----------------------------------------------------------------------
    # 7. Follow-Up 1: Exact RBPF Pseudo-Marginal MH (`rbpf_pmmh`, `rbpf_pmmh_sir`)
    # -----------------------------------------------------------------------
    @testset "9. Exact RBPF PMMH vs 3^N exact HMM posterior" begin
        # Namespace isolation
        for sym in (:RBPFPMMHResult, :rbpf_pmmh, :rbpf_pmmh_sir,
                    :OnlineRBPFSurveillance, :isolate_nodes!, :step_predict!,
                    :assimilate_tests!, :posterior_marginals, :node_risk_scores,
                    :select_next_tests, :AdaptiveTestingResult, :simulate_adaptive_testing)
            @test !(sym in names(Sellke))
            @test sym in names(Exp)
        end

        # 9a. Exact 1D posterior check on cyclic triangle (fixed rec = 0.4, Beta(2, 2) prior on p_edge)
        A_tri = [0.0 1.0 1.0;
                 1.0 0.0 1.0;
                 1.0 1.0 0.0]
        obs_pmmh = [
            Exp.IndividualTestObs(1, 2, true;  sensitivity = 0.90, specificity = 0.95),
            Exp.IndividualTestObs(1, 3, false; sensitivity = 0.90, specificity = 0.95),
            Exp.IndividualTestObs(2, 3, true;  sensitivity = 0.90, specificity = 0.95),
            Exp.IndividualTestObs(3, 2, true;  sensitivity = 0.90, specificity = 0.95, target = :R),
        ]

        # Compute exact 1D posterior mean & SD on fine grid via exact_discrete_hmm_filter
        grid = collect(range(0.005, 0.995; length = 199))
        log_post = Float64[]
        for pe in grid
            hmm = Exp.exact_discrete_hmm_filter(pe .* A_tri, fill(0.4, 3), [1], 3, obs_pmmh)
            # Beta(2, 2) log-density up to constant: log(pe) + log(1 - pe)
            push!(log_post, hmm.log_evidence + log(pe) + log(1.0 - pe))
        end
        m_lp = maximum(log_post)
        w_grid = exp.(log_post .- m_lp)
        w_grid ./= sum(w_grid)
        exact_mean = sum(grid .* w_grid)
        exact_sd   = sqrt(sum(((grid .- exact_mean) .^ 2) .* w_grid))

        res_1d = Exp.rbpf_pmmh_sir(A_tri, [1], 3, obs_pmmh;
                                   p_edge_prior = (2.0, 2.0), fixed_rec = 0.4,
                                   init_p_edge = 0.4, proposal_sd = 0.8,
                                   n_iter = 2500, burnin = 500, n_particles = 48,
                                   seed = 901)
        @test res_1d.method === :rbpf
        @test res_1d.param_names == [:p_edge]
        @test size(res_1d.samples) == (2000, 1)
        @test 0.15 < res_1d.accept_rate < 0.85
        @test abs(res_1d.posterior_mean[1] - exact_mean) < 0.03
        @test abs(res_1d.posterior_sd[1]   - exact_sd)   < 0.03

        # 9b. Exact 2D posterior check (p_edge, p_rec) on bidirectional triangle vs 2D HMM grid
        grid2 = collect(range(0.02, 0.98; length = 49))
        lp2 = Matrix{Float64}(undef, length(grid2), length(grid2))
        for (i, pe) in enumerate(grid2), (j, pr) in enumerate(grid2)
            hmm = Exp.exact_discrete_hmm_filter(pe .* A_tri, fill(pr, 3), [1], 3, obs_pmmh)
            lp2[i, j] = hmm.log_evidence + log(pe) + log(1.0 - pe) + log(pr) + log(1.0 - pr)
        end
        w2 = exp.(lp2 .- maximum(lp2))
        w2 ./= sum(w2)
        ex_pe = sum(grid2[i] * sum(@view w2[i, :]) for i in eachindex(grid2))
        ex_pr = sum(grid2[j] * sum(@view w2[:, j]) for j in eachindex(grid2))

        res_2d = Exp.rbpf_pmmh_sir(A_tri, [1], 3, obs_pmmh;
                                   p_edge_prior = (2.0, 2.0), p_rec_prior = (2.0, 2.0),
                                   init_p_edge = 0.4, init_p_rec = 0.4,
                                   proposal_sd = [0.7, 0.7], n_iter = 2500, burnin = 500,
                                   n_particles = 48, seed = 902)
        @test res_2d.param_names == [:p_edge, :p_rec]
        @test size(res_2d.samples) == (2000, 2)
        @test abs(res_2d.posterior_mean[1] - ex_pe) < 0.04
        @test abs(res_2d.posterior_mean[2] - ex_pr) < 0.04

        # 9c. Bootstrap PMMH comparator runs cleanly and preserves API
        res_bs = Exp.rbpf_pmmh_sir(A_tri, [1], 3, obs_pmmh;
                                   p_edge_prior = (2.0, 2.0), fixed_rec = 0.4,
                                   n_iter = 100, burnin = 20, n_particles = 32,
                                   filter_method = :bootstrap, seed = 903)
        @test res_bs.method === :bootstrap
        @test all(x -> 0.0 < x < 1.0, res_bs.samples)

        # Validation guards
        @test_throws ArgumentError Exp.rbpf_pmmh_sir(A_tri, [1], 3, obs_pmmh; init_p_edge = 1.0)
        @test_throws ArgumentError Exp.rbpf_pmmh_sir(A_tri, [1], 3, obs_pmmh; p_edge_prior = (0.0, 1.0))
        @test_throws ArgumentError Exp.rbpf_pmmh_sir(A_tri, [1], 3, obs_pmmh; filter_method = :invalid)
    end

    # -----------------------------------------------------------------------
    # 8. Follow-Up 2: Online Adaptive Targeted Testing & Risk-Guided Control
    # -----------------------------------------------------------------------
    @testset "10. OnlineRBPFSurveillance, exact two-way isolation & risk scores" begin
        # 10a. Exact parity of OnlineRBPFSurveillance (without isolation) vs rbpf_filter
        P_loop = make_loopcase(0.45)
        rec_loop = [0.35, 0.4, 0.45]
        obs_by_step = [
            Exp.IndividualTestObs[],
            [Exp.IndividualTestObs(1, 2, true; sensitivity = 0.85, specificity = 0.95)],
            [Exp.IndividualTestObs(2, 3, false; sensitivity = 0.85, specificity = 0.95)],
            [Exp.IndividualTestObs(3, 3, true; sensitivity = 0.85, specificity = 0.95)],
        ]
        all_obs = reduce(vcat, obs_by_step)
        hmm = Exp.exact_discrete_hmm_filter(P_loop, rec_loop, [1], 3, all_obs)

        filt = Exp.OnlineRBPFSurveillance(P_loop, rec_loop, [1]; n_particles = 3000)
        rng_on = MersenneTwister(1001)
        for k in 0:3
            k > 0 && Exp.step_predict!(filt, rng_on)
            Exp.assimilate_tests!(filt, obs_by_step[k + 1], rng_on)
        end
        marg = Exp.posterior_marginals(filt)
        @test abs(filt.log_evidence - hmm.log_evidence) < 0.05
        @test maximum(abs.(marg.S .- hmm.S[end, :])) < 0.03
        @test maximum(abs.(marg.I .- hmm.I[end, :])) < 0.03

        # 10b. Exact two-way isolation verification:
        #      On bidirectional triangle with node 2 isolated after step 1,
        #      isolated ForwardSIR / OnlineRBPFSurveillance matches exact 3^N HMM
        #      with P_iso (zeroing row 2 and col 2 after step 1)!
        P_iso = copy(P_loop)
        P_iso[2, :] .= 0.0
        P_iso[:, 2] .= 0.0
        # Exact step 0 -> 1 under P_loop, observe node 2 positive at step 1, then
        # isolate node 2 and step 1 -> 2 -> 3 under P_iso, observing node 3 at step 3!
        obs_s1 = [Exp.IndividualTestObs(1, 2, true; sensitivity = 0.85, specificity = 0.95)]
        obs_s3 = [Exp.IndividualTestObs(3, 3, true; sensitivity = 0.85, specificity = 0.95)]

        # Exact brute-force 3^3 HMM with time-varying isolation after step 1
        pow3 = [1, 3, 9]
        adj_full = Exp._sp_sparse_adj(P_loop)
        adj_iso  = Exp._sp_sparse_adj(P_iso)
        p_cur = zeros(Float64, 27); p_cur[1 + 1] = 1.0  # state (1, 0, 0) = node 1 I
        p_nxt = zeros(Float64, 27)
        x_buf = Vector{Int8}(undef, 3)
        # Step 1 (full P_loop) + obs_s1
        Exp._sp_exact_discrete_step!(p_nxt, p_cur, adj_full.in_nbrs, adj_full.in_vals, rec_loop, pow3, 3)
        p_cur, p_nxt = p_nxt, p_cur
        Z1 = 0.0
        for idx in 1:27
            p_cur[idx] == 0.0 && continue
            Exp._sp_decode_state!(x_buf, idx, 3)
            p_cur[idx] *= obs_s1[1].likelihood[Int(x_buf[2]) + 1]
            Z1 += p_cur[idx]
        end
        p_cur ./= Z1
        # Steps 2 and 3 (isolated P_iso) + obs_s3
        for _ in 2:3
            Exp._sp_exact_discrete_step!(p_nxt, p_cur, adj_iso.in_nbrs, adj_iso.in_vals, rec_loop, pow3, 3)
            p_cur, p_nxt = p_nxt, p_cur
        end
        Z3 = 0.0
        for idx in 1:27
            p_cur[idx] == 0.0 && continue
            Exp._sp_decode_state!(x_buf, idx, 3)
            p_cur[idx] *= obs_s3[1].likelihood[Int(x_buf[3]) + 1]
            Z3 += p_cur[idx]
        end
        p_cur ./= Z3
        ex_le_iso = log(Z1) + log(Z3)
        ex_S = zeros(1, 3); ex_I = zeros(1, 3); ex_R = zeros(1, 3)
        Exp._sp_marginalize_joint!(ex_S, ex_I, ex_R, 1, p_cur, 3)

        # OnlineRBPFSurveillance with isolate_nodes = [2] at step 1
        filt_iso = Exp.OnlineRBPFSurveillance(P_loop, rec_loop, [1]; n_particles = 4000)
        rng_iso = MersenneTwister(1002)
        Exp.step_predict!(filt_iso, rng_iso)
        Exp.assimilate_tests!(filt_iso, obs_s1, rng_iso; isolate_nodes = [2])
        @test filt_iso.isolated[2] && !filt_iso.isolated[1] && !filt_iso.isolated[3]
        Exp.step_predict!(filt_iso, rng_iso)
        Exp.step_predict!(filt_iso, rng_iso)
        Exp.assimilate_tests!(filt_iso, obs_s3, rng_iso)
        m_iso = Exp.posterior_marginals(filt_iso)
        @test abs(filt_iso.log_evidence - ex_le_iso) < 0.05
        @test maximum(abs.(m_iso.S .- vec(ex_S))) < 0.03
        @test maximum(abs.(m_iso.I .- vec(ex_I))) < 0.03
        @test maximum(abs.(m_iso.R .- vec(ex_R))) < 0.03

        # 10c. Exact mutual information & acquisition metric identities
        #      For a perfect test (sens=1, spec=1, target=:I), MI == h_2(p_I)!
        P_star = zeros(Float64, 4, 4)
        P_star[2, 1] = 0.5; P_star[3, 1] = 0.2; P_star[4, 2] = 0.8
        filt_sc = Exp.OnlineRBPFSurveillance(P_star, fill(0.3, 4), [1]; n_particles = 32)
        Exp.step_predict!(filt_sc, MersenneTwister(7))
        sc_perf = Exp.node_risk_scores(filt_sc; sensitivity = 1.0, specificity = 1.0, target = :I)
        for i in 1:4
            pi = sc_perf.I[i]
            h2 = (pi <= 0 || pi >= 1) ? 0.0 : -(pi * log(pi) + (1 - pi) * log1p(-pi))
            @test isapprox(sc_perf.info_gain[i], h2; atol = 1e-13)
            @test sc_perf.entropy[i] >= sc_perf.info_gain[i] - 1e-14
        end
        # Uninformative test (sens + spec == 1) has ZERO mutual information!
        sc_uninf = Exp.node_risk_scores(filt_sc; sensitivity = 0.5, specificity = 0.5, target = :I)
        @test maximum(abs, sc_uninf.info_gain) < 1e-14

        # Node 2 has p_I = 0.5 and high outgoing edge to susceptible node 4 => highest info_gain & downstream_risk!
        @test Exp.select_next_tests(filt_sc, 1; policy = :max_info_gain) == [2]
        @test Exp.select_next_tests(filt_sc, 1; policy = :max_downstream_risk) == [2]
        @test Exp.select_next_tests(filt_sc, 1; policy = :max_prob_I) == [1]

        # 10d. Closed-loop adaptive testing outperforms random testing in TP detection & outbreak control
        N_ad = 20
        P_ad = zeros(Float64, N_ad, N_ad)
        for i in 1:(N_ad - 1)
            P_ad[i + 1, i] = 0.5
            P_ad[i, i + 1] = 0.5
        end
        # Hub shortcut from 1 -> 2, 3, 4 -> 5..12
        P_ad[3, 1] = 0.45; P_ad[4, 2] = 0.45; P_ad[6, 3] = 0.45
        rec_ad = fill(0.25, N_ad)

        tp_rand = Float64[]; tp_risk = Float64[]; tp_mi = Float64[]
        sec_rand = Float64[]; sec_risk = Float64[]
        brier_rand = Float64[]; brier_mi = Float64[]
        for s in 1:12
            r_rnd = Exp.simulate_adaptive_testing(P_ad, rec_ad, [1], 8;
                                                  budget = 2, policy = :random,
                                                  isolate_positive = true, n_particles = 64,
                                                  truth_seed = 2000 + s, filter_seed = 3000 + s,
                                                  policy_seed = 4000 + s)
            r_rsk = Exp.simulate_adaptive_testing(P_ad, rec_ad, [1], 8;
                                                  budget = 2, policy = :max_downstream_risk,
                                                  isolate_positive = true, n_particles = 64,
                                                  truth_seed = 2000 + s, filter_seed = 3000 + s,
                                                  policy_seed = 4000 + s)
            r_mi  = Exp.simulate_adaptive_testing(P_ad, rec_ad, [1], 8;
                                                  budget = 2, policy = :max_info_gain,
                                                  isolate_positive = false, n_particles = 64,
                                                  truth_seed = 2000 + s, filter_seed = 3000 + s,
                                                  policy_seed = 4000 + s)
            r_rnd_noiso = Exp.simulate_adaptive_testing(P_ad, rec_ad, [1], 8;
                                                        budget = 2, policy = :random,
                                                        isolate_positive = false, n_particles = 64,
                                                        truth_seed = 2000 + s, filter_seed = 3000 + s,
                                                        policy_seed = 4000 + s)
            push!(tp_rand, r_rnd_noiso.true_positives)
            push!(tp_mi, r_mi.true_positives)
            push!(tp_risk, r_rsk.true_positives)
            push!(sec_rand, r_rnd.secondary_cases)
            push!(sec_risk, r_rsk.secondary_cases)
            push!(brier_rand, r_rnd_noiso.mean_brier_I)
            push!(brier_mi, r_mi.mean_brier_I)
        end
        # Targeted policies find strictly more true positives, lower Brier score, and reduce outbreak size!
        @test mean(tp_mi) > mean(tp_rand)
        @test mean(brier_mi) < mean(brier_rand)
        @test mean(sec_risk) < mean(sec_rand)

        # Validation guards
        @test_throws ArgumentError Exp.select_next_tests(filt_sc, -1)
        @test_throws ArgumentError Exp.select_next_tests(filt_sc, 1; policy = :bogus)
        @test_throws ArgumentError Exp.assimilate_tests!(filt_sc, [Exp.IndividualTestObs(99, 1, true)])
    end

    @testset "11. Codex follow-up audit regressions" begin
        # 11a. Exact competing-sources downstream_risk (both deterministic & partial)
        P_comp = [0.0 0.0 0.0;
                  0.0 0.0 0.0;
                  1.0 1.0 0.0]
        f_comp = Exp.OnlineRBPFSurveillance(P_comp, zeros(3), [1, 2]; n_particles = 8)
        sc_comp = Exp.node_risk_scores(f_comp)
        @test sc_comp.downstream_risk == [0.0, 0.0, 0.0]

        P_part = [0.0 0.0 0.0;
                  0.0 0.0 0.0;
                  0.6 0.5 0.0]
        f_part = Exp.OnlineRBPFSurveillance(P_part, zeros(3), [1, 2]; n_particles = 8)
        sc_part = Exp.node_risk_scores(f_part)
        # Exact prevented infections: D_1 = 0.6 * (1 - 0.5) = 0.3, D_2 = 0.5 * (1 - 0.6) = 0.2
        @test isapprox(sc_part.downstream_risk[1], 0.3; atol = 1e-14)
        @test isapprox(sc_part.downstream_risk[2], 0.2; atol = 1e-14)
        @test sc_part.downstream_risk[3] == 0.0

        # 11b. Correlated particle posterior: (I, I) w.p. 0.5 and (S, S) w.p. 0.5 => D_1 == 0
        f_corr = Exp.OnlineRBPFSurveillance([0.0 0.0; 0.8 0.0], zeros(2), Int[]; n_particles = 2)
        f_corr.particles[1].s .= [0.0, 0.0]; f_corr.particles[1].a .= [1.0, 1.0]; f_corr.particles[1].r .= [0.0, 0.0]
        f_corr.particles[2].s .= [1.0, 1.0]; f_corr.particles[2].a .= [0.0, 0.0]; f_corr.particles[2].r .= [0.0, 0.0]
        @test Exp.node_risk_scores(f_corr).downstream_risk == [0.0, 0.0]

        # 11c. Non-negative entropy for 100 equally-weighted deterministic particles & no spurious ESS=M resampling
        f_100 = Exp.OnlineRBPFSurveillance(make_loopcase(0.4), fill(0.3, 3), [1];
                                           n_particles = 100, ess_threshold = 1.0)
        sc_100 = Exp.node_risk_scores(f_100)
        @test all(>=(0.0), sc_100.entropy)
        r_empty = Exp.assimilate_tests!(f_100, Exp.IndividualTestObs[], MersenneTwister(1))
        @test !r_empty.resampled

        # 11d. Atomicity of isolate_nodes! and assimilate_tests! on invalid node index
        f_atom = Exp.OnlineRBPFSurveillance(make_loopcase(0.4), fill(0.3, 3), [1]; n_particles = 16)
        Exp.step_predict!(f_atom, MersenneTwister(1))
        @test_throws BoundsError Exp.isolate_nodes!(f_atom, [2, 99])
        @test !any(f_atom.isolated)
        obs_ok = [Exp.IndividualTestObs(1, 2, true; sensitivity = 0.9, specificity = 0.95)]
        @test_throws BoundsError Exp.assimilate_tests!(f_atom, obs_ok, MersenneTwister(1); isolate_nodes = [2, 99])
        @test !any(f_atom.isolated)
        @test f_atom.log_evidence == 0.0

        # 11e. Unchecked isolation mask dimension guard on advance_state!
        st_f = Exp.ForwardSIR(make_loopcase(0.4), fill(0.3, 3), [1])
        @test_throws DimensionMismatch Exp.advance_state!(st_f, MersenneTwister(1); isolated = falses(2))

        # 11f. Domain-separated RNG streams prevent truth-filter leakage even when truth_seed == filter_seed
        P_leak = [0.0 0.0 0.0; 0.0 0.0 0.0; 1.0 0.0 0.0]
        pr_leak = [0.5 0.5 0.0; 0.25 0.75 0.0; 1.0 0.0 0.0]
        tp_same = 0; sel_n1 = 0
        for s in 1:200
            r = Exp.simulate_adaptive_testing(P_leak, zeros(3), Int[], 1;
                                              budget = 1, policy = :max_prob_I,
                                              sensitivity = 1.0, specificity = 1.0,
                                              test_steps = [1], n_particles = 1,
                                              prior = pr_leak,
                                              truth_seed = s, filter_seed = s, policy_seed = s)
            if r.tested_by_step[2] == [1]
                sel_n1 += 1
                tp_same += r.true_positives
            end
        end
        @test sel_n1 > 40
        @test tp_same > 15  # unbiased ~50% TP rate, NOT 0!

        # 11g. PMMH transform dimension / param_names validation & simulate_adaptive_testing upfront policy check
        A2 = [0.0 1.0; 1.0 0.0]
        obs2 = [Exp.IndividualTestObs(1, 2, true; sensitivity = 0.9, specificity = 0.95)]
        @test_throws ArgumentError Exp.rbpf_pmmh(
            θ -> (0.5 .* A2, fill(0.3, 2)),
            θ -> 0.0, [0.0], [1], 1, obs2;
            transform = θ -> [θ[1], 1.0], param_names = [:only_one], n_iter = 5, burnin = 1
        )
        @test_throws ArgumentError Exp.simulate_adaptive_testing(A2 .* 0.4, [0.3, 0.3], [1], 0;
                                                                 budget = 0, policy = :bogus)
    end
end
