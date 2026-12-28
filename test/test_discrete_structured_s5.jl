using Test
using Sellke
using Catalyst
using Distributions
using Random
using SciMLBase
using Statistics

# ===========================================================================
# Independent Brute-Force Discrete Structured Reference Simulator (S5 oracle)
# Uses pure per-step independent Bernoulli draws — zero Sellke thresholds/heaps!
# ===========================================================================

function _ref_sim_discrete_net_sir(adj_weights::Matrix{Float64},
                                   init_infected::Vector{Int},
                                   K::Int, dt::Float64,
                                   β_sched::Vector{Float64},
                                   γ_sched::Vector{Float64},
                                   edge_scale_sched::Vector{Float64};
                                   hazard_mode::Symbol = :exp_survival,
                                   β_glob_sched::Vector{Float64} = zeros(Float64, K),
                                   seed::Integer = 1)
    N = size(adj_weights, 1)
    rng = Random.Xoshiro(UInt64(seed))
    state = zeros(Int8, N)   # 0 = S, 1 = I, 2 = R
    for j in init_infected
        state[j] = 1
    end
    S_hist = Vector{Int}(undef, K + 1)
    I_hist = Vector{Int}(undef, K + 1)
    R_hist = Vector{Int}(undef, K + 1)
    S_hist[1] = count(==(0), state)
    I_hist[1] = count(==(1), state)
    R_hist[1] = count(==(2), state)
    nxt = copy(state)

    for k in 1:K
        copyto!(nxt, state)
        βk = β_sched[k]
        γk = γ_sched[k]
        esc = edge_scale_sched[k]
        βgk = β_glob_sched[k]
        n_inf = count(==(1), state)
        pR = hazard_mode === :probability ? γk : -expm1(-γk * dt)

        for i in 1:N
            if state[i] == 0
                h_i = 0.0
                for j in 1:N
                    state[j] == 1 || continue
                    w_ji = adj_weights[j, i] * esc
                    w_ji > 0.0 || continue
                    if hazard_mode === :probability
                        p_edge = βk * w_ji
                        (0.0 <= p_edge <= 1.0) || throw(DomainError(p_edge, "Reference simulator: p_edge must lie in [0, 1]."))
                        h_i += p_edge == 1.0 ? Inf : -log1p(-p_edge)
                    else
                        h_i += βk * w_ji * dt
                    end
                end
                if βgk > 0.0 && n_inf > 0
                    if hazard_mode === :probability
                        pg = βgk / N
                        h_i += (pg >= 1.0 ? Inf : -log1p(-pg)) * n_inf
                    else
                        h_i += (βgk / N) * n_inf * dt
                    end
                end
                pI = isinf(h_i) ? 1.0 : -expm1(-h_i)
                if rand(rng) < pI
                    nxt[i] = 1
                end
            elseif state[i] == 1
                if rand(rng) < pR
                    nxt[i] = 2
                end
            end
        end
        copyto!(state, nxt)
        S_hist[k + 1] = count(==(0), state)
        I_hist[k + 1] = count(==(1), state)
        R_hist[k + 1] = count(==(2), state)
    end
    return (S = S_hist, I = I_hist, R = R_hist)
end

function _s5_reagg_sir(eps::Vector{EpisodeRecord}, S0::Int, I0::Int, t::Float64)
    n_sec_entered = count(ep -> ep.origin !== :founder && ep.entry_time <= t + 1e-12, eps)
    n_exited = count(ep -> ep.exit_time !== nothing && ep.exit_time <= t + 1e-12, eps)
    S_t = S0 - n_sec_entered
    R_t = n_exited
    I_t = I0 + n_sec_entered - n_exited
    return (S_t, I_t, R_t)
end

@testset "S5: Structured Discrete Capabilities, Scheduled Control & Households Trees (ADR-012)" begin
    rn_sir = @sellke_network begin
        β, S + I --> 2I
        γ, I --> R
    end
    rn_sir_freq = @sellke_network begin
        β / N, S + I --> 2I
        γ, I --> R
    end

    @testset "StructuredDiscreteCapabilities & Explicit Rejections" begin
        c_wm = WellMixed()
        c_net = complete_network(6; weight = 1.0 / 6.0)
        c_sp = SpatialKernel([0.0 1.0 2.0 3.0; 0.0 0.0 0.0 0.0], d -> exp(-d))
        c_ml = MultiLayer(6, [(groups = [[1, 2, 3], [4, 5, 6]], β = 0.5, freq_dep = true)]; β_global = 0.1)
        c_hh = Households([3, 3]; β_global = 0.1, β_local = 0.5)

        cap_wm = structured_discrete_capabilities(c_wm)
        @test cap_wm.contact_type === :well_mixed
        @test cap_wm.supports_param_interventions
        @test !cap_wm.supports_contact_interventions
        @test cap_wm.supports_state_pulses
        @test cap_wm.supports_checkpoint_branching
        @test !cap_wm.supports_negative_contacts
        @test cap_wm.allowed_contact_fields == ()

        for (c, sym, fields) in [
            (c_net, :network,    (:edge_scale,)),
            (c_sp,  :spatial,    (:edge_scale,)),
            (c_ml,  :multilayer, (:β_global, :layer_scales)),
            (c_hh,  :households, (:β_global, :β_local)),
        ]
            cap = structured_discrete_capabilities(c)
            @test cap.contact_type === sym
            @test cap.supports_param_interventions
            @test cap.supports_contact_interventions
            @test !cap.supports_state_pulses
            @test cap.supports_carry_autonomous
            @test cap.supports_transmission_tree
            @test cap.supports_stable_entity_id
            @test !cap.supports_negative_contacts
            @test !cap.supports_checkpoint_branching
            @test cap.allowed_contact_fields == fields
            @test structured_discrete_capabilities(SellkeDiscrete(; contact = c)) == cap
        end

        # Explicit rejections
        prob6 = SellkeProblem(rn_sir, [:S => 5, :I => 1, :R => 0], (0.0, 5.0), [:β => 0.6, :γ => 0.2]; seed = 8001)
        pulse_iv = [ScheduledIntervention(2.0, Pair{Symbol, Float64}[];
                                          state_pulses = [StatePulse(:transfer, :S, :R, 1, false)])]
        @test_throws ArgumentError solve(prob6, SellkeDiscrete(; contact = c_net, interventions = pulse_iv))
        @test_throws ArgumentError solve(prob6, SellkeDiscrete(; contact = c_hh, interventions = pulse_iv))
        @test_throws ArgumentError solve(prob6, SellkeDiscrete(; contact = c_ml, interventions = pulse_iv))
        @test_throws ArgumentError solve(prob6, SellkeDiscrete(; contact = c_wm,
                                                               contact_interventions = [ContactIntervention(2.0; edge_scale = 0.5)]))
        @test_throws ArgumentError solve(prob6, SellkeDiscrete(; contact = c_net,
                                                               contact_interventions = [ContactIntervention(2.0; β_global = 0.1)]))
        @test_throws ArgumentError solve(prob6, SellkeDiscrete(; contact = c_hh,
                                                               contact_interventions = [ContactIntervention(2.0; edge_scale = 0.5)]))
        @test_throws ArgumentError solve(prob6, SellkeDiscrete(; contact = c_ml,
                                                               contact_interventions = [ContactIntervention(2.0; layer_scales = [1.0, 0.5])]))
        @test_throws ArgumentError ContactIntervention(NaN; edge_scale = 0.5)
        @test_throws ArgumentError ContactIntervention(1.0; edge_scale = -0.1)
    end

    @testset "NetworkContact Scheduled Interventions vs Independent Reference & ActionIndexedOracle" begin
        # 1. Complete graph K_6 with scheduled β & γ changes (carry_autonomous = true) vs ActionIndexedDiscreteOracle
        S0, I0, N, K = 5, 1, 6, 6
        β0, γ0 = 0.9, 0.25
        ao = build_action_indexed_sir_oracle(S0, I0, [
            :a0 => (β = β0,        γ = γ0),
            :a1 => (β = 0.3 * β0,  γ = 2.0 * γ0),
        ]; N = N, dt = 1.0)
        sched = [:a0, :a0, :a1, :a1, :a1, :a1]   # switch at t = 2.0
        ep_oracle = compose_epoch_kernel(ao, sched)
        exact_E_S = sum(ep_oracle.P[ep_oracle.initial_index, j] * ep_oracle.states[j][1] for j in eachindex(ep_oracle.states))
        exact_E_I = sum(ep_oracle.P[ep_oracle.initial_index, j] * ep_oracle.states[j][2] for j in eachindex(ep_oracle.states))

        net_k = complete_network(N; weight = 1.0 / Float64(N))
        prob_k = SellkeProblem(rn_sir, [:S => S0, :I => I0, :R => 0], (0.0, Float64(K)), [:β => β0, :γ => γ0]; seed = 8002)
        ivs_k = [ScheduledIntervention(2.0, [:β => 0.3 * β0, :γ => 2.0 * γ0]; carry_autonomous = true)]
        alg_k = SellkeDiscrete(; dt = 1.0, contact = net_k, initial_infected = [1], interventions = ivs_k)

        M = 2000
        s_end = Vector{Float64}(undef, M)
        i_end = Vector{Float64}(undef, M)
        for r in 1:M
            sol = solve(remake(prob_k; noise = SellkeNoise(8002, r)), alg_k; saveat = [Float64(K)])
            s_end[r] = sol.u[end][1]
            i_end[r] = sol.u[end][2]
        end
        @test abs(mean(s_end) - exact_E_S) < 4.0 * std(s_end) / sqrt(M) + 0.02
        @test abs(mean(i_end) - exact_E_I) < 4.0 * std(i_end) / sqrt(M) + 0.02

        # 2. General weighted directed/undirected ring+hub graph vs independent brute-force reference simulator
        #    covering BOTH parameter interventions AND ContactIntervention(edge_scale) in :exp_survival and :probability modes
        N_g = 8
        A = zeros(Float64, N_g, N_g)
        for i in 1:N_g
            j = mod1(i + 1, N_g)
            A[i, j] = 0.6; A[j, i] = 0.6
        end
        for i in 2:N_g
            A[1, i] = max(A[1, i], 0.4)
            A[i, 1] = max(A[i, 1], 0.4)
        end
        net_g = NetworkContact(A)

        for hm in (:exp_survival, :probability)
            β_init = hm === :probability ? 0.5 : 0.7
            γ_init = hm === :probability ? 0.2 : 0.25
            β_post = hm === :probability ? 0.25 : 0.35
            γ_post = hm === :probability ? 0.45 : 0.55
            K_g = 6
            prob_g = SellkeProblem(rn_sir, [:S => N_g - 1, :I => 1, :R => 0], (0.0, Float64(K_g)),
                                   [:β => β_init, :γ => γ_init]; seed = 8010)
            alg_g = SellkeDiscrete(; dt = 1.0, hazard_mode = hm, contact = net_g,
                                   initial_infected = [1],
                                   interventions = [ScheduledIntervention(2.0, [:β => β_post, :γ => γ_post]; carry_autonomous = true)],
                                   contact_interventions = [ContactIntervention(4.0; edge_scale = 0.25)])

            β_sc = [β_init, β_init, β_post, β_post, β_post, β_post]
            γ_sc = [γ_init, γ_init, γ_post, γ_post, γ_post, γ_post]
            es_sc = [1.0, 1.0, 1.0, 1.0, 0.25, 0.25]

            M_g = 1500
            sk_S = zeros(Float64, K_g + 1)
            rf_S = zeros(Float64, K_g + 1)
            sk_R = zeros(Float64, K_g + 1)
            rf_R = zeros(Float64, K_g + 1)
            for r in 1:M_g
                sol = solve(remake(prob_g; noise = SellkeNoise(8010 + (hm === :probability ? 100 : 0), r)),
                            alg_g; saveat = 0.0:1.0:Float64(K_g))
                ref = _ref_sim_discrete_net_sir(A, [1], K_g, 1.0, β_sc, γ_sc, es_sc;
                                                hazard_mode = hm, seed = 90000 + r)
                for k in 1:(K_g + 1)
                    sk_S[k] += sol.u[k][1]
                    sk_R[k] += sol.u[k][3]
                    rf_S[k] += ref.S[k]
                    rf_R[k] += ref.R[k]
                end
            end
            sk_S ./= M_g; rf_S ./= M_g
            sk_R ./= M_g; rf_R ./= M_g
            @test maximum(abs.(sk_S .- rf_S)) < 0.12
            @test maximum(abs.(sk_R .- rf_R)) < 0.12
        end

        # 3. SpatialKernel with edge_scale = 0.0 halts transmission completely, resuming at edge_scale = 1.0
        coords = [0.0 0.5 1.0 1.5 2.0 2.5; 0.0 0.0 0.0 0.0 0.0 0.0]
        sp = SpatialKernel(coords, d -> exp(-d))
        prob_sp = SellkeProblem(rn_sir, [:S => 5, :I => 1, :R => 0], (0.0, 6.0), [:β => 1.5, :γ => 0.0]; seed = 8020)
        alg_sp_zero = SellkeDiscrete(; dt = 1.0, contact = sp, initial_infected = [1],
                                     contact_interventions = [ContactIntervention(0.0; edge_scale = 0.0)])
        sol_sp0 = solve(prob_sp, alg_sp_zero; save_transmission_tree = true)
        @test sol_sp0.u[end][1] == 5
        @test length(sol_sp0.transmission_tree) == 1
        @test sol_sp0.attained_time == 6.0

        # Reopening at day 3 resumes transmission (zero infections on days 1..3, positive on days 4..6)
        alg_sp_reopen = SellkeDiscrete(; dt = 1.0, contact = sp, initial_infected = [1],
                                       contact_interventions = [
                                           ContactIntervention(0.0; edge_scale = 0.0),
                                           ContactIntervention(3.0; edge_scale = 1.0),
                                       ])
        sol_sp_re = solve(prob_sp, alg_sp_reopen; saveat = 0.0:1.0:6.0)
        @test sol_sp_re.u[4][1] == 5   # zero infections through t = 3.0
        @test sol_sp_re.u[end][1] < 5  # infections resume after reopening at t = 3.0
    end

    @testset "MultiLayer Channel Closure & Households Transmission Trees + Parity" begin
        # Two-level Households vs identical 1-layer MultiLayer with global mixing AND ContactIntervention!
        hh_sizes = [4, 4, 4, 4]
        N_h = sum(hh_sizes)
        hh = Households(hh_sizes; β_global = 0.20, β_local = 1.20, freq_dep_local = true)
        ml = MultiLayer(N_h, [(groups = [[1,2,3,4], [5,6,7,8], [9,10,11,12], [13,14,15,16]],
                               β = 1.20, freq_dep = true)]; β_global = 0.20)
        prob_h = SellkeProblem(rn_sir, [:S => N_h - 1, :I => 1, :R => 0], (0.0, 10.0),
                               [:β => 1.0, :γ => 0.25]; seed = 8030)

        # 1. Zero-perturbation contract: save_transmission_tree = true vs false on Households
        alg_hh_base = SellkeDiscrete(; dt = 1.0, contact = hh, initial_infected = [1],
                                     interventions = [ScheduledIntervention(4.0, :β => 0.5)],
                                     contact_interventions = [ContactIntervention(6.0; β_global = 0.0)])
        sol_no_tree = solve(prob_h, alg_hh_base; save_events = true, save_transmission_tree = false)
        sol_with_tree = solve(prob_h, alg_hh_base; save_events = true, save_transmission_tree = true)
        @test sol_no_tree.t == sol_with_tree.t
        @test sol_no_tree.u == sol_with_tree.u
        @test sol_no_tree.events.times == sol_with_tree.events.times
        @test sol_no_tree.events.reaction_ids == sol_with_tree.events.reaction_ids
        @test sol_with_tree.transmission_tree !== nothing
        @test sol_with_tree.attained_time == 10.0

        # 2. Episode extraction & exact (S, I, R) reaggregation on Households with TransmissionTree
        caps = episode_capabilities(sol_with_tree)
        @test caps.has_episodes
        @test caps.has_stable_entity_id
        @test caps.has_exact_horizon
        @test !caps.has_reinfection
        @test caps.horizon_time == 10.0
        eps = each_episode(sol_with_tree)
        for (tk, uk) in zip(sol_with_tree.t, sol_with_tree.u)
            @test _s5_reagg_sir(eps, N_h - 1, 1, tk) == (uk[1], uk[2], uk[3])
        end

        # 3. Cutting β_global -> 0.0 at t = 3.0 eliminates ALL between-household transmissions for t > 3.0!
        alg_hh_cut = SellkeDiscrete(; dt = 1.0, contact = hh, initial_infected = [1],
                                    contact_interventions = [ContactIntervention(3.0; β_global = 0.0)])
        between_after_cut = 0
        within_after_cut = 0
        for r in 1:200
            sol_c = solve(remake(prob_h; noise = SellkeNoise(8040, r)), alg_hh_cut; save_transmission_tree = true)
            tr = sol_c.transmission_tree
            node_of_nid = Dict(tr.node_ids[k] => Int(tr.entity_ids[k] & 0x0000_ffff_ffff_ffff) for k in eachindex(tr.node_ids))
            for k in eachindex(tr.node_ids)
                inf_id = tr.infector[k]
                inf_id == 0 && continue
                if tr.infection_time[k] > 3.0
                    child_node = node_of_nid[tr.node_ids[k]]
                    donor_node = node_of_nid[inf_id]
                    if hh.household_of[child_node] == hh.household_of[donor_node]
                        within_after_cut += 1
                    else
                        between_after_cut += 1
                    end
                end
            end
        end
        @test between_after_cut == 0
        @test within_after_cut > 0

        # 4. Exact distributional parity between Households and MultiLayer (counts AND within-household donor share!)
        alg_hh_p = SellkeDiscrete(; dt = 1.0, contact = hh, initial_infected = [1],
                                  contact_interventions = [ContactIntervention(4.0; β_global = 0.05, β_local = 0.60)])
        alg_ml_p = SellkeDiscrete(; dt = 1.0, contact = ml, initial_infected = [1],
                                  contact_interventions = [ContactIntervention(4.0; β_global = 0.05, layer_scales = [0.5])])
        M_hm = 800
        hh_final = Vector{Float64}(undef, M_hm)
        ml_final = Vector{Float64}(undef, M_hm)
        hh_within = 0; hh_tot_sec = 0
        ml_within = 0; ml_tot_sec = 0
        for r in 1:M_hm
            sh = solve(remake(prob_h; noise = SellkeNoise(8050, r)), alg_hh_p; save_transmission_tree = true)
            sm = solve(remake(prob_h; noise = SellkeNoise(8050, r)), alg_ml_p; save_transmission_tree = true)
            hh_final[r] = Float64(N_h - 1 - sh.u[end][1])
            ml_final[r] = Float64(N_h - 1 - sm.u[end][1])
            for (sol_x, is_hh) in ((sh, true), (sm, false))
                tr = sol_x.transmission_tree
                node_of_nid = Dict(tr.node_ids[k] => Int(tr.entity_ids[k] & 0x0000_ffff_ffff_ffff) for k in eachindex(tr.node_ids))
                for k in eachindex(tr.node_ids)
                    tr.infector[k] == 0 && continue
                    same_h = hh.household_of[node_of_nid[tr.node_ids[k]]] == hh.household_of[node_of_nid[tr.infector[k]]]
                    if is_hh
                        hh_tot_sec += 1
                        same_h && (hh_within += 1)
                    else
                        ml_tot_sec += 1
                        same_h && (ml_within += 1)
                    end
                end
            end
        end
        @test abs(mean(hh_final) - mean(ml_final)) < 0.35
        @test abs((hh_within / hh_tot_sec) - (ml_within / ml_tot_sec)) < 0.03

        # 5. Simultaneous infection + donor recovery (Dirac(1.0) dwell) still attributes exact donor!
        rn_dirac = @sellke_network begin
            β, S + I --> 2I
            ~ Dirac(1.0), I --> R
        end
        prob_d1 = SellkeProblem(rn_dirac, [:S => N_h - 1, :I => 1, :R => 0], (0.0, 5.0), [:β => 1.0]; seed = 8060)
        sol_d1 = solve(prob_d1, SellkeDiscrete(; dt = 1.0, contact = hh, initial_infected = [1]);
                       save_transmission_tree = true)
        tr_d1 = sol_d1.transmission_tree
        @test length(tr_d1) > 1
        # Every non-founder case must have a valid positive donor nid (never 0!)
        for k in 2:length(tr_d1)
            @test tr_d1.infector[k] > 0
            @test tr_d1.infection_time[k] > tr_d1.infection_time[tr_d1.infector[k]]
            @test tr_d1.infection_time[k] <= tr_d1.recovery_time[tr_d1.infector[k]] + 1e-12
        end

        # 6. MultiLayer school closure (2 layers: households + schools): close layer 2 at t = 0 and at t = 2
        ml2 = MultiLayer(8, [
            (groups = [[1, 2], [3, 4], [5, 6], [7, 8]], β = 0.8, freq_dep = true),
            (groups = [[1, 3, 5, 7], [2, 4, 6, 8]],     β = 1.2, freq_dep = true),
        ]; β_global = 0.0)
        prob_ml2 = SellkeProblem(rn_sir, [:S => 7, :I => 1, :R => 0], (0.0, 8.0), [:β => 1.0, :γ => 0.15]; seed = 8070)
        alg_ml2_close = SellkeDiscrete(; dt = 1.0, contact = ml2, initial_infected = [1],
                                       contact_interventions = [ContactIntervention(0.0; layer_scales = [1.0, 0.0])])
        sol_ml2 = solve(prob_ml2, alg_ml2_close; save_transmission_tree = true)
        tr_ml2 = sol_ml2.transmission_tree
        infected_nodes = [Int(eid & 0x0000_ffff_ffff_ffff) for eid in tr_ml2.entity_ids]
        @test all(n -> n in (1, 2), infected_nodes)

        # Mid-run closure at day 2: zero cross-household (school-layer) infections after t = 2.0
        alg_ml2_d2 = SellkeDiscrete(; dt = 1.0, contact = ml2, initial_infected = [1],
                                    contact_interventions = [ContactIntervention(2.0; layer_scales = [1.0, 0.0])])
        hh_of_8 = [1, 1, 2, 2, 3, 3, 4, 4]
        cross_after_d2 = 0
        for r in 1:40
            s_d2 = solve(remake(prob_ml2; noise = SellkeNoise(8071, r)), alg_ml2_d2; save_transmission_tree = true)
            tr = s_d2.transmission_tree
            node_of_nid = Dict(tr.node_ids[k] => Int(tr.entity_ids[k] & 0x0000_ffff_ffff_ffff) for k in eachindex(tr.node_ids))
            for k in eachindex(tr.node_ids)
                tr.infector[k] == 0 && continue
                if tr.infection_time[k] > 2.0 && hh_of_8[node_of_nid[tr.node_ids[k]]] != hh_of_8[node_of_nid[tr.infector[k]]]
                    cross_after_d2 += 1
                end
            end
        end
        @test cross_after_d2 == 0

        # 7. SIRS reinfection on Households: verify ACTUAL reinfection occurs AND flags are exact
        rn_sirs = @sellke_network begin
            β, S + I --> 2I
            γ, I --> R
            ω, R --> S
        end
        prob_sirs = SellkeProblem(rn_sirs, [:S => 7, :I => 1, :R => 0], (0.0, 20.0),
                                  [:β => 1.5, :γ => 0.5, :ω => 0.5]; seed = 8080)
        sol_sirs = solve(prob_sirs, SellkeDiscrete(; dt = 1.0, contact = Households([4, 4]; β_global = 0.5, β_local = 1.5));
                         save_transmission_tree = true)
        caps_sirs = episode_capabilities(sol_sirs)
        @test caps_sirs.has_episodes
        @test caps_sirs.has_reinfection
        @test !caps_sirs.has_stable_entity_id
        # Verify at least one underlying node experienced > 1 episode
        node_los = [Int(eid & 0x0000_ffff_ffff_ffff) for eid in sol_sirs.transmission_tree.entity_ids]
        @test length(node_los) > length(unique(node_los))
    end

    @testset "ADR-012 Codex Audit Regressions (G04-G10, G14-G19)" begin
        # G04: Autonomous clock reactivation draws fresh hop key (never freezes on conditioned draw!)
        #      AND carry_autonomous = false activates genuinely inactive compartments (γ: 0 -> 1)
        for hm in (:exp_survival, :probability)
            prob_g04 = SellkeProblem(rn_sir, [:S => 0, :I => 500, :R => 0], (0.0, 4.0),
                                     [:β => 0.0, :γ => 0.5]; seed = 8401)
            ivs_g04 = [
                ScheduledIntervention(1.0, :γ => 0.0; carry_autonomous = true),
                ScheduledIntervention(2.0, :γ => 0.5; carry_autonomous = true),
            ]
            sol_g04 = solve(prob_g04, SellkeDiscrete(; dt = 1.0, hazard_mode = hm,
                                                     contact = Households(fill(5, 100); β_global = 0.0, β_local = 0.0),
                                                     interventions = ivs_g04); saveat = 0.0:1.0:4.0)
            I_d1 = sol_g04.u[2][2]
            I_d2 = sol_g04.u[3][2]
            I_d3 = sol_g04.u[4][2]
            @test I_d2 == I_d1          # recovery paused during (1, 2]
            p_rec = hm === :probability ? 0.5 : -expm1(-0.5)
            @test abs((I_d2 - I_d3) / I_d2 - p_rec) < 0.08  # fresh recoveries resume on (2, 3]!
        end

        prob_inact = SellkeProblem(rn_sir, [:S => 0, :I => 2, :R => 0], (0.0, 2.0), [:β => 0.0, :γ => 0.0]; seed = 8402)
        iv_act = [ScheduledIntervention(1.0, :γ => 1.0; carry_autonomous = false)]
        sol_inact_net = solve(prob_inact, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability,
                                                         contact = complete_network(2; weight = 0.5),
                                                         interventions = iv_act))
        sol_inact_hh = solve(prob_inact, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability,
                                                        contact = Households([2]; β_global = 0.0, β_local = 0.0),
                                                        interventions = iv_act))
        @test sol_inact_net.u[end][2] == 0
        @test sol_inact_hh.u[end][2] == 0

        # G05: Summed-per-compartment baseline normalization + post-horizon intervention invariance
        rn_two_inf = @sellke_network begin
            β, S + I --> 2I
            α, S + I --> I + E
            γ, I --> R
            σ, E --> I
        end
        hh_g05 = Households([201]; β_global = 0.0, β_local = 0.5, freq_dep_local = false)
        prob_g05 = SellkeProblem(rn_two_inf, [:S => 200, :I => 1, :E => 0, :R => 0], (0.0, 1.0),
                                 [:β => 0.5, :α => 0.5, :γ => 0.1, :σ => 0.5]; seed = 8405)
        sol_g05_no = solve(prob_g05, SellkeDiscrete(; dt = 1.0, contact = hh_g05))
        sol_g05_post = solve(prob_g05, SellkeDiscrete(; dt = 1.0, contact = hh_g05,
                                                      interventions = [ScheduledIntervention(2.0, :γ => 0.1)]))
        @test sol_g05_no.u == sol_g05_post.u

        # G06: Zero transmission parameter (β = 0 at t0 -> 1, and β = 1 -> 0 -> 1) never throws
        net_g06 = complete_network(6; weight = 1.0 / 6.0)
        prob_b0 = SellkeProblem(rn_sir, [:S => 5, :I => 1, :R => 0], (0.0, 4.0), [:β => 0.0, :γ => 0.0]; seed = 8406)
        sol_b0_on = solve(prob_b0, SellkeDiscrete(; dt = 1.0, contact = net_g06,
                                                  interventions = [ScheduledIntervention(1.0, :β => 1.5)]))
        @test sol_b0_on.retcode == SciMLBase.ReturnCode.Success
        @test sol_b0_on.u[2][1] == 5   # zero infection on day 1 when β = 0

        prob_b1 = SellkeProblem(rn_sir, [:S => 5, :I => 1, :R => 0], (0.0, 4.0), [:β => 1.5, :γ => 0.0]; seed = 8407)
        sol_b1_shut = solve(prob_b1, SellkeDiscrete(; dt = 1.0, contact = Households([6]; β_global = 0.0, β_local = 1.5),
                                                    interventions = [
                                                        ScheduledIntervention(0.0, :β => 0.0),
                                                        ScheduledIntervention(1.0, :β => 1.5),
                                                    ]))
        @test sol_b1_shut.retcode == SciMLBase.ReturnCode.Success
        @test sol_b1_shut.u[2][1] == 5

        # G07: Activating inactive SEIR progression (σ: 0 -> 1) preserves full TransmissionTree
        rn_seir = @sellke_network begin
            β, S + I --> E + I
            σ, E --> I
            γ, I --> R
        end
        prob_g07 = SellkeProblem(rn_seir, [:S => 1, :E => 1, :I => 0, :R => 0], (0.0, 4.0),
                                 [:β => 1.0, :σ => 0.0, :γ => 0.0]; seed = 8408)
        iv_g07 = [ScheduledIntervention(1.0, :σ => 1.0; carry_autonomous = true)]
        for c_g07 in (complete_network(2; weight = 1.0), Households([2]; β_global = 0.0, β_local = 2.0))
            sol_g07 = solve(prob_g07, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability,
                                                     contact = c_g07, interventions = iv_g07);
                            save_transmission_tree = true)
            @test length(sol_g07.transmission_tree) == 2
            @test episode_capabilities(sol_g07).has_episodes
        end

        # G08: Simultaneous probability-one local & global channels on Households with tree enabled
        hh_p1 = Households([2]; β_global = 2.0, β_local = 2.0)
        prob_p1 = SellkeProblem(rn_sir, [:S => 1, :I => 1, :R => 0], (0.0, 2.0), [:β => 1.0, :γ => 0.0]; seed = 8409)
        alg_p1 = SellkeDiscrete(; dt = 1.0, hazard_mode = :probability, contact = hh_p1)
        sol_p1_off = solve(prob_p1, alg_p1; save_transmission_tree = false)
        sol_p1_on  = solve(prob_p1, alg_p1; save_transmission_tree = true)
        @test sol_p1_on.u == sol_p1_off.u
        @test length(sol_p1_on.transmission_tree) == 2

        # G09: Probability-one multi-compartment household donor ties match donor-contact multiplicity (1/4)
        rn_ij = @sellke_network begin
            β, S + I --> 2I
            β, S + J --> I + J
            γ, I --> R
            γ, J --> R
        end
        hh_ij = Households([5]; β_global = 0.0, β_local = 5.0)
        prob_ij = SellkeProblem(rn_ij, [:S => 1, :I => 1, :J => 3, :R => 0], (0.0, 1.0), [:β => 1.0, :γ => 0.0])
        alg_ij = SellkeDiscrete(; dt = 1.0, hazard_mode = :probability, contact = hh_ij)
        n_I_donor = 0
        M_ij = 800
        for r in 1:M_ij
            s_ij = solve(remake(prob_ij; noise = SellkeNoise(8410, r)), alg_ij; save_transmission_tree = true)
            tr = s_ij.transmission_tree
            sec_k = findfirst(k -> tr.infection_time[k] > 0.0, eachindex(tr.node_ids))
            tr.donor_compartment[sec_k] === :I && (n_I_donor += 1)
        end
        @test abs(n_I_donor / M_ij - 0.25) < 0.06

        # G10: Partial final :probability step applies due interventions & drains instantaneous exits
        rn_dirac_p = @sellke_network begin
            β, S + I --> 2I
            ~ Dirac(τ), I --> R
        end
        prob_g10 = SellkeProblem(rn_dirac_p, [:S => 0, :I => 2, :R => 0], (0.0, 1.5), [:β => 0.0, :τ => 4.0]; seed = 8411)
        iv_g10 = [ScheduledIntervention(1.25, :τ => 0.0; carry_autonomous = true)]
        for c_g10 in (complete_network(2; weight = 0.5), Households([2]; β_global = 0.0, β_local = 0.0))
            sol_g10 = solve(prob_g10, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability,
                                                     contact = c_g10, interventions = iv_g10))
            @test sol_g10.u[end][2] == 0
            @test sol_g10.u[end][3] == 2
        end

        # G14: One-way precursor J -> S on Households does NOT falsely report has_reinfection = true
        rn_prec = @sellke_network begin
            β, S + I --> 2I
            ~ Dirac(1.0), J --> S
            γ, I --> R
        end
        prob_g14 = SellkeProblem(rn_prec, [:S => 0, :J => 1, :I => 1, :R => 0], (0.0, 3.0), [:β => 1.0, :γ => 0.0]; seed = 8412)
        sol_g14 = solve(prob_g14, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability,
                                                 contact = Households([2]; β_global = 0.0, β_local = 2.0));
                        save_transmission_tree = true)
        caps_g14 = episode_capabilities(sol_g14)
        @test !caps_g14.has_reinfection

        # G15: Off-grid discrete intervention landing at horizon (t=1.5 -> effective boundary 2.0 == horizon)
        rn_sirs_g15 = @sellke_network begin
            β, S + I --> 2I
            γ, I --> R
            ω, R --> S
        end
        prob_g15 = SellkeProblem(rn_sirs_g15, [:S => 4, :I => 2, :R => 0], (0.0, 2.0),
                                 [:β => 1.0, :γ => 0.4, :ω => 0.0]; seed = 8413)
        sol_g15 = solve(prob_g15, SellkeDiscrete(; dt = 1.0, contact = Households([3, 3]; β_global = 0.2, β_local = 0.8),
                                                 interventions = [ScheduledIntervention(1.5, :ω => 0.5)]);
                        save_transmission_tree = true)
        caps_g15 = episode_capabilities(sol_g15)
        @test !caps_g15.has_reinfection
        @test caps_g15.has_stable_entity_id

        # G16: MaxIters never leaves saved timestamps beyond attained_time
        rn_d2 = @sellke_network begin
            β, S + I --> 2I
            ~ Dirac(2.0), I --> R
        end
        prob_g16 = SellkeProblem(rn_d2, [:S => 1, :I => 1, :R => 0], (0.0, 2.0), [:β => 1.0]; seed = 8414)
        for c_g16 in (Households([2]; β_global = 0.0, β_local = 2.0), complete_network(2; weight = 1.0))
            sol_g16 = solve(prob_g16, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability, contact = c_g16);
                            saveat = [0.0, 1.0, 1.5, 2.0], maxevents = 1)
            @test sol_g16.retcode == SciMLBase.ReturnCode.MaxIters
            @test maximum(sol_g16.t) <= sol_g16.attained_time + 1e-12
        end

        # G17: Occupancy-independent :probability validation + t == t0 ContactIntervention consistency
        net_g17 = NetworkContact(2, [(1, 2, 1.0)])
        prob_g17_no_s = SellkeProblem(rn_sir, [:S => 0, :I => 2, :R => 0], (0.0, 2.0), [:β => 0.6, :γ => 0.0]; seed = 8415)
        @test_throws DomainError solve(prob_g17_no_s, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability,
                                                                     contact = net_g17,
                                                                     contact_interventions = [ContactIntervention(0.0; edge_scale = 2.0)]))
        net_g17_w2 = NetworkContact(2, [(1, 2, 2.0)])
        prob_g17_t0 = SellkeProblem(rn_sir, [:S => 1, :I => 1, :R => 0], (0.0, 2.0), [:β => 0.8, :γ => 0.0]; seed = 8416)
        sol_g17_pre = solve(prob_g17_t0, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability, contact = net_g17_w2,
                                                        contact_interventions = [ContactIntervention(-1.0; edge_scale = 0.5)]))
        sol_g17_at0 = solve(prob_g17_t0, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability, contact = net_g17_w2,
                                                        contact_interventions = [ContactIntervention(0.0; edge_scale = 0.5)]))
        @test sol_g17_pre.u == sol_g17_at0.u

        # G18: Positional ContactIntervention validation, post-construction mutation guard & start_discrete validation
        @test_throws ArgumentError ContactIntervention(0.0, nothing, nothing, -0.5, nothing)
        civ_mut = ContactIntervention(1.0; layer_scales = [1.0])
        civ_mut.layer_scales[1] = -0.2
        ml_g18 = MultiLayer(2, [(groups = [[1, 2]], β = 0.5, freq_dep = true)])
        @test_throws ArgumentError solve(prob_g17_t0, SellkeDiscrete(; contact = ml_g18, contact_interventions = [civ_mut]))
        prob_wm_g18 = SellkeProblem(rn_sir_freq, [:S => 9, :I => 1, :R => 0], (0.0, 3.0),
                                    [:β => 0.5, :γ => 0.2, :N => 10.0])
        @test_throws ArgumentError start_discrete(prob_wm_g18,
            SellkeDiscrete(; contact = WellMixed(), contact_interventions = [ContactIntervention(1.0; edge_scale = 0.5)]))

        # G19: Analytical 3-person household donor-channel share benchmark (exact 0.75 in :exp_survival, ~0.7669 in :probability)
        # Household 1: {1 (S), 2 (I)}; Household 2: {3 (I)}; β_local = 0.4 (freq_dep=false -> 0.4), β_global = 0.6 (N=3 -> 0.2 each, 2 donors -> 0.4 total? No, 1 donor in hh + 2 global)
        # Use freq_dep_local = true on sizes [2, 1]: hh1 has 1 S + 1 I (loc rate β_loc/2 = 0.3), hh2 has 1 I; glob rate β_glob/3 = 0.15 each => tot_glob = 0.30, loc = 0.30 => same-hh prob = (0.30 + 0.15) / (0.30 + 0.30) = 0.75!
        hh_3 = Households([2, 1]; β_global = 0.45, β_local = 0.60, freq_dep_local = true)
        prob_3 = SellkeProblem(rn_sir, [:S => 1, :I => 2, :R => 0], (0.0, 1.0), [:β => 1.0, :γ => 0.0])
        alg_3_exp = SellkeDiscrete(; dt = 1.0, hazard_mode = :exp_survival, contact = hh_3, initial_infected = [2, 3])
        alg_3_prb = SellkeDiscrete(; dt = 1.0, hazard_mode = :probability,  contact = hh_3, initial_infected = [2, 3])
        # Exact theoretical same-hh donor fraction (donor == node 2, via local + node 2's global share):
        # :exp_survival: (0.30 + 0.15) / (0.30 + 0.30) = 0.75
        # :probability : (-log(1 - 0.30) + -log(1 - 0.15)) / (-log(1 - 0.30) + 2 * -log(1 - 0.15))
        p_same_exp_exact = 0.75
        h_loc_p = -log1p(-0.30); h_g1_p = -log1p(-0.15)
        p_same_prb_exact = (h_loc_p + h_g1_p) / (h_loc_p + 2.0 * h_g1_p)
        for (alg_3, p_ex, base_seed) in ((alg_3_exp, p_same_exp_exact, 8420), (alg_3_prb, p_same_prb_exact, 8430))
            n_inf_3 = 0; n_same_3 = 0
            for r in 1:2000
                s3 = solve(remake(prob_3; noise = SellkeNoise(base_seed, r)), alg_3; save_transmission_tree = true)
                tr = s3.transmission_tree
                sec_k = findfirst(k -> tr.infection_time[k] > 0.0, eachindex(tr.node_ids))
                sec_k === nothing && continue
                n_inf_3 += 1
                donor_nid = tr.infector[sec_k]
                donor_idx = findfirst(==(donor_nid), tr.node_ids)
                donor_node = Int(tr.entity_ids[donor_idx] & 0x0000_ffff_ffff_ffff)
                donor_node == 2 && (n_same_3 += 1)
            end
            @test n_inf_3 > 500
            se_3 = sqrt(p_ex * (1.0 - p_ex) / n_inf_3)
            @test abs(n_same_3 / n_inf_3 - p_ex) < 4.5 * se_3
        end
    end
end
