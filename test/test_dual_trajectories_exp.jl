using Test
using Catalyst
using Distributions
using Random
using Statistics
using Sellke

@testset "ADR-014 Compositional Dual Trajectories (True + Observed/Belief Open Machines)" begin
    Exp = Sellke.Experimental

    # -----------------------------------------------------------------------
    # 1. Namespace isolation
    # -----------------------------------------------------------------------
    @testset "1. Experimental namespace isolation" begin
        for sym in (:AbstractEpidemicMachine, :AbstractObservationChannel, :AbstractBeliefController,
                    :DualTrajectory, :read_true_state, :step_epidemic!,
                    :read_obs_state, :observe_step!, :predict_belief!, :choose_test_action,
                    :assimilate_and_control!, :read_belief_state,
                    :SellkeDiscreteMachine, :NetworkSIRMachine, :LocalSIRPop, :CoupledPopulationsMachine,
                    :DelayedCaseChannel, :IndividualTestingChannel,
                    :NoControlController, :ObservedThresholdController, :DelayedTriageController,
                    :RBPFTestIsolateController, :SMC2TestIsolateController,
                    :run_dual_trajectory, :compare_surveillance_counterfactuals)
            @test !(sym in names(Sellke))
            @test sym in names(Exp)
        end
    end

    # -----------------------------------------------------------------------
    # 2. SellkeDiscreteMachine bit-for-bit parity with core SellkeDiscrete +
    #    DelayedCaseChannel queue conservation + reactive observed-case trigger
    # -----------------------------------------------------------------------
    @testset "2. SellkeDiscreteMachine parity, delay queue conservation & reactive trigger" begin
        sir = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        N_pop = 200
        prob = SellkeProblem(sir, [:S => 195, :I => 5, :R => 0], (0.0, 25.0),
                             [:β => 0.55, :γ => 0.15, :N => Float64(N_pop)];
                             equivalence = :counts)
        alg = SellkeDiscrete(; dt = 1.0)

        # 2a. Open-loop bit-for-bit parity with core solve(prob, alg; noise = SellkeNoise(seed, 1))
        epi = Exp.SellkeDiscreteMachine(prob, alg; epi_seed = 4201, mutable_params = [:β])
        obs = Exp.DelayedCaseChannel(; report_prob = 0.6, delay_weights = [0.2, 0.5, 0.3])
        ctrl = Exp.NoControlController()
        tr = Exp.run_dual_trajectory(epi, obs, ctrl, 25; epi_seed = 4201, obs_seed = 4201, ctrl_seed = 4201)

        sol_ref = solve(prob, alg; noise = SellkeNoise(4201, 1), saveat = 0.0:1.0:25.0)
        for k in 0:25
            @test tr.true_states[k + 1].counts == Int.(sol_ref.u[k + 1])
            @test tr.true_states[k + 1].time == Float64(k)
        end
        # Exact conservation inside DelayedCaseChannel: reported + pending == ascertained
        @test obs.cumulative_reported + sum(obs.queue) == obs.cumulative_ascertained
        @test tr.obs_states[end].cumulative_reported == sum(y.reported_cases for y in tr.observations)

        # 2b. Reactive ObservedThresholdController triggers :β => ScaleEffect(0.3) strictly on observed cases,
        #     and resulting true trajectory matches full core replay with ScheduledIntervention bit-for-bit!
        epi_r = Exp.SellkeDiscreteMachine(prob, alg; epi_seed = 4202, mutable_params = [:β])
        obs_r = Exp.DelayedCaseChannel(; report_prob = 0.5, delay_weights = [0.1, 0.4, 0.5])
        ctrl_r = Exp.ObservedThresholdController(; trigger_threshold = 4,
                                                 window = 2,
                                                 on_trigger_action = :β => ScaleEffect(0.3))
        tr_r = Exp.run_dual_trajectory(epi_r, obs_r, ctrl_r, 25;
                                       epi_seed = 4202, obs_seed = 4202, ctrl_seed = 4202)
        trig_steps = tr_r.belief_states[end].trigger_steps
        @test length(trig_steps) == 1
        k_trig = trig_steps[1]
        # Verify trigger happened strictly at the first step where 2-day rolling observed >= 4
        y_vec = [y.reported_cases for y in tr_r.observations]
        for k in 0:(k_trig - 1)
            lo = max(1, k + 1 - 1)
            @test sum(y_vec[lo:(k + 1)]) < 4
        end
        @test sum(y_vec[max(1, k_trig):(k_trig + 1)]) >= 4
        @test length(epi_r.control_history) == 1

        # Replay in core SellkeDiscrete with ScheduledIntervention at t = Float64(k_trig) -> bit-for-bit match!
        alg_replay = SellkeDiscrete(; dt = 1.0,
                                    interventions = [ScheduledIntervention(Float64(k_trig), [:β => 0.3 * 0.55])])
        sol_replay = solve(prob, alg_replay; noise = SellkeNoise(4202, 1), saveat = 0.0:1.0:25.0)
        for k in 0:25
            @test tr_r.true_states[k + 1].counts == Int.(sol_replay.u[k + 1])
        end

        # 2c. Vector-of-pairs parity: [:β => ScaleEffect(0.3)] and [:β => 0.3 * 0.55] both match replay
        for act in Any[[:β => ScaleEffect(0.3)], [:β => 0.3 * 0.55]]
            epi_v = Exp.SellkeDiscreteMachine(prob, alg; epi_seed = 4202, mutable_params = [:β])
            obs_v = Exp.DelayedCaseChannel(; report_prob = 0.5, delay_weights = [0.1, 0.4, 0.5])
            ctrl_v = Exp.ObservedThresholdController(; trigger_threshold = 4, window = 2,
                                                     on_trigger_action = act)
            tr_v = Exp.run_dual_trajectory(epi_v, obs_v, ctrl_v, 25;
                                           epi_seed = 4202, obs_seed = 4202, ctrl_seed = 4202)
            for k in 0:25
                @test tr_v.true_states[k + 1].counts == Int.(sol_replay.u[k + 1])
            end
        end

        # 2d. SIRS exact reaction-ledger incidence (waning R -> S does NOT mask true infections!)
        sirs = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
            ω, R --> S
        end
        prob_sirs = SellkeProblem(sirs, [:S => 100, :I => 20, :R => 80], (0.0, 15.0),
                                  [:β => 0.65, :γ => 0.2, :ω => 0.12, :N => 200.0];
                                  equivalence = :counts)
        epi_sirs = Exp.SellkeDiscreteMachine(prob_sirs, alg; epi_seed = 4299)
        tr_sirs = Exp.run_dual_trajectory(epi_sirs,
                                          Exp.DelayedCaseChannel(; report_prob = 1.0),
                                          Exp.NoControlController(), 15;
                                          epi_seed = 4299, obs_seed = 4299, ctrl_seed = 4299)
        # Sum of step new_infections must equal EXACT total count of reaction 1 firings in ev_rxs!
        total_step_inc = sum(st.new_infections for st in tr_sirs.true_states)
        total_rx1 = count(==(1), epi_sirs.state.ev_rxs)
        @test total_step_inc == total_rx1
        @test total_step_inc > max(0, 100 - tr_sirs.true_states[end].counts[1])  # waning replenished S!
        @test tr_sirs.obs_states[end].cumulative_ascertained == total_rx1
        @test tr_sirs.obs_states[end].cumulative_reported == total_rx1

        # 2e. susceptible_species = nothing emits `missing` incidence (and DelayedCaseChannel rejects it)
        epi_noinc = Exp.SellkeDiscreteMachine(prob, alg; epi_seed = 4201, susceptible_species = nothing)
        @test ismissing(Exp.read_true_state(epi_noinc).new_infections)
        @test_throws ArgumentError Exp.run_dual_trajectory(
            epi_noinc, Exp.DelayedCaseChannel(), Exp.NoControlController(), 2)
    end

    # -----------------------------------------------------------------------
    # 3. Keyed surveillance counterfactuals (CRN coupling across reporting lags)
    # -----------------------------------------------------------------------
    @testset "3. Keyed surveillance counterfactuals: reporting delay vs outbreak size" begin
        sir = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        N_pop = 250
        prob = SellkeProblem(sir, [:S => 244, :I => 6, :R => 0], (0.0, 30.0),
                             [:β => 0.60, :γ => 0.15, :N => Float64(N_pop)];
                             equivalence = :counts)
        alg = SellkeDiscrete(; dt = 1.0)
        make_epi = s -> Exp.SellkeDiscreteMachine(prob, alg; epi_seed = s, mutable_params = [:β])

        # Verify exact pre-trigger CRN pathwise identity between no_control and instant_trigger
        tr_nc = Exp.run_dual_trajectory(make_epi(5001),
                                        Exp.DelayedCaseChannel(; report_prob = 0.5, delay_weights = [1.0]),
                                        Exp.NoControlController(), 30;
                                        epi_seed = 5001, obs_seed = 5001, ctrl_seed = 5001)
        tr_in = Exp.run_dual_trajectory(make_epi(5001),
                                        Exp.DelayedCaseChannel(; report_prob = 0.5, delay_weights = [1.0]),
                                        Exp.ObservedThresholdController(; trigger_threshold = 5,
                                                                        window = 2,
                                                                        on_trigger_action = :β => ScaleEffect(0.25)),
                                        30; epi_seed = 5001, obs_seed = 5001, ctrl_seed = 5001)
        k_t = tr_in.belief_states[end].trigger_steps[1]
        for k in 0:k_t
            @test tr_nc.true_states[k + 1].counts == tr_in.true_states[k + 1].counts
            @test tr_nc.observations[k + 1] == tr_in.observations[k + 1]
        end

        # Verify decoupled ascertainment vs delay RNG: varying ONLY delay_weights keeps
        # daily ascertained_today bit-for-bit identical under identical epidemic!
        tr_del0 = Exp.run_dual_trajectory(make_epi(5001),
                                          Exp.DelayedCaseChannel(; report_prob = 0.5, delay_weights = [1.0]),
                                          Exp.NoControlController(), 30;
                                          epi_seed = 5001, obs_seed = 5001, ctrl_seed = 5001)
        tr_del5 = Exp.run_dual_trajectory(make_epi(5001),
                                          Exp.DelayedCaseChannel(; report_prob = 0.5, delay_weights = [0.0, 0.0, 0.2, 0.4, 0.4]),
                                          Exp.NoControlController(), 30;
                                          epi_seed = 5001, obs_seed = 5001, ctrl_seed = 5001)
        for k in 0:30
            @test tr_del0.obs_states[k + 1].ascertained_today == tr_del5.obs_states[k + 1].ascertained_today
        end

        scenarios = [
            :no_control => (
                s -> Exp.DelayedCaseChannel(; report_prob = 0.5, delay_weights = [1.0]),
                s -> Exp.NoControlController(),
            ),
            :delayed_5d => (
                s -> Exp.DelayedCaseChannel(; report_prob = 0.5, delay_weights = [0.0, 0.0, 0.0, 0.2, 0.4, 0.4]),
                s -> Exp.ObservedThresholdController(; trigger_threshold = 5, window = 2,
                                                     on_trigger_action = :β => ScaleEffect(0.25)),
            ),
            :instant_0d => (
                s -> Exp.DelayedCaseChannel(; report_prob = 0.5, delay_weights = [1.0]),
                s -> Exp.ObservedThresholdController(; trigger_threshold = 5, window = 2,
                                                     on_trigger_action = :β => ScaleEffect(0.25)),
            ),
        ]
        cmp = Exp.compare_surveillance_counterfactuals(make_epi, scenarios, 30,
                                                       tr -> Float64(N_pop - tr.true_states[end].counts[1]);
                                                       replicates = 40, base_seed = 5100)
        @test cmp.names == [:no_control, :delayed_5d, :instant_0d]
        @test cmp.paired_corr[1] == 1.0
        @test isfinite(cmp.paired_corr[2]) && isfinite(cmp.paired_corr[3])
        # Instant surveillance produces strictly smaller outbreaks than 5-day delayed surveillance,
        # which in turn beats no control!
        @test cmp.means[3] < cmp.means[2] < cmp.means[1]
        @test cmp.diff_vs_first[3] < cmp.diff_vs_first[2] < 0.0

        # Cancellation-free paired difference check at large baseline offset
        cmp_big = Exp.compare_surveillance_counterfactuals(
            make_epi, scenarios[1:2], 10,
            tr -> 1.0e12 + Float64(tr.true_states[end].counts[1]);
            replicates = 5, base_seed = 5200)
        expected_d = cmp_big.values[:, 2] .- cmp_big.values[:, 1]
        @test cmp_big.diff_vs_first[2] == sum(expected_d) / 5
    end

    # -----------------------------------------------------------------------
    # 4. Synchronous parallel open-machine wiring (`CoupledPopulationsMachine`)
    # -----------------------------------------------------------------------
    @testset "4. CoupledPopulationsMachine synchronous wiring vs monolithic reference" begin
        B = [0.45 0.15;
             0.20 0.35]
        γA, γB = 0.20, 0.25
        SA0, IA0, SB0, IB0 = 28, 2, 30, 0
        K_c = 8
        M_c = 4000

        # Wired CoupledPopulationsMachine ensemble
        fin_A_w = zeros(Float64, M_c); fin_B_w = zeros(Float64, M_c)
        for r in 1:M_c
            m = Exp.CoupledPopulationsMachine([Exp.LocalSIRPop(SA0, IA0, 0, γA),
                                               Exp.LocalSIRPop(SB0, IB0, 0, γB)], B)
            tr = Exp.run_dual_trajectory(m, Exp.DelayedCaseChannel(; report_prob = 1.0),
                                         Exp.NoControlController(), K_c;
                                         epi_seed = 6000 + r, obs_seed = 1, ctrl_seed = 1)
            st = tr.true_states[end]
            @test st.S[1] + st.I[1] + st.R[1] == 30
            @test st.S[2] + st.I[2] + st.R[2] == 30
            fin_A_w[r] = SA0 - st.S[1]
            fin_B_w[r] = SB0 - st.S[2]
        end

        # Independent monolithic 2-group chain-binomial reference
        rng_m = MersenneTwister(6999)
        fin_A_m = zeros(Float64, M_c); fin_B_m = zeros(Float64, M_c)
        p_rec_A = -expm1(-γA); p_rec_B = -expm1(-γB)
        for r in 1:M_c
            sA, iA, rA = SA0, IA0, 0
            sB, iB, rB = SB0, IB0, 0
            for _ in 1:K_c
                hA = B[1, 1] * (iA / 30) + B[1, 2] * (iB / 30)
                hB = B[2, 1] * (iA / 30) + B[2, 2] * (iB / 30)
                nIA = sA > 0 ? rand(rng_m, Binomial(sA, -expm1(-hA))) : 0
                nRA = iA > 0 ? rand(rng_m, Binomial(iA, p_rec_A)) : 0
                nIB = sB > 0 ? rand(rng_m, Binomial(sB, -expm1(-hB))) : 0
                nRB = iB > 0 ? rand(rng_m, Binomial(iB, p_rec_B)) : 0
                sA -= nIA; iA += nIA - nRA; rA += nRA
                sB -= nIB; iB += nIB - nRB; rB += nRB
            end
            fin_A_m[r] = SA0 - sA
            fin_B_m[r] = SB0 - sB
        end
        se_A = sqrt(var(fin_A_w) / M_c + var(fin_A_m) / M_c)
        se_B = sqrt(var(fin_B_w) / M_c + var(fin_B_m) / M_c)
        @test abs(mean(fin_A_w) - mean(fin_A_m)) < 3.5 * se_A
        @test abs(mean(fin_B_w) - mean(fin_B_m)) < 3.5 * se_B

        # Duplicate LocalSIRPop reference aliasing guard ([p, p] must stay independent!)
        p_shared = Exp.LocalSIRPop(10, 2, 0, 0.2)
        m_dup = Exp.CoupledPopulationsMachine([p_shared, p_shared], [0.6 0.0; 0.0 0.6])
        @test m_dup.pops[1] !== m_dup.pops[2]
        @test m_dup.pops[1] !== p_shared
        Exp.step_epidemic!(m_dup, nothing, MersenneTwister(6123))
        @test p_shared.S == 10 && p_shared.I == 2 && p_shared.R == 0
        @test m_dup.pops[1].S + m_dup.pops[1].I + m_dup.pops[1].R == 12
        @test m_dup.pops[2].S + m_dup.pops[2].I + m_dup.pops[2].R == 12
    end

    # -----------------------------------------------------------------------
    # 5. NetworkSIRMachine + IndividualTestingChannel (with lab turnaround) +
    #    RBPFTestIsolateController / SMC2TestIsolateController / DelayedTriageController
    # -----------------------------------------------------------------------
    @testset "5. Compositional network surveillance, lab turnaround & RBPF/SMC² controllers" begin
        N_n = 12
        A_n = zeros(Float64, N_n, N_n)
        for i in 1:(N_n - 1)
            A_n[i + 1, i] = 1.0; A_n[i, i + 1] = 1.0
        end
        A_n[4, 1] = 1.0; A_n[1, 4] = 1.0
        P_n = 0.45 .* A_n
        rec_n = fill(0.25, N_n)

        # 5a. IndividualTestingChannel turnaround_delay = 2 conservation & lag check
        epi_d = Exp.NetworkSIRMachine(P_n, rec_n, [1]; init_seed = 7001)
        obs_d = Exp.IndividualTestingChannel(; sensitivity = 0.9, specificity = 0.99, turnaround_delay = 2)
        ctrl_d = Exp.DelayedTriageController(N_n; budget = 2, test_steps = 1:6, isolate_positive = true)
        tr_d = Exp.run_dual_trajectory(epi_d, obs_d, ctrl_d, 6;
                                       epi_seed = 7001, obs_seed = 7002, ctrl_seed = 7003)
        # Steps 0, 1, 2 release 0 results (first collected at step 1 -> released at step 3!)
        @test isempty(tr_d.observations[1].tests)
        @test isempty(tr_d.observations[2].tests)
        @test isempty(tr_d.observations[3].tests)
        @test length(tr_d.observations[4].tests) == 2
        @test all(o -> o.step == 1, tr_d.observations[4].tests)
        for k in 0:6
            os = tr_d.obs_states[k + 1]
            @test os.tests_collected == os.results_released + os.pending_in_lab
        end

        # 5b. Compositional RBPFTestIsolateController maintains exact isolation parity
        epi_rb = Exp.NetworkSIRMachine(P_n, rec_n, [1]; init_seed = 7101)
        obs_rb = Exp.IndividualTestingChannel(; sensitivity = 0.9, specificity = 0.99, turnaround_delay = 0)
        ctrl_rb = Exp.RBPFTestIsolateController(P_n, rec_n, [1];
                                                budget = 2, policy = :max_downstream_risk,
                                                test_steps = 1:6, n_particles = 64)
        tr_rb = Exp.run_dual_trajectory(epi_rb, obs_rb, ctrl_rb, 6;
                                        epi_seed = 7101, obs_seed = 7101, ctrl_seed = 7101)
        # Isolation applied to epi at start of step k+1 matches belief isolated at end of step k
        for k in 1:5
            @test tr_rb.true_states[k + 2].isolated == tr_rb.belief_states[k + 1].isolated
        end
        @test all(b -> b.collapsed_at === nothing, tr_rb.belief_states)

        # 5c. Compositional SMC2TestIsolateController tracks both state & online parameter trajectories!
        epi_s2 = Exp.NetworkSIRMachine(P_n, rec_n, [1]; init_seed = 7201)
        obs_s2 = Exp.IndividualTestingChannel(; sensitivity = 0.9, specificity = 0.99, turnaround_delay = 0)
        ctrl_s2 = Exp.SMC2TestIsolateController(A_n, [1];
                                                budget = 2, policy = :max_param_info_gain,
                                                p_edge_prior = (2.0, 2.0), p_rec_prior = (2.0, 2.0),
                                                test_steps = 1:5, n_theta = 32, n_state = 16,
                                                init_seed = 7202)
        tr_s2 = Exp.run_dual_trajectory(epi_s2, obs_s2, ctrl_s2, 5;
                                        epi_seed = 7201, obs_seed = 7202, ctrl_seed = 7203)
        @test tr_s2.belief_states[end].param_names == [:p_edge, :p_rec]
        @test all(x -> 0.0 < x < 1.0, tr_s2.belief_states[end].param_mean)
        for k in 1:4
            @test tr_s2.true_states[k + 2].isolated == tr_s2.belief_states[k + 1].isolated
        end

        # 5d. Directed 3-node chain 1 -> 2 -> 3 deterministic transition & isolation check
        P_dir = [0.0 0.0 0.0;
                 1.0 0.0 0.0;
                 0.0 1.0 0.0]
        rec_dir = [0.0, 0.0, 0.0]
        m_dir = Exp.NetworkSIRMachine(P_dir, rec_dir, [1]; init_seed = 7301)
        Exp.step_epidemic!(m_dir, nothing, MersenneTwister(1))
        @test Exp.read_true_state(m_dir).node_states == Int8[1, 1, 0]
        # Isolate node 2 before step 2 -> node 3 must remain S!
        Exp.step_epidemic!(m_dir, (isolate_nodes = [2],), MersenneTwister(2))
        @test Exp.read_true_state(m_dir).node_states == Int8[1, 1, 0]
        # Also verify hazard_scale = 0 blocks transmission
        m_dir2 = Exp.NetworkSIRMachine(P_dir, rec_dir, [1]; init_seed = 7301)
        Exp.step_epidemic!(m_dir2, (hazard_scale = 0.0,), MersenneTwister(1))
        @test Exp.read_true_state(m_dir2).node_states == Int8[1, 0, 0]

        # 5e. Assay misspecification guard: rejected by default, allowed with allow_misspecified_assay = true
        obs_mis = Exp.IndividualTestingChannel(; sensitivity = 0.7, specificity = 0.95, turnaround_delay = 0)
        ctrl_strict = Exp.RBPFTestIsolateController(P_n, rec_n, [1]; sensitivity = 0.9, specificity = 0.99, n_particles = 16)
        @test_throws ArgumentError Exp.run_dual_trajectory(
            Exp.NetworkSIRMachine(P_n, rec_n, [1]), obs_mis, ctrl_strict, 2)
        ctrl_mis = Exp.RBPFTestIsolateController(P_n, rec_n, [1]; sensitivity = 0.9, specificity = 0.99,
                                                 n_particles = 16, allow_misspecified_assay = true)
        tr_mis = Exp.run_dual_trajectory(Exp.NetworkSIRMachine(P_n, rec_n, [1]), obs_mis, ctrl_mis, 2)
        @test length(tr_mis.steps) == 3
    end

    # -----------------------------------------------------------------------
    # 6. Validation guards & Codex audit regression invariants
    # -----------------------------------------------------------------------
    @testset "6. Validation guards & Codex audit invariants" begin
        @test_throws ArgumentError Exp.DelayedCaseChannel(; report_prob = 1.5)
        @test_throws ArgumentError Exp.DelayedCaseChannel(; delay_weights = [0.0, 0.0])
        @test_throws ArgumentError Exp.IndividualTestingChannel(; turnaround_delay = -1)
        @test_throws ArgumentError Exp.ObservedThresholdController(; trigger_threshold = -1, on_trigger_action = nothing)
        @test_throws ArgumentError Exp.ObservedThresholdController(; trigger_threshold = 5, release_threshold = 6, on_trigger_action = nothing)
        @test_throws ArgumentError Exp.ObservedThresholdController(; trigger_threshold = 1, window = 0, on_trigger_action = nothing)
        @test_throws ArgumentError Exp.LocalSIRPop(0, 0, 0, 0.2)
        @test_throws ArgumentError Exp.CoupledPopulationsMachine([Exp.LocalSIRPop(10, 1, 0, 0.2)], ones(2, 2))
        @test_throws ArgumentError Exp.CoupledPopulationsMachine(
            [Exp.LocalSIRPop(10, 1, 0, 0.2; dt = 1.0), Exp.LocalSIRPop(10, 1, 0, 0.2; dt = 0.5)], ones(2, 2))

        # Unknown NamedTuple keys rejected cleanly in NetworkSIRMachine & CoupledPopulationsMachine
        m_net = Exp.NetworkSIRMachine([0.0 0.5; 0.5 0.0], [0.2, 0.2], [1])
        @test_throws ArgumentError Exp.step_epidemic!(m_net, (bogus = 1,), MersenneTwister(1))
        m_cp = Exp.CoupledPopulationsMachine([Exp.LocalSIRPop(10, 1, 0, 0.2)], fill(0.5, 1, 1))
        @test_throws ArgumentError Exp.step_epidemic!(m_cp, (beta_scale = 0.5,), MersenneTwister(1))
        # Atomic validation in CoupledPopulationsMachine: invalid β_matrix does NOT mutate β_scale
        @test_throws ArgumentError Exp.step_epidemic!(m_cp, (β_scale = 0.25, β_matrix = fill(-1.0, 1, 1)), MersenneTwister(1))
        @test m_cp.β_scale == 1.0

        # Atomic batch validation in IndividualTestingChannel: out-of-bounds second node leaves channel untouched
        ch_atom = Exp.IndividualTestingChannel(; turnaround_delay = 1)
        snap_atom = Exp.read_true_state(m_net)
        @test_throws BoundsError Exp.observe_step!(ch_atom, snap_atom, [1, 99], MersenneTwister(1))
        @test ch_atom.tests_collected == 0 && ch_atom.results_released == 0 && sum(length, ch_atom.lab_queue) == 0

        # Upfront rejection of turnaround_delay > 0 with RBPF/SMC² and N mismatch
        P2 = [0.0 0.5; 0.5 0.0]; r2 = [0.2, 0.2]
        @test_throws ArgumentError Exp.run_dual_trajectory(
            Exp.NetworkSIRMachine(P2, r2, [1]),
            Exp.IndividualTestingChannel(; turnaround_delay = 1),
            Exp.RBPFTestIsolateController(P2, r2, [1]; n_particles = 16), 2)
        @test_throws ArgumentError Exp.run_dual_trajectory(
            Exp.NetworkSIRMachine(P2, r2, [1]),
            Exp.IndividualTestingChannel(; turnaround_delay = 1),
            Exp.SMC2TestIsolateController([0.0 1.0; 1.0 0.0], [1]; n_theta = 8, n_state = 8), 2)
        @test_throws ArgumentError Exp.run_dual_trajectory(
            Exp.NetworkSIRMachine(P2, r2, [1]),
            Exp.IndividualTestingChannel(),
            Exp.DelayedTriageController(5), 2)
        @test_throws ArgumentError Exp.run_dual_trajectory(
            Exp.NetworkSIRMachine(P2, r2, [1]),
            Exp.IndividualTestingChannel(),
            Exp.NoControlController(), -1)

        # SellkeDiscreteMachine guards: untargeted effect, state pulses, beyond-horizon step
        sir = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_short = SellkeProblem(sir, [:S => 45, :I => 5, :R => 0], (0.0, 2.0),
                                   [:β => 0.5, :γ => 0.2, :N => 50.0]; equivalence = :counts)
        alg_1 = SellkeDiscrete(; dt = 1.0)
        m_u = Exp.SellkeDiscreteMachine(prob_short, alg_1; epi_seed = 1, mutable_params = [:β])
        @test_throws ArgumentError Exp.step_epidemic!(m_u, ScaleEffect(0.5), MersenneTwister(1))
        @test isempty(m_u.control_history)
        iv_pulse = ScheduledIntervention(0.0, Pair{Symbol, Float64}[], false,
                                         [Sellke.StatePulse(:add, nothing, :I, 2, false)])
        @test_throws ArgumentError Exp.step_epidemic!(m_u, iv_pulse, MersenneTwister(1))
        @test isempty(m_u.control_history)
        # Horizon enforcement: tspan = (0, 2), dt = 1 -> K = 2 succeeds, K = 3 throws ArgumentError
        @test length(Exp.run_dual_trajectory(
            Exp.SellkeDiscreteMachine(prob_short, alg_1; epi_seed = 1),
            Exp.DelayedCaseChannel(), Exp.NoControlController(), 2).steps) == 3
        @test_throws ArgumentError Exp.run_dual_trajectory(
            Exp.SellkeDiscreteMachine(prob_short, alg_1; epi_seed = 1),
            Exp.DelayedCaseChannel(), Exp.NoControlController(), 3)

        # compare_surveillance_counterfactuals guards: duplicate scenario names & non-finite summary
        sc_dup = [
            :same => (s -> Exp.DelayedCaseChannel(), s -> Exp.NoControlController()),
            :same => (s -> Exp.DelayedCaseChannel(), s -> Exp.NoControlController()),
        ]
        @test_throws ArgumentError Exp.compare_surveillance_counterfactuals(
            s -> Exp.SellkeDiscreteMachine(prob_short, alg_1; epi_seed = s),
            sc_dup, 1, tr -> 1.0; replicates = 2)
        @test_throws ArgumentError Exp.compare_surveillance_counterfactuals(
            s -> Exp.SellkeDiscreteMachine(prob_short, alg_1; epi_seed = s),
            sc_dup[1:1], 1, tr -> NaN; replicates = 2)
    end
end
