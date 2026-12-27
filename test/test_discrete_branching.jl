# ===========================================================================
# S3: Checkpointed Stepping, Forking & Branching Tests for Well-Mixed
# SellkeDiscrete (ADR-011 / DDSA Five-Manuscript Programme Section 5.5)
# ===========================================================================

using Test
using Catalyst
using Distributions
using SciMLBase
using Sellke

@testset "S3: Well-Mixed SellkeDiscrete Checkpointing, Forking & Branching" begin
    rn_sir = @sellke_network begin
        β / N, S + I --> 2I
        γ, I --> R
    end

    @testset "Bit-for-bit parity with full replay across review boundaries, t0 & final review" begin
        S0, I0, N = 80, 5, 85
        prob = SellkeProblem(rn_sir, [:S => S0, :I => I0, :R => 0], (0.0, 21.0),
                             [:β => 0.45, :γ => 0.2, :N => Float64(N)]; seed = 63001)
        alg_base = SellkeDiscrete(; dt = 1.0, hazard_mode = :exp_survival)

        # 1. Uninterrupted vs multi-review stepped (no interventions)
        sol_ref = solve(prob, alg_base; save_events = true, save_transmission_tree = true)
        st = start_discrete(prob, alg_base; save_events = true, save_transmission_tree = true)
        for t_rev in (0.0, 3.0, 7.0, 10.0, 14.0, 21.0)
            advance_to!(st, t_rev)
            @test st.st.t == t_rev
        end
        sol_step = finalize_solution(st)
        @test sol_step.t == sol_ref.t
        @test sol_step.u == sol_ref.u
        @test sol_step.n_events == sol_ref.n_events
        @test sol_step.events.times == sol_ref.events.times
        @test sol_step.events.reaction_ids == sol_ref.events.reaction_ids
        @test sol_step.transmission_tree.node_ids == sol_ref.transmission_tree.node_ids
        @test sol_step.transmission_tree.infector == sol_ref.transmission_tree.infector
        @test sol_step.transmission_tree.infection_time == sol_ref.transmission_tree.infection_time
        @test sol_step.transmission_tree.recovery_time == sol_ref.transmission_tree.recovery_time

        # 2. Scheduled parameter changes at t0 = 0.0, review t = 7.0, and final review t = 21.0
        ivs = [
            ScheduledIntervention(0.0, [:β => 0.55]),
            ScheduledIntervention(7.0, [:β => 0.20]),
            ScheduledIntervention(14.0, [:β => 0.35]),
            ScheduledIntervention(21.0, [:β => 0.10]),
        ]
        sol_iv_ref = solve(prob, SellkeDiscrete(; dt = 1.0, interventions = ivs);
                           save_events = true, save_transmission_tree = true)

        st2 = start_discrete(prob, alg_base; save_events = true, save_transmission_tree = true)
        schedule_effect!(st2, :β => 0.55, 0.0)
        advance_to!(st2, 7.0)
        schedule_effect!(st2, :β => 0.20, 7.0)
        advance_to!(st2, 14.0)
        schedule_effect!(st2, :β => 0.35, 14.0)
        advance_to!(st2, 21.0)
        schedule_effect!(st2, :β => 0.10, 21.0)
        sol_iv_step = finalize_solution(st2)

        @test sol_iv_step.t == sol_iv_ref.t
        @test sol_iv_step.u == sol_iv_ref.u
        @test sol_iv_step.n_events == sol_iv_ref.n_events
        @test sol_iv_step.events.times == sol_iv_ref.events.times
        @test sol_iv_step.events.reaction_ids == sol_iv_ref.events.reaction_ids
        @test sol_iv_step.transmission_tree.infector == sol_iv_ref.transmission_tree.infector
        @test sol_iv_step.transmission_tree.recovery_time == sol_iv_ref.transmission_tree.recovery_time

        # 3. carry_autonomous = true with γ change matches replay bit-for-bit
        ivs_g = [ScheduledIntervention(5.0, [:γ => 0.6]; carry_autonomous = true)]
        sol_g_ref = solve(prob, SellkeDiscrete(; dt = 1.0, interventions = ivs_g);
                          save_events = true, save_transmission_tree = true)
        stg = start_discrete(prob, alg_base; save_events = true, save_transmission_tree = true)
        advance_to!(stg, 5.0)
        schedule_effect!(stg, :γ => 0.6, 5.0; carry_autonomous = true)
        advance_to!(stg, 21.0)
        sol_g_step = finalize_solution(stg)
        @test sol_g_step.t == sol_g_ref.t
        @test sol_g_step.u == sol_g_ref.u
        @test sol_g_step.events.times == sol_g_ref.events.times
        @test sol_g_step.transmission_tree.recovery_time == sol_g_ref.transmission_tree.recovery_time

        # 4. Partial saveat parity
        saveat_grid = [0.0, 3.0, 7.0, 14.0, 21.0]
        sol_sa_ref = solve(prob, SellkeDiscrete(; dt = 1.0, interventions = [ScheduledIntervention(7.0, [:β => 0.15])]);
                           saveat = saveat_grid)
        st_sa = start_discrete(prob, alg_base; saveat = saveat_grid)
        advance_to!(st_sa, 7.0)
        schedule_effect!(st_sa, :β => SetEffect(0.15), 7.0)
        advance_to!(st_sa, 21.0)
        sol_sa_step = finalize_solution(st_sa)
        @test sol_sa_step.t == sol_sa_ref.t
        @test sol_sa_step.u == sol_sa_ref.u
    end

    @testset "Branching isolation, equal/distinct actions, shared past, and no-op invariance" begin
        S0, I0, N = 120, 6, 126
        prob = SellkeProblem(rn_sir, [:S => S0, :I => I0, :R => 0], (0.0, 21.0),
                             [:β => 0.5, :γ => 0.2, :N => Float64(N)]; seed = 63002)
        alg = SellkeDiscrete(; dt = 1.0)

        st = start_discrete(prob, alg; save_events = true, save_transmission_tree = true)
        advance_to!(st, 7.0)
        snap = checkpoint(st)
        @test snap.t == 7.0
        @test snap.step_idx == 7
        @test snap.fingerprint == st.fingerprint
        @test snap.schema_version == st.schema_version

        # Prefix snapshot via finalize_solution does not mutate state
        sol_prefix = finalize_solution(st)
        @test sol_prefix.t[end] == 7.0

        # Branch A and Branch B take EQUAL actions (ScaleEffect(0.5) vs direct :β => 0.25)
        b_a = fork_state(snap)
        b_b = fork_state(snap)
        schedule_effect!(b_a, :β => ScaleEffect(0.5), 7.0)
        schedule_effect!(b_b, :β => 0.25, 7.0)
        advance_to!(b_a, 21.0)
        advance_to!(b_b, 21.0)
        sol_a = finalize_solution(b_a)
        sol_b = finalize_solution(b_b)
        @test sol_a.t == sol_b.t
        @test sol_a.u == sol_b.u
        @test sol_a.events.times == sol_b.events.times
        @test sol_a.transmission_tree.infector == sol_b.transmission_tree.infector

        # Branch C takes DISTINCT action (escalate strongly: β -> 0.05) and Branch D continues baseline
        b_c = fork_state(snap)
        b_d = fork_state(snap)
        schedule_effect!(b_c, :β => 0.05, 7.0)
        advance_to!(b_c, 21.0)
        advance_to!(b_d, 21.0)
        sol_c = finalize_solution(b_c)
        sol_d = finalize_solution(b_d)

        # Shared past [0, 7] is bit-for-bit identical across all branches AND unchanged on parent `st`
        idx7 = findfirst(==(7.0), sol_c.t)
        @test sol_c.t[1:idx7] == sol_d.t[1:idx7] == sol_a.t[1:idx7] == sol_prefix.t
        @test sol_c.u[1:idx7] == sol_d.u[1:idx7] == sol_a.u[1:idx7] == sol_prefix.u
        @test st.st.t == 7.0
        @test st.u == sol_prefix.u[end]
        # Distinct action changes future trajectory (fewer infections under β = 0.05 than β = 0.5)
        @test sol_c(21.0)[1] > sol_d(21.0)[1]

        # Re-forking from `snap` after mutating branches still gives exact baseline replay!
        b_e = fork_state(snap)
        advance_to!(b_e, 21.0)
        sol_e = finalize_solution(b_e)
        sol_base_ref = solve(prob, alg; save_events = true, save_transmission_tree = true)
        @test sol_e.t == sol_base_ref.t
        @test sol_e.u == sol_base_ref.u
        @test sol_e.events.times == sol_base_ref.events.times
        @test sol_e.transmission_tree.infector == sol_base_ref.transmission_tree.infector

        # Repeating a no-op schedule leaves paths and draws completely unchanged
        b_noop = fork_state(snap)
        schedule_effect!(b_noop, :β => 0.5, 7.0)
        schedule_effect!(b_noop, :β => ScaleEffect(1.0), 7.0)
        schedule_effect!(b_noop, :β => AddEffect(0.0), 10.0)
        advance_to!(b_noop, 21.0)
        sol_noop = finalize_solution(b_noop)
        @test sol_noop.t == sol_base_ref.t
        @test sol_noop.u == sol_base_ref.u
        @test sol_noop.events.times == sol_base_ref.events.times
        @test sol_noop.transmission_tree.infector == sol_base_ref.transmission_tree.infector
    end

    @testset "Non-Markovian (Dirac), heterogeneous & mutable_params (0 -> positive) branching" begin
        # Deterministic 2-step duration + InterventionAtom TimeSpan
        rn_d2 = @sellke_network begin
            β / N, S + I --> 2I
            ~ Dirac(2.0), I --> R
        end
        prob_d2 = SellkeProblem(rn_d2, [:S => 40, :I => 3, :R => 0], (0.0, 12.0),
                                [:β => 0.6, :N => 43.0]; seed = 63003)
        ivs_d2 = [ScheduledIntervention(4.0, [:β => 0.3]),
                  ScheduledIntervention(8.0, [:β => 0.6])]
        sol_d2_ref = solve(prob_d2, SellkeDiscrete(; dt = 1.0, interventions = ivs_d2))

        st_d2 = start_discrete(prob_d2, SellkeDiscrete(; dt = 1.0))
        advance_to!(st_d2, 4.0)
        schedule_effect!(st_d2, scale_param(:β, 0.5; during = (4.0, 8.0)), 4.0)
        advance_to!(st_d2, 12.0)
        sol_d2 = finalize_solution(st_d2)
        @test sol_d2.t == sol_d2_ref.t
        @test sol_d2.u == sol_d2_ref.u

        # Initially-zero parameter activated dynamically via mutable_params
        prob_zero = SellkeProblem(rn_sir, [:S => 30, :I => 3, :R => 0], (0.0, 10.0),
                                  [:β => 0.0, :γ => 0.1, :N => 33.0]; seed = 63004)
        # Without mutable_params, activating pruned β = 0 -> 0.8 throws clearly
        st_pruned = start_discrete(prob_zero, SellkeDiscrete(; dt = 1.0))
        advance_to!(st_pruned, 3.0)
        @test_throws ArgumentError schedule_effect!(st_pruned, :β => 0.8, 3.0)

        # With mutable_params = [:β], matches replay bit-for-bit
        sol_z_ref = solve(prob_zero, SellkeDiscrete(; dt = 1.0,
                                                    interventions = [ScheduledIntervention(3.0, [:β => 0.8])]))
        st_mut = start_discrete(prob_zero, SellkeDiscrete(; dt = 1.0); mutable_params = [:β])
        advance_to!(st_mut, 3.0)
        schedule_effect!(st_mut, :β => 0.8, 3.0)
        advance_to!(st_mut, 10.0)
        sol_z = finalize_solution(st_mut)
        @test sol_z.t == sol_z_ref.t
        @test sol_z.u == sol_z_ref.u

        # Non-unit dt = 0.5 with review at 3.5 and 7.0
        prob_dt = SellkeProblem(rn_sir, [:S => 40, :I => 3, :R => 0], (0.0, 10.0),
                                [:β => 0.5, :γ => 0.2, :N => 43.0]; seed = 63005)
        sol_dt_ref = solve(prob_dt, SellkeDiscrete(; dt = 0.5,
                                                   interventions = [ScheduledIntervention(3.5, [:β => 0.2])]))
        st_dt = start_discrete(prob_dt, SellkeDiscrete(; dt = 0.5))
        advance_to!(st_dt, 3.5)
        schedule_effect!(st_dt, :β => 0.2, 3.5)
        advance_to!(st_dt, 10.0)
        sol_dt = finalize_solution(st_dt)
        @test sol_dt.t == sol_dt_ref.t
        @test sol_dt.u == sol_dt_ref.u
    end

    @testset "Rejections: incompatible algorithms, StatePulses, stale timestamps & backward advances" begin
        prob = SellkeProblem(rn_sir, [:S => 10, :I => 2, :R => 0], (0.0, 10.0),
                             [:β => 0.4, :γ => 0.2, :N => 12.0]; seed = 63006)
        # Incompatible structured contact structures
        @test_throws ArgumentError start_discrete(prob, SellkeDiscrete(; dt = 1.0, contact = complete_network(12)))
        @test_throws ArgumentError start_discrete(prob, SellkeDiscrete(; dt = 1.0,
            contact = Households(fill(2, 6); β_global = 0.1, β_local = 0.4)))

        # Pre-existing StatePulse rejected at start_discrete
        pulse_iv = ScheduledIntervention(3.0, Pair{Symbol, Float64}[];
                                         state_pulses = [StatePulse(:transfer, :S, :R, 2, false)])
        @test_throws ArgumentError start_discrete(prob, SellkeDiscrete(; dt = 1.0, interventions = [pulse_iv]))

        st = start_discrete(prob, SellkeDiscrete(; dt = 1.0))
        advance_to!(st, 5.0)
        # Backward advance rejected
        @test_throws ArgumentError advance_to!(st, 4.0)
        # Beyond horizon rejected
        @test_throws ArgumentError advance_to!(st, 11.0)
        # Stale timestamp rejected
        @test_throws ArgumentError schedule_effect!(st, :β => 0.2, 4.0)
        # Past horizon timestamp rejected
        @test_throws ArgumentError schedule_effect!(st, :β => 0.2, 12.0)
        # StatePulse rejected dynamically
        @test_throws ArgumentError schedule_effect!(st, pulse_iv, 5.0)
        @test_throws ArgumentError schedule_effect!(st, :S => TransferEffect(:R, 2), 5.0)
        # Unknown parameter rejected
        @test_throws ArgumentError schedule_effect!(st, :nonexistent => 1.0, 5.0)
    end

    @testset "Replay vs branching smoke benchmark (multi-arm fork at day 14 of 21)" begin
        prob_b = SellkeProblem(rn_sir, [:S => 500, :I => 10, :R => 0], (0.0, 21.0),
                               [:β => 0.45, :γ => 0.2, :N => 510.0]; seed = 63007)
        alg_b = SellkeDiscrete(; dt = 1.0)
        arms = (0.15, 0.25, 0.35, 0.45)

        # Warm up both paths and verify exact parity across all 4 arms
        st_p = start_discrete(prob_b, alg_b)
        advance_to!(st_p, 14.0)
        snap_p = checkpoint(st_p)
        branch_finals = Vector{Vector{Int}}()
        replay_finals = Vector{Vector{Int}}()
        for β_arm in arms
            ch = fork_state(snap_p)
            schedule_effect!(ch, :β => β_arm, 14.0)
            advance_to!(ch, 21.0)
            push!(branch_finals, finalize_solution(ch).u[end])

            ivs_arm = β_arm == 0.45 ? ScheduledIntervention[] : [ScheduledIntervention(14.0, [:β => β_arm])]
            push!(replay_finals, solve(prob_b, SellkeDiscrete(; dt = 1.0, interventions = ivs_arm)).u[end])
        end
        @test branch_finals == replay_finals
    end

    @testset "Codex ADR-011 audit regressions (E02-E06, E09, E14-E16)" begin
        # E02: Multi-destination Level-1 model matches solve bit-for-bit (both uninterrupted & scheduled)
        rn_md = @sellke_network begin
            @species S(t) I(t) E(t) R(t)
            β / N, S + I --> E + I
            β / N, S + I --> 2I
            0.5, E --> I
            γ, I --> R
        end
        q_md = SellkeProblem(rn_md, [:S => 30, :I => 4, :E => 0, :R => 0], (0.0, 10.0),
                             [:β => 0.5, :γ => 0.2, :N => 34.0]; seed = 1)
        st_md = start_discrete(q_md, SellkeDiscrete(; dt = 1.0);
                               save_events = true, save_transmission_tree = true)
        advance_to!(st_md, 10.0)
        sol_md_br = finalize_solution(st_md)
        sol_md_rf = solve(q_md, SellkeDiscrete(; dt = 1.0);
                          save_events = true, save_transmission_tree = true)
        @test sol_md_br.u == sol_md_rf.u
        @test sol_md_br.events.times == sol_md_rf.events.times
        @test sol_md_br.events.reaction_ids == sol_md_rf.events.reaction_ids
        @test sol_md_br.transmission_tree.infector == sol_md_rf.transmission_tree.infector

        # Scheduled intervention on multi-destination Level-1 also matches replay bit-for-bit
        st_md2 = start_discrete(q_md, SellkeDiscrete(; dt = 1.0);
                                save_events = true, save_transmission_tree = true)
        advance_to!(st_md2, 4.0)
        schedule_effect!(st_md2, :β => 0.2, 4.0)
        advance_to!(st_md2, 10.0)
        sol_md2_br = finalize_solution(st_md2)
        sol_md2_rf = solve(q_md, SellkeDiscrete(; dt = 1.0,
                           interventions = [ScheduledIntervention(4.0, [:β => 0.2])]);
                           save_events = true, save_transmission_tree = true)
        @test sol_md2_br.u == sol_md2_rf.u
        @test sol_md2_br.events.times == sol_md2_rf.events.times

        # E03: Mid-run prefix solution reports actual horizon (day 2, not day 10) and never flushes future saveat
        q_p = SellkeProblem(rn_sir, [:S => 30, :I => 4, :R => 0], (0.0, 10.0),
                            [:β => 0.5, :γ => 0.2, :N => 34.0]; seed = 1)
        st_pre = start_discrete(q_p, SellkeDiscrete(; dt = 1.0); save_transmission_tree = true)
        advance_to!(st_pre, 2.0)
        sol_pre = finalize_solution(st_pre)
        caps_pre = episode_capabilities(sol_pre)
        @test caps_pre.horizon_time == 2.0
        @test caps_pre.has_exact_horizon
        @test !caps_pre.is_complete_save
        cens_pre = filter(e -> e.censored, each_episode(sol_pre))
        @test !isempty(cens_pre) && all(e -> e.censor_time == 2.0, cens_pre)

        q_inf = SellkeProblem(rn_sir, [:S => 30, :I => 4, :R => 0], (0.0, Inf),
                              [:β => 0.5, :γ => 0.2, :N => 34.0]; seed = 1)
        st_inf = start_discrete(q_inf, SellkeDiscrete(; dt = 1.0); saveat = [0.0, 2.0, 5.0, 15.0])
        advance_to!(st_inf, 2.0)
        sol_inf_pre = finalize_solution(st_inf)
        @test sol_inf_pre.t == [0.0, 2.0]

        # E04: Checkpoint & fork complete container isolation (save_grid, ivs[1].updates, auto_exits_vec, etc.)
        st_iso = start_discrete(q_p, SellkeDiscrete(; dt = 1.0,
                                interventions = [ScheduledIntervention(5.0, [:β => 0.3])]);
                                saveat = [0.0, 3.0, 10.0])
        cp_iso = checkpoint(st_iso)
        f1 = fork_state(cp_iso)
        f2 = fork_state(cp_iso)
        f1.save_grid[2] = 4.0
        f1.ivs[1].updates[1] = :β => 0.1
        @test f2.save_grid == [0.0, 3.0, 10.0]
        @test cp_iso._state.save_grid == [0.0, 3.0, 10.0]
        @test st_iso.ivs[1].updates == [:β => 0.3]
        @test f2.ivs[1].updates == [:β => 0.3]

        # E05: Overlapping InterventionAtom TimeSpans match InterventionProgram algebra & preserve carry_autonomous
        st_ov = start_discrete(q_p, SellkeDiscrete(; dt = 1.0))
        schedule_effect!(st_ov, scale_param(:β, 0.5; during = (2.0, 6.0)), 2.0)
        schedule_effect!(st_ov, scale_param(:β, 0.5; during = (4.0, 8.0)), 4.0)
        @test [(v.time, v.updates) for v in st_ov.ivs] == [
            (2.0, [:β => 0.25]),
            (4.0, [:β => 0.125]),
            (6.0, [:β => 0.25]),
            (8.0, [:β => 0.50]),
        ]

        atom_nc = scale_param(:γ, 3.0; during = (1.0, 6.0), carry_autonomous = false)
        st_nc = start_discrete(q_p, SellkeDiscrete(; dt = 1.0))
        schedule_effect!(st_nc, atom_nc, 1.0)
        advance_to!(st_nc, 10.0)
        sol_nc_ref = solve(remake(q_p; interventions = InterventionProgram([atom_nc])),
                           SellkeDiscrete(; dt = 1.0))
        @test finalize_solution(st_nc).u == sol_nc_ref.u

        # Reject expired/mismatched TimeSpan atom
        @test_throws ArgumentError schedule_effect!(start_discrete(q_p, SellkeDiscrete(; dt = 1.0)),
                                                    scale_param(:β, 0.5; during = (1.0, 3.0)), 6.0)
        # Vector of repeated same-parameter effects composes in order
        st_rep = start_discrete(q_p, SellkeDiscrete(; dt = 1.0))
        schedule_effect!(st_rep, [:β => ScaleEffect(0.5), :β => AddEffect(0.1)], 2.0)
        @test st_rep.ivs[1].updates == [:β => 0.35]

        # E06: Extinction under t_end == Inf never consumes an unexecuted step_idx
        q_ext = SellkeProblem(rn_sir, [:S => 30, :I => 4, :R => 0], (0.0, Inf),
                              [:β => 0.0, :γ => 0.0, :N => 34.0]; seed = 1)
        st_ext = start_discrete(q_ext, SellkeDiscrete(; dt = 1.0); mutable_params = [:β])
        advance_to!(st_ext, 1.0)
        @test st_ext.st.t == 1.0 && st_ext.st.step_idx == 1
        schedule_effect!(st_ext, :β => 2.0, 1.0)
        advance_to!(st_ext, 2.0)
        sol_ext_ref = solve(q_ext, SellkeDiscrete(; dt = 1.0,
                            interventions = [ScheduledIntervention(1.0, [:β => 2.0])]))
        @test st_ext.u == sol_ext_ref(2.0)

        # Repeated advance_to!(state, Inf) on an extinct ordinary SIR does not increment step_idx
        st_ext2 = start_discrete(q_inf, SellkeDiscrete(; dt = 1.0))
        advance_to!(st_ext2, Inf)
        sidx_done = st_ext2.st.step_idx
        advance_to!(st_ext2, Inf)
        @test st_ext2.st.step_idx == sidx_done

        # E09: start_discrete honors prob.kwargs defaults and :sampled observation_mode
        q_kw = SellkeProblem(rn_sir, [:S => 30, :I => 4, :R => 0], (0.0, 10.0),
                             [:β => 0.5, :γ => 0.2, :N => 34.0]; seed = 1,
                             saveat = [0.0, 2.0, 4.0], save_events = true,
                             save_transmission_tree = true, maxevents = 1)
        sol_kw_br = finalize_solution(advance_to!(start_discrete(q_kw, SellkeDiscrete(; dt = 1.0)), 10.0))
        sol_kw_rf = solve(q_kw, SellkeDiscrete(; dt = 1.0))
        @test sol_kw_br.retcode == sol_kw_rf.retcode == SciMLBase.ReturnCode.MaxIters
        @test sol_kw_br.n_events == sol_kw_rf.n_events
        @test sol_kw_br.t == sol_kw_rf.t
        @test sol_kw_br.u == sol_kw_rf.u
        @test sol_kw_br.observation_mode == sol_kw_rf.observation_mode == :sampled

        # E14: Periodic rebasing parity between dynamic schedule_effect! and pre-scheduled replay
        q_reb = SellkeProblem(rn_sir, [:S => 30, :I => 4, :R => 0], (0.0, 4.0),
                              [:β => 0.5, :γ => 0.2, :N => 34.0]; seed = 1)
        st_reb = start_discrete(q_reb, SellkeDiscrete(; dt = 1.0, rebase_interval = 5))
        advance_to!(st_reb, 4.0)
        schedule_effect!(st_reb, :β => 0.25, 4.0)
        sol_reb_br = finalize_solution(st_reb)
        sol_reb_rf = solve(q_reb, SellkeDiscrete(; dt = 1.0, rebase_interval = 5,
                           interventions = [ScheduledIntervention(4.0, [:β => 0.25])]))
        @test sol_reb_br.rebase_count == sol_reb_rf.rebase_count
        @test sol_reb_br.min_margin == sol_reb_rf.min_margin
        @test sol_reb_br.final_pressure == sol_reb_rf.final_pressure

        # E15: finalize_solution does NOT mutate live per-agent heaps
        rn_mg = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
            0.15, S --> R
        end
        q_mg = SellkeProblem(rn_mg, [:S => 30, :I => 4, :R => 0], (0.0, 10.0),
                             [:β => 0.5, :γ => 0.2, :N => 34.0]; seed = 1)
        st_mg = start_discrete(q_mg, SellkeDiscrete(; dt = 1.0))
        advance_to!(st_mg, 4.0)
        lens_before = length.(st_mg.pools[1].group_heaps)
        finalize_solution(st_mg)
        @test length.(st_mg.pools[1].group_heaps) == lens_before

        # E16: Pruned autonomous reactions (γ = 0 -> 0.7) also obey the mutable_params guard
        q_g0 = SellkeProblem(rn_sir, [:S => 30, :I => 4, :R => 0], (0.0, 10.0),
                             [:β => 0.5, :γ => 0.0, :N => 34.0]; seed = 1)
        st_g0_bad = start_discrete(q_g0, SellkeDiscrete(; dt = 1.0))
        @test_throws ArgumentError schedule_effect!(st_g0_bad, :γ => 0.7, 2.0)
        st_g0_ok = start_discrete(q_g0, SellkeDiscrete(; dt = 1.0); mutable_params = [:γ])
        schedule_effect!(st_g0_ok, :γ => 0.7, 2.0)
        advance_to!(st_g0_ok, 10.0)
        sol_g0_rf = solve(q_g0, SellkeDiscrete(; dt = 1.0,
                          interventions = [ScheduledIntervention(2.0, [:γ => 0.7])]))
        @test finalize_solution(st_g0_ok).u == sol_g0_rf.u
    end

    @testset "Pass 2 Codex audit regressions (F01, F02, F05, F09)" begin
        q_p = SellkeProblem(rn_sir, [:S => 30, :I => 4, :R => 0], (0.0, 10.0),
                            [:β => 0.5, :γ => 0.2, :N => 34.0]; seed = 1)

        # F01: Deep isolation of nested compiled arrays (CompiledAutonomousExit.rates, l1_arg.B, alg.interventions)
        x_f1 = start_discrete(q_p, SellkeDiscrete(; dt = 1.0,
                              interventions = [ScheduledIntervention(5.0, [:β => 0.3])]);
                              save_events = true, save_transmission_tree = true)
        cp_f1 = checkpoint(x_f1)
        a_f1 = fork_state(cp_f1)
        b_f1 = fork_state(cp_f1)
        a_f1.auto_exits_vec[2].rates[1] = 0.9
        a_f1.l1_arg.B[1] = 0.0
        a_f1.alg.interventions[1].updates[1] = :β => 0.01
        @test x_f1.epoch_specs[1][2].rates[1] == 0.2
        @test cp_f1._state.epoch_specs[1][2].rates[1] == 0.2
        @test b_f1.epoch_specs[1][2].rates[1] == 0.2
        @test b_f1.alg.interventions[1].updates[1] == (:β => 0.3)
        @test finalize_solution(advance_to!(b_f1, 10.0)).u == finalize_solution(advance_to!(x_f1, 10.0)).u

        # F02: Pre-start active InterventionProgram span is NOT scaled twice upon dynamic scheduling
        a_pre = scale_param(:β, 0.5; during = (-2.0, 6.0))
        q_pre = remake(SellkeProblem(rn_sir, [:S => 30, :I => 4, :R => 0], (0.0, 10.0),
                                     [:β => 0.5, :γ => 0.2, :N => 34.0]; seed = 3);
                       interventions = InterventionProgram([a_pre]))
        x_f2 = start_discrete(q_pre, SellkeDiscrete(; dt = 1.0))
        schedule_effect!(x_f2, set_param(:γ, 0.2; at = 3.0))
        @test [(v.time, v.updates) for v in x_f2.ivs] == [(6.0, [:β => 0.5])]
        sol_f2_br = finalize_solution(advance_to!(x_f2, 10.0))
        sol_f2_rf = solve(q_pre, SellkeDiscrete(; dt = 1.0))
        @test sol_f2_br.u == sol_f2_rf.u

        # F05: Finite review on unbounded t_end = Inf obeys original maxevents budget;
        # abandoned zero-event MaxIters step never increments step_idx
        q_f5 = SellkeProblem(rn_sir, [:S => 30, :I => 4, :R => 0], (0.0, Inf),
                             [:β => 0.05, :γ => 0.05, :N => 34.0]; seed = 1, maxevents = 3)
        x_f5 = start_discrete(q_f5, SellkeDiscrete(; dt = 1.0); save_events = true)
        advance_to!(x_f5, 8.0)
        @test x_f5.st.retcode == SciMLBase.ReturnCode.MaxIters
        @test x_f5.st.t == 3.0
        sol_f5_rf = solve(q_f5, SellkeDiscrete(; dt = 1.0); save_events = true)
        @test x_f5.u == sol_f5_rf.u[end]
        @test x_f5.st.n_events == sol_f5_rf.n_events

        q_f5b = SellkeProblem(rn_sir, [:S => 30, :I => 4, :R => 0], (0.0, Inf),
                              [:β => 0.5, :γ => 0.2, :N => 34.0]; seed = 1)
        x_f5b = advance_to!(start_discrete(q_f5b, SellkeDiscrete(; dt = 1.0); maxevents = 3), Inf)
        @test x_f5b.st.retcode == SciMLBase.ReturnCode.MaxIters
        @test x_f5b.st.t == 2.0
        @test x_f5b.st.step_idx == 2
        @test x_f5b.ts == [0.0, 1.0, 2.0]

        # F09: Time-zero autonomous zero-exit drain matches rebase_count between dynamic & replay
        rn_dr = @sellke_network begin
            β / N, S + I --> 2I
            ~ Dirac(τ), I --> R
        end
        q_dr = SellkeProblem(rn_dr, [:S => 30, :I => 4, :R => 0], (0.0, 10.0),
                             [:β => 0.5, :τ => 5.0, :N => 34.0]; seed = 1)
        v_t0 = ScheduledIntervention(0.0, [:τ => 0.0]; carry_autonomous = true)
        x_f9 = start_discrete(q_dr, SellkeDiscrete(; dt = 1.0, rebase_interval = 3); save_events = true)
        schedule_effect!(x_f9, v_t0)
        sol_f9_br = finalize_solution(advance_to!(x_f9, 10.0))
        sol_f9_rf = solve(q_dr, SellkeDiscrete(; dt = 1.0, rebase_interval = 3, interventions = [v_t0]);
                          save_events = true)
        @test sol_f9_br.n_events == sol_f9_rf.n_events
        @test sol_f9_br.rebase_count == sol_f9_rf.rebase_count
        @test sol_f9_br.u == sol_f9_rf.u
    end
end
