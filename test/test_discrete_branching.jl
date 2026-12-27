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
end
