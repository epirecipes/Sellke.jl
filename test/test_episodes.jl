# ===========================================================================
# S1: Read-Only Episode Extraction & Capability Report Tests (ADR-011)
# ===========================================================================

using Test
using Catalyst
using Distributions
using SciMLBase
using Sellke

# Helper: reaggregate EpisodeRecords into (S, I, R) at arbitrary time t for closed SIR
function _reaggregate_sir(eps::Vector{EpisodeRecord}, S0::Int, I0::Int, t::Float64)
    n_entered = count(ep -> ep.origin != :founder && ep.entry_time <= t, eps)
    n_exited  = count(ep -> !ep.censored && ep.exit_time !== nothing && ep.exit_time <= t, eps)
    n_active  = count(ep -> ep.entry_time <= t && (ep.censored || ep.exit_time === nothing || ep.exit_time > t), eps)
    S_t = S0 - n_entered
    I_t = n_active
    R_t = n_exited
    return (S_t, I_t, R_t)
end

@testset "S1: Read-Only Episode Extraction & Capabilities" begin
    rn_sir = @sellke_network begin
        β / N, S + I --> 2I
        γ, I --> R
    end

    @testset "Exact reaggregation to S, I, R, censoring, and draw invariance (SellkeDiscrete & SellkeIndividual)" begin
        S0, I0, N = 30, 3, 33
        prob = SellkeProblem(rn_sir, [:S => S0, :I => I0, :R => 0], (0.0, 12.0),
                             [:β => 0.45, :γ => 0.2, :N => Float64(N)]; seed = 41001)
        alg_d = SellkeDiscrete(; dt = 1.0, hazard_mode = :exp_survival)

        # Default solve leaves transmission_tree and events off
        sol_default = solve(prob, alg_d)
        @test sol_default.transmission_tree === nothing
        @test sol_default.events === nothing
        caps_def = episode_capabilities(sol_default)
        @test !caps_def.has_episodes
        @test caps_def.source === :none
        @test !isempty(caps_def.reasons)
        @test_throws ArgumentError each_episode(sol_default)

        # Enabling save_transmission_tree & save_events leaves epidemic draws bit-for-bit unchanged
        sol_tree = solve(prob, alg_d; save_transmission_tree = true, save_events = true)
        @test sol_tree.t == sol_default.t
        @test sol_tree.u == sol_default.u

        caps = episode_capabilities(sol_tree)
        @test caps.has_episodes
        @test caps.source === :transmission_tree
        @test caps.has_case_id && caps.has_donor && caps.has_origin && caps.has_compartment
        @test !caps.has_stable_entity_id  # homogeneous :counts uses :lazy_ord ordered ranks
        @test !caps.has_reinfection
        @test caps.has_exact_horizon
        @test caps.horizon_time == 12.0
        @test caps.is_complete_save

        eps = each_episode(sol_tree)
        @test length(eps) == I0 + (S0 - sol_tree(12.0)[1])
        @test count(ep -> ep.origin === :founder, eps) == I0
        @test all(ep -> ep.donor_case_id === nothing, filter(ep -> ep.origin === :founder, eps))
        @test all(ep -> ep.donor_case_id !== nothing && ep.donor_compartment === :I,
                  filter(ep -> ep.origin === :transmission, eps))
        @test all(ep -> ep.compartment === :I, eps)
        @test all(ep -> ep.censored ? (ep.exit_time === nothing && ep.censor_time == 12.0) :
                                      (ep.exit_time !== nothing && ep.censor_time == ep.exit_time && ep.exit_time <= 12.0), eps)

        # Exact reaggregation at every saved time point
        for (tk, uk) in zip(sol_tree.t, sol_tree.u)
            @test _reaggregate_sir(eps, S0, I0, tk) == (uk[1], uk[2], uk[3])
        end

        # Verify censoring occurs on a short horizon where founders/cases remain active
        prob_short = remake(prob; tspan = (0.0, 2.0))
        sol_short = solve(prob_short, alg_d; save_transmission_tree = true)
        eps_short = each_episode(sol_short)
        @test any(ep -> ep.censored && ep.exit_time === nothing && ep.censor_time == 2.0, eps_short)
        for (tk, uk) in zip(sol_short.t, sol_short.u)
            @test _reaggregate_sir(eps_short, S0, I0, tk) == (uk[1], uk[2], uk[3])
        end

        # Continuous-time SellkeIndividual reaggregation parity
        sol_ind = solve(prob, SellkeIndividual(); save_transmission_tree = true)
        eps_ind = each_episode(sol_ind)
        @test length(eps_ind) == I0 + (S0 - sol_ind(12.0)[1])
        for (tk, uk) in zip(sol_ind.t, sol_ind.u)
            @test _reaggregate_sir(eps_ind, S0, I0, tk) == (uk[1], uk[2], uk[3])
        end
    end

    @testset "Simultaneous discrete events (Dirac(1.0))" begin
        rn_dirac = @sellke_network begin
            β / N, S + I --> 2I
            ~ Dirac(1.0), I --> R
        end
        S0, I0, N = 20, 4, 24
        prob_d = SellkeProblem(rn_dirac, [:S => S0, :I => I0, :R => 0], (0.0, 3.0),
                               [:β => 1.2, :N => Float64(N)]; seed = 41002)
        sol_d = solve(prob_d, SellkeDiscrete(; dt = 1.0); save_transmission_tree = true)
        eps_d = each_episode(sol_d)
        # All 4 founders enter at 0.0 and exit simultaneously at 1.0
        founders = filter(ep -> ep.origin === :founder, eps_d)
        @test length(founders) == I0
        @test all(ep -> ep.entry_time == 0.0 && ep.exit_time == 1.0 && !ep.censored, founders)
        for (tk, uk) in zip(sol_d.t, sol_d.u)
            @test _reaggregate_sir(eps_d, S0, I0, tk) == (uk[1], uk[2], uk[3])
        end
    end

    @testset "External imports, absent tree with EventLedger, Households, partial saveat, MaxIters" begin
        # External import reaction (0 -> I) alongside founders and transmissions
        rn_imp = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
            η, 0 --> I
        end
        prob_imp = SellkeProblem(rn_imp, [:S => 15, :I => 2, :R => 0], (0.0, 10.0),
                                 [:β => 0.3, :γ => 0.25, :η => 0.5, :N => 17.0]; seed = 41003)
        sol_imp = solve(prob_imp, SellkeDiscrete(; dt = 1.0); save_transmission_tree = true)
        eps_imp = each_episode(sol_imp)
        @test count(ep -> ep.origin === :founder, eps_imp) == 2
        @test count(ep -> ep.origin === :import, eps_imp) >= 1
        @test all(ep -> ep.donor_case_id === nothing, filter(ep -> ep.origin === :import, eps_imp))

        # EventLedger alone MUST be refused (no fabricated individual entry–exit links)
        sol_ev_only = solve(prob_imp, SellkeDiscrete(; dt = 1.0); save_events = true)
        @test sol_ev_only.events !== nothing
        @test sol_ev_only.transmission_tree === nothing
        caps_ev = episode_capabilities(sol_ev_only)
        @test !caps_ev.has_episodes
        @test any(r -> occursin("EventLedger", r), caps_ev.reasons)
        @test_throws ArgumentError each_episode(sol_ev_only)

        # Households contact does not record a TransmissionTree
        prob_hh = SellkeProblem(rn_sir, [:S => 8, :I => 2, :R => 0], (0.0, 5.0),
                                [:β => 0.4, :γ => 0.2, :N => 10.0]; seed = 41004)
        sol_hh = solve(prob_hh, SellkeDiscrete(; dt = 1.0,
                                               contact = Households(fill(2, 5); β_global = 0.1, β_local = 0.5)))
        caps_hh = episode_capabilities(sol_hh)
        @test !caps_hh.has_episodes
        @test any(r -> occursin("Households", r), caps_hh.reasons)
        @test_throws ArgumentError each_episode(sol_hh)

        # Partial saveat: horizon reflects full simulation, is_complete_save == false
        prob_base = SellkeProblem(rn_sir, [:S => 20, :I => 2, :R => 0], (0.0, 10.0),
                                  [:β => 0.5, :γ => 0.2, :N => 22.0]; seed = 41005)
        sol_part = solve(prob_base, SellkeDiscrete(; dt = 1.0);
                         saveat = [0.0, 3.0, 6.0], save_transmission_tree = true)
        caps_part = episode_capabilities(sol_part)
        @test caps_part.has_episodes
        @test !caps_part.is_complete_save
        @test caps_part.horizon_time == 10.0
        @test caps_part.has_exact_horizon
        eps_part = each_episode(sol_part)
        for (tk, uk) in zip(sol_part.t, sol_part.u)
            @test _reaggregate_sir(eps_part, 20, 2, tk) == (uk[1], uk[2], uk[3])
        end

        # MaxIters incomplete return code: throws by default, allowed with allow_incomplete = true
        sol_max = solve(prob_base, SellkeDiscrete(; dt = 1.0);
                        maxevents = 1, save_transmission_tree = true)
        @test sol_max.retcode == SciMLBase.ReturnCode.MaxIters
        caps_max = episode_capabilities(sol_max)
        @test caps_max.has_episodes
        @test !caps_max.has_exact_horizon
        @test !caps_max.is_complete_save
        @test_throws ArgumentError each_episode(sol_max)
        eps_max = each_episode(sol_max; allow_incomplete = true)
        @test length(eps_max) >= 2
        @test all(ep -> ep.censor_time <= caps_max.horizon_time, eps_max)
    end

    @testset "Reinfection (SIRS), stable entity ID contract, and ambiguous origin preservation" begin
        # SIRS reinfection model
        rn_sirs = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
            ω, R --> S
        end
        prob_sirs = SellkeProblem(rn_sirs, [:S => 15, :I => 5, :R => 0], (0.0, 20.0),
                                  [:β => 0.8, :γ => 0.4, :ω => 0.5, :N => 20.0]; seed = 41006)
        sol_sirs = solve(prob_sirs, SellkeDiscrete(; dt = 1.0); save_transmission_tree = true)
        caps_sirs = episode_capabilities(sol_sirs)
        @test caps_sirs.has_episodes
        @test caps_sirs.has_reinfection
        @test !caps_sirs.has_stable_entity_id
        @test any(r -> occursin("reinfection", r), caps_sirs.reasons)
        eps_sirs = each_episode(sol_sirs)
        @test allunique(ep.case_id for ep in eps_sirs)

        # Labelled well-mixed SIR (no reinfection/entries/pulses) grants stable entity IDs
        prob_lbl = SellkeProblem(rn_sir, [:S => 10, :I => 2, :R => 0], (0.0, 8.0),
                                 [:β => 0.4, :γ => 0.2, :N => 12.0];
                                 equivalence = :labelled, seed = 41007)
        sol_lbl = solve(prob_lbl, SellkeDiscrete(; dt = 1.0); save_transmission_tree = true)
        caps_lbl = episode_capabilities(sol_lbl)
        @test caps_lbl.has_stable_entity_id
        eps_lbl = each_episode(sol_lbl)
        @test all(ep -> ep.entity_id !== nothing, eps_lbl)

        # NetworkContact grants stable node entity IDs
        g = complete_network(12)
        sol_net = solve(SellkeProblem(rn_sir, [:S => 10, :I => 2, :R => 0], (0.0, 8.0),
                                      [:β => 0.4, :γ => 0.2, :N => 12.0]; seed = 41008),
                        SellkeDiscrete(; dt = 1.0, contact = g,
                                       initial_infected = [1, 2]);
                        save_transmission_tree = true)
        caps_net = episode_capabilities(sol_net)
        @test caps_net.has_episodes
        @test caps_net.has_stable_entity_id

        # Spontaneous/external S -> I forcing (infector == 0, t > t0, driven class) preserves :unknown origin
        rn_spont = @sellke_network begin
            β / N, S + I --> 2I
            ε, S --> I
            γ, I --> R
        end
        prob_spont = SellkeProblem(rn_spont, [:S => 15, :I => 0, :R => 0], (0.0, 8.0),
                                   [:β => 0.2, :ε => 0.25, :γ => 0.2, :N => 15.0]; seed = 41009)
        sol_spont = solve(prob_spont, SellkeDiscrete(; dt = 1.0); save_transmission_tree = true)
        eps_spont = each_episode(sol_spont)
        @test any(ep -> ep.origin === :unknown && ep.donor_case_id === nothing, eps_spont)
    end

    @testset "Codex ADR-011 audit regressions (E03, E07, E08, E10, E11)" begin
        # E03 / F07: Infinite-horizon partial saveat reports persisted attained extinction horizon
        # (never truncated 1.0), while a solver without attained_time stays uncertified
        prob_inf = SellkeProblem(rn_sir, [:S => 30, :I => 4, :R => 0], (0.0, Inf),
                                 [:β => 0.5, :γ => 0.2, :N => 34.0]; seed = 1)
        sol_inf_part = solve(prob_inf, SellkeDiscrete(; dt = 1.0);
                             saveat = [0.0, 1.0], save_events = true)
        caps_inf = episode_capabilities(sol_inf_part)
        @test isfinite(sol_inf_part.attained_time)
        @test caps_inf.horizon_time == sol_inf_part.attained_time
        @test caps_inf.horizon_time >= sol_inf_part.events.times[end]
        @test caps_inf.has_exact_horizon
        @test !caps_inf.is_complete_save

        sol_inf_ind = solve(prob_inf, SellkeIndividual(); saveat = [0.0, 1.0], save_events = true)
        @test !episode_capabilities(sol_inf_ind).has_exact_horizon

        # E07: Dynamically activated imports (η) and reinfection (ω) update capabilities
        rn_dyn = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
            η, 0 --> I
            ω, R --> S
        end
        q_dyn = SellkeProblem(rn_dyn, [:S => 30, :I => 4, :R => 0], (0.0, 10.0),
                              [:β => 0.5, :γ => 0.2, :N => 34.0, :η => 0.0, :ω => 0.0];
                              equivalence = :labelled, seed = 1)
        sol_eta = solve(q_dyn, SellkeDiscrete(; dt = 1.0,
                        interventions = [ScheduledIntervention(1.0, [:η => 1.0])]);
                        save_transmission_tree = true)
        caps_eta = episode_capabilities(sol_eta)
        @test !caps_eta.has_stable_entity_id
        @test any(ep -> ep.origin === :import, each_episode(sol_eta))

        sol_omega = solve(q_dyn, SellkeDiscrete(; dt = 1.0,
                          interventions = [ScheduledIntervention(1.0, [:ω => 1.0])]);
                          save_transmission_tree = true)
        caps_omega = episode_capabilities(sol_omega)
        @test caps_omega.has_reinfection
        @test !caps_omega.has_stable_entity_id

        # E07: Structured reinfection encodes visit IDs, NOT 1:1 person IDs
        rn_sirs_net = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
            0.5, R --> S
        end
        q_net_sirs = SellkeProblem(rn_sirs_net, [:S => 30, :I => 4, :R => 0], (0.0, 10.0),
                                   [:β => 34.0, :γ => 0.2, :N => 34.0]; seed = 1)
        sol_net_sirs = solve(q_net_sirs, SellkeDiscrete(; dt = 1.0, contact = complete_network(34));
                             save_transmission_tree = true)
        caps_ns = episode_capabilities(sol_net_sirs)
        @test caps_ns.has_reinfection
        @test !caps_ns.has_stable_entity_id

        # E08: Zero transmission (β = 0.0) preserves founder episodes in both Discrete & Individual
        q_b0 = SellkeProblem(rn_sir, [:S => 30, :I => 4, :R => 0], (0.0, 10.0),
                             [:β => 0.0, :γ => 0.2, :N => 34.0]; seed = 1)
        for alg_b0 in (SellkeDiscrete(; dt = 1.0), SellkeIndividual())
            sol_b0 = solve(q_b0, alg_b0; save_transmission_tree = true)
            caps_b0 = episode_capabilities(sol_b0)
            @test caps_b0.has_episodes
            eps_b0 = each_episode(sol_b0)
            @test length(eps_b0) == 4
            @test all(ep -> ep.origin === :founder && ep.compartment === :I, eps_b0)
            for (tk, uk) in zip(sol_b0.t, sol_b0.u)
                @test _reaggregate_sir(eps_b0, 30, 4, tk) == (uk[1], uk[2], uk[3])
            end
        end

        # E10: Time-zero transfer pulse R -> I is NOT misclassified as :founder
        q_tr = SellkeProblem(rn_sir, [:S => 30, :I => 4, :R => 4], (0.0, 10.0),
                             [:β => 0.5, :γ => 0.2, :N => 34.0]; seed = 1)
        pulse_t0 = ScheduledIntervention(0.0, [:β => 0.4];
                                         state_pulses = [StatePulse(:transfer, :R, :I, 2, false)])
        sol_tr = solve(q_tr, SellkeDiscrete(; dt = 1.0, interventions = [pulse_t0]);
                       save_transmission_tree = true)
        eps_tr = each_episode(sol_tr)
        @test count(ep -> ep.origin === :founder, eps_tr) == 0
        @test count(ep -> ep.entry_time == 0.0 && ep.origin === :unknown, eps_tr) == 6

        # E11: One-way precursor recruitment (J -> S) is NOT reinfection
        rn_prec = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
            0.4, J --> S
        end
        q_prec = SellkeProblem(rn_prec, [:S => 30, :I => 4, :R => 0, :J => 5], (0.0, 10.0),
                               [:β => 0.5, :γ => 0.2, :N => 34.0]; seed = 1)
        sol_prec = solve(q_prec, SellkeDiscrete(; dt = 1.0); save_transmission_tree = true)
        @test !episode_capabilities(sol_prec).has_reinfection
    end

    @testset "Pass 2 Codex audit regressions (F03, F04, F06, F07)" begin
        # F03: Zero transmission with competing non-infection exit (S --> R) must NOT pull R into episodes
        rn_mg = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
            0.15, S --> R
        end
        q_mg0 = SellkeProblem(rn_mg, [:S => 30, :I => 4, :R => 0], (0.0, 10.0),
                              [:β => 0.0, :γ => 0.2, :N => 34.0]; seed = 1)
        for alg_mg in (SellkeDiscrete(; dt = 1.0), SellkeIndividual())
            sol_mg = solve(q_mg0, alg_mg; save_transmission_tree = true)
            eps_mg = each_episode(sol_mg)
            @test length(eps_mg) == 4
            @test count(z -> z.compartment === :R, eps_mg) == 0
            @test all(z -> z.origin === :founder && z.compartment === :I, eps_mg)
        end
        # F03b: No initial infectives + R(0) = 4 must accept legitimately empty infection tree
        q_mg_empty = SellkeProblem(rn_mg, [:S => 30, :I => 0, :R => 4], (0.0, 10.0),
                                   [:β => 0.0, :γ => 0.2, :N => 34.0]; seed = 1)
        sol_mge = solve(q_mg_empty, SellkeDiscrete(; dt = 1.0); save_transmission_tree = true)
        @test episode_capabilities(sol_mge).has_episodes
        @test isempty(each_episode(sol_mge))

        # F04: Dynamically activated transmission (:lazy_ord) must report has_stable_entity_id == false
        q_act = SellkeProblem(rn_sir, [:S => 30, :I => 4, :R => 0], (0.0, 10.0),
                              [:β => 0.0, :γ => 0.2, :N => 34.0]; seed = 1)
        sol_act_rf = solve(q_act, SellkeDiscrete(; dt = 1.0,
                           interventions = [ScheduledIntervention(1.0, [:β => 1.0])]);
                           save_transmission_tree = true)
        @test !episode_capabilities(sol_act_rf).has_stable_entity_id
        st_act = start_discrete(q_act, SellkeDiscrete(; dt = 1.0);
                                save_transmission_tree = true, mutable_params = [:β])
        schedule_effect!(st_act, :β => 1.0, 1.0)
        sol_act_br = finalize_solution(advance_to!(st_act, 10.0))
        @test !episode_capabilities(sol_act_br).has_stable_entity_id

        # F06: Zero-valued intervention updates (ω -> 0, η -> 0) and unattained post-MaxIters
        # interventions must NOT fabricate reinfection or entry capabilities
        rn_dyn = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
            η, 0 --> I
            ω, R --> S
        end
        q_zero_iv = SellkeProblem(rn_dyn, [:S => 30, :I => 4, :R => 0], (0.0, 10.0),
                                  [:β => 0.5, :γ => 0.2, :N => 34.0, :η => 0.0, :ω => 0.0];
                                  equivalence = :labelled, seed = 1)
        for ivs_z in (ScheduledIntervention[],
                      [ScheduledIntervention(1.0, [:ω => 0.0])],
                      [ScheduledIntervention(1.0, [:η => 0.0])])
            c_z = episode_capabilities(solve(q_zero_iv, SellkeDiscrete(; dt = 1.0, interventions = ivs_z);
                                             save_transmission_tree = true))
            @test !c_z.has_reinfection
            @test c_z.has_stable_entity_id
        end
        # Unattained future waning after early MaxIters must not flag has_reinfection
        sol_early_max = solve(q_zero_iv, SellkeDiscrete(; dt = 1.0,
                              interventions = [ScheduledIntervention(5.0, [:ω => 1.0])]);
                              save_transmission_tree = true, maxevents = 1)
        @test sol_early_max.retcode == SciMLBase.ReturnCode.MaxIters
        @test !episode_capabilities(sol_early_max).has_reinfection

        # F07: Padded saveat endpoints past extinction on t_end == Inf must NOT inflate horizon_time
        q_ext0 = SellkeProblem(rn_sir, [:S => 30, :I => 4, :R => 0], (0.0, Inf),
                               [:β => 0.0, :γ => 0.0, :N => 34.0]; seed = 1)
        st_ext0 = start_discrete(q_ext0, SellkeDiscrete(; dt = 1.0);
                                 saveat = [0.0, 30.0], save_transmission_tree = true)
        advance_to!(st_ext0, Inf)
        sol_ext0 = finalize_solution(st_ext0)
        caps_ext0 = episode_capabilities(sol_ext0)
        @test sol_ext0.t == [0.0, 30.0]
        @test caps_ext0.horizon_time == 0.0
        @test caps_ext0.has_exact_horizon
        @test first(each_episode(sol_ext0)).censor_time == 0.0
        @test any(r -> occursin("extrapolation", r), caps_ext0.reasons)

        # Ordinary SIR extinct before saveat=[0, 100] reports true attained extinction time (< 100)
        q_sir_inf = SellkeProblem(rn_sir, [:S => 30, :I => 4, :R => 0], (0.0, Inf),
                                  [:β => 0.5, :γ => 0.2, :N => 34.0]; seed = 1)
        sol_pad = solve(q_sir_inf, SellkeDiscrete(; dt = 1.0);
                        saveat = [0.0, 100.0], save_transmission_tree = true)
        caps_pad = episode_capabilities(sol_pad)
        @test sol_pad.t == [0.0, 100.0]
        @test caps_pad.horizon_time == sol_pad.attained_time
        @test caps_pad.horizon_time < 100.0
        @test caps_pad.has_exact_horizon
    end
end
