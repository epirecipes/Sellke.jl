# ===========================================================================
# Checkpointed Stepping, Forking & Dynamic Scheduling for Well-Mixed
# SellkeDiscrete (ADR-011 / S3)
# ===========================================================================
#
# Provides:
#   start_discrete(prob, alg, noise; ...) -> DiscreteSimulationState
#   advance_to!(state, target_time)       -> DiscreteSimulationState
#   checkpoint(state)                     -> DiscreteCheckpoint
#   fork_state(snap)                      -> DiscreteSimulationState
#   schedule_effect!(state, effect, time) -> DiscreteSimulationState
#   finalize_solution(state)              -> SellkeSolution
#
# Guarantees bit-for-bit parity with full replay (`solve(prob, alg)`) across
# grid-aligned parameter schedules (including `carry_autonomous = true`),
# complete state isolation across branches, and explicit rejection of
# unsupported contact structures, StatePulses, stale timestamps, and backward
# advances.

const _DISCRETE_BRANCH_SCHEMA_VERSION = 1

# ---------------------------------------------------------------------------
# Deep-copy helpers for internal discrete simulation containers
# ---------------------------------------------------------------------------

function _clone_fenwick_pool(fp::_FenwickPool)::_FenwickPool
    return _FenwickPool(
        copy(fp.tree),
        copy(fp.weights),
        copy(fp.raw_weights),
        copy(fp.slot_to_node),
        copy(fp.node_to_slot),
        copy(fp.free_slots),
        fp.total,
        fp.peak_total,
        fp.scale_exp
    )
end

function _clone_tree_tracker(tr::_TreeTracker)::_TreeTracker
    fpools = Dict{Int, _FenwickPool}()
    for (k, v) in tr.fenwick_pools
        fpools[k] = _clone_fenwick_pool(v)
    end
    return _TreeTracker(
        copy(tr.rx_donor_sp),
        copy(tr.in_inf_subsystem),
        copy(tr.tree_notes),
        fpools,
        copy(tr.node_of_eid),
        copy(tr.t_node_ids),
        copy(tr.t_infector),
        copy(tr.t_inf_time),
        copy(tr.t_rec_time),
        copy(tr.t_comp),
        copy(tr.t_donor_comp),
        copy(tr.t_eids)
    )
end

function _clone_active_inf_pool(p::_ActiveInfectivePool)::_ActiveInfectivePool
    return _ActiveInfectivePool(
        copy(p.eids),
        copy(p.comp_idx),
        copy(p.enter_time),
        copy(p.initial_age),
        copy(p.inf_mult),
        copy(p.pos)
    )
end

function _clone_driven_pool(p::_DrivenClassPool)::_DrivenClassPool
    return _DrivenClassPool(
        p.class_idx,
        p.src_sp,
        p.mode,
        p.sus_dist,
        p.init_total,
        p.init_rank,
        p.init_Q_next,
        deepcopy(p.reentry_heap),
        p.reentry_seq,
        p.label_perm === nothing ? nothing : copy(p.label_perm),
        p.next_agent_id,
        copy(p.active_mask),
        copy(p.group_is_inf),
        copy(p.group_thresh_dists),
        BinaryMinHeap{Tuple{Float64, Int}}[deepcopy(h) for h in p.group_heaps],
        p.track_active_list,
        copy(p.active_agents),
        copy(p.active_pos),
        BinaryMinHeap{Tuple{Float64, Int}}[deepcopy(h) for h in p.overflow_heaps],
        Dict{Int, Tuple{Float64, Float64}}[copy(d) for d in p.overflow_draw]
    )
end

function _clone_loop_state(st::_DiscreteLoopState)::_DiscreteLoopState
    return _DiscreteLoopState(
        st.t, st.step_idx, st.ev_seq, st.entry_agent_seq, st.save_cursor,
        st.iv_cursor, st.n_events, st.rebase_count, st.retcode, st.cur_epoch
    )
end

function _compute_discrete_fingerprint(prob::SellkeProblem, alg::SellkeDiscrete,
                                       noise::AbstractSellkeNoise)::UInt64
    adapted = prob.report.structural.adapted
    return hash((
        _DISCRETE_BRANCH_SCHEMA_VERSION,
        adapted.species_names,
        adapted.parameter_names,
        prob.u0,
        prob.tspan,
        prob.equivalence,
        prob.exit_grouping,
        alg.dt,
        alg.hazard_mode,
        alg.within_step,
        alg.dwell_rounding,
        alg.rebase_interval,
        typeof(noise)
    ))
end

# ---------------------------------------------------------------------------
# Public State & Checkpoint Containers
# ---------------------------------------------------------------------------

"""
    DiscreteSimulationState

Mutable incremental simulation state for well-mixed `SellkeDiscrete`, constructed by
`start_discrete` and manipulated via `advance_to!`, `schedule_effect!`, `checkpoint`,
and `finalize_solution`.
"""
mutable struct DiscreteSimulationState{P <: SellkeProblem, N <: AbstractSellkeNoise}
    # Immutable model / run metadata & fingerprint
    const fingerprint::UInt64
    const schema_version::Int
    const prob::P
    const alg::SellkeDiscrete{WellMixed}
    const noise::N
    const report::CompilationReport
    const adapted::AdaptedSystem
    const sc::StructuralClassification
    const plan::_DrivenPlan
    const t0::Float64
    const t_end::Float64
    const dt::Float64
    const hazard_mode::Symbol
    const within_step::Symbol
    const dwell_rounding::Symbol
    const rebase_every::Int
    const maxevents::Int
    const exit_grouping::Symbol
    const save_events::Bool
    const save_transmission_tree::Bool
    const save_grid::Union{Nothing, Vector{Float64}}
    const obs_mode::Symbol
    const has_time_dep::Bool
    const entry_key::Union{Nothing, Vector{Int}}
    const track_absorbing::BitVector

    # Dynamic epoch & compiled hazard evaluators
    active_report::CompilationReport
    cur_pvals::Union{Nothing, Dict{Any, Float64}}
    iv_touched_params::Set{Symbol}
    driven_h_exprs::Any
    entry_p_exprs::Any
    driven_h_eval::Any
    driven_het_base_eval::Any
    entry_eval::Any
    prob_info::Union{Nothing, Vector{_DiscreteProbRxInfo}}
    auto_exits_vec::Vector{Union{Nothing, CompiledAutonomousExit}}
    epoch_specs::Vector{Vector{Union{Nothing, CompiledAutonomousExit}}}
    epoch_times::Vector{Float64}
    sus_dists::Vector{Union{Nothing, UnivariateDistribution}}
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}}
    has_het_inf::Bool
    kernel_vec::Any
    het_rx_mode::Vector{Int}

    # Dynamic simulation state
    st::_DiscreteLoopState
    u::Vector{Int}
    u_counts::Vector{Float64}
    u_eff::Vector{Float64}
    u_eff_exp::Vector{Int}
    raw_sev::Vector{Float64}
    Λ::Vector{Float64}
    total_Λ::Vector{Float64}
    ΔΛ::Vector{Float64}
    Λ_old::Vector{Float64}
    Λ_val::Vector{Float64}
    Λ_exp::Vector{Int}
    ΔΛ_val::Vector{Float64}
    ΔΛ_exp::Vector{Int}
    pools::Vector{_DrivenClassPool}
    event_heap::BinaryMinHeap{_AutoEvent}
    absorbing_occ::Vector{Vector{Tuple{UInt64, Float64, Float64, Float64, Int, Int}}}
    active_inf_pool::Union{Nothing, _ActiveInfectivePool}
    driven_inf_weights::Vector{Dict{UInt64, Float64}}
    tree::Union{Nothing, _TreeTracker}
    ivs::Vector{ScheduledIntervention}
    ivs_init::Vector{ScheduledIntervention}

    # Recorded trajectory & event buffers
    ts::Vector{Float64}
    us::Vector{Vector{Int}}
    ev_times::Union{Nothing, Vector{Float64}}
    ev_rxs::Union{Nothing, Vector{Int}}

    # Reusable per-instance scratch buffers (never shared across branches)
    h_buf::Vector{Float64}
    h_exp_buf::Vector{Int}
    h_alt_buf::Vector{Float64}
    entry_rates::Vector{Float64}
    outcome_w::Vector{Float64}
    crossed_map::Dict{Int, Tuple{Float64, Int, Int}}
    crossed_list::Vector{Tuple{Float64, Int, Int, Int}}
    pending_tree_inserts::Vector{Tuple{Int, Int, Float64}}
    pending_auto_events::Vector{_AutoEvent}
    pending_reentries::Vector{Int}
end

function Base.show(io::IO, state::DiscreteSimulationState)
    print(io, "DiscreteSimulationState(t=", state.st.t,
          ", step=", state.st.step_idx,
          ", tspan=(", state.t0, ", ", state.t_end, ")",
          ", events=", state.st.n_events,
          ", retcode=", state.st.retcode, ")")
end

"""
    DiscreteCheckpoint

Isolated immutable snapshot of a `DiscreteSimulationState`, created by `checkpoint(state)`
and branched into independent simulations via `fork_state(snap)`.
"""
struct DiscreteCheckpoint{P <: SellkeProblem, N <: AbstractSellkeNoise}
    fingerprint::UInt64
    schema_version::Int
    t::Float64
    step_idx::Int
    _state::DiscreteSimulationState{P, N}
end

function Base.show(io::IO, cp::DiscreteCheckpoint)
    print(io, "DiscreteCheckpoint(t=", cp.t,
          ", step=", cp.step_idx,
          ", schema_v=", cp.schema_version,
          ", fingerprint=0x", string(cp.fingerprint; base = 16, pad = 16), ")")
end

function _clone_discrete_state(s::DiscreteSimulationState{P, N})::DiscreteSimulationState{P, N} where {P, N}
    n_dr = length(s.plan.driven_rx_list)
    n_ent = length(s.plan.entry_rxs)
    return DiscreteSimulationState{P, N}(
        s.fingerprint,
        s.schema_version,
        s.prob,
        s.alg,
        s.noise,
        s.report,
        s.adapted,
        s.sc,
        s.plan,
        s.t0,
        s.t_end,
        s.dt,
        s.hazard_mode,
        s.within_step,
        s.dwell_rounding,
        s.rebase_every,
        s.maxevents,
        s.exit_grouping,
        s.save_events,
        s.save_transmission_tree,
        s.save_grid,
        s.obs_mode,
        s.has_time_dep,
        s.entry_key,
        copy(s.track_absorbing),
        s.active_report,
        s.cur_pvals === nothing ? nothing : copy(s.cur_pvals),
        copy(s.iv_touched_params),
        s.driven_h_exprs,
        s.entry_p_exprs,
        s.driven_h_eval,
        s.driven_het_base_eval,
        s.entry_eval,
        s.prob_info,
        s.auto_exits_vec,
        copy(s.epoch_specs),
        copy(s.epoch_times),
        s.sus_dists,
        s.inf_dists,
        s.has_het_inf,
        s.kernel_vec,
        copy(s.het_rx_mode),
        _clone_loop_state(s.st),
        copy(s.u),
        copy(s.u_counts),
        copy(s.u_eff),
        copy(s.u_eff_exp),
        copy(s.raw_sev),
        copy(s.Λ),
        copy(s.total_Λ),
        copy(s.ΔΛ),
        copy(s.Λ_old),
        copy(s.Λ_val),
        copy(s.Λ_exp),
        copy(s.ΔΛ_val),
        copy(s.ΔΛ_exp),
        _DrivenClassPool[_clone_driven_pool(p) for p in s.pools],
        deepcopy(s.event_heap),
        [copy(v) for v in s.absorbing_occ],
        s.active_inf_pool === nothing ? nothing : _clone_active_inf_pool(s.active_inf_pool),
        [copy(d) for d in s.driven_inf_weights],
        s.tree === nothing ? nothing : _clone_tree_tracker(s.tree),
        copy(s.ivs),
        copy(s.ivs_init),
        copy(s.ts),
        Vector{Int}[copy(uk) for uk in s.us],
        s.ev_times === nothing ? nothing : copy(s.ev_times),
        s.ev_rxs === nothing ? nothing : copy(s.ev_rxs),
        Vector{Float64}(undef, n_dr),
        zeros(Int, n_dr),
        (s.has_het_inf || s.kernel_vec !== nothing) ? Vector{Float64}(undef, n_dr) : Float64[],
        Vector{Float64}(undef, n_ent),
        Vector{Float64}(undef, s.plan.max_outcomes),
        Dict{Int, Tuple{Float64, Int, Int}}(),
        Tuple{Float64, Int, Int, Int}[],
        Tuple{Int, Int, Float64}[],
        _AutoEvent[],
        Int[]
    )
end

# ---------------------------------------------------------------------------
# Internal intervention application helper on DiscreteSimulationState
# ---------------------------------------------------------------------------

function _apply_state_due_ivs!(state::DiscreteSimulationState, t_cur::Float64, tol_t_cur::Float64)::Int
    st = state.st
    ivs = state.ivs
    adapted = state.adapted
    sc = state.sc
    plan = state.plan
    driven_rx_list = plan.driven_rx_list
    entry_rxs = plan.entry_rxs
    groups = plan.groups
    groups_by_class = plan.groups_by_class
    n_sp = length(adapted.species)
    applied = 0

    while st.iv_cursor <= length(ivs) && ivs[st.iv_cursor].time <= t_cur + tol_t_cur
        iv = ivs[st.iv_cursor]
        st.iv_cursor += 1
        applied += 1
        !isempty(iv.state_pulses) &&
            throw(ArgumentError("DiscreteSimulationState does not support `StatePulse` / `TransferEffect` interventions; exclude state pulses or use `solve` replay."))

        if !isempty(iv.updates)
            if state.cur_pvals === nothing
                state.cur_pvals = copy(state.active_report.param_values)
            end
            if state.driven_h_exprs === nothing
                state.driven_h_exprs = Any[sc.per_capita_hazards[r] for r in driven_rx_list]
                state.entry_p_exprs = Any[adapted.reactions[r].propensity_expr for r in entry_rxs]
            end
            for (psym, pval) in iv.updates
                p_idx = findfirst(==(psym), adapted.parameter_names)
                p_idx === nothing && throw(ArgumentError("ScheduledIntervention parameter `:$psym` not found in system."))
                state.cur_pvals[adapted.parameters[p_idx]] = pval
                push!(state.iv_touched_params, psym)
            end
            state.driven_h_eval = _compile_hazard_functions(adapted, state.driven_h_exprs, state.cur_pvals; cache_key = driven_rx_list)
            state.entry_eval = _compile_hazard_functions(adapted, state.entry_p_exprs, state.cur_pvals; cache_key = state.entry_key)
            iv_rep = _get_cached_iv_epoch_report(state.report, state.cur_pvals, state.iv_touched_params)
            state.active_report = iv_rep
            state.auto_exits_vec = _get_cached_auto_exits_vec(iv_rep)
            _validate_discrete_prob_auto_exits(adapted, sc, state.auto_exits_vec, state.hazard_mode)
            push!(state.epoch_specs, state.auto_exits_vec)
            push!(state.epoch_times, t_cur)
            st.cur_epoch = length(state.epoch_specs)
            state.sus_dists, state.inf_dists = _get_cached_het_dists(iv_rep)
            state.has_het_inf = any(!isnothing, state.inf_dists)
            if !isempty(state.pools)
                iv_thresh_map = _compile_driven_thresholds(iv_rep)
                for (c_idx, pc) in enumerate(state.pools)
                    pc.sus_dist = state.sus_dists[pc.src_sp]
                    if !isempty(iv_thresh_map)
                        for (gl, gid) in enumerate(groups_by_class[c_idx])
                            grp = groups[gid]
                            if length(grp.rx_idxs) == 1 && haskey(iv_thresh_map, grp.rx_idxs[1])
                                pc.group_thresh_dists[gl] = iv_thresh_map[grp.rx_idxs[1]]
                            end
                        end
                    end
                end
            end
            if iv.carry_autonomous && !isempty(state.event_heap)
                state.event_heap, dropped_occ = _carry_event_heap(
                    state.event_heap, state.epoch_specs, st.cur_epoch, t_cur, state.noise, st.iv_cursor;
                    dt = state.dt, dwell_rounding = state.dwell_rounding, hazard_mode = state.hazard_mode,
                    epoch_times = state.epoch_times
                )
                for (src_u, eid_d, ι_d, t_ent_d, init_a_d, hop_d, occ_ep_d) in dropped_occ
                    if state.track_absorbing[src_u]
                        push!(state.absorbing_occ[src_u], (eid_d, ι_d, t_ent_d, init_a_d, hop_d, occ_ep_d))
                    end
                end
            end
            _reactivate_or_carry_absorbing_occ!(
                state.absorbing_occ, state.event_heap, state.epoch_specs, plan.active_auto,
                st.cur_epoch, t_cur, iv.carry_autonomous, state.noise, st.iv_cursor, st;
                dt = state.dt, dwell_rounding = state.dwell_rounding, hazard_mode = state.hazard_mode
            )
            iv_plan_cached = nothing
            if state.hazard_mode === :probability
                iv_plan_cached = _get_cached_driven_plan(iv_rep, state.exit_grouping)
                state.prob_info = if iv_plan_cached.driven_rx_list == driven_rx_list
                    _get_cached_discrete_prob_info(iv_rep, iv_plan_cached, state.exit_grouping)
                else
                    Base.@lock _SYMBOLICS_LOCK _build_discrete_prob_info(adapted, sc, driven_rx_list, state.cur_pvals)
                end
            end
            if state.tree !== nothing
                ok_t_iv, rxd_iv, _ = _get_cached_donor_linearity(iv_rep, groups, state.exit_grouping)
                if ok_t_iv
                    merge!(state.tree.rx_donor_sp, rxd_iv)
                end
            end
            k_new = _get_cached_infectivity_kernels(iv_rep)
            state.kernel_vec = _kernels_to_vec(k_new, n_sp)
            if state.kernel_vec !== nothing && state.active_inf_pool === nothing
                state.active_inf_pool = _ActiveInfectivePool()
            end
            if state.has_het_inf || state.kernel_vec !== nothing
                iv_plan = iv_plan_cached !== nothing ? iv_plan_cached : _get_cached_driven_plan(iv_rep, state.exit_grouping)
                if iv_plan.driven_rx_list == driven_rx_list
                    state.driven_het_base_eval = iv_plan.driven_het_base_eval
                    copyto!(state.het_rx_mode, iv_plan.het_rx_mode)
                else
                    state.driven_het_base_eval, new_hrm = _compile_het_base_for_rx_list(
                        adapted, sc, driven_rx_list, state.cur_pvals, state.inf_dists, state.kernel_vec
                    )
                    copyto!(state.het_rx_mode, new_hrm)
                end
                if length(state.h_alt_buf) < length(driven_rx_list)
                    resize!(state.h_alt_buf, length(driven_rx_list))
                end
            else
                state.driven_het_base_eval = state.driven_h_eval
                fill!(state.het_rx_mode, 0)
            end
        end
    end
    return applied
end

# ---------------------------------------------------------------------------
# Public API: start_discrete, advance_to!, checkpoint, fork_state,
#             schedule_effect!, finalize_solution
# ---------------------------------------------------------------------------

"""
    start_discrete(prob::SellkeProblem, alg::SellkeDiscrete,
                   noise::AbstractSellkeNoise = prob.noise;
                   saveat = nothing, save_events::Bool = false,
                   save_transmission_tree::Bool = false,
                   maxevents::Int = 10_000_000,
                   mutable_params::AbstractVector{Symbol} = Symbol[]) -> DiscreteSimulationState

Initialize an incremental, checkpointable discrete-time Sellke simulation for a
well-mixed `SellkeDiscrete` problem (ADR-011 / S3).

Supports parameter-update interventions (both pre-existing on `prob`/`alg` and
dynamically added via `schedule_effect!`). Pass `mutable_params` for any parameter that
starts at `0.0` at `t0` and may later be turned on dynamically via `schedule_effect!`.
Rejects structured contacts, `@flow`/`continuous_flow`, and `StatePulse` interventions.
"""
function start_discrete(prob::SellkeProblem,
                        alg::SellkeDiscrete,
                        noise::AbstractSellkeNoise = prob.noise;
                        saveat = nothing,
                        save_events::Bool = false,
                        save_transmission_tree::Bool = false,
                        maxevents::Int = 10_000_000,
                        mutable_params::AbstractVector{Symbol} = Symbol[])
    alg.contact isa WellMixed ||
        throw(ArgumentError("start_discrete currently supports only well-mixed `SellkeDiscrete(; contact = WellMixed())`; got `$(typeof(alg.contact))`."))
    _has_problem_flow(prob) &&
        throw(ArgumentError("SellkeProblem has `@flow`/`continuous_flow`, which is unsupported by `SellkeDiscrete`."))

    eff_ivs = _resolve_problem_interventions(prob, alg.interventions)
    any(iv -> !isempty(iv.state_pulses), eff_ivs) &&
        throw(ArgumentError("start_discrete does not support `StatePulse` / `TransferEffect` interventions; exclude state pulses from the benchmark or use `solve` replay."))

    eff_alg = eff_ivs === alg.interventions ? alg :
              SellkeDiscrete(alg.dt, alg.hazard_mode, alg.within_step,
                             alg.dwell_rounding, alg.contact,
                             alg.initial_infected, eff_ivs, alg.rebase_interval)

    report = prob.report
    sc = report.structural
    adapted = sc.adapted
    u0 = prob.u0
    validate_initial_history(prob.initial_condition, adapted, u0)

    if report.level === :rtc || report.level === :unsupported
        throw(ArgumentError("SellkeDiscrete requires a `:final_size` or `:trajectory` model; got `:$(report.level)`. Reasons: $(join(report.reasons, "; "))"))
    end

    t0, t_end = prob.tspan
    (isfinite(t0) && t_end >= t0) ||
        throw(ArgumentError("Invalid tspan ($t0, $t_end): requires finite t0 and t_end >= t0."))

    n_sp = length(adapted.species)
    dt = eff_alg.dt
    hazard_mode = eff_alg.hazard_mode
    within_step = eff_alg.within_step
    dwell_rounding = eff_alg.dwell_rounding
    rebase_every = eff_alg.rebase_interval > 0 ? eff_alg.rebase_interval : typemax(Int)
    exit_grouping = prob.exit_grouping

    ivs_init = isempty(eff_ivs) ? ScheduledIntervention[] :
               ScheduledIntervention[iv for iv in eff_ivs if iv.time < t0]
    ivs = isempty(eff_ivs) ? ScheduledIntervention[] :
          ScheduledIntervention[iv for iv in eff_ivs if t0 <= iv.time <= t_end]

    iv_touched_params = Set{Symbol}()
    for psym in mutable_params
        findfirst(==(psym), adapted.parameter_names) === nothing &&
            throw(ArgumentError("mutable_params contains unknown parameter `:$psym`."))
        push!(iv_touched_params, psym)
    end
    for iv in eff_ivs
        for (psym, _) in iv.updates
            push!(iv_touched_params, psym)
        end
    end

    active_report = report
    cur_pvals = nothing
    if !isempty(ivs_init) && any(iv -> !isempty(iv.updates), ivs_init)
        cur_pvals = copy(report.param_values)
        for iv in ivs_init
            for (psym, pval) in iv.updates
                p_idx = findfirst(==(psym), adapted.parameter_names)
                p_idx === nothing && throw(ArgumentError("ScheduledIntervention parameter `:$psym` not found in system."))
                cur_pvals[adapted.parameters[p_idx]] = pval
            end
        end
        active_report = _get_cached_iv_epoch_report(report, cur_pvals, iv_touched_params)
    elseif !isempty(iv_touched_params)
        active_report = _get_cached_iv_epoch_report(report, report.param_values, iv_touched_params)
    end
    if active_report.level === :rtc || active_report.level === :unsupported
        throw(ArgumentError("SellkeDiscrete requires a `:final_size` or `:trajectory` model after applying intervention-touched parameters; got `:$(active_report.level)`."))
    end

    auto_exits_vec = _get_cached_auto_exits_vec(active_report)
    _validate_discrete_prob_auto_exits(adapted, sc, auto_exits_vec, hazard_mode)
    sus_dists, inf_dists = _get_cached_het_dists(active_report)
    has_het_inf = any(!isnothing, inf_dists)
    kernels = _get_cached_infectivity_kernels(active_report)
    kernel_vec = _kernels_to_vec(kernels, n_sp)
    plan = _get_cached_driven_plan(active_report, exit_grouping)

    active_driven = plan.active_driven
    groups = plan.groups
    groups_by_class = plan.groups_by_class
    driven_rx_list = plan.driven_rx_list
    entry_rxs = plan.entry_rxs
    species_names = adapted.species_names

    prob_info = hazard_mode === :probability ? _get_cached_discrete_prob_info(active_report, plan, exit_grouping) : nothing
    driven_h_eval = plan.driven_h_eval
    driven_het_base_eval = plan.driven_het_base_eval
    entry_eval = plan.entry_eval

    h_buf = Vector{Float64}(undef, length(driven_rx_list))
    h_exp_buf = zeros(Int, length(driven_rx_list))
    h_alt_buf = (has_het_inf || kernel_vec !== nothing) ? Vector{Float64}(undef, length(driven_rx_list)) : Float64[]
    entry_rates = Vector{Float64}(undef, length(entry_rxs))

    u = copy(u0)
    u_counts = Vector{Float64}(undef, n_sp)
    u_eff = Vector{Float64}(undef, n_sp)
    u_eff_exp = zeros(Int, n_sp)
    @inbounds for i in 1:n_sp
        fv = Float64(u0[i])
        u_counts[i] = fv
        u_eff[i] = fv
    end
    if has_het_inf || kernel_vec !== nothing
        for u_idx in 1:n_sp
            if inf_dists[u_idx] !== nothing || _has_kernel(kernel_vec, u_idx)
                u_eff[u_idx] = 0.0
            end
        end
    end
    active_inf_pool = kernel_vec === nothing ? nothing : _ActiveInfectivePool()
    raw_sev = zeros(Float64, n_sp)
    het_rx_mode = copy(plan.het_rx_mode)

    nD = length(active_driven)
    nG = length(groups)
    Λ = zeros(Float64, nG)
    total_Λ = zeros(Float64, nG)
    ΔΛ = zeros(Float64, nG)
    Λ_old = zeros(Float64, nG)
    Λ_val = zeros(Float64, nG)
    Λ_exp = zeros(Int, nG)
    ΔΛ_val = zeros(Float64, nG)
    ΔΛ_exp = zeros(Int, nG)

    track_absorbing = falses(n_sp)
    for r in eachindex(adapted.reactions)
        s_r = sc.reaction_sources[r]
        if s_r !== nothing
            track_absorbing[s_r] = true
        end
    end
    fpa_disc = Set{Int}()
    driven_inf_weights = [Dict{UInt64, Float64}() for _ in 1:n_sp]
    for d_sp in active_driven
        if (has_het_inf && inf_dists[d_sp] !== nothing) || _has_kernel(kernel_vec, d_sp)
            push!(fpa_disc, d_sp)
        end
    end
    pools = _init_driven_pools(active_driven, groups, groups_by_class, u0, sus_dists, noise, report.equivalence;
                               force_per_agent_species = fpa_disc,
                               struct_driven = sc.driven)
    if has_het_inf || kernel_vec !== nothing
        for c_idx in 1:nD
            d_sp = active_driven[c_idx]
            has_k_d = _has_kernel(kernel_vec, d_sp)
            d_inf_d = has_het_inf ? inf_dists[d_sp] : nothing
            (d_inf_d !== nothing || has_k_d) || continue
            nc_p = pools[c_idx].class_idx
            for ag in 1:u0[d_sp]
                eid_ag = pack_entity_id(nc_p, ag)
                ι_ag = d_inf_d === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf_d, eid_ag, d_sp, 1)
                driven_inf_weights[d_sp][eid_ag] = ι_ag
                if d_inf_d !== nothing && !has_k_d
                    _add_u_eff_scaled!(u_eff, u_eff_exp, d_sp, ι_ag)
                end
                if has_k_d
                    a_init_d = _sample_inactive_initial_age(noise, prob.initial_condition, adapted.species_names[d_sp], ag, eid_ag)
                    _add_active_infective!(active_inf_pool, eid_ag, d_sp, t0, a_init_d, ι_ag)
                end
            end
        end
    end

    tree = nothing
    if save_transmission_tree
        if kernel_vec !== nothing
            @warn "TransmissionTree disabled (returning `nothing`): age-of-infection @infectivity kernels are not yet supported by TransmissionTree donor attribution."
        else
            ok_lin, rx_donor_sp_raw, why = _get_cached_donor_linearity(active_report, groups, exit_grouping)
            if ok_lin
                rx_donor_sp = copy(rx_donor_sp_raw)
                in_inf_sub = _compute_infectious_subsystem(sc, auto_exits_vec, groups, entry_rxs, rx_donor_sp, plan.active_auto)
                for grp in groups
                    in_inf_sub[grp.src_sp] && continue
                    for r_idx in grp.rx_idxs
                        haskey(rx_donor_sp, r_idx) && continue
                        d_r = sc.reaction_dests[r_idx]
                        if d_r !== nothing && in_inf_sub[d_r]
                            rx_donor_sp[r_idx] = 0
                        end
                    end
                end
                fenwick_pools = Dict{Int, _FenwickPool}()
                for u_idx in plan.active_auto
                    if in_inf_sub[u_idx]
                        fenwick_pools[u_idx] = _FenwickPool(max(16, u0[u_idx] + 16))
                    end
                end
                tree = _TreeTracker(
                    rx_donor_sp, in_inf_sub, String[], fenwick_pools, Dict{UInt64, Int}(),
                    Int[], Int[], Float64[], Float64[], Symbol[], Union{Symbol, Nothing}[], UInt64[]
                )
            else
                @warn "TransmissionTree disabled (returning `nothing`): $why"
            end
        end
    end

    struct_driven_set = Set(sc.driven)
    event_heap = BinaryMinHeap{_AutoEvent}()
    absorbing_occ = [Tuple{UInt64, Float64, Float64, Float64, Int, Int}[] for _ in 1:n_sp]
    ev_seq = 0
    founder_seq = 0
    for u_idx in plan.active_auto
        spec = auto_exits_vec[u_idx]
        has_k = _has_kernel(kernel_vec, u_idx)
        if _should_skip_pruned_driven_founder(u_idx, struct_driven_set, spec, (has_het_inf && inf_dists[u_idx] !== nothing) || has_k)
            if (track_absorbing[u_idx] && (!isempty(ivs) || tree !== nothing)) ||
               (tree !== nothing && tree.in_inf_subsystem[u_idx])
                s_cls = something(findfirst(==(u_idx), sc.driven), 1)
                for occ_idx in 1:u0[u_idx]
                    eid_pd = pack_entity_id(s_cls, occ_idx)
                    if track_absorbing[u_idx] && (!isempty(ivs) || tree !== nothing)
                        push!(absorbing_occ[u_idx], (eid_pd, 1.0, t0, 0.0, 1, 1))
                    end
                    if tree !== nothing && tree.in_inf_subsystem[u_idx]
                        nid = length(tree.t_node_ids) + 1
                        push!(tree.t_node_ids, nid)
                        push!(tree.t_infector, 0)
                        push!(tree.t_inf_time, t0)
                        push!(tree.t_rec_time, Inf)
                        push!(tree.t_comp, species_names[u_idx])
                        push!(tree.t_donor_comp, nothing)
                        push!(tree.t_eids, eid_pd)
                        tree.node_of_eid[eid_pd] = nid
                        _fenwick_insert!(tree.fenwick_pools[u_idx], nid, 1.0)
                    end
                end
            end
            continue
        end
        d_inf_u = has_het_inf ? inf_dists[u_idx] : nothing
        if _is_auto_spec_inactive(spec) && d_inf_u === nothing && !has_k && !track_absorbing[u_idx] &&
           (tree === nothing || !tree.in_inf_subsystem[u_idx])
            founder_seq += u0[u_idx]
            continue
        end
        for occ_idx in 1:u0[u_idx]
            founder_seq += 1
            eid = pack_entity_id(0, founder_seq)
            d_inf = has_het_inf ? inf_dists[u_idx] : nothing
            ι = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, u_idx, 1)
            if d_inf !== nothing && !has_k
                _add_u_eff_scaled!(u_eff, u_eff_exp, u_idx, ι)
            end
            sampled_age = 0.0
            if tree !== nothing && tree.in_inf_subsystem[u_idx]
                nid = length(tree.t_node_ids) + 1
                push!(tree.t_node_ids, nid)
                push!(tree.t_infector, 0)
                push!(tree.t_inf_time, t0)
                push!(tree.t_rec_time, Inf)
                push!(tree.t_comp, species_names[u_idx])
                push!(tree.t_donor_comp, nothing)
                push!(tree.t_eids, eid)
                tree.node_of_eid[eid] = nid
                _fenwick_insert!(tree.fenwick_pools[u_idx], nid, ι)
            end
            if !_is_auto_spec_inactive(spec)
                τ_disc, τ_raw, d_int, rx_idx, sampled_age = _sample_discrete_initial_hop_with_age_raw(
                    noise, spec, prob.initial_condition, species_names[u_idx], occ_idx, eid,
                    dt, hazard_mode, dwell_rounding, t0
                )
                if isfinite(τ_disc)
                    ev_seq += 1
                    push!(event_heap, _AutoEvent(t0 + τ_disc, ev_seq, eid, u_idx, d_int, rx_idx, 1, ι, t0, sampled_age, t0 + τ_raw))
                elseif track_absorbing[u_idx]
                    push!(absorbing_occ[u_idx], (eid, ι, t0, sampled_age, 1, 1))
                end
            else
                sampled_age = _sample_inactive_initial_age(noise, prob.initial_condition, species_names[u_idx], occ_idx, eid)
                if track_absorbing[u_idx]
                    push!(absorbing_occ[u_idx], (eid, ι, t0, sampled_age, 1, 1))
                end
            end
            if has_k
                _add_active_infective!(active_inf_pool, eid, u_idx, t0, sampled_age, ι)
            end
        end
    end

    st = _DiscreteLoopState(t0, 0, ev_seq, 0, 1, 1, 0, 0, SciMLBase.ReturnCode.Success, 1)
    epoch_specs = Vector{Vector{Union{Nothing, CompiledAutonomousExit}}}([auto_exits_vec])
    epoch_times = Float64[t0]
    ev_times = save_events ? Float64[] : nothing
    ev_rxs = save_events ? Int[] : nothing
    entry_key = isempty(entry_rxs) ? nothing : Int[-r for r in entry_rxs]
    has_time_dep = !adapted.is_autonomous || any(rx -> rx.time_dependent, adapted.reactions)
    save_grid = _build_save_grid(saveat, t0, t_end)
    obs_mode = saveat === nothing ? :full_events : :saveat
    fp = _compute_discrete_fingerprint(prob, eff_alg, noise)

    state = DiscreteSimulationState{typeof(prob), typeof(noise)}(
        fp, _DISCRETE_BRANCH_SCHEMA_VERSION,
        prob, eff_alg, noise, report, adapted, sc, plan,
        t0, t_end, dt, hazard_mode, within_step, dwell_rounding, rebase_every, maxevents,
        exit_grouping, save_events, save_transmission_tree, save_grid, obs_mode,
        has_time_dep, entry_key, track_absorbing,
        active_report, cur_pvals, iv_touched_params, nothing, nothing,
        driven_h_eval, driven_het_base_eval, entry_eval, prob_info,
        auto_exits_vec, epoch_specs, epoch_times,
        sus_dists, inf_dists, has_het_inf, kernel_vec, het_rx_mode,
        st, u, u_counts, u_eff, u_eff_exp, raw_sev,
        Λ, total_Λ, ΔΛ, Λ_old, Λ_val, Λ_exp, ΔΛ_val, ΔΛ_exp,
        pools, event_heap, absorbing_occ, active_inf_pool, driven_inf_weights,
        tree, ivs, ivs_init,
        Float64[], Vector{Int}[], ev_times, ev_rxs,
        h_buf, h_exp_buf, h_alt_buf, entry_rates, Vector{Float64}(undef, plan.max_outcomes),
        Dict{Int, Tuple{Float64, Int, Int}}(), Tuple{Float64, Int, Int, Int}[],
        Tuple{Int, Int, Float64}[], _AutoEvent[], Int[]
    )

    # Apply any t == t0 pre-existing interventions and drain zero-duration exits BEFORE initial save
    horizon_outer = isfinite(t_end) ? max(0.0, t_end - t0) : dt
    tol_t0 = _discrete_time_tol(abs(t0), dt, horizon_outer)
    if state.st.iv_cursor <= length(state.ivs) && state.ivs[state.st.iv_cursor].time <= t0 + tol_t0
        _apply_state_due_ivs!(state, t0, tol_t0)
    end
    _drain_discrete_zero_exits!(
        state.event_heap, t0, tol_t0, false,
        adapted.reactions, plan.is_auto, plan.driven_to_class_vec, plan.groups_by_class,
        state.auto_exits_vec, state.inf_dists, state.has_het_inf, state.kernel_vec, state.active_inf_pool,
        state.pools, state.Λ, state.absorbing_occ, state.track_absorbing, state.tree, state.noise,
        state.u, state.u_counts, state.u_eff, state.driven_inf_weights,
        dt, hazard_mode, dwell_rounding,
        save_events, state.ev_times, state.ev_rxs, maxevents, state.st,
        state.u_eff_exp, state.total_Λ, state.Λ_val, state.Λ_exp
    )

    # Initial save at t0
    if save_grid === nothing
        push!(state.ts, t0)
        push!(state.us, copy(state.u))
    else
        while state.st.save_cursor <= length(save_grid) && save_grid[state.st.save_cursor] <= t0
            push!(state.ts, save_grid[state.st.save_cursor])
            push!(state.us, copy(state.u))
            state.st.save_cursor += 1
        end
    end

    return state
end

"""
    checkpoint(state::DiscreteSimulationState) -> DiscreteCheckpoint

Create an isolated immutable snapshot of `state` at its current time `state.st.t`,
preserving all thresholds, cumulative hazards, active pools, dwell queues, intervention
state, random counters, trajectory/event/tree buffers, and model fingerprint.
"""
function checkpoint(state::DiscreteSimulationState)
    snap_state = _clone_discrete_state(state)
    return DiscreteCheckpoint(state.fingerprint, state.schema_version,
                              state.st.t, state.st.step_idx, snap_state)
end

"""
    fork_state(snap::DiscreteCheckpoint) -> DiscreteSimulationState

Branch a fresh, fully independent `DiscreteSimulationState` from `snap`. Mutating,
scheduling effects on, or advancing the returned branch cannot affect `snap`, its parent,
or any sibling branch.
"""
function fork_state(snap::DiscreteCheckpoint)
    return _clone_discrete_state(snap._state)
end

function _effective_param_value_at(state::DiscreteSimulationState, psym::Symbol, time::Float64)::Float64
    p_idx = findfirst(==(psym), state.adapted.parameter_names)
    p_idx === nothing && throw(ArgumentError("Unknown parameter `:$psym` in schedule_effect!."))
    p_key = state.adapted.parameters[p_idx]
    val = state.cur_pvals !== nothing ? state.cur_pvals[p_key] : state.active_report.param_values[p_key]
    for idx in state.st.iv_cursor:length(state.ivs)
        iv = state.ivs[idx]
        iv.time > time && break
        for (k, v) in iv.updates
            k === psym && (val = v)
        end
    end
    return val
end

function _apply_scalar_iv_effect(cur_val::Float64, eff::AbstractInterventionEffect)::Float64
    if eff isa ScaleEffect
        return cur_val * eff.factor
    elseif eff isa SetEffect
        return eff.value
    elseif eff isa AddEffect
        return cur_val + eff.delta
    elseif eff isa CapEffect
        return min(cur_val, eff.limit)
    elseif eff isa FloorEffect
        return max(cur_val, eff.limit)
    elseif eff isa TransferEffect || eff isa PulseAddEffect
        throw(ArgumentError("schedule_effect! does not support state-pulse effect `$(typeof(eff))` in well-mixed discrete branching."))
    else
        throw(ArgumentError("Unsupported intervention effect `$(typeof(eff))` in schedule_effect!."))
    end
end

function _normalize_scheduled_updates(state::DiscreteSimulationState, effect, t_sched::Float64,
                                      carry_autonomous::Bool)::Vector{ScheduledIntervention}
    if effect isa ScheduledIntervention
        !isempty(effect.state_pulses) &&
            throw(ArgumentError("schedule_effect! does not support `StatePulse` interventions."))
        return ScheduledIntervention[ScheduledIntervention(t_sched, copy(effect.updates);
                                                           carry_autonomous = effect.carry_autonomous)]
    elseif effect isa Pair{Symbol, <:Real}
        return ScheduledIntervention[ScheduledIntervention(t_sched, Pair{Symbol, Float64}[effect.first => Float64(effect.second)];
                                                           carry_autonomous = carry_autonomous)]
    elseif effect isa Pair{Symbol, <:AbstractInterventionEffect}
        psym, eff = effect.first, effect.second
        cur_v = _effective_param_value_at(state, psym, t_sched)
        new_v = _apply_scalar_iv_effect(cur_v, eff)
        isfinite(new_v) || throw(DomainError(new_v, "Effect $eff on :$psym produced non-finite value $new_v."))
        return ScheduledIntervention[ScheduledIntervention(t_sched, Pair{Symbol, Float64}[psym => new_v];
                                                           carry_autonomous = carry_autonomous)]
    elseif effect isa AbstractVector{<:Pair{Symbol, <:Real}} || effect isa AbstractDict{Symbol, <:Real}
        ups = Pair{Symbol, Float64}[Symbol(k) => Float64(v) for (k, v) in effect]
        return ScheduledIntervention[ScheduledIntervention(t_sched, ups; carry_autonomous = carry_autonomous)]
    elseif effect isa AbstractVector{<:Pair{Symbol, <:AbstractInterventionEffect}}
        ups = Pair{Symbol, Float64}[]
        for (psym, eff) in effect
            cur_v = _effective_param_value_at(state, psym, t_sched)
            new_v = _apply_scalar_iv_effect(cur_v, eff)
            isfinite(new_v) || throw(DomainError(new_v, "Effect $eff on :$psym produced non-finite value $new_v."))
            push!(ups, psym => new_v)
        end
        return ScheduledIntervention[ScheduledIntervention(t_sched, ups; carry_autonomous = carry_autonomous)]
    elseif effect isa InterventionAtom
        effect.support isa TimeSpan ||
            throw(ArgumentError("schedule_effect! supports `TimeSpan` parameter InterventionAtoms only; got `$(typeof(effect.support))`."))
        (effect.effect isa TransferEffect || effect.effect isa PulseAddEffect) &&
            throw(ArgumentError("schedule_effect! does not support state-pulse InterventionAtom `$(typeof(effect.effect))`."))
        psym = effect.target
        cur_v = _effective_param_value_at(state, psym, t_sched)
        new_v = _apply_scalar_iv_effect(cur_v, effect.effect)
        isfinite(new_v) || throw(DomainError(new_v, "InterventionAtom on :$psym produced non-finite value $new_v."))
        out = ScheduledIntervention[ScheduledIntervention(t_sched, Pair{Symbol, Float64}[psym => new_v];
                                                          carry_autonomous = carry_autonomous)]
        if isfinite(effect.support.hi) && effect.support.hi <= state.t_end
            push!(out, ScheduledIntervention(effect.support.hi, Pair{Symbol, Float64}[psym => cur_v];
                                             carry_autonomous = carry_autonomous))
        end
        return out
    else
        throw(ArgumentError("Unsupported `effect` type `$(typeof(effect))` in schedule_effect!. Expected `ScheduledIntervention`, `Pair{Symbol, <:Real}`, `Pair{Symbol, <:AbstractInterventionEffect}`, vector of pairs, or parameter `InterventionAtom`."))
    end
end

"""
    schedule_effect!(state::DiscreteSimulationState, effect, time::Real;
                     carry_autonomous::Bool = true) -> DiscreteSimulationState
    schedule_effect!(state::DiscreteSimulationState, iv::ScheduledIntervention) -> DiscreteSimulationState

Schedule a parameter intervention on `state` at `time >= state.st.t` (`<= state.t_end`).
Accepts a `ScheduledIntervention` (without `StatePulse`s), `Pair{Symbol, <:Real}`,
`Pair{Symbol, <:AbstractInterventionEffect}` (`ScaleEffect`, `SetEffect`, `AddEffect`,
`CapEffect`, `FloorEffect`), a vector/dict of parameter pairs, or a `TimeSpan` parameter
`InterventionAtom`.

Contracts (ADR-011 / S3):
- Rejects stale timestamps (`time < state.st.t - tol`), `time > state.t_end`, non-finite
  times, unknown parameters, `StatePulse`s, and parameters pruned at `t0` (pass
  `mutable_params` to `start_discrete` to activate initially-zero parameters dynamically).
- Repeating a no-op parameter update leaves trajectories and Philox draws bit-for-bit unchanged.
- Scheduling at `time == state.st.t` applies the update immediately for the upcoming interval
  `(state.st.t, ...]`, matching full replay (`solve`) bit-for-bit.
"""
function schedule_effect!(state::DiscreteSimulationState, iv::ScheduledIntervention)
    return schedule_effect!(state, iv, iv.time; carry_autonomous = iv.carry_autonomous)
end

function schedule_effect!(state::DiscreteSimulationState, effect, time::Real;
                          carry_autonomous::Bool = true)
    t_sched = Float64(time)
    isfinite(t_sched) || throw(ArgumentError("schedule_effect! requires a finite time; got $time."))
    horizon_outer = isfinite(state.t_end) ? max(0.0, state.t_end - state.t0) : state.dt
    tol = _discrete_time_tol(max(abs(t_sched), abs(state.t0)), state.dt, horizon_outer)

    if t_sched < state.st.t - tol
        throw(ArgumentError("schedule_effect! received stale timestamp $t_sched < current state time $(state.st.t)."))
    end
    if isfinite(state.t_end) && t_sched > state.t_end + tol
        throw(ArgumentError("schedule_effect! timestamp $t_sched exceeds problem horizon t_end = $(state.t_end)."))
    end
    if effect isa ScheduledIntervention && abs(effect.time - t_sched) > tol
        throw(ArgumentError("ScheduledIntervention time $(effect.time) does not match explicit `time = $t_sched`."))
    end

    new_ivs = _normalize_scheduled_updates(state, effect, t_sched, carry_autonomous)
    adapted = state.adapted
    for iv in new_ivs
        isempty(iv.updates) && continue
        # Validate parameter existence, no-op check, and plan compatibility (no pruned-rx activation)
        is_noop = true
        trial_pvals = copy(state.cur_pvals !== nothing ? state.cur_pvals : state.active_report.param_values)
        trial_touched = copy(state.iv_touched_params)
        for (psym, pval) in iv.updates
            p_idx = findfirst(==(psym), adapted.parameter_names)
            p_idx === nothing && throw(ArgumentError("schedule_effect! parameter `:$psym` not found in system."))
            cur_v = _effective_param_value_at(state, psym, iv.time)
            if pval != cur_v
                is_noop = false
            end
            trial_pvals[adapted.parameters[p_idx]] = pval
            push!(trial_touched, psym)
        end
        is_noop && continue

        trial_rep = _get_cached_iv_epoch_report(state.report, trial_pvals, trial_touched)
        if trial_rep.level === :rtc || trial_rep.level === :unsupported
            throw(ArgumentError("schedule_effect! parameter update changes model level to `:$(trial_rep.level)`, which is unsupported by `SellkeDiscrete`."))
        end
        trial_plan = _get_cached_driven_plan(trial_rep, state.exit_grouping)
        if trial_plan.driven_rx_list != state.plan.driven_rx_list ||
           trial_plan.active_driven != state.plan.active_driven ||
           trial_plan.entry_rxs != state.plan.entry_rxs
            bad_ps = join([":$(k)" for (k, _) in iv.updates], ", ")
            throw(ArgumentError("schedule_effect! ($bad_ps) activates or removes reactions that were pruned at `t0`; pass `mutable_params = [$bad_ps]` to `start_discrete` so those reactions remain compiled."))
        end

        # Insert in sorted order at or after st.iv_cursor
        ins_pos = state.st.iv_cursor
        while ins_pos <= length(state.ivs) && state.ivs[ins_pos].time <= iv.time
            ins_pos += 1
        end
        insert!(state.ivs, ins_pos, iv)
    end

    # If scheduled at current state time, apply immediately so the upcoming interval uses it
    if state.st.iv_cursor <= length(state.ivs) && state.ivs[state.st.iv_cursor].time <= state.st.t + tol
        _apply_state_due_ivs!(state, state.st.t, tol)
        n_drained = _drain_discrete_zero_exits!(
            state.event_heap, state.st.t, tol, false,
            adapted.reactions, state.plan.is_auto, state.plan.driven_to_class_vec, state.plan.groups_by_class,
            state.auto_exits_vec, state.inf_dists, state.has_het_inf, state.kernel_vec, state.active_inf_pool,
            state.pools, state.Λ, state.absorbing_occ, state.track_absorbing, state.tree, state.noise,
            state.u, state.u_counts, state.u_eff, state.driven_inf_weights,
            state.dt, state.hazard_mode, state.dwell_rounding,
            state.save_events, state.ev_times, state.ev_rxs, state.maxevents, state.st,
            state.u_eff_exp, state.total_Λ, state.Λ_val, state.Λ_exp
        )
        if n_drained > 0 && !isempty(state.ts) && abs(state.ts[end] - state.st.t) <= tol
            state.us[end] = copy(state.u)
        end
    end
    return state
end

"""
    advance_to!(state::DiscreteSimulationState, target_time::Real) -> DiscreteSimulationState

Advance `state` along its original `(t0, dt, t_end)` step grid up to `target_time`,
applying any due scheduled interventions at step boundaries before saving.

Rejects backward advances (`target_time < state.st.t - tol`), non-finite targets
(unless `target_time == state.t_end == Inf`), and targets beyond `state.t_end`.
"""
function advance_to!(state::DiscreteSimulationState, target_time::Real)
    t_targ = Float64(target_time)
    isnan(t_targ) && throw(ArgumentError("advance_to! requires non-NaN target_time; got $target_time."))
    horizon_outer = isfinite(state.t_end) ? max(0.0, state.t_end - state.t0) : state.dt
    tol_cur = _discrete_time_tol(max(abs(state.st.t), abs(state.t0)), state.dt, horizon_outer)
    if t_targ < state.st.t - tol_cur
        throw(ArgumentError("advance_to! cannot move backward from t = $(state.st.t) to target_time = $t_targ."))
    end
    if isfinite(state.t_end) && t_targ > state.t_end + tol_cur
        throw(ArgumentError("advance_to! target_time = $t_targ exceeds problem horizon t_end = $(state.t_end)."))
    end
    if !isfinite(t_targ) && isfinite(state.t_end)
        throw(ArgumentError("advance_to! target_time = $t_targ exceeds finite horizon t_end = $(state.t_end)."))
    end

    st = state.st
    st.retcode == SciMLBase.ReturnCode.MaxIters && return state

    stop_lim = min(state.t_end, t_targ)
    while st.retcode != SciMLBase.ReturnCode.MaxIters
        paused_iv = _discrete_wellmixed_inner_loop!(
            state.driven_h_eval, state.driven_het_base_eval, state.entry_eval,
            state.kernel_vec, state.active_inf_pool,
            nothing, state.prob_info, state.adapted, state.sc, state.plan,
            state.auto_exits_vec, state.epoch_specs, state.inf_dists, state.has_het_inf, state.has_time_dep,
            state.pools, state.event_heap, state.absorbing_occ, state.track_absorbing, state.tree, state.noise,
            state.u, state.u_counts, state.u_eff, state.raw_sev,
            state.Λ, state.total_Λ, state.ΔΛ, state.Λ_old,
            state.h_buf, state.h_alt_buf, state.entry_rates, state.outcome_w,
            state.crossed_map, state.crossed_list, state.pending_tree_inserts,
            state.pending_auto_events, state.pending_reentries,
            state.ts, state.us, state.save_grid, state.save_events, state.ev_times, state.ev_rxs,
            state.ivs, state.t0, state.t_end, state.dt, state.hazard_mode, state.within_step,
            state.dwell_rounding, state.rebase_every, state.maxevents, st,
            state.het_rx_mode, state.driven_inf_weights, state.u_eff_exp,
            state.Λ_val, state.Λ_exp, state.ΔΛ_val, state.ΔΛ_exp, state.h_exp_buf,
            stop_lim
        )
        paused_iv || break

        t_cur = st.t
        tol_t_cur = _discrete_time_tol(max(abs(t_cur), abs(state.t0)), state.dt, horizon_outer)
        _apply_state_due_ivs!(state, t_cur, tol_t_cur)
        _drain_discrete_zero_exits!(
            state.event_heap, t_cur, tol_t_cur, false,
            state.adapted.reactions, state.plan.is_auto, state.plan.driven_to_class_vec, state.plan.groups_by_class,
            state.auto_exits_vec, state.inf_dists, state.has_het_inf, state.kernel_vec, state.active_inf_pool,
            state.pools, state.Λ, state.absorbing_occ, state.track_absorbing, state.tree, state.noise,
            state.u, state.u_counts, state.u_eff, state.driven_inf_weights,
            state.dt, state.hazard_mode, state.dwell_rounding,
            state.save_events, state.ev_times, state.ev_rxs, state.maxevents, st,
            state.u_eff_exp, state.total_Λ, state.Λ_val, state.Λ_exp
        )

        if state.save_grid === nothing
            push!(state.ts, t_cur)
            push!(state.us, copy(state.u))
        else
            while st.save_cursor <= length(state.save_grid) && state.save_grid[st.save_cursor] <= t_cur
                push!(state.ts, state.save_grid[st.save_cursor])
                push!(state.us, copy(state.u))
                st.save_cursor += 1
            end
        end

        st.retcode == SciMLBase.ReturnCode.MaxIters && break
        if isfinite(stop_lim) && t_cur >= stop_lim - tol_t_cur
            break
        end
    end

    return state
end

"""
    finalize_solution(state::DiscreteSimulationState) -> SellkeSolution

Extract a standard `SellkeSolution` snapshot from `state` without mutating `state`
(allowing callers to inspect prefix trajectories or episodes at a review time and
continue advancing or branching).
"""
function finalize_solution(state::DiscreteSimulationState)
    ts_out = copy(state.ts)
    us_out = Vector{Int}[copy(uk) for uk in state.us]
    horizon_outer = isfinite(state.t_end) ? max(0.0, state.t_end - state.t0) : state.dt
    tol_end = _discrete_time_tol(max(abs(state.st.t), abs(state.t0)), state.dt, horizon_outer)
    at_horizon = !isfinite(state.t_end) || (state.st.t >= state.t_end - tol_end)

    if state.save_grid !== nothing
        scur = state.st.save_cursor
        if state.st.retcode != SciMLBase.ReturnCode.MaxIters && at_horizon
            while scur <= length(state.save_grid)
                push!(ts_out, state.save_grid[scur])
                push!(us_out, copy(state.u))
                scur += 1
            end
        elseif state.st.retcode == SciMLBase.ReturnCode.MaxIters && (isempty(ts_out) || ts_out[end] < state.st.t)
            push!(ts_out, state.st.t)
            push!(us_out, copy(state.u))
        end
    end

    groups = state.plan.groups
    species_names = state.adapted.species_names
    min_margin = Inf
    for (g_id, grp) in enumerate(groups)
        q_next = _peek_group_threshold(state.pools[grp.class_idx], grp.group_local)
        if isfinite(q_next)
            min_margin = min(min_margin, abs(q_next - state.Λ[g_id]))
        end
    end
    final_Λ = Dict{Symbol, Float64}()
    for (g_id, grp) in enumerate(groups)
        key = grp.group_local == 1 ? species_names[grp.src_sp] :
              Symbol(species_names[grp.src_sp], :_g, grp.group_local)
        final_Λ[key] = state.total_Λ[g_id] + state.Λ[g_id]
    end
    sev_dict = Dict{Symbol, Float64}(species_names[u_idx] => state.raw_sev[u_idx] for u_idx in state.plan.active_auto)
    ledger = state.save_events ? EventLedger(copy(state.ev_times), copy(state.ev_rxs)) : nothing
    tree_out = state.tree !== nothing ?
        TransmissionTree(copy(state.tree.t_node_ids), copy(state.tree.t_infector),
                         copy(state.tree.t_inf_time), copy(state.tree.t_rec_time),
                         copy(state.tree.t_comp), copy(state.tree.t_donor_comp),
                         copy(state.tree.t_eids), copy(state.tree.tree_notes)) :
        nothing

    all_ivs = sort(vcat(state.ivs_init, state.ivs); by = iv -> iv.time)
    eff_alg = SellkeDiscrete(state.alg.dt, state.alg.hazard_mode, state.alg.within_step,
                             state.alg.dwell_rounding, state.alg.contact,
                             state.alg.initial_infected, all_ivs, state.alg.rebase_interval)

    return SellkeSolution(ts_out, us_out, state.prob, eff_alg, state.st.retcode,
                          species_names, ledger, state.st.n_events, state.st.rebase_count,
                          min_margin, sev_dict, final_Λ, state.noise, state.report,
                          tree_out, nothing, state.obs_mode)
end
