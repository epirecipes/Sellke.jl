# ===========================================================================
# Read-Only Episode Extraction & Capability Reporting (ADR-011 / S1)
# ===========================================================================
#
# Thin, truthful read-only adapter over `SellkeSolution` exposing per-episode
# entry/exit/censoring/donor metadata when backed by a validated
# `TransmissionTree`, and refusing to fabricate individual links from anonymous
# `EventLedger(times, reaction_ids)` reaction streams.

"""
    EpisodeCapabilities

Read-only diagnostic report returned by `episode_capabilities(sol::SellkeSolution)`
describing whether individual episodes can be extracted truthfully from `sol`,
what provenance/identity guarantees hold, and why any capability is unavailable.

Fields:
- `has_episodes::Bool`: whether `each_episode(sol)` has a validated individual-level backing source
- `source::Symbol`: `:transmission_tree` or `:none`
- `has_case_id::Bool`: per-realization unique episode ID available
- `has_stable_entity_id::Bool`: whether `entity_id` is a 1:1 stable person/node identity across
  policy branches (always `false` under homogeneous `:lazy_ord` ordered thresholds, dynamic
  entries/pulses, dynamic recruitment into driven pools, or reinfection/multi-visit keys)
- `has_donor::Bool`: donor case ID / compartment available
- `has_origin::Bool`: origin classification (`:founder`, `:transmission`, `:import`, `:pulse`, `:unknown`)
- `has_compartment::Bool`: entry compartment recorded
- `has_reinfection::Bool`: whether realized nonzero dynamics over attained epochs allow a directed
  return cycle from the post-driven subsystem back to a driven compartment (or multi-visit entity IDs occurred)
- `has_exact_horizon::Bool`: whether `horizon_time` is certified by `ReturnCode.Success` and
  an exact attained simulation horizon (distinguished from absorbing-state padded `saveat` endpoints)
- `horizon_time::Float64`: attained observation horizon used to interpret ongoing (`recovery_time == Inf`) episodes
- `retcode::SciMLBase.ReturnCode.T`: solution return code
- `is_complete_save::Bool`: `retcode == ReturnCode.Success && observation_mode === :full_events`
- `reasons::Vector{String}`: human-readable diagnostics for any missing or caveated capability
"""
struct EpisodeCapabilities
    has_episodes::Bool
    source::Symbol
    has_case_id::Bool
    has_stable_entity_id::Bool
    has_donor::Bool
    has_origin::Bool
    has_compartment::Bool
    has_reinfection::Bool
    has_exact_horizon::Bool
    horizon_time::Float64
    retcode::SciMLBase.ReturnCode.T
    is_complete_save::Bool
    reasons::Vector{String}
end

function Base.show(io::IO, caps::EpisodeCapabilities)
    print(io, "EpisodeCapabilities(has_episodes=", caps.has_episodes,
          ", source=:", caps.source,
          ", stable_entity_id=", caps.has_stable_entity_id,
          ", reinfection=", caps.has_reinfection,
          ", horizon=", caps.horizon_time,
          ", exact_horizon=", caps.has_exact_horizon,
          ", retcode=", caps.retcode, ")")
end

"""
    EpisodeRecord

Immutable read-only record representing one infection/autonomous-subsystem episode
extracted from a `SellkeSolution` via `each_episode(sol)`.

Fields:
- `case_id::Int`: per-realization unique episode identifier (`TransmissionTree.node_ids`)
- `entity_id::Union{Nothing, UInt64}`: solver entity/visit key when present (kept distinct from
  `case_id`; check `episode_capabilities(sol).has_stable_entity_id` before using as a 1:1
  cross-policy person identity)
- `entry_time::Float64`: time of entry into the infectious/autonomous subsystem (never
  implicitly treated as symptom onset)
- `exit_time::Union{Nothing, Float64}`: observed exit time when `<= horizon_time`, else `nothing`
- `censored::Bool`: `true` if the episode had not exited by `horizon_time`
- `censor_time::Float64`: `exit_time === nothing ? horizon_time : exit_time`
- `origin::Symbol`: `:founder`, `:transmission`, `:import`, `:pulse`, or `:unknown`
- `compartment::Symbol`: initial autonomous compartment entered
- `donor_case_id::Union{Nothing, Int}`: parent `case_id` when known (`nothing` for founders/imports/unknown)
- `donor_compartment::Union{Nothing, Symbol}`: infectious compartment of donor when known
"""
struct EpisodeRecord
    case_id::Int
    entity_id::Union{Nothing, UInt64}
    entry_time::Float64
    exit_time::Union{Nothing, Float64}
    censored::Bool
    censor_time::Float64
    origin::Symbol
    compartment::Symbol
    donor_case_id::Union{Nothing, Int}
    donor_compartment::Union{Nothing, Symbol}
end

function Base.show(io::IO, ep::EpisodeRecord)
    exit_str = ep.censored ? "censored@$(ep.censor_time)" : string(ep.exit_time)
    print(io, "EpisodeRecord(case_id=", ep.case_id,
          ", origin=:", ep.origin,
          ", compartment=:", ep.compartment,
          ", entry=", ep.entry_time,
          ", exit=", exit_str,
          ", donor=", ep.donor_case_id, ")")
end

function _episode_is_structured_nodes(sol::SellkeSolution)::Bool
    return (sol.alg isa SellkeNetwork) ||
           (sol.alg isa SellkeDiscrete &&
            (sol.alg.contact isa NetworkContact ||
             sol.alg.contact isa SpatialKernel ||
             sol.alg.contact isa MultiLayer ||
             sol.alg.contact isa Households))
end

# Compute attained stopping horizon separately from padded/truncated saveat grids (E03 / F07)
function _episode_horizon_time(sol::SellkeSolution)::Tuple{Float64, Bool, Bool}
    t0, t_end = sol.prob.tspan
    t_saved_end = isempty(sol.t) ? t0 : sol.t[end]
    max_ev_t = (sol.events !== nothing && !isempty(sol.events.times)) ? maximum(sol.events.times) : t0
    max_tree_t = t0
    if sol.transmission_tree !== nothing
        tr = sol.transmission_tree
        for ti in tr.infection_time
            isfinite(ti) && ti > max_tree_t && (max_tree_t = ti)
        end
        for trc in tr.recovery_time
            isfinite(trc) && trc > max_tree_t && (max_tree_t = trc)
        end
    end

    # When the solver persisted its explicit attained simulation time (F07), use it directly!
    if isfinite(sol.attained_time)
        att = sol.attained_time
        padded_extrap = t_saved_end > att
        if sol.retcode == SciMLBase.ReturnCode.Success
            if isfinite(t_end)
                return (min(t_end, att), true, padded_extrap)
            else
                return (att, true, padded_extrap)
            end
        else
            return (att, false, padded_extrap)
        end
    end

    # Fallback for solvers that do not persist `attained_time`
    if sol.retcode == SciMLBase.ReturnCode.Success
        if isfinite(t_end)
            return (t_end, true, false)
        elseif sol.observation_mode === :full_events
            return (max(t_saved_end, max_tree_t, max_ev_t), true, false)
        else
            return (max(t_saved_end, max_tree_t, max_ev_t), false, false)
        end
    else
        return (max(t_saved_end, max_tree_t, max_ev_t), false, false)
    end
end

# Map nominal intervention timestamp to the solver's effective boundary time (G15).
function _episode_effective_iv_time(sol::SellkeSolution, iv_t::Float64,
                                    t0::Float64, t_end::Float64)::Float64
    if !(sol.alg isa SellkeDiscrete)
        return iv_t
    end
    dt = sol.alg.dt
    horizon = isfinite(t_end) ? max(0.0, t_end - t0) : dt
    tol_t0 = _discrete_time_tol(abs(t0), dt, horizon)
    iv_t <= t0 + tol_t0 && return t0
    step_range = _build_discrete_step_range(t0, dt, t_end)
    if step_range !== nothing
        # Find first discrete step boundary t_b >= iv_t - tol
        k_est = max(1, ceil(Int, (iv_t - t0) / dt))
        k = min(k_est, length(step_range))
        while k > 1
            t_prev = _discrete_step_time(step_range, t0, dt, k - 1, t_end)
            tol_p = _discrete_time_tol(max(abs(t_prev), abs(t0)), dt, horizon)
            if iv_t <= t_prev + tol_p
                k -= 1
            else
                break
            end
        end
        t_b = _discrete_step_time(step_range, t0, dt, k, t_end)
        tol_b = _discrete_time_tol(max(abs(t_b), abs(t0)), dt, horizon)
        if iv_t > t_b + tol_b
            t_b = _discrete_step_time(step_range, t0, dt, k + 1, t_end)
        end
        return isfinite(t_end) ? min(t_b, t_end) : t_b
    end
    k = max(1, ceil(Int, (iv_t - t0) / dt))
    t_b = t0 + Float64(k) * dt
    tol_b = _discrete_time_tol(max(abs(t_b), abs(t0)), dt, horizon)
    if k > 1 && iv_t <= (t0 + Float64(k - 1) * dt) + tol_b
        t_b = t0 + Float64(k - 1) * dt
    end
    return isfinite(t_end) ? min(t_b, t_end) : t_b
end

# Evaluate realized NONZERO active reactions over attained epochs (keep_params = ∅) so
# zero-valued intervention updates (ω -> 0, η -> 0), overwritten same-boundary updates,
# and future unattained post-MaxIters / post-horizon discrete boundary interventions do NOT
# fabricate reinfection or entry capabilities (E07 / F06 / G15).
# Separately return the compiled initial report (with keep_params = touched) for pool-mode check (F04).
function _episode_effective_epochs(sol::SellkeSolution, horizon_t::Float64)
    rep0 = sol.report
    ad = rep0.structural.adapted
    ivs = _solution_interventions(sol)
    t0, t_end = sol.prob.tspan

    # 1. Realized nonzero reactions at t0 (applying any pre-t0 updates) with EMPTY keep_params
    empty_keep = Set{Symbol}()
    cur_pvals = copy(rep0.param_values)
    pre_changed = false
    for iv in ivs
        iv.time < t0 || continue
        for (psym, pval) in iv.updates
            p_idx = findfirst(==(psym), ad.parameter_names)
            p_idx === nothing && continue
            cur_pvals[ad.parameters[p_idx]] = pval
            pre_changed = true
        end
    end

    # Collect compiled-plan touched params across all scheduled interventions within (-Inf, t_end]
    all_touched = Set{Symbol}()
    for iv in ivs
        iv.time <= t_end || continue
        for (psym, _) in iv.updates
            push!(all_touched, psym)
        end
    end
    compiled_init_rep = isempty(all_touched) ? rep0 :
        _get_cached_iv_epoch_report(rep0, cur_pvals, all_touched)

    # Group t0 <= iv.time <= t_end updates by effective discrete/continuous boundary time (G15)
    dt_tol = sol.alg isa SellkeDiscrete ?
        _discrete_time_tol(max(abs(horizon_t), abs(t0)), sol.alg.dt, isfinite(t_end) ? max(0.0, t_end - t0) : sol.alg.dt) :
        1e-12 * max(1.0, abs(t0), isfinite(horizon_t) ? abs(horizon_t) : 1.0)

    boundary_times = Float64[]
    boundary_batches = Vector{Vector{Pair{Symbol, Float64}}}()
    for iv in ivs
        iv.time < t0 && continue
        iv.time > t_end && continue
        isempty(iv.updates) && continue
        t_eff = _episode_effective_iv_time(sol, iv.time, t0, t_end)
        if !isempty(boundary_times) && abs(t_eff - boundary_times[end]) <= dt_tol
            append!(boundary_batches[end], iv.updates)
        else
            push!(boundary_times, t_eff)
            push!(boundary_batches, copy(iv.updates))
        end
    end

    # Apply any effective t0 batch before classifying initial governing epoch
    start_batch = 1
    if !isempty(boundary_times) && abs(boundary_times[1] - t0) <= dt_tol
        for (psym, pval) in boundary_batches[1]
            p_idx = findfirst(==(psym), ad.parameter_names)
            p_idx === nothing && continue
            cur_pvals[ad.parameters[p_idx]] = pval
            pre_changed = true
        end
        start_batch = 2
    end

    rep_t0_realized = pre_changed ?
        classify_params(rep0.structural, cur_pvals; equivalence = rep0.equivalence,
                        allow_shed_species = rep0.allow_shed_species, keep_params = empty_keep) :
        classify_params(rep0.structural, rep0.param_values; equivalence = rep0.equivalence,
                        allow_shed_species = rep0.allow_shed_species, keep_params = empty_keep)
    eff_rxs = Set{Int}(rep_t0_realized.active_reactions)
    realized_reps = CompilationReport[rep_t0_realized]

    # Walk subsequent attained effective boundaries (strictly before horizon_t when horizon_t > t0)
    for b in start_batch:length(boundary_times)
        t_eff = boundary_times[b]
        if isfinite(horizon_t)
            if horizon_t > t0
                t_eff >= horizon_t - dt_tol && continue
            else
                t_eff > horizon_t + dt_tol && continue
            end
        end
        changed = false
        for (psym, pval) in boundary_batches[b]
            p_idx = findfirst(==(psym), ad.parameter_names)
            p_idx === nothing && continue
            if cur_pvals[ad.parameters[p_idx]] != pval
                cur_pvals[ad.parameters[p_idx]] = pval
                changed = true
            end
        end
        if changed
            ep_rep = classify_params(rep0.structural, cur_pvals; equivalence = rep0.equivalence,
                                     allow_shed_species = rep0.allow_shed_species, keep_params = empty_keep)
            union!(eff_rxs, ep_rep.active_reactions)
            push!(realized_reps, ep_rep)
        end
    end

    return (eff_rxs = eff_rxs, realized_reps = realized_reps, compiled_init_rep = compiled_init_rep)
end

# Directed-reachability cycle detection over realized active reactions + actual repeated node/entity inspection (E07, E11, F06, G14)
function _episode_model_has_reinfection(sol::SellkeSolution, eff_rxs::Set{Int})::Bool
    tree = sol.transmission_tree
    is_struct = _episode_is_structured_nodes(sol)
    if tree !== nothing && !isempty(tree.entity_ids)
        seen_eids = Set{UInt64}()
        seen_nodes = is_struct ? Set{UInt64}() : nothing
        for eid in tree.entity_ids
            eid in seen_eids && return true
            push!(seen_eids, eid)
            if is_struct
                # G14: Detect actual reinfection via repeated underlying node ID (NOT cls > 1,
                # since one-way precursor J -> S increments reentry_count on first infection!)
                node_lo = eid & 0x0000_ffff_ffff_ffff
                node_lo in seen_nodes && return true
                push!(seen_nodes, node_lo)
            end
        end
    end

    rep = sol.report
    sc = rep.structural
    ad = sc.adapted
    n_sp = length(ad.species)
    driven_set = Set(sc.driven)
    isempty(driven_set) && return false

    adj = [Int[] for _ in 1:n_sp]
    for r in eff_rxs
        src = sc.reaction_sources[r]
        src === nothing && continue
        dst = sc.reaction_dests[r]
        if dst !== nothing && dst != src
            push!(adj[src], dst)
        end
        rx = ad.reactions[r]
        for (sp_idx, coeff) in rx.net
            if coeff > 0 && sp_idx != src
                push!(adj[src], sp_idx)
            end
        end
    end

    # BFS from driven species: only non-driven species reachable FROM driven species can
    # close a reinfection cycle (one-way precursors like J -> S are NOT reachable from S, E11)
    reach_non_driven = falses(n_sp)
    queue = Int[]
    for d_sp in driven_set
        for nxt in adj[d_sp]
            if !(nxt in driven_set) && !reach_non_driven[nxt]
                reach_non_driven[nxt] = true
                push!(queue, nxt)
            end
        end
    end
    head = 1
    while head <= length(queue)
        cur = queue[head]
        head += 1
        for nxt in adj[cur]
            if nxt in driven_set
                return true
            elseif !reach_non_driven[nxt]
                reach_non_driven[nxt] = true
                push!(queue, nxt)
            end
        end
    end
    return false
end

function _episode_model_has_entries(sol::SellkeSolution, eff_rxs::Set{Int})::Bool
    tree = sol.transmission_tree
    if tree !== nothing
        for eid in tree.entity_ids
            Int(eid >> 48) == 20000 && return true
        end
    end
    sc = sol.report.structural
    for r in eff_rxs
        if sc.reaction_sources[r] === nothing && sc.reaction_dests[r] !== nothing
            return true
        end
    end
    return false
end

function _episode_model_has_pulses(sol::SellkeSolution, horizon_t::Float64)::Bool
    tree = sol.transmission_tree
    if tree !== nothing
        for eid in tree.entity_ids
            Int(eid >> 48) == 30000 && return true
        end
    end
    for iv in _solution_interventions(sol)
        !isempty(iv.state_pulses) && (!isfinite(horizon_t) || iv.time <= horizon_t) && return true
    end
    return false
end

# Check if every active driven class genuinely ran in :per_agent (or :labelled) mode (E07 / F04)
function _episode_wellmixed_uses_per_agent(sol::SellkeSolution,
                                           compiled_init_rep::CompilationReport,
                                           realized_reps::Vector{CompilationReport})::Bool
    sol.prob.equivalence === :labelled && return true
    # Check both the effective compiled initialization report (including intervention-touched
    # parameters, F04) AND all attained realized epoch reports!
    reps_to_check = CompilationReport[compiled_init_rep]
    for r in realized_reps
        push!(reps_to_check, r)
    end
    any_active_driven = false
    for rep in reps_to_check
        (rep.level === :rtc || rep.level === :unsupported) && continue
        plan = _get_cached_driven_plan(rep, sol.prob.exit_grouping)
        isempty(plan.active_driven) && continue
        any_active_driven = true
        sus_dists, inf_dists = _get_cached_het_dists(rep)
        kernels = _get_cached_infectivity_kernels(rep)
        thresh_map = _compile_driven_thresholds(rep)
        for (c_idx, d_sp) in enumerate(plan.active_driven)
            gl_ids = plan.groups_by_class[c_idx]
            has_multi_grp = length(gl_ids) > 1
            has_sus = sus_dists[d_sp] !== nothing
            has_inf_or_k = (inf_dists[d_sp] !== nothing) || (kernels !== nothing && haskey(kernels, d_sp))
            has_thresh = any(gid -> length(plan.groups[gid].rx_idxs) == 1 &&
                                    haskey(thresh_map, plan.groups[gid].rx_idxs[1]), gl_ids)
            if !(has_multi_grp || has_sus || has_inf_or_k || has_thresh)
                return false
            end
        end
    end
    # Never grant stable identity via empty-plan shortcut if driven transmissions occurred
    if !any_active_driven && sol.transmission_tree !== nothing
        tr = sol.transmission_tree
        if any(>(0), tr.infector) || any(eid -> 1 <= Int(eid >> 48) < 10000, tr.entity_ids)
            return false
        end
    end
    return true
end

function _episode_has_stable_entity_id(sol::SellkeSolution, eff_rxs::Set{Int},
                                       compiled_init_rep::CompilationReport,
                                       realized_reps::Vector{CompilationReport},
                                       has_reinfection::Bool,
                                       horizon_t::Float64)::Bool
    sol.transmission_tree === nothing && return false
    isempty(sol.transmission_tree.entity_ids) && return false
    has_entries = _episode_model_has_entries(sol, eff_rxs)
    has_pulses = _episode_model_has_pulses(sol, horizon_t)
    has_dynamic_pool_entry = any(eid -> 10000 <= Int(eid >> 48) < 20000, sol.transmission_tree.entity_ids)
    (has_entries || has_pulses || has_reinfection || has_dynamic_pool_entry) && return false
    if _episode_is_structured_nodes(sol)
        # G14: If a structured node entered the susceptible pool dynamically (e.g., precursor J -> S),
        # its raw packed entity_id carries visit prefix > 1 rather than canonical founder/initial-S visit 0/1.
        any(eid -> Int(eid >> 48) > 1, sol.transmission_tree.entity_ids) && return false
        return true
    end
    return _episode_wellmixed_uses_per_agent(sol, compiled_init_rep, realized_reps)
end

# Consistent with _compute_infectious_subsystem via shared _structural_infectious_seed_species (E08 / F03)
function _episode_has_unrecorded_founders(sol::SellkeSolution)::Bool
    tr = sol.transmission_tree
    tr === nothing && return false
    !isempty(tr.node_ids) && return false
    sc = sol.report.structural
    u0 = sol.prob.u0
    seeds = _structural_infectious_seed_species(sc, sc.autonomous)
    return any(sp -> u0[sp] > 0, seeds)
end

"""
    episode_capabilities(sol::SellkeSolution) -> EpisodeCapabilities

Inspect `sol` and report truthfully whether individual episodes can be extracted via
`each_episode(sol)`, what identity/origin/horizon guarantees apply, and why any
capability is absent or caveated.
"""
function episode_capabilities(sol::SellkeSolution)::EpisodeCapabilities
    horizon_t, exact_h, padded_extrap = _episode_horizon_time(sol)
    ep_info = _episode_effective_epochs(sol, horizon_t)
    eff_rxs = ep_info.eff_rxs
    unrecorded_founders = _episode_has_unrecorded_founders(sol)
    has_ep = (sol.transmission_tree !== nothing) && !unrecorded_founders
    src = has_ep ? :transmission_tree : :none
    has_reinf = _episode_model_has_reinfection(sol, eff_rxs)
    stable_eid = has_ep && _episode_has_stable_entity_id(sol, eff_rxs,
                                                         ep_info.compiled_init_rep,
                                                         ep_info.realized_reps,
                                                         has_reinf, horizon_t)
    is_complete_save = (sol.retcode == SciMLBase.ReturnCode.Success) &&
                       (sol.observation_mode === :full_events)

    reasons = String[]
    if unrecorded_founders
        push!(reasons, "TransmissionTree recorded zero episodes despite positive initial occupancy in structurally infectious compartments; tree coverage is incomplete.")
    elseif !has_ep
        if sol.alg isa SellkeNetwork && sol.alg.contact isa Households
            push!(reasons, "Households contact structure in SellkeNetwork does not record a TransmissionTree; use aggregate compartment counts or SellkeDiscrete(contact = Households(...); save_transmission_tree = true).")
        elseif sol.alg isa SellkeDiscrete && sol.alg.contact isa Households
            push!(reasons, "No TransmissionTree recorded for Households in SellkeDiscrete (`save_transmission_tree = true` was not enabled).")
        elseif sol.events !== nothing
            push!(reasons, "No TransmissionTree recorded (`save_transmission_tree = true` was not enabled or is unsupported for this model/algorithm). EventLedger(times, reaction_ids) records aggregate reactions only and cannot establish individual entry–exit links.")
        else
            push!(reasons, "No TransmissionTree recorded (`save_transmission_tree = true` was not enabled or is unsupported for this model/algorithm).")
        end
    end
    if sol.retcode != SciMLBase.ReturnCode.Success
        push!(reasons, "Simulation did not complete normally (retcode = $(sol.retcode)); episodes are censored at attained horizon_time = $horizon_t and require `allow_incomplete = true`.")
    end
    if !exact_h && sol.retcode == SciMLBase.ReturnCode.Success
        push!(reasons, "Infinite-horizon run with partial/subsampled saving (observation_mode = :$(sol.observation_mode)) does not certify the exact extinction horizon; observed horizon_time = $horizon_t is a lower bound.")
    end
    if padded_extrap
        push!(reasons, "Saved trajectory extends past attained stopping time $horizon_t to $(sol.t[end]) via absorbing-state extrapolation; episodes are censored at attained horizon_time = $horizon_t.")
    end
    if sol.observation_mode !== :full_events
        push!(reasons, "Saved state trajectory uses partial/subsampled or prefix output (observation_mode = :$(sol.observation_mode)); episode records reflect attained horizon_time = $horizon_t.")
    end
    if has_ep && !stable_eid
        if _episode_is_structured_nodes(sol) && has_reinf
            push!(reasons, "Structured reinfection encodes visit-specific entity_ids `(visit << 48) | node_id` rather than 1:1 person identities; use `entity_id & 0x0000ffffffffffff` for the underlying node index.")
        else
            push!(reasons, "Entity IDs are within-realization solver keys rather than 1:1 cross-policy stable person identities (ordered Sellke thresholds, dynamic entries/pulses, recruitment, or reinfection do not confer stable 1:1 identity across branches).")
        end
    end
    if has_reinf
        push!(reasons, "Model allows reinfection or return to a driven compartment; a single entity may produce multiple EpisodeRecords with distinct case_id values.")
    end

    return EpisodeCapabilities(
        has_ep, src, has_ep, stable_eid, has_ep, has_ep, has_ep,
        has_reinf, exact_h, horizon_t, sol.retcode, is_complete_save, reasons
    )
end

function _classify_episode_origin(inf::Int, t_ent::Float64, t0::Float64,
                                  eid::Union{Nothing, UInt64},
                                  comp::Symbol,
                                  is_structured_nodes::Bool,
                                  has_entries::Bool,
                                  has_t0_transfer_to_comp::Bool,
                                  has_t0_any_pulse::Bool)::Symbol
    inf > 0 && return :transmission
    cls = eid === nothing ? -1 : Int(eid >> 48)
    cls == 20000 && return :import
    cls == 30000 && return :pulse
    if is_structured_nodes
        if t_ent == t0
            return (has_entries || has_t0_any_pulse) ? :unknown : :founder
        else
            return has_entries ? :import : :unknown
        end
    end
    # E10: A t0 transfer pulse into `comp` reuses class-0 occupant keys and cannot be
    # distinguished from original founders without per-node provenance -> :unknown.
    if t_ent == t0 && has_t0_transfer_to_comp
        return :unknown
    end
    if cls == 0 && t_ent == t0
        return :founder
    end
    if eid === nothing && t_ent == t0 && !has_entries && !has_t0_any_pulse
        return :founder
    end
    if 1 <= cls < 10000 && t_ent == t0 && !has_t0_any_pulse
        return :founder
    end
    return :unknown
end

"""
    each_episode(sol::SellkeSolution; allow_incomplete::Bool = false) -> Vector{EpisodeRecord}

Extract read-only `EpisodeRecord`s from `sol` when backed by a validated
`TransmissionTree`.

Contracts (ADR-011 / S1):
- Throws `ArgumentError` if `episode_capabilities(sol).has_episodes == false` (including
  when an anonymous `EventLedger(times, reaction_ids)` is present — never pairs anonymous
  exits to earlier entries).
- Throws `ArgumentError` if `sol.retcode != SciMLBase.ReturnCode.Success` unless
  `allow_incomplete = true`, in which case ongoing episodes are right-censored at
  `episode_capabilities(sol).horizon_time`.
- Interprets `TransmissionTree.recovery_time == Inf` (or `> horizon_time`) as
  right-censored at `horizon_time`.
- Preserves `:unknown` origin whenever `infector == 0` cannot be disambiguated
  (including `t == t0` transfer pulses).
- Never infers symptom onset from `entry_time` and never mutates `sol`.
"""
function each_episode(sol::SellkeSolution; allow_incomplete::Bool = false)::Vector{EpisodeRecord}
    caps = episode_capabilities(sol)
    if !caps.has_episodes
        msg = isempty(caps.reasons) ?
            "each_episode requires a TransmissionTree (`save_transmission_tree = true`)." :
            join(caps.reasons, " ")
        throw(ArgumentError(msg))
    end
    if sol.retcode != SciMLBase.ReturnCode.Success && !allow_incomplete
        throw(ArgumentError("each_episode refuses incomplete simulation (retcode = $(sol.retcode)); pass `allow_incomplete = true` to extract episodes right-censored at horizon_time = $(caps.horizon_time)."))
    end

    tr = sol.transmission_tree::TransmissionTree
    n = length(tr.node_ids)
    t0 = sol.prob.tspan[1]
    horizon_t = caps.horizon_time
    is_structured_nodes = _episode_is_structured_nodes(sol)
    ep_info = _episode_effective_epochs(sol, horizon_t)
    has_entries = _episode_model_has_entries(sol, ep_info.eff_rxs)
    ivs = _solution_interventions(sol)
    has_t0_any_pulse = any(iv -> !isempty(iv.state_pulses) && iv.time <= t0, ivs)
    t0_transfer_dests = Set{Symbol}()
    for iv in ivs
        iv.time <= t0 || continue
        for sp in iv.state_pulses
            if sp.kind === :transfer
                push!(t0_transfer_dests, sp.dest)
            end
        end
    end

    has_eids = length(tr.entity_ids) == n
    out = Vector{EpisodeRecord}(undef, n)
    @inbounds for i in 1:n
        cid = tr.node_ids[i]
        inf = tr.infector[i]
        t_ent = tr.infection_time[i]
        t_rec = tr.recovery_time[i]
        comp = tr.compartment[i]
        dcomp = tr.donor_compartment[i]
        eid = has_eids ? tr.entity_ids[i] : nothing

        censored = !isfinite(t_rec) || (t_rec > horizon_t)
        exit_t = censored ? nothing : t_rec
        censor_t = censored ? horizon_t : t_rec
        donor_id = inf > 0 ? inf : nothing
        origin = _classify_episode_origin(inf, t_ent, t0, eid, comp,
                                          is_structured_nodes, has_entries,
                                          comp in t0_transfer_dests, has_t0_any_pulse)

        out[i] = EpisodeRecord(cid, eid, t_ent, exit_t, censored, censor_t,
                               origin, comp, donor_id, dcomp)
    end
    return out
end
