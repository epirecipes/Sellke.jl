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
  entries/pulses, or reinfection/multi-visit keys)
- `has_donor::Bool`: donor case ID / compartment available
- `has_origin::Bool`: origin classification (`:founder`, `:transmission`, `:import`, `:pulse`, `:unknown`)
- `has_compartment::Bool`: entry compartment recorded
- `has_reinfection::Bool`: whether effective model dynamics allow a directed return cycle from
  the post-driven subsystem back to a driven compartment (or multi-visit entity IDs occurred)
- `has_exact_horizon::Bool`: whether `horizon_time` is certified by `ReturnCode.Success` and
  an exact attained horizon (never certified when `t_end == Inf` with partial `saveat`)
- `horizon_time::Float64`: observation horizon used to interpret ongoing (`recovery_time == Inf`) episodes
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
             sol.alg.contact isa MultiLayer))
end

# Collect the union of active reactions across initial and all scheduled intervention epochs (E07)
function _episode_effective_epochs(sol::SellkeSolution)::Tuple{Set{Int}, Vector{CompilationReport}}
    rep0 = sol.report
    eff_rxs = Set{Int}(rep0.active_reactions)
    epoch_reps = CompilationReport[rep0]
    ivs = _solution_interventions(sol)
    isempty(ivs) && return (eff_rxs, epoch_reps)

    ad = rep0.structural.adapted
    t_end = sol.prob.tspan[2]
    cur_pvals = copy(rep0.param_values)
    touched = Set{Symbol}()
    for iv in ivs
        (isfinite(t_end) && iv.time > t_end) && continue
        isempty(iv.updates) && continue
        changed = false
        for (psym, pval) in iv.updates
            p_idx = findfirst(==(psym), ad.parameter_names)
            p_idx === nothing && continue
            cur_pvals[ad.parameters[p_idx]] = pval
            push!(touched, psym)
            changed = true
        end
        if changed
            iv_rep = _get_cached_iv_epoch_report(rep0, cur_pvals, touched)
            union!(eff_rxs, iv_rep.active_reactions)
            push!(epoch_reps, iv_rep)
        end
    end
    return (eff_rxs, epoch_reps)
end

# Directed-reachability cycle detection + actual entity/visit inspection (E07, E11)
function _episode_model_has_reinfection(sol::SellkeSolution, eff_rxs::Set{Int})::Bool
    tree = sol.transmission_tree
    is_struct = _episode_is_structured_nodes(sol)
    if tree !== nothing && !isempty(tree.entity_ids)
        seen_eids = Set{UInt64}()
        seen_nodes = is_struct ? Set{UInt64}() : nothing
        for eid in tree.entity_ids
            eid in seen_eids && return true
            push!(seen_eids, eid)
            cls = Int(eid >> 48)
            if is_struct
                # Structured solvers encode multi-visit keys as (visit << 48) | node_id
                cls > 0 && return true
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

    # Build directed species transition graph over effective active reactions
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

function _episode_model_has_pulses(sol::SellkeSolution)::Bool
    tree = sol.transmission_tree
    if tree !== nothing
        for eid in tree.entity_ids
            Int(eid >> 48) == 30000 && return true
        end
    end
    for iv in _solution_interventions(sol)
        !isempty(iv.state_pulses) && return true
    end
    return false
end

# Check if every active driven class genuinely uses :per_agent rather than :lazy_ord (E07)
function _episode_wellmixed_uses_per_agent(sol::SellkeSolution, epoch_reps::Vector{CompilationReport})::Bool
    sol.prob.equivalence === :labelled && return true
    rep0 = sol.report
    plan = _get_cached_driven_plan(rep0, sol.prob.exit_grouping)
    isempty(plan.active_driven) && return true
    sus_dists, inf_dists = _get_cached_het_dists(rep0)
    kernels = _get_cached_infectivity_kernels(rep0)
    thresh_map = _compile_driven_thresholds(rep0)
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
    return true
end

function _episode_has_stable_entity_id(sol::SellkeSolution, eff_rxs::Set{Int},
                                       epoch_reps::Vector{CompilationReport},
                                       has_reinfection::Bool)::Bool
    sol.transmission_tree === nothing && return false
    isempty(sol.transmission_tree.entity_ids) && return false
    has_entries = _episode_model_has_entries(sol, eff_rxs)
    has_pulses = _episode_model_has_pulses(sol)
    # Also check for dynamic post-t0 recruitment into driven pools (class_idx + 10000)
    has_dynamic_pool_entry = any(eid -> 10000 <= Int(eid >> 48) < 20000, sol.transmission_tree.entity_ids)
    # Any dynamic entry, pulse, recruitment, or reinfection/multi-visit breaks 1:1 person identity
    (has_entries || has_pulses || has_reinfection || has_dynamic_pool_entry) && return false
    if sol.alg isa SellkeDiscrete && sol.alg.contact isa Households
        return false
    end
    if _episode_is_structured_nodes(sol)
        return true
    end
    return _episode_wellmixed_uses_per_agent(sol, epoch_reps)
end

function _episode_horizon_time(sol::SellkeSolution)::Tuple{Float64, Bool}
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

    if sol.retcode == SciMLBase.ReturnCode.Success
        if isfinite(t_end)
            # Do not extend a finite horizon using later timestamps (E03)
            return (t_end, true)
        elseif sol.observation_mode === :full_events
            return (max(t_saved_end, max_tree_t, max_ev_t), true)
        else
            # t_end == Inf with partial saveat/prefix: true stopping horizon is not certified (E03)
            return (max(t_saved_end, max_tree_t, max_ev_t), false)
        end
    else
        return (max(t_saved_end, max_tree_t, max_ev_t), false)
    end
end

function _episode_has_unrecorded_founders(sol::SellkeSolution)::Bool
    tr = sol.transmission_tree
    tr === nothing && return false
    !isempty(tr.node_ids) && return false
    sc = sol.report.structural
    u0 = sol.prob.u0
    driven_set = Set(sc.driven)
    for r_idx in eachindex(sc.adapted.reactions)
        src = sc.reaction_sources[r_idx]
        dst = sc.reaction_dests[r_idx]
        if src !== nothing && (src in driven_set)
            for (cat_sp, _) in sc.adapted.reactions[r_idx].catalysts
                if !(cat_sp in driven_set) && u0[cat_sp] > 0
                    return true
                end
            end
            if dst !== nothing && dst != src && !(dst in driven_set) && u0[dst] > 0
                return true
            end
        end
    end
    return false
end

"""
    episode_capabilities(sol::SellkeSolution) -> EpisodeCapabilities

Inspect `sol` and report truthfully whether individual episodes can be extracted via
`each_episode(sol)`, what identity/origin/horizon guarantees apply, and why any
capability is absent or caveated.
"""
function episode_capabilities(sol::SellkeSolution)::EpisodeCapabilities
    eff_rxs, epoch_reps = _episode_effective_epochs(sol)
    unrecorded_founders = _episode_has_unrecorded_founders(sol)
    has_ep = (sol.transmission_tree !== nothing) && !unrecorded_founders
    src = has_ep ? :transmission_tree : :none
    has_reinf = _episode_model_has_reinfection(sol, eff_rxs)
    stable_eid = has_ep && _episode_has_stable_entity_id(sol, eff_rxs, epoch_reps, has_reinf)
    horizon_t, exact_h = _episode_horizon_time(sol)
    is_complete_save = (sol.retcode == SciMLBase.ReturnCode.Success) &&
                       (sol.observation_mode === :full_events)

    reasons = String[]
    if unrecorded_founders
        push!(reasons, "TransmissionTree recorded zero episodes despite positive initial occupancy in structurally infectious compartments; tree coverage is incomplete.")
    elseif !has_ep
        if sol.alg isa SellkeDiscrete && sol.alg.contact isa Households
            push!(reasons, "Households contact structure in SellkeDiscrete does not record a TransmissionTree; use aggregate compartment counts or a supported contact structure.")
        elseif sol.events !== nothing
            push!(reasons, "No TransmissionTree recorded (`save_transmission_tree = true` was not enabled or is unsupported for this model/algorithm). EventLedger(times, reaction_ids) records aggregate reactions only and cannot establish individual entry–exit links.")
        else
            push!(reasons, "No TransmissionTree recorded (`save_transmission_tree = true` was not enabled or is unsupported for this model/algorithm).")
        end
    end
    if sol.retcode != SciMLBase.ReturnCode.Success
        push!(reasons, "Simulation did not complete normally (retcode = $(sol.retcode)); episodes are censored at observed horizon_time = $horizon_t and require `allow_incomplete = true`.")
    end
    if !exact_h && sol.retcode == SciMLBase.ReturnCode.Success
        push!(reasons, "Infinite-horizon run with partial/subsampled saving (observation_mode = :$(sol.observation_mode)) does not certify the exact extinction horizon; observed horizon_time = $horizon_t is a lower bound.")
    end
    if sol.observation_mode !== :full_events
        push!(reasons, "Saved state trajectory uses partial/subsampled or prefix output (observation_mode = :$(sol.observation_mode)); episode records reflect horizon_time = $horizon_t.")
    end
    if has_ep && !stable_eid
        if _episode_is_structured_nodes(sol) && has_reinf
            push!(reasons, "Structured reinfection encodes visit-specific entity_ids `(visit << 48) | node_id` rather than 1:1 person identities; use `entity_id & 0x0000ffffffffffff` for the underlying node index.")
        else
            push!(reasons, "Entity IDs are within-realization solver keys rather than 1:1 cross-policy stable person identities (ordered Sellke thresholds, dynamic entries/pulses, or reinfection do not confer stable 1:1 identity across branches).")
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
    eff_rxs, _ = _episode_effective_epochs(sol)
    has_entries = _episode_model_has_entries(sol, eff_rxs)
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
