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
- `has_episodes::Bool`: whether `each_episode(sol)` has an individual-level backing source
- `source::Symbol`: `:transmission_tree` or `:none`
- `has_case_id::Bool`: per-realization unique episode ID available
- `has_stable_entity_id::Bool`: whether `entity_id` is a stable person/node identity across
  policy branches (always `false` under homogeneous `:lazy_ord` ordered thresholds)
- `has_donor::Bool`: donor case ID / compartment available
- `has_origin::Bool`: origin classification (`:founder`, `:transmission`, `:import`, `:pulse`, `:unknown`)
- `has_compartment::Bool`: entry compartment recorded
- `has_reinfection::Bool`: whether the model structure allows return to a driven compartment
  (so a single entity may produce multiple `EpisodeRecord`s with distinct `case_id`s)
- `has_exact_horizon::Bool`: whether `horizon_time` is certified by `ReturnCode.Success`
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
          ", retcode=", caps.retcode, ")")
end

"""
    EpisodeRecord

Immutable read-only record representing one infection/autonomous-subsystem episode
extracted from a `SellkeSolution` via `each_episode(sol)`.

Fields:
- `case_id::Int`: per-realization unique episode identifier (`TransmissionTree.node_ids`)
- `entity_id::Union{Nothing, UInt64}`: solver entity key when present (kept distinct from
  `case_id`; check `episode_capabilities(sol).has_stable_entity_id` before using across policies)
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

function _episode_model_has_reinfection(sol::SellkeSolution)::Bool
    tree = sol.transmission_tree
    if tree !== nothing && !isempty(tree.entity_ids)
        seen = Set{UInt64}()
        for eid in tree.entity_ids
            eid in seen && return true
            push!(seen, eid)
        end
    end
    rep = sol.report
    sc = rep.structural
    ad = sc.adapted
    driven_set = Set(sc.driven)
    isempty(driven_set) && return false
    for r in rep.active_reactions
        src = sc.reaction_sources[r]
        dst = sc.reaction_dests[r]
        if src !== nothing && dst !== nothing && !(src in driven_set) && (dst in driven_set)
            return true
        end
        # Also catch multi-product reactions returning to a driven species from an autonomous source
        if src !== nothing && !(src in driven_set)
            rx = ad.reactions[r]
            for (sp_idx, coeff) in rx.net
                if coeff > 0 && (sp_idx in driven_set)
                    return true
                end
            end
        end
    end
    return false
end

function _episode_model_has_entries(sol::SellkeSolution)::Bool
    rep = sol.report
    sc = rep.structural
    for r in rep.active_reactions
        if sc.reaction_sources[r] === nothing && sc.reaction_dests[r] !== nothing
            return true
        end
    end
    return false
end

function _episode_model_has_pulses(sol::SellkeSolution)::Bool
    for iv in _solution_interventions(sol)
        !isempty(iv.state_pulses) && return true
    end
    return false
end

function _episode_has_stable_entity_id(sol::SellkeSolution, has_reinfection::Bool)::Bool
    sol.transmission_tree === nothing && return false
    isempty(sol.transmission_tree.entity_ids) && return false
    has_entries = _episode_model_has_entries(sol)
    has_pulses = _episode_model_has_pulses(sol)
    if sol.alg isa SellkeDiscrete
        c = sol.alg.contact
        if c isa NetworkContact || c isa SpatialKernel || c isa MultiLayer
            return !has_entries && !has_pulses
        elseif c isa Households
            return false
        end
    elseif sol.alg isa SellkeNetwork
        return !has_entries && !has_pulses
    end
    # Well-mixed solvers: ordered Sellke thresholds (:lazy_ord) under :counts couple totals
    # without conferring a cross-policy stable person identity. Only explicit :labelled replay
    # without dynamic entry/pulse creation carries stable initial-cohort entity IDs.
    if sol.prob.equivalence === :labelled && !has_entries && !has_pulses && !has_reinfection
        return true
    end
    return false
end

function _episode_horizon_time(sol::SellkeSolution)::Tuple{Float64, Bool}
    t0, t_end = sol.prob.tspan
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
    t_saved_end = isempty(sol.t) ? t0 : sol.t[end]
    if sol.retcode == SciMLBase.ReturnCode.Success
        if isfinite(t_end)
            return (max(t_end, max_tree_t), true)
        else
            return (max(t_saved_end, max_tree_t), true)
        end
    else
        return (max(t_saved_end, max_tree_t), false)
    end
end

"""
    episode_capabilities(sol::SellkeSolution) -> EpisodeCapabilities

Inspect `sol` and report truthfully whether individual episodes can be extracted via
`each_episode(sol)`, what identity/origin/horizon guarantees apply, and why any
capability is absent or caveated.
"""
function episode_capabilities(sol::SellkeSolution)::EpisodeCapabilities
    has_ep = sol.transmission_tree !== nothing
    src = has_ep ? :transmission_tree : :none
    has_reinf = _episode_model_has_reinfection(sol)
    stable_eid = _episode_has_stable_entity_id(sol, has_reinf)
    horizon_t, exact_h = _episode_horizon_time(sol)
    is_complete_save = (sol.retcode == SciMLBase.ReturnCode.Success) &&
                       (sol.observation_mode === :full_events)

    reasons = String[]
    if !has_ep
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
    if sol.observation_mode !== :full_events
        push!(reasons, "Saved state trajectory uses partial/subsampled output (observation_mode = :$(sol.observation_mode)); episode records span the simulation horizon $horizon_t.")
    end
    if has_ep && !stable_eid
        push!(reasons, "Entity IDs are within-realization solver keys rather than cross-policy stable person identities; ordered Sellke thresholds couple counts without conferring stable identity across policy branches.")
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
                                  is_structured_nodes::Bool,
                                  has_entries::Bool,
                                  has_t0_pulse::Bool)::Symbol
    inf > 0 && return :transmission
    cls = eid === nothing ? -1 : Int(eid >> 48)
    cls == 20000 && return :import
    cls == 30000 && return :pulse
    if is_structured_nodes
        if t_ent == t0
            return (has_entries || has_t0_pulse) ? :unknown : :founder
        else
            return has_entries ? :import : :unknown
        end
    end
    if cls == 0 && t_ent == t0
        return :founder
    end
    if eid === nothing && t_ent == t0 && !has_entries && !has_t0_pulse
        return :founder
    end
    # Pruned driven founder at t0 (no external pulse at t0)
    if 1 <= cls < 10000 && t_ent == t0 && !has_t0_pulse
        return :founder
    end
    return :unknown
end

"""
    each_episode(sol::SellkeSolution; allow_incomplete::Bool = false) -> Vector{EpisodeRecord}

Extract read-only `EpisodeRecord`s from `sol` when backed by a recorded
`TransmissionTree`.

Contracts (ADR-011 / S1):
- Throws `ArgumentError` if `sol.transmission_tree === nothing` (including when an
  anonymous `EventLedger(times, reaction_ids)` is present — never pairs anonymous exits
  to earlier entries).
- Throws `ArgumentError` if `sol.retcode != SciMLBase.ReturnCode.Success` unless
  `allow_incomplete = true`, in which case ongoing episodes are right-censored at
  `episode_capabilities(sol).horizon_time`.
- Interprets `TransmissionTree.recovery_time == Inf` (or `> horizon_time`) as
  right-censored at `horizon_time`.
- Preserves `:unknown` origin whenever `infector == 0` cannot be disambiguated.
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
    is_structured_nodes = (sol.alg isa SellkeNetwork) ||
                          (sol.alg isa SellkeDiscrete &&
                           (sol.alg.contact isa NetworkContact ||
                            sol.alg.contact isa SpatialKernel ||
                            sol.alg.contact isa MultiLayer))
    has_entries = _episode_model_has_entries(sol)
    has_t0_pulse = any(iv -> !isempty(iv.state_pulses) && iv.time <= t0, _solution_interventions(sol))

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
        origin = _classify_episode_origin(inf, t_ent, t0, eid,
                                          is_structured_nodes, has_entries, has_t0_pulse)

        out[i] = EpisodeRecord(cid, eid, t_ent, exit_t, censored, censor_t,
                               origin, comp, donor_id, dcomp)
    end
    return out
end
