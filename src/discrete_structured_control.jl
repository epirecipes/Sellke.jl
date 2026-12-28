# ===========================================================================
# S5: Structured Discrete Contact Interventions, Capability Matrix & Helpers
#     (ADR-012)
# ===========================================================================

# ---------------------------------------------------------------------------
# Internal helpers (placed above public docstrings)
# ---------------------------------------------------------------------------

mutable struct _NetEvSeqBox
    ev_seq::Int
end

function _validate_contact_intervention_values(civ)
    isfinite(civ.time) ||
        throw(ArgumentError("ContactIntervention time must be finite; got $(civ.time)."))
    if civ.edge_scale !== nothing
        (isfinite(civ.edge_scale) && civ.edge_scale >= 0.0) ||
            throw(ArgumentError("ContactIntervention edge_scale must be finite >= 0; got $(civ.edge_scale)."))
    end
    if civ.β_global !== nothing
        (isfinite(civ.β_global) && civ.β_global >= 0.0) ||
            throw(ArgumentError("ContactIntervention β_global must be finite >= 0; got $(civ.β_global)."))
    end
    if civ.β_local !== nothing
        (isfinite(civ.β_local) && civ.β_local >= 0.0) ||
            throw(ArgumentError("ContactIntervention β_local must be finite >= 0; got $(civ.β_local)."))
    end
    if civ.layer_scales !== nothing
        (!isempty(civ.layer_scales) && all(x -> isfinite(x) && x >= 0.0, civ.layer_scales)) ||
            throw(ArgumentError("ContactIntervention layer_scales must be a non-empty vector of finite nonnegative values."))
    end
    return nothing
end

function _validate_contact_intervention_fields(c::AbstractContactStructure,
                                               civs::AbstractVector)
    isempty(civs) && return nothing
    for civ in civs
        _validate_contact_intervention_values(civ)
    end
    if c isa WellMixed
        throw(ArgumentError("`contact_interventions` are not supported on `WellMixed()` in `SellkeDiscrete`; use parameter `interventions` (`ScheduledIntervention` / `@interventions`) instead."))
    elseif c isa NetworkContact || c isa SpatialKernel
        for civ in civs
            (civ.β_global === nothing && civ.β_local === nothing && civ.layer_scales === nothing) ||
                throw(ArgumentError("`ContactIntervention` on `$(typeof(c))` only supports `edge_scale` (got β_global=$(civ.β_global), β_local=$(civ.β_local), layer_scales=$(civ.layer_scales))."))
        end
    elseif c isa Households
        for civ in civs
            (civ.edge_scale === nothing && civ.layer_scales === nothing) ||
                throw(ArgumentError("`ContactIntervention` on `Households` only supports `β_global` and `β_local` (got edge_scale=$(civ.edge_scale), layer_scales=$(civ.layer_scales))."))
        end
    elseif c isa MultiLayer
        n_layers = length(c.layers)
        for civ in civs
            (civ.edge_scale === nothing && civ.β_local === nothing) ||
                throw(ArgumentError("`ContactIntervention` on `MultiLayer` only supports `β_global` and `layer_scales` (got edge_scale=$(civ.edge_scale), β_local=$(civ.β_local))."))
            if civ.layer_scales !== nothing && length(civ.layer_scales) != n_layers
                throw(ArgumentError("`ContactIntervention.layer_scales` length $(length(civ.layer_scales)) must equal number of MultiLayer layers ($n_layers)."))
            end
        end
    else
        throw(ArgumentError("Unsupported contact structure `$(typeof(c))` for `contact_interventions`."))
    end
    return nothing
end

function _validate_structured_discrete_interventions(c::AbstractContactStructure,
                                                     ivs::AbstractVector{ScheduledIntervention},
                                                     civs::AbstractVector)
    if !(c isa WellMixed)
        for iv in ivs
            !isempty(iv.state_pulses) &&
                throw(ArgumentError("`SellkeDiscrete` with structured contact `$(typeof(c))` does not support `StatePulse` / `TransferEffect` interventions; use well-mixed `SellkeDiscrete()` or `SellkeHybrid()`."))
        end
    end
    _validate_contact_intervention_fields(c, civs)
    return nothing
end

# G05: Compute fixed baseline normalization denominator as max_c ∑_{r ∈ R_c} κ_r^(0)
# matching `_compute_rel_κ_vec` identically (summed per donor compartment, not max single reaction!).
function _compute_base_κ_max(rx_for_comp::Dict{Int, Vector{Tuple{Int, Float64, Union{Int, Nothing}}}})::Float64
    max_comp_sum = 0.0
    for cands in values(rx_for_comp)
        s = 0.0
        for (_, coeff, _) in cands
            coeff > 0.0 && (s += coeff)
        end
        s > max_comp_sum && (max_comp_sum = s)
    end
    return max_comp_sum
end

function _compute_scaled_rel_κ_vec(rx_for_comp::Dict{Int, Vector{Tuple{Int, Float64, Union{Int, Nothing}}}},
                                   n_sp::Int, base_κ_max::Float64, contact_name::String)::Vector{Float64}
    rel_κ = zeros(Float64, n_sp)
    has_pos = false
    for cands in values(rx_for_comp)
        for (_, coeff, _) in cands
            coeff > 0.0 && (has_pos = true)
        end
    end
    if !has_pos
        return rel_κ
    end
    base_κ_max > 0.0 ||
        throw(ArgumentError("`SellkeDiscrete($contact_name)` parameter intervention activated a transmission rate from zero baseline; normalized contact structures require a positive baseline transmission parameter at `t0` (or use `ContactIntervention` to toggle `β_global` / `β_local` / `layer_scales`)."))
    for (c_sp, cands) in rx_for_comp
        s = 0.0
        for (_, coeff, _) in cands
            coeff > 0.0 && (s += coeff / base_κ_max)
        end
        rel_κ[c_sp] = s
    end
    return rel_κ
end

function _multilayer_with_scales(ml::MultiLayer, layer_scales::Vector{Float64}, β_global::Float64)::MultiLayer
    scaled_layers = NamedTuple{(:groups, :β, :freq_dep), Tuple{Vector{Vector{Int}}, Float64, Bool}}[
        (groups = ml.layers[l].groups, β = ml.layers[l].β * layer_scales[l], freq_dep = ml.layers[l].freq_dep)
        for l in eachindex(ml.layers)
    ]
    return MultiLayer(ml.N, scaled_layers, ml.node_groups, β_global)
end

# G17: Occupancy-independent probability-bound validation for NetworkContact / SpatialKernel
function _validate_net_prob_bounds(net::NetworkContact,
                                   cands_by_comp::Vector{Vector{Tuple{Int, Float64, Union{Int, Nothing}}}},
                                   cur_edge_scale::Float64,
                                   local_w_exp::Int,
                                   preconverted_local_hazards::Bool,
                                   hazard_mode::Symbol)
    (hazard_mode === :probability && !preconverted_local_hazards) || return nothing
    cur_edge_scale == 0.0 && return nothing
    max_w = 0.0
    @inbounds for j in 1:net.N
        for (_, w_raw) in net.out_neighbors[j]
            w = cur_edge_scale == 1.0 ? w_raw : (w_raw * cur_edge_scale)
            w > max_w && (max_w = w)
        end
    end
    max_w > 0.0 || return nothing
    @inbounds for cands in cands_by_comp
        for (_, coeff_r, _) in cands
            coeff_r > 0.0 || continue
            pv, pe = _lr_me_mul(coeff_r, 0, max_w, local_w_exp)
            p_eff = _lr_me_to_f64(pv, pe)
            (0.0 <= p_eff <= 1.0) ||
                throw(DomainError(p_eff, "SellkeDiscrete(hazard_mode=:probability): effective edge transmission probability must lie in [0, 1]; got $p_eff."))
        end
    end
    return nothing
end

# G17: Occupancy-independent probability-bound validation for Households
function _validate_hh_prob_bounds(cur_β_global::Float64, cur_β_local::Float64,
                                  N::Int, hh_denom::Vector{Float64}, hazard_mode::Symbol)
    hazard_mode === :probability || return nothing
    if cur_β_global > 0.0
        mβg, eβg = frexp(cur_β_global); mNg, eNg = frexp(Float64(N))
        pg_v, pg_e = _lr_me_norm(mβg / mNg, eβg - eNg)
        (pg_v >= 0.0 && !_lr_me_gt(pg_v, pg_e, 1.0, 0)) ||
            throw(DomainError(_lr_me_to_f64(pg_v, pg_e), "Global per-contact probability must lie in [0, 1]; got $(_lr_me_to_f64(pg_v, pg_e))."))
    end
    if cur_β_local > 0.0
        mβl, eβl = frexp(cur_β_local)
        @inbounds for h in eachindex(hh_denom)
            mdl, edl = frexp(hh_denom[h])
            pl_v, pl_e = _lr_me_norm(mβl / mdl, eβl - edl)
            (pl_v >= 0.0 && !_lr_me_gt(pl_v, pl_e, 1.0, 0)) ||
                throw(DomainError(_lr_me_to_f64(pl_v, pl_e), "Local per-contact probability must lie in [0, 1]; got $(_lr_me_to_f64(pl_v, pl_e))."))
        end
    end
    return nothing
end

# G04: Delegate BOTH carry AND absorbing reactivation directly to the audited well-mixed
# `_carry_event_heap` and `_reactivate_or_carry_absorbing_occ!` helpers!
function _carry_net_event_heap!(event_heap::BinaryMinHeap{_NetAutoEvent},
                                absorbing_occ::Vector{Vector{Tuple{UInt64, Float64, Float64, Float64, Int, Int}}},
                                active_auto::Vector{Int},
                                node_eid::Vector{UInt64},
                                node_comp::Vector{Int},
                                node_ι::Vector{Float64},
                                node_enter_time::Vector{Float64},
                                node_init_age::Vector{Float64},
                                node_hop_step::Vector{Int},
                                node_spec_epoch::Vector{Int},
                                epoch_specs::Vector{Vector{Union{Nothing, CompiledAutonomousExit}}},
                                cur_epoch::Int,
                                t_cur::Float64,
                                carry_autonomous::Bool,
                                noise::AbstractSellkeNoise,
                                iv_seq::Int,
                                ev_seq_ref::Base.RefValue{Int};
                                dt::Float64,
                                dwell_rounding::Symbol,
                                hazard_mode::Symbol,
                                epoch_times::Vector{Float64})
    # Map live node_eid -> node index (filtering out nodes that already left absorbing compartments)
    eid_to_node = Dict{UInt64, Int}()
    for j in eachindex(node_comp)
        c = node_comp[j]
        if c > 0
            eid_to_node[node_eid[j]] = j
        end
    end
    # Prune any stale absorbing_occ entries whose occupant already exited/changed compartment
    for u_idx in active_auto
        occ = absorbing_occ[u_idx]
        isempty(occ) && continue
        filter!(entry -> begin
            j = get(eid_to_node, entry[1], 0)
            j > 0 && node_comp[j] == u_idx
        end, occ)
    end

    auto_heap = BinaryMinHeap{_AutoEvent}()
    for ev in event_heap.valtree
        j = ev.node
        push!(auto_heap, _AutoEvent(ev.time, ev.seq, node_eid[j], ev.src_u, ev.dest_v,
                                    ev.rx_idx, ev.hop_step, ev.infectivity,
                                    node_enter_time[j], node_init_age[j], ev.raw_time,
                                    node_spec_epoch[j]))
    end

    if carry_autonomous && !isempty(auto_heap)
        auto_heap, dropped_occ = _carry_event_heap(
            auto_heap, epoch_specs, cur_epoch, t_cur, noise, iv_seq;
            dt = dt, dwell_rounding = dwell_rounding, hazard_mode = hazard_mode,
            epoch_times = epoch_times
        )
        for (src_u, eid_d, ι_d, t_ent_d, init_a_d, hop_d, occ_ep_d) in dropped_occ
            push!(absorbing_occ[src_u], (eid_d, ι_d, t_ent_d, init_a_d, hop_d, occ_ep_d))
        end
    end

    st_box = _NetEvSeqBox(ev_seq_ref[])
    _reactivate_or_carry_absorbing_occ!(
        absorbing_occ, auto_heap, epoch_specs, active_auto,
        cur_epoch, t_cur, carry_autonomous, noise, iv_seq, st_box;
        dt = dt, dwell_rounding = dwell_rounding, hazard_mode = hazard_mode
    )
    ev_seq_ref[] = st_box.ev_seq

    empty!(event_heap.valtree)
    for aev in auto_heap.valtree
        j = get(eid_to_node, aev.entity_id, 0)
        j > 0 || continue
        node_enter_time[j] = aev.enter_time
        node_init_age[j] = aev.init_age
        node_hop_step[j] = aev.hop_step
        node_spec_epoch[j] = aev.spec_epoch
        push!(event_heap, _NetAutoEvent(aev.time, aev.seq, j, aev.src_u, aev.dest_v,
                                        aev.rx_idx, aev.hop_step, aev.infectivity,
                                        aev.raw_time, aev.enter_time))
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Public Types & Capability Query
# ---------------------------------------------------------------------------

"""
    ContactIntervention(time::Real;
                        edge_scale = nothing,
                        β_global = nothing,
                        β_local = nothing,
                        layer_scales = nothing)

Channel-specific scheduled contact-structure intervention for structured
`SellkeDiscrete` simulations (ADR-012 / S5), applied at step boundaries
`(t_prev, t_cur]` identically to `ScheduledIntervention`:

- On `NetworkContact` and `SpatialKernel`:
  - `edge_scale >= 0`: multiplicative scale factor applied to all directed contact edge weights
    (e.g., `edge_scale = 0.5` for 50% contact reduction; `edge_scale = 1.0` restores baseline).
- On `Households`:
  - `β_global >= 0`: sets global community transmission rate directly.
  - `β_local >= 0`: sets within-household transmission rate directly.
- On `MultiLayer`:
  - `β_global >= 0`: sets global mixing rate directly.
  - `layer_scales::AbstractVector{<:Real}`: per-layer multiplicative scale factors of length
    `length(contact.layers)` (e.g., `[1.0, 0.0, 1.0]` closes layer 2 while preserving layers 1 and 3).

Unsupported field combinations for a given contact structure are explicitly rejected with `ArgumentError`.
"""
struct ContactIntervention
    time::Float64
    edge_scale::Union{Nothing, Float64}
    β_global::Union{Nothing, Float64}
    β_local::Union{Nothing, Float64}
    layer_scales::Union{Nothing, Vector{Float64}}
    # G18: Inner constructor validates all arguments so positional calls cannot bypass checks
    function ContactIntervention(time::Real,
                                 edge_scale::Union{Nothing, Real},
                                 β_global::Union{Nothing, Real},
                                 β_local::Union{Nothing, Real},
                                 layer_scales::Union{Nothing, AbstractVector{<:Real}})
        tv = Float64(time)
        isfinite(tv) || throw(ArgumentError("ContactIntervention time must be finite; got $time."))
        es = if edge_scale === nothing
            nothing
        else
            v = Float64(edge_scale)
            (isfinite(v) && v >= 0.0) || throw(ArgumentError("ContactIntervention edge_scale must be finite >= 0; got $edge_scale."))
            v
        end
        bg = if β_global === nothing
            nothing
        else
            v = Float64(β_global)
            (isfinite(v) && v >= 0.0) || throw(ArgumentError("ContactIntervention β_global must be finite >= 0; got $β_global."))
            v
        end
        bl = if β_local === nothing
            nothing
        else
            v = Float64(β_local)
            (isfinite(v) && v >= 0.0) || throw(ArgumentError("ContactIntervention β_local must be finite >= 0; got $β_local."))
            v
        end
        ls = if layer_scales === nothing
            nothing
        else
            v = Float64.(collect(layer_scales))
            (!isempty(v) && all(x -> isfinite(x) && x >= 0.0, v)) ||
                throw(ArgumentError("ContactIntervention layer_scales must be a non-empty vector of finite nonnegative values."))
            v
        end
        return new(tv, es, bg, bl, ls)
    end
end

ContactIntervention(time::Real;
                    edge_scale::Union{Nothing, Real} = nothing,
                    β_global::Union{Nothing, Real} = nothing,
                    β_local::Union{Nothing, Real} = nothing,
                    layer_scales::Union{Nothing, AbstractVector{<:Real}} = nothing) =
    ContactIntervention(time, edge_scale, β_global, β_local, layer_scales)

function Base.show(io::IO, civ::ContactIntervention)
    parts = String["t=$(civ.time)"]
    civ.edge_scale !== nothing && push!(parts, "edge_scale=$(civ.edge_scale)")
    civ.β_global !== nothing && push!(parts, "β_global=$(civ.β_global)")
    civ.β_local !== nothing && push!(parts, "β_local=$(civ.β_local)")
    civ.layer_scales !== nothing && push!(parts, "layer_scales=$(civ.layer_scales)")
    print(io, "ContactIntervention(", join(parts, ", "), ")")
end

"""
    StructuredDiscreteCapabilities

Explicit, truthful capability report for a contact structure under `SellkeDiscrete`
returned by `structured_discrete_capabilities(contact)` (ADR-012 / S5).

Fields:
- `contact_type::Symbol`: `:well_mixed`, `:network`, `:spatial`, `:multilayer`, or `:households`
- `supports_param_interventions::Bool`: scheduled parameter updates (`ScheduledIntervention` / `@interventions`)
- `supports_contact_interventions::Bool`: channel-specific `ContactIntervention`s
- `supports_state_pulses::Bool`: instantaneous `StatePulse` / `TransferEffect` population edits
- `supports_carry_autonomous::Bool`: mid-flight autonomous dwell quantile carry (`carry_autonomous = true`)
- `supports_transmission_tree::Bool`: `save_transmission_tree = true` cause-conditioned donor trees
- `supports_stable_entity_id::Bool`: whether 1:1 person/node identity is supported under the
  contact engine's default non-reinfection configuration (`false` for default well-mixed `:lazy_ord`,
  though explicit per-agent heterogeneous/labelled well-mixed models may still report
  `episode_capabilities(sol).has_stable_entity_id == true`; for structured contacts, realized
  1:1 identity still requires no reinfection or dynamic recruitment—always inspect
  `episode_capabilities(sol)` on the realized solution)
- `supports_negative_contacts::Bool`: always `false` — a sampled donor tree records positive transmissions only and never fabricates exposed-uninfected contact rosters
- `supports_checkpoint_branching::Bool`: `start_discrete` / `checkpoint` / `fork_state`
- `allowed_contact_fields::Tuple{Vararg{Symbol}}`: supported `ContactIntervention` keywords
- `notes::Vector{String}`: human-readable contract boundaries and caveats
"""
struct StructuredDiscreteCapabilities
    contact_type::Symbol
    supports_param_interventions::Bool
    supports_contact_interventions::Bool
    supports_state_pulses::Bool
    supports_carry_autonomous::Bool
    supports_transmission_tree::Bool
    supports_stable_entity_id::Bool
    supports_negative_contacts::Bool
    supports_checkpoint_branching::Bool
    allowed_contact_fields::Tuple{Vararg{Symbol}}
    notes::Vector{String}
end

function Base.:(==)(a::StructuredDiscreteCapabilities, b::StructuredDiscreteCapabilities)::Bool
    return a.contact_type === b.contact_type &&
           a.supports_param_interventions == b.supports_param_interventions &&
           a.supports_contact_interventions == b.supports_contact_interventions &&
           a.supports_state_pulses == b.supports_state_pulses &&
           a.supports_carry_autonomous == b.supports_carry_autonomous &&
           a.supports_transmission_tree == b.supports_transmission_tree &&
           a.supports_stable_entity_id == b.supports_stable_entity_id &&
           a.supports_negative_contacts == b.supports_negative_contacts &&
           a.supports_checkpoint_branching == b.supports_checkpoint_branching &&
           a.allowed_contact_fields == b.allowed_contact_fields &&
           a.notes == b.notes
end

function Base.show(io::IO, c::StructuredDiscreteCapabilities)
    print(io, "StructuredDiscreteCapabilities(contact=:", c.contact_type,
          ", param_ivs=", c.supports_param_interventions,
          ", contact_ivs=", c.supports_contact_interventions,
          ", state_pulses=", c.supports_state_pulses,
          ", tree=", c.supports_transmission_tree,
          ", branching=", c.supports_checkpoint_branching, ")")
end

"""
    structured_discrete_capabilities(contact::AbstractContactStructure) -> StructuredDiscreteCapabilities
    structured_discrete_capabilities(alg::SellkeDiscrete) -> StructuredDiscreteCapabilities

Query the exact, explicitly gated capability matrix for `contact` (or `alg.contact`)
in `SellkeDiscrete`.
"""
function structured_discrete_capabilities(c::AbstractContactStructure)::StructuredDiscreteCapabilities
    if c isa WellMixed
        return StructuredDiscreteCapabilities(
            :well_mixed, true, false, true, true, true, false, false, true, (),
            String[
                "Default `:lazy_ord` ordered thresholds couple counts across policies without conferring a 1:1 cross-policy person identity (`episode_capabilities(sol).has_stable_entity_id == false`; explicit per-agent heterogeneous/labelled well-mixed models may still report `true` on the realized solution).",
                "Checkpointed branching (`start_discrete`/`checkpoint`/`fork_state`) supports parameter effects and rejects `StatePulse`s and `contact_interventions`.",
                "A sampled `TransmissionTree` records positive transmission links only, not negative/uninfected exposure contacts."
            ]
        )
    elseif c isa NetworkContact
        return StructuredDiscreteCapabilities(
            :network, true, true, false, true, true, true, false, false, (:edge_scale,),
            String[
                "Supports scheduled model parameter updates (`ScheduledIntervention` / `@interventions`) and `ContactIntervention(; edge_scale = ...)`.",
                "Rejects `StatePulse` / `TransferEffect` interventions and generalized `[threshold = Dist]` clocks.",
                "Conditional 1:1 node identity holds in non-reinfection, non-dynamic-recruitment runs with `save_transmission_tree = true` (check `episode_capabilities(sol).has_stable_entity_id`).",
                "A sampled `TransmissionTree` records positive transmission links only, not negative/uninfected exposure contacts."
            ]
        )
    elseif c isa SpatialKernel
        return StructuredDiscreteCapabilities(
            :spatial, true, true, false, true, true, true, false, false, (:edge_scale,),
            String[
                "Lowers to weighted `NetworkContact`; supports scheduled model parameter updates and `ContactIntervention(; edge_scale = ...)`.",
                "Rejects `StatePulse` / `TransferEffect` interventions and generalized `[threshold = Dist]` clocks.",
                "Conditional 1:1 node identity holds in non-reinfection, non-dynamic-recruitment runs with `save_transmission_tree = true` (check `episode_capabilities(sol).has_stable_entity_id`).",
                "A sampled `TransmissionTree` records positive transmission links only, not negative/uninfected exposure contacts."
            ]
        )
    elseif c isa MultiLayer
        return StructuredDiscreteCapabilities(
            :multilayer, true, true, false, true, true, true, false, false, (:β_global, :layer_scales),
            String[
                "Supports scheduled model parameter updates (relative to positive baseline transmission rate at `t0`) and `ContactIntervention(; β_global = ..., layer_scales = ...)`.",
                "Rejects `StatePulse` / `TransferEffect` interventions and generalized `[threshold = Dist]` clocks.",
                "Conditional 1:1 node identity holds in non-reinfection, non-dynamic-recruitment runs with `save_transmission_tree = true` (check `episode_capabilities(sol).has_stable_entity_id`).",
                "A sampled `TransmissionTree` records positive transmission links only, not negative/uninfected exposure contacts."
            ]
        )
    elseif c isa Households
        return StructuredDiscreteCapabilities(
            :households, true, true, false, true, true, true, false, false, (:β_global, :β_local),
            String[
                "Supports scheduled model parameter updates (relative to positive baseline transmission rate at `t0`) and `ContactIntervention(; β_global = ..., β_local = ...)`.",
                "Supports exact cause-conditioned local-vs-global `save_transmission_tree = true` via `LANE_DONOR` with zero perturbation to infection counts or times.",
                "Rejects `StatePulse` / `TransferEffect` interventions and generalized `[threshold = Dist]` clocks.",
                "Conditional 1:1 node identity holds in non-reinfection, non-dynamic-recruitment runs with `save_transmission_tree = true` (check `episode_capabilities(sol).has_stable_entity_id`).",
                "A sampled `TransmissionTree` records positive transmission links only, not negative/uninfected exposure contacts."
            ]
        )
    else
        throw(ArgumentError("Unsupported contact structure `$(typeof(c))` for `SellkeDiscrete`."))
    end
end
