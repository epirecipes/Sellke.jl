# ===========================================================================
# Explicit v0.1 Trajectory Engine: SellkeIndividual (ADR-002, ADR-003, ADR-004)
# ===========================================================================

"""
    SellkeIndividual(; rebase_interval::Int = 10_000)

General well-mixed / multi-type individual-level Sellke trajectory engine (ADR-002).
Supports:
- All Level-1 (`:final_size`) and Level-2 (`:trajectory`) autonomous models
- Non-exponential `CompetingRisks`, `BranchingSojourn` (`@branch`), and `:composite` exits
- Role-based driven exit grouping (infection vs. vaccination / mortality, ADR-003)
- Individual susceptibility and infectivity heterogeneity
- Re-entrant driven compartments (SIRS, births/deaths)
- Exact shared-noise pathwise replay with `SellkeFinalSize` on single-role Level-1 models (and distributional `:counts` equivalence on multi-role Level-1 models)
- Deterministic event-count rebasing (`rebase_interval`, ADR-002)
"""
struct SellkeIndividual <: AbstractSellkeAlgorithm
    rebase_interval::Int
    force_per_agent::Bool
end

SellkeIndividual(rebase_interval::Int) = SellkeIndividual(rebase_interval, false)
SellkeIndividual(; rebase_interval::Int = 10_000, force_per_agent::Bool = false) =
    SellkeIndividual(rebase_interval, force_per_agent)

"""
    SellkeAuto()

Automatic engine selector dispatching orthogonally on `(model class, output, equivalence)`
per ADR-002.
"""
struct SellkeAuto <: AbstractSellkeAlgorithm end

# Scheduled autonomous individual event in the priority queue (isbits: dest_v == 0 means sink/nothing)
struct _AutoEvent
    time::Float64
    seq::Int                  # deterministic tie-breaker
    entity_id::UInt64
    src_u::Int
    dest_v::Int
    rx_idx::Int
    hop_step::Int
    infectivity::Float64      # ι_i contributed to u_eff[src_u] while in src_u
    enter_time::Float64       # time individual entered src_u (for exact severity & carry)
    init_age::Float64         # initial age a_i >= 0 if pre-existing at t0; 0.0 for newly entered
    raw_time::Float64         # exact unquantized latent exit time (equals `time` in continuous time)
    spec_epoch::Int           # autonomous exit-spec epoch under which this dwell was sampled
end

_AutoEvent(time::Float64, seq::Int, entity_id::UInt64, src_u::Int, dest_v::Int,
           rx_idx::Int, hop_step::Int, infectivity::Float64, enter_time::Float64) =
    _AutoEvent(time, seq, entity_id, src_u, dest_v, rx_idx, hop_step, infectivity, enter_time, 0.0, time, 1)

_AutoEvent(time::Float64, seq::Int, entity_id::UInt64, src_u::Int, dest_v::Int,
           rx_idx::Int, hop_step::Int, infectivity::Float64, enter_time::Float64, init_age::Float64) =
    _AutoEvent(time, seq, entity_id, src_u, dest_v, rx_idx, hop_step, infectivity, enter_time, init_age, time, 1)

_AutoEvent(time::Float64, seq::Int, entity_id::UInt64, src_u::Int, dest_v::Int,
           rx_idx::Int, hop_step::Int, infectivity::Float64, enter_time::Float64, init_age::Float64,
           raw_time::Float64) =
    _AutoEvent(time, seq, entity_id, src_u, dest_v, rx_idx, hop_step, infectivity, enter_time, init_age, raw_time, 1)

function Base.isless(a::_AutoEvent, b::_AutoEvent)
    a.time != b.time && return a.time < b.time
    za = a.time <= a.enter_time
    zb = b.time <= b.enter_time
    za != zb && return za
    return a.seq < b.seq
end

# Role-based driven exit group for one driven species `src_sp`
struct _DrivenExitGroup
    class_idx::Int            # 1..nD index into active driven list
    src_sp::Int               # global species index
    group_local::Int          # 1 = primary/infection group, 2+ = auxiliary competing exit group
    is_infection_group::Bool
    rx_idxs::Vector{Int}      # active reaction indices belonging to this group
    # Unique destination outcomes grouped by net stoichiometry
    outcome_nets::Vector{Vector{Pair{Int, Int}}}
    outcome_dests::Vector{Union{Int, Nothing}}
    outcome_rx_groups::Vector{Vector{Int}}  # indices into rx_idxs sharing each net outcome
    # Optional generalized threshold distribution ([threshold = Dist]); nothing => standard Exp(1)
    threshold_dist::Union{Nothing, UnivariateDistribution}
end

# Shared `_NON_INFECTION_ROLES` is defined in `src/classify.jl`.

@inline function _pick_fired_rx(noise::AbstractSellkeNoise, grp::_DrivenExitGroup,
                                rxs_oi::Vector{Int}, rpos::Vector{Int},
                                h_buf::Vector{Float64}, eid::UInt64, out_idx::Int,
                                h_exp::Union{Nothing, Vector{Int}} = nothing)::Int
    length(rxs_oi) == 1 && return grp.rx_idxs[rxs_oi[1]]
    n_inf = 0
    max_he = typemin(Int)
    @inbounds for li in rxs_oi
        idx_k = rpos[li]
        w = h_buf[idx_k]
        if isinf(w) && w > 0.0
            n_inf += 1
        elseif w > 0.0
            _, ew = frexp(w)
            et = ew + (h_exp === nothing ? 0 : h_exp[idx_k])
            et > max_he && (max_he = et)
        end
    end
    if n_inf > 0
        if n_inf == 1
            @inbounds for li in rxs_oi
                w = h_buf[rpos[li]]
                (isinf(w) && w > 0.0) && return grp.rx_idxs[li]
            end
        end
        inf_ws = Float64[(isinf(h_buf[rpos[li]]) && h_buf[rpos[li]] > 0.0) ? 1.0 : 0.0 for li in rxs_oi]
        return grp.rx_idxs[rxs_oi[draw_categorical(noise, inf_ws, eid, 2, 1)]]
    end
    max_he > typemin(Int) || return grp.rx_idxs[rxs_oi[1]]
    rx_ws = Vector{Float64}(undef, length(rxs_oi))
    tot = 0.0
    @inbounds for j in eachindex(rxs_oi)
        idx_k = rpos[rxs_oi[j]]
        w = h_buf[idx_k]
        if w > 0.0
            mw, ew = frexp(w)
            sh = (ew + (h_exp === nothing ? 0 : h_exp[idx_k])) - max_he
            wj = sh >= -1074 ? ldexp(mw, sh) : 0.0
            rx_ws[j] = wj
            tot += wj
        else
            rx_ws[j] = 0.0
        end
    end
    tot > 0.0 || return grp.rx_idxs[rxs_oi[1]]
    return grp.rx_idxs[rxs_oi[draw_categorical(noise, rx_ws, eid, 2, 1)]]
end

@inline function _add_u_eff_scaled!(u_eff::Vector{Float64}, u_eff_exp::Vector{Int}, sp::Int, ι::Float64)
    ι == 0.0 && return nothing
    e = @inbounds u_eff_exp[sp]
    if e == 0
        s = @inbounds u_eff[sp] + ι
        if isfinite(s)
            @inbounds u_eff[sp] = s
            return nothing
        end
        @inbounds u_eff_exp[sp] = 64
        @inbounds u_eff[sp] = ldexp(u_eff[sp], -64) + ldexp(ι, -64)
    else
        s = @inbounds u_eff[sp] + ldexp(ι, -e)
        if !isfinite(s)
            @inbounds u_eff_exp[sp] = e + 64
            @inbounds u_eff[sp] = ldexp(u_eff[sp], -64) + ldexp(ι, -(e + 64))
        else
            @inbounds u_eff[sp] = s
        end
    end
    return nothing
end

@inline function _add_u_eff_scaled_pair!(u_eff::Vector{Float64}, u_eff_exp::Vector{Int},
                                         sp::Int, v::Float64, v_exp::Int)
    v == 0.0 && return nothing
    if v_exp == 0
        return _add_u_eff_scaled!(u_eff, u_eff_exp, sp, v)
    end
    e = @inbounds u_eff_exp[sp]
    if @inbounds(u_eff[sp]) == 0.0
        @inbounds u_eff[sp] = v
        @inbounds u_eff_exp[sp] = v_exp
        return nothing
    end
    if e >= v_exp
        s = @inbounds u_eff[sp] + ldexp(v, v_exp - e)
        if isfinite(s)
            @inbounds u_eff[sp] = s
        else
            @inbounds u_eff_exp[sp] = e + 64
            @inbounds u_eff[sp] = ldexp(u_eff[sp], -64) + ldexp(v, v_exp - (e + 64))
        end
    else
        s = v + ldexp(@inbounds(u_eff[sp]), e - v_exp)
        if isfinite(s)
            @inbounds u_eff[sp] = s
            @inbounds u_eff_exp[sp] = v_exp
        else
            @inbounds u_eff_exp[sp] = v_exp + 64
            @inbounds u_eff[sp] = ldexp(v, -64) + ldexp(u_eff[sp], e - (v_exp + 64))
        end
    end
    return nothing
end

@inline function _scaled_prod_exp(a::Float64, b::Float64, b_exp::Int)::Float64
    (a == 0.0 || b == 0.0) && return 0.0
    b_exp == 0 && return a * b
    (!isfinite(a) || !isfinite(b)) && return a * b
    ma, ea = frexp(a)
    mb, eb = frexp(b)
    return ldexp(ma * mb, ea + eb + b_exp)
end

@inline function _sub_u_eff_exact!(u_eff::Vector{Float64}, sp::Int, u_after::Int, w_sub::Float64,
                                   event_heap, chronic_or_abs, driven_inf_weights = nothing,
                                   pending_auto_events = nothing, deferred_partial = nothing,
                                   u_eff_exp::Union{Nothing, Vector{Int}} = nothing,
                                   chronic_u_eff_exp::Union{Nothing, Vector{Int}} = nothing)
    if u_after <= 0
        u_eff[sp] = 0.0
        u_eff_exp !== nothing && (u_eff_exp[sp] = 0)
        return nothing
    end
    e_cur = u_eff_exp === nothing ? 0 : @inbounds u_eff_exp[sp]
    w_s = e_cur == 0 ? w_sub : ldexp(w_sub, -e_cur)
    ue_new = max(0.0, u_eff[sp] - w_s)
    if ue_new <= 1e-12 * max(1.0, w_s) || (e_cur != 0 && ue_new < 1e200)
        u_eff[sp] = 0.0
        u_eff_exp !== nothing && (u_eff_exp[sp] = 0)
        if u_eff_exp !== nothing
            for ev_live in event_heap.valtree
                ev_live.src_u == sp && _add_u_eff_scaled!(u_eff, u_eff_exp, sp, ev_live.infectivity)
            end
            if chronic_or_abs isa Vector{Float64}
                if chronic_u_eff_exp !== nothing
                    _add_u_eff_scaled_pair!(u_eff, u_eff_exp, sp, chronic_or_abs[sp], chronic_u_eff_exp[sp])
                else
                    _add_u_eff_scaled!(u_eff, u_eff_exp, sp, chronic_or_abs[sp])
                end
            elseif chronic_or_abs !== nothing
                for occ_a in chronic_or_abs[sp]
                    _add_u_eff_scaled!(u_eff, u_eff_exp, sp, occ_a[2])
                end
            end
            if driven_inf_weights !== nothing
                for w_dr in values(driven_inf_weights[sp])
                    _add_u_eff_scaled!(u_eff, u_eff_exp, sp, w_dr)
                end
            end
            if pending_auto_events !== nothing
                for ev_p in pending_auto_events
                    ev_p.src_u == sp && _add_u_eff_scaled!(u_eff, u_eff_exp, sp, ev_p.infectivity)
                end
            end
            if deferred_partial !== nothing
                for ev_d in deferred_partial
                    ev_d.src_u == sp && _add_u_eff_scaled!(u_eff, u_eff_exp, sp, ev_d.infectivity)
                end
            end
            return nothing
        else
            acc = 0.0
            for ev_live in event_heap.valtree
                ev_live.src_u == sp && (acc += ev_live.infectivity)
            end
            if chronic_or_abs isa Vector{Float64}
                acc += chronic_or_abs[sp]
            elseif chronic_or_abs !== nothing
                for occ_a in chronic_or_abs[sp]
                    acc += occ_a[2]
                end
            end
            if driven_inf_weights !== nothing
                for w_dr in values(driven_inf_weights[sp])
                    acc += w_dr
                end
            end
            if pending_auto_events !== nothing
                for ev_p in pending_auto_events
                    ev_p.src_u == sp && (acc += ev_p.infectivity)
                end
            end
            if deferred_partial !== nothing
                for ev_d in deferred_partial
                    ev_d.src_u == sp && (acc += ev_d.infectivity)
                end
            end
            ue_new = acc
        end
    end
    u_eff[sp] = ue_new
    return nothing
end

# Compiled per-capita hazard evaluator for a set of reactions
struct _CompiledHazards{F}
    eval!::F
end

@inline (ch::_CompiledHazards)(out, u, t) = ch.eval!(out, u, t)

struct _DualHetBaseEval{FB, FD}
    base_eval!::FB
    dual_eval!::FD
    dual_idxs::Vector{Int}
    p_vec::Vector{Float64}
    has_params::Bool
end

@inline (d::_DualHetBaseEval)(out, u_counts, t) = d.base_eval!(out, u_counts, t)

function _eval_dual_het_entries!(d::_DualHetBaseEval, out, u_counts, u_eff, t)
    buf = Vector{eltype(out)}(undef, length(d.dual_idxs))
    if d.has_params
        d.dual_eval!(buf, u_counts, u_eff, d.p_vec, t)
    else
        d.dual_eval!(buf, u_counts, u_eff, t)
    end
    @inbounds for (j, k) in enumerate(d.dual_idxs)
        out[k] = buf[j]
    end
    return nothing
end

function _is_inv_denominator_factor(ex)::Bool
    ex_u = Symbolics.unwrap(ex)
    Symbolics.iscall(ex_u) || return false
    op = Symbolics.operation(ex_u)
    args = Symbolics.arguments(ex_u)
    if op === (^) && length(args) == 2
        p_val = _extract_const_float(args[2])
        return p_val !== nothing && p_val < 0.0
    elseif op === (inv) && length(args) == 1
        return true
    end
    return false
end

function _rewrite_het_numerator_only(ex, sub_map::Dict{Any, Any})
    haskey(sub_map, ex) && return sub_map[ex]
    ex_u = Symbolics.unwrap(ex)
    haskey(sub_map, ex_u) && return sub_map[ex_u]
    if Symbolics.iscall(ex_u)
        op = Symbolics.operation(ex_u)
        args = Symbolics.arguments(ex_u)
        if op === (/) && length(args) == 2
            return _rewrite_het_numerator_only(args[1], sub_map) / args[2]
        elseif op === (inv) && length(args) == 1
            return ex
        elseif op === (^) && length(args) == 2
            p_val = _extract_const_float(args[2])
            if p_val !== nothing && p_val < 0.0
                return ex
            end
            return _rewrite_het_numerator_only(args[1], sub_map) ^ args[2]
        elseif op === (*)
            isempty(args) && return ex
            acc = _is_inv_denominator_factor(args[1]) ? args[1] : _rewrite_het_numerator_only(args[1], sub_map)
            for j in 2:length(args)
                aj = args[j]
                rj = _is_inv_denominator_factor(aj) ? aj : _rewrite_het_numerator_only(aj, sub_map)
                acc = acc * rj
            end
            return acc
        elseif op === (+)
            isempty(args) && return ex
            acc = _rewrite_het_numerator_only(args[1], sub_map)
            for j in 2:length(args)
                acc = acc + _rewrite_het_numerator_only(args[j], sub_map)
            end
            return acc
        elseif op === (-)
            if length(args) == 1
                return -_rewrite_het_numerator_only(args[1], sub_map)
            elseif length(args) == 2
                return _rewrite_het_numerator_only(args[1], sub_map) - _rewrite_het_numerator_only(args[2], sub_map)
            end
        elseif op === ifelse && length(args) == 3
            return ifelse(args[1], _rewrite_het_numerator_only(args[2], sub_map),
                                   _rewrite_het_numerator_only(args[3], sub_map))
        else
            new_args = Any[_rewrite_het_numerator_only(aj, sub_map) for aj in args]
            changed = false
            for j in eachindex(args)
                if !isequal(Symbolics.unwrap(new_args[j]), Symbolics.unwrap(args[j]))
                    changed = true
                    break
                end
            end
            changed || return ex
            return Symbolics.maketerm(typeof(ex_u), op, Any[Symbolics.unwrap(a) for a in new_args], Symbolics.metadata(ex_u))
        end
    end
    return Symbolics.substitute(ex, sub_map)
end

function _compile_hazard_functions(adapted::AdaptedSystem, exprs::Vector{Any},
                                   param_values::Dict{Any, Float64};
                                   cache_key::Union{Nothing, Vector{Int}} = nothing)
    if isempty(exprs)
        return _CompiledHazards((out, u, t) -> nothing)
    end
    p_vec = Float64[param_values[p] for p in adapted.parameters]
    if cache_key !== nothing
        c = adapted._rgf_cache
        cached_fast = Base.@lock c.lock begin
            get(c.hazard_rgfs, cache_key, nothing)
        end
        if cached_fast !== nothing
            rgf!, has_params = cached_fast
            return _CompiledHazards(_ParamBoundPropEval(rgf!, p_vec, has_params))
        end
        # Global lock order: _SYMBOLICS_LOCK -> c.lock
        rgf!, has_params = Base.@lock _SYMBOLICS_LOCK begin
            cached2 = Base.@lock c.lock begin
                get(c.hazard_rgfs, cache_key, nothing)
            end
            if cached2 !== nothing
                cached2
            else
                pair = if isempty(adapted.parameters)
                    _, fn! = Symbolics.build_function(exprs, adapted.species, adapted.iv;
                                                      expression = Val(false))
                    (fn!, false)
                else
                    _, fn! = Symbolics.build_function(exprs, adapted.species, adapted.parameters,
                                                      adapted.iv; expression = Val(false))
                    (fn!, true)
                end
                Base.@lock c.lock begin
                    c.hazard_rgfs[copy(cache_key)] = pair
                end
                pair
            end
        end
        return _CompiledHazards(_ParamBoundPropEval(rgf!, p_vec, has_params))
    end
    Base.@lock _SYMBOLICS_LOCK begin
        if isempty(adapted.parameters)
            _, fn! = Symbolics.build_function(exprs, adapted.species, adapted.iv;
                                              expression = Val(false))
            return _CompiledHazards(_ParamBoundPropEval(fn!, p_vec, false))
        else
            _, fn! = Symbolics.build_function(exprs, adapted.species, adapted.parameters,
                                              adapted.iv; expression = Val(false))
            return _CompiledHazards(_ParamBoundPropEval(fn!, p_vec, true))
        end
    end
end

function _build_driven_exit_groups(report::CompilationReport, exit_grouping::Symbol)
    sc = report.structural
    adapted = sc.adapted
    active_driven = Int[]
    for d in sc.driven
        if any(r -> sc.reaction_sources[r] == d, report.active_reactions)
            push!(active_driven, d)
        end
    end
    # Ensure Level-1 class ordering matches l1.classes identically!
    if report.level === :final_size && report.level1 !== nothing
        active_driven = copy(report.level1.classes)
    end

    groups = _DrivenExitGroup[]
    groups_by_class = [Int[] for _ in eachindex(active_driven)]
    thresh_map = _compile_driven_thresholds(report)

    non_inf_roles = _NON_INFECTION_ROLES

    for (c_idx, d_sp) in enumerate(active_driven)
        out_rxs = [r for r in report.active_reactions if sc.reaction_sources[r] == d_sp]
        isempty(out_rxs) && continue

        # Separate reactions carrying generalized `[threshold = Dist]` specs or `@flow` multipliers
        flow_tags = (adapted.system_metadata !== nothing && adapted.system_metadata.flow_spec !== nothing) ?
            Set{Symbol}(keys(adapted.system_metadata.flow_spec.rx_multipliers)) : Set{Symbol}()
        thresh_rxs = Int[]
        flow_only_rxs = Int[]
        poisson_out_rxs = Int[]
        for r in out_rxs
            if haskey(thresh_map, r)
                push!(thresh_rxs, r)
            else
                m = adapted.reactions[r].misc
                if !isempty(flow_tags) && m isa NamedTuple && haskey(m, :sellke_rx) && (m.sellke_rx in flow_tags)
                    push!(flow_only_rxs, r)
                else
                    push!(poisson_out_rxs, r)
                end
            end
        end

        # Classify Poisson infection vs non-infection exits (ADR-003)
        inf_rxs = Int[]
        other_rxs = Int[]
        for r in poisson_out_rxs
            rx = adapted.reactions[r]
            role = _extract_rx_sellke_role(rx.misc)
            if role === :infection || role === :transmission
                push!(inf_rxs, r)
            elseif role !== nothing && (role in non_inf_roles)
                push!(other_rxs, r)
            else
                # Check whether per-capita hazard depends on any species other than d_sp
                vars = Symbolics.get_variables(sc.per_capita_hazards[r])
                depends_other = false
                for (si, sp) in enumerate(adapted.species)
                    if si != d_sp && any(v -> isequal(v, sp), vars)
                        depends_other = true
                        break
                    end
                end
                if depends_other
                    push!(inf_rxs, r)
                else
                    push!(other_rxs, r)
                end
            end
        end

        buckets = Tuple{Symbol, Vector{Int}, Union{Nothing, UnivariateDistribution}}[]
        if exit_grouping === :combined
            if !isempty(poisson_out_rxs)
                kind = (!isempty(inf_rxs) && isempty(other_rxs)) ? :infection : :combined
                push!(buckets, (kind, poisson_out_rxs, nothing))
            end
        else
            if !isempty(inf_rxs)
                push!(buckets, (:infection, inf_rxs, nothing))
            end
            for r in other_rxs
                push!(buckets, (:other, [r], nothing))
            end
        end
        fspec_meta = adapted.system_metadata !== nothing ? adapted.system_metadata.flow_spec : nothing
        function _rx_is_infection_kind(r::Int)::Symbol
            rx = adapted.reactions[r]
            role = _extract_rx_sellke_role(rx.misc)
            if role === :infection || role === :transmission
                return :infection
            elseif role !== nothing && (role in non_inf_roles)
                return :other
            end
            vars = Symbolics.get_variables(sc.per_capita_hazards[r])
            dep_other = any(si != d_sp && any(v -> isequal(v, sp), vars) for (si, sp) in enumerate(adapted.species))
            if !dep_other && fspec_meta !== nothing
                m = rx.misc
                if m isa NamedTuple && haskey(m, :sellke_rx) && haskey(fspec_meta.rx_multipliers, m.sellke_rx)
                    # Pure @flow-driven reactions (e.g., β * V, S --> I) are infections unless explicitly non-infection or sink
                    if sc.reaction_dests[r] !== nothing
                        return :infection
                    end
                    if haskey(fspec_meta.rx_mult_species, m.sellke_rx)
                        src_nm = adapted.species_names[d_sp]
                        dep_other = any(s -> s !== src_nm, fspec_meta.rx_mult_species[m.sellke_rx])
                    end
                end
            end
            return dep_other ? :infection : :other
        end
        for r in flow_only_rxs
            push!(buckets, (_rx_is_infection_kind(r), [r], nothing))
        end
        for r in thresh_rxs
            push!(buckets, (_rx_is_infection_kind(r), [r], thresh_map[r]))
        end

        for (g_loc, (kind, rlist, tdist)) in enumerate(buckets)
            # Group reactions sharing identical net stoichiometry so destination selection
            # matches Level-1 P[a, :] identically (e.g., T5 S+E-->2E and S+I-->E+I).
            outcome_nets = Vector{Pair{Int, Int}}[]
            outcome_dests = Union{Int, Nothing}[]
            outcome_rx_groups = Vector{Int}[]
            for (local_ri, r_idx) in enumerate(rlist)
                net = adapted.reactions[r_idx].net
                dest = sc.reaction_dests[r_idx]
                found = findfirst(==(net), outcome_nets)
                if found === nothing
                    push!(outcome_nets, net)
                    push!(outcome_dests, dest)
                    push!(outcome_rx_groups, [local_ri])
                else
                    push!(outcome_rx_groups[found], local_ri)
                end
            end

            g_id = length(groups) + 1
            push!(groups, _DrivenExitGroup(c_idx, d_sp, g_loc, kind === :infection,
                                           rlist, outcome_nets, outcome_dests, outcome_rx_groups,
                                           tdist))
            push!(groups_by_class[c_idx], g_id)
        end
    end

    return active_driven, groups, groups_by_class
end

struct _DrivenPlan
    active_driven::Vector{Int}
    active_auto::Vector{Int}
    groups::Vector{_DrivenExitGroup}
    groups_by_class::Vector{Vector{Int}}
    driven_to_class_vec::Vector{Int}
    driven_rx_list::Vector{Int}
    driven_rx_pos::Dict{Int, Int}
    grp_rx_pos::Vector{Vector{Int}}
    driven_h_eval::_CompiledHazards
    entry_rxs::Vector{Int}
    entry_eval::_CompiledHazards
    is_auto::BitVector
    max_outcomes::Int
    # Per-driven-reaction heterogeneity metadata (used only when has_het_inf)
    # 0 = evaluate on raw counts u_counts; >0 = catalyst species c (base_eval(u_counts,t)*u_eff[c]);
    # -1 = evaluate per-capita hazard directly on u_eff
    het_rx_mode::Vector{Int}
    driven_het_base_eval::_CompiledHazards
end

function _is_inv_linear_sum(ex, donor_sym)::Bool
    ex_u = Symbolics.unwrap(ex)
    Symbolics.iscall(ex_u) || return false
    op = Symbolics.operation(ex_u)
    args = Symbolics.arguments(ex_u)
    if op === (^) && length(args) == 2
        exp_v = _extract_const_float(args[2])
        exp_v === -1.0 || return false
        base_u = Symbolics.unwrap(args[1])
        Symbolics.iscall(base_u) && Symbolics.operation(base_u) === (+) && return true
    elseif op === (inv) && length(args) == 1
        base_u = Symbolics.unwrap(args[1])
        Symbolics.iscall(base_u) && Symbolics.operation(base_u) === (+) && return true
    end
    return false
end

function _extract_donor_factor(h_ex, donor_sym)
    ok_lin, coeff_ex = _linear_factor_in(h_ex, donor_sym)
    ok_lin && return (true, coeff_ex)
    ex_u = Symbolics.unwrap(h_ex)
    if Symbolics.iscall(ex_u)
        op = Symbolics.operation(ex_u)
        args = Symbolics.arguments(ex_u)
        if op === (/) && length(args) == 2
            ok_num, c_num = _linear_factor_in(args[1], donor_sym)
            if ok_num
                if !_depends_on_var(args[2], donor_sym) ||
                   any(v -> !isequal(Symbolics.unwrap(v), Symbolics.unwrap(donor_sym)), Symbolics.get_variables(args[2]))
                    return (true, c_num / args[2])
                end
            end
        elseif op === (*)
            hit_idx = 0
            hit_coeff = nothing
            for j in eachindex(args)
                aj = args[j]
                if isequal(Symbolics.unwrap(aj), Symbolics.unwrap(donor_sym))
                    hit_idx != 0 && return (false, nothing)
                    hit_idx = j
                    hit_coeff = 1
                else
                    ok_j, cj = _linear_factor_in(aj, donor_sym)
                    if ok_j
                        hit_idx != 0 && return (false, nothing)
                        hit_idx = j
                        hit_coeff = cj
                    end
                end
            end
            if hit_idx != 0
                acc = hit_coeff
                for j in eachindex(args)
                    j == hit_idx && continue
                    if _depends_on_var(args[j], donor_sym) && !_is_inv_linear_sum(args[j], donor_sym)
                        return (false, nothing)
                    end
                    acc = acc * args[j]
                end
                return (true, acc)
            end
        end
    end
    return (false, nothing)
end

function _is_driven_rx_infection(sc::StructuralClassification, adapted::AdaptedSystem, r::Int)::Bool
    d_sp = sc.reaction_sources[r]
    d_sp === nothing && return false
    rx = adapted.reactions[r]
    role = _extract_rx_sellke_role(rx.misc)
    if role === :infection || role === :transmission
        return true
    elseif role !== nothing && (role in _NON_INFECTION_ROLES)
        return false
    end
    vars = Symbolics.get_variables(sc.per_capita_hazards[r])
    dep_other = any(si != d_sp && any(v -> isequal(v, sp), vars) for (si, sp) in enumerate(adapted.species))
    if !dep_other && adapted.system_metadata !== nothing && adapted.system_metadata.flow_spec !== nothing
        fspec_meta = adapted.system_metadata.flow_spec
        m = rx.misc
        if m isa NamedTuple && haskey(m, :sellke_rx) && haskey(fspec_meta.rx_multipliers, m.sellke_rx)
            if sc.reaction_dests[r] !== nothing
                return true
            end
            if haskey(fspec_meta.rx_mult_species, m.sellke_rx)
                src_nm = adapted.species_names[d_sp]
                dep_other = any(s -> s !== src_nm, fspec_meta.rx_mult_species[m.sellke_rx])
            end
        end
    end
    return dep_other
end

function _build_driven_plan(report::CompilationReport, exit_grouping::Symbol)::_DrivenPlan
    sc = report.structural
    adapted = sc.adapted
    n_sp = length(adapted.species)
    active_driven, groups, groups_by_class = _build_driven_exit_groups(report, exit_grouping)
    sus_dists, inf_dists = _get_cached_het_dists(report)
    if exit_grouping === :combined
        for c_idx in eachindex(active_driven)
            d_sp = active_driven[c_idx]
            if sus_dists[d_sp] !== nothing
                has_non_inf = any(groups_by_class[c_idx]) do gid
                    grp = groups[gid]
                    !grp.is_infection_group || any(r_idx -> !_is_driven_rx_infection(sc, adapted, r_idx), grp.rx_idxs)
                end
                if has_non_inf
                    throw(ArgumentError("Cannot use `exit_grouping = :combined` on species `$(adapted.species_names[d_sp])` with `[susceptibility = ...]` heterogeneity when non-infection competing exits exist; use `exit_grouping = :role`."))
                end
            end
        end
    end
    driven_to_class_vec = zeros(Int, n_sp)
    for (idx, d) in enumerate(active_driven)
        driven_to_class_vec[d] = idx
    end
    driven_rx_list = Int[]
    driven_rx_pos = Dict{Int, Int}()
    driven_rx_is_inf = Bool[]
    for grp in groups
        for r_idx in grp.rx_idxs
            if !haskey(driven_rx_pos, r_idx)
                push!(driven_rx_list, r_idx)
                push!(driven_rx_is_inf, grp.is_infection_group || _is_driven_rx_infection(sc, adapted, r_idx))
                driven_rx_pos[r_idx] = length(driven_rx_list)
            end
        end
    end
    grp_rx_pos = [Int[driven_rx_pos[r_idx] for r_idx in grp.rx_idxs] for grp in groups]
    driven_h_exprs = Any[sc.per_capita_hazards[r] for r in driven_rx_list]
    driven_h_eval = _compile_hazard_functions(adapted, driven_h_exprs, report.param_values;
                                              cache_key = driven_rx_list)

    entry_rxs = [r for r in report.active_reactions if sc.reaction_kinds[r] === :entry]
    entry_p_exprs = Any[adapted.reactions[r].propensity_expr for r in entry_rxs]
    entry_key = isempty(entry_rxs) ? nothing : Int[-r for r in entry_rxs]
    entry_eval = _compile_hazard_functions(adapted, entry_p_exprs, report.param_values;
                                           cache_key = entry_key)

    # Heterogeneity- & @infectivity-kernel-aware hazard evaluation plan: keep true counts
    # in denominators and non-infection exits while applying effective infectivity u_eff
    # only to donor factors.
    weighted_donor = BitVector(inf_dists[si] !== nothing for si in 1:n_sp)
    if adapted.system_metadata !== nothing
        for (k_sym, v) in adapted.system_metadata.species_specs
            if v isa InfectivityKernel
                si = findfirst(==(v.species), adapted.species_names)
                si !== nothing && (weighted_donor[si] = true)
            elseif v isa SpeciesSellkeSpec && v.infectivity_kernel !== nothing
                si = findfirst(==(k_sym), adapted.species_names)
                si !== nothing && (weighted_donor[si] = true)
            end
        end
    end
    has_weighted_donor = any(weighted_donor)
    n_drx = length(driven_rx_list)
    het_rx_mode = zeros(Int, n_drx)
    driven_het_base_eval = driven_h_eval
    if has_weighted_donor && n_drx > 0
        het_base_exprs = Vector{Any}(undef, n_drx)
        need_base = false
        dual_idxs = Int[]
        dual_exprs = Any[]
        eff_syms = nothing
        sub_eff_map = nothing
        for k in 1:n_drx
            r_idx = driven_rx_list[k]
            if !driven_rx_is_inf[k]
                het_rx_mode[k] = 0
                het_base_exprs[k] = sc.per_capita_hazards[r_idx]
            else
                rx = adapted.reactions[r_idx]
                src_sp = sc.reaction_sources[r_idx]
                het_subs = Int[]
                if !rx.only_use_rate
                    for (si, st) in rx.substrates
                        if si != src_sp && st == 1 && weighted_donor[si]
                            push!(het_subs, si)
                        end
                    end
                end
                has_weighted_in_rate = let rv = Symbolics.get_variables(rx.rate_expr)
                    any(si -> weighted_donor[si] && any(v -> isequal(v, adapted.species[si]), rv), 1:n_sp)
                end
                if length(het_subs) == 1 && !has_weighted_in_rate
                    c_sp = het_subs[1]
                    het_rx_mode[k] = c_sp
                    # Mass-action per-capita hazard is rate_expr * prod(other substrates) * c_sp
                    # Build base factor without c_sp so denominators see true counts u_counts!
                    base_ex = rx.rate_expr
                    for (si, st) in rx.substrates
                        if si == c_sp
                            continue
                        elseif si == src_sp
                            if st > 1
                                sp_sym = adapted.species[si]
                                for m in 1:(st - 1)
                                    base_ex = base_ex * (sp_sym - m)
                                end
                                if adapted.combinatoric_ratelaws
                                    base_ex = base_ex / factorial(st)
                                end
                            end
                            continue
                        end
                        sp_sym = adapted.species[si]
                        for m in 0:(st - 1)
                            base_ex = base_ex * (m == 0 ? sp_sym : (sp_sym - m))
                        end
                        if adapted.combinatoric_ratelaws && st > 1
                            base_ex = base_ex / factorial(st)
                        end
                    end
                    het_base_exprs[k] = base_ex
                    need_base = true
                else
                    # Also check single-substrate linear-in-donor rate expressions (e.g. `β * I / (S + I + R), S --> I`)
                    # and multi-donor frequency-dependent expressions (e.g. `(β1 * I1 + β2 * I2) / (S + I1 + I2 + R), S --> I`).
                    h_ex = sc.per_capita_hazards[r_idx]
                    h_vars = Symbolics.get_variables(h_ex)
                    w_in_h = [si for si in 1:n_sp if weighted_donor[si] && any(v -> isequal(v, adapted.species[si]), h_vars)]
                    if length(w_in_h) == 1
                        c_sp = w_in_h[1]
                        ok_lin, coeff_ex = _extract_donor_factor(h_ex, adapted.species[c_sp])
                        if ok_lin
                            het_rx_mode[k] = c_sp
                            het_base_exprs[k] = coeff_ex
                            need_base = true
                        else
                            if eff_syms === nothing
                                eff_syms = collect(Symbolics.variables(:__sellke_eff_, 1:n_sp))
                                sub_eff_map = Dict{Any, Any}(adapted.species[si] => eff_syms[si] for si in 1:n_sp if weighted_donor[si])
                            end
                            rew = _rewrite_het_numerator_only(h_ex, sub_eff_map)
                            naive = Symbolics.substitute(h_ex, sub_eff_map)
                            if !isequal(rew, naive)
                                het_rx_mode[k] = -2
                                het_base_exprs[k] = h_ex
                                push!(dual_idxs, k)
                                push!(dual_exprs, rew)
                                need_base = true
                            else
                                het_rx_mode[k] = -1
                                het_base_exprs[k] = h_ex
                            end
                        end
                    elseif length(w_in_h) >= 2
                        if eff_syms === nothing
                            eff_syms = collect(Symbolics.variables(:__sellke_eff_, 1:n_sp))
                            sub_eff_map = Dict{Any, Any}(adapted.species[si] => eff_syms[si] for si in 1:n_sp if weighted_donor[si])
                        end
                        rew = _rewrite_het_numerator_only(h_ex, sub_eff_map)
                        naive = Symbolics.substitute(h_ex, sub_eff_map)
                        if !isequal(rew, naive)
                            het_rx_mode[k] = -2
                            het_base_exprs[k] = h_ex
                            push!(dual_idxs, k)
                            push!(dual_exprs, rew)
                            need_base = true
                        else
                            het_rx_mode[k] = -1
                            het_base_exprs[k] = h_ex
                        end
                    else
                        het_rx_mode[k] = -1
                        het_base_exprs[k] = h_ex
                    end
                end
            end
        end
        if need_base
            # Offset cache key distinctly from standard driven_rx_list
            base_key = vcat(Int[0], driven_rx_list, het_rx_mode)
            base_compiled = _compile_hazard_functions(adapted, het_base_exprs, report.param_values;
                                                      cache_key = base_key)
            if !isempty(dual_idxs)
                p_vec = Float64[report.param_values[p] for p in adapted.parameters]
                dual_fn!, has_p_d = if isempty(adapted.parameters)
                    _, fn! = Symbolics.build_function(dual_exprs, adapted.species, eff_syms, adapted.iv;
                                                      expression = Val(false))
                    (fn!, false)
                else
                    _, fn! = Symbolics.build_function(dual_exprs, adapted.species, eff_syms, adapted.parameters, adapted.iv;
                                                      expression = Val(false))
                    (fn!, true)
                end
                driven_het_base_eval = _CompiledHazards(_DualHetBaseEval(base_compiled.eval!, dual_fn!, dual_idxs, p_vec, has_p_d))
            else
                driven_het_base_eval = base_compiled
            end
        end
    end

    counter_set = Set(sc.counter_indices)
    active_auto = if report.level === :final_size && report.level1 !== nothing
        copy(report.level1.autonomous)
    else
        Int[i for i in 1:n_sp if !(i in counter_set) && driven_to_class_vec[i] == 0]
    end
    is_auto = falses(n_sp)
    for u_idx in active_auto
        is_auto[u_idx] = true
    end
    max_outcomes = isempty(groups) ? 1 : maximum(length(g.outcome_nets) for g in groups)

    return _DrivenPlan(active_driven, active_auto, groups, groups_by_class, driven_to_class_vec,
                       driven_rx_list, driven_rx_pos, grp_rx_pos, driven_h_eval,
                       entry_rxs, entry_eval, is_auto, max_outcomes,
                       het_rx_mode, driven_het_base_eval)
end

function _get_cached_driven_plan(report::CompilationReport, exit_grouping::Symbol)::_DrivenPlan
    c = report.cache
    p = Base.@lock c.lock get(c.driven_plans, exit_grouping, nothing)
    p !== nothing && return p::_DrivenPlan
    return Base.@lock _SYMBOLICS_LOCK begin
        p2 = Base.@lock c.lock get(c.driven_plans, exit_grouping, nothing)
        p2 !== nothing && return p2::_DrivenPlan
        plan = _build_driven_plan(report, exit_grouping)
        Base.@lock c.lock begin
            c.driven_plans[exit_grouping] = plan
        end
        plan
    end
end

# Per-driven-class pool state
mutable struct _DrivenClassPool
    class_idx::Int
    src_sp::Int
    mode::Symbol                      # :lazy_ord or :per_agent
    sus_dist::Union{Nothing, UnivariateDistribution}
    # For :lazy_ord (single exit group, homogeneous susceptibility)
    init_total::Int
    init_rank::Int
    init_Q_next::Float64
    reentry_heap::BinaryMinHeap{Tuple{Float64, Int}}
    reentry_seq::Int
    label_perm::Union{Nothing, Vector{Int}}
    # For :per_agent (heterogeneous susceptibility, multi-exit-group, OR generalized threshold)
    next_agent_id::Int
    active_mask::BitVector            # dense O(1) active indicator indexed by agent_id
    group_is_inf::BitVector           # whether each local exit group is an infection group
    group_thresh_dists::Vector{Union{Nothing, UnivariateDistribution}}
    group_heaps::Vector{BinaryMinHeap{Tuple{Float64, Int}}} # one per group in groups_by_class[class_idx]
    # Dense active-agent swap-remove list (used for O(1) uniform random death in CHV+threshold models)
    track_active_list::Bool
    active_agents::Vector{Int}
    active_pos::Vector{Int}
    # Overflow-safe threshold tracking when α > 0 is tiny enough that e / α == Inf in Float64
    overflow_heaps::Vector{BinaryMinHeap{Tuple{Float64, Int}}}
    overflow_draw::Vector{Dict{Int, Tuple{Float64, Float64}}}
end

@inline function _pool_track_add!(pool::_DrivenClassPool, ag::Int)
    pool.track_active_list || return nothing
    push!(pool.active_agents, ag)
    if ag > length(pool.active_pos)
        resize!(pool.active_pos, ag)
    end
    @inbounds pool.active_pos[ag] = length(pool.active_agents)
    return nothing
end

@inline function _pool_track_remove!(pool::_DrivenClassPool, ag::Int)
    pool.track_active_list || return nothing
    @inbounds pos = pool.active_pos[ag]
    pos == 0 && return nothing
    last_ag = pop!(pool.active_agents)
    if pos <= length(pool.active_agents)
        @inbounds pool.active_agents[pos] = last_ag
        @inbounds pool.active_pos[last_ag] = pos
    end
    @inbounds pool.active_pos[ag] = 0
    return nothing
end

function _init_driven_pools(active_driven::Vector{Int},
                            groups::Vector{_DrivenExitGroup},
                            groups_by_class::Vector{Vector{Int}},
                            u0::Vector{Int},
                            sus_dists::Vector{Union{Nothing, UnivariateDistribution}},
                            noise::AbstractSellkeNoise,
                            equivalence::Symbol;
                            track_active_for_thresh::Bool = false,
                            force_per_agent_species::Set{Int} = Set{Int}(),
                            struct_driven::Union{Nothing, Vector{Int}} = nothing)
    nD = length(active_driven)
    pools = Vector{_DrivenClassPool}(undef, nD)
    for c_idx in 1:nD
        d_sp = active_driven[c_idx]
        noise_c = struct_driven === nothing ? c_idx : something(findfirst(==(d_sp), struct_driven), c_idx)
        g_ids = groups_by_class[c_idx]
        na = u0[d_sp]
        d_sus = sus_dists[d_sp]
        g_is_inf = BitVector(groups[gid].is_infection_group for gid in g_ids)
        g_thresh = Union{Nothing, UnivariateDistribution}[groups[gid].threshold_dist for gid in g_ids]
        has_thresh = any(!isnothing, g_thresh)
        force_pa = d_sp in force_per_agent_species
        if length(g_ids) == 1 && d_sus === nothing && !has_thresh && !force_pa
            q1 = na > 0 ? draw_exp(noise, LANE_Q_ORD, noise_c, 0, 1) / Float64(na) : Inf
            perm = (equivalence === :labelled && na > 0) ? draw_permutation(noise, noise_c, na) : nothing
            pools[c_idx] = _DrivenClassPool(
                noise_c, d_sp, :lazy_ord, nothing,
                na, 0, q1, BinaryMinHeap{Tuple{Float64, Int}}(), 0, perm,
                0, BitVector(), g_is_inf, g_thresh, BinaryMinHeap{Tuple{Float64, Int}}[],
                false, Int[], Int[],
                BinaryMinHeap{Tuple{Float64, Int}}[], Dict{Int, Tuple{Float64, Float64}}[]
            )
        else
            n_loc = length(g_ids)
            active_mask = trues(na)
            bufs = [Vector{Tuple{Float64, Int}}(undef, na) for _ in 1:n_loc]
            ov_bufs = [Tuple{Float64, Int}[] for _ in 1:n_loc]
            ov_draw = [Dict{Int, Tuple{Float64, Float64}}() for _ in 1:n_loc]
            @inbounds for ag in 1:na
                α = d_sus === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_SUS, d_sus, noise_c, 0, ag)
                for g_loc in 1:n_loc
                    td = g_thresh[g_loc]
                    raw_draw = if td !== nothing
                        draw_from_dist(noise, LANE_THRESH, td, pack_entity_id(noise_c, ag), g_loc - 1, 1)
                    else
                        draw_exp(noise, LANE_Q_IND, noise_c, g_loc - 1, ag)
                    end
                    q = g_is_inf[g_loc] ? (α > 0.0 ? raw_draw / α : Inf) : raw_draw
                    if g_is_inf[g_loc] && α > 0.0 && isfinite(raw_draw) &&
                       (isinf(q) || (q == 0.0 && raw_draw > 0.0 && isfinite(α)))
                        key_ov = raw_draw > 0.0 ? (log(raw_draw) - log(α)) : -Inf
                        push!(ov_bufs[g_loc], (key_ov, ag))
                        ov_draw[g_loc][ag] = (raw_draw, α)
                        q = Inf
                    end
                    bufs[g_loc][ag] = (q, ag)
                end
            end
            # O(N) Floyd heapify instead of O(N log N) incremental push!
            g_heaps = [BinaryMinHeap(bufs[g_loc]) for g_loc in 1:n_loc]
            ov_heaps = [BinaryMinHeap(ov_bufs[g_loc]) for g_loc in 1:n_loc]
            do_track = (track_active_for_thresh && has_thresh) || force_pa
            act_agents = do_track ? collect(1:na) : Int[]
            act_pos = do_track ? collect(1:na) : Int[]
            pools[c_idx] = _DrivenClassPool(
                noise_c, d_sp, :per_agent, d_sus,
                na, 0, Inf, BinaryMinHeap{Tuple{Float64, Int}}(), 0, nothing,
                na, active_mask, g_is_inf, g_thresh, g_heaps,
                do_track, act_agents, act_pos,
                ov_heaps, ov_draw
            )
        end
    end
    return pools
end

@inline function _clean_heap!(h::BinaryMinHeap{Tuple{Float64, Int}}, active_mask::BitVector)
    @inbounds while !isempty(h)
        _, ag = first(h)
        if ag <= length(active_mask) && active_mask[ag]
            return
        end
        pop!(h)
    end
end

@inline function _peek_group_threshold(pool::_DrivenClassPool, g_loc::Int)::Float64
    if pool.mode === :lazy_ord
        q1 = pool.init_Q_next
        q2 = isempty(pool.reentry_heap) ? Inf : first(pool.reentry_heap)[1]
        return min(q1, q2)
    else
        h = pool.group_heaps[g_loc]
        _clean_heap!(h, pool.active_mask)
        return isempty(h) ? Inf : first(h)[1]
    end
end

# Non-mutating read-only threshold query for snapshot/solution extraction (E15)
function _peek_group_threshold_readonly(pool::_DrivenClassPool, g_loc::Int)::Float64
    if pool.mode === :lazy_ord
        q1 = pool.init_Q_next
        q2 = isempty(pool.reentry_heap) ? Inf : first(pool.reentry_heap)[1]
        return min(q1, q2)
    else
        h = pool.group_heaps[g_loc]
        mask = pool.active_mask
        n_mask = length(mask)
        best = Inf
        @inbounds for (q, ag) in h.valtree
            if ag <= n_mask && mask[ag] && q < best
                best = q
            end
        end
        return best
    end
end

@inline function _peek_overflow_agent(pool::_DrivenClassPool, g_loc::Int)::Tuple{Int, Float64, Float64}
    pool.mode === :per_agent || return (0, Inf, 0.0)
    isempty(pool.overflow_heaps) && return (0, Inf, 0.0)
    oh = pool.overflow_heaps[g_loc]
    _clean_heap!(oh, pool.active_mask)
    isempty(oh) && return (0, Inf, 0.0)
    _, ag = first(oh)
    e_ov, α_ov = pool.overflow_draw[g_loc][ag]
    return (ag, e_ov, α_ov)
end

function _pop_overflow_individual!(pool::_DrivenClassPool, g_loc::Int)::UInt64
    oh = pool.overflow_heaps[g_loc]
    _clean_heap!(oh, pool.active_mask)
    _, ag = pop!(oh)
    delete!(pool.overflow_draw[g_loc], ag)
    @inbounds pool.active_mask[ag] = false
    _pool_track_remove!(pool, ag)
    return pack_entity_id(pool.class_idx, ag)
end

function _pop_group_individual!(pool::_DrivenClassPool, g_loc::Int, tape::AbstractSellkeNoise)::Tuple{Float64, UInt64}
    if pool.mode === :lazy_ord
        q1 = pool.init_Q_next
        q2 = isempty(pool.reentry_heap) ? Inf : first(pool.reentry_heap)[1]
        if q1 <= q2
            pool.init_rank += 1
            k = pool.init_rank
            label = pool.label_perm === nothing ? k : pool.label_perm[k]
            eid = pack_entity_id(pool.class_idx, label)
            if k < pool.init_total
                ek = draw_exp(tape, LANE_Q_ORD, pool.class_idx, 0, k + 1)
                pool.init_Q_next = q1 + ek / Float64(pool.init_total - k)
            else
                pool.init_Q_next = Inf
            end
            return (q1, eid)
        else
            q_pop, neg_seq = pop!(pool.reentry_heap)
            # Re-entrant individuals use class_id + 10000 to avoid colliding with initial ranks
            eid = pack_entity_id(pool.class_idx + 10000, -neg_seq)
            return (q_pop, eid)
        end
    else
        h = pool.group_heaps[g_loc]
        _clean_heap!(h, pool.active_mask)
        q_pop, ag = pop!(h)
        @inbounds pool.active_mask[ag] = false
        _pool_track_remove!(pool, ag)
        eid = pack_entity_id(pool.class_idx, ag)
        return (q_pop, eid)
    end
end

function _pop_random_active!(pool::_DrivenClassPool, tape::AbstractSellkeNoise, draw_seq::Int,
                             sub_id::Int = 0)::UInt64
    n_act = length(pool.active_agents)
    n_act > 0 || error("Cannot pop random active individual from empty pool.")
    idx = min(n_act, 1 + floor(Int, draw_uniform(tape, LANE_PULSE, pool.class_idx, sub_id, draw_seq) * n_act))
    @inbounds ag = pool.active_agents[idx]
    @inbounds pool.active_mask[ag] = false
    _pool_track_remove!(pool, ag)
    return pack_entity_id(pool.class_idx, ag)
end

# R24-H4 & R24-H13: Rebase a single driven group safely (guarding !isfinite(shift) and !isfinite(q),
# and updating remaining doses for active overflow agents from (Λ_val, Λ_exp)).
function _rebase_pool_group!(pool::_DrivenClassPool, g_loc::Int, g_id::Int,
                             Λ::Vector{Float64},
                             total_Λ::Union{Nothing, Vector{Float64}} = nothing,
                             Λ_val::Union{Nothing, Vector{Float64}} = nothing,
                             Λ_exp::Union{Nothing, Vector{Int}} = nothing)
    shift = Λ[g_id]
    has_me = Λ_val !== nothing && Λ_exp !== nothing
    shift_v = has_me ? Λ_val[g_id] : (isfinite(shift) ? shift : 0.0)
    shift_e = has_me ? Λ_exp[g_id] : 0
    (shift == 0.0 && shift_v == 0.0) && return nothing
    total_Λ !== nothing && (total_Λ[g_id] += shift)
    Λ[g_id] = 0.0
    if has_me
        Λ_val[g_id] = 0.0
        Λ_exp[g_id] = 0
    end
    if pool.mode === :lazy_ord
        if isfinite(pool.init_Q_next)
            pool.init_Q_next = isfinite(shift) ? (pool.init_Q_next - shift) : 0.0
        end
        vt = pool.reentry_heap.valtree
        @inbounds for i in eachindex(vt)
            q, id = vt[i]
            if isfinite(q)
                vt[i] = (isfinite(shift) ? (q - shift) : 0.0, id)
            end
        end
    else
        h = pool.group_heaps[g_loc]
        vt = h.valtree
        mask = pool.active_mask
        n_live = 0
        @inbounds for i in eachindex(vt)
            q, ag = vt[i]
            if isfinite(q)
                vt[i] = (isfinite(shift) ? (q - shift) : 0.0, ag)
            end
            if ag <= length(mask) && mask[ag]
                n_live += 1
            end
        end
        if length(vt) > 32 && 2 * n_live < length(vt)
            live = Vector{Tuple{Float64, Int}}(undef, n_live)
            pos = 0
            @inbounds for i in eachindex(vt)
                q, ag = vt[i]
                if ag <= length(mask) && mask[ag]
                    pos += 1
                    live[pos] = (q, ag)
                end
            end
            pool.group_heaps[g_loc] = BinaryMinHeap(live)
        end
        if !isempty(pool.overflow_heaps) && !isempty(pool.overflow_draw[g_loc]) && shift_v > 0.0
            od = pool.overflow_draw[g_loc]
            ov_live = Tuple{Float64, Int}[]
            dead_keys = Int[]
            for (ag, (e_ov, α_ov)) in od
                if ag <= length(mask) && mask[ag]
                    acc_dose = _fs_safe_prod3_exp(α_ov, shift_v, 1.0, shift_e)
                    e_new = max(0.0, e_ov - acc_dose)
                    od[ag] = (e_new, α_ov)
                    key_new = e_new > 0.0 ? (log(e_new) - log(α_ov)) : -Inf
                    push!(ov_live, (key_new, ag))
                else
                    push!(dead_keys, ag)
                end
            end
            for dk in dead_keys
                delete!(od, dk)
            end
            pool.overflow_heaps[g_loc] = BinaryMinHeap(ov_live)
        end
    end
    return nothing
end

function _insert_reentrant!(pool::_DrivenClassPool, Λ::Vector{Float64},
                            gids::Vector{Int}, tape::AbstractSellkeNoise;
                            total_Λ::Union{Nothing, Vector{Float64}} = nothing,
                            Λ_val::Union{Nothing, Vector{Float64}} = nothing,
                            Λ_exp::Union{Nothing, Vector{Int}} = nothing)::UInt64
    if pool.mode === :lazy_ord
        pool.reentry_seq += 1
        e = draw_exp(tape, LANE_REENTRY, pool.class_idx, 0, pool.reentry_seq)
        gid1 = gids[1]
        if !isfinite(Λ[gid1] + e) && isfinite(e)
            _rebase_pool_group!(pool, 1, gid1, Λ, total_Λ, Λ_val, Λ_exp)
        end
        push!(pool.reentry_heap, (Λ[gid1] + e, -pool.reentry_seq))
        return pack_entity_id(pool.class_idx + 10000, pool.reentry_seq)
    else
        pool.next_agent_id += 1
        ag = pool.next_agent_id
        α = pool.sus_dist === nothing ? 1.0 :
            draw_from_dist(tape, LANE_HET_SUS, pool.sus_dist, pool.class_idx, 0, ag)
        push!(pool.active_mask, true)
        _pool_track_add!(pool, ag)
        @inbounds for g_loc in eachindex(pool.group_heaps)
            td = pool.group_thresh_dists[g_loc]
            raw_draw = if td !== nothing
                draw_from_dist(tape, LANE_THRESH, td, pack_entity_id(pool.class_idx, ag), g_loc - 1, 1)
            else
                draw_exp(tape, LANE_REENTRY, pool.class_idx, g_loc - 1, ag)
            end
            gid = gids[g_loc]
            inc_q = pool.group_is_inf[g_loc] ? (α > 0.0 ? raw_draw / α : Inf) : raw_draw
            is_ov = pool.group_is_inf[g_loc] && α > 0.0 && isfinite(raw_draw) &&
                    (isinf(inc_q) || (inc_q == 0.0 && raw_draw > 0.0 && isfinite(α)))
            if is_ov
                inc_q = Inf
            end
            # R24-H4: Rebase group before inserting when Λ is non-finite, Λ + inc_q overflows, or
            # an overflow-threshold re-entrant enters after nonzero pre-entry pressure Λ > 0!
            need_rebase = (!isfinite(Λ[gid]) && (isfinite(inc_q) || is_ov)) ||
                          (isfinite(inc_q) && !isfinite(Λ[gid] + inc_q)) ||
                          (is_ov && (Λ[gid] > 0.0 || (Λ_val !== nothing && Λ_val[gid] > 0.0)))
            if need_rebase
                _rebase_pool_group!(pool, g_loc, gid, Λ, total_Λ, Λ_val, Λ_exp)
            end
            q = Λ[gid] + inc_q
            if is_ov
                key_ov = raw_draw > 0.0 ? (log(raw_draw) - log(α)) : -Inf
                push!(pool.overflow_heaps[g_loc], (key_ov, ag))
                pool.overflow_draw[g_loc][ag] = (raw_draw, α)
            end
            push!(pool.group_heaps[g_loc], (q, ag))
        end
        return pack_entity_id(pool.class_idx, ag)
    end
end

function _rebase_pools!(pools::Vector{_DrivenClassPool}, groups::Vector{_DrivenExitGroup},
                        groups_by_class::Vector{Vector{Int}}, Λ::Vector{Float64},
                        total_Λ::Vector{Float64},
                        Λ_val::Union{Nothing, Vector{Float64}} = nothing,
                        Λ_exp::Union{Nothing, Vector{Int}} = nothing)
    for (g_id, grp) in enumerate(groups)
        _rebase_pool_group!(pools[grp.class_idx], grp.group_local, g_id, Λ, total_Λ, Λ_val, Λ_exp)
    end
end

# ---------------------------------------------------------------------------
# Core `simulate_individual` implementation (called by `solve(prob, SellkeIndividual())`)
# ---------------------------------------------------------------------------

function _analyze_donor_linearity(report::CompilationReport, groups::Vector{_DrivenExitGroup})
    sc = report.structural
    adapted = sc.adapted
    sps = adapted.species
    plan_dl = _get_cached_driven_plan(report, :per_reaction)
    auto_set = Set(plan_dl.active_auto)
    subs_map = Dict{Any, Any}(p => v for (p, v) in report.param_values)

    shed_species = Set{Int}()
    for r_idx in report.active_reactions
        rx_s = adapted.reactions[r_idx]
        if all(p -> p.second >= 0, rx_s.net) && !isempty(rx_s.net)
            has_sp_dep_entry = !isempty(rx_s.catalysts) ||
                (isempty(rx_s.substrates) && _depends_on_any_species(rx_s.propensity_expr, sps))
            if has_sp_dep_entry
                for (si, dn) in rx_s.net
                    dn > 0 && push!(shed_species, si)
                end
            end
        end
    end

    # Collect species that are destinations of driven infection reactions so we can reject
    # ambiguous driven-source progression (e.g. `σ, E --> I` where `E` is driven due to `E + I --> 2I`).
    inf_dest_species = Set{Int}()
    for grp in groups
        for r_idx in grp.rx_idxs
            (grp.is_infection_group || _is_driven_rx_infection(sc, adapted, r_idx)) || continue
            d_r = sc.reaction_dests[r_idx]
            d_r !== nothing && push!(inf_dest_species, d_r)
        end
    end

    meta = adapted.system_metadata
    lrules = meta === nothing ? nothing : meta.lineage_rules

    rx_donor_sp = Dict{Int, Int}()  # r_idx => donor_sp (0 = external import)
    Base.@lock _SYMBOLICS_LOCK begin
        for grp in groups
            for r_idx in grp.rx_idxs
                if grp.src_sp in inf_dest_species
                    dst_r = sc.reaction_dests[r_idx]
                    if dst_r !== nothing && (dst_r in inf_dest_species || dst_r in auto_set)
                        h_sub0 = Symbolics.substitute(sc.per_capita_hazards[r_idx], subs_map)
                        h_chk0 = _is_symbolically_zero(h_sub0) ? sc.per_capita_hazards[r_idx] : h_sub0
                        vars0 = Symbolics.get_variables(h_chk0)
                        auto_deps0 = [si for (si, sp) in enumerate(sps) if (si in auto_set) && any(v -> isequal(v, sp), vars0)]
                        if isempty(auto_deps0)
                            return (false, rx_donor_sp, "TransmissionTree does not support driven progression reaction `$(adapted.reactions[r_idx].id)` leaving already-infected driven compartment `$(adapted.species_names[grp.src_sp])`.")
                        end
                    end
                end
                (grp.is_infection_group || _is_driven_rx_infection(sc, adapted, r_idx)) || continue
                h_sub = Symbolics.substitute(sc.per_capita_hazards[r_idx], subs_map)
                h_chk = _is_symbolically_zero(h_sub) ? sc.per_capita_hazards[r_idx] : h_sub

                vars = Symbolics.get_variables(h_chk)
                auto_deps = [si for (si, sp) in enumerate(sps) if (si in auto_set) && any(v -> isequal(v, sp), vars)]
                driven_donor_deps = [si for (si, sp) in enumerate(sps) if !(si in auto_set) && si != grp.src_sp && any(v -> isequal(v, sp), vars)]

                # Honor explicit ReMASTER-style `:tag` LineageRule when attached (ADR-010, F37-F39)
                rx_misc = adapted.reactions[r_idx].misc
                rx_tag = (rx_misc isa NamedTuple && haskey(rx_misc, :sellke_rx)) ? Symbol(rx_misc.sellke_rx) : nothing
                lr = (lrules !== nothing && rx_tag !== nothing) ? get(lrules, rx_tag, nothing) : nothing
                if lr !== nothing
                    # F37: Reject non-autonomous driven species in hazard even when a donor tag is present
                    if !isempty(driven_donor_deps)
                        d_nms = [adapted.species_names[si] for si in driven_donor_deps]
                        return (false, rx_donor_sp, "TransmissionTree does not support driven infectious donor species $d_nms in reaction `$(adapted.reactions[r_idx].id)`.")
                    end
                    # F39: Never silently fall through to single-donor heuristic on biparental/non-uniparental rules
                    if lr.donor_species === nothing
                        return (false, rx_donor_sp, "TransmissionTree requires a uniparental donor on infection reaction `$(adapted.reactions[r_idx].id)`; got LineageRule role `:$(lr.role)`.")
                    end
                    # V32 & W31: Verify every retained catalyst continuation preserves species identity and
                    # no non-source reactant is removed (explicit removal of consumed source `S:s` is valid!)
                    src_sym = adapted.species_names[grp.src_sp]
                    if any(a -> a.species !== src_sym, lr.removals) || any(p -> p.first.species !== p.second.species, lr.continuations)
                        return (false, rx_donor_sp, "TransmissionTree does not support identity-changing continuation or non-source removal in LineageRule on reaction `$(adapted.reactions[r_idx].id)`.")
                    end
                    # F38: Verify the declared offspring species matches the net infection destination
                    dst_r = sc.reaction_dests[r_idx]
                    dst_sym = dst_r === nothing ? nothing : adapted.species_names[dst_r]
                    if dst_sym === nothing || length(lr.offspring) != 1 || lr.offspring[1].second.species !== dst_sym
                        return (false, rx_donor_sp, "LineageRule offspring on reaction `$(adapted.reactions[r_idx].id)` does not match net infection destination `$(dst_sym)`.")
                    end
                    d_sp = findfirst(==(lr.donor_species), adapted.species_names)
                    if d_sp === nothing || !(d_sp in auto_set)
                        return (false, rx_donor_sp, "LineageRule declared donor species `$(lr.donor_species)` in reaction `$(adapted.reactions[r_idx].id)` is not an active autonomous species.")
                    elseif d_sp in shed_species
                        return (false, rx_donor_sp, "TransmissionTree does not support indirect environmental-shedding donor `$(adapted.species_names[d_sp])` (reaction `$(adapted.reactions[r_idx].id)`).")
                    end
                    ok_lin, _ = _linear_factor_in(h_chk, sps[d_sp])
                    if ok_lin
                        rx_donor_sp[r_idx] = d_sp
                        continue
                    else
                        return (false, rx_donor_sp, "Reaction `$(adapted.reactions[r_idx].id)` has nonlinear dependence on declared donor species `$(adapted.species_names[d_sp])`.")
                    end
                end

                if !isempty(driven_donor_deps)
                    d_nms = [adapted.species_names[si] for si in driven_donor_deps]
                    return (false, rx_donor_sp, "TransmissionTree does not support driven infectious donor species $d_nms in reaction `$(adapted.reactions[r_idx].id)`.")
                elseif isempty(auto_deps)
                    if grp.src_sp in inf_dest_species
                        return (false, rx_donor_sp, "TransmissionTree does not support driven progression reaction `$(adapted.reactions[r_idx].id)` leaving already-infected driven compartment `$(adapted.species_names[grp.src_sp])`.")
                    end
                    rx_donor_sp[r_idx] = 0
                elseif length(auto_deps) == 1
                    c_sp = auto_deps[1]
                    if c_sp in shed_species
                        return (false, rx_donor_sp, "TransmissionTree does not support indirect environmental-shedding donor `$(adapted.species_names[c_sp])` (reaction `$(adapted.reactions[r_idx].id)`).")
                    end
                    ok_lin, _ = _linear_factor_in(h_chk, sps[c_sp])
                    if ok_lin
                        rx_donor_sp[r_idx] = c_sp
                    else
                        return (false, rx_donor_sp, "Reaction `$(adapted.reactions[r_idx].id)` has nonlinear dependence on donor species `$(adapted.species_names[c_sp])`.")
                    end
                else
                    return (false, rx_donor_sp, "Reaction `$(adapted.reactions[r_idx].id)` mixes multiple donor species $(adapted.species_names[auto_deps]) inside a single reaction.")
                end
            end
        end
    end
    return (true, rx_donor_sp, "")
end

function _get_cached_donor_linearity(report::CompilationReport, groups::Vector{_DrivenExitGroup},
                                     exit_grouping::Symbol)
    c = report.cache
    cached = Base.@lock c.lock begin
        get(c.donor_linearity, exit_grouping, nothing)
    end
    cached !== nothing && return cached::Tuple{Bool, Dict{Int, Int}, String}
    # Global lock order: _SYMBOLICS_LOCK -> c.lock
    return Base.@lock _SYMBOLICS_LOCK begin
        cached2 = Base.@lock c.lock begin
            get(c.donor_linearity, exit_grouping, nothing)
        end
        if cached2 !== nothing
            cached2::Tuple{Bool, Dict{Int, Int}, String}
        else
            res = _analyze_donor_linearity(report, groups)
            Base.@lock c.lock begin
                c.donor_linearity[exit_grouping] = res
            end
            res
        end
    end
end

# Shared structural infectious-seed identification when parametric pruning removes all
# active transmission/entry reactions (e.g., β == 0.0; E08 / F03). Restricts to genuine
# infection reactions (driven reactions carrying a non-driven catalyst or explicit
# donor LineageRule), never pulling unrelated non-infection exits like S --> R into the
# infectious subsystem. Falls back to non-absorbing structural 0 --> dst entries only if
# no catalytic infection reaction exists in the network.
function _structural_infectious_seed_species(sc::StructuralClassification,
                                             active_auto::AbstractVector{Int} = sc.autonomous)::Vector{Int}
    n_sp = length(sc.adapted.species)
    seen = falses(n_sp)
    seeds = Int[]
    auto_set = Set(active_auto)
    driven_set = Set(sc.driven)
    lrules = sc.adapted.system_metadata === nothing ? nothing : sc.adapted.system_metadata.lineage_rules
    has_catalytic_infection = false

    for r_idx in eachindex(sc.adapted.reactions)
        src = sc.reaction_sources[r_idx]
        dst = sc.reaction_dests[r_idx]
        (src !== nothing && (src in driven_set)) || continue
        rx = sc.adapted.reactions[r_idx]

        # Check for non-driven infectious catalysts or explicit donor LineageRule
        is_infection_rx = false
        for (cat_sp, _) in rx.catalysts
            if !(cat_sp in driven_set)
                is_infection_rx = true
                if (cat_sp in auto_set) && !seen[cat_sp]
                    seen[cat_sp] = true
                    push!(seeds, cat_sp)
                end
            end
        end
        if lrules !== nothing && !isempty(lrules) && rx.misc isa Symbol && haskey(lrules, rx.misc)
            lr = lrules[rx.misc]
            if lr.donor_species !== nothing
                d_idx = findfirst(==(lr.donor_species), sc.adapted.species_names)
                if d_idx !== nothing && !(d_idx in driven_set)
                    is_infection_rx = true
                    if (d_idx in auto_set) && !seen[d_idx]
                        seen[d_idx] = true
                        push!(seeds, d_idx)
                    end
                end
            end
        end
        if is_infection_rx
            has_catalytic_infection = true
            if dst !== nothing && dst != src && (dst in auto_set) && !(dst in driven_set) && !seen[dst]
                seen[dst] = true
                push!(seeds, dst)
            end
        end
    end

    if !has_catalytic_infection
        # Pure external-import models with no catalytic transmission: seed from 0 --> dst
        # only when dst has an outgoing autonomous reaction (not a pure absorbing sink).
        has_auto_out = falses(n_sp)
        for r_idx in eachindex(sc.adapted.reactions)
            s = sc.reaction_sources[r_idx]
            if s !== nothing && !(s in driven_set)
                has_auto_out[s] = true
            end
        end
        for r_idx in eachindex(sc.adapted.reactions)
            src = sc.reaction_sources[r_idx]
            dst = sc.reaction_dests[r_idx]
            if src === nothing && dst !== nothing && (dst in auto_set) && !(dst in driven_set) &&
               has_auto_out[dst] && !seen[dst]
                seen[dst] = true
                push!(seeds, dst)
            end
        end
    end
    return seeds
end

function _compute_infectious_subsystem(sc::StructuralClassification,
                                       auto_exits_vec::Vector{Union{Nothing, CompiledAutonomousExit}},
                                       groups::Vector{_DrivenExitGroup},
                                       entry_rxs::Vector{Int},
                                       rx_donor_sp::Dict{Int, Int},
                                       active_auto::AbstractVector{Int} = sc.autonomous)::BitVector
    n_sp = length(sc.adapted.species)
    in_sub = falses(n_sp)
    queue = Int[]
    for sp in values(rx_donor_sp)
        if sp > 0 && !in_sub[sp]
            in_sub[sp] = true
            push!(queue, sp)
        end
    end
    if isempty(queue)
        auto_set = Set(active_auto)
        for grp in groups
            for (oi, d) in enumerate(grp.outcome_dests)
                (grp.is_infection_group || any(li -> haskey(rx_donor_sp, grp.rx_idxs[li]), grp.outcome_rx_groups[oi])) || continue
                if d !== nothing && (d in auto_set) && !in_sub[d]
                    in_sub[d] = true
                    push!(queue, d)
                end
            end
        end
        for r_idx in entry_rxs
            d = sc.reaction_dests[r_idx]
            if d !== nothing && (d in auto_set) && !in_sub[d]
                in_sub[d] = true
                push!(queue, d)
            end
        end
    end
    if isempty(queue)
        for sp in _structural_infectious_seed_species(sc, active_auto)
            if !in_sub[sp]
                in_sub[sp] = true
                push!(queue, sp)
            end
        end
    end
    # Reverse autonomous adjacency: dest -> autonomous predecessors (all exit policies!)
    rev_adj = [Int[] for _ in 1:n_sp]
    for u_idx in active_auto
        spec = auto_exits_vec[u_idx]
        spec === nothing && continue
        for r_idx in spec.rx_idxs
            d = sc.reaction_dests[r_idx]
            if d !== nothing && d != u_idx
                push!(rev_adj[d], u_idx)
            end
        end
        for r_idx in spec.branch_rx_idxs
            d = sc.reaction_dests[r_idx]
            if d !== nothing && d != u_idx
                push!(rev_adj[d], u_idx)
            end
        end
        for r_idx in spec.ext_rx_idxs
            d = sc.reaction_dests[r_idx]
            if d !== nothing && d != u_idx
                push!(rev_adj[d], u_idx)
            end
        end
    end
    head = 1
    while head <= length(queue)
        cur = queue[head]
        head += 1
        for prev in rev_adj[cur]
            if !in_sub[prev]
                in_sub[prev] = true
                push!(queue, prev)
            end
        end
    end
    return in_sub
end

function _eval_driven_hazards_het!(h_buf::Vector{Float64},
                                   h_alt_buf::Vector{Float64},
                                   driven_h_eval::_CompiledHazards,
                                   driven_het_base_eval::_CompiledHazards,
                                   het_rx_mode::Vector{Int},
                                   u_counts::Vector{Float64},
                                   u_eff::Vector{Float64},
                                   t::Float64,
                                   u_eff_exp::Union{Nothing, Vector{Int}} = nothing,
                                   h_exp::Union{Nothing, Vector{Int}} = nothing)
    driven_het_base_eval.eval!(h_buf, u_counts, t)
    h_exp !== nothing && fill!(h_exp, 0)
    need_eff = false
    @inbounds for k in eachindex(het_rx_mode)
        m = het_rx_mode[k]
        if m > 0
            ue_e = u_eff_exp !== nothing ? u_eff_exp[m] : 0
            hb_k = h_buf[k]
            ue_m = u_eff[m]
            if h_exp !== nothing && hb_k > 0.0 && isfinite(hb_k) && ue_m > 0.0 && isfinite(ue_m)
                mv, me = _lr_me_mul(hb_k, 0, ue_m, ue_e)
                fval = _lr_me_to_f64(mv, me)
                if isfinite(fval) && fval > 0.0
                    h_buf[k] = fval
                else
                    h_buf[k] = mv
                    h_exp[k] = me
                end
            elseif ue_e != 0
                h_buf[k] = _scaled_prod_exp(hb_k, ue_m, ue_e)
            else
                h_buf[k] *= ue_m
            end
        elseif m == -1
            need_eff = true
        end
    end
    if need_eff
        ue_eval = (u_eff_exp !== nothing && any(!=(0), u_eff_exp)) ?
            Float64[u_eff_exp[i] == 0 ? u_eff[i] : ldexp(u_eff[i], u_eff_exp[i]) for i in eachindex(u_eff)] :
            u_eff
        driven_h_eval.eval!(h_alt_buf, ue_eval, t)
        @inbounds for k in eachindex(het_rx_mode)
            if het_rx_mode[k] == -1
                h_buf[k] = h_alt_buf[k]
            end
        end
    end
    if driven_het_base_eval.eval! isa _DualHetBaseEval
        ue_eval = (u_eff_exp !== nothing && any(!=(0), u_eff_exp)) ?
            Float64[u_eff_exp[i] == 0 ? u_eff[i] : ldexp(u_eff[i], u_eff_exp[i]) for i in eachindex(u_eff)] :
            u_eff
        _eval_dual_het_entries!(driven_het_base_eval.eval!, h_buf, u_counts, ue_eval, t)
    end
    return h_buf
end

struct _TreeTracker
    rx_donor_sp::Dict{Int, Int}
    in_inf_subsystem::BitVector
    tree_notes::Vector{String}
    fenwick_pools::Dict{Int, _FenwickPool}
    node_of_eid::Dict{UInt64, Int}
    t_node_ids::Vector{Int}
    t_infector::Vector{Int}
    t_inf_time::Vector{Float64}
    t_rec_time::Vector{Float64}
    t_comp::Vector{Symbol}
    t_donor_comp::Vector{Union{Symbol, Nothing}}
    t_eids::Vector{UInt64}
end

function _individual_inner_loop!(
    driven_h_eval::_CompiledHazards{FH},
    driven_het_base_eval::_CompiledHazards{FB},
    entry_eval::_CompiledHazards{FE},
    tree::T,
    l1::L1,
    adapted::AdaptedSystem,
    sc::StructuralClassification,
    plan::_DrivenPlan,
    auto_exits_vec::Vector{Union{Nothing, CompiledAutonomousExit}},
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
    has_het_inf::Bool,
    pools::Vector{_DrivenClassPool},
    event_heap::BinaryMinHeap{_AutoEvent},
    noise::AbstractSellkeNoise,
    u::Vector{Int},
    u_counts::Vector{Float64},
    u_eff::Vector{Float64},
    chronic_u_eff::Vector{Float64},
    raw_sev::Vector{Float64},
    eff_sev::Vector{Float64},
    Λ::Vector{Float64},
    total_Λ::Vector{Float64},
    group_h::Vector{Float64},
    h_buf::Vector{Float64},
    h_alt_buf::Vector{Float64},
    entry_rates::Vector{Float64},
    entry_residuals::Vector{Float64},
    entry_fire_idx::Vector{Int},
    outcome_w::Vector{Float64},
    ts::Vector{Float64},
    us::Vector{Vector{Int}},
    save_grid::Union{Nothing, Vector{Float64}},
    save_cursor::Int,
    save_events::Bool,
    ev_times::Union{Nothing, Vector{Float64}},
    ev_rxs::Union{Nothing, Vector{Int}},
    ev_eids::Union{Nothing, Vector{UInt64}},
    ev_enters::Union{Nothing, Vector{Float64}},
    ev_init_ages::Union{Nothing, Vector{Float64}},
    absorbing_cens::Union{Nothing, Vector{Tuple{Int, Float64, Float64}}},
    track_absorbing::BitVector,
    t::Float64,
    t_end::Float64,
    ev_seq::Int,
    maxevents::Int,
    rebase_every::Int,
    driven_inf_weights::Vector{Dict{UInt64, Float64}},
    u_eff_exp::Vector{Int},
    chronic_u_eff_exp::Vector{Int}
) where {FH, FB, FE, T <: Union{Nothing, _TreeTracker}, L1 <: Union{Nothing, Level1Data}}
    n_sp = length(u)
    groups = plan.groups
    groups_by_class = plan.groups_by_class
    driven_to_class_vec = plan.driven_to_class_vec
    driven_rx_list = plan.driven_rx_list
    grp_rx_pos = plan.grp_rx_pos
    het_rx_mode = plan.het_rx_mode
    entry_rxs = plan.entry_rxs
    is_auto = plan.is_auto
    auto_list = plan.active_auto
    nD = length(plan.active_driven)
    nG = length(groups)
    has_driven_rxs = !isempty(driven_rx_list)
    has_entries = !isempty(entry_rxs)
    track_tree = (T !== Nothing)
    use_l1_B = (L1 !== Nothing)
    const_tol = 1e-12

    n_events = 0
    rebase_count = 0
    min_margin = Inf
    retcode = SciMLBase.ReturnCode.Success
    entry_agent_seq = 0
    reactions = adapted.reactions
    species_names = adapted.species_names
    group_h_scale = ones(Float64, nG)
    h_exp_buf = zeros(Int, length(h_buf))
    Λ_val = zeros(Float64, nG)
    Λ_exp = zeros(Int, nG)

    while t <= t_end
        if !has_het_inf
            @inbounds for i in 1:n_sp
                fv = Float64(u[i])
                u_counts[i] = fv
                u_eff[i] = fv
            end
        else
            @inbounds for i in 1:n_sp
                fv = Float64(u[i])
                u_counts[i] = fv
                if u[i] == 0
                    u_eff[i] = 0.0
                    u_eff_exp[i] = 0
                elseif inf_dists[i] === nothing
                    u_eff[i] = fv
                    u_eff_exp[i] = 0
                end
            end
        end

        # Evaluate per-capita hazards for all driven exit groups
        if use_l1_B
            l1_classes = l1.classes
            l1_inf = l1.infectious
            l1_B = l1.B
            n_inf = length(l1_inf)
            @inbounds for a in 1:nD
                group_h_scale[a] = 1.0
                if u[l1_classes[a]] == 0
                    group_h[a] = 0.0
                else
                    acc = 0.0
                    has_pos_b = false
                    for c_col in 1:n_inf
                        sp_c = l1_inf[c_col]
                        b_c = l1_B[a, c_col]
                        ue_c = u_eff[sp_c]
                        if b_c > 0.0 && ue_c > 0.0
                            has_pos_b = true
                            ue_e = u_eff_exp[sp_c]
                            acc += ue_e == 0 ? (b_c * ue_c) : _scaled_prod_exp(b_c, ue_c, ue_e)
                        end
                    end
                    if !isfinite(acc) || (acc == 0.0 && has_pos_b)
                        e_max = typemin(Int)
                        for c_col in 1:n_inf
                            sp_c = l1_inf[c_col]
                            ue_c = u_eff[sp_c]
                            b_c = l1_B[a, c_col]
                            if ue_c > 0.0 && b_c > 0.0
                                _, eb = frexp(b_c)
                                _, eu = frexp(ue_c)
                                et = eb + eu + u_eff_exp[sp_c]
                                et > e_max && (e_max = et)
                            end
                        end
                        if e_max > typemin(Int)
                            s_tot = 0.0
                            for c_col in 1:n_inf
                                sp_c = l1_inf[c_col]
                                ue_c = u_eff[sp_c]
                                b_c = l1_B[a, c_col]
                                if ue_c > 0.0 && b_c > 0.0
                                    mb, eb = frexp(b_c)
                                    mu, eu = frexp(ue_c)
                                    sh = (eb + eu + u_eff_exp[sp_c]) - e_max
                                    sh >= -1074 && (s_tot += ldexp(mb * mu, sh))
                                end
                            end
                            ms, es = frexp(s_tot)
                            e_tot = e_max + es
                            e1 = clamp(e_tot ÷ 2, -1020, 1023)
                            e2 = e_tot - e1
                            group_h[a] = ldexp(ms, e2)
                            group_h_scale[a] = ldexp(1.0, e1)
                        else
                            group_h[a] = acc
                        end
                    else
                        group_h[a] = acc
                    end
                end
            end
        else
            if has_driven_rxs
                if !has_het_inf
                    driven_h_eval.eval!(h_buf, u_counts, t)
                    fill!(h_exp_buf, 0)
                else
                    _eval_driven_hazards_het!(h_buf, h_alt_buf, driven_h_eval,
                                              driven_het_base_eval, het_rx_mode,
                                              u_counts, u_eff, t, u_eff_exp, h_exp_buf)
                end
            end
            @inbounds for g_id in 1:nG
                group_h_scale[g_id] = 1.0
                grp = groups[g_id]
                if u[grp.src_sp] == 0
                    group_h[g_id] = 0.0
                else
                    acc = 0.0
                    h_max = 0.0
                    any_he = false
                    rpos = grp_rx_pos[g_id]
                    for k in eachindex(rpos)
                        idx_k = rpos[k]
                        hr = h_buf[idx_k]
                        he = h_exp_buf[idx_k]
                        if !isfinite(hr) || hr < -const_tol
                            error("Invalid per-capita hazard $hr for reaction #$(grp.rx_idxs[k]) at t=$t, u=$u.")
                        end
                        if he != 0
                            any_he = true
                        elseif hr > 0.0
                            acc += hr
                            hr > h_max && (h_max = hr)
                        end
                    end
                    if any_he
                        hv, he_tot = 0.0, 0
                        for k in eachindex(rpos)
                            idx_k = rpos[k]
                            hr = h_buf[idx_k]
                            hr > 0.0 && ((hv, he_tot) = _lr_me_add(hv, he_tot, hr, h_exp_buf[idx_k]))
                        end
                        if hv > 0.0
                            e1 = clamp(he_tot ÷ 2, -1020, 1023)
                            e2 = he_tot - e1
                            group_h[g_id] = ldexp(hv, e2)
                            group_h_scale[g_id] = ldexp(1.0, e1)
                        else
                            group_h[g_id] = 0.0
                        end
                    elseif !isfinite(acc) && h_max > 0.0
                        acc_s = 0.0
                        for k in eachindex(rpos)
                            hr = h_buf[rpos[k]]
                            hr > 0.0 && (acc_s += hr / h_max)
                        end
                        group_h[g_id] = acc_s
                        group_h_scale[g_id] = h_max
                    else
                        group_h[g_id] = acc
                    end
                end
            end
        end

        # Evaluate entry channels on raw head counts (not infectivity-weighted u_eff)
        if has_entries
            entry_eval.eval!(entry_rates, u_counts, t)
        end

        # 1. Earliest autonomous event (keep exact scheduled timestamp to avoid t + (T - t) ulp drift)
        t_auto = isempty(event_heap) ? Inf : first(event_heap).time
        dt_auto = isfinite(t_auto) ? max(0.0, t_auto - t) : Inf

        # 2. Earliest driven threshold crossing
        dt_drv = Inf
        g_star = 0
        g_star_is_ov = false
        @inbounds for g_id in 1:nG
            hg = group_h[g_id]
            hg > 0.0 || continue
            grp = groups[g_id]
            pool_g = pools[grp.class_idx]
            q_next = _peek_group_threshold(pool_g, grp.group_local)
            hs = group_h_scale[g_id]
            if isfinite(q_next)
                q_rem_g = max(0.0, q_next - Λ[g_id])
                dt_g = hs == 1.0 ? (q_rem_g / hg) : _fs_div_scaled_denom(q_rem_g, 1.0, hg, hs)
                if dt_g < dt_drv
                    dt_drv = dt_g
                    g_star = g_id
                    g_star_is_ov = false
                end
            end
            # R24-H4: Always check overflow_heaps independently of isfinite(q_next)
            if !isempty(pool_g.overflow_heaps)
                ag_ov, e_ov, α_ov = _peek_overflow_agent(pool_g, grp.group_local)
                if ag_ov != 0
                    acc_dose = Λ_val[g_id] == 0.0 ? 0.0 : _fs_safe_prod3_exp(α_ov, Λ_val[g_id], 1.0, Λ_exp[g_id])
                    e_rem = max(0.0, e_ov - acc_dose)
                    dt_g = _fs_div_scaled_denom(e_rem, α_ov, hg, hs)
                    if dt_g < dt_drv
                        dt_drv = dt_g
                        g_star = g_id
                        g_star_is_ov = true
                    end
                end
            end
        end

        # 3. Earliest spontaneous entry channel firing
        dt_ent = Inf
        e_star = 0
        if has_entries
            @inbounds for k in eachindex(entry_rxs)
                rk = entry_rates[k]
                if !isfinite(rk) || rk < -const_tol
                    error("Invalid entry rate $rk for reaction #$(entry_rxs[k]) at t=$t, u=$u.")
                end
                if rk > 0.0
                    dt_k = entry_residuals[k] / rk
                    if dt_k < dt_ent
                        dt_ent = dt_k
                        e_star = k
                    end
                end
            end
        end

        dt_min = min(dt_auto, dt_drv, dt_ent)
        auto_zero_dwell = !isempty(event_heap) && dt_auto == 0.0 && first(event_heap).time <= first(event_heap).enter_time
        drv_wins = !auto_zero_dwell && g_star != 0 && dt_drv <= dt_auto && dt_drv <= dt_ent
        is_auto_win = !drv_wins && (dt_auto <= dt_ent && !isempty(event_heap))
        t_cand = is_auto_win ? max(t, t_auto) : (t + dt_min)

        # Absorbing state or horizon reached
        if !isfinite(dt_min) || t_cand > t_end
            if isfinite(t_end)
                dt_rem = t_end - t
                if dt_rem > 0.0
                    @inbounds for g_id in 1:nG
                        hg = group_h[g_id]
                        if hg > 0.0
                            hs = group_h_scale[g_id]
                            Λ[g_id] += hs == 1.0 ? (hg * dt_rem) : ((hs * dt_rem) * hg)
                            _fs_add_prod4!(Λ_val, Λ_exp, g_id, hg, hs, dt_rem, 1.0)
                        end
                    end
                    @inbounds for u_idx in auto_list
                        if u[u_idx] > 0
                            raw_sev[u_idx] += Float64(u[u_idx]) * dt_rem
                            eff_sev[u_idx] += _scaled_prod_exp(dt_rem, u_eff[u_idx], u_eff_exp[u_idx])
                        end
                    end
                end
                if save_grid !== nothing
                    while save_cursor <= length(save_grid)
                        push!(ts, save_grid[save_cursor])
                        push!(us, copy(u))
                        save_cursor += 1
                    end
                elseif ts[end] < t_end
                    push!(ts, t_end)
                    push!(us, copy(u))
                end
                t = t_end
            else
                if save_grid !== nothing
                    while save_cursor <= length(save_grid)
                        push!(ts, save_grid[save_cursor])
                        push!(us, copy(u))
                        save_cursor += 1
                    end
                end
            end
            for g_id in 1:nG
                grp = groups[g_id]
                q_next = _peek_group_threshold(pools[grp.class_idx], grp.group_local)
                if isfinite(q_next)
                    min_margin = min(min_margin, abs(q_next - Λ[g_id]))
                end
            end
            break
        end

        t_next = t_cand

        if n_events >= maxevents
            if save_grid !== nothing
                while save_cursor <= length(save_grid) && save_grid[save_cursor] <= t
                    push!(ts, save_grid[save_cursor])
                    push!(us, copy(u))
                    save_cursor += 1
                end
                if isempty(ts) || ts[end] < t
                    push!(ts, t)
                    push!(us, copy(u))
                end
            end
            retcode = SciMLBase.ReturnCode.MaxIters
            break
        end

        # Flush saveat strictly before t_next (drains all tied events at `t` before recording `saveat == t`)
        if save_grid !== nothing
            while save_cursor <= length(save_grid) && save_grid[save_cursor] < t_next
                push!(ts, save_grid[save_cursor])
                push!(us, copy(u))
                save_cursor += 1
            end
        end

        # Advance cumulative pressures, severities, and entry residuals across [t, t_next]
        if dt_min > 0.0
            @inbounds for g_id in 1:nG
                hg = group_h[g_id]
                if hg > 0.0
                    hs = group_h_scale[g_id]
                    Λ[g_id] += hs == 1.0 ? (hg * dt_min) : ((hs * dt_min) * hg)
                    _fs_add_prod4!(Λ_val, Λ_exp, g_id, hg, hs, dt_min, 1.0)
                    if !isfinite(Λ[g_id])
                        grp_ov = groups[g_id]
                        _rebase_pool_group!(pools[grp_ov.class_idx], grp_ov.group_local, g_id, Λ, total_Λ, Λ_val, Λ_exp)
                    end
                end
            end
            @inbounds for u_idx in auto_list
                if u[u_idx] > 0
                    raw_sev[u_idx] += Float64(u[u_idx]) * dt_min
                    eff_sev[u_idx] += _scaled_prod_exp(dt_min, u_eff[u_idx], u_eff_exp[u_idx])
                end
            end
            if has_entries
                @inbounds for k in eachindex(entry_rxs)
                    rk = entry_rates[k]
                    if rk > 0.0
                        val = entry_residuals[k] - rk * dt_min
                        entry_residuals[k] = val < 0.0 ? 0.0 : val
                    end
                end
            end
        end

        t = t_next
        fired_rx = 0
        fired_eid = UInt64(0)
        fired_enter = NaN
        fired_init_age = 0.0

        # Execute winning event (priority: zero-dwell auto < driven <= auto <= entry on exact ties)
        if drv_wins
            grp = groups[g_star]
            pool = pools[grp.class_idx]
            eid = g_star_is_ov ? _pop_overflow_individual!(pool, grp.group_local) :
                                 _pop_group_individual!(pool, grp.group_local, noise)[2]
            fired_eid = eid
            if has_het_inf && inf_dists[grp.src_sp] !== nothing
                w_old = pop!(driven_inf_weights[grp.src_sp], eid, 1.0)
                _sub_u_eff_exact!(u_eff, grp.src_sp, u[grp.src_sp] - 1, w_old, event_heap, chronic_u_eff, driven_inf_weights, nothing, nothing, u_eff_exp, chronic_u_eff_exp)
            end

            n_out = length(grp.outcome_nets)
            out_idx = 1
            h_eval_l1_done = false
            if n_out > 1
                if use_l1_B
                    u_entry = _choose_entry_compartment(noise, @view(l1.P[grp.class_idx, :]), l1.autonomous, eid)
                    n_match = 0
                    first_match = 0
                    for oi in 1:n_out
                        if grp.outcome_dests[oi] == u_entry
                            n_match += 1
                            first_match == 0 && (first_match = oi)
                        end
                    end
                    if n_match == 1
                        out_idx = first_match
                    elseif n_match > 1
                        # R26-H5 / R27-H2: Multiple counter-distinct reactions share canonical destination `u_entry`;
                        # select among them using their relative hazards on dedicated noise sub-coordinate 3
                        # (disjoint from sub_id=1 entry selection and sub_id=2 reaction-label selection).
                        if has_driven_rxs
                            if !has_het_inf
                                driven_h_eval.eval!(h_buf, u_counts, t)
                                fill!(h_exp_buf, 0)
                            else
                                _eval_driven_hazards_het!(h_buf, h_alt_buf, driven_h_eval,
                                                          driven_het_base_eval, het_rx_mode,
                                                          u_counts, u_eff, t, u_eff_exp, h_exp_buf)
                            end
                            h_eval_l1_done = true
                        end
                        rpos = grp_rx_pos[g_star]
                        max_e_o = typemin(Int)
                        for oi in 1:n_out
                            grp.outcome_dests[oi] == u_entry || continue
                            for local_ri in grp.outcome_rx_groups[oi]
                                idx_k = rpos[local_ri]
                                hv = h_buf[idx_k]
                                if hv > 0.0
                                    _, eh = frexp(hv)
                                    et = eh + h_exp_buf[idx_k]
                                    et > max_e_o && (max_e_o = et)
                                end
                            end
                        end
                        for oi in 1:n_out
                            if grp.outcome_dests[oi] != u_entry
                                outcome_w[oi] = 0.0
                                continue
                            end
                            w = 0.0
                            if max_e_o > typemin(Int)
                                for local_ri in grp.outcome_rx_groups[oi]
                                    idx_k = rpos[local_ri]
                                    hv = h_buf[idx_k]
                                    if hv > 0.0
                                        mh, eh = frexp(hv)
                                        sh = (eh + h_exp_buf[idx_k]) - max_e_o
                                        sh >= -1074 && (w += ldexp(mh, sh))
                                    end
                                end
                            end
                            outcome_w[oi] = w
                        end
                        out_idx = sum(@view(outcome_w[1:n_out])) > 0.0 ?
                                  draw_categorical(noise, @view(outcome_w[1:n_out]), eid, 3, 1) : first_match
                    else
                        out_idx = 1
                    end
                else
                    rpos = grp_rx_pos[g_star]
                    max_e_o = typemin(Int)
                    for oi in 1:n_out
                        for local_ri in grp.outcome_rx_groups[oi]
                            idx_k = rpos[local_ri]
                            hv = h_buf[idx_k]
                            if hv > 0.0
                                _, eh = frexp(hv)
                                et = eh + h_exp_buf[idx_k]
                                et > max_e_o && (max_e_o = et)
                            end
                        end
                    end
                    for oi in 1:n_out
                        w = 0.0
                        if max_e_o > typemin(Int)
                            for local_ri in grp.outcome_rx_groups[oi]
                                idx_k = rpos[local_ri]
                                hv = h_buf[idx_k]
                                if hv > 0.0
                                    mh, eh = frexp(hv)
                                    sh = (eh + h_exp_buf[idx_k]) - max_e_o
                                    sh >= -1074 && (w += ldexp(mh, sh))
                                end
                            end
                        end
                        outcome_w[oi] = w
                    end
                    out_idx = draw_categorical(noise, @view(outcome_w[1:n_out]), eid, 1, 1)
                end
            end

            rxs_oi = grp.outcome_rx_groups[out_idx]
            fired_rx = grp.rx_idxs[rxs_oi[1]]
            net = grp.outcome_nets[out_idx]
            dest = grp.outcome_dests[out_idx]

            # Cause-conditioned donor attribution BEFORE mutating u/fenwick_pools (LANE_DONOR only!)
            donor_nid = 0
            donor_sp = 0
            is_inf_out = false
            rx_picked_by_tree = false
            if track_tree && dest !== nothing && is_auto[dest] && tree.in_inf_subsystem[dest]
                rx_cands = rxs_oi
                if grp.is_infection_group || any(li -> haskey(tree.rx_donor_sp, grp.rx_idxs[li]), rx_cands)
                    if use_l1_B && has_driven_rxs && !h_eval_l1_done
                        if !has_het_inf
                            driven_h_eval.eval!(h_buf, u_counts, t)
                            fill!(h_exp_buf, 0)
                        else
                            _eval_driven_hazards_het!(h_buf, h_alt_buf, driven_h_eval,
                                                      driven_het_base_eval, het_rx_mode,
                                                      u_counts, u_eff, t, u_eff_exp, h_exp_buf)
                        end
                        h_eval_l1_done = true
                    end
                    rpos = grp_rx_pos[g_star]
                    chosen_r = if length(rx_cands) == 1
                        grp.rx_idxs[rx_cands[1]]
                    else
                        max_e_d = typemin(Int)
                        for local_ri in rx_cands
                            idx_k = rpos[local_ri]
                            hv = h_buf[idx_k]
                            if hv > 0.0
                                _, eh = frexp(hv)
                                et = eh + h_exp_buf[idx_k]
                                et > max_e_d && (max_e_d = et)
                            end
                        end
                        tot_w = 0.0
                        if max_e_d > typemin(Int)
                            for local_ri in rx_cands
                                idx_k = rpos[local_ri]
                                hv = h_buf[idx_k]
                                if hv > 0.0
                                    mh, eh = frexp(hv)
                                    sh = (eh + h_exp_buf[idx_k]) - max_e_d
                                    sh >= -1074 && (tot_w += ldexp(mh, sh))
                                end
                            end
                        end
                        u_r = draw_uniform(noise, LANE_DONOR, n_events + 1, 0, 1) * tot_w
                        acc_w = 0.0
                        picked = grp.rx_idxs[rx_cands[end]]
                        if max_e_d > typemin(Int) && tot_w > 0.0
                            for local_ri in rx_cands
                                idx_k = rpos[local_ri]
                                hv = h_buf[idx_k]
                                hv > 0.0 || continue
                                mh, eh = frexp(hv)
                                sh = (eh + h_exp_buf[idx_k]) - max_e_d
                                w_i = sh >= -1074 ? ldexp(mh, sh) : 0.0
                                w_i > 0.0 || continue
                                acc_w += w_i
                                if u_r <= acc_w
                                    picked = grp.rx_idxs[local_ri]
                                    break
                                end
                            end
                        end
                        picked
                    end
                    fired_rx = chosen_r
                    rx_picked_by_tree = true
                    if grp.is_infection_group || haskey(tree.rx_donor_sp, chosen_r)
                        is_inf_out = true
                        donor_sp = get(tree.rx_donor_sp, chosen_r, 0)
                        if donor_sp > 0 && haskey(tree.fenwick_pools, donor_sp)
                            u_d = draw_uniform(noise, LANE_DONOR, n_events + 1, 1, 1)
                            donor_nid = _fenwick_sample(tree.fenwick_pools[donor_sp], u_d)
                        end
                    end
                end
            end
            if save_events && !rx_picked_by_tree && length(rxs_oi) > 1
                if use_l1_B && has_driven_rxs && !h_eval_l1_done
                    if !has_het_inf
                        driven_h_eval.eval!(h_buf, u_counts, t)
                        fill!(h_exp_buf, 0)
                    else
                        _eval_driven_hazards_het!(h_buf, h_alt_buf, driven_h_eval,
                                                  driven_het_base_eval, het_rx_mode,
                                                  u_counts, u_eff, t, u_eff_exp, h_exp_buf)
                    end
                end
                fired_rx = _pick_fired_rx(noise, grp, rxs_oi, grp_rx_pos[g_star], h_buf, eid, out_idx, h_exp_buf)
            end

            # Apply atomic net stoichiometry (checked against Int overflow)
            _checked_apply_net!(u, net)

            if dest !== nothing
                if is_auto[dest]
                    spec = auto_exits_vec[dest]
                    if !has_het_inf
                        ι = 1.0
                    else
                        d_inf = inf_dists[dest]
                        if d_inf === nothing
                            ι = 1.0
                        else
                            ι = draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                            _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι)
                        end
                    end
                    if track_tree && is_inf_out && tree.in_inf_subsystem[dest]
                        nid = length(tree.t_node_ids) + 1
                        push!(tree.t_node_ids, nid)
                        push!(tree.t_infector, donor_nid)
                        push!(tree.t_inf_time, t)
                        push!(tree.t_rec_time, Inf)
                        push!(tree.t_comp, species_names[dest])
                        push!(tree.t_donor_comp, donor_sp > 0 ? species_names[donor_sp] : nothing)
                        push!(tree.t_eids, eid)
                        tree.node_of_eid[eid] = nid
                        _fenwick_insert!(tree.fenwick_pools[dest], nid, ι)
                    end
                    if spec !== nothing && spec.policy !== :absorbing
                        τ, u_next, rx_next = _sample_autonomous_hop_at(noise, spec, eid, 1, t)
                        if isfinite(τ)
                            ev_seq += 1
                            push!(event_heap, _AutoEvent(t + τ, ev_seq, eid, dest, u_next, rx_next, 1, ι, t))
                        else
                            if has_het_inf && inf_dists[dest] !== nothing
                                _add_u_eff_scaled!(chronic_u_eff, chronic_u_eff_exp, dest, ι)
                            end
                            if save_events && track_absorbing[dest]
                                push!(absorbing_cens::Vector{Tuple{Int, Float64, Float64}}, (dest, t, 0.0))
                            end
                        end
                    elseif save_events && track_absorbing[dest]
                        push!(absorbing_cens::Vector{Tuple{Int, Float64, Float64}}, (dest, t, 0.0))
                    end
                else
                    dest_c = driven_to_class_vec[dest]
                    if dest_c != 0
                        eid_d = _insert_reentrant!(pools[dest_c], Λ, groups_by_class[dest_c], noise;
                                                   total_Λ = total_Λ, Λ_val = Λ_val, Λ_exp = Λ_exp)
                        if has_het_inf && inf_dists[dest] !== nothing
                            ι_d = draw_from_dist(noise, LANE_HET_INF, inf_dists[dest], eid_d, dest, 1)
                            driven_inf_weights[dest][eid_d] = ι_d
                            _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι_d)
                        end
                    end
                end
            end

        elseif dt_auto <= dt_ent && !isempty(event_heap)
            ev = pop!(event_heap)
            fired_rx = ev.rx_idx
            fired_eid = ev.entity_id
            fired_enter = ev.enter_time - ev.init_age
            fired_init_age = ev.init_age
            rx = reactions[fired_rx]
            _checked_apply_net!(u, rx.net)
            if has_het_inf && inf_dists[ev.src_u] !== nothing
                _sub_u_eff_exact!(u_eff, ev.src_u, u[ev.src_u], ev.infectivity, event_heap, chronic_u_eff, driven_inf_weights, nothing, nothing, u_eff_exp, chronic_u_eff_exp)
            end

            ev_nid = 0
            if track_tree
                ev_nid = get(tree.node_of_eid, ev.entity_id, 0)
                if ev_nid > 0 && haskey(tree.fenwick_pools, ev.src_u)
                    _fenwick_remove!(tree.fenwick_pools[ev.src_u], ev_nid)
                end
            end

            dest = ev.dest_v
            if dest != 0
                if is_auto[dest]
                    spec = auto_exits_vec[dest]
                    if !has_het_inf
                        ι = 1.0
                    else
                        d_inf = inf_dists[dest]
                        if d_inf === nothing
                            ι = 1.0
                        else
                            ι = draw_from_dist(noise, LANE_HET_INF, d_inf, ev.entity_id, dest, 1)
                            _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι)
                        end
                    end
                    if track_tree && ev_nid > 0
                        if tree.in_inf_subsystem[dest]
                            _fenwick_insert!(tree.fenwick_pools[dest], ev_nid, ι)
                        else
                            tree.t_rec_time[ev_nid] = t
                            delete!(tree.node_of_eid, ev.entity_id)
                        end
                    end
                    if spec !== nothing && spec.policy !== :absorbing
                        next_hop = ev.hop_step + 1
                        τ, u_next, rx_next = _sample_autonomous_hop_at(noise, spec, ev.entity_id, next_hop, t)
                        if isfinite(τ)
                            ev_seq += 1
                            push!(event_heap, _AutoEvent(t + τ, ev_seq, ev.entity_id, dest, u_next, rx_next, next_hop, ι, t))
                        else
                            if has_het_inf && inf_dists[dest] !== nothing
                                _add_u_eff_scaled!(chronic_u_eff, chronic_u_eff_exp, dest, ι)
                            end
                            if save_events && track_absorbing[dest]
                                push!(absorbing_cens::Vector{Tuple{Int, Float64, Float64}}, (dest, t, 0.0))
                            end
                        end
                    elseif save_events && track_absorbing[dest]
                        push!(absorbing_cens::Vector{Tuple{Int, Float64, Float64}}, (dest, t, 0.0))
                    end
                else
                    if track_tree && ev_nid > 0
                        tree.t_rec_time[ev_nid] = t
                        delete!(tree.node_of_eid, ev.entity_id)
                    end
                    dest_c = driven_to_class_vec[dest]
                    if dest_c != 0
                        eid_d = _insert_reentrant!(pools[dest_c], Λ, groups_by_class[dest_c], noise;
                                                   total_Λ = total_Λ, Λ_val = Λ_val, Λ_exp = Λ_exp)
                        if has_het_inf && inf_dists[dest] !== nothing
                            ι_d = draw_from_dist(noise, LANE_HET_INF, inf_dists[dest], eid_d, dest, 1)
                            driven_inf_weights[dest][eid_d] = ι_d
                            _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι_d)
                        end
                    end
                end
            else
                if track_tree && ev_nid > 0
                    tree.t_rec_time[ev_nid] = t
                    delete!(tree.node_of_eid, ev.entity_id)
                end
            end

        else
            # Spontaneous entry channel firing (∅ --> X)
            r_idx = entry_rxs[e_star]
            fired_rx = r_idx
            rx = reactions[r_idx]
            _checked_apply_net!(u, rx.net)
            entry_fire_idx[e_star] += 1
            entry_residuals[e_star] = draw_exp(noise, LANE_CHANNEL, r_idx, 0, entry_fire_idx[e_star])

            dest = sc.reaction_dests[r_idx]
            if dest !== nothing
                dest_c = driven_to_class_vec[dest]
                if dest_c != 0
                    eid_d = _insert_reentrant!(pools[dest_c], Λ, groups_by_class[dest_c], noise;
                                               total_Λ = total_Λ, Λ_val = Λ_val, Λ_exp = Λ_exp)
                    if has_het_inf && inf_dists[dest] !== nothing
                        ι_d = draw_from_dist(noise, LANE_HET_INF, inf_dists[dest], eid_d, dest, 1)
                        driven_inf_weights[dest][eid_d] = ι_d
                        _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι_d)
                    end
                elseif is_auto[dest]
                    entry_agent_seq += 1
                    eid = pack_entity_id(20000, entry_agent_seq)
                    spec = auto_exits_vec[dest]
                    if !has_het_inf
                        ι = 1.0
                    else
                        d_inf = inf_dists[dest]
                        if d_inf === nothing
                            ι = 1.0
                        else
                            ι = draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                            _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι)
                        end
                    end
                    if track_tree && tree.in_inf_subsystem[dest]
                        nid = length(tree.t_node_ids) + 1
                        push!(tree.t_node_ids, nid)
                        push!(tree.t_infector, 0)
                        push!(tree.t_inf_time, t)
                        push!(tree.t_rec_time, Inf)
                        push!(tree.t_comp, species_names[dest])
                        push!(tree.t_donor_comp, nothing)
                        push!(tree.t_eids, eid)
                        tree.node_of_eid[eid] = nid
                        _fenwick_insert!(tree.fenwick_pools[dest], nid, ι)
                    end
                    if spec !== nothing && spec.policy !== :absorbing
                        τ, u_next, rx_next = _sample_autonomous_hop_at(noise, spec, eid, 1, t)
                        if isfinite(τ)
                            ev_seq += 1
                            push!(event_heap, _AutoEvent(t + τ, ev_seq, eid, dest, u_next, rx_next, 1, ι, t))
                        else
                            if has_het_inf && inf_dists[dest] !== nothing
                                _add_u_eff_scaled!(chronic_u_eff, chronic_u_eff_exp, dest, ι)
                            end
                            if save_events && track_absorbing[dest]
                                push!(absorbing_cens::Vector{Tuple{Int, Float64, Float64}}, (dest, t, 0.0))
                            end
                        end
                    elseif save_events && track_absorbing[dest]
                        push!(absorbing_cens::Vector{Tuple{Int, Float64, Float64}}, (dest, t, 0.0))
                    end
                end
            end
        end

        n_events += 1
        if save_events
            push!(ev_times::Vector{Float64}, t)
            push!(ev_rxs::Vector{Int}, fired_rx)
            push!(ev_eids::Vector{UInt64}, fired_eid)
            push!(ev_enters::Vector{Float64}, fired_enter)
            push!(ev_init_ages::Vector{Float64}, fired_init_age)
        end

        if save_grid === nothing
            push!(ts, t)
            push!(us, copy(u))
        end

        if n_events % rebase_every == 0
            _rebase_pools!(pools, groups, groups_by_class, Λ, total_Λ, Λ_val, Λ_exp)
            if has_het_inf
                # Recompute non-absorbing heterogeneous u_eff from active event_heap + chronic occupants to eliminate subtraction drift
                for u_idx in auto_list
                    spec = auto_exits_vec[u_idx]
                    if inf_dists[u_idx] !== nothing && spec !== nothing && spec.policy !== :absorbing
                        u_eff[u_idx] = 0.0
                        u_eff_exp[u_idx] = 0
                        _add_u_eff_scaled_pair!(u_eff, u_eff_exp, u_idx, chronic_u_eff[u_idx], chronic_u_eff_exp[u_idx])
                    end
                end
                for ev_i in event_heap.valtree
                    if inf_dists[ev_i.src_u] !== nothing
                        spec = auto_exits_vec[ev_i.src_u]
                        if spec !== nothing && spec.policy !== :absorbing
                            _add_u_eff_scaled!(u_eff, u_eff_exp, ev_i.src_u, ev_i.infectivity)
                        end
                    end
                end
            end
            rebase_count += 1
        end
    end

    return (n_events = n_events, rebase_count = rebase_count, min_margin = min_margin, retcode = retcode)
end

function _simulate_individual(report::CompilationReport,
                              u0::Vector{Int},
                              tspan::Tuple{Float64, Float64},
                              alg::SellkeIndividual;
                              noise::AbstractSellkeNoise,
                              saveat = nothing,
                              save_events::Bool = false,
                              save_transmission_tree::Bool = false,
                              maxevents::Int = 10_000_000,
                              initial_condition = :fresh,
                              exit_grouping::Symbol = :role)
    sc = report.structural
    adapted = sc.adapted
    validate_initial_history(initial_condition, adapted, u0)

    if !adapted.is_autonomous || any(rx -> rx.time_dependent, adapted.reactions)
        throw(ArgumentError("SellkeIndividual supports autonomous models only; use `SellkeHybrid()` for time-dependent hazards."))
    end
    if _has_infectivity_kernels(adapted)
        throw(ArgumentError("SellkeIndividual does not support age-of-infection `@infectivity` kernels; use `SellkeHybrid()` / `SellkeRenewal()` or `SellkeDiscrete()`."))
    end
    if report.level === :rtc || report.level === :unsupported
        throw(ArgumentError("SellkeIndividual requires a `:final_size` or `:trajectory` model; got `:$(report.level)`. Use SellkeRTC() for `:rtc` count-level models. Reasons: $(join(report.reasons, "; "))"))
    end

    t0, t_end = tspan
    (isfinite(t0) && t_end >= t0) ||
        throw(ArgumentError("Invalid tspan ($t0, $t_end): requires finite t0 and t_end >= t0 (t_end = Inf allowed for extinction runs)."))

    n_sp = length(adapted.species)
    length(u0) == n_sp || throw(ArgumentError("u0 length mismatch."))
    all(>=(0), u0) || throw(ArgumentError("Initial species counts must be non-negative integers."))

    # Warn if parameter N != sum(u0) on conserved system
    if !isempty(adapted.conservation_laws)
        n_idx = findfirst(==(:N), adapted.parameter_names)
        if n_idx !== nothing
            N_val = report.param_values[adapted.parameters[n_idx]]
            if isfinite(N_val) && isapprox(N_val, round(N_val)) && round(N_val) != Float64(sum(u0))
                @warn "Parameter `N` ($N_val) does not match sum(u0) ($(sum(u0))) on a model with conservation laws."
            end
        end
    end

    auto_exits_vec = _get_cached_auto_exits_vec(report)
    sus_dists, inf_dists = _get_cached_het_dists(report)
    has_het_inf = any(!isnothing, inf_dists)
    plan = _get_cached_driven_plan(report, exit_grouping)
    active_driven = plan.active_driven
    groups = plan.groups
    groups_by_class = plan.groups_by_class
    driven_rx_list = plan.driven_rx_list
    entry_rxs = plan.entry_rxs

    h_buf = Vector{Float64}(undef, length(driven_rx_list))
    h_alt_buf = has_het_inf ? Vector{Float64}(undef, length(driven_rx_list)) : Float64[]
    entry_rates = Vector{Float64}(undef, length(entry_rxs))
    entry_residuals = isempty(entry_rxs) ? Float64[] :
        Float64[draw_exp(noise, LANE_CHANNEL, entry_rxs[k], 0, 1) for k in eachindex(entry_rxs)]
    entry_fire_idx = isempty(entry_rxs) ? Int[] : ones(Int, length(entry_rxs))

    # State vectors
    u = copy(u0)
    u_counts = Vector{Float64}(undef, n_sp)
    u_eff = Vector{Float64}(undef, n_sp)
    u_eff_exp = zeros(Int, n_sp)
    chronic_u_eff = zeros(Float64, n_sp)
    chronic_u_eff_exp = zeros(Int, n_sp)
    @inbounds for i in 1:n_sp
        fv = Float64(u0[i])
        u_counts[i] = fv
        u_eff[i] = fv
    end
    if has_het_inf
        for u_idx in 1:n_sp
            if inf_dists[u_idx] !== nothing
                u_eff[u_idx] = 0.0
            end
        end
    end

    raw_sev = zeros(Float64, n_sp)
    eff_sev = zeros(Float64, n_sp)

    # 1. Initialize driven class pools (force :per_agent on driven species carrying [infectivity])
    nD = length(active_driven)
    nG = length(groups)
    Λ = zeros(Float64, nG)
    total_Λ = zeros(Float64, nG)
    group_h = zeros(Float64, nG)
    fpa_set = alg.force_per_agent ? Set(active_driven) : Set{Int}()
    driven_inf_weights = [Dict{UInt64, Float64}() for _ in 1:n_sp]
    if has_het_inf
        for d_sp in active_driven
            if inf_dists[d_sp] !== nothing
                push!(fpa_set, d_sp)
            end
        end
    end
    pools = _init_driven_pools(active_driven, groups, groups_by_class, u0, sus_dists, noise, report.equivalence;
                               force_per_agent_species = fpa_set,
                               struct_driven = sc.driven)
    if has_het_inf
        for c_idx in 1:nD
            d_sp = active_driven[c_idx]
            d_inf = inf_dists[d_sp]
            d_inf === nothing && continue
            nc_pool = pools[c_idx].class_idx
            for ag in 1:u0[d_sp]
                eid_ag = pack_entity_id(nc_pool, ag)
                ι_ag = draw_from_dist(noise, LANE_HET_INF, d_inf, eid_ag, d_sp, 1)
                driven_inf_weights[d_sp][eid_ag] = ι_ag
                _add_u_eff_scaled!(u_eff, u_eff_exp, d_sp, ι_ag)
            end
        end
    end

    # Optional TransmissionTree tracking (allocated only when requested!)
    tree = nothing
    if save_transmission_tree
        ok_lin, rx_donor_sp_raw, why = _get_cached_donor_linearity(report, groups, exit_grouping)
        if ok_lin
            rx_donor_sp = copy(rx_donor_sp_raw)
            in_inf_sub = _compute_infectious_subsystem(sc, auto_exits_vec, groups, entry_rxs, rx_donor_sp, plan.active_auto)
            lrules_chk = adapted.system_metadata === nothing ? nothing : adapted.system_metadata.lineage_rules
            incompatible_tree_reason = nothing
            for grp in groups
                in_inf_sub[grp.src_sp] && continue
                src_sym_g = adapted.species_names[grp.src_sp]
                for r_idx in grp.rx_idxs
                    haskey(rx_donor_sp, r_idx) && continue
                    d_r = sc.reaction_dests[r_idx]
                    if d_r !== nothing && in_inf_sub[d_r]
                        # V33: Validate explicit LineageRules on every reaction entering the infectious subsystem,
                        # including reactions annotated with non-infection roles such as `[sellke_role = :birth]`.
                        rx_m = adapted.reactions[r_idx].misc
                        r_tag = (rx_m isa NamedTuple && haskey(rx_m, :sellke_rx)) ? Symbol(rx_m.sellke_rx) : nothing
                        lr_e = (lrules_chk !== nothing && r_tag !== nothing) ? get(lrules_chk, r_tag, nothing) : nothing
                        if lr_e !== nothing
                            if lr_e.role === :biparental_birth || !isempty(lr_e.offspring) ||
                               any(a -> a.species !== src_sym_g, lr_e.removals) ||
                               any(p -> p.first.species !== p.second.species, lr_e.continuations)
                                incompatible_tree_reason = "TransmissionTree does not support LineageRule (role `:$(lr_e.role)`) on reaction `$(adapted.reactions[r_idx].id)` entering infectious compartment `$(adapted.species_names[d_r])`."
                                break
                            end
                        end
                        rx_donor_sp[r_idx] = 0
                    end
                end
                incompatible_tree_reason !== nothing && break
            end
            # W29: Validate active net-entry reactions (`entry_rxs`) creating individuals in `in_inf_sub`
            if incompatible_tree_reason === nothing && lrules_chk !== nothing
                for r_idx in entry_rxs
                    arx = adapted.reactions[r_idx]
                    enters_inf = any(p -> p.second > 0 && in_inf_sub[p.first], arx.net)
                    enters_inf || continue
                    rx_m = arx.misc
                    r_tag = (rx_m isa NamedTuple && haskey(rx_m, :sellke_rx)) ? Symbol(rx_m.sellke_rx) : nothing
                    lr_e = r_tag === nothing ? nothing : get(lrules_chk, r_tag, nothing)
                    if lr_e !== nothing
                        if lr_e.role === :biparental_birth || !isempty(lr_e.offspring) ||
                           !isempty(lr_e.removals) || any(p -> p.first.species !== p.second.species, lr_e.continuations)
                            incompatible_tree_reason = "TransmissionTree does not support LineageRule (role `:$(lr_e.role)`) on net-entry reaction `$(arx.id)` entering the infectious subsystem."
                            break
                        end
                    end
                end
            end
            # W30: Validate autonomous transitions inside `in_inf_sub` (node transfer requires identity-preserving continuation)
            if incompatible_tree_reason === nothing && lrules_chk !== nothing
                for u_idx in plan.active_auto
                    in_inf_sub[u_idx] || continue
                    spec_u = auto_exits_vec[u_idx]
                    spec_u === nothing && continue
                    src_sym_u = adapted.species_names[u_idx]
                    for rx_list in (spec_u.rx_idxs, spec_u.branch_rx_idxs, spec_u.ext_rx_idxs)
                        for r_idx in rx_list
                            d_r = sc.reaction_dests[r_idx]
                            (d_r !== nothing && in_inf_sub[d_r]) || continue
                            dst_sym_u = adapted.species_names[d_r]
                            arx = adapted.reactions[r_idx]
                            rx_m = arx.misc
                            r_tag = (rx_m isa NamedTuple && haskey(rx_m, :sellke_rx)) ? Symbol(rx_m.sellke_rx) : nothing
                            lr_a = r_tag === nothing ? nothing : get(lrules_chk, r_tag, nothing)
                            if lr_a !== nothing
                                has_valid_cont = any(p -> p.first.species === src_sym_u && p.second.species === dst_sym_u, lr_a.continuations)
                                if !has_valid_cont || !isempty(lr_a.removals) || !isempty(lr_a.offspring)
                                    incompatible_tree_reason = "TransmissionTree does not support autonomous transition `$(arx.id)` with LineageRule (role `:$(lr_a.role)`) that removes or does not continue `$src_sym_u => $dst_sym_u`."
                                    break
                                end
                            end
                        end
                        incompatible_tree_reason !== nothing && break
                    end
                    incompatible_tree_reason !== nothing && break
                end
            end
            if incompatible_tree_reason !== nothing
                @warn "TransmissionTree disabled (returning `nothing`): $incompatible_tree_reason"
            else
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
            end
        else
            @warn "TransmissionTree disabled (returning `nothing`): $why"
        end
    end

    # Track absorbing occupants for EventLedger.censored_sojourns only on compartments with structural exits
    track_absorbing = falses(n_sp)
    for r in eachindex(adapted.reactions)
        s_r = sc.reaction_sources[r]
        if s_r !== nothing
            track_absorbing[s_r] = true
        end
    end
    absorbing_cens = save_events ? Tuple{Int, Float64, Float64}[] : nothing

    # 2. Initialize autonomous founders in event_heap (exact same entity IDs as SellkeFinalSize!)
    struct_driven_set = Set(sc.driven)
    event_heap = BinaryMinHeap{_AutoEvent}()
    ev_seq = 0
    founder_seq = 0
    auto_init_order = plan.active_auto
    for u_idx in auto_init_order
        spec = auto_exits_vec[u_idx]
        if _should_skip_pruned_driven_founder(u_idx, struct_driven_set, spec, has_het_inf && inf_dists[u_idx] !== nothing)
            if tree !== nothing && tree.in_inf_subsystem[u_idx]
                s_cls = something(findfirst(==(u_idx), sc.driven), 1)
                for occ_idx in 1:u0[u_idx]
                    eid_pd = pack_entity_id(s_cls, occ_idx)
                    nid = length(tree.t_node_ids) + 1
                    push!(tree.t_node_ids, nid)
                    push!(tree.t_infector, 0)
                    push!(tree.t_inf_time, t0)
                    push!(tree.t_rec_time, Inf)
                    push!(tree.t_comp, adapted.species_names[u_idx])
                    push!(tree.t_donor_comp, nothing)
                    push!(tree.t_eids, eid_pd)
                    tree.node_of_eid[eid_pd] = nid
                    _fenwick_insert!(tree.fenwick_pools[u_idx], nid, 1.0)
                end
            end
            continue
        end
        d_inf_u = has_het_inf ? inf_dists[u_idx] : nothing
        if (spec === nothing || spec.policy === :absorbing) && d_inf_u === nothing &&
           (tree === nothing || !tree.in_inf_subsystem[u_idx]) && !(save_events && track_absorbing[u_idx])
            founder_seq += u0[u_idx]
            continue
        end
        for occ_idx in 1:u0[u_idx]
            founder_seq += 1
            eid = pack_entity_id(0, founder_seq)
            d_inf = has_het_inf ? inf_dists[u_idx] : nothing
            ι = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, u_idx, 1)
            if d_inf !== nothing
                _add_u_eff_scaled!(u_eff, u_eff_exp, u_idx, ι)
            end
            if tree !== nothing && tree.in_inf_subsystem[u_idx]
                nid = length(tree.t_node_ids) + 1
                push!(tree.t_node_ids, nid)
                push!(tree.t_infector, 0)
                push!(tree.t_inf_time, t0)
                push!(tree.t_rec_time, Inf)
                push!(tree.t_comp, adapted.species_names[u_idx])
                push!(tree.t_donor_comp, nothing)
                push!(tree.t_eids, eid)
                tree.node_of_eid[eid] = nid
                _fenwick_insert!(tree.fenwick_pools[u_idx], nid, ι)
            end
            if spec !== nothing && spec.policy !== :absorbing
                τ, u_next, rx_idx, sampled_age = _sample_initial_autonomous_hop_with_age(
                    noise, spec, initial_condition, adapted.species_names[u_idx], occ_idx, eid, t0
                )
                if isfinite(τ)
                    ev_seq += 1
                    push!(event_heap, _AutoEvent(t0 + τ, ev_seq, eid, u_idx, _dest_to_int(u_next), rx_idx, 1, ι, t0, sampled_age))
                else
                    if d_inf !== nothing
                        _add_u_eff_scaled!(chronic_u_eff, chronic_u_eff_exp, u_idx, ι)
                    end
                    if save_events && track_absorbing[u_idx]
                        push!(absorbing_cens::Vector{Tuple{Int, Float64, Float64}}, (u_idx, t0 - sampled_age, sampled_age))
                    end
                end
            elseif save_events && track_absorbing[u_idx]
                init_a = if initial_condition isa InitialHistory
                    ages_v = get(initial_condition.ages, adapted.species_names[u_idx], nothing)
                    ages_v !== nothing && occ_idx <= length(ages_v) ? ages_v[occ_idx] : 0.0
                elseif initial_condition isa GrowthAge
                    initial_condition.r > 0.0 ? (draw_exp(noise, LANE_INIT, eid, 0, 1) / initial_condition.r) : 0.0
                elseif initial_condition isa AgeDensity
                    if initial_condition.source isa UnivariateDistribution
                        d_age = isfinite(initial_condition.max_age) ?
                            Distributions.truncated(initial_condition.source, 0.0, initial_condition.max_age) :
                            initial_condition.source
                        draw_from_dist(noise, LANE_INIT, d_age, eid, 0, 1)
                    else
                        u_panels = isfinite(initial_condition.max_age) ? 32 : 0
                        _sample_age_from_density(noise, x -> Float64(initial_condition.source(x)),
                                                 initial_condition.max_age, 1.0, eid, 0;
                                                 cache_key = nothing,
                                                 uniform_panels = u_panels)
                    end
                else
                    0.0
                end
                push!(absorbing_cens::Vector{Tuple{Int, Float64, Float64}}, (u_idx, t0 - init_a, init_a))
            end
        end
    end

    # Optional canonical Level-1 B matrix for exact floating-point parity with SellkeFinalSize
    # R26-H5: Keep enabled even when counter-distinct reactions share a destination (two-stage draw)
    use_l1_B = (report.level === :final_size && report.level1 !== nothing &&
                exit_grouping === :role && nG == nD)
    l1_arg = use_l1_B ? report.level1 : nothing

    # Prepare saveat schedule
    save_grid = _build_save_grid(saveat, t0, t_end)
    save_cursor = 1

    ts = Float64[]
    us = Vector{Vector{Int}}()
    if save_grid === nothing
        push!(ts, t0)
        push!(us, copy(u))
    end

    ev_times = save_events ? Float64[] : nothing
    ev_rxs   = save_events ? Int[]     : nothing
    ev_eids  = save_events ? UInt64[]  : nothing
    ev_enters = save_events ? Float64[] : nothing
    ev_init_ages = save_events ? Float64[] : nothing
    rebase_every = alg.rebase_interval > 0 ? alg.rebase_interval : typemax(Int)
    outcome_w = Vector{Float64}(undef, plan.max_outcomes)

    res = _individual_inner_loop!(
        plan.driven_h_eval, plan.driven_het_base_eval, plan.entry_eval, tree, l1_arg,
        adapted, sc, plan, auto_exits_vec, inf_dists, has_het_inf,
        pools, event_heap, noise, u, u_counts, u_eff, chronic_u_eff, raw_sev, eff_sev,
        Λ, total_Λ, group_h, h_buf, h_alt_buf, entry_rates, entry_residuals, entry_fire_idx,
        outcome_w, ts, us, save_grid, save_cursor, save_events, ev_times, ev_rxs,
        ev_eids, ev_enters, ev_init_ages, absorbing_cens, track_absorbing,
        t0, t_end, ev_seq, maxevents, rebase_every, driven_inf_weights, u_eff_exp, chronic_u_eff_exp
    )

    # Combine total accumulated pressure (rebased + residual)
    final_Λ = Dict{Symbol, Float64}()
    sps_names = adapted.species_names
    for (g_id, grp) in enumerate(groups)
        key = grp.group_local == 1 ? sps_names[grp.src_sp] :
              Symbol(sps_names[grp.src_sp], :_g, grp.group_local)
        final_Λ[key] = total_Λ[g_id] + Λ[g_id]
    end
    sev_dict = Dict{Symbol, Float64}(sps_names[u_idx] => raw_sev[u_idx] for u_idx in plan.active_auto)
    ledger = if save_events
        cens = Tuple{Int, Float64, Float64}[
            (ev.src_u, ev.enter_time - ev.init_age, ev.init_age) for ev in event_heap.valtree
        ]
        if absorbing_cens !== nothing && !isempty(absorbing_cens)
            append!(cens, absorbing_cens)
        end
        EventLedger(ev_times, ev_rxs, ev_eids, ev_enters, ev_init_ages, cens)
    else
        nothing
    end
    tree_out = tree !== nothing ?
        TransmissionTree(tree.t_node_ids, tree.t_infector, tree.t_inf_time, tree.t_rec_time,
                         tree.t_comp, tree.t_donor_comp, tree.t_eids, tree.tree_notes) :
        nothing

    return (t = ts, u = us, retcode = res.retcode, events = ledger, n_events = res.n_events,
            rebase_count = res.rebase_count, min_margin = res.min_margin,
            severity = sev_dict, final_pressure = final_Λ,
            transmission_tree = tree_out)
end
