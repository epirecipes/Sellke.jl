# ===========================================================================
# Marked Population Event Solvers: MarkedScanSolver (Oracle) & MarkedHeapSolver
# (ADR-009 / SK-01 & SK-02)
# Included inside `Sellke.Experimental`.
# ===========================================================================

# Deterministic 128-bit LineageKey for scheduled action introductions (disjoint from founders & births)
const _ACTION_INTRO_K0 = 0x73656c6c6b655f61  # "sellke_a"
const _ACTION_INTRO_K1 = 0x6374696f6e5f696e  # "ction_in"

@inline function _action_intro_lineage_key(action_idx::Int, intro_ordinal::Int)::LineageKey
    w = philox4x64_10(UInt64(action_idx), UInt64(intro_ordinal), UInt64(0), UInt64(2),
                      _ACTION_INTRO_K0, _ACTION_INTRO_K1)
    hi = w[1] == UInt64(0) ? UInt64(2) : w[1]
    return LineageKey(hi, w[2])
end

@inline function _make_child_id(::Type{LineageKey}, child_key::LineageKey, ::Base.RefValue{Int})
    return child_key
end
@inline function _make_child_id(::Type{ID}, ::LineageKey, next_int_id::Base.RefValue{Int}) where {ID <: Integer}
    next_int_id[] += 1
    return convert(ID, next_int_id[])
end
@inline function _make_child_id(::Type{ID}, child_key::LineageKey, ::Base.RefValue{Int}) where {ID}
    throw(ArgumentError("Custom IndividualRecord ID type `$ID` requires LineageKey or Integer IDs."))
end

@inline function _validate_nonneg_rate(rate::Float64, label::String, t::Float64)::Float64
    if rate < 0.0
        rate >= -1e-12 && return 0.0
        throw(DomainError(rate, "$label returned negative rate $rate at t=$t."))
    end
    isfinite(rate) || throw(DomainError(rate, "$label returned non-finite rate $rate at t=$t."))
    return rate
end

@inline function _resolve_saveat(saveat, t0::Float64, t1::Float64)::Vector{Float64}
    if saveat === nothing
        return Float64[t0, t1]
    elseif saveat isa Real
        dt = Float64(saveat)
        (isfinite(dt) && dt > 0.0) || throw(ArgumentError("Scalar saveat step must be finite and > 0; got $dt."))
        out = Float64[t0]
        k = 1
        while true
            tk = t0 + k * dt
            tk >= t1 - 1e-12 * max(1.0, abs(t1)) && break
            push!(out, tk)
            k += 1
        end
        if isempty(out) || out[end] < t1
            push!(out, t1)
        end
        return out
    else
        ts = sort!(unique!(Float64[Float64(x) for x in saveat]))
        all(x -> isfinite(x) && t0 <= x <= t1, ts) ||
            throw(ArgumentError("All saveat times must be finite and lie in [$t0, $t1]."))
        return ts
    end
end

# Heap entry ordered strictly by (key_val, lineage, type_rank) for exact tie-breaking
struct _MarkedHeapEntry
    key_val::Float64
    lineage::LineageKey
    slot::Int
    gen::Int
end

@inline function Base.isless(a::_MarkedHeapEntry, b::_MarkedHeapEntry)::Bool
    a.key_val < b.key_val && return true
    a.key_val > b.key_val && return false
    a.lineage < b.lineage && return true
    a.lineage > b.lineage && return false
    return a.slot < b.slot
end

# Mutable action context passed to MarkedAction.apply!(ctx)
mutable struct ActionContext{ID, M, E}
    const t::Float64
    const action_idx::Int
    environment::E
    const _added_marks::Vector{Tuple{M, Union{Nothing, Int}}}
    const _cull_preds::Vector{Any}
end

"""
    set_environment!(ctx::ActionContext, new_env)

Replace the simulation environment during a scheduled [`MarkedAction`](@ref).
"""
function set_environment!(ctx::ActionContext, new_env)
    ctx.environment = new_env
    return ctx
end

"""
    introduce!(ctx::ActionContext, mark; founder_id = nothing)

Introduce a new individual with `mark` during a scheduled [`MarkedAction`](@ref)
(the action should be constructed with `can_introduce = true` if it may revive an
extinct population).
"""
function introduce!(ctx::ActionContext{ID, M, E}, mark; founder_id::Union{Nothing, Integer} = nothing) where {ID, M, E}
    push!(ctx._added_marks, (convert(M, mark), founder_id === nothing ? nothing : Int(founder_id)))
    return ctx
end

"""
    cull!(ctx::ActionContext, predicate)

Schedule removal of all living individuals satisfying `predicate(rec) == true`
during a scheduled [`MarkedAction`](@ref).
"""
function cull!(ctx::ActionContext, predicate)
    push!(ctx._cull_preds, predicate)
    return ctx
end

# Build dense living-individuals snapshot without mutating internal slot pool
function _build_state_snapshot(slots::Vector{IndividualRecord{ID, M}},
                               alive_mask::BitVector,
                               n_alive::Int, t::Float64, C::Float64, env::E) where {ID, M, E}
    living = Vector{IndividualRecord{ID, M}}(undef, n_alive)
    k = 0
    @inbounds for i in eachindex(slots)
        if alive_mask[i]
            k += 1
            living[k] = slots[i]
        end
    end
    return MarkedPopulationState{ID, M, E}(living, n_alive, t, C, env)
end

@inline function _select_mate(mate_selector, parent::IndividualRecord{ID, M},
                              state::MarkedPopulationState{ID, M, E},
                              t::Float64, draws::MarkedDraws) where {ID, M, E}
    mate_selector === nothing && return nothing
    eligible = living_individuals_sorted(state)
    return mate_selector(parent, eligible, state, t, draws)
end

# ---------------------------------------------------------------------------
# Reference O(N) Scan Solver: MarkedScanSolver (SK-01 + SK-02 Oracle)
# ---------------------------------------------------------------------------

function _solve_marked_scan(prob::MarkedPopulationProblem{ID, M, BR, OM, IH, CR, MS, CF, E, NT, CS, KF},
                            alg::MarkedScanSolver;
                            saveat = nothing,
                            save_events::Bool = false,
                            save_pedigree::Bool = false,
                            census_timing::Symbol = :pre_action,
                            track_lineage_paths::Bool = false) where {ID, M, BR, OM, IH, CR, MS, CF, E, NT, CS, KF}
    t0, t1 = prob.tspan
    save_ts = _resolve_saveat(saveat, t0, t1)
    census_timing in (:pre_action, :post_action) ||
        throw(ArgumentError("census_timing must be :pre_action or :post_action; got :$census_timing."))

    noise = prob.noise
    env = prob.environment

    # Canonical founder order sorted by LineageKey (reordering-invariant)
    founders = IndividualRecord{ID, M}[
        IndividualRecord{ID, M}(r.id, r.lineage, r.parent1, r.parent2, r.birth_time,
                                deepcopy(r.mark), r.birth_count, r.alive,
                                (track_lineage_paths && r.lineage_path === nothing) ?
                                    (Int(r.lineage.lo), Int[]) :
                                    (r.lineage_path === nothing ? nothing : (r.lineage_path[1], copy(r.lineage_path[2]))))
        for r in prob.initial_individuals
    ]
    sort!(founders; by = r -> r.lineage)

    n_init = length(founders)
    slots = Vector{IndividualRecord{ID, M}}(undef, n_init)
    alive_mask = falses(n_init)
    free_slots = Int[]
    E_birth = Vector{Float64}(undef, n_init)
    E_intr = Vector{Float64}(undef, n_init)
    T_crowd = Vector{Float64}(undef, n_init)
    b_cached = Vector{Float64}(undef, n_init)

    next_int_id = Ref(0)
    if ID <: Integer
        for r in founders
            next_int_id[] = max(next_int_id[], Int(r.id))
        end
    end

    n_alive = 0
    C = 0.0
    @inbounds for i in 1:n_init
        r = founders[i]
        slots[i] = r
        if r.alive
            alive_mask[i] = true
            n_alive += 1
            E_birth[i] = draw_exp(noise, LANE_MARK_BIRTH, r.lineage, r.birth_count + 1)
            E_intr[i] = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, r.lineage, 1)
            T_crowd[i] = C + draw_exp(noise, LANE_MARK_DEATH_CROWDING, r.lineage, 1)
            b_cached[i] = 0.0
        else
            push!(free_slots, i)
            E_birth[i] = Inf
            E_intr[i] = Inf
            T_crowd[i] = Inf
            b_cached[i] = 0.0
        end
    end

    events_out = save_events ? EventRecord{ID, M}[] : nothing
    pedigree_out = save_pedigree ? PedigreeEdge{ID}[] : nothing

    # Allocate census outputs after evaluating initial state to infer concrete return type C_out
    t = t0
    first_ext::Union{Nothing, Float64} = n_alive == 0 ? t0 : nothing
    init_state = _build_state_snapshot(slots, alive_mask, n_alive, t0, C, env)
    c0_val = prob.census_fn(init_state)
    C_out = typeof(c0_val)
    t_out = Float64[]
    n_out = Int[]
    census_out = C_out[]

    save_idx = 1
    n_save = length(save_ts)

    # Filter actions to [t0, t1]
    acts = MarkedAction[a for a in prob.actions if t0 <= a.time <= t1]
    act_idx = 1
    n_acts = length(acts)

    @inline function emit_save_up_to!(t_limit::Float64, inclusive::Bool)
        while save_idx <= n_save
            ts_k = save_ts[save_idx]
            if inclusive ? (ts_k <= t_limit) : (ts_k < t_limit)
                st_k = _build_state_snapshot(slots, alive_mask, n_alive, ts_k, C, env)
                push!(t_out, ts_k)
                push!(n_out, n_alive)
                push!(census_out, prob.census_fn(st_k))
                save_idx += 1
            else
                break
            end
        end
    end

    @inline function add_individual_slot!(rec::IndividualRecord{ID, M}, eb::Float64, ei::Float64, tc::Float64)::Int
        if !isempty(free_slots)
            idx = pop!(free_slots)
            slots[idx] = rec
            alive_mask[idx] = true
            E_birth[idx] = eb
            E_intr[idx] = ei
            T_crowd[idx] = tc
            b_cached[idx] = 0.0
            return idx
        else
            push!(slots, rec)
            push!(alive_mask, true)
            push!(E_birth, eb)
            push!(E_intr, ei)
            push!(T_crowd, tc)
            push!(b_cached, 0.0)
            return length(slots)
        end
    end

    n_events = 0
    retcode = SciMLBase.ReturnCode.Success

    while true
        # Check absorbing zero (when no remaining action can introduce individuals)
        if n_alive == 0
            first_ext === nothing && (first_ext = t)
            has_future_intro = false
            for j in act_idx:n_acts
                if acts[j].can_introduce
                    has_future_intro = true
                    break
                end
            end
            if !has_future_intro
                emit_save_up_to!(t1, true)
                break
            end
        end

        t_act_next = act_idx <= n_acts ? acts[act_idx].time : Inf
        t_horizon = min(t1, t_act_next)

        # Build pre-event state snapshot & compute crowding + per-parent birth rates
        state_cur = _build_state_snapshot(slots, alive_mask, n_alive, t, C, env)
        c_rate = n_alive > 0 ? _validate_nonneg_rate(Float64(prob.crowding_rate(state_cur, t)), "crowding_rate", t) : 0.0

        # Scan all living individuals for earliest stochastic event on [t, t_horizon]
        best_t = Inf
        best_lineage = LineageKey(typemax(UInt64), typemax(UInt64))
        best_rank = 99  # 1 = death_intrinsic, 2 = death_crowding, 3 = birth
        best_slot = 0

        @inbounds for i in eachindex(slots)
            alive_mask[i] || continue
            rec = slots[i]
            # 1. Intrinsic death candidate
            hit_i, t_di = invert_hazard(prob.intrinsic_hazard, rec.mark, t, t_horizon, E_intr[i], env)
            if hit_i
                if (t_di < best_t) ||
                   (t_di == best_t && (rec.lineage < best_lineage || (rec.lineage == best_lineage && 1 < best_rank)))
                    best_t = t_di
                    best_lineage = rec.lineage
                    best_rank = 1
                    best_slot = i
                end
            end
            # 2. Crowding death candidate
            if c_rate > 0.0
                rem_c = max(0.0, T_crowd[i] - C)
                t_dc = t + rem_c / c_rate
                if t_dc <= t_horizon
                    if (t_dc < best_t) ||
                       (t_dc == best_t && (rec.lineage < best_lineage || (rec.lineage == best_lineage && 2 < best_rank)))
                        best_t = t_dc
                        best_lineage = rec.lineage
                        best_rank = 2
                        best_slot = i
                    end
                end
            end
            # 3. Birth candidate
            bi = _validate_nonneg_rate(Float64(prob.birth_rate(rec, state_cur, t)), "birth_rate", t)
            b_cached[i] = bi
            if bi > 0.0
                t_bi = t + E_birth[i] / bi
                if t_bi <= t_horizon
                    if (t_bi < best_t) ||
                       (t_bi == best_t && (rec.lineage < best_lineage || (rec.lineage == best_lineage && 3 < best_rank)))
                        best_t = t_bi
                        best_lineage = rec.lineage
                        best_rank = 3
                        best_slot = i
                    end
                end
            end
        end

        # Determine next time: action takes precedence over tied stochastic event at exact t_act_next
        is_action = (act_idx <= n_acts) && (t_act_next <= best_t) && (t_act_next <= t1)
        is_stoch = (!is_action) && (best_slot > 0) && (best_t <= t1)

        if !is_action && !is_stoch
            # Advance to t1 and finish
            dt_end = t1 - t
            if dt_end > 0.0
                emit_save_up_to!(t1, false)
                C += c_rate * dt_end
                t = t1
            end
            emit_save_up_to!(t1, true)
            break
        end

        t_next = is_action ? t_act_next : best_t
        dt_step = t_next - t

        # Emit saveat strictly before t_next, and at t_next if pre_action
        if census_timing === :pre_action
            emit_save_up_to!(t_next, true)
        else
            emit_save_up_to!(t_next, false)
        end

        # Advance integrated clocks using PRE-event state over [t, t_next]
        if dt_step > 0.0
            C += c_rate * dt_step
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                bi = b_cached[i]
                if bi > 0.0
                    E_birth[i] = max(0.0, E_birth[i] - bi * dt_step)
                end
                ΔH = hazard_integral(prob.intrinsic_hazard, slots[i].mark, t, t_next, env)
                E_intr[i] = max(0.0, E_intr[i] - ΔH)
            end
        end
        t = t_next

        if is_action
            # Execute all scheduled actions tied at t_next in declared order
            while act_idx <= n_acts && acts[act_idx].time == t
                act = acts[act_idx]
                pre_n = n_alive
                ctx = ActionContext{ID, M, Any}(t, act_idx, env, Tuple{M, Union{Nothing, Int}}[], Any[])
                act.apply!(ctx)
                env = ctx.environment
                if prob.intrinsic_hazard isa QuadraticRampHazard
                    _resolve_quad_params(prob.intrinsic_hazard, env)
                end
                # Apply culls in canonical LineageKey order
                if !isempty(ctx._cull_preds)
                    alive_ids = Int[i for i in eachindex(slots) if alive_mask[i]]
                    sort!(alive_ids; by = i -> slots[i].lineage)
                    for i in alive_ids
                        rec = slots[i]
                        culled = false
                        for pred in ctx._cull_preds
                            if pred(rec)
                                culled = true
                                break
                            end
                        end
                        if culled
                            rec.alive = false
                            alive_mask[i] = false
                            n_alive -= 1
                            push!(free_slots, i)
                        end
                    end
                end
                # Apply introductions
                for (intro_ord, (mk, fid)) in enumerate(ctx._added_marks)
                    ck = fid === nothing ? _action_intro_lineage_key(act_idx, intro_ord) : founder_lineage_key(fid)
                    cid = _make_child_id(ID, ck, next_int_id)
                    lp = track_lineage_paths ? (fid === nothing ? -act_idx : fid, Int[intro_ord]) : nothing
                    rec_new = IndividualRecord{ID, M}(cid, ck, nothing, nothing, t, mk, 0, true, lp)
                    eb = draw_exp(noise, LANE_MARK_BIRTH, ck, 1)
                    ei = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, ck, 1)
                    tc = C + draw_exp(noise, LANE_MARK_DEATH_CROWDING, ck, 1)
                    add_individual_slot!(rec_new, eb, ei, tc)
                    n_alive += 1
                    if events_out !== nothing
                        push!(events_out, EventRecord{ID, M}(t, :introduction, cid, nothing, nothing,
                                                             intro_ord, n_alive - 1, n_alive, act.id, mk))
                    end
                end
                if events_out !== nothing
                    push!(events_out, EventRecord{ID, M}(t, :action, nothing, nothing, nothing,
                                                         act_idx, pre_n, n_alive, act.id, nothing))
                end
                if n_alive == 0 && first_ext === nothing
                    first_ext = t
                end
                act_idx += 1
            end
            if census_timing === :post_action
                emit_save_up_to!(t, true)
            end
            continue
        end

        # Execute stochastic event
        if n_events >= alg.max_events
            retcode = SciMLBase.ReturnCode.MaxIters
            break
        end
        n_events += 1
        rec = slots[best_slot]
        pre_n = n_alive

        if best_rank == 1 || best_rank == 2
            # Death (intrinsic or crowding)
            rec.alive = false
            alive_mask[best_slot] = false
            n_alive -= 1
            push!(free_slots, best_slot)
            if n_alive == 0 && first_ext === nothing
                first_ext = t
            end
            if events_out !== nothing
                kind_d = best_rank == 1 ? :death_intrinsic : :death_crowding
                push!(events_out, EventRecord{ID, M}(t, kind_d, rec.id, rec.parent1, rec.parent2,
                                                     rec.birth_count, pre_n, n_alive, kind_d, rec.mark))
            end
        else
            # Birth (parent remains alive!)
            rec.birth_count += 1
            opp = rec.birth_count
            child_key = child_lineage_key(rec.lineage, opp)
            draws = MarkedDraws(noise, child_key, rec.lineage, opp)
            pre_state = _build_state_snapshot(slots, alive_mask, n_alive, t, C, env)
            mate_rec = _select_mate(prob.mate_selector, rec, pre_state, t, draws)
            child_mark = prob.offspring_mark(rec, mate_rec, pre_state, t, draws)
            # Refresh parent's next birth threshold strictly from (parent.lineage, opp + 1)
            E_birth[best_slot] = draw_exp(noise, LANE_MARK_BIRTH, rec.lineage, opp + 1)
            if child_mark !== nothing
                cm = convert(M, child_mark)
                cid = _make_child_id(ID, child_key, next_int_id)
                p2_id = mate_rec === nothing ? nothing : mate_rec.id
                lp = if track_lineage_paths && rec.lineage_path !== nothing
                    (rec.lineage_path[1], vcat(rec.lineage_path[2], opp))
                else
                    nothing
                end
                child_rec = IndividualRecord{ID, M}(cid, child_key, rec.id, p2_id, t, cm, 0, true, lp)
                eb_c = draw_exp(noise, LANE_MARK_BIRTH, child_key, 1)
                ei_c = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, child_key, 1)
                tc_c = C + draw_exp(noise, LANE_MARK_DEATH_CROWDING, child_key, 1)
                add_individual_slot!(child_rec, eb_c, ei_c, tc_c)
                n_alive += 1
                if events_out !== nothing
                    push!(events_out, EventRecord{ID, M}(t, :birth, cid, rec.id, p2_id,
                                                         opp, pre_n, n_alive, :birth, cm))
                end
                if pedigree_out !== nothing
                    push!(pedigree_out, PedigreeEdge{ID}(cid, rec.id, p2_id, t, opp))
                end
            elseif events_out !== nothing
                # Thinned birth candidate recorded only when requested? No — rejected candidates do not alter state.
                nothing
            end
        end

        if census_timing === :post_action
            emit_save_up_to!(t, true)
        end
    end

    final_living = IndividualRecord{ID, M}[slots[i] for i in eachindex(slots) if alive_mask[i]]
    sort!(final_living; by = r -> r.lineage)
    return MarkedPopulationSolution{ID, M, C_out}(
        t_out, n_out, census_out, events_out, final_living, pedigree_out,
        retcode, first_ext, n_events, prob.coupling_guarantee
    )
end

# ---------------------------------------------------------------------------
# Accelerated O(log N) Heap Solver: MarkedHeapSolver (SK-02)
# ---------------------------------------------------------------------------

@inline function _peek_valid_heap!(heap::BinaryMinHeap{_MarkedHeapEntry},
                                   alive_mask::BitVector,
                                   gens::Vector{Int})::Union{Nothing, _MarkedHeapEntry}
    while !isempty(heap)
        e = first(heap)
        if alive_mask[e.slot] && gens[e.slot] == e.gen
            return e
        end
        pop!(heap)
    end
    return nothing
end

function _solve_marked_heap(prob::MarkedPopulationProblem{ID, M, BR, OM, IH, CR, MS, CF, E, NT, CS, KF},
                            alg::MarkedHeapSolver;
                            saveat = nothing,
                            save_events::Bool = false,
                            save_pedigree::Bool = false,
                            census_timing::Symbol = :pre_action,
                            track_lineage_paths::Bool = false) where {ID, M, BR, OM, IH, CR, MS, CF, E, NT, CS, KF}
    t0, t1 = prob.tspan
    save_ts = _resolve_saveat(saveat, t0, t1)
    census_timing in (:pre_action, :post_action) ||
        throw(ArgumentError("census_timing must be :pre_action or :post_action; got :$census_timing."))

    noise = prob.noise
    env = prob.environment

    founders = IndividualRecord{ID, M}[
        IndividualRecord{ID, M}(r.id, r.lineage, r.parent1, r.parent2, r.birth_time,
                                deepcopy(r.mark), r.birth_count, r.alive,
                                (track_lineage_paths && r.lineage_path === nothing) ?
                                    (Int(r.lineage.lo), Int[]) :
                                    (r.lineage_path === nothing ? nothing : (r.lineage_path[1], copy(r.lineage_path[2]))))
        for r in prob.initial_individuals
    ]
    sort!(founders; by = r -> r.lineage)

    n_init = length(founders)
    slots = Vector{IndividualRecord{ID, M}}(undef, n_init)
    alive_mask = falses(n_init)
    gens = ones(Int, n_init)
    free_slots = Int[]

    # Lazy reference timestamps & thresholds for exact epoch-carry on scheduled actions
    t_ref_birth = Vector{Float64}(undef, n_init)
    b_rate_slot = Vector{Float64}(undef, n_init)
    E_birth_ref = Vector{Float64}(undef, n_init)
    t_ref_intr = Vector{Float64}(undef, n_init)
    E_intr_ref = Vector{Float64}(undef, n_init)
    T_crowd_slot = Vector{Float64}(undef, n_init)

    birth_heap = BinaryMinHeap{_MarkedHeapEntry}()
    intr_heap = BinaryMinHeap{_MarkedHeapEntry}()
    crowd_heap = BinaryMinHeap{_MarkedHeapEntry}()

    next_int_id = Ref(0)
    if ID <: Integer
        for r in founders
            next_int_id[] = max(next_int_id[], Int(r.id))
        end
    end

    n_alive = 0
    C = 0.0
    @inbounds for i in 1:n_init
        r = founders[i]
        slots[i] = r
        if r.alive
            alive_mask[i] = true
            n_alive += 1
        else
            push!(free_slots, i)
            t_ref_birth[i] = t0; b_rate_slot[i] = 0.0; E_birth_ref[i] = Inf
            t_ref_intr[i] = t0; E_intr_ref[i] = Inf; T_crowd_slot[i] = Inf
        end
    end

    init_state = _build_state_snapshot(slots, alive_mask, n_alive, t0, C, env)
    @inbounds for i in 1:n_init
        alive_mask[i] || continue
        r = slots[i]
        eb = draw_exp(noise, LANE_MARK_BIRTH, r.lineage, r.birth_count + 1)
        ei = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, r.lineage, 1)
        tc = C + draw_exp(noise, LANE_MARK_DEATH_CROWDING, r.lineage, 1)
        bi = _validate_nonneg_rate(Float64(prob.birth_rate(r, init_state, t0)), "birth_rate", t0)
        t_ref_birth[i] = t0; b_rate_slot[i] = bi; E_birth_ref[i] = eb
        t_ref_intr[i] = t0; E_intr_ref[i] = ei; T_crowd_slot[i] = tc
        if bi > 0.0
            tb = t0 + eb / bi
            tb <= t1 && push!(birth_heap, _MarkedHeapEntry(tb, r.lineage, i, gens[i]))
        end
        hit_i, t_di = invert_hazard(prob.intrinsic_hazard, r.mark, t0, t1, ei, env)
        hit_i && push!(intr_heap, _MarkedHeapEntry(t_di, r.lineage, i, gens[i]))
        push!(crowd_heap, _MarkedHeapEntry(tc, r.lineage, i, gens[i]))
    end

    events_out = save_events ? EventRecord{ID, M}[] : nothing
    pedigree_out = save_pedigree ? PedigreeEdge{ID}[] : nothing

    t = t0
    first_ext::Union{Nothing, Float64} = n_alive == 0 ? t0 : nothing
    c0_val = prob.census_fn(init_state)
    C_out = typeof(c0_val)
    t_out = Float64[]
    n_out = Int[]
    census_out = C_out[]

    save_idx = 1
    n_save = length(save_ts)

    acts = MarkedAction[a for a in prob.actions if t0 <= a.time <= t1]
    act_idx = 1
    n_acts = length(acts)

    # Lightweight state helper for crowding_rate / birth_rate (avoids O(N) copy on LinearCrowdingRate/ZeroCrowdingRate)
    empty_indivs = IndividualRecord{ID, M}[]
    @inline function _eval_crowding_rate(n_a::Int, t_now::Float64, C_now::Float64, env_now)::Float64
        n_a <= 0 && return 0.0
        if prob.crowding_rate isa ZeroCrowdingRate
            return 0.0
        elseif prob.crowding_rate isa LinearCrowdingRate
            return Float64(n_a) / prob.crowding_rate.K
        else
            st_light = MarkedPopulationState{ID, M, typeof(env_now)}(empty_indivs, n_a, t_now, C_now, env_now)
            return _validate_nonneg_rate(Float64(prob.crowding_rate(st_light, t_now)), "crowding_rate", t_now)
        end
    end

    @inline function _eval_birth_rate(rec::IndividualRecord{ID, M}, n_a::Int, t_now::Float64, C_now::Float64, env_now)::Float64
        st_light = MarkedPopulationState{ID, M, typeof(env_now)}(empty_indivs, n_a, t_now, C_now, env_now)
        return _validate_nonneg_rate(Float64(prob.birth_rate(rec, st_light, t_now)), "birth_rate", t_now)
    end

    @inline function emit_save_up_to!(t_limit::Float64, inclusive::Bool)
        while save_idx <= n_save
            ts_k = save_ts[save_idx]
            if inclusive ? (ts_k <= t_limit) : (ts_k < t_limit)
                st_k = _build_state_snapshot(slots, alive_mask, n_alive, ts_k, C, env)
                push!(t_out, ts_k)
                push!(n_out, n_alive)
                push!(census_out, prob.census_fn(st_k))
                save_idx += 1
            else
                break
            end
        end
    end

    @inline function compact_heaps_if_needed!()
        thresh = 4 * max(n_alive, 64)
        if length(birth_heap) > thresh
            bh_new = BinaryMinHeap{_MarkedHeapEntry}()
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                bi = b_rate_slot[i]
                if bi > 0.0
                    tb = t_ref_birth[i] + E_birth_ref[i] / bi
                    tb <= t1 && push!(bh_new, _MarkedHeapEntry(tb, slots[i].lineage, i, gens[i]))
                end
            end
            birth_heap = bh_new
        end
        if length(intr_heap) > thresh
            ih_new = BinaryMinHeap{_MarkedHeapEntry}()
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                hit_i, t_di = invert_hazard(prob.intrinsic_hazard, slots[i].mark, t_ref_intr[i], t1, E_intr_ref[i], env)
                hit_i && push!(ih_new, _MarkedHeapEntry(t_di, slots[i].lineage, i, gens[i]))
            end
            intr_heap = ih_new
        end
        if length(crowd_heap) > thresh
            ch_new = BinaryMinHeap{_MarkedHeapEntry}()
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                push!(ch_new, _MarkedHeapEntry(T_crowd_slot[i], slots[i].lineage, i, gens[i]))
            end
            crowd_heap = ch_new
        end
    end

    @inline function add_individual_heap!(rec::IndividualRecord{ID, M}, t_now::Float64,
                                          eb::Float64, ei::Float64, tc::Float64)::Int
        bi = _eval_birth_rate(rec, n_alive + 1, t_now, C, env)
        idx = if !isempty(free_slots)
            s = pop!(free_slots)
            slots[s] = rec
            alive_mask[s] = true
            gens[s] += 1
            t_ref_birth[s] = t_now; b_rate_slot[s] = bi; E_birth_ref[s] = eb
            t_ref_intr[s] = t_now; E_intr_ref[s] = ei; T_crowd_slot[s] = tc
            s
        else
            push!(slots, rec)
            push!(alive_mask, true)
            push!(gens, 1)
            push!(t_ref_birth, t_now); push!(b_rate_slot, bi); push!(E_birth_ref, eb)
            push!(t_ref_intr, t_now); push!(E_intr_ref, ei); push!(T_crowd_slot, tc)
            length(slots)
        end
        g = gens[idx]
        if bi > 0.0
            tb = t_now + eb / bi
            tb <= t1 && push!(birth_heap, _MarkedHeapEntry(tb, rec.lineage, idx, g))
        end
        hit_i, t_di = invert_hazard(prob.intrinsic_hazard, rec.mark, t_now, t1, ei, env)
        hit_i && push!(intr_heap, _MarkedHeapEntry(t_di, rec.lineage, idx, g))
        push!(crowd_heap, _MarkedHeapEntry(tc, rec.lineage, idx, g))
        return idx
    end

    n_events = 0
    retcode = SciMLBase.ReturnCode.Success

    while true
        if n_alive == 0
            first_ext === nothing && (first_ext = t)
            has_future_intro = false
            for j in act_idx:n_acts
                if acts[j].can_introduce
                    has_future_intro = true
                    break
                end
            end
            if !has_future_intro
                emit_save_up_to!(t1, true)
                break
            end
        end

        t_act_next = act_idx <= n_acts ? acts[act_idx].time : Inf
        c_rate = _eval_crowding_rate(n_alive, t, C, env)

        # Peek earliest valid entry from each of the 3 heaps in O(log N) amortized
        e_intr = _peek_valid_heap!(intr_heap, alive_mask, gens)
        e_crowd = _peek_valid_heap!(crowd_heap, alive_mask, gens)
        e_birth = _peek_valid_heap!(birth_heap, alive_mask, gens)

        best_t = Inf
        best_lineage = LineageKey(typemax(UInt64), typemax(UInt64))
        best_rank = 99
        best_slot = 0

        if e_intr !== nothing
            best_t = e_intr.key_val
            best_lineage = e_intr.lineage
            best_rank = 1
            best_slot = e_intr.slot
        end
        if e_crowd !== nothing && c_rate > 0.0
            t_dc = t + max(0.0, e_crowd.key_val - C) / c_rate
            if (t_dc < best_t) ||
               (t_dc == best_t && (e_crowd.lineage < best_lineage || (e_crowd.lineage == best_lineage && 2 < best_rank)))
                best_t = t_dc
                best_lineage = e_crowd.lineage
                best_rank = 2
                best_slot = e_crowd.slot
            end
        end
        if e_birth !== nothing
            t_bi = e_birth.key_val
            if (t_bi < best_t) ||
               (t_bi == best_t && (e_birth.lineage < best_lineage || (e_birth.lineage == best_lineage && 3 < best_rank)))
                best_t = t_bi
                best_lineage = e_birth.lineage
                best_rank = 3
                best_slot = e_birth.slot
            end
        end

        is_action = (act_idx <= n_acts) && (t_act_next <= best_t) && (t_act_next <= t1)
        is_stoch = (!is_action) && (best_slot > 0) && (best_t <= t1)

        if !is_action && !is_stoch
            dt_end = t1 - t
            if dt_end > 0.0
                emit_save_up_to!(t1, false)
                C += c_rate * dt_end
                t = t1
            end
            emit_save_up_to!(t1, true)
            break
        end

        t_next = is_action ? t_act_next : best_t
        dt_step = t_next - t

        if census_timing === :pre_action
            emit_save_up_to!(t_next, true)
        else
            emit_save_up_to!(t_next, false)
        end

        # Advance scalar crowding clock O(1) using PRE-event rate
        if dt_step > 0.0
            C += c_rate * dt_step
        end
        t = t_next

        if is_action
            inv_births = false
            inv_intr = false
            old_env = env
            # Collect all actions tied at t and determine invalidation scope BEFORE mutating env
            j_end = act_idx
            while j_end <= n_acts && acts[j_end].time == t
                inv = acts[j_end].invalidates
                (inv === :births || inv === :all) && (inv_births = true)
                (inv === :intrinsic || inv === :all) && (inv_intr = true)
                j_end += 1
            end
            # Carry unused birth / intrinsic residuals to t under old_env for all living individuals
            if inv_births
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    dt_b = t - t_ref_birth[i]
                    if dt_b > 0.0 && b_rate_slot[i] > 0.0
                        E_birth_ref[i] = max(0.0, E_birth_ref[i] - b_rate_slot[i] * dt_b)
                    end
                    t_ref_birth[i] = t
                end
            end
            if inv_intr
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    dt_i = t - t_ref_intr[i]
                    if dt_i > 0.0
                        ΔH = hazard_integral(prob.intrinsic_hazard, slots[i].mark, t_ref_intr[i], t, old_env)
                        E_intr_ref[i] = max(0.0, E_intr_ref[i] - ΔH)
                    end
                    t_ref_intr[i] = t
                end
            end

            newly_added = Int[]
            while act_idx < j_end
                act = acts[act_idx]
                pre_n = n_alive
                ctx = ActionContext{ID, M, Any}(t, act_idx, env, Tuple{M, Union{Nothing, Int}}[], Any[])
                act.apply!(ctx)
                env = ctx.environment
                if prob.intrinsic_hazard isa QuadraticRampHazard
                    _resolve_quad_params(prob.intrinsic_hazard, env)
                end
                if !isempty(ctx._cull_preds)
                    alive_ids = Int[i for i in eachindex(slots) if alive_mask[i]]
                    sort!(alive_ids; by = i -> slots[i].lineage)
                    for i in alive_ids
                        rec = slots[i]
                        culled = false
                        for pred in ctx._cull_preds
                            if pred(rec)
                                culled = true
                                break
                            end
                        end
                        if culled
                            rec.alive = false
                            alive_mask[i] = false
                            gens[i] += 1
                            n_alive -= 1
                            push!(free_slots, i)
                        end
                    end
                end
                for (intro_ord, (mk, fid)) in enumerate(ctx._added_marks)
                    ck = fid === nothing ? _action_intro_lineage_key(act_idx, intro_ord) : founder_lineage_key(fid)
                    cid = _make_child_id(ID, ck, next_int_id)
                    lp = track_lineage_paths ? (fid === nothing ? -act_idx : fid, Int[intro_ord]) : nothing
                    rec_new = IndividualRecord{ID, M}(cid, ck, nothing, nothing, t, mk, 0, true, lp)
                    eb = draw_exp(noise, LANE_MARK_BIRTH, ck, 1)
                    ei = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, ck, 1)
                    tc = C + draw_exp(noise, LANE_MARK_DEATH_CROWDING, ck, 1)
                    idx_new = add_individual_heap!(rec_new, t, eb, ei, tc)
                    push!(newly_added, idx_new)
                    n_alive += 1
                    if events_out !== nothing
                        push!(events_out, EventRecord{ID, M}(t, :introduction, cid, nothing, nothing,
                                                             intro_ord, n_alive - 1, n_alive, act.id, mk))
                    end
                end
                if events_out !== nothing
                    push!(events_out, EventRecord{ID, M}(t, :action, nothing, nothing, nothing,
                                                         act_idx, pre_n, n_alive, act.id, nothing))
                end
                if n_alive == 0 && first_ext === nothing
                    first_ext = t
                end
                act_idx += 1
            end

            # Rebuild invalidated heaps under new env
            if inv_births
                bh_new = BinaryMinHeap{_MarkedHeapEntry}()
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    bi = _eval_birth_rate(slots[i], n_alive, t, C, env)
                    b_rate_slot[i] = bi
                    if bi > 0.0
                        tb = t + E_birth_ref[i] / bi
                        tb <= t1 && push!(bh_new, _MarkedHeapEntry(tb, slots[i].lineage, i, gens[i]))
                    end
                end
                birth_heap = bh_new
            end
            if inv_intr
                ih_new = BinaryMinHeap{_MarkedHeapEntry}()
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    hit_i, t_di = invert_hazard(prob.intrinsic_hazard, slots[i].mark, t, t1, E_intr_ref[i], env)
                    hit_i && push!(ih_new, _MarkedHeapEntry(t_di, slots[i].lineage, i, gens[i]))
                end
                intr_heap = ih_new
            end
            if census_timing === :post_action
                emit_save_up_to!(t, true)
            end
            continue
        end

        # Execute stochastic event
        if n_events >= alg.max_events
            retcode = SciMLBase.ReturnCode.MaxIters
            break
        end
        n_events += 1
        rec = slots[best_slot]
        pre_n = n_alive

        if best_rank == 1 || best_rank == 2
            best_rank == 1 ? pop!(intr_heap) : pop!(crowd_heap)
            rec.alive = false
            alive_mask[best_slot] = false
            gens[best_slot] += 1
            n_alive -= 1
            push!(free_slots, best_slot)
            if n_alive == 0 && first_ext === nothing
                first_ext = t
            end
            if events_out !== nothing
                kind_d = best_rank == 1 ? :death_intrinsic : :death_crowding
                push!(events_out, EventRecord{ID, M}(t, kind_d, rec.id, rec.parent1, rec.parent2,
                                                     rec.birth_count, pre_n, n_alive, kind_d, rec.mark))
            end
            compact_heaps_if_needed!()
        else
            pop!(birth_heap)
            rec.birth_count += 1
            opp = rec.birth_count
            child_key = child_lineage_key(rec.lineage, opp)
            draws = MarkedDraws(noise, child_key, rec.lineage, opp)
            pre_state = (prob.mate_selector !== nothing) ?
                _build_state_snapshot(slots, alive_mask, n_alive, t, C, env) :
                MarkedPopulationState{ID, M, typeof(env)}(empty_indivs, n_alive, t, C, env)
            mate_rec = _select_mate(prob.mate_selector, rec, pre_state, t, draws)
            child_mark = prob.offspring_mark(rec, mate_rec, pre_state, t, draws)
            # Refresh parent's next birth clock
            eb_next = draw_exp(noise, LANE_MARK_BIRTH, rec.lineage, opp + 1)
            t_ref_birth[best_slot] = t
            E_birth_ref[best_slot] = eb_next
            bi_p = b_rate_slot[best_slot]
            if bi_p > 0.0
                tb_next = t + eb_next / bi_p
                tb_next <= t1 && push!(birth_heap, _MarkedHeapEntry(tb_next, rec.lineage, best_slot, gens[best_slot]))
            end
            if child_mark !== nothing
                cm = convert(M, child_mark)
                cid = _make_child_id(ID, child_key, next_int_id)
                p2_id = mate_rec === nothing ? nothing : mate_rec.id
                lp = if track_lineage_paths && rec.lineage_path !== nothing
                    (rec.lineage_path[1], vcat(rec.lineage_path[2], opp))
                else
                    nothing
                end
                child_rec = IndividualRecord{ID, M}(cid, child_key, rec.id, p2_id, t, cm, 0, true, lp)
                eb_c = draw_exp(noise, LANE_MARK_BIRTH, child_key, 1)
                ei_c = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, child_key, 1)
                tc_c = C + draw_exp(noise, LANE_MARK_DEATH_CROWDING, child_key, 1)
                add_individual_heap!(child_rec, t, eb_c, ei_c, tc_c)
                n_alive += 1
                if events_out !== nothing
                    push!(events_out, EventRecord{ID, M}(t, :birth, cid, rec.id, p2_id,
                                                         opp, pre_n, n_alive, :birth, cm))
                end
                if pedigree_out !== nothing
                    push!(pedigree_out, PedigreeEdge{ID}(cid, rec.id, p2_id, t, opp))
                end
            end
        end

        if census_timing === :post_action
            emit_save_up_to!(t, true)
        end
    end

    final_living = IndividualRecord{ID, M}[slots[i] for i in eachindex(slots) if alive_mask[i]]
    sort!(final_living; by = r -> r.lineage)
    return MarkedPopulationSolution{ID, M, C_out}(
        t_out, n_out, census_out, events_out, final_living, pedigree_out,
        retcode, first_ext, n_events, prob.coupling_guarantee
    )
end

# ---------------------------------------------------------------------------
# Public solve() Entry Point (SciMLBase.solve)
# ---------------------------------------------------------------------------

"""
    solve(prob::MarkedPopulationProblem, alg::AbstractMarkedSolver = MarkedHeapSolver();
          saveat = nothing, save_events = false, save_pedigree = false,
          census_timing = :pre_action, equivalence = :lineage_replay,
          track_lineage_paths = false) -> MarkedPopulationSolution

Simulate a continuous-time marked parent-linked population process (ADR-009 / SK-01 & SK-02).
Validates compatibility via [`supports`](@ref) before running.
"""
function SciMLBase.solve(prob::MarkedPopulationProblem,
                         alg::AbstractMarkedSolver = (prob.clock_structure isa SeparableClock ? MarkedHeapSolver() : MarkedScanSolver());
                         saveat = nothing,
                         save_events::Bool = false,
                         save_pedigree::Bool = false,
                         census_timing::Symbol = :pre_action,
                         equivalence::Symbol = :lineage_replay,
                         track_lineage_paths::Bool = false)
    rep = supports(prob, alg, equivalence)
    rep.supported || throw(ArgumentError("Unsupported MarkedPopulationProblem/solver combination:\n  - " * join(rep.reasons, "\n  - ")))
    if alg isa MarkedScanSolver
        return _solve_marked_scan(prob, alg; saveat = saveat, save_events = save_events,
                                  save_pedigree = save_pedigree, census_timing = census_timing,
                                  track_lineage_paths = track_lineage_paths)
    elseif alg isa MarkedHeapSolver
        return _solve_marked_heap(prob, alg; saveat = saveat, save_events = save_events,
                                  save_pedigree = save_pedigree, census_timing = census_timing,
                                  track_lineage_paths = track_lineage_paths)
    else
        throw(ArgumentError("Unknown AbstractMarkedSolver $(typeof(alg))."))
    end
end
