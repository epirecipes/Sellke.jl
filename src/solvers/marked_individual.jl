# ===========================================================================
# Marked Population Event Solvers: MarkedScanSolver (Oracle) & MarkedHeapSolver
# (ADR-009 / SK-01 & SK-02)
# Included inside `Sellke.Experimental`.
# ===========================================================================

# Deterministic 128-bit LineageKey for scheduled action introductions (disjoint from founders)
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

# Elapsed-time scalar saveat grid with ULP-safe endpoint guard bounded relative to dt (F17)
@inline function _resolve_saveat(saveat, t0::Float64, t1::Float64)::Vector{Float64}
    if saveat === nothing
        return t0 == t1 ? Float64[t0] : Float64[t0, t1]
    elseif saveat isa Real
        dt = Float64(saveat)
        (isfinite(dt) && dt > 0.0) || throw(ArgumentError("Scalar saveat step must be finite and > 0; got $dt."))
        out = Float64[t0]
        elapsed = t1 - t0
        if elapsed <= 0.0
            return out
        end
        tol = min(0.5 * dt, 1e-12 * max(1.0, abs(elapsed)))
        k = 1
        while true
            off = k * dt
            off >= elapsed - tol && break
            tk = t0 + off
            if tk > out[end] && tk < t1
                push!(out, tk)
            end
            k += 1
        end
        if out[end] < t1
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

# Shared relative-waiting-time candidate comparator with optional tie_tol (F11)
@inline function _candidate_better(dt_cand::Float64, lin_cand::LineageKey, rank_cand::Int,
                                   best_dt::Float64, best_lin::LineageKey, best_rank::Int,
                                   tie_tol::Float64)::Bool
    dt_cand < best_dt - tie_tol && return true
    dt_cand > best_dt + tie_tol && return false
    lin_cand < best_lin && return true
    lin_cand > best_lin && return false
    return rank_cand < best_rank
end

# Next strictly-future breakpoint from optional hazard_knots_fn (F06)
@inline function _next_user_knot(knots_fn, env, t::Float64, t1::Float64)::Float64
    knots_fn === nothing && return Inf
    ks = knots_fn(env)
    best = Inf
    for k in ks
        kf = Float64(k)
        if isfinite(kf) && kf > t && kf <= t1 && kf < best
            best = kf
        end
    end
    return best
end

# Heap entry ordered strictly by (key_val, lineage, slot) for deterministic tie-breaking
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
    const _added_marks::Vector{Tuple{M, Union{Nothing, UInt64}}}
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
(the action must be constructed with `can_introduce = true`).
"""
function introduce!(ctx::ActionContext{ID, M, E}, mark; founder_id::Union{Nothing, Integer} = nothing) where {ID, M, E}
    fid_u = if founder_id === nothing
        nothing
    else
        founder_id >= 1 || throw(ArgumentError("introduce! founder_id must be >= 1; got $founder_id."))
        UInt64(founder_id)
    end
    push!(ctx._added_marks, (convert(M, mark), fid_u))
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

@inline function _detach_record(r::IndividualRecord{ID, M}) where {ID, M}
    return IndividualRecord{ID, M}(
        r.id, r.lineage, r.parent1, r.parent2, r.birth_time,
        deepcopy(r.mark), r.birth_count, r.alive,
        r.lineage_path === nothing ? nothing : (r.lineage_path[1], copy(r.lineage_path[2])),
    )
end

# Build detached dense living-individuals snapshot so saved census states are immutable (F13)
function _build_state_snapshot(slots::Vector{IndividualRecord{ID, M}},
                               alive_mask::BitVector,
                               n_alive::Int, t::Float64, C::Float64, env::E) where {ID, M, E}
    living = Vector{IndividualRecord{ID, M}}(undef, n_alive)
    k = 0
    @inbounds for i in eachindex(slots)
        if alive_mask[i]
            k += 1
            living[k] = _detach_record(slots[i])
        end
    end
    return MarkedPopulationState{ID, M, E}(living, n_alive, t, C, env)
end

@inline function _select_mate(mate_selector, parent::IndividualRecord{ID, M},
                              state::MarkedPopulationState{ID, M, E},
                              t::Float64, draws::MarkedDraws) where {ID, M, E}
    mate_selector === nothing && return nothing
    eligible = living_individuals_sorted(state)
    mate_rec = mate_selector(parent, eligible, state, t, draws)
    if mate_rec !== nothing
        # F22: Verify returned mate belongs to the current living population
        found = false
        for r in eligible
            if r.id == mate_rec.id && r.lineage == mate_rec.lineage
                found = true
                break
            end
        end
        found || throw(ArgumentError("mate_selector returned individual $(mate_rec.id) which is not living in the current population at t=$t."))
    end
    return mate_rec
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
    env = deepcopy(prob.environment)  # F18: isolate mutable environment per solve
    is_sep = prob.clock_structure isa SeparableClock

    # Canonical founder order sorted by LineageKey (reordering-invariant)
    founders = IndividualRecord{ID, M}[
        IndividualRecord{ID, M}(r.id, r.lineage, r.parent1, r.parent2, r.birth_time,
                                deepcopy(r.mark), r.birth_count, r.alive,
                                (track_lineage_paths && r.lineage_path === nothing) ?
                                    (Int128(r.lineage.lo), Int[]) :
                                    (r.lineage_path === nothing ? nothing : (r.lineage_path[1], copy(r.lineage_path[2]))))
        for r in prob.initial_individuals
    ]
    sort!(founders; by = r -> r.lineage)
    initial_founders_snap = IndividualRecord{ID, M}[_detach_record(r) for r in founders]

    n_init = length(founders)
    slots = Vector{IndividualRecord{ID, M}}(undef, n_init)
    alive_mask = falses(n_init)
    free_slots = Int[]
    t_ref_birth = Vector{Float64}(undef, n_init)
    E_birth = Vector{Float64}(undef, n_init)
    t_ref_intr = Vector{Float64}(undef, n_init)
    E_intr = Vector{Float64}(undef, n_init)
    T_crowd = Vector{Float64}(undef, n_init)
    b_cached = Vector{Float64}(undef, n_init)
    # Separable epoch-cached intrinsic deadlines (exact bit-for-bit parity with MarkedHeapSolver, F09)
    intr_hit = falses(n_init)
    intr_deadline = fill(Inf, n_init)

    # Persistent biological identity registry across entire simulation including extinct individuals (F12)
    seen_ids = Set{ID}()
    seen_keys = Set{LineageKey}()
    next_int_id = Ref(0)
    for r in founders
        push!(seen_ids, r.id)
        push!(seen_keys, r.lineage)
        if ID <: Integer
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
            t_ref_birth[i] = t0; E_birth[i] = Inf; b_cached[i] = 0.0
            t_ref_intr[i] = t0; E_intr[i] = Inf; T_crowd[i] = Inf
        end
    end

    init_state = _build_state_snapshot(slots, alive_mask, n_alive, t0, C, env)
    @inbounds for i in 1:n_init
        alive_mask[i] || continue
        r = slots[i]
        eb = draw_exp(noise, LANE_MARK_BIRTH, r.lineage, r.birth_count + 1)
        ei = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, r.lineage, 1)
        tc = C + draw_exp(noise, LANE_MARK_DEATH_CROWDING, r.lineage, 1)
        t_ref_birth[i] = t0; E_birth[i] = eb
        t_ref_intr[i] = t0; E_intr[i] = ei; T_crowd[i] = tc
        if is_sep
            b_cached[i] = _validate_nonneg_rate(Float64(prob.birth_rate(r, init_state, t0)), "birth_rate", t0)
            hi, tdi = invert_hazard(prob.intrinsic_hazard, r.mark, t0, t1, ei, env)
            intr_hit[i] = hi
            intr_deadline[i] = hi ? tdi : Inf
        else
            b_cached[i] = 0.0
        end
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

    # Emit censuses with exact interpolated crowding clock C(ts_k) = C + c_rate * (ts_k - t) (F13)
    @inline function emit_save_up_to!(t_limit::Float64, inclusive::Bool, c_rate_cur::Float64)
        while save_idx <= n_save
            ts_k = save_ts[save_idx]
            if inclusive ? (ts_k <= t_limit) : (ts_k < t_limit)
                C_k = C + c_rate_cur * max(0.0, ts_k - t)
                st_k = _build_state_snapshot(slots, alive_mask, n_alive, ts_k, C_k, env)
                push!(t_out, ts_k)
                push!(n_out, n_alive)
                push!(census_out, prob.census_fn(st_k))
                save_idx += 1
            else
                break
            end
        end
    end

    @inline function add_individual_slot!(rec::IndividualRecord{ID, M}, t_now::Float64,
                                          eb::Float64, ei::Float64, tc::Float64,
                                          bi_init::Float64, hi_init::Bool, tdi_init::Float64)::Int
        if !isempty(free_slots)
            idx = pop!(free_slots)
            slots[idx] = rec
            alive_mask[idx] = true
            t_ref_birth[idx] = t_now; E_birth[idx] = eb; b_cached[idx] = bi_init
            t_ref_intr[idx] = t_now; E_intr[idx] = ei; T_crowd[idx] = tc
            intr_hit[idx] = hi_init; intr_deadline[idx] = tdi_init
            return idx
        else
            push!(slots, rec)
            push!(alive_mask, true)
            push!(t_ref_birth, t_now); push!(E_birth, eb); push!(b_cached, bi_init)
            push!(t_ref_intr, t_now); push!(E_intr, ei); push!(T_crowd, tc)
            push!(intr_hit, hi_init); push!(intr_deadline, tdi_init)
            return length(slots)
        end
    end

    n_events = 0
    retcode = SciMLBase.ReturnCode.Success

    while true
        # F14: Only exit early on extinction when NO remaining scheduled actions exist
        if n_alive == 0
            first_ext === nothing && (first_ext = t)
            if act_idx > n_acts
                emit_save_up_to!(t1, true, 0.0)
                break
            end
        end

        t_act_next = act_idx <= n_acts ? acts[act_idx].time : Inf
        t_knot_next = _next_user_knot(prob.hazard_knots_fn, env, t, t1)
        t_horizon = min(t1, t_act_next, t_knot_next)
        dt_rem = max(0.0, t_horizon - t)

        state_cur = _build_state_snapshot(slots, alive_mask, n_alive, t, C, env)
        c_rate = n_alive > 0 ? _validate_nonneg_rate(Float64(prob.crowding_rate(state_cur, t)), "crowding_rate", t) : 0.0

        best_dt = Inf
        best_t = Inf
        best_lineage = LineageKey(typemax(UInt64), typemax(UInt64))
        best_rank = 99  # 1 = death_intrinsic, 2 = death_crowding, 3 = birth
        best_slot = 0

        if n_alive > 0
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                rec = slots[i]
                # 1. Intrinsic death candidate
                hit_i, t_di = if is_sep
                    (intr_hit[i] && intr_deadline[i] <= t_horizon, intr_deadline[i])
                else
                    invert_hazard(prob.intrinsic_hazard, rec.mark, t, t_horizon, E_intr[i], env)
                end
                if hit_i
                    dt_i = max(0.0, t_di - t)
                    if (dt_i < dt_rem || (dt_i == dt_rem && (dt_rem > 0.0 || dt_i <= 0.0))) &&
                       _candidate_better(dt_i, rec.lineage, 1, best_dt, best_lineage, best_rank, alg.tie_tol)
                        best_dt = dt_i
                        best_t = min(t_horizon, t_di)
                        best_lineage = rec.lineage
                        best_rank = 1
                        best_slot = i
                    end
                end
                # 2. Crowding death candidate (relative wait dt_c avoids 1e16 rounding artifacts, F10/F11)
                if c_rate > 0.0
                    rem_c = max(0.0, T_crowd[i] - C)
                    dt_c = rem_c / c_rate
                    if dt_c <= dt_rem && (dt_rem > 0.0 || rem_c <= 0.0)
                        if _candidate_better(dt_c, rec.lineage, 2, best_dt, best_lineage, best_rank, alg.tie_tol)
                            best_dt = dt_c
                            best_t = min(t_horizon, t + dt_c)
                            best_lineage = rec.lineage
                            best_rank = 2
                            best_slot = i
                        end
                    end
                end
                # 3. Birth candidate
                bi = is_sep ? b_cached[i] :
                     _validate_nonneg_rate(Float64(prob.birth_rate(rec, state_cur, t)), "birth_rate", t)
                if !is_sep
                    b_cached[i] = bi
                end
                if bi > 0.0
                    dt_b = if is_sep
                        max(0.0, (E_birth[i] / bi) - (t - t_ref_birth[i]))
                    else
                        E_birth[i] / bi
                    end
                    if dt_b <= dt_rem && (dt_rem > 0.0 || dt_b <= 0.0)
                        if _candidate_better(dt_b, rec.lineage, 3, best_dt, best_lineage, best_rank, alg.tie_tol)
                            best_dt = dt_b
                            best_t = min(t_horizon, is_sep ? (t_ref_birth[i] + E_birth[i] / bi) : (t + dt_b))
                            best_lineage = rec.lineage
                            best_rank = 3
                            best_slot = i
                        end
                    end
                end
            end
        end

        dt_act = (act_idx <= n_acts && t_act_next <= t1) ? max(0.0, t_act_next - t) : Inf
        dt_knot = (t_knot_next <= t1) ? max(0.0, t_knot_next - t) : Inf

        is_action = isfinite(dt_act) && (dt_act <= best_dt) && (dt_act <= dt_knot)
        is_knot = (!is_action) && isfinite(dt_knot) && (dt_knot <= best_dt)
        is_stoch = (!is_action) && (!is_knot) && (best_slot > 0) && (best_dt <= t1 - t)

        if !is_action && !is_knot && !is_stoch
            dt_end = t1 - t
            if dt_end > 0.0
                emit_save_up_to!(t1, false, c_rate)
                C += c_rate * dt_end
                t = t1
            end
            emit_save_up_to!(t1, true, 0.0)
            break
        end

        t_next = is_action ? t_act_next : (is_knot ? t_knot_next : best_t)
        dt_step = is_action ? dt_act : (is_knot ? dt_knot : best_dt)

        # Emit saveat strictly before t_next (and at t_next if pre_action; post_action waits
        # until time strictly advances past t_next or simulation terminates, F16)
        if census_timing === :pre_action
            emit_save_up_to!(t_next, true, c_rate)
        elseif t_next > t
            emit_save_up_to!(t_next, false, c_rate)
        end

        # Advance integrated clocks over [t, t_next]
        if dt_step > 0.0
            C += c_rate * dt_step
            if !is_sep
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
        end
        t = t_next

        if is_knot
            # Re-evaluate separable birth rates at user hazard knot if needed (F06)
            if is_sep && n_alive > 0
                st_k = _build_state_snapshot(slots, alive_mask, n_alive, t, C, env)
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    dt_b_i = t - t_ref_birth[i]
                    if dt_b_i > 0.0 && b_cached[i] > 0.0
                        E_birth[i] = max(0.0, E_birth[i] - b_cached[i] * dt_b_i)
                    end
                    t_ref_birth[i] = t
                    b_cached[i] = _validate_nonneg_rate(Float64(prob.birth_rate(slots[i], st_k, t)), "birth_rate", t)
                end
            end
            continue
        end

        if is_action
            # Collect tied actions at t; defer separable rate/deadline evaluation of introductions until final env (F15)
            old_env = env
            inv_births = false
            inv_intr = false
            j_end = act_idx
            while j_end <= n_acts && acts[j_end].time == t
                inv = acts[j_end].invalidates
                if inv === :all || inv === :births
                    inv_births = true
                end
                if inv === :all || inv === :intrinsic
                    inv_intr = true
                end
                j_end += 1
            end

            if is_sep && inv_births
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    dt_i = t - t_ref_birth[i]
                    if dt_i > 0.0 && b_cached[i] > 0.0
                        E_birth[i] = max(0.0, E_birth[i] - b_cached[i] * dt_i)
                    end
                    t_ref_birth[i] = t
                end
            end
            if is_sep && inv_intr
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    dt_i = t - t_ref_intr[i]
                    if dt_i > 0.0
                        ΔH = hazard_integral(prob.intrinsic_hazard, slots[i].mark, t_ref_intr[i], t, old_env)
                        E_intr[i] = max(0.0, E_intr[i] - ΔH)
                    end
                    t_ref_intr[i] = t
                end
            end

            pending_intros = Tuple{IndividualRecord{ID, M}, Float64, Float64, Float64}[]
            while act_idx < j_end
                act = acts[act_idx]
                pre_n = n_alive
                ctx = ActionContext{ID, M, Any}(t, act_idx, env, Tuple{M, Union{Nothing, UInt64}}[], Any[])
                act.apply!(ctx)
                env = ctx.environment
                if !isempty(ctx._added_marks) && !act.can_introduce
                    throw(ArgumentError("MarkedAction `$(act.id)` called `introduce!` but was constructed with `can_introduce = false`."))
                end
                if prob.intrinsic_hazard isa QuadraticRampHazard
                    _resolve_quad_params(prob.intrinsic_hazard, env)
                end
                # Apply culls in canonical LineageKey order and log per-individual :cull events (F23)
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
                            n_before_cull = n_alive
                            rec.alive = false
                            alive_mask[i] = false
                            n_alive -= 1
                            push!(free_slots, i)
                            if events_out !== nothing
                                push!(events_out, EventRecord{ID, M}(t, :cull, rec.id, rec.parent1, rec.parent2,
                                                                     rec.birth_count, n_before_cull, n_alive, act.id, rec.mark))
                            end
                        end
                    end
                end
                # Apply introductions with persistent identity collision checks (F12, F29)
                for (intro_ord, (mk, fid)) in enumerate(ctx._added_marks)
                    ck = fid === nothing ? _action_intro_lineage_key(act_idx, intro_ord) : founder_lineage_key(fid)
                    cid = _make_child_id(ID, ck, next_int_id)
                    cid in seen_ids && throw(ArgumentError("Action `$(act.id)` introduced duplicate individual ID $cid at t=$t."))
                    ck in seen_keys && throw(ArgumentError("Action `$(act.id)` introduced duplicate LineageKey $ck at t=$t."))
                    push!(seen_ids, cid)
                    push!(seen_keys, ck)
                    lp = track_lineage_paths ? (fid === nothing ? (-Int128(act_idx), Int[intro_ord]) : (Int128(fid), Int[])) : nothing
                    rec_new = IndividualRecord{ID, M}(cid, ck, nothing, nothing, t, mk, 0, true, lp)
                    eb = draw_exp(noise, LANE_MARK_BIRTH, ck, 1)
                    ei = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, ck, 1)
                    tc = C + draw_exp(noise, LANE_MARK_DEATH_CROWDING, ck, 1)
                    push!(pending_intros, (rec_new, eb, ei, tc))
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

            # Insert newly introduced records under final post-batch env (F15)
            if !isempty(pending_intros)
                # First allocate slots so state snapshot sees the complete post-batch population
                new_slots = Int[]
                for (rec_new, eb, ei, tc) in pending_intros
                    idx_new = add_individual_slot!(rec_new, t, eb, ei, tc, 0.0, false, Inf)
                    push!(new_slots, idx_new)
                end
                if is_sep
                    st_post = _build_state_snapshot(slots, alive_mask, n_alive, t, C, env)
                    for idx_new in new_slots
                        r_n = slots[idx_new]
                        b_cached[idx_new] = _validate_nonneg_rate(Float64(prob.birth_rate(r_n, st_post, t)), "birth_rate", t)
                        hi, tdi = invert_hazard(prob.intrinsic_hazard, r_n.mark, t, t1, E_intr[idx_new], env)
                        intr_hit[idx_new] = hi
                        intr_deadline[idx_new] = hi ? tdi : Inf
                    end
                end
            end

            if is_sep && inv_births && n_alive > 0
                st_post = _build_state_snapshot(slots, alive_mask, n_alive, t, C, env)
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    b_cached[i] = _validate_nonneg_rate(Float64(prob.birth_rate(slots[i], st_post, t)), "birth_rate", t)
                end
            end
            if is_sep && inv_intr && n_alive > 0
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    hi, tdi = invert_hazard(prob.intrinsic_hazard, slots[i].mark, t, t1, E_intr[i], env)
                    intr_hit[i] = hi
                    intr_deadline[i] = hi ? tdi : Inf
                end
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
            # F22: When require_mate == true (biparental rules), absent mate aborts birth opportunity
            child_mark = (prob.require_mate && mate_rec === nothing) ? nothing :
                         prob.offspring_mark(rec, mate_rec, pre_state, t, draws)
            # Refresh parent's next birth threshold strictly from (parent.lineage, opp + 1)
            t_ref_birth[best_slot] = t
            E_birth[best_slot] = draw_exp(noise, LANE_MARK_BIRTH, rec.lineage, opp + 1)
            if child_mark !== nothing
                cm = convert(M, child_mark)
                cid = _make_child_id(ID, child_key, next_int_id)
                push!(seen_ids, cid)
                push!(seen_keys, child_key)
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
                idx_c = add_individual_slot!(child_rec, t, eb_c, ei_c, tc_c, 0.0, false, Inf)
                n_alive += 1
                if is_sep
                    st_c = _build_state_snapshot(slots, alive_mask, n_alive, t, C, env)
                    b_cached[idx_c] = _validate_nonneg_rate(Float64(prob.birth_rate(child_rec, st_c, t)), "birth_rate", t)
                    hi_c, tdi_c = invert_hazard(prob.intrinsic_hazard, child_rec.mark, t, t1, ei_c, env)
                    intr_hit[idx_c] = hi_c
                    intr_deadline[idx_c] = hi_c ? tdi_c : Inf
                end
                if events_out !== nothing
                    push!(events_out, EventRecord{ID, M}(t, :birth, cid, rec.id, p2_id,
                                                         opp, pre_n, n_alive, :birth, cm))
                end
                if pedigree_out !== nothing
                    push!(pedigree_out, PedigreeEdge{ID}(cid, rec.id, p2_id, t, opp))
                end
            end
        end
    end

    final_living = IndividualRecord{ID, M}[_detach_record(slots[i]) for i in eachindex(slots) if alive_mask[i]]
    sort!(final_living; by = r -> r.lineage)
    return MarkedPopulationSolution{ID, M, C_out}(
        t_out, n_out, census_out, events_out, final_living, pedigree_out,
        retcode, first_ext, n_events, prob.coupling_guarantee, prob.tspan, initial_founders_snap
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
    env = deepcopy(prob.environment)  # F18: isolate mutable environment per solve

    founders = IndividualRecord{ID, M}[
        IndividualRecord{ID, M}(r.id, r.lineage, r.parent1, r.parent2, r.birth_time,
                                deepcopy(r.mark), r.birth_count, r.alive,
                                (track_lineage_paths && r.lineage_path === nothing) ?
                                    (Int128(r.lineage.lo), Int[]) :
                                    (r.lineage_path === nothing ? nothing : (r.lineage_path[1], copy(r.lineage_path[2]))))
        for r in prob.initial_individuals
    ]
    sort!(founders; by = r -> r.lineage)
    initial_founders_snap = IndividualRecord{ID, M}[_detach_record(r) for r in founders]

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

    # Persistent biological identity registry across entire simulation (F12)
    seen_ids = Set{ID}()
    seen_keys = Set{LineageKey}()
    next_int_id = Ref(0)
    for r in founders
        push!(seen_ids, r.id)
        push!(seen_keys, r.lineage)
        if ID <: Integer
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
            dt_b = eb / bi
            if dt_b <= (t1 - t0) && ((t1 > t0) || eb <= 0.0)
                push!(birth_heap, _MarkedHeapEntry(dt_b, r.lineage, i, gens[i]))
            end
        end
        hit_i, t_di = invert_hazard(prob.intrinsic_hazard, r.mark, t0, t1, ei, env)
        hit_i && push!(intr_heap, _MarkedHeapEntry(t_di - t0, r.lineage, i, gens[i]))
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

    # Exact O(1) fast-path for built-in LinearCrowdingRate/ZeroCrowdingRate/_ConstantBirthRate;
    # real living-population snapshot for any custom user callback (F07, F19).
    @inline function _eval_crowding_rate(n_a::Int, t_now::Float64, C_now::Float64, env_now)::Float64
        n_a <= 0 && return 0.0
        if prob.crowding_rate isa ZeroCrowdingRate
            return 0.0
        elseif prob.crowding_rate isa LinearCrowdingRate
            return _validate_nonneg_rate(Float64(n_a) / prob.crowding_rate.K, "crowding_rate", t_now)
        else
            st_c = _build_state_snapshot(slots, alive_mask, n_a, t_now, C_now, env_now)
            return _validate_nonneg_rate(Float64(prob.crowding_rate(st_c, t_now)), "crowding_rate", t_now)
        end
    end

    @inline function _eval_birth_rate(rec::IndividualRecord{ID, M}, n_a::Int, t_now::Float64, C_now::Float64, env_now)::Float64
        if prob.birth_rate isa _ConstantBirthRate
            return prob.birth_rate.rate
        else
            st_b = _build_state_snapshot(slots, alive_mask, n_a, t_now, C_now, env_now)
            return _validate_nonneg_rate(Float64(prob.birth_rate(rec, st_b, t_now)), "birth_rate", t_now)
        end
    end

    @inline function emit_save_up_to!(t_limit::Float64, inclusive::Bool, c_rate_cur::Float64)
        while save_idx <= n_save
            ts_k = save_ts[save_idx]
            if inclusive ? (ts_k <= t_limit) : (ts_k < t_limit)
                C_k = C + c_rate_cur * max(0.0, ts_k - t)
                st_k = _build_state_snapshot(slots, alive_mask, n_alive, ts_k, C_k, env)
                push!(t_out, ts_k)
                push!(n_out, n_alive)
                push!(census_out, prob.census_fn(st_k))
                save_idx += 1
            else
                break
            end
        end
    end

    # Periodic heap compaction when stale entries exceed 4x living count (bounds memory on long turnover)
    function compact_heaps_if_needed!()
        thresh = max(128, 4 * max(n_alive, 1))
        if length(birth_heap) > thresh
            bh_new = BinaryMinHeap{_MarkedHeapEntry}()
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                bi = b_rate_slot[i]
                if bi > 0.0
                    dt_b = max(0.0, (E_birth_ref[i] / bi) - (t - t_ref_birth[i]))
                    if dt_b <= (t1 - t) && ((t1 > t) || E_birth_ref[i] <= 0.0)
                        push!(bh_new, _MarkedHeapEntry((t_ref_birth[i] - t0) + E_birth_ref[i] / bi, slots[i].lineage, i, gens[i]))
                    end
                end
            end
            birth_heap = bh_new
        end
        if length(intr_heap) > thresh
            ih_new = BinaryMinHeap{_MarkedHeapEntry}()
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                hit_i, t_di = invert_hazard(prob.intrinsic_hazard, slots[i].mark, t_ref_intr[i], t1, E_intr_ref[i], env)
                hit_i && push!(ih_new, _MarkedHeapEntry(t_di - t0, slots[i].lineage, i, gens[i]))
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

    @inline function allocate_slot_only!(rec::IndividualRecord{ID, M}, t_now::Float64,
                                         eb::Float64, ei::Float64, tc::Float64)::Int
        if !isempty(free_slots)
            s = pop!(free_slots)
            slots[s] = rec
            alive_mask[s] = true
            gens[s] += 1
            t_ref_birth[s] = t_now; b_rate_slot[s] = 0.0; E_birth_ref[s] = eb
            t_ref_intr[s] = t_now; E_intr_ref[s] = ei; T_crowd_slot[s] = tc
            return s
        else
            push!(slots, rec)
            push!(alive_mask, true)
            push!(gens, 1)
            push!(t_ref_birth, t_now); push!(b_rate_slot, 0.0); push!(E_birth_ref, eb)
            push!(t_ref_intr, t_now); push!(E_intr_ref, ei); push!(T_crowd_slot, tc)
            return length(slots)
        end
    end

    @inline function push_slot_heaps!(idx::Int, t_now::Float64, bi::Float64)
        r = slots[idx]
        g = gens[idx]
        b_rate_slot[idx] = bi
        if bi > 0.0
            dt_b = E_birth_ref[idx] / bi
            if dt_b <= (t1 - t_now) && ((t1 > t_now) || E_birth_ref[idx] <= 0.0)
                push!(birth_heap, _MarkedHeapEntry((t_now - t0) + dt_b, r.lineage, idx, g))
            end
        end
        hit_i, t_di = invert_hazard(prob.intrinsic_hazard, r.mark, t_now, t1, E_intr_ref[idx], env)
        hit_i && push!(intr_heap, _MarkedHeapEntry(t_di - t0, r.lineage, idx, g))
        push!(crowd_heap, _MarkedHeapEntry(T_crowd_slot[idx], r.lineage, idx, g))
    end

    n_events = 0
    retcode = SciMLBase.ReturnCode.Success

    while true
        # F14: Only exit early on extinction when NO remaining scheduled actions exist
        if n_alive == 0
            first_ext === nothing && (first_ext = t)
            if act_idx > n_acts
                emit_save_up_to!(t1, true, 0.0)
                break
            end
        end

        t_act_next = act_idx <= n_acts ? acts[act_idx].time : Inf
        t_knot_next = _next_user_knot(prob.hazard_knots_fn, env, t, t1)
        t_horizon = min(t1, t_act_next, t_knot_next)
        dt_rem = max(0.0, t_horizon - t)

        c_rate = _eval_crowding_rate(n_alive, t, C, env)

        best_dt = Inf
        best_t = Inf
        best_lineage = LineageKey(typemax(UInt64), typemax(UInt64))
        best_rank = 99  # 1 = death_intrinsic, 2 = death_crowding, 3 = birth
        best_slot = 0

        if n_alive > 0
            # Peek earliest valid entry from each of the 3 heaps in O(log N) amortized
            e_intr = _peek_valid_heap!(intr_heap, alive_mask, gens)
            e_crowd = _peek_valid_heap!(crowd_heap, alive_mask, gens)
            e_birth = _peek_valid_heap!(birth_heap, alive_mask, gens)

            if e_intr !== nothing && (t0 + e_intr.key_val) <= t_horizon
                dt_i = max(0.0, e_intr.key_val - (t - t0))
                if (dt_i < dt_rem || (dt_i == dt_rem && (dt_rem > 0.0 || dt_i <= 0.0))) &&
                   _candidate_better(dt_i, e_intr.lineage, 1, best_dt, best_lineage, best_rank, alg.tie_tol)
                    best_dt = dt_i
                    best_t = min(t_horizon, t0 + e_intr.key_val)
                    best_lineage = e_intr.lineage
                    best_rank = 1
                    best_slot = e_intr.slot
                end
            end

            if e_crowd !== nothing && c_rate > 0.0
                rem_c = max(0.0, e_crowd.key_val - C)
                dt_c = rem_c / c_rate
                if dt_c <= dt_rem && (dt_rem > 0.0 || rem_c <= 0.0)
                    if _candidate_better(dt_c, e_crowd.lineage, 2, best_dt, best_lineage, best_rank, alg.tie_tol)
                        best_dt = dt_c
                        best_t = min(t_horizon, t + dt_c)
                        best_lineage = e_crowd.lineage
                        best_rank = 2
                        best_slot = e_crowd.slot
                    end
                end
            end

            if e_birth !== nothing
                s_b = e_birth.slot
                bi_s = b_rate_slot[s_b]
                if bi_s > 0.0
                    dt_b = max(0.0, (E_birth_ref[s_b] / bi_s) - (t - t_ref_birth[s_b]))
                    if dt_b <= dt_rem && (dt_rem > 0.0 || dt_b <= 0.0)
                        if _candidate_better(dt_b, e_birth.lineage, 3, best_dt, best_lineage, best_rank, alg.tie_tol)
                            best_dt = dt_b
                            best_t = min(t_horizon, t0 + e_birth.key_val)
                            best_lineage = e_birth.lineage
                            best_rank = 3
                            best_slot = s_b
                        end
                    end
                end
            end
        end

        dt_act = (act_idx <= n_acts && t_act_next <= t1) ? max(0.0, t_act_next - t) : Inf
        dt_knot = (t_knot_next <= t1) ? max(0.0, t_knot_next - t) : Inf

        is_action = isfinite(dt_act) && (dt_act <= best_dt) && (dt_act <= dt_knot)
        is_knot = (!is_action) && isfinite(dt_knot) && (dt_knot <= best_dt)
        is_stoch = (!is_action) && (!is_knot) && (best_slot > 0) && (best_dt <= t1 - t)

        if !is_action && !is_knot && !is_stoch
            dt_end = t1 - t
            if dt_end > 0.0
                emit_save_up_to!(t1, false, c_rate)
                C += c_rate * dt_end
                t = t1
            end
            emit_save_up_to!(t1, true, 0.0)
            break
        end

        t_next = is_action ? t_act_next : (is_knot ? t_knot_next : best_t)
        dt_step = is_action ? dt_act : (is_knot ? dt_knot : best_dt)

        if census_timing === :pre_action
            emit_save_up_to!(t_next, true, c_rate)
        elseif t_next > t
            emit_save_up_to!(t_next, false, c_rate)
        end

        if dt_step > 0.0
            C += c_rate * dt_step
        end
        t = t_next

        if is_knot
            # Rebuild birth heap at user hazard knot if birth_rate is not constant (F06)
            if !(prob.birth_rate isa _ConstantBirthRate) && n_alive > 0
                bh_new = BinaryMinHeap{_MarkedHeapEntry}()
                st_k = _build_state_snapshot(slots, alive_mask, n_alive, t, C, env)
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    dt_i = t - t_ref_birth[i]
                    if dt_i > 0.0 && b_rate_slot[i] > 0.0
                        E_birth_ref[i] = max(0.0, E_birth_ref[i] - b_rate_slot[i] * dt_i)
                    end
                    t_ref_birth[i] = t
                    bi = _validate_nonneg_rate(Float64(prob.birth_rate(slots[i], st_k, t)), "birth_rate", t)
                    b_rate_slot[i] = bi
                    if bi > 0.0
                        dt_b = E_birth_ref[i] / bi
                        if dt_b <= (t1 - t) && ((t1 > t) || E_birth_ref[i] <= 0.0)
                            push!(bh_new, _MarkedHeapEntry((t - t0) + dt_b, slots[i].lineage, i, gens[i]))
                        end
                    end
                end
                birth_heap = bh_new
            end
            continue
        end

        if is_action
            old_env = env
            inv_births = false
            inv_intr = false
            j_end = act_idx
            while j_end <= n_acts && acts[j_end].time == t
                inv = acts[j_end].invalidates
                if inv === :all || inv === :births
                    inv_births = true
                end
                if inv === :all || inv === :intrinsic
                    inv_intr = true
                end
                j_end += 1
            end

            # Advance residual thresholds of surviving individuals up to t BEFORE env mutates
            if inv_births
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    dt_i = t - t_ref_birth[i]
                    if dt_i > 0.0 && b_rate_slot[i] > 0.0
                        E_birth_ref[i] = max(0.0, E_birth_ref[i] - b_rate_slot[i] * dt_i)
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

            # F15: Collect introduced records during tied-action batch; evaluate rates & push heaps AFTER final env!
            pending_intros = Tuple{IndividualRecord{ID, M}, Float64, Float64, Float64}[]
            while act_idx < j_end
                act = acts[act_idx]
                pre_n = n_alive
                ctx = ActionContext{ID, M, Any}(t, act_idx, env, Tuple{M, Union{Nothing, UInt64}}[], Any[])
                act.apply!(ctx)
                env = ctx.environment
                if !isempty(ctx._added_marks) && !act.can_introduce
                    throw(ArgumentError("MarkedAction `$(act.id)` called `introduce!` but was constructed with `can_introduce = false`."))
                end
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
                            n_before_cull = n_alive
                            rec.alive = false
                            alive_mask[i] = false
                            gens[i] += 1
                            n_alive -= 1
                            push!(free_slots, i)
                            if events_out !== nothing
                                push!(events_out, EventRecord{ID, M}(t, :cull, rec.id, rec.parent1, rec.parent2,
                                                                     rec.birth_count, n_before_cull, n_alive, act.id, rec.mark))
                            end
                        end
                    end
                end
                for (intro_ord, (mk, fid)) in enumerate(ctx._added_marks)
                    ck = fid === nothing ? _action_intro_lineage_key(act_idx, intro_ord) : founder_lineage_key(fid)
                    cid = _make_child_id(ID, ck, next_int_id)
                    cid in seen_ids && throw(ArgumentError("Action `$(act.id)` introduced duplicate individual ID $cid at t=$t."))
                    ck in seen_keys && throw(ArgumentError("Action `$(act.id)` introduced duplicate LineageKey $ck at t=$t."))
                    push!(seen_ids, cid)
                    push!(seen_keys, ck)
                    lp = track_lineage_paths ? (fid === nothing ? (-Int128(act_idx), Int[intro_ord]) : (Int128(fid), Int[])) : nothing
                    rec_new = IndividualRecord{ID, M}(cid, ck, nothing, nothing, t, mk, 0, true, lp)
                    eb = draw_exp(noise, LANE_MARK_BIRTH, ck, 1)
                    ei = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, ck, 1)
                    tc = C + draw_exp(noise, LANE_MARK_DEATH_CROWDING, ck, 1)
                    push!(pending_intros, (rec_new, eb, ei, tc))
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

            # Allocate slots for all introduced individuals first, then evaluate under final post-batch env (F15)
            new_slots = Int[]
            for (rec_new, eb, ei, tc) in pending_intros
                push!(new_slots, allocate_slot_only!(rec_new, t, eb, ei, tc))
            end

            # Rebuild invalidated heaps under final post-batch env, or push newly added slots
            if inv_births
                bh_new = BinaryMinHeap{_MarkedHeapEntry}()
                st_b_post = (prob.birth_rate isa _ConstantBirthRate || n_alive == 0) ? nothing :
                            _build_state_snapshot(slots, alive_mask, n_alive, t, C, env)
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    bi = prob.birth_rate isa _ConstantBirthRate ? prob.birth_rate.rate :
                         _validate_nonneg_rate(Float64(prob.birth_rate(slots[i], st_b_post, t)), "birth_rate", t)
                    b_rate_slot[i] = bi
                    if bi > 0.0
                        dt_b = E_birth_ref[i] / bi
                        if dt_b <= (t1 - t) && ((t1 > t) || E_birth_ref[i] <= 0.0)
                            push!(bh_new, _MarkedHeapEntry((t - t0) + dt_b, slots[i].lineage, i, gens[i]))
                        end
                    end
                end
                birth_heap = bh_new
            elseif !isempty(new_slots)
                st_b_post = (prob.birth_rate isa _ConstantBirthRate) ? nothing :
                            _build_state_snapshot(slots, alive_mask, n_alive, t, C, env)
                for idx_new in new_slots
                    bi = prob.birth_rate isa _ConstantBirthRate ? prob.birth_rate.rate :
                         _validate_nonneg_rate(Float64(prob.birth_rate(slots[idx_new], st_b_post, t)), "birth_rate", t)
                    b_rate_slot[idx_new] = bi
                    if bi > 0.0
                        dt_b = E_birth_ref[idx_new] / bi
                        if dt_b <= (t1 - t) && ((t1 > t) || E_birth_ref[idx_new] <= 0.0)
                            push!(birth_heap, _MarkedHeapEntry((t - t0) + dt_b, slots[idx_new].lineage, idx_new, gens[idx_new]))
                        end
                    end
                end
            end

            if inv_intr
                ih_new = BinaryMinHeap{_MarkedHeapEntry}()
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    hit_i, t_di = invert_hazard(prob.intrinsic_hazard, slots[i].mark, t, t1, E_intr_ref[i], env)
                    hit_i && push!(ih_new, _MarkedHeapEntry(t_di - t0, slots[i].lineage, i, gens[i]))
                end
                intr_heap = ih_new
            elseif !isempty(new_slots)
                for idx_new in new_slots
                    hit_i, t_di = invert_hazard(prob.intrinsic_hazard, slots[idx_new].mark, t, t1, E_intr_ref[idx_new], env)
                    hit_i && push!(intr_heap, _MarkedHeapEntry(t_di - t0, slots[idx_new].lineage, idx_new, gens[idx_new]))
                end
            end

            for idx_new in new_slots
                push!(crowd_heap, _MarkedHeapEntry(T_crowd_slot[idx_new], slots[idx_new].lineage, idx_new, gens[idx_new]))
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
            # F07: Always pass a real living-population snapshot to mate_selector & offspring_mark
            pre_state = _build_state_snapshot(slots, alive_mask, n_alive, t, C, env)
            mate_rec = _select_mate(prob.mate_selector, rec, pre_state, t, draws)
            # F22: When require_mate == true (biparental rules), absent mate aborts birth opportunity
            child_mark = (prob.require_mate && mate_rec === nothing) ? nothing :
                         prob.offspring_mark(rec, mate_rec, pre_state, t, draws)
            # Refresh parent's next birth clock
            eb_next = draw_exp(noise, LANE_MARK_BIRTH, rec.lineage, opp + 1)
            t_ref_birth[best_slot] = t
            E_birth_ref[best_slot] = eb_next
            bi_p = b_rate_slot[best_slot]
            if bi_p > 0.0
                dt_bn = eb_next / bi_p
                if dt_bn <= (t1 - t) && ((t1 > t) || eb_next <= 0.0)
                    push!(birth_heap, _MarkedHeapEntry((t - t0) + dt_bn, rec.lineage, best_slot, gens[best_slot]))
                end
            end
            if child_mark !== nothing
                cm = convert(M, child_mark)
                cid = _make_child_id(ID, child_key, next_int_id)
                push!(seen_ids, cid)
                push!(seen_keys, child_key)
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
                idx_c = allocate_slot_only!(child_rec, t, eb_c, ei_c, tc_c)
                n_alive += 1
                bi_c = _eval_birth_rate(child_rec, n_alive, t, C, env)
                push_slot_heaps!(idx_c, t, bi_c)
                if events_out !== nothing
                    push!(events_out, EventRecord{ID, M}(t, :birth, cid, rec.id, p2_id,
                                                         opp, pre_n, n_alive, :birth, cm))
                end
                if pedigree_out !== nothing
                    push!(pedigree_out, PedigreeEdge{ID}(cid, rec.id, p2_id, t, opp))
                end
            end
        end
    end

    final_living = IndividualRecord{ID, M}[_detach_record(slots[i]) for i in eachindex(slots) if alive_mask[i]]
    sort!(final_living; by = r -> r.lineage)
    return MarkedPopulationSolution{ID, M, C_out}(
        t_out, n_out, census_out, events_out, final_living, pedigree_out,
        retcode, first_ext, n_events, prob.coupling_guarantee, prob.tspan, initial_founders_snap
    )
end

# ---------------------------------------------------------------------------
# Public solve() Entry Point (SciMLBase.solve)
# ---------------------------------------------------------------------------

function _default_equivalence_for_guarantee(guarantee::Symbol)::Symbol
    guarantee === :lineage_keyed && return :lineage_replay
    guarantee === :shared_candidates && return :identities
    guarantee === :common_time_change && return :counts
    return :marginal
end

"""
    SciMLBase.solve(prob::MarkedPopulationProblem, alg::AbstractMarkedSolver = MarkedHeapSolver();
                    saveat = nothing, save_events = false, save_pedigree = false,
                    census_timing = :pre_action, track_lineage_paths = false,
                    equivalence = nothing) -> MarkedPopulationSolution

Simulate a continuous-time marked parent-linked population process (ADR-009).
Validates compatibility via [`supports`](@ref) before running either the reference
`O(N)` [`MarkedScanSolver`](@ref) or the accelerated `O(log N)` [`MarkedHeapSolver`](@ref).
When `equivalence === nothing`, validates against the equivalence contract implied by
`prob.coupling_guarantee`.
"""
function SciMLBase.solve(prob::MarkedPopulationProblem,
                         alg::AbstractMarkedSolver = MarkedHeapSolver();
                         saveat = nothing,
                         save_events::Bool = false,
                         save_pedigree::Bool = false,
                         census_timing::Symbol = :pre_action,
                         track_lineage_paths::Bool = false,
                         equivalence::Union{Nothing, Symbol} = nothing)
    eff_equiv = equivalence === nothing ? _default_equivalence_for_guarantee(prob.coupling_guarantee) : equivalence
    rep = supports(prob, alg, eff_equiv)
    if !rep.supported
        throw(ArgumentError("MarkedPopulationProblem is not supported by $(typeof(alg)) under equivalence `:$eff_equiv`:\n  - " *
                            join(rep.reasons, "\n  - ")))
    end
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
