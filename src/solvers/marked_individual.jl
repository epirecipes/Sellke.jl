# ===========================================================================
# Marked Population Event Solvers: MarkedScanSolver (Oracle) & MarkedHeapSolver
# (ADR-009 / SK-01 & SK-02)
# Included inside `Sellke.Experimental`.
# ===========================================================================

# Deterministic 128-bit LineageKey for scheduled action introductions (disjoint from founders).
# Keyed by (stable action id hash, per-id occurrence ordinal, intro ordinal) so unrelated actions
# with distinct ids do not perturb coupled introduction tapes (W23).
const _ACTION_INTRO_K0 = 0x73656c6c6b655f61  # "sellke_a"
const _ACTION_INTRO_K1 = 0x6374696f6e5f696e  # "ction_in"

@inline function _action_intro_lineage_key(act_id::Symbol, id_occ::Int, intro_ordinal::Int)::LineageKey
    # Stable 64-bit FNV-1a hash of Symbol string (session- and architecture-independent)
    h = UInt64(0xcbf29ce484222325)
    for b in codeunits(String(act_id))
        h = xor(h, UInt64(b)) * UInt64(0x100000001b3)
    end
    w = philox4x64_10(h, UInt64(id_occ), UInt64(intro_ordinal), UInt64(2),
                      _ACTION_INTRO_K0, _ACTION_INTRO_K1)
    hi = w[1] == UInt64(0) ? UInt64(2) : w[1]
    return LineageKey(hi, w[2])
end

@inline function _make_child_id(::Type{LineageKey}, child_key::LineageKey, ::Base.RefValue{LineageKey})::LineageKey
    return child_key
end
# W18: Support both fixed-width integers (checked against typemax) and unbounded BigInt without typemax
@inline function _make_child_id(::Type{ID}, ::LineageKey, next_int_id::Base.RefValue{ID})::ID where {ID <: Base.BitInteger}
    next_int_id[] == typemax(ID) &&
        throw(OverflowError("Exhausted representable IDs for type `$ID` (reached typemax = $(typemax(ID)))."))
    next_int_id[] = next_int_id[] + one(ID)
    return next_int_id[]
end
@inline function _make_child_id(::Type{ID}, ::LineageKey, next_int_id::Base.RefValue{ID})::ID where {ID <: Integer}
    next_int_id[] = next_int_id[] + one(ID)
    return next_int_id[]
end
@inline function _make_child_id(::Type{ID}, child_key::LineageKey, ::Any) where {ID}
    throw(ArgumentError("Custom IndividualRecord ID type `$ID` requires LineageKey or non-Bool Integer IDs."))
end

@inline function _init_id_counter(::Type{LineageKey}, founders)
    return Ref(LineageKey(UInt64(0), UInt64(0)))
end
@inline function _init_id_counter(::Type{ID}, founders) where {ID <: Integer}
    mx = zero(ID)
    for r in founders
        if r.id > mx
            mx = r.id
        end
    end
    return Ref(mx)
end

# Unified checked registration for ALL births and introductions (V16)
@inline function _register_identity!(seen_ids::Set{ID}, seen_keys::Set{LineageKey},
                                     cid::ID, ckey::LineageKey, label::AbstractString, t_abs::Float64) where {ID}
    cid in seen_ids && throw(ArgumentError("$label produced duplicate individual ID $cid at t=$t_abs."))
    ckey in seen_keys && throw(ArgumentError("$label produced duplicate LineageKey $ckey at t=$t_abs."))
    push!(seen_ids, cid)
    push!(seen_keys, ckey)
    return nothing
end

@inline function _validate_nonneg_rate(rate::Float64, label::String, t::Float64)::Float64
    if rate < 0.0
        rate >= -1e-12 && return 0.0
        throw(DomainError(rate, "$label returned negative rate $rate at t=$t."))
    end
    isfinite(rate) || throw(DomainError(rate, "$label returned non-finite rate $rate at t=$t."))
    return rate
end

# Exact integer-indexed scalar saveat grid preserving ALL representable interior points (V21, W16)
@inline function _resolve_saveat(saveat, t0::Float64, t1::Float64)::Vector{Float64}
    t0c, t1c = _canon_time(t0), _canon_time(t1)
    if saveat === nothing
        return t0c == t1c ? Float64[t0c] : Float64[t0c, t1c]
    elseif saveat isa Real
        dt = Float64(saveat)
        (isfinite(dt) && dt > 0.0) || throw(ArgumentError("Scalar saveat step must be finite and > 0; got $dt."))
        out = Float64[t0c]
        t1c <= t0c && return out
        k = 1
        while true
            off = k * dt
            !isfinite(off) && break
            tk = _canon_time(t0c + off)
            (!isfinite(tk) || tk >= t1c) && break
            if tk > out[end]
                push!(out, tk)
            end
            k += 1
        end
        if out[end] < t1c
            push!(out, t1c)
        end
        return out
    else
        ts = sort!(unique!(Float64[_canon_time(Float64(x)) for x in saveat]))
        all(x -> isfinite(x) && t0c <= x <= t1c, ts) ||
            throw(ArgumentError("All saveat times must be finite and lie in [$t0c, $t1c]."))
        return ts
    end
end

# Next strictly-future breakpoint in compensated relative coordinates (t_orig, τ_hi, τ_lo) (F06, W08, W15)
@inline function _next_user_knot_rel_dd(knots_fn, env, t0::Float64,
                                        τ_hi::Float64, τ_lo::Float64,
                                        T_end_hi::Float64, T_end_lo::Float64)::Tuple{Bool, Float64, Float64, Float64}
    (knots_fn === nothing || _dd_cmp(τ_hi, τ_lo, T_end_hi, T_end_lo) >= 0) && return (false, Inf, Inf, 0.0)
    ks = knots_fn(env)
    found = false
    best_orig = Inf
    best_hi = Inf
    best_lo = 0.0
    for k in ks
        kf = _canon_time(Float64(k))
        if isfinite(kf)
            τk_hi, τk_lo = _dd_sub(kf, 0.0, t0, 0.0)
            if isfinite(τk_hi) && _dd_gt(τk_hi, τk_lo, τ_hi, τ_lo) && _dd_le(τk_hi, τk_lo, T_end_hi, T_end_lo)
                if !found || _dd_lt(τk_hi, τk_lo, best_hi, best_lo)
                    found = true
                    best_orig = kf
                    best_hi = τk_hi
                    best_lo = τk_lo
                end
            end
        end
    end
    return (found, best_orig, best_hi, best_lo)
end

# Check whether any user knot coincides exactly with compensated relative time (τ_hi, τ_lo) (V09, W08)
@inline function _has_user_knot_at_rel_dd(knots_fn, env, t0::Float64, τ_hi::Float64, τ_lo::Float64)::Bool
    knots_fn === nothing && return false
    ks = knots_fn(env)
    for k in ks
        kf = _canon_time(Float64(k))
        if isfinite(kf)
            τk_hi, τk_lo = _dd_sub(kf, 0.0, t0, 0.0)
            if _dd_cmp(τk_hi, τk_lo, τ_hi, τ_lo) == 0
                return true
            end
        end
    end
    return false
end

# Canonical (lineage, rank) comparison for tied candidates within [τ_min, τ_cap] (V15)
@inline function _tie_winner_better(lin_a::LineageKey, rank_a::Int,
                                    lin_b::LineageKey, rank_b::Int)::Bool
    lin_a < lin_b && return true
    lin_a > lin_b && return false
    return rank_a < rank_b
end

# Compensated 106-bit heap entry ordered strictly by (key_hi, key_lo, lineage, slot)
struct _MarkedHeapEntry
    key_hi::Float64
    key_lo::Float64
    lineage::LineageKey
    slot::Int
    gen::Int
end

@inline function Base.isless(a::_MarkedHeapEntry, b::_MarkedHeapEntry)::Bool
    a.key_hi < b.key_hi && return true
    a.key_hi > b.key_hi && return false
    a.key_lo < b.key_lo && return true
    a.key_lo > b.key_lo && return false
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
Deep-copies `new_env` to preserve replay and concurrency isolation across solves.
"""
function set_environment!(ctx::ActionContext, new_env)
    ctx.environment = deepcopy(new_env)
    return ctx
end

"""
    introduce!(ctx::ActionContext, mark; founder_id = nothing)

Introduce a new individual with `mark` during a scheduled [`MarkedAction`](@ref)
(the action must be constructed with `can_introduce = true`).

When `founder_id === nothing`, the introduced individual receives a deterministic 128-bit
`LineageKey` derived from `(act.id, occurrence_of_id, intro_ordinal)` (invariant to inserting
unrelated actions with distinct `id`s); pass an explicit `founder_id` for manual cross-arm coupling.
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
during a scheduled [`MarkedAction`](@ref). `predicate` receives a detached read-only copy of
each living record.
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

# Build detached dense living-individuals snapshot with deep-copied environment (F13, V17)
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
    return MarkedPopulationState{ID, M, E}(living, n_alive, _canon_time(t), C, deepcopy(env))
end

# Authoritative mate lookup resolving callback-selected biological identity against the solver's
# own live slots registry using a dedicated isolated snapshot (V25, W21).
function _select_mate_authoritative(mate_selector,
                                    parent_snap::IndividualRecord{ID, M},
                                    slots::Vector{IndividualRecord{ID, M}},
                                    alive_mask::BitVector,
                                    mate_state::MarkedPopulationState{ID, M, E},
                                    t::Float64, draws::MarkedDraws) where {ID, M, E}
    mate_selector === nothing && return nothing
    eligible = living_individuals_sorted(mate_state)
    mate_cand = mate_selector(_detach_record(parent_snap), eligible, mate_state, t, draws)
    mate_cand === nothing && return nothing
    @inbounds for i in eachindex(slots)
        alive_mask[i] || continue
        r = slots[i]
        if r.id == mate_cand.id && r.lineage == mate_cand.lineage
            return _detach_record(r)
        end
    end
    throw(ArgumentError("mate_selector returned individual $(mate_cand.id) which is not living in the current population at t=$t."))
end

# Shared compensated-time birth deadline helper (exact exposure check first -> fixes W07, W09, V11, V14)
@inline function _compute_birth_deadline_rel_dd(prob::MarkedPopulationProblem,
                                                rec::IndividualRecord,
                                                state::Union{Nothing, MarkedPopulationState},
                                                t0::Float64,
                                                τ_ref_hi::Float64, τ_ref_lo::Float64,
                                                T_end_hi::Float64, T_end_lo::Float64,
                                                E_b::Float64, bi::Float64)::Tuple{Bool, Float64, Float64}
    E_b <= 0.0 && return (true, τ_ref_hi, τ_ref_lo)
    d_hi, d_lo = _dd_sub(T_end_hi, T_end_lo, τ_ref_hi, τ_ref_lo)
    # W07: Zero remaining duration can NEVER cross a positive threshold (prevents terminal-intro fictitious births)
    (d_hi < 0.0 || (d_hi == 0.0 && d_lo <= 0.0)) && return (false, Inf, 0.0)
    if prob.birth_hazard !== nothing
        return _invert_birth_hazard_rel_dd(prob.birth_hazard, rec, state, t0,
                                           τ_ref_hi, τ_ref_lo, T_end_hi, T_end_lo, E_b)
    else
        bi <= 0.0 && return (false, Inf, 0.0)
        rem_T_ef = _ef_add(_ef(d_hi), _ef(d_lo))
        avail_ef = _ef_mul(_ef(bi), rem_T_ef)
        E_ef = _ef(E_b)
        _ef_lt(avail_ef, E_ef) && return (false, Inf, 0.0)
        dt_b = _ef_to_f64(_ef_div(E_ef, _ef(bi)))
        h_hi, h_lo = _dd_add(τ_ref_hi, τ_ref_lo, dt_b, 0.0)
        if _dd_gt(h_hi, h_lo, T_end_hi, T_end_lo)
            return (true, T_end_hi, T_end_lo)
        elseif _dd_lt(h_hi, h_lo, τ_ref_hi, τ_ref_lo)
            return (true, τ_ref_hi, τ_ref_lo)
        end
        return (true, h_hi, h_lo)
    end
end

# Shared compensated-time crowding helpers (supports crowding_rate & crowding_integral, V08, V18, W07, W09, W10)
@inline function _crowding_step_delta_dd(prob::MarkedPopulationProblem,
                                         state_cur::Union{Nothing, MarkedPopulationState},
                                         c_rate::Float64,
                                         t0::Float64,
                                         τa_hi::Float64, τa_lo::Float64,
                                         τb_hi::Float64, τb_lo::Float64)::Float64
    d_hi, d_lo = _dd_sub(τb_hi, τb_lo, τa_hi, τa_lo)
    (d_hi < 0.0 || (d_hi == 0.0 && d_lo <= 0.0)) && return 0.0
    if prob.crowding_integral !== nothing
        return _crowding_hazard_integral_rel_dd(prob.crowding_integral, state_cur, t0,
                                                τa_hi, τa_lo, τb_hi, τb_lo)
    else
        c_rate == 0.0 && return 0.0
        return _ef_to_f64(_ef_mul(_ef(c_rate), _ef_add(_ef(d_hi), _ef(d_lo))))
    end
end

@inline function _crowding_candidate_rel_dd(prob::MarkedPopulationProblem,
                                            state_cur::Union{Nothing, MarkedPopulationState},
                                            c_rate::Float64,
                                            t0::Float64,
                                            τ_hi::Float64, τ_lo::Float64,
                                            τh_hi::Float64, τh_lo::Float64,
                                            C_rel_hi::Float64, C_rel_lo::Float64,
                                            Tc_hi::Float64, Tc_lo::Float64)::Tuple{Bool, Float64, Float64}
    r_hi, r_lo = _dd_sub(Tc_hi, Tc_lo, C_rel_hi, C_rel_lo)
    # Already-exhausted crowding threshold fires immediately even if rate dropped to 0 (V09)
    (r_hi < 0.0 || (r_hi == 0.0 && r_lo <= 0.0)) && return (true, τ_hi, τ_lo)
    d_hi, d_lo = _dd_sub(τh_hi, τh_lo, τ_hi, τ_lo)
    # W07: Zero remaining duration cannot cross a positive crowding threshold
    (d_hi < 0.0 || (d_hi == 0.0 && d_lo <= 0.0)) && return (false, Inf, 0.0)
    rem_c = r_hi + r_lo
    if prob.crowding_integral !== nothing
        return _invert_crowding_hazard_rel_dd(prob.crowding_integral, state_cur, t0,
                                              τ_hi, τ_lo, τh_hi, τh_lo, rem_c)
    else
        c_rate <= 0.0 && return (false, Inf, 0.0)
        rem_T_ef = _ef_add(_ef(d_hi), _ef(d_lo))
        rem_c_ef = _ef_add(_ef(r_hi), _ef(r_lo))
        avail_ef = _ef_mul(_ef(c_rate), rem_T_ef)
        _ef_lt(avail_ef, rem_c_ef) && return (false, Inf, 0.0)
        dt_c = _ef_to_f64(_ef_div(rem_c_ef, _ef(c_rate)))
        h_hi, h_lo = _dd_add(τ_hi, τ_lo, dt_c, 0.0)
        if _dd_gt(h_hi, h_lo, τh_hi, τh_lo)
            return (true, τh_hi, τh_lo)
        elseif _dd_lt(h_hi, h_lo, τ_hi, τ_lo)
            return (true, τ_hi, τ_lo)
        end
        return (true, h_hi, h_lo)
    end
end

@inline function _t_abs_from_dd(t0::Float64, t1::Float64,
                                T_end_hi::Float64, T_end_lo::Float64,
                                τ_hi::Float64, τ_lo::Float64)::Float64
    _dd_le(τ_hi, τ_lo, 0.0, 0.0) && return t0
    _dd_cmp(τ_hi, τ_lo, T_end_hi, T_end_lo) >= 0 && return t1
    s_hi, s_lo = _dd_add(t0, 0.0, τ_hi, τ_lo)
    return clamp(_canon_time(s_hi + s_lo), t0, t1)
end

@inline function _can_short_circuit_extinction(prob::MarkedPopulationProblem)::Bool
    return prob.crowding_integral === nothing &&
           (prob.crowding_rate isa ZeroCrowdingRate || prob.crowding_rate isa LinearCrowdingRate)
end

# W09: Both ConstantBirthRate and ConstantHazard birth clocks are invariant under redundant knots
@inline function _birth_is_constant_builtin(prob::MarkedPopulationProblem)::Bool
    return (prob.birth_hazard === nothing && prob.birth_rate isa ConstantBirthRate) ||
           (prob.birth_hazard isa ConstantHazard)
end

# W19: Infer founder path strictly for valid founder-domain keys (hi == 0 && lo >= 1)
@inline function _initial_lineage_path(r::IndividualRecord, track_lineage_paths::Bool)
    if r.lineage_path !== nothing
        return (r.lineage_path[1], copy(r.lineage_path[2]))
    elseif track_lineage_paths && r.lineage.hi == UInt64(0) && r.lineage.lo >= UInt64(1)
        return (Int128(r.lineage.lo), Int[])
    else
        return nothing
    end
end

# ---------------------------------------------------------------------------
# Reference O(N) Scan Solver: MarkedScanSolver (SK-01 + SK-02 Oracle)
# ---------------------------------------------------------------------------

function _solve_marked_scan(prob::MarkedPopulationProblem{ID, M, BR, BH, OM, IH, CR, CI, MS, CF, E, NT, CS, KF},
                            alg::MarkedScanSolver;
                            saveat = nothing,
                            save_events::Bool = false,
                            save_pedigree::Bool = false,
                            census_timing::Symbol = :pre_action,
                            track_lineage_paths::Bool = false) where {ID, M, BR, BH, OM, IH, CR, CI, MS, CF, E, NT, CS, KF}
    t0, t1 = _canon_time(prob.tspan[1]), _canon_time(prob.tspan[2])
    T_end_hi, T_end_lo = _dd_sub(t1, 0.0, t0, 0.0)
    save_ts = _resolve_saveat(saveat, t0, t1)
    n_save = length(save_ts)
    save_τ_hi = Vector{Float64}(undef, n_save)
    save_τ_lo = Vector{Float64}(undef, n_save)
    for k in 1:n_save
        save_τ_hi[k], save_τ_lo[k] = _dd_sub(save_ts[k], 0.0, t0, 0.0)
    end
    census_timing in (:pre_action, :post_action) ||
        throw(ArgumentError("census_timing must be :pre_action or :post_action; got :$census_timing."))

    noise = prob.noise
    env = deepcopy(prob.environment)
    is_sep = prob.clock_structure isa SeparableClock

    founders = IndividualRecord{ID, M}[
        IndividualRecord{ID, M}(r.id, r.lineage, r.parent1, r.parent2, r.birth_time,
                                deepcopy(r.mark), r.birth_count, r.alive,
                                _initial_lineage_path(r, track_lineage_paths))
        for r in prob.initial_individuals
    ]
    sort!(founders; by = r -> r.lineage)
    initial_founders_snap = IndividualRecord{ID, M}[_detach_record(r) for r in founders]

    n_init = length(founders)
    slots = Vector{IndividualRecord{ID, M}}(undef, n_init)
    alive_mask = falses(n_init)
    gens = ones(Int, n_init)
    free_slots = Int[]

    τ_ref_birth_hi = zeros(Float64, n_init)
    τ_ref_birth_lo = zeros(Float64, n_init)
    E_birth = Vector{Float64}(undef, n_init)
    H_birth_hi = zeros(Float64, n_init)
    H_birth_lo = zeros(Float64, n_init)
    b_cached = zeros(Float64, n_init)
    birth_hit = falses(n_init)
    τ_birth_dl_hi = fill(Inf, n_init)
    τ_birth_dl_lo = zeros(Float64, n_init)

    τ_ref_intr_hi = zeros(Float64, n_init)
    τ_ref_intr_lo = zeros(Float64, n_init)
    E_intr = Vector{Float64}(undef, n_init)
    H_intr_hi = zeros(Float64, n_init)
    H_intr_lo = zeros(Float64, n_init)
    intr_hit = falses(n_init)
    τ_intr_dl_hi = fill(Inf, n_init)
    τ_intr_dl_lo = zeros(Float64, n_init)

    T_crowd_hi = Vector{Float64}(undef, n_init)
    T_crowd_lo = zeros(Float64, n_init)

    seen_ids = Set{ID}()
    seen_keys = Set{LineageKey}()
    next_id_ref = _init_id_counter(ID, founders)
    for r in founders
        push!(seen_ids, r.id)
        push!(seen_keys, r.lineage)
    end

    n_alive = 0
    C_abs_hi, C_abs_lo = 0.0, 0.0
    C_rel_hi, C_rel_lo = 0.0, 0.0

    @inbounds for i in 1:n_init
        r = founders[i]
        slots[i] = r
        if r.alive
            alive_mask[i] = true
            n_alive += 1
        else
            push!(free_slots, i)
            E_birth[i] = Inf; E_intr[i] = Inf; T_crowd_hi[i] = Inf
        end
    end

    @inbounds for i in 1:n_init
        alive_mask[i] || continue
        r = slots[i]
        E_birth[i] = draw_exp(noise, LANE_MARK_BIRTH, r.lineage, r.birth_count + 1)
        E_intr[i] = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, r.lineage, 1)
        T_crowd_hi[i], T_crowd_lo[i] = _dd_add(C_rel_hi, C_rel_lo,
                                               draw_exp(noise, LANE_MARK_DEATH_CROWDING, r.lineage, 1), 0.0)
    end

    acts = MarkedAction[a for a in prob.actions if t0 <= a.time <= t1]
    n_acts = length(acts)
    act_τ_hi = Vector{Float64}(undef, n_acts)
    act_τ_lo = Vector{Float64}(undef, n_acts)
    for k in 1:n_acts
        act_τ_hi[k], act_τ_lo[k] = _dd_sub(acts[k].time, 0.0, t0, 0.0)
    end
    act_idx = 1
    action_id_counts = Dict{Symbol, Int}()

    clocks_initialized = false
    @inline function _init_separable_clocks!(τ_hi_now::Float64, τ_lo_now::Float64, t_now::Float64)
        clocks_initialized && return nothing
        clocks_initialized = true
        is_sep || return nothing
        _dd_cmp(τ_hi_now, τ_lo_now, T_end_hi, T_end_lo) >= 0 && return nothing
        need_st = !_birth_is_constant_builtin(prob) && n_alive > 0
        st_init = need_st ? _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env) : nothing
        @inbounds for i in eachindex(slots)
            alive_mask[i] || continue
            r = slots[i]
            bi = if prob.birth_hazard !== nothing
                0.0
            elseif prob.birth_rate isa ConstantBirthRate
                prob.birth_rate.rate
            else
                _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(r), st_init, t_now)), "birth_rate", t_now)
            end
            b_cached[i] = bi
            hb, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, r, st_init, t0,
                                                                τ_ref_birth_hi[i], τ_ref_birth_lo[i],
                                                                T_end_hi, T_end_lo, E_birth[i], bi)
            birth_hit[i] = hb; τ_birth_dl_hi[i] = hb ? tdb_hi : Inf; τ_birth_dl_lo[i] = hb ? tdb_lo : 0.0
            hi, tdi_hi, tdi_lo = _invert_hazard_rel_dd(prob.intrinsic_hazard, r.mark, t0,
                                                       τ_ref_intr_hi[i], τ_ref_intr_lo[i],
                                                       T_end_hi, T_end_lo, E_intr[i], env)
            intr_hit[i] = hi; τ_intr_dl_hi[i] = hi ? tdi_hi : Inf; τ_intr_dl_lo[i] = hi ? tdi_lo : 0.0
        end
        return nothing
    end

    events_out = save_events ? EventRecord{ID, M}[] : nothing
    pedigree_out = save_pedigree ? PedigreeEdge{ID}[] : nothing
    lifecycle_out = save_pedigree ? Tuple{Symbol, ID, Union{Nothing, ID}, Union{Nothing, ID}, Float64}[] : nothing

    τ_hi, τ_lo = 0.0, 0.0
    t_exact_cur = t0
    first_ext::Union{Nothing, Float64} = n_alive == 0 ? t0 : nothing
    t_out = Float64[]
    n_out = Int[]
    census_raw = Any[]
    save_idx = 1

    @inline function emit_save_up_to!(τ_lim_hi::Float64, τ_lim_lo::Float64, inclusive::Bool,
                                      c_rate_cur::Float64, state_for_ci::Union{Nothing, MarkedPopulationState})
        while save_idx <= n_save
            sk_hi = save_τ_hi[save_idx]; sk_lo = save_τ_lo[save_idx]
            cond = inclusive ? _dd_le(sk_hi, sk_lo, τ_lim_hi, τ_lim_lo) : _dd_lt(sk_hi, sk_lo, τ_lim_hi, τ_lim_lo)
            if cond
                ts_k = save_ts[save_idx]
                dC = _crowding_step_delta_dd(prob, state_for_ci, c_rate_cur, t0, τ_hi, τ_lo, sk_hi, sk_lo)
                Ck_hi, Ck_lo = _dd_add(C_abs_hi, C_abs_lo, dC, 0.0)
                st_k = _build_state_snapshot(slots, alive_mask, n_alive, ts_k, Ck_hi + Ck_lo, env)
                push!(t_out, ts_k)
                push!(n_out, n_alive)
                push!(census_raw, prob.census_fn(st_k))
                save_idx += 1
            else
                break
            end
        end
    end

    @inline function add_individual_slot!(rec::IndividualRecord{ID, M},
                                          τ_now_hi::Float64, τ_now_lo::Float64,
                                          eb::Float64, ei::Float64,
                                          tc_hi::Float64, tc_lo::Float64)::Int
        if !isempty(free_slots)
            idx = pop!(free_slots)
            slots[idx] = rec
            alive_mask[idx] = true
            gens[idx] += 1
            τ_ref_birth_hi[idx] = τ_now_hi; τ_ref_birth_lo[idx] = τ_now_lo
            E_birth[idx] = eb; H_birth_hi[idx] = 0.0; H_birth_lo[idx] = 0.0
            b_cached[idx] = 0.0; birth_hit[idx] = false; τ_birth_dl_hi[idx] = Inf; τ_birth_dl_lo[idx] = 0.0
            τ_ref_intr_hi[idx] = τ_now_hi; τ_ref_intr_lo[idx] = τ_now_lo
            E_intr[idx] = ei; H_intr_hi[idx] = 0.0; H_intr_lo[idx] = 0.0
            intr_hit[idx] = false; τ_intr_dl_hi[idx] = Inf; τ_intr_dl_lo[idx] = 0.0
            T_crowd_hi[idx] = tc_hi; T_crowd_lo[idx] = tc_lo
            return idx
        else
            push!(slots, rec); push!(alive_mask, true); push!(gens, 1)
            push!(τ_ref_birth_hi, τ_now_hi); push!(τ_ref_birth_lo, τ_now_lo)
            push!(E_birth, eb); push!(H_birth_hi, 0.0); push!(H_birth_lo, 0.0)
            push!(b_cached, 0.0); push!(birth_hit, false); push!(τ_birth_dl_hi, Inf); push!(τ_birth_dl_lo, 0.0)
            push!(τ_ref_intr_hi, τ_now_hi); push!(τ_ref_intr_lo, τ_now_lo)
            push!(E_intr, ei); push!(H_intr_hi, 0.0); push!(H_intr_lo, 0.0)
            push!(intr_hit, false); push!(τ_intr_dl_hi, Inf); push!(τ_intr_dl_lo, 0.0)
            push!(T_crowd_hi, tc_hi); push!(T_crowd_lo, tc_lo)
            return length(slots)
        end
    end

    @inline function rebase_crowding_clock!()
        if n_alive == 0
            C_rel_hi, C_rel_lo = 0.0, 0.0
        elseif C_rel_hi > 1e6
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                T_crowd_hi[i], T_crowd_lo[i] = _dd_sub(T_crowd_hi[i], T_crowd_lo[i], C_rel_hi, C_rel_lo)
            end
            C_rel_hi, C_rel_lo = 0.0, 0.0
        end
    end

    n_events = 0
    retcode = SciMLBase.ReturnCode.Success
    t_reached_complete = true

    # Persistent anchored simultaneous batch state for positive tie_tol (W14)
    batch_active = false
    batch_cap_hi, batch_cap_lo = 0.0, 0.0

    cand_hi = Float64[]; cand_lo = Float64[]
    cand_lin = LineageKey[]; cand_rank = Int[]; cand_slot = Int[]

    # W15: Zero-length tspan with no actions needs no rate evaluation at all
    if _dd_le(T_end_hi, T_end_lo, 0.0, 0.0) && n_acts == 0
        emit_save_up_to!(0.0, 0.0, true, 0.0, nothing)
    else
        while true
            t_cur = t_exact_cur

            has_immediate_action = (act_idx <= n_acts && _dd_cmp(act_τ_hi[act_idx], act_τ_lo[act_idx], τ_hi, τ_lo) == 0)
            if !clocks_initialized && !has_immediate_action
                _init_separable_clocks!(τ_hi, τ_lo, t_cur)
            end

            if n_alive == 0
                first_ext === nothing && (first_ext = t_cur)
                C_rel_hi, C_rel_lo = 0.0, 0.0  # W10: zero living individuals -> exact O(1) rebase!
                if act_idx > n_acts && _can_short_circuit_extinction(prob)
                    emit_save_up_to!(T_end_hi, T_end_lo, true, 0.0, nothing)
                    τ_hi, τ_lo = T_end_hi, T_end_lo
                    t_exact_cur = t1
                    break
                end
            end

            τ_act_hi = act_idx <= n_acts ? act_τ_hi[act_idx] : Inf
            τ_act_lo = act_idx <= n_acts ? act_τ_lo[act_idx] : 0.0
            # W15: Defer hazard_knots_fn when an immediate action at τ is about to initialize/replace env
            has_knot, knot_orig, τ_knot_hi, τ_knot_lo = if has_immediate_action
                (false, Inf, Inf, 0.0)
            else
                _next_user_knot_rel_dd(prob.hazard_knots_fn, env, t0, τ_hi, τ_lo, T_end_hi, T_end_lo)
            end

            # Compute τ_horizon = min(T_end, τ_act, τ_knot)
            τh_hi, τh_lo = T_end_hi, T_end_lo
            if act_idx <= n_acts && _dd_lt(τ_act_hi, τ_act_lo, τh_hi, τh_lo)
                τh_hi, τh_lo = τ_act_hi, τ_act_lo
            end
            if has_knot && _dd_lt(τ_knot_hi, τ_knot_lo, τh_hi, τh_lo)
                τh_hi, τh_lo = τ_knot_hi, τ_knot_lo
            end

            need_state_cur = !has_immediate_action && (
                !is_sep ||
                prob.crowding_integral !== nothing ||
                !(prob.crowding_rate isa ZeroCrowdingRate || prob.crowding_rate isa LinearCrowdingRate)
            )
            state_cur = need_state_cur ? _build_state_snapshot(slots, alive_mask, n_alive, t_cur, C_abs_hi + C_abs_lo, env) : nothing
            c_rate = if has_immediate_action || prob.crowding_integral !== nothing
                0.0
            elseif prob.crowding_rate isa ZeroCrowdingRate
                0.0
            elseif prob.crowding_rate isa LinearCrowdingRate
                n_alive == 0 ? 0.0 : _validate_nonneg_rate(Float64(n_alive) / prob.crowding_rate.K, "crowding_rate", t_cur)
            else
                _validate_nonneg_rate(Float64(prob.crowding_rate(state_cur, t_cur)), "crowding_rate", t_cur)
            end

            empty!(cand_hi); empty!(cand_lo); empty!(cand_lin); empty!(cand_rank); empty!(cand_slot)
            τ_min_hi, τ_min_lo = Inf, 0.0

            if !has_immediate_action && n_alive > 0
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    rec = slots[i]

                    # 1. Intrinsic death candidate
                    hit_i, τi_hi, τi_lo = if is_sep
                        (intr_hit[i] && _dd_le(τ_intr_dl_hi[i], τ_intr_dl_lo[i], τh_hi, τh_lo),
                         τ_intr_dl_hi[i], τ_intr_dl_lo[i])
                    else
                        rem_i = max(0.0, (E_intr[i] - H_intr_hi[i]) - H_intr_lo[i])
                        _invert_hazard_rel_dd(prob.intrinsic_hazard, rec.mark, t0,
                                              τ_hi, τ_lo, τh_hi, τh_lo, rem_i, env)
                    end
                    if hit_i
                        c_hi, c_lo = _dd_lt(τi_hi, τi_lo, τ_hi, τ_lo) ? (τ_hi, τ_lo) : (τi_hi, τi_lo)
                        if _dd_le(c_hi, c_lo, τh_hi, τh_lo)
                            if _dd_lt(c_hi, c_lo, τ_min_hi, τ_min_lo)
                                τ_min_hi, τ_min_lo = c_hi, c_lo
                            end
                            push!(cand_hi, c_hi); push!(cand_lo, c_lo)
                            push!(cand_lin, rec.lineage); push!(cand_rank, 1); push!(cand_slot, i)
                        end
                    end

                    # 2. Crowding death candidate
                    hit_c, τc_hi, τc_lo = _crowding_candidate_rel_dd(
                        prob, state_cur, c_rate, t0, τ_hi, τ_lo, τh_hi, τh_lo,
                        C_rel_hi, C_rel_lo, T_crowd_hi[i], T_crowd_lo[i]
                    )
                    if hit_c
                        c_hi, c_lo = _dd_lt(τc_hi, τc_lo, τ_hi, τ_lo) ? (τ_hi, τ_lo) : (τc_hi, τc_lo)
                        if _dd_le(c_hi, c_lo, τh_hi, τh_lo)
                            if _dd_lt(c_hi, c_lo, τ_min_hi, τ_min_lo)
                                τ_min_hi, τ_min_lo = c_hi, c_lo
                            end
                            push!(cand_hi, c_hi); push!(cand_lo, c_lo)
                            push!(cand_lin, rec.lineage); push!(cand_rank, 2); push!(cand_slot, i)
                        end
                    end

                    # 3. Birth candidate
                    hit_b, τb_hi, τb_lo = if is_sep
                        (birth_hit[i] && _dd_le(τ_birth_dl_hi[i], τ_birth_dl_lo[i], τh_hi, τh_lo),
                         τ_birth_dl_hi[i], τ_birth_dl_lo[i])
                    else
                        rem_b = max(0.0, (E_birth[i] - H_birth_hi[i]) - H_birth_lo[i])
                        if prob.birth_hazard !== nothing
                            _compute_birth_deadline_rel_dd(prob, rec, state_cur, t0,
                                                           τ_hi, τ_lo, τh_hi, τh_lo, rem_b, 0.0)
                        else
                            bi = prob.birth_rate isa ConstantBirthRate ? prob.birth_rate.rate :
                                 _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(rec), state_cur, t_cur)), "birth_rate", t_cur)
                            b_cached[i] = bi
                            _compute_birth_deadline_rel_dd(prob, rec, state_cur, t0,
                                                           τ_hi, τ_lo, τh_hi, τh_lo, rem_b, bi)
                        end
                    end
                    if hit_b
                        c_hi, c_lo = _dd_lt(τb_hi, τb_lo, τ_hi, τ_lo) ? (τ_hi, τ_lo) : (τb_hi, τb_lo)
                        if _dd_le(c_hi, c_lo, τh_hi, τh_lo)
                            if _dd_lt(c_hi, c_lo, τ_min_hi, τ_min_lo)
                                τ_min_hi, τ_min_lo = c_hi, c_lo
                            end
                            push!(cand_hi, c_hi); push!(cand_lo, c_lo)
                            push!(cand_lin, rec.lineage); push!(cand_rank, 3); push!(cand_slot, i)
                        end
                    end
                end
            end

            # W14 / V15: Persistent anchored simultaneous batch when tie_tol > 0
            best_slot = 0
            best_rank = 99
            best_lineage = LineageKey(typemax(UInt64), typemax(UInt64))
            τ_exec_hi, τ_exec_lo = τ_min_hi, τ_min_lo

            if isfinite(τ_min_hi)
                if batch_active
                    # Drain any remaining candidate within the anchored batch cap at current τ
                    if _dd_le(τ_min_hi, τ_min_lo, batch_cap_hi, batch_cap_lo)
                        cap_hi, cap_lo = _dd_lt(τh_hi, τh_lo, batch_cap_hi, batch_cap_lo) ? (τh_hi, τh_lo) : (batch_cap_hi, batch_cap_lo)
                        τ_exec_hi, τ_exec_lo = τ_hi, τ_lo
                        @inbounds for k in eachindex(cand_hi)
                            if _dd_le(cand_hi[k], cand_lo[k], cap_hi, cap_lo)
                                if best_slot == 0 || _tie_winner_better(cand_lin[k], cand_rank[k], best_lineage, best_rank)
                                    best_slot = cand_slot[k]; best_rank = cand_rank[k]; best_lineage = cand_lin[k]
                                end
                            end
                        end
                    else
                        batch_active = false
                    end
                end
                if best_slot == 0
                    if alg.tie_tol == 0.0
                        cap_hi, cap_lo = τ_min_hi, τ_min_lo
                    else
                        cap_hi, cap_lo = _dd_add(τ_min_hi, τ_min_lo, alg.tie_tol, 0.0)
                        if _dd_gt(cap_hi, cap_lo, τh_hi, τh_lo)
                            cap_hi, cap_lo = τh_hi, τh_lo
                        end
                        batch_active = true
                        batch_cap_hi, batch_cap_lo = cap_hi, cap_lo
                    end
                    τ_exec_hi, τ_exec_lo = τ_min_hi, τ_min_lo
                    @inbounds for k in eachindex(cand_hi)
                        if _dd_le(cand_hi[k], cand_lo[k], cap_hi, cap_lo)
                            if best_slot == 0 || _tie_winner_better(cand_lin[k], cand_rank[k], best_lineage, best_rank)
                                best_slot = cand_slot[k]; best_rank = cand_rank[k]; best_lineage = cand_lin[k]
                            end
                        end
                    end
                end
            else
                batch_active = false
            end

            is_action = (act_idx <= n_acts) && _dd_le(τ_act_hi, τ_act_lo, T_end_hi, T_end_lo) &&
                        _dd_le(τ_act_hi, τ_act_lo, τ_exec_hi, τ_exec_lo) &&
                        (!has_knot || _dd_le(τ_act_hi, τ_act_lo, τ_knot_hi, τ_knot_lo))
            is_knot = (!is_action) && has_knot && _dd_le(τ_knot_hi, τ_knot_lo, T_end_hi, T_end_lo) &&
                      _dd_le(τ_knot_hi, τ_knot_lo, τ_exec_hi, τ_exec_lo)
            is_stoch = (!is_action) && (!is_knot) && (best_slot > 0) && _dd_le(τ_exec_hi, τ_exec_lo, T_end_hi, T_end_lo)

            if !is_action && !is_knot && !is_stoch
                if _dd_gt(T_end_hi, T_end_lo, τ_hi, τ_lo)
                    emit_save_up_to!(T_end_hi, T_end_lo, false, c_rate, state_cur)
                    dC = _crowding_step_delta_dd(prob, state_cur, c_rate, t0, τ_hi, τ_lo, T_end_hi, T_end_lo)
                    C_abs_hi, C_abs_lo = _dd_add(C_abs_hi, C_abs_lo, dC, 0.0)
                    C_rel_hi, C_rel_lo = _dd_add(C_rel_hi, C_rel_lo, dC, 0.0)
                    τ_hi, τ_lo = T_end_hi, T_end_lo
                    t_exact_cur = t1
                end
                emit_save_up_to!(T_end_hi, T_end_lo, true, 0.0, nothing)
                break
            end

            # W27 / V37: Check max_events BEFORE advancing τ/C; flag incomplete simultaneous batch if τ_exec == τ
            if is_stoch && n_events >= alg.max_events
                retcode = SciMLBase.ReturnCode.MaxIters
                t_reached_complete = (_dd_cmp(τ_exec_hi, τ_exec_lo, τ_hi, τ_lo) != 0)
                break
            end

            τn_hi, τn_lo = is_action ? (τ_act_hi, τ_act_lo) : (is_knot ? (τ_knot_hi, τ_knot_lo) : (τ_exec_hi, τ_exec_lo))
            # W08: Preserve exact original action/knot timestamp instead of lossy t0 + (t - t0)
            t_next_exact = is_action ? acts[act_idx].time :
                           (is_knot ? knot_orig : _t_abs_from_dd(t0, t1, T_end_hi, T_end_lo, τn_hi, τn_lo))
            if is_action || is_knot
                batch_active = false
            end

            if census_timing === :pre_action
                emit_save_up_to!(τn_hi, τn_lo, true, c_rate, state_cur)
            elseif _dd_gt(τn_hi, τn_lo, τ_hi, τ_lo)
                emit_save_up_to!(τn_hi, τn_lo, false, c_rate, state_cur)
            end

            # Advance integrated clocks over [τ, τn]
            if _dd_gt(τn_hi, τn_lo, τ_hi, τ_lo)
                dC = _crowding_step_delta_dd(prob, state_cur, c_rate, t0, τ_hi, τ_lo, τn_hi, τn_lo)
                C_abs_hi, C_abs_lo = _dd_add(C_abs_hi, C_abs_lo, dC, 0.0)
                C_rel_hi, C_rel_lo = _dd_add(C_rel_hi, C_rel_lo, dC, 0.0)
                if !is_sep && n_alive > 0
                    dstep_hi, dstep_lo = _dd_sub(τn_hi, τn_lo, τ_hi, τ_lo)
                    dstep_ef = _ef_add(_ef(dstep_hi), _ef(dstep_lo))
                    @inbounds for i in eachindex(slots)
                        alive_mask[i] || continue
                        if prob.birth_hazard !== nothing
                            ΔB = _birth_hazard_integral_rel_dd(prob.birth_hazard, slots[i], state_cur, t0,
                                                               τ_hi, τ_lo, τn_hi, τn_lo)
                            H_birth_hi[i], H_birth_lo[i] = _dd_add(H_birth_hi[i], H_birth_lo[i], ΔB, 0.0)
                        elseif b_cached[i] > 0.0
                            ΔB = _ef_to_f64(_ef_mul(_ef(b_cached[i]), dstep_ef))
                            H_birth_hi[i], H_birth_lo[i] = _dd_add(H_birth_hi[i], H_birth_lo[i], ΔB, 0.0)
                        end
                        ΔH = _hazard_integral_rel_dd(prob.intrinsic_hazard, slots[i].mark, t0,
                                                     τ_hi, τ_lo, τn_hi, τn_lo, env)
                        H_intr_hi[i], H_intr_lo[i] = _dd_add(H_intr_hi[i], H_intr_lo[i], ΔH, 0.0)
                    end
                end
            end
            τ_hi, τ_lo = τn_hi, τn_lo
            t_exact_cur = t_next_exact
            t_now = t_next_exact

            if is_knot
                if is_sep && n_alive > 0 && !_birth_is_constant_builtin(prob)
                    st_k = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env)
                    @inbounds for i in eachindex(slots)
                        alive_mask[i] || continue
                        dt_hi, dt_lo = _dd_sub(τ_hi, τ_lo, τ_ref_birth_hi[i], τ_ref_birth_lo[i])
                        if dt_hi > 0.0 || (dt_hi == 0.0 && dt_lo > 0.0)
                            if prob.birth_hazard !== nothing
                                ΔB = _birth_hazard_integral_rel_dd(prob.birth_hazard, slots[i], st_k, t0,
                                                                   τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo)
                                E_birth[i] = max(0.0, E_birth[i] - ΔB)
                            elseif b_cached[i] > 0.0
                                ΔB = _ef_to_f64(_ef_mul(_ef(b_cached[i]), _ef_add(_ef(dt_hi), _ef(dt_lo))))
                                E_birth[i] = max(0.0, E_birth[i] - ΔB)
                            end
                        end
                        τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                        bi = prob.birth_hazard === nothing ?
                             _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(slots[i]), st_k, t_now)), "birth_rate", t_now) : 0.0
                        b_cached[i] = bi
                        hb, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, slots[i], st_k, t0,
                                                                            τ_hi, τ_lo, T_end_hi, T_end_lo, E_birth[i], bi)
                        birth_hit[i] = hb; τ_birth_dl_hi[i] = hb ? tdb_hi : Inf; τ_birth_dl_lo[i] = hb ? tdb_lo : 0.0
                    end
                end
                continue
            end

            if is_action
                old_env = env
                coincident_knot = clocks_initialized && _has_user_knot_at_rel_dd(prob.hazard_knots_fn, old_env, t0, τ_hi, τ_lo)
                inv_births = coincident_knot && !_birth_is_constant_builtin(prob)
                inv_intr = false
                j_end = act_idx
                # W08: Group tied actions by EXACT original timestamp acts[j].time == acts[act_idx].time
                t_act_batch = acts[act_idx].time
                while j_end <= n_acts && acts[j_end].time == t_act_batch
                    inv = acts[j_end].invalidates
                    if inv === :all || inv === :births
                        inv_births = true
                    end
                    if inv === :all || inv === :intrinsic
                        inv_intr = true
                    end
                    j_end += 1
                end

                if is_sep && clocks_initialized && inv_births
                    st_old_b = (prob.birth_hazard !== nothing && n_alive > 0) ?
                               _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, old_env) : nothing
                    @inbounds for i in eachindex(slots)
                        alive_mask[i] || continue
                        dt_hi, dt_lo = _dd_sub(τ_hi, τ_lo, τ_ref_birth_hi[i], τ_ref_birth_lo[i])
                        if dt_hi > 0.0 || (dt_hi == 0.0 && dt_lo > 0.0)
                            if prob.birth_hazard !== nothing
                                ΔB = _birth_hazard_integral_rel_dd(prob.birth_hazard, slots[i], st_old_b, t0,
                                                                   τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo)
                                E_birth[i] = max(0.0, E_birth[i] - ΔB)
                            elseif b_cached[i] > 0.0
                                ΔB = _ef_to_f64(_ef_mul(_ef(b_cached[i]), _ef_add(_ef(dt_hi), _ef(dt_lo))))
                                E_birth[i] = max(0.0, E_birth[i] - ΔB)
                            end
                        end
                        τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                    end
                end
                if is_sep && clocks_initialized && inv_intr
                    @inbounds for i in eachindex(slots)
                        alive_mask[i] || continue
                        dt_hi, dt_lo = _dd_sub(τ_hi, τ_lo, τ_ref_intr_hi[i], τ_ref_intr_lo[i])
                        if dt_hi > 0.0 || (dt_hi == 0.0 && dt_lo > 0.0)
                            ΔH = _hazard_integral_rel_dd(prob.intrinsic_hazard, slots[i].mark, t0,
                                                         τ_ref_intr_hi[i], τ_ref_intr_lo[i], τ_hi, τ_lo, old_env)
                            E_intr[i] = max(0.0, E_intr[i] - ΔH)
                        end
                        τ_ref_intr_hi[i] = τ_hi; τ_ref_intr_lo[i] = τ_lo
                    end
                end

                # W11: Track (slot, generation) pairs so recycled slots are never double-processed
                pending_intro_slots = Tuple{Int, Int}[]
                while act_idx < j_end
                    act = acts[act_idx]
                    id_occ = get(action_id_counts, act.id, 0) + 1
                    action_id_counts[act.id] = id_occ
                    pre_n = n_alive
                    ctx = ActionContext{ID, M, Any}(t_now, act_idx, env, Tuple{M, Union{Nothing, UInt64}}[], Any[])
                    act.apply!(ctx)
                    env = ctx.environment
                    if !isempty(ctx._added_marks) && !act.can_introduce
                        throw(ArgumentError("MarkedAction `$(act.id)` called `introduce!` but was constructed with `can_introduce = false`."))
                    end
                    if !isempty(ctx._cull_preds)
                        alive_ids = Int[i for i in eachindex(slots) if alive_mask[i]]
                        sort!(alive_ids; by = i -> slots[i].lineage)
                        for i in alive_ids
                            rec = slots[i]
                            rec_snap = _detach_record(rec)  # W22: read-only detached record for cull predicates
                            culled = false
                            for pred in ctx._cull_preds
                                if pred(rec_snap)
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
                                    push!(events_out, EventRecord{ID, M}(t_now, :cull, rec.id, rec.parent1, rec.parent2,
                                                                         rec.birth_count, n_before_cull, n_alive, act.id, deepcopy(rec.mark)))
                                end
                                if lifecycle_out !== nothing
                                    push!(lifecycle_out, (:removal, rec.id, rec.parent1, rec.parent2, t_now))
                                end
                            end
                        end
                    end
                    if n_alive == 0
                        C_rel_hi, C_rel_lo = 0.0, 0.0
                    end
                    for (intro_ord, (mk, fid)) in enumerate(ctx._added_marks)
                        ck = fid === nothing ? _action_intro_lineage_key(act.id, id_occ, intro_ord) : founder_lineage_key(fid)
                        cid = _make_child_id(ID, ck, next_id_ref)
                        _register_identity!(seen_ids, seen_keys, cid, ck, "Action `$(act.id)`", t_now)
                        lp = track_lineage_paths ? (fid === nothing ? (-Int128(act_idx), Int[intro_ord]) : (Int128(fid), Int[])) : nothing
                        rec_new = IndividualRecord{ID, M}(cid, ck, nothing, nothing, t_now, deepcopy(mk), 0, true, lp)
                        eb = draw_exp(noise, LANE_MARK_BIRTH, ck, 1)
                        ei = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, ck, 1)
                        tc_hi, tc_lo = _dd_add(C_rel_hi, C_rel_lo, draw_exp(noise, LANE_MARK_DEATH_CROWDING, ck, 1), 0.0)
                        idx_new = add_individual_slot!(rec_new, τ_hi, τ_lo, eb, ei, tc_hi, tc_lo)
                        push!(pending_intro_slots, (idx_new, gens[idx_new]))
                        n_alive += 1
                        if events_out !== nothing
                            push!(events_out, EventRecord{ID, M}(t_now, :introduction, cid, nothing, nothing,
                                                                 intro_ord, n_alive - 1, n_alive, act.id, deepcopy(mk)))
                        end
                        if lifecycle_out !== nothing
                            push!(lifecycle_out, (:introduction, cid, nothing, nothing, t_now))
                        end
                    end
                    if events_out !== nothing
                        push!(events_out, EventRecord{ID, M}(t_now, :action, nothing, nothing, nothing,
                                                             act_idx, pre_n, n_alive, act.id, nothing))
                    end
                    if n_alive == 0 && first_ext === nothing
                        first_ext = t_now
                    end
                    act_idx += 1
                end

                # W15: Skip validating/evaluating post-action epoch when zero positive duration remains (τ == T_end)
                has_future_duration = _dd_lt(τ_hi, τ_lo, T_end_hi, T_end_lo)
                if has_future_duration
                    for ch_obj in (prob.intrinsic_hazard, prob.birth_hazard, prob.crowding_integral)
                        ch_obj isa QuadraticRampHazard && _resolve_quad_params(ch_obj, env)
                    end
                end

                if !clocks_initialized
                    has_future_duration && _init_separable_clocks!(τ_hi, τ_lo, t_now)
                elseif is_sep && n_alive > 0 && has_future_duration
                    need_st_post = !_birth_is_constant_builtin(prob) && (inv_births || !isempty(pending_intro_slots))
                    st_post = need_st_post ? _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env) : nothing
                    if inv_births
                        @inbounds for i in eachindex(slots)
                            alive_mask[i] || continue
                            bi = if prob.birth_hazard !== nothing
                                0.0
                            elseif prob.birth_rate isa ConstantBirthRate
                                prob.birth_rate.rate
                            else
                                _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(slots[i]), st_post, t_now)), "birth_rate", t_now)
                            end
                            b_cached[i] = bi
                            hb, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, slots[i], st_post, t0,
                                                                                τ_ref_birth_hi[i], τ_ref_birth_lo[i],
                                                                                T_end_hi, T_end_lo, E_birth[i], bi)
                            birth_hit[i] = hb; τ_birth_dl_hi[i] = hb ? tdb_hi : Inf; τ_birth_dl_lo[i] = hb ? tdb_lo : 0.0
                        end
                    elseif !isempty(pending_intro_slots)
                        for (idx_new, g_new) in pending_intro_slots
                            (alive_mask[idx_new] && gens[idx_new] == g_new) || continue
                            r_n = slots[idx_new]
                            bi = if prob.birth_hazard !== nothing
                                0.0
                            elseif prob.birth_rate isa ConstantBirthRate
                                prob.birth_rate.rate
                            else
                                _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(r_n), st_post, t_now)), "birth_rate", t_now)
                            end
                            b_cached[idx_new] = bi
                            hb, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, r_n, st_post, t0,
                                                                                τ_hi, τ_lo, T_end_hi, T_end_lo, E_birth[idx_new], bi)
                            birth_hit[idx_new] = hb; τ_birth_dl_hi[idx_new] = hb ? tdb_hi : Inf; τ_birth_dl_lo[idx_new] = hb ? tdb_lo : 0.0
                        end
                    end

                    if inv_intr
                        @inbounds for i in eachindex(slots)
                            alive_mask[i] || continue
                            hi, tdi_hi, tdi_lo = _invert_hazard_rel_dd(prob.intrinsic_hazard, slots[i].mark, t0,
                                                                       τ_ref_intr_hi[i], τ_ref_intr_lo[i],
                                                                       T_end_hi, T_end_lo, E_intr[i], env)
                            intr_hit[i] = hi; τ_intr_dl_hi[i] = hi ? tdi_hi : Inf; τ_intr_dl_lo[i] = hi ? tdi_lo : 0.0
                        end
                    elseif !isempty(pending_intro_slots)
                        for (idx_new, g_new) in pending_intro_slots
                            (alive_mask[idx_new] && gens[idx_new] == g_new) || continue
                            hi, tdi_hi, tdi_lo = _invert_hazard_rel_dd(prob.intrinsic_hazard, slots[idx_new].mark, t0,
                                                                       τ_hi, τ_lo, T_end_hi, T_end_lo, E_intr[idx_new], env)
                            intr_hit[idx_new] = hi; τ_intr_dl_hi[idx_new] = hi ? tdi_hi : Inf; τ_intr_dl_lo[idx_new] = hi ? tdi_lo : 0.0
                        end
                    end
                end
                continue
            end

            # Execute stochastic event
            n_events += 1
            rec = slots[best_slot]
            pre_n = n_alive

            if best_rank == 1 || best_rank == 2
                rec.alive = false
                alive_mask[best_slot] = false
                gens[best_slot] += 1
                n_alive -= 1
                push!(free_slots, best_slot)
                if n_alive == 0 && first_ext === nothing
                    first_ext = t_now
                end
                if events_out !== nothing
                    kind_d = best_rank == 1 ? :death_intrinsic : :death_crowding
                    push!(events_out, EventRecord{ID, M}(t_now, kind_d, rec.id, rec.parent1, rec.parent2,
                                                         rec.birth_count, pre_n, n_alive, kind_d, deepcopy(rec.mark)))
                end
                if lifecycle_out !== nothing
                    push!(lifecycle_out, (:removal, rec.id, rec.parent1, rec.parent2, t_now))
                end
                rebase_crowding_clock!()
            else
                # W18: Checked opportunity ordinal; W20: build pre-event snapshots BEFORE incrementing birth_count
                rec.birth_count == typemax(Int) &&
                    throw(OverflowError("Individual $(rec.id) birth_count reached typemax(Int)."))
                opp = rec.birth_count + 1
                child_key = child_lineage_key(rec.lineage, opp)
                draws = MarkedDraws(noise, child_key, rec.lineage, opp)
                parent_snap = _detach_record(rec)
                # W21: Separate snapshot for mate_selector so mutations cannot contaminate offspring_mark's pre_state
                mate_rec = if prob.mate_selector === nothing
                    nothing
                else
                    mate_state = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env)
                    _select_mate_authoritative(prob.mate_selector, parent_snap, slots, alive_mask, mate_state, t_now, draws)
                end
                pre_state = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env)
                rec.birth_count = opp
                child_mark = (prob.require_mate && mate_rec === nothing) ? nothing :
                             prob.offspring_mark(parent_snap, mate_rec, pre_state, t_now, draws)

                eb_next = draw_exp(noise, LANE_MARK_BIRTH, rec.lineage, opp + 1)
                τ_ref_birth_hi[best_slot] = τ_hi; τ_ref_birth_lo[best_slot] = τ_lo
                E_birth[best_slot] = eb_next
                H_birth_hi[best_slot] = 0.0; H_birth_lo[best_slot] = 0.0
                if is_sep
                    st_p = prob.birth_hazard !== nothing ? pre_state : nothing
                    hb_p, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, rec, st_p, t0,
                                                                          τ_hi, τ_lo, T_end_hi, T_end_lo, eb_next, b_cached[best_slot])
                    birth_hit[best_slot] = hb_p; τ_birth_dl_hi[best_slot] = hb_p ? tdb_hi : Inf; τ_birth_dl_lo[best_slot] = hb_p ? tdb_lo : 0.0
                end
                if child_mark !== nothing
                    cm = convert(M, deepcopy(child_mark))
                    cid = _make_child_id(ID, child_key, next_id_ref)
                    _register_identity!(seen_ids, seen_keys, cid, child_key, "Birth", t_now)
                    p2_id = mate_rec === nothing ? nothing : mate_rec.id
                    lp = if track_lineage_paths && rec.lineage_path !== nothing
                        (rec.lineage_path[1], vcat(rec.lineage_path[2], opp))
                    else
                        nothing
                    end
                    child_rec = IndividualRecord{ID, M}(cid, child_key, rec.id, p2_id, t_now, cm, 0, true, lp)
                    eb_c = draw_exp(noise, LANE_MARK_BIRTH, child_key, 1)
                    ei_c = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, child_key, 1)
                    tc_hi, tc_lo = _dd_add(C_rel_hi, C_rel_lo, draw_exp(noise, LANE_MARK_DEATH_CROWDING, child_key, 1), 0.0)
                    idx_c = add_individual_slot!(child_rec, τ_hi, τ_lo, eb_c, ei_c, tc_hi, tc_lo)
                    n_alive += 1
                    if is_sep && _dd_lt(τ_hi, τ_lo, T_end_hi, T_end_lo)
                        st_c = _birth_is_constant_builtin(prob) ? nothing :
                               _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env)
                        bi_c = if prob.birth_hazard !== nothing
                            0.0
                        elseif prob.birth_rate isa ConstantBirthRate
                            prob.birth_rate.rate
                        else
                            _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(child_rec), st_c, t_now)), "birth_rate", t_now)
                        end
                        b_cached[idx_c] = bi_c
                        hb_c, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, child_rec, st_c, t0,
                                                                              τ_hi, τ_lo, T_end_hi, T_end_lo, eb_c, bi_c)
                        birth_hit[idx_c] = hb_c; τ_birth_dl_hi[idx_c] = hb_c ? tdb_hi : Inf; τ_birth_dl_lo[idx_c] = hb_c ? tdb_lo : 0.0
                        hi_c, tdi_hi, tdi_lo = _invert_hazard_rel_dd(prob.intrinsic_hazard, child_rec.mark, t0,
                                                                     τ_hi, τ_lo, T_end_hi, T_end_lo, ei_c, env)
                        intr_hit[idx_c] = hi_c; τ_intr_dl_hi[idx_c] = hi_c ? tdi_hi : Inf; τ_intr_dl_lo[idx_c] = hi_c ? tdi_lo : 0.0
                    end
                    if events_out !== nothing
                        push!(events_out, EventRecord{ID, M}(t_now, :birth, cid, rec.id, p2_id,
                                                             opp, pre_n, n_alive, :birth, deepcopy(cm)))
                    end
                    if pedigree_out !== nothing
                        push!(pedigree_out, PedigreeEdge{ID}(cid, rec.id, p2_id, t_now, opp))
                    end
                end
            end
        end
    end

    t_reached = t_exact_cur
    final_living = IndividualRecord{ID, M}[_detach_record(slots[i]) for i in eachindex(slots) if alive_mask[i]]
    sort!(final_living; by = r -> r.lineage)
    census_typed = isempty(census_raw) ? Any[] : identity.(census_raw)
    C_out = eltype(census_typed)
    return MarkedPopulationSolution{ID, M, C_out}(
        t_out, n_out, census_typed, events_out, final_living, pedigree_out,
        retcode, first_ext, n_events, prob.coupling_guarantee, prob.tspan,
        initial_founders_snap, t_reached, lifecycle_out, t_reached_complete
    )
end

# ---------------------------------------------------------------------------
# Accelerated Heap Solver: MarkedHeapSolver (SK-02)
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

function _pop_valid_within_cap_dd!(buf::Vector{_MarkedHeapEntry},
                                   heap::BinaryMinHeap{_MarkedHeapEntry},
                                   alive_mask::BitVector,
                                   gens::Vector{Int},
                                   cap_hi::Float64, cap_lo::Float64)
    empty!(buf)
    while !isempty(heap)
        e = first(heap)
        if !(alive_mask[e.slot] && gens[e.slot] == e.gen)
            pop!(heap)
            continue
        end
        _dd_gt(e.key_hi, e.key_lo, cap_hi, cap_lo) && break
        push!(buf, pop!(heap))
    end
    return buf
end

function _solve_marked_heap(prob::MarkedPopulationProblem{ID, M, BR, BH, OM, IH, CR, CI, MS, CF, E, NT, CS, KF},
                            alg::MarkedHeapSolver;
                            saveat = nothing,
                            save_events::Bool = false,
                            save_pedigree::Bool = false,
                            census_timing::Symbol = :pre_action,
                            track_lineage_paths::Bool = false) where {ID, M, BR, BH, OM, IH, CR, CI, MS, CF, E, NT, CS, KF}
    t0, t1 = _canon_time(prob.tspan[1]), _canon_time(prob.tspan[2])
    T_end_hi, T_end_lo = _dd_sub(t1, 0.0, t0, 0.0)
    save_ts = _resolve_saveat(saveat, t0, t1)
    n_save = length(save_ts)
    save_τ_hi = Vector{Float64}(undef, n_save)
    save_τ_lo = Vector{Float64}(undef, n_save)
    for k in 1:n_save
        save_τ_hi[k], save_τ_lo[k] = _dd_sub(save_ts[k], 0.0, t0, 0.0)
    end
    census_timing in (:pre_action, :post_action) ||
        throw(ArgumentError("census_timing must be :pre_action or :post_action; got :$census_timing."))

    noise = prob.noise
    env = deepcopy(prob.environment)

    founders = IndividualRecord{ID, M}[
        IndividualRecord{ID, M}(r.id, r.lineage, r.parent1, r.parent2, r.birth_time,
                                deepcopy(r.mark), r.birth_count, r.alive,
                                _initial_lineage_path(r, track_lineage_paths))
        for r in prob.initial_individuals
    ]
    sort!(founders; by = r -> r.lineage)
    initial_founders_snap = IndividualRecord{ID, M}[_detach_record(r) for r in founders]

    n_init = length(founders)
    slots = Vector{IndividualRecord{ID, M}}(undef, n_init)
    alive_mask = falses(n_init)
    gens = ones(Int, n_init)
    free_slots = Int[]

    τ_ref_birth_hi = zeros(Float64, n_init)
    τ_ref_birth_lo = zeros(Float64, n_init)
    b_rate_slot = zeros(Float64, n_init)
    E_birth_ref = Vector{Float64}(undef, n_init)
    birth_hit = falses(n_init)
    τ_birth_dl_hi = fill(Inf, n_init)
    τ_birth_dl_lo = zeros(Float64, n_init)

    τ_ref_intr_hi = zeros(Float64, n_init)
    τ_ref_intr_lo = zeros(Float64, n_init)
    E_intr_ref = Vector{Float64}(undef, n_init)
    intr_hit = falses(n_init)
    τ_intr_dl_hi = fill(Inf, n_init)
    τ_intr_dl_lo = zeros(Float64, n_init)

    T_crowd_hi = Vector{Float64}(undef, n_init)
    T_crowd_lo = zeros(Float64, n_init)

    birth_heap = BinaryMinHeap{_MarkedHeapEntry}()
    intr_heap = BinaryMinHeap{_MarkedHeapEntry}()
    crowd_heap = BinaryMinHeap{_MarkedHeapEntry}()

    seen_ids = Set{ID}()
    seen_keys = Set{LineageKey}()
    next_id_ref = _init_id_counter(ID, founders)
    for r in founders
        push!(seen_ids, r.id)
        push!(seen_keys, r.lineage)
    end

    n_alive = 0
    C_abs_hi, C_abs_lo = 0.0, 0.0
    C_rel_hi, C_rel_lo = 0.0, 0.0

    @inbounds for i in 1:n_init
        r = founders[i]
        slots[i] = r
        if r.alive
            alive_mask[i] = true
            n_alive += 1
        else
            push!(free_slots, i)
            E_birth_ref[i] = Inf; E_intr_ref[i] = Inf; T_crowd_hi[i] = Inf
        end
    end

    @inbounds for i in 1:n_init
        alive_mask[i] || continue
        r = slots[i]
        E_birth_ref[i] = draw_exp(noise, LANE_MARK_BIRTH, r.lineage, r.birth_count + 1)
        E_intr_ref[i] = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, r.lineage, 1)
        T_crowd_hi[i], T_crowd_lo[i] = _dd_add(C_rel_hi, C_rel_lo,
                                               draw_exp(noise, LANE_MARK_DEATH_CROWDING, r.lineage, 1), 0.0)
    end

    acts = MarkedAction[a for a in prob.actions if t0 <= a.time <= t1]
    n_acts = length(acts)
    act_τ_hi = Vector{Float64}(undef, n_acts)
    act_τ_lo = Vector{Float64}(undef, n_acts)
    for k in 1:n_acts
        act_τ_hi[k], act_τ_lo[k] = _dd_sub(acts[k].time, 0.0, t0, 0.0)
    end
    act_idx = 1
    action_id_counts = Dict{Symbol, Int}()

    clocks_initialized = false
    @inline function _init_heaps!(τ_hi_now::Float64, τ_lo_now::Float64, t_now::Float64)
        clocks_initialized && return nothing
        clocks_initialized = true
        _dd_cmp(τ_hi_now, τ_lo_now, T_end_hi, T_end_lo) >= 0 && return nothing
        need_st = !_birth_is_constant_builtin(prob) && n_alive > 0
        st_init = need_st ? _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env) : nothing
        @inbounds for i in eachindex(slots)
            alive_mask[i] || continue
            r = slots[i]
            g = gens[i]
            bi = if prob.birth_hazard !== nothing
                0.0
            elseif prob.birth_rate isa ConstantBirthRate
                prob.birth_rate.rate
            else
                _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(r), st_init, t_now)), "birth_rate", t_now)
            end
            b_rate_slot[i] = bi
            hb, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, r, st_init, t0,
                                                                τ_ref_birth_hi[i], τ_ref_birth_lo[i],
                                                                T_end_hi, T_end_lo, E_birth_ref[i], bi)
            birth_hit[i] = hb; τ_birth_dl_hi[i] = hb ? tdb_hi : Inf; τ_birth_dl_lo[i] = hb ? tdb_lo : 0.0
            hb && push!(birth_heap, _MarkedHeapEntry(tdb_hi, tdb_lo, r.lineage, i, g))
            hi, tdi_hi, tdi_lo = _invert_hazard_rel_dd(prob.intrinsic_hazard, r.mark, t0,
                                                       τ_ref_intr_hi[i], τ_ref_intr_lo[i],
                                                       T_end_hi, T_end_lo, E_intr_ref[i], env)
            intr_hit[i] = hi; τ_intr_dl_hi[i] = hi ? tdi_hi : Inf; τ_intr_dl_lo[i] = hi ? tdi_lo : 0.0
            hi && push!(intr_heap, _MarkedHeapEntry(tdi_hi, tdi_lo, r.lineage, i, g))
            push!(crowd_heap, _MarkedHeapEntry(T_crowd_hi[i], T_crowd_lo[i], r.lineage, i, g))
        end
        return nothing
    end

    events_out = save_events ? EventRecord{ID, M}[] : nothing
    pedigree_out = save_pedigree ? PedigreeEdge{ID}[] : nothing
    lifecycle_out = save_pedigree ? Tuple{Symbol, ID, Union{Nothing, ID}, Union{Nothing, ID}, Float64}[] : nothing

    τ_hi, τ_lo = 0.0, 0.0
    t_exact_cur = t0
    first_ext::Union{Nothing, Float64} = n_alive == 0 ? t0 : nothing
    t_out = Float64[]
    n_out = Int[]
    census_raw = Any[]
    save_idx = 1

    @inline function emit_save_up_to!(τ_lim_hi::Float64, τ_lim_lo::Float64, inclusive::Bool,
                                      c_rate_cur::Float64, state_for_ci::Union{Nothing, MarkedPopulationState})
        while save_idx <= n_save
            sk_hi = save_τ_hi[save_idx]; sk_lo = save_τ_lo[save_idx]
            cond = inclusive ? _dd_le(sk_hi, sk_lo, τ_lim_hi, τ_lim_lo) : _dd_lt(sk_hi, sk_lo, τ_lim_hi, τ_lim_lo)
            if cond
                ts_k = save_ts[save_idx]
                dC = _crowding_step_delta_dd(prob, state_for_ci, c_rate_cur, t0, τ_hi, τ_lo, sk_hi, sk_lo)
                Ck_hi, Ck_lo = _dd_add(C_abs_hi, C_abs_lo, dC, 0.0)
                st_k = _build_state_snapshot(slots, alive_mask, n_alive, ts_k, Ck_hi + Ck_lo, env)
                push!(t_out, ts_k)
                push!(n_out, n_alive)
                push!(census_raw, prob.census_fn(st_k))
                save_idx += 1
            else
                break
            end
        end
    end

    # Periodic heap compaction using bottom-up O(N) heapify (DataStructures.BinaryMinHeap(::Vector))
    # + periodic crowding-clock rebasing (V13, W10, W34)
    function compact_heaps_if_needed!()
        if n_alive == 0
            C_rel_hi, C_rel_lo = 0.0, 0.0
        elseif C_rel_hi > 1e6
            c_entries = _MarkedHeapEntry[]
            sizehint!(c_entries, n_alive)
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                T_crowd_hi[i], T_crowd_lo[i] = _dd_sub(T_crowd_hi[i], T_crowd_lo[i], C_rel_hi, C_rel_lo)
                push!(c_entries, _MarkedHeapEntry(T_crowd_hi[i], T_crowd_lo[i], slots[i].lineage, i, gens[i]))
            end
            C_rel_hi, C_rel_lo = 0.0, 0.0
            crowd_heap = BinaryMinHeap{_MarkedHeapEntry}(c_entries)
        end
        thresh = max(128, 4 * max(n_alive, 1))
        if length(birth_heap) > thresh
            b_entries = _MarkedHeapEntry[]
            sizehint!(b_entries, n_alive)
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                if birth_hit[i] && _dd_le(τ_birth_dl_hi[i], τ_birth_dl_lo[i], T_end_hi, T_end_lo)
                    push!(b_entries, _MarkedHeapEntry(τ_birth_dl_hi[i], τ_birth_dl_lo[i], slots[i].lineage, i, gens[i]))
                end
            end
            birth_heap = BinaryMinHeap{_MarkedHeapEntry}(b_entries)
        end
        if length(intr_heap) > thresh
            i_entries = _MarkedHeapEntry[]
            sizehint!(i_entries, n_alive)
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                if intr_hit[i] && _dd_le(τ_intr_dl_hi[i], τ_intr_dl_lo[i], T_end_hi, T_end_lo)
                    push!(i_entries, _MarkedHeapEntry(τ_intr_dl_hi[i], τ_intr_dl_lo[i], slots[i].lineage, i, gens[i]))
                end
            end
            intr_heap = BinaryMinHeap{_MarkedHeapEntry}(i_entries)
        end
        if length(crowd_heap) > thresh
            c_entries = _MarkedHeapEntry[]
            sizehint!(c_entries, n_alive)
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                push!(c_entries, _MarkedHeapEntry(T_crowd_hi[i], T_crowd_lo[i], slots[i].lineage, i, gens[i]))
            end
            crowd_heap = BinaryMinHeap{_MarkedHeapEntry}(c_entries)
        end
    end

    @inline function allocate_slot_only!(rec::IndividualRecord{ID, M},
                                         τ_now_hi::Float64, τ_now_lo::Float64,
                                         eb::Float64, ei::Float64,
                                         tc_hi::Float64, tc_lo::Float64)::Int
        if !isempty(free_slots)
            s = pop!(free_slots)
            slots[s] = rec
            alive_mask[s] = true
            gens[s] += 1
            τ_ref_birth_hi[s] = τ_now_hi; τ_ref_birth_lo[s] = τ_now_lo
            b_rate_slot[s] = 0.0; E_birth_ref[s] = eb; birth_hit[s] = false; τ_birth_dl_hi[s] = Inf; τ_birth_dl_lo[s] = 0.0
            τ_ref_intr_hi[s] = τ_now_hi; τ_ref_intr_lo[s] = τ_now_lo
            E_intr_ref[s] = ei; intr_hit[s] = false; τ_intr_dl_hi[s] = Inf; τ_intr_dl_lo[s] = 0.0
            T_crowd_hi[s] = tc_hi; T_crowd_lo[s] = tc_lo
            return s
        else
            push!(slots, rec); push!(alive_mask, true); push!(gens, 1)
            push!(τ_ref_birth_hi, τ_now_hi); push!(τ_ref_birth_lo, τ_now_lo)
            push!(b_rate_slot, 0.0); push!(E_birth_ref, eb); push!(birth_hit, false); push!(τ_birth_dl_hi, Inf); push!(τ_birth_dl_lo, 0.0)
            push!(τ_ref_intr_hi, τ_now_hi); push!(τ_ref_intr_lo, τ_now_lo)
            push!(E_intr_ref, ei); push!(intr_hit, false); push!(τ_intr_dl_hi, Inf); push!(τ_intr_dl_lo, 0.0)
            push!(T_crowd_hi, tc_hi); push!(T_crowd_lo, tc_lo)
            return length(slots)
        end
    end

    @inline function push_slot_heaps!(idx::Int, τ_now_hi::Float64, τ_now_lo::Float64, bi::Float64,
                                      st_b::Union{Nothing, MarkedPopulationState})
        r = slots[idx]
        g = gens[idx]
        b_rate_slot[idx] = bi
        hb, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, r, st_b, t0,
                                                            τ_now_hi, τ_now_lo, T_end_hi, T_end_lo, E_birth_ref[idx], bi)
        birth_hit[idx] = hb; τ_birth_dl_hi[idx] = hb ? tdb_hi : Inf; τ_birth_dl_lo[idx] = hb ? tdb_lo : 0.0
        hb && push!(birth_heap, _MarkedHeapEntry(tdb_hi, tdb_lo, r.lineage, idx, g))
        hi, tdi_hi, tdi_lo = _invert_hazard_rel_dd(prob.intrinsic_hazard, r.mark, t0,
                                                   τ_now_hi, τ_now_lo, T_end_hi, T_end_lo, E_intr_ref[idx], env)
        intr_hit[idx] = hi; τ_intr_dl_hi[idx] = hi ? tdi_hi : Inf; τ_intr_dl_lo[idx] = hi ? tdi_lo : 0.0
        hi && push!(intr_heap, _MarkedHeapEntry(tdi_hi, tdi_lo, r.lineage, idx, g))
        push!(crowd_heap, _MarkedHeapEntry(T_crowd_hi[idx], T_crowd_lo[idx], r.lineage, idx, g))
    end

    n_events = 0
    retcode = SciMLBase.ReturnCode.Success
    t_reached_complete = true

    batch_active = false
    batch_cap_hi, batch_cap_lo = 0.0, 0.0

    pop_intr = _MarkedHeapEntry[]
    pop_crowd = _MarkedHeapEntry[]
    pop_birth = _MarkedHeapEntry[]

    # W15: Zero-length tspan with no actions needs no rate evaluation at all
    if _dd_le(T_end_hi, T_end_lo, 0.0, 0.0) && n_acts == 0
        emit_save_up_to!(0.0, 0.0, true, 0.0, nothing)
    else
        while true
            t_cur = t_exact_cur

            has_immediate_action = (act_idx <= n_acts && _dd_cmp(act_τ_hi[act_idx], act_τ_lo[act_idx], τ_hi, τ_lo) == 0)
            if !clocks_initialized && !has_immediate_action
                _init_heaps!(τ_hi, τ_lo, t_cur)
            end

            if n_alive == 0
                first_ext === nothing && (first_ext = t_cur)
                C_rel_hi, C_rel_lo = 0.0, 0.0
                if act_idx > n_acts && _can_short_circuit_extinction(prob)
                    emit_save_up_to!(T_end_hi, T_end_lo, true, 0.0, nothing)
                    τ_hi, τ_lo = T_end_hi, T_end_lo
                    t_exact_cur = t1
                    break
                end
            end

            τ_act_hi = act_idx <= n_acts ? act_τ_hi[act_idx] : Inf
            τ_act_lo = act_idx <= n_acts ? act_τ_lo[act_idx] : 0.0
            has_knot, knot_orig, τ_knot_hi, τ_knot_lo = if has_immediate_action
                (false, Inf, Inf, 0.0)
            else
                _next_user_knot_rel_dd(prob.hazard_knots_fn, env, t0, τ_hi, τ_lo, T_end_hi, T_end_lo)
            end

            τh_hi, τh_lo = T_end_hi, T_end_lo
            if act_idx <= n_acts && _dd_lt(τ_act_hi, τ_act_lo, τh_hi, τh_lo)
                τh_hi, τh_lo = τ_act_hi, τ_act_lo
            end
            if has_knot && _dd_lt(τ_knot_hi, τ_knot_lo, τh_hi, τh_lo)
                τh_hi, τh_lo = τ_knot_hi, τ_knot_lo
            end

            need_state_crowd = !has_immediate_action && (
                prob.crowding_integral !== nothing ||
                !(prob.crowding_rate isa ZeroCrowdingRate || prob.crowding_rate isa LinearCrowdingRate)
            )
            state_crowd = need_state_crowd ? _build_state_snapshot(slots, alive_mask, n_alive, t_cur, C_abs_hi + C_abs_lo, env) : nothing
            c_rate = if has_immediate_action || prob.crowding_integral !== nothing
                0.0
            elseif prob.crowding_rate isa ZeroCrowdingRate
                0.0
            elseif prob.crowding_rate isa LinearCrowdingRate
                n_alive == 0 ? 0.0 : _validate_nonneg_rate(Float64(n_alive) / prob.crowding_rate.K, "crowding_rate", t_cur)
            else
                _validate_nonneg_rate(Float64(prob.crowding_rate(state_crowd, t_cur)), "crowding_rate", t_cur)
            end

            τ_min_hi, τ_min_lo = Inf, 0.0
            τ_exec_hi, τ_exec_lo = Inf, 0.0
            best_slot = 0
            best_rank = 99
            best_lineage = LineageKey(typemax(UInt64), typemax(UInt64))
            popped_winner = false

            if !has_immediate_action && n_alive > 0
                e_intr = _peek_valid_heap!(intr_heap, alive_mask, gens)
                e_crowd = _peek_valid_heap!(crowd_heap, alive_mask, gens)
                e_birth = _peek_valid_heap!(birth_heap, alive_mask, gens)

                τi_hi, τi_lo = if e_intr !== nothing && _dd_le(e_intr.key_hi, e_intr.key_lo, τh_hi, τh_lo)
                    _dd_lt(e_intr.key_hi, e_intr.key_lo, τ_hi, τ_lo) ? (τ_hi, τ_lo) : (e_intr.key_hi, e_intr.key_lo)
                else
                    (Inf, 0.0)
                end

                τc_hi, τc_lo = (Inf, 0.0)
                if e_crowd !== nothing
                    hit_c, dc_hi, dc_lo = _crowding_candidate_rel_dd(
                        prob, state_crowd, c_rate, t0, τ_hi, τ_lo, τh_hi, τh_lo,
                        C_rel_hi, C_rel_lo, e_crowd.key_hi, e_crowd.key_lo
                    )
                    if hit_c
                        τc_hi, τc_lo = _dd_lt(dc_hi, dc_lo, τ_hi, τ_lo) ? (τ_hi, τ_lo) : (dc_hi, dc_lo)
                    end
                end

                τb_hi, τb_lo = if e_birth !== nothing && _dd_le(e_birth.key_hi, e_birth.key_lo, τh_hi, τh_lo)
                    _dd_lt(e_birth.key_hi, e_birth.key_lo, τ_hi, τ_lo) ? (τ_hi, τ_lo) : (e_birth.key_hi, e_birth.key_lo)
                else
                    (Inf, 0.0)
                end

                τ_min_hi, τ_min_lo = τi_hi, τi_lo
                if _dd_lt(τc_hi, τc_lo, τ_min_hi, τ_min_lo)
                    τ_min_hi, τ_min_lo = τc_hi, τc_lo
                end
                if _dd_lt(τb_hi, τb_lo, τ_min_hi, τ_min_lo)
                    τ_min_hi, τ_min_lo = τb_hi, τb_lo
                end

                if isfinite(τ_min_hi)
                    # Determine cap (supporting both persistent anchored batch for tie_tol > 0 and exact W12 ties!)
                    cap_hi, cap_lo = τ_min_hi, τ_min_lo
                    if batch_active
                        if _dd_le(τ_min_hi, τ_min_lo, batch_cap_hi, batch_cap_lo)
                            cap_hi, cap_lo = _dd_lt(τh_hi, τh_lo, batch_cap_hi, batch_cap_lo) ? (τh_hi, τh_lo) : (batch_cap_hi, batch_cap_lo)
                            τ_exec_hi, τ_exec_lo = τ_hi, τ_lo
                        else
                            batch_active = false
                        end
                    end
                    if !batch_active
                        if alg.tie_tol > 0.0
                            cap_hi, cap_lo = _dd_add(τ_min_hi, τ_min_lo, alg.tie_tol, 0.0)
                            if _dd_gt(cap_hi, cap_lo, τh_hi, τh_lo)
                                cap_hi, cap_lo = τh_hi, τh_lo
                            end
                            batch_active = true
                            batch_cap_hi, batch_cap_lo = cap_hi, cap_lo
                        end
                        τ_exec_hi, τ_exec_lo = τ_min_hi, τ_min_lo
                    end

                    # W12 & W13: Always enumerate all valid entries mapping to <= cap_hi/cap_lo across all 3 channels
                    # (handles zero-tol crowding ties where distinct T_crowd map to the same crossing time, AND never
                    # drops the top crowding candidate via a separate C_cap recomputation!)
                    _pop_valid_within_cap_dd!(pop_intr, intr_heap, alive_mask, gens, cap_hi, cap_lo)
                    _pop_valid_within_cap_dd!(pop_birth, birth_heap, alive_mask, gens, cap_hi, cap_lo)
                    empty!(pop_crowd)
                    if e_crowd !== nothing && _dd_le(τc_hi, τc_lo, cap_hi, cap_lo)
                        while !isempty(crowd_heap)
                            ec = first(crowd_heap)
                            if !(alive_mask[ec.slot] && gens[ec.slot] == ec.gen)
                                pop!(crowd_heap)
                                continue
                            end
                            hit_ck, dck_hi, dck_lo = _crowding_candidate_rel_dd(
                                prob, state_crowd, c_rate, t0, τ_hi, τ_lo, τh_hi, τh_lo,
                                C_rel_hi, C_rel_lo, ec.key_hi, ec.key_lo
                            )
                            if !hit_ck
                                break
                            end
                            ck_hi, ck_lo = _dd_lt(dck_hi, dck_lo, τ_hi, τ_lo) ? (τ_hi, τ_lo) : (dck_hi, dck_lo)
                            if _dd_gt(ck_hi, ck_lo, cap_hi, cap_lo)
                                break
                            end
                            push!(pop_crowd, pop!(crowd_heap))
                        end
                    end

                    win_idx = 0
                    for (k, e) in enumerate(pop_intr)
                        if best_slot == 0 || _tie_winner_better(e.lineage, 1, best_lineage, best_rank)
                            best_slot = e.slot; best_rank = 1; best_lineage = e.lineage; win_idx = k
                        end
                    end
                    for (k, e) in enumerate(pop_crowd)
                        if best_slot == 0 || _tie_winner_better(e.lineage, 2, best_lineage, best_rank)
                            best_slot = e.slot; best_rank = 2; best_lineage = e.lineage; win_idx = k
                        end
                    end
                    for (k, e) in enumerate(pop_birth)
                        if best_slot == 0 || _tie_winner_better(e.lineage, 3, best_lineage, best_rank)
                            best_slot = e.slot; best_rank = 3; best_lineage = e.lineage; win_idx = k
                        end
                    end

                    is_act_prev = (act_idx <= n_acts) && _dd_le(τ_act_hi, τ_act_lo, T_end_hi, T_end_lo) &&
                                  _dd_le(τ_act_hi, τ_act_lo, τ_exec_hi, τ_exec_lo) &&
                                  (!has_knot || _dd_le(τ_act_hi, τ_act_lo, τ_knot_hi, τ_knot_lo))
                    is_knot_prev = (!is_act_prev) && has_knot && _dd_le(τ_knot_hi, τ_knot_lo, T_end_hi, T_end_lo) &&
                                   _dd_le(τ_knot_hi, τ_knot_lo, τ_exec_hi, τ_exec_lo)
                    is_stoch_preview = (!is_act_prev) && (!is_knot_prev) && (best_slot > 0) &&
                                       _dd_le(τ_exec_hi, τ_exec_lo, T_end_hi, T_end_lo) && (n_events < alg.max_events)

                    for (k, e) in enumerate(pop_intr)
                        (is_stoch_preview && best_rank == 1 && k == win_idx) && continue
                        push!(intr_heap, e)
                    end
                    for (k, e) in enumerate(pop_crowd)
                        (is_stoch_preview && best_rank == 2 && k == win_idx) && continue
                        push!(crowd_heap, e)
                    end
                    for (k, e) in enumerate(pop_birth)
                        (is_stoch_preview && best_rank == 3 && k == win_idx) && continue
                        push!(birth_heap, e)
                    end
                    popped_winner = is_stoch_preview
                else
                    batch_active = false
                end
            else
                batch_active = false
            end

            is_action = (act_idx <= n_acts) && _dd_le(τ_act_hi, τ_act_lo, T_end_hi, T_end_lo) &&
                        _dd_le(τ_act_hi, τ_act_lo, τ_exec_hi, τ_exec_lo) &&
                        (!has_knot || _dd_le(τ_act_hi, τ_act_lo, τ_knot_hi, τ_knot_lo))
            is_knot = (!is_action) && has_knot && _dd_le(τ_knot_hi, τ_knot_lo, T_end_hi, T_end_lo) &&
                      _dd_le(τ_knot_hi, τ_knot_lo, τ_exec_hi, τ_exec_lo)
            is_stoch = (!is_action) && (!is_knot) && (best_slot > 0) && _dd_le(τ_exec_hi, τ_exec_lo, T_end_hi, T_end_lo)

            if !is_action && !is_knot && !is_stoch
                if _dd_gt(T_end_hi, T_end_lo, τ_hi, τ_lo)
                    emit_save_up_to!(T_end_hi, T_end_lo, false, c_rate, state_crowd)
                    dC = _crowding_step_delta_dd(prob, state_crowd, c_rate, t0, τ_hi, τ_lo, T_end_hi, T_end_lo)
                    C_abs_hi, C_abs_lo = _dd_add(C_abs_hi, C_abs_lo, dC, 0.0)
                    C_rel_hi, C_rel_lo = _dd_add(C_rel_hi, C_rel_lo, dC, 0.0)
                    τ_hi, τ_lo = T_end_hi, T_end_lo
                    t_exact_cur = t1
                end
                emit_save_up_to!(T_end_hi, T_end_lo, true, 0.0, nothing)
                break
            end

            if is_stoch && n_events >= alg.max_events
                retcode = SciMLBase.ReturnCode.MaxIters
                t_reached_complete = (_dd_cmp(τ_exec_hi, τ_exec_lo, τ_hi, τ_lo) != 0)
                break
            end

            τn_hi, τn_lo = is_action ? (τ_act_hi, τ_act_lo) : (is_knot ? (τ_knot_hi, τ_knot_lo) : (τ_exec_hi, τ_exec_lo))
            t_next_exact = is_action ? acts[act_idx].time :
                           (is_knot ? knot_orig : _t_abs_from_dd(t0, t1, T_end_hi, T_end_lo, τn_hi, τn_lo))
            if is_action || is_knot
                batch_active = false
            end

            if census_timing === :pre_action
                emit_save_up_to!(τn_hi, τn_lo, true, c_rate, state_crowd)
            elseif _dd_gt(τn_hi, τn_lo, τ_hi, τ_lo)
                emit_save_up_to!(τn_hi, τn_lo, false, c_rate, state_crowd)
            end

            if _dd_gt(τn_hi, τn_lo, τ_hi, τ_lo)
                dC = _crowding_step_delta_dd(prob, state_crowd, c_rate, t0, τ_hi, τ_lo, τn_hi, τn_lo)
                C_abs_hi, C_abs_lo = _dd_add(C_abs_hi, C_abs_lo, dC, 0.0)
                C_rel_hi, C_rel_lo = _dd_add(C_rel_hi, C_rel_lo, dC, 0.0)
            end
            τ_hi, τ_lo = τn_hi, τn_lo
            t_exact_cur = t_next_exact
            t_now = t_next_exact

            if is_knot
                if !_birth_is_constant_builtin(prob) && n_alive > 0
                    b_entries = _MarkedHeapEntry[]
                    sizehint!(b_entries, n_alive)
                    st_k = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env)
                    @inbounds for i in eachindex(slots)
                        alive_mask[i] || continue
                        dt_hi, dt_lo = _dd_sub(τ_hi, τ_lo, τ_ref_birth_hi[i], τ_ref_birth_lo[i])
                        if dt_hi > 0.0 || (dt_hi == 0.0 && dt_lo > 0.0)
                            if prob.birth_hazard !== nothing
                                ΔB = _birth_hazard_integral_rel_dd(prob.birth_hazard, slots[i], st_k, t0,
                                                                   τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo)
                                E_birth_ref[i] = max(0.0, E_birth_ref[i] - ΔB)
                            elseif b_rate_slot[i] > 0.0
                                ΔB = _ef_to_f64(_ef_mul(_ef(b_rate_slot[i]), _ef_add(_ef(dt_hi), _ef(dt_lo))))
                                E_birth_ref[i] = max(0.0, E_birth_ref[i] - ΔB)
                            end
                        end
                        τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                        bi = prob.birth_hazard === nothing ?
                             _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(slots[i]), st_k, t_now)), "birth_rate", t_now) : 0.0
                        b_rate_slot[i] = bi
                        hb, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, slots[i], st_k, t0,
                                                                            τ_hi, τ_lo, T_end_hi, T_end_lo, E_birth_ref[i], bi)
                        birth_hit[i] = hb; τ_birth_dl_hi[i] = hb ? tdb_hi : Inf; τ_birth_dl_lo[i] = hb ? tdb_lo : 0.0
                        hb && push!(b_entries, _MarkedHeapEntry(tdb_hi, tdb_lo, slots[i].lineage, i, gens[i]))
                    end
                    birth_heap = BinaryMinHeap{_MarkedHeapEntry}(b_entries)
                end
                continue
            end

            if is_action
                old_env = env
                coincident_knot = clocks_initialized && _has_user_knot_at_rel_dd(prob.hazard_knots_fn, old_env, t0, τ_hi, τ_lo)
                inv_births = coincident_knot && !_birth_is_constant_builtin(prob)
                inv_intr = false
                j_end = act_idx
                t_act_batch = acts[act_idx].time
                while j_end <= n_acts && acts[j_end].time == t_act_batch
                    inv = acts[j_end].invalidates
                    if inv === :all || inv === :births
                        inv_births = true
                    end
                    if inv === :all || inv === :intrinsic
                        inv_intr = true
                    end
                    j_end += 1
                end

                if clocks_initialized && inv_births
                    st_old_b = (prob.birth_hazard !== nothing && n_alive > 0) ?
                               _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, old_env) : nothing
                    @inbounds for i in eachindex(slots)
                        alive_mask[i] || continue
                        dt_hi, dt_lo = _dd_sub(τ_hi, τ_lo, τ_ref_birth_hi[i], τ_ref_birth_lo[i])
                        if dt_hi > 0.0 || (dt_hi == 0.0 && dt_lo > 0.0)
                            if prob.birth_hazard !== nothing
                                ΔB = _birth_hazard_integral_rel_dd(prob.birth_hazard, slots[i], st_old_b, t0,
                                                                   τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo)
                                E_birth_ref[i] = max(0.0, E_birth_ref[i] - ΔB)
                            elseif b_rate_slot[i] > 0.0
                                ΔB = _ef_to_f64(_ef_mul(_ef(b_rate_slot[i]), _ef_add(_ef(dt_hi), _ef(dt_lo))))
                                E_birth_ref[i] = max(0.0, E_birth_ref[i] - ΔB)
                            end
                        end
                        τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                    end
                end
                if clocks_initialized && inv_intr
                    @inbounds for i in eachindex(slots)
                        alive_mask[i] || continue
                        dt_hi, dt_lo = _dd_sub(τ_hi, τ_lo, τ_ref_intr_hi[i], τ_ref_intr_lo[i])
                        if dt_hi > 0.0 || (dt_hi == 0.0 && dt_lo > 0.0)
                            ΔH = _hazard_integral_rel_dd(prob.intrinsic_hazard, slots[i].mark, t0,
                                                         τ_ref_intr_hi[i], τ_ref_intr_lo[i], τ_hi, τ_lo, old_env)
                            E_intr_ref[i] = max(0.0, E_intr_ref[i] - ΔH)
                        end
                        τ_ref_intr_hi[i] = τ_hi; τ_ref_intr_lo[i] = τ_lo
                    end
                end

                # W11: Track (slot, generation) pairs so recycled slots are NEVER pushed twice to heaps!
                pending_intro_slots = Tuple{Int, Int}[]
                while act_idx < j_end
                    act = acts[act_idx]
                    id_occ = get(action_id_counts, act.id, 0) + 1
                    action_id_counts[act.id] = id_occ
                    pre_n = n_alive
                    ctx = ActionContext{ID, M, Any}(t_now, act_idx, env, Tuple{M, Union{Nothing, UInt64}}[], Any[])
                    act.apply!(ctx)
                    env = ctx.environment
                    if !isempty(ctx._added_marks) && !act.can_introduce
                        throw(ArgumentError("MarkedAction `$(act.id)` called `introduce!` but was constructed with `can_introduce = false`."))
                    end
                    if !isempty(ctx._cull_preds)
                        alive_ids = Int[i for i in eachindex(slots) if alive_mask[i]]
                        sort!(alive_ids; by = i -> slots[i].lineage)
                        for i in alive_ids
                            rec = slots[i]
                            rec_snap = _detach_record(rec)
                            culled = false
                            for pred in ctx._cull_preds
                                if pred(rec_snap)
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
                                    push!(events_out, EventRecord{ID, M}(t_now, :cull, rec.id, rec.parent1, rec.parent2,
                                                                         rec.birth_count, n_before_cull, n_alive, act.id, deepcopy(rec.mark)))
                                end
                                if lifecycle_out !== nothing
                                    push!(lifecycle_out, (:removal, rec.id, rec.parent1, rec.parent2, t_now))
                                end
                            end
                        end
                    end
                    if n_alive == 0
                        C_rel_hi, C_rel_lo = 0.0, 0.0
                    end
                    for (intro_ord, (mk, fid)) in enumerate(ctx._added_marks)
                        ck = fid === nothing ? _action_intro_lineage_key(act.id, id_occ, intro_ord) : founder_lineage_key(fid)
                        cid = _make_child_id(ID, ck, next_id_ref)
                        _register_identity!(seen_ids, seen_keys, cid, ck, "Action `$(act.id)`", t_now)
                        lp = track_lineage_paths ? (fid === nothing ? (-Int128(act_idx), Int[intro_ord]) : (Int128(fid), Int[])) : nothing
                        rec_new = IndividualRecord{ID, M}(cid, ck, nothing, nothing, t_now, deepcopy(mk), 0, true, lp)
                        eb = draw_exp(noise, LANE_MARK_BIRTH, ck, 1)
                        ei = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, ck, 1)
                        tc_hi, tc_lo = _dd_add(C_rel_hi, C_rel_lo, draw_exp(noise, LANE_MARK_DEATH_CROWDING, ck, 1), 0.0)
                        idx_new = allocate_slot_only!(rec_new, τ_hi, τ_lo, eb, ei, tc_hi, tc_lo)
                        push!(pending_intro_slots, (idx_new, gens[idx_new]))
                        n_alive += 1
                        if events_out !== nothing
                            push!(events_out, EventRecord{ID, M}(t_now, :introduction, cid, nothing, nothing,
                                                                 intro_ord, n_alive - 1, n_alive, act.id, deepcopy(mk)))
                        end
                        if lifecycle_out !== nothing
                            push!(lifecycle_out, (:introduction, cid, nothing, nothing, t_now))
                        end
                    end
                    if events_out !== nothing
                        push!(events_out, EventRecord{ID, M}(t_now, :action, nothing, nothing, nothing,
                                                             act_idx, pre_n, n_alive, act.id, nothing))
                    end
                    if n_alive == 0 && first_ext === nothing
                        first_ext = t_now
                    end
                    act_idx += 1
                end

                has_future_duration = _dd_lt(τ_hi, τ_lo, T_end_hi, T_end_lo)
                if has_future_duration
                    for ch_obj in (prob.intrinsic_hazard, prob.birth_hazard, prob.crowding_integral)
                        ch_obj isa QuadraticRampHazard && _resolve_quad_params(ch_obj, env)
                    end
                end

                if !clocks_initialized
                    has_future_duration && _init_heaps!(τ_hi, τ_lo, t_now)
                elseif has_future_duration
                    need_st_post = !_birth_is_constant_builtin(prob) && n_alive > 0 && (inv_births || !isempty(pending_intro_slots))
                    st_b_post = need_st_post ? _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env) : nothing

                    if inv_births
                        b_entries = _MarkedHeapEntry[]
                        sizehint!(b_entries, n_alive)
                        @inbounds for i in eachindex(slots)
                            alive_mask[i] || continue
                            bi = if prob.birth_hazard !== nothing
                                0.0
                            elseif prob.birth_rate isa ConstantBirthRate
                                prob.birth_rate.rate
                            else
                                _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(slots[i]), st_b_post, t_now)), "birth_rate", t_now)
                            end
                            b_rate_slot[i] = bi
                            hb, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, slots[i], st_b_post, t0,
                                                                                τ_ref_birth_hi[i], τ_ref_birth_lo[i],
                                                                                T_end_hi, T_end_lo, E_birth_ref[i], bi)
                            birth_hit[i] = hb; τ_birth_dl_hi[i] = hb ? tdb_hi : Inf; τ_birth_dl_lo[i] = hb ? tdb_lo : 0.0
                            hb && push!(b_entries, _MarkedHeapEntry(tdb_hi, tdb_lo, slots[i].lineage, i, gens[i]))
                        end
                        birth_heap = BinaryMinHeap{_MarkedHeapEntry}(b_entries)
                    elseif !isempty(pending_intro_slots)
                        for (idx_new, g_new) in pending_intro_slots
                            (alive_mask[idx_new] && gens[idx_new] == g_new) || continue
                            bi = if prob.birth_hazard !== nothing
                                0.0
                            elseif prob.birth_rate isa ConstantBirthRate
                                prob.birth_rate.rate
                            else
                                _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(slots[idx_new]), st_b_post, t_now)), "birth_rate", t_now)
                            end
                            b_rate_slot[idx_new] = bi
                            hb, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, slots[idx_new], st_b_post, t0,
                                                                                τ_hi, τ_lo, T_end_hi, T_end_lo, E_birth_ref[idx_new], bi)
                            birth_hit[idx_new] = hb; τ_birth_dl_hi[idx_new] = hb ? tdb_hi : Inf; τ_birth_dl_lo[idx_new] = hb ? tdb_lo : 0.0
                            hb && push!(birth_heap, _MarkedHeapEntry(tdb_hi, tdb_lo, slots[idx_new].lineage, idx_new, g_new))
                        end
                    end

                    if inv_intr
                        i_entries = _MarkedHeapEntry[]
                        sizehint!(i_entries, n_alive)
                        @inbounds for i in eachindex(slots)
                            alive_mask[i] || continue
                            hi, tdi_hi, tdi_lo = _invert_hazard_rel_dd(prob.intrinsic_hazard, slots[i].mark, t0,
                                                                       τ_ref_intr_hi[i], τ_ref_intr_lo[i],
                                                                       T_end_hi, T_end_lo, E_intr_ref[i], env)
                            intr_hit[i] = hi; τ_intr_dl_hi[i] = hi ? tdi_hi : Inf; τ_intr_dl_lo[i] = hi ? tdi_lo : 0.0
                            hi && push!(i_entries, _MarkedHeapEntry(tdi_hi, tdi_lo, slots[i].lineage, i, gens[i]))
                        end
                        intr_heap = BinaryMinHeap{_MarkedHeapEntry}(i_entries)
                    elseif !isempty(pending_intro_slots)
                        for (idx_new, g_new) in pending_intro_slots
                            (alive_mask[idx_new] && gens[idx_new] == g_new) || continue
                            hi, tdi_hi, tdi_lo = _invert_hazard_rel_dd(prob.intrinsic_hazard, slots[idx_new].mark, t0,
                                                                       τ_hi, τ_lo, T_end_hi, T_end_lo, E_intr_ref[idx_new], env)
                            intr_hit[idx_new] = hi; τ_intr_dl_hi[idx_new] = hi ? tdi_hi : Inf; τ_intr_dl_lo[idx_new] = hi ? tdi_lo : 0.0
                            hi && push!(intr_heap, _MarkedHeapEntry(tdi_hi, tdi_lo, slots[idx_new].lineage, idx_new, g_new))
                        end
                    end

                    for (idx_new, g_new) in pending_intro_slots
                        (alive_mask[idx_new] && gens[idx_new] == g_new) || continue
                        push!(crowd_heap, _MarkedHeapEntry(T_crowd_hi[idx_new], T_crowd_lo[idx_new], slots[idx_new].lineage, idx_new, g_new))
                    end
                end
                continue
            end

            # Execute stochastic event
            n_events += 1
            rec = slots[best_slot]
            pre_n = n_alive

            if best_rank == 1 || best_rank == 2
                if !popped_winner
                    best_rank == 1 ? pop!(intr_heap) : pop!(crowd_heap)
                end
                rec.alive = false
                alive_mask[best_slot] = false
                gens[best_slot] += 1
                n_alive -= 1
                push!(free_slots, best_slot)
                if n_alive == 0 && first_ext === nothing
                    first_ext = t_now
                end
                if events_out !== nothing
                    kind_d = best_rank == 1 ? :death_intrinsic : :death_crowding
                    push!(events_out, EventRecord{ID, M}(t_now, kind_d, rec.id, rec.parent1, rec.parent2,
                                                         rec.birth_count, pre_n, n_alive, kind_d, deepcopy(rec.mark)))
                end
                if lifecycle_out !== nothing
                    push!(lifecycle_out, (:removal, rec.id, rec.parent1, rec.parent2, t_now))
                end
                compact_heaps_if_needed!()
            else
                if !popped_winner
                    pop!(birth_heap)
                end
                rec.birth_count == typemax(Int) &&
                    throw(OverflowError("Individual $(rec.id) birth_count reached typemax(Int)."))
                opp = rec.birth_count + 1
                child_key = child_lineage_key(rec.lineage, opp)
                draws = MarkedDraws(noise, child_key, rec.lineage, opp)
                parent_snap = _detach_record(rec)
                mate_rec = if prob.mate_selector === nothing
                    nothing
                else
                    mate_state = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env)
                    _select_mate_authoritative(prob.mate_selector, parent_snap, slots, alive_mask, mate_state, t_now, draws)
                end
                pre_state = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env)
                rec.birth_count = opp
                child_mark = (prob.require_mate && mate_rec === nothing) ? nothing :
                             prob.offspring_mark(parent_snap, mate_rec, pre_state, t_now, draws)

                eb_next = draw_exp(noise, LANE_MARK_BIRTH, rec.lineage, opp + 1)
                τ_ref_birth_hi[best_slot] = τ_hi; τ_ref_birth_lo[best_slot] = τ_lo
                E_birth_ref[best_slot] = eb_next
                st_p = prob.birth_hazard !== nothing ? pre_state : nothing
                hb_p, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, rec, st_p, t0,
                                                                      τ_hi, τ_lo, T_end_hi, T_end_lo, eb_next, b_rate_slot[best_slot])
                birth_hit[best_slot] = hb_p; τ_birth_dl_hi[best_slot] = hb_p ? tdb_hi : Inf; τ_birth_dl_lo[best_slot] = hb_p ? tdb_lo : 0.0
                hb_p && push!(birth_heap, _MarkedHeapEntry(tdb_hi, tdb_lo, rec.lineage, best_slot, gens[best_slot]))

                if child_mark !== nothing
                    cm = convert(M, deepcopy(child_mark))
                    cid = _make_child_id(ID, child_key, next_id_ref)
                    _register_identity!(seen_ids, seen_keys, cid, child_key, "Birth", t_now)
                    p2_id = mate_rec === nothing ? nothing : mate_rec.id
                    lp = if track_lineage_paths && rec.lineage_path !== nothing
                        (rec.lineage_path[1], vcat(rec.lineage_path[2], opp))
                    else
                        nothing
                    end
                    child_rec = IndividualRecord{ID, M}(cid, child_key, rec.id, p2_id, t_now, cm, 0, true, lp)
                    eb_c = draw_exp(noise, LANE_MARK_BIRTH, child_key, 1)
                    ei_c = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, child_key, 1)
                    tc_hi, tc_lo = _dd_add(C_rel_hi, C_rel_lo, draw_exp(noise, LANE_MARK_DEATH_CROWDING, child_key, 1), 0.0)
                    idx_c = allocate_slot_only!(child_rec, τ_hi, τ_lo, eb_c, ei_c, tc_hi, tc_lo)
                    n_alive += 1
                    if _dd_lt(τ_hi, τ_lo, T_end_hi, T_end_lo)
                        st_c = _birth_is_constant_builtin(prob) ? nothing :
                               _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env)
                        bi_c = if prob.birth_hazard !== nothing
                            0.0
                        elseif prob.birth_rate isa ConstantBirthRate
                            prob.birth_rate.rate
                        else
                            _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(child_rec), st_c, t_now)), "birth_rate", t_now)
                        end
                        push_slot_heaps!(idx_c, τ_hi, τ_lo, bi_c, st_c)
                    end
                    if events_out !== nothing
                        push!(events_out, EventRecord{ID, M}(t_now, :birth, cid, rec.id, p2_id,
                                                             opp, pre_n, n_alive, :birth, deepcopy(cm)))
                    end
                    if pedigree_out !== nothing
                        push!(pedigree_out, PedigreeEdge{ID}(cid, rec.id, p2_id, t_now, opp))
                    end
                end
            end
        end
    end

    t_reached = t_exact_cur
    final_living = IndividualRecord{ID, M}[_detach_record(slots[i]) for i in eachindex(slots) if alive_mask[i]]
    sort!(final_living; by = r -> r.lineage)
    census_typed = isempty(census_raw) ? Any[] : identity.(census_raw)
    C_out = eltype(census_typed)
    return MarkedPopulationSolution{ID, M, C_out}(
        t_out, n_out, census_typed, events_out, final_living, pedigree_out,
        retcode, first_ext, n_events, prob.coupling_guarantee, prob.tspan,
        initial_founders_snap, t_reached, lifecycle_out, t_reached_complete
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
    SciMLBase.solve(prob::MarkedPopulationProblem, alg = nothing;
                    saveat = nothing, save_events = false, save_pedigree = false,
                    census_timing = :pre_action, track_lineage_paths = false,
                    equivalence = nothing) -> MarkedPopulationSolution

Simulate a continuous-time marked parent-linked population process (ADR-009).
Validates compatibility via [`supports`](@ref) before running either the reference
[`MarkedScanSolver`](@ref) or the accelerated [`MarkedHeapSolver`](@ref).
When `alg === nothing`, selects `MarkedHeapSolver()` for `SeparableClock()` problems
and `MarkedScanSolver()` for `GeneralClock()` problems. When `equivalence === nothing`,
validates against the equivalence contract implied by `prob.coupling_guarantee`.
"""
function SciMLBase.solve(prob::MarkedPopulationProblem,
                         alg::Union{Nothing, AbstractMarkedSolver} = nothing;
                         saveat = nothing,
                         save_events::Bool = false,
                         save_pedigree::Bool = false,
                         census_timing::Symbol = :pre_action,
                         track_lineage_paths::Bool = false,
                         equivalence::Union{Nothing, Symbol} = nothing)
    eff_alg = alg === nothing ?
              (prob.clock_structure isa SeparableClock ? MarkedHeapSolver() : MarkedScanSolver()) :
              alg
    eff_equiv = equivalence === nothing ? _default_equivalence_for_guarantee(prob.coupling_guarantee) : equivalence
    rep = supports(prob, eff_alg, eff_equiv)
    if !rep.supported
        throw(ArgumentError("MarkedPopulationProblem is not supported by $(typeof(eff_alg)) under equivalence `:$eff_equiv`:\n  - " *
                            join(rep.reasons, "\n  - ")))
    end
    if eff_alg isa MarkedScanSolver
        return _solve_marked_scan(prob, eff_alg; saveat = saveat, save_events = save_events,
                                  save_pedigree = save_pedigree, census_timing = census_timing,
                                  track_lineage_paths = track_lineage_paths)
    elseif eff_alg isa MarkedHeapSolver
        return _solve_marked_heap(prob, eff_alg; saveat = saveat, save_events = save_events,
                                  save_pedigree = save_pedigree, census_timing = census_timing,
                                  track_lineage_paths = track_lineage_paths)
    else
        throw(ArgumentError("Unknown AbstractMarkedSolver $(typeof(eff_alg))."))
    end
end
