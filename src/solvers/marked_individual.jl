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

@inline function _make_child_id(::Type{LineageKey}, child_key::LineageKey, ::Base.RefValue{LineageKey})::LineageKey
    return child_key
end
@inline function _make_child_id(::Type{ID}, ::LineageKey, next_int_id::Base.RefValue{ID})::ID where {ID <: Integer}
    next_int_id[] == typemax(ID) &&
        throw(OverflowError("Exhausted representable IDs for type `$ID` (reached typemax = $(typemax(ID)))."))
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

# Exact integer-indexed scalar saveat grid preserving all representable grid points (V21)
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
        # Endpoint merge tolerance bounded solely by local floating-point spacing (never 0.5*dt!)
        ulp_tol = 8.0 * eps(max(abs(t0), abs(t1), abs(elapsed)))
        k = 1
        while true
            off = k * dt
            if !isfinite(off) || off >= elapsed - ulp_tol
                break
            end
            tk = t0 + off
            if tk > out[end] && tk < t1 - ulp_tol
                push!(out, tk)
            elseif tk >= t1 - ulp_tol
                break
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

# Next strictly-future breakpoint in relative coordinates τ = k - t0 from hazard_knots_fn (F06, V09, V14)
@inline function _next_user_knot_rel(knots_fn, env, t0::Float64, τ::Float64, T_end::Float64)::Float64
    knots_fn === nothing && return Inf
    ks = knots_fn(env)
    best = Inf
    for k in ks
        kf = Float64(k)
        if isfinite(kf)
            τk = kf - t0
            if isfinite(τk) && τk > τ && τk <= T_end && τk < best
                best = τk
            end
        end
    end
    return best
end

# Check whether any user knot coincides exactly with relative time τ_target (V09)
@inline function _has_user_knot_at_rel(knots_fn, env, t0::Float64, τ_target::Float64)::Bool
    knots_fn === nothing && return false
    ks = knots_fn(env)
    for k in ks
        kf = Float64(k)
        if isfinite(kf) && (kf - t0) == τ_target
            return true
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

# Build detached dense living-individuals snapshot with deep-copied environment so historical
# census states and callbacks are completely isolated from future mutations (F13, V17)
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
    return MarkedPopulationState{ID, M, E}(living, n_alive, t, C, deepcopy(env))
end

# Authoritative mate lookup resolving callback-selected biological identity against the solver's
# own live slots registry (defeats forged/mutated records and mutated eligible vectors, V25)
function _select_mate_authoritative(mate_selector,
                                    parent_rec::IndividualRecord{ID, M},
                                    slots::Vector{IndividualRecord{ID, M}},
                                    alive_mask::BitVector,
                                    state::MarkedPopulationState{ID, M, E},
                                    t::Float64, draws::MarkedDraws) where {ID, M, E}
    mate_selector === nothing && return nothing
    eligible = living_individuals_sorted(state)
    parent_snap = _detach_record(parent_rec)
    mate_cand = mate_selector(parent_snap, eligible, state, t, draws)
    mate_cand === nothing && return nothing
    # Resolve against authoritative live slots (NOT callback-controlled eligible vector!)
    @inbounds for i in eachindex(slots)
        alive_mask[i] || continue
        r = slots[i]
        if r.id == mate_cand.id && r.lineage == mate_cand.lineage
            return _detach_record(r)
        end
    end
    throw(ArgumentError("mate_selector returned individual $(mate_cand.id) which is not living in the current population at t=$t."))
end

# Shared relative-time birth deadline helper (exact parity between Scan & Heap, V08, V09, V11, V14)
@inline function _compute_birth_deadline_rel(prob::MarkedPopulationProblem,
                                             rec::IndividualRecord,
                                             state::Union{Nothing, MarkedPopulationState},
                                             t0::Float64, τ_ref::Float64, T_end::Float64,
                                             E_b::Float64, bi::Float64)::Tuple{Bool, Float64}
    # Exhausted threshold always fires immediately at τ_ref even if new rate is 0 (V09)
    E_b <= 0.0 && return (true, τ_ref)
    if prob.birth_hazard !== nothing
        return _invert_birth_hazard_rel(prob.birth_hazard, rec, state, t0, τ_ref, T_end, E_b)
    else
        bi <= 0.0 && return (false, Inf)
        dt_b = E_b / bi
        τ_dl = τ_ref + dt_b
        return (τ_dl <= T_end, τ_dl)
    end
end

# Shared relative-time crowding helpers (supports both crowding_rate and crowding_integral, V08, V18)
@inline function _crowding_step_delta(prob::MarkedPopulationProblem,
                                      state_cur::Union{Nothing, MarkedPopulationState},
                                      c_rate::Float64,
                                      t0::Float64, τa::Float64, τb::Float64)::Float64
    τb <= τa && return 0.0
    if prob.crowding_integral !== nothing
        return _crowding_hazard_integral_rel(prob.crowding_integral, state_cur, t0, τa, τb)
    else
        return c_rate == 0.0 ? 0.0 : (c_rate * (τb - τa))
    end
end

@inline function _crowding_candidate_rel(prob::MarkedPopulationProblem,
                                         state_cur::Union{Nothing, MarkedPopulationState},
                                         c_rate::Float64,
                                         t0::Float64, τ::Float64, τ_horizon::Float64,
                                         C::Float64, T_crowd_i::Float64)::Tuple{Bool, Float64}
    rem_c = max(0.0, T_crowd_i - C)
    # Already-exhausted crowding clock fires immediately even if rate dropped to 0 (V09)
    rem_c <= 0.0 && return (true, τ)
    if prob.crowding_integral !== nothing
        return _invert_crowding_hazard_rel(prob.crowding_integral, state_cur, t0, τ, τ_horizon, rem_c)
    else
        c_rate <= 0.0 && return (false, Inf)
        dt_c = rem_c / c_rate
        τ_c = τ + dt_c
        return (τ_c <= τ_horizon, τ_c)
    end
end

@inline function _t_abs_from_rel(t0::Float64, t1::Float64, T_end::Float64, τ::Float64)::Float64
    τ <= 0.0 && return t0
    τ >= T_end && return t1
    return clamp(t0 + τ, t0, t1)
end

@inline function _can_short_circuit_extinction(prob::MarkedPopulationProblem)::Bool
    return prob.crowding_integral === nothing &&
           (prob.crowding_rate isa ZeroCrowdingRate || prob.crowding_rate isa LinearCrowdingRate)
end

@inline function _birth_is_constant_builtin(prob::MarkedPopulationProblem)::Bool
    return prob.birth_hazard === nothing && prob.birth_rate isa ConstantBirthRate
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
    t0, t1 = prob.tspan
    T_end = t1 - t0
    save_ts = _resolve_saveat(saveat, t0, t1)
    save_τs = Float64[ts - t0 for ts in save_ts]
    census_timing in (:pre_action, :post_action) ||
        throw(ArgumentError("census_timing must be :pre_action or :post_action; got :$census_timing."))

    noise = prob.noise
    env = deepcopy(prob.environment)  # F18: isolate mutable environment per solve
    is_sep = prob.clock_structure isa SeparableClock

    # Canonical founder order sorted by LineageKey (reordering-invariant); V28: infer path ONLY for founder-domain keys (hi == 0)
    founders = IndividualRecord{ID, M}[
        IndividualRecord{ID, M}(r.id, r.lineage, r.parent1, r.parent2, r.birth_time,
                                deepcopy(r.mark), r.birth_count, r.alive,
                                (track_lineage_paths && r.lineage_path === nothing) ?
                                    (r.lineage.hi == UInt64(0) ? (Int128(r.lineage.lo), Int[]) : nothing) :
                                    (r.lineage_path === nothing ? nothing : (r.lineage_path[1], copy(r.lineage_path[2]))))
        for r in prob.initial_individuals
    ]
    sort!(founders; by = r -> r.lineage)
    initial_founders_snap = IndividualRecord{ID, M}[_detach_record(r) for r in founders]

    n_init = length(founders)
    slots = Vector{IndividualRecord{ID, M}}(undef, n_init)
    alive_mask = falses(n_init)
    free_slots = Int[]
    τ_ref_birth = Vector{Float64}(undef, n_init)
    E_birth = Vector{Float64}(undef, n_init)
    b_cached = Vector{Float64}(undef, n_init)
    birth_hit = falses(n_init)
    τ_birth_dl = fill(Inf, n_init)
    τ_ref_intr = Vector{Float64}(undef, n_init)
    E_intr = Vector{Float64}(undef, n_init)
    intr_hit = falses(n_init)
    τ_intr_dl = fill(Inf, n_init)
    T_crowd = Vector{Float64}(undef, n_init)

    seen_ids = Set{ID}()
    seen_keys = Set{LineageKey}()
    next_id_ref = _init_id_counter(ID, founders)
    for r in founders
        push!(seen_ids, r.id)
        push!(seen_keys, r.lineage)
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
            τ_ref_birth[i] = 0.0; E_birth[i] = Inf; b_cached[i] = 0.0; birth_hit[i] = false; τ_birth_dl[i] = Inf
            τ_ref_intr[i] = 0.0; E_intr[i] = Inf; intr_hit[i] = false; τ_intr_dl[i] = Inf
            T_crowd[i] = Inf
        end
    end

    # Draw initial thresholds for living founders
    @inbounds for i in 1:n_init
        alive_mask[i] || continue
        r = slots[i]
        τ_ref_birth[i] = 0.0
        E_birth[i] = draw_exp(noise, LANE_MARK_BIRTH, r.lineage, r.birth_count + 1)
        b_cached[i] = 0.0
        birth_hit[i] = false
        τ_birth_dl[i] = Inf
        τ_ref_intr[i] = 0.0
        E_intr[i] = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, r.lineage, 1)
        intr_hit[i] = false
        τ_intr_dl[i] = Inf
        T_crowd[i] = C + draw_exp(noise, LANE_MARK_DEATH_CROWDING, r.lineage, 1)
    end

    acts = MarkedAction[a for a in prob.actions if t0 <= a.time <= t1]
    act_τs = Float64[a.time - t0 for a in acts]
    act_idx = 1
    n_acts = length(acts)

    # V20: Defer initial separable rate/hazard evaluation if t0 actions will replace zero-duration initial env
    clocks_initialized = false
    @inline function _init_separable_clocks!(τ_now::Float64)
        clocks_initialized && return nothing
        clocks_initialized = true
        is_sep || return nothing
        t_now = _t_abs_from_rel(t0, t1, T_end, τ_now)
        need_st = !_birth_is_constant_builtin(prob) && n_alive > 0
        st_init = need_st ? _build_state_snapshot(slots, alive_mask, n_alive, t_now, C, env) : nothing
        @inbounds for i in eachindex(slots)
            alive_mask[i] || continue
            r = slots[i]
            bi = if prob.birth_hazard !== nothing
                0.0
            elseif prob.birth_rate isa ConstantBirthRate
                prob.birth_rate.rate
            else
                _validate_nonneg_rate(Float64(prob.birth_rate(r, st_init, t_now)), "birth_rate", t_now)
            end
            b_cached[i] = bi
            hb, tdb = _compute_birth_deadline_rel(prob, r, st_init, t0, τ_ref_birth[i], T_end, E_birth[i], bi)
            birth_hit[i] = hb
            τ_birth_dl[i] = hb ? tdb : Inf
            hi, tdi = _invert_hazard_rel(prob.intrinsic_hazard, r.mark, t0, τ_ref_intr[i], T_end, E_intr[i], env)
            intr_hit[i] = hi
            τ_intr_dl[i] = hi ? tdi : Inf
        end
        return nothing
    end

    events_out = save_events ? EventRecord{ID, M}[] : nothing
    pedigree_out = save_pedigree ? PedigreeEdge{ID}[] : nothing
    lifecycle_out = save_pedigree ? Tuple{Symbol, ID, Union{Nothing, ID}, Union{Nothing, ID}, Float64}[] : nothing

    τ = 0.0
    first_ext::Union{Nothing, Float64} = n_alive == 0 ? t0 : nothing
    t_out = Float64[]
    n_out = Int[]
    census_raw = Any[]

    save_idx = 1
    n_save = length(save_ts)

    @inline function emit_save_up_to!(τ_limit::Float64, inclusive::Bool,
                                      c_rate_cur::Float64, state_for_ci::Union{Nothing, MarkedPopulationState})
        while save_idx <= n_save
            τ_k = save_τs[save_idx]
            if inclusive ? (τ_k <= τ_limit) : (τ_k < τ_limit)
                ts_k = save_ts[save_idx]
                C_k = C + _crowding_step_delta(prob, state_for_ci, c_rate_cur, t0, τ, τ_k)
                st_k = _build_state_snapshot(slots, alive_mask, n_alive, ts_k, C_k, env)
                push!(t_out, ts_k)
                push!(n_out, n_alive)
                push!(census_raw, prob.census_fn(st_k))
                save_idx += 1
            else
                break
            end
        end
    end

    @inline function add_individual_slot!(rec::IndividualRecord{ID, M}, τ_now::Float64,
                                          eb::Float64, ei::Float64, tc::Float64)::Int
        if !isempty(free_slots)
            idx = pop!(free_slots)
            slots[idx] = rec
            alive_mask[idx] = true
            τ_ref_birth[idx] = τ_now; E_birth[idx] = eb; b_cached[idx] = 0.0; birth_hit[idx] = false; τ_birth_dl[idx] = Inf
            τ_ref_intr[idx] = τ_now; E_intr[idx] = ei; intr_hit[idx] = false; τ_intr_dl[idx] = Inf
            T_crowd[idx] = tc
            return idx
        else
            push!(slots, rec)
            push!(alive_mask, true)
            push!(τ_ref_birth, τ_now); push!(E_birth, eb); push!(b_cached, 0.0); push!(birth_hit, false); push!(τ_birth_dl, Inf)
            push!(τ_ref_intr, τ_now); push!(E_intr, ei); push!(intr_hit, false); push!(τ_intr_dl, Inf)
            push!(T_crowd, tc)
            return length(slots)
        end
    end

    n_events = 0
    retcode = SciMLBase.ReturnCode.Success

    # Reusable candidate buffer for exact canonical tie_tol selection (V15)
    cand_τ = Float64[]
    cand_lin = LineageKey[]
    cand_rank = Int[]
    cand_slot = Int[]

    while true
        t_cur = _t_abs_from_rel(t0, t1, T_end, τ)

        # V20: If t0 actions exist at τ == 0, process them before evaluating zero-duration initial env rates
        has_immediate_action = (act_idx <= n_acts && act_τs[act_idx] == τ)
        if !clocks_initialized && !has_immediate_action
            _init_separable_clocks!(τ)
        end

        # V18 / F14: Only short-circuit on extinction when no actions remain AND crowding is provably zero at N=0
        if n_alive == 0
            first_ext === nothing && (first_ext = t_cur)
            if act_idx > n_acts && _can_short_circuit_extinction(prob)
                emit_save_up_to!(T_end, true, 0.0, nothing)
                τ = T_end
                break
            end
        end

        τ_act_next = act_idx <= n_acts ? act_τs[act_idx] : Inf
        τ_knot_next = _next_user_knot_rel(prob.hazard_knots_fn, env, t0, τ, T_end)
        τ_horizon = min(T_end, τ_act_next, τ_knot_next)

        # Evaluate crowding rate/integral (even at n_alive == 0 for custom clocks, V18)
        need_state_cur = !has_immediate_action && (
            !is_sep ||
            prob.crowding_integral !== nothing ||
            !(prob.crowding_rate isa ZeroCrowdingRate || prob.crowding_rate isa LinearCrowdingRate)
        )
        state_cur = need_state_cur ? _build_state_snapshot(slots, alive_mask, n_alive, t_cur, C, env) : nothing
        c_rate = if has_immediate_action || prob.crowding_integral !== nothing
            0.0
        elseif prob.crowding_rate isa ZeroCrowdingRate
            0.0
        elseif prob.crowding_rate isa LinearCrowdingRate
            n_alive == 0 ? 0.0 : _validate_nonneg_rate(Float64(n_alive) / prob.crowding_rate.K, "crowding_rate", t_cur)
        else
            _validate_nonneg_rate(Float64(prob.crowding_rate(state_cur, t_cur)), "crowding_rate", t_cur)
        end

        # Collect eligible stochastic candidates in [τ, τ_horizon] when not blocked by an immediate action
        empty!(cand_τ); empty!(cand_lin); empty!(cand_rank); empty!(cand_slot)
        τ_min_stoch = Inf

        if !has_immediate_action && n_alive > 0
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                rec = slots[i]

                # 1. Intrinsic death candidate
                hit_i, τ_di = if is_sep
                    (intr_hit[i] && τ_intr_dl[i] <= τ_horizon, τ_intr_dl[i])
                else
                    _invert_hazard_rel(prob.intrinsic_hazard, rec.mark, t0, τ, τ_horizon, E_intr[i], env)
                end
                if hit_i
                    τ_c = max(τ, τ_di)
                    if τ_c <= τ_horizon
                        τ_c < τ_min_stoch && (τ_min_stoch = τ_c)
                        push!(cand_τ, τ_c); push!(cand_lin, rec.lineage); push!(cand_rank, 1); push!(cand_slot, i)
                    end
                end

                # 2. Crowding death candidate
                hit_c, τ_dc = _crowding_candidate_rel(prob, state_cur, c_rate, t0, τ, τ_horizon, C, T_crowd[i])
                if hit_c
                    τ_c = max(τ, τ_dc)
                    if τ_c <= τ_horizon
                        τ_c < τ_min_stoch && (τ_min_stoch = τ_c)
                        push!(cand_τ, τ_c); push!(cand_lin, rec.lineage); push!(cand_rank, 2); push!(cand_slot, i)
                    end
                end

                # 3. Birth candidate
                hit_b, τ_db = if is_sep
                    (birth_hit[i] && τ_birth_dl[i] <= τ_horizon, τ_birth_dl[i])
                else
                    if prob.birth_hazard !== nothing
                        _compute_birth_deadline_rel(prob, rec, state_cur, t0, τ, τ_horizon, E_birth[i], 0.0)
                    else
                        bi = _validate_nonneg_rate(Float64(prob.birth_rate(rec, state_cur, t_cur)), "birth_rate", t_cur)
                        b_cached[i] = bi
                        _compute_birth_deadline_rel(prob, rec, state_cur, t0, τ, τ_horizon, E_birth[i], bi)
                    end
                end
                if hit_b
                    τ_c = max(τ, τ_db)
                    if τ_c <= τ_horizon
                        τ_c < τ_min_stoch && (τ_min_stoch = τ_c)
                        push!(cand_τ, τ_c); push!(cand_lin, rec.lineage); push!(cand_rank, 3); push!(cand_slot, i)
                    end
                end
            end
        end

        # V15: Select canonical winner among all eligible candidates in [τ_min_stoch, min(τ_horizon, τ_min_stoch + tie_tol)]
        best_slot = 0
        best_rank = 99
        best_lineage = LineageKey(typemax(UInt64), typemax(UInt64))
        if isfinite(τ_min_stoch)
            τ_cap = alg.tie_tol == 0.0 ? τ_min_stoch : min(τ_horizon, τ_min_stoch + alg.tie_tol)
            @inbounds for k in eachindex(cand_τ)
                if cand_τ[k] <= τ_cap
                    if best_slot == 0 || _tie_winner_better(cand_lin[k], cand_rank[k], best_lineage, best_rank)
                        best_slot = cand_slot[k]
                        best_rank = cand_rank[k]
                        best_lineage = cand_lin[k]
                    end
                end
            end
        end

        is_action = isfinite(τ_act_next) && (τ_act_next <= T_end) && (τ_act_next <= τ_min_stoch) && (τ_act_next <= τ_knot_next)
        is_knot = (!is_action) && isfinite(τ_knot_next) && (τ_knot_next <= T_end) && (τ_knot_next <= τ_min_stoch)
        is_stoch = (!is_action) && (!is_knot) && (best_slot > 0) && (τ_min_stoch <= T_end)

        if !is_action && !is_knot && !is_stoch
            if T_end > τ
                emit_save_up_to!(T_end, false, c_rate, state_cur)
                C += _crowding_step_delta(prob, state_cur, c_rate, t0, τ, T_end)
                τ = T_end
            end
            emit_save_up_to!(T_end, true, 0.0, nothing)
            break
        end

        # V37: Check max_events BEFORE advancing τ/C on an unexecuted stochastic event
        if is_stoch && n_events >= alg.max_events
            retcode = SciMLBase.ReturnCode.MaxIters
            break
        end

        τ_next = is_action ? τ_act_next : (is_knot ? τ_knot_next : τ_min_stoch)
        dt_step = max(0.0, τ_next - τ)

        # Emit saveat strictly before τ_next (and at τ_next if pre_action; post_action waits until τ strictly advances, F16)
        if census_timing === :pre_action
            emit_save_up_to!(τ_next, true, c_rate, state_cur)
        elseif τ_next > τ
            emit_save_up_to!(τ_next, false, c_rate, state_cur)
        end

        # Advance integrated clocks over [τ, τ_next]
        if dt_step > 0.0
            C += _crowding_step_delta(prob, state_cur, c_rate, t0, τ, τ_next)
            if !is_sep
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    if prob.birth_hazard !== nothing
                        ΔB = _birth_hazard_integral_rel(prob.birth_hazard, slots[i], state_cur, t0, τ, τ_next)
                        E_birth[i] = max(0.0, E_birth[i] - ΔB)
                    elseif b_cached[i] > 0.0
                        E_birth[i] = max(0.0, E_birth[i] - b_cached[i] * dt_step)
                    end
                    ΔH = _hazard_integral_rel(prob.intrinsic_hazard, slots[i].mark, t0, τ, τ_next, env)
                    E_intr[i] = max(0.0, E_intr[i] - ΔH)
                end
            end
        end
        τ = τ_next
        t_now = _t_abs_from_rel(t0, t1, T_end, τ)

        if is_knot
            # V12: Skip constant-rate birth rebuild on redundant knots identically to MarkedHeapSolver
            if is_sep && n_alive > 0 && !_birth_is_constant_builtin(prob)
                st_k = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C, env)
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    dt_bi = τ - τ_ref_birth[i]
                    if dt_bi > 0.0
                        if prob.birth_hazard !== nothing
                            E_birth[i] = max(0.0, E_birth[i] - _birth_hazard_integral_rel(prob.birth_hazard, slots[i], st_k, t0, τ_ref_birth[i], τ))
                        elseif b_cached[i] > 0.0
                            E_birth[i] = max(0.0, E_birth[i] - b_cached[i] * dt_bi)
                        end
                    end
                    τ_ref_birth[i] = τ
                    bi = prob.birth_hazard === nothing ?
                         _validate_nonneg_rate(Float64(prob.birth_rate(slots[i], st_k, t_now)), "birth_rate", t_now) : 0.0
                    b_cached[i] = bi
                    hb, tdb = _compute_birth_deadline_rel(prob, slots[i], st_k, t0, τ, T_end, E_birth[i], bi)
                    birth_hit[i] = hb
                    τ_birth_dl[i] = hb ? tdb : Inf
                end
            end
            continue
        end

        if is_action
            old_env = env
            # V09: Include coincident user knot in the same invalidation batch as tied actions
            coincident_knot = _has_user_knot_at_rel(prob.hazard_knots_fn, old_env, t0, τ)
            inv_births = coincident_knot && !_birth_is_constant_builtin(prob)
            inv_intr = false
            j_end = act_idx
            while j_end <= n_acts && act_τs[j_end] == τ
                inv = acts[j_end].invalidates
                if inv === :all || inv === :births
                    inv_births = true
                end
                if inv === :all || inv === :intrinsic
                    inv_intr = true
                end
                j_end += 1
            end

            # Advance residual thresholds of surviving individuals up to τ BEFORE env mutates
            if is_sep && clocks_initialized && inv_births
                st_old_b = (prob.birth_hazard !== nothing && n_alive > 0) ?
                           _build_state_snapshot(slots, alive_mask, n_alive, t_now, C, old_env) : nothing
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    dt_i = τ - τ_ref_birth[i]
                    if dt_i > 0.0
                        if prob.birth_hazard !== nothing
                            E_birth[i] = max(0.0, E_birth[i] - _birth_hazard_integral_rel(prob.birth_hazard, slots[i], st_old_b, t0, τ_ref_birth[i], τ))
                        elseif b_cached[i] > 0.0
                            E_birth[i] = max(0.0, E_birth[i] - b_cached[i] * dt_i)
                        end
                    end
                    τ_ref_birth[i] = τ
                end
            end
            if is_sep && clocks_initialized && inv_intr
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    dt_i = τ - τ_ref_intr[i]
                    if dt_i > 0.0
                        ΔH = _hazard_integral_rel(prob.intrinsic_hazard, slots[i].mark, t0, τ_ref_intr[i], τ, old_env)
                        E_intr[i] = max(0.0, E_intr[i] - ΔH)
                    end
                    τ_ref_intr[i] = τ
                end
            end

            # V19: Allocate introduced records immediately into slots so subsequent tied culls can remove them;
            # defer only separable rate/deadline evaluation until final post-batch env (F15, V20).
            pending_intro_slots = Int[]
            while act_idx < j_end
                act = acts[act_idx]
                pre_n = n_alive
                ctx = ActionContext{ID, M, Any}(t_now, act_idx, env, Tuple{M, Union{Nothing, UInt64}}[], Any[])
                act.apply!(ctx)
                env = ctx.environment
                if !isempty(ctx._added_marks) && !act.can_introduce
                    throw(ArgumentError("MarkedAction `$(act.id)` called `introduce!` but was constructed with `can_introduce = false`."))
                end
                # Apply culls in canonical LineageKey order (sees earlier tied introductions, V19)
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
                                push!(events_out, EventRecord{ID, M}(t_now, :cull, rec.id, rec.parent1, rec.parent2,
                                                                     rec.birth_count, n_before_cull, n_alive, act.id, rec.mark))
                            end
                            if lifecycle_out !== nothing
                                push!(lifecycle_out, (:removal, rec.id, rec.parent1, rec.parent2, t_now))
                            end
                        end
                    end
                end
                # Apply introductions immediately into slots with checked registration (F12, V16, V19)
                for (intro_ord, (mk, fid)) in enumerate(ctx._added_marks)
                    ck = fid === nothing ? _action_intro_lineage_key(act_idx, intro_ord) : founder_lineage_key(fid)
                    cid = _make_child_id(ID, ck, next_id_ref)
                    _register_identity!(seen_ids, seen_keys, cid, ck, "Action `$(act.id)`", t_now)
                    lp = track_lineage_paths ? (fid === nothing ? (-Int128(act_idx), Int[intro_ord]) : (Int128(fid), Int[])) : nothing
                    rec_new = IndividualRecord{ID, M}(cid, ck, nothing, nothing, t_now, deepcopy(mk), 0, true, lp)
                    eb = draw_exp(noise, LANE_MARK_BIRTH, ck, 1)
                    ei = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, ck, 1)
                    tc = C + draw_exp(noise, LANE_MARK_DEATH_CROWDING, ck, 1)
                    idx_new = add_individual_slot!(rec_new, τ, eb, ei, tc)
                    push!(pending_intro_slots, idx_new)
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

            # V20: Validate environment-backed QuadraticRampHazard ONCE on final post-batch env
            if prob.intrinsic_hazard isa QuadraticRampHazard
                _resolve_quad_params(prob.intrinsic_hazard, env)
            end

            if !clocks_initialized
                _init_separable_clocks!(τ)
            else
                # Re-evaluate separable clocks under final post-batch env
                if is_sep && n_alive > 0
                    need_st_post = !_birth_is_constant_builtin(prob) && (inv_births || !isempty(pending_intro_slots))
                    st_post = need_st_post ? _build_state_snapshot(slots, alive_mask, n_alive, t_now, C, env) : nothing
                    if inv_births
                        @inbounds for i in eachindex(slots)
                            alive_mask[i] || continue
                            bi = if prob.birth_hazard !== nothing
                                0.0
                            elseif prob.birth_rate isa ConstantBirthRate
                                prob.birth_rate.rate
                            else
                                _validate_nonneg_rate(Float64(prob.birth_rate(slots[i], st_post, t_now)), "birth_rate", t_now)
                            end
                            b_cached[i] = bi
                            hb, tdb = _compute_birth_deadline_rel(prob, slots[i], st_post, t0, τ_ref_birth[i], T_end, E_birth[i], bi)
                            birth_hit[i] = hb
                            τ_birth_dl[i] = hb ? tdb : Inf
                        end
                    elseif !isempty(pending_intro_slots)
                        for idx_new in pending_intro_slots
                            alive_mask[idx_new] || continue
                            r_n = slots[idx_new]
                            bi = if prob.birth_hazard !== nothing
                                0.0
                            elseif prob.birth_rate isa ConstantBirthRate
                                prob.birth_rate.rate
                            else
                                _validate_nonneg_rate(Float64(prob.birth_rate(r_n, st_post, t_now)), "birth_rate", t_now)
                            end
                            b_cached[idx_new] = bi
                            hb, tdb = _compute_birth_deadline_rel(prob, r_n, st_post, t0, τ, T_end, E_birth[idx_new], bi)
                            birth_hit[idx_new] = hb
                            τ_birth_dl[idx_new] = hb ? tdb : Inf
                        end
                    end

                    if inv_intr
                        @inbounds for i in eachindex(slots)
                            alive_mask[i] || continue
                            hi, tdi = _invert_hazard_rel(prob.intrinsic_hazard, slots[i].mark, t0, τ_ref_intr[i], T_end, E_intr[i], env)
                            intr_hit[i] = hi
                            τ_intr_dl[i] = hi ? tdi : Inf
                        end
                    elseif !isempty(pending_intro_slots)
                        for idx_new in pending_intro_slots
                            alive_mask[idx_new] || continue
                            hi, tdi = _invert_hazard_rel(prob.intrinsic_hazard, slots[idx_new].mark, t0, τ, T_end, E_intr[idx_new], env)
                            intr_hit[idx_new] = hi
                            τ_intr_dl[idx_new] = hi ? tdi : Inf
                        end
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
            n_alive -= 1
            push!(free_slots, best_slot)
            if n_alive == 0 && first_ext === nothing
                first_ext = t_now
            end
            if events_out !== nothing
                kind_d = best_rank == 1 ? :death_intrinsic : :death_crowding
                push!(events_out, EventRecord{ID, M}(t_now, kind_d, rec.id, rec.parent1, rec.parent2,
                                                     rec.birth_count, pre_n, n_alive, kind_d, rec.mark))
            end
            if lifecycle_out !== nothing
                push!(lifecycle_out, (:removal, rec.id, rec.parent1, rec.parent2, t_now))
            end
        else
            # Birth (parent remains alive!)
            rec.birth_count += 1
            opp = rec.birth_count
            child_key = child_lineage_key(rec.lineage, opp)
            draws = MarkedDraws(noise, child_key, rec.lineage, opp)
            pre_state = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C, env)
            mate_rec = _select_mate_authoritative(prob.mate_selector, rec, slots, alive_mask, pre_state, t_now, draws)
            parent_snap = _detach_record(rec)
            child_mark = (prob.require_mate && mate_rec === nothing) ? nothing :
                         prob.offspring_mark(parent_snap, mate_rec, pre_state, t_now, draws)
            # Refresh parent's next birth threshold strictly from (parent.lineage, opp + 1)
            eb_next = draw_exp(noise, LANE_MARK_BIRTH, rec.lineage, opp + 1)
            τ_ref_birth[best_slot] = τ
            E_birth[best_slot] = eb_next
            if is_sep
                st_p = prob.birth_hazard !== nothing ? pre_state : nothing
                hb_p, tdb_p = _compute_birth_deadline_rel(prob, rec, st_p, t0, τ, T_end, eb_next, b_cached[best_slot])
                birth_hit[best_slot] = hb_p
                τ_birth_dl[best_slot] = hb_p ? tdb_p : Inf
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
                tc_c = C + draw_exp(noise, LANE_MARK_DEATH_CROWDING, child_key, 1)
                idx_c = add_individual_slot!(child_rec, τ, eb_c, ei_c, tc_c)
                n_alive += 1
                if is_sep
                    st_c = _birth_is_constant_builtin(prob) ? nothing :
                           _build_state_snapshot(slots, alive_mask, n_alive, t_now, C, env)
                    bi_c = if prob.birth_hazard !== nothing
                        0.0
                    elseif prob.birth_rate isa ConstantBirthRate
                        prob.birth_rate.rate
                    else
                        _validate_nonneg_rate(Float64(prob.birth_rate(child_rec, st_c, t_now)), "birth_rate", t_now)
                    end
                    b_cached[idx_c] = bi_c
                    hb_c, tdb_c = _compute_birth_deadline_rel(prob, child_rec, st_c, t0, τ, T_end, eb_c, bi_c)
                    birth_hit[idx_c] = hb_c
                    τ_birth_dl[idx_c] = hb_c ? tdb_c : Inf
                    hi_c, tdi_c = _invert_hazard_rel(prob.intrinsic_hazard, child_rec.mark, t0, τ, T_end, ei_c, env)
                    intr_hit[idx_c] = hi_c
                    τ_intr_dl[idx_c] = hi_c ? tdi_c : Inf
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

    t_reached = _t_abs_from_rel(t0, t1, T_end, τ)
    final_living = IndividualRecord{ID, M}[_detach_record(slots[i]) for i in eachindex(slots) if alive_mask[i]]
    sort!(final_living; by = r -> r.lineage)
    census_typed = isempty(census_raw) ? Any[] : identity.(census_raw)
    C_out = eltype(census_typed)
    return MarkedPopulationSolution{ID, M, C_out}(
        t_out, n_out, census_typed, events_out, final_living, pedigree_out,
        retcode, first_ext, n_events, prob.coupling_guarantee, prob.tspan,
        initial_founders_snap, t_reached, lifecycle_out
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

# Pop all valid entries whose relative deadline <= τ_cap into `buf` (for exact tie_tol batching, V15)
function _pop_valid_within_cap!(buf::Vector{_MarkedHeapEntry},
                                heap::BinaryMinHeap{_MarkedHeapEntry},
                                alive_mask::BitVector,
                                gens::Vector{Int},
                                τ_cap::Float64)
    empty!(buf)
    while !isempty(heap)
        e = first(heap)
        if !(alive_mask[e.slot] && gens[e.slot] == e.gen)
            pop!(heap)
            continue
        end
        e.key_val > τ_cap && break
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
    t0, t1 = prob.tspan
    T_end = t1 - t0
    save_ts = _resolve_saveat(saveat, t0, t1)
    save_τs = Float64[ts - t0 for ts in save_ts]
    census_timing in (:pre_action, :post_action) ||
        throw(ArgumentError("census_timing must be :pre_action or :post_action; got :$census_timing."))

    noise = prob.noise
    env = deepcopy(prob.environment)  # F18: isolate mutable environment per solve

    founders = IndividualRecord{ID, M}[
        IndividualRecord{ID, M}(r.id, r.lineage, r.parent1, r.parent2, r.birth_time,
                                deepcopy(r.mark), r.birth_count, r.alive,
                                (track_lineage_paths && r.lineage_path === nothing) ?
                                    (r.lineage.hi == UInt64(0) ? (Int128(r.lineage.lo), Int[]) : nothing) :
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

    # Relative-time epoch references & cached deadlines (exact bit-for-bit parity with Scan, V11-V14)
    τ_ref_birth = Vector{Float64}(undef, n_init)
    b_rate_slot = Vector{Float64}(undef, n_init)
    E_birth_ref = Vector{Float64}(undef, n_init)
    birth_hit = falses(n_init)
    τ_birth_dl = fill(Inf, n_init)
    τ_ref_intr = Vector{Float64}(undef, n_init)
    E_intr_ref = Vector{Float64}(undef, n_init)
    intr_hit = falses(n_init)
    τ_intr_dl = fill(Inf, n_init)
    T_crowd_slot = Vector{Float64}(undef, n_init)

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
    C = 0.0
    @inbounds for i in 1:n_init
        r = founders[i]
        slots[i] = r
        if r.alive
            alive_mask[i] = true
            n_alive += 1
        else
            push!(free_slots, i)
            τ_ref_birth[i] = 0.0; b_rate_slot[i] = 0.0; E_birth_ref[i] = Inf; birth_hit[i] = false; τ_birth_dl[i] = Inf
            τ_ref_intr[i] = 0.0; E_intr_ref[i] = Inf; intr_hit[i] = false; τ_intr_dl[i] = Inf
            T_crowd_slot[i] = Inf
        end
    end

    @inbounds for i in 1:n_init
        alive_mask[i] || continue
        r = slots[i]
        τ_ref_birth[i] = 0.0
        b_rate_slot[i] = 0.0
        E_birth_ref[i] = draw_exp(noise, LANE_MARK_BIRTH, r.lineage, r.birth_count + 1)
        birth_hit[i] = false
        τ_birth_dl[i] = Inf
        τ_ref_intr[i] = 0.0
        E_intr_ref[i] = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, r.lineage, 1)
        intr_hit[i] = false
        τ_intr_dl[i] = Inf
        T_crowd_slot[i] = C + draw_exp(noise, LANE_MARK_DEATH_CROWDING, r.lineage, 1)
    end

    acts = MarkedAction[a for a in prob.actions if t0 <= a.time <= t1]
    act_τs = Float64[a.time - t0 for a in acts]
    act_idx = 1
    n_acts = length(acts)

    clocks_initialized = false
    @inline function _init_heaps!(τ_now::Float64)
        clocks_initialized && return nothing
        clocks_initialized = true
        t_now = _t_abs_from_rel(t0, t1, T_end, τ_now)
        need_st = !_birth_is_constant_builtin(prob) && n_alive > 0
        st_init = need_st ? _build_state_snapshot(slots, alive_mask, n_alive, t_now, C, env) : nothing
        @inbounds for i in eachindex(slots)
            alive_mask[i] || continue
            r = slots[i]
            g = gens[i]
            bi = if prob.birth_hazard !== nothing
                0.0
            elseif prob.birth_rate isa ConstantBirthRate
                prob.birth_rate.rate
            else
                _validate_nonneg_rate(Float64(prob.birth_rate(r, st_init, t_now)), "birth_rate", t_now)
            end
            b_rate_slot[i] = bi
            hb, tdb = _compute_birth_deadline_rel(prob, r, st_init, t0, τ_ref_birth[i], T_end, E_birth_ref[i], bi)
            birth_hit[i] = hb
            τ_birth_dl[i] = hb ? tdb : Inf
            hb && push!(birth_heap, _MarkedHeapEntry(tdb, r.lineage, i, g))
            hi, tdi = _invert_hazard_rel(prob.intrinsic_hazard, r.mark, t0, τ_ref_intr[i], T_end, E_intr_ref[i], env)
            intr_hit[i] = hi
            τ_intr_dl[i] = hi ? tdi : Inf
            hi && push!(intr_heap, _MarkedHeapEntry(tdi, r.lineage, i, g))
            push!(crowd_heap, _MarkedHeapEntry(T_crowd_slot[i], r.lineage, i, g))
        end
        return nothing
    end

    events_out = save_events ? EventRecord{ID, M}[] : nothing
    pedigree_out = save_pedigree ? PedigreeEdge{ID}[] : nothing
    lifecycle_out = save_pedigree ? Tuple{Symbol, ID, Union{Nothing, ID}, Union{Nothing, ID}, Float64}[] : nothing

    τ = 0.0
    first_ext::Union{Nothing, Float64} = n_alive == 0 ? t0 : nothing
    t_out = Float64[]
    n_out = Int[]
    census_raw = Any[]

    save_idx = 1
    n_save = length(save_ts)

    @inline function emit_save_up_to!(τ_limit::Float64, inclusive::Bool,
                                      c_rate_cur::Float64, state_for_ci::Union{Nothing, MarkedPopulationState})
        while save_idx <= n_save
            τ_k = save_τs[save_idx]
            if inclusive ? (τ_k <= τ_limit) : (τ_k < τ_limit)
                ts_k = save_ts[save_idx]
                C_k = C + _crowding_step_delta(prob, state_for_ci, c_rate_cur, t0, τ, τ_k)
                st_k = _build_state_snapshot(slots, alive_mask, n_alive, ts_k, C_k, env)
                push!(t_out, ts_k)
                push!(n_out, n_alive)
                push!(census_raw, prob.census_fn(st_k))
                save_idx += 1
            else
                break
            end
        end
    end

    # Periodic heap compaction using cached exact deadlines (never drops endpoint births, V13)
    function compact_heaps_if_needed!()
        thresh = max(128, 4 * max(n_alive, 1))
        if length(birth_heap) > thresh
            bh_new = BinaryMinHeap{_MarkedHeapEntry}()
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                if birth_hit[i] && τ_birth_dl[i] <= T_end
                    push!(bh_new, _MarkedHeapEntry(τ_birth_dl[i], slots[i].lineage, i, gens[i]))
                end
            end
            birth_heap = bh_new
        end
        if length(intr_heap) > thresh
            ih_new = BinaryMinHeap{_MarkedHeapEntry}()
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                if intr_hit[i] && τ_intr_dl[i] <= T_end
                    push!(ih_new, _MarkedHeapEntry(τ_intr_dl[i], slots[i].lineage, i, gens[i]))
                end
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

    @inline function allocate_slot_only!(rec::IndividualRecord{ID, M}, τ_now::Float64,
                                         eb::Float64, ei::Float64, tc::Float64)::Int
        if !isempty(free_slots)
            s = pop!(free_slots)
            slots[s] = rec
            alive_mask[s] = true
            gens[s] += 1
            τ_ref_birth[s] = τ_now; b_rate_slot[s] = 0.0; E_birth_ref[s] = eb; birth_hit[s] = false; τ_birth_dl[s] = Inf
            τ_ref_intr[s] = τ_now; E_intr_ref[s] = ei; intr_hit[s] = false; τ_intr_dl[s] = Inf
            T_crowd_slot[s] = tc
            return s
        else
            push!(slots, rec)
            push!(alive_mask, true)
            push!(gens, 1)
            push!(τ_ref_birth, τ_now); push!(b_rate_slot, 0.0); push!(E_birth_ref, eb); push!(birth_hit, false); push!(τ_birth_dl, Inf)
            push!(τ_ref_intr, τ_now); push!(E_intr_ref, ei); push!(intr_hit, false); push!(τ_intr_dl, Inf)
            push!(T_crowd_slot, tc)
            return length(slots)
        end
    end

    @inline function push_slot_heaps!(idx::Int, τ_now::Float64, bi::Float64, st_b::Union{Nothing, MarkedPopulationState})
        r = slots[idx]
        g = gens[idx]
        b_rate_slot[idx] = bi
        hb, tdb = _compute_birth_deadline_rel(prob, r, st_b, t0, τ_now, T_end, E_birth_ref[idx], bi)
        birth_hit[idx] = hb
        τ_birth_dl[idx] = hb ? tdb : Inf
        hb && push!(birth_heap, _MarkedHeapEntry(tdb, r.lineage, idx, g))
        hi, tdi = _invert_hazard_rel(prob.intrinsic_hazard, r.mark, t0, τ_now, T_end, E_intr_ref[idx], env)
        intr_hit[idx] = hi
        τ_intr_dl[idx] = hi ? tdi : Inf
        hi && push!(intr_heap, _MarkedHeapEntry(tdi, r.lineage, idx, g))
        push!(crowd_heap, _MarkedHeapEntry(T_crowd_slot[idx], r.lineage, idx, g))
    end

    n_events = 0
    retcode = SciMLBase.ReturnCode.Success

    # Reusable buffers for exact tie_tol batching in heap mode (V15)
    pop_intr = _MarkedHeapEntry[]
    pop_crowd = _MarkedHeapEntry[]
    pop_birth = _MarkedHeapEntry[]

    while true
        t_cur = _t_abs_from_rel(t0, t1, T_end, τ)

        has_immediate_action = (act_idx <= n_acts && act_τs[act_idx] == τ)
        if !clocks_initialized && !has_immediate_action
            _init_heaps!(τ)
        end

        if n_alive == 0
            first_ext === nothing && (first_ext = t_cur)
            if act_idx > n_acts && _can_short_circuit_extinction(prob)
                emit_save_up_to!(T_end, true, 0.0, nothing)
                τ = T_end
                break
            end
        end

        τ_act_next = act_idx <= n_acts ? act_τs[act_idx] : Inf
        τ_knot_next = _next_user_knot_rel(prob.hazard_knots_fn, env, t0, τ, T_end)
        τ_horizon = min(T_end, τ_act_next, τ_knot_next)

        need_state_crowd = !has_immediate_action && (
            prob.crowding_integral !== nothing ||
            !(prob.crowding_rate isa ZeroCrowdingRate || prob.crowding_rate isa LinearCrowdingRate)
        )
        state_crowd = need_state_crowd ? _build_state_snapshot(slots, alive_mask, n_alive, t_cur, C, env) : nothing
        c_rate = if has_immediate_action || prob.crowding_integral !== nothing
            0.0
        elseif prob.crowding_rate isa ZeroCrowdingRate
            0.0
        elseif prob.crowding_rate isa LinearCrowdingRate
            n_alive == 0 ? 0.0 : _validate_nonneg_rate(Float64(n_alive) / prob.crowding_rate.K, "crowding_rate", t_cur)
        else
            _validate_nonneg_rate(Float64(prob.crowding_rate(state_crowd, t_cur)), "crowding_rate", t_cur)
        end

        τ_min_stoch = Inf
        best_slot = 0
        best_rank = 99
        best_lineage = LineageKey(typemax(UInt64), typemax(UInt64))
        popped_winner = false

        if !has_immediate_action && n_alive > 0
            e_intr = _peek_valid_heap!(intr_heap, alive_mask, gens)
            e_crowd = _peek_valid_heap!(crowd_heap, alive_mask, gens)
            e_birth = _peek_valid_heap!(birth_heap, alive_mask, gens)

            τ_i_min = (e_intr !== nothing && e_intr.key_val <= τ_horizon) ? max(τ, e_intr.key_val) : Inf
            τ_c_min = Inf
            if e_crowd !== nothing
                hit_c, τ_dc = _crowding_candidate_rel(prob, state_crowd, c_rate, t0, τ, τ_horizon, C, e_crowd.key_val)
                if hit_c
                    τ_c_min = max(τ, τ_dc)
                end
            end
            τ_b_min = (e_birth !== nothing && e_birth.key_val <= τ_horizon) ? max(τ, e_birth.key_val) : Inf

            τ_min_stoch = min(τ_i_min, τ_c_min, τ_b_min)

            if isfinite(τ_min_stoch)
                if alg.tie_tol == 0.0
                    # Exact zero-tolerance tie-break: heap order already selects min lineage per channel
                    if τ_i_min == τ_min_stoch
                        best_slot = e_intr.slot; best_rank = 1; best_lineage = e_intr.lineage
                    end
                    if τ_c_min == τ_min_stoch && (best_slot == 0 || _tie_winner_better(e_crowd.lineage, 2, best_lineage, best_rank))
                        best_slot = e_crowd.slot; best_rank = 2; best_lineage = e_crowd.lineage
                    end
                    if τ_b_min == τ_min_stoch && (best_slot == 0 || _tie_winner_better(e_birth.lineage, 3, best_lineage, best_rank))
                        best_slot = e_birth.slot; best_rank = 3; best_lineage = e_birth.lineage
                    end
                else
                    # V15: Exact canonical tie_tol batch across all 3 heaps (100% identical to Scan!)
                    τ_cap = min(τ_horizon, τ_min_stoch + alg.tie_tol)
                    _pop_valid_within_cap!(pop_intr, intr_heap, alive_mask, gens, τ_cap)
                    _pop_valid_within_cap!(pop_birth, birth_heap, alive_mask, gens, τ_cap)
                    empty!(pop_crowd)
                    if e_crowd !== nothing
                        C_cap = C + _crowding_step_delta(prob, state_crowd, c_rate, t0, τ, τ_cap)
                        while !isempty(crowd_heap)
                            ec = first(crowd_heap)
                            if !(alive_mask[ec.slot] && gens[ec.slot] == ec.gen)
                                pop!(crowd_heap)
                                continue
                            end
                            # Check exact crossing <= τ_cap
                            ec.key_val > C_cap && break
                            hit_ck, τ_dck = _crowding_candidate_rel(prob, state_crowd, c_rate, t0, τ, τ_cap, C, ec.key_val)
                            if !hit_ck || max(τ, τ_dck) > τ_cap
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

                    # Re-insert all entries (except if stochastic event executes, we'll know whether winner is popped)
                    # Always push back non-winners; push winner back too if action/knot wins over stoch!
                    is_stoch_preview = !(isfinite(τ_act_next) && τ_act_next <= T_end && τ_act_next <= τ_min_stoch && τ_act_next <= τ_knot_next) &&
                                       !(isfinite(τ_knot_next) && τ_knot_next <= T_end && τ_knot_next <= τ_min_stoch) &&
                                       (τ_min_stoch <= T_end) && (n_events < alg.max_events)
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
                end
            end
        end

        is_action = isfinite(τ_act_next) && (τ_act_next <= T_end) && (τ_act_next <= τ_min_stoch) && (τ_act_next <= τ_knot_next)
        is_knot = (!is_action) && isfinite(τ_knot_next) && (τ_knot_next <= T_end) && (τ_knot_next <= τ_min_stoch)
        is_stoch = (!is_action) && (!is_knot) && (best_slot > 0) && (τ_min_stoch <= T_end)

        if !is_action && !is_knot && !is_stoch
            if T_end > τ
                emit_save_up_to!(T_end, false, c_rate, state_crowd)
                C += _crowding_step_delta(prob, state_crowd, c_rate, t0, τ, T_end)
                τ = T_end
            end
            emit_save_up_to!(T_end, true, 0.0, nothing)
            break
        end

        # V37: Check max_events BEFORE advancing τ/C on an unexecuted stochastic event
        if is_stoch && n_events >= alg.max_events
            retcode = SciMLBase.ReturnCode.MaxIters
            break
        end

        τ_next = is_action ? τ_act_next : (is_knot ? τ_knot_next : τ_min_stoch)
        dt_step = max(0.0, τ_next - τ)

        if census_timing === :pre_action
            emit_save_up_to!(τ_next, true, c_rate, state_crowd)
        elseif τ_next > τ
            emit_save_up_to!(τ_next, false, c_rate, state_crowd)
        end

        if dt_step > 0.0
            C += _crowding_step_delta(prob, state_crowd, c_rate, t0, τ, τ_next)
        end
        τ = τ_next
        t_now = _t_abs_from_rel(t0, t1, T_end, τ)

        if is_knot
            if !_birth_is_constant_builtin(prob) && n_alive > 0
                bh_new = BinaryMinHeap{_MarkedHeapEntry}()
                st_k = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C, env)
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    dt_i = τ - τ_ref_birth[i]
                    if dt_i > 0.0
                        if prob.birth_hazard !== nothing
                            E_birth_ref[i] = max(0.0, E_birth_ref[i] - _birth_hazard_integral_rel(prob.birth_hazard, slots[i], st_k, t0, τ_ref_birth[i], τ))
                        elseif b_rate_slot[i] > 0.0
                            E_birth_ref[i] = max(0.0, E_birth_ref[i] - b_rate_slot[i] * dt_i)
                        end
                    end
                    τ_ref_birth[i] = τ
                    bi = prob.birth_hazard === nothing ?
                         _validate_nonneg_rate(Float64(prob.birth_rate(slots[i], st_k, t_now)), "birth_rate", t_now) : 0.0
                    b_rate_slot[i] = bi
                    hb, tdb = _compute_birth_deadline_rel(prob, slots[i], st_k, t0, τ, T_end, E_birth_ref[i], bi)
                    birth_hit[i] = hb
                    τ_birth_dl[i] = hb ? tdb : Inf
                    hb && push!(bh_new, _MarkedHeapEntry(tdb, slots[i].lineage, i, gens[i]))
                end
                birth_heap = bh_new
            end
            continue
        end

        if is_action
            old_env = env
            coincident_knot = _has_user_knot_at_rel(prob.hazard_knots_fn, old_env, t0, τ)
            inv_births = coincident_knot && !_birth_is_constant_builtin(prob)
            inv_intr = false
            j_end = act_idx
            while j_end <= n_acts && act_τs[j_end] == τ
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
                           _build_state_snapshot(slots, alive_mask, n_alive, t_now, C, old_env) : nothing
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    dt_i = τ - τ_ref_birth[i]
                    if dt_i > 0.0
                        if prob.birth_hazard !== nothing
                            E_birth_ref[i] = max(0.0, E_birth_ref[i] - _birth_hazard_integral_rel(prob.birth_hazard, slots[i], st_old_b, t0, τ_ref_birth[i], τ))
                        elseif b_rate_slot[i] > 0.0
                            E_birth_ref[i] = max(0.0, E_birth_ref[i] - b_rate_slot[i] * dt_i)
                        end
                    end
                    τ_ref_birth[i] = τ
                end
            end
            if clocks_initialized && inv_intr
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    dt_i = τ - τ_ref_intr[i]
                    if dt_i > 0.0
                        ΔH = _hazard_integral_rel(prob.intrinsic_hazard, slots[i].mark, t0, τ_ref_intr[i], τ, old_env)
                        E_intr_ref[i] = max(0.0, E_intr_ref[i] - ΔH)
                    end
                    τ_ref_intr[i] = τ
                end
            end

            # V19: Allocate introductions immediately into slots; defer heap/rate init until final post-batch env
            pending_intro_slots = Int[]
            while act_idx < j_end
                act = acts[act_idx]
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
                                push!(events_out, EventRecord{ID, M}(t_now, :cull, rec.id, rec.parent1, rec.parent2,
                                                                     rec.birth_count, n_before_cull, n_alive, act.id, rec.mark))
                            end
                            if lifecycle_out !== nothing
                                push!(lifecycle_out, (:removal, rec.id, rec.parent1, rec.parent2, t_now))
                            end
                        end
                    end
                end
                for (intro_ord, (mk, fid)) in enumerate(ctx._added_marks)
                    ck = fid === nothing ? _action_intro_lineage_key(act_idx, intro_ord) : founder_lineage_key(fid)
                    cid = _make_child_id(ID, ck, next_id_ref)
                    _register_identity!(seen_ids, seen_keys, cid, ck, "Action `$(act.id)`", t_now)
                    lp = track_lineage_paths ? (fid === nothing ? (-Int128(act_idx), Int[intro_ord]) : (Int128(fid), Int[])) : nothing
                    rec_new = IndividualRecord{ID, M}(cid, ck, nothing, nothing, t_now, deepcopy(mk), 0, true, lp)
                    eb = draw_exp(noise, LANE_MARK_BIRTH, ck, 1)
                    ei = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, ck, 1)
                    tc = C + draw_exp(noise, LANE_MARK_DEATH_CROWDING, ck, 1)
                    idx_new = allocate_slot_only!(rec_new, τ, eb, ei, tc)
                    push!(pending_intro_slots, idx_new)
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

            # V20: Validate environment-backed QuadraticRampHazard ONCE on final post-batch env
            if prob.intrinsic_hazard isa QuadraticRampHazard
                _resolve_quad_params(prob.intrinsic_hazard, env)
            end

            if !clocks_initialized
                _init_heaps!(τ)
            else
                need_st_post = !_birth_is_constant_builtin(prob) && n_alive > 0 && (inv_births || !isempty(pending_intro_slots))
                st_b_post = need_st_post ? _build_state_snapshot(slots, alive_mask, n_alive, t_now, C, env) : nothing

                if inv_births
                    bh_new = BinaryMinHeap{_MarkedHeapEntry}()
                    @inbounds for i in eachindex(slots)
                        alive_mask[i] || continue
                        bi = if prob.birth_hazard !== nothing
                            0.0
                        elseif prob.birth_rate isa ConstantBirthRate
                            prob.birth_rate.rate
                        else
                            _validate_nonneg_rate(Float64(prob.birth_rate(slots[i], st_b_post, t_now)), "birth_rate", t_now)
                        end
                        b_rate_slot[i] = bi
                        hb, tdb = _compute_birth_deadline_rel(prob, slots[i], st_b_post, t0, τ_ref_birth[i], T_end, E_birth_ref[i], bi)
                        birth_hit[i] = hb
                        τ_birth_dl[i] = hb ? tdb : Inf
                        hb && push!(bh_new, _MarkedHeapEntry(tdb, slots[i].lineage, i, gens[i]))
                    end
                    birth_heap = bh_new
                elseif !isempty(pending_intro_slots)
                    for idx_new in pending_intro_slots
                        alive_mask[idx_new] || continue
                        bi = if prob.birth_hazard !== nothing
                            0.0
                        elseif prob.birth_rate isa ConstantBirthRate
                            prob.birth_rate.rate
                        else
                            _validate_nonneg_rate(Float64(prob.birth_rate(slots[idx_new], st_b_post, t_now)), "birth_rate", t_now)
                        end
                        b_rate_slot[idx_new] = bi
                        hb, tdb = _compute_birth_deadline_rel(prob, slots[idx_new], st_b_post, t0, τ, T_end, E_birth_ref[idx_new], bi)
                        birth_hit[idx_new] = hb
                        τ_birth_dl[idx_new] = hb ? tdb : Inf
                        hb && push!(birth_heap, _MarkedHeapEntry(tdb, slots[idx_new].lineage, idx_new, gens[idx_new]))
                    end
                end

                if inv_intr
                    ih_new = BinaryMinHeap{_MarkedHeapEntry}()
                    @inbounds for i in eachindex(slots)
                        alive_mask[i] || continue
                        hi, tdi = _invert_hazard_rel(prob.intrinsic_hazard, slots[i].mark, t0, τ_ref_intr[i], T_end, E_intr_ref[i], env)
                        intr_hit[i] = hi
                        τ_intr_dl[i] = hi ? tdi : Inf
                        hi && push!(ih_new, _MarkedHeapEntry(tdi, slots[i].lineage, i, gens[i]))
                    end
                    intr_heap = ih_new
                elseif !isempty(pending_intro_slots)
                    for idx_new in pending_intro_slots
                        alive_mask[idx_new] || continue
                        hi, tdi = _invert_hazard_rel(prob.intrinsic_hazard, slots[idx_new].mark, t0, τ, T_end, E_intr_ref[idx_new], env)
                        intr_hit[idx_new] = hi
                        τ_intr_dl[idx_new] = hi ? tdi : Inf
                        hi && push!(intr_heap, _MarkedHeapEntry(tdi, slots[idx_new].lineage, idx_new, gens[idx_new]))
                    end
                end

                for idx_new in pending_intro_slots
                    alive_mask[idx_new] || continue
                    push!(crowd_heap, _MarkedHeapEntry(T_crowd_slot[idx_new], slots[idx_new].lineage, idx_new, gens[idx_new]))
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
                                                     rec.birth_count, pre_n, n_alive, kind_d, rec.mark))
            end
            if lifecycle_out !== nothing
                push!(lifecycle_out, (:removal, rec.id, rec.parent1, rec.parent2, t_now))
            end
            compact_heaps_if_needed!()
        else
            if !popped_winner
                pop!(birth_heap)
            end
            rec.birth_count += 1
            opp = rec.birth_count
            child_key = child_lineage_key(rec.lineage, opp)
            draws = MarkedDraws(noise, child_key, rec.lineage, opp)
            pre_state = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C, env)
            mate_rec = _select_mate_authoritative(prob.mate_selector, rec, slots, alive_mask, pre_state, t_now, draws)
            parent_snap = _detach_record(rec)
            child_mark = (prob.require_mate && mate_rec === nothing) ? nothing :
                         prob.offspring_mark(parent_snap, mate_rec, pre_state, t_now, draws)
            # Refresh parent's next birth clock
            eb_next = draw_exp(noise, LANE_MARK_BIRTH, rec.lineage, opp + 1)
            τ_ref_birth[best_slot] = τ
            E_birth_ref[best_slot] = eb_next
            st_p = prob.birth_hazard !== nothing ? pre_state : nothing
            hb_p, tdb_p = _compute_birth_deadline_rel(prob, rec, st_p, t0, τ, T_end, eb_next, b_rate_slot[best_slot])
            birth_hit[best_slot] = hb_p
            τ_birth_dl[best_slot] = hb_p ? tdb_p : Inf
            hb_p && push!(birth_heap, _MarkedHeapEntry(tdb_p, rec.lineage, best_slot, gens[best_slot]))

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
                tc_c = C + draw_exp(noise, LANE_MARK_DEATH_CROWDING, child_key, 1)
                idx_c = allocate_slot_only!(child_rec, τ, eb_c, ei_c, tc_c)
                n_alive += 1
                st_c = _birth_is_constant_builtin(prob) ? nothing :
                       _build_state_snapshot(slots, alive_mask, n_alive, t_now, C, env)
                bi_c = if prob.birth_hazard !== nothing
                    0.0
                elseif prob.birth_rate isa ConstantBirthRate
                    prob.birth_rate.rate
                else
                    _validate_nonneg_rate(Float64(prob.birth_rate(child_rec, st_c, t_now)), "birth_rate", t_now)
                end
                push_slot_heaps!(idx_c, τ, bi_c, st_c)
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

    t_reached = _t_abs_from_rel(t0, t1, T_end, τ)
    final_living = IndividualRecord{ID, M}[_detach_record(slots[i]) for i in eachindex(slots) if alive_mask[i]]
    sort!(final_living; by = r -> r.lineage)
    census_typed = isempty(census_raw) ? Any[] : identity.(census_raw)
    C_out = eltype(census_typed)
    return MarkedPopulationSolution{ID, M, C_out}(
        t_out, n_out, census_typed, events_out, final_living, pedigree_out,
        retcode, first_ext, n_events, prob.coupling_guarantee, prob.tspan,
        initial_founders_snap, t_reached, lifecycle_out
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
`O(N)` [`MarkedScanSolver`](@ref) or the accelerated [`MarkedHeapSolver`](@ref).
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
