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
    throw(ArgumentError("Custom IndividualRecord ID type `$ID` requires LineageKey or concrete non-Bool Integer IDs."))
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
    return Ref{ID}(mx)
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

# Exact FMA + BigInt jump scalar saveat grid preserving ALL representable interior points (V21, W16, X16, Y01)
@inline function _resolve_saveat(saveat, t0::Float64, t1::Float64)::Vector{Float64}
    t0c, t1c = _canon_time(t0), _canon_time(t1)
    if saveat === nothing
        return t0c == t1c ? Float64[t0c] : Float64[t0c, t1c]
    elseif saveat isa Real
        dt = Float64(saveat)
        (isfinite(dt) && dt > 0.0) || throw(ArgumentError("Scalar saveat step must be finite and > 0; got $dt."))
        out = Float64[t0c]
        t1c <= t0c && return out
        dt_ef = _ef(dt)
        k = 1
        k_big::Union{Nothing, BigInt} = nothing
        r_t0 = Rational{BigInt}(0)
        r_t1 = Rational{BigInt}(0)
        r_dt = Rational{BigInt}(0)
        rat_init = false
        while true
            if k_big === nothing
                kf = Float64(k)
                # X16: Exact real-number check k * dt >= t1c - t0c + single-rounding fma(k, dt, t0c)
                _exact_rate_span_cmp(dt, kf, 0.0, t1c, -t0c) >= 0 && break
                tk = _canon_time(fma(kf, dt, t0c))
                if !isfinite(tk)
                    tk = _canon_time(_ef_to_f64(_ef_add(_ef(t0c), _ef_mul(_ef(kf), dt_ef))))
                end
                (!isfinite(tk) || tk >= t1c) && break
                if tk > out[end]
                    push!(out, tk)
                    if k < 9_007_199_254_740_992 # 2^53 exact Float64 integer range
                        k += 1
                    else
                        k_big = BigInt(k) + 1
                    end
                    continue
                end
                # Y01: tk <= out[end] (step smaller than half-ULP at out[end]); switch to exact BigInt jump
                k_big = BigInt(k)
            end
            if !rat_init
                r_t0 = Rational{BigInt}(t0c)
                r_t1 = Rational{BigInt}(t1c)
                r_dt = Rational{BigInt}(dt)
                rat_init = true
            end
            r_val = r_t0 + k_big * r_dt
            r_val >= r_t1 && break
            tk = _canon_time(Float64(r_val))
            (!isfinite(tk) || tk >= t1c) && break
            if tk > out[end]
                push!(out, tk)
                k_big += 1
            else
                t_cur = out[end]
                t_next = nextfloat(t_cur)
                (!isfinite(t_next) || t_next >= t1c) && break
                r_mid = (Rational{BigInt}(t_cur) + Rational{BigInt}(t_next)) // 2
                m_jump = ceil(BigInt, (r_mid - r_t0) / r_dt)
                k_big = m_jump > k_big ? m_jump : (k_big + 1)
                r_val2 = r_t0 + k_big * r_dt
                r_val2 >= r_t1 && break
                tk2 = _canon_time(Float64(r_val2))
                if tk2 <= t_cur
                    # Exact half-ULP tie-to-even rounded back to even t_cur: advance by 1 grid step
                    k_big += 1
                    r_val2 = r_t0 + k_big * r_dt
                    r_val2 >= r_t1 && break
                    tk2 = _canon_time(Float64(r_val2))
                end
                (!isfinite(tk2) || tk2 >= t1c) && break
                if tk2 > out[end]
                    push!(out, tk2)
                end
                k_big += 1
            end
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

@noinline function _f64_rel_dd_bf(t_f64::Float64, t_sub_bf::BigFloat)::Tuple{Float64, Float64}
    prec = max(256, precision(t_sub_bf) + 64)
    return setprecision(BigFloat, prec) do
        d = BigFloat(t_f64) - t_sub_bf
        hi = Float64(d)
        !isfinite(hi) && return (hi, 0.0)
        lo = Float64(d - BigFloat(hi))
        return isfinite(lo) ? _dd_twosum(hi, lo) : (hi, 0.0)
    end
end

# Exact relative offset of an absolute Float64 timestamp from current epoch origin (t_orig or t_sub_bf) (Y04)
@inline function _f64_rel_dd(t_f64::Float64, t_orig::Float64,
                             t_sub_bf::Union{Nothing, BigFloat})::Tuple{Float64, Float64}
    t_sub_bf === nothing && return _dd_sub(t_f64, 0.0, t_orig, 0.0)
    return _f64_rel_dd_bf(t_f64, t_sub_bf)
end

# Advance high-precision local sub-epoch origin by (τ_hi, τ_lo) without rounding loss (Y04)
@noinline function _advance_sub_bf(t_orig::Float64, t_sub_bf::Union{Nothing, BigFloat},
                                   τ_hi::Float64, τ_lo::Float64)::BigFloat
    base_bf = t_sub_bf === nothing ? BigFloat(t_orig; precision = 512) : t_sub_bf
    max_e = -2000
    min_e = 2000
    if !iszero(base_bf)
        eb = exponent(base_bf)
        max_e = max(max_e, eb)
        min_e = min(min_e, eb - precision(base_bf))
    end
    if !iszero(τ_hi) && isfinite(τ_hi)
        eh = exponent(τ_hi)
        max_e = max(max_e, eh)
        min_e = min(min_e, eh - 53)
    end
    if !iszero(τ_lo) && isfinite(τ_lo)
        el = exponent(τ_lo)
        max_e = max(max_e, el)
        min_e = min(min_e, el - 53)
    end
    need_bits = max_e >= min_e ? clamp(max(512, precision(base_bf), max_e - min_e + 64), 512, 4096) : max(512, precision(base_bf))
    return setprecision(BigFloat, need_bits) do
        BigFloat(base_bf) + BigFloat(τ_hi) + BigFloat(τ_lo)
    end
end

@inline function _cur_exact_ts(t_orig::Float64, t_sub_bf::Union{Nothing, BigFloat},
                               τ_hi::Float64, τ_lo::Float64)::_ExactTS
    return _ExactTS(t_orig, τ_hi, τ_lo, t_sub_bf)
end

# Detect positive-threshold wait collapsing onto non-zero local clock (τ_hi, τ_lo) (Y04)
@inline function _positive_wait_collapsed(E_hi::Float64, E_lo::Float64, hit::Bool,
                                          dl_hi::Float64, dl_lo::Float64,
                                          τ_hi::Float64, τ_lo::Float64)::Bool
    (τ_hi == 0.0 && τ_lo == 0.0) && return false
    hit || return false
    (E_hi > 0.0 || (E_hi == 0.0 && E_lo > 0.0)) || return false
    return _dd_cmp(dl_hi, dl_lo, τ_hi, τ_lo) == 0
end

# Runtime check for non-compensated absolute-time callables on active-epoch user-knot subintervals (Y08, Z06, Z11, Z12)
function _validate_runtime_custom_callable_knots(prob::MarkedPopulationProblem,
                                                 t_now::Float64, t1::Float64, env)
    prob.hazard_knots_fn === nothing && return nothing
    t1 <= t_now && return nothing
    has_custom_int = any(ch -> ch !== nothing && !_supports_rel_dd(ch),
                         (prob.intrinsic_hazard, prob.birth_hazard, prob.crowding_integral))
    has_custom_int || return nothing
    t_epoch_end = _canon_time(t1)
    for a in prob.actions
        if t_now < a.time < t_epoch_end
            t_epoch_end = a.time
        end
    end
    sub_pts = Float64[_canon_time(t_now)]
    for k in prob.hazard_knots_fn(_detach_val(env))
        kf = _canon_time(Float64(k))
        if isfinite(kf) && t_now < kf < t_epoch_end
            push!(sub_pts, kf)
        end
    end
    push!(sub_pts, t_epoch_end)
    sort!(sub_pts)
    unique!(sub_pts)
    for idx_s in 1:(length(sub_pts) - 1)
        sa, sb = sub_pts[idx_s], sub_pts[idx_s + 1]
        span_s = sb - sa
        max_abs_s = max(abs(sa), abs(sb))
        if span_s > 0.0 && eps(max_abs_s) > 1e-6 * span_s
            throw(ArgumentError("Custom absolute-time integrated callable cannot resolve sub-ULP event times on knot sub-interval ($sa, $sb) (eps=$(eps(max_abs_s)) vs span=$span_s); use ConstantHazard/QuadraticRampHazard or shift tspan."))
        end
    end
    return nothing
end

# Next strictly-future breakpoint in compensated relative coordinates (t_orig_k, τ_hi, τ_lo) (F06, W08, W15, Y04, Z06)
@inline function _next_user_knot_rel_dd(knots_fn, env, t_orig::Float64,
                                        τ_hi::Float64, τ_lo::Float64,
                                        T_end_hi::Float64, T_end_lo::Float64,
                                        t_sub_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Bool, Float64, Float64, Float64}
    (knots_fn === nothing || _dd_cmp(τ_hi, τ_lo, T_end_hi, T_end_lo) >= 0) && return (false, Inf, Inf, 0.0)
    ks = knots_fn(_detach_val(env))
    found = false
    best_orig = Inf
    best_hi = Inf
    best_lo = 0.0
    for k in ks
        kf = _canon_time(Float64(k))
        if isfinite(kf)
            τk_hi, τk_lo = _f64_rel_dd(kf, t_orig, t_sub_bf)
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

# Check whether any user knot coincides exactly with compensated relative time (τ_hi, τ_lo) (V09, W08, Y04, Z06)
@inline function _has_user_knot_at_rel_dd(knots_fn, env, t_orig::Float64,
                                          τ_hi::Float64, τ_lo::Float64,
                                          t_sub_bf::Union{Nothing, BigFloat} = nothing)::Bool
    knots_fn === nothing && return false
    ks = knots_fn(_detach_val(env))
    for k in ks
        kf = _canon_time(Float64(k))
        if isfinite(kf)
            τk_hi, τk_lo = _f64_rel_dd(kf, t_orig, t_sub_bf)
            if _dd_cmp(τk_hi, τk_lo, τ_hi, τ_lo) == 0
                return true
            end
        end
    end
    return false
end

# Canonical (lineage, rank) comparison for tied candidates (V15, X12)
@inline function _tie_winner_better(lin_a::LineageKey, rank_a::Int,
                                    lin_b::LineageKey, rank_b::Int)::Bool
    lin_a < lin_b && return true
    lin_a > lin_b && return false
    return rank_a < rank_b
end

# Frozen initial batch member for simultaneous tie batches (X12, X25)
struct _BatchMember
    lineage::LineageKey
    rank::Int       # 1 = intr, 2 = crowd, 3 = birth
    slot::Int
    gen::Int
    birth_count::Int
end

@inline function Base.isless(a::_BatchMember, b::_BatchMember)::Bool
    a.lineage < b.lineage && return true
    a.lineage > b.lineage && return false
    a.rank < b.rank && return true
    a.rank > b.rank && return false
    return a.slot < b.slot
end

# Compensated 106-bit heap entry ordered strictly by (key_hi, key_lo, lineage, slot)
# `opp` holds `birth_count` at scheduling time for birth_heap entries and `-1` for intr/crowd entries (Y05).
struct _MarkedHeapEntry
    key_hi::Float64
    key_lo::Float64
    lineage::LineageKey
    slot::Int
    gen::Int
    opp::Int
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
        founder_id >= 1 || throw(ArgumentError("founder_id must be >= 1; got $founder_id."))
        UInt64(founder_id)
    end
    push!(ctx._added_marks, (convert(M, deepcopy(mark)), fid_u))
    return ctx
end

"""
    cull!(ctx::ActionContext, predicate)

Schedule immediate removal of all living individuals satisfying `predicate(rec::IndividualRecord)`
during a [`MarkedAction`](@ref).
"""
function cull!(ctx::ActionContext, predicate)
    push!(ctx._cull_preds, predicate)
    return ctx
end

# Build detached dense living-individuals snapshot with deep-copied environment (F13, V17; O(S_alloc) across slots)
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

@noinline function _exact_const_deadline_dd(τ_ref_hi::Float64, τ_ref_lo::Float64,
                                            τ_end_hi::Float64, τ_end_lo::Float64,
                                            E_exact_r::Rational{BigInt}, rate::Float64)::Tuple{Bool, Float64, Float64}
    τ_ref_r = Rational{BigInt}(τ_ref_hi) + Rational{BigInt}(τ_ref_lo)
    τ_end_r = Rational{BigInt}(τ_end_hi) + Rational{BigInt}(τ_end_lo)
    τ_r = τ_ref_r + E_exact_r // Rational{BigInt}(rate)
    τ_r > τ_end_r && return (false, Inf, 0.0)
    h_hi, h_lo = _rat_to_dd_exact(τ_r)
    if _dd_gt(h_hi, h_lo, τ_end_hi, τ_end_lo)
        return (true, τ_end_hi, τ_end_lo)
    elseif _dd_lt(h_hi, h_lo, τ_ref_hi, τ_ref_lo)
        return (true, τ_ref_hi, τ_ref_lo)
    end
    return (true, h_hi, h_lo)
end

# Shared compensated-time birth deadline helper with 106-bit residual & exact comparison (W07, W09, X10, X11, Y04, Y07, Z04, D02)
function _compute_birth_deadline_rel_dd(prob::MarkedPopulationProblem,
                                        rec::IndividualRecord,
                                        state::Union{Nothing, MarkedPopulationState},
                                        env,
                                        t_orig::Float64,
                                        τ_ref_hi::Float64, τ_ref_lo::Float64,
                                        T_end_hi::Float64, T_end_lo::Float64,
                                        E_hi::Float64, E_lo::Float64,
                                        bi::Float64,
                                        t_sub_bf::Union{Nothing, BigFloat} = nothing,
                                        E_exact_r::Union{Nothing, Rational{BigInt}} = nothing)::Tuple{Bool, Float64, Float64}
    if E_exact_r !== nothing && E_exact_r <= 0
        return (true, τ_ref_hi, τ_ref_lo)
    end
    (E_hi < 0.0 || (E_hi == 0.0 && E_lo <= 0.0)) && return (true, τ_ref_hi, τ_ref_lo)
    d_hi, d_lo = _dd_sub(T_end_hi, T_end_lo, τ_ref_hi, τ_ref_lo)
    # W07: Zero remaining duration can NEVER cross a positive threshold
    (d_hi < 0.0 || (d_hi == 0.0 && d_lo <= 0.0)) && return (false, Inf, 0.0)
    if prob.birth_hazard !== nothing
        if prob.birth_hazard isa ConstantHazard
            r = prob.birth_hazard.rate
            r <= 0.0 && return (false, Inf, 0.0)
            if t_sub_bf === nothing && E_exact_r !== nothing && _f64_rat_safe(r)
                return _exact_const_deadline_dd(τ_ref_hi, τ_ref_lo, T_end_hi, T_end_lo, E_exact_r, r)
            end
            _exact_rate_span_cmp(r, d_hi, d_lo, E_hi, E_lo) < 0 && return (false, Inf, 0.0)
            dt_hi, dt_lo = _dd_div_f64(E_hi, E_lo, r)
            h_hi, h_lo = _dd_add(τ_ref_hi, τ_ref_lo, dt_hi, dt_lo)
            if _dd_gt(h_hi, h_lo, T_end_hi, T_end_lo)
                return (true, T_end_hi, T_end_lo)
            elseif _dd_lt(h_hi, h_lo, τ_ref_hi, τ_ref_lo)
                return (true, τ_ref_hi, τ_ref_lo)
            end
            return (true, h_hi, h_lo)
        elseif prob.birth_hazard isa AbstractIntrinsicHazard
            # Z04 / C04: Use live env directly and pass exact rational target for stationary-root certification
            return _invert_hazard_rel_dd2(prob.birth_hazard, rec.mark, t_orig,
                                          τ_ref_hi, τ_ref_lo, T_end_hi, T_end_lo,
                                          E_hi, E_lo, env, t_sub_bf, E_exact_r)
        end
        return _invert_birth_hazard_rel_dd2(prob.birth_hazard, rec, state, t_orig,
                                            τ_ref_hi, τ_ref_lo, T_end_hi, T_end_lo,
                                            E_hi, E_lo, t_sub_bf)
    else
        bi <= 0.0 && return (false, Inf, 0.0)
        if t_sub_bf === nothing && E_exact_r !== nothing && _f64_rat_safe(bi)
            return _exact_const_deadline_dd(τ_ref_hi, τ_ref_lo, T_end_hi, T_end_lo, E_exact_r, bi)
        end
        # X10 / X11: Exact real-number comparison rate * (d_hi + d_lo) >= (E_hi + E_lo)
        _exact_rate_span_cmp(bi, d_hi, d_lo, E_hi, E_lo) < 0 && return (false, Inf, 0.0)
        dt_hi, dt_lo = _dd_div_f64(E_hi, E_lo, bi)
        h_hi, h_lo = _dd_add(τ_ref_hi, τ_ref_lo, dt_hi, dt_lo)
        if _dd_gt(h_hi, h_lo, T_end_hi, T_end_lo)
            return (true, T_end_hi, T_end_lo)
        elseif _dd_lt(h_hi, h_lo, τ_ref_hi, τ_ref_lo)
            return (true, τ_ref_hi, τ_ref_lo)
        end
        return (true, h_hi, h_lo)
    end
end

# Z01 / C02: Shared exact boundary residual reconciliation used identically by BOTH MarkedScanSolver and MarkedHeapSolver
function _advance_birth_residual_dd(prob::MarkedPopulationProblem,
                                    rec::IndividualRecord,
                                    state::Union{Nothing, MarkedPopulationState},
                                    env,
                                    t_orig::Float64,
                                    τ_ref_hi::Float64, τ_ref_lo::Float64,
                                    τ_hi::Float64, τ_lo::Float64,
                                    E_hi::Float64, E_lo::Float64,
                                    bi_old::Float64,
                                    was_due::Bool,
                                    t_sub_bf::Union{Nothing, BigFloat} = nothing,
                                    E_rat_new::Union{Nothing, Rational{BigInt}} = nothing)::Tuple{Float64, Float64}
    was_due && return (0.0, 0.0)
    if E_rat_new !== nothing && E_rat_new <= 0
        return (0.0, 0.0)
    end
    (E_hi < 0.0 || (E_hi == 0.0 && E_lo <= 0.0)) && return (0.0, 0.0)
    dt_hi, dt_lo = _dd_sub(τ_hi, τ_lo, τ_ref_hi, τ_ref_lo)
    (dt_hi < 0.0 || (dt_hi == 0.0 && dt_lo <= 0.0)) && return (E_hi, E_lo)
    if prob.birth_hazard !== nothing
        Δ_hi, Δ_lo = if prob.birth_hazard isa AbstractIntrinsicHazard
            _hazard_integral_rel_dd2(prob.birth_hazard, rec.mark, t_orig,
                                     τ_ref_hi, τ_ref_lo, τ_hi, τ_lo, env, t_sub_bf)
        else
            _birth_hazard_integral_rel_dd2(prob.birth_hazard, rec, state, t_orig,
                                           τ_ref_hi, τ_ref_lo, τ_hi, τ_lo, t_sub_bf)
        end
        r_hi, r_lo = _dd_sub(E_hi, E_lo, Δ_hi, Δ_lo)
        if r_hi < 0.0 || (r_hi == 0.0 && r_lo <= 0.0)
            E_rat_new !== nothing && return (floatmin(Float64), 0.0)
            if prob.birth_hazard isa ConstantHazard
                return _exact_rate_span_cmp(prob.birth_hazard.rate, dt_hi, dt_lo, E_hi, E_lo) >= 0 ?
                       (0.0, 0.0) : (floatmin(Float64), 0.0)
            elseif prob.birth_hazard isa QuadraticRampHazard
                hit_ex, _, _ = _invert_hazard_rel_dd2(prob.birth_hazard, rec.mark, t_orig,
                                                      τ_ref_hi, τ_ref_lo, τ_hi, τ_lo,
                                                      E_hi, E_lo, env, t_sub_bf)
                return hit_ex ? (0.0, 0.0) : (floatmin(Float64), 0.0)
            else
                return (0.0, 0.0)
            end
        end
        return (r_hi, r_lo)
    else
        bi_old <= 0.0 && return (E_hi, E_lo)
        Δ_hi, Δ_lo = _dd_mul(bi_old, 0.0, dt_hi, dt_lo)
        r_hi, r_lo = _dd_sub(E_hi, E_lo, Δ_hi, Δ_lo)
        if r_hi < 0.0 || (r_hi == 0.0 && r_lo <= 0.0)
            E_rat_new !== nothing && return (floatmin(Float64), 0.0)
            return _exact_rate_span_cmp(bi_old, dt_hi, dt_lo, E_hi, E_lo) >= 0 ?
                   (0.0, 0.0) : (floatmin(Float64), 0.0)
        end
        return (r_hi, r_lo)
    end
end

function _advance_intr_residual_dd(h, mark, env,
                                   t_orig::Float64,
                                   τ_ref_hi::Float64, τ_ref_lo::Float64,
                                   τ_hi::Float64, τ_lo::Float64,
                                   E_hi::Float64, E_lo::Float64,
                                   was_due::Bool,
                                   t_sub_bf::Union{Nothing, BigFloat} = nothing,
                                   E_rat_new::Union{Nothing, Rational{BigInt}} = nothing)::Tuple{Float64, Float64}
    was_due && return (0.0, 0.0)
    if E_rat_new !== nothing && E_rat_new <= 0
        return (0.0, 0.0)
    end
    (E_hi < 0.0 || (E_hi == 0.0 && E_lo <= 0.0)) && return (0.0, 0.0)
    dt_hi, dt_lo = _dd_sub(τ_hi, τ_lo, τ_ref_hi, τ_ref_lo)
    (dt_hi < 0.0 || (dt_hi == 0.0 && dt_lo <= 0.0)) && return (E_hi, E_lo)
    Δ_hi, Δ_lo = _hazard_integral_rel_dd2(h, mark, t_orig, τ_ref_hi, τ_ref_lo, τ_hi, τ_lo, env, t_sub_bf)
    r_hi, r_lo = _dd_sub(E_hi, E_lo, Δ_hi, Δ_lo)
    if r_hi < 0.0 || (r_hi == 0.0 && r_lo <= 0.0)
        E_rat_new !== nothing && return (floatmin(Float64), 0.0)
        if h isa ConstantHazard
            return _exact_rate_span_cmp(h.rate, dt_hi, dt_lo, E_hi, E_lo) >= 0 ?
                   (0.0, 0.0) : (floatmin(Float64), 0.0)
        elseif h isa QuadraticRampHazard
            hit_ex, _, _ = _invert_hazard_rel_dd2(h, mark, t_orig, τ_ref_hi, τ_ref_lo, τ_hi, τ_lo,
                                                  E_hi, E_lo, env, t_sub_bf)
            return hit_ex ? (0.0, 0.0) : (floatmin(Float64), 0.0)
        else
            return (0.0, 0.0)
        end
    end
    return (r_hi, r_lo)
end

# Shared compensated-time crowding helpers (106-bit TwoProd accumulation & exact exposure comparison, V08, W07-W10, X10-X11, Y04, Y07, Z04)
function _crowding_step_delta_dd(prob::MarkedPopulationProblem,
                                 state_cur::Union{Nothing, MarkedPopulationState},
                                 n_alive::Int, env,
                                 c_rate::Float64,
                                 t_orig::Float64,
                                 τa_hi::Float64, τa_lo::Float64,
                                 τb_hi::Float64, τb_lo::Float64,
                                 t_sub_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Float64, Float64}
    d_hi, d_lo = _dd_sub(τb_hi, τb_lo, τa_hi, τa_lo)
    (d_hi < 0.0 || (d_hi == 0.0 && d_lo <= 0.0)) && return (0.0, 0.0)
    if prob.crowding_integral !== nothing
        if prob.crowding_integral isa AbstractIntrinsicHazard
            return _hazard_integral_rel_dd2(prob.crowding_integral, n_alive, t_orig,
                                            τa_hi, τa_lo, τb_hi, τb_lo, env, t_sub_bf)
        end
        return _crowding_hazard_integral_rel_dd2(prob.crowding_integral, state_cur, t_orig,
                                                 τa_hi, τa_lo, τb_hi, τb_lo, t_sub_bf)
    else
        c_rate == 0.0 && return (0.0, 0.0)
        p_hi, p_lo = _dd_mul(c_rate, 0.0, d_hi, d_lo)
        if isfinite(p_hi) && (p_hi != 0.0 || c_rate == 0.0)
            return (p_hi, p_lo)
        end
        return (_ef_to_f64(_ef_mul(_ef(c_rate), _ef_add(_ef(d_hi), _ef(d_lo)))), 0.0)
    end
end

function _crowding_candidate_rel_dd(prob::MarkedPopulationProblem,
                                    state_cur::Union{Nothing, MarkedPopulationState},
                                    n_alive::Int, env,
                                    c_rate::Float64,
                                    t_orig::Float64,
                                    τ_base_hi::Float64, τ_base_lo::Float64,
                                    τh_hi::Float64, τh_lo::Float64,
                                    C_rel_hi::Float64, C_rel_lo::Float64,
                                    Tc_hi::Float64, Tc_lo::Float64,
                                    t_sub_bf::Union{Nothing, BigFloat} = nothing,
                                    rc_exact_r::Union{Nothing, Rational{BigInt}} = nothing)::Tuple{Bool, Float64, Float64}
    if rc_exact_r !== nothing && rc_exact_r <= 0
        return (true, τ_base_hi, τ_base_lo)
    end
    r_hi, r_lo = _dd_sub(Tc_hi, Tc_lo, C_rel_hi, C_rel_lo)
    # Already-exhausted crowding threshold fires immediately even if rate dropped to 0 (V09)
    (r_hi < 0.0 || (r_hi == 0.0 && r_lo <= 0.0)) && return (true, τ_base_hi, τ_base_lo)
    d_hi, d_lo = _dd_sub(τh_hi, τh_lo, τ_base_hi, τ_base_lo)
    # W07: Zero remaining duration cannot cross a positive crowding threshold
    (d_hi < 0.0 || (d_hi == 0.0 && d_lo <= 0.0)) && return (false, Inf, 0.0)
    if prob.crowding_integral !== nothing
        if prob.crowding_integral isa AbstractIntrinsicHazard
            return _invert_hazard_rel_dd2(prob.crowding_integral, n_alive, t_orig,
                                          τ_base_hi, τ_base_lo, τh_hi, τh_lo,
                                          r_hi, r_lo, env, t_sub_bf, rc_exact_r)
        end
        return _invert_crowding_hazard_rel_dd2(prob.crowding_integral, state_cur, t_orig,
                                               τ_base_hi, τ_base_lo, τh_hi, τh_lo,
                                               r_hi, r_lo, t_sub_bf)
    else
        c_rate <= 0.0 && return (false, Inf, 0.0)
        _exact_rate_span_cmp(c_rate, d_hi, d_lo, r_hi, r_lo) < 0 && return (false, Inf, 0.0)
        dt_hi, dt_lo = _dd_div_f64(r_hi, r_lo, c_rate)
        h_hi, h_lo = _dd_add(τ_base_hi, τ_base_lo, dt_hi, dt_lo)
        if _dd_gt(h_hi, h_lo, τh_hi, τh_lo)
            return (true, τh_hi, τh_lo)
        elseif _dd_lt(h_hi, h_lo, τ_base_hi, τ_base_lo)
            return (true, τ_base_hi, τ_base_lo)
        end
        return (true, h_hi, h_lo)
    end
end

@noinline function _t_abs_from_dd_bf(t0::Float64, t1::Float64, τ_hi::Float64, τ_lo::Float64, t_sub_bf::BigFloat)::Float64
    prec = max(256, precision(t_sub_bf) + 64)
    val = setprecision(BigFloat, prec) do
        Float64(t_sub_bf + BigFloat(τ_hi) + BigFloat(τ_lo))
    end
    return clamp(_canon_time(val), min(t0, t1), max(t0, t1))
end

@inline function _t_abs_from_dd(t0::Float64, t_orig::Float64, t1::Float64,
                                T_end_hi::Float64, T_end_lo::Float64,
                                τ_hi::Float64, τ_lo::Float64,
                                t_sub_bf::Union{Nothing, BigFloat} = nothing)::Float64
    _dd_cmp(τ_hi, τ_lo, T_end_hi, T_end_lo) >= 0 && return t1
    if t_sub_bf === nothing
        _dd_le(τ_hi, τ_lo, 0.0, 0.0) && return t_orig
        s_hi, s_lo = _dd_add(t_orig, 0.0, τ_hi, τ_lo)
        return clamp(_canon_time(s_hi + s_lo), min(t0, t1), max(t0, t1))
    else
        return _t_abs_from_dd_bf(t0, t1, τ_hi, τ_lo, t_sub_bf)
    end
end

@inline function _should_rebase_epoch(t_new::Float64, t_orig::Float64, t1::Float64,
                                      τ_hi::Float64, τ_lo::Float64, n_alive::Int,
                                      t_sub_bf::Union{Nothing, BigFloat} = nothing)::Bool
    t_sub_bf !== nothing && return true
    t_new == t_orig && return false
    n_alive == 0 && return true
    τ_lo != 0.0 && return true
    abs(t_new) < 0.5 * abs(τ_hi) && return true
    rem_span = abs(t1 - t_new)
    return abs(τ_hi) > 1e6 * max(rem_span, 1e-300)
end

@inline function _can_short_circuit_extinction(prob::MarkedPopulationProblem)::Bool
    return prob.crowding_integral === nothing &&
           (prob.crowding_rate isa ZeroCrowdingRate || prob.crowding_rate isa LinearCrowdingRate)
end

# W09 / X11 / Y07: Built-in constant birth clocks never change; AbstractIntrinsicHazard birth clocks are invariant across user knots
@inline function _birth_is_constant_builtin(prob::MarkedPopulationProblem)::Bool
    return (prob.birth_hazard === nothing && prob.birth_rate isa ConstantBirthRate) ||
           (prob.birth_hazard isa ConstantHazard)
end

@inline function _birth_is_knot_invariant(prob::MarkedPopulationProblem)::Bool
    return _birth_is_constant_builtin(prob) || _supports_rel_dd(prob.birth_hazard)
end

@inline function _crowding_is_knot_invariant(prob::MarkedPopulationProblem)::Bool
    return _supports_rel_dd(prob.crowding_integral) ||
           (prob.crowding_integral === nothing &&
            (prob.crowding_rate isa ZeroCrowdingRate || prob.crowding_rate isa LinearCrowdingRate))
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

# B03 / D01: Exact Rational{BigInt} helpers for crowding/birth/intrinsic boundary exposure & residuals (4096-bit denominator supports ordinary cubic quadratic segments)
@inline function _rat_size_ok(r::Rational{BigInt})::Bool
    return ndigits(denominator(r); base = 2) <= 4096 && ndigits(numerator(r); base = 2) <= 8192
end

@inline function _f64_rat_safe(x::Float64)::Bool
    return x == 0.0 || (isfinite(x) && 1e-15 <= abs(x) <= 1e12)
end

@noinline function _crowding_delta_rat(prob::MarkedPopulationProblem,
                                       n_al::Int, env_c, c_r::Float64,
                                       t_orig::Float64,
                                       τa_hi::Float64, τa_lo::Float64,
                                       τb_hi::Float64, τb_lo::Float64)::Union{Nothing, Rational{BigInt}}
    _dd_le(τb_hi, τb_lo, τa_hi, τa_lo) && return Rational{BigInt}(0)
    if prob.crowding_integral === nothing
        (c_r == 0.0) && return Rational{BigInt}(0)
        (_f64_rat_safe(c_r) && _f64_rat_safe(t_orig) && _f64_rat_safe(τa_hi) && _f64_rat_safe(τb_hi)) || return nothing
        dt_r = (Rational{BigInt}(τb_hi) + Rational{BigInt}(τb_lo)) - (Rational{BigInt}(τa_hi) + Rational{BigInt}(τa_lo))
        dt_r <= 0 && return Rational{BigInt}(0)
        res = Rational{BigInt}(c_r) * dt_r
        return _rat_size_ok(res) ? res : nothing
    elseif prob.crowding_integral isa ConstantHazard
        r = prob.crowding_integral.rate
        (r == 0.0) && return Rational{BigInt}(0)
        (_f64_rat_safe(r) && _f64_rat_safe(t_orig) && _f64_rat_safe(τa_hi) && _f64_rat_safe(τb_hi)) || return nothing
        dt_r = (Rational{BigInt}(τb_hi) + Rational{BigInt}(τb_lo)) - (Rational{BigInt}(τa_hi) + Rational{BigInt}(τa_lo))
        dt_r <= 0 && return Rational{BigInt}(0)
        res = Rational{BigInt}(r) * dt_r
        return _rat_size_ok(res) ? res : nothing
    elseif prob.crowding_integral isa QuadraticRampHazard
        (_f64_rat_safe(t_orig) && _f64_rat_safe(τa_hi) && _f64_rat_safe(τb_hi)) || return nothing
        t0_r = Rational{BigInt}(_canon_time(t_orig))
        τa_r = Rational{BigInt}(τa_hi) + Rational{BigInt}(τa_lo)
        τb_r = Rational{BigInt}(τb_hi) + Rational{BigInt}(τb_lo)
        τb_r <= τa_r && return Rational{BigInt}(0)
        bf, rf, wf, opt = _resolve_quad_params(prob.crowding_integral, env_c)
        z = _safe_quad_trait(prob.crowding_integral.trait_of, n_al)
        res = _quad_integral_exact_rat(opt, z, bf, rf, wf, t0_r + τa_r, t0_r + τb_r)
        return _rat_size_ok(res) ? res : nothing
    else
        return nothing
    end
end

@noinline function _advance_birth_residual_rat(prob::MarkedPopulationProblem,
                                             mark, env, t_orig::Float64,
                                             τa_hi::Float64, τa_lo::Float64,
                                             τb_hi::Float64, τb_lo::Float64,
                                             E_hi::Float64, E_lo::Float64,
                                             E_rat::Union{Nothing, Rational{BigInt}},
                                             bi_old::Float64,
                                             was_due::Bool)::Union{Nothing, Rational{BigInt}}
    was_due && return Rational{BigInt}(0)
    (_f64_rat_safe(E_hi) && _f64_rat_safe(t_orig) && _f64_rat_safe(τa_hi) && _f64_rat_safe(τb_hi)) || return nothing
    E_cur = E_rat === nothing ? (Rational{BigInt}(E_hi) + Rational{BigInt}(E_lo)) : E_rat
    E_cur <= 0 && return Rational{BigInt}(0)
    _dd_le(τb_hi, τb_lo, τa_hi, τa_lo) && return (_rat_size_ok(E_cur) ? E_cur : nothing)
    t0_r = Rational{BigInt}(_canon_time(t_orig))
    τa_r = Rational{BigInt}(τa_hi) + Rational{BigInt}(τa_lo)
    τb_r = Rational{BigInt}(τb_hi) + Rational{BigInt}(τb_lo)
    dt_r = τb_r - τa_r
    dt_r <= 0 && return (_rat_size_ok(E_cur) ? E_cur : nothing)
    Δ_r = if prob.birth_hazard === nothing
        if bi_old <= 0.0
            Rational{BigInt}(0)
        elseif _f64_rat_safe(bi_old)
            Rational{BigInt}(bi_old) * dt_r
        else
            return nothing
        end
    elseif prob.birth_hazard isa ConstantHazard
        r = prob.birth_hazard.rate
        if r <= 0.0
            Rational{BigInt}(0)
        elseif _f64_rat_safe(r)
            Rational{BigInt}(r) * dt_r
        else
            return nothing
        end
    elseif prob.birth_hazard isa QuadraticRampHazard
        bf, rf, wf, opt = _resolve_quad_params(prob.birth_hazard, env)
        z = _safe_quad_trait(prob.birth_hazard.trait_of, mark)
        _quad_integral_exact_rat(opt, z, bf, rf, wf, t0_r + τa_r, t0_r + τb_r)
    else
        return nothing
    end
    rem_r = E_cur - Δ_r
    rem_r <= 0 && return Rational{BigInt}(0)
    return _rat_size_ok(rem_r) ? rem_r : nothing
end

@noinline function _advance_intr_residual_rat(h, mark, env, t_orig::Float64,
                                            τa_hi::Float64, τa_lo::Float64,
                                            τb_hi::Float64, τb_lo::Float64,
                                            E_hi::Float64, E_lo::Float64,
                                            E_rat::Union{Nothing, Rational{BigInt}},
                                            was_due::Bool)::Union{Nothing, Rational{BigInt}}
    was_due && return Rational{BigInt}(0)
    (_f64_rat_safe(E_hi) && _f64_rat_safe(t_orig) && _f64_rat_safe(τa_hi) && _f64_rat_safe(τb_hi)) || return nothing
    E_cur = E_rat === nothing ? (Rational{BigInt}(E_hi) + Rational{BigInt}(E_lo)) : E_rat
    E_cur <= 0 && return Rational{BigInt}(0)
    _dd_le(τb_hi, τb_lo, τa_hi, τa_lo) && return (_rat_size_ok(E_cur) ? E_cur : nothing)
    t0_r = Rational{BigInt}(_canon_time(t_orig))
    τa_r = Rational{BigInt}(τa_hi) + Rational{BigInt}(τa_lo)
    τb_r = Rational{BigInt}(τb_hi) + Rational{BigInt}(τb_lo)
    dt_r = τb_r - τa_r
    dt_r <= 0 && return (_rat_size_ok(E_cur) ? E_cur : nothing)
    Δ_r = if h isa ConstantHazard
        r = h.rate
        if r <= 0.0
            Rational{BigInt}(0)
        elseif _f64_rat_safe(r)
            Rational{BigInt}(r) * dt_r
        else
            return nothing
        end
    elseif h isa QuadraticRampHazard
        bf, rf, wf, opt = _resolve_quad_params(h, env)
        z = _safe_quad_trait(h.trait_of, mark)
        _quad_integral_exact_rat(opt, z, bf, rf, wf, t0_r + τa_r, t0_r + τb_r)
    else
        return nothing
    end
    rem_r = E_cur - Δ_r
    rem_r <= 0 && return Rational{BigInt}(0)
    return _rat_size_ok(rem_r) ? rem_r : nothing
end

# A01 / A02 / B03 / B04: Exact mathematical tie certification for competing clocks within ~1e-24 (zero overhead outside exact/near ties)
struct _ExactClockSpec
    kind::Symbol  # :const, :quad, :other
    τ_rat::Rational{BigInt}
    t0_rat::Rational{BigInt}
    τa_rat::Rational{BigInt}
    E_rat::Rational{BigInt}
    opt::Union{Nothing, PiecewiseLinearOptimum}
    z::Float64
    bf::Float64
    rf::Float64
    wf::Float64
    hi::Float64
    lo::Float64
end

@inline function _rat_to_dd(r::Rational{BigInt})::Tuple{Float64, Float64}
    r == 0 && return (0.0, 0.0)
    return setprecision(BigFloat, 256) do
        v = BigFloat(r)
        hi = Float64(v)
        lo = Float64(v - BigFloat(hi))
        _dd_twosum(hi, lo)
    end
end

@noinline function _make_exact_clock_spec(prob::MarkedPopulationProblem,
                                          rank::Int, sl::Int,
                                          mark, n_alive::Int, env,
                                          t_orig::Float64,
                                          τa_hi::Float64, τa_lo::Float64,
                                          E_hi::Float64, E_lo::Float64,
                                          rate_f::Float64,
                                          c_hi::Float64, c_lo::Float64,
                                          E_exact_r::Union{Nothing, Rational{BigInt}} = nothing)::_ExactClockSpec
    t0_r = Rational{BigInt}(_canon_time(t_orig))
    τa_r = Rational{BigInt}(τa_hi) + Rational{BigInt}(τa_lo)
    E_r = E_exact_r === nothing ? (Rational{BigInt}(E_hi) + Rational{BigInt}(E_lo)) : E_exact_r
    zero_r = Rational{BigInt}(0)
    if E_r <= zero_r
        return _ExactClockSpec(:const, τa_r, t0_r, τa_r, zero_r, nothing, 0.0, 0.0, 0.0, 1.0, c_hi, c_lo)
    end
    h = if rank == 1
        prob.intrinsic_hazard
    elseif rank == 2
        prob.crowding_integral
    else
        prob.birth_hazard
    end
    if h === nothing
        if rate_f > 0.0 && isfinite(rate_f)
            τ_r = τa_r + E_r // Rational{BigInt}(rate_f)
            return _ExactClockSpec(:const, τ_r, t0_r, τa_r, E_r, nothing, 0.0, 0.0, 0.0, 1.0, c_hi, c_lo)
        end
        return _ExactClockSpec(:other, zero_r, t0_r, τa_r, E_r, nothing, 0.0, 0.0, 0.0, 1.0, c_hi, c_lo)
    elseif h isa ConstantHazard
        if h.rate > 0.0 && isfinite(h.rate)
            τ_r = τa_r + E_r // Rational{BigInt}(h.rate)
            return _ExactClockSpec(:const, τ_r, t0_r, τa_r, E_r, nothing, 0.0, 0.0, 0.0, 1.0, c_hi, c_lo)
        end
        return _ExactClockSpec(:other, zero_r, t0_r, τa_r, E_r, nothing, 0.0, 0.0, 0.0, 1.0, c_hi, c_lo)
    elseif h isa QuadraticRampHazard
        bf, rf, wf, opt = _resolve_quad_params(h, env)
        z = _safe_quad_trait(h.trait_of, rank == 2 ? n_alive : mark)
        # B04: Constant-rate QuadraticRampHazard segment OR stationary inflection root -> exact :const Rational{BigInt} root!
        ta_r = t0_r + τa_r
        tc_r = t0_r + Rational{BigInt}(c_hi) + Rational{BigInt}(c_lo)
        ks = opt.knots
        nk = length(ks)
        find_seg = tr -> tr < Rational{BigInt}(ks[1]) ? 0 : (tr >= Rational{BigInt}(ks[nk]) ? nk : begin
            lo_s = 1; hi_s = nk
            while lo_s + 1 < hi_s
                mid_s = (lo_s + hi_s) >>> 1
                if tr >= Rational{BigInt}(ks[mid_s])
                    lo_s = mid_s
                else
                    hi_s = mid_s
                end
            end
            lo_s
        end)
        seg = find_seg(ta_r)
        seg_end_r = seg < nk ? Rational{BigInt}(ks[seg + 1]) : nothing
        if seg_end_r === nothing || tc_r <= seg_end_r
            v_r = if seg <= 0
                Rational{BigInt}(opt.left_slope)
            elseif seg >= nk
                Rational{BigInt}(opt.right_slope)
            else
                es = opt.exact_slopes[seg]
                es !== nothing ? Rational{BigInt}(es) :
                    ((Rational{BigInt}(opt.values[seg + 1]) + Rational{BigInt}(opt.value_lo[seg + 1])) -
                     (Rational{BigInt}(opt.values[seg]) + Rational{BigInt}(opt.value_lo[seg]))) //
                    (Rational{BigInt}(ks[seg + 1]) - Rational{BigInt}(ks[seg]))
            end
            if v_r == 0
                val_r = seg <= 0 ? (Rational{BigInt}(opt.values[1]) + Rational{BigInt}(opt.value_lo[1])) :
                        (seg >= nk ? (Rational{BigInt}(opt.values[nk]) + Rational{BigInt}(opt.value_lo[nk])) :
                         (Rational{BigInt}(opt.values[seg]) + Rational{BigInt}(opt.value_lo[seg])))
                x_r = Rational{BigInt}(z) - val_r
                rate_r = (Rational{BigInt}(bf) - Rational{BigInt}(rf)) + (x_r * x_r) // (2 * Rational{BigInt}(wf))
                if rate_r > 0
                    τ_r = τa_r + E_r // rate_r
                    return _ExactClockSpec(:const, τ_r, t0_r, τa_r, E_r, nothing, 0.0, 0.0, 0.0, 1.0, c_hi, c_lo)
                end
            end
        end
        if bf == rf
            # B04: Stationary inflection root on the crossing segment (even after earlier segments) -> exact :const Rational{BigInt} root!
            seg_c = find_seg(tc_r)
            seg_c_end_r = seg_c < nk ? Rational{BigInt}(ks[seg_c + 1]) : nothing
            t_stat_r = _quad_seg_stationary_rat(opt, seg_c, z)
            if t_stat_r !== nothing && t_stat_r > ta_r && (seg_c_end_r === nothing || t_stat_r <= seg_c_end_r)
                if _quad_integral_exact_rat(opt, z, bf, rf, wf, ta_r, t_stat_r) == E_r
                    return _ExactClockSpec(:const, t_stat_r - t0_r, t0_r, τa_r, E_r, nothing, 0.0, 0.0, 0.0, 1.0, c_hi, c_lo)
                end
            end
        end
        return _ExactClockSpec(:quad, zero_r, t0_r, τa_r, E_r, opt, z, bf, rf, wf, c_hi, c_lo)
    else
        return _ExactClockSpec(:other, zero_r, t0_r, τa_r, E_r, nothing, 0.0, 0.0, 0.0, 1.0, c_hi, c_lo)
    end
end

@noinline function _quad_root_bf512(s::_ExactClockSpec)::BigFloat
    return setprecision(BigFloat, 512) do
        opt = s.opt::PiecewiseLinearOptimum
        t0_bf = BigFloat(s.t0_rat)
        ta_bf = t0_bf + BigFloat(s.τa_rat)
        # Bracket cleanly around (s.hi + s.lo)
        t_est = t0_bf + BigFloat(s.hi) + BigFloat(s.lo)
        z_bf = BigFloat(s.z)
        a_bf = BigFloat(s.bf) - BigFloat(s.rf)
        w_bf = BigFloat(s.wf)
        target_bf = BigFloat(s.E_rat)
        rad = ldexp(max(BigFloat(1), abs(t_est - ta_bf)), -60)
        lo_t = max(ta_bf, t_est - rad)
        hi_t = max(lo_t, t_est + rad)
        while _quad_ramp_interval_bf(opt, z_bf, a_bf, w_bf, ta_bf, hi_t) < target_bf
            hi_t += rad
            rad *= 2
        end
        while lo_t > ta_bf && _quad_ramp_interval_bf(opt, z_bf, a_bf, w_bf, ta_bf, lo_t) >= target_bf
            lo_t = max(ta_bf, lo_t - rad)
            rad *= 2
        end
        for _ in 1:460
            mid_t = (lo_t + hi_t) / 2
            if _quad_ramp_interval_bf(opt, z_bf, a_bf, w_bf, ta_bf, mid_t) >= target_bf
                hi_t = mid_t
            else
                lo_t = mid_t
            end
            (hi_t - lo_t <= ldexp(max(BigFloat(1), abs(hi_t - t0_bf)), -450)) && break
        end
        return hi_t - t0_bf
    end
end

@noinline function _exact_clock_cmp(a::_ExactClockSpec, b::_ExactClockSpec)::Int
    if a.kind === :const && b.kind === :const
        return cmp(a.τ_rat, b.τ_rat)
    elseif a.kind === :const && b.kind === :quad
        a.τ_rat < b.τa_rat && return -1
        H_b = _quad_integral_exact_rat(b.opt::PiecewiseLinearOptimum, b.z, b.bf, b.rf, b.wf,
                                       b.t0_rat + b.τa_rat, b.t0_rat + a.τ_rat)
        H_b > b.E_rat && return 1
        H_b == b.E_rat && return 0
        return -1
    elseif a.kind === :quad && b.kind === :const
        return -_exact_clock_cmp(b, a)
    elseif a.kind === :quad && b.kind === :quad
        τa_bf = _quad_root_bf512(a)
        τb_bf = _quad_root_bf512(b)
        tol = ldexp(max(BigFloat(1), abs(τa_bf), abs(τb_bf)), -400)
        abs(τa_bf - τb_bf) <= tol && return 0
        return τa_bf < τb_bf ? -1 : 1
    else
        return _dd_cmp(a.hi, a.lo, b.hi, b.lo)
    end
end

@noinline function _exact_clock_cmp_boundary(sp::_ExactClockSpec, τ_bnd_hi::Float64, τ_bnd_lo::Float64)::Int
    τ_bnd_r = Rational{BigInt}(τ_bnd_hi) + Rational{BigInt}(τ_bnd_lo)
    bnd = _ExactClockSpec(:const, τ_bnd_r, sp.t0_rat, τ_bnd_r, Rational{BigInt}(0),
                          nothing, 0.0, 0.0, 0.0, 1.0, τ_bnd_hi, τ_bnd_lo)
    return _exact_clock_cmp(sp, bnd)
end

@noinline function _exact_clock_hits_horizon(prob::MarkedPopulationProblem,
                                             rank::Int, sl::Int,
                                             mark, n_alive::Int, env,
                                             t_orig::Float64,
                                             τa_hi::Float64, τa_lo::Float64,
                                             E_hi::Float64, E_lo::Float64,
                                             rate_f::Float64,
                                             τh_hi::Float64, τh_lo::Float64,
                                             E_exact_r::Union{Nothing, Rational{BigInt}})::Bool
    E_exact_r === nothing && return false
    sp = _make_exact_clock_spec(prob, rank, sl, mark, n_alive, env, t_orig,
                                τa_hi, τa_lo, E_hi, E_lo, rate_f, τh_hi, τh_lo, E_exact_r)
    sp.kind === :other && return false
    return _exact_clock_cmp_boundary(sp, τh_hi, τh_lo) <= 0
end

@noinline function _check_intr_horizon_hit(prob::MarkedPopulationProblem, sl::Int, mark, n_alive::Int, env,
                                           t_orig::Float64, τa_hi::Float64, τa_lo::Float64,
                                           E_hi::Float64, E_lo::Float64, E_r::Rational{BigInt},
                                           is_sep::Bool, dl_hit::Bool, dl_hi::Float64,
                                           τh_hi::Float64, τh_lo::Float64)::Bool
    near_h = (is_sep && dl_hit && (dl_hi - τh_hi) <= 1e-12 * max(1.0, abs(τh_hi))) ||
             ((!is_sep || !dl_hit) && begin
                 Δ_est = _hazard_integral_rel_dd2(prob.intrinsic_hazard, mark, t_orig, τa_hi, τa_lo, τh_hi, τh_lo, env, nothing)[1]
                 abs(E_hi - Δ_est) <= 1e-12 * max(1.0, abs(E_hi))
             end)
    near_h || return false
    return _exact_clock_hits_horizon(prob, 1, sl, mark, n_alive, env, t_orig, τa_hi, τa_lo, E_hi, E_lo, 0.0, τh_hi, τh_lo, E_r)
end

@noinline function _check_birth_horizon_hit(prob::MarkedPopulationProblem, sl::Int, mark, n_alive::Int, env,
                                            t_orig::Float64, τa_hi::Float64, τa_lo::Float64,
                                            E_hi::Float64, E_lo::Float64, E_r::Rational{BigInt},
                                            bi::Float64, is_sep::Bool, dl_hit::Bool, dl_hi::Float64,
                                            τh_hi::Float64, τh_lo::Float64)::Bool
    near_h = (is_sep && dl_hit && (dl_hi - τh_hi) <= 1e-12 * max(1.0, abs(τh_hi))) ||
             ((!is_sep || !dl_hit) && begin
                 Δ_est = if prob.birth_hazard === nothing
                     bi * (τh_hi - τa_hi)
                 elseif prob.birth_hazard isa ConstantHazard
                     prob.birth_hazard.rate * (τh_hi - τa_hi)
                 elseif prob.birth_hazard isa QuadraticRampHazard
                     _hazard_integral_rel_dd2(prob.birth_hazard, mark, t_orig, τa_hi, τa_lo, τh_hi, τh_lo, env, nothing)[1]
                 else
                     -Inf
                 end
                 abs(E_hi - Δ_est) <= 1e-12 * max(1.0, abs(E_hi))
             end)
    near_h || return false
    return _exact_clock_hits_horizon(prob, 3, sl, mark, n_alive, env, t_orig, τa_hi, τa_lo, E_hi, E_lo, bi, τh_hi, τh_lo, E_r)
end

@noinline function _check_crowd_horizon_hit(prob::MarkedPopulationProblem, sl::Int, mark, n_alive::Int, env,
                                            c_rate::Float64, t_orig::Float64,
                                            τc_base_hi::Float64, τc_base_lo::Float64,
                                            C_rel_hi::Float64, C_rel_lo::Float64, C_rel_r::Rational{BigInt},
                                            Tc_hi::Float64, Tc_lo::Float64, Tc_r::Union{Nothing, Rational{BigInt}},
                                            τh_hi::Float64, τh_lo::Float64)::Bool
    rc_hi, rc_lo = _dd_sub(Tc_hi, Tc_lo, C_rel_hi, C_rel_lo)
    Δ_est = if prob.crowding_integral === nothing
        c_rate * (τh_hi - τc_base_hi)
    elseif prob.crowding_integral isa ConstantHazard
        prob.crowding_integral.rate * (τh_hi - τc_base_hi)
    else
        _crowding_step_delta_dd(prob, nothing, n_alive, env, c_rate, t_orig, τc_base_hi, τc_base_lo, τh_hi, τh_lo, nothing)[1]
    end
    abs(rc_hi - Δ_est) <= 1e-12 * max(1.0, abs(rc_hi)) || return false
    tc_ex = Tc_r === nothing ? (Rational{BigInt}(Tc_hi) + Rational{BigInt}(Tc_lo)) : Tc_r
    return _exact_clock_hits_horizon(prob, 2, sl, mark, n_alive, env, t_orig,
                                     τc_base_hi, τc_base_lo, rc_hi, rc_lo, c_rate, τh_hi, τh_lo, tc_ex - C_rel_r)
end

# C01 / C02 / C03 / C04: Unified certified deadline & crowding-candidate helpers shared across Scan, Heap, knots, actions, and batch collection
@noinline function _is_crowd_rat_exhausted(C_rel_hi::Float64, C_rel_lo::Float64,
                                           C_rel_rat::Union{Nothing, Rational{BigInt}},
                                           Tc_hi::Float64, Tc_lo::Float64,
                                           Tc_rat::Union{Nothing, Rational{BigInt}})::Bool
    C_rel_rat === nothing && return false
    (Tc_rat === nothing && C_rel_rat == 0) && return false
    r_hi, _ = _dd_sub(Tc_hi, Tc_lo, C_rel_hi, C_rel_lo)
    r_hi <= 1e-12 * max(1.0, abs(Tc_hi)) || return false
    tc_ex = Tc_rat === nothing ? (Rational{BigInt}(Tc_hi) + Rational{BigInt}(Tc_lo)) : Tc_rat
    return tc_ex <= C_rel_rat
end

@inline function _compute_birth_deadline_certified(prob::MarkedPopulationProblem, sl::Int,
                                                 rec::IndividualRecord, state::Union{Nothing, MarkedPopulationState},
                                                 n_alive::Int, env, t_orig::Float64,
                                                 τ_ref_hi::Float64, τ_ref_lo::Float64,
                                                 τh_hi::Float64, τh_lo::Float64,
                                                 E_hi::Float64, E_lo::Float64,
                                                 E_r::Union{Nothing, Rational{BigInt}},
                                                 bi::Float64,
                                                 t_sub_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Bool, Float64, Float64}
    hb, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, rec, state, env, t_orig,
                                                        τ_ref_hi, τ_ref_lo, τh_hi, τh_lo,
                                                        E_hi, E_lo, bi, t_sub_bf, E_r)
    if !hb && t_sub_bf === nothing && E_r !== nothing && _dd_lt(τ_ref_hi, τ_ref_lo, τh_hi, τh_lo)
        if _check_birth_horizon_hit(prob, sl, rec.mark, n_alive, env, t_orig,
                                    τ_ref_hi, τ_ref_lo, E_hi, E_lo, E_r, bi, false, false, Inf, τh_hi, τh_lo)
            return (true, τh_hi, τh_lo)
        end
    end
    return (hb, tdb_hi, tdb_lo)
end

@inline function _compute_intr_deadline_certified(prob::MarkedPopulationProblem, sl::Int,
                                                mark, n_alive::Int, env, t_orig::Float64,
                                                τ_ref_hi::Float64, τ_ref_lo::Float64,
                                                τh_hi::Float64, τh_lo::Float64,
                                                E_hi::Float64, E_lo::Float64,
                                                E_r::Union{Nothing, Rational{BigInt}},
                                                t_sub_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Bool, Float64, Float64}
    hi, tdi_hi, tdi_lo = _invert_hazard_rel_dd2(prob.intrinsic_hazard, mark, t_orig,
                                                τ_ref_hi, τ_ref_lo, τh_hi, τh_lo,
                                                E_hi, E_lo, env, t_sub_bf, E_r)
    if !hi && t_sub_bf === nothing && E_r !== nothing && _dd_lt(τ_ref_hi, τ_ref_lo, τh_hi, τh_lo)
        if _check_intr_horizon_hit(prob, sl, mark, n_alive, env, t_orig,
                                   τ_ref_hi, τ_ref_lo, E_hi, E_lo, E_r, false, false, Inf, τh_hi, τh_lo)
            return (true, τh_hi, τh_lo)
        end
    end
    return (hi, tdi_hi, tdi_lo)
end

@noinline function _exact_crowd_const_deadline_dd(τ_base_hi::Float64, τ_base_lo::Float64,
                                                  τh_hi::Float64, τh_lo::Float64,
                                                  C_rel_rat::Rational{BigInt},
                                                  Tc_hi::Float64, Tc_lo::Float64,
                                                  Tc_rat::Union{Nothing, Rational{BigInt}},
                                                  rate_c::Float64)::Tuple{Bool, Float64, Float64}
    tc_ex = Tc_rat === nothing ? (Rational{BigInt}(Tc_hi) + Rational{BigInt}(Tc_lo)) : Tc_rat
    rc_ex = tc_ex - C_rel_rat
    rc_ex <= 0 && return (true, τ_base_hi, τ_base_lo)
    return _exact_const_deadline_dd(τ_base_hi, τ_base_lo, τh_hi, τh_lo, rc_ex, rate_c)
end

@inline function _crowding_candidate_certified_rel_dd(prob::MarkedPopulationProblem,
                                                      state_cur::Union{Nothing, MarkedPopulationState},
                                                      sl::Int, mark, n_alive::Int, env,
                                                      c_rate::Float64, t_orig::Float64,
                                                      τ_base_hi::Float64, τ_base_lo::Float64,
                                                      τ_cur_hi::Float64, τ_cur_lo::Float64,
                                                      τh_hi::Float64, τh_lo::Float64,
                                                      C_rel_hi::Float64, C_rel_lo::Float64,
                                                      C_rel_rat::Union{Nothing, Rational{BigInt}},
                                                      Tc_hi::Float64, Tc_lo::Float64,
                                                      Tc_rat::Union{Nothing, Rational{BigInt}},
                                                      t_sub_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Bool, Float64, Float64}
    has_rat = (t_sub_bf === nothing && C_rel_rat !== nothing && (Tc_rat !== nothing || C_rel_rat != 0))
    if has_rat && _is_crowd_rat_exhausted(C_rel_hi, C_rel_lo, C_rel_rat, Tc_hi, Tc_lo, Tc_rat)
        return (true, τ_base_hi, τ_base_lo)
    end
    rc_inv_r = if has_rat && prob.crowding_integral isa QuadraticRampHazard
        tc_ex = Tc_rat === nothing ? (Rational{BigInt}(Tc_hi) + Rational{BigInt}(Tc_lo)) : Tc_rat
        tc_ex - (C_rel_rat::Rational{BigInt})
    else
        nothing
    end
    hit_c, dc_hi, dc_lo = _crowding_candidate_rel_dd(
        prob, state_cur, n_alive, env, c_rate, t_orig, τ_base_hi, τ_base_lo, τh_hi, τh_lo,
        C_rel_hi, C_rel_lo, Tc_hi, Tc_lo, t_sub_bf, rc_inv_r
    )
    if has_rat && (prob.crowding_integral === nothing || _supports_rel_dd(prob.crowding_integral))
        if hit_c && (prob.crowding_integral === nothing || prob.crowding_integral isa ConstantHazard)
            rate_c = prob.crowding_integral === nothing ? c_rate : prob.crowding_integral.rate
            if rate_c > 0.0 && _f64_rat_safe(rate_c)
                # D02: Reconcile successful scalar crowding deadlines near any Float64 boundary (e.g. saveat/knot/horizon) via exact rational root
                s_hi, s_lo = _dd_add(t_orig, 0.0, dc_hi, dc_lo)
                if abs(dc_lo) <= 1e-24 * max(1.0, abs(dc_hi)) || abs(s_lo) <= 1e-24 * max(1.0, abs(s_hi))
                    hit_c, dc_hi, dc_lo = _exact_crowd_const_deadline_dd(
                        τ_base_hi, τ_base_lo, τh_hi, τh_lo, C_rel_rat::Rational{BigInt},
                        Tc_hi, Tc_lo, Tc_rat, rate_c
                    )
                end
            end
        end
        if !hit_c && _dd_lt(τ_base_hi, τ_base_lo, τh_hi, τh_lo)
            if _check_crowd_horizon_hit(prob, sl, mark, n_alive, env, c_rate, t_orig,
                                        τ_base_hi, τ_base_lo, C_rel_hi, C_rel_lo, C_rel_rat::Rational{BigInt},
                                        Tc_hi, Tc_lo, Tc_rat, τh_hi, τh_lo)
                hit_c = true; dc_hi = τh_hi; dc_lo = τh_lo
            end
        elseif hit_c && _dd_lt(τ_base_hi, τ_base_lo, τ_cur_hi, τ_cur_lo) &&
               _dd_gt(dc_hi, dc_lo, τ_cur_hi, τ_cur_lo) &&
               (dc_hi - τ_cur_hi) <= 1e-12 * max(1.0, abs(τ_cur_hi))
            if _check_crowd_horizon_hit(prob, sl, mark, n_alive, env, c_rate, t_orig,
                                        τ_base_hi, τ_base_lo, C_rel_hi, C_rel_lo, C_rel_rat::Rational{BigInt},
                                        Tc_hi, Tc_lo, Tc_rat, τ_cur_hi, τ_cur_lo)
                dc_hi = τ_cur_hi; dc_lo = τ_cur_lo
            end
        end
    end
    return (hit_c, dc_hi, dc_lo)
end

@noinline function _det_boundary_wins_scan(prob::MarkedPopulationProblem, slots, n_alive::Int, env, t_orig::Float64,
                                           τ_hi::Float64, τ_lo::Float64, τ_det_hi::Float64, τ_det_lo::Float64,
                                           cand_hi::Vector{Float64}, cand_lo::Vector{Float64},
                                           cand_rank::Vector{Int}, cand_slot::Vector{Int},
                                           is_sep::Bool, is_gen_intr_ref::Bool, is_gen_birth_ref::Bool, is_gen_birth_rate_seg::Bool,
                                           τ_ref_intr_hi::Vector{Float64}, τ_ref_intr_lo::Vector{Float64},
                                           E_intr_hi::Vector{Float64}, E_intr_lo::Vector{Float64},
                                           H_intr_hi::Vector{Float64}, H_intr_lo::Vector{Float64},
                                           E_intr_rat::Vector{Union{Nothing, Rational{BigInt}}},
                                           τ_c_base_hi::Float64, τ_c_base_lo::Float64,
                                           C_rel_hi::Float64, C_rel_lo::Float64, C_rel_rat::Union{Nothing, Rational{BigInt}},
                                           T_crowd_hi::Vector{Float64}, T_crowd_lo::Vector{Float64},
                                           T_crowd_rat::Vector{Union{Nothing, Rational{BigInt}}}, c_rate::Float64,
                                           τ_ref_birth_hi::Vector{Float64}, τ_ref_birth_lo::Vector{Float64},
                                           E_birth_hi::Vector{Float64}, E_birth_lo::Vector{Float64},
                                           H_birth_hi::Vector{Float64}, H_birth_lo::Vector{Float64},
                                           E_birth_rat::Vector{Union{Nothing, Rational{BigInt}}}, b_cached::Vector{Float64})::Bool
    @inbounds for k in eachindex(cand_hi)
        _dd_lt(cand_hi[k], cand_lo[k], τ_det_hi, τ_det_lo) || continue
        sl = cand_slot[k]
        rk = cand_rank[k]
        sp_det = if rk == 1
            if is_sep || is_gen_intr_ref
                _make_exact_clock_spec(prob, 1, sl, slots[sl].mark, n_alive, env, t_orig,
                                       τ_ref_intr_hi[sl], τ_ref_intr_lo[sl], E_intr_hi[sl], E_intr_lo[sl],
                                       0.0, cand_hi[k], cand_lo[k], E_intr_rat[sl])
            else
                ri_hi, ri_lo = _dd_sub(E_intr_hi[sl], E_intr_lo[sl], H_intr_hi[sl], H_intr_lo[sl])
                _make_exact_clock_spec(prob, 1, sl, slots[sl].mark, n_alive, env, t_orig,
                                       τ_hi, τ_lo, ri_hi, ri_lo, 0.0, cand_hi[k], cand_lo[k])
            end
        elseif rk == 2
            rc_hi, rc_lo = _dd_sub(T_crowd_hi[sl], T_crowd_lo[sl], C_rel_hi, C_rel_lo)
            rc_ex = if C_rel_rat !== nothing
                tc_ex = T_crowd_rat[sl] === nothing ? (Rational{BigInt}(T_crowd_hi[sl]) + Rational{BigInt}(T_crowd_lo[sl])) : T_crowd_rat[sl]
                tc_ex - C_rel_rat
            else
                nothing
            end
            _make_exact_clock_spec(prob, 2, sl, slots[sl].mark, n_alive, env, t_orig,
                                   τ_c_base_hi, τ_c_base_lo, rc_hi, rc_lo, c_rate, cand_hi[k], cand_lo[k], rc_ex)
        else
            if is_sep || is_gen_birth_ref || is_gen_birth_rate_seg
                _make_exact_clock_spec(prob, 3, sl, slots[sl].mark, n_alive, env, t_orig,
                                       τ_ref_birth_hi[sl], τ_ref_birth_lo[sl], E_birth_hi[sl], E_birth_lo[sl],
                                       b_cached[sl], cand_hi[k], cand_lo[k], E_birth_rat[sl])
            else
                rb_hi, rb_lo = _dd_sub(E_birth_hi[sl], E_birth_lo[sl], H_birth_hi[sl], H_birth_lo[sl])
                _make_exact_clock_spec(prob, 3, sl, slots[sl].mark, n_alive, env, t_orig,
                                       τ_hi, τ_lo, rb_hi, rb_lo, 0.0, cand_hi[k], cand_lo[k])
            end
        end
        _exact_clock_cmp_boundary(sp_det, τ_det_hi, τ_det_lo) < 0 && return false
    end
    return true
end

@noinline function _det_boundary_wins_heap(prob::MarkedPopulationProblem, slots, alive_mask::BitVector, gens::Vector{Int},
                                           n_alive::Int, env, t_orig::Float64,
                                           τ_hi::Float64, τ_lo::Float64, τh_hi::Float64, τh_lo::Float64,
                                           τ_det_hi::Float64, τ_det_lo::Float64,
                                           intr_heap, birth_heap, crowd_heap, pop_intr, pop_birth, pop_crowd,
                                           e_crowd, τc_hi::Float64, τc_lo::Float64, state_crowd,
                                           τ_ref_intr_hi::Vector{Float64}, τ_ref_intr_lo::Vector{Float64},
                                           E_intr_ref_hi::Vector{Float64}, E_intr_ref_lo::Vector{Float64},
                                           E_intr_rat::Vector{Union{Nothing, Rational{BigInt}}},
                                           τ_c_base_hi::Float64, τ_c_base_lo::Float64,
                                           C_rel_hi::Float64, C_rel_lo::Float64, C_rel_rat::Union{Nothing, Rational{BigInt}},
                                           T_crowd_rat::Vector{Union{Nothing, Rational{BigInt}}}, c_rate::Float64,
                                           τ_ref_birth_hi::Vector{Float64}, τ_ref_birth_lo::Vector{Float64},
                                           E_birth_ref_hi::Vector{Float64}, E_birth_ref_lo::Vector{Float64},
                                           E_birth_rat::Vector{Union{Nothing, Rational{BigInt}}}, b_rate_slot::Vector{Float64})::Bool
    any_strictly_before = false
    _pop_valid_within_cap_dd!(pop_intr, intr_heap, alive_mask, gens, slots, τ_det_hi, τ_det_lo)
    _pop_valid_within_cap_dd!(pop_birth, birth_heap, alive_mask, gens, slots, τ_det_hi, τ_det_lo)
    for e in pop_intr
        push!(intr_heap, e)
        if !any_strictly_before && _dd_lt(e.key_hi, e.key_lo, τ_det_hi, τ_det_lo)
            sl = e.slot
            sp_det = _make_exact_clock_spec(prob, 1, sl, slots[sl].mark, n_alive, env, t_orig,
                                            τ_ref_intr_hi[sl], τ_ref_intr_lo[sl], E_intr_ref_hi[sl], E_intr_ref_lo[sl],
                                            0.0, e.key_hi, e.key_lo, E_intr_rat[sl])
            _exact_clock_cmp_boundary(sp_det, τ_det_hi, τ_det_lo) < 0 && (any_strictly_before = true)
        end
    end
    for e in pop_birth
        push!(birth_heap, e)
        if !any_strictly_before && _dd_lt(e.key_hi, e.key_lo, τ_det_hi, τ_det_lo)
            sl = e.slot
            sp_det = _make_exact_clock_spec(prob, 3, sl, slots[sl].mark, n_alive, env, t_orig,
                                            τ_ref_birth_hi[sl], τ_ref_birth_lo[sl], E_birth_ref_hi[sl], E_birth_ref_lo[sl],
                                            b_rate_slot[sl], e.key_hi, e.key_lo, E_birth_rat[sl])
            _exact_clock_cmp_boundary(sp_det, τ_det_hi, τ_det_lo) < 0 && (any_strictly_before = true)
        end
    end
    if !any_strictly_before && e_crowd !== nothing && _dd_lt(τc_hi, τc_lo, τ_det_hi, τ_det_lo)
        empty!(pop_crowd)
        while !isempty(crowd_heap)
            ec = first(crowd_heap)
            if !(alive_mask[ec.slot] && gens[ec.slot] == ec.gen)
                pop!(crowd_heap)
                continue
            end
            hit_ck, dck_hi, dck_lo = _crowding_candidate_certified_rel_dd(
                prob, state_crowd, ec.slot, slots[ec.slot].mark, n_alive, env, c_rate, t_orig,
                τ_c_base_hi, τ_c_base_lo, τ_hi, τ_lo, τh_hi, τh_lo,
                C_rel_hi, C_rel_lo, C_rel_rat, ec.key_hi, ec.key_lo, T_crowd_rat[ec.slot], nothing
            )
            hit_ck || break
            ck_hi, ck_lo = _dd_lt(dck_hi, dck_lo, τ_hi, τ_lo) ? (τ_hi, τ_lo) : (dck_hi, dck_lo)
            _dd_lt(ck_hi, ck_lo, τ_det_hi, τ_det_lo) || break
            push!(pop_crowd, pop!(crowd_heap))
            sl = ec.slot
            rc_hi, rc_lo = _dd_sub(ec.key_hi, ec.key_lo, C_rel_hi, C_rel_lo)
            rc_ex = if C_rel_rat !== nothing
                tc_ex = T_crowd_rat[sl] === nothing ? (Rational{BigInt}(ec.key_hi) + Rational{BigInt}(ec.key_lo)) : T_crowd_rat[sl]
                tc_ex - C_rel_rat
            else
                nothing
            end
            sp_det = _make_exact_clock_spec(prob, 2, sl, slots[sl].mark, n_alive, env, t_orig,
                                            τ_c_base_hi, τ_c_base_lo, rc_hi, rc_lo, c_rate, ck_hi, ck_lo, rc_ex)
            if _exact_clock_cmp_boundary(sp_det, τ_det_hi, τ_det_lo) < 0
                any_strictly_before = true
                break
            end
        end
        for ec in pop_crowd
            push!(crowd_heap, ec)
        end
    end
    return !any_strictly_before
end

# ---------------------------------------------------------------------------
# Reference Linear-Scan Solver: MarkedScanSolver (SK-01 + SK-02 Oracle)
# ---------------------------------------------------------------------------

function _solve_marked_scan(prob::MarkedPopulationProblem{ID, M, BR, BH, OM, IH, CR, CI, MS, CF, E, NT, CS, KF},
                            alg::MarkedScanSolver;
                            saveat = nothing,
                            save_events::Bool = false,
                            save_pedigree::Bool = false,
                            census_timing::Symbol = :pre_action,
                            track_lineage_paths::Bool = false) where {ID, M, BR, BH, OM, IH, CR, CI, MS, CF, E, NT, CS, KF}
    t0, t1 = _canon_time(prob.tspan[1]), _canon_time(prob.tspan[2])
    t_orig = t0
    t_sub_bf::Union{Nothing, BigFloat} = nothing
    T_end_hi, T_end_lo = _dd_sub(t1, 0.0, t_orig, 0.0)
    save_ts = _resolve_saveat(saveat, t0, t1)
    n_save = length(save_ts)
    census_timing in (:pre_action, :post_action) ||
        throw(ArgumentError("census_timing must be :pre_action or :post_action; got :$census_timing."))

    noise = prob.noise
    env = deepcopy(prob.environment)
    is_sep = prob.clock_structure isa SeparableClock
    is_gen_intr_ref = !is_sep && _supports_rel_dd(prob.intrinsic_hazard)
    is_gen_birth_ref = !is_sep && _birth_is_knot_invariant(prob)
    is_gen_birth_rate_seg = !is_sep && (prob.birth_hazard === nothing) && !is_gen_birth_ref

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
    birth_ts_slot = Vector{_ExactTS}(undef, n_init)
    free_slots = Int[]

    τ_ref_birth_hi = zeros(Float64, n_init)
    τ_ref_birth_lo = zeros(Float64, n_init)
    E_birth_hi = Vector{Float64}(undef, n_init)
    E_birth_lo = zeros(Float64, n_init)
    E_birth_rat = Vector{Union{Nothing, Rational{BigInt}}}(undef, n_init)
    fill!(E_birth_rat, nothing)
    H_birth_hi = zeros(Float64, n_init)
    H_birth_lo = zeros(Float64, n_init)
    b_cached = zeros(Float64, n_init)
    b_seg_active = falses(n_init)
    birth_hit = falses(n_init)
    τ_birth_dl_hi = fill(Inf, n_init)
    τ_birth_dl_lo = zeros(Float64, n_init)

    τ_ref_intr_hi = zeros(Float64, n_init)
    τ_ref_intr_lo = zeros(Float64, n_init)
    E_intr_hi = Vector{Float64}(undef, n_init)
    E_intr_lo = zeros(Float64, n_init)
    E_intr_rat = Vector{Union{Nothing, Rational{BigInt}}}(undef, n_init)
    fill!(E_intr_rat, nothing)
    H_intr_hi = zeros(Float64, n_init)
    H_intr_lo = zeros(Float64, n_init)
    intr_hit = falses(n_init)
    τ_intr_dl_hi = fill(Inf, n_init)
    τ_intr_dl_lo = zeros(Float64, n_init)

    T_crowd_hi = Vector{Float64}(undef, n_init)
    T_crowd_lo = zeros(Float64, n_init)
    T_crowd_rat = Vector{Union{Nothing, Rational{BigInt}}}(undef, n_init)
    fill!(T_crowd_rat, nothing)

    seen_ids = Set{ID}()
    seen_keys = Set{LineageKey}()
    next_id_ref = _init_id_counter(ID, founders)
    has_biparental = false
    any_removal = false
    for r in founders
        _register_identity!(seen_ids, seen_keys, r.id, r.lineage, "Initial founder", t0)
        r.parent2 !== nothing && (has_biparental = true)
    end

    n_alive = 0
    C_abs_hi, C_abs_lo = 0.0, 0.0
    C_rel_hi, C_rel_lo = 0.0, 0.0
    C_rel_rat::Union{Nothing, Rational{BigInt}} = Rational{BigInt}(0)
    τ_c_base_hi, τ_c_base_lo = 0.0, 0.0
    c_seg_active = false
    c_seg_rate = 0.0

    @inbounds for i in 1:n_init
        r = founders[i]
        slots[i] = r
        birth_ts_slot[i] = _ExactTS(r.birth_time)
        if r.alive
            alive_mask[i] = true
            n_alive += 1
        else
            push!(free_slots, i)
            E_birth_hi[i] = Inf; E_intr_hi[i] = Inf; T_crowd_hi[i] = Inf
        end
    end

    @inbounds for i in 1:n_init
        alive_mask[i] || continue
        r = slots[i]
        E_birth_hi[i] = draw_exp(noise, LANE_MARK_BIRTH, r.lineage, r.birth_count + 1)
        E_birth_lo[i] = 0.0
        E_intr_hi[i] = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, r.lineage, 1)
        E_intr_lo[i] = 0.0
        T_crowd_hi[i], T_crowd_lo[i] = _dd_add(C_rel_hi, C_rel_lo,
                                               draw_exp(noise, LANE_MARK_DEATH_CROWDING, r.lineage, 1), 0.0)
    end

    acts = MarkedAction[a for a in prob.actions if t0 <= a.time <= t1]
    n_acts = length(acts)
    act_idx = 1
    action_id_counts = Dict{Symbol, Int}()

    clocks_initialized = false
    function _init_separable_clocks!(τ_hi_now::Float64, τ_lo_now::Float64, t_now::Float64)
        clocks_initialized && return nothing
        clocks_initialized = true
        is_sep || return nothing
        _dd_cmp(τ_hi_now, τ_lo_now, T_end_hi, T_end_lo) >= 0 && return nothing
        C_now = C_abs_hi + C_abs_lo
        @inbounds for i in eachindex(slots)
            alive_mask[i] || continue
            r = slots[i]
            bi = if prob.birth_hazard !== nothing
                0.0
            elseif prob.birth_rate isa ConstantBirthRate
                prob.birth_rate.rate
            else
                st_b = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_now, env)
                _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(r), st_b, t_now)), "birth_rate", t_now)
            end
            b_cached[i] = bi
            st_bh = (prob.birth_hazard !== nothing && !(prob.birth_hazard isa AbstractIntrinsicHazard)) ?
                    _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_now, env) : nothing
            hb, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, r, st_bh, env, t_orig,
                                                                τ_ref_birth_hi[i], τ_ref_birth_lo[i],
                                                                T_end_hi, T_end_lo, E_birth_hi[i], E_birth_lo[i], bi, t_sub_bf)
            birth_hit[i] = hb; τ_birth_dl_hi[i] = hb ? tdb_hi : Inf; τ_birth_dl_lo[i] = hb ? tdb_lo : 0.0
            hi, tdi_hi, tdi_lo = _invert_hazard_rel_dd2(prob.intrinsic_hazard, r.mark, t_orig,
                                                        τ_ref_intr_hi[i], τ_ref_intr_lo[i],
                                                        T_end_hi, T_end_lo, E_intr_hi[i], E_intr_lo[i], env, t_sub_bf)
            intr_hit[i] = hi; τ_intr_dl_hi[i] = hi ? tdi_hi : Inf; τ_intr_dl_lo[i] = hi ? tdi_lo : 0.0
        end
        return nothing
    end

    events_out = save_events ? EventRecord{ID, M}[] : nothing
    pedigree_out = save_pedigree ? PedigreeEdge{ID}[] : nothing
    lifecycle_out = save_pedigree ? Tuple{Symbol, ID, Union{Nothing, ID}, Union{Nothing, ID}, Float64}[] : nothing
    lifecycle_dd_out = (save_pedigree || save_events) ? Tuple{Symbol, ID, _ExactTS}[] : nothing

    τ_hi, τ_lo = 0.0, 0.0
    t_exact_cur = t0
    first_ext::Union{Nothing, Float64} = n_alive == 0 ? t0 : nothing
    t_out = Float64[]
    n_out = Int[]
    census_raw = Any[]
    save_idx = 1

    # Y04: Rebase local sub-epoch origin into exact adaptive-precision BigFloat when a positive wait collapses onto τ
    @noinline function rebase_sub_bf!()
        (τ_hi == 0.0 && τ_lo == 0.0) && return nothing
        s_hi, s_lo = τ_hi, τ_lo
        t_sub_bf = _advance_sub_bf(t_orig, t_sub_bf, s_hi, s_lo)
        C_rel_rat = nothing
        τ_hi, τ_lo = 0.0, 0.0
        T_end_hi, T_end_lo = _f64_rel_dd(t1, t_orig, t_sub_bf)
        τ_c_base_hi, τ_c_base_lo = _dd_sub(τ_c_base_hi, τ_c_base_lo, s_hi, s_lo)
        @inbounds for i in eachindex(slots)
            alive_mask[i] || continue
            τ_ref_birth_hi[i], τ_ref_birth_lo[i] = _dd_sub(τ_ref_birth_hi[i], τ_ref_birth_lo[i], s_hi, s_lo)
            τ_ref_intr_hi[i], τ_ref_intr_lo[i] = _dd_sub(τ_ref_intr_hi[i], τ_ref_intr_lo[i], s_hi, s_lo)
            if birth_hit[i]
                τ_birth_dl_hi[i], τ_birth_dl_lo[i] = _dd_sub(τ_birth_dl_hi[i], τ_birth_dl_lo[i], s_hi, s_lo)
            end
            if intr_hit[i]
                τ_intr_dl_hi[i], τ_intr_dl_lo[i] = _dd_sub(τ_intr_dl_hi[i], τ_intr_dl_lo[i], s_hi, s_lo)
            end
        end
        return nothing
    end

    # X02 / X04 / Y04: Rebase epoch origin t_orig to an exact scheduled action/knot timestamp
    function maybe_rebase_epoch!(t_new::Float64)::Bool
        _should_rebase_epoch(t_new, t_orig, t1, τ_hi, τ_lo, n_alive, t_sub_bf) || return false
        s_hi, s_lo = _f64_rel_dd(t_new, t_orig, t_sub_bf)
        t_orig = t_new
        t_sub_bf = nothing
        τ_hi, τ_lo = 0.0, 0.0
        T_end_hi, T_end_lo = _dd_sub(t1, 0.0, t_orig, 0.0)
        τ_c_base_hi, τ_c_base_lo = _dd_sub(τ_c_base_hi, τ_c_base_lo, s_hi, s_lo)
        @inbounds for i in eachindex(slots)
            alive_mask[i] || continue
            τ_ref_birth_hi[i], τ_ref_birth_lo[i] = _dd_sub(τ_ref_birth_hi[i], τ_ref_birth_lo[i], s_hi, s_lo)
            τ_ref_intr_hi[i], τ_ref_intr_lo[i] = _dd_sub(τ_ref_intr_hi[i], τ_ref_intr_lo[i], s_hi, s_lo)
            if birth_hit[i]
                τ_birth_dl_hi[i], τ_birth_dl_lo[i] = _dd_sub(τ_birth_dl_hi[i], τ_birth_dl_lo[i], s_hi, s_lo)
            end
            if intr_hit[i]
                τ_intr_dl_hi[i], τ_intr_dl_lo[i] = _dd_sub(τ_intr_dl_hi[i], τ_intr_dl_lo[i], s_hi, s_lo)
            end
        end
        return true
    end

    function commit_crowding!(τ_to_hi::Float64, τ_to_lo::Float64,
                              c_r::Float64, st_c::Union{Nothing, MarkedPopulationState},
                              n_al::Int = n_alive, env_c = env)
        if _dd_gt(τ_to_hi, τ_to_lo, τ_c_base_hi, τ_c_base_lo)
            dC_hi, dC_lo = _crowding_step_delta_dd(prob, st_c, n_al, env_c, c_r, t_orig,
                                                   τ_c_base_hi, τ_c_base_lo, τ_to_hi, τ_to_lo, t_sub_bf)
            C_abs_hi, C_abs_lo = _dd_add(C_abs_hi, C_abs_lo, dC_hi, dC_lo)
            C_rel_hi, C_rel_lo = _dd_add(C_rel_hi, C_rel_lo, dC_hi, dC_lo)
            if C_rel_rat !== nothing && t_sub_bf === nothing
                if dC_hi != 0.0 || dC_lo != 0.0
                    dC_r = _crowding_delta_rat(prob, n_al, env_c, c_r, t_orig, τ_c_base_hi, τ_c_base_lo, τ_to_hi, τ_to_lo)
                    if dC_r === nothing
                        C_rel_rat = nothing
                    else
                        C_rel_rat += dC_r
                        _rat_size_ok(C_rel_rat) || (C_rel_rat = nothing)
                    end
                end
            else
                C_rel_rat = nothing
            end
        end
        τ_c_base_hi, τ_c_base_lo = τ_to_hi, τ_to_lo
        return nothing
    end

    function _C_abs_at_cur(t_now::Float64, n_al::Int = n_alive, env_c = env)::Float64
        if _dd_cmp(τ_c_base_hi, τ_c_base_lo, τ_hi, τ_lo) == 0
            return C_abs_hi + C_abs_lo
        end
        c_r_cur = if prob.crowding_integral !== nothing
            0.0
        elseif c_seg_active
            c_seg_rate
        elseif prob.crowding_rate isa ZeroCrowdingRate || n_al == 0
            0.0
        elseif prob.crowding_rate isa LinearCrowdingRate
            Float64(n_al) / prob.crowding_rate.K
        else
            0.0
        end
        dC_hi, dC_lo = _crowding_step_delta_dd(prob, nothing, n_al, env_c, c_r_cur, t_orig,
                                               τ_c_base_hi, τ_c_base_lo, τ_hi, τ_lo, t_sub_bf)
        s_hi, s_lo = _dd_add(C_abs_hi, C_abs_lo, dC_hi, dC_lo)
        return s_hi + s_lo
    end

    function emit_save_up_to!(τ_lim_hi::Float64, τ_lim_lo::Float64, inclusive::Bool,
                              c_rate_cur::Float64, state_for_ci::Union{Nothing, MarkedPopulationState})
        while save_idx <= n_save
            ts_k = save_ts[save_idx]
            sk_hi, sk_lo = _f64_rel_dd(ts_k, t_orig, t_sub_bf)
            cond = inclusive ? _dd_le(sk_hi, sk_lo, τ_lim_hi, τ_lim_lo) : _dd_lt(sk_hi, sk_lo, τ_lim_hi, τ_lim_lo)
            if cond
                dC_hi, dC_lo = _crowding_step_delta_dd(prob, state_for_ci, n_alive, env, c_rate_cur, t_orig,
                                                       τ_c_base_hi, τ_c_base_lo, sk_hi, sk_lo, t_sub_bf)
                Ck_hi, Ck_lo = _dd_add(C_abs_hi, C_abs_lo, dC_hi, dC_lo)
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
                                          tc_hi::Float64, tc_lo::Float64,
                                          bts::_ExactTS,
                                          tc_rat::Union{Nothing, Rational{BigInt}} = nothing)::Int
        if !isempty(free_slots)
            idx = pop!(free_slots)
            slots[idx] = rec
            alive_mask[idx] = true
            gens[idx] += 1
            birth_ts_slot[idx] = bts
            τ_ref_birth_hi[idx] = τ_now_hi; τ_ref_birth_lo[idx] = τ_now_lo
            E_birth_hi[idx] = eb; E_birth_lo[idx] = 0.0; E_birth_rat[idx] = nothing; H_birth_hi[idx] = 0.0; H_birth_lo[idx] = 0.0
            b_cached[idx] = 0.0; b_seg_active[idx] = false; birth_hit[idx] = false; τ_birth_dl_hi[idx] = Inf; τ_birth_dl_lo[idx] = 0.0
            τ_ref_intr_hi[idx] = τ_now_hi; τ_ref_intr_lo[idx] = τ_now_lo
            E_intr_hi[idx] = ei; E_intr_lo[idx] = 0.0; E_intr_rat[idx] = nothing; H_intr_hi[idx] = 0.0; H_intr_lo[idx] = 0.0
            intr_hit[idx] = false; τ_intr_dl_hi[idx] = Inf; τ_intr_dl_lo[idx] = 0.0
            T_crowd_hi[idx] = tc_hi; T_crowd_lo[idx] = tc_lo; T_crowd_rat[idx] = tc_rat
            return idx
        else
            push!(slots, rec); push!(alive_mask, true); push!(gens, 1); push!(birth_ts_slot, bts)
            push!(τ_ref_birth_hi, τ_now_hi); push!(τ_ref_birth_lo, τ_now_lo)
            push!(E_birth_hi, eb); push!(E_birth_lo, 0.0); push!(E_birth_rat, nothing); push!(H_birth_hi, 0.0); push!(H_birth_lo, 0.0)
            push!(b_cached, 0.0); push!(b_seg_active, false); push!(birth_hit, false); push!(τ_birth_dl_hi, Inf); push!(τ_birth_dl_lo, 0.0)
            push!(τ_ref_intr_hi, τ_now_hi); push!(τ_ref_intr_lo, τ_now_lo)
            push!(E_intr_hi, ei); push!(E_intr_lo, 0.0); push!(E_intr_rat, nothing); push!(H_intr_hi, 0.0); push!(H_intr_lo, 0.0)
            push!(intr_hit, false); push!(τ_intr_dl_hi, Inf); push!(τ_intr_dl_lo, 0.0)
            push!(T_crowd_hi, tc_hi); push!(T_crowd_lo, tc_lo); push!(T_crowd_rat, tc_rat)
            return length(slots)
        end
    end

    @inline function rebase_crowding_clock!()
        if n_alive == 0
            C_rel_hi, C_rel_lo = 0.0, 0.0
            C_rel_rat = Rational{BigInt}(0)
        elseif C_rel_hi > 1e6
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                T_crowd_hi[i], T_crowd_lo[i] = _dd_sub(T_crowd_hi[i], T_crowd_lo[i], C_rel_hi, C_rel_lo)
                if C_rel_rat !== nothing
                    tc_cur = T_crowd_rat[i] === nothing ? (Rational{BigInt}(T_crowd_hi[i]) + Rational{BigInt}(T_crowd_lo[i]) + C_rel_rat) : T_crowd_rat[i]
                    T_crowd_rat[i] = tc_cur - C_rel_rat
                else
                    T_crowd_rat[i] = nothing
                end
            end
            C_rel_hi, C_rel_lo = 0.0, 0.0
            C_rel_rat !== nothing && (C_rel_rat = Rational{BigInt}(0))
        end
    end

    n_events = 0
    retcode = SciMLBase.ReturnCode.Success
    t_reached_complete = true

    # X12: Frozen simultaneous batch queue (never admits newly scheduled future opportunities!)
    batch_queue = _BatchMember[]
    batch_pos = 1

    cand_hi = Float64[]; cand_lo = Float64[]
    cand_lin = LineageKey[]; cand_rank = Int[]; cand_slot = Int[]

    # W15: Zero-length tspan with no actions needs no rate evaluation at all
    if _dd_le(T_end_hi, T_end_lo, 0.0, 0.0) && n_acts == 0
        emit_save_up_to!(0.0, 0.0, true, 0.0, nothing)
    else
        while true
            t_cur = t_exact_cur

            τ_act_hi, τ_act_lo = act_idx <= n_acts ? _f64_rel_dd(acts[act_idx].time, t_orig, t_sub_bf) : (Inf, 0.0)
            has_immediate_action = (act_idx <= n_acts && _dd_cmp(τ_act_hi, τ_act_lo, τ_hi, τ_lo) == 0)

            # X12: Drain any remaining live member of the current frozen simultaneous batch before scanning
            if !has_immediate_action && batch_pos <= length(batch_queue)
                found_bm = false
                best_slot = 0
                best_rank = 99
                while batch_pos <= length(batch_queue)
                    bm = batch_queue[batch_pos]
                    if alive_mask[bm.slot] && gens[bm.slot] == bm.gen &&
                       (bm.rank != 3 || slots[bm.slot].birth_count == bm.birth_count)
                        found_bm = true
                        best_slot = bm.slot
                        best_rank = bm.rank
                        break
                    end
                    batch_pos += 1
                end
                if found_bm
                    if n_events >= alg.max_events
                        retcode = SciMLBase.ReturnCode.MaxIters
                        t_reached_complete = false
                        break
                    end
                    batch_pos += 1
                    if batch_pos > length(batch_queue)
                        empty!(batch_queue)
                        batch_pos = 1
                    end
                    t_now = t_exact_cur
                    if census_timing === :pre_action
                        emit_save_up_to!(τ_hi, τ_lo, true, 0.0, nothing)
                    end
                    n_events += 1
                    rec = slots[best_slot]
                    pre_n = n_alive
                    if best_rank == 1 || best_rank == 2
                        rec.alive = false
                        alive_mask[best_slot] = false
                        gens[best_slot] += 1
                        n_alive -= 1
                        any_removal = true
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
                        if lifecycle_dd_out !== nothing
                            push!(lifecycle_dd_out, (:removal, rec.id, _cur_exact_ts(t_orig, t_sub_bf, τ_hi, τ_lo)))
                        end
                        rebase_crowding_clock!()
                    else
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
                        E_birth_hi[best_slot] = eb_next; E_birth_lo[best_slot] = 0.0; E_birth_rat[best_slot] = nothing
                        H_birth_hi[best_slot] = 0.0; H_birth_lo[best_slot] = 0.0
                        b_seg_active[best_slot] = false
                        if is_sep
                            # X19 / Z07: Fresh isolated snapshot only for non-built-in birth_hazard
                            st_p = (prob.birth_hazard !== nothing && !(prob.birth_hazard isa AbstractIntrinsicHazard)) ?
                                   _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env) : nothing
                            hb_p, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, rec, st_p, env, t_orig,
                                                                                  τ_hi, τ_lo, T_end_hi, T_end_lo, eb_next, 0.0, b_cached[best_slot], t_sub_bf)
                            if _positive_wait_collapsed(eb_next, 0.0, hb_p, tdb_hi, tdb_lo, τ_hi, τ_lo)
                                rebase_sub_bf!()
                                hb_p, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, rec, st_p, env, t_orig,
                                                                                      τ_hi, τ_lo, T_end_hi, T_end_lo, eb_next, 0.0, b_cached[best_slot], t_sub_bf)
                            end
                            birth_hit[best_slot] = hb_p; τ_birth_dl_hi[best_slot] = hb_p ? tdb_hi : Inf; τ_birth_dl_lo[best_slot] = hb_p ? tdb_lo : 0.0
                        end
                        if child_mark !== nothing
                            cm = convert(M, deepcopy(child_mark))
                            cid = _make_child_id(ID, child_key, next_id_ref)
                            _register_identity!(seen_ids, seen_keys, cid, child_key, "Birth", t_now)
                            p2_id = mate_rec === nothing ? nothing : mate_rec.id
                            p2_id !== nothing && (has_biparental = true)
                            lp = if track_lineage_paths && rec.lineage_path !== nothing
                                (rec.lineage_path[1], vcat(rec.lineage_path[2], opp))
                            else
                                nothing
                            end
                            child_rec = IndividualRecord{ID, M}(cid, child_key, rec.id, p2_id, t_now, cm, 0, true, lp)
                            eb_c = draw_exp(noise, LANE_MARK_BIRTH, child_key, 1)
                            ei_c = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, child_key, 1)
                            ec_c = draw_exp(noise, LANE_MARK_DEATH_CROWDING, child_key, 1)
                            tc_hi, tc_lo = _dd_add(C_rel_hi, C_rel_lo, ec_c, 0.0)
                            tc_r = (C_rel_rat !== nothing && C_rel_rat != 0) ? (C_rel_rat + Rational{BigInt}(ec_c)) : nothing
                            bts_c = _cur_exact_ts(t_orig, t_sub_bf, τ_hi, τ_lo)
                            idx_c = add_individual_slot!(child_rec, τ_hi, τ_lo, eb_c, ei_c, tc_hi, tc_lo, bts_c, tc_r)
                            n_alive += 1
                            if is_sep && _dd_lt(τ_hi, τ_lo, T_end_hi, T_end_lo)
                                bi_c = if prob.birth_hazard !== nothing
                                    0.0
                                elseif prob.birth_rate isa ConstantBirthRate
                                    prob.birth_rate.rate
                                else
                                    st_c = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env)
                                    _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(child_rec), st_c, t_now)), "birth_rate", t_now)
                                end
                                b_cached[idx_c] = bi_c
                                st_ch = (prob.birth_hazard !== nothing && !(prob.birth_hazard isa AbstractIntrinsicHazard)) ?
                                        _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env) : nothing
                                hb_c, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, child_rec, st_ch, env, t_orig,
                                                                                      τ_hi, τ_lo, T_end_hi, T_end_lo, eb_c, 0.0, bi_c, t_sub_bf)
                                hi_c, tdi_hi, tdi_lo = _invert_hazard_rel_dd2(prob.intrinsic_hazard, child_rec.mark, t_orig,
                                                                              τ_hi, τ_lo, T_end_hi, T_end_lo, ei_c, 0.0, env, t_sub_bf)
                                if _positive_wait_collapsed(eb_c, 0.0, hb_c, tdb_hi, tdb_lo, τ_hi, τ_lo) ||
                                   _positive_wait_collapsed(ei_c, 0.0, hi_c, tdi_hi, tdi_lo, τ_hi, τ_lo)
                                    rebase_sub_bf!()
                                    hb_c, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, child_rec, st_ch, env, t_orig,
                                                                                          τ_hi, τ_lo, T_end_hi, T_end_lo, eb_c, 0.0, bi_c, t_sub_bf)
                                    hi_c, tdi_hi, tdi_lo = _invert_hazard_rel_dd2(prob.intrinsic_hazard, child_rec.mark, t_orig,
                                                                                  τ_hi, τ_lo, T_end_hi, T_end_lo, ei_c, 0.0, env, t_sub_bf)
                                end
                                birth_hit[idx_c] = hb_c; τ_birth_dl_hi[idx_c] = hb_c ? tdb_hi : Inf; τ_birth_dl_lo[idx_c] = hb_c ? tdb_lo : 0.0
                                intr_hit[idx_c] = hi_c; τ_intr_dl_hi[idx_c] = hi_c ? tdi_hi : Inf; τ_intr_dl_lo[idx_c] = hi_c ? tdi_lo : 0.0
                            end
                            if events_out !== nothing
                                push!(events_out, EventRecord{ID, M}(t_now, :birth, cid, rec.id, p2_id,
                                                                     opp, pre_n, n_alive, :birth, deepcopy(cm)))
                            end
                            if pedigree_out !== nothing
                                push!(pedigree_out, PedigreeEdge{ID}(cid, rec.id, p2_id, t_now, opp))
                            end
                            if lifecycle_dd_out !== nothing
                                push!(lifecycle_dd_out, (:birth, cid, bts_c))
                            end
                        end
                    end
                    continue
                else
                    empty!(batch_queue)
                    batch_pos = 1
                end
            elseif has_immediate_action
                empty!(batch_queue)
                batch_pos = 1
            end

            if !clocks_initialized && !has_immediate_action
                _init_separable_clocks!(τ_hi, τ_lo, t_cur)
                if _dd_lt(τ_hi, τ_lo, T_end_hi, T_end_lo)
                    _validate_runtime_custom_callable_knots(prob, t_cur, t1, env)
                end
            end

            if n_alive == 0
                first_ext === nothing && (first_ext = t_cur)
                C_rel_hi, C_rel_lo = 0.0, 0.0
                C_rel_rat = Rational{BigInt}(0)
                if act_idx > n_acts && _can_short_circuit_extinction(prob)
                    emit_save_up_to!(T_end_hi, T_end_lo, true, 0.0, nothing)
                    τ_hi, τ_lo = T_end_hi, T_end_lo
                    τ_c_base_hi, τ_c_base_lo = T_end_hi, T_end_lo
                    t_exact_cur = t1
                    break
                end
            end

            has_future_time = _dd_lt(τ_hi, τ_lo, T_end_hi, T_end_lo)
            has_knot, knot_orig, τ_knot_hi, τ_knot_lo = if has_immediate_action || !has_future_time
                (false, Inf, Inf, 0.0)
            else
                _next_user_knot_rel_dd(prob.hazard_knots_fn, env, t_orig, τ_hi, τ_lo, T_end_hi, T_end_lo, t_sub_bf)
            end

            τh_hi, τh_lo = T_end_hi, T_end_lo
            if act_idx <= n_acts && _dd_lt(τ_act_hi, τ_act_lo, τh_hi, τh_lo)
                τh_hi, τh_lo = τ_act_hi, τ_act_lo
            end
            if has_knot && _dd_lt(τ_knot_hi, τ_knot_lo, τh_hi, τh_lo)
                τh_hi, τh_lo = τ_knot_hi, τ_knot_lo
            end

            # X15 / Z03 / Z07: Fresh detached snapshot per independent crowding callback; preserve constant-rate crowding segments
            C_now_est = _C_abs_at_cur(t_cur)
            state_ci = (!has_immediate_action && has_future_time && prob.crowding_integral !== nothing && !(prob.crowding_integral isa AbstractIntrinsicHazard)) ?
                       _build_state_snapshot(slots, alive_mask, n_alive, t_cur, C_now_est, env) : nothing
            c_rate = if has_immediate_action || !has_future_time || prob.crowding_integral !== nothing
                0.0
            elseif prob.crowding_rate isa ZeroCrowdingRate
                0.0
            elseif prob.crowding_rate isa LinearCrowdingRate
                n_alive == 0 ? 0.0 : _validate_nonneg_rate(Float64(n_alive) / prob.crowding_rate.K, "crowding_rate", t_cur)
            else
                st_cr = _build_state_snapshot(slots, alive_mask, n_alive, t_cur, C_now_est, env)
                _validate_nonneg_rate(Float64(prob.crowding_rate(st_cr, t_cur)), "crowding_rate", t_cur)
            end
            if !has_immediate_action && prob.crowding_integral === nothing
                if c_seg_active && _dd_gt(τ_hi, τ_lo, τ_c_base_hi, τ_c_base_lo) && (!has_future_time || c_rate != c_seg_rate)
                    commit_crowding!(τ_hi, τ_lo, c_seg_rate, nothing)
                    C_now_est = C_abs_hi + C_abs_lo
                end
                c_seg_active = has_future_time
                c_seg_rate = c_rate
            end

            empty!(cand_hi); empty!(cand_lo); empty!(cand_lin); empty!(cand_rank); empty!(cand_slot)
            τ_min_hi, τ_min_lo = Inf, 0.0
            need_sub_rebase = false

            if !has_immediate_action && n_alive > 0
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    rec = slots[i]

                    # 1. Intrinsic death candidate
                    hit_i, τi_hi, τi_lo = if is_sep
                        (intr_hit[i] && _dd_le(τ_intr_dl_hi[i], τ_intr_dl_lo[i], τh_hi, τh_lo),
                         τ_intr_dl_hi[i], τ_intr_dl_lo[i])
                    elseif is_gen_intr_ref
                        hit_g, dg_hi, dg_lo = _compute_intr_deadline_certified(prob, i, rec.mark, n_alive, env, t_orig,
                                                                               τ_ref_intr_hi[i], τ_ref_intr_lo[i], τh_hi, τh_lo,
                                                                               E_intr_hi[i], E_intr_lo[i], E_intr_rat[i], t_sub_bf)
                        if _dd_cmp(τ_ref_intr_hi[i], τ_ref_intr_lo[i], τ_hi, τ_lo) == 0 &&
                           _positive_wait_collapsed(E_intr_hi[i], E_intr_lo[i], hit_g, dg_hi, dg_lo, τ_hi, τ_lo)
                            need_sub_rebase = true
                            break
                        end
                        (hit_g, dg_hi, dg_lo)
                    else
                        rem_i_hi, rem_i_lo = _dd_sub(E_intr_hi[i], E_intr_lo[i], H_intr_hi[i], H_intr_lo[i])
                        hit_g, dg_hi, dg_lo = _invert_hazard_rel_dd2(prob.intrinsic_hazard, rec.mark, t_orig,
                                                                     τ_hi, τ_lo, τh_hi, τh_lo, rem_i_hi, rem_i_lo, env, t_sub_bf)
                        if _positive_wait_collapsed(rem_i_hi, rem_i_lo, hit_g, dg_hi, dg_lo, τ_hi, τ_lo)
                            need_sub_rebase = true
                            break
                        end
                        (hit_g, dg_hi, dg_lo)
                    end
                    if !hit_i && is_sep && has_future_time && t_sub_bf === nothing && E_intr_rat[i] !== nothing &&
                       _dd_lt(τ_ref_intr_hi[i], τ_ref_intr_lo[i], τh_hi, τh_lo)
                        if _check_intr_horizon_hit(prob, i, rec.mark, n_alive, env, t_orig,
                                                   τ_ref_intr_hi[i], τ_ref_intr_lo[i], E_intr_hi[i], E_intr_lo[i],
                                                   E_intr_rat[i]::Rational{BigInt}, true, intr_hit[i], τ_intr_dl_hi[i], τh_hi, τh_lo)
                            hit_i = true; τi_hi = τh_hi; τi_lo = τh_lo
                        end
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
                    hit_c, τc_hi, τc_lo = _crowding_candidate_certified_rel_dd(
                        prob, state_ci, i, rec.mark, n_alive, env, c_rate, t_orig,
                        τ_c_base_hi, τ_c_base_lo, τ_hi, τ_lo, τh_hi, τh_lo,
                        C_rel_hi, C_rel_lo, C_rel_rat, T_crowd_hi[i], T_crowd_lo[i], T_crowd_rat[i], t_sub_bf
                    )
                    if _dd_cmp(τ_c_base_hi, τ_c_base_lo, τ_hi, τ_lo) == 0 &&
                       !(t_sub_bf === nothing && _is_crowd_rat_exhausted(C_rel_hi, C_rel_lo, C_rel_rat, T_crowd_hi[i], T_crowd_lo[i], T_crowd_rat[i]))
                        rc_hi, rc_lo = _dd_sub(T_crowd_hi[i], T_crowd_lo[i], C_rel_hi, C_rel_lo)
                        if _positive_wait_collapsed(rc_hi, rc_lo, hit_c, τc_hi, τc_lo, τ_hi, τ_lo)
                            need_sub_rebase = true
                            break
                        end
                    end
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
                    elseif is_gen_birth_ref
                        bi_ref = prob.birth_hazard === nothing ? prob.birth_rate.rate : 0.0
                        b_cached[i] = bi_ref
                        hit_g, dg_hi, dg_lo = _compute_birth_deadline_certified(prob, i, rec, nothing, n_alive, env, t_orig,
                                                                                τ_ref_birth_hi[i], τ_ref_birth_lo[i], τh_hi, τh_lo,
                                                                                E_birth_hi[i], E_birth_lo[i], E_birth_rat[i], bi_ref, t_sub_bf)
                        if _dd_cmp(τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo) == 0 &&
                           _positive_wait_collapsed(E_birth_hi[i], E_birth_lo[i], hit_g, dg_hi, dg_lo, τ_hi, τ_lo)
                            need_sub_rebase = true
                            break
                        end
                        (hit_g, dg_hi, dg_lo)
                    elseif is_gen_birth_rate_seg
                        # Z03 / Z07 / C02: Segment-reference tracking for GeneralClock birth_rate with exact rational exhaustion
                        bi = if !has_future_time
                            0.0
                        else
                            st_br = _build_state_snapshot(slots, alive_mask, n_alive, t_cur, C_now_est, env)
                            _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(rec), st_br, t_cur)), "birth_rate", t_cur)
                        end
                        if b_seg_active[i] && _dd_gt(τ_hi, τ_lo, τ_ref_birth_hi[i], τ_ref_birth_lo[i]) && (!has_future_time || bi != b_cached[i])
                            if t_sub_bf === nothing
                                E_birth_rat[i] = _advance_birth_residual_rat(
                                    prob, rec.mark, env, t_orig,
                                    τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                    E_birth_hi[i], E_birth_lo[i], E_birth_rat[i], b_cached[i], false
                                )
                            else
                                E_birth_rat[i] = nothing
                            end
                            E_birth_hi[i], E_birth_lo[i] = _advance_birth_residual_dd(
                                prob, rec, nothing, env, t_orig,
                                τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                E_birth_hi[i], E_birth_lo[i], b_cached[i], false, t_sub_bf, E_birth_rat[i]
                            )
                            τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                        elseif !b_seg_active[i]
                            τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                        end
                        b_seg_active[i] = has_future_time
                        b_cached[i] = bi
                        hit_g, dg_hi, dg_lo = _compute_birth_deadline_certified(prob, i, rec, nothing, n_alive, env, t_orig,
                                                                                τ_ref_birth_hi[i], τ_ref_birth_lo[i], τh_hi, τh_lo,
                                                                                E_birth_hi[i], E_birth_lo[i], E_birth_rat[i], bi, t_sub_bf)
                        if _dd_cmp(τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo) == 0 &&
                           _positive_wait_collapsed(E_birth_hi[i], E_birth_lo[i], hit_g, dg_hi, dg_lo, τ_hi, τ_lo)
                            need_sub_rebase = true
                            break
                        end
                        (hit_g, dg_hi, dg_lo)
                    else
                        rem_b_hi, rem_b_lo = _dd_sub(E_birth_hi[i], E_birth_lo[i], H_birth_hi[i], H_birth_lo[i])
                        st_bh = (has_future_time && !(prob.birth_hazard isa AbstractIntrinsicHazard)) ?
                                _build_state_snapshot(slots, alive_mask, n_alive, t_cur, C_now_est, env) : nothing
                        hit_g, dg_hi, dg_lo = _compute_birth_deadline_rel_dd(prob, rec, st_bh, env, t_orig,
                                                                             τ_hi, τ_lo, τh_hi, τh_lo, rem_b_hi, rem_b_lo, 0.0, t_sub_bf)
                        if _positive_wait_collapsed(rem_b_hi, rem_b_lo, hit_g, dg_hi, dg_lo, τ_hi, τ_lo)
                            need_sub_rebase = true
                            break
                        end
                        (hit_g, dg_hi, dg_lo)
                    end
                    if !hit_b && is_sep && has_future_time && t_sub_bf === nothing && E_birth_rat[i] !== nothing &&
                       _dd_lt(τ_ref_birth_hi[i], τ_ref_birth_lo[i], τh_hi, τh_lo)
                        if _check_birth_horizon_hit(prob, i, rec.mark, n_alive, env, t_orig,
                                                    τ_ref_birth_hi[i], τ_ref_birth_lo[i], E_birth_hi[i], E_birth_lo[i],
                                                    E_birth_rat[i]::Rational{BigInt}, b_cached[i], true, birth_hit[i], τ_birth_dl_hi[i], τh_hi, τh_lo)
                            hit_b = true; τb_hi = τh_hi; τb_lo = τh_lo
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

            if need_sub_rebase
                rebase_sub_bf!()
                continue
            end

            # B03 / B04: Exact deterministic boundary (action/knot) precedence against stochastic candidates within ~1e-24
            if t_sub_bf === nothing && isfinite(τ_min_hi)
                has_act_bnd = (act_idx <= n_acts) && _dd_le(τ_act_hi, τ_act_lo, T_end_hi, T_end_lo)
                has_knt_bnd = has_knot && _dd_le(τ_knot_hi, τ_knot_lo, T_end_hi, T_end_lo)
                if has_act_bnd || has_knt_bnd
                    τ_det_hi, τ_det_lo = if has_act_bnd && (!has_knt_bnd || _dd_le(τ_act_hi, τ_act_lo, τ_knot_hi, τ_knot_lo))
                        (τ_act_hi, τ_act_lo)
                    else
                        (τ_knot_hi, τ_knot_lo)
                    end
                    if _dd_lt(τ_min_hi, τ_min_lo, τ_det_hi, τ_det_lo) &&
                       (τ_det_hi - τ_min_hi) <= 1e-24 * max(1.0, abs(τ_det_hi)) &&
                       _det_boundary_wins_scan(prob, slots, n_alive, env, t_orig, τ_hi, τ_lo, τ_det_hi, τ_det_lo,
                                               cand_hi, cand_lo, cand_rank, cand_slot,
                                               is_sep, is_gen_intr_ref, is_gen_birth_ref, is_gen_birth_rate_seg,
                                               τ_ref_intr_hi, τ_ref_intr_lo, E_intr_hi, E_intr_lo, H_intr_hi, H_intr_lo, E_intr_rat,
                                               τ_c_base_hi, τ_c_base_lo, C_rel_hi, C_rel_lo, C_rel_rat, T_crowd_hi, T_crowd_lo, T_crowd_rat, c_rate,
                                               τ_ref_birth_hi, τ_ref_birth_lo, E_birth_hi, E_birth_lo, H_birth_hi, H_birth_lo, E_birth_rat, b_cached)
                        τ_min_hi, τ_min_lo = τ_det_hi, τ_det_lo
                    end
                end
            end

            is_action = (act_idx <= n_acts) && _dd_le(τ_act_hi, τ_act_lo, T_end_hi, T_end_lo) &&
                        _dd_le(τ_act_hi, τ_act_lo, τ_min_hi, τ_min_lo) &&
                        (!has_knot || _dd_le(τ_act_hi, τ_act_lo, τ_knot_hi, τ_knot_lo))
            is_knot = (!is_action) && has_knot && _dd_le(τ_knot_hi, τ_knot_lo, T_end_hi, T_end_lo) &&
                      _dd_le(τ_knot_hi, τ_knot_lo, τ_min_hi, τ_min_lo)
            is_stoch = (!is_action) && (!is_knot) && isfinite(τ_min_hi) && _dd_le(τ_min_hi, τ_min_lo, T_end_hi, T_end_lo)

            if !is_action && !is_knot && !is_stoch
                if _dd_gt(T_end_hi, T_end_lo, τ_hi, τ_lo)
                    emit_save_up_to!(T_end_hi, T_end_lo, false, c_rate, state_ci)
                    commit_crowding!(T_end_hi, T_end_lo, c_rate, state_ci)
                    τ_hi, τ_lo = T_end_hi, T_end_lo
                    t_exact_cur = t1
                else
                    commit_crowding!(τ_hi, τ_lo, c_rate, state_ci)
                end
                emit_save_up_to!(T_end_hi, T_end_lo, true, 0.0, nothing)
                break
            end

            # W27 / X17: Check max_events BEFORE advancing τ/C; flush completed-instant post_action saves if strictly later
            if is_stoch && n_events >= alg.max_events
                retcode = SciMLBase.ReturnCode.MaxIters
                t_reached_complete = (_dd_cmp(τ_min_hi, τ_min_lo, τ_hi, τ_lo) != 0)
                if t_reached_complete
                    emit_save_up_to!(τ_hi, τ_lo, true, c_rate, state_ci)
                end
                break
            end

            # Capture frozen simultaneous batch for is_stoch (X12, A01, A02)
            best_slot = 0
            best_rank = 99
            if is_stoch
                ε_tie = 1e-24 * abs(τ_min_hi)
                pr_hi, pr_lo = _dd_add(τ_min_hi, τ_min_lo, ε_tie, 0.0)
                if _dd_gt(pr_hi, pr_lo, τh_hi, τh_lo)
                    pr_hi, pr_lo = τh_hi, τh_lo
                end
                n_near = 0
                if t_sub_bf === nothing && ε_tie > 0.0
                    @inbounds for k in eachindex(cand_hi)
                        _dd_le(cand_hi[k], cand_lo[k], pr_hi, pr_lo) && (n_near += 1)
                    end
                end
                if n_near > 1 && t_sub_bf === nothing
                    near_ks = Int[]
                    near_specs = _ExactClockSpec[]
                    sizehint!(near_ks, n_near); sizehint!(near_specs, n_near)
                    @inbounds for k in eachindex(cand_hi)
                        _dd_le(cand_hi[k], cand_lo[k], pr_hi, pr_lo) || continue
                        sl = cand_slot[k]
                        rk = cand_rank[k]
                        sp = if rk == 1
                            if is_sep || is_gen_intr_ref
                                _make_exact_clock_spec(prob, 1, sl, slots[sl].mark, n_alive, env, t_orig,
                                                       τ_ref_intr_hi[sl], τ_ref_intr_lo[sl], E_intr_hi[sl], E_intr_lo[sl],
                                                       0.0, cand_hi[k], cand_lo[k], E_intr_rat[sl])
                            else
                                ri_hi, ri_lo = _dd_sub(E_intr_hi[sl], E_intr_lo[sl], H_intr_hi[sl], H_intr_lo[sl])
                                _make_exact_clock_spec(prob, 1, sl, slots[sl].mark, n_alive, env, t_orig,
                                                       τ_hi, τ_lo, ri_hi, ri_lo, 0.0, cand_hi[k], cand_lo[k])
                            end
                        elseif rk == 2
                            rc_hi, rc_lo = _dd_sub(T_crowd_hi[sl], T_crowd_lo[sl], C_rel_hi, C_rel_lo)
                            rc_ex = if C_rel_rat !== nothing
                                tc_ex = T_crowd_rat[sl] === nothing ? (Rational{BigInt}(T_crowd_hi[sl]) + Rational{BigInt}(T_crowd_lo[sl])) : T_crowd_rat[sl]
                                tc_ex - C_rel_rat
                            else
                                nothing
                            end
                            _make_exact_clock_spec(prob, 2, sl, slots[sl].mark, n_alive, env, t_orig,
                                                   τ_c_base_hi, τ_c_base_lo, rc_hi, rc_lo, c_rate, cand_hi[k], cand_lo[k], rc_ex)
                        else
                            if is_sep || is_gen_birth_ref || is_gen_birth_rate_seg
                                _make_exact_clock_spec(prob, 3, sl, slots[sl].mark, n_alive, env, t_orig,
                                                       τ_ref_birth_hi[sl], τ_ref_birth_lo[sl], E_birth_hi[sl], E_birth_lo[sl],
                                                       b_cached[sl], cand_hi[k], cand_lo[k], E_birth_rat[sl])
                            else
                                rb_hi, rb_lo = _dd_sub(E_birth_hi[sl], E_birth_lo[sl], H_birth_hi[sl], H_birth_lo[sl])
                                _make_exact_clock_spec(prob, 3, sl, slots[sl].mark, n_alive, env, t_orig,
                                                       τ_hi, τ_lo, rb_hi, rb_lo, 0.0, cand_hi[k], cand_lo[k])
                            end
                        end
                        push!(near_ks, k)
                        push!(near_specs, sp)
                    end
                    best_ni = 1
                    for j in 2:length(near_specs)
                        if _exact_clock_cmp(near_specs[j], near_specs[best_ni]) < 0
                            best_ni = j
                        end
                    end
                    best_sp = near_specs[best_ni]
                    if best_sp.kind === :const
                        bh, bl = _rat_to_dd(best_sp.τ_rat)
                        τ_min_hi, τ_min_lo = _dd_lt(bh, bl, τ_hi, τ_lo) ? (τ_hi, τ_lo) :
                                             (_dd_gt(bh, bl, τh_hi, τh_lo) ? (τh_hi, τh_lo) : (bh, bl))
                    else
                        τ_min_hi, τ_min_lo = best_sp.hi, best_sp.lo
                    end
                    empty!(batch_queue)
                    if alg.tie_tol == 0.0
                        for j in eachindex(near_ks)
                            if j == best_ni || _exact_clock_cmp(near_specs[j], best_sp) == 0
                                k = near_ks[j]
                                sl = cand_slot[k]
                                rk = cand_rank[k]
                                push!(batch_queue, _BatchMember(cand_lin[k], rk, sl, gens[sl], rk == 3 ? slots[sl].birth_count : 0))
                            end
                        end
                    else
                        ch, cl = _dd_add(τ_min_hi, τ_min_lo, alg.tie_tol, 0.0)
                        cap_hi, cap_lo = _dd_gt(ch, cl, τh_hi, τh_lo) ? (τh_hi, τh_lo) : (ch, cl)
                        tie_set = Set{Int}()
                        for j in eachindex(near_ks)
                            (j == best_ni || _exact_clock_cmp(near_specs[j], best_sp) == 0) && push!(tie_set, near_ks[j])
                        end
                        @inbounds for k in eachindex(cand_hi)
                            if (k in tie_set) || _dd_le(cand_hi[k], cand_lo[k], cap_hi, cap_lo)
                                sl = cand_slot[k]
                                rk = cand_rank[k]
                                push!(batch_queue, _BatchMember(cand_lin[k], rk, sl, gens[sl], rk == 3 ? slots[sl].birth_count : 0))
                            end
                        end
                    end
                else
                    cap_hi, cap_lo = if alg.tie_tol == 0.0
                        (τ_min_hi, τ_min_lo)
                    else
                        ch, cl = _dd_add(τ_min_hi, τ_min_lo, alg.tie_tol, 0.0)
                        _dd_gt(ch, cl, τh_hi, τh_lo) ? (τh_hi, τh_lo) : (ch, cl)
                    end
                    empty!(batch_queue)
                    @inbounds for k in eachindex(cand_hi)
                        if _dd_le(cand_hi[k], cand_lo[k], cap_hi, cap_lo)
                            sl = cand_slot[k]
                            rk = cand_rank[k]
                            push!(batch_queue, _BatchMember(cand_lin[k], rk, sl, gens[sl], rk == 3 ? slots[sl].birth_count : 0))
                        end
                    end
                end
                sort!(batch_queue)
                bm1 = batch_queue[1]
                best_slot = bm1.slot
                best_rank = bm1.rank
                if length(batch_queue) > 1
                    batch_pos = 2
                else
                    empty!(batch_queue)
                    batch_pos = 1
                end
            end

            τn_hi, τn_lo = is_action ? (τ_act_hi, τ_act_lo) : (is_knot ? (τ_knot_hi, τ_knot_lo) : (τ_min_hi, τ_min_lo))
            t_next_exact = is_action ? acts[act_idx].time :
                           (is_knot ? knot_orig : _t_abs_from_dd(t0, t_orig, t1, T_end_hi, T_end_lo, τn_hi, τn_lo, t_sub_bf))

            if census_timing === :pre_action
                emit_save_up_to!(τn_hi, τn_lo, true, c_rate, state_ci)
            elseif _dd_gt(τn_hi, τn_lo, τ_hi, τ_lo)
                emit_save_up_to!(τn_hi, τn_lo, false, c_rate, state_ci)
            end

            # Advance integrated clocks over [τ, τn] with 106-bit TwoProd/TwoSum (X11, Y07, Z03)
            keep_crowding_seg = (is_knot || is_action) &&
                                (_supports_rel_dd(prob.crowding_integral) || prob.crowding_integral === nothing) &&
                                _dd_lt(τn_hi, τn_lo, T_end_hi, T_end_lo)
            if !keep_crowding_seg
                commit_crowding!(τn_hi, τn_lo, c_rate, state_ci)
            end
            if _dd_gt(τn_hi, τn_lo, τ_hi, τ_lo) && !is_sep && n_alive > 0
                @inbounds for i in eachindex(slots)
                    alive_mask[i] || continue
                    if !is_gen_birth_ref && !is_gen_birth_rate_seg
                        st_b_int = !(prob.birth_hazard isa AbstractIntrinsicHazard) ?
                                   _build_state_snapshot(slots, alive_mask, n_alive, t_cur, C_now_est, env) : nothing
                        ΔB_hi, ΔB_lo = if prob.birth_hazard isa AbstractIntrinsicHazard
                            _hazard_integral_rel_dd2(prob.birth_hazard, slots[i].mark, t_orig,
                                                     τ_hi, τ_lo, τn_hi, τn_lo, env, t_sub_bf)
                        else
                            _birth_hazard_integral_rel_dd2(prob.birth_hazard, slots[i], st_b_int, t_orig,
                                                           τ_hi, τ_lo, τn_hi, τn_lo, t_sub_bf)
                        end
                        H_birth_hi[i], H_birth_lo[i] = _dd_add(H_birth_hi[i], H_birth_lo[i], ΔB_hi, ΔB_lo)
                    end
                    if !is_gen_intr_ref
                        ΔH_hi, ΔH_lo = _hazard_integral_rel_dd2(prob.intrinsic_hazard, slots[i].mark, t_orig,
                                                                τ_hi, τ_lo, τn_hi, τn_lo, env, t_sub_bf)
                        H_intr_hi[i], H_intr_lo[i] = _dd_add(H_intr_hi[i], H_intr_lo[i], ΔH_hi, ΔH_lo)
                    end
                end
            end
            τ_hi, τ_lo = τn_hi, τn_lo
            t_exact_cur = t_next_exact
            t_now = t_next_exact

            if is_knot
                if is_sep && n_alive > 0 && !_birth_is_knot_invariant(prob)
                    C_k = _C_abs_at_cur(t_now)
                    maybe_rebase_epoch!(knot_orig)
                    has_future_duration_k = _dd_lt(τ_hi, τ_lo, T_end_hi, T_end_lo)
                    if has_future_duration_k
                        @inbounds for i in eachindex(slots)
                            alive_mask[i] || continue
                            if prob.birth_hazard === nothing
                                st_k = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_k, env)
                                bi_new = _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(slots[i]), st_k, t_now)), "birth_rate", t_now)
                                # Z03: Unchanged scalar birth rate across redundant knot preserves exact reference & deadline!
                                if bi_new == b_cached[i]
                                    continue
                                end
                                was_due_b = birth_hit[i] && _dd_le(τ_birth_dl_hi[i], τ_birth_dl_lo[i], τ_hi, τ_lo)
                                E_birth_rat[i] = t_sub_bf === nothing ? _advance_birth_residual_rat(
                                    prob, slots[i].mark, env, t_orig,
                                    τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                    E_birth_hi[i], E_birth_lo[i], E_birth_rat[i], b_cached[i], was_due_b
                                ) : nothing
                                E_birth_hi[i], E_birth_lo[i] = _advance_birth_residual_dd(
                                    prob, slots[i], nothing, env, t_orig,
                                    τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                    E_birth_hi[i], E_birth_lo[i], b_cached[i], was_due_b, t_sub_bf, E_birth_rat[i]
                                )
                                τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                                b_cached[i] = bi_new
                                hb, tdb_hi, tdb_lo = _compute_birth_deadline_certified(prob, i, slots[i], nothing, n_alive, env, t_orig,
                                                                                       τ_hi, τ_lo, T_end_hi, T_end_lo,
                                                                                       E_birth_hi[i], E_birth_lo[i], E_birth_rat[i], bi_new, t_sub_bf)
                                if _positive_wait_collapsed(E_birth_hi[i], E_birth_lo[i], hb, tdb_hi, tdb_lo, τ_hi, τ_lo)
                                    rebase_sub_bf!()
                                    hb, tdb_hi, tdb_lo = _compute_birth_deadline_certified(prob, i, slots[i], nothing, n_alive, env, t_orig,
                                                                                           τ_hi, τ_lo, T_end_hi, T_end_lo,
                                                                                           E_birth_hi[i], E_birth_lo[i], E_birth_rat[i], bi_new, t_sub_bf)
                                end
                                birth_hit[i] = hb; τ_birth_dl_hi[i] = hb ? tdb_hi : Inf; τ_birth_dl_lo[i] = hb ? tdb_lo : 0.0
                            else
                                was_due_b = birth_hit[i] && _dd_le(τ_birth_dl_hi[i], τ_birth_dl_lo[i], τ_hi, τ_lo)
                                st_k1 = !(prob.birth_hazard isa AbstractIntrinsicHazard) ?
                                        _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_k, env) : nothing
                                E_birth_rat[i] = t_sub_bf === nothing ? _advance_birth_residual_rat(
                                    prob, slots[i].mark, env, t_orig,
                                    τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                    E_birth_hi[i], E_birth_lo[i], E_birth_rat[i], 0.0, was_due_b
                                ) : nothing
                                E_birth_hi[i], E_birth_lo[i] = _advance_birth_residual_dd(
                                    prob, slots[i], st_k1, env, t_orig,
                                    τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                    E_birth_hi[i], E_birth_lo[i], 0.0, was_due_b, t_sub_bf, E_birth_rat[i]
                                )
                                τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                                st_k2 = !(prob.birth_hazard isa AbstractIntrinsicHazard) ?
                                        _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_k, env) : nothing
                                hb, tdb_hi, tdb_lo = _compute_birth_deadline_certified(prob, i, slots[i], st_k2, n_alive, env, t_orig,
                                                                                       τ_hi, τ_lo, T_end_hi, T_end_lo,
                                                                                       E_birth_hi[i], E_birth_lo[i], E_birth_rat[i], 0.0, t_sub_bf)
                                if _positive_wait_collapsed(E_birth_hi[i], E_birth_lo[i], hb, tdb_hi, tdb_lo, τ_hi, τ_lo)
                                    rebase_sub_bf!()
                                    hb, tdb_hi, tdb_lo = _compute_birth_deadline_certified(prob, i, slots[i], st_k2, n_alive, env, t_orig,
                                                                                           τ_hi, τ_lo, T_end_hi, T_end_lo,
                                                                                           E_birth_hi[i], E_birth_lo[i], E_birth_rat[i], 0.0, t_sub_bf)
                                end
                                birth_hit[i] = hb; τ_birth_dl_hi[i] = hb ? tdb_hi : Inf; τ_birth_dl_lo[i] = hb ? tdb_lo : 0.0
                            end
                        end
                    else
                        # Y16 / Z01 / C02: Terminal knot — never call future birth_rate, preserve certified exhausted deadlines at τ
                        @inbounds for i in eachindex(slots)
                            alive_mask[i] || continue
                            was_due_b = birth_hit[i] && _dd_le(τ_birth_dl_hi[i], τ_birth_dl_lo[i], τ_hi, τ_lo)
                            st_kt = (prob.birth_hazard !== nothing && !(prob.birth_hazard isa AbstractIntrinsicHazard)) ?
                                    _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_k, env) : nothing
                            E_birth_rat[i] = t_sub_bf === nothing ? _advance_birth_residual_rat(
                                prob, slots[i].mark, env, t_orig,
                                τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                E_birth_hi[i], E_birth_lo[i], E_birth_rat[i], b_cached[i], was_due_b
                            ) : nothing
                            E_birth_hi[i], E_birth_lo[i] = _advance_birth_residual_dd(
                                prob, slots[i], st_kt, env, t_orig,
                                τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                E_birth_hi[i], E_birth_lo[i], b_cached[i], was_due_b, t_sub_bf, E_birth_rat[i]
                            )
                            τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                            exh = (E_birth_hi[i] < 0.0 || (E_birth_hi[i] == 0.0 && E_birth_lo[i] <= 0.0))
                            birth_hit[i] = exh; τ_birth_dl_hi[i] = exh ? τ_hi : Inf; τ_birth_dl_lo[i] = exh ? τ_lo : 0.0
                        end
                    end
                else
                    maybe_rebase_epoch!(knot_orig)
                end
                continue
            end

            if is_action
                old_env = _detach_val(env)
                n_alive_pre_act = n_alive
                c_rate_pre_act = c_seg_rate
                coincident_knot = clocks_initialized && _has_user_knot_at_rel_dd(prob.hazard_knots_fn, old_env, t_orig, τ_hi, τ_lo, t_sub_bf)
                inv_births = coincident_knot && !_birth_is_knot_invariant(prob)
                inv_intr = false
                j_end = act_idx
                t_act_batch = acts[act_idx].time
                while j_end <= n_acts && acts[j_end].time == t_act_batch
                    inv = acts[j_end].invalidates
                    if (inv === :all || inv === :births) && !_birth_is_constant_builtin(prob)
                        inv_births = true
                    end
                    if (inv === :all || inv === :intrinsic) && !(prob.intrinsic_hazard isa ConstantHazard)
                        inv_intr = true
                    end
                    j_end += 1
                end

                # Pre-action subtraction ONLY for custom non-AbstractIntrinsicHazard birth_hazard (needs pre-action slots snapshot)
                custom_bh_pre = (is_sep && clocks_initialized && inv_births &&
                                 prob.birth_hazard !== nothing && !(prob.birth_hazard isa AbstractIntrinsicHazard))
                if custom_bh_pre
                    C_pre_b = _C_abs_at_cur(t_now, n_alive_pre_act, old_env)
                    @inbounds for i in eachindex(slots)
                        alive_mask[i] || continue
                        was_due_b = birth_hit[i] && _dd_le(τ_birth_dl_hi[i], τ_birth_dl_lo[i], τ_hi, τ_lo)
                        st_old_b = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_pre_b, old_env)
                        E_birth_hi[i], E_birth_lo[i] = _advance_birth_residual_dd(
                            prob, slots[i], st_old_b, old_env, t_orig,
                            τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                            E_birth_hi[i], E_birth_lo[i], 0.0, was_due_b, t_sub_bf
                        )
                        τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                    end
                end

                # X02 / X04: Rebase epoch origin before introducing new individuals at t_act_batch
                maybe_rebase_epoch!(t_act_batch)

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
                            culled = false
                            for pred in ctx._cull_preds
                                if pred(_detach_record(rec))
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
                                any_removal = true
                                push!(free_slots, i)
                                if events_out !== nothing
                                    push!(events_out, EventRecord{ID, M}(t_now, :cull, rec.id, rec.parent1, rec.parent2,
                                                                         rec.birth_count, n_before_cull, n_alive, act.id, deepcopy(rec.mark)))
                                end
                                if lifecycle_out !== nothing
                                    push!(lifecycle_out, (:removal, rec.id, rec.parent1, rec.parent2, t_now))
                                end
                                if lifecycle_dd_out !== nothing
                                    push!(lifecycle_dd_out, (:removal, rec.id, _cur_exact_ts(t_orig, t_sub_bf, τ_hi, τ_lo)))
                                end
                            end
                        end
                    end
                    if !isempty(ctx._added_marks)
                        # B01 / B03: Always initialize introduced thresholds relative to ACTUAL current C_rel (never 0 while C_rel != 0)
                        C_rel_now_hi, C_rel_now_lo, C_rel_now_rat = if _dd_gt(τ_hi, τ_lo, τ_c_base_hi, τ_c_base_lo)
                            dC_in_hi, dC_in_lo = _crowding_step_delta_dd(prob, nothing, n_alive_pre_act, old_env, c_rate_pre_act,
                                                                         t_orig, τ_c_base_hi, τ_c_base_lo, τ_hi, τ_lo, t_sub_bf)
                            nh, nl = _dd_add(C_rel_hi, C_rel_lo, dC_in_hi, dC_in_lo)
                            nr = if C_rel_rat !== nothing && t_sub_bf === nothing
                                dr = _crowding_delta_rat(prob, n_alive_pre_act, old_env, c_rate_pre_act, t_orig, τ_c_base_hi, τ_c_base_lo, τ_hi, τ_lo)
                                dr === nothing ? nothing : (C_rel_rat + dr)
                            else
                                nothing
                            end
                            (nh, nl, nr)
                        else
                            (C_rel_hi, C_rel_lo, C_rel_rat)
                        end
                        for (intro_ord, (mk, fid)) in enumerate(ctx._added_marks)
                            ck = fid === nothing ? _action_intro_lineage_key(act.id, id_occ, intro_ord) : founder_lineage_key(fid)
                            cid = _make_child_id(ID, ck, next_id_ref)
                            _register_identity!(seen_ids, seen_keys, cid, ck, "Action `$(act.id)`", t_now)
                            lp = track_lineage_paths ? (fid === nothing ? (-Int128(act_idx), Int[intro_ord]) : (Int128(fid), Int[])) : nothing
                            rec_new = IndividualRecord{ID, M}(cid, ck, nothing, nothing, t_now, deepcopy(mk), 0, true, lp)
                            eb = draw_exp(noise, LANE_MARK_BIRTH, ck, 1)
                            ei = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, ck, 1)
                            ec_i = draw_exp(noise, LANE_MARK_DEATH_CROWDING, ck, 1)
                            tc_hi, tc_lo = _dd_add(C_rel_now_hi, C_rel_now_lo, ec_i, 0.0)
                            tc_r = (C_rel_now_rat !== nothing && C_rel_now_rat != 0) ? (C_rel_now_rat + Rational{BigInt}(ec_i)) : nothing
                            bts_n = _cur_exact_ts(t_orig, t_sub_bf, τ_hi, τ_lo)
                            idx_new = add_individual_slot!(rec_new, τ_hi, τ_lo, eb, ei, tc_hi, tc_lo, bts_n, tc_r)
                            push!(pending_intro_slots, (idx_new, gens[idx_new]))
                            n_alive += 1
                            if events_out !== nothing
                                push!(events_out, EventRecord{ID, M}(t_now, :introduction, cid, nothing, nothing,
                                                                     intro_ord, n_alive - 1, n_alive, act.id, deepcopy(mk)))
                            end
                            if lifecycle_out !== nothing
                                push!(lifecycle_out, (:introduction, cid, nothing, nothing, t_now))
                            end
                            if lifecycle_dd_out !== nothing
                                push!(lifecycle_dd_out, (:introduction, cid, bts_n))
                            end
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
                    _validate_runtime_custom_callable_knots(prob, t_now, t1, env)
                end

                # Z03 / A03 / A04 / A05 / B02: Commit crowding across action only if terminal, extinct, or effective crowding regime actually changed
                if _dd_gt(τ_hi, τ_lo, τ_c_base_hi, τ_c_base_lo)
                    c_changed_n = (n_alive != n_alive_pre_act) && (
                        (prob.crowding_integral === nothing && prob.crowding_rate isa LinearCrowdingRate) ||
                        (prob.crowding_integral isa QuadraticRampHazard &&
                         _safe_quad_trait(prob.crowding_integral.trait_of, n_alive) !=
                         _safe_quad_trait(prob.crowding_integral.trait_of, n_alive_pre_act))
                    )
                    c_changed_q = (prob.crowding_integral isa QuadraticRampHazard) &&
                                  (!clocks_initialized || !_quad_params_equal(prob.crowding_integral, old_env, env))
                    must_commit_c = !has_future_duration || n_alive == 0 || c_changed_n || c_changed_q
                    if must_commit_c
                        commit_crowding!(τ_hi, τ_lo, c_rate_pre_act, nothing, n_alive_pre_act, old_env)
                        if n_alive == 0
                            C_rel_hi = 0.0; C_rel_lo = 0.0; C_rel_rat = Rational{BigInt}(0)
                        end
                    end
                elseif n_alive == 0
                    C_rel_hi = 0.0; C_rel_lo = 0.0; C_rel_rat = Rational{BigInt}(0)
                end

                # Z01 / Z03 / A04 / A05 / B03: Reconcile deferred pre-action residuals only when active epoch existed and hazard changed (or terminal GeneralClock)
                intro_slot_set = isempty(pending_intro_slots) ? nothing : Set{Int}(s for (s, _) in pending_intro_slots)
                same_q_b = clocks_initialized && (prob.birth_hazard isa QuadraticRampHazard) && has_future_duration &&
                           _quad_params_equal(prob.birth_hazard, old_env, env)
                same_q_i = clocks_initialized && (prob.intrinsic_hazard isa QuadraticRampHazard) && has_future_duration &&
                           _quad_params_equal(prob.intrinsic_hazard, old_env, env)
                inv_births_eff = inv_births && !same_q_b
                inv_intr_eff = inv_intr && !same_q_i

                reconcile_gen_b = is_gen_birth_ref && clocks_initialized && (inv_births_eff || !has_future_duration)
                reconcile_gen_i = is_gen_intr_ref && clocks_initialized && (inv_intr_eff || !has_future_duration)

                if (((is_sep && clocks_initialized && inv_births_eff && !custom_bh_pre) || reconcile_gen_b) &&
                    (prob.birth_hazard !== nothing || !has_future_duration))
                    @inbounds for i in eachindex(slots)
                        alive_mask[i] || continue
                        (intro_slot_set !== nothing && (i in intro_slot_set)) && continue
                        was_due_b = is_sep && birth_hit[i] && _dd_le(τ_birth_dl_hi[i], τ_birth_dl_lo[i], τ_hi, τ_lo)
                        E_birth_rat[i] = t_sub_bf === nothing ? _advance_birth_residual_rat(
                            prob, slots[i].mark, old_env, t_orig,
                            τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                            E_birth_hi[i], E_birth_lo[i], E_birth_rat[i], b_cached[i], was_due_b
                        ) : nothing
                        E_birth_hi[i], E_birth_lo[i] = _advance_birth_residual_dd(
                            prob, slots[i], nothing, old_env, t_orig,
                            τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                            E_birth_hi[i], E_birth_lo[i], b_cached[i], was_due_b, t_sub_bf, E_birth_rat[i]
                        )
                        τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                    end
                end
                if (is_sep && clocks_initialized && inv_intr_eff) || reconcile_gen_i
                    @inbounds for i in eachindex(slots)
                        alive_mask[i] || continue
                        (intro_slot_set !== nothing && (i in intro_slot_set)) && continue
                        was_due_i = is_sep && intr_hit[i] && _dd_le(τ_intr_dl_hi[i], τ_intr_dl_lo[i], τ_hi, τ_lo)
                        E_intr_rat[i] = t_sub_bf === nothing ? _advance_intr_residual_rat(
                            prob.intrinsic_hazard, slots[i].mark, old_env, t_orig,
                            τ_ref_intr_hi[i], τ_ref_intr_lo[i], τ_hi, τ_lo,
                            E_intr_hi[i], E_intr_lo[i], E_intr_rat[i], was_due_i
                        ) : nothing
                        E_intr_hi[i], E_intr_lo[i] = _advance_intr_residual_dd(
                            prob.intrinsic_hazard, slots[i].mark, old_env, t_orig,
                            τ_ref_intr_hi[i], τ_ref_intr_lo[i], τ_hi, τ_lo,
                            E_intr_hi[i], E_intr_lo[i], was_due_i, t_sub_bf, E_intr_rat[i]
                        )
                        τ_ref_intr_hi[i] = τ_hi; τ_ref_intr_lo[i] = τ_lo
                    end
                end

                if !clocks_initialized
                    has_future_duration && _init_separable_clocks!(τ_hi, τ_lo, t_now)
                elseif is_sep && n_alive > 0 && has_future_duration
                    C_post = _C_abs_at_cur(t_now)
                    if inv_births_eff
                        @inbounds for i in eachindex(slots)
                            alive_mask[i] || continue
                            is_new_i = (intro_slot_set !== nothing && (i in intro_slot_set))
                            if prob.birth_hazard === nothing
                                bi_new = if prob.birth_rate isa ConstantBirthRate
                                    prob.birth_rate.rate
                                else
                                    st_p = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_post, env)
                                    _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(slots[i]), st_p, t_now)), "birth_rate", t_now)
                                end
                                # Z03: Unchanged scalar birth rate across no-op action keeps exact reference & deadline!
                                if !is_new_i && bi_new == b_cached[i]
                                    continue
                                end
                                if !is_new_i
                                    was_due_b = birth_hit[i] && _dd_le(τ_birth_dl_hi[i], τ_birth_dl_lo[i], τ_hi, τ_lo)
                                    E_birth_rat[i] = t_sub_bf === nothing ? _advance_birth_residual_rat(
                                        prob, slots[i].mark, old_env, t_orig,
                                        τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                        E_birth_hi[i], E_birth_lo[i], E_birth_rat[i], b_cached[i], was_due_b
                                    ) : nothing
                                    E_birth_hi[i], E_birth_lo[i] = _advance_birth_residual_dd(
                                        prob, slots[i], nothing, old_env, t_orig,
                                        τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                        E_birth_hi[i], E_birth_lo[i], b_cached[i], was_due_b, t_sub_bf, E_birth_rat[i]
                                    )
                                    τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                                end
                                b_cached[i] = bi_new
                                hb, tdb_hi, tdb_lo = _compute_birth_deadline_certified(prob, i, slots[i], nothing, n_alive, env, t_orig,
                                                                                       τ_ref_birth_hi[i], τ_ref_birth_lo[i],
                                                                                       T_end_hi, T_end_lo, E_birth_hi[i], E_birth_lo[i], E_birth_rat[i], bi_new, t_sub_bf)
                                if _positive_wait_collapsed(E_birth_hi[i], E_birth_lo[i], hb, tdb_hi, tdb_lo, τ_hi, τ_lo)
                                    rebase_sub_bf!()
                                    hb, tdb_hi, tdb_lo = _compute_birth_deadline_certified(prob, i, slots[i], nothing, n_alive, env, t_orig,
                                                                                           τ_ref_birth_hi[i], τ_ref_birth_lo[i],
                                                                                           T_end_hi, T_end_lo, E_birth_hi[i], E_birth_lo[i], E_birth_rat[i], bi_new, t_sub_bf)
                                end
                                birth_hit[i] = hb; τ_birth_dl_hi[i] = hb ? tdb_hi : Inf; τ_birth_dl_lo[i] = hb ? tdb_lo : 0.0
                            else
                                b_cached[i] = 0.0
                                st_p = !(prob.birth_hazard isa AbstractIntrinsicHazard) ?
                                       _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_post, env) : nothing
                                hb, tdb_hi, tdb_lo = _compute_birth_deadline_certified(prob, i, slots[i], st_p, n_alive, env, t_orig,
                                                                                       τ_ref_birth_hi[i], τ_ref_birth_lo[i],
                                                                                       T_end_hi, T_end_lo, E_birth_hi[i], E_birth_lo[i], E_birth_rat[i], 0.0, t_sub_bf)
                                if _positive_wait_collapsed(E_birth_hi[i], E_birth_lo[i], hb, tdb_hi, tdb_lo, τ_hi, τ_lo)
                                    rebase_sub_bf!()
                                    hb, tdb_hi, tdb_lo = _compute_birth_deadline_certified(prob, i, slots[i], st_p, n_alive, env, t_orig,
                                                                                           τ_ref_birth_hi[i], τ_ref_birth_lo[i],
                                                                                           T_end_hi, T_end_lo, E_birth_hi[i], E_birth_lo[i], E_birth_rat[i], 0.0, t_sub_bf)
                                end
                                birth_hit[i] = hb; τ_birth_dl_hi[i] = hb ? tdb_hi : Inf; τ_birth_dl_lo[i] = hb ? tdb_lo : 0.0
                            end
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
                                st_p = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_post, env)
                                _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(r_n), st_p, t_now)), "birth_rate", t_now)
                            end
                            b_cached[idx_new] = bi
                            st_bh = (prob.birth_hazard !== nothing && !(prob.birth_hazard isa AbstractIntrinsicHazard)) ?
                                    _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_post, env) : nothing
                            hb, tdb_hi, tdb_lo = _compute_birth_deadline_certified(prob, idx_new, r_n, st_bh, n_alive, env, t_orig,
                                                                                   τ_hi, τ_lo, T_end_hi, T_end_lo,
                                                                                   E_birth_hi[idx_new], E_birth_lo[idx_new], E_birth_rat[idx_new], bi, t_sub_bf)
                            if _positive_wait_collapsed(E_birth_hi[idx_new], E_birth_lo[idx_new], hb, tdb_hi, tdb_lo, τ_hi, τ_lo)
                                rebase_sub_bf!()
                                hb, tdb_hi, tdb_lo = _compute_birth_deadline_certified(prob, idx_new, r_n, st_bh, n_alive, env, t_orig,
                                                                                       τ_hi, τ_lo, T_end_hi, T_end_lo,
                                                                                       E_birth_hi[idx_new], E_birth_lo[idx_new], E_birth_rat[idx_new], bi, t_sub_bf)
                            end
                            birth_hit[idx_new] = hb; τ_birth_dl_hi[idx_new] = hb ? tdb_hi : Inf; τ_birth_dl_lo[idx_new] = hb ? tdb_lo : 0.0
                        end
                    end

                    if inv_intr_eff
                        @inbounds for i in eachindex(slots)
                            alive_mask[i] || continue
                            hi, tdi_hi, tdi_lo = _compute_intr_deadline_certified(prob, i, slots[i].mark, n_alive, env, t_orig,
                                                                                  τ_ref_intr_hi[i], τ_ref_intr_lo[i],
                                                                                  T_end_hi, T_end_lo, E_intr_hi[i], E_intr_lo[i], E_intr_rat[i], t_sub_bf)
                            if _positive_wait_collapsed(E_intr_hi[i], E_intr_lo[i], hi, tdi_hi, tdi_lo, τ_hi, τ_lo)
                                rebase_sub_bf!()
                                hi, tdi_hi, tdi_lo = _compute_intr_deadline_certified(prob, i, slots[i].mark, n_alive, env, t_orig,
                                                                                      τ_ref_intr_hi[i], τ_ref_intr_lo[i],
                                                                                      T_end_hi, T_end_lo, E_intr_hi[i], E_intr_lo[i], E_intr_rat[i], t_sub_bf)
                            end
                            intr_hit[i] = hi; τ_intr_dl_hi[i] = hi ? tdi_hi : Inf; τ_intr_dl_lo[i] = hi ? tdi_lo : 0.0
                        end
                    elseif !isempty(pending_intro_slots)
                        for (idx_new, g_new) in pending_intro_slots
                            (alive_mask[idx_new] && gens[idx_new] == g_new) || continue
                            hi, tdi_hi, tdi_lo = _invert_hazard_rel_dd2(prob.intrinsic_hazard, slots[idx_new].mark, t_orig,
                                                                        τ_hi, τ_lo, T_end_hi, T_end_lo, E_intr_hi[idx_new], E_intr_lo[idx_new], env, t_sub_bf)
                            if _positive_wait_collapsed(E_intr_hi[idx_new], E_intr_lo[idx_new], hi, tdi_hi, tdi_lo, τ_hi, τ_lo)
                                rebase_sub_bf!()
                                hi, tdi_hi, tdi_lo = _invert_hazard_rel_dd2(prob.intrinsic_hazard, slots[idx_new].mark, t_orig,
                                                                            τ_hi, τ_lo, T_end_hi, T_end_lo, E_intr_hi[idx_new], E_intr_lo[idx_new], env, t_sub_bf)
                            end
                            intr_hit[idx_new] = hi; τ_intr_dl_hi[idx_new] = hi ? tdi_hi : Inf; τ_intr_dl_lo[idx_new] = hi ? tdi_lo : 0.0
                        end
                    end
                elseif is_sep && n_alive > 0 && !has_future_duration
                    # Y06 / Z01: Terminal action — preserve already-exhausted deadlines at τ without calling future rates
                    if inv_births_eff
                        @inbounds for i in eachindex(slots)
                            alive_mask[i] || continue
                            exh = (E_birth_hi[i] < 0.0 || (E_birth_hi[i] == 0.0 && E_birth_lo[i] <= 0.0))
                            birth_hit[i] = exh; τ_birth_dl_hi[i] = exh ? τ_hi : Inf; τ_birth_dl_lo[i] = exh ? τ_lo : 0.0
                        end
                    end
                    if inv_intr_eff
                        @inbounds for i in eachindex(slots)
                            alive_mask[i] || continue
                            exh = (E_intr_hi[i] < 0.0 || (E_intr_hi[i] == 0.0 && E_intr_lo[i] <= 0.0))
                            intr_hit[i] = exh; τ_intr_dl_hi[i] = exh ? τ_hi : Inf; τ_intr_dl_lo[i] = exh ? τ_lo : 0.0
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
                any_removal = true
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
                if lifecycle_dd_out !== nothing
                    push!(lifecycle_dd_out, (:removal, rec.id, _cur_exact_ts(t_orig, t_sub_bf, τ_hi, τ_lo)))
                end
                rebase_crowding_clock!()
            else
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
                E_birth_hi[best_slot] = eb_next; E_birth_lo[best_slot] = 0.0; E_birth_rat[best_slot] = nothing
                H_birth_hi[best_slot] = 0.0; H_birth_lo[best_slot] = 0.0
                b_seg_active[best_slot] = false
                if is_sep
                    # X19 / Z07: Fresh isolated snapshot only for non-built-in birth_hazard
                    st_p = (prob.birth_hazard !== nothing && !(prob.birth_hazard isa AbstractIntrinsicHazard)) ?
                           _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env) : nothing
                    hb_p, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, rec, st_p, env, t_orig,
                                                                          τ_hi, τ_lo, T_end_hi, T_end_lo, eb_next, 0.0, b_cached[best_slot], t_sub_bf)
                    if _positive_wait_collapsed(eb_next, 0.0, hb_p, tdb_hi, tdb_lo, τ_hi, τ_lo)
                        rebase_sub_bf!()
                        hb_p, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, rec, st_p, env, t_orig,
                                                                              τ_hi, τ_lo, T_end_hi, T_end_lo, eb_next, 0.0, b_cached[best_slot], t_sub_bf)
                    end
                    birth_hit[best_slot] = hb_p; τ_birth_dl_hi[best_slot] = hb_p ? tdb_hi : Inf; τ_birth_dl_lo[best_slot] = hb_p ? tdb_lo : 0.0
                end
                if child_mark !== nothing
                    cm = convert(M, deepcopy(child_mark))
                    cid = _make_child_id(ID, child_key, next_id_ref)
                    _register_identity!(seen_ids, seen_keys, cid, child_key, "Birth", t_now)
                    p2_id = mate_rec === nothing ? nothing : mate_rec.id
                    p2_id !== nothing && (has_biparental = true)
                    lp = if track_lineage_paths && rec.lineage_path !== nothing
                        (rec.lineage_path[1], vcat(rec.lineage_path[2], opp))
                    else
                        nothing
                    end
                    child_rec = IndividualRecord{ID, M}(cid, child_key, rec.id, p2_id, t_now, cm, 0, true, lp)
                    eb_c = draw_exp(noise, LANE_MARK_BIRTH, child_key, 1)
                    ei_c = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, child_key, 1)
                    ec_c = draw_exp(noise, LANE_MARK_DEATH_CROWDING, child_key, 1)
                    tc_hi, tc_lo = _dd_add(C_rel_hi, C_rel_lo, ec_c, 0.0)
                    tc_r = (C_rel_rat !== nothing && C_rel_rat != 0) ? (C_rel_rat + Rational{BigInt}(ec_c)) : nothing
                    bts_c = _cur_exact_ts(t_orig, t_sub_bf, τ_hi, τ_lo)
                    idx_c = add_individual_slot!(child_rec, τ_hi, τ_lo, eb_c, ei_c, tc_hi, tc_lo, bts_c, tc_r)
                    n_alive += 1
                    if is_sep && _dd_lt(τ_hi, τ_lo, T_end_hi, T_end_lo)
                        bi_c = if prob.birth_hazard !== nothing
                            0.0
                        elseif prob.birth_rate isa ConstantBirthRate
                            prob.birth_rate.rate
                        else
                            st_c = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env)
                            _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(child_rec), st_c, t_now)), "birth_rate", t_now)
                        end
                        b_cached[idx_c] = bi_c
                        st_ch = (prob.birth_hazard !== nothing && !(prob.birth_hazard isa AbstractIntrinsicHazard)) ?
                                _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env) : nothing
                        hb_c, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, child_rec, st_ch, env, t_orig,
                                                                              τ_hi, τ_lo, T_end_hi, T_end_lo, eb_c, 0.0, bi_c, t_sub_bf)
                        hi_c, tdi_hi, tdi_lo = _invert_hazard_rel_dd2(prob.intrinsic_hazard, child_rec.mark, t_orig,
                                                                      τ_hi, τ_lo, T_end_hi, T_end_lo, ei_c, 0.0, env, t_sub_bf)
                        if _positive_wait_collapsed(eb_c, 0.0, hb_c, tdb_hi, tdb_lo, τ_hi, τ_lo) ||
                           _positive_wait_collapsed(ei_c, 0.0, hi_c, tdi_hi, tdi_lo, τ_hi, τ_lo)
                            rebase_sub_bf!()
                            hb_c, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, child_rec, st_ch, env, t_orig,
                                                                                  τ_hi, τ_lo, T_end_hi, T_end_lo, eb_c, 0.0, bi_c, t_sub_bf)
                            hi_c, tdi_hi, tdi_lo = _invert_hazard_rel_dd2(prob.intrinsic_hazard, child_rec.mark, t_orig,
                                                                          τ_hi, τ_lo, T_end_hi, T_end_lo, ei_c, 0.0, env, t_sub_bf)
                        end
                        birth_hit[idx_c] = hb_c; τ_birth_dl_hi[idx_c] = hb_c ? tdb_hi : Inf; τ_birth_dl_lo[idx_c] = hb_c ? tdb_lo : 0.0
                        intr_hit[idx_c] = hi_c; τ_intr_dl_hi[idx_c] = hi_c ? tdi_hi : Inf; τ_intr_dl_lo[idx_c] = hi_c ? tdi_lo : 0.0
                    end
                    if events_out !== nothing
                        push!(events_out, EventRecord{ID, M}(t_now, :birth, cid, rec.id, p2_id,
                                                             opp, pre_n, n_alive, :birth, deepcopy(cm)))
                    end
                    if pedigree_out !== nothing
                        push!(pedigree_out, PedigreeEdge{ID}(cid, rec.id, p2_id, t_now, opp))
                    end
                    if lifecycle_dd_out !== nothing
                        push!(lifecycle_dd_out, (:birth, cid, bts_c))
                    end
                end
            end
        end
    end

    t_reached = t_exact_cur
    t_reached_dd = _cur_exact_ts(t_orig, t_sub_bf, τ_hi, τ_lo)
    # Z08: Always preserve exact compensated birth timestamps for final living individuals
    lifecycle_dd_final = if lifecycle_dd_out !== nothing
        lifecycle_dd_out
    else
        Tuple{Symbol, ID, _ExactTS}[(:birth, slots[i].id, birth_ts_slot[i]) for i in eachindex(slots) if alive_mask[i]]
    end
    final_living = IndividualRecord{ID, M}[_detach_record(slots[i]) for i in eachindex(slots) if alive_mask[i]]
    sort!(final_living; by = r -> r.lineage)
    census_typed = isempty(census_raw) ? Any[] : identity.(census_raw)
    C_out = eltype(census_typed)
    return MarkedPopulationSolution{ID, M, C_out}(
        t_out, n_out, census_typed, events_out, final_living, pedigree_out,
        retcode, first_ext, n_events, prob.coupling_guarantee, prob.tspan,
        initial_founders_snap, t_reached, lifecycle_out, t_reached_complete,
        lifecycle_dd_final, t_reached_dd, has_biparental,
        any_removal && events_out === nothing && lifecycle_out === nothing,
    )
end

# ---------------------------------------------------------------------------
# Accelerated Heap Solver: MarkedHeapSolver (SK-02)
# ---------------------------------------------------------------------------

@inline function _peek_valid_heap!(heap::BinaryMinHeap{_MarkedHeapEntry},
                                   alive_mask::BitVector,
                                   gens::Vector{Int},
                                   slots::Vector{<:IndividualRecord})::Union{Nothing, _MarkedHeapEntry}
    while !isempty(heap)
        e = first(heap)
        if alive_mask[e.slot] && gens[e.slot] == e.gen && (e.opp < 0 || slots[e.slot].birth_count == e.opp)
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
                                   slots::Vector{<:IndividualRecord},
                                   cap_hi::Float64, cap_lo::Float64)
    empty!(buf)
    while !isempty(heap)
        e = first(heap)
        if !(alive_mask[e.slot] && gens[e.slot] == e.gen && (e.opp < 0 || slots[e.slot].birth_count == e.opp))
            pop!(heap)
            continue
        end
        if _dd_le(e.key_hi, e.key_lo, cap_hi, cap_lo)
            push!(buf, pop!(heap))
        else
            break
        end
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
    t_orig = t0
    t_sub_bf::Union{Nothing, BigFloat} = nothing
    T_end_hi, T_end_lo = _dd_sub(t1, 0.0, t_orig, 0.0)
    save_ts = _resolve_saveat(saveat, t0, t1)
    n_save = length(save_ts)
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
    birth_ts_slot = Vector{_ExactTS}(undef, n_init)
    free_slots = Int[]

    τ_ref_birth_hi = zeros(Float64, n_init)
    τ_ref_birth_lo = zeros(Float64, n_init)
    b_rate_slot = zeros(Float64, n_init)
    E_birth_ref_hi = Vector{Float64}(undef, n_init)
    E_birth_ref_lo = zeros(Float64, n_init)
    E_birth_rat = Vector{Union{Nothing, Rational{BigInt}}}(undef, n_init)
    fill!(E_birth_rat, nothing)
    birth_hit = falses(n_init)
    τ_birth_dl_hi = fill(Inf, n_init)
    τ_birth_dl_lo = zeros(Float64, n_init)

    τ_ref_intr_hi = zeros(Float64, n_init)
    τ_ref_intr_lo = zeros(Float64, n_init)
    E_intr_ref_hi = Vector{Float64}(undef, n_init)
    E_intr_ref_lo = zeros(Float64, n_init)
    E_intr_rat = Vector{Union{Nothing, Rational{BigInt}}}(undef, n_init)
    fill!(E_intr_rat, nothing)
    intr_hit = falses(n_init)
    τ_intr_dl_hi = fill(Inf, n_init)
    τ_intr_dl_lo = zeros(Float64, n_init)

    T_crowd_hi = Vector{Float64}(undef, n_init)
    T_crowd_lo = zeros(Float64, n_init)
    T_crowd_rat = Vector{Union{Nothing, Rational{BigInt}}}(undef, n_init)
    fill!(T_crowd_rat, nothing)

    seen_ids = Set{ID}()
    seen_keys = Set{LineageKey}()
    next_id_ref = _init_id_counter(ID, founders)
    has_biparental = false
    any_removal = false
    for r in founders
        _register_identity!(seen_ids, seen_keys, r.id, r.lineage, "Initial founder", t0)
        r.parent2 !== nothing && (has_biparental = true)
    end

    n_alive = 0
    C_abs_hi, C_abs_lo = 0.0, 0.0
    C_rel_hi, C_rel_lo = 0.0, 0.0
    C_rel_rat::Union{Nothing, Rational{BigInt}} = Rational{BigInt}(0)
    τ_c_base_hi, τ_c_base_lo = 0.0, 0.0
    c_seg_active = false
    c_seg_rate = 0.0

    @inbounds for i in 1:n_init
        r = founders[i]
        slots[i] = r
        birth_ts_slot[i] = _ExactTS(r.birth_time)
        if r.alive
            alive_mask[i] = true
            n_alive += 1
        else
            push!(free_slots, i)
            E_birth_ref_hi[i] = Inf; E_intr_ref_hi[i] = Inf; T_crowd_hi[i] = Inf
        end
    end

    birth_heap = BinaryMinHeap{_MarkedHeapEntry}()
    intr_heap = BinaryMinHeap{_MarkedHeapEntry}()
    crowd_heap = BinaryMinHeap{_MarkedHeapEntry}()

    @inbounds for i in 1:n_init
        alive_mask[i] || continue
        r = slots[i]
        E_birth_ref_hi[i] = draw_exp(noise, LANE_MARK_BIRTH, r.lineage, r.birth_count + 1)
        E_birth_ref_lo[i] = 0.0
        E_intr_ref_hi[i] = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, r.lineage, 1)
        E_intr_ref_lo[i] = 0.0
        T_crowd_hi[i], T_crowd_lo[i] = _dd_add(C_rel_hi, C_rel_lo,
                                               draw_exp(noise, LANE_MARK_DEATH_CROWDING, r.lineage, 1), 0.0)
    end

    acts = MarkedAction[a for a in prob.actions if t0 <= a.time <= t1]
    n_acts = length(acts)
    act_idx = 1
    action_id_counts = Dict{Symbol, Int}()

    clocks_initialized = false
    function _init_heaps!(τ_hi_now::Float64, τ_lo_now::Float64, t_now::Float64)
        clocks_initialized && return nothing
        clocks_initialized = true
        _dd_cmp(τ_hi_now, τ_lo_now, T_end_hi, T_end_lo) >= 0 && return nothing
        C_now = C_abs_hi + C_abs_lo
        b_entries = _MarkedHeapEntry[]; i_entries = _MarkedHeapEntry[]; c_entries = _MarkedHeapEntry[]
        sizehint!(b_entries, n_alive); sizehint!(i_entries, n_alive); sizehint!(c_entries, n_alive)
        @inbounds for i in eachindex(slots)
            alive_mask[i] || continue
            r = slots[i]
            g = gens[i]
            bi = if prob.birth_hazard !== nothing
                0.0
            elseif prob.birth_rate isa ConstantBirthRate
                prob.birth_rate.rate
            else
                st_b = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_now, env)
                _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(r), st_b, t_now)), "birth_rate", t_now)
            end
            b_rate_slot[i] = bi
            st_bh = (prob.birth_hazard !== nothing && !(prob.birth_hazard isa AbstractIntrinsicHazard)) ?
                    _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_now, env) : nothing
            hb, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, r, st_bh, env, t_orig,
                                                                τ_ref_birth_hi[i], τ_ref_birth_lo[i],
                                                                T_end_hi, T_end_lo, E_birth_ref_hi[i], E_birth_ref_lo[i], bi, t_sub_bf)
            birth_hit[i] = hb; τ_birth_dl_hi[i] = hb ? tdb_hi : Inf; τ_birth_dl_lo[i] = hb ? tdb_lo : 0.0
            hb && push!(b_entries, _MarkedHeapEntry(tdb_hi, tdb_lo, r.lineage, i, g, r.birth_count))
            hi, tdi_hi, tdi_lo = _invert_hazard_rel_dd2(prob.intrinsic_hazard, r.mark, t_orig,
                                                        τ_ref_intr_hi[i], τ_ref_intr_lo[i],
                                                        T_end_hi, T_end_lo, E_intr_ref_hi[i], E_intr_ref_lo[i], env, t_sub_bf)
            intr_hit[i] = hi; τ_intr_dl_hi[i] = hi ? tdi_hi : Inf; τ_intr_dl_lo[i] = hi ? tdi_lo : 0.0
            hi && push!(i_entries, _MarkedHeapEntry(tdi_hi, tdi_lo, r.lineage, i, g, -1))
            push!(c_entries, _MarkedHeapEntry(T_crowd_hi[i], T_crowd_lo[i], r.lineage, i, g, -1))
        end
        birth_heap = BinaryMinHeap{_MarkedHeapEntry}(b_entries)
        intr_heap = BinaryMinHeap{_MarkedHeapEntry}(i_entries)
        crowd_heap = BinaryMinHeap{_MarkedHeapEntry}(c_entries)
        return nothing
    end

    events_out = save_events ? EventRecord{ID, M}[] : nothing
    pedigree_out = save_pedigree ? PedigreeEdge{ID}[] : nothing
    lifecycle_out = save_pedigree ? Tuple{Symbol, ID, Union{Nothing, ID}, Union{Nothing, ID}, Float64}[] : nothing
    lifecycle_dd_out = (save_pedigree || save_events) ? Tuple{Symbol, ID, _ExactTS}[] : nothing

    τ_hi, τ_lo = 0.0, 0.0
    t_exact_cur = t0
    first_ext::Union{Nothing, Float64} = n_alive == 0 ? t0 : nothing
    t_out = Float64[]
    n_out = Int[]
    census_raw = Any[]
    save_idx = 1

    # Y04: Rebase local sub-epoch origin into exact adaptive-precision BigFloat + bottom-up heap shift
    @noinline function rebase_sub_bf!(; rebuild_births::Bool = true, rebuild_intr::Bool = true)
        (τ_hi == 0.0 && τ_lo == 0.0) && return nothing
        s_hi, s_lo = τ_hi, τ_lo
        t_sub_bf = _advance_sub_bf(t_orig, t_sub_bf, s_hi, s_lo)
        C_rel_rat = nothing
        τ_hi, τ_lo = 0.0, 0.0
        T_end_hi, T_end_lo = _f64_rel_dd(t1, t_orig, t_sub_bf)
        τ_c_base_hi, τ_c_base_lo = _dd_sub(τ_c_base_hi, τ_c_base_lo, s_hi, s_lo)
        b_entries = (clocks_initialized && rebuild_births && n_alive > 0) ? _MarkedHeapEntry[] : nothing
        i_entries = (clocks_initialized && rebuild_intr && n_alive > 0) ? _MarkedHeapEntry[] : nothing
        b_entries !== nothing && sizehint!(b_entries, n_alive)
        i_entries !== nothing && sizehint!(i_entries, n_alive)
        @inbounds for i in eachindex(slots)
            alive_mask[i] || continue
            τ_ref_birth_hi[i], τ_ref_birth_lo[i] = _dd_sub(τ_ref_birth_hi[i], τ_ref_birth_lo[i], s_hi, s_lo)
            τ_ref_intr_hi[i], τ_ref_intr_lo[i] = _dd_sub(τ_ref_intr_hi[i], τ_ref_intr_lo[i], s_hi, s_lo)
            if birth_hit[i]
                τ_birth_dl_hi[i], τ_birth_dl_lo[i] = _dd_sub(τ_birth_dl_hi[i], τ_birth_dl_lo[i], s_hi, s_lo)
                b_entries !== nothing && push!(b_entries, _MarkedHeapEntry(τ_birth_dl_hi[i], τ_birth_dl_lo[i], slots[i].lineage, i, gens[i], slots[i].birth_count))
            end
            if intr_hit[i]
                τ_intr_dl_hi[i], τ_intr_dl_lo[i] = _dd_sub(τ_intr_dl_hi[i], τ_intr_dl_lo[i], s_hi, s_lo)
                i_entries !== nothing && push!(i_entries, _MarkedHeapEntry(τ_intr_dl_hi[i], τ_intr_dl_lo[i], slots[i].lineage, i, gens[i], -1))
            end
        end
        if b_entries !== nothing
            birth_heap = BinaryMinHeap{_MarkedHeapEntry}(b_entries)
        end
        if i_entries !== nothing
            intr_heap = BinaryMinHeap{_MarkedHeapEntry}(i_entries)
        end
        return nothing
    end

    # X02 / X04 / Y04: Rebase epoch origin t_orig to an exact scheduled action/knot timestamp + bottom-up O(S_alloc + N) heap shift
    function maybe_rebase_epoch!(t_new::Float64; rebuild_births::Bool = true, rebuild_intr::Bool = true)::Bool
        _should_rebase_epoch(t_new, t_orig, t1, τ_hi, τ_lo, n_alive, t_sub_bf) || return false
        s_hi, s_lo = _f64_rel_dd(t_new, t_orig, t_sub_bf)
        t_orig = t_new
        t_sub_bf = nothing
        τ_hi, τ_lo = 0.0, 0.0
        T_end_hi, T_end_lo = _dd_sub(t1, 0.0, t_orig, 0.0)
        τ_c_base_hi, τ_c_base_lo = _dd_sub(τ_c_base_hi, τ_c_base_lo, s_hi, s_lo)
        b_entries = (clocks_initialized && rebuild_births && n_alive > 0) ? _MarkedHeapEntry[] : nothing
        i_entries = (clocks_initialized && rebuild_intr && n_alive > 0) ? _MarkedHeapEntry[] : nothing
        b_entries !== nothing && sizehint!(b_entries, n_alive)
        i_entries !== nothing && sizehint!(i_entries, n_alive)
        @inbounds for i in eachindex(slots)
            alive_mask[i] || continue
            τ_ref_birth_hi[i], τ_ref_birth_lo[i] = _dd_sub(τ_ref_birth_hi[i], τ_ref_birth_lo[i], s_hi, s_lo)
            τ_ref_intr_hi[i], τ_ref_intr_lo[i] = _dd_sub(τ_ref_intr_hi[i], τ_ref_intr_lo[i], s_hi, s_lo)
            if birth_hit[i]
                τ_birth_dl_hi[i], τ_birth_dl_lo[i] = _dd_sub(τ_birth_dl_hi[i], τ_birth_dl_lo[i], s_hi, s_lo)
                b_entries !== nothing && push!(b_entries, _MarkedHeapEntry(τ_birth_dl_hi[i], τ_birth_dl_lo[i], slots[i].lineage, i, gens[i], slots[i].birth_count))
            end
            if intr_hit[i]
                τ_intr_dl_hi[i], τ_intr_dl_lo[i] = _dd_sub(τ_intr_dl_hi[i], τ_intr_dl_lo[i], s_hi, s_lo)
                i_entries !== nothing && push!(i_entries, _MarkedHeapEntry(τ_intr_dl_hi[i], τ_intr_dl_lo[i], slots[i].lineage, i, gens[i], -1))
            end
        end
        if b_entries !== nothing
            birth_heap = BinaryMinHeap{_MarkedHeapEntry}(b_entries)
        end
        if i_entries !== nothing
            intr_heap = BinaryMinHeap{_MarkedHeapEntry}(i_entries)
        end
        return true
    end

    function commit_crowding!(τ_to_hi::Float64, τ_to_lo::Float64,
                              c_r::Float64, st_c::Union{Nothing, MarkedPopulationState},
                              n_al::Int = n_alive, env_c = env)
        if _dd_gt(τ_to_hi, τ_to_lo, τ_c_base_hi, τ_c_base_lo)
            dC_hi, dC_lo = _crowding_step_delta_dd(prob, st_c, n_al, env_c, c_r, t_orig,
                                                   τ_c_base_hi, τ_c_base_lo, τ_to_hi, τ_to_lo, t_sub_bf)
            C_abs_hi, C_abs_lo = _dd_add(C_abs_hi, C_abs_lo, dC_hi, dC_lo)
            C_rel_hi, C_rel_lo = _dd_add(C_rel_hi, C_rel_lo, dC_hi, dC_lo)
            if C_rel_rat !== nothing && t_sub_bf === nothing
                if dC_hi != 0.0 || dC_lo != 0.0
                    dC_r = _crowding_delta_rat(prob, n_al, env_c, c_r, t_orig, τ_c_base_hi, τ_c_base_lo, τ_to_hi, τ_to_lo)
                    if dC_r === nothing
                        C_rel_rat = nothing
                    else
                        C_rel_rat += dC_r
                        _rat_size_ok(C_rel_rat) || (C_rel_rat = nothing)
                    end
                end
            else
                C_rel_rat = nothing
            end
        end
        τ_c_base_hi, τ_c_base_lo = τ_to_hi, τ_to_lo
        return nothing
    end

    function _C_abs_at_cur(t_now::Float64, n_al::Int = n_alive, env_c = env)::Float64
        if _dd_cmp(τ_c_base_hi, τ_c_base_lo, τ_hi, τ_lo) == 0
            return C_abs_hi + C_abs_lo
        end
        c_r_inv = if prob.crowding_integral !== nothing
            0.0
        elseif c_seg_active
            c_seg_rate
        elseif prob.crowding_rate isa ZeroCrowdingRate || n_al == 0
            0.0
        elseif prob.crowding_rate isa LinearCrowdingRate
            Float64(n_al) / prob.crowding_rate.K
        else
            0.0
        end
        dC_hi, dC_lo = _crowding_step_delta_dd(prob, nothing, n_al, env_c, c_r_inv, t_orig,
                                               τ_c_base_hi, τ_c_base_lo, τ_hi, τ_lo, t_sub_bf)
        s_hi, s_lo = _dd_add(C_abs_hi, C_abs_lo, dC_hi, dC_lo)
        return s_hi + s_lo
    end

    function emit_save_up_to!(τ_lim_hi::Float64, τ_lim_lo::Float64, inclusive::Bool,
                              c_rate_cur::Float64, state_for_ci::Union{Nothing, MarkedPopulationState})
        while save_idx <= n_save
            ts_k = save_ts[save_idx]
            sk_hi, sk_lo = _f64_rel_dd(ts_k, t_orig, t_sub_bf)
            cond = inclusive ? _dd_le(sk_hi, sk_lo, τ_lim_hi, τ_lim_lo) : _dd_lt(sk_hi, sk_lo, τ_lim_hi, τ_lim_lo)
            if cond
                dC_hi, dC_lo = _crowding_step_delta_dd(prob, state_for_ci, n_alive, env, c_rate_cur, t_orig,
                                                       τ_c_base_hi, τ_c_base_lo, sk_hi, sk_lo, t_sub_bf)
                Ck_hi, Ck_lo = _dd_add(C_abs_hi, C_abs_lo, dC_hi, dC_lo)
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

    # Periodic heap compaction using bottom-up O(S_alloc + N) heapify + periodic crowding-clock rebasing (V13, W10, W34, Y05, Y22)
    function compact_heaps_if_needed!()
        if n_alive == 0
            C_rel_hi, C_rel_lo = 0.0, 0.0
            C_rel_rat = Rational{BigInt}(0)
        elseif C_rel_hi > 1e6
            c_entries = _MarkedHeapEntry[]
            sizehint!(c_entries, n_alive)
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                T_crowd_hi[i], T_crowd_lo[i] = _dd_sub(T_crowd_hi[i], T_crowd_lo[i], C_rel_hi, C_rel_lo)
                if C_rel_rat !== nothing
                    tc_cur = T_crowd_rat[i] === nothing ? (Rational{BigInt}(T_crowd_hi[i]) + Rational{BigInt}(T_crowd_lo[i]) + C_rel_rat) : T_crowd_rat[i]
                    T_crowd_rat[i] = tc_cur - C_rel_rat
                else
                    T_crowd_rat[i] = nothing
                end
                push!(c_entries, _MarkedHeapEntry(T_crowd_hi[i], T_crowd_lo[i], slots[i].lineage, i, gens[i], -1))
            end
            C_rel_hi, C_rel_lo = 0.0, 0.0
            C_rel_rat !== nothing && (C_rel_rat = Rational{BigInt}(0))
            crowd_heap = BinaryMinHeap{_MarkedHeapEntry}(c_entries)
        end
        thresh = max(128, 4 * max(n_alive, 1))
        if length(birth_heap) > thresh
            b_entries = _MarkedHeapEntry[]
            sizehint!(b_entries, n_alive)
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                if birth_hit[i] && _dd_le(τ_birth_dl_hi[i], τ_birth_dl_lo[i], T_end_hi, T_end_lo)
                    push!(b_entries, _MarkedHeapEntry(τ_birth_dl_hi[i], τ_birth_dl_lo[i], slots[i].lineage, i, gens[i], slots[i].birth_count))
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
                    push!(i_entries, _MarkedHeapEntry(τ_intr_dl_hi[i], τ_intr_dl_lo[i], slots[i].lineage, i, gens[i], -1))
                end
            end
            intr_heap = BinaryMinHeap{_MarkedHeapEntry}(i_entries)
        end
        if length(crowd_heap) > thresh
            c_entries = _MarkedHeapEntry[]
            sizehint!(c_entries, n_alive)
            @inbounds for i in eachindex(slots)
                alive_mask[i] || continue
                push!(c_entries, _MarkedHeapEntry(T_crowd_hi[i], T_crowd_lo[i], slots[i].lineage, i, gens[i], -1))
            end
            crowd_heap = BinaryMinHeap{_MarkedHeapEntry}(c_entries)
        end
    end

    @inline function allocate_slot_only!(rec::IndividualRecord{ID, M},
                                         τ_now_hi::Float64, τ_now_lo::Float64,
                                         eb::Float64, ei::Float64,
                                         tc_hi::Float64, tc_lo::Float64,
                                         bts::_ExactTS,
                                         tc_rat::Union{Nothing, Rational{BigInt}} = nothing)::Int
        if !isempty(free_slots)
            s = pop!(free_slots)
            slots[s] = rec
            alive_mask[s] = true
            gens[s] += 1
            birth_ts_slot[s] = bts
            τ_ref_birth_hi[s] = τ_now_hi; τ_ref_birth_lo[s] = τ_now_lo
            b_rate_slot[s] = 0.0; E_birth_ref_hi[s] = eb; E_birth_ref_lo[s] = 0.0; E_birth_rat[s] = nothing
            birth_hit[s] = false; τ_birth_dl_hi[s] = Inf; τ_birth_dl_lo[s] = 0.0
            τ_ref_intr_hi[s] = τ_now_hi; τ_ref_intr_lo[s] = τ_now_lo
            E_intr_ref_hi[s] = ei; E_intr_ref_lo[s] = 0.0; E_intr_rat[s] = nothing; intr_hit[s] = false; τ_intr_dl_hi[s] = Inf; τ_intr_dl_lo[s] = 0.0
            T_crowd_hi[s] = tc_hi; T_crowd_lo[s] = tc_lo; T_crowd_rat[s] = tc_rat
            return s
        else
            push!(slots, rec); push!(alive_mask, true); push!(gens, 1); push!(birth_ts_slot, bts)
            push!(τ_ref_birth_hi, τ_now_hi); push!(τ_ref_birth_lo, τ_now_lo)
            push!(b_rate_slot, 0.0); push!(E_birth_ref_hi, eb); push!(E_birth_ref_lo, 0.0); push!(E_birth_rat, nothing)
            push!(birth_hit, false); push!(τ_birth_dl_hi, Inf); push!(τ_birth_dl_lo, 0.0)
            push!(τ_ref_intr_hi, τ_now_hi); push!(τ_ref_intr_lo, τ_now_lo)
            push!(E_intr_ref_hi, ei); push!(E_intr_ref_lo, 0.0); push!(E_intr_rat, nothing); push!(intr_hit, false); push!(τ_intr_dl_hi, Inf); push!(τ_intr_dl_lo, 0.0)
            push!(T_crowd_hi, tc_hi); push!(T_crowd_lo, tc_lo); push!(T_crowd_rat, tc_rat)
            return length(slots)
        end
    end

    function push_slot_heaps!(idx::Int, bi::Float64,
                              st_b::Union{Nothing, MarkedPopulationState})
        r = slots[idx]
        g = gens[idx]
        b_rate_slot[idx] = bi
        hb, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, r, st_b, env, t_orig,
                                                            τ_hi, τ_lo, T_end_hi, T_end_lo,
                                                            E_birth_ref_hi[idx], E_birth_ref_lo[idx], bi, t_sub_bf)
        hi, tdi_hi, tdi_lo = _invert_hazard_rel_dd2(prob.intrinsic_hazard, r.mark, t_orig,
                                                    τ_hi, τ_lo, T_end_hi, T_end_lo,
                                                    E_intr_ref_hi[idx], E_intr_ref_lo[idx], env, t_sub_bf)
        if _positive_wait_collapsed(E_birth_ref_hi[idx], E_birth_ref_lo[idx], hb, tdb_hi, tdb_lo, τ_hi, τ_lo) ||
           _positive_wait_collapsed(E_intr_ref_hi[idx], E_intr_ref_lo[idx], hi, tdi_hi, tdi_lo, τ_hi, τ_lo)
            rebase_sub_bf!()
            hb, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, r, st_b, env, t_orig,
                                                                τ_hi, τ_lo, T_end_hi, T_end_lo,
                                                                E_birth_ref_hi[idx], E_birth_ref_lo[idx], bi, t_sub_bf)
            hi, tdi_hi, tdi_lo = _invert_hazard_rel_dd2(prob.intrinsic_hazard, r.mark, t_orig,
                                                        τ_hi, τ_lo, T_end_hi, T_end_lo,
                                                        E_intr_ref_hi[idx], E_intr_ref_lo[idx], env, t_sub_bf)
        end
        birth_hit[idx] = hb; τ_birth_dl_hi[idx] = hb ? tdb_hi : Inf; τ_birth_dl_lo[idx] = hb ? tdb_lo : 0.0
        hb && push!(birth_heap, _MarkedHeapEntry(tdb_hi, tdb_lo, r.lineage, idx, g, r.birth_count))
        intr_hit[idx] = hi; τ_intr_dl_hi[idx] = hi ? tdi_hi : Inf; τ_intr_dl_lo[idx] = hi ? tdi_lo : 0.0
        hi && push!(intr_heap, _MarkedHeapEntry(tdi_hi, tdi_lo, r.lineage, idx, g, -1))
        push!(crowd_heap, _MarkedHeapEntry(T_crowd_hi[idx], T_crowd_lo[idx], r.lineage, idx, g, -1))
    end

    function rebuild_birth_heap_from_arrays!()
        b_entries = _MarkedHeapEntry[]
        sizehint!(b_entries, n_alive)
        @inbounds for i in eachindex(slots)
            alive_mask[i] || continue
            if birth_hit[i]
                push!(b_entries, _MarkedHeapEntry(τ_birth_dl_hi[i], τ_birth_dl_lo[i], slots[i].lineage, i, gens[i], slots[i].birth_count))
            end
        end
        birth_heap = BinaryMinHeap{_MarkedHeapEntry}(b_entries)
        return nothing
    end

    function rebuild_intr_heap_from_arrays!()
        i_entries = _MarkedHeapEntry[]
        sizehint!(i_entries, n_alive)
        @inbounds for i in eachindex(slots)
            alive_mask[i] || continue
            if intr_hit[i]
                push!(i_entries, _MarkedHeapEntry(τ_intr_dl_hi[i], τ_intr_dl_lo[i], slots[i].lineage, i, gens[i], -1))
            end
        end
        intr_heap = BinaryMinHeap{_MarkedHeapEntry}(i_entries)
        return nothing
    end

    n_events = 0
    retcode = SciMLBase.ReturnCode.Success
    t_reached_complete = true

    # X12 / X25 / Y05: Frozen simultaneous batch queue (compaction deferred until batch drains)
    batch_queue = _BatchMember[]
    batch_pos = 1
    pending_compaction = false

    pop_intr = _MarkedHeapEntry[]
    pop_crowd = _MarkedHeapEntry[]
    pop_birth = _MarkedHeapEntry[]

    # W15: Zero-length tspan with no actions needs no rate evaluation at all
    if _dd_le(T_end_hi, T_end_lo, 0.0, 0.0) && n_acts == 0
        emit_save_up_to!(0.0, 0.0, true, 0.0, nothing)
    else
        while true
            t_cur = t_exact_cur

            τ_act_hi, τ_act_lo = act_idx <= n_acts ? _f64_rel_dd(acts[act_idx].time, t_orig, t_sub_bf) : (Inf, 0.0)
            has_immediate_action = (act_idx <= n_acts && _dd_cmp(τ_act_hi, τ_act_lo, τ_hi, τ_lo) == 0)

            # X12 / Y05: Drain any remaining live member of the current frozen simultaneous batch
            if !has_immediate_action && batch_pos <= length(batch_queue)
                found_bm = false
                best_slot = 0
                best_rank = 99
                while batch_pos <= length(batch_queue)
                    bm = batch_queue[batch_pos]
                    if alive_mask[bm.slot] && gens[bm.slot] == bm.gen &&
                       (bm.rank != 3 || slots[bm.slot].birth_count == bm.birth_count)
                        found_bm = true
                        best_slot = bm.slot
                        best_rank = bm.rank
                        break
                    end
                    batch_pos += 1
                end
                if found_bm
                    if n_events >= alg.max_events
                        retcode = SciMLBase.ReturnCode.MaxIters
                        t_reached_complete = false
                        break
                    end
                    batch_pos += 1
                    batch_drained = batch_pos > length(batch_queue)
                    if batch_drained
                        empty!(batch_queue)
                        batch_pos = 1
                    end
                    t_now = t_exact_cur
                    if census_timing === :pre_action
                        emit_save_up_to!(τ_hi, τ_lo, true, 0.0, nothing)
                    end
                    n_events += 1
                    rec = slots[best_slot]
                    pre_n = n_alive
                    if best_rank == 1 || best_rank == 2
                        rec.alive = false
                        alive_mask[best_slot] = false
                        gens[best_slot] += 1
                        n_alive -= 1
                        any_removal = true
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
                        if lifecycle_dd_out !== nothing
                            push!(lifecycle_dd_out, (:removal, rec.id, _cur_exact_ts(t_orig, t_sub_bf, τ_hi, τ_lo)))
                        end
                        pending_compaction = true
                    else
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
                        E_birth_ref_hi[best_slot] = eb_next; E_birth_ref_lo[best_slot] = 0.0; E_birth_rat[best_slot] = nothing
                        # X19 / Z07: Fresh isolated snapshot only for non-built-in birth_hazard
                        st_p = (prob.birth_hazard !== nothing && !(prob.birth_hazard isa AbstractIntrinsicHazard)) ?
                               _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env) : nothing
                        hb_p, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, rec, st_p, env, t_orig,
                                                                              τ_hi, τ_lo, T_end_hi, T_end_lo, eb_next, 0.0, b_rate_slot[best_slot], t_sub_bf)
                        if _positive_wait_collapsed(eb_next, 0.0, hb_p, tdb_hi, tdb_lo, τ_hi, τ_lo)
                            rebase_sub_bf!()
                            hb_p, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, rec, st_p, env, t_orig,
                                                                                  τ_hi, τ_lo, T_end_hi, T_end_lo, eb_next, 0.0, b_rate_slot[best_slot], t_sub_bf)
                        end
                        birth_hit[best_slot] = hb_p; τ_birth_dl_hi[best_slot] = hb_p ? tdb_hi : Inf; τ_birth_dl_lo[best_slot] = hb_p ? tdb_lo : 0.0
                        hb_p && push!(birth_heap, _MarkedHeapEntry(tdb_hi, tdb_lo, rec.lineage, best_slot, gens[best_slot], rec.birth_count))
                        if child_mark !== nothing
                            cm = convert(M, deepcopy(child_mark))
                            cid = _make_child_id(ID, child_key, next_id_ref)
                            _register_identity!(seen_ids, seen_keys, cid, child_key, "Birth", t_now)
                            p2_id = mate_rec === nothing ? nothing : mate_rec.id
                            p2_id !== nothing && (has_biparental = true)
                            lp = if track_lineage_paths && rec.lineage_path !== nothing
                                (rec.lineage_path[1], vcat(rec.lineage_path[2], opp))
                            else
                                nothing
                            end
                            child_rec = IndividualRecord{ID, M}(cid, child_key, rec.id, p2_id, t_now, cm, 0, true, lp)
                            eb_c = draw_exp(noise, LANE_MARK_BIRTH, child_key, 1)
                            ei_c = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, child_key, 1)
                            ec_c = draw_exp(noise, LANE_MARK_DEATH_CROWDING, child_key, 1)
                            tc_hi, tc_lo = _dd_add(C_rel_hi, C_rel_lo, ec_c, 0.0)
                            tc_r = (C_rel_rat !== nothing && C_rel_rat != 0) ? (C_rel_rat + Rational{BigInt}(ec_c)) : nothing
                            bts_c = _cur_exact_ts(t_orig, t_sub_bf, τ_hi, τ_lo)
                            idx_c = allocate_slot_only!(child_rec, τ_hi, τ_lo, eb_c, ei_c, tc_hi, tc_lo, bts_c, tc_r)
                            n_alive += 1
                            if _dd_lt(τ_hi, τ_lo, T_end_hi, T_end_lo)
                                bi_c = if prob.birth_hazard !== nothing
                                    0.0
                                elseif prob.birth_rate isa ConstantBirthRate
                                    prob.birth_rate.rate
                                else
                                    st_c = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env)
                                    _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(child_rec), st_c, t_now)), "birth_rate", t_now)
                                end
                                st_ch = (prob.birth_hazard !== nothing && !(prob.birth_hazard isa AbstractIntrinsicHazard)) ?
                                        _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env) : nothing
                                push_slot_heaps!(idx_c, bi_c, st_ch)
                            end
                            if events_out !== nothing
                                push!(events_out, EventRecord{ID, M}(t_now, :birth, cid, rec.id, p2_id,
                                                                     opp, pre_n, n_alive, :birth, deepcopy(cm)))
                            end
                            if pedigree_out !== nothing
                                push!(pedigree_out, PedigreeEdge{ID}(cid, rec.id, p2_id, t_now, opp))
                            end
                            if lifecycle_dd_out !== nothing
                                push!(lifecycle_dd_out, (:birth, cid, bts_c))
                            end
                        end
                    end
                    if batch_drained && pending_compaction
                        pending_compaction = false
                        compact_heaps_if_needed!()
                    end
                    continue
                else
                    empty!(batch_queue)
                    batch_pos = 1
                    if pending_compaction
                        pending_compaction = false
                        compact_heaps_if_needed!()
                    end
                end
            elseif has_immediate_action
                empty!(batch_queue)
                batch_pos = 1
                if pending_compaction
                    pending_compaction = false
                    compact_heaps_if_needed!()
                end
            end

            if !clocks_initialized && !has_immediate_action
                _init_heaps!(τ_hi, τ_lo, t_cur)
                if _dd_lt(τ_hi, τ_lo, T_end_hi, T_end_lo)
                    _validate_runtime_custom_callable_knots(prob, t_cur, t1, env)
                end
            end

            if n_alive == 0
                first_ext === nothing && (first_ext = t_cur)
                C_rel_hi, C_rel_lo = 0.0, 0.0
                C_rel_rat = Rational{BigInt}(0)
                if act_idx > n_acts && _can_short_circuit_extinction(prob)
                    emit_save_up_to!(T_end_hi, T_end_lo, true, 0.0, nothing)
                    τ_hi, τ_lo = T_end_hi, T_end_lo
                    τ_c_base_hi, τ_c_base_lo = T_end_hi, T_end_lo
                    t_exact_cur = t1
                    break
                end
            end

            has_future_time = _dd_lt(τ_hi, τ_lo, T_end_hi, T_end_lo)
            has_knot, knot_orig, τ_knot_hi, τ_knot_lo = if has_immediate_action || !has_future_time
                (false, Inf, Inf, 0.0)
            else
                _next_user_knot_rel_dd(prob.hazard_knots_fn, env, t_orig, τ_hi, τ_lo, T_end_hi, T_end_lo, t_sub_bf)
            end

            τh_hi, τh_lo = T_end_hi, T_end_lo
            if act_idx <= n_acts && _dd_lt(τ_act_hi, τ_act_lo, τh_hi, τh_lo)
                τh_hi, τh_lo = τ_act_hi, τ_act_lo
            end
            if has_knot && _dd_lt(τ_knot_hi, τ_knot_lo, τh_hi, τh_lo)
                τh_hi, τh_lo = τ_knot_hi, τ_knot_lo
            end

            # X15 / Z03 / Z07: Fresh detached snapshot per independent crowding callback; preserve constant-rate crowding segments
            C_now_est = _C_abs_at_cur(t_cur)
            state_crowd = (!has_immediate_action && has_future_time && prob.crowding_integral !== nothing && !(prob.crowding_integral isa AbstractIntrinsicHazard)) ?
                          _build_state_snapshot(slots, alive_mask, n_alive, t_cur, C_now_est, env) : nothing
            c_rate = if has_immediate_action || !has_future_time || prob.crowding_integral !== nothing
                0.0
            elseif prob.crowding_rate isa ZeroCrowdingRate
                0.0
            elseif prob.crowding_rate isa LinearCrowdingRate
                n_alive == 0 ? 0.0 : _validate_nonneg_rate(Float64(n_alive) / prob.crowding_rate.K, "crowding_rate", t_cur)
            else
                st_cr = _build_state_snapshot(slots, alive_mask, n_alive, t_cur, C_now_est, env)
                _validate_nonneg_rate(Float64(prob.crowding_rate(st_cr, t_cur)), "crowding_rate", t_cur)
            end
            if !has_immediate_action && prob.crowding_integral === nothing
                if c_seg_active && _dd_gt(τ_hi, τ_lo, τ_c_base_hi, τ_c_base_lo) && (!has_future_time || c_rate != c_seg_rate)
                    commit_crowding!(τ_hi, τ_lo, c_seg_rate, nothing)
                    C_now_est = C_abs_hi + C_abs_lo
                end
                c_seg_active = has_future_time
                c_seg_rate = c_rate
            end

            τ_min_hi, τ_min_lo = Inf, 0.0
            τc_hi, τc_lo = Inf, 0.0
            e_crowd = nothing
            need_sub_rebase = false

            if !has_immediate_action && n_alive > 0
                e_intr = _peek_valid_heap!(intr_heap, alive_mask, gens, slots)
                e_crowd = _peek_valid_heap!(crowd_heap, alive_mask, gens, slots)
                e_birth = _peek_valid_heap!(birth_heap, alive_mask, gens, slots)

                τi_hi, τi_lo = if e_intr !== nothing && _dd_le(e_intr.key_hi, e_intr.key_lo, τh_hi, τh_lo)
                    _dd_lt(e_intr.key_hi, e_intr.key_lo, τ_hi, τ_lo) ? (τ_hi, τ_lo) : (e_intr.key_hi, e_intr.key_lo)
                else
                    (Inf, 0.0)
                end

                if e_crowd !== nothing
                    sl_c = e_crowd.slot
                    hit_c, dc_hi, dc_lo = _crowding_candidate_certified_rel_dd(
                        prob, state_crowd, sl_c, slots[sl_c].mark, n_alive, env, c_rate, t_orig,
                        τ_c_base_hi, τ_c_base_lo, τ_hi, τ_lo, τh_hi, τh_lo,
                        C_rel_hi, C_rel_lo, C_rel_rat, e_crowd.key_hi, e_crowd.key_lo, T_crowd_rat[sl_c], t_sub_bf
                    )
                    if _dd_cmp(τ_c_base_hi, τ_c_base_lo, τ_hi, τ_lo) == 0 &&
                       !(t_sub_bf === nothing && _is_crowd_rat_exhausted(C_rel_hi, C_rel_lo, C_rel_rat, e_crowd.key_hi, e_crowd.key_lo, T_crowd_rat[sl_c]))
                        rc_hi, rc_lo = _dd_sub(e_crowd.key_hi, e_crowd.key_lo, C_rel_hi, C_rel_lo)
                        if _positive_wait_collapsed(rc_hi, rc_lo, hit_c, dc_hi, dc_lo, τ_hi, τ_lo)
                            need_sub_rebase = true
                        end
                    end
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
            end

            if need_sub_rebase
                rebase_sub_bf!()
                continue
            end

            # B03 / B04: Exact deterministic boundary (action/knot) precedence against stochastic candidates within ~1e-24
            if t_sub_bf === nothing && isfinite(τ_min_hi)
                has_act_bnd = (act_idx <= n_acts) && _dd_le(τ_act_hi, τ_act_lo, T_end_hi, T_end_lo)
                has_knt_bnd = has_knot && _dd_le(τ_knot_hi, τ_knot_lo, T_end_hi, T_end_lo)
                if has_act_bnd || has_knt_bnd
                    τ_det_hi, τ_det_lo = if has_act_bnd && (!has_knt_bnd || _dd_le(τ_act_hi, τ_act_lo, τ_knot_hi, τ_knot_lo))
                        (τ_act_hi, τ_act_lo)
                    else
                        (τ_knot_hi, τ_knot_lo)
                    end
                    if _dd_lt(τ_min_hi, τ_min_lo, τ_det_hi, τ_det_lo) &&
                       (τ_det_hi - τ_min_hi) <= 1e-24 * max(1.0, abs(τ_det_hi)) &&
                       _det_boundary_wins_heap(prob, slots, alive_mask, gens, n_alive, env, t_orig,
                                               τ_hi, τ_lo, τh_hi, τh_lo, τ_det_hi, τ_det_lo,
                                               intr_heap, birth_heap, crowd_heap, pop_intr, pop_birth, pop_crowd,
                                               e_crowd, τc_hi, τc_lo, state_crowd,
                                               τ_ref_intr_hi, τ_ref_intr_lo, E_intr_ref_hi, E_intr_ref_lo, E_intr_rat,
                                               τ_c_base_hi, τ_c_base_lo, C_rel_hi, C_rel_lo, C_rel_rat, T_crowd_rat, c_rate,
                                               τ_ref_birth_hi, τ_ref_birth_lo, E_birth_ref_hi, E_birth_ref_lo, E_birth_rat, b_rate_slot)
                        τ_min_hi, τ_min_lo = τ_det_hi, τ_det_lo
                    end
                end
            end

            is_action = (act_idx <= n_acts) && _dd_le(τ_act_hi, τ_act_lo, T_end_hi, T_end_lo) &&
                        _dd_le(τ_act_hi, τ_act_lo, τ_min_hi, τ_min_lo) &&
                        (!has_knot || _dd_le(τ_act_hi, τ_act_lo, τ_knot_hi, τ_knot_lo))
            is_knot = (!is_action) && has_knot && _dd_le(τ_knot_hi, τ_knot_lo, T_end_hi, T_end_lo) &&
                      _dd_le(τ_knot_hi, τ_knot_lo, τ_min_hi, τ_min_lo)
            is_stoch = (!is_action) && (!is_knot) && isfinite(τ_min_hi) && _dd_le(τ_min_hi, τ_min_lo, T_end_hi, T_end_lo)

            if !is_action && !is_knot && !is_stoch
                if _dd_gt(T_end_hi, T_end_lo, τ_hi, τ_lo)
                    emit_save_up_to!(T_end_hi, T_end_lo, false, c_rate, state_crowd)
                    commit_crowding!(T_end_hi, T_end_lo, c_rate, state_crowd)
                    τ_hi, τ_lo = T_end_hi, T_end_lo
                    t_exact_cur = t1
                else
                    commit_crowding!(τ_hi, τ_lo, c_rate, state_crowd)
                end
                emit_save_up_to!(T_end_hi, T_end_lo, true, 0.0, nothing)
                break
            end

            # W27 / X17: Flush completed-instant post_action saves before returning MaxIters
            if is_stoch && n_events >= alg.max_events
                retcode = SciMLBase.ReturnCode.MaxIters
                t_reached_complete = (_dd_cmp(τ_min_hi, τ_min_lo, τ_hi, τ_lo) != 0)
                if t_reached_complete
                    emit_save_up_to!(τ_hi, τ_lo, true, c_rate, state_crowd)
                end
                break
            end

            # X12 / X25 / Y05 / A01 / A02: Pop all candidates in [τ_min, max(cap, probe)] once into frozen batch_queue
            best_slot = 0
            best_rank = 99
            if is_stoch
                cap_hi, cap_lo = if alg.tie_tol == 0.0
                    (τ_min_hi, τ_min_lo)
                else
                    ch, cl = _dd_add(τ_min_hi, τ_min_lo, alg.tie_tol, 0.0)
                    _dd_gt(ch, cl, τh_hi, τh_lo) ? (τh_hi, τh_lo) : (ch, cl)
                end
                ε_tie = t_sub_bf === nothing ? (1e-24 * abs(τ_min_hi)) : 0.0
                pr_hi, pr_lo = ε_tie > 0.0 ? _dd_add(τ_min_hi, τ_min_lo, ε_tie, 0.0) : (τ_min_hi, τ_min_lo)
                if _dd_gt(pr_hi, pr_lo, τh_hi, τh_lo)
                    pr_hi, pr_lo = τh_hi, τh_lo
                end
                pop_hi, pop_lo = (t_sub_bf === nothing && ε_tie > 0.0 && _dd_gt(pr_hi, pr_lo, cap_hi, cap_lo)) ?
                                 (pr_hi, pr_lo) : (cap_hi, cap_lo)
                _pop_valid_within_cap_dd!(pop_intr, intr_heap, alive_mask, gens, slots, pop_hi, pop_lo)
                _pop_valid_within_cap_dd!(pop_birth, birth_heap, alive_mask, gens, slots, pop_hi, pop_lo)
                empty!(pop_crowd)
                pop_crowd_t = Tuple{Float64, Float64}[]
                if e_crowd !== nothing && _dd_le(τc_hi, τc_lo, pop_hi, pop_lo)
                    while !isempty(crowd_heap)
                        ec = first(crowd_heap)
                        if !(alive_mask[ec.slot] && gens[ec.slot] == ec.gen)
                            pop!(crowd_heap)
                            continue
                        end
                        hit_ck, dck_hi, dck_lo = _crowding_candidate_certified_rel_dd(
                            prob, state_crowd, ec.slot, slots[ec.slot].mark, n_alive, env, c_rate, t_orig,
                            τ_c_base_hi, τ_c_base_lo, τ_hi, τ_lo, τh_hi, τh_lo,
                            C_rel_hi, C_rel_lo, C_rel_rat, ec.key_hi, ec.key_lo, T_crowd_rat[ec.slot], t_sub_bf
                        )
                        hit_ck || break
                        ck_hi, ck_lo = _dd_lt(dck_hi, dck_lo, τ_hi, τ_lo) ? (τ_hi, τ_lo) : (dck_hi, dck_lo)
                        _dd_gt(ck_hi, ck_lo, pop_hi, pop_lo) && break
                        push!(pop_crowd, pop!(crowd_heap))
                        push!(pop_crowd_t, (ck_hi, ck_lo))
                    end
                end
                n_near_h = 0
                for e in pop_intr
                    _dd_le(e.key_hi, e.key_lo, pr_hi, pr_lo) && (n_near_h += 1)
                end
                for e in pop_birth
                    _dd_le(e.key_hi, e.key_lo, pr_hi, pr_lo) && (n_near_h += 1)
                end
                for (ck_hi, ck_lo) in pop_crowd_t
                    _dd_le(ck_hi, ck_lo, pr_hi, pr_lo) && (n_near_h += 1)
                end
                empty!(batch_queue)
                if n_near_h > 1 && t_sub_bf === nothing
                    near_specs = _ExactClockSpec[]
                    near_meta = Tuple{Int, Int}[] # (rank, index in pop_*)
                    sizehint!(near_specs, n_near_h); sizehint!(near_meta, n_near_h)
                    for (idx_e, e) in enumerate(pop_intr)
                        _dd_le(e.key_hi, e.key_lo, pr_hi, pr_lo) || continue
                        sl = e.slot
                        push!(near_specs, _make_exact_clock_spec(prob, 1, sl, slots[sl].mark, n_alive, env, t_orig,
                                                                 τ_ref_intr_hi[sl], τ_ref_intr_lo[sl],
                                                                 E_intr_ref_hi[sl], E_intr_ref_lo[sl],
                                                                 0.0, e.key_hi, e.key_lo, E_intr_rat[sl]))
                        push!(near_meta, (1, idx_e))
                    end
                    for (idx_e, e) in enumerate(pop_crowd)
                        ck_hi, ck_lo = pop_crowd_t[idx_e]
                        _dd_le(ck_hi, ck_lo, pr_hi, pr_lo) || continue
                        sl = e.slot
                        rc_hi, rc_lo = _dd_sub(T_crowd_hi[sl], T_crowd_lo[sl], C_rel_hi, C_rel_lo)
                        rc_ex = if C_rel_rat !== nothing
                            tc_ex = T_crowd_rat[sl] === nothing ? (Rational{BigInt}(T_crowd_hi[sl]) + Rational{BigInt}(T_crowd_lo[sl])) : T_crowd_rat[sl]
                            tc_ex - C_rel_rat
                        else
                            nothing
                        end
                        push!(near_specs, _make_exact_clock_spec(prob, 2, sl, slots[sl].mark, n_alive, env, t_orig,
                                                                 τ_c_base_hi, τ_c_base_lo, rc_hi, rc_lo,
                                                                 c_rate, ck_hi, ck_lo, rc_ex))
                        push!(near_meta, (2, idx_e))
                    end
                    for (idx_e, e) in enumerate(pop_birth)
                        _dd_le(e.key_hi, e.key_lo, pr_hi, pr_lo) || continue
                        sl = e.slot
                        push!(near_specs, _make_exact_clock_spec(prob, 3, sl, slots[sl].mark, n_alive, env, t_orig,
                                                                 τ_ref_birth_hi[sl], τ_ref_birth_lo[sl],
                                                                 E_birth_ref_hi[sl], E_birth_ref_lo[sl],
                                                                 b_rate_slot[sl], e.key_hi, e.key_lo, E_birth_rat[sl]))
                        push!(near_meta, (3, idx_e))
                    end
                    best_ni = 1
                    for j in 2:length(near_specs)
                        if _exact_clock_cmp(near_specs[j], near_specs[best_ni]) < 0
                            best_ni = j
                        end
                    end
                    best_sp = near_specs[best_ni]
                    if best_sp.kind === :const
                        bh, bl = _rat_to_dd(best_sp.τ_rat)
                        τ_min_hi, τ_min_lo = _dd_lt(bh, bl, τ_hi, τ_lo) ? (τ_hi, τ_lo) :
                                             (_dd_gt(bh, bl, τh_hi, τh_lo) ? (τh_hi, τh_lo) : (bh, bl))
                    else
                        τ_min_hi, τ_min_lo = best_sp.hi, best_sp.lo
                    end
                    if alg.tie_tol > 0.0
                        ch, cl = _dd_add(τ_min_hi, τ_min_lo, alg.tie_tol, 0.0)
                        cap_hi, cap_lo = _dd_gt(ch, cl, τh_hi, τh_lo) ? (τh_hi, τh_lo) : (ch, cl)
                    end
                    tie_intr = falses(length(pop_intr))
                    tie_crowd = falses(length(pop_crowd))
                    tie_birth = falses(length(pop_birth))
                    for j in eachindex(near_specs)
                        if j == best_ni || _exact_clock_cmp(near_specs[j], best_sp) == 0
                            rk, idx_e = near_meta[j]
                            if rk == 1
                                tie_intr[idx_e] = true
                            elseif rk == 2
                                tie_crowd[idx_e] = true
                            else
                                tie_birth[idx_e] = true
                            end
                        end
                    end
                    for (idx_e, e) in enumerate(pop_intr)
                        keep = alg.tie_tol == 0.0 ? tie_intr[idx_e] : (tie_intr[idx_e] || _dd_le(e.key_hi, e.key_lo, cap_hi, cap_lo))
                        if keep
                            intr_hit[e.slot] = false; τ_intr_dl_hi[e.slot] = Inf; τ_intr_dl_lo[e.slot] = 0.0
                            push!(batch_queue, _BatchMember(e.lineage, 1, e.slot, e.gen, 0))
                        else
                            push!(intr_heap, e)
                        end
                    end
                    for (idx_e, e) in enumerate(pop_crowd)
                        ck_hi, ck_lo = pop_crowd_t[idx_e]
                        keep = alg.tie_tol == 0.0 ? tie_crowd[idx_e] : (tie_crowd[idx_e] || _dd_le(ck_hi, ck_lo, cap_hi, cap_lo))
                        if keep
                            push!(batch_queue, _BatchMember(e.lineage, 2, e.slot, e.gen, 0))
                        else
                            push!(crowd_heap, e)
                        end
                    end
                    for (idx_e, e) in enumerate(pop_birth)
                        keep = alg.tie_tol == 0.0 ? tie_birth[idx_e] : (tie_birth[idx_e] || _dd_le(e.key_hi, e.key_lo, cap_hi, cap_lo))
                        if keep
                            birth_hit[e.slot] = false; τ_birth_dl_hi[e.slot] = Inf; τ_birth_dl_lo[e.slot] = 0.0
                            push!(batch_queue, _BatchMember(e.lineage, 3, e.slot, e.gen, slots[e.slot].birth_count))
                        else
                            push!(birth_heap, e)
                        end
                    end
                else
                    for e in pop_intr
                        intr_hit[e.slot] = false; τ_intr_dl_hi[e.slot] = Inf; τ_intr_dl_lo[e.slot] = 0.0
                        push!(batch_queue, _BatchMember(e.lineage, 1, e.slot, e.gen, 0))
                    end
                    for e in pop_crowd
                        push!(batch_queue, _BatchMember(e.lineage, 2, e.slot, e.gen, 0))
                    end
                    for e in pop_birth
                        birth_hit[e.slot] = false; τ_birth_dl_hi[e.slot] = Inf; τ_birth_dl_lo[e.slot] = 0.0
                        push!(batch_queue, _BatchMember(e.lineage, 3, e.slot, e.gen, slots[e.slot].birth_count))
                    end
                end
                sort!(batch_queue)
                bm1 = batch_queue[1]
                best_slot = bm1.slot
                best_rank = bm1.rank
                if length(batch_queue) > 1
                    batch_pos = 2
                else
                    empty!(batch_queue)
                    batch_pos = 1
                end
            end

            τn_hi, τn_lo = is_action ? (τ_act_hi, τ_act_lo) : (is_knot ? (τ_knot_hi, τ_knot_lo) : (τ_min_hi, τ_min_lo))
            t_next_exact = is_action ? acts[act_idx].time :
                           (is_knot ? knot_orig : _t_abs_from_dd(t0, t_orig, t1, T_end_hi, T_end_lo, τn_hi, τn_lo, t_sub_bf))

            if census_timing === :pre_action
                emit_save_up_to!(τn_hi, τn_lo, true, c_rate, state_crowd)
            elseif _dd_gt(τn_hi, τn_lo, τ_hi, τ_lo)
                emit_save_up_to!(τn_hi, τn_lo, false, c_rate, state_crowd)
            end

            keep_crowding_seg = (is_knot || is_action) &&
                                (_supports_rel_dd(prob.crowding_integral) || prob.crowding_integral === nothing) &&
                                _dd_lt(τn_hi, τn_lo, T_end_hi, T_end_lo)
            if !keep_crowding_seg
                commit_crowding!(τn_hi, τn_lo, c_rate, state_crowd)
            end
            τ_hi, τ_lo = τn_hi, τn_lo
            t_exact_cur = t_next_exact
            t_now = t_next_exact

            if is_knot
                if !_birth_is_knot_invariant(prob) && n_alive > 0
                    C_k = _C_abs_at_cur(t_now)
                    did_rebase_k = maybe_rebase_epoch!(knot_orig; rebuild_births = false, rebuild_intr = true)
                    has_future_duration_k = _dd_lt(τ_hi, τ_lo, T_end_hi, T_end_lo)
                    if has_future_duration_k
                        if prob.birth_hazard === nothing
                            changed_b = Int[]
                            @inbounds for i in eachindex(slots)
                                alive_mask[i] || continue
                                st_k = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_k, env)
                                bi_new = _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(slots[i]), st_k, t_now)), "birth_rate", t_now)
                                # Z03: Unchanged scalar birth rate across redundant knot preserves exact reference & deadline!
                                if bi_new == b_rate_slot[i]
                                    continue
                                end
                                was_due_b = birth_hit[i] && _dd_le(τ_birth_dl_hi[i], τ_birth_dl_lo[i], τ_hi, τ_lo)
                                E_birth_rat[i] = t_sub_bf === nothing ? _advance_birth_residual_rat(
                                    prob, slots[i].mark, env, t_orig,
                                    τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                    E_birth_ref_hi[i], E_birth_ref_lo[i], E_birth_rat[i], b_rate_slot[i], was_due_b
                                ) : nothing
                                E_birth_ref_hi[i], E_birth_ref_lo[i] = _advance_birth_residual_dd(
                                    prob, slots[i], nothing, env, t_orig,
                                    τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                    E_birth_ref_hi[i], E_birth_ref_lo[i], b_rate_slot[i], was_due_b, t_sub_bf, E_birth_rat[i]
                                )
                                τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                                b_rate_slot[i] = bi_new
                                push!(changed_b, i)
                            end
                            if !isempty(changed_b)
                                while true
                                    rebased_k = false
                                    @inbounds for i in changed_b
                                        hb, tdb_hi, tdb_lo = _compute_birth_deadline_certified(prob, i, slots[i], nothing, n_alive, env, t_orig,
                                                                                               τ_hi, τ_lo, T_end_hi, T_end_lo,
                                                                                               E_birth_ref_hi[i], E_birth_ref_lo[i], E_birth_rat[i], b_rate_slot[i], t_sub_bf)
                                        if _positive_wait_collapsed(E_birth_ref_hi[i], E_birth_ref_lo[i], hb, tdb_hi, tdb_lo, τ_hi, τ_lo)
                                            rebase_sub_bf!(; rebuild_births = false, rebuild_intr = true)
                                            rebased_k = true
                                            break
                                        end
                                        birth_hit[i] = hb; τ_birth_dl_hi[i] = hb ? tdb_hi : Inf; τ_birth_dl_lo[i] = hb ? tdb_lo : 0.0
                                    end
                                    rebased_k || break
                                end
                                rebuild_birth_heap_from_arrays!()
                            elseif did_rebase_k
                                rebuild_birth_heap_from_arrays!()
                            end
                        else
                            @inbounds for i in eachindex(slots)
                                alive_mask[i] || continue
                                was_due_b = birth_hit[i] && _dd_le(τ_birth_dl_hi[i], τ_birth_dl_lo[i], τ_hi, τ_lo)
                                st_k1 = !(prob.birth_hazard isa AbstractIntrinsicHazard) ?
                                        _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_k, env) : nothing
                                E_birth_rat[i] = t_sub_bf === nothing ? _advance_birth_residual_rat(
                                    prob, slots[i].mark, env, t_orig,
                                    τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                    E_birth_ref_hi[i], E_birth_ref_lo[i], E_birth_rat[i], 0.0, was_due_b
                                ) : nothing
                                E_birth_ref_hi[i], E_birth_ref_lo[i] = _advance_birth_residual_dd(
                                    prob, slots[i], st_k1, env, t_orig,
                                    τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                    E_birth_ref_hi[i], E_birth_ref_lo[i], 0.0, was_due_b, t_sub_bf, E_birth_rat[i]
                                )
                                τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                            end
                            while true
                                rebased_k = false
                                @inbounds for i in eachindex(slots)
                                    alive_mask[i] || continue
                                    b_rate_slot[i] = 0.0
                                    st_k2 = !(prob.birth_hazard isa AbstractIntrinsicHazard) ?
                                            _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_k, env) : nothing
                                    hb, tdb_hi, tdb_lo = _compute_birth_deadline_certified(prob, i, slots[i], st_k2, n_alive, env, t_orig,
                                                                                           τ_hi, τ_lo, T_end_hi, T_end_lo,
                                                                                           E_birth_ref_hi[i], E_birth_ref_lo[i], E_birth_rat[i], 0.0, t_sub_bf)
                                    if _positive_wait_collapsed(E_birth_ref_hi[i], E_birth_ref_lo[i], hb, tdb_hi, tdb_lo, τ_hi, τ_lo)
                                        rebase_sub_bf!(; rebuild_births = false, rebuild_intr = true)
                                        rebased_k = true
                                        break
                                    end
                                    birth_hit[i] = hb; τ_birth_dl_hi[i] = hb ? tdb_hi : Inf; τ_birth_dl_lo[i] = hb ? tdb_lo : 0.0
                                end
                                rebased_k || break
                            end
                            rebuild_birth_heap_from_arrays!()
                        end
                    else
                        # Y16 / Z01 / C02: Terminal knot — never call future birth_rate, rebuild birth_heap with certified exhausted deadlines only
                        @inbounds for i in eachindex(slots)
                            alive_mask[i] || continue
                            was_due_b = birth_hit[i] && _dd_le(τ_birth_dl_hi[i], τ_birth_dl_lo[i], τ_hi, τ_lo)
                            st_kt = (prob.birth_hazard !== nothing && !(prob.birth_hazard isa AbstractIntrinsicHazard)) ?
                                    _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_k, env) : nothing
                            E_birth_rat[i] = t_sub_bf === nothing ? _advance_birth_residual_rat(
                                prob, slots[i].mark, env, t_orig,
                                τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                E_birth_ref_hi[i], E_birth_ref_lo[i], E_birth_rat[i], b_rate_slot[i], was_due_b
                            ) : nothing
                            E_birth_ref_hi[i], E_birth_ref_lo[i] = _advance_birth_residual_dd(
                                prob, slots[i], st_kt, env, t_orig,
                                τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                E_birth_ref_hi[i], E_birth_ref_lo[i], b_rate_slot[i], was_due_b, t_sub_bf, E_birth_rat[i]
                            )
                            τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                            exh = (E_birth_ref_hi[i] < 0.0 || (E_birth_ref_hi[i] == 0.0 && E_birth_ref_lo[i] <= 0.0))
                            birth_hit[i] = exh; τ_birth_dl_hi[i] = exh ? τ_hi : Inf; τ_birth_dl_lo[i] = exh ? τ_lo : 0.0
                        end
                        rebuild_birth_heap_from_arrays!()
                    end
                else
                    maybe_rebase_epoch!(knot_orig)
                end
                continue
            end

            if is_action
                old_env = _detach_val(env)
                n_alive_pre_act = n_alive
                c_rate_pre_act = c_seg_rate
                coincident_knot = clocks_initialized && _has_user_knot_at_rel_dd(prob.hazard_knots_fn, old_env, t_orig, τ_hi, τ_lo, t_sub_bf)
                inv_births = coincident_knot && !_birth_is_knot_invariant(prob)
                inv_intr = false
                j_end = act_idx
                t_act_batch = acts[act_idx].time
                while j_end <= n_acts && acts[j_end].time == t_act_batch
                    inv = acts[j_end].invalidates
                    if (inv === :all || inv === :births) && !_birth_is_constant_builtin(prob)
                        inv_births = true
                    end
                    if (inv === :all || inv === :intrinsic) && !(prob.intrinsic_hazard isa ConstantHazard)
                        inv_intr = true
                    end
                    j_end += 1
                end

                # Pre-action subtraction ONLY for custom non-AbstractIntrinsicHazard birth_hazard (needs pre-action slots snapshot)
                custom_bh_pre = (clocks_initialized && inv_births &&
                                 prob.birth_hazard !== nothing && !(prob.birth_hazard isa AbstractIntrinsicHazard))
                if custom_bh_pre
                    C_pre_b = _C_abs_at_cur(t_now, n_alive_pre_act, old_env)
                    @inbounds for i in eachindex(slots)
                        alive_mask[i] || continue
                        was_due_b = birth_hit[i] && _dd_le(τ_birth_dl_hi[i], τ_birth_dl_lo[i], τ_hi, τ_lo)
                        st_old_b = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_pre_b, old_env)
                        E_birth_ref_hi[i], E_birth_ref_lo[i] = _advance_birth_residual_dd(
                            prob, slots[i], st_old_b, old_env, t_orig,
                            τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                            E_birth_ref_hi[i], E_birth_ref_lo[i], 0.0, was_due_b, t_sub_bf
                        )
                        τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                    end
                end

                did_rebase_a = maybe_rebase_epoch!(t_act_batch; rebuild_births = !inv_births, rebuild_intr = !inv_intr)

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
                            culled = false
                            for pred in ctx._cull_preds
                                if pred(_detach_record(rec))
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
                                any_removal = true
                                push!(free_slots, i)
                                if events_out !== nothing
                                    push!(events_out, EventRecord{ID, M}(t_now, :cull, rec.id, rec.parent1, rec.parent2,
                                                                         rec.birth_count, n_before_cull, n_alive, act.id, deepcopy(rec.mark)))
                                end
                                if lifecycle_out !== nothing
                                    push!(lifecycle_out, (:removal, rec.id, rec.parent1, rec.parent2, t_now))
                                end
                                if lifecycle_dd_out !== nothing
                                    push!(lifecycle_dd_out, (:removal, rec.id, _cur_exact_ts(t_orig, t_sub_bf, τ_hi, τ_lo)))
                                end
                            end
                        end
                    end
                    if !isempty(ctx._added_marks)
                        # B01 / B03: Always initialize introduced thresholds relative to ACTUAL current C_rel (never 0 while C_rel != 0)
                        C_rel_now_hi, C_rel_now_lo, C_rel_now_rat = if _dd_gt(τ_hi, τ_lo, τ_c_base_hi, τ_c_base_lo)
                            dC_in_hi, dC_in_lo = _crowding_step_delta_dd(prob, nothing, n_alive_pre_act, old_env, c_rate_pre_act,
                                                                         t_orig, τ_c_base_hi, τ_c_base_lo, τ_hi, τ_lo, t_sub_bf)
                            nh, nl = _dd_add(C_rel_hi, C_rel_lo, dC_in_hi, dC_in_lo)
                            nr = if C_rel_rat !== nothing && t_sub_bf === nothing
                                dr = _crowding_delta_rat(prob, n_alive_pre_act, old_env, c_rate_pre_act, t_orig, τ_c_base_hi, τ_c_base_lo, τ_hi, τ_lo)
                                dr === nothing ? nothing : (C_rel_rat + dr)
                            else
                                nothing
                            end
                            (nh, nl, nr)
                        else
                            (C_rel_hi, C_rel_lo, C_rel_rat)
                        end
                        for (intro_ord, (mk, fid)) in enumerate(ctx._added_marks)
                            ck = fid === nothing ? _action_intro_lineage_key(act.id, id_occ, intro_ord) : founder_lineage_key(fid)
                            cid = _make_child_id(ID, ck, next_id_ref)
                            _register_identity!(seen_ids, seen_keys, cid, ck, "Action `$(act.id)`", t_now)
                            lp = track_lineage_paths ? (fid === nothing ? (-Int128(act_idx), Int[intro_ord]) : (Int128(fid), Int[])) : nothing
                            rec_new = IndividualRecord{ID, M}(cid, ck, nothing, nothing, t_now, deepcopy(mk), 0, true, lp)
                            eb = draw_exp(noise, LANE_MARK_BIRTH, ck, 1)
                            ei = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, ck, 1)
                            ec_i = draw_exp(noise, LANE_MARK_DEATH_CROWDING, ck, 1)
                            tc_hi, tc_lo = _dd_add(C_rel_now_hi, C_rel_now_lo, ec_i, 0.0)
                            tc_r = (C_rel_now_rat !== nothing && C_rel_now_rat != 0) ? (C_rel_now_rat + Rational{BigInt}(ec_i)) : nothing
                            bts_n = _cur_exact_ts(t_orig, t_sub_bf, τ_hi, τ_lo)
                            idx_new = allocate_slot_only!(rec_new, τ_hi, τ_lo, eb, ei, tc_hi, tc_lo, bts_n, tc_r)
                            push!(pending_intro_slots, (idx_new, gens[idx_new]))
                            n_alive += 1
                            if events_out !== nothing
                                push!(events_out, EventRecord{ID, M}(t_now, :introduction, cid, nothing, nothing,
                                                                     intro_ord, n_alive - 1, n_alive, act.id, deepcopy(mk)))
                            end
                            if lifecycle_out !== nothing
                                push!(lifecycle_out, (:introduction, cid, nothing, nothing, t_now))
                            end
                            if lifecycle_dd_out !== nothing
                                push!(lifecycle_dd_out, (:introduction, cid, bts_n))
                            end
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
                    _validate_runtime_custom_callable_knots(prob, t_now, t1, env)
                end

                # Z03 / A03 / A04 / A05 / B02: Commit crowding across action only if terminal, extinct, or effective crowding regime actually changed
                if _dd_gt(τ_hi, τ_lo, τ_c_base_hi, τ_c_base_lo)
                    c_changed_n = (n_alive != n_alive_pre_act) && (
                        (prob.crowding_integral === nothing && prob.crowding_rate isa LinearCrowdingRate) ||
                        (prob.crowding_integral isa QuadraticRampHazard &&
                         _safe_quad_trait(prob.crowding_integral.trait_of, n_alive) !=
                         _safe_quad_trait(prob.crowding_integral.trait_of, n_alive_pre_act))
                    )
                    c_changed_q = (prob.crowding_integral isa QuadraticRampHazard) &&
                                  (!clocks_initialized || !_quad_params_equal(prob.crowding_integral, old_env, env))
                    must_commit_c = !has_future_duration || n_alive == 0 || c_changed_n || c_changed_q
                    if must_commit_c
                        commit_crowding!(τ_hi, τ_lo, c_rate_pre_act, nothing, n_alive_pre_act, old_env)
                        if n_alive == 0
                            C_rel_hi = 0.0; C_rel_lo = 0.0; C_rel_rat = Rational{BigInt}(0)
                        end
                    end
                elseif n_alive == 0
                    C_rel_hi = 0.0; C_rel_lo = 0.0; C_rel_rat = Rational{BigInt}(0)
                end

                # Z01 / Z03 / A04 / A05 / B03: Reconcile deferred pre-action residuals only when active epoch existed and hazard changed
                intro_slot_set = isempty(pending_intro_slots) ? nothing : Set{Int}(s for (s, _) in pending_intro_slots)
                same_q_b = clocks_initialized && (prob.birth_hazard isa QuadraticRampHazard) && has_future_duration &&
                           _quad_params_equal(prob.birth_hazard, old_env, env)
                same_q_i = clocks_initialized && (prob.intrinsic_hazard isa QuadraticRampHazard) && has_future_duration &&
                           _quad_params_equal(prob.intrinsic_hazard, old_env, env)
                inv_births_eff = inv_births && !same_q_b
                inv_intr_eff = inv_intr && !same_q_i

                if clocks_initialized && inv_births_eff && !custom_bh_pre &&
                   (prob.birth_hazard !== nothing || !has_future_duration)
                    @inbounds for i in eachindex(slots)
                        alive_mask[i] || continue
                        (intro_slot_set !== nothing && (i in intro_slot_set)) && continue
                        was_due_b = birth_hit[i] && _dd_le(τ_birth_dl_hi[i], τ_birth_dl_lo[i], τ_hi, τ_lo)
                        E_birth_rat[i] = t_sub_bf === nothing ? _advance_birth_residual_rat(
                            prob, slots[i].mark, old_env, t_orig,
                            τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                            E_birth_ref_hi[i], E_birth_ref_lo[i], E_birth_rat[i], b_rate_slot[i], was_due_b
                        ) : nothing
                        E_birth_ref_hi[i], E_birth_ref_lo[i] = _advance_birth_residual_dd(
                            prob, slots[i], nothing, old_env, t_orig,
                            τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                            E_birth_ref_hi[i], E_birth_ref_lo[i], b_rate_slot[i], was_due_b, t_sub_bf, E_birth_rat[i]
                        )
                        τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                    end
                end
                if clocks_initialized && inv_intr_eff
                    @inbounds for i in eachindex(slots)
                        alive_mask[i] || continue
                        (intro_slot_set !== nothing && (i in intro_slot_set)) && continue
                        was_due_i = intr_hit[i] && _dd_le(τ_intr_dl_hi[i], τ_intr_dl_lo[i], τ_hi, τ_lo)
                        E_intr_rat[i] = t_sub_bf === nothing ? _advance_intr_residual_rat(
                            prob.intrinsic_hazard, slots[i].mark, old_env, t_orig,
                            τ_ref_intr_hi[i], τ_ref_intr_lo[i], τ_hi, τ_lo,
                            E_intr_ref_hi[i], E_intr_ref_lo[i], E_intr_rat[i], was_due_i
                        ) : nothing
                        E_intr_ref_hi[i], E_intr_ref_lo[i] = _advance_intr_residual_dd(
                            prob.intrinsic_hazard, slots[i].mark, old_env, t_orig,
                            τ_ref_intr_hi[i], τ_ref_intr_lo[i], τ_hi, τ_lo,
                            E_intr_ref_hi[i], E_intr_ref_lo[i], was_due_i, t_sub_bf, E_intr_rat[i]
                        )
                        τ_ref_intr_hi[i] = τ_hi; τ_ref_intr_lo[i] = τ_lo
                    end
                end

                if !clocks_initialized
                    has_future_duration && _init_heaps!(τ_hi, τ_lo, t_now)
                elseif has_future_duration
                    C_post = _C_abs_at_cur(t_now)

                    if inv_births_eff
                        if prob.birth_hazard === nothing
                            changed_b = Int[]
                            @inbounds for i in eachindex(slots)
                                alive_mask[i] || continue
                                is_new_i = (intro_slot_set !== nothing && (i in intro_slot_set))
                                bi_new = if prob.birth_rate isa ConstantBirthRate
                                    prob.birth_rate.rate
                                else
                                    st_p = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_post, env)
                                    _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(slots[i]), st_p, t_now)), "birth_rate", t_now)
                                end
                                # Z03: Unchanged scalar birth rate across no-op action keeps exact reference & deadline!
                                if !is_new_i && bi_new == b_rate_slot[i]
                                    continue
                                end
                                if !is_new_i
                                    was_due_b = birth_hit[i] && _dd_le(τ_birth_dl_hi[i], τ_birth_dl_lo[i], τ_hi, τ_lo)
                                    E_birth_rat[i] = t_sub_bf === nothing ? _advance_birth_residual_rat(
                                        prob, slots[i].mark, old_env, t_orig,
                                        τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                        E_birth_ref_hi[i], E_birth_ref_lo[i], E_birth_rat[i], b_rate_slot[i], was_due_b
                                    ) : nothing
                                    E_birth_ref_hi[i], E_birth_ref_lo[i] = _advance_birth_residual_dd(
                                        prob, slots[i], nothing, old_env, t_orig,
                                        τ_ref_birth_hi[i], τ_ref_birth_lo[i], τ_hi, τ_lo,
                                        E_birth_ref_hi[i], E_birth_ref_lo[i], b_rate_slot[i], was_due_b, t_sub_bf, E_birth_rat[i]
                                    )
                                    τ_ref_birth_hi[i] = τ_hi; τ_ref_birth_lo[i] = τ_lo
                                end
                                b_rate_slot[i] = bi_new
                                push!(changed_b, i)
                            end
                            if !isempty(changed_b)
                                while true
                                    rebased_b = false
                                    @inbounds for i in changed_b
                                        hb, tdb_hi, tdb_lo = _compute_birth_deadline_certified(prob, i, slots[i], nothing, n_alive, env, t_orig,
                                                                                               τ_ref_birth_hi[i], τ_ref_birth_lo[i],
                                                                                               T_end_hi, T_end_lo, E_birth_ref_hi[i], E_birth_ref_lo[i], E_birth_rat[i], b_rate_slot[i], t_sub_bf)
                                        if _positive_wait_collapsed(E_birth_ref_hi[i], E_birth_ref_lo[i], hb, tdb_hi, tdb_lo, τ_hi, τ_lo)
                                            rebase_sub_bf!(; rebuild_births = false, rebuild_intr = !inv_intr_eff)
                                            rebased_b = true
                                            break
                                        end
                                        birth_hit[i] = hb; τ_birth_dl_hi[i] = hb ? tdb_hi : Inf; τ_birth_dl_lo[i] = hb ? tdb_lo : 0.0
                                    end
                                    rebased_b || break
                                end
                                rebuild_birth_heap_from_arrays!()
                            elseif did_rebase_a && inv_births
                                rebuild_birth_heap_from_arrays!()
                            end
                        else
                            while true
                                rebased_b = false
                                @inbounds for i in eachindex(slots)
                                    alive_mask[i] || continue
                                    b_rate_slot[i] = 0.0
                                    st_p = !(prob.birth_hazard isa AbstractIntrinsicHazard) ?
                                           _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_post, env) : nothing
                                    hb, tdb_hi, tdb_lo = _compute_birth_deadline_certified(prob, i, slots[i], st_p, n_alive, env, t_orig,
                                                                                           τ_ref_birth_hi[i], τ_ref_birth_lo[i],
                                                                                           T_end_hi, T_end_lo, E_birth_ref_hi[i], E_birth_ref_lo[i], E_birth_rat[i], 0.0, t_sub_bf)
                                    if _positive_wait_collapsed(E_birth_ref_hi[i], E_birth_ref_lo[i], hb, tdb_hi, tdb_lo, τ_hi, τ_lo)
                                        rebase_sub_bf!(; rebuild_births = false, rebuild_intr = !inv_intr_eff)
                                        rebased_b = true
                                        break
                                    end
                                    birth_hit[i] = hb; τ_birth_dl_hi[i] = hb ? tdb_hi : Inf; τ_birth_dl_lo[i] = hb ? tdb_lo : 0.0
                                end
                                rebased_b || break
                            end
                            rebuild_birth_heap_from_arrays!()
                        end
                    else
                        if did_rebase_a && inv_births
                            rebuild_birth_heap_from_arrays!()
                        end
                        if !isempty(pending_intro_slots)
                            for (idx_new, g_new) in pending_intro_slots
                                (alive_mask[idx_new] && gens[idx_new] == g_new) || continue
                                bi = if prob.birth_hazard !== nothing
                                    0.0
                                elseif prob.birth_rate isa ConstantBirthRate
                                    prob.birth_rate.rate
                                else
                                    st_p = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_post, env)
                                    _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(slots[idx_new]), st_p, t_now)), "birth_rate", t_now)
                                end
                                b_rate_slot[idx_new] = bi
                                st_bh = (prob.birth_hazard !== nothing && !(prob.birth_hazard isa AbstractIntrinsicHazard)) ?
                                        _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_post, env) : nothing
                                hb, tdb_hi, tdb_lo = _compute_birth_deadline_certified(prob, idx_new, slots[idx_new], st_bh, n_alive, env, t_orig,
                                                                                       τ_hi, τ_lo, T_end_hi, T_end_lo,
                                                                                       E_birth_ref_hi[idx_new], E_birth_ref_lo[idx_new], E_birth_rat[idx_new], bi, t_sub_bf)
                                if _positive_wait_collapsed(E_birth_ref_hi[idx_new], E_birth_ref_lo[idx_new], hb, tdb_hi, tdb_lo, τ_hi, τ_lo)
                                    rebase_sub_bf!(; rebuild_births = true, rebuild_intr = !inv_intr_eff)
                                    hb, tdb_hi, tdb_lo = _compute_birth_deadline_certified(prob, idx_new, slots[idx_new], st_bh, n_alive, env, t_orig,
                                                                                           τ_hi, τ_lo, T_end_hi, T_end_lo,
                                                                                           E_birth_ref_hi[idx_new], E_birth_ref_lo[idx_new], E_birth_rat[idx_new], bi, t_sub_bf)
                                end
                                birth_hit[idx_new] = hb; τ_birth_dl_hi[idx_new] = hb ? tdb_hi : Inf; τ_birth_dl_lo[idx_new] = hb ? tdb_lo : 0.0
                                hb && push!(birth_heap, _MarkedHeapEntry(tdb_hi, tdb_lo, slots[idx_new].lineage, idx_new, g_new, slots[idx_new].birth_count))
                            end
                        end
                    end

                    if inv_intr_eff
                        while true
                            rebased_i = false
                            @inbounds for i in eachindex(slots)
                                alive_mask[i] || continue
                                hi, tdi_hi, tdi_lo = _compute_intr_deadline_certified(prob, i, slots[i].mark, n_alive, env, t_orig,
                                                                                      τ_ref_intr_hi[i], τ_ref_intr_lo[i],
                                                                                      T_end_hi, T_end_lo, E_intr_ref_hi[i], E_intr_ref_lo[i], E_intr_rat[i], t_sub_bf)
                                if _positive_wait_collapsed(E_intr_ref_hi[i], E_intr_ref_lo[i], hi, tdi_hi, tdi_lo, τ_hi, τ_lo)
                                    rebase_sub_bf!(; rebuild_births = true, rebuild_intr = false)
                                    rebased_i = true
                                    break
                                end
                                intr_hit[i] = hi; τ_intr_dl_hi[i] = hi ? tdi_hi : Inf; τ_intr_dl_lo[i] = hi ? tdi_lo : 0.0
                            end
                            rebased_i || break
                        end
                        rebuild_intr_heap_from_arrays!()
                    else
                        if did_rebase_a && inv_intr
                            rebuild_intr_heap_from_arrays!()
                        end
                        if !isempty(pending_intro_slots)
                            for (idx_new, g_new) in pending_intro_slots
                                (alive_mask[idx_new] && gens[idx_new] == g_new) || continue
                                hi, tdi_hi, tdi_lo = _invert_hazard_rel_dd2(prob.intrinsic_hazard, slots[idx_new].mark, t_orig,
                                                                            τ_hi, τ_lo, T_end_hi, T_end_lo, E_intr_ref_hi[idx_new], E_intr_ref_lo[idx_new], env, t_sub_bf)
                                if _positive_wait_collapsed(E_intr_ref_hi[idx_new], E_intr_ref_lo[idx_new], hi, tdi_hi, tdi_lo, τ_hi, τ_lo)
                                    rebase_sub_bf!()
                                    hi, tdi_hi, tdi_lo = _invert_hazard_rel_dd2(prob.intrinsic_hazard, slots[idx_new].mark, t_orig,
                                                                                τ_hi, τ_lo, T_end_hi, T_end_lo, E_intr_ref_hi[idx_new], E_intr_ref_lo[idx_new], env, t_sub_bf)
                                end
                                intr_hit[idx_new] = hi; τ_intr_dl_hi[idx_new] = hi ? tdi_hi : Inf; τ_intr_dl_lo[idx_new] = hi ? tdi_lo : 0.0
                                hi && push!(intr_heap, _MarkedHeapEntry(tdi_hi, tdi_lo, slots[idx_new].lineage, idx_new, g_new, -1))
                            end
                        end
                    end

                    for (idx_new, g_new) in pending_intro_slots
                        (alive_mask[idx_new] && gens[idx_new] == g_new) || continue
                        push!(crowd_heap, _MarkedHeapEntry(T_crowd_hi[idx_new], T_crowd_lo[idx_new], slots[idx_new].lineage, idx_new, g_new, -1))
                    end
                else
                    # Y06 / Z01: Terminal action (!has_future_duration) — preserve already-exhausted deadlines in heaps without calling future rates
                    if inv_births_eff
                        @inbounds for i in eachindex(slots)
                            alive_mask[i] || continue
                            exh = (E_birth_ref_hi[i] < 0.0 || (E_birth_ref_hi[i] == 0.0 && E_birth_ref_lo[i] <= 0.0))
                            birth_hit[i] = exh; τ_birth_dl_hi[i] = exh ? τ_hi : Inf; τ_birth_dl_lo[i] = exh ? τ_lo : 0.0
                        end
                        rebuild_birth_heap_from_arrays!()
                    elseif did_rebase_a && inv_births
                        rebuild_birth_heap_from_arrays!()
                    end
                    if inv_intr_eff
                        @inbounds for i in eachindex(slots)
                            alive_mask[i] || continue
                            exh = (E_intr_ref_hi[i] < 0.0 || (E_intr_ref_hi[i] == 0.0 && E_intr_ref_lo[i] <= 0.0))
                            intr_hit[i] = exh; τ_intr_dl_hi[i] = exh ? τ_hi : Inf; τ_intr_dl_lo[i] = exh ? τ_lo : 0.0
                        end
                        rebuild_intr_heap_from_arrays!()
                    elseif did_rebase_a && inv_intr
                        rebuild_intr_heap_from_arrays!()
                    end
                end
                continue
            end

            # Execute stochastic event (winner already popped into frozen batch_queue)
            n_events += 1
            rec = slots[best_slot]
            pre_n = n_alive

            if best_rank == 1 || best_rank == 2
                rec.alive = false
                alive_mask[best_slot] = false
                gens[best_slot] += 1
                n_alive -= 1
                any_removal = true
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
                if lifecycle_dd_out !== nothing
                    push!(lifecycle_dd_out, (:removal, rec.id, _cur_exact_ts(t_orig, t_sub_bf, τ_hi, τ_lo)))
                end
                if isempty(batch_queue)
                    compact_heaps_if_needed!()
                else
                    pending_compaction = true
                end
            else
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
                E_birth_ref_hi[best_slot] = eb_next; E_birth_ref_lo[best_slot] = 0.0; E_birth_rat[best_slot] = nothing
                # X19 / Z07: Fresh isolated snapshot only for non-built-in birth_hazard
                st_p = (prob.birth_hazard !== nothing && !(prob.birth_hazard isa AbstractIntrinsicHazard)) ?
                       _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env) : nothing
                hb_p, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, rec, st_p, env, t_orig,
                                                                      τ_hi, τ_lo, T_end_hi, T_end_lo, eb_next, 0.0, b_rate_slot[best_slot], t_sub_bf)
                if _positive_wait_collapsed(eb_next, 0.0, hb_p, tdb_hi, tdb_lo, τ_hi, τ_lo)
                    rebase_sub_bf!()
                    hb_p, tdb_hi, tdb_lo = _compute_birth_deadline_rel_dd(prob, rec, st_p, env, t_orig,
                                                                          τ_hi, τ_lo, T_end_hi, T_end_lo, eb_next, 0.0, b_rate_slot[best_slot], t_sub_bf)
                end
                birth_hit[best_slot] = hb_p; τ_birth_dl_hi[best_slot] = hb_p ? tdb_hi : Inf; τ_birth_dl_lo[best_slot] = hb_p ? tdb_lo : 0.0
                hb_p && push!(birth_heap, _MarkedHeapEntry(tdb_hi, tdb_lo, rec.lineage, best_slot, gens[best_slot], rec.birth_count))

                if child_mark !== nothing
                    cm = convert(M, deepcopy(child_mark))
                    cid = _make_child_id(ID, child_key, next_id_ref)
                    _register_identity!(seen_ids, seen_keys, cid, child_key, "Birth", t_now)
                    p2_id = mate_rec === nothing ? nothing : mate_rec.id
                    p2_id !== nothing && (has_biparental = true)
                    lp = if track_lineage_paths && rec.lineage_path !== nothing
                        (rec.lineage_path[1], vcat(rec.lineage_path[2], opp))
                    else
                        nothing
                    end
                    child_rec = IndividualRecord{ID, M}(cid, child_key, rec.id, p2_id, t_now, cm, 0, true, lp)
                    eb_c = draw_exp(noise, LANE_MARK_BIRTH, child_key, 1)
                    ei_c = draw_exp(noise, LANE_MARK_DEATH_INTRINSIC, child_key, 1)
                    ec_c = draw_exp(noise, LANE_MARK_DEATH_CROWDING, child_key, 1)
                    tc_hi, tc_lo = _dd_add(C_rel_hi, C_rel_lo, ec_c, 0.0)
                    tc_r = (C_rel_rat !== nothing && C_rel_rat != 0) ? (C_rel_rat + Rational{BigInt}(ec_c)) : nothing
                    bts_c = _cur_exact_ts(t_orig, t_sub_bf, τ_hi, τ_lo)
                    idx_c = allocate_slot_only!(child_rec, τ_hi, τ_lo, eb_c, ei_c, tc_hi, tc_lo, bts_c, tc_r)
                    n_alive += 1
                    if _dd_lt(τ_hi, τ_lo, T_end_hi, T_end_lo)
                        bi_c = if prob.birth_hazard !== nothing
                            0.0
                        elseif prob.birth_rate isa ConstantBirthRate
                            prob.birth_rate.rate
                        else
                            st_c = _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env)
                            _validate_nonneg_rate(Float64(prob.birth_rate(_detach_record(child_rec), st_c, t_now)), "birth_rate", t_now)
                        end
                        st_ch = (prob.birth_hazard !== nothing && !(prob.birth_hazard isa AbstractIntrinsicHazard)) ?
                                _build_state_snapshot(slots, alive_mask, n_alive, t_now, C_abs_hi + C_abs_lo, env) : nothing
                        push_slot_heaps!(idx_c, bi_c, st_ch)
                    end
                    if events_out !== nothing
                        push!(events_out, EventRecord{ID, M}(t_now, :birth, cid, rec.id, p2_id,
                                                             opp, pre_n, n_alive, :birth, deepcopy(cm)))
                    end
                    if pedigree_out !== nothing
                        push!(pedigree_out, PedigreeEdge{ID}(cid, rec.id, p2_id, t_now, opp))
                    end
                    if lifecycle_dd_out !== nothing
                        push!(lifecycle_dd_out, (:birth, cid, bts_c))
                    end
                end
            end
        end
    end

    t_reached = t_exact_cur
    t_reached_dd = _cur_exact_ts(t_orig, t_sub_bf, τ_hi, τ_lo)
    # Z08: Always preserve exact compensated birth timestamps for final living individuals
    lifecycle_dd_final = if lifecycle_dd_out !== nothing
        lifecycle_dd_out
    else
        Tuple{Symbol, ID, _ExactTS}[(:birth, slots[i].id, birth_ts_slot[i]) for i in eachindex(slots) if alive_mask[i]]
    end
    final_living = IndividualRecord{ID, M}[_detach_record(slots[i]) for i in eachindex(slots) if alive_mask[i]]
    sort!(final_living; by = r -> r.lineage)
    census_typed = isempty(census_raw) ? Any[] : identity.(census_raw)
    C_out = eltype(census_typed)
    return MarkedPopulationSolution{ID, M, C_out}(
        t_out, n_out, census_typed, events_out, final_living, pedigree_out,
        retcode, first_ext, n_events, prob.coupling_guarantee, prob.tspan,
        initial_founders_snap, t_reached, lifecycle_out, t_reached_complete,
        lifecycle_dd_final, t_reached_dd, has_biparental,
        any_removal && events_out === nothing && lifecycle_out === nothing,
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
    eq = equivalence === nothing ? _default_equivalence_for_guarantee(prob.coupling_guarantee) : equivalence
    rep = supports(prob, eff_alg, eq)
    if !rep.supported
        msg = join(["  - " * r for r in rep.reasons], "\n")
        throw(ArgumentError("MarkedPopulationProblem is not supported by $(typeof(eff_alg)) under equivalence `:$eq`:\n$msg"))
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
        throw(ArgumentError("Unsupported marked solver $(typeof(eff_alg))."))
    end
end
