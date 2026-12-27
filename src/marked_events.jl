# ===========================================================================
# Marked Parent-Linked Population Processes & Integrated Clocks (ADR-009)
# SK-01 (Parent-linked events, lineage keys, supports) + SK-02 (Clock math)
# Included inside `Sellke.Experimental`.
# ===========================================================================

# ---------------------------------------------------------------------------
# Clock Structure Traits & Solver Algorithms
# ---------------------------------------------------------------------------

"""
    AbstractMarkedClockStructure

Trait describing how event intensities depend on population state in a
[`MarkedPopulationProblem`](@ref):
- [`SeparableClock`](@ref): per-parent birth rate depends only on `(parent.mark, env)`
  between actions, intrinsic death hazard depends only on `(mark, t, env)`, and
  crowding hazard is a shared scalar rate `c(N, t, env)`. Supports the min-heap
  [`MarkedHeapSolver`](@ref) (`O(log H)` per heap operation on stored heap size `H`,
  between actions/snapshots/compaction) as well as [`MarkedScanSolver`](@ref).
- [`GeneralClock`](@ref): arbitrary state-dependent birth/crowding/mate rates (also the
  automatic default whenever `hazard_knots_fn !== nothing`). Solved by the reference
  [`MarkedScanSolver`](@ref).
"""
abstract type AbstractMarkedClockStructure end

"""
    SeparableClock()

Clock trait certifying separable birth, intrinsic-death, and shared scalar crowding
rates between scheduled actions, enabling [`MarkedHeapSolver`](@ref).
"""
struct SeparableClock <: AbstractMarkedClockStructure end

"""
    GeneralClock()

Clock trait for arbitrary state-dependent rates; uses the transparent
[`MarkedScanSolver`](@ref) reference engine (`O(S_alloc)` slot traversal per selection step,
plus hazard evaluations, `O(K_u)` user-knot enumeration, and any tie-batch sorting).
"""
struct GeneralClock <: AbstractMarkedClockStructure end

"""
    AbstractMarkedSolver

Abstract supertype for marked-population event solvers in `Sellke.Experimental`.
"""
abstract type AbstractMarkedSolver end

"""
    MarkedScanSolver(; max_events = 10_000_000, tie_tol = 0.0)

Transparent linear-scan reference solver (`O(S_alloc)` slot traversal per selection step,
plus per-slot hazard evaluations, `O(K_u)` user-knot enumeration, and any tie-batch sorting)
for [`MarkedPopulationProblem`](@ref). Supports both [`SeparableClock`](@ref) and
[`GeneralClock`](@ref) and serves as the reference oracle for [`MarkedHeapSolver`](@ref).
"""
struct MarkedScanSolver <: AbstractMarkedSolver
    max_events::Int
    tie_tol::Float64
    function MarkedScanSolver(; max_events::Integer = 10_000_000, tie_tol::Real = 0.0)
        me = Int(max_events)
        tt = Float64(tie_tol)
        me >= 1 || throw(ArgumentError("MarkedScanSolver requires max_events >= 1; got $me."))
        (isfinite(tt) && tt >= 0.0) || throw(ArgumentError("MarkedScanSolver requires finite tie_tol >= 0; got $tt."))
        return new(me, tt)
    end
end

"""
    MarkedHeapSolver(; max_events = 10_000_000, tie_tol = 0.0)

Min-heap solver with versioned lazy invalidation and scalar shared crowding clock `C(t)`
for [`SeparableClock`](@ref) problems (ADR-009 / SK-02). Individual heap operations cost
`O(log H)` in stored heap size `H` (which can exceed living `N` after culls/events until
deferred compaction); periodic bottom-up heap compaction costs `O(S_alloc + N)` over
allocated slot capacity `S_alloc`. Callbacks requiring a population snapshot (`offspring_mark`,
`mate_selector`, custom state-dependent callbacks, or census saves) scan allocated slots
in `O(S_alloc)` plus mark-copy cost. Simultaneous tie batches of size `B` require
`O(B log H)` queue operations (excluding stale-entry cleanup, deferred compaction, `O(K_u)`
user-knot enumeration when `hazard_knots_fn !== nothing`, and any `O(B S_alloc)` callback
snapshots).
"""
struct MarkedHeapSolver <: AbstractMarkedSolver
    max_events::Int
    tie_tol::Float64
    function MarkedHeapSolver(; max_events::Integer = 10_000_000, tie_tol::Real = 0.0)
        me = Int(max_events)
        tt = Float64(tie_tol)
        me >= 1 || throw(ArgumentError("MarkedHeapSolver requires max_events >= 1; got $me."))
        (isfinite(tt) && tt >= 0.0) || throw(ArgumentError("MarkedHeapSolver requires finite tie_tol >= 0; got $tt."))
        return new(me, tt)
    end
end

# ---------------------------------------------------------------------------
# Individual, Draw, State, Action, Event & Pedigree Types
# ---------------------------------------------------------------------------

"""
    IndividualRecord{ID, M}

Biological individual record for [`MarkedPopulationProblem`](@ref) (ADR-009).
Biological identity is carried by `id` and `lineage::LineageKey`, never by
internal vector storage slot.
"""
mutable struct IndividualRecord{ID, M}
    const id::ID
    const lineage::LineageKey
    const parent1::Union{Nothing, ID}
    const parent2::Union{Nothing, ID}
    const birth_time::Float64
    mark::M
    birth_count::Int
    alive::Bool
    const lineage_path::Union{Nothing, Tuple{Int128, Vector{Int}}}
end

@inline _canon_time(t::Float64)::Float64 = (t == 0.0 ? 0.0 : t)

@inline function _detach_record(r::IndividualRecord{ID, M})::IndividualRecord{ID, M} where {ID, M}
    lp = r.lineage_path === nothing ? nothing : (r.lineage_path[1], copy(r.lineage_path[2]))
    return IndividualRecord{ID, M}(r.id, r.lineage, r.parent1, r.parent2, r.birth_time,
                                   deepcopy(r.mark), r.birth_count, r.alive, lp)
end

function IndividualRecord(id::ID, lineage::LineageKey, mark::M;
                          parent1::Union{Nothing, ID} = nothing,
                          parent2::Union{Nothing, ID} = nothing,
                          birth_time::Real = 0.0,
                          birth_count::Integer = 0,
                          alive::Bool = true,
                          lineage_path = nothing) where {ID, M}
    bt = _canon_time(Float64(birth_time))
    isfinite(bt) || throw(ArgumentError("IndividualRecord birth_time must be finite; got $bt."))
    (parent1 === nothing && parent2 !== nothing) &&
        throw(ArgumentError("IndividualRecord cannot have parent2 without parent1."))
    bc = Int(birth_count)
    bc >= 0 || throw(ArgumentError("IndividualRecord birth_count must be >= 0; got $bc."))
    lp = lineage_path === nothing ? nothing : (Int128(lineage_path[1]), Int[Int(x) for x in lineage_path[2]])
    return IndividualRecord{ID, M}(id, lineage, parent1, parent2, bt, mark, bc, alive, lp)
end

"""
    founder_individual(idx::Integer, mark::M; birth_time = 0.0, track_path = false) -> IndividualRecord{LineageKey, M}

Construct a 1-based founder `IndividualRecord` with deterministic `LineageKey`
identity `founder_lineage_key(idx)`.
"""
function founder_individual(idx::Integer, mark::M; birth_time::Real = 0.0,
                            track_path::Bool = false) where {M}
    key = founder_lineage_key(idx)
    bt = _canon_time(Float64(birth_time))
    isfinite(bt) || throw(ArgumentError("founder_individual birth_time must be finite; got $bt."))
    lp = track_path ? (Int128(UInt64(idx)), Int[]) : nothing
    return IndividualRecord{LineageKey, M}(key, key, nothing, nothing, bt, mark, 0, true, lp)
end

"""
    MarkedDraws{NT <: AbstractSellkeNoise}

Keyed noise handle passed to `offspring_mark` and `mate_selector` callbacks so
user callbacks draw purely from deterministic Philox lanes without global RNG state.

Note: `draw_mutation_normal(d, step)` and `draw_mutation_uniform(d, step)` (and
analogously `draw_segregation_normal` / `draw_segregation_uniform`) share the same
`(lane, step)` coordinate via inverse-CDF transform. Callers requiring independent
occurrence and effect draws must pass distinct `step` values (e.g. `step = 1` for
occurrence and `step = 2` for effect).
"""
struct MarkedDraws{NT <: AbstractSellkeNoise}
    noise::NT
    child_key::LineageKey
    parent_key::LineageKey
    opportunity::Int
end

@inline draw_mutation_normal(d::MarkedDraws, step::Integer = 1)::Float64 =
    draw_normal(d.noise, LANE_MARK_MUTATION, d.child_key, step)
@inline draw_mutation_uniform(d::MarkedDraws, step::Integer = 1)::Float64 =
    draw_uniform(d.noise, LANE_MARK_MUTATION, d.child_key, step)
@inline draw_segregation_normal(d::MarkedDraws, step::Integer = 1)::Float64 =
    draw_normal(d.noise, LANE_MARK_SEGREGATION, d.child_key, step)
@inline draw_segregation_uniform(d::MarkedDraws, step::Integer = 1)::Float64 =
    draw_uniform(d.noise, LANE_MARK_SEGREGATION, d.child_key, step)
@inline draw_mate_uniform(d::MarkedDraws, step::Integer = 1)::Float64 =
    draw_uniform(d.noise, LANE_MARK_MATE, d.child_key, step)
@inline draw_env_uniform(d::MarkedDraws, step::Integer = 1)::Float64 =
    draw_uniform(d.noise, LANE_MARK_ENV, d.child_key, step)
@inline draw_obs_uniform(d::MarkedDraws, step::Integer = 1)::Float64 =
    draw_uniform(d.noise, LANE_MARK_OBS, d.child_key, step)

"""
    MarkedPopulationState{ID, M, E}

Read-only population snapshot passed to rate, mark, mate, and census callbacks.
`individuals` contains living records (use [`living_individuals_sorted`](@ref)
when canonical `LineageKey` order is required).
"""
struct MarkedPopulationState{ID, M, E}
    individuals::Vector{IndividualRecord{ID, M}}
    n_alive::Int
    t::Float64
    crowding_clock::Float64
    environment::E
end

"""
    living_individuals_sorted(state::MarkedPopulationState) -> Vector{IndividualRecord}

Return living individuals sorted in canonical `LineageKey` order (invariant to
internal slot recycling or input ordering).
"""
function living_individuals_sorted(state::MarkedPopulationState{ID, M, E}) where {ID, M, E}
    out = IndividualRecord{ID, M}[rec for rec in state.individuals if rec.alive]
    sort!(out; by = r -> r.lineage)
    return out
end

"""
    MarkedAction(time, apply!; id = :action, invalidates = :all, can_introduce = false)

Scheduled deterministic intervention/policy action at `time`.
`apply!(ctx)` receives a mutable action context supporting:
- `ctx.t`: action time
- `ctx.environment`: current environment
- `set_environment!(ctx, new_env)`: replace environment
- `introduce!(ctx, mark; founder_id = nothing)`: introduce a new individual (requires `can_introduce = true`)
- `cull!(ctx, predicate)`: remove living individuals matching `predicate(rec) == true`

`invalidates` declares which cached clocks must be refreshed (`:none`, `:intrinsic`,
`:crowding`, `:births`, or `:all`).
"""
struct MarkedAction{F}
    time::Float64
    id::Symbol
    apply!::F
    invalidates::Symbol
    can_introduce::Bool
    function MarkedAction(time::Real, apply!::F;
                          id::Symbol = :action,
                          invalidates::Symbol = :all,
                          can_introduce::Bool = false) where {F}
        tf = _canon_time(Float64(time))
        isfinite(tf) || throw(ArgumentError("MarkedAction time must be finite; got $tf."))
        invalidates in (:none, :intrinsic, :crowding, :births, :all) ||
            throw(ArgumentError("MarkedAction invalidates must be :none, :intrinsic, :crowding, :births, or :all; got :$invalidates."))
        return new{F}(tf, id, apply!, invalidates, can_introduce)
    end
end

"""
    EventRecord{ID, M}

Structured biological/policy event record emitted when `save_events = true`.
"""
struct EventRecord{ID, M}
    time::Float64
    kind::Symbol
    subject_id::Union{Nothing, ID}
    parent1_id::Union{Nothing, ID}
    parent2_id::Union{Nothing, ID}
    local_ordinal::Int
    pre_n::Int
    post_n::Int
    cause::Symbol
    mark::Union{Nothing, M}
end

"""
    PedigreeEdge{ID}

Directed parent-to-offspring pedigree DAG edge (`parent2_id === nothing` for clonal births).
"""
struct PedigreeEdge{ID}
    child_id::ID
    parent1_id::Union{Nothing, ID}
    parent2_id::Union{Nothing, ID}
    birth_time::Float64
    local_ordinal::Int
end

# ---------------------------------------------------------------------------
# Extended-Exponent Floating-Point & IEEE Bit-Bisection Helpers (V01-V07)
# ---------------------------------------------------------------------------

struct _EF
    m::Float64  # 0.0 or 0.5 <= abs(m) < 1.0
    e::Int
end

@inline function _ef(x::Float64)::_EF
    x == 0.0 && return _EF(0.0, 0)
    m, e = frexp(x)
    return _EF(m, e)
end

@inline _ef_neg(a::_EF)::_EF = _EF(-a.m, a.e)
@inline _ef_ldexp(a::_EF, k::Int)::_EF = a.m == 0.0 ? _EF(0.0, 0) : _EF(a.m, a.e + k)

@inline function _ef_add(a::_EF, b::_EF)::_EF
    a.m == 0.0 && return b
    b.m == 0.0 && return a
    if a.e < b.e
        a, b = b, a
    end
    de = b.e - a.e
    de < -100 && return a
    s = a.m + ldexp(b.m, de)
    s == 0.0 && return _EF(0.0, 0)
    ms, es = frexp(s)
    return _EF(ms, a.e + es)
end

@inline _ef_sub(a::_EF, b::_EF)::_EF = _ef_add(a, _ef_neg(b))

@inline function _ef_mul(a::_EF, b::_EF)::_EF
    (a.m == 0.0 || b.m == 0.0) && return _EF(0.0, 0)
    mp, ep = frexp(a.m * b.m)
    return _EF(mp, a.e + b.e + ep)
end

@inline function _ef_div(a::_EF, b::_EF)::_EF
    a.m == 0.0 && return _EF(0.0, 0)
    mq, eq = frexp(a.m / b.m)
    return _EF(mq, a.e - b.e + eq)
end

@inline function _ef_to_f64(a::_EF)::Float64
    a.m == 0.0 && return 0.0
    a.e > 1024 && return copysign(Inf, a.m)
    a.e < -1075 && return 0.0
    return ldexp(a.m, a.e)
end

@inline function _ef_cmp(a::_EF, b::_EF)::Int
    sa = a.m == 0.0 ? 0 : (a.m > 0.0 ? 1 : -1)
    sb = b.m == 0.0 ? 0 : (b.m > 0.0 ? 1 : -1)
    sa != sb && return sa < sb ? -1 : 1
    sa == 0 && return 0
    if a.e != b.e
        return (a.e < b.e) == (sa > 0) ? -1 : 1
    end
    return a.m < b.m ? -1 : (a.m > b.m ? 1 : 0)
end

@inline _ef_ge(a::_EF, b::_EF)::Bool = _ef_cmp(a, b) >= 0
@inline _ef_gt(a::_EF, b::_EF)::Bool = _ef_cmp(a, b) > 0
@inline _ef_le(a::_EF, b::_EF)::Bool = _ef_cmp(a, b) <= 0
@inline _ef_lt(a::_EF, b::_EF)::Bool = _ef_cmp(a, b) < 0

# Exact TwoSum in extended-exponent representation for compensated segment accumulation (V05)
@inline function _ef_twosum(a::_EF, b::_EF)::Tuple{_EF, _EF}
    a.m == 0.0 && return (b, _EF(0.0, 0))
    b.m == 0.0 && return (a, _EF(0.0, 0))
    if a.e < b.e
        a, b = b, a
    end
    de = b.e - a.e
    de < -107 && return (a, b)
    bs = ldexp(b.m, de)
    s = a.m + bs
    bb = s - a.m
    err = (a.m - (s - bb)) + (bs - bb)
    hi = if s == 0.0
        _EF(0.0, 0)
    else
        ms, es = frexp(s)
        _EF(ms, a.e + es)
    end
    lo = if err == 0.0
        _EF(0.0, 0)
    else
        me, ee = frexp(err)
        _EF(me, a.e + ee)
    end
    return (hi, lo)
end

@inline function _ef_comp_add(s_hi::_EF, s_lo::_EF, x::_EF)::Tuple{_EF, _EF}
    hi1, err1 = _ef_twosum(s_hi, x)
    lo1 = _ef_add(s_lo, err1)
    return _ef_twosum(hi1, lo1)
end

# Strictly order-preserving map between canonicalized finite Float64 (-0.0 -> +0.0) and UInt64
# for exact 64-step bit-bisection (V01, V06, W04)
@inline function _f64_to_ordered_u64(x::Float64)::UInt64
    xn = _canon_time(x)
    u = reinterpret(UInt64, xn)
    return (u & 0x8000000000000000) != 0 ? ~u : (u ⊻ 0x8000000000000000)
end

@inline function _ordered_u64_to_f64(k::UInt64)::Float64
    u = (k & 0x8000000000000000) != 0 ? (k ⊻ 0x8000000000000000) : ~k
    return _canon_time(reinterpret(Float64, u))
end

@inline function _validate_hazard_interval(t0::Float64, t1::Float64)
    (isfinite(t0) && isfinite(t1)) ||
        throw(DomainError((t0, t1), "Hazard interval endpoints must be finite; got ($t0, $t1)."))
    return nothing
end

@inline function _validate_hazard_target(target::Float64)
    isnan(target) && throw(DomainError(target, "invert_hazard target must not be NaN."))
    return nothing
end

# ---------------------------------------------------------------------------
# Integrated Intrinsic-Hazard, Birth-Hazard & Crowding Primitives (SK-02)
# ---------------------------------------------------------------------------

"""
    AbstractIntrinsicHazard

Abstract supertype for integrated hazard specifications supporting
`hazard_integral(h, mark, t0, t1, env)`, `hazard_knots(h, env)`, and
`invert_hazard(h, mark, t0, t1, target, env)`. Can be passed as `intrinsic_hazard`,
`birth_hazard`, or `crowding_integral` in [`MarkedPopulationProblem`](@ref).
"""
abstract type AbstractIntrinsicHazard end

"""
    ConstantHazard(rate::Real)

Constant non-negative hazard `h(t) = rate`.
"""
struct ConstantHazard <: AbstractIntrinsicHazard
    rate::Float64
    function ConstantHazard(rate::Real)
        rf = Float64(rate)
        (isfinite(rf) && rf >= 0.0) || throw(ArgumentError("ConstantHazard requires finite rate >= 0; got $rf."))
        return new(rf)
    end
end

@inline hazard_knots(::ConstantHazard, env) = ()
@inline function hazard_integral(h::ConstantHazard, mark, t0::Float64, t1::Float64, env)::Float64
    _validate_hazard_interval(t0, t1)
    t0c, t1c = _canon_time(t0), _canon_time(t1)
    t1c <= t0c && return 0.0
    h.rate == 0.0 && return 0.0
    L_ef = _ef_sub(_ef(t1c), _ef(t0c))
    return _ef_to_f64(_ef_mul(_ef(h.rate), L_ef))
end
# Exact real-number sign of rate * (d_hi + d_lo) - (t_hi + t_lo) for finite Float64s (X01, X10, X11).
# O(1) fast path in _EF whenever separated by > 1e-13 relative margin; 256-bit BigFloat + exact Rational{BigInt} tie-breaker.
function _exact_rate_span_cmp(rate::Float64, d_hi::Float64, d_lo::Float64,
                              t_hi::Float64, t_lo::Float64)::Int
    D_ef = _ef_add(_ef(d_hi), _ef(d_lo))
    H_ef = _ef_mul(_ef(rate), D_ef)
    T_ef = _ef_add(_ef(t_hi), _ef(t_lo))
    if H_ef.m > 0.0 && T_ef.m > 0.0
        _ef_gt(H_ef, _ef_mul(_ef(1.0 + 1e-13), T_ef)) && return 1
        _ef_lt(_ef_mul(_ef(1.0 + 1e-13), H_ef), T_ef) && return -1
    elseif H_ef.m < 0.0 && T_ef.m > 0.0
        return -1
    elseif H_ef.m > 0.0 && T_ef.m < 0.0
        return 1
    end
    s_bf = setprecision(BigFloat, 256) do
        H_bf = BigFloat(rate) * (BigFloat(d_hi) + BigFloat(d_lo))
        T_bf = BigFloat(t_hi) + BigFloat(t_lo)
        diff_bf = H_bf - T_bf
        tol_bf = ldexp(max(abs(H_bf), abs(T_bf)), -200)
        if diff_bf > tol_bf
            return 1
        elseif diff_bf < -tol_bf
            return -1
        end
        return 0
    end
    s_bf != 0 && return s_bf
    H_rat = Rational{BigInt}(rate) * (Rational{BigInt}(d_hi) + Rational{BigInt}(d_lo))
    T_rat = Rational{BigInt}(t_hi) + Rational{BigInt}(t_lo)
    return H_rat > T_rat ? 1 : (H_rat < T_rat ? -1 : 0)
end

function invert_hazard(h::ConstantHazard, mark, t0::Float64, t1::Float64, target::Float64, env)::Tuple{Bool, Float64}
    _validate_hazard_interval(t0, t1)
    _validate_hazard_target(target)
    t0c, t1c = _canon_time(t0), _canon_time(t1)
    target <= 0.0 && return (true, t0c)
    t1c <= t0c && return (false, 0.0)
    h.rate == 0.0 && return (false, 0.0)
    L_ef = _ef_sub(_ef(t1c), _ef(t0c))
    r_ef = _ef(h.rate)
    H_ef = _ef_mul(r_ef, L_ef)
    isinf(target) && return (false, _ef_to_f64(H_ef))
    # X10: Exact real-number endpoint check (never accepts rounded 53-bit equality when rate*(t1-t0) < target)
    _exact_rate_span_cmp(h.rate, t1c, -t0c, target, 0.0) < 0 && return (false, _ef_to_f64(H_ef))
    # X01 / W02: Direct _EF estimate + O(1) 1-ULP exact check, falling back to <=64-step ordered-UInt64 bit-bisection
    # (never walks prevfloat/nextfloat linearly across subnormals or near-zero rounding plateaus).
    dt_ef = _ef_div(_ef(target), r_ef)
    t_cand = clamp(_canon_time(_ef_to_f64(_ef_add(_ef(t0c), dt_ef))), t0c, t1c)
    if _exact_rate_span_cmp(h.rate, t_cand, -t0c, target, 0.0) >= 0
        if t_cand == t0c || _exact_rate_span_cmp(h.rate, prevfloat(t_cand), -t0c, target, 0.0) < 0
            return (true, _canon_time(t_cand))
        end
    else
        t_next = nextfloat(t_cand)
        if t_next <= t1c && _exact_rate_span_cmp(h.rate, t_next, -t0c, target, 0.0) >= 0
            return (true, _canon_time(t_next))
        end
    end
    lo_k = _f64_to_ordered_u64(t0c)
    hi_k = _f64_to_ordered_u64(t1c)
    while lo_k + UInt64(1) < hi_k
        mid_k = lo_k + ((hi_k - lo_k) >> 1)
        mid = _ordered_u64_to_f64(mid_k)
        if _exact_rate_span_cmp(h.rate, mid, -t0c, target, 0.0) >= 0
            hi_k = mid_k
        else
            lo_k = mid_k
        end
    end
    return (true, _canon_time(clamp(_ordered_u64_to_f64(hi_k), t0c, t1c)))
end

# Compensated double-double helpers (106-bit relative elapsed clock for W06-W10, X02, X05, X10, X11)
@inline function _dd_twosum(a::Float64, b::Float64)::Tuple{Float64, Float64}
    s = a + b
    bb = s - a
    err = (a - (s - bb)) + (b - bb)
    return (s, err)
end

@inline function _dd_twoprod(a::Float64, b::Float64)::Tuple{Float64, Float64}
    p = a * b
    !isfinite(p) && return (p, 0.0)
    e = fma(a, b, -p)
    return (p, isfinite(e) ? e : 0.0)
end

@inline function _dd_add(a_hi::Float64, a_lo::Float64, b_hi::Float64, b_lo::Float64)::Tuple{Float64, Float64}
    s, e = _dd_twosum(a_hi, b_hi)
    e += a_lo + b_lo
    return _dd_twosum(s, e)
end

@inline function _dd_sub(a_hi::Float64, a_lo::Float64, b_hi::Float64, b_lo::Float64)::Tuple{Float64, Float64}
    return _dd_add(a_hi, a_lo, -b_hi, -b_lo)
end

@inline function _dd_mul(a_hi::Float64, a_lo::Float64, b_hi::Float64, b_lo::Float64)::Tuple{Float64, Float64}
    p, e = _dd_twoprod(a_hi, b_hi)
    !isfinite(p) && return (p, 0.0)
    e += a_hi * b_lo + a_lo * b_hi
    return isfinite(e) ? _dd_twosum(p, e) : (p, 0.0)
end

@inline function _dd_div_f64(a_hi::Float64, a_lo::Float64, b::Float64)::Tuple{Float64, Float64}
    q1 = _ef_to_f64(_ef_div(_ef_add(_ef(a_hi), _ef(a_lo)), _ef(b)))
    (!isfinite(q1) || q1 == 0.0) && return (q1, 0.0)
    p = q1 * b
    if isfinite(p) && abs(p) > 1e-290 && abs(p) < 1e290
        e = fma(q1, b, -p)
        r_hi, r_lo = _dd_sub(a_hi, a_lo, p, e)
        q2 = (r_hi + r_lo) / b
        return isfinite(q2) ? _dd_twosum(q1, q2) : (q1, 0.0)
    end
    return (q1, 0.0)
end

# Compensated absolute Float64 reconstruction from (t0, τ_hi, τ_lo) (X05)
@inline function _dd_abs_f64(t0::Float64, τ_hi::Float64, τ_lo::Float64)::Float64
    s_hi, _ = _dd_add(_canon_time(t0), 0.0, τ_hi, τ_lo)
    return _canon_time(s_hi)
end

@inline function _dd_cmp(a_hi::Float64, a_lo::Float64, b_hi::Float64, b_lo::Float64)::Int
    a_hi < b_hi && return -1
    a_hi > b_hi && return 1
    a_lo < b_lo && return -1
    a_lo > b_lo && return 1
    return 0
end

@inline _dd_le(a_hi::Float64, a_lo::Float64, b_hi::Float64, b_lo::Float64)::Bool =
    _dd_cmp(a_hi, a_lo, b_hi, b_lo) <= 0
@inline _dd_lt(a_hi::Float64, a_lo::Float64, b_hi::Float64, b_lo::Float64)::Bool =
    _dd_cmp(a_hi, a_lo, b_hi, b_lo) < 0
@inline _dd_gt(a_hi::Float64, a_lo::Float64, b_hi::Float64, b_lo::Float64)::Bool =
    _dd_cmp(a_hi, a_lo, b_hi, b_lo) > 0

# Relative-offset exact inversion on compensated [τa, τb] for ConstantHazard (W02, W06, W07, W09, X10, X11)
# 106-bit relative-offset integration & inversion for ConstantHazard (W02, W06-W09, X10-X11, Y07)
@inline function _rat_to_dd_exact(r::Rational{BigInt})::Tuple{Float64, Float64}
    r == 0 && return (0.0, 0.0)
    return setprecision(BigFloat, 256) do
        v = BigFloat(r)
        hi = Float64(v)
        lo = Float64(v - BigFloat(hi))
        _dd_twosum(hi, lo)
    end
end

@inline function _invert_hazard_rel_dd2(h::ConstantHazard, mark, t0::Float64,
                                        τa_hi::Float64, τa_lo::Float64,
                                        τb_hi::Float64, τb_lo::Float64,
                                        target_hi::Float64, target_lo::Float64, env,
                                        t_base_bf::Union{Nothing, BigFloat} = nothing,
                                        target_exact_r::Union{Nothing, Rational{BigInt}} = nothing)::Tuple{Bool, Float64, Float64}
    _validate_hazard_target(target_hi)
    if target_exact_r !== nothing && target_exact_r <= 0
        return (true, τa_hi, τa_lo)
    end
    (target_hi < 0.0 || (target_hi == 0.0 && target_lo <= 0.0)) && return (true, τa_hi, τa_lo)
    d_hi, d_lo = _dd_sub(τb_hi, τb_lo, τa_hi, τa_lo)
    (d_hi < 0.0 || (d_hi == 0.0 && d_lo <= 0.0) || h.rate == 0.0) && return (false, 0.0, 0.0)
    L_ef = _ef_add(_ef(d_hi), _ef(d_lo))
    r_ef = _ef(h.rate)
    H_ef = _ef_mul(r_ef, L_ef)
    isinf(target_hi) && return (false, _ef_to_f64(H_ef), 0.0)
    if t_base_bf === nothing && target_exact_r !== nothing && isfinite(h.rate) && 1e-15 <= abs(h.rate) <= 1e12
        τa_r = Rational{BigInt}(τa_hi) + Rational{BigInt}(τa_lo)
        τb_r = Rational{BigInt}(τb_hi) + Rational{BigInt}(τb_lo)
        τ_r = τa_r + target_exact_r // Rational{BigInt}(h.rate)
        τ_r > τb_r && return (false, _ef_to_f64(H_ef), 0.0)
        h_hi, h_lo = _rat_to_dd_exact(τ_r)
        if _dd_gt(h_hi, h_lo, τb_hi, τb_lo)
            return (true, τb_hi, τb_lo)
        elseif _dd_lt(h_hi, h_lo, τa_hi, τa_lo)
            return (true, τa_hi, τa_lo)
        end
        return (true, h_hi, h_lo)
    end
    _exact_rate_span_cmp(h.rate, d_hi, d_lo, target_hi, target_lo) < 0 && return (false, _ef_to_f64(H_ef), 0.0)
    dt_hi, dt_lo = _dd_div_f64(target_hi, target_lo, h.rate)
    h_hi, h_lo = _dd_add(τa_hi, τa_lo, dt_hi, dt_lo)
    if _dd_gt(h_hi, h_lo, τb_hi, τb_lo)
        return (true, τb_hi, τb_lo)
    elseif _dd_lt(h_hi, h_lo, τa_hi, τa_lo)
        return (true, τa_hi, τa_lo)
    end
    return (true, h_hi, h_lo)
end

@inline function _invert_hazard_rel_dd(h::ConstantHazard, mark, t0::Float64,
                                       τa_hi::Float64, τa_lo::Float64,
                                       τb_hi::Float64, τb_lo::Float64,
                                       target::Float64, env,
                                       t_base_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Bool, Float64, Float64}
    return _invert_hazard_rel_dd2(h, mark, t0, τa_hi, τa_lo, τb_hi, τb_lo, target, 0.0, env, t_base_bf)
end

@inline function _hazard_integral_rel_dd2(h::ConstantHazard, mark, t0::Float64,
                                          τa_hi::Float64, τa_lo::Float64,
                                          τb_hi::Float64, τb_lo::Float64, env,
                                          t_base_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Float64, Float64}
    d_hi, d_lo = _dd_sub(τb_hi, τb_lo, τa_hi, τa_lo)
    (d_hi < 0.0 || (d_hi == 0.0 && d_lo <= 0.0) || h.rate == 0.0) && return (0.0, 0.0)
    p_hi, p_lo = _dd_mul(h.rate, 0.0, d_hi, d_lo)
    if isfinite(p_hi) && p_hi != 0.0
        return (p_hi, p_lo)
    end
    return (_ef_to_f64(_ef_mul(_ef(h.rate), _ef_add(_ef(d_hi), _ef(d_lo)))), 0.0)
end

@inline function _hazard_integral_rel_dd(h::ConstantHazard, mark, t0::Float64,
                                         τa_hi::Float64, τa_lo::Float64,
                                         τb_hi::Float64, τb_lo::Float64, env,
                                         t_base_bf::Union{Nothing, BigFloat} = nothing)::Float64
    hi, lo = _hazard_integral_rel_dd2(h, mark, t0, τa_hi, τa_lo, τb_hi, τb_lo, env, t_base_bf)
    return hi + lo
end

"""
    PiecewiseLinearOptimum(knots::Vector{Float64}, values::Vector{Float64};
                           left_slope = 0.0, right_slope = 0.0)

Continuous piecewise-linear moving optimum `θ(t)` with knot times `knots` (strictly
increasing), values `values` at each knot, constant slope `left_slope` for `t < knots[1]`,
and constant slope `right_slope` for `t > knots[end]`.
"""
struct PiecewiseLinearOptimum
    knots::Vector{Float64}
    values::Vector{Float64}
    slopes::Vector{Float64}
    left_slope::Float64
    right_slope::Float64
    exact_slopes::Vector{Union{Nothing, Float64}}
    value_lo::Vector{Float64}
    has_value_lo::Bool
    function PiecewiseLinearOptimum(knots::AbstractVector{<:Real},
                                    values::AbstractVector{<:Real};
                                    left_slope::Real = 0.0,
                                    right_slope::Real = 0.0,
                                    exact_slopes::Union{Nothing, AbstractVector} = nothing,
                                    value_lo::Union{Nothing, AbstractVector{<:Real}} = nothing)
        ks = Float64[_canon_time(Float64(x)) for x in knots]
        vs = Float64[Float64(x) for x in values]
        length(ks) >= 1 || throw(ArgumentError("PiecewiseLinearOptimum requires at least 1 knot."))
        length(ks) == length(vs) || throw(ArgumentError("knots and values must have equal length."))
        all(isfinite, ks) && all(isfinite, vs) || throw(ArgumentError("knots and values must be finite."))
        for i in 2:length(ks)
            ks[i] > ks[i - 1] || throw(ArgumentError("PiecewiseLinearOptimum knots must be strictly increasing."))
        end
        ls, rs = Float64(left_slope), Float64(right_slope)
        (isfinite(ls) && isfinite(rs)) || throw(ArgumentError("left_slope and right_slope must be finite."))
        vlo = if value_lo === nothing
            zeros(Float64, length(vs))
        else
            length(value_lo) == length(vs) || throw(ArgumentError("value_lo length must equal length(values)."))
            Float64[Float64(x) for x in value_lo]
        end
        all(isfinite, vlo) || throw(ArgumentError("value_lo entries must be finite."))
        has_vlo = any(!iszero, vlo)
        nseg = max(0, length(ks) - 1)
        esl = Vector{Union{Nothing, Float64}}(undef, nseg)
        if exact_slopes === nothing
            fill!(esl, nothing)
        else
            length(exact_slopes) == nseg || throw(ArgumentError("exact_slopes length must equal length(knots) - 1."))
            for i in 1:nseg
                esl[i] = exact_slopes[i] === nothing ? nothing : Float64(exact_slopes[i])
            end
        end
        sl = Vector{Float64}(undef, nseg)
        @inbounds for i in 1:nseg
            sl[i] = esl[i] !== nothing ? esl[i]::Float64 :
                    _ef_to_f64(_ef_div(_ef_sub(_ef(vs[i + 1]), _ef(vs[i])),
                                       _ef_sub(_ef(ks[i + 1]), _ef(ks[i]))))
        end
        return new(ks, vs, sl, ls, rs, esl, vlo, has_vlo)
    end
end

"""
    ramp_hold_optimum(; initial = 0.0, speed = 0.0, stop = Inf, t0 = 0.0) -> PiecewiseLinearOptimum

Convenience constructor for `θ(t) = initial + speed * clamp(t - t0, 0, stop - t0)`.
"""
function ramp_hold_optimum(; initial::Real = 0.0, speed::Real = 0.0,
                           stop::Real = Inf, t0::Real = 0.0)::PiecewiseLinearOptimum
    init_f = Float64(initial)
    sp_f = Float64(speed)
    t0_f = _canon_time(Float64(t0))
    st_f = _canon_time(Float64(stop))
    (isfinite(init_f) && isfinite(sp_f) && isfinite(t0_f)) ||
        throw(ArgumentError("ramp_hold_optimum requires finite initial, speed, and t0."))
    isnan(st_f) && throw(ArgumentError("ramp_hold_optimum stop must not be NaN."))
    if !isfinite(st_f) || st_f <= t0_f
        return PiecewiseLinearOptimum([t0_f], [init_f]; left_slope = 0.0,
                                      right_slope = (st_f <= t0_f ? 0.0 : sp_f))
    end
    # W03 / X08 / Y11: Exact Rational{BigInt} endpoint decomposition preserves the low displacement
    # across arbitrary exponent gaps (e.g. initial = 1e100, speed = 1.0, stop = 1.0 => (1e100, 1.0)).
    end_rat = Rational{BigInt}(init_f) + Rational{BigInt}(sp_f) * (Rational{BigInt}(st_f) - Rational{BigInt}(t0_f))
    val_end = Float64(end_rat)
    isfinite(val_end) || throw(ArgumentError("ramp_hold_optimum endpoint value overflows Float64."))
    val_end_lo = Float64(end_rat - Rational{BigInt}(val_end))
    isfinite(val_end_lo) || (val_end_lo = 0.0)
    return PiecewiseLinearOptimum([t0_f, st_f], [init_f, val_end];
                                  left_slope = 0.0, right_slope = 0.0,
                                  exact_slopes = Union{Nothing, Float64}[sp_f],
                                  value_lo = Float64[0.0, val_end_lo])
end

# Y09: Direct trait-relative displacement x = (z - v_anchor) - v_slope * (t - t_anchor) in _EF
# returning (x_ef, v_ef, uncertain::Bool) so cancellation in (z - vs) vs v*(t - k) triggers escalation!
@inline function _optimum_segment_xv_ef(opt::PiecewiseLinearOptimum, t::Float64, z::Float64)::Tuple{_EF, _EF, Bool}
    tc = _canon_time(t)
    ks = opt.knots
    vs = opt.values
    vlo = opt.value_lo
    z_ef = _ef(z)
    if tc < ks[1]
        v_ef = _ef(opt.left_slope)
        dz_ef = _ef_sub(_ef_sub(z_ef, _ef(vs[1])), _ef(vlo[1]))
        vt_ef = _ef_mul(v_ef, _ef_sub(_ef(tc), _ef(ks[1])))
        x_ef = _ef_sub(dz_ef, vt_ef)
        sc = max(abs(z), abs(vs[1]), abs(vlo[1]), abs(_ef_to_f64(vt_ef)))
        unc = (sc > 0.0 && abs(_ef_to_f64(x_ef)) <= 1e-4 * sc)
        return (x_ef, v_ef, unc)
    elseif tc >= ks[end]
        v_ef = _ef(opt.right_slope)
        dz_ef = _ef_sub(_ef_sub(z_ef, _ef(vs[end])), _ef(vlo[end]))
        vt_ef = _ef_mul(v_ef, _ef_sub(_ef(tc), _ef(ks[end])))
        x_ef = _ef_sub(dz_ef, vt_ef)
        sc = max(abs(z), abs(vs[end]), abs(vlo[end]), abs(_ef_to_f64(vt_ef)))
        unc = (sc > 0.0 && abs(_ef_to_f64(x_ef)) <= 1e-4 * sc)
        return (x_ef, v_ef, unc)
    end
    idx = clamp(searchsortedlast(ks, tc), 1, length(ks) - 1)
    es = opt.exact_slopes[idx]
    if es !== nothing
        v_ef = _ef(es)
        dz_ef = _ef_sub(_ef_sub(z_ef, _ef(vs[idx])), _ef(vlo[idx]))
        vt_ef = _ef_mul(v_ef, _ef_sub(_ef(tc), _ef(ks[idx])))
        x_ef = _ef_sub(dz_ef, vt_ef)
        sc = max(abs(z), abs(vs[idx]), abs(vlo[idx]), abs(_ef_to_f64(vt_ef)))
        unc = (sc > 0.0 && abs(_ef_to_f64(x_ef)) <= 1e-4 * sc)
        return (x_ef, v_ef, unc)
    end
    v_ef = _ef_div(_ef_sub(_ef_add(_ef(vs[idx + 1]), _ef(vlo[idx + 1])), _ef_add(_ef(vs[idx]), _ef(vlo[idx]))),
                   _ef_sub(_ef(ks[idx + 1]), _ef(ks[idx])))
    d_left = _ef_sub(_ef(tc), _ef(ks[idx]))
    d_right = _ef_sub(_ef(ks[idx + 1]), _ef(tc))
    if _ef_lt(d_right, d_left)
        dz_ef = _ef_sub(_ef_sub(z_ef, _ef(vs[idx + 1])), _ef(vlo[idx + 1]))
        vt_ef = _ef_mul(v_ef, d_right)
        x_ef = _ef_add(dz_ef, vt_ef)
        sc = max(abs(z), abs(vs[idx + 1]), abs(vlo[idx + 1]), abs(_ef_to_f64(vt_ef)))
        unc = (sc > 0.0 && abs(_ef_to_f64(x_ef)) <= 1e-4 * sc)
        return (x_ef, v_ef, unc)
    else
        dz_ef = _ef_sub(_ef_sub(z_ef, _ef(vs[idx])), _ef(vlo[idx]))
        vt_ef = _ef_mul(v_ef, d_left)
        x_ef = _ef_sub(dz_ef, vt_ef)
        sc = max(abs(z), abs(vs[idx]), abs(vlo[idx]), abs(_ef_to_f64(vt_ef)))
        unc = (sc > 0.0 && abs(_ef_to_f64(x_ef)) <= 1e-4 * sc)
        return (x_ef, v_ef, unc)
    end
end

# Adaptive BigFloat precision covering arbitrary IEEE-754 exponent separation without cancellation (Y10, Y12)
function _quad_needed_bf_bits(opt::PiecewiseLinearOptimum, z::Float64,
                              bf::Float64, rf::Float64, wf::Float64,
                              ta::Float64, tb::Float64, target::Float64 = 0.0)::Int
    hi_e = -2000
    lo_e = 2000
    @inline function _upd(x::Float64)
        if x != 0.0 && isfinite(x)
            e = Base.exponent(x)
            e > hi_e && (hi_e = e)
            e < lo_e && (lo_e = e)
        end
    end
    _upd(z); _upd(bf); _upd(rf); _upd(wf); _upd(ta); _upd(tb); _upd(target)
    _upd(opt.knots[1]); _upd(opt.knots[end])
    _upd(opt.values[1]); _upd(opt.values[end])
    _upd(opt.value_lo[1]); _upd(opt.value_lo[end])
    _upd(opt.left_slope); _upd(opt.right_slope)
    if isfinite(tb - ta)
        _upd(tb - ta)
    end
    hi_e < lo_e && return 256
    gap = hi_e - lo_e
    return gap <= 120 ? 256 : min(4096, 256 + 2 * gap)
end

# Z05 / Z06: Safe detachment that deep-copies any non-isbits container (e.g. NamedTuple holding mutable Vectors)
@inline _detach_val(x) = isbits(x) ? x : deepcopy(x)

# Z03: Structural equality for PiecewiseLinearOptimum so unchanged actions never split QuadraticRampHazard clocks
function Base.:(==)(a::PiecewiseLinearOptimum, b::PiecewiseLinearOptimum)::Bool
    return a.knots == b.knots &&
           a.values == b.values &&
           a.value_lo == b.value_lo &&
           a.left_slope == b.left_slope &&
           a.right_slope == b.right_slope &&
           a.exact_slopes == b.exact_slopes
end

# Y17 / Z05: Safe trait extraction that never exposes mutable live marks (even inside immutable containers)
@inline function _safe_quad_trait(trait_of, mark)::Float64
    mk = _detach_val(mark)
    z = Float64(trait_of(mk))
    isfinite(z) || throw(DomainError(z, "QuadraticRampHazard requires finite trait value z; got $z."))
    return z
end

# Exact overflow/underflow-safe segment (value, slope) in extended-exponent _EF,
# evaluating from the nearer endpoint to eliminate large-span interpolation cancellation (W03, W04, X08).
@inline function _optimum_segment_value_slope_ef(opt::PiecewiseLinearOptimum, t::Float64)::Tuple{_EF, _EF}
    tc = _canon_time(t)
    ks = opt.knots
    vs = opt.values
    vlo = opt.value_lo
    if tc < ks[1]
        v_ef = _ef(opt.left_slope)
        θ_ef = _ef_add(_ef_add(_ef(vs[1]), _ef(vlo[1])), _ef_mul(v_ef, _ef_sub(_ef(tc), _ef(ks[1]))))
        return (θ_ef, v_ef)
    elseif tc >= ks[end]
        v_ef = _ef(opt.right_slope)
        θ_ef = _ef_add(_ef_add(_ef(vs[end]), _ef(vlo[end])), _ef_mul(v_ef, _ef_sub(_ef(tc), _ef(ks[end]))))
        return (θ_ef, v_ef)
    end
    idx = clamp(searchsortedlast(ks, tc), 1, length(ks) - 1)
    es = opt.exact_slopes[idx]
    if es !== nothing
        v_ef = _ef(es)
        θ_ef = _ef_add(_ef_add(_ef(vs[idx]), _ef(vlo[idx])), _ef_mul(v_ef, _ef_sub(_ef(tc), _ef(ks[idx]))))
        return (θ_ef, v_ef)
    end
    v_ef = _ef_div(_ef_sub(_ef_add(_ef(vs[idx + 1]), _ef(vlo[idx + 1])), _ef_add(_ef(vs[idx]), _ef(vlo[idx]))),
                   _ef_sub(_ef(ks[idx + 1]), _ef(ks[idx])))
    d_left = _ef_sub(_ef(tc), _ef(ks[idx]))
    d_right = _ef_sub(_ef(ks[idx + 1]), _ef(tc))
    θ_ef = if _ef_lt(d_right, d_left)
        _ef_sub(_ef_add(_ef(vs[idx + 1]), _ef(vlo[idx + 1])), _ef_mul(v_ef, d_right))
    else
        _ef_add(_ef_add(_ef(vs[idx]), _ef(vlo[idx])), _ef_mul(v_ef, d_left))
    end
    return (θ_ef, v_ef)
end

# O(1) indexed segment (x = z - θ(t), v = slope) in 256-bit BigFloat (X06, X08, X25)
@inline function _optimum_seg_xv_bf_by_idx(opt::PiecewiseLinearOptimum, seg::Int,
                                          t_bf::BigFloat, z_bf::BigFloat)::Tuple{BigFloat, BigFloat}
    ks = opt.knots
    vs = opt.values
    vlo = opt.value_lo
    nk = length(ks)
    if seg <= 0
        v_bf = BigFloat(opt.left_slope)
        x_bf = ((z_bf - BigFloat(vs[1])) - BigFloat(vlo[1])) - v_bf * (t_bf - BigFloat(ks[1]))
        return (x_bf, v_bf)
    elseif seg >= nk
        v_bf = BigFloat(opt.right_slope)
        x_bf = ((z_bf - BigFloat(vs[nk])) - BigFloat(vlo[nk])) - v_bf * (t_bf - BigFloat(ks[nk]))
        return (x_bf, v_bf)
    end
    es = opt.exact_slopes[seg]
    if es !== nothing
        v_bf = BigFloat(es)
        x_bf = ((z_bf - BigFloat(vs[seg])) - BigFloat(vlo[seg])) - v_bf * (t_bf - BigFloat(ks[seg]))
        return (x_bf, v_bf)
    end
    ka = BigFloat(ks[seg]); kb = BigFloat(ks[seg + 1])
    va = BigFloat(vs[seg]) + BigFloat(vlo[seg])
    vb = BigFloat(vs[seg + 1]) + BigFloat(vlo[seg + 1])
    v_bf = (vb - va) / (kb - ka)
    x_bf = if (kb - t_bf) < (t_bf - ka)
        ((z_bf - BigFloat(vs[seg + 1])) - BigFloat(vlo[seg + 1])) + v_bf * (kb - t_bf)
    else
        ((z_bf - BigFloat(vs[seg])) - BigFloat(vlo[seg])) - v_bf * (t_bf - ka)
    end
    return (x_bf, v_bf)
end

@inline function _optimum_start_seg_bf(ks::Vector{Float64}, t_bf::BigFloat)::Int
    nk = length(ks)
    t_bf < BigFloat(ks[1]) && return 0
    t_bf >= BigFloat(ks[nk]) && return nk
    lo_i, hi_i = 1, nk
    while lo_i + 1 < hi_i
        mid_i = (lo_i + hi_i) >>> 1
        if BigFloat(ks[mid_i]) <= t_bf
            lo_i = mid_i
        else
            hi_i = mid_i
        end
    end
    return lo_i
end

@inline function _quad_ramp_seg_integral_bf(u_bf::BigFloat, x_bf::BigFloat, v_bf::BigFloat,
                                            a_bf::BigFloat, w_bf::BigFloat)::BigFloat
    u_bf <= 0 && return BigFloat(0)
    vu = v_bf * u_bf
    xm = x_bf - vu / 2
    return a_bf * u_bf + (u_bf * (12 * xm * xm + vu * vu)) / (24 * w_bf)
end

# Exact Rational{BigInt} O(log K + K_active) integral for zero-rounding endpoint & tie certification (X06, X07, X08)
function _quad_ramp_interval_rat(opt::PiecewiseLinearOptimum, z::Float64,
                                 bf::Float64, rf::Float64, wf::Float64,
                                 ta::Float64, tb::Float64)::Rational{BigInt}
    tb <= ta && return Rational{BigInt}(0)
    ks = opt.knots
    vs = opt.values
    vlo = opt.value_lo
    nk = length(ks)
    z_r = Rational{BigInt}(z)
    a_r = Rational{BigInt}(bf) - Rational{BigInt}(rf)
    w_r = Rational{BigInt}(wf)
    ta_r = Rational{BigInt}(ta)
    tb_r = Rational{BigInt}(tb)
    seg = ta < ks[1] ? 0 : (ta >= ks[nk] ? nk : clamp(searchsortedlast(ks, ta), 1, nk - 1))
    cur = ta_r
    acc = Rational{BigInt}(0)
    while cur < tb_r
        next_t = seg < nk ? min(tb_r, Rational{BigInt}(ks[seg + 1])) : tb_r
        u = next_t - cur
        if u > 0
            if seg <= 0
                v_r = Rational{BigInt}(opt.left_slope)
                x_r = (z_r - (Rational{BigInt}(vs[1]) + Rational{BigInt}(vlo[1]))) - v_r * (cur - Rational{BigInt}(ks[1]))
            elseif seg >= nk
                v_r = Rational{BigInt}(opt.right_slope)
                x_r = (z_r - (Rational{BigInt}(vs[nk]) + Rational{BigInt}(vlo[nk]))) - v_r * (cur - Rational{BigInt}(ks[nk]))
            else
                es = opt.exact_slopes[seg]
                ka = Rational{BigInt}(ks[seg])
                va = Rational{BigInt}(vs[seg]) + Rational{BigInt}(vlo[seg])
                if es !== nothing
                    v_r = Rational{BigInt}(es)
                else
                    kb = Rational{BigInt}(ks[seg + 1])
                    vb = Rational{BigInt}(vs[seg + 1]) + Rational{BigInt}(vlo[seg + 1])
                    v_r = (vb - va) // (kb - ka)
                end
                x_r = (z_r - va) - v_r * (cur - ka)
            end
            vu = v_r * u
            xm = x_r - vu // 2
            acc += a_r * u + (u * (12 * xm * xm + vu * vu)) // (24 * w_r)
        end
        cur = next_t
        seg += 1
    end
    return acc
end

@inline function (opt::PiecewiseLinearOptimum)(t::Real)::Float64
    tf = _canon_time(Float64(t))
    isfinite(tf) || throw(DomainError(tf, "PiecewiseLinearOptimum evaluation requires finite t; got $tf."))
    θ_ef, _ = _optimum_segment_value_slope_ef(opt, tf)
    return _ef_to_f64(θ_ef)
end

@inline function _optimum_segment_value_slope(opt::PiecewiseLinearOptimum, t::Float64)::Tuple{Float64, Float64}
    θ_ef, v_ef = _optimum_segment_value_slope_ef(opt, _canon_time(t))
    return (_ef_to_f64(θ_ef), _ef_to_f64(v_ef))
end

# Overflow/underflow-free completed-square integral using (12*xm^2 + vu^2) / (24*w) to eliminate 1/12 rounding (V01-V04, W05)
@inline function _quad_ramp_seg_integral_ef(u_ef::_EF, x_ef::_EF, v_ef::_EF, a_ef::_EF, w_ef::_EF)::_EF
    u_ef.m <= 0.0 && return _EF(0.0, 0)
    lin_ef = _ef_mul(a_ef, u_ef)
    vu_ef = _ef_mul(v_ef, u_ef)
    xm_ef = _ef_sub(x_ef, _ef_ldexp(vu_ef, -1))
    if xm_ef.m == 0.0 && vu_ef.m == 0.0
        return lin_ef
    end
    xm2_12 = _ef_mul(_ef(12.0), _ef_mul(xm_ef, xm_ef))
    vu2 = _ef_mul(vu_ef, vu_ef)
    q_ef = _ef_div(_ef_mul(u_ef, _ef_add(xm2_12, vu2)), _ef_mul(_ef(24.0), w_ef))
    return _ef_add(lin_ef, q_ef)
end

@inline function _quad_ramp_seg_rate_ef(u_ef::_EF, x_ef::_EF, v_ef::_EF, a_ef::_EF, w_ef::_EF)::_EF
    d_ef = _ef_sub(x_ef, _ef_mul(v_ef, u_ef))
    d_ef.m == 0.0 && return a_ef
    q_ef = _ef_div(_ef_mul(d_ef, d_ef), _ef_ldexp(w_ef, 1))
    return _ef_add(a_ef, q_ef)
end

@inline function _quad_ramp_seg_integral(u::Float64, x::Float64, v::Float64, bm_r::Float64, w::Float64)::Float64
    u <= 0.0 && return 0.0
    return _ef_to_f64(_quad_ramp_seg_integral_ef(_ef(u), _ef(x), _ef(v), _ef(bm_r), _ef(w)))
end

@inline function _quad_ramp_seg_rate(u::Float64, x::Float64, v::Float64, bm_r::Float64, w::Float64)::Float64
    return _ef_to_f64(_quad_ramp_seg_rate_ef(_ef(u), _ef(x), _ef(v), _ef(bm_r), _ef(w)))
end

# Exact 256-bit BigFloat certified inversion over [0, L_f64] guaranteeing strict monotonicity even at stationary points (W01, W05)
function _invert_quad_ramp_seg_bf(L_f64::Float64, x_bf::BigFloat, v_bf::BigFloat,
                                  a_bf::BigFloat, w_bf::BigFloat, target_bf::BigFloat)::Tuple{Bool, Float64}
    target_bf <= 0 && return (true, 0.0)
    L_f64 <= 0.0 && return (false, 0.0)
    H_L = _quad_ramp_seg_integral_bf(BigFloat(L_f64), x_bf, v_bf, a_bf, w_bf)
    if H_L < target_bf
        return (false, Float64(H_L))
    end
    lo_b = reinterpret(UInt64, 0.0)
    hi_b = reinterpret(UInt64, L_f64)
    while lo_b + UInt64(1) < hi_b
        mid_b = lo_b + ((hi_b - lo_b) >> 1)
        mid = reinterpret(Float64, mid_b)
        Hm = _quad_ramp_seg_integral_bf(BigFloat(mid), x_bf, v_bf, a_bf, w_bf)
        if Hm >= target_bf
            hi_b = mid_b
        else
            lo_b = mid_b
        end
    end
    return (true, clamp(reinterpret(Float64, hi_b), 0.0, L_f64))
end

# Certified full-exponent-range inversion of _quad_ramp_seg_integral_ef(u) == target_ef over [0, L_f64]
# Uses fast _EF Newton + IEEE UInt64 bit-bisection with 256-bit BigFloat certification near stationary points/boundaries (V01-V04, W01).
function _invert_quad_ramp_seg_ef(L_f64::Float64, x_ef::_EF, v_ef::_EF,
                                  a_ef::_EF, w_ef::_EF, target_ef::_EF)::Tuple{Bool, Float64}
    target_ef.m <= 0.0 && return (true, 0.0)
    L_f64 <= 0.0 && return (false, 0.0)
    L_ef = _ef(L_f64)
    H_L_ef = _quad_ramp_seg_integral_ef(L_ef, x_ef, v_ef, a_ef, w_ef)
    if _ef_lt(H_L_ef, target_ef)
        return (false, _ef_to_f64(H_L_ef))
    end
    if v_ef.m == 0.0
        rate_ef = _quad_ramp_seg_rate_ef(_EF(0.0, 0), x_ef, v_ef, a_ef, w_ef)
        rate_ef.m <= 0.0 && return (false, 0.0)
        u0 = clamp(_ef_to_f64(_ef_div(target_ef, rate_ef)), 0.0, L_f64)
        while u0 < L_f64 && _ef_lt(_quad_ramp_seg_integral_ef(_ef(u0), x_ef, v_ef, a_ef, w_ef), target_ef)
            u0 = nextfloat(u0)
        end
        while u0 > 0.0 && _ef_ge(_quad_ramp_seg_integral_ef(_ef(prevfloat(u0)), x_ef, v_ef, a_ef, w_ef), target_ef)
            u0 = prevfloat(u0)
        end
        return (true, u0)
    end

    lo = 0.0
    hi = L_f64

    u_seed = NaN
    x_f = _ef_to_f64(x_ef); v_f = _ef_to_f64(v_ef); a_f = _ef_to_f64(a_ef); w_f = _ef_to_f64(w_ef); t_f = _ef_to_f64(target_ef)
    if isfinite(x_f) && isfinite(v_f) && isfinite(a_f) && isfinite(w_f) && isfinite(t_f) &&
       1e-80 < w_f < 1e80 && abs(x_f) < 1e80 && abs(v_f) < 1e80 && a_f < 1e80 && t_f < 1e80 &&
       abs(v_f * L_f64) > 1e-5 * max(abs(x_f), 1e-300)
        c0 = 6.0 * w_f * a_f
        y0 = -x_f
        q = y0 * (y0 * y0 + c0) + 6.0 * w_f * v_f * t_f
        if isfinite(c0) && isfinite(q)
            y = if c0 == 0.0
                cbrt(q)
            else
                p = c0 / 3.0
                h = 0.5 * q
                disc = hypot(h, p * sqrt(p))
                A = cbrt(h + copysign(disc, h))
                A == 0.0 ? 0.0 : (A - p / A)
            end
            u_c = (y + x_f) / v_f
            if isfinite(u_c) && lo < u_c < hi
                u_seed = u_c
            end
        end
    end
    if !(isfinite(u_seed) && lo < u_seed < hi)
        rate0_ef = _quad_ramp_seg_rate_ef(_EF(0.0, 0), x_ef, v_ef, a_ef, w_ef)
        if rate0_ef.m > 0.0
            u_lin = _ef_to_f64(_ef_div(target_ef, rate0_ef))
            if isfinite(u_lin) && lo < u_lin < hi
                u_seed = u_lin
            end
        end
    end

    u = if isfinite(u_seed) && lo < u_seed < hi
        u_seed
    else
        lo_b = reinterpret(UInt64, lo)
        hi_b = reinterpret(UInt64, hi)
        reinterpret(Float64, lo_b + ((hi_b - lo_b) >> 1))
    end

    for iter in 1:128
        lo_b = reinterpret(UInt64, lo)
        hi_b = reinterpret(UInt64, hi)
        (lo_b + UInt64(1) >= hi_b) && break

        u_ef = _ef(u)
        Hu_ef = _quad_ramp_seg_integral_ef(u_ef, x_ef, v_ef, a_ef, w_ef)
        if _ef_ge(Hu_ef, target_ef)
            hi = u
        else
            lo = u
        end

        lo_b = reinterpret(UInt64, lo)
        hi_b = reinterpret(UInt64, hi)
        (lo_b + UInt64(1) >= hi_b) && break

        u_next = NaN
        if (iter & 1) == 1
            dHu_ef = _quad_ramp_seg_rate_ef(u_ef, x_ef, v_ef, a_ef, w_ef)
            if dHu_ef.m > 0.0
                diff_ef = _ef_sub(Hu_ef, target_ef)
                step_f = _ef_to_f64(_ef_div(diff_ef, dHu_ef))
                if isfinite(step_f)
                    cand = u - step_f
                    if isfinite(cand) && lo < cand < hi
                        u_next = cand
                    end
                end
            end
        end
        if !(isfinite(u_next) && lo < u_next < hi)
            u_next = reinterpret(Float64, lo_b + ((hi_b - lo_b) >> 1))
        end
        u = u_next
    end
    u_hi = clamp(hi, 0.0, L_f64)
    # W01: Escalate to 256-bit BigFloat when root lies near a stationary point (dH * u << H)
    # where 53-bit Float64 evaluation can lose monotonicity (e.g. H(u) = 1.5*(1 - (1-u)^3) at u=1).
    dH_hi = _quad_ramp_seg_rate_ef(_ef(u_hi), x_ef, v_ef, a_ef, w_ef)
    slope_scale = _ef_mul(dH_hi, _ef(u_hi))
    if _ef_lt(_ef_mul(_ef(1e4), slope_scale), target_ef)
        return setprecision(BigFloat, 256) do
            x_bf = ldexp(BigFloat(x_ef.m), x_ef.e)
            v_bf = ldexp(BigFloat(v_ef.m), v_ef.e)
            a_bf = ldexp(BigFloat(a_ef.m), a_ef.e)
            w_bf = ldexp(BigFloat(w_ef.m), w_ef.e)
            t_bf = ldexp(BigFloat(target_ef.m), target_ef.e)
            _invert_quad_ramp_seg_bf(L_f64, x_bf, v_bf, a_bf, w_bf, t_bf)
        end
    end
    return (true, u_hi)
end

function _invert_quad_ramp_seg(L::Float64, x::Float64, v::Float64,
                               bm_r::Float64, w::Float64, target::Float64)::Tuple{Bool, Float64}
    _validate_hazard_target(target)
    target <= 0.0 && return (true, 0.0)
    L <= 0.0 && return (false, 0.0)
    isinf(target) && return (false, _quad_ramp_seg_integral(L, x, v, bm_r, w))
    return _invert_quad_ramp_seg_ef(L, _ef(x), _ef(v), _ef(bm_r), _ef(w), _ef(target))
end

"""
    QuadraticRampHazard(; b, r, w, optimum, trait_of = identity)

Intrinsic death hazard for the continuous-time clonal quantitative-genetics process
(Section 5.2 & 8.3):
`d_i(t) = (b - r) + (z_i - θ(t))^2 / (2w)` with `b >= max(r, 0)` and `w > 0`, where
`θ(t)` is a [`PiecewiseLinearOptimum`](@ref) (or read from `env` if `optimum === nothing`).
Uses the exponent-scaled completed-square segment integral, `O(log K + K_active)` knot
traversal, and safeguarded depressed-cubic / Newton–bisection inversion with 256-bit
`BigFloat` and exact `Rational{BigInt}` escalation for multi-segment, shifted-scale,
near-endpoint, and near-stationary regimes.
"""
struct QuadraticRampHazard{OPT, F} <: AbstractIntrinsicHazard
    b::Float64
    r::Float64
    w::Float64
    optimum::OPT
    trait_of::F
    function QuadraticRampHazard(; b::Real, r::Real, w::Real,
                                 optimum::OPT = nothing,
                                 trait_of::F = identity) where {OPT, F}
        bf, rf, wf = Float64(b), Float64(r), Float64(w)
        (isfinite(bf) && bf >= 0.0) || throw(ArgumentError("QuadraticRampHazard requires finite b >= 0; got $bf."))
        isfinite(rf) || throw(ArgumentError("QuadraticRampHazard requires finite r; got $rf."))
        bf >= max(rf, 0.0) ||
            throw(ArgumentError("QuadraticRampHazard requires b >= max(r, 0) for non-negative mortality; got b=$bf, r=$rf."))
        (isfinite(wf) && wf > 0.0) || throw(ArgumentError("QuadraticRampHazard requires finite w > 0; got $wf."))
        (optimum === nothing || optimum isa PiecewiseLinearOptimum) ||
            throw(ArgumentError("QuadraticRampHazard requires optimum to be PiecewiseLinearOptimum or nothing; got $(typeof(optimum))."))
        return new{OPT, F}(bf, rf, wf, optimum, trait_of)
    end
end

@inline function _resolve_quad_params(h::QuadraticRampHazard, env)
    if h.optimum !== nothing
        return (h.b, h.r, h.w, h.optimum)
    end
    # Allow environment NamedTuple/struct to override (b, r, w, optimum) across scheduled actions
    b_e = hasproperty(env, :b) ? Float64(getproperty(env, :b)) : h.b
    r_e = hasproperty(env, :r) ? Float64(getproperty(env, :r)) : h.r
    w_e = hasproperty(env, :w) ? Float64(getproperty(env, :w)) : h.w
    opt_e = getproperty(env, :optimum)
    (isfinite(b_e) && b_e >= 0.0) ||
        throw(DomainError(b_e, "QuadraticRampHazard epoch requires finite b >= 0; got $b_e."))
    isfinite(r_e) ||
        throw(DomainError(r_e, "QuadraticRampHazard epoch requires finite r; got $r_e."))
    b_e >= max(r_e, 0.0) ||
        throw(DomainError((b_e, r_e), "QuadraticRampHazard epoch violates b >= max(r, 0): b=$b_e, r=$r_e."))
    (isfinite(w_e) && w_e > 0.0) ||
        throw(DomainError(w_e, "QuadraticRampHazard epoch requires finite w > 0; got $w_e."))
    opt_e isa PiecewiseLinearOptimum ||
        throw(DomainError(opt_e, "QuadraticRampHazard epoch requires optimum::PiecewiseLinearOptimum; got $(typeof(opt_e))."))
    return (b_e, r_e, w_e, opt_e)
end

# Z03: Check whether a QuadraticRampHazard has identical resolved parameters across two environments
@inline function _quad_params_equal(h::QuadraticRampHazard, env_old, env_new)::Bool
    h.optimum !== nothing && return true
    p_old = _resolve_quad_params(h, env_old)
    p_new = _resolve_quad_params(h, env_new)
    return p_old[1] == p_new[1] && p_old[2] == p_new[2] && p_old[3] == p_new[3] && p_old[4] == p_new[4]
end

# Z11: Explicit compensated relative-time capability trait (never blindly exempt custom user subtypes)
@inline _supports_rel_dd(::Any)::Bool = false
@inline _supports_rel_dd(::ConstantHazard)::Bool = true
@inline _supports_rel_dd(::QuadraticRampHazard)::Bool = true

@inline function hazard_knots(h::QuadraticRampHazard, env)
    _, _, _, opt = _resolve_quad_params(h, env)
    return opt.knots
end

# Coalesce redundant collinear interior knots in O(log K + K_active) by index (W03-W05, X25).
@inline function _optimum_seg_slope_ef_by_idx(opt::PiecewiseLinearOptimum, seg::Int)::_EF
    nk = length(opt.knots)
    seg <= 0 && return _ef(opt.left_slope)
    seg >= nk && return _ef(opt.right_slope)
    es = opt.exact_slopes[seg]
    es !== nothing && return _ef(es)
    return _ef_div(_ef_sub(_ef_add(_ef(opt.values[seg + 1]), _ef(opt.value_lo[seg + 1])),
                           _ef_add(_ef(opt.values[seg]), _ef(opt.value_lo[seg]))),
                   _ef_sub(_ef(opt.knots[seg + 1]), _ef(opt.knots[seg])))
end

function _active_opt_breaks(opt::PiecewiseLinearOptimum, t0::Float64, t1::Float64)::Vector{Float64}
    t0c, t1c = _canon_time(t0), _canon_time(t1)
    ks = opt.knots
    nk = length(ks)
    breaks = Float64[]
    seg = t0c < ks[1] ? 0 : (t0c >= ks[nk] ? nk : clamp(searchsortedlast(ks, t0c), 1, nk - 1))
    prev_v = _optimum_seg_slope_ef_by_idx(opt, seg)
    i = seg + 1
    @inbounds while i <= nk && ks[i] < t1c
        if ks[i] > t0c
            next_v = _optimum_seg_slope_ef_by_idx(opt, i)
            if _ef_cmp(next_v, prev_v) != 0
                push!(breaks, ks[i])
                prev_v = next_v
            end
        end
        i += 1
    end
    return breaks
end

# O(log K + K_active) 256-bit BigFloat cumulative integral over arbitrary [ta_bf, tb_bf] (W03/W05/W06/X25)
function _quad_ramp_interval_bf(opt::PiecewiseLinearOptimum, z_bf::BigFloat,
                                a_bf::BigFloat, w_bf::BigFloat,
                                ta_bf::BigFloat, tb_bf::BigFloat)::BigFloat
    tb_bf <= ta_bf && return BigFloat(0)
    ks = opt.knots
    nk = length(ks)
    seg = _optimum_start_seg_bf(ks, ta_bf)
    cur = ta_bf
    acc = BigFloat(0)
    while cur < tb_bf
        next_t = seg < nk ? min(tb_bf, BigFloat(ks[seg + 1])) : tb_bf
        if next_t > cur
            x_bf, v_bf = _optimum_seg_xv_bf_by_idx(opt, seg, cur, z_bf)
            acc += _quad_ramp_seg_integral_bf(next_t - cur, x_bf, v_bf, a_bf, w_bf)
        end
        cur = next_t
        seg += 1
    end
    return acc
end

# Heuristic trigger for adaptive BigFloat path when Float64 coordinate cancellation could occur (W03-W06, X08, Y22)
@inline function _needs_quad_bf(opt::PiecewiseLinearOptimum, z::Float64, t0::Float64, t1::Float64, n_breaks::Int)::Bool
    n_breaks > 0 && return true
    opt.has_value_lo && return true
    span = abs(t1 - t0)
    (!isfinite(span) || span == 0.0) && return true
    scale = max(abs(t0), abs(t1), abs(z), abs(opt.knots[1]), abs(opt.knots[end]),
                abs(opt.values[1]), abs(opt.values[end]))
    return scale > 1e4 * span
end

function hazard_integral(h::QuadraticRampHazard, mark, t0::Float64, t1::Float64, env)::Float64
    _validate_hazard_interval(t0, t1)
    t0c, t1c = _canon_time(t0), _canon_time(t1)
    t1c <= t0c && return 0.0
    bf, rf, wf, opt = _resolve_quad_params(h, env)
    z = _safe_quad_trait(h.trait_of, mark)
    breaks = _active_opt_breaks(opt, t0c, t1c)
    if !_needs_quad_bf(opt, z, t0c, t1c, length(breaks))
        x_ef, vc_ef, unc = _optimum_segment_xv_ef(opt, t0c, z)
        if !unc
            a_ef = _ef_sub(_ef(bf), _ef(rf))
            w_ef = _ef(wf)
            L_ef = _ef_sub(_ef(t1c), _ef(t0c))
            return _ef_to_f64(_quad_ramp_seg_integral_ef(L_ef, x_ef, vc_ef, a_ef, w_ef))
        end
    end
    prec = _quad_needed_bf_bits(opt, z, bf, rf, wf, t0c, t1c)
    return setprecision(BigFloat, prec) do
        Float64(_quad_ramp_interval_bf(opt, BigFloat(z), BigFloat(bf) - BigFloat(rf), BigFloat(wf),
                                       BigFloat(t0c), BigFloat(t1c)))
    end
end

# Adaptive-precision BigFloat + exact Rational{BigInt} tie-breaker absolute-time inversion over [t0c, t1c]
# (handles W01-W05, X06-X09, Y09-Y12 uniformly).
function _invert_quad_ramp_abs_bf(opt::PiecewiseLinearOptimum, z::Float64, bf::Float64, rf::Float64, wf::Float64,
                                  t0c::Float64, t1c::Float64, target::Float64)::Tuple{Bool, Float64}
    prec = _quad_needed_bf_bits(opt, z, bf, rf, wf, t0c, t1c, target)
    return setprecision(BigFloat, prec) do
        z_bf = BigFloat(z)
        a_bf = BigFloat(bf) - BigFloat(rf)
        w_bf = BigFloat(wf)
        target_bf = BigFloat(target)
        t0_bf = BigFloat(t0c)
        t1_bf = BigFloat(t1c)
        target_rat = nothing
        tol_shift = -(prec - 56)

        @inline function _ge_target(t_f64::Float64, t_bf::BigFloat)::Tuple{Bool, BigFloat}
            H_bf = _quad_ramp_interval_bf(opt, z_bf, a_bf, w_bf, t0_bf, t_bf)
            diff_bf = H_bf - target_bf
            tol_bf = ldexp(max(abs(H_bf), abs(target_bf)), tol_shift)
            if diff_bf > tol_bf
                return (true, H_bf)
            elseif diff_bf < -tol_bf
                return (false, H_bf)
            end
            tr = target_rat === nothing ? (target_rat = Rational{BigInt}(target)) : target_rat
            H_rat = _quad_ramp_interval_rat(opt, z, bf, rf, wf, t0c, t_f64)
            return (H_rat >= tr, H_bf)
        end

        ok_end, H_tot = _ge_target(t1c, t1_bf)
        ok_end || return (false, Float64(H_tot))

        lo_k = _f64_to_ordered_u64(t0c)
        hi_k = _f64_to_ordered_u64(t1c)
        while lo_k + UInt64(1) < hi_k
            mid_k = lo_k + ((hi_k - lo_k) >> 1)
            mid = _ordered_u64_to_f64(mid_k)
            ok_m, _ = _ge_target(mid, BigFloat(mid))
            if ok_m
                hi_k = mid_k
            else
                lo_k = mid_k
            end
        end
        return (true, _canon_time(clamp(_ordered_u64_to_f64(hi_k), t0c, t1c)))
    end
end

function invert_hazard(h::QuadraticRampHazard, mark, t0::Float64, t1::Float64,
                       target::Float64, env)::Tuple{Bool, Float64}
    _validate_hazard_interval(t0, t1)
    _validate_hazard_target(target)
    t0c, t1c = _canon_time(t0), _canon_time(t1)
    target <= 0.0 && return (true, t0c)
    t1c <= t0c && return (false, 0.0)
    bf, rf, wf, opt = _resolve_quad_params(h, env)
    z = _safe_quad_trait(h.trait_of, mark)
    if isinf(target)
        return (false, hazard_integral(h, mark, t0c, t1c, env))
    end
    breaks = _active_opt_breaks(opt, t0c, t1c)
    if _needs_quad_bf(opt, z, t0c, t1c, length(breaks))
        return _invert_quad_ramp_abs_bf(opt, z, bf, rf, wf, t0c, t1c, target)
    end
    x_ef, vc_ef, unc_x = _optimum_segment_xv_ef(opt, t0c, z)
    if unc_x
        return _invert_quad_ramp_abs_bf(opt, z, bf, rf, wf, t0c, t1c, target)
    end
    a_ef = _ef_sub(_ef(bf), _ef(rf))
    w_ef = _ef(wf)
    target_ef = _ef(target)
    L_last = t1c - t0c
    H_last_ef = _quad_ramp_seg_integral_ef(_ef(L_last), x_ef, vc_ef, a_ef, w_ef)
    diff_end = _ef_to_f64(_ef_sub(H_last_ef, target_ef))
    if abs(diff_end) <= 1e-11 * target
        return _invert_quad_ramp_abs_bf(opt, z, bf, rf, wf, t0c, t1c, target)
    end
    if _ef_lt(H_last_ef, target_ef)
        return (false, _ef_to_f64(H_last_ef))
    end
    hit, val = _invert_quad_ramp_seg_ef(L_last, x_ef, vc_ef, a_ef, w_ef, target_ef)
    if !hit
        return _invert_quad_ramp_abs_bf(opt, z, bf, rf, wf, t0c, t1c, target)
    end
    dH_val = _quad_ramp_seg_rate_ef(_ef(val), x_ef, vc_ef, a_ef, w_ef)
    if _ef_lt(_ef_mul(_ef(1e4), _ef_mul(dH_val, _ef(val))), target_ef)
        return _invert_quad_ramp_abs_bf(opt, z, bf, rf, wf, t0c, t1c, target)
    end
    t_cand = clamp(_canon_time(t0c + val), t0c, t1c)
    u_abs = t_cand - t0c
    if (t_cand == t0c && val > 0.0) || u_abs <= 1e-11 * max(abs(t0c), abs(t_cand))
        return _invert_quad_ramp_abs_bf(opt, z, bf, rf, wf, t0c, t1c, target)
    end
    H_cand = _quad_ramp_seg_integral_ef(_ef(u_abs), x_ef, vc_ef, a_ef, w_ef)
    if _ef_lt(H_cand, target_ef) || abs(_ef_to_f64(_ef_sub(H_cand, target_ef))) <= 1e-11 * target
        return _invert_quad_ramp_abs_bf(opt, z, bf, rf, wf, t0c, t1c, target)
    end
    if t_cand > t0c
        u_prev = prevfloat(t_cand) - t0c
        H_prev = _quad_ramp_seg_integral_ef(_ef(u_prev), x_ef, vc_ef, a_ef, w_ef)
        if _ef_ge(H_prev, target_ef) || abs(_ef_to_f64(_ef_sub(H_prev, target_ef))) <= 1e-11 * target
            return _invert_quad_ramp_abs_bf(opt, z, bf, rf, wf, t0c, t1c, target)
        end
    end
    return (true, t_cand)
end

# 106-bit relative integration & exponent-aware relative inversion for QuadraticRampHazard (W06, X03-X04, Y02-Y03, Y07, Y12, Y17)
function _hazard_integral_rel_dd2(h::QuadraticRampHazard, mark, t0::Float64,
                                  τa_hi::Float64, τa_lo::Float64,
                                  τb_hi::Float64, τb_lo::Float64, env,
                                  t_base_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Float64, Float64}
    d_hi, d_lo = _dd_sub(τb_hi, τb_lo, τa_hi, τa_lo)
    (d_hi < 0.0 || (d_hi == 0.0 && d_lo <= 0.0)) && return (0.0, 0.0)
    bf, rf, wf, opt = _resolve_quad_params(h, env)
    z = _safe_quad_trait(h.trait_of, mark)
    ta = t_base_bf === nothing ? _dd_abs_f64(t0, τa_hi, τa_lo) : Float64(t_base_bf + BigFloat(τa_hi) + BigFloat(τa_lo))
    tb = t_base_bf === nothing ? _dd_abs_f64(t0, τb_hi, τb_lo) : Float64(t_base_bf + BigFloat(τb_hi) + BigFloat(τb_lo))
    prec = _quad_needed_bf_bits(opt, z, bf, rf, wf, ta, tb)
    t_base_bf !== nothing && (prec = max(prec, precision(t_base_bf) + 128))
    return setprecision(BigFloat, prec) do
        t0_bf = t_base_bf === nothing ? BigFloat(_canon_time(t0)) : BigFloat(t_base_bf)
        ta_bf = t0_bf + BigFloat(τa_hi) + BigFloat(τa_lo)
        tb_bf = t0_bf + BigFloat(τb_hi) + BigFloat(τb_lo)
        H_bf = _quad_ramp_interval_bf(opt, BigFloat(z), BigFloat(bf) - BigFloat(rf), BigFloat(wf), ta_bf, tb_bf)
        hi = Float64(H_bf)
        !isfinite(hi) && return (hi, 0.0)
        lo = Float64(H_bf - BigFloat(hi))
        return isfinite(lo) ? _dd_twosum(hi, lo) : (hi, 0.0)
    end
end

@inline function _hazard_integral_rel_dd(h::QuadraticRampHazard, mark, t0::Float64,
                                         τa_hi::Float64, τa_lo::Float64,
                                         τb_hi::Float64, τb_lo::Float64, env,
                                         t_base_bf::Union{Nothing, BigFloat} = nothing)::Float64
    hi, lo = _hazard_integral_rel_dd2(h, mark, t0, τa_hi, τa_lo, τb_hi, τb_lo, env, t_base_bf)
    return hi + lo
end

# B04: Exact rational stationary point t_stat on segment `seg` of `opt` where z - θ(t) == 0 (returns nothing if v == 0)
function _quad_seg_stationary_rat(opt::PiecewiseLinearOptimum, seg::Int, z::Float64)::Union{Nothing, Rational{BigInt}}
    ks = opt.knots
    nk = length(ks)
    z_r = Rational{BigInt}(z)
    if seg <= 0
        v_r = Rational{BigInt}(opt.left_slope)
        v_r == 0 && return nothing
        val_r = Rational{BigInt}(opt.values[1]) + Rational{BigInt}(opt.value_lo[1])
        return Rational{BigInt}(ks[1]) + (z_r - val_r) // v_r
    elseif seg >= nk
        v_r = Rational{BigInt}(opt.right_slope)
        v_r == 0 && return nothing
        val_r = Rational{BigInt}(opt.values[nk]) + Rational{BigInt}(opt.value_lo[nk])
        return Rational{BigInt}(ks[nk]) + (z_r - val_r) // v_r
    else
        ka_r = Rational{BigInt}(ks[seg])
        va_r = Rational{BigInt}(opt.values[seg]) + Rational{BigInt}(opt.value_lo[seg])
        es = opt.exact_slopes[seg]
        v_r = if es !== nothing
            Rational{BigInt}(es)
        else
            kb_r = Rational{BigInt}(ks[seg + 1])
            vb_r = Rational{BigInt}(opt.values[seg + 1]) + Rational{BigInt}(opt.value_lo[seg + 1])
            (vb_r - va_r) // (kb_r - ka_r)
        end
        v_r == 0 && return nothing
        return ka_r + (z_r - va_r) // v_r
    end
end

# Exact Rational{BigInt} piecewise quadratic integral over [ta_rat, tb_rat] (Y12, A01, A02)
function _quad_integral_exact_rat(opt::PiecewiseLinearOptimum, z::Float64,
                                  bf::Float64, rf::Float64, wf::Float64,
                                  ta_rat::Rational{BigInt}, tb_rat::Rational{BigInt})::Rational{BigInt}
    tb_rat <= ta_rat && return Rational{BigInt}(0)
    z_r = Rational{BigInt}(z)
    a_r = Rational{BigInt}(bf) - Rational{BigInt}(rf)
    w_r = Rational{BigInt}(wf)
    ks = opt.knots
    nk = length(ks)
    # Locate starting segment using exact Rational comparison against knots
    seg_r = 0
    if ta_rat >= Rational{BigInt}(ks[1])
        if ta_rat >= Rational{BigInt}(ks[nk])
            seg_r = nk
        else
            lo_s = 1
            hi_s = nk
            while lo_s + 1 < hi_s
                mid_s = (lo_s + hi_s) >>> 1
                if ta_rat >= Rational{BigInt}(ks[mid_s])
                    lo_s = mid_s
                else
                    hi_s = mid_s
                end
            end
            seg_r = lo_s
        end
    end
    cur_r = ta_rat
    acc_r = Rational{BigInt}(0)
    while cur_r < tb_rat
        nxt_r = seg_r < nk ? min(tb_rat, Rational{BigInt}(ks[seg_r + 1])) : tb_rat
        u_r = nxt_r - cur_r
        if u_r > 0
            if seg_r <= 0
                v_r = Rational{BigInt}(opt.left_slope)
                x_r = (z_r - (Rational{BigInt}(opt.values[1]) + Rational{BigInt}(opt.value_lo[1]))) -
                      v_r * (cur_r - Rational{BigInt}(ks[1]))
            elseif seg_r >= nk
                v_r = Rational{BigInt}(opt.right_slope)
                x_r = (z_r - (Rational{BigInt}(opt.values[nk]) + Rational{BigInt}(opt.value_lo[nk]))) -
                      v_r * (cur_r - Rational{BigInt}(ks[nk]))
            else
                es = opt.exact_slopes[seg_r]
                ka_r = Rational{BigInt}(ks[seg_r])
                va_r = Rational{BigInt}(opt.values[seg_r]) + Rational{BigInt}(opt.value_lo[seg_r])
                if es !== nothing
                    v_r = Rational{BigInt}(es)
                else
                    kb_r = Rational{BigInt}(ks[seg_r + 1])
                    vb_r = Rational{BigInt}(opt.values[seg_r + 1]) + Rational{BigInt}(opt.value_lo[seg_r + 1])
                    v_r = (vb_r - va_r) // (kb_r - ka_r)
                end
                x_r = (z_r - va_r) - v_r * (cur_r - ka_r)
            end
            vu_r = v_r * u_r
            xm_r = x_r - vu_r // 2
            acc_r += a_r * u_r + (u_r * (12 * xm_r * xm_r + vu_r * vu_r)) // (24 * w_r)
        end
        cur_r = nxt_r
        seg_r += 1
    end
    return acc_r
end

# A02: Zero-allocation 106-bit double-double Newton refinement for single-segment moving QuadraticRampHazard
@inline function _refine_quad_seg_dd(opt::PiecewiseLinearOptimum, ta::Float64, z::Float64,
                                     bf::Float64, rf::Float64, wf::Float64,
                                     u0::Float64, d_hi::Float64, target_hi::Float64)::Tuple{Bool, Float64, Float64}
    (u0 <= 0.0 || !isfinite(u0) || u0 > d_hi) && return (false, 0.0, 0.0)
    ks = opt.knots
    nk = length(ks)
    seg = ta < ks[1] ? 0 : (ta >= ks[nk] ? nk : clamp(searchsortedlast(ks, ta), 1, nk - 1))
    v_f = 0.0
    k_ref = 0.0
    val_ref = 0.0
    if seg <= 0
        v_f = opt.left_slope
        k_ref = ks[1]
        val_ref = opt.values[1]
    elseif seg >= nk
        v_f = opt.right_slope
        k_ref = ks[nk]
        val_ref = opt.values[nk]
    else
        es = opt.exact_slopes[seg]
        es === nothing && return (false, 0.0, 0.0)
        v_f = es
        k_ref = ks[seg]
        val_ref = opt.values[seg]
    end
    dt_hi, dt_lo = _dd_sub(ta, 0.0, k_ref, 0.0)
    vdt_hi, vdt_lo = _dd_mul(v_f, 0.0, dt_hi, dt_lo)
    θ_hi, θ_lo = _dd_add(val_ref, 0.0, vdt_hi, vdt_lo)
    x_hi, x_lo = _dd_sub(z, 0.0, θ_hi, θ_lo)
    a_hi, a_lo = _dd_twosum(bf, -rf)
    w24 = 24.0 * wf
    (!isfinite(w24) || w24 <= 0.0 || fma(24.0, wf, -w24) != 0.0) && return (false, 0.0, 0.0)
    u_hi, u_lo = u0, 0.0
    for iter in 1:2
        vu_hi, vu_lo = _dd_mul(v_f, 0.0, u_hi, u_lo)
        xm_hi, xm_lo = _dd_sub(x_hi, x_lo, 0.5 * vu_hi, 0.5 * vu_lo)
        xm2_hi, xm2_lo = _dd_mul(xm_hi, xm_lo, xm_hi, xm_lo)
        t1_hi, t1_lo = _dd_mul(12.0, 0.0, xm2_hi, xm2_lo)
        t2_hi, t2_lo = _dd_mul(vu_hi, vu_lo, vu_hi, vu_lo)
        p_hi, p_lo = _dd_add(t1_hi, t1_lo, t2_hi, t2_lo)
        up_hi, up_lo = _dd_mul(u_hi, u_lo, p_hi, p_lo)
        q_hi, q_lo = _dd_div_f64(up_hi, up_lo, w24)
        au_hi, au_lo = _dd_mul(a_hi, a_lo, u_hi, u_lo)
        H_hi, H_lo = _dd_add(au_hi, au_lo, q_hi, q_lo)
        (!isfinite(H_hi) || !isfinite(H_lo)) && return (false, 0.0, 0.0)
        res_hi, res_lo = _dd_sub(H_hi, H_lo, target_hi, 0.0)
        du_hi, du_lo = _dd_sub(x_hi, x_lo, vu_hi, vu_lo)
        dH = (a_hi + a_lo) + (du_hi * du_hi) / (2.0 * wf)
        (!isfinite(dH) || dH <= 0.0) && return (false, 0.0, 0.0)
        step = (res_hi + res_lo) / dH
        !isfinite(step) && return (false, 0.0, 0.0)
        if iter == 1 && abs(step) > 8.0 * eps(u0)
            return (false, 0.0, 0.0)
        elseif iter == 2 && abs(step) > 64.0 * eps(eps(u0))
            return (false, 0.0, 0.0)
        end
        u_hi, u_lo = _dd_sub(u_hi, u_lo, step, 0.0)
    end
    if u_hi < 0.0 || _dd_gt(u_hi, u_lo, d_hi, 0.0)
        return (false, 0.0, 0.0)
    end
    return (true, u_hi, u_lo)
end

function _invert_hazard_rel_dd2(h::QuadraticRampHazard, mark, t0::Float64,
                                τa_hi::Float64, τa_lo::Float64,
                                τb_hi::Float64, τb_lo::Float64,
                                target_hi::Float64, target_lo::Float64, env,
                                t_base_bf::Union{Nothing, BigFloat} = nothing,
                                target_exact_r::Union{Nothing, Rational{BigInt}} = nothing)::Tuple{Bool, Float64, Float64}
    _validate_hazard_target(target_hi)
    if target_exact_r !== nothing && target_exact_r <= 0
        return (true, τa_hi, τa_lo)
    end
    (target_hi < 0.0 || (target_hi == 0.0 && target_lo <= 0.0)) && return (true, τa_hi, τa_lo)
    d_hi, d_lo = _dd_sub(τb_hi, τb_lo, τa_hi, τa_lo)
    (d_hi < 0.0 || (d_hi == 0.0 && d_lo <= 0.0)) && return (false, 0.0, 0.0)
    bf, rf, wf, opt = _resolve_quad_params(h, env)
    z = _safe_quad_trait(h.trait_of, mark)
    ta = t_base_bf === nothing ? _dd_abs_f64(t0, τa_hi, τa_lo) : Float64(t_base_bf + BigFloat(τa_hi) + BigFloat(τa_lo))
    tb = t_base_bf === nothing ? _dd_abs_f64(t0, τb_hi, τb_lo) : Float64(t_base_bf + BigFloat(τb_hi) + BigFloat(τb_lo))
    # Y02 / Z01 / Z02 / A02 / C04: Fast single-segment RELATIVE path preserving full 106-bit accuracy
    # (skip when exact rational target is supplied on a stationary-capable moving segment b == r)
    if t_base_bf === nothing && !isinf(target_hi) &&
       max(abs(t0), abs(ta), abs(tb)) <= 1e4 * max(d_hi, 1e-300) &&
       τa_lo == 0.0 && τb_lo == 0.0 && tb > ta && (tb - ta) == d_hi && !opt.has_value_lo &&
       isempty(_active_opt_breaks(opt, ta, tb))
        x_ef, vc_ef, unc_x = _optimum_segment_xv_ef(opt, ta, z)
        if !unc_x
            if vc_ef.m == 0.0
                # Z02: Pure constant QuadraticRampHazard delegates directly to exact 106-bit ConstantHazard;
                # non-zero (x != 0 || rf != 0) constant segments fall through to exact BigFloat division below.
                if x_ef.m == 0.0 && rf == 0.0 && target_exact_r === nothing
                    return _invert_hazard_rel_dd2(ConstantHazard(bf), mark, t0,
                                                  τa_hi, τa_lo, τb_hi, τb_lo,
                                                  target_hi, target_lo, env, t_base_bf)
                end
            elseif target_lo == 0.0 && target_exact_r === nothing
                a_ef = _ef_sub(_ef(bf), _ef(rf))
                w_ef = _ef(wf)
                target_ef = _ef(target_hi)
                H_end_ef = _quad_ramp_seg_integral_ef(_ef(d_hi), x_ef, vc_ef, a_ef, w_ef)
                diff_end = _ef_to_f64(_ef_sub(H_end_ef, target_ef))
                if abs(diff_end) > 1e-11 * target_hi
                    if _ef_lt(H_end_ef, target_ef)
                        return (false, _ef_to_f64(H_end_ef), 0.0)
                    end
                    hit_s, u_rel = _invert_quad_ramp_seg_ef(d_hi, x_ef, vc_ef, a_ef, w_ef, target_ef)
                    if hit_s
                        dH_u = _quad_ramp_seg_rate_ef(_ef(u_rel), x_ef, vc_ef, a_ef, w_ef)
                        if !_ef_lt(_ef_mul(_ef(1e4), _ef_mul(dH_u, _ef(u_rel))), target_ef)
                            ok_ref, u_hi, u_lo = _refine_quad_seg_dd(opt, ta, z, bf, rf, wf, u_rel, d_hi, target_hi)
                            if ok_ref
                                h_hi, h_lo = _dd_add(τa_hi, τa_lo, u_hi, u_lo)
                                if _dd_gt(h_hi, h_lo, τb_hi, τb_lo)
                                    return (true, τb_hi, τb_lo)
                                elseif _dd_lt(h_hi, h_lo, τa_hi, τa_lo)
                                    return (true, τa_hi, τa_lo)
                                end
                                return (true, h_hi, h_lo)
                            end
                        end
                    end
                end
            end
        end
    end
    # Adaptive-precision BigFloat + symmetric exact Rational{BigInt} tie-breaking (X03, Y03, Y07, Y10, Y12)
    prec = _quad_needed_bf_bits(opt, z, bf, rf, wf, ta, tb, isinf(target_hi) ? 0.0 : target_hi)
    t_base_bf !== nothing && (prec = max(prec, precision(t_base_bf) + 128))
    return setprecision(BigFloat, prec) do
        t0_bf = t_base_bf === nothing ? BigFloat(_canon_time(t0)) : BigFloat(t_base_bf)
        ta_bf = t0_bf + BigFloat(τa_hi) + BigFloat(τa_lo)
        tb_bf = t0_bf + BigFloat(τb_hi) + BigFloat(τb_lo)
        z_bf = BigFloat(z)
        a_bf = BigFloat(bf) - BigFloat(rf)
        w_bf = BigFloat(wf)
        target_bf = isinf(target_hi) ? BigFloat(Inf) :
                    (target_exact_r !== nothing ? BigFloat(target_exact_r) : (BigFloat(target_hi) + BigFloat(target_lo)))
        tol_shift = -(prec - 56)

        ks = opt.knots
        nk = length(ks)
        seg = _optimum_start_seg_bf(ks, ta_bf)
        cur = ta_bf
        acc = BigFloat(0)
        hit_seg = false
        seg_a = ta_bf
        seg_L = BigFloat(0)
        seg_x = BigFloat(0)
        seg_v = BigFloat(0)
        rem_bf = target_bf

        # Y12 / C04: Helper for exact Rational{BigInt} check when acc is within 2^tol_shift of target_bf
        @inline function _exact_endpoint_ge(t_check_bf::BigFloat, t_check_f64::Float64, approx_H::BigFloat)::Bool
            isinf(target_hi) && return false
            diff_bf = approx_H - target_bf
            tol_bf = ldexp(max(abs(approx_H), abs(target_bf)), tol_shift)
            diff_bf > tol_bf && return true
            diff_bf < -tol_bf && return false
            if t_base_bf === nothing
                ta_rat = Rational{BigInt}(_canon_time(t0)) + Rational{BigInt}(τa_hi) + Rational{BigInt}(τa_lo)
                tb_rat = t_check_bf == tb_bf ?
                         (Rational{BigInt}(_canon_time(t0)) + Rational{BigInt}(τb_hi) + Rational{BigInt}(τb_lo)) :
                         Rational{BigInt}(t_check_f64)
                tr = target_exact_r !== nothing ? target_exact_r : (Rational{BigInt}(target_hi) + Rational{BigInt}(target_lo))
                return _quad_integral_exact_rat(opt, z, bf, rf, wf, ta_rat, tb_rat) >= tr
            end
            return approx_H >= target_bf
        end

        while cur < tb_bf
            next_t = seg < nk ? min(tb_bf, BigFloat(ks[seg + 1])) : tb_bf
            L_s = next_t - cur
            if L_s > 0
                x_s, v_s = _optimum_seg_xv_bf_by_idx(opt, seg, cur, z_bf)
                dH = _quad_ramp_seg_integral_bf(L_s, x_s, v_s, a_bf, w_bf)
                acc_next = acc + dH
                if !isinf(target_hi) && _exact_endpoint_ge(next_t, seg < nk ? ks[seg + 1] : tb, acc_next)
                    hit_seg = true
                    seg_a = cur
                    seg_L = L_s
                    seg_x = x_s
                    seg_v = v_s
                    rem_bf = max(BigFloat(0), target_bf - acc)
                    acc = acc_next
                    break
                end
                acc = acc_next
            end
            cur = next_t
            seg += 1
        end
        if !hit_seg
            return (false, Float64(acc), 0.0)
        end
        # X03 / Y03 / B04: Analytic constant-rate path + exact rational stationary-root check + safeguarded cubic inversion
        exact_stat_hit = false
        t_stat_hit_rat = Rational{BigInt}(0)
        u_seg = if rem_bf <= 0
            BigFloat(0)
        elseif seg_v == 0
            if t_base_bf === nothing && target_exact_r !== nothing && !isinf(target_hi)
                t0_r = Rational{BigInt}(_canon_time(t0))
                ta_r = t0_r + Rational{BigInt}(τa_hi) + Rational{BigInt}(τa_lo)
                t_seg_a_r = seg_a == ta_bf ? ta_r : Rational{BigInt}(ks[seg])
                val_r = seg <= 0 ? (Rational{BigInt}(opt.values[1]) + Rational{BigInt}(opt.value_lo[1])) :
                        (seg >= nk ? (Rational{BigInt}(opt.values[nk]) + Rational{BigInt}(opt.value_lo[nk])) :
                         (Rational{BigInt}(opt.values[seg]) + Rational{BigInt}(opt.value_lo[seg])))
                x_r = Rational{BigInt}(z) - val_r
                rate_r = (Rational{BigInt}(bf) - Rational{BigInt}(rf)) + (x_r * x_r) // (2 * Rational{BigInt}(wf))
                if rate_r > 0
                    H_pre = t_seg_a_r > ta_r ? _quad_integral_exact_rat(opt, z, bf, rf, wf, ta_r, t_seg_a_r) : Rational{BigInt}(0)
                    rem_r = target_exact_r - H_pre
                    t_hit_r = rem_r <= 0 ? t_seg_a_r : (t_seg_a_r + rem_r // rate_r)
                    exact_stat_hit = true
                    t_stat_hit_rat = t_hit_r - t0_r
                end
            end
            if exact_stat_hit
                BigFloat(0)
            else
                rate_bf = a_bf + (seg_x * seg_x) / (2 * w_bf)
                rate_bf > 0 ? clamp(rem_bf / rate_bf, BigFloat(0), seg_L) : seg_L
            end
        else
            lo_u = BigFloat(0)
            hi_u = seg_L
            # B04: When b == r (a_bf == 0), h(t) vanishes ONLY at the unique rational stationary point t_stat;
            # certify H(ta, t_stat) vs target in exact Rational{BigInt} to avoid cube-root precision loss!
            if a_bf == 0 && t_base_bf === nothing && !isinf(target_hi)
                t_stat_r = _quad_seg_stationary_rat(opt, seg, z)
                if t_stat_r !== nothing
                    t0_r = Rational{BigInt}(_canon_time(t0))
                    ta_r = t0_r + Rational{BigInt}(τa_hi) + Rational{BigInt}(τa_lo)
                    tb_r = t0_r + Rational{BigInt}(τb_hi) + Rational{BigInt}(τb_lo)
                    if ta_r < t_stat_r <= tb_r
                        H_st = _quad_integral_exact_rat(opt, z, bf, rf, wf, ta_r, t_stat_r)
                        tr = target_exact_r !== nothing ? target_exact_r : (Rational{BigInt}(target_hi) + Rational{BigInt}(target_lo))
                        if H_st == tr
                            exact_stat_hit = true
                            t_stat_hit_rat = t_stat_r - t0_r
                        elseif H_st > tr
                            u_st_bf = BigFloat(t_stat_r) - seg_a
                            (u_st_bf >= 0 && u_st_bf < hi_u) && (hi_u = u_st_bf)
                        else
                            u_st_bf = BigFloat(t_stat_r) - seg_a
                            (u_st_bf > lo_u && u_st_bf <= seg_L) && (lo_u = u_st_bf)
                        end
                    end
                end
            end
            if exact_stat_hit
                BigFloat(0)
            else
                # Y03: Strict global polynomial upper bounds: H(u) >= a*u AND H(u) >= (v^2 / (24*w)) * u^3
                if a_bf > 0
                    u_lin_ub = rem_bf / a_bf
                    u_lin_ub < hi_u && (hi_u = u_lin_ub)
                end
                u_cub_ub = cbrt((24 * w_bf * rem_bf) / (seg_v * seg_v))
                if isfinite(u_cub_ub) && u_cub_ub > 0 && u_cub_ub < hi_u
                    # Verify upper bound safely (allow slight safety margin 1.01)
                    cand_ub = min(seg_L, u_cub_ub * BigFloat(1.01))
                    if _quad_ramp_seg_integral_bf(cand_ub, seg_x, seg_v, a_bf, w_bf) >= rem_bf
                        hi_u = cand_ub
                    end
                end
                d0 = a_bf + (seg_x * seg_x) / (2 * w_bf)
                u = if d0 > 0
                    min(hi_u / 2, rem_bf / d0)
                else
                    min(hi_u / 2, cbrt((6 * w_bf * rem_bf) / (seg_v * seg_v)))
                end
                if !(lo_u < u < hi_u)
                    u = (lo_u + hi_u) / 2
                end
                for iter in 1:400
                    Hu = _quad_ramp_seg_integral_bf(u, seg_x, seg_v, a_bf, w_bf)
                    if Hu >= rem_bf
                        hi_u = u
                    else
                        lo_u = u
                    end
                    tol_u = ldexp(max(hi_u, ldexp(BigFloat(1), -1074)), -140)
                    (hi_u - lo_u <= tol_u) && break
                    u_next = BigFloat(NaN)
                    if lo_u == 0 && Hu > 16 * rem_bf
                        # Exponential step-down when root is many orders of magnitude below hi_u
                        u_next = ldexp(hi_u, -16)
                        if !(lo_u < u_next < hi_u)
                            u_next = hi_u / 2
                        end
                    elseif (iter & 1) == 1
                        du = seg_x - seg_v * u
                        dHu = a_bf + (du * du) / (2 * w_bf)
                        if dHu > 0
                            cand = u - (Hu - rem_bf) / dHu
                            if isfinite(cand) && lo_u < cand < hi_u
                                u_next = cand
                            end
                        end
                    end
                    if !(isfinite(u_next) && lo_u < u_next < hi_u)
                        if lo_u > 0 && hi_u > 4 * lo_u
                            u_next = sqrt(lo_u * hi_u)
                        else
                            u_next = (lo_u + hi_u) / 2
                        end
                    end
                    u = u_next
                end
                hi_u
            end
        end
        τ_hit_bf = if exact_stat_hit
            BigFloat(t_stat_hit_rat)
        else
            u_tot = (seg_a - ta_bf) + u_seg
            (BigFloat(τa_hi) + BigFloat(τa_lo)) + u_tot
        end
        h_hi = Float64(τ_hit_bf)
        h_lo = Float64(τ_hit_bf - BigFloat(h_hi))
        h_hi, h_lo = _dd_twosum(h_hi, h_lo)
        if _dd_gt(h_hi, h_lo, τb_hi, τb_lo)
            return (true, τb_hi, τb_lo)
        elseif _dd_lt(h_hi, h_lo, τa_hi, τa_lo)
            return (true, τa_hi, τa_lo)
        end
        return (true, h_hi, h_lo)
    end
end

@inline function _invert_hazard_rel_dd(h::QuadraticRampHazard, mark, t0::Float64,
                                       τa_hi::Float64, τa_lo::Float64,
                                       τb_hi::Float64, τb_lo::Float64,
                                       target::Float64, env,
                                       t_base_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Bool, Float64, Float64}
    return _invert_hazard_rel_dd2(h, mark, t0, τa_hi, τa_lo, τb_hi, τb_lo, target, 0.0, env, t_base_bf)
end

# Generic fallback for arbitrary user-supplied callable `intrinsic_hazard(mark, t0, t1, env)`
@inline hazard_knots(::Any, env) = ()

@inline function hazard_integral(h, mark, t0::Float64, t1::Float64, env)::Float64
    _validate_hazard_interval(t0, t1)
    t0c, t1c = _canon_time(t0), _canon_time(t1)
    t1c <= t0c && return 0.0
    val = Float64(h(mark, t0c, t1c, env))
    if val < 0.0
        val >= -1e-12 && return 0.0
        throw(DomainError(val, "intrinsic_hazard returned negative integral $val on [$t0c, $t1c]."))
    end
    isfinite(val) || throw(DomainError(val, "intrinsic_hazard returned non-finite integral $val on [$t0c, $t1c]."))
    return val
end

# A06: Deeply detach a MarkedPopulationState so observational callbacks cannot contaminate sibling probes
@inline function _detach_state(st::MarkedPopulationState{ID, M, E}) where {ID, M, E}
    inds = IndividualRecord{ID, M}[_detach_record(r) for r in st.individuals]
    return MarkedPopulationState{ID, M, E}(inds, st.n_alive, st.t, st.crowding_clock, _detach_val(st.environment))
end

# Exact leftmost-crossing generalized inverse T = inf{t ∈ [t0, t1] : H(t0, t) >= target}
# via ordered-UInt64 IEEE-754 bit-bisection (guaranteed exact leftmost Float64 in <= 64 steps, V06, V07, A06).
function invert_hazard(h, mark, t0::Float64, t1::Float64, target::Float64, env)::Tuple{Bool, Float64}
    _validate_hazard_interval(t0, t1)
    _validate_hazard_target(target)
    t0c, t1c = _canon_time(t0), _canon_time(t1)
    target <= 0.0 && return (true, t0c)
    t1c <= t0c && return (false, 0.0)
    H_tot = hazard_integral(h, _detach_val(mark), t0c, t1c, _detach_val(env))
    if isinf(target) || H_tot < target
        return (false, H_tot)
    end
    lo_k = _f64_to_ordered_u64(t0c)
    hi_k = _f64_to_ordered_u64(t1c)
    while lo_k + UInt64(1) < hi_k
        mid_k = lo_k + ((hi_k - lo_k) >> 1)
        mid = _ordered_u64_to_f64(mid_k)
        H_mid = hazard_integral(h, _detach_val(mark), t0c, mid, _detach_val(env))
        if H_mid >= target
            hi_k = mid_k
        else
            lo_k = mid_k
        end
    end
    return (true, clamp(_ordered_u64_to_f64(hi_k), t0c, t1c))
end

# Relative-offset fallback for arbitrary user callables (X05, Y07, Z05, Z06)
@inline function _hazard_integral_rel_dd2(h, mark, t0::Float64,
                                          τa_hi::Float64, τa_lo::Float64,
                                          τb_hi::Float64, τb_lo::Float64, env,
                                          t_base_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Float64, Float64}
    _dd_le(τb_hi, τb_lo, τa_hi, τa_lo) && return (0.0, 0.0)
    ta = t_base_bf === nothing ? _dd_abs_f64(t0, τa_hi, τa_lo) : _canon_time(Float64(t_base_bf + BigFloat(τa_hi) + BigFloat(τa_lo)))
    tb = t_base_bf === nothing ? _dd_abs_f64(t0, τb_hi, τb_lo) : _canon_time(Float64(t_base_bf + BigFloat(τb_hi) + BigFloat(τb_lo)))
    mk = _detach_val(mark)
    env_d = _detach_val(env)
    return (hazard_integral(h, mk, ta, tb, env_d), 0.0)
end

@inline function _hazard_integral_rel_dd(h, mark, t0::Float64,
                                         τa_hi::Float64, τa_lo::Float64,
                                         τb_hi::Float64, τb_lo::Float64, env,
                                         t_base_bf::Union{Nothing, BigFloat} = nothing)::Float64
    return _hazard_integral_rel_dd2(h, mark, t0, τa_hi, τa_lo, τb_hi, τb_lo, env, t_base_bf)[1]
end

@inline function _invert_hazard_rel_dd2(h, mark, t0::Float64,
                                        τa_hi::Float64, τa_lo::Float64,
                                        τb_hi::Float64, τb_lo::Float64,
                                        target_hi::Float64, target_lo::Float64, env,
                                        t_base_bf::Union{Nothing, BigFloat} = nothing,
                                        target_exact_r::Union{Nothing, Rational{BigInt}} = nothing)::Tuple{Bool, Float64, Float64}
    _validate_hazard_target(target_hi)
    if target_exact_r !== nothing && target_exact_r <= 0
        return (true, τa_hi, τa_lo)
    end
    (target_hi < 0.0 || (target_hi == 0.0 && target_lo <= 0.0)) && return (true, τa_hi, τa_lo)
    _dd_le(τb_hi, τb_lo, τa_hi, τa_lo) && return (false, 0.0, 0.0)
    ta = t_base_bf === nothing ? _dd_abs_f64(t0, τa_hi, τa_lo) : _canon_time(Float64(t_base_bf + BigFloat(τa_hi) + BigFloat(τa_lo)))
    tb = t_base_bf === nothing ? _dd_abs_f64(t0, τb_hi, τb_lo) : _canon_time(Float64(t_base_bf + BigFloat(τb_hi) + BigFloat(τb_lo)))
    mk = _detach_val(mark)
    env_d = _detach_val(env)
    hit, val = invert_hazard(h, mk, ta, tb, target_hi + target_lo, env_d)
    hit || return (false, val, 0.0)
    r_hi, r_lo = if t_base_bf === nothing
        _dd_sub(val, 0.0, _canon_time(t0), 0.0)
    else
        setprecision(BigFloat, max(256, precision(t_base_bf) + 64)) do
            d = BigFloat(val) - t_base_bf
            hi = Float64(d)
            lo = Float64(d - BigFloat(hi))
            _dd_twosum(hi, lo)
        end
    end
    if _dd_lt(r_hi, r_lo, τa_hi, τa_lo)
        return (true, τa_hi, τa_lo)
    elseif _dd_gt(r_hi, r_lo, τb_hi, τb_lo)
        return (true, τb_hi, τb_lo)
    end
    return (true, r_hi, r_lo)
end

@inline function _invert_hazard_rel_dd(h, mark, t0::Float64,
                                       τa_hi::Float64, τa_lo::Float64,
                                       τb_hi::Float64, τb_lo::Float64,
                                       target::Float64, env,
                                       t_base_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Bool, Float64, Float64}
    return _invert_hazard_rel_dd2(h, mark, t0, τa_hi, τa_lo, τb_hi, τb_lo, target, 0.0, env, t_base_bf)
end

# ---------------------------------------------------------------------------
# Integrated Birth-Hazard & Crowding-Integral Helpers (V08, X05, X18, X23)
# ---------------------------------------------------------------------------

"""
    birth_hazard_integral(bh, rec, state, t0, t1) -> Float64

Evaluate the integrated per-individual birth hazard `∫_{t0}^{t1} b(rec, state, s) ds`
for an [`AbstractIntrinsicHazard`](@ref) or user-supplied 4-argument callable
`bh(rec, state, t0, t1)`.
"""
@inline function birth_hazard_integral(bh::AbstractIntrinsicHazard, rec, state::MarkedPopulationState,
                                       t0::Float64, t1::Float64)::Float64
    return hazard_integral(bh, rec.mark, t0, t1, state.environment)
end
@inline function birth_hazard_integral(bh, rec, state::MarkedPopulationState,
                                       t0::Float64, t1::Float64)::Float64
    _validate_hazard_interval(t0, t1)
    t0c, t1c = _canon_time(t0), _canon_time(t1)
    t1c <= t0c && return 0.0
    val = Float64(bh(rec, state, t0c, t1c))
    if val < 0.0
        val >= -1e-12 && return 0.0
        throw(DomainError(val, "birth_hazard returned negative integral $val on [$t0c, $t1c]."))
    end
    isfinite(val) || throw(DomainError(val, "birth_hazard returned non-finite integral $val on [$t0c, $t1c]."))
    return val
end

"""
    invert_birth_hazard(bh, rec, state, t0, t1, target) -> Tuple{Bool, Float64}

Invert the integrated birth hazard `∫_{t0}^{t} b(rec, state, s) ds >= target` on `[t0, t1]`,
returning `(true, t_hit)` (leftmost Float64 crossing of the evaluated integral) or `(false, H_tot)`.
"""
@inline function invert_birth_hazard(bh::AbstractIntrinsicHazard, rec, state::MarkedPopulationState,
                                     t0::Float64, t1::Float64, target::Float64)::Tuple{Bool, Float64}
    return invert_hazard(bh, rec.mark, t0, t1, target, state.environment)
end
function invert_birth_hazard(bh, rec, state::MarkedPopulationState,
                             t0::Float64, t1::Float64, target::Float64)::Tuple{Bool, Float64}
    _validate_hazard_interval(t0, t1)
    _validate_hazard_target(target)
    t0c, t1c = _canon_time(t0), _canon_time(t1)
    target <= 0.0 && return (true, t0c)
    t1c <= t0c && return (false, 0.0)
    rec0 = rec isa IndividualRecord ? _detach_record(rec) : _detach_val(rec)
    H_tot = birth_hazard_integral(bh, rec0, _detach_state(state), t0c, t1c)
    if isinf(target) || H_tot < target
        return (false, H_tot)
    end
    lo_k = _f64_to_ordered_u64(t0c)
    hi_k = _f64_to_ordered_u64(t1c)
    while lo_k + UInt64(1) < hi_k
        mid_k = lo_k + ((hi_k - lo_k) >> 1)
        mid = _ordered_u64_to_f64(mid_k)
        recm = rec isa IndividualRecord ? _detach_record(rec) : _detach_val(rec)
        H_mid = birth_hazard_integral(bh, recm, _detach_state(state), t0c, mid)
        if H_mid >= target
            hi_k = mid_k
        else
            lo_k = mid_k
        end
    end
    return (true, _canon_time(clamp(_ordered_u64_to_f64(hi_k), t0c, t1c)))
end

@inline function _birth_hazard_integral_rel_dd2(bh::AbstractIntrinsicHazard, rec, state::Union{Nothing, MarkedPopulationState},
                                                t0::Float64, τa_hi::Float64, τa_lo::Float64,
                                                τb_hi::Float64, τb_lo::Float64,
                                                t_base_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Float64, Float64}
    return _hazard_integral_rel_dd2(bh, rec.mark, t0, τa_hi, τa_lo, τb_hi, τb_lo,
                                    state === nothing ? nothing : state.environment, t_base_bf)
end
@inline function _birth_hazard_integral_rel_dd2(bh, rec, state::Union{Nothing, MarkedPopulationState},
                                                t0::Float64, τa_hi::Float64, τa_lo::Float64,
                                                τb_hi::Float64, τb_lo::Float64,
                                                t_base_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Float64, Float64}
    _dd_le(τb_hi, τb_lo, τa_hi, τa_lo) && return (0.0, 0.0)
    rec_d = rec isa IndividualRecord ? _detach_record(rec) : _detach_val(rec)
    st_d = state === nothing ? nothing : _detach_state(state)
    ta = t_base_bf === nothing ? _dd_abs_f64(t0, τa_hi, τa_lo) : _canon_time(Float64(t_base_bf + BigFloat(τa_hi) + BigFloat(τa_lo)))
    tb = t_base_bf === nothing ? _dd_abs_f64(t0, τb_hi, τb_lo) : _canon_time(Float64(t_base_bf + BigFloat(τb_hi) + BigFloat(τb_lo)))
    return (birth_hazard_integral(bh, rec_d, st_d, ta, tb), 0.0)
end

@inline function _invert_birth_hazard_rel_dd2(bh::AbstractIntrinsicHazard, rec, state::Union{Nothing, MarkedPopulationState},
                                              t0::Float64, τa_hi::Float64, τa_lo::Float64,
                                              τb_hi::Float64, τb_lo::Float64,
                                              target_hi::Float64, target_lo::Float64,
                                              t_base_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Bool, Float64, Float64}
    return _invert_hazard_rel_dd2(bh, rec.mark, t0, τa_hi, τa_lo, τb_hi, τb_lo, target_hi, target_lo,
                                  state === nothing ? nothing : state.environment, t_base_bf)
end
@inline function _invert_birth_hazard_rel_dd2(bh, rec, state::Union{Nothing, MarkedPopulationState},
                                              t0::Float64, τa_hi::Float64, τa_lo::Float64,
                                              τb_hi::Float64, τb_lo::Float64,
                                              target_hi::Float64, target_lo::Float64,
                                              t_base_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Bool, Float64, Float64}
    _validate_hazard_target(target_hi)
    (target_hi < 0.0 || (target_hi == 0.0 && target_lo <= 0.0)) && return (true, τa_hi, τa_lo)
    _dd_le(τb_hi, τb_lo, τa_hi, τa_lo) && return (false, 0.0, 0.0)
    rec_d = rec isa IndividualRecord ? _detach_record(rec) : rec
    ta = t_base_bf === nothing ? _dd_abs_f64(t0, τa_hi, τa_lo) : _canon_time(Float64(t_base_bf + BigFloat(τa_hi) + BigFloat(τa_lo)))
    tb = t_base_bf === nothing ? _dd_abs_f64(t0, τb_hi, τb_lo) : _canon_time(Float64(t_base_bf + BigFloat(τb_hi) + BigFloat(τb_lo)))
    hit, val = invert_birth_hazard(bh, rec_d, state, ta, tb, target_hi + target_lo)
    hit || return (false, val, 0.0)
    r_hi, r_lo = if t_base_bf === nothing
        _dd_sub(val, 0.0, _canon_time(t0), 0.0)
    else
        setprecision(BigFloat, max(256, precision(t_base_bf) + 64)) do
            d = BigFloat(val) - t_base_bf
            hi = Float64(d)
            lo = Float64(d - BigFloat(hi))
            _dd_twosum(hi, lo)
        end
    end
    if _dd_lt(r_hi, r_lo, τa_hi, τa_lo)
        return (true, τa_hi, τa_lo)
    elseif _dd_gt(r_hi, r_lo, τb_hi, τb_lo)
        return (true, τb_hi, τb_lo)
    end
    return (true, r_hi, r_lo)
end

"""
    crowding_hazard_integral(ci, state, t0, t1) -> Float64

Evaluate the integrated shared crowding hazard `∫_{t0}^{t1} c(state, s) ds` for an
[`AbstractIntrinsicHazard`](@ref) or user-supplied 3-argument callable `ci(state, t0, t1)`.
"""
@inline function crowding_hazard_integral(ci::AbstractIntrinsicHazard, state::MarkedPopulationState,
                                          t0::Float64, t1::Float64)::Float64
    return hazard_integral(ci, state.n_alive, t0, t1, state.environment)
end
@inline function crowding_hazard_integral(ci, state::MarkedPopulationState,
                                          t0::Float64, t1::Float64)::Float64
    _validate_hazard_interval(t0, t1)
    t0c, t1c = _canon_time(t0), _canon_time(t1)
    t1c <= t0c && return 0.0
    val = Float64(ci(state, t0c, t1c))
    if val < 0.0
        val >= -1e-12 && return 0.0
        throw(DomainError(val, "crowding_integral returned negative integral $val on [$t0c, $t1c]."))
    end
    isfinite(val) || throw(DomainError(val, "crowding_integral returned non-finite integral $val on [$t0c, $t1c]."))
    return val
end

"""
    invert_crowding_hazard(ci, state, t0, t1, target) -> Tuple{Bool, Float64}

Invert the integrated shared crowding hazard `∫_{t0}^{t} c(state, s) ds >= target` on
`[t0, t1]`, returning `(true, t_hit)` (leftmost Float64 crossing of the evaluated integral) or `(false, H_tot)`.
"""
@inline function invert_crowding_hazard(ci::AbstractIntrinsicHazard, state::MarkedPopulationState,
                                        t0::Float64, t1::Float64, target::Float64)::Tuple{Bool, Float64}
    return invert_hazard(ci, state.n_alive, t0, t1, target, state.environment)
end
function invert_crowding_hazard(ci, state::MarkedPopulationState,
                                t0::Float64, t1::Float64, target::Float64)::Tuple{Bool, Float64}
    _validate_hazard_interval(t0, t1)
    _validate_hazard_target(target)
    t0c, t1c = _canon_time(t0), _canon_time(t1)
    target <= 0.0 && return (true, t0c)
    t1c <= t0c && return (false, 0.0)
    H_tot = crowding_hazard_integral(ci, _detach_state(state), t0c, t1c)
    if isinf(target) || H_tot < target
        return (false, H_tot)
    end
    lo_k = _f64_to_ordered_u64(t0c)
    hi_k = _f64_to_ordered_u64(t1c)
    while lo_k + UInt64(1) < hi_k
        mid_k = lo_k + ((hi_k - lo_k) >> 1)
        mid = _ordered_u64_to_f64(mid_k)
        H_mid = crowding_hazard_integral(ci, _detach_state(state), t0c, mid)
        if H_mid >= target
            hi_k = mid_k
        else
            lo_k = mid_k
        end
    end
    return (true, _canon_time(clamp(_ordered_u64_to_f64(hi_k), t0c, t1c)))
end

@inline function _crowding_hazard_integral_rel_dd2(ci::AbstractIntrinsicHazard, state::Union{Nothing, MarkedPopulationState},
                                                   t0::Float64, τa_hi::Float64, τa_lo::Float64,
                                                   τb_hi::Float64, τb_lo::Float64,
                                                   t_base_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Float64, Float64}
    return _hazard_integral_rel_dd2(ci, state === nothing ? 0 : state.n_alive, t0, τa_hi, τa_lo, τb_hi, τb_lo,
                                    state === nothing ? nothing : state.environment, t_base_bf)
end
@inline function _crowding_hazard_integral_rel_dd2(ci, state::Union{Nothing, MarkedPopulationState},
                                                   t0::Float64, τa_hi::Float64, τa_lo::Float64,
                                                   τb_hi::Float64, τb_lo::Float64,
                                                   t_base_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Float64, Float64}
    _dd_le(τb_hi, τb_lo, τa_hi, τa_lo) && return (0.0, 0.0)
    st_d = state === nothing ? nothing : _detach_state(state)
    ta = t_base_bf === nothing ? _dd_abs_f64(t0, τa_hi, τa_lo) : _canon_time(Float64(t_base_bf + BigFloat(τa_hi) + BigFloat(τa_lo)))
    tb = t_base_bf === nothing ? _dd_abs_f64(t0, τb_hi, τb_lo) : _canon_time(Float64(t_base_bf + BigFloat(τb_hi) + BigFloat(τb_lo)))
    return (crowding_hazard_integral(ci, st_d, ta, tb), 0.0)
end

@inline function _invert_crowding_hazard_rel_dd2(ci::AbstractIntrinsicHazard, state::Union{Nothing, MarkedPopulationState},
                                                 t0::Float64, τa_hi::Float64, τa_lo::Float64,
                                                 τb_hi::Float64, τb_lo::Float64,
                                                 target_hi::Float64, target_lo::Float64,
                                                 t_base_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Bool, Float64, Float64}
    return _invert_hazard_rel_dd2(ci, state === nothing ? 0 : state.n_alive, t0, τa_hi, τa_lo, τb_hi, τb_lo,
                                  target_hi, target_lo, state === nothing ? nothing : state.environment, t_base_bf)
end
@inline function _invert_crowding_hazard_rel_dd2(ci, state::Union{Nothing, MarkedPopulationState},
                                                 t0::Float64, τa_hi::Float64, τa_lo::Float64,
                                                 τb_hi::Float64, τb_lo::Float64,
                                                 target_hi::Float64, target_lo::Float64,
                                                 t_base_bf::Union{Nothing, BigFloat} = nothing)::Tuple{Bool, Float64, Float64}
    _validate_hazard_target(target_hi)
    (target_hi < 0.0 || (target_hi == 0.0 && target_lo <= 0.0)) && return (true, τa_hi, τa_lo)
    _dd_le(τb_hi, τb_lo, τa_hi, τa_lo) && return (false, 0.0, 0.0)
    ta = t_base_bf === nothing ? _dd_abs_f64(t0, τa_hi, τa_lo) : _canon_time(Float64(t_base_bf + BigFloat(τa_hi) + BigFloat(τa_lo)))
    tb = t_base_bf === nothing ? _dd_abs_f64(t0, τb_hi, τb_lo) : _canon_time(Float64(t_base_bf + BigFloat(τb_hi) + BigFloat(τb_lo)))
    hit, val = invert_crowding_hazard(ci, state, ta, tb, target_hi + target_lo)
    hit || return (false, val, 0.0)
    r_hi, r_lo = if t_base_bf === nothing
        _dd_sub(val, 0.0, _canon_time(t0), 0.0)
    else
        setprecision(BigFloat, max(256, precision(t_base_bf) + 64)) do
            d = BigFloat(val) - t_base_bf
            hi = Float64(d)
            lo = Float64(d - BigFloat(hi))
            _dd_twosum(hi, lo)
        end
    end
    if _dd_lt(r_hi, r_lo, τa_hi, τa_lo)
        return (true, τa_hi, τa_lo)
    elseif _dd_gt(r_hi, r_lo, τb_hi, τb_lo)
        return (true, τb_hi, τb_lo)
    end
    return (true, r_hi, r_lo)
end

"""
    ConstantBirthRate(rate::Real)

Constant non-negative per-individual birth rate `b(rec, state, t) = rate`, certified
for automatic [`SeparableClock`](@ref) selection and `O(1)` rate lookup.
"""
struct ConstantBirthRate
    rate::Float64
    function ConstantBirthRate(rate::Real)
        rf = Float64(rate)
        (isfinite(rf) && rf >= 0.0) || throw(ArgumentError("ConstantBirthRate requires finite rate >= 0; got $rf."))
        return new(rf)
    end
end
const _ConstantBirthRate = ConstantBirthRate
@inline (br::ConstantBirthRate)(rec, state, t)::Float64 = br.rate

# Crowding rate helpers
"""
    LinearCrowdingRate(K::Real)

Shared crowding hazard `c(N, t) = N / K` (`K > 0`).
"""
struct LinearCrowdingRate
    K::Float64
    function LinearCrowdingRate(K::Real)
        Kf = Float64(K)
        (isfinite(Kf) && Kf > 0.0) || throw(ArgumentError("LinearCrowdingRate requires finite K > 0; got $Kf."))
        return new(Kf)
    end
end
@inline (cr::LinearCrowdingRate)(state::MarkedPopulationState, t::Float64)::Float64 = Float64(state.n_alive) / cr.K

"""
    ZeroCrowdingRate()

Zero crowding hazard (`c = 0.0`).
"""
struct ZeroCrowdingRate end
@inline (::ZeroCrowdingRate)(::MarkedPopulationState, ::Float64)::Float64 = 0.0

# ---------------------------------------------------------------------------
# MarkedPopulationProblem & supports()
# ---------------------------------------------------------------------------

"""
    MarkedPopulationProblem(; initial_individuals, tspan, offspring_mark,
                            birth_rate = nothing,
                            birth_hazard = nothing,
                            intrinsic_hazard = ConstantHazard(0.0),
                            crowding_rate = nothing,
                            crowding_integral = nothing,
                            mate_selector = nothing,
                            actions = MarkedAction[],
                            environment = nothing,
                            census_fn = state -> state.n_alive,
                            noise = SellkeNoise(1, 1),
                            coupling_guarantee = :lineage_keyed,
                            clock_structure = nothing,
                            hazard_knots_fn = nothing,
                            require_mate = false)

Immutable problem specification for a continuous-time marked parent-linked population
process with integrated clocks (ADR-009 / SK-01 & SK-02).

- Piecewise-constant intensities between events, scheduled actions, and `hazard_knots_fn`
  breakpoints are specified via `birth_rate(rec, state, t)` and `crowding_rate(state, t)`.
- Continuous time-varying birth or crowding intensities are specified via the integrated
  interfaces `birth_hazard(rec, state, t0, t1)` (or an [`AbstractIntrinsicHazard`](@ref))
  and `crowding_integral(state, t0, t1)` (or an [`AbstractIntrinsicHazard`](@ref)).
- When `clock_structure === nothing`, built-in separable primitives (`ConstantBirthRate`,
  `ZeroCrowdingRate`, `LinearCrowdingRate`, and `AbstractIntrinsicHazard` with no
  `hazard_knots_fn`) default to [`SeparableClock`](@ref); arbitrary user closures default
  safely to [`GeneralClock`](@ref) unless the caller explicitly certifies
  `clock_structure = SeparableClock()`.
"""
struct MarkedPopulationProblem{ID, M, BR, BH, OM, IH, CR, CI, MS, CF, E, NT <: AbstractSellkeNoise, CS <: AbstractMarkedClockStructure, KF}
    initial_individuals::Vector{IndividualRecord{ID, M}}
    tspan::Tuple{Float64, Float64}
    birth_rate::BR
    birth_hazard::BH
    offspring_mark::OM
    intrinsic_hazard::IH
    crowding_rate::CR
    crowding_integral::CI
    mate_selector::MS
    actions::Vector{MarkedAction}
    environment::E
    census_fn::CF
    noise::NT
    coupling_guarantee::Symbol
    clock_structure::CS
    hazard_knots_fn::KF
    require_mate::Bool
end

function MarkedPopulationProblem(; initial_individuals::AbstractVector{<:IndividualRecord{ID, M}},
                                 tspan::Tuple{<:Real, <:Real},
                                 birth_rate = nothing,
                                 birth_hazard = nothing,
                                 offspring_mark,
                                 intrinsic_hazard = ConstantHazard(0.0),
                                 crowding_rate = nothing,
                                 crowding_integral = nothing,
                                 mate_selector = nothing,
                                 actions::AbstractVector{<:MarkedAction} = MarkedAction[],
                                 environment = nothing,
                                 census_fn = state -> state.n_alive,
                                 noise::AbstractSellkeNoise = SellkeNoise(1, 1),
                                 coupling_guarantee::Symbol = :lineage_keyed,
                                 clock_structure::Union{Nothing, AbstractMarkedClockStructure} = nothing,
                                 hazard_knots_fn = nothing,
                                 require_mate::Bool = false) where {ID, M}
    t0, t1 = _canon_time(Float64(tspan[1])), _canon_time(Float64(tspan[2]))
    (isfinite(t0) && isfinite(t1) && t1 >= t0) ||
        throw(ArgumentError("MarkedPopulationProblem requires finite tspan with t1 >= t0; got ($t0, $t1)."))
    isfinite(t1 - t0) ||
        throw(ArgumentError("MarkedPopulationProblem requires representable finite elapsed span t1 - t0; got ($t0, $t1) with span $(t1 - t0)."))
    if birth_rate !== nothing && birth_hazard !== nothing
        throw(ArgumentError("Specify at most one of `birth_rate` (piecewise-constant) or `birth_hazard` (integrated); got both."))
    end
    eff_birth_rate = (birth_rate === nothing && birth_hazard === nothing) ? ConstantBirthRate(0.0) : birth_rate
    if crowding_rate !== nothing && crowding_integral !== nothing
        throw(ArgumentError("Specify at most one of `crowding_rate` (piecewise-constant) or `crowding_integral` (integrated); got both."))
    end
    eff_crowding_rate = (crowding_rate === nothing && crowding_integral === nothing) ? ZeroCrowdingRate() : crowding_rate
    coupling_guarantee in (:lineage_keyed, :shared_candidates, :common_time_change, :marginal_only) ||
        throw(ArgumentError("Unsupported coupling_guarantee `:$coupling_guarantee`."))
    if require_mate && mate_selector === nothing
        throw(ArgumentError("`require_mate = true` requires a non-nothing `mate_selector`."))
    end
    # V10: Default arbitrary user closures safely to GeneralClock(); built-in separable primitives get SeparableClock()
    eff_clock = if clock_structure !== nothing
        clock_structure
    else
        trusted_birth = (birth_hazard === nothing && eff_birth_rate isa ConstantBirthRate) ||
                        (birth_hazard isa AbstractIntrinsicHazard)
        trusted_crowd = (crowding_integral === nothing && (eff_crowding_rate isa ZeroCrowdingRate || eff_crowding_rate isa LinearCrowdingRate)) ||
                        (crowding_integral isa AbstractIntrinsicHazard)
        trusted_intr  = intrinsic_hazard isa AbstractIntrinsicHazard
        (trusted_birth && trusted_crowd && trusted_intr && hazard_knots_fn === nothing) ?
            SeparableClock() : GeneralClock()
    end
    # Deep-copy founder records so problem remains immutable across solves
    founders = IndividualRecord{ID, M}[
        IndividualRecord{ID, M}(r.id, r.lineage, r.parent1, r.parent2, r.birth_time,
                                deepcopy(r.mark), r.birth_count, r.alive,
                                r.lineage_path === nothing ? nothing : (r.lineage_path[1], copy(r.lineage_path[2])))
        for r in initial_individuals
    ]
    # Validate unique IDs, unique LineageKeys, and temporal consistency (F20)
    seen_ids = Set{ID}()
    seen_keys = Set{LineageKey}()
    for r in founders
        r.id in seen_ids && throw(ArgumentError("Duplicate founder id $(r.id) in initial_individuals."))
        r.lineage in seen_keys && throw(ArgumentError("Duplicate founder LineageKey $(r.lineage) in initial_individuals."))
        if r.alive && r.birth_time > t0
            throw(ArgumentError("Living founder $(r.id) has birth_time=$(r.birth_time) > tspan[1]=$t0; use a MarkedAction with introduce! for future introductions."))
        end
        push!(seen_ids, r.id)
        push!(seen_keys, r.lineage)
    end
    acts = MarkedAction[a for a in actions]
    # Stable sort preserves declared order for tied action times
    sort!(acts; by = a -> a.time, alg = Base.Sort.MergeSort)
    return MarkedPopulationProblem(
        founders, (t0, t1), eff_birth_rate, birth_hazard, offspring_mark, intrinsic_hazard,
        eff_crowding_rate, crowding_integral, mate_selector, acts, environment, census_fn, noise,
        coupling_guarantee, eff_clock, hazard_knots_fn, require_mate
    )
end

"""
    SupportReport(supported::Bool, reasons::Vector{String})

Diagnostic result returned by [`supports`](@ref).
"""
struct SupportReport
    supported::Bool
    reasons::Vector{String}
end

# Rank ordering of coupling guarantees for equivalence certification (F20)
function _coupling_supports_equivalence(guarantee::Symbol, equivalence::Symbol)::Bool
    equivalence === :marginal && return true
    equivalence === :counts && return guarantee in (:lineage_keyed, :shared_candidates, :common_time_change)
    equivalence === :identities && return guarantee in (:lineage_keyed, :shared_candidates)
    equivalence === :lineage_replay && return guarantee === :lineage_keyed
    return false
end

"""
    supports(prob::MarkedPopulationProblem, alg::AbstractMarkedSolver,
             equivalence::Symbol = :lineage_replay) -> SupportReport

Validate counts, identities, noise-tape certification, clock compatibility, and
equivalence contracts before solving (Section 8.2 / ADR-009).
"""
function supports(prob::MarkedPopulationProblem{ID, M}, alg::AbstractMarkedSolver,
                  equivalence::Symbol = :lineage_replay)::SupportReport where {ID, M}
    reasons = String[]
    if !(equivalence in (:counts, :identities, :lineage_replay, :marginal))
        push!(reasons, "Unknown equivalence contract `:$equivalence`; expected :counts, :identities, :lineage_replay, or :marginal.")
    elseif !_coupling_supports_equivalence(prob.coupling_guarantee, equivalence)
        push!(reasons, "Declared coupling_guarantee `:$(prob.coupling_guarantee)` does not certify requested equivalence `:$equivalence`.")
    end
    if !(ID === LineageKey || (isconcretetype(ID) && ID <: Integer && ID !== Bool))
        push!(reasons, "Unsupported IndividualRecord ID type `$ID`; requires LineageKey or a concrete non-Bool Integer type.")
    end
    # Certify ordinary keyed tapes (SellkeNoise & SplitSellkeNoise) initially (ADR-009 / Section 8.2)
    if !(prob.noise isa SellkeNoise || prob.noise isa SplitSellkeNoise)
        push!(reasons, "Noise tape $(typeof(prob.noise)) is not certified for MarkedPopulationProblem; use SellkeNoise or SplitSellkeNoise.")
    end
    if alg isa MarkedHeapSolver && !(prob.clock_structure isa SeparableClock)
        push!(reasons, "MarkedHeapSolver requires `clock_structure = SeparableClock()`; got $(typeof(prob.clock_structure)). Use MarkedScanSolver() for GeneralClock().")
    end
    if prob.tspan[2] < prob.tspan[1] || !isfinite(prob.tspan[1]) || !isfinite(prob.tspan[2]) || !isfinite(prob.tspan[2] - prob.tspan[1])
        push!(reasons, "Invalid tspan $(prob.tspan); finite t0 <= t1 with representable finite t1 - t0 required.")
    end
    # Z13: Revalidate founder ID & lineage uniqueness even if initial_individuals was mutated post-construction
    seen_f_ids = Set{ID}()
    seen_f_keys = Set{LineageKey}()
    for r in prob.initial_individuals
        if r.alive && r.birth_time > prob.tspan[1]
            push!(reasons, "Living founder $(r.id) has birth_time=$(r.birth_time) > tspan[1]=$(prob.tspan[1]).")
            break
        end
        if r.id in seen_f_ids
            push!(reasons, "Duplicate founder individual ID $(r.id) in initial_individuals.")
            break
        end
        if r.lineage in seen_f_keys
            push!(reasons, "Duplicate founder LineageKey $(r.lineage) in initial_individuals.")
            break
        end
        push!(seen_f_ids, r.id)
        push!(seen_f_keys, r.lineage)
    end
    # W17 / Z06: Validate QuadraticRampHazard across all three channels on detached environment
    has_t0_action = any(a -> a.time == prob.tspan[1], prob.actions)
    if !has_t0_action && prob.tspan[2] > prob.tspan[1]
        env_check = _detach_val(prob.environment)
        for (ch_name, ch_obj) in (("intrinsic_hazard", prob.intrinsic_hazard),
                                  ("birth_hazard", prob.birth_hazard),
                                  ("crowding_integral", prob.crowding_integral))
            if ch_obj isa QuadraticRampHazard
                try
                    _resolve_quad_params(ch_obj, env_check)
                catch e
                    push!(reasons, "Invalid QuadraticRampHazard in `$ch_name` at initial environment: $(sprint(showerror, e))")
                end
            end
        end
    end
    # W06 / X04 / Y08 / Z06 / Z11 / Z12: Reject non-compensated absolute-time callables on sub-ULP static action
    # partitions OR active initial-epoch user-knot sub-intervals (never checking knots past the first action boundary!)
    if prob.tspan[2] > prob.tspan[1]
        has_custom_int = any(ch -> ch !== nothing && !_supports_rel_dd(ch),
                             (prob.intrinsic_hazard, prob.birth_hazard, prob.crowding_integral))
        if has_custom_int
            t0_s, t1_s = prob.tspan[1], prob.tspan[2]
            act_pts = Float64[t0_s]
            t_epoch_end = t1_s
            for a in prob.actions
                if t0_s < a.time < t1_s
                    push!(act_pts, a.time)
                    a.time < t_epoch_end && (t_epoch_end = a.time)
                end
            end
            push!(act_pts, t1_s)
            sort!(act_pts); unique!(act_pts)

            bad_interval = nothing
            for idx_s in 1:(length(act_pts) - 1)
                sa, sb = act_pts[idx_s], act_pts[idx_s + 1]
                span_s = sb - sa
                max_abs_s = max(abs(sa), abs(sb))
                if span_s > 0.0 && eps(max_abs_s) > 1e-6 * span_s
                    bad_interval = (sa, sb, span_s, eps(max_abs_s))
                    break
                end
            end
            if bad_interval === nothing && !has_t0_action && prob.hazard_knots_fn !== nothing
                epoch_pts = Float64[t0_s]
                try
                    for k in prob.hazard_knots_fn(_detach_val(prob.environment))
                        kf = _canon_time(Float64(k))
                        if isfinite(kf) && t0_s < kf < t_epoch_end
                            push!(epoch_pts, kf)
                        end
                    end
                catch
                    # Environment-dependent knots validated when initialized
                end
                push!(epoch_pts, t_epoch_end)
                sort!(epoch_pts); unique!(epoch_pts)
                for idx_s in 1:(length(epoch_pts) - 1)
                    sa, sb = epoch_pts[idx_s], epoch_pts[idx_s + 1]
                    span_s = sb - sa
                    max_abs_s = max(abs(sa), abs(sb))
                    if span_s > 0.0 && eps(max_abs_s) > 1e-6 * span_s
                        bad_interval = (sa, sb, span_s, eps(max_abs_s))
                        break
                    end
                end
            end
            if bad_interval !== nothing
                sa, sb, span_s, eps_s = bad_interval
                for (ch_name, ch_obj) in (("intrinsic_hazard", prob.intrinsic_hazard),
                                          ("birth_hazard", prob.birth_hazard),
                                          ("crowding_integral", prob.crowding_integral))
                    if ch_obj !== nothing && !_supports_rel_dd(ch_obj)
                        push!(reasons, "Custom absolute-time callable `$ch_name` cannot resolve sub-ULP event times on interval ($sa, $sb) (eps=$eps_s vs span=$span_s); use ConstantHazard/QuadraticRampHazard or shift tspan.")
                    end
                end
            end
        end
    end
    return SupportReport(isempty(reasons), reasons)
end

# Epoch-origin-preserving exact timestamp for historical pedigree inclusion, extancy & branch lengths (Y13, Y14, Y15)
struct _ExactTS
    orig::Float64
    hi::Float64
    lo::Float64
    bf::Union{Nothing, BigFloat}
end
@inline _ExactTS(t::Float64) = _ExactTS(_canon_time(t), 0.0, 0.0, nothing)
@inline _ExactTS(orig::Float64, hi::Float64, lo::Float64) = _ExactTS(_canon_time(orig), hi, lo, nothing)

@inline function _ts_isfinite(a::_ExactTS)::Bool
    return isfinite(a.orig) && isfinite(a.hi) && isfinite(a.lo) && (a.bf === nothing || isfinite(a.bf))
end

function _ts_cmp(a::_ExactTS, b::_ExactTS)::Int
    if a.bf === nothing && b.bf === nothing && a.orig == b.orig
        return _dd_cmp(a.hi, a.lo, b.hi, b.lo)
    end
    if !_ts_isfinite(a) || !_ts_isfinite(b)
        af = a.bf === nothing ? ((a.orig + a.hi) + a.lo) : Float64(a.bf + BigFloat(a.hi) + BigFloat(a.lo))
        bf_v = b.bf === nothing ? ((b.orig + b.hi) + b.lo) : Float64(b.bf + BigFloat(b.hi) + BigFloat(b.lo))
        return af < bf_v ? -1 : (af > bf_v ? 1 : 0)
    end
    prec = max(256, a.bf === nothing ? 256 : precision(a.bf) + 64, b.bf === nothing ? 256 : precision(b.bf) + 64)
    s_bf = setprecision(BigFloat, prec) do
        va = (a.bf === nothing ? BigFloat(a.orig) : BigFloat(a.bf)) + BigFloat(a.hi) + BigFloat(a.lo)
        vb = (b.bf === nothing ? BigFloat(b.orig) : BigFloat(b.bf)) + BigFloat(b.hi) + BigFloat(b.lo)
        d = va - vb
        tol = ldexp(max(abs(va), abs(vb)), -(prec - 56))
        d > tol && return 1
        d < -tol && return -1
        return 0
    end
    s_bf != 0 && return s_bf
    if a.bf === nothing && b.bf === nothing
        va_r = Rational{BigInt}(a.orig) + Rational{BigInt}(a.hi) + Rational{BigInt}(a.lo)
        vb_r = Rational{BigInt}(b.orig) + Rational{BigInt}(b.hi) + Rational{BigInt}(b.lo)
        return va_r > vb_r ? 1 : (va_r < vb_r ? -1 : 0)
    end
    return setprecision(BigFloat, prec * 2) do
        va = (a.bf === nothing ? BigFloat(a.orig) : BigFloat(a.bf)) + BigFloat(a.hi) + BigFloat(a.lo)
        vb = (b.bf === nothing ? BigFloat(b.orig) : BigFloat(b.bf)) + BigFloat(b.hi) + BigFloat(b.lo)
        va > vb ? 1 : (va < vb ? -1 : 0)
    end
end

@inline _ts_le(a::_ExactTS, b::_ExactTS)::Bool = _ts_cmp(a, b) <= 0
@inline _ts_lt(a::_ExactTS, b::_ExactTS)::Bool = _ts_cmp(a, b) < 0
@inline _ts_gt(a::_ExactTS, b::_ExactTS)::Bool = _ts_cmp(a, b) > 0
@inline _ts_max(a::_ExactTS, b::_ExactTS)::_ExactTS = _ts_cmp(a, b) >= 0 ? a : b
@inline _ts_min(a::_ExactTS, b::_ExactTS)::_ExactTS = _ts_cmp(a, b) <= 0 ? a : b

function _ts_diff_f64(b::_ExactTS, a::_ExactTS)::Float64
    if a.bf === nothing && b.bf === nothing && a.orig == b.orig
        d_hi, d_lo = _dd_sub(b.hi, b.lo, a.hi, a.lo)
        return max(0.0, d_hi + d_lo)
    end
    prec = max(256, a.bf === nothing ? 256 : precision(a.bf) + 64, b.bf === nothing ? 256 : precision(b.bf) + 64)
    return setprecision(BigFloat, prec) do
        va = (a.bf === nothing ? BigFloat(a.orig) : BigFloat(a.bf)) + BigFloat(a.hi) + BigFloat(a.lo)
        vb = (b.bf === nothing ? BigFloat(b.orig) : BigFloat(b.bf)) + BigFloat(b.hi) + BigFloat(b.lo)
        max(0.0, Float64(vb - va))
    end
end

"""
    MarkedPopulationSolution{ID, M, C}

Result returned by `solve(prob::MarkedPopulationProblem, alg::AbstractMarkedSolver; ...)`.
"""
struct MarkedPopulationSolution{ID, M, C}
    t::Vector{Float64}
    n::Vector{Int}
    census::Vector{C}
    events::Union{Nothing, Vector{EventRecord{ID, M}}}
    individuals::Vector{IndividualRecord{ID, M}}
    pedigree::Union{Nothing, Vector{PedigreeEdge{ID}}}
    retcode::SciMLBase.ReturnCode.T
    first_extinction_time::Union{Nothing, Float64}
    n_events::Int
    coupling_guarantee::Symbol
    tspan::Tuple{Float64, Float64}
    initial_founders::Vector{IndividualRecord{ID, M}}
    t_reached::Float64
    lifecycle::Union{Nothing, Vector{Tuple{Symbol, ID, Union{Nothing, ID}, Union{Nothing, ID}, Float64}}}
    t_reached_complete::Bool
    lifecycle_dd::Union{Nothing, Vector{Tuple{Symbol, ID, _ExactTS}}}
    t_reached_dd::_ExactTS
    has_biparental::Bool
    has_unrecorded_removals::Bool
end

function _legacy_obs_max_time(events, individuals)::Float64
    t_obs = -Inf
    if events !== nothing
        for ev in events
            tf = Float64(ev.time)
            isfinite(tf) && tf > t_obs && (t_obs = tf)
        end
    end
    for ind in individuals
        tf = Float64(ind.birth_time)
        isfinite(tf) && tf > t_obs && (t_obs = tf)
    end
    return t_obs
end

function MarkedPopulationSolution{ID, M, C}(t, n, census, events, individuals, pedigree,
                                            retcode, first_ext, n_events, coupling_guarantee) where {ID, M, C}
    t_obs_hist = _legacy_obs_max_time(events, individuals)
    t0_inf = isempty(t) ? (isfinite(t_obs_hist) ? t_obs_hist : 0.0) : Float64(t[1])
    t_grid_end = isempty(t) ? -Inf : Float64(t[end])
    has_later_hist = isfinite(t_obs_hist) && (isempty(t) || t_obs_hist > t_grid_end)
    t_reached_inf = max(t0_inf, isempty(t) ? t0_inf : t_grid_end, isfinite(t_obs_hist) ? t_obs_hist : t0_inf)
    # D04 / D05: If retained events/births occur strictly after t[end], sparse saveat hides the true horizon -> uncertified
    t_complete_inf = (retcode != SciMLBase.ReturnCode.MaxIters) && !has_later_hist
    return MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
        (t0_inf, t_reached_inf),
        IndividualRecord{ID, M}[],
        t_reached_inf,
        nothing,
        t_complete_inf,
        nothing,
        _ExactTS(t_reached_inf),
        false,
        events === nothing,
    )
end

function MarkedPopulationSolution{ID, M, C}(t, n, census, events, individuals, pedigree,
                                            retcode, first_ext, n_events, coupling_guarantee,
                                            tspan, initial_founders) where {ID, M, C}
    t0_f = Float64(tspan[1])
    t1_f = Float64(tspan[2])
    # D03 / D05: On truncated solves (MaxIters), never fabricate t_reached = tspan[2]; infer bounded observed time and mark uncertified
    is_trunc = (retcode == SciMLBase.ReturnCode.MaxIters)
    t_reached_inf = if is_trunc
        t_obs = max(isempty(t) ? -Inf : Float64(t[end]), _legacy_obs_max_time(events, individuals))
        isfinite(t_obs) ? clamp(t_obs, min(t0_f, t1_f), max(t0_f, t1_f)) : t0_f
    else
        t1_f
    end
    return MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
        tspan, initial_founders, t_reached_inf, nothing, !is_trunc, nothing,
        _ExactTS(t_reached_inf), false,
        events === nothing,
    )
end

# Z14 / A10 / B06: Backwards-compatible 16-, 17-, and 18-argument constructors (conservative completeness default when history is absent)
function MarkedPopulationSolution{ID, M, C}(t, n, census, events, individuals, pedigree,
                                            retcode, first_ext, n_events, coupling_guarantee,
                                            tspan, initial_founders, t_reached, lifecycle,
                                            t_reached_complete, lifecycle_dd) where {ID, M, C}
    ldd = if lifecycle_dd === nothing
        nothing
    elseif lifecycle_dd isa Vector{Tuple{Symbol, ID, _ExactTS}}
        lifecycle_dd
    else
        t0c = _canon_time(Float64(tspan[1]))
        Tuple{Symbol, ID, _ExactTS}[
            (entry[1], entry[2], length(entry) == 3 ? entry[3] : _ExactTS(t0c, Float64(entry[3]), Float64(entry[4])))
            for entry in lifecycle_dd
        ]
    end
    return MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
        tspan, initial_founders, t_reached, lifecycle, t_reached_complete,
        ldd, _ExactTS(Float64(t_reached)), false,
        events === nothing && lifecycle === nothing,
    )
end

MarkedPopulationSolution{ID, M, C}(t, n, census, events, individuals, pedigree,
                                   retcode, first_ext, n_events, coupling_guarantee,
                                   tspan, initial_founders, t_reached, lifecycle,
                                   t_reached_complete, lifecycle_dd, t_reached_dd) where {ID, M, C} =
    MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
        tspan, initial_founders, t_reached, lifecycle, t_reached_complete,
        lifecycle_dd, t_reached_dd, false,
        events === nothing && lifecycle === nothing,
    )

MarkedPopulationSolution{ID, M, C}(t, n, census, events, individuals, pedigree,
                                   retcode, first_ext, n_events, coupling_guarantee,
                                   tspan, initial_founders, t_reached, lifecycle,
                                   t_reached_complete, lifecycle_dd, t_reached_dd,
                                   has_biparental) where {ID, M, C} =
    MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
        tspan, initial_founders, t_reached, lifecycle, t_reached_complete,
        lifecycle_dd, t_reached_dd, has_biparental,
        events === nothing && lifecycle === nothing,
    )

MarkedPopulationSolution{ID, M, C}(t, n, census, events, individuals, pedigree,
                                   retcode, first_ext, n_events, coupling_guarantee,
                                   tspan, initial_founders, t_reached, lifecycle) where {ID, M, C} =
    MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
        tspan, initial_founders, t_reached, lifecycle, retcode != SciMLBase.ReturnCode.MaxIters, nothing,
        _ExactTS(Float64(t_reached)), false,
        events === nothing && lifecycle === nothing,
    )

MarkedPopulationSolution{ID, M, C}(t, n, census, events, individuals, pedigree,
                                   retcode, first_ext, n_events, coupling_guarantee,
                                   tspan, initial_founders, t_reached, lifecycle, t_reached_complete) where {ID, M, C} =
    MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
        tspan, initial_founders, t_reached, lifecycle, t_reached_complete, nothing, _ExactTS(Float64(t_reached)), false,
        events === nothing && lifecycle === nothing,
    )

# A10: Type-inferred outer constructors forwarding to all historical arities (10, 12, 14, 15, 16, 17, 18)
MarkedPopulationSolution(t::Vector{Float64}, n::Vector{Int}, census::Vector{C},
                         events, individuals::Vector{IndividualRecord{ID, M}}, pedigree,
                         retcode, first_ext, n_events, coupling_guarantee) where {ID, M, C} =
    MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
    )

MarkedPopulationSolution(t::Vector{Float64}, n::Vector{Int}, census::Vector{C},
                         events, individuals::Vector{IndividualRecord{ID, M}}, pedigree,
                         retcode, first_ext, n_events, coupling_guarantee,
                         tspan, initial_founders) where {ID, M, C} =
    MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
        tspan, initial_founders,
    )

MarkedPopulationSolution(t::Vector{Float64}, n::Vector{Int}, census::Vector{C},
                         events, individuals::Vector{IndividualRecord{ID, M}}, pedigree,
                         retcode, first_ext, n_events, coupling_guarantee,
                         tspan, initial_founders, t_reached, lifecycle) where {ID, M, C} =
    MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
        tspan, initial_founders, t_reached, lifecycle,
    )

MarkedPopulationSolution(t::Vector{Float64}, n::Vector{Int}, census::Vector{C},
                         events, individuals::Vector{IndividualRecord{ID, M}}, pedigree,
                         retcode, first_ext, n_events, coupling_guarantee,
                         tspan, initial_founders, t_reached, lifecycle, t_reached_complete) where {ID, M, C} =
    MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
        tspan, initial_founders, t_reached, lifecycle, t_reached_complete,
    )

MarkedPopulationSolution(t::Vector{Float64}, n::Vector{Int}, census::Vector{C},
                         events, individuals::Vector{IndividualRecord{ID, M}}, pedigree,
                         retcode, first_ext, n_events, coupling_guarantee,
                         tspan, initial_founders, t_reached, lifecycle,
                         t_reached_complete, lifecycle_dd) where {ID, M, C} =
    MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
        tspan, initial_founders, t_reached, lifecycle, t_reached_complete, lifecycle_dd,
    )

MarkedPopulationSolution(t::Vector{Float64}, n::Vector{Int}, census::Vector{C},
                         events, individuals::Vector{IndividualRecord{ID, M}}, pedigree,
                         retcode, first_ext, n_events, coupling_guarantee,
                         tspan, initial_founders, t_reached, lifecycle,
                         t_reached_complete, lifecycle_dd, t_reached_dd) where {ID, M, C} =
    MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
        tspan, initial_founders, t_reached, lifecycle, t_reached_complete, lifecycle_dd, t_reached_dd,
    )

MarkedPopulationSolution(t::Vector{Float64}, n::Vector{Int}, census::Vector{C},
                         events, individuals::Vector{IndividualRecord{ID, M}}, pedigree,
                         retcode, first_ext, n_events, coupling_guarantee,
                         tspan, initial_founders, t_reached, lifecycle,
                         t_reached_complete, lifecycle_dd, t_reached_dd, has_biparental) where {ID, M, C} =
    MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
        tspan, initial_founders, t_reached, lifecycle, t_reached_complete, lifecycle_dd, t_reached_dd, has_biparental,
    )

# ---------------------------------------------------------------------------
# ReMASTER-Style `@marked_rules` DSL for MarkedPopulationProblem (ADR-010)
# ---------------------------------------------------------------------------

"""
    MarkedRule(rate, rule::LineageRule, kind::Symbol)

A single declarative marked-population event rule pairing a rate/hazard specification
with a ReMASTER-style `LineageRule`.
"""
struct MarkedRule{R}
    rate::R
    rule::LineageRule
    kind::Symbol
end

"""
    MarkedRuleSet

Compiled collection of ReMASTER-style [`MarkedRule`](@ref) entries built by
[`@marked_rules`](@ref), declaring parent-retaining clonal (`X:p --> X:p + X:p`)
or biparental (`X:p1 + X:p2 --> X:p1 + X:p2 + X:(p1, p2)`) births and intrinsic /
crowding deaths (`X:p --> ∅`) for a single marked individual species.
"""
struct MarkedRuleSet
    species::Symbol
    rules::Vector{MarkedRule}
    birth_rule::Union{Nothing, MarkedRule}
    death_intrinsic_rule::Union{Nothing, MarkedRule}
    death_crowding_rule::Union{Nothing, MarkedRule}
    is_biparental::Bool
end

function _build_marked_ruleset(entries::Vector{Tuple{Any, LineageRule, Union{Nothing, Symbol}}})::MarkedRuleSet
    isempty(entries) &&
        throw(ArgumentError("@marked_rules requires at least one reaction rule."))
    species_seen = Set{Symbol}()
    for (_, lr, _) in entries
        for a in lr.lhs
            push!(species_seen, a.species)
        end
        for a in lr.rhs
            push!(species_seen, a.species)
        end
    end
    length(species_seen) == 1 ||
        throw(ArgumentError("@marked_rules currently supports a single tracked individual species per MarkedRuleSet; found $(sort!(collect(species_seen)))."))
    sp = first(species_seen)

    rules = MarkedRule[]
    birth_rule::Union{Nothing, MarkedRule} = nothing
    death_intrinsic_rule::Union{Nothing, MarkedRule} = nothing
    death_crowding_rule::Union{Nothing, MarkedRule} = nothing
    is_biparental = false

    for (rate, lr, chan) in entries
        if lr.role === :birth || lr.role === :biparental_birth
            chan === nothing ||
                throw(ArgumentError("`channel = :$chan` is only valid on death rules (`$sp:p --> ∅`), not birth rule `$(lr.rx_tag)`."))
            birth_rule === nothing ||
                throw(ArgumentError("@marked_rules supports at most one birth rule; got duplicate birth rule `$(lr.rx_tag)`."))
            # F21: Validate exact reaction stoichiometry and parent/child shapes (no stray untagged atoms)
            all(a -> !isempty(a.tags), lr.lhs) && all(a -> !isempty(a.tags), lr.rhs) ||
                throw(ArgumentError("MarkedPopulationProblem birth rules require every reactant and product atom to carry a lineage tag (e.g. `$sp:p --> $sp:p + $sp:p` or `$sp:p1 + $sp:p2 --> $sp:p1 + $sp:p2 + $sp:(p1, p2)`)."))
            (isempty(lr.removals) && isempty(lr.resources) && length(lr.offspring) == 1) ||
                throw(ArgumentError("MarkedPopulationProblem birth rules must retain all parent(s) and produce exactly one offspring (e.g. `$sp:p --> $sp:p + $sp:p` or `$sp:p1 + $sp:p2 --> $sp:p1 + $sp:p2 + $sp:(p1, p2)`)."))
            if lr.role === :biparental_birth
                # V24 / W32: Check cardinality BEFORE indexing lr.lhs[2], then verify two distinct parental tags
                (length(lr.lhs) == 2 && length(lr.rhs) == 3 && length(lr.continuations) == 2 &&
                 length(lr.offspring[1].first) == 2) ||
                    throw(ArgumentError("Biparental birth rules must have exact form `$sp:p1 + $sp:p2 --> $sp:p1 + $sp:p2 + $sp:(p1, p2)` with two distinct parental tags."))
                lhs_tags = Symbol[lr.lhs[1].tags[1], lr.lhs[2].tags[1]]
                off_tags = lr.offspring[1].first
                (off_tags[1] != off_tags[2] && Set(off_tags) == Set(lhs_tags)) ||
                    throw(ArgumentError("Biparental birth rules must have exact form `$sp:p1 + $sp:p2 --> $sp:p1 + $sp:p2 + $sp:(p1, p2)` with two distinct parental tags."))
                is_biparental = true
            else
                (length(lr.lhs) == 1 && length(lr.rhs) == 2 && length(lr.continuations) == 1 &&
                 length(lr.offspring[1].first) == 1) ||
                    throw(ArgumentError("Clonal birth rules must have exact form `$sp:p --> $sp:p + $sp:p`."))
            end
            mr = MarkedRule(rate, lr, lr.role)
            birth_rule = mr
            push!(rules, mr)
        elseif lr.role === :death
            # F21: Validate exact death reaction shape `X:p --> ∅` (no untagged RHS survivors)
            (length(lr.lhs) == 1 && isempty(lr.rhs) && length(lr.removals) == 1 &&
             isempty(lr.continuations) && isempty(lr.offspring) && isempty(lr.resources)) ||
                throw(ArgumentError("MarkedPopulationProblem death rules must have exact form `$sp:p --> ∅` (or `$sp:p --> 0`)."))
            eff_chan = if chan !== nothing
                chan in (:intrinsic, :crowding) ||
                    throw(ArgumentError("Unsupported death channel `:$chan`; expected `:intrinsic` or `:crowding`."))
                chan
            elseif rate isa LinearCrowdingRate || rate isa ZeroCrowdingRate
                :crowding
            elseif rate isa AbstractIntrinsicHazard
                :intrinsic
            elseif death_intrinsic_rule === nothing
                :intrinsic
            else
                throw(ArgumentError("Multiple unlabelled death rules in @marked_rules; annotate crowding mortality with `[channel = :crowding]` or pass `LinearCrowdingRate(...)`."))
            end
            if eff_chan === :crowding
                death_crowding_rule === nothing ||
                    throw(ArgumentError("Duplicate crowding death rule in @marked_rules."))
                mr = MarkedRule(rate, lr, :death_crowding)
                death_crowding_rule = mr
                push!(rules, mr)
            else
                death_intrinsic_rule === nothing ||
                    throw(ArgumentError("Duplicate intrinsic death rule in @marked_rules."))
                mr = MarkedRule(rate, lr, :death_intrinsic)
                death_intrinsic_rule = mr
                push!(rules, mr)
            end
        else
            throw(ArgumentError("Unsupported rule role `:$(lr.role)` in @marked_rules; expected parent-retaining birth (`$sp:p --> $sp:p + $sp:p` or `$sp:p1 + $sp:p2 --> $sp:p1 + $sp:p2 + $sp:(p1, p2)`) or individual death (`$sp:p --> ∅`)."))
        end
    end

    return MarkedRuleSet(sp, rules, birth_rule, death_intrinsic_rule, death_crowding_rule, is_biparental)
end

function _parse_marked_rule_channel(meta_ex)
    (meta_ex isa Expr && meta_ex.head === :vect) ||
        throw(ArgumentError("@marked_rules metadata must be a bracket list like `[channel = :crowding]`; got `$meta_ex`."))
    chan = nothing
    for item in meta_ex.args
        if item isa Expr && item.head === :(=) && item.args[1] === :channel
            rhs = item.args[2]
            chan = rhs isa QuoteNode ? rhs.value : Symbol(rhs)
        else
            throw(ArgumentError("@marked_rules unknown metadata key `$item`; supported keys: `channel`."))
        end
    end
    return chan
end

"""
    @marked_rules begin
        b, X:p --> X:p + X:p
        h, X:p --> ∅
        c, X:p --> ∅, [channel = :crowding]
    end

Declare a [`MarkedRuleSet`](@ref) using ReMASTER-style `:tag` parent–child lineage
syntax (ADR-010) for clonal (`X:p --> X:p + X:p`) or biparental
(`X:p1 + X:p2 --> X:p1 + X:p2 + X:(p1, p2)`) marked birth–death processes.

Pass the resulting `MarkedRuleSet` directly to `MarkedPopulationProblem(rules; ...)`.
"""
macro marked_rules(block_ex)
    (block_ex isa Expr && block_ex.head === :block) ||
        throw(ArgumentError("@marked_rules expects a `begin ... end` block."))
    entry_exprs = Any[]
    idx = 0
    for st in block_ex.args
        st isa LineNumberNode && continue
        (st isa Expr && st.head === :tuple && (length(st.args) == 2 || length(st.args) == 3)) ||
            throw(ArgumentError("@marked_rules line must have form `rate, LHS --> RHS [, [channel = :crowding]]`; got `$st`."))
        idx += 1
        rate_ex = st.args[1]
        rx_ex = st.args[2]
        chan = length(st.args) == 3 ? _parse_marked_rule_channel(st.args[3]) : nothing
        _, rule = parse_lineage_reaction(rx_ex; rx_tag = Symbol(:marked_rule_, idx))
        rule_ex = _lineage_rule_expr(rule)
        chan_ex = chan === nothing ? :nothing : QuoteNode(chan)
        push!(entry_exprs, :(($(esc(rate_ex)), $rule_ex, $chan_ex)))
    end
    return :($(GlobalRef(@__MODULE__, :_build_marked_ruleset))(
        Tuple{Any, $(GlobalRef(parentmodule(@__MODULE__), :LineageRule)), Union{Nothing, Symbol}}[$(entry_exprs...)]
    ))
end

"""
    MarkedPopulationProblem(rules::MarkedRuleSet; initial_individuals, tspan,
                            offspring_mark, mate_selector = nothing, ...)

Construct a [`MarkedPopulationProblem`](@ref) directly from a ReMASTER-style
[`MarkedRuleSet`](@ref) produced by [`@marked_rules`](@ref).

- Scalar birth rates are wrapped as constant per-individual birth rate closures.
- Scalar intrinsic death rates are wrapped as `ConstantHazard(rate)`.
- Scalar crowding death rates `c >= 0` are wrapped as per-competitor crowding hazard
  `N * c` (`ZeroCrowdingRate()` if `c == 0`, else `LinearCrowdingRate(1 / c)`); pass
  `LinearCrowdingRate(K)` directly to specify carrying capacity `K` (`N / K`).
- Biparental rules (`X:p1 + X:p2 --> X:p1 + X:p2 + X:(p1, p2)`) require a non-`nothing`
  `mate_selector`; clonal rules (`X:p --> X:p + X:p`) reject a non-`nothing` `mate_selector`.
"""
function MarkedPopulationProblem(rules::MarkedRuleSet;
                                 initial_individuals::AbstractVector{<:IndividualRecord{ID, M}},
                                 tspan::Tuple{<:Real, <:Real},
                                 offspring_mark,
                                 mate_selector = nothing,
                                 actions::AbstractVector{<:MarkedAction} = MarkedAction[],
                                 environment = nothing,
                                 census_fn = state -> state.n_alive,
                                 noise::AbstractSellkeNoise = SellkeNoise(1, 1),
                                 coupling_guarantee::Symbol = :lineage_keyed,
                                 clock_structure::Union{Nothing, AbstractMarkedClockStructure} = nothing,
                                 hazard_knots_fn = nothing) where {ID, M}
    if rules.is_biparental
        mate_selector !== nothing ||
            throw(ArgumentError("Biparental rule in MarkedRuleSet (`$(rules.species):p1 + $(rules.species):p2 --> $(rules.species):p1 + $(rules.species):p2 + $(rules.species):(p1, p2)`) requires a `mate_selector` callback."))
    elseif rules.birth_rule !== nothing && mate_selector !== nothing
        throw(ArgumentError("Clonal birth rule in MarkedRuleSet (`$(rules.species):p --> $(rules.species):p + $(rules.species):p`) cannot be combined with `mate_selector`; declare a biparental rule `$(rules.species):p1 + $(rules.species):p2 --> $(rules.species):p1 + $(rules.species):p2 + $(rules.species):(p1, p2)` instead."))
    end

    br_fn = nothing
    bh_obj = nothing
    if rules.birth_rule === nothing
        br_fn = ConstantBirthRate(0.0)
    else
        r_b = rules.birth_rule.rate
        if r_b isa Real
            br_fn = ConstantBirthRate(r_b)
        elseif r_b isa AbstractIntrinsicHazard
            bh_obj = r_b
        else
            br_fn = r_b
        end
    end

    ih_obj = if rules.death_intrinsic_rule === nothing
        ConstantHazard(0.0)
    else
        r_i = rules.death_intrinsic_rule.rate
        r_i isa Real ? ConstantHazard(Float64(r_i)) : r_i
    end

    cr_obj = nothing
    ci_obj = nothing
    if rules.death_crowding_rule === nothing
        cr_obj = ZeroCrowdingRate()
    else
        r_c = rules.death_crowding_rule.rate
        if r_c isa Real
            rf_c = Float64(r_c)
            (isfinite(rf_c) && rf_c >= 0.0) || throw(ArgumentError("Crowding rate coefficient must be finite and >= 0; got $rf_c."))
            cr_obj = rf_c == 0.0 ? ZeroCrowdingRate() : LinearCrowdingRate(1.0 / rf_c)
        elseif r_c isa AbstractIntrinsicHazard
            ci_obj = r_c
        else
            cr_obj = r_c
        end
    end

    return MarkedPopulationProblem(
        initial_individuals = initial_individuals,
        tspan = tspan,
        birth_rate = br_fn,
        birth_hazard = bh_obj,
        offspring_mark = offspring_mark,
        intrinsic_hazard = ih_obj,
        crowding_rate = cr_obj,
        crowding_integral = ci_obj,
        mate_selector = mate_selector,
        actions = actions,
        environment = environment,
        census_fn = census_fn,
        noise = noise,
        coupling_guarantee = coupling_guarantee,
        clock_structure = clock_structure,
        hazard_knots_fn = hazard_knots_fn,
        require_mate = rules.is_biparental,
    )
end

# ---------------------------------------------------------------------------
# Pedigree Diagnostics & Clonal Newick Export (ADR-010 Phase 2)
# ---------------------------------------------------------------------------

mutable struct _PedigreeNode{ID}
    id::ID
    parent1::Union{Nothing, ID}
    parent2::Union{Nothing, ID}
    birth_time::Float64
    death_time::Float64
    alive::Bool
    birth_authoritative::Bool
    initially_dead::Bool
    birth_ts::_ExactTS
    death_ts::_ExactTS
    death_dd_authoritative::Bool
end

# Reconstruct the complete node table (initial founders + extant + extinct ancestors & culled individuals)
# from sol.initial_founders, sol.individuals, sol.pedigree, sol.lifecycle, sol.events, and sol.lifecycle_dd
# (F23-F25, W24-W25, X14, X21-X22, Y13-Y15).
function _reconstruct_pedigree_nodes(sol::MarkedPopulationSolution{ID, M, C}) where {ID, M, C}
    t0 = _canon_time(sol.tspan[1])
    nodes = Dict{ID, _PedigreeNode{ID}}()

    @inline function _mk_node(id::ID, p1, p2, bt::Float64, dt::Float64, alive::Bool,
                              bauth::Bool, idead::Bool)
        btc = _canon_time(bt)
        dtc = isfinite(dt) ? _canon_time(dt) : Inf
        return _PedigreeNode{ID}(id, p1, p2, btc, dtc, alive, bauth, idead,
                                 _ExactTS(btc), _ExactTS(dtc), false)
    end

    # 1. Seed with initial founders
    for r in sol.initial_founders
        nodes[r.id] = _mk_node(r.id, r.parent1, r.parent2, r.birth_time, Inf, false, true, !r.alive)
    end

    # 2. Merge extant individuals at t_end
    for r in sol.individuals
        idead = haskey(nodes, r.id) ? nodes[r.id].initially_dead : false
        nodes[r.id] = _mk_node(r.id, r.parent1, r.parent2, r.birth_time, Inf, r.alive, true, idead && !r.alive)
    end

    # 3. Merge all birth edges from sol.pedigree
    if sol.pedigree !== nothing
        for e in sol.pedigree
            if !haskey(nodes, e.child_id)
                nodes[e.child_id] = _mk_node(e.child_id, e.parent1_id, e.parent2_id, e.birth_time, Inf, false, true, false)
            elseif !nodes[e.child_id].birth_authoritative
                nd = nodes[e.child_id]
                nd.parent1 = e.parent1_id
                nd.parent2 = e.parent2_id
                nd.birth_time = _canon_time(e.birth_time)
                nd.birth_ts = _ExactTS(nd.birth_time)
                nd.birth_authoritative = true
            end
        end
    end

    # 4. Merge persistent lifecycle records
    if sol.lifecycle !== nothing
        for (lkind, sid, p1, p2, ltime) in sol.lifecycle
            if lkind === :introduction
                if !haskey(nodes, sid)
                    nodes[sid] = _mk_node(sid, p1, p2, ltime, Inf, false, true, false)
                else
                    nd = nodes[sid]
                    if !nd.birth_authoritative
                        nd.birth_time = _canon_time(ltime)
                        nd.birth_ts = _ExactTS(nd.birth_time)
                        nd.parent1 = p1
                        nd.parent2 = p2
                        nd.birth_authoritative = true
                    end
                end
            elseif lkind === :removal
                if haskey(nodes, sid)
                    nd = nodes[sid]
                    nd.alive = false
                    if ltime < nd.death_time
                        nd.death_time = _canon_time(ltime)
                        nd.death_ts = _ExactTS(nd.death_time)
                    end
                else
                    nodes[sid] = _mk_node(sid, p1, p2, t0, ltime, false, false, false)
                end
            end
        end
    end

    # 5. Merge birth, introduction, death, and cull events from sol.events
    if sol.events !== nothing
        for ev in sol.events
            sid = ev.subject_id
            sid === nothing && continue
            if ev.kind === :birth || ev.kind === :introduction
                if !haskey(nodes, sid)
                    nodes[sid] = _mk_node(sid, ev.parent1_id, ev.parent2_id, ev.time, Inf, false, true, false)
                else
                    nd = nodes[sid]
                    if !nd.birth_authoritative
                        nd.birth_time = _canon_time(ev.time)
                        nd.birth_ts = _ExactTS(nd.birth_time)
                        nd.parent1 = ev.parent1_id
                        nd.parent2 = ev.parent2_id
                        nd.birth_authoritative = true
                    end
                end
            elseif ev.kind === :death_intrinsic || ev.kind === :death_crowding || ev.kind === :cull
                if haskey(nodes, sid)
                    nd = nodes[sid]
                    nd.alive = false
                    if ev.time < nd.death_time
                        nd.death_time = _canon_time(ev.time)
                        nd.death_ts = _ExactTS(nd.death_time)
                    end
                else
                    nodes[sid] = _mk_node(sid, ev.parent1_id, ev.parent2_id, t0, ev.time, false, false, false)
                end
            end
        end
    end

    # 6. Y13 / Y14: Authoritative epoch-origin-preserving compensated timestamps override rounded Float64 records!
    if sol.lifecycle_dd !== nothing
        for (lkind, sid, ts_exact) in sol.lifecycle_dd
            haskey(nodes, sid) || continue
            nd = nodes[sid]
            if lkind === :birth || lkind === :introduction
                nd.birth_ts = ts_exact
            elseif lkind === :removal
                nd.alive = false
                if !nd.death_dd_authoritative || _ts_lt(ts_exact, nd.death_ts)
                    nd.death_ts = ts_exact
                    nd.death_dd_authoritative = true
                end
            end
        end
    end

    # Kahn topological sort over the pedigree DAG with complete cycle, dangling-parent,
    # parent-cardinality, and parent-chronology validation (F26, V27, W24, W25).
    raw = collect(values(nodes))
    sort!(raw; by = nd -> (nd.birth_time, nd.id))
    n = length(raw)
    n == 0 && return raw

    id_to_raw = Dict{ID, Int}(nd.id => i for (i, nd) in enumerate(raw))
    indeg = zeros(Int, n)
    out_edges = [Int[] for _ in 1:n]
    for (i, nd) in enumerate(raw)
        if nd.parent1 === nothing && nd.parent2 !== nothing
            throw(ArgumentError("Pedigree individual $(nd.id) has parent2=$(nd.parent2) without parent1."))
        end
        p1i = 0
        if nd.parent1 !== nothing
            p1i = get(id_to_raw, nd.parent1, 0)
            if p1i == 0
                if sol.pedigree === nothing && sol.events === nothing
                    throw(ArgumentError("Pedigree references missing parent ID $(nd.parent1) for individual $(nd.id) (pass `save_pedigree = true` or `save_events = true` to retain extinct ancestors absent from `initial_founders`, including extinct introduced founders)."))
                end
                throw(ArgumentError("Pedigree references missing parent ID $(nd.parent1) for individual $(nd.id)."))
            end
            p1_nd = raw[p1i]
            if nd.birth_time < p1_nd.birth_time
                throw(ArgumentError("Pedigree chronology violation: individual $(nd.id) born at $(nd.birth_time) before parent $(p1_nd.id) born at $(p1_nd.birth_time)."))
            end
            if isfinite(p1_nd.death_time) && nd.birth_time > p1_nd.death_time
                throw(ArgumentError("Pedigree chronology violation: individual $(nd.id) born at $(nd.birth_time) after parent $(p1_nd.id) died at $(p1_nd.death_time)."))
            end
            push!(out_edges[p1i], i)
            indeg[i] += 1
        end
        if nd.parent2 !== nothing
            p2i = get(id_to_raw, nd.parent2, 0)
            p2i > 0 || throw(ArgumentError("Pedigree references missing parent ID $(nd.parent2) for individual $(nd.id)."))
            p2_nd = raw[p2i]
            if nd.birth_time < p2_nd.birth_time
                throw(ArgumentError("Pedigree chronology violation: individual $(nd.id) born at $(nd.birth_time) before parent $(p2_nd.id) born at $(p2_nd.birth_time)."))
            end
            if isfinite(p2_nd.death_time) && nd.birth_time > p2_nd.death_time
                throw(ArgumentError("Pedigree chronology violation: individual $(nd.id) born at $(nd.birth_time) after parent $(p2_nd.id) died at $(p2_nd.death_time)."))
            end
            if p2i != p1i
                push!(out_edges[p2i], i)
                indeg[i] += 1
            end
        end
    end

    ready = BinaryMinHeap{Tuple{Float64, ID, Int}}()
    for i in 1:n
        if indeg[i] == 0
            push!(ready, (raw[i].birth_time, raw[i].id, i))
        end
    end
    ordered = Vector{_PedigreeNode{ID}}(undef, 0)
    sizehint!(ordered, n)
    while !isempty(ready)
        _, _, u = pop!(ready)
        push!(ordered, raw[u])
        for v in out_edges[u]
            indeg[v] -= 1
            if indeg[v] == 0
                push!(ready, (raw[v].birth_time, raw[v].id, v))
            end
        end
    end
    length(ordered) == n ||
        throw(ArgumentError("Pedigree contains a directed cycle and is not a valid DAG."))
    return ordered
end

"""
    offspring_counts(sol::MarkedPopulationSolution{ID}) -> Dict{ID, Int}

Return a dictionary mapping every individual ID reconstructed from `sol` (initial founders,
extant `sol.individuals`, `sol.pedigree`, and `sol.events`) to its realized parental-edge
offspring count (counting both `parent1` and `parent2` gametic contributions, including
`+2` for selfing `parent1 == parent2`, so `sum(values(counts)) == n_clonal_births + 2 * n_biparental_births`).
"""
function offspring_counts(sol::MarkedPopulationSolution{ID, M, C})::Dict{ID, Int} where {ID, M, C}
    nodes = _reconstruct_pedigree_nodes(sol)
    counts = Dict{ID, Int}(nd.id => 0 for nd in nodes)
    for nd in nodes
        if nd.parent1 !== nothing && haskey(counts, nd.parent1)
            counts[nd.parent1] += 1
        end
        if nd.parent2 !== nothing && haskey(counts, nd.parent2)
            counts[nd.parent2] += 1
        end
    end
    return counts
end

"""
    pedigree_summary(sol::MarkedPopulationSolution) -> NamedTuple

Compute structural pedigree summary statistics across both clonal trees and biparental
pedigree DAGs (reconstructed from `sol.initial_founders`, `sol.individuals`, `sol.pedigree`,
and `sol.events`): `n_total`, `n_founders`, `n_alive`, `n_extinct`, `n_clonal_births`,
`n_biparental_births`, `is_biparental`, `max_depth`, and `mean_offspring`.
"""
function pedigree_summary(sol::MarkedPopulationSolution{ID, M, C}) where {ID, M, C}
    nodes = _reconstruct_pedigree_nodes(sol)
    n_tot = length(nodes)
    n_tot == 0 && return (
        n_total = 0, n_founders = 0, n_alive = 0, n_extinct = 0,
        n_clonal_births = 0, n_biparental_births = 0, is_biparental = sol.has_biparental,
        max_depth = 0, mean_offspring = 0.0,
    )
    n_founders = 0
    n_alive = 0
    n_clonal = 0
    n_bip = 0
    id_to_idx = Dict{ID, Int}()
    for (i, nd) in enumerate(nodes)
        id_to_idx[nd.id] = i
        nd.alive && (n_alive += 1)
        if nd.parent1 === nothing && nd.parent2 === nothing
            n_founders += 1
        elseif nd.parent2 === nothing
            n_clonal += 1
        else
            n_bip += 1
        end
    end
    # Exact DAG generation depth in verified topological order (F26)
    depth = zeros(Int, n_tot)
    max_d = 0
    for (i, nd) in enumerate(nodes)
        d = 0
        if nd.parent1 !== nothing
            p1i = get(id_to_idx, nd.parent1, 0)
            p1i > 0 && (d = max(d, depth[p1i] + 1))
        end
        if nd.parent2 !== nothing
            p2i = get(id_to_idx, nd.parent2, 0)
            p2i > 0 && (d = max(d, depth[p2i] + 1))
        end
        depth[i] = d
        d > max_d && (max_d = d)
    end
    oc = offspring_counts(sol)
    mean_off = sum(values(oc)) / n_tot
    return (
        n_total = n_tot,
        n_founders = n_founders,
        n_alive = n_alive,
        n_extinct = n_tot - n_alive,
        n_clonal_births = n_clonal,
        n_biparental_births = n_bip,
        is_biparental = sol.has_biparental || (n_bip > 0),
        max_depth = max_d,
        mean_offspring = mean_off,
    )
end

# Iterative O(N) explicit-stack emitter for complete clonal subtrees using exact _ExactTS differences (Y14)
function _write_newick_host_ts!(io::IO, u0::Int, t_parent0::_ExactTS, start_k0::Int,
                                children::Vector{Vector{Int}},
                                birth_ts::Vector{_ExactTS},
                                tip_ts::Vector{_ExactTS},
                                prefix::String,
                                digits::Union{Nothing, Int})
    # Frame codes: 0 = enter(u, t_parent, start_k), 1 = ",", 2 = "):bl", 3 = leaf(u, bl), 4 = "("
    stack = Tuple{Int, Int, Int, _ExactTS, Float64}[(0, u0, start_k0, t_parent0, 0.0)]
    while !isempty(stack)
        code, u, k0, ts_val, bl = pop!(stack)
        if code == 4
            print(io, "(")
        elseif code == 1
            print(io, ",")
        elseif code == 2
            print(io, "):")
            _write_newick_bl!(io, max(0.0, bl), digits)
        elseif code == 3
            print(io, _escape_newick_label("$(prefix)$(u)"), ":")
            _write_newick_bl!(io, max(0.0, bl), digits)
        else
            cs = children[u]
            n_c = length(cs)
            if k0 > n_c
                print(io, _escape_newick_label("$(prefix)$(u)"), ":")
                _write_newick_bl!(io, _ts_diff_f64(tip_ts[u], ts_val), digits)
                continue
            end
            n_rem = n_c - k0 + 1
            split_ts = Vector{_ExactTS}(undef, n_rem)
            t_cur = ts_val
            for j in 1:n_rem
                t_cur = _ts_max(t_cur, birth_ts[cs[k0 + j - 1]])
                split_ts[j] = t_cur
            end
            for j in 1:n_rem
                t_prev = j == 1 ? ts_val : split_ts[j - 1]
                push!(stack, (2, 0, 0, ts_val, _ts_diff_f64(split_ts[j], t_prev)))
            end
            push!(stack, (3, u, 0, ts_val, _ts_diff_f64(tip_ts[u], split_ts[n_rem])))
            for j in n_rem:-1:1
                push!(stack, (1, 0, 0, ts_val, 0.0))
                push!(stack, (0, cs[k0 + j - 1], 1, split_ts[j], 0.0))
                push!(stack, (4, 0, 0, ts_val, 0.0))
            end
        end
    end
end

# Iterative O(N) explicit-stack emitter for extant-only clonal subtrees using exact _ExactTS differences (F28, Y14).
function _emit_extant_clonal_subtree!(io::IO, u0::Int, t_parent0::_ExactTS,
                                      children::Vector{Vector{Int}},
                                      birth_ts::Vector{_ExactTS},
                                      is_extant::BitVector,
                                      has_extant::BitVector,
                                      t_hor_ts::_ExactTS,
                                      prefix::String,
                                      digits::Union{Nothing, Int})
    stack = Tuple{Int, Int, _ExactTS, Float64}[(0, u0, t_parent0, 0.0)]
    while !isempty(stack)
        code, u, ts_val, bl = pop!(stack)
        if code == 4
            print(io, "(")
        elseif code == 1
            print(io, ",")
        elseif code == 2
            print(io, "):")
            _write_newick_bl!(io, max(0.0, bl), digits)
        elseif code == 3
            print(io, _escape_newick_label("$(prefix)$(u)"), ":")
            _write_newick_bl!(io, max(0.0, bl), digits)
        else
            t_parent = ts_val
            surv = Int[c for c in children[u] if has_extant[c]]
            while !is_extant[u] && length(surv) == 1
                u = surv[1]
                surv = Int[c for c in children[u] if has_extant[c]]
            end
            if isempty(surv)
                print(io, _escape_newick_label("$(prefix)$(u)"), ":")
                _write_newick_bl!(io, _ts_diff_f64(t_hor_ts, t_parent), digits)
                continue
            end
            n_s = length(surv)
            if is_extant[u]
                split_ts = Vector{_ExactTS}(undef, n_s)
                t_cur = t_parent
                for k in 1:n_s
                    t_cur = _ts_max(t_cur, birth_ts[surv[k]])
                    split_ts[k] = t_cur
                end
                for k in 1:n_s
                    t_prev = k == 1 ? t_parent : split_ts[k - 1]
                    push!(stack, (2, 0, t_parent, _ts_diff_f64(split_ts[k], t_prev)))
                end
                push!(stack, (3, u, t_parent, _ts_diff_f64(t_hor_ts, split_ts[n_s])))
                for k in n_s:-1:1
                    push!(stack, (1, 0, t_parent, 0.0))
                    push!(stack, (0, surv[k], split_ts[k], 0.0))
                    push!(stack, (4, 0, t_parent, 0.0))
                end
            else
                split_ts = Vector{_ExactTS}(undef, n_s - 1)
                t_cur = t_parent
                for k in 1:(n_s - 1)
                    t_cur = _ts_max(t_cur, birth_ts[surv[k]])
                    split_ts[k] = t_cur
                end
                for k in 1:(n_s - 1)
                    t_prev = k == 1 ? t_parent : split_ts[k - 1]
                    push!(stack, (2, 0, t_parent, _ts_diff_f64(split_ts[k], t_prev)))
                end
                push!(stack, (0, surv[n_s], split_ts[n_s - 1], 0.0))
                for k in (n_s - 1):-1:1
                    push!(stack, (1, 0, t_parent, 0.0))
                    push!(stack, (0, surv[k], split_ts[k], 0.0))
                    push!(stack, (4, 0, t_parent, 0.0))
                end
            end
        end
    end
end

"""
    to_newick(sol::MarkedPopulationSolution; t_end = nothing, prefix = "ind_",
              digits = nothing, extant_only = false) -> String

Export a clonal [`MarkedPopulationSolution`](@ref) pedigree as a dated Newick string.

Pass `save_pedigree = true` (which records persistent introduction/removal lifecycle times
and compensated epoch-local coordinates even when `save_events = false`) or `save_events = true`
to `solve(...)` to support death/cull tip times and historical `t_end < sol.t_reached` queries.

- Defaults to the exact completed simulation coordinate (`sol.t_reached_dd`), rejecting queries
  past `sol.t_reached_dd` or at an incomplete `MaxIters` simultaneous batch.
- When `extant_only = false` (default), includes every reconstructed individual born on
  or before `t_horizon`; requires `save_pedigree = true` or `save_events = true` whenever
  any individual died or was culled so extinct lineages and removal dates are never omitted
  or fabricated.
- When `extant_only = true`, prunes extinct lineages and collapses unary extinct internal
  ancestors, yielding a dated ultrametric phylogeny over extant individuals at `t_horizon`
  (requires `save_pedigree = true` or `save_events = true` whenever a surviving individual's
  ancestry includes an extinct individual absent from `initial_founders`, including an
  extinct introduced founder). Tip labels (`<prefix><idx>`) are numbered by reconstructed
  topological node index, so enabling history recording can renumber surviving tips when
  additional extinct individuals are reconstructed.
- Throws `ArgumentError` on biparental pedigrees (`parent2 !== nothing`), missing authoritative
  origins or unknown initial death dates, unrecorded or uncertified removals on complete export,
  missing extinct ancestors, queries beyond `sol.t_reached_dd`, or historical queries
  when neither `save_pedigree` nor `save_events` was enabled.
"""
function to_newick(sol::MarkedPopulationSolution{ID, M, C};
                   t_end::Union{Nothing, Real} = nothing,
                   prefix::String = "ind_",
                   digits::Union{Nothing, Int} = nothing,
                   extant_only::Bool = false)::String where {ID, M, C}
    # Y15: Default to exact compensated sol.t_reached_dd so truncated solves at shifted origins preserve completed births
    hor_ts = if t_end === nothing
        sol.t_reached_dd
    else
        tf = _canon_time(Float64(t_end))
        isfinite(tf) || throw(ArgumentError("`to_newick` requires finite `t_end`; got $t_end."))
        _ExactTS(tf)
    end
    cmp_hor = _ts_cmp(hor_ts, sol.t_reached_dd)
    if cmp_hor > 0
        throw(ArgumentError("Cannot export phylogeny at t_end = $(t_end) beyond completed simulation time t_reached = $(sol.t_reached) (retcode = $(sol.retcode))."))
    end
    if cmp_hor == 0 && !sol.t_reached_complete
        throw(ArgumentError("Cannot export phylogeny at t_end = $(something(t_end, sol.t_reached)): simulation horizon completion at t = $(sol.t_reached) (retcode = $(sol.retcode)) is not certified (a simultaneous batch may have been interrupted or the completed simulation horizon was not retained)."))
    end
    if cmp_hor < 0 && sol.events === nothing && sol.lifecycle === nothing
        throw(ArgumentError("Historical `to_newick(..., t_end = $t_end)` for t_end < t_reached = $(sol.t_reached) requires `save_pedigree = true` or `save_events = true` so individual introduction and removal times are recorded."))
    end
    # A08 / B06 / C07: Reject complete export when removals occurred or cannot be ruled out without saved history
    if !extant_only && sol.has_unrecorded_removals && sol.events === nothing && sol.lifecycle === nothing
        throw(ArgumentError("Cannot export complete dated phylogeny: removals occurred or cannot be ruled out because neither `save_pedigree = true` nor `save_events = true` was retained; pass `save_pedigree = true` or `save_events = true`, or use `extant_only = true`."))
    end
    # Z09: Guard biparental history even when biparental offspring died without save_pedigree/save_events
    if sol.has_biparental
        throw(ArgumentError("`to_newick(::MarkedPopulationSolution)` requires a clonal tree (all `parent2 === nothing`); biparental pedigrees form a DAG rather than a tree. Use `pedigree_summary(sol)` or `offspring_counts(sol)` instead."))
    end
    ordered = _reconstruct_pedigree_nodes(sol)
    isempty(ordered) && return "();"
    for nd in ordered
        if nd.parent2 !== nothing
            throw(ArgumentError("`to_newick(::MarkedPopulationSolution)` requires a clonal tree (all `parent2 === nothing`); biparental pedigrees form a DAG rather than a tree. Use `pedigree_summary(sol)` or `offspring_counts(sol)` instead."))
        end
        if !nd.birth_authoritative
            throw(ArgumentError("Cannot export dated phylogeny: individual $(nd.id) has a removal record without an authoritative founder, birth, or introduction time."))
        end
        if nd.initially_dead && !_ts_isfinite(nd.death_ts)
            throw(ArgumentError("Cannot export dated phylogeny: initially dead individual $(nd.id) (alive = false at t0 = $(sol.tspan[1])) has no recorded death time."))
        end
        if !extant_only && !nd.alive && !_ts_isfinite(nd.death_ts)
            throw(ArgumentError("Cannot export complete dated phylogeny: extinct individual $(nd.id) has no recorded removal time; pass `save_pedigree = true` or `save_events = true`, or use `extant_only = true`."))
        end
    end

    n = length(ordered)
    id_to_idx = Dict{ID, Int}()
    birth_ts = Vector{_ExactTS}(undef, n)
    tip_ts = Vector{_ExactTS}(undef, n)
    is_extant = falses(n)
    included = falses(n)
    for (i, nd) in enumerate(ordered)
        id_to_idx[nd.id] = i
        birth_ts[i] = nd.birth_ts
        inc_i = _ts_le(nd.birth_ts, hor_ts)
        included[i] = inc_i
        if _ts_isfinite(nd.death_ts)
            tip_ts[i] = _ts_min(nd.death_ts, hor_ts)
            is_extant[i] = inc_i && _ts_gt(nd.death_ts, hor_ts)
        else
            tip_ts[i] = hor_ts
            is_extant[i] = nd.alive && inc_i
        end
    end

    children = [Int[] for _ in 1:n]
    roots = Int[]
    for (i, nd) in enumerate(ordered)
        included[i] || continue
        p = nd.parent1 === nothing ? 0 : get(id_to_idx, nd.parent1, 0)
        if p == 0 || !included[p]
            push!(roots, i)
        else
            push!(children[p], i)
        end
    end
    isempty(roots) && return "();"
    for i in 1:n
        sort!(children[i]; lt = (a, b) -> begin
            c = _ts_cmp(birth_ts[a], birth_ts[b])
            c != 0 ? (c < 0) : (ordered[a].id < ordered[b].id)
        end)
    end

    if !extant_only
        io = IOBuffer()
        if length(roots) == 1
            r = roots[1]
            t_r = birth_ts[r]
            rcs = children[r]
            if isempty(rcs)
                print(io, "(", _escape_newick_label("$(prefix)$(r)"), ":")
                _write_newick_bl!(io, _ts_diff_f64(tip_ts[r], t_r), digits)
                print(io, ");")
            else
                c0 = rcs[1]
                tc0 = _ts_max(t_r, birth_ts[c0])
                print(io, "(")
                _write_newick_host_ts!(io, c0, tc0, 1, children, birth_ts, tip_ts, prefix, digits)
                print(io, ",")
                _write_newick_host_ts!(io, r, tc0, 2, children, birth_ts, tip_ts, prefix, digits)
                print(io, ");")
            end
        else
            t_root = birth_ts[roots[1]]
            for k in 2:length(roots)
                t_root = _ts_min(t_root, birth_ts[roots[k]])
            end
            print(io, "(")
            for (k, r) in enumerate(roots)
                k > 1 && print(io, ",")
                _write_newick_host_ts!(io, r, t_root, 1, children, birth_ts, tip_ts, prefix, digits)
            end
            print(io, ");")
        end
        return String(take!(io))
    end

    has_extant = copy(is_extant)
    for i in n:-1:1
        included[i] || continue
        if has_extant[i]
            p = ordered[i].parent1 === nothing ? 0 : get(id_to_idx, ordered[i].parent1, 0)
            if p > 0 && included[p]
                has_extant[p] = true
            end
        end
    end
    surv_roots = Int[r for r in roots if has_extant[r]]
    isempty(surv_roots) && return "();"

    io = IOBuffer()
    if length(surv_roots) == 1
        r = surv_roots[1]
        surv = Int[c for c in children[r] if has_extant[c]]
        while !is_extant[r] && length(surv) == 1
            r = surv[1]
            surv = Int[c for c in children[r] if has_extant[c]]
        end
        if isempty(surv)
            print(io, "(", _escape_newick_label("$(prefix)$(r)"), ":")
            _write_newick_bl!(io, _ts_diff_f64(hor_ts, birth_ts[r]), digits)
            print(io, ");")
        else
            t_mrca = _ts_max(birth_ts[r], birth_ts[surv[1]])
            if is_extant[r]
                print(io, "(")
                _emit_extant_clonal_subtree!(io, surv[1], t_mrca, children, birth_ts, is_extant, has_extant, hor_ts, prefix, digits)
                print(io, ",")
                t_cur = t_mrca
                rem_s = surv[2:end]
                split_ts = Vector{_ExactTS}(undef, length(rem_s))
                for (k, c) in enumerate(rem_s)
                    tc = _ts_max(t_cur, birth_ts[c])
                    split_ts[k] = tc
                    print(io, "(")
                    _emit_extant_clonal_subtree!(io, c, tc, children, birth_ts, is_extant, has_extant, hor_ts, prefix, digits)
                    print(io, ",")
                    t_cur = tc
                end
                print(io, _escape_newick_label("$(prefix)$(r)"), ":")
                _write_newick_bl!(io, _ts_diff_f64(hor_ts, t_cur), digits)
                for k in length(rem_s):-1:1
                    t_prev = k == 1 ? t_mrca : split_ts[k - 1]
                    print(io, "):")
                    _write_newick_bl!(io, _ts_diff_f64(split_ts[k], t_prev), digits)
                end
                print(io, ");")
            else
                n_s = length(surv)
                print(io, "(")
                _emit_extant_clonal_subtree!(io, surv[1], t_mrca, children, birth_ts, is_extant, has_extant, hor_ts, prefix, digits)
                print(io, ",")
                t_cur = t_mrca
                split_ts = Vector{_ExactTS}(undef, max(0, n_s - 2))
                for k in 2:(n_s - 1)
                    c = surv[k]
                    tc = _ts_max(t_cur, birth_ts[c])
                    split_ts[k - 1] = tc
                    print(io, "(")
                    _emit_extant_clonal_subtree!(io, c, tc, children, birth_ts, is_extant, has_extant, hor_ts, prefix, digits)
                    print(io, ",")
                    t_cur = tc
                end
                _emit_extant_clonal_subtree!(io, surv[n_s], t_cur, children, birth_ts, is_extant, has_extant, hor_ts, prefix, digits)
                for k in (n_s - 2):-1:1
                    t_prev = k == 1 ? t_mrca : split_ts[k - 1]
                    print(io, "):")
                    _write_newick_bl!(io, _ts_diff_f64(split_ts[k], t_prev), digits)
                end
                print(io, ");")
            end
        end
    else
        t_root = birth_ts[surv_roots[1]]
        for k in 2:length(surv_roots)
            t_root = _ts_min(t_root, birth_ts[surv_roots[k]])
        end
        print(io, "(")
        for (k, r) in enumerate(surv_roots)
            k > 1 && print(io, ",")
            _emit_extant_clonal_subtree!(io, r, t_root, children, birth_ts, is_extant, has_extant, hor_ts, prefix, digits)
        end
        print(io, ");")
    end
    return String(take!(io))
end
