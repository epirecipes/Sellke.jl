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
  crowding hazard is a shared scalar rate `c(N, t, env)`. Supports `O(log N)`
  [`MarkedHeapSolver`](@ref) as well as [`MarkedScanSolver`](@ref).
- [`GeneralClock`](@ref): arbitrary state-dependent birth/crowding/mate rates.
  Solved by the reference [`MarkedScanSolver`](@ref).
"""
abstract type AbstractMarkedClockStructure end

"""
    SeparableClock()

Clock trait certifying separable birth, intrinsic-death, and shared scalar crowding
rates between scheduled actions, enabling `O(log N)` [`MarkedHeapSolver`](@ref).
"""
struct SeparableClock <: AbstractMarkedClockStructure end

"""
    GeneralClock()

Clock trait for arbitrary state-dependent rates; uses the transparent `O(N)`
[`MarkedScanSolver`](@ref) reference engine.
"""
struct GeneralClock <: AbstractMarkedClockStructure end

"""
    AbstractMarkedSolver

Abstract supertype for marked-population event solvers in `Sellke.Experimental`.
"""
abstract type AbstractMarkedSolver end

"""
    MarkedScanSolver(; max_events = 10_000_000, tie_tol = 0.0)

Transparent `O(N)` linear-scan reference solver for [`MarkedPopulationProblem`](@ref).
Supports both [`SeparableClock`](@ref) and [`GeneralClock`](@ref) and serves as the
event-by-event testing oracle for [`MarkedHeapSolver`](@ref).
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

Accelerated `O(log N)` min-heap solver with versioned lazy invalidation and scalar
shared crowding clock `C(t)` for [`SeparableClock`](@ref) problems (ADR-009 / SK-02).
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
    target_ef = _ef(target)
    _ef_lt(H_ef, target_ef) && return (false, _ef_to_f64(H_ef))
    # W02: Add t0 + target/rate directly in _EF (never overflows intermediate dt on [-1e308, 1e308])
    # and certify leftmost IEEE Float64 crossing where rate*(t - t0) >= target (never zero-exposure).
    dt_ef = _ef_div(target_ef, r_ef)
    t_cand = clamp(_canon_time(_ef_to_f64(_ef_add(_ef(t0c), dt_ef))), t0c, t1c)
    while t_cand < t1c && _ef_lt(_ef_mul(r_ef, _ef_sub(_ef(t_cand), _ef(t0c))), target_ef)
        t_cand = nextfloat(t_cand)
    end
    while t_cand > t0c && _ef_ge(_ef_mul(r_ef, _ef_sub(_ef(prevfloat(t_cand)), _ef(t0c))), target_ef)
        t_cand = prevfloat(t_cand)
    end
    return (true, _canon_time(t_cand))
end

# Compensated double-double helpers (106-bit relative elapsed clock for W06-W10)
@inline function _dd_twosum(a::Float64, b::Float64)::Tuple{Float64, Float64}
    s = a + b
    bb = s - a
    err = (a - (s - bb)) + (b - bb)
    return (s, err)
end

@inline function _dd_add(a_hi::Float64, a_lo::Float64, b_hi::Float64, b_lo::Float64)::Tuple{Float64, Float64}
    s, e = _dd_twosum(a_hi, b_hi)
    e += a_lo + b_lo
    return _dd_twosum(s, e)
end

@inline function _dd_sub(a_hi::Float64, a_lo::Float64, b_hi::Float64, b_lo::Float64)::Tuple{Float64, Float64}
    return _dd_add(a_hi, a_lo, -b_hi, -b_lo)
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

# Relative-offset exact inversion on compensated [τa, τb] for ConstantHazard (W02, W06, W07, W09)
@inline function _invert_hazard_rel_dd(h::ConstantHazard, mark, t0::Float64,
                                       τa_hi::Float64, τa_lo::Float64,
                                       τb_hi::Float64, τb_lo::Float64,
                                       target::Float64, env)::Tuple{Bool, Float64, Float64}
    _validate_hazard_target(target)
    target <= 0.0 && return (true, τa_hi, τa_lo)
    d_hi, d_lo = _dd_sub(τb_hi, τb_lo, τa_hi, τa_lo)
    (d_hi < 0.0 || (d_hi == 0.0 && d_lo <= 0.0) || h.rate == 0.0) && return (false, 0.0, 0.0)
    L_ef = _ef_add(_ef(d_hi), _ef(d_lo))
    r_ef = _ef(h.rate)
    H_ef = _ef_mul(r_ef, L_ef)
    isinf(target) && return (false, _ef_to_f64(H_ef), 0.0)
    target_ef = _ef(target)
    _ef_lt(H_ef, target_ef) && return (false, _ef_to_f64(H_ef), 0.0)
    dt = _ef_to_f64(_ef_div(target_ef, r_ef))
    h_hi, h_lo = _dd_add(τa_hi, τa_lo, dt, 0.0)
    if _dd_gt(h_hi, h_lo, τb_hi, τb_lo)
        return (true, τb_hi, τb_lo)
    elseif _dd_lt(h_hi, h_lo, τa_hi, τa_lo)
        return (true, τa_hi, τa_lo)
    end
    return (true, h_hi, h_lo)
end

@inline function _hazard_integral_rel_dd(h::ConstantHazard, mark, t0::Float64,
                                         τa_hi::Float64, τa_lo::Float64,
                                         τb_hi::Float64, τb_lo::Float64, env)::Float64
    d_hi, d_lo = _dd_sub(τb_hi, τb_lo, τa_hi, τa_lo)
    (d_hi < 0.0 || (d_hi == 0.0 && d_lo <= 0.0) || h.rate == 0.0) && return 0.0
    return _ef_to_f64(_ef_mul(_ef(h.rate), _ef_add(_ef(d_hi), _ef(d_lo))))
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
    function PiecewiseLinearOptimum(knots::AbstractVector{<:Real},
                                    values::AbstractVector{<:Real};
                                    left_slope::Real = 0.0,
                                    right_slope::Real = 0.0,
                                    exact_slopes::Union{Nothing, AbstractVector} = nothing)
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
        return new(ks, vs, sl, ls, rs, esl)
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
    # W03: Use _EF for endpoint value so t0 = -1e308, stop = 1e308, speed = 0.1 does not overflow,
    # and preserve exact slope sp_f so initial = 1e16, speed = 1.0, stop = 1.0 does not lose the ramp.
    val_end = _ef_to_f64(_ef_add(_ef(init_f), _ef_mul(_ef(sp_f), _ef_sub(_ef(st_f), _ef(t0_f)))))
    isfinite(val_end) || throw(ArgumentError("ramp_hold_optimum endpoint value overflows Float64."))
    return PiecewiseLinearOptimum([t0_f, st_f], [init_f, val_end];
                                  left_slope = 0.0, right_slope = 0.0,
                                  exact_slopes = Union{Nothing, Float64}[sp_f])
end

# Exact overflow/underflow-safe segment (value, slope) in extended-exponent _EF,
# evaluating from the nearer endpoint to eliminate large-span interpolation cancellation (W03, W04).
@inline function _optimum_segment_value_slope_ef(opt::PiecewiseLinearOptimum, t::Float64)::Tuple{_EF, _EF}
    tc = _canon_time(t)
    ks = opt.knots
    vs = opt.values
    if tc < ks[1]
        v_ef = _ef(opt.left_slope)
        θ_ef = _ef_add(_ef(vs[1]), _ef_mul(v_ef, _ef_sub(_ef(tc), _ef(ks[1]))))
        return (θ_ef, v_ef)
    elseif tc >= ks[end]
        v_ef = _ef(opt.right_slope)
        θ_ef = _ef_add(_ef(vs[end]), _ef_mul(v_ef, _ef_sub(_ef(tc), _ef(ks[end]))))
        return (θ_ef, v_ef)
    end
    idx = clamp(searchsortedlast(ks, tc), 1, length(ks) - 1)
    es = opt.exact_slopes[idx]
    if es !== nothing
        v_ef = _ef(es)
        θ_ef = _ef_add(_ef(vs[idx]), _ef_mul(v_ef, _ef_sub(_ef(tc), _ef(ks[idx]))))
        return (θ_ef, v_ef)
    end
    v_ef = _ef_div(_ef_sub(_ef(vs[idx + 1]), _ef(vs[idx])),
                   _ef_sub(_ef(ks[idx + 1]), _ef(ks[idx])))
    d_left = _ef_sub(_ef(tc), _ef(ks[idx]))
    d_right = _ef_sub(_ef(ks[idx + 1]), _ef(tc))
    θ_ef = if _ef_lt(d_right, d_left)
        _ef_sub(_ef(vs[idx + 1]), _ef_mul(v_ef, d_right))
    else
        _ef_add(_ef(vs[idx]), _ef_mul(v_ef, d_left))
    end
    return (θ_ef, v_ef)
end

# 256-bit BigFloat segment (x = z - θ(t), v = slope) for exact cancellation-free & stationary certification (W01, W03, W05)
function _optimum_segment_xv_bf(opt::PiecewiseLinearOptimum, t_bf::BigFloat, z_bf::BigFloat)::Tuple{BigFloat, BigFloat}
    ks = opt.knots
    vs = opt.values
    k1 = BigFloat(ks[1])
    kn = BigFloat(ks[end])
    if t_bf < k1
        v_bf = BigFloat(opt.left_slope)
        x_bf = (z_bf - BigFloat(vs[1])) - v_bf * (t_bf - k1)
        return (x_bf, v_bf)
    elseif t_bf >= kn
        v_bf = BigFloat(opt.right_slope)
        x_bf = (z_bf - BigFloat(vs[end])) - v_bf * (t_bf - kn)
        return (x_bf, v_bf)
    end
    idx = 1
    lo_i, hi_i = 1, length(ks)
    while lo_i + 1 < hi_i
        mid_i = (lo_i + hi_i) >>> 1
        if BigFloat(ks[mid_i]) <= t_bf
            lo_i = mid_i
        else
            hi_i = mid_i
        end
    end
    idx = clamp(lo_i, 1, length(ks) - 1)
    es = opt.exact_slopes[idx]
    if es !== nothing
        v_bf = BigFloat(es)
        x_bf = (z_bf - BigFloat(vs[idx])) - v_bf * (t_bf - BigFloat(ks[idx]))
        return (x_bf, v_bf)
    end
    ka = BigFloat(ks[idx]); kb = BigFloat(ks[idx + 1])
    va = BigFloat(vs[idx]); vb = BigFloat(vs[idx + 1])
    v_bf = (vb - va) / (kb - ka)
    x_bf = if (kb - t_bf) < (t_bf - ka)
        (z_bf - vb) + v_bf * (kb - t_bf)
    else
        (z_bf - va) - v_bf * (t_bf - ka)
    end
    return (x_bf, v_bf)
end

@inline function _quad_ramp_seg_integral_bf(u_bf::BigFloat, x_bf::BigFloat, v_bf::BigFloat,
                                            a_bf::BigFloat, w_bf::BigFloat)::BigFloat
    u_bf <= 0 && return BigFloat(0)
    vu = v_bf * u_bf
    xm = x_bf - vu / 2
    return a_bf * u_bf + (u_bf * (12 * xm * xm + vu * vu)) / (24 * w_bf)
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

Exact intrinsic death hazard for the continuous-time clonal quantitative-genetics
process (Section 5.2 & 8.3):
`d_i(t) = (b - r) + (z_i - θ(t))^2 / (2w)` with `b >= max(r, 0)` and `w > 0`, where
`θ(t)` is a [`PiecewiseLinearOptimum`](@ref) (or read from `env` if `optimum === nothing`).
Uses the exact exponent-scaled completed-square segment integral and depressed-cubic +
safeguarded Newton–bisection inversion.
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

@inline function hazard_knots(h::QuadraticRampHazard, env)
    _, _, _, opt = _resolve_quad_params(h, env)
    return opt.knots
end

# Coalesce redundant collinear interior knots so hazard_integral & invert_hazard are invariant
# under redundant knot insertion (W03-W05).
function _active_opt_breaks(opt::PiecewiseLinearOptimum, t0::Float64, t1::Float64)::Vector{Float64}
    t0c, t1c = _canon_time(t0), _canon_time(t1)
    ks = opt.knots
    breaks = Float64[]
    cur = t0c
    _, prev_v = _optimum_segment_value_slope_ef(opt, cur)
    @inbounds for k in ks
        if k > cur && k < t1c
            _, next_v = _optimum_segment_value_slope_ef(opt, k)
            if _ef_cmp(next_v, prev_v) != 0
                push!(breaks, k)
                prev_v = next_v
            end
            cur = k
        end
    end
    return breaks
end

# 256-bit BigFloat cumulative integral over arbitrary [ta_bf, tb_bf] (eliminates W03/W05/W06 cancellation)
function _quad_ramp_interval_bf(opt::PiecewiseLinearOptimum, z_bf::BigFloat,
                                a_bf::BigFloat, w_bf::BigFloat,
                                ta_bf::BigFloat, tb_bf::BigFloat)::BigFloat
    tb_bf <= ta_bf && return BigFloat(0)
    acc = BigFloat(0)
    cur = ta_bf
    for k in opt.knots
        k_bf = BigFloat(k)
        if k_bf > cur && k_bf < tb_bf
            x_bf, v_bf = _optimum_segment_xv_bf(opt, cur, z_bf)
            acc += _quad_ramp_seg_integral_bf(k_bf - cur, x_bf, v_bf, a_bf, w_bf)
            cur = k_bf
        end
    end
    x_bf, v_bf = _optimum_segment_xv_bf(opt, cur, z_bf)
    acc += _quad_ramp_seg_integral_bf(tb_bf - cur, x_bf, v_bf, a_bf, w_bf)
    return acc
end

# Heuristic trigger for 256-bit BigFloat path when Float64 coordinate cancellation could occur (W03, W05, W06)
@inline function _needs_quad_bf(opt::PiecewiseLinearOptimum, z::Float64, t0::Float64, t1::Float64, n_breaks::Int)::Bool
    n_breaks > 0 && return true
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
    z = Float64(h.trait_of(mark))
    isfinite(z) || throw(DomainError(z, "QuadraticRampHazard requires finite trait value z; got $z."))
    breaks = _active_opt_breaks(opt, t0c, t1c)
    if _needs_quad_bf(opt, z, t0c, t1c, length(breaks))
        return setprecision(BigFloat, 256) do
            Float64(_quad_ramp_interval_bf(opt, BigFloat(z), BigFloat(bf) - BigFloat(rf), BigFloat(wf),
                                           BigFloat(t0c), BigFloat(t1c)))
        end
    end
    a_ef = _ef_sub(_ef(bf), _ef(rf))
    w_ef = _ef(wf)
    z_ef = _ef(z)
    θc_ef, vc_ef = _optimum_segment_value_slope_ef(opt, t0c)
    L_ef = _ef_sub(_ef(t1c), _ef(t0c))
    return _ef_to_f64(_quad_ramp_seg_integral_ef(L_ef, _ef_sub(z_ef, θc_ef), vc_ef, a_ef, w_ef))
end

# Exact 256-bit BigFloat absolute-time inversion over [t0c, t1c] (handles W01, W02, W03, W05 uniformly)
function _invert_quad_ramp_abs_bf(opt::PiecewiseLinearOptimum, z::Float64, bf::Float64, rf::Float64, wf::Float64,
                                  t0c::Float64, t1c::Float64, target::Float64)::Tuple{Bool, Float64}
    return setprecision(BigFloat, 256) do
        z_bf = BigFloat(z)
        a_bf = BigFloat(bf) - BigFloat(rf)
        w_bf = BigFloat(wf)
        target_bf = BigFloat(target)
        t0_bf = BigFloat(t0c)
        t1_bf = BigFloat(t1c)
        H_tot = _quad_ramp_interval_bf(opt, z_bf, a_bf, w_bf, t0_bf, t1_bf)
        if H_tot < target_bf
            return (false, Float64(H_tot))
        end
        lo_k = _f64_to_ordered_u64(t0c)
        hi_k = _f64_to_ordered_u64(t1c)
        while lo_k + UInt64(1) < hi_k
            mid_k = lo_k + ((hi_k - lo_k) >> 1)
            mid = _ordered_u64_to_f64(mid_k)
            Hm = _quad_ramp_interval_bf(opt, z_bf, a_bf, w_bf, t0_bf, BigFloat(mid))
            if Hm >= target_bf
                hi_k = mid_k
            else
                lo_k = mid_k
            end
        end
        return (true, clamp(_ordered_u64_to_f64(hi_k), t0c, t1c))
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
    z = Float64(h.trait_of(mark))
    isfinite(z) || throw(DomainError(z, "QuadraticRampHazard requires finite trait value z; got $z."))
    if isinf(target)
        return (false, hazard_integral(h, mark, t0c, t1c, env))
    end
    breaks = _active_opt_breaks(opt, t0c, t1c)
    if _needs_quad_bf(opt, z, t0c, t1c, length(breaks))
        return _invert_quad_ramp_abs_bf(opt, z, bf, rf, wf, t0c, t1c, target)
    end
    a_ef = _ef_sub(_ef(bf), _ef(rf))
    w_ef = _ef(wf)
    z_ef = _ef(z)
    target_ef = _ef(target)
    θc_ef, vc_ef = _optimum_segment_value_slope_ef(opt, t0c)
    L_last = t1c - t0c
    x_ef = _ef_sub(z_ef, θc_ef)
    H_last_ef = _quad_ramp_seg_integral_ef(_ef(L_last), x_ef, vc_ef, a_ef, w_ef)
    # Escalate near boundary to 256-bit BigFloat so exact endpoints never miss or misclassify (W05)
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
    t_cand = clamp(_canon_time(t0c + val), t0c, t1c)
    # W02: Ensure t0c + val did not round back to zero-exposure t0c
    if t_cand == t0c && val > 0.0
        return _invert_quad_ramp_abs_bf(opt, z, bf, rf, wf, t0c, t1c, target)
    end
    return (true, t_cand)
end

# Genuinely relative compensated-clock integration & inversion for QuadraticRampHazard (W06)
function _hazard_integral_rel_dd(h::QuadraticRampHazard, mark, t0::Float64,
                                 τa_hi::Float64, τa_lo::Float64,
                                 τb_hi::Float64, τb_lo::Float64, env)::Float64
    d_hi, d_lo = _dd_sub(τb_hi, τb_lo, τa_hi, τa_lo)
    (d_hi < 0.0 || (d_hi == 0.0 && d_lo <= 0.0)) && return 0.0
    # Fast path when absolute t0 + τ preserves full resolution
    ta = _canon_time(t0 + τa_hi)
    tb = _canon_time(t0 + τb_hi)
    if abs(t0) <= 1e4 * max(d_hi, 1e-300) && τa_lo == 0.0 && τb_lo == 0.0 && tb > ta
        return hazard_integral(h, mark, ta, tb, env)
    end
    bf, rf, wf, opt = _resolve_quad_params(h, env)
    z = Float64(h.trait_of(mark))
    isfinite(z) || throw(DomainError(z, "QuadraticRampHazard requires finite trait value z; got $z."))
    return setprecision(BigFloat, 256) do
        t0_bf = BigFloat(_canon_time(t0))
        ta_bf = t0_bf + BigFloat(τa_hi) + BigFloat(τa_lo)
        tb_bf = t0_bf + BigFloat(τb_hi) + BigFloat(τb_lo)
        Float64(_quad_ramp_interval_bf(opt, BigFloat(z), BigFloat(bf) - BigFloat(rf), BigFloat(wf), ta_bf, tb_bf))
    end
end

function _invert_hazard_rel_dd(h::QuadraticRampHazard, mark, t0::Float64,
                               τa_hi::Float64, τa_lo::Float64,
                               τb_hi::Float64, τb_lo::Float64,
                               target::Float64, env)::Tuple{Bool, Float64, Float64}
    _validate_hazard_target(target)
    target <= 0.0 && return (true, τa_hi, τa_lo)
    d_hi, d_lo = _dd_sub(τb_hi, τb_lo, τa_hi, τa_lo)
    (d_hi < 0.0 || (d_hi == 0.0 && d_lo <= 0.0)) && return (false, 0.0, 0.0)
    ta = _canon_time(t0 + τa_hi)
    tb = _canon_time(t0 + τb_hi)
    if abs(t0) <= 1e4 * max(d_hi, 1e-300) && τa_lo == 0.0 && τb_lo == 0.0 && tb > ta
        hit, val = invert_hazard(h, mark, ta, tb, target, env)
        hit || return (false, val, 0.0)
        r_hi, r_lo = _dd_sub(val, 0.0, _canon_time(t0), 0.0)
        if _dd_lt(r_hi, r_lo, τa_hi, τa_lo)
            return (true, τa_hi, τa_lo)
        elseif _dd_gt(r_hi, r_lo, τb_hi, τb_lo)
            return (true, τb_hi, τb_lo)
        end
        return (true, r_hi, r_lo)
    end
    bf, rf, wf, opt = _resolve_quad_params(h, env)
    z = Float64(h.trait_of(mark))
    isfinite(z) || throw(DomainError(z, "QuadraticRampHazard requires finite trait value z; got $z."))
    return setprecision(BigFloat, 256) do
        t0_bf = BigFloat(_canon_time(t0))
        ta_bf = t0_bf + BigFloat(τa_hi) + BigFloat(τa_lo)
        tb_bf = t0_bf + BigFloat(τb_hi) + BigFloat(τb_lo)
        z_bf = BigFloat(z)
        a_bf = BigFloat(bf) - BigFloat(rf)
        w_bf = BigFloat(wf)
        H_tot = _quad_ramp_interval_bf(opt, z_bf, a_bf, w_bf, ta_bf, tb_bf)
        if isinf(target) || H_tot < BigFloat(target)
            return (false, Float64(H_tot), 0.0)
        end
        target_bf = BigFloat(target)
        # Bisect directly on relative offset u ∈ [0, tb_bf - ta_bf] in 256-bit BigFloat (zero t0=1e16 loss!)
        lo_u = BigFloat(0)
        hi_u = tb_bf - ta_bf
        for _ in 1:110
            mid_u = (lo_u + hi_u) / 2
            if _quad_ramp_interval_bf(opt, z_bf, a_bf, w_bf, ta_bf, ta_bf + mid_u) >= target_bf
                hi_u = mid_u
            else
                lo_u = mid_u
            end
        end
        τ_hit_bf = (BigFloat(τa_hi) + BigFloat(τa_lo)) + hi_u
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

# Exact leftmost-crossing generalized inverse T = inf{t ∈ [t0, t1] : H(t0, t) >= target}
# via ordered-UInt64 IEEE-754 bit-bisection (guaranteed exact leftmost Float64 in <= 64 steps, V06, V07).
function invert_hazard(h, mark, t0::Float64, t1::Float64, target::Float64, env)::Tuple{Bool, Float64}
    _validate_hazard_interval(t0, t1)
    _validate_hazard_target(target)
    t0c, t1c = _canon_time(t0), _canon_time(t1)
    target <= 0.0 && return (true, t0c)
    t1c <= t0c && return (false, 0.0)
    H_tot = hazard_integral(h, mark, t0c, t1c, env)
    if isinf(target) || H_tot < target
        return (false, H_tot)
    end
    lo_k = _f64_to_ordered_u64(t0c)
    hi_k = _f64_to_ordered_u64(t1c)
    while lo_k + UInt64(1) < hi_k
        mid_k = lo_k + ((hi_k - lo_k) >> 1)
        mid = _ordered_u64_to_f64(mid_k)
        H_mid = hazard_integral(h, mark, t0c, mid, env)
        if H_mid >= target
            hi_k = mid_k
        else
            lo_k = mid_k
        end
    end
    return (true, clamp(_ordered_u64_to_f64(hi_k), t0c, t1c))
end

# Relative-offset fallback for arbitrary user callables
@inline function _hazard_integral_rel_dd(h, mark, t0::Float64,
                                         τa_hi::Float64, τa_lo::Float64,
                                         τb_hi::Float64, τb_lo::Float64, env)::Float64
    _dd_le(τb_hi, τb_lo, τa_hi, τa_lo) && return 0.0
    ta = _canon_time((t0 + τa_hi) + τa_lo)
    tb = _canon_time((t0 + τb_hi) + τb_lo)
    return hazard_integral(h, mark, ta, tb, env)
end

@inline function _invert_hazard_rel_dd(h, mark, t0::Float64,
                                       τa_hi::Float64, τa_lo::Float64,
                                       τb_hi::Float64, τb_lo::Float64,
                                       target::Float64, env)::Tuple{Bool, Float64, Float64}
    _validate_hazard_target(target)
    target <= 0.0 && return (true, τa_hi, τa_lo)
    _dd_le(τb_hi, τb_lo, τa_hi, τa_lo) && return (false, 0.0, 0.0)
    ta = _canon_time((t0 + τa_hi) + τa_lo)
    tb = _canon_time((t0 + τb_hi) + τb_lo)
    hit, val = invert_hazard(h, mark, ta, tb, target, env)
    hit || return (false, val, 0.0)
    r_hi, r_lo = _dd_sub(val, 0.0, _canon_time(t0), 0.0)
    if _dd_lt(r_hi, r_lo, τa_hi, τa_lo)
        return (true, τa_hi, τa_lo)
    elseif _dd_gt(r_hi, r_lo, τb_hi, τb_lo)
        return (true, τb_hi, τb_lo)
    end
    return (true, r_hi, r_lo)
end

# ---------------------------------------------------------------------------
# Integrated Birth-Hazard & Crowding-Integral Helpers (V08)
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
    t1 <= t0 && return 0.0
    val = Float64(bh(rec, state, t0, t1))
    if val < 0.0
        val >= -1e-12 && return 0.0
        throw(DomainError(val, "birth_hazard returned negative integral $val on [$t0, $t1]."))
    end
    isfinite(val) || throw(DomainError(val, "birth_hazard returned non-finite integral $val on [$t0, $t1]."))
    return val
end

"""
    invert_birth_hazard(bh, rec, state, t0, t1, target) -> Tuple{Bool, Float64}

Invert the integrated birth hazard `∫_{t0}^{t} b(rec, state, s) ds >= target` on `[t0, t1]`,
returning `(true, t_hit)` (exact leftmost crossing) or `(false, H_tot)`.
"""
@inline function invert_birth_hazard(bh::AbstractIntrinsicHazard, rec, state::MarkedPopulationState,
                                     t0::Float64, t1::Float64, target::Float64)::Tuple{Bool, Float64}
    return invert_hazard(bh, rec.mark, t0, t1, target, state.environment)
end
function invert_birth_hazard(bh, rec, state::MarkedPopulationState,
                             t0::Float64, t1::Float64, target::Float64)::Tuple{Bool, Float64}
    _validate_hazard_interval(t0, t1)
    _validate_hazard_target(target)
    target <= 0.0 && return (true, t0)
    t1 <= t0 && return (false, 0.0)
    H_tot = birth_hazard_integral(bh, rec, state, t0, t1)
    if isinf(target) || H_tot < target
        return (false, H_tot)
    end
    lo_k = _f64_to_ordered_u64(t0)
    hi_k = _f64_to_ordered_u64(t1)
    while lo_k + UInt64(1) < hi_k
        mid_k = lo_k + ((hi_k - lo_k) >> 1)
        mid = _ordered_u64_to_f64(mid_k)
        H_mid = birth_hazard_integral(bh, rec, state, t0, mid)
        if H_mid >= target
            hi_k = mid_k
        else
            lo_k = mid_k
        end
    end
    return (true, clamp(_ordered_u64_to_f64(hi_k), t0, t1))
end

@inline function _birth_hazard_integral_rel_dd(bh::AbstractIntrinsicHazard, rec, state::Union{Nothing, MarkedPopulationState},
                                               t0::Float64, τa_hi::Float64, τa_lo::Float64,
                                               τb_hi::Float64, τb_lo::Float64)::Float64
    return _hazard_integral_rel_dd(bh, rec.mark, t0, τa_hi, τa_lo, τb_hi, τb_lo, state === nothing ? nothing : state.environment)
end
@inline function _birth_hazard_integral_rel_dd(bh, rec, state::Union{Nothing, MarkedPopulationState},
                                               t0::Float64, τa_hi::Float64, τa_lo::Float64,
                                               τb_hi::Float64, τb_lo::Float64)::Float64
    _dd_le(τb_hi, τb_lo, τa_hi, τa_lo) && return 0.0
    return birth_hazard_integral(bh, rec, state, _canon_time((t0 + τa_hi) + τa_lo), _canon_time((t0 + τb_hi) + τb_lo))
end

@inline function _invert_birth_hazard_rel_dd(bh::AbstractIntrinsicHazard, rec, state::Union{Nothing, MarkedPopulationState},
                                             t0::Float64, τa_hi::Float64, τa_lo::Float64,
                                             τb_hi::Float64, τb_lo::Float64,
                                             target::Float64)::Tuple{Bool, Float64, Float64}
    return _invert_hazard_rel_dd(bh, rec.mark, t0, τa_hi, τa_lo, τb_hi, τb_lo, target, state === nothing ? nothing : state.environment)
end
@inline function _invert_birth_hazard_rel_dd(bh, rec, state::Union{Nothing, MarkedPopulationState},
                                             t0::Float64, τa_hi::Float64, τa_lo::Float64,
                                             τb_hi::Float64, τb_lo::Float64,
                                             target::Float64)::Tuple{Bool, Float64, Float64}
    _validate_hazard_target(target)
    target <= 0.0 && return (true, τa_hi, τa_lo)
    _dd_le(τb_hi, τb_lo, τa_hi, τa_lo) && return (false, 0.0, 0.0)
    hit, val = invert_birth_hazard(bh, rec, state, _canon_time((t0 + τa_hi) + τa_lo), _canon_time((t0 + τb_hi) + τb_lo), target)
    hit || return (false, val, 0.0)
    r_hi, r_lo = _dd_sub(val, 0.0, _canon_time(t0), 0.0)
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
    t1 <= t0 && return 0.0
    val = Float64(ci(state, t0, t1))
    if val < 0.0
        val >= -1e-12 && return 0.0
        throw(DomainError(val, "crowding_integral returned negative integral $val on [$t0, $t1]."))
    end
    isfinite(val) || throw(DomainError(val, "crowding_integral returned non-finite integral $val on [$t0, $t1]."))
    return val
end

"""
    invert_crowding_hazard(ci, state, t0, t1, target) -> Tuple{Bool, Float64}

Invert the integrated shared crowding hazard `∫_{t0}^{t} c(state, s) ds >= target` on
`[t0, t1]`, returning `(true, t_hit)` (exact leftmost crossing) or `(false, H_tot)`.
"""
@inline function invert_crowding_hazard(ci::AbstractIntrinsicHazard, state::MarkedPopulationState,
                                        t0::Float64, t1::Float64, target::Float64)::Tuple{Bool, Float64}
    return invert_hazard(ci, state.n_alive, t0, t1, target, state.environment)
end
function invert_crowding_hazard(ci, state::MarkedPopulationState,
                                t0::Float64, t1::Float64, target::Float64)::Tuple{Bool, Float64}
    _validate_hazard_interval(t0, t1)
    _validate_hazard_target(target)
    target <= 0.0 && return (true, t0)
    t1 <= t0 && return (false, 0.0)
    H_tot = crowding_hazard_integral(ci, state, t0, t1)
    if isinf(target) || H_tot < target
        return (false, H_tot)
    end
    lo_k = _f64_to_ordered_u64(t0)
    hi_k = _f64_to_ordered_u64(t1)
    while lo_k + UInt64(1) < hi_k
        mid_k = lo_k + ((hi_k - lo_k) >> 1)
        mid = _ordered_u64_to_f64(mid_k)
        H_mid = crowding_hazard_integral(ci, state, t0, mid)
        if H_mid >= target
            hi_k = mid_k
        else
            lo_k = mid_k
        end
    end
    return (true, clamp(_ordered_u64_to_f64(hi_k), t0, t1))
end

@inline function _crowding_hazard_integral_rel_dd(ci::AbstractIntrinsicHazard, state::Union{Nothing, MarkedPopulationState},
                                                  t0::Float64, τa_hi::Float64, τa_lo::Float64,
                                                  τb_hi::Float64, τb_lo::Float64)::Float64
    return _hazard_integral_rel_dd(ci, state === nothing ? 0 : state.n_alive, t0, τa_hi, τa_lo, τb_hi, τb_lo,
                                   state === nothing ? nothing : state.environment)
end
@inline function _crowding_hazard_integral_rel_dd(ci, state::Union{Nothing, MarkedPopulationState},
                                                  t0::Float64, τa_hi::Float64, τa_lo::Float64,
                                                  τb_hi::Float64, τb_lo::Float64)::Float64
    _dd_le(τb_hi, τb_lo, τa_hi, τa_lo) && return 0.0
    return crowding_hazard_integral(ci, state, _canon_time((t0 + τa_hi) + τa_lo), _canon_time((t0 + τb_hi) + τb_lo))
end

@inline function _invert_crowding_hazard_rel_dd(ci::AbstractIntrinsicHazard, state::Union{Nothing, MarkedPopulationState},
                                                t0::Float64, τa_hi::Float64, τa_lo::Float64,
                                                τb_hi::Float64, τb_lo::Float64,
                                                target::Float64)::Tuple{Bool, Float64, Float64}
    return _invert_hazard_rel_dd(ci, state === nothing ? 0 : state.n_alive, t0, τa_hi, τa_lo, τb_hi, τb_lo, target,
                                 state === nothing ? nothing : state.environment)
end
@inline function _invert_crowding_hazard_rel_dd(ci, state::Union{Nothing, MarkedPopulationState},
                                                t0::Float64, τa_hi::Float64, τa_lo::Float64,
                                                τb_hi::Float64, τb_lo::Float64,
                                                target::Float64)::Tuple{Bool, Float64, Float64}
    _validate_hazard_target(target)
    target <= 0.0 && return (true, τa_hi, τa_lo)
    _dd_le(τb_hi, τb_lo, τa_hi, τa_lo) && return (false, 0.0, 0.0)
    hit, val = invert_crowding_hazard(ci, state, _canon_time((t0 + τa_hi) + τa_lo), _canon_time((t0 + τb_hi) + τb_lo), target)
    hit || return (false, val, 0.0)
    r_hi, r_lo = _dd_sub(val, 0.0, _canon_time(t0), 0.0)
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
    if !(ID === LineageKey || (ID <: Integer && ID !== Bool))
        push!(reasons, "Unsupported IndividualRecord ID type `$ID`; requires LineageKey or non-Bool Integer.")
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
    for r in prob.initial_individuals
        if r.alive && r.birth_time > prob.tspan[1]
            push!(reasons, "Living founder $(r.id) has birth_time=$(r.birth_time) > tspan[1]=$(prob.tspan[1]).")
            break
        end
    end
    # W17: Validate QuadraticRampHazard across all three managed integrated-hazard channels unless t0 action initializes env
    has_t0_action = any(a -> a.time == prob.tspan[1], prob.actions)
    if !has_t0_action && prob.tspan[2] > prob.tspan[1]
        for (ch_name, ch_obj) in (("intrinsic_hazard", prob.intrinsic_hazard),
                                  ("birth_hazard", prob.birth_hazard),
                                  ("crowding_integral", prob.crowding_integral))
            if ch_obj isa QuadraticRampHazard
                try
                    _resolve_quad_params(ch_obj, prob.environment)
                catch e
                    push!(reasons, "Invalid QuadraticRampHazard in `$ch_name` at initial environment: $(sprint(showerror, e))")
                end
            end
        end
    end
    # W06: Reject absolute-time user integrated callables on spans where Float64 absolute time cannot resolve sub-span events
    if prob.tspan[2] > prob.tspan[1]
        span_t = prob.tspan[2] - prob.tspan[1]
        max_abs_t = max(abs(prob.tspan[1]), abs(prob.tspan[2]))
        if eps(max_abs_t) > 1e-6 * span_t
            for (ch_name, ch_obj) in (("intrinsic_hazard", prob.intrinsic_hazard),
                                      ("birth_hazard", prob.birth_hazard),
                                      ("crowding_integral", prob.crowding_integral))
                if ch_obj !== nothing && !(ch_obj isa AbstractIntrinsicHazard)
                    push!(reasons, "Custom absolute-time callable `$ch_name` cannot resolve sub-ULP event times on tspan=$(prob.tspan) (eps=$(eps(max_abs_t)) vs span=$span_t); use ConstantHazard/QuadraticRampHazard or shift tspan.")
                end
            end
        end
    end
    return SupportReport(isempty(reasons), reasons)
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
end

MarkedPopulationSolution{ID, M, C}(t, n, census, events, individuals, pedigree,
                                   retcode, first_ext, n_events, coupling_guarantee) where {ID, M, C} =
    MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
        isempty(t) ? (0.0, 0.0) : (t[1], t[end]),
        IndividualRecord{ID, M}[],
        isempty(t) ? 0.0 : t[end],
        nothing,
        true,
    )

MarkedPopulationSolution{ID, M, C}(t, n, census, events, individuals, pedigree,
                                   retcode, first_ext, n_events, coupling_guarantee,
                                   tspan, initial_founders) where {ID, M, C} =
    MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
        tspan, initial_founders, tspan[2], nothing, true,
    )

MarkedPopulationSolution{ID, M, C}(t, n, census, events, individuals, pedigree,
                                   retcode, first_ext, n_events, coupling_guarantee,
                                   tspan, initial_founders, t_reached, lifecycle) where {ID, M, C} =
    MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
        tspan, initial_founders, t_reached, lifecycle, true,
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
end

# Reconstruct the complete node table (initial founders + extant + extinct ancestors & culled individuals)
# from sol.initial_founders, sol.individuals, sol.pedigree, and sol.events (F23, F24, F25).
function _reconstruct_pedigree_nodes(sol::MarkedPopulationSolution{ID, M, C}) where {ID, M, C}
    t0 = sol.tspan[1]
    nodes = Dict{ID, _PedigreeNode{ID}}()

    # 1. Seed with initial founders (authoritative birth_time; alive updated from sol.individuals)
    for r in sol.initial_founders
        nodes[r.id] = _PedigreeNode{ID}(r.id, r.parent1, r.parent2, r.birth_time, Inf, false, true)
    end

    # 2. Merge extant individuals at t_end (authoritative alive = true and birth_time)
    for r in sol.individuals
        nodes[r.id] = _PedigreeNode{ID}(r.id, r.parent1, r.parent2, r.birth_time, Inf, r.alive, true)
    end

    # 3. Merge all birth edges from sol.pedigree (authoritative child birth_time; W24: never fabricate missing parents)
    if sol.pedigree !== nothing
        for e in sol.pedigree
            if !haskey(nodes, e.child_id)
                nodes[e.child_id] = _PedigreeNode{ID}(e.child_id, e.parent1_id, e.parent2_id, e.birth_time, Inf, false, true)
            elseif !nodes[e.child_id].birth_authoritative
                nd = nodes[e.child_id]
                nd.parent1 = e.parent1_id
                nd.parent2 = e.parent2_id
                nd.birth_time = e.birth_time
                nd.birth_authoritative = true
            end
        end
    end

    # 4. Merge persistent lifecycle records (recorded whenever save_pedigree = true, independent of save_events, V26)
    if sol.lifecycle !== nothing
        for (lkind, sid, p1, p2, ltime) in sol.lifecycle
            if lkind === :introduction
                if !haskey(nodes, sid)
                    nodes[sid] = _PedigreeNode{ID}(sid, p1, p2, ltime, Inf, false, true)
                else
                    nd = nodes[sid]
                    if !nd.birth_authoritative
                        nd.birth_time = ltime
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
                        nd.death_time = ltime
                    end
                else
                    nodes[sid] = _PedigreeNode{ID}(sid, p1, p2, t0, ltime, false, false)
                end
            end
        end
    end

    # 5. Merge birth, introduction, death, and cull events from sol.events (F23, F24; W24: no fabricated missing parents)
    if sol.events !== nothing
        for ev in sol.events
            sid = ev.subject_id
            sid === nothing && continue
            if ev.kind === :birth || ev.kind === :introduction
                if !haskey(nodes, sid)
                    nodes[sid] = _PedigreeNode{ID}(sid, ev.parent1_id, ev.parent2_id, ev.time, Inf, false, true)
                else
                    nd = nodes[sid]
                    if !nd.birth_authoritative
                        nd.birth_time = ev.time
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
                        nd.death_time = ev.time
                    end
                else
                    nodes[sid] = _PedigreeNode{ID}(sid, ev.parent1_id, ev.parent2_id, t0, ev.time, false, false)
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
            p1i > 0 || throw(ArgumentError("Pedigree references missing parent ID $(nd.parent1) for individual $(nd.id)."))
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
        n_clonal_births = 0, n_biparental_births = 0, is_biparental = false,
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
        is_biparental = n_bip > 0,
        max_depth = max_d,
        mean_offspring = mean_off,
    )
end

# Iterative O(N) explicit-stack emitter for extant-only clonal subtrees (zero recursion stack overflow, F28).
# Frame codes: 0 = enter subtree(u, t_parent), 1 = ",", 2 = "):bl", 3 = leaf(u, bl), 4 = "("
function _emit_extant_clonal_subtree!(io::IO, u0::Int, t_parent0::Float64,
                                      children::Vector{Vector{Int}},
                                      birth_time::Vector{Float64},
                                      is_extant::BitVector,
                                      has_extant::BitVector,
                                      t_horizon::Float64,
                                      prefix::String,
                                      digits::Union{Nothing, Int})
    stack = Tuple{Int, Int, Float64}[(0, u0, t_parent0)]
    while !isempty(stack)
        code, u, val = pop!(stack)
        if code == 4
            print(io, "(")
        elseif code == 1
            print(io, ",")
        elseif code == 2
            print(io, "):")
            _write_newick_bl!(io, max(0.0, val), digits)
        elseif code == 3
            print(io, _escape_newick_label("$(prefix)$(u)"), ":")
            _write_newick_bl!(io, max(0.0, val), digits)
        else
            # code == 0: enter subtree(u, t_parent = val)
            t_parent = val
            surv = Int[c for c in children[u] if has_extant[c]]
            while !is_extant[u] && length(surv) == 1
                u = surv[1]
                surv = Int[c for c in children[u] if has_extant[c]]
            end
            if isempty(surv)
                print(io, _escape_newick_label("$(prefix)$(u)"), ":")
                _write_newick_bl!(io, max(0.0, t_horizon - t_parent), digits)
                continue
            end
            n_s = length(surv)
            if is_extant[u]
                split_ts = Vector{Float64}(undef, n_s)
                t_cur = t_parent
                for k in 1:n_s
                    t_cur = max(t_cur, birth_time[surv[k]])
                    split_ts[k] = t_cur
                end
                # Push closing "):bl" tags outer-to-inner (LIFO -> emitted inner-to-outer)
                for k in 1:n_s
                    t_prev = k == 1 ? t_parent : split_ts[k - 1]
                    push!(stack, (2, 0, split_ts[k] - t_prev))
                end
                push!(stack, (3, u, t_horizon - split_ts[n_s]))
                for k in n_s:-1:1
                    push!(stack, (1, 0, 0.0))
                    push!(stack, (0, surv[k], split_ts[k]))
                    push!(stack, (4, 0, 0.0))
                end
            else
                # Extinct internal ancestor with n_s >= 2 surviving children
                split_ts = Vector{Float64}(undef, n_s - 1)
                t_cur = t_parent
                for k in 1:(n_s - 1)
                    t_cur = max(t_cur, birth_time[surv[k]])
                    split_ts[k] = t_cur
                end
                for k in 1:(n_s - 1)
                    t_prev = k == 1 ? t_parent : split_ts[k - 1]
                    push!(stack, (2, 0, split_ts[k] - t_prev))
                end
                push!(stack, (0, surv[n_s], split_ts[n_s - 1]))
                for k in (n_s - 1):-1:1
                    push!(stack, (1, 0, 0.0))
                    push!(stack, (0, surv[k], split_ts[k]))
                    push!(stack, (4, 0, 0.0))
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
even when `save_events = false`) or `save_events = true` to `solve(...)` to support exact
death/cull tip times and historical `t_end < sol.t_reached` queries.

- Defaults to `t_horizon = something(t_end, sol.t_reached)` (the actual completed simulation
  time, rejecting queries past `sol.t_reached` or at an incomplete `MaxIters` simultaneous batch).
- When `extant_only = false` (default), includes every reconstructed individual born on
  or before `t_horizon`.
- When `extant_only = true`, prunes extinct lineages and collapses unary extinct internal
  ancestors, yielding a dated ultrametric phylogeny over extant individuals at `t_horizon`.
- Throws `ArgumentError` on biparental pedigrees (`parent2 !== nothing`), queries beyond
  `sol.t_reached`, or historical `t_end < sol.t_reached` queries when neither `save_pedigree`
  nor `save_events` was enabled.
"""
function to_newick(sol::MarkedPopulationSolution{ID, M, C};
                   t_end::Union{Nothing, Real} = nothing,
                   prefix::String = "ind_",
                   digits::Union{Nothing, Int} = nothing,
                   extant_only::Bool = false)::String where {ID, M, C}
    t_horizon = _canon_time(t_end === nothing ? sol.t_reached : Float64(t_end))
    isfinite(t_horizon) || throw(ArgumentError("`to_newick` requires finite `t_end`; got $t_end."))
    # W26 / V37 / W27: Validate temporal bounds & historical completeness BEFORE returning on empty graph
    if t_horizon > sol.t_reached
        throw(ArgumentError("Cannot export phylogeny at t_end = $t_horizon beyond completed simulation time t_reached = $(sol.t_reached) (retcode = $(sol.retcode))."))
    end
    if t_horizon == sol.t_reached && !sol.t_reached_complete
        throw(ArgumentError("Cannot export phylogeny at t_end = $t_horizon: simulation stopped with $(sol.retcode) before completing simultaneous events at t = $(sol.t_reached)."))
    end
    if t_horizon < sol.t_reached && sol.events === nothing && sol.lifecycle === nothing
        throw(ArgumentError("Historical `to_newick(..., t_end = $t_horizon)` for t_end < t_reached = $(sol.t_reached) requires `save_pedigree = true` or `save_events = true` so individual introduction and removal times are recorded."))
    end
    ordered = _reconstruct_pedigree_nodes(sol)
    isempty(ordered) && return "();"
    for nd in ordered
        if nd.parent2 !== nothing
            throw(ArgumentError("`to_newick(::MarkedPopulationSolution)` requires a clonal tree (all `parent2 === nothing`); biparental pedigrees form a DAG rather than a tree. Use `pedigree_summary(sol)` or `offspring_counts(sol)` instead."))
        end
    end

    n = length(ordered)
    id_to_idx = Dict{ID, Int}()
    birth_time = Vector{Float64}(undef, n)
    tip_time = Vector{Float64}(undef, n)
    is_extant = falses(n)
    for (i, nd) in enumerate(ordered)
        id_to_idx[nd.id] = i
        birth_time[i] = nd.birth_time
        if isfinite(nd.death_time)
            tip_time[i] = min(nd.death_time, t_horizon)
            is_extant[i] = (nd.birth_time <= t_horizon) && (nd.death_time > t_horizon)
        else
            tip_time[i] = t_horizon
            is_extant[i] = nd.alive && (nd.birth_time <= t_horizon)
        end
    end

    included = Bool[birth_time[i] <= t_horizon for i in 1:n]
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
        sort!(children[i], by = ch -> (birth_time[ch], ordered[ch].id))
    end

    if !extant_only
        io = IOBuffer()
        if length(roots) == 1
            r = roots[1]
            t_r = birth_time[r]
            rcs = children[r]
            if isempty(rcs)
                print(io, "(", _escape_newick_label("$(prefix)$(r)"), ":")
                _write_newick_bl!(io, max(0.0, tip_time[r] - t_r), digits)
                print(io, ");")
            else
                c0 = rcs[1]
                tc0 = max(t_r, birth_time[c0])
                print(io, "(")
                _write_newick_host!(io, c0, tc0, 1, children, birth_time, tip_time, prefix, digits)
                print(io, ",")
                _write_newick_host!(io, r, tc0, 2, children, birth_time, tip_time, prefix, digits)
                print(io, ");")
            end
        else
            t_root = minimum(birth_time[r] for r in roots)
            print(io, "(")
            for (k, r) in enumerate(roots)
                k > 1 && print(io, ",")
                _write_newick_host!(io, r, t_root, 1, children, birth_time, tip_time, prefix, digits)
            end
            print(io, ");")
        end
        return String(take!(io))
    end

    # Extant-only ultrametric tree: reverse topological propagation of `has_extant` (F26)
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
            _write_newick_bl!(io, max(0.0, t_horizon - birth_time[r]), digits)
            print(io, ");")
        else
            t_mrca = max(birth_time[r], birth_time[surv[1]])
            if is_extant[r]
                print(io, "(")
                _emit_extant_clonal_subtree!(io, surv[1], t_mrca, children, birth_time, is_extant, has_extant, t_horizon, prefix, digits)
                print(io, ",")
                t_cur = t_mrca
                rem_s = surv[2:end]
                split_ts = Vector{Float64}(undef, length(rem_s))
                for (k, c) in enumerate(rem_s)
                    tc = max(t_cur, birth_time[c])
                    split_ts[k] = tc
                    print(io, "(")
                    _emit_extant_clonal_subtree!(io, c, tc, children, birth_time, is_extant, has_extant, t_horizon, prefix, digits)
                    print(io, ",")
                    t_cur = tc
                end
                print(io, _escape_newick_label("$(prefix)$(r)"), ":")
                _write_newick_bl!(io, max(0.0, t_horizon - t_cur), digits)
                for k in length(rem_s):-1:1
                    t_prev = k == 1 ? t_mrca : split_ts[k - 1]
                    print(io, "):")
                    _write_newick_bl!(io, max(0.0, split_ts[k] - t_prev), digits)
                end
                print(io, ");")
            else
                n_s = length(surv)
                print(io, "(")
                _emit_extant_clonal_subtree!(io, surv[1], t_mrca, children, birth_time, is_extant, has_extant, t_horizon, prefix, digits)
                print(io, ",")
                t_cur = t_mrca
                split_ts = Vector{Float64}(undef, max(0, n_s - 2))
                for k in 2:(n_s - 1)
                    c = surv[k]
                    tc = max(t_cur, birth_time[c])
                    split_ts[k - 1] = tc
                    print(io, "(")
                    _emit_extant_clonal_subtree!(io, c, tc, children, birth_time, is_extant, has_extant, t_horizon, prefix, digits)
                    print(io, ",")
                    t_cur = tc
                end
                _emit_extant_clonal_subtree!(io, surv[n_s], t_cur, children, birth_time, is_extant, has_extant, t_horizon, prefix, digits)
                for k in (n_s - 2):-1:1
                    t_prev = k == 1 ? t_mrca : split_ts[k - 1]
                    print(io, "):")
                    _write_newick_bl!(io, max(0.0, split_ts[k] - t_prev), digits)
                end
                print(io, ");")
            end
        end
    else
        t_root = minimum(birth_time[r] for r in surv_roots)
        print(io, "(")
        for (k, r) in enumerate(surv_roots)
            k > 1 && print(io, ",")
            _emit_extant_clonal_subtree!(io, r, t_root, children, birth_time, is_extant, has_extant, t_horizon, prefix, digits)
        end
        print(io, ");")
    end
    return String(take!(io))
end
