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

function IndividualRecord(id::ID, lineage::LineageKey, mark::M;
                          parent1::Union{Nothing, ID} = nothing,
                          parent2::Union{Nothing, ID} = nothing,
                          birth_time::Real = 0.0,
                          birth_count::Integer = 0,
                          alive::Bool = true,
                          lineage_path = nothing) where {ID, M}
    bt = Float64(birth_time)
    isfinite(bt) || throw(ArgumentError("IndividualRecord birth_time must be finite; got $bt."))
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
    bt = Float64(birth_time)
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
        tf = Float64(time)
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
# Integrated Intrinsic-Hazard & Crowding Primitives (SK-02)
# ---------------------------------------------------------------------------

"""
    AbstractIntrinsicHazard

Abstract supertype for integrated intrinsic death hazard specifications supporting
`hazard_integral(h, mark, t0, t1, env)`, `hazard_knots(h, env)`, and
`invert_hazard(h, mark, t0, t1, target, env)`.
"""
abstract type AbstractIntrinsicHazard end

"""
    ConstantHazard(rate::Real)

Constant non-negative intrinsic mortality hazard `h(t) = rate`.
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
    t1 <= t0 && return 0.0
    return h.rate * (t1 - t0)
end
@inline function invert_hazard(h::ConstantHazard, mark, t0::Float64, t1::Float64, target::Float64, env)::Tuple{Bool, Float64}
    target <= 0.0 && return (true, t0)
    (t1 <= t0 || h.rate == 0.0) && return (false, 0.0)
    H_seg = h.rate * (t1 - t0)
    H_seg < target && return (false, H_seg)
    return (true, min(t1, t0 + target / h.rate))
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
    function PiecewiseLinearOptimum(knots::AbstractVector{<:Real},
                                    values::AbstractVector{<:Real};
                                    left_slope::Real = 0.0,
                                    right_slope::Real = 0.0)
        ks = Float64.(collect(knots))
        vs = Float64.(collect(values))
        length(ks) >= 1 || throw(ArgumentError("PiecewiseLinearOptimum requires at least 1 knot."))
        length(ks) == length(vs) || throw(ArgumentError("knots and values must have equal length."))
        all(isfinite, ks) && all(isfinite, vs) || throw(ArgumentError("knots and values must be finite."))
        for i in 2:length(ks)
            ks[i] > ks[i - 1] || throw(ArgumentError("PiecewiseLinearOptimum knots must be strictly increasing."))
        end
        ls, rs = Float64(left_slope), Float64(right_slope)
        (isfinite(ls) && isfinite(rs)) || throw(ArgumentError("left_slope and right_slope must be finite."))
        sl = Vector{Float64}(undef, max(0, length(ks) - 1))
        @inbounds for i in 1:(length(ks) - 1)
            sl[i] = (vs[i + 1] - vs[i]) / (ks[i + 1] - ks[i])
        end
        return new(ks, vs, sl, ls, rs)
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
    t0_f = Float64(t0)
    st_f = Float64(stop)
    (isfinite(init_f) && isfinite(sp_f) && isfinite(t0_f)) ||
        throw(ArgumentError("ramp_hold_optimum requires finite initial, speed, and t0."))
    if !isfinite(st_f) || st_f <= t0_f
        return PiecewiseLinearOptimum([t0_f], [init_f]; left_slope = 0.0,
                                      right_slope = (st_f <= t0_f ? 0.0 : sp_f))
    end
    return PiecewiseLinearOptimum([t0_f, st_f], [init_f, init_f + sp_f * (st_f - t0_f)];
                                  left_slope = 0.0, right_slope = 0.0)
end

@inline function (opt::PiecewiseLinearOptimum)(t::Real)::Float64
    tf = Float64(t)
    ks = opt.knots
    vs = opt.values
    if tf <= ks[1]
        return vs[1] + opt.left_slope * (tf - ks[1])
    elseif tf >= ks[end]
        return vs[end] + opt.right_slope * (tf - ks[end])
    end
    idx = searchsortedlast(ks, tf)
    idx = clamp(idx, 1, length(ks) - 1)
    return vs[idx] + opt.slopes[idx] * (tf - ks[idx])
end

@inline function _optimum_segment_value_slope(opt::PiecewiseLinearOptimum, t::Float64)::Tuple{Float64, Float64}
    ks = opt.knots
    vs = opt.values
    if t < ks[1]
        return (vs[1] + opt.left_slope * (t - ks[1]), opt.left_slope)
    elseif t >= ks[end]
        return (vs[end] + opt.right_slope * (t - ks[end]), opt.right_slope)
    end
    idx = searchsortedlast(ks, t)
    idx = clamp(idx, 1, length(ks) - 1)
    sl = opt.slopes[idx]
    return (vs[idx] + sl * (t - ks[idx]), sl)
end

# Overflow/underflow-safe completed-square integral of (b - r) + (z - (θ0 + v*s))^2 / (2w) over [0, u]
# Uses frexp/ldexp exponent scaling so intermediate squaring never overflows or underflows (F01, F02).
@inline function _quad_ramp_seg_integral(u::Float64, x::Float64, v::Float64, bm_r::Float64, w::Float64)::Float64
    u <= 0.0 && return 0.0
    lin = bm_r * u
    vu = v * u
    xm = x - 0.5 * vu
    if xm == 0.0 && vu == 0.0
        return lin
    end
    s = max(abs(xm), abs(vu))
    if !isfinite(s)
        return Inf
    end
    _, es = frexp(s)
    xm_n = ldexp(xm, -es)
    vu_n = ldexp(vu, -es)
    num = xm_n * xm_n + (vu_n * vu_n) / 12.0
    mu, eu = frexp(u)
    mw, ew = frexp(w)
    # u * (xm^2 + vu^2/12) / (2w) = (mu * num / mw) * 2^(eu + 2*es - (ew + 1))
    q_term = ldexp((mu * num) / mw, eu + 2 * es - (ew + 1))
    return lin + q_term
end

# Overflow/underflow-safe instantaneous rate at offset u: (b - r) + (x - v*u)^2 / (2w) (F02)
@inline function _quad_ramp_seg_rate(u::Float64, x::Float64, v::Float64, bm_r::Float64, w::Float64)::Float64
    d = x - v * u
    d == 0.0 && return bm_r
    ad = abs(d)
    !isfinite(ad) && return Inf
    md, ed = frexp(ad)
    mw, ew = frexp(w)
    return bm_r + ldexp((md * md) / mw, 2 * ed - (ew + 1))
end

# Overflow-safe target / (bm_r + x^2 / (2w)) for constant-optimum segment v == 0
@inline function _div_target_const_quad_rate(target::Float64, x::Float64, bm_r::Float64, w::Float64)::Float64
    rate = _quad_ramp_seg_rate(0.0, x, 0.0, bm_r, w)
    if isfinite(rate)
        return rate <= 0.0 ? Inf : (target / rate)
    end
    # rate overflowed (x^2 / (2w) > floatmax), so bm_r is negligible relative to x^2 / (2w)
    mt, et = frexp(target)
    md, ed = frexp(abs(x))
    mw, ew = frexp(w)
    return ldexp((mt * mw) / (md * md), et + (ew + 1) - 2 * ed)
end

# Exact depressed-cubic initial guess + safeguarded target-relative Newton-bisection
# over [0, L] for _quad_ramp_seg_integral(u) == target (F01, F02).
function _invert_quad_ramp_seg(L::Float64, x::Float64, v::Float64,
                               bm_r::Float64, w::Float64, target::Float64)::Tuple{Bool, Float64}
    target <= 0.0 && return (true, 0.0)
    L <= 0.0 && return (false, 0.0)
    H_L = _quad_ramp_seg_integral(L, x, v, bm_r, w)
    if H_L < target
        return (false, H_L)
    elseif H_L == target
        return (true, L)
    end
    if v == 0.0
        u0 = _div_target_const_quad_rate(target, x, bm_r, w)
        !isfinite(u0) && return (false, 0.0)
        return (true, clamp(u0, 0.0, L))
    end

    lo = 0.0
    hi = L
    u = NaN
    # Use analytic Cardano cubic guess only when well-scaled and free of (y + x) / v cancellation
    if abs(v * L) > 1e-5 * max(abs(x), 1e-300) &&
       1e-80 < w < 1e80 && abs(x) < 1e80 && abs(v) < 1e80 && bm_r < 1e80 && target < 1e80
        c0 = 6.0 * w * bm_r
        y0 = -x
        q = y0 * (y0 * y0 + c0) + 6.0 * w * v * target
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
            u_c = (y + x) / v
            if isfinite(u_c) && lo < u_c < hi
                u = u_c
            end
        end
    end
    if !(isfinite(u) && lo < u < hi)
        # Local linear estimate u ≈ target / rate(0) handles tiny v and tiny w cleanly
        u_lin = _div_target_const_quad_rate(target, x, bm_r, w)
        if isfinite(u_lin) && lo < u_lin < hi
            u = u_lin
        else
            u = 0.5 * (lo + hi)
        end
    end

    # Safeguarded Newton + geometric/arithmetic bisection with target-relative & ULP stopping (F01)
    rtol_f = 1e-13 * target
    for iter in 1:80
        Hu = _quad_ramp_seg_integral(u, x, v, bm_r, w)
        if !isfinite(Hu)
            hi = u
        else
            fu = Hu - target
            abs(fu) <= rtol_f && return (true, clamp(u, 0.0, L))
            if fu < 0.0
                lo = u
            else
                hi = u
            end
        end
        (nextfloat(lo) >= hi || (hi - lo) <= 4.0 * eps(max(lo, hi))) && break

        u_new = NaN
        if isfinite(Hu) && (iter % 8 != 0)
            dfu = _quad_ramp_seg_rate(u, x, v, bm_r, w)
            if isfinite(dfu) && dfu > 0.0
                u_new = u - (Hu - target) / dfu
            end
        end
        if !(isfinite(u_new) && lo < u_new < hi)
            if lo == 0.0 && hi > 1e-100
                H_hi = _quad_ramp_seg_integral(hi, x, v, bm_r, w)
                if !isfinite(H_hi) || H_hi > 1e12 * target
                    u_new = max(nextfloat(0.0), sqrt(hi * max(nextfloat(0.0), floatmin(Float64))))
                    if !(lo < u_new < hi)
                        u_new = 0.5 * (lo + hi)
                    end
                else
                    u_new = 0.5 * (lo + hi)
                end
            elseif lo > 0.0 && hi / lo > 16.0
                u_new = sqrt(lo * hi)
            else
                u_new = 0.5 * (lo + hi)
            end
        end
        u = u_new
    end
    u_final = isfinite(u) ? clamp(u, lo, hi) : (0.5 * (lo + hi))
    return (true, clamp(u_final, 0.0, L))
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

function hazard_integral(h::QuadraticRampHazard, mark, t0::Float64, t1::Float64, env)::Float64
    t1 <= t0 && return 0.0
    bf, rf, wf, opt = _resolve_quad_params(h, env)
    bm_r = bf - rf
    z = Float64(h.trait_of(mark))
    isfinite(z) || throw(DomainError(z, "QuadraticRampHazard requires finite trait value z; got $z."))
    ks = opt.knots
    acc = 0.0
    cur = t0
    @inbounds for k in ks
        if k > cur && k < t1
            θc, vc = _optimum_segment_value_slope(opt, cur)
            acc += _quad_ramp_seg_integral(k - cur, z - θc, vc, bm_r, wf)
            cur = k
        end
    end
    θc, vc = _optimum_segment_value_slope(opt, cur)
    acc += _quad_ramp_seg_integral(t1 - cur, z - θc, vc, bm_r, wf)
    return acc
end

function invert_hazard(h::QuadraticRampHazard, mark, t0::Float64, t1::Float64,
                       target::Float64, env)::Tuple{Bool, Float64}
    target <= 0.0 && return (true, t0)
    t1 <= t0 && return (false, 0.0)
    bf, rf, wf, opt = _resolve_quad_params(h, env)
    bm_r = bf - rf
    z = Float64(h.trait_of(mark))
    isfinite(z) || throw(DomainError(z, "QuadraticRampHazard requires finite trait value z; got $z."))
    ks = opt.knots
    # Accumulate forward consistently with hazard_integral (fixes F03 repeated-subtraction drift)
    H_acc = 0.0
    cur = t0
    @inbounds for k in ks
        if k > cur && k < t1
            θc, vc = _optimum_segment_value_slope(opt, cur)
            L_seg = k - cur
            H_seg = _quad_ramp_seg_integral(L_seg, z - θc, vc, bm_r, wf)
            H_next = H_acc + H_seg
            if H_next >= target
                rem_seg = max(0.0, target - H_acc)
                hit, val = _invert_quad_ramp_seg(L_seg, z - θc, vc, bm_r, wf, rem_seg)
                return (true, hit ? min(k, cur + val) : k)
            end
            H_acc = H_next
            cur = k
        end
    end
    θc, vc = _optimum_segment_value_slope(opt, cur)
    L_last = t1 - cur
    H_last = _quad_ramp_seg_integral(L_last, z - θc, vc, bm_r, wf)
    H_tot = H_acc + H_last
    if H_tot < target
        return (false, H_tot)
    end
    rem_last = max(0.0, target - H_acc)
    hit, val = _invert_quad_ramp_seg(L_last, z - θc, vc, bm_r, wf, rem_last)
    return (true, hit ? min(t1, cur + val) : t1)
end

# Generic fallback for arbitrary user-supplied callable `intrinsic_hazard(mark, t0, t1, env)`
@inline hazard_knots(::Any, env) = ()

@inline function hazard_integral(h, mark, t0::Float64, t1::Float64, env)::Float64
    t1 <= t0 && return 0.0
    val = Float64(h(mark, t0, t1, env))
    if val < 0.0
        val >= -1e-12 && return 0.0
        throw(DomainError(val, "intrinsic_hazard returned negative integral $val on [$t0, $t1]."))
    end
    isfinite(val) || throw(DomainError(val, "intrinsic_hazard returned non-finite integral $val on [$t0, $t1]."))
    return val
end

# Exact leftmost-crossing generalized inverse T = inf{t ∈ [t0, t1] : H(t0, t) >= target} (F04).
function invert_hazard(h, mark, t0::Float64, t1::Float64, target::Float64, env)::Tuple{Bool, Float64}
    target <= 0.0 && return (true, t0)
    t1 <= t0 && return (false, 0.0)
    H_tot = hazard_integral(h, mark, t0, t1, env)
    if H_tot < target
        return (false, H_tot)
    end
    # Strictly maintain H(t0, lo) < target <= H(t0, hi) so flat plateaus return the leftmost crossing
    lo = t0
    hi = t1
    for _ in 1:80
        (nextfloat(lo) >= hi || (hi - lo) <= 4.0 * eps(max(abs(lo), abs(hi), 1e-300))) && break
        mid = lo + 0.5 * (hi - lo)
        (mid <= lo || mid >= hi) && break
        H_mid = hazard_integral(h, mark, t0, mid, env)
        if H_mid >= target
            hi = mid
        else
            lo = mid
        end
    end
    return (true, clamp(hi, t0, t1))
end

# Fast-path constant birth-rate callable used by @marked_rules so MarkedHeapSolver
# avoids materializing state.individuals while preserving exactness for custom closures (F07)
struct _ConstantBirthRate
    rate::Float64
    function _ConstantBirthRate(rate::Real)
        rf = Float64(rate)
        (isfinite(rf) && rf >= 0.0) || throw(ArgumentError("Birth rate must be finite and >= 0; got $rf."))
        return new(rf)
    end
end
@inline (br::_ConstantBirthRate)(rec, state, t)::Float64 = br.rate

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
    MarkedPopulationProblem(; initial_individuals, tspan, birth_rate, offspring_mark,
                            intrinsic_hazard = ConstantHazard(0.0),
                            crowding_rate = ZeroCrowdingRate(),
                            mate_selector = nothing,
                            actions = MarkedAction[],
                            environment = nothing,
                            census_fn = state -> state.n_alive,
                            noise = SellkeNoise(1, 1),
                            coupling_guarantee = :lineage_keyed,
                            clock_structure = SeparableClock(),
                            hazard_knots_fn = nothing)

Immutable problem specification for a continuous-time marked parent-linked population
process with integrated clocks (ADR-009 / SK-01 & SK-02).
"""
struct MarkedPopulationProblem{ID, M, BR, OM, IH, CR, MS, CF, E, NT <: AbstractSellkeNoise, CS <: AbstractMarkedClockStructure, KF}
    initial_individuals::Vector{IndividualRecord{ID, M}}
    tspan::Tuple{Float64, Float64}
    birth_rate::BR
    offspring_mark::OM
    intrinsic_hazard::IH
    crowding_rate::CR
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
                                 birth_rate,
                                 offspring_mark,
                                 intrinsic_hazard = ConstantHazard(0.0),
                                 crowding_rate = ZeroCrowdingRate(),
                                 mate_selector = nothing,
                                 actions::AbstractVector{<:MarkedAction} = MarkedAction[],
                                 environment = nothing,
                                 census_fn = state -> state.n_alive,
                                 noise::AbstractSellkeNoise = SellkeNoise(1, 1),
                                 coupling_guarantee::Symbol = :lineage_keyed,
                                 clock_structure::AbstractMarkedClockStructure = SeparableClock(),
                                 hazard_knots_fn = nothing,
                                 require_mate::Bool = false) where {ID, M}
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    (isfinite(t0) && isfinite(t1) && t1 >= t0) ||
        throw(ArgumentError("MarkedPopulationProblem requires finite tspan with t1 >= t0; got ($t0, $t1)."))
    coupling_guarantee in (:lineage_keyed, :shared_candidates, :common_time_change, :marginal_only) ||
        throw(ArgumentError("Unsupported coupling_guarantee `:$coupling_guarantee`."))
    if require_mate && mate_selector === nothing
        throw(ArgumentError("`require_mate = true` requires a non-nothing `mate_selector`."))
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
        founders, (t0, t1), birth_rate, offspring_mark, intrinsic_hazard,
        crowding_rate, mate_selector, acts, environment, census_fn, noise,
        coupling_guarantee, clock_structure, hazard_knots_fn, require_mate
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
    if !(ID === LineageKey || ID <: Integer)
        push!(reasons, "Unsupported IndividualRecord ID type `$ID`; requires LineageKey or Integer.")
    end
    # Certify ordinary keyed tapes (SellkeNoise & SplitSellkeNoise) initially (ADR-009 / Section 8.2)
    if !(prob.noise isa SellkeNoise || prob.noise isa SplitSellkeNoise)
        push!(reasons, "Noise tape $(typeof(prob.noise)) is not certified for MarkedPopulationProblem; use SellkeNoise or SplitSellkeNoise.")
    end
    if alg isa MarkedHeapSolver && !(prob.clock_structure isa SeparableClock)
        push!(reasons, "MarkedHeapSolver requires `clock_structure = SeparableClock()`; got $(typeof(prob.clock_structure)). Use MarkedScanSolver() for GeneralClock().")
    end
    if prob.tspan[2] < prob.tspan[1] || !isfinite(prob.tspan[1]) || !isfinite(prob.tspan[2])
        push!(reasons, "Invalid tspan $(prob.tspan); finite t0 <= t1 required.")
    end
    for r in prob.initial_individuals
        if r.alive && r.birth_time > prob.tspan[1]
            push!(reasons, "Living founder $(r.id) has birth_time=$(r.birth_time) > tspan[1]=$(prob.tspan[1]).")
            break
        end
    end
    # Check QuadraticRampHazard epoch validity at initial environment
    if prob.intrinsic_hazard isa QuadraticRampHazard
        try
            _resolve_quad_params(prob.intrinsic_hazard, prob.environment)
        catch e
            push!(reasons, "Invalid QuadraticRampHazard at initial environment: $(sprint(showerror, e))")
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
end

MarkedPopulationSolution{ID, M, C}(t, n, census, events, individuals, pedigree,
                                   retcode, first_ext, n_events, coupling_guarantee) where {ID, M, C} =
    MarkedPopulationSolution{ID, M, C}(
        t, n, census, events, individuals, pedigree, retcode, first_ext, n_events, coupling_guarantee,
        isempty(t) ? (0.0, 0.0) : (t[1], t[end]),
        IndividualRecord{ID, M}[],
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
                (length(lr.lhs) == 2 && length(lr.rhs) == 3 && length(lr.continuations) == 2 &&
                 length(lr.offspring[1].first) == 2) ||
                    throw(ArgumentError("Biparental birth rules must have exact form `$sp:p1 + $sp:p2 --> $sp:p1 + $sp:p2 + $sp:(p1, p2)`."))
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
                                 clock_structure::AbstractMarkedClockStructure = SeparableClock(),
                                 hazard_knots_fn = nothing) where {ID, M}
    if rules.is_biparental
        mate_selector !== nothing ||
            throw(ArgumentError("Biparental rule in MarkedRuleSet (`$(rules.species):p1 + $(rules.species):p2 --> $(rules.species):p1 + $(rules.species):p2 + $(rules.species):(p1, p2)`) requires a `mate_selector` callback."))
    elseif rules.birth_rule !== nothing && mate_selector !== nothing
        throw(ArgumentError("Clonal birth rule in MarkedRuleSet (`$(rules.species):p --> $(rules.species):p + $(rules.species):p`) cannot be combined with `mate_selector`; declare a biparental rule `$(rules.species):p1 + $(rules.species):p2 --> $(rules.species):p1 + $(rules.species):p2 + $(rules.species):(p1, p2)` instead."))
    end

    br_fn = if rules.birth_rule === nothing
        _ConstantBirthRate(0.0)
    else
        r_b = rules.birth_rule.rate
        r_b isa Real ? _ConstantBirthRate(r_b) : r_b
    end

    ih_obj = if rules.death_intrinsic_rule === nothing
        ConstantHazard(0.0)
    else
        r_i = rules.death_intrinsic_rule.rate
        r_i isa Real ? ConstantHazard(Float64(r_i)) : r_i
    end

    cr_obj = if rules.death_crowding_rule === nothing
        ZeroCrowdingRate()
    else
        r_c = rules.death_crowding_rule.rate
        if r_c isa Real
            rf_c = Float64(r_c)
            (isfinite(rf_c) && rf_c >= 0.0) || throw(ArgumentError("Crowding rate coefficient must be finite and >= 0; got $rf_c."))
            rf_c == 0.0 ? ZeroCrowdingRate() : LinearCrowdingRate(1.0 / rf_c)
        else
            r_c
        end
    end

    return MarkedPopulationProblem(
        initial_individuals = initial_individuals,
        tspan = tspan,
        birth_rate = br_fn,
        offspring_mark = offspring_mark,
        intrinsic_hazard = ih_obj,
        crowding_rate = cr_obj,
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

    # 3. Merge all birth edges from sol.pedigree (authoritative child birth_time; inferred founder placeholders)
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
        for e in sol.pedigree
            if e.parent1_id !== nothing && !haskey(nodes, e.parent1_id)
                nodes[e.parent1_id] = _PedigreeNode{ID}(e.parent1_id, nothing, nothing, t0, Inf, false, false)
            end
            if e.parent2_id !== nothing && !haskey(nodes, e.parent2_id)
                nodes[e.parent2_id] = _PedigreeNode{ID}(e.parent2_id, nothing, nothing, t0, Inf, false, false)
            end
        end
    end

    # 4. Merge birth, introduction, death, and cull events from sol.events (F23, F24)
    if sol.events !== nothing
        for ev in sol.events
            sid = ev.subject_id
            sid === nothing && continue
            if ev.kind === :birth || ev.kind === :introduction
                if !haskey(nodes, sid)
                    nodes[sid] = _PedigreeNode{ID}(sid, ev.parent1_id, ev.parent2_id, ev.time, Inf, false, true)
                else
                    nd = nodes[sid]
                    # Explicit birth/introduction events are authoritative over inferred placeholders (F24)
                    if !nd.birth_authoritative
                        nd.birth_time = ev.time
                        nd.parent1 = ev.parent1_id
                        nd.parent2 = ev.parent2_id
                        nd.birth_authoritative = true
                    end
                end
                if ev.parent1_id !== nothing && !haskey(nodes, ev.parent1_id)
                    nodes[ev.parent1_id] = _PedigreeNode{ID}(ev.parent1_id, nothing, nothing, t0, Inf, false, false)
                end
                if ev.parent2_id !== nothing && !haskey(nodes, ev.parent2_id)
                    nodes[ev.parent2_id] = _PedigreeNode{ID}(ev.parent2_id, nothing, nothing, t0, Inf, false, false)
                end
            elseif ev.kind === :death_intrinsic || ev.kind === :death_crowding || ev.kind === :cull
                if !haskey(nodes, sid)
                    nodes[sid] = _PedigreeNode{ID}(sid, ev.parent1_id, ev.parent2_id, t0, ev.time, false, false)
                else
                    nd = nodes[sid]
                    nd.alive = false
                    if ev.time < nd.death_time
                        nd.death_time = ev.time
                    end
                end
                if ev.parent1_id !== nothing && !haskey(nodes, ev.parent1_id)
                    nodes[ev.parent1_id] = _PedigreeNode{ID}(ev.parent1_id, nothing, nothing, t0, Inf, false, false)
                end
                if ev.parent2_id !== nothing && !haskey(nodes, ev.parent2_id)
                    nodes[ev.parent2_id] = _PedigreeNode{ID}(ev.parent2_id, nothing, nothing, t0, Inf, false, false)
                end
            end
        end
    end

    # Kahn topological sort over the pedigree DAG (tie-breaking by (birth_time, id)) with cycle detection (F26)
    raw = collect(values(nodes))
    sort!(raw; by = nd -> (nd.birth_time, nd.id))
    n = length(raw)
    n <= 1 && return raw

    id_to_raw = Dict{ID, Int}(nd.id => i for (i, nd) in enumerate(raw))
    indeg = zeros(Int, n)
    out_edges = [Int[] for _ in 1:n]
    for (i, nd) in enumerate(raw)
        p1i = nd.parent1 === nothing ? 0 : get(id_to_raw, nd.parent1, 0)
        p2i = nd.parent2 === nothing ? 0 : get(id_to_raw, nd.parent2, 0)
        if p1i > 0
            push!(out_edges[p1i], i)
            indeg[i] += 1
        end
        if p2i > 0 && p2i != p1i
            push!(out_edges[p2i], i)
            indeg[i] += 1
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

Pass `save_pedigree = true` (and `save_events = true` for exact death/cull tip times and
historical `t_end < sol.tspan[2]` queries) to `solve(...)`.

- When `extant_only = false` (default), includes every reconstructed individual born on
  or before `t_horizon = something(t_end, sol.tspan[2])`.
- When `extant_only = true`, prunes extinct lineages and collapses unary extinct internal
  ancestors, yielding a dated ultrametric phylogeny over extant individuals at `t_horizon`.
- Throws `ArgumentError` on biparental pedigrees (`parent2 !== nothing`), which form a
  pedigree DAG rather than a tree (use [`pedigree_summary`](@ref) or
  [`offspring_counts`](@ref) instead), or on historical `extant_only = true` queries when
  `save_events = false` and extinct individuals exist.
"""
function to_newick(sol::MarkedPopulationSolution{ID, M, C};
                   t_end::Union{Nothing, Real} = nothing,
                   prefix::String = "ind_",
                   digits::Union{Nothing, Int} = nothing,
                   extant_only::Bool = false)::String where {ID, M, C}
    ordered = _reconstruct_pedigree_nodes(sol)
    isempty(ordered) && return "();"
    for nd in ordered
        if nd.parent2 !== nothing
            throw(ArgumentError("`to_newick(::MarkedPopulationSolution)` requires a clonal tree (all `parent2 === nothing`); biparental pedigrees form a DAG rather than a tree. Use `pedigree_summary(sol)` or `offspring_counts(sol)` instead."))
        end
    end
    t_horizon = t_end === nothing ? sol.tspan[2] : Float64(t_end)
    isfinite(t_horizon) || throw(ArgumentError("`to_newick` requires finite `t_end`; got $t_end."))
    # F25: Reject historical extant_only queries when removal times were not recorded
    if extant_only && t_horizon < sol.tspan[2] && sol.events === nothing && any(nd -> !nd.alive, ordered)
        throw(ArgumentError("Historical `to_newick(..., t_end = $t_horizon, extant_only = true)` for t_end < tspan[2] = $(sol.tspan[2]) requires `save_events = true` so individual death/cull times are known."))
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
