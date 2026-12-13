# ===========================================================================
# Philox4x64 Keyed Quantile Noise Tape (SellkeNoise — ADR-004)
# ===========================================================================
#
# Fixed-width 384-bit layout (zero overflow, zero hash compression):
#   Key     (128 bits): (seed::UInt64, replicate::UInt64)
#   Counter (256 bits): (lane::UInt64, entity_id::UInt64, sub_id::UInt64, block_step::UInt64)
#
# Validated against official DEShawResearch/random123 Philox4x64-10 KAT vectors.

const PHILOX_M4x64_0 = 0xD2E7470EE14C6C93
const PHILOX_M4x64_1 = 0xCA5A826395121157
const PHILOX_W64_0   = 0x9E3779B97F4A7C15
const PHILOX_W64_1   = 0xBB67AE8584CAA73B

# Dedicated semantic lane IDs (ADR-004)
const LANE_Q_ORD   = UInt64(1)   # Ordered Rényi threshold spacings (homogeneous)
const LANE_PERM    = UInt64(2)   # Independent permutation for labelled replay
const LANE_Q_IND   = UInt64(3)   # Per-agent individual thresholds (heterogeneous / multi-group)
const LANE_DWELL   = UInt64(4)   # Autonomous sojourn / dwell times
const LANE_BRANCH  = UInt64(5)   # Routing / branching destination marks
const LANE_INIT    = UInt64(6)   # Initial residual / age draws
const LANE_REENTRY = UInt64(7)   # Re-entry thresholds (SIRS / demography)
const LANE_CHANNEL = UInt64(8)   # Channel clocks (SellkeRTC / entry channels)
const LANE_DONOR   = UInt64(9)   # Infector attribution / transmission tree
const LANE_NULL    = UInt64(10)  # Thinning / phantom jumps
const LANE_HET_SUS = UInt64(11)  # Individual susceptibility factors α_i
const LANE_HET_INF = UInt64(12)  # Individual infectivity factors ι_i
const LANE_THRESH  = UInt64(13)  # Generalized driven thresholds ([threshold = Dist])
const LANE_CARRY   = UInt64(14)  # Mid-flight quantile-carry multi-exit resampling
const LANE_PULSE   = UInt64(15)  # Random active-pool selection for StatePulse interventions

"""
    philox4x64_10(c0::UInt64, c1::UInt64, c2::UInt64, c3::UInt64,
                  k0::UInt64, k1::UInt64) -> NTuple{4, UInt64}

Zero-allocation 10-round Philox4x64 block cipher (Salmon et al. 2011, Random123).
Returns `(v0, v1, v2, v3)` matching the official Random123 `philox4x64` KATs bit-for-bit.
"""
@inline function philox4x64_10(c0::UInt64, c1::UInt64, c2::UInt64, c3::UInt64,
                               k0::UInt64, k1::UInt64)::NTuple{4, UInt64}
    @inbounds for r in 1:10
        p0 = widemul(PHILOX_M4x64_0, c0)
        p1 = widemul(PHILOX_M4x64_1, c2)
        hi0 = UInt64(p0 >> 64)
        lo0 = UInt64(p0 & typemax(UInt64))
        hi1 = UInt64(p1 >> 64)
        lo1 = UInt64(p1 & typemax(UInt64))
        c0 = hi1 ⊻ c1 ⊻ k0
        c1 = lo1
        c2 = hi0 ⊻ c3 ⊻ k1
        c3 = lo0
        if r < 10
            k0 += PHILOX_W64_0
            k1 += PHILOX_W64_1
        end
    end
    return (c0, c1, c2, c3)
end

"""
    SellkeNoise(seed::Integer = 1, replicate::Integer = 1)

Counter-based Philox4x64 quantile noise tape (ADR-004).
Produces deterministic, thread-invariant, `saveat`-invariant, zero-allocation random
draws keyed semantically by `(lane, entity_id, sub_id, step)` under `(seed, replicate)`.
"""
struct SellkeNoise
    seed::UInt64
    replicate::UInt64
end

SellkeNoise(seed::Integer = 1, replicate::Integer = 1) =
    SellkeNoise(seed % UInt64, replicate % UInt64)

"""
    next_replicate(noise::SellkeNoise, rep::Integer) -> SellkeNoise

Return a new `SellkeNoise` sharing `noise.seed` with replicate index `rep`.
"""
next_replicate(noise::SellkeNoise, rep::Integer) = SellkeNoise(noise.seed, rep % UInt64)

"""
    philox_word(noise::SellkeNoise, lane::UInt64, entity_id::UInt64,
                sub_id::UInt64, step::Integer) -> UInt64

Compute a single deterministic 64-bit word from the 384-bit Philox4x64 stream.
Each 4 consecutive 1-based steps share one Philox4x64-10 block (`block = (step - 1) >> 2`).
"""
@inline function philox_word(noise::SellkeNoise, lane::UInt64,
                             entity_id::UInt64, sub_id::UInt64, step::Integer)::UInt64
    s0 = UInt64(step - 1)
    block = s0 >> 2
    word_idx = Int(s0 & UInt64(3)) + 1
    w = philox4x64_10(lane, entity_id, sub_id, block, noise.seed, noise.replicate)
    return @inbounds w[word_idx]
end

"""
    uniform53(w::UInt64) -> Float64

Convert a 64-bit unsigned word to a strictly open-interval uniform in `(0, 1)` on the
52-bit midpoint grid without rounding to `0.0` or `1.0`:
`((w >> 12) + 0.5) * 2^-52 ∈ [2^-53, 1 - 2^-53]`.
Exact (zero rounding error), symmetric (`uniform53(w) + uniform53(~w) == 1.0`),
and strictly inside `(0, 1)`.
"""
@inline function uniform53(w::UInt64)::Float64
    return (Float64(w >> 12) + 0.5) * 2.220446049250313e-16  # 2^-52
end

"""
    draw_uniform(noise::SellkeNoise, lane::UInt64, entity_id::Integer,
                 sub_id::Integer, step::Integer) -> Float64

Draw a deterministic 53-bit open-interval uniform `U ∈ (0, 1)`.
"""
@inline function draw_uniform(noise::SellkeNoise, lane::UInt64,
                              entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    w = philox_word(noise, lane, UInt64(entity_id), UInt64(sub_id), step)
    return uniform53(w)
end

"""
    draw_exp(noise::SellkeNoise, lane::UInt64, entity_id::Integer,
             sub_id::Integer, step::Integer) -> Float64

Draw a deterministic standard unit-exponential `E = -log(1 - U) > 0` from Philox4x64.
Strictly positive and monotone in the underlying uniform `U`.
"""
@inline function draw_exp(noise::SellkeNoise, lane::UInt64,
                          entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    u = draw_uniform(noise, lane, entity_id, sub_id, step)
    return -log1p(-u)
end

"""
    draw_dwell(noise::SellkeNoise, d::UnivariateDistribution,
               entity_id::Integer, sub_id::Integer, step::Integer) -> Float64

Map a deterministic unit-exponential draw `E` to distribution `d` via
`Distributions.invlogccdf(d, -E)` where supported (avoiding upper-tail cancellation
near `U -> 1`), falling back cleanly to `quantile(d, U)` when needed (ADR-004).
"""
@inline function draw_dwell(noise::SellkeNoise, d::UnivariateDistribution,
                            entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    if d isa Dirac
        return _validate_nonneg_dwell(Float64(d.value), d)
    end
    w = philox_word(noise, LANE_DWELL, UInt64(entity_id), UInt64(sub_id), step)
    u = uniform53(w)
    e = -log1p(-u)
    if d isa Exponential
        return Float64(scale(d)) * e
    end
    return _inv_dwell(d, e, u)
end

@inline function draw_from_dist(noise::SellkeNoise, lane::UInt64, d::UnivariateDistribution,
                                entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    if d isa Dirac
        return _validate_nonneg_dwell(Float64(d.value), d)
    end
    w = philox_word(noise, lane, UInt64(entity_id), UInt64(sub_id), step)
    u = uniform53(w)
    e = -log1p(-u)
    if d isa Exponential
        return Float64(scale(d)) * e
    end
    return _inv_dwell(d, e, u)
end

@inline function _validate_nonneg_dwell(val::Float64, d)::Float64
    if val >= 0.0
        return val
    elseif val >= -1e-12
        return 0.0
    else
        throw(DomainError(val, "Distribution `$d` produced negative quantile $val; dwell/multiplier distributions must have non-negative support."))
    end
end

@inline _inv_dwell(d::Exponential{<:Real}, e::Float64, ::Float64)::Float64 = Float64(Distributions.scale(d)) * e
@inline _inv_dwell(d::Dirac{<:Real}, ::Float64, ::Float64)::Float64 = _validate_nonneg_dwell(Float64(d.value), d)

@inline function _inv_dwell(d::Gamma{<:Real}, e::Float64, u::Float64)::Float64
    val = Float64(Distributions.invlogccdf(d, -e))
    if isfinite(val) && val >= 0.0
        return val
    end
    return _validate_nonneg_dwell(Float64(Distributions.quantile(d, u)), d)
end

@inline function _inv_dwell(d::Erlang{<:Real}, e::Float64, u::Float64)::Float64
    g = Gamma(Float64(Distributions.shape(d)), Float64(Distributions.scale(d)))
    val = Float64(Distributions.invlogccdf(g, -e))
    if isfinite(val) && val >= 0.0
        return val
    end
    return _validate_nonneg_dwell(Float64(Distributions.quantile(d, u)), d)
end

@inline function _inv_dwell(d::Weibull{<:Real}, e::Float64, u::Float64)::Float64
    val = Float64(Distributions.invlogccdf(d, -e))
    if isfinite(val) && val >= 0.0
        return val
    end
    return _validate_nonneg_dwell(Float64(Distributions.quantile(d, u)), d)
end

@inline function _inv_dwell(d::LogNormal{<:Real}, e::Float64, u::Float64)::Float64
    val = Float64(Distributions.invlogccdf(d, -e))
    if isfinite(val) && val >= 0.0
        return val
    end
    return _validate_nonneg_dwell(Float64(Distributions.quantile(d, u)), d)
end

# Zero-try/catch fast path for discrete distributions (Poisson, Geometric, DiscreteNonParametric, etc.)
@inline function _inv_dwell(d::DiscreteUnivariateDistribution, ::Float64, u::Float64)::Float64
    return _validate_nonneg_dwell(Float64(Distributions.quantile(d, u)), d)
end

function _inv_dwell(d::UnivariateDistribution, e::Float64, u::Float64)::Float64
    # Tail-safe quantile via invlogccdf(d, -E) when implemented and finite
    try
        val = Float64(Distributions.invlogccdf(d, -e))
        if isfinite(val) && val >= 0.0
            return val
        end
    catch
        # Fall back to quantile(d, u) for distributions without invlogccdf
    end
    return _validate_nonneg_dwell(Float64(Distributions.quantile(d, u)), d)
end

# Zero-allocation concrete fast-path dispatcher for abstract UnivariateDistribution elements
@inline function _draw_dwell_fast(noise::SellkeNoise, d::UnivariateDistribution,
                                  entity_id::UInt64, sub_id::Integer, step::Integer)::Float64
    if d isa Exponential{Float64}
        return draw_dwell(noise, d, entity_id, sub_id, step)
    elseif d isa Dirac{Float64}
        return _validate_nonneg_dwell(d.value, d)
    elseif d isa Dirac{Int}
        return _validate_nonneg_dwell(Float64(d.value), d)
    elseif d isa Gamma{Float64}
        return draw_dwell(noise, d, entity_id, sub_id, step)
    elseif d isa Erlang{Float64}
        return draw_dwell(noise, d, entity_id, sub_id, step)
    elseif d isa Weibull{Float64}
        return draw_dwell(noise, d, entity_id, sub_id, step)
    elseif d isa LogNormal{Float64}
        return draw_dwell(noise, d, entity_id, sub_id, step)
    elseif d isa DiscreteUnivariateDistribution
        return draw_dwell(noise, d, entity_id, sub_id, step)
    else
        return draw_dwell(noise, d, entity_id, sub_id, step)
    end
end

"""
    draw_categorical(noise::SellkeNoise, probs::AbstractVector{<:Real},
                     entity_id::Integer, sub_id::Integer, step::Integer) -> Int

Draw a categorical index `1..length(probs)` from `LANE_BRANCH` via inverse-CDF
coupling (monotone in `U`). `probs` need not be pre-normalized if all non-negative
with positive sum.
"""
function draw_categorical(noise::SellkeNoise, probs::AbstractVector{<:Real},
                          entity_id::Integer, sub_id::Integer, step::Integer)::Int
    n = length(probs)
    n == 1 && return 1
    tot = 0.0
    @inbounds for k in 1:n
        tot += Float64(probs[k])
    end
    tot > 0.0 || error("draw_categorical requires strictly positive weight sum.")
    u = draw_uniform(noise, LANE_BRANCH, entity_id, sub_id, step) * tot
    acc = 0.0
    last_pos = 1
    @inbounds for k in 1:n
        pk = Float64(probs[k])
        if pk > 0.0
            last_pos = k
            acc += pk
            if u <= acc
                return k
            end
        end
    end
    return last_pos
end

"""
    draw_permutation(noise::SellkeNoise, class_id::Integer, n::Integer) -> Vector{Int}

Generate a deterministic Fisher–Yates permutation of `1:n` from `LANE_PERM` for
labelled individual assignment in homogeneous Level-1/Level-2 replay (ADR-004).
"""
function draw_permutation(noise::SellkeNoise, class_id::Integer, n::Integer)::Vector{Int}
    perm = collect(1:Int(n))
    for i in Int(n):-1:2
        w = philox_word(noise, LANE_PERM, UInt64(class_id), UInt64(0), Int(n) - i + 1)
        j = Int(w % UInt64(i)) + 1
        perm[i], perm[j] = perm[j], perm[i]
    end
    return perm
end

"""
    pack_entity_id(class_id::Integer, rank_or_agent::Integer) -> UInt64

Deterministically pack `(class_id, rank_or_agent)` into a collision-free 64-bit
`entity_id` (upper 16 bits = `class_id`, lower 48 bits = `rank_or_agent`;
`class_id = 0` is reserved for initial founders in autonomous compartments).
"""
@inline function pack_entity_id(class_id::Integer, rank_or_agent::Integer)::UInt64
    (0 <= class_id <= 0xffff) ||
        throw(ArgumentError("pack_entity_id: class_id must lie in 0:65535; got $class_id."))
    (0 <= rank_or_agent <= 0x0000_ffff_ffff_ffff) ||
        throw(ArgumentError("pack_entity_id: rank_or_agent must lie in 0:(2^48 - 1); got $rank_or_agent."))
    return (UInt64(class_id) << 48) | UInt64(rank_or_agent)
end
