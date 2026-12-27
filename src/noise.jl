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
# Dedicated marked-population event lanes (ADR-009 / SK-01)
const LANE_MARK_BIRTH           = UInt64(16)  # Parent birth-opportunity clocks / thinning candidates
const LANE_MARK_DEATH_INTRINSIC = UInt64(17)  # Individual intrinsic-hazard death thresholds
const LANE_MARK_DEATH_CROWDING  = UInt64(18)  # Individual shared-crowding death thresholds
const LANE_MARK_MUTATION        = UInt64(19)  # Offspring mutation / continuous mark transmission draws
const LANE_MARK_SEGREGATION     = UInt64(20)  # Mendelian / segregation draws
const LANE_MARK_MATE            = UInt64(21)  # Mate-choice draws conditioned on sorted eligible pool
const LANE_MARK_ENV             = UInt64(22)  # Stochastic environment draws
const LANE_MARK_OBS             = UInt64(23)  # Observation / survey noise draws
# Dedicated surveillance observation lanes (ADR-011 / S2)
const LANE_OBS_CAPTURE          = UInt64(24)  # Ascertainment / capture indicator draws
const LANE_OBS_DELAY            = UInt64(25)  # Reporting delay, second-hazard & cohort multinomial draws
const LANE_OBS_LINKAGE          = UInt64(26)  # Date / onset / contact linkage draws
const LANE_OBS_REVISION         = UInt64(27)  # Record revision / supersession draws
const LANE_OBS_AVAIL            = UInt64(28)  # Result availability / turnaround draws
const LANE_OBS_TEST             = UInt64(29)  # Diagnostic test error draws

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
    AbstractSellkeNoise

Abstract supertype for all Sellke noise tapes (`SellkeNoise`, `SplitSellkeNoise`,
`DeterministicSellkeNoise`, `QMCSellkeNoise`). Solvers specialize on the concrete
subtype for zero dispatch overhead on the `SellkeNoise` hot path.
"""
abstract type AbstractSellkeNoise end

"""
    SellkeNoise(seed::Integer = 1, replicate::Integer = 1)

Counter-based Philox4x64 quantile noise tape (ADR-004).
Produces deterministic, thread-invariant, `saveat`-invariant, zero-allocation random
draws keyed semantically by `(lane, entity_id, sub_id, step)` under `(seed, replicate)`.
"""
struct SellkeNoise <: AbstractSellkeNoise
    seed::UInt64
    replicate::UInt64
end

SellkeNoise(seed::Integer = 1, replicate::Integer = 1) =
    SellkeNoise(seed % UInt64, replicate % UInt64)

"""
    next_replicate(noise::AbstractSellkeNoise, rep::Integer) -> AbstractSellkeNoise

Return a new noise tape sharing `noise`'s seed/configuration with replicate index `rep`.
"""
next_replicate(noise::SellkeNoise, rep::Integer) = SellkeNoise(noise.seed, rep % UInt64)

@inline _noise_seed(noise::SellkeNoise)::UInt64 = noise.seed
@inline _noise_replicate(noise::SellkeNoise)::UInt64 = noise.replicate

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
    draw_uniform(noise::AbstractSellkeNoise, lane::UInt64, entity_id::Integer,
                 sub_id::Integer, step::Integer) -> Float64

Draw a deterministic 52-bit midpoint open-interval uniform `U ∈ [2^-53, 1 - 2^-53]`.
"""
@inline function draw_uniform(noise::AbstractSellkeNoise, lane::UInt64,
                              entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    w = philox_word(noise, lane, UInt64(entity_id), UInt64(sub_id), step)
    return uniform53(w)
end

"""
    draw_exp(noise::AbstractSellkeNoise, lane::UInt64, entity_id::Integer,
             sub_id::Integer, step::Integer) -> Float64

Draw a deterministic standard unit-exponential `E = -log(1 - U) > 0` from the noise tape.
Strictly positive and monotone in the underlying uniform `U`.
"""
@inline function draw_exp(noise::AbstractSellkeNoise, lane::UInt64,
                          entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    u = draw_uniform(noise, lane, entity_id, sub_id, step)
    return -log1p(-u)
end

"""
    draw_normal(noise::AbstractSellkeNoise, lane::UInt64, entity_id::Integer,
                sub_id::Integer, step::Integer) -> Float64

Draw a deterministic standard normal `Z = Φ⁻¹(U)` from the noise tape via the
52-bit open-interval uniform `draw_uniform`. Suitable for signed trait mutations
and continuous mark increments (unlike `draw_dwell`, which enforces non-negativity).
"""
@inline function draw_normal(noise::AbstractSellkeNoise, lane::UInt64,
                             entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    u = draw_uniform(noise, lane, entity_id, sub_id, step)
    return Float64(Distributions.quantile(Distributions.Normal(), u))
end

"""
    draw_dwell(noise::AbstractSellkeNoise, d::UnivariateDistribution,
               entity_id::Integer, sub_id::Integer, step::Integer) -> Float64

Map a deterministic unit-exponential draw `E` to distribution `d` via
`Distributions.invlogccdf(d, -E)` where supported (avoiding upper-tail cancellation
near `U -> 1`), falling back cleanly to `quantile(d, U)` when needed (ADR-004).
"""
@inline function draw_dwell(noise::AbstractSellkeNoise, d::UnivariateDistribution,
                            entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    if d isa Dirac
        return _validate_nonneg_dwell(Float64(d.value), d)
    end
    u = draw_uniform(noise, LANE_DWELL, entity_id, sub_id, step)
    e = -log1p(-u)
    if d isa Exponential
        return Float64(scale(d)) * e
    end
    return _inv_dwell(d, e, u)
end

@inline function draw_from_dist(noise::AbstractSellkeNoise, lane::UInt64, d::UnivariateDistribution,
                                entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    if d isa Dirac
        return _validate_nonneg_dwell(Float64(d.value), d)
    end
    u = draw_uniform(noise, lane, entity_id, sub_id, step)
    e = -log1p(-u)
    if d isa Exponential
        return Float64(scale(d)) * e
    end
    return _inv_dwell(d, e, u)
end

@inline function _draw_from_dist_unvalidated(noise::AbstractSellkeNoise, lane::UInt64, d::UnivariateDistribution,
                                             entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    if d isa Dirac
        return Float64(d.value)
    end
    u = draw_uniform(noise, lane, entity_id, sub_id, step)
    e = -log1p(-u)
    if d isa Exponential
        return Float64(scale(d)) * e
    end
    return _inv_dwell_unvalidated(d, e, u)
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
    α = Float64(Distributions.shape(d))
    θ = Float64(Distributions.scale(d))
    if e <= 0.0 || θ == 0.0
        return 0.0
    end
    # R25-M24: Log-domain inverse exp(log(θ) + log(e) / α) prevents e^(1/α) overflow/underflow before * θ
    val = exp(log(θ) + log(e) / α)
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

# Zero-try/catch fast path for discrete distributions, with safe unwrapping for MixtureModel/Truncated/Censored/LocationScale
function _inv_dwell(d::DiscreteUnivariateDistribution, e::Float64, u::Float64)::Float64
    if d isa Distributions.MixtureModel
        ps = Distributions.probs(d)
        cs = Distributions.components(d)
        max_p = 0.0
        @inbounds for p_i in ps
            pf = Float64(p_i)
            pf > max_p && (max_p = pf)
        end
        tot_s = 0.0
        @inbounds for p_i in ps
            pf = Float64(p_i)
            pf > 0.0 && (tot_s += pf / max_p)
        end
        target_s = u * tot_s
        acc_s = 0.0
        k_pick = 1
        p_pick_s = 1.0
        @inbounds for i in eachindex(cs)
            pf = Float64(ps[i])
            pf > 0.0 || continue
            pi_s = pf / max_p
            if target_s <= acc_s + pi_s
                k_pick = i
                p_pick_s = pi_s
                break
            end
            acc_s += pi_s
            k_pick = i
            p_pick_s = pi_s
        end
        u_sub = clamp((target_s - acc_s) / p_pick_s, nextfloat(0.0), prevfloat(1.0))
        e_sub = -log1p(-u_sub)
        return _inv_dwell(cs[k_pick], e_sub, u_sub)
    elseif d isa Distributions.Censored
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        return _validate_nonneg_dwell(clamp(_inv_dwell_unvalidated(d.uncensored, e, u), lo, hi), d)
    elseif d isa Distributions.LocationScale
        μ_ls = Float64(d.μ)
        σ_ls = Float64(d.σ)
        if σ_ls == 0.0
            return _validate_nonneg_dwell(μ_ls, d)
        elseif σ_ls > 0.0
            x_sub = _inv_dwell_unvalidated(d.ρ, e, u)
            return _validate_nonneg_dwell(μ_ls + σ_ls * x_sub, d)
        else
            return _validate_nonneg_dwell(_safe_quantile(d, u; e = e), d)
        end
    elseif d isa Distributions.Truncated
        return _validate_nonneg_dwell(_safe_quantile(d, u; e = e), d)
    end
    return _validate_nonneg_dwell(_safe_quantile(d, u; e = e), d)
end

@inline function _inv_dwell_unvalidated(d::UnivariateDistribution, e::Float64, u::Float64)::Float64
    return _safe_quantile(d, u; e = e)
end

function _inv_dwell(d::UnivariateDistribution, e::Float64, u::Float64)::Float64
    return _validate_nonneg_dwell(_safe_quantile(d, u; e = e), d)
end

# Zero-allocation concrete fast-path dispatcher for abstract UnivariateDistribution elements
@inline function _draw_dwell_fast(noise::AbstractSellkeNoise, d::UnivariateDistribution,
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
    draw_categorical(noise::AbstractSellkeNoise, probs::AbstractVector{<:Real},
                     entity_id::Integer, sub_id::Integer, step::Integer) -> Int

Draw a categorical index `1..length(probs)` from `LANE_BRANCH` via inverse-CDF
coupling (monotone in `U`). `probs` need not be pre-normalized if all non-negative
with positive sum.
"""
function draw_categorical(noise::AbstractSellkeNoise, probs::AbstractVector{<:Real},
                          entity_id::Integer, sub_id::Integer, step::Integer)::Int
    n = length(probs)
    n >= 1 || throw(ArgumentError("draw_categorical requires a non-empty weight vector."))
    if eltype(probs) <: Float64
        max_w = 0.0
        @inbounds for k in 1:n
            pk = probs[k]
            (isfinite(pk) && pk >= 0.0) ||
                throw(ArgumentError("draw_categorical requires finite non-negative weights; got $pk."))
            pk > max_w && (max_w = pk)
        end
        max_w > 0.0 || throw(ArgumentError("draw_categorical requires strictly positive weight sum."))
        n == 1 && return 1
        need_scale = (max_w > 1e150 || max_w < 1e-150)
        tot = 0.0
        @inbounds for k in 1:n
            pk = probs[k]
            pk > 0.0 && (tot += need_scale ? (pk / max_w) : pk)
        end
        tot > 0.0 || throw(ArgumentError("draw_categorical requires strictly positive weight sum."))
        u = draw_uniform(noise, LANE_BRANCH, entity_id, sub_id, step) * tot
        acc = 0.0
        last_pos = 1
        @inbounds for k in 1:n
            pk = probs[k]
            if pk > 0.0
                last_pos = k
                acc += need_scale ? (pk / max_w) : pk
                if u <= acc
                    return k
                end
            end
        end
        return last_pos
    end
    # Generic Real path (e.g. BigFloat, Float32, Rational): find max & normalize in input precision before Float64
    T = promote_type(eltype(probs), Float64)
    max_w = zero(T)
    @inbounds for k in 1:n
        pk = convert(T, probs[k])
        (isfinite(pk) && pk >= zero(T)) ||
            throw(ArgumentError("draw_categorical requires finite non-negative weights; got $(probs[k])."))
        pk > max_w && (max_w = pk)
    end
    max_w > zero(T) || throw(ArgumentError("draw_categorical requires strictly positive weight sum."))
    n == 1 && return 1
    tot = 0.0
    @inbounds for k in 1:n
        pk = convert(T, probs[k])
        if pk > zero(T)
            tot += Float64(pk / max_w)
        end
    end
    tot > 0.0 || throw(ArgumentError("draw_categorical requires strictly positive weight sum."))
    u = draw_uniform(noise, LANE_BRANCH, entity_id, sub_id, step) * tot
    acc = 0.0
    last_pos = 1
    @inbounds for k in 1:n
        pk = convert(T, probs[k])
        if pk > zero(T)
            last_pos = k
            acc += Float64(pk / max_w)
            if u <= acc
                return k
            end
        end
    end
    return last_pos
end

"""
    draw_permutation(noise::AbstractSellkeNoise, class_id::Integer, n::Integer) -> Vector{Int}

Generate a deterministic Fisher–Yates permutation of `1:n` from `LANE_PERM` for
labelled individual assignment in homogeneous Level-1/Level-2 replay (ADR-004).
"""
function draw_permutation(noise::AbstractSellkeNoise, class_id::Integer, n::Integer)::Vector{Int}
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

# Fixed domain-separation keys for collision-resistant 128-bit Philox lineage folding (ADR-009)
const _LINEAGE_DOMAIN_K0 = 0x73656c6c6b655f6c  # "sellke_l"
const _LINEAGE_DOMAIN_K1 = 0x696e656167653132  # "ineage12"

"""
    LineageKey(hi::UInt64, lo::UInt64)

Deterministic, thread-invariant 128-bit biological lineage key mapped directly into
Philox4x64 counter coordinates `(entity_id = key.hi, sub_id = key.lo)` (ADR-009).
Provides `O(1)` memory and time at arbitrary pedigree depth with no shared mutable ID map
across coupled simulation arms. Founders occupy literal keys `(hi = UInt64(0), lo = UInt64(k))` (`k >= 1`), deterministically
disjoint from folded offspring keys remapping `hi == 0 -> 1` and action-introduced keys
remapping `hi == 0 -> 2`. Under an idealized independent-uniform model, pairwise collision
probability is `p_same = (2^64 + 2) / 2^192 = 2^-128 + 2^-191` for same-class folded pairs
(two offspring or two auto-introduction keys) and `p_mix = (2^64 + 1) / 2^192 = 2^-128 + 2^-192`
for mixed offspring/auto-introduction pairs. Across `n` folded keys, the union bound on any
collision is at most `binomial(n, 2) * p_same`; in the small-risk regime `n << 2^64`, this
agrees with the Poisson birthday approximation `1 - exp(-binomial(n, 2) * p_same)` (the two
diverge once `n` approaches `2^64`, where `0.5` vs `1 - exp(-0.5) ≈ 0.3935`).
"""
struct LineageKey
    hi::UInt64
    lo::UInt64
end

Base.isless(a::LineageKey, b::LineageKey) = (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo)

"""
    founder_lineage_key(founder_idx::Integer) -> LineageKey

Construct the deterministic 128-bit `LineageKey` for 1-based founder `founder_idx`.
Founders occupy `hi == 0` with `lo == UInt64(founder_idx)` so founder ordering matches
`founder_idx` directly and cannot collide with folded offspring keys.
"""
@inline function founder_lineage_key(founder_idx::Integer)::LineageKey
    founder_idx >= 1 || throw(ArgumentError("founder_lineage_key requires founder_idx >= 1; got $founder_idx."))
    return LineageKey(UInt64(0), UInt64(founder_idx))
end

"""
    child_lineage_key(parent::LineageKey, local_birth_ordinal::Integer) -> LineageKey

Derive the deterministic 128-bit `LineageKey` for the `local_birth_ordinal`-th child
(`>= 1`) of `parent` by folding `(parent.hi, parent.lo, local_birth_ordinal)` through
one `philox4x64_10` block under a fixed domain-separation key (ADR-009). Guarantees
`hi != 0` so offspring keys are strictly disjoint from founder keys.
"""
@inline function child_lineage_key(parent::LineageKey, local_birth_ordinal::Integer)::LineageKey
    local_birth_ordinal >= 1 ||
        throw(ArgumentError("child_lineage_key requires local_birth_ordinal >= 1; got $local_birth_ordinal."))
    w = philox4x64_10(parent.hi, parent.lo, UInt64(local_birth_ordinal), UInt64(1),
                      _LINEAGE_DOMAIN_K0, _LINEAGE_DOMAIN_K1)
    hi = w[1] == UInt64(0) ? UInt64(1) : w[1]
    return LineageKey(hi, w[2])
end

@inline draw_uniform(noise::AbstractSellkeNoise, lane::UInt64, key::LineageKey, step::Integer)::Float64 =
    draw_uniform(noise, lane, key.hi, key.lo, step)
@inline draw_exp(noise::AbstractSellkeNoise, lane::UInt64, key::LineageKey, step::Integer)::Float64 =
    draw_exp(noise, lane, key.hi, key.lo, step)
@inline draw_normal(noise::AbstractSellkeNoise, lane::UInt64, key::LineageKey, step::Integer)::Float64 =
    draw_normal(noise, lane, key.hi, key.lo, step)

# ===========================================================================
# SplitSellkeNoise (Per-Lane Mixing for Sobol' GSA & Selective Coupling)
# ===========================================================================

"""
    SELLKE_LANE_GROUPS

Mapping from human-readable lane group symbols to tuples of Philox lane IDs,
used by `mix_noise` and `sellke_sobol`.
"""
const SELLKE_LANE_GROUPS = Dict{Symbol, Tuple{Vararg{UInt64}}}(
    :thresholds => (LANE_Q_ORD, LANE_Q_IND, LANE_THRESH, LANE_REENTRY, LANE_PERM),
    :q_ord      => (LANE_Q_ORD,),
    :q_ind      => (LANE_Q_IND,),
    :dwell      => (LANE_DWELL,),
    :branch     => (LANE_BRANCH,),
    :init       => (LANE_INIT,),
    :reentry    => (LANE_REENTRY,),
    :channel    => (LANE_CHANNEL,),
    :donor      => (LANE_DONOR,),
    :null       => (LANE_NULL,),
    :het_sus    => (LANE_HET_SUS,),
    :het_inf    => (LANE_HET_INF,),
    :carry      => (LANE_CARRY,),
    :pulse      => (LANE_PULSE,),
    :mark_birth           => (LANE_MARK_BIRTH,),
    :mark_death_intrinsic => (LANE_MARK_DEATH_INTRINSIC,),
    :mark_death_crowding  => (LANE_MARK_DEATH_CROWDING,),
    :mark_mutation        => (LANE_MARK_MUTATION,),
    :mark_segregation     => (LANE_MARK_SEGREGATION,),
    :mark_mate            => (LANE_MARK_MATE,),
    :mark_env             => (LANE_MARK_ENV,),
    :mark_obs             => (LANE_MARK_OBS,),
    :marked     => (LANE_MARK_BIRTH, LANE_MARK_DEATH_INTRINSIC, LANE_MARK_DEATH_CROWDING,
                    LANE_MARK_MUTATION, LANE_MARK_SEGREGATION, LANE_MARK_MATE,
                    LANE_MARK_ENV, LANE_MARK_OBS),
    :obs_capture  => (LANE_OBS_CAPTURE,),
    :obs_delay    => (LANE_OBS_DELAY,),
    :obs_linkage  => (LANE_OBS_LINKAGE,),
    :obs_revision => (LANE_OBS_REVISION,),
    :obs_avail    => (LANE_OBS_AVAIL,),
    :obs_test     => (LANE_OBS_TEST,),
    :obs        => (LANE_OBS_CAPTURE, LANE_OBS_DELAY, LANE_OBS_LINKAGE,
                    LANE_OBS_REVISION, LANE_OBS_AVAIL, LANE_OBS_TEST),
    :all        => (LANE_Q_ORD, LANE_PERM, LANE_Q_IND, LANE_DWELL, LANE_BRANCH,
                    LANE_INIT, LANE_REENTRY, LANE_CHANNEL, LANE_DONOR, LANE_NULL,
                    LANE_HET_SUS, LANE_HET_INF, LANE_THRESH, LANE_CARRY, LANE_PULSE,
                    LANE_MARK_BIRTH, LANE_MARK_DEATH_INTRINSIC, LANE_MARK_DEATH_CROWDING,
                    LANE_MARK_MUTATION, LANE_MARK_SEGREGATION, LANE_MARK_MATE,
                    LANE_MARK_ENV, LANE_MARK_OBS,
                    LANE_OBS_CAPTURE, LANE_OBS_DELAY, LANE_OBS_LINKAGE,
                    LANE_OBS_REVISION, LANE_OBS_AVAIL, LANE_OBS_TEST),
)

function _lanes_to_mask(lanes)::UInt64
    mask = UInt64(0)
    items = (lanes isa Symbol || lanes isa Integer) ? (lanes,) : lanes
    for item in items
        if item isa Symbol
            haskey(SELLKE_LANE_GROUPS, item) ||
                throw(ArgumentError("Unknown Sellke lane group `:$item`. Valid groups: $(sort(collect(keys(SELLKE_LANE_GROUPS))))."))
            for lid in SELLKE_LANE_GROUPS[item]
                mask |= (UInt64(1) << Int(lid))
            end
        elseif item isa Integer
            (1 <= item <= 63) ||
                throw(ArgumentError("Lane ID must lie in 1:63; got $item."))
            mask |= (UInt64(1) << Int(item))
        else
            throw(ArgumentError("Unsupported lane specifier `$item` of type $(typeof(item))."))
        end
    end
    return mask
end

"""
    SplitSellkeNoise(seed_a, rep_a, seed_b, rep_b, lane_mask::UInt64)

Zero-allocation `isbits` noise tape that draws lanes whose bit is `0` in `lane_mask`
from `(seed_a, rep_a)` and lanes whose bit is `1` from `(seed_b, rep_b)`.
Construct ergonomically via [`mix_noise`](@ref).
"""
struct SplitSellkeNoise <: AbstractSellkeNoise
    seed_a::UInt64
    rep_a::UInt64
    seed_b::UInt64
    rep_b::UInt64
    lane_mask::UInt64
end

SplitSellkeNoise(seed_a::Integer, rep_a::Integer, seed_b::Integer, rep_b::Integer, lane_mask::Integer) =
    SplitSellkeNoise(seed_a % UInt64, rep_a % UInt64, seed_b % UInt64, rep_b % UInt64, UInt64(lane_mask))

"""
    mix_noise(a::SellkeNoise, b::SellkeNoise; lanes) -> SplitSellkeNoise

Create a `SplitSellkeNoise` taking `lanes` from `b` and all other lanes from `a`.
`lanes` may be a `Symbol` (e.g. `:dwell`, `:thresholds`, `:branch`, `:het_sus`, `:het_inf`),
a lane constant (`LANE_DWELL`), or a collection of symbols/constants.
"""
function mix_noise(a::SellkeNoise, b::SellkeNoise; lanes)::SplitSellkeNoise
    return SplitSellkeNoise(a.seed, a.replicate, b.seed, b.replicate, _lanes_to_mask(lanes))
end

function next_replicate(noise::SplitSellkeNoise, rep::Integer)
    r = rep % UInt64
    if noise.seed_a == noise.seed_b && noise.rep_a == noise.rep_b
        return SplitSellkeNoise(noise.seed_a, r, noise.seed_b, r, noise.lane_mask)
    end
    delta = r - noise.rep_a
    # Bijective Weyl-sequence offset prevents sequential rep_b from colliding with rep_a
    # when seed_a == seed_b and rep_b == rep_a + 1.
    rb = delta == UInt64(0) ? noise.rep_b : (noise.rep_b + delta * 0x9e3779b97f4a7c15)
    return SplitSellkeNoise(noise.seed_a, r, noise.seed_b, rb, noise.lane_mask)
end

@inline _noise_seed(noise::SplitSellkeNoise)::UInt64 = noise.seed_a
@inline _noise_replicate(noise::SplitSellkeNoise)::UInt64 = noise.rep_a

@inline function philox_word(noise::SplitSellkeNoise, lane::UInt64,
                             entity_id::UInt64, sub_id::UInt64, step::Integer)::UInt64
    use_b = (lane <= UInt64(63)) && (((noise.lane_mask >> Int(lane)) & UInt64(1)) != UInt64(0))
    k0 = use_b ? noise.seed_b : noise.seed_a
    k1 = use_b ? noise.rep_b  : noise.rep_a
    s0 = UInt64(step - 1)
    block = s0 >> 2
    word_idx = Int(s0 & UInt64(3)) + 1
    w = philox4x64_10(lane, entity_id, sub_id, block, k0, k1)
    return @inbounds w[word_idx]
end

# ===========================================================================
# Low-Discrepancy Primitives (van der Corput & Halton) + Deterministic / QMC
# ===========================================================================

const _QMC_PRIMES = (
      2,   3,   5,   7,  11,  13,  17,  19,  23,  29,  31,  37,  41,  43,  47,  53,
     59,  61,  67,  71,  73,  79,  83,  89,  97, 101, 103, 107, 109, 113, 127, 131,
    137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223,
    227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311,
)

"""
    van_der_corput(n::Integer, base::Integer = 2) -> Float64

Compute the radical-inverse van der Corput value `ϕ_base(n) ∈ (0, 1)` for `n >= 1`
and integer `base >= 2`. Every prefix `n = 1:k` is stratified over `(0, 1)` with
`O(log(k) / k)` star discrepancy.
"""
@inline function van_der_corput(n::Integer, base::Integer = 2)::Float64
    (n >= 1 && base >= 2) ||
        throw(ArgumentError("van_der_corput requires n >= 1 and base >= 2; got n=$n, base=$base."))
    b = Int(base)
    k = Int(n)
    f = 1.0
    r = 0.0
    while k > 0
        f /= b
        r += f * (k % b)
        k ÷= b
    end
    return clamp(r, nextfloat(0.0), prevfloat(1.0))
end

"""
    halton_point(n::Integer, dim::Integer) -> Float64

Return the `dim`-th coordinate (`1 <= dim <= 64`) of the `n`-th Halton low-discrepancy
point (`van_der_corput(n, prime(dim))`).
"""
@inline function halton_point(n::Integer, dim::Integer)::Float64
    (1 <= dim <= length(_QMC_PRIMES)) ||
        throw(ArgumentError("halton_point supports dim in 1:$(length(_QMC_PRIMES)); got $dim."))
    return van_der_corput(n, @inbounds _QMC_PRIMES[dim])
end

"""
    DeterministicSellkeNoise(; threshold_mode = :harmonic, dwell_mode = :stratified,
                             n_sus = 0, seed_offset = 0)

Zero-variance deterministic Sellke noise tape:
- `threshold_mode`:
  - `:harmonic` — exact expected Rényi order statistics `Q_(k) = H_{S_0} - H_{S_0 - k}` (`E_k = 1`).
  - `:midpoint` — exact midpoint quantiles `q_k = -log(1 - (k - 0.5) / S_0)` (requires `n_sus > 0` for finite-population grid, falling back to a `√p` Weyl low-discrepancy sequence for `k > n_sus`).
  - `:median` — exact median Rényi spacings (`E_k = log(2)`).
- `dwell_mode`:
  - `:stratified` — base-2 van der Corput quantiles `ϕ_2(i)` for primary single-stage dwells paired with independent Farey-safe `√p` Kronecker/Weyl low-discrepancy sequences across competing risks, multi-stage hops, and auxiliary lanes (preserving full dispersion without monotone-arc collapse).
  - `:mean` — replaces each dwell draw with `mean(d)`.
  - `:median` — replaces each dwell draw with `quantile(d, 0.5)`.
"""
struct DeterministicSellkeNoise <: AbstractSellkeNoise
    threshold_mode::Symbol
    dwell_mode::Symbol
    n_sus::Int
    seed_offset::UInt64
    class_n_sus::Vector{Int}
    function DeterministicSellkeNoise(threshold_mode::Symbol, dwell_mode::Symbol,
                                      n_sus::Integer, seed_offset::Integer = 0,
                                      class_n_sus::AbstractVector{<:Integer} = Int[])
        threshold_mode in (:harmonic, :midpoint, :median) ||
            throw(ArgumentError("threshold_mode must be :harmonic, :midpoint, or :median; got :$threshold_mode."))
        dwell_mode in (:stratified, :mean, :median) ||
            throw(ArgumentError("dwell_mode must be :stratified, :mean, or :median; got :$dwell_mode."))
        ns = Int(n_sus)
        ns >= 0 || throw(ArgumentError("n_sus must be >= 0; got $ns."))
        cns = Int[Int(x) for x in class_n_sus]
        all(>=(0), cns) || throw(ArgumentError("class_n_sus entries must be >= 0."))
        return new(threshold_mode, dwell_mode, ns, seed_offset % UInt64, cns)
    end
end

DeterministicSellkeNoise(; threshold_mode::Symbol = :harmonic,
                           dwell_mode::Symbol = :stratified,
                           n_sus::Integer = 0,
                           seed_offset::Integer = 0,
                           class_n_sus::AbstractVector{<:Integer} = Int[]) =
    DeterministicSellkeNoise(threshold_mode, dwell_mode, n_sus, seed_offset, class_n_sus)

next_replicate(noise::DeterministicSellkeNoise, rep::Integer) =
    DeterministicSellkeNoise(noise.threshold_mode, noise.dwell_mode, noise.n_sus,
                             (rep - 1) % UInt64, noise.class_n_sus)

@inline function _det_class_nsus(noise::DeterministicSellkeNoise, class_idx::Int)::Int
    if 1 <= class_idx <= length(noise.class_n_sus)
        return @inbounds noise.class_n_sus[class_idx]
    end
    return noise.n_sus
end

@inline _noise_seed(noise::DeterministicSellkeNoise)::UInt64 = noise.seed_offset
@inline _noise_replicate(::DeterministicSellkeNoise)::UInt64 = UInt64(1)

# Deterministic harmonic number difference H_N - H_{N - k} for 1 <= k <= N
@inline function _harmonic_threshold(k::Int, N::Int)::Float64
    acc = 0.0
    @inbounds for j in 1:k
        acc += 1.0 / Float64(N - j + 1)
    end
    return acc
end

@inline function _det_draw_index(entity_id::Integer, sub_id::Integer, step::Integer)::Int
    u_eid = UInt64(entity_id)
    lo = u_eid & 0x0000_ffff_ffff_ffff
    cls = u_eid >> 48
    s = UInt64(max(0, Int(step) - 1))
    sub = UInt64(max(0, Int(sub_id)))
    (lo < (UInt64(1) << 28)) ||
        throw(ArgumentError("_det_draw_index: entity local ID $lo exceeds 28-bit limit ($(1 << 28))."))
    (cls < (UInt64(1) << 15)) ||
        throw(ArgumentError("_det_draw_index: entity class $cls exceeds 15-bit limit ($(1 << 15))."))
    (s < (UInt64(1) << 8)) ||
        throw(ArgumentError("_det_draw_index: stage index $(s + 1) exceeds 8-bit limit ($(1 << 8))."))
    (sub < (UInt64(1) << 11)) ||
        throw(ArgumentError("_det_draw_index: sub_id $sub exceeds 11-bit limit ($(1 << 11))."))
    # Bit-packed 62-bit injective layout:
    #   bits  0..27 : lo  (28 bits, up to 268M agents per class; preserves exact 1-based van der Corput order!)
    #   bits 28..42 : cls (15 bits, up to 32,767 classes)
    #   bits 43..50 : s   (8 bits, up to 256 stages)
    #   bits 51..61 : sub (11 bits, up to 2048 sub-IDs including 1000+ external exits)
    #   bit  62     : sentinel for (cls=0, lo=0, sub=0, s=0) so index is always >= 1
    tag = (sub << 23) | (s << 15) | cls
    if tag == 0 && lo == 0
        return Int(UInt64(1) << 62)
    end
    return Int((tag << 28) | lo)
end

@inline function philox_word(noise::DeterministicSellkeNoise, lane::UInt64,
                             entity_id::UInt64, sub_id::UInt64, step::Integer)::UInt64
    # Deterministic full-64-bit word (SplitMix64 finalizer avoids zeroed low bits in draw_permutation)
    u = draw_uniform(noise, lane, entity_id, sub_id, step)
    x = UInt64(floor(clamp(u, 0.0, 1.0 - 2.220446049250313e-16) * 4503599627370496.0)) ⊻
        (lane * 0x9e3779b97f4a7c15) ⊻ (entity_id * 0xbf58476d1ce4e5b9) ⊻
        (sub_id * 0x94d049bb133111eb) ⊻ UInt64(step)
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    return x ⊻ (x >> 31)
end

# 64 distinct prime square-root Weyl multipliers α_k = frac(√p_k) filtered away from
# 0, 1/3, 1/2, 2/3, 1: linearly independent over ℚ (Besicovitch's theorem) and uniformly
# stratified on (0, 1) even for tiny prefixes N = 5..100 (zero high-prime arc collapse).
const _DET_WEYL_ALPHAS = let
    alphas = Float64[]
    p = 2
    while length(alphas) < 64
        is_p = true
        d = 2
        while d * d <= p
            if p % d == 0
                is_p = false
                break
            end
            d += 1
        end
        if is_p
            α = sqrt(Float64(p))
            α -= floor(α)
            if 0.23 <= α <= 0.77 && abs(α - 0.5) >= 0.05 &&
               abs(α - 1.0 / 3.0) >= 0.03 && abs(α - 2.0 / 3.0) >= 0.03
                push!(alphas, α)
            end
        end
        p += 1
    end
    Tuple(alphas)
end

@inline function _det_cp_shift(tag1::UInt64, tag2::UInt64, tag3::UInt64, seed_offset::UInt64)::Float64
    if tag1 == UInt64(0) && tag2 == UInt64(0) && tag3 == UInt64(0) && seed_offset == UInt64(0)
        return 0.0
    end
    x = (tag1 * 0x9e3779b97f4a7c15) ⊻ (tag2 * 0xbf58476d1ce4e5b9) ⊻
        (tag3 * 0x94d049bb133111eb) ⊻ (seed_offset * 0x517cc1b727220a95) ⊻ 0x243f6a8885a308d3
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    x = x ⊻ (x >> 31)
    return Float64(x >> 11) * 1.1102230246251565e-16
end

@inline function draw_uniform(noise::DeterministicSellkeNoise, lane::UInt64,
                              entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    u_eid = entity_id isa UInt64 ? entity_id : reinterpret(UInt64, Int64(entity_id))
    lo = Int(u_eid & 0x0000_ffff_ffff_ffff)
    cls = Int(u_eid >> 48)
    s = Int(step)
    sub_key = sub_id isa UInt64 ? sub_id : reinterpret(UInt64, Int64(sub_id))
    sub = sub_key <= UInt64(typemax(Int)) ? Int(sub_key) : -1
    sub_slot = sub >= 1000 ? (17 + (sub - 1000)) : (sub >= 0 ? sub : Int(sub_key & UInt64(63)))
    stage_idx = max(0, s - 1)
    n_a = length(_DET_WEYL_ALPHAS)

    # Separate sequence index (unbounded Int >= 1) from low-discrepancy coordinate so:
    # (1) primary single-dwell SIR (LANE_DWELL, sub=0, stage=0) keeps exact base-2 van der Corput;
    # (2) other coordinates cycle through 64 Farey-safe √p Weyl generators (stratified even for
    #     small N and jointly independent across distinct generator slots, with zero >256-step cap).
    seq_idx = 1
    dim = 1
    shift = 0.0
    use_vdc2 = false
    if lane == LANE_DWELL
        seq_idx = lo >= 1 ? lo : max(1, s)
        dim = 1 + ((sub_slot + 5 * stage_idx) % 32)
        use_vdc2 = (dim == 1 && sub == 0)
        shift = _det_cp_shift(UInt64(cls), sub_key, UInt64(stage_idx), noise.seed_offset)
    elseif lane == LANE_BRANCH
        seq_idx = lo >= 1 ? lo : max(1, s)
        dim = 33 + ((sub_slot + 4 * stage_idx) % 8)
        shift = _det_cp_shift(UInt64(cls), sub_key, UInt64(stage_idx), noise.seed_offset ⊻ UInt64(1))
    elseif lane == LANE_HET_INF
        seq_idx = lo >= 1 ? lo : max(1, s)
        dim = 41 + ((sub_slot + stage_idx) % 4)
        shift = _det_cp_shift(UInt64(cls), sub_key, UInt64(stage_idx), noise.seed_offset ⊻ UInt64(2))
    elseif lane == LANE_INIT
        seq_idx = lo >= 1 ? lo : max(1, s)
        dim = 45 + ((sub_slot + stage_idx) % 4)
        shift = _det_cp_shift(UInt64(cls), sub_key, UInt64(stage_idx), noise.seed_offset ⊻ UInt64(3))
    elseif lane == LANE_THRESH
        seq_idx = lo >= 1 ? lo : max(1, s)
        dim = 49 + ((sub_slot + stage_idx) % 4)
        shift = _det_cp_shift(UInt64(cls), sub_key, UInt64(stage_idx), noise.seed_offset ⊻ UInt64(4))
    elseif lane == LANE_DONOR
        seq_idx = lo >= 1 ? lo : max(1, s)
        dim = 53 + ((sub_slot + stage_idx) % 4)
        shift = _det_cp_shift(UInt64(cls), sub_key, UInt64(stage_idx), noise.seed_offset ⊻ UInt64(5))
    elseif lane == LANE_Q_IND
        # Single-population callers (waning/lowrank) pass agent index in `lo >= 1` with `s == 1`
        # and empty `class_n_sus`; per-agent multi-class pools supply non-empty `class_n_sus`.
        is_legacy_lo = isempty(noise.class_n_sus) && s == 1 && lo >= 1
        seq_idx = is_legacy_lo ? lo : max(1, s)
        dim = 1 + ((8 + sub_slot) % n_a)
        shift_tag = is_legacy_lo ? UInt64(cls) : u_eid
        shift = _det_cp_shift(shift_tag, sub_key, lane, noise.seed_offset)
    elseif lane == LANE_Q_ORD
        seq_idx = max(1, s)
        dim = 1 + ((16 + sub_slot) % n_a)
        shift = _det_cp_shift(u_eid, sub_key, lane, noise.seed_offset)
    elseif lane == LANE_HET_SUS
        is_legacy_lo = isempty(noise.class_n_sus) && sub == 0 && s == 1 && lo >= 1
        seq_idx = is_legacy_lo ? lo : max(1, s)
        dim = 57 + (sub_slot % 2)
        shift_tag = is_legacy_lo ? UInt64(cls) : u_eid
        shift = _det_cp_shift(shift_tag, sub_key, lane, noise.seed_offset)
    elseif lane == LANE_PERM
        seq_idx = max(1, s)
        dim = 59
        shift = _det_cp_shift(u_eid, sub_key, lane, noise.seed_offset)
    elseif lane == LANE_REENTRY
        is_legacy_lo = isempty(noise.class_n_sus) && s == 1 && lo >= 1
        seq_idx = is_legacy_lo ? lo : max(1, s)
        dim = 60
        shift_tag = is_legacy_lo ? UInt64(cls) : u_eid
        shift = _det_cp_shift(shift_tag, sub_key, lane, noise.seed_offset)
    elseif lane == LANE_CHANNEL
        seq_idx = max(1, s)
        dim = 61
        shift = _det_cp_shift(u_eid, sub_key, lane, noise.seed_offset)
    elseif lane == LANE_CARRY
        seq_idx = max(1, s)
        dim = 62
        shift = _det_cp_shift(u_eid, sub_key, lane, noise.seed_offset)
    elseif lane == LANE_PULSE
        seq_idx = max(1, s)
        dim = 63
        shift = _det_cp_shift(u_eid, sub_key, lane, noise.seed_offset)
    elseif LANE_OBS_CAPTURE <= lane <= LANE_OBS_TEST
        # Dedicated observation lanes (ADR-011 / E12 / E17 / F08): assign distinct irrationally
        # independent √p Weyl coordinates per cell (`stage_idx`) while preserving EVERY bit of
        # signed cohort indices (including negative cohorts k < 0) and high 16-bit packed entity
        # classes (`cls = u_eid >> 48`). Fall back to full-key Philox beyond 64 lags or huge indices.
        k_signed = reinterpret(Int64, u_eid)
        is_neg_signed = (cls == 0xffff) && (k_signed < 0) && (k_signed > -Int64(1) << 36)
        is_small_pos  = (cls != 0xffff) && (lo < (Int(1) << 36))
        if stage_idx >= n_a || (!is_neg_signed && !is_small_pos)
            w = philox4x64_10(lane, u_eid, sub_key, UInt64(stage_idx),
                              noise.seed_offset ⊻ 0x243f6a8885a308d3, UInt64(1))[1]
            return uniform53(w)
        end
        seq_idx = is_neg_signed ? Int(-k_signed) : (lo + 1)
        cls_tag = is_neg_signed ? UInt64(0xffff) : UInt64(cls)
        dim = 1 + Int(((lane - LANE_OBS_CAPTURE) * UInt64(11) + UInt64(stage_idx)) % UInt64(n_a))
        shift = _det_cp_shift(sub_key ⊻ (cls_tag * 0xbf58476d1ce4e5b9),
                              UInt64(stage_idx) ⊻ (cls_tag << 32),
                              lane,
                              noise.seed_offset ⊻ 0x9e3779b97f4a7c15)
    else
        seq_idx = max(1, s)
        dim = 64
        shift = _det_cp_shift(u_eid, sub_key, lane, noise.seed_offset)
    end
    u = if use_vdc2
        van_der_corput(seq_idx, 2)
    else
        α = @inbounds _DET_WEYL_ALPHAS[dim]
        x = Float64(seq_idx) * α
        x - floor(x)
    end
    if shift != 0.0
        u = u + shift
        if u >= 1.0
            u -= 1.0
        end
    end
    return clamp(u, 2.220446049250313e-16, 1.0 - 2.220446049250313e-16)
end

@inline function draw_exp(noise::DeterministicSellkeNoise, lane::UInt64,
                          entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    if lane == LANE_Q_ORD
        if noise.threshold_mode === :harmonic
            return 1.0
        elseif noise.threshold_mode === :median
            return 0.6931471805599453  # log(2)
        else # :midpoint
            k = Int(step)
            c_idx = Int(UInt64(entity_id) & 0x0000_ffff_ffff_ffff)
            S0 = _det_class_nsus(noise, c_idx)
            if S0 >= 1 && 1 <= k <= S0
                if k <= 1
                    dq = -log1p(-0.5 / Float64(S0))
                else
                    dq = log1p(1.0 / (Float64(S0 - k) + 0.5))
                end
                return Float64(S0 - k + 1) * dq
            end
            # Fallback for open populations / unknown n_sus: stratified van der Corput quantiles
            u = draw_uniform(noise, LANE_Q_ORD, entity_id, sub_id, step)
            return -log1p(-u)
        end
    elseif lane == LANE_Q_IND
        # Use closed-form expected/midpoint thresholds only for the primary exit group (sub_id == 0);
        # secondary competing driven exit groups (sub_id > 0, e.g. vaccination/death) use
        # independent Halton-stratified Exp(1) draws so clocks never collapse onto identical thresholds.
        if Int(sub_id) == 0
            lo = Int(UInt64(entity_id) & 0x0000_ffff_ffff_ffff)
            s = Int(step)
            has_cls_vec = !isempty(noise.class_n_sus)
            if has_cls_vec && 1 <= lo <= length(noise.class_n_sus) && s >= 1
                k = s
                S0 = @inbounds noise.class_n_sus[lo]
            elseif has_cls_vec && length(noise.class_n_sus) == 1 && s == 1 && 1 <= lo <= noise.class_n_sus[1]
                k = lo
                S0 = @inbounds noise.class_n_sus[1]
            elseif !has_cls_vec && lo == 1 && s >= 1
                k = s
                S0 = noise.n_sus
            elseif !has_cls_vec && s == 1 && lo >= 1
                k = lo
                S0 = noise.n_sus
            else
                k = 0
                S0 = 0
            end
            if S0 >= 1 && 1 <= k <= S0
                if noise.threshold_mode === :harmonic
                    return _harmonic_threshold(k, S0)
                elseif noise.threshold_mode === :median
                    return 0.6931471805599453 * _harmonic_threshold(k, S0)
                else # :midpoint
                    rem_k = Float64(S0 - k) + 0.5
                    if k > S0 ÷ 2
                        return log(Float64(S0)) - log(rem_k)
                    else
                        u = (Float64(k) - 0.5) / Float64(S0)
                        return -log1p(-u)
                    end
                end
            end
        end
        # Injective stratified fallback (distinct Halton prime per sub_id)
        u = draw_uniform(noise, LANE_Q_IND, entity_id, sub_id, step)
        return -log1p(-u)
    elseif lane == LANE_DWELL
        if noise.dwell_mode === :mean
            return 1.0
        elseif noise.dwell_mode === :median
            return 0.6931471805599453  # log(2) = median(Exp(1))
        else # :stratified
            u = draw_uniform(noise, LANE_DWELL, entity_id, sub_id, step)
            return -log1p(-u)
        end
    else
        u = draw_uniform(noise, lane, entity_id, sub_id, step)
        return -log1p(-u)
    end
end

@inline function draw_dwell(noise::DeterministicSellkeNoise, d::UnivariateDistribution,
                            entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    if d isa Dirac
        return _validate_nonneg_dwell(Float64(d.value), d)
    end
    if noise.dwell_mode === :mean
        m = _dist_mean_safe(d)
        isfinite(m) || throw(DomainError(m, "Distribution `$d` does not have a finite mean for dwell_mode = :mean."))
        return _validate_nonneg_dwell(m, d)
    elseif noise.dwell_mode === :median
        return _validate_nonneg_dwell(_safe_quantile(d, 0.5), d)
    else # :stratified (van der Corput base 2)
        u = draw_uniform(noise, LANE_DWELL, entity_id, sub_id, step)
        e = -log1p(-u)
        if d isa Exponential
            return Float64(scale(d)) * e
        end
        return _inv_dwell(d, e, u)
    end
end

"""
    QMCSellkeNoise(replicate::Integer; shift_seed::Integer = 0, max_qmc_dim::Integer = 32)

Quasi-Monte Carlo (QMC) Sellke noise tape driving the leading `max_qmc_dim` high-impact
coordinates (early threshold spacings and early infectious durations) with Halton
low-discrepancy points, optionally randomized via a Cranley–Patterson shift (`shift_seed != 0`)
for exact unbiasedness and shift-based confidence intervals. Deep tail coordinates beyond
`max_qmc_dim` seamlessly fall back to Philox4x64.
"""
struct QMCSellkeNoise <: AbstractSellkeNoise
    replicate::UInt64
    shift_seed::UInt64
    max_qmc_dim::Int
    n_founders::Int
    dwell_sub::Int
    n_classes::Int
    function QMCSellkeNoise(replicate::Integer, shift_seed::Integer,
                            max_qmc_dim::Integer = 32,
                            n_founders::Integer = 0,
                            dwell_sub::Integer = -1,
                            n_classes::Integer = 1)
        rep = Int(replicate)
        rep >= 1 || throw(ArgumentError("QMCSellkeNoise replicate must be >= 1; got $rep."))
        md = clamp(Int(max_qmc_dim), 1, length(_QMC_PRIMES))
        nf = Int(n_founders)
        nf >= 0 || throw(ArgumentError("n_founders must be >= 0; got $nf."))
        nc = max(1, Int(n_classes))
        return new(UInt64(rep), shift_seed % UInt64, md, nf, Int(dwell_sub), nc)
    end
end

QMCSellkeNoise(replicate::Integer; shift_seed::Integer = 0,
               max_qmc_dim::Integer = 32, n_founders::Integer = 0,
               dwell_sub::Integer = -1, n_classes::Integer = 1) =
    QMCSellkeNoise(replicate, shift_seed, max_qmc_dim, n_founders, dwell_sub, n_classes)

QMCSellkeNoise(; replicate::Integer = 1, shift_seed::Integer = 0,
                 max_qmc_dim::Integer = 32, n_founders::Integer = 0,
                 dwell_sub::Integer = -1, n_classes::Integer = 1) =
    QMCSellkeNoise(replicate, shift_seed, max_qmc_dim, n_founders, dwell_sub, n_classes)

next_replicate(noise::QMCSellkeNoise, rep::Integer) =
    QMCSellkeNoise(rep, noise.shift_seed, noise.max_qmc_dim, noise.n_founders,
                   noise.dwell_sub, noise.n_classes)

@inline _noise_seed(noise::QMCSellkeNoise)::UInt64 = noise.shift_seed
@inline _noise_replicate(noise::QMCSellkeNoise)::UInt64 = noise.replicate

@inline function _qmc_coord(noise::QMCSellkeNoise, lane::UInt64, entity_id::Integer,
                            sub_id::Integer, step::Integer)::Int
    (lane == LANE_Q_ORD || lane == LANE_Q_IND || lane == LANE_DWELL) || return 0
    u_eid = entity_id isa UInt64 ? entity_id : reinterpret(UInt64, Int64(entity_id))
    lo = Int(u_eid & 0x0000_ffff_ffff_ffff)
    cls = Int(u_eid >> 48)
    s = Int(step)
    sub_u64 = sub_id isa UInt64 ? sub_id : reinterpret(UInt64, Int64(sub_id))
    sub_u64 <= UInt64(typemax(Int)) || return 0
    sub = Int(sub_u64)
    max_dim = noise.max_qmc_dim
    nc = noise.n_classes
    if lane == LANE_Q_ORD && cls == 0 && sub == 0 && 1 <= lo <= nc && s >= 1
        # Interleave early thresholds across all classes injectively (no class >= 2 aliasing)
        k = (s - 1) * nc + lo
        d = 2 * k - 1
        return d <= max_dim ? d : 0
    elseif lane == LANE_Q_IND && sub == 0 && cls == 0
        k = if nc == 1
            if lo == 1 && s == 1
                1
            elseif lo == 1 && s >= 2
                2 * s - 2
            elseif s == 1 && lo >= 2
                2 * lo - 1
            else
                0
            end
        else
            (1 <= lo <= nc && s >= 1) ? ((s - 1) * nc + lo) : 0
        end
        if k >= 1
            d = 2 * k - 1
            return d <= max_dim ? d : 0
        end
    elseif lane == LANE_DWELL && s == 1 && lo >= 1
        # Injective agent slot across founders (cls == 0) and secondary infectees (1 <= cls <= nc)
        agent_slot = if noise.n_founders > 0
            if cls == 0 && lo <= noise.n_founders
                lo
            elseif 1 <= cls <= nc
                noise.n_founders + (lo - 1) * nc + cls
            else
                0
            end
        else
            if cls == 0
                2 * lo - 1
            elseif 1 <= cls <= nc
                2 * ((lo - 1) * nc + cls)
            else
                0
            end
        end
        agent_slot <= 0 && return 0
        if noise.dwell_sub >= 0
            # Model-aware single primary sub_id (0 for Markov/branching, 1 for competing)
            sub == noise.dwell_sub || return 0
            d = 2 * agent_slot
            return d <= max_dim ? d : 0
        else
            # Generic constructor: keep sub == 0 and sub == 1 strictly disjoint
            slot2 = if sub == 0
                2 * agent_slot - 1
            elseif sub == 1
                2 * agent_slot
            else
                0
            end
            slot2 <= 0 && return 0
            d = 2 * slot2
            return d <= max_dim ? d : 0
        end
    end
    return 0
end

@inline function philox_word(noise::QMCSellkeNoise, lane::UInt64,
                             entity_id::UInt64, sub_id::UInt64, step::Integer)::UInt64
    k0 = noise.shift_seed == UInt64(0) ? 0x517cc1b727220a95 : noise.shift_seed
    s0 = UInt64(step - 1)
    block = s0 >> 2
    word_idx = Int(s0 & UInt64(3)) + 1
    w = philox4x64_10(lane, entity_id, sub_id, block, k0, noise.replicate)
    return @inbounds w[word_idx]
end

@inline function draw_uniform(noise::QMCSellkeNoise, lane::UInt64,
                              entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    d = _qmc_coord(noise, lane, entity_id, sub_id, step)
    if d > 0
        x = halton_point(Int(noise.replicate), d)
        if noise.shift_seed != UInt64(0)
            sw = philox4x64_10(UInt64(d), UInt64(0), UInt64(0), UInt64(0), noise.shift_seed, UInt64(0))[1]
            shift = uniform53(sw)
            x += shift
            if x >= 1.0
                x -= 1.0
            end
        end
        return clamp(x, 2.220446049250313e-16, 1.0 - 2.220446049250313e-16)
    end
    w = philox_word(noise, lane, UInt64(entity_id), UInt64(sub_id), step)
    return uniform53(w)
end
