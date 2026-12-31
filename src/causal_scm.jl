# ===========================================================================
# Sellke Structural Causal Models (ADR-015):
#   1. Exact Zero-Rejection Sellke Threshold Bridge (Log-Space Binomial FFBS)
#      & AbductedSellkeNoise
#   2. Rung-3 Abduction–Action–Prediction:
#        - abduct_final_size (exact / noisy final size, fixed or uncertain θ)
#        - abduct_timeseries (adaptively tempered NCP-SMC returning latent worlds)
#        - abduct_network_trajectory (exact per-node network/household abduction)
#        - counterfactual_replay (posterior counterfactual evaluation & PN)
#   3. Exact Finite-Population Mechanistic Direct vs. Indirect (Herd-Immunity)
#      Interference Decomposition (decompose_direct_indirect)
#   4. Probabilities of Causation (PN, PS, PNS), Tian–Pearl Partial-Identification
#      Bounds & SCM Coupling-Sensitivity Audit (probabilities_of_causation,
#      causal_coupling_audit)
# ===========================================================================

# ---------------------------------------------------------------------------
# 1. Exact Zero-Rejection Sellke Threshold Bridge (Log-Space Binomial FFBS)
# ---------------------------------------------------------------------------

@inline function _scm_logsumexp(xs::AbstractVector{Float64})::Float64
    isempty(xs) && return -Inf
    m = maximum(xs)
    !isfinite(m) && return m
    s = 0.0
    @inbounds for x in xs
        if isfinite(x)
            s += exp(x - m)
        end
    end
    return m + log(s)
end

# Exact tail-safe sampler for X ~ Truncated(Exp(1), a, b) with 0 <= a <= b < Inf
@inline function _sample_truncated_exp(rng::AbstractRNG, a::Float64, b::Float64)::Float64
    (a >= b) && return a
    Δ = b - a
    if isinf(Δ)
        return a - log1p(-rand(rng))
    end
    # Open-interval uniform u ∈ (0, 1)
    u = clamp(rand(rng), nextfloat(0.0), prevfloat(1.0))
    x = if Δ <= 1.0
        p = -expm1(-Δ)
        -log1p(-u * p)
    else
        # u_comp = 1 - u avoids cancellation near u -> 1
        u_comp = 1.0 - u
        -log(u_comp + u * exp(-Δ))
    end
    q = a + x
    return min(b, max(a, q))
end

# Validate non-decreasing cumulative hazard sequence L[1..m] (where L[k+1] = L_k for k=0..m-1)
function _validate_hazard_seq(H::AbstractVector{<:Real})::Vector{Float64}
    k = length(H)
    out = Vector{Float64}(undef, k)
    prev = 0.0
    @inbounds for j in 1:k
        hj = Float64(H[j])
        (isfinite(hj) && hj >= 0.0) ||
            throw(ArgumentError("Cumulative hazard values must be finite and >= 0; got $hj at index $j."))
        if hj < prev - 1e-12 * max(1.0, prev)
            throw(ArgumentError("Cumulative hazard sequence must be non-decreasing; got H[$j]=$hj < H[$(j-1)]=$prev."))
        end
        hj = max(hj, prev)
        out[j] = hj
        prev = hj
    end
    return out
end

# Internal forward Binomial-interval DP table for exact final-size probabilities:
# Given H_steps[1..z] = [L_0, L_1, ..., L_{z-1}], computes the lower-triangular table
# lp_table[j][r] = log P(N(H_1) >= 1, ..., N(H_j) >= j, N(H_j) = r) for 1 <= j <= z, j <= r <= z.
# Returns (lp_table, H_seq) where lp_table[j] has length z - j + 1 indexed by (r - j + 1).
function _bridge_forward_dp(H_steps::Vector{Float64}, n_sus::Int)
    z = length(H_steps)
    lp_table = Vector{Vector{Float64}}(undef, z)
    z == 0 && return lp_table

    # j = 1: r ∈ 1:z starting from r_prev = 0 at H_0 = 0
    H1 = H_steps[1]
    row1 = fill(-Inf, z)
    if H1 > 0.0
        p1 = -expm1(-H1)
        logp1 = H1 > 1.0 ? log1p(-exp(-H1)) : log(p1)
        logq1 = -H1
        @inbounds for r in 1:z
            row1[r] = _logbinom_pmf(n_sus, r, logp1, logq1)
        end
    end
    lp_table[1] = row1

    @inbounds for j in 2:z
        prev_row = lp_table[j - 1]
        cur_row = fill(-Inf, z - j + 1)
        dH = H_steps[j] - H_steps[j - 1]
        if dH <= 0.0
            # Zero hazard increment: d = 0 deterministically, so r = r_prev >= j
            for r in j:z
                cur_row[r - j + 1] = prev_row[r - (j - 1) + 1]
            end
        else
            pj = -expm1(-dH)
            logpj = dH > 1.0 ? log1p(-exp(-dH)) : log(pj)
            logqj = -dH
            for r_prev in (j - 1):z
                base_lp = prev_row[r_prev - (j - 1) + 1]
                isfinite(base_lp) || continue
                m = n_sus - r_prev
                r_lo = max(j, r_prev)
                for r in r_lo:z
                    d = r - r_prev
                    val = base_lp + _logbinom_pmf(m, d, logpj, logqj)
                    idx = r - j + 1
                    cur_row[idx] = _logaddexp(cur_row[idx], val)
                end
            end
        end
        lp_table[j] = cur_row
    end
    return lp_table
end

"""
    sellke_bridge_logprob(H_steps::AbstractVector{<:Real}, H_stop::Real, n_sus::Integer) -> Float64

Exact strictly-nonnegative log-probability
`log P(Q_(1) <= H_steps[1], ..., Q_(z) <= H_steps[z], Q_(z+1) > H_stop)`
for the order statistics of `n_sus` i.i.d. `Exp(1)` Sellke thresholds, where
`z = length(H_steps)` and `0 <= H_steps[1] <= ... <= H_steps[z] <= H_stop`.

Uses an `O(z^3)` log-space Binomial interval dynamic program with zero
alternating-sign cancellation (exact even for tail probabilities down to `1e-300`).
"""
function sellke_bridge_logprob(H_steps::AbstractVector{<:Real}, H_stop::Real,
                               n_sus::Integer)::Float64
    nf = Int(n_sus)
    nf >= 0 || throw(ArgumentError("n_sus must be >= 0; got $nf."))
    z = length(H_steps)
    z > nf && return -Inf
    Hs = Float64(H_stop)
    (isfinite(Hs) && Hs >= 0.0) ||
        throw(ArgumentError("H_stop must be finite and >= 0; got $H_stop."))
    if z == 0
        return -Float64(nf) * Hs
    end
    H_seq = _validate_hazard_seq(H_steps)
    if Hs < H_seq[end] - 1e-12 * max(1.0, H_seq[end])
        throw(ArgumentError("H_stop ($Hs) must be >= H_steps[end] ($(H_seq[end]))."))
    end
    Hs = max(Hs, H_seq[end])
    H_seq[1] == 0.0 && return -Inf

    lp_table = _bridge_forward_dp(H_seq, nf)
    lp_zz = lp_table[z][1]  # r = z at index (z - z + 1) = 1
    isfinite(lp_zz) || return -Inf
    surv_gap = Hs - H_seq[z]
    return min(0.0, lp_zz - Float64(nf - z) * surv_gap)
end

"""
    sellke_bridge_pmf(L_seq::AbstractVector{<:Real}, n_sus::Integer) -> Vector{Float64}

Compute the exact log-PMF vector `logp[z + 1] = log P(Z = z | L_seq)` for all
`z = 0, 1, ..., n_sus` in a single `O(n_sus^3)` forward DP pass, where
`L_seq[k + 1] = L_k` is the cumulative force of infection after `k` secondary infections
(`length(L_seq) == n_sus + 1`, non-decreasing).

The exponentiated entries sum to `1.0` to machine precision.
"""
function sellke_bridge_pmf(L_seq::AbstractVector{<:Real}, n_sus::Integer)::Vector{Float64}
    nf = Int(n_sus)
    nf >= 0 || throw(ArgumentError("n_sus must be >= 0; got $nf."))
    length(L_seq) == nf + 1 ||
        throw(ArgumentError("sellke_bridge_pmf requires length(L_seq) == n_sus + 1 ($(nf + 1)); got $(length(L_seq))."))
    Ls = _validate_hazard_seq(L_seq)
    logp = fill(-Inf, nf + 1)
    logp[1] = -Float64(nf) * Ls[1]
    nf == 0 && return logp
    Ls[1] == 0.0 && return logp

    # Forward DP with H_steps = Ls[1:nf]
    H_steps = Ls[1:nf]
    lp_table = _bridge_forward_dp(H_steps, nf)
    @inbounds for z in 1:nf
        lp_zz = lp_table[z][1]
        if isfinite(lp_zz)
            surv_gap = Ls[z + 1] - Ls[z]
            logp[z + 1] = min(0.0, lp_zz - Float64(nf - z) * surv_gap)
        end
    end
    return logp
end

# Backward sample exact order statistics Q_(1) <= ... <= Q_(n_sus) given an already-computed
# forward DP table `lp_table` (with at least `z` rows) and `H_steps[1:z]`, `H_stop`.
function _bridge_backward_sample(lp_table::Vector{Vector{Float64}},
                                 H_steps::Vector{Float64},
                                 H_stop::Float64,
                                 z::Int,
                                 n_sus::Int,
                                 rng::AbstractRNG)::Vector{Float64}
    Q_ord = Vector{Float64}(undef, n_sus)
    if z > 0
        # Backward sample interval counts d[1..z]
        counts = zeros(Int, z)
        r = z
        buf_lw = Vector{Float64}(undef, z)
        for j in z:-1:2
            dH = H_steps[j] - H_steps[j - 1]
            if dH <= 0.0
                counts[j] = 0
                continue
            end
            pj = -expm1(-dH)
            logpj = dH > 1.0 ? log1p(-exp(-dH)) : log(pj)
            logqj = -dH
            prev_row = lp_table[j - 1]
            n_cand = r - (j - 1) + 1
            lmax = -Inf
            @inbounds for idx in 1:n_cand
                r_prev = (j - 1) + idx - 1
                base_lp = prev_row[r_prev - (j - 1) + 1]
                lw = isfinite(base_lp) ? (base_lp + _logbinom_pmf(n_sus - r_prev, r - r_prev, logpj, logqj)) : -Inf
                buf_lw[idx] = lw
                if lw > lmax
                    lmax = lw
                end
            end
            isfinite(lmax) ||
                throw(ErrorException("sellke_bridge backward sampling encountered zero-probability state at step j=$j, r=$r."))
            tot = 0.0
            @inbounds for idx in 1:n_cand
                w = isfinite(buf_lw[idx]) ? exp(buf_lw[idx] - lmax) : 0.0
                buf_lw[idx] = w
                tot += w
            end
            u = rand(rng) * tot
            acc = 0.0
            chosen_prev = r
            @inbounds for idx in 1:n_cand
                acc += buf_lw[idx]
                if u <= acc || idx == n_cand
                    chosen_prev = (j - 1) + idx - 1
                    break
                end
            end
            counts[j] = r - chosen_prev
            r = chosen_prev
        end
        counts[1] = r

        # Draw exact sorted Truncated-Exp(1) thresholds inside each interval (H_{j-1}, H_j]
        cursor = 0
        @inbounds for j in 1:z
            dj = counts[j]
            dj == 0 && continue
            lo = j == 1 ? 0.0 : H_steps[j - 1]
            hi = H_steps[j]
            start_i = cursor + 1
            for _ in 1:dj
                cursor += 1
                Q_ord[cursor] = _sample_truncated_exp(rng, lo, hi)
            end
            if dj > 1
                sort!(view(Q_ord, start_i:cursor))
            end
        end
    end

    # Remaining n_sus - z survivors: i.i.d. H_stop + Exp(1), sorted
    n_surv = n_sus - z
    if n_surv > 0
        start_s = z + 1
        @inbounds for i in start_s:n_sus
            u = clamp(rand(rng), nextfloat(0.0), prevfloat(1.0))
            Q_ord[i] = H_stop - log1p(-u)
        end
        if n_surv > 1
            sort!(view(Q_ord, start_s:n_sus))
        end
    end
    return Q_ord
end

"""
    sample_sellke_bridge_thresholds(H_steps::AbstractVector{<:Real}, H_stop::Real,
                                    n_sus::Integer; rng::AbstractRNG = Random.default_rng())
        -> (Q_ord::Vector{Float64}, logprob::Float64)

Exact zero-rejection Forward-Filtering Backward-Sampling (FFBS) sampler for the
order statistics `Q_(1) <= ... <= Q_(n_sus)` of `n_sus` i.i.d. `Exp(1)` thresholds
conditioned on the exact Sellke final-size event:
`Q_(1) <= H_steps[1], ..., Q_(z) <= H_steps[z], Q_(z+1) > H_stop`.

Returns `(Q_ord, logprob)` where `logprob` equals `sellke_bridge_logprob(H_steps, H_stop, n_sus)`.
"""
function sample_sellke_bridge_thresholds(H_steps::AbstractVector{<:Real},
                                         H_stop::Real,
                                         n_sus::Integer;
                                         rng::AbstractRNG = Random.default_rng())
    nf = Int(n_sus)
    nf >= 0 || throw(ArgumentError("n_sus must be >= 0; got $nf."))
    z = length(H_steps)
    z <= nf || throw(ArgumentError("length(H_steps)=$z cannot exceed n_sus=$nf."))
    Hs = Float64(H_stop)
    (isfinite(Hs) && Hs >= 0.0) ||
        throw(ArgumentError("H_stop must be finite and >= 0; got $H_stop."))

    if z == 0
        lp = -Float64(nf) * Hs
        Q_ord = _bridge_backward_sample(Vector{Float64}[], Float64[], Hs, 0, nf, rng)
        return (Q_ord = Q_ord, logprob = lp)
    end

    H_seq = _validate_hazard_seq(H_steps)
    if Hs < H_seq[end] - 1e-12 * max(1.0, H_seq[end])
        throw(ArgumentError("H_stop ($Hs) must be >= H_steps[end] ($(H_seq[end]))."))
    end
    Hs = max(Hs, H_seq[end])
    H_seq[1] > 0.0 ||
        throw(ArgumentError("Cannot sample z=$z >= 1 infections when H_steps[1] == 0.0 (zero probability event)."))

    lp_table = _bridge_forward_dp(H_seq, nf)
    lp_zz = lp_table[z][1]
    isfinite(lp_zz) ||
        throw(ArgumentError("Bridge event has zero probability for the given H_steps and H_stop."))
    logprob = min(0.0, lp_zz - Float64(nf - z) * (Hs - H_seq[z]))
    Q_ord = _bridge_backward_sample(lp_table, H_seq, Hs, z, nf, rng)
    return (Q_ord = Q_ord, logprob = logprob)
end

# Convert sorted Exp(1) order statistics Q_(1) <= ... <= Q_(n) to exact i.i.d. Rényi spacings
# E_k = (n - k + 1) * (Q_(k) - Q_(k - 1)) so SellkeOrderStat / SellkeFinalSize recover Q_(k).
function _order_stats_to_renyi_spacings(Q_ord::Vector{Float64})::Vector{Float64}
    n = length(Q_ord)
    E = Vector{Float64}(undef, n)
    prev = 0.0
    @inbounds for k in 1:n
        qk = Q_ord[k]
        dq = max(0.0, qk - prev)
        E[k] = Float64(n - k + 1) * dq
        prev = qk
    end
    return E
end

# Tail-safe negative log-survival E = -logccdf(d, val) for AbductedSellkeNoise dwell overrides
@inline function _dwell_to_exp_quantile(d::UnivariateDistribution, val::Float64)::Float64
    if d isa Dirac
        return 1.0
    elseif d isa Exponential
        sc = Float64(Distributions.scale(d))
        return sc > 0.0 ? max(nextfloat(0.0), val / sc) : nextfloat(0.0)
    elseif d isa Weibull
        α = Float64(Distributions.shape(d))
        θ = Float64(Distributions.scale(d))
        (val <= 0.0 || θ <= 0.0) && return nextfloat(0.0)
        return max(nextfloat(0.0), exp(α * (log(val) - log(θ))))
    else
        lcc = Float64(Distributions.logccdf(d, val))
        if isfinite(lcc) && lcc < 0.0
            return max(nextfloat(0.0), -lcc)
        end
        u = clamp(Float64(Distributions.cdf(d, val)), nextfloat(0.0), prevfloat(1.0))
        return max(nextfloat(0.0), -log1p(-u))
    end
end

# ---------------------------------------------------------------------------
# AbductedSellkeNoise <: AbstractSellkeNoise
# ---------------------------------------------------------------------------

"""
    AbductedSellkeNoise(q_ord, q_ind, dwell_exp, fallback)

Concrete [`AbstractSellkeNoise`](@ref) representing an abducted exogenous Sellke world:
- `q_ord::Vector{Float64}`: abducted Rényi threshold spacings for `LANE_Q_ORD`
  (used by `SellkeOrderStat`, `SellkeFinalSize`, and default `SellkeIndividual`/`SellkeHybrid`).
- `q_ind::Vector{Float64}`: abducted per-individual thresholds for `LANE_Q_IND`
  (used by `SellkeNetwork` and `force_per_agent = true` modes).
- `dwell_exp::Dict{Tuple{UInt64, Int, Int}, Float64}`: optional abducted negative
  log-survival quantiles `E = -log S(d)` for `LANE_DWELL` keyed by `(entity_id, sub_id, step)`,
  supporting exact factual replay AND comonotonic counterfactual replay under modified dwell laws.
- `fallback::SellkeNoise`: deterministic Philox4x64 tape supplying all unconditioned lanes.
"""
struct AbductedSellkeNoise <: AbstractSellkeNoise
    q_ord::Vector{Float64}
    q_ind::Vector{Float64}
    dwell_exp::Dict{Tuple{UInt64, Int, Int}, Float64}
    fallback::SellkeNoise
end

AbductedSellkeNoise(q_ord::AbstractVector{<:Real},
                    q_ind::AbstractVector{<:Real};
                    dwell_exp::Dict{Tuple{UInt64, Int, Int}, Float64} = Dict{Tuple{UInt64, Int, Int}, Float64}(),
                    fallback::SellkeNoise = SellkeNoise(1, 1)) =
    AbductedSellkeNoise(Float64.(collect(q_ord)), Float64.(collect(q_ind)), dwell_exp, fallback)

next_replicate(noise::AbductedSellkeNoise, rep::Integer) =
    AbductedSellkeNoise(noise.q_ord, noise.q_ind, noise.dwell_exp, next_replicate(noise.fallback, rep))

@inline _noise_seed(noise::AbductedSellkeNoise)::UInt64 = noise.fallback.seed
@inline _noise_replicate(noise::AbductedSellkeNoise)::UInt64 = noise.fallback.replicate

@inline function philox_word(noise::AbductedSellkeNoise, lane::UInt64,
                             entity_id::UInt64, sub_id::UInt64, step::Integer)::UInt64
    return philox_word(noise.fallback, lane, entity_id, sub_id, step)
end

@inline function draw_exp(noise::AbductedSellkeNoise, lane::UInt64,
                          entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    s = Int(step)
    if lane == LANE_Q_ORD && Int(sub_id) == 0 && 1 <= s <= length(noise.q_ord)
        return @inbounds noise.q_ord[s]
    elseif lane == LANE_Q_IND && Int(sub_id) == 0 && 1 <= s <= length(noise.q_ind)
        return @inbounds noise.q_ind[s]
    elseif lane == LANE_DWELL && !isempty(noise.dwell_exp)
        key = (UInt64(entity_id), Int(sub_id), s)
        e = get(noise.dwell_exp, key, -1.0)
        e >= 0.0 && return e
    end
    return draw_exp(noise.fallback, lane, entity_id, sub_id, step)
end

@inline function draw_uniform(noise::AbductedSellkeNoise, lane::UInt64,
                              entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    s = Int(step)
    if lane == LANE_Q_ORD && Int(sub_id) == 0 && 1 <= s <= length(noise.q_ord)
        e = @inbounds noise.q_ord[s]
        return clamp(-expm1(-e), nextfloat(0.0), prevfloat(1.0))
    elseif lane == LANE_Q_IND && Int(sub_id) == 0 && 1 <= s <= length(noise.q_ind)
        e = @inbounds noise.q_ind[s]
        return clamp(-expm1(-e), nextfloat(0.0), prevfloat(1.0))
    elseif lane == LANE_DWELL && !isempty(noise.dwell_exp)
        key = (UInt64(entity_id), Int(sub_id), s)
        e = get(noise.dwell_exp, key, -1.0)
        if e >= 0.0
            return clamp(-expm1(-e), nextfloat(0.0), prevfloat(1.0))
        end
    end
    return draw_uniform(noise.fallback, lane, entity_id, sub_id, step)
end

@inline function draw_dwell(noise::AbductedSellkeNoise, d::UnivariateDistribution,
                            entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    if d isa Dirac
        return _validate_nonneg_dwell(Float64(d.value), d)
    end
    if !isempty(noise.dwell_exp)
        key = (UInt64(entity_id), Int(sub_id), Int(step))
        e = get(noise.dwell_exp, key, -1.0)
        if e >= 0.0
            if d isa Exponential
                return Float64(Distributions.scale(d)) * e
            end
            u = clamp(-expm1(-e), nextfloat(0.0), prevfloat(1.0))
            return _inv_dwell(d, e, u)
        end
    end
    return draw_dwell(noise.fallback, d, entity_id, sub_id, step)
end

@inline function draw_from_dist(noise::AbductedSellkeNoise, lane::UInt64,
                                d::UnivariateDistribution,
                                entity_id::Integer, sub_id::Integer, step::Integer)::Float64
    if lane == LANE_DWELL
        return draw_dwell(noise, d, entity_id, sub_id, step)
    end
    return draw_from_dist(noise.fallback, lane, d, entity_id, sub_id, step)
end

# ---------------------------------------------------------------------------
# 2. Rung-3 Abduction–Action–Prediction
# ---------------------------------------------------------------------------

"""
    AbductedWorld

A single weighted posterior latent world `(noise, params, log_weight, factual_final_size)`:
- `noise::AbstractSellkeNoise`: replayable abducted exogenous noise (`AbductedSellkeNoise` or `GaussianSellkeNoise`).
- `params::Dict{Symbol, Float64}`: parameter values for this posterior particle.
- `log_weight::Float64`: unnormalized log importance weight (all equal after SMC resampling).
- `factual_final_size::Int`: realized factual final size (or `-1` if not computed during abduction).
"""
struct AbductedWorld
    noise::AbstractSellkeNoise
    params::Dict{Symbol, Float64}
    log_weight::Float64
    factual_final_size::Int
end

"""
    AbductionResult

Result of Rung-3 abduction (`abduct_final_size`, `abduct_timeseries`, or
`abduct_network_trajectory`):
- `worlds::Vector{AbductedWorld}`: weighted posterior latent worlds ready for `counterfactual_replay`.
- `weights::Vector{Float64}`: normalized posterior weights summing to `1.0`.
- `ess::Float64`: effective sample size `1 / sum(w^2)`.
- `log_evidence::Float64`: estimated log marginal likelihood `log P(Y_obs)`.
- `method::Symbol`: `:ffbs_bridge`, `:ncp_smc`, or `:network_bridge`.
- `param_names::Vector{Symbol}`: inferred parameter names (empty if fixed parameters).
- `param_samples::Matrix{Float64}`: `n_worlds × length(param_names)` parameter matrix.
- `base_prob::SellkeProblem`: reference factual problem used for abduction.
"""
struct AbductionResult
    worlds::Vector{AbductedWorld}
    weights::Vector{Float64}
    ess::Float64
    log_evidence::Float64
    method::Symbol
    param_names::Vector{Symbol}
    param_samples::Matrix{Float64}
    base_prob::SellkeProblem
end

function Base.show(io::IO, r::AbductionResult)
    print(io, "AbductionResult(method=:$(r.method), n_worlds=$(length(r.worlds)), ",
          "ESS=$(round(r.ess; digits=1)), log_evidence=$(round(r.log_evidence; digits=4)))")
end

"""
    Rung3CounterfactualResult

Posterior counterfactual distribution obtained by replaying abducted worlds under
a counterfactual intervention via [`counterfactual_replay`](@ref):
- `factual_mean`, `counterfactual_mean`, `effect_mean`: posterior-weighted means of
  `Y_fact`, `Y_cf`, and `Δ = Y_cf - Y_fact`.
- `effect_sd`: posterior-weighted standard deviation of `Δ`.
- `effect_ci95`: posterior-weighted 95% credible interval `(q025, q975)` for `Δ`.
- `prob_improved`: posterior probability `P(Y_cf < Y_fact | Y_obs)`.
- `prob_worsened`: posterior probability `P(Y_cf > Y_fact | Y_obs)`.
- `prob_prevented`: when `event_fn` is provided, posterior Probability of Necessity /
  prevention `P(E_cf == 0 | E_fact == 1, Y_obs)` (`NaN` if `event_fn === nothing` or `P(E_fact=1|Y_obs)==0`).
- `factual_values`, `counterfactual_values`, `effects`, `weights`: per-world values and posterior weights.
- `ess`: effective sample size of the abducted posterior.
"""
struct Rung3CounterfactualResult
    factual_mean::Float64
    counterfactual_mean::Float64
    effect_mean::Float64
    effect_sd::Float64
    effect_ci95::Tuple{Float64, Float64}
    prob_improved::Float64
    prob_worsened::Float64
    prob_prevented::Float64
    factual_values::Vector{Float64}
    counterfactual_values::Vector{Float64}
    effects::Vector{Float64}
    weights::Vector{Float64}
    ess::Float64
end

function Base.show(io::IO, r::Rung3CounterfactualResult)
    println(io, "Rung3CounterfactualResult (ESS=$(round(r.ess; digits=1)), n_worlds=$(length(r.weights)))")
    println(io, "  Factual posterior mean       : $(round(r.factual_mean; digits=4))")
    println(io, "  Counterfactual posterior mean: $(round(r.counterfactual_mean; digits=4))")
    println(io, "  Causal effect Δ = CF - Fact  : $(round(r.effect_mean; digits=4))  (SD=$(round(r.effect_sd; digits=4)), 95% CrI=[$(round(r.effect_ci95[1]; digits=4)), $(round(r.effect_ci95[2]; digits=4))])")
    println(io, "  P(improved | Y_obs)          : $(round(r.prob_improved; digits=4))")
    if isfinite(r.prob_prevented)
        println(io, "  P(prevented | E_fact=1, Y)   : $(round(r.prob_prevented; digits=4))")
    end
end

function _weighted_quantile(vals::Vector{Float64}, weights::Vector{Float64}, q::Float64)::Float64
    ord = sortperm(vals)
    acc = 0.0
    @inbounds for idx in ord
        acc += weights[idx]
        if acc >= q
            return vals[idx]
        end
    end
    return vals[ord[end]]
end

# Exact observation log-likelihood for a scalar final-size count Z given obs_model and y_obs
function _final_size_obs_loglik(obs_model, z::Int, y_obs::Real)::Float64
    if obs_model === nothing
        isinteger(y_obs) || throw(ArgumentError("Exact final-size y_obs must be an integer; got $y_obs."))
        return z == Int(y_obs) ? 0.0 : -Inf
    elseif obs_model isa Function
        return Float64(obs_model(z))
    elseif obs_model isa BinomialReporting
        isinteger(y_obs) || throw(ArgumentError("BinomialReporting count y_obs must be an integer; got $y_obs."))
        y = Int(y_obs)
        (0 <= y <= z) || return -Inf
        return Float64(Distributions.logpdf(Distributions.Binomial(z, Float64(obs_model.ρ)), y))
    elseif obs_model isa PoissonReporting
        isinteger(y_obs) || throw(ArgumentError("PoissonReporting count y_obs must be an integer; got $y_obs."))
        y = Int(y_obs)
        y < 0 && return -Inf
        λ = Float64(obs_model.ρ) * Float64(z) + Float64(obs_model.background)
        λ <= 0.0 && return (y == 0 ? 0.0 : -Inf)
        return Float64(Distributions.logpdf(Distributions.Poisson(λ), y))
    elseif obs_model isa NegativeBinomialReporting
        isinteger(y_obs) || throw(ArgumentError("NegativeBinomialReporting count y_obs must be an integer; got $y_obs."))
        y = Int(y_obs)
        y < 0 && return -Inf
        μ = Float64(obs_model.ρ) * Float64(z) + Float64(obs_model.background)
        μ <= 0.0 && return (y == 0 ? 0.0 : -Inf)
        r = Float64(obs_model.ϕ)
        p = r / (r + μ)
        return Float64(Distributions.logpdf(Distributions.NegativeBinomial(r, p), y))
    else
        throw(ArgumentError("Unsupported obs_model `$(typeof(obs_model))` for `abduct_final_size`; pass `nothing`, `BinomialReporting`, `PoissonReporting`, `NegativeBinomialReporting`, or a function `z -> loglik`."))
    end
end

# Trace cumulative force-of-infection contribution ΔL of a single individual entering
# autonomous compartment `u_start` with `entity_id` under `noise` on a Level-1 report.
# Mirrors `final_size.jl` exactly (including multi-stage SEIR, @branch, competing exits,
# and optional heterogeneous infectivity).
function _trace_l1_individual_hazard(report::CompilationReport,
                                     auto_exits_vec::Vector{Union{Nothing, CompiledAutonomousExit}},
                                     inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
                                     inf_pos_vec::Vector{Int},
                                     B_row::AbstractVector{Float64},
                                     u_start::Int,
                                     entity_id::UInt64,
                                     noise::AbstractSellkeNoise;
                                     tilt_sp::Int = 0,
                                     tilt_orig::Union{Nothing, UnivariateDistribution} = nothing,
                                     tilt_dist::Union{Nothing, UnivariateDistribution} = nothing,
                                     dwell_exp::Union{Nothing, Dict{Tuple{UInt64, Int, Int}, Float64}} = nothing)::Tuple{Float64, Float64}
    u_curr = u_start
    hop = 0
    ΔL = 0.0
    log_lr = 0.0
    while u_curr != 0
        hop += 1
        hop > 10_000 && throw(ErrorException("abduct_final_size: autonomous chain exceeded 10,000 hops (possible cycle)."))
        spec = @inbounds auto_exits_vec[u_curr]
        spec === nothing && break
        if tilt_sp == u_curr && tilt_dist !== nothing && tilt_orig !== nothing &&
           (spec.policy === :markov || spec.policy === :competing) && length(spec.rx_idxs) == 1
            sub_t = spec.policy === :markov ? 0 : 1
            τ = draw_dwell(noise, tilt_dist, entity_id, sub_t, hop)
            log_lr += _log_dwell_lr(tilt_orig, tilt_dist, τ)
            if dwell_exp !== nothing
                dwell_exp[(entity_id, sub_t, hop)] = _dwell_to_exp_quantile(tilt_orig, τ)
            end
            u_next = _dest_to_int(@inbounds spec.dest_idxs[1])
        else
            τ, u_next, _ = _sample_autonomous_hop_int(noise, spec, entity_id, hop)
        end
        ipos = @inbounds inf_pos_vec[u_curr]
        if ipos > 0
            inf_d = @inbounds inf_dists[u_curr]
            ι = inf_d === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, inf_d, entity_id, u_curr, hop)
            ΔL += @inbounds B_row[ipos] * ι * τ
        end
        u_curr = u_next
    end
    return (ΔL, log_lr)
end

# Inspect a single-driven-class Level-1 problem for optional Esscher dwell tilting
function _detect_single_inf_tilt_target(prob::SellkeProblem)
    l1 = prob.report.level1
    l1 === nothing && return (0, nothing, 0.0)
    length(l1.infectious) == 1 || return (0, nothing, 0.0)
    inf_sp = l1.infectious[1]
    auto_exits_vec = _get_cached_auto_exits_vec(prob.report)
    spec = auto_exits_vec[inf_sp]
    spec === nothing && return (0, nothing, 0.0)
    if (spec.policy === :markov || spec.policy === :competing) && length(spec.rx_idxs) == 1
        d_orig = spec.policy === :markov ? Distributions.Exponential(1.0 / spec.total_rate) : spec.dists[1]
        β_eff = l1.B[1, 1]
        return (inf_sp, d_orig, β_eff)
    end
    return (0, nothing, 0.0)
end

"""
    abduct_final_size(prob::SellkeProblem, y_obs::Real;
                      param_priors = Pair{Symbol, UnivariateDistribution}[],
                      obs_model = nothing,
                      n_particles::Integer = 500,
                      esscher_tilt = :auto,
                      seed::Integer = 1) -> AbductionResult

Exact Rung-3 abduction of latent Sellke worlds `(Q, D, θ) | y_obs` for any Level-1
single-driven-class model (SIR, non-exponential SEIR, multi-stage chains, `@branch`,
heterogeneous infectivity) using the **Exact Zero-Rejection Sellke Threshold Bridge**
(log-space Binomial FFBS).

- When `obs_model === nothing`, conditions on the exact final size `Z == y_obs`.
- When `obs_model` is `BinomialReporting`, `PoissonReporting`, `NegativeBinomialReporting`,
  or a log-likelihood function `z -> loglik`, analytically Rao–Blackwellizes over all
  compatible `Z ∈ 0:S0` in a single `O(S0^2)` forward DP pass and samples `(Z, Q)` jointly
  with zero rejection.
- Supports both fixed parameters (`param_priors = []`) and uncertain parameters
  (`param_priors = [:β => Uniform(0.1, 1.0)]`).
- Returns an [`AbductionResult`](@ref) whose `worlds` can be replayed under any
  counterfactual intervention via [`counterfactual_replay`](@ref).
"""
function abduct_final_size(prob::SellkeProblem,
                           y_obs::Real;
                           param_priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}} = Pair{Symbol, UnivariateDistribution}[],
                           obs_model = nothing,
                           n_particles::Integer = 500,
                           esscher_tilt = :auto,
                           seed::Integer = 1)::AbductionResult
    P = Int(n_particles)
    P >= 1 || throw(ArgumentError("abduct_final_size requires n_particles >= 1; got $P."))

    if _has_problem_interventions(prob) || _has_problem_flow(prob) ||
       _has_infectivity_kernels(prob.report.structural.adapted) ||
       _has_susceptibility_kernels(prob.report.structural.adapted)
        throw(ArgumentError("`abduct_final_size` requires an autonomous Level-1 final-size factual model (no factual interventions, flows, or age kernels); use `abduct_timeseries` for time-varying/intervention factual models."))
    end
    prob.initial_condition === :fresh ||
        throw(ArgumentError("`abduct_final_size` requires `initial_condition === :fresh`; got `$(prob.initial_condition)`."))

    np = length(param_priors)
    p_names = Symbol[first(pr) for pr in param_priors]
    allunique(p_names) || throw(ArgumentError("Duplicate parameter names in `param_priors`: $p_names."))
    p_dists = UnivariateDistribution[last(pr) for pr in param_priors]

    prob_check = np > 0 ? _make_prior_ref_prob(prob, p_names, p_dists) : prob
    rep_chk = prob_check.report
    (rep_chk.level === :final_size && rep_chk.level1 !== nothing) ||
        throw(ArgumentError("`abduct_final_size` requires a Level-1 `:final_size` model; got level `:$(rep_chk.level)`. Use `abduct_timeseries` instead."))
    l1_chk = rep_chk.level1
    length(l1_chk.classes) == 1 ||
        throw(ArgumentError("`abduct_final_size` currently supports single-driven-class models (length(classes) == 1); got $(length(l1_chk.classes))."))
    l1_chk.shedding === nothing ||
        throw(ArgumentError("`abduct_final_size` does not support environmental shedding species; use `abduct_timeseries`."))

    sus_chk, _ = _get_cached_het_dists(rep_chk)
    any(!isnothing, sus_chk) &&
        throw(ArgumentError("`abduct_final_size` requires homogeneous susceptibility (no `[susceptibility]` heterogeneity); use `abduct_timeseries`."))
    !isempty(_compile_driven_thresholds(rep_chk)) &&
        throw(ArgumentError("`abduct_final_size` requires standard `Exp(1)` Sellke thresholds (no custom `[threshold]`)."))

    s_sp = l1_chk.classes[1]
    S0 = prob.u0[s_sp]
    S0 >= 0 || throw(ArgumentError("Initial susceptible count must be >= 0."))

    is_exact_z = (obs_model === nothing)
    if is_exact_z
        (isfinite(Float64(y_obs)) && isinteger(y_obs)) ||
            throw(ArgumentError("Observed exact final size y_obs must be an integer; got $y_obs."))
    end
    z_exact = is_exact_z ? Int(y_obs) : -1
    if is_exact_z
        (0 <= z_exact <= S0) ||
            throw(ArgumentError("Observed exact final size y_obs=$z_exact must lie in 0:$S0."))
    end

    # Pre-check observation log-likelihoods across z = 0..S0 when noisy
    obs_ll_vec = is_exact_z ? Float64[] : Float64[_final_size_obs_loglik(obs_model, z, y_obs) for z in 0:S0]
    if !is_exact_z && !any(isfinite, obs_ll_vec)
        throw(ArgumentError("Observation model gives -Inf likelihood for all Z ∈ 0:$S0 at y_obs=$y_obs."))
    end

    # Base parameter dictionary for recording per-world parameters
    ad = prob.report.structural.adapted
    base_p_dict = Dict{Symbol, Float64}()
    for (k, v) in prob.report.param_values
        idx = findfirst(x -> isequal(x, k), ad.parameters)
        if idx !== nothing
            base_p_dict[ad.parameter_names[idx]] = v
        end
    end

    rng = Random.Xoshiro((seed % UInt64) ⊻ 0x6a09e667f3bcc909)
    worlds = Vector{AbductedWorld}(undef, P)
    log_weights = Vector{Float64}(undef, P)
    param_mat = Matrix{Float64}(undef, P, np)

    p_pairs = Vector{Pair{Symbol, Float64}}(undef, np)
    base_seed_u64 = (seed % UInt64) ⊻ 0x9e3779b97f4a7c15
    noise_cls = something(findfirst(==(s_sp), rep_chk.structural.driven), 1)

    for m in 1:P
        pm_dict = copy(base_p_dict)
        prob_m = if np > 0
            for j in 1:np
                θj = Float64(rand(rng, p_dists[j]))
                param_mat[m, j] = θj
                p_pairs[j] = p_names[j] => θj
                pm_dict[p_names[j]] = θj
            end
            SciMLBase.remake(prob; p = p_pairs)
        else
            prob
        end

        rep_m = prob_m.report
        l1 = rep_m.level1
        if l1 === nothing
            # Parameter draw collapsed model out of Level-1 (e.g. β == 0 -> Z == 0 deterministically)
            z_triv = 0
            ll_m = is_exact_z ? (z_exact == 0 ? 0.0 : -Inf) : obs_ll_vec[1]
            bn = SellkeNoise(base_seed_u64, m)
            q_triv = sort!([-log1p(-clamp(rand(rng), nextfloat(0.0), prevfloat(1.0))) for _ in 1:S0])
            ab_n = AbductedSellkeNoise(_order_stats_to_renyi_spacings(q_triv), q_triv; fallback = bn)
            worlds[m] = AbductedWorld(ab_n, pm_dict, ll_m, z_triv)
            log_weights[m] = ll_m
            continue
        end

        auto_exits_vec = _get_cached_auto_exits_vec(rep_m)
        _, inf_dists = _get_cached_het_dists(rep_m)
        n_sp = length(ad.species)
        inf_pos_vec = zeros(Int, n_sp)
        for (idx_c, sp_c) in enumerate(l1.infectious)
            inf_pos_vec[sp_c] = idx_c
        end
        B_row = vec(l1.B[1, :])
        P_row = vec(l1.P[1, :])

        # Optional Esscher dwell tilting for rare exact final sizes
        tilt_sp = 0
        tilt_orig = nothing
        tilt_dist = nothing
        dwell_exp = Dict{Tuple{UInt64, Int, Int}, Float64}()
        if is_exact_z && z_exact >= 1 && esscher_tilt !== false && esscher_tilt !== 0 && esscher_tilt !== 0.0
            tsp, d_orig, β_eff = _detect_single_inf_tilt_target(prob_m)
            if tsp > 0 && d_orig !== nothing && β_eff > 0.0 && !(d_orig isa Dirac)
                n_init_inf = sum(prob.u0[u] for u in l1.autonomous; init = 0)
                if esscher_tilt === :auto
                    # Target mean dwell so expected cumulative pressure L_{z-1} roughly reaches -log(1 - z/(S0+1))
                    q_target = -log1p(-Float64(z_exact) / Float64(S0 + 1))
                    μ_target = q_target / (β_eff * Float64(max(1, n_init_inf + z_exact - 1)))
                    μ0 = _dist_mean_safe(d_orig)
                    if isfinite(μ0) && μ0 > 0.0 && μ_target > 1.25 * μ0
                        # Damp automatic tilting for super-exponential Weibull(α > 1) tails
                        # to avoid exponential likelihood-ratio variance inflation across many draws.
                        μ_eff = if d_orig isa Weibull && Float64(Distributions.shape(d_orig)) > 1.0
                            α_w = Float64(Distributions.shape(d_orig))
                            μ0 * clamp((μ_target / μ0)^(1.0 / α_w), 1.0, 1.5)
                        else
                            μ_target
                        end
                        td = _build_tilted_dwell(d_orig, μ_eff, :auto)
                        if td.tilted
                            tilt_sp = tsp
                            tilt_orig = d_orig
                            tilt_dist = td.d_tilt
                        end
                    end
                elseif esscher_tilt isa Real
                    td = _build_tilted_dwell(d_orig, 0.0, esscher_tilt)
                    if td.tilted
                        tilt_sp = tsp
                        tilt_orig = d_orig
                        tilt_dist = td.d_tilt
                    end
                end
            end
        end

        bn = SellkeNoise(base_seed_u64, m)
        plan = _get_cached_driven_plan(rep_m, prob_m.exit_grouping)
        struct_driven_set = Set(rep_m.structural.driven)

        # Trace founders in exact global founder_seq order (matching SellkeFinalSize / SellkeOrderStat / SellkeIndividual)
        L0 = 0.0
        log_lr_total = 0.0
        founder_seq = 0
        for a in plan.active_auto
            spec_a = auto_exits_vec[a]
            has_inf_or_k = (inf_dists[a] !== nothing)
            if _should_skip_pruned_driven_founder(a, struct_driven_set, spec_a, has_inf_or_k)
                continue
            end
            for _ in 1:prob.u0[a]
                founder_seq += 1
                eid = pack_entity_id(0, founder_seq)
                ΔL, llr = _trace_l1_individual_hazard(
                    rep_m, auto_exits_vec, inf_dists, inf_pos_vec, B_row, a, eid, bn;
                    tilt_sp = tilt_sp, tilt_orig = tilt_orig, tilt_dist = tilt_dist,
                    dwell_exp = tilt_sp > 0 ? dwell_exp : nothing
                )
                L0 += ΔL
                log_lr_total += llr
            end
        end

        # Trace secondary cases up to z_max (z_exact for exact observation, S0 for noisy observation)
        z_max = is_exact_z ? z_exact : S0
        L_seq = Vector{Float64}(undef, z_max + 1)
        L_seq[1] = L0
        L_cur = L0
        for k in 1:z_max
            eid = pack_entity_id(noise_cls, k)
            u_ent = _choose_entry_compartment(bn, P_row, l1.autonomous, eid)
            if u_ent !== nothing
                ΔL, llr = _trace_l1_individual_hazard(
                    rep_m, auto_exits_vec, inf_dists, inf_pos_vec, B_row, u_ent, eid, bn;
                    tilt_sp = tilt_sp, tilt_orig = tilt_orig, tilt_dist = tilt_dist,
                    dwell_exp = tilt_sp > 0 ? dwell_exp : nothing
                )
                L_cur += ΔL
                log_lr_total += llr
            end
            L_seq[k + 1] = L_cur
        end

        if is_exact_z
            H_steps = z_exact == 0 ? Float64[] : L_seq[1:z_exact]
            H_stop = L_seq[z_exact + 1]
            lp_z = sellke_bridge_logprob(H_steps, H_stop, S0)
            lw = lp_z + log_lr_total
            Q_ord = if isfinite(lp_z)
                sample_sellke_bridge_thresholds(H_steps, H_stop, S0; rng = rng).Q_ord
            else
                sort!([-log1p(-clamp(rand(rng), nextfloat(0.0), prevfloat(1.0))) for _ in 1:S0])
            end
            E_ord = _order_stats_to_renyi_spacings(Q_ord)
            ab_n = AbductedSellkeNoise(E_ord, Q_ord; dwell_exp = dwell_exp, fallback = bn)
            worlds[m] = AbductedWorld(ab_n, pm_dict, lw, z_exact)
            log_weights[m] = lw
        else
            # Noisy final-size observation: exact single-pass DP over all Z ∈ 0:S0!
            logp_z = sellke_bridge_pmf(L_seq, S0)
            joint_lz = Float64[logp_z[z + 1] + obs_ll_vec[z + 1] for z in 0:S0]
            log_marg = _scm_logsumexp(joint_lz)
            lw = log_marg + log_lr_total
            if isfinite(log_marg)
                # Sample Z^(m) from exact conditional posterior P(Z = z | D^(m), θ^(m), y_obs)
                u_pick = rand(rng)
                acc = 0.0
                z_sampled = S0
                for z in 0:S0
                    wz = isfinite(joint_lz[z + 1]) ? exp(joint_lz[z + 1] - log_marg) : 0.0
                    acc += wz
                    if u_pick <= acc || z == S0
                        z_sampled = z
                        break
                    end
                end
                H_steps_z = z_sampled == 0 ? Float64[] : L_seq[1:z_sampled]
                H_stop_z = L_seq[z_sampled + 1]
                Q_ord = sample_sellke_bridge_thresholds(H_steps_z, H_stop_z, S0; rng = rng).Q_ord
                E_ord = _order_stats_to_renyi_spacings(Q_ord)
                ab_n = AbductedSellkeNoise(E_ord, Q_ord; dwell_exp = dwell_exp, fallback = bn)
                worlds[m] = AbductedWorld(ab_n, pm_dict, lw, z_sampled)
                log_weights[m] = lw
            else
                q_triv = sort!([-log1p(-clamp(rand(rng), nextfloat(0.0), prevfloat(1.0))) for _ in 1:S0])
                ab_n = AbductedSellkeNoise(_order_stats_to_renyi_spacings(q_triv), q_triv;
                                           dwell_exp = dwell_exp, fallback = bn)
                worlds[m] = AbductedWorld(ab_n, pm_dict, -Inf, 0)
                log_weights[m] = -Inf
            end
        end
    end

    lse = _scm_logsumexp(log_weights)
    isfinite(lse) ||
        throw(ErrorException("abduct_final_size: all $P particles received zero likelihood for y_obs=$y_obs."))
    log_evidence = lse - log(Float64(P))
    weights = Float64[isfinite(lw) ? exp(lw - lse) : 0.0 for lw in log_weights]
    w_sum = sum(weights)
    weights ./= w_sum
    ess = 1.0 / sum(w -> w * w, weights)

    return AbductionResult(worlds, weights, ess, log_evidence, :ffbs_bridge,
                           p_names, param_mat, prob)
end

"""
    abduct_timeseries(prob::SellkeProblem, obs_model::AbstractObservationModel,
                      y_obs::AbstractVector{<:Real}, obs_times::AbstractVector{<:Real};
                      param_priors = Pair{Symbol, UnivariateDistribution}[],
                      alg = SellkeAuto(), n_particles::Integer = 128,
                      ess_target::Real = 0.5, n_rejuv::Integer = 2,
                      species = nothing, mode::Symbol = :incidence,
                      seed::Integer = 1, max_temps::Integer = 60,
                      allow_frozen_fallback::Bool = false, kwargs...) -> AbductionResult

Rung-3 abduction of latent Sellke trajectories `(z, θ) | y_obs` from time-series
surveillance data using adaptively tempered non-centered SMC over `GaussianSellkeNoise`.

Works with both uncertain parameters (`param_priors` non-empty) and fixed known
parameters (`param_priors = []`, abducting purely the latent Sellke trajectory via
tempered Elliptical Slice Sampling). Returns an [`AbductionResult`](@ref) whose
`worlds` carry replayable `GaussianSellkeNoise` tapes for [`counterfactual_replay`](@ref).
"""
function abduct_timeseries(prob::SellkeProblem,
                           obs_model::AbstractObservationModel,
                           y_obs::AbstractVector{<:Real},
                           obs_times::AbstractVector{<:Real};
                           param_priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}} = Pair{Symbol, UnivariateDistribution}[],
                           alg = SellkeAuto(),
                           n_particles::Integer = 128,
                           ess_target::Real = 0.5,
                           n_rejuv::Integer = 2,
                           species = nothing,
                           mode::Symbol = :incidence,
                           seed::Integer = 1,
                           max_temps::Integer = 60,
                           allow_frozen_fallback::Bool = false,
                           kwargs...)::AbductionResult
    ll_fn = _make_obs_ll_fn(obs_model, y_obs, obs_times; species = species, mode = mode)
    return abduct_timeseries(prob, ll_fn;
                             param_priors = param_priors, alg = alg,
                             n_particles = n_particles, ess_target = ess_target,
                             n_rejuv = n_rejuv, seed = seed, max_temps = max_temps,
                             allow_frozen_fallback = allow_frozen_fallback, kwargs...)
end

function abduct_timeseries(prob::SellkeProblem,
                           obs_model::AbstractObservationModel,
                           obs_data::NamedTuple;
                           species = nothing,
                           mode::Symbol = :incidence,
                           kwargs...)::AbductionResult
    y_vec = hasproperty(obs_data, :counts) ? obs_data.counts :
            hasproperty(obs_data, :y) ? obs_data.y :
            throw(ArgumentError("obs_data NamedTuple must have a `:counts` (or `:y`) field."))
    ts = _resolve_obs_times(prob, obs_model, obs_data, y_vec, mode)
    return abduct_timeseries(prob, obs_model, y_vec, ts;
                             species = species, mode = mode, kwargs...)
end

function abduct_timeseries(prob::SellkeProblem,
                           loglik_fn::Function;
                           param_priors::AbstractVector{<:Pair{Symbol, <:UnivariateDistribution}} = Pair{Symbol, UnivariateDistribution}[],
                           alg = SellkeAuto(),
                           n_particles::Integer = 128,
                           ess_target::Real = 0.5,
                           n_rejuv::Integer = 2,
                           seed::Integer = 1,
                           max_temps::Integer = 60,
                           allow_frozen_fallback::Bool = false,
                           kwargs...)::AbductionResult
    P = Int(n_particles)
    np = length(param_priors)
    (P >= 16 && 0.1 <= Float64(ess_target) <= 0.95 && Int(max_temps) >= 1) ||
        throw(ArgumentError("abduct_timeseries requires n_particles >= 16, ess_target ∈ [0.1, 0.95], and max_temps >= 1."))

    p_names = Symbol[first(pr) for pr in param_priors]
    allunique(p_names) || throw(ArgumentError("Duplicate parameter name(s) in `param_priors`: $p_names."))
    p_dists = UnivariateDistribution[last(pr) for pr in param_priors]
    bijs = [_make_bijection(d) for d in p_dists]
    resolved_alg = _select_coupled_alg(prob, alg)
    rng = Random.Xoshiro((seed % UInt64) ⊻ 0x3c6ef372fe94f82b)

    prob_ref = np > 0 ? _make_prior_ref_prob(prob, p_names, p_dists) : prob
    dims = gaussian_noise_dim(prob_ref)
    _validate_gaussian_lane_census!(prob_ref, resolved_alg, dims, seed;
                                    allow_frozen_fallback = allow_frozen_fallback, kwargs...)
    D = dims.total_dim
    fb_noise = SellkeNoise(seed, 1)

    ad = prob.report.structural.adapted
    base_p_dict = Dict{Symbol, Float64}()
    for (k, v) in prob.report.param_values
        idx = findfirst(x -> isequal(x, k), ad.parameters)
        if idx !== nothing
            base_p_dict[ad.parameter_names[idx]] = v
        end
    end

    p_pairs = Vector{Pair{Symbol, Float64}}(undef, np)
    @inline function eval_ll(θ::Vector{Float64}, z::Vector{Float64})::Float64
        pr = if np > 0
            for j in 1:np
                p_pairs[j] = p_names[j] => θ[j]
            end
            SciMLBase.remake(prob; p = p_pairs)
        else
            prob
        end
        gn = GaussianSellkeNoise(z, dims; fallback = fb_noise, strict = !allow_frozen_fallback)
        sol = SciMLBase.solve(pr, resolved_alg; noise = gn, kwargs...)
        if sol.retcode !== SciMLBase.ReturnCode.Success
            throw(ErrorException("abduct_timeseries: simulation terminated early ($(sol.retcode)); increase `maxevents`."))
        end
        ll = Float64(loglik_fn(sol))
        return isfinite(ll) ? ll : -Inf
    end

    @inline function eval_lp_jac(η::Vector{Float64})::Tuple{Vector{Float64}, Float64, Float64}
        θ = Vector{Float64}(undef, np)
        lp = 0.0
        lj = 0.0
        for j in 1:np
            xj, jval = _from_unconstrained(bijs[j], η[j])
            θ[j] = xj
            lp += Float64(Distributions.logpdf(p_dists[j], xj))
            lj += jval
        end
        return (θ, lp, lj)
    end

    θs = [Vector{Float64}(undef, np) for _ in 1:P]
    ηs = [Vector{Float64}(undef, np) for _ in 1:P]
    zs = [randn(rng, D) for _ in 1:P]
    lps = zeros(Float64, P)
    ljs = zeros(Float64, P)
    lls = Vector{Float64}(undef, P)

    for p in 1:P
        if np > 0
            for j in 1:np
                xj = Float64(rand(rng, p_dists[j]))
                bj = bijs[j]
                if isfinite(bj.hi) && xj >= bj.hi
                    xj = prevfloat(bj.hi)
                elseif isfinite(bj.lo) && xj <= bj.lo
                    xj = nextfloat(bj.lo)
                end
                θs[p][j] = xj
                ηs[p][j] = _to_unconstrained(bj, xj)
            end
            _, lp_rt, lj_rt = eval_lp_jac(ηs[p])
            lps[p] = lp_rt
            ljs[p] = lj_rt
        end
        lls[p] = eval_ll(θs[p], zs[p])
    end
    any(isfinite, lls) ||
        throw(ErrorException("abduct_timeseries: all $P initial prior particles have -Inf observation log-likelihood."))

    log_w = fill(-log(Float64(P)), P)
    γ_cur = 0.0
    log_Z = 0.0
    ess_goal = Float64(ess_target) * P
    last_ess = Float64(P)

    function _weights_and_ess(lw_base::Vector{Float64}, dγ::Float64)
        lw_new = Vector{Float64}(undef, P)
        lmax = -Inf
        @inbounds for p in 1:P
            v = lw_base[p] + (dγ == 0.0 ? 0.0 : dγ * lls[p])
            lw_new[p] = v
            v > lmax && (lmax = v)
        end
        isfinite(lmax) || return (lw_new, -Inf, 0.0)
        s1 = 0.0
        s2 = 0.0
        @inbounds for p in 1:P
            w = isfinite(lw_new[p]) ? exp(lw_new[p] - lmax) : 0.0
            s1 += w
            s2 += w * w
        end
        log_inc = lmax + log(s1)
        ess = s2 > 0.0 ? (s1 * s1) / s2 : 0.0
        return (lw_new, log_inc, ess)
    end

    step_count = 0
    while γ_cur < 1.0 && step_count < Int(max_temps)
        step_count += 1
        dγ_max = 1.0 - γ_cur
        lw_full, log_inc_full, ess_full = _weights_and_ess(log_w, dγ_max)

        dγ = dγ_max
        lw_next = lw_full
        log_inc = log_inc_full
        ess_step = ess_full
        if ess_full < ess_goal && step_count < Int(max_temps)
            lo = 0.0
            hi = dγ_max
            for _ in 1:30
                mid = 0.5 * (lo + hi)
                _, _, ess_mid = _weights_and_ess(log_w, mid)
                if ess_mid >= ess_goal
                    lo = mid
                else
                    hi = mid
                end
            end
            dγ = max(lo, 1e-4 * dγ_max)
            lw_next, log_inc, ess_step = _weights_and_ess(log_w, dγ)
        end

        (isfinite(log_inc) && ess_step > 0.0) ||
            throw(ErrorException("abduct_timeseries: particle degeneracy at temperature γ = $(γ_cur)."))
        last_ess = ess_step
        γ_cur = min(1.0, γ_cur + dγ)
        log_Z += log_inc

        ws = Float64[isfinite(lw_next[p]) ? exp(lw_next[p] - log_inc) : 0.0 for p in 1:P]
        ws ./= max(sum(ws), 1e-300)

        # Systematic resampling
        cdf = cumsum(ws)
        cdf[end] = 1.0
        u0 = rand(rng) / P
        anc = Vector{Int}(undef, P)
        j = 1
        for p in 1:P
            u = u0 + (p - 1) / P
            while j < P && cdf[j] < u
                j += 1
            end
            anc[p] = j
        end

        θs = [copy(θs[anc[p]]) for p in 1:P]
        ηs = [copy(ηs[anc[p]]) for p in 1:P]
        zs = [copy(zs[anc[p]]) for p in 1:P]
        lps = [lps[anc[p]] for p in 1:P]
        ljs = [ljs[anc[p]] for p in 1:P]
        lls = [lls[anc[p]] for p in 1:P]
        fill!(log_w, -log(Float64(P)))

        prop_sd = np > 0 ? Float64[max(0.05, 0.75 * _safe_mean_sd(Float64[ηs[p][d] for p in 1:P])[2]) for d in 1:np] : Float64[]

        for _ in 1:Int(n_rejuv)
            for p in 1:P
                scaled_ll, _ = _ess_step!(zs[p], γ_cur * lls[p],
                                          zp -> γ_cur * eval_ll(θs[p], zp), rng)
                lls[p] = γ_cur > 0.0 ? scaled_ll / γ_cur : lls[p]

                if np > 0
                    η_prop = copy(ηs[p])
                    for d in 1:np
                        η_prop[d] += prop_sd[d] * randn(rng)
                    end
                    θ_prop, lp_prop, lj_prop = eval_lp_jac(η_prop)
                    if isfinite(lp_prop)
                        ll_prop = eval_ll(θ_prop, zs[p])
                        log_α = _safe_mh_log_alpha(γ_cur * ll_prop, γ_cur * lls[p],
                                                   lp_prop, lps[p], lj_prop, ljs[p])
                        if isfinite(ll_prop) && !isnan(log_α) && log(rand(rng)) < log_α
                            ηs[p] = η_prop
                            θs[p] = θ_prop
                            lps[p] = lp_prop
                            ljs[p] = lj_prop
                            lls[p] = ll_prop
                        end
                    end
                end
            end
        end
    end

    # Build AbductedWorlds backed by replayable GaussianSellkeNoise
    worlds = Vector{AbductedWorld}(undef, P)
    param_mat = Matrix{Float64}(undef, P, np)
    weights = fill(1.0 / Float64(P), P)
    lw_unif = -log(Float64(P))
    for p in 1:P
        pm_dict = copy(base_p_dict)
        for j in 1:np
            param_mat[p, j] = θs[p][j]
            pm_dict[p_names[j]] = θs[p][j]
        end
        gn = GaussianSellkeNoise(zs[p], dims; fallback = fb_noise, strict = !allow_frozen_fallback)
        worlds[p] = AbductedWorld(gn, pm_dict, lw_unif, -1)
    end
    return AbductionResult(worlds, weights, last_ess, log_Z, :ncp_smc,
                           p_names, param_mat, prob)
end

"""
    abduct_network_trajectory(prob::SellkeProblem, contact::AbstractContactStructure,
                              infection_times::AbstractVector{<:Real},
                              recovery_times::AbstractVector{<:Real};
                              T_end::Real = prob.tspan[2],
                              dt::Union{Nothing, Real} = nothing,
                              n_draws::Integer = 100,
                              seed::Integer = 1) -> AbductionResult

Exact per-node Sellke threshold abduction on a contact network (`NetworkContact` or
`Households`) given observed node infection times `infection_times[i]` (`0.0` for founders,
`Inf` for never-infected susceptibles) and recovery times `recovery_times[i]`.

- Computes each node `i`'s exact cumulative exposure `Λ_i(t)` from its infectious neighbors.
- In continuous time (`dt === nothing`): infected nodes have exact threshold `Q_i = Λ_i(t_i)`;
  survivors draw `Q_i ~ Λ_i(T_end) + Exp(1)`.
- In discrete time (`dt > 0`): infected nodes at step `k = round(Int, t_i / dt)` draw
  `Q_i ~ Truncated(Exp(1), Λ_i((k-1)*dt), Λ_i(k*dt))`; survivors draw `Q_i ~ Λ_i(T_end) + Exp(1)`.
- Abducts exact infectious durations `D_i = recovery_times[i] - infection_times[i]` into
  `AbductedSellkeNoise` so `counterfactual_replay` replays exact network counterfactuals.
"""
function abduct_network_trajectory(prob::SellkeProblem,
                                   contact::AbstractContactStructure,
                                   infection_times::AbstractVector{<:Real},
                                   recovery_times::AbstractVector{<:Real};
                                   T_end::Real = prob.tspan[2],
                                   dt::Union{Nothing, Real} = nothing,
                                   n_draws::Integer = 100,
                                   seed::Integer = 1)::AbductionResult
    M = Int(n_draws)
    M >= 1 || throw(ArgumentError("abduct_network_trajectory requires n_draws >= 1; got $M."))
    if _has_problem_interventions(prob) || _has_problem_flow(prob) ||
       _has_infectivity_kernels(prob.report.structural.adapted) ||
       _has_susceptibility_kernels(prob.report.structural.adapted)
        throw(ArgumentError("`abduct_network_trajectory` requires a time-homogeneous factual network model without interventions, flows, or age kernels."))
    end
    sus_net, inf_net = _get_cached_het_dists(prob.report)
    if any(!isnothing, sus_net) || any(!isnothing, inf_net)
        throw(ArgumentError("`abduct_network_trajectory` currently requires homogeneous susceptibility and infectivity."))
    end
    N = length(infection_times)
    length(recovery_times) == N ||
        throw(ArgumentError("infection_times ($N) and recovery_times ($(length(recovery_times))) must have equal length."))
    t_inf = Float64.(collect(infection_times))
    t_rec = Float64.(collect(recovery_times))
    for i in 1:N
        (t_inf[i] >= 0.0 && !isnan(t_inf[i])) ||
            throw(ArgumentError("infection_times[$i] = $(t_inf[i]) must be >= 0 (or Inf)."))
        if isfinite(t_inf[i])
            (!isnan(t_rec[i]) && t_rec[i] >= t_inf[i]) ||
                throw(ArgumentError("recovery_times[$i] = $(t_rec[i]) must be >= infection_times[$i] = $(t_inf[i])."))
        end
    end
    Te = isfinite(Float64(T_end)) ? Float64(T_end) : maximum(x -> isfinite(x) ? x : 0.0, t_rec; init = 1.0)

    np_net = _get_cached_network_params(prob.report)
    auto_exits_vec = _get_cached_auto_exits_vec(prob.report)
    # Find single infectious compartment & pairwise rate
    inf_sps = [sp for (sp, v) in np_net.κ_by_comp if v > 0.0]
    length(inf_sps) == 1 ||
        throw(ArgumentError("abduct_network_trajectory currently requires a single infectious compartment; got $(length(inf_sps))."))
    inf_sp = inf_sps[1]
    κ_inf = np_net.κ_by_comp[inf_sp]
    spec_inf = auto_exits_vec[inf_sp]
    d_inf = if spec_inf === nothing
        nothing
    elseif spec_inf.policy === :markov && length(spec_inf.rx_idxs) == 1
        Distributions.Exponential(1.0 / spec_inf.total_rate)
    elseif spec_inf.policy === :competing && length(spec_inf.dists) == 1
        spec_inf.dists[1]
    else
        nothing
    end

    # Pairwise contact rate w_ji(j -> i) for NetworkContact or Households
    function _cum_exposure(i::Int, t_eval::Float64)::Float64
        acc = 0.0
        if contact isa NetworkContact
            @inbounds for (j, wij) in contact.in_neighbors[i]
                tj = t_inf[j]
                if isfinite(tj) && tj < t_eval
                    overlap = max(0.0, min(t_rec[j], t_eval) - tj)
                    acc += κ_inf * wij * overlap
                end
            end
        elseif contact isa Households
            hi = contact.household_of[i]
            denom_h = contact.freq_dep_local ? Float64(contact.sizes[hi]) : 1.0
            in_hh = falses(N)
            for m in contact.members[hi]
                in_hh[m] = true
            end
            for j in 1:N
                j == i && continue
                tj = t_inf[j]
                if isfinite(tj) && tj < t_eval
                    overlap = max(0.0, min(t_rec[j], t_eval) - tj)
                    rate_ji = contact.β_global / Float64(N) + (in_hh[j] ? (contact.β_local / denom_h) : 0.0)
                    acc += rate_ji * overlap
                end
            end
        else
            throw(ArgumentError("abduct_network_trajectory supports `NetworkContact` and `Households`; got `$(typeof(contact))`."))
        end
        return acc
    end

    # Precompute interval bounds [lo_i, hi_i] for each susceptible node i
    lo_q = zeros(Float64, N)
    hi_q = fill(Inf, N)
    is_founder = falses(N)
    for i in 1:N
        if t_inf[i] == 0.0
            is_founder[i] = true
            lo_q[i] = 0.0
            hi_q[i] = 0.0
        elseif isfinite(t_inf[i])
            if dt === nothing
                lam = _cum_exposure(i, t_inf[i])
                lo_q[i] = lam
                hi_q[i] = lam
            else
                Δ = Float64(dt)
                Δ > 0.0 || throw(ArgumentError("dt must be > 0; got $dt."))
                t_prev = max(0.0, t_inf[i] - Δ)
                lo_q[i] = _cum_exposure(i, t_prev)
                hi_q[i] = _cum_exposure(i, t_inf[i])
            end
        else
            lo_q[i] = _cum_exposure(i, Te)
            hi_q[i] = Inf
        end
    end

    # Precompute dwell overrides for observed infected nodes.
    # SellkeNetwork keys founders with `pack_entity_id(0, i)` and first-visit secondary
    # infections with `pack_entity_id(1, i)`, using sub_id = 0 for :markov and 1 for :competing.
    base_dwell_exp = Dict{Tuple{UInt64, Int, Int}, Float64}()
    if d_inf !== nothing && spec_inf !== nothing
        sub_t = spec_inf.policy === :markov ? 0 : 1
        for i in 1:N
            if isfinite(t_inf[i]) && isfinite(t_rec[i]) && t_rec[i] >= t_inf[i]
                dur = t_rec[i] - t_inf[i]
                e_d = _dwell_to_exp_quantile(d_inf, dur)
                eid = is_founder[i] ? pack_entity_id(0, i) : pack_entity_id(1, i)
                base_dwell_exp[(eid, sub_t, 1)] = e_d
            end
        end
    end

    ad = prob.report.structural.adapted
    base_p_dict = Dict{Symbol, Float64}()
    for (k, v) in prob.report.param_values
        idx = findfirst(x -> isequal(x, k), ad.parameters)
        if idx !== nothing
            base_p_dict[ad.parameter_names[idx]] = v
        end
    end

    rng = Random.Xoshiro((seed % UInt64) ⊻ 0xbb67ae8584caa73b)
    worlds = Vector{AbductedWorld}(undef, M)
    weights = fill(1.0 / Float64(M), M)
    lw_u = -log(Float64(M))
    z_fact = count(i -> isfinite(t_inf[i]) && !is_founder[i], 1:N)

    for m in 1:M
        q_ind = Vector{Float64}(undef, N)
        @inbounds for i in 1:N
            if is_founder[i]
                q_ind[i] = -log1p(-clamp(rand(rng), nextfloat(0.0), prevfloat(1.0)))
            elseif isfinite(hi_q[i])
                q_ind[i] = _sample_truncated_exp(rng, lo_q[i], hi_q[i])
            else
                u = clamp(rand(rng), nextfloat(0.0), prevfloat(1.0))
                q_ind[i] = lo_q[i] - log1p(-u)
            end
        end
        bn = SellkeNoise((seed % UInt64) ⊻ 0x510e527fade682d1, m)
        ab_n = AbductedSellkeNoise(Float64[], q_ind; dwell_exp = copy(base_dwell_exp), fallback = bn)
        worlds[m] = AbductedWorld(ab_n, copy(base_p_dict), lw_u, z_fact)
    end

    return AbductionResult(worlds, weights, Float64(M), NaN, :network_bridge,
                           Symbol[], Matrix{Float64}(undef, M, 0), prob)
end

"""
    counterfactual_replay(abduction::AbductionResult, prob_cf::SellkeProblem, summary_fn;
                          alg = SellkeAuto(), alg_factual = nothing,
                          event_fn = nothing, kwargs...) -> Rung3CounterfactualResult

Perform the **Action + Prediction** stages of Pearl's Rung-3 counterfactual inference:
replays every weighted posterior latent world `(noise^(m), θ^(m))` in `abduction` under
both the factual problem (`abduction.base_prob`) and the counterfactual problem (`prob_cf`,
e.g. with earlier `@interventions`, modified parameters, or vaccination), evaluating
`summary_fn(sol)` on each pair.

When `event_fn` (returning `Bool`) is provided, also computes the posterior Probability
of Necessity / Prevention `P(event_fn(sol_cf) == false | event_fn(sol_fact) == true, Y_obs)`.
"""
function counterfactual_replay(abduction::AbductionResult,
                               prob_cf::SellkeProblem,
                               summary_fn;
                               alg = SellkeAuto(),
                               alg_factual = nothing,
                               event_fn = nothing,
                               kwargs...)::Rung3CounterfactualResult
    M = length(abduction.worlds)
    M >= 1 || throw(ArgumentError("abduction contains no worlds."))
    prob_fact = abduction.base_prob

    alg_cf = _select_coupled_alg(prob_cf, alg)
    alg_f = alg_factual === nothing ? _select_coupled_alg(prob_fact, alg) : alg_factual

    # Align threshold lane if one side requires SellkeHybrid or force_per_agent
    has_pulse = _has_state_pulse_interventions(prob_fact) || _has_state_pulse_interventions(prob_cf)
    if alg isa SellkeAuto && alg_factual === nothing
        if typeof(alg_f) != typeof(alg_cf)
            if alg_cf isa SellkeHybrid && (alg_f isa SellkeOrderStat || alg_f isa SellkeIndividual)
                alg_f = SellkeHybrid(alg_cf.inversion; force_per_agent = has_pulse || alg_cf.force_per_agent)
            elseif alg_f isa SellkeHybrid && (alg_cf isa SellkeOrderStat || alg_cf isa SellkeIndividual)
                alg_cf = SellkeHybrid(alg_f.inversion; force_per_agent = has_pulse || alg_f.force_per_agent)
            elseif (alg_f isa SellkeOrderStat && alg_cf isa SellkeIndividual) ||
                   (alg_f isa SellkeIndividual && alg_cf isa SellkeOrderStat)
                alg_f = SellkeIndividual(; force_per_agent = true)
                alg_cf = SellkeIndividual(; force_per_agent = true)
            end
        end
    end
    if has_pulse
        if abduction.method === :ncp_smc && !_has_state_pulse_interventions(prob_fact) &&
           !(alg isa SellkeIndividual && alg.force_per_agent) &&
           !(alg isa SellkeHybrid && alg.force_per_agent)
            throw(ArgumentError("`counterfactual_replay` with a `StatePulse` intervention on a `:ncp_smc` (`GaussianSellkeNoise`) abduction requires abducting with `alg = SellkeIndividual(; force_per_agent = true)` or `SellkeHybrid(; force_per_agent = true)` so both abduction and counterfactual replay use `LANE_Q_IND`."))
        end
        alg_f isa SellkeHybrid && (alg_f = _with_force_per_agent(alg_f))
        alg_cf isa SellkeHybrid && (alg_cf = _with_force_per_agent(alg_cf))
    end

    # Which parameters in prob_cf were overridden relative to prob_fact? Keep counterfactual overrides!
    ad_f = prob_fact.report.structural.adapted
    ad_c = prob_cf.report.structural.adapted
    fact_p_base = Dict{Symbol, Float64}()
    for (k, v) in prob_fact.report.param_values
        idx = findfirst(x -> isequal(x, k), ad_f.parameters)
        idx !== nothing && (fact_p_base[ad_f.parameter_names[idx]] = v)
    end
    cf_p_base = Dict{Symbol, Float64}()
    for (k, v) in prob_cf.report.param_values
        idx = findfirst(x -> isequal(x, k), ad_c.parameters)
        idx !== nothing && (cf_p_base[ad_c.parameter_names[idx]] = v)
    end
    cf_overridden = Set{Symbol}()
    for (k, vc) in cf_p_base
        vf = get(fact_p_base, k, NaN)
        if !isequal(vc, vf)
            push!(cf_overridden, k)
        end
    end

    f_vals = Vector{Float64}(undef, M)
    c_vals = Vector{Float64}(undef, M)
    diffs = Vector{Float64}(undef, M)
    ws = abduction.weights

    p_fact_e = 0.0
    p_prevent_joint = 0.0

    for m in 1:M
        w = abduction.worlds[m]
        # Propagate inferred posterior parameters θ^(m) to both factual and counterfactual
        # unless a parameter was explicitly intervened on in prob_cf!
        pf_m = prob_fact
        pc_m = prob_cf
        if !isempty(abduction.param_names)
            pf_pairs = Pair{Symbol, Float64}[k => w.params[k] for k in abduction.param_names]
            pf_m = SciMLBase.remake(prob_fact; p = pf_pairs)
            pc_pairs = Pair{Symbol, Float64}[k => w.params[k] for k in abduction.param_names if !(k in cf_overridden)]
            if !isempty(pc_pairs)
                pc_m = SciMLBase.remake(prob_cf; p = pc_pairs)
            end
        end

        sf = SciMLBase.solve(pf_m, alg_f; noise = w.noise, kwargs...)
        sc = SciMLBase.solve(pc_m, alg_cf; noise = w.noise, kwargs...)
        if sf.retcode !== SciMLBase.ReturnCode.Success || sc.retcode !== SciMLBase.ReturnCode.Success
            throw(ErrorException("counterfactual_replay: simulation terminated early (factual=$(sf.retcode), cf=$(sc.retcode))."))
        end
        fv = Float64(summary_fn(sf))
        cv = Float64(summary_fn(sc))
        f_vals[m] = fv
        c_vals[m] = cv
        diffs[m] = cv - fv

        if event_fn !== nothing
            ef = Bool(event_fn(sf))
            ec = Bool(event_fn(sc))
            if ef
                p_fact_e += ws[m]
                if !ec
                    p_prevent_joint += ws[m]
                end
            end
        end
    end

    f_mean = sum(ws[m] * f_vals[m] for m in 1:M)
    c_mean = sum(ws[m] * c_vals[m] for m in 1:M)
    e_mean = sum(ws[m] * diffs[m] for m in 1:M)
    e_var = sum(ws[m] * (diffs[m] - e_mean)^2 for m in 1:M)
    e_sd = sqrt(max(0.0, e_var))
    ci95 = (_weighted_quantile(diffs, ws, 0.025), _weighted_quantile(diffs, ws, 0.975))
    p_imp = sum(ws[m] for m in 1:M if diffs[m] < 0.0; init = 0.0)
    p_wors = sum(ws[m] for m in 1:M if diffs[m] > 0.0; init = 0.0)
    p_prev = (event_fn !== nothing && p_fact_e > 0.0) ? (p_prevent_joint / p_fact_e) : NaN

    return Rung3CounterfactualResult(f_mean, c_mean, e_mean, e_sd, ci95,
                                     p_imp, p_wors, p_prev,
                                     f_vals, c_vals, diffs, copy(ws), abduction.ess)
end

function counterfactual_replay(abduction::AbductionResult,
                               alt_interventions::Union{InterventionProgram, AbstractVector{<:ScheduledIntervention}},
                               summary_fn;
                               kwargs...)::Rung3CounterfactualResult
    prob_cf = SciMLBase.remake(abduction.base_prob; interventions = alt_interventions)
    return counterfactual_replay(abduction, prob_cf, summary_fn; kwargs...)
end

# ---------------------------------------------------------------------------
# 3. Exact Mechanistic Direct vs. Indirect (Herd-Immunity) Interference Decomposition
# ---------------------------------------------------------------------------

"""
    InterferenceDecompositionResult

Exact finite-population mechanistic causal decomposition under infectious-disease
interference (`decompose_direct_indirect`), separating **Natural Direct Effects**
(holding the factual cumulative force of infection `Λ^(0)` fixed) from **Natural Indirect /
Herd-Immunity Effects** (driven by the shift `Λ^(0) -> Λ^(1)`):

- `attack_rate_base`, `attack_rate_alt`: mean attack rates among initially susceptible individuals.
- `total_effect` (`TE = Y^(1,1) - Y^(0,0)`): overall change in attack rate (negative = protective).
- `natural_direct_effect` (`NDE = Y^(1,0) - Y^(0,0)`): direct protection at fixed factual pressure `Λ^(0)`.
- `natural_indirect_effect` (`NIE = Y^(1,1) - Y^(1,0)`): indirect / herd protection from `Λ^(0) -> Λ^(1)`.
- `pure_indirect_effect` (`PIE = Y^(0,1) - Y^(0,0)`) and `total_direct_effect` (`TDE = Y^(1,1) - Y^(0,1)`).
- `direct_share`, `indirect_share`: fractions `NDE / TE` and `NIE / TE` (`NaN` if `TE == 0`).
- `treated`: NamedTuple `(te, nde, nie, pie, tde, ar_base, ar_alt)` restricted to treated/vaccinated susceptibles.
- `untreated`: NamedTuple `(te, nde, nie, pie, tde, ar_base, ar_alt)` restricted to untreated susceptibles
  (note `untreated.nde === 0.0` identically: 100% pure herd spillover!).
- `strata`: exact proportions of the four causal principal strata across initially susceptible individuals:
  `(always_escaper, directly_protected, indirectly_protected, always_infected, defier)`.
- `se`: Monte Carlo standard errors `(te, nde, nie, pie, tde)`.
- `max_identity_error`: maximum pathwise residual `max |TE - (NDE + NIE)|` (exact `0.0`).
- `n_replicates`, `n_susceptible`, `n_treated`.
"""
struct InterferenceDecompositionResult
    attack_rate_base::Float64
    attack_rate_alt::Float64
    total_effect::Float64
    natural_direct_effect::Float64
    natural_indirect_effect::Float64
    pure_indirect_effect::Float64
    total_direct_effect::Float64
    direct_share::Float64
    indirect_share::Float64
    treated::NamedTuple{(:te, :nde, :nie, :pie, :tde, :ar_base, :ar_alt), NTuple{7, Float64}}
    untreated::NamedTuple{(:te, :nde, :nie, :pie, :tde, :ar_base, :ar_alt), NTuple{7, Float64}}
    strata::NamedTuple{(:always_escaper, :directly_protected, :indirectly_protected, :always_infected, :defier), NTuple{5, Float64}}
    se::NamedTuple{(:te, :nde, :nie, :pie, :tde), NTuple{5, Float64}}
    max_identity_error::Float64
    n_replicates::Int
    n_susceptible::Int
    n_treated::Int
end

function Base.show(io::IO, r::InterferenceDecompositionResult)
    println(io, "InterferenceDecompositionResult (M=$(r.n_replicates), S0=$(r.n_susceptible), treated=$(r.n_treated))")
    println(io, "  Attack rate (base -> alt) : $(round(100*r.attack_rate_base; digits=2))% -> $(round(100*r.attack_rate_alt; digits=2))%")
    println(io, "  Total Effect (TE)         : $(round(r.total_effect; digits=4)) ± $(round(r.se.te; digits=4))")
    println(io, "    Natural Direct  (NDE)   : $(round(r.natural_direct_effect; digits=4)) ± $(round(r.se.nde; digits=4))  ($(round(100*r.direct_share; digits=1))%)")
    println(io, "    Natural Indirect (NIE)  : $(round(r.natural_indirect_effect; digits=4)) ± $(round(r.se.nie; digits=4))  ($(round(100*r.indirect_share; digits=1))%)")
    println(io, "  Treated   (NDE / NIE)     : $(round(r.treated.nde; digits=4)) / $(round(r.treated.nie; digits=4))")
    println(io, "  Untreated (NDE / NIE)     : $(round(r.untreated.nde; digits=4)) / $(round(r.untreated.nie; digits=4))  [pure herd spillover]")
    println(io, "  Causal Strata             : escaper=$(round(100*r.strata.always_escaper; digits=1))%, ",
            "direct=$(round(100*r.strata.directly_protected; digits=1))%, ",
            "herd=$(round(100*r.strata.indirectly_protected; digits=1))%, ",
            "always_inf=$(round(100*r.strata.always_infected; digits=1))%, ",
            "defier=$(round(100*r.strata.defier; digits=2))%")
end

# Exact well-mixed finite-population Sellke least-closure solver with per-individual
# susceptibility multipliers `s_mult[1..N]` and infectivity multipliers `inf_mult[1..N]`
# on shared exogenous thresholds `Q[1..N]` and infectious-period hazards `H_indiv[1..N]`.
# Returns (infected::BitVector, Λ_final::Float64).
function _wellmixed_sellke_closure(Q::Vector{Float64},
                                   H_indiv::Vector{Float64},
                                   s_mult::Vector{Float64},
                                   inf_mult::Vector{Float64},
                                   is_founder::BitVector)
    N = length(Q)
    infected = copy(is_founder)
    Λ = 0.0
    @inbounds for j in 1:N
        if is_founder[j]
            Λ += inf_mult[j] * H_indiv[j]
        end
    end
    # Sort susceptible indices by effective threshold Q_i / s_i for exact O(N log N) closure
    eff_pairs = Tuple{Float64, Int}[]
    sizehint!(eff_pairs, N)
    @inbounds for i in 1:N
        is_founder[i] && continue
        si = s_mult[i]
        thresh = si > 0.0 ? (Q[i] / si) : Inf
        push!(eff_pairs, (thresh, i))
    end
    sort!(eff_pairs, by = first)
    @inbounds for (thresh, i) in eff_pairs
        if thresh <= Λ
            infected[i] = true
            Λ += inf_mult[i] * H_indiv[i]
        else
            break
        end
    end
    return infected, Λ
end

# Exact network/household Sellke least-closure solver on shared (Q, D) with per-node
# susceptibility multipliers `s_mult` and infectivity multipliers `inf_mult`.
# Returns (infected::BitVector, Λ_node::Vector{Float64}) where Λ_node[i] is the exact
# cumulative incoming force of infection on node i.
function _network_sellke_closure(contact::AbstractContactStructure,
                                 κ_inf::Float64,
                                 Q::Vector{Float64},
                                 D::Vector{Float64},
                                 s_mult::Vector{Float64},
                                 inf_mult::Vector{Float64},
                                 is_founder::BitVector)
    N = length(Q)
    infected = copy(is_founder)
    Λ_node = zeros(Float64, N)

    # Queue of newly infected nodes whose outgoing hazard has not yet been pushed
    queue = Int[]
    sizehint!(queue, N)
    for j in 1:N
        if is_founder[j]
            push!(queue, j)
        end
    end

    if contact isa NetworkContact
        head = 1
        while head <= length(queue)
            j = queue[head]
            head += 1
            dj_eff = κ_inf * inf_mult[j] * D[j]
            dj_eff <= 0.0 && continue
            @inbounds for (i, wij) in contact.out_neighbors[j]
                Λ_node[i] += dj_eff * wij
                if !infected[i] && s_mult[i] * Λ_node[i] >= Q[i]
                    infected[i] = true
                    push!(queue, i)
                end
            end
        end
    elseif contact isa Households
        Λ_global = 0.0
        n_hh = length(contact.members)
        Λ_hh = zeros(Float64, n_hh)
        hh_denom = Float64[contact.freq_dep_local ? Float64(contact.sizes[h]) : 1.0 for h in 1:n_hh]
        head = 1
        while head <= length(queue)
            j = queue[head]
            head += 1
            dj = inf_mult[j] * D[j]
            dj <= 0.0 && continue
            Λ_global += (contact.β_global / Float64(N)) * dj
            hj = contact.household_of[j]
            Λ_hh[hj] += (contact.β_local / hh_denom[hj]) * dj
            @inbounds for i in 1:N
                infected[i] && continue
                hi = contact.household_of[i]
                lam_i = Λ_global + Λ_hh[hi]
                if s_mult[i] * lam_i >= Q[i]
                    infected[i] = true
                    push!(queue, i)
                end
            end
        end
        @inbounds for i in 1:N
            hi = contact.household_of[i]
            # Subtract self-contribution if infected (a node never infects itself)
            self_c = infected[i] ? ((contact.β_global / Float64(N) + contact.β_local / hh_denom[hi]) * inf_mult[i] * D[i]) : 0.0
            Λ_node[i] = max(0.0, Λ_global + Λ_hh[hi] - self_c)
        end
    else
        throw(ArgumentError("decompose_direct_indirect supports `NetworkContact` and `Households`; got `$(typeof(contact))`."))
    end
    return infected, Λ_node
end

"""
    decompose_direct_indirect(prob::SellkeProblem;
                              treated = nothing,
                              coverage::Real = 0.5,
                              ve_sus::Real = 0.6,
                              ve_inf::Real = 0.0,
                              all_or_nothing::Bool = false,
                              contact::Union{Nothing, AbstractContactStructure} = nothing,
                              initial_infected::AbstractVector{<:Integer} = Int[],
                              n_replicates::Integer = 400,
                              seed::Integer = 1) -> InterferenceDecompositionResult

Exact finite-population mechanistic decomposition of an intervention's Total Effect (`TE`)
into **Natural Direct Effect (`NDE`)** and **Natural Indirect / Herd-Immunity Effect (`NIE`)**
(plus `PIE` and `TDE` and the 4 causal principal strata) on shared exogenous Sellke
thresholds `Q_i` and infectious periods `D_i`.

- Works on **both** well-mixed Level-1 models (`contact === nothing`, supporting arbitrary
  non-exponential SIR/SEIR/`@branch` waiting times) and **structured contact networks /
  households** (`contact = NetworkContact(g)` or `Households(...)`).
- `treated`: explicit vector of treated susceptible indices (1-based among all `N` nodes
  for networks, or among the `S0` susceptibles for well-mixed models); if `nothing`, treats
  `round(Int, coverage * S0)` susceptibles.
- `ve_sus ∈ [0, 1]`: susceptibility efficacy (`s_i^(1) = 1 - ve_sus` if leaky, or `0` with
  probability `ve_sus` if `all_or_nothing = true`).
- `ve_inf ∈ [0, 1]`: infectiousness reduction (`ι_i^(1) = 1 - ve_inf`) for breakthrough
  infections among treated individuals.

Guarantees exact pathwise identities `TE = NDE + NIE = PIE + TDE`, `untreated.nde == 0`,
and zero defiers under monotone protection (`0 <= ve_sus <= 1`, `0 <= ve_inf <= 1`).
"""
function decompose_direct_indirect(prob::SellkeProblem;
                                   treated::Union{Nothing, AbstractVector{<:Integer}} = nothing,
                                   coverage::Real = 0.5,
                                   ve_sus::Real = 0.6,
                                   ve_inf::Real = 0.0,
                                   all_or_nothing::Bool = false,
                                   contact::Union{Nothing, AbstractContactStructure} = nothing,
                                   initial_infected::AbstractVector{<:Integer} = Int[],
                                   n_replicates::Integer = 400,
                                   seed::Integer = 1)::InterferenceDecompositionResult
    M = Int(n_replicates)
    M >= 2 || throw(ArgumentError("decompose_direct_indirect requires n_replicates >= 2; got $M."))
    (0.0 <= Float64(ve_sus) <= 1.0 && 0.0 <= Float64(ve_inf) <= 1.0) ||
        throw(ArgumentError("ve_sus and ve_inf must lie in [0, 1]; got ve_sus=$ve_sus, ve_inf=$ve_inf."))
    (0.0 <= Float64(coverage) <= 1.0) ||
        throw(ArgumentError("coverage must lie in [0, 1]; got $coverage."))

    ve_s = Float64(ve_sus)
    ve_i = Float64(ve_inf)

    rep = prob.report
    ad = rep.structural.adapted
    auto_exits_vec = _get_cached_auto_exits_vec(rep)
    sus_dists, inf_dists = _get_cached_het_dists(rep)
    !isempty(_compile_driven_thresholds(rep)) &&
        throw(ArgumentError("`decompose_direct_indirect` requires standard `Exp(1)` Sellke thresholds (no custom `[threshold]`)."))
    d_sus_intrinsic = nothing

    # Determine population size, founders, susceptible mask, and treated mask
    if contact === nothing
        (rep.level === :final_size && rep.level1 !== nothing) ||
            throw(ArgumentError("Well-mixed `decompose_direct_indirect` requires a Level-1 `:final_size` model; got `:$(rep.level)`."))
        l1 = rep.level1
        length(l1.classes) == 1 ||
            throw(ArgumentError("`decompose_direct_indirect` requires a single driven susceptible class."))
        s_sp = l1.classes[1]
        d_sus_intrinsic = sus_dists[s_sp]
        S0 = prob.u0[s_sp]
        plan = _get_cached_driven_plan(rep, prob.exit_grouping)
        struct_driven_set = Set(rep.structural.driven)
        founder_comps = Int[]
        for a in plan.active_auto
            spec_a = auto_exits_vec[a]
            has_inf_or_k = (inf_dists[a] !== nothing)
            if _should_skip_pruned_driven_founder(a, struct_driven_set, spec_a, has_inf_or_k)
                continue
            end
            for _ in 1:prob.u0[a]
                push!(founder_comps, a)
            end
        end
        n_f = length(founder_comps)
        N = n_f + S0
        is_founder = falses(N)
        is_founder[1:n_f] .= true
        sus_ids = collect((n_f + 1):N)

        is_treated = falses(N)
        if treated !== nothing
            for idx in treated
                (1 <= idx <= S0) || throw(ArgumentError("Well-mixed treated index $idx out of 1:$S0."))
                is_treated[n_f + idx] = true
            end
        else
            n_tr = round(Int, Float64(coverage) * S0)
            for k in 1:n_tr
                is_treated[n_f + k] = true
            end
        end

        n_sp = length(ad.species)
        inf_pos_vec = zeros(Int, n_sp)
        for (idx_c, sp_c) in enumerate(l1.infectious)
            inf_pos_vec[sp_c] = idx_c
        end
        B_row = vec(l1.B[1, :])
        P_row = vec(l1.P[1, :])
        noise_cls = something(findfirst(==(s_sp), rep.structural.driven), 1)
    else
        np_net = _get_cached_network_params(rep)
        inf_sps = [sp for (sp, v) in np_net.κ_by_comp if v > 0.0]
        length(inf_sps) == 1 ||
            throw(ArgumentError("Network `decompose_direct_indirect` requires a single infectious compartment; got $(length(inf_sps))."))
        inf_sp = inf_sps[1]
        κ_inf = np_net.κ_by_comp[inf_sp]
        spec_inf = auto_exits_vec[inf_sp]
        d_inf = if spec_inf !== nothing && spec_inf.policy === :markov && length(spec_inf.rx_idxs) == 1
            Distributions.Exponential(1.0 / spec_inf.total_rate)
        elseif spec_inf !== nothing && spec_inf.policy === :competing && length(spec_inf.dists) == 1
            spec_inf.dists[1]
        else
            throw(ArgumentError("Network `decompose_direct_indirect` requires a single-exit autonomous infectious compartment."))
        end

        N = contact isa NetworkContact ? contact.N :
            contact isa Households ? contact.N :
            throw(ArgumentError("Unsupported contact structure `$(typeof(contact))`; use `NetworkContact` or `Households`."))
        node_comp = _select_initial_infected_nodes(N, prob.u0, np_net.s_sp,
                                                   rep.structural.autonomous, Int.(collect(initial_infected)),
                                                   rep.structural.counter_indices)
        d_sus_intrinsic = sus_dists[np_net.s_sp]
        any(i -> node_comp[i] != np_net.s_sp && node_comp[i] != inf_sp &&
                 auto_exits_vec[node_comp[i]] !== nothing &&
                 auto_exits_vec[node_comp[i]].policy !== :absorbing, 1:N) &&
            throw(ArgumentError("Network `decompose_direct_indirect` currently requires all active initial non-susceptible founders to start in the infectious compartment (multi-stage network founders such as `E0 > 0` are not yet supported)."))
        is_founder = BitVector([node_comp[i] == inf_sp for i in 1:N])
        sus_ids = [i for i in 1:N if node_comp[i] == np_net.s_sp]
        S0 = length(sus_ids)

        is_treated = falses(N)
        if treated !== nothing
            for idx in treated
                (1 <= idx <= N) || throw(ArgumentError("Network treated node $idx out of 1:$N."))
                node_comp[idx] == np_net.s_sp && (is_treated[idx] = true)
            end
        else
            n_tr = round(Int, Float64(coverage) * S0)
            for k in 1:n_tr
                is_treated[sus_ids[k]] = true
            end
        end
    end

    S0 >= 1 || throw(ArgumentError("decompose_direct_indirect requires at least 1 initial susceptible."))
    n_tr_total = count(i -> is_treated[i], sus_ids)
    n_untr_total = S0 - n_tr_total

    # Per-replicate accumulators
    te_rep = zeros(Float64, M)
    nde_rep = zeros(Float64, M)
    nie_rep = zeros(Float64, M)
    pie_rep = zeros(Float64, M)
    tde_rep = zeros(Float64, M)
    ar0_rep = zeros(Float64, M)
    ar1_rep = zeros(Float64, M)

    tr_sums = zeros(Float64, 7)  # te, nde, nie, pie, tde, ar0, ar1
    un_sums = zeros(Float64, 7)
    strata_counts = zeros(Float64, 5)  # escaper, direct, herd, always_inf, defier
    max_id_err = 0.0

    s_base = ones(Float64, N)
    inf_base = ones(Float64, N)
    s_alt = Vector{Float64}(undef, N)
    inf_alt = Vector{Float64}(undef, N)
    Q = Vector{Float64}(undef, N)
    H_or_D = Vector{Float64}(undef, N)

    for rep_i in 1:M
        noise = SellkeNoise(seed, rep_i)
        @inbounds for i in 1:N
            Q[i] = draw_exp(noise, LANE_Q_IND, 1, 0, i)
            α_i = d_sus_intrinsic === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_SUS, d_sus_intrinsic, 1, 0, i)
            s_base[i] = α_i
            if is_treated[i]
                if all_or_nothing
                    u_aon = draw_uniform(noise, LANE_HET_SUS, 1, 1, i)
                    s_alt[i] = u_aon < ve_s ? 0.0 : α_i
                else
                    s_alt[i] = α_i * (1.0 - ve_s)
                end
                inf_alt[i] = 1.0 - ve_i
            else
                s_alt[i] = α_i
                inf_alt[i] = 1.0
            end
        end

        if contact === nothing
            # Draw exogenous individual total infectious hazard H_i (identical across both worlds)
            for k in 1:n_f
                eid = pack_entity_id(0, k)
                ΔL, _ = _trace_l1_individual_hazard(rep, auto_exits_vec, inf_dists, inf_pos_vec,
                                                    B_row, founder_comps[k], eid, noise)
                H_or_D[k] = ΔL
            end
            for k in 1:S0
                eid = pack_entity_id(noise_cls, k)
                u_ent = _choose_entry_compartment(noise, P_row, l1.autonomous, eid)
                if u_ent !== nothing
                    ΔL, _ = _trace_l1_individual_hazard(rep, auto_exits_vec, inf_dists, inf_pos_vec,
                                                        B_row, u_ent, eid, noise)
                    H_or_D[n_f + k] = ΔL
                else
                    H_or_D[n_f + k] = 0.0
                end
            end

            inf0_wm, Λ0 = _wellmixed_sellke_closure(Q, H_or_D, s_base, inf_base, is_founder)
            inf1_wm, Λ1 = _wellmixed_sellke_closure(Q, H_or_D, s_alt, inf_alt, is_founder)
            Λ0_vec = nothing
            Λ1_vec = nothing
        else
            @inbounds for i in 1:N
                H_or_D[i] = draw_dwell(noise, d_inf, pack_entity_id(1, i), 1, 1)
            end
            inf0_wm, Λ0_vec = _network_sellke_closure(contact, κ_inf, Q, H_or_D, s_base, inf_base, is_founder)
            inf1_wm, Λ1_vec = _network_sellke_closure(contact, κ_inf, Q, H_or_D, s_alt, inf_alt, is_founder)
            Λ0 = 0.0
            Λ1 = 0.0
        end

        # Evaluate the four cross-world infection indicators for every initially susceptible i,
        # using exact external incoming pressure Λ_{-i} (subtracting individual i's own
        # contribution in well-mixed finite populations so an individual never infects itself).
        sum_y00 = 0.0; sum_y10 = 0.0; sum_y01 = 0.0; sum_y11 = 0.0
        tr_y00 = 0.0; tr_y10 = 0.0; tr_y01 = 0.0; tr_y11 = 0.0
        un_y00 = 0.0; un_y10 = 0.0; un_y01 = 0.0; un_y11 = 0.0

        @inbounds for i in sus_ids
            l0 = contact === nothing ?
                 (inf0_wm[i] ? max(0.0, Λ0 - inf_base[i] * H_or_D[i]) : Λ0) : Λ0_vec[i]
            l1_i = contact === nothing ?
                   (inf1_wm[i] ? max(0.0, Λ1 - inf_alt[i] * H_or_D[i]) : Λ1) : Λ1_vec[i]
            qi = Q[i]
            y00 = (s_base[i] * l0 >= qi) ? 1.0 : 0.0
            y10 = (s_alt[i]  * l0 >= qi) ? 1.0 : 0.0
            y01 = (s_base[i] * l1_i >= qi) ? 1.0 : 0.0
            y11 = (s_alt[i]  * l1_i >= qi) ? 1.0 : 0.0

            sum_y00 += y00; sum_y10 += y10; sum_y01 += y01; sum_y11 += y11
            if is_treated[i]
                tr_y00 += y00; tr_y10 += y10; tr_y01 += y01; tr_y11 += y11
            else
                un_y00 += y00; un_y10 += y10; un_y01 += y01; un_y11 += y11
            end

            # Four principal strata + defier check
            if y00 == 0.0 && y11 == 0.0
                strata_counts[1] += 1.0  # always_escaper
            elseif y00 == 1.0 && y10 == 0.0 && y11 == 0.0
                strata_counts[2] += 1.0  # directly_protected
            elseif y00 == 1.0 && y10 == 1.0 && y11 == 0.0
                strata_counts[3] += 1.0  # indirectly_protected (herd-saved)
            elseif y00 == 1.0 && y11 == 1.0
                strata_counts[4] += 1.0  # always_infected
            else
                strata_counts[5] += 1.0  # defier
            end
        end

        inv_S = 1.0 / Float64(S0)
        ar0 = sum_y00 * inv_S
        ar1 = sum_y11 * inv_S
        te = (sum_y11 - sum_y00) * inv_S
        nde = (sum_y10 - sum_y00) * inv_S
        nie = (sum_y11 - sum_y10) * inv_S
        pie = (sum_y01 - sum_y00) * inv_S
        tde = (sum_y11 - sum_y01) * inv_S

        err = max(abs(te - (nde + nie)), abs(te - (pie + tde)))
        err > max_id_err && (max_id_err = err)

        ar0_rep[rep_i] = ar0
        ar1_rep[rep_i] = ar1
        te_rep[rep_i] = te
        nde_rep[rep_i] = nde
        nie_rep[rep_i] = nie
        pie_rep[rep_i] = pie
        tde_rep[rep_i] = tde

        if n_tr_total > 0
            inv_t = 1.0 / Float64(n_tr_total)
            tr_sums[1] += (tr_y11 - tr_y00) * inv_t
            tr_sums[2] += (tr_y10 - tr_y00) * inv_t
            tr_sums[3] += (tr_y11 - tr_y10) * inv_t
            tr_sums[4] += (tr_y01 - tr_y00) * inv_t
            tr_sums[5] += (tr_y11 - tr_y01) * inv_t
            tr_sums[6] += tr_y00 * inv_t
            tr_sums[7] += tr_y11 * inv_t
        end
        if n_untr_total > 0
            inv_u = 1.0 / Float64(n_untr_total)
            un_sums[1] += (un_y11 - un_y00) * inv_u
            un_sums[2] += (un_y10 - un_y00) * inv_u
            un_sums[3] += (un_y11 - un_y10) * inv_u
            un_sums[4] += (un_y01 - un_y00) * inv_u
            un_sums[5] += (un_y11 - un_y01) * inv_u
            un_sums[6] += un_y00 * inv_u
            un_sums[7] += un_y11 * inv_u
        end
    end

    _mean_se(v::Vector{Float64}) = begin
        μ = sum(v) / Float64(M)
        sd = sqrt(sum((x - μ)^2 for x in v) / Float64(M - 1))
        (μ, sd / sqrt(Float64(M)))
    end

    ar0_m, _ = _mean_se(ar0_rep)
    ar1_m, _ = _mean_se(ar1_rep)
    te_m, te_se = _mean_se(te_rep)
    nde_m, nde_se = _mean_se(nde_rep)
    nie_m, nie_se = _mean_se(nie_rep)
    pie_m, pie_se = _mean_se(pie_rep)
    tde_m, tde_se = _mean_se(tde_rep)

    d_share = te_m != 0.0 ? (nde_m / te_m) : NaN
    i_share = te_m != 0.0 ? (nie_m / te_m) : NaN

    tr_nt = n_tr_total > 0 ?
        (te = tr_sums[1] / M, nde = tr_sums[2] / M, nie = tr_sums[3] / M,
         pie = tr_sums[4] / M, tde = tr_sums[5] / M,
         ar_base = tr_sums[6] / M, ar_alt = tr_sums[7] / M) :
        (te = NaN, nde = NaN, nie = NaN, pie = NaN, tde = NaN, ar_base = NaN, ar_alt = NaN)

    un_nt = n_untr_total > 0 ?
        (te = un_sums[1] / M, nde = un_sums[2] / M, nie = un_sums[3] / M,
         pie = un_sums[4] / M, tde = un_sums[5] / M,
         ar_base = un_sums[6] / M, ar_alt = un_sums[7] / M) :
        (te = NaN, nde = NaN, nie = NaN, pie = NaN, tde = NaN, ar_base = NaN, ar_alt = NaN)

    tot_ind = Float64(M) * Float64(S0)
    strata_nt = (
        always_escaper = strata_counts[1] / tot_ind,
        directly_protected = strata_counts[2] / tot_ind,
        indirectly_protected = strata_counts[3] / tot_ind,
        always_infected = strata_counts[4] / tot_ind,
        defier = strata_counts[5] / tot_ind,
    )
    se_nt = (te = te_se, nde = nde_se, nie = nie_se, pie = pie_se, tde = tde_se)

    return InterferenceDecompositionResult(
        ar0_m, ar1_m, te_m, nde_m, nie_m, pie_m, tde_m,
        d_share, i_share, tr_nt, un_nt, strata_nt, se_nt,
        max_id_err, M, S0, n_tr_total
    )
end

# ---------------------------------------------------------------------------
# 4. Probabilities of Causation (PN, PS, PNS) & SCM Coupling-Sensitivity Audit
# ---------------------------------------------------------------------------

"""
    CausationProbabilitiesResult

Exact Probabilities of Causation (Pearl 1999; Tian & Pearl 2000) for a binary outbreak
event `E ∈ {false, true}` under factual policy `a_0` vs. protective action `a_1`:
- `p0 = P(E(a_0) = 1)`, `p1 = P(E(a_1) = 1)`, `ate = p1 - p0`.
- `pns = P(E(a_0) = 1, E(a_1) = 0)`: Probability of Necessity and Sufficiency.
- `pn  = P(E(a_1) = 0 | E(a_0) = 1)`: Probability of Necessity (prevention).
- `ps  = P(E(a_0) = 1 | E(a_1) = 0)`: Probability of Sufficiency.
- `p_defier = P(E(a_0) = 0, E(a_1) = 1)`: fraction of paths where `a_1` worsened `E`.
- `pns_bounds`, `pn_bounds`, `ps_bounds`: exact Tian–Pearl / Fréchet–Hoeffding
  partial-identification bounds `(lo, hi)` determined purely from Rung-2 marginals `(p0, p1)`.
- `monotone_verified`: `true` iff empirically zero defiers were observed (`p_defier == 0.0`,
  in which case empirical `pns`, `pn`, and `ps` coincide with the Fréchet–Hoeffding /
  Tian–Pearl marginal lower bounds).
"""
struct CausationProbabilitiesResult
    p0::Float64
    p1::Float64
    ate::Float64
    pns::Float64
    pn::Float64
    ps::Float64
    p_defier::Float64
    pns_bounds::Tuple{Float64, Float64}
    pn_bounds::Tuple{Float64, Float64}
    ps_bounds::Tuple{Float64, Float64}
    monotone_verified::Bool
    n_samples::Int
end

function Base.show(io::IO, r::CausationProbabilitiesResult)
    println(io, "CausationProbabilitiesResult (n=$(r.n_samples), monotone=$(r.monotone_verified))")
    println(io, "  Rung-2 marginals : p0=$(round(r.p0; digits=4)), p1=$(round(r.p1; digits=4)), ATE=$(round(r.ate; digits=4))")
    println(io, "  PNS              : $(round(r.pns; digits=4))  (Tian–Pearl bounds: [$(round(r.pns_bounds[1]; digits=4)), $(round(r.pns_bounds[2]; digits=4))])")
    println(io, "  PN (prevention)  : $(round(r.pn; digits=4))  (Tian–Pearl bounds: [$(round(r.pn_bounds[1]; digits=4)), $(round(r.pn_bounds[2]; digits=4))])")
    println(io, "  PS               : $(round(r.ps; digits=4))  (Tian–Pearl bounds: [$(round(r.ps_bounds[1]; digits=4)), $(round(r.ps_bounds[2]; digits=4))])")
    println(io, "  P(defier)        : $(round(r.p_defier; digits=4))")
end

"""
    probabilities_of_causation(e0::AbstractVector{Bool}, e1::AbstractVector{Bool};
                               weights::Union{Nothing, AbstractVector{<:Real}} = nothing)
        -> CausationProbabilitiesResult

Compute Probabilities of Causation (`PNS`, `PN`, `PS`, `P(defier)`) and exact
Tian–Pearl / Fréchet–Hoeffding partial-identification bounds from paired binary event
indicators `(e0, e1)` (with optional non-negative importance/posterior weights).
"""
function probabilities_of_causation(e0::AbstractVector{Bool},
                                    e1::AbstractVector{Bool};
                                    weights::Union{Nothing, AbstractVector{<:Real}} = nothing)::CausationProbabilitiesResult
    n = length(e0)
    (n >= 1 && length(e1) == n) ||
        throw(ArgumentError("e0 and e1 must be non-empty vectors of equal length."))
    w = if weights === nothing
        fill(1.0 / Float64(n), n)
    else
        length(weights) == n || throw(ArgumentError("weights length must match e0/e1 ($n)."))
        wf = Float64.(collect(weights))
        (all(x -> isfinite(x) && x >= 0.0, wf) && sum(wf) > 0.0) ||
            throw(ArgumentError("weights must be finite, non-negative, and sum to > 0."))
        wf ./ sum(wf)
    end

    p0 = 0.0
    p1 = 0.0
    pns = 0.0
    p_def = 0.0
    @inbounds for i in 1:n
        wi = w[i]
        a = e0[i]
        b = e1[i]
        a && (p0 += wi)
        b && (p1 += wi)
        (a && !b) && (pns += wi)
        (!a && b) && (p_def += wi)
    end

    ate = p1 - p0
    pn = p0 > 0.0 ? (pns / p0) : NaN
    ps = (1.0 - p1) > 0.0 ? (pns / (1.0 - p1)) : NaN

    # Exact Tian–Pearl / Fréchet–Hoeffding bounds from Rung-2 marginals (p0, p1)
    pns_lo = max(0.0, p0 - p1)
    pns_hi = min(p0, 1.0 - p1)
    pn_bounds = p0 > 0.0 ? (pns_lo / p0, pns_hi / p0) : (NaN, NaN)
    ps_bounds = (1.0 - p1) > 0.0 ? (pns_lo / (1.0 - p1), pns_hi / (1.0 - p1)) : (NaN, NaN)

    return CausationProbabilitiesResult(
        p0, p1, ate, pns, pn, ps, p_def,
        (pns_lo, pns_hi), pn_bounds, ps_bounds,
        p_def == 0.0, n
    )
end

"""
    CouplingCausalRow

One row of [`causal_coupling_audit`](@ref) reporting Rung-2 marginals and Rung-3
Probabilities of Causation under a specific SCM noise coupling.
"""
struct CouplingCausalRow
    coupling::Symbol
    result::CausationProbabilitiesResult
end

"""
    causal_coupling_audit(prob_base::SellkeProblem, prob_alt::SellkeProblem, event_fn;
                          couplings = [:order_stat, :individual, :split, :independent],
                          n_replicates::Integer = 400,
                          seed::Integer = 1) -> Vector{CouplingCausalRow}

Audit Rung-2 invariance vs. Rung-3 coupling sensitivity across SCM noise couplings
(`:order_stat`, `:individual`, `:split`, `:independent`) for a binary outbreak event
`event_fn(u_end::Vector{Int}) -> Bool`.

Demonstrates transparently that marginal probabilities `(p0, p1)` and `ATE` are invariant
across all couplings (up to Monte Carlo error), while Rung-3 `PNS`, `PN`, `PS`, and
`P(defier)` stay within the exact Tian–Pearl bounds and collapse to the exact monotone
lower bound under monotone Sellke couplings.
"""
function causal_coupling_audit(prob_base::SellkeProblem,
                               prob_alt::SellkeProblem,
                               event_fn;
                               couplings::AbstractVector{Symbol} = [:order_stat, :individual, :split, :independent],
                               n_replicates::Integer = 400,
                               seed::Integer = 1)::Vector{CouplingCausalRow}
    M = Int(n_replicates)
    M >= 2 || throw(ArgumentError("causal_coupling_audit requires n_replicates >= 2; got $M."))
    if _has_susceptibility_kernels(prob_base.report.structural.adapted) ||
       _has_susceptibility_kernels(prob_alt.report.structural.adapted)
        throw(ArgumentError("`causal_coupling_audit` does not support continuous `@susceptibility` waning models."))
    end
    has_iv_or_flow = _has_problem_interventions(prob_base) || _has_problem_interventions(prob_alt) ||
                     _has_problem_flow(prob_base) || _has_problem_flow(prob_alt) ||
                     _has_infectivity_kernels(prob_base.report.structural.adapted) ||
                     _has_infectivity_kernels(prob_alt.report.structural.adapted) ||
                     !prob_base.report.structural.adapted.is_autonomous ||
                     !prob_alt.report.structural.adapted.is_autonomous
    sus_b, inf_b = _get_cached_het_dists(prob_base.report)
    sus_a, inf_a = _get_cached_het_dists(prob_alt.report)
    needs_ind = any(!isnothing, sus_b) || any(!isnothing, inf_b) ||
                any(!isnothing, sus_a) || any(!isnothing, inf_a) ||
                !isempty(_compile_driven_thresholds(prob_base.report)) ||
                !isempty(_compile_driven_thresholds(prob_alt.report)) ||
                prob_base.equivalence !== :counts || prob_alt.equivalence !== :counts

    saveat_b = isfinite(prob_base.tspan[2]) ? Float64[prob_base.tspan[2]] : nothing
    saveat_a = isfinite(prob_alt.tspan[2]) ? Float64[prob_alt.tspan[2]] : nothing
    is_rtc = (prob_base.report.level === :rtc || prob_alt.report.level === :rtc)

    rows = CouplingCausalRow[]
    for cpl in couplings
        e0 = BitVector(undef, M)
        e1 = BitVector(undef, M)
        if cpl === :split
            for r in 1:M
                sr = simulate_split_coupled(prob_base, prob_alt; seed = seed, replicate = r)
                e0[r] = Bool(event_fn(sr.u_base))
                e1[r] = Bool(event_fn(sr.u_alt))
            end
        elseif cpl === :order_stat
            is_rtc && throw(ArgumentError("causal_coupling_audit(:order_stat) does not support :rtc models."))
            alg = has_iv_or_flow ? SellkeHybrid() : (needs_ind ? SellkeIndividual() : SellkeOrderStat())
            for r in 1:M
                n_r = SellkeNoise(seed, r)
                sb = SciMLBase.solve(SciMLBase.remake(prob_base; noise = n_r), alg; saveat = saveat_b)
                sa = SciMLBase.solve(SciMLBase.remake(prob_alt; noise = n_r), alg; saveat = saveat_a)
                e0[r] = Bool(event_fn(sb.u[end]))
                e1[r] = Bool(event_fn(sa.u[end]))
            end
        elseif cpl === :individual
            is_rtc && throw(ArgumentError("causal_coupling_audit(:individual) does not support :rtc models."))
            alg = has_iv_or_flow ? SellkeHybrid(; force_per_agent = true) :
                                   SellkeIndividual(; force_per_agent = true)
            for r in 1:M
                n_r = SellkeNoise(seed, r)
                sb = SciMLBase.solve(SciMLBase.remake(prob_base; noise = n_r), alg; saveat = saveat_b)
                sa = SciMLBase.solve(SciMLBase.remake(prob_alt; noise = n_r), alg; saveat = saveat_a)
                e0[r] = Bool(event_fn(sb.u[end]))
                e1[r] = Bool(event_fn(sa.u[end]))
            end
        elseif cpl === :independent
            alg = is_rtc ? SellkeRTC() : (has_iv_or_flow ? SellkeHybrid() : (needs_ind ? SellkeIndividual() : SellkeOrderStat()))
            seed_alt = (seed % UInt64) ⊻ 0x517cc1b727220a95
            for r in 1:M
                sb = SciMLBase.solve(SciMLBase.remake(prob_base; noise = SellkeNoise(seed, r)), alg; saveat = saveat_b)
                sa = SciMLBase.solve(SciMLBase.remake(prob_alt; noise = SellkeNoise(seed_alt, r)), alg; saveat = saveat_a)
                e0[r] = Bool(event_fn(sb.u[end]))
                e1[r] = Bool(event_fn(sa.u[end]))
            end
        else
            throw(ArgumentError("Unknown coupling :$cpl; expected :independent, :order_stat, :individual, or :split."))
        end
        push!(rows, CouplingCausalRow(cpl, probabilities_of_causation(e0, e1)))
    end
    return rows
end
