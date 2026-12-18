# ===========================================================================
# Rao–Blackwellized Rare-Event Sellke Importance Sampling
# ===========================================================================
#
# Stacks four layers of variance reduction for rare epidemic exceedance
# probabilities P(Z >= k) (e.g., stuttering chains at R0 <= 1, spillover
# breakthrough, or intervention escape where P(Z >= k) can be 1e-12 or smaller):
#   1. Exact strictly-nonnegative log-space order-statistic DP integrating out
#      ALL S0 susceptibility thresholds Q_1..Q_{S0} analytically given dwells.
#   2. Automatic saddlepoint Esscher / scale tilting of non-Markovian dwell times
#      combined with (1) -> doubly variance-reduced `:rb_esscher` estimator.
#   3. Stopping-time Rényi order-statistic importance sampling (`:stopping_is`)
#      with 1-step lookahead RB and zero tail weight variance.
#   4. Parameter-space Rao–Blackwellization via critical β (`rare_event_exceedance_posterior`).

@inline function _logaddexp(a::Float64, b::Float64)::Float64
    if a == -Inf
        return b
    elseif b == -Inf
        return a
    elseif a >= b
        return a + log1p(exp(b - a))
    else
        return b + log1p(exp(a - b))
    end
end

@inline function _logbinom_pmf(m::Int, d::Int, logp::Float64, logq::Float64)::Float64
    (0 <= d <= m) || return -Inf
    r = min(d, m - d)
    lc = if r == 0
        0.0
    elseif r <= 1024
        # Exact falling-factorial log-ratio avoids loggamma(m+1) - loggamma(m-r+1) cancellation at huge m
        acc = 0.0
        @inbounds for j in 0:(r - 1)
            acc += log(Float64(m - j)) - log(Float64(j + 1))
        end
        acc
    else
        SpecialFunctions.loggamma(m + 1) - SpecialFunctions.loggamma(d + 1) -
        SpecialFunctions.loggamma(m - d + 1)
    end
    t1 = d == 0 ? 0.0 : d * logp
    t2 = (m - d) == 0 ? 0.0 : (m - d) * logq
    return lc + t1 + t2
end

@inline function _logbinom_tail(m::Int, d_min::Int, p::Float64, logp::Float64, logq::Float64)::Float64
    d_min <= 0 && return 0.0
    d_min > m && return -Inf
    (p <= 0.0 && !isfinite(logp)) && return -Inf
    # R25-L5: Evaluate exact log-tail branches BEFORE p >= 1.0 check so large dH (where p rounds to 1.0) preserves log1p(-exp(-dH))
    if d_min == m
        return m * logp
    elseif d_min == 1
        mlq = m * logq
        return mlq < -700.0 ? 0.0 : (mlq < -1.0 ? log1p(-exp(mlq)) : log(-expm1(mlq)))
    end
    p >= 1.0 && return 0.0
    # Exact regularized incomplete beta in log-space via Distributions.logccdf
    val = Float64(Distributions.logccdf(Binomial(m, p), d_min - 1))
    if isfinite(val) && val <= 0.0
        return val
    end
    # Fallback direct log-sum of upper tail terms if p is extreme
    acc = -Inf
    for d in d_min:m
        acc = _logaddexp(acc, _logbinom_pmf(m, d, logp, logq))
    end
    return min(0.0, acc)
end

"""
    rb_order_stat_logprob(H::AbstractVector{<:Real}, n::Integer;
                          input::Symbol = :hazard) -> Float64

Exact log-probability `log P(Q_(1) <= H[1], Q_(2) <= H[2], ..., Q_(k) <= H[k])` for
the first `k = length(H)` order statistics of `n >= k` i.i.d. `Exp(1)` Sellke thresholds
(when `input = :hazard`, default), or equivalently `log P(U_(1) <= u[1], ..., U_(k) <= u[k])`
for `Uniform(0, 1)` order statistics (when `input = :uniform`).

Uses a strictly nonnegative log-space Binomial interval DP directly in hazard increments
`ΔH_j = H_j - H_{j-1}` (zero alternating-sign cancellation even down to `1e-300`).
"""
function rb_order_stat_logprob(H::AbstractVector{<:Real}, n::Integer;
                               input::Symbol = :hazard)::Float64
    k = length(H)
    nf = Int(n)
    k == 0 && return 0.0
    (nf >= 0) || throw(ArgumentError("n must be >= 0; got $nf."))
    k > nf && return -Inf
    input in (:hazard, :uniform) ||
        throw(ArgumentError("input must be :hazard or :uniform; got :$input."))

    # Convert to non-decreasing hazard sequence H_seq
    H_seq = Vector{Float64}(undef, k)
    if input === :hazard
        @inbounds for j in 1:k
            hj = Float64(H[j])
            (hj >= 0.0 && !isnan(hj)) ||
                throw(ArgumentError("Hazard values must be non-negative and non-NaN; got $hj at index $j."))
            H_seq[j] = hj
        end
    else
        @inbounds for j in 1:k
            uj = Float64(H[j])
            (0.0 <= uj <= 1.0 && !isnan(uj)) ||
                throw(ArgumentError("Uniform bounds must lie in [0, 1]; got $uj at index $j."))
            H_seq[j] = uj >= 1.0 ? Inf : -log1p(-uj)
        end
    end
    @inbounds for j in 2:k
        if H_seq[j] < H_seq[j - 1]
            # Monotone envelope: Q_(j) <= H_j and Q_(j-1) <= Q_(j) implies effective upper bound
            # For non-decreasing Sellke cumulative hazards H_j >= H_{j-1} always holds;
            # enforce valid ordering by tightening earlier bounds if user passes non-monotone vector.
            for m in (j - 1):-1:1
                if H_seq[m] > H_seq[j]
                    H_seq[m] = H_seq[j]
                else
                    break
                end
            end
        end
    end
    H_seq[1] == 0.0 && return -Inf

    # State: lp[r + 1] = log P(N(H_1)>=1, ..., N(H_j)>=j, N(H_j) = r) for r = 0..(k-1)
    #        lp_ge_k   = log P(N(H_1)>=1, ..., N(H_j)>=j, N(H_j) >= k)
    lp = fill(-Inf, k)
    lp_next = fill(-Inf, k)
    lp[1] = 0.0  # r = 0 at H_0 = 0
    lp_ge_k = -Inf

    H_prev = 0.0
    for j in 1:k
        Hj = H_seq[j]
        fill!(lp_next, -Inf)
        lp_ge_k_next = lp_ge_k

        if isinf(Hj)
            # Every surviving threshold crosses with probability 1
            for r_prev in (j - 1):(k - 1)
                val = lp[r_prev + 1]
                isfinite(val) || continue
                lp_ge_k_next = _logaddexp(lp_ge_k_next, val)
            end
            lp, lp_next = lp_next, lp
            lp_ge_k = lp_ge_k_next
            H_prev = Hj
            continue
        end

        dH = Hj - H_prev
        if dH <= 0.0
            # No new crossings: keep states with r >= j
            @inbounds for r in j:(k - 1)
                lp_next[r + 1] = lp[r + 1]
            end
        else
            p = -expm1(-dH)
            logp = dH > 1.0 ? log1p(-exp(-dH)) : log(p)
            logq = -dH
            @inbounds for r_prev in (j - 1):(k - 1)
                base_lp = lp[r_prev + 1]
                isfinite(base_lp) || continue
                m = nf - r_prev
                r_lo = max(j, r_prev)
                for r in r_lo:(k - 1)
                    d = r - r_prev
                    lp_next[r + 1] = _logaddexp(lp_next[r + 1], base_lp + _logbinom_pmf(m, d, logp, logq))
                end
                # Absorbing state r >= k
                d_min = k - r_prev
                lt = _logbinom_tail(m, d_min, p, logp, logq)
                if isfinite(lt)
                    lp_ge_k_next = _logaddexp(lp_ge_k_next, base_lp + lt)
                end
            end
        end
        lp, lp_next = lp_next, lp
        lp_ge_k = lp_ge_k_next
        H_prev = Hj
    end
    return min(0.0, lp_ge_k)
end

"""
    rb_order_stat_prob(H::AbstractVector{<:Real}, n::Integer;
                       input::Symbol = :hazard) -> Float64

Exact probability `P(Q_(1) <= H[1], ..., Q_(k) <= H[k]) = exp(rb_order_stat_logprob(H, n; input))`.
"""
rb_order_stat_prob(H::AbstractVector{<:Real}, n::Integer; input::Symbol = :hazard)::Float64 =
    exp(rb_order_stat_logprob(H, n; input = input))

# ---------------------------------------------------------------------------
# Automatic Esscher / Scale Tilting of Non-Markovian Dwell Times
# ---------------------------------------------------------------------------

function _build_tilted_dwell(d::UnivariateDistribution, μ_target::Float64,
                             explicit_tilt::Union{Symbol, Real})
    if d isa Dirac || (d isa LogNormal && Float64(d.σ) == 0.0)
        return (d_tilt = d, tilt_param = 0.0, tilted = false)
    end
    μ0 = _dist_mean_safe(d)
    if explicit_tilt isa Real
        tf = Float64(explicit_tilt)
        (isfinite(tf) && tf >= 0.0) || throw(ArgumentError("tilt must be :auto or a finite number >= 0."))
        tf == 0.0 && return (d_tilt = d, tilt_param = 0.0, tilted = false)
        if d isa Exponential
            θ0 = Float64(Distributions.scale(d))
            one_m_tθ = 1.0 - tf * θ0
            one_m_tθ > 0.0 || throw(ArgumentError("Exponential tilt=$tf must satisfy tilt * scale < 1 (scale=$θ0)."))
            θ_t = θ0 / one_m_tθ
            (isfinite(θ_t) && θ_t > 0.0) || throw(ArgumentError("Exponential tilt=$tf overflows tilted scale (scale=$θ0)."))
            return (d_tilt = Exponential(θ_t), tilt_param = tf, tilted = true)
        elseif d isa Gamma || d isa Erlang
            α = Float64(Distributions.shape(d))
            θ0 = Float64(Distributions.scale(d))
            one_m_tθ = 1.0 - tf * θ0
            one_m_tθ > 0.0 || throw(ArgumentError("Gamma/Erlang tilt=$tf must satisfy tilt * scale < 1 (scale=$θ0)."))
            θ_t = θ0 / one_m_tθ
            (isfinite(θ_t) && θ_t > 0.0) || throw(ArgumentError("Gamma/Erlang tilt=$tf overflows tilted scale (scale=$θ0)."))
            return (d_tilt = Gamma(α, θ_t), tilt_param = tf, tilted = true)
        elseif d isa LogNormal
            d_t = LogNormal(d.μ + tf, d.σ)
            return d_t == d ? (d_tilt = d, tilt_param = 0.0, tilted = false) : (d_tilt = d_t, tilt_param = tf, tilted = true)
        elseif d isa Weibull
            α, θ0 = Float64(Distributions.shape(d)), Float64(Distributions.scale(d))
            θ_t = tf < 1e-4 ? (θ0 + θ0 * expm1(tf)) : exp(log(θ0) + tf)
            (isfinite(θ_t) && θ_t > 0.0) || throw(ArgumentError("Weibull tilt=$tf overflows scale (scale=$θ0)."))
            return θ_t == θ0 ? (d_tilt = d, tilt_param = 0.0, tilted = false) : (d_tilt = Weibull(α, θ_t), tilt_param = tf, tilted = true)
        else
            return (d_tilt = d, tilt_param = 0.0, tilted = false)
        end
    end

    # :auto saddlepoint / target-mean tilting
    if !(isfinite(μ0) && μ0 > 0.0) || μ_target <= μ0 * 1.02
        return (d_tilt = d, tilt_param = 0.0, tilted = false)
    end
    ratio = clamp(μ_target / μ0, 1.0, 25.0)
    if d isa Exponential
        θ0 = Float64(Distributions.scale(d))
        θ_new = θ0 * ratio
        isfinite(θ_new) || return (d_tilt = d, tilt_param = 0.0, tilted = false)
        η = (1.0 - 1.0 / ratio) / θ0
        return (d_tilt = Exponential(θ_new), tilt_param = η, tilted = true)
    elseif d isa Gamma || d isa Erlang
        α = Float64(Distributions.shape(d))
        θ0 = Float64(Distributions.scale(d))
        θ_new = θ0 * ratio
        isfinite(θ_new) || return (d_tilt = d, tilt_param = 0.0, tilted = false)
        η = (1.0 - 1.0 / ratio) / θ0
        return (d_tilt = Gamma(α, θ_new), tilt_param = η, tilted = true)
    elseif d isa LogNormal
        δ = log(ratio)
        μ_new = d.μ + δ
        isfinite(μ_new) || return (d_tilt = d, tilt_param = 0.0, tilted = false)
        return (d_tilt = LogNormal(μ_new, d.σ), tilt_param = δ, tilted = true)
    elseif d isa Weibull
        α, θ0 = Float64(Distributions.shape(d)), Float64(Distributions.scale(d))
        θ_new = θ0 * ratio
        isfinite(θ_new) || return (d_tilt = d, tilt_param = 0.0, tilted = false)
        return (d_tilt = Weibull(α, θ_new), tilt_param = log(ratio), tilted = true)
    else
        return (d_tilt = d, tilt_param = 0.0, tilted = false)
    end
end

@inline function _log_dwell_lr(d_orig::UnivariateDistribution, d_tilt::UnivariateDistribution,
                               x::Float64)::Float64
    if d_orig isa Exponential && d_tilt isa Exponential
        θ0 = Float64(Distributions.scale(d_orig))
        θ1 = Float64(Distributions.scale(d_tilt))
        θ0 == θ1 && return 0.0
        log_r = (0.5 * θ0 <= θ1 <= 2.0 * θ0) ? log1p((θ1 - θ0) / θ0) : (log(θ1) - log(θ0))
        diff_x = if x <= 0.0
            0.0
        else
            Δθ = θ1 - θ0
            copysign(1.0, Δθ) * exp(log(x) + log(abs(Δθ)) - log(θ0) - log(θ1))
        end
        return log_r - diff_x
    elseif (d_orig isa Gamma || d_orig isa Erlang) && d_tilt isa Gamma
        α = Float64(Distributions.shape(d_orig))
        θ0 = Float64(Distributions.scale(d_orig))
        θ1 = Float64(Distributions.scale(d_tilt))
        θ0 == θ1 && return 0.0
        log_r = (0.5 * θ0 <= θ1 <= 2.0 * θ0) ? log1p((θ1 - θ0) / θ0) : (log(θ1) - log(θ0))
        diff_x = if x <= 0.0
            0.0
        else
            Δθ = θ1 - θ0
            copysign(1.0, Δθ) * exp(log(x) + log(abs(Δθ)) - log(θ0) - log(θ1))
        end
        return α * log_r - diff_x
    elseif d_orig isa Weibull && d_tilt isa Weibull &&
           Float64(Distributions.shape(d_orig)) == Float64(Distributions.shape(d_tilt))
        α = Float64(Distributions.shape(d_orig))
        θ0 = Float64(Distributions.scale(d_orig))
        θ1 = Float64(Distributions.scale(d_tilt))
        θ0 == θ1 && return 0.0
        # R25-M14: Near-unity log1p ratio preserves adjacent-ULP scale differences (e.g. θ1 = nextfloat(θ0))
        @inline _lr_ratio(a::Float64, b::Float64)::Float64 =
            (0.5 * b <= a <= 2.0 * b) ? log1p((a - b) / b) : (log(a) - log(b))
        log_θ_ratio = _lr_ratio(θ0, θ1)
        x == 0.0 && return -α * log_θ_ratio
        # R24-M18: Evaluate (x/θ)^α in log-space so fractional α < 1 never overflows x/θ before exponentiation
        diff = if θ0 <= θ1
            exp(α * _lr_ratio(x, θ0)) * (-expm1(α * log_θ_ratio))
        else
            -(exp(α * _lr_ratio(x, θ1)) * (-expm1(-α * log_θ_ratio)))
        end
        return -α * log_θ_ratio - diff
    elseif d_orig isa LogNormal && d_tilt isa LogNormal &&
           Float64(d_orig.σ) == Float64(d_tilt.σ) && Float64(d_orig.σ) > 0.0
        μ0 = Float64(d_orig.μ)
        μ1 = Float64(d_tilt.μ)
        σ = Float64(d_orig.σ)
        μ0 == μ1 && return 0.0
        isinf(x) && return (μ1 > μ0 ? -Inf : Inf)
        x <= 0.0 && return (μ1 > μ0 ? Inf : -Inf)
        mid = 0.5 * μ0 + 0.5 * μ1
        d_mid = log(x) - mid
        d_mid == 0.0 && return 0.0
        return -(d_mid / σ) * ((μ1 - μ0) / σ)
    else
        return Float64(Distributions.logpdf(d_orig, x)) - Float64(Distributions.logpdf(d_tilt, x))
    end
end

# ---------------------------------------------------------------------------
# RareEventResult & rare_event_final_size
# ---------------------------------------------------------------------------

"""
    RareEventResult

Summary of a rare-event final-size exceedance probability estimate `P(Z >= k)`:
- `prob`: unbiased point estimate of `P(Z >= k)`
- `se`: Monte Carlo standard error
- `ci95`: 95% confidence interval `(max(0, prob - 1.96*se), min(1, prob + 1.96*se))`
- `rel_error`: relative standard error `se / prob` (`0.0` if exact)
- `ess`: effective sample size `(∑ w_i)^2 / ∑ w_i^2` across estimator contributions
- `n_samples`: number of Monte Carlo replicates used
- `method`: `:rb_esscher`, `:rb_plain`, `:stopping_is`, `:naive_mc`, or `:beta_rb`
- `tilt_param`: tilting parameter used (`0.0` if untitled)
- `vrf_vs_mc`: theoretical variance reduction factor relative to naive binomial MC
  `p * (1 - p) / (n_samples * se^2)`
- `k`: exceedance threshold
"""
struct RareEventResult
    prob::Float64
    se::Float64
    ci95::Tuple{Float64, Float64}
    rel_error::Float64
    ess::Float64
    n_samples::Int
    method::Symbol
    tilt_param::Float64
    vrf_vs_mc::Float64
    k::Int
end

function _summarize_rare_estimates(log_est::Vector{Float64}, method::Symbol,
                                   tilt_param::Float64, k::Int)::RareEventResult
    M = length(log_est)
    if any(isnan, log_est)
        return RareEventResult(NaN, NaN, (NaN, NaN), NaN, NaN, M, method, tilt_param, NaN, k)
    end
    # Work in log-space shifted by max to avoid Float64 underflow when prob ~ 1e-100
    lmax = maximum(log_est)
    if lmax == -Inf
        # Zero observed hits: Clopper-Pearson exact 95% upper confidence bound is only valid
        # for unweighted Bernoulli (:naive_mc); weighted IS estimators report (0.0, NaN).
        upper_ci = (method === :naive_mc && M >= 1) ? (1.0 - 0.05^(1.0 / Float64(M))) : NaN
        return RareEventResult(0.0, 0.0, (0.0, upper_ci), Inf, 0.0, M, method, tilt_param, 1.0, k)
    elseif !isfinite(lmax)
        return RareEventResult(Inf, NaN, (NaN, NaN), NaN, 0.0, M, method, tilt_param, NaN, k)
    end
    scaled = [isfinite(le) ? exp(le - lmax) : 0.0 for le in log_est]
    s_mean = sum(scaled) / M
    s_var = M > 1 ? sum((x - s_mean)^2 for x in scaled) / (M - 1) : 0.0
    s_se = sqrt(s_var / M)

    prob = exp(lmax) * s_mean
    se = exp(lmax) * s_se
    rel_err = s_mean > 0.0 ? s_se / s_mean : 0.0
    sum_w = sum(scaled)
    sum_w2 = sum(x * x for x in scaled)
    ess = sum_w2 > 0.0 ? (sum_w * sum_w) / sum_w2 : 0.0
    vrf = if se > 0.0 && prob > 0.0 && prob < 1.0
        exp(log1p(-prob) + log(s_mean) - log(Float64(M)) - lmax - 2.0 * log(s_se))
    elseif se == 0.0 && prob > 0.0 && method !== :naive_mc
        Inf
    else
        1.0
    end
    ci = if method === :naive_mc && se == 0.0 && prob >= 1.0 - 1e-15 && M >= 1
        # All M Bernoulli draws hit: Clopper-Pearson exact 95% one-sided lower bound
        (0.05^(1.0 / Float64(M)), 1.0)
    else
        (max(0.0, prob - 1.96 * se), min(1.0, prob + 1.96 * se))
    end
    return RareEventResult(prob, se, ci, rel_err, ess, M, method, tilt_param, vrf, k)
end

function _verify_symbolic_sir_linearity(prob::SellkeProblem, plan, s_idx::Int, i_idx::Int,
                                        abs_sp::Union{Nothing, Int}, N::Float64, fname::String;
                                        keep_param::Union{Nothing, Int} = nothing)
    ad = prob.report.structural.adapted
    sc = prob.report.structural
    n_sp = length(ad.species)
    counter_set = Set(sc.counter_indices)
    grp_rxs = plan.groups[1].rx_idxs
    Base.@lock _SYMBOLICS_LOCK begin
        prop_sum = sum(ad.reactions[r].propensity_expr for r in grp_rxs)
        sub_dict = Dict{Any, Any}()
        for (pi, p_sym) in enumerate(ad.parameters)
            pi == keep_param && continue
            sub_dict[p_sym] = prob.report.param_values[p_sym]
        end
        # Substitute strictly invariant passive species (net == 0 across all active reactions) to their u0
        passive_sps = Set{Int}()
        for sp in 1:n_sp
            (sp == s_idx || sp == i_idx || sp == abs_sp || sp in counter_set) && continue
            if all(r -> all(pr -> pr[1] != sp || pr[2] == 0, ad.reactions[r].net), prob.report.active_reactions)
                sub_dict[ad.species[sp]] = Float64(prob.u0[sp])
                push!(passive_sps, sp)
            end
        end
        # Substitute conserved total population when every active reaction preserves sum over non-counter species
        cons_sps = Int[sp for sp in 1:n_sp if !(sp in counter_set)]
        is_conserved = !isempty(cons_sps) &&
                       all(r -> sum(dn for (si, dn) in ad.reactions[r].net if si in cons_sps; init = 0) == 0,
                           prob.report.active_reactions)
        if is_conserved && abs_sp !== nothing && abs_sp in cons_sps
            rem_sum = N - sum(Float64(prob.u0[sp]) for sp in passive_sps; init = 0.0)
            other_expr = sum(ad.species[sp] for sp in cons_sps if sp != abs_sp && !(sp in passive_sps); init = 0)
            sub_dict[ad.species[abs_sp]] = rem_sum - other_expr
        end
        prop_sub = Symbolics.substitute(prop_sum, sub_dict)
        coeff_expr = try
            Symbolics.simplify(prop_sub / (ad.species[s_idx] * ad.species[i_idx]); expand = true)
        catch
            throw(ArgumentError("`$fname` could not symbolically certify that infection propensity is bilinear in `$(ad.species_names[s_idx]) * $(ad.species_names[i_idx])`."))
        end
        vars = Symbolics.get_variables(coeff_expr)
        for v in vars
            if _find_species_index(Symbolics.unwrap(v), ad.species) !== nothing
                throw(ArgumentError("`$fname` requires infection propensity strictly bilinear in `$(ad.species_names[s_idx]) * $(ad.species_names[i_idx])` modulo conserved population; residual still depends on species `$v`."))
            end
        end
        if keep_param !== nothing
            p_sym = ad.parameters[keep_param]
            lin_expr = try
                Symbolics.simplify(coeff_expr / p_sym; expand = true)
            catch
                throw(ArgumentError("`$fname` could not symbolically certify linearity in parameter `:$(ad.parameter_names[keep_param])`."))
            end
            p_vars = Symbolics.get_variables(lin_expr)
            if any(v -> isequal(Symbolics.unwrap(v), Symbolics.unwrap(p_sym)), p_vars)
                throw(ArgumentError("`$fname` requires per-susceptible infection hazard strictly linear in parameter `:$(ad.parameter_names[keep_param])`; symbolic coefficient still depends on it."))
            end
        end
    end
    return nothing
end

function _verify_linear_sir_hazard(prob::SellkeProblem, plan, s_idx::Int, i_idx::Int, abs_sp::Union{Nothing, Int},
                                   N::Float64, t0::Float64, h_at_I1::Float64, u0_vec, fname::String;
                                   u_inert_base::Union{Nothing, Vector{Float64}} = nothing)
    _verify_symbolic_sir_linearity(prob, plan, s_idx, i_idx, abs_sp, N, fname)
    n_sp = length(u0_vec)
    base_vec = u_inert_base === nothing ? zeros(Float64, n_sp) : u_inert_base
    N_dyn = max(0.0, N - sum(base_vec))
    h_buf = zeros(Float64, length(plan.driven_rx_list))
    @inline function eval_h(u_p::Vector{Float64})::Float64
        plan.driven_h_eval(h_buf, u_p, t0)
        return sum(h_buf[p] for p in plan.grp_rx_pos[1])
    end
    # 1. Zero-infectiousness check (rejects spontaneous / constant background hazards)
    u_zero = copy(base_vec)
    if abs_sp !== nothing && abs_sp != i_idx
        u_zero[s_idx] = 1.0
        u_zero[abs_sp] = max(0.0, N_dyn - 1.0)
    else
        u_zero[s_idx] = max(1.0, N_dyn)
    end
    h0 = eval_h(u_zero)
    if abs(h0) > 1e-10 * max(1.0, h_at_I1)
        throw(ArgumentError("`$fname` requires per-susceptible infection hazard proportional to I (detected nonzero hazard $h0 at I = 0)."))
    end

    # 2. Multi-point linearity in I at constant N (including non-integer points and actual u0[i_idx]
    #    to defeat polynomial/Hill probes like 1 + (I-1)*(I-2)!)
    i_probes = Float64[0.37, 1.63, 2.0, 2.71, 3.0]
    u0_i = Float64(u0_vec[i_idx])
    if u0_i > 0.0 && u0_i <= N_dyn
        push!(i_probes, u0_i)
    end
    for iv in i_probes
        if abs_sp !== nothing && abs_sp != i_idx
            (1.0 + iv <= N_dyn + 1e-9) || continue
            u_p = copy(base_vec)
            u_p[s_idx] = 1.0
            u_p[i_idx] = iv
            u_p[abs_sp] = max(0.0, N_dyn - 1.0 - iv)
        else
            (iv < N_dyn - 1e-6) || continue
            u_p = copy(base_vec)
            u_p[s_idx] = N_dyn - iv
            u_p[i_idx] = iv
        end
        hv = eval_h(u_p)
        if !isapprox(hv, iv * h_at_I1; rtol = 1e-6, atol = 1e-12)
            throw(ArgumentError("`$fname` requires per-susceptible infection hazard linear in the infectious count at constant N; detected nonlinear/non-conserved hazard at I=$iv."))
        end
    end

    # 3. Independence from S at constant N (rejects β/(S+I) and S-dependent hazards)
    for sv in (0.5, 1.37, 2.0)
        if abs_sp !== nothing && abs_sp != i_idx
            (sv + 1.0 <= N_dyn + 1e-9) || continue
            u_ps = copy(base_vec)
            u_ps[s_idx] = sv
            u_ps[i_idx] = 1.0
            u_ps[abs_sp] = max(0.0, N_dyn - 1.0 - sv)
        else
            (sv < N_dyn && sv > 0.0) || continue
            u_ps = copy(base_vec)
            u_ps[s_idx] = sv
            u_ps[i_idx] = 1.0
        end
        hvs = eval_h(u_ps)
        if !isapprox(hvs, h_at_I1; rtol = 1e-6, atol = 1e-12)
            throw(ArgumentError("`$fname` requires per-susceptible infection hazard independent of S at constant N (rejected non-conserved denominator such as β/(S+I))."))
        end
    end

    # 4. Joint (S, I) interaction probes at constant N (defeats terms like (S - 1)*(I - 1) that vanish on S=1 or I=1)
    joint_probes = Tuple{Float64, Float64}[(1.37, 1.63), (0.61, 2.29), (2.0, 2.0)]
    u0_s = Float64(u0_vec[s_idx])
    if u0_s > 0.0 && u0_i > 0.0 && u0_s + u0_i <= N_dyn + 1e-9
        push!(joint_probes, (u0_s, u0_i))
    end
    for (sv, iv) in joint_probes
        u_pj = copy(base_vec)
        if abs_sp !== nothing && abs_sp != i_idx
            (sv + iv <= N_dyn + 1e-9) || continue
            u_pj[s_idx] = sv
            u_pj[i_idx] = iv
            u_pj[abs_sp] = max(0.0, N_dyn - sv - iv)
        else
            abs(sv + iv - N_dyn) <= 1e-9 || continue
            u_pj[s_idx] = sv
            u_pj[i_idx] = iv
        end
        hvj = eval_h(u_pj)
        if !isapprox(hvj, iv * h_at_I1; rtol = 1e-6, atol = 1e-12)
            throw(ArgumentError("`$fname` requires per-susceptible infection hazard linear in I and independent of S at constant N; detected interaction/nonlinearity at (S=$sv, I=$iv)."))
        end
    end
    return nothing
end

function _extract_single_sir_params(prob::SellkeProblem;
                                    allow_susceptibility_kernel::Bool = false,
                                    allow_infectivity_kernel::Bool = false,
                                    allow_latent_stages::Bool = true)
    sc = prob.report.structural
    ad = sc.adapted
    if _has_problem_flow(prob) || _has_problem_interventions(prob) ||
       !ad.is_autonomous || any(rx -> rx.time_dependent, ad.reactions)
        throw(ArgumentError("Requires an autonomous closed SIR/SEIR SellkeProblem without continuous flows or interventions."))
    end
    if any(r -> sc.reaction_kinds[r] === :entry, prob.report.active_reactions)
        throw(ArgumentError("Requires a closed population without entry/birth reactions."))
    end
    if any(r -> sc.reaction_kinds[r] === :general_rtc, prob.report.active_reactions)
        throw(ArgumentError("Does not support general multi-reactant/higher-order `:general_rtc` reactions."))
    end
    if !allow_susceptibility_kernel && _has_susceptibility_kernels(ad)
        throw(ArgumentError("Does not support `@susceptibility` waning immunity kernels; use `SellkeWaning()`."))
    end
    if !allow_infectivity_kernel && _has_infectivity_kernels(ad)
        throw(ArgumentError("Does not support `@infectivity` age-of-infection kernels."))
    end
    prob.initial_condition === :fresh ||
        throw(ArgumentError("Requires `initial_condition = :fresh`; got `$(prob.initial_condition)`."))
    sus_dists, inf_dists = _get_cached_het_dists(prob.report)
    if any(!isnothing, sus_dists) || any(!isnothing, inf_dists)
        throw(ArgumentError("Requires homogeneous susceptibility and infectivity (no individual trait heterogeneity)."))
    end
    if !isempty(_compile_driven_thresholds(prob.report))
        throw(ArgumentError("Requires standard Exp(1) driven Sellke thresholds (no custom `[threshold]` distributions)."))
    end
    (length(sc.driven) == 1 && !isempty(sc.autonomous)) ||
        throw(ArgumentError("Requires a single-susceptible Level-1 SIR/SEIR SellkeProblem."))
    s_idx = sc.driven[1]
    S0 = prob.u0[s_idx]
    counter_set = Set(sc.counter_indices)
    N = sum(prob.u0[j] for j in eachindex(prob.u0) if !(j in counter_set); init = 0)

    auto_specs = compile_autonomous_exits(prob.report)
    if any(sp -> sp.has_time_dep, values(auto_specs))
        throw(ArgumentError("Does not support enabling-time-dependent `~ Dist(t)` passage times."))
    end
    plan = _get_cached_driven_plan(prob.report, prob.exit_grouping)
    length(plan.groups) == 1 ||
        throw(ArgumentError("Requires a single driven infection group."))
    grp = plan.groups[1]
    length(grp.outcome_nets) == 1 ||
        throw(ArgumentError("Requires a single deterministic driven infection outcome (no branching on the susceptible exit)."))
    drv_dest = grp.outcome_dests[1]
    drv_net = grp.outcome_nets[1]
    (drv_dest !== nothing && drv_dest != s_idx) ||
        throw(ArgumentError("Driven susceptible transition must move hosts into a distinct destination compartment."))
    for (sp, dn) in drv_net
        sp in counter_set && continue
        if !((sp == s_idx && dn == -1) || (sp == drv_dest && dn == 1))
            throw(ArgumentError("Unsupported driven infection stoichiometry `$(ad.species_names[sp]) => $dn`; expected standard 1-to-1 host transition from `:$(ad.species_names[s_idx])` to `:$(ad.species_names[drv_dest])`."))
        end
    end

    h_buf = zeros(Float64, length(plan.driven_rx_list))

    # Find which non-absorbing autonomous species drives infection hazard
    inf_species = Int[]
    β_unit = 0.0
    h_at_I1 = 0.0
    # Prefer an absorbing destination of an active autonomous species (e.g. R) over unrelated inert species (e.g. V)
    abs_sp = nothing
    for a_cand in sc.autonomous
        sp_cand = get(auto_specs, a_cand, nothing)
        sp_cand === nothing && continue
        for dests_v in (sp_cand.dest_idxs, sp_cand.branch_dest_idxs, sp_cand.ext_dest_idxs)
            for d_cand in dests_v
                if d_cand !== nothing && d_cand != s_idx && !(d_cand in counter_set) &&
                   (!haskey(auto_specs, d_cand) || !_is_active_auto_spec(auto_specs[d_cand]))
                    abs_sp = d_cand
                    break
                end
            end
            abs_sp !== nothing && break
        end
        abs_sp !== nothing && break
    end
    if abs_sp === nothing
        abs_sp = findfirst(j -> j != s_idx && !(j in counter_set) &&
                                (!haskey(auto_specs, j) || !_is_active_auto_spec(auto_specs[j])),
                           1:length(ad.species))
    end
    # Preserve inert absorbing compartments (e.g. V0 > 0) at prob.u0 during hazard probes!
    u_inert_base = zeros(Float64, length(ad.species))
    N_inert = 0.0
    for j in eachindex(ad.species)
        (j == s_idx || j == abs_sp || (j in counter_set)) && continue
        if !haskey(auto_specs, j) || !_is_active_auto_spec(auto_specs[j])
            u_inert_base[j] = Float64(prob.u0[j])
            N_inert += Float64(prob.u0[j])
        end
    end
    N_dyn = max(0.0, Float64(N) - N_inert)
    for a_idx in sc.autonomous
        (haskey(auto_specs, a_idx) && _is_active_auto_spec(auto_specs[a_idx])) || continue
        u_probe = copy(u_inert_base)
        i_probe = 1.0
        if abs_sp !== nothing && abs_sp != a_idx
            if 0.0 < N_dyn < 2.0
                i_probe = 0.5 * N_dyn
                u_probe[s_idx] = 0.5 * N_dyn
                u_probe[a_idx] = i_probe
                u_probe[abs_sp] = 0.0
            else
                u_probe[s_idx] = 1.0
                u_probe[a_idx] = 1.0
                u_probe[abs_sp] = max(0.0, N_dyn - 2.0)
            end
        else
            # No absorbing compartment (e.g. I --> ∅): preserve dynamic population N_dyn in probe
            if 0.0 < N_dyn < 2.0
                i_probe = 0.5 * N_dyn
                u_probe[s_idx] = 0.5 * N_dyn
                u_probe[a_idx] = i_probe
            else
                u_probe[s_idx] = max(1.0, N_dyn - 1.0)
                u_probe[a_idx] = 1.0
            end
        end
        plan.driven_h_eval(h_buf, u_probe, prob.tspan[1])
        h_tot = sum(h_buf[p] for p in plan.grp_rx_pos[1]) / i_probe
        if h_tot > 0.0
            push!(inf_species, a_idx)
            h_at_I1 = h_tot
            β_unit = h_tot * Float64(N)
            _verify_linear_sir_hazard(prob, plan, s_idx, a_idx, abs_sp, Float64(N),
                                      Float64(prob.tspan[1]), h_tot, prob.u0,
                                      "_extract_single_sir_params"; u_inert_base = u_inert_base)
        end
    end
    length(inf_species) == 1 ||
        throw(ArgumentError("Requires exactly one infectious compartment; found $(length(inf_species))."))
    i_idx = inf_species[1]

    # Verify non-infectious active autonomous stages only deterministically feed upstream into i_idx (e.g. E -> I -> R),
    # rejecting downstream/branching stages (e.g. I -> H -> R) that do NOT enter I!
    I0 = prob.u0[i_idx]
    precursor_set = Set{Int}()
    for a_idx in sc.autonomous
        a_idx == i_idx && continue
        (haskey(auto_specs, a_idx) && _is_active_auto_spec(auto_specs[a_idx])) || continue
        if !allow_latent_stages
            throw(ArgumentError("Latent/precursor autonomous compartment `:$(ad.species_names[a_idx])` is not supported here; expected a direct SIR model without latent stages."))
        end
        sp_a = auto_specs[a_idx]
        # Must deterministically transition into i_idx in finite time (single exit with dest == i_idx and P(D == Inf) == 0)
        if length(sp_a.dists) == 1 && !isempty(sp_a.dest_idxs) && sp_a.dest_idxs[1] == i_idx
            if _prob_at_inf(sp_a.dists[1]) > 0.0
                throw(ArgumentError("Precursor/latent compartment `:$(ad.species_names[a_idx])` has positive probability of infinite sojourn (`P(D = Inf) > 0`), so exposed hosts may never enter `:$(ad.species_names[i_idx])`."))
            end
            push!(precursor_set, a_idx)
            I0 += prob.u0[a_idx]
        else
            throw(ArgumentError("Unsupported multi-stage autonomous compartment `:$(ad.species_names[a_idx])` that does not deterministically feed into `:$(ad.species_names[i_idx])`."))
        end
    end
    if !(drv_dest == i_idx || (drv_dest in precursor_set))
        throw(ArgumentError("Driven infection reaction moves `:$(ad.species_names[s_idx])` into `:$(ad.species_names[drv_dest])`, which does not enter the infectious compartment `:$(ad.species_names[i_idx])`."))
    end

    spec = auto_specs[i_idx]
    length(spec.dists) == 1 ||
        throw(ArgumentError("Requires a single exit distribution from the infectious compartment."))
    r_dest = isempty(spec.dest_idxs) ? nothing : spec.dest_idxs[1]
    if r_dest !== nothing && (r_dest == s_idx || r_dest == i_idx || (r_dest in precursor_set))
        throw(ArgumentError("Requires an SIR/SEIR model without re-entry or autonomous cycles back into susceptible/infectious compartments."))
    end
    return (S0 = S0, I0 = I0, N = N, β = β_unit, h_at_I1 = h_at_I1,
            dwell_dist = spec.dists[1], i_idx = i_idx, r_idx = r_dest)
end

"""
    rare_event_final_size(S0::Integer, I0::Integer, β::Real,
                          dwell_dist::UnivariateDistribution, k::Integer;
                          N = S0 + I0, method = :rb_esscher,
                          n_samples = 2000, tilt = :auto, seed = 1) -> RareEventResult

    rare_event_final_size(prob::SellkeProblem, k::Integer;
                          method = :rb_esscher, n_samples = 2000,
                          tilt = :auto, seed = 1) -> RareEventResult

Estimate the rare-event final-size exceedance probability `P(Z >= k)` for a well-mixed
(possibly non-Markovian) stochastic epidemic with `S0` susceptibles, `I0` initial
infectives, transmission rate `β` (scaled by `1/N`), and infectious period `dwell_dist`:

- `method = :rb_esscher` (default): **Doubly variance-reduced** — integrates out ALL `S0`
  Sellke thresholds analytically via [`rb_order_stat_logprob`](@ref) AND tilts the `I0 + k - 1`
  dwell draws via automatic saddlepoint Esscher / scale tilting (exact in 1 evaluation
  for `Dirac` dwells!).
- `method = :rb_plain`: Pure threshold Rao–Blackwellization (untilded dwell draws).
- `method = :stopping_is`: Stopping-time Rényi order-statistic importance sampling with
  1-step lookahead RB on the `k`-th crossing (zero tail weight variance).
- `method = :naive_mc`: Plain Sellke order-statistic Monte Carlo baseline.
"""
function rare_event_final_size(S0::Integer, I0::Integer, β::Real,
                               dwell_dist::UnivariateDistribution, k::Integer;
                               N::Real = S0 + I0,
                               method::Symbol = :rb_esscher,
                               n_samples::Integer = 2000,
                               tilt::Union{Symbol, Real} = :auto,
                               seed::Integer = 1)::RareEventResult
    s0 = Int(S0)
    i0 = Int(I0)
    kf = Int(k)
    Nf = Float64(N)
    βf = Float64(β)
    M = Int(n_samples)
    (s0 >= 0 && i0 >= 0 && Nf > 0.0 && isfinite(βf) && βf >= 0.0 && M >= 1) ||
        throw(ArgumentError("Invalid parameters for rare_event_final_size."))
    method in (:rb_esscher, :rb_plain, :stopping_is, :naive_mc) ||
        throw(ArgumentError("method must be :rb_esscher, :rb_plain, :stopping_is, or :naive_mc; got :$method."))

    kf <= 0 && return RareEventResult(1.0, 0.0, (1.0, 1.0), 0.0, Float64(M), 1, method, 0.0, Inf, kf)
    (kf > s0 || i0 == 0 || βf == 0.0) &&
        return RareEventResult(0.0, 0.0, (0.0, 0.0), 0.0, Float64(M), 1, method, 0.0, 1.0, kf)

    # R25-H14: Canonicalize degenerate point-mass LogNormal(μ, 0) to Dirac(exp(μ))
    if dwell_dist isa LogNormal && Float64(dwell_dist.σ) == 0.0
        dwell_dist = Dirac(exp(Float64(dwell_dist.μ)))
    end
    # R25-M36: Exponent-safe β * τ / N helper prevents subnormal β/N underflow across all rare-event methods
    mβ_re, eβ_re = frexp(βf)
    mN_re, eN_re = frexp(Nf)
    @inline function _scaled_β_tau_over_N(τ_val::Float64)::Float64
        τ_val <= 0.0 && return 0.0
        isinf(τ_val) && return Inf
        mτ, eτ = frexp(τ_val)
        return ldexp((mβ_re * mτ) / mN_re, eβ_re + eτ - eN_re)
    end
    n_dwells = i0 + kf - 1

    # Exact 1-evaluation fast path when dwell_dist is Dirac under RB methods
    if dwell_dist isa Dirac && (method === :rb_esscher || method === :rb_plain)
        c = Float64(dwell_dist.value)
        H = Vector{Float64}(undef, kf)
        if c == 0.0
            fill!(H, 0.0)
        elseif isinf(c)
            fill!(H, Inf)
        else
            mβ, eβ = frexp(βf)
            mc, ec = frexp(c)
            mN, eN = frexp(Nf)
            base_m = (mβ * mc) / mN
            base_e = eβ + ec - eN
            @inbounds for m in 1:kf
                H[m] = ldexp(base_m * Float64(i0 + m - 1), base_e)
            end
        end
        lp = rb_order_stat_logprob(H, s0)
        p = exp(lp)
        return RareEventResult(p, 0.0, (p, p), 0.0, 1.0, 1, method, 0.0, Inf, kf)
    end

    if method === :rb_esscher || method === :rb_plain
        # Joint Cramér–Chernoff saddlepoint mean target for RB + dwell tilting:
        # Since rb_order_stat_logprob integrates out Q_(1..k) analytically, the conditional
        # saddlepoint splits the rare-event deviation between thresholds Q and dwells τ:
        #   μ* / μ0 = (α_eff + 1) / (α_eff + R_eff)   where α_eff = μ0^2 / Var(τ)
        # (Exact exponential tilt for Exponential/Gamma; asymptotically efficient scale/location
        # shift for Weibull/LogNormal dwells).
        μ0 = _dist_mean_safe(dwell_dist)
        v0 = _dist_var_safe(dwell_dist)
        s_avg = max(1.0, Float64(s0) - 0.5 * Float64(kf - 1))
        R_eff = _scaled_β_tau_over_N(μ0) * s_avg
        μ_target = if R_eff < 1.0 && isfinite(v0) && v0 > 0.0
            α_eff = (μ0 * μ0) / v0
            μ0 * (α_eff + 1.0) / (α_eff + max(1e-6, R_eff))
        else
            μ0
        end
        tinfo = method === :rb_esscher ? _build_tilted_dwell(dwell_dist, μ_target, tilt) :
                                         (d_tilt = dwell_dist, tilt_param = 0.0, tilted = false)
        d_prop = tinfo.d_tilt
        tilted = tinfo.tilted

        log_est = Vector{Float64}(undef, M)
        H_buf = Vector{Float64}(undef, kf)
        ln_same_sigma = tilted && dwell_dist isa LogNormal && d_prop isa LogNormal &&
                        Float64(dwell_dist.σ) == Float64(d_prop.σ) && Float64(dwell_dist.σ) > 0.0
        ln_μ0 = ln_same_sigma ? Float64(dwell_dist.μ) : 0.0
        ln_μ1 = ln_same_sigma ? Float64(d_prop.μ) : 0.0
        ln_σ = ln_same_sigma ? Float64(d_prop.σ) : 1.0
        ln_mid = 0.5 * ln_μ0 + 0.5 * ln_μ1
        ln_norm = ln_same_sigma ? Normal(ln_μ1, ln_σ) : Normal(0.0, 1.0)
        for rep in 1:M
            noise = SellkeNoise(seed, rep)
            cum_H = 0.0
            log_w = 0.0
            for j in 1:i0
                if ln_same_sigma
                    u_j = draw_uniform(noise, LANE_DWELL, UInt64(j), 0, 1)
                    log_τ = Float64(Distributions.invlogccdf(ln_norm, log1p(-u_j)))
                    τ = exp(log_τ)
                    d_mid = log_τ - ln_mid
                    log_w += d_mid == 0.0 ? 0.0 : (-(d_mid / ln_σ) * ((ln_μ1 - ln_μ0) / ln_σ))
                else
                    τ = draw_dwell(noise, d_prop, UInt64(j), 0, 1)
                    if tilted
                        log_w += _log_dwell_lr(dwell_dist, d_prop, τ)
                    end
                end
                cum_H += _scaled_β_tau_over_N(τ)
            end
            H_buf[1] = cum_H
            for m in 2:kf
                if ln_same_sigma
                    u_m = draw_uniform(noise, LANE_DWELL, UInt64(i0 + m - 1), 0, 1)
                    log_τ = Float64(Distributions.invlogccdf(ln_norm, log1p(-u_m)))
                    τ = exp(log_τ)
                    d_mid = log_τ - ln_mid
                    log_w += d_mid == 0.0 ? 0.0 : (-(d_mid / ln_σ) * ((ln_μ1 - ln_μ0) / ln_σ))
                else
                    τ = draw_dwell(noise, d_prop, UInt64(i0 + m - 1), 0, 1)
                    if tilted
                        log_w += _log_dwell_lr(dwell_dist, d_prop, τ)
                    end
                end
                cum_H += _scaled_β_tau_over_N(τ)
                H_buf[m] = cum_H
            end
            lp_rb = rb_order_stat_logprob(H_buf, s0)
            log_est[rep] = (isinf(lp_rb) && lp_rb < 0.0) ? -Inf : (lp_rb + log_w)
        end
        return _summarize_rare_estimates(log_est, method, tinfo.tilt_param, kf)
    elseif method === :stopping_is
        # Stopping-time Rényi order-statistic IS with 1-step lookahead RB at step k
        μ0 = _dist_mean_safe(dwell_dist)
        R0_eff = _scaled_β_tau_over_N(μ0) * Float64(s0)
        λ = if tilt isa Real
            tf = Float64(tilt)
            (isfinite(tf) && tf > 0.0) || throw(ArgumentError("stopping_is tilt λ must be > 0; got $tf."))
            tf
        else
            # Tilt Rényi spacing rate λ > 1 so E[Q_(m)] shrinks to match subcritical hazard
            clamp(R0_eff > 0.0 ? max(1.0, 1.25 / R0_eff) : 2.0, 1.0, 20.0)
        end
        log_est = Vector{Float64}(undef, M)
        for rep in 1:M
            noise = SellkeNoise(seed, rep)
            cum_H = 0.0
            for j in 1:i0
                cum_H += _scaled_β_tau_over_N(draw_dwell(noise, dwell_dist, UInt64(j), 0, 1))
            end
            Q_prev = 0.0
            log_w = 0.0
            survived = true
            for m in 1:(kf - 1)
                H_m = cum_H
                rem = Float64(s0 - m + 1)
                # Under Exp(λ) tilted spacing D_m = rem * (Q_(m) - Q_(m-1))
                # Draw D_m ~ Exp(λ) via E / λ
                E_m = draw_exp(noise, LANE_Q_ORD, 1, 0, m)
                D_m = E_m / λ
                Q_m = Q_prev + D_m / rem
                if Q_m > H_m
                    survived = false
                    break
                end
                # Exact Radon–Nikodym ratio for D_m: exp(-D_m) / (λ exp(-λ D_m)) = exp((λ - 1) D_m) / λ
                log_w += (λ - 1.0) * D_m - log(λ)
                Q_prev = Q_m
                cum_H += _scaled_β_tau_over_N(draw_dwell(noise, dwell_dist, UInt64(i0 + m), 0, 1))
            end
            if survived
                # 1-step lookahead RB on the final crossing Q_(k) <= H_k:
                # P(Q_(k) <= H_k | Q_(k-1), H_k) = 1 - exp(-(S0 - k + 1) * (H_k - Q_(k-1)))
                H_k = cum_H
                gap = H_k - Q_prev
                if gap <= 0.0
                    log_est[rep] = -Inf
                else
                    rem_k = Float64(s0 - kf + 1)
                    arg = rem_k * gap
                    lp_last = arg > 700.0 ? 0.0 : log(-expm1(-arg))
                    log_est[rep] = log_w + lp_last
                end
            else
                log_est[rep] = -Inf
            end
        end
        return _summarize_rare_estimates(log_est, :stopping_is, λ, kf)
    else # :naive_mc
        log_est = Vector{Float64}(undef, M)
        for rep in 1:M
            noise = SellkeNoise(seed, rep)
            cum_H = 0.0
            for j in 1:i0
                cum_H += _scaled_β_tau_over_N(draw_dwell(noise, dwell_dist, UInt64(j), 0, 1))
            end
            Q_prev = 0.0
            reached = true
            for m in 1:kf
                H_m = cum_H
                rem = Float64(s0 - m + 1)
                D_m = draw_exp(noise, LANE_Q_ORD, 1, 0, m)
                Q_m = Q_prev + D_m / rem
                if Q_m > H_m
                    reached = false
                    break
                end
                Q_prev = Q_m
                if m < kf
                    cum_H += _scaled_β_tau_over_N(draw_dwell(noise, dwell_dist, UInt64(i0 + m), 0, 1))
                end
            end
            log_est[rep] = reached ? 0.0 : -Inf
        end
        return _summarize_rare_estimates(log_est, :naive_mc, 0.0, kf)
    end
end

function rare_event_final_size(prob::SellkeProblem, k::Integer;
                               method::Symbol = :rb_esscher,
                               n_samples::Integer = 2000,
                               tilt::Union{Symbol, Real} = :auto,
                               seed::Integer = 1)::RareEventResult
    p = _extract_single_sir_params(prob)
    return rare_event_final_size(p.S0, p.I0, p.β, p.dwell_dist, k;
                                 N = p.N, method = method, n_samples = n_samples,
                                 tilt = tilt, seed = seed)
end

"""
    rare_event_exceedance_posterior(S0::Integer, I0::Integer,
                                    dwell_dist::UnivariateDistribution,
                                    k::Integer, beta_prior::UnivariateDistribution;
                                    N = S0 + I0, n_samples = 2000, seed = 1) -> RareEventResult

    rare_event_exceedance_posterior(prob::SellkeProblem, k::Integer,
                                    beta_prior::UnivariateDistribution;
                                    n_samples = 2000, seed = 1) -> RareEventResult

Exact parameter-space Rao–Blackwellization for predictive exceedance probability
`P(Z >= k) = E_{β ~ beta_prior}[P_β(Z >= k)]`. For each Sellke tape `(Q_(1:k), τ)`,
`{β : Z(β) >= k} = [β_crit, ∞)` where
`β_crit = max_{1 <= m <= k} N * Q_(m) / ∑_{j=1}^{I0 + m - 1} τ_j` (summing over all `I0`
infectious founders plus the first `m - 1` secondary infectives), so `β` is integrated out
analytically via inclusive survival `P(β >= β_crit)` for finite positive `β_crit` (and strict
`P(β > 0)` in the infinite-dwell limit `∑ τ_j = ∞`).
"""
function rare_event_exceedance_posterior(S0::Integer, I0::Integer,
                                         dwell_dist::UnivariateDistribution,
                                         k::Integer,
                                         beta_prior::UnivariateDistribution;
                                         N::Real = S0 + I0,
                                         n_samples::Integer = 2000,
                                         seed::Integer = 1)::RareEventResult
    s0 = Int(S0)
    i0 = Int(I0)
    kf = Int(k)
    Nf = Float64(N)
    M = Int(n_samples)
    (s0 >= 0 && i0 >= 0) || throw(ArgumentError("S0 and I0 must be >= 0; got S0=$s0, I0=$i0."))
    (isfinite(Nf) && Nf > 0.0) || throw(ArgumentError("N must be finite and > 0; got $N."))
    M >= 1 || throw(ArgumentError("n_samples must be >= 1; got $M."))
    kf <= 0 && return RareEventResult(1.0, 0.0, (1.0, 1.0), 0.0, Float64(M), 1, :beta_rb, 0.0, Inf, kf)
    (kf > s0 || i0 == 0) &&
        return RareEventResult(0.0, 0.0, (0.0, 0.0), 0.0, Float64(M), 1, :beta_rb, 0.0, 1.0, kf)

    log_est = Vector{Float64}(undef, M)
    for rep in 1:M
        noise = SellkeNoise(seed, rep)
        # Track cumulative dwell as `cum_τ_scaled * 2^scale_exp` to avoid `1e308 + 1e308 = Inf` overflow
        cum_τ_s = 0.0
        scale_exp = 0
        cum_is_inf = false
        @inline function _add_dwell_scaled!(τ_v::Float64)
            if isinf(τ_v)
                cum_is_inf = true
                return nothing
            end
            if τ_v > 0.0
                ex_t = exponent(τ_v)
                if cum_τ_s == 0.0
                    scale_exp = ex_t
                elseif ex_t - scale_exp > 500
                    d_shift = ex_t - scale_exp
                    cum_τ_s = ldexp(cum_τ_s, -d_shift)
                    scale_exp = ex_t
                end
                cum_τ_s += ldexp(τ_v, -scale_exp)
                if cum_τ_s > 1e150
                    cum_τ_s = ldexp(cum_τ_s, -512)
                    scale_exp += 512
                end
            end
            return nothing
        end
        for j in 1:i0
            _add_dwell_scaled!(draw_dwell(noise, dwell_dist, UInt64(j), 0, 1))
        end
        Q_prev = 0.0
        β_crit = 0.0
        strict_zero = false
        for m in 1:kf
            rem = Float64(s0 - m + 1)
            Q_m = Q_prev + draw_exp(noise, LANE_Q_ORD, 1, 0, m) / rem
            if cum_is_inf
                # Inf * β >= Q_m holds iff β > 0 (since β == 0 yields 0 < Q_m a.s.)
                if β_crit == 0.0
                    strict_zero = true
                end
            else
                req = if cum_τ_s > 0.0
                    if Q_m == 0.0
                        0.0
                    else
                        mN, eN = frexp(Nf)
                        mQ, eQ = frexp(Q_m)
                        mτ, eτ = frexp(cum_τ_s)
                        ldexp((mN * mQ) / mτ, eN + eQ - eτ - scale_exp)
                    end
                else
                    Inf
                end
                if req > β_crit
                    β_crit = req
                    strict_zero = false
                elseif req == 0.0 && Q_m > 0.0 && β_crit == 0.0
                    strict_zero = true
                end
            end
            Q_prev = Q_m
            if m < kf
                _add_dwell_scaled!(draw_dwell(noise, dwell_dist, UInt64(i0 + m), 0, 1))
            end
        end
        log_est[rep] = if !isfinite(β_crit)
            -Inf
        elseif strict_zero
            _safe_logccdf(beta_prior, 0.0)
        elseif _dist_has_atoms(beta_prior)
            _safe_logsurv_inclusive(beta_prior, β_crit)
        else
            _safe_logccdf(beta_prior, β_crit)
        end
    end
    return _summarize_rare_estimates(log_est, :beta_rb, 0.0, kf)
end

function rare_event_exceedance_posterior(prob::SellkeProblem, k::Integer,
                                         beta_prior::UnivariateDistribution;
                                         param::Symbol = :β,
                                         n_samples::Integer = 2000,
                                         seed::Integer = 1)::RareEventResult
    p = _extract_single_sir_params(prob)
    ad = prob.report.structural.adapted
    pidx = findfirst(==(param), ad.parameter_names)
    pidx !== nothing ||
        throw(ArgumentError("Parameter `:$param` not found in model parameters $(ad.parameter_names)."))
    p_val = prob.report.param_values[ad.parameters[pidx]]
    (isfinite(p_val) && p_val > 0.0 && p.h_at_I1 > 0.0) ||
        throw(ArgumentError("`rare_event_exceedance_posterior` requires positive baseline value for `:$param` and positive infection hazard."))
    # Symbolically verify infection hazard is strictly linear in `param` and `param` does not enter the dwell law
    sc = prob.report.structural
    s_idx = sc.driven[1]
    plan = _get_cached_driven_plan(prob.report, prob.exit_grouping)
    auto_specs = compile_autonomous_exits(prob.report)
    counter_set = Set(sc.counter_indices)
    abs_sp = if p.r_idx !== nothing && p.r_idx != s_idx && p.r_idx != p.i_idx &&
                !(p.r_idx in counter_set) &&
                (!haskey(auto_specs, p.r_idx) || !_is_active_auto_spec(auto_specs[p.r_idx]))
        p.r_idx
    else
        findfirst(k -> k != s_idx && k != p.i_idx && !(k in counter_set) &&
                       (!haskey(auto_specs, k) || !_is_active_auto_spec(auto_specs[k])),
                  1:length(ad.species))
    end
    _verify_symbolic_sir_linearity(prob, plan, s_idx, p.i_idx, abs_sp, Float64(p.N),
                                   "rare_event_exceedance_posterior"; keep_param = pidx)
    # Structural check that `param` does not appear in any autonomous dwell spec or rate leaving `p.i_idx`
    p_sym_obj = ad.parameters[pidx]
    i_spec = auto_specs[p.i_idx]
    meta = ad.system_metadata
    if meta !== nothing
        for (_, v) in meta.reaction_specs
            if v isa PassageSpec && v.source === ad.species_names[p.i_idx] && (param in v.param_syms)
                throw(ArgumentError("`rare_event_exceedance_posterior` requires `:$param` not to enter the infectious dwell specification."))
            elseif v isa BranchSpec && v.source === ad.species_names[p.i_idx] && (param in v.param_syms)
                throw(ArgumentError("`rare_event_exceedance_posterior` requires `:$param` not to enter the infectious `@branch` specification."))
            end
        end
    end
    Base.@lock _SYMBOLICS_LOCK begin
        for r_idx in i_spec.rx_idxs
            rvars = Symbolics.get_variables(ad.reactions[r_idx].rate_expr)
            if any(v -> isequal(Symbolics.unwrap(v), Symbolics.unwrap(p_sym_obj)), rvars)
                throw(ArgumentError("`rare_event_exceedance_posterior` requires `:$param` not to enter the infectious exit rate."))
            end
        end
    end
    prob_half = SciMLBase.remake(prob; p = [param => 0.5 * p_val])
    p_half = _extract_single_sir_params(prob_half)
    if p_half.dwell_dist != p.dwell_dist
        throw(ArgumentError("`rare_event_exceedance_posterior` requires `:$param` to scale transmission only, without altering the infectious dwell distribution (`$(p.dwell_dist)` vs `$(p_half.dwell_dist)`)."))
    end
    if !isapprox(p_half.h_at_I1, 0.5 * p.h_at_I1; rtol = 1e-6, atol = 1e-12)
        throw(ArgumentError("`rare_event_exceedance_posterior` requires per-susceptible infection hazard linear in `:$param` (got h(0.5*$param)/h($param) = $(p_half.h_at_I1 / p.h_at_I1))."))
    end
    N_eff = p_val / p.h_at_I1
    return rare_event_exceedance_posterior(p.S0, p.I0, p.dwell_dist, k, beta_prior;
                                           N = N_eff, n_samples = n_samples, seed = seed)
end
