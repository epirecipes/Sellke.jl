# ===========================================================================
# Composable Autodiff Primitives, Covariate-Driven Transmission, and
# Hierarchical Multi-Outbreak Inference (Sellke.Experimental)
#
# Exposes pure, scalar-valued differentiable Sellke likelihood & risk
# primitives backed by exact analytical reverse-mode adjoints, plus two
# built-in zero-dependency composable posteriors:
#
#   1. Pure AD-Differentiable Functional Primitives (bridged automatically to
#      `ChainRulesCore` via `ext/SellkeChainRulesCoreExt.jl` and to
#      `ForwardDiff` via `ext/SellkeForwardDiffExt.jl`):
#        - `sellke_finalsize_loglik`      (exact scaled O(S0^3) final-size log-lik)
#        - `sellke_finalsize_risk`        (exact E[Z], exceedance, CVaR_α)
#        - `sellke_timeseries_loglik`     (exact log-space O(K L_max) count log-lik)
#        - `sellke_hmm_loglik`            (exact raw-score log-space O(K S0^3) HMM)
#        - `sellke_npi_objective`         (exact O(S K L_max) renewal NPI cost)
#        - `sellke_posterior_logdensity`  (generic wrapper for any AbstractSellkePosterior)
#
#   2. Zero-Dependency Composable Posteriors (`<: AbstractSellkePosterior`):
#        - `SellkeCovariateTimeSeriesPosterior`:
#            log β_m = (X γ)_m + η_m^{rw} (optional random-walk residual),
#            optional learnable Gamma/Weibull lag kernel.
#        - `SellkeHierarchicalTimeSeriesPosterior`:
#            non-centered multi-outbreak partial pooling across G outbreaks:
#            log β_g = μ_β + exp(η_τ) * z_g, z_g ~ N(0, 1), shared lag kernel.
# ===========================================================================

# ---------------------------------------------------------------------------
# 0. Internal Numeric & Indexing Helpers
# ---------------------------------------------------------------------------

@inline function _promote_ad_eltype(xs...)
    T = Float64
    for x in xs
        if x isa AbstractArray
            et = eltype(x)
            if isconcretetype(et)
                T = promote_type(T, et)
            else
                for el in x
                    T = promote_type(T, typeof(el))
                end
            end
        else
            T = promote_type(T, typeof(x))
        end
    end
    return T
end

@inline function _materialize_vec(::Type{T}, v::AbstractVector)::Vector{T} where {T}
    out = Vector{T}(undef, length(v))
    j = 0
    for el in v
        j += 1
        @inbounds out[j] = convert(T, el)
    end
    return out
end

@inline function _checked_normal_prior(prior::Tuple{Real, Real}, name::AbstractString)::Tuple{Float64, Float64}
    μ = Float64(prior[1])
    σ = Float64(prior[2])
    (isfinite(μ) && isfinite(σ) && σ > 0.0) ||
        throw(ArgumentError("$name must have finite mean and finite positive SD; got $prior."))
    return (μ, σ)
end

@inline function _log_add_exp(a::Float64, b::Float64)::Float64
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

# Exact ratio Δ / expm1(Δ) = 1 - Δ/2 + Δ^2/12 - ..., strictly bounded in (0, 1] for Δ >= 0
@inline function _delta_over_expm1(Δ::Float64)::Float64
    if Δ <= 0.0
        return 1.0
    elseif Δ < 1e-7
        return 1.0 - 0.5 * Δ + (Δ * Δ) / 12.0
    elseif Δ > 700.0
        return 0.0
    else
        return Δ / expm1(Δ)
    end
end

# Exact log(1 - exp(-Δ)) given logΔ = log(Δ), avoiding underflow even for logΔ < -745
@inline function _log1mexp_from_log(logΔ::Float64)::Float64
    if logΔ == -Inf
        return -Inf
    elseif logΔ < -36.0
        return logΔ
    elseif logΔ > 6.6 # Δ > ~735 => 1 - exp(-Δ) == 1.0 in Float64
        return 0.0
    else
        Δ = exp(logΔ)
        return _ts_log1mexp(Δ)
    end
end

# ---------------------------------------------------------------------------
# 1. Exact Analytical Value-and-Gradient Engines
# ---------------------------------------------------------------------------

# Dynamically scaled O(S0^3) forward-backward Sellke final-size bridge returning
# exact log P(Z = z | δ_seq) and exact ∂ log P(Z = z) / ∂ δ_k without probability
# underflow or reciprocal overflow on subnormal probabilities.
function _sellke_finalsize_logspace_and_grad(
    S0::Int,
    z::Int,
    δ_seq::Vector{Float64},
)
    # Exact analytical zero-infection case: P(Z = 0) = exp(-S0 * δ_0)
    if z == 0
        g_δ = zeros(Float64, S0 + 1)
        g_δ[1] = -Float64(S0)
        return (loglik = -Float64(S0) * δ_seq[1], d_delta = g_δ)
    end

    # Precompute log binomial coefficients log C(m, c) for 0 <= c <= m <= S0
    logC = Matrix{Float64}(undef, S0 + 1, S0 + 1)
    @inbounds for m in 0:S0, c in 0:m
        logC[m + 1, c + 1] = _ts_logbinomial(m, c)
    end

    # Forward pass in exact log-space over active counts r ∈ k:S0
    # logP[k+1][r+1] = log P(X_k = r) after exposing step k (0-indexed k = 0..z)
    # Only steps k = 0..z are needed to obtain log P(Z = z) = log P(X_z = z)!
    logP = [fill(-Inf, S0 + 1) for _ in 1:(z + 1)]
    log_q = Vector{Float64}(undef, z + 1)
    dlq = Vector{Float64}(undef, z + 1)
    @inbounds for k in 0:z
        dk = δ_seq[k + 1]
        if dk > 0.0
            log_q[k + 1] = _ts_log1mexp(dk)
            dlq[k + 1] = _ts_dlog1mexp(dk)
        else
            log_q[k + 1] = -Inf
            dlq[k + 1] = 0.0
        end
    end

    # Step k = 0: X_{-1} = 0 -> X_0 = r ∈ 0:S0
    @inbounds begin
        d0 = δ_seq[1]
        lp0 = logP[1]
        if d0 == 0.0
            lp0[1] = 0.0
        elseif isinf(d0)
            lp0[S0 + 1] = 0.0
        else
            lq0 = log_q[1]
            for r in 0:S0
                lp0[r + 1] = logC[S0 + 1, r + 1] + (r > 0 ? Float64(r) * lq0 : 0.0) - Float64(S0 - r) * d0
            end
        end
    end

    # Steps k = 1..z: active states r ∈ k:S0 transition to r_next = r + c ∈ k:S0
    log_buf = Vector{Float64}(undef, S0 + 1)
    @inbounds for k in 1:z
        dk = δ_seq[k + 1]
        lqk = log_q[k + 1]
        lp_prev = logP[k]
        lp_cur = logP[k + 1]
        if dk == 0.0
            for r in k:S0
                lp_cur[r + 1] = lp_prev[r + 1]
            end
        elseif isinf(dk)
            # All remaining susceptibles get infected -> lands at S0
            max_v = -Inf
            for r in k:S0
                v = lp_prev[r + 1]
                v > max_v && (max_v = v)
            end
            if isfinite(max_v)
                acc = 0.0
                for r in k:S0
                    v = lp_prev[r + 1]
                    isfinite(v) && (acc += exp(v - max_v))
                end
                lp_cur[S0 + 1] = max_v + log(acc)
            end
        else
            for r_next in k:S0
                max_v = -Inf
                for r in k:r_next
                    vp = lp_prev[r + 1]
                    if !isfinite(vp)
                        log_buf[r + 1] = -Inf
                        continue
                    end
                    c = r_next - r
                    s_rem = S0 - r_next
                    lt = vp + logC[S0 - r + 1, c + 1] + (c > 0 ? Float64(c) * lqk : 0.0) - Float64(s_rem) * dk
                    log_buf[r + 1] = lt
                    lt > max_v && (max_v = lt)
                end
                if isfinite(max_v)
                    acc = 0.0
                    for r in k:r_next
                        lt = log_buf[r + 1]
                        isfinite(lt) && (acc += exp(lt - max_v))
                    end
                    lp_cur[r_next + 1] = max_v + log(acc)
                end
            end
        end
    end

    ll = logP[z + 1][z + 1]
    if !isfinite(ll)
        return (loglik = -Inf, d_delta = zeros(Float64, S0 + 1))
    end

    # Backward posterior-path weighting: ξ[r+1] = ∂ log P(Z = z) / ∂ log P(X_k = r)
    # Note ∑_r ξ[r+1] == 1.0 at every step k, so zero overflow/underflow!
    ξ = zeros(Float64, S0 + 1)
    ξ[z + 1] = 1.0
    ξ_prev = zeros(Float64, S0 + 1)
    d_delta = zeros(Float64, S0 + 1)

    @inbounds for k in z:-1:1
        dk = δ_seq[k + 1]
        lqk = log_q[k + 1]
        dlqk = dlq[k + 1]
        lp_prev = logP[k]
        fill!(ξ_prev, 0.0)
        g_dk = 0.0

        if dk == 0.0
            for r in k:S0
                xr = ξ[r + 1]
                xr == 0.0 && continue
                ξ_prev[r + 1] += xr
                # Right derivative at dk = 0+: c = 0 survives, derivative of -s_rem * dk is -s_rem
                g_dk += xr * (-Float64(S0 - r))
            end
        elseif isinf(dk)
            x_end = ξ[S0 + 1]
            if x_end > 0.0
                max_v = -Inf
                for r in k:S0
                    v = lp_prev[r + 1]
                    v > max_v && (max_v = v)
                end
                if isfinite(max_v)
                    denom = 0.0
                    for r in k:S0
                        v = lp_prev[r + 1]
                        isfinite(v) && (denom += exp(v - max_v))
                    end
                    inv_den = x_end / denom
                    for r in k:S0
                        v = lp_prev[r + 1]
                        isfinite(v) && (ξ_prev[r + 1] += exp(v - max_v) * inv_den)
                    end
                end
            end
        else
            for r_next in k:S0
                xr = ξ[r_next + 1]
                xr == 0.0 && continue
                max_v = -Inf
                for r in k:r_next
                    vp = lp_prev[r + 1]
                    if !isfinite(vp)
                        log_buf[r + 1] = -Inf
                        continue
                    end
                    c = r_next - r
                    s_rem = S0 - r_next
                    lt = vp + logC[S0 - r + 1, c + 1] + (c > 0 ? Float64(c) * lqk : 0.0) - Float64(s_rem) * dk
                    log_buf[r + 1] = lt
                    lt > max_v && (max_v = lt)
                end
                isfinite(max_v) || continue
                denom = 0.0
                for r in k:r_next
                    lt = log_buf[r + 1]
                    isfinite(lt) && (denom += exp(lt - max_v))
                end
                inv_den = xr / denom
                for r in k:r_next
                    lt = log_buf[r + 1]
                    isfinite(lt) || continue
                    pw = exp(lt - max_v) * inv_den
                    ξ_prev[r + 1] += pw
                    c = r_next - r
                    s_rem = S0 - r_next
                    g_dk += pw * ((c > 0 ? Float64(c) * dlqk : 0.0) - Float64(s_rem))
                end
            end
        end
        d_delta[k + 1] = g_dk
        ξ, ξ_prev = ξ_prev, ξ
    end

    # Step k = 0 derivative from ξ (weights over X_0 = r ∈ 0:S0)
    @inbounds begin
        d0 = δ_seq[1]
        dlq0 = dlq[1]
        g_d0 = 0.0
        if d0 == 0.0
            g_d0 = -Float64(S0) * ξ[1]
        elseif !isinf(d0)
            for r in 0:S0
                xr = ξ[r + 1]
                xr == 0.0 && continue
                g_d0 += xr * ((r > 0 ? Float64(r) * dlq0 : 0.0) - Float64(S0 - r))
            end
        end
        d_delta[1] = g_d0
    end

    return (loglik = ll, d_delta = d_delta)
end

"""
    sellke_finalsize_loglik_and_grad(S0, I0, Z, β, durations)

Compute the exact log-space unpruned `O(S0^3)` Sellke final-size log-likelihood
`log P(Z | β, durations)` and its exact analytical derivatives
`(loglik, grad_β, grad_durations)` without probability underflow or subnormal
reciprocal overflow. Supports both vector `durations` (length `S0 + 1`) and
scalar homogeneous duration `D0 >= 0`.
"""
function sellke_finalsize_loglik_and_grad(
    S0::Integer,
    I0::Integer,
    Z::Integer,
    β::Real,
    durations::AbstractVector{<:Real},
)
    s0 = Int(S0); i0 = Int(I0); z = Int(Z)
    (s0 >= 1 && i0 >= 1) || throw(ArgumentError("Require S0 >= 1 and I0 >= 1."))
    (0 <= z <= s0) || throw(ArgumentError("Z must lie in 0:$s0; got $z."))
    length(durations) == s0 + 1 ||
        throw(DimensionMismatch("durations must have length S0 + 1 = $(s0 + 1), got $(length(durations))."))

    βf = Float64(β)
    durs = _materialize_vec(Float64, durations)
    if !isfinite(βf) || βf < 0.0 || any(d -> !isfinite(d) || d < 0.0, durs)
        return (loglik = -Inf, grad_β = 0.0, grad_durations = zeros(Float64, s0 + 1))
    end

    N = Float64(s0 + i0)
    inv_N = 1.0 / N
    δ_seq = (βf * inv_N) .* durs
    res = _sellke_finalsize_logspace_and_grad(s0, z, δ_seq)
    if !isfinite(res.loglik)
        return (loglik = -Inf, grad_β = 0.0, grad_durations = zeros(Float64, s0 + 1))
    end
    g_β = inv_N * dot(res.d_delta, durs)
    g_durs = (βf * inv_N) .* res.d_delta
    if !isfinite(g_β) || !all(isfinite, g_durs)
        return (loglik = -Inf, grad_β = 0.0, grad_durations = zeros(Float64, s0 + 1))
    end
    return (loglik = res.loglik, grad_β = g_β, grad_durations = g_durs)
end

function sellke_finalsize_loglik_and_grad(
    S0::Integer,
    I0::Integer,
    Z::Integer,
    β::Real,
    D0::Real,
)
    s0 = Int(S0); i0 = Int(I0); z = Int(Z)
    (s0 >= 1 && i0 >= 1) || throw(ArgumentError("Require S0 >= 1 and I0 >= 1."))
    (0 <= z <= s0) || throw(ArgumentError("Z must lie in 0:$s0; got $z."))
    d0 = Float64(D0)
    if !isfinite(d0) || d0 < 0.0
        return (loglik = -Inf, grad_β = 0.0, grad_D0 = 0.0)
    end
    durs = vcat(Float64[Float64(i0) * d0], fill(d0, s0))
    r = sellke_finalsize_loglik_and_grad(s0, i0, z, β, durs)
    if !isfinite(r.loglik)
        return (loglik = -Inf, grad_β = 0.0, grad_D0 = 0.0)
    end
    g_D0 = Float64(i0) * r.grad_durations[1] + sum(view(r.grad_durations, 2:(s0 + 1)))
    return (loglik = r.loglik, grad_β = r.grad_β, grad_D0 = g_D0)
end

# Internal log-space time-indexed engine accepting log_β directly (eliminating
# arbitrary exp/log cutoffs and preventing underflow in deep lag-kernel tails).
function _sellke_ts_logβ_loglik_and_grad(
    obs::TimeSeriesOutbreak,
    log_β_vec::Vector{Float64},
    kernel_scale::Float64,
    kernel_shape::Float64,
    kernel::Symbol,
    L_max::Int,
    λ_ext::Float64,
)
    K = length(obs.y_obs)
    zero_ret = (loglik = -Inf, grad_logβ = zeros(Float64, K), grad_β = zeros(Float64, K),
                grad_log_scale = 0.0, grad_log_shape = 0.0,
                grad_scale = 0.0, grad_shape = 0.0)

    kernel in (:single_lag, :gamma, :weibull) || throw(ArgumentError("Unsupported kernel=$kernel."))
    Lm = kernel === :single_lag ? 1 : L_max
    Lm >= 1 || throw(ArgumentError("L_max must be >= 1."))
    (isfinite(λ_ext) && λ_ext >= 0.0) || throw(ArgumentError("λ_ext must be finite and >= 0."))

    if any(lb -> isnan(lb) || lb == Inf, log_β_vec) ||
       (kernel !== :single_lag && (!isfinite(kernel_scale) || kernel_scale <= 0.0 ||
                                   !isfinite(kernel_shape) || kernel_shape <= 0.0))
        return zero_ret
    end

    kw = if Lm == 1
        (w = Float64[1.0], log_w = Float64[0.0], dlog_scale = Float64[0.0], dlog_shape = Float64[0.0])
    else
        _discrete_gen_kernel_and_dlog(kernel, Lm, obs.dt, kernel_scale, kernel_shape)
    end
    if any(!isfinite, kw.log_w) || any(!isfinite, kw.dlog_scale) || any(!isfinite, kw.dlog_shape)
        return zero_ret
    end

    S0 = obs.S0
    I0 = obs.I0
    N = Float64(S0 + I0)
    log_N = log(N)
    dt = obs.dt
    ys = obs.y_obs
    log_ext = (λ_ext > 0.0 && dt > 0.0) ? (log(λ_ext) + log(dt)) : -Inf
    ext_haz = (λ_ext > 0.0 && dt > 0.0) ? (λ_ext * dt) : 0.0

    ll = 0.0
    g_logβ = zeros(Float64, K)
    g_β = zeros(Float64, K)
    bar_log_w = zeros(Float64, Lm)
    S_prev = S0
    log_terms = Vector{Float64}(undef, Lm)

    @inbounds for m in 1:K
        ym = ys[m]
        if ym > S_prev
            return zero_ret
        end
        s_esc = S_prev - ym

        # Exact log-space infectious pressure log_pres = log(∑_l w_l I_{m-l})
        l_lim = min(m, Lm)
        max_lt = -Inf
        for l in 1:l_lim
            I_prev = (m - l == 0) ? I0 : ys[m - l]
            if I_prev > 0
                lt = kw.log_w[l] + log(Float64(I_prev))
                log_terms[l] = lt
                lt > max_lt && (max_lt = lt)
            else
                log_terms[l] = -Inf
            end
        end
        log_pres = -Inf
        if isfinite(max_lt)
            acc = 0.0
            for l in 1:l_lim
                lt = log_terms[l]
                isfinite(lt) && (acc += exp(lt - max_lt))
            end
            log_pres = max_lt + log(acc)
        end

        lβm = log_β_vec[m]
        log_endog = (lβm == -Inf || log_pres == -Inf) ? -Inf : (lβm - log_N + log_pres)
        log_Δm = _log_add_exp(log_ext, log_endog)

        # Evaluate log-likelihood and log-hazard adjoint bar_logΔ = ∂ll_m / ∂log Δ_m
        # (and raw hazard adjoint when β_m = 0)
        if log_Δm == -Inf
            if ym > 0
                return zero_ret
            end
            # Zero hazard and zero observed cases -> ll += 0; right derivative w.r.t. β_m is -S_prev * pres / N
            if log_pres > -Inf && s_esc > 0
                g_β[m] = -Float64(s_esc) * exp(log_pres - log_N)
            end
        else
            Δm = log_Δm > 709.0 ? Inf : exp(log_Δm)
            if isinf(Δm)
                if s_esc > 0
                    return zero_ret
                end
                # ym == S_prev > 0 with saturated infection prob 1: log(1 - e^-Δ) = 0, s_esc * Δ = 0
                ll += _ts_logbinomial(S_prev, ym)
                bar_logΔ = 0.0
            else
                if ym > 0
                    ll += _ts_logbinomial(S_prev, ym) + Float64(ym) * _log1mexp_from_log(log_Δm)
                end
                if s_esc > 0
                    ll -= Float64(s_esc) * Δm
                end
                # Exact ∂ll_m / ∂log Δ_m = ym * (Δ_m / expm1(Δ_m)) - s_esc * Δ_m (smooth as Δ_m -> 0!)
                bar_logΔ = (ym > 0 ? Float64(ym) * _delta_over_expm1(Δm) : 0.0) -
                           (s_esc > 0 ? Float64(s_esc) * Δm : 0.0)
            end

            if log_endog > -Inf
                share_endog = exp(log_endog - log_Δm)
                bar_log_endog = bar_logΔ * share_endog
                g_logβ[m] = bar_log_endog
                # Raw ∂ll_m / ∂β_m = bar_log_endog / β_m; compute stably via log-space if needed
                if lβm > -700.0 && lβm < 700.0
                    g_β[m] = bar_log_endog * exp(-lβm)
                else
                    # For extreme lβm: ∂ll_m / ∂β_m = (ym * _delta_over_expm1(Δm) / Δm - s_esc) * pres / N
                    if isfinite(Δm)
                        bar_Δ_over_pres = if ym > 0
                            Float64(ym) * exp(log_pres - log_N - log_Δm) * _delta_over_expm1(Δm)
                        else
                            0.0
                        end
                        g_β[m] = bar_Δ_over_pres - (s_esc > 0 ? Float64(s_esc) * exp(log_pres - log_N) : 0.0)
                    end
                end
                # Propagate into log lag weights: ∂log_pres / ∂log_w_l = exp(log_terms[l] - log_pres)
                if Lm > 1 && bar_log_endog != 0.0
                    for l in 1:l_lim
                        lt = log_terms[l]
                        if isfinite(lt)
                            bar_log_w[l] += bar_log_endog * exp(lt - log_pres)
                        end
                    end
                end
            elseif log_pres > -Inf && isfinite(Δm)
                # β_m == 0, λ_ext > 0: exact right derivative w.r.t. β_m
                bar_Δ = (ym > 0 ? Float64(ym) * _ts_dlog1mexp(Δm) : 0.0) - Float64(s_esc)
                g_β[m] = bar_Δ * exp(log_pres - log_N)
            end
        end
        S_prev -= ym
    end

    g_lsc = 0.0
    g_lsh = 0.0
    g_sc = 0.0
    g_sh = 0.0
    if Lm > 1
        # Softmax log-weight pullback: log w_l = log u_l - log ∑_j exp(log u_j)
        # => ∂ll / ∂log u_l = bar_log_w[l] - w_l * (∑_j bar_log_w[j])
        sum_blw = sum(bar_log_w)
        @inbounds for l in 1:Lm
            bu = bar_log_w[l] - kw.w[l] * sum_blw
            g_lsc += bu * kw.dlog_scale[l]
            g_lsh += bu * kw.dlog_shape[l]
        end
        g_sc = g_lsc / kernel_scale
        g_sh = g_lsh / kernel_shape
    end

    if !isfinite(ll) || !all(isfinite, g_logβ) || !all(isfinite, g_β) ||
       !isfinite(g_lsc) || !isfinite(g_lsh) || !isfinite(g_sc) || !isfinite(g_sh)
        return zero_ret
    end
    return (loglik = ll, grad_logβ = g_logβ, grad_β = g_β,
            grad_log_scale = g_lsc, grad_log_shape = g_lsh,
            grad_scale = g_sc, grad_shape = g_sh)
end

"""
    sellke_timeseries_loglik_and_grad(obs::TimeSeriesOutbreak, β_vec,
                                      kernel_scale, kernel_shape;
                                      kernel = :gamma, L_max = 10, λ_ext = 0.0)

Compute the exact log-space `O(K L_max)` time-indexed Sellke Binomial
log-likelihood `log p(y_{1:K} | β_{1:K}, kernel_scale, kernel_shape)` and its
exact analytical gradients `(loglik, grad_β, grad_scale, grad_shape)`.
"""
function sellke_timeseries_loglik_and_grad(
    obs::TimeSeriesOutbreak,
    β_vec::AbstractVector{<:Real},
    kernel_scale::Real,
    kernel_shape::Real;
    kernel::Symbol = :gamma,
    L_max::Integer = 10,
    λ_ext::Real = 0.0,
)
    K = length(obs.y_obs)
    length(β_vec) == K || throw(DimensionMismatch("Expected β_vec of length $K, got $(length(β_vec))."))
    βf = _materialize_vec(Float64, β_vec)
    sc = Float64(kernel_scale)
    sh = Float64(kernel_shape)
    if any(b -> !isfinite(b) || b < 0.0, βf)
        return (loglik = -Inf, grad_β = zeros(Float64, K), grad_scale = 0.0, grad_shape = 0.0)
    end
    log_β = Float64[b == 0.0 ? -Inf : log(b) for b in βf]
    r = _sellke_ts_logβ_loglik_and_grad(obs, log_β, sc, sh, kernel, Int(L_max), Float64(λ_ext))
    return (loglik = r.loglik, grad_β = r.grad_β, grad_scale = r.grad_scale, grad_shape = r.grad_shape)
end

function sellke_timeseries_loglik_and_grad(
    obs::TimeSeriesOutbreak,
    β::Real,
    kernel_scale::Real,
    kernel_shape::Real;
    kernel::Symbol = :gamma,
    L_max::Integer = 10,
    λ_ext::Real = 0.0,
)
    K = length(obs.y_obs)
    r = sellke_timeseries_loglik_and_grad(obs, fill(Float64(β), K), kernel_scale, kernel_shape;
                                          kernel = kernel, L_max = L_max, λ_ext = λ_ext)
    return (loglik = r.loglik, grad_β = sum(r.grad_β), grad_scale = r.grad_scale, grad_shape = r.grad_shape)
end

# Cancellation-free raw emission log-weight and raw ∂log w / ∂ρ
@inline function _hmm_raw_obs_logw_and_dρ(obs_model::Symbol, y::Int, c::Int,
                                          ρ::Float64, obs_bg::Float64, obs_disp::Float64)
    if obs_model === :binomial
        y > c && return (-Inf, 0.0)
        if ρ == 0.0
            return y == 0 ? (0.0, -Float64(c)) : (-Inf, 0.0)
        elseif ρ == 1.0
            return y == c ? (0.0, Float64(y)) : (-Inf, 0.0)
        else
            lw = _ts_logbinomial(c, y) +
                 (y > 0 ? Float64(y) * log(ρ) : 0.0) +
                 (c > y ? Float64(c - y) * log1p(-ρ) : 0.0)
            dρ = (y > 0 ? Float64(y) / ρ : 0.0) - (c > y ? Float64(c - y) / (1.0 - ρ) : 0.0)
            return (lw, dρ)
        end
    elseif obs_model === :poisson
        μ = obs_bg + ρ * Float64(c)
        μ > 0.0 || return (y == 0 ? (0.0, -Float64(c)) : (-Inf, 0.0))
        lw = (y > 0 ? Float64(y) * log(μ) : 0.0) - μ - loggamma(Float64(y + 1))
        dρ = (y > 0 ? Float64(y) / μ : 0.0) * Float64(c) - Float64(c)
        return (lw, dρ)
    elseif obs_model === :negbin
        μ = obs_bg + ρ * Float64(c)
        κ = obs_disp
        μ > 0.0 || return (y == 0 ? (0.0, -Float64(c)) : (-Inf, 0.0))
        lw = loggamma(Float64(y) + κ) - loggamma(κ) - loggamma(Float64(y + 1)) +
             κ * log(κ / (κ + μ)) + (y > 0 ? Float64(y) * log(μ / (κ + μ)) : 0.0)
        dρ = ((y > 0 ? Float64(y) / μ : 0.0) - (Float64(y) + κ) / (κ + μ)) * Float64(c)
        return (lw, dρ)
    else
        throw(ArgumentError("obs_model must be :binomial, :poisson, or :negbin."))
    end
end

"""
    sellke_hmm_loglik_and_grad(obs::TimeSeriesOutbreak, β_vec, p_report;
                               obs_model = :binomial, λ_ext = 0.0,
                               obs_bg = 1e-3, obs_disp = 5.0)

Compute the exact unpruned log-space forward-backward HMM log-likelihood for an
imperfectly reported single-lag generation chain and its exact raw analytical
gradients `(loglik, grad_β, grad_p_report)` with respect to transmission rates
`β_vec >= 0` and reporting probability `p_report ∈ [0, 1]` without logit-boundary
cancellation or near-zero rate underflow.
"""
function sellke_hmm_loglik_and_grad(
    obs::TimeSeriesOutbreak,
    β_vec::AbstractVector{<:Real},
    p_report::Real;
    obs_model::Symbol = :binomial,
    λ_ext::Real = 0.0,
    obs_bg::Real = 1e-3,
    obs_disp::Real = 5.0,
)
    K = length(obs.y_obs)
    length(β_vec) == K || throw(DimensionMismatch("Expected β_vec of length $K, got $(length(β_vec))."))
    obs_model in (:binomial, :poisson, :negbin) ||
        throw(ArgumentError("obs_model must be :binomial, :poisson, or :negbin."))
    lext = Float64(λ_ext); obg = Float64(obs_bg); odisp = Float64(obs_disp)
    (isfinite(lext) && lext >= 0.0 && isfinite(obg) && obg >= 0.0 && isfinite(odisp) && odisp > 0.0) ||
        throw(ArgumentError("Invalid HMM hyperparameters."))

    βf = _materialize_vec(Float64, β_vec)
    ρ = Float64(p_report)
    zero_ret = (loglik = -Inf, grad_β = zeros(Float64, K), grad_p_report = 0.0)
    if any(b -> !isfinite(b) || b < 0.0, βf) || !isfinite(ρ) || !(0.0 <= ρ <= 1.0)
        return zero_ret
    end

    S0 = obs.S0
    I0 = obs.I0
    N = Float64(S0 + I0)
    inv_N = 1.0 / N
    dt = obs.dt

    logC = Matrix{Float64}(undef, S0 + 1, S0 + 1)
    @inbounds for s in 0:S0, c in 0:s
        logC[s + 1, c + 1] = _ts_logbinomial(s, c)
    end

    lw_mat = Matrix{Float64}(undef, K, S0 + 1)
    dρ_mat = Matrix{Float64}(undef, K, S0 + 1)
    @inbounds for m in 1:K
        ym = obs.y_obs[m]
        any_fin = false
        for c in 0:S0
            lw, dρ = _hmm_raw_obs_logw_and_dρ(obs_model, ym, c, ρ, obg, odisp)
            lw_mat[m, c + 1] = lw
            dρ_mat[m, c + 1] = dρ
            isfinite(lw) && (any_fin = true)
        end
        any_fin || return zero_ret
    end

    # Forward pass in exact log-space
    log_α_list = [fill(-Inf, S0 + 1, S0 + 1) for _ in 1:K]
    ll = 0.0
    logZ1 = 0.0

    # Step m = 1
    β1 = βf[1]
    ΔH1 = lext * dt + (β1 * inv_N) * Float64(I0)
    @inbounds begin
        la1 = log_α_list[1]
        if ΔH1 <= 0.0
            lw0 = lw_mat[1, 1]
            isfinite(lw0) || return zero_ret
            la1[S0 + 1, 1] = 0.0
            logZ1 = lw0
            ll += lw0
        else
            lq1 = _ts_log1mexp(ΔH1)
            max_v = -Inf
            for c in 0:S0
                lw = lw_mat[1, c + 1]
                isfinite(lw) || continue
                lv = logC[S0 + 1, c + 1] + (c > 0 ? Float64(c) * lq1 : 0.0) - Float64(S0 - c) * ΔH1 + lw
                la1[S0 - c + 1, c + 1] = lv
                lv > max_v && (max_v = lv)
            end
            isfinite(max_v) || return zero_ret
            s_exp = 0.0
            for c in 0:S0
                lv = la1[S0 - c + 1, c + 1]
                isfinite(lv) && (s_exp += exp(lv - max_v))
            end
            logZ1 = max_v + log(s_exp)
            ll += logZ1
            for c in 0:S0
                lv = la1[S0 - c + 1, c + 1]
                isfinite(lv) && (la1[S0 - c + 1, c + 1] = lv - logZ1)
            end
        end
    end

    # Steps m = 2..K
    ΔH_i = Vector{Float64}(undef, S0 + 1)
    lq_i = Vector{Float64}(undef, S0 + 1)
    dlq_i = Vector{Float64}(undef, S0 + 1)
    log_terms = Vector{Float64}(undef, S0 + 1)

    @inbounds for m in 2:K
        la_prev = log_α_list[m - 1]
        la_cur = log_α_list[m]
        βm = βf[m]
        for i in 0:S0
            dh = lext * dt + (βm * inv_N) * Float64(i)
            ΔH_i[i + 1] = dh
            lq_i[i + 1] = dh > 0.0 ? _ts_log1mexp(dh) : -Inf
        end

        max_all = -Inf
        for s_next in 0:S0, c in 0:(S0 - s_next)
            lw = lw_mat[m, c + 1]
            isfinite(lw) || continue
            s_prev = s_next + c
            max_i = S0 - s_prev
            max_lt = -Inf
            for i in 0:max_i
                lap = la_prev[s_prev + 1, i + 1]
                if !isfinite(lap)
                    log_terms[i + 1] = -Inf
                    continue
                end
                dh = ΔH_i[i + 1]
                lt = if dh <= 0.0
                    c == 0 ? lap : -Inf
                else
                    lap + logC[s_prev + 1, c + 1] + (c > 0 ? Float64(c) * lq_i[i + 1] : 0.0) - Float64(s_next) * dh
                end
                log_terms[i + 1] = lt
                lt > max_lt && (max_lt = lt)
            end
            isfinite(max_lt) || continue
            s_sum = 0.0
            for i in 0:max_i
                lt = log_terms[i + 1]
                isfinite(lt) && (s_sum += exp(lt - max_lt))
            end
            lv = max_lt + log(s_sum) + lw
            la_cur[s_next + 1, c + 1] = lv
            lv > max_all && (max_all = lv)
        end
        isfinite(max_all) || return zero_ret
        z_sum = 0.0
        for s_next in 0:S0, c in 0:(S0 - s_next)
            lv = la_cur[s_next + 1, c + 1]
            isfinite(lv) && (z_sum += exp(lv - max_all))
        end
        logZm = max_all + log(z_sum)
        ll += logZm
        for s_next in 0:S0, c in 0:(S0 - s_next)
            lv = la_cur[s_next + 1, c + 1]
            isfinite(lv) && (la_cur[s_next + 1, c + 1] = lv - logZm)
        end
    end

    # Exact backward smoothing & raw-coordinate score accumulation
    ξ = zeros(Float64, S0 + 1, S0 + 1)
    @inbounds for s in 0:S0, c in 0:(S0 - s)
        lv = log_α_list[K][s + 1, c + 1]
        isfinite(lv) && (ξ[s + 1, c + 1] = exp(lv))
    end
    ξ_prev = zeros(Float64, S0 + 1, S0 + 1)
    g_β = zeros(Float64, K)
    g_ρ = 0.0

    @inbounds for m in K:-1:2
        la_prev = log_α_list[m - 1]
        βm = βf[m]

        # Emission gradient w.r.t. raw ρ
        for s in 0:S0, c in 0:(S0 - s)
            xm = ξ[s + 1, c + 1]
            xm == 0.0 && continue
            g_ρ += xm * dρ_mat[m, c + 1]
        end

        for i in 0:S0
            dh = lext * dt + (βm * inv_N) * Float64(i)
            ΔH_i[i + 1] = dh
            if dh > 0.0
                lq_i[i + 1] = _ts_log1mexp(dh)
                dlq_i[i + 1] = _ts_dlog1mexp(dh)
            else
                lq_i[i + 1] = -Inf
                dlq_i[i + 1] = 0.0
            end
        end

        fill!(ξ_prev, 0.0)
        gm = 0.0
        for s_next in 0:S0, c in 0:(S0 - s_next)
            xm = ξ[s_next + 1, c + 1]
            xm == 0.0 && continue
            s_prev = s_next + c
            max_i = S0 - s_prev
            max_lt = -Inf
            for i in 0:max_i
                lap = la_prev[s_prev + 1, i + 1]
                if !isfinite(lap)
                    log_terms[i + 1] = -Inf
                    continue
                end
                dh = ΔH_i[i + 1]
                lt = if dh <= 0.0
                    c == 0 ? lap : -Inf
                else
                    lap + logC[s_prev + 1, c + 1] + (c > 0 ? Float64(c) * lq_i[i + 1] : 0.0) - Float64(s_next) * dh
                end
                log_terms[i + 1] = lt
                lt > max_lt && (max_lt = lt)
            end
            isfinite(max_lt) || continue
            denom = 0.0
            for i in 0:max_i
                lt = log_terms[i + 1]
                isfinite(lt) && (denom += exp(lt - max_lt))
            end
            log_denom = max_lt + log(denom)
            inv_den = xm / denom
            for i in 0:max_i
                lt = log_terms[i + 1]
                isfinite(lt) || continue
                pw = exp(lt - max_lt) * inv_den
                ξ_prev[s_prev + 1, i + 1] += pw
                if i > 0
                    dh = ΔH_i[i + 1]
                    d_dh_dβ = Float64(i) * inv_N
                    if dh <= 0.0
                        gm += pw * (-Float64(s_next)) * d_dh_dβ
                    else
                        # Cancel one power of (1 - e^-dh) in log-space when c >= 1 to prevent
                        # subnormal * Inf overflow as dh -> 0+
                        pos_term = if c > 0
                            lap = la_prev[s_prev + 1, i + 1]
                            log_em = lap + logC[s_prev + 1, c + 1] +
                                     (c > 1 ? Float64(c - 1) * lq_i[i + 1] : 0.0) -
                                     Float64(s_next + 1) * dh - log_denom
                            xm * Float64(c) * exp(log_em)
                        else
                            0.0
                        end
                        gm += (pos_term - pw * Float64(s_next)) * d_dh_dβ
                    end
                end
            end
        end
        g_β[m] = gm
        ξ, ξ_prev = ξ_prev, ξ
    end

    # Step m = 1 emission & transition gradients directly in raw coordinates
    # Cancels one power of (1 - e^-ΔH1) in log-space for c >= 1 so ΔH1 = 0+ and ΔH1 = 1e-311
    # are exact without subnormal*Inf overflow (including the c = 1 emerging boundary term!).
    @inbounds begin
        for c in 0:S0
            x1 = ξ[S0 - c + 1, c + 1]
            x1 == 0.0 && continue
            g_ρ += x1 * dρ_mat[1, c + 1]
        end
        d_dh1_dβ = Float64(I0) * inv_N
        lq1 = ΔH1 > 0.0 ? _ts_log1mexp(ΔH1) : -Inf
        g1 = 0.0
        if K == 1
            for c in 0:S0
                lw = lw_mat[1, c + 1]
                isfinite(lw) || continue
                x1 = ξ[S0 - c + 1, c + 1]
                pos_c = if c >= 1 && (c == 1 || ΔH1 > 0.0)
                    log_em = logC[S0 + 1, c + 1] + (c > 1 ? Float64(c - 1) * lq1 : 0.0) -
                             Float64(S0 - c + 1) * ΔH1 + lw - logZ1
                    Float64(c) * exp(log_em)
                else
                    0.0
                end
                g1 += (pos_c - x1 * Float64(S0 - c)) * d_dh1_dβ
            end
        elseif ΔH1 <= 0.0
            g1 = -Float64(S0) * d_dh1_dβ * ξ[S0 + 1, 1]
        else
            for c in 0:S0
                x1 = ξ[S0 - c + 1, c + 1]
                x1 == 0.0 && continue
                lw = lw_mat[1, c + 1]
                isfinite(lw) || continue
                # Note ξ[S0-c+1, c+1] = α_1(c) * β_1(c), so cancelling q1 from α_1(c) yields
                # exact β_1(c) * c * exp(log_em_1) = (x1 / exp(la1)) * c * exp(log_em_1)
                # = x1 * c * exp(-lq1 - ΔH1) when ΔH1 > 1e-12, or direct when K == 1
                pos_c = if c >= 1
                    la1_c = log_α_list[1][S0 - c + 1, c + 1]
                    log_b1 = log(x1) - la1_c
                    log_em = logC[S0 + 1, c + 1] + (c > 1 ? Float64(c - 1) * lq1 : 0.0) -
                             Float64(S0 - c + 1) * ΔH1 + lw - logZ1 + log_b1
                    Float64(c) * exp(log_em)
                else
                    0.0
                end
                g1 += (pos_c - x1 * Float64(S0 - c)) * d_dh1_dβ
            end
        end
        g_β[1] = g1
    end

    if !isfinite(ll) || !all(isfinite, g_β) || !isfinite(g_ρ)
        return zero_ret
    end
    return (loglik = ll, grad_β = g_β, grad_p_report = g_ρ)
end

function sellke_hmm_loglik_and_grad(
    obs::TimeSeriesOutbreak,
    β::Real,
    p_report::Real;
    obs_model::Symbol = :binomial,
    λ_ext::Real = 0.0,
    obs_bg::Real = 1e-3,
    obs_disp::Real = 5.0,
)
    K = length(obs.y_obs)
    r = sellke_hmm_loglik_and_grad(obs, fill(Float64(β), K), p_report;
                                   obs_model = obs_model, λ_ext = λ_ext,
                                   obs_bg = obs_bg, obs_disp = obs_disp)
    return (loglik = r.loglik, grad_β = sum(r.grad_β), grad_p_report = r.grad_p_report)
end

# ---------------------------------------------------------------------------
# 2. Pure Scalar-Valued AD Primitives (Packed Dispatch for Zero Ambiguity)
# ---------------------------------------------------------------------------

function _sellke_finalsize_ll_packed(S0::Int, I0::Int, Z::Int, θ::AbstractVector{<:Real})::Float64
    return sellke_finalsize_loglik_and_grad(S0, I0, Z, θ[1], view(θ, 2:length(θ))).loglik
end

function _sellke_finalsize_ll_scalar_packed(S0::Int, I0::Int, Z::Int, θ::AbstractVector{<:Real})::Float64
    return sellke_finalsize_loglik_and_grad(S0, I0, Z, θ[1], θ[2]).loglik
end

function _sellke_finalsize_risk_packed(
    S0::Int, I0::Int, θ::AbstractVector{<:Real},
    objective::Symbol, r_crit::Int, cvar_alpha::Float64,
    custom_cost::Union{Nothing, Vector{Float64}}, vaccine_efficacy::Float64,
)::Float64
    return sellke_bridge_risk_and_grad(
        S0, I0, θ[1], view(θ, 3:length(θ));
        objective = objective, r_crit = r_crit, cvar_alpha = cvar_alpha,
        custom_cost = custom_cost, vaccine_coverage = θ[2],
        vaccine_efficacy = vaccine_efficacy,
    ).value
end

function _sellke_finalsize_risk_scalar_packed(
    S0::Int, I0::Int, θ::AbstractVector{<:Real},
    objective::Symbol, r_crit::Int, cvar_alpha::Float64,
    custom_cost::Union{Nothing, Vector{Float64}}, vaccine_efficacy::Float64,
)::Float64
    return sellke_bridge_risk_and_grad(
        S0, I0, θ[1], θ[3];
        objective = objective, r_crit = r_crit, cvar_alpha = cvar_alpha,
        custom_cost = custom_cost, vaccine_coverage = θ[2],
        vaccine_efficacy = vaccine_efficacy,
    ).value
end

function _sellke_ts_ll_packed(
    obs::TimeSeriesOutbreak, θ::AbstractVector{<:Real},
    kernel::Symbol, L_max::Int, λ_ext::Float64,
)::Float64
    K = length(obs.y_obs)
    return sellke_timeseries_loglik_and_grad(
        obs, view(θ, 1:K), θ[K + 1], θ[K + 2];
        kernel = kernel, L_max = L_max, λ_ext = λ_ext,
    ).loglik
end

function _sellke_hmm_ll_packed(
    obs::TimeSeriesOutbreak, θ::AbstractVector{<:Real},
    obs_model::Symbol, λ_ext::Float64, obs_bg::Float64, obs_disp::Float64,
)::Float64
    K = length(obs.y_obs)
    return sellke_hmm_loglik_and_grad(
        obs, view(θ, 1:K), θ[K + 1];
        obs_model = obs_model, λ_ext = λ_ext, obs_bg = obs_bg, obs_disp = obs_disp,
    ).loglik
end

function _sellke_npi_obj_packed(
    scenarios::Vector{NPIScenario}, u::AbstractVector{<:Real},
    w_inf::Float64, w_peak::Float64, capacity::Float64, capacity_tau::Float64,
    c_linear::Float64, c_quad::Float64, c_smooth::Float64,
)::Float64
    return npi_schedule_objective_and_grad(
        scenarios, u;
        w_inf = w_inf, w_peak = w_peak, capacity = capacity,
        capacity_tau = capacity_tau, c_linear = c_linear,
        c_quad = c_quad, c_smooth = c_smooth,
    ).objective
end

function _sellke_post_ld_packed(post::AbstractSellkePosterior, q::AbstractVector{<:Real})::Float64
    return logdensity_and_gradient(post, q).logp
end

# ---- Public AD-differentiable scalar wrappers ----

"""
    sellke_finalsize_loglik(S0, I0, Z, β, durations) -> Real

Pure AD-differentiable exact log-space `O(S0^3)` Sellke final-size log-likelihood.
Differentiates with respect to positional `(β, durations)` (or scalar `D0 >= 0`)
via `ForwardDiff` (`SellkeForwardDiffExt`) and `ChainRulesCore` (`SellkeChainRulesCoreExt`).
"""
function sellke_finalsize_loglik(
    S0::Integer, I0::Integer, Z::Integer, β::Real, durations::AbstractVector{<:Real},
)
    T = _promote_ad_eltype(β, durations)
    θ = Vector{T}(undef, 1 + length(durations))
    θ[1] = convert(T, β)
    j = 1
    for d in durations
        j += 1
        @inbounds θ[j] = convert(T, d)
    end
    return _sellke_finalsize_ll_packed(Int(S0), Int(I0), Int(Z), θ)
end

function sellke_finalsize_loglik(
    S0::Integer, I0::Integer, Z::Integer, β::Real, D0::Real,
)
    T = _promote_ad_eltype(β, D0)
    θ = T[convert(T, β), convert(T, D0)]
    return _sellke_finalsize_ll_scalar_packed(Int(S0), Int(I0), Int(Z), θ)
end

"""
    sellke_finalsize_risk(S0, I0, β, v, durations;
                          objective = :expected_size, r_crit = max(1, div(S0, 2)),
                          cvar_alpha = 0.9, custom_cost = nothing,
                          vaccine_efficacy = 0.85) -> Real

Pure AD-differentiable exact Sellke final-size risk functional (`:expected_size`,
`:exceedance`, `:cvar`, or `:custom`) as a function of positional `(β, v, durations)`
(or scalar `D0`). Keyword arguments (`r_crit`, `cvar_alpha`, `custom_cost`,
`vaccine_efficacy`) are treated as fixed configuration parameters.

For `objective = :cvar`, derivatives are exact away from discrete quantile ties
(`F(r*) > α`); at exact ties (`F(r*) == α`), AD returns the lower-quantile active-branch
element of the Clarke generalized gradient (inspect `cvar_tie` via
`sellke_bridge_risk_and_grad` when checking smoothness).
"""
function sellke_finalsize_risk(
    S0::Integer, I0::Integer, β::Real, v::Real, durations::AbstractVector{<:Real};
    objective::Symbol = :expected_size,
    r_crit::Integer = max(1, div(Int(S0), 2)),
    cvar_alpha::Real = 0.9,
    custom_cost::Union{Nothing, AbstractVector{<:Real}} = nothing,
    vaccine_efficacy::Real = 0.85,
)
    T = _promote_ad_eltype(β, v, durations)
    θ = Vector{T}(undef, 2 + length(durations))
    θ[1] = convert(T, β); θ[2] = convert(T, v)
    j = 2
    for d in durations
        j += 1
        @inbounds θ[j] = convert(T, d)
    end
    cc = isnothing(custom_cost) ? nothing : collect(Float64, custom_cost)
    return _sellke_finalsize_risk_packed(Int(S0), Int(I0), θ, objective, Int(r_crit),
                                         Float64(cvar_alpha), cc, Float64(vaccine_efficacy))
end

function sellke_finalsize_risk(
    S0::Integer, I0::Integer, β::Real, v::Real, D0::Real;
    objective::Symbol = :expected_size,
    r_crit::Integer = max(1, div(Int(S0), 2)),
    cvar_alpha::Real = 0.9,
    custom_cost::Union{Nothing, AbstractVector{<:Real}} = nothing,
    vaccine_efficacy::Real = 0.85,
)
    T = _promote_ad_eltype(β, v, D0)
    θ = T[convert(T, β), convert(T, v), convert(T, D0)]
    cc = isnothing(custom_cost) ? nothing : collect(Float64, custom_cost)
    return _sellke_finalsize_risk_scalar_packed(Int(S0), Int(I0), θ, objective, Int(r_crit),
                                                Float64(cvar_alpha), cc, Float64(vaccine_efficacy))
end

"""
    sellke_timeseries_loglik(obs::TimeSeriesOutbreak, β_vec, kernel_scale, kernel_shape;
                             kernel = :gamma, L_max = 10, λ_ext = 0.0) -> Real
    sellke_timeseries_loglik(obs::TimeSeriesOutbreak, β_vec; kernel = :gamma, L_max = 10,
                             kernel_scale = 2.0, kernel_shape = 2.0, λ_ext = 0.0) -> Real

Pure AD-differentiable exact log-space `O(K L_max)` time-indexed Sellke Binomial
log-likelihood. Pass positional `(β_or_vec, kernel_scale, kernel_shape)` to
differentiate all continuous parameters via `ForwardDiff` or `ChainRulesCore`
(`Zygote`, `Turing.jl`, `Flux`/`Lux`); `kernel`, `L_max`, and `λ_ext` are fixed
configuration keywords.
"""
function sellke_timeseries_loglik(
    obs::TimeSeriesOutbreak,
    β_vec::AbstractVector{<:Real},
    kernel_scale::Real,
    kernel_shape::Real;
    kernel::Symbol = :gamma,
    L_max::Integer = 10,
    λ_ext::Real = 0.0,
)
    K = length(obs.y_obs)
    length(β_vec) == K || throw(DimensionMismatch("Expected β_vec of length $K, got $(length(β_vec))."))
    T = _promote_ad_eltype(β_vec, kernel_scale, kernel_shape)
    θ = Vector{T}(undef, K + 2)
    j = 0
    for b in β_vec
        j += 1
        @inbounds θ[j] = convert(T, b)
    end
    θ[K + 1] = convert(T, kernel_scale)
    θ[K + 2] = convert(T, kernel_shape)
    Lm = kernel === :single_lag ? 1 : Int(L_max)
    return _sellke_ts_ll_packed(obs, θ, kernel, Lm, Float64(λ_ext))
end

function sellke_timeseries_loglik(
    obs::TimeSeriesOutbreak,
    β::Real,
    kernel_scale::Real,
    kernel_shape::Real;
    kernel::Symbol = :gamma,
    L_max::Integer = 10,
    λ_ext::Real = 0.0,
)
    K = length(obs.y_obs)
    T = _promote_ad_eltype(β, kernel_scale, kernel_shape)
    θ = Vector{T}(undef, K + 2)
    β_t = convert(T, β)
    @inbounds for m in 1:K
        θ[m] = β_t
    end
    θ[K + 1] = convert(T, kernel_scale)
    θ[K + 2] = convert(T, kernel_shape)
    Lm = kernel === :single_lag ? 1 : Int(L_max)
    return _sellke_ts_ll_packed(obs, θ, kernel, Lm, Float64(λ_ext))
end

function sellke_timeseries_loglik(
    obs::TimeSeriesOutbreak,
    β_or_vec::Union{Real, AbstractVector{<:Real}};
    kernel::Symbol = :gamma,
    L_max::Integer = 10,
    kernel_scale::Real = 2.0,
    kernel_shape::Real = 2.0,
    λ_ext::Real = 0.0,
)
    return sellke_timeseries_loglik(obs, β_or_vec, kernel_scale, kernel_shape;
                                    kernel = kernel, L_max = L_max, λ_ext = λ_ext)
end

"""
    sellke_hmm_loglik(obs::TimeSeriesOutbreak, β_or_vec, p_report;
                      obs_model = :binomial, λ_ext = 0.0,
                      obs_bg = 1e-3, obs_disp = 5.0) -> Real

Pure AD-differentiable exact unpruned log-space HMM log-likelihood for an
imperfectly reported single-lag generation chain. Differentiable with respect
to positional `(β_or_vec, p_report)` (`β >= 0`, `p_report ∈ [0, 1]`); keyword
arguments are fixed configuration parameters.
"""
function sellke_hmm_loglik(
    obs::TimeSeriesOutbreak,
    β_vec::AbstractVector{<:Real},
    p_report::Real;
    obs_model::Symbol = :binomial,
    λ_ext::Real = 0.0,
    obs_bg::Real = 1e-3,
    obs_disp::Real = 5.0,
)
    K = length(obs.y_obs)
    length(β_vec) == K || throw(DimensionMismatch("Expected β_vec of length $K, got $(length(β_vec))."))
    T = _promote_ad_eltype(β_vec, p_report)
    θ = Vector{T}(undef, K + 1)
    j = 0
    for b in β_vec
        j += 1
        @inbounds θ[j] = convert(T, b)
    end
    θ[K + 1] = convert(T, p_report)
    return _sellke_hmm_ll_packed(obs, θ, obs_model, Float64(λ_ext), Float64(obs_bg), Float64(obs_disp))
end

function sellke_hmm_loglik(
    obs::TimeSeriesOutbreak,
    β::Real,
    p_report::Real;
    obs_model::Symbol = :binomial,
    λ_ext::Real = 0.0,
    obs_bg::Real = 1e-3,
    obs_disp::Real = 5.0,
)
    K = length(obs.y_obs)
    T = _promote_ad_eltype(β, p_report)
    θ = Vector{T}(undef, K + 1)
    β_t = convert(T, β)
    @inbounds for m in 1:K
        θ[m] = β_t
    end
    θ[K + 1] = convert(T, p_report)
    return _sellke_hmm_ll_packed(obs, θ, obs_model, Float64(λ_ext), Float64(obs_bg), Float64(obs_disp))
end

"""
    sellke_npi_objective(scenarios, u; w_inf = 1.0, w_peak = 0.0,
                         capacity = 20.0, capacity_tau = 1.0,
                         c_linear = 0.0, c_quad = 50.0, c_smooth = 25.0) -> Real

Pure AD-differentiable finite-population mean-field Sellke NPI control objective.
Differentiates with respect to positional `u ∈ [0, 1]^K`; cost weights and
capacity are fixed configuration keywords.
"""
function sellke_npi_objective(
    scenarios::AbstractVector{NPIScenario},
    u::AbstractVector{<:Real};
    w_inf::Real = 1.0,
    w_peak::Real = 0.0,
    capacity::Real = 20.0,
    capacity_tau::Real = 1.0,
    c_linear::Real = 0.0,
    c_quad::Real = 50.0,
    c_smooth::Real = 25.0,
)
    sc_vec = scenarios isa Vector{NPIScenario} ? scenarios : collect(NPIScenario, scenarios)
    T = _promote_ad_eltype(u)
    u_vec = _materialize_vec(T, u)
    return _sellke_npi_obj_packed(sc_vec, u_vec, Float64(w_inf), Float64(w_peak),
                                  Float64(capacity), Float64(capacity_tau),
                                  Float64(c_linear), Float64(c_quad), Float64(c_smooth))
end

function sellke_npi_objective(sc::NPIScenario, u::AbstractVector{<:Real}; kwargs...)
    return sellke_npi_objective(NPIScenario[sc], u; kwargs...)
end

"""
    sellke_posterior_logdensity(post::AbstractSellkePosterior, q::AbstractVector{<:Real}) -> Real

Pure AD-differentiable log-posterior wrapper around any `AbstractSellkePosterior`.

**Important:** `sellke_posterior_logdensity` includes all priors defined inside `post`.
When building a custom `Turing.jl` `@model` with explicit prior `~` statements, call
the pure likelihood primitives (`sellke_timeseries_loglik`, `sellke_finalsize_loglik`,
`sellke_hmm_loglik`) inside `Turing.@addlogprob!` instead to avoid double-counting priors.
"""
function sellke_posterior_logdensity(post::AbstractSellkePosterior, q::AbstractVector{<:Real})
    T = _promote_ad_eltype(q)
    q_vec = _materialize_vec(T, q)
    return _sellke_post_ld_packed(post, q_vec)
end

# ---------------------------------------------------------------------------
# 3. Built-In Zero-Dependency Composable Posteriors (<: AbstractSellkePosterior)
# ---------------------------------------------------------------------------

"""
    SellkeCovariateTimeSeriesPosterior(obs::TimeSeriesOutbreak, X::AbstractMatrix{<:Real}; ...)

Exact smooth time-indexed Sellke Binomial posterior with covariate-driven
log-transmission `log β_m = (X γ)_m + η_m^{rw}` (optional random-walk residual
and optional learnable Gamma/Weibull lag kernel when `L_max >= 2`).
"""
struct SellkeCovariateTimeSeriesPosterior <: AbstractSellkePosterior
    outbreak::TimeSeriesOutbreak
    X::Matrix{Float64}
    kernel::Symbol
    L_max::Int
    fixed_scale::Float64
    fixed_shape::Float64
    infer_kernel_scale::Bool
    infer_kernel_shape::Bool
    include_rw::Bool
    rw_sigma::Float64
    rw_init_sigma::Float64
    λ_ext::Float64
    prior_γ_mean::Vector{Float64}
    prior_γ_sd::Vector{Float64}
    prior_log_scale::Tuple{Float64, Float64}
    prior_log_shape::Tuple{Float64, Float64}
    function SellkeCovariateTimeSeriesPosterior(
        obs::TimeSeriesOutbreak,
        X::AbstractMatrix{<:Real};
        kernel::Symbol = :gamma,
        L_max::Integer = 10,
        fixed_scale::Real = 2.0,
        fixed_shape::Real = 2.0,
        infer_kernel_scale::Bool = false,
        infer_kernel_shape::Bool = false,
        include_rw::Bool = false,
        rw_sigma::Real = 0.2,
        rw_init_sigma::Real = 0.5,
        λ_ext::Real = 0.0,
        prior_γ_mean::AbstractVector{<:Real} = zeros(Float64, size(X, 2)),
        prior_γ_sd::AbstractVector{<:Real} = fill(2.0, size(X, 2)),
        prior_log_scale::Tuple{Real, Real} = (log(2.0), 0.7),
        prior_log_shape::Tuple{Real, Real} = (log(2.0), 0.7),
    )
        K = length(obs.y_obs)
        sum(obs.y_obs) <= obs.S0 ||
            throw(ArgumentError("Exact time-indexed likelihood requires sum(obs.y_obs) <= obs.S0; got $(sum(obs.y_obs)) > $(obs.S0)."))
        size(X, 1) == K || throw(DimensionMismatch("Design matrix X must have K=$K rows; got $(size(X, 1))."))
        P = size(X, 2)
        P >= 1 || throw(ArgumentError("Design matrix X must have at least 1 column."))
        Base.require_one_based_indexing(X)
        Xf = Float64.(Matrix(X))
        all(isfinite, Xf) || throw(ArgumentError("Design matrix X must have finite entries."))
        kernel in (:single_lag, :gamma, :weibull) || throw(ArgumentError("Unsupported kernel=$kernel."))
        Lm = kernel === :single_lag ? 1 : Int(L_max)
        Lm >= 1 || throw(ArgumentError("L_max must be >= 1."))
        if Lm == 1 && (infer_kernel_scale || infer_kernel_shape)
            throw(ArgumentError("Cannot infer kernel parameters when L_max == 1 (normalized single-lag weight is identically 1)."))
        end
        p_mean = _materialize_vec(Float64, prior_γ_mean)
        p_sd = _materialize_vec(Float64, prior_γ_sd)
        length(p_mean) == P && length(p_sd) == P ||
            throw(DimensionMismatch("prior_γ_mean and prior_γ_sd must have length P=$P."))
        all(isfinite, p_mean) && all(s -> isfinite(s) && s > 0.0, p_sd) ||
            throw(ArgumentError("prior_γ_mean must be finite and prior_γ_sd must be finite and > 0."))
        fsc = Float64(fixed_scale); fsh = Float64(fixed_shape)
        rws = Float64(rw_sigma); rwi = Float64(rw_init_sigma); lext = Float64(λ_ext)
        (isfinite(fsc) && fsc > 0.0 && isfinite(fsh) && fsh > 0.0 &&
         isfinite(rws) && rws > 0.0 && isfinite(rwi) && rwi > 0.0 &&
         isfinite(lext) && lext >= 0.0) ||
            throw(ArgumentError("Scalar hyperparameters must be finite and positive (λ_ext >= 0)."))
        plsc = _checked_normal_prior(prior_log_scale, "prior_log_scale")
        plsh = _checked_normal_prior(prior_log_shape, "prior_log_shape")
        return new(obs, Xf, kernel, Lm, fsc, fsh, infer_kernel_scale, infer_kernel_shape,
                   include_rw, rws, rwi, lext, p_mean, p_sd, plsc, plsh)
    end
end

function posterior_dim(p::SellkeCovariateTimeSeriesPosterior)::Int
    P = size(p.X, 2)
    K = length(p.outbreak.y_obs)
    return P + (p.include_rw ? K : 0) + (p.infer_kernel_scale ? 1 : 0) + (p.infer_kernel_shape ? 1 : 0)
end

function logdensity_and_gradient(p::SellkeCovariateTimeSeriesPosterior, q::AbstractVector{<:Real})
    D = posterior_dim(p)
    length(q) == D || throw(DimensionMismatch("Expected q of length $D, got $(length(q))."))
    qf = _materialize_vec(Float64, q)
    grad = zeros(Float64, D)
    any(!isfinite, qf) && return (logp = -Inf, grad = grad)

    P = size(p.X, 2)
    K = length(p.outbreak.y_obs)
    γ = view(qf, 1:P)

    lp = 0.0
    c_norm = -0.5 * log(2.0 * pi)
    @inbounds for j in 1:P
        μj = p.prior_γ_mean[j]; σj = p.prior_γ_sd[j]
        z = (γ[j] - μj) / σj
        lp += -0.5 * z * z - log(σj) + c_norm
        grad[j] += -z / σj
    end

    η = p.X * γ
    idx = P
    rw_start = 0
    if p.include_rw
        rw_start = idx + 1
        η1 = qf[rw_start]
        σ0 = p.rw_init_sigma
        z0 = η1 / σ0
        lp += -0.5 * z0 * z0 - log(σ0) + c_norm
        grad[rw_start] += -z0 / σ0
        η[1] += η1
        σrw = p.rw_sigma
        @inbounds for m in 2:K
            ηm = qf[rw_start + m - 1]
            ηprev = qf[rw_start + m - 2]
            z = (ηm - ηprev) / σrw
            lp += -0.5 * z * z - log(σrw) + c_norm
            g_step = z / σrw
            grad[rw_start + m - 1] -= g_step
            grad[rw_start + m - 2] += g_step
            η[m] += ηm
        end
        idx += K
    end

    sc = p.fixed_scale
    sc_idx = 0
    if p.infer_kernel_scale
        idx += 1; sc_idx = idx
        lsc = qf[sc_idx]
        sc = exp(lsc)
        (!isfinite(sc) || sc <= 0.0) && return (logp = -Inf, grad = zeros(Float64, D))
        μs, σs = p.prior_log_scale
        zs = (lsc - μs) / σs
        lp += -0.5 * zs * zs - log(σs) + c_norm
        grad[sc_idx] += -zs / σs
    end
    sh = p.fixed_shape
    sh_idx = 0
    if p.infer_kernel_shape
        idx += 1; sh_idx = idx
        lsh = qf[sh_idx]
        sh = exp(lsh)
        (!isfinite(sh) || sh <= 0.0) && return (logp = -Inf, grad = zeros(Float64, D))
        μk, σk = p.prior_log_shape
        zk = (lsh - μk) / σk
        lp += -0.5 * zk * zk - log(σk) + c_norm
        grad[sh_idx] += -zk / σk
    end

    r = _sellke_ts_logβ_loglik_and_grad(p.outbreak, η, sc, sh, p.kernel, p.L_max, p.λ_ext)
    isfinite(r.loglik) || return (logp = -Inf, grad = zeros(Float64, D))
    lp += r.loglik

    g_η = r.grad_logβ
    @inbounds for j in 1:P
        acc = 0.0
        for m in 1:K
            acc += p.X[m, j] * g_η[m]
        end
        grad[j] += acc
    end
    if p.include_rw
        @inbounds for m in 1:K
            grad[rw_start + m - 1] += g_η[m]
        end
    end
    if p.infer_kernel_scale
        grad[sc_idx] += r.grad_log_scale
    end
    if p.infer_kernel_shape
        grad[sh_idx] += r.grad_log_shape
    end

    if !isfinite(lp) || !all(isfinite, grad)
        return (logp = -Inf, grad = zeros(Float64, D))
    end
    return (logp = lp, grad = grad)
end

"""
    SellkeHierarchicalTimeSeriesPosterior(outbreaks::AbstractVector{TimeSeriesOutbreak}; ...)

Non-centered hierarchical multi-outbreak Sellke time-series posterior pooling
group transmission potentials across `G` outbreaks:
`log β_g = μ_β + exp(η_τ) * z_g`, `z_g ~ Normal(0, 1)` (`g = 1..G`), with a
shared discrete lag kernel (`L_max >= 2` required when inferring kernel parameters).
"""
struct SellkeHierarchicalTimeSeriesPosterior <: AbstractSellkePosterior
    outbreaks::Vector{TimeSeriesOutbreak}
    kernel::Symbol
    L_max::Int
    fixed_scale::Float64
    fixed_shape::Float64
    infer_kernel_scale::Bool
    infer_kernel_shape::Bool
    λ_ext::Float64
    prior_μ_β::Tuple{Float64, Float64}
    prior_log_τ::Tuple{Float64, Float64}
    prior_log_scale::Tuple{Float64, Float64}
    prior_log_shape::Tuple{Float64, Float64}
    function SellkeHierarchicalTimeSeriesPosterior(
        outbreaks::AbstractVector{TimeSeriesOutbreak};
        kernel::Symbol = :gamma,
        L_max::Integer = 10,
        fixed_scale::Real = 2.0,
        fixed_shape::Real = 2.0,
        infer_kernel_scale::Bool = false,
        infer_kernel_shape::Bool = false,
        λ_ext::Real = 0.0,
        prior_μ_β::Tuple{Real, Real} = (log(1.5), 1.0),
        prior_log_τ::Tuple{Real, Real} = (log(0.4), 0.7),
        prior_log_scale::Tuple{Real, Real} = (log(2.0), 0.7),
        prior_log_shape::Tuple{Real, Real} = (log(2.0), 0.7),
    )
        obs_vec = collect(TimeSeriesOutbreak, outbreaks)
        !isempty(obs_vec) || throw(ArgumentError("Need at least 1 TimeSeriesOutbreak."))
        for (g, ob) in enumerate(obs_vec)
            sum(ob.y_obs) <= ob.S0 ||
                throw(ArgumentError("Outbreak $g has sum(y_obs) = $(sum(ob.y_obs)) > S0 = $(ob.S0)."))
        end
        kernel in (:single_lag, :gamma, :weibull) || throw(ArgumentError("Unsupported kernel=$kernel."))
        Lm = kernel === :single_lag ? 1 : Int(L_max)
        Lm >= 1 || throw(ArgumentError("L_max must be >= 1."))
        if Lm == 1 && (infer_kernel_scale || infer_kernel_shape)
            throw(ArgumentError("Cannot infer kernel parameters when L_max == 1 (normalized single-lag weight is identically 1)."))
        end
        fsc = Float64(fixed_scale); fsh = Float64(fixed_shape); lext = Float64(λ_ext)
        (isfinite(fsc) && fsc > 0.0 && isfinite(fsh) && fsh > 0.0 && isfinite(lext) && lext >= 0.0) ||
            throw(ArgumentError("fixed_scale, fixed_shape must be finite > 0 and λ_ext finite >= 0."))
        pmu = _checked_normal_prior(prior_μ_β, "prior_μ_β")
        ptau = _checked_normal_prior(prior_log_τ, "prior_log_τ")
        plsc = _checked_normal_prior(prior_log_scale, "prior_log_scale")
        plsh = _checked_normal_prior(prior_log_shape, "prior_log_shape")
        return new(obs_vec, kernel, Lm, fsc, fsh, infer_kernel_scale, infer_kernel_shape,
                   lext, pmu, ptau, plsc, plsh)
    end
end

function posterior_dim(p::SellkeHierarchicalTimeSeriesPosterior)::Int
    G = length(p.outbreaks)
    return 2 + G + (p.infer_kernel_scale ? 1 : 0) + (p.infer_kernel_shape ? 1 : 0)
end

function logdensity_and_gradient(p::SellkeHierarchicalTimeSeriesPosterior, q::AbstractVector{<:Real})
    D = posterior_dim(p)
    length(q) == D || throw(DimensionMismatch("Expected q of length $D, got $(length(q))."))
    qf = _materialize_vec(Float64, q)
    grad = zeros(Float64, D)
    any(!isfinite, qf) && return (logp = -Inf, grad = grad)

    G = length(p.outbreaks)
    μ_β = qf[1]
    η_τ = qf[2]
    τ = exp(η_τ)
    !isfinite(τ) && return (logp = -Inf, grad = zeros(Float64, D))

    lp = 0.0
    c_norm = -0.5 * log(2.0 * pi)
    m0, s0 = p.prior_μ_β
    z0 = (μ_β - m0) / s0
    lp += -0.5 * z0 * z0 - log(s0) + c_norm
    grad[1] += -z0 / s0

    mt, st = p.prior_log_τ
    zt = (η_τ - mt) / st
    lp += -0.5 * zt * zt - log(st) + c_norm
    grad[2] += -zt / st

    idx = 2 + G
    sc = p.fixed_scale
    sc_idx = 0
    if p.infer_kernel_scale
        idx += 1; sc_idx = idx
        lsc = qf[sc_idx]
        sc = exp(lsc)
        (!isfinite(sc) || sc <= 0.0) && return (logp = -Inf, grad = zeros(Float64, D))
        μs, σs = p.prior_log_scale
        zs = (lsc - μs) / σs
        lp += -0.5 * zs * zs - log(σs) + c_norm
        grad[sc_idx] += -zs / σs
    end
    sh = p.fixed_shape
    sh_idx = 0
    if p.infer_kernel_shape
        idx += 1; sh_idx = idx
        lsh = qf[sh_idx]
        sh = exp(lsh)
        (!isfinite(sh) || sh <= 0.0) && return (logp = -Inf, grad = zeros(Float64, D))
        μk, σk = p.prior_log_shape
        zk = (lsh - μk) / σk
        lp += -0.5 * zk * zk - log(σk) + c_norm
        grad[sh_idx] += -zk / σk
    end

    @inbounds for g in 1:G
        zg = qf[2 + g]
        lp += -0.5 * zg * zg + c_norm
        grad[2 + g] += -zg

        ηg = μ_β + τ * zg
        !isfinite(ηg) && return (logp = -Inf, grad = zeros(Float64, D))

        Kg = length(p.outbreaks[g].y_obs)
        rg = _sellke_ts_logβ_loglik_and_grad(p.outbreaks[g], fill(ηg, Kg), sc, sh,
                                             p.kernel, p.L_max, p.λ_ext)
        isfinite(rg.loglik) || return (logp = -Inf, grad = zeros(Float64, D))
        lp += rg.loglik
        g_ηg = sum(rg.grad_logβ)
        grad[1] += g_ηg
        grad[2] += (τ * zg) * g_ηg
        grad[2 + g] += τ * g_ηg
        if p.infer_kernel_scale
            grad[sc_idx] += rg.grad_log_scale
        end
        if p.infer_kernel_shape
            grad[sh_idx] += rg.grad_log_shape
        end
    end

    if !isfinite(lp) || !all(isfinite, grad)
        return (logp = -Inf, grad = zeros(Float64, D))
    end
    return (logp = lp, grad = grad)
end
