# ===========================================================================
# Option 2: Implicit-Differentiation Laplace Marginalization for Arbitrary-S0
# Partially Observed, Delayed, and Right-Truncated Stochastic Epidemics
# (Sellke.Experimental)
#
# Breaks the O(K S0^3) exact-HMM ceiling for moderate-to-large populations:
#   1. Stick-breaking unconstrained latent incidence u ∈ ℝ^{K_eff}:
#        p_m = σ(u_m),  C_m = S_{m-1} p_m,  S_m = S_{m-1}(1 - p_m)
#      strictly enforces 0 < C_m < S_{m-1} and ∑ C_m < S0 everywhere.
#      Any trailing latent transitions m > K_eff that cannot enter any
#      observation (e.g. due to reporting delay or zero completeness) are
#      analytically marginalized out (contributing 0 to loglik and gradient).
#   2. Globally C^∞ Binomial saddlepoint (KL) finite-population Sellke
#      transition in logit coordinates:
#        ℓ_trans,m(u_m) = -S_{m-1} D_KL(q_m || p_m)
#                         + (1/2) log(S_{m-1} q_m (1 - q_m) / (2π)),
#      where q_m = 1 - exp(-Δ_m). This transition:
#        - matches the exact Binomial mean S_{m-1} q_m and exact Binomial
#          variance S_{m-1} q_m (1 - q_m) at the mode p_m = q_m;
#        - integrates to 1 identically under the Gaussian Laplace approximation
#          for all S_{m-1} > 0 and q_m ∈ (0, 1) (zero fictitious information
#          on unobserved transitions and no small-shape Stirling collapse);
#        - uses no loggamma/digamma/trigamma branch cutoffs, eliminating large-S0
#          cancellation up to S0 = 10^10+ and ensuring C^∞ smoothness everywhere.
#   3. Imperfect reporting (Poisson or cancellation-free Negative Binomial),
#      multi-day reporting delay kernel d_0..d_{D_max}, and report-date
#      completeness F_m ∈ [0, 1] applied to the delayed case convolution:
#        μ_m = obs_bg + ρ * F_m * ∑_{r=0}^{min(m-1, D_max)} d_r C_{m-r}.
#   4. Inner trust-region damped Newton mode u*(θ) with exact forward-over-
#      reverse negative Hessian H(u, θ) = -∇²_{uu} J(u, θ) and exact
#      cross-Jacobian ∂(∇_u J)/∂θ_j via zero-dependency scalar duals.
#   5. Exact implicit-differentiation identity for the Laplace marginal
#      log-likelihood gradient:
#        ∂ log p̂_Lap / ∂θ_j = ∂J(u*, θ)/∂θ_j - (1/2) tr(H⁻¹ dH_j),
#      where v_j = H⁻¹ (∂∇_u J / ∂θ_j) and the total directional Hessian
#      derivative dH_j = d/dε H(u* + ε v_j, θ + ε e_j)|_{ε=0} is evaluated by
#      central differences along the joint direction (v_j, e_j) in 2P Hessian
#      evaluations (independent of S0).
#
# Caveats:
#   - Like all continuous Laplace approximations, exact discrete zero-mass
#     extinction events P(C_m = 0) = (1 - q_m)^{S_{m-1}} are approximated by a
#     continuous mode; for small-S0 near-extinction chains, prefer the exact
#     O(K S0^3) HMM (`sellke_hmm_loglik_and_grad`). Diagnostics (`min_shape_a`,
#     `min_shape_b`, `cond_est`, `grad_norm`, `step_norm`) are returned on
#     every evaluation.
# ===========================================================================

using LinearAlgebra: issuccess, opnorm
using SpecialFunctions: digamma, trigamma

# ---------------------------------------------------------------------------
# 1. Zero-Dependency Scalar First-Order Dual Number (for Exact H & ∂∇_u J/∂θ)
# ---------------------------------------------------------------------------

struct _LapDual <: Real
    val::Float64
    d::Float64
end

_LapDual(x::Real) = _LapDual(Float64(x), 0.0)
_LapDual(x::_LapDual) = x

@inline _ld_val(x::_LapDual) = x.val
@inline _ld_val(x::Real) = Float64(x)
@inline _ld_d(x::_LapDual) = x.d
@inline _ld_d(::Real) = 0.0

Base.promote_rule(::Type{_LapDual}, ::Type{Float64}) = _LapDual
Base.promote_rule(::Type{_LapDual}, ::Type{Int}) = _LapDual
Base.promote_rule(::Type{_LapDual}, ::Type{<:Real}) = _LapDual
Base.convert(::Type{_LapDual}, x::Real) = _LapDual(Float64(x), 0.0)
Base.convert(::Type{_LapDual}, x::_LapDual) = x
Base.zero(::Type{_LapDual}) = _LapDual(0.0, 0.0)
Base.one(::Type{_LapDual}) = _LapDual(1.0, 0.0)
Base.isfinite(x::_LapDual) = isfinite(x.val) && isfinite(x.d)

Base.:+(a::_LapDual, b::_LapDual) = _LapDual(a.val + b.val, a.d + b.d)
Base.:-(a::_LapDual, b::_LapDual) = _LapDual(a.val - b.val, a.d - b.d)
Base.:-(a::_LapDual) = _LapDual(-a.val, -a.d)
Base.:*(a::_LapDual, b::_LapDual) = _LapDual(a.val * b.val, a.d * b.val + a.val * b.d)
function Base.:/(a::_LapDual, b::_LapDual)
    # Overflow/underflow-safe quotient rule avoiding b.val^2
    v = a.val / b.val
    return _LapDual(v, (a.d - v * b.d) / b.val)
end

Base.:<(a::_LapDual, b::_LapDual) = a.val < b.val
Base.:<=(a::_LapDual, b::_LapDual) = a.val <= b.val
Base.:(==)(a::_LapDual, b::_LapDual) = a.val == b.val && a.d == b.d

function Base.exp(a::_LapDual)
    ev = exp(a.val)
    return _LapDual(ev, ev * a.d)
end
function Base.expm1(a::_LapDual)
    return _LapDual(expm1(a.val), exp(a.val) * a.d)
end
function Base.log(a::_LapDual)
    return _LapDual(log(a.val), a.d / a.val)
end
function Base.log1p(a::_LapDual)
    return _LapDual(log1p(a.val), a.d / (1.0 + a.val))
end
function _ld_loggamma(a::_LapDual)
    return _LapDual(loggamma(a.val), digamma(a.val) * a.d)
end
_ld_loggamma(a::Float64) = loggamma(a)

function _ld_digamma(a::_LapDual)
    return _LapDual(digamma(a.val), trigamma(a.val) * a.d)
end
_ld_digamma(a::Float64) = digamma(a)

@inline function _ld_sigmoid_logs(u::T) where {T <: Real}
    if _ld_val(u) >= 0.0
        em = exp(-u)
        p = one(T) / (one(T) + em)
        om = em * p
        sp = log1p(em)
        return (p = p, om = om, logp = -sp, log1mp = -u - sp)
    else
        ep = exp(u)
        om = one(T) / (one(T) + ep)
        p = ep * om
        sp = log1p(ep)
        return (p = p, om = om, logp = u - sp, log1mp = -sp)
    end
end

# Cancellation-free Negative Binomial log-pmf, ∂ℓ/∂μ, and ∂ℓ/∂log(κ),
# exact across all κ ∈ (0, ∞) including the Poisson limit κ -> 10^20+!
# Generic over T ∈ {Float64, _LapDual}.
function _stable_negbin_ll_and_grads(
    y_int::Int,
    μ::T,
    κ::T,
    need_dlogκ::Bool,
) where {T <: Real}
    ym = Float64(y_int)
    r = μ / κ
    rv = _ld_val(r)

    # -κ * log(1 + μ / κ) stably as κ -> ∞
    neg_k_log1pr = if rv < 1e-4
        -μ * (one(T) + r * (-0.5 + r * (1.0 / 3.0 + r * (-0.25 + 0.2 * r))))
    else
        -κ * log1p(r)
    end

    # log(Γ(y + κ) / (Γ(κ) * (κ + μ)^y)) = ∑_{j=0}^{y-1} log(1 + (j - μ)/(κ + μ))
    ratio_term = zero(T)
    if y_int > 0
        κ_plus_μ = κ + μ
        if y_int <= 64
            @inbounds for j in 0:(y_int - 1)
                ratio_term = ratio_term + log1p((Float64(j) - μ) / κ_plus_μ)
            end
        elseif _ld_val(κ) > 1e6 * ym
            # Asymptotic expansion of ∑_{j=0}^{y-1} log(1 + (j - μ)/(κ + μ)) for huge κ >> y
            # Sums of powers ∑_{j=0}^{y-1} j^p for p=1,2,3
            s1 = 0.5 * ym * (ym - 1.0)
            s2 = (ym - 1.0) * ym * (2.0 * ym - 1.0) / 6.0
            s3 = s1 * s1
            m1 = s1 - ym * μ
            m2 = s2 - 2.0 * s1 * μ + ym * μ * μ
            m3 = s3 - 3.0 * s2 * μ + 3.0 * s1 * μ * μ - ym * μ * μ * μ
            inv_km = one(T) / κ_plus_μ
            ratio_term = inv_km * (m1 + inv_km * (-0.5 * m2 + inv_km * (m3 / 3.0)))
        else
            ratio_term = _ld_loggamma(ym + κ) - _ld_loggamma(κ) - ym * log(κ_plus_μ)
        end
    end

    ll = (y_int > 0 ? ym * log(μ) : zero(T)) - loggamma(ym + 1.0) + neg_k_log1pr + ratio_term
    g_μ = (y_int > 0 ? ym / μ : zero(T)) - (ym + κ) / (κ + μ)

    g_logκ = zero(T)
    if need_dlogκ
        # κ * ∂ℓ/∂κ = [κ μ / (κ + μ) - κ log(1 + μ/κ)] + [y μ / (κ + μ) - ∑_{j=0}^{y-1} j/(κ + j)]
        term1 = if rv < 1e-4
            # μ * [1/(1+r) - log(1+r)/r] = μ * (-r/2 + 2r^2/3 - 3r^3/4 + 4r^4/5 - 5r^5/6)
            μ * r * (-0.5 + r * (2.0 / 3.0 + r * (-0.75 + r * (0.8 - (5.0 / 6.0) * r))))
        else
            κ * μ / (κ + μ) + neg_k_log1pr
        end
        term2 = zero(T)
        if y_int > 0
            if y_int <= 64
                sum_j = zero(T)
                @inbounds for j in 1:(y_int - 1)
                    fj = Float64(j)
                    sum_j = sum_j + fj / (κ + fj)
                end
                term2 = ym * μ / (κ + μ) - sum_j
            elseif _ld_val(κ) > 1e6 * ym
                s1 = 0.5 * ym * (ym - 1.0)
                s2 = (ym - 1.0) * ym * (2.0 * ym - 1.0) / 6.0
                s3 = s1 * s1
                inv_k = one(T) / κ
                sum_j = inv_k * (s1 + inv_k * (-s2 + inv_k * s3))
                term2 = ym * μ / (κ + μ) - sum_j
            else
                # Standard form has no cancellation when κ <= 1e6 * y
                term2 = κ * (_ld_digamma(ym + κ) - _ld_digamma(κ)) - ym * κ / (κ + μ)
            end
        end
        g_logκ = term1 + term2
    end
    return (ll = ll, g_μ = g_μ, g_logκ = g_logκ)
end

# Generic discrete lag kernel supporting Float64 and _LapDual for exact ∂∇_u J / ∂(log_scale, log_shape)
function _lap_gen_kernel(kernel::Symbol, L_max::Int, dt::Float64, scale::T, shape::T) where {T <: Real}
    if kernel === :single_lag || L_max == 1
        return (w = T[one(T)], dlog_scale = T[zero(T)], dlog_shape = T[zero(T)])
    elseif kernel === :gamma
        log_u = Vector{T}(undef, L_max)
        dlog_sc = Vector{T}(undef, L_max)
        dlog_sh = Vector{T}(undef, L_max)
        inv_sc = one(T) / scale
        @inbounds for l in 1:L_max
            a = (Float64(l) - 0.5) * dt
            la = log(a)
            log_u[l] = (shape - one(T)) * la - a * inv_sc
            dlog_sc[l] = a * inv_sc
            dlog_sh[l] = shape * la
        end
        m = _ld_val(log_u[1])
        @inbounds for l in 2:L_max
            vl = _ld_val(log_u[l])
            vl > m && (m = vl)
        end
        s = zero(T)
        @inbounds for l in 1:L_max
            s = s + exp(log_u[l] - m)
        end
        logZ = m + log(s)
        w = Vector{T}(undef, L_max)
        @inbounds for l in 1:L_max
            w[l] = exp(log_u[l] - logZ)
        end
        return (w = w, dlog_scale = dlog_sc, dlog_shape = dlog_sh)
    elseif kernel === :weibull
        log_u = Vector{T}(undef, L_max)
        dlog_sc = Vector{T}(undef, L_max)
        dlog_sh = Vector{T}(undef, L_max)
        inv_sc = one(T) / scale
        @inbounds for l in 1:L_max
            t0 = Float64(l - 1) * dt
            t1 = Float64(l) * dt
            r1 = t1 * inv_sc
            lr1 = log(r1)
            h1 = exp(shape * lr1)
            dh1_sc = -shape * h1
            dh1_sh = shape * h1 * lr1
            if l == 1
                h0 = zero(T); dh0_sc = zero(T); dh0_sh = zero(T)
            else
                r0 = t0 * inv_sc
                lr0 = log(r0)
                h0 = exp(shape * lr0)
                dh0_sc = -shape * h0
                dh0_sh = shape * h0 * lr0
            end
            dh = h1 - h0
            if _ld_val(dh) <= 0.0
                return (w = fill(T(NaN), L_max), dlog_scale = fill(T(NaN), L_max), dlog_shape = fill(T(NaN), L_max))
            end
            emdh = exp(-dh)
            omdh = -expm1(-dh)
            log_u[l] = -h0 + log(omdh)
            fac = emdh / omdh
            dlog_sc[l] = -dh0_sc + fac * (dh1_sc - dh0_sc)
            dlog_sh[l] = -dh0_sh + fac * (dh1_sh - dh0_sh)
        end
        m = _ld_val(log_u[1])
        @inbounds for l in 2:L_max
            vl = _ld_val(log_u[l])
            vl > m && (m = vl)
        end
        s = zero(T)
        @inbounds for l in 1:L_max
            s = s + exp(log_u[l] - m)
        end
        logZ = m + log(s)
        w = Vector{T}(undef, L_max)
        @inbounds for l in 1:L_max
            w[l] = exp(log_u[l] - logZ)
        end
        return (w = w, dlog_scale = dlog_sc, dlog_shape = dlog_sh)
    else
        throw(ArgumentError("Unsupported kernel=$kernel."))
    end
end

# Effective horizon K_eff: largest latent index m whose incidence C_m enters at least
# one observation μ_t (t ∈ m..K) with positive weight comp[t] * dw[t - m + 1].
# Trailing latent transitions m > K_eff integrate out analytically to 1.0 (0 in log-space).
function _lap_effective_horizon(K::Int, dw::Vector{Float64}, comp::Vector{Float64})::Int
    D_len = length(dw)
    K_eff = 0
    @inbounds for m in 1:K
        obs_w = 0.0
        t_max = min(K, m + D_len - 1)
        for t in m:t_max
            obs_w += comp[t] * dw[t - m + 1]
        end
        if obs_w > 0.0
            K_eff = m
        end
    end
    return K_eff
end

# ---------------------------------------------------------------------------
# 2. SellkeLaplaceMarginalPosterior Struct & Constructor
# ---------------------------------------------------------------------------

"""
    SellkeLaplaceMarginalPosterior(obs::TimeSeriesOutbreak;
                                   obs_model = :poisson,
                                   kernel = :gamma, L_max = 8,
                                   fixed_scale = 2.0, fixed_shape = 2.5,
                                   infer_kernel_scale = false,
                                   infer_kernel_shape = false,
                                   fixed_rho = 0.5, infer_rho = true,
                                   fixed_disp = 10.0, infer_disp = false,
                                   delay_weights = [1.0],
                                   completeness = nothing,
                                   λ_ext = 0.0, obs_bg = 0.05,
                                   prior_log_β = (log(1.8), 1.0),
                                   prior_logit_rho = (0.0, 1.5),
                                   prior_log_scale = (log(2.0), 0.7),
                                   prior_log_shape = (log(2.5), 0.7),
                                   prior_log_disp = (log(10.0), 1.0),
                                   newton_tol = 1e-10, newton_max_iters = 60)

Moderate-to-large-population (`S0` up to `10^10+`) partially observed and
delayed Sellke stochastic epidemic posterior using inner Laplace marginalization
over latent true incidence trajectories `C_{1:K_eff}` with a globally `C^∞`
Binomial saddlepoint (KL) finite-population transition, analytical elimination
of unobserved trailing latent steps, and the exact implicit-differentiation
identity `∂J/∂θ_j - (1/2) tr(H⁻¹ dH_j)` (with exact `_LapDual` Hessian `H` and
cross-Jacobian `∂∇_u J/∂θ_j` and central-difference directional Hessian
derivative `dH_j`).

Observation model (report-date completeness):
`μ_m = obs_bg + ρ * completeness[m] * ∑_{r=0}^{min(m-1, D_max)} delay_weights[r+1] * C_{m-r}`,
where `completeness[m] ∈ [0, 1]` multiplies the delayed case convolution at
report date `m` (background `obs_bg` is unscaled). Note that for small-`S0`
near-extinction chains where discrete zero-count mass dominates, prefer the
exact `O(K S0^3)` HMM (`sellke_hmm_loglik_and_grad`).

Unconstrained parameter vector layout `q` (Float64 evaluation; first-order
ForwardDiff/ChainRulesCore supported via `sellke_posterior_logdensity`):
1. `q[1]`: `log β`,
2. Optional `logit ρ` if `infer_rho = true`,
3. Optional `log(kernel_scale)` if `infer_kernel_scale = true`,
4. Optional `log(kernel_shape)` if `infer_kernel_shape = true`,
5. Optional `log(obs_disp)` if `obs_model === :negbin && infer_disp = true`.
"""
struct SellkeLaplaceMarginalPosterior <: AbstractSellkePosterior
    outbreak::TimeSeriesOutbreak
    obs_model::Symbol
    kernel::Symbol
    L_max::Int
    fixed_scale::Float64
    fixed_shape::Float64
    infer_kernel_scale::Bool
    infer_kernel_shape::Bool
    fixed_rho::Float64
    infer_rho::Bool
    fixed_disp::Float64
    infer_disp::Bool
    delay_weights::Vector{Float64}
    completeness::Vector{Float64}
    K_eff::Int
    λ_ext::Float64
    obs_bg::Float64
    prior_log_β::Tuple{Float64, Float64}
    prior_logit_rho::Tuple{Float64, Float64}
    prior_log_scale::Tuple{Float64, Float64}
    prior_log_shape::Tuple{Float64, Float64}
    prior_log_disp::Tuple{Float64, Float64}
    newton_tol::Float64
    newton_max_iters::Int
    function SellkeLaplaceMarginalPosterior(
        obs::TimeSeriesOutbreak;
        obs_model::Symbol = :poisson,
        kernel::Symbol = :gamma,
        L_max::Integer = 8,
        fixed_scale::Real = 2.0,
        fixed_shape::Real = 2.5,
        infer_kernel_scale::Bool = false,
        infer_kernel_shape::Bool = false,
        fixed_rho::Real = 0.5,
        infer_rho::Bool = true,
        fixed_disp::Real = 10.0,
        infer_disp::Bool = false,
        delay_weights::AbstractVector{<:Real} = Float64[1.0],
        completeness::Union{Nothing, AbstractVector{<:Real}} = nothing,
        λ_ext::Real = 0.0,
        obs_bg::Real = 0.05,
        prior_log_β::Tuple{Real, Real} = (log(1.8), 1.0),
        prior_logit_rho::Tuple{Real, Real} = (0.0, 1.5),
        prior_log_scale::Tuple{Real, Real} = (log(2.0), 0.7),
        prior_log_shape::Tuple{Real, Real} = (log(2.5), 0.7),
        prior_log_disp::Tuple{Real, Real} = (log(10.0), 1.0),
        newton_tol::Real = 1e-10,
        newton_max_iters::Integer = 60,
    )
        obs_model in (:poisson, :negbin) ||
            throw(ArgumentError("obs_model must be :poisson or :negbin."))
        kernel in (:single_lag, :gamma, :weibull) ||
            throw(ArgumentError("kernel must be :single_lag, :gamma, or :weibull."))
        Lm = kernel === :single_lag ? 1 : Int(L_max)
        Lm >= 1 || throw(ArgumentError("L_max must be >= 1."))
        if Lm == 1 && (infer_kernel_scale || infer_kernel_shape)
            throw(ArgumentError("Cannot infer kernel parameters when L_max == 1."))
        end
        if obs_model !== :negbin && infer_disp
            throw(ArgumentError("infer_disp = true requires obs_model = :negbin."))
        end
        # Defensive copy of outbreak data to uphold immutable-data contract
        obs_copy = TimeSeriesOutbreak(obs.S0, obs.I0, copy(obs.y_obs); dt = obs.dt)
        K = length(obs_copy.y_obs)
        dw = _materialize_vec(Float64, delay_weights)
        (!isempty(dw) && all(x -> isfinite(x) && x >= 0.0, dw)) ||
            throw(ArgumentError("delay_weights must be non-empty, finite, and nonnegative."))
        dw_max = maximum(dw)
        dw_max > 0.0 || throw(ArgumentError("delay_weights must have positive sum."))
        dw ./= dw_max
        dw_sum = sum(dw)
        (isfinite(dw_sum) && dw_sum > 0.0) ||
            throw(ArgumentError("delay_weights normalization failed."))
        dw ./= dw_sum

        comp = if isnothing(completeness)
            ones(Float64, K)
        else
            cv = _materialize_vec(Float64, completeness)
            length(cv) == K || throw(DimensionMismatch("completeness must have length K=$K."))
            all(x -> isfinite(x) && 0.0 <= x <= 1.0, cv) ||
                throw(ArgumentError("completeness entries must lie in [0, 1]."))
            cv
        end
        fsc = Float64(fixed_scale); fsh = Float64(fixed_shape)
        frho = Float64(fixed_rho); fdisp = Float64(fixed_disp)
        lext = Float64(λ_ext); obg = Float64(obs_bg); ntol = Float64(newton_tol)
        (isfinite(fsc) && fsc > 0.0 && isfinite(fsh) && fsh > 0.0 &&
         isfinite(frho) && 0.0 < frho <= 1.0 && isfinite(fdisp) && fdisp > 0.0 &&
         isfinite(lext) && lext >= 0.0 && isfinite(obg) && obg > 0.0 &&
         isfinite(ntol) && ntol > 0.0 && newton_max_iters >= 5) ||
            throw(ArgumentError("Invalid scalar hyperparameters in SellkeLaplaceMarginalPosterior."))
        K_eff = _lap_effective_horizon(K, dw, comp)
        return new(
            obs_copy, obs_model, kernel, Lm, fsc, fsh, infer_kernel_scale, infer_kernel_shape,
            frho, infer_rho, fdisp, infer_disp, dw, comp, K_eff, lext, obg,
            _checked_normal_prior(prior_log_β, "prior_log_β"),
            _checked_normal_prior(prior_logit_rho, "prior_logit_rho"),
            _checked_normal_prior(prior_log_scale, "prior_log_scale"),
            _checked_normal_prior(prior_log_shape, "prior_log_shape"),
            _checked_normal_prior(prior_log_disp, "prior_log_disp"),
            ntol, Int(newton_max_iters),
        )
    end
end

function posterior_dim(p::SellkeLaplaceMarginalPosterior)::Int
    return 1 + (p.infer_rho ? 1 : 0) + (p.infer_kernel_scale ? 1 : 0) +
           (p.infer_kernel_shape ? 1 : 0) + (p.infer_disp ? 1 : 0)
end

# ---------------------------------------------------------------------------
# 3. Exact Analytical Joint Log-Density J(u, θ) & Gradients (Generic over T)
# ---------------------------------------------------------------------------

function _lap_unpack_params(p::SellkeLaplaceMarginalPosterior, q::AbstractVector{T}) where {T <: Real}
    idx = 1
    η_β = q[1]
    β = exp(η_β)

    ρ = T(p.fixed_rho)
    ρ_idx = 0
    if p.infer_rho
        idx += 1; ρ_idx = idx
        ρ = _ld_sigmoid_logs(q[ρ_idx]).p
    end

    sc = T(p.fixed_scale)
    sc_idx = 0
    if p.infer_kernel_scale
        idx += 1; sc_idx = idx
        sc = exp(q[sc_idx])
    end

    sh = T(p.fixed_shape)
    sh_idx = 0
    if p.infer_kernel_shape
        idx += 1; sh_idx = idx
        sh = exp(q[sh_idx])
    end

    disp = T(p.fixed_disp)
    disp_idx = 0
    if p.infer_disp
        idx += 1; disp_idx = idx
        disp = exp(q[disp_idx])
    end

    return (β = β, ρ = ρ, ρ_idx = ρ_idx, sc = sc, sc_idx = sc_idx,
            sh = sh, sh_idx = sh_idx, disp = disp, disp_idx = disp_idx)
end

# Computes J(u, θ), ∇_u J(u, θ), and (when need_q_grad=true) ∇_q J(u, θ)
# over active latent steps 1:K_eff generically over T ∈ {Float64, _LapDual}
# in exact O(K (L_max + D_max)) time!
function _lap_joint_val_and_grads(
    p::SellkeLaplaceMarginalPosterior,
    u::AbstractVector{T},
    q::AbstractVector{T};
    need_q_grad::Bool = false,
) where {T <: Real}
    obs = p.outbreak
    ys = obs.y_obs
    K = length(ys)
    K_eff = p.K_eff
    length(u) == K_eff || throw(DimensionMismatch("Expected u of length K_eff=$K_eff, got $(length(u))."))
    length(p.completeness) == K || throw(DimensionMismatch("Inconsistent completeness length."))

    S0 = Float64(obs.S0)
    I0 = Float64(obs.I0)
    N = S0 + I0 # Float64 addition avoids Int overflow
    inv_N = 1.0 / N
    dt = obs.dt
    lext_dt = p.λ_ext * dt
    Lm = p.L_max
    dw = p.delay_weights
    D_len = length(dw)
    comp = p.completeness
    obg = p.obs_bg

    par = _lap_unpack_params(p, q)
    β = par.β; ρ = par.ρ; sc = par.sc; sh = par.sh; disp = par.disp
    if !isfinite(β) || !isfinite(sc) || !isfinite(sh) || !isfinite(disp) ||
       _ld_val(sc) <= 0.0 || _ld_val(sh) <= 0.0 || _ld_val(disp) <= 0.0
        return (ok = false, J = T(-Inf), g_u = fill(zero(T), K_eff), g_q = fill(zero(T), length(q)),
                C = fill(zero(T), K_eff), min_a = 0.0, min_b = 0.0)
    end
    kw = _lap_gen_kernel(p.kernel, Lm, dt, sc, sh)
    w_k = kw.w
    if any(!isfinite, w_k)
        return (ok = false, J = T(-Inf), g_u = fill(zero(T), K_eff), g_q = fill(zero(T), length(q)),
                C = fill(zero(T), K_eff), min_a = 0.0, min_b = 0.0)
    end

    # Forward pass over active latent steps m = 1..K_eff
    p_vec = Vector{T}(undef, K_eff)
    om_vec = Vector{T}(undef, K_eff)
    S_prev = Vector{T}(undef, K_eff)
    C_vec = Vector{T}(undef, K_eff)
    pres_vec = Vector{T}(undef, K_eff)
    d_S_trans = Vector{T}(undef, K_eff)
    d_Δ_trans = Vector{T}(undef, K_eff)
    d_u_trans = Vector{T}(undef, K_eff)

    J = zero(T)
    S_cur = T(S0)
    min_a = Inf
    min_b = Inf
    log_2pi = log(2.0 * pi)

    @inbounds for m in 1:K_eff
        S_prev[m] = S_cur
        sl = _ld_sigmoid_logs(u[m])
        pm = sl.p; omm = sl.om
        p_vec[m] = pm; om_vec[m] = omm

        pres = zero(T)
        l_lim = min(m, Lm)
        for l in 1:l_lim
            I_prev = (m - l == 0) ? T(I0) : C_vec[m - l]
            pres = pres + w_k[l] * I_prev
        end
        pres_vec[m] = pres
        Δm = lext_dt + (β * inv_N) * pres
        if !isfinite(Δm) || _ld_val(Δm) <= 0.0
            return (ok = false, J = T(-Inf), g_u = fill(zero(T), K_eff), g_q = fill(zero(T), length(q)),
                    C = C_vec, min_a = 0.0, min_b = 0.0)
        end
        eΔ = exp(-Δm)
        qm = -expm1(-Δm)
        am_val = _ld_val(S_cur) * _ld_val(qm)
        bm_val = _ld_val(S_cur) * _ld_val(eΔ)
        if _ld_val(qm) <= 1e-300 || _ld_val(eΔ) <= 1e-300 || _ld_val(S_cur) <= 1e-300 ||
           am_val <= 1e-300 || bm_val <= 1e-300
            return (ok = false, J = T(-Inf), g_u = fill(zero(T), K_eff), g_q = fill(zero(T), length(q)),
                    C = C_vec, min_a = am_val, min_b = bm_val)
        end
        am_val < min_a && (min_a = am_val)
        bm_val < min_b && (min_b = bm_val)

        # Globally C^∞ Binomial saddlepoint (KL) transition density in logit coordinates:
        #   ℓ_trans,m = -S_{m-1} D_KL(q_m || p_m) + (1/2) log(S_{m-1} q_m (1 - q_m) / (2π))
        logq = log(qm)
        log1mq = -Δm
        dkl_p = qm * (sl.logp - logq) + eΔ * (sl.log1mp - log1mq)
        J = J + S_cur * dkl_p + 0.5 * (log(S_cur) + logq + log1mq - log_2pi)

        # Complement-safe score avoiding cancellation when both q_m and p_m approach 1
        d_u_trans[m] = _ld_val(qm) > 0.5 ? S_cur * (omm - eΔ) : S_cur * (qm - pm)
        d_S_trans[m] = dkl_p + 0.5 / S_cur
        d_Δ_trans[m] = S_cur * eΔ * (u[m] - (logq - log1mq)) + 0.5 * (eΔ / qm - one(T))

        C_vec[m] = S_cur * pm
        S_cur = S_cur * omm
    end

    # Observation pass over all m = 1..K (with C_j = 0 for j > K_eff since their delay weight is 0)
    g_C = zeros(T, K_eff)
    g_ρ_raw = zero(T)
    g_log_disp = zero(T)
    @inbounds for m in 1:K
        ym_int = ys[m]
        ym = Float64(ym_int)
        conv = zero(T)
        r_lim = min(m - 1, D_len - 1)
        if comp[m] > 0.0
            for r in 0:r_lim
                j = m - r
                if j <= K_eff && dw[r + 1] > 0.0
                    conv = conv + dw[r + 1] * C_vec[j]
                end
            end
        end
        μm = obg + ρ * comp[m] * conv
        if !isfinite(μm) || _ld_val(μm) <= 0.0
            return (ok = false, J = T(-Inf), g_u = fill(zero(T), K_eff), g_q = fill(zero(T), length(q)),
                    C = C_vec, min_a = min_a, min_b = min_b)
        end
        g_μ = zero(T)
        if p.obs_model === :poisson
            J = J + (ym_int > 0 ? ym * log(μm) : zero(T)) - μm - loggamma(ym + 1.0)
            g_μ = (ym_int > 0 ? ym / μm : zero(T)) - one(T)
        else
            nb = _stable_negbin_ll_and_grads(ym_int, μm, disp, need_q_grad && p.infer_disp)
            J = J + nb.ll
            g_μ = nb.g_μ
            if need_q_grad && p.infer_disp
                g_log_disp = g_log_disp + nb.g_logκ
            end
        end
        if comp[m] > 0.0
            if need_q_grad && p.infer_rho
                g_ρ_raw = g_ρ_raw + g_μ * comp[m] * conv
            end
            coef_c = g_μ * ρ * comp[m]
            for r in 0:r_lim
                j = m - r
                if j <= K_eff && dw[r + 1] > 0.0
                    g_C[j] = g_C[j] + coef_c * dw[r + 1]
                end
            end
        end
    end

    # Exact reverse-mode sweep through S_m, C_m, Δ_m, u_m for m = K_eff:-1:1
    g_u = Vector{T}(undef, K_eff)
    g_S_next = zero(T)
    g_logβ = zero(T)
    bar_w = need_q_grad ? zeros(T, Lm) : T[]

    @inbounds for m in K_eff:-1:1
        Sm1 = S_prev[m]
        pm = p_vec[m]
        omm = om_vec[m]
        gΔ = d_Δ_trans[m]

        if need_q_grad
            g_logβ = g_logβ + gΔ * (β * inv_N * pres_vec[m])
        end

        coef_Δ = gΔ * (β * inv_N)
        l_lim = min(m, Lm)
        for l in 1:l_lim
            if m - l >= 1
                g_C[m - l] = g_C[m - l] + coef_Δ * w_k[l]
            end
            if need_q_grad && Lm > 1
                I_prev = (m - l == 0) ? T(I0) : C_vec[m - l]
                bar_w[l] = bar_w[l] + coef_Δ * I_prev
            end
        end

        g_u[m] = d_u_trans[m] + (g_C[m] - g_S_next) * (Sm1 * pm * omm)
        g_S_next = d_S_trans[m] + g_C[m] * pm + g_S_next * omm
    end

    g_q = zeros(T, length(q))
    if need_q_grad
        g_q[1] = g_logβ
        if p.infer_rho
            g_q[par.ρ_idx] = g_ρ_raw * ρ * (one(T) - ρ)
        end
        if Lm > 1 && (p.infer_kernel_scale || p.infer_kernel_shape)
            dot_bw = zero(T)
            @inbounds for l in 1:Lm
                dot_bw = dot_bw + w_k[l] * bar_w[l]
            end
            g_lsc = zero(T); g_lsh = zero(T)
            @inbounds for l in 1:Lm
                bu = w_k[l] * (bar_w[l] - dot_bw)
                g_lsc = g_lsc + bu * kw.dlog_scale[l]
                g_lsh = g_lsh + bu * kw.dlog_shape[l]
            end
            if p.infer_kernel_scale
                g_q[par.sc_idx] = g_lsc
            end
            if p.infer_kernel_shape
                g_q[par.sh_idx] = g_lsh
            end
        end
        if p.infer_disp
            g_q[par.disp_idx] = g_log_disp
        end
    end

    ok = isfinite(J) && all(isfinite, g_u) && (!need_q_grad || all(isfinite, g_q))
    return (ok = ok, J = J, g_u = g_u, g_q = g_q, C = C_vec, min_a = min_a, min_b = min_b)
end

# Exact negative Hessian H(u, q) = -∇²_{uu} J(u, q) via forward-over-reverse _LapDual
function _lap_exact_neg_hessian(
    p::SellkeLaplaceMarginalPosterior,
    u::Vector{Float64},
    q::Vector{Float64};
    symmetrize::Bool = true,
)
    K_eff = length(u)
    H = Matrix{Float64}(undef, K_eff, K_eff)
    q_d = _LapDual[_LapDual(x, 0.0) for x in q]
    u_d = _LapDual[_LapDual(x, 0.0) for x in u]
    @inbounds for j in 1:K_eff
        u_d[j] = _LapDual(u[j], 1.0)
        res = _lap_joint_val_and_grads(p, u_d, q_d; need_q_grad = false)
        u_d[j] = _LapDual(u[j], 0.0)
        res.ok || return (ok = false, H = H)
        for i in 1:K_eff
            H[i, j] = -res.g_u[i].d
        end
    end
    if symmetrize
        @inbounds for j in 1:K_eff, i in (j + 1):K_eff
            s = 0.5 * (H[i, j] + H[j, i])
            H[i, j] = s; H[j, i] = s
        end
    end
    return (ok = all(isfinite, H), H = H)
end

# Exact cross-Jacobian column ∂(∇_u J) / ∂q_j via a single forward-over-reverse _LapDual pass
function _lap_cross_grad_u_q(
    p::SellkeLaplaceMarginalPosterior,
    u::Vector{Float64},
    q::Vector{Float64},
    j::Int,
)
    u_d = _LapDual[_LapDual(x, 0.0) for x in u]
    q_d = _LapDual[_LapDual(x, 0.0) for x in q]
    q_d[j] = _LapDual(q[j], 1.0)
    res = _lap_joint_val_and_grads(p, u_d, q_d; need_q_grad = false)
    K_eff = length(u)
    col = Vector{Float64}(undef, K_eff)
    res.ok || return (ok = false, col = col)
    @inbounds for i in 1:K_eff
        col[i] = res.g_u[i].d
    end
    return (ok = all(isfinite, col), col = col)
end

# Deterministic mean-field Sellke warm initialization for inner Newton mode u*(q)
# Uses exact logit(1 - exp(-Δ)) = log(-expm1(-Δ)) + Δ without premature [1e-6, 1-1e-6] clamping
function _lap_init_u(p::SellkeLaplaceMarginalPosterior, q::Vector{Float64})::Vector{Float64}
    obs = p.outbreak
    K_eff = p.K_eff
    S0 = Float64(obs.S0); I0 = Float64(obs.I0); N = S0 + I0
    par = _lap_unpack_params(p, q)
    kw = _lap_gen_kernel(p.kernel, p.L_max, obs.dt, par.sc, par.sh).w
    u0 = Vector{Float64}(undef, K_eff)
    C_cur = zeros(Float64, K_eff)
    S_cur = S0
    @inbounds for m in 1:K_eff
        pres = 0.0
        for l in 1:min(m, p.L_max)
            pres += kw[l] * ((m - l == 0) ? I0 : C_cur[m - l])
        end
        Δm = max(1e-300, p.λ_ext * obs.dt + (par.β / N) * pres)
        logit_q = isfinite(Δm) ? clamp(log(-expm1(-Δm)) + Δm, -650.0, 650.0) : 650.0
        if p.completeness[m] > 0.0 && obs.y_obs[m] > 0
            y_p = clamp(Float64(obs.y_obs[m]) / max(1.0, par.ρ * p.completeness[m] * S_cur), 1e-12, 1.0 - 1e-12)
            logit_y = log(y_p / (1.0 - y_p))
            u0[m] = 0.65 * logit_q + 0.35 * logit_y
        else
            u0[m] = logit_q
        end
        sl = _ld_sigmoid_logs(u0[m])
        C_cur[m] = S_cur * sl.p
        S_cur *= sl.om
    end
    return u0
end

# Trust-region damped Newton inner solver finding u*(q) = argmax_u J(u, q).
# Requires unshifted PD Hessian AND small scaled Newton displacement ||H⁻¹ g_u||_∞ <= tol * u_scale
# (never declaring convergence from a flat-direction decrement alone).
function _lap_solve_inner_mode(p::SellkeLaplaceMarginalPosterior, q::Vector{Float64})
    K_eff = p.K_eff
    u = _lap_init_u(p, q)
    cur = _lap_joint_val_and_grads(p, u, q; need_q_grad = false)
    fail_ret(iters, gnorm, snorm) = (
        ok = false, u = u, J = -Inf, H = zeros(K_eff, K_eff), F_chol = nothing,
        C = cur.C, iterations = iters, grad_norm = gnorm, step_norm = snorm,
        min_a = cur.min_a, min_b = cur.min_b,
    )
    cur.ok || return fail_ret(0, Inf, Inf)

    converged = false
    tol = p.newton_tol
    iters = 0
    last_step_inf = Inf
    max_trust_step = 20.0

    for it in 1:p.newton_max_iters
        iters = it
        h_res = _lap_exact_neg_hessian(p, u, q)
        h_res.ok || return fail_ret(iters, maximum(abs, cur.g_u), last_step_inf)
        H = h_res.H

        F = cholesky(Symmetric(H); check = false)
        unshifted_pd = issuccess(F)
        if !unshifted_pd
            shift = max(1e-6, 1e-4 * max(1.0, maximum(abs, diag(H))))
            H_reg = copy(H)
            for _ in 1:20
                @inbounds for i in 1:K_eff
                    H_reg[i, i] = H[i, i] + shift
                end
                F = cholesky(Symmetric(H_reg); check = false)
                issuccess(F) && break
                shift *= 10.0
            end
            issuccess(F) || return fail_ret(iters, maximum(abs, cur.g_u), last_step_inf)
        end

        step_dir = F \ cur.g_u
        if !all(isfinite, step_dir)
            return fail_ret(iters, maximum(abs, cur.g_u), Inf)
        end
        step_inf = maximum(abs, step_dir)
        last_step_inf = step_inf
        u_scale = max(1.0, maximum(abs, u))

        # Strict displacement convergence in the unshifted PD basin
        if unshifted_pd && step_inf <= tol * u_scale
            # One pure Newton polish step if it reduces ||g_u||_∞ without degrading J
            u_pol = u .+ step_dir
            cand = _lap_joint_val_and_grads(p, u_pol, q; need_q_grad = false)
            if cand.ok && maximum(abs, cand.g_u) < maximum(abs, cur.g_u) &&
               cand.J >= cur.J - 1e-11 * max(1.0, abs(cur.J))
                u .= u_pol
                cur = cand
            end
            converged = true
            break
        end

        # Trust-region cap to prevent huge single-step logit jumps
        if step_inf > max_trust_step
            step_dir .*= (max_trust_step / step_inf)
        end
        slope = dot(cur.g_u, step_dir)
        if !isfinite(slope) || slope <= 0.0
            gn = norm(cur.g_u)
            gn > 0.0 || break
            step_dir = cur.g_u .* (min(1.0, max_trust_step) / gn)
            slope = dot(cur.g_u, step_dir)
        end

        α = 1.0
        accepted = false
        u_new = similar(u)
        next_res = cur
        g_norm_cur = maximum(abs, cur.g_u)
        J_scale = max(1.0, abs(cur.J))
        for _ in 1:35
            @. u_new = u + α * step_dir
            cand = _lap_joint_val_and_grads(p, u_new, q; need_q_grad = false)
            if cand.ok && (
                cand.J >= cur.J + 1e-4 * α * slope ||
                (α == 1.0 && unshifted_pd && maximum(abs, cand.g_u) <= 0.5 * g_norm_cur &&
                 cand.J >= cur.J - 1e-11 * J_scale)
            )
                next_res = cand
                accepted = true
                break
            end
            α *= 0.5
        end
        if !accepted
            # Accept only if we are already in the unshifted PD basin with small displacement
            if unshifted_pd && step_inf <= 100.0 * tol * u_scale
                converged = true
            end
            break
        end
        u .= u_new
        cur = next_res
    end

    # Final verification at the actual final iterate (catches convergence on last iter & verifies polish!)
    h_fin = _lap_exact_neg_hessian(p, u, q)
    h_fin.ok || return fail_ret(iters, maximum(abs, cur.g_u), last_step_inf)
    F_fin = cholesky(Symmetric(h_fin.H); check = false)
    issuccess(F_fin) || return fail_ret(iters, maximum(abs, cur.g_u), last_step_inf)

    fin_step = F_fin \ cur.g_u
    fin_step_inf = all(isfinite, fin_step) ? maximum(abs, fin_step) : Inf
    u_scale = max(1.0, maximum(abs, u))
    if !converged && fin_step_inf <= tol * u_scale
        converged = true
    end
    # Reject false convergence if final iterate still has large Newton displacement
    if !converged || fin_step_inf > 100.0 * tol * u_scale
        return fail_ret(iters, maximum(abs, cur.g_u), fin_step_inf)
    end
    return (
        ok = true, u = u, J = cur.J, H = h_fin.H, F_chol = F_fin, C = cur.C,
        iterations = iters, grad_norm = maximum(abs, cur.g_u), step_norm = fin_step_inf,
        min_a = cur.min_a, min_b = cur.min_b,
    )
end

# ---------------------------------------------------------------------------
# 4. Exact Implicit-Differentiation Laplace Marginal Posterior Evaluation
# ---------------------------------------------------------------------------

"""
    laplace_marginal_loglik_and_grad(p::SellkeLaplaceMarginalPosterior, q::AbstractVector{<:Real})

Compute the inner Laplace marginal log-likelihood
`log p̂_Lap(y | q) = J(u*(q), q) + (K_eff/2) log(2π) - (1/2) logdet H(u*(q), q)`
and its implicit-differentiation gradient `∇_q log p̂_Lap(y | q)` (exact
`∂J/∂q_j - (1/2) tr(H⁻¹ dH_j)` identity with central-difference directional
Hessian derivative `dH_j` along `(v_j, e_j)` where `v_j = H⁻¹ ∂∇_u J/∂q_j`).

Trailing latent steps `m > K_eff` that cannot enter any observation are
analytically marginalized out. Returns a NamedTuple containing
`(loglik, grad, mode_u, mode_incidence, converged, iterations, grad_norm,
  step_norm, cond_est, min_shape_a, min_shape_b)`.
"""
function laplace_marginal_loglik_and_grad(
    p::SellkeLaplaceMarginalPosterior,
    q::AbstractVector{<:Real},
)
    D = posterior_dim(p)
    length(q) == D || throw(DimensionMismatch("Expected q of length $D, got $(length(q))."))
    qf = _materialize_vec(Float64, q)
    K = length(p.outbreak.y_obs)
    K_eff = p.K_eff
    zero_ret = (
        loglik = -Inf, grad = zeros(Float64, D), mode_u = zeros(Float64, K),
        mode_incidence = zeros(Float64, K), converged = false,
        iterations = 0, grad_norm = Inf, step_norm = Inf, cond_est = Inf,
        min_shape_a = 0.0, min_shape_b = 0.0,
    )
    any(!isfinite, qf) && return zero_ret

    # Analytical K_eff == 0 fast path: no latent incidence enters any observation!
    if K_eff == 0
        par = _lap_unpack_params(p, qf)
        if !isfinite(par.β) || !isfinite(par.sc) || !isfinite(par.sh) || !isfinite(par.disp) ||
           par.sc <= 0.0 || par.sh <= 0.0 || par.disp <= 0.0
            return zero_ret
        end
        ll0 = 0.0
        g_log_disp = 0.0
        obg = p.obs_bg
        @inbounds for m in 1:K
            ym_int = p.outbreak.y_obs[m]
            ym = Float64(ym_int)
            if p.obs_model === :poisson
                ll0 += (ym_int > 0 ? ym * log(obg) : 0.0) - obg - loggamma(ym + 1.0)
            else
                nb = _stable_negbin_ll_and_grads(ym_int, obg, par.disp, p.infer_disp)
                ll0 += nb.ll
                p.infer_disp && (g_log_disp += nb.g_logκ)
            end
        end
        grad0 = zeros(Float64, D)
        p.infer_disp && (grad0[par.disp_idx] = g_log_disp)
        return (
            loglik = ll0, grad = grad0, mode_u = zeros(Float64, K),
            mode_incidence = zeros(Float64, K), converged = true,
            iterations = 0, grad_norm = 0.0, step_norm = 0.0, cond_est = 1.0,
            min_shape_a = Inf, min_shape_b = Inf,
        )
    end

    sol = _lap_solve_inner_mode(p, qf)
    sol.ok || return zero_ret

    u_star = sol.u
    F_chol = sol.F_chol
    logdet_H = 2.0 * sum(i -> log(F_chol.U[i, i]), 1:K_eff)
    ll = sol.J + 0.5 * Float64(K_eff) * log(2.0 * pi) - 0.5 * logdet_H

    # Direct sensitivity ∂J(u*, q) / ∂q
    direct = _lap_joint_val_and_grads(p, u_star, qf; need_q_grad = true)
    direct.ok || return zero_ret

    # Inverse Hessian H^{-1} and condition estimate
    H_inv = inv(F_chol)
    cond_est = opnorm(sol.H, Inf) * opnorm(H_inv, Inf)

    grad = copy(direct.g_q)
    u_p = similar(u_star); u_m = similar(u_star)
    q_p = copy(qf); q_m = copy(qf)

    # Exact implicit identity -(1/2) tr(H⁻¹ dH_j) with central-difference directional dH_j
    for j in 1:D
        cr = _lap_cross_grad_u_q(p, u_star, qf, j)
        cr.ok || return zero_ret
        v_j = F_chol \ cr.col
        all(isfinite, v_j) || return zero_ret

        scale_v = max(1.0, maximum(abs, v_j))
        q_scale = max(1.0, abs(qf[j]))
        eps_j = 1e-5 * q_scale / scale_v
        # Ensure representable parameter perturbation
        if eps_j < 1e-11 * q_scale
            eps_j = 1e-11 * q_scale
        end

        @. u_p = u_star + eps_j * v_j
        @. u_m = u_star - eps_j * v_j
        q_p[j] = qf[j] + eps_j
        q_m[j] = qf[j] - eps_j
        dq_actual = q_p[j] - q_m[j]
        if dq_actual == 0.0
            return zero_ret
        end

        hp = _lap_exact_neg_hessian(p, u_p, q_p)
        hm = _lap_exact_neg_hessian(p, u_m, q_m)
        q_p[j] = qf[j]
        q_m[j] = qf[j]
        (hp.ok && hm.ok) || return zero_ret

        # Compensated (Kahan) Frobenius trace contraction -(1/2) tr(H⁻¹ ΔH) / dq_actual
        tr_sum = 0.0
        tr_comp = 0.0
        @inbounds for b in 1:K_eff, a in 1:K_eff
            term = H_inv[a, b] * (hp.H[a, b] - hm.H[a, b])
            y = term - tr_comp
            t = tr_sum + y
            tr_comp = (t - tr_sum) - y
            tr_sum = t
        end
        grad[j] -= tr_sum / (2.0 * dq_actual)
    end

    if !isfinite(ll) || !all(isfinite, grad)
        return zero_ret
    end

    # Pad mode_u and mode_incidence to full horizon K if trailing bins were analytically marginalized
    mode_u_full = zeros(Float64, K)
    mode_C_full = zeros(Float64, K)
    @inbounds for m in 1:K_eff
        mode_u_full[m] = u_star[m]
        mode_C_full[m] = sol.C[m]
    end
    if K_eff < K
        # Fill trailing unobserved expectations deterministically for user inspection
        par = _lap_unpack_params(p, qf)
        kw = _lap_gen_kernel(p.kernel, p.L_max, p.outbreak.dt, par.sc, par.sh).w
        S_cur = Float64(p.outbreak.S0)
        @inbounds for m in 1:K_eff
            S_cur *= _ld_sigmoid_logs(u_star[m]).om
        end
        N = Float64(p.outbreak.S0) + Float64(p.outbreak.I0)
        @inbounds for m in (K_eff + 1):K
            pres = 0.0
            for l in 1:min(m, p.L_max)
                pres += kw[l] * ((m - l == 0) ? Float64(p.outbreak.I0) : mode_C_full[m - l])
            end
            Δm = p.λ_ext * p.outbreak.dt + (par.β / N) * pres
            if Δm > 0.0 && isfinite(Δm)
                qm = -expm1(-Δm)
                mode_u_full[m] = log(qm) + Δm
                mode_C_full[m] = S_cur * qm
                S_cur *= exp(-Δm)
            end
        end
    end

    return (
        loglik = ll, grad = grad, mode_u = mode_u_full, mode_incidence = mode_C_full,
        converged = true, iterations = sol.iterations, grad_norm = sol.grad_norm,
        step_norm = sol.step_norm, cond_est = cond_est,
        min_shape_a = sol.min_a, min_shape_b = sol.min_b,
    )
end

function logdensity_and_gradient(p::SellkeLaplaceMarginalPosterior, q::AbstractVector{<:Real})
    D = posterior_dim(p)
    length(q) == D || throw(DimensionMismatch("Expected q of length $D, got $(length(q))."))
    qf = _materialize_vec(Float64, q)
    grad = zeros(Float64, D)
    any(!isfinite, qf) && return (logp = -Inf, grad = grad)

    lp = 0.0
    c_norm = -0.5 * log(2.0 * pi)
    idx = 1

    # Prior on log β
    m_β, s_β = p.prior_log_β
    z = (qf[1] - m_β) / s_β
    lp += -0.5 * z * z - log(s_β) + c_norm
    grad[1] += -z / s_β

    if p.infer_rho
        idx += 1
        m_r, s_r = p.prior_logit_rho
        zr = (qf[idx] - m_r) / s_r
        lp += -0.5 * zr * zr - log(s_r) + c_norm
        grad[idx] += -zr / s_r
    end
    if p.infer_kernel_scale
        idx += 1
        m_s, s_s = p.prior_log_scale
        zs = (qf[idx] - m_s) / s_s
        lp += -0.5 * zs * zs - log(s_s) + c_norm
        grad[idx] += -zs / s_s
    end
    if p.infer_kernel_shape
        idx += 1
        m_k, s_k = p.prior_log_shape
        zk = (qf[idx] - m_k) / s_k
        lp += -0.5 * zk * zk - log(s_k) + c_norm
        grad[idx] += -zk / s_k
    end
    if p.infer_disp
        idx += 1
        m_d, s_d = p.prior_log_disp
        zd = (qf[idx] - m_d) / s_d
        lp += -0.5 * zd * zd - log(s_d) + c_norm
        grad[idx] += -zd / s_d
    end

    r = laplace_marginal_loglik_and_grad(p, qf)
    r.converged || return (logp = -Inf, grad = zeros(Float64, D))
    lp += r.loglik
    @. grad += r.grad
    if !isfinite(lp) || !all(isfinite, grad)
        return (logp = -Inf, grad = zeros(Float64, D))
    end
    return (logp = lp, grad = grad)
end
