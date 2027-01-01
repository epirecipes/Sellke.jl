# ===========================================================================
# Exact Gradient-Based Bayesian Inference for Non-Markovian Stochastic Epidemics
# (Sellke.Experimental)
#
# Three unified differentiable Bayesian inference engines:
#   1. Threshold-Marginalized Bridge Posterior (`SellkeBridgePosterior`):
#      Analytically marginalizes all S_0 resistance thresholds via the
#      Chernoff-banded log-space Sellke bridge (`sellke_bridge_banded_and_adjoint`),
#      yielding a globally C^∞-smooth joint log-posterior over unconstrained
#      epidemic parameters (log β, log scale, log shape, logit ρ) and
#      non-centered Gaussian dwell latents z_D (0 latents for Dirac dwells).
#   2. Rényi-Reparameterized Suffix-Sum Saltation Posterior (`SellkeSaltationPosterior`):
#      Represents ordered resistance thresholds via Rényi independent exponential
#      spacings Q_(k) = ∑_{r=1}^k E(z_{Q,r}) / (S_0 - r + 1), computing exact
#      gradients w.r.t. ALL K time-varying log-transmission parameters, dwell
#      parameters, all S_0 Rényi thresholds z_Q, and all N dwell latents z_D in
#      ONE O(K_events log K_events + K) suffix-sum reverse sweep.
#   3. Self-Contained Samplers, Variational Inference & Diagnostics:
#      - Adaptive Dual-Averaging HMC (`sellke_hmc`) & Multinomial NUTS (`sellke_nuts`)
#      - Adaptive RWMH baseline (`sellke_rwmh`) for head-to-head ESS/s benchmarking
#      - Mean-field & Full-rank Gaussian ADVI (`sellke_advi`) + zero-background-hazard
#        network ABM variational inference (`sellke_network_abm_advi`)
#      - Geyer IPS effective sample size (`effective_sample_size`) & split-R̂ (`split_rhat`)
# ===========================================================================

using SpecialFunctions: erfcx, digamma

abstract type AbstractSellkePosterior end

# ---------------------------------------------------------------------------
# 0. Numerically Exact Non-Centered Gaussian -> Exponential / Dwell Transforms
# ---------------------------------------------------------------------------

const _INF_INV_SQRT2 = 1.0 / sqrt(2.0)
const _INF_SQRT_2_OVER_PI = sqrt(2.0 / pi)
const _INF_INV_SQRT_2PI = 1.0 / sqrt(2.0 * pi)
const _INF_LOG2 = log(2.0)

"""
    _ncp_exp_and_deriv(z::Float64) -> (E::Float64, dE_dz::Float64)

Exact overflow- and underflow-free non-centered map `E(z) = -log(Φ(-z)) ~ Exp(1)`
for `z ~ N(0, 1)`, together with its exact derivative `dE/dz = φ(z) / Φ(-z)`
(the inverse Mills ratio), valid across `z ∈ [-35, +1000]` via `erfcx`.
"""
@inline function _ncp_exp_and_deriv(z::Float64)
    if z >= 0.0
        # Φ(-z) = 0.5 * exp(-0.5*z^2) * erfcx(z / sqrt(2))
        ex = erfcx(z * _INF_INV_SQRT2)
        E = 0.5 * z * z + _INF_LOG2 - log(ex)
        dE = _INF_SQRT_2_OVER_PI / ex
        return (E = E, dE = dE)
    else
        # Φ(-z) = 1 - 0.5 * erfc(-z / sqrt(2)) = 1 - Φ(z)
        # For very negative z (z < -8), Φ(z) = 0.5 * exp(-0.5*z^2) * erfcx(-z/sqrt(2)) << 1
        p_left = 0.5 * erfc(-z * _INF_INV_SQRT2)
        if p_left < 1e-12
            # -log(1 - p_left) = p_left + 0.5*p_left^2 + ... with exact log-scale computation
            ex = erfcx(-z * _INF_INV_SQRT2)
            log_p = -0.5 * z * z - _INF_LOG2 + log(ex)
            E = exp(log_p)
            dE = _INF_INV_SQRT_2PI * exp(-0.5 * z * z)
            return (E = E, dE = dE)
        else
            E = -log1p(-p_left)
            dE = (_INF_INV_SQRT_2PI * exp(-0.5 * z * z)) / (1.0 - p_left)
            return (E = E, dE = dE)
        end
    end
end

# Standard 15-point Gauss-Kronrod (G7-K15) nodes & weights on [-1, 1] (symmetric half)
const _GK15_X = (
    0.0,
    0.207784955007898467600689403773245,
    0.405845151377397166906606412076961,
    0.586087235467691130294144838258730,
    0.741531185599394439863864773280788,
    0.864864423359769072789712788640926,
    0.949107912342758524526189684047851,
    0.991455371120812639206854697526329,
)
const _GK15_W = (
    0.209482141084727828012999174891714,
    0.204432940075298892414161999234649,
    0.190350578064785409913256402421014,
    0.169004726639267902826583426598550,
    0.140653259715525918745189590510238,
    0.104790010322250183839876322541518,
    0.063092092629978553290700663189204,
    0.022935322010529224963732008058970,
)
const _G7_W = (
    0.417959183673469387755102040816327,
    0.0,
    0.381830050505118944950369775488975,
    0.0,
    0.279705391489276667901467771423780,
    0.0,
    0.129484966168869693270611432679082,
    0.0,
)

@inline function _gk15_panel(f::F, lo::Float64, hi::Float64) where {F}
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    f0 = f(mid)
    k15 = _GK15_W[1] * f0
    g7 = _G7_W[1] * f0
    @inbounds for i in 2:8
        dx = half * _GK15_X[i]
        fs = f(mid - dx) + f(mid + dx)
        k15 += _GK15_W[i] * fs
        if _G7_W[i] != 0.0
            g7 += _G7_W[i] * fs
        end
    end
    return (val = half * k15, err = half * abs(k15 - g7))
end

function _gk15_recurse(f::F, lo::Float64, hi::Float64, est::Float64, err::Float64,
                       tol::Float64, rtol::Float64, depth::Int, max_depth::Int)::Float64 where {F}
    if err <= tol || depth >= max_depth || (hi - lo) <= 1e-14 * max(1.0, abs(lo) + abs(hi))
        return est
    end
    mid = 0.5 * (lo + hi)
    L = _gk15_panel(f, lo, mid)
    R = _gk15_panel(f, mid, hi)
    tot = L.val + R.val
    local_tol = max(tol, rtol * abs(tot))
    if (L.err + R.err) <= local_tol
        return tot
    end
    half_tol = 0.5 * local_tol
    return _gk15_recurse(f, lo, mid, L.val, L.err, half_tol, rtol, depth + 1, max_depth) +
           _gk15_recurse(f, mid, hi, R.val, R.err, half_tol, rtol, depth + 1, max_depth)
end

@inline function _gk15_integrate(f::F, a::Float64, b::Float64;
                                 rtol::Float64 = 1e-11, atol::Float64 = 1e-14,
                                 max_depth::Int = 10)::Float64 where {F}
    p0 = _gk15_panel(f, a, b)
    tol0 = max(atol, rtol * abs(p0.val))
    return _gk15_recurse(f, a, b, p0.val, p0.err, tol0, rtol, 0, max_depth)
end

struct _GammaUpperIntegrand
    k::Float64
    x::Float64
    ψk::Float64
end

@inline function (g::_GammaUpperIntegrand)(s::Float64)::Float64
    expo = (g.k - 1.0) * log1p(s / g.x) - s
    return (log(g.x + s) - g.ψk) * exp(expo)
end

struct _GammaLowerIntegrand
    k::Float64
    x::Float64
    logx::Float64
    ψk::Float64
end

@inline function (g::_GammaLowerIntegrand)(s::Float64)::Float64
    r = s / g.x
    r >= 1.0 && return 0.0
    expo = (g.k - 1.0) * log1p(-r) + s
    return (g.ψk - (g.logx + log1p(-r))) * exp(expo)
end

"""
    _gamma_unit_quantile_dlogk(k::Float64, x::Float64) -> Float64

Exact analytic implicit derivative `∂x / ∂(log k) = k * ∂x / ∂k` of the unit-scale
Gamma quantile `x = G_k^{-1}(u)` with respect to `log k`, free of `g_k(x)` underflow
or overflow across all `k > 0` and `x > 0`:
- For `x <= min(k + 1, 80)`: exact cancelled lower-tail power series
  `-k * ∑_{n>=0} [x^{n+1} / (k(k+1)...(k+n))] * (log x - ψ(k + n + 1))`.
- For `x > k + 1`: exact cancelled upper-tail integral
  `k * ∫_0^∞ (log(x + s) - ψ(k)) * (1 + s/x)^{k - 1} * exp(-s) ds`
  integrated with non-singular split G7-K15 quadrature scaled to boundary width `α`.
- For `80 < x <= k + 1`: exact cancelled lower-tail integral
  `k * ∫_0^x (ψ(k) - log(x - s)) * (1 - s/x)^{k - 1} * exp(s) ds`.
"""
function _gamma_unit_quantile_dlogk(k::Float64, x::Float64)::Float64
    (isfinite(k) && k > 0.0 && isfinite(x) && x > 0.0) || return 0.0
    if x <= k + 1.0 && x <= 80.0
        logx = log(x)
        ψ = digamma(k + 1.0)
        R = x / k
        acc = R * (logx - ψ)
        n = 1
        while n <= 500
            kn = k + Float64(n)
            R *= x / kn
            ψ += 1.0 / kn
            term = R * (logx - ψ)
            acc += term
            if n >= 2 && abs(term) <= 1e-15 * max(1e-300, abs(acc)) && (x / kn) < 0.99
                break
            end
            n += 1
        end
        return -k * acc
    elseif x > k + 1.0
        ψk = digamma(k)
        # Boundary-layer scale α: for k <= 1 decay is at least exp(-s); for k > 1 width is x/(sqrt(k)+x-k+1)
        α = k <= 1.0 ? 1.0 : (x / (sqrt(k) + (x - k) + 1.0))
        s_mid = 8.0 * α
        s_max = 55.0 * α
        f = _GammaUpperIntegrand(k, x, ψk)
        return k * (_gk15_integrate(f, 0.0, s_mid) + _gk15_integrate(f, s_mid, s_max))
    else
        # Large-shape lower tail: 80 < x <= k + 1
        ψk = digamma(k)
        logx = log(x)
        α = x / (sqrt(k) + max(k - 1.0 - x, 0.0))
        s_mid = min(x, 8.0 * α)
        s_max = min(x, 55.0 * α)
        f = _GammaLowerIntegrand(k, x, logx, ψk)
        val = _gk15_integrate(f, 0.0, s_mid)
        if s_max > s_mid
            val += _gk15_integrate(f, s_mid, s_max)
        end
        return k * val
    end
end

"""
    _ncp_dwell_and_derivs(family::Symbol, scale_p::Float64, shape_p::Float64, z::Float64)

Non-centered dwell duration `D(scale, shape, z)` driven by `z ~ N(0, 1)` together with
exact analytic derivatives w.r.t. `(log_scale, log_shape, z)`.
Supports `:dirac`, `:exponential`, `:weibull`, and `:gamma`.
"""
@inline function _ncp_dwell_and_derivs(family::Symbol, scale_p::Float64,
                                       shape_p::Float64, z::Float64;
                                       need_shape_deriv::Bool = true)
    if family === :dirac
        return (D = scale_p, d_log_scale = scale_p, d_log_shape = 0.0, d_z = 0.0)
    elseif family === :exponential
        r = _ncp_exp_and_deriv(z)
        D = scale_p * r.E
        return (D = D, d_log_scale = D, d_log_shape = 0.0, d_z = scale_p * r.dE)
    elseif family === :weibull
        # D = scale * E(z)^(1/shape)
        inv_k = 1.0 / shape_p
        if z >= -8.0
            r = _ncp_exp_and_deriv(z)
            logE = log(r.E)
            D = scale_p * exp(inv_k * logE)
            # dD/dz = (D / (shape * E)) * dE/dz
            dD_dz = (D * inv_k / r.E) * r.dE
            return (D = D, d_log_scale = D, d_log_shape = -D * inv_k * logE, d_z = dD_dz)
        else
            # Asymptotic log-space branch avoids 0 * Inf when E(z) underflows Float64
            ex = erfcx(-z * _INF_INV_SQRT2)
            logE = -0.5 * z * z - _INF_LOG2 + log(ex)
            logD = log(scale_p) + inv_k * logE
            D = exp(logD)
            log_dE = -0.5 * log(2.0 * pi) - 0.5 * z * z
            log_dD_dz = logD + log(inv_k) - logE + log_dE
            dD_dz = exp(log_dD_dz)
            return (D = D, d_log_scale = D, d_log_shape = -D * inv_k * logE, d_z = dD_dz)
        end
    elseif family === :gamma
        gunit = Gamma(shape_p, 1.0)
        # Log-space normal tail probabilities avoid probability clamping even at |z| = 40+
        x = try
            if z >= 0.0
                log_p_right = -0.5 * z * z - _INF_LOG2 + log(erfcx(z * _INF_INV_SQRT2))
                Float64(invlogccdf(gunit, log_p_right))
            else
                log_p_left = -0.5 * z * z - _INF_LOG2 + log(erfcx(-z * _INF_INV_SQRT2))
                Float64(invlogcdf(gunit, log_p_left))
            end
        catch
            NaN
        end
        if !isfinite(x)
            return (D = NaN, d_log_scale = NaN, d_log_shape = NaN, d_z = NaN)
        elseif x <= 0.0
            return (D = 0.0, d_log_scale = 0.0, d_log_shape = 0.0, d_z = 0.0)
        end
        D = scale_p * x
        # Exact quantile derivative w.r.t. z: dD/dz = scale_p * φ(z) / g_k(x) (no artificial floor clamp)
        log_phi = -0.5 * log(2.0 * pi) - 0.5 * z * z
        log_pdf_u = logpdf(gunit, x)
        dD_dz = isfinite(log_pdf_u) ? (scale_p * exp(log_phi - log_pdf_u)) : 0.0
        # Exact analytic implicit derivative w.r.t. log(shape): ∂D/∂(log k) = scale_p * ∂x/∂(log k)
        d_log_sh = need_shape_deriv ? (scale_p * _gamma_unit_quantile_dlogk(shape_p, x)) : 0.0
        return (D = D, d_log_scale = D, d_log_shape = d_log_sh, d_z = dD_dz)
    else
        throw(ArgumentError("Unsupported dwell family :$family (expected :dirac, :exponential, :weibull, or :gamma)."))
    end
end

@inline function _inf_logsumexp(xs::AbstractVector{Float64})::Float64
    m = -Inf
    @inbounds for x in xs
        x > m && (m = x)
    end
    isfinite(m) || return m
    s = 0.0
    @inbounds for x in xs
        s += exp(x - m)
    end
    return m + log(s)
end

@inline function _inf_sigmoid(x::Float64)::Float64
    return x >= 0.0 ? (1.0 / (1.0 + exp(-x))) : (exp(x) / (1.0 + exp(x)))
end

# ---------------------------------------------------------------------------
# 1. Exact Threshold-Marginalized Bridge Posterior (`SellkeBridgePosterior`)
# ---------------------------------------------------------------------------

"""
    ClusterOutbreak(S0::Int, I0::Int, y_obs::Int)

Single well-mixed household/cluster outbreak observation: `S0` initial susceptibles,
`I0` initial infectives, and observed case count `y_obs >= 0`.
"""
struct ClusterOutbreak
    S0::Int
    I0::Int
    y_obs::Int
    function ClusterOutbreak(S0::Integer, I0::Integer, y_obs::Integer)
        s0, i0, y = Int(S0), Int(I0), Int(y_obs)
        (s0 >= 0 && i0 >= 1 && y >= 0) ||
            throw(ArgumentError("ClusterOutbreak requires S0 >= 0, I0 >= 1, y_obs >= 0."))
        return new(s0, i0, y)
    end
end

"""
    SellkeBridgePosterior

Differentiable log-posterior targeting the exact Bayesian posterior of a multi-cluster
non-Markovian Sellke epidemic via analytical threshold marginalization
(`sellke_bridge_banded_and_adjoint`).

Unconstrained parameter vector `q` packs (in order):
1. `log_β` (always inferred)
2. `log_scale` (if `infer_scale == true`)
3. `log_shape` (if `infer_shape == true` and `family ∈ (:weibull, :gamma)`)
4. `logit_ρ` (if `infer_rho == true` and `obs_model !== :exact`)
5. Non-centered standard Gaussian dwell latents `z_D` of length `∑_c (I0_c + S0_c)`
   (empty for `:dirac` dwells, where the marginal posterior is exact with 0 latents!).

Prior specification on unconstrained coordinates:
- `prior_log_β::Tuple{Float64, Float64}`: Normal `(μ, σ)` prior on `log β`
- `prior_log_scale::Tuple{Float64, Float64}`: Normal `(μ, σ)` prior on `log scale`
- `prior_log_shape::Tuple{Float64, Float64}`: Normal `(μ, σ)` prior on `log shape`
- `prior_rho_beta::Tuple{Float64, Float64}`: Beta `(α, β)` prior on `ρ ∈ (0, 1)`
  (includes exact logit-transform log-Jacobian `log ρ + log(1 - ρ)`).
"""
struct SellkeBridgePosterior <: AbstractSellkePosterior
    clusters::Vector{ClusterOutbreak}
    family::Symbol
    obs_model::Symbol
    obs_bg::Float64
    obs_disp::Float64
    fixed_scale::Float64
    fixed_shape::Float64
    fixed_rho::Float64
    infer_scale::Bool
    infer_shape::Bool
    infer_rho::Bool
    prior_log_β::Tuple{Float64, Float64}
    prior_log_scale::Tuple{Float64, Float64}
    prior_log_shape::Tuple{Float64, Float64}
    prior_rho_beta::Tuple{Float64, Float64}
    tail_tol::Float64
    n_global::Int
    n_latents::Int
    cluster_offsets::Vector{Int}
    param_names::Vector{Symbol}
end

function SellkeBridgePosterior(clusters::AbstractVector{ClusterOutbreak};
                               family::Symbol = :weibull,
                               obs_model::Symbol = :binomial,
                               obs_bg::Real = 0.05,
                               obs_disp::Real = 10.0,
                               fixed_scale::Real = 4.0,
                               fixed_shape::Real = 2.0,
                               fixed_rho::Real = 0.7,
                               infer_scale::Bool = true,
                               infer_shape::Bool = (family === :weibull || family === :gamma),
                               infer_rho::Bool = (obs_model !== :exact),
                               prior_log_β::Tuple{Real, Real} = (log(0.4), 1.0),
                               prior_log_scale::Tuple{Real, Real} = (log(4.0), 0.8),
                               prior_log_shape::Tuple{Real, Real} = (log(2.0), 0.7),
                               prior_rho_beta::Tuple{Real, Real} = (2.0, 2.0),
                               tail_tol::Real = 0.0)
    isempty(clusters) && throw(ArgumentError("At least one ClusterOutbreak is required."))
    family in (:dirac, :exponential, :weibull, :gamma) ||
        throw(ArgumentError("Unsupported family :$family."))
    obs_model in (:exact, :binomial, :poisson, :negbin) ||
        throw(ArgumentError("Unsupported obs_model :$obs_model."))
    bg = Float64(obs_bg); disp = Float64(obs_disp)
    (bg >= 0.0 && disp > 0.0) || throw(ArgumentError("Require obs_bg >= 0 and obs_disp > 0."))
    if obs_model === :exact
        for c in clusters
            c.y_obs <= c.S0 || throw(ArgumentError("Exact obs y_obs=$(c.y_obs) exceeds S0=$(c.S0)."))
        end
    elseif obs_model === :binomial
        for c in clusters
            c.y_obs <= c.S0 || throw(ArgumentError("Binomial obs y_obs=$(c.y_obs) exceeds S0=$(c.S0)."))
        end
    end

    use_shape = infer_shape && (family === :weibull || family === :gamma)
    use_rho = infer_rho && (obs_model !== :exact)
    pnames = Symbol[:log_β]
    infer_scale && push!(pnames, :log_scale)
    use_shape && push!(pnames, :log_shape)
    use_rho && push!(pnames, :logit_ρ)
    n_global = length(pnames)

    offsets = Vector{Int}(undef, length(clusters))
    n_lat = 0
    for (ci, c) in enumerate(clusters)
        offsets[ci] = n_lat
        if family !== :dirac
            n_lat += c.I0 + c.S0
        end
    end

    return SellkeBridgePosterior(
        collect(ClusterOutbreak, clusters), family, obs_model, bg, disp,
        Float64(fixed_scale), Float64(fixed_shape), Float64(fixed_rho),
        infer_scale, use_shape, use_rho,
        (Float64(prior_log_β[1]), Float64(prior_log_β[2])),
        (Float64(prior_log_scale[1]), Float64(prior_log_scale[2])),
        (Float64(prior_log_shape[1]), Float64(prior_log_shape[2])),
        (Float64(prior_rho_beta[1]), Float64(prior_rho_beta[2])),
        Float64(tail_tol), n_global, n_lat, offsets, pnames,
    )
end

posterior_dim(p::SellkeBridgePosterior)::Int = p.n_global + p.n_latents

"""
    _cluster_obs_logp_and_drho(obs_model, y, r, ρ, bg, disp) -> (logp, dlogp_dρ)

Log observation probability `log P(y | Z = r, ρ)` and its exact derivative w.r.t. `ρ`.
"""
@inline function _cluster_obs_logp_and_drho(obs_model::Symbol, y::Int, r::Int,
                                            ρ::Float64, bg::Float64, disp::Float64)
    if obs_model === :exact
        return (y == r ? 0.0 : -Inf, 0.0)
    elseif obs_model === :binomial
        if y > r
            return (-Inf, 0.0)
        end
        lp = loggamma(r + 1.0) - loggamma(y + 1.0) - loggamma(r - y + 1.0) +
             (y > 0 ? y * log(ρ) : 0.0) + ((r - y) > 0 ? (r - y) * log1p(-ρ) : 0.0)
        dlp = (y > 0 ? y / ρ : 0.0) - ((r - y) > 0 ? (r - y) / (1.0 - ρ) : 0.0)
        return (lp, dlp)
    elseif obs_model === :poisson
        μ = bg + ρ * Float64(r)
        if μ <= 0.0
            return (y == 0 ? 0.0 : -Inf, 0.0)
        end
        lp = (y > 0 ? y * log(μ) : 0.0) - μ - loggamma(y + 1.0)
        dlp = Float64(r) * (Float64(y) / μ - 1.0)
        return (lp, dlp)
    else # :negbin (mean μ = bg + ρ*r, dispersion disp: Var = μ + μ^2/disp)
        μ = bg + ρ * Float64(r)
        if μ <= 0.0
            return (y == 0 ? 0.0 : -Inf, 0.0)
        end
        # NB(r_nb = disp, p_nb = disp / (disp + μ)):
        # log P = logΓ(y + disp) - logΓ(disp) - logΓ(y + 1) + disp*log(disp/(disp+μ)) + y*log(μ/(disp+μ))
        lp = loggamma(y + disp) - loggamma(disp) - loggamma(y + 1.0) +
             disp * (log(disp) - log(disp + μ)) + (y > 0 ? y * (log(μ) - log(disp + μ)) : 0.0)
        d_dμ = (y > 0 ? y / μ : 0.0) - (y + disp) / (disp + μ)
        return (lp, d_dμ * Float64(r))
    end
end

"""
    logdensity_and_gradient(post::SellkeBridgePosterior, q::AbstractVector{<:Real}) -> (logp, grad)

Exact log-posterior density and exact reverse-mode gradient for `SellkeBridgePosterior`.
Compatible with HMC, NUTS, ADVI, and `LogDensityProblems`-style consumers.
"""
function logdensity_and_gradient(post::SellkeBridgePosterior, q::AbstractVector{<:Real})
    D_tot = posterior_dim(post)
    length(q) == D_tot || throw(ArgumentError("Expected vector of length $D_tot, got $(length(q))."))
    grad = zeros(Float64, D_tot)

    # Guard non-finite inputs only (never artificially truncate valid prior tails!)
    @inbounds for i in 1:D_tot
        if !isfinite(q[i])
            return (logp = -Inf, grad = grad)
        end
    end

    idx = 1
    log_β = Float64(q[idx]); idx_β = idx; idx += 1
    log_sc = post.infer_scale ? (idx_sc = idx; idx += 1; Float64(q[idx_sc])) : (idx_sc = 0; log(post.fixed_scale))
    log_sh = post.infer_shape ? (idx_sh = idx; idx += 1; Float64(q[idx_sh])) : (idx_sh = 0; log(post.fixed_shape))
    logit_ρ = post.infer_rho ? (idx_ρ = idx; idx += 1; Float64(q[idx_ρ])) : (idx_ρ = 0; 0.0)

    β = exp(log_β)
    sc = exp(log_sc)
    sh = exp(log_sh)
    (isfinite(β) && β > 0.0 && isfinite(sc) && sc > 0.0 && isfinite(sh) && sh > 0.0) ||
        return (logp = -Inf, grad = grad)
    ρ = post.infer_rho ? _inf_sigmoid(logit_ρ) : post.fixed_rho

    # 1. Global priors (in unconstrained coordinates, including exact logit Jacobian for Beta prior!)
    logp = 0.0
    μb, σb = post.prior_log_β
    logp += -0.5 * ((log_β - μb) / σb)^2 - log(σb) - 0.5 * log(2.0 * pi)
    grad[idx_β] += -(log_β - μb) / (σb * σb)

    if post.infer_scale
        μs, σs = post.prior_log_scale
        logp += -0.5 * ((log_sc - μs) / σs)^2 - log(σs) - 0.5 * log(2.0 * pi)
        grad[idx_sc] += -(log_sc - μs) / (σs * σs)
    end
    if post.infer_shape
        μk, σk = post.prior_log_shape
        logp += -0.5 * ((log_sh - μk) / σk)^2 - log(σk) - 0.5 * log(2.0 * pi)
        grad[idx_sh] += -(log_sh - μk) / (σk * σk)
    end
    if post.infer_rho
        αr, βr = post.prior_rho_beta
        # Beta(α, β) on ρ = sigmoid(x) with Jacobian dρ/dx = ρ(1 - ρ):
        # log p_X(x) = α * log(ρ) + β * log(1 - ρ) - logBeta(α, β)
        log_ρ = logit_ρ >= 0.0 ? -log1p(exp(-logit_ρ)) : (logit_ρ - log1p(exp(logit_ρ)))
        log_1mρ = logit_ρ >= 0.0 ? (-logit_ρ - log1p(exp(-logit_ρ))) : -log1p(exp(logit_ρ))
        logp += αr * log_ρ + βr * log_1mρ - logbeta(αr, βr)
        # d/dx [α log(σ(x)) + β log(1 - σ(x))] = α(1 - ρ) - β ρ
        grad[idx_ρ] += αr * (1.0 - ρ) - βr * ρ
    end

    # 2. Standard Normal prior on non-centered dwell latents z_D
    @inbounds for j in (post.n_global + 1):D_tot
        zj = Float64(q[j])
        logp += -0.5 * zj * zj - 0.5 * log(2.0 * pi)
        grad[j] += -zj
    end

    # 3. Exact threshold-marginalized log-likelihood & reverse adjoint per cluster
    for (ci, cl) in enumerate(post.clusters)
        S0 = cl.S0; I0 = cl.I0; N_cl = Float64(S0 + I0)
        n_hosts = I0 + S0
        off = post.n_global + post.cluster_offsets[ci]

        D_vec = Vector{Float64}(undef, n_hosts)
        dD_lsc = Vector{Float64}(undef, n_hosts)
        dD_lsh = Vector{Float64}(undef, n_hosts)
        dD_z = Vector{Float64}(undef, n_hosts)

        @inbounds for j in 1:n_hosts
            zj = post.family === :dirac ? 0.0 : Float64(q[off + j])
            r = _ncp_dwell_and_derivs(post.family, sc, sh, zj; need_shape_deriv = post.infer_shape)
            if !(isfinite(r.D) && isfinite(r.d_log_scale) && isfinite(r.d_log_shape) && isfinite(r.d_z))
                return (logp = -Inf, grad = zeros(Float64, D_tot))
            end
            D_vec[j] = r.D
            dD_lsc[j] = r.d_log_scale
            dD_lsh[j] = r.d_log_shape
            dD_z[j] = r.d_z
        end

        # Pressure increments: δ_1 = (β/N) ∑_{j=1}^{I0} D_j, δ_k = (β/N) D_{I0 + k - 1} (k = 2..S0+1)
        inv_N = β / N_cl
        δ_seq = Vector{Float64}(undef, S0 + 1)
        s_init = 0.0
        @inbounds for j in 1:I0
            s_init += D_vec[j]
        end
        δ_seq[1] = inv_N * s_init
        @inbounds for k in 2:(S0 + 1)
            δ_seq[k] = inv_N * D_vec[I0 + k - 1]
        end

        # Observation log-probabilities log P(y_c | Z = r) for r = 0..S0
        obs_lp = Vector{Float64}(undef, S0 + 1)
        obs_dlp_dρ = Vector{Float64}(undef, S0 + 1)
        max_olp = -Inf
        @inbounds for r in 0:S0
            lp_r, dlp_r = _cluster_obs_logp_and_drho(post.obs_model, cl.y_obs, r, ρ, post.obs_bg, post.obs_disp)
            obs_lp[r + 1] = lp_r
            obs_dlp_dρ[r + 1] = dlp_r
            lp_r > max_olp && (max_olp = lp_r)
        end
        isfinite(max_olp) || return (logp = -Inf, grad = zeros(Float64, D_tot))

        # Shift observation weights by exp(-max_olp) so v ∈ [0, 1] has zero underflow/overflow!
        v_shifted = Vector{Float64}(undef, S0 + 1)
        @inbounds for r in 0:S0
            lp_r = obs_lp[r + 1]
            v_shifted[r + 1] = isfinite(lp_r) ? exp(lp_r - max_olp) : 0.0
        end

        br = sellke_bridge_banded_and_adjoint(δ_seq, v_shifted; tail_tol = post.tail_tol)
        (isfinite(br.val) && br.val > 0.0) || return (logp = -Inf, grad = zeros(Float64, D_tot))

        logL_c = max_olp + log(br.val)
        logp += logL_c
        inv_L = 1.0 / br.val

        # Exact derivative w.r.t. logit_ρ (via posterior weights w_r = P(y|r) W_r / L_c)
        if post.infer_rho
            dlogL_dρ = 0.0
            @inbounds for r in 0:S0
                vr = v_shifted[r + 1]
                if vr > 0.0 && br.pmf[r + 1] > 0.0
                    dlogL_dρ += (vr * br.pmf[r + 1] * inv_L) * obs_dlp_dρ[r + 1]
                end
            end
            grad[idx_ρ] += dlogL_dρ * ρ * (1.0 - ρ)
        end

        # Exact reverse chain rule from d_delta to (log_β, log_scale, log_shape, z_D)
        # Note ∂δ_k / ∂log_β = δ_k identically!
        g_logβ = 0.0
        g_lsc = 0.0
        g_lsh = 0.0

        # Founders j = 1..I0 all feed δ_1
        d1 = br.d_delta[1] * inv_L
        g_logβ += d1 * δ_seq[1]
        c1 = d1 * inv_N
        @inbounds for j in 1:I0
            g_lsc += c1 * dD_lsc[j]
            g_lsh += c1 * dD_lsh[j]
            if post.family !== :dirac
                grad[off + j] += c1 * dD_z[j]
            end
        end

        # Secondary hosts k = 2..(S0+1) feed δ_k = inv_N * D[I0 + k - 1]
        @inbounds for k in 2:(S0 + 1)
            dk = br.d_delta[k] * inv_L
            g_logβ += dk * δ_seq[k]
            ck = dk * inv_N
            j = I0 + k - 1
            g_lsc += ck * dD_lsc[j]
            g_lsh += ck * dD_lsh[j]
            if post.family !== :dirac
                grad[off + j] += ck * dD_z[j]
            end
        end

        grad[idx_β] += g_logβ
        post.infer_scale && (grad[idx_sc] += g_lsc)
        post.infer_shape && (grad[idx_sh] += g_lsh)
    end

    return (logp = logp, grad = grad)
end

# ---------------------------------------------------------------------------
# 2. Rényi-Reparameterized Suffix-Sum Saltation Posterior (`SellkeSaltationPosterior`)
# ---------------------------------------------------------------------------

"""
    SellkeSaltationPosterior

Differentiable continuous-time log-posterior for a well-mixed non-Markovian epidemic
with `K` piecewise-constant log-transmission parameters `η_m = log β_m` observed via
noisy windowed infectious person-days `y_m` on intervals `[t_edges[m], t_edges[m+1]]`.

Uses **Rényi's independent exponential spacing representation** for the ordered
resistance thresholds:
`Q_(k) = ∑_{r=1}^k E(z_{Q,r}) / (S0 - r + 1)`, with `z_{Q,r} ~ N(0, 1)` i.i.d.
This eliminates threshold sorting non-smoothness and computes the exact gradient
w.r.t. ALL `K` log-transmission parameters, dwell parameters, all `S0` Rényi
thresholds `z_Q`, and all `I0 + S0` dwell latents `z_D` in ONE
`O(K_events log K_events + K)` suffix-sum reverse sweep!

Unconstrained parameter vector `q` packs:
1. `η_1 .. η_K` (`log β_m` on each of the `K` bins)
2. `log_scale` (if `infer_scale`)
3. `log_shape` (if `infer_shape` and `family ∈ (:weibull, :gamma)`)
4. `z_Q[1..S0]` (if `infer_latents`; standard Gaussian Rényi spacing latents)
5. `z_D[1..(I0+S0)]` (if `infer_latents && family !== :dirac`; dwell latents)
"""
struct SellkeSaltationPosterior <: AbstractSellkePosterior
    S0::Int
    I0::Int
    t_edges::Vector{Float64}
    y_obs::Vector{Float64}
    λ_ext::Float64
    family::Symbol
    obs_model::Symbol
    obs_scale::Float64    # reporting multiplier ρ for :poisson/:negbin or :gaussian
    obs_noise::Float64    # σ for :gaussian, background for :poisson/:negbin
    obs_disp::Float64     # dispersion for :negbin
    fixed_scale::Float64
    fixed_shape::Float64
    infer_scale::Bool
    infer_shape::Bool
    infer_latents::Bool
    fixed_zQ::Vector{Float64}
    fixed_zD::Vector{Float64}
    prior_η1::Tuple{Float64, Float64}
    prior_rw_σ::Float64
    prior_log_scale::Tuple{Float64, Float64}
    prior_log_shape::Tuple{Float64, Float64}
    n_global::Int
    n_zQ::Int
    n_zD::Int
end

function SellkeSaltationPosterior(S0::Integer, I0::Integer,
                                  t_edges::AbstractVector{<:Real},
                                  y_obs::AbstractVector{<:Real};
                                  λ_ext::Real = 0.02,
                                  family::Symbol = :weibull,
                                  obs_model::Symbol = :gaussian,
                                  obs_scale::Real = 1.0,
                                  obs_noise::Real = 1.5,
                                  obs_disp::Real = 10.0,
                                  fixed_scale::Real = 4.0,
                                  fixed_shape::Real = 2.0,
                                  infer_scale::Bool = false,
                                  infer_shape::Bool = false,
                                  infer_latents::Bool = true,
                                  fixed_zQ::Union{Nothing, AbstractVector{<:Real}} = nothing,
                                  fixed_zD::Union{Nothing, AbstractVector{<:Real}} = nothing,
                                  prior_η1::Tuple{Real, Real} = (log(0.4), 1.0),
                                  prior_rw_σ::Real = 0.35,
                                  prior_log_scale::Tuple{Real, Real} = (log(4.0), 0.7),
                                  prior_log_shape::Tuple{Real, Real} = (log(2.0), 0.6))
    s0, i0 = Int(S0), Int(I0)
    (s0 >= 1 && i0 >= 1) || throw(ArgumentError("Require S0 >= 1 and I0 >= 1."))
    te = Float64.(t_edges)
    K = length(y_obs)
    (length(te) == K + 1 && te[1] == 0.0 && all(m -> te[m + 1] > te[m], 1:K)) ||
        throw(ArgumentError("t_edges must strictly increase from 0.0 with length(y_obs) + 1."))
    λe = Float64(λ_ext)
    λe > 0.0 || throw(DomainError(λe, "SellkeSaltationPosterior requires λ_ext > 0 for global continuity across extinction."))
    family in (:dirac, :exponential, :weibull, :gamma) ||
        throw(ArgumentError("Unsupported dwell family :$family."))
    obs_model in (:gaussian, :poisson, :negbin) ||
        throw(ArgumentError("Unsupported obs_model :$obs_model."))
    use_sh = infer_shape && (family === :weibull || family === :gamma)
    n_global = K + (infer_scale ? 1 : 0) + (use_sh ? 1 : 0)
    n_zQ = infer_latents ? s0 : 0
    n_zD = (infer_latents && family !== :dirac) ? (i0 + s0) : 0
    fzQ = fixed_zQ === nothing ? zeros(Float64, s0) : Float64.(fixed_zQ)
    fzD = fixed_zD === nothing ? zeros(Float64, i0 + s0) : Float64.(fixed_zD)
    length(fzQ) == s0 || throw(ArgumentError("fixed_zQ must have length S0=$s0."))
    length(fzD) == i0 + s0 || throw(ArgumentError("fixed_zD must have length I0+S0=$(i0+s0)."))

    return SellkeSaltationPosterior(
        s0, i0, te, Float64.(y_obs), λe, family, obs_model,
        Float64(obs_scale), Float64(obs_noise), Float64(obs_disp),
        Float64(fixed_scale), Float64(fixed_shape),
        infer_scale, use_sh, infer_latents, fzQ, fzD,
        (Float64(prior_η1[1]), Float64(prior_η1[2])), Float64(prior_rw_σ),
        (Float64(prior_log_scale[1]), Float64(prior_log_scale[2])),
        (Float64(prior_log_shape[1]), Float64(prior_log_shape[2])),
        n_global, n_zQ, n_zD,
    )
end

posterior_dim(p::SellkeSaltationPosterior)::Int = p.n_global + p.n_zQ + p.n_zD

"""
    simulate_renyi_windowed_burden(post::SellkeSaltationPosterior, q::AbstractVector{<:Real})

Forward continuous-time well-mixed Sellke trajectory under Rényi spacing latents,
returning windowed infectious person-days `A_bins[1..K]`, total area `area_T`, and
infection count `n_events`.
"""
function simulate_renyi_windowed_burden(post::SellkeSaltationPosterior, q::AbstractVector{<:Real})
    K = length(post.y_obs)
    S0 = post.S0; I0 = post.I0; N = Float64(S0 + I0)
    T = post.t_edges[end]
    β_bins = Float64[exp(Float64(q[m])) for m in 1:K]
    idx = K + 1
    sc = post.infer_scale ? (v = exp(Float64(q[idx])); idx += 1; v) : post.fixed_scale
    sh = post.infer_shape ? (v = exp(Float64(q[idx])); idx += 1; v) : post.fixed_shape

    Q_ord = Vector{Float64}(undef, S0)
    accQ = 0.0
    @inbounds for r in 1:S0
        zr = post.infer_latents ? Float64(q[post.n_global + r]) : post.fixed_zQ[r]
        accQ += _ncp_exp_and_deriv(zr).E / Float64(S0 - r + 1)
        Q_ord[r] = accQ
    end
    D = Vector{Float64}(undef, I0 + S0)
    @inbounds for j in 1:(I0 + S0)
        zj = (post.infer_latents && post.family !== :dirac) ? Float64(q[post.n_global + post.n_zQ + j]) : post.fixed_zD[j]
        D[j] = _ncp_dwell_and_derivs(post.family, sc, sh, zj).D
    end

    rec_heap = BinaryMinHeap{Float64}()
    for j in 1:I0
        push!(rec_heap, D[j])
    end
    I_cur = I0; H = 0.0; t = 0.0; next_k = 1; bin_idx = 1
    A_bins = zeros(Float64, K)
    t_edges = post.t_edges
    while t < T - 1e-14
        while bin_idx < K && t >= t_edges[bin_idx + 1] - 1e-14
            bin_idx += 1
        end
        t_bin_end = bin_idx < K ? min(T, t_edges[bin_idx + 1]) : T
        t_next_rec = isempty(rec_heap) ? Inf : first(rec_heap)
        rate = post.λ_ext + (β_bins[bin_idx] / N) * Float64(I_cur)
        t_next_inf = (next_k <= S0 && rate > 0.0) ? (t + max(0.0, Q_ord[next_k] - H) / rate) : Inf
        t_next = min(t_bin_end, t_next_rec, t_next_inf, T)
        dt = max(0.0, t_next - t)
        if dt > 0.0
            H += rate * dt
            A_bins[bin_idx] += Float64(I_cur) * dt
            t = t_next
        end
        t >= T - 1e-14 && break
        if t_next_inf <= t_next_rec && t_next_inf <= t_bin_end && next_k <= S0
            I_cur += 1
            push!(rec_heap, t + D[I0 + next_k])
            next_k += 1
        elseif t_next_rec <= t_bin_end && !isempty(rec_heap)
            pop!(rec_heap)
            I_cur -= 1
        else
            bin_idx = min(K, bin_idx + 1)
        end
    end
    return (A_bins = A_bins, area_T = sum(A_bins), n_events = next_k - 1)
end

"""
    logdensity_and_gradient(post::SellkeSaltationPosterior, q::AbstractVector{<:Real}) -> (logp, grad)

Exact log-posterior density and exact `O(K_events log K_events + K)` suffix-sum
reverse-mode gradient w.r.t. ALL `K` time-varying log-transmission rates `η_1..η_K`,
dwell parameters `(log_scale, log_shape)`, all `S0` Rényi spacing latents `z_Q`,
and all `I0 + S0` dwell latents `z_D` in ONE backward sweep.
"""
function logdensity_and_gradient(post::SellkeSaltationPosterior, q::AbstractVector{<:Real})
    D_tot = posterior_dim(post)
    length(q) == D_tot || throw(ArgumentError("Expected vector of length $D_tot, got $(length(q))."))
    grad = zeros(Float64, D_tot)

    @inbounds for i in 1:D_tot
        if !isfinite(q[i])
            return (logp = -Inf, grad = grad)
        end
    end

    K = length(post.y_obs)
    S0 = post.S0; I0 = post.I0; N = Float64(S0 + I0)
    T = post.t_edges[end]
    t_edges = post.t_edges

    β_bins = Vector{Float64}(undef, K)
    @inbounds for m in 1:K
        bm = exp(Float64(q[m]))
        (isfinite(bm) && bm > 0.0) || return (logp = -Inf, grad = grad)
        β_bins[m] = bm
    end
    idx = K + 1
    log_sc = post.infer_scale ? (idx_sc = idx; idx += 1; Float64(q[idx_sc])) : (idx_sc = 0; log(post.fixed_scale))
    log_sh = post.infer_shape ? (idx_sh = idx; idx += 1; Float64(q[idx_sh])) : (idx_sh = 0; log(post.fixed_shape))
    sc = exp(log_sc); sh = exp(log_sh)
    (isfinite(sc) && sc > 0.0 && isfinite(sh) && sh > 0.0) || return (logp = -Inf, grad = grad)

    # 1. Smooth Gaussian random-walk prior on η_1..η_K + global & latent priors
    logp = 0.0
    μη1, ση1 = post.prior_η1
    η1 = Float64(q[1])
    logp += -0.5 * ((η1 - μη1) / ση1)^2 - log(ση1) - 0.5 * log(2.0 * pi)
    grad[1] += -(η1 - μη1) / (ση1 * ση1)

    inv_rw2 = 1.0 / (post.prior_rw_σ * post.prior_rw_σ)
    log_rw_c = -log(post.prior_rw_σ) - 0.5 * log(2.0 * pi)
    @inbounds for m in 2:K
        diff = Float64(q[m]) - Float64(q[m - 1])
        logp += -0.5 * diff * diff * inv_rw2 + log_rw_c
        g_rw = diff * inv_rw2
        grad[m] -= g_rw
        grad[m - 1] += g_rw
    end
    if post.infer_scale
        μs, σs = post.prior_log_scale
        logp += -0.5 * ((log_sc - μs) / σs)^2 - log(σs) - 0.5 * log(2.0 * pi)
        grad[idx_sc] += -(log_sc - μs) / (σs * σs)
    end
    if post.infer_shape
        μk, σk = post.prior_log_shape
        logp += -0.5 * ((log_sh - μk) / σk)^2 - log(σk) - 0.5 * log(2.0 * pi)
        grad[idx_sh] += -(log_sh - μk) / (σk * σk)
    end
    @inbounds for j in (post.n_global + 1):D_tot
        zj = Float64(q[j])
        logp += -0.5 * zj * zj - 0.5 * log(2.0 * pi)
        grad[j] += -zj
    end

    # 2. Build Rényi ordered thresholds Q_(1) < ... < Q_(S0) and dwells D[1..(I0+S0)]
    Q_ord = Vector{Float64}(undef, S0)
    dE_dzQ = Vector{Float64}(undef, S0)
    accQ = 0.0
    @inbounds for r in 1:S0
        zr = post.infer_latents ? Float64(q[post.n_global + r]) : post.fixed_zQ[r]
        er = _ncp_exp_and_deriv(zr)
        accQ += er.E / Float64(S0 - r + 1)
        Q_ord[r] = accQ
        dE_dzQ[r] = er.dE
    end

    n_hosts = I0 + S0
    D = Vector{Float64}(undef, n_hosts)
    dD_lsc = Vector{Float64}(undef, n_hosts)
    dD_lsh = Vector{Float64}(undef, n_hosts)
    dD_z = Vector{Float64}(undef, n_hosts)
    @inbounds for j in 1:n_hosts
        zj = (post.infer_latents && post.family !== :dirac) ? Float64(q[post.n_global + post.n_zQ + j]) : post.fixed_zD[j]
        dr = _ncp_dwell_and_derivs(post.family, sc, sh, zj; need_shape_deriv = post.infer_shape)
        if !(isfinite(dr.D) && isfinite(dr.d_log_scale) && isfinite(dr.d_log_shape) && isfinite(dr.d_z))
            return (logp = -Inf, grad = zeros(Float64, D_tot))
        end
        D[j] = dr.D
        dD_lsc[j] = dr.d_log_scale
        dD_lsh[j] = dr.d_log_shape
        dD_z[j] = dr.d_z
    end

    # 3. Single forward continuous-time pass recording windowed burden A_bins + sparse segments
    t_inf_sec = Float64[]
    t_rec_all = Vector{Float64}(undef, I0)
    rec_heap = BinaryMinHeap{Float64}()
    @inbounds for j in 1:I0
        t_rec_all[j] = D[j]
        push!(rec_heap, D[j])
    end

    I_cur = I0; H = 0.0; t = 0.0; next_k = 1; bin_idx = 1
    dot_H_at_inf = Float64[]
    A_bins = zeros(Float64, K)
    seg_k = Int[]
    seg_bin = Int[]
    seg_val = Float64[]

    while t < T - 1e-14
        while bin_idx < K && t >= t_edges[bin_idx + 1] - 1e-14
            bin_idx += 1
        end
        t_bin_end = bin_idx < K ? min(T, t_edges[bin_idx + 1]) : T
        t_next_rec = isempty(rec_heap) ? Inf : first(rec_heap)
        rate = post.λ_ext + (β_bins[bin_idx] / N) * Float64(I_cur)
        t_next_inf = (next_k <= S0 && rate > 0.0) ? (t + max(0.0, Q_ord[next_k] - H) / rate) : Inf
        t_next = min(t_bin_end, t_next_rec, t_next_inf, T)
        dt = max(0.0, t_next - t)
        if dt > 0.0
            H += rate * dt
            d_area = Float64(I_cur) * dt
            A_bins[bin_idx] += d_area
            if next_k <= S0 && d_area > 0.0
                if !isempty(seg_k) && seg_k[end] == next_k && seg_bin[end] == bin_idx
                    seg_val[end] += d_area
                else
                    push!(seg_k, next_k); push!(seg_bin, bin_idx); push!(seg_val, d_area)
                end
            end
            t = t_next
        end
        t >= T - 1e-14 && break

        if t_next_inf <= t_next_rec && t_next_inf <= t_bin_end && next_k <= S0
            push!(t_inf_sec, t)
            rj = t + D[I0 + next_k]
            push!(t_rec_all, rj)
            push!(dot_H_at_inf, rate)
            I_cur += 1
            push!(rec_heap, rj)
            next_k += 1
        elseif t_next_rec <= t_bin_end && !isempty(rec_heap)
            pop!(rec_heap)
            I_cur -= 1
        else
            bin_idx = min(K, bin_idx + 1)
        end
    end

    n_sec = next_k - 1

    # 4. Smooth observation log-likelihood & windowed-burden weights w_m = ∂ℓ_obs / ∂A_m
    w_bins = zeros(Float64, K)
    @inbounds for m in 1:K
        ym = post.y_obs[m]
        Am = A_bins[m]
        if post.obs_model === :gaussian
            μm = post.obs_scale * Am
            σm = post.obs_noise
            res = ym - μm
            logp += -0.5 * (res / σm)^2 - log(σm) - 0.5 * log(2.0 * pi)
            w_bins[m] = (res / (σm * σm)) * post.obs_scale
        elseif post.obs_model === :poisson
            μm = post.obs_noise + post.obs_scale * Am
            if μm <= 0.0
                ym == 0.0 || return (logp = -Inf, grad = zeros(Float64, D_tot))
                # P(Y = 0 | μ = 0) = 1 (logp = 0), exact right-derivative d(-μ)/dA = -obs_scale
                w_bins[m] = -post.obs_scale
            else
                logp += (ym > 0.0 ? ym * log(μm) : 0.0) - μm - loggamma(ym + 1.0)
                w_bins[m] = post.obs_scale * (ym / μm - 1.0)
            end
        else # :negbin
            μm = post.obs_noise + post.obs_scale * Am
            if μm <= 0.0
                ym == 0.0 || return (logp = -Inf, grad = zeros(Float64, D_tot))
                # P(Y = 0 | μ = 0) = 1 (logp = 0), exact right-derivative d(disp*log(disp/(disp+μ)))/dA|_{μ=0} = -obs_scale
                w_bins[m] = -post.obs_scale
            else
                disp = post.obs_disp
                logp += loggamma(ym + disp) - loggamma(disp) - loggamma(ym + 1.0) +
                        disp * (log(disp) - log(disp + μm)) + (ym > 0.0 ? ym * (log(μm) - log(disp + μm)) : 0.0)
                w_bins[m] = post.obs_scale * ((ym > 0.0 ? ym / μm : 0.0) - (ym + disp) / (disp + μm))
            end
        end
    end

    # 5. ONE O(K_events log K_events + K) suffix-sum reverse sweep for ALL gradients!
    # Terminal adjoints from A_bins = ∑_j length([T_j, min(R_j, T)] ∩ B_m):
    #   ∂A/∂T_k = 1{R_k < T} * w_bin(R_k) - w_bin(T_k)  (secondary k = 1..n_sec)
    #   ∂A/∂D_j = 1{R_j < T} * w_bin(R_j)               (all active hosts j = 1..(I0+n_sec))
    @inline function _bin_of(tq::Float64)::Int
        return clamp(searchsortedlast(t_edges, tq), 1, K)
    end

    M_suf = zeros(Float64, n_sec + 1)
    D_bar = zeros(Float64, I0 + n_sec)

    # Secondary backward loop k = n_sec down to 1
    @inbounds for k in n_sec:-1:1
        Tk = t_inf_sec[k]
        Rk = t_rec_all[I0 + k]
        tb = (Rk < T ? w_bins[_bin_of(Rk)] : 0.0) - w_bins[_bin_of(Tk)]

        # Indirect infection-guard pullbacks from later events l > k via suffix sums!
        β_Tk = β_bins[_bin_of(Tk)]
        m_after = M_suf[k + 1]
        k_R = searchsortedlast(t_inf_sec, Rk) + 1
        m_rec = k_R <= n_sec ? M_suf[k_R] : 0.0
        β_Rk = k_R <= n_sec ? β_bins[_bin_of(Rk)] : 0.0
        tb += (β_Rk * m_rec - β_Tk * m_after) / N

        μ_k = -tb / dot_H_at_inf[k]
        M_suf[k] = m_after + μ_k

        # Direct + indirect dwell adjoint for secondary host I0 + k
        D_bar[I0 + k] = (Rk < T ? w_bins[_bin_of(Rk)] : 0.0) + (β_Rk * m_rec) / N
    end

    # Direct + indirect dwell adjoint for founder hosts j = 1..I0
    @inbounds for j in 1:I0
        Rj = t_rec_all[j]
        k_R = n_sec > 0 ? (searchsortedlast(t_inf_sec, Rj) + 1) : 1
        m_rec = k_R <= n_sec ? M_suf[k_R] : 0.0
        β_Rj = k_R <= n_sec ? β_bins[_bin_of(Rj)] : 0.0
        D_bar[j] = (Rj < T ? w_bins[_bin_of(Rj)] : 0.0) + (β_Rj * m_rec) / N
    end

    # 5a. Log-transmission bin gradients via summation by parts:
    #     ∂ℓ/∂η_m = (β_m / N) * ∑_r M_suf[r] * ΔE_{r, m}
    @inbounds for idx_s in eachindex(seg_k)
        rk = seg_k[idx_s]
        rk <= n_sec || continue
        bm = seg_bin[idx_s]
        grad[bm] += (β_bins[bm] / N) * M_suf[rk] * seg_val[idx_s]
    end

    # 5b. Rényi spacing latent gradients: ∂ℓ/∂z_{Q, r} = -(M_suf[r] / (S0 - r + 1)) * dE/dz_Q[r]
    if post.infer_latents
        @inbounds for r in 1:n_sec
            grad[post.n_global + r] += -(M_suf[r] / Float64(S0 - r + 1)) * dE_dzQ[r]
        end
    end

    # 5c. Dwell parameter + dwell latent gradients
    g_lsc = 0.0; g_lsh = 0.0
    @inbounds for j in 1:(I0 + n_sec)
        db = D_bar[j]
        db == 0.0 && continue
        g_lsc += db * dD_lsc[j]
        g_lsh += db * dD_lsh[j]
        if post.infer_latents && post.family !== :dirac
            grad[post.n_global + post.n_zQ + j] += db * dD_z[j]
        end
    end
    post.infer_scale && (grad[idx_sc] += g_lsc)
    post.infer_shape && (grad[idx_sh] += g_lsh)

    return (logp = logp, grad = grad)
end

# ---------------------------------------------------------------------------
# 3. Diagnostics: Geyer IPS Effective Sample Size (ESS) & Split-R̂
# ---------------------------------------------------------------------------

"""
    effective_sample_size(x::AbstractVector{<:Real}) -> Float64

Geyer's initial monotone positive sequence (IMSE) effective sample size estimator for a
1D MCMC chain. Returns `NaN` when the chain is constant (zero variance) or contains
non-finite entries.
"""
function effective_sample_size(x::AbstractVector{<:Real})::Float64
    n = length(x)
    n <= 3 && return NaN
    xv = Float64.(x)
    all(isfinite, xv) || return NaN
    μ = sum(xv) / n
    xc = xv .- μ
    v0 = dot(xc, xc) / n
    (isfinite(v0) && v0 > 0.0) || return NaN

    max_lag = n - 2
    # Compute paired sums Γ_k = ρ_{2k} + ρ_{2k+1} until first non-positive pair (Geyer IMSE)
    τ = -1.0
    prev_Γ = Inf
    for k in 0:div(max_lag - 1, 2)
        lag1 = 2 * k
        lag2 = 2 * k + 1
        ρ1 = lag1 == 0 ? 1.0 : dot(view(xc, 1:(n - lag1)), view(xc, (lag1 + 1):n)) / (n * v0)
        ρ2 = dot(view(xc, 1:(n - lag2)), view(xc, (lag2 + 1):n)) / (n * v0)
        Γ = ρ1 + ρ2
        Γ <= 0.0 && break
        Γ = min(Γ, prev_Γ)
        prev_Γ = Γ
        τ += 2.0 * Γ
    end
    τ = max(1e-6, τ)
    return clamp(n / τ, 1.0, 2.0 * Float64(n))
end

function _classical_split_rhat_halves(halves::Vector{Vector{Float64}})::Float64
    m = length(halves)
    n = length(halves[1])
    # Exact elementwise constant-half detection (prevents IEEE averaging artifacts on fill(0.1, 6))
    all_halves_const = true
    for i in 1:m
        hv = halves[i]
        v0 = hv[1]
        @inbounds for j in 2:n
            if hv[j] != v0
                all_halves_const = false
                break
            end
        end
        !all_halves_const && break
    end
    if all_halves_const
        v_first = halves[1][1]
        all_identical = all(hv -> hv[1] == v_first, halves)
        return all_identical ? NaN : Inf
    end

    means = Float64[sum(hv) / n for hv in halves]
    vars = Vector{Float64}(undef, m)
    for i in 1:m
        hv = halves[i]
        v0 = hv[1]
        if all(==(v0), hv)
            vars[i] = 0.0
        else
            μ = means[i]
            s = 0.0
            @inbounds for v in hv
                d = v - μ
                s += d * d
            end
            vars[i] = s / (n - 1)
        end
    end
    W = sum(vars) / m
    μ_all = sum(means) / m
    B = (n / (m - 1)) * sum((μ - μ_all)^2 for μ in means)
    if W <= 0.0
        return B > 0.0 ? Inf : NaN
    end
    var_hat = ((n - 1) / n) * W + (1.0 / n) * B
    return sqrt(var_hat / W)
end

function _extract_split_halves(chains::AbstractVector{<:AbstractVector{<:Real}})
    isempty(chains) && throw(ArgumentError("At least one chain is required for split_rhat."))
    n_orig = length(chains[1])
    all(ch -> length(ch) == n_orig, chains) ||
        throw(ArgumentError("All chains passed to split_rhat must have equal length."))
    h = div(n_orig, 2)
    h >= 2 || throw(ArgumentError("Each chain must have length >= 4 for split_rhat."))
    halves = Vector{Vector{Float64}}()
    for ch in chains
        all(isfinite, ch) || return nothing
        # Drop central observation when n_orig is odd: 1:h and (n_orig - h + 1):n_orig
        push!(halves, Float64.(ch[1:h]))
        push!(halves, Float64.(ch[(n_orig - h + 1):n_orig]))
    end
    return halves
end

function _rank_normalize_halves(halves::Vector{Vector{Float64}})::Vector{Vector{Float64}}
    m = length(halves)
    h = length(halves[1])
    S = m * h
    pooled = Vector{Float64}(undef, S)
    pos = 1
    for i in 1:m
        hv = halves[i]
        @inbounds for j in 1:h
            pooled[pos] = hv[j]
            pos += 1
        end
    end
    perm = sortperm(pooled)
    ranks = Vector{Float64}(undef, S)
    idx = 1
    while idx <= S
        j = idx
        v = pooled[perm[idx]]
        while j < S && pooled[perm[j + 1]] == v
            j += 1
        end
        avg_r = 0.5 * (Float64(idx) + Float64(j))
        @inbounds for k in idx:j
            ranks[perm[k]] = avg_r
        end
        idx = j + 1
    end
    # Blom normal scores: Φ^{-1}((r - 3/8) / (S + 1/4)) (Vehtari et al. 2021)
    denom = Float64(S) + 0.25
    stdnorm = Normal(0.0, 1.0)
    out = [Vector{Float64}(undef, h) for _ in 1:m]
    pos = 1
    for i in 1:m
        hv = out[i]
        @inbounds for j in 1:h
            hv[j] = Float64(quantile(stdnorm, (ranks[pos] - 0.375) / denom))
            pos += 1
        end
    end
    return out
end

"""
    vehtari_rhat(chains::AbstractVector{<:AbstractVector{<:Real}}) -> (rhat, bulk_rhat, tail_rhat)

Rank-normalized folded split-`R̂` convergence diagnostic (Vehtari et al. 2021,
*Bayesian Analysis* 16(2):667–718). Splits each equal-length chain into two equal halves
(dropping the central draw on odd lengths), computes Blom rank-normalized split-`R̂` on
the raw draws (`bulk_rhat`) and on draws folded around the pooled median `|x - median(x)|`
(`tail_rhat`), and returns `rhat = max(bulk_rhat, tail_rhat)`.

Degeneracy guards: returns `Inf` when all split halves are individually constant (`W == 0`)
at differing values (`B > 0`), and `NaN` when all draws are identical (`W == B == 0`) or
any entry is non-finite. Throws `ArgumentError` if chain lengths differ or are `< 4`.
"""
function _vehtari_component_rhat(halves::Vector{Vector{Float64}})::Float64
    # Exact elementwise constant-half detection (scale-invariant; no raw-moment underflow)
    m = length(halves)
    n = length(halves[1])
    all_halves_const = true
    for i in 1:m
        hv = halves[i]
        v0 = hv[1]
        @inbounds for j in 2:n
            if hv[j] != v0
                all_halves_const = false
                break
            end
        end
        !all_halves_const && break
    end
    if all_halves_const
        v_first = halves[1][1]
        return all(hv -> hv[1] == v_first, halves) ? NaN : Inf
    end
    return _classical_split_rhat_halves(_rank_normalize_halves(halves))
end

function vehtari_rhat(chains::AbstractVector{<:AbstractVector{<:Real}})
    halves = _extract_split_halves(chains)
    halves === nothing && return (rhat = NaN, bulk_rhat = NaN, tail_rhat = NaN)

    bulk_rhat = _vehtari_component_rhat(halves)

    # Fold around central order statistics (a, b) of pooled split draws:
    # For odd S, a = b = median and folded distance is |v - a|.
    # For even S, v <= a ? (a - v) : (v - b) shifts every exact |v - (a+b)/2| by the
    # same constant -(b - a)/2 while preserving exact ties between central order statistics
    # without midpoint rounding error.
    m = length(halves); h = length(halves[1])
    pooled = Vector{Float64}(undef, m * h)
    pos = 1
    for i in 1:m, j in 1:h
        pooled[pos] = halves[i][j]
        pos += 1
    end
    sort!(pooled)
    S = length(pooled)
    a_med = isodd(S) ? pooled[(S + 1) >>> 1] : pooled[S >>> 1]
    b_med = isodd(S) ? a_med : pooled[(S >>> 1) + 1]

    folded = [Float64[v <= a_med ? (a_med - v) : (v >= b_med ? (v - b_med) : 0.0) for v in hv] for hv in halves]
    tail_rhat = _vehtari_component_rhat(folded)

    rhat = if isnan(bulk_rhat)
        NaN
    elseif isinf(bulk_rhat) || isinf(tail_rhat)
        Inf
    elseif isnan(tail_rhat)
        # Symmetric two-point chains (e.g. ±1 alternating) have constant folded distances
        bulk_rhat
    else
        max(bulk_rhat, tail_rhat)
    end
    return (rhat = rhat, bulk_rhat = bulk_rhat, tail_rhat = tail_rhat)
end

"""
    split_rhat(chains::AbstractVector{<:AbstractVector{<:Real}}; rank_normalize::Bool = false) -> Float64

Split-`R̂` convergence diagnostic splitting each equal-length chain into two equal halves
(dropping the central draw on odd lengths). When `rank_normalize = false` (default),
computes classical split-`R̂` (Brooks & Gelman 1998); when `rank_normalize = true`,
returns the Vehtari et al. (2021) rank-normalized folded `max(bulk_rhat, tail_rhat)`
(see [`vehtari_rhat`](@ref)). Returns `Inf` when `W == 0, B > 0` and `NaN` when
`W == B == 0` or any entry is non-finite. Throws `ArgumentError` if chain lengths differ.
"""
function split_rhat(chains::AbstractVector{<:AbstractVector{<:Real}};
                    rank_normalize::Bool = false)::Float64
    if rank_normalize
        return vehtari_rhat(chains).rhat
    end
    halves = _extract_split_halves(chains)
    halves === nothing && return NaN
    return _classical_split_rhat_halves(halves)
end

# ---------------------------------------------------------------------------
# 4. Self-Contained Dual-Averaging HMC, Multinomial NUTS & Adaptive RWMH
# ---------------------------------------------------------------------------

"""
    SellkeMCMCResult

Output of [`sellke_hmc`](@ref), [`sellke_nuts`](@ref), or [`sellke_rwmh`](@ref).
"""
struct SellkeMCMCResult
    method::Symbol
    samples::Matrix{Float64}        # n_samples × D
    logp::Vector{Float64}
    accept_rate::Float64
    step_size::Float64
    inv_mass::Vector{Float64}
    n_grad_evals::Int
    n_divergent::Int
    runtime_sec::Float64
    ess::Vector{Float64}
    ess_per_sec::Vector{Float64}
end

@inline function _leapfrog_step(target, q::Vector{Float64}, p::Vector{Float64},
                                g::Vector{Float64}, eps::Float64, inv_mass::Vector{Float64})
    D = length(q)
    p_new = Vector{Float64}(undef, D)
    q_new = Vector{Float64}(undef, D)
    @inbounds for i in 1:D
        pm = p[i] + 0.5 * eps * g[i]
        q_new[i] = q[i] + eps * inv_mass[i] * pm
        p_new[i] = pm
    end
    res = logdensity_and_gradient(target, q_new)
    if !isfinite(res.logp) || any(!isfinite, res.grad)
        return (q = q_new, p = p_new, logp = -Inf, grad = res.grad, ok = false)
    end
    @inbounds for i in 1:D
        p_new[i] += 0.5 * eps * res.grad[i]
    end
    return (q = q_new, p = p_new, logp = res.logp, grad = res.grad, ok = true)
end

@inline function _kinetic_energy(p::Vector{Float64}, inv_mass::Vector{Float64})::Float64
    acc = 0.0
    @inbounds for i in eachindex(p)
        acc += p[i] * p[i] * inv_mass[i]
    end
    return 0.5 * acc
end

function _find_reasonable_epsilon(target, q::Vector{Float64}, logp0::Float64,
                                  g0::Vector{Float64}, inv_mass::Vector{Float64},
                                  rng::AbstractRNG, grad_counter::Ref{Int})
    D = length(q)
    eps = 0.05
    p = Float64[randn(rng) / sqrt(inv_mass[i]) for i in 1:D]
    H0 = -logp0 + _kinetic_energy(p, inv_mass)
    lf = _leapfrog_step(target, q, p, g0, eps, inv_mass)
    grad_counter[] += 1
    H1 = lf.ok ? (-lf.logp + _kinetic_energy(lf.p, inv_mass)) : Inf
    a = (isfinite(H1) && (H0 - H1) > log(0.5)) ? 1.0 : -1.0
    for _ in 1:25
        if a > 0.0
            (isfinite(H1) && (H0 - H1) > log(0.5)) || break
            eps = min(2.0, eps * 2.0)
            eps >= 2.0 && break
        else
            (isfinite(H1) && (H0 - H1) > log(0.5)) && break
            eps = max(1e-5, eps * 0.5)
            eps <= 1e-5 && break
        end
        lf = _leapfrog_step(target, q, p, g0, eps, inv_mass)
        grad_counter[] += 1
        H1 = lf.ok ? (-lf.logp + _kinetic_energy(lf.p, inv_mass)) : Inf
    end
    return clamp(eps, 1e-4, 1.0)
end

"""
    sellke_hmc(target, q0; n_samples = 400, n_warmup = 200, n_leapfrog = 8,
               step_size = nothing, target_accept = 0.75, adapt_mass = true, seed = 1)

Dual-averaging Hamiltonian Monte Carlo with diagonal Welford mass-matrix adaptation
targeting any differentiable posterior implementing `logdensity_and_gradient(target, q)`.
"""
function sellke_hmc(target, q0::AbstractVector{<:Real};
                    n_samples::Int = 400,
                    n_warmup::Int = 200,
                    n_leapfrog::Int = 8,
                    step_size::Union{Nothing, Real} = nothing,
                    target_accept::Float64 = 0.75,
                    adapt_mass::Bool = true,
                    seed::Int = 1)
    t_start = time()
    D = length(q0)
    rng = Random.Xoshiro(UInt64(seed) ⊻ 0x243f6a8885a308d3)
    q = Float64.(collect(q0))
    cur = logdensity_and_gradient(target, q)
    isfinite(cur.logp) || throw(ArgumentError("Initial point q0 has non-finite log-density."))
    logp_cur = cur.logp
    g_cur = cur.grad
    inv_mass = ones(Float64, D)
    grad_counter = Ref(1)

    eps = step_size === nothing ? _find_reasonable_epsilon(target, q, logp_cur, g_cur, inv_mass, rng, grad_counter) : Float64(step_size)
    # Nesterov dual averaging state (with local restart counter `da_step`)
    μ_da = log(10.0 * eps)
    log_eps_bar = log(eps)
    H_da = 0.0
    da_step = 0
    γ_da = 0.05; t0_da = 10.0; κ_da = 0.75

    # Welford variance accumulator for diagonal mass adaptation
    w_n = 0; w_mean = zeros(Float64, D); w_m2 = zeros(Float64, D)
    mass_update_at = adapt_mass && n_warmup >= 40 ? div(3 * n_warmup, 4) : -1

    samples = Matrix{Float64}(undef, n_samples, D)
    logp_out = Vector{Float64}(undef, n_samples)
    acc_post = 0; n_div = 0

    total_iters = n_warmup + n_samples
    for it in 1:total_iters
        p0 = Float64[randn(rng) / sqrt(inv_mass[i]) for i in 1:D]
        H0 = -logp_cur + _kinetic_energy(p0, inv_mass)

        qt = copy(q); pt = copy(p0); gt = copy(g_cur); lp_t = logp_cur
        ok = true
        for _ in 1:n_leapfrog
            lf = _leapfrog_step(target, qt, pt, gt, eps, inv_mass)
            grad_counter[] += 1
            if !lf.ok
                ok = false; break
            end
            qt = lf.q; pt = lf.p; gt = lf.grad; lp_t = lf.logp
        end

        H1 = ok ? (-lp_t + _kinetic_energy(pt, inv_mass)) : Inf
        log_α = ok ? min(0.0, H0 - H1) : -Inf
        α = isfinite(log_α) ? exp(log_α) : 0.0
        divergent = !ok || (H1 - H0 > 1000.0)

        if isfinite(log_α) && log(rand(rng)) < log_α
            q = qt; logp_cur = lp_t; g_cur = gt
            it > n_warmup && (acc_post += 1)
        end
        if it > n_warmup
            divergent && (n_div += 1)
            @inbounds for d in 1:D; samples[it - n_warmup, d] = q[d]; end
            logp_out[it - n_warmup] = logp_cur
        else
            # Dual averaging update using local counter `da_step`
            if step_size === nothing
                da_step += 1
                m_da = Float64(da_step)
                w = 1.0 / (m_da + t0_da)
                H_da = (1.0 - w) * H_da + w * (target_accept - α)
                log_eps = clamp(μ_da - (sqrt(m_da) / γ_da) * H_da, log(1e-4), log(2.0))
                m_pow = m_da^(-κ_da)
                log_eps_bar = m_pow * log_eps + (1.0 - m_pow) * log_eps_bar
                eps = exp(log_eps)
            end
            # Welford diagonal variance estimation in middle of warmup
            if adapt_mass && it > div(n_warmup, 5) && it <= mass_update_at
                w_n += 1
                @inbounds for d in 1:D
                    δ = q[d] - w_mean[d]
                    w_mean[d] += δ / w_n
                    w_m2[d] += δ * (q[d] - w_mean[d])
                end
                if it == mass_update_at && w_n >= 10
                    @inbounds for d in 1:D
                        v = w_m2[d] / (w_n - 1)
                        inv_mass[d] = clamp((w_n / (w_n + 5.0)) * v + (5.0 / (w_n + 5.0)) * 1.0, 1e-3, 1e3)
                    end
                    if step_size === nothing
                        eps = _find_reasonable_epsilon(target, q, logp_cur, g_cur, inv_mass, rng, grad_counter)
                        μ_da = log(10.0 * eps); log_eps_bar = log(eps); H_da = 0.0; da_step = 0
                    end
                end
            end
            if it == n_warmup && step_size === nothing
                eps = exp(log_eps_bar)
            end
        end
    end

    elapsed = max(1e-6, time() - t_start)
    ess_vec = Float64[effective_sample_size(view(samples, :, d)) for d in 1:D]
    return SellkeMCMCResult(
        :hmc, samples, logp_out, acc_post / max(1, n_samples),
        eps, inv_mass, grad_counter[], n_div, elapsed, ess_vec, ess_vec ./ elapsed,
    )
end

@inline function _nuts_uturn(q_minus::Vector{Float64}, q_plus::Vector{Float64},
                             p_minus::Vector{Float64}, p_plus::Vector{Float64},
                             inv_mass::Vector{Float64})::Bool
    d1 = 0.0; d2 = 0.0
    @inbounds for i in eachindex(q_minus)
        dq = q_plus[i] - q_minus[i]
        d1 += dq * (inv_mass[i] * p_minus[i])
        d2 += dq * (inv_mass[i] * p_plus[i])
    end
    return (d1 < 0.0) || (d2 < 0.0)
end

function _nuts_build_tree(target, q::Vector{Float64}, p::Vector{Float64}, g::Vector{Float64},
                          H0::Float64, dir::Int, depth::Int, eps::Float64,
                          inv_mass::Vector{Float64}, rng::AbstractRNG, grad_counter::Ref{Int})
    if depth == 0
        lf = _leapfrog_step(target, q, p, g, dir * eps, inv_mass)
        grad_counter[] += 1
        if !lf.ok
            return (q_minus = q, p_minus = p, g_minus = g,
                    q_plus = q, p_plus = p, g_plus = g,
                    q_prop = q, logp_prop = -Inf, g_prop = g,
                    log_w = -Inf, valid = false, divergent = true,
                    sum_α = 0.0, n_α = 1)
        end
        H1 = -lf.logp + _kinetic_energy(lf.p, inv_mass)
        ΔH = H1 - H0
        # Keep finite large energy errors as a diagnostic flag without breaking root-invariant
        # trajectory admissibility (preserves exact detailed balance across energy cliffs!).
        fin = isfinite(ΔH)
        div_flag = !fin || ΔH > 1000.0
        α = fin ? min(1.0, exp(-ΔH)) : 0.0
        log_w = fin ? (-ΔH) : -Inf
        return (q_minus = lf.q, p_minus = lf.p, g_minus = lf.grad,
                q_plus = lf.q, p_plus = lf.p, g_plus = lf.grad,
                q_prop = lf.q, logp_prop = lf.logp, g_prop = lf.grad,
                log_w = log_w, valid = fin, divergent = div_flag,
                sum_α = α, n_α = 1)
    end

    t1 = _nuts_build_tree(target, q, p, g, H0, dir, depth - 1, eps, inv_mass, rng, grad_counter)
    if !t1.valid
        return t1
    end

    t2 = if dir == -1
        _nuts_build_tree(target, t1.q_minus, t1.p_minus, t1.g_minus, H0, dir, depth - 1, eps, inv_mass, rng, grad_counter)
    else
        _nuts_build_tree(target, t1.q_plus, t1.p_plus, t1.g_plus, H0, dir, depth - 1, eps, inv_mass, rng, grad_counter)
    end

    q_minus, p_minus, g_minus = dir == -1 ? (t2.q_minus, t2.p_minus, t2.g_minus) : (t1.q_minus, t1.p_minus, t1.g_minus)
    q_plus, p_plus, g_plus = dir == -1 ? (t1.q_plus, t1.p_plus, t1.g_plus) : (t2.q_plus, t2.p_plus, t2.g_plus)

    # Multinomial weight combination (Betancourt 2017)
    log_w_tot = if isfinite(t1.log_w) && isfinite(t2.log_w)
        m = max(t1.log_w, t2.log_w)
        m + log(exp(t1.log_w - m) + exp(t2.log_w - m))
    elseif isfinite(t1.log_w)
        t1.log_w
    else
        t2.log_w
    end

    take_t2 = isfinite(t2.log_w) && isfinite(log_w_tot) && (log(rand(rng)) < (t2.log_w - log_w_tot))
    q_prop, logp_prop, g_prop = take_t2 ? (t2.q_prop, t2.logp_prop, t2.g_prop) : (t1.q_prop, t1.logp_prop, t1.g_prop)
    valid = t2.valid && !_nuts_uturn(q_minus, q_plus, p_minus, p_plus, inv_mass)

    return (q_minus = q_minus, p_minus = p_minus, g_minus = g_minus,
            q_plus = q_plus, p_plus = p_plus, g_plus = g_plus,
            q_prop = q_prop, logp_prop = logp_prop, g_prop = g_prop,
            log_w = log_w_tot, valid = valid, divergent = t1.divergent || t2.divergent,
            sum_α = t1.sum_α + t2.sum_α, n_α = t1.n_α + t2.n_α)
end

"""
    sellke_nuts(target, q0; n_samples = 400, n_warmup = 200, max_tree_depth = 6,
                target_accept = 0.80, adapt_mass = true, seed = 1)

Hoffman–Gelman / Betancourt multinomial No-U-Turn Sampler (NUTS) with Nesterov
dual-averaging step-size adaptation and diagonal Welford mass-matrix warmup.
"""
function sellke_nuts(target, q0::AbstractVector{<:Real};
                     n_samples::Int = 400,
                     n_warmup::Int = 200,
                     max_tree_depth::Int = 6,
                     target_accept::Float64 = 0.80,
                     adapt_mass::Bool = true,
                     seed::Int = 1)
    t_start = time()
    D = length(q0)
    rng = Random.Xoshiro(UInt64(seed) ⊻ 0x9e3779b97f4a7c15)
    q = Float64.(collect(q0))
    cur = logdensity_and_gradient(target, q)
    isfinite(cur.logp) || throw(ArgumentError("Initial point q0 has non-finite log-density."))
    logp_cur = cur.logp; g_cur = cur.grad
    inv_mass = ones(Float64, D)
    grad_counter = Ref(1)

    eps = _find_reasonable_epsilon(target, q, logp_cur, g_cur, inv_mass, rng, grad_counter)
    μ_da = log(10.0 * eps); log_eps_bar = log(eps); H_da = 0.0; da_step = 0
    γ_da = 0.05; t0_da = 10.0; κ_da = 0.75

    w_n = 0; w_mean = zeros(Float64, D); w_m2 = zeros(Float64, D)
    mass_update_at = adapt_mass && n_warmup >= 40 ? div(3 * n_warmup, 4) : -1

    samples = Matrix{Float64}(undef, n_samples, D)
    logp_out = Vector{Float64}(undef, n_samples)
    α_post_sum = 0.0; n_div = 0

    for it in 1:(n_warmup + n_samples)
        p0 = Float64[randn(rng) / sqrt(inv_mass[i]) for i in 1:D]
        H0 = -logp_cur + _kinetic_energy(p0, inv_mass)

        q_minus = copy(q); p_minus = copy(p0); g_minus = copy(g_cur)
        q_plus = copy(q); p_plus = copy(p0); g_plus = copy(g_cur)
        log_w_cur = 0.0
        sum_α = 0.0; n_α = 0
        div_iter = false

        for depth in 0:(max_tree_depth - 1)
            dir = rand(rng) < 0.5 ? -1 : 1
            sub = if dir == -1
                _nuts_build_tree(target, q_minus, p_minus, g_minus, H0, dir, depth, eps, inv_mass, rng, grad_counter)
            else
                _nuts_build_tree(target, q_plus, p_plus, g_plus, H0, dir, depth, eps, inv_mass, rng, grad_counter)
            end
            sum_α += sub.sum_α; n_α += sub.n_α
            div_iter = div_iter || sub.divergent

            if sub.valid
                # Biased progressive transition (Betancourt 2017): accept new subtree with min(1, w_sub / w_cur)
                if isfinite(sub.log_w) && (log(rand(rng)) < min(0.0, sub.log_w - log_w_cur))
                    q = sub.q_prop; logp_cur = sub.logp_prop; g_cur = sub.g_prop
                end
                m = max(log_w_cur, sub.log_w)
                log_w_cur = m + log(exp(log_w_cur - m) + exp(sub.log_w - m))
                if dir == -1
                    q_minus = sub.q_minus; p_minus = sub.p_minus; g_minus = sub.g_minus
                else
                    q_plus = sub.q_plus; p_plus = sub.p_plus; g_plus = sub.g_plus
                end
                _nuts_uturn(q_minus, q_plus, p_minus, p_plus, inv_mass) && break
            else
                break
            end
        end

        α_mean = n_α > 0 ? (sum_α / n_α) : 0.0
        if it > n_warmup
            α_post_sum += α_mean
            div_iter && (n_div += 1)
            @inbounds for d in 1:D; samples[it - n_warmup, d] = q[d]; end
            logp_out[it - n_warmup] = logp_cur
        else
            da_step += 1
            m_da = Float64(da_step)
            w = 1.0 / (m_da + t0_da)
            H_da = (1.0 - w) * H_da + w * (target_accept - α_mean)
            log_eps = clamp(μ_da - (sqrt(m_da) / γ_da) * H_da, log(1e-4), log(2.0))
            m_pow = m_da^(-κ_da)
            log_eps_bar = m_pow * log_eps + (1.0 - m_pow) * log_eps_bar
            eps = exp(log_eps)

            if adapt_mass && it > div(n_warmup, 5) && it <= mass_update_at
                w_n += 1
                @inbounds for d in 1:D
                    δ = q[d] - w_mean[d]
                    w_mean[d] += δ / w_n
                    w_m2[d] += δ * (q[d] - w_mean[d])
                end
                if it == mass_update_at && w_n >= 10
                    @inbounds for d in 1:D
                        v = w_m2[d] / (w_n - 1)
                        inv_mass[d] = clamp((w_n / (w_n + 5.0)) * v + (5.0 / (w_n + 5.0)) * 1.0, 1e-3, 1e3)
                    end
                    eps = _find_reasonable_epsilon(target, q, logp_cur, g_cur, inv_mass, rng, grad_counter)
                    μ_da = log(10.0 * eps); log_eps_bar = log(eps); H_da = 0.0; da_step = 0
                end
            end
            if it == n_warmup
                eps = exp(log_eps_bar)
            end
        end
    end

    elapsed = max(1e-6, time() - t_start)
    ess_vec = Float64[effective_sample_size(view(samples, :, d)) for d in 1:D]
    return SellkeMCMCResult(
        :nuts, samples, logp_out, α_post_sum / max(1, n_samples),
        eps, inv_mass, grad_counter[], n_div, elapsed, ess_vec, ess_vec ./ elapsed,
    )
end

"""
    sellke_rwmh(target, q0; n_samples = 2000, n_warmup = 600, step_scale = nothing,
                target_accept = 0.234, seed = 1)

Adaptive Random-Walk Metropolis–Hastings baseline (Robbins–Monro scaling + diagonal
proposal variance adaptation) targeting the exact same posterior for head-to-head
ESS/s benchmarking against `sellke_hmc` and `sellke_nuts`.
"""
function sellke_rwmh(target, q0::AbstractVector{<:Real};
                     n_samples::Int = 2000,
                     n_warmup::Int = 600,
                     step_scale::Union{Nothing, Real} = nothing,
                     target_accept::Float64 = 0.234,
                     seed::Int = 1)
    t_start = time()
    D = length(q0)
    rng = Random.Xoshiro(UInt64(seed) ⊻ 0x6a09e667f3bcc908)
    q = Float64.(collect(q0))
    logp_cur = logdensity_and_gradient(target, q).logp
    isfinite(logp_cur) || throw(ArgumentError("Initial point q0 has non-finite log-density."))
    n_evals = 1

    log_scale = log(step_scale === nothing ? (2.38 / sqrt(Float64(D))) : Float64(step_scale))
    diag_sd = ones(Float64, D)
    w_n = 0; w_mean = zeros(Float64, D); w_m2 = zeros(Float64, D)
    var_update_at = n_warmup >= 50 ? div(3 * n_warmup, 4) : -1

    samples = Matrix{Float64}(undef, n_samples, D)
    logp_out = Vector{Float64}(undef, n_samples)
    acc_post = 0
    q_prop = Vector{Float64}(undef, D)

    for it in 1:(n_warmup + n_samples)
        sc = exp(log_scale)
        @inbounds for d in 1:D
            q_prop[d] = q[d] + sc * diag_sd[d] * randn(rng)
        end
        lp_prop = logdensity_and_gradient(target, q_prop).logp
        n_evals += 1
        α = isfinite(lp_prop) ? min(1.0, exp(min(0.0, lp_prop - logp_cur))) : 0.0
        if isfinite(lp_prop) && log(rand(rng)) < (lp_prop - logp_cur)
            @inbounds copyto!(q, q_prop)
            logp_cur = lp_prop
            it > n_warmup && (acc_post += 1)
        end

        if it > n_warmup
            @inbounds for d in 1:D; samples[it - n_warmup, d] = q[d]; end
            logp_out[it - n_warmup] = logp_cur
        else
            γ_rm = 1.0 / (Float64(it) + 10.0)^0.6
            log_scale = clamp(log_scale + γ_rm * (α - target_accept), log(1e-4), log(5.0))
            if it > div(n_warmup, 5) && it <= var_update_at
                w_n += 1
                @inbounds for d in 1:D
                    δ = q[d] - w_mean[d]
                    w_mean[d] += δ / w_n
                    w_m2[d] += δ * (q[d] - w_mean[d])
                end
                if it == var_update_at && w_n >= 10
                    @inbounds for d in 1:D
                        v = w_m2[d] / (w_n - 1)
                        diag_sd[d] = sqrt(clamp((w_n / (w_n + 5.0)) * v + (5.0 / (w_n + 5.0)) * 1.0, 1e-4, 1e2))
                    end
                end
            end
        end
    end

    elapsed = max(1e-6, time() - t_start)
    ess_vec = Float64[effective_sample_size(view(samples, :, d)) for d in 1:D]
    return SellkeMCMCResult(
        :rwmh, samples, logp_out, acc_post / max(1, n_samples),
        exp(log_scale), diag_sd .^ 2, n_evals, 0, elapsed, ess_vec, ess_vec ./ elapsed,
    )
end

# ---------------------------------------------------------------------------
# 5. Pathwise Gaussian Variational Inference (`sellke_advi` & `sellke_network_abm_advi`)
# ---------------------------------------------------------------------------

"""
    SellkeADVIResult

Output of [`sellke_advi`](@ref) (mean-field or full-rank Gaussian variational inference).
"""
struct SellkeADVIResult
    mode::Symbol
    μ::Vector{Float64}
    L::Matrix{Float64}          # lower-triangular Cholesky factor (diagonal for :meanfield)
    sd::Vector{Float64}         # marginal posterior standard deviations
    elbo_trace::Vector{Float64}
    n_invalid::Int              # number of non-finite draws encountered (0 for smooth unconstrained targets)
    runtime_sec::Float64
end

"""
    sellke_advi(target, q0; mode = :meanfield, n_iters = 300, n_mc = 4,
                lr = 0.03, init_log_sd = -1.5, seed = 1)

Automatic Differentiation Variational Inference (ADVI; Kucukelbir et al. 2017) with
exact reparameterization gradients and closed-form Gaussian entropy gradient, supporting
both `:meanfield` (diagonal covariance) and `:fullrank` (lower-triangular Cholesky `L`
capturing posterior correlations such as the `(log β, log scale, log shape)` ridge!).
"""
function sellke_advi(target, q0::AbstractVector{<:Real};
                     mode::Symbol = :meanfield,
                     n_iters::Int = 300,
                     n_mc::Int = 4,
                     lr::Float64 = 0.03,
                     init_log_sd::Float64 = -1.5,
                     seed::Int = 1)
    mode in (:meanfield, :fullrank) || throw(ArgumentError("mode must be :meanfield or :fullrank."))
    t_start = time()
    D = length(q0)
    rng = Random.Xoshiro(UInt64(seed) ⊻ 0xbb67ae8584caa73b)

    μ = Float64.(collect(q0))
    log_diag = fill(init_log_sd, D)
    L_strict = zeros(Float64, D, D)  # strictly lower triangular entries (i > j)

    # Adam states
    m_μ = zeros(D); v_μ = zeros(D)
    m_ld = zeros(D); v_ld = zeros(D)
    m_Ls = zeros(D, D); v_Ls = zeros(D, D)
    b1 = 0.9; b2 = 0.999; eps_a = 1e-8

    elbo_trace = Vector{Float64}(undef, n_iters)
    const_ent = 0.5 * D * (1.0 + log(2.0 * pi))
    n_invalid_total = 0

    for it in 1:n_iters
        g_μ = zeros(Float64, D)
        g_ld = zeros(Float64, D)
        g_Ls = zeros(Float64, D, D)
        diag_L = exp.(log_diag)

        lp_acc = 0.0
        n_valid = 0
        for _ in 1:n_mc
            ε = Float64[randn(rng) for _ in 1:D]
            q = Vector{Float64}(undef, D)
            @inbounds for i in 1:D
                s = μ[i] + diag_L[i] * ε[i]
                if mode === :fullrank
                    for j in 1:(i - 1)
                        s += L_strict[i, j] * ε[j]
                    end
                end
                q[i] = s
            end
            res = logdensity_and_gradient(target, q)
            if isfinite(res.logp) && all(isfinite, res.grad)
                n_valid += 1
                lp_acc += res.logp
                @inbounds for i in 1:D
                    gi = res.grad[i]
                    g_μ[i] += gi
                    g_ld[i] += gi * diag_L[i] * ε[i]
                    if mode === :fullrank
                        for j in 1:(i - 1)
                            g_Ls[i, j] += gi * ε[j]
                        end
                    end
                end
            else
                n_invalid_total += 1
            end
        end

        entropy = const_ent + sum(log_diag)
        if n_valid == 0
            elbo_trace[it] = -Inf
            continue
        end
        elbo_trace[it] = lp_acc / n_valid + entropy

        inv_nv = 1.0 / n_valid
        # Ascent on ELBO (add closed-form entropy gradient +1 w.r.t. log_diag[i])
        g_μ .*= inv_nv
        g_ld .*= inv_nv
        g_ld .+= 1.0
        # Clip extreme gradients for stability on sharp posterior tails
        gnorm = sqrt(dot(g_μ, g_μ) + dot(g_ld, g_ld) + (mode === :fullrank ? sum(abs2, g_Ls) * inv_nv * inv_nv : 0.0))
        clip = gnorm > 50.0 ? (50.0 / gnorm) : 1.0

        @inbounds for i in 1:D
            gu = clip * g_μ[i]
            m_μ[i] = b1 * m_μ[i] + (1.0 - b1) * gu
            v_μ[i] = b2 * v_μ[i] + (1.0 - b2) * gu * gu
            μ[i] += lr * (m_μ[i] / (1.0 - b1^it)) / (sqrt(v_μ[i] / (1.0 - b2^it)) + eps_a)

            gd = clip * g_ld[i]
            m_ld[i] = b1 * m_ld[i] + (1.0 - b1) * gd
            v_ld[i] = b2 * v_ld[i] + (1.0 - b2) * gd * gd
            log_diag[i] = clamp(log_diag[i] + lr * (m_ld[i] / (1.0 - b1^it)) / (sqrt(v_ld[i] / (1.0 - b2^it)) + eps_a), -6.0, 2.5)
        end
        if mode === :fullrank
            @inbounds for i in 2:D, j in 1:(i - 1)
                gl = clip * g_Ls[i, j] * inv_nv
                m_Ls[i, j] = b1 * m_Ls[i, j] + (1.0 - b1) * gl
                v_Ls[i, j] = b2 * v_Ls[i, j] + (1.0 - b2) * gl * gl
                L_strict[i, j] = clamp(L_strict[i, j] + lr * (m_Ls[i, j] / (1.0 - b1^it)) / (sqrt(v_Ls[i, j] / (1.0 - b2^it)) + eps_a), -4.0, 4.0)
            end
        end
    end

    L_full = copy(L_strict)
    @inbounds for i in 1:D
        L_full[i, i] = exp(log_diag[i])
    end
    sd = Float64[sqrt(sum(L_full[i, j]^2 for j in 1:i)) for i in 1:D]
    return SellkeADVIResult(mode, μ, L_full, sd, elbo_trace, n_invalid_total, max(1e-6, time() - t_start))
end

"""
    sellke_network_abm_advi(adj, founders, T, y_area_obs, obs_σ;
                            family = :weibull, fixed_scale = 3.5, fixed_shape = 2.2,
                            prior_log_β = (log(0.35), 1.0), λ_ext = 0.0,
                            n_iters = 60, n_mc_sim = 64, lr = 0.06,
                            use_plateau_flux = true, grad_clip = nothing, seed = 1)

Generalized variational inference (GVI / moment-matched ELBO) for a cyclic-network
continuous-time Sellke ABM at **zero background hazard (`λ_ext = 0.0`)**, where
standard pathwise VI collapses due to extinction plateaus!
Targets the unrestricted log-Gaussian generalized posterior
`log π(log β | y) ∝ -0.5 * ((E[A_T(β)] - y_area_obs) / obs_σ)^2 + log p(log β)`
using independent Monte Carlo batches for unbiased likelihood-product estimation
`E[(y - Â₁)(y - Â₂)] = (y - E[A])²` and unbiased gradient-product estimation
`E[(y - Â₁) ĝ₂] = (y - E[A]) dE[A]/d log β` via `network_saltation_plateau_gradient`
(when `use_plateau_flux = true`) versus biased saltation IPA alone (when `false`).
"""
function sellke_network_abm_advi(adj::Vector{Vector{Int}}, founders::Vector{Int},
                                 T::Real, y_area_obs::Real, obs_σ::Real;
                                 family::Symbol = :weibull,
                                 fixed_scale::Real = 3.5, fixed_shape::Real = 2.2,
                                 prior_log_β::Tuple{Real, Real} = (log(0.35), 1.0),
                                 λ_ext::Real = 0.0,
                                 n_iters::Int = 60, n_mc_sim::Int = 64,
                                 lr::Float64 = 0.06,
                                 use_plateau_flux::Bool = true,
                                 grad_clip::Union{Nothing, Real} = nothing,
                                 seed::Int = 1)
    t_start = time()
    Tf = Float64(T); y_obs = Float64(y_area_obs); σ_obs = Float64(obs_σ)
    μ0, σ0 = Float64(prior_log_β[1]), Float64(prior_log_β[2])
    rng = Random.Xoshiro(UInt64(seed) ⊻ 0x3c6ef372fe94f82b)

    μ = μ0
    log_sd = -1.2
    m_μ = 0.0; v_μ = 0.0; m_ld = 0.0; v_ld = 0.0
    b1 = 0.9; b2 = 0.999; eps_a = 1e-8
    elbo_trace = Vector{Float64}(undef, n_iters)

    for it in 1:n_iters
        sd = exp(log_sd)
        # Antithetic pair (ε, -ε) for lower-variance unrestricted variational reparameterization
        ε = randn(rng)
        g_μ = -(μ - μ0) / (σ0 * σ0)
        g_ld = 1.0 - (sd * sd) / (σ0 * σ0)
        lp_lik_sum = 0.0
        for sgn in (1.0, -1.0)
            es = sgn * ε
            log_β = μ + sd * es
            β = exp(log_β)
            abm = NetworkSellkeABM(adj, founders, β, [0.0], [0.0, Tf]; λ_ext = λ_ext)
            # Two independent Monte Carlo estimates prevent BOTH product-of-noise gradient bias
            # AND Var(m̂)/(2σ²) ELBO estimation bias!
            r_val = network_saltation_plateau_gradient(abm, family, fixed_scale, fixed_shape;
                                                       objective = :area_T, n_samples = n_mc_sim,
                                                       seed = seed * 1000 + 4 * it + (sgn > 0 ? 1 : 2))
            r_grd = network_saltation_plateau_gradient(abm, family, fixed_scale, fixed_shape;
                                                       objective = :area_T, n_samples = n_mc_sim,
                                                       seed = seed * 1000 + 4 * it + (sgn > 0 ? 3 : 4))
            # Note: β_eff = β * (1 - u_1), so ∂/∂log_β = β * ∂/∂β = -∂/∂u_1 at u_1 = 0!
            dA_dlogβ = use_plateau_flux ? (-r_grd.grad_u[1]) : (-r_grd.ipa_u[1])

            res1 = y_obs - r_val.val_mean
            res2 = y_obs - r_grd.val_mean
            # Unbiased independent-product likelihood estimator: E[-0.5 * res1 * res2 / σ²] = -0.5*(y - E[A])²/σ²
            lp_lik_sum += -0.5 * (res1 * res2) / (σ_obs * σ_obs)
            g_lik = (res1 / (σ_obs * σ_obs)) * dA_dlogβ
            g_μ += 0.5 * g_lik
            g_ld += 0.5 * g_lik * sd * es
        end
        # Closed-form -KL(N(μ, sd²) || N(μ0, σ0²)) (zero Monte Carlo variance & zero cancellation on prior!)
        neg_kl = -0.5 * (((μ - μ0)^2 + sd * sd) / (σ0 * σ0) - 1.0) + log_sd - log(σ0)
        elbo_trace[it] = 0.5 * lp_lik_sum + neg_kl

        if grad_clip !== nothing
            gc = Float64(grad_clip)
            g_μ = clamp(g_μ, -gc, gc)
            g_ld = clamp(g_ld, -gc, gc)
        end
        m_μ = b1 * m_μ + (1.0 - b1) * g_μ
        v_μ = b2 * v_μ + (1.0 - b2) * g_μ * g_μ
        μ += lr * (m_μ / (1.0 - b1^it)) / (sqrt(v_μ / (1.0 - b2^it)) + eps_a)

        m_ld = b1 * m_ld + (1.0 - b1) * g_ld
        v_ld = b2 * v_ld + (1.0 - b2) * g_ld * g_ld
        log_sd = clamp(log_sd + lr * (m_ld / (1.0 - b1^it)) / (sqrt(v_ld / (1.0 - b2^it)) + eps_a), -4.5, 1.5)
    end

    sd_out = exp(log_sd)
    return SellkeADVIResult(:meanfield, [μ], reshape([sd_out], 1, 1), [sd_out], elbo_trace, 0, max(1e-6, time() - t_start))
end
