# ===========================================================================
# Exact Smooth Gradient-Based Bayesian Inference for Time-Series Epidemics
# (Sellke.Experimental)
#
# Extends Sellke threshold marginalization from final outbreak sizes to cases
# observed over time in two complementary, globally smooth settings:
#
#   1. Time-Indexed Sellke Bridge (`SellkeTimeIndexedBridgePosterior`):
#      For discrete surveillance intervals [t_{m-1}, t_m) (daily/weekly counts
#      or generation chains), integrates out all S_0 resistance thresholds
#      analytically on every step via the memoryless Binomial Sellke step
#      C_m | S_{m-1}, ΔH_m ~ Binomial(S_{m-1}, 1 - exp(-ΔH_m)):
#        - Exact daily/interval incidence (`obs_model = :exact`) with arbitrary
#          positive lags L_max >= 1, learnable smooth Gamma or Weibull
#          generation-interval kernels (log-space stabilized for tiny tail
#          weights), and constant or time-varying β_1..β_K in O(K L_max) time.
#        - Imperfectly reported generation chains (`obs_model ∈ (:binomial,
#          :poisson, :negbin)`, `kernel = :single_lag`) via an exact unpruned
#          log-space forward-backward (Baum–Welch) HMM Sellke bridge over
#          (S_m, I_m) integrating out both all S_0 thresholds and all unobserved
#          true counts I_1..I_K in O(K S_0^3) time without probability underflow.
#
#   2. Smooth-Shedding Continuous-Time Sellke Likelihood (`SellkeSmoothHazardPosterior`):
#      For observed individual removal/recovery times R_1..R_n (anonymous
#      secondary removals ordered or labeled consistently, with explicit
#      known founder infection times `founder_infection_times` matching
#      `simulate_smooth_hazard_outbreak`, or optional unknown founder times):
#        - Integrates out all S_0 - n_sec escape thresholds analytically on
#          [t0, T_end], subtracting pre-origin endogenous exposure when any
#          founder starts before risk origin t0.
#        - Enforces infection ascertainment within (t0, T_end] (with eventual
#          removals allowed after T_end), yielding an exact normalized joint
#          continuous-time density.
#        - Replaces discontinuous boxcar infectiousness with the strictly causal
#          Beta(3,3) shedding kernel ψ(u) = 30 u^2 (1 - u)^2 (conserving exact
#          total infectiousness D_k), eliminating step jumps and recovery-order
#          kinks while using non-centered Weibull (`erfcx`) and exact
#          cancelled-density analytic Gamma transforms.
# ===========================================================================

# ---------------------------------------------------------------------------
# 0. Log-Space Numerical Helpers
# ---------------------------------------------------------------------------

const _TS_LOG2 = log(2.0)

"""
    _ts_log1mexp(x::Float64) -> Float64

Accurate computation of `log(1 - exp(-x))` for `x > 0`.
"""
@inline function _ts_log1mexp(x::Float64)::Float64
    return x <= _TS_LOG2 ? log(-expm1(-x)) : log1p(-exp(-x))
end

"""
    _ts_dlog1mexp(x::Float64) -> Float64

Exact derivative `d/dx log(1 - exp(-x)) = 1 / expm1(x)` for `x > 0`.
"""
@inline function _ts_dlog1mexp(x::Float64)::Float64
    return x > 700.0 ? 0.0 : (1.0 / expm1(x))
end

@inline function _ts_logbinomial(n::Int, k::Int)::Float64
    (k < 0 || k > n) && return -Inf
    return loggamma(Float64(n + 1)) - loggamma(Float64(k + 1)) - loggamma(Float64(n - k + 1))
end

@inline function _ts_logaddexp(a::Float64, b::Float64)::Float64
    a == -Inf && return b
    b == -Inf && return a
    return a >= b ? (a + log1p(exp(b - a))) : (b + log1p(exp(a - b)))
end

@inline function _ts_logit_logprobs(η::Float64)
    if η >= 0.0
        e = exp(-η)
        sp = log1p(e)
        return (ρ = 1.0 / (1.0 + e), log_ρ = -sp, log_1mρ = -η - sp)
    else
        e = exp(η)
        sp = log1p(e)
        return (ρ = e / (1.0 + e), log_ρ = η - sp, log_1mρ = -sp)
    end
end

# ---------------------------------------------------------------------------
# 1. Smooth Discrete Generation-Interval Kernels & Pullbacks (Log-Space Safe)
# ---------------------------------------------------------------------------

"""
    _discrete_gen_kernel_and_dlog(kernel, L_max, dt, scale, shape)

Returns normalized positive weights `w` (`sum(w) == 1`), exact log-weights
`log_w` (never underflowing to `-Inf` for valid positive weights), and exact
log-unnormalized sensitivities `(dlog_scale, dlog_shape)` for reverse-mode
softmax pullback.
"""
function _discrete_gen_kernel_and_dlog(kernel::Symbol, L_max::Int, dt::Float64,
                                       scale::Float64, shape::Float64)
    if kernel === :single_lag
        return (w = Float64[1.0], log_w = Float64[0.0],
                dlog_scale = Float64[0.0], dlog_shape = Float64[0.0])
    elseif kernel === :gamma
        log_u = Vector{Float64}(undef, L_max)
        dlog_sc = Vector{Float64}(undef, L_max)
        dlog_sh = Vector{Float64}(undef, L_max)
        inv_sc = 1.0 / scale
        @inbounds for l in 1:L_max
            a = (Float64(l) - 0.5) * dt
            la = log(a)
            log_u[l] = (shape - 1.0) * la - a * inv_sc
            dlog_sc[l] = a * inv_sc
            dlog_sh[l] = shape * la
        end
        m = maximum(log_u)
        if !isfinite(m)
            return (w = fill(NaN, L_max), log_w = fill(NaN, L_max),
                    dlog_scale = fill(NaN, L_max), dlog_shape = fill(NaN, L_max))
        end
        s = 0.0
        @inbounds for l in 1:L_max
            s += exp(log_u[l] - m)
        end
        logZ = m + log(s)
        log_w = Vector{Float64}(undef, L_max)
        w = Vector{Float64}(undef, L_max)
        @inbounds for l in 1:L_max
            lw = log_u[l] - logZ
            log_w[l] = lw
            w[l] = exp(lw)
        end
        return (w = w, log_w = log_w, dlog_scale = dlog_sc, dlog_shape = dlog_sh)
    elseif kernel === :weibull
        log_u = Vector{Float64}(undef, L_max)
        dlog_sc = Vector{Float64}(undef, L_max)
        dlog_sh = Vector{Float64}(undef, L_max)
        inv_sc = 1.0 / scale
        @inbounds for l in 1:L_max
            t0 = Float64(l - 1) * dt
            t1 = Float64(l) * dt
            r1 = t1 * inv_sc
            lr1 = log(r1)
            h1 = exp(shape * lr1)
            dh1_sc = -shape * h1
            dh1_sh = shape * h1 * lr1
            if l == 1
                h0 = 0.0
                dh0_sc = 0.0
                dh0_sh = 0.0
            else
                r0 = t0 * inv_sc
                lr0 = log(r0)
                h0 = exp(shape * lr0)
                dh0_sc = -shape * h0
                dh0_sh = shape * h0 * lr0
            end
            dh = h1 - h0
            if !(isfinite(h0) && isfinite(h1) && dh > 0.0)
                return (w = fill(NaN, L_max), log_w = fill(NaN, L_max),
                        dlog_scale = fill(NaN, L_max), dlog_shape = fill(NaN, L_max))
            end
            log_u[l] = -h0 + _ts_log1mexp(dh)
            fac = _ts_dlog1mexp(dh)
            dlog_sc[l] = -dh0_sc + fac * (dh1_sc - dh0_sc)
            dlog_sh[l] = -dh0_sh + fac * (dh1_sh - dh0_sh)
        end
        m = maximum(log_u)
        if !isfinite(m)
            return (w = fill(NaN, L_max), log_w = fill(NaN, L_max),
                    dlog_scale = fill(NaN, L_max), dlog_shape = fill(NaN, L_max))
        end
        s = 0.0
        @inbounds for l in 1:L_max
            s += exp(log_u[l] - m)
        end
        logZ = m + log(s)
        log_w = Vector{Float64}(undef, L_max)
        w = Vector{Float64}(undef, L_max)
        @inbounds for l in 1:L_max
            lw = log_u[l] - logZ
            log_w[l] = lw
            w[l] = exp(lw)
        end
        return (w = w, log_w = log_w, dlog_scale = dlog_sc, dlog_shape = dlog_sh)
    else
        throw(ArgumentError("Unsupported kernel `:$kernel`; use `:gamma`, `:weibull`, or `:single_lag`."))
    end
end

# ---------------------------------------------------------------------------
# 2. Approach 1: Time-Indexed Threshold-Marginalized Sellke Bridge
# ---------------------------------------------------------------------------

"""
    TimeSeriesOutbreak(S0::Int, I0::Int, y_obs::Vector{Int}; dt::Float64 = 1.0)

Observed discrete-interval case counts `y_obs[1:K]` for a closed population with
`S0` initial susceptibles and `I0` index cases at interval `0` (bin width `dt > 0`).
"""
struct TimeSeriesOutbreak
    S0::Int
    I0::Int
    y_obs::Vector{Int}
    dt::Float64
    function TimeSeriesOutbreak(S0::Int, I0::Int, y_obs::AbstractVector{<:Integer}; dt::Real = 1.0)
        S0 >= 1 || throw(ArgumentError("S0 must be >= 1."))
        I0 >= 1 || throw(ArgumentError("I0 must be >= 1."))
        !isempty(y_obs) || throw(ArgumentError("y_obs must be non-empty."))
        ys = Int.(y_obs)
        all(y -> y >= 0, ys) || throw(ArgumentError("All observed counts must be >= 0."))
        dtf = Float64(dt)
        (isfinite(dtf) && dtf > 0.0) || throw(ArgumentError("dt must be finite and > 0."))
        return new(S0, I0, ys, dtf)
    end
end

"""
    SellkeTimeIndexedBridgePosterior(outbreaks; ...)

Exact globally `C^∞` threshold-marginalized Bayesian posterior for discrete-interval
epidemic incidence time series:
- `obs_model = :exact` (any `kernel ∈ (:gamma, :weibull, :single_lag)` and `L_max >= 1`):
  analytically integrates out all `S_0` Sellke resistance thresholds on every step in
  `O(K L_max)` time per outbreak (with log-space tail protection when `exp(log_w)`
  underflows).
- `obs_model ∈ (:binomial, :poisson, :negbin)` with `kernel = :single_lag`:
  runs an exact unpruned log-space forward-backward (Baum–Welch) HMM Sellke bridge
  over `(S_m, I_m)` that analytically integrates out both all `S_0` resistance
  thresholds and all unobserved true counts `I_1..I_K` in `O(K S_0^3)` time per
  outbreak without probability underflow.

Note: because the discrete generation-interval kernel `w` is normalized (`sum(w) = 1`),
`β_m` represents the total transmission multiplier per case distributed across lags
`1..L_max` (effective reproduction number `R_t = β_m` when `S ≈ N`).
"""
struct SellkeTimeIndexedBridgePosterior <: AbstractSellkePosterior
    outbreaks::Vector{TimeSeriesOutbreak}
    kernel::Symbol
    L_max::Int
    obs_model::Symbol
    time_varying::Bool
    n_beta::Int
    infer_kernel_scale::Bool
    infer_kernel_shape::Bool
    infer_rho::Bool
    fixed_kernel_scale::Float64
    fixed_kernel_shape::Float64
    fixed_rho::Float64
    λ_ext::Float64
    obs_bg::Float64
    obs_disp::Float64
    prior_log_β::Tuple{Float64, Float64}
    prior_rw_sd::Float64
    prior_log_scale::Tuple{Float64, Float64}
    prior_log_shape::Tuple{Float64, Float64}
    prior_rho_beta::Tuple{Float64, Float64}
    function SellkeTimeIndexedBridgePosterior(
        outbreaks::Union{TimeSeriesOutbreak, AbstractVector{TimeSeriesOutbreak}};
        kernel::Symbol = :gamma,
        L_max::Int = kernel === :single_lag ? 1 : 14,
        obs_model::Symbol = :exact,
        time_varying::Bool = false,
        infer_kernel_scale::Bool = false,
        infer_kernel_shape::Bool = false,
        infer_rho::Bool = (obs_model !== :exact),
        fixed_kernel_scale::Real = 2.0,
        fixed_kernel_shape::Real = 2.5,
        fixed_rho::Real = 0.8,
        λ_ext::Real = 0.0,
        obs_bg::Real = 0.05,
        obs_disp::Real = 10.0,
        prior_log_β::Tuple{Real, Real} = (log(2.0), 1.5),
        prior_rw_sd::Real = 0.35,
        prior_log_scale::Tuple{Real, Real} = (log(2.0), 0.8),
        prior_log_shape::Tuple{Real, Real} = (log(2.5), 0.8),
        prior_rho_beta::Tuple{Real, Real} = (3.0, 2.0),
    )
        obs_vec = outbreaks isa TimeSeriesOutbreak ? [outbreaks] : collect(outbreaks)
        !isempty(obs_vec) || throw(ArgumentError("Need at least one TimeSeriesOutbreak."))
        kernel in (:gamma, :weibull, :single_lag) ||
            throw(ArgumentError("kernel must be :gamma, :weibull, or :single_lag."))
        obs_model in (:exact, :binomial, :poisson, :negbin) ||
            throw(ArgumentError("obs_model must be :exact, :binomial, :poisson, or :negbin."))
        Lm = kernel === :single_lag ? 1 : L_max
        Lm >= 1 || throw(ArgumentError("L_max must be >= 1."))
        if obs_model !== :exact
            kernel === :single_lag ||
                throw(ArgumentError("Imperfect reporting HMM bridge requires `kernel = :single_lag` (exact Markovian (S_m, I_m) state space)."))
        else
            for ob in obs_vec
                sum(ob.y_obs) <= ob.S0 ||
                    throw(ArgumentError("For obs_model = :exact, sum(y_obs) = $(sum(ob.y_obs)) exceeds S0 = $(ob.S0)."))
            end
        end
        if obs_model === :binomial
            for ob in obs_vec
                sum(ob.y_obs) <= ob.S0 ||
                    throw(ArgumentError("For obs_model = :binomial, total reported cases $(sum(ob.y_obs)) exceed S0 = $(ob.S0)."))
            end
        end
        if time_varying
            K0 = length(obs_vec[1].y_obs)
            all(ob -> length(ob.y_obs) == K0, obs_vec) ||
                throw(ArgumentError("All outbreaks must share the same length K when time_varying = true."))
            n_beta = K0
        else
            n_beta = 1
        end
        inf_sc = (kernel === :single_lag || Lm == 1) ? false : infer_kernel_scale
        inf_sh = (kernel === :single_lag || Lm == 1) ? false : infer_kernel_shape
        inf_r = obs_model === :exact ? false : infer_rho

        fsc = Float64(fixed_kernel_scale); fsh = Float64(fixed_kernel_shape); frho = Float64(fixed_rho)
        lext = Float64(λ_ext); obg = Float64(obs_bg); odisp = Float64(obs_disp)
        fsc > 0.0 && isfinite(fsc) || throw(ArgumentError("fixed_kernel_scale must be finite and > 0."))
        fsh > 0.0 && isfinite(fsh) || throw(ArgumentError("fixed_kernel_shape must be finite and > 0."))
        (0.0 < frho < 1.0) || throw(ArgumentError("fixed_rho must lie in (0, 1)."))
        lext >= 0.0 && isfinite(lext) || throw(ArgumentError("λ_ext must be finite and >= 0."))
        obg > 0.0 && isfinite(obg) || throw(ArgumentError("obs_bg must be finite and > 0."))
        odisp > 0.0 && isfinite(odisp) || throw(ArgumentError("obs_disp must be finite and > 0."))
        Float64(prior_log_β[2]) > 0.0 || throw(ArgumentError("prior_log_β sd must be > 0."))
        Float64(prior_rw_sd) > 0.0 || throw(ArgumentError("prior_rw_sd must be > 0."))
        Float64(prior_log_scale[2]) > 0.0 || throw(ArgumentError("prior_log_scale sd must be > 0."))
        Float64(prior_log_shape[2]) > 0.0 || throw(ArgumentError("prior_log_shape sd must be > 0."))
        (Float64(prior_rho_beta[1]) > 0.0 && Float64(prior_rho_beta[2]) > 0.0) ||
            throw(ArgumentError("prior_rho_beta parameters must be > 0."))

        return new(
            obs_vec, kernel, Lm, obs_model, time_varying, n_beta,
            inf_sc, inf_sh, inf_r, fsc, fsh, frho, lext, obg, odisp,
            (Float64(prior_log_β[1]), Float64(prior_log_β[2])),
            Float64(prior_rw_sd),
            (Float64(prior_log_scale[1]), Float64(prior_log_scale[2])),
            (Float64(prior_log_shape[1]), Float64(prior_log_shape[2])),
            (Float64(prior_rho_beta[1]), Float64(prior_rho_beta[2])),
        )
    end
end

posterior_dim(post::SellkeTimeIndexedBridgePosterior)::Int =
    post.n_beta + (post.infer_kernel_scale ? 1 : 0) + (post.infer_kernel_shape ? 1 : 0) + (post.infer_rho ? 1 : 0)

function _ts_obs_logw_and_dlogit(obs_model::Symbol, y::Int, c::Int,
                                 ρ::Float64, log_ρ::Float64, log_1mρ::Float64,
                                 obs_bg::Float64, obs_disp::Float64)
    if obs_model === :binomial
        y > c && return (-Inf, 0.0)
        lw = _ts_logbinomial(c, y) +
             (y > 0 ? Float64(y) * log_ρ : 0.0) +
             (c > y ? Float64(c - y) * log_1mρ : 0.0)
        dlw = Float64(y) * (1.0 - ρ) - Float64(c - y) * ρ
        return (lw, dlw)
    elseif obs_model === :poisson
        μ = obs_bg + ρ * Float64(c)
        lw = Float64(y) * log(μ) - μ - loggamma(Float64(y + 1))
        # ρ * (1 - ρ) = exp(log_ρ + log_1mρ) avoids catastrophic cancellation at large |η_ρ|
        dμ_dη = Float64(c) * exp(log_ρ + log_1mρ)
        dlw = (Float64(y) / μ - 1.0) * dμ_dη
        return (lw, dlw)
    elseif obs_model === :negbin
        μ = obs_bg + ρ * Float64(c)
        κ = obs_disp
        lw = loggamma(Float64(y) + κ) - loggamma(κ) - loggamma(Float64(y + 1)) +
             κ * log(κ / (κ + μ)) + Float64(y) * log(μ / (κ + μ))
        dμ_dη = Float64(c) * exp(log_ρ + log_1mρ)
        dlw = (Float64(y) / μ - (Float64(y) + κ) / (κ + μ)) * dμ_dη
        return (lw, dlw)
    else
        throw(ArgumentError("Unsupported obs_model :$obs_model in HMM bridge."))
    end
end

"""
    _hmm_single_lag_loglik_and_grad!(grad, post, ob, β_vec, ρ, log_ρ, log_1mρ, ρ_idx)

Exact unpruned log-space forward-backward (Baum–Welch) HMM Sellke bridge over
`(S_m, I_m)` for a single `TimeSeriesOutbreak` with `kernel = :single_lag` and
imperfect reporting. Never underflows on legitimate finite log-likelihoods.
"""
function _hmm_single_lag_loglik_and_grad!(grad::Vector{Float64},
                                          post::SellkeTimeIndexedBridgePosterior,
                                          ob::TimeSeriesOutbreak,
                                          β_vec::Vector{Float64},
                                          ρ::Float64,
                                          log_ρ::Float64,
                                          log_1mρ::Float64,
                                          ρ_idx::Int)::Float64
    S0 = ob.S0
    I0 = ob.I0
    N = Float64(S0 + I0)
    K = length(ob.y_obs)
    dt = ob.dt
    λ_ext = post.λ_ext
    om = post.obs_model
    obg = post.obs_bg
    odisp = post.obs_disp

    # Precompute log binomial coefficients log C(s, c) for 0 <= c <= s <= S0
    logC = Matrix{Float64}(undef, S0 + 1, S0 + 1)
    @inbounds for s in 0:S0, c in 0:s
        logC[s + 1, c + 1] = _ts_logbinomial(s, c)
    end

    # Precompute exact emission log-weights lw_mat[m, c+1] and logit derivatives dlw_mat[m, c+1]
    lw_mat = Matrix{Float64}(undef, K, S0 + 1)
    dlw_mat = Matrix{Float64}(undef, K, S0 + 1)
    @inbounds for m in 1:K
        ym = ob.y_obs[m]
        any_fin = false
        for c in 0:S0
            lw, dlw = _ts_obs_logw_and_dlogit(om, ym, c, ρ, log_ρ, log_1mρ, obg, odisp)
            lw_mat[m, c + 1] = lw
            dlw_mat[m, c + 1] = dlw
            if isfinite(lw)
                any_fin = true
            end
        end
        any_fin || return -Inf
    end

    # Forward pass in exact log-space: log_α_list[m][s+1, i+1] = log P(S_m = s, I_m = i | y_{1:m})
    # Normalized at every step m so logsumexp(log_α_list[m]) == 0.0 and ll = ∑_m log Z_m.
    log_α_list = [fill(-Inf, S0 + 1, S0 + 1) for _ in 1:K]
    ll = 0.0

    # Step m = 1: transition directly from deterministic initial state (S0, I0)
    β1 = β_vec[1]
    ΔH1 = λ_ext * dt + (β1 / N) * Float64(I0)
    @inbounds begin
        la1 = log_α_list[1]
        if ΔH1 <= 0.0
            lw0 = lw_mat[1, 1]
            isfinite(lw0) || return -Inf
            la1[S0 + 1, 1] = 0.0
            ll += lw0
        else
            lq1 = _ts_log1mexp(ΔH1)
            max_v = -Inf
            for c in 0:S0
                lw = lw_mat[1, c + 1]
                isfinite(lw) || continue
                lv = logC[S0 + 1, c + 1] + (c > 0 ? Float64(c) * lq1 : 0.0) - Float64(S0 - c) * ΔH1 + lw
                la1[S0 - c + 1, c + 1] = lv
                if lv > max_v
                    max_v = lv
                end
            end
            isfinite(max_v) || return -Inf
            s1 = 0.0
            for c in 0:S0
                lv = la1[S0 - c + 1, c + 1]
                isfinite(lv) && (s1 += exp(lv - max_v))
            end
            logZ1 = max_v + log(s1)
            ll += logZ1
            for c in 0:S0
                lv = la1[S0 - c + 1, c + 1]
                isfinite(lv) && (la1[S0 - c + 1, c + 1] = lv - logZ1)
            end
        end
    end

    # Steps m = 2..K in exact log-space
    @inbounds for m in 2:K
        βm = post.time_varying ? β_vec[m] : β_vec[1]
        la_prev = log_α_list[m - 1]
        la_curr = log_α_list[m]

        ΔH_i = Vector{Float64}(undef, S0 + 1)
        lq_i = Vector{Float64}(undef, S0 + 1)
        for i in 0:S0
            dh = λ_ext * dt + (βm / N) * Float64(i)
            ΔH_i[i + 1] = dh
            lq_i[i + 1] = dh > 0.0 ? _ts_log1mexp(dh) : -Inf
        end

        for s in 0:S0
            max_i = S0 - s
            for i in 0:max_i
                lap = la_prev[s + 1, i + 1]
                isfinite(lap) || continue
                dh = ΔH_i[i + 1]
                if dh <= 0.0
                    lw = lw_mat[m, 1]
                    if isfinite(lw)
                        la_curr[s + 1, 1] = _ts_logaddexp(la_curr[s + 1, 1], lap + lw)
                    end
                else
                    lq = lq_i[i + 1]
                    for c in 0:s
                        lw = lw_mat[m, c + 1]
                        isfinite(lw) || continue
                        lv = lap + logC[s + 1, c + 1] + (c > 0 ? Float64(c) * lq : 0.0) - Float64(s - c) * dh + lw
                        la_curr[s - c + 1, c + 1] = _ts_logaddexp(la_curr[s - c + 1, c + 1], lv)
                    end
                end
            end
        end

        max_v = -Inf
        for s in 0:S0, c in 0:(S0 - s)
            lv = la_curr[s + 1, c + 1]
            if lv > max_v
                max_v = lv
            end
        end
        isfinite(max_v) || return -Inf
        sm = 0.0
        for s in 0:S0, c in 0:(S0 - s)
            lv = la_curr[s + 1, c + 1]
            isfinite(lv) && (sm += exp(lv - max_v))
        end
        logZm = max_v + log(sm)
        ll += logZm
        for s in 0:S0, c in 0:(S0 - s)
            lv = la_curr[s + 1, c + 1]
            isfinite(lv) && (la_curr[s + 1, c + 1] = lv - logZm)
        end
    end

    # Backward smoothing (Baum–Welch / Fisher's identity):
    # ξ[s+1, c+1] = P(S_m = s, I_m = c | y_{1:K}) ∈ [0, 1], summing to 1.0 at every step!
    ξ = zeros(Float64, S0 + 1, S0 + 1)
    ξ_prev = zeros(Float64, S0 + 1, S0 + 1)
    @inbounds begin
        laK = log_α_list[K]
        for s in 0:S0, c in 0:(S0 - s)
            lv = laK[s + 1, c + 1]
            isfinite(lv) && (ξ[s + 1, c + 1] = exp(lv))
        end
    end

    @inbounds for m in K:-1:2
        βm = post.time_varying ? β_vec[m] : β_vec[1]
        β_idx = post.time_varying ? m : 1
        la_prev = log_α_list[m - 1]

        # Emission gradient at step m: ∑_{s, c} ξ_m(s, c) * dlw_mat[m, c]
        if post.infer_rho
            g_ρ = 0.0
            for s in 0:S0, c in 0:(S0 - s)
                xm = ξ[s + 1, c + 1]
                xm == 0.0 && continue
                g_ρ += xm * dlw_mat[m, c + 1]
            end
            grad[ρ_idx] += g_ρ
        end

        ΔH_i = Vector{Float64}(undef, S0 + 1)
        lq_i = Vector{Float64}(undef, S0 + 1)
        dlq_i = Vector{Float64}(undef, S0 + 1)
        for i in 0:S0
            dh = λ_ext * dt + (βm / N) * Float64(i)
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
        g_logβ = 0.0

        # For each target state (s_next, c) at step m with ξ[s_next+1, c+1] > 0,
        # predecessor must have s_prev = s_next + c and i_prev ∈ 0:(S0 - s_prev)!
        # Notice the HUGE efficiency & exactness win: predecessors of (s_next, c)
        # are ONLY indexed by i_prev ∈ 0:(S0 - s_prev) (1D softmax of length <= S0+1)!
        log_terms = Vector{Float64}(undef, S0 + 1)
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
                if lt > max_lt
                    max_lt = lt
                end
            end
            isfinite(max_lt) || continue
            denom = 0.0
            for i in 0:max_i
                lt = log_terms[i + 1]
                isfinite(lt) && (denom += exp(lt - max_lt))
            end
            inv_den = xm / denom
            for i in 0:max_i
                lt = log_terms[i + 1]
                isfinite(lt) || continue
                pair_w = exp(lt - max_lt) * inv_den
                ξ_prev[s_prev + 1, i + 1] += pair_w
                if i > 0 && ΔH_i[i + 1] > 0.0
                    dlogT_ddh = (c > 0 ? Float64(c) * dlq_i[i + 1] : 0.0) - Float64(s_next)
                    g_logβ += pair_w * dlogT_ddh * ((βm / N) * Float64(i))
                end
            end
        end
        grad[β_idx] += g_logβ
        ξ, ξ_prev = ξ_prev, ξ
    end

    # Step m = 1 emission & transition gradients directly from ξ_1
    @inbounds begin
        if post.infer_rho
            g_ρ1 = 0.0
            for c in 0:S0
                x1 = ξ[S0 - c + 1, c + 1]
                x1 == 0.0 && continue
                g_ρ1 += x1 * dlw_mat[1, c + 1]
            end
            grad[ρ_idx] += g_ρ1
        end
        if ΔH1 > 0.0
            dlq1 = _ts_dlog1mexp(ΔH1)
            d_dh1_dlogβ = (β1 / N) * Float64(I0)
            g_logβ1 = 0.0
            for c in 0:S0
                x1 = ξ[S0 - c + 1, c + 1]
                x1 == 0.0 && continue
                dlogT1 = (c > 0 ? Float64(c) * dlq1 : 0.0) - Float64(S0 - c)
                g_logβ1 += x1 * dlogT1 * d_dh1_dlogβ
            end
            grad[1] += g_logβ1
        end
    end

    return ll
end

function logdensity_and_gradient(post::SellkeTimeIndexedBridgePosterior, q::AbstractVector{<:Real})
    D = posterior_dim(post)
    length(q) == D || throw(DimensionMismatch("Expected parameter vector of length $D, got $(length(q))."))
    grad = zeros(Float64, D)
    any(x -> !isfinite(Float64(x)), q) && return (logp = -Inf, grad = grad)

    lp = 0.0

    # 1. Transmission parameters & priors
    β_vec = Vector{Float64}(undef, post.n_beta)
    μ_β, σ_β = post.prior_log_β
    inv_vβ = 1.0 / (σ_β * σ_β)
    @inbounds for m in 1:post.n_beta
        ηm = Float64(q[m])
        ηm > 500.0 && return (logp = -Inf, grad = zeros(Float64, D))
        βm = exp(ηm)
        (isfinite(βm) && βm > 0.0) || return (logp = -Inf, grad = zeros(Float64, D))
        β_vec[m] = βm
    end
    if !post.time_varying
        η1 = Float64(q[1])
        lp += -0.5 * (η1 - μ_β)^2 * inv_vβ - log(σ_β) - 0.5 * log(2.0 * pi)
        grad[1] += -(η1 - μ_β) * inv_vβ
    else
        η1 = Float64(q[1])
        lp += -0.5 * (η1 - μ_β)^2 * inv_vβ - log(σ_β) - 0.5 * log(2.0 * pi)
        grad[1] += -(η1 - μ_β) * inv_vβ
        σ_rw = post.prior_rw_sd
        inv_vrw = 1.0 / (σ_rw * σ_rw)
        c_rw = -log(σ_rw) - 0.5 * log(2.0 * pi)
        @inbounds for m in 2:post.n_beta
            diff = Float64(q[m]) - Float64(q[m - 1])
            lp += -0.5 * diff * diff * inv_vrw + c_rw
            g_rw = diff * inv_vrw
            grad[m] -= g_rw
            grad[m - 1] += g_rw
        end
    end

    # 2. Kernel scale & shape parameters + priors
    idx = post.n_beta
    sc_idx = 0
    sh_idx = 0
    ρ_idx = 0

    k_scale = post.fixed_kernel_scale
    if post.infer_kernel_scale
        idx += 1
        sc_idx = idx
        η_sc = Float64(q[sc_idx])
        (η_sc > 300.0 || η_sc < -300.0) && return (logp = -Inf, grad = zeros(Float64, D))
        k_scale = exp(η_sc)
        μ_s, σ_s = post.prior_log_scale
        lp += -0.5 * ((η_sc - μ_s) / σ_s)^2 - log(σ_s) - 0.5 * log(2.0 * pi)
        grad[sc_idx] += -(η_sc - μ_s) / (σ_s * σ_s)
    end

    k_shape = post.fixed_kernel_shape
    if post.infer_kernel_shape
        idx += 1
        sh_idx = idx
        η_sh = Float64(q[sh_idx])
        (η_sh > 300.0 || η_sh < -300.0) && return (logp = -Inf, grad = zeros(Float64, D))
        k_shape = exp(η_sh)
        μ_k, σ_k = post.prior_log_shape
        lp += -0.5 * ((η_sh - μ_k) / σ_k)^2 - log(σ_k) - 0.5 * log(2.0 * pi)
        grad[sh_idx] += -(η_sh - μ_k) / (σ_k * σ_k)
    end

    ρ = post.fixed_rho
    log_ρ = log(ρ)
    log_1mρ = log1p(-ρ)
    if post.infer_rho
        idx += 1
        ρ_idx = idx
        η_ρ = Float64(q[ρ_idx])
        lp_r = _ts_logit_logprobs(η_ρ)
        ρ = lp_r.ρ
        log_ρ = lp_r.log_ρ
        log_1mρ = lp_r.log_1mρ
        a_r, b_r = post.prior_rho_beta
        lp += a_r * log_ρ + b_r * log_1mρ - logbeta(a_r, b_r)
        grad[ρ_idx] += a_r - (a_r + b_r) * ρ
    end

    # 3. Exact threshold-marginalized likelihood & reverse-mode gradients
    if post.obs_model !== :exact
        for ob in post.outbreaks
            ll_ob = _hmm_single_lag_loglik_and_grad!(grad, post, ob, β_vec, ρ, log_ρ, log_1mρ, ρ_idx)
            isfinite(ll_ob) || return (logp = -Inf, grad = zeros(Float64, D))
            lp += ll_ob
        end
        return (logp = lp, grad = grad)
    end

    # Exact daily/interval incidence (obs_model == :exact), log-space safe for tiny lag weights
    L_max = post.L_max
    for ob in post.outbreaks
        kern = _discrete_gen_kernel_and_dlog(post.kernel, L_max, ob.dt, k_scale, k_shape)
        w = kern.w
        log_w = kern.log_w
        any(x -> !isfinite(x), log_w) && return (logp = -Inf, grad = zeros(Float64, D))
        # Accumulate bar_log_w[l] = ∂ log L / ∂ log w[l] directly (safe even when w[l] underflows!)
        bar_log_w = zeros(Float64, L_max)

        S_rem = ob.S0
        N = Float64(ob.S0 + ob.I0)
        K = length(ob.y_obs)
        dt = ob.dt
        λ_ext = post.λ_ext

        @inbounds for m in 1:K
            ym = ob.y_obs[m]
            ym <= S_rem || return (logp = -Inf, grad = zeros(Float64, D))
            l_hi = min(m, L_max)
            β_idx = post.time_varying ? m : 1
            βm = β_vec[β_idx]
            log_β_over_N = Float64(q[β_idx]) - log(N)

            # Compute log_Λm = log(∑_{l=1}^{l_hi} w[l] * prev_c) safely in log-space
            max_lt = -Inf
            for l in 1:l_hi
                prev_c = (m - l == 0) ? ob.I0 : ob.y_obs[m - l]
                prev_c == 0 && continue
                lt = log_w[l] + log(Float64(prev_c))
                if lt > max_lt
                    max_lt = lt
                end
            end

            if !isfinite(max_lt) && λ_ext == 0.0
                # Structurally zero infection pressure (no active past cases and λ_ext == 0)
                ym == 0 || return (logp = -Inf, grad = zeros(Float64, D))
            else
                log_Λm = -Inf
                if isfinite(max_lt)
                    s_lam = 0.0
                    for l in 1:l_hi
                        prev_c = (m - l == 0) ? ob.I0 : ob.y_obs[m - l]
                        prev_c == 0 && continue
                        s_lam += exp(log_w[l] + log(Float64(prev_c)) - max_lt)
                    end
                    log_Λm = max_lt + log(s_lam)
                end

                # Compute ΔHm = λ_ext * dt + exp(log_β_over_N + log_Λm)
                log_endo = isfinite(log_Λm) ? (log_β_over_N + log_Λm) : -Inf
                endo_val = isfinite(log_endo) ? exp(log_endo) : 0.0
                ΔHm = λ_ext * dt + endo_val

                if ΔHm > 0.0
                    lq = _ts_log1mexp(ΔHm)
                    lp += _ts_logbinomial(S_rem, ym) +
                          (ym > 0 ? Float64(ym) * lq : 0.0) -
                          Float64(S_rem - ym) * ΔHm
                    dlogL_ddh = Float64(ym) * _ts_dlog1mexp(ΔHm) - Float64(S_rem - ym)
                    endo_score = dlogL_ddh * endo_val
                    grad[β_idx] += endo_score
                    if (post.infer_kernel_scale || post.infer_kernel_shape) && isfinite(log_Λm)
                        for l in 1:l_hi
                            prev_c = (m - l == 0) ? ob.I0 : ob.y_obs[m - l]
                            prev_c == 0 && continue
                            share_l = exp(log_w[l] + log(Float64(prev_c)) - log_Λm)
                            bar_log_w[l] += endo_score * share_l
                        end
                    end
                else
                    # Extremely tiny positive endogenous pressure (exp(log_endo) underflowed to 0.0,
                    # λ_ext == 0, log_endo finite << -745):
                    # log(1 - exp(-ΔH)) = log_endo + O(ΔH), ΔH = 0 to machine precision,
                    # and d log L / d log(endo) = ym!
                    lp += _ts_logbinomial(S_rem, ym) + (ym > 0 ? Float64(ym) * log_endo : 0.0)
                    endo_score = Float64(ym)
                    grad[β_idx] += endo_score
                    if (post.infer_kernel_scale || post.infer_kernel_shape) && ym > 0
                        for l in 1:l_hi
                            prev_c = (m - l == 0) ? ob.I0 : ob.y_obs[m - l]
                            prev_c == 0 && continue
                            share_l = exp(log_w[l] + log(Float64(prev_c)) - log_Λm)
                            bar_log_w[l] += endo_score * share_l
                        end
                    end
                end
            end
            S_rem -= ym
        end

        # Softmax pullback from bar_log_w -> (log kernel_scale, log kernel_shape):
        # Since log w_l = log u_l - log(∑_j u_j), ∂ log L / ∂ log u_l = bar_log_w[l] - w[l] * ∑_j bar_log_w[j]
        if post.infer_kernel_scale || post.infer_kernel_shape
            sum_blw = sum(bar_log_w)
            g_sc = 0.0
            g_sh = 0.0
            @inbounds for l in 1:L_max
                bar_log_u = bar_log_w[l] - w[l] * sum_blw
                g_sc += bar_log_u * kern.dlog_scale[l]
                g_sh += bar_log_u * kern.dlog_shape[l]
            end
            if post.infer_kernel_scale
                grad[sc_idx] += g_sc
            end
            if post.infer_kernel_shape
                grad[sh_idx] += g_sh
            end
        end
    end

    if !isfinite(lp) || any(x -> !isfinite(x), grad)
        return (logp = -Inf, grad = zeros(Float64, D))
    end
    return (logp = lp, grad = grad)
end

"""
    simulate_time_indexed_outbreak(S0, I0, β_schedule; kernel = :gamma, ...)

Simulate an exact outbreak from the time-indexed Sellke bridge model (either
exact incidence or imperfectly reported counts), returning `(outbreak, true_cases, weights)`.
"""
function simulate_time_indexed_outbreak(
    S0::Int, I0::Int, β_schedule::AbstractVector{<:Real};
    kernel::Symbol = :gamma,
    L_max::Int = kernel === :single_lag ? 1 : 14,
    dt::Real = 1.0,
    kernel_scale::Real = 2.0,
    kernel_shape::Real = 2.5,
    λ_ext::Real = 0.0,
    obs_model::Symbol = :exact,
    ρ::Real = 0.8,
    obs_bg::Real = 0.05,
    obs_disp::Real = 10.0,
    seed::Int = 1,
)
    S0 >= 1 || throw(ArgumentError("S0 must be >= 1."))
    I0 >= 1 || throw(ArgumentError("I0 must be >= 1."))
    !isempty(β_schedule) || throw(ArgumentError("β_schedule must be non-empty."))
    all(b -> isfinite(Float64(b)) && Float64(b) >= 0.0, β_schedule) ||
        throw(ArgumentError("All β_schedule entries must be finite and >= 0."))
    kernel in (:gamma, :weibull, :single_lag) ||
        throw(ArgumentError("kernel must be :gamma, :weibull, or :single_lag."))
    obs_model in (:exact, :binomial, :poisson, :negbin) ||
        throw(ArgumentError("obs_model must be :exact, :binomial, :poisson, or :negbin."))
    (L_max >= 1) || throw(ArgumentError("L_max must be >= 1."))
    dtf = Float64(dt)
    (isfinite(dtf) && dtf > 0.0) || throw(ArgumentError("dt must be finite and > 0."))
    ksc = Float64(kernel_scale); ksh = Float64(kernel_shape)
    (isfinite(ksc) && ksc > 0.0) || throw(ArgumentError("kernel_scale must be finite and > 0."))
    (isfinite(ksh) && ksh > 0.0) || throw(ArgumentError("kernel_shape must be finite and > 0."))
    (isfinite(Float64(λ_ext)) && Float64(λ_ext) >= 0.0) || throw(ArgumentError("λ_ext must be finite and >= 0."))
    (isfinite(Float64(ρ)) && 0.0 < Float64(ρ) < 1.0) || throw(ArgumentError("ρ must lie in (0, 1)."))
    (isfinite(Float64(obs_bg)) && Float64(obs_bg) > 0.0) || throw(ArgumentError("obs_bg must be finite and > 0."))
    (isfinite(Float64(obs_disp)) && Float64(obs_disp) > 0.0) || throw(ArgumentError("obs_disp must be finite and > 0."))
    rng = Random.Xoshiro(UInt64(seed))
    K = length(β_schedule)
    Lm = kernel === :single_lag ? 1 : L_max
    w = _discrete_gen_kernel_and_dlog(kernel, Lm, dtf, ksc, ksh).w
    N = Float64(S0 + I0)
    true_cases = Vector{Int}(undef, K)
    y_obs = Vector{Int}(undef, K)
    S_rem = S0
    for m in 1:K
        Λm = 0.0
        l_hi = min(m, Lm)
        for l in 1:l_hi
            prev_c = (m - l == 0) ? I0 : true_cases[m - l]
            Λm += w[l] * Float64(prev_c)
        end
        ΔHm = Float64(λ_ext) * dtf + (Float64(β_schedule[m]) / N) * Λm
        pm = ΔHm > 0.0 ? -expm1(-ΔHm) : 0.0
        cm = (S_rem > 0 && pm > 0.0) ? rand(rng, Binomial(S_rem, clamp(pm, 0.0, 1.0))) : 0
        true_cases[m] = cm
        S_rem -= cm
        y_obs[m] = if obs_model === :exact
            cm
        elseif obs_model === :binomial
            rand(rng, Binomial(cm, Float64(ρ)))
        elseif obs_model === :poisson
            rand(rng, Poisson(Float64(obs_bg) + Float64(ρ) * Float64(cm)))
        elseif obs_model === :negbin
            μ = Float64(obs_bg) + Float64(ρ) * Float64(cm)
            κ = Float64(obs_disp)
            rand(rng, NegativeBinomial(κ, κ / (κ + μ)))
        else
            throw(ArgumentError("Unsupported obs_model :$obs_model."))
        end
    end
    return (outbreak = TimeSeriesOutbreak(S0, I0, y_obs; dt = dtf),
            true_cases = true_cases, weights = w)
end

# ---------------------------------------------------------------------------
# 3. Approach 2: Smooth-Shedding Continuous-Time Sellke Likelihood
#    (Beta(3,3) Causal Shedding Kernel — Zero Recovery-Order Kinks!)
# ---------------------------------------------------------------------------

"""
    _beta33_kernel(u::Float64) -> (ψ, dψ, Ψ)

Strictly causal Beta(3,3) smooth shedding kernel on `[0, 1]`:
- `ψ(u)  = 30 u^2 (1 - u)^2`      (globally `C^1` on `ℝ`, `ψ(0) = ψ'(0) = ψ(1) = ψ'(1) = 0`)
- `dψ(u) = 60 u (1 - u) (1 - 2u)` (continuous everywhere on `ℝ`)
- `Ψ(u)  = 10 u^3 - 15 u^4 + 6 u^5` (exact CDF, `Ψ(0) = 0`, `Ψ(1) = 1`, globally `C^2`)
Integrates to exact total infectiousness `D_k` on `[T_k, R_k]`.
"""
@inline function _beta33_kernel(u::Float64)
    if u <= 0.0
        return (ψ = 0.0, dψ = 0.0, Ψ = 0.0)
    elseif u >= 1.0
        return (ψ = 0.0, dψ = 0.0, Ψ = 1.0)
    else
        om = 1.0 - u
        u2 = u * u
        om2 = om * om
        ψ = 30.0 * u2 * om2
        dψ = 60.0 * u * om * (1.0 - 2.0 * u)
        Ψ = u2 * u * (10.0 - 15.0 * u + 6.0 * u2)
        return (ψ = ψ, dψ = dψ, Ψ = Ψ)
    end
end

"""
    _obs_duration_logpdf_and_derivs(family, scale_p, shape_p, d)

Exact log-density `log f_D(d | scale_p, shape_p)` and derivatives
`(d_log_scale, d_log_shape)` for an observed founder duration `d = R_f - T_f > 0`.
"""
@inline function _obs_duration_logpdf_and_derivs(family::Symbol, scale_p::Float64,
                                                 shape_p::Float64, d::Float64,
                                                 tol_scale::Float64 = max(1.0, scale_p))
    d > 0.0 || return (logp = -Inf, d_log_scale = 0.0, d_log_shape = 0.0)
    if family === :exponential
        r = d / scale_p
        return (logp = -log(scale_p) - r, d_log_scale = r - 1.0, d_log_shape = 0.0)
    elseif family === :weibull
        r = d / scale_p
        lr = log(r)
        u = exp(shape_p * lr)
        isfinite(u) || return (logp = -Inf, d_log_scale = 0.0, d_log_shape = 0.0)
        lp = log(shape_p) - log(scale_p) + (shape_p - 1.0) * lr - u
        return (logp = lp,
                d_log_scale = shape_p * (u - 1.0),
                d_log_shape = 1.0 + shape_p * lr * (1.0 - u))
    elseif family === :gamma
        r = d / scale_p
        lr = log(r)
        lp = (shape_p - 1.0) * log(d) - shape_p * log(scale_p) - r - loggamma(shape_p)
        return (logp = lp,
                d_log_scale = r - shape_p,
                d_log_shape = shape_p * (lr - digamma(shape_p)))
    elseif family === :dirac
        # Point mass at scale_p: machine-precision tolerance scaled to timestamp magnitude
        return abs(d - scale_p) <= 16.0 * eps(max(1.0, scale_p, tol_scale)) ?
            (logp = 0.0, d_log_scale = 0.0, d_log_shape = 0.0) :
            (logp = -Inf, d_log_scale = 0.0, d_log_shape = 0.0)
    else
        throw(ArgumentError("Unsupported family :$family."))
    end
end

"""
    RemovalTimeOutbreak(S0::Int, removal_times::Vector{Float64};
                        founder_indices::Vector{Int} = [1],
                        founder_infection_times::Union{Nothing, Vector{Float64}} = zeros(length(founder_indices)),
                        t0::Float64 = 0.0,
                        T_end::Float64 = maximum(removal_times))

Observed individual removal/recovery times `R_1..R_n` in a closed population with
`S0` initially susceptible hosts entering risk at origin `t0` and
`I0 = length(founder_indices)` founders (`N = S0 + I0`).

Observation design:
- `t0` is the susceptibility/risk origin (default `0.0`).
- `T_end` (`> t0`) is the **infection ascertainment cutoff**: every secondary host
  infected in `(t0, T_end]` is ascertained and followed through eventual removal
  `R_j` (so `R_j > T_end` is allowed), while the remaining `n_esc = S0 - (n - I0)`
  susceptibles survived uninfected through `T_end`.
- `founder_infection_times`: when provided (default `zeros(I0)` matching
  `simulate_smooth_hazard_outbreak`), founder durations `D_f = R_f - T_f > 0` are
  observed directly and contribute their exact duration density `f_D(D_f | θ_D)`
  (with zero founder latents). Pass `founder_infection_times = nothing` to instead
  treat founder durations as free non-centered latents under a flat founder-time prior.
"""
struct RemovalTimeOutbreak
    S0::Int
    removal_times::Vector{Float64}
    founder_indices::Vector{Int}
    founder_infection_times::Union{Nothing, Vector{Float64}}
    is_founder::BitVector
    founder_slot::Vector{Int}
    t0::Float64
    T_end::Float64
    function RemovalTimeOutbreak(
        S0::Int,
        removal_times::AbstractVector{<:Real};
        founder_indices::AbstractVector{<:Integer} = [1],
        founder_infection_times::Union{Nothing, AbstractVector{<:Real}} = zeros(Float64, length(founder_indices)),
        t0::Real = 0.0,
        T_end::Real = maximum(Float64.(removal_times)),
    )
        S0 >= 1 || throw(ArgumentError("S0 must be >= 1."))
        !isempty(removal_times) || throw(ArgumentError("removal_times must be non-empty."))
        Rs = Float64.(removal_times)
        all(isfinite, Rs) || throw(ArgumentError("All removal_times must be finite."))
        n = length(Rs)
        fidx = Int.(founder_indices)
        length(unique(fidx)) == length(fidx) || throw(ArgumentError("founder_indices must be distinct."))
        !isempty(fidx) || throw(ArgumentError("founder_indices must be non-empty."))
        all(i -> 1 <= i <= n, fidx) || throw(ArgumentError("founder_indices out of bounds 1:$n."))
        I0 = length(fidx)
        n_sec = n - I0
        n_sec <= S0 || throw(ArgumentError("Number of secondary cases ($n_sec) exceeds S0 ($S0)."))
        t0f = Float64(t0); Te = Float64(T_end)
        (isfinite(t0f) && isfinite(Te) && Te > t0f) ||
            throw(ArgumentError("Require finite t0 < T_end (got t0=$t0f, T_end=$Te)."))

        ftimes = if founder_infection_times === nothing
            nothing
        else
            length(founder_infection_times) == I0 ||
                throw(DimensionMismatch("founder_infection_times length must match founder_indices length $I0."))
            ft = Float64.(founder_infection_times)
            all(isfinite, ft) || throw(ArgumentError("All founder_infection_times must be finite."))
            for (slot, fi) in enumerate(fidx)
                Rs[fi] > ft[slot] ||
                    throw(ArgumentError("Founder $fi removal time $(Rs[fi]) must exceed infection time $(ft[slot])."))
            end
            ft
        end

        is_f = falses(n)
        fslot = zeros(Int, n)
        for (slot, fi) in enumerate(fidx)
            is_f[fi] = true
            fslot[fi] = slot
        end
        return new(S0, Rs, fidx, ftimes, is_f, fslot, t0f, Te)
    end
end

"""
    SellkeSmoothHazardPosterior(outbreaks; family = :weibull, ...)

Exact normalized causal continuous-time Sellke Bayesian posterior for observed
individual removal times `R_1..R_n`, integrating out all `S_0 - n_sec` escape
resistance thresholds analytically on `[t0, T_end]` and using the `C^1`-smooth
causal Beta(3,3) shedding kernel `ψ((t - T_k) / D_k)` (zero recovery-order kinks,
exact total infectiousness `D_k`).

Convention:
- Secondary infections must satisfy `t0 < T_j <= T_end` (ascertainment window).
- When `founder_infection_times` are provided (default) and `include_multiplicity = true`,
  the likelihood includes the exact anonymous sorted-removal combinatorial factor
  `log(S_0! / (S_0 - n_sec)!)` so the joint density over `(R_founders, R_sec_sorted)`
  integrates to `1` identically. When `founder_infection_times = nothing`, founder
  infection times carry an improper flat prior (O'Neill & Roberts 1999 convention),
  yielding an unnormalized posterior kernel rather than a normalized data density.
- Unobserved secondary infection times `T_j = R_j - D_j(λ_D, κ, z_{D,j})` are
  parameterized non-centered via `z_{D,j} ~ N(0, 1)` so the inverse-CDF Jacobian
  cancels the duration density identically. Founders with known
  `founder_infection_times` contribute their exact observed duration density
  `f_D(R_f - T_f | θ_D)` with no extra latents (`infer_scale = true` is rejected
  for `:dirac` with known founder times because the observed founder duration fixes
  the Dirac scale identically).
"""
struct SellkeSmoothHazardPosterior <: AbstractSellkePosterior
    outbreaks::Vector{RemovalTimeOutbreak}
    family::Symbol
    infer_scale::Bool
    infer_shape::Bool
    fixed_scale::Float64
    fixed_shape::Float64
    λ_ext::Float64
    include_multiplicity::Bool
    prior_log_β::Tuple{Float64, Float64}
    prior_log_scale::Tuple{Float64, Float64}
    prior_log_shape::Tuple{Float64, Float64}
    n_global::Int
    n_latents::Int
    function SellkeSmoothHazardPosterior(
        outbreaks::Union{RemovalTimeOutbreak, AbstractVector{RemovalTimeOutbreak}};
        family::Symbol = :weibull,
        infer_scale::Bool = true,
        infer_shape::Bool = (family in (:weibull, :gamma)),
        fixed_scale::Real = 4.0,
        fixed_shape::Real = 2.0,
        λ_ext::Real = 0.0,
        include_multiplicity::Bool = true,
        prior_log_β::Tuple{Real, Real} = (log(0.5), 1.0),
        prior_log_scale::Tuple{Real, Real} = (log(4.0), 0.7),
        prior_log_shape::Tuple{Real, Real} = (log(2.0), 0.7),
    )
        obs_vec = outbreaks isa RemovalTimeOutbreak ? [outbreaks] : collect(outbreaks)
        !isempty(obs_vec) || throw(ArgumentError("Need at least one RemovalTimeOutbreak."))
        family in (:dirac, :exponential, :weibull, :gamma) ||
            throw(ArgumentError("family must be :dirac, :exponential, :weibull, or :gamma."))
        if family === :dirac && infer_scale && any(ob -> ob.founder_infection_times !== nothing, obs_vec)
            throw(ArgumentError("Cannot set infer_scale = true for :dirac with known founder_infection_times (observed founder duration fixes the Dirac scale identically)."))
        end
        inf_sh = (family in (:weibull, :gamma)) ? infer_shape : false
        fsc = Float64(fixed_scale); fsh = Float64(fixed_shape)
        lext = Float64(λ_ext)
        (fsc > 0.0 && isfinite(fsc)) || throw(ArgumentError("fixed_scale must be finite and > 0."))
        (fsh > 0.0 && isfinite(fsh)) || throw(ArgumentError("fixed_shape must be finite and > 0."))
        (lext >= 0.0 && isfinite(lext)) || throw(ArgumentError("λ_ext must be finite and >= 0."))
        Float64(prior_log_β[2]) > 0.0 || throw(ArgumentError("prior_log_β sd must be > 0."))
        Float64(prior_log_scale[2]) > 0.0 || throw(ArgumentError("prior_log_scale sd must be > 0."))
        Float64(prior_log_shape[2]) > 0.0 || throw(ArgumentError("prior_log_shape sd must be > 0."))

        n_global = 1 + (infer_scale ? 1 : 0) + (inf_sh ? 1 : 0)
        n_latents = if family === :dirac
            0
        else
            sum(ob -> (ob.founder_infection_times === nothing ?
                       length(ob.removal_times) :
                       (length(ob.removal_times) - length(ob.founder_indices))), obs_vec)
        end
        return new(
            obs_vec, family, infer_scale, inf_sh, fsc, fsh, lext, include_multiplicity,
            (Float64(prior_log_β[1]), Float64(prior_log_β[2])),
            (Float64(prior_log_scale[1]), Float64(prior_log_scale[2])),
            (Float64(prior_log_shape[1]), Float64(prior_log_shape[2])),
            n_global, n_latents,
        )
    end
end

posterior_dim(post::SellkeSmoothHazardPosterior)::Int = post.n_global + post.n_latents

function logdensity_and_gradient(post::SellkeSmoothHazardPosterior, q::AbstractVector{<:Real})
    D_tot = posterior_dim(post)
    length(q) == D_tot || throw(DimensionMismatch("Expected parameter vector of length $D_tot, got $(length(q))."))
    grad = zeros(Float64, D_tot)
    any(x -> !isfinite(Float64(x)), q) && return (logp = -Inf, grad = grad)

    η_β = Float64(q[1])
    (η_β > 500.0 || η_β < -500.0) && return (logp = -Inf, grad = grad)
    β = exp(η_β)

    lp = 0.0
    μ_β, σ_β = post.prior_log_β
    lp += -0.5 * ((η_β - μ_β) / σ_β)^2 - log(σ_β) - 0.5 * log(2.0 * pi)
    grad[1] += -(η_β - μ_β) / (σ_β * σ_β)

    idx = 1
    sc_idx = 0
    sh_idx = 0
    scale_p = post.fixed_scale
    if post.infer_scale
        idx += 1
        sc_idx = idx
        η_sc = Float64(q[sc_idx])
        (η_sc > 300.0 || η_sc < -300.0) && return (logp = -Inf, grad = zeros(Float64, D_tot))
        scale_p = exp(η_sc)
        μ_s, σ_s = post.prior_log_scale
        lp += -0.5 * ((η_sc - μ_s) / σ_s)^2 - log(σ_s) - 0.5 * log(2.0 * pi)
        grad[sc_idx] += -(η_sc - μ_s) / (σ_s * σ_s)
    end
    shape_p = post.fixed_shape
    if post.infer_shape
        idx += 1
        sh_idx = idx
        η_sh = Float64(q[sh_idx])
        (η_sh > 300.0 || η_sh < -300.0) && return (logp = -Inf, grad = zeros(Float64, D_tot))
        shape_p = exp(η_sh)
        μ_k, σ_k = post.prior_log_shape
        lp += -0.5 * ((η_sh - μ_k) / σ_k)^2 - log(σ_k) - 0.5 * log(2.0 * pi)
        grad[sh_idx] += -(η_sh - μ_k) / (σ_k * σ_k)
    end

    lat_cursor = post.n_global
    fam = post.family
    need_sh = post.infer_shape
    λ_ext = post.λ_ext
    const_norm = -0.5 * log(2.0 * pi)

    for ob in post.outbreaks
        Rs = ob.removal_times
        n = length(Rs)
        I0 = length(ob.founder_indices)
        n_sec = n - I0
        n_esc = ob.S0 - n_sec
        N = Float64(ob.S0 + I0)
        α = β / N
        t0 = ob.t0
        Te = ob.T_end
        known_founders = ob.founder_infection_times !== nothing

        # Exact combinatorial multiplicity for anonymous sorted secondary removals:
        # S0! / (S0 - n_sec)!
        if post.include_multiplicity && n_sec > 0
            lp += loggamma(Float64(ob.S0 + 1)) - loggamma(Float64(n_esc + 1))
        end

        D_vec = Vector{Float64}(undef, n)
        dD_sc = zeros(Float64, n)
        dD_sh = zeros(Float64, n)
        dD_z  = zeros(Float64, n)
        lat_idx = zeros(Int, n)
        T_vec = Vector{Float64}(undef, n)

        @inbounds for j in 1:n
            if ob.is_founder[j] && known_founders
                Tf = ob.founder_infection_times[ob.founder_slot[j]]
                Df = Rs[j] - Tf
                D_vec[j] = Df
                T_vec[j] = Tf
                f_res = _obs_duration_logpdf_and_derivs(fam, scale_p, shape_p, Df, max(abs(Rs[j]), abs(Tf)))
                isfinite(f_res.logp) || return (logp = -Inf, grad = zeros(Float64, D_tot))
                lp += f_res.logp
                if post.infer_scale
                    grad[sc_idx] += f_res.d_log_scale
                end
                if post.infer_shape
                    grad[sh_idx] += f_res.d_log_shape
                end
            elseif fam === :dirac
                D_vec[j] = scale_p
                dD_sc[j] = scale_p
                T_vec[j] = Rs[j] - scale_p
            else
                lat_cursor += 1
                lat_idx[j] = lat_cursor
                zj = Float64(q[lat_cursor])
                # Standard normal prior cancels f_D(D_j) * |∂T_j/∂z_j| identically for secondary cases
                lp += -0.5 * zj * zj + const_norm
                grad[lat_cursor] += -zj
                dw = _ncp_dwell_and_derivs(fam, scale_p, shape_p, zj; need_shape_deriv = need_sh)
                (isfinite(dw.D) && dw.D > 0.0 && isfinite(dw.d_z)) ||
                    return (logp = -Inf, grad = zeros(Float64, D_tot))
                if need_sh && !isfinite(dw.d_log_shape)
                    return (logp = -Inf, grad = zeros(Float64, D_tot))
                end
                D_vec[j] = dw.D
                dD_sc[j] = dw.d_log_scale
                dD_sh[j] = dw.d_log_shape
                dD_z[j]  = dw.d_z
                T_vec[j] = Rs[j] - dw.D
            end
        end

        # Precompute pre-origin endogenous cumulative exposure H0_k = D_k * Ψ((t0 - T_k) / D_k)
        # and its derivative dH0_dDk (0 when T_k >= t0, exact when a founder precedes t0!)
        H0_vec = zeros(Float64, n)
        dH0_dD = zeros(Float64, n)
        @inbounds for k in 1:n
            if T_vec[k] < t0
                Dk = D_vec[k]
                u0 = (t0 - T_vec[k]) / Dk
                k0 = _beta33_kernel(u0)
                H0_vec[k] = Dk * k0.Ψ
                if !(ob.is_founder[k] && known_founders)
                    if 0.0 < u0 < 1.0
                        dH0_dD[k] = k0.Ψ + (1.0 - u0) * k0.ψ
                    elseif u0 >= 1.0
                        dH0_dD[k] = 1.0
                    end
                end
            end
        end

        bar_D = zeros(Float64, n)
        bar_logβ = 0.0

        # Secondary case log-likelihood: ∑_{j not founder} [log λ_j(T_j) - Λ_{t0,j}(T_j)]
        # Ascertainment window requires t0 < T_j <= Te (checked via R_j vs t0+D_j and Te+D_j to avoid cancellation)
        @inbounds for j in 1:n
            ob.is_founder[j] && continue
            Tj = T_vec[j]
            (Rs[j] > t0 + D_vec[j] && Rs[j] <= Te + D_vec[j]) || return (logp = -Inf, grad = zeros(Float64, D_tot))

            sum_ψ = 0.0
            sum_H = 0.0
            for k in 1:n
                k == j && continue
                Dk = D_vec[k]
                uk = (Tj - T_vec[k]) / Dk
                ker = _beta33_kernel(uk)
                sum_ψ += ker.ψ
                sum_H += Dk * ker.Ψ - H0_vec[k]
            end

            λj = λ_ext + α * sum_ψ
            (λj > 0.0 && isfinite(λj)) || return (logp = -Inf, grad = zeros(Float64, D_tot))
            Λj = λ_ext * (Tj - t0) + α * sum_H
            lp += log(λj) - Λj

            inv_λj = 1.0 / λj
            bar_logβ += (α * sum_ψ) * inv_λj - α * sum_H

            dlogλ_dTj = 0.0
            dΛ_dTj = λ_ext
            for k in 1:n
                k == j && continue
                Dk = D_vec[k]
                uk = (Tj - T_vec[k]) / Dk
                k_movable = !(ob.is_founder[k] && known_founders)
                if 0.0 < uk < 1.0
                    ker = _beta33_kernel(uk)
                    dlogλ_dTj += (α * ker.dψ / Dk) * inv_λj
                    dΛ_dTj += α * ker.ψ
                    if k_movable
                        du_dDk = (1.0 - uk) / Dk
                        bar_D[k] += (α * ker.dψ * du_dDk) * inv_λj - α * (ker.Ψ + (1.0 - uk) * ker.ψ - dH0_dD[k])
                    end
                elseif uk >= 1.0
                    if k_movable
                        bar_D[k] -= α * (1.0 - dH0_dD[k])
                    end
                end
            end
            bar_D[j] -= (dlogλ_dTj - dΛ_dTj)
        end

        # Analytic marginalization over all n_esc escapees on [t0, Te]:
        # log p(escapes) = -n_esc * [λ_ext * (Te - t0) + α * ∑_k (D_k Ψ((Te - T_k)/D_k) - H0_k)]
        if n_esc > 0
            esc_f = Float64(n_esc)
            sum_H_esc = 0.0
            @inbounds for k in 1:n
                Dk = D_vec[k]
                uk = (Te - T_vec[k]) / Dk
                ker = _beta33_kernel(uk)
                sum_H_esc += Dk * ker.Ψ - H0_vec[k]
                if !(ob.is_founder[k] && known_founders)
                    if 0.0 < uk < 1.0
                        bar_D[k] -= esc_f * α * (ker.Ψ + (1.0 - uk) * ker.ψ - dH0_dD[k])
                    elseif uk >= 1.0
                        bar_D[k] -= esc_f * α * (1.0 - dH0_dD[k])
                    end
                end
            end
            lp -= esc_f * (λ_ext * (Te - t0) + α * sum_H_esc)
            bar_logβ -= esc_f * α * sum_H_esc
        end

        grad[1] += bar_logβ

        # Chain rule from bar_D -> (log scale, log shape, z_D) for movable durations
        @inbounds for j in 1:n
            (ob.is_founder[j] && known_founders) && continue
            bd = bar_D[j]
            if post.infer_scale
                grad[sc_idx] += bd * dD_sc[j]
            end
            if post.infer_shape
                grad[sh_idx] += bd * dD_sh[j]
            end
            if lat_idx[j] > 0
                grad[lat_idx[j]] += bd * dD_z[j]
            end
        end
    end

    if !isfinite(lp) || any(x -> !isfinite(x), grad)
        return (logp = -Inf, grad = zeros(Float64, D_tot))
    end
    return (logp = lp, grad = grad)
end

"""
    simulate_smooth_hazard_outbreak(S0, I0, β, family, scale_p, shape_p;
                                    λ_ext = 0.0, t0 = 0.0, T_end = 100.0, seed = 1)

Exact continuous-time Sellke simulation of an outbreak under the causal Beta(3,3)
smooth shedding kernel `ψ((t - T_k)/D_k)` with `I0` founders infected at `t0` and
infection ascertainment cutoff `T_end` (preserving `T_end` exactly without extending
it past `T_end`). Secondary cases are returned sorted by removal time `R` to match
the anonymous sorted-removal likelihood convention of `SellkeSmoothHazardPosterior`.
Returns `(outbreak, infection_times, durations)`.
"""
function simulate_smooth_hazard_outbreak(
    S0::Int, I0::Int, β::Real, family::Symbol, scale_p::Real, shape_p::Real;
    λ_ext::Real = 0.0, t0::Real = 0.0, T_end::Real = 100.0, seed::Int = 1,
)
    S0 >= 1 || throw(ArgumentError("S0 must be >= 1."))
    I0 >= 1 || throw(ArgumentError("I0 must be >= 1."))
    family in (:dirac, :exponential, :weibull, :gamma) ||
        throw(ArgumentError("family must be :dirac, :exponential, :weibull, or :gamma."))
    βf = Float64(β); scf = Float64(scale_p); shf = Float64(shape_p)
    lext = Float64(λ_ext); t0f = Float64(t0); Te = Float64(T_end)
    (isfinite(βf) && βf >= 0.0) || throw(ArgumentError("β must be finite and >= 0."))
    (isfinite(scf) && scf > 0.0) || throw(ArgumentError("scale_p must be finite and > 0."))
    (isfinite(shf) && shf > 0.0) || throw(ArgumentError("shape_p must be finite and > 0."))
    (isfinite(lext) && lext >= 0.0) || throw(ArgumentError("λ_ext must be finite and >= 0."))
    (isfinite(t0f) && isfinite(Te) && Te > t0f) || throw(ArgumentError("Require finite t0 < T_end."))

    rng = Random.Xoshiro(UInt64(seed))
    N = Float64(S0 + I0)
    α = βf / N

    Q = sort!([-log1p(-clamp(rand(rng), nextfloat(0.0), prevfloat(1.0))) for _ in 1:S0])

    T_inf = fill(t0f, I0)
    D_inf = Float64[_abm_dwell_and_derivs(family, scf, shf, rand(rng)).D for _ in 1:I0]
    R_inf = T_inf .+ D_inf

    cum_H(t) = lext * (t - t0f) +
               α * sum(D_inf[k] * _beta33_kernel((t - T_inf[k]) / D_inf[k]).Ψ for k in eachindex(T_inf))

    t_prev = t0f
    for m in 1:S0
        Qm = Q[m]
        H_end = cum_H(Te)
        H_end < Qm && break
        lo = t_prev
        hi = Te
        for _ in 1:70
            mid = 0.5 * (lo + hi)
            if cum_H(mid) < Qm
                lo = mid
            else
                hi = mid
            end
            (hi - lo) <= 1e-12 * max(1.0, abs(hi)) && break
        end
        t_new = 0.5 * (lo + hi)
        d_new = _abm_dwell_and_derivs(family, scf, shf, rand(rng)).D
        push!(T_inf, t_new)
        push!(D_inf, d_new)
        push!(R_inf, t_new + d_new)
        t_prev = t_new
    end

    # Sort secondary cases by observed removal time R to match anonymous sorted-removal convention
    if length(R_inf) > I0 + 1
        perm = sortperm(view(R_inf, (I0 + 1):length(R_inf)))
        sec_idx = (I0 + 1):length(R_inf)
        R_inf[sec_idx] = R_inf[I0 .+ perm]
        T_inf[sec_idx] = T_inf[I0 .+ perm]
        D_inf[sec_idx] = D_inf[I0 .+ perm]
    end

    ob = RemovalTimeOutbreak(
        S0, R_inf;
        founder_indices = collect(1:I0),
        founder_infection_times = fill(t0f, I0),
        t0 = t0f,
        T_end = Te,
    )
    return (outbreak = ob, infection_times = T_inf, durations = D_inf)
end
