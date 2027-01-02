# ===========================================================================
# Option 3: Multi-Wave Waning/Reinfection (SIRS) & Multi-Strain Competing-Risk
# Cross-Immunity Differentiable Sellke Bridges (Sellke.Experimental)
#
# Extends differentiable deterministic mean-field Sellke bridges with
# Poisson/Negative Binomial observation likelihoods beyond single-wave SIR
# into endemic, seasonal, and multi-variant pathogens:
#
#   1. `SellkeSIRSBridgePosterior` (+ `simulate_sirs_outbreak`):
#      Discrete-time multi-stage Erlang waning immunity (`n_wane >= 1`
#      recovered stages advancing at most one stage per step with probability
#      `p_w = 1 - exp(-n_wane * ω * dt)`, giving a discrete negative-binomial
#      immunity duration with mean `n_wane * dt / p_w -> 1/ω` as
#      `n_wane * ω * dt -> 0`), optional harmonic seasonal forcing
#      `β_m = β_0 exp(a_1 cos(2πt/T) + b_1 sin(2πt/T))`, finite-population
#      Sellke survival `1 - exp(-Δ_m)`, exact total-population conservation
#      `S_m + ∑_s R_m^(s) = N = S0 + I0 + R0_init` (with founder cases `I0`
#      entering immunity stage 1 at `t = 0`), cancellation-free Poisson/NegBin
#      reporting, and exact `O(K (L_max + n_wane))` reverse-mode adjoints.
#
#   2. `MultiStrainOutbreak` & `SellkeMultiStrainBridgePosterior`
#      (+ `simulate_multistrain_outbreak`):
#      `M >= 2` co-circulating or sequential strains with exact Sellke
#      competing-risk transitions `q_b = Δ_b * φ_1(∑_c Δ_c)` (with normalized
#      hazard-share reverse propagation avoiding underflow at extreme hazards
#      `D > 10^150`), learnable symmetric or asymmetric cross-immunity matrix
#      `χ_{ab} ∈ (0, 1)` (`a` = prior infecting strain, `b` = challenge strain),
#      two-infection universal-immunity closure (`R_multi` for `M >= 3`),
#      optional immune waning `ω >= 0`, exact total-population conservation
#      `S_m^(0) + ∑_a S_m^(a) + R_m = N = S0 + ∑_a I0_a` (with founder cases
#      `I0_a` initialized in `S^(a)`), and exact `O(K (M^2 + M L_max))`
#      reverse-mode adjoints.
#
# Model framing:
#   - Both posteriors propagate the deterministic mean-field Sellke bridge
#     conditioned on parameters and evaluate Poisson/NegBin observation
#     likelihoods (unlike Option 2's Laplace marginalization over latent
#     stochastic incidence).
#   - Under the renewal-with-waning convention, infected cases enter stage-1
#     immunity immediately upon infection while shedding across subsequent lags
#     via the generation kernel (immunity clock starts at infection onset).
# ===========================================================================

# ---------------------------------------------------------------------------
# 0. Singularity-Free Competing-Risk Kernel φ_1(x) = (1 - exp(-x)) / x
# ---------------------------------------------------------------------------

@inline function _phi1_and_deriv(x::Float64)
    if x <= 0.0
        return (val = 1.0, deriv = -0.5)
    elseif x < 1e-3
        x2 = x * x
        val = 1.0 - 0.5 * x + x2 / 6.0 - (x2 * x) / 24.0 + (x2 * x2) / 120.0
        deriv = -0.5 + x / 3.0 - 0.125 * x2 + (x2 * x) / 30.0
        return (val = val, deriv = deriv)
    elseif x > 700.0
        inv_x = 1.0 / x
        return (val = inv_x, deriv = -inv_x * inv_x)
    else
        emx = exp(-x)
        om = -expm1(-x)
        inv_x = 1.0 / x
        val = om * inv_x
        deriv = (x * emx - om) * (inv_x * inv_x)
        return (val = val, deriv = deriv)
    end
end

# Overflow- and underflow-safe competing-risk transition & reverse adjoint for
# a susceptible pool S facing nonnegative hazards h_1..h_M with total D = ∑ h_b:
#   q_b = s_b * (1 - e^{-D})  where s_b = h_b / D (computed via h_max scaling),
#   surv = S * e^{-D},  C_b = S * q_b.
# Exact reverse propagation without forming 1/D^2:
#   bar_h[b] = S * [ ((1 - e^{-D}) / D) * (bar_C[b] - avg_C)
#                  + e^{-D} * (avg_C - bar_surv) ],
# where avg_C = ∑_c s_c * bar_C[c]. Exact even at D = 10^250!
function _competing_risk_probs!(
    probs::AbstractVector{Float64},
    h::AbstractVector{Float64},
)
    M = length(h)
    h_max = 0.0
    @inbounds for b in 1:M
        hb = h[b]
        hb > h_max && (h_max = hb)
    end
    if h_max <= 0.0
        fill!(probs, 0.0)
        return (D = 0.0, eD = 1.0, h_max = 0.0, scaled_sum = 0.0)
    end
    scaled_sum = 0.0
    @inbounds for b in 1:M
        scaled_sum += h[b] / h_max
    end
    D = h_max * scaled_sum
    if !isfinite(D) || D > 700.0
        eD = 0.0
        inv_ss = 1.0 / scaled_sum
        @inbounds for b in 1:M
            probs[b] = (h[b] / h_max) * inv_ss
        end
    else
        eD = exp(-D)
        om = -expm1(-D)
        inv_ss = om / scaled_sum
        @inbounds for b in 1:M
            probs[b] = (h[b] / h_max) * inv_ss
        end
    end
    return (D = D, eD = eD, h_max = h_max, scaled_sum = scaled_sum)
end

# ---------------------------------------------------------------------------
# 1. Model 3A: Multi-Wave Seasonal Erlang-Waning SIRS Sellke Bridge
# ---------------------------------------------------------------------------

"""
    simulate_sirs_outbreak(S0, I0, β0, K;
                           waning_rate = 0.02, n_wane = 2,
                           seasonal_cos = 0.0, seasonal_sin = 0.0, period = 52.0,
                           kernel = :gamma, L_max = 6,
                           kernel_scale = 1.5, kernel_shape = 2.5,
                           dt = 1.0, λ_ext = 0.0,
                           obs_model = :poisson, ρ = 1.0, obs_bg = 0.05, obs_disp = 10.0,
                           R0_init = 0, seed = 1)

Simulate a discrete-time stochastic finite-population SIRS outbreak with
`n_wane`-stage discrete Erlang waning immunity, optional harmonic seasonal
forcing, and Poisson/Negative Binomial reporting.

Founder cases `I0` are initialized in recovered stage 1 alongside `R0_init`,
so the total population `N = S0 + I0 + R0_init` is conserved exactly at every
step (`S_m + ∑_s R_m^(s) = N`). Returns `(outbreak, true_cases, susceptibles,
R0_init)`.
"""
function simulate_sirs_outbreak(
    S0::Integer, I0::Integer, β0::Real, K::Integer;
    waning_rate::Real = 0.02,
    n_wane::Integer = 2,
    seasonal_cos::Real = 0.0,
    seasonal_sin::Real = 0.0,
    period::Real = 52.0,
    kernel::Symbol = :gamma,
    L_max::Integer = 6,
    kernel_scale::Real = 1.5,
    kernel_shape::Real = 2.5,
    dt::Real = 1.0,
    λ_ext::Real = 0.0,
    obs_model::Symbol = :poisson,
    ρ::Real = 1.0,
    obs_bg::Real = 0.05,
    obs_disp::Real = 10.0,
    R0_init::Integer = 0,
    seed::Integer = 1,
)
    s0 = Int(S0); i0 = Int(I0); Kf = Int(K); nw = Int(n_wane); r0 = Int(R0_init)
    (s0 >= 1 && i0 >= 1 && Kf >= 1 && nw >= 1 && r0 >= 0) ||
        throw(ArgumentError("Invalid population/horizon dimensions in simulate_sirs_outbreak."))
    b0 = Float64(β0); wr = Float64(waning_rate); scos = Float64(seasonal_cos)
    ssin = Float64(seasonal_sin); per = Float64(period); dtf = Float64(dt)
    lext = Float64(λ_ext); ksc = Float64(kernel_scale); ksh = Float64(kernel_shape)
    rhof = Float64(ρ); obg = Float64(obs_bg); odisp = Float64(obs_disp)
    (isfinite(b0) && b0 >= 0.0 && isfinite(wr) && wr >= 0.0 &&
     isfinite(scos) && isfinite(ssin) && isfinite(per) && per > 0.0 &&
     isfinite(dtf) && dtf > 0.0 && isfinite(lext) && lext >= 0.0 &&
     isfinite(ksc) && ksc > 0.0 && isfinite(ksh) && ksh > 0.0 &&
     isfinite(rhof) && 0.0 < rhof <= 1.0 && isfinite(obg) && obg > 0.0 &&
     isfinite(odisp) && odisp > 0.0) ||
        throw(ArgumentError("Invalid scalar parameters in simulate_sirs_outbreak."))
    obs_model in (:poisson, :negbin) || throw(ArgumentError("obs_model must be :poisson or :negbin."))
    kernel in (:single_lag, :gamma, :weibull) || throw(ArgumentError("Unsupported kernel=$kernel."))
    Lm = kernel === :single_lag ? 1 : Int(L_max)
    Lm >= 1 || throw(ArgumentError("L_max must be >= 1."))
    kw = Lm == 1 ? Float64[1.0] : _discrete_gen_kernel_and_dlog(kernel, Lm, dtf, ksc, ksh).w
    all(x -> isfinite(x) && x >= 0.0, kw) ||
        throw(ArgumentError("Kernel parameters produced nonfinite generation weights."))

    N = Float64(s0) + Float64(i0) + Float64(r0)
    rng = Random.Xoshiro(UInt64(seed))

    S_cur = s0
    R_cur = zeros(Int, nw)
    R_cur[1] = r0 + i0 # Exact total population conservation: S_cur + sum(R_cur) == S0 + I0 + R0_init
    p_w = wr > 0.0 ? -expm1(-Float64(nw) * wr * dtf) : 0.0
    true_cases = Vector{Int}(undef, Kf)
    y_obs = Vector{Int}(undef, Kf)
    S_hist = Vector{Int}(undef, Kf)

    for m in 1:Kf
        S_hist[m] = S_cur
        phase = 2.0 * pi * Float64(m) * dtf / per
        βm = b0 * exp(scos * cos(phase) + ssin * sin(phase))
        isfinite(βm) || throw(ArgumentError("Seasonal transmission rate overflowed at step $m."))
        pres = 0.0
        for l in 1:min(m, Lm)
            pres += kw[l] * Float64((m - l == 0) ? i0 : true_cases[m - l])
        end
        Δm = lext * dtf + (βm / N) * pres
        isfinite(Δm) || throw(ArgumentError("Nonfinite hazard at step $m."))
        qm = Δm > 0.0 ? -expm1(-Δm) : 0.0
        cm = (S_cur > 0 && qm > 0.0) ? rand(rng, Binomial(S_cur, clamp(qm, 0.0, 1.0))) : 0
        true_cases[m] = cm

        # Advance discrete Erlang waning stages stochastically
        adv = [R_cur[s] > 0 && p_w > 0.0 ? rand(rng, Binomial(R_cur[s], clamp(p_w, 0.0, 1.0))) : 0 for s in 1:nw]
        S_cur = (S_cur - cm) + adv[nw]
        for s in nw:-1:2
            R_cur[s] = (R_cur[s] - adv[s]) + adv[s - 1]
        end
        R_cur[1] = (R_cur[1] - adv[1]) + cm

        μm = obg + rhof * Float64(cm)
        if obs_model === :poisson
            y_obs[m] = rand(rng, Poisson(μm))
        else
            y_obs[m] = rand(rng, NegativeBinomial(odisp, odisp / (odisp + μm)))
        end
    end

    return (
        outbreak = TimeSeriesOutbreak(s0, i0, y_obs; dt = dtf),
        true_cases = true_cases,
        susceptibles = S_hist,
        R0_init = r0,
    )
end

"""
    SellkeSIRSBridgePosterior(obs::TimeSeriesOutbreak;
                              n_wane = 2, infer_waning = true, fixed_waning = 0.0,
                              seasonal = false, period = 52.0,
                              kernel = :gamma, L_max = 6,
                              fixed_scale = 1.5, fixed_shape = 2.5,
                              infer_kernel_scale = false, infer_kernel_shape = false,
                              obs_model = :poisson,
                              fixed_rho = 1.0, infer_rho = false,
                              fixed_disp = 10.0, infer_disp = false,
                              λ_ext = 0.0, obs_bg = 0.05, R0_init = 0.0,
                              prior_log_β0 = (log(1.8), 1.0),
                              prior_log_ω = (log(0.02), 1.5),
                              prior_seasonal = (0.0, 0.5),
                              prior_logit_rho = (0.0, 1.5),
                              prior_log_scale = (log(1.5), 0.7),
                              prior_log_shape = (log(2.5), 0.7),
                              prior_log_disp = (log(10.0), 1.0))

Differentiable deterministic mean-field multi-wave SIRS Sellke bridge with
`n_wane`-stage discrete Erlang waning immunity, optional harmonic seasonal
forcing, finite-population Sellke survival `1 - exp(-Δ_m)`, exact population
conservation `S_m + ∑_s R_m^(s) = S0 + I0 + R0_init` (with founder cases `I0`
initialized in stage-1 immunity), cancellation-free Poisson/NegBin observation
likelihood, and exact `O(K (L_max + n_wane))` reverse-mode gradients.

Notes:
- Each recovered stage advances at most one stage per step with probability
  `p_w = 1 - exp(-n_wane * ω * dt)`, giving a discrete negative-binomial
  waiting time with mean `n_wane * dt / p_w` (approaching `1 / ω` as
  `n_wane * ω * dt -> 0`).
- Immunity starts upon infection onset while infectiousness is distributed
  across subsequent lags via the generation kernel.
- Unconstrained parameter vector layout `q` (Float64 evaluation; first-order
  ForwardDiff/ChainRulesCore supported via `sellke_posterior_logdensity`):
  1. `q[1]`: `log β0`,
  2. Optional `log ω` if `infer_waning = true` (default `true`),
  3. Optional `(a_1, b_1)` (2 entries) if `seasonal = true`,
  4. Optional `logit ρ` if `infer_rho = true`,
  5. Optional `log(kernel_scale)` and `log(kernel_shape)`,
  6. Optional `log(obs_disp)` if `obs_model === :negbin && infer_disp = true`.
"""
struct SellkeSIRSBridgePosterior <: AbstractSellkePosterior
    outbreak::TimeSeriesOutbreak
    n_wane::Int
    infer_waning::Bool
    fixed_waning::Float64
    seasonal::Bool
    period::Float64
    kernel::Symbol
    L_max::Int
    fixed_scale::Float64
    fixed_shape::Float64
    infer_kernel_scale::Bool
    infer_kernel_shape::Bool
    obs_model::Symbol
    fixed_rho::Float64
    infer_rho::Bool
    fixed_disp::Float64
    infer_disp::Bool
    λ_ext::Float64
    obs_bg::Float64
    R0_init::Float64
    prior_log_β0::Tuple{Float64, Float64}
    prior_log_ω::Tuple{Float64, Float64}
    prior_seasonal::Tuple{Float64, Float64}
    prior_logit_rho::Tuple{Float64, Float64}
    prior_log_scale::Tuple{Float64, Float64}
    prior_log_shape::Tuple{Float64, Float64}
    prior_log_disp::Tuple{Float64, Float64}
    function SellkeSIRSBridgePosterior(
        obs::TimeSeriesOutbreak;
        n_wane::Integer = 2,
        infer_waning::Bool = true,
        fixed_waning::Real = 0.0,
        seasonal::Bool = false,
        period::Real = 52.0,
        kernel::Symbol = :gamma,
        L_max::Integer = 6,
        fixed_scale::Real = 1.5,
        fixed_shape::Real = 2.5,
        infer_kernel_scale::Bool = false,
        infer_kernel_shape::Bool = false,
        obs_model::Symbol = :poisson,
        fixed_rho::Real = 1.0,
        infer_rho::Bool = false,
        fixed_disp::Real = 10.0,
        infer_disp::Bool = false,
        λ_ext::Real = 0.0,
        obs_bg::Real = 0.05,
        R0_init::Real = 0.0,
        prior_log_β0::Tuple{Real, Real} = (log(1.8), 1.0),
        prior_log_ω::Tuple{Real, Real} = (log(0.02), 1.5),
        prior_seasonal::Tuple{Real, Real} = (0.0, 0.5),
        prior_logit_rho::Tuple{Real, Real} = (0.0, 1.5),
        prior_log_scale::Tuple{Real, Real} = (log(1.5), 0.7),
        prior_log_shape::Tuple{Real, Real} = (log(2.5), 0.7),
        prior_log_disp::Tuple{Real, Real} = (log(10.0), 1.0),
    )
        nw = Int(n_wane)
        nw >= 1 || throw(ArgumentError("n_wane must be >= 1."))
        obs_model in (:poisson, :negbin) || throw(ArgumentError("obs_model must be :poisson or :negbin."))
        kernel in (:single_lag, :gamma, :weibull) || throw(ArgumentError("Unsupported kernel=$kernel."))
        Lm = kernel === :single_lag ? 1 : Int(L_max)
        Lm >= 1 || throw(ArgumentError("L_max must be >= 1."))
        if Lm == 1 && (infer_kernel_scale || infer_kernel_shape)
            throw(ArgumentError("Cannot infer kernel parameters when L_max == 1."))
        end
        if obs_model !== :negbin && infer_disp
            throw(ArgumentError("infer_disp = true requires obs_model = :negbin."))
        end
        obs_copy = TimeSeriesOutbreak(obs.S0, obs.I0, copy(obs.y_obs); dt = obs.dt)
        fw = Float64(fixed_waning)
        per = Float64(period); fsc = Float64(fixed_scale); fsh = Float64(fixed_shape)
        frho = Float64(fixed_rho); fdisp = Float64(fixed_disp)
        lext = Float64(λ_ext); obg = Float64(obs_bg); r0i = Float64(R0_init)
        (isfinite(fw) && fw >= 0.0 &&
         isfinite(per) && per > 0.0 && isfinite(fsc) && fsc > 0.0 && isfinite(fsh) && fsh > 0.0 &&
         isfinite(frho) && 0.0 < frho <= 1.0 && isfinite(fdisp) && fdisp > 0.0 &&
         isfinite(lext) && lext >= 0.0 && isfinite(obg) && obg > 0.0 && isfinite(r0i) && r0i >= 0.0) ||
            throw(ArgumentError("Invalid scalar hyperparameters in SellkeSIRSBridgePosterior."))
        return new(
            obs_copy, nw, infer_waning, fw, seasonal, per, kernel, Lm, fsc, fsh,
            infer_kernel_scale, infer_kernel_shape,
            obs_model, frho, infer_rho, fdisp, infer_disp, lext, obg, r0i,
            _checked_normal_prior(prior_log_β0, "prior_log_β0"),
            _checked_normal_prior(prior_log_ω, "prior_log_ω"),
            _checked_normal_prior(prior_seasonal, "prior_seasonal"),
            _checked_normal_prior(prior_logit_rho, "prior_logit_rho"),
            _checked_normal_prior(prior_log_scale, "prior_log_scale"),
            _checked_normal_prior(prior_log_shape, "prior_log_shape"),
            _checked_normal_prior(prior_log_disp, "prior_log_disp"),
        )
    end
end

function posterior_dim(p::SellkeSIRSBridgePosterior)::Int
    return 1 + (p.infer_waning ? 1 : 0) + (p.seasonal ? 2 : 0) + (p.infer_rho ? 1 : 0) +
           (p.infer_kernel_scale ? 1 : 0) + (p.infer_kernel_shape ? 1 : 0) +
           (p.infer_disp ? 1 : 0)
end

function logdensity_and_gradient(p::SellkeSIRSBridgePosterior, q::AbstractVector{<:Real})
    D = posterior_dim(p)
    length(q) == D || throw(DimensionMismatch("Expected q of length $D, got $(length(q))."))
    qf = _materialize_vec(Float64, q)
    grad = zeros(Float64, D)
    any(!isfinite, qf) && return (logp = -Inf, grad = grad)

    lp = 0.0
    c_norm = -0.5 * log(2.0 * pi)

    # Prior on log β0
    lβ0 = qf[1]
    β0 = exp(lβ0)
    !isfinite(β0) && return (logp = -Inf, grad = zeros(Float64, D))
    z1 = (lβ0 - p.prior_log_β0[1]) / p.prior_log_β0[2]
    lp += -0.5 * z1 * z1 - log(p.prior_log_β0[2]) + c_norm
    grad[1] += -z1 / p.prior_log_β0[2]

    idx = 1
    ω = p.fixed_waning; ω_idx = 0
    if p.infer_waning
        idx += 1; ω_idx = idx
        lω = qf[ω_idx]; ω = exp(lω)
        !isfinite(ω) && return (logp = -Inf, grad = zeros(Float64, D))
        z2 = (lω - p.prior_log_ω[1]) / p.prior_log_ω[2]
        lp += -0.5 * z2 * z2 - log(p.prior_log_ω[2]) + c_norm
        grad[ω_idx] += -z2 / p.prior_log_ω[2]
    end

    a1 = 0.0; b1 = 0.0; seas_idx = 0
    if p.seasonal
        seas_idx = idx + 1; idx += 2
        a1 = qf[seas_idx]; b1 = qf[seas_idx + 1]
        ms, ss = p.prior_seasonal
        za = (a1 - ms) / ss; zb = (b1 - ms) / ss
        lp += -0.5 * (za * za + zb * zb) - 2.0 * log(ss) + 2.0 * c_norm
        grad[seas_idx] += -za / ss
        grad[seas_idx + 1] += -zb / ss
    end

    ρ = p.fixed_rho; ρ_idx = 0
    if p.infer_rho
        idx += 1; ρ_idx = idx
        ηρ = qf[ρ_idx]
        ρ = _ld_sigmoid_logs(ηρ).p
        mr, sr = p.prior_logit_rho
        zr = (ηρ - mr) / sr
        lp += -0.5 * zr * zr - log(sr) + c_norm
        grad[ρ_idx] += -zr / sr
    end

    sc = p.fixed_scale; sc_idx = 0
    if p.infer_kernel_scale
        idx += 1; sc_idx = idx
        lsc = qf[sc_idx]; sc = exp(lsc)
        (!isfinite(sc) || sc <= 0.0) && return (logp = -Inf, grad = zeros(Float64, D))
        ms, ss = p.prior_log_scale
        zs = (lsc - ms) / ss
        lp += -0.5 * zs * zs - log(ss) + c_norm
        grad[sc_idx] += -zs / ss
    end

    sh = p.fixed_shape; sh_idx = 0
    if p.infer_kernel_shape
        idx += 1; sh_idx = idx
        lsh = qf[sh_idx]; sh = exp(lsh)
        (!isfinite(sh) || sh <= 0.0) && return (logp = -Inf, grad = zeros(Float64, D))
        mk, sk = p.prior_log_shape
        zk = (lsh - mk) / sk
        lp += -0.5 * zk * zk - log(sk) + c_norm
        grad[sh_idx] += -zk / sk
    end

    disp = p.fixed_disp; disp_idx = 0
    if p.infer_disp
        idx += 1; disp_idx = idx
        ld = qf[disp_idx]; disp = exp(ld)
        (!isfinite(disp) || disp <= 0.0) && return (logp = -Inf, grad = zeros(Float64, D))
        md, sd = p.prior_log_disp
        zd = (ld - md) / sd
        lp += -0.5 * zd * zd - log(sd) + c_norm
        grad[disp_idx] += -zd / sd
    end

    obs = p.outbreak
    ys = obs.y_obs
    K = length(ys)
    dt = obs.dt
    S0 = Float64(obs.S0); I0 = Float64(obs.I0); N = S0 + I0 + p.R0_init
    inv_N = 1.0 / N
    nw = p.n_wane
    Lm = p.L_max

    kw = if Lm == 1
        (w = Float64[1.0], log_w = Float64[0.0], dlog_scale = Float64[0.0], dlog_shape = Float64[0.0])
    else
        _discrete_gen_kernel_and_dlog(p.kernel, Lm, dt, sc, sh)
    end
    any(!isfinite, kw.w) && return (logp = -Inf, grad = zeros(Float64, D))
    w_k = kw.w

    # Discrete Erlang waning step probability p_w = 1 - exp(-n_wane * ω * dt)
    x_w = Float64(nw) * ω * dt
    em_w = exp(-x_w)
    p_w = -expm1(-x_w)
    dpw_dlogω = x_w * em_w

    # Forward trajectory pass
    S_prev = Vector{Float64}(undef, K)
    R_prev = Matrix{Float64}(undef, nw, K)
    C_vec = Vector{Float64}(undef, K)
    Δ_vec = Vector{Float64}(undef, K)
    pres_vec = Vector{Float64}(undef, K)
    β_vec = Vector{Float64}(undef, K)
    cos_vec = Vector{Float64}(undef, K)
    sin_vec = Vector{Float64}(undef, K)

    S_cur = S0
    R_cur = zeros(Float64, nw)
    R_cur[1] = p.R0_init + I0 # Exact conservation: S_cur + sum(R_cur) == S0 + I0 + R0_init == N
    g_C = zeros(Float64, K)
    g_ρ_raw = 0.0
    g_log_disp = 0.0
    obg = p.obs_bg

    @inbounds for m in 1:K
        S_prev[m] = S_cur
        for s in 1:nw
            R_prev[s, m] = R_cur[s]
        end
        if p.seasonal
            ph = 2.0 * pi * Float64(m) * dt / p.period
            cm_ph = cos(ph); sm_ph = sin(ph)
            cos_vec[m] = cm_ph; sin_vec[m] = sm_ph
            βm = β0 * exp(a1 * cm_ph + b1 * sm_ph)
        else
            cos_vec[m] = 0.0; sin_vec[m] = 0.0
            βm = β0
        end
        !isfinite(βm) && return (logp = -Inf, grad = zeros(Float64, D))
        β_vec[m] = βm

        pres = 0.0
        l_lim = min(m, Lm)
        for l in 1:l_lim
            I_prev = (m - l == 0) ? I0 : C_vec[m - l]
            pres += w_k[l] * I_prev
        end
        pres_vec[m] = pres
        Δm = p.λ_ext * dt + (βm * inv_N) * pres
        !isfinite(Δm) && return (logp = -Inf, grad = zeros(Float64, D))
        Δ_vec[m] = Δm
        em = exp(-Δm)
        qm = -expm1(-Δm)
        cm = S_cur * qm
        C_vec[m] = cm

        # Observation log-likelihood (cancellation-free Negative Binomial as κ -> ∞)
        ym_int = ys[m]
        ym = Float64(ym_int)
        μm = obg + ρ * cm
        if p.obs_model === :poisson
            lp += (ym_int > 0 ? ym * log(μm) : 0.0) - μm - loggamma(ym + 1.0)
            g_μ = (ym_int > 0 ? ym / μm : 0.0) - 1.0
        else
            nb = _stable_negbin_ll_and_grads(ym_int, μm, disp, p.infer_disp)
            lp += nb.ll
            g_μ = nb.g_μ
            p.infer_disp && (g_log_disp += nb.g_logκ)
        end
        g_C[m] += g_μ * ρ
        if p.infer_rho
            g_ρ_raw += g_μ * cm
        end

        # Advance state (exact population conservation S_m + ∑_s R_m^(s) == N)
        S_next = S_cur * em + p_w * R_cur[nw]
        for s in nw:-1:2
            R_cur[s] = R_cur[s] * em_w + p_w * R_cur[s - 1]
        end
        R_cur[1] = R_cur[1] * em_w + cm
        S_cur = S_next
    end

    # Exact O(K (L_max + n_wane)) reverse-mode sweep
    g_S = 0.0
    g_R = zeros(Float64, nw)
    g_R_prev = zeros(Float64, nw)
    bar_pw = 0.0
    bar_w = zeros(Float64, Lm)
    g_logβ0 = 0.0
    g_a1 = 0.0; g_b1 = 0.0

    @inbounds for m in K:-1:1
        Sm1 = S_prev[m]
        Δm = Δ_vec[m]
        em = exp(-Δm)
        qm = -expm1(-Δm)
        tot_gC = g_C[m] + g_R[1]
        gΔ = (tot_gC - g_S) * (Sm1 * em)

        # Waning probability adjoint
        bar_pw += g_S * R_prev[nw, m] - g_R[1] * R_prev[1, m]
        for s in 2:nw
            bar_pw += g_R[s] * (R_prev[s - 1, m] - R_prev[s, m])
        end

        # Transmission & seasonal adjoints
        g_logβm = gΔ * (β_vec[m] * inv_N * pres_vec[m])
        g_logβ0 += g_logβm
        if p.seasonal
            g_a1 += g_logβm * cos_vec[m]
            g_b1 += g_logβm * sin_vec[m]
        end

        # Lag kernel & earlier C_{m-l} adjoints
        coef_Δ = gΔ * (β_vec[m] * inv_N)
        l_lim = min(m, Lm)
        for l in 1:l_lim
            if m - l >= 1
                g_C[m - l] += coef_Δ * w_k[l]
            end
            if Lm > 1
                I_prev = (m - l == 0) ? I0 : C_vec[m - l]
                bar_w[l] += coef_Δ * I_prev
            end
        end

        # Backpropagate to S_{m-1} and R_{m-1}
        g_S_prev = tot_gC * qm + g_S * em
        for s in 1:nw
            next_stage_adj = (s == nw) ? g_S : g_R[s + 1]
            g_R_prev[s] = g_R[s] * em_w + next_stage_adj * p_w
        end
        g_S = g_S_prev
        g_R, g_R_prev = g_R_prev, g_R
    end

    grad[1] += g_logβ0
    if p.infer_waning
        grad[ω_idx] += bar_pw * dpw_dlogω
    end
    if p.seasonal
        grad[seas_idx] += g_a1
        grad[seas_idx + 1] += g_b1
    end
    if p.infer_rho
        grad[ρ_idx] += g_ρ_raw * ρ * (1.0 - ρ)
    end
    if Lm > 1 && (p.infer_kernel_scale || p.infer_kernel_shape)
        dot_bw = dot(w_k, bar_w)
        g_lsc = 0.0; g_lsh = 0.0
        @inbounds for l in 1:Lm
            bu = w_k[l] * (bar_w[l] - dot_bw)
            g_lsc += bu * kw.dlog_scale[l]
            g_lsh += bu * kw.dlog_shape[l]
        end
        if p.infer_kernel_scale
            grad[sc_idx] += g_lsc
        end
        if p.infer_kernel_shape
            grad[sh_idx] += g_lsh
        end
    end
    if p.infer_disp
        grad[disp_idx] += g_log_disp
    end

    if !isfinite(lp) || !all(isfinite, grad)
        return (logp = -Inf, grad = zeros(Float64, D))
    end
    return (logp = lp, grad = grad)
end

# ---------------------------------------------------------------------------
# 2. Model 3B: Multi-Strain Competing-Risk & Cross-Immunity Sellke Bridge
# ---------------------------------------------------------------------------

"""
    MultiStrainOutbreak(S0, I0_by_strain, Y_obs; dt = 1.0)

Multi-strain daily/weekly surveillance outbreak record for `M >= 2` strains:
- `S0::Int`: initially naive susceptibles (`>= 1`),
- `I0_by_strain::Vector{Int}`: nonnegative initial cases per strain (length `M`;
  may be all zero for import-only outbreaks when `λ_ext > 0`),
- `Y_obs::Matrix{Int}`: `K × M` nonnegative integer observed strain-specific case counts,
- `dt::Float64`: surveillance interval width.
"""
struct MultiStrainOutbreak
    S0::Int
    I0_by_strain::Vector{Int}
    Y_obs::Matrix{Int}
    dt::Float64
    function MultiStrainOutbreak(
        S0::Integer,
        I0_by_strain::AbstractVector{<:Integer},
        Y_obs::AbstractMatrix{<:Integer};
        dt::Real = 1.0,
    )
        s0 = Int(S0)
        s0 >= 1 || throw(ArgumentError("S0 must be >= 1."))
        i0v = _materialize_vec(Int, I0_by_strain)
        M = length(i0v)
        M >= 2 || throw(ArgumentError("MultiStrainOutbreak requires M >= 2 strains."))
        all(>=(0), i0v) ||
            throw(ArgumentError("I0_by_strain entries must be >= 0."))
        Base.require_one_based_indexing(Y_obs)
        K, M_y = size(Y_obs)
        (K >= 1 && M_y == M) ||
            throw(DimensionMismatch("Y_obs must be K × M with K >= 1 and M=$M; got $(size(Y_obs))."))
        Ym = Int.(Matrix(Y_obs))
        all(>=(0), Ym) || throw(ArgumentError("Y_obs counts must be nonnegative."))
        dtf = Float64(dt)
        (isfinite(dtf) && dtf > 0.0) || throw(ArgumentError("dt must be finite and > 0."))
        return new(s0, i0v, Ym, dtf)
    end
end

"""
    simulate_multistrain_outbreak(S0, I0_by_strain, β_by_strain, χ_mat, K;
                                  waning_rate = 0.0, kernel = :gamma, L_max = 6,
                                  kernel_scale = 1.5, kernel_shape = 2.5,
                                  dt = 1.0, λ_ext = zeros(length(I0_by_strain)),
                                  obs_model = :poisson, ρ = 1.0, obs_bg = 0.05, obs_disp = 10.0,
                                  seed = 1)

Simulate a stochastic finite-population multi-strain competing-risk Sellke
outbreak with cross-immunity matrix `χ_mat` (`χ[a, b] ∈ [0, 1]` = reduction in
susceptibility to strain `b` after infection by strain `a`, `χ[a, a] == 1`).

Founder cases `I0_by_strain[a]` are initialized in single-strain immune state
`S^(a)` so total population `N = S0 + ∑_a I0_a` is conserved exactly at every
step (`S^(0) + ∑_a S^(a) + R_multi == N`). For `M >= 3`, individuals infected
by two distinct strains enter the universal multi-infection immune class
`R_multi` until waning.
"""
function simulate_multistrain_outbreak(
    S0::Integer,
    I0_by_strain::AbstractVector{<:Integer},
    β_by_strain::AbstractVector{<:Real},
    χ_mat::AbstractMatrix{<:Real},
    K::Integer;
    waning_rate::Real = 0.0,
    kernel::Symbol = :gamma,
    L_max::Integer = 6,
    kernel_scale::Real = 1.5,
    kernel_shape::Real = 2.5,
    dt::Real = 1.0,
    λ_ext::AbstractVector{<:Real} = zeros(Float64, length(I0_by_strain)),
    obs_model::Symbol = :poisson,
    ρ::Real = 1.0,
    obs_bg::Real = 0.05,
    obs_disp::Real = 10.0,
    seed::Integer = 1,
)
    s0 = Int(S0); Kf = Int(K)
    (s0 >= 1 && Kf >= 1) || throw(ArgumentError("S0 and K must be >= 1."))
    i0v = _materialize_vec(Int, I0_by_strain)
    M = length(i0v)
    M >= 2 || throw(ArgumentError("simulate_multistrain_outbreak requires M >= 2 strains."))
    all(>=(0), i0v) || throw(ArgumentError("I0_by_strain entries must be >= 0."))

    βv = _materialize_vec(Float64, β_by_strain)
    lext = _materialize_vec(Float64, λ_ext)
    (length(βv) == M && length(lext) == M && size(χ_mat) == (M, M)) ||
        throw(DimensionMismatch("Inconsistent strain dimensions for M=$M."))
    all(x -> isfinite(x) && x >= 0.0, βv) ||
        throw(ArgumentError("β_by_strain entries must be finite and >= 0."))
    all(x -> isfinite(x) && x >= 0.0, lext) ||
        throw(ArgumentError("λ_ext entries must be finite and >= 0."))
    (sum(i0v) >= 1 || any(>(0.0), lext)) ||
        throw(ArgumentError("Need either positive initial cases or positive λ_ext."))

    χ = Float64.(Matrix(χ_mat))
    all(x -> isfinite(x) && 0.0 <= x <= 1.0, χ) ||
        throw(ArgumentError("Cross-immunity χ entries must be finite and lie in [0, 1]."))
    all(a -> χ[a, a] == 1.0, 1:M) ||
        throw(ArgumentError("Cross-immunity diagonal χ[a, a] must equal 1.0."))

    wr = Float64(waning_rate); dtf = Float64(dt)
    ksc = Float64(kernel_scale); ksh = Float64(kernel_shape)
    rhof = Float64(ρ); obg = Float64(obs_bg); odisp = Float64(obs_disp)
    (isfinite(wr) && wr >= 0.0 && isfinite(dtf) && dtf > 0.0 &&
     isfinite(ksc) && ksc > 0.0 && isfinite(ksh) && ksh > 0.0 &&
     isfinite(rhof) && 0.0 < rhof <= 1.0 && isfinite(obg) && obg > 0.0 &&
     isfinite(odisp) && odisp > 0.0) ||
        throw(ArgumentError("Invalid scalar parameters in simulate_multistrain_outbreak."))
    obs_model in (:poisson, :negbin) || throw(ArgumentError("obs_model must be :poisson or :negbin."))
    kernel in (:single_lag, :gamma, :weibull) || throw(ArgumentError("Unsupported kernel=$kernel."))
    Lm = kernel === :single_lag ? 1 : Int(L_max)
    Lm >= 1 || throw(ArgumentError("L_max must be >= 1."))
    kw = Lm == 1 ? Float64[1.0] : _discrete_gen_kernel_and_dlog(kernel, Lm, dtf, ksc, ksh).w
    all(x -> isfinite(x) && x >= 0.0, kw) ||
        throw(ArgumentError("Kernel parameters produced nonfinite generation weights."))

    N = Float64(s0) + sum(Float64, i0v)
    rng = Random.Xoshiro(UInt64(seed))

    S_naive = s0
    S_str = copy(i0v) # Exact total population conservation: S_naive + sum(S_str) + R_multi == N
    R_multi = 0
    p_w = wr > 0.0 ? -expm1(-wr * dtf) : 0.0

    C_true = zeros(Int, Kf, M)
    Y_obs = zeros(Int, Kf, M)
    probs = Vector{Float64}(undef, M + 1)
    h_buf = Vector{Float64}(undef, M)
    p_buf = Vector{Float64}(undef, M)

    for m in 1:Kf
        Δ = Vector{Float64}(undef, M)
        for b in 1:M
            pres = 0.0
            for l in 1:min(m, Lm)
                I_prev = (m - l == 0) ? Float64(i0v[b]) : Float64(C_true[m - l, b])
                pres += kw[l] * I_prev
            end
            Δ[b] = lext[b] * dtf + (βv[b] / N) * pres
            isfinite(Δ[b]) || throw(ArgumentError("Nonfinite hazard at step $m, strain $b."))
        end

        # Naive competing risk Multinomial draw
        cr0 = _competing_risk_probs!(p_buf, Δ)
        for b in 1:M
            probs[b] = p_buf[b]
        end
        probs[M + 1] = cr0.eD
        probs ./= sum(probs)
        draw0 = S_naive > 0 ? rand(rng, Multinomial(S_naive, probs)) : zeros(Int, M + 1)
        S_naive_surv = draw0[M + 1]

        # Single-strain experienced competing risk draws
        new_multi = 0
        S_str_surv = zeros(Int, M)
        for a in 1:M
            if S_str[a] == 0
                continue
            end
            for b in 1:M
                h_buf[b] = (a == b) ? 0.0 : (1.0 - χ[a, b]) * Δ[b]
            end
            cra = _competing_risk_probs!(p_buf, h_buf)
            for b in 1:M
                probs[b] = p_buf[b]
            end
            probs[M + 1] = cra.eD
            probs ./= sum(probs)
            da = rand(rng, Multinomial(S_str[a], probs))
            S_str_surv[a] = da[M + 1]
            for b in 1:M
                C_true[m, b] += da[b]
                new_multi += da[b]
            end
        end

        for b in 1:M
            C_true[m, b] += draw0[b]
        end

        # Optional waning back to naive S^(0)
        wane_str = [S_str_surv[a] > 0 && p_w > 0.0 ? rand(rng, Binomial(S_str_surv[a], clamp(p_w, 0.0, 1.0))) : 0 for a in 1:M]
        wane_R = (R_multi > 0 && p_w > 0.0) ? rand(rng, Binomial(R_multi, clamp(p_w, 0.0, 1.0))) : 0

        S_naive = S_naive_surv + sum(wane_str) + wane_R
        for a in 1:M
            S_str[a] = (S_str_surv[a] - wane_str[a]) + draw0[a]
        end
        R_multi = (R_multi - wane_R) + new_multi

        for b in 1:M
            μmb = obg + rhof * Float64(C_true[m, b])
            if obs_model === :poisson
                Y_obs[m, b] = rand(rng, Poisson(μmb))
            else
                Y_obs[m, b] = rand(rng, NegativeBinomial(odisp, odisp / (odisp + μmb)))
            end
        end
    end

    return (
        outbreak = MultiStrainOutbreak(s0, i0v, Y_obs; dt = dtf),
        true_cases = C_true,
        final_states = (S_naive = S_naive, S_strain = S_str, R_multi = R_multi),
    )
end

"""
    SellkeMultiStrainBridgePosterior(obs::MultiStrainOutbreak;
                                     symmetric_cross_immunity = false,
                                     infer_waning = false, fixed_waning = 0.0,
                                     kernel = :gamma, L_max = 6,
                                     fixed_scale = 1.5, fixed_shape = 2.5,
                                     infer_kernel_scale = false, infer_kernel_shape = false,
                                     obs_model = :poisson,
                                     fixed_rho = 1.0, infer_rho = false,
                                     fixed_disp = 10.0, infer_disp = false,
                                     λ_ext = zeros(length(obs.I0_by_strain)),
                                     obs_bg = 0.05,
                                     prior_log_β = (log(1.8), 1.0),
                                     prior_logit_χ = (0.0, 1.5),
                                     prior_log_ω = (log(0.02), 1.5),
                                     prior_logit_rho = (0.0, 1.5),
                                     prior_log_scale = (log(1.5), 0.7),
                                     prior_log_shape = (log(2.5), 0.7),
                                     prior_log_disp = (log(10.0), 1.0))

Differentiable deterministic mean-field multi-strain competing-risk Sellke
bridge for `M >= 2` strains with learnable cross-immunity matrix `χ_{ab} ∈ (0, 1)`
(`a` = prior infecting strain, `b` = challenge strain; asymmetric `M(M-1)`
off-diagonal entries or symmetric `M(M-1)/2` entries), optional waning immunity,
exact total-population conservation `S_m^(0) + ∑_a S_m^(a) + R_m = S0 + ∑_a I0_a`
(founder cases initialized in `S^(a)`), cancellation-free Poisson/NegBin
observation likelihood, and exact `O(K (M^2 + M L_max))` reverse-mode gradients
using normalized hazard-share adjoints (stable even at extreme hazards
`D > 10^150`).

Structural notes:
- For `M >= 3`, individuals infected by any two distinct strains transition
  into the shared universal-immunity class `R_multi` (two-infection
  universal-immunity closure until waning).
- Immunity starts upon infection onset while infectiousness is distributed
  across subsequent lags via the generation kernel.
- Unconstrained parameter vector layout `q` (Float64 evaluation; first-order
  ForwardDiff/ChainRulesCore supported via `sellke_posterior_logdensity`):
  1. `q[1:M]`: `log β_1 .. log β_M`,
  2. Off-diagonal `logit χ_{ab}`: `M(M-1)/2` pairs `(a < b)` if
     `symmetric_cross_immunity = true`, else `M(M-1)` ordered pairs `(a != b)` in
     row-major order,
  3. Optional `log ω` if `infer_waning = true`,
  4. Optional `logit ρ` if `infer_rho = true`,
  5. Optional `log(kernel_scale)` and `log(kernel_shape)`,
  6. Optional `log(obs_disp)` if `obs_model === :negbin && infer_disp = true`.
"""
struct SellkeMultiStrainBridgePosterior <: AbstractSellkePosterior
    outbreak::MultiStrainOutbreak
    symmetric_cross_immunity::Bool
    infer_waning::Bool
    fixed_waning::Float64
    kernel::Symbol
    L_max::Int
    fixed_scale::Float64
    fixed_shape::Float64
    infer_kernel_scale::Bool
    infer_kernel_shape::Bool
    obs_model::Symbol
    fixed_rho::Float64
    infer_rho::Bool
    fixed_disp::Float64
    infer_disp::Bool
    λ_ext::Vector{Float64}
    obs_bg::Float64
    prior_log_β::Tuple{Float64, Float64}
    prior_logit_χ::Tuple{Float64, Float64}
    prior_log_ω::Tuple{Float64, Float64}
    prior_logit_rho::Tuple{Float64, Float64}
    prior_log_scale::Tuple{Float64, Float64}
    prior_log_shape::Tuple{Float64, Float64}
    prior_log_disp::Tuple{Float64, Float64}
    function SellkeMultiStrainBridgePosterior(
        obs::MultiStrainOutbreak;
        symmetric_cross_immunity::Bool = false,
        infer_waning::Bool = false,
        fixed_waning::Real = 0.0,
        kernel::Symbol = :gamma,
        L_max::Integer = 6,
        fixed_scale::Real = 1.5,
        fixed_shape::Real = 2.5,
        infer_kernel_scale::Bool = false,
        infer_kernel_shape::Bool = false,
        obs_model::Symbol = :poisson,
        fixed_rho::Real = 1.0,
        infer_rho::Bool = false,
        fixed_disp::Real = 10.0,
        infer_disp::Bool = false,
        λ_ext::AbstractVector{<:Real} = zeros(Float64, length(obs.I0_by_strain)),
        obs_bg::Real = 0.05,
        prior_log_β::Tuple{Real, Real} = (log(1.8), 1.0),
        prior_logit_χ::Tuple{Real, Real} = (0.0, 1.5),
        prior_log_ω::Tuple{Real, Real} = (log(0.02), 1.5),
        prior_logit_rho::Tuple{Real, Real} = (0.0, 1.5),
        prior_log_scale::Tuple{Real, Real} = (log(1.5), 0.7),
        prior_log_shape::Tuple{Real, Real} = (log(2.5), 0.7),
        prior_log_disp::Tuple{Real, Real} = (log(10.0), 1.0),
    )
        obs_copy = MultiStrainOutbreak(obs.S0, copy(obs.I0_by_strain), copy(obs.Y_obs); dt = obs.dt)
        M = length(obs_copy.I0_by_strain)
        obs_model in (:poisson, :negbin) || throw(ArgumentError("obs_model must be :poisson or :negbin."))
        kernel in (:single_lag, :gamma, :weibull) || throw(ArgumentError("Unsupported kernel=$kernel."))
        Lm = kernel === :single_lag ? 1 : Int(L_max)
        Lm >= 1 || throw(ArgumentError("L_max must be >= 1."))
        if Lm == 1 && (infer_kernel_scale || infer_kernel_shape)
            throw(ArgumentError("Cannot infer kernel parameters when L_max == 1."))
        end
        if obs_model !== :negbin && infer_disp
            throw(ArgumentError("infer_disp = true requires obs_model = :negbin."))
        end
        lext = _materialize_vec(Float64, λ_ext)
        length(lext) == M && all(x -> isfinite(x) && x >= 0.0, lext) ||
            throw(ArgumentError("λ_ext must have length M=$M with finite nonnegative entries."))
        (sum(obs_copy.I0_by_strain) >= 1 || any(>(0.0), lext)) ||
            throw(ArgumentError("Need either positive initial cases or positive λ_ext."))
        fw = Float64(fixed_waning); fsc = Float64(fixed_scale); fsh = Float64(fixed_shape)
        frho = Float64(fixed_rho); fdisp = Float64(fixed_disp); obg = Float64(obs_bg)
        (isfinite(fw) && fw >= 0.0 && isfinite(fsc) && fsc > 0.0 && isfinite(fsh) && fsh > 0.0 &&
         isfinite(frho) && 0.0 < frho <= 1.0 && isfinite(fdisp) && fdisp > 0.0 &&
         isfinite(obg) && obg > 0.0) ||
            throw(ArgumentError("Invalid scalar hyperparameters in SellkeMultiStrainBridgePosterior."))
        return new(
            obs_copy, symmetric_cross_immunity, infer_waning, fw, kernel, Lm, fsc, fsh,
            infer_kernel_scale, infer_kernel_shape, obs_model, frho, infer_rho,
            fdisp, infer_disp, lext, obg,
            _checked_normal_prior(prior_log_β, "prior_log_β"),
            _checked_normal_prior(prior_logit_χ, "prior_logit_χ"),
            _checked_normal_prior(prior_log_ω, "prior_log_ω"),
            _checked_normal_prior(prior_logit_rho, "prior_logit_rho"),
            _checked_normal_prior(prior_log_scale, "prior_log_scale"),
            _checked_normal_prior(prior_log_shape, "prior_log_shape"),
            _checked_normal_prior(prior_log_disp, "prior_log_disp"),
        )
    end
end

function _ms_n_chi_params(p::SellkeMultiStrainBridgePosterior)::Int
    M = length(p.outbreak.I0_by_strain)
    return p.symmetric_cross_immunity ? div(M * (M - 1), 2) : M * (M - 1)
end

function posterior_dim(p::SellkeMultiStrainBridgePosterior)::Int
    M = length(p.outbreak.I0_by_strain)
    return M + _ms_n_chi_params(p) + (p.infer_waning ? 1 : 0) + (p.infer_rho ? 1 : 0) +
           (p.infer_kernel_scale ? 1 : 0) + (p.infer_kernel_shape ? 1 : 0) +
           (p.infer_disp ? 1 : 0)
end

# Helper: overflow/underflow-safe competing-risk reverse adjoint for a pool of size S
# facing hazards h_b = s_b * D (computed from h_max and scaled_sum = ∑ h_b / h_max)
# with infection adjoints eff_gC[b] and survival adjoint g_surv.
# Accumulates exact ∂L/∂h_b into g_h[b] and returns ∂L/∂S.
@inline function _competing_risk_adjoint!(
    g_h::AbstractVector{Float64},
    h::AbstractVector{Float64},
    eff_gC::AbstractVector{Float64},
    g_surv::Float64,
    S::Float64,
    h_max::Float64,
    scaled_sum::Float64,
    D::Float64,
    eD::Float64,
)::Float64
    M = length(h)
    if h_max <= 0.0
        @inbounds for b in 1:M
            g_h[b] = S * (eff_gC[b] - g_surv)
        end
        return g_surv
    end

    inv_ss = 1.0 / scaled_sum
    # Weighted average of eff_gC under normalized hazard shares s_b = h_b / D
    avg_C = 0.0
    @inbounds for b in 1:M
        s_b = (h[b] / h_max) * inv_ss
        avg_C += s_b * eff_gC[b]
    end

    if !isfinite(D) || D > 700.0
        # Saturated regime (eD == 0): q_b = s_b, ∂/∂h_b = (S / D) * (eff_gC[b] - avg_C)
        # Note: when D overflows Float64 (h_max * scaled_sum = Inf), divide sequentially by h_max then scaled_sum
        @inbounds for b in 1:M
            diff = eff_gC[b] - avg_C
            g_h[b] = diff == 0.0 ? 0.0 : ((S * diff) / h_max) * inv_ss
        end
        return avg_C
    else
        om = -expm1(-D)
        φ = D < 1e-3 ? _phi1_and_deriv(D).val : (om / D)
        g_S = avg_C * om + g_surv * eD
        term_e = S * eD * (avg_C - g_surv)
        @inbounds for b in 1:M
            g_h[b] = S * φ * (eff_gC[b] - avg_C) + term_e
        end
        return g_S
    end
end

function logdensity_and_gradient(p::SellkeMultiStrainBridgePosterior, q::AbstractVector{<:Real})
    D = posterior_dim(p)
    length(q) == D || throw(DimensionMismatch("Expected q of length $D, got $(length(q))."))
    qf = _materialize_vec(Float64, q)
    grad = zeros(Float64, D)
    any(!isfinite, qf) && return (logp = -Inf, grad = grad)

    obs = p.outbreak
    Y = obs.Y_obs
    K, M = size(Y)
    (length(obs.I0_by_strain) == M && length(p.λ_ext) == M) ||
        throw(DimensionMismatch("Inconsistent multi-strain outbreak dimensions."))
    dt = obs.dt
    S0 = Float64(obs.S0)
    i0v = Float64.(obs.I0_by_strain)
    N = S0 + sum(i0v)
    inv_N = 1.0 / N
    Lm = p.L_max

    lp = 0.0
    c_norm = -0.5 * log(2.0 * pi)

    # 1. Strain transmission rates β_1..β_M
    β = Vector{Float64}(undef, M)
    mβ, sβ = p.prior_log_β
    @inbounds for b in 1:M
        lb = qf[b]
        βb = exp(lb)
        !isfinite(βb) && return (logp = -Inf, grad = zeros(Float64, D))
        β[b] = βb
        zb = (lb - mβ) / sβ
        lp += -0.5 * zb * zb - log(sβ) + c_norm
        grad[b] += -zb / sβ
    end

    # 2. Cross-immunity matrix χ[a, b] (χ[a, a] = 1.0)
    χ = ones(Float64, M, M)
    χ_idx = zeros(Int, M, M)
    idx = M
    mχ, sχ = p.prior_logit_χ
    if p.symmetric_cross_immunity
        for a in 1:M, b in (a + 1):M
            idx += 1
            η = qf[idx]
            v = _ld_sigmoid_logs(η).p
            χ[a, b] = v; χ[b, a] = v
            χ_idx[a, b] = idx; χ_idx[b, a] = idx
            z = (η - mχ) / sχ
            lp += -0.5 * z * z - log(sχ) + c_norm
            grad[idx] += -z / sχ
        end
    else
        for a in 1:M, b in 1:M
            a == b && continue
            idx += 1
            η = qf[idx]
            v = _ld_sigmoid_logs(η).p
            χ[a, b] = v
            χ_idx[a, b] = idx
            z = (η - mχ) / sχ
            lp += -0.5 * z * z - log(sχ) + c_norm
            grad[idx] += -z / sχ
        end
    end

    ω = p.fixed_waning; ω_idx = 0
    if p.infer_waning
        idx += 1; ω_idx = idx
        lω = qf[ω_idx]; ω = exp(lω)
        !isfinite(ω) && return (logp = -Inf, grad = zeros(Float64, D))
        mw, sw = p.prior_log_ω
        zw = (lω - mw) / sw
        lp += -0.5 * zw * zw - log(sw) + c_norm
        grad[ω_idx] += -zw / sw
    end

    ρ = p.fixed_rho; ρ_idx = 0
    if p.infer_rho
        idx += 1; ρ_idx = idx
        ηρ = qf[ρ_idx]; ρ = _ld_sigmoid_logs(ηρ).p
        mr, sr = p.prior_logit_rho
        zr = (ηρ - mr) / sr
        lp += -0.5 * zr * zr - log(sr) + c_norm
        grad[ρ_idx] += -zr / sr
    end

    sc = p.fixed_scale; sc_idx = 0
    if p.infer_kernel_scale
        idx += 1; sc_idx = idx
        lsc = qf[sc_idx]; sc = exp(lsc)
        (!isfinite(sc) || sc <= 0.0) && return (logp = -Inf, grad = zeros(Float64, D))
        ms, ss = p.prior_log_scale
        zs = (lsc - ms) / ss
        lp += -0.5 * zs * zs - log(ss) + c_norm
        grad[sc_idx] += -zs / ss
    end

    sh = p.fixed_shape; sh_idx = 0
    if p.infer_kernel_shape
        idx += 1; sh_idx = idx
        lsh = qf[sh_idx]; sh = exp(lsh)
        (!isfinite(sh) || sh <= 0.0) && return (logp = -Inf, grad = zeros(Float64, D))
        mk, sk = p.prior_log_shape
        zk = (lsh - mk) / sk
        lp += -0.5 * zk * zk - log(sk) + c_norm
        grad[sh_idx] += -zk / sk
    end

    disp = p.fixed_disp; disp_idx = 0
    if p.infer_disp
        idx += 1; disp_idx = idx
        ld = qf[disp_idx]; disp = exp(ld)
        (!isfinite(disp) || disp <= 0.0) && return (logp = -Inf, grad = zeros(Float64, D))
        md, sd = p.prior_log_disp
        zd = (ld - md) / sd
        lp += -0.5 * zd * zd - log(sd) + c_norm
        grad[disp_idx] += -zd / sd
    end

    kw = if Lm == 1
        (w = Float64[1.0], log_w = Float64[0.0], dlog_scale = Float64[0.0], dlog_shape = Float64[0.0])
    else
        _discrete_gen_kernel_and_dlog(p.kernel, Lm, dt, sc, sh)
    end
    any(!isfinite, kw.w) && return (logp = -Inf, grad = zeros(Float64, D))
    w_k = kw.w

    x_w = ω * dt
    em_w = exp(-x_w)
    p_w = -expm1(-x_w)
    dpw_dlogω = x_w * em_w

    # Forward trajectory buffers
    S0_prev = Vector{Float64}(undef, K)
    Sa_prev = Matrix{Float64}(undef, M, K)
    R_prev = Vector{Float64}(undef, K)
    pres_mat = Matrix{Float64}(undef, M, K)
    Δ_mat = Matrix{Float64}(undef, M, K)
    D0_vec = Vector{Float64}(undef, K)
    eD0_vec = Vector{Float64}(undef, K)
    h0max_vec = Vector{Float64}(undef, K)
    ss0_vec = Vector{Float64}(undef, K)
    Da_mat = Matrix{Float64}(undef, M, K)
    eDa_mat = Matrix{Float64}(undef, M, K)
    hamax_mat = Matrix{Float64}(undef, M, K)
    ssa_mat = Matrix{Float64}(undef, M, K)
    C_mat = Matrix{Float64}(undef, M, K)
    Sa_surv_mat = Matrix{Float64}(undef, M, K)

    S0_cur = S0
    Sa_cur = copy(i0v) # Exact total population conservation: S0_cur + sum(Sa_cur) + R_cur == N
    R_cur = 0.0
    g_C = zeros(Float64, M, K)
    g_ρ_raw = 0.0
    g_log_disp = 0.0
    obg = p.obs_bg

    Δ_buf = Vector{Float64}(undef, M)
    h_buf = Vector{Float64}(undef, M)
    p_buf = Vector{Float64}(undef, M)
    c0_buf = Vector{Float64}(undef, M)

    @inbounds for m in 1:K
        S0_prev[m] = S0_cur
        R_prev[m] = R_cur
        for a in 1:M
            Sa_prev[a, m] = Sa_cur[a]
        end

        l_lim = min(m, Lm)
        for b in 1:M
            pres = 0.0
            for l in 1:l_lim
                I_prev = (m - l == 0) ? i0v[b] : C_mat[b, m - l]
                pres += w_k[l] * I_prev
            end
            pres_mat[b, m] = pres
            Δmb = p.λ_ext[b] * dt + (β[b] * inv_N) * pres
            !isfinite(Δmb) && return (logp = -Inf, grad = zeros(Float64, D))
            Δ_mat[b, m] = Δmb
            Δ_buf[b] = Δmb
        end

        # Naive competing-risk probabilities (normalized via h_max for extreme-hazard safety)
        cr0 = _competing_risk_probs!(p_buf, Δ_buf)
        D0_vec[m] = cr0.D; eD0_vec[m] = cr0.eD
        h0max_vec[m] = cr0.h_max; ss0_vec[m] = cr0.scaled_sum
        S0_surv = S0_cur * cr0.eD

        for b in 1:M
            c0b = S0_cur * p_buf[b]
            c0_buf[b] = c0b
            C_mat[b, m] = c0b
        end

        # Secondary competing-risk transitions from prior-strain-a hosts
        sum_Sa_surv = 0.0
        new_multi = 0.0
        for a in 1:M
            for b in 1:M
                h_buf[b] = (a == b) ? 0.0 : (1.0 - χ[a, b]) * Δ_buf[b]
            end
            cra = _competing_risk_probs!(p_buf, h_buf)
            Da_mat[a, m] = cra.D; eDa_mat[a, m] = cra.eD
            hamax_mat[a, m] = cra.h_max; ssa_mat[a, m] = cra.scaled_sum
            sas = Sa_cur[a] * cra.eD
            Sa_surv_mat[a, m] = sas
            sum_Sa_surv += sas
            for b in 1:M
                a == b && continue
                cab = Sa_cur[a] * p_buf[b]
                C_mat[b, m] += cab
                new_multi += cab
            end
        end

        # Observation log-likelihood for all M strains
        for b in 1:M
            ymb_int = Y[m, b]
            ymb = Float64(ymb_int)
            cmb = C_mat[b, m]
            μmb = obg + ρ * cmb
            if p.obs_model === :poisson
                lp += (ymb_int > 0 ? ymb * log(μmb) : 0.0) - μmb - loggamma(ymb + 1.0)
                g_μ = (ymb_int > 0 ? ymb / μmb : 0.0) - 1.0
            else
                nb = _stable_negbin_ll_and_grads(ymb_int, μmb, disp, p.infer_disp)
                lp += nb.ll
                g_μ = nb.g_μ
                p.infer_disp && (g_log_disp += nb.g_logκ)
            end
            g_C[b, m] += g_μ * ρ
            if p.infer_rho
                g_ρ_raw += g_μ * cmb
            end
        end

        # Exact total-population-conserving state update (S0 + ∑ Sa + R == N)
        S0_next = S0_surv + p_w * sum_Sa_surv + p_w * R_cur
        for a in 1:M
            Sa_cur[a] = em_w * Sa_surv_mat[a, m] + c0_buf[a]
        end
        R_cur = em_w * R_cur + new_multi
        S0_cur = S0_next
    end

    # Exact O(K (M^2 + M L_max)) reverse-mode adjoint sweep
    g_S0 = 0.0
    g_Sa = zeros(Float64, M)
    g_Sa_prev = zeros(Float64, M)
    g_R = 0.0
    bar_pw = 0.0
    bar_w = zeros(Float64, Lm)
    g_logβ = zeros(Float64, M)
    g_χ = zeros(Float64, M, M)
    g_Δ = Vector{Float64}(undef, M)
    eff_gC_buf = Vector{Float64}(undef, M)
    g_h_buf = Vector{Float64}(undef, M)

    @inbounds for m in K:-1:1
        s0m = S0_prev[m]
        rm = R_prev[m]

        # Waning adjoints from S0_next, Sa_next, R_next
        for a in 1:M
            bar_pw += (g_S0 - g_Sa[a]) * Sa_surv_mat[a, m]
        end
        bar_pw += (g_S0 - g_R) * rm

        g_S0_surv = g_S0
        g_R_prev = g_R * em_w + g_S0 * p_w

        # Naive competing-risk adjoints (C^(0)_b enters both g_C[b, m] and g_Sa[b])
        for b in 1:M
            Δ_buf[b] = Δ_mat[b, m]
            eff_gC_buf[b] = g_C[b, m] + g_Sa[b]
        end
        g_S0_prev = _competing_risk_adjoint!(
            g_Δ, Δ_buf, eff_gC_buf, g_S0_surv, s0m,
            h0max_vec[m], ss0_vec[m], D0_vec[m], eD0_vec[m],
        )

        # Secondary competing-risk adjoints from prior-strain-a hosts
        for a in 1:M
            sam = Sa_prev[a, m]
            g_sas = g_Sa[a] * em_w + g_S0 * p_w
            for b in 1:M
                h_buf[b] = (a == b) ? 0.0 : (1.0 - χ[a, b]) * Δ_buf[b]
                eff_gC_buf[b] = (a == b) ? 0.0 : (g_C[b, m] + g_R)
            end
            g_Sa_prev[a] = _competing_risk_adjoint!(
                g_h_buf, h_buf, eff_gC_buf, g_sas, sam,
                hamax_mat[a, m], ssa_mat[a, m], Da_mat[a, m], eDa_mat[a, m],
            )
            for b in 1:M
                a == b && continue
                g_tΔ = g_h_buf[b]
                g_Δ[b] += g_tΔ * (1.0 - χ[a, b])
                g_χ[a, b] += -g_tΔ * Δ_buf[b]
            end
        end

        # Propagate g_Δ[b] into β_b, lag weights w_l, and earlier C_{b, m-l}
        l_lim = min(m, Lm)
        for b in 1:M
            gΔb = g_Δ[b]
            if gΔb != 0.0
                g_logβ[b] += gΔb * (β[b] * inv_N * pres_mat[b, m])
                coef_b = gΔb * (β[b] * inv_N)
                for l in 1:l_lim
                    if m - l >= 1
                        g_C[b, m - l] += coef_b * w_k[l]
                    end
                    if Lm > 1
                        I_prev = (m - l == 0) ? i0v[b] : C_mat[b, m - l]
                        bar_w[l] += coef_b * I_prev
                    end
                end
            end
        end

        g_S0 = g_S0_prev
        g_R = g_R_prev
        g_Sa, g_Sa_prev = g_Sa_prev, g_Sa
    end

    @inbounds for b in 1:M
        grad[b] += g_logβ[b]
    end
    @inbounds for a in 1:M, b in 1:M
        a == b && continue
        ci = χ_idx[a, b]
        v = χ[a, b]
        grad[ci] += g_χ[a, b] * v * (1.0 - v)
    end
    if p.infer_waning
        grad[ω_idx] += bar_pw * dpw_dlogω
    end
    if p.infer_rho
        grad[ρ_idx] += g_ρ_raw * ρ * (1.0 - ρ)
    end
    if Lm > 1 && (p.infer_kernel_scale || p.infer_kernel_shape)
        dot_bw = dot(w_k, bar_w)
        g_lsc = 0.0; g_lsh = 0.0
        @inbounds for l in 1:Lm
            bu = w_k[l] * (bar_w[l] - dot_bw)
            g_lsc += bu * kw.dlog_scale[l]
            g_lsh += bu * kw.dlog_shape[l]
        end
        if p.infer_kernel_scale
            grad[sc_idx] += g_lsc
        end
        if p.infer_kernel_shape
            grad[sh_idx] += g_lsh
        end
    end
    if p.infer_disp
        grad[disp_idx] += g_log_disp
    end

    if !isfinite(lp) || !all(isfinite, grad)
        return (logp = -Inf, grad = zeros(Float64, D))
    end
    return (logp = lp, grad = grad)
end
