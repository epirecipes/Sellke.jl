# ===========================================================================
# Scalable Delayed, Right-Truncated & Imperfectly Reported Multi-Lag
# Time-Series Sellke Inference (Sellke.Experimental)
#
# Bridges the gap between the exact O(K L_max) complete-count bridge and the
# exact O(K S_0^3) single-lag HMM bridge for large populations (N >> 200)
# with multi-lag generation intervals, imperfect reporting ρ, reporting
# delays d_0..d_{D_max}, and optional reporting-triangle nowcasting:
#
#   1. `:mean_field` mode (O(K (L_max + D_max)), zero incidence latents):
#      Deterministic finite-population Sellke renewal recurrence
#        Δ_m = λ_ext * dt + (β_m / N) ∑_{l=1}^{min(m, L_max)} w_l I_{m-l}
#        C_m = S_{m-1} (1 - exp(-Δ_m)),   S_m = S_{m-1} exp(-Δ_m)
#      convolved through a learnable log-space reporting-delay kernel:
#        - Triangle cells (m + δ <= K): μ_{m,δ} = obs_bg / (D_max + 1) + ρ d_δ C_m
#        - Report-date totals: μ_m = (min(m, D_max + 1) / (D_max + 1)) obs_bg
#                                    + ρ ∑_{δ=0}^{min(m-1, D_max)} d_δ C_{m-δ}
#      (Exact aggregate distribution for Poisson; for Negative Binomial, cell
#      counts are independent NegBin in triangle mode while totals mode models
#      aggregate report-date overdispersion directly with dispersion `obs_disp`.)
#
#   2. `:latent_incidence` mode (O(K (L_max + D_max)), K smooth stick-breaking
#      incidence latents):
#      Parameterizes stochastic latent incidence via unconstrained stick-breaking
#      susceptible fractions f_m = σ(η_{C,m}) ∈ (0, 1):
#        C_m = S_{m-1} f_m,   S_m = S_{m-1} (1 - f_m)
#      with an **exact normalized Beta transition density** matching the exact
#      Sellke Binomial mean E[C_m | S_{m-1}, Δ_m] = S_{m-1} p_m and O(1/S)
#      matched variance S_{m-1}^2 p_m (1 - p_m) / (S_{m-1} + 1):
#        f_m | S_{m-1}, Δ_m ~ Beta(S_{m-1} p_m, S_{m-1} (1 - p_m)).
#      In unconstrained logit coordinates η_{C,m}, the sigmoid Jacobian cancels
#      cleanly to give the exact normalized transition log-density
#        log Γ(S_{m-1}) - log Γ(α_m) - log Γ(β_m) + α_m log f_m + β_m log(1 - f_m),
#      integrating identically to 1 over η_{C,m} ∈ (-∞, ∞) for all S_{m-1} > 0
#      and Δ_m > 0, with zero `1 - f_m` cancellation.
# ===========================================================================

# ---------------------------------------------------------------------------
# 1. Delayed & Reporting-Triangle Surveillance Data Container
# ---------------------------------------------------------------------------

"""
    DelayedTimeSeriesOutbreak(S0, I0, y_obs;
                              reporting_triangle = nothing,
                              dt = 1.0, check_totals = true)

Surveillance record for delayed, right-truncated, and imperfectly reported
multi-lag outbreaks in a closed population `N = S0 + I0`. When both `y_obs`
and `reporting_triangle` are supplied and `check_totals = true`, verifies that
diagonal sums `∑_{δ=0}^{min(t-1, D_max)} triangle[t - δ, δ + 1] == y_obs[t]`.
"""
struct DelayedTimeSeriesOutbreak
    S0::Int
    I0::Int
    N::Int
    y_obs::Vector{Int}
    reporting_triangle::Union{Nothing, Matrix{Int}}
    dt::Float64
    function DelayedTimeSeriesOutbreak(
        S0::Integer,
        I0::Integer,
        y_obs::AbstractVector{<:Integer};
        reporting_triangle::Union{Nothing, AbstractMatrix{<:Integer}} = nothing,
        dt::Real = 1.0,
        check_totals::Bool = true,
    )
        s0 = Int(S0); i0 = Int(I0)
        (s0 >= 1 && i0 >= 0 && s0 + i0 >= 1) ||
            throw(ArgumentError("Require S0 >= 1 and I0 >= 0."))
        ys = Int.(y_obs)
        K = length(ys)
        K >= 1 || throw(ArgumentError("y_obs must be non-empty."))
        all(y -> y >= 0, ys) || throw(ArgumentError("y_obs entries must be >= 0."))
        dtf = Float64(dt)
        (isfinite(dtf) && dtf > 0.0) || throw(ArgumentError("dt must be finite and > 0."))

        tri = if reporting_triangle === nothing
            nothing
        else
            tm = Int.(reporting_triangle)
            size(tm, 1) == K || throw(ArgumentError("reporting_triangle rows must equal length(y_obs)=$K."))
            size(tm, 2) >= 1 || throw(ArgumentError("reporting_triangle must have at least 1 delay column."))
            Dmax = size(tm, 2) - 1
            for m in 1:K, δ in 0:min(Dmax, K - m)
                tm[m, δ + 1] >= 0 ||
                    throw(ArgumentError("Observed reporting_triangle[$m, $(δ+1)] must be >= 0."))
            end
            if check_totals
                for t in 1:K
                    s_diag = 0
                    for δ in 0:min(t - 1, Dmax)
                        s_diag += tm[t - δ, δ + 1]
                    end
                    s_diag == ys[t] ||
                        throw(ArgumentError("reporting_triangle diagonal sum at t=$t ($s_diag) != y_obs[$t] ($(ys[t])); pass check_totals=false if independent."))
                end
            end
            tm
        end
        return new(s0, i0, s0 + i0, ys, tri, dtf)
    end
end

function _discrete_delay_kernel_and_dlog(D_max::Int, dt::Float64, scale::Float64, shape::Float64)
    M_bins = D_max + 1
    if M_bins == 1
        return (d = Float64[1.0], dlog_scale = Float64[0.0], dlog_shape = Float64[0.0])
    end
    log_u = Vector{Float64}(undef, M_bins)
    dlog_sc = Vector{Float64}(undef, M_bins)
    dlog_sh = Vector{Float64}(undef, M_bins)
    inv_sc = 1.0 / scale
    @inbounds for j in 1:M_bins
        a = (Float64(j) - 0.5) * dt
        la = log(a)
        log_u[j] = (shape - 1.0) * la - a * inv_sc
        dlog_sc[j] = a * inv_sc
        dlog_sh[j] = shape * la
    end
    m = maximum(log_u)
    isfinite(m) || return (d = fill(NaN, M_bins), dlog_scale = fill(NaN, M_bins), dlog_shape = fill(NaN, M_bins))
    d = Vector{Float64}(undef, M_bins)
    s = 0.0
    @inbounds for j in 1:M_bins
        v = exp(log_u[j] - m)
        d[j] = v
        s += v
    end
    inv_s = 1.0 / s
    @inbounds for j in 1:M_bins
        d[j] *= inv_s
    end
    return (d = d, dlog_scale = dlog_sc, dlog_shape = dlog_sh)
end

# Numerically stable Poisson / Negative Binomial count log-likelihood + exact derivative w.r.t. μ (L1)
@inline function _delayed_obs_logp_and_dmu(obs_model::Symbol, y::Int, μ::Float64, r::Float64)
    (isfinite(μ) && μ > 0.0) || return (lp = -Inf, dmu = 0.0)
    yf = Float64(y)
    if obs_model === :poisson
        lp = yf * log(μ) - μ - loggamma(yf + 1.0)
        dmu = yf / μ - 1.0
        return (lp = lp, dmu = dmu)
    elseif obs_model === :negbin
        rm = r + μ
        dmu = yf / μ - (yf + r) / rm
        # Avoid loggamma(y + r) - loggamma(r) & r*log(r/(r+μ)) cancellation at large dispersion r
        ratio = μ / r
        if ratio < 1e-8 && yf <= 1e4
            # Exact sum ∑_{k=0}^{y-1} log(1 + k/r) - (r + y) log1p(μ/r) + y log μ - log(y!)
            # Note: -r * log1p(ratio) = -μ + μ^2/(2r) - ... accurate for small ratio!
            sum_k = 0.0
            @inbounds for k in 0:(y - 1)
                sum_k += log1p(Float64(k) / r)
            end
            # Use log1p(ratio) = ratio - ratio^2/2 + ... via accurate helper
            l1p = ratio < 1e-12 ? (ratio * (1.0 - 0.5 * ratio)) : log1p(ratio)
            lp = sum_k - loggamma(yf + 1.0) + yf * log(μ) - (r + yf) * l1p
        else
            lp = loggamma(yf + r) - loggamma(r) - loggamma(yf + 1.0) -
                 r * log1p(ratio) + yf * (log(μ) - log(rm))
        end
        return (lp = lp, dmu = dmu)
    else
        throw(ArgumentError("Unsupported obs_model=$obs_model."))
    end
end

"""
    simulate_delayed_outbreak(S0, I0, β_series;
                              kernel = :gamma, L_max = 6,
                              kernel_scale = 1.5, kernel_shape = 2.5,
                              D_max = 4, delay_scale = 1.2, delay_shape = 2.0,
                              ρ = 0.6, obs_model = :negbin, obs_bg = 0.1,
                              obs_disp = 15.0, λ_ext = 0.0, dt = 1.0, seed = 1)

Forward simulator for a finite-population multi-lag stochastic Sellke outbreak
with imperfect reporting `ρ`, discrete reporting delays `d_0..d_{D_max}`, and
exact right-truncated reporting triangle `reporting_triangle[m, δ+1]` plus
matching aggregated report-date counts `y_obs[m]`.
"""
function simulate_delayed_outbreak(
    S0::Integer,
    I0::Integer,
    β_series::AbstractVector{<:Real};
    kernel::Symbol = :gamma,
    L_max::Integer = 6,
    kernel_scale::Real = 1.5,
    kernel_shape::Real = 2.5,
    D_max::Integer = 4,
    delay_scale::Real = 1.2,
    delay_shape::Real = 2.0,
    ρ::Real = 0.6,
    obs_model::Symbol = :negbin,
    obs_bg::Real = 0.1,
    obs_disp::Real = 15.0,
    λ_ext::Real = 0.0,
    dt::Real = 1.0,
    seed::Integer = 1,
)
    s0 = Int(S0); i0 = Int(I0); N = s0 + i0
    βs = Float64.(β_series); K = length(βs)
    Lm = kernel === :single_lag ? 1 : Int(L_max)
    Dm = Int(D_max)
    dtf = Float64(dt); ρf = Float64(ρ); bg = Float64(obs_bg); disp = Float64(obs_disp); lext = Float64(λ_ext)
    ksc = Float64(kernel_scale); ksh = Float64(kernel_shape)
    dsc = Float64(delay_scale); dsh = Float64(delay_shape)
    (s0 >= 1 && i0 >= 0 && K >= 1 && Lm >= 1 && Dm >= 0 &&
     all(b -> isfinite(b) && b >= 0.0, βs) &&
     isfinite(lext) && lext >= 0.0 && isfinite(dtf) && dtf > 0.0 &&
     isfinite(ρf) && 0.0 < ρf <= 1.0 && isfinite(bg) && bg > 0.0 &&
     isfinite(disp) && disp > 0.0 &&
     isfinite(ksc) && ksc > 0.0 && isfinite(ksh) && ksh > 0.0 &&
     isfinite(dsc) && dsc > 0.0 && isfinite(dsh) && dsh > 0.0) ||
        throw(ArgumentError("Invalid arguments to simulate_delayed_outbreak."))
    kernel in (:single_lag, :gamma, :weibull) ||
        throw(ArgumentError("Unsupported kernel=$kernel."))
    obs_model in (:poisson, :negbin) ||
        throw(ArgumentError("Unsupported obs_model=$obs_model."))

    kw = _discrete_gen_kernel_and_dlog(kernel, Lm, dtf, ksc, ksh).w
    dk = _discrete_delay_kernel_and_dlog(Dm, dtf, dsc, dsh).d
    rng = MersenneTwister(Int(seed))

    C_true = zeros(Int, K)
    S_rem = s0
    for m in 1:K
        pres = 0.0
        for l in 1:min(m, Lm)
            I_prev = (m - l == 0) ? Float64(i0) : Float64(C_true[m - l])
            pres += kw[l] * I_prev
        end
        Δ = lext * dtf + (βs[m] / Float64(N)) * pres
        p_inf = Δ <= 0.0 ? 0.0 : -expm1(-Δ)
        c = S_rem > 0 ? rand(rng, Binomial(S_rem, clamp(p_inf, 0.0, 1.0))) : 0
        C_true[m] = c
        S_rem -= c
    end

    tri = fill(-1, K, Dm + 1)
    y_rep = zeros(Int, K)
    for m in 1:K
        for δ in 0:min(Dm, K - m)
            μ_cell = bg / Float64(Dm + 1) + ρf * dk[δ + 1] * Float64(C_true[m])
            y_cell = if obs_model === :poisson
                rand(rng, Poisson(μ_cell))
            else
                p_nb = disp / (disp + μ_cell)
                rand(rng, NegativeBinomial(disp, p_nb))
            end
            tri[m, δ + 1] = y_cell
            y_rep[m + δ] += y_cell
        end
    end

    ob = DelayedTimeSeriesOutbreak(s0, i0, y_rep; reporting_triangle = tri, dt = dtf)
    return (outbreak = ob, true_incidence = C_true, gen_weights = kw, delay_weights = dk)
end

# ---------------------------------------------------------------------------
# 2. Scalable Delayed & Imperfectly Reported Multi-Lag Sellke Posterior
# ---------------------------------------------------------------------------

"""
    SellkeDelayedBridgePosterior(outbreak::DelayedTimeSeriesOutbreak; ...)

Differentiable multi-lag delayed & imperfectly reported Sellke posterior for
moderate-to-large populations (`N >> 200`):
- `mode = :mean_field`: deterministic finite-population Sellke renewal recurrence
  `C_m = S_{m-1}(1 - exp(-Δ_m))` with exact reverse-mode adjoints.
- `mode = :latent_incidence`: stick-breaking smooth stochastic incidence latents
  `C_m = S_{m-1} σ(η_{C,m})` with an exact normalized Beta transition density
  `f_m | S_{m-1}, Δ_m ~ Beta(S_{m-1} p_m, S_{m-1}(1 - p_m))` matching the exact
  Sellke Binomial mean `S_{m-1} p_m` (integrating identically to `1` over
  `η_{C,m} ∈ (-∞, ∞)`). Requires `I0 > 0 || λ_ext > 0`.
- `use_triangle = true`: conditions on the 2D right-truncated reporting triangle
  `reporting_triangle[m, δ+1]` (`m + δ <= K`, background `obs_bg / (D_max + 1)`
  per cell); `use_triangle = false` conditions on report-date totals `y_obs[m]`
  with exact cell-summed background `(min(m, D_max + 1) / (D_max + 1)) * obs_bg`.
"""
struct SellkeDelayedBridgePosterior <: AbstractSellkePosterior
    outbreak::DelayedTimeSeriesOutbreak
    mode::Symbol
    use_triangle::Bool
    obs_model::Symbol
    kernel::Symbol
    L_max::Int
    D_max::Int
    time_varying::Bool
    infer_rho::Bool
    fixed_rho::Float64
    infer_kernel_scale::Bool
    infer_kernel_shape::Bool
    fixed_kernel_scale::Float64
    fixed_kernel_shape::Float64
    infer_delay_scale::Bool
    infer_delay_shape::Bool
    fixed_delay_scale::Float64
    fixed_delay_shape::Float64
    obs_bg::Float64
    obs_disp::Float64
    λ_ext::Float64
    prior_log_β::Tuple{Float64, Float64}
    prior_rw_sd::Float64
    prior_rho_beta::Tuple{Float64, Float64}
    prior_log_kernel_scale::Tuple{Float64, Float64}
    prior_log_kernel_shape::Tuple{Float64, Float64}
    prior_log_delay_scale::Tuple{Float64, Float64}
    prior_log_delay_shape::Tuple{Float64, Float64}
    n_β::Int
    dim::Int
    function SellkeDelayedBridgePosterior(
        outbreak::DelayedTimeSeriesOutbreak;
        mode::Symbol = :mean_field,
        use_triangle::Bool = false,
        obs_model::Symbol = :negbin,
        kernel::Symbol = :gamma,
        L_max::Integer = 6,
        D_max::Integer = 4,
        time_varying::Bool = true,
        infer_rho::Bool = true,
        fixed_rho::Real = 0.6,
        infer_kernel_scale::Bool = false,
        infer_kernel_shape::Bool = false,
        fixed_kernel_scale::Real = 1.5,
        fixed_kernel_shape::Real = 2.5,
        infer_delay_scale::Bool = false,
        infer_delay_shape::Bool = false,
        fixed_delay_scale::Real = 1.2,
        fixed_delay_shape::Real = 2.0,
        obs_bg::Real = 0.1,
        obs_disp::Real = 15.0,
        λ_ext::Real = 0.0,
        prior_log_β::Tuple{Real, Real} = (0.0, 1.5),
        prior_rw_sd::Real = 0.35,
        prior_rho_beta::Tuple{Real, Real} = (2.0, 2.0),
        prior_log_kernel_scale::Tuple{Real, Real} = (0.0, 1.5),
        prior_log_kernel_shape::Tuple{Real, Real} = (log(2.5), 1.0),
        prior_log_delay_scale::Tuple{Real, Real} = (0.0, 1.5),
        prior_log_delay_shape::Tuple{Real, Real} = (log(2.0), 1.0),
    )
        mode in (:mean_field, :latent_incidence) ||
            throw(ArgumentError("mode must be :mean_field or :latent_incidence."))
        obs_model in (:poisson, :negbin) ||
            throw(ArgumentError("obs_model must be :poisson or :negbin."))
        kernel in (:single_lag, :gamma, :weibull) ||
            throw(ArgumentError("kernel must be :single_lag, :gamma, or :weibull."))
        K = length(outbreak.y_obs)
        Lm = kernel === :single_lag ? 1 : Int(L_max)
        Dm = Int(D_max)
        (Lm >= 1 && Dm >= 0) || throw(ArgumentError("Require L_max >= 1 and D_max >= 0."))
        if use_triangle
            outbreak.reporting_triangle !== nothing ||
                throw(ArgumentError("use_triangle=true requires outbreak.reporting_triangle."))
            size(outbreak.reporting_triangle, 2) == Dm + 1 ||
                throw(ArgumentError("D_max+1=$(Dm+1) must match size(reporting_triangle, 2)=$(size(outbreak.reporting_triangle, 2))."))
        end
        ik_sc = infer_kernel_scale && (kernel !== :single_lag)
        ik_sh = infer_kernel_shape && (kernel !== :single_lag)
        id_sc = infer_delay_scale && (Dm >= 1)
        id_sh = infer_delay_shape && (Dm >= 1)

        frho = Float64(fixed_rho); bg = Float64(obs_bg); disp = Float64(obs_disp); lext = Float64(λ_ext)
        fksc = Float64(fixed_kernel_scale); fksh = Float64(fixed_kernel_shape)
        fdsc = Float64(fixed_delay_scale); fdsh = Float64(fixed_delay_shape)
        rwsd = Float64(prior_rw_sd)
        (isfinite(frho) && 0.0 < frho <= 1.0 &&
         isfinite(bg) && bg > 0.0 && isfinite(disp) && disp > 0.0 &&
         isfinite(lext) && lext >= 0.0 &&
         isfinite(fksc) && fksc > 0.0 && isfinite(fksh) && fksh > 0.0 &&
         isfinite(fdsc) && fdsc > 0.0 && isfinite(fdsh) && fdsh > 0.0 &&
         isfinite(rwsd) && rwsd > 0.0) ||
            throw(ArgumentError("Invalid fixed or prior scale parameters in SellkeDelayedBridgePosterior."))

        (isfinite(Float64(prior_rho_beta[1])) && Float64(prior_rho_beta[1]) > 0.0 &&
         isfinite(Float64(prior_rho_beta[2])) && Float64(prior_rho_beta[2]) > 0.0) ||
            throw(ArgumentError("prior_rho_beta must have finite positive shape parameters."))

        for (nm, pr) in (
            ("prior_log_β", prior_log_β),
            ("prior_log_kernel_scale", prior_log_kernel_scale),
            ("prior_log_kernel_shape", prior_log_kernel_shape),
            ("prior_log_delay_scale", prior_log_delay_scale),
            ("prior_log_delay_shape", prior_log_delay_shape),
        )
            m, s = Float64(pr[1]), Float64(pr[2])
            (isfinite(m) && isfinite(s) && s > 0.0) ||
                throw(ArgumentError("$nm must have finite mean and positive finite SD."))
        end

        # M5: Reject structurally zero-force latent-incidence model
        if mode === :latent_incidence && outbreak.I0 == 0 && lext == 0.0
            throw(ArgumentError("mode=:latent_incidence requires I0 > 0 or λ_ext > 0 so infection pressure is strictly positive."))
        end

        n_β = time_varying ? K : 1
        n_lat = mode === :latent_incidence ? K : 0
        dim = n_β + (infer_rho ? 1 : 0) + (ik_sc ? 1 : 0) + (ik_sh ? 1 : 0) +
              (id_sc ? 1 : 0) + (id_sh ? 1 : 0) + n_lat
        return new(
            outbreak, mode, use_triangle, obs_model, kernel, Lm, Dm, time_varying,
            infer_rho, frho, ik_sc, ik_sh, fksc, fksh, id_sc, id_sh, fdsc, fdsh,
            bg, disp, lext,
            (Float64(prior_log_β[1]), Float64(prior_log_β[2])), rwsd,
            (Float64(prior_rho_beta[1]), Float64(prior_rho_beta[2])),
            (Float64(prior_log_kernel_scale[1]), Float64(prior_log_kernel_scale[2])),
            (Float64(prior_log_kernel_shape[1]), Float64(prior_log_kernel_shape[2])),
            (Float64(prior_log_delay_scale[1]), Float64(prior_log_delay_scale[2])),
            (Float64(prior_log_delay_shape[1]), Float64(prior_log_delay_shape[2])),
            n_β, dim,
        )
    end
end

posterior_dim(p::SellkeDelayedBridgePosterior) = p.dim

function logdensity_and_gradient(p::SellkeDelayedBridgePosterior, q::AbstractVector{<:Real})
    length(q) == p.dim || throw(DimensionMismatch("Expected q of length $(p.dim), got $(length(q))."))
    qf = Float64.(q)
    grad = zeros(Float64, p.dim)
    all(isfinite, qf) || return (logp = -Inf, grad = grad)

    ob = p.outbreak
    K = length(ob.y_obs)
    N = Float64(ob.N)
    inv_N = 1.0 / N
    dtf = ob.dt
    Lm = p.L_max
    Dm = p.D_max

    idx = 1
    η_β = Vector{Float64}(undef, p.n_β)
    @inbounds for i in 1:p.n_β
        η_β[i] = qf[idx]; idx += 1
    end
    βs = [exp(p.time_varying ? η_β[m] : η_β[1]) for m in 1:K]
    all(isfinite, βs) || return (logp = -Inf, grad = grad)

    idx_ρ = 0; ρ = p.fixed_rho; dρ_dη = 0.0
    logp = 0.0
    if p.infer_rho
        idx_ρ = idx; η_ρ = qf[idx]; idx += 1
        lp_r = _ts_logit_logprobs(η_ρ)
        ρ = exp(lp_r.log_ρ)
        om_ρ = exp(lp_r.log_1mρ)
        dρ_dη = ρ * om_ρ
        a_r, b_r = p.prior_rho_beta
        logp += a_r * lp_r.log_ρ + b_r * lp_r.log_1mρ - logbeta(a_r, b_r)
        grad[idx_ρ] += a_r * om_ρ - b_r * ρ
    end

    idx_ksc = 0; log_ksc = log(p.fixed_kernel_scale)
    if p.infer_kernel_scale
        idx_ksc = idx; log_ksc = qf[idx]; idx += 1
    end
    ksc = exp(log_ksc)

    idx_ksh = 0; log_ksh = log(p.fixed_kernel_shape)
    if p.infer_kernel_shape
        idx_ksh = idx; log_ksh = qf[idx]; idx += 1
    end
    ksh = exp(log_ksh)

    idx_dsc = 0; log_dsc = log(p.fixed_delay_scale)
    if p.infer_delay_scale
        idx_dsc = idx; log_dsc = qf[idx]; idx += 1
    end
    dsc = exp(log_dsc)

    idx_dsh = 0; log_dsh = log(p.fixed_delay_shape)
    if p.infer_delay_shape
        idx_dsh = idx; log_dsh = qf[idx]; idx += 1
    end
    dsh = exp(log_dsh)

    (isfinite(ksc) && ksc > 0.0 && isfinite(ksh) && ksh > 0.0 &&
     isfinite(dsc) && dsc > 0.0 && isfinite(dsh) && dsh > 0.0) ||
        return (logp = -Inf, grad = zeros(Float64, p.dim))

    off_ηC = idx - 1

    begin
        μ, σ = p.prior_log_β
        d0 = (η_β[1] - μ) / σ
        logp += -0.5 * d0 * d0 - log(σ) - 0.5 * log(2.0 * pi)
        grad[1] += -d0 / σ
        if p.time_varying && K >= 2
            inv_rw2 = 1.0 / (p.prior_rw_sd * p.prior_rw_sd)
            c_rw = -log(p.prior_rw_sd) - 0.5 * log(2.0 * pi)
            @inbounds for m in 2:K
                dm = η_β[m] - η_β[m - 1]
                logp += -0.5 * dm * dm * inv_rw2 + c_rw
                g_rw = dm * inv_rw2
                grad[m] -= g_rw
                grad[m - 1] += g_rw
            end
        end
    end
    for (flag, idx_p, val, pr) in (
        (p.infer_kernel_scale, idx_ksc, log_ksc, p.prior_log_kernel_scale),
        (p.infer_kernel_shape, idx_ksh, log_ksh, p.prior_log_kernel_shape),
        (p.infer_delay_scale,  idx_dsc, log_dsc, p.prior_log_delay_scale),
        (p.infer_delay_shape,  idx_dsh, log_dsh, p.prior_log_delay_shape),
    )
        if flag
            d = (val - pr[1]) / pr[2]
            logp += -0.5 * d * d - log(pr[2]) - 0.5 * log(2.0 * pi)
            grad[idx_p] += -d / pr[2]
        end
    end

    kw_res = _discrete_gen_kernel_and_dlog(p.kernel, Lm, dtf, ksc, ksh)
    dk_res = _discrete_delay_kernel_and_dlog(Dm, dtf, dsc, dsh)
    (all(isfinite, kw_res.w) && all(isfinite, dk_res.d)) ||
        return (logp = -Inf, grad = zeros(Float64, p.dim))
    kw = kw_res.w
    dk = dk_res.d

    S_prev = Vector{Float64}(undef, K)
    C_vec = Vector{Float64}(undef, K)
    Δ_vec = Vector{Float64}(undef, K)
    f_vec = zeros(Float64, K)
    om_vec = zeros(Float64, K)
    logf_vec = zeros(Float64, K)
    logom_vec = zeros(Float64, K)

    S_cur = Float64(ob.S0)
    @inbounds for m in 1:K
        S_prev[m] = S_cur
        pres = 0.0
        for l in 1:min(m, Lm)
            I_prev = (m - l == 0) ? Float64(ob.I0) : C_vec[m - l]
            pres += kw[l] * I_prev
        end
        Δm = p.λ_ext * dtf + (βs[m] * inv_N) * pres
        Δ_vec[m] = Δm
        if p.mode === :mean_field
            p_inf = Δm <= 0.0 ? 0.0 : -expm1(-Δm)
            cm = S_cur * p_inf
            C_vec[m] = cm
            S_cur = S_cur * exp(-Δm)
        else
            ηc = qf[off_ηC + m]
            lp_c = _ts_logit_logprobs(ηc)
            fm = exp(lp_c.log_ρ)
            om = exp(lp_c.log_1mρ)
            f_vec[m] = fm
            om_vec[m] = om
            logf_vec[m] = lp_c.log_ρ
            logom_vec[m] = lp_c.log_1mρ
            cm = S_cur * fm
            s_next = S_cur * om
            pm = Δm <= 0.0 ? 0.0 : -expm1(-Δm)
            qm = exp(-Δm)
            αm = S_cur * pm
            βm = S_cur * qm
            (cm > 0.0 && s_next > 0.0 && αm > 0.0 && βm > 0.0) ||
                return (logp = -Inf, grad = zeros(Float64, p.dim))
            C_vec[m] = cm
            # C1: Exact normalized Beta(S_{m-1} p_m, S_{m-1} (1 - p_m)) density in logit coords η_{C,m}
            # Jacobian f_m (1 - f_m) cancels -1 in exponents -> integrates identically to 1 over η ∈ R!
            logp += loggamma(S_cur) - loggamma(αm) - loggamma(βm) +
                    αm * lp_c.log_ρ + βm * lp_c.log_1mρ
            S_cur = s_next
        end
    end

    gC = zeros(Float64, K)
    gd = zeros(Float64, Dm + 1)
    g_ρ = 0.0

    if p.use_triangle
        tri = ob.reporting_triangle::Matrix{Int}
        bg_cell = p.obs_bg / Float64(Dm + 1)
        @inbounds for m in 1:K
            cm = C_vec[m]
            for δ in 0:min(Dm, K - m)
                d_val = dk[δ + 1]
                μ_cell = bg_cell + ρ * d_val * cm
                r_obs = _delayed_obs_logp_and_dmu(p.obs_model, tri[m, δ + 1], μ_cell, p.obs_disp)
                isfinite(r_obs.lp) || return (logp = -Inf, grad = zeros(Float64, p.dim))
                logp += r_obs.lp
                gμ = r_obs.dmu
                g_ρ += gμ * d_val * cm
                gd[δ + 1] += gμ * ρ * cm
                gC[m] += gμ * ρ * d_val
            end
        end
    else
        # C4: Exact cell-summed background (min(m, Dm+1) / (Dm+1)) * obs_bg
        bg_cell = p.obs_bg / Float64(Dm + 1)
        @inbounds for m in 1:K
            n_cells = min(m, Dm + 1)
            μ_m = Float64(n_cells) * bg_cell
            for δ in 0:min(m - 1, Dm)
                μ_m += ρ * dk[δ + 1] * C_vec[m - δ]
            end
            r_obs = _delayed_obs_logp_and_dmu(p.obs_model, ob.y_obs[m], μ_m, p.obs_disp)
            isfinite(r_obs.lp) || return (logp = -Inf, grad = zeros(Float64, p.dim))
            logp += r_obs.lp
            gμ = r_obs.dmu
            for δ in 0:min(m - 1, Dm)
                c_src = C_vec[m - δ]
                g_ρ += gμ * dk[δ + 1] * c_src
                gd[δ + 1] += gμ * ρ * c_src
                gC[m - δ] += gμ * ρ * dk[δ + 1]
            end
        end
    end

    if p.infer_rho
        grad[idx_ρ] += g_ρ * dρ_dη
    end

    if p.infer_delay_scale || p.infer_delay_shape
        dot_d = 0.0
        @inbounds for j in 1:(Dm + 1)
            dot_d += dk[j] * gd[j]
        end
        @inbounds for j in 1:(Dm + 1)
            u_bar = dk[j] * (gd[j] - dot_d)
            if p.infer_delay_scale
                grad[idx_dsc] += u_bar * dk_res.dlog_scale[j]
            end
            if p.infer_delay_shape
                grad[idx_dsh] += u_bar * dk_res.dlog_shape[j]
            end
        end
    end

    gS = 0.0
    gw = zeros(Float64, Lm)
    @inbounds for m in K:-1:1
        Sm1 = S_prev[m]
        Δm = Δ_vec[m]

        gΔ = 0.0
        if p.mode === :mean_field
            em = exp(-Δm)
            pm = Δm <= 0.0 ? 0.0 : -expm1(-Δm)
            gΔ = (gC[m] - gS) * (Sm1 * em)
            gS = gC[m] * pm + gS * em
        else
            fm = f_vec[m]
            om = om_vec[m]
            pm = -expm1(-Δm)
            qm = exp(-Δm)
            αm = Sm1 * pm
            βm = Sm1 * qm
            t_α = logf_vec[m] - digamma(αm)
            t_β = logom_vec[m] - digamma(βm)

            # Exact derivatives of normalized Beta transition in η_{C,m}
            gΔ = (Sm1 * qm) * (t_α - t_β)
            gSm1_trans = digamma(Sm1) + pm * t_α + qm * t_β
            # Direct η_{C,m} derivative of transition + downstream gC[m] and gS via C_m = Sm1*fm, S_m = Sm1*om
            grad[off_ηC + m] += (αm * om - βm * fm) + Sm1 * (gC[m] - gS) * (fm * om)
            gS = gSm1_trans + fm * gC[m] + om * gS
        end

        pres = 0.0
        for l in 1:min(m, Lm)
            I_prev = (m - l == 0) ? Float64(ob.I0) : C_vec[m - l]
            pres += kw[l] * I_prev
            gw[l] += gΔ * (βs[m] * inv_N) * I_prev
            if m - l >= 1
                gC[m - l] += gΔ * (βs[m] * inv_N) * kw[l]
            end
        end
        g_ηβ = gΔ * (βs[m] * inv_N) * pres
        if p.time_varying
            grad[m] += g_ηβ
        else
            grad[1] += g_ηβ
        end
    end

    if p.infer_kernel_scale || p.infer_kernel_shape
        dot_w = 0.0
        @inbounds for l in 1:Lm
            dot_w += kw[l] * gw[l]
        end
        @inbounds for l in 1:Lm
            u_bar = kw[l] * (gw[l] - dot_w)
            if p.infer_kernel_scale
                grad[idx_ksc] += u_bar * kw_res.dlog_scale[l]
            end
            if p.infer_kernel_shape
                grad[idx_ksh] += u_bar * kw_res.dlog_shape[l]
            end
        end
    end

    if !isfinite(logp) || !all(isfinite, grad)
        return (logp = -Inf, grad = zeros(Float64, p.dim))
    end
    return (logp = logp, grad = grad)
end
