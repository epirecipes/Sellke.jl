module SellkeForwardDiffExt

using ForwardDiff
using Sellke

const E = Sellke.Experimental

@inline function _check_first_order_dual(::Type{ForwardDiff.Dual{Tag, V, N}}) where {Tag, V, N}
    if V <: ForwardDiff.Dual
        throw(ArgumentError(
            "Nested ForwardDiff.Dual (2nd-order ForwardDiff over first-order analytical Sellke rules) " *
            "is not supported; use finite differences of the analytical gradient or sellke_laplace for Hessians."
        ))
    end
    return nothing
end

# Unified lane-safe contraction for all arities:
# - checks length consistency and iterates via zip (safe for arbitrary AbstractVectors),
# - returns zero partials cleanly when value is non-finite (rejected out-of-support state),
# - skips zero gradients AND zero partial lanes individually so 0 * Inf never contaminates
#   unrelated derivative lanes.
@inline function _pack_dual(val::Float64, grad::AbstractVector{Float64},
                            θ::AbstractVector{ForwardDiff.Dual{Tag, V, N}}) where {Tag, V, N}
    _check_first_order_dual(ForwardDiff.Dual{Tag, V, N})
    length(grad) == length(θ) ||
        throw(DimensionMismatch("Gradient length $(length(grad)) does not match Dual vector length $(length(θ))."))
    if !isfinite(val)
        return ForwardDiff.Dual{Tag}(val, zero(ForwardDiff.Partials{N, Float64}))
    end
    acc = ntuple(_ -> 0.0, Val(N))
    for (gi, ti) in zip(grad, θ)
        if gi != 0.0
            pi = ForwardDiff.partials(ti)
            acc = ntuple(Val(N)) do lane
                @inbounds pl = pi[lane]
                pl == 0.0 ? acc[lane] : acc[lane] + gi * pl
            end
        end
    end
    return ForwardDiff.Dual{Tag}(val, ForwardDiff.Partials{N, Float64}(acc))
end

# 1. Final-size log-likelihood (vector & scalar durations)
function E._sellke_finalsize_ll_packed(
    S0::Int, I0::Int, Z::Int,
    θ::AbstractVector{ForwardDiff.Dual{Tag, V, N}},
) where {Tag, V, N}
    _check_first_order_dual(ForwardDiff.Dual{Tag, V, N})
    x = Float64[Float64(ForwardDiff.value(t)) for t in θ]
    r = E.sellke_finalsize_loglik_and_grad(S0, I0, Z, x[1], view(x, 2:length(x)))
    g = vcat(Float64[r.grad_β], r.grad_durations)
    return _pack_dual(r.loglik, g, θ)
end

function E._sellke_finalsize_ll_scalar_packed(
    S0::Int, I0::Int, Z::Int,
    θ::AbstractVector{ForwardDiff.Dual{Tag, V, N}},
) where {Tag, V, N}
    _check_first_order_dual(ForwardDiff.Dual{Tag, V, N})
    x1 = Float64(ForwardDiff.value(first(θ)))
    x2 = Float64(ForwardDiff.value(last(θ)))
    r = E.sellke_finalsize_loglik_and_grad(S0, I0, Z, x1, x2)
    return _pack_dual(r.loglik, Float64[r.grad_β, r.grad_D0], θ)
end

# 2. Final-size risk functionals (vector & scalar durations)
function E._sellke_finalsize_risk_packed(
    S0::Int, I0::Int,
    θ::AbstractVector{ForwardDiff.Dual{Tag, V, N}},
    objective::Symbol, r_crit::Int, cvar_alpha::Float64,
    custom_cost::Union{Nothing, Vector{Float64}}, vaccine_efficacy::Float64,
) where {Tag, V, N}
    _check_first_order_dual(ForwardDiff.Dual{Tag, V, N})
    x = Float64[Float64(ForwardDiff.value(t)) for t in θ]
    r = E.sellke_bridge_risk_and_grad(
        S0, I0, x[1], view(x, 3:length(x));
        objective = objective, r_crit = r_crit, cvar_alpha = cvar_alpha,
        custom_cost = custom_cost, vaccine_coverage = x[2],
        vaccine_efficacy = vaccine_efficacy,
    )
    g = vcat(Float64[r.grad_β, r.grad_v], r.grad_durations)
    return _pack_dual(r.value, g, θ)
end

function E._sellke_finalsize_risk_scalar_packed(
    S0::Int, I0::Int,
    θ::AbstractVector{ForwardDiff.Dual{Tag, V, N}},
    objective::Symbol, r_crit::Int, cvar_alpha::Float64,
    custom_cost::Union{Nothing, Vector{Float64}}, vaccine_efficacy::Float64,
) where {Tag, V, N}
    _check_first_order_dual(ForwardDiff.Dual{Tag, V, N})
    x = Float64[Float64(ForwardDiff.value(t)) for t in θ]
    r = E.sellke_bridge_risk_and_grad(
        S0, I0, x[1], x[3];
        objective = objective, r_crit = r_crit, cvar_alpha = cvar_alpha,
        custom_cost = custom_cost, vaccine_coverage = x[2],
        vaccine_efficacy = vaccine_efficacy,
    )
    g_D0 = Float64(I0) * r.grad_durations[1] + sum(view(r.grad_durations, 2:(S0 + 1)))
    return _pack_dual(r.value, Float64[r.grad_β, r.grad_v, g_D0], θ)
end

# 3. Time-indexed Sellke Binomial log-likelihood
function E._sellke_ts_ll_packed(
    obs::E.TimeSeriesOutbreak,
    θ::AbstractVector{ForwardDiff.Dual{Tag, V, N}},
    kernel::Symbol, L_max::Int, λ_ext::Float64,
) where {Tag, V, N}
    _check_first_order_dual(ForwardDiff.Dual{Tag, V, N})
    K = length(obs.y_obs)
    x = Float64[Float64(ForwardDiff.value(t)) for t in θ]
    r = E.sellke_timeseries_loglik_and_grad(
        obs, view(x, 1:K), x[K + 1], x[K + 2];
        kernel = kernel, L_max = L_max, λ_ext = λ_ext,
    )
    g = Vector{Float64}(undef, K + 2)
    @inbounds for m in 1:K
        g[m] = r.grad_β[m]
    end
    g[K + 1] = r.grad_scale
    g[K + 2] = r.grad_shape
    return _pack_dual(r.loglik, g, θ)
end

# 4. Log-space HMM log-likelihood
function E._sellke_hmm_ll_packed(
    obs::E.TimeSeriesOutbreak,
    θ::AbstractVector{ForwardDiff.Dual{Tag, V, N}},
    obs_model::Symbol, λ_ext::Float64, obs_bg::Float64, obs_disp::Float64,
) where {Tag, V, N}
    _check_first_order_dual(ForwardDiff.Dual{Tag, V, N})
    K = length(obs.y_obs)
    x = Float64[Float64(ForwardDiff.value(t)) for t in θ]
    r = E.sellke_hmm_loglik_and_grad(
        obs, view(x, 1:K), x[K + 1];
        obs_model = obs_model, λ_ext = λ_ext, obs_bg = obs_bg, obs_disp = obs_disp,
    )
    g = Vector{Float64}(undef, K + 1)
    @inbounds for m in 1:K
        g[m] = r.grad_β[m]
    end
    g[K + 1] = r.grad_p_report
    return _pack_dual(r.loglik, g, θ)
end

# 5. Finite-population mean-field NPI objective
function E._sellke_npi_obj_packed(
    scenarios::Vector{E.NPIScenario},
    u::AbstractVector{ForwardDiff.Dual{Tag, V, N}},
    w_inf::Float64, w_peak::Float64, capacity::Float64, capacity_tau::Float64,
    c_linear::Float64, c_quad::Float64, c_smooth::Float64,
) where {Tag, V, N}
    _check_first_order_dual(ForwardDiff.Dual{Tag, V, N})
    x = Float64[Float64(ForwardDiff.value(t)) for t in u]
    r = E.npi_schedule_objective_and_grad(
        scenarios, x;
        w_inf = w_inf, w_peak = w_peak, capacity = capacity,
        capacity_tau = capacity_tau, c_linear = c_linear,
        c_quad = c_quad, c_smooth = c_smooth,
    )
    return _pack_dual(r.objective, r.grad, u)
end

# 6. Generic AbstractSellkePosterior log-density
function E._sellke_post_ld_packed(
    post::E.AbstractSellkePosterior,
    q::AbstractVector{ForwardDiff.Dual{Tag, V, N}},
) where {Tag, V, N}
    _check_first_order_dual(ForwardDiff.Dual{Tag, V, N})
    x = Float64[Float64(ForwardDiff.value(t)) for t in q]
    r = E.logdensity_and_gradient(post, x)
    return _pack_dual(r.logp, r.grad, q)
end

end # module SellkeForwardDiffExt
