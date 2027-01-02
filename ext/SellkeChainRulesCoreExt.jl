module SellkeChainRulesCoreExt

using ChainRulesCore
using Sellke

const E = Sellke.Experimental

@inline function _frule_dot(g::AbstractVector{Float64}, Δ)
    u = unthunk(Δ)
    u isa AbstractZero && return ZeroTangent()
    acc = false
    for (gi, di) in zip(g, u)
        if gi != 0.0
            acc = acc + gi * di
        end
    end
    return acc
end

@inline function _frule_mul(g::Float64, Δ)
    u = unthunk(Δ)
    (u isa AbstractZero || g == 0.0) && return ZeroTangent()
    return g * u
end

@inline _frule_add(a, b) = (a isa AbstractZero) ? b : ((b isa AbstractZero) ? a : a + b)
@inline _frule_add(a, b, c) = _frule_add(_frule_add(a, b), c)

# ---------------------------------------------------------------------------
# 1. sellke_finalsize_loglik (vector & scalar duration overloads)
# ---------------------------------------------------------------------------

function ChainRulesCore.rrule(
    ::typeof(E.sellke_finalsize_loglik),
    S0::Integer, I0::Integer, Z::Integer, β::Real, durations::AbstractVector{<:Real},
)
    r = E.sellke_finalsize_loglik_and_grad(S0, I0, Z, β, durations)
    proj_β = ProjectTo(β)
    proj_d = ProjectTo(durations)
    function _pb(Δ)
        d = unthunk(Δ)
        if d isa AbstractZero
            return (NoTangent(), NoTangent(), NoTangent(), NoTangent(), ZeroTangent(), ZeroTangent())
        end
        return (NoTangent(), NoTangent(), NoTangent(), NoTangent(),
                proj_β(d * r.grad_β), proj_d(d .* r.grad_durations))
    end
    return r.loglik, _pb
end

function ChainRulesCore.frule(
    (_, _, _, _, Δβ, Δdurs),
    ::typeof(E.sellke_finalsize_loglik),
    S0::Integer, I0::Integer, Z::Integer, β::Real, durations::AbstractVector{<:Real},
)
    r = E.sellke_finalsize_loglik_and_grad(S0, I0, Z, β, durations)
    return r.loglik, _frule_add(_frule_mul(r.grad_β, Δβ), _frule_dot(r.grad_durations, Δdurs))
end

function ChainRulesCore.rrule(
    ::typeof(E.sellke_finalsize_loglik),
    S0::Integer, I0::Integer, Z::Integer, β::Real, D0::Real,
)
    r = E.sellke_finalsize_loglik_and_grad(S0, I0, Z, β, D0)
    proj_β = ProjectTo(β)
    proj_D0 = ProjectTo(D0)
    function _pb(Δ)
        d = unthunk(Δ)
        if d isa AbstractZero
            return (NoTangent(), NoTangent(), NoTangent(), NoTangent(), ZeroTangent(), ZeroTangent())
        end
        return (NoTangent(), NoTangent(), NoTangent(), NoTangent(),
                proj_β(d * r.grad_β), proj_D0(d * r.grad_D0))
    end
    return r.loglik, _pb
end

function ChainRulesCore.frule(
    (_, _, _, _, Δβ, ΔD0),
    ::typeof(E.sellke_finalsize_loglik),
    S0::Integer, I0::Integer, Z::Integer, β::Real, D0::Real,
)
    r = E.sellke_finalsize_loglik_and_grad(S0, I0, Z, β, D0)
    return r.loglik, _frule_add(_frule_mul(r.grad_β, Δβ), _frule_mul(r.grad_D0, ΔD0))
end

# ---------------------------------------------------------------------------
# 2. sellke_finalsize_risk (vector & scalar duration overloads)
# ---------------------------------------------------------------------------

function ChainRulesCore.rrule(
    ::typeof(E.sellke_finalsize_risk),
    S0::Integer, I0::Integer, β::Real, v::Real, durations::AbstractVector{<:Real};
    objective::Symbol = :expected_size,
    r_crit::Integer = max(1, div(Int(S0), 2)),
    cvar_alpha::Real = 0.9,
    custom_cost::Union{Nothing, AbstractVector{<:Real}} = nothing,
    vaccine_efficacy::Real = 0.85,
)
    durs_v = E._materialize_vec(Float64, durations)
    cc = isnothing(custom_cost) ? nothing : collect(Float64, custom_cost)
    r = E.sellke_bridge_risk_and_grad(
        S0, I0, β, durs_v;
        objective = objective, r_crit = r_crit, cvar_alpha = cvar_alpha,
        custom_cost = cc, vaccine_coverage = v,
        vaccine_efficacy = vaccine_efficacy,
    )
    proj_β = ProjectTo(β)
    proj_v = ProjectTo(v)
    proj_d = ProjectTo(durations)
    function _pb(Δ)
        d = unthunk(Δ)
        if d isa AbstractZero
            return (NoTangent(), NoTangent(), NoTangent(), ZeroTangent(), ZeroTangent(), ZeroTangent())
        end
        return (NoTangent(), NoTangent(), NoTangent(),
                proj_β(d * r.grad_β), proj_v(d * r.grad_v), proj_d(d .* r.grad_durations))
    end
    return r.value, _pb
end

function ChainRulesCore.frule(
    (_, _, _, Δβ, Δv, Δdurs),
    ::typeof(E.sellke_finalsize_risk),
    S0::Integer, I0::Integer, β::Real, v::Real, durations::AbstractVector{<:Real};
    objective::Symbol = :expected_size,
    r_crit::Integer = max(1, div(Int(S0), 2)),
    cvar_alpha::Real = 0.9,
    custom_cost::Union{Nothing, AbstractVector{<:Real}} = nothing,
    vaccine_efficacy::Real = 0.85,
)
    durs_v = E._materialize_vec(Float64, durations)
    cc = isnothing(custom_cost) ? nothing : collect(Float64, custom_cost)
    r = E.sellke_bridge_risk_and_grad(
        S0, I0, β, durs_v;
        objective = objective, r_crit = r_crit, cvar_alpha = cvar_alpha,
        custom_cost = cc, vaccine_coverage = v,
        vaccine_efficacy = vaccine_efficacy,
    )
    return r.value, _frule_add(_frule_mul(r.grad_β, Δβ), _frule_mul(r.grad_v, Δv), _frule_dot(r.grad_durations, Δdurs))
end

function ChainRulesCore.rrule(
    ::typeof(E.sellke_finalsize_risk),
    S0::Integer, I0::Integer, β::Real, v::Real, D0::Real;
    objective::Symbol = :expected_size,
    r_crit::Integer = max(1, div(Int(S0), 2)),
    cvar_alpha::Real = 0.9,
    custom_cost::Union{Nothing, AbstractVector{<:Real}} = nothing,
    vaccine_efficacy::Real = 0.85,
)
    s0 = Int(S0); i0 = Int(I0)
    cc = isnothing(custom_cost) ? nothing : collect(Float64, custom_cost)
    r = E.sellke_bridge_risk_and_grad(
        s0, i0, β, D0;
        objective = objective, r_crit = r_crit, cvar_alpha = cvar_alpha,
        custom_cost = cc, vaccine_coverage = v,
        vaccine_efficacy = vaccine_efficacy,
    )
    g_D0 = Float64(i0) * r.grad_durations[1] + sum(view(r.grad_durations, 2:(s0 + 1)))
    proj_β = ProjectTo(β)
    proj_v = ProjectTo(v)
    proj_D0 = ProjectTo(D0)
    function _pb(Δ)
        d = unthunk(Δ)
        if d isa AbstractZero
            return (NoTangent(), NoTangent(), NoTangent(), ZeroTangent(), ZeroTangent(), ZeroTangent())
        end
        return (NoTangent(), NoTangent(), NoTangent(),
                proj_β(d * r.grad_β), proj_v(d * r.grad_v), proj_D0(d * g_D0))
    end
    return r.value, _pb
end

function ChainRulesCore.frule(
    (_, _, _, Δβ, Δv, ΔD0),
    ::typeof(E.sellke_finalsize_risk),
    S0::Integer, I0::Integer, β::Real, v::Real, D0::Real;
    objective::Symbol = :expected_size,
    r_crit::Integer = max(1, div(Int(S0), 2)),
    cvar_alpha::Real = 0.9,
    custom_cost::Union{Nothing, AbstractVector{<:Real}} = nothing,
    vaccine_efficacy::Real = 0.85,
)
    s0 = Int(S0); i0 = Int(I0)
    cc = isnothing(custom_cost) ? nothing : collect(Float64, custom_cost)
    r = E.sellke_bridge_risk_and_grad(
        s0, i0, β, D0;
        objective = objective, r_crit = r_crit, cvar_alpha = cvar_alpha,
        custom_cost = cc, vaccine_coverage = v,
        vaccine_efficacy = vaccine_efficacy,
    )
    g_D0 = Float64(i0) * r.grad_durations[1] + sum(view(r.grad_durations, 2:(s0 + 1)))
    return r.value, _frule_add(_frule_mul(r.grad_β, Δβ), _frule_mul(r.grad_v, Δv), _frule_mul(g_D0, ΔD0))
end

# ---------------------------------------------------------------------------
# 3. sellke_timeseries_loglik (vector & scalar β overloads)
# ---------------------------------------------------------------------------

function ChainRulesCore.rrule(
    ::typeof(E.sellke_timeseries_loglik),
    obs::E.TimeSeriesOutbreak,
    β_vec::AbstractVector{<:Real},
    kernel_scale::Real,
    kernel_shape::Real;
    kernel::Symbol = :gamma,
    L_max::Integer = 10,
    λ_ext::Real = 0.0,
)
    r = E.sellke_timeseries_loglik_and_grad(
        obs, β_vec, kernel_scale, kernel_shape;
        kernel = kernel, L_max = L_max, λ_ext = λ_ext,
    )
    proj_β = ProjectTo(β_vec)
    proj_sc = ProjectTo(kernel_scale)
    proj_sh = ProjectTo(kernel_shape)
    function _pb(Δ)
        d = unthunk(Δ)
        if d isa AbstractZero
            return (NoTangent(), NoTangent(), ZeroTangent(), ZeroTangent(), ZeroTangent())
        end
        return (NoTangent(), NoTangent(), proj_β(d .* r.grad_β),
                proj_sc(d * r.grad_scale), proj_sh(d * r.grad_shape))
    end
    return r.loglik, _pb
end

function ChainRulesCore.frule(
    (_, _, Δβ, Δsc, Δsh),
    ::typeof(E.sellke_timeseries_loglik),
    obs::E.TimeSeriesOutbreak,
    β_vec::AbstractVector{<:Real},
    kernel_scale::Real,
    kernel_shape::Real;
    kernel::Symbol = :gamma,
    L_max::Integer = 10,
    λ_ext::Real = 0.0,
)
    r = E.sellke_timeseries_loglik_and_grad(
        obs, β_vec, kernel_scale, kernel_shape;
        kernel = kernel, L_max = L_max, λ_ext = λ_ext,
    )
    return r.loglik, _frule_add(_frule_dot(r.grad_β, Δβ), _frule_mul(r.grad_scale, Δsc), _frule_mul(r.grad_shape, Δsh))
end

function ChainRulesCore.rrule(
    ::typeof(E.sellke_timeseries_loglik),
    obs::E.TimeSeriesOutbreak,
    β::Real,
    kernel_scale::Real,
    kernel_shape::Real;
    kernel::Symbol = :gamma,
    L_max::Integer = 10,
    λ_ext::Real = 0.0,
)
    r = E.sellke_timeseries_loglik_and_grad(
        obs, β, kernel_scale, kernel_shape;
        kernel = kernel, L_max = L_max, λ_ext = λ_ext,
    )
    proj_β = ProjectTo(β)
    proj_sc = ProjectTo(kernel_scale)
    proj_sh = ProjectTo(kernel_shape)
    function _pb(Δ)
        d = unthunk(Δ)
        if d isa AbstractZero
            return (NoTangent(), NoTangent(), ZeroTangent(), ZeroTangent(), ZeroTangent())
        end
        return (NoTangent(), NoTangent(), proj_β(d * r.grad_β),
                proj_sc(d * r.grad_scale), proj_sh(d * r.grad_shape))
    end
    return r.loglik, _pb
end

function ChainRulesCore.frule(
    (_, _, Δβ, Δsc, Δsh),
    ::typeof(E.sellke_timeseries_loglik),
    obs::E.TimeSeriesOutbreak,
    β::Real,
    kernel_scale::Real,
    kernel_shape::Real;
    kernel::Symbol = :gamma,
    L_max::Integer = 10,
    λ_ext::Real = 0.0,
)
    r = E.sellke_timeseries_loglik_and_grad(
        obs, β, kernel_scale, kernel_shape;
        kernel = kernel, L_max = L_max, λ_ext = λ_ext,
    )
    return r.loglik, _frule_add(_frule_mul(r.grad_β, Δβ), _frule_mul(r.grad_scale, Δsc), _frule_mul(r.grad_shape, Δsh))
end

# ---------------------------------------------------------------------------
# 4. sellke_hmm_loglik (vector & scalar β overloads)
# ---------------------------------------------------------------------------

function ChainRulesCore.rrule(
    ::typeof(E.sellke_hmm_loglik),
    obs::E.TimeSeriesOutbreak,
    β_vec::AbstractVector{<:Real},
    p_report::Real;
    obs_model::Symbol = :binomial,
    λ_ext::Real = 0.0,
    obs_bg::Real = 1e-3,
    obs_disp::Real = 5.0,
)
    r = E.sellke_hmm_loglik_and_grad(
        obs, β_vec, p_report;
        obs_model = obs_model, λ_ext = λ_ext, obs_bg = obs_bg, obs_disp = obs_disp,
    )
    proj_β = ProjectTo(β_vec)
    proj_p = ProjectTo(p_report)
    function _pb(Δ)
        d = unthunk(Δ)
        if d isa AbstractZero
            return (NoTangent(), NoTangent(), ZeroTangent(), ZeroTangent())
        end
        return (NoTangent(), NoTangent(), proj_β(d .* r.grad_β), proj_p(d * r.grad_p_report))
    end
    return r.loglik, _pb
end

function ChainRulesCore.frule(
    (_, _, Δβ, Δp),
    ::typeof(E.sellke_hmm_loglik),
    obs::E.TimeSeriesOutbreak,
    β_vec::AbstractVector{<:Real},
    p_report::Real;
    obs_model::Symbol = :binomial,
    λ_ext::Real = 0.0,
    obs_bg::Real = 1e-3,
    obs_disp::Real = 5.0,
)
    r = E.sellke_hmm_loglik_and_grad(
        obs, β_vec, p_report;
        obs_model = obs_model, λ_ext = λ_ext, obs_bg = obs_bg, obs_disp = obs_disp,
    )
    return r.loglik, _frule_add(_frule_dot(r.grad_β, Δβ), _frule_mul(r.grad_p_report, Δp))
end

function ChainRulesCore.rrule(
    ::typeof(E.sellke_hmm_loglik),
    obs::E.TimeSeriesOutbreak,
    β::Real,
    p_report::Real;
    obs_model::Symbol = :binomial,
    λ_ext::Real = 0.0,
    obs_bg::Real = 1e-3,
    obs_disp::Real = 5.0,
)
    r = E.sellke_hmm_loglik_and_grad(
        obs, β, p_report;
        obs_model = obs_model, λ_ext = λ_ext, obs_bg = obs_bg, obs_disp = obs_disp,
    )
    proj_β = ProjectTo(β)
    proj_p = ProjectTo(p_report)
    function _pb(Δ)
        d = unthunk(Δ)
        if d isa AbstractZero
            return (NoTangent(), NoTangent(), ZeroTangent(), ZeroTangent())
        end
        return (NoTangent(), NoTangent(), proj_β(d * r.grad_β), proj_p(d * r.grad_p_report))
    end
    return r.loglik, _pb
end

function ChainRulesCore.frule(
    (_, _, Δβ, Δp),
    ::typeof(E.sellke_hmm_loglik),
    obs::E.TimeSeriesOutbreak,
    β::Real,
    p_report::Real;
    obs_model::Symbol = :binomial,
    λ_ext::Real = 0.0,
    obs_bg::Real = 1e-3,
    obs_disp::Real = 5.0,
)
    r = E.sellke_hmm_loglik_and_grad(
        obs, β, p_report;
        obs_model = obs_model, λ_ext = λ_ext, obs_bg = obs_bg, obs_disp = obs_disp,
    )
    return r.loglik, _frule_add(_frule_mul(r.grad_β, Δβ), _frule_mul(r.grad_p_report, Δp))
end

# ---------------------------------------------------------------------------
# 5. sellke_npi_objective (vector & single-scenario overloads)
# ---------------------------------------------------------------------------

function ChainRulesCore.rrule(
    ::typeof(E.sellke_npi_objective),
    scenarios::AbstractVector{E.NPIScenario},
    u::AbstractVector{<:Real};
    w_inf::Real = 1.0,
    w_peak::Real = 0.0,
    capacity::Real = 20.0,
    capacity_tau::Real = 1.0,
    c_linear::Real = 0.0,
    c_quad::Real = 50.0,
    c_smooth::Real = 25.0,
)
    u_v = E._materialize_vec(Float64, u)
    r = E.npi_schedule_objective_and_grad(
        scenarios, u_v;
        w_inf = w_inf, w_peak = w_peak, capacity = capacity,
        capacity_tau = capacity_tau, c_linear = c_linear,
        c_quad = c_quad, c_smooth = c_smooth,
    )
    proj_u = ProjectTo(u)
    function _pb(Δ)
        d = unthunk(Δ)
        if d isa AbstractZero
            return (NoTangent(), NoTangent(), ZeroTangent())
        end
        return (NoTangent(), NoTangent(), proj_u(d .* r.grad))
    end
    return r.objective, _pb
end

function ChainRulesCore.frule(
    (_, _, Δu),
    ::typeof(E.sellke_npi_objective),
    scenarios::AbstractVector{E.NPIScenario},
    u::AbstractVector{<:Real};
    w_inf::Real = 1.0,
    w_peak::Real = 0.0,
    capacity::Real = 20.0,
    capacity_tau::Real = 1.0,
    c_linear::Real = 0.0,
    c_quad::Real = 50.0,
    c_smooth::Real = 25.0,
)
    u_v = E._materialize_vec(Float64, u)
    r = E.npi_schedule_objective_and_grad(
        scenarios, u_v;
        w_inf = w_inf, w_peak = w_peak, capacity = capacity,
        capacity_tau = capacity_tau, c_linear = c_linear,
        c_quad = c_quad, c_smooth = c_smooth,
    )
    return r.objective, _frule_dot(r.grad, Δu)
end

function ChainRulesCore.rrule(
    ::typeof(E.sellke_npi_objective),
    sc::E.NPIScenario,
    u::AbstractVector{<:Real};
    kwargs...,
)
    u_v = E._materialize_vec(Float64, u)
    r = E.npi_schedule_objective_and_grad(E.NPIScenario[sc], u_v; kwargs...)
    proj_u = ProjectTo(u)
    function _pb(Δ)
        d = unthunk(Δ)
        if d isa AbstractZero
            return (NoTangent(), NoTangent(), ZeroTangent())
        end
        return (NoTangent(), NoTangent(), proj_u(d .* r.grad))
    end
    return r.objective, _pb
end

function ChainRulesCore.frule(
    (_, _, Δu),
    ::typeof(E.sellke_npi_objective),
    sc::E.NPIScenario,
    u::AbstractVector{<:Real};
    kwargs...,
)
    u_v = E._materialize_vec(Float64, u)
    r = E.npi_schedule_objective_and_grad(E.NPIScenario[sc], u_v; kwargs...)
    return r.objective, _frule_dot(r.grad, Δu)
end

# ---------------------------------------------------------------------------
# 6. sellke_posterior_logdensity (generic AbstractSellkePosterior bridge)
# ---------------------------------------------------------------------------

function ChainRulesCore.rrule(
    ::typeof(E.sellke_posterior_logdensity),
    post::E.AbstractSellkePosterior,
    q::AbstractVector{<:Real},
)
    q_v = E._materialize_vec(Float64, q)
    r = E.logdensity_and_gradient(post, q_v)
    proj_q = ProjectTo(q)
    function _pb(Δ)
        d = unthunk(Δ)
        if d isa AbstractZero
            return (NoTangent(), NoTangent(), ZeroTangent())
        end
        return (NoTangent(), NoTangent(), proj_q(d .* r.grad))
    end
    return r.logp, _pb
end

function ChainRulesCore.frule(
    (_, _, Δq),
    ::typeof(E.sellke_posterior_logdensity),
    post::E.AbstractSellkePosterior,
    q::AbstractVector{<:Real},
)
    q_v = E._materialize_vec(Float64, q)
    r = E.logdensity_and_gradient(post, q_v)
    return r.logp, _frule_dot(r.grad, Δq)
end

end # module SellkeChainRulesCoreExt
