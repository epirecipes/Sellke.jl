# ===========================================================================
# Differentiable Sellke ABMs, Unbiased Stochastic Gradients,
# Exact Individual Cavity Marginalization & Network Message Passing
# (Sheppard et al. 2012; Anderson 2012; Gupta & Khammash 2013, 2014;
#  Kong et al. 2024; Karrer & Newman 2010; Wilkinson & Sharkey 2014)
# ===========================================================================

# ---------------------------------------------------------------------------
# 1. Local Fixed-Tape Event-Time & Saltation Derivatives (Derivative Type 1)
# ---------------------------------------------------------------------------

"""
    EventSensitivityResult

Local pathwise event-time derivatives along a fixed `SellkeNoise` tape:
- `event_times`: realized jump times along the base trajectory
- `event_time_derivs`: central fixed-tape derivatives `dT_k / dθ` when event sequence is stable
- `is_stable`: `true` iff both `θ ± eps` produce the identical discrete reaction sequence
- `min_competing_gap`: smallest inter-event gap `min_k (T_{k+1} - T_k)` (diagnostics for near-ties)
- `naive_count_deriv`: `(C(T; θ+eps) - C(T; θ-eps)) / (2*eps)` on the fixed tape — typically `0.0`
  on stable traces, illustrating why naive pathwise AD on discrete counts fails for `∇E[C(T)]`
"""
struct EventSensitivityResult
    param::Symbol
    event_times::Vector{Float64}
    event_time_derivs::Vector{Float64}
    is_stable::Bool
    min_competing_gap::Float64
    naive_count_deriv::Float64
    final_count::Int
end

function Base.show(io::IO, r::EventSensitivityResult)
    print(io, "EventSensitivityResult(:$(r.param), n_events=$(length(r.event_times)), ",
          "stable=$(r.is_stable), min_gap=$(round(r.min_competing_gap; sigdigits=3)), ",
          "naive_count_deriv=$(round(r.naive_count_deriv; sigdigits=3)))")
end

"""
    local_event_sensitivities(prob::SellkeProblem, param::Symbol;
                              alg = SellkeOrderStat(), noise = prob.noise,
                              eps::Float64 = 1e-6) -> EventSensitivityResult

Compute local fixed-tape event-time sensitivities `dT_k / dθ` along a single
Sellke noise tape, while explicitly checking discrete event-order stability and
reporting `naive_count_deriv` (which vanishes almost everywhere on stable traces,
confirming that local event AD does not equal the statistical gradient `∇E[C(T)]`).
"""
function local_event_sensitivities(prob::SellkeProblem, param::Symbol;
                                   alg = SellkeOrderStat(),
                                   noise::AbstractSellkeNoise = prob.noise,
                                   eps::Float64 = 1e-6)::EventSensitivityResult
    ad = prob.report.structural.adapted
    pvec = _prob_pvec(prob)
    pidx = findfirst(==(param), ad.parameter_names)
    pidx === nothing && throw(ArgumentError("Parameter :$param not found in $(ad.parameter_names)."))
    pval = pvec[pidx]
    h = pval != 0.0 ? min(max(eps, eps * abs(pval)), 0.25 * abs(pval)) : eps

    p_map_base = [ad.parameter_names[i] => pvec[i] for i in eachindex(ad.parameter_names)]
    p_map_hi = copy(p_map_base); p_map_hi[pidx] = param => (pval + h)
    p_map_lo = copy(p_map_base); p_map_lo[pidx] = param => (pval - h)

    pr_b  = remake(prob; noise = noise)
    pr_hi = remake(prob; p = p_map_hi, noise = noise)
    pr_lo = remake(prob; p = p_map_lo, noise = noise)

    sol_b  = solve(pr_b,  alg; save_events = true)
    sol_hi = solve(pr_hi, alg; save_events = true)
    sol_lo = solve(pr_lo, alg; save_events = true)
    if sol_b.retcode !== SciMLBase.ReturnCode.Success ||
       sol_hi.retcode !== SciMLBase.ReturnCode.Success ||
       sol_lo.retcode !== SciMLBase.ReturnCode.Success
        throw(ErrorException("local_event_sensitivities: simulation terminated early (base=$(sol_b.retcode), hi=$(sol_hi.retcode), lo=$(sol_lo.retcode)); increase `maxevents`."))
    end

    ev_b  = sol_b.events
    ev_hi = sol_hi.events
    ev_lo = sol_lo.events

    has_eids = length(ev_b.entity_ids) == length(ev_b.times) &&
               length(ev_hi.entity_ids) == length(ev_hi.times) &&
               length(ev_lo.entity_ids) == length(ev_lo.times)
    stable = (length(ev_b.reaction_ids) == length(ev_hi.reaction_ids) == length(ev_lo.reaction_ids)) &&
             (ev_b.reaction_ids == ev_hi.reaction_ids) &&
             (ev_b.reaction_ids == ev_lo.reaction_ids) &&
             (!has_eids || (ev_b.entity_ids == ev_hi.entity_ids && ev_b.entity_ids == ev_lo.entity_ids))

    times_b = copy(ev_b.times)
    derivs = if stable
        (ev_hi.times .- ev_lo.times) ./ (2.0 * h)
    else
        fill(NaN, length(times_b))
    end

    min_gap = length(times_b) >= 2 ? minimum(diff(times_b)) : Inf
    s_idx = isempty(prob.report.structural.driven) ? 1 : prob.report.structural.driven[1]
    c_b  = prob.u0[s_idx] - sol_b.u[end][s_idx]
    c_hi = prob.u0[s_idx] - sol_hi.u[end][s_idx]
    c_lo = prob.u0[s_idx] - sol_lo.u[end][s_idx]
    naive_d = (c_hi - c_lo) / (2.0 * h)

    return EventSensitivityResult(param, times_b, derivs, stable, min_gap, naive_d, c_b)
end

@inline function _signed_log_add(s1::Float64, l1::Float64, s2::Float64, l2::Float64)::Float64
    z1 = (s1 == 0.0 || (isinf(l1) && l1 < 0.0))
    z2 = (s2 == 0.0 || (isinf(l2) && l2 < 0.0))
    z1 && z2 && return 0.0
    z1 && return (l2 > 709.782712893384 ? copysign(Inf, s2) : s2 * exp(l2))
    z2 && return (l1 > 709.782712893384 ? copysign(Inf, s1) : s1 * exp(l1))
    if s1 == s2
        m = max(l1, l2)
        lm = m + log1p(exp(min(l1, l2) - m))
        return lm > 709.782712893384 ? copysign(Inf, s1) : s1 * exp(lm)
    end
    if l1 == l2
        return 0.0
    elseif l1 > l2
        d = l2 - l1
        lm = l1 + (d < -37.0 ? 0.0 : log(-expm1(d)))
        return lm > 709.782712893384 ? copysign(Inf, s1) : s1 * exp(lm)
    else
        d = l1 - l2
        lm = l2 + (d < -37.0 ? 0.0 : log(-expm1(d)))
        return lm > 709.782712893384 ? copysign(Inf, s2) : s2 * exp(lm)
    end
end

@inline function _saltation_dη_scaled(y0f::Float64, ηf::Float64, t_star::Float64,
                                      log_qoh::Float64, qoh_f::Float64,
                                      sj::Float64, lj::Float64)::Float64
    # Computes -sj * exp(lj) * [ y0 * (Q/h_dot) + (1/η) * (t_star - Q/h_dot) ]
    #          = -sj * exp(lj) * [ (y0 - 1/η) * (Q/h_dot) + t_star / η ]
    # free of 0 * Inf and (+Inf) + (-Inf) across all extreme scales.
    if isfinite(qoh_f)
        diff_t = t_star - qoh_f
        s1 = y0f == 0.0 ? 0.0 : (sj * sign(y0f))
        l1 = y0f == 0.0 ? -Inf : (lj + log(abs(y0f)) + log_qoh)
        s2 = diff_t == 0.0 ? 0.0 : (sj * sign(diff_t) * sign(ηf))
        l2 = diff_t == 0.0 ? -Inf : (lj + log(abs(diff_t)) - log(abs(ηf)))
        return -_signed_log_add(s1, l1, s2, l2)
    else
        inv_η = inv(ηf)
        if isfinite(inv_η)
            coeff_q = y0f - inv_η
            s1 = coeff_q == 0.0 ? 0.0 : (sj * sign(coeff_q))
            l1 = coeff_q == 0.0 ? -Inf : (lj + log(abs(coeff_q)) + log_qoh)
        else
            s1 = -sj * sign(ηf)
            l1 = lj + log_qoh - log(abs(ηf))
        end
        s2 = t_star == 0.0 ? 0.0 : (sj * sign(ηf))
        l2 = t_star == 0.0 ? -Inf : (lj + log(t_star) - log(abs(ηf)))
        return -_signed_log_add(s1, l1, s2, l2)
    end
end

"""
    hybrid_saltation_sensitivity(a, b, β, η, c, d, Q; y0 = 0.0, T = 2.0) -> NamedTuple

Exact analytical & saltation-matrix sensitivity oracle for the canonical hybrid
threshold-crossing system (Kong et al. 2024):

- Pre-event flow (`t < t*`): `y'(t) = a`, `H'(t) = β * exp(η * y(t))`, `y(0) = y0`, `H(0) = 0`.
- Crossing guard: `g(t, y, H) = H(t*) - Q = 0`.
- Reset map: `y(t*+) = c * y(t*-) + d`.
- Post-event flow (`t > t*`): `y'(t) = b`.

Returns exact crossing time `t_star`, final state `y_T`, saltation matrix `Ξ`,
and exact sensitivities `(dt_star_dβ, dt_star_dη, dyT_dβ, dyT_dη, dyT_dc, dyT_dd)`
consistent with the saltation formula `δy+ = c*δy- + (c*a - b)*δt*`.
"""
function hybrid_saltation_sensitivity(a::Real, b::Real, β::Real, η::Real,
                                      c::Real, d::Real, Q::Real;
                                      y0::Real = 0.0, T::Real = 2.0)
    af, bf, βf, ηf, cf, df, Qf, y0f, Tf = Float64.((a, b, β, η, c, d, Q, y0, T))
    (βf > 0.0 && Qf > 0.0 && Tf > 0.0) || throw(ArgumentError("Requires β > 0, Q > 0, T > 0."))

    # Exact cumulative hazard H(t) = ∫_0^t β exp(η (y0 + a s)) ds
    # Work in log-domain so extreme underflow/overflow of β * exp(η * y0) and k = η * a never misses crossings or yields NaN/Inf sensitivities.
    k_zero = (ηf == 0.0 || af == 0.0)
    sgn_k = k_zero ? 0.0 : (sign(ηf) * sign(af))
    log_abs_k = k_zero ? -Inf : (log(abs(ηf)) + log(abs(af)))
    log_rate0 = log(βf) + ηf * y0f
    rate0 = exp(log_rate0)
    local t_star::Float64, log_t_star::Float64, crossed::Bool, y_minus::Float64, dt_star_dβ::Float64, dt_star_dη::Float64, log_hdot::Float64, u_cross::Float64
    if k_zero
        log_t_star = log(Qf) - log_rate0
        t_star = exp(log_t_star)
        crossed = isfinite(t_star) && t_star < Tf
        y_minus = y0f + af * t_star
        u_cross = 0.0
        log_hdot = log_rate0
        dt_star_dβ = -exp(log_t_star - log(βf))
        half_at = 0.5 * (af * t_star)
        y_avg = y0f + half_at
        dt_star_dη = if y0f != 0.0 && af != 0.0 && abs(half_at) >= floatmin(Float64) && isfinite(y_avg) && t_star > 0.0
            y_avg == 0.0 ? 0.0 : (-sign(y_avg) * exp(log(abs(y_avg)) + log_t_star))
        else
            s1 = y0f == 0.0 ? 0.0 : sign(y0f)
            l1 = y0f == 0.0 ? -Inf : (log(abs(y0f)) + log_t_star)
            s2 = af == 0.0 ? 0.0 : sign(af)
            l2 = af == 0.0 ? -Inf : (log(0.5) + log(abs(af)) + 2.0 * log_t_star)
            -_signed_log_add(s1, l1, s2, l2)
        end
    elseif (log_abs_k + log(Qf) - log_rate0) < -27.631021115928547
        log_t_star = log(Qf) - log_rate0
        t_star = exp(log_t_star)
        crossed = isfinite(t_star) && t_star < Tf
        y_minus = y0f + af * t_star
        u_cross = sgn_k * exp(log_abs_k + log_t_star)
        log_hdot = log_rate0 + u_cross
        dt_star_dβ = -exp(log_t_star - log(βf))
        half_at = 0.5 * (af * t_star)
        y_avg = y0f + half_at
        dt_star_dη = if y0f != 0.0 && af != 0.0 && abs(half_at) >= floatmin(Float64) && isfinite(y_avg) && t_star > 0.0
            y_avg == 0.0 ? 0.0 : (-sign(y_avg) * exp(log(abs(y_avg)) + log_t_star))
        else
            s1 = y0f == 0.0 ? 0.0 : sign(y0f)
            l1 = y0f == 0.0 ? -Inf : (log(abs(y0f)) + log_t_star)
            s2 = af == 0.0 ? 0.0 : sign(af)
            l2 = af == 0.0 ? -Inf : (log(0.5) + log(abs(af)) + 2.0 * log_t_star)
            -_signed_log_add(s1, l1, s2, l2)
        end
    else
        # Solve exp(k * t_star) = 1 + k * Q / exp(log_rate0) via overflow-free softplus / log1mexp
        L = log_abs_k + log(Qf) - log_rate0
        if sgn_k > 0.0
            u = L > 0.0 ? (L + log1p(exp(-L))) : log1p(exp(L))
        else
            if L >= 0.0
                return (crossed = false, t_star = Inf, y_minus = NaN, y_plus = NaN, y_T = y0f + af * Tf,
                        dt_star_dβ = 0.0, dt_star_dη = 0.0,
                        dyT_dβ = 0.0, dyT_dη = 0.0, dyT_dc = 0.0, dyT_dd = 0.0,
                        saltation_matrix = [1.0 0.0; 0.0 1.0])
            end
            u = L < -log(2.0) ? log1p(-exp(L)) : log(-expm1(L))
        end
        u_cross = u
        log_t_star = u == 0.0 ? (log(Qf) - log_rate0) : (log(abs(u)) - log_abs_k)
        t_star = exp(log_t_star)
        crossed = isfinite(t_star) && t_star < Tf
        y_minus = y0f + u / ηf
        log_hdot = log_rate0 + u
        log_qoh = log(Qf) - log_hdot
        # Compute Q / h_dot directly in log-domain so extreme rate0 overflow/underflow cancels cleanly
        Q_over_hdot = exp(log_qoh)
        dt_star_dβ = -exp(log_qoh - log(βf))
        # ∂H/∂η / h_dot = y0 * (Q / h_dot) + (1 / η) * (t_star - Q / h_dot);
        # for |u| < 1e-3 use Taylor identity (a * r0 * t_star^2 * ψ) / (r0 * e^u) = a * t_star^2 * ψ * exp(-u).
        if abs(u) < 1e-3
            ψ = 0.5 + u * (1.0 / 3.0 + u * (0.125 + u * (1.0 / 30.0 + u / 144.0)))
            s1 = y0f == 0.0 ? 0.0 : sign(y0f)
            l1 = y0f == 0.0 ? -Inf : (log(abs(y0f)) + log_qoh)
            s2 = (af == 0.0 || !isfinite(log_t_star)) ? 0.0 : (sign(af) * sign(ψ))
            l2 = (af == 0.0 || !isfinite(log_t_star)) ? -Inf : (log(abs(af)) + 2.0 * log_t_star + log(abs(ψ)) - u)
            dt_star_dη = -_signed_log_add(s1, l1, s2, l2)
        else
            dt_star_dη = _saltation_dη_scaled(y0f, ηf, t_star, log_qoh, Q_over_hdot, 1.0, 0.0)
        end
    end

    if !crossed
        return (crossed = false, t_star = t_star, y_minus = NaN, y_plus = NaN, y_T = y0f + af * Tf,
                dt_star_dβ = 0.0, dt_star_dη = 0.0,
                dyT_dβ = 0.0, dyT_dη = 0.0, dyT_dc = 0.0, dyT_dd = 0.0,
                saltation_matrix = [1.0 0.0; 0.0 1.0])
    end

    y_plus = cf * y_minus + df
    y_T = y_plus + bf * (Tf - t_star)

    # Saltation update at fixed t*+: δy(t*+) = c*δy(t*-) + (c*a - b)*δt* (here δy(t*-) = 0 wrt β, η)
    jump_vel = cf * af - bf
    # R25-M40: Evaluate jump_vel * dt_star_dβ and (-jump_vel)/h_dot in log-domain so tiny jump_vel * huge 1/h_dot never overflows
    dyT_dβ = if jump_vel == 0.0
        0.0
    elseif abs(dt_star_dβ) >= floatmin(Float64) && isfinite(dt_star_dβ) && isfinite(jump_vel * dt_star_dβ)
        jump_vel * dt_star_dβ
    else
        -sign(jump_vel) * exp(log(abs(jump_vel)) + log(Qf) - log_hdot - log(βf))
    end
    dyT_dη = if jump_vel == 0.0
        0.0
    elseif abs(dt_star_dη) >= floatmin(Float64) && isfinite(dt_star_dη) && isfinite(jump_vel * dt_star_dη)
        jump_vel * dt_star_dη
    else
        # R26-L6: Factor jump_vel into dt_star_dη terms so tiny jump_vel * huge dt_star_dη stays finite
        lj = log(abs(jump_vel))
        sj = sign(jump_vel)
        if k_zero || (log_abs_k + log(Qf) - log_rate0) < -27.631021115928547
            half_at = 0.5 * (af * t_star)
            y_avg = y0f + half_at
            if y0f != 0.0 && af != 0.0 && abs(half_at) >= floatmin(Float64) && isfinite(y_avg) && t_star > 0.0
                y_avg == 0.0 ? 0.0 : (-sj * sign(y_avg) * exp(lj + log(abs(y_avg)) + log_t_star))
            else
                s1 = y0f == 0.0 ? 0.0 : (sj * sign(y0f))
                l1 = y0f == 0.0 ? -Inf : (lj + log(abs(y0f)) + log_t_star)
                s2 = af == 0.0 ? 0.0 : (sj * sign(af))
                l2 = af == 0.0 ? -Inf : (lj + log(0.5) + log(abs(af)) + 2.0 * log_t_star)
                -_signed_log_add(s1, l1, s2, l2)
            end
        else
            u_loc = u_cross
            if abs(u_loc) < 1e-3
                ψ_loc = 0.5 + u_loc * (1.0 / 3.0 + u_loc * (0.125 + u_loc * (1.0 / 30.0 + u_loc / 144.0)))
                s1 = y0f == 0.0 ? 0.0 : (sj * sign(y0f))
                l1 = y0f == 0.0 ? -Inf : (lj + log(abs(y0f)) + log(Qf) - log_hdot)
                s2 = (af == 0.0 || !isfinite(log_t_star)) ? 0.0 : (sj * sign(af) * sign(ψ_loc))
                l2 = (af == 0.0 || !isfinite(log_t_star)) ? -Inf : (lj + log(abs(af)) + 2.0 * log_t_star + log(abs(ψ_loc)) - u_loc)
                -_signed_log_add(s1, l1, s2, l2)
            else
                log_qoh = log(Qf) - log_hdot
                _saltation_dη_scaled(y0f, ηf, t_star, log_qoh, exp(log_qoh), sj, lj)
            end
        end
    end
    dyT_dc = y_minus
    dyT_dd = 1.0

    # Full 2x2 saltation matrix Ξ on state [y; H] at guard g(y, H) = H - Q = 0:
    # f^- = [a; h_dot], f^+ = [b; 0], R(y, H) = [c*y + d; H], ∇g = [0, 1]
    # Ξ = D_x R + ((f^+ - D_x R * f^-) * ∇g') / (∇g' * f^-)
    #   = [c   (b - c*a)/h_dot;  0   0]
    sal_12 = jump_vel == 0.0 ? 0.0 : (-sign(jump_vel) * exp(log(abs(jump_vel)) - log_hdot))
    saltation_mat = [cf sal_12; 0.0 0.0]

    return (crossed = true, t_star = t_star, y_minus = y_minus, y_plus = y_plus, y_T = y_T,
            dt_star_dβ = dt_star_dβ, dt_star_dη = dt_star_dη,
            dyT_dβ = dyT_dβ, dyT_dη = dyT_dη, dyT_dc = dyT_dc, dyT_dd = dyT_dd,
            saltation_matrix = saltation_mat)
end

# ---------------------------------------------------------------------------
# 2. Statistically Unbiased Expectation Gradients (Derivative Type 2)
# ---------------------------------------------------------------------------

"""
    GradientEstimate

Monte Carlo estimate of an expected functional `E[f(X)]` and its parameter
gradient `∂E[f(X)] / ∂θ`:
- `param::Symbol`: differentiated parameter
- `method::Symbol`: `:score_function`, `:coupled_fd_sellke`, `:coupled_fd_split`,
  `:coupled_fd_independent`, `:auxiliary_path`, `:cavity_score`, or `:randomized_cavity`
- `value::Float64`: estimated `E[f(X)]`
- `value_se::Float64`: standard error of `value`
- `gradient::Float64`: estimated `∂E[f(X)] / ∂θ`
- `se::Float64`: Monte Carlo standard error of `gradient`
- `ci95::Tuple{Float64, Float64}`: 95% confidence interval for `gradient`
- `n_replicates::Int`: number of Monte Carlo replicates
- `wall_seconds::Float64`: elapsed wall-clock time
"""
struct GradientEstimate
    param::Symbol
    method::Symbol
    value::Float64
    value_se::Float64
    gradient::Float64
    se::Float64
    ci95::Tuple{Float64, Float64}
    n_replicates::Int
    wall_seconds::Float64
end

function Base.show(io::IO, g::GradientEstimate)
    print(io, "GradientEstimate(:$(g.param), :$(g.method), E[f]=$(round(g.value; sigdigits=4))±$(round(g.value_se; sigdigits=2)), ",
          "∂E[f]/∂θ=$(round(g.gradient; sigdigits=4))±$(round(g.se; sigdigits=2)), M=$(g.n_replicates))")
end

function _make_gradient_estimate(param::Symbol, method::Symbol,
                                 vals::Vector{Float64}, grads::Vector{Float64},
                                 t0::Float64)::GradientEstimate
    M = length(grads)
    @inline function _grad_mean_se(xs::Vector{Float64})::Tuple{Float64, Float64}
        n = length(xs)
        any(x -> !isfinite(x), xs) && return (sum(xs) / Float64(n), NaN)
        max_a = maximum(abs, xs)
        max_a == 0.0 && return (0.0, 0.0)
        # R25-M38: Exact Shewchuk summation preserves small cancellation residuals (e.g. [1e20, 1, -1e20])
        s_ex = _exact_sum_f64(xs)
        m = isfinite(s_ex) ? (s_ex / Float64(n)) : ldexp(_exact_sum_f64(Float64[ldexp(x, -64) for x in xs]) / Float64(n), 64)
        n <= 1 && return (m, 0.0)
        m_s = m / max_a
        max_d = maximum(abs(x / max_a - m_s) for x in xs)
        max_d == 0.0 && return (m, 0.0)
        ss = sum(((x / max_a - m_s) / max_d)^2 for x in xs)
        return (m, (max_d * sqrt(ss / (Float64(n) * Float64(n - 1)))) * max_a)
    end
    vm, vse = _grad_mean_se(vals)
    gm, gse = _grad_mean_se(grads)
    return GradientEstimate(param, method, vm, vse, gm, gse,
                            (gm - 1.959963984540054 * gse, gm + 1.959963984540054 * gse),
                            M, time() - t0)
end

@inline function _is_rx_enabled(rx::AdaptedReaction, u::Vector{Int})::Bool
    @inbounds for (sp_idx, stoich) in rx.substrates
        u[sp_idx] < stoich && return false
    end
    return true
end

"""
    score_function_gradient(prob::SellkeProblem, param::Symbol, f;
                            n_replicates::Int = 2000, seed::Integer = 1,
                            alg = SellkeAuto(), control_variate::Bool = true,
                            fd_eps::Float64 = 1e-6) -> GradientEstimate

Unbiased complete-path likelihood-ratio / score-function estimator of
`∂E[f(sol)] / ∂θ = E[(f(sol) - b) * ∂ℓ(sol; θ) / ∂θ]`, using exact CTMC jump-path
log-likelihood (`loglikelihood_jump_path`) for Markovian models or exact
non-Markovian Sellke path log-likelihood (`loglikelihood_sellke_path`) when
non-exponential dwell times are present. Subtracting the leave-one-out sample mean
baseline `b_r = (∑_{j ≠ r} f_j) / (M - 1)` (when `control_variate = true` and `M >= 2`)
leaves the estimator strictly unbiased in finite samples while substantially reducing variance.
"""
function score_function_gradient(prob::SellkeProblem, param::Symbol, f;
                                 n_replicates::Int = 2000,
                                 seed::Integer = 1,
                                 alg = SellkeAuto(),
                                 control_variate::Bool = true,
                                 fd_eps::Float64 = 1e-6)::GradientEstimate
    t0 = time()
    ad = prob.report.structural.adapted
    if _has_problem_flow(prob) || _has_problem_interventions(prob) ||
       _has_infectivity_kernels(ad) || _has_susceptibility_kernels(ad)
        throw(ArgumentError("`score_function_gradient` does not support `@flow`, `@interventions`, `@infectivity`, or `@susceptibility` models; use `coupled_fd_gradient`."))
    end
    isfinite(Float64(prob.tspan[2])) ||
        throw(ArgumentError("`score_function_gradient` requires a finite horizon `tspan[2]`; got $(prob.tspan[2])."))
    pvec = _prob_pvec(prob)
    pidx = findfirst(==(param), ad.parameter_names)
    pidx === nothing && throw(ArgumentError("Parameter :$param not found in $(ad.parameter_names)."))
    pval = pvec[pidx]

    is_markov = _is_pure_markov(prob)
    is_time_dep = !ad.is_autonomous || any(rx -> rx.time_dependent, ad.reactions)
    is_markov_inhom = !is_markov && is_time_dep &&
                      !_has_problem_flow(prob) && !_has_problem_interventions(prob) &&
                      !_has_infectivity_kernels(ad) && !_has_susceptibility_kernels(ad) &&
                      let (sd, id) = _get_cached_het_dists(prob.report)
                          !any(!isnothing, sd) && !any(!isnothing, id)
                      end &&
                      isempty(_compile_driven_thresholds(prob.report)) &&
                      let sc_m = prob.report.structural, auto_m = compile_autonomous_exits(prob.report), ok_m = true
                          for (u_idx, sp) in auto_m
                              if !(sp.policy === :markov || sp.policy === :absorbing)
                                  ok_m = false; break
                              end
                              kept = Set{Int}(sp.rx_idxs)
                              for r_idx in eachindex(ad.reactions)
                                  sc_m.reaction_sources[r_idx] == u_idx || continue
                                  r_idx in kept && continue
                                  cat_r = Base.@lock _SYMBOLICS_LOCK begin
                                      _extract_const_float(Symbolics.substitute(sc_m.per_capita_hazards[r_idx], prob.report.param_values))
                                  end
                                  if !(cat_r !== nothing && cat_r == 0.0)
                                      ok_m = false; break
                                  end
                              end
                              ok_m || break
                              if sp.policy === :markov
                                  for k in eachindex(sp.rx_idxs)
                                      cat_r = Base.@lock _SYMBOLICS_LOCK begin
                                          _extract_const_float(Symbolics.substitute(sc_m.per_capita_hazards[sp.rx_idxs[k]], prob.report.param_values))
                                      end
                                      exp_r = sp.rates[k]
                                      if !(cat_r !== nothing && (exp_r > 0.0 ? isapprox(cat_r, exp_r; rtol = 1e-6, atol = 0.0) : cat_r == 0.0))
                                          ok_m = false; break
                                      end
                                  end
                                  ok_m || break
                              end
                          end
                          ok_m
                      end
    if !(is_markov || is_markov_inhom) &&
       !(prob.initial_condition === :fresh || prob.initial_condition isa InitialHistory)
        throw(ArgumentError("`score_function_gradient` on non-Markovian models requires deterministic initial conditions (`:fresh` or `InitialHistory`); got `$(typeof(prob.initial_condition))`. Use `coupled_fd_gradient`."))
    end
    use_alg = if alg isa SellkeAuto
        if is_markov && prob.equivalence === :counts && prob.report.level !== :rtc
            SellkeOrderStat()
        elseif is_markov_inhom
            SellkeHybrid()
        else
            _select_auto_alg(prob)
        end
    else
        if alg isa SellkeDiscrete || alg isa SellkeNetwork ||
           alg isa SellkeChainBinomial || alg isa DeterministicSellke ||
           alg isa SellkeWaning || alg isa SellkeFinalSize
            throw(ArgumentError("`score_function_gradient` computes continuous-time well-mixed path likelihood-ratio scores and does not support `$(typeof(alg))`; use `SellkeAuto()`, `SellkeOrderStat()`, `SellkeIndividual()`, `SellkeHybrid()`, or `SellkeRTC()` (or `discrete_score_gradient` for discrete-time SIR)."))
        end
        if alg isa SellkeHybrid && (alg.continuous_flow !== nothing || !isempty(alg.interventions))
            throw(ArgumentError("`score_function_gradient` does not support algorithm-level `ContinuousFlow` or `ScheduledIntervention` on `SellkeHybrid`; use `coupled_fd_gradient`."))
        end
        alg
    end

    vals = Vector{Float64}(undef, n_replicates)
    scores = Vector{Float64}(undef, n_replicates)

    if is_markov || is_markov_inhom
        # Exact analytical complete-path CTMC score via symbolic propensity derivatives
        # (uses composite 4-point Gauss-Legendre quadrature when propensities are time-dependent)
        rgf!, has_params = _get_param_propensity_rgf(ad)
        deriv_rgf! = _compile_param_propensity_deriv_rgf(ad, pidx)
        net_stoich = _dense_net_stoich(ad)
        n_sp = length(ad.species_names)
        n_rx = length(ad.reactions)
        rates = zeros(Float64, n_rx)
        drates = zeros(Float64, n_rx)
        u_cur = Vector{Int}(undef, n_sp)
        u_float = zeros(Float64, n_sp)
        gl_x = (-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526)
        gl_w = ( 0.3478548451374538,  0.6521451548625461, 0.6521451548625461, 0.3478548451374538)
        @inline function _int_da_tot(ta::Float64, tb::Float64)::Float64
            dt = tb - ta
            dt <= 0.0 && return 0.0
            if !is_markov_inhom
                _eval_prop_pvec!(rgf!, has_params, rates, u_float, pvec, ta)
                deriv_rgf!(drates, u_float, pvec, ta)
                da_tot = 0.0
                @inbounds for j in 1:n_rx
                    _is_rx_enabled(ad.reactions[j], u_cur) || continue
                    if rates[j] > 0.0
                        da_tot += drates[j]
                    elseif drates[j] != 0.0
                        throw(DomainError(pval, "score_function_gradient is invalid at support-changing parameter boundary :$param = $pval (reaction #$j has propensity 0 with nonzero derivative $(drates[j])); use `auxiliary_path_gradient` or `coupled_fd_gradient`."))
                    end
                end
                return da_tot * dt
            end
            n_sub = max(1, ceil(Int, dt / 0.25))
            h_sub = dt / n_sub
            acc = 0.0
            for sub_i in 1:n_sub
                a_i = ta + (sub_i - 1) * h_sub
                mid = a_i + 0.5 * h_sub
                half = 0.5 * h_sub
                for q in 1:4
                    tq = mid + half * gl_x[q]
                    _eval_prop_pvec!(rgf!, has_params, rates, u_float, pvec, tq)
                    deriv_rgf!(drates, u_float, pvec, tq)
                    da_q = 0.0
                    @inbounds for j in 1:n_rx
                        _is_rx_enabled(ad.reactions[j], u_cur) || continue
                        if rates[j] > 0.0
                            da_q += drates[j]
                        elseif drates[j] != 0.0
                            throw(DomainError(pval, "score_function_gradient is invalid at support-changing parameter boundary :$param = $pval (reaction #$j has propensity 0 with nonzero derivative $(drates[j])); use `auxiliary_path_gradient` or `coupled_fd_gradient`."))
                        end
                    end
                    acc += half * gl_w[q] * da_q
                end
            end
            return acc
        end
        t_start = Float64(prob.tspan[1])
        t_end = Float64(prob.tspan[2])

        for r in 1:n_replicates
            pr = remake(prob; noise = SellkeNoise(seed, r))
            sol = solve(pr, use_alg; save_events = true)
            if sol.retcode !== SciMLBase.ReturnCode.Success
                throw(ErrorException("score_function_gradient: simulation terminated early with retcode $(sol.retcode); increase `maxevents`."))
            end
            vals[r] = Float64(f(sol))
            copyto!(u_cur, prob.u0)
            t_cur = t_start
            sc = 0.0
            ev_t = sol.events.times
            ev_r = sol.events.reaction_ids
            for k in eachindex(ev_t)
                tk = ev_t[k]
                rk = ev_r[k]
                @inbounds for j in 1:n_sp
                    u_float[j] = Float64(u_cur[j])
                end
                sc -= _int_da_tot(t_cur, tk)
                t_ev = is_markov_inhom ? tk : t_cur
                _eval_prop_pvec!(rgf!, has_params, rates, u_float, pvec, t_ev)
                deriv_rgf!(drates, u_float, pvec, t_ev)
                sc += drates[rk] / rates[rk]
                ns = net_stoich[rk]
                @inbounds for j in 1:n_sp
                    u_cur[j] += ns[j]
                end
                t_cur = tk
            end
            dt_rem = t_end - t_cur
            if dt_rem > 0.0
                @inbounds for j in 1:n_sp
                    u_float[j] = Float64(u_cur[j])
                end
                sc -= _int_da_tot(t_cur, t_end)
            end
            scores[r] = sc
        end
    else
        h_eff = pval != 0.0 ? min(fd_eps * abs(pval), 0.25 * abs(pval)) : fd_eps
        p_hi = [ad.parameter_names[i] => (i == pidx ? pval + h_eff : pvec[i]) for i in eachindex(ad.parameter_names)]
        p_lo = [ad.parameter_names[i] => (i == pidx ? pval - h_eff : pvec[i]) for i in eachindex(ad.parameter_names)]
        # Reject parameter-dependent moving support boundaries (e.g. Uniform(0, b) or truncated(..., b)),
        # where the score-function estimator omits the nonzero Leibniz boundary term!
        let pr_hi_chk = try remake(prob; p = p_hi) catch; nothing end,
            pr_lo_chk = try remake(prob; p = p_lo) catch; nothing end
            if pr_hi_chk !== nothing && pr_lo_chk !== nothing
                ae_hi = compile_autonomous_exits(pr_hi_chk.report)
                ae_lo = compile_autonomous_exits(pr_lo_chk.report)
                _check_moving_support(d_lo, d_hi) = begin
                    lo1 = Float64(Distributions.minimum(d_lo)); lo2 = Float64(Distributions.minimum(d_hi))
                    hi1 = Float64(Distributions.maximum(d_lo)); hi2 = Float64(Distributions.maximum(d_hi))
                    if (isfinite(lo1) || isfinite(lo2)) && lo1 != lo2
                        throw(DomainError(pval, "score_function_gradient is invalid when parameter :$param shifts the support lower bound ($lo1 vs $lo2) of dwell distribution; use `coupled_fd_gradient`."))
                    end
                    if (isfinite(hi1) || isfinite(hi2)) && hi1 != hi2
                        throw(DomainError(pval, "score_function_gradient is invalid when parameter :$param shifts the support upper bound ($hi1 vs $hi2) of dwell distribution; use `coupled_fd_gradient`."))
                    end
                end
                for u_sp in keys(ae_hi)
                    haskey(ae_lo, u_sp) || continue
                    sh, sl = ae_hi[u_sp], ae_lo[u_sp]
                    if length(sh.dists) == length(sl.dists)
                        for k in eachindex(sh.dists)
                            _check_moving_support(sl.dists[k], sh.dists[k])
                        end
                    end
                    if length(sh.branch_dists) == length(sl.branch_dists)
                        for k in eachindex(sh.branch_dists)
                            _check_moving_support(sl.branch_dists[k], sh.branch_dists[k])
                        end
                    end
                    if length(sh.ext_dists) == length(sl.ext_dists)
                        for k in eachindex(sh.ext_dists)
                            _check_moving_support(sl.ext_dists[k], sh.ext_dists[k])
                        end
                    end
                end
            end
        end
        for r in 1:n_replicates
            pr = remake(prob; noise = SellkeNoise(seed, r))
            sol = solve(pr, use_alg; save_events = true)
            if sol.retcode !== SciMLBase.ReturnCode.Success
                throw(ErrorException("score_function_gradient: simulation terminated early with retcode $(sol.retcode); increase `maxevents`."))
            end
            vals[r] = Float64(f(sol))
            ll_hi = loglikelihood_sellke_path(sol, p_hi)
            ll_lo = loglikelihood_sellke_path(sol, p_lo)
            if !isfinite(ll_hi) || !isfinite(ll_lo)
                throw(DomainError(pval, "score_function_gradient: perturbed path log-likelihood is nonfinite (ll_hi=$ll_hi, ll_lo=$ll_lo), e.g. parameter-dependent moving deterministic/discrete support; use `coupled_fd_gradient`."))
            end
            scores[r] = (ll_hi - ll_lo) / (2.0 * h_eff)
        end
    end

    # R25-M39 / R28-M11: Scale-invariant, origin-shifted leave-one-out control variate baseline
    # (overflow-free for opposite-sign large vals and extreme val*score products via frexp/ldexp)
    grads = Vector{Float64}(undef, n_replicates)
    if control_variate && n_replicates >= 2
        if all(isfinite, vals)
            v_max = maximum(abs, vals)
            if v_max == 0.0
                fill!(grads, 0.0)
            else
                _, e_max = frexp(v_max)
                svals = Float64[ldexp(v, -e_max) for v in vals]
                s_ref = svals[1]
                ds = Float64[sv - s_ref for sv in svals]
                s_d = _exact_sum_f64(ds)
                inv_nm1 = 1.0 / Float64(n_replicates - 1)
                @inbounds for r in 1:n_replicates
                    diff_s = ds[r] - (s_d - ds[r]) * inv_nm1
                    sr = scores[r]
                    if diff_s == 0.0 || sr == 0.0
                        grads[r] = 0.0
                    elseif isfinite(sr)
                        md, ed = frexp(diff_s)
                        ms, es = frexp(sr)
                        grads[r] = ldexp(md * ms, ed + es + e_max)
                    else
                        grads[r] = ldexp(diff_s, e_max) * sr
                    end
                end
            end
        else
            sum_vals = sum(vals)
            @inbounds for r in 1:n_replicates
                b_loo = (sum_vals - vals[r]) / Float64(n_replicates - 1)
                grads[r] = (vals[r] - b_loo) * scores[r]
            end
        end
    else
        @inbounds for r in 1:n_replicates
            grads[r] = vals[r] * scores[r]
        end
    end
    return _make_gradient_estimate(param, :score_function, vals, grads, t0)
end

# Internal single-trajectory exact CTMC simulator for split-coupled pairs (Anderson 2012)
function _run_split_coupled_ctmc(rgf!, has_params::Bool,
                                 net_stoich::Vector{Vector{Int}},
                                 u0_a::Vector{Int}, u0_b::Vector{Int},
                                 p_a::Vector{Float64}, p_b::Vector{Float64},
                                 t_start::Float64, t_end::Float64,
                                 rng::AbstractRNG;
                                 reactions = nothing)
    n_sp = length(u0_a)
    n_rx = length(net_stoich)
    ua = copy(u0_a)
    ub = copy(u0_b)
    fa = zeros(Float64, n_sp)
    fb = zeros(Float64, n_sp)
    ra = zeros(Float64, n_rx)
    rb = zeros(Float64, n_rx)
    t = t_start

    while t < t_end
        @inbounds for k in 1:n_sp
            fa[k] = Float64(ua[k])
            fb[k] = Float64(ub[k])
        end
        _eval_prop_pvec!(rgf!, has_params, ra, fa, p_a, t)
        _eval_prop_pvec!(rgf!, has_params, rb, fb, p_b, t)

        tot = 0.0
        r_max = 0.0
        @inbounds for r in 1:n_rx
            en_a = reactions === nothing || _is_rx_enabled(reactions[r], ua)
            en_b = reactions === nothing || _is_rx_enabled(reactions[r], ub)
            raw_a = en_a ? ra[r] : 0.0
            raw_b = en_b ? rb[r] : 0.0
            if !isfinite(raw_a) || raw_a < -1e-12
                throw(DomainError(raw_a, "coupled_fd_gradient(coupling = :split): invalid negative/nonfinite propensity $raw_a for reaction #$r on high arm at t=$t (reduce `h` or stay in interior of parameter domain)."))
            end
            if !isfinite(raw_b) || raw_b < -1e-12
                throw(DomainError(raw_b, "coupled_fd_gradient(coupling = :split): invalid negative/nonfinite propensity $raw_b for reaction #$r on low arm at t=$t (reduce `h` or stay in interior of parameter domain)."))
            end
            a = raw_a > 0.0 ? raw_a : 0.0
            b = raw_b > 0.0 ? raw_b : 0.0
            ra[r] = a
            rb[r] = b
            mab = max(a, b)
            mab > r_max && (r_max = mab)
            tot += mab   # min(a,b) + (a-b)+ + (b-a)+ = max(a,b)
        end
        r_max <= 0.0 && break

        scale_split = isfinite(tot) ? 1.0 : (1.0 / r_max)
        tot_s = tot
        if scale_split != 1.0
            tot_s = 0.0
            @inbounds for r in 1:n_rx
                tot_s += max(ra[r], rb[r]) * scale_split
            end
        end

        e_wait = -log(rand(rng))
        dt = scale_split == 1.0 ? (e_wait / tot_s) : ((e_wait / tot_s) / r_max)
        t += dt
        t > t_end && break

        u_draw = rand(rng) * tot_s
        acc = 0.0
        @inbounds for r in 1:n_rx
            a = ra[r] * scale_split; b = rb[r] * scale_split
            c_shared = min(a, b)
            acc += c_shared
            if u_draw <= acc
                ns = net_stoich[r]
                for k in 1:n_sp
                    ua[k] += ns[k]
                    ub[k] += ns[k]
                end
                break
            end
            if a > b
                acc += (a - b)
                if u_draw <= acc
                    ns = net_stoich[r]
                    for k in 1:n_sp
                        ua[k] += ns[k]
                    end
                    break
                end
            elseif b > a
                acc += (b - a)
                if u_draw <= acc
                    ns = net_stoich[r]
                    for k in 1:n_sp
                        ub[k] += ns[k]
                    end
                    break
                end
            end
        end
    end
    return ua, ub
end

@inline function _safe_central_fd(v_hi::Float64, v_lo::Float64, h::Float64)::Float64
    d = v_hi - v_lo
    if isfinite(d)
        d == 0.0 && return 0.0
        md, ed = frexp(d)
        mh, eh = frexp(h)
        return ldexp(md / mh, ed - eh - 1)
    end
    dh = 0.5 * v_hi - 0.5 * v_lo
    md, ed = frexp(dh)
    mh, eh = frexp(h)
    return ldexp(md / mh, ed - eh)
end

"""
    coupled_fd_gradient(prob::SellkeProblem, param::Symbol, f;
                        h::Float64 = 1e-2, coupling::Symbol = :sellke,
                        n_replicates::Int = 2000, seed::Integer = 1,
                        alg = SellkeAuto()) -> GradientEstimate

Central finite-difference gradient estimator `(f(X(θ+h)) - f(X(θ-h))) / (2h)`
supporting three coupling schemes:
- `coupling = :sellke`: shared `SellkeNoise` tape (works for Markovian & non-Markovian models).
- `coupling = :split`: Anderson (2012) split-coupled Poisson clocks with shared propensity
  `min(a_j(x), b_j(y))` (for autonomous Markovian CTMCs; `f` receives final count vector `u_end::Vector{Int}`
  or a `SellkeSolution` when `coupling != :split`).
- `coupling = :independent`: independent random streams (variance baseline).

Note: for `coupling = :split`, `f` must accept a `Vector{Int}` final state (or supply
`f_state` via `f(u::Vector{Int})`). For `:sellke` and `:independent`, `f` accepts a
`SellkeSolution` (and if `f` expects `Vector{Int}`, pass `sol -> f(sol.u[end])`).
"""
function coupled_fd_gradient(prob::SellkeProblem, param::Symbol, f;
                             h::Float64 = 1e-2,
                             coupling::Symbol = :sellke,
                             n_replicates::Int = 2000,
                             seed::Integer = 1,
                             alg = SellkeAuto())::GradientEstimate
    t0 = time()
    ad = prob.report.structural.adapted
    pvec = _prob_pvec(prob)
    pidx = findfirst(==(param), ad.parameter_names)
    pidx === nothing && throw(ArgumentError("Parameter :$param not found in $(ad.parameter_names)."))
    pval = pvec[pidx]
    h > 0.0 || throw(ArgumentError("Step size h must be > 0; got $h."))

    p_hi_map = [ad.parameter_names[i] => (i == pidx ? pval + h : pvec[i]) for i in eachindex(ad.parameter_names)]
    p_lo_map = [ad.parameter_names[i] => (i == pidx ? pval - h : pvec[i]) for i in eachindex(ad.parameter_names)]

    vals = Vector{Float64}(undef, n_replicates)
    grads = Vector{Float64}(undef, n_replicates)

    if coupling === :split
        (ad.is_autonomous && _is_pure_markov(prob)) ||
            throw(ArgumentError("`coupling = :split` requires an autonomous Markovian CTMC model."))
        isfinite(Float64(prob.tspan[2])) ||
            throw(ArgumentError("`coupled_fd_gradient` with `coupling = :split` requires a finite horizon `tspan[2]`; got $(prob.tspan[2])."))
        rgf!, has_params = _get_param_propensity_rgf(ad)
        net_stoich = _dense_net_stoich(ad)
        p_hi = copy(pvec); p_hi[pidx] = pval + h
        p_lo = copy(pvec); p_lo[pidx] = pval - h
        u0 = Int.(prob.u0)
        t_start, t_end = Float64(prob.tspan[1]), Float64(prob.tspan[2])

        for r in 1:n_replicates
            rng = Random.Xoshiro((seed % UInt64) * 0x9e3779b97f4a7c15 + UInt64(r))
            u_hi, u_lo = _run_split_coupled_ctmc(rgf!, has_params, net_stoich, u0, u0, p_hi, p_lo, t_start, t_end, rng;
                                                 reactions = ad.reactions)
            v_hi = Float64(f(u_hi))
            v_lo = Float64(f(u_lo))
            vals[r] = _safe_midpoint(v_lo, v_hi)
            grads[r] = _safe_central_fd(v_hi, v_lo, h)
        end
        return _make_gradient_estimate(param, :coupled_fd_split, vals, grads, t0)
    elseif coupling === :sellke || coupling === :independent
        use_alg = alg isa SellkeAuto ? _select_coupled_alg(prob, alg) : alg
        seed_lo = coupling === :sellke ? (seed % UInt64) : ((seed % UInt64) ⊻ 0x517cc1b727220a95)
        for r in 1:n_replicates
            sol_hi = solve(remake(prob; p = p_hi_map, noise = SellkeNoise(seed, r)), use_alg)
            sol_lo = solve(remake(prob; p = p_lo_map, noise = SellkeNoise(seed_lo, r)), use_alg)
            if sol_hi.retcode !== SciMLBase.ReturnCode.Success || sol_lo.retcode !== SciMLBase.ReturnCode.Success
                throw(ErrorException("coupled_fd_gradient: simulation terminated early (hi=$(sol_hi.retcode), lo=$(sol_lo.retcode)); increase `maxevents`."))
            end
            v_hi = Float64(f(sol_hi))
            v_lo = Float64(f(sol_lo))
            vals[r] = _safe_midpoint(v_lo, v_hi)
            grads[r] = _safe_central_fd(v_hi, v_lo, h)
        end
        meth = coupling === :sellke ? :coupled_fd_sellke : :coupled_fd_independent
        return _make_gradient_estimate(param, meth, vals, grads, t0)
    else
        throw(ArgumentError("Unknown coupling :$coupling; expected :sellke, :split, or :independent."))
    end
end

"""
    auxiliary_path_gradient(prob::SellkeProblem, param::Symbol, f_state;
                            n_replicates::Int = 1000, seed::Integer = 1,
                            fd_eps::Float64 = 1e-6) -> GradientEstimate

Unbiased Gupta–Khammash (2013, 2014) generator / auxiliary-path sensitivity
estimator for autonomous Markovian CTMCs:

```text
∂E[f(X(T))] / ∂θ = E[ ∫_0^T ∑_k (∂a_k(X(s))/∂θ) (E[f(X(T)) | X(s)+ν_k] - E[f(X(T)) | X(s)]) ds ]
```

Samples a random perturbation epoch `s*` weighted by `|∂a_k(X(s))/∂θ| ds` along
each base trajectory, launches a split-coupled continuation pair `(X^+, X^0)` from
`(X(s*) + ν_k, X(s*))` to `T`, and returns an unbiased zero-step-size gradient
estimate for any bounded terminal-state functional `f_state(u_end::Vector{Int})`.
The `fd_eps` keyword is accepted for API compatibility and ignored (exact symbolic
propensity derivatives are used).
"""
function auxiliary_path_gradient(prob::SellkeProblem, param::Symbol, f_state;
                                 n_replicates::Int = 1000,
                                 seed::Integer = 1,
                                 fd_eps::Float64 = 1e-6)::GradientEstimate
    t0 = time()
    ad = prob.report.structural.adapted
    (ad.is_autonomous && _is_pure_markov(prob)) ||
        throw(ArgumentError("`auxiliary_path_gradient` requires an autonomous Markovian CTMC model."))
    pvec = _prob_pvec(prob)
    pidx = findfirst(==(param), ad.parameter_names)
    pidx === nothing && throw(ArgumentError("Parameter :$param not found in $(ad.parameter_names)."))
    pval = pvec[pidx]

    rgf!, has_params = _get_param_propensity_rgf(ad)
    deriv_rgf! = _compile_param_propensity_deriv_rgf(ad, pidx)
    net_stoich = _dense_net_stoich(ad)
    n_sp = length(ad.species_names)
    n_rx = length(net_stoich)

    p_base = copy(pvec)
    u0 = Int.(prob.u0)
    t_start, t_end = Float64(prob.tspan[1]), Float64(prob.tspan[2])
    isfinite(t_end) ||
        throw(ArgumentError("`auxiliary_path_gradient` requires a finite horizon `tspan[2]`; got $(prob.tspan[2])."))

    vals = Vector{Float64}(undef, n_replicates)
    grads = Vector{Float64}(undef, n_replicates)

    fa = zeros(Float64, n_sp)
    ra = zeros(Float64, n_rx)
    dra = zeros(Float64, n_rx)

    for r in 1:n_replicates
        rng = Random.Xoshiro((seed % UInt64) * 0xbf58476d1ce4e5b9 + UInt64(r))
        # Simulate base trajectory and record holding intervals (t_m, dt_m, state_m, da_m)
        u = copy(u0)
        t = t_start
        seg_t = Float64[]
        seg_dt = Float64[]
        seg_u = Vector{Vector{Int}}()
        seg_da = Vector{Vector{Float64}}()
        total_weight = 0.0

        while t < t_end
            @inbounds for k in 1:n_sp
                fa[k] = Float64(u[k])
            end
            _eval_prop_pvec!(rgf!, has_params, ra, fa, p_base, t)
            deriv_rgf!(dra, fa, p_base, t)

            tot_rate = 0.0
            r_max = 0.0
            da = Vector{Float64}(undef, n_rx)
            w_seg = 0.0
            @inbounds for j in 1:n_rx
                en_j = _is_rx_enabled(ad.reactions[j], u)
                rj_raw = en_j ? ra[j] : 0.0
                if !isfinite(rj_raw) || rj_raw < -1e-12
                    throw(DomainError(rj_raw, "Invalid propensity $rj_raw for reaction $j in auxiliary_path_gradient at t=$t, u=$u."))
                end
                rj = rj_raw > 0.0 ? rj_raw : 0.0
                ra[j] = rj
                rj > r_max && (r_max = rj)
                tot_rate += rj
                daj = if rj > 0.0
                    isfinite(dra[j]) || throw(DomainError(dra[j], "Non-finite propensity derivative $(dra[j]) for reaction $j in auxiliary_path_gradient at t=$t, u=$u."))
                    dra[j]
                elseif dra[j] != 0.0 && en_j && _is_rx_substrate_feasible(u, ad.reactions[j]) &&
                       all(k -> u[k] + net_stoich[j][k] >= 0, 1:n_sp)
                    isfinite(dra[j]) || throw(DomainError(dra[j], "Non-finite propensity derivative $(dra[j]) for reaction $j in auxiliary_path_gradient at t=$t, u=$u."))
                    dra[j]
                else
                    0.0
                end
                da[j] = daj
                w_seg += abs(daj)
            end

            scale_r = (r_max > 0.0 && !isfinite(tot_rate)) ? (1.0 / r_max) : 1.0
            tot_s = tot_rate
            if scale_r != 1.0
                tot_s = 0.0
                @inbounds for j in 1:n_rx
                    tot_s += ra[j] * scale_r
                end
            end

            dt = r_max > 0.0 ? (scale_r == 1.0 ? (-log(rand(rng)) / tot_s) : ((-log(rand(rng)) / tot_s) / r_max)) : Inf
            dt_clipped = min(dt, t_end - t)
            if w_seg > 0.0 && dt_clipped > 0.0
                push!(seg_t, t)
                push!(seg_dt, dt_clipped)
                push!(seg_u, copy(u))
                push!(seg_da, da)
                seg_w = isfinite(w_seg) ? (w_seg * dt_clipped) : sum(abs(daj) * dt_clipped for daj in da)
                total_weight += seg_w
            end

            t += dt
            t >= t_end && break

            # Execute base jump
            u_draw = rand(rng) * tot_s
            acc = 0.0
            @inbounds for j in 1:n_rx
                acc += ra[j] * scale_r
                if u_draw <= acc
                    ns = net_stoich[j]
                    for k in 1:n_sp
                        u[k] += ns[k]
                    end
                    break
                end
            end
        end

        vals[r] = Float64(f_state(u))
        if total_weight <= 0.0
            grads[r] = 0.0
            continue
        end

        # Sample (segment m*, reaction k*) proportional to |da_k(u_m)| * dt_m
        pick = rand(rng) * total_weight
        acc = 0.0
        m_star = length(seg_t)
        k_star = 1
        last_m = 0
        last_k = 0
        found = false
        for m in eachindex(seg_t)
            dtm = seg_dt[m]
            dam = seg_da[m]
            for j in 1:n_rx
                w = abs(dam[j]) * dtm
                w > 0.0 || continue
                last_m = m
                last_k = j
                acc += w
                if pick <= acc
                    m_star = m
                    k_star = j
                    found = true
                    break
                end
            end
            found && break
        end
        if !found && last_m > 0
            m_star = last_m
            k_star = last_k
        end

        s_star = seg_t[m_star] + rand(rng) * seg_dt[m_star]
        u_base_s = seg_u[m_star]
        u_pert_s = u_base_s .+ net_stoich[k_star]
        sgn = seg_da[m_star][k_star] >= 0.0 ? 1.0 : -1.0

        # Launch exact split-coupled continuation pair (X^+, X^0) from s* to T
        u_plus, u_zero = _run_split_coupled_ctmc(rgf!, has_params, net_stoich, u_pert_s, u_base_s,
                                                 p_base, p_base, s_star, t_end, rng;
                                                 reactions = ad.reactions)
        grads[r] = total_weight * sgn * (Float64(f_state(u_plus)) - Float64(f_state(u_zero)))
    end

    return _make_gradient_estimate(param, :auxiliary_path, vals, grads, t0)
end

# ---------------------------------------------------------------------------
# 3. Exact Network SIR Cavity Identity, Randomized Cavity Gradients &
#    Dynamic Message Passing (Karrer & Newman 2010; Wilkinson & Sharkey 2014)
# ---------------------------------------------------------------------------

# Internal fast labelled Markov network SIR simulator supporting clamping node `clamped_node`
# susceptible forever and returning cumulative cavity hazards, node infection indicators,
# and exact cavity path scores for global β_scale and γ_scale.
function _sim_network_sir_markov(W::Matrix{Float64}, γ::Vector{Float64},
                                 init_infected::Vector{Int}, T::Float64,
                                 Q_vec::Vector{Float64}, D_vec::Vector{Float64};
                                 clamped_node::Int = 0)
    N = length(γ)
    state = zeros(Int8, N)   # 0=S, 1=I, 2=R
    inf_time = fill(Inf, N)
    rec_time = fill(Inf, N)
    H = zeros(Float64, N)
    # R25-M41: Mantissa-exponent incoming rate accumulators prevent W-row-sum overflow before * dt
    λ_v = zeros(Float64, N)
    λ_e = zeros(Int, N)
    λ_pv = zeros(Float64, N)
    λ_pe = zeros(Int, N)

    for j in init_infected
        j == clamped_node && continue
        state[j] = 1
        inf_time[j] = 0.0
        rec_time[j] = γ[j] > 0.0 ? (D_vec[j] / γ[j]) : Inf
        @inbounds for i in 1:N
            if i != j && W[i, j] > 0.0
                lv, le = _lr_me_add(λ_v[i], λ_e[i], W[i, j], 0)
                λ_v[i] = lv; λ_e[i] = le
                if _lr_me_gt(lv, le, λ_pv[i], λ_pe[i])
                    λ_pv[i] = lv; λ_pe[i] = le
                end
            end
        end
    end

    t = 0.0
    n_inf_events = 0
    n_rec_events = 0
    int_inf_rate = 0.0
    int_rec_rate = 0.0

    while t <= T
        t_next = Inf
        ev_type = 0  # 1=inf, 2=rec
        ev_node = 0

        @inbounds for i in 1:N
            if state[i] == 0 && i != clamped_node && λ_v[i] > 0.0
                rem_q = Q_vec[i] - H[i]
                cand = rem_q <= 0.0 ? t : (t + _lr_me_div_rate(rem_q, λ_v[i], λ_e[i]))
                if cand <= T && cand < t_next
                    t_next = cand
                    ev_type = 1
                    ev_node = i
                end
            elseif state[i] == 1
                cand = rec_time[i]
                if cand <= T && cand < t_next
                    t_next = cand
                    ev_type = 2
                    ev_node = i
                end
            end
        end

        if ev_type == 0
            t_next = T
        end
        dt = t_next - t
        if dt > 0.0
            @inbounds for i in 1:N
                if state[i] == 0 && λ_v[i] > 0.0
                    dhv, dhe = _lr_me_mul(λ_v[i], λ_e[i], dt, 0)
                    dh = _lr_me_to_f64(dhv, dhe)
                    H[i] += dh
                    if i != clamped_node
                        int_inf_rate += dh
                    end
                elseif state[i] == 1
                    int_rec_rate += γ[i] * dt
                end
            end
        end
        t = t_next
        ev_type == 0 && break

        if ev_type == 1
            state[ev_node] = 1
            inf_time[ev_node] = t
            rec_time[ev_node] = γ[ev_node] > 0.0 ? (t + D_vec[ev_node] / γ[ev_node]) : Inf
            n_inf_events += 1
            @inbounds for i in 1:N
                if i != ev_node && W[i, ev_node] > 0.0
                    lv, le = _lr_me_add(λ_v[i], λ_e[i], W[i, ev_node], 0)
                    λ_v[i] = lv; λ_e[i] = le
                    if _lr_me_gt(lv, le, λ_pv[i], λ_pe[i])
                        λ_pv[i] = lv; λ_pe[i] = le
                    end
                end
            end
        else
            state[ev_node] = 2
            n_rec_events += 1
            @inbounds for i in 1:N
                if i != ev_node
                    w_sub = W[i, ev_node]
                    if w_sub > 0.0
                        lv, le = _lr_me_sub_nonneg(λ_v[i], λ_e[i], w_sub, 0)
                        if _lr_me_small_ratio(lv, le, λ_pv[i], λ_pe[i])
                            lv, le = 0.0, 0
                            for j in 1:N
                                if j != i && j != clamped_node && state[j] == 1 && W[i, j] > 0.0
                                    lv, le = _lr_me_add(lv, le, W[i, j], 0)
                                end
                            end
                            λ_pv[i] = lv; λ_pe[i] = le
                        end
                        λ_v[i] = lv; λ_e[i] = le
                    end
                end
            end
        end
    end

    # Complete-path scores w.r.t. β_scale (at 1) and γ_scale (at 1) on the cavity/full graph:
    # ℓ = ∑ log(β_scale * λ_ev) - β_scale * ∫ λ_tot dt + ∑ log(γ_scale * γ_ev) - γ_scale * ∫ γ_tot dt
    score_β = Float64(n_inf_events) - int_inf_rate
    score_γ = Float64(n_rec_events) - int_rec_rate

    return (state = state, inf_time = inf_time, H = H,
            score_β = score_β, score_γ = score_γ)
end

"""
    CavityResult

Result of exact individual cavity marginalization on a Markov network SIR model:
- `node_probs_indicator`: plain indicator Monte Carlo estimates `P(T_i <= T)`
- `node_probs_cavity`: Rao–Blackwellized cavity estimates `E[1 - exp(-H_i^{(-i)}(T))]`
- `node_se_indicator`, `node_se_cavity`: per-node Monte Carlo standard errors
- `expected_infected_indicator`, `expected_infected_cavity`: total expected secondary infections
- `se_indicator`, `se_cavity`: standard errors of total secondary infections
- `pathwise_identity_matches`: number of `(replicate, node)` checks where
  `1{T_i <= T} == 1{Q_i <= H_i^{(-i)}(T)}` held identically on the same noise tape
- `pathwise_identity_total`: total `(replicate, node)` checks performed
"""
struct CavityResult
    node_probs_indicator::Vector{Float64}
    node_probs_cavity::Vector{Float64}
    node_se_indicator::Vector{Float64}
    node_se_cavity::Vector{Float64}
    expected_infected_indicator::Float64
    expected_infected_cavity::Float64
    se_indicator::Float64
    se_cavity::Float64
    pathwise_identity_matches::Int
    pathwise_identity_total::Int
end

function Base.show(io::IO, r::CavityResult)
    print(io, "CavityResult(E[C(T)] ind=$(round(r.expected_infected_indicator; digits=4))±$(round(r.se_indicator; digits=4)), ",
          "cavity=$(round(r.expected_infected_cavity; digits=4))±$(round(r.se_cavity; digits=4)), ",
          "pathwise_id=$(r.pathwise_identity_matches)/$(r.pathwise_identity_total))")
end

"""
    network_sir_cavity_exact(W::AbstractMatrix{<:Real}, γ::AbstractVector{<:Real},
                             init_infected::AbstractVector{<:Integer}, T::Real;
                             n_replicates::Int = 1000, seed::Integer = 1) -> CavityResult

Verify the exact SIR pathwise cavity identity `{T_i <= T} = {Q_i <= H_i^{(-i)}(T)}`
and compare plain indicator Monte Carlo against Rao–Blackwellized all-agent cavity
marginalization `E[1 - exp(-H_i^{(-i)}(T))]` on a weighted directed/undirected
network `W` (`W[i, j]` = transmission rate from infected `j` to susceptible `i`).
"""
function network_sir_cavity_exact(W::AbstractMatrix{<:Real},
                                  γ::AbstractVector{<:Real},
                                  init_infected::AbstractVector{<:Integer},
                                  T::Real;
                                  n_replicates::Int = 1000,
                                  seed::Integer = 1)::CavityResult
    N = size(W, 1)
    size(W, 2) == N || throw(ArgumentError("W must be square."))
    length(γ) == N || throw(ArgumentError("γ length != N."))
    n_replicates >= 1 || throw(ArgumentError("n_replicates must be >= 1; got $n_replicates."))
    Wf = Matrix{Float64}(W)
    γf = Float64.(collect(γ))
    Tf = Float64(T)
    all(x -> isfinite(x) && x >= 0.0, Wf) || throw(ArgumentError("W entries must be finite and >= 0."))
    all(x -> isfinite(x) && x >= 0.0, γf) || throw(ArgumentError("γ entries must be finite and >= 0."))
    (isfinite(Tf) && Tf >= 0.0) || throw(ArgumentError("T must be finite and >= 0; got $T."))
    init_vec = unique(Int.(collect(init_infected)))
    all(j -> 1 <= j <= N, init_vec) ||
        throw(BoundsError(1:N, "init_infected contains out-of-range node indices."))
    init_set = Set(init_vec)
    sus_nodes = [i for i in 1:N if !(i in init_set)]

    ind_mat = zeros(Float64, n_replicates, N)
    cav_mat = zeros(Float64, n_replicates, N)
    matches = 0
    total_checks = 0

    Q_vec = Vector{Float64}(undef, N)
    D_vec = Vector{Float64}(undef, N)

    for r in 1:n_replicates
        noise = SellkeNoise(seed, r)
        for i in 1:N
            Q_vec[i] = draw_exp(noise, LANE_Q_IND, i, 0, 1)
            D_vec[i] = draw_exp(noise, LANE_DWELL, i, 0, 1)
        end
        full_res = _sim_network_sir_markov(Wf, γf, init_vec, Tf, Q_vec, D_vec; clamped_node = 0)
        for i in init_vec
            ind_mat[r, i] = 0.0
            cav_mat[r, i] = 0.0
        end
        for i in sus_nodes
            was_inf = full_res.state[i] != 0
            ind_mat[r, i] = was_inf ? 1.0 : 0.0
            cav_res = _sim_network_sir_markov(Wf, γf, init_vec, Tf, Q_vec, D_vec; clamped_node = i)
            Hi = cav_res.H[i]
            cav_mat[r, i] = -expm1(-Hi)
            # Exact pathwise cavity identity: {T_i <= T} <=> {Q_i <= H_i^{(-i)}(T)}
            # (allow only ulp-level float tolerance on exact boundary ties)
            tol_cav = 64.0 * eps(max(1.0, abs(Hi), abs(Q_vec[i])))
            if was_inf == (Q_vec[i] <= Hi) || abs(Q_vec[i] - Hi) <= tol_cav
                matches += 1
            end
            total_checks += 1
        end
    end

    node_ind = vec(sum(ind_mat; dims = 1)) ./ n_replicates
    node_cav = vec(sum(cav_mat; dims = 1)) ./ n_replicates
    node_se_ind = n_replicates > 1 ?
        [sqrt(sum((ind_mat[r, i] - node_ind[i])^2 for r in 1:n_replicates) / (n_replicates * (n_replicates - 1))) for i in 1:N] :
        zeros(Float64, N)
    node_se_cav = n_replicates > 1 ?
        [sqrt(sum((cav_mat[r, i] - node_cav[i])^2 for r in 1:n_replicates) / (n_replicates * (n_replicates - 1))) for i in 1:N] :
        zeros(Float64, N)

    tot_ind = [sum(@view ind_mat[r, :]) for r in 1:n_replicates]
    tot_cav = [sum(@view cav_mat[r, :]) for r in 1:n_replicates]
    m_ind = sum(tot_ind) / n_replicates
    m_cav = sum(tot_cav) / n_replicates
    se_ind = n_replicates > 1 ? sqrt(sum((x - m_ind)^2 for x in tot_ind) / (n_replicates * (n_replicates - 1))) : 0.0
    se_cav = n_replicates > 1 ? sqrt(sum((x - m_cav)^2 for x in tot_cav) / (n_replicates * (n_replicates - 1))) : 0.0

    return CavityResult(node_ind, node_cav, node_se_ind, node_se_cav,
                        m_ind, m_cav, se_ind, se_cav, matches, total_checks)
end

"""
    randomized_cavity_gradient(W::AbstractMatrix{<:Real}, γ::AbstractVector{<:Real},
                               init_infected::AbstractVector{<:Integer}, T::Real;
                               param::Symbol = :β_scale,
                               n_replicates::Int = 1000, k_cavity::Int = 1,
                               seed::Integer = 1,
                               control_variate::Bool = true) -> GradientEstimate

Unbiased randomized-index cavity gradient estimator for expected secondary
infections `∂E[C(T)] / ∂θ` (`param = :β_scale` or `:γ_scale`) on any weighted
network `W`:

```text
∂P(T_i <= T)/∂θ = E[ exp(-H_i^{(-i)}(T)) * (∂H_i^{(-i)}(T)/∂θ)|_path + (1 - exp(-H_i^{(-i)}(T)) - b_i) * S^{(-i)}(θ) ]
```

Draws `k_cavity` initially susceptible nodes per replicate without replacement
(set `k_cavity = length(sus_nodes)` for full all-agent cavity marginalization),
evaluating both the zero-variance pathwise survival derivative and the cavity
score term.
"""
function randomized_cavity_gradient(W::AbstractMatrix{<:Real},
                                    γ::AbstractVector{<:Real},
                                    init_infected::AbstractVector{<:Integer},
                                    T::Real;
                                    param::Symbol = :β_scale,
                                    n_replicates::Int = 1000,
                                    k_cavity::Int = 1,
                                    seed::Integer = 1,
                                    control_variate::Bool = true)::GradientEstimate
    t0 = time()
    (param === :β_scale || param === :γ_scale) ||
        throw(ArgumentError("`param` must be :β_scale or :γ_scale; got :$param."))
    N = size(W, 1)
    size(W, 2) == N || throw(ArgumentError("W must be square."))
    length(γ) == N || throw(ArgumentError("γ length != N."))
    n_replicates >= 1 || throw(ArgumentError("n_replicates must be >= 1; got $n_replicates."))
    Wf = Matrix{Float64}(W)
    γf = Float64.(collect(γ))
    Tf = Float64(T)
    all(x -> isfinite(x) && x >= 0.0, Wf) || throw(ArgumentError("W entries must be finite and >= 0."))
    all(x -> isfinite(x) && x >= 0.0, γf) || throw(ArgumentError("γ entries must be finite and >= 0."))
    (isfinite(Tf) && Tf >= 0.0) || throw(ArgumentError("T must be finite and >= 0; got $T."))
    init_vec = unique(Int.(collect(init_infected)))
    all(j -> 1 <= j <= N, init_vec) ||
        throw(BoundsError(1:N, "init_infected contains out-of-range node indices."))
    init_set = Set(init_vec)
    sus_nodes = [i for i in 1:N if !(i in init_set)]
    n_sus = length(sus_nodes)
    if n_sus == 0
        zeros_v = zeros(Float64, n_replicates)
        return _make_gradient_estimate(param, :randomized_cavity, zeros_v, zeros_v, t0)
    end
    k_use = min(max(1, k_cavity), n_sus)
    scale_k = n_sus / k_use

    # Store per-(replicate, slot) components to apply per-node control variate cleanly
    node_p_sum = zeros(Float64, N)
    node_cnt = zeros(Int, N)
    picked_nodes = Matrix{Int}(undef, n_replicates, k_use)
    p_vals = Matrix{Float64}(undef, n_replicates, k_use)
    path_derivs = Matrix{Float64}(undef, n_replicates, k_use)
    scores = Matrix{Float64}(undef, n_replicates, k_use)

    Q_vec = Vector{Float64}(undef, N)
    D_vec = Vector{Float64}(undef, N)

    for r in 1:n_replicates
        noise = SellkeNoise(seed, r)
        for i in 1:N
            Q_vec[i] = draw_exp(noise, LANE_Q_IND, i, 0, 1)
            D_vec[i] = draw_exp(noise, LANE_DWELL, i, 0, 1)
        end
        rng_idx = Random.Xoshiro((seed % UInt64) * 0x94d049bb133111eb + UInt64(r))
        chosen = if k_use == n_sus
            sus_nodes
        else
            perm = Random.randperm(rng_idx, n_sus)
            [sus_nodes[perm[s]] for s in 1:k_use]
        end

        for s in 1:k_use
            node = chosen[s]
            cav = _sim_network_sir_markov(Wf, γf, init_vec, Tf, Q_vec, D_vec; clamped_node = node)
            Hi = cav.H[node]
            pi = -expm1(-Hi)
            picked_nodes[r, s] = node
            p_vals[r, s] = pi
            # Fixed-path derivative of H_i^{(-i)}(T) w.r.t. β_scale is Hi; w.r.t. γ_scale is 0
            path_derivs[r, s] = param === :β_scale ? (isfinite(Hi) ? (exp(-Hi) * Hi) : 0.0) : 0.0
            scores[r, s] = param === :β_scale ? cav.score_β : cav.score_γ
            node_p_sum[node] += pi
            node_cnt[node] += 1
        end
    end

    # Exact unbiased per-node leave-one-out control variate baseline (never zeroes singleton nodes!)
    vals = Vector{Float64}(undef, n_replicates)
    grads = Vector{Float64}(undef, n_replicates)
    for r in 1:n_replicates
        v_acc = 0.0
        g_acc = 0.0
        for s in 1:k_use
            node = picked_nodes[r, s]
            pi = p_vals[r, s]
            cnt = node_cnt[node]
            b_loo = (control_variate && cnt >= 2) ? ((node_p_sum[node] - pi) / Float64(cnt - 1)) : 0.0
            v_acc += pi
            g_acc += path_derivs[r, s] + (pi - b_loo) * scores[r, s]
        end
        vals[r] = scale_k * v_acc
        grads[r] = scale_k * g_acc
    end

    meth = k_use == n_sus ? :cavity_score : :randomized_cavity
    return _make_gradient_estimate(param, meth, vals, grads, t0)
end

"""
    MessagePassingSolution

Dynamic cavity message-passing solution (Karrer & Newman 2010; Wilkinson & Sharkey 2014)
for Markov network SIR:
- `t::Vector{Float64}`: time grid
- `S::Matrix{Float64}`: `(length(t) × N)` marginal node susceptibility probabilities `s_i(t)`
- `expected_infected::Vector{Float64}`: expected cumulative secondary infections `∑_{i ∈ S0} (1 - s_i(t))`
"""
struct MessagePassingSolution
    t::Vector{Float64}
    S::Matrix{Float64}
    expected_infected::Vector{Float64}
end

"""
    network_sir_message_passing(W::AbstractMatrix{<:Real}, γ::AbstractVector{<:Real},
                                init_infected::AbstractVector{<:Integer},
                                tspan::Tuple{Real, Real};
                                dt::Float64 = 0.02) -> MessagePassingSolution

Solve the dynamic cavity message-passing ODEs of Karrer & Newman (2010) and
Wilkinson & Sharkey (2014) for Markov network SIR using RK4:

- Exact on all trees (directed or undirected);
- Provable upper bound on marginal infection probabilities on networks with loops.
"""
function network_sir_message_passing(W::AbstractMatrix{<:Real},
                                     γ::AbstractVector{<:Real},
                                     init_infected::AbstractVector{<:Integer},
                                     tspan::Tuple{Real, Real};
                                     dt::Float64 = 0.02)::MessagePassingSolution
    N = size(W, 1)
    size(W, 2) == N || throw(ArgumentError("W must be square."))
    length(γ) == N || throw(ArgumentError("γ length != N."))
    Wf = Float64.(W)
    γf = Float64.(γ)
    all(x -> isfinite(x) && x >= 0.0, Wf) || throw(ArgumentError("W entries must be finite and >= 0."))
    all(x -> isfinite(x) && x >= 0.0, γf) || throw(ArgumentError("γ entries must be finite and >= 0."))
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    (isfinite(t0) && isfinite(t1) && t1 >= t0 && isfinite(dt) && dt > 0.0) || throw(ArgumentError("Invalid tspan or dt."))

    init_vec = unique(Int.(collect(init_infected)))
    all(j -> 1 <= j <= N, init_vec) ||
        throw(BoundsError(1:N, "init_infected contains out-of-range node indices."))
    init_set = Set(init_vec)
    s0 = [i in init_set ? 0.0 : 1.0 for i in 1:N]

    # Collect directed edges e = (j -> i) with W[i, j] > 0
    edges = Tuple{Int, Int, Float64}[]
    in_edges = [Int[] for _ in 1:N]
    for i in 1:N, j in 1:N
        if i != j && Wf[i, j] > 0.0
            push!(edges, (j, i, Wf[i, j]))
            push!(in_edges[i], length(edges))
        end
    end
    E = length(edges)

    # R25-M43: Integrate decrement q_e = 1 - θ_e directly (preserving tiny infection probabilities <= 1e-20)
    # State vector y = [q_1..q_E, φ_1..φ_E] with θ_e = 1 - q_e.
    y = zeros(Float64, 2E)
    for e in 1:E
        j, _, _ = edges[e]
        y[e] = 0.0                              # q_{i <- j}(0) = 1 - θ_{i <- j}(0) = 0
        y[E + e] = (j in init_set) ? 1.0 : 0.0  # φ_{i <- j}(0)
    end

    n_steps = max(1, ceil(Int, (t1 - t0) / dt))
    h = (t1 - t0) / n_steps
    ts = collect(range(t0, t1; length = n_steps + 1))
    S_mat = zeros(Float64, n_steps + 1, N)
    exp_inf = zeros(Float64, n_steps + 1)

    function record_row!(row::Int, yv::Vector{Float64})
        c_sum = 0.0
        for i in 1:N
            if s0[i] == 0.0
                S_mat[row, i] = 0.0
            else
                log_S = 0.0
                for e in in_edges[i]
                    qe = clamp(yv[e], 0.0, 1.0)
                    if qe >= 1.0
                        log_S = -Inf
                        break
                    elseif qe > 0.0
                        log_S += log1p(-qe)
                    end
                end
                S_mat[row, i] = isfinite(log_S) ? exp(log_S) : 0.0
                c_sum += isfinite(log_S) ? (-expm1(log_S)) : 1.0
            end
        end
        exp_inf[row] = c_sum
    end

    record_row!(1, y)
    # R27-L3 / R28-H8: Subdivide RK4 steps using h * rate products directly and pre-scale edge
    # rates by h_sub inside rhs_step! so extreme rates (e.g. 1e308) with tiny dt never overflow.
    max_rh = 0.0
    for e in 1:E
        j, i, wij = edges[e]
        rh_e = _lr_safe_prod2(h, wij) + _lr_safe_prod2(h, γf[j])
        for ea in in_edges[j]
            edges[ea][1] == i && continue
            rh_e += _lr_safe_prod2(h, edges[ea][3])
        end
        rh_e > max_rh && (max_rh = rh_e)
    end
    sub_f = max_rh > 0.0 ? (max_rh / 0.2) : 1.0
    (isfinite(sub_f) && sub_f <= 1_000_000.0) ||
        throw(ArgumentError("network_sir_message_passing: step size dt=$dt requires too many RK4 substeps per output step (sub_f=$sub_f, max_rh=$max_rh); pass a smaller dt."))
    n_sub = max_rh > 0.0 ? max(1, ceil(Int, sub_f)) : 1
    h_sub = h / n_sub
    h_w = Vector{Float64}(undef, E)
    h_g = Vector{Float64}(undef, E)
    @inbounds for e in 1:E
        j, _, wij = edges[e]
        h_w[e] = _lr_safe_prod2(h_sub, wij)
        h_g[e] = _lr_safe_prod2(h_sub, γf[j])
    end

    function rhs_step!(dy::Vector{Float64}, yv::Vector{Float64})
        # Compute scaled increments h_sub * dq_e = (h_sub * W_{ij}) * φ_e
        @inbounds for e in 1:E
            dy[e] = h_w[e] * yv[E + e]
        end
        # Compute scaled increments h_sub * dφ_e = -(h_w + h_g) * φ_e + ∑_{ea} (h_sub * dq_{ea}) * ∏_{eb != ea} (1 - q_{eb})
        @inbounds for e in 1:E
            j, i, _ = edges[e]
            neg_ds_cav = 0.0
            if s0[j] > 0.0
                inc = in_edges[j]
                for a in eachindex(inc)
                    ea = inc[a]
                    ka = edges[ea][1]
                    ka == i && continue
                    prod_other = 1.0
                    for b in eachindex(inc)
                        b == a && continue
                        eb = inc[b]
                        kb = edges[eb][1]
                        kb == i && continue
                        prod_other *= (1.0 - yv[eb])
                    end
                    neg_ds_cav += dy[ea] * prod_other
                end
            end
            dy[E + e] = -((h_w[e] + h_g[e]) * yv[E + e]) + neg_ds_cav
        end
        return dy
    end

    k1 = similar(y); k2 = similar(y); k3 = similar(y); k4 = similar(y); yt = similar(y)
    for step in 1:n_steps
        for _ in 1:n_sub
            rhs_step!(k1, y)
            @inbounds for idx_y in eachindex(y)
                yt[idx_y] = y[idx_y] + 0.5 * k1[idx_y]
            end
            rhs_step!(k2, yt)
            @inbounds for idx_y in eachindex(y)
                yt[idx_y] = y[idx_y] + 0.5 * k2[idx_y]
            end
            rhs_step!(k3, yt)
            @inbounds for idx_y in eachindex(y)
                yt[idx_y] = y[idx_y] + k3[idx_y]
            end
            rhs_step!(k4, yt)
            @inbounds for idx_y in eachindex(y)
                y[idx_y] += k1[idx_y] / 6.0 + k2[idx_y] / 3.0 + k3[idx_y] / 3.0 + k4[idx_y] / 6.0
                isfinite(y[idx_y]) || throw(ErrorException("network_sir_message_passing: non-finite state encountered during RK4 integration; pass a smaller dt."))
            end
        end
        record_row!(step + 1, y)
    end

    return MessagePassingSolution(ts, S_mat, exp_inf)
end
