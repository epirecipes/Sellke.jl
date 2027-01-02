# ===========================================================================
# Differentiable Stochastic Epidemic Optimal Control & Constrained
# Vaccine Allocation (Sellke.Experimental)
#
# Flips exact reverse-mode Sellke bridge gradients from Bayesian inference
# to deterministic, zero-Monte-Carlo-variance stochastic optimal control:
#
#   1. Exact Stochastic Final-Size Risk Objectives (`sellke_bridge_risk_and_grad`):
#      Evaluates exact final-size distribution pmf(0..S0) via the unpruned
#      forward Sellke bridge and computes exact analytical gradients w.r.t.
#      transmission rate β (and leaky vaccine coverage v ∈ [0, 1]) for:
#        - `:expected_size` — E[Z] = ∑ r p(r)
#        - `:exceedance`    — tail risk P(Z >= r_crit) = ∑_{r >= r_crit} p(r)
#        - `:cvar`          — exact discrete Conditional Value-at-Risk CVaR_α(Z)
#                             via Rockafellar–Uryasev envelope theorem (returns
#                             selected lower-quantile active-branch subgradient
#                             and flags exact CDF ties `cvar_tie`)
#        - `:custom`        — arbitrary nonlinear cost ∑ φ(r) p(r)
#
#   2. Constrained Vaccine Allocation Across Heterogeneous Cohorts
#      (`CohortControlSpec`, `optimize_vaccine_allocation`):
#      Minimizes weighted total stochastic risk ∑_g w_g R_g(v_g) across G
#      heterogeneous cohorts subject to budget ∑_g c_g v_g <= B and box bounds
#      0 <= v_g <= v_max_g using Spectral Projected Gradient with independently
#      scaled KKT convergence check and concentrated multistarting for CVaR.
#
#   3. Differentiable Time-Varying NPI / Isolation Control
#      (`NPIScenario`, `npi_schedule_objective_and_grad`, `optimize_npi_schedule`):
#      Optimizes daily/weekly intervention intensities u_1..u_K ∈ [0, u_max]
#      scaling β_m(u_m) = β_0 (1 - u_m) through finite-population Sellke
#      renewal dynamics (single scenario OR posterior-ensemble robust control).
# ===========================================================================

# ---------------------------------------------------------------------------
# 1. Exact Stochastic Final-Size Risk Objectives & Gradients
# ---------------------------------------------------------------------------

"""
    sellke_bridge_risk_and_grad(S0, I0, β, durations;
                                objective = :expected_size,
                                r_crit = max(1, div(S0, 2)),
                                cvar_alpha = 0.9,
                                custom_cost = nothing,
                                vaccine_coverage = 0.0,
                                vaccine_efficacy = 0.85)

Compute an exact stochastic final-size risk metric and its exact analytical
derivatives `(value, grad_β, grad_v, grad_durations, pmf, var_alpha, cvar_tie)`
via the unpruned forward-backward Sellke bridge (`tail_tol = 0.0`).

For `objective = :cvar`, the returned derivatives are exact wherever the
minimizing discrete quantile `r* = VaR_α` is unique (`F(r*) > α`); at exact
CDF ties (`F(r*) == α`, flagged by `cvar_tie = true`), the derivatives correspond
to the lower-quantile active branch of the Rockafellar–Uryasev subdifferential.
"""
function sellke_bridge_risk_and_grad(
    S0::Integer,
    I0::Integer,
    β::Real,
    durations::Union{Real, AbstractVector{<:Real}};
    objective::Symbol = :expected_size,
    r_crit::Integer = max(1, div(Int(S0), 2)),
    cvar_alpha::Real = 0.9,
    custom_cost::Union{Nothing, AbstractVector{<:Real}} = nothing,
    vaccine_coverage::Real = 0.0,
    vaccine_efficacy::Real = 0.85,
)
    s0 = Int(S0); i0 = Int(I0); N = s0 + i0
    (s0 >= 1 && i0 >= 1) || throw(ArgumentError("Require S0 >= 1 and I0 >= 1."))
    βf = Float64(β); vf = Float64(vaccine_coverage); ef = Float64(vaccine_efficacy)
    (isfinite(βf) && βf >= 0.0 && isfinite(vf) && 0.0 <= vf <= 1.0 && isfinite(ef) && 0.0 <= ef <= 1.0) ||
        throw(ArgumentError("Require finite β >= 0, vaccine_coverage ∈ [0, 1], vaccine_efficacy ∈ [0, 1]."))
    objective in (:expected_size, :exceedance, :cvar, :custom) ||
        throw(ArgumentError("Unsupported objective=$objective."))

    durs = if durations isa Real
        d0 = Float64(durations)
        (isfinite(d0) && d0 > 0.0) || throw(ArgumentError("Scalar duration must be finite and > 0."))
        vcat(Float64[Float64(i0) * d0], fill(d0, s0))
    else
        dv = Float64.(durations)
        length(dv) == s0 + 1 || throw(ArgumentError("durations vector must have length S0 + 1 = $(s0 + 1)."))
        all(d -> isfinite(d) && d >= 0.0, dv) || throw(ArgumentError("durations must be finite and >= 0."))
        dv
    end

    β_eff = βf * (1.0 - ef * vf)
    inv_N = 1.0 / Float64(N)
    δ_seq = (β_eff * inv_N) .* durs

    var_alpha = NaN
    cvar_tie = false
    v_weights = if objective === :expected_size
        Float64[Float64(r) for r in 0:s0]
    elseif objective === :exceedance
        rc = Int(r_crit)
        (0 <= rc <= s0) || throw(ArgumentError("r_crit must be in 0:$s0."))
        Float64[r >= rc ? 1.0 : 0.0 for r in 0:s0]
    elseif objective === :custom
        custom_cost !== nothing || throw(ArgumentError("objective=:custom requires custom_cost vector."))
        cv = Float64.(custom_cost)
        length(cv) == s0 + 1 || throw(ArgumentError("custom_cost must have length S0 + 1 = $(s0 + 1)."))
        all(isfinite, cv) || throw(ArgumentError("custom_cost entries must be finite."))
        cv
    else # :cvar
        α = Float64(cvar_alpha)
        (isfinite(α) && 0.0 < α < 1.0) || throw(ArgumentError("cvar_alpha must be in (0, 1)."))
        dummy_v = zeros(Float64, s0 + 1)
        pmf0 = sellke_bridge_banded_and_adjoint(δ_seq, dummy_v; tail_tol = 0.0).pmf
        cdf = 0.0
        r_star = s0
        @inbounds for r in 0:s0
            cdf += pmf0[r + 1]
            if cdf >= α
                r_star = r
                cvar_tie = (r < s0) && (abs(cdf - α) <= 1e-12)
                break
            end
        end
        var_alpha = Float64(r_star)
        inv_tail = 1.0 / (1.0 - α)
        Float64[Float64(r_star) + (r > r_star ? Float64(r - r_star) * inv_tail : 0.0) for r in 0:s0]
    end

    res = sellke_bridge_banded_and_adjoint(δ_seq, v_weights; tail_tol = 0.0)
    d_βeff = inv_N * dot(res.d_delta, durs)
    grad_β = d_βeff * (1.0 - ef * vf)
    grad_v = -ef * βf * d_βeff
    grad_durs = (β_eff * inv_N) .* res.d_delta

    return (
        value = res.val,
        grad_β = grad_β,
        grad_v = grad_v,
        grad_durations = grad_durs,
        pmf = res.pmf,
        var_alpha = var_alpha,
        cvar_tie = cvar_tie,
    )
end

# ---------------------------------------------------------------------------
# 2. Constrained Vaccine Allocation Across Heterogeneous Cohorts
# ---------------------------------------------------------------------------

"""
    CohortControlSpec(S0, I0, β, durations;
                      weight = 1.0, cost = Float64(S0),
                      v_max = 1.0, vaccine_efficacy = 0.85,
                      r_crit = max(1, div(S0, 2)),
                      custom_cost = nothing, label = "")

Specification of a single cohort (household, school, ward, or community) in a
heterogeneous vaccine/intervention allocation problem.
"""
struct CohortControlSpec
    S0::Int
    I0::Int
    β::Float64
    durations::Vector{Float64}
    weight::Float64
    cost::Float64
    v_max::Float64
    vaccine_efficacy::Float64
    r_crit::Int
    custom_cost::Union{Nothing, Vector{Float64}}
    label::String
    function CohortControlSpec(
        S0::Integer,
        I0::Integer,
        β::Real,
        durations::Union{Real, AbstractVector{<:Real}};
        weight::Real = 1.0,
        cost::Real = Float64(S0),
        v_max::Real = 1.0,
        vaccine_efficacy::Real = 0.85,
        r_crit::Integer = max(1, div(Int(S0), 2)),
        custom_cost::Union{Nothing, AbstractVector{<:Real}} = nothing,
        label::AbstractString = "",
    )
        s0 = Int(S0); i0 = Int(I0)
        (s0 >= 1 && i0 >= 1) || throw(ArgumentError("Require S0 >= 1 and I0 >= 1."))
        βf = Float64(β); wf = Float64(weight); cf = Float64(cost); vm = Float64(v_max); ef = Float64(vaccine_efficacy)
        (isfinite(βf) && βf >= 0.0 && isfinite(wf) && wf > 0.0 &&
         isfinite(cf) && cf > 0.0 && isfinite(vm) && 0.0 <= vm <= 1.0 &&
         isfinite(ef) && 0.0 < ef <= 1.0) ||
            throw(ArgumentError("Invalid CohortControlSpec parameters."))
        dv = durations isa Real ? vcat(Float64[Float64(i0) * Float64(durations)], fill(Float64(durations), s0)) : Float64.(durations)
        (length(dv) == s0 + 1 && all(d -> isfinite(d) && d >= 0.0, dv)) ||
            throw(ArgumentError("durations must have length S0 + 1 with finite nonnegative entries."))
        cc = custom_cost === nothing ? nothing : Float64.(custom_cost)
        return new(s0, i0, βf, dv, wf, cf, vm, ef, Int(r_crit), cc, String(label))
    end
end

function _project_weighted_capped_simplex(u::Vector{Float64}, c::Vector{Float64},
                                          v_max::Vector{Float64}, B::Float64)::Vector{Float64}
    G = length(u)
    v = [clamp(u[g], 0.0, v_max[g]) for g in 1:G]
    dot(c, v) <= B && return v

    lo = 0.0
    hi = maximum(g -> max(0.0, u[g] / c[g]), 1:G) + 1.0
    while dot(c, [clamp(u[g] - hi * c[g], 0.0, v_max[g]) for g in 1:G]) > B
        hi *= 2.0
    end
    for _ in 1:64
        mid = 0.5 * (lo + hi)
        s = 0.0
        @inbounds for g in 1:G
            s += c[g] * clamp(u[g] - mid * c[g], 0.0, v_max[g])
        end
        if s > B
            lo = mid
        else
            hi = mid
        end
    end
    λ = 0.5 * (lo + hi)
    return Float64[clamp(u[g] - λ * c[g], 0.0, v_max[g]) for g in 1:G]
end

"""
    optimize_vaccine_allocation(cohorts::AbstractVector{CohortControlSpec}, budget::Real;
                                objective = :expected_size,
                                cvar_alpha = 0.9,
                                multistart = true,
                                max_iters = 200,
                                tol = 1e-7)

Solve the constrained stochastic vaccine-allocation problem across `G`
heterogeneous cohorts using exact reverse-mode Sellke bridge gradients,
Spectral Projected Gradient, and a step-size-independent KKT projected-gradient
convergence check (`‖P_C(v - g) - v‖₂ <= tol`). When `multistart = true`
(default), evaluates uniform, benefit-per-dose greedy, single-cohort, and
(for `G <= 8`) pairwise priority starts to escape flat plateaus and non-convex
local basins, returning the best KKT-certified solution found.
"""
function optimize_vaccine_allocation(
    cohorts::AbstractVector{CohortControlSpec},
    budget::Real;
    objective::Symbol = :expected_size,
    cvar_alpha::Real = 0.9,
    multistart::Bool = true,
    max_iters::Integer = 200,
    tol::Real = 1e-7,
)
    G = length(cohorts)
    G >= 1 || throw(ArgumentError("Need at least 1 cohort."))
    B = Float64(budget)
    (isfinite(B) && B >= 0.0) || throw(ArgumentError("budget must be finite and >= 0."))

    costs = Float64[co.cost for co in cohorts]
    vmaxs = Float64[co.v_max for co in cohorts]

    function eval_obj_grad(v::Vector{Float64})
        tot = 0.0
        g_v = Vector{Float64}(undef, G)
        per_val = Vector{Float64}(undef, G)
        @inbounds for g in 1:G
            co = cohorts[g]
            r = sellke_bridge_risk_and_grad(
                co.S0, co.I0, co.β, co.durations;
                objective = objective,
                r_crit = co.r_crit,
                cvar_alpha = cvar_alpha,
                custom_cost = co.custom_cost,
                vaccine_coverage = v[g],
                vaccine_efficacy = co.vaccine_efficacy,
            )
            tot += co.weight * r.value
            g_v[g] = co.weight * r.grad_v
            per_val[g] = r.value
        end
        return (val = tot, grad = g_v, cohort_risks = per_val)
    end

    function run_spg(v0::Vector{Float64})
        v = _project_weighted_capped_simplex(v0, costs, vmaxs, B)
        cur = eval_obj_grad(v)
        kkt_res = norm(_project_weighted_capped_simplex(v .- cur.grad, costs, vmaxs, B) .- v)
        converged = kkt_res <= tol
        α_bb = 1.0 / max(1.0, norm(cur.grad))
        iters = 0
        for it in 1:Int(max_iters)
            converged && break
            iters = it
            v_cand = _project_weighted_capped_simplex(v .- α_bb .* cur.grad, costs, vmaxs, B)
            d = v_cand .- v
            gd = dot(cur.grad, d)
            if norm(d) <= 1e-14 || gd >= 0.0
                v_cand = _project_weighted_capped_simplex(v .- (1.0 / max(1.0, norm(cur.grad))) .* cur.grad, costs, vmaxs, B)
                d = v_cand .- v
                gd = dot(cur.grad, d)
                if gd >= 0.0
                    break
                end
            end

            step = 1.0
            accepted = false
            v_new = similar(v)
            next = cur
            for _ in 1:25
                @. v_new = v + step * d
                cand_res = eval_obj_grad(v_new)
                if cand_res.val <= cur.val + 1e-4 * step * gd
                    next = cand_res
                    accepted = true
                    break
                end
                step *= 0.5
            end
            accepted || break

            s = v_new .- v
            y = next.grad .- cur.grad
            sy = dot(s, y)
            ss = dot(s, s)
            α_bb = (sy > 1e-15 && ss > 0.0) ? clamp(ss / sy, 1e-6, 1e4) : 1.0

            v .= v_new
            cur = next
            kkt_res = norm(_project_weighted_capped_simplex(v .- cur.grad, costs, vmaxs, B) .- v)
            if kkt_res <= tol
                converged = true
                break
            end
            if norm(s) <= 1e-14
                break
            end
        end
        return (v = v, cur = cur, iters = iters, converged = converged, kkt_residual = kkt_res)
    end

    base = eval_obj_grad(zeros(Float64, G))

    # Build starting points: uniform feasible + concentrated starts when multistart=true
    starts = Vector{Vector{Float64}}()
    push!(starts, fill(min(1.0, B / max(1e-12, sum(costs))), G))
    if multistart && B > 0.0
        # Greedy concentrated start prioritizing single cohorts (up to min(G, 8) cohorts)
        # ranked by marginal benefit per unit cost at full coverage
        full_gains = [begin
            co = cohorts[g]
            rf = sellke_bridge_risk_and_grad(co.S0, co.I0, co.β, co.durations;
                                             objective = objective, r_crit = co.r_crit,
                                             cvar_alpha = cvar_alpha, custom_cost = co.custom_cost,
                                             vaccine_coverage = co.v_max,
                                             vaccine_efficacy = co.vaccine_efficacy).value
            co.weight * (base.cohort_risks[g] - rf) / max(1e-12, co.cost * max(1e-12, co.v_max))
        end for g in 1:G]
        ord = sortperm(full_gains; rev = true)
        # Full greedy allocation following benefit/cost order
        v_greedy = zeros(Float64, G)
        rem_B = B
        for g in ord
            rem_B <= 0.0 && break
            take = min(vmaxs[g], rem_B / costs[g])
            v_greedy[g] = take
            rem_B -= take * costs[g]
        end
        push!(starts, v_greedy)
        # Concentrated single-cohort starts
        for g in ord[1:min(G, 6)]
            v_one = zeros(Float64, G)
            v_one[g] = min(vmaxs[g], B / costs[g])
            rem = B - v_one[g] * costs[g]
            for g2 in ord
                (g2 == g || rem <= 0.0) && continue
                take = min(vmaxs[g2], rem / costs[g2])
                v_one[g2] = take
                rem -= take * costs[g2]
            end
            push!(starts, v_one)
        end
        # Pairwise priority starts (catches two-cohort secondary-spill basins)
        if G >= 2 && G <= 8
            for g1 in 1:G, g2 in 1:G
                g1 == g2 && continue
                v_pair = zeros(Float64, G)
                t1 = min(vmaxs[g1], B / costs[g1])
                v_pair[g1] = t1
                rem = B - t1 * costs[g1]
                if rem > 0.0
                    t2 = min(vmaxs[g2], rem / costs[g2])
                    v_pair[g2] = t2
                    rem -= t2 * costs[g2]
                end
                for g3 in ord
                    (g3 == g1 || g3 == g2 || rem <= 0.0) && continue
                    t3 = min(vmaxs[g3], rem / costs[g3])
                    v_pair[g3] = t3
                    rem -= t3 * costs[g3]
                end
                push!(starts, v_pair)
            end
        end
    end

    best = run_spg(starts[1])
    for s_idx in 2:length(starts)
        cand = run_spg(starts[s_idx])
        if cand.cur.val < best.cur.val - 1e-12
            best = cand
        end
    end

    return (
        coverage = best.v,
        budget_used = dot(costs, best.v),
        objective_value = best.cur.val,
        baseline_value = base.val,
        risk_reduction = base.val - best.cur.val,
        cohort_risks = best.cur.cohort_risks,
        baseline_cohort_risks = base.cohort_risks,
        grad = best.cur.grad,
        kkt_residual = best.kkt_residual,
        iterations = best.iters,
        converged = best.converged,
    )
end

# ---------------------------------------------------------------------------
# 3. Differentiable Time-Varying NPI / Isolation Control (Single & Ensemble)
# ---------------------------------------------------------------------------

"""
    NPIScenario(S0, I0, β0;
                kernel = :gamma, L_max = 6,
                kernel_scale = 1.5, kernel_shape = 2.5,
                λ_ext = 0.0, dt = 1.0, weight = 1.0)

One epidemiological parameter scenario for differentiable NPI / isolation
schedule optimization. Pass a vector of `NPIScenario` objects (e.g., sampled
from a `SellkeTimeIndexedBridgePosterior` NUTS chain) to perform posterior-robust
expected-cost optimal control.
"""
struct NPIScenario
    S0::Int
    I0::Int
    N::Int
    β0::Float64
    kernel_weights::Vector{Float64}
    λ_ext::Float64
    dt::Float64
    weight::Float64
    function NPIScenario(
        S0::Integer,
        I0::Integer,
        β0::Real;
        kernel::Symbol = :gamma,
        L_max::Integer = 6,
        kernel_scale::Real = 1.5,
        kernel_shape::Real = 2.5,
        λ_ext::Real = 0.0,
        dt::Real = 1.0,
        weight::Real = 1.0,
    )
        s0 = Int(S0); i0 = Int(I0); βf = Float64(β0); dtf = Float64(dt); wf = Float64(weight)
        lext = Float64(λ_ext); ksc = Float64(kernel_scale); ksh = Float64(kernel_shape)
        (s0 >= 1 && i0 >= 0 && isfinite(βf) && βf > 0.0 &&
         isfinite(dtf) && dtf > 0.0 && isfinite(wf) && wf > 0.0 &&
         isfinite(lext) && lext >= 0.0 &&
         isfinite(ksc) && ksc > 0.0 && isfinite(ksh) && ksh > 0.0) ||
            throw(ArgumentError("Invalid NPIScenario parameters (all scales and weights must be finite and positive)."))
        kernel in (:single_lag, :gamma, :weibull) ||
            throw(ArgumentError("Unsupported kernel=$kernel."))
        Lm = kernel === :single_lag ? 1 : Int(L_max)
        Lm >= 1 || throw(ArgumentError("L_max must be >= 1."))
        kw = _discrete_gen_kernel_and_dlog(kernel, Lm, dtf, ksc, ksh).w
        return new(s0, i0, s0 + i0, βf, kw, lext, dtf, wf)
    end
end

@inline function _ctrl_softplus_and_sig(x::Float64, τ::Float64)
    z = x / τ
    if z >= 0.0
        ez = exp(-z)
        return (sp = x + τ * log1p(ez), sig = 1.0 / (1.0 + ez))
    else
        ez = exp(z)
        return (sp = τ * log1p(ez), sig = ez / (1.0 + ez))
    end
end

"""
    npi_schedule_objective_and_grad(scenarios, u;
                                    w_inf = 1.0, w_peak = 0.0,
                                    capacity = 20.0, capacity_tau = 1.0,
                                    c_linear = 0.0, c_quad = 50.0,
                                    c_smooth = 25.0)

Evaluate the finite-population time-indexed Sellke control objective and its
exact reverse-mode gradient `∇_u J(u)` over admissible controls `u_m ∈ [0, 1]`.
"""
function npi_schedule_objective_and_grad(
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
    !isempty(scenarios) || throw(ArgumentError("Need at least 1 NPIScenario."))
    uf = Float64.(u)
    K = length(uf)
    K >= 1 || throw(ArgumentError("u must be non-empty."))
    all(x -> isfinite(x) && 0.0 <= x <= 1.0, uf) ||
        throw(ArgumentError("Controls u must be finite and lie in [0, 1]."))

    w_tot = sum(sc.weight for sc in scenarios)
    (isfinite(w_tot) && w_tot > 0.0) ||
        throw(ArgumentError("Scenario weights must sum to a finite positive value."))

    wi = Float64(w_inf); wp = Float64(w_peak); cap = Float64(capacity); τ = Float64(capacity_tau)
    cl = Float64(c_linear); cq = Float64(c_quad); cs = Float64(c_smooth)
    (isfinite(τ) && τ > 0.0) ||
        throw(ArgumentError("capacity_tau must be finite and > 0."))
    (isfinite(wi) && isfinite(wp) && isfinite(cap) && isfinite(cl) && isfinite(cq) && isfinite(cs)) ||
        throw(ArgumentError("Cost weights and capacity must be finite."))

    J = 0.0
    grad = zeros(Float64, K)
    C_mean = zeros(Float64, K)

    @inbounds for m in 1:K
        um = uf[m]
        J += cl * um + 0.5 * cq * um * um
        grad[m] += cl + cq * um
        if m >= 2 && cs > 0.0
            dm = um - uf[m - 1]
            J += 0.5 * cs * dm * dm
            grad[m] += cs * dm
            grad[m - 1] -= cs * dm
        end
    end

    for sc in scenarios
        ws = sc.weight / w_tot
        kw = sc.kernel_weights
        Lm = length(kw)
        inv_N = 1.0 / Float64(sc.N)

        S_prev = Vector{Float64}(undef, K)
        C_vec = Vector{Float64}(undef, K)
        Δ_vec = Vector{Float64}(undef, K)
        pres_vec = Vector{Float64}(undef, K)

        S_cur = Float64(sc.S0)
        @inbounds for m in 1:K
            S_prev[m] = S_cur
            pres = 0.0
            for l in 1:min(m, Lm)
                I_prev = (m - l == 0) ? Float64(sc.I0) : C_vec[m - l]
                pres += kw[l] * I_prev
            end
            pres_vec[m] = pres
            βm = sc.β0 * (1.0 - uf[m])
            Δm = sc.λ_ext * sc.dt + (βm * inv_N) * pres
            Δ_vec[m] = Δm
            p_inf = Δm <= 0.0 ? 0.0 : -expm1(-Δm)
            cm = S_cur * p_inf
            C_vec[m] = cm
            C_mean[m] += ws * cm
            S_cur = S_cur * exp(-Δm)
        end

        gC = zeros(Float64, K)
        @inbounds for m in 1:K
            cm = C_vec[m]
            J += ws * wi * cm
            gC[m] += ws * wi
            if wp > 0.0
                r_sp = _ctrl_softplus_and_sig(cm - cap, τ)
                J += ws * wp * r_sp.sp * r_sp.sp
                gC[m] += ws * 2.0 * wp * r_sp.sp * r_sp.sig
            end
        end

        gS = 0.0
        @inbounds for m in K:-1:1
            Sm1 = S_prev[m]
            Δm = Δ_vec[m]
            em = exp(-Δm)
            pm = Δm <= 0.0 ? 0.0 : -expm1(-Δm)
            gΔ = (gC[m] - gS) * (Sm1 * em)
            gS = gC[m] * pm + gS * em

            grad[m] += gΔ * (-sc.β0 * inv_N * pres_vec[m])

            βm = sc.β0 * (1.0 - uf[m])
            coef = gΔ * (βm * inv_N)
            for l in 1:min(m, Lm)
                if m - l >= 1
                    gC[m - l] += coef * kw[l]
                end
            end
        end
    end

    return (objective = J, grad = grad, expected_incidence = C_mean)
end

npi_schedule_objective_and_grad(sc::NPIScenario, u::AbstractVector{<:Real}; kwargs...) =
    npi_schedule_objective_and_grad(NPIScenario[sc], u; kwargs...)

"""
    optimize_npi_schedule(scenarios, K;
                          u_max = 0.7, u_init = nothing,
                          w_inf = 1.0, w_peak = 0.0,
                          capacity = 20.0, capacity_tau = 1.0,
                          c_linear = 0.0, c_quad = 50.0, c_smooth = 25.0,
                          max_iters = 250, tol = 1e-7)

Optimize a `K`-interval time-varying NPI / isolation control schedule
`u_1..u_K ∈ [0, u_max]` using exact reverse-mode finite-population Sellke
gradients, box-constrained Spectral Projected Gradient, and an independently
scaled KKT projected-gradient convergence check (`‖clamp(u - g, 0, u_max) - u‖₂ <= tol`).
"""
function optimize_npi_schedule(
    scenarios::AbstractVector{NPIScenario},
    K::Integer;
    u_max::Real = 0.7,
    u_init::Union{Nothing, AbstractVector{<:Real}} = nothing,
    w_inf::Real = 1.0,
    w_peak::Real = 0.0,
    capacity::Real = 20.0,
    capacity_tau::Real = 1.0,
    c_linear::Real = 0.0,
    c_quad::Real = 50.0,
    c_smooth::Real = 25.0,
    max_iters::Integer = 250,
    tol::Real = 1e-7,
)
    Kf = Int(K); umax = Float64(u_max)
    (Kf >= 1 && isfinite(umax) && 0.0 <= umax <= 1.0) ||
        throw(ArgumentError("Require K >= 1 and finite 0 <= u_max <= 1."))
    u = u_init === nothing ? fill(0.25 * umax, Kf) : clamp.(Float64.(u_init), 0.0, umax)
    length(u) == Kf || throw(DimensionMismatch("u_init must have length K=$Kf."))

    kw_eval = (w_inf = w_inf, w_peak = w_peak, capacity = capacity,
               capacity_tau = capacity_tau, c_linear = c_linear,
               c_quad = c_quad, c_smooth = c_smooth)

    base = npi_schedule_objective_and_grad(scenarios, zeros(Float64, Kf); kw_eval...)
    cur = npi_schedule_objective_and_grad(scenarios, u; kw_eval...)
    u_best = copy(u)
    cur_best = cur

    kkt_res = norm(clamp.(u .- cur.grad, 0.0, umax) .- u)
    kkt_best = kkt_res
    converged = kkt_res <= tol
    α_bb = 1.0 / max(1.0, norm(cur.grad))
    f_hist = Float64[cur.objective]
    iters = 0
    for it in 1:Int(max(max_iters, 500))
        converged && break
        iters = it
        u_cand = clamp.(u .- α_bb .* cur.grad, 0.0, umax)
        d = u_cand .- u
        gd = dot(cur.grad, d)
        if norm(d) <= 1e-14 || gd >= 0.0
            u_cand = clamp.(u .- (1.0 / max(1.0, norm(cur.grad))) .* cur.grad, 0.0, umax)
            d = u_cand .- u
            gd = dot(cur.grad, d)
            if gd >= 0.0
                break
            end
        end

        f_ref = maximum(f_hist)
        step = 1.0
        accepted = false
        u_new = similar(u)
        next = cur
        for _ in 1:30
            @. u_new = u + step * d
            cand = npi_schedule_objective_and_grad(scenarios, u_new; kw_eval...)
            if cand.objective <= f_ref + 1e-4 * step * gd
                next = cand
                accepted = true
                break
            end
            step *= 0.5
        end
        accepted || break

        s = u_new .- u
        y = next.grad .- cur.grad
        sy = dot(s, y)
        ss = dot(s, s)
        α_bb = (sy > 1e-15 && ss > 0.0) ? clamp(ss / sy, 1e-6, 1e4) : 1.0

        u .= u_new
        cur = next
        push!(f_hist, cur.objective)
        length(f_hist) > 10 && popfirst!(f_hist)
        kkt_res = norm(clamp.(u .- cur.grad, 0.0, umax) .- u)
        if cur.objective < cur_best.objective
            u_best = copy(u)
            cur_best = cur
            kkt_best = kkt_res
        end
        if kkt_res <= tol
            converged = true
            break
        end
        if norm(s) <= 1e-14
            break
        end
    end

    if cur.objective > cur_best.objective
        u .= u_best
        cur = cur_best
        kkt_res = kkt_best
    end

    return (
        schedule = u,
        objective_value = cur.objective,
        baseline_value = base.objective,
        expected_incidence = cur.expected_incidence,
        baseline_incidence = base.expected_incidence,
        grad = cur.grad,
        kkt_residual = kkt_res,
        iterations = iters,
        converged = converged,
    )
end

optimize_npi_schedule(sc::NPIScenario, K::Integer; kwargs...) =
    optimize_npi_schedule(NPIScenario[sc], K; kwargs...)
