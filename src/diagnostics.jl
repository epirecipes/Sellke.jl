# ===========================================================================
# Diagnostics: Right-Censored sellke_residuals & Exact CTMC Path Log-Likelihood
# (Milestone 2b / ADR-008 / coupling-and-trees.md §5)
# ===========================================================================

"""
    SellkeResidualResult

Implied cumulative infection hazards `Q_i = Λ_a(T_i)` with explicit right-censoring
indicators (`censored = false` for observed infections, `true` for susceptibles
uninfected at `t_end`), exact Nelson–Aalen / martingale score, and Kaplan–Meier
survival calibration against `Exp(1)` (ADR-008: never naive uncensored KS!).
"""
struct SellkeResidualResult
    class::Symbol
    residuals::Vector{Float64}
    censored::BitVector
    total_hazard::Float64
    n_events::Int
    n_censored::Int
    martingale_score::Float64     # n_events - sum(residuals); exact mean 0 under true model
    z_score::Float64              # martingale_score / sqrt(max(1, n_events))
    km_grid::Vector{Float64}
    km_survival::Vector{Float64}
    km_max_error::Float64         # sup_q |S_KM(q) - exp(-q)| over observed event quantiles
end

function _kaplan_meier_exp1_calibration(residuals::Vector{Float64}, censored::BitVector)
    n = length(residuals)
    n == 0 && return (Float64[], Float64[], 0.0)
    order = sortperm(residuals)
    at_risk = n
    surv = 1.0
    km_q = Float64[]
    km_s = Float64[]
    max_err = 0.0

    i = 1
    while i <= n
        q = residuals[order[i]]
        d = 0
        c = 0
        while i <= n && residuals[order[i]] == q
            if censored[order[i]]
                c += 1
            else
                d += 1
            end
            i += 1
        end
        if d > 0
            # Include BOTH left-hand limit S_KM(q-) and post-jump S_KM(q) so max_err is the true supremum!
            err_left = abs(surv - exp(-q))
            if err_left > max_err
                max_err = err_left
            end
            surv *= (1.0 - d / at_risk)
            push!(km_q, q)
            push!(km_s, surv)
            err = abs(surv - exp(-q))
            if err > max_err
                max_err = err
            end
        end
        at_risk -= (d + c)
    end
    return (km_q, km_s, max_err)
end

@inline function _diag_rx_enabled(rx::AdaptedReaction, u::Vector{Int})::Bool
    @inbounds for (sp_idx, stoich) in rx.substrates
        u[sp_idx] < stoich && return false
    end
    return true
end

function _validate_wellmixed_continuous_solution(sol::SellkeSolution, fname::String)
    alg = sol.alg
    if alg isa SellkeNetwork || alg isa SellkeDiscrete || alg isa SellkeChainBinomial
        throw(ArgumentError("`$fname` applies only to continuous-time well-mixed trajectory solutions (`SellkeIndividual`, `SellkeOrderStat`, `SellkeRTC`, or autonomous `SellkeHybrid`); got `$(typeof(alg))`."))
    end
    if _has_problem_flow(sol.prob) || _has_problem_interventions(sol.prob) ||
       _has_infectivity_kernels(sol.report.structural.adapted)
        throw(ArgumentError("`$fname` does not support solutions with `@flow`/`ContinuousFlow`, scheduled interventions, or `@infectivity` kernels."))
    end
    if alg isa SellkeHybrid
        if alg.continuous_flow !== nothing || !isempty(alg.interventions)
            throw(ArgumentError("`$fname` does not support `SellkeHybrid` solutions with `ContinuousFlow`, `ScheduledIntervention`, or `@infectivity` kernels."))
        end
    end
    return nothing
end

"""
    sellke_residuals(sol::SellkeSolution; class::Union{Nothing, Symbol} = nothing) -> SellkeResidualResult

Compute right-censored implied Sellke thresholds `Q_i = Λ_a(T_i)` for driven class
`class` (defaulting to the first driven compartment in `sol.report`) from a full
step trajectory `sol` (must be saved without `saveat` coarsening so jump times
are exact!).

Under the true model, the underlying latent thresholds are i.i.d. `Exp(1)` random variables
subject to dependent (endogenous) right-censoring at `Λ_a(t_end)`:
- `martingale_score = n_events - sum(residuals)` has **exact mean 0** (counting-process martingale).
- `km_survival` vs `exp(-km_grid)` provides a censored Kaplan–Meier diagnostic.
"""
function sellke_residuals(sol::SellkeSolution; class::Union{Nothing, Symbol} = nothing)
    _validate_wellmixed_continuous_solution(sol, "sellke_residuals")
    if sol.observation_mode !== :full_events
        throw(ArgumentError("`sellke_residuals` requires an uncoarsened full-event trajectory (`saveat = nothing`); got `observation_mode = :$(sol.observation_mode)`."))
    end

    report = sol.report
    sc = report.structural
    adapted = sc.adapted
    sps = adapted.species_names

    if !adapted.is_autonomous || any(rx -> rx.time_dependent, adapted.reactions)
        throw(ArgumentError("`sellke_residuals` currently supports autonomous models only (piecewise-constant hazard between jumps)."))
    end
    if !isempty(_compile_driven_thresholds(report))
        throw(ArgumentError("`sellke_residuals` assumes standard Exp(1) driven Sellke thresholds and does not support custom `[threshold = Dist]` distributions."))
    end
    sus_dists, inf_dists = _get_cached_het_dists(report)
    if any(!isnothing, sus_dists) || any(!isnothing, inf_dists)
        throw(ArgumentError("`sellke_residuals` requires homogeneous susceptibility and infectivity (individual multipliers are not observable from aggregate trajectories)."))
    end

    plan = _get_cached_driven_plan(report, sol.prob.exit_grouping)
    active_driven = plan.active_driven
    groups = plan.groups
    groups_by_class = plan.groups_by_class
    isempty(active_driven) && throw(ArgumentError("Model has no driven compartments for sellke_residuals."))

    c_idx = if class === nothing
        1
    else
        sp_i = findfirst(==(class), sps)
        sp_i === nothing && throw(ArgumentError("Species `:$class` not found in model."))
        pos = findfirst(==(sp_i), active_driven)
        pos === nothing && throw(ArgumentError("Species `:$class` is not an active driven compartment."))
        pos
    end

    d_sp = active_driven[c_idx]
    class_sym = sps[d_sp]
    # Reconstruct the infection-specific reaction set independently of `exit_grouping`
    # so vaccination / mortality exits are NEVER scored as infections under `exit_grouping = :combined`!
    all_out_rxs = Int[]
    inf_rxs = Int[]
    for r in report.active_reactions
        if sc.reaction_sources[r] == d_sp
            push!(all_out_rxs, r)
            if _is_driven_rx_infection(sc, adapted, r)
                push!(inf_rxs, r)
            end
        end
    end
    if isempty(inf_rxs)
        throw(ArgumentError("`sellke_residuals`: driven class `:$class_sym` has no infection reactions to score."))
    end
    # When `sol.events === nothing` under `exit_grouping = :combined`, same-net reactions
    # leaving `d_sp` cannot be distinguished from trajectory counts alone; when `sol.events !== nothing`,
    # every Sellke solver records the exact proportionally sampled `rk`, so only true infection
    # reactions are in `inf_rxs` and non-infection exits (e.g. external `S --> I`) are right-censored!
    if sol.events === nothing && sol.prob.exit_grouping === :combined && !isempty(inf_rxs)
        inf_nets = Set(adapted.reactions[r].net for r in inf_rxs)
        for r in all_out_rxs
            if !(r in inf_rxs) && (adapted.reactions[r].net in inf_nets)
                push!(inf_rxs, r)
            end
        end
        sort!(inf_rxs)
    end
    has_competing_exits = length(inf_rxs) < length(all_out_rxs)

    if has_competing_exits && sol.events === nothing
        throw(ArgumentError("`sellke_residuals` requires `save_events = true` when driven class `:$class_sym` has competing non-infection exits (e.g., vaccination or mortality) so non-infection exits are right-censored instead of counted as infections."))
    end
    inf_rx_set = Set{Int}(inf_rxs)

    # Compile per-capita infection hazard for infection reactions of `class`
    h_exprs = Any[sc.per_capita_hazards[r] for r in inf_rxs]
    h_eval = _compile_hazard_functions(adapted, h_exprs, report.param_values; cache_key = inf_rxs)
    h_buf = Vector{Float64}(undef, length(h_exprs))

    ts = sol.t
    us = sol.u
    n_steps = length(ts)

    residuals = Float64[]
    censored = BitVector()
    Λ = 0.0
    u_float = zeros(Float64, length(sps))

    if sol.events !== nothing
        # Exact event-ledger integration: distinguishes infection exits from right-censored competing exits!
        ev_t = sol.events.times
        ev_r = sol.events.reaction_ids
        u_cur = copy(sol.prob.u0)
        t_cur = sol.prob.tspan[1]
        for k in eachindex(ev_t)
            tk = ev_t[k]
            rk = ev_r[k]
            dt = tk - t_cur
            if dt > 0.0 && u_cur[d_sp] > 0
                @inbounds for j in eachindex(u_float)
                    u_float[j] = Float64(u_cur[j])
                end
                h_eval.eval!(h_buf, u_float, t_cur)
                @inbounds for val in h_buf
                    if val > 0.0
                        Λ += val * dt
                    end
                end
            end
            u_before = u_cur[d_sp]
            for (si, dn) in adapted.reactions[rk].net
                u_cur[si] += dn
            end
            delta = u_cur[d_sp] - u_before
            if delta > 0
                throw(ArgumentError("`sellke_residuals` does not support re-entry or births into driven class `:$class_sym` (observed count increase +$delta at t=$tk)."))
            elseif delta < 0
                is_inf = rk in inf_rx_set
                for _ in 1:(-delta)
                    push!(residuals, Λ)
                    push!(censored, !is_inf)
                end
            end
            t_cur = tk
        end
        t_end = ts[end]
        if isfinite(t_end) && t_end > t_cur && u_cur[d_sp] > 0
            @inbounds for j in eachindex(u_float)
                u_float[j] = Float64(u_cur[j])
            end
            h_eval.eval!(h_buf, u_float, t_cur)
            dt_tail = t_end - t_cur
            @inbounds for val in h_buf
                if val > 0.0
                    Λ += val * dt_tail
                end
            end
        end
        n_cens_end = u_cur[d_sp]
    else
        for k in 1:(n_steps - 1)
            dt = ts[k + 1] - ts[k]
            u_pre = us[k]
            u_post = us[k + 1]

            if dt > 0.0 && u_pre[d_sp] > 0
                @inbounds for j in eachindex(u_float)
                    u_float[j] = Float64(u_pre[j])
                end
                h_eval.eval!(h_buf, u_float, ts[k])
                @inbounds for val in h_buf
                    if val > 0.0
                        Λ += val * dt
                    end
                end
            end

            delta = u_post[d_sp] - u_pre[d_sp]
            if delta > 0
                throw(ArgumentError("`sellke_residuals` does not support re-entry or births into driven class `:$class_sym` (observed count increase +$delta at t=$(ts[k + 1]))."))
            elseif delta < 0
                for _ in 1:(-delta)
                    push!(residuals, Λ)
                    push!(censored, false)
                end
            end
        end
        n_cens_end = us[end][d_sp]
    end

    # Remaining uninfected susceptibles at t_end are right-censored at Λ(t_end)
    for _ in 1:n_cens_end
        push!(residuals, Λ)
        push!(censored, true)
    end

    n_events = count(!, censored)
    n_cens = count(censored)
    m_score = Float64(n_events) - sum(residuals)
    z_score = m_score / sqrt(Float64(max(1, n_events)))
    km_q, km_s, km_err = _kaplan_meier_exp1_calibration(residuals, censored)

    return SellkeResidualResult(class_sym, residuals, censored, Λ, n_events, n_cens,
                                m_score, z_score, km_q, km_s, km_err)
end

"""
    loglikelihood_jump_path(sol::SellkeSolution; net_jump::Bool = false) -> Float64

Exact CTMC jump-path log-likelihood for an autonomous Markov model:
`ℓ = ∑_{k=1}^K log a_{r_k}(u_{k-1}, t_k) - ∑_{k=0}^K (∑_r a_r(u_k)) (t_{k+1} - t_k)`.

Requires `sol` to have been simulated with `save_events = true` (or `net_jump = true`,
in which case compatible reactions sharing identical net stoichiometry are summed).
Rejects models carrying non-exponential Sellke dwell metadata, heterogeneity,
non-well-mixed engines, or (when `net_jump = true`) `saveat`-coarsened trajectories
without an event ledger.
"""
function loglikelihood_jump_path(sol::SellkeSolution, pmap = nothing; net_jump::Bool = false)::Float64
    _validate_wellmixed_continuous_solution(sol, "loglikelihood_jump_path")
    if sol.retcode === SciMLBase.ReturnCode.Failure
        throw(ArgumentError("`loglikelihood_jump_path` cannot evaluate a failed simulation (retcode = $(sol.retcode))."))
    end
    adapted = sol.report.structural.adapted
    if _get_cached_has_nonexp(sol.report)
        throw(ArgumentError("`loglikelihood_jump_path` applies to pure-jump Markov models only (not non-exponential dwell metadata)."))
    end
    if !adapted.is_autonomous || any(rx -> rx.time_dependent, adapted.reactions)
        throw(ArgumentError("`loglikelihood_jump_path` currently supports autonomous Markov models only."))
    end
    sus_dists, inf_dists = _get_cached_het_dists(sol.report)
    if any(!isnothing, sus_dists) || any(!isnothing, inf_dists)
        throw(ArgumentError("`loglikelihood_jump_path` requires homogeneous susceptibility and infectivity."))
    end

    cp = if pmap === nothing
        _get_cached_propensities(sol.report)
    else
        p_merged = copy(sol.report.param_values)
        p_iter = pmap isa Pair ? (pmap,) : pmap
        Base.@lock _SYMBOLICS_LOCK begin
            vmap = _symmap_to_varmap(adapted.system, p_iter)
            for (k, v) in vmap
                (v isa Real && isfinite(Float64(v))) ||
                    throw(AdapterError(["Parameter `$k` must be a finite real number; got `$v`."]))
                idx = _find_species_index(Symbolics.unwrap(k), adapted.parameters)
                idx === nothing && throw(AdapterError(["Unknown parameter `$k` supplied to `loglikelihood_jump_path`."]))
                p_merged[adapted.parameters[idx]] = Float64(v)
            end
        end
        compile_propensities(adapted, p_merged)
    end
    n_rx = length(adapted.reactions)
    rates = Vector{Float64}(undef, n_rx)

    ts = sol.t
    us = sol.u
    ll = 0.0
    if !net_jump
        sol.events === nothing &&
            throw(ArgumentError("`loglikelihood_jump_path` requires `save_events = true` (or pass `net_jump = true`)."))
        # Every Sellke solver records the exact proportionally sampled reaction ID `rk` in
        # `sol.events.reaction_ids`, so score by `rates[rk]` directly (use `net_jump = true`
        # to sum across indistinguishable same-stoichiometry reactions).
        ev_t = sol.events.times
        ev_r = sol.events.reaction_ids
        u_cur = copy(sol.prob.u0)
        t_cur = sol.prob.tspan[1]
        for k in eachindex(ev_t)
            tk = ev_t[k]
            rk = ev_r[k]
            cp(rates, u_cur, t_cur)
            dt = tk - t_cur
            @inbounds for j in 1:n_rx
                _diag_rx_enabled(adapted.reactions[j], u_cur) || continue
                rj = rates[j]
                (!isfinite(rj) || rj < -1e-12) && return -Inf
                if dt > 0.0 && rj > 0.0
                    ll -= rj * dt
                end
            end
            ark = _diag_rx_enabled(adapted.reactions[rk], u_cur) ? rates[rk] : 0.0
            (isfinite(ark) && ark > 0.0) || return -Inf
            ll += log(ark)
            for (si, dn) in adapted.reactions[rk].net
                u_cur[si] += dn
            end
            t_cur = tk
        end
        # Final survival interval [t_last, t_end]
        t_end = sol.retcode == SciMLBase.ReturnCode.MaxIters ?
                (isempty(ev_t) ? t_cur : ev_t[end]) :
                (isfinite(sol.prob.tspan[2]) ? sol.prob.tspan[2] : (isempty(ts) ? t_cur : ts[end]))
        if isfinite(t_end) && t_end > t_cur
            cp(rates, u_cur, t_cur)
            dt_rem = t_end - t_cur
            @inbounds for j in 1:n_rx
                _diag_rx_enabled(adapted.reactions[j], u_cur) || continue
                rj = rates[j]
                (!isfinite(rj) || rj < -1e-12) && return -Inf
                rj > 0.0 && (ll -= rj * dt_rem)
            end
        end
        if sol.retcode === SciMLBase.ReturnCode.Success && isinf(sol.prob.tspan[2])
            cp(rates, u_cur, isfinite(t_end) ? t_end : t_cur)
            a_inf = 0.0
            @inbounds for j in 1:n_rx
                _diag_rx_enabled(adapted.reactions[j], u_cur) || continue
                rj = rates[j]
                (!isfinite(rj) || rj < -1e-12) && return -Inf
                rj > 0.0 && (a_inf += rj)
            end
            if a_inf > 0.0
                return -Inf
            end
        end
    else
        if sol.observation_mode !== :full_events
            throw(ArgumentError("`loglikelihood_jump_path(sol; net_jump = true)` requires an uncoarsened full-event trajectory (`saveat = nothing`); got `observation_mode = :$(sol.observation_mode)`."))
        end
        isempty(ts) && return 0.0
        # Net-jump mode: sum propensities of all reactions matching observed Δu = u[k+1] - u[k],
        # excluding invisible zero-net self-transitions (e.g. A --> A) from observable exit rates.
        obs_rxs = Int[j for j in 1:n_rx if !isempty(adapted.reactions[j].net)]
        for k in 1:(length(ts) - 1)
            dt = ts[k + 1] - ts[k]
            u_pre = us[k]
            u_post = us[k + 1]
            cp(rates, u_pre, ts[k])
            if dt > 0.0
                for j in obs_rxs
                    _diag_rx_enabled(adapted.reactions[j], u_pre) || continue
                    rj = rates[j]
                    (!isfinite(rj) || rj < -1e-12) && return -Inf
                    rj > 0.0 && (ll -= rj * dt)
                end
            else
                for j in obs_rxs
                    _diag_rx_enabled(adapted.reactions[j], u_pre) || continue
                    rj = rates[j]
                    (!isfinite(rj) || rj < -1e-12) && return -Inf
                end
            end
            if u_post != u_pre
                # Build canonical sparse net diff
                du = Pair{Int, Int}[i => (u_post[i] - u_pre[i]) for i in eachindex(u_pre) if u_post[i] != u_pre[i]]
                a_max = 0.0
                for j in obs_rxs
                    _diag_rx_enabled(adapted.reactions[j], u_pre) || continue
                    if adapted.reactions[j].net == du
                        rj = rates[j]
                        (!isfinite(rj) || rj < -1e-12) && return -Inf
                        rj > a_max && (a_max = rj)
                    end
                end
                (isfinite(a_max) && a_max > 0.0) || return -Inf
                s_match = 0.0
                for j in obs_rxs
                    _diag_rx_enabled(adapted.reactions[j], u_pre) || continue
                    if adapted.reactions[j].net == du
                        rj = rates[j]
                        rj > 0.0 && (s_match += rj / a_max)
                    end
                end
                (isfinite(s_match) && s_match > 0.0) || return -Inf
                ll += log(a_max) + log(s_match)
            end
        end
        if sol.retcode === SciMLBase.ReturnCode.Success && isinf(sol.prob.tspan[2])
            cp(rates, us[end], ts[end])
            a_obs = 0.0
            for j in obs_rxs
                _diag_rx_enabled(adapted.reactions[j], us[end]) || continue
                rj = rates[j]
                (!isfinite(rj) || rj < -1e-12) && return -Inf
                rj > 0.0 && (a_obs += rj)
            end
            if a_obs > 0.0
                return -Inf
            end
        end
    end
    return ll
end

# ---------------------------------------------------------------------------
# Non-Markovian Individual-Labelled Path Log-Likelihood (AD / ForwardDiff-safe)
# ---------------------------------------------------------------------------

@inline _dual_abs_le(x::Float64, tol::Float64)::Bool = abs(x) <= tol

@inline function _dual_abs_le(x::Real, tol::Float64)::Bool
    abs(_primal_f64(x)) <= tol || return false
    if hasproperty(x, :partials)
        ps = getproperty(x, :partials)
        for p in ps
            abs(_primal_f64(p)) <= tol || return false
        end
    elseif hasproperty(x, :der)
        abs(_primal_f64(getproperty(x, :der))) <= tol || return false
    end
    return true
end

# 24-point Gauss-Laguerre quadrature nodes and weights for ∫_0^∞ exp(-t) g(t) dt
# Achieves < 1e-15 accuracy across the entire ultra-extreme Gamma right tail (q <= 1e-250)
# and is natively infinitely differentiable in any Dual / nested-Dual type T.
const _GLAG24_X = (
    0.0590198521815079, 0.31123914619848364, 0.7660969055459348, 1.4255975908036131,
    2.2925620586321895, 3.3707742642089973, 4.665083703467165, 6.181535118736765,
    7.927539247172148, 9.912098015077701, 12.146102711729766, 14.642732289596678,
    17.41799264650897, 20.491460082616427, 23.88732984816972, 27.63593717433272,
    31.77604135237471, 36.35840580165161, 41.45172048487078, 47.15310644515628,
    53.608574544695095, 61.05853144721879, 69.96224003510505, 81.49827923394898
)
const _GLAG24_W = (
    0.14281197333478146, 0.2587741075174239, 0.25880670727287014, 0.18332268897777776,
    0.09816627262991882, 0.04073247815140875, 0.013226019405120153, 0.0033693490584782893,
    0.0006721625640935373, 0.00010446121465927445, 1.2544721977993099e-5, 1.1513158127372624e-6,
    7.960812959133577e-8, 4.072858987549901e-9, 1.5070082262925814e-10, 3.9177365150584085e-12,
    6.894181052958124e-14, 7.819800382459372e-16, 5.3501888130099366e-18, 2.0105174645555127e-20,
    3.605765864552722e-23, 2.451818845878231e-26, 4.088301593680463e-30, 5.575345788327854e-35
)

@inline function _is_nested_dual(x::Real)::Bool
    (x isa Float64 || x isa Integer) && return false
    if hasproperty(x, :value)
        v = getproperty(x, :value)
        !(v isa Float64 || v isa Integer) && return true
    elseif hasproperty(x, :val)
        v = getproperty(x, :val)
        !(v isa Float64 || v isa Integer) && return true
    end
    if hasproperty(x, :partials)
        for p in getproperty(x, :partials)
            !(p isa Float64 || p isa Integer) && return true
        end
    elseif hasproperty(x, :der)
        d = getproperty(x, :der)
        !(d isa Float64 || d isa Integer) && return true
    end
    return false
end

function _gamma_logq_ad(a::Real, z::Real)
    T = promote_type(typeof(a), typeof(z), Float64)
    aa = T(a)
    zz = T(z)
    a_primal = _primal_f64(aa)
    z_primal = _primal_f64(zz)
    z_primal < 0.0 && return zero(T)
    if z_primal == 0.0
        return a_primal == 1.0 ? -zz : zero(T)
    end
    isinf(z_primal) && return convert(T, -Inf)

    if _dual_has_inf(zz) && z_primal > 0.0 && a_primal > 0.0
        base = _gamma_logq_ad(aa, convert(T, z_primal))
        logq0 = _primal_f64(base)
        if isfinite(logq0)
            log_pdf = a_primal > 100.0 ? _stirling_log_poisson_pdf_f64(a_primal, z_primal) :
                      ((a_primal - 1.0) * log(z_primal) - z_primal - SpecialFunctions.loggamma(a_primal))
            log_dz = log_pdf - logq0
            df_dz = log_dz > 709.782712893384 ? -Inf : (log_dz < -740.0 ? 0.0 : -exp(log_dz))
            return base + _scale_partials_safe(0.0, zz, df_dz)
        end
        return base
    end

    # Large-shape regime (a > 400): O(1) exact primal via SpecialFunctions.gamma_inc + exact ∂/∂z,
    # 4-point Richardson ∂/∂a (skipped when `a` is non-dual), exact 2nd-order Taylor for nested duals,
    # and 24-point Gauss-Laguerre quadrature in type T for the ultra-extreme right tail (q <= 1e-250).
    if a_primal > 400.0
        p0, q0 = SpecialFunctions.gamma_inc(a_primal, z_primal, 0)
        if q0 > 1e-250 && isfinite(q0)
            logq0 = q0 > 0.5 ? log1p(-p0) : log(q0)
            # Exact analytical ∂(log Q)/∂z = -z^(a-1) exp(-z) / (Γ(a) * Q(a, z))
            log_dz = _stirling_log_poisson_pdf_f64(a_primal, z_primal) - logq0
            df_dz = log_dz < -700.0 ? 0.0 : -exp(log_dz)
            nested = _is_nested_dual(aa) || _is_nested_dual(zz)
            # Fast path when `a` carries no dual derivative and we are not in nested AD
            if (a isa AbstractFloat || a isa Integer) && !nested
                return T(logq0) + T(df_dz) * (zz - T(z_primal))
            end
            # 4-point Richardson central difference for ∂(log Q)/∂a (relative error < 1e-13 in O(1) time)
            h = min(0.1 * a_primal, max(1e-5, 1e-5 * sqrt(a_primal), 64.0 * eps(a_primal)))
            pp1, qp1 = SpecialFunctions.gamma_inc(a_primal + h, z_primal, 0)
            pm1, qm1 = SpecialFunctions.gamma_inc(a_primal - h, z_primal, 0)
            pp2, qp2 = SpecialFunctions.gamma_inc(a_primal + 2.0 * h, z_primal, 0)
            pm2, qm2 = SpecialFunctions.gamma_inc(a_primal - 2.0 * h, z_primal, 0)
            if qp1 > 1e-250 && qm1 > 1e-250 && qp2 > 1e-250 && qm2 > 1e-250
                lqp1 = qp1 > 0.5 ? log1p(-pp1) : log(qp1)
                lqm1 = qm1 > 0.5 ? log1p(-pm1) : log(qm1)
                lqp2 = qp2 > 0.5 ? log1p(-pp2) : log(qp2)
                lqm2 = qm2 > 0.5 ? log1p(-pm2) : log(qm2)
                df_da = (8.0 * (lqp1 - lqm1) - (lqp2 - lqm2)) / (12.0 * h)
                da = aa - T(a_primal)
                dz = zz - T(z_primal)
                if !nested
                    return T(logq0) + T(df_da) * da + T(df_dz) * dz
                end
                # Nested duals (Hessians): exact analytical ∂²/∂z², ∂²/∂a∂z and 5-point Richardson ∂²/∂a²
                d2_zz = df_dz * ((a_primal - 1.0) / z_primal - 1.0 - df_dz)
                d2_az = df_dz * (log(z_primal) - SpecialFunctions.digamma(a_primal) - df_da)
                h2 = min(0.1 * a_primal, max(1e-3, 1e-3 * sqrt(a_primal)))
                pp1_2, qp1_2 = SpecialFunctions.gamma_inc(a_primal + h2, z_primal, 0)
                pm1_2, qm1_2 = SpecialFunctions.gamma_inc(a_primal - h2, z_primal, 0)
                pp2_2, qp2_2 = SpecialFunctions.gamma_inc(a_primal + 2.0 * h2, z_primal, 0)
                pm2_2, qm2_2 = SpecialFunctions.gamma_inc(a_primal - 2.0 * h2, z_primal, 0)
                if qp1_2 > 1e-250 && qm1_2 > 1e-250 && qp2_2 > 1e-250 && qm2_2 > 1e-250
                    lqp1_2 = qp1_2 > 0.5 ? log1p(-pp1_2) : log(qp1_2)
                    lqm1_2 = qm1_2 > 0.5 ? log1p(-pm1_2) : log(qm1_2)
                    lqp2_2 = qp2_2 > 0.5 ? log1p(-pp2_2) : log(qp2_2)
                    lqm2_2 = qm2_2 > 0.5 ? log1p(-pm2_2) : log(qm2_2)
                    d2_aa = (-lqp2_2 + 16.0 * lqp1_2 - 30.0 * logq0 + 16.0 * lqm1_2 - lqm2_2) / (12.0 * h2 * h2)
                    return T(logq0) + T(df_da) * da + T(df_dz) * dz +
                           T(0.5) * (T(d2_aa) * da * da + T(2.0 * d2_az) * da * dz + T(d2_zz) * dz * dz)
                elseif z_primal <= a_primal + 1.0
                    return T(logq0) + T(df_da) * da + T(df_dz) * dz
                end
            elseif z_primal <= a_primal + 1.0
                return T(logq0) + T(df_dz) * (zz - T(z_primal))
            end
        end
        # Ultra-extreme right tail (z > a + 1): Γ(a, z) = z^(a-1) exp(-z) * scale * ∫_0^∞ exp(-t) g(t) dt
        # Exact to < 1e-15 via 24-point Gauss-Laguerre quadrature + cancellation-free Stirling AD prefactor!
        scale = zz / (zz - aa + one(T))
        int_val = zero(T)
        @inbounds for m in 1:24
            t_q = T(_GLAG24_X[m])
            w_q = T(_GLAG24_W[m])
            int_val += w_q * exp((aa - one(T)) * log1p(scale * t_q / zz) - (scale - one(T)) * t_q)
        end
        return _stirling_log_poisson_pdf_ad(aa, zz) + log(scale * int_val)
    end

    if z_primal < a_primal + 1.0
        # For small a and small z <= 0.5, compute Q(a, z) = 1 - P(a, z) without 1 - P cancellation:
        # Q(a, z) = -expm1(a*log(z) - loggamma(a+1)) - a*exp(a*log(z) - loggamma(a+1)) * ∑_{k>=1} (-z)^k / (k!*(a+k))
        if a_primal < 0.5 && z_primal <= 0.5
            lg1pa = if a_primal < 1e-4
                aa * (-T(0.5772156649015329) + aa * (T(0.8224670334241132) +
                      aa * (-T(0.4006856343865314) + aa * (T(0.2705808084277845) -
                      aa * T(0.2073855510286740)))))
            else
                SpecialFunctions.loggamma(aa + one(T))
            end
            log_c = aa * _safe_log_ad(zz) - lg1pa
            if _dual_has_inf(log_c) && !_is_nested_dual(aa) && !_is_nested_dual(zz)
                lg1pa_p = a_primal < 1e-4 ?
                    a_primal * (-0.5772156649015329 + a_primal * (0.8224670334241132 +
                    a_primal * (-0.4006856343865314 + a_primal * (0.2705808084277845 -
                    a_primal * 0.2073855510286740)))) :
                    SpecialFunctions.loggamma(a_primal + 1.0)
                log_c_p = a_primal * log(z_primal) - lg1pa_p
                c_p = exp(log_c_p)
                t_p = -z_primal
                s1_p = t_p / (a_primal + 1.0)
                ds1_da_p = -t_p / ((a_primal + 1.0) * (a_primal + 1.0))
                for k in 2:60
                    t_p *= -z_primal / Float64(k)
                    ak = a_primal + Float64(k)
                    add_k = t_p / ak
                    s1_p += add_k
                    ds1_da_p -= add_k / ak
                    abs(add_k) <= 1e-16 * max(1.0, abs(s1_p)) && break
                end
                q0 = -expm1(log_c_p) - a_primal * c_p * s1_p
                q0 > 0.0 || return convert(T, -Inf)
                log_q0 = log(q0)
                l_dz = log(a_primal) + (a_primal - 1.0) * log(z_primal) - z_primal - lg1pa_p - log_q0
                dlogc_da = log(z_primal) - SpecialFunctions.digamma(a_primal + 1.0)
                fac_a = -(dlogc_da * (1.0 + a_primal * s1_p) + s1_p + a_primal * ds1_da_p)
                if !(aa isa AbstractFloat) && fac_a != 0.0
                    l_da = log_c_p + log(abs(fac_a)) - log_q0
                    return _combine_log_partials_2(log_q0, zz, -1.0, l_dz, aa, sign(fac_a), l_da)
                end
                return _scale_partials_log_safe(log_q0, -zz, l_dz)
            end
            c_val = exp(log_c)
            term = -zz
            s1 = term / (aa + one(T))
            for k in 2:60
                term *= -zz / T(k)
                add_k = term / (aa + T(k))
                s1 += add_k
                if _dual_abs_le(add_k, 1e-16 * max(1.0, abs(_primal_f64(s1))))
                    break
                end
            end
            q_val = -expm1(log_c) - aa * c_val * s1
            return _primal_f64(q_val) > 0.0 ? log(q_val) : T(-Inf)
        end
        # Series for P(a, z), then log1p(-P); fall through to Lentz CF when P is close to 1
        max_iters = max(1200, ceil(Int, 14.0 * sqrt(max(1.0, a_primal))) + 600)
        ap = aa
        term = inv(aa)
        sum_s = term
        converged = false
        for i in 1:max_iters
            ap += one(T)
            term *= zz / ap
            sum_s += term
            tol_s = 1e-15 * max(1.0, abs(_primal_f64(sum_s)))
            if i >= 2 && _dual_abs_le(term, tol_s)
                converged = true
                break
            end
        end
        converged || error("_gamma_logq_ad series did not converge for a=$a_primal, z=$z_primal within $max_iters iterations.")
        log_pref = -zz + aa * _safe_log_ad(zz) - SpecialFunctions.loggamma(aa)
        lp_pref = _primal_f64(log_pref)
        if exp(lp_pref) == 0.0
            # Avoid 0.0 * Inf = NaN in exp(log_pref) for tiny z with Inf log-partial;
            # exact ∂(log Q)/∂z = -z^(a-1) exp(-z) / Γ(a)
            l_dz = (a_primal - 1.0) * log(z_primal) - z_primal - SpecialFunctions.loggamma(a_primal)
            df_dz = l_dz > 709.782712893384 ? -Inf : (l_dz < -745.1332191019412 ? 0.0 : -exp(l_dz))
            return _scale_partials_safe(0.0, zz, df_dz)
        end
        p_val = exp(log_pref) * sum_s
        if _primal_f64(p_val) <= 0.75
            return log1p(-p_val)
        end
    end
    # Large-z asymptotic regime: Q(a, z) = z^(a-1) e^(-z) / Γ(a) * (1 + (a-1)/z + (a-1)(a-2)/z^2 + ...)
    # Exact to < 1e-16 when z > 1e8 * max(1, a) and avoids Lentz CF inv(b) underflow at huge z (e.g. 1e200).
    if z_primal > 1e8 * max(1.0, a_primal)
        r1 = _safe_div_ad(aa - one(T), zz)
        r2 = _safe_div_ad(aa - convert(T, 2.0), zz)
        asym_s = one(T) + r1 * (one(T) + r2)
        log_pref = a_primal > 100.0 ?
                   _stirling_log_poisson_pdf_ad(aa, zz) :
                   (-zz + (aa - one(T)) * _safe_log_ad(zz) - SpecialFunctions.loggamma(aa))
        return log_pref + log(asym_s)
    end
    # Modified Lentz continued fraction for Q(a, z) directly in log space (tail-safe!)
    tiny = 1e-300
    min_iters = max(2, ceil(Int, a_primal) + 2)
    max_iters = max(z_primal < 1.0 ? 4000 : 1200, ceil(Int, a_primal) + 1000)
    b = zz + one(T) - aa
    c = T(1.0 / tiny)
    d = inv(b)
    h = d
    converged = false
    for i in 1:max_iters
        an = -T(i) * (T(i) - aa)
        b += T(2)
        d = an * d + b
        if abs(_primal_f64(d)) < tiny
            d = T(tiny)
        end
        c = b + an / c
        if abs(_primal_f64(c)) < tiny
            c = T(tiny)
        end
        d = inv(d)
        del = d * c
        h *= del
        if i >= min_iters && _dual_abs_le(del - one(T), 1e-15)
            converged = true
            break
        end
    end
    converged || error("_gamma_logq_ad continued fraction did not converge for a=$a_primal, z=$z_primal within $max_iters iterations.")
    return -zz + aa * log(zz) - SpecialFunctions.loggamma(aa) + log(h)
end

# Lightweight rate-form wrapper for autonomous Exponential exits so zero-primal Dual numbers
# (e.g. `γ = b^2` at `b = 0`) retain exact higher-order derivatives without `inv(0) = Inf`.
struct _ExpRateExit{T <: Real}
    rate::T
end

@inline _logpdf_ad(::Nothing, ::Float64, ::Float64 = 0.0) = -Inf
@inline _logccdf_ad(::Nothing, ::Float64, ::Float64 = 0.0) = 0.0
@inline _logsurv_ge_ad(::Nothing, ::Float64, ::Float64 = 0.0) = 0.0

@inline function _logpdf_ad(d::_ExpRateExit{T}, x::Float64, ::Float64 = 0.0) where {T <: Real}
    (x < 0.0 || _primal_f64(d.rate) <= 0.0) && return T(-Inf)
    return log(d.rate) - d.rate * x
end

@inline function _logccdf_ad(d::_ExpRateExit{T}, x::Float64, ::Float64 = 0.0) where {T <: Real}
    x <= 0.0 && return zero(T)
    isinf(x) && return _primal_f64(d.rate) > 0.0 ? T(-Inf) : zero(T)
    return -d.rate * x
end

@inline _logsurv_ge_ad(d::_ExpRateExit{T}, x::Float64, tol::Float64 = 0.0) where {T <: Real} = _logccdf_ad(d, x, tol)

@inline function _snap_discrete_x(d::UnivariateDistribution, x::Float64, tol::Float64)::Float64
    (isfinite(x) && tol > 0.0) || return x
    t_use = tol
    if d isa Distributions.LocationScale
        μ = Float64(_primal_f64(d.μ))
        σ = Float64(_primal_f64(d.σ))
        if σ == 0.0
            return abs(x - μ) <= t_use ? μ : x
        end
        z = (x - μ) / σ
        z_snap = _snap_discrete_x(d.ρ, z, t_use / abs(σ))
        return z_snap == z ? x : (μ + σ * z_snap)
    elseif d isa Distributions.Censored
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        isfinite(lo) && abs(x - lo) <= t_use && return lo
        isfinite(hi) && abs(x - hi) <= t_use && return hi
        return _snap_discrete_x(d.uncensored, x, tol)
    elseif d isa Distributions.Truncated
        return _snap_discrete_x(d.untruncated, x, tol)
    elseif d isa Distributions.MixtureModel
        best_x = x
        best_d = t_use
        for c in Distributions.components(d)
            xc = _snap_discrete_x(c, x, t_use)
            if xc != x
                diff = abs(xc - x)
                if diff <= best_d
                    best_d = diff
                    best_x = xc
                end
            end
        end
        return best_x
    elseif d isa Dirac
        v = Float64(_primal_f64(d.value))
        return (isfinite(v) && abs(x - v) <= t_use) ? v : x
    elseif d isa LogNormal && _primal_f64(d.σ) == 0.0
        v = exp(Float64(_primal_f64(d.μ)))
        return (isfinite(v) && abs(x - v) <= t_use) ? v : x
    elseif d isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d)
        best_x = x
        best_d = t_use
        @inbounds for xi in xs
            xf = Float64(_primal_f64(xi))
            diff = abs(xf - x)
            if diff <= best_d
                best_d = diff
                best_x = xf
            end
        end
        return best_x
    elseif d isa DiscreteUnivariateDistribution
        rx = round(x)
        return abs(x - rx) <= t_use ? rx : x
    end
    return x
end

@inline _is_atom_at_ad(::_ExpRateExit, x::Real, tol::Float64 = 0.0)::Bool = false

@inline function _is_atom_at_ad(d::UnivariateDistribution, x::Real, tol::Float64 = 0.0)::Bool
    xp = Float64(_primal_f64(x))
    if d isa Dirac
        vp = Float64(_primal_f64(d.value))
        isfinite(vp) || return (isinf(vp) && isinf(xp) && sign(vp) == sign(xp))
        t_use = tol > 0.0 ? tol : 8.0 * eps(max(abs(vp), abs(xp), 0.0))
        return abs(vp - xp) <= t_use
    elseif d isa LogNormal && _primal_f64(d.σ) == 0.0
        vp = exp(Float64(_primal_f64(d.μ)))
        isfinite(vp) || return (isinf(vp) && isinf(xp) && sign(vp) == sign(xp))
        t_use = tol > 0.0 ? tol : 8.0 * eps(max(abs(vp), abs(xp), 0.0))
        return abs(vp - xp) <= t_use
    elseif d isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        @inbounds for i in eachindex(xs)
            _primal_f64(ps[i]) > 0.0 || continue
            vp = Float64(_primal_f64(xs[i]))
            if !isfinite(vp)
                (isinf(vp) && isinf(xp) && sign(vp) == sign(xp)) && return true
            else
                t_use = tol > 0.0 ? tol : 8.0 * eps(max(abs(vp), abs(xp), 0.0))
                abs(vp - xp) <= t_use && return true
            end
        end
        return false
    elseif d isa Distributions.Censored
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        tol_lo = tol > 0.0 ? tol : 8.0 * eps(max(abs(xp), isfinite(lo) ? abs(lo) : 0.0, 0.0))
        tol_hi = tol > 0.0 ? tol : 8.0 * eps(max(abs(xp), isfinite(hi) ? abs(hi) : 0.0, 0.0))
        if isfinite(lo) && isfinite(hi) && lo >= hi
            return abs(xp - lo) <= tol_lo
        end
        (xp < lo - tol_lo || xp > hi + tol_hi) && return false
        if isfinite(lo) && abs(xp - lo) <= tol_lo
            return isfinite(_primal_f64(_logcdf_inclusive_ad(d.uncensored, lo, 0.0)))
        end
        if isfinite(hi) && abs(xp - hi) <= tol_hi
            return isfinite(_primal_f64(_logsurv_ge_ad(d.uncensored, hi, 0.0)))
        end
        return _is_atom_at_ad(d.uncensored, x, tol)
    elseif d isa Distributions.Truncated
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        tol_lo = tol > 0.0 ? tol : 8.0 * eps(max(abs(xp), isfinite(lo) ? abs(lo) : 0.0, 0.0))
        tol_hi = tol > 0.0 ? tol : 8.0 * eps(max(abs(xp), isfinite(hi) ? abs(hi) : 0.0, 0.0))
        (xp < lo - tol_lo || xp > hi + tol_hi) && return false
        return _is_atom_at_ad(d.untruncated, x, tol)
    elseif d isa Distributions.LocationScale
        μp = Float64(_primal_f64(d.μ))
        σp = Float64(_primal_f64(d.σ))
        if σp == 0.0
            t_use = tol > 0.0 ? tol : 8.0 * eps(max(abs(μp), abs(xp), 0.0))
            return abs(μp - xp) <= t_use
        end
        z_eval = (tol == 0.0 && _dist_has_atoms(d.ρ)) ? _affine_inv_snap(xp, μp, σp, d.ρ, 0.0) : ((xp - μp) / σp)
        return _is_atom_at_ad(d.ρ, z_eval, tol / abs(σp))
    elseif d isa Distributions.MixtureModel
        cs = Distributions.components(d)
        ps = Distributions.probs(d)
        for i in eachindex(cs)
            _primal_f64(ps[i]) > 0.0 && _is_atom_at_ad(cs[i], x, tol) && return true
        end
        return false
    elseif d isa DiscreteUnivariateDistribution
        isfinite(xp) || return false
        rx = round(xp)
        t_use = tol > 0.0 ? tol : 8.0 * eps(max(abs(rx), abs(xp), 0.0))
        abs(xp - rx) <= t_use || return false
        lo_d = try Float64(Distributions.minimum(d)) catch; -Inf end
        hi_d = try Float64(Distributions.maximum(d)) catch; Inf end
        (lo_d <= rx <= hi_d) || return false
        lp_d = try Float64(_primal_f64(Distributions.logpdf(d, rx))) catch; -Inf end
        return isfinite(lp_d)
    end
    return false
end

@inline function _scale_log_partial(p::Float64, l_tot::Float64)::Float64
    p == 0.0 && return 0.0
    isnan(p) && return NaN
    isinf(p) && return l_tot == -Inf ? 0.0 : p
    lp = log(abs(p)) + l_tot
    lp > 709.782712893384 && return copysign(Inf, p)
    lp < -745.1332191019412 && return copysign(0.0, p)
    return copysign(exp(lp), p)
end

@inline function _scale_partials_log_safe(v0::Float64, x::T, l_tot::Float64) where {T <: Real}
    x isa AbstractFloat && return convert(T, v0)
    if -700.0 <= l_tot <= 700.0
        return convert(T, v0) + (x - convert(T, _primal_f64(x))) * convert(T, exp(l_tot))
    end
    if hasproperty(x, :value) && hasproperty(x, :partials) && x.value isa Float64
        ps = map(p -> _scale_log_partial(Float64(p), l_tot), x.partials.values)
        return T(v0, typeof(x.partials)(ps))
    elseif hasproperty(x, :val) && hasproperty(x, :der) && x.val isa Float64
        return T(v0, _scale_log_partial(Float64(x.der), l_tot))
    elseif hasproperty(x, :v) && hasproperty(x, :der) && x.v isa Float64
        return T(v0, _scale_log_partial(Float64(x.der), l_tot))
    end
    slope = l_tot > 709.782712893384 ? Inf : (l_tot < -745.1332191019412 ? 0.0 : exp(l_tot))
    return _scale_partials_safe(v0, x, slope)
end

# Extended-exponent (mantissa, exponent) Float64 arithmetic: eliminates intermediate
# overflow/underflow across ±10^15 dynamic range while preserving exact bit-for-bit cancellation.
@inline _fe_from_f64(x::Float64)::Tuple{Float64, Int} = x == 0.0 ? (0.0, 0) : frexp(x)
@inline _fe_neg(a::Tuple{Float64, Int})::Tuple{Float64, Int} = (-a[1], a[2])
@inline function _fe_mul(a::Tuple{Float64, Int}, b::Tuple{Float64, Int})::Tuple{Float64, Int}
    (a[1] == 0.0 || b[1] == 0.0) && return (0.0, 0)
    m, de = frexp(a[1] * b[1])
    return (m, a[2] + b[2] + de)
end
@inline function _fe_div(a::Tuple{Float64, Int}, b::Tuple{Float64, Int})::Tuple{Float64, Int}
    a[1] == 0.0 && return (0.0, 0)
    m, de = frexp(a[1] / b[1])
    return (m, a[2] - b[2] + de)
end
@inline function _fe_add(a::Tuple{Float64, Int}, b::Tuple{Float64, Int})::Tuple{Float64, Int}
    a[1] == 0.0 && return b
    b[1] == 0.0 && return a
    if a[2] < b[2]
        a, b = b, a
    end
    de = a[2] - b[2]
    de > 60 && return a
    s = a[1] + ldexp(b[1], -de)
    s == 0.0 && return (0.0, 0)
    m, dm = frexp(s)
    return (m, a[2] + dm)
end
@inline function _fe_exp(l::Float64)::Tuple{Float64, Int}
    if l == -Inf
        return (0.0, 0)
    end
    k2 = round(Int, l / 0.6931471805599453)
    r = (l - Float64(k2) * 0.6931471803691238) - Float64(k2) * 1.9082149292705877e-10
    m, de = frexp(exp(r))
    return (m, k2 + de)
end
@inline function _fe_to_f64(a::Tuple{Float64, Int}, log_mult::Float64 = 0.0)::Float64
    m, e = a
    m == 0.0 && return 0.0
    isnan(m) && return NaN
    if log_mult == 0.0
        return ldexp(m, clamp(e, -2000, 2000))
    elseif log_mult == -Inf
        return copysign(0.0, m)
    elseif log_mult == Inf
        return copysign(Inf, m)
    elseif isnan(log_mult)
        return NaN
    elseif abs(log_mult) > 1e6
        return log_mult > 0.0 ? copysign(Inf, m) : copysign(0.0, m)
    end
    k2 = round(Int, log_mult / 0.6931471805599453)
    r = (log_mult - Float64(k2) * 0.6931471803691238) - Float64(k2) * 1.9082149292705877e-10
    return ldexp(m * exp(r), clamp(e + k2, -2000, 2000))
end

@inline function _combine_ratio_slot(px::Float64, ax::Float64, xp::Float64,
                                     pθ::Float64, aθ::Float64, θp::Float64,
                                     log_mult::Float64)::Float64
    x_z = (px == 0.0) || (ax == 0.0)
    θ_z = (pθ == 0.0) || (aθ == 0.0)
    if x_z && θ_z
        return 0.0
    elseif x_z
        (isnan(pθ) || isnan(aθ)) && return NaN
        if isinf(pθ) || isinf(aθ)
            return log_mult == -Inf ? 0.0 : copysign(Inf, pθ * aθ)
        end
        return _fe_to_f64(_fe_div(_fe_mul(_fe_from_f64(aθ), _fe_from_f64(pθ)), _fe_from_f64(θp)), log_mult)
    elseif θ_z
        (isnan(px) || isnan(ax)) && return NaN
        if isinf(px) || isinf(ax)
            return log_mult == -Inf ? 0.0 : copysign(Inf, px * ax)
        end
        return _fe_to_f64(_fe_div(_fe_mul(_fe_from_f64(ax), _fe_from_f64(px)), _fe_from_f64(xp)), log_mult)
    end
    (isnan(px) || isnan(ax) || isnan(pθ) || isnan(aθ)) && return NaN
    if !isfinite(px) || !isfinite(ax) || !isfinite(pθ) || !isfinite(aθ)
        inf1 = isinf(px) || isinf(ax)
        inf2 = isinf(pθ) || isinf(aθ)
        s1 = copysign(1.0, px) * copysign(1.0, ax)
        s2 = copysign(1.0, pθ) * copysign(1.0, aθ)
        if inf1 && inf2
            return s1 == s2 ? (log_mult == -Inf ? 0.0 : s1 * Inf) : NaN
        elseif inf1
            return log_mult == -Inf ? 0.0 : s1 * Inf
        else
            return log_mult == -Inf ? 0.0 : s2 * Inf
        end
    end
    # Common-denominator form preserves exact bit-for-bit cancellation for x = c * θ
    f_xp = _fe_from_f64(xp)
    f_θp = _fe_from_f64(θp)
    num1 = _fe_mul(_fe_mul(_fe_from_f64(ax), _fe_from_f64(px)), f_θp)
    num2 = _fe_mul(_fe_mul(_fe_from_f64(aθ), _fe_from_f64(pθ)), f_xp)
    s_num = _fe_add(num1, num2)
    s_num[1] == 0.0 && return 0.0
    return _fe_to_f64(_fe_div(s_num, _fe_mul(f_xp, f_θp)), log_mult)
end

@inline function _combine_ratio_partials_2(v0::Float64,
                                           xT::T, ax::Float64, xp::Float64,
                                           θT::T, aθ::Float64, θp::Float64,
                                           log_mult::Float64 = 0.0) where {T <: Real}
    x_zero = (ax == 0.0) || (xT isa AbstractFloat)
    θ_zero = (aθ == 0.0) || (θT isa AbstractFloat)
    if x_zero && θ_zero
        return convert(T, v0)
    elseif x_zero
        lθ = log_mult + log(abs(aθ)) - log(θp)
        return _scale_partials_log_safe(v0, aθ > 0.0 ? θT : -θT, lθ)
    elseif θ_zero
        lx = log_mult + log(abs(ax)) - log(xp)
        return _scale_partials_log_safe(v0, ax > 0.0 ? xT : -xT, lx)
    end
    if hasproperty(xT, :value) && hasproperty(xT, :partials) && xT.value isa Float64 &&
       hasproperty(θT, :value) && hasproperty(θT, :partials) && θT.value isa Float64
        ps = map((px, pθ) -> _combine_ratio_slot(Float64(px), ax, xp, Float64(pθ), aθ, θp, log_mult),
                 xT.partials.values, θT.partials.values)
        return T(v0, typeof(xT.partials)(ps))
    elseif hasproperty(xT, :val) && hasproperty(xT, :der) && xT.val isa Float64 &&
           hasproperty(θT, :val) && hasproperty(θT, :der) && θT.val isa Float64
        return T(v0, _combine_ratio_slot(Float64(xT.der), ax, xp, Float64(θT.der), aθ, θp, log_mult))
    elseif hasproperty(xT, :v) && hasproperty(xT, :der) && xT.v isa Float64 &&
           hasproperty(θT, :v) && hasproperty(θT, :der) && θT.v isa Float64
        return T(v0, _combine_ratio_slot(Float64(xT.der), ax, xp, Float64(θT.der), aθ, θp, log_mult))
    end
    # Fallback for nested Duals or exotic Real types (strip Float64 primals first)
    dxT = xT - convert(T, _primal_f64(xT))
    dθT = θT - convert(T, _primal_f64(θT))
    _, ex = frexp(xp)
    _, eθ = frexp(θp)
    if abs(ex - eθ) <= 500
        e_max = max(ex, eθ)
        sx_p = ldexp(θp, -e_max)
        sθ_p = ldexp(xp, -e_max)
        cx = ax * sx_p
        cθ = aθ * sθ_p
        m = max(abs(cx), abs(cθ))
        if m > 0.0 && isfinite(m)
            nx = cx / m
            nθ = cθ / m
            comb = convert(T, nx) * dxT + convert(T, nθ) * dθT
            l_tot = log_mult + log(m) - log(xp) - log(sx_p)
            return _scale_partials_log_safe(v0, comb, l_tot)
        end
    end
    lx = log_mult + log(abs(ax)) - log(xp)
    lθ = log_mult + log(abs(aθ)) - log(θp)
    l_max = max(lx, lθ)
    if isinf(l_max)
        nx = isinf(lx) ? sign(ax) : 0.0
        nθ = isinf(lθ) ? sign(aθ) : 0.0
    else
        nx = sign(ax) * exp(lx - l_max)
        nθ = sign(aθ) * exp(lθ - l_max)
    end
    comb = convert(T, nx) * dxT + convert(T, nθ) * dθT
    return _scale_partials_log_safe(v0, comb, l_max)
end

@inline function _combine_log_slot_2(p1::Float64, s1::Float64, l1::Float64,
                                     p2::Float64, s2::Float64, l2::Float64)::Float64
    z1 = (p1 == 0.0) || (s1 == 0.0) || (l1 == -Inf)
    z2 = (p2 == 0.0) || (s2 == 0.0) || (l2 == -Inf)
    if z1 && z2
        return 0.0
    elseif z1
        return _scale_log_partial(copysign(abs(p2), p2 * s2), l2)
    elseif z2
        return _scale_log_partial(copysign(abs(p1), p1 * s1), l1)
    end
    (isnan(p1) || isnan(p2) || isnan(l1) || isnan(l2)) && return NaN
    t1_s = copysign(1.0, p1) * copysign(1.0, s1)
    t2_s = copysign(1.0, p2) * copysign(1.0, s2)
    inf1 = isinf(p1) || (isinf(l1) && l1 > 0.0)
    inf2 = isinf(p2) || (isinf(l2) && l2 > 0.0)
    if inf1 && inf2
        return t1_s == t2_s ? (t1_s * Inf) : NaN
    elseif inf1
        return t1_s * Inf
    elseif inf2
        return t2_s * Inf
    end
    lt1 = log(abs(p1)) + l1
    lt2 = log(abs(p2)) + l2
    if lt1 < lt2
        lt1, lt2 = lt2, lt1
        t1_s, t2_s = t2_s, t1_s
    end
    if t1_s == t2_s
        ls = lt1 + log1p(exp(lt2 - lt1))
    else
        lt2 == lt1 && return 0.0
        ls = lt1 + log(-expm1(lt2 - lt1))
    end
    ls > 709.782712893384 && return t1_s * Inf
    ls < -745.1332191019412 && return copysign(0.0, t1_s)
    return t1_s * exp(ls)
end

@inline function _combine_log_partials_2(v0::Float64,
                                         x1::T, s1::Float64, l1::Float64,
                                         x2::T, s2::Float64, l2::Float64) where {T <: Real}
    z1 = (s1 == 0.0) || (x1 isa AbstractFloat) || (l1 == -Inf)
    z2 = (s2 == 0.0) || (x2 isa AbstractFloat) || (l2 == -Inf)
    if z1 && z2
        return convert(T, v0)
    elseif z1
        return _scale_partials_log_safe(v0, s2 > 0.0 ? x2 : -x2, l2)
    elseif z2
        return _scale_partials_log_safe(v0, s1 > 0.0 ? x1 : -x1, l1)
    end
    if hasproperty(x1, :value) && hasproperty(x1, :partials) && x1.value isa Float64 &&
       hasproperty(x2, :value) && hasproperty(x2, :partials) && x2.value isa Float64
        ps = map((p1, p2) -> _combine_log_slot_2(Float64(p1), s1, l1, Float64(p2), s2, l2),
                 x1.partials.values, x2.partials.values)
        return T(v0, typeof(x1.partials)(ps))
    elseif hasproperty(x1, :val) && hasproperty(x1, :der) && x1.val isa Float64 &&
           hasproperty(x2, :val) && hasproperty(x2, :der) && x2.val isa Float64
        return T(v0, _combine_log_slot_2(Float64(x1.der), s1, l1, Float64(x2.der), s2, l2))
    elseif hasproperty(x1, :v) && hasproperty(x1, :der) && x1.v isa Float64 &&
           hasproperty(x2, :v) && hasproperty(x2, :der) && x2.v isa Float64
        return T(v0, _combine_log_slot_2(Float64(x1.der), s1, l1, Float64(x2.der), s2, l2))
    end
    return _scale_partials_log_safe(v0, s1 > 0.0 ? x1 : -x1, l1) +
           _scale_partials_log_safe(0.0, s2 > 0.0 ? x2 : -x2, l2)
end

@inline function _lognormal_logpdf_slot(px::Float64, xp::Float64, pμ::Float64,
                                        pσ::Float64, σp::Float64, zp_ln::Float64,
                                        lp_mult::Float64, neg_sign::Bool)::Float64
    (px == 0.0 && pμ == 0.0 && pσ == 0.0) && return 0.0
    (isnan(px) || isnan(pμ) || isnan(pσ)) && return NaN
    if isfinite(px) && isfinite(pμ) && isfinite(pσ)
        d_lx = _fe_div(_fe_from_f64(px), _fe_from_f64(xp))
        d_lσ = _fe_div(_fe_from_f64(pσ), _fe_from_f64(σp))
        d_y = _fe_add(d_lx, _fe_from_f64(-pμ))
        d_z = _fe_add(_fe_div(d_y, _fe_from_f64(σp)), _fe_mul(_fe_from_f64(-zp_ln), d_lσ))
        res_fe = _fe_add(_fe_add(_fe_neg(d_lx), _fe_neg(d_lσ)), _fe_mul(_fe_from_f64(-zp_ln), d_z))
        neg_sign && (res_fe = _fe_neg(res_fe))
        return _fe_to_f64(res_fe, lp_mult)
    end
    s_acc = 0.0
    if isinf(px)
        q_zs = zp_ln / σp
        s_cx = zp_ln == 0.0 ? -1.0 : ((isinf(q_zs) || abs(q_zs) > 1e150) ? -sign(zp_ln) :
                                      (1.0 + q_zs == 0.0 ? 0.0 : -sign(1.0 + q_zs)))
        if s_cx != 0.0
            s_acc = copysign(1.0, px) * s_cx
        end
    end
    if isinf(pμ) && zp_ln != 0.0
        s_t = copysign(1.0, pμ) * sign(zp_ln)
        if s_acc == 0.0
            s_acc = s_t
        elseif s_acc != s_t
            return NaN
        end
    end
    if isinf(pσ) && zp_ln * zp_ln != 1.0
        s_t = copysign(1.0, pσ) * sign(zp_ln * zp_ln - 1.0)
        if s_acc == 0.0
            s_acc = s_t
        elseif s_acc != s_t
            return NaN
        end
    end
    s_acc == 0.0 && return 0.0
    neg_sign && (s_acc = -s_acc)
    return lp_mult == -Inf ? 0.0 : (s_acc * Inf)
end

@inline function _lognormal_logpdf_partials(v0::Float64, lp_mult::Float64, neg_sign::Bool,
                                            xT::T, xp::Float64, μT::T,
                                            σT::T, σp::Float64, zp_ln::Float64) where {T <: Real}
    if hasproperty(xT, :value) && hasproperty(xT, :partials) && xT.value isa Float64 &&
       hasproperty(μT, :value) && hasproperty(μT, :partials) && μT.value isa Float64 &&
       hasproperty(σT, :value) && hasproperty(σT, :partials) && σT.value isa Float64
        ps = map((px, pμ, pσ) -> _lognormal_logpdf_slot(Float64(px), xp, Float64(pμ), Float64(pσ), σp, zp_ln, lp_mult, neg_sign),
                 xT.partials.values, μT.partials.values, σT.partials.values)
        return T(v0, typeof(xT.partials)(ps))
    elseif hasproperty(xT, :val) && hasproperty(xT, :der) && xT.val isa Float64 &&
           hasproperty(μT, :val) && hasproperty(μT, :der) && μT.val isa Float64 &&
           hasproperty(σT, :val) && hasproperty(σT, :der) && σT.val isa Float64
        return T(v0, _lognormal_logpdf_slot(Float64(xT.der), xp, Float64(μT.der), Float64(σT.der), σp, zp_ln, lp_mult, neg_sign))
    elseif hasproperty(xT, :v) && hasproperty(xT, :der) && xT.v isa Float64 &&
           hasproperty(μT, :v) && hasproperty(μT, :der) && μT.v isa Float64 &&
           hasproperty(σT, :v) && hasproperty(σT, :der) && σT.v isa Float64
        return T(v0, _lognormal_logpdf_slot(Float64(xT.der), xp, Float64(μT.der), Float64(σT.der), σp, zp_ln, lp_mult, neg_sign))
    end
    q_zs = zp_ln / σp
    dx_num = (isinf(q_zs) || abs(q_zs) > 1e150) ? (-sign(zp_ln)) : (-(1.0 + q_zs))
    dσ_num = zp_ln * zp_ln - 1.0
    sgn = neg_sign ? -1.0 : 1.0
    res = _combine_ratio_partials_2(v0, xT, sgn * dx_num, xp, σT, sgn * dσ_num, σp, lp_mult)
    if !(μT isa AbstractFloat) && zp_ln != 0.0
        res += _scale_partials_log_safe(0.0, (sgn * zp_ln) > 0.0 ? μT : -μT, lp_mult + log(abs(zp_ln)) - log(σp))
    end
    return res
end

@inline function _lognormal_tail_slot(px::Float64, xp::Float64, pμ::Float64,
                                      pσ::Float64, σp::Float64, w_p::Float64,
                                      log_mult::Float64, neg_sign::Bool)::Float64
    (px == 0.0 && pμ == 0.0 && pσ == 0.0) && return 0.0
    (isnan(px) || isnan(pμ) || isnan(pσ)) && return NaN
    if isfinite(px) && isfinite(pμ) && isfinite(pσ)
        d_lx = _fe_div(_fe_from_f64(px), _fe_from_f64(xp))
        d_lσ = _fe_div(_fe_from_f64(pσ), _fe_from_f64(σp))
        d_y = _fe_add(d_lx, _fe_from_f64(-pμ))
        d_w = _fe_add(_fe_div(d_y, _fe_from_f64(σp)), _fe_mul(_fe_from_f64(-w_p), d_lσ))
        neg_sign && (d_w = _fe_neg(d_w))
        return _fe_to_f64(d_w, log_mult)
    end
    return 0.0
end

@inline function _lognormal_tail_partials(v0::Float64, log_mult::Float64, neg_sign::Bool,
                                          xT::T, xp::Float64, μT::T,
                                          σT::T, σp::Float64, w_p::Float64) where {T <: Real}
    if hasproperty(xT, :value) && hasproperty(xT, :partials) && xT.value isa Float64 &&
       hasproperty(μT, :value) && hasproperty(μT, :partials) && μT.value isa Float64 &&
       hasproperty(σT, :value) && hasproperty(σT, :partials) && σT.value isa Float64
        ps = map((px, pμ, pσ) -> _lognormal_tail_slot(Float64(px), xp, Float64(pμ), Float64(pσ), σp, w_p, log_mult, neg_sign),
                 xT.partials.values, μT.partials.values, σT.partials.values)
        return T(v0, typeof(xT.partials)(ps))
    elseif hasproperty(xT, :val) && hasproperty(xT, :der) && xT.val isa Float64 &&
           hasproperty(μT, :val) && hasproperty(μT, :der) && μT.val isa Float64 &&
           hasproperty(σT, :val) && hasproperty(σT, :der) && σT.val isa Float64
        return T(v0, _lognormal_tail_slot(Float64(xT.der), xp, Float64(μT.der), Float64(σT.der), σp, w_p, log_mult, neg_sign))
    elseif hasproperty(xT, :v) && hasproperty(xT, :der) && xT.v isa Float64 &&
           hasproperty(μT, :v) && hasproperty(μT, :der) && μT.v isa Float64 &&
           hasproperty(σT, :v) && hasproperty(σT, :der) && σT.v isa Float64
        return T(v0, _lognormal_tail_slot(Float64(xT.der), xp, Float64(μT.der), Float64(σT.der), σp, w_p, log_mult, neg_sign))
    end
    return convert(T, v0)
end

@inline function _log1mexp_ad(lq::T) where {T <: Real}
    lqp = _primal_f64(lq)
    lqp >= 0.0 && return convert(T, -Inf)
    (!isfinite(lqp) || exp(lqp) == 0.0) && return zero(T)
    return lqp > -0.6931471805599453 ? _safe_log_ad(-expm1(lq)) : log1p(-exp(lq))
end

@inline function _stirling_log_poisson_pdf_ad(a::T, z::T) where {T <: Real}
    ap = _primal_f64(a)
    zp = _primal_f64(z)
    δ = _safe_div_ad(z - a, a)
    δp = (zp - ap) / ap
    main = if isfinite(δp) && abs(δp) < 0.5
        a * _l1mx(δ) - log1p(δ)
    else
        (a - z) + (a - one(T)) * (_safe_log_ad(z) - _safe_log_ad(a))
    end
    return main - convert(T, 0.5) * (_safe_log_ad(a) + log(convert(T, 2.0 * Float64(π)))) - _stirling_B(a)
end

@inline function _stirling_log_poisson_pdf_f64(a::Float64, z::Float64)::Float64
    δ = (z - a) / a
    main = if abs(δ) < 0.5
        a * _l1mx(δ) - log1p(δ)
    else
        (a - z) + (a - 1.0) * (log(z) - log(a))
    end
    return main - 0.5 * (log(a) + log(2.0 * Float64(π))) - _stirling_B(a)
end

@inline function _stirling_log_beta_pdf_f64(z::Float64, omz::Float64, a::Float64, b::Float64)::Float64
    s = a + b
    log_s = isfinite(s) ? log(s) : (log(max(a, b)) + log1p(min(a, b) / max(a, b)))
    log_z = omz < 0.5 ? log1p(-omz) : log(z)
    log_omz = z < 0.5 ? log1p(-z) : log(omz)
    diff_num = z * b - omz * a
    δa = diff_num / a
    δb = -diff_num / b
    main = if isfinite(s) && isfinite(diff_num) && abs(δa) < 0.5 && abs(δb) < 0.5
        a * _l1mx(δa) + b * _l1mx(δb)
    else
        a * (log_z - (log(a) - log_s)) + b * (log_omz - (log(b) - log_s))
    end
    st_s = isfinite(s) ? _stirling_B(s) : 0.0
    return main - log_z - log_omz + 0.5 * (log(a) + log(b) - log_s - log(2.0 * Float64(π))) -
           (_stirling_B(a) + _stirling_B(b) - st_s)
end

@inline function _affine_discrete_eval_z(d_base::UnivariateDistribution, x::Real, μ::Real, σ::Real,
                                         xp::Float64, μp::Float64, σp::Float64, tol::Float64,
                                         mode::Symbol, ::Type{T}) where {T <: Real}
    if tol == 0.0 && _dist_has_atoms(d_base)
        z_raw = (xp - μp) / σp
        a = _affine_inv_snap(xp, μp, σp, d_base)
        if a != z_raw || _is_atom_at_ad(d_base, a, 0.0)
            y_a = μp + σp * a
            a_eff = if mode === :gt
                σp > 0.0 ? (y_a <= xp ? a : prevfloat(a)) : (y_a <= xp ? a : nextfloat(a))
            else # :ge
                σp > 0.0 ? (y_a >= xp ? a : nextfloat(a)) : (y_a >= xp ? a : prevfloat(a))
            end
            if x isa AbstractFloat && μ isa AbstractFloat && σ isa AbstractFloat
                return a_eff
            end
            return convert(T, a_eff) + ((convert(T, x) - convert(T, μ)) / convert(T, σ) - convert(T, z_raw))
        end
    end
    return (convert(T, x) - convert(T, μ)) / convert(T, σ)
end

@inline function _logcdf_inclusive_ad(d::UnivariateDistribution, x::Real, tol::Float64 = 0.0)
    if d isa LogNormal && _primal_f64(d.σ) == 0.0
        T = promote_type(typeof(d.μ), typeof(d.σ), typeof(float(x)))
        xp = Float64(_primal_f64(x))
        vp = exp(Float64(_primal_f64(d.μ)))
        if isinf(vp)
            return (vp > 0.0 && isinf(xp) && xp > 0.0) ? zero(T) : T(-Inf)
        end
        return xp >= vp - tol ? zero(T) : T(-Inf)
    end
    if _dist_partype(d) <: AbstractFloat && x isa AbstractFloat
        x_eff = tol > 0.0 ? _snap_discrete_x(d, Float64(x), tol) : Float64(x)
        p = _safe_cdf(d, x_eff)
        if p > 0.0
            return log(p)
        end
        return try
            _safe_logcdf(d, x_eff)
        catch e
            e isa MethodError || rethrow()
            -Inf
        end
    end
    if d isa LogNormal
        μ = d.μ
        σ = d.σ
        T = promote_type(typeof(μ), typeof(σ), typeof(float(x)))
        xp = Float64(_primal_f64(x))
        xp <= 0.0 && return T(-Inf)
        isinf(xp) && return zero(T)
        # F(x) = 0.5 * erfc(-z), where z = (log(x) - μ) / (σ * sqrt(2))
        xT_ln = convert(T, x)
        μT_ln = convert(T, μ)
        σT_ln = convert(T, σ)
        nz = _safe_div_ad(μT_ln - _safe_log_ad(xT_ln), σT_ln * convert(T, sqrt(2.0)))
        nzp = _primal_f64(nz)
        if nzp < -7.0 && (_dual_has_inf(nz) || nzp < -27.0)
            if !_is_nested_dual(xT_ln) && !_is_nested_dual(μT_ln) && !_is_nested_dual(σT_ln)
                σp_ln = _primal_f64(σT_ln)
                w_p = -sqrt(2.0) * nzp
                return _lognormal_tail_partials(0.0, -nzp * nzp - 0.5 * log(2π), false,
                                                xT_ln, xp, μT_ln, σT_ln, σp_ln, w_p)
            elseif nzp < -27.29
                return zero(T)
            end
        end
        if nzp > 1e153
            return _scale_partials_safe(-Inf, nz, -Inf)
        elseif nzp > 1e9
            return -nz * nz - _safe_log_ad(convert(T, 2.0 * sqrt(π)) * nz)
        elseif nzp > 20.0
            if _dual_has_inf(nz)
                inv2z2_p = inv(2.0 * nzp * nzp)
                s_p = 1.0; ds_p = 0.0; term_p = 1.0
                for m in 1:8
                    term_p *= -(2 * m - 1) * inv2z2_p
                    s_p += term_p
                    ds_p += (-2.0 * m / nzp) * term_p
                end
                v0 = -nzp * nzp - log(2.0 * sqrt(π) * nzp) + log(s_p)
                slope_nz = -2.0 * nzp - 1.0 / nzp + ds_p / s_p
                return _scale_partials_safe(v0, nz, slope_nz)
            end
            inv2z2 = inv(convert(T, 2.0) * nz * nz)
            s = one(T)
            term = one(T)
            for m in 1:8
                term *= -convert(T, 2 * m - 1) * inv2z2
                s += term
            end
            return -nz * nz - _safe_log_ad(convert(T, 2.0 * sqrt(π)) * nz) + log(s)
        elseif nzp > 0.0
            try
                return SpecialFunctions.logerfc(nz) - convert(T, log(2.0))
            catch e
                e isa MethodError || rethrow()
            end
        end
        return log(convert(T, 0.5) * SpecialFunctions.erfc(nz))
    elseif d isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        T = promote_type(float(eltype(ps)), typeof(float(x)), Float64)
        x_snap = _snap_discrete_x(d, Float64(_primal_f64(x)), tol)
        p_acc = zero(T)
        @inbounds for i in eachindex(xs)
            if Float64(_primal_f64(xs[i])) <= x_snap
                p_acc += convert(T, ps[i])
            end
        end
        return _primal_f64(p_acc) > 0.0 ? log(p_acc) : convert(T, -Inf)
    end
    lc = _logccdf_ad(d, x, tol)
    return _log1mexp_ad(lc)
end

# AD-safe log regularized incomplete beta `log I_z(a, b)` with explicit `omz = 1 - z`
# (O(1) beta_inc + exact ∂/∂z & Richardson ∂/∂a, ∂/∂b for large shapes; Lentz CF in tails / small shapes).
function _log_incbeta_cf_ad(z::T, omz::T, a::T, b::T) where {T <: Real}
    ap, bp = _primal_f64(a), _primal_f64(b)
    zp, omzp = _primal_f64(z), _primal_f64(omz)
    sd_est = sqrt(max(1.0, (ap / (ap + bp)) * bp))
    max_m = sd_est > 1.5e4 ? 200_000 : min(200_000, max(400, ceil(Int, 12.0 * sd_est) + 400))
    qab = a + b
    qap = a + one(T)
    qam = a - one(T)
    c = one(T)
    d = one(T) - qab * z / qap
    if abs(_primal_f64(d)) < 1e-30
        d = T(1e-30)
    end
    d = inv(d)
    h = d
    converged = false
    for m in 1:max_m
        m2 = T(2 * m)
        aa = (T(m) / (qam + m2)) * (((b - T(m)) * z) / (a + m2))
        d = one(T) + aa * d
        abs(_primal_f64(d)) < 1e-30 && (d = T(1e-30))
        c = one(T) + aa / c
        abs(_primal_f64(c)) < 1e-30 && (c = T(1e-30))
        d = inv(d)
        h *= d * c
        aa = -((a + T(m)) / (a + m2)) * (((qab + T(m)) * z) / (qap + m2))
        d = one(T) + aa * d
        abs(_primal_f64(d)) < 1e-30 && (d = T(1e-30))
        c = one(T) + aa / c
        abs(_primal_f64(c)) < 1e-30 && (c = T(1e-30))
        d = inv(d)
        del = d * c
        h *= del
        if _dual_abs_le(del - one(T), 1e-15)
            converged = true
            break
        end
    end
    converged || error("_log_incbeta_cf_ad did not converge for a=$ap, b=$bp, z=$zp within $max_m iterations.")
    log_z = omzp < 0.5 ? log1p(-omz) : log(z)
    log_omz = zp < 0.5 ? log1p(-z) : log(omz)
    if bp > 1e5 * ap && bp > 400.0
        r_ab = a / b
        log_rf_b = a * log(b) + (a - T(0.5)) * log1p(r_ab) + b * _l1mx(r_ab) + _stirling_B(a + b) - _stirling_B(b)
        return a * log_z + log_rf_b + b * log_omz - SpecialFunctions.loggamma(a) - log(a) + log(h)
    end
    logB = SpecialFunctions.loggamma(a) + SpecialFunctions.loggamma(b) - SpecialFunctions.loggamma(a + b)
    return a * log_z + b * log_omz - logB - log(a) + log(h)
end

function _log_incbeta_ad(z::Real, omz::Real, a::Real, b::Real)
    T = promote_type(typeof(float(z)), typeof(float(omz)), typeof(float(a)), typeof(float(b)))
    zt, omzt, at, bt = convert(T, z), convert(T, omz), convert(T, a), convert(T, b)
    zp = _primal_f64(zt)
    omzp = _primal_f64(omzt)
    ap = _primal_f64(at)
    bp = _primal_f64(bt)
    zp <= 0.0 && return convert(T, -Inf)
    if omzp <= 0.0
        return bp == 1.0 ? at * (omzp < 0.5 ? log1p(-omzt) : log(zt)) : zero(T)
    end
    if a isa Union{AbstractFloat, Integer} && ap == 1.0
        log_omz = zp < 0.5 ? log1p(-zt) : log(omzt)
        return _log1mexp_ad(bt * log_omz)
    end
    if b isa Union{AbstractFloat, Integer} && bp == 1.0
        log_z = omzp < 0.5 ? log1p(-omzt) : log(zt)
        return at * log_z
    end
    # Large-shape O(1) path via 4-arg SpecialFunctions.beta_inc + cancellation-free exact ∂/∂z
    # (and 4-point Richardson ∂/∂a, ∂/∂b when dual); only used when p0 > 1e-12 so deep left tails
    # retain full relative log precision via the continued fraction below.
    if min(ap, bp) > 400.0
        p0, q0 = SpecialFunctions.beta_inc(ap, bp, zp, omzp)
        if p0 > 1e-250 && isfinite(p0) && (p0 <= 0.5 || q0 > 1e-250)
            logp0 = p0 > 0.5 ? log1p(-q0) : log(p0)
            log_dz = _stirling_log_beta_pdf_f64(zp, omzp, ap, bp) - logp0
            df_dz = log_dz < -700.0 ? 0.0 : exp(log_dz)
            nested = _is_nested_dual(zt) || _is_nested_dual(at) || _is_nested_dual(bt)
            z_const = (z isa AbstractFloat || z isa Integer) && (omz isa AbstractFloat || omz isa Integer)
            a_const = (a isa AbstractFloat || a isa Integer)
            b_const = (b isa AbstractFloat || b isa Integer)
            if (z_const || isfinite(df_dz)) && !nested
                dz_term = z_const ? zero(T) : (convert(T, df_dz) * (zt - convert(T, zp)))
                if a_const && b_const
                    return convert(T, logp0) + dz_term
                end
                df_da = 0.0
                df_db = 0.0
                ok = true
                if !a_const
                    ha = max(1e-5, 1e-5 * sqrt(ap), 64.0 * eps(ap))
                    p1, q1 = SpecialFunctions.beta_inc(ap + ha, bp, zp, omzp)
                    m1, r1 = SpecialFunctions.beta_inc(ap - ha, bp, zp, omzp)
                    p2, q2 = SpecialFunctions.beta_inc(ap + 2.0 * ha, bp, zp, omzp)
                    m2, r2 = SpecialFunctions.beta_inc(ap - 2.0 * ha, bp, zp, omzp)
                    if p1 > 1e-250 && m1 > 1e-250 && p2 > 1e-250 && m2 > 1e-250
                        lp1 = p1 > 0.5 ? log1p(-q1) : log(p1)
                        lm1 = m1 > 0.5 ? log1p(-r1) : log(m1)
                        lp2 = p2 > 0.5 ? log1p(-q2) : log(p2)
                        lm2 = m2 > 0.5 ? log1p(-r2) : log(m2)
                        df_da = (8.0 * (lp1 - lm1) - (lp2 - lm2)) / (12.0 * ha)
                    else
                        ok = false
                    end
                end
                if ok && !b_const
                    hb = max(1e-5, 1e-5 * sqrt(bp), 64.0 * eps(bp))
                    p1, q1 = SpecialFunctions.beta_inc(ap, bp + hb, zp, omzp)
                    m1, r1 = SpecialFunctions.beta_inc(ap, bp - hb, zp, omzp)
                    p2, q2 = SpecialFunctions.beta_inc(ap, bp + 2.0 * hb, zp, omzp)
                    m2, r2 = SpecialFunctions.beta_inc(ap, bp - 2.0 * hb, zp, omzp)
                    if p1 > 1e-250 && m1 > 1e-250 && p2 > 1e-250 && m2 > 1e-250
                        lp1 = p1 > 0.5 ? log1p(-q1) : log(p1)
                        lm1 = m1 > 0.5 ? log1p(-r1) : log(m1)
                        lp2 = p2 > 0.5 ? log1p(-q2) : log(p2)
                        lm2 = m2 > 0.5 ? log1p(-r2) : log(m2)
                        df_db = (8.0 * (lp1 - lm1) - (lp2 - lm2)) / (12.0 * hb)
                    else
                        ok = false
                    end
                end
                if ok && isfinite(df_da) && isfinite(df_db)
                    da_term = a_const ? zero(T) : (convert(T, df_da) * (at - convert(T, ap)))
                    db_term = b_const ? zero(T) : (convert(T, df_db) * (bt - convert(T, bp)))
                    return convert(T, logp0) + dz_term + da_term + db_term
                end
            end
        end
    end
    if zp < (ap + 1.0) / (ap + bp + 2.0)
        return _log_incbeta_cf_ad(zt, omzt, at, bt)
    else
        return _log1mexp_ad(_log_incbeta_cf_ad(omzt, zt, bt, at))
    end
end

@inline function _logcdf_strict_ad(d::UnivariateDistribution, x::Real, tol::Float64 = 0.0)
    if _dist_partype(d) <: AbstractFloat && x isa AbstractFloat
        x_eff = tol > 0.0 ? _snap_discrete_x(d, Float64(x), tol) : Float64(x)
        return _safe_logcdf_strict(d, x_eff)
    end
    if d isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        T = promote_type(_dist_partype(d), typeof(float(x)))
        xp = Float64(_primal_f64(x))
        x_snap = tol > 0.0 ? _snap_discrete_x(d, xp, tol) : xp
        p_acc = zero(T)
        @inbounds for i in eachindex(xs)
            if Float64(_primal_f64(xs[i])) < x_snap
                p_acc += convert(T, ps[i])
            end
        end
        return _primal_f64(p_acc) > 0.0 ? log(p_acc) : convert(T, -Inf)
    end
    if !_is_atom_at_ad(d, x, tol)
        return _logcdf_inclusive_ad(d, x, tol)
    end
    lc = _logcdf_inclusive_ad(d, x, tol)
    lp = _logpdf_ad(d, x, tol)
    lcp, lpp = _primal_f64(lc), _primal_f64(lp)
    !isfinite(lcp) && return lc
    !isfinite(lpp) && return lc
    lpp >= lcp && return oftype(lc, -Inf)
    return lc + log(-expm1(lp - lc))
end

# R25-H13 (C-H9 / B-L3): Unified AD-safe log-probability of an interval with strict/inclusive lower bound
# and inclusive upper bound `hi`, using logccdf-space, logcdf-space, and bounded discrete log-PMF fallback.
@inline function _trunc_interval_logmass_ad(u::UnivariateDistribution, lo::Real, hi::Float64,
                                            include_lo::Bool, tol_lo::Float64, tol_hi::Float64)
    lo_p = Float64(_primal_f64(lo))
    if !isfinite(lo_p) && !isfinite(hi)
        return 0.0
    elseif !isfinite(hi)
        return include_lo ? _logsurv_ge_ad(u, lo, tol_lo) : _logccdf_ad(u, lo, tol_lo)
    elseif !isfinite(lo_p)
        return _logcdf_inclusive_ad(u, hi, tol_hi)
    else
        la = include_lo ? _logsurv_ge_ad(u, lo, tol_lo) : _logccdf_ad(u, lo, tol_lo)
        lb = _logccdf_ad(u, hi, tol_hi)
        T = promote_type(typeof(la), typeof(lb), typeof(float(lo)), Float64)
        lap, lbp = _primal_f64(la), _primal_f64(lb)
        if !isfinite(lap)
            return convert(T, la)
        elseif !isfinite(lbp)
            return convert(T, la)
        elseif lbp >= lap || lap > -1e-6
            lf_hi = _logcdf_inclusive_ad(u, hi, tol_hi)
            lf_lo = include_lo ? _logcdf_strict_ad(u, lo, tol_lo) : _logcdf_inclusive_ad(u, lo, tol_lo)
            Tf = promote_type(T, typeof(lf_hi), typeof(lf_lo))
            lf_hip, lf_lop = _primal_f64(lf_hi), _primal_f64(lf_lo)
            if isfinite(lf_hip)
                if !isfinite(lf_lop)
                    return convert(Tf, lf_hi)
                elseif lf_lop < lf_hip
                    return convert(Tf, lf_hi + log(-expm1(lf_lo - lf_hi)))
                end
            end
            if _is_integer_lattice_dist(u)
                d_lo = try Float64(Distributions.minimum(u)) catch; -Inf end
                d_hi = try Float64(Distributions.maximum(u)) catch; Inf end
                k_lo_raw = include_lo ? ceil(lo_p) : (floor(lo_p) + 1.0)
                k_lo_f = max(k_lo_raw, ceil(d_lo))
                k_hi_f = floor(min(hi, d_hi))
                if isfinite(k_lo_f) && isfinite(k_hi_f) && k_lo_f <= k_hi_f &&
                   (k_hi_f - k_lo_f) <= 10_000.0 &&
                   abs(k_lo_f) < Float64(typemax(Int) - 1024) && abs(k_hi_f) < Float64(typemax(Int) - 1024)
                    k_lo_i, k_hi_i = Int(k_lo_f), Int(k_hi_f)
                    lps = [_logpdf_ad(u, Float64(k), 0.0) for k in k_lo_i:k_hi_i]
                    Td = promote_type(Tf, eltype(lps))
                    m_p = -Inf
                    for lp in lps
                        v = _primal_f64(lp)
                        v > m_p && (m_p = v)
                    end
                    if isfinite(m_p)
                        z_sum = zero(Td)
                        for lp in lps
                            isfinite(_primal_f64(lp)) && (z_sum += exp(convert(Td, lp) - m_p))
                        end
                        if _primal_f64(z_sum) > 0.0
                            return convert(Td, m_p + log(z_sum))
                        end
                    end
                end
            end
            if lbp >= lap
                return convert(Tf, -Inf)
            end
        end
        return convert(T, la) + log(-expm1(convert(T, lb) - convert(T, la)))
    end
end

@inline function _trunc_logZ_ad(u::UnivariateDistribution, lo::Float64, hi::Float64, tol_lo::Float64, tol_hi::Float64)
    return _trunc_interval_logmass_ad(u, lo, hi, true, tol_lo, tol_hi)
end

@inline function _logpdf_ad(d::UnivariateDistribution, x::Real, tol::Float64 = 0.0)
    xp = Float64(_primal_f64(x))
    if d isa Exponential
        θ = Distributions.scale(d)
        T = promote_type(typeof(θ), typeof(float(x)))
        xp < 0.0 && return convert(T, -Inf)
        θT = convert(T, θ)
        xT = convert(T, x)
        z = _safe_div_ad(xT, θT)
        zp = _primal_f64(z)
        log_θ = _safe_log_ad(θT)
        if _dual_has_inf(log_θ) || _dual_has_inf(z)
            θp = _primal_f64(θT)
            lpp = -log(θp) - zp
            if xp == 0.0
                return _scale_partials_safe(lpp, xT + θT, -1.0 / θp)
            elseif isinf(zp)
                return _combine_ratio_partials_2(lpp, xT, -1.0, xp, θT, 1.0, θp, log(xp) - log(θp))
            end
            return _combine_ratio_partials_2(lpp, xT, -zp, xp, θT, zp - 1.0, θp)
        end
        return -log_θ - z
    elseif d isa Weibull
        k = Distributions.shape(d)
        λ = Distributions.scale(d)
        T = promote_type(typeof(k), typeof(λ), typeof(float(x)))
        if xp < 0.0
            return convert(T, -Inf)
        elseif xp == 0.0
            kp = _primal_f64(k)
            return kp == 1.0 ? -_safe_log_ad(convert(T, λ)) : (kp < 1.0 ? convert(T, Inf) : convert(T, -Inf))
        end
        kT = convert(T, k)
        λT = convert(T, λ)
        xT = convert(T, x)
        log_λ = _safe_log_ad(λT)
        log_z = _log_ratio_near(xT, λT)
        u = kT * log_z
        up = _primal_f64(u)
        if up > 709.782712893384
            return _scale_partials_safe(-Inf, u, -Inf)
        end
        if _dual_has_inf(log_λ) || _dual_has_inf(log_z)
            kp = _primal_f64(kT)
            λp = _primal_f64(λT)
            lrp = log(xp) - log(λp)
            ez = exp(up)
            lpp = log(kp) - log(λp) + (kp - 1.0) * lrp - ez
            dα = 1.0 / kp - lrp * expm1(up)
            if kp == 1.0
                return _combine_ratio_partials_2(lpp, xT, -1.0, λp, λT, expm1(up), λp) +
                       _scale_partials_safe(0.0, kT, dα)
            end
            ax_w = kp - 1.0 - kp * ez
            aλ_w = kp * expm1(up)
            return _combine_ratio_partials_2(lpp, xT, ax_w, xp, λT, aλ_w, λp) + _scale_partials_safe(0.0, kT, dα)
        end
        zk = exp(up) == 0.0 ? zero(T) : exp(u)
        return _safe_log_ad(kT) - log_λ + (kT - one(T)) * log_z - zk
    elseif d isa Gamma || d isa Erlang
        k = Distributions.shape(d)
        θ = Distributions.scale(d)
        T = promote_type(typeof(k), typeof(θ), typeof(float(x)))
        kp = _primal_f64(k)
        if xp < 0.0
            return convert(T, -Inf)
        elseif xp == 0.0
            return kp == 1.0 ? -_safe_log_ad(convert(T, θ)) : (kp < 1.0 ? convert(T, Inf) : convert(T, -Inf))
        end
        kT = convert(T, k)
        θT = convert(T, θ)
        xT = convert(T, x)
        z = _safe_div_ad(xT, θT)
        zp = _primal_f64(z)
        if isinf(zp) && zp > 0.0
            return convert(T, -Inf)
        end
        log_θ = _safe_log_ad(θT)
        log_x = _safe_log_ad(xT)
        if (_dual_has_inf(log_θ) || _dual_has_inf(log_x) || _dual_has_inf(z)) && zp > 0.0
            θp = _primal_f64(θT)
            lpp = (kp > 100.0 ? _stirling_log_poisson_pdf_f64(kp, zp) :
                   ((kp - 1.0) * log(zp) - zp - SpecialFunctions.loggamma(kp))) - log(θp)
            dk = log(zp) - SpecialFunctions.digamma(kp)
            return _combine_ratio_partials_2(lpp, xT, kp - 1.0 - zp, xp, θT, zp - kp, θp) + _scale_partials_safe(0.0, kT, dk)
        elseif kp > 100.0 && zp > 0.0 && isfinite(zp)
            return _stirling_log_poisson_pdf_ad(kT, z) - log_θ
        elseif zp == 0.0 && (_dual_has_inf(log_θ) || _dual_has_inf(log_x))
            θp = _primal_f64(θT)
            lrp = log(xp) - log(θp)
            lpp = (kp - 1.0) * lrp - log(θp) - SpecialFunctions.loggamma(kp)
            dk = lrp - SpecialFunctions.digamma(kp)
            ax_g = kp == 1.0 ? 0.0 : (kp - 1.0)
            res = _combine_ratio_partials_2(lpp, xT, ax_g, xp, θT, -kp, θp)
            if kp == 1.0 && !(xT isa AbstractFloat)
                res += _scale_partials_safe(0.0, xT, -1.0 / θp)
            end
            return res + _scale_partials_safe(0.0, kT, dk)
        end
        return (kT - one(T)) * (log_x - log_θ) - z - log_θ - SpecialFunctions.loggamma(kT)
    elseif d isa LogNormal
        μ = d.μ
        σ = d.σ
        T = promote_type(typeof(μ), typeof(σ), typeof(float(x)))
        if _primal_f64(σ) == 0.0
            v = exp(T(μ))
            vp = Float64(_primal_f64(v))
            if !isfinite(vp)
                return (isinf(vp) && isinf(xp) && sign(vp) == sign(xp)) ? zero(T) : T(-Inf)
            end
            t_use = tol > 0.0 ? tol : 8.0 * eps(max(abs(vp), abs(xp), 0.0))
            return abs(vp - xp) <= t_use ? zero(T) : T(-Inf)
        end
        xp <= 0.0 && return convert(T, -Inf)
        xT = convert(T, x)
        μT = convert(T, μ)
        σT = convert(T, σ)
        lx = _safe_log_ad(xT)
        z = _safe_div_ad(lx - μT, σT)
        zp_ln = _primal_f64(z)
        if abs(zp_ln) > 1e153
            return _scale_partials_safe(-Inf, z, -copysign(Inf, zp_ln))
        elseif (_dual_has_inf(lx) || _dual_has_inf(z)) && !_is_nested_dual(xT) && !_is_nested_dual(μT) && !_is_nested_dual(σT)
            σp = _primal_f64(σT)
            lpp = -log(xp) - log(σp) - 0.5 * log(2π) - 0.5 * zp_ln * zp_ln
            return _lognormal_logpdf_partials(lpp, 0.0, false, xT, xp, μT, σT, σp, zp_ln)
        end
        z2 = z * z
        return -lx - _safe_log_ad(σT) - convert(T, 0.5 * log(2π)) - convert(T, 0.5) * z2
    elseif d isa Dirac
        v = d.value
        T = promote_type(typeof(v), typeof(float(x)))
        vp = _primal_f64(v)
        if !isfinite(vp)
            return (isinf(vp) && isinf(xp) && sign(vp) == sign(xp)) ? zero(T) : T(-Inf)
        end
        return abs(vp - xp) <= tol ? zero(T) : T(-Inf)
    elseif d isa Distributions.Censored
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        tol_lo = tol
        tol_hi = tol
        if isfinite(lo) && isfinite(hi) && lo >= hi
            return abs(xp - lo) <= tol_lo ? 0.0 : -Inf
        end
        x_eff = if isfinite(lo) && abs(xp - lo) <= tol_lo
            lo
        elseif isfinite(hi) && abs(xp - hi) <= tol_hi
            hi
        elseif d.uncensored isa DiscreteUnivariateDistribution || _dist_has_atoms(d.uncensored)
            _snap_discrete_x(d.uncensored, xp, tol)
        else
            xp
        end
        if isfinite(lo) && x_eff == lo
            return _logcdf_inclusive_ad(d.uncensored, lo, tol_lo)
        elseif isfinite(hi) && x_eff == hi
            return _logsurv_ge_ad(d.uncensored, hi, tol_hi)
        elseif x_eff < lo || x_eff > hi
            return -Inf
        else
            return _logpdf_ad(d.uncensored, (x isa AbstractFloat ? x_eff : x), tol)
        end
    elseif d isa Distributions.Truncated
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        tol_lo = tol
        tol_hi = tol
        if xp < lo - tol_lo || xp > hi + tol_hi
            return -Inf
        end
        x_eff = if isfinite(lo) && abs(xp - lo) <= tol_lo
            lo
        elseif isfinite(hi) && abs(xp - hi) <= tol_hi
            hi
        else
            xp
        end
        logZ = _trunc_logZ_ad(d.untruncated, lo, hi, tol_lo, tol_hi)
        isfinite(_primal_f64(logZ)) || return oftype(logZ, -Inf)
        lp = _logpdf_ad(d.untruncated, (x isa AbstractFloat ? x_eff : x), tol)
        return lp - logZ
    elseif d isa Distributions.LocationScale
        μ = d.μ
        σ = d.σ
        T = promote_type(typeof(μ), typeof(σ), typeof(float(x)), _dist_partype(d.ρ))
        μp = Float64(_primal_f64(μ))
        σp = Float64(_primal_f64(σ))
        if σp == 0.0
            t_use = tol > 0.0 ? tol : 8.0 * eps(max(abs(μp), abs(xp), 0.0))
            return abs(μp - xp) <= t_use ? zero(T) : convert(T, -Inf)
        end
        z_raw = (xp - μp) / σp
        z = if tol == 0.0 && _dist_has_atoms(d.ρ)
            z_snap = _affine_inv_snap(xp, μp, σp, d.ρ, 0.0)
            if z_snap != z_raw && (μp + σp * z_snap == xp)
                (x isa AbstractFloat && μ isa AbstractFloat && σ isa AbstractFloat) ? z_snap :
                    (convert(T, z_snap) + ((convert(T, x) - convert(T, μ)) / convert(T, σ) - convert(T, z_raw)))
            else
                (convert(T, x) - convert(T, μ)) / convert(T, σ)
            end
        else
            (convert(T, x) - convert(T, μ)) / convert(T, σ)
        end
        tol_z = tol > 0.0 ? tol / abs(σp) : 0.0
        lp = _logpdf_ad(d.ρ, z, tol_z)
        if _is_atom_at_ad(d.ρ, z, tol_z)
            return convert(T, lp)
        else
            return convert(T, lp) - log(abs(convert(T, σ)))
        end
    elseif d isa Distributions.MixtureModel
        cs = Distributions.components(d)
        ps = Distributions.probs(d)
        has_atom = any(i -> _primal_f64(ps[i]) > 0.0 && _is_atom_at_ad(cs[i], x, tol), eachindex(cs))
        lps = Any[]
        ws = Any[]
        T = Float64
        for i in eachindex(cs)
            _is_exact_zero_weight(ps[i]) && continue
            if has_atom && !_is_atom_at_ad(cs[i], x, tol)
                continue
            end
            lpi = _logpdf_ad(cs[i], x, tol)
            T = promote_type(T, typeof(float(ps[i])), typeof(float(lpi)))
            push!(ws, ps[i])
            push!(lps, lpi)
        end
        isempty(ws) && return T(-Inf)
        return _logsumexp_weighted(ws, lps, T)
    elseif d isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        T = promote_type(float(eltype(ps)), typeof(float(x)), Float64)
        p_acc = zero(T)
        @inbounds for i in eachindex(xs)
            vp = Float64(_primal_f64(xs[i]))
            matched = if !isfinite(vp)
                isinf(vp) && isinf(xp) && sign(vp) == sign(xp)
            else
                t_use = tol > 0.0 ? tol : 8.0 * eps(max(abs(vp), abs(xp), 0.0))
                abs(vp - xp) <= t_use
            end
            matched && (p_acc += convert(T, ps[i]))
        end
        return _primal_f64(p_acc) > 0.0 ? log(p_acc) : convert(T, -Inf)
    elseif d isa DiscreteUnivariateDistribution
        xs = _snap_discrete_x(d, xp, tol)
        return Distributions.logpdf(d, xs)
    else
        return Distributions.logpdf(d, x)
    end
end

@inline function _logccdf_ad(d::UnivariateDistribution, x::Real, tol::Float64 = 0.0)
    xp = Float64(_primal_f64(x))
    if d isa Dirac
        v = d.value
        T = promote_type(typeof(v), typeof(float(x)))
        vp = _primal_f64(v)
        if isinf(vp)
            return (vp > 0.0 && xp < Inf) ? zero(T) : T(-Inf)
        elseif isnan(vp)
            return T(-Inf)
        end
        if tol > 0.0
            return xp < vp - tol ? zero(T) : T(-Inf)
        end
        return xp < vp ? zero(T) : T(-Inf)
    elseif d isa Exponential
        θ = Distributions.scale(d)
        T = promote_type(typeof(θ), typeof(float(x)))
        xp <= 0.0 && return zero(T)
        isinf(xp) && return convert(T, -Inf)
        return -_safe_div_ad(convert(T, x), convert(T, θ))
    elseif d isa Weibull
        k = Distributions.shape(d)
        λ = Distributions.scale(d)
        T = promote_type(typeof(k), typeof(λ), typeof(float(x)))
        xp <= 0.0 && return zero(T)
        isinf(xp) && return convert(T, -Inf)
        kT = convert(T, k)
        λT = convert(T, λ)
        xT = convert(T, x)
        if k isa Union{AbstractFloat, Integer} && _primal_f64(k) == 1.0
            return -_safe_div_ad(xT, λT)
        end
        log_z = _log_ratio_near(xT, λT)
        u = kT * log_z
        up = _primal_f64(u)
        if up > 709.782712893384
            return _scale_partials_safe(-Inf, u, -Inf)
        end
        ez = exp(up)
        if ez == 0.0
            if !_is_nested_dual(kT) && !_is_nested_dual(λT) && !_is_nested_dual(xT)
                kp = _primal_f64(kT)
                λp = _primal_f64(λT)
                lrp = log(xp) - log(λp)
                res = _combine_ratio_partials_2(0.0, xT, -1.0, xp, λT, 1.0, λp, log(kp) + up)
                if !(kT isa AbstractFloat) && lrp != 0.0
                    res += _scale_partials_log_safe(0.0, lrp > 0.0 ? -kT : kT, up + log(abs(lrp)))
                end
                return res
            end
            return zero(T)
        end
        if _dual_has_inf(log_z)
            kp = _primal_f64(kT)
            λp = _primal_f64(λT)
            lrp = log(xp) - log(λp)
            dk = -ez * lrp
            return _combine_ratio_partials_2(-ez, xT, -1.0, xp, λT, 1.0, λp, log(kp) + up) + _scale_partials_safe(0.0, kT, dk)
        end
        return -exp(u)
    elseif d isa Gamma || d isa Erlang
        k = Distributions.shape(d)
        θ = Distributions.scale(d)
        T = promote_type(typeof(k), typeof(θ), typeof(float(x)))
        xp <= 0.0 && return zero(T)
        isinf(xp) && return convert(T, -Inf)
        if (k isa Float64 || k isa Int) && θ isa Float64 && x isa AbstractFloat
            return _safe_logccdf(d, xp)
        end
        kT = convert(T, k)
        θT = convert(T, θ)
        xT = convert(T, x)
        z = _safe_div_ad(xT, θT)
        zp = _primal_f64(z)
        if isinf(zp) && zp > 0.0
            return convert(T, -Inf)
        end
        kp = _primal_f64(kT)
        θp = _primal_f64(θT)
        log_x = _safe_log_ad(xT)
        log_θ = _safe_log_ad(θT)
        if (_dual_has_inf(z) || _dual_has_inf(log_x) || _dual_has_inf(log_θ)) &&
           !_is_nested_dual(kT) && !_is_nested_dual(θT) && !_is_nested_dual(xT)
            logq0 = zp == 0.0 ? begin
                lp_p = kp * (log(xp) - log(θp)) - SpecialFunctions.loggamma(kp + 1.0)
                lp_p < -745.1332191019412 ? 0.0 : (lp_p > -0.6931471805599453 ? log(-expm1(lp_p)) : log1p(-exp(lp_p)))
            end : _safe_logccdf(Gamma(kp, 1.0), zp)
            log_mult_g = if kp == 1.0 && zp > 0.0
                log(zp)
            elseif zp > 1e8 * max(1.0, kp)
                log(zp) - log1p(((kp - 1.0) / zp) * (1.0 + (kp - 2.0) / zp))
            elseif zp > max(50.0, 15.0 * abs(kp))
                inv_z_p = 1.0 / zp
                R_p = 1.0
                t_p = 1.0
                for m_i in 1:18
                    nxt_p = t_p * (kp - Float64(m_i)) * inv_z_p
                    m_i > 1 && abs(nxt_p) > abs(t_p) && break
                    t_p = nxt_p
                    R_p += t_p
                    abs(t_p) <= 1e-16 * abs(R_p) && break
                end
                log(zp) - log(R_p)
            else
                log_pdf_z = (zp > 0.0 && kp > 100.0) ? (_stirling_log_poisson_pdf_f64(kp, zp) + log(zp)) :
                            (kp * (log(xp) - log(θp)) - zp - SpecialFunctions.loggamma(kp))
                log_pdf_z - logq0
            end
            res = _combine_ratio_partials_2(logq0, xT, -1.0, xp, θT, 1.0, θp, log_mult_g)
            if !(kT isa AbstractFloat) && zp > 0.0
                res += _gamma_logq_ad(kT, convert(T, zp)) - convert(T, logq0)
            elseif !(kT isa AbstractFloat) && zp == 0.0
                lp_p = kp * (log(xp) - log(θp)) - SpecialFunctions.loggamma(kp + 1.0)
                fac_k = -((log(xp) - log(θp)) - SpecialFunctions.digamma(kp + 1.0))
                if fac_k != 0.0 && isfinite(logq0)
                    res += _scale_partials_log_safe(0.0, fac_k > 0.0 ? kT : -kT, lp_p + log(abs(fac_k)) - logq0)
                end
            end
            return res
        elseif zp == 0.0
            log_P = kT * (log_x - log_θ) - SpecialFunctions.loggamma(kT + one(T))
            lp_p = _primal_f64(log_P)
            lp_p < -1490.0 && return zero(T)
            if lp_p < -650.0
                s3 = exp(lp_p / 3.0)
                return convert(T, -(((exp(log_P - convert(T, lp_p)) * s3) * s3) * s3))
            end
            return _log1mexp_ad(log_P)
        end
        return _gamma_logq_ad(kT, z)
    elseif d isa LogNormal
        μ = d.μ
        σ = d.σ
        T = promote_type(typeof(μ), typeof(σ), typeof(float(x)))
        if _primal_f64(σ) == 0.0
            vp = exp(Float64(_primal_f64(μ)))
            if isinf(vp)
                return (vp > 0.0 && xp < Inf) ? zero(T) : T(-Inf)
            elseif isnan(vp)
                return T(-Inf)
            end
            return tol > 0.0 ? (xp < vp - tol ? zero(T) : T(-Inf)) : (xp < vp ? zero(T) : T(-Inf))
        end
        xp <= 0.0 && return zero(T)
        isinf(xp) && return T(-Inf)
        if μ isa Float64 && σ isa Float64 && x isa AbstractFloat
            return Distributions.logccdf(d, xp)
        end
        xT_ln = convert(T, x)
        μT_ln = convert(T, μ)
        σT_ln = convert(T, σ)
        z = _safe_div_ad(_safe_log_ad(xT_ln) - μT_ln, σT_ln * convert(T, sqrt(2.0)))
        zp_ln = _primal_f64(z)
        if zp_ln < -7.0 && (_dual_has_inf(z) || zp_ln < -27.0)
            if !_is_nested_dual(xT_ln) && !_is_nested_dual(μT_ln) && !_is_nested_dual(σT_ln)
                σp_ln = _primal_f64(σT_ln)
                w_p = sqrt(2.0) * zp_ln
                return _lognormal_tail_partials(0.0, -zp_ln * zp_ln - 0.5 * log(2π), true,
                                                xT_ln, xp, μT_ln, σT_ln, σp_ln, w_p)
            elseif zp_ln < -27.29
                return zero(T)
            end
        end
        if zp_ln > 1e153
            return _scale_partials_safe(-Inf, z, -Inf)
        elseif zp_ln > 1e9
            return -z * z - _safe_log_ad(convert(T, 2.0 * sqrt(π)) * z)
        elseif zp_ln > 20.0
            if _dual_has_inf(z)
                inv2z2_p = inv(2.0 * zp_ln * zp_ln)
                s_p = 1.0; ds_p = 0.0; term_p = 1.0
                for m in 1:8
                    term_p *= -(2 * m - 1) * inv2z2_p
                    s_p += term_p
                    ds_p += (-2.0 * m / zp_ln) * term_p
                end
                v0 = -zp_ln * zp_ln - log(2.0 * sqrt(π) * zp_ln) + log(s_p)
                slope_z = -2.0 * zp_ln - 1.0 / zp_ln + ds_p / s_p
                return _scale_partials_safe(v0, z, slope_z)
            end
            # Asymptotic expansion of log(0.5 * erfc(z)) for z > 20: accurate to < 1e-17
            # in both value and ForwardDiff derivatives, with zero Float64 underflow!
            inv2z2 = inv(convert(T, 2.0) * z * z)
            s = one(T)
            term = one(T)
            for m in 1:8
                term *= -convert(T, 2 * m - 1) * inv2z2
                s += term
            end
            return -z * z - _safe_log_ad(convert(T, 2.0 * sqrt(π)) * z) + log(s)
        elseif zp_ln > 0.0
            try
                return SpecialFunctions.logerfc(z) - convert(T, log(2.0))
            catch e
                e isa MethodError || rethrow()
            end
        end
        return log(convert(T, 0.5) * SpecialFunctions.erfc(z))
    elseif d isa Distributions.Censored
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        tol_lo = tol
        tol_hi = tol
        if isfinite(lo) && isfinite(hi) && lo >= hi
            return xp < lo - tol_lo ? 0.0 : -Inf
        end
        x_eff = if isfinite(lo) && abs(xp - lo) <= tol_lo
            lo
        elseif isfinite(hi) && abs(xp - hi) <= tol_hi
            hi
        else
            xp
        end
        x_eff < lo && return 0.0
        x_eff >= hi && return -Inf
        return _logccdf_ad(d.uncensored, (x isa AbstractFloat ? x_eff : x), tol)
    elseif d isa Distributions.Truncated
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        tol_lo = tol
        tol_hi = tol
        xp < lo - tol_lo && return 0.0
        xp >= hi - tol_hi && return -Inf
        x_eff = (isfinite(lo) && abs(xp - lo) <= tol_lo) ? lo : xp
        logZ = _trunc_logZ_ad(d.untruncated, lo, hi, tol_lo, tol_hi)
        isfinite(_primal_f64(logZ)) || return oftype(logZ, -Inf)
        lnum = _trunc_interval_logmass_ad(d.untruncated, (x isa AbstractFloat ? x_eff : x), hi, false, tol, tol_hi)
        return lnum - logZ
    elseif d isa Distributions.LocationScale
        μ = d.μ
        σ = d.σ
        T = promote_type(typeof(μ), typeof(σ), typeof(float(x)), _dist_partype(d.ρ))
        μp = Float64(_primal_f64(μ))
        σp = Float64(_primal_f64(σ))
        if σp == 0.0
            return xp < μp - tol ? zero(T) : convert(T, -Inf)
        elseif σp > 0.0
            z = _affine_discrete_eval_z(d.ρ, x, μ, σ, xp, μp, σp, tol, :gt, T)
            tol_z = tol > 0.0 ? tol / σp : 0.0
            return convert(T, _logccdf_ad(d.ρ, z, tol_z))
        else
            z = _affine_discrete_eval_z(d.ρ, x, μ, σ, xp, μp, σp, tol, :gt, T)
            tol_z = tol > 0.0 ? tol / abs(σp) : 0.0
            return convert(T, _logcdf_strict_ad(d.ρ, z, tol_z))
        end
    elseif d isa Distributions.MixtureModel
        cs = Distributions.components(d)
        ps = Distributions.probs(d)
        lcs = Any[]
        ws = Any[]
        T = Float64
        for i in eachindex(cs)
            _is_exact_zero_weight(ps[i]) && continue
            lci = _logccdf_ad(cs[i], x, tol)
            T = promote_type(T, typeof(float(ps[i])), typeof(float(lci)))
            push!(ws, ps[i])
            push!(lcs, lci)
        end
        isempty(ws) && return T(-Inf)
        return _logsumexp_weighted(ws, lcs, T)
    elseif d isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        T = promote_type(float(eltype(ps)), typeof(float(x)), Float64)
        x_snap = _snap_discrete_x(d, xp, tol)
        p_acc = zero(T)
        @inbounds for i in eachindex(xs)
            if Float64(_primal_f64(xs[i])) > x_snap
                p_acc += convert(T, ps[i])
            end
        end
        return _primal_f64(p_acc) > 0.0 ? log(p_acc) : convert(T, -Inf)
    elseif d isa Poisson
        λ = Distributions.rate(d)
        T = promote_type(typeof(float(λ)), typeof(float(x)))
        xs = _snap_discrete_x(d, xp, tol)
        xs < 0.0 && return zero(T)
        if _dist_partype(d) <: AbstractFloat && x isa AbstractFloat
            return _safe_logccdf(d, xs)
        end
        kf = floor(xs)
        isinf(kf) && return T(-Inf)
        λt = T(λ)
        λp = _primal_f64(λt)
        λp <= 0.0 && return T(-Inf)
        a_f = kf + 1.0
        if λp >= a_f
            return _log1mexp_ad(_gamma_logq_ad(a_f, λt))
        end
        # Large-shape O(1) path via SpecialFunctions.gamma_inc(a_f, λp) + cancellation-free exact ∂/∂λ
        if a_f > 400.0
            p0, q0 = SpecialFunctions.gamma_inc(a_f, λp, 0)
            if p0 > 1e-250 && isfinite(p0) && (p0 <= 0.5 || q0 > 1e-250)
                logp0 = p0 > 0.5 ? log1p(-q0) : log(p0)
                log_dλ = _stirling_log_poisson_pdf_f64(a_f, λp) - logp0
                df_dλ = log_dλ < -700.0 ? 0.0 : exp(log_dλ)
                dλ = λt - T(λp)
                if !_is_nested_dual(λt)
                    return T(logp0) + T(df_dλ) * dλ
                else
                    d2_λλ = df_dλ * ((a_f - 1.0) / λp - 1.0 - df_dλ)
                    return T(logp0) + T(df_dλ) * dλ + T(0.5 * d2_λλ) * dλ * dλ
                end
            end
        end
        # Convergent positive-term series for lower incomplete gamma P(k+1, λ) when λ < k+1;
        # clamp in Float64 before Int conversion to prevent InexactError for huge k.
        a_t = T(a_f)
        max_m = a_f > 2.5e8 ? 200_000 : min(200_000, max(2000, ceil(Int, 12.0 * sqrt(a_f)) + 500))
        s = one(T)
        term = one(T)
        converged = false
        for m in 1:max_m
            term *= λt / (a_t + T(m))
            s += term
            if _dual_abs_le(term, 1e-16 * abs(_primal_f64(s)))
                converged = true
                break
            end
        end
        converged || error("_logccdf_ad(Poisson) series did not converge for k=$kf, λ=$λp within $max_m iterations.")
        return -λt + a_t * log(λt) - SpecialFunctions.loggamma(a_t + one(T)) + log(s)
    elseif d isa Geometric
        p = Distributions.succprob(d)
        T = promote_type(typeof(float(p)), typeof(float(x)))
        xs = _snap_discrete_x(d, xp, tol)
        xs < 0.0 && return zero(T)
        kf = floor(xs)
        isinf(kf) && return T(-Inf)
        return T(kf + 1.0) * log1p(-T(p))
    elseif d isa Binomial
        n = Distributions.ntrials(d)
        p = Distributions.succprob(d)
        T = promote_type(typeof(float(p)), typeof(float(x)))
        xs = _snap_discrete_x(d, xp, tol)
        xs < 0.0 && return zero(T)
        xs >= Float64(n) && return T(-Inf)
        if _dist_partype(d) <: AbstractFloat && x isa AbstractFloat
            return _safe_logccdf(d, xs)
        end
        kf = floor(xs)
        pt = T(p)
        return _log_incbeta_ad(pt, one(T) - pt, kf + 1.0, Float64(n) - kf)
    elseif d isa NegativeBinomial
        r, p = Distributions.params(d)
        T = promote_type(typeof(float(r)), typeof(float(p)), typeof(float(x)))
        xs = _snap_discrete_x(d, xp, tol)
        xs < 0.0 && return zero(T)
        if _dist_partype(d) <: AbstractFloat && x isa AbstractFloat
            return _safe_logccdf(d, xs)
        end
        kf = floor(xs)
        isinf(kf) && return T(-Inf)
        rt = r isa Union{AbstractFloat, Integer} ? Float64(r) : T(r)
        pt = T(p)
        return _log_incbeta_ad(one(T) - pt, pt, kf + 1.0, rt)
    elseif d isa DiscreteUnivariateDistribution
        xs = _snap_discrete_x(d, xp, tol)
        return (_dist_partype(d) <: AbstractFloat && x isa AbstractFloat) ? _safe_logccdf(d, xs) : Distributions.logccdf(d, x isa AbstractFloat ? xs : x)
    else
        return (_dist_partype(d) <: AbstractFloat && x isa AbstractFloat) ? _safe_logccdf(d, xp) : Distributions.logccdf(d, x)
    end
end

# Inclusive log-survival `log P(D >= x)` for lower-priority competing clocks under first-index tie-breaking
@inline function _logsurv_ge_ad(d::UnivariateDistribution, x::Real, tol::Float64 = 0.0)
    xp = Float64(_primal_f64(x))
    if d isa Dirac
        v = d.value
        T = promote_type(typeof(v), typeof(float(x)))
        vp = _primal_f64(v)
        if isinf(vp)
            return vp > 0.0 ? zero(T) : T(-Inf)
        elseif isnan(vp)
            return T(-Inf)
        end
        return xp <= vp + tol ? zero(T) : T(-Inf)
    elseif d isa LogNormal && _primal_f64(d.σ) == 0.0
        μ = d.μ
        σ = d.σ
        T = promote_type(typeof(μ), typeof(σ), typeof(float(x)))
        vp = exp(Float64(_primal_f64(μ)))
        if isinf(vp)
            return vp > 0.0 ? zero(T) : T(-Inf)
        elseif isnan(vp)
            return T(-Inf)
        end
        return xp <= vp + tol ? zero(T) : T(-Inf)
    elseif d isa Distributions.Censored
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        tol_lo = tol
        tol_hi = tol
        if isfinite(lo) && isfinite(hi) && lo >= hi
            return xp <= lo + tol_lo ? 0.0 : -Inf
        end
        x_eff = if isfinite(lo) && abs(xp - lo) <= tol_lo
            lo
        elseif isfinite(hi) && abs(xp - hi) <= tol_hi
            hi
        else
            xp
        end
        x_eff <= lo && return 0.0
        x_eff > hi && return -Inf
        return _logsurv_ge_ad(d.uncensored, (x isa AbstractFloat ? x_eff : x), tol)
    elseif d isa Distributions.Truncated
        lo = _bound_lo(d.lower)
        hi = _bound_hi(d.upper)
        tol_lo = tol
        tol_hi = tol
        xp <= lo + tol_lo && return 0.0
        xp > hi + tol_hi && return -Inf
        x_eff = (isfinite(hi) && abs(xp - hi) <= tol_hi) ? hi : xp
        logZ = _trunc_logZ_ad(d.untruncated, lo, hi, tol_lo, tol_hi)
        isfinite(_primal_f64(logZ)) || return oftype(logZ, -Inf)
        lnum = _trunc_interval_logmass_ad(d.untruncated, (x isa AbstractFloat ? x_eff : x), hi, true, tol, tol_hi)
        return lnum - logZ
    elseif d isa Distributions.LocationScale
        μ = d.μ
        σ = d.σ
        T = promote_type(typeof(μ), typeof(σ), typeof(float(x)), _dist_partype(d.ρ))
        μp = Float64(_primal_f64(μ))
        σp = Float64(_primal_f64(σ))
        if σp == 0.0
            return xp <= μp + tol ? zero(T) : convert(T, -Inf)
        elseif σp > 0.0
            z = _affine_discrete_eval_z(d.ρ, x, μ, σ, xp, μp, σp, tol, :ge, T)
            tol_z = tol > 0.0 ? tol / σp : 0.0
            return convert(T, _logsurv_ge_ad(d.ρ, z, tol_z))
        else
            z = _affine_discrete_eval_z(d.ρ, x, μ, σ, xp, μp, σp, tol, :ge, T)
            tol_z = tol > 0.0 ? tol / abs(σp) : 0.0
            return convert(T, _logcdf_inclusive_ad(d.ρ, z, tol_z))
        end
    elseif d isa Distributions.MixtureModel
        cs = Distributions.components(d)
        ps = Distributions.probs(d)
        lcs = Any[]
        ws = Any[]
        T = Float64
        for i in eachindex(cs)
            _is_exact_zero_weight(ps[i]) && continue
            lci = _logsurv_ge_ad(cs[i], x, tol)
            T = promote_type(T, typeof(float(ps[i])), typeof(float(lci)))
            push!(ws, ps[i])
            push!(lcs, lci)
        end
        isempty(ws) && return T(-Inf)
        return _logsumexp_weighted(ws, lcs, T)
    elseif d isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        T = promote_type(float(eltype(ps)), typeof(float(x)), Float64)
        x_snap = _snap_discrete_x(d, xp, tol)
        p_acc = zero(T)
        @inbounds for i in eachindex(xs)
            if Float64(_primal_f64(xs[i])) >= x_snap
                p_acc += convert(T, ps[i])
            end
        end
        return _primal_f64(p_acc) > 0.0 ? log(p_acc) : convert(T, -Inf)
    elseif d isa DiscreteUnivariateDistribution
        lc = _logccdf_ad(d, x, tol)
        lp = _logpdf_ad(d, x, tol)
        T = promote_type(typeof(lc), typeof(lp), Float64)
        lcp, lpp = _primal_f64(lc), _primal_f64(lp)
        if isfinite(lcp) && isfinite(lpp)
            if lcp >= lpp
                return convert(T, lc) + log1p(exp(convert(T, lp) - convert(T, lc)))
            else
                return convert(T, lp) + log1p(exp(convert(T, lc) - convert(T, lp)))
            end
        elseif isfinite(lcp)
            return convert(T, lc)
        else
            return convert(T, lp)
        end
    else
        return _logccdf_ad(d, x, tol)
    end
end

@inline _is_exact_zero_weight(w)::Bool = (w isa Union{AbstractFloat, Integer}) && _primal_f64(w) == 0.0

function _logsumexp_weighted(ws::AbstractVector, lcs::AbstractVector, ::Type{T}) where {T <: Real}
    # Linear-in-w log-sum-exp so ForwardDiff Dual weights with primal 0 (p = 0 or 1) differentiate cleanly!
    # Select shift `m` strictly from entries with positive primal weight so a zero-primal Dual cannot
    # underflow all positive-weight terms to zero.
    m = -Inf
    has_pos = false
    @inbounds for j in eachindex(ws)
        _is_exact_zero_weight(ws[j]) && continue
        lcp = _primal_f64(lcs[j])
        if isfinite(lcp) && _primal_f64(ws[j]) > 0.0
            if !has_pos || lcp > m
                m = lcp
                has_pos = true
            end
        end
    end
    has_pos || return convert(T, -Inf)
    acc = zero(T)
    @inbounds for j in eachindex(ws)
        _is_exact_zero_weight(ws[j]) && continue
        lcp = _primal_f64(lcs[j])
        if isfinite(lcp) && (_primal_f64(ws[j]) > 0.0 || !(ws[j] isa Union{AbstractFloat, Integer}))
            wj = convert(T, ws[j])
            diff_l = convert(T, lcs[j]) - convert(T, m)
            if _primal_f64(wj) == 0.0 && (lcp - m) > 709.782712893384
                acc += _scale_partials_safe(0.0, wj, Inf)
            else
                acc += wj * exp(diff_l)
            end
        end
    end
    _primal_f64(acc) > 0.0 || return convert(T, -Inf)
    return convert(T, m) + log(acc)
end

function _resolve_generic_params(adapted::AdaptedSystem, base_pdict::Dict{Any, Float64}, pmap)
    if pmap === nothing
        p_vec = Float64[base_pdict[p] for p in adapted.parameters]
        p_sym = Dict{Symbol, Float64}(nm => base_pdict[p] for (p, nm) in zip(adapted.parameters, adapted.parameter_names))
        return (p_vec, p_sym, Float64)
    end
    # Allow Symbol/symbolic Pair collections, Dicts, or NamedTuples with generic Real values (incl. ForwardDiff.Dual)
    raw = Dict{Symbol, Any}()
    if pmap isa NamedTuple
        for (k, v) in pairs(pmap)
            raw[k] = v
        end
    elseif pmap isa Pair
        k, v = pmap
        raw[k isa Symbol ? k : Symbol(string(k))] = v
    else
        for (k, v) in pmap
            ks = k isa Symbol ? k : Symbol(string(k))
            raw[ks] = v
        end
    end
    known_params = Set{Symbol}(adapted.parameter_names)
    for ks in keys(raw)
        (ks in known_params) ||
            throw(ArgumentError("Unknown parameter `:$ks` in `loglikelihood_sellke_path` (available: $(adapted.parameter_names))."))
    end
    T = Float64
    for v in values(raw)
        v isa Real || throw(ArgumentError("Parameter values in `loglikelihood_sellke_path` must be Real; got $(typeof(v))."))
        T = promote_type(T, typeof(v))
    end
    p_vec = Vector{T}(undef, length(adapted.parameters))
    p_sym = Dict{Symbol, T}()
    for (i, (p, nm)) in enumerate(zip(adapted.parameters, adapted.parameter_names))
        val = haskey(raw, nm) ? T(raw[nm]) : T(base_pdict[p])
        p_vec[i] = val
        p_sym[nm] = val
    end
    return (p_vec, p_sym, T)
end

function _build_auto_spec_indices(adapted::AdaptedSystem)
    all_rx_tags = Set{Symbol}()
    for rx in adapted.reactions
        tr = _extract_rx_sellke_tag(rx.misc)
        tr !== nothing && push!(all_rx_tags, tr)
    end
    passage_by_tag = Dict{Symbol, PassageSpec}()
    passage_by_pair = Dict{Tuple{Symbol, Union{Symbol, Nothing}}, PassageSpec}()
    branch_by_src = Dict{Symbol, BranchSpec}()
    meta = adapted.system_metadata
    if meta !== nothing
        for (_, v) in meta.reaction_specs
            if v isa PassageSpec
                passage_by_tag[v.rx_tag] = v
                if v.source !== :_ && !(v.rx_tag in all_rx_tags)
                    passage_by_pair[(v.source, v.dest)] = v
                end
            elseif v isa BranchSpec
                branch_by_src[v.source] = v
            end
        end
    end
    bound_rx_tags = Set{Symbol}()
    for k_t in keys(passage_by_tag)
        k_t in all_rx_tags && push!(bound_rx_tags, k_t)
    end
    for b_v in values(branch_by_src)
        for b_t in b_v.rx_tags
            b_t in all_rx_tags && push!(bound_rx_tags, b_t)
        end
    end
    return (all_rx_tags = all_rx_tags, bound_rx_tags = bound_rx_tags,
            passage_by_tag = passage_by_tag,
            passage_by_pair = passage_by_pair, branch_by_src = branch_by_src)
end

function _eval_auto_spec_generic(adapted::AdaptedSystem, sc::StructuralClassification,
                                 u_idx::Int,
                                 p_sym::Dict{Symbol, T}, p_vec::Vector{T},
                                 rgf!, has_params::Bool,
                                 u_unit::Vector{T}, r_buf::Vector{T},
                                 t_enter::Float64,
                                 meta_idx = _build_auto_spec_indices(adapted),
                                 out_rxs_arg::Union{Nothing, Vector{Int}} = nothing) where {T <: Real}
    u_sym = adapted.species_names[u_idx]
    out_rxs = out_rxs_arg === nothing ?
        Int[r for r in eachindex(adapted.reactions) if sc.reaction_sources[r] == u_idx] :
        out_rxs_arg
    isempty(out_rxs) && return (
        policy = :absorbing, rx_idxs = Int[], dists = Any[],
        branch_rx_idxs = Int[], branch_probs = T[], branch_dists = Any[],
        ext_rx_idxs = Int[], ext_dists = Any[]
    )

    # Evaluate unit-occupancy Markov rates via precompiled RGF (preserves Dual type T!)
    fill!(u_unit, zero(T))
    u_unit[u_idx] = one(T)
    if has_params
        rgf!(r_buf, u_unit, p_vec, t_enter)
    else
        rgf!(r_buf, u_unit, t_enter)
    end

    invalid_spec() = (
        policy = :invalid, rx_idxs = Int[], dists = Any[],
        branch_rx_idxs = Int[], branch_probs = T[], branch_dists = Any[],
        ext_rx_idxs = Int[], ext_dists = Any[]
    )

    all_rx_tags = meta_idx.all_rx_tags
    bound_rx_tags = meta_idx.bound_rx_tags
    passage_by_tag = meta_idx.passage_by_tag
    passage_by_pair = meta_idx.passage_by_pair
    bspec = get(meta_idx.branch_by_src, u_sym, nothing)

    function _dist_for_rx_checked(r_idx::Int)
        rx = adapted.reactions[r_idx]
        tag = _extract_rx_sellke_tag(rx.misc)
        d_idx = sc.reaction_dests[r_idx]
        d_sym = d_idx === nothing ? nothing : adapted.species_names[d_idx]
        pspec = tag !== nothing ? get(passage_by_tag, tag, nothing) : nothing
        if pspec === nothing
            pspec = get(passage_by_pair, (u_sym, d_sym), nothing)
        end
        if pspec !== nothing
            return (true, _eval_dist_at(pspec.dist_fn, p_sym, t_enter, pspec.time_dependent))
        end
        rv = r_buf[r_idx]
        if !isfinite(_primal_f64(rv)) || _primal_f64(rv) < 0.0
            return (false, nothing)
        end
        return (true, _ExpRateExit(rv))
    end

    if bspec !== nothing
        # Exact one-to-one branch matching identical to `_compile_autonomous_exits_impl`
        branch_rxs = Int[]
        branch_bi = Int[]
        matched_rxs = Set{Int}()
        for (bi, btag) in enumerate(bspec.rx_tags)
            r_match = nothing
            for r_idx in out_rxs
                r_idx in matched_rxs && continue
                if _extract_rx_sellke_tag(adapted.reactions[r_idx].misc) === btag
                    r_match = r_idx
                    break
                end
            end
            if r_match === nothing && !(btag in all_rx_tags)
                bdest = bspec.dests[bi]
                for r_idx in out_rxs
                    r_idx in matched_rxs && continue
                    rtag_c = _extract_rx_sellke_tag(adapted.reactions[r_idx].misc)
                    (rtag_c !== nothing && rtag_c in bound_rx_tags) && continue
                    d_idx = sc.reaction_dests[r_idx]
                    d_sym = d_idx === nothing ? nothing : adapted.species_names[d_idx]
                    if d_sym === bdest
                        r_match = r_idx
                        break
                    end
                end
            end
            if r_match !== nothing
                push!(matched_rxs, r_match)
                push!(branch_rxs, r_match)
                push!(branch_bi, bi)
            end
        end
        ext_rxs = Int[r_idx for r_idx in out_rxs if !(r_idx in matched_rxs)]
        b_w = T[]
        b_d = Any[]
        for bi in branch_bi
            wf = bspec.weight_fns[bi]
            wv = wf isa Number ? T(wf) : T(wf(p_sym))
            (!isfinite(_primal_f64(wv)) || _primal_f64(wv) < 0.0) && return invalid_spec()
            push!(b_w, wv)
            push!(b_d, _eval_dist(bspec.dist_fns[bi], p_sym))
        end
        ext_d = Any[]
        for r_idx in ext_rxs
            ok_d, d_val = _dist_for_rx_checked(r_idx)
            ok_d || return invalid_spec()
            push!(ext_d, d_val)
        end
        max_bw = maximum(_primal_f64.(b_w); init = 0.0)
        if max_bw <= 0.0
            if isempty(ext_rxs)
                return (policy = :absorbing, rx_idxs = Int[], dists = Any[],
                        branch_rx_idxs = Int[], branch_probs = T[], branch_dists = Any[],
                        ext_rx_idxs = Int[], ext_dists = Any[])
            else
                return (policy = :competing, rx_idxs = ext_rxs, dists = ext_d,
                        branch_rx_idxs = Int[], branch_probs = T[], branch_dists = Any[],
                        ext_rx_idxs = Int[], ext_dists = Any[])
            end
        end
        b_w_s = (max_bw > 1e150 || max_bw < 1e-150) ? (b_w ./ T(max_bw)) : b_w
        w_sum = sum(b_w_s; init = zero(T))
        b_probs = b_w_s ./ w_sum
        pol = isempty(ext_rxs) ? :branching : :composite
        return (policy = pol, rx_idxs = Int[], dists = Any[],
                branch_rx_idxs = branch_rxs, branch_probs = b_probs, branch_dists = b_d,
                ext_rx_idxs = ext_rxs, ext_dists = ext_d)
    end

    # Check [misc = (dwell = ...)] shared-sojourn branching tier on ALL structurally outgoing reactions
    mspec = nothing
    for r_idx in out_rxs
        ms = _extract_misc_dwell_spec(adapted.reactions[r_idx].misc)
        if ms !== nothing
            mspec = ms
            break
        end
    end
    if mspec !== nothing
        m_rates = Vector{T}(undef, length(out_rxs))
        for (i, r_idx) in enumerate(out_rxs)
            rv = r_buf[r_idx]
            (!isfinite(_primal_f64(rv)) || _primal_f64(rv) < 0.0) && return invalid_spec()
            m_rates[i] = rv
        end
        tot_r = sum(m_rates; init = zero(T))
        if _primal_f64(tot_r) <= 0.0
            return (policy = :absorbing, rx_idxs = Int[], dists = Union{Nothing, UnivariateDistribution}[],
                    branch_rx_idxs = Int[], branch_probs = T[], branch_dists = Union{Nothing, UnivariateDistribution}[],
                    ext_rx_idxs = Int[], ext_dists = Union{Nothing, UnivariateDistribution}[])
        end
        b_probs = m_rates ./ tot_r
        mean_d = inv(tot_r)
        shared_d = if mspec.dwell === :gamma
            Gamma(mspec.shape, mean_d / mspec.shape)
        elseif mspec.dwell === :weibull
            Weibull(mspec.shape, mean_d / SpecialFunctions.gamma(1.0 + 1.0 / mspec.shape))
        elseif mspec.dwell === :lognormal
            lognormal_mean_cv(mean_d, mspec.cv)
        elseif mspec.dwell === :fixed
            Dirac(mean_d)
        else
            Exponential(mean_d)
        end
        b_d = Any[shared_d for _ in out_rxs]
        return (policy = :branching, rx_idxs = Int[], dists = Any[],
                branch_rx_idxs = out_rxs, branch_probs = b_probs, branch_dists = b_d,
                ext_rx_idxs = Int[], ext_dists = Any[])
    end

    # General :markov / :competing over ALL structurally outgoing reactions
    dists = Any[]
    for r_idx in out_rxs
        ok_d, d_val = _dist_for_rx_checked(r_idx)
        ok_d || return invalid_spec()
        push!(dists, d_val)
    end
    return (policy = :competing, rx_idxs = out_rxs, dists = dists,
            branch_rx_idxs = Int[], branch_probs = T[], branch_dists = Any[],
            ext_rx_idxs = Int[], ext_dists = Any[])
end

@inline function _gspec_has_atom_at(gspec, x::Float64, tol::Float64)::Bool
    pol = gspec.policy
    if pol === :competing
        return any(d -> d !== nothing && _is_atom_at_ad(d, x, tol), gspec.dists)
    elseif pol === :branching
        return any(d -> d !== nothing && _is_atom_at_ad(d, x, tol), gspec.branch_dists)
    elseif pol === :composite
        return any(d -> d !== nothing && _is_atom_at_ad(d, x, tol), gspec.ext_dists) ||
               any(d -> d !== nothing && _is_atom_at_ad(d, x, tol), gspec.branch_dists)
    end
    return false
end

@inline function _is_memoryless_exit_dist(d)::Bool
    if d isa _ExpRateExit || d isa Exponential
        return true
    elseif d isa Weibull
        k = Distributions.shape(d)
        return (k isa AbstractFloat || k isa Integer) && Float64(k) == 1.0
    end
    return false
end

function _score_autonomous_exit(gspec, rx_idx::Int, τ::Float64, init_age::Float64, ::Type{T};
                                τ_tol::Float64 = 0.0, conditioned::Bool = false,
                                Δτ_obs::Float64 = NaN) where {T <: Real}
    cond = conditioned || (init_age > 0.0)
    if cond && (τ < init_age - τ_tol || (init_age == 0.0 && τ <= 0.0) ||
                (τ <= init_age && _gspec_has_atom_at(gspec, init_age, τ_tol)))
        return T(-Inf)
    end
    pol = gspec.policy
    if pol === :invalid
        return T(-Inf)
    elseif pol === :competing
        m = findfirst(==(rx_idx), gspec.rx_idxs)
        m === nothing && return T(-Inf)
        # R25-M22: For pre-aged memoryless competing clocks, score directly with observed residual Δτ_obs
        # to avoid catastrophic cancellation `(t0 + Δτ) - (t0 - init_age) ≈ init_age` at huge founder ages.
        if cond && init_age > 0.0 && isfinite(Δτ_obs) && Δτ_obs >= 0.0 &&
           all(_is_memoryless_exit_dist, gspec.dists)
            ll_m = T(_logpdf_ad(gspec.dists[m], Δτ_obs, 0.0))
            for j in eachindex(gspec.dists)
                j == m && continue
                ll_m += T(_logccdf_ad(gspec.dists[j], Δτ_obs, 0.0))
            end
            return ll_m
        end
        if cond
            lc_init = zero(T)
            for j in eachindex(gspec.dists)
                lc_j = T(_logccdf_ad(gspec.dists[j], init_age))
                isfinite(_primal_f64(lc_j)) || return T(-Inf)
                lc_init += lc_j
            end
        else
            lc_init = zero(T)
        end
        ll = T(_logpdf_ad(gspec.dists[m], τ, τ_tol))
        for j in eachindex(gspec.dists)
            if j < m
                # Higher-priority competitor must survive strictly past τ
                ll += T(_logccdf_ad(gspec.dists[j], τ, τ_tol))
            elseif j > m
                # Lower-priority competitor only needs inclusive survival (>= τ) under first-index tie-breaking
                ll += T(_logsurv_ge_ad(gspec.dists[j], τ, τ_tol))
            end
        end
        return ll - lc_init
    elseif pol === :branching
        k = findfirst(==(rx_idx), gspec.branch_rx_idxs)
        k === nothing && return T(-Inf)
        _primal_f64(gspec.branch_probs[k]) > 0.0 || return convert(T, -Inf)
        lc_init = zero(T)
        if cond
            lcs_a = T[_is_exact_zero_weight(gspec.branch_probs[j]) ? convert(T, -Inf) : convert(T, _logccdf_ad(gspec.branch_dists[j], init_age)) for j in eachindex(gspec.branch_dists)]
            lc_init = _logsumexp_weighted(gspec.branch_probs, lcs_a, T)
            isfinite(_primal_f64(lc_init)) || return convert(T, -Inf)
        end
        ll = log(gspec.branch_probs[k]) + convert(T, _logpdf_ad(gspec.branch_dists[k], τ, τ_tol))
        return ll - lc_init
    elseif pol === :composite
        lc_init = zero(T)
        if cond
            for e in eachindex(gspec.ext_dists)
                lc_e = convert(T, _logccdf_ad(gspec.ext_dists[e], init_age))
                isfinite(_primal_f64(lc_e)) || return convert(T, -Inf)
                lc_init += lc_e
            end
            lcs_a = T[_is_exact_zero_weight(gspec.branch_probs[j]) ? convert(T, -Inf) : convert(T, _logccdf_ad(gspec.branch_dists[j], init_age)) for j in eachindex(gspec.branch_dists)]
            lc_b = _logsumexp_weighted(gspec.branch_probs, lcs_a, T)
            isfinite(_primal_f64(lc_b)) || return convert(T, -Inf)
            lc_init += lc_b
        end
        k_int = findfirst(==(rx_idx), gspec.branch_rx_idxs)
        ll = zero(T)
        if k_int !== nothing
            _primal_f64(gspec.branch_probs[k_int]) > 0.0 || return T(-Inf)
            ll += log(gspec.branch_probs[k_int]) + T(_logpdf_ad(gspec.branch_dists[k_int], τ, τ_tol))
            # Internal @branch has higher priority than all external clocks -> inclusive survival (>= τ)
            for e in eachindex(gspec.ext_dists)
                ll += T(_logsurv_ge_ad(gspec.ext_dists[e], τ, τ_tol))
            end
        else
            e_hit = findfirst(==(rx_idx), gspec.ext_rx_idxs)
            e_hit === nothing && return T(-Inf)
            ll += T(_logpdf_ad(gspec.ext_dists[e_hit], τ, τ_tol))
            for e in eachindex(gspec.ext_dists)
                if e < e_hit
                    ll += T(_logccdf_ad(gspec.ext_dists[e], τ, τ_tol))
                elseif e > e_hit
                    ll += T(_logsurv_ge_ad(gspec.ext_dists[e], τ, τ_tol))
                end
            end
            # Internal @branch has higher priority than external clocks -> strict survival (> τ)
            lcs_t = T[_is_exact_zero_weight(gspec.branch_probs[j]) ? convert(T, -Inf) : convert(T, _logccdf_ad(gspec.branch_dists[j], τ, τ_tol)) for j in eachindex(gspec.branch_dists)]
            ll += _logsumexp_weighted(gspec.branch_probs, lcs_t, T)
        end
        return ll - lc_init
    else
        return T(-Inf)
    end
end

# Inclusive log-probability `log P(D == Inf)` for occupants surviving an infinite horizon (tspan[2] == Inf)
@inline function _logsurv_at_inf_ad(d, ::Type{T}) where {T <: Real}
    if d === nothing
        return zero(T)
    elseif d isa _ExpRateExit
        return _primal_f64(d.rate) > 0.0 ? T(-Inf) : zero(T)
    elseif d isa LogNormal && _primal_f64(d.σ) == 0.0
        vp = exp(Float64(_primal_f64(d.μ)))
        return (isinf(vp) && vp > 0.0) ? zero(T) : T(-Inf)
    elseif d isa Dirac
        vp = _primal_f64(d.value)
        return (isinf(vp) && vp > 0.0) ? zero(T) : T(-Inf)
    elseif d isa Exponential
        return isinf(_primal_f64(Distributions.scale(d))) ? zero(T) : T(-Inf)
    elseif d isa Weibull || d isa Gamma || d isa Erlang
        return isinf(_primal_f64(Distributions.scale(d))) ? zero(T) : T(-Inf)
    elseif d isa Distributions.DiscreteNonParametric
        xs = Distributions.support(d)
        ps = Distributions.probs(d)
        p_inf = zero(T)
        has_inf = false
        @inbounds for i in eachindex(xs)
            if isinf(_primal_f64(xs[i])) && _primal_f64(xs[i]) > 0.0
                p_inf += T(ps[i])
                has_inf = true
            end
        end
        return (has_inf && _primal_f64(p_inf) > 0.0) ? log(p_inf) : T(-Inf)
    elseif d isa Distributions.MixtureModel
        cs = Distributions.components(d)
        ps = Distributions.probs(d)
        lcs = T[_is_exact_zero_weight(ps[i]) ? convert(T, -Inf) : _logsurv_at_inf_ad(cs[i], T) for i in eachindex(cs)]
        return _logsumexp_weighted(ps, lcs, T)
    elseif d isa Distributions.LocationScale
        μp = _primal_f64(d.μ)
        (isinf(μp) && μp > 0.0) && return zero(T)
        σp = _primal_f64(d.σ)
        σp > 0.0 && return _logsurv_at_inf_ad(d.ρ, T)
        return T(-Inf)
    else
        p_inf = _prob_at_inf(d)
        return p_inf > 0.0 ? T(log(p_inf)) : T(-Inf)
    end
end

# Exact IEEE-754 censoring cutoff: largest Float64 `x_cut` such that `t_ent + x_cut <= t_end`.
# Guarantees `t_ent + D > t_end  <==>  D > x_cut` for every Float64 dwell `D` (exact match to simulator).
@inline function _censor_cutoff(t_ent::Float64, t_end::Float64, τ_c::Float64,
                                init_age::Float64 = 0.0, t0_founder::Float64 = NaN)::Float64
    (isfinite(t_ent) && isfinite(t_end) && isfinite(τ_c)) || return τ_c
    use_founder = (init_age > 0.0 && isfinite(t0_founder))
    @inline _fires_at(x::Float64)::Bool = use_founder ? (t0_founder + (x - init_age) <= t_end) : (t_ent + x <= t_end)
    δ = max(4.0 * eps(max(abs(t_ent), abs(t_end), abs(τ_c), abs(init_age), 0.0)), floatmin(Float64))
    lo = τ_c
    while !_fires_at(lo)
        lo -= δ
        δ *= 2.0
        isfinite(lo) || return -Inf
    end
    hi = τ_c + δ
    while isfinite(hi) && _fires_at(hi)
        lo = hi
        δ *= 2.0
        hi = lo + δ
    end
    for _ in 1:64
        mid = _safe_midpoint(lo, hi)
        (mid == lo || mid == hi) && break
        if _fires_at(mid)
            lo = mid
        else
            hi = mid
        end
    end
    return lo
end

function _score_autonomous_censored(gspec, τ_c::Float64, init_age::Float64, ::Type{T};
                                    conditioned::Bool = false,
                                    t_ent::Float64 = NaN,
                                    t_end::Float64 = NaN,
                                    t0_founder::Float64 = NaN,
                                    is_maxiters::Bool = false) where {T <: Real}
    cond = conditioned || (init_age > 0.0)
    pol = gspec.policy
    # Normal horizon termination drains all events with `t_ent + D <= t_end` (or `t0 + (D - init_age) <= t_end`
    # for pre-aged founders), so a right-censored occupant strictly survived `D > _censor_cutoff(...)`.
    # Use inclusive survival only under `MaxIters` (where an event at `t_end` may remain unpopped).
    x_eval = is_maxiters ? τ_c : _censor_cutoff(t_ent, t_end, τ_c, init_age, t0_founder)
    if pol === :invalid
        return T(-Inf)
    elseif pol === :competing
        if cond && init_age > 0.0 && isfinite(t0_founder) && isfinite(t_end) && !isinf(τ_c) &&
           all(_is_memoryless_exit_dist, gspec.dists)
            Δτ_c = max(0.0, t_end - t0_founder)
            ll_m = zero(T)
            for j in eachindex(gspec.dists)
                ll_m += T(_logccdf_ad(gspec.dists[j], Δτ_c, 0.0))
            end
            return ll_m
        end
        lc_init = zero(T)
        if cond
            for j in eachindex(gspec.dists)
                lc_j = T(_logccdf_ad(gspec.dists[j], init_age))
                isfinite(_primal_f64(lc_j)) || return T(-Inf)
                lc_init += lc_j
            end
        end
        ll = zero(T)
        for j in eachindex(gspec.dists)
            dj = gspec.dists[j]
            ll += isinf(τ_c) ? _logsurv_at_inf_ad(dj, T) :
                  (is_maxiters ? T(_logsurv_ge_ad(dj, x_eval, 0.0)) : T(_logccdf_ad(dj, x_eval, 0.0)))
        end
        return ll - lc_init
    elseif pol === :branching
        lc_init = zero(T)
        if cond
            lcs_a = T[_is_exact_zero_weight(gspec.branch_probs[j]) ? convert(T, -Inf) : convert(T, _logccdf_ad(gspec.branch_dists[j], init_age)) for j in eachindex(gspec.branch_dists)]
            lc_init = _logsumexp_weighted(gspec.branch_probs, lcs_a, T)
            isfinite(_primal_f64(lc_init)) || return convert(T, -Inf)
        end
        lcs_c = T[_is_exact_zero_weight(gspec.branch_probs[j]) ? convert(T, -Inf) : (isinf(τ_c) ? _logsurv_at_inf_ad(gspec.branch_dists[j], T) : (is_maxiters ? convert(T, _logsurv_ge_ad(gspec.branch_dists[j], x_eval, 0.0)) : convert(T, _logccdf_ad(gspec.branch_dists[j], x_eval, 0.0)))) for j in eachindex(gspec.branch_dists)]
        ll = _logsumexp_weighted(gspec.branch_probs, lcs_c, T)
        return ll - lc_init
    elseif pol === :composite
        lc_init = zero(T)
        if cond
            for e in eachindex(gspec.ext_dists)
                lc_e = convert(T, _logccdf_ad(gspec.ext_dists[e], init_age))
                isfinite(_primal_f64(lc_e)) || return convert(T, -Inf)
                lc_init += lc_e
            end
            lcs_a = T[_is_exact_zero_weight(gspec.branch_probs[j]) ? convert(T, -Inf) : convert(T, _logccdf_ad(gspec.branch_dists[j], init_age)) for j in eachindex(gspec.branch_dists)]
            lc_b = _logsumexp_weighted(gspec.branch_probs, lcs_a, T)
            isfinite(_primal_f64(lc_b)) || return convert(T, -Inf)
            lc_init += lc_b
        end
        ll = zero(T)
        for e in eachindex(gspec.ext_dists)
            de = gspec.ext_dists[e]
            ll += isinf(τ_c) ? _logsurv_at_inf_ad(de, T) :
                  (is_maxiters ? convert(T, _logsurv_ge_ad(de, x_eval, 0.0)) : convert(T, _logccdf_ad(de, x_eval, 0.0)))
        end
        lcs_c = T[_is_exact_zero_weight(gspec.branch_probs[j]) ? convert(T, -Inf) : (isinf(τ_c) ? _logsurv_at_inf_ad(gspec.branch_dists[j], T) : (is_maxiters ? convert(T, _logsurv_ge_ad(gspec.branch_dists[j], x_eval, 0.0)) : convert(T, _logccdf_ad(gspec.branch_dists[j], x_eval, 0.0)))) for j in eachindex(gspec.branch_dists)]
        ll += _logsumexp_weighted(gspec.branch_probs, lcs_c, T)
        return ll - lc_init
    else
        return zero(T)
    end
end

"""
    loglikelihood_sellke_path(sol::SellkeSolution, pmap = nothing) -> Real

Exact continuous-time individual-labelled path log-likelihood for both Markovian and
non-exponential Sellke trajectories (`CompetingRisks`, `BranchingSojourn` / `@branch`,
`:composite`, enabling-time-dependent `~ Dist(t)`, and arbitrary ADR-006 initial ages),
inspired by `CompetingClocks.jl`'s `PathLikelihood`.

Requires `sol` to have been simulated with `SellkeIndividual()` or `SellkeHybrid()` and
`save_events = true`. Supports generic `Real` parameter types in `pmap` (including
`ForwardDiff.Dual` numbers) for exact pathwise score gradients `∇_θ ℓ(θ)`.

Note: Because autonomous exits are scored per labelled individual sojourn `(t_enter, t_exit)`,
on a pure Markov model `loglikelihood_jump_path(sol) - loglikelihood_sellke_path(sol)`
equals the parameter-independent combinatorial constant `∑ log u_src(t_k^-)` over autonomous
exits, so all log-likelihood ratios and gradients `∇_θ ℓ(θ)` match identically.
"""
function loglikelihood_sellke_path(sol::SellkeSolution, pmap = nothing)
    _validate_wellmixed_continuous_solution(sol, "loglikelihood_sellke_path")
    if sol.retcode === SciMLBase.ReturnCode.Failure
        throw(ArgumentError("`loglikelihood_sellke_path` cannot evaluate a failed simulation (retcode = $(sol.retcode))."))
    end
    if !(sol.alg isa SellkeIndividual || sol.alg isa SellkeHybrid)
        throw(ArgumentError("`loglikelihood_sellke_path` requires a trajectory simulated with `SellkeIndividual()` or `SellkeHybrid()` and `save_events = true`."))
    end
    sol.events === nothing &&
        throw(ArgumentError("`loglikelihood_sellke_path` requires `save_events = true`."))
    ledger = sol.events
    if length(ledger.enter_times) != length(ledger.times)
        throw(ArgumentError("`loglikelihood_sellke_path` requires individual sojourn metadata (`enter_times`) recorded by `SellkeIndividual()` or `SellkeHybrid()`."))
    end

    sc = sol.report.structural
    adapted = sc.adapted
    if !adapted.is_autonomous || any(rx -> rx.time_dependent, adapted.reactions)
        throw(ArgumentError("`loglikelihood_sellke_path` currently requires autonomous driven hazards (time-dependent autonomous `~ Dist(t)` dwells are supported)."))
    end
    if !isempty(_compile_driven_thresholds(sol.report))
        throw(ArgumentError("`loglikelihood_sellke_path` assumes standard Exp(1) driven Sellke thresholds and does not yet support custom `[threshold = Dist]` distributions."))
    end
    sus_dists, inf_dists = _get_cached_het_dists(sol.report)
    if any(!isnothing, sus_dists) || any(!isnothing, inf_dists)
        throw(ArgumentError("`loglikelihood_sellke_path` requires homogeneous susceptibility and infectivity."))
    end
    if sol.alg isa SellkeHybrid && (sol.alg.continuous_flow !== nothing || !isempty(sol.alg.interventions))
        throw(ArgumentError("`loglikelihood_sellke_path` does not yet support `ContinuousFlow` or `ScheduledIntervention` paths."))
    end

    p_vec, p_sym, T = _resolve_generic_params(adapted, sol.report.param_values, pmap)
    rgf!, has_params = _get_param_propensity_rgf(adapted)

    n_sp = length(adapted.species)
    n_rx = length(adapted.reactions)
    rates = Vector{T}(undef, n_rx)
    u_T = Vector{T}(undef, n_sp)
    u_unit = Vector{T}(undef, n_sp)
    r_unit = Vector{T}(undef, n_rx)

    # Identify autonomous vs non-autonomous (driven + entry) reactions
    # Retrieve or build cached parameter-independent structural likelihood metadata (zero Symbolic work on repeat calls!)
    eg_mode = sol.prob.exit_grouping
    ll_struct = begin
        c = sol.report.cache
        cached = Base.@lock c.lock get(c.sellke_ll_struct, eg_mode, nothing)
        if cached !== nothing
            cached
        else
            auto_set = Set(sc.autonomous)
            is_auto_rx_c = falses(n_rx)
            for r in 1:n_rx
                src = sc.reaction_sources[r]
                if src !== nothing && (src in auto_set)
                    is_auto_rx_c[r] = true
                end
            end
            non_auto_rxs_c = [r for r in 1:n_rx if !is_auto_rx_c[r]]
            meta_idx_c = _build_auto_spec_indices(adapted)
            auto_out_rxs_c = Vector{Vector{Int}}(undef, n_sp)
            for si in 1:n_sp
                auto_out_rxs_c[si] = Int[]
            end
            for r in 1:n_rx
                src = sc.reaction_sources[r]
                if src !== nothing && (src in auto_set)
                    push!(auto_out_rxs_c[src], r)
                end
            end
            auto_has_td_c = falses(n_sp)
            for u_idx in sc.autonomous
                u_sym = adapted.species_names[u_idx]
                for r_idx in auto_out_rxs_c[u_idx]
                    tag = _extract_rx_sellke_tag(adapted.reactions[r_idx].misc)
                    d_idx = sc.reaction_dests[r_idx]
                    d_sym = d_idx === nothing ? nothing : adapted.species_names[d_idx]
                    pspec = tag !== nothing ? get(meta_idx_c.passage_by_tag, tag, nothing) : nothing
                    if pspec === nothing
                        pspec = get(meta_idx_c.passage_by_pair, (u_sym, d_sym), nothing)
                    end
                    if pspec !== nothing && pspec.time_dependent
                        auto_has_td_c[u_idx] = true
                        break
                    end
                end
            end
            built = (is_auto_rx = is_auto_rx_c, non_auto_rxs = non_auto_rxs_c,
                     meta_idx = meta_idx_c,
                     auto_has_td = auto_has_td_c, auto_out_rxs = auto_out_rxs_c)
            Base.@lock c.lock begin
                c.sellke_ll_struct[eg_mode] = built
            end
            built
        end
    end
    is_auto_rx = ll_struct.is_auto_rx
    non_auto_rxs = ll_struct.non_auto_rxs
    meta_idx = ll_struct.meta_idx
    auto_has_td = ll_struct.auto_has_td
    auto_out_rxs = ll_struct.auto_out_rxs

    generic_auto_specs = Vector{Any}(undef, n_sp)
    fill!(generic_auto_specs, nothing)
    for u_idx in sc.autonomous
        if !auto_has_td[u_idx]
            generic_auto_specs[u_idx] = _eval_auto_spec_generic(
                adapted, sc, u_idx, p_sym, p_vec, rgf!, has_params, u_unit, r_unit, 0.0, meta_idx,
                auto_out_rxs[u_idx]
            )
        end
    end

    ll = zero(T)
    ev_t = ledger.times
    ev_r = ledger.reaction_ids
    ev_eid = ledger.entity_ids
    ev_enter = ledger.enter_times
    ev_age = ledger.initial_ages

    # Track explicit InitialHistory zero-age founders (which condition on strict D > 0.0!)
    t0_prob = Float64(sol.prob.tspan[1])
    rem_zero_init_founders = zeros(Int, n_sp)
    if sol.prob.initial_condition isa InitialHistory
        ic_h = sol.prob.initial_condition
        for sp_i in 1:n_sp
            ages_sp = get(ic_h.ages, adapted.species_names[sp_i], nothing)
            if ages_sp !== nothing
                rem_zero_init_founders[sp_i] = count(a -> Float64(a) == 0.0, ages_sp)
            end
        end
    end

    u_cur = copy(sol.prob.u0)
    t_cur = sol.prob.tspan[1]
    t_end = sol.retcode == SciMLBase.ReturnCode.MaxIters ?
            (isempty(ev_t) ? t_cur : ev_t[end]) :
            (isfinite(sol.prob.tspan[2]) ? sol.prob.tspan[2] : sol.t[end])
    arrived_in_sp_at_t0 = Set{Tuple{Int, UInt64}}()

    for k in eachindex(ev_t)
        tk = ev_t[k]
        rk = ev_r[k]
        dt = tk - t_cur
        # Evaluate non-autonomous (driven + entry) propensities in type T
        if !isempty(non_auto_rxs) && (dt > 0.0 || !is_auto_rx[rk])
            @inbounds for j in 1:n_sp
                u_T[j] = T(u_cur[j])
            end
            if has_params
                rgf!(rates, u_T, p_vec, t_cur)
            else
                rgf!(rates, u_T, t_cur)
            end
            if dt > 0.0
                @inbounds for r in non_auto_rxs
                    _diag_rx_enabled(adapted.reactions[r], u_cur) || continue
                    rv = rates[r]
                    rp = _primal_f64(rv)
                    if !isfinite(rp) || rp < -1e-12
                        return T(-Inf)
                    elseif rp >= 0.0
                        # Multiply per-reaction by dt before subtracting to avoid aggregate rate-sum overflow
                        ll -= rv * dt
                    end
                end
            end
        end

        if !is_auto_rx[rk]
            ark = _diag_rx_enabled(adapted.reactions[rk], u_cur) ? rates[rk] : zero(T)
            arp = _primal_f64(ark)
            (isfinite(arp) && arp > 0.0) || return T(-Inf)
            ll += log(ark)
        else
            src = sc.reaction_sources[rk]
            t_ent = ev_enter[k]   # true birth/entry time (`t0 - init_age` for pre-existing founders)
            init_a = ev_age[k]
            τ = tk - t_ent
            τ_tol = 8.0 * eps(max(abs(tk), abs(t_ent), abs(τ), 0.0))
            is_zero_ih_founder = (init_a == 0.0 && rem_zero_init_founders[src] > 0 &&
                                  (ev_eid[k] >> 48) == 0 && t_ent == t0_prob &&
                                  !((src, ev_eid[k]) in arrived_in_sp_at_t0))
            if is_zero_ih_founder
                rem_zero_init_founders[src] -= 1
            end
            gspec = if auto_has_td[src]
                _eval_auto_spec_generic(adapted, sc, src, p_sym, p_vec, rgf!, has_params,
                                        u_unit, r_unit, t_ent, meta_idx, auto_out_rxs[src])
            else
                generic_auto_specs[src]
            end
            Δτ_obs = init_a > 0.0 ? max(0.0, tk - t0_prob) : NaN
            ll += _score_autonomous_exit(gspec, rk, τ, init_a, T; τ_tol = τ_tol,
                                         conditioned = is_zero_ih_founder, Δτ_obs = Δτ_obs)
        end

        if tk == t0_prob
            for (si, dn) in adapted.reactions[rk].net
                dn > 0 && push!(arrived_in_sp_at_t0, (si, ev_eid[k]))
            end
        end
        for (si, dn) in adapted.reactions[rk].net
            u_cur[si] += dn
        end
        t_cur = tk
    end

    # Final survival of non-autonomous channels on [t_cur, t_end]
    is_inf_success = (sol.retcode === SciMLBase.ReturnCode.Success && isinf(sol.prob.tspan[2]))
    if isfinite(t_end) && t_end > t_cur && !isempty(non_auto_rxs)
        @inbounds for j in 1:n_sp
            u_T[j] = T(u_cur[j])
        end
        if has_params
            rgf!(rates, u_T, p_vec, t_cur)
        else
            rgf!(rates, u_T, t_cur)
        end
        dt_rem = t_end - t_cur
        @inbounds for r in non_auto_rxs
            _diag_rx_enabled(adapted.reactions[r], u_cur) || continue
            rv = rates[r]
            rp = _primal_f64(rv)
            if !isfinite(rp) || rp < -1e-12
                return T(-Inf)
            elseif rp >= 0.0
                ll -= rv * dt_rem
            end
        end
    end

    # Infinite-horizon non-absorption check: surviving on [t_end, ∞) with positive exit hazard has probability 0
    if is_inf_success && !isempty(non_auto_rxs)
        @inbounds for j in 1:n_sp
            u_T[j] = T(u_cur[j])
        end
        t_chk = isfinite(t_end) ? t_end : t_cur
        if has_params
            rgf!(rates, u_T, p_vec, t_chk)
        else
            rgf!(rates, u_T, t_chk)
        end
        @inbounds for r in non_auto_rxs
            _diag_rx_enabled(adapted.reactions[r], u_cur) || continue
            rp = _primal_f64(rates[r])
            if !isfinite(rp) || rp > 0.0 || rp < -1e-12
                return T(-Inf)
            end
        end
    end

    # Right-censored autonomous occupants still active at t_end (or surviving to Inf on infinite horizon)
    if isfinite(t_end) || is_inf_success
        is_maxiters_sol = sol.retcode == SciMLBase.ReturnCode.MaxIters
        for (src_u, t_ent, init_a) in ledger.censored_sojourns
            τ_c = is_inf_success ? Inf : (t_end - t_ent)
            is_zero_ih_cens = (init_a == 0.0 && t_ent == t0_prob && rem_zero_init_founders[src_u] > 0)
            if is_zero_ih_cens
                rem_zero_init_founders[src_u] -= 1
            end
            gspec = if auto_has_td[src_u]
                _eval_auto_spec_generic(adapted, sc, src_u, p_sym, p_vec, rgf!, has_params,
                                        u_unit, r_unit, t_ent, meta_idx, auto_out_rxs[src_u])
            else
                generic_auto_specs[src_u]
            end
            gspec === nothing && continue
            ll += _score_autonomous_censored(gspec, τ_c, init_a, T;
                                             conditioned = is_zero_ih_cens,
                                             t_ent = t_ent, t_end = t_end,
                                             t0_founder = init_a > 0.0 ? t0_prob : NaN,
                                             is_maxiters = is_maxiters_sol)
        end
    end

    return ll
end
