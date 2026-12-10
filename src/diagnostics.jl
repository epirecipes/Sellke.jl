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

"""
    sellke_residuals(sol::SellkeSolution; class::Union{Nothing, Symbol} = nothing) -> SellkeResidualResult

Compute right-censored implied Sellke thresholds `Q_i = Λ_a(T_i)` for driven class
`class` (defaulting to the first driven compartment in `sol.report`) from a full
step trajectory `sol` (must be saved without `saveat` coarsening so jump times
are exact!).

Under the true model, `(residuals, censored)` are i.i.d. `Exp(1)` right-censored at
`Λ_a(t_end)`:
- `martingale_score = n_events - sum(residuals)` has **exact mean 0** (counting-process martingale).
- `km_survival` vs `exp(-km_grid)` gives properly censored Kaplan–Meier calibration.
"""
function _validate_wellmixed_continuous_solution(sol::SellkeSolution, fname::String)
    alg = sol.alg
    if alg isa SellkeNetwork || alg isa SellkeDiscrete || alg isa SellkeChainBinomial
        throw(ArgumentError("`$fname` applies only to continuous-time well-mixed trajectory solutions (`SellkeIndividual`, `SellkeOrderStat`, `SellkeRTC`, or autonomous `SellkeHybrid`); got `$(typeof(alg))`."))
    end
    if alg isa SellkeHybrid
        if alg.continuous_flow !== nothing || !isempty(alg.interventions) ||
           _has_infectivity_kernels(sol.report.structural.adapted)
            throw(ArgumentError("`$fname` does not support `SellkeHybrid` solutions with `ContinuousFlow`, `ScheduledIntervention`, or `@infectivity` kernels."))
        end
    end
    return nothing
end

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
    sus_dists, inf_dists = _get_cached_het_dists(report)
    if any(!isnothing, sus_dists) || any(!isnothing, inf_dists)
        throw(ArgumentError("`sellke_residuals` requires homogeneous susceptibility and infectivity (individual multipliers are not observable from aggregate trajectories)."))
    end

    active_driven, groups, groups_by_class = _build_driven_exit_groups(report, sol.prob.exit_grouping)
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
    g_ids = groups_by_class[c_idx]
    inf_gid = findfirst(gid -> groups[gid].is_infection_group, g_ids)
    grp = groups[inf_gid === nothing ? g_ids[1] : g_ids[inf_gid]]
    has_competing_exits = length(g_ids) > 1

    if has_competing_exits && sol.events === nothing
        throw(ArgumentError("`sellke_residuals` requires `save_events = true` when driven class `:$class_sym` has competing non-infection exits (e.g., vaccination or mortality) so non-infection exits are right-censored instead of counted as infections."))
    end
    inf_rx_set = Set{Int}(grp.rx_idxs)

    # Compile per-capita infection hazard for infection group of `class`
    h_exprs = Any[sc.per_capita_hazards[r] for r in grp.rx_idxs]
    h_eval = _compile_hazard_functions(adapted, h_exprs, report.param_values; cache_key = grp.rx_idxs)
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
                h_tot = 0.0
                @inbounds for val in h_buf
                    if val > 0.0
                        h_tot += val
                    end
                end
                Λ += h_tot * dt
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
            h_tot = 0.0
            @inbounds for val in h_buf
                if val > 0.0
                    h_tot += val
                end
            end
            Λ += h_tot * (t_end - t_cur)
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
                h_tot = 0.0
                @inbounds for val in h_buf
                    if val > 0.0
                        h_tot += val
                    end
                end
                Λ += h_tot * dt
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
non-well-mixed engines, or `saveat`-coarsened trajectories.
"""
function loglikelihood_jump_path(sol::SellkeSolution; net_jump::Bool = false)::Float64
    _validate_wellmixed_continuous_solution(sol, "loglikelihood_jump_path")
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

    cp = _get_cached_propensities(sol.report)
    n_rx = length(adapted.reactions)
    rates = Vector{Float64}(undef, n_rx)

    ts = sol.t
    us = sol.u
    length(ts) >= 2 || return 0.0

    ll = 0.0
    if !net_jump
        sol.events === nothing &&
            throw(ArgumentError("`loglikelihood_jump_path` requires `save_events = true` (or pass `net_jump = true`)."))
        # For individual/order-stat engines that group driven reactions sharing identical
        # net stoichiometry under a single representative rx_idx, score by the grouped sum.
        grouped_map = Dict{Int, Vector{Int}}()
        if !(sol.alg isa SellkeRTC)
            plan = _get_cached_driven_plan(sol.report, sol.prob.exit_grouping)
            for grp in plan.groups
                for r_cands in grp.outcome_rx_groups
                    if length(r_cands) > 1
                        rxs_in_grp = Int[grp.rx_idxs[li] for li in r_cands]
                        grouped_map[rxs_in_grp[1]] = rxs_in_grp
                    end
                end
            end
        end
        ev_t = sol.events.times
        ev_r = sol.events.reaction_ids
        u_cur = copy(sol.prob.u0)
        t_cur = sol.prob.tspan[1]
        for k in eachindex(ev_t)
            tk = ev_t[k]
            rk = ev_r[k]
            cp(rates, u_cur, t_cur)
            dt = tk - t_cur
            a_tot = sum(max(0.0, r) for r in rates)
            ll -= a_tot * dt
            ark = if haskey(grouped_map, rk)
                sum(max(0.0, rates[rj]) for rj in grouped_map[rk])
            else
                rates[rk]
            end
            ark > 0.0 || return -Inf
            ll += log(ark)
            for (si, dn) in adapted.reactions[rk].net
                u_cur[si] += dn
            end
            t_cur = tk
        end
        # Final survival interval [t_last, t_end]
        t_end = ts[end]
        if isfinite(t_end) && t_end > t_cur
            cp(rates, u_cur, t_cur)
            ll -= sum(max(0.0, r) for r in rates) * (t_end - t_cur)
        end
    else
        if sol.observation_mode !== :full_events
            throw(ArgumentError("`loglikelihood_jump_path(sol; net_jump = true)` requires an uncoarsened full-event trajectory (`saveat = nothing`); got `observation_mode = :$(sol.observation_mode)`."))
        end
        # Net-jump mode: sum propensities of all reactions matching observed Δu = u[k+1] - u[k]
        for k in 1:(length(ts) - 1)
            dt = ts[k + 1] - ts[k]
            u_pre = us[k]
            u_post = us[k + 1]
            cp(rates, u_pre, ts[k])
            if dt > 0.0
                ll -= sum(max(0.0, r) for r in rates) * dt
            end
            if u_post != u_pre
                # Build canonical sparse net diff
                du = Pair{Int, Int}[i => (u_post[i] - u_pre[i]) for i in eachindex(u_pre) if u_post[i] != u_pre[i]]
                a_match = 0.0
                for j in 1:n_rx
                    if adapted.reactions[j].net == du
                        a_match += max(0.0, rates[j])
                    end
                end
                a_match > 0.0 || return -Inf
                ll += log(a_match)
            end
        end
    end
    return ll
end
