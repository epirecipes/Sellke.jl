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

# ---------------------------------------------------------------------------
# Non-Markovian Individual-Labelled Path Log-Likelihood (AD / ForwardDiff-safe)
# ---------------------------------------------------------------------------

function _gamma_logq_ad(a::Real, z::Real)
    T = promote_type(typeof(a), typeof(z), Float64)
    aa = T(a)
    zz = T(z)
    zz <= 0 && return zero(T)
    if zz < aa + one(T)
        # Series for P(a, z), then log1p(-P)
        ap = aa
        term = inv(aa)
        sum_s = term
        for _ in 1:400
            ap += one(T)
            term *= zz / ap
            sum_s += term
            abs(term) <= 1e-15 * abs(sum_s) && break
        end
        log_pref = -zz + aa * log(zz) - SpecialFunctions.loggamma(aa)
        p_val = exp(log_pref) * sum_s
        return p_val >= one(T) ? T(-Inf) : log1p(-p_val)
    else
        # Modified Lentz continued fraction for Q(a, z) directly in log space (tail-safe!)
        tiny = 1e-300
        b = zz + one(T) - aa
        c = T(1.0 / tiny)
        d = inv(b)
        h = d
        for i in 1:400
            an = -T(i) * (T(i) - aa)
            b += T(2)
            d = an * d + b
            if abs(d) < tiny
                d = T(tiny)
            end
            c = b + an / c
            if abs(c) < tiny
                c = T(tiny)
            end
            d = inv(d)
            del = d * c
            h *= del
            abs(del - one(T)) <= 1e-15 && break
        end
        return -zz + aa * log(zz) - SpecialFunctions.loggamma(aa) + log(h)
    end
end

@inline _logpdf_ad(::Nothing, ::Float64) = -Inf
@inline _logccdf_ad(::Nothing, ::Float64) = 0.0

@inline function _logpdf_ad(d::UnivariateDistribution, x::Float64)
    if d isa Exponential
        θ = Distributions.scale(d)
        return x < 0.0 ? oftype(float(θ), -Inf) : (-log(θ) - x / θ)
    elseif d isa Weibull
        k = Distributions.shape(d)
        λ = Distributions.scale(d)
        T = promote_type(typeof(k), typeof(λ), Float64)
        x <= 0.0 && return (k == 1 && x == 0.0 ? -log(T(λ)) : T(-Inf))
        z = x / λ
        return log(k) - log(λ) + (k - one(T)) * log(z) - z^k
    elseif d isa Gamma
        k = Distributions.shape(d)
        θ = Distributions.scale(d)
        T = promote_type(typeof(k), typeof(θ), Float64)
        x <= 0.0 && return T(-Inf)
        return (k - one(T)) * log(T(x)) - T(x) / θ - k * log(θ) - SpecialFunctions.loggamma(k)
    elseif d isa LogNormal
        μ = d.μ
        σ = d.σ
        T = promote_type(typeof(μ), typeof(σ), Float64)
        x <= 0.0 && return T(-Inf)
        lx = log(T(x))
        z = (lx - μ) / σ
        return -lx - log(σ) - T(0.5 * log(2π)) - T(0.5) * z * z
    elseif d isa Dirac
        v = d.value
        T = promote_type(typeof(v), Float64)
        tol = max(1e-10, 1e-10 * abs(v))
        return abs(v - x) <= tol ? zero(T) : T(-Inf)
    else
        return Distributions.logpdf(d, x)
    end
end

@inline function _logccdf_ad(d::UnivariateDistribution, x::Float64)
    if x <= 0.0
        return zero(float(eltype(typeof(d))))
    end
    if d isa Exponential
        θ = Distributions.scale(d)
        return -x / θ
    elseif d isa Weibull
        k = Distributions.shape(d)
        λ = Distributions.scale(d)
        return -(x / λ)^k
    elseif d isa Gamma
        k = Distributions.shape(d)
        θ = Distributions.scale(d)
        if k isa Float64 && θ isa Float64
            return Distributions.logccdf(d, x)
        end
        return _gamma_logq_ad(k, x / θ)
    elseif d isa LogNormal
        μ = d.μ
        σ = d.σ
        if μ isa Float64 && σ isa Float64
            return Distributions.logccdf(d, x)
        end
        z = (log(x) - μ) / (σ * sqrt(2.0))
        if z > 0
            try
                return SpecialFunctions.logerfc(z) - log(2.0)
            catch e
                e isa MethodError || rethrow()
            end
        end
        return log(0.5 * SpecialFunctions.erfc(z))
    elseif d isa Dirac
        v = d.value
        T = promote_type(typeof(v), Float64)
        tol = max(1e-12, 1e-12 * abs(v))
        return x < v - tol ? zero(T) : T(-Inf)
    else
        return Distributions.logccdf(d, x)
    end
end

function _logsumexp_weighted(ws::AbstractVector, lcs::AbstractVector, ::Type{T}) where {T <: Real}
    m = T(-Inf)
    has_finite = false
    @inbounds for j in eachindex(ws)
        w = ws[j]
        lc = lcs[j]
        if w > 0 && isfinite(lc)
            term = log(w) + lc
            if !has_finite || term > m
                m = term
                has_finite = true
            end
        end
    end
    has_finite || return T(-Inf)
    acc = zero(T)
    @inbounds for j in eachindex(ws)
        w = ws[j]
        lc = lcs[j]
        if w > 0 && isfinite(lc)
            acc += exp(log(w) + lc - m)
        end
    end
    return m + log(acc)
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
    passage_by_tag = Dict{Symbol, PassageSpec}()
    passage_by_pair = Dict{Tuple{Symbol, Union{Symbol, Nothing}}, PassageSpec}()
    branch_by_src = Dict{Symbol, BranchSpec}()
    meta = adapted.system_metadata
    if meta !== nothing
        for (_, v) in meta.reaction_specs
            if v isa PassageSpec
                passage_by_tag[v.rx_tag] = v
                if v.source !== :_
                    passage_by_pair[(v.source, v.dest)] = v
                end
            elseif v isa BranchSpec
                branch_by_src[v.source] = v
            end
        end
    end
    return (passage_by_tag = passage_by_tag, passage_by_pair = passage_by_pair, branch_by_src = branch_by_src)
end

function _eval_auto_spec_generic(adapted::AdaptedSystem, sc::StructuralClassification,
                                 base_spec::CompiledAutonomousExit,
                                 p_sym::Dict{Symbol, T}, p_vec::Vector{T},
                                 rgf!, has_params::Bool,
                                 u_unit::Vector{T}, r_buf::Vector{T},
                                 t_enter::Float64,
                                 meta_idx = _build_auto_spec_indices(adapted)) where {T <: Real}
    u_idx = base_spec.species_idx
    u_sym = adapted.species_names[u_idx]
    pol = base_spec.policy

    # Evaluate unit-occupancy Markov rates via precompiled RGF (preserves Dual type T!)
    fill!(u_unit, zero(T))
    u_unit[u_idx] = one(T)
    if has_params
        rgf!(r_buf, u_unit, p_vec, t_enter)
    else
        rgf!(r_buf, u_unit, t_enter)
    end

    @inline function _exp_or_zero(r_val)
        return r_val > 0 ? Exponential(inv(r_val)) : nothing
    end

    if pol === :markov
        dists = Union{Nothing, UnivariateDistribution}[_exp_or_zero(r_buf[r_idx]) for r_idx in base_spec.rx_idxs]
        return (policy = :competing, rx_idxs = base_spec.rx_idxs, dists = dists,
                branch_rx_idxs = Int[], branch_probs = T[], branch_dists = Union{Nothing, UnivariateDistribution}[],
                ext_rx_idxs = Int[], ext_dists = Union{Nothing, UnivariateDistribution}[])
    end

    passage_by_tag = meta_idx.passage_by_tag
    passage_by_pair = meta_idx.passage_by_pair
    bspec = get(meta_idx.branch_by_src, u_sym, nothing)

    function _dist_for_rx(r_idx::Int)
        rx = adapted.reactions[r_idx]
        tag = _extract_rx_sellke_tag(rx.misc)
        d_idx = sc.reaction_dests[r_idx]
        d_sym = d_idx === nothing ? nothing : adapted.species_names[d_idx]
        pspec = tag !== nothing ? get(passage_by_tag, tag, nothing) : nothing
        if pspec === nothing
            pspec = get(passage_by_pair, (u_sym, d_sym), nothing)
        end
        if pspec !== nothing
            return _eval_dist_at(pspec.dist_fn, p_sym, t_enter, pspec.time_dependent)
        end
        return _exp_or_zero(r_buf[r_idx])
    end

    if pol === :competing
        dists = Union{Nothing, UnivariateDistribution}[_dist_for_rx(r_idx) for r_idx in base_spec.rx_idxs]
        return (policy = :competing, rx_idxs = base_spec.rx_idxs, dists = dists,
                branch_rx_idxs = Int[], branch_probs = T[], branch_dists = Union{Nothing, UnivariateDistribution}[],
                ext_rx_idxs = Int[], ext_dists = Union{Nothing, UnivariateDistribution}[])
    elseif pol === :branching || pol === :composite
        if bspec !== nothing
            b_w = T[]
            b_d = Union{Nothing, UnivariateDistribution}[]
            for r_idx in base_spec.branch_rx_idxs
                tag = _extract_rx_sellke_tag(adapted.reactions[r_idx].misc)
                bi = tag !== nothing ? findfirst(==(tag), bspec.rx_tags) : nothing
                if bi === nothing
                    d_idx = sc.reaction_dests[r_idx]
                    d_sym = d_idx === nothing ? nothing : adapted.species_names[d_idx]
                    bi = findfirst(==(d_sym), bspec.dests)
                end
                bi === nothing && error("Branch reaction tag/destination mismatch in `loglikelihood_sellke_path`.")
                push!(b_w, T(_eval_scalar(bspec.weight_fns[bi], p_sym)))
                push!(b_d, _eval_dist(bspec.dist_fns[bi], p_sym))
            end
            b_probs = b_w ./ sum(b_w)
            ext_d = Union{Nothing, UnivariateDistribution}[_dist_for_rx(r_idx) for r_idx in base_spec.ext_rx_idxs]
            return (policy = pol, rx_idxs = Int[], dists = Union{Nothing, UnivariateDistribution}[],
                    branch_rx_idxs = base_spec.branch_rx_idxs, branch_probs = b_probs, branch_dists = b_d,
                    ext_rx_idxs = base_spec.ext_rx_idxs, ext_dists = ext_d)
        else
            # [misc = (dwell = ...)] shared-sojourn branching tier
            mspec = _extract_misc_dwell_spec(adapted.reactions[base_spec.branch_rx_idxs[1]].misc)
            m_rates = T[r_buf[r_idx] for r_idx in base_spec.branch_rx_idxs]
            tot_r = sum(m_rates)
            if !(tot_r > 0)
                b_probs = fill(zero(T), length(m_rates))
                b_d = Union{Nothing, UnivariateDistribution}[nothing for _ in base_spec.branch_rx_idxs]
                return (policy = :branching, rx_idxs = Int[], dists = Union{Nothing, UnivariateDistribution}[],
                        branch_rx_idxs = base_spec.branch_rx_idxs, branch_probs = b_probs, branch_dists = b_d,
                        ext_rx_idxs = Int[], ext_dists = Union{Nothing, UnivariateDistribution}[])
            end
            b_probs = m_rates ./ tot_r
            mean_d = inv(tot_r)
            shared_d = if mspec.dwell === :gamma
                Gamma(mspec.shape, mean_d / mspec.shape)
            elseif mspec.dwell === :weibull
                Weibull(mspec.shape, mean_d / SpecialFunctions.gamma(1.0 + 1.0 / mspec.shape))
            elseif mspec.dwell === :lognormal
                s2 = log1p(mspec.cv * mspec.cv)
                LogNormal(log(mean_d) - 0.5 * s2, sqrt(s2))
            elseif mspec.dwell === :fixed
                Dirac(mean_d)
            else
                Exponential(mean_d)
            end
            b_d = Union{Nothing, UnivariateDistribution}[shared_d for _ in base_spec.branch_rx_idxs]
            return (policy = :branching, rx_idxs = Int[], dists = Union{Nothing, UnivariateDistribution}[],
                    branch_rx_idxs = base_spec.branch_rx_idxs, branch_probs = b_probs, branch_dists = b_d,
                    ext_rx_idxs = Int[], ext_dists = Union{Nothing, UnivariateDistribution}[])
        end
    else
        return (policy = :absorbing, rx_idxs = Int[], dists = Union{Nothing, UnivariateDistribution}[],
                branch_rx_idxs = Int[], branch_probs = T[], branch_dists = Union{Nothing, UnivariateDistribution}[],
                ext_rx_idxs = Int[], ext_dists = Union{Nothing, UnivariateDistribution}[])
    end
end

function _score_autonomous_exit(gspec, rx_idx::Int, τ::Float64, init_age::Float64, ::Type{T}) where {T <: Real}
    pol = gspec.policy
    if pol === :competing
        m = findfirst(==(rx_idx), gspec.rx_idxs)
        m === nothing && return T(-Inf)
        ll = T(_logpdf_ad(gspec.dists[m], τ))
        for j in eachindex(gspec.dists)
            if j != m
                ll += T(_logccdf_ad(gspec.dists[j], τ))
            end
            if init_age > 0.0
                ll -= T(_logccdf_ad(gspec.dists[j], init_age))
            end
        end
        return ll
    elseif pol === :branching
        k = findfirst(==(rx_idx), gspec.branch_rx_idxs)
        k === nothing && return T(-Inf)
        ll = log(gspec.branch_probs[k]) + T(_logpdf_ad(gspec.branch_dists[k], τ))
        if init_age > 0.0
            lcs_a = T[T(_logccdf_ad(d, init_age)) for d in gspec.branch_dists]
            ll -= _logsumexp_weighted(gspec.branch_probs, lcs_a, T)
        end
        return ll
    elseif pol === :composite
        k_int = findfirst(==(rx_idx), gspec.branch_rx_idxs)
        ll = zero(T)
        if k_int !== nothing
            ll += log(gspec.branch_probs[k_int]) + T(_logpdf_ad(gspec.branch_dists[k_int], τ))
            for e in eachindex(gspec.ext_dists)
                ll += T(_logccdf_ad(gspec.ext_dists[e], τ))
            end
        else
            e_hit = findfirst(==(rx_idx), gspec.ext_rx_idxs)
            e_hit === nothing && return T(-Inf)
            ll += T(_logpdf_ad(gspec.ext_dists[e_hit], τ))
            for e in eachindex(gspec.ext_dists)
                if e != e_hit
                    ll += T(_logccdf_ad(gspec.ext_dists[e], τ))
                end
            end
            lcs_t = T[T(_logccdf_ad(d, τ)) for d in gspec.branch_dists]
            ll += _logsumexp_weighted(gspec.branch_probs, lcs_t, T)
        end
        if init_age > 0.0
            for e in eachindex(gspec.ext_dists)
                ll -= T(_logccdf_ad(gspec.ext_dists[e], init_age))
            end
            lcs_a = T[T(_logccdf_ad(d, init_age)) for d in gspec.branch_dists]
            ll -= _logsumexp_weighted(gspec.branch_probs, lcs_a, T)
        end
        return ll
    else
        return T(-Inf)
    end
end

function _score_autonomous_censored(gspec, τ_c::Float64, init_age::Float64, ::Type{T}) where {T <: Real}
    pol = gspec.policy
    if pol === :competing
        ll = zero(T)
        for j in eachindex(gspec.dists)
            ll += T(_logccdf_ad(gspec.dists[j], τ_c))
            if init_age > 0.0
                ll -= T(_logccdf_ad(gspec.dists[j], init_age))
            end
        end
        return ll
    elseif pol === :branching
        lcs_c = T[T(_logccdf_ad(d, τ_c)) for d in gspec.branch_dists]
        ll = _logsumexp_weighted(gspec.branch_probs, lcs_c, T)
        if init_age > 0.0
            lcs_a = T[T(_logccdf_ad(d, init_age)) for d in gspec.branch_dists]
            ll -= _logsumexp_weighted(gspec.branch_probs, lcs_a, T)
        end
        return ll
    elseif pol === :composite
        ll = zero(T)
        for e in eachindex(gspec.ext_dists)
            ll += T(_logccdf_ad(gspec.ext_dists[e], τ_c))
            if init_age > 0.0
                ll -= T(_logccdf_ad(gspec.ext_dists[e], init_age))
            end
        end
        lcs_c = T[T(_logccdf_ad(d, τ_c)) for d in gspec.branch_dists]
        ll += _logsumexp_weighted(gspec.branch_probs, lcs_c, T)
        if init_age > 0.0
            lcs_a = T[T(_logccdf_ad(d, init_age)) for d in gspec.branch_dists]
            ll -= _logsumexp_weighted(gspec.branch_probs, lcs_a, T)
        end
        return ll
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
    auto_set = Set(sc.autonomous)
    is_auto_rx = falses(n_rx)
    for r in 1:n_rx
        src = sc.reaction_sources[r]
        if src !== nothing && (src in auto_set)
            is_auto_rx[r] = true
        end
    end
    non_auto_rxs = [r for r in 1:n_rx if !is_auto_rx[r]]

    # Grouped driven reactions sharing identical net stoichiometry
    plan = _get_cached_driven_plan(sol.report, sol.prob.exit_grouping)
    grouped_map = Dict{Int, Vector{Int}}()
    for grp in plan.groups
        for r_cands in grp.outcome_rx_groups
            if length(r_cands) > 1
                rxs_in_grp = Int[grp.rx_idxs[li] for li in r_cands]
                grouped_map[rxs_in_grp[1]] = rxs_in_grp
            end
        end
    end

    # Pre-evaluate static autonomous specs in generic type T (hoisting metadata indices once)
    meta_idx = _build_auto_spec_indices(adapted)
    auto_exits_vec = _get_cached_auto_exits_vec(sol.report)
    generic_auto_specs = Vector{Any}(undef, n_sp)
    fill!(generic_auto_specs, nothing)
    for u_idx in sc.autonomous
        bspec = auto_exits_vec[u_idx]
        if bspec !== nothing && !bspec.has_time_dep
            generic_auto_specs[u_idx] = _eval_auto_spec_generic(
                adapted, sc, bspec, p_sym, p_vec, rgf!, has_params, u_unit, r_unit, 0.0, meta_idx
            )
        end
    end

    ll = zero(T)
    ev_t = ledger.times
    ev_r = ledger.reaction_ids
    ev_enter = ledger.enter_times
    ev_age = ledger.initial_ages

    u_cur = copy(sol.prob.u0)
    t_cur = sol.prob.tspan[1]
    t_end = sol.retcode == SciMLBase.ReturnCode.MaxIters ?
            (isempty(ev_t) ? t_cur : ev_t[end]) :
            (isfinite(sol.prob.tspan[2]) ? sol.prob.tspan[2] : sol.t[end])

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
                r_sum = zero(T)
                @inbounds for r in non_auto_rxs
                    rv = rates[r]
                    if rv > 0
                        r_sum += rv
                    end
                end
                ll -= r_sum * dt
            end
        end

        if !is_auto_rx[rk]
            ark = if haskey(grouped_map, rk)
                s = zero(T)
                for rj in grouped_map[rk]
                    rv = rates[rj]
                    if rv > 0
                        s += rv
                    end
                end
                s
            else
                rates[rk]
            end
            ark > 0 || return T(-Inf)
            ll += log(ark)
        else
            src = sc.reaction_sources[rk]
            bspec = auto_exits_vec[src]
            t_ent = ev_enter[k]
            init_a = ev_age[k]
            τ = tk - t_ent
            gspec = if bspec.has_time_dep
                _eval_auto_spec_generic(adapted, sc, bspec, p_sym, p_vec, rgf!, has_params,
                                        u_unit, r_unit, t_ent + init_a, meta_idx)
            else
                generic_auto_specs[src]
            end
            ll += _score_autonomous_exit(gspec, rk, τ, init_a, T)
        end

        for (si, dn) in adapted.reactions[rk].net
            u_cur[si] += dn
        end
        t_cur = tk
    end

    # Final survival of non-autonomous channels on [t_cur, t_end]
    if isfinite(t_end) && t_end > t_cur && !isempty(non_auto_rxs)
        @inbounds for j in 1:n_sp
            u_T[j] = T(u_cur[j])
        end
        if has_params
            rgf!(rates, u_T, p_vec, t_cur)
        else
            rgf!(rates, u_T, t_cur)
        end
        r_sum = zero(T)
        @inbounds for r in non_auto_rxs
            rv = rates[r]
            if rv > 0
                r_sum += rv
            end
        end
        ll -= r_sum * (t_end - t_cur)
    end

    # Right-censored autonomous occupants still active at t_end
    if isfinite(t_end)
        for (src_u, t_ent, init_a) in ledger.censored_sojourns
            bspec = auto_exits_vec[src_u]
            (bspec === nothing || bspec.policy === :absorbing) && continue
            τ_c = t_end - t_ent
            gspec = if bspec.has_time_dep
                _eval_auto_spec_generic(adapted, sc, bspec, p_sym, p_vec, rgf!, has_params,
                                        u_unit, r_unit, t_ent + init_a, meta_idx)
            else
                generic_auto_specs[src_u]
            end
            ll += _score_autonomous_censored(gspec, τ_c, init_a, T)
        end
    end

    return ll
end
