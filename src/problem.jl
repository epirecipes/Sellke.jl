# ===========================================================================
# SciMLBase Interface: SellkeProblem, SellkeSolution, solve, remake,
# EnsembleProblem, SymbolicIndexingInterface & RecipesBase
# ===========================================================================

"""
    SellkeProblem(rn::ReactionSystem, u0map, tspan, pmap;
                  equivalence = :counts,
                  initial_condition = :fresh,
                  noise = nothing,
                  seed = 1,
                  replicate = 1,
                  exit_grouping = :role,
                  counter_species = Symbol[],
                  declared_normalizers = Vector{Int}[],
                  continuous_flow = nothing,
                  interventions = nothing)

SciMLBase-compatible problem container for stochastic epidemic simulation in `Sellke.jl`.
Caches Pass-1 structural classification and validates Pass-2 parametric classification
(automatically re-validated whenever parameters change via `remake`).

When `rn` declares a `@flow` block or an embedded `@interventions` block via
`@sellke_network`, `SellkeProblem` picks them up automatically unless overridden by
`continuous_flow` or `interventions`.
"""
struct SellkeProblem{RS, U, P, T, R, N<:AbstractSellkeNoise} <: SciMLBase.AbstractDEProblem
    system::RS
    u0::Vector{Int}
    u0map::U
    tspan::Tuple{Float64, Float64}
    p::P
    report::R
    equivalence::Symbol
    initial_condition::Any
    noise::N
    exit_grouping::Symbol
    counter_species::Vector{Symbol}
    declared_normalizers::Vector{Vector{Int}}
    allow_shed_species::Bool
    continuous_flow::Any
    interventions::Any
    kwargs::T
end

function Base.show(io::IO, prob::SellkeProblem)
    sc = prob.report.structural
    print(io, "SellkeProblem(species=", length(sc.adapted.species),
          ", tspan=", prob.tspan,
          ", level=:", prob.report.level, ")")
end

function Base.show(io::IO, ::MIME"text/plain", prob::SellkeProblem)
    sc = prob.report.structural
    adapted = sc.adapted
    println(io, "SellkeProblem with ", length(adapted.species), " species and ",
            length(prob.report.active_reactions), " active reaction(s)")
    println(io, "  tspan: ", prob.tspan)
    println(io, "  u0: ", join(["$(adapted.species_names[i])=$(prob.u0[i])" for i in eachindex(prob.u0)], ", "))
    print(io, "  level: :", prob.report.level,
          " (equivalence=:", prob.equivalence,
          ", noise=", typeof(prob.noise).name.name, ")")
end

function _validate_u0_vec(u0_raw, adapted::AdaptedSystem)::Vector{Int}
    u0 = if u0_raw isa AbstractVector{<:Real}
        all(_is_valid_nonneg_int, u0_raw) ||
            throw(ArgumentError("Initial species counts must be non-negative integers representable as `Int`; got $u0_raw."))
        Int.(u0_raw)
    else
        Base.@lock _SYMBOLICS_LOCK resolve_u0(adapted, u0_raw)
    end
    length(u0) == length(adapted.species) ||
        throw(ArgumentError("u0 length ($(length(u0))) does not match $(length(adapted.species)) species."))
    all(>=(0), u0) || throw(ArgumentError("Initial species counts must be non-negative integers."))
    return u0
end

function _merge_remake_u0(prob::SellkeProblem, u0_update)::Vector{Int}
    adapted = prob.report.structural.adapted
    if u0_update isa Pair
        u0_update = [u0_update]
    end
    if u0_update isa AbstractVector{<:Pair} || u0_update isa AbstractDict || u0_update isa Tuple{Vararg{Pair}}
        merged = copy(prob.u0)
        Base.@lock _SYMBOLICS_LOCK begin
            vmap = _symmap_to_varmap(adapted.system, u0_update)
            for (k, v) in vmap
                if !_is_valid_nonneg_int(v)
                    throw(AdapterError(["Initial count for `$k` must be a non-negative integer representable as `Int`; got `$v`."]))
                end
                si = _find_species_index(Symbolics.unwrap(k), adapted.species)
                if si === nothing
                    throw(AdapterError(["Unknown species `$k` supplied in `remake`."]))
                end
                merged[si] = Int(v)
            end
        end
        return merged
    end
    return _validate_u0_vec(u0_update, adapted)
end

function _merge_remake_params(prob::SellkeProblem, p_update)
    adapted = prob.report.structural.adapted
    if p_update isa Pair
        p_update = [p_update]
    end
    if p_update isa Dict{Any, Float64} &&
       length(p_update) == length(adapted.parameters) &&
       all(p -> haskey(p_update, p) && isfinite(p_update[p]), adapted.parameters)
        return p_update
    end
    # Attempt direct full resolution first; if missing keys, merge onto existing param_values
    if p_update isa AbstractVector{<:Pair} || p_update isa AbstractDict || p_update isa Tuple{Vararg{Pair}}
        merged = copy(prob.report.param_values)
        Base.@lock _SYMBOLICS_LOCK begin
            vmap = _symmap_to_varmap(adapted.system, p_update)
            for (k, v) in vmap
                (v isa Real && isfinite(Float64(v))) ||
                    throw(AdapterError(["Parameter `$k` must be a finite real number; got `$v`."]))
                idx = _find_species_index(Symbolics.unwrap(k), adapted.parameters)
                if idx === nothing
                    throw(AdapterError(["Unknown parameter `$k` supplied in `remake`."]))
                end
                merged[adapted.parameters[idx]] = Float64(v)
            end
        end
        return merged
    end
    return p_update
end

function _extract_intervention_touched_params(ivs)::Set{Symbol}
    out = Set{Symbol}()
    ivs === nothing && return out
    if ivs isa InterventionProgram
        for a in ivs.atoms
            a.kind === :parameter && push!(out, a.target)
        end
    elseif ivs isa ScheduledIntervention
        for (psym, _) in ivs.updates
            push!(out, psym)
        end
    elseif ivs isa AbstractVector
        for iv in ivs
            if iv isa ScheduledIntervention
                for (psym, _) in iv.updates
                    push!(out, psym)
                end
            elseif iv isa InterventionAtom && iv.kind === :parameter
                push!(out, iv.target)
            end
        end
    end
    return out
end

function SellkeProblem(rn::ReactionSystem, u0map, tspan::Tuple{<:Real, <:Real}, pmap;
                       equivalence::Symbol = :counts,
                       initial_condition = :fresh,
                       noise::Union{Nothing, AbstractSellkeNoise} = nothing,
                       seed::Integer = 1,
                       replicate::Integer = 1,
                       exit_grouping::Symbol = :role,
                       counter_species::AbstractVector{Symbol} = Symbol[],
                       declared_normalizers::AbstractVector{<:AbstractVector{<:Integer}} = Vector{Int}[],
                       allow_shed_species::Bool = false,
                       continuous_flow = nothing,
                       interventions = nothing,
                       kwargs...)
    adapted = adapt_reaction_system(rn)
    meta = adapted.system_metadata
    eff_ivs = if interventions !== nothing
        interventions
    elseif meta !== nothing && meta.interventions !== nothing
        meta.interventions
    else
        nothing
    end
    keep_params = _extract_intervention_touched_params(eff_ivs)
    sc = classify_structure(adapted; counter_species = counter_species,
                            declared_normalizers = declared_normalizers)
    report = classify_params(sc, pmap; equivalence = equivalence,
                             allow_shed_species = allow_shed_species,
                             keep_params = keep_params)
    u0 = _validate_u0_vec(u0map, adapted)
    validate_initial_history(initial_condition, adapted, u0)
    ts = (Float64(tspan[1]), Float64(tspan[2]))
    (isfinite(ts[1]) && ts[2] >= ts[1]) ||
        throw(ArgumentError("Invalid tspan $ts: requires finite tspan[1] and tspan[2] >= tspan[1]."))
    tape = noise === nothing ? SellkeNoise(seed, replicate) : noise
    norm_vecs = [Int.(v) for v in declared_normalizers]
    return SellkeProblem(rn, u0, u0map, ts, pmap, report, equivalence,
                         initial_condition, tape, exit_grouping,
                         collect(Symbol, counter_species), norm_vecs,
                         allow_shed_species, continuous_flow, eff_ivs, kwargs)
end

"""
    driven_group_id(prob::SellkeProblem, rx::Pair{Symbol, <:Union{Symbol, Nothing}};
                    exit_grouping = prob.exit_grouping) -> Int

Return the driven exit group index `g_id` matching the transition `src => dest`
(e.g., `driven_group_id(prob, :L => :A)` or `:L => nothing` for `L --> ∅`), for use
in `ContinuousFlow(..., hazard_multiplier = (xc, xd, g_id, t) -> ...)`.
"""
function driven_group_id(prob::SellkeProblem, rx::Pair{Symbol, <:Union{Symbol, Nothing}};
                         exit_grouping::Symbol = prob.exit_grouping)::Int
    src_sym, dest_sym = rx
    sc = prob.report.structural
    ad = sc.adapted
    plan = _get_cached_driven_plan(prob.report, exit_grouping)
    for (g_id, grp) in enumerate(plan.groups)
        ad.species_names[grp.src_sp] === src_sym || continue
        for d in grp.outcome_dests
            d_sym = d === nothing ? nothing : ad.species_names[d]
            if d_sym === dest_sym
                return g_id
            end
        end
    end
    throw(ArgumentError("No active driven exit group matching `$src_sym => $dest_sym` in SellkeProblem."))
end

"""
    SciMLBase.remake(prob::SellkeProblem; u0=..., tspan=..., p=...,
                     noise=..., seed=..., replicate=..., equivalence=...,
                     initial_condition=..., exit_grouping=...,
                     allow_shed_species=...)

Rebuild a `SellkeProblem`, reusing the cached Pass-1 `StructuralClassification` and
re-running Pass-2 parametric classification (`classify_params`) whenever `p`,
`equivalence`, or `allow_shed_species` changes (ADR-005 `remake` revalidation!).
Supports both full parameter maps and partial updates (e.g., `remake(prob; p = [:β => 0.5])`).
"""
function SciMLBase.remake(prob::SellkeProblem;
                          u0 = nothing,
                          tspan = nothing,
                          p = nothing,
                          noise = nothing,
                          seed = nothing,
                          replicate = nothing,
                          equivalence = nothing,
                          initial_condition = nothing,
                          exit_grouping = nothing,
                          allow_shed_species = nothing,
                          continuous_flow = :__unchanged__,
                          interventions = :__unchanged__)
    new_ic = initial_condition === nothing ? prob.initial_condition : initial_condition
    new_eq = equivalence === nothing ? prob.equivalence : equivalence
    new_shed = allow_shed_species === nothing ? prob.allow_shed_species : Bool(allow_shed_species)
    new_ivs = interventions === :__unchanged__ ? prob.interventions : interventions
    new_keep_params = _extract_intervention_touched_params(new_ivs)
    old_keep_params = _extract_intervention_touched_params(prob.interventions)
    new_p_resolved = p === nothing ? prob.p : _merge_remake_params(prob, p)
    new_report = if p !== nothing || equivalence !== nothing || allow_shed_species !== nothing ||
                    new_keep_params != old_keep_params
        # Pass-2 revalidation reusing cached Pass-1 StructuralClassification (ADR-005)
        classify_params(prob.report.structural, new_p_resolved;
                        equivalence = new_eq, allow_shed_species = new_shed,
                        keep_params = new_keep_params)
    else
        prob.report
    end
    adapted = new_report.structural.adapted
    new_p = if p === nothing
        prob.p
    elseif new_p_resolved isa Dict{Any, Float64}
        Pair{Symbol, Float64}[adapted.parameter_names[i] => new_p_resolved[adapted.parameters[i]]
                              for i in eachindex(adapted.parameters)]
    else
        new_p_resolved
    end
    new_u0 = u0 === nothing ? copy(prob.u0) : _merge_remake_u0(prob, u0)
    new_u0map = u0 === nothing ? prob.u0map :
                Pair{Symbol, Int}[adapted.species_names[i] => new_u0[i] for i in eachindex(adapted.species_names)]
    validate_initial_history(new_ic, adapted, new_u0)
    new_tspan = tspan === nothing ? prob.tspan : (Float64(tspan[1]), Float64(tspan[2]))
    (isfinite(new_tspan[1]) && new_tspan[2] >= new_tspan[1]) ||
        throw(ArgumentError("Invalid tspan $new_tspan: requires finite tspan[1] and tspan[2] >= tspan[1]."))
    new_noise = if noise !== nothing
        noise
    elseif seed !== nothing || replicate !== nothing
        if seed === nothing && replicate !== nothing
            next_replicate(prob.noise, replicate)
        else
            SellkeNoise(seed === nothing ? _noise_seed(prob.noise) : (seed % UInt64),
                        replicate === nothing ? _noise_replicate(prob.noise) : (replicate % UInt64))
        end
    else
        prob.noise
    end
    new_grp = exit_grouping === nothing ? prob.exit_grouping : exit_grouping
    new_cf = continuous_flow === :__unchanged__ ? prob.continuous_flow : continuous_flow
    return SellkeProblem(prob.system, new_u0, new_u0map, new_tspan, new_p, new_report,
                         new_eq, new_ic, new_noise, new_grp,
                         prob.counter_species, prob.declared_normalizers,
                         new_shed, new_cf, new_ivs, prob.kwargs)
end

# ---------------------------------------------------------------------------
# SellkeSolution & SymbolicIndexingInterface
# ---------------------------------------------------------------------------

"""
    SellkeSolution

SciMLBase-compatible right-continuous step trajectory solution returned by `solve(prob, alg)`.
Supports `sol[:S]`, `sol[S]`, `sol[[:S, :I]]` (symbolic indexing), piecewise-constant `sol(t)`,
`sol.retcode`, `sol.events`, `sol.rebase_count`, `sol.min_margin`, `sol.observation_mode`,
and Plots recipes.
"""
struct SellkeSolution{P, A}
    t::Vector{Float64}
    u::Vector{Vector{Int}}
    prob::P
    alg::A
    retcode::SciMLBase.ReturnCode.T
    species_names::Vector{Symbol}
    events::Union{Nothing, EventLedger}
    n_events::Int
    rebase_count::Int
    min_margin::Float64
    severity::Dict{Symbol, Float64}
    final_pressure::Dict{Symbol, Float64}
    noise::AbstractSellkeNoise
    report::CompilationReport
    transmission_tree::Union{Nothing, TransmissionTree}
    hybrid_metadata::Union{Nothing, HybridMetadata}
    observation_mode::Symbol
    attained_time::Float64
end

function Base.show(io::IO, sol::SellkeSolution)
    print(io, "SellkeSolution(retcode=", sol.retcode,
          ", events=", sol.n_events,
          ", saved=", length(sol.t),
          ", alg=", typeof(sol.alg).name.name, ")")
end

function Base.show(io::IO, ::MIME"text/plain", sol::SellkeSolution)
    println(io, "SellkeSolution (retcode=", sol.retcode, ", alg=", typeof(sol.alg).name.name, ")")
    println(io, "  t: ", isempty(sol.t) ? "[]" : "[$(sol.t[1]), ..., $(sol.t[end])] ($(length(sol.t)) points, $(sol.n_events) events)")
    if !isempty(sol.u)
        u_end = sol.u[end]
        print(io, "  u(end): ", join(["$(sol.species_names[i])=$(u_end[i])" for i in eachindex(u_end)], ", "))
    end
end

SellkeSolution(t, u, prob, alg, retcode, species_names, events, n_events,
               rebase_count, min_margin, severity, final_pressure, noise, report, tree) =
    SellkeSolution(t, u, prob, alg, retcode, species_names, events, n_events,
                   rebase_count, min_margin, severity, final_pressure, noise, report, tree,
                   nothing, :full_events, NaN)

SellkeSolution(t, u, prob, alg, retcode, species_names, events, n_events,
               rebase_count, min_margin, severity, final_pressure, noise, report, tree, hmeta) =
    SellkeSolution(t, u, prob, alg, retcode, species_names, events, n_events,
                   rebase_count, min_margin, severity, final_pressure, noise, report, tree,
                   hmeta, :full_events, NaN)

SellkeSolution(t, u, prob, alg, retcode, species_names, events, n_events,
               rebase_count, min_margin, severity, final_pressure, noise, report, tree, hmeta, obs_mode) =
    SellkeSolution(t, u, prob, alg, retcode, species_names, events, n_events,
                   rebase_count, min_margin, severity, final_pressure, noise, report, tree,
                   hmeta, obs_mode, NaN)

# Right-continuous piecewise-constant evaluation sol(t)
function (sol::SellkeSolution)(t_query::Real)
    isempty(sol.t) && error("Empty SellkeSolution.")
    tq = Float64(t_query)
    isnan(tq) && throw(DomainError(tq, "Query time must not be NaN."))
    tq == 0.0 && (tq = 0.0)
    if tq < sol.t[1]
        throw(DomainError(tq, "Query time $tq precedes simulation start $(sol.t[1])."))
    end
    t_end = sol.prob.tspan[2]
    if isfinite(t_end) && tq > t_end + 1e-12
        throw(DomainError(tq, "Query time $tq exceeds simulation horizon $t_end."))
    end
    idx = max(1, searchsortedlast(sol.t, tq))
    return copy(sol.u[idx])
end

function (sol::SellkeSolution)(t_queries::AbstractVector{<:Real})
    return [sol(tq) for tq in t_queries]
end

# Indexing by Symbol, Int, Vector of Symbols/Variables, or symbolic species variable (SII)
Base.getindex(sol::SellkeSolution) = sol
function Base.getindex(sol::SellkeSolution, idx::Int)
    return sol.u[idx]
end

function _resolve_sol_species_index(sol::SellkeSolution, sym)
    if sym isa Symbol
        idx = findfirst(==(sym), sol.species_names)
        idx !== nothing && return idx
        throw(KeyError(sym))
    end
    adapted = sol.report.structural.adapted
    idx, sname = Base.@lock _SYMBOLICS_LOCK begin
        (_find_species_index(Symbolics.unwrap(sym), adapted.species), _species_symbol(sym))
    end
    idx !== nothing && return idx
    sidx = findfirst(==(sname), sol.species_names)
    sidx !== nothing && return sidx
    throw(KeyError(sym))
end

function _solution_interventions(sol::SellkeSolution)::Vector{ScheduledIntervention}
    alg_ivs = (sol.alg isa SellkeHybrid || sol.alg isa SellkeDiscrete) ?
              sol.alg.interventions : ScheduledIntervention[]
    return !isempty(alg_ivs) ? alg_ivs : _resolve_problem_interventions(sol.prob, ScheduledIntervention[])
end

function _eval_observed_series(sol::SellkeSolution, name::Symbol)
    adapted = sol.report.structural.adapted
    # 1. Check Catalyst @observables on adapted.system (supporting chained observables + cached evaluator + epochs)
    obs_eqs, obs_names = Base.@lock _SYMBOLICS_LOCK begin
        eqs = try
            ModelingToolkitBase.observed(adapted.system)
        catch
            Any[]
        end
        (eqs, Symbol[_species_symbol(eq.lhs) for eq in eqs])
    end
    for (eq_idx, eq) in enumerate(obs_eqs)
        if obs_names[eq_idx] === name
            ivs = _solution_interventions(sol)
            has_param_ivs = any(iv -> !isempty(iv.updates), ivs)

            out = Vector{Float64}(undef, length(sol.t))
            isempty(sol.t) && return out
            buf = Vector{Float64}(undef, 1)
            u_f = Vector{Float64}(undef, length(adapted.species))

            # Check compiled evaluator cache FIRST; expand chained @observables only on cache miss under _SYMBOLICS_LOCK!
            c = sol.report.cache
            f_ip = Base.@lock c.lock begin
                get(c.obs_evals, name, nothing)
            end
            if f_ip === nothing
                f_ip = Base.@lock _SYMBOLICS_LOCK begin
                    existing = Base.@lock c.lock begin
                        get(c.obs_evals, name, nothing)
                    end
                    if existing !== nothing
                        existing
                    else
                        rhs_expanded = eq.rhs
                        if eq_idx > 1
                            sub_obs = Dict{Any, Any}(obs_eqs[j].lhs => obs_eqs[j].rhs for j in 1:(eq_idx - 1))
                            for _ in 1:(eq_idx - 1)
                                next_rhs = Symbolics.substitute(rhs_expanded, sub_obs)
                                isequal(next_rhs, rhs_expanded) && break
                                rhs_expanded = next_rhs
                            end
                        end
                        _, f_ip_new = Symbolics.build_function(
                            Any[rhs_expanded], adapted.species, adapted.parameters, adapted.iv;
                            expression = Val{false}
                        )
                        Base.@lock c.lock begin
                            c.obs_evals[name] = f_ip_new
                        end
                        f_ip_new
                    end
                end
            end
            p_vec = Float64[sol.report.param_values[p] for p in adapted.parameters]

            if !has_param_ivs
                @inbounds for k in eachindex(sol.t)
                    uk = sol.u[k]
                    for i in eachindex(uk)
                        u_f[i] = Float64(uk[i])
                    end
                    f_ip(buf, u_f, p_vec, sol.t[k])
                    out[k] = buf[1]
                end
            else
                # Advance epoch parameter values in-place across intervention timestamps (zero recompilation!)
                iv_idx = 1
                while iv_idx <= length(ivs) && ivs[iv_idx].time <= sol.t[1]
                    for (psym, pval) in ivs[iv_idx].updates
                        pi = findfirst(==(psym), adapted.parameter_names)
                        pi !== nothing && (p_vec[pi] = pval)
                    end
                    iv_idx += 1
                end
                @inbounds for k in eachindex(sol.t)
                    tk = sol.t[k]
                    while iv_idx <= length(ivs) && ivs[iv_idx].time <= tk
                        for (psym, pval) in ivs[iv_idx].updates
                            pi = findfirst(==(psym), adapted.parameter_names)
                            pi !== nothing && (p_vec[pi] = pval)
                        end
                        iv_idx += 1
                    end
                    uk = sol.u[k]
                    for i in eachindex(uk)
                        u_f[i] = Float64(uk[i])
                    end
                    f_ip(buf, u_f, p_vec, tk)
                    out[k] = buf[1]
                end
            end
            return out
        end
    end
    # 2. Check declarative @flow continuous variable names on HybridMetadata
    meta = adapted.system_metadata
    if meta !== nothing && meta.flow_spec !== nothing && sol.hybrid_metadata !== nothing
        f_idx = findfirst(==(name), meta.flow_spec.var_names)
        if f_idx !== nothing
            xc_t = sol.hybrid_metadata.xc_t
            xc_v = sol.hybrid_metadata.xc
            isempty(xc_t) && return Float64[]
            out = Vector{Float64}(undef, length(sol.t))
            @inbounds for k in eachindex(sol.t)
                tk = sol.t[k]
                pos = searchsortedlast(xc_t, tk)
                if pos <= 0
                    out[k] = xc_v[1][f_idx]
                elseif pos >= length(xc_t) || xc_t[pos] == tk
                    out[k] = xc_v[pos][f_idx]
                else
                    t0_s = xc_t[pos]
                    t1_s = xc_t[pos + 1]
                    w = t1_s > t0_s ? (tk - t0_s) / (t1_s - t0_s) : 0.0
                    out[k] = (1.0 - w) * xc_v[pos][f_idx] + w * xc_v[pos + 1][f_idx]
                end
            end
            return out
        end
    end
    return nothing
end

function Base.getindex(sol::SellkeSolution, name::Symbol)
    idx = findfirst(==(name), sol.species_names)
    if idx !== nothing
        return [state[idx] for state in sol.u]
    end
    obs_vals = _eval_observed_series(sol, name)
    obs_vals !== nothing && return obs_vals
    throw(KeyError(name))
end

function Base.getindex(sol::SellkeSolution, syms::AbstractVector)
    syms isa AbstractVector{<:Integer} && return sol.u[syms]
    if all(s -> (s isa Symbol && findfirst(==(s), sol.species_names) !== nothing) || !(s isa Symbol), syms)
        try
            idxs = Int[_resolve_sol_species_index(sol, s) for s in syms]
            return [Int[state[i] for i in idxs] for state in sol.u]
        catch e
            e isa KeyError || rethrow()
        end
    end
    cols = [sol[s] for s in syms]
    return [Float64[cols[j][k] for j in eachindex(cols)] for k in eachindex(sol.t)]
end

function Base.getindex(sol::SellkeSolution, sym)
    try
        idx = _resolve_sol_species_index(sol, sym)
        return [state[idx] for state in sol.u]
    catch e
        e isa KeyError || rethrow()
    end
    sname = Base.@lock _SYMBOLICS_LOCK _species_symbol(sym)
    obs_vals = _eval_observed_series(sol, sname)
    obs_vals !== nothing && return obs_vals
    throw(KeyError(sym))
end

Base.length(sol::SellkeSolution) = length(sol.t)

# SymbolicIndexingInterface traits on SellkeProblem & SellkeSolution
SymbolicIndexingInterface.symbolic_container(prob::SellkeProblem) = prob.report.structural.adapted.system
SymbolicIndexingInterface.symbolic_container(sol::SellkeSolution) = sol.report.structural.adapted.system
SymbolicIndexingInterface.is_timeseries(::Type{<:SellkeSolution}) = SymbolicIndexingInterface.Timeseries()
SymbolicIndexingInterface.state_values(sol::SellkeSolution) = sol.u
SymbolicIndexingInterface.current_time(sol::SellkeSolution) = sol.t
function _canonical_param_values(prob::SellkeProblem)::Vector{Float64}
    ad = prob.report.structural.adapted
    pv = prob.report.param_values
    return Float64[pv[p] for p in ad.parameters]
end
SymbolicIndexingInterface.parameter_values(sol::SellkeSolution) = _canonical_param_values(sol.prob)
SymbolicIndexingInterface.parameter_values(prob::SellkeProblem) = _canonical_param_values(prob)
SymbolicIndexingInterface.state_values(prob::SellkeProblem) = prob.u0

# ---------------------------------------------------------------------------
# SciMLBase.solve dispatch & SellkeAuto()
# ---------------------------------------------------------------------------

function _has_infectivity_kernels(adapted::AdaptedSystem)::Bool
    meta = adapted.system_metadata
    meta === nothing && return false
    for (_, v) in meta.species_specs
        if v isa InfectivityKernel || (v isa SpeciesSellkeSpec && v.infectivity_kernel !== nothing)
            return true
        end
    end
    return false
end

function _has_susceptibility_kernels(adapted::AdaptedSystem)::Bool
    meta = adapted.system_metadata
    meta === nothing && return false
    for (_, v) in meta.species_specs
        if v isa SusceptibilityKernel
            return true
        end
    end
    return false
end

function _has_problem_flow(prob::SellkeProblem)::Bool
    prob.continuous_flow !== nothing && return true
    meta = prob.report.structural.adapted.system_metadata
    return meta !== nothing && meta.flow_spec !== nothing
end

function _has_problem_interventions(prob::SellkeProblem)::Bool
    ivs = prob.interventions
    ivs === nothing && return false
    if ivs isa InterventionProgram
        return !isempty(ivs.atoms)
    elseif ivs isa AbstractVector
        return !isempty(ivs)
    else
        return true
    end
end

function _resolve_problem_flow(prob::SellkeProblem,
                               explicit_cf = nothing;
                               compile_dsl::Bool = true)
    meta = prob.report.structural.adapted.system_metadata
    has_dsl_flow = meta !== nothing && meta.flow_spec !== nothing
    if explicit_cf !== nothing
        if has_dsl_flow
            throw(ArgumentError("Cannot combine an explicit `continuous_flow` with a declarative `@flow` block on the same model; remove one of them."))
        end
        if prob.continuous_flow !== nothing && prob.continuous_flow !== explicit_cf
            throw(ArgumentError("Cannot specify `continuous_flow` on both `SellkeProblem` and the solver/converter simultaneously; pass it in one place or use `remake(prob; continuous_flow = ...)`."))
        end
        return explicit_cf
    end
    if prob.continuous_flow !== nothing
        has_dsl_flow &&
            throw(ArgumentError("Cannot combine `SellkeProblem(...; continuous_flow = ...)` with a declarative `@flow` block on the same model."))
        return prob.continuous_flow
    end
    if has_dsl_flow && compile_dsl
        cf, _ = _compile_flow_spec(prob.report, prob.exit_grouping)
        return cf
    end
    return nothing
end

function _resolve_problem_interventions(prob::SellkeProblem,
                                        alg_ivs::Vector{ScheduledIntervention})::Vector{ScheduledIntervention}
    has_prob_ivs = _has_problem_interventions(prob)
    adapted = prob.report.structural.adapted
    compiled = if !isempty(alg_ivs)
        if has_prob_ivs
            throw(ArgumentError("Cannot specify `interventions` on both `SellkeProblem` (or embedded `@interventions`) and the solver algorithm simultaneously; pass them in one place or use `remake(prob; interventions = nothing)`."))
        end
        alg_ivs
    else
        ivs = prob.interventions
        ivs === nothing && return ScheduledIntervention[]
        if ivs isa InterventionProgram
            isempty(ivs.atoms) && return ScheduledIntervention[]
            p_sym = _param_symbol_dict(adapted, prob.report.param_values)
            compile_interventions(ivs, p_sym)
        elseif ivs isa ScheduledIntervention
            ScheduledIntervention[ivs]
        elseif ivs isa AbstractVector{<:ScheduledIntervention}
            sort(collect(ScheduledIntervention, ivs); by = iv -> iv.time)
        else
            throw(ArgumentError("Unsupported `interventions` type `$(typeof(ivs))`; expected `InterventionProgram` or `Vector{ScheduledIntervention}`."))
        end
    end
    # Upfront validation of every intervention epoch (both problem-level and algorithm-level) against declared param_bounds!
    meta = adapted.system_metadata
    if meta !== nothing && !isempty(meta.param_bounds)
        for iv in compiled
            for (psym, pval) in iv.updates
                if haskey(meta.param_bounds, psym)
                    lo, hi = meta.param_bounds[psym]
                    if pval < lo || pval > hi
                        throw(DomainError(pval, "ScheduledIntervention at t=$(iv.time) sets `:$psym` = $pval outside declared bounds [$lo, $hi]."))
                    end
                end
            end
        end
    end
    return compiled
end

function _select_auto_alg(report::CompilationReport)
    adapted = report.structural.adapted
    if _has_susceptibility_kernels(adapted)
        return SellkeWaning()
    elseif !adapted.is_autonomous || any(rx -> rx.time_dependent, adapted.reactions) ||
       _has_infectivity_kernels(adapted) ||
       (adapted.system_metadata !== nothing && adapted.system_metadata.flow_spec !== nothing)
        return SellkeHybrid(CalendarTimeInversion())
    elseif report.level === :final_size || report.level === :trajectory
        return SellkeIndividual()
    elseif report.level === :rtc
        return SellkeRTC()
    else
        throw(ArgumentError("Cannot solve `:unsupported` model under contract `:$(report.equivalence)`: $(join(report.reasons, "; "))"))
    end
end

function _select_auto_alg(prob::SellkeProblem)
    if _has_susceptibility_kernels(prob.report.structural.adapted)
        return SellkeWaning()
    end
    if _has_problem_flow(prob) || _has_problem_interventions(prob)
        return SellkeHybrid(CalendarTimeInversion())
    end
    return _select_auto_alg(prob.report)
end

function SciMLBase.solve(prob::SellkeProblem, alg = SellkeAuto();
                         saveat = nothing,
                         save_events = nothing,
                         save_transmission_tree = nothing,
                         maxevents = nothing,
                         noise::Union{Nothing, AbstractSellkeNoise} = nothing,
                         seed::Union{Nothing, Integer} = nothing,
                         replicate::Union{Nothing, Integer} = nothing,
                         kwargs...)
    # Merge prob.kwargs defaults with explicit call-site kwargs (call-site wins)
    pkw = prob.kwargs
    saveat_eff = saveat !== nothing ? saveat : get(pkw, :saveat, nothing)
    save_events_eff = save_events !== nothing ? Bool(save_events) : Bool(get(pkw, :save_events, false))
    save_tree_eff = save_transmission_tree !== nothing ? Bool(save_transmission_tree) : Bool(get(pkw, :save_transmission_tree, false))
    maxevents_eff = maxevents !== nothing ? Int(maxevents) : Int(get(pkw, :maxevents, 10_000_000))
    obs_mode = saveat_eff === nothing ? :full_events : :sampled

    resolved_alg = (alg === nothing || alg isa SellkeAuto) ? _select_auto_alg(prob) : alg
    tape = if noise !== nothing
        noise
    elseif seed !== nothing || replicate !== nothing
        if seed === nothing && replicate !== nothing
            next_replicate(prob.noise, replicate)
        else
            SellkeNoise(seed === nothing ? _noise_seed(prob.noise) : (seed % UInt64),
                        replicate === nothing ? _noise_replicate(prob.noise) : (replicate % UInt64))
        end
    else
        prob.noise
    end

    # Reject unknown keywords on native Sellke algorithms (prevent silent typo swallowing)
    if !(resolved_alg isa SellkeChainBinomial) && !isempty(kwargs)
        bad = join(string.(keys(kwargs)), ", ")
        throw(ArgumentError("Unknown keyword argument(s) for `$(typeof(resolved_alg))`: $bad."))
    elseif resolved_alg isa SellkeChainBinomial && !isempty(kwargs)
        bad_cb = [string(k) for k in keys(kwargs) if k !== :rng]
        !isempty(bad_cb) &&
            throw(ArgumentError("Unknown keyword argument(s) for `SellkeChainBinomial`: $(join(bad_cb, ", "))."))
    end

    if resolved_alg isa SellkeWaning
        (save_events_eff || save_tree_eff) &&
            throw(ArgumentError("`SellkeWaning` does not support `save_events = true` or `save_transmission_tree = true`."))
        return SciMLBase.solve(prob, resolved_alg;
                               saveat = saveat_eff, save_events = save_events_eff,
                               save_transmission_tree = save_tree_eff,
                               maxevents = maxevents_eff, noise = tape, kwargs...)
    end
    if _has_susceptibility_kernels(prob.report.structural.adapted)
        throw(ArgumentError("`$(typeof(resolved_alg))` does not support `@susceptibility` continuous waning immunity kernels; use `SellkeAuto()` or `SellkeWaning()`."))
    end

    if resolved_alg isa SellkeIndividual
        (_has_problem_flow(prob) || _has_problem_interventions(prob)) &&
            throw(ArgumentError("SellkeProblem has `@flow`/`continuous_flow` or `interventions`; use `SellkeAuto()`, `SellkeHybrid(...)`, or `SellkeDiscrete(...)` instead of `SellkeIndividual()`."))
        _has_infectivity_kernels(prob.report.structural.adapted) &&
            throw(ArgumentError("`SellkeIndividual` does not support `@infectivity` age-of-infection kernels; use `SellkeAuto()`, `SellkeHybrid(...)`, or `SellkeDiscrete(...)`."))
        res = _simulate_individual(prob.report, prob.u0, prob.tspan, resolved_alg;
                                   noise = tape, saveat = saveat_eff, save_events = save_events_eff,
                                   save_transmission_tree = save_tree_eff,
                                   maxevents = maxevents_eff,
                                   initial_condition = prob.initial_condition,
                                   exit_grouping = prob.exit_grouping)
        return SellkeSolution(res.t, res.u, prob, resolved_alg, res.retcode,
                              prob.report.structural.adapted.species_names,
                              res.events, res.n_events, res.rebase_count, res.min_margin,
                              res.severity, res.final_pressure, tape, prob.report,
                              res.transmission_tree, nothing, obs_mode)
    elseif resolved_alg isa SellkeOrderStat
        (_has_problem_flow(prob) || _has_problem_interventions(prob)) &&
            throw(ArgumentError("SellkeProblem has `@flow`/`continuous_flow` or `interventions`; use `SellkeAuto()`, `SellkeHybrid(...)`, or `SellkeDiscrete(...)` instead of `SellkeOrderStat()`."))
        _has_infectivity_kernels(prob.report.structural.adapted) &&
            throw(ArgumentError("`SellkeOrderStat` does not support `@infectivity` age-of-infection kernels; use `SellkeAuto()`, `SellkeHybrid(...)`, or `SellkeDiscrete(...)`."))
        save_tree_eff &&
            throw(ArgumentError("`save_transmission_tree = true` requires `SellkeIndividual()`, not count-only `SellkeOrderStat()`."))
        res = _simulate_order_stat(prob.report, prob.u0, prob.tspan, resolved_alg;
                                   noise = tape, saveat = saveat_eff, save_events = save_events_eff,
                                   maxevents = maxevents_eff,
                                   initial_condition = prob.initial_condition,
                                   exit_grouping = prob.exit_grouping)
        return SellkeSolution(res.t, res.u, prob, resolved_alg, res.retcode,
                              prob.report.structural.adapted.species_names,
                              res.events, res.n_events, res.rebase_count, res.min_margin,
                              res.severity, res.final_pressure, tape, prob.report,
                              nothing, nothing, obs_mode)
    elseif resolved_alg isa SellkeHybrid
        save_tree_eff &&
            throw(ArgumentError("`save_transmission_tree = true` is not yet supported on `SellkeHybrid`; use `SellkeIndividual()`."))
        eff_cf = _resolve_problem_flow(prob, resolved_alg.continuous_flow; compile_dsl = false)
        eff_ivs = _resolve_problem_interventions(prob, resolved_alg.interventions)
        eff_alg = (eff_cf === resolved_alg.continuous_flow && eff_ivs === resolved_alg.interventions) ?
                  resolved_alg :
                  SellkeHybrid(resolved_alg.inversion; continuous_flow = eff_cf,
                               interventions = eff_ivs, force_per_agent = resolved_alg.force_per_agent)
        res = _simulate_hybrid(prob.report, prob.u0, prob.tspan, eff_alg;
                               noise = tape, saveat = saveat_eff, save_events = save_events_eff,
                               maxevents = maxevents_eff,
                               initial_condition = prob.initial_condition,
                               exit_grouping = prob.exit_grouping)
        return SellkeSolution(res.t, res.u, prob, eff_alg, res.retcode,
                              prob.report.structural.adapted.species_names,
                              res.events, res.n_events, res.rebase_count, res.min_margin,
                              res.severity, res.final_pressure, tape, prob.report,
                              nothing, res.hybrid_metadata, obs_mode)
    elseif resolved_alg isa SellkeNetwork
        (_has_problem_flow(prob) || _has_problem_interventions(prob)) &&
            throw(ArgumentError("`SellkeNetwork` does not support `@flow`/`continuous_flow` or `interventions`; use `SellkeHybrid(...)` or well-mixed `SellkeDiscrete(...)`."))
        res = _simulate_network(prob.report, prob.u0, prob.tspan, resolved_alg;
                                noise = tape, saveat = saveat_eff, save_events = save_events_eff,
                                save_transmission_tree = save_tree_eff,
                                maxevents = maxevents_eff,
                                initial_condition = prob.initial_condition)
        return SellkeSolution(res.t, res.u, prob, resolved_alg, res.retcode,
                              prob.report.structural.adapted.species_names,
                              res.events, res.n_events, res.rebase_count, res.min_margin,
                              res.severity, res.final_pressure, tape, prob.report,
                              res.transmission_tree, nothing, obs_mode)
    elseif resolved_alg isa SellkeDiscrete
        _has_problem_flow(prob) &&
            throw(ArgumentError("SellkeProblem has `@flow`/`continuous_flow`, which requires `SellkeHybrid(...)` rather than `SellkeDiscrete(...)`."))
        eff_ivs = _resolve_problem_interventions(prob, resolved_alg.interventions)
        eff_alg = eff_ivs === resolved_alg.interventions ? resolved_alg :
                  SellkeDiscrete(resolved_alg.dt, resolved_alg.hazard_mode, resolved_alg.within_step,
                                 resolved_alg.dwell_rounding, resolved_alg.contact,
                                 resolved_alg.initial_infected, eff_ivs, resolved_alg.rebase_interval,
                                 resolved_alg.contact_interventions)
        res = _simulate_discrete(prob.report, prob.u0, prob.tspan, eff_alg;
                                 noise = tape, saveat = saveat_eff, save_events = save_events_eff,
                                 save_transmission_tree = save_tree_eff,
                                 maxevents = maxevents_eff,
                                 initial_condition = prob.initial_condition,
                                 exit_grouping = prob.exit_grouping)
        att_t = hasproperty(res, :attained_time) ? Float64(res.attained_time) : NaN
        return SellkeSolution(res.t, res.u, prob, eff_alg, res.retcode,
                              prob.report.structural.adapted.species_names,
                              res.events, res.n_events, res.rebase_count, res.min_margin,
                              res.severity, res.final_pressure, tape, prob.report,
                              res.transmission_tree, nothing, obs_mode, att_t)
    elseif resolved_alg isa SellkeRTC
        (_has_problem_flow(prob) || _has_problem_interventions(prob)) &&
            throw(ArgumentError("SellkeProblem has `@flow`/`continuous_flow` or `interventions`; use `SellkeAuto()` or `SellkeHybrid(...)` instead of `SellkeRTC()`."))
        _has_infectivity_kernels(prob.report.structural.adapted) &&
            throw(ArgumentError("`SellkeRTC` does not support `@infectivity` age-of-infection kernels; use `SellkeAuto()`, `SellkeHybrid(...)`, or `SellkeDiscrete(...)`."))
        save_tree_eff &&
            throw(ArgumentError("`save_transmission_tree = true` requires `SellkeIndividual()`, not `SellkeRTC()`."))
        rtc_sol = simulate_rtc(prob.report, prob.u0, prob.tspan;
                               tape = tape, saveat = saveat_eff, save_events = save_events_eff,
                               maxevents = maxevents_eff, check_embedded_interventions = false)
        rc = rtc_sol.retcode === :Success ? SciMLBase.ReturnCode.Success : SciMLBase.ReturnCode.MaxIters
        return SellkeSolution(rtc_sol.t, rtc_sol.u, prob, resolved_alg, rc,
                              rtc_sol.species_names, rtc_sol.events, rtc_sol.n_events,
                              0, Inf, Dict{Symbol, Float64}(), Dict{Symbol, Float64}(),
                              tape, prob.report, nothing, nothing, obs_mode)
    elseif resolved_alg isa SellkeChainBinomial
        save_events_eff &&
            throw(ArgumentError("`save_events = true` is not supported on aggregate `SellkeChainBinomial()`; use `SellkeDiscrete()` or `SellkeIndividual()`."))
        save_tree_eff &&
            throw(ArgumentError("`save_transmission_tree = true` is not supported on aggregate `SellkeChainBinomial()`; use `SellkeDiscrete()` or `SellkeIndividual()`."))
        maxev_explicit = maxevents !== nothing ? maxevents : get(prob.kwargs, :maxevents, nothing)
        maxev_explicit !== nothing &&
            throw(ArgumentError("`maxevents` is not supported on aggregate `SellkeChainBinomial()`; use `SellkeDiscrete()` or `SellkeIndividual()`."))
        rng_kw = get(kwargs, :rng, nothing)
        if noise !== nothing && !(noise isa SellkeNoise)
            throw(ArgumentError("Custom Sellke `noise` tape `$(typeof(noise))` cannot be consumed by aggregate `SellkeChainBinomial()`; use `SellkeDiscrete()` or pass `rng` / `seed`."))
        end
        if rng_kw === nothing && seed === nothing && !(tape isa SellkeNoise)
            throw(ArgumentError("`prob.noise` (`$(typeof(tape))`) is not a standard PRNG `SellkeNoise` tape and cannot be consumed by aggregate `SellkeChainBinomial()`; use `SellkeDiscrete()` or pass explicit `rng` / `seed`."))
        end
        cb_rng = rng_kw !== nothing ? rng_kw :
                 Random.Xoshiro(_noise_seed(tape) ⊻ (_noise_replicate(tape) * 0x9e3779b97f4a7c15))
        dprob = SciMLBase.DiscreteProblem(prob;
                                          dt = something(resolved_alg.dt, 1.0),
                                          hazard_mode = resolved_alg.hazard_mode === nothing ? :exp_survival : resolved_alg.hazard_mode,
                                          expand_erlang = resolved_alg.expand_erlang,
                                          approximate = resolved_alg.approximate,
                                          max_stages = resolved_alg.max_stages,
                                          force_counts = resolved_alg.force_counts,
                                          rng = cb_rng)
        kw_filtered = Base.structdiff(NamedTuple(kwargs), (rng = nothing,))
        return SciMLBase.solve(dprob, resolved_alg; saveat = saveat_eff, rng = cb_rng, kw_filtered...)
    elseif resolved_alg isa SellkeFinalSize
        throw(ArgumentError("`SellkeFinalSize()` is a time-free final-size query engine (ADR-002). Call `final_size(prob)` instead of trajectory `solve(prob, SellkeFinalSize())`."))
    else
        throw(ArgumentError("Unsupported solver algorithm `$(typeof(resolved_alg))` for `SellkeProblem`."))
    end
end

# Allow `final_size(prob::SellkeProblem; noise=..., seed=..., replicate=...)` directly!
function final_size(prob::SellkeProblem;
                    noise::Union{Nothing, AbstractSellkeNoise} = nothing,
                    seed::Union{Nothing, Integer} = nothing,
                    replicate::Union{Nothing, Integer} = nothing)
    _has_problem_flow(prob) &&
        throw(ArgumentError("`final_size(prob)` does not support `@flow` / `continuous_flow` models; simulate trajectories with `solve(prob, SellkeHybrid(...))`."))
    _has_problem_interventions(prob) &&
        throw(ArgumentError("`final_size(prob)` is time-free and does not support time-scheduled `interventions`; simulate trajectories with `solve(prob)` (or clear via `remake(prob; interventions = nothing)`)."))
    _has_infectivity_kernels(prob.report.structural.adapted) &&
        throw(ArgumentError("`final_size(prob)` does not support `@infectivity` age-of-infection kernels; simulate trajectories with `solve(prob, SellkeHybrid(...))` or `SellkeDiscrete(...)`."))
    _has_susceptibility_kernels(prob.report.structural.adapted) &&
        throw(ArgumentError("`final_size(prob)` does not support `@susceptibility` continuous waning immunity kernels; use `solve(prob, SellkeWaning())` or `waning_endemic_equilibrium`."))
    tape = if noise !== nothing
        noise
    elseif seed !== nothing || replicate !== nothing
        if seed === nothing && replicate !== nothing
            next_replicate(prob.noise, replicate)
        else
            SellkeNoise(seed === nothing ? _noise_seed(prob.noise) : (seed % UInt64),
                        replicate === nothing ? _noise_replicate(prob.noise) : (replicate % UInt64))
        end
    else
        prob.noise
    end
    return final_size(prob.report, prob.u0; noise = tape, initial_condition = prob.initial_condition,
                      check_embedded_interventions = false)
end

# SciMLBase.__solve forwarding so SciMLBase.EnsembleProblem works out of the box (2-arg and 3-arg)!
function SciMLBase.__solve(prob::SellkeProblem, alg = SellkeAuto(); kwargs...)
    return SciMLBase.solve(prob, alg; kwargs...)
end

function SciMLBase.__solve(eprob::SciMLBase.AbstractEnsembleProblem, alg::AbstractSellkeAlgorithm; kwargs...)
    return SciMLBase.__solve(eprob, alg, SciMLBase.EnsembleSerial(); kwargs...)
end

const _PDMP_BACKEND = Ref{Any}(nothing)

"""
    to_pdmp_problem(prob::SellkeProblem;
                    continuous_flow = nothing,
                    expand_erlang = false,
                    approximate = :none,
                    max_stages = 50,
                    force_counts = false,
                    phantom_rate = 0.0,
                    upper_bound = nothing)

Optional bridge hook specialized by `ext/SellkePDMPExt.jl` when
`PiecewiseDeterministicMarkovProcesses.jl` is loaded (ADR-007).
"""
function to_pdmp_problem(prob::SellkeProblem;
                         continuous_flow = nothing,
                         expand_erlang::Bool = false,
                         approximate::Symbol = :none,
                         max_stages::Int = 50,
                         force_counts::Bool = false,
                         phantom_rate::Real = 0.0,
                         upper_bound = nothing)
    fn = _PDMP_BACKEND[]
    if fn !== nothing
        return fn(prob;
                  continuous_flow = continuous_flow,
                  expand_erlang = expand_erlang,
                  approximate = approximate,
                  max_stages = max_stages,
                  force_counts = force_counts,
                  phantom_rate = Float64(phantom_rate),
                  upper_bound = upper_bound)
    end
    throw(ArgumentError("`to_pdmp_problem` requires `PiecewiseDeterministicMarkovProcesses.jl` to be loaded."))
end

# Supports both legacy 3-arg `(prob, i, repeat)` and SciMLBase v3.59+ 2-arg `(prob, ctx::EnsembleContext)`
function sellke_ensemble_prob_func(prob::SellkeProblem, i::Int, repeat::Int)
    rep_key = UInt64(i) + (UInt64(max(0, repeat - 1)) << 32)
    return SciMLBase.remake(prob; noise = next_replicate(prob.noise, rep_key))
end
function sellke_ensemble_prob_func(prob::SellkeProblem, ctx::SciMLBase.EnsembleContext)
    rep_offset = hasproperty(ctx, :repeat) ? UInt64(max(0, getproperty(ctx, :repeat) - 1)) : UInt64(0)
    rep_key = UInt64(ctx.sim_id) + (rep_offset << 32)
    return SciMLBase.remake(prob; noise = next_replicate(prob.noise, rep_key))
end

# Default EnsembleProblem(prob::SellkeProblem) automatically advances Philox4x64 replicates!
function SciMLBase.EnsembleProblem(prob::SellkeProblem;
                                   prob_func = sellke_ensemble_prob_func,
                                   output_func = SciMLBase.DEFAULT_OUTPUT_FUNC,
                                   reduction = SciMLBase.DEFAULT_REDUCTION,
                                   u_init = nothing,
                                   safetycopy::Bool = prob_func !== sellke_ensemble_prob_func)
    _prob_func = isdefined(SciMLBase, :prepare_function) ? SciMLBase.prepare_function(prob_func) : prob_func
    _output_func = isdefined(SciMLBase, :prepare_function) ? SciMLBase.prepare_function(output_func) : output_func
    _reduction = isdefined(SciMLBase, :prepare_function) ? SciMLBase.prepare_function(reduction) : reduction
    _u_init = isdefined(SciMLBase, :prepare_initial_state) ? SciMLBase.prepare_initial_state(u_init) : (u_init === nothing ? [] : u_init)
    return SciMLBase.EnsembleProblem(prob, _prob_func, _output_func, _reduction, _u_init, safetycopy)
end
