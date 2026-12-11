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
                  declared_normalizers = Vector{Int}[])

SciMLBase-compatible problem container for stochastic epidemic simulation in `Sellke.jl`.
Caches Pass-1 structural classification and validates Pass-2 parametric classification
(automatically re-validated whenever parameters change via `remake`).
"""
struct SellkeProblem{RS, U, P, T, R} <: SciMLBase.AbstractDEProblem
    system::RS
    u0::Vector{Int}
    u0map::U
    tspan::Tuple{Float64, Float64}
    p::P
    report::R
    equivalence::Symbol
    initial_condition::Any
    noise::SellkeNoise
    exit_grouping::Symbol
    counter_species::Vector{Symbol}
    declared_normalizers::Vector{Vector{Int}}
    allow_shed_species::Bool
    kwargs::T
end

function _validate_u0_vec(u0_raw, adapted::AdaptedSystem)::Vector{Int}
    u0 = if u0_raw isa AbstractVector{<:Real}
        all(x -> isfinite(Float64(x)) && isinteger(x) && x >= 0, u0_raw) ||
            throw(ArgumentError("Initial species counts must be non-negative integers; got $u0_raw."))
        Int.(u0_raw)
    else
        resolve_u0(adapted, u0_raw)
    end
    length(u0) == length(adapted.species) ||
        throw(ArgumentError("u0 length ($(length(u0))) does not match $(length(adapted.species)) species."))
    all(>=(0), u0) || throw(ArgumentError("Initial species counts must be non-negative integers."))
    return u0
end

function _merge_remake_params(prob::SellkeProblem, p_update)
    adapted = prob.report.structural.adapted
    if p_update isa Pair
        p_update = [p_update]
    end
    if p_update isa Dict{Any, Float64} && length(p_update) == length(adapted.parameters)
        return p_update
    end
    # Attempt direct full resolution first; if missing keys, merge onto existing param_values
    if p_update isa AbstractVector{<:Pair} || p_update isa AbstractDict || p_update isa Tuple{Vararg{Pair}}
        vmap = Catalyst.symmap_to_varmap(adapted.system, p_update)
        merged = copy(prob.report.param_values)
        for (k, v) in vmap
            (v isa Real && isfinite(Float64(v))) ||
                throw(AdapterError(["Parameter `$k` must be a finite real number; got `$v`."]))
            idx = _find_species_index(Symbolics.unwrap(k), adapted.parameters)
            if idx === nothing
                throw(AdapterError(["Unknown parameter `$k` supplied in `remake`."]))
            end
            merged[adapted.parameters[idx]] = Float64(v)
        end
        return merged
    end
    return p_update
end

function SellkeProblem(rn::ReactionSystem, u0map, tspan::Tuple{<:Real, <:Real}, pmap;
                       equivalence::Symbol = :counts,
                       initial_condition = :fresh,
                       noise::Union{Nothing, SellkeNoise} = nothing,
                       seed::Integer = 1,
                       replicate::Integer = 1,
                       exit_grouping::Symbol = :role,
                       counter_species::AbstractVector{Symbol} = Symbol[],
                       declared_normalizers::AbstractVector{<:AbstractVector{<:Integer}} = Vector{Int}[],
                       allow_shed_species::Bool = false,
                       kwargs...)
    adapted = adapt_reaction_system(rn)
    sc = classify_structure(adapted; counter_species = counter_species,
                            declared_normalizers = declared_normalizers)
    report = classify_params(sc, pmap; equivalence = equivalence,
                             allow_shed_species = allow_shed_species)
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
                         allow_shed_species, kwargs)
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
                          allow_shed_species = nothing)
    new_ic = initial_condition === nothing ? prob.initial_condition : initial_condition
    new_eq = equivalence === nothing ? prob.equivalence : equivalence
    new_shed = allow_shed_species === nothing ? prob.allow_shed_species : Bool(allow_shed_species)
    new_p_resolved = p === nothing ? prob.p : _merge_remake_params(prob, p)
    new_report = if p !== nothing || equivalence !== nothing || allow_shed_species !== nothing
        # Pass-2 revalidation reusing cached Pass-1 StructuralClassification (ADR-005)
        classify_params(prob.report.structural, new_p_resolved;
                        equivalence = new_eq, allow_shed_species = new_shed)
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
    new_u0map = u0 === nothing ? prob.u0map : u0
    new_u0 = u0 === nothing ? copy(prob.u0) : _validate_u0_vec(u0, adapted)
    validate_initial_history(new_ic, adapted, new_u0)
    new_tspan = tspan === nothing ? prob.tspan : (Float64(tspan[1]), Float64(tspan[2]))
    (isfinite(new_tspan[1]) && new_tspan[2] >= new_tspan[1]) ||
        throw(ArgumentError("Invalid tspan $new_tspan: requires finite tspan[1] and tspan[2] >= tspan[1]."))
    new_noise = if noise !== nothing
        noise
    elseif seed !== nothing || replicate !== nothing
        SellkeNoise(seed === nothing ? prob.noise.seed : (seed % UInt64),
                    replicate === nothing ? prob.noise.replicate : (replicate % UInt64))
    else
        prob.noise
    end
    new_grp = exit_grouping === nothing ? prob.exit_grouping : exit_grouping
    return SellkeProblem(prob.system, new_u0, new_u0map, new_tspan, new_p, new_report,
                         new_eq, new_ic, new_noise, new_grp,
                         prob.counter_species, prob.declared_normalizers,
                         new_shed, prob.kwargs)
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
    noise::SellkeNoise
    report::CompilationReport
    transmission_tree::Union{Nothing, TransmissionTree}
    hybrid_metadata::Union{Nothing, HybridMetadata}
    observation_mode::Symbol
end

SellkeSolution(t, u, prob, alg, retcode, species_names, events, n_events,
               rebase_count, min_margin, severity, final_pressure, noise, report, tree) =
    SellkeSolution(t, u, prob, alg, retcode, species_names, events, n_events,
                   rebase_count, min_margin, severity, final_pressure, noise, report, tree,
                   nothing, :full_events)

SellkeSolution(t, u, prob, alg, retcode, species_names, events, n_events,
               rebase_count, min_margin, severity, final_pressure, noise, report, tree, hmeta) =
    SellkeSolution(t, u, prob, alg, retcode, species_names, events, n_events,
                   rebase_count, min_margin, severity, final_pressure, noise, report, tree,
                   hmeta, :full_events)

# Right-continuous piecewise-constant evaluation sol(t)
function (sol::SellkeSolution)(t_query::Real)
    isempty(sol.t) && error("Empty SellkeSolution.")
    tq = Float64(t_query)
    if tq < sol.t[1]
        throw(DomainError(tq, "Query time $tq precedes simulation start $(sol.t[1])."))
    end
    t_end = sol.prob.tspan[2]
    if isfinite(t_end) && tq > t_end + 1e-12
        throw(DomainError(tq, "Query time $tq exceeds simulation horizon $t_end."))
    end
    idx = searchsortedlast(sol.t, tq)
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
    idx = _find_species_index(Symbolics.unwrap(sym), adapted.species)
    idx !== nothing && return idx
    sname = _species_symbol(sym)
    sidx = findfirst(==(sname), sol.species_names)
    sidx !== nothing && return sidx
    throw(KeyError(sym))
end

function Base.getindex(sol::SellkeSolution, name::Symbol)
    idx = _resolve_sol_species_index(sol, name)
    return [state[idx] for state in sol.u]
end

function Base.getindex(sol::SellkeSolution, syms::AbstractVector)
    idxs = Int[_resolve_sol_species_index(sol, s) for s in syms]
    return [Int[state[i] for i in idxs] for state in sol.u]
end

function Base.getindex(sol::SellkeSolution, sym)
    idx = _resolve_sol_species_index(sol, sym)
    return [state[idx] for state in sol.u]
end

Base.length(sol::SellkeSolution) = length(sol.t)

# SymbolicIndexingInterface traits on SellkeProblem & SellkeSolution
SymbolicIndexingInterface.symbolic_container(prob::SellkeProblem) = prob.report.structural.adapted.system
SymbolicIndexingInterface.symbolic_container(sol::SellkeSolution) = sol.report.structural.adapted.system
SymbolicIndexingInterface.state_values(sol::SellkeSolution) = sol.u
SymbolicIndexingInterface.current_time(sol::SellkeSolution) = sol.t
SymbolicIndexingInterface.parameter_values(sol::SellkeSolution) = sol.prob.p
SymbolicIndexingInterface.parameter_values(prob::SellkeProblem) = prob.p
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

function _select_auto_alg(report::CompilationReport)
    adapted = report.structural.adapted
    if !adapted.is_autonomous || any(rx -> rx.time_dependent, adapted.reactions) || _has_infectivity_kernels(adapted)
        return SellkeHybrid(CalendarTimeInversion())
    elseif report.level === :final_size || report.level === :trajectory
        return SellkeIndividual()
    elseif report.level === :rtc
        return SellkeRTC()
    else
        throw(ArgumentError("Cannot solve `:unsupported` model under contract `:$(report.equivalence)`: $(join(report.reasons, "; "))"))
    end
end

function SciMLBase.solve(prob::SellkeProblem, alg = SellkeAuto();
                         saveat = nothing,
                         save_events = nothing,
                         save_transmission_tree = nothing,
                         maxevents = nothing,
                         noise::Union{Nothing, SellkeNoise} = nothing,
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

    resolved_alg = (alg === nothing || alg isa SellkeAuto) ? _select_auto_alg(prob.report) : alg
    tape = if noise !== nothing
        noise
    elseif seed !== nothing || replicate !== nothing
        SellkeNoise(seed === nothing ? prob.noise.seed : (seed % UInt64),
                    replicate === nothing ? prob.noise.replicate : (replicate % UInt64))
    else
        prob.noise
    end

    # Reject unknown keywords on native Sellke algorithms (prevent silent typo swallowing)
    if !(resolved_alg isa SellkeChainBinomial) && !isempty(kwargs)
        bad = join(string.(keys(kwargs)), ", ")
        throw(ArgumentError("Unknown keyword argument(s) for `$(typeof(resolved_alg))`: $bad."))
    end

    if resolved_alg isa SellkeIndividual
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
        res = _simulate_hybrid(prob.report, prob.u0, prob.tspan, resolved_alg;
                               noise = tape, saveat = saveat_eff, save_events = save_events_eff,
                               maxevents = maxevents_eff,
                               initial_condition = prob.initial_condition,
                               exit_grouping = prob.exit_grouping)
        return SellkeSolution(res.t, res.u, prob, resolved_alg, res.retcode,
                              prob.report.structural.adapted.species_names,
                              res.events, res.n_events, res.rebase_count, res.min_margin,
                              res.severity, res.final_pressure, tape, prob.report,
                              nothing, res.hybrid_metadata, obs_mode)
    elseif resolved_alg isa SellkeNetwork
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
        res = _simulate_discrete(prob.report, prob.u0, prob.tspan, resolved_alg;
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
    elseif resolved_alg isa SellkeRTC
        save_tree_eff &&
            throw(ArgumentError("`save_transmission_tree = true` requires `SellkeIndividual()`, not `SellkeRTC()`."))
        rtc_sol = simulate_rtc(prob.report, prob.u0, prob.tspan;
                               tape = tape, saveat = saveat_eff, save_events = save_events_eff,
                               maxevents = maxevents_eff)
        rc = rtc_sol.retcode === :Success ? SciMLBase.ReturnCode.Success : SciMLBase.ReturnCode.MaxIters
        return SellkeSolution(rtc_sol.t, rtc_sol.u, prob, resolved_alg, rc,
                              rtc_sol.species_names, rtc_sol.events, rtc_sol.n_events,
                              0, Inf, Dict{Symbol, Float64}(), Dict{Symbol, Float64}(),
                              tape, prob.report, nothing, nothing, obs_mode)
    elseif resolved_alg isa SellkeChainBinomial
        save_tree_eff &&
            throw(ArgumentError("`save_transmission_tree = true` is not supported on aggregate `SellkeChainBinomial()`; use `SellkeDiscrete()` or `SellkeIndividual()`."))
        dprob = SciMLBase.DiscreteProblem(prob;
                                          dt = something(resolved_alg.dt, 1.0),
                                          hazard_mode = resolved_alg.hazard_mode,
                                          expand_erlang = resolved_alg.expand_erlang,
                                          approximate = resolved_alg.approximate,
                                          max_stages = resolved_alg.max_stages,
                                          force_counts = resolved_alg.force_counts)
        cb_rng = get(kwargs, :rng, Random.Xoshiro(tape.seed ⊻ (tape.replicate * 0x9e3779b97f4a7c15)))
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
                    noise::Union{Nothing, SellkeNoise} = nothing,
                    seed::Union{Nothing, Integer} = nothing,
                    replicate::Union{Nothing, Integer} = nothing)
    tape = if noise !== nothing
        noise
    elseif seed !== nothing || replicate !== nothing
        SellkeNoise(seed === nothing ? prob.noise.seed : (seed % UInt64),
                    replicate === nothing ? prob.noise.replicate : (replicate % UInt64))
    else
        prob.noise
    end
    return final_size(prob.report, prob.u0; noise = tape, initial_condition = prob.initial_condition)
end

# SciMLBase.__solve forwarding so SciMLBase.EnsembleProblem works out of the box!
function SciMLBase.__solve(prob::SellkeProblem, alg = SellkeAuto(); kwargs...)
    return SciMLBase.solve(prob, alg; kwargs...)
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
