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
    kwargs::T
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
    validate_initial_condition(initial_condition)
    adapted = adapt_reaction_system(rn)
    sc = classify_structure(adapted; counter_species = counter_species,
                            declared_normalizers = declared_normalizers)
    report = classify_params(sc, pmap; equivalence = equivalence,
                             allow_shed_species = allow_shed_species)
    u0 = u0map isa AbstractVector{<:Integer} ? Int.(u0map) : resolve_u0(adapted, u0map)
    ts = (Float64(tspan[1]), Float64(tspan[2]))
    tape = noise === nothing ? SellkeNoise(seed, replicate) : noise
    norm_vecs = [Int.(v) for v in declared_normalizers]
    return SellkeProblem(rn, u0, u0map, ts, pmap, report, equivalence,
                         initial_condition, tape, exit_grouping,
                         collect(Symbol, counter_species), norm_vecs, kwargs)
end

"""
    SciMLBase.remake(prob::SellkeProblem; u0=..., tspan=..., p=...,
                     noise=..., seed=..., replicate=..., equivalence=...,
                     initial_condition=..., exit_grouping=...)

Rebuild a `SellkeProblem`, reusing the cached Pass-1 `StructuralClassification` and
re-running Pass-2 parametric classification (`classify_params`) whenever `p` or
`equivalence` changes (ADR-005 `remake` revalidation!).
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
                          exit_grouping = nothing)
    new_ic = initial_condition === nothing ? prob.initial_condition : initial_condition
    validate_initial_condition(new_ic)
    new_eq = equivalence === nothing ? prob.equivalence : equivalence
    new_p = p === nothing ? prob.p : p
    new_report = if p !== nothing || equivalence !== nothing
        # Pass-2 revalidation reusing cached Pass-1 StructuralClassification (ADR-005)
        classify_params(prob.report.structural, new_p; equivalence = new_eq)
    else
        prob.report
    end
    adapted = new_report.structural.adapted
    new_u0map = u0 === nothing ? prob.u0map : u0
    new_u0 = u0 === nothing ? copy(prob.u0) :
             (u0 isa AbstractVector{<:Integer} ? Int.(u0) : resolve_u0(adapted, u0))
    new_tspan = tspan === nothing ? prob.tspan : (Float64(tspan[1]), Float64(tspan[2]))
    new_noise = if noise !== nothing
        noise
    elseif seed !== nothing || replicate !== nothing
        SellkeNoise(seed === nothing ? prob.noise.seed : UInt64(seed),
                    replicate === nothing ? prob.noise.replicate : UInt64(replicate))
    else
        prob.noise
    end
    new_grp = exit_grouping === nothing ? prob.exit_grouping : exit_grouping
    return SellkeProblem(prob.system, new_u0, new_u0map, new_tspan, new_p, new_report,
                         new_eq, new_ic, new_noise, new_grp,
                         prob.counter_species, prob.declared_normalizers, prob.kwargs)
end

# ---------------------------------------------------------------------------
# SellkeSolution & SymbolicIndexingInterface
# ---------------------------------------------------------------------------

"""
    SellkeSolution

SciMLBase-compatible right-continuous step trajectory solution returned by `solve(prob, alg)`.
Supports `sol[:S]`, `sol[S]` (symbolic indexing), piecewise-constant `sol(t)`,
`sol.retcode`, `sol.events`, `sol.rebase_count`, `sol.min_margin`, and Plots recipes.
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
end

SellkeSolution(t, u, prob, alg, retcode, species_names, events, n_events,
               rebase_count, min_margin, severity, final_pressure, noise, report, tree) =
    SellkeSolution(t, u, prob, alg, retcode, species_names, events, n_events,
                   rebase_count, min_margin, severity, final_pressure, noise, report, tree, nothing)

# Right-continuous piecewise-constant evaluation sol(t)
function (sol::SellkeSolution)(t_query::Real)
    isempty(sol.t) && error("Empty SellkeSolution.")
    tq = Float64(t_query)
    if tq < sol.t[1]
        throw(DomainError(tq, "Query time $tq precedes simulation start $(sol.t[1])."))
    end
    idx = searchsortedlast(sol.t, tq)
    return copy(sol.u[idx])
end

function (sol::SellkeSolution)(t_queries::AbstractVector{<:Real})
    return [sol(tq) for tq in t_queries]
end

# Indexing by Symbol, Int, or symbolic species variable (SymbolicIndexingInterface)
Base.getindex(sol::SellkeSolution) = sol
function Base.getindex(sol::SellkeSolution, idx::Int)
    return sol.u[idx]
end

function Base.getindex(sol::SellkeSolution, name::Symbol)
    idx = findfirst(==(name), sol.species_names)
    idx === nothing && throw(KeyError(name))
    return [state[idx] for state in sol.u]
end

function Base.getindex(sol::SellkeSolution, sym)
    # Handle Catalyst/Symbolics species variable (e.g., `sol[rn.S]` or `sol[S]`)
    adapted = sol.report.structural.adapted
    idx = _find_species_index(sym, adapted.species)
    if idx !== nothing
        return [state[idx] for state in sol.u]
    end
    sname = _species_symbol(sym)
    sidx = findfirst(==(sname), sol.species_names)
    sidx !== nothing && return [state[sidx] for state in sol.u]
    throw(KeyError(sym))
end

Base.length(sol::SellkeSolution) = length(sol.t)

# SymbolicIndexingInterface traits on SellkeProblem & SellkeSolution
SymbolicIndexingInterface.symbolic_container(prob::SellkeProblem) = prob.system
SymbolicIndexingInterface.symbolic_container(sol::SellkeSolution) = sol.prob.system
SymbolicIndexingInterface.state_values(sol::SellkeSolution) = sol.u
SymbolicIndexingInterface.current_time(sol::SellkeSolution) = sol.t
SymbolicIndexingInterface.parameter_values(sol::SellkeSolution) = sol.prob.p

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
                         save_events::Bool = false,
                         save_transmission_tree::Bool = false,
                         maxevents::Int = 10_000_000,
                         noise::Union{Nothing, SellkeNoise} = nothing,
                         seed::Union{Nothing, Integer} = nothing,
                         replicate::Union{Nothing, Integer} = nothing,
                         kwargs...)
    resolved_alg = (alg === nothing || alg isa SellkeAuto) ? _select_auto_alg(prob.report) : alg
    tape = if noise !== nothing
        noise
    elseif seed !== nothing || replicate !== nothing
        SellkeNoise(seed === nothing ? prob.noise.seed : UInt64(seed),
                    replicate === nothing ? prob.noise.replicate : UInt64(replicate))
    else
        prob.noise
    end

    if resolved_alg isa SellkeIndividual
        res = _simulate_individual(prob.report, prob.u0, prob.tspan, resolved_alg;
                                   noise = tape, saveat = saveat, save_events = save_events,
                                   save_transmission_tree = save_transmission_tree,
                                   maxevents = maxevents,
                                   initial_condition = prob.initial_condition,
                                   exit_grouping = prob.exit_grouping)
        return SellkeSolution(res.t, res.u, prob, resolved_alg, res.retcode,
                              prob.report.structural.adapted.species_names,
                              res.events, res.n_events, res.rebase_count, res.min_margin,
                              res.severity, res.final_pressure, tape, prob.report,
                              res.transmission_tree)
    elseif resolved_alg isa SellkeOrderStat
        save_transmission_tree &&
            throw(ArgumentError("`save_transmission_tree = true` requires `SellkeIndividual()`, not count-only `SellkeOrderStat()`."))
        res = _simulate_order_stat(prob.report, prob.u0, prob.tspan, resolved_alg;
                                   noise = tape, saveat = saveat, save_events = save_events,
                                   maxevents = maxevents,
                                   initial_condition = prob.initial_condition,
                                   exit_grouping = prob.exit_grouping)
        return SellkeSolution(res.t, res.u, prob, resolved_alg, res.retcode,
                              prob.report.structural.adapted.species_names,
                              res.events, res.n_events, res.rebase_count, res.min_margin,
                              res.severity, res.final_pressure, tape, prob.report, nothing)
    elseif resolved_alg isa SellkeHybrid
        save_transmission_tree &&
            throw(ArgumentError("`save_transmission_tree = true` is not yet supported on `SellkeHybrid`; use `SellkeIndividual()`."))
        res = _simulate_hybrid(prob.report, prob.u0, prob.tspan, resolved_alg;
                               noise = tape, saveat = saveat, save_events = save_events,
                               maxevents = maxevents,
                               initial_condition = prob.initial_condition,
                               exit_grouping = prob.exit_grouping)
        return SellkeSolution(res.t, res.u, prob, resolved_alg, res.retcode,
                              prob.report.structural.adapted.species_names,
                              res.events, res.n_events, res.rebase_count, res.min_margin,
                              res.severity, res.final_pressure, tape, prob.report,
                              nothing, res.hybrid_metadata)
    elseif resolved_alg isa SellkeNetwork
        res = _simulate_network(prob.report, prob.u0, prob.tspan, resolved_alg;
                                noise = tape, saveat = saveat, save_events = save_events,
                                save_transmission_tree = save_transmission_tree,
                                maxevents = maxevents,
                                initial_condition = prob.initial_condition)
        return SellkeSolution(res.t, res.u, prob, resolved_alg, res.retcode,
                              prob.report.structural.adapted.species_names,
                              res.events, res.n_events, res.rebase_count, res.min_margin,
                              res.severity, res.final_pressure, tape, prob.report,
                              res.transmission_tree, nothing)
    elseif resolved_alg isa SellkeDiscrete
        res = _simulate_discrete(prob.report, prob.u0, prob.tspan, resolved_alg;
                                 noise = tape, saveat = saveat, save_events = save_events,
                                 save_transmission_tree = save_transmission_tree,
                                 maxevents = maxevents,
                                 initial_condition = prob.initial_condition,
                                 exit_grouping = prob.exit_grouping)
        return SellkeSolution(res.t, res.u, prob, resolved_alg, res.retcode,
                              prob.report.structural.adapted.species_names,
                              res.events, res.n_events, res.rebase_count, res.min_margin,
                              res.severity, res.final_pressure, tape, prob.report,
                              res.transmission_tree, nothing)
    elseif resolved_alg isa SellkeRTC
        save_transmission_tree &&
            throw(ArgumentError("`save_transmission_tree = true` requires `SellkeIndividual()`, not `SellkeRTC()`."))
        rtc_sol = simulate_rtc(prob.report, prob.u0, prob.tspan;
                               tape = tape, saveat = saveat, save_events = save_events,
                               maxevents = maxevents)
        rc = rtc_sol.retcode === :Success ? SciMLBase.ReturnCode.Success : SciMLBase.ReturnCode.MaxIters
        return SellkeSolution(rtc_sol.t, rtc_sol.u, prob, resolved_alg, rc,
                              rtc_sol.species_names, rtc_sol.events, rtc_sol.n_events,
                              0, Inf, Dict{Symbol, Float64}(), Dict{Symbol, Float64}(),
                              tape, prob.report, nothing)
    elseif resolved_alg isa SellkeChainBinomial
        save_transmission_tree &&
            throw(ArgumentError("`save_transmission_tree = true` is not supported on aggregate `SellkeChainBinomial()`; use `SellkeDiscrete()` or `SellkeIndividual()`."))
        dprob = SciMLBase.DiscreteProblem(prob;
                                          dt = something(resolved_alg.dt, 1.0),
                                          hazard_mode = resolved_alg.hazard_mode,
                                          expand_erlang = resolved_alg.expand_erlang,
                                          approximate = resolved_alg.approximate,
                                          max_stages = resolved_alg.max_stages,
                                          force_counts = resolved_alg.force_counts)
        return SciMLBase.solve(dprob, resolved_alg; saveat = saveat, kwargs...)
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
        SellkeNoise(seed === nothing ? prob.noise.seed : UInt64(seed),
                    replicate === nothing ? prob.noise.replicate : UInt64(replicate))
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
                    phantom_rate = 0.0)

Optional bridge hook specialized by `ext/SellkePDMPExt.jl` when
`PiecewiseDeterministicMarkovProcesses.jl` is loaded (ADR-007).
"""
function to_pdmp_problem(prob::SellkeProblem;
                         continuous_flow = nothing,
                         expand_erlang::Bool = false,
                         approximate::Symbol = :none,
                         max_stages::Int = 50,
                         force_counts::Bool = false,
                         phantom_rate::Real = 0.0)
    fn = _PDMP_BACKEND[]
    if fn !== nothing
        return fn(prob;
                  continuous_flow = continuous_flow,
                  expand_erlang = expand_erlang,
                  approximate = approximate,
                  max_stages = max_stages,
                  force_counts = force_counts,
                  phantom_rate = Float64(phantom_rate))
    end
    throw(ArgumentError("`to_pdmp_problem` requires `PiecewiseDeterministicMarkovProcesses.jl` to be loaded."))
end
# Supports both legacy 3-arg `(prob, i, repeat)` and SciMLBase v3.59+ 2-arg `(prob, ctx::EnsembleContext)`
function sellke_ensemble_prob_func(prob::SellkeProblem, i::Int, repeat::Int)
    return SciMLBase.remake(prob; noise = next_replicate(prob.noise, i))
end
function sellke_ensemble_prob_func(prob::SellkeProblem, ctx::SciMLBase.EnsembleContext)
    return SciMLBase.remake(prob; noise = next_replicate(prob.noise, ctx.sim_id))
end
