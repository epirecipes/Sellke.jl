"""
    AdapterError <: Exception

Structured error thrown by `adapt_reaction_system` when a Catalyst `ReactionSystem`
violates global pure-jump preconditions (`L1.0`), has invalid boundary propensities,
or contains unsupported constructs.
"""
struct AdapterError <: Exception
    reasons::Vector{String}
end

function Base.showerror(io::IO, err::AdapterError)
    println(io, "Sellke AdapterError: ReactionSystem rejected with $(length(err.reasons)) issue(s):")
    for (i, r) in enumerate(err.reasons)
        println(io, "  [$i] ", r)
    end
end

"""
    AdaptedReaction

Canonical, version-isolated representation of a single Catalyst `Reaction` extracted
using Catalyst's exact stochastic propensity (`jumpratelaw`).
"""
struct AdaptedReaction
    id::Symbol
    index::Int
    substrates::Vector{Pair{Int, Int}}
    products::Vector{Pair{Int, Int}}
    net::Vector{Pair{Int, Int}}
    catalysts::Vector{Pair{Int, Int}}
    only_use_rate::Bool
    is_massaction::Bool
    propensity_expr::Any
    rate_expr::Any
    dependencies::Vector{Int}
    time_dependent::Bool
    misc::Any
end

"""
    AdaptedSystem

Canonical, version-isolated representation of a flattened Catalyst `ReactionSystem`
produced by `adapt_reaction_system`.
"""
struct AdaptedSystem
    system::ReactionSystem
    iv::Any
    species::Vector{Any}
    species_names::Vector{Symbol}
    parameters::Vector{Any}
    parameter_names::Vector{Symbol}
    combinatoric_ratelaws::Bool
    reactions::Vector{AdaptedReaction}
    conservation_laws::Matrix{Int}
    is_autonomous::Bool
    system_metadata::Union{Nothing, SellkeSystemMetadata}
end

"""
    CompiledPropensities{F}

Immutable, parameter-bound stochastic propensity evaluator compiled from an `AdaptedSystem`.
"""
struct CompiledPropensities{F}
    adapted::AdaptedSystem
    param_values::Dict{Any, Float64}
    eval!::F
end

function (cp::CompiledPropensities)(out::AbstractVector{<:Real}, u::AbstractVector{<:Real}, t::Real)
    cp.eval!(out, u, t)
    return out
end

function (cp::CompiledPropensities)(u::AbstractVector{<:Real}, t::Real)
    out = Vector{Float64}(undef, length(cp.adapted.reactions))
    cp.eval!(out, u, t)
    return out
end

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

function _species_symbol(s)
    str = string(s)
    # Strip trailing `(t)` or `(...)` independent variable suffix while keeping namespaces (e.g., `sub₊S`)
    idx = findlast('(', str)
    base = idx === nothing ? str : str[1:(idx - 1)]
    return Symbol(base)
end

function _find_species_index(s, sps)
    for (i, sp) in enumerate(sps)
        if isequal(s, sp)
            return i
        end
    end
    return nothing
end

function _is_symbolically_zero(expr)
    v = Symbolics.unwrap(expr)
    if v isa Number
        return iszero(v)
    end
    if Symbolics.SymbolicUtils.isconst(v)
        c = Symbolics.SymbolicUtils.unwrap_const(v)
        return c isa Number && iszero(c)
    end
    if isequal(v, 0) || isequal(v, 0.0)
        return true
    end
    try
        s = Symbolics.unwrap(Symbolics.simplify(Symbolics.expand(expr)))
        if s isa Number
            return iszero(s)
        end
        if Symbolics.SymbolicUtils.isconst(s)
            c = Symbolics.SymbolicUtils.unwrap_const(s)
            return c isa Number && iszero(c)
        end
        return isequal(s, 0) || isequal(s, 0.0)
    catch
        return false
    end
end

"""
Verify symbolically that `propensity_expr` vanishes at every forbidden integer count
`k ∈ 0:(stoich - 1)` for every consumed substrate (`net < 0`) and required substrate
(`substoich > 0`). Catches ill-defined `only_use_rate` channels that stay positive at
zero source count and would drive counts negative.
"""
function _check_boundary_vanishing!(reasons::Vector{String}, rx_label::String,
                                    prop_expr, substrates::Vector{Pair{Int, Int}},
                                    sps::Vector{Any}, only_use_rate::Bool)
    for (sp_idx, stoich) in substrates
        sp = sps[sp_idx]
        for k in 0:(stoich - 1)
            sub_val = Symbolics.substitute(prop_expr, Dict(sp => k))
            if !_is_symbolically_zero(sub_val)
                kind = only_use_rate ? "only_use_rate (`=>`)" : "reaction"
                push!(reasons,
                    "Boundary feasibility violation in $rx_label ($kind): propensity does not " *
                    "symbolically vanish when $(sp) = $k (required substrate stoichiometry = $stoich; " *
                    "evaluated to `$sub_val`).")
                break
            end
        end
    end
end

"""
    adapt_reaction_system(rn::ReactionSystem) -> AdaptedSystem

Versioned Catalyst adapter isolating all upstream Catalyst/ModelingToolkitBase accessors.

Performs:
1. Flattening of hierarchical subsystems (`Catalyst.flatten`).
2. Complete `L1.0` global pure-jump precondition validation (collecting all failures).
3. Extraction of exact stochastic propensities via `Catalyst.jumpratelaw` respecting
   `Catalyst.get_combinatoric_ratelaws(rn)` and `rx.only_use_rate`.
4. Symbolic boundary-vanishing verification for every required substrate (`0:(stoich - 1)`).
5. Normalization of species, parameter, stoichiometry, catalyst, and dependency tables.

Throws `AdapterError` with all collected reasons if any check fails.
"""
function adapt_reaction_system(rn::ReactionSystem)
    reasons = String[]

    # Preserve system-level metadata before flatten if present
    sys_meta = get_sellke_metadata(rn)
    flat = isempty(ModelingToolkitBase.get_systems(rn)) ? rn : Catalyst.flatten(rn)
    if sys_meta === nothing
        sys_meta = get_sellke_metadata(flat)
    end

    # --- L1.0 Global preconditions (collect ALL failures) ---
    if Catalyst.isspatial(flat)
        push!(reasons, "L1.0: spatial ReactionSystems are not supported by the pure-jump adapter.")
    end
    nonrxs = Catalyst.nonreactions(flat)
    if !isempty(nonrxs)
        push!(reasons, "L1.0: system contains $(length(nonrxs)) non-reaction equation(s); pure-jump adapter requires reaction-only systems.")
    end
    if !isempty(ModelingToolkitBase.continuous_events(flat))
        push!(reasons, "L1.0: continuous_events are not supported by the pure-jump adapter.")
    end
    if !isempty(ModelingToolkitBase.discrete_events(flat))
        push!(reasons, "L1.0: discrete_events are not supported by the pure-jump adapter.")
    end
    if !isempty(ModelingToolkitBase.jumps(flat))
        push!(reasons, "L1.0: extra ModelingToolkit jumps are not supported by the pure-jump adapter.")
    end
    if !isempty(ModelingToolkitBase.brownians(flat))
        push!(reasons, "L1.0: Brownian noise variables are not supported by the pure-jump adapter.")
    end
    if !isempty(getfield(flat, :poissonians))
        push!(reasons, "L1.0: Poissonian noise variables are not supported by the pure-jump adapter.")
    end

    sps = Any[s for s in Catalyst.species(flat)]
    ps  = Any[p for p in Catalyst.parameters(flat)]
    iv  = Catalyst.get_iv(flat)
    comb = Catalyst.get_combinatoric_ratelaws(flat)
    rxs = Catalyst.reactions(flat)

    # Check constant / boundary-condition species
    for s in sps
        if Catalyst.isconstant(s)
            push!(reasons, "L1.0: constant species `$s` is not supported (convert to a parameter explicitly).")
        end
        if Catalyst.isbc(s)
            push!(reasons, "L1.0: boundary-condition species `$s` is not supported.")
        end
    end

    adapted_rxs = AdaptedReaction[]
    for (idx, rx) in enumerate(rxs)
        rx_label = "reaction #$idx (`$rx`)"

        # Integer stoichiometry check
        bad_stoich = false
        for st in rx.substoich
            if !(st isa Integer) || st <= 0
                push!(reasons, "L1.0: non-positive or non-integer substrate stoichiometry `$st` in $rx_label.")
                bad_stoich = true
            end
        end
        for st in rx.prodstoich
            if !(st isa Integer) || st <= 0
                push!(reasons, "L1.0: non-positive or non-integer product stoichiometry `$st` in $rx_label.")
                bad_stoich = true
            end
        end
        bad_stoich && continue

        # Map substrates, products, net stoichiometry
        subs = Pair{Int, Int}[]
        sub_map = Dict{Int, Int}()
        for (s, st) in zip(rx.substrates, rx.substoich)
            si = _find_species_index(s, sps)
            if si === nothing
                push!(reasons, "L1.0: substrate `$s` in $rx_label is not in `species(rn)`.")
                bad_stoich = true
                continue
            end
            sub_map[si] = get(sub_map, si, 0) + Int(st)
        end
        for si in sort!(collect(keys(sub_map)))
            push!(subs, si => sub_map[si])
        end

        prods = Pair{Int, Int}[]
        prod_map = Dict{Int, Int}()
        for (s, st) in zip(rx.products, rx.prodstoich)
            si = _find_species_index(s, sps)
            if si === nothing
                push!(reasons, "L1.0: product `$s` in $rx_label is not in `species(rn)`.")
                bad_stoich = true
                continue
            end
            prod_map[si] = get(prod_map, si, 0) + Int(st)
        end
        for si in sort!(collect(keys(prod_map)))
            push!(prods, si => prod_map[si])
        end
        bad_stoich && continue

        net = Pair{Int, Int}[]
        net_map = Dict{Int, Int}()
        for (s, dn) in rx.netstoich
            if !(dn isa Integer)
                push!(reasons, "L1.0: non-integer net stoichiometry `$dn` in $rx_label.")
                bad_stoich = true
                continue
            end
            si = _find_species_index(s, sps)
            if si === nothing
                push!(reasons, "L1.0: net-stoichiometry species `$s` in $rx_label is not in `species(rn)`.")
                bad_stoich = true
                continue
            end
            Int(dn) != 0 && (net_map[si] = Int(dn))
        end
        for si in sort!(collect(keys(net_map)))
            push!(net, si => net_map[si])
        end
        bad_stoich && continue

        # Catalysts: substrate multiplicity beyond what is net-consumed
        cats = Pair{Int, Int}[]
        for (si, st) in subs
            consumed = max(0, -get(net_map, si, 0))
            cat_mult = st - consumed
            cat_mult > 0 && push!(cats, si => cat_mult)
        end

        # Exact stochastic propensity via Catalyst.jumpratelaw
        prop_expr = Catalyst.jumpratelaw(rx; combinatoric_ratelaw = comb)

        # Unified symbolic boundary-vanishing verification
        _check_boundary_vanishing!(reasons, rx_label, prop_expr, subs, sps, rx.only_use_rate)

        # Dependencies and explicit time dependence
        vars = Symbolics.get_variables(prop_expr)
        dep_indices = Int[]
        for (si, sp) in enumerate(sps)
            if any(v -> isequal(v, sp), vars)
                push!(dep_indices, si)
            end
        end
        tdep = any(v -> isequal(v, iv), vars)

        misc_val = Catalyst.hasmisc(rx) ? Catalyst.getmisc(rx) : nothing
        rx_id = Symbol(:rx_, idx)

        push!(adapted_rxs, AdaptedReaction(
            rx_id,
            idx,
            subs,
            prods,
            net,
            cats,
            rx.only_use_rate,
            Catalyst.ismassaction(rx, flat),
            prop_expr,
            rx.rate,
            dep_indices,
            tdep,
            misc_val,
        ))
    end

    if !isempty(reasons)
        throw(AdapterError(reasons))
    end

    sp_names = [_species_symbol(s) for s in sps]
    p_names  = [Symbol(string(p)) for p in ps]
    claws = Catalyst.conservationlaws(flat)

    return AdaptedSystem(
        flat,
        iv,
        sps,
        sp_names,
        ps,
        p_names,
        comb,
        adapted_rxs,
        Matrix{Int}(claws),
        Catalyst.isautonomous(flat),
        sys_meta,
    )
end

"""
    resolve_parameters(adapted::AdaptedSystem, pmap) -> Dict{Any, Float64}

Resolves a user parameter mapping (vector of `Pair`s, `Dict`, or `Tuple` of `Pair`s)
using `Catalyst.symmap_to_varmap` and validates that all system parameters are bound
to finite `Float64` values.
"""
function resolve_parameters(adapted::AdaptedSystem, pmap)
    vmap = Catalyst.symmap_to_varmap(adapted.system, pmap)
    pdict = Dict{Any, Float64}()
    for (k, v) in vmap
        if !(v isa Real) || !isfinite(Float64(v))
            throw(AdapterError(["Parameter `$k` must be a finite real number; got `$v`."]))
        end
        # Match unwrapped BasicSymbolic key in adapted.parameters
        matched = false
        for p in adapted.parameters
            if isequal(Symbolics.unwrap(k), Symbolics.unwrap(p))
                pdict[p] = Float64(v)
                matched = true
                break
            end
        end
        if !matched
            throw(AdapterError(["Unknown parameter `$k` supplied to `resolve_parameters`."]))
        end
    end
    missing_ps = [p for p in adapted.parameters if !haskey(pdict, p)]
    if !isempty(missing_ps)
        throw(AdapterError(["Missing parameter value(s): $(join(string.(missing_ps), ", "))."]))
    end
    return pdict
end

"""
    resolve_u0(adapted::AdaptedSystem, u0map) -> Vector{Int}

Resolves initial species counts to an integer vector aligned with `adapted.species`,
validating non-negativity and integer values.
"""
function resolve_u0(adapted::AdaptedSystem, u0map)
    vmap = Catalyst.symmap_to_varmap(adapted.system, u0map)
    udict = Dict{Int, Int}()
    for (k, v) in vmap
        if !(v isa Integer) || v < 0
            throw(AdapterError(["Initial count for `$k` must be a non-negative integer; got `$v`."]))
        end
        si = _find_species_index(Symbolics.unwrap(k), adapted.species)
        if si === nothing
            throw(AdapterError(["Unknown species `$k` supplied in `u0`."]))
        end
        udict[si] = Int(v)
    end
    missing_sp = [adapted.species[i] for i in eachindex(adapted.species) if !haskey(udict, i)]
    if !isempty(missing_sp)
        throw(AdapterError(["Missing initial condition(s) for species: $(join(string.(missing_sp), ", "))."]))
    end
    return [udict[i] for i in eachindex(adapted.species)]
end

"""
    compile_propensities(adapted::AdaptedSystem, pmap) -> CompiledPropensities

Substitutes bound parameter values into every `AdaptedReaction.propensity_expr` and
compiles an in-place numeric propensity evaluator `eval!(out, u, t)`.
"""
function compile_propensities(adapted::AdaptedSystem, pmap)
    pdict = resolve_parameters(adapted, pmap)
    sub_exprs = [Symbolics.substitute(rx.propensity_expr, pdict) for rx in adapted.reactions]
    # Build in-place RuntimeGeneratedFunction: (out, u, t) -> nothing
    _, eval! = Symbolics.build_function(
        sub_exprs,
        adapted.species,
        adapted.iv;
        expression = Val(false),
    )
    return CompiledPropensities(adapted, pdict, eval!)
end
