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

mutable struct _AdaptedRGFCache
    lock::ReentrantLock
    prop_rgf!::Any
    has_params::Bool
    hazard_rgfs::Dict{Vector{Int}, Any}
end

_AdaptedRGFCache() = _AdaptedRGFCache(ReentrantLock(), nothing, true, Dict{Vector{Int}, Any}())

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
    _rgf_cache::_AdaptedRGFCache
end

AdaptedSystem(system, iv, species, species_names, parameters, parameter_names,
              combinatoric_ratelaws, reactions, conservation_laws, is_autonomous,
              system_metadata) =
    AdaptedSystem(system, iv, species, species_names, parameters, parameter_names,
                  combinatoric_ratelaws, reactions, conservation_laws, is_autonomous,
                  system_metadata, _AdaptedRGFCache())

struct _ParamBoundPropEval{F}
    rgf!::F
    p_vec::Vector{Float64}
    has_params::Bool
end

@inline function (e::_ParamBoundPropEval)(out::AbstractVector{<:Real}, u::AbstractVector{<:Real}, t::Real)
    u_eval = eltype(u) <: Integer ? Float64.(u) : u
    if e.has_params
        e.rgf!(out, u_eval, e.p_vec, t)
    else
        e.rgf!(out, u_eval, t)
    end
    return out
end

"""
    CompiledPropensities{F}

Parameter-bound stochastic propensity evaluator backed by a single Pass-1
runtime-parameter `RuntimeGeneratedFunction` (zero LLVM recompilation across
`remake` and parameter sweeps).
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
    T = promote_type(Float64, eltype(u), typeof(t))
    out = Vector{T}(undef, length(cp.adapted.reactions))
    cp.eval!(out, u, t)
    return out
end

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

function _species_symbol(s)
    str = string(s)
    # Handle array-indexed symbolic species such as `(S(t))[1]` or `S[1](t)` without collapsing indices
    m_arr = match(r"^\((.+)\)(\[.*\])$", str)
    if m_arr !== nothing
        inner = m_arr.captures[1]
        idx_part = m_arr.captures[2]
        inner_clean = replace(inner, r"\([^()]*\)$" => "")
        return Symbol(inner_clean * idx_part)
    end
    # Strip trailing `(t)` or `(...)` independent variable suffix while keeping namespaces (e.g., `sub₊S`)
    base = replace(str, r"\([^()]*\)$" => "")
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
            sub_val = Symbolics.substitute(prop_expr, Dict(sp => k); fold = Val(true))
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

const _SYMBOLICS_LOCK = ReentrantLock()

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
    return Base.@lock _SYMBOLICS_LOCK _adapt_reaction_system_impl(rn)
end

function _adapt_reaction_system_impl(rn::ReactionSystem)
    reasons = String[]

    # Preserve system-level metadata before flatten if present; reject child-subsystem
    # SellkeSystemMetadata that Catalyst.flatten would silently drop.
    sys_meta = get_sellke_metadata(rn)
    sub_systems = ModelingToolkitBase.get_systems(rn)
    if !isempty(sub_systems)
        function _check_sub_meta(sys_list)
            for sub in sys_list
                if get_sellke_metadata(sub) !== nothing
                    push!(reasons, "L1.0: child subsystem `$(ModelingToolkitBase.nameof(sub))` carries SellkeSystemMetadata that `Catalyst.flatten` does not lift; use `sellke_extend` or attach Sellke metadata after flattening.")
                end
                nested = ModelingToolkitBase.get_systems(sub)
                isempty(nested) || _check_sub_meta(nested)
            end
        end
        _check_sub_meta(sub_systems)
    end
    flat = isempty(sub_systems) ? rn : Catalyst.flatten(rn)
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
    if hasfield(typeof(flat), :poissonians) && !isempty(getfield(flat, :poissonians))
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

function _unwrap_numeric_default(v)
    v isa Real && return v
    u = Symbolics.unwrap(v)
    u isa Real && return u
    if isdefined(Symbolics, :SymbolicUtils) &&
       isdefined(Symbolics.SymbolicUtils, :isconst) &&
       Symbolics.SymbolicUtils.isconst(u)
        c = Symbolics.SymbolicUtils.unwrap_const(u)
        c isa Real && return c
    end
    return nothing
end

function _system_defaults_dict(sys)
    if isdefined(ModelingToolkitBase, :initial_conditions)
        try
            return ModelingToolkitBase.initial_conditions(sys)
        catch
        end
    end
    if isdefined(ModelingToolkitBase, :defaults)
        try
            return ModelingToolkitBase.defaults(sys)
        catch
        end
    end
    return Dict{Any, Any}()
end

function _symmap_to_varmap(sys, mp)
    return Base.@lock _SYMBOLICS_LOCK begin
        if (mp isa AbstractDict && !(mp isa AbstractDict{Symbol})) ||
           (mp isa AbstractVector{<:Pair} && !(mp isa AbstractVector{<:Pair{Symbol}})) ||
           (mp isa Tuple{Vararg{Pair}} && !(mp isa Tuple{Vararg{Pair{Symbol}}}))
            sym_pairs = Pair{Symbol, Any}[]
            other_pairs = Pair{Any, Any}[]
            for (k, v) in mp
                if k isa Symbol
                    push!(sym_pairs, k => v)
                else
                    push!(other_pairs, k => v)
                end
            end
            isempty(sym_pairs) && return Catalyst.symmap_to_varmap(sys, mp)
            v_sym = Catalyst.symmap_to_varmap(sys, sym_pairs)
            isempty(other_pairs) && return v_sym
            v_other = Catalyst.symmap_to_varmap(sys, other_pairs)
            out = Pair{Any, Any}[]
            for (k, v) in v_sym
                push!(out, k => v)
            end
            for (k, v) in v_other
                push!(out, k => v)
            end
            return out
        end
        return Catalyst.symmap_to_varmap(sys, mp)
    end
end

"""
    resolve_parameters(adapted::AdaptedSystem, pmap) -> Dict{Any, Float64}

Resolves a user parameter mapping (vector of `Pair`s, `Dict`, or `Tuple` of `Pair`s)
using `Catalyst.symmap_to_varmap` and validates that all system parameters are bound
to finite `Float64` values.
"""
function resolve_parameters(adapted::AdaptedSystem, pmap)
    return Base.@lock _SYMBOLICS_LOCK begin
        vmap = _symmap_to_varmap(adapted.system, pmap)
        pdict = Dict{Any, Float64}()
        for (k, v) in vmap
            if !(v isa Real) || !isfinite(Float64(v))
                throw(AdapterError(["Parameter `$k` must be a finite real number; got `$v`."]))
            end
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
        # Fill omitted parameters from ModelingToolkit/Catalyst defaults when available
        if length(pdict) < length(adapted.parameters)
            defs = _system_defaults_dict(adapted.system)
            for p in adapted.parameters
                haskey(pdict, p) && continue
                for (dk, dv) in defs
                    if isequal(Symbolics.unwrap(dk), Symbolics.unwrap(p))
                        dv_num = _unwrap_numeric_default(dv)
                        val = dv_num === nothing ? nothing : Float64(dv_num)
                        if val !== nothing && isfinite(val)
                            pdict[p] = val
                        end
                        break
                    end
                end
            end
        end
        missing_ps = [p for p in adapted.parameters if !haskey(pdict, p)]
        if !isempty(missing_ps)
            throw(AdapterError(["Missing parameter value(s): $(join(string.(missing_ps), ", "))."]))
        end
        _validate_param_bounds(adapted, pdict)
        return pdict
    end
end

function _validate_param_bounds(adapted::AdaptedSystem, pdict::Dict{Any, Float64})
    meta = adapted.system_metadata
    (meta === nothing || isempty(meta.param_bounds)) && return nothing
    for (p, pname) in zip(adapted.parameters, adapted.parameter_names)
        if haskey(meta.param_bounds, pname) && haskey(pdict, p)
            lo, hi = meta.param_bounds[pname]
            (!isnan(lo) && !isnan(hi) && lo <= hi) ||
                throw(ArgumentError("Invalid parameter bounds [$lo, $hi] declared for `:$pname`: requires non-NaN lo <= hi."))
            val = pdict[p]
            if val < lo || val > hi
                throw(DomainError(val, "Parameter `:$pname` = $val violates declared bounds [$lo, $hi]."))
            end
        end
    end
    return nothing
end

@inline function _is_valid_nonneg_int(v)::Bool
    if v isa Integer
        return v >= 0 && v <= typemax(Int)
    elseif v isa Real
        if !isfinite(v) || !isinteger(v) || v < 0
            return false
        end
        if v isa AbstractFloat && !(v isa BigFloat)
            vf = Float64(v)
            return vf < ldexp(1.0, 63)
        end
        return v <= typemax(Int)
    end
    return false
end

@inline function _checked_apply_stoich!(u::Vector{Int}, net::Vector{Int})
    @inbounds for k in eachindex(u)
        dk = net[k]
        dk == 0 && continue
        Base.Checked.checked_add(u[k], dk)
    end
    @inbounds for k in eachindex(u)
        u[k] += net[k]
    end
    return u
end

@inline function _checked_apply_net!(u::Vector{Int}, net::Vector{Pair{Int, Int}})
    @inbounds for (si, dn) in net
        Base.Checked.checked_add(u[si], dn)
    end
    @inbounds for (si, dn) in net
        u[si] += dn
    end
    return u
end

"""
    resolve_u0(adapted::AdaptedSystem, u0map) -> Vector{Int}

Resolves initial species counts to an integer vector aligned with `adapted.species`,
validating non-negativity and exact integer values (accepting integral floats such as
`99.0` and falling back to Catalyst defaults for omitted species).
"""
function resolve_u0(adapted::AdaptedSystem, u0map)
    return Base.@lock _SYMBOLICS_LOCK begin
        vmap = _symmap_to_varmap(adapted.system, u0map)
        udict = Dict{Int, Int}()
        for (k, v) in vmap
            if !_is_valid_nonneg_int(v)
                throw(AdapterError(["Initial count for `$k` must be a non-negative integer representable as `Int`; got `$v`."]))
            end
            si = _find_species_index(Symbolics.unwrap(k), adapted.species)
            if si === nothing
                throw(AdapterError(["Unknown species `$k` supplied in `u0`."]))
            end
            udict[si] = Int(v)
        end
        if length(udict) < length(adapted.species)
            defs = _system_defaults_dict(adapted.system)
            for (i, sp) in enumerate(adapted.species)
                haskey(udict, i) && continue
                for (dk, dv) in defs
                    if isequal(Symbolics.unwrap(dk), Symbolics.unwrap(sp))
                        dv_num = _unwrap_numeric_default(dv)
                        if dv_num !== nothing && _is_valid_nonneg_int(dv_num)
                            udict[i] = Int(dv_num)
                        end
                        break
                    end
                end
            end
        end
        missing_sp = [adapted.species[i] for i in eachindex(adapted.species) if !haskey(udict, i)]
        if !isempty(missing_sp)
            throw(AdapterError(["Missing initial condition(s) for species: $(join(string.(missing_sp), ", "))."]))
        end
        return [udict[i] for i in eachindex(adapted.species)]
    end
end

function _get_param_propensity_rgf(adapted::AdaptedSystem)
    c = adapted._rgf_cache
    # Fast path without acquiring _SYMBOLICS_LOCK
    Base.@lock c.lock begin
        if c.prop_rgf! !== nothing
            return (c.prop_rgf!, c.has_params)
        end
    end
    # Enforce single global lock order: _SYMBOLICS_LOCK -> c.lock (prevents deadlock)
    Base.@lock _SYMBOLICS_LOCK begin
        Base.@lock c.lock begin
            if c.prop_rgf! !== nothing
                return (c.prop_rgf!, c.has_params)
            end
        end
        prop_exprs = Any[rx.propensity_expr for rx in adapted.reactions]
        if isempty(adapted.parameters)
            _, eval! = Symbolics.build_function(prop_exprs, adapted.species, adapted.iv;
                                                expression = Val(false))
            has_p = false
        else
            _, eval! = Symbolics.build_function(prop_exprs, adapted.species, adapted.parameters,
                                                adapted.iv; expression = Val(false))
            has_p = true
        end
        Base.@lock c.lock begin
            c.prop_rgf! = eval!
            c.has_params = has_p
            return (c.prop_rgf!, c.has_params)
        end
    end
end

function _compile_param_propensity_deriv_rgf(adapted::AdaptedSystem, pidx::Int)
    pvar = adapted.parameters[pidx]
    return Base.@lock _SYMBOLICS_LOCK begin
        deriv_exprs = Any[Symbolics.derivative(rx.propensity_expr, pvar) for rx in adapted.reactions]
        _, eval! = Symbolics.build_function(deriv_exprs, adapted.species, adapted.parameters,
                                            adapted.iv; expression = Val(false))
        eval!
    end
end

"""
    compile_propensities(adapted::AdaptedSystem, pmap) -> CompiledPropensities

Binds parameter values to the cached Pass-1 runtime-parameter propensity evaluator
`eval!(out, u, t)` without recompiling `RuntimeGeneratedFunction`s across parameter sets.
"""
function compile_propensities(adapted::AdaptedSystem, pmap)
    pdict = if pmap isa Dict{Any, Float64} &&
               length(pmap) == length(adapted.parameters) &&
               all(p -> haskey(pmap, p) && isfinite(pmap[p]), adapted.parameters)
        _validate_param_bounds(adapted, pmap)
        pmap
    else
        resolve_parameters(adapted, pmap)
    end
    rgf!, has_params = _get_param_propensity_rgf(adapted)
    p_vec = Float64[pdict[p] for p in adapted.parameters]
    return CompiledPropensities(adapted, pdict, _ParamBoundPropEval(rgf!, p_vec, has_params))
end
