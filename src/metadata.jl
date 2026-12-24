"""
    SellkeMetadataKey

Singleton key for attaching whole-system Sellke metadata onto a `ReactionSystem`
via `ModelingToolkitBase.setmetadata`.

Note (Milestone 0 spike finding on Catalyst 17.2 / ModelingToolkitBase 1.84):
- System-level metadata survives `complete` and `Catalyst.flatten`, but is dropped by
  `extend` and child `compose`.
- Per-reaction `misc` metadata (`Catalyst.hasmisc` / `Catalyst.getmisc`) survives
  `complete`, `flatten`, `extend`, and `compose`.
Therefore, per-reaction Sellke specs are carried in reaction-level metadata, while
`SellkeMetadataKey` stores optional whole-system defaults (preserved across composition
via `sellke_extend`).
"""
struct SellkeMetadataKey end

"""
    FlowSpec

Declarative continuous ODE flow specification compiled from `@flow` blocks inside
`@sellke_network`. Stores named continuous variables `var_names`, initial-condition
closures `u0_fns`, species-indexed RHS closures `rhs_fns`, and per-reaction continuous
hazard-multiplier closures `rx_multipliers` keyed by `rx_tag`.
"""
struct FlowSpec
    var_names::Vector{Symbol}
    u0_fns::Vector{Any}                        # p_sym -> Float64
    rhs_fns::Vector{Any}                       # (xc, xd, sp_idx, p_vec, p_idx, t) -> Real
    rhs_species::Vector{Vector{Symbol}}        # species referenced by each RHS
    rhs_params::Vector{Vector{Symbol}}         # parameters referenced by each RHS
    rx_multipliers::Dict{Symbol, Any}          # rx_tag => (xc, xd, sp_idx, p_vec, p_idx, t) -> Real
    rx_mult_species::Dict{Symbol, Vector{Symbol}}
    rx_mult_params::Dict{Symbol, Vector{Symbol}}
end

FlowSpec(var_names::Vector{Symbol}, u0_fns::Vector{Any}, rhs_fns::Vector{Any},
         rhs_species::Vector{Vector{Symbol}}) =
    FlowSpec(var_names, u0_fns, rhs_fns, rhs_species,
             [Symbol[] for _ in eachindex(var_names)],
             Dict{Symbol, Any}(), Dict{Symbol, Vector{Symbol}}(), Dict{Symbol, Vector{Symbol}}())

FlowSpec(var_names::Vector{Symbol}, u0_fns::Vector{Any}, rhs_fns::Vector{Any},
         rhs_species::Vector{Vector{Symbol}},
         rx_multipliers::Dict{Symbol, Any},
         rx_mult_species::Dict{Symbol, Vector{Symbol}}) =
    FlowSpec(var_names, u0_fns, rhs_fns, rhs_species,
             [Symbol[] for _ in eachindex(var_names)],
             rx_multipliers, rx_mult_species, Dict{Symbol, Vector{Symbol}}())

"""
    LineageAtom

A single reactant or product atom parsed from ReMASTER-style `:tag` lineage notation,
such as `I:1`, `I:p`, `X:(p1, p2)`, or an untagged species `S`.

Treat `tags` as immutable when using `LineageAtom` or `LineageRule` as dictionary/set keys.
"""
struct LineageAtom
    species::Symbol
    tags::Vector{Symbol}
end

Base.:(==)(a::LineageAtom, b::LineageAtom) = a.species == b.species && a.tags == b.tags
Base.hash(a::LineageAtom, h::UInt) = hash(a.tags, hash(a.species, hash(:LineageAtom, h)))

"""
    LineageRule

Declarative parent–child lineage specification parsed from a ReMASTER-style tagged
reaction (ADR-010), e.g. `S + I:1 --> I:1 + I:1`, `S + I:p --> I:p + E:p`, `I:p --> R:p`,
`X:p --> X:p + X:p`, or `X:p1 + X:p2 --> X:p1 + X:p2 + X:(p1, p2)`.

Fields:
- `rx_tag::Symbol`: Reaction identifier linking to Catalyst reaction `misc` metadata.
- `lhs::Vector{LineageAtom}`: Reactant atoms in written order.
- `rhs::Vector{LineageAtom}`: Product atoms in written order.
- `continuations::Vector{Pair{LineageAtom, LineageAtom}}`: Persisting parent atoms
  (`lhs_atom => rhs_atom`), preserving individual identity and active clocks.
- `offspring::Vector{Pair{Vector{Symbol}, LineageAtom}}`: Newborn individuals created
  (`parent_tags => child_atom`; 1 parent tag for clonal/epidemic offspring, ≥2 for
  biparental/multi-parent offspring such as `X:(p1, p2)`).
- `removals::Vector{LineageAtom}`: Tagged LHS individuals absent from RHS (e.g. `X:p --> 0`).
- `resources::Vector{Symbol}`: Untagged LHS species consumed as non-lineage resources.
- `donor_species::Union{Nothing, Symbol}`: Unique uniparental donor species when all
  offspring share a single parent species (used by `SellkeIndividual` to guide
  `TransmissionTree` donor attribution).
- `role::Symbol`: Classified lineage role (`:transmission`, `:birth`, `:biparental_birth`,
  `:transition`, `:death`, or `:general`).
"""
struct LineageRule
    rx_tag::Symbol
    lhs::Vector{LineageAtom}
    rhs::Vector{LineageAtom}
    continuations::Vector{Pair{LineageAtom, LineageAtom}}
    offspring::Vector{Pair{Vector{Symbol}, LineageAtom}}
    removals::Vector{LineageAtom}
    resources::Vector{Symbol}
    donor_species::Union{Nothing, Symbol}
    role::Symbol
end

function Base.:(==)(a::LineageRule, b::LineageRule)
    return a.rx_tag == b.rx_tag &&
           a.lhs == b.lhs &&
           a.rhs == b.rhs &&
           a.continuations == b.continuations &&
           a.offspring == b.offspring &&
           a.removals == b.removals &&
           a.resources == b.resources &&
           a.donor_species == b.donor_species &&
           a.role == b.role
end

function Base.hash(r::LineageRule, h::UInt)
    h = hash(:LineageRule, h)
    h = hash(r.rx_tag, h)
    h = hash(r.lhs, h)
    h = hash(r.rhs, h)
    h = hash(r.continuations, h)
    h = hash(r.offspring, h)
    h = hash(r.removals, h)
    h = hash(r.resources, h)
    h = hash(r.donor_species, h)
    return hash(r.role, h)
end

"""
    SellkeSystemMetadata

Container for optional whole-system Sellke annotations attached via `SellkeMetadataKey`.
"""
struct SellkeSystemMetadata
    reaction_specs::Dict{Symbol, Any}
    species_specs::Dict{Symbol, Any}
    notes::Vector{String}
    flow_spec::Union{Nothing, FlowSpec}
    param_bounds::Dict{Symbol, Tuple{Float64, Float64}}
    description::String
    interventions::Any
    lineage_rules::Dict{Symbol, LineageRule}
end

SellkeSystemMetadata(rx_specs::Dict{Symbol, Any}, sp_specs::Dict{Symbol, Any}, notes::Vector{String}) =
    SellkeSystemMetadata(rx_specs, sp_specs, notes, nothing, Dict{Symbol, Tuple{Float64, Float64}}(), "", nothing, Dict{Symbol, LineageRule}())

SellkeSystemMetadata(rx_specs::Dict{Symbol, Any}, sp_specs::Dict{Symbol, Any}, notes::Vector{String},
                     flow_spec::Union{Nothing, FlowSpec},
                     param_bounds::Dict{Symbol, Tuple{Float64, Float64}},
                     description::String,
                     interventions::Any) =
    SellkeSystemMetadata(rx_specs, sp_specs, notes, flow_spec, param_bounds, description, interventions, Dict{Symbol, LineageRule}())

SellkeSystemMetadata(; reaction_specs = Dict{Symbol, Any}(),
                       species_specs = Dict{Symbol, Any}(),
                       notes = String[],
                       flow_spec = nothing,
                       param_bounds = Dict{Symbol, Tuple{Float64, Float64}}(),
                       description::AbstractString = "",
                       interventions = nothing,
                       lineage_rules = Dict{Symbol, LineageRule}()) =
    SellkeSystemMetadata(reaction_specs, species_specs, notes, flow_spec, param_bounds, String(description), interventions, lineage_rules)

has_sellke_metadata(rn::ReactionSystem) =
    ModelingToolkitBase.hasmetadata(rn, SellkeMetadataKey)

function get_sellke_metadata(rn::ReactionSystem)
    ModelingToolkitBase.getmetadata(rn, SellkeMetadataKey, nothing)
end

function set_sellke_metadata(rn::ReactionSystem, meta::SellkeSystemMetadata)
    ModelingToolkitBase.setmetadata(rn, SellkeMetadataKey, meta)
end

"""
    get_lineage_rules(rn::ReactionSystem) -> Dict{Symbol, LineageRule}

Return the dictionary of ReMASTER-style `LineageRule` annotations attached to `rn`
(keyed by reaction `rx_tag`), or an empty `Dict{Symbol, LineageRule}` if none exist.
"""
function get_lineage_rules(rn::ReactionSystem)::Dict{Symbol, LineageRule}
    meta = get_sellke_metadata(rn)
    meta === nothing && return Dict{Symbol, LineageRule}()
    return meta.lineage_rules
end

"""
    lineage_rule(rn::ReactionSystem, rx_tag::Symbol) -> Union{Nothing, LineageRule}

Look up the `LineageRule` for reaction tag `rx_tag` on `rn`, or `nothing` if absent.
"""
function lineage_rule(rn::ReactionSystem, rx_tag::Symbol)::Union{Nothing, LineageRule}
    meta = get_sellke_metadata(rn)
    meta === nothing && return nothing
    return get(meta.lineage_rules, rx_tag, nothing)
end

function _sellke_spec_equal(a, b)::Bool
    a === b && return true
    typeof(a) === typeof(b) || return false
    a == b && return true
    # Structural comparison fallback for specs carrying equivalent closures/labels
    if hasproperty(a, :label) && hasproperty(a, :source) && hasproperty(a, :param_syms)
        lbl_a = getproperty(a, :label)
        lbl_b = getproperty(b, :label)
        (lbl_a == lbl_b && lbl_a != "parametric") || return false
        same_basic = (getproperty(a, :source) == getproperty(b, :source)) &&
                     (getproperty(a, :param_syms) == getproperty(b, :param_syms))
        same_basic || return false
        if hasproperty(a, :rx_tag)
            getproperty(a, :rx_tag) == getproperty(b, :rx_tag) || return false
        end
        if hasproperty(a, :rx_tags)
            getproperty(a, :rx_tags) == getproperty(b, :rx_tags) || return false
        end
        if hasproperty(a, :time_dependent)
            getproperty(a, :time_dependent) == getproperty(b, :time_dependent) || return false
        end
        if hasproperty(a, :dist_fn)
            (getproperty(a, :dist_fn) === getproperty(b, :dist_fn) || getproperty(a, :dist_fn) == getproperty(b, :dist_fn)) || return false
        end
        if hasproperty(a, :explicit_mean_rate)
            ea, eb = getproperty(a, :explicit_mean_rate), getproperty(b, :explicit_mean_rate)
            (ea === eb || ea == eb) || return false
        end
        if hasproperty(a, :weight_fns)
            wa, wb = getproperty(a, :weight_fns), getproperty(b, :weight_fns)
            length(wa) == length(wb) || return false
            all(i -> wa[i] === wb[i] || wa[i] == wb[i], eachindex(wa)) || return false
        end
        if hasproperty(a, :dist_fns)
            da, db = getproperty(a, :dist_fns), getproperty(b, :dist_fns)
            length(da) == length(db) || return false
            all(i -> da[i] === db[i] || da[i] == db[i], eachindex(da)) || return false
        end
        if hasproperty(a, :dest)
            return getproperty(a, :dest) == getproperty(b, :dest)
        elseif hasproperty(a, :dests)
            return getproperty(a, :dests) == getproperty(b, :dests)
        end
        return true
    end
    return false
end

function _rx_sellke_tag(rx)::Union{Nothing, Symbol}
    om = rx.metadata
    isempty(om) && return nothing
    for pr in om
        if first(pr) === :misc
            v = last(pr)
            if v isa NamedTuple && haskey(v, :sellke_rx) && v.sellke_rx isa Symbol
                return v.sellke_rx
            end
        end
    end
    return nothing
end

function _canon_sig_val(x)
    u = Symbolics.unwrap(x)
    !Symbolics.iscall(u) && (u = Symbolics.value(u))
    if u isa Real && isfinite(u)
        return (:num, Rational{BigInt}(u))
    elseif Symbolics.iscall(u)
        op = Symbolics.operation(u)
        args = Any[_canon_sig_val(a) for a in Symbolics.arguments(u)]
        if op === (+)
            num_sum = Rational{BigInt}(0)
            rest = Any[]
            for a in args
                if a isa Tuple{Symbol, Rational{BigInt}} && a[1] === :num
                    num_sum += a[2]
                elseif a isa Tuple{Symbol, String, Tuple} && a[1] === :call && a[2] == "+"
                    for sub in a[3]
                        if sub isa Tuple{Symbol, Rational{BigInt}} && sub[1] === :num
                            num_sum += sub[2]
                        else
                            push!(rest, sub)
                        end
                    end
                else
                    push!(rest, a)
                end
            end
            num_sum != 0 && push!(rest, (:num, num_sum))
            isempty(rest) && return (:num, Rational{BigInt}(0))
            length(rest) == 1 && return rest[1]
            sort!(rest; by = string)
            return (:call, "+", Tuple(rest))
        elseif op === (*)
            num_prod = Rational{BigInt}(1)
            rest = Any[]
            for a in args
                if a isa Tuple{Symbol, Rational{BigInt}} && a[1] === :num
                    num_prod *= a[2]
                elseif a isa Tuple{Symbol, String, Tuple} && a[1] === :call && a[2] == "*"
                    for sub in a[3]
                        if sub isa Tuple{Symbol, Rational{BigInt}} && sub[1] === :num
                            num_prod *= sub[2]
                        else
                            push!(rest, sub)
                        end
                    end
                else
                    push!(rest, a)
                end
            end
            num_prod == 0 && return (:num, Rational{BigInt}(0))
            num_prod != 1 && push!(rest, (:num, num_prod))
            isempty(rest) && return (:num, Rational{BigInt}(1))
            length(rest) == 1 && return rest[1]
            sort!(rest; by = string)
            return (:call, "*", Tuple(rest))
        elseif op === (/) && length(args) == 2 && args[2] isa Tuple{Symbol, Rational{BigInt}} && args[2][1] === :num && args[2][2] != 0
            inv_q = inv(args[2][2])
            if args[1] isa Tuple{Symbol, Rational{BigInt}} && args[1][1] === :num
                return (:num, args[1][2] * inv_q)
            end
            inv_q == 1 && return args[1]
            margs = if args[1] isa Tuple{Symbol, String, Tuple} && args[1][1] === :call && args[1][2] == "*"
                Any[args[1][3]..., (:num, inv_q)]
            else
                Any[(:num, inv_q), args[1]]
            end
            # Combine any numeric factors inside margs
            num_prod = Rational{BigInt}(1)
            rest = Any[]
            for a in margs
                if a isa Tuple{Symbol, Rational{BigInt}} && a[1] === :num
                    num_prod *= a[2]
                else
                    push!(rest, a)
                end
            end
            num_prod == 0 && return (:num, Rational{BigInt}(0))
            num_prod != 1 && push!(rest, (:num, num_prod))
            isempty(rest) && return (:num, Rational{BigInt}(1))
            length(rest) == 1 && return rest[1]
            sort!(rest; by = string)
            return (:call, "*", Tuple(rest))
        elseif op === (^) && length(args) == 2 && args[2] == (:num, Rational{BigInt}(1))
            return args[1]
        end
        return (:call, string(op), Tuple(args))
    end
    return (:sym, string(u))
end

function _rx_structural_sig(rx)
    subs = sort!(Tuple{String, Any}[(string(s), _canon_sig_val(st)) for (s, st) in zip(rx.substrates, rx.substoich)]; by = first)
    prods = sort!(Tuple{String, Any}[(string(p), _canon_sig_val(st)) for (p, st) in zip(rx.products, rx.prodstoich)]; by = first)
    return (_canon_sig_val(rx.rate), subs, prods, rx.only_use_rate)
end

function _filter_metadata_lineage_rules(m::SellkeSystemMetadata, dropped_dup_tags::Set{Symbol})::SellkeSystemMetadata
    isempty(dropped_dup_tags) && return m
    lrules = Dict{Symbol, LineageRule}(k => v for (k, v) in m.lineage_rules if !(k in dropped_dup_tags))
    return SellkeSystemMetadata(m.reaction_specs, m.species_specs, m.notes, m.flow_spec,
                                m.param_bounds, m.description, m.interventions, lrules)
end

function _lineage_rule_semantics_equal(a::LineageRule, b::LineageRule)::Bool
    return a.lhs == b.lhs &&
           a.rhs == b.rhs &&
           a.continuations == b.continuations &&
           a.offspring == b.offspring &&
           a.removals == b.removals &&
           a.resources == b.resources &&
           a.donor_species == b.donor_species &&
           a.role == b.role
end

function _rebuild_dedup_reaction_system(ms::ReactionSystem, dedup_eqs)
    sivs = getfield(ms, :sivs)
    if isempty(sivs)
        return ReactionSystem(
            dedup_eqs, Catalyst.get_iv(ms), Catalyst.unknowns(ms), Catalyst.parameters(ms);
            observed = Catalyst.get_observed(ms),
            systems = Catalyst.get_systems(ms),
            initial_conditions = ModelingToolkitBase.initial_conditions(ms),
            bindings = ModelingToolkitBase.bindings(ms),
            combinatoric_ratelaws = Catalyst.combinatoric_ratelaws(ms),
            continuous_events = ModelingToolkitBase.get_continuous_events(ms),
            discrete_events = ModelingToolkitBase.get_discrete_events(ms),
            metadata = getfield(ms, :metadata),
            name = nameof(ms),
        )
    else
        return ReactionSystem(
            dedup_eqs, Catalyst.get_iv(ms), Catalyst.unknowns(ms), Catalyst.parameters(ms);
            spatial_ivs = sivs,
            observed = Catalyst.get_observed(ms),
            systems = Catalyst.get_systems(ms),
            initial_conditions = ModelingToolkitBase.initial_conditions(ms),
            bindings = ModelingToolkitBase.bindings(ms),
            combinatoric_ratelaws = Catalyst.combinatoric_ratelaws(ms),
            continuous_events = ModelingToolkitBase.get_continuous_events(ms),
            discrete_events = ModelingToolkitBase.get_discrete_events(ms),
            metadata = getfield(ms, :metadata),
            name = nameof(ms),
        )
    end
end

"""
    sellke_extend(rs1::ReactionSystem, rs2::ReactionSystem)

Extends incomplete `ReactionSystem` components (built with [`@sellke_component`](@ref) or
`Catalyst.@network_component`) via `ModelingToolkitBase.extend` and merges any system-level
`SellkeSystemMetadata` from both systems (detecting conflicting keys, conflicting
`LineageRule` annotations, or mixed tagged/untagged structurally identical reactions —
including numerically equivalent rates, rational/floating symbolic rate coefficients, and
stoichiometries such as `1` vs `1.0`, `2β` vs `2.0β`, or `β/2` vs `0.5β` — symmetrically in
both argument orders as hard errors, and deduplicating canonically equivalent identical-rule
reactions so surviving reactions and `LineageRule`s stay 1-to-1). Components built with
[`@sellke_component`](@ref) retain 1-to-1 reaction-level `sellke_rx` linkage for
non-conflicting surviving reactions through `complete(sellke_extend(c1, c2))`,
`adapt_reaction_system`, `stratify`, and `SellkeIndividual`. Complete systems returned
directly by `@sellke_network` / `@reaction_network` cannot be passed to
`ModelingToolkitBase.extend`.
"""
function sellke_extend(rs1::ReactionSystem, rs2::ReactionSystem)
    merged_sys = ModelingToolkitBase.extend(rs1, rs2)
    m1 = get_sellke_metadata(rs1)
    m2 = get_sellke_metadata(rs2)

    # Y20: Fast return for metadata-free Catalyst components without imposing integer stoichiometry
    if m1 === nothing && m2 === nothing
        return merged_sys
    end

    # W28 / X13 / Y18 / Y19 / B05: Group reactions by canonical structural signature across both
    # components, rejecting conflicting rules OR mixed tagged/untagged duplicates symmetrically in
    # both orders, deduplicating canonically equivalent identical-rule reactions retained by
    # Catalyst (e.g. β/2 vs 0.5β), and pruning dropped duplicate tags across EVERY return path.
    has_any_lineage = (m1 !== nothing && !isempty(m1.lineage_rules)) ||
                      (m2 !== nothing && !isempty(m2.lineage_rules))
    dropped_dup_tags = Set{Symbol}()
    if has_any_lineage
        sig_rules = Dict{Any, Vector{Tuple{Symbol, LineageRule}}}()
        sig_has_untagged = Set{Any}()
        for (rs_i, mi) in ((rs1, m1), (rs2, m2))
            for rx in Catalyst.reactions(rs_i)
                sig = _rx_structural_sig(rx)
                tg = _rx_sellke_tag(rx)
                if tg !== nothing && mi !== nothing && haskey(mi.lineage_rules, tg)
                    push!(get!(sig_rules, sig, Tuple{Symbol, LineageRule}[]),
                          (tg, mi.lineage_rules[tg]))
                else
                    push!(sig_has_untagged, sig)
                end
            end
        end

        for (sig, entries) in sig_rules
            tg0, lr0 = entries[1]
            if sig in sig_has_untagged
                throw(ArgumentError("Conflicting tagged and untagged structurally identical reactions merged during sellke_extend for LineageRule `$(lr0.rx_tag)` (role `:$(lr0.role)`)."))
            end
            for idx in 2:length(entries)
                tgk, lrk = entries[idx]
                if !_lineage_rule_semantics_equal(lr0, lrk)
                    throw(ArgumentError("Conflicting LineageRule metadata on structurally identical reaction merged during sellke_extend: `$(lr0.rx_tag)` (role `:$(lr0.role)`) vs `$(lrk.rx_tag)` (role `:$(lrk.role)`)."))
                end
            end
        end

        # B05: Deduplicate canonically equivalent identical-rule reactions that Catalyst kept distinct
        seen_dedup_sigs = Set{Any}()
        merged_eqs = Catalyst.equations(merged_sys)
        dedup_eqs = similar(merged_eqs, 0)
        sizehint!(dedup_eqs, length(merged_eqs))
        for eq in merged_eqs
            if eq isa Catalyst.Reaction
                sig = _rx_structural_sig(eq)
                if haskey(sig_rules, sig)
                    if sig in seen_dedup_sigs
                        continue
                    end
                    push!(seen_dedup_sigs, sig)
                end
            end
            push!(dedup_eqs, eq)
        end
        if length(dedup_eqs) < length(merged_eqs)
            merged_sys = _rebuild_dedup_reaction_system(merged_sys, dedup_eqs)
        end

        surviving_tags_by_sig = Dict{Any, Set{Symbol}}()
        for rx in Catalyst.reactions(merged_sys)
            sig = _rx_structural_sig(rx)
            tg = _rx_sellke_tag(rx)
            if tg !== nothing
                push!(get!(surviving_tags_by_sig, sig, Set{Symbol}()), tg)
            end
        end

        for (sig, entries) in sig_rules
            tg0, lr0 = entries[1]
            surv_for_sig = get(surviving_tags_by_sig, sig, nothing)
            has_linked_survivor = false
            if surv_for_sig !== nothing
                for (tgk, _) in entries
                    if tgk in surv_for_sig
                        has_linked_survivor = true
                    else
                        push!(dropped_dup_tags, tgk)
                    end
                end
            end
            if !has_linked_survivor
                throw(ArgumentError("LineageRule `$(lr0.rx_tag)` lost its reaction linkage when merged with a structurally identical reaction during sellke_extend."))
            end
        end
    end

    if m1 === nothing
        return set_sellke_metadata(merged_sys, _filter_metadata_lineage_rules(m2, dropped_dup_tags))
    elseif m2 === nothing
        return set_sellke_metadata(merged_sys, _filter_metadata_lineage_rules(m1, dropped_dup_tags))
    else
        rx_specs = copy(m2.reaction_specs)
        for (k, v) in m1.reaction_specs
            if haskey(rx_specs, k) && !_sellke_spec_equal(rx_specs[k], v)
                error("Conflicting Sellke reaction metadata for key `$k` during sellke_extend.")
            end
            rx_specs[k] = v
        end
        sp_specs = copy(m2.species_specs)
        for (k, v) in m1.species_specs
            if haskey(sp_specs, k) && !_sellke_spec_equal(sp_specs[k], v)
                error("Conflicting Sellke species metadata for key `$k` during sellke_extend.")
            end
            sp_specs[k] = v
        end
        notes = vcat(m2.notes, m1.notes)
        if m1.flow_spec !== nothing && m2.flow_spec !== nothing
            error("Conflicting `@flow` specifications during sellke_extend.")
        end
        flow_spec = m1.flow_spec !== nothing ? m1.flow_spec : m2.flow_spec
        pbounds = copy(m2.param_bounds)
        for (k, v) in m1.param_bounds
            if haskey(pbounds, k) && pbounds[k] != v
                throw(ArgumentError("Conflicting parameter bounds for `:$k` during sellke_extend: $(pbounds[k]) vs $v."))
            end
            pbounds[k] = v
        end
        desc = isempty(m1.description) ? m2.description :
               isempty(m2.description) ? m1.description : "$(m2.description); $(m1.description)"
        ivs = if m1.interventions !== nothing && m2.interventions !== nothing
            if m1.interventions isa InterventionProgram && m2.interventions isa InterventionProgram
                compose_interventions(m2.interventions, m1.interventions)
            else
                error("Conflicting non-InterventionProgram interventions during sellke_extend.")
            end
        else
            m1.interventions !== nothing ? m1.interventions : m2.interventions
        end
        lrules = Dict{Symbol, LineageRule}()
        for (k, v) in m2.lineage_rules
            (k in dropped_dup_tags) && continue
            lrules[k] = v
        end
        for (k, v) in m1.lineage_rules
            (k in dropped_dup_tags) && continue
            if haskey(lrules, k) && lrules[k] != v
                error("Conflicting Sellke lineage rule metadata for key `$k` during sellke_extend.")
            end
            lrules[k] = v
        end
        return set_sellke_metadata(merged_sys,
            SellkeSystemMetadata(rx_specs, sp_specs, notes, flow_spec, pbounds, desc, ivs, lrules))
    end
end
