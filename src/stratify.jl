# ===========================================================================
# Programmatic Model Stratification (Age / Risk / Spatial Patch Lifting)
# ===========================================================================
#
# Provides `stratify(rn, strata; mixing, split_params, name)` and `stratify_map(...)`
# inspired by `AlgebraicPetri.jl` / `CategoricalPopulationDynamics.jl` /
# `CategoricalInterventions.jl`: lifts any single-population Catalyst / `@sellke_network`
# `ReactionSystem` (including non-exponential `PassageSpec`, `@branch`, `ThresholdSpec`,
# susceptibility/infectivity heterogeneity, `@infectivity` kernels, and `param_bounds`)
# into a multi-stratum `ReactionSystem` with full `SellkeSystemMetadata`.

function _make_strat_species(nm::Symbol, t_iv)
    return Catalyst.tospecies(Symbolics.variable(nm; T = Symbolics.FnType{Tuple, Real, Nothing})(t_iv))
end

function _lift_lineage_atom(a::LineageAtom, lbl::Symbol)::LineageAtom
    return LineageAtom(Symbol(a.species, :_, lbl), copy(a.tags))
end

function _species_multiset(atoms::Vector{LineageAtom})::Dict{Symbol, Int}
    d = Dict{Symbol, Int}()
    for a in atoms
        d[a.species] = get(d, a.species, 0) + 1
    end
    return d
end

function _recompute_untagged_resources(lhs::Vector{LineageAtom}, rhs::Vector{LineageAtom})::Vector{Symbol}
    untagged_rhs = Dict{Symbol, Int}()
    for a in rhs
        isempty(a.tags) && (untagged_rhs[a.species] = get(untagged_rhs, a.species, 0) + 1)
    end
    res = Symbol[]
    for a in lhs
        isempty(a.tags) || continue
        cnt = get(untagged_rhs, a.species, 0)
        if cnt > 0
            untagged_rhs[a.species] = cnt - 1
        else
            push!(res, a.species)
        end
    end
    return res
end

function _lift_lineage_rule(lr::LineageRule, new_tag::Symbol, s_label::Symbol,
                            donor_label::Union{Nothing, Symbol} = nothing,
                            donor_base::Union{Nothing, Symbol} = nothing;
                            expected_lhs::Union{Nothing, Dict{Symbol, Int}} = nothing,
                            expected_rhs::Union{Nothing, Dict{Symbol, Int}} = nothing)::LineageRule
    if donor_label === nothing || donor_base === nothing || donor_label === s_label
        lhs = LineageAtom[_lift_lineage_atom(a, s_label) for a in lr.lhs]
        rhs = LineageAtom[_lift_lineage_atom(a, s_label) for a in lr.rhs]
        cont = Pair{LineageAtom, LineageAtom}[
            _lift_lineage_atom(p.first, s_label) => _lift_lineage_atom(p.second, s_label)
            for p in lr.continuations
        ]
        off = Pair{Vector{Symbol}, LineageAtom}[
            copy(p.first) => _lift_lineage_atom(p.second, s_label)
            for p in lr.offspring
        ]
        rem = LineageAtom[_lift_lineage_atom(a, s_label) for a in lr.removals]
        res = _recompute_untagged_resources(lhs, rhs)
        ds = lr.donor_species === nothing ? nothing : Symbol(lr.donor_species, :_, s_label)
        return LineageRule(new_tag, lhs, rhs, cont, off, rem, res, ds, lr.role)
    end
    # Cross-stratum lift: lift donor-stratum catalyst occurrences (whether tagged or untagged)
    # on LHS and their matched RHS continuation / retained-catalyst occurrences to donor_label;
    # recipient resources and newborn offspring lift to s_label (F32, F33, V30).
    donor_tags = Set{Symbol}()
    n_untagged_donor_lhs = 0
    lhs = LineageAtom[]
    for a in lr.lhs
        if a.species === donor_base
            if !isempty(a.tags)
                push!(donor_tags, a.tags[1])
            else
                n_untagged_donor_lhs += 1
            end
            push!(lhs, _lift_lineage_atom(a, donor_label))
        else
            push!(lhs, _lift_lineage_atom(a, s_label))
        end
    end
    # V30: Reject cross-stratum donor continuations that change species (incompatible with Catalyst catalyst retention)
    for p in lr.continuations
        if !isempty(p.first.tags) && (p.first.tags[1] in donor_tags) && p.second.species !== donor_base
            throw(ArgumentError("Cannot unambiguously stratify cross-stratum LineageRule `$(lr.rx_tag)` across strata ($s_label, $donor_label): donor continuation `$(p.first.species):$(p.first.tags[1]) => $(p.second.species):$(p.second.tags[1])` changes species and contradicts Catalyst catalyst retention. Construct the stratified model explicitly with `@for`."))
        end
    end
    rhs_donor_indices = Set{Int}()
    for tg in donor_tags
        idxs = [k for (k, a) in enumerate(lr.rhs) if length(a.tags) == 1 && a.tags[1] === tg]
        isempty(idxs) && continue
        same_i = findfirst(k -> lr.rhs[k].species === donor_base, idxs)
        push!(rhs_donor_indices, same_i === nothing ? idxs[1] : idxs[same_i])
    end
    rem_untagged_donor = n_untagged_donor_lhs
    for (k, a) in enumerate(lr.rhs)
        rem_untagged_donor <= 0 && break
        if isempty(a.tags) && a.species === donor_base
            push!(rhs_donor_indices, k)
            rem_untagged_donor -= 1
        end
    end
    rhs = LineageAtom[
        _lift_lineage_atom(a, (k in rhs_donor_indices) ? donor_label : s_label)
        for (k, a) in enumerate(lr.rhs)
    ]
    # V30: Validate lifted LHS/RHS multisets against the actual expanded Catalyst reaction stoichiometry
    if expected_lhs !== nothing && _species_multiset(lhs) != expected_lhs
        throw(ArgumentError("Cannot unambiguously stratify cross-stratum LineageRule `$(lr.rx_tag)` across strata ($s_label, $donor_label): lifted LHS $(_species_multiset(lhs)) contradicts expanded Catalyst substrates $expected_lhs. Construct the stratified model explicitly with `@for`."))
    end
    if expected_rhs !== nothing && _species_multiset(rhs) != expected_rhs
        throw(ArgumentError("Cannot unambiguously stratify cross-stratum LineageRule `$(lr.rx_tag)` across strata ($s_label, $donor_label): lifted RHS $(_species_multiset(rhs)) contradicts expanded Catalyst products $expected_rhs. Construct the stratified model explicitly with `@for`."))
    end
    cont = Pair{LineageAtom, LineageAtom}[]
    for p in lr.continuations
        lbl = (!isempty(p.first.tags) && p.first.tags[1] in donor_tags) ? donor_label : s_label
        push!(cont, _lift_lineage_atom(p.first, lbl) => _lift_lineage_atom(p.second, lbl))
    end
    off = Pair{Vector{Symbol}, LineageAtom}[
        copy(p.first) => _lift_lineage_atom(p.second, s_label)
        for p in lr.offspring
    ]
    rem = LineageAtom[
        _lift_lineage_atom(a, (!isempty(a.tags) && a.tags[1] in donor_tags) ? donor_label : s_label)
        for a in lr.removals
    ]
    res = _recompute_untagged_resources(lhs, rhs)
    ds = lr.donor_species === nothing ? nothing :
         (lr.donor_species === donor_base ? Symbol(lr.donor_species, :_, donor_label) : Symbol(lr.donor_species, :_, s_label))
    return LineageRule(new_tag, lhs, rhs, cont, off, rem, res, ds, lr.role)
end

function _make_strat_param(nm::Symbol)
    v = Symbolics.variable(nm)
    if isdefined(Catalyst, :toparam)
        return Catalyst.toparam(v)
    elseif isdefined(ModelingToolkitBase, :toparam)
        return ModelingToolkitBase.toparam(v)
    else
        return v
    end
end

function _remap_param_dict(p_sym::AbstractDict, split_map::Dict{Symbol, Symbol})
    T = valtype(p_sym)
    out = Dict{Symbol, T}()
    for (k, v) in p_sym
        out[k] = v
    end
    for (orig_p, new_p) in split_map
        if haskey(p_sym, new_p)
            out[orig_p] = p_sym[new_p]
        end
    end
    return out
end

function _wrap_stratum_fn(fn, split_map::Dict{Symbol, Symbol}, time_dep::Bool = false)
    (fn === nothing || fn isa Number || fn isa UnivariateDistribution || isempty(split_map)) && return fn
    if time_dep
        return (p_sym, t) -> fn(_remap_param_dict(p_sym, split_map), t)
    else
        return p_sym -> fn(_remap_param_dict(p_sym, split_map))
    end
end

function _wrap_stratum_kernel(ik::InfectivityKernel, new_sp::Symbol,
                              split_map::Dict{Symbol, Symbol})::InfectivityKernel
    new_psyms = Symbol[get(split_map, p, p) for p in ik.param_syms]
    kfn = ik.kernel_fn
    bfn = ik.bind_fn
    if isempty(split_map)
        return InfectivityKernel(new_sp, kfn, new_psyms, ik.label, bfn)
    end
    new_fn = (p_sym, τ) -> kfn(_remap_param_dict(p_sym, split_map), τ)
    # Remap p_sym ONCE per compile/epoch rather than allocating a Dict on every τ evaluation!
    new_bind = if bfn !== nothing
        p_sym -> bfn(_remap_param_dict(p_sym, split_map))
    else
        p_sym -> let p_rem = _remap_param_dict(p_sym, split_map)
            _BoundKernel(kfn, p_rem)
        end
    end
    return InfectivityKernel(new_sp, new_fn, new_psyms, ik.label, new_bind)
end

"""
    stratify_map(rn::ReactionSystem, strata::Pair{Symbol, <:AbstractVector};
                 split_params::AbstractVector{Symbol} = Symbol[]) -> Dict{Symbol, Vector{Symbol}}

Return the mapping from each base species (and any parameter listed in `split_params`)
to its vector of stratified symbols (e.g., `:S => [:S_child, :S_adult]`), suitable for
passing directly to `lift_interventions(prog, smap)`.
"""
function stratify_map(rn::ReactionSystem, strata::Pair{Symbol, <:AbstractVector};
                      split_params::AbstractVector{Symbol} = Symbol[])
    _, raw_labels = strata
    labels = Symbol[Symbol(l) for l in raw_labels]
    isempty(labels) && throw(ArgumentError("stratify_map requires at least one stratum label."))
    length(unique(labels)) == length(labels) ||
        throw(ArgumentError("Stratum labels must be unique; got $labels."))

    adapted = adapt_reaction_system(rn)
    split_set = Set{Symbol}(Symbol.(split_params))
    for sp in split_set
        sp in adapted.parameter_names ||
            throw(ArgumentError("Unknown parameter `:$sp` in `split_params` (available: $(adapted.parameter_names))."))
    end

    tmap = Dict{Symbol, Vector{Symbol}}()
    seen_sp = Set{Symbol}()
    for s in adapted.species_names
        vec = Symbol[]
        for l in labels
            nm = Symbol(s, :_, l)
            if nm in seen_sp
                throw(ArgumentError("Stratified species name collision: `:$nm` is produced by multiple `(species, stratum)` pairs."))
            end
            push!(seen_sp, nm)
            push!(vec, nm)
        end
        tmap[s] = vec
    end
    seen_p = Set{Symbol}()
    for p in adapted.parameter_names
        if !(p in split_set)
            if p in seen_sp
                throw(ArgumentError("Stratified name collision: retained parameter `:$p` collides with a generated species name."))
            end
            push!(seen_p, p)
        end
    end
    for p in split_set
        vec = Symbol[]
        for l in labels
            nm = Symbol(p, :_, l)
            if nm in seen_p || nm in seen_sp
                throw(ArgumentError("Stratified parameter name collision: `:$nm` collides with another parameter or species name."))
            end
            push!(seen_p, nm)
            push!(vec, nm)
        end
        tmap[p] = vec
    end
    return tmap
end

"""
    stratify(rn::ReactionSystem, strata::Pair{Symbol, <:AbstractVector};
             mixing = nothing,
             split_params::AbstractVector{Symbol} = Symbol[],
             name::Union{Nothing, Symbol} = nothing) -> ReactionSystem

Lift a base Catalyst / `@sellke_network` `ReactionSystem` across discrete strata
(e.g., `stratify(sir, :age => [:child, :adult]; mixing = [4.0 1.5; 1.5 2.0])` or
`mixing = :C` to create symbolic contact-matrix parameters `C_child_adult`, etc.).

- **Unimolecular / single-stratum reactions** (progression, recovery, births, deaths,
  non-exponential `~ Dist`, `@branch`, `[threshold = Dist]`) are replicated in each stratum
  with all `SellkeSystemMetadata` preserved.
- **Cross-stratum infection reactions** (bimolecular `S + I --> 2I` / `S + I --> E + I`,
  or single-substrate rate expressions depending on one other species like `β * I / N, S --> I`)
  are expanded over all `(recipient_stratum, donor_stratum)` pairs weighted by `mixing[s, i]`.
- Parameters listed in `split_params` become stratum-specific (`p_<label>`); all other
  parameters remain shared across strata.

Use `stratify_map(rn, strata; split_params = ...)` with `lift_interventions` to transport
a base `InterventionProgram` onto the stratified system.
"""
function stratify(rn::ReactionSystem, strata::Pair{Symbol, <:AbstractVector};
                  mixing = nothing,
                  split_params::AbstractVector{Symbol} = Symbol[],
                  split_counts::Bool = true,
                  name::Union{Nothing, Symbol} = nothing)
    axis_name, raw_labels = strata
    labels = Symbol[Symbol(l) for l in raw_labels]
    K = length(labels)
    K >= 1 || throw(ArgumentError("stratify requires at least one stratum label."))
    length(unique(labels)) == K ||
        throw(ArgumentError("Stratum labels must be unique; got $labels."))

    adapted = adapt_reaction_system(rn)
    return Base.@lock _SYMBOLICS_LOCK _stratify_impl(rn, adapted, axis_name, labels, K, mixing, split_params, split_counts, name)
end

function _stratify_impl(rn, adapted, axis_name, labels, K, mixing, split_params, split_counts, name)
    meta = adapted.system_metadata
    if meta !== nothing && meta.flow_spec !== nothing
        throw(ArgumentError("`stratify` does not automatically lift declarative `@flow` continuous ODEs; define multi-stratum flows explicitly with `@for` + `@flow`."))
    end
    if _has_susceptibility_kernels(adapted)
        throw(ArgumentError("`stratify` does not support continuous `@susceptibility` waning kernels; use single-population `SellkeWaning()` or explicit waning compartments."))
    end

    iv = adapted.iv
    n_sp = length(adapted.species)
    n_p = length(adapted.parameters)
    split_set = Set{Symbol}(Symbol.(split_params))
    for sp in split_set
        sp in adapted.parameter_names ||
            throw(ArgumentError("Unknown parameter `:$sp` in `split_params` (available: $(adapted.parameter_names))."))
    end

    # 1. Construct stratified species matrix sp_mat[base_sp, stratum]
    sp_mat = Matrix{Any}(undef, n_sp, K)
    sp_name_mat = Matrix{Symbol}(undef, n_sp, K)
    new_sps = Any[]
    seen_sp = Set{Symbol}()
    for i in 1:n_sp
        base_nm = adapted.species_names[i]
        for k in 1:K
            nm = Symbol(base_nm, :_, labels[k])
            if nm in seen_sp
                throw(ArgumentError("Stratified species name collision: `:$nm` is produced by multiple `(species, stratum)` pairs."))
            end
            push!(seen_sp, nm)
            sp_v = _make_strat_species(nm, iv)
            sp_mat[i, k] = sp_v
            sp_name_mat[i, k] = nm
            push!(new_sps, sp_v)
        end
    end

    # 2. Construct parameter set (shared + split + optional symbolic mixing matrix)
    p_mat = Matrix{Any}(undef, n_p, K)
    new_ps = Any[]
    split_maps = [Dict{Symbol, Symbol}() for _ in 1:K]
    seen_p = Set{Symbol}()
    for j in 1:n_p
        p_nm = adapted.parameter_names[j]
        if !(p_nm in split_set)
            if p_nm in seen_sp
                throw(ArgumentError("Stratified name collision: retained parameter `:$p_nm` collides with a generated species name."))
            end
            push!(seen_p, p_nm)
        end
    end
    for j in 1:n_p
        p_nm = adapted.parameter_names[j]
        if p_nm in split_set
            for k in 1:K
                nm = Symbol(p_nm, :_, labels[k])
                if nm in seen_p || nm in seen_sp
                    throw(ArgumentError("Stratified parameter name collision: `:$nm` collides with another parameter or species name."))
                end
                push!(seen_p, nm)
                pv = _make_strat_param(nm)
                p_mat[j, k] = pv
                split_maps[k][p_nm] = nm
                push!(new_ps, pv)
            end
        else
            pv = adapted.parameters[j]
            for k in 1:K
                p_mat[j, k] = pv
            end
            push!(new_ps, pv)
        end
    end

    # Build mixing matrix (K × K)
    mix_mat = Matrix{Any}(undef, K, K)
    if mixing === nothing
        fill!(mix_mat, 1.0)
    elseif mixing isa Symbol
        for s in 1:K, i in 1:K
            mnm = Symbol(mixing, :_, labels[s], :_, labels[i])
            if mnm in seen_p || mnm in seen_sp
                throw(ArgumentError("Stratified mixing parameter name collision: `:$mnm` collides with another parameter or species name."))
            end
            push!(seen_p, mnm)
            mv = _make_strat_param(mnm)
            mix_mat[s, i] = mv
            push!(new_ps, mv)
        end
    elseif mixing isa AbstractMatrix
        size(mixing) == (K, K) ||
            throw(ArgumentError("`mixing` matrix size $(size(mixing)) must match ($K, $K) for strata $labels."))
        for s in 1:K, i in 1:K
            v = mixing[s, i]
            if v isa Real && !(v isa Symbolics.Num)
                (isfinite(Float64(v)) && Float64(v) >= 0.0) ||
                    throw(DomainError(v, "`mixing[$s, $i]` must be finite and non-negative."))
                mix_mat[s, i] = Float64(v)
            else
                mix_mat[s, i] = v
                iv_u = Symbolics.unwrap(adapted.iv)
                for mv in Symbolics.get_variables(v)
                    mv_u = Symbolics.unwrap(mv)
                    isequal(mv_u, iv_u) && continue
                    any(s -> isequal(Symbolics.unwrap(s), mv_u), new_sps) && continue
                    any(s -> isequal(Symbolics.unwrap(s), mv_u), adapted.species) && continue
                    if !any(p -> isequal(Symbolics.unwrap(p), mv_u), new_ps)
                        push!(new_ps, mv)
                    end
                end
            end
        end
    else
        throw(ArgumentError("Unsupported `mixing` argument of type `$(typeof(mixing))`; expected `nothing`, a `K × K` matrix, or a `Symbol`."))
    end

    # Helper to build substitution Dict for a given stratum k (plus optional donor species override)
    function _sub_dict(s::Int; donor_override::Union{Nothing, Pair{Int, Int}} = nothing)
        d = Dict{Any, Any}()
        for i in 1:n_sp
            d[adapted.species[i]] = sp_mat[i, s]
        end
        if donor_override !== nothing
            d[adapted.species[donor_override.first]] = sp_mat[donor_override.first, donor_override.second]
        end
        for j in 1:n_p
            if adapted.parameter_names[j] in split_set
                d[adapted.parameters[j]] = p_mat[j, s]
            end
        end
        return d
    end

    # 3. Expand reactions and build tag mapping for SellkeSystemMetadata
    new_rxs = Catalyst.Reaction[]
    old_to_new_tags = Dict{Tuple{Symbol, Int}, Symbol}()  # (old_tag, stratum_idx) => new_tag
    new_lineage_rules = Dict{Symbol, LineageRule}()
    tag_counter = Ref(0)
    function _fresh_strat_tag(old_tag::Symbol, s::Int)
        tag_counter[] += 1
        nt = Symbol(old_tag, :_, labels[s], :_, tag_counter[])
        old_to_new_tags[(old_tag, s)] = nt
        return nt
    end

    function _clone_misc(old_misc, s::Int; donor_s::Int = 0, donor_base::Union{Nothing, Symbol} = nothing,
                         expected_lhs::Union{Nothing, Dict{Symbol, Int}} = nothing,
                         expected_rhs::Union{Nothing, Dict{Symbol, Int}} = nothing)
        old_misc === nothing && return nothing
        if old_misc isa NamedTuple && haskey(old_misc, :sellke_rx) && old_misc.sellke_rx isa Symbol
            old_tag = old_misc.sellke_rx
            nt = _fresh_strat_tag(old_tag, s)
            if meta !== nothing && haskey(meta.lineage_rules, old_tag)
                d_lbl = donor_s > 0 ? labels[donor_s] : nothing
                new_lineage_rules[nt] = _lift_lineage_rule(
                    meta.lineage_rules[old_tag], nt, labels[s], d_lbl, donor_base;
                    expected_lhs = expected_lhs, expected_rhs = expected_rhs
                )
            end
            return merge(old_misc, (sellke_rx = nt,))
        end
        return old_misc
    end

    orig_cat_rxs = Catalyst.reactions(isempty(ModelingToolkitBase.get_systems(rn)) ? rn : Catalyst.flatten(rn))
    function _clone_rx_meta(r_idx::Int, old_misc, s::Int, sd::Dict{Any, Any};
                            donor_s::Int = 0, donor_base::Union{Nothing, Symbol} = nothing,
                            expected_lhs::Union{Nothing, Dict{Symbol, Int}} = nothing,
                            expected_rhs::Union{Nothing, Dict{Symbol, Int}} = nothing)
        out = Pair{Symbol, Any}[]
        om = orig_cat_rxs[r_idx].metadata
        if !isempty(om)
            for pr in om
                k = first(pr)
                k === :misc && continue
                v = last(pr)
                if k === :noise_scaling && !(v isa Number && !(v isa Symbolics.Num))
                    v = Symbolics.substitute(v, sd)
                end
                push!(out, k => v)
            end
        end
        rmeta = _clone_misc(old_misc, s; donor_s = donor_s, donor_base = donor_base,
                            expected_lhs = expected_lhs, expected_rhs = expected_rhs)
        rmeta !== nothing && push!(out, :misc => rmeta)
        return out
    end

    # Pre-index ThresholdSpec tags & (source, dest) pairs to detect unsafe cross-stratum expansion
    thresh_tags = Set{Symbol}()
    thresh_pairs = Set{Tuple{Symbol, Union{Symbol, Nothing}}}()
    if meta !== nothing
        for (_, v) in meta.reaction_specs
            if v isa ThresholdSpec
                push!(thresh_tags, v.rx_tag)
                v.source !== :_ && push!(thresh_pairs, (v.source, v.dest))
            end
        end
    end

    for (r_idx, rx) in enumerate(adapted.reactions)
        # Detect cross-stratum bimolecular infection:
        # (a) Mass-action `S + I --> 2I` or `S + I --> E + I`: 1 net-consumed substrate (stoich 1) + 1 catalyst (stoich 1)
        consumed_entries = [p for p in rx.net if p.second < 0]
        is_bimol_cat = !rx.only_use_rate &&
                       length(consumed_entries) == 1 && consumed_entries[1].second == -1 &&
                       length(rx.catalysts) == 1 && rx.catalysts[1].second == 1 &&
                       length(rx.substrates) == 2 &&
                       consumed_entries[1].first != rx.catalysts[1].first

        rvars = Symbolics.get_variables(rx.rate_expr)
        if is_bimol_cat && K > 1
            if any(sp -> any(v -> isequal(v, sp), rvars), adapted.species)
                throw(ArgumentError("Cannot unambiguously stratify bimolecular reaction `$(rx.id)` whose rate expression `$(rx.rate_expr)` depends on species counts (e.g. frequency-dependent denominator `S + I + R`). Use a constant population parameter `N` or construct the stratified model with `@for`."))
            end
        end

        # (b) Rate-expression cross-stratum infection: `β * I / N, S --> I` (1 substrate S, rate homogeneous linear in 1 other species I)
        rate_dep_other = Int[]
        rate_dep_src = false
        if !is_bimol_cat && length(consumed_entries) == 1 && consumed_entries[1].second == -1 &&
           length(rx.substrates) == 1 && rx.substrates[1].first == consumed_entries[1].first &&
           rx.substrates[1].second == 1
            src_i = consumed_entries[1].first
            for (si, sp) in enumerate(adapted.species)
                if any(v -> isequal(v, sp), rvars)
                    if si == src_i
                        rate_dep_src = true
                    else
                        push!(rate_dep_other, si)
                    end
                end
            end
            if K > 1 && (length(rate_dep_other) > 1 || (length(rate_dep_other) == 1 && rate_dep_src))
                throw(ArgumentError("Cannot unambiguously stratify reaction `$(rx.id)` whose rate expression `$(rx.rate_expr)` depends on multiple species (e.g. a frequency-dependent denominator `S + I + R`). Use a constant population parameter `N` or construct the stratified model with `@for`."))
            end
        end
        is_rate_donor = false
        if length(rate_dep_other) == 1
            donor_sp_v = adapted.species[rate_dep_other[1]]
            ok_lin, _ = _linear_factor_in(rx.rate_expr, donor_sp_v)
            if ok_lin
                is_rate_donor = true
            elseif K > 1
                throw(ArgumentError("Cannot unambiguously stratify reaction `$(rx.id)` whose rate expression `$(rx.rate_expr)` is not homogeneous linear in donor species `$(adapted.species_names[rate_dep_other[1]])`. Construct the stratified model explicitly with `@for`."))
            end
        end

        # Reject ambiguous higher-order multi-species or higher-stoichiometry reactions (e.g. `S + 2I --> 3I`, `2I --> I + R`) under K > 1
        if K > 1 && !is_bimol_cat && !is_rate_donor &&
           (length(rx.substrates) >= 2 || any(p -> p.second > 1, rx.substrates))
            throw(ArgumentError("Cannot unambiguously stratify higher-order / multi-body reaction `$(rx.id)` under `mixing`; construct the stratified model explicitly with `@for`."))
        end

        # Reject ambiguous `only_use_rate = true` multi-substrate reactions whose rate depends on another species
        if K > 1 && rx.only_use_rate && !is_bimol_cat && !is_rate_donor && length(consumed_entries) == 1
            src_i = consumed_entries[1].first
            if any(si != src_i && any(v -> isequal(v, adapted.species[si]), rvars) for si in eachindex(adapted.species))
                throw(ArgumentError("Cannot unambiguously stratify non-mass-action (`=>`) reaction `$(rx.id)` whose rate expression `$(rx.rate_expr)` depends on another species. Use mass-action `-->` (`β, S + I --> 2I`), single-substrate rate syntax (`β * I / N, S --> I`), or construct the stratified model with `@for`."))
            end
        end

        # Reject cross-stratum ThresholdSpec expansion across K > 1 donor strata
        if K > 1 && (is_bimol_cat || is_rate_donor) && (!isempty(thresh_tags) || !isempty(thresh_pairs))
            r_tag = _extract_rx_sellke_tag(rx.misc)
            src_sym = adapted.species_names[consumed_entries[1].first]
            pos_net_tmp = [p for p in rx.net if p.second > 0]
            dst_sym = length(pos_net_tmp) == 1 ? adapted.species_names[pos_net_tmp[1].first] : nothing
            if (r_tag !== nothing && r_tag in thresh_tags) || ((src_sym, dst_sym) in thresh_pairs)
                throw(ArgumentError("Cannot stratify cross-stratum reaction `$(rx.id)` with `[threshold = ...]` across K=$K donor strata: splitting into $K separate reactions would assign independent threshold clocks per donor instead of one combined force-of-infection clock. Use `@for` with a summed FOI expression on one reaction per stratum."))
            end
        end

        if is_bimol_cat
            src_idx = consumed_entries[1].first
            cat_idx = rx.catalysts[1].first
            pos_net = [p for p in rx.net if p.second > 0]
            for s in 1:K, i in 1:K
                m_si = mix_mat[s, i]
                (m_si isa Float64 && m_si == 0.0) && continue
                sd = _sub_dict(s; donor_override = (cat_idx => i))
                r_rate = Symbolics.substitute(rx.rate_expr, sd)
                r_rate = (m_si isa Float64 && m_si == 1.0) ? r_rate : (m_si * r_rate)

                r_subs = Any[sp_mat[src_idx, s], sp_mat[cat_idx, i]]
                r_sub_s = Int[1, 1]

                # Products: catalyst sp_mat[cat_idx, i] + net-positive products in stratum s
                prod_acc = Dict{Any, Int}()
                prod_ord = Any[]
                function _ap!(sp_v, cnt)
                    if !haskey(prod_acc, sp_v)
                        prod_acc[sp_v] = cnt
                        push!(prod_ord, sp_v)
                    else
                        prod_acc[sp_v] += cnt
                    end
                end
                _ap!(sp_mat[cat_idx, i], 1)
                for (pi, dn) in pos_net
                    _ap!(sp_mat[pi, s], dn)
                end
                r_prods = prod_ord
                r_prod_s = Int[prod_acc[sp_v] for sp_v in prod_ord]

                exp_lhs = Dict{Symbol, Int}()
                exp_lhs[Symbol(adapted.species_names[src_idx], :_, labels[s])] = 1
                k_cat = Symbol(adapted.species_names[cat_idx], :_, labels[i])
                exp_lhs[k_cat] = get(exp_lhs, k_cat, 0) + 1
                exp_rhs = Dict{Symbol, Int}()
                exp_rhs[k_cat] = 1
                for (pi, dn) in pos_net
                    k_p = Symbol(adapted.species_names[pi], :_, labels[s])
                    exp_rhs[k_p] = get(exp_rhs, k_p, 0) + dn
                end

                meta_vec = _clone_rx_meta(r_idx, rx.misc, s, sd; donor_s = i, donor_base = adapted.species_names[cat_idx],
                                          expected_lhs = exp_lhs, expected_rhs = exp_rhs)
                kw = isempty(meta_vec) ? NamedTuple() : (metadata = meta_vec,)
                push!(new_rxs, Catalyst.Reaction(r_rate, r_subs, r_prods, r_sub_s, r_prod_s; kw...))
            end
        elseif is_rate_donor
            src_idx = consumed_entries[1].first
            donor_idx = rate_dep_other[1]
            pos_net = [p for p in rx.net if p.second > 0]
            for s in 1:K, i in 1:K
                m_si = mix_mat[s, i]
                (m_si isa Float64 && m_si == 0.0) && continue
                sd = _sub_dict(s; donor_override = (donor_idx => i))
                r_rate = Symbolics.substitute(rx.rate_expr, sd)
                r_rate = (m_si isa Float64 && m_si == 1.0) ? r_rate : (m_si * r_rate)

                r_subs = Any[sp_mat[src_idx, s]]
                r_sub_s = Int[1]
                r_prods = isempty(pos_net) ? nothing : Any[sp_mat[pi, s] for (pi, _) in pos_net]
                r_prod_s = isempty(pos_net) ? nothing : Int[dn for (_, dn) in pos_net]

                meta_vec = _clone_rx_meta(r_idx, rx.misc, s, sd; donor_s = i, donor_base = adapted.species_names[donor_idx])
                kw = isempty(meta_vec) ? (only_use_rate = rx.only_use_rate,) :
                     (only_use_rate = rx.only_use_rate, metadata = meta_vec)
                push!(new_rxs, Catalyst.Reaction(r_rate, r_subs, r_prods, r_sub_s, r_prod_s; kw...))
            end
        else
            # Replicate single-stratum reaction across s = 1:K
            for s in 1:K
                sd = _sub_dict(s)
                r_rate = Symbolics.substitute(rx.rate_expr, sd)
                r_subs = isempty(rx.substrates) ? nothing : Any[sp_mat[si, s] for (si, _) in rx.substrates]
                r_sub_s = isempty(rx.substrates) ? nothing : Int[st for (_, st) in rx.substrates]
                r_prods = isempty(rx.products) ? nothing : Any[sp_mat[si, s] for (si, _) in rx.products]
                r_prod_s = isempty(rx.products) ? nothing : Int[st for (_, st) in rx.products]
                meta_vec = _clone_rx_meta(r_idx, rx.misc, s, sd)
                kw = isempty(meta_vec) ? (only_use_rate = rx.only_use_rate,) :
                     (only_use_rate = rx.only_use_rate, metadata = meta_vec)
                push!(new_rxs, Catalyst.Reaction(r_rate, r_subs, r_prods, r_sub_s, r_prod_s; kw...))
            end
        end
    end

    # 4. Lift SellkeSystemMetadata (PassageSpec, BranchSpec, ThresholdSpec, SpeciesSellkeSpec, bounds, description)
    new_meta = nothing
    if meta !== nothing
        new_rx_specs = Dict{Symbol, Any}()
        new_sp_specs = Dict{Symbol, Any}()
        new_bounds = Dict{Symbol, Tuple{Float64, Float64}}()
        new_notes = copy(meta.notes)

        for (k, v) in meta.reaction_specs
            if v isa PassageSpec
                for s in 1:K
                    nt = get(old_to_new_tags, (v.rx_tag, s), nothing)
                    if nt === nothing
                        # Support untagged `with_sellke` PassageSpecs matched by (source, dest)
                        v.source === :_ && continue
                        nt = Symbol(k, :_, labels[s])
                    end
                    new_src = v.source === :_ ? :_ : Symbol(v.source, :_, labels[s])
                    new_dst = v.dest === nothing ? nothing : Symbol(v.dest, :_, labels[s])
                    new_psyms = Symbol[get(split_maps[s], p, p) for p in v.param_syms]
                    new_dfn = _wrap_stratum_fn(v.dist_fn, split_maps[s], v.time_dependent)
                    new_mrfn = _wrap_stratum_fn(v.explicit_mean_rate, split_maps[s], false)
                    new_rx_specs[nt] = PassageSpec(nt, new_src, new_dst, new_dfn, new_psyms,
                                                   new_mrfn, v.label, v.time_dependent)
                end
            elseif v isa ThresholdSpec
                for s in 1:K
                    nt = get(old_to_new_tags, (v.rx_tag, s), nothing)
                    if nt === nothing
                        v.source === :_ && continue
                        nt = Symbol(k, :_, labels[s])
                    end
                    new_src = v.source === :_ ? :_ : Symbol(v.source, :_, labels[s])
                    new_dst = v.dest === nothing ? nothing : Symbol(v.dest, :_, labels[s])
                    new_psyms = Symbol[get(split_maps[s], p, p) for p in v.param_syms]
                    new_dfn = _wrap_stratum_fn(v.dist_fn, split_maps[s], false)
                    new_rx_specs[nt] = ThresholdSpec(nt, new_src, new_dst, new_dfn, new_psyms, v.label)
                end
            elseif v isa BranchSpec
                for s in 1:K
                    new_tags = Symbol[]
                    for ot in v.rx_tags
                        nt = get(old_to_new_tags, (ot, s), nothing)
                        if nt === nothing
                            v.source === :_ && break
                            # Support untagged or partially tagged `with_sellke` BranchSpecs matched by (source, dests)
                            nt = Symbol(ot, :_, labels[s])
                        end
                        push!(new_tags, nt)
                    end
                    length(new_tags) == length(v.rx_tags) || continue
                    new_src = Symbol(v.source, :_, labels[s])
                    new_dsts = Union{Symbol, Nothing}[d === nothing ? nothing : Symbol(d, :_, labels[s]) for d in v.dests]
                    new_wfns = Any[_wrap_stratum_fn(wf, split_maps[s], false) for wf in v.weight_fns]
                    new_dfns = Any[_wrap_stratum_fn(df, split_maps[s], false) for df in v.dist_fns]
                    new_psyms = Symbol[get(split_maps[s], p, p) for p in v.param_syms]
                    bkey = Symbol(k, :_, labels[s])
                    new_rx_specs[bkey] = BranchSpec(new_src, new_tags, new_dsts, new_wfns,
                                                    new_dfns, new_psyms, v.label)
                end
            end
        end

        for (sp_sym, v) in meta.species_specs
            for s in 1:K
                if v isa InfectivityKernel
                    new_target = Symbol(v.species, :_, labels[s])
                    new_key = Symbol(:infectivity_kernel_, new_target)
                    new_sp_specs[new_key] = _wrap_stratum_kernel(v, new_target, split_maps[s])
                elseif v isa SpeciesSellkeSpec
                    new_sp = Symbol(sp_sym, :_, labels[s])
                    new_sus = _wrap_stratum_fn(v.susceptibility, split_maps[s], false)
                    new_inf = _wrap_stratum_fn(v.infectivity, split_maps[s], false)
                    new_ik = v.infectivity_kernel === nothing ? nothing :
                             _wrap_stratum_kernel(v.infectivity_kernel, new_sp, split_maps[s])
                    new_psyms = Symbol[get(split_maps[s], p, p) for p in v.param_syms]
                    new_sp_specs[new_sp] = SpeciesSellkeSpec(new_sus, new_inf, v.is_counter,
                                                             new_psyms, new_ik)
                else
                    new_sp = Symbol(sp_sym, :_, labels[s])
                    new_sp_specs[new_sp] = v
                end
            end
        end

        for (p_sym, bnd) in meta.param_bounds
            if p_sym in split_set
                for s in 1:K
                    new_bounds[Symbol(p_sym, :_, labels[s])] = bnd
                end
            else
                new_bounds[p_sym] = bnd
            end
        end

        new_desc = isempty(meta.description) ? "" :
                   "$(meta.description) [stratified by $axis_name ∈ ($(join(string.(labels), ", ")))]"
        # Lift embedded InterventionProgram automatically (reusing precomputed mapping, default split_counts=true)
        new_ivs = if meta.interventions isa InterventionProgram
            smap = Dict{Symbol, Vector{Symbol}}()
            for i in 1:n_sp
                smap[adapted.species_names[i]] = Symbol[sp_name_mat[i, k] for k in 1:K]
            end
            for j in 1:n_p
                pnm = adapted.parameter_names[j]
                if pnm in split_set
                    smap[pnm] = Symbol[split_maps[k][pnm] for k in 1:K]
                end
            end
            lift_interventions(meta.interventions, smap; split_counts = split_counts)
        else
            meta.interventions
        end
        new_meta = SellkeSystemMetadata(new_rx_specs, new_sp_specs, new_notes,
                                        nothing, new_bounds, new_desc, new_ivs,
                                        new_lineage_rules)
    end

    # 5. Lift @observables (substituting each base species -> total across strata) and defaults
    orig_obs = try
        ModelingToolkitBase.observed(rn)
    catch
        Any[]
    end
    new_obs = Symbolics.Equation[]
    if !isempty(orig_obs)
        agg_sub = Dict{Any, Any}(adapted.species[i] => sum(sp_mat[i, :]) for i in 1:n_sp)
        forbidden_syms = Set{Any}(Symbolics.unwrap(adapted.parameters[j]) for j in 1:n_p if adapted.parameter_names[j] in split_set)
        # Transitive closure: if observable Foo is dropped (depends on a split parameter),
        # any downstream observable Bar ~ Foo + ... must also be dropped.
        dropped = falses(length(orig_obs))
        changed = true
        while changed
            changed = false
            for (oi, eq) in enumerate(orig_obs)
                dropped[oi] && continue
                rhs_vars = Symbolics.get_variables(eq.rhs)
                if any(v -> any(fs -> isequal(Symbolics.unwrap(v), fs), forbidden_syms), rhs_vars)
                    dropped[oi] = true
                    push!(forbidden_syms, Symbolics.unwrap(eq.lhs))
                    changed = true
                end
            end
        end
        for (oi, eq) in enumerate(orig_obs)
            if dropped[oi]
                @warn "stratify: dropping observable `$(eq.lhs)` because its expression depends on a split parameter in `split_params`."
                continue
            end
            push!(new_obs, eq.lhs ~ Symbolics.substitute(eq.rhs, agg_sub))
        end
    end

    orig_defs = _system_defaults_dict(rn)
    new_defs = Dict{Any, Any}()
    if !isempty(orig_defs)
        for (dk, dv) in orig_defs
            dk_u = Symbolics.unwrap(dk)
            for j in 1:n_p
                if isequal(dk_u, Symbolics.unwrap(adapted.parameters[j]))
                    if adapted.parameter_names[j] in split_set
                        for k in 1:K
                            new_defs[p_mat[j, k]] = dv
                        end
                    else
                        new_defs[adapted.parameters[j]] = dv
                    end
                    break
                end
            end
        end
    end

    sys_name = name === nothing ? Symbol(nameof(rn), :_, axis_name) : name
    rs_kw = Dict{Symbol, Any}(
        :name => sys_name,
        :combinatoric_ratelaws => adapted.combinatoric_ratelaws,
    )
    !isempty(new_obs) && (rs_kw[:observed] = new_obs)
    !isempty(new_defs) && (rs_kw[:initial_conditions] = new_defs)
    rn_raw = Catalyst.ReactionSystem(new_rxs, iv, new_sps, new_ps; rs_kw...)
    rn_done = Catalyst.complete(rn_raw)
    return new_meta === nothing ? rn_done : set_sellke_metadata(rn_done, new_meta)
end
