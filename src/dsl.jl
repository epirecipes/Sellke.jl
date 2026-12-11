# ===========================================================================
# Catalyst DSL Extension: @sellke_network AST Pre-Pass Macro (ADR-001, ADR-003)
# ===========================================================================
#
# Strict superset of Catalyst.@reaction_network that lowers:
#   - `~ Dist(args...), A --> B`  (and `(~ Dist, mean_rate = r), A --> B`)
#   - `@branch C begin w_k, ~ Dist_k, C --> Dest_k ... end`
#   - `@species S(t) [susceptibility = Dist, infectivity = Dist, sellke_species = :counter]`
#   - Reaction `[sellke_role = :...]`
# into a genuine Catalyst.ReactionSystem with moment-and-routing-matched
# Markovian surrogate rates and typed SellkeSystemMetadata.

const _SELLKE_DSL_TAG_COUNTER = Threads.Atomic{Int}(0)

const _DSL_STD_DISTS = Set{Symbol}([
    :Exponential, :Gamma, :Erlang, :Weibull, :LogNormal, :Uniform, :Dirac,
    :InverseGaussian, :Beta, :Normal, :Poisson, :Binomial, :NegativeBinomial,
    :Geometric, :DiscreteNonParametric, :Truncated, :Product, :MixtureModel,
])

const _DSL_SELLKE_DIST_HELPERS = Set{Symbol}([
    :gamma_mean_cv, :gamma_mean_sd,
    :weibull_mean_cv, :weibull_mean_sd,
    :lognormal_mean_cv, :lognormal_mean_sd,
])

const _DSL_NON_PARAMS = Set{Symbol}([
    :t, :∅, :nothing, :missing, :π, :pi, :ℯ, :Inf, :NaN,
    :+, :-, :*, :/, :^, :÷, :%, :sqrt, :exp, :log, :log10, :log2, :sin, :cos, :tan,
    :abs, :min, :max, :gamma, :lgamma, :beta, :erf, :erfc, :pdf, :cdf, :ccdf,
    :Exponential, :Gamma, :Erlang, :Weibull, :LogNormal, :Uniform, :Dirac,
    :InverseGaussian, :Beta, :Normal, :Poisson, :Binomial, :NegativeBinomial,
    :Geometric, :DiscreteNonParametric,
    :gamma_mean_cv, :gamma_mean_sd, :weibull_mean_cv, :weibull_mean_sd,
    :lognormal_mean_cv, :lognormal_mean_sd,
    :Truncated, :Product, :MixtureModel, :Distributions, :SpecialFunctions, :Base, :Main,
])

function _subst_sym(ex, sym::Symbol, val)
    if ex === sym
        return val
    elseif ex isa Expr
        if ex.head === :. || ex.head === :quote || ex.head === :inert
            return ex
        elseif ex.head === :call
            return Expr(:call, ex.args[1], (_subst_sym(a, sym, val) for a in ex.args[2:end])...)
        elseif ex.head === :kw || ex.head === :(=)
            return Expr(ex.head, ex.args[1], _subst_sym(ex.args[2], sym, val))
        else
            return Expr(ex.head, (_subst_sym(a, sym, val) for a in ex.args)...)
        end
    end
    return ex
end

function _expr_uses_symbol(ex, sym::Symbol)::Bool
    if ex isa Symbol
        return ex === sym
    elseif ex isa Expr
        head = ex.head
        if head === :call
            for i in 2:length(ex.args)
                a = ex.args[i]
                if a isa Expr && a.head === :kw
                    _expr_uses_symbol(a.args[2], sym) && return true
                else
                    _expr_uses_symbol(a, sym) && return true
                end
            end
            return false
        elseif head === :. || head === :quote || head === :inert
            return false
        elseif head === :kw || head === :(=)
            return _expr_uses_symbol(ex.args[2], sym)
        else
            for a in ex.args
                _expr_uses_symbol(a, sym) && return true
            end
            return false
        end
    end
    return false
end

function _collect_free_symbols!(out::Set{Symbol}, ex, bound::Set{Symbol},
                                declared_params::Set{Symbol} = Set{Symbol}())
    if ex isa Symbol
        if !(ex in bound) && ((ex in declared_params) || !(ex in _DSL_NON_PARAMS))
            push!(out, ex)
        end
        return out
    elseif ex isa Expr
        head = ex.head
        if head === :call
            for i in 2:length(ex.args)
                a = ex.args[i]
                if a isa Expr && a.head === :kw
                    _collect_free_symbols!(out, a.args[2], bound, declared_params)
                else
                    _collect_free_symbols!(out, a, bound, declared_params)
                end
            end
        elseif head === :.
            return out
        elseif head === :kw || head === :(=)
            _collect_free_symbols!(out, ex.args[2], bound, declared_params)
        elseif head === :parameters
            for a in ex.args
                _collect_free_symbols!(out, a, bound, declared_params)
            end
        elseif head === :quote || head === :inert
            return out
        else
            for a in ex.args
                _collect_free_symbols!(out, a, bound, declared_params)
            end
        end
    end
    return out
end

function _is_tilde_expr(ex)::Bool
    return ex isa Expr && ex.head === :call && length(ex.args) == 2 && ex.args[1] === :(~)
end

function _extract_tilde_and_meanrate(rate_ex)
    # Form 1: ~ Dist(...)
    if _is_tilde_expr(rate_ex)
        return (true, rate_ex.args[2], nothing)
    end
    # Form 2: (~ Dist(...), mean_rate = expr)
    if rate_ex isa Expr && rate_ex.head === :tuple && length(rate_ex.args) == 2 && _is_tilde_expr(rate_ex.args[1])
        kw = rate_ex.args[2]
        if kw isa Expr && (kw.head === :(=) || kw.head === :kw) && kw.args[1] === :mean_rate
            return (true, rate_ex.args[1].args[2], kw.args[2])
        end
        error("@sellke_network: expected `(~ Dist, mean_rate = expr)`, got `$rate_ex`.")
    end
    return (false, nothing, nothing)
end

"""
    _symbolic_mean_expr(dist_ex) -> (mean_expr, known::Bool)

Return a symbolic expression for `E[D]` of standard `Distributions.jl` constructors
for moment-and-routing-matched Markovian surrogate synthesis (ADR-001).
"""
function _symbolic_mean_expr(dist_ex)
    if !(dist_ex isa Expr && dist_ex.head === :call)
        return (1.0, false)
    end
    fname = dist_ex.args[1]
    base_name = fname isa Symbol ? fname :
                (fname isa Expr && fname.head === :. && fname.args[2] isa QuoteNode) ? fname.args[2].value :
                nothing
    args = dist_ex.args[2:end]

    if base_name === :Exponential && length(args) == 1
        return (args[1], true)
    elseif (base_name === :Gamma || base_name === :Erlang) && length(args) == 2
        return (:($(args[1]) * $(args[2])), true)
    elseif (base_name === :Gamma || base_name === :Erlang) && length(args) == 1
        return (args[1], true)
    elseif base_name === :Dirac && length(args) == 1
        return (args[1], true)
    elseif base_name === :Uniform && length(args) == 2
        return (:(0.5 * ($(args[1]) + $(args[2]))), true)
    elseif base_name === :LogNormal && length(args) == 2
        return (:(exp($(args[1]) + 0.5 * ($(args[2]))^2)), true)
    elseif base_name === :Weibull && length(args) == 2
        # Hygienically bound via outer `let __sellke_gamma__ = SpecialFunctions.gamma` (no `export gamma`)
        return (:($(args[2]) * __sellke_gamma__(1 + 1 / $(args[1]))), true)
    elseif base_name === :InverseGaussian && length(args) == 2
        return (args[1], true)
    elseif base_name === :Beta && length(args) == 2
        return (:($(args[1]) / ($(args[1]) + $(args[2]))), true)
    elseif (base_name in _DSL_SELLKE_DIST_HELPERS) && length(args) == 2
        return (args[1], true)
    else
        return (1.0, false)
    end
end

function _parse_single_species_atom(ex)::Union{Symbol, Nothing}
    if ex === :∅ || ex === 0 || ex === :nothing
        return nothing
    elseif ex isa Symbol
        return ex
    else
        error("@sellke_network: non-exponential `~ Dist` and `@branch` require a single source/destination species or `∅`; got `$ex`.")
    end
end

function _parse_reaction_arrow(rx_ex)
    # Catalyst arrows: -->, ⟶, → (single direction required for ~ Dist / @branch)
    if rx_ex isa Expr && rx_ex.head === :(-->)
        return (_parse_single_species_atom(rx_ex.args[1]), _parse_single_species_atom(rx_ex.args[2]))
    elseif rx_ex isa Expr && rx_ex.head === :call && rx_ex.args[1] in (:(-->), :⟶, :→)
        return (_parse_single_species_atom(rx_ex.args[2]), _parse_single_species_atom(rx_ex.args[3]))
    else
        error("@sellke_network: non-exponential `~ Dist` or `@branch` requires a unidirectional reaction `A --> B`; got `$rx_ex`.")
    end
end

function _is_reaction_arrow(ex)::Bool
    return (ex isa Expr && (ex.head === :(-->) || ex.head === :(=>))) ||
           (ex isa Expr && ex.head === :call && ex.args[1] in (:(-->), :⟶, :→, :(=>), :⇒, :(<-->), :⟷, :↔, :(<--), :⟵, :←))
end

function _unwrap_block_items(raw_args)
    items = Any[]
    for a in raw_args
        a isa LineNumberNode && continue
        if a isa Expr && a.head === :block
            for ba in a.args
                ba isa LineNumberNode && continue
                push!(items, ba)
            end
        else
            push!(items, a)
        end
    end
    return items
end

function _extract_species_sym(a)
    if a isa Symbol
        return a
    elseif a isa Expr && a.head === :(=)
        return _extract_species_sym(a.args[1])
    elseif a isa Expr && a.head === :call
        return a.args[1] isa Symbol ? a.args[1] : nothing
    elseif a isa Expr && a.head === :ref
        return _extract_species_sym(a.args[1])
    end
    return nothing
end

function _collect_species_names_from_block!(sp_set::Set{Symbol}, stmts)
    for st in stmts
        st isa LineNumberNode && continue
        if st isa Expr && st.head === :macrocall && st.args[1] == Symbol("@species")
            for a in _unwrap_block_items(st.args[3:end])
                s = _extract_species_sym(a)
                s !== nothing && push!(sp_set, s)
            end
        end
    end
    return sp_set
end

function _collect_declared_params!(p_set::Set{Symbol}, stmts)
    for st in stmts
        st isa LineNumberNode && continue
        if st isa Expr && st.head === :macrocall && st.args[1] == Symbol("@parameters")
            for a in _unwrap_block_items(st.args[3:end])
                if a isa Symbol
                    push!(p_set, a)
                elseif a isa Expr && a.head === :(=)
                    lhs = a.args[1]
                    if lhs isa Symbol
                        push!(p_set, lhs)
                    elseif lhs isa Expr && lhs.head === :ref && lhs.args[1] isa Symbol
                        push!(p_set, lhs.args[1])
                    end
                elseif a isa Expr && a.head === :ref && a.args[1] isa Symbol
                    push!(p_set, a.args[1])
                end
            end
        end
    end
    return p_set
end

function _qualify_dist_calls(ex, bound_params::Set{Symbol})
    if ex isa Expr
        if ex.head === :call && ex.args[1] isa Symbol
            fn = ex.args[1]
            new_args = Any[_qualify_dist_calls(a, bound_params) for a in ex.args[2:end]]
            if (fn in _DSL_STD_DISTS) && !(fn in bound_params)
                return Expr(:call, GlobalRef(Distributions, fn), new_args...)
            elseif (fn in _DSL_SELLKE_DIST_HELPERS) && !(fn in bound_params)
                return Expr(:call, GlobalRef(Sellke, fn), new_args...)
            else
                return Expr(:call, esc(fn), new_args...)
            end
        elseif ex.head === :kw
            return Expr(:kw, ex.args[1], _qualify_dist_calls(ex.args[2], bound_params))
        elseif ex.head === :. || ex.head === :quote
            return esc(ex)
        else
            return Expr(ex.head, (_qualify_dist_calls(a, bound_params) for a in ex.args)...)
        end
    elseif ex isa Symbol
        return esc(ex)
    else
        return ex
    end
end

function _build_param_closure(expr, used_params::Vector{Symbol})
    pdict = gensym(:p_sym)
    pset = Set(used_params)
    qexpr = _qualify_dist_calls(expr, pset)
    bindings = [Expr(:(=), esc(s), :($pdict[$(QuoteNode(s))])) for s in used_params]
    body = isempty(bindings) ? qexpr : Expr(:let, Expr(:block, bindings...), qexpr)
    return Expr(:->, pdict, body)
end

function _build_param_time_closure(expr, used_params::Vector{Symbol})
    pdict = gensym(:p_sym)
    targ = esc(:t)
    pset = Set(used_params)
    push!(pset, :t)
    qexpr = _qualify_dist_calls(expr, pset)
    bindings = [Expr(:(=), esc(s), :($pdict[$(QuoteNode(s))])) for s in used_params]
    body = isempty(bindings) ? qexpr : Expr(:let, Expr(:block, bindings...), qexpr)
    return Expr(:->, Expr(:tuple, pdict, targ), body)
end

function _merge_misc_bracket(meta_ex, tag::Symbol, role::Union{Nothing, Symbol})
    entries = Any[:(sellke_rx = $(QuoteNode(tag)))]
    if role !== nothing
        push!(entries, :(sellke_role = $(QuoteNode(role))))
    end
    if meta_ex === nothing
        misc_nt = Expr(:tuple, entries...)
        return Expr(:vect, :(misc = $misc_nt))
    end
    # meta_ex is Expr(:vect, k=v, ...)
    new_items = Any[]
    found_misc = false
    for item in meta_ex.args
        if item isa Expr && item.head === :(=) && (item.args[1] === :sellke_role || item.args[1] === :threshold)
            # Stripped (folded into misc / SellkeSystemMetadata)
            continue
        elseif item isa Expr && item.head === :(=) && item.args[1] === :misc
            found_misc = true
            rhs = item.args[2]
            if rhs isa Expr && rhs.head === :tuple
                merged_nt = Expr(:tuple, rhs.args..., entries...)
                push!(new_items, :(misc = $merged_nt))
            else
                push!(new_items, :(misc = merge($rhs, $(Expr(:tuple, entries...)))))
            end
        else
            push!(new_items, item)
        end
    end
    if !found_misc
        push!(new_items, :(misc = $(Expr(:tuple, entries...))))
    end
    return Expr(:vect, new_items...)
end

function _parse_sellke_block(block_ex::Expr)
    block_ex.head === :block || error("@sellke_network expects a `begin ... end` block.")
    stmts = block_ex.args

    declared_species = _collect_species_names_from_block!(Set{Symbol}(), stmts)
    declared_params = _collect_declared_params!(Set{Symbol}(), stmts)
    harvested_params = Set{Symbol}()

    catalyst_stmts = Any[]
    all_species_items = Any[]
    all_param_items = Any[]
    species_ln = LineNumberNode(0, :sellke_dsl)
    param_ln = LineNumberNode(0, :sellke_dsl)
    rx_spec_exprs = Any[]     # vector of :(tag => spec_obj)
    sp_spec_exprs = Any[]     # vector of :(sp => SpeciesSellkeSpec(...))
    note_strings = String[]
    branch_sources = Set{Symbol}()
    rx_counter = 0

    for st in stmts
        if st isa LineNumberNode
            push!(catalyst_stmts, st)
            continue
        end

        # 0. Collect @parameters lines to coalesce into a single Catalyst @parameters option
        if st isa Expr && st.head === :macrocall && st.args[1] == Symbol("@parameters")
            param_ln = st.args[2]
            for a in st.args[3:end]
                if a isa Expr && a.head === :block
                    for ba in a.args
                        ba isa LineNumberNode && continue
                        push!(all_param_items, ba)
                    end
                else
                    push!(all_param_items, a)
                end
            end
            continue
        end

        # 1. Handle @species lines with [susceptibility = ..., infectivity = ..., sellke_species = :counter]
        if st isa Expr && st.head === :macrocall && st.args[1] == Symbol("@species")
            species_ln = st.args[2]
            raw_items = Any[]
            for a in st.args[3:end]
                if a isa Expr && a.head === :block
                    for ba in a.args
                        ba isa LineNumberNode && continue
                        push!(raw_items, ba)
                    end
                else
                    push!(raw_items, a)
                end
            end
            idx = 1
            while idx <= length(raw_items)
                a = raw_items[idx]
                sp_head = nothing
                meta_entries = Any[]
                default_val_ex = nothing
                if a isa Expr && a.head === :(=)
                    lhs_s = a.args[1]
                    rhs_s = a.args[2]
                    if rhs_s isa Expr && rhs_s.head === :ref
                        sp_head = lhs_s
                        default_val_ex = rhs_s.args[1]
                        append!(meta_entries, rhs_s.args[2:end])
                        idx += 1
                    elseif idx < length(raw_items) && raw_items[idx + 1] isa Expr && raw_items[idx + 1].head === :vect
                        sp_head = lhs_s
                        default_val_ex = rhs_s
                        append!(meta_entries, raw_items[idx + 1].args)
                        idx += 2
                    else
                        push!(all_species_items, a)
                        idx += 1
                        continue
                    end
                elseif a isa Expr && a.head === :ref
                    sp_head = a.args[1]
                    append!(meta_entries, a.args[2:end])
                    idx += 1
                elseif idx < length(raw_items) && raw_items[idx + 1] isa Expr && raw_items[idx + 1].head === :vect
                    sp_head = a
                    append!(meta_entries, raw_items[idx + 1].args)
                    idx += 2
                else
                    push!(all_species_items, a)
                    idx += 1
                    continue
                end

                sp_sym = _extract_species_sym(sp_head)
                sp_sym === nothing && error("@sellke_network: cannot parse species `$sp_head`.")
                kept_meta = Any[]
                sus_ex = nothing
                inf_ex = nothing
                is_cnt = false
                for m in meta_entries
                    if m isa Expr && m.head === :(=) && m.args[1] === :susceptibility
                        sus_ex = m.args[2]
                    elseif m isa Expr && m.head === :(=) && m.args[1] === :infectivity
                        inf_ex = m.args[2]
                    elseif m isa Expr && m.head === :(=) && m.args[1] === :sellke_species
                        rhs = m.args[2]
                        val = rhs isa QuoteNode ? rhs.value : rhs
                        if val === :counter
                            is_cnt = true
                        else
                            error("@sellke_network: unknown `sellke_species = $val` (supported: `:counter`).")
                        end
                    else
                        push!(kept_meta, m)
                    end
                end
                if sus_ex !== nothing || inf_ex !== nothing || is_cnt
                    sp_params = Set{Symbol}()
                    sus_ex !== nothing && _collect_free_symbols!(sp_params, sus_ex, declared_species, declared_params)
                    inf_ex !== nothing && _collect_free_symbols!(sp_params, inf_ex, declared_species, declared_params)
                    union!(harvested_params, sp_params)
                    sp_pvec = sort!(collect(sp_params))
                    sus_fn = sus_ex === nothing ? :nothing : _build_param_closure(sus_ex, sp_pvec)
                    inf_fn = inf_ex === nothing ? :nothing : _build_param_closure(inf_ex, sp_pvec)
                    push!(sp_spec_exprs,
                        :($(QuoteNode(sp_sym)) => $(GlobalRef(Sellke, :SpeciesSellkeSpec))(
                            susceptibility = $sus_fn,
                            infectivity = $inf_fn,
                            is_counter = $is_cnt,
                            param_syms = $sp_pvec
                        )))
                end
                sp_emit = default_val_ex === nothing ? sp_head : Expr(:(=), sp_head, default_val_ex)
                if isempty(kept_meta)
                    push!(all_species_items, sp_emit)
                else
                    push!(all_species_items, Expr(:ref, sp_emit, kept_meta...))
                end
            end
            continue
        end

        # 1b. Handle @infectivity I(τ) = expr (Milestone 3 renewal kernels)
        if st isa Expr && st.head === :macrocall && st.args[1] == Symbol("@infectivity")
            length(st.args) >= 3 || error("@sellke_network: `@infectivity` expects `@infectivity I(τ) = expr`.")
            eq_ex = st.args[3]
            (eq_ex isa Expr && eq_ex.head === :(=) && eq_ex.args[1] isa Expr && eq_ex.args[1].head === :call && length(eq_ex.args[1].args) == 2) ||
                error("@sellke_network: `@infectivity` expects `@infectivity Species(τ) = expr`; got `$eq_ex`.")
            sp_sym = eq_ex.args[1].args[1]
            age_sym = eq_ex.args[1].args[2]
            (sp_sym isa Symbol && age_sym isa Symbol) ||
                error("@sellke_network: `@infectivity` requires symbol species and age variable; got `$(eq_ex.args[1])`.")
            rhs_ex = eq_ex.args[2]
            k_params = Set{Symbol}()
            bound_k = union(declared_species, Set([age_sym]))
            _collect_free_symbols!(k_params, rhs_ex, bound_k, declared_params)
            union!(harvested_params, k_params)
            k_pvec = sort!(collect(k_params))
            pdict_sym = gensym(:p_sym)
            tau_sym = gensym(:tau)
            bindings = Any[Expr(:(=), esc(age_sym), tau_sym)]
            for ps in k_pvec
                push!(bindings, Expr(:(=), esc(ps), :($pdict_sym[$(QuoteNode(ps))])))
            end
            kfn_ex = Expr(:->, Expr(:tuple, pdict_sym, tau_sym),
                          Expr(:let, Expr(:block, bindings...), esc(rhs_ex)))
            push!(sp_spec_exprs,
                :($(QuoteNode(Symbol(:infectivity_kernel_, sp_sym))) => $(GlobalRef(Sellke, :InfectivityKernel))(
                    $(QuoteNode(sp_sym)), $kfn_ex, $k_pvec, $(string(eq_ex))
                )))
            continue
        end

        # 2. Handle @branch C begin ... end
        if st isa Expr && st.head === :macrocall && st.args[1] == Symbol("@branch")
            length(st.args) >= 4 || error("@sellke_network: `@branch` requires `@branch Compartment begin ... end`.")
            src_sym = st.args[3]
            src_sym isa Symbol || error("@sellke_network: `@branch` compartment must be a Symbol, got `$src_sym`.")
            b_block = st.args[4]
            (b_block isa Expr && b_block.head === :block) ||
                error("@sellke_network: `@branch $src_sym` requires a `begin ... end` block.")
            if src_sym in branch_sources
                error("@sellke_network: duplicate `@branch` block for compartment `$src_sym`.")
            end
            push!(branch_sources, src_sym)

            b_tags = Symbol[]
            b_dests = Union{Symbol, Nothing}[]
            b_w_exprs = Any[]
            b_d_exprs = Any[]
            b_rx_exprs = Any[]
            b_mean_exprs = Any[]
            b_params = Set{Symbol}()

            for bst in b_block.args
                bst isa LineNumberNode && continue
                (bst isa Expr && bst.head === :tuple && length(bst.args) == 3) ||
                    error("@sellke_network: each `@branch $src_sym` line must have the form `weight, ~ Dist, $src_sym --> Dest`; got `$bst`.")
                w_ex, d_raw, rx_ex = bst.args[1], bst.args[2], bst.args[3]
                is_t, d_ex, mr_ex = _extract_tilde_and_meanrate(d_raw)
                is_t || error("@sellke_network: `@branch $src_sym` line must specify `~ Dist` in second position; got `$d_raw`.")
                s_parsed, dest_parsed = _parse_reaction_arrow(rx_ex)
                s_parsed === src_sym ||
                    error("@sellke_network: `@branch $src_sym` reaction source `$s_parsed` does not match `$src_sym`.")

                rx_counter = Threads.atomic_add!(_SELLKE_DSL_TAG_COUNTER, 1) + 1
                tag = Symbol(:sellke_br_, src_sym, :_, rx_counter)
                push!(b_tags, tag)
                push!(b_dests, dest_parsed)
                push!(b_w_exprs, w_ex)
                push!(b_d_exprs, d_ex)
                push!(b_rx_exprs, rx_ex)

                if mr_ex !== nothing
                    push!(b_mean_exprs, :(1 / ($mr_ex)))
                else
                    m_ex, known = _symbolic_mean_expr(d_ex)
                    if !known
                        msg = "Unknown distribution mean for `$d_ex` in `@branch $src_sym`; using fallback mean 1.0 in Markovian surrogate. Pass `(~ $d_ex, mean_rate = r)` to override."
                        @warn msg
                        push!(note_strings, msg)
                    end
                    push!(b_mean_exprs, m_ex)
                end

                _collect_free_symbols!(b_params, w_ex, declared_species, declared_params)
                _collect_free_symbols!(b_params, d_ex, declared_species, declared_params)
            end

            isempty(b_tags) && error("@sellke_network: `@branch $src_sym` block cannot be empty.")
            union!(harvested_params, b_params)
            b_pvec = sort!(collect(b_params))

            # Moment-and-routing-matched Markovian surrogate (ADR-001):
            # q_k = w_k / sum_j(w_j * E[D_j])
            terms = [:(($(b_w_exprs[i])) * ($(b_mean_exprs[i]))) for i in eachindex(b_tags)]
            denom_ex = length(terms) == 1 ? terms[1] : Expr(:call, :+, terms...)

            for i in eachindex(b_tags)
                q_ex = :(($(b_w_exprs[i])) / ($denom_ex))
                meta_vec = _merge_misc_bracket(nothing, b_tags[i], nothing)
                push!(catalyst_stmts, Expr(:tuple, q_ex, b_rx_exprs[i], meta_vec))
            end

            w_fns_ex = Expr(:vect, [_build_param_closure(w, b_pvec) for w in b_w_exprs]...)
            d_fns_ex = Expr(:vect, [_build_param_closure(d, b_pvec) for d in b_d_exprs]...)
            dests_ex = Expr(:ref, :(Union{Symbol, Nothing}), [d === nothing ? :nothing : QuoteNode(d) for d in b_dests]...)
            tags_ex = Expr(:ref, :Symbol, [QuoteNode(tg) for tg in b_tags]...)

            push!(rx_spec_exprs,
                :($(QuoteNode(Symbol(:branch_, src_sym))) => $(GlobalRef(Sellke, :BranchSpec))(
                    $(QuoteNode(src_sym)), $tags_ex, $dests_ex, $w_fns_ex, $d_fns_ex, $b_pvec,
                    $(string("@branch ", src_sym))
                )))
            continue
        end

        # 3. Handle reaction tuples: `(rate_or_tilde, A --> B [, metadata_bracket])`
        if st isa Expr && st.head === :tuple && (length(st.args) == 2 || length(st.args) == 3) && _is_reaction_arrow(st.args[2])
            rate_ex = st.args[1]
            rx_ex = st.args[2]
            meta_ex = length(st.args) == 3 ? st.args[3] : nothing

            # Check for [sellke_role = :..., threshold = Dist] in metadata bracket
            role = nothing
            threshold_ex = nothing
            if meta_ex isa Expr && meta_ex.head === :vect
                for item in meta_ex.args
                    if item isa Expr && item.head === :(=) && item.args[1] === :sellke_role
                        rhs = item.args[2]
                        role = rhs isa QuoteNode ? rhs.value : Symbol(rhs)
                    elseif item isa Expr && item.head === :(=) && item.args[1] === :threshold
                        threshold_ex = item.args[2]
                    end
                end
            end

            is_tilde, dist_ex, mr_ex = _extract_tilde_and_meanrate(rate_ex)
            if is_tilde
                threshold_ex === nothing ||
                    error("@sellke_network: cannot combine `~ Dist` with `[threshold = ...]` on the same reaction `$rx_ex`.")
                src_sym, dest_sym = _parse_reaction_arrow(rx_ex)
                src_sym === nothing && error("@sellke_network: `~ Dist` cannot be placed on a zero-source immigration reaction `$rx_ex`.")
                rx_counter = Threads.atomic_add!(_SELLKE_DSL_TAG_COUNTER, 1) + 1
                tag = Symbol(:sellke_rx_, rx_counter)

                r_params = Set{Symbol}()
                _collect_free_symbols!(r_params, dist_ex, declared_species, declared_params)
                mr_ex !== nothing && _collect_free_symbols!(r_params, mr_ex, declared_species, declared_params)
                union!(harvested_params, r_params)
                r_pvec = sort!(collect(r_params))

                is_td = !(:t in declared_params) && !(:t in declared_species) && _expr_uses_symbol(dist_ex, :t)

                surrogate_rate_ex = if mr_ex !== nothing
                    mr_ex
                else
                    m_ex, known = _symbolic_mean_expr(dist_ex)
                    if !known
                        msg = "Unknown distribution mean for `$dist_ex` on `$src_sym --> $(dest_sym === nothing ? :∅ : dest_sym)`; using fallback rate 1.0 in Markovian surrogate. Pass `(~ $dist_ex, mean_rate = r)` to override."
                        @warn msg
                        push!(note_strings, msg)
                        1.0
                    else
                        m_sub = is_td ? _subst_sym(m_ex, :t, 0.0) : m_ex
                        :(1 / ($m_sub))
                    end
                end

                new_meta = _merge_misc_bracket(meta_ex, tag, role)
                push!(catalyst_stmts, Expr(:tuple, surrogate_rate_ex, rx_ex, new_meta))

                d_fn_ex = is_td ? _build_param_time_closure(dist_ex, r_pvec) : _build_param_closure(dist_ex, r_pvec)
                mr_fn_ex = mr_ex === nothing ? :nothing : _build_param_closure(mr_ex, r_pvec)
                dest_q = dest_sym === nothing ? :nothing : QuoteNode(dest_sym)
                push!(rx_spec_exprs,
                    :($(QuoteNode(tag)) => $(GlobalRef(Sellke, :PassageSpec))(
                        $(QuoteNode(tag)), $(QuoteNode(src_sym)), $dest_q,
                        $d_fn_ex, $r_pvec, $mr_fn_ex, $(string(dist_ex)), $is_td
                    )))
                continue
            elseif threshold_ex !== nothing
                src_sym, dest_sym = _parse_reaction_arrow(rx_ex)
                src_sym === nothing && error("@sellke_network: `[threshold = ...]` requires a single source species; got `$rx_ex`.")
                rx_counter = Threads.atomic_add!(_SELLKE_DSL_TAG_COUNTER, 1) + 1
                tag = Symbol(:sellke_thresh_rx_, rx_counter)

                t_params = Set{Symbol}()
                _collect_free_symbols!(t_params, threshold_ex, declared_species, declared_params)
                union!(harvested_params, t_params)
                t_pvec = sort!(collect(t_params))

                new_meta = _merge_misc_bracket(meta_ex, tag, role)
                push!(catalyst_stmts, Expr(:tuple, rate_ex, rx_ex, new_meta))

                d_fn_ex = _build_param_closure(threshold_ex, t_pvec)
                dest_q = dest_sym === nothing ? :nothing : QuoteNode(dest_sym)
                push!(rx_spec_exprs,
                    :($(QuoteNode(tag)) => $(GlobalRef(Sellke, :ThresholdSpec))(
                        $(QuoteNode(tag)), $(QuoteNode(src_sym)), $dest_q,
                        $d_fn_ex, $t_pvec, $(string(threshold_ex))
                    )))
                continue
            elseif role !== nothing
                rx_counter = Threads.atomic_add!(_SELLKE_DSL_TAG_COUNTER, 1) + 1
                tag = Symbol(:sellke_role_rx_, rx_counter)
                new_meta = _merge_misc_bracket(meta_ex, tag, role)
                push!(catalyst_stmts, Expr(:tuple, rate_ex, rx_ex, new_meta))
                continue
            end
        end

        # 4. Pass all other Catalyst statements through verbatim
        push!(catalyst_stmts, st)
    end

    # Emit single coalesced @species and @parameters options (Catalyst forbids duplicate options)
    if !isempty(all_species_items)
        pushfirst!(catalyst_stmts, Expr(:macrocall, Symbol("@species"), species_ln, all_species_items...))
    end
    missing_params = sort!(collect(setdiff(harvested_params, declared_params)))
    append!(all_param_items, missing_params)
    if !isempty(all_param_items)
        pushfirst!(catalyst_stmts, Expr(:macrocall, Symbol("@parameters"), param_ln, all_param_items...))
    end

    lowered_block = Expr(:block, catalyst_stmts...)
    return (lowered_block = lowered_block,
            rx_spec_exprs = rx_spec_exprs,
            sp_spec_exprs = sp_spec_exprs,
            notes = note_strings)
end

"""
    @sellke_network [name] begin ... end

Strict superset of `Catalyst.@reaction_network` adding non-exponential passage times
(`~ Dist`), explicit branching-then-sojourn (`@branch`), species heterogeneity
(`[susceptibility = Dist]`, `[infectivity = Dist]`, `[sellke_species = :counter]`),
and reaction role tags (`[sellke_role = :...]`).

Returns a genuine `Catalyst.ReactionSystem` whose reaction rates form a
moment-and-routing-matched Markovian surrogate (ADR-001), carrying typed
`SellkeSystemMetadata` for exact simulation in `Sellke.jl`.
"""
macro sellke_network(ex)
    parsed = _parse_sellke_block(ex)
    rn_sym = gensym(:sellke_rn)
    cat_call = Expr(:macrocall, GlobalRef(Catalyst, Symbol("@reaction_network")), __source__, parsed.lowered_block)
    wrapped_cat = Expr(:let, Expr(:(=), esc(:__sellke_gamma__), GlobalRef(SpecialFunctions, :gamma)), esc(cat_call))
    if isempty(parsed.rx_spec_exprs) && isempty(parsed.sp_spec_exprs) && isempty(parsed.notes)
        return wrapped_cat
    end
    rx_dict_ex = :(Dict{Symbol, Any}($(parsed.rx_spec_exprs...)))
    sp_dict_ex = :(Dict{Symbol, Any}($(parsed.sp_spec_exprs...)))
    notes_ex = parsed.notes
    return quote
        $rn_sym = $wrapped_cat
        $(GlobalRef(Sellke, :set_sellke_metadata))(
            $rn_sym,
            $(GlobalRef(Sellke, :SellkeSystemMetadata))($rx_dict_ex, $sp_dict_ex, $notes_ex)
        )
    end
end

macro sellke_network(name, ex)
    parsed = _parse_sellke_block(ex)
    rn_sym = gensym(:sellke_rn)
    cat_call = Expr(:macrocall, GlobalRef(Catalyst, Symbol("@reaction_network")), __source__, name, parsed.lowered_block)
    wrapped_cat = Expr(:let, Expr(:(=), esc(:__sellke_gamma__), GlobalRef(SpecialFunctions, :gamma)), esc(cat_call))
    if isempty(parsed.rx_spec_exprs) && isempty(parsed.sp_spec_exprs) && isempty(parsed.notes)
        return wrapped_cat
    end
    rx_dict_ex = :(Dict{Symbol, Any}($(parsed.rx_spec_exprs...)))
    sp_dict_ex = :(Dict{Symbol, Any}($(parsed.sp_spec_exprs...)))
    notes_ex = parsed.notes
    return quote
        $rn_sym = $wrapped_cat
        $(GlobalRef(Sellke, :set_sellke_metadata))(
            $rn_sym,
            $(GlobalRef(Sellke, :SellkeSystemMetadata))($rx_dict_ex, $sp_dict_ex, $notes_ex)
        )
    end
end
