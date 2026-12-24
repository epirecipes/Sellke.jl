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

@inline function _safe_div(a::Real, b::Real)
    T = typeof(float(a) / float(b))
    bp = _primal_f64(b)
    return (bp == 0.0 || !isfinite(bp)) ? zero(T) : convert(T, float(a) / float(b))
end
Symbolics.@register_symbolic _safe_div(a, b)
Symbolics.@register_derivative _safe_div(a, b) 1 _safe_div(1.0, b)
Symbolics.@register_derivative _safe_div(a, b) 2 -_safe_div(_safe_div(a, b), b)

@inline function _safe_log_prod(w::Real, m::Real)
    wp = _primal_f64(w)
    mp = _primal_f64(m)
    (wp > 0.0 && mp > 0.0) || return -Inf
    (isinf(wp) || isinf(mp)) && return Inf
    return log(wp) + log(mp)
end
Symbolics.@register_symbolic _safe_log_prod(w, m)
Symbolics.@register_derivative _safe_log_prod(w, m) 1 0.0
Symbolics.@register_derivative _safe_log_prod(w, m) 2 0.0

@inline function _safe_ldexp_scale(x::Real, sh::Int)
    s = sh
    val = float(x)
    while s > 500
        val *= ldexp(1.0, 500)
        s -= 500
    end
    while s < -500
        val *= ldexp(1.0, -500)
        s += 500
    end
    return val * ldexp(1.0, s)
end

@inline function _safe_scaled_prod(w::Real, m::Real, L::Real)
    T = promote_type(typeof(float(w)), typeof(float(m)), typeof(float(L)))
    Lp = _primal_f64(L)
    isfinite(Lp) || return zero(T)
    wp = _primal_f64(w)
    mp = _primal_f64(m)
    if (w isa Union{AbstractFloat, Integer} && wp == 0.0) ||
       (m isa Union{AbstractFloat, Integer} && mp == 0.0) ||
       (wp <= 0.0 && !isfinite(mp)) ||
       (mp <= 0.0 && !isfinite(wp))
        return zero(T)
    end
    e_tot = floor(Int, Lp / log(2.0))
    # R26-L11: Preserve Dual derivative w.r.t. L in rem_scale while using primal Lp for e_tot
    rem_scale = exp(-(convert(T, L) - convert(T, Float64(e_tot) * log(2.0))))
    ew = (wp > 0.0 && isfinite(wp)) ? clamp(exponent(wp), -1000, 1000) : 0
    em = (mp > 0.0 && isfinite(mp)) ? clamp(exponent(mp), -1000, 1000) : 0
    sh_w = -ew
    sh_m = -e_tot - sh_w
    if em + sh_m < -1020
        sh_m = -1020 - em
        sh_w = -e_tot - sh_m
    elseif em + sh_m > 1020
        sh_m = 1020 - em
        sh_w = -e_tot - sh_m
    end
    return convert(T, (_safe_ldexp_scale(convert(T, w), sh_w) * _safe_ldexp_scale(convert(T, m), sh_m)) * rem_scale)
end
Symbolics.@register_symbolic _safe_scaled_prod(w, m, L)
Symbolics.@register_derivative _safe_scaled_prod(w, m, L) 1 _safe_scaled_prod(1.0, m, L)
Symbolics.@register_derivative _safe_scaled_prod(w, m, L) 2 _safe_scaled_prod(w, 1.0, L)
Symbolics.@register_derivative _safe_scaled_prod(w, m, L) 3 -_safe_scaled_prod(w, m, L)

@inline function _safe_scaled_div(a::Real, b::Real, L::Real)
    T = promote_type(typeof(float(a)), typeof(float(b)), typeof(float(L)))
    Lp = _primal_f64(L)
    bp = _primal_f64(b)
    if !isfinite(Lp) || !isfinite(bp) || bp == 0.0
        return zero(T)
    end
    ap = _primal_f64(a)
    e_tot = floor(Int, Lp / log(2.0))
    ea = (ap != 0.0 && isfinite(ap)) ? clamp(exponent(ap), -1074, 1023) : 0
    eb = (bp != 0.0 && isfinite(bp)) ? clamp(exponent(bp), -1074, 1023) : 0
    if a isa Union{AbstractFloat, Integer} && b isa Union{AbstractFloat, Integer} &&
       L isa Union{AbstractFloat, Integer}
        rem_scale = exp(-(Lp - Float64(e_tot) * log(2.0)))
        a_norm = _safe_ldexp_scale(convert(T, a), -ea)
        b_norm = _safe_ldexp_scale(convert(T, b), -eb)
        # Apply fractional rem_scale ∈ (0.5, 1.0] BEFORE restoring exponent to avoid
        # spurious intermediate overflow near floatmax(Float64).
        q_rem = (a_norm / b_norm) * rem_scale
        return convert(T, _safe_ldexp_scale(q_rem, (ea - eb) - e_tot))
    end
    rem_scale_T = exp(-(convert(T, L) - Float64(e_tot) * log(2.0)))
    if b isa Union{AbstractFloat, Integer}
        b_norm = _safe_ldexp_scale(convert(T, b), -eb)
        inv_b_rem = rem_scale_T / b_norm # magnitude ∈ (0.25, 1.0]
        sh = -eb - e_tot
        sh1 = (ea < -900 && sh > 0) ? min(sh, -900 - ea) : 0
        a_mid = sh1 == 0 ? convert(T, a) : _safe_ldexp_scale(convert(T, a), sh1)
        return convert(T, _safe_ldexp_scale(a_mid * inv_b_rem, sh - sh1))
    end
    # R24-M15: Normalize both `a` and `b` before dividing directly (`a_s / b_s`) so small `a`
    # cancels tiny `b` without forming an overflowing intermediate reciprocal `1 / b`.
    sh_a = (ap != 0.0 && isfinite(ap)) ? clamp(-ea, -1000, 1000) : 0
    sh_b = clamp(-eb, -1000, 1000)
    a_s = sh_a == 0 ? convert(T, a) : _safe_ldexp_scale(convert(T, a), sh_a)
    b_s = sh_b == 0 ? convert(T, b) : _safe_ldexp_scale(convert(T, b), sh_b)
    q_rem = (a_s / b_s) * rem_scale_T
    return convert(T, _safe_ldexp_scale(q_rem, (sh_b - sh_a) - e_tot))
end
Symbolics.@register_symbolic _safe_scaled_div(a, b, L)
Symbolics.@register_derivative _safe_scaled_div(a, b, L) 1 _safe_scaled_div(1.0, b, L)
Symbolics.@register_derivative _safe_scaled_div(a, b, L) 2 -_safe_div(_safe_scaled_div(a, b, L), b)
Symbolics.@register_derivative _safe_scaled_div(a, b, L) 3 -_safe_scaled_div(a, b, L)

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
    :t, :∅, :Ø, :nothing, :missing, :π, :pi, :ℯ, :Inf, :NaN, Symbol("true"), Symbol("false"),
    :__sellke_gamma__, :__sellke_sdiv__,
    :+, :-, :*, :/, :^, :÷, :%,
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
        elseif head === :comparison
            # Chained comparisons `a < b < c` place comparison operators at even argument indices!
            for idx in 1:2:length(ex.args)
                _collect_free_symbols!(out, ex.args[idx], bound, declared_params)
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
    if ex === :∅ || ex === :Ø || ex === 0 || ex === :nothing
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

function _parse_stoich_side!(d::Dict{Symbol, Int}, ex)
    if ex === :∅ || ex === :Ø || ex === 0 || ex === :nothing
        return d
    elseif ex isa Symbol
        d[ex] = get(d, ex, 0) + 1
    elseif ex isa Expr && ex.head === :call && ex.args[1] === :+
        for i in 2:length(ex.args)
            _parse_stoich_side!(d, ex.args[i])
        end
    elseif ex isa Expr && ex.head === :call && ex.args[1] === :* && length(ex.args) == 3 &&
           ex.args[2] isa Integer && ex.args[3] isa Symbol
        d[ex.args[3]] = get(d, ex.args[3], 0) + Int(ex.args[2])
    elseif ex isa Expr && ex.head === :call && ex.args[1] === :* && length(ex.args) == 3 &&
           ex.args[3] isa Integer && ex.args[2] isa Symbol
        d[ex.args[2]] = get(d, ex.args[2], 0) + Int(ex.args[3])
    else
        return nothing
    end
    return d
end

function _split_unidirectional_arrow(rx_ex)
    if rx_ex isa Expr && rx_ex.head === :(-->)
        return (rx_ex.args[1], rx_ex.args[2])
    elseif rx_ex isa Expr && rx_ex.head === :call && rx_ex.args[1] in (:(-->), :⟶, :→)
        return (rx_ex.args[2], rx_ex.args[3])
    end
    return nothing
end

function _parse_threshold_arrow(rx_ex)
    sides = _split_unidirectional_arrow(rx_ex)
    sides === nothing &&
        error("@sellke_network: `[threshold = ...]` / `(rate, ~ Dist)` requires a unidirectional `-->` reaction; got `$rx_ex`.")
    lhs_d = _parse_stoich_side!(Dict{Symbol, Int}(), sides[1])
    rhs_d = _parse_stoich_side!(Dict{Symbol, Int}(), sides[2])
    (lhs_d === nothing || rhs_d === nothing) &&
        error("@sellke_network: cannot parse stoichiometry of thresholded reaction `$rx_ex`.")
    all_sp = union(keys(lhs_d), keys(rhs_d))
    neg = Symbol[]
    pos = Symbol[]
    for sp in all_sp
        dn = get(rhs_d, sp, 0) - get(lhs_d, sp, 0)
        if dn == -1
            push!(neg, sp)
        elseif dn < -1
            error("@sellke_network: `[threshold = ...]` / `(rate, ~ Dist)` requires single-individual net consumption; got `$rx_ex`.")
        elseif dn >= 1
            push!(pos, sp)
        end
    end
    length(neg) == 1 ||
        error("@sellke_network: `[threshold = ...]` / `(rate, ~ Dist)` requires a single net-consumed source species; got `$rx_ex`.")
    dest_sym = (length(pos) == 1 && (get(rhs_d, pos[1], 0) - get(lhs_d, pos[1], 0)) == 1) ? pos[1] : nothing
    return (neg[1], dest_sym)
end

function _is_zero_source_arrow(rx_ex)::Bool
    # Check both forward `∅ --> X` / `Ø --> X` and backward `X <-- ∅` / `X <-- Ø`
    if rx_ex isa Expr && rx_ex.head === :call && length(rx_ex.args) == 3 &&
       rx_ex.args[1] in (:(<--), :⟵, :←)
        rhs = rx_ex.args[3]
        return rhs === :∅ || rhs === :Ø || rhs === 0 || rhs === :nothing
    end
    sides = _split_unidirectional_arrow(rx_ex)
    sides === nothing && return false
    lhs = sides[1]
    return lhs === :∅ || lhs === :Ø || lhs === 0 || lhs === :nothing
end

# ---------------------------------------------------------------------------
# ReMASTER-Style `:tag` Parent–Child Lineage Parser (ADR-010)
# ---------------------------------------------------------------------------

function _expr_has_lineage_tag(ex)::Bool
    ex isa Expr || return false
    if ex.head === :call && !isempty(ex.args) && ex.args[1] === :(:)
        return true
    end
    for a in ex.args
        _expr_has_lineage_tag(a) && return true
    end
    return false
end

function _split_lineage_arrow(rx_ex)
    if rx_ex isa Expr && rx_ex.head === :(-->) && length(rx_ex.args) == 2
        return (rx_ex.args[1], rx_ex.args[2], :(-->), :head)
    elseif rx_ex isa Expr && rx_ex.head === :(=>) && length(rx_ex.args) == 2
        return (rx_ex.args[1], rx_ex.args[2], :(=>), :head)
    elseif rx_ex isa Expr && rx_ex.head === :call && length(rx_ex.args) == 3 &&
           rx_ex.args[1] in (:(-->), :⟶, :→, :(=>), :⇒)
        return (rx_ex.args[2], rx_ex.args[3], rx_ex.args[1], :call)
    end
    return nothing
end

function _rebuild_lineage_arrow(lhs, rhs, op::Symbol, kind::Symbol)
    return kind === :head ? Expr(op, lhs, rhs) : Expr(:call, op, lhs, rhs)
end

# In Julia, `+` binds tighter than `:`, so `S + I:1` parses as `(:)(S + I, 1)` and
# `I:1 + I:1` parses as `(:)(I, 1 + I, 1)`. Flattening `:` and `+` in strict
# left-to-right infix order recovers the exact linear token stream for both
# unparenthesized ReMASTER notation and parenthesized `(I:1) + (I:1)`.
function _flatten_lineage_side!(tokens::Vector{Any}, ex)
    if ex isa Expr && ex.head === :call && !isempty(ex.args)
        op = ex.args[1]
        if op === :(:) || op === :+
            for i in 2:length(ex.args)
                i > 2 && push!(tokens, op)
                _flatten_lineage_side!(tokens, ex.args[i])
            end
            return tokens
        end
    end
    push!(tokens, ex)
    return tokens
end

function _parse_lineage_tag_token(tok)::Vector{Symbol}
    if tok isa QuoteNode && tok.value isa Symbol
        return Symbol[tok.value]
    elseif tok isa Symbol
        return Symbol[tok]
    elseif tok isa Integer
        return Symbol[Symbol(tok)]
    elseif tok isa Expr && tok.head === :tuple
        isempty(tok.args) &&
            throw(ArgumentError("Empty lineage tag tuple `()` is not allowed."))
        tags = Symbol[]
        for a in tok.args
            if a isa QuoteNode && a.value isa Symbol
                push!(tags, a.value)
            elseif a isa Symbol
                push!(tags, a)
            elseif a isa Integer
                push!(tags, Symbol(a))
            else
                throw(ArgumentError("Invalid lineage tag `$a` in tuple `$tok`; tags must be symbols or integers."))
            end
        end
        return tags
    else
        throw(ArgumentError("Invalid lineage tag `$tok`; expected a symbol (e.g. `:p`), integer (e.g. `:1`), or tuple of tags (e.g. `:(p1, p2)`)."))
    end
end

function _parse_lineage_side(ex; side_label::String = "side")
    if ex === :∅ || ex === :Ø || ex === 0 || ex === :nothing
        return (LineageAtom[], ex)
    end
    tokens = _flatten_lineage_side!(Any[], ex)
    raw_terms = Vector{Vector{Any}}()
    cur = Any[]
    for tok in tokens
        if tok === :+
            push!(raw_terms, cur)
            cur = Any[]
        else
            push!(cur, tok)
        end
    end
    push!(raw_terms, cur)

    atoms = LineageAtom[]
    clean_terms = Any[]
    for term in raw_terms
        if isempty(term)
            throw(ArgumentError("Empty term in lineage-annotated reaction $side_label: `$ex`."))
        elseif length(term) == 1
            t0 = term[1]
            if t0 === :∅ || t0 === :Ø || t0 === 0 || t0 === :nothing
                continue
            elseif t0 isa Symbol
                push!(atoms, LineageAtom(t0, Symbol[]))
                push!(clean_terms, t0)
            elseif t0 isa Expr && t0.head === :call && t0.args[1] === :* && length(t0.args) == 3
                if t0.args[2] isa Integer && t0.args[3] isa Symbol
                    k = Int(t0.args[2])
                    k > 0 || throw(ArgumentError("Stoichiometric coefficient must be positive; got `$t0`."))
                    for _ in 1:k
                        push!(atoms, LineageAtom(t0.args[3], Symbol[]))
                    end
                    push!(clean_terms, t0)
                elseif t0.args[3] isa Integer && t0.args[2] isa Symbol
                    k = Int(t0.args[3])
                    k > 0 || throw(ArgumentError("Stoichiometric coefficient must be positive; got `$t0`."))
                    for _ in 1:k
                        push!(atoms, LineageAtom(t0.args[2], Symbol[]))
                    end
                    push!(clean_terms, t0)
                else
                    throw(ArgumentError("Unsupported reactant/product term `$t0` in lineage-annotated reaction $side_label."))
                end
            else
                throw(ArgumentError("Unsupported reactant/product term `$t0` in lineage-annotated reaction $side_label."))
            end
        elseif length(term) == 3 && term[2] === :(:)
            sp_tok = term[1]
            tag_tok = term[3]
            if !(sp_tok isa Symbol)
                if sp_tok isa Expr && sp_tok.head === :call && sp_tok.args[1] === :*
                    throw(ArgumentError("Stoichiometric multipliers cannot be combined with lineage tags (got `$sp_tok:$tag_tok`); write explicit repeated terms such as `I:p + I:p` instead of `2I:p`."))
                else
                    throw(ArgumentError("Expected a species symbol before `:` in lineage-annotated reaction $side_label; got `$sp_tok:$tag_tok`."))
                end
            end
            if sp_tok in (:∅, :Ø, :nothing)
                throw(ArgumentError("Cannot attach a lineage tag to empty species `$sp_tok:$tag_tok`."))
            end
            tags = _parse_lineage_tag_token(tag_tok)
            push!(atoms, LineageAtom(sp_tok, tags))
            push!(clean_terms, sp_tok)
        else
            throw(ArgumentError("Malformed lineage-annotated term in $side_label: `$(join(string.(term), " "))`."))
        end
    end

    clean_ex = if isempty(clean_terms)
        :∅
    elseif length(clean_terms) == 1
        clean_terms[1]
    else
        Expr(:call, :+, clean_terms...)
    end
    return (atoms, clean_ex)
end

function _build_lineage_rule(rx_tag::Symbol, lhs::Vector{LineageAtom}, rhs::Vector{LineageAtom})::LineageRule
    lhs_tag_to_atom = Dict{Symbol, LineageAtom}()
    untagged_lhs = Symbol[]
    for a in lhs
        if isempty(a.tags)
            push!(untagged_lhs, a.species)
        elseif length(a.tags) == 1
            tg = a.tags[1]
            if haskey(lhs_tag_to_atom, tg)
                throw(ArgumentError("Duplicate lineage tag `:$tg` on LHS of reaction (each reactant individual must have a unique tag)."))
            end
            lhs_tag_to_atom[tg] = a
        else
            throw(ArgumentError("Multi-parent tuple tag `$(a.species):($(join(string.(a.tags), ", ")))` is only allowed on the RHS (product side) of a reaction."))
        end
    end

    # Cancel matched untagged LHS/RHS multiplicities so unconsumed catalysts (e.g. M in
    # `S + I:p + M --> I:p + I:p + M`) are excluded from net-consumed `resources` (F34).
    untagged_rhs_counts = Dict{Symbol, Int}()
    for a in rhs
        if isempty(a.tags)
            untagged_rhs_counts[a.species] = get(untagged_rhs_counts, a.species, 0) + 1
        end
    end
    resources = Symbol[]
    for sp in untagged_lhs
        cnt = get(untagged_rhs_counts, sp, 0)
        if cnt > 0
            untagged_rhs_counts[sp] = cnt - 1
        else
            push!(resources, sp)
        end
    end

    # Validate that every RHS tag is bound on the LHS, and index single-tag RHS occurrences
    rhs_single_by_tag = Dict{Symbol, Vector{Int}}()
    for (i, a) in enumerate(rhs)
        for tg in a.tags
            haskey(lhs_tag_to_atom, tg) ||
                throw(ArgumentError("Lineage tag `:$tg` on RHS (`$(a.species)`) is not bound on the LHS of the reaction."))
        end
        if length(a.tags) == 1
            push!(get!(rhs_single_by_tag, a.tags[1], Int[]), i)
        end
    end

    # Assign continuations (prefer first same-species RHS match) and removals
    continuations = Pair{LineageAtom, LineageAtom}[]
    removals = LineageAtom[]
    used_rhs_cont = Set{Int}()
    for a_in in lhs
        isempty(a_in.tags) && continue
        tg = a_in.tags[1]
        idxs = get(rhs_single_by_tag, tg, Int[])
        if isempty(idxs)
            push!(removals, a_in)
        else
            same_idx = findfirst(k -> rhs[k].species == a_in.species, idxs)
            cont_i = same_idx === nothing ? idxs[1] : idxs[same_idx]
            push!(continuations, a_in => rhs[cont_i])
            push!(used_rhs_cont, cont_i)
        end
    end

    # Remaining tagged RHS atoms are newborn offspring (uniparental or biparental/multi-parent)
    offspring = Pair{Vector{Symbol}, LineageAtom}[]
    for (i, a_out) in enumerate(rhs)
        isempty(a_out.tags) && continue
        if length(a_out.tags) == 1
            if !(i in used_rhs_cont)
                push!(offspring, Symbol[a_out.tags[1]] => a_out)
            end
        else
            push!(offspring, copy(a_out.tags) => a_out)
        end
    end

    # Unique uniparental donor species (used by SellkeIndividual TransmissionTree)
    donor_species::Union{Nothing, Symbol} = nothing
    if !isempty(offspring) && all(o -> length(o.first) == 1, offspring)
        donors = unique(lhs_tag_to_atom[o.first[1]].species for o in offspring)
        if length(donors) == 1
            donor_species = donors[1]
        end
    end

    # Classify lineage role
    role = if any(o -> length(o.first) >= 2, offspring)
        :biparental_birth
    elseif !isempty(offspring)
        isempty(resources) ? :birth : :transmission
    elseif !isempty(continuations) && isempty(removals)
        :transition
    elseif !isempty(removals) && isempty(continuations)
        :death
    else
        :general
    end

    return LineageRule(rx_tag, lhs, rhs, continuations, offspring, removals, resources, donor_species, role)
end

function _strip_lineage_reaction(rx_ex)
    sides = _split_lineage_arrow(rx_ex)
    sides === nothing &&
        throw(ArgumentError("ReMASTER `:tag` lineage annotations require a unidirectional forward arrow (`-->`, `→`, `⟶`, `=>`, `⇒`); bidirectional or reverse arrows are not supported: `$rx_ex`."))
    lhs_ex, rhs_ex, op, kind = sides
    lhs_atoms, clean_lhs = _parse_lineage_side(lhs_ex; side_label = "LHS")
    rhs_atoms, clean_rhs = _parse_lineage_side(rhs_ex; side_label = "RHS")
    # Fail fast if tag binding or multiplicity is invalid
    _build_lineage_rule(:_validate, lhs_atoms, rhs_atoms)
    clean_rx_ex = _rebuild_lineage_arrow(clean_lhs, clean_rhs, op, kind)
    return (clean_rx_ex, lhs_atoms, rhs_atoms)
end

function _lineage_atom_expr(a::LineageAtom)
    tags_ex = Expr(:ref, :Symbol, [QuoteNode(t) for t in a.tags]...)
    return :($(GlobalRef(Sellke, :LineageAtom))($(QuoteNode(a.species)), $tags_ex))
end

function _lineage_rule_expr(r::LineageRule)
    lhs_ex = Expr(:ref, GlobalRef(Sellke, :LineageAtom), [_lineage_atom_expr(a) for a in r.lhs]...)
    rhs_ex = Expr(:ref, GlobalRef(Sellke, :LineageAtom), [_lineage_atom_expr(a) for a in r.rhs]...)
    cont_ex = Expr(:ref, :(Pair{$(GlobalRef(Sellke, :LineageAtom)), $(GlobalRef(Sellke, :LineageAtom))}),
                   [:($(_lineage_atom_expr(p.first)) => $(_lineage_atom_expr(p.second))) for p in r.continuations]...)
    off_ex = Expr(:ref, :(Pair{Vector{Symbol}, $(GlobalRef(Sellke, :LineageAtom))}),
                  [:($(Expr(:ref, :Symbol, [QuoteNode(t) for t in p.first]...)) => $(_lineage_atom_expr(p.second))) for p in r.offspring]...)
    rem_ex = Expr(:ref, GlobalRef(Sellke, :LineageAtom), [_lineage_atom_expr(a) for a in r.removals]...)
    res_ex = Expr(:ref, :Symbol, [QuoteNode(s) for s in r.resources]...)
    donor_ex = r.donor_species === nothing ? :nothing : QuoteNode(r.donor_species)
    return :($(GlobalRef(Sellke, :LineageRule))(
        $(QuoteNode(r.rx_tag)), $lhs_ex, $rhs_ex, $cont_ex, $off_ex, $rem_ex, $res_ex,
        $donor_ex, $(QuoteNode(r.role))
    ))
end

"""
    parse_lineage_reaction(rx_ex; rx_tag::Symbol = :rx) -> Tuple{Any, LineageRule}

Parse a ReMASTER-style `:tag` lineage-annotated reaction expression (such as
`:(S + I:1 --> I:1 + I:1)`, `:(S + I:p --> I:p + E:p)`, `:(I:p --> R:p)`,
`:(X:p --> X:p + X:p)`, or `:(X:p1 + X:p2 --> X:p1 + X:p2 + X:(p1, p2))`),
returning `(clean_rx_ex, rule::LineageRule)` where `clean_rx_ex` has all `:tag`
annotations stripped for Catalyst compatibility.
"""
function parse_lineage_reaction(rx_ex; rx_tag::Symbol = :rx)
    clean_rx_ex, lhs_atoms, rhs_atoms = _strip_lineage_reaction(rx_ex)
    return (clean_rx_ex, _build_lineage_rule(rx_tag, lhs_atoms, rhs_atoms))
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

function _flatten_decl_items(raw_args)
    items = Any[]
    function _push!(x)
        x isa LineNumberNode && return nothing
        if x isa Expr && (x.head === :block || x.head === :tuple)
            for xa in x.args
                _push!(xa)
            end
        else
            push!(items, x)
        end
        return nothing
    end
    for a in raw_args
        _push!(a)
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
            for a in _flatten_decl_items(st.args[3:end])
                s = _extract_species_sym(a)
                s !== nothing && push!(sp_set, s)
            end
        end
    end
    return sp_set
end

function _extract_param_sym(a)
    if a isa Symbol
        return a
    elseif a isa Expr && a.head === :(::)
        return _extract_param_sym(a.args[1])
    elseif a isa Expr && a.head === :(=)
        return _extract_param_sym(a.args[1])
    elseif a isa Expr && a.head === :ref
        return _extract_param_sym(a.args[1])
    elseif a isa Expr && a.head === :tuple && !isempty(a.args)
        return _extract_param_sym(a.args[1])
    end
    return nothing
end

function _collect_declared_params!(p_set::Set{Symbol}, stmts)
    for st in stmts
        st isa LineNumberNode && continue
        if st isa Expr && st.head === :macrocall && st.args[1] == Symbol("@parameters")
            for a in _flatten_decl_items(st.args[3:end])
                s = _extract_param_sym(a)
                s !== nothing && push!(p_set, s)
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

# ---------------------------------------------------------------------------
# Phase-1 DSL Extensions: @for unrolling, @flow ODE compilation,
# (rate, ~ Dist) physiological thresholds, [bounds = (lo, hi)], @description
# ---------------------------------------------------------------------------

function _eval_for_iterable(ex)
    if ex isa Expr && ex.head === :call && ex.args[1] === :(:) && length(ex.args) == 3
        a = ex.args[2]
        b = ex.args[3]
        (a isa Integer && b isa Integer) ||
            error("@for range bounds must be integer literals; got `$ex`.")
        return collect(Int(a):Int(b))
    elseif ex isa Expr && ex.head === :call && ex.args[1] === :(:) && length(ex.args) == 4
        a, step, b = ex.args[2], ex.args[3], ex.args[4]
        (a isa Integer && step isa Integer && b isa Integer) ||
            error("@for range bounds must be integer literals; got `$ex`.")
        return collect(Int(a):Int(step):Int(b))
    elseif ex isa Expr && (ex.head === :tuple || ex.head === :vect)
        vals = Any[]
        for item in ex.args
            if item isa QuoteNode && item.value isa Symbol
                push!(vals, item.value)
            elseif item isa Integer || item isa Symbol
                push!(vals, item)
            else
                error("@for iterable element must be an integer or Symbol literal; got `$item`.")
            end
        end
        return vals
    else
        error("@for expects a compile-time integer range (`1:3`) or tuple/vector of Symbols/Ints (`(:child, :adult)`); got `$ex`.")
    end
end

function _parse_for_spec(spec)
    if spec isa Expr && spec.head === :call && spec.args[1] in (:in, :∈) && spec.args[2] isa Symbol
        return (spec.args[2], _eval_for_iterable(spec.args[3]))
    elseif spec isa Expr && spec.head === :(=) && spec.args[1] isa Symbol
        return (spec.args[1], _eval_for_iterable(spec.args[2]))
    else
        error("@for expects iterator binding `i in 1:K` or `g in (:a, :b)`; got `$spec`.")
    end
end

function _try_eval_const_index(ex)
    if ex isa Integer
        return ex
    elseif ex isa QuoteNode && ex.value isa Symbol
        return ex.value
    elseif ex isa Expr && ex.head === :call && length(ex.args) == 3
        op = ex.args[1]
        a = _try_eval_const_index(ex.args[2])
        b = _try_eval_const_index(ex.args[3])
        if a isa Integer && b isa Integer
            op === :+ && return a + b
            op === :- && return a - b
            op === :* && return a * b
            op === :div && b != 0 && return div(a, b)
            op === :mod && b != 0 && return mod(a, b)
        end
    elseif ex isa Expr && ex.head === :call && length(ex.args) == 2 && ex.args[1] === :-
        a = _try_eval_const_index(ex.args[2])
        a isa Integer && return -a
    end
    return nothing
end

function _try_eval_const_cond(ex)
    if ex isa Bool
        return ex
    elseif ex isa Expr && ex.head === :call && length(ex.args) == 3
        op = ex.args[1]
        a = _try_eval_const_index(ex.args[2])
        b = _try_eval_const_index(ex.args[3])
        if a !== nothing && b !== nothing
            op === :(==) && return a == b
            op === :(!=) && return a != b
            if a isa Integer && b isa Integer
                op === :(<)  && return a < b
                op === :(<=) && return a <= b
                op === :(>)  && return a > b
                op === :(>=) && return a >= b
            end
        end
    elseif ex isa Expr && ex.head === :(&&) && length(ex.args) == 2
        a = _try_eval_const_cond(ex.args[1])
        b = _try_eval_const_cond(ex.args[2])
        (a isa Bool && b isa Bool) && return a && b
    elseif ex isa Expr && ex.head === :(||) && length(ex.args) == 2
        a = _try_eval_const_cond(ex.args[1])
        b = _try_eval_const_cond(ex.args[2])
        (a isa Bool && b isa Bool) && return a || b
    elseif ex isa Expr && ex.head === :call && ex.args[1] === :! && length(ex.args) == 2
        a = _try_eval_const_cond(ex.args[2])
        a isa Bool && return !a
    end
    return nothing
end

function _subst_for_env(ex, env::Dict{Symbol, Any})
    if ex isa Symbol
        if haskey(env, ex)
            v = env[ex]
            return v isa Symbol ? QuoteNode(v) : v
        end
        return ex
    elseif ex isa Expr
        if ex.head === :ref && ex.args[1] isa Symbol
            sub_idxs = Any[_subst_for_env(a, env) for a in ex.args[2:end]]
            resolved = Any[]
            all_concrete = true
            any_bound = false
            for (orig_a, sub_a) in zip(ex.args[2:end], sub_idxs)
                if sub_a != orig_a
                    any_bound = true
                end
                cv = _try_eval_const_index(sub_a)
                if cv !== nothing
                    push!(resolved, cv)
                else
                    all_concrete = false
                    break
                end
            end
            if all_concrete && any_bound
                parts = Any[ex.args[1]]
                for rv in resolved
                    push!(parts, :_, rv)
                end
                return Symbol(parts...)
            else
                return Expr(:ref, ex.args[1], sub_idxs...)
            end
        elseif ex.head === :quote || ex.head === :inert
            return ex
        else
            return Expr(ex.head, (_subst_for_env(a, env) for a in ex.args)...)
        end
    end
    return ex
end

function _expand_if_stmt(ex::Expr)::Vector{Any}
    cond_ex = ex.args[1]
    if cond_ex isa Expr && cond_ex.head === :block
        c_args = Any[a for a in cond_ex.args if !(a isa LineNumberNode)]
        if length(c_args) == 1
            cond_ex = c_args[1]
        end
    end
    cv = _try_eval_const_cond(cond_ex)
    if cv === true
        b_true = ex.args[2]
        st_list = (b_true isa Expr && b_true.head === :block) ?
                  Any[a for a in b_true.args if !(a isa LineNumberNode)] : Any[b_true]
        return _expand_for_stmts(st_list)
    elseif cv === false
        if length(ex.args) == 3
            b_false = ex.args[3]
            if b_false isa Expr && (b_false.head === :elseif || b_false.head === :if)
                return _expand_if_stmt(b_false)
            end
            st_list = (b_false isa Expr && b_false.head === :block) ?
                      Any[a for a in b_false.args if !(a isa LineNumberNode)] : Any[b_false]
            return _expand_for_stmts(st_list)
        end
        return Any[]
    else
        return Any[ex]
    end
end

function _expand_for_stmts(stmts::Vector{Any})::Vector{Any}
    out = Any[]
    for st in stmts
        if st isa Expr && st.head === :macrocall && st.args[1] == Symbol("@for")
            raw = Any[a for a in st.args[3:end] if !(a isa LineNumberNode)]
            length(raw) >= 2 || error("@for requires iterator spec(s) and a `begin ... end` body.")
            body = raw[end]
            body isa Expr && body.head === :block ||
                error("@for body must be a `begin ... end` block.")
            spec_exprs = Any[]
            for s in raw[1:(end - 1)]
                if s isa Expr && s.head === :tuple
                    append!(spec_exprs, s.args)
                else
                    push!(spec_exprs, s)
                end
            end
            iters = [_parse_for_spec(s) for s in spec_exprs]
            function _unroll(idx::Int, env::Dict{Symbol, Any})
                if idx > length(iters)
                    for bst in body.args
                        bst isa LineNumberNode && continue
                        expanded = _subst_for_env(bst, env)
                        if expanded isa Expr && expanded.head === :macrocall && expanded.args[1] == Symbol("@for")
                            append!(out, _expand_for_stmts(Any[expanded]))
                        elseif expanded isa Expr && (expanded.head === :if || expanded.head === :elseif) && length(expanded.args) >= 2
                            append!(out, _expand_if_stmt(expanded))
                        else
                            push!(out, expanded)
                        end
                    end
                    return
                end
                var, vals = iters[idx]
                for v in vals
                    env[var] = v
                    _unroll(idx + 1, env)
                end
                delete!(env, var)
            end
            _unroll(1, Dict{Symbol, Any}())
        elseif st isa Expr && (st.head === :if || st.head === :elseif) && length(st.args) >= 2
            append!(out, _expand_if_stmt(st))
        else
            push!(out, st)
        end
    end
    return out
end

function _collect_species_from_reaction_expr!(sp_set::Set{Symbol}, ex)
    if _expr_has_lineage_tag(ex)
        sides = _split_lineage_arrow(ex)
        if sides !== nothing
            lhs_atoms, _ = _parse_lineage_side(sides[1]; side_label = "LHS")
            rhs_atoms, _ = _parse_lineage_side(sides[2]; side_label = "RHS")
            for a in lhs_atoms
                push!(sp_set, a.species)
            end
            for a in rhs_atoms
                push!(sp_set, a.species)
            end
            return sp_set
        end
    end
    if ex isa Symbol
        if !(ex in (:∅, :Ø, :nothing, :+, :*, :(-->), :(=>), :(<-->), :⟶, :→, :⇒, :⟷, :↔, :(<--), :⟵, :←))
            push!(sp_set, ex)
        end
    elseif ex isa Expr
        if ex.head === :call && ex.args[1] === :*
            # e.g., 2I or 2 * I -> last arg is species
            _collect_species_from_reaction_expr!(sp_set, ex.args[end])
        elseif ex.head === :call && ex.args[1] === :+
            for a in ex.args[2:end]
                _collect_species_from_reaction_expr!(sp_set, a)
            end
        elseif ex.head === :(-->) || ex.head === :(=>) || ex.head === :(<-->)
            _collect_species_from_reaction_expr!(sp_set, ex.args[1])
            _collect_species_from_reaction_expr!(sp_set, ex.args[2])
        elseif ex.head === :call && ex.args[1] in (:(-->), :⟶, :→, :(=>), :⇒, :(<-->), :⟷, :↔, :(<--), :⟵, :←)
            _collect_species_from_reaction_expr!(sp_set, ex.args[2])
            _collect_species_from_reaction_expr!(sp_set, ex.args[3])
        end
    end
    return sp_set
end

function _extract_rate_and_threshold(rate_ex)
    # Unified physiological delay syntax: `(rate_expr, ~ Dist), A --> B`
    if rate_ex isa Expr && rate_ex.head === :tuple && length(rate_ex.args) == 2 && _is_tilde_expr(rate_ex.args[2])
        return (true, rate_ex.args[1], rate_ex.args[2].args[2])
    end
    return (false, rate_ex, nothing)
end

function _parse_flow_item(item)
    # Form: `f(t) = u0 => rhs` or `f = u0 => rhs`
    # Note: Julia parses `f(t) = expr` with `rhs` wrapped in `Expr(:block, LineNumberNode, expr)`
    if item isa Expr && item.head === :(=)
        rhs_body = item.args[2]
        if rhs_body isa Expr && rhs_body.head === :block
            non_ln = [a for a in rhs_body.args if !(a isa LineNumberNode)]
            if length(non_ln) == 1
                rhs_body = non_ln[1]
            end
        end
        if rhs_body isa Expr && rhs_body.head === :call && rhs_body.args[1] === :(=>)
            lhs = item.args[1]
            fname = if lhs isa Symbol
                lhs
            elseif lhs isa Expr && lhs.head === :call && lhs.args[1] isa Symbol
                lhs.args[1]
            else
                error("@flow: expected `f(t) = u0 => rhs` or `f = u0 => rhs`; got `$item`.")
            end
            u0_ex = rhs_body.args[2]
            rhs_ex = rhs_body.args[3]
            return (fname, u0_ex, rhs_ex)
        end
    end
    error("@flow: expected `f(t) = u0 => rhs` or `f = u0 => rhs`; got `$item`.")
end

function _expr_uses_any_symbol(ex, syms::Set{Symbol})::Bool
    isempty(syms) && return false
    for s in syms
        _expr_uses_symbol(ex, s) && return true
    end
    return false
end

function _collect_referenced_subset!(out::Set{Symbol}, ex, candidates::Set{Symbol})
    if ex isa Symbol
        (ex in candidates) && push!(out, ex)
    elseif ex isa Expr
        if ex.head === :. || ex.head === :quote || ex.head === :inert
            return out
        elseif ex.head === :call
            for i in 2:length(ex.args)
                a = ex.args[i]
                _collect_referenced_subset!(out, (a isa Expr && a.head === :kw) ? a.args[2] : a, candidates)
            end
        elseif ex.head === :kw || ex.head === :(=)
            _collect_referenced_subset!(out, ex.args[2], candidates)
        else
            for a in ex.args
                _collect_referenced_subset!(out, a, candidates)
            end
        end
    end
    return out
end

function _build_flow_closure(expr, flow_vars::Vector{Symbol}, sp_syms::Vector{Symbol},
                             param_syms::Vector{Symbol})
    xc_s = gensym(:xc)
    xd_s = gensym(:xd)
    spidx_s = gensym(:sp_idx)
    pvec_s = gensym(:p_vec)
    pidx_s = gensym(:p_idx)
    targ = esc(:t)
    bound = Set{Symbol}(flow_vars)
    union!(bound, sp_syms)
    union!(bound, param_syms)
    push!(bound, :t)
    qexpr = _qualify_dist_calls(expr, bound)
    bindings = Expr[]
    for (i, fv) in enumerate(flow_vars)
        push!(bindings, Expr(:(=), esc(fv), :($xc_s[$i])))
    end
    for (i, sp) in enumerate(sp_syms)
        push!(bindings, Expr(:(=), esc(sp), :($xd_s[$spidx_s[$i]])))
    end
    for (i, p) in enumerate(param_syms)
        push!(bindings, Expr(:(=), esc(p), :($pvec_s[$pidx_s[$i]])))
    end
    body = isempty(bindings) ? qexpr : Expr(:let, Expr(:block, bindings...), qexpr)
    return Expr(:->, Expr(:tuple, xc_s, xd_s, spidx_s, pvec_s, pidx_s, targ), body)
end

const _INTERVENTION_ATOM_CTORS = Set{Symbol}([
    :scale_param, :set_param, :add_param, :cap_param, :floor_param,
    :transfer_pop, :pulse_pop,
])

function _qualify_iv_call(call::Expr)
    out = copy(call)
    if out.head === :call && out.args[1] isa Symbol && (out.args[1] in _INTERVENTION_ATOM_CTORS)
        out.args = Any[GlobalRef(Sellke, out.args[1]), (esc(a) for a in out.args[2:end])...]
        return out
    end
    return esc(out)
end

function _build_interventions_expr(raw_stmts::Vector{Any}; conflict_policy = QuoteNode(:algebra))
    atom_exprs = Any[]
    for line in raw_stmts
        line isa LineNumberNode && continue
        if line isa Expr && line.head === :(=) && line.args[1] isa Symbol &&
           line.args[2] isa Expr && line.args[2].head === :call
            id = line.args[1]
            call = copy(line.args[2])
            kw = Expr(:kw, :id, QuoteNode(id))
            if length(call.args) >= 2 && call.args[2] isa Expr && call.args[2].head === :parameters
                new_p = Expr(:parameters, call.args[2].args..., kw)
                call.args = Any[call.args[1], new_p, call.args[3:end]...]
            else
                call.args = Any[call.args[1], Expr(:parameters, kw), call.args[2:end]...]
            end
            push!(atom_exprs, _qualify_iv_call(call))
        elseif line isa Expr && line.head === :call
            push!(atom_exprs, _qualify_iv_call(line))
        else
            push!(atom_exprs, esc(line))
        end
    end
    return :($(GlobalRef(Sellke, :InterventionProgram))(
        $(GlobalRef(Sellke, :InterventionAtom))[$(atom_exprs...)];
        conflict_policy = $conflict_policy
    ))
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
    stmts = _expand_for_stmts(Any[a for a in block_ex.args])

    declared_species = _collect_species_names_from_block!(Set{Symbol}(), stmts)
    # Also scan reaction arrows and @branch blocks to know all species referenced by @flow / ~ Dist
    all_known_species = copy(declared_species)
    for st in stmts
        if st isa Expr && st.head === :tuple && (length(st.args) == 2 || length(st.args) == 3) && _is_reaction_arrow(st.args[2])
            _collect_species_from_reaction_expr!(all_known_species, st.args[2])
        elseif st isa Expr && st.head === :macrocall && st.args[1] == Symbol("@branch")
            bargs = [a for a in st.args[3:end] if !(a isa LineNumberNode)]
            if length(bargs) == 2 && bargs[1] isa Symbol && bargs[2] isa Expr && bargs[2].head === :block
                push!(all_known_species, bargs[1])
                for line in bargs[2].args
                    line isa LineNumberNode && continue
                    if line isa Expr && line.head === :tuple && length(line.args) == 3 && _is_reaction_arrow(line.args[3])
                        _collect_species_from_reaction_expr!(all_known_species, line.args[3])
                    end
                end
            end
        end
    end
    declared_params = _collect_declared_params!(Set{Symbol}(), stmts)
    harvested_params = Set{Symbol}()

    # Pre-scan @flow blocks so flow variable names are known when parsing reactions
    flow_entries = Tuple{Symbol, Any, Any}[]
    flow_var_names = Symbol[]
    flow_var_set = Set{Symbol}()
    for st in stmts
        if st isa Expr && st.head === :macrocall && st.args[1] == Symbol("@flow")
            for item in _unwrap_block_items(st.args[3:end])
                fname, u0_ex, rhs_ex = _parse_flow_item(item)
                fname in flow_var_set && error("@flow: duplicate flow variable `$fname`.")
                push!(flow_var_set, fname)
                push!(flow_var_names, fname)
                push!(flow_entries, (fname, u0_ex, rhs_ex))
            end
        end
    end

    catalyst_stmts = Any[]
    all_species_items = Any[]
    all_param_items = Any[]
    species_ln = LineNumberNode(0, :sellke_dsl)
    param_ln = LineNumberNode(0, :sellke_dsl)
    rx_spec_exprs = Any[]     # vector of :(tag => spec_obj)
    sp_spec_exprs = Any[]     # vector of :(sp => SpeciesSellkeSpec(...))
    lineage_rule_exprs = Any[]# vector of :(tag => LineageRule(...))
    flow_mult_exprs = Any[]   # vector of :(tag => mult_fn)
    flow_mult_sp_exprs = Any[]# vector of :(tag => Symbol[...])
    flow_mult_p_exprs = Any[] # vector of :(tag => Symbol[...])
    param_bound_exprs = Any[] # vector of :(:p => (Float64(lo), Float64(hi)))
    desc_str = ""
    embedded_iv_expr = nothing
    note_strings = String[]
    branch_sources = Set{Symbol}()
    infectivity_species = Set{Symbol}()
    susceptibility_species = Set{Symbol}()
    rx_counter = 0

    for st in stmts
        if st isa LineNumberNode
            push!(catalyst_stmts, st)
            continue
        end

        # Skip @flow blocks here (compiled below into FlowSpec)
        if st isa Expr && st.head === :macrocall && st.args[1] == Symbol("@flow")
            continue
        end

        # @description "..."
        if st isa Expr && st.head === :macrocall && st.args[1] == Symbol("@description")
            raw_d = _unwrap_block_items(st.args[3:end])
            length(raw_d) == 1 || error("@description expects a single string argument.")
            desc_str = string(raw_d[1])
            continue
        end

        # Embedded @interventions [policy] begin ... end
        if st isa Expr && st.head === :macrocall && st.args[1] == Symbol("@interventions")
            iv_args = [a for a in st.args[3:end] if !(a isa LineNumberNode)]
            pol_ex = QuoteNode(:algebra)
            block_ex_iv = iv_args[end]
            if length(iv_args) == 2
                opt = iv_args[1]
                pol_ex = if opt isa QuoteNode
                    opt
                elseif opt isa Expr && opt.head === :(=) && opt.args[1] === :conflict_policy
                    opt.args[2] isa QuoteNode ? opt.args[2] : esc(opt.args[2])
                else
                    esc(opt)
                end
            elseif length(iv_args) != 1
                error("@interventions expects `begin ... end` or `@interventions :latest_wins begin ... end`.")
            end
            raw_iv = _unwrap_block_items(Any[block_ex_iv])
            new_iv_ex = _build_interventions_expr(raw_iv; conflict_policy = pol_ex)
            embedded_iv_expr = embedded_iv_expr === nothing ? new_iv_ex :
                               :($(GlobalRef(Sellke, :compose_interventions))($embedded_iv_expr, $new_iv_ex))
            continue
        end

        # 0. Collect @parameters lines (extracting optional `[bounds = (lo, hi)]`)
        if st isa Expr && st.head === :macrocall && st.args[1] == Symbol("@parameters")
            param_ln = st.args[2]
            raw_pitems = _flatten_decl_items(st.args[3:end])
            pidx = 1
            while pidx <= length(raw_pitems)
                a = raw_pitems[pidx]
                p_head = nothing
                p_default = nothing
                p_meta = Any[]
                if a isa Expr && a.head === :tuple && length(a.args) == 2 &&
                   a.args[2] isa Expr && a.args[2].head === :vect
                    a1 = a.args[1]
                    if a1 isa Expr && a1.head === :(=)
                        p_head = a1.args[1]
                        p_default = a1.args[2]
                    else
                        p_head = a1
                    end
                    append!(p_meta, a.args[2].args)
                    pidx += 1
                elseif a isa Expr && a.head === :(=)
                    lhs_p = a.args[1]
                    rhs_p = a.args[2]
                    if rhs_p isa Expr && rhs_p.head === :ref
                        p_head = lhs_p
                        p_default = rhs_p.args[1]
                        append!(p_meta, rhs_p.args[2:end])
                        pidx += 1
                    elseif rhs_p isa Expr && rhs_p.head === :tuple && length(rhs_p.args) == 2 &&
                           rhs_p.args[2] isa Expr && rhs_p.args[2].head === :vect
                        p_head = lhs_p
                        p_default = rhs_p.args[1]
                        append!(p_meta, rhs_p.args[2].args)
                        pidx += 1
                    elseif pidx < length(raw_pitems) && raw_pitems[pidx + 1] isa Expr && raw_pitems[pidx + 1].head === :vect
                        p_head = lhs_p
                        p_default = rhs_p
                        append!(p_meta, raw_pitems[pidx + 1].args)
                        pidx += 2
                    else
                        push!(all_param_items, a)
                        pidx += 1
                        continue
                    end
                elseif a isa Expr && a.head === :ref
                    p_head = a.args[1]
                    append!(p_meta, a.args[2:end])
                    pidx += 1
                elseif pidx < length(raw_pitems) && raw_pitems[pidx + 1] isa Expr && raw_pitems[pidx + 1].head === :vect
                    p_head = a
                    append!(p_meta, raw_pitems[pidx + 1].args)
                    pidx += 2
                else
                    push!(all_param_items, a)
                    pidx += 1
                    continue
                end
                p_sym = _extract_param_sym(p_head)
                p_sym !== nothing || error("@parameters: cannot parse `$p_head`.")
                kept_pmeta = Any[]
                for m in p_meta
                    if m isa Expr && m.head === :(=) && m.args[1] === :bounds
                        bex = m.args[2]
                        (bex isa Expr && bex.head === :tuple && length(bex.args) == 2) ||
                            error("@parameters: `[bounds = (lo, hi)]` requires a 2-tuple; got `$bex`.")
                        push!(param_bound_exprs,
                              :($(QuoteNode(p_sym)) => let _lo = Float64($(esc(bex.args[1]))), _hi = Float64($(esc(bex.args[2])))
                                  (!isnan(_lo) && !isnan(_hi) && _lo <= _hi) ||
                                      throw(ArgumentError("Invalid parameter bounds [$_lo, $_hi] for `$($(QuoteNode(p_sym)))`: requires non-NaN lo <= hi."))
                                  (_lo, _hi)
                              end))
                    else
                        push!(kept_pmeta, m)
                    end
                end
                base_p = p_default === nothing ? p_head : Expr(:(=), p_head, p_default)
                push!(all_param_items, base_p)
                if !isempty(kept_pmeta)
                    push!(all_param_items, Expr(:vect, kept_pmeta...))
                end
            end
            continue
        end

        # 1. Handle @species lines with [susceptibility = ..., infectivity = ..., sellke_species = :counter]
        if st isa Expr && st.head === :macrocall && st.args[1] == Symbol("@species")
            species_ln = st.args[2]
            raw_items = _flatten_decl_items(st.args[3:end])
            idx = 1
            while idx <= length(raw_items)
                a = raw_items[idx]
                sp_head = nothing
                meta_entries = Any[]
                default_val_ex = nothing
                if a isa Expr && a.head === :tuple && length(a.args) == 2 &&
                   a.args[2] isa Expr && a.args[2].head === :vect
                    a1 = a.args[1]
                    if a1 isa Expr && a1.head === :(=)
                        sp_head = a1.args[1]
                        default_val_ex = a1.args[2]
                    else
                        sp_head = a1
                    end
                    append!(meta_entries, a.args[2].args)
                    idx += 1
                elseif a isa Expr && a.head === :(=)
                    lhs_s = a.args[1]
                    rhs_s = a.args[2]
                    if rhs_s isa Expr && rhs_s.head === :block
                        non_ln = Any[arg for arg in rhs_s.args if !(arg isa LineNumberNode)]
                        if length(non_ln) == 1
                            rhs_s = non_ln[1]
                        end
                    end
                    if rhs_s isa Expr && rhs_s.head === :ref
                        sp_head = lhs_s
                        default_val_ex = rhs_s.args[1]
                        append!(meta_entries, rhs_s.args[2:end])
                        idx += 1
                    elseif rhs_s isa Expr && rhs_s.head === :tuple && length(rhs_s.args) == 2 &&
                           rhs_s.args[2] isa Expr && rhs_s.args[2].head === :vect
                        sp_head = lhs_s
                        default_val_ex = rhs_s.args[1]
                        append!(meta_entries, rhs_s.args[2].args)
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
                push!(all_species_items, sp_emit)
                if !isempty(kept_meta)
                    push!(all_species_items, Expr(:vect, kept_meta...))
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
            if !(sp_sym in all_known_species)
                error("@sellke_network: `@infectivity` targets unknown species `$sp_sym` (not declared in `@species` or any reaction).")
            end
            if sp_sym in infectivity_species
                error("@sellke_network: duplicate `@infectivity` kernel for species `$sp_sym`.")
            end
            push!(infectivity_species, sp_sym)
            rhs_ex = eq_ex.args[2]
            k_params = Set{Symbol}()
            bound_k = union(all_known_species, Set([age_sym]))
            _collect_free_symbols!(k_params, rhs_ex, bound_k, declared_params)
            union!(harvested_params, k_params)
            k_pvec = sort!(collect(k_params))
            pdict_sym = gensym(:p_sym)
            tau_sym = gensym(:tau)
            bindings = Any[Expr(:(=), esc(age_sym), tau_sym)]
            for ps in k_pvec
                push!(bindings, Expr(:(=), esc(ps), :(Float64($pdict_sym[$(QuoteNode(ps))]))))
            end
            pdict_b = esc(gensym(:p_sym_b))
            tau_b = esc(gensym(:tau_b))
            param_bindings = Any[Expr(:(=), esc(ps), :(Float64($pdict_b[$(QuoteNode(ps))]))) for ps in k_pvec]
            k_bound_set = union(Set{Symbol}(k_pvec), Set{Symbol}([age_sym]))
            qual_rhs = _qualify_dist_calls(rhs_ex, k_bound_set)
            kfn_ex = Expr(:->, Expr(:tuple, pdict_sym, tau_sym),
                          Expr(:let, Expr(:block, bindings...), :(float($qual_rhs))))
            inner_tau = Expr(:->, Expr(:tuple, tau_b),
                             Expr(:block, Expr(:let, Expr(:block, Expr(:(=), esc(age_sym), tau_b)), :(float($qual_rhs)))))
            bind_ex = isempty(param_bindings) ?
                Expr(:->, Expr(:tuple, pdict_b), Expr(:block, inner_tau)) :
                Expr(:->, Expr(:tuple, pdict_b), Expr(:block, Expr(:let, Expr(:block, param_bindings...), inner_tau)))
            push!(sp_spec_exprs,
                :($(QuoteNode(Symbol(:infectivity_kernel_, sp_sym))) => $(GlobalRef(Sellke, :InfectivityKernel))(
                    $(QuoteNode(sp_sym)), $kfn_ex, $k_pvec, $(string(eq_ex)), $bind_ex
                )))
            continue
        end

        # 1c. Handle @susceptibility R(a) = expr (continuous waning immunity kernels)
        if st isa Expr && st.head === :macrocall && st.args[1] == Symbol("@susceptibility")
            length(st.args) >= 3 || error("@sellke_network: `@susceptibility` expects `@susceptibility R(a) = expr`.")
            eq_ex = st.args[3]
            (eq_ex isa Expr && eq_ex.head === :(=) && eq_ex.args[1] isa Expr && eq_ex.args[1].head === :call && length(eq_ex.args[1].args) == 2) ||
                error("@sellke_network: `@susceptibility` expects `@susceptibility Species(a) = expr`; got `$eq_ex`.")
            sp_sym = eq_ex.args[1].args[1]
            age_sym = eq_ex.args[1].args[2]
            (sp_sym isa Symbol && age_sym isa Symbol) ||
                error("@sellke_network: `@susceptibility` requires symbol species and age variable; got `$(eq_ex.args[1])`.")
            if !(sp_sym in all_known_species)
                error("@sellke_network: `@susceptibility` targets unknown species `$sp_sym` (not declared in `@species` or any reaction).")
            end
            if sp_sym in susceptibility_species
                error("@sellke_network: duplicate `@susceptibility` kernel for species `$sp_sym`.")
            end
            push!(susceptibility_species, sp_sym)
            rhs_ex = eq_ex.args[2]
            k_params = Set{Symbol}()
            bound_k = union(all_known_species, Set([age_sym]))
            _collect_free_symbols!(k_params, rhs_ex, bound_k, declared_params)
            union!(harvested_params, k_params)
            k_pvec = sort!(collect(k_params))
            pdict_sym = gensym(:p_sym)
            age_var_sym = gensym(:age)
            bindings = Any[Expr(:(=), esc(age_sym), age_var_sym)]
            for ps in k_pvec
                push!(bindings, Expr(:(=), esc(ps), :(Float64($pdict_sym[$(QuoteNode(ps))]))))
            end
            pdict_b = esc(gensym(:p_sym_b))
            age_b = esc(gensym(:age_b))
            param_bindings = Any[Expr(:(=), esc(ps), :(Float64($pdict_b[$(QuoteNode(ps))]))) for ps in k_pvec]
            k_bound_set = union(Set{Symbol}(k_pvec), Set{Symbol}([age_sym]))
            qual_rhs = _qualify_dist_calls(rhs_ex, k_bound_set)
            kfn_ex = Expr(:->, Expr(:tuple, pdict_sym, age_var_sym),
                          Expr(:let, Expr(:block, bindings...), :(float($qual_rhs))))
            inner_age = Expr(:->, Expr(:tuple, age_b),
                             Expr(:block, Expr(:let, Expr(:block, Expr(:(=), esc(age_sym), age_b)), :(float($qual_rhs)))))
            bind_ex = isempty(param_bindings) ?
                Expr(:->, Expr(:tuple, pdict_b), Expr(:block, inner_age)) :
                Expr(:->, Expr(:tuple, pdict_b), Expr(:block, Expr(:let, Expr(:block, param_bindings...), inner_age)))
            push!(sp_spec_exprs,
                :($(QuoteNode(Symbol(:susceptibility_kernel_, sp_sym))) => $(GlobalRef(Sellke, :SusceptibilityKernel))(
                    $(QuoteNode(sp_sym)), $kfn_ex, $k_pvec, $(string(eq_ex)), $bind_ex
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
                if _expr_uses_symbol(d_ex, :t) || _expr_uses_symbol(w_ex, :t)
                    error("@sellke_network: enabling-time-dependent `t` expressions inside `@branch $src_sym` are not yet supported; use standalone `~ Dist(t)` exits.")
                end
                b_has_lineage = _expr_has_lineage_tag(rx_ex)
                b_lhs_atoms = LineageAtom[]
                b_rhs_atoms = LineageAtom[]
                if b_has_lineage
                    rx_ex, b_lhs_atoms, b_rhs_atoms = _strip_lineage_reaction(rx_ex)
                end
                s_parsed, dest_parsed = _parse_reaction_arrow(rx_ex)
                s_parsed === src_sym ||
                    error("@sellke_network: `@branch $src_sym` reaction source `$s_parsed` does not match `$src_sym`.")

                rx_counter = Threads.atomic_add!(_SELLKE_DSL_TAG_COUNTER, 1) + 1
                tag = Symbol(:sellke_br_, src_sym, :_, rx_counter)
                if b_has_lineage
                    push!(lineage_rule_exprs, :($(QuoteNode(tag)) => $(_lineage_rule_expr(_build_lineage_rule(tag, b_lhs_atoms, b_rhs_atoms)))))
                end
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
            # Guard against literal `:Inf` (which Catalyst would parse as an undeclared parameter)
            # or literal `0` mean (which would produce `1 / 0 = Inf` -> `0 * Inf = NaN` at u = 0).
            # Exclude zero-weight infinite-mean branches from zeroing out the remaining branches.
            _is_lit_pos_w(ex) = (ex isa Real && Float64(ex) > 0.0)
            _is_lit_inf_m(ex) = (ex === :Inf) || (ex isa Real && isinf(Float64(ex)))
            has_lit_inf_br = any(i -> _is_lit_inf_m(b_mean_exprs[i]) && _is_lit_pos_w(b_w_exprs[i]), eachindex(b_tags))
            b_mean_clean = Any[_is_lit_inf_m(m) ? Inf : m for m in b_mean_exprs]
            has_lit_zero_br = all(m -> (m isa Real && Float64(m) == 0.0), b_mean_clean)

            for i in eachindex(b_tags)
                q_ex = if has_lit_inf_br
                    0.0
                elseif has_lit_zero_br
                    1.0
                elseif length(b_tags) == 1
                    :(ifelse(($(b_w_exprs[i])) > 0.0, 1.0 / ($(b_mean_clean[i])), 0.0))
                else
                    # Jointly log-exponent-scaled equivalent of w_i / sum_j(w_j * m_j):
                    # overflow-free, underflow-free, infinite-mean-safe, ForwardDiff-safe at w_i = 0,
                    # and Symbolics-7 differentiable via @register_derivative.
                    L_terms = Any[:(__sellke_lprod__($(b_w_exprs[j]), $(b_mean_clean[j]))) for j in eachindex(b_tags)]
                    L_max_ex = foldl((a, b) -> :(max($a, $b)), L_terms)
                    d_terms = Any[:(__sellke_sprod__($(b_w_exprs[j]), $(b_mean_clean[j]), $L_max_ex)) for j in eachindex(b_tags)]
                    denom_ex = Expr(:call, :+, d_terms...)
                    :(__sellke_sdivL__($(b_w_exprs[i]), $denom_ex, $L_max_ex))
                end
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

            # Strip and validate ReMASTER-style `:tag` parent-child lineage annotations (ADR-010)
            has_lineage = _expr_has_lineage_tag(rx_ex)
            lin_lhs_atoms = LineageAtom[]
            lin_rhs_atoms = LineageAtom[]
            if has_lineage
                rx_ex, lin_lhs_atoms, lin_rhs_atoms = _strip_lineage_reaction(rx_ex)
            end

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

            # Also check unified physiological-threshold syntax: `(rate_expr, ~ Dist), A --> B`
            is_rate_thresh, rate_inner_ex, tuple_thresh_ex = _extract_rate_and_threshold(rate_ex)
            if is_rate_thresh
                threshold_ex === nothing ||
                    error("@sellke_network: cannot specify both `(rate, ~ Dist)` and `[threshold = ...]` on `$rx_ex`.")
                threshold_ex = tuple_thresh_ex
                rate_ex = rate_inner_ex
            end

            has_flow_dep = _expr_uses_any_symbol(rate_ex, flow_var_set)

            is_tilde, dist_ex, mr_ex = is_rate_thresh ? (false, nothing, nothing) : _extract_tilde_and_meanrate(rate_ex)
            if is_tilde
                threshold_ex === nothing ||
                    error("@sellke_network: cannot combine `~ Dist` with `[threshold = ...]` on the same reaction `$rx_ex`.")
                src_sym, dest_sym = _parse_reaction_arrow(rx_ex)
                src_sym === nothing && error("@sellke_network: `~ Dist` cannot be placed on a zero-source immigration reaction `$rx_ex`.")
                rx_counter = Threads.atomic_add!(_SELLKE_DSL_TAG_COUNTER, 1) + 1
                tag = Symbol(:sellke_rx_, rx_counter)

                r_params = Set{Symbol}()
                _collect_free_symbols!(r_params, dist_ex, union(all_known_species, flow_var_set), declared_params)
                mr_ex !== nothing && _collect_free_symbols!(r_params, mr_ex, union(all_known_species, flow_var_set), declared_params)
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
                        if m_sub === :Inf || (m_sub isa Real && isinf(Float64(m_sub)))
                            0.0
                        elseif m_sub isa Real && Float64(m_sub) == 0.0
                            1.0
                        else
                            :(1 / ($m_sub))
                        end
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
                if has_lineage
                    push!(lineage_rule_exprs, :($(QuoteNode(tag)) => $(_lineage_rule_expr(_build_lineage_rule(tag, lin_lhs_atoms, lin_rhs_atoms)))))
                end
                continue
            elseif threshold_ex !== nothing
                src_sym, dest_sym = _parse_threshold_arrow(rx_ex)
                rx_counter = Threads.atomic_add!(_SELLKE_DSL_TAG_COUNTER, 1) + 1
                tag = Symbol(:sellke_thresh_rx_, rx_counter)

                t_params = Set{Symbol}()
                _collect_free_symbols!(t_params, threshold_ex, union(all_known_species, flow_var_set), declared_params)
                union!(harvested_params, t_params)
                t_pvec = sort!(collect(t_params))

                cat_rate_ex = rate_ex
                if has_flow_dep
                    f_sp = sort!(collect(_collect_referenced_subset!(Set{Symbol}(), rate_ex, all_known_species)))
                    f_params = Set{Symbol}()
                    _collect_free_symbols!(f_params, rate_ex, union(all_known_species, flow_var_set), declared_params)
                    union!(harvested_params, f_params)
                    f_pvec = sort!(collect(f_params))
                    mult_fn_ex = _build_flow_closure(rate_ex, flow_var_names, f_sp, f_pvec)
                    push!(flow_mult_exprs, :($(QuoteNode(tag)) => $mult_fn_ex))
                    push!(flow_mult_sp_exprs, :($(QuoteNode(tag)) => $f_sp))
                    push!(flow_mult_p_exprs, :($(QuoteNode(tag)) => $f_pvec))
                    cat_rate_ex = 1.0
                end

                new_meta = _merge_misc_bracket(meta_ex, tag, role)
                push!(catalyst_stmts, Expr(:tuple, cat_rate_ex, rx_ex, new_meta))

                d_fn_ex = _build_param_closure(threshold_ex, t_pvec)
                dest_q = dest_sym === nothing ? :nothing : QuoteNode(dest_sym)
                push!(rx_spec_exprs,
                    :($(QuoteNode(tag)) => $(GlobalRef(Sellke, :ThresholdSpec))(
                        $(QuoteNode(tag)), $(QuoteNode(src_sym)), $dest_q,
                        $d_fn_ex, $t_pvec, $(string(threshold_ex))
                    )))
                if has_lineage
                    push!(lineage_rule_exprs, :($(QuoteNode(tag)) => $(_lineage_rule_expr(_build_lineage_rule(tag, lin_lhs_atoms, lin_rhs_atoms)))))
                end
                continue
            elseif has_flow_dep
                if (rx_ex isa Expr && rx_ex.head === :(=>)) ||
                   (rx_ex isa Expr && rx_ex.head === :call && rx_ex.args[1] in (:(=>), :⇒, :(<-->), :⟷, :↔))
                    error("@sellke_network: reactions whose rate references `@flow` variable(s) must use unidirectional mass-action `-->` arrows (not `=>` or `<-->`); got `$rx_ex`.")
                end
                if _is_zero_source_arrow(rx_ex)
                    error("@sellke_network: `@flow`-dependent reaction rates are not supported on zero-source entry reactions (`∅ --> X`); got `$rx_ex`.")
                end
                rx_counter = Threads.atomic_add!(_SELLKE_DSL_TAG_COUNTER, 1) + 1
                tag = Symbol(:sellke_flow_rx_, rx_counter)
                f_sp = sort!(collect(_collect_referenced_subset!(Set{Symbol}(), rate_ex, all_known_species)))
                f_params = Set{Symbol}()
                _collect_free_symbols!(f_params, rate_ex, union(all_known_species, flow_var_set), declared_params)
                union!(harvested_params, f_params)
                f_pvec = sort!(collect(f_params))
                mult_fn_ex = _build_flow_closure(rate_ex, flow_var_names, f_sp, f_pvec)
                push!(flow_mult_exprs, :($(QuoteNode(tag)) => $mult_fn_ex))
                push!(flow_mult_sp_exprs, :($(QuoteNode(tag)) => $f_sp))
                push!(flow_mult_p_exprs, :($(QuoteNode(tag)) => $f_pvec))
                new_meta = _merge_misc_bracket(meta_ex, tag, role)
                push!(catalyst_stmts, Expr(:tuple, 1.0, rx_ex, new_meta))
                if has_lineage
                    push!(lineage_rule_exprs, :($(QuoteNode(tag)) => $(_lineage_rule_expr(_build_lineage_rule(tag, lin_lhs_atoms, lin_rhs_atoms)))))
                end
                continue
            elseif role !== nothing
                rx_counter = Threads.atomic_add!(_SELLKE_DSL_TAG_COUNTER, 1) + 1
                tag = Symbol(:sellke_role_rx_, rx_counter)
                new_meta = _merge_misc_bracket(meta_ex, tag, role)
                push!(catalyst_stmts, Expr(:tuple, rate_ex, rx_ex, new_meta))
                if has_lineage
                    push!(lineage_rule_exprs, :($(QuoteNode(tag)) => $(_lineage_rule_expr(_build_lineage_rule(tag, lin_lhs_atoms, lin_rhs_atoms)))))
                end
                continue
            elseif has_lineage
                rx_counter = Threads.atomic_add!(_SELLKE_DSL_TAG_COUNTER, 1) + 1
                tag = Symbol(:sellke_lin_rx_, rx_counter)
                new_meta = _merge_misc_bracket(meta_ex, tag, nothing)
                push!(catalyst_stmts, Expr(:tuple, rate_ex, rx_ex, new_meta))
                push!(lineage_rule_exprs, :($(QuoteNode(tag)) => $(_lineage_rule_expr(_build_lineage_rule(tag, lin_lhs_atoms, lin_rhs_atoms)))))
                continue
            end
        end

        # 4. Pass all other Catalyst statements through verbatim
        push!(catalyst_stmts, st)
    end

    # Compile @flow entries into FlowSpec expression if any
    flow_spec_ex = nothing
    if !isempty(flow_entries)
        u0_fn_exprs = Any[]
        rhs_fn_exprs = Any[]
        rhs_sp_exprs = Any[]
        rhs_p_exprs = Any[]
        bound_all = union(all_known_species, flow_var_set)
        for (_, u0_ex, rhs_ex) in flow_entries
            u0_p = Set{Symbol}()
            _collect_free_symbols!(u0_p, u0_ex, bound_all, declared_params)
            union!(harvested_params, u0_p)
            push!(u0_fn_exprs, _build_param_closure(u0_ex, sort!(collect(u0_p))))

            r_sp = sort!(collect(_collect_referenced_subset!(Set{Symbol}(), rhs_ex, all_known_species)))
            r_p = Set{Symbol}()
            _collect_free_symbols!(r_p, rhs_ex, bound_all, declared_params)
            union!(harvested_params, r_p)
            r_pvec = sort!(collect(r_p))
            push!(rhs_fn_exprs, _build_flow_closure(rhs_ex, flow_var_names, r_sp, r_pvec))
            push!(rhs_sp_exprs, r_sp)
            push!(rhs_p_exprs, r_pvec)
        end
        flow_spec_ex = :($(GlobalRef(Sellke, :FlowSpec))(
            $flow_var_names,
            Any[$(u0_fn_exprs...)],
            Any[$(rhs_fn_exprs...)],
            Vector{Symbol}[$(rhs_sp_exprs...)],
            Vector{Symbol}[$(rhs_p_exprs...)],
            Dict{Symbol, Any}($(flow_mult_exprs...)),
            Dict{Symbol, Vector{Symbol}}($(flow_mult_sp_exprs...)),
            Dict{Symbol, Vector{Symbol}}($(flow_mult_p_exprs...))
        ))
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
            notes = note_strings,
            flow_spec_ex = flow_spec_ex,
            param_bound_exprs = param_bound_exprs,
            description = desc_str,
            embedded_iv_expr = embedded_iv_expr,
            lineage_rule_exprs = lineage_rule_exprs)
end

function _emit_sellke_network(cat_call, parsed)
    rn_sym = gensym(:sellke_rn)
    wrapped_cat = Expr(:let,
                       Expr(:block,
                            Expr(:(=), esc(:__sellke_gamma__), GlobalRef(SpecialFunctions, :gamma)),
                            Expr(:(=), esc(:__sellke_sdiv__), GlobalRef(Sellke, :_safe_div)),
                            Expr(:(=), esc(:__sellke_lprod__), GlobalRef(Sellke, :_safe_log_prod)),
                            Expr(:(=), esc(:__sellke_sprod__), GlobalRef(Sellke, :_safe_scaled_prod)),
                            Expr(:(=), esc(:__sellke_sdivL__), GlobalRef(Sellke, :_safe_scaled_div))),
                       esc(cat_call))
    has_any_meta = !isempty(parsed.rx_spec_exprs) || !isempty(parsed.sp_spec_exprs) ||
                   !isempty(parsed.notes) || parsed.flow_spec_ex !== nothing ||
                   !isempty(parsed.param_bound_exprs) || !isempty(parsed.description) ||
                   parsed.embedded_iv_expr !== nothing || !isempty(parsed.lineage_rule_exprs)
    if !has_any_meta
        return wrapped_cat
    end
    rx_dict_ex = :(Dict{Symbol, Any}($(parsed.rx_spec_exprs...)))
    sp_dict_ex = :(Dict{Symbol, Any}($(parsed.sp_spec_exprs...)))
    notes_ex = parsed.notes
    flow_ex = parsed.flow_spec_ex === nothing ? :nothing : parsed.flow_spec_ex
    bounds_ex = :(Dict{Symbol, Tuple{Float64, Float64}}($(parsed.param_bound_exprs...)))
    desc_ex = parsed.description
    iv_ex = parsed.embedded_iv_expr === nothing ? :nothing : parsed.embedded_iv_expr
    lin_dict_ex = :(Dict{Symbol, $(GlobalRef(Sellke, :LineageRule))}($(parsed.lineage_rule_exprs...)))
    return quote
        $rn_sym = $wrapped_cat
        $(GlobalRef(Sellke, :set_sellke_metadata))(
            $rn_sym,
            $(GlobalRef(Sellke, :SellkeSystemMetadata))(
                $rx_dict_ex, $sp_dict_ex, $notes_ex,
                $flow_ex, $bounds_ex, $desc_ex, $iv_ex, $lin_dict_ex
            )
        )
    end
end

"""
    @sellke_network [name] begin ... end

Strict superset of `Catalyst.@reaction_network` adding:
- Non-exponential passage times (`~ Dist`, enabling-time `~ Dist(t)`)
- Generalized physiological delays (`(rate, ~ Dist), A --> B` or `[threshold = Dist]`)
- ReMASTER-style `:tag` parent–child lineage annotations (`S + I:1 --> I:1 + I:1`,
  `S + I:p --> I:p + E:p`, `I:p --> R:p`, `X:p1 + X:p2 --> X:p1 + X:p2 + X:(p1, p2)`)
- Declarative continuous ODE flows (`@flow f(t) = u0 => rhs`)
- Compile-time indexed loops with literal bounds (`@for i in 1:3 begin ... end`, `@for g in (:child, :adult) begin ... end`)
- Explicit branching-then-sojourn (`@branch`)
- Species heterogeneity (`[susceptibility = Dist]`, `[infectivity = Dist]`, `[sellke_species = :counter]`)
- Age-of-infection kernels (`@infectivity I(τ) = ...`)
- Parameter `[bounds = (lo, hi)]`, `@description "..."`, and embedded `@interventions`

Returns a genuine `Catalyst.ReactionSystem` whose reaction rates form a
moment-and-routing-matched Markovian surrogate for single-exit and `@branch`
compartments (ADR-001; for simultaneous competing non-exponential exits, use
`surrogate_rates_competing` or the `approximate = :markov_surrogate` converters),
carrying typed `SellkeSystemMetadata` for exact simulation in `Sellke.jl`.
"""
macro sellke_network(ex)
    parsed = _parse_sellke_block(ex)
    cat_call = Expr(:macrocall, GlobalRef(Catalyst, Symbol("@reaction_network")), __source__, parsed.lowered_block)
    return _emit_sellke_network(cat_call, parsed)
end

macro sellke_network(name, ex)
    parsed = _parse_sellke_block(ex)
    cat_call = Expr(:macrocall, GlobalRef(Catalyst, Symbol("@reaction_network")), __source__, name, parsed.lowered_block)
    return _emit_sellke_network(cat_call, parsed)
end

"""
    @sellke_component [name] begin ... end

Construct an incomplete composable `Catalyst.ReactionSystem` component (wrapping
`Catalyst.@network_component`) with full `@sellke_network` DSL features, reaction-level
`sellke_rx` linkage, and `SellkeSystemMetadata` (including ReMASTER `:tag` `LineageRule`s).

Compose two components with `complete(sellke_extend(c1, c2))` while retaining 1-to-1
reaction-level metadata for non-conflicting surviving reactions through `adapt_reaction_system`,
`stratify`, and `SellkeIndividual` (conflicting `LineageRule` annotations or mixed
tagged/untagged structurally identical reactions — including numerically equivalent rates,
rational/floating symbolic rate coefficients, and stoichiometries such as `1` vs `1.0`,
`2β` vs `2.0β`, or `β/2` vs `0.5β` — within or across components merged by `sellke_extend`
are rejected symmetrically in both argument orders as `ArgumentError`, while canonically
equivalent identical-rule reactions are deduplicated to a single reaction and single
`LineageRule` with pruned duplicate tags).
"""
macro sellke_component(ex)
    parsed = _parse_sellke_block(ex)
    cat_call = Expr(:macrocall, GlobalRef(Catalyst, Symbol("@network_component")), __source__, parsed.lowered_block)
    return _emit_sellke_network(cat_call, parsed)
end

macro sellke_component(name, ex)
    parsed = _parse_sellke_block(ex)
    cat_call = Expr(:macrocall, GlobalRef(Catalyst, Symbol("@network_component")), __source__, name, parsed.lowered_block)
    return _emit_sellke_network(cat_call, parsed)
end
