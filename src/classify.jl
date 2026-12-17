# ===========================================================================
# Two-Pass Structural & Parametric Classification (ADR-005)
# ===========================================================================

"""
    SheddingSpec

Proved environmental / pathogen shedding metadata for the Milestone 2b Level-1
shed-species extension (`T19`, ADR-005 §4).
"""
struct SheddingSpec
    shed_species::Vector{Int}      # species indices w ∈ W_shed ⊆ U
    shed_rates::Matrix{Float64}    # |U| × |W_shed| per-capita shedding rate ρ_{u,w} >= 0
    clearance_rates::Vector{Float64} # |W_shed| constant clearance rate δ_w > 0 (w --> ∅)
end

"""
    Level1Data

Numeric matrices and autonomous progression data compiled for models certified
at `level == :final_size` (L1.0–L1.7, plus optional proved shed-species extension).
"""
struct Level1Data
    classes::Vector{Int}          # species indices of driven compartments D
    infectious::Vector{Int}       # species indices c ∈ C ⊆ U with β_ac > 0 for some a
    autonomous::Vector{Int}       # species indices u ∈ U
    B::Matrix{Float64}            # |D| × |C| per-capita infection rate matrix β_{ac}
    P::Matrix{Float64}            # |D| × (|U| + 1) destination probabilities (last col = ∅)
    rates::Matrix{Float64}        # |U| × (|U| + 1) autonomous CTMC exit rates (last col = ∅)
    shedding::Union{Nothing, SheddingSpec}
end

Level1Data(classes, infectious, autonomous, B, P, rates) =
    Level1Data(classes, infectious, autonomous, B, P, rates, nothing)

"""
    StructuralClassification

Output of Pass 1 (`classify_structure(adapted)`): parameter-independent structural
analysis of an `AdaptedSystem`, cached per `ReactionSystem`.
"""
struct StructuralClassification
    adapted::AdaptedSystem
    reaction_kinds::Vector{Symbol}            # :move, :exit, :entry, :general_rtc
    reaction_sources::Vector{Union{Int, Nothing}}
    reaction_dests::Vector{Union{Int, Nothing}}
    driven::Vector{Int}                       # species indices in D
    autonomous::Vector{Int}                   # species indices in U
    classic::Bool                             # Property P2: no infectious dependency lies in D
    per_capita_hazards::Vector{Any}           # symbolic h_r (exact ∂a/∂x_a when linear in source, else a/x_a)
    linear_in_source::BitVector               # true iff ∂²a/∂x_a² ≡ 0 and a|_{x_a=0} ≡ 0
    counter_indices::Vector{Int}              # verified projected counter species
    conserved_normalizers::Vector{Vector{Int}}# proved conserved linear combinations
    structural_reasons::Vector{String}
end

"""
    _ReportCache

Internal thread-safe lazy cache attached to each `CompilationReport` so repeated
`solve(prob, ...)` / `final_size(report, ...)` calls reuse compiled `RuntimeGeneratedFunction`
evaluators, autonomous exit tables, heterogeneity distributions, and driven exit plans
without re-running symbolic substitution or code generation.
"""
mutable struct _ReportCache
    lock::ReentrantLock
    propensities::Any
    auto_exits_dict::Any
    auto_exits_vec::Any
    het_dists::Any
    infectivity_kernels::Any
    driven_plans::Dict{Symbol, Any}
    l1_inf_pos_vec::Any
    has_nonexp::Union{Nothing, Bool}
    age_cdf_tables::Dict{Any, Any}
    discrete_plans::Dict{Any, Any}
    iv_epoch_reports::Dict{Any, Any}
    obs_evals::Dict{Symbol, Any}
    donor_linearity::Dict{Symbol, Any}
    sellke_ll_struct::Dict{Symbol, Any}
end

_ReportCache() = _ReportCache(ReentrantLock(), nothing, nothing, nothing, nothing, nothing,
                              Dict{Symbol, Any}(), nothing, nothing,
                              Dict{Any, Any}(), Dict{Any, Any}(),
                              Dict{Any, Any}(), Dict{Symbol, Any}(),
                              Dict{Symbol, Any}(), Dict{Symbol, Any}())

const _NON_INFECTION_ROLES = (
    :death, :mortality, :vaccination, :waning, :recovery, :migration,
    :non_infection, :maturation, :birth, :demography, :removal, :quarantine, :other
)

"""
    CompilationReport

Output of Pass 2 (`classify_params(struct_info, pmap; ...)` or `classify(rn, pmap; ...)`).
Reports exact classification level, `classic` flag, active equivalence contract,
proof status, pruned zero-rate reactions, and human-readable `reasons`.
"""
struct CompilationReport
    structural::StructuralClassification
    level::Symbol                             # :final_size, :trajectory, :rtc, :unsupported
    classic::Bool
    equivalence::Symbol                       # :counts, :labelled, :coupled
    proof_status::Symbol                      # :proved, :runtime_checked, :assumed
    pruned_reactions::Vector{Symbol}
    active_reactions::Vector{Int}
    param_values::Dict{Any, Float64}
    level1::Union{Nothing, Level1Data}
    reasons::Vector{String}
    warnings::Vector{String}
    cache::_ReportCache
    allow_shed_species::Bool
    kept_param_rxs::Set{Int}
end

function CompilationReport(structural::StructuralClassification,
                           level::Symbol,
                           classic::Bool,
                           equivalence::Symbol,
                           proof_status::Symbol,
                           pruned_reactions::Vector{Symbol},
                           active_reactions::Vector{Int},
                           param_values::Dict{Any, Float64},
                           level1::Union{Nothing, Level1Data},
                           reasons::Vector{String},
                           warnings::Vector{String};
                           allow_shed_species::Bool = false,
                           kept_param_rxs::Set{Int} = Set{Int}())
    return CompilationReport(structural, level, classic, equivalence, proof_status,
                             pruned_reactions, active_reactions, param_values,
                             level1, reasons, warnings, _ReportCache(), allow_shed_species,
                             kept_param_rxs)
end

function _get_cached_propensities(report::CompilationReport)
    c = report.cache
    p = Base.@lock c.lock c.propensities
    p !== nothing && return p
    return Base.@lock _SYMBOLICS_LOCK begin
        p2 = Base.@lock c.lock c.propensities
        p2 !== nothing && return p2
        cp = compile_propensities(report.structural.adapted, report.param_values)
        Base.@lock c.lock begin
            c.propensities = cp
        end
        cp
    end
end

function _get_cached_has_nonexp(report::CompilationReport)::Bool
    c = report.cache
    Base.@lock c.lock begin
        if c.has_nonexp === nothing
            c.has_nonexp = _has_nonexponential_metadata(report.structural.adapted)
        end
        return c.has_nonexp::Bool
    end
end

function _get_cached_l1_inf_pos(report::CompilationReport)::Vector{Int}
    c = report.cache
    Base.@lock c.lock begin
        if c.l1_inf_pos_vec === nothing
            n_sp = length(report.structural.adapted.species)
            vec = zeros(Int, n_sp)
            l1 = report.level1
            if l1 !== nothing
                for (idx, sp) in enumerate(l1.infectious)
                    vec[sp] = idx
                end
            end
            c.l1_inf_pos_vec = vec
        end
        return c.l1_inf_pos_vec::Vector{Int}
    end
end

function Base.show(io::IO, rep::CompilationReport)
    println(io, "Sellke CompilationReport")
    println(io, "  level        : ", rep.level)
    println(io, "  classic      : ", rep.classic)
    println(io, "  equivalence  : ", rep.equivalence)
    println(io, "  proof_status : ", rep.proof_status)
    sps = rep.structural.adapted.species_names
    println(io, "  driven (D)   : ", [sps[i] for i in rep.structural.driven])
    println(io, "  autonomous(U): ", [sps[i] for i in rep.structural.autonomous])
    if !isempty(rep.pruned_reactions)
        println(io, "  pruned (0)   : ", rep.pruned_reactions)
    end
    if !isempty(rep.reasons)
        println(io, "  reasons:")
        for r in rep.reasons
            println(io, "    - ", r)
        end
    end
    if !isempty(rep.warnings)
        println(io, "  warnings:")
        for w in rep.warnings
            println(io, "    ! ", w)
        end
    end
end

# ---------------------------------------------------------------------------
# Symbolic helpers (Symbolics v7 / SymbolicUtils v4 safe)
# ---------------------------------------------------------------------------

function _eval_sym_const_tree(v)
    if v isa Number
        return Float64(v)
    elseif Symbolics.SymbolicUtils.isconst(v)
        c = Symbolics.SymbolicUtils.unwrap_const(v)
        return c isa Number ? Float64(c) : nothing
    elseif Symbolics.iscall(v)
        op = Symbolics.operation(v)
        raw_args = Symbolics.arguments(v)
        if op === ifelse && length(raw_args) == 3
            c = _eval_sym_const_tree(Symbolics.unwrap(raw_args[1]))
            c === nothing && return nothing
            return c != 0.0 ? _eval_sym_const_tree(Symbolics.unwrap(raw_args[2])) :
                              _eval_sym_const_tree(Symbolics.unwrap(raw_args[3]))
        end
        vals = Vector{Any}(undef, length(raw_args))
        for i in eachindex(raw_args)
            ai = _eval_sym_const_tree(Symbolics.unwrap(raw_args[i]))
            ai === nothing && return nothing
            vals[i] = ai
        end
        res = try
            op(vals...)
        catch
            return nothing
        end
        return res isa Number ? Float64(res) : nothing
    end
    return nothing
end

function _extract_const_float(expr)
    v = Symbolics.unwrap(expr)
    val = _eval_sym_const_tree(v)
    val !== nothing && return val
    try
        s = Symbolics.unwrap(Symbolics.simplify(Symbolics.expand(expr)))
        return _eval_sym_const_tree(s)
    catch
        return nothing
    end
end

function _depends_on_var(expr, var)
    vars = Symbolics.get_variables(expr)
    return any(v -> isequal(v, var), vars)
end

function _depends_on_any_species(expr, sps::Vector{Any})
    vars = Symbolics.get_variables(expr)
    return any(v -> any(sp -> isequal(v, sp), sps), vars)
end

function _has_nonsmooth_on_var(ex, x)::Bool
    u = Symbolics.unwrap(ex)
    Symbolics.iscall(u) || return false
    op = Symbolics.operation(u)
    args = Symbolics.arguments(u)
    if op === ifelse && length(args) == 3
        _depends_on_var(args[1], x) && return true
        return _has_nonsmooth_on_var(args[2], x) || _has_nonsmooth_on_var(args[3], x)
    elseif op === min || op === max || op === abs || op === sign || op === clamp ||
           op === floor || op === ceil || op === round || op === trunc ||
           op === div || op === rem || op === mod || op === fld || op === cld ||
           op === (<) || op === (<=) || op === (>) || op === (>=) || op === (==) || op === (!=)
        return any(a -> _depends_on_var(a, x), args)
    end
    return any(a -> _has_nonsmooth_on_var(a, x), args)
end

"""
Check symbolically whether `expr` is linear in variable `x` with zero constant term:
`∂²expr/∂x² ≡ 0` and `expr|_{x=0} ≡ 0`.
Returns `(true, ∂expr/∂x)` if proved linear with zero intercept, else `(false, expr / x)`.
"""
function _linear_factor_in(expr, x)
    if !_depends_on_var(expr, x)
        return (false, expr / x)
    end
    d1 = Symbolics.derivative(expr, x)
    d2 = Symbolics.derivative(d1, x)
    if _is_symbolically_zero(d2) && !_depends_on_var(d1, x)
        at0 = Symbolics.substitute(expr, Dict(x => 0); fold = Val(true))
        if _is_symbolically_zero(at0) &&
           (!_has_nonsmooth_on_var(expr, x) || _is_symbolically_zero(expr - x * d1))
            return (true, d1)
        end
    end
    return (false, expr / x)
end

"""
Check whether integer vector `v` lies in the row space of `claws` (conservation laws matrix).
"""
function _is_conserved_combination(v::Vector{Int}, claws::Matrix{Int})
    isempty(claws) && return false
    # Check if rank([claws; v']) == rank(claws) using rational arithmetic (exact)
    A = Rational{BigInt}.(claws)
    aug = vcat(A, reshape(Rational{BigInt}.(v), 1, :))
    return _rational_rank(aug) == _rational_rank(A)
end

function _rational_rank(M::Matrix{Rational{BigInt}})
    A = copy(M)
    m, n = size(A)
    r = 0
    for col in 1:n
        r == m && break
        piv = findfirst(row -> A[row, col] != 0, (r + 1):m)
        piv === nothing && continue
        piv += r
        r += 1
        if piv != r
            A[r, :], A[piv, :] = A[piv, :], A[r, :]
        end
        pv = A[r, col]
        for j in col:n
            A[r, j] //= pv
        end
        for row in (r + 1):m
            f = A[row, col]
            f == 0 && continue
            for j in col:n
                A[row, j] -= f * A[r, j]
            end
        end
    end
    return r
end

# ---------------------------------------------------------------------------
# Pass 1: Structural Classification (parameter-independent)
# ---------------------------------------------------------------------------

"""
    classify_structure(adapted::AdaptedSystem;
                       counter_species = Symbol[],
                       declared_normalizers = Vector{Vector{Int}}()) -> StructuralClassification

Pass 1 of the two-pass ADR-005 classifier (parameter-independent, cached per system).
Operates strictly on `adapted.reactions[r].propensity_expr` (`jumpratelaw`) and
`net` stoichiometry.
"""
function classify_structure(adapted::AdaptedSystem;
                            counter_species::AbstractVector{Symbol} = Symbol[],
                            declared_normalizers::AbstractVector{<:AbstractVector{<:Integer}} = Vector{Int}[])
    return Base.@lock _SYMBOLICS_LOCK _classify_structure_impl(
        adapted; counter_species = counter_species, declared_normalizers = declared_normalizers)
end

function _classify_structure_impl(adapted::AdaptedSystem;
                                  counter_species::AbstractVector{Symbol} = Symbol[],
                                  declared_normalizers::AbstractVector{<:AbstractVector{<:Integer}} = Vector{Int}[])
    reasons = String[]
    n_sp = length(adapted.species)
    n_rx = length(adapted.reactions)

    # Validate declared counter species (including DSL `[sellke_species = :counter]` tags)
    all_counters = collect(Symbol, counter_species)
    if adapted.system_metadata !== nothing
        for (sp_sym, sp_spec) in adapted.system_metadata.species_specs
            if sp_spec isa SpeciesSellkeSpec && sp_spec.is_counter && !(sp_sym in all_counters)
                push!(all_counters, sp_sym)
            end
        end
    end
    counter_set = Set{Int}()
    for cname in all_counters
        ci = findfirst(==(cname), adapted.species_names)
        if ci === nothing
            push!(reasons, "Structural: declared counter species `$cname` not found in system.")
            continue
        end
        used_in_rate = any(rx -> ci in rx.dependencies, adapted.reactions)
        if used_in_rate
            push!(reasons, "Structural: declared counter species `$cname` appears in a reaction propensity and cannot be projected out.")
        else
            push!(counter_set, ci)
        end
    end

    # Prove any declared normalizers via Catalyst.conservationlaws (ADR-005 §1)
    proved_normalizers = Vector{Int}[]
    for norm_vec in declared_normalizers
        nv = Int.(norm_vec)
        if length(nv) != n_sp || !_is_conserved_combination(nv, adapted.conservation_laws)
            push!(reasons, "Structural: declared normalizer `$nv` is NOT a conservation law of `netstoichmat`.")
        else
            push!(proved_normalizers, nv)
        end
    end

    # Classify each reaction's net stoichiometry (excluding verified pure counters)
    rx_kinds   = Vector{Symbol}(undef, n_rx)
    rx_sources = Vector{Union{Int, Nothing}}(undef, n_rx)
    rx_dests   = Vector{Union{Int, Nothing}}(undef, n_rx)
    h_exprs    = Vector{Any}(undef, n_rx)
    lin_src    = falses(n_rx)

    for (r, rx) in enumerate(adapted.reactions)
        eff_net = [p for p in rx.net if !(p.first in counter_set)]
        neg = [p for p in eff_net if p.second < 0]
        pos = [p for p in eff_net if p.second > 0]

        if length(neg) == 1 && neg[1].second == -1 && length(pos) == 1 && pos[1].second == 1
            rx_kinds[r]   = :move
            rx_sources[r] = neg[1].first
            rx_dests[r]   = pos[1].first
        elseif length(neg) == 1 && neg[1].second == -1 && isempty(pos)
            rx_kinds[r]   = :exit
            rx_sources[r] = neg[1].first
            rx_dests[r]   = nothing
        elseif isempty(neg) && length(pos) == 1 && pos[1].second == 1
            rx_kinds[r]   = :entry
            rx_sources[r] = nothing
            rx_dests[r]   = pos[1].first
        elseif isempty(neg) && isempty(pos) && !isempty(rx.net)
            # Pure counter-increment reaction (e.g. `θ, I --> I + Tests` with `Tests` tagged as counter)
            rx_kinds[r]   = :entry
            rx_sources[r] = nothing
            rx_dests[r]   = nothing
        else
            rx_kinds[r]   = :general_rtc
            rx_sources[r] = nothing
            rx_dests[r]   = nothing
        end

        src = rx_sources[r]
        if src !== nothing
            if _is_symbolically_zero(rx.propensity_expr)
                lin_src[r] = true
                h_exprs[r] = 0
            else
                is_lin, h = _linear_factor_in(rx.propensity_expr, adapted.species[src])
                lin_src[r] = is_lin
                h_exprs[r] = h
            end
        else
            lin_src[r] = false
            h_exprs[r] = rx.propensity_expr
        end
    end

    # Partition species into driven (D) vs autonomous (U)
    # A species X is driven iff at least one outgoing move/exit has per-capita hazard depending
    # on some species, carries a generalized `[threshold = Dist]` (`ThresholdSpec`) clock,
    # or references a declarative `@flow` continuous state variable.
    thresh_tags = Set{Symbol}()
    flow_tags = Set{Symbol}()
    dwell_tags = Set{Symbol}()
    dwell_pairs = Set{Tuple{Symbol, Union{Symbol, Nothing}}}()
    branch_srcs = Set{Symbol}()
    if adapted.system_metadata !== nothing
        for (k, v) in adapted.system_metadata.reaction_specs
            if v isa ThresholdSpec
                push!(thresh_tags, v.rx_tag)
            elseif v isa PassageSpec
                push!(dwell_tags, v.rx_tag)
                v.source !== :_ && push!(dwell_pairs, (v.source, v.dest))
            elseif v isa BranchSpec
                push!(branch_srcs, v.source)
                for bt in v.rx_tags
                    push!(dwell_tags, bt)
                end
            end
        end
        if adapted.system_metadata.flow_spec !== nothing
            for k in keys(adapted.system_metadata.flow_spec.rx_multipliers)
                push!(flow_tags, k)
            end
        end
    end
    driven = Int[]
    autonomous = Int[]
    for si in 1:n_sp
        si in counter_set && continue
        si_sym = adapted.species_names[si]
        is_driven = false
        for r in 1:n_rx
            rx_sources[r] == si || continue
            rx_misc = adapted.reactions[r].misc
            if (!isempty(thresh_tags) || !isempty(flow_tags)) && rx_misc isa NamedTuple && haskey(rx_misc, :sellke_rx) &&
               ((rx_misc.sellke_rx in thresh_tags) || (rx_misc.sellke_rx in flow_tags))
                is_driven = true
                break
            end
            if !lin_src[r]
                # Nonlinear in source => per-capita hazard depends on x_si
                is_driven = true
                break
            end
            if _depends_on_any_species(h_exprs[r], adapted.species)
                is_driven = true
                break
            end
            # Time-dependent Markov rate (e.g. `γ*(1 + 0.3*cos(0.1*t)), I --> R`) without an explicit
            # `~ Dist(t)` PassageSpec/BranchSpec cannot compile as a constant-rate autonomous exit;
            # classify as driven so time-varying SellkeHybrid / converters integrate it directly.
            if adapted.reactions[r].time_dependent
                rtag_td = (rx_misc isa NamedTuple && haskey(rx_misc, :sellke_rx)) ? Symbol(rx_misc.sellke_rx) : nothing
                d_td = rx_dests[r]
                dsym_td = d_td === nothing ? nothing : adapted.species_names[d_td]
                has_exp_dwell_td = (rtag_td !== nothing && rtag_td in dwell_tags) ||
                                   ((si_sym, dsym_td) in dwell_pairs) ||
                                   (si_sym in branch_srcs)
                if !has_exp_dwell_td
                    is_driven = true
                    break
                end
            end
        end
        if is_driven
            push!(driven, si)
        else
            push!(autonomous, si)
        end
    end

    # Compute `classic::Bool` from actual propensity dependencies of driven exits (ADR-005 §1):
    # Collect all species other than `src` appearing in h_r (plus `src` if it is a catalyst of its own exit).
    driven_set = Set(driven)
    external_drivers = Set{Int}()
    for r in 1:n_rx
        src = rx_sources[r]
        (src !== nothing && src in driven_set) || continue
        vars = Symbolics.get_variables(h_exprs[r])
        for (si, sp) in enumerate(adapted.species)
            if any(v -> isequal(v, sp), vars)
                # Exclude `src` ONLY when `lin_src[r]` proved ∂h_r/∂x_src ≡ 0 (no self-dependence in h_r)
                is_self_cat = any(c -> c.first == src, adapted.reactions[r].catalysts)
                if si != src || is_self_cat || !lin_src[r]
                    push!(external_drivers, si)
                end
            end
        end
    end
    classic = isempty(intersect(external_drivers, driven_set))

    return StructuralClassification(
        adapted,
        rx_kinds,
        rx_sources,
        rx_dests,
        driven,
        autonomous,
        classic,
        h_exprs,
        lin_src,
        sort!(collect(counter_set)),
        proved_normalizers,
        reasons,
    )
end

# ---------------------------------------------------------------------------
# Pass 2: Parametric Classification & L1.0–L1.7 Symbolic Certification
# ---------------------------------------------------------------------------

"""
Check L1.7 on directed graph over `U ∪ {∅}` (where index `|U|+1` is the sink `∅`):
No infectious compartment `c ∈ C` may reach a closed communicating class (SCC with no
outgoing edge to another SCC) that contains any infectious compartment. Equivalently,
every infectious compartment reachable from any infectious compartment must be able to
escape to a non-infectious absorbing/sink set (i.e. a closed SCC free of infectious nodes).
"""
function _check_l1_7_finite_infectiousness(rates::Matrix{Float64}, inf_local_indices::Vector{Int})
    nU = size(rates, 1)
    sink = nU + 1
    nV = sink

    # Adjacency list over 1:nV (sink has no outgoing edges)
    adj = [Int[] for _ in 1:nV]
    for u in 1:nU
        for v in 1:nV
            if rates[u, v] > 0.0
                push!(adj[u], v)
            end
        end
    end

    # Iterative Tarjan's SCC algorithm (zero recursion stack overflow, no boxed counter)
    idx_counter = 0
    indices = fill(-1, nV)
    lowlink = fill(0, nV)
    onstack = falses(nV)
    tarjan_stack = Int[]
    sccs = Vector{Vector{Int}}()
    comp_of = fill(0, nV)
    call_stack = Tuple{Int, Int}[] # (node, next_adj_index)

    for start_v in 1:nV
        indices[start_v] != -1 && continue
        idx_counter += 1
        indices[start_v] = idx_counter
        lowlink[start_v] = idx_counter
        push!(tarjan_stack, start_v)
        onstack[start_v] = true
        push!(call_stack, (start_v, 1))

        while !isempty(call_stack)
            v, ai = call_stack[end]
            neighbors = adj[v]
            if ai <= length(neighbors)
                call_stack[end] = (v, ai + 1)
                w = neighbors[ai]
                if indices[w] == -1
                    idx_counter += 1
                    indices[w] = idx_counter
                    lowlink[w] = idx_counter
                    push!(tarjan_stack, w)
                    onstack[w] = true
                    push!(call_stack, (w, 1))
                elseif onstack[w]
                    lowlink[v] = min(lowlink[v], indices[w])
                end
            else
                pop!(call_stack)
                if !isempty(call_stack)
                    parent_v = call_stack[end][1]
                    lowlink[parent_v] = min(lowlink[parent_v], lowlink[v])
                end
                if lowlink[v] == indices[v]
                    scc = Int[]
                    cid = length(sccs) + 1
                    while true
                        w = pop!(tarjan_stack)
                        onstack[w] = false
                        comp_of[w] = cid
                        push!(scc, w)
                        w == v && break
                    end
                    push!(sccs, scc)
                end
            end
        end
    end

    # Identify closed SCCs (no outgoing edge to a different SCC)
    n_scc = length(sccs)
    is_closed = trues(n_scc)
    for u in 1:nV
        cu = comp_of[u]
        for w in adj[u]
            if comp_of[w] != cu
                is_closed[cu] = false
                break
            end
        end
    end

    # Any infectious compartment in a closed SCC fails L1.7
    bad = Int[]
    for c in inf_local_indices
        if is_closed[comp_of[c]]
            push!(bad, c)
        end
    end
    return bad
end

"""
Diagnostic numeric probe cross-checking linearity `a(x) == x_a * sum(κ_c * x_c)` on
a small integer grid using the cached Pass-1 runtime-parameter propensity evaluator
(zero per-call LLVM compilation). Used strictly for rejection/diagnostics, never for certification.
"""
function _diagnostic_linearity_probe(cp::CompiledPropensities, rx_idx::Int, n_sps::Int,
                                     src_idx::Int, u_indices::Vector{Int}, kappas::Vector{Float64},
                                     rates_buf::Vector{Float64})
    x = zeros(Float64, n_sps)
    for step in 1:12
        for j in 1:n_sps
            x[j] = Float64(mod(step * 7 + j * 13, 17))
        end
        x[src_idx] = Float64(mod(step * 3, 11) + 1)
        cp(rates_buf, x, 0.0)
        got = rates_buf[rx_idx]
        expected = x[src_idx] * sum(kappas[k] * x[u_indices[k]] for k in eachindex(u_indices); init = 0.0)
        if !isapprox(got, expected; atol = 1e-10, rtol = 1e-10)
            return false
        end
    end
    return true
end

"""
    classify_params(sc::StructuralClassification, pmap;
                    equivalence::Symbol = :counts,
                    allow_assumed::Bool = false) -> CompilationReport

Pass 2 of the two-pass ADR-005 classifier. Binds `pmap`, prunes identically zero
reactions, certifies L1.0–L1.7 symbolically, and enforces the requested equivalence
contract (`:counts`, `:labelled`, `:coupled`) without silent downgrading.
"""
function classify_params(sc::StructuralClassification, pmap;
                         equivalence::Symbol = :counts,
                         allow_assumed::Bool = false,
                         allow_shed_species::Bool = false,
                         keep_params::AbstractSet{Symbol} = Set{Symbol}())
    return Base.@lock _SYMBOLICS_LOCK _classify_params_impl(
        sc, pmap; equivalence = equivalence,
        allow_assumed = allow_assumed, allow_shed_species = allow_shed_species,
        keep_params = keep_params)
end

function _classify_params_impl(sc::StructuralClassification, pmap;
                               equivalence::Symbol = :counts,
                               allow_assumed::Bool = false,
                               allow_shed_species::Bool = false,
                               keep_params::AbstractSet{Symbol} = Set{Symbol}())
    if !(equivalence in (:counts, :labelled, :coupled))
        throw(ArgumentError("Invalid equivalence contract `:$equivalence`; expected `:counts`, `:labelled`, or `:coupled`."))
    end

    adapted = sc.adapted
    pdict = resolve_parameters(adapted, pmap)
    reasons = copy(sc.structural_reasons)
    warnings = String[]

    sps = adapted.species
    sp_names = adapted.species_names
    n_rx = length(adapted.reactions)

    # Identify symbolic parameters protected from zero-pruning (e.g., targeted by interventions)
    keep_param_syms = Any[]
    if !isempty(keep_params)
        for (p_sym, p_nm) in zip(adapted.parameters, adapted.parameter_names)
            if p_nm in keep_params
                push!(keep_param_syms, p_sym)
            end
        end
    end

    # Precollect all `:sellke_rx` tags actually present on `adapted.reactions` so metadata specs
    # are matched strictly by `rx_tag` when tag-bound (`@sellke_network`) and fall back to
    # `(src, dst)` endpoint matching ONLY for unresolved untagged `with_sellke` specs.
    all_rx_tags = Set{Symbol}()
    rx_tags_vec = Vector{Union{Nothing, Symbol}}(undef, n_rx)
    for r in 1:n_rx
        rmisc = adapted.reactions[r].misc
        rt = (rmisc isa NamedTuple && haskey(rmisc, :sellke_rx) && rmisc.sellke_rx isa Symbol) ? rmisc.sellke_rx : nothing
        rx_tags_vec[r] = rt
        rt !== nothing && push!(all_rx_tags, rt)
    end

    # Identify @branch reactions whose weights evaluate to <= 0.0 (zero-weight deactivation -> avoid 0/0 NaN)
    # and protect live PassageSpec / positive-weight BranchSpec reactions from surrogate-rate zero-pruning!
    zero_branch_rxs = Set{Int}()
    protected_dwell_rxs = Set{Int}()
    if adapted.system_metadata !== nothing
        p_sym_cls = Dict{Symbol, Float64}(
            adapted.parameter_names[i] => pdict[adapted.parameters[i]]
            for i in eachindex(adapted.parameters)
        )
        for (_, v) in adapted.system_metadata.reaction_specs
            if v isa PassageSpec
                if v.rx_tag in all_rx_tags
                    for r in 1:n_rx
                        rx_tags_vec[r] === v.rx_tag && push!(protected_dwell_rxs, r)
                    end
                elseif v.source !== :_
                    for r in 1:n_rx
                        rx_tags_vec[r] === nothing || continue
                        r_src = sc.reaction_sources[r]
                        r_src === nothing && continue
                        sp_names[r_src] === v.source || continue
                        r_dst = sc.reaction_dests[r]
                        d_sym = r_dst === nothing ? nothing : sp_names[r_dst]
                        d_sym === v.dest && push!(protected_dwell_rxs, r)
                    end
                end
            elseif v isa BranchSpec
                has_tag_match = any(tg -> tg in all_rx_tags, v.rx_tags)
                for bi in eachindex(v.rx_tags)
                    wfn = v.weight_fns[bi]
                    wv = try
                        Float64(wfn isa Number ? wfn : wfn(p_sym_cls))
                    catch
                        NaN
                    end
                    is_nonzero = !isfinite(wv) || wv != 0.0
                    btag = v.rx_tags[bi]
                    bdest = v.dests[bi]
                    if has_tag_match
                        for r in 1:n_rx
                            if rx_tags_vec[r] === btag
                                push!(is_nonzero ? protected_dwell_rxs : zero_branch_rxs, r)
                            end
                        end
                    else
                        for r in 1:n_rx
                            rx_tags_vec[r] === nothing || continue
                            r_src = sc.reaction_sources[r]
                            r_src === nothing && continue
                            sp_names[r_src] === v.source || continue
                            r_dst = sc.reaction_dests[r]
                            d_sym = r_dst === nothing ? nothing : sp_names[r_dst]
                            if d_sym === bdest
                                push!(is_nonzero ? protected_dwell_rxs : zero_branch_rxs, r)
                            end
                        end
                    end
                end
            end
        end
    end

    # Prune zero-rate reactions after parameter substitution (unless protected by keep_params or live dwell specs)
    pruned = Symbol[]
    active = Int[]
    kept_zero_rxs = Set{Int}()
    kept_param_rxs = Set{Int}()
    pdict_nonkept = isempty(keep_param_syms) ? pdict :
                    Dict{Any, Float64}(k => v for (k, v) in pdict if !any(kp -> isequal(k, kp), keep_param_syms))
    sub_props = Vector{Any}(undef, n_rx)
    sub_hs    = Vector{Any}(undef, n_rx)
    sub_hs_kept = Vector{Any}(undef, n_rx)
    for r in 1:n_rx
        is_zero_br = !isempty(zero_branch_rxs) && (r in zero_branch_rxs)
        is_dwell_prot = !isempty(protected_dwell_rxs) && (r in protected_dwell_rxs)
        sp_expr = is_zero_br ? 0 : Symbolics.substitute(adapted.reactions[r].propensity_expr, pdict)
        sub_props[r] = sp_expr
        is_kept = !isempty(keep_param_syms) && let vars = Symbolics.get_variables(adapted.reactions[r].propensity_expr)
            any(v -> any(kp -> isequal(v, kp), keep_param_syms), vars)
        end
        is_zero_r = is_zero_br || (!is_dwell_prot && _is_symbolically_zero(sp_expr))
        if !is_kept && is_zero_r
            push!(pruned, adapted.reactions[r].id)
            sub_hs[r] = 0
            sub_hs_kept[r] = 0
        else
            push!(active, r)
            is_kept && push!(kept_param_rxs, r)
            is_kept && is_zero_r && push!(kept_zero_rxs, r)
            sub_hs[r] = is_zero_br ? 0 : Symbolics.substitute(sc.per_capita_hazards[r], pdict)
            sub_hs_kept[r] = is_zero_br ? 0 : (is_kept ? Symbolics.substitute(sc.per_capita_hazards[r], pdict_nonkept) : sub_hs[r])
        end
    end

    # Check if any active reaction is :general_rtc
    has_general_rtc = any(r -> sc.reaction_kinds[r] == :general_rtc, active)
    if has_general_rtc
        bad_ids = [adapted.reactions[r].id for r in active if sc.reaction_kinds[r] == :general_rtc]
        push!(reasons, "L2.1: higher-order or multi-individual reaction(s) $(bad_ids) admit no single-individual lift (RTC only).")
        if equivalence == :counts
            return CompilationReport(sc, :rtc, false, equivalence, :proved, pruned, active, pdict, nothing, reasons, warnings; allow_shed_species = allow_shed_species, kept_param_rxs = kept_param_rxs)
        else
            push!(reasons, "Contract `:$equivalence` forbids falling back to reaction-level RTC.")
            return CompilationReport(sc, :unsupported, false, equivalence, :proved, pruned, active, pdict, nothing, reasons, warnings; allow_shed_species = allow_shed_species, kept_param_rxs = kept_param_rxs)
        end
    end

    # Recompute active driven/autonomous sets (in case zero-pruning deactivated an exit!)
    counter_set = Set(sc.counter_indices)
    thresh_tags = Set{Symbol}()
    flow_tags = Set{Symbol}()
    dwell_tags2 = Set{Symbol}()
    dwell_pairs2 = Set{Tuple{Symbol, Union{Symbol, Nothing}}}()
    branch_srcs2 = Set{Symbol}()
    if adapted.system_metadata !== nothing
        for (_, v) in adapted.system_metadata.reaction_specs
            if v isa ThresholdSpec
                push!(thresh_tags, v.rx_tag)
            elseif v isa PassageSpec
                push!(dwell_tags2, v.rx_tag)
                v.source !== :_ && push!(dwell_pairs2, (v.source, v.dest))
            elseif v isa BranchSpec
                push!(branch_srcs2, v.source)
                for bt in v.rx_tags
                    push!(dwell_tags2, bt)
                end
            end
        end
        if adapted.system_metadata.flow_spec !== nothing
            for k in keys(adapted.system_metadata.flow_spec.rx_multipliers)
                push!(flow_tags, k)
            end
        end
    end
    active_driven = Int[]
    active_auto   = Int[]
    for si in eachindex(sps)
        si in counter_set && continue
        si_sym = adapted.species_names[si]
        is_dr = false
        for r in active
            sc.reaction_sources[r] == si || continue
            rx_misc = adapted.reactions[r].misc
            if (!isempty(thresh_tags) || !isempty(flow_tags)) && rx_misc isa NamedTuple && haskey(rx_misc, :sellke_rx) &&
               ((rx_misc.sellke_rx in thresh_tags) || (rx_misc.sellke_rx in flow_tags))
                is_dr = true
                break
            end
            if !sc.linear_in_source[r] || _depends_on_any_species(sub_hs_kept[r], sps)
                is_dr = true
                break
            end
            if adapted.reactions[r].time_dependent
                rtag_td = (rx_misc isa NamedTuple && haskey(rx_misc, :sellke_rx)) ? Symbol(rx_misc.sellke_rx) : nothing
                d_td = sc.reaction_dests[r]
                dsym_td = d_td === nothing ? nothing : adapted.species_names[d_td]
                has_exp_dwell_td = (rtag_td !== nothing && rtag_td in dwell_tags2) ||
                                   ((si_sym, dsym_td) in dwell_pairs2) ||
                                   (si_sym in branch_srcs2)
                if !has_exp_dwell_td
                    is_dr = true
                    break
                end
            end
        end
        if is_dr
            push!(active_driven, si)
        else
            push!(active_auto, si)
        end
    end

    driven_set = Set(active_driven)
    auto_set   = Set(active_auto)
    # Recompute classic on active reactions (including @flow species dependencies)
    ext_drivers = Set{Int}()
    for r in active
        src = sc.reaction_sources[r]
        (src !== nothing && src in driven_set) || continue
        vars = Symbolics.get_variables(sub_hs_kept[r])
        for (si, sp) in enumerate(sps)
            if any(v -> isequal(v, sp), vars)
                is_self_cat = any(c -> c.first == src, adapted.reactions[r].catalysts)
                if si != src || is_self_cat || !sc.linear_in_source[r]
                    push!(ext_drivers, si)
                end
            end
        end
    end
    if adapted.system_metadata !== nothing && adapted.system_metadata.flow_spec !== nothing
        fspec = adapted.system_metadata.flow_spec
        sp_idx_map = Dict(nm => i for (i, nm) in enumerate(sp_names))
        for sp_list in values(fspec.rx_mult_species)
            for s in sp_list
                si = get(sp_idx_map, s, 0)
                si > 0 && push!(ext_drivers, si)
            end
        end
        for sp_list in fspec.rhs_species
            for s in sp_list
                si = get(sp_idx_map, s, 0)
                si > 0 && push!(ext_drivers, si)
            end
        end
    end
    classic_active = isempty(intersect(ext_drivers, driven_set))

    # --- Evaluate L1.1 through L1.7 ---
    l1_ok = isempty(reasons)
    if !isempty(kept_zero_rxs)
        l1_ok = false
        push!(reasons, "L1: intervention-protected zero-rate reaction(s) require time-scheduled trajectory execution.")
    end

    # L1.1: No active :entry reactions (unless proved shed-species extension enabled);
    # no spontaneous (species-independent) exits from D
    shed_entry_records = Tuple{Int, Int, Float64}[]  # (shedder_sp, shed_sp, ρ)
    shed_sp_set = Set{Int}()

    for r in active
        rx = adapted.reactions[r]
        if sc.reaction_kinds[r] == :entry
            dst = sc.reaction_dests[r]
            proved_shed = false
            if allow_shed_species && dst !== nothing && dst in auto_set && !rx.time_dependent
                # Check if prop_r = ρ * x_u for a single autonomous u != dst
                vars = Symbolics.get_variables(sub_props[r])
                dep_sps = [si for (si, sp) in enumerate(sps) if any(v -> isequal(v, sp), vars)]
                if length(dep_sps) == 1 && (dep_sps[1] in auto_set) && dep_sps[1] != dst
                    u_sh = dep_sps[1]
                    ok_lin, coeff_ex = _linear_factor_in(sub_props[r], sps[u_sh])
                    if ok_lin
                        ρ_val = _extract_const_float(coeff_ex)
                        if ρ_val !== nothing && isfinite(ρ_val) && ρ_val > 0.0
                            # Verify all active exits of `dst` are constant exponential sink exits `dst --> ∅`
                            # and shedder `u_sh` does not carry [infectivity] heterogeneity (entry reactions use raw counts)
                            dst_outs = [rr for rr in active if sc.reaction_sources[rr] == dst]
                            dst_sym = sp_names[dst]
                            u_sh_sym = sp_names[u_sh]
                            dst_nonexp = any(dst_outs) do rr
                                m = adapted.reactions[rr].misc
                                (m isa NamedTuple && haskey(m, :dwell) && m.dwell !== :exponential) && return true
                                if adapted.system_metadata !== nothing
                                    rtag = (m isa NamedTuple && haskey(m, :sellke_rx)) ? m.sellke_rx : nothing
                                    for (_, v) in adapted.system_metadata.reaction_specs
                                        if v isa PassageSpec && ((rtag !== nothing && v.rx_tag === rtag) || (v.source === dst_sym && v.dest === nothing))
                                            return true
                                        elseif v isa BranchSpec && v.source === dst_sym
                                            return true
                                        end
                                    end
                                end
                                return false
                            end
                            shedder_has_het_inf = adapted.system_metadata !== nothing &&
                                haskey(adapted.system_metadata.species_specs, u_sh_sym) &&
                                let sv = adapted.system_metadata.species_specs[u_sh_sym]
                                    sv isa SpeciesSellkeSpec && sv.infectivity !== nothing
                                end
                            dst_has_het_inf = adapted.system_metadata !== nothing &&
                                haskey(adapted.system_metadata.species_specs, dst_sym) &&
                                let sv = adapted.system_metadata.species_specs[dst_sym]
                                    sv isa SpeciesSellkeSpec && sv.infectivity !== nothing
                                end
                            all_sink = !isempty(dst_outs) && !dst_nonexp && !shedder_has_het_inf && !dst_has_het_inf &&
                                       all(rr -> sc.reaction_dests[rr] === nothing &&
                                           !adapted.reactions[rr].time_dependent &&
                                           !_depends_on_any_species(sub_hs[rr], sps), dst_outs)
                            if all_sink
                                proved_shed = true
                                push!(shed_entry_records, (u_sh, dst, ρ_val))
                                push!(shed_sp_set, dst)
                            end
                        end
                    end
                end
            end
            if !proved_shed
                l1_ok = false
                dst_lbl = dst === nothing ? :counter : sp_names[dst]
                push!(reasons, "L1.1: active entry reaction `$(rx.id)` (`$(rx.rate_expr)` -> `$(dst_lbl)`) violates closed population.")
            end
        elseif sc.reaction_sources[r] !== nothing && sc.reaction_sources[r] in driven_set
            src_r = sc.reaction_sources[r]
            # Check if exit is spontaneous (no species in h_r and linear in source)
            if sc.linear_in_source[r] && !_depends_on_any_species(sub_hs_kept[r], sps)
                l1_ok = false
                push!(reasons, "L1.1/L1.4: spontaneous (non-infectious) exit `$(rx.id)` from driven compartment `$(sp_names[src_r])`.")
            end
            # Level-1 final_size has a single threshold per susceptible class and cannot combine
            # `[susceptibility]` or donor `[infectivity]` heterogeneity with a non-infection role-tagged driven exit.
            rx_m = rx.misc
            if adapted.system_metadata !== nothing &&
               rx_m isa NamedTuple && haskey(rx_m, :sellke_role) &&
               Symbol(rx_m.sellke_role) in _NON_INFECTION_ROLES
                sp_specs = adapted.system_metadata.species_specs
                if haskey(sp_specs, sp_names[src_r])
                    sv_r = sp_specs[sp_names[src_r]]
                    if sv_r isa SpeciesSellkeSpec && sv_r.susceptibility !== nothing
                        l1_ok = false
                        push!(reasons, "L1.4: `[susceptibility]` heterogeneity on `$(sp_names[src_r])` cannot combine with non-infection role-tagged exit `$(rx.id)` in Level-1 `final_size`.")
                    end
                end
                for sp_idx in eachindex(sps)
                    if haskey(sp_specs, sp_names[sp_idx])
                        sv_j = sp_specs[sp_names[sp_idx]]
                        if sv_j isa SpeciesSellkeSpec && sv_j.infectivity !== nothing &&
                           _depends_on_var(sub_hs_kept[r], sps[sp_idx])
                            l1_ok = false
                            push!(reasons, "L1.4: `[infectivity]` heterogeneity on `$(sp_names[sp_idx])` cannot combine with non-infection role-tagged exit `$(rx.id)` in Level-1 `final_size`.")
                        end
                    end
                end
            end
        end
    end

    # L1.2: Every active exit from D moves into U ∪ {∅} (no D -> D moves)
    for r in active
        src = sc.reaction_sources[r]
        dst = sc.reaction_dests[r]
        if src !== nothing && src in driven_set && dst !== nothing && dst in driven_set
            l1_ok = false
            push!(reasons, "L1.2: reaction `$(adapted.reactions[r].id)` moves driven `$(sp_names[src])` to driven `$(sp_names[dst])`.")
        end
    end

    # L1.3: No positive-rate path from U back into D
    for r in active
        src = sc.reaction_sources[r]
        dst = sc.reaction_dests[r]
        if src !== nothing && src in auto_set && dst !== nothing && dst in driven_set
            l1_ok = false
            push!(reasons, "L1.3: re-entry reaction `$(adapted.reactions[r].id)` moves autonomous `$(sp_names[src])` back into driven `$(sp_names[dst])`.")
        end
    end

    # L1: Disqualify Level-1 final-size if @infectivity kernel, active ThresholdSpec, enabling-time-dependent PassageSpec, or @flow is present
    if adapted.system_metadata !== nothing
        if adapted.system_metadata.flow_spec !== nothing
            l1_ok = false
            fnames = join(string.(adapted.system_metadata.flow_spec.var_names), ", ")
            push!(reasons, "L1: model includes declarative `@flow` continuous state variable(s) ($fnames).")
        end
        for (_, v) in adapted.system_metadata.species_specs
            if v isa InfectivityKernel || (v isa SpeciesSellkeSpec && v.infectivity_kernel !== nothing)
                l1_ok = false
                push!(reasons, "L1: model uses age-of-infection `@infectivity` kernel (requires `SellkeHybrid` / `SellkeRenewal` or `SellkeDiscrete`).")
                break
            end
        end
        if _has_susceptibility_kernels(adapted)
            l1_ok = false
            push!(reasons, "L1: model uses continuous waning `@susceptibility` kernel (requires `SellkeWaning()`).")
        end
        active_tags = Set{Symbol}()
        active_untagged_pairs = Set{Tuple{Symbol, Union{Symbol, Nothing}}}()
        for r in active
            m = adapted.reactions[r].misc
            if m isa NamedTuple && haskey(m, :sellke_rx) && m.sellke_rx isa Symbol
                push!(active_tags, m.sellke_rx)
            else
                r_src = sc.reaction_sources[r]
                if r_src !== nothing
                    r_dst = sc.reaction_dests[r]
                    push!(active_untagged_pairs, (sp_names[r_src], r_dst === nothing ? nothing : sp_names[r_dst]))
                end
            end
        end
        for (_, v) in adapted.system_metadata.reaction_specs
            if v isa ThresholdSpec
                is_act = (v.rx_tag in all_rx_tags) ? (v.rx_tag in active_tags) :
                         (v.source !== :_ && (v.source, v.dest) in active_untagged_pairs)
                if is_act
                    l1_ok = false
                    push!(reasons, "L1: driven reaction `$(v.source) --> $(v.dest === nothing ? :∅ : v.dest)` uses generalized threshold distribution `$(v.label)`.")
                end
            elseif v isa PassageSpec && v.time_dependent
                is_act = (v.rx_tag in all_rx_tags) ? (v.rx_tag in active_tags) :
                         (v.source !== :_ && (v.source, v.dest) in active_untagged_pairs)
                if is_act
                    l1_ok = false
                    push!(reasons, "L1: autonomous dwell `$(v.label)` depends explicitly on enabling time `t`.")
                end
            end
        end
    end

    # L1.4: Concrete symbolic proof of linear time-invariant infection hazard for every active exit from D
    nD = length(active_driven)
    nU = length(active_auto)
    u_pos = Dict(active_auto[k] => k for k in 1:nU)
    d_pos = Dict(active_driven[k] => k for k in 1:nD)
    sink_col = nU + 1

    # K_mats[a] is nU × (nU + 1): rows = U, cols = U ∪ {∅}
    K_mats = [zeros(Float64, nU, nU + 1) for _ in 1:nD]
    # Hoist propensity evaluator & probe buffer outside reaction loop
    probe_cp = compile_propensities(adapted, pdict)
    probe_buf = Vector{Float64}(undef, n_rx)

    for r in active
        src = sc.reaction_sources[r]
        (src !== nothing && src in driven_set) || continue
        rx = adapted.reactions[r]
        a_local = d_pos[src]
        dst = sc.reaction_dests[r]
        dst_col = dst === nothing ? sink_col : get(u_pos, dst, 0)

        if rx.time_dependent || _depends_on_var(sub_props[r], adapted.iv)
            l1_ok = false
            push!(reasons, "L1.4: reaction `$(rx.id)` from `$(sp_names[src])` depends explicitly on time `$(adapted.iv)`.")
            continue
        end
        if !sc.linear_in_source[r]
            l1_ok = false
            push!(reasons, "L1.4: reaction `$(rx.id)` propensity is not proved linear in source `$(sp_names[src])`.")
            continue
        end

        h = sub_hs[r]
        # Reject nonsmooth/piecewise species-dependent expressions before symbolic differentiation
        if any(sp -> _has_nonsmooth_on_var(h, sp), sps)
            l1_ok = false
            push!(reasons, "L1.4: per-capita hazard of `$(rx.id)` contains a nonsmooth species-dependent expression.")
            continue
        end
        # Must vanish when all species = 0 (no constant/spontaneous term)
        zero_dict = Dict(sp => 0 for sp in sps)
        if !_is_symbolically_zero(Symbolics.substitute(h, zero_dict))
            l1_ok = false
            push!(reasons, "L1.4: per-capita hazard of `$(rx.id)` has non-zero constant term at zero population.")
            continue
        end

        # Must have zero derivative wrt all driven species d ∈ D
        has_d_dep = false
        for d_idx in active_driven
            if !_is_symbolically_zero(Symbolics.derivative(h, sps[d_idx]))
                l1_ok = false
                has_d_dep = true
                push!(reasons, "L1.4: per-capita hazard of `$(rx.id)` depends on driven species `$(sp_names[d_idx])`.")
            end
        end
        has_d_dep && continue

        # Must be purely linear in U: ∂²h / (∂x_i ∂x_j) ≡ 0 and ∂h/∂x_c = constant >= 0
        kappas = zeros(Float64, nU)
        lin_u_ok = true
        for (ku, u_idx) in enumerate(active_auto)
            dh = Symbolics.derivative(h, sps[u_idx])
            cval = _extract_const_float(dh)
            if cval === nothing
                l1_ok = false
                lin_u_ok = false
                push!(reasons, "L1.4: per-capita hazard of `$(rx.id)` is not proved linear in `$(sp_names[u_idx])` (∂h/∂x = `$dh`).")
                break
            end
            if !isfinite(cval) || cval < 0.0
                l1_ok = false
                lin_u_ok = false
                push!(reasons, "L1.4: negative or non-finite infection coefficient ($cval) for `$(sp_names[u_idx])` in `$(rx.id)`.")
                break
            end
            kappas[ku] = cval
        end
        lin_u_ok || continue

        # Diagnostic probe cross-check (reuses cached Pass-1 runtime-parameter propensity RGF)
        if !_diagnostic_linearity_probe(probe_cp, r, length(sps), src, active_auto, kappas, probe_buf)
            l1_ok = false
            push!(reasons, "L1.4: diagnostic linearity probe disagreed with symbolic coefficients for `$(rx.id)`.")
            continue
        end

        if dst_col > 0
            for ku in 1:nU
                K_mats[a_local][ku, dst_col] += kappas[ku]
            end
        end
    end

    # L1.5: Scale-free row-normalized rank-1 check on K_a for each driven class a
    B_full = zeros(Float64, nD, nU)
    P_mat  = zeros(Float64, nD, nU + 1)
    for a_local in 1:nD
        K = K_mats[a_local]
        if any(!isfinite, K)
            l1_ok = false
            push!(reasons, "L1.5: aggregate infection coefficient overflowed Float64 for `$(sp_names[active_driven[a_local]])`.")
            continue
        end
        for c in 1:nU
            B_full[a_local, c] = sum(@view K[c, :])
        end
        if any(!isfinite, @view B_full[a_local, :])
            l1_ok = false
            push!(reasons, "L1.5: aggregate row hazard sum overflowed Float64 for `$(sp_names[active_driven[a_local]])`.")
            continue
        end
        nz_rows = [i for i in 1:nU if B_full[a_local, i] > 0.0]
        if !isempty(nz_rows)
            # Pick highest-magnitude nonzero row as reference routing vector
            ref_row = nz_rows[argmax([B_full[a_local, r] for r in nz_rows])]
            ref_max = maximum(@view K[ref_row, :])
            ref_sum_s = sum(K[ref_row, d] / ref_max for d in 1:(nU + 1))
            for d in 1:(nU + 1)
                P_mat[a_local, d] = (K[ref_row, d] / ref_max) / ref_sum_s
            end
            if length(nz_rows) >= 2
                rank1_ok = true
                for r in nz_rows
                    r == ref_row && continue
                    rmax = maximum(@view K[r, :])
                    rsum_s = sum(K[r, d] / rmax for d in 1:(nU + 1))
                    for d in 1:(nU + 1)
                        p_ref = P_mat[a_local, d]
                        p_row = (K[r, d] / rmax) / rsum_s
                        if (p_ref == 0.0) != (p_row == 0.0) ||
                           abs(p_row - p_ref) > 1e-10 * max(p_ref, p_row)
                            rank1_ok = false
                            break
                        end
                    end
                    rank1_ok || break
                end
                if !rank1_ok
                    l1_ok = false
                    push!(reasons, "L1.5: destination matrix K for driven class `$(sp_names[active_driven[a_local]])` has rank > 1 (infection outcome depends on infector).")
                end
            end
        end
    end

    # L1.6: Time-homogeneous autonomous progression rates in U
    auto_rates = zeros(Float64, nU, nU + 1)
    for r in active
        src = sc.reaction_sources[r]
        (src !== nothing && src in auto_set) || continue
        rx = adapted.reactions[r]
        if rx.time_dependent || _depends_on_var(sub_props[r], adapted.iv)
            l1_ok = false
            push!(reasons, "L1.6: autonomous exit `$(rx.id)` from `$(sp_names[src])` depends on time `$(adapted.iv)`.")
            continue
        end
        rval = _extract_const_float(sub_hs[r])
        if rval === nothing || !isfinite(rval) || rval < 0.0
            l1_ok = false
            push!(reasons, "L1.6: autonomous exit `$(rx.id)` from `$(sp_names[src])` does not have a finite nonnegative constant rate (`$(sub_hs[r])`).")
            continue
        end
        dst = sc.reaction_dests[r]
        dst_col = dst === nothing ? sink_col : get(u_pos, dst, 0)
        if dst_col > 0
            auto_rates[u_pos[src], dst_col] += rval
        end
    end

    # L1.7: Finite infectiousness via SCCs on U ∪ {∅} (including sink exits!)
    # Also check shedders when shed-species extension is active.
    # Filter out autonomous transitions whose non-exponential PassageSpec/BranchSpec has zero probability
    # of finite dwell (e.g. `with_sellke(..., Dirac(Inf))` or zero-weight branch) so cyclic subgraphs cannot bypass L1.7.
    inf_local = [ku for ku in 1:nU if any(>(0.0), @view B_full[:, ku])]
    shedder_local = [u_pos[u_sh] for (u_sh, _, _) in shed_entry_records if haskey(u_pos, u_sh)]
    check_local = sort!(unique!(vcat(inf_local, shedder_local)))
    if !isempty(check_local)
        function _dist_support_lo_in(d::UnivariateDistribution, lo_b::Float64, hi_b::Float64)::Float64
            lo_b > hi_b && return Inf
            if d isa Dirac
                v = Float64(d.value)
                return (lo_b <= v <= hi_b) ? v : Inf
            elseif d isa LogNormal && Float64(d.σ) == 0.0
                v = exp(Float64(d.μ))
                return (lo_b <= v <= hi_b) ? v : Inf
            elseif d isa LocationScale
                σ_ls = Float64(d.σ)
                μ_ls = Float64(d.μ)
                if σ_ls == 0.0
                    return (lo_b <= μ_ls <= hi_b) ? μ_ls : Inf
                elseif σ_ls > 0.0
                    sub_lo = isinf(lo_b) ? -Inf : ((lo_b - μ_ls) / σ_ls)
                    sub_hi = isinf(hi_b) ? Inf : ((hi_b - μ_ls) / σ_ls)
                    if isfinite(sub_lo) && isfinite(lo_b)
                        for _ in 1:4
                            p = prevfloat(sub_lo)
                            (μ_ls + σ_ls * p >= lo_b) ? (sub_lo = p) : break
                        end
                    end
                    if isfinite(sub_hi) && isfinite(hi_b)
                        for _ in 1:4
                            n = nextfloat(sub_hi)
                            (μ_ls + σ_ls * n <= hi_b) ? (sub_hi = n) : break
                        end
                    end
                    sub_v = _dist_support_lo_in(d.ρ, sub_lo, sub_hi)
                    isinf(sub_v) && sub_v > 0.0 && return Inf
                    v = μ_ls + σ_ls * sub_v
                    return isnan(v) ? max(0.0, lo_b) : clamp(v, lo_b, hi_b)
                else
                    sub_lo = isinf(hi_b) ? -Inf : ((hi_b - μ_ls) / σ_ls)
                    sub_hi = isinf(lo_b) ? Inf : ((lo_b - μ_ls) / σ_ls)
                    if isfinite(sub_lo) && isfinite(hi_b)
                        for _ in 1:4
                            p = prevfloat(sub_lo)
                            (μ_ls + σ_ls * p <= hi_b) ? (sub_lo = p) : break
                        end
                    end
                    if isfinite(sub_hi) && isfinite(lo_b)
                        for _ in 1:4
                            n = nextfloat(sub_hi)
                            (μ_ls + σ_ls * n >= lo_b) ? (sub_hi = n) : break
                        end
                    end
                    sub_v = _dist_support_hi_in(d.ρ, sub_lo, sub_hi)
                    isinf(sub_v) && sub_v < 0.0 && return Inf
                    v = μ_ls + σ_ls * sub_v
                    return isnan(v) ? max(0.0, lo_b) : clamp(v, lo_b, hi_b)
                end
            elseif d isa Distributions.MixtureModel
                cs = Distributions.components(d)
                ps = Distributions.probs(d)
                lo = Inf
                @inbounds for i in eachindex(cs)
                    if Float64(ps[i]) > 0.0
                        ci = _dist_support_lo_in(cs[i], lo_b, hi_b)
                        ci < lo && (lo = ci)
                    end
                end
                return lo
            elseif d isa Distributions.Truncated
                return _dist_support_lo_in(d.untruncated, max(lo_b, _bound_lo(d.lower)), min(hi_b, _bound_hi(d.upper)))
            elseif d isa Distributions.Censored
                c_lo = _bound_lo(d.lower)
                c_hi = _bound_hi(d.upper)
                (lo_b > c_hi || hi_b < c_lo) && return Inf
                u_lo = _dist_support_lo_in(d.uncensored, -Inf, Inf)
                u_hi = _dist_support_hi_in(d.uncensored, -Inf, Inf)
                best = Inf
                if isfinite(c_lo) && u_lo <= c_lo && lo_b <= c_lo <= hi_b
                    best = min(best, c_lo)
                end
                mid_lo = _dist_support_lo_in(d.uncensored, max(lo_b, c_lo), min(hi_b, c_hi))
                mid_lo < best && (best = mid_lo)
                if isfinite(c_hi) && u_hi >= c_hi && lo_b <= c_hi <= hi_b
                    best = min(best, c_hi)
                end
                return best
            elseif d isa DiscreteNonParametric
                xs = Distributions.support(d)
                ps = Distributions.probs(d)
                lo = Inf
                @inbounds for i in eachindex(xs)
                    if Float64(ps[i]) > 0.0
                        xi = Float64(xs[i])
                        if lo_b <= xi <= hi_b && xi < lo
                            lo = xi
                        end
                    end
                end
                return lo
            else
                raw_lo = try Float64(Distributions.minimum(d)) catch; 0.0 end
                raw_hi = try Float64(Distributions.maximum(d)) catch; Inf end
                isnan(raw_lo) && (raw_lo = 0.0)
                isnan(raw_hi) && (raw_hi = Inf)
                eff_lo = max(raw_lo, lo_b)
                eff_hi = min(raw_hi, hi_b)
                if d isa DiscreteUnivariateDistribution
                    eff_lo = ceil(eff_lo)
                    eff_hi = floor(eff_hi)
                end
                return eff_lo <= eff_hi ? eff_lo : Inf
            end
        end
        function _dist_support_hi_in(d::UnivariateDistribution, lo_b::Float64, hi_b::Float64)::Float64
            lo_b > hi_b && return -Inf
            if d isa Dirac
                v = Float64(d.value)
                return (lo_b <= v <= hi_b) ? v : -Inf
            elseif d isa LogNormal && Float64(d.σ) == 0.0
                v = exp(Float64(d.μ))
                return (lo_b <= v <= hi_b) ? v : -Inf
            elseif d isa LocationScale
                σ_ls = Float64(d.σ)
                μ_ls = Float64(d.μ)
                if σ_ls == 0.0
                    return (lo_b <= μ_ls <= hi_b) ? μ_ls : -Inf
                elseif σ_ls > 0.0
                    sub_lo = isinf(lo_b) ? -Inf : ((lo_b - μ_ls) / σ_ls)
                    sub_hi = isinf(hi_b) ? Inf : ((hi_b - μ_ls) / σ_ls)
                    if isfinite(sub_lo) && isfinite(lo_b)
                        for _ in 1:4
                            p = prevfloat(sub_lo)
                            (μ_ls + σ_ls * p >= lo_b) ? (sub_lo = p) : break
                        end
                    end
                    if isfinite(sub_hi) && isfinite(hi_b)
                        for _ in 1:4
                            n = nextfloat(sub_hi)
                            (μ_ls + σ_ls * n <= hi_b) ? (sub_hi = n) : break
                        end
                    end
                    sub_v = _dist_support_hi_in(d.ρ, sub_lo, sub_hi)
                    isinf(sub_v) && sub_v < 0.0 && return -Inf
                    v = μ_ls + σ_ls * sub_v
                    return isnan(v) ? hi_b : clamp(v, lo_b, hi_b)
                else
                    sub_lo = isinf(hi_b) ? -Inf : ((hi_b - μ_ls) / σ_ls)
                    sub_hi = isinf(lo_b) ? Inf : ((lo_b - μ_ls) / σ_ls)
                    if isfinite(sub_lo) && isfinite(hi_b)
                        for _ in 1:4
                            p = prevfloat(sub_lo)
                            (μ_ls + σ_ls * p <= hi_b) ? (sub_lo = p) : break
                        end
                    end
                    if isfinite(sub_hi) && isfinite(lo_b)
                        for _ in 1:4
                            n = nextfloat(sub_hi)
                            (μ_ls + σ_ls * n >= lo_b) ? (sub_hi = n) : break
                        end
                    end
                    sub_v = _dist_support_lo_in(d.ρ, sub_lo, sub_hi)
                    isinf(sub_v) && sub_v > 0.0 && return -Inf
                    v = μ_ls + σ_ls * sub_v
                    return isnan(v) ? hi_b : clamp(v, lo_b, hi_b)
                end
            elseif d isa Distributions.MixtureModel
                cs = Distributions.components(d)
                ps = Distributions.probs(d)
                hi = -Inf
                @inbounds for i in eachindex(cs)
                    if Float64(ps[i]) > 0.0
                        ci = _dist_support_hi_in(cs[i], lo_b, hi_b)
                        ci > hi && (hi = ci)
                    end
                end
                return hi
            elseif d isa Distributions.Truncated
                return _dist_support_hi_in(d.untruncated, max(lo_b, _bound_lo(d.lower)), min(hi_b, _bound_hi(d.upper)))
            elseif d isa Distributions.Censored
                c_lo = _bound_lo(d.lower)
                c_hi = _bound_hi(d.upper)
                (lo_b > c_hi || hi_b < c_lo) && return -Inf
                u_lo = _dist_support_lo_in(d.uncensored, -Inf, Inf)
                u_hi = _dist_support_hi_in(d.uncensored, -Inf, Inf)
                best = -Inf
                if isfinite(c_hi) && u_hi >= c_hi && lo_b <= c_hi <= hi_b
                    best = max(best, c_hi)
                end
                mid_hi = _dist_support_hi_in(d.uncensored, max(lo_b, c_lo), min(hi_b, c_hi))
                mid_hi > best && (best = mid_hi)
                if isfinite(c_lo) && u_lo <= c_lo && lo_b <= c_lo <= hi_b
                    best = max(best, c_lo)
                end
                return best
            elseif d isa DiscreteNonParametric
                xs = Distributions.support(d)
                ps = Distributions.probs(d)
                hi = -Inf
                @inbounds for i in eachindex(xs)
                    if Float64(ps[i]) > 0.0
                        xi = Float64(xs[i])
                        if lo_b <= xi <= hi_b && xi > hi
                            hi = xi
                        end
                    end
                end
                return hi
            else
                raw_lo = try Float64(Distributions.minimum(d)) catch; 0.0 end
                raw_hi = try Float64(Distributions.maximum(d)) catch; Inf end
                isnan(raw_lo) && (raw_lo = 0.0)
                isnan(raw_hi) && (raw_hi = Inf)
                eff_lo = max(raw_lo, lo_b)
                eff_hi = min(raw_hi, hi_b)
                if d isa DiscreteUnivariateDistribution
                    eff_lo = ceil(eff_lo)
                    eff_hi = floor(eff_hi)
                end
                return eff_lo <= eff_hi ? eff_hi : -Inf
            end
        end
        @inline _dist_support_lo(d::UnivariateDistribution)::Float64 = _dist_support_lo_in(d, -Inf, Inf)
        @inline _dist_support_hi(d::UnivariateDistribution)::Float64 = _dist_support_hi_in(d, -Inf, Inf)
        @inline _dist_atom_prob_at(d::UnivariateDistribution, x::Float64)::Float64 = _atom_prob_comp(d, x)
        @inline function _competing_clock_can_win(dists::Vector{UnivariateDistribution}, idx::Int)::Bool
            d_i = dists[idx]
            _dist_has_finite_mass_strict(d_i) || return false
            lo_i = _dist_support_lo(d_i)
            isfinite(lo_i) || return false
            @inbounds for j in eachindex(dists)
                j == idx && continue
                d_j = dists[j]
                hi_j = _dist_support_hi(d_j)
                if j < idx
                    # Earlier index wins ties (<), so idx must be strictly smaller with positive probability
                    lo_i < hi_j || return false
                else
                    # Later index loses ties (<=)
                    if lo_i > hi_j
                        return false
                    elseif lo_i == hi_j
                        (_dist_atom_prob_at(d_i, lo_i) > 0.0 && _dist_atom_prob_at(d_j, lo_i) > 0.0) || return false
                    end
                end
            end
            return true
        end
        eff_auto_rates = auto_rates
        has_rx_meta_l17 = adapted.system_metadata !== nothing && !isempty(adapted.system_metadata.reaction_specs)
        p_sym_l17 = has_rx_meta_l17 ? Dict{Symbol, Float64}(
            adapted.parameter_names[i] => pdict[adapted.parameters[i]]
            for i in eachindex(adapted.parameters)
        ) : nothing
        meta_idx_l17 = has_rx_meta_l17 ? _build_auto_spec_indices(adapted) : nothing
        if has_rx_meta_l17
            eff_auto_rates = zeros(Float64, nU, nU + 1)
            for ku in 1:nU
                u_sp = active_auto[ku]
                u_sym = sp_names[u_sp]
                bspec_u = get(meta_idx_l17.branch_by_src, u_sym, nothing)
                bspec_tag_bound = bspec_u !== nothing && any(tg -> tg in all_rx_tags, bspec_u.rx_tags)
                branch_dists_u = UnivariateDistribution[]
                branch_cols_u = Int[]
                branch_ws_u = Float64[]
                if bspec_u !== nothing
                    for bi in eachindex(bspec_u.weight_fns)
                        wv = try Float64(bspec_u.weight_fns[bi] isa Number ? bspec_u.weight_fns[bi] : bspec_u.weight_fns[bi](p_sym_l17)) catch; NaN end
                        if isfinite(wv) && wv > 0.0
                            dv = try (bspec_u.dist_fns[bi] isa UnivariateDistribution ? bspec_u.dist_fns[bi] : bspec_u.dist_fns[bi](p_sym_l17)) catch; nothing end
                            if dv isa UnivariateDistribution
                                d_sym_b = bspec_u.dests[bi]
                                d_col_b = d_sym_b === nothing ? sink_col : begin
                                    di = findfirst(==(d_sym_b), sp_names)
                                    di === nothing ? sink_col : get(u_pos, di, sink_col)
                                end
                                push!(branch_dists_u, dv)
                                push!(branch_cols_u, d_col_b)
                                push!(branch_ws_u, wv)
                            end
                        end
                    end
                end
                ext_dists_u = UnivariateDistribution[]
                ext_cols_u = Int[]
                ext_weights_u = Float64[]
                for r in active
                    sc.reaction_sources[r] == u_sp || continue
                    rtag = rx_tags_vec[r]
                    d_idx = sc.reaction_dests[r]
                    d_sym = d_idx === nothing ? nothing : sp_names[d_idx]
                    if bspec_u !== nothing && (bspec_tag_bound ? (rtag !== nothing && (rtag in bspec_u.rx_tags)) :
                                                                 (rtag === nothing && (d_sym in bspec_u.dests)))
                        continue
                    end
                    dst_col = d_idx === nothing ? sink_col : get(u_pos, d_idx, 0)
                    dst_col > 0 || continue
                    pspec_r = rtag !== nothing ? get(meta_idx_l17.passage_by_tag, rtag, nothing) : nothing
                    if pspec_r === nothing
                        cand_p = get(meta_idx_l17.passage_by_pair, (u_sym, d_sym), nothing)
                        if cand_p !== nothing && !(cand_p.rx_tag in all_rx_tags)
                            pspec_r = cand_p
                        end
                    end
                    if pspec_r !== nothing
                        if !pspec_r.time_dependent
                            dv = try (pspec_r.dist_fn isa UnivariateDistribution ? pspec_r.dist_fn : pspec_r.dist_fn(p_sym_l17)) catch; nothing end
                            if dv isa UnivariateDistribution && _dist_has_finite_mass_strict(dv)
                                push!(ext_dists_u, dv)
                                push!(ext_cols_u, dst_col)
                                push!(ext_weights_u, 1.0)
                            end
                        end
                    else
                        rv = _extract_const_float(sub_hs[r])
                        if rv !== nothing && isfinite(rv) && rv > 0.0
                            push!(ext_dists_u, Exponential(1.0 / rv))
                            push!(ext_cols_u, dst_col)
                            push!(ext_weights_u, rv)
                        end
                    end
                end
                if isempty(branch_dists_u)
                    for ei in eachindex(ext_dists_u)
                        if _competing_clock_can_win(ext_dists_u, ei)
                            eff_auto_rates[ku, ext_cols_u[ei]] += ext_weights_u[ei]
                        end
                    end
                else
                    # Composite / branching: internal branch wins ties against external clocks (τ_e < τ_b)
                    for bi in eachindex(branch_dists_u)
                        d_b = branch_dists_u[bi]
                        race_b = isempty(ext_dists_u) ? UnivariateDistribution[d_b] :
                                 vcat(UnivariateDistribution[d_b], ext_dists_u)
                        if _competing_clock_can_win(race_b, 1)
                            eff_auto_rates[ku, branch_cols_u[bi]] += branch_ws_u[bi]
                        end
                    end
                    for ei in eachindex(ext_dists_u)
                        _competing_clock_can_win(ext_dists_u, ei) || continue
                        lo_e = _dist_support_lo(ext_dists_u[ei])
                        if any(d_b -> lo_e < _dist_support_hi(d_b), branch_dists_u)
                            eff_auto_rates[ku, ext_cols_u[ei]] += ext_weights_u[ei]
                        end
                    end
                end
            end
        end
        bad_inf = _check_l1_7_finite_infectiousness(eff_auto_rates, check_local)
        for ku in bad_inf
            l1_ok = false
            push!(reasons, "L1.7: infectious/shedding compartment `$(sp_names[active_auto[ku]])` lies in a closed communicating class of U ∪ {∅} (infinite lifetime pressure).")
        end
        # Also verify non-exponential PassageSpec / BranchSpec exits on infectious/shedding compartments have finite mean
        if has_rx_meta_l17
            for ku in check_local
                u_sp = active_auto[ku]
                u_sym = sp_names[u_sp]
                has_finite_exit = false
                has_nonexp_spec = false
                bspec_u = get(meta_idx_l17.branch_by_src, u_sym, nothing)
                if bspec_u !== nothing
                    has_nonexp_spec = true
                    any_pos_w = false
                    all_branch_fin = true
                    for bi in eachindex(bspec_u.weight_fns)
                        wv = try Float64(bspec_u.weight_fns[bi] isa Number ? bspec_u.weight_fns[bi] : bspec_u.weight_fns[bi](p_sym_l17)) catch; NaN end
                        if isfinite(wv) && wv > 0.0
                            any_pos_w = true
                            dv = try (bspec_u.dist_fns[bi] isa UnivariateDistribution ? bspec_u.dist_fns[bi] : bspec_u.dist_fns[bi](p_sym_l17)) catch; nothing end
                            mv = dv isa UnivariateDistribution ? _dist_mean_safe(dv) : NaN
                            if !isfinite(mv)
                                all_branch_fin = false
                            end
                        end
                    end
                    if any_pos_w && all_branch_fin
                        has_finite_exit = true
                    end
                end
                # Check all active outgoing reactions from u_sp (competing risks / external exits)
                bspec_tag_bound = bspec_u !== nothing && any(tg -> tg in all_rx_tags, bspec_u.rx_tags)
                for r in active
                    sc.reaction_sources[r] == u_sp || continue
                    rtag = rx_tags_vec[r]
                    d_idx = sc.reaction_dests[r]
                    d_sym = d_idx === nothing ? nothing : sp_names[d_idx]
                    if bspec_u !== nothing && (bspec_tag_bound ? (rtag !== nothing && (rtag in bspec_u.rx_tags)) :
                                                                 (rtag === nothing && (d_sym in bspec_u.dests)))
                        continue
                    end
                    pspec_r = rtag !== nothing ? get(meta_idx_l17.passage_by_tag, rtag, nothing) : nothing
                    if pspec_r === nothing
                        cand_p = get(meta_idx_l17.passage_by_pair, (u_sym, d_sym), nothing)
                        if cand_p !== nothing && !(cand_p.rx_tag in all_rx_tags)
                            pspec_r = cand_p
                        end
                    end
                    if pspec_r !== nothing
                        if !pspec_r.time_dependent
                            has_nonexp_spec = true
                            dv = try (pspec_r.dist_fn isa UnivariateDistribution ? pspec_r.dist_fn : pspec_r.dist_fn(p_sym_l17)) catch; nothing end
                            mv = dv isa UnivariateDistribution ? _dist_mean_safe(dv) : NaN
                            if isfinite(mv)
                                has_finite_exit = true
                            end
                        end
                    else
                        rv = _extract_const_float(sub_hs[r])
                        if rv !== nothing && isfinite(rv) && rv > 0.0
                            has_finite_exit = true
                        end
                    end
                end
                if has_nonexp_spec && !has_finite_exit
                    l1_ok = false
                    push!(reasons, "L1.7: infectious/shedding compartment `$u_sym` has non-exponential dwell specification with infinite mean sojourn time.")
                end
            end
        end
    end

    shed_spec = nothing
    if !isempty(shed_sp_set)
        # Reject multi-stage shedding chains (a shed species cannot itself shed another species)
        for (u_sh, w_sh, _) in shed_entry_records
            if u_sh in shed_sp_set
                l1_ok = false
                push!(reasons, "L1.1 (shedding): multi-stage shedding chain `$(sp_names[u_sh]) -> $(sp_names[w_sh])` is not supported in Level-1 final-size reduction.")
            end
        end
        shed_list = sort!(collect(shed_sp_set))
        shed_col_map = Dict(w => k for (k, w) in enumerate(shed_list))
        shed_rates = zeros(Float64, nU, length(shed_list))
        for (u_sh, w_sh, ρ_val) in shed_entry_records
            if haskey(u_pos, u_sh)
                shed_rates[u_pos[u_sh], shed_col_map[w_sh]] += ρ_val
            end
        end
        clear_rates = [auto_rates[u_pos[w], sink_col] for w in shed_list]
        if any(<=(0.0), clear_rates)
            l1_ok = false
            push!(reasons, "L1.7: shed species requires strictly positive clearance rate δ > 0.")
        elseif equivalence !== :counts
            l1_ok = false
            push!(reasons, "L1.1 (shedding): compound-Poisson shed-species final-size reduction preserves `:counts` law only (not `:$equivalence` pathwise coupling).")
        elseif l1_ok
            shed_spec = SheddingSpec(shed_list, shed_rates, clear_rates)
        end
    end

    if nD == 0
        l1_ok = false
        push!(reasons, "L1: model has no driven compartments (pure autonomous/CTMC network).")
    end

    if l1_ok
        inf_species = [active_auto[ku] for ku in inf_local]
        B_compact = B_full[:, inf_local]
        l1_data = Level1Data(active_driven, inf_species, active_auto, B_compact, P_mat, auto_rates, shed_spec)
        return CompilationReport(sc, :final_size, classic_active, equivalence, :proved, pruned, active, pdict, l1_data, reasons, warnings; allow_shed_species = allow_shed_species, kept_param_rxs = kept_param_rxs)
    else
        # Level-2 trajectory eligible (all reactions are :move / :exit / :entry)
        pstatus = :proved
        return CompilationReport(sc, :trajectory, classic_active, equivalence, pstatus, pruned, active, pdict, nothing, reasons, warnings; allow_shed_species = allow_shed_species, kept_param_rxs = kept_param_rxs)
    end
end

"""
    classify(rn::ReactionSystem, pmap;
             equivalence::Symbol = :counts,
             counter_species = Symbol[],
             declared_normalizers = Vector{Int}[],
             allow_assumed::Bool = false) -> CompilationReport

Convenience entry point running `adapt_reaction_system`, `classify_structure`, and
`classify_params` in sequence.
"""
function classify(rn::ReactionSystem, pmap;
                  equivalence::Symbol = :counts,
                  counter_species::AbstractVector{Symbol} = Symbol[],
                  declared_normalizers::AbstractVector{<:AbstractVector{<:Integer}} = Vector{Int}[],
                  allow_assumed::Bool = false,
                  allow_shed_species::Bool = false,
                  keep_params::AbstractSet{Symbol} = Set{Symbol}())
    adapted = adapt_reaction_system(rn)
    sc = classify_structure(adapted; counter_species = counter_species,
                            declared_normalizers = declared_normalizers)
    return classify_params(sc, pmap; equivalence = equivalence,
                           allow_assumed = allow_assumed,
                           allow_shed_species = allow_shed_species,
                           keep_params = keep_params)
end

const analyze_sellke = classify
