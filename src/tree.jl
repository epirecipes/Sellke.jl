# ===========================================================================
# Cause-Conditioned Infector Attribution (Fenwick Tree) & TransmissionTree
# (Milestone 2b / coupling-and-trees.md §3)
# ===========================================================================

"""
    _FenwickPool

Dynamic O(log I) Binary Indexed Tree (Fenwick tree) tracking active infectious
individuals and their infectivity weights `ι_j` within one autonomous compartment.
Supports O(log I) insertion, removal (with free-slot recycling), and exact
weighted sampling via binary lifting.
"""
mutable struct _FenwickPool
    tree::Vector{Float64}         # 1-based Fenwick array (length = capacity)
    weights::Vector{Float64}      # per-slot scaled weights
    raw_weights::Vector{Float64}  # per-slot unscaled weights (for lossless rescaling)
    slot_to_node::Vector{Int}     # 0 if slot is free
    node_to_slot::Dict{Int, Int}  # active node_id => slot
    free_slots::Vector{Int}
    total::Float64
    peak_total::Float64
    scale_exp::Int
end

function _FenwickPool(init_cap::Int = 64)
    cap = max(16, nextpow(2, init_cap))
    return _FenwickPool(zeros(Float64, cap), zeros(Float64, cap), zeros(Float64, cap), zeros(Int, cap),
                        Dict{Int, Int}(), Int[], 0.0, 0.0, 0)
end

function _fenwick_add!(tree::Vector{Float64}, idx::Int, delta::Float64)
    n = length(tree)
    i = idx
    @inbounds while i <= n
        tree[i] += delta
        i += i & -i
    end
end

function _fenwick_grow!(fp::_FenwickPool)
    old_n = length(fp.tree)
    new_n = 2 * old_n
    resize!(fp.weights, new_n)
    resize!(fp.raw_weights, new_n)
    resize!(fp.slot_to_node, new_n)
    @inbounds for i in (old_n + 1):new_n
        fp.weights[i] = 0.0
        fp.raw_weights[i] = 0.0
        fp.slot_to_node[i] = 0
    end
    # Exact O(new_n) Fenwick tree build
    new_tree = zeros(Float64, new_n)
    @inbounds for i in 1:new_n
        new_tree[i] += fp.weights[i]
        p = i + (i & -i)
        if p <= new_n
            new_tree[p] += new_tree[i]
        end
    end
    fp.tree = new_tree
end

function _fenwick_rebuild_total!(fp::_FenwickPool)::Float64
    n = length(fp.tree)
    fill!(fp.tree, 0.0)
    tot = 0.0
    @inbounds for i in 1:n
        wi = fp.slot_to_node[i] != 0 ? fp.weights[i] : 0.0
        fp.tree[i] += wi
        p = i + (i & -i)
        if p <= n
            fp.tree[p] += fp.tree[i]
        end
        tot += wi
    end
    fp.total = tot
    fp.peak_total = tot
    return tot
end

function _fenwick_rescale_from_raw!(fp::_FenwickPool)::Float64
    max_raw = 0.0
    @inbounds for j in eachindex(fp.raw_weights)
        if fp.slot_to_node[j] != 0
            rw = fp.raw_weights[j]
            rw > max_raw && (max_raw = rw)
        end
    end
    if max_raw > 0.0 && isfinite(max_raw)
        fp.scale_exp = -exponent(max_raw) - 16
        @inbounds for j in eachindex(fp.weights)
            if fp.slot_to_node[j] != 0
                fp.weights[j] = ldexp(fp.raw_weights[j], fp.scale_exp)
            else
                fp.weights[j] = 0.0
            end
        end
    else
        fp.scale_exp = 0
        @inbounds for j in eachindex(fp.weights)
            fp.weights[j] = fp.slot_to_node[j] != 0 ? fp.raw_weights[j] : 0.0
        end
    end
    return _fenwick_rebuild_total!(fp)
end

function _fenwick_insert!(fp::_FenwickPool, node_id::Int, weight::Float64)
    # Prevent duplicate node_id insertion
    if haskey(fp.node_to_slot, node_id)
        _fenwick_remove!(fp, node_id)
    end
    slot = if !isempty(fp.free_slots)
        pop!(fp.free_slots)
    else
        s = length(fp.node_to_slot) + 1
        while s > length(fp.tree)
            _fenwick_grow!(fp)
        end
        s
    end
    fp.slot_to_node[slot] = node_id
    fp.node_to_slot[node_id] = slot
    fp.raw_weights[slot] = weight
    w_s = fp.scale_exp == 0 ? weight : ldexp(weight, fp.scale_exp)
    fp.weights[slot] = w_s
    if !isfinite(fp.total + w_s) || !isfinite(fp.tree[end] + w_s)
        _fenwick_rescale_from_raw!(fp)
    else
        _fenwick_add!(fp.tree, slot, w_s)
        fp.total += w_s
        if fp.total > fp.peak_total
            fp.peak_total = fp.total
        end
    end
    return slot
end

function _fenwick_remove!(fp::_FenwickPool, node_id::Int)
    slot = get(fp.node_to_slot, node_id, 0)
    slot == 0 && return
    old_w = fp.weights[slot]
    prev_tot = fp.total
    prev_tree = fp.tree[end]
    fp.weights[slot] = 0.0
    fp.raw_weights[slot] = 0.0
    fp.slot_to_node[slot] = 0
    delete!(fp.node_to_slot, node_id)
    push!(fp.free_slots, slot)
    _fenwick_add!(fp.tree, slot, -old_w)
    if isempty(fp.node_to_slot)
        fp.total = 0.0
        fp.peak_total = 0.0
        fp.scale_exp = 0
        fill!(fp.tree, 0.0)
    else
        fp.total = max(0.0, fp.total - old_w)
        # R26-M21: Rebuild / rescale from exact raw weights whenever cumulative drop from peak_total
        # or non-finite total/root indicates cancellation drift, subnormal underflow, or Inf-Inf NaN.
        if !isfinite(fp.total) || !isfinite(fp.tree[end]) ||
           fp.total <= 1e-4 * fp.peak_total || fp.tree[end] <= 1e-4 * fp.peak_total ||
           fp.total <= 1e-4 * prev_tot || fp.tree[end] <= 1e-4 * prev_tree
            if fp.scale_exp != 0 || !isfinite(fp.total) || !isfinite(fp.tree[end])
                _fenwick_rescale_from_raw!(fp)
            else
                _fenwick_rebuild_total!(fp)
            end
        end
    end
end

"""
Exact O(log n) weighted sampling from `_FenwickPool` given `u ∈ (0, 1)`.
"""
function _fenwick_sample(fp::_FenwickPool, u::Float64)::Int
    isempty(fp.node_to_slot) && return 0
    n = length(fp.tree)
    tree_tot = fp.tree[n] # exact Fenwick root sum (power-of-two capacity)
    if !isfinite(tree_tot) || (tree_tot > 0.0 && tree_tot < 1e-100)
        tree_tot = _fenwick_rescale_from_raw!(fp)
    elseif tree_tot <= 0.0
        tree_tot = _fenwick_rebuild_total!(fp)
        if tree_tot <= 0.0
            tree_tot = _fenwick_rescale_from_raw!(fp)
        end
        tree_tot <= 0.0 && return 0
    end
    target = u * tree_tot
    idx = 0
    bit_mask = prevpow(2, n)
    acc = 0.0
    @inbounds while bit_mask > 0
        nxt = idx + bit_mask
        if nxt <= n && acc + fp.tree[nxt] < target
            acc += fp.tree[nxt]
            idx = nxt
        end
        bit_mask >>= 1
    end
    slot = min(idx + 1, n)
    # Guard against empty or zero-weight slots due to floating-point cancellation
    if fp.slot_to_node[slot] == 0 || fp.weights[slot] <= 0.0
        # Rebuild exact Fenwick tree and retry once with the same uniform
        fill!(fp.tree, 0.0)
        tot = 0.0
        @inbounds for i in 1:n
            w = fp.slot_to_node[i] != 0 ? fp.weights[i] : 0.0
            tot += w
            fp.tree[i] += w
            p = i + (i & -i)
            if p <= n
                fp.tree[p] += fp.tree[i]
            end
        end
        fp.total = tot
        tot <= 0.0 && return 0
        target2 = u * tot
        idx = 0
        bit_mask = prevpow(2, n)
        acc = 0.0
        @inbounds while bit_mask > 0
            nxt = idx + bit_mask
            if nxt <= n && acc + fp.tree[nxt] < target2
                acc += fp.tree[nxt]
                idx = nxt
            end
            bit_mask >>= 1
        end
        slot = min(idx + 1, n)
        if fp.slot_to_node[slot] == 0 || fp.weights[slot] <= 0.0
            for s in slot:-1:1
                if fp.slot_to_node[s] != 0 && fp.weights[s] > 0.0
                    return fp.slot_to_node[s]
                end
            end
            for s in (slot + 1):n
                if fp.slot_to_node[s] != 0 && fp.weights[s] > 0.0
                    return fp.slot_to_node[s]
                end
            end
            return 0
        end
    end
    return fp.slot_to_node[slot]
end

# ---------------------------------------------------------------------------
# Public TransmissionTree Type & Phylogeny / Offspring Helpers
# ---------------------------------------------------------------------------

"""
    TransmissionTree

Recorded individual-level transmission genealogy produced by `SellkeIndividual`
when `save_transmission_tree = true` on additive linear-hazard models.

Fields:
- `node_ids`: `1:M` unique case identifiers
- `infector`: parent node ID (`0` for initial founders and external `:import` cases)
- `infection_time`: time of entry into the infectious/latent subsystem (`t0` for founders)
- `recovery_time`: time individual left the autonomous subsystem (`Inf` if still active at `t_end`)
- `compartment`: initial autonomous compartment entered by each case
- `donor_compartment`: infectious compartment of the infector (`nothing` for founders/imports)
- `entity_ids`: packed Philox4x64 entity IDs
- `notes`: diagnostic notes (e.g., sampling/ancestry assumptions)
"""
struct TransmissionTree
    node_ids::Vector{Int}
    infector::Vector{Int}
    infection_time::Vector{Float64}
    recovery_time::Vector{Float64}
    compartment::Vector{Symbol}
    donor_compartment::Vector{Union{Symbol, Nothing}}
    entity_ids::Vector{UInt64}
    notes::Vector{String}
end

Base.length(tree::TransmissionTree) = length(tree.node_ids)

"""
    secondary_cases(tree::TransmissionTree) -> Vector{Int}

Return a vector of length `length(tree)` giving the exact number of secondary
infections caused by each node `i`.
"""
function secondary_cases(tree::TransmissionTree)::Vector{Int}
    n = length(tree.node_ids)
    counts = zeros(Int, n)
    @inbounds for p in tree.infector
        if 1 <= p <= n
            counts[p] += 1
        end
    end
    return counts
end

function _escape_newick_label(label::String)::String
    needs_quote = any(c -> c in (' ', '\t', '\n', ':', ',', ';', '(', ')', '[', ']', '\''), label)
    needs_quote || return label
    return "'" * replace(label, "'" => "''") * "'"
end

function _write_newick_bl!(io::IO, bl::Float64, digits::Union{Nothing, Int})
    v = max(0.0, bl)
    if digits === nothing
        print(io, v)
    else
        print(io, round(v; digits = digits))
    end
end

# Iterative O(n) DFS Newick emitter (zero recursion stack overflow, zero O(n^2) string copies)
function _write_newick_host!(io::IO, u0::Int, t_start0::Float64, child_idx0::Int,
                             children::Vector{Vector{Int}},
                             infection_time::Vector{Float64},
                             tip_time::Vector{Float64},
                             prefix::String,
                             digits::Union{Nothing, Int})
    # Stack frame: (stage, u, t_start, child_idx, bl_parent)
    # stage 0 = enter node, stage 1 = emit "," then right branch, stage 2 = emit "):bl"
    stack = Tuple{Int, Int, Float64, Int, Float64}[(0, u0, t_start0, child_idx0, 0.0)]
    while !isempty(stack)
        stage, u, t_start, cidx, bl_p = pop!(stack)
        if stage == 0
            cs = children[u]
            if cidx > length(cs)
                print(io, _escape_newick_label("$(prefix)$(u)"), ":")
                _write_newick_bl!(io, tip_time[u] - t_start, digits)
            else
                c = cs[cidx]
                tc = max(t_start, infection_time[c])
                bl_parent = max(0.0, tc - t_start)
                print(io, "(")
                push!(stack, (2, u, tc, cidx, bl_parent))
                push!(stack, (1, u, tc, cidx + 1, 0.0))
                push!(stack, (0, c, tc, 1, 0.0))
            end
        elseif stage == 1
            print(io, ",")
            push!(stack, (0, u, t_start, cidx, 0.0))
        else
            print(io, "):")
            _write_newick_bl!(io, bl_p, digits)
        end
    end
end

"""
    to_newick(tree::TransmissionTree; t_end::Union{Nothing, Real} = nothing,
              prefix::String = "case_") -> String

Convert a `TransmissionTree` into a dated Newick phylogeny string (binary internal
splits at exact transmission times `infection_time[child]`, tips at each case's
recovery/censoring time `min(recovery_time[i], t_end)`).

Assumptions documented for downstream phylodynamic interop (e.g., `Phylodynamics.jl`):
- Complete case sampling at recovery/exit time (or censoring horizon `t_end` for active cases).
- Within-host coalescence is instantaneous at transmission (zero within-host branch lag).
- Multiple founders are joined under a zero-branch-length root polytomy at `t_root`.
"""
function to_newick(tree::TransmissionTree;
                   t_end::Union{Nothing, Real} = nothing,
                   prefix::String = "case_",
                   digits::Union{Nothing, Int} = nothing)::String
    n = length(tree.node_ids)
    n == 0 && return "();"

    max_t = maximum(tree.infection_time)
    for rt in tree.recovery_time
        if isfinite(rt) && rt > max_t
            max_t = rt
        end
    end
    t_horizon = t_end === nothing ? (max_t + 1e-6) : Float64(t_end)
    isfinite(t_horizon) || throw(ArgumentError("`to_newick` requires finite `t_end`; got $t_end."))
    tip_time = [isfinite(tree.recovery_time[i]) ? min(tree.recovery_time[i], t_horizon) : t_horizon
                for i in 1:n]

    # Prune any transmissions occurring strictly after the censoring horizon `t_horizon`
    included = Bool[tree.infection_time[i] <= t_horizon for i in 1:n]
    children = [Int[] for _ in 1:n]
    roots = Int[]
    for i in 1:n
        included[i] || continue
        p = tree.infector[i]
        if p == 0 || !included[p]
            push!(roots, i)
        else
            push!(children[p], i)
        end
    end
    isempty(roots) && return "();"
    for i in 1:n
        sort!(children[i], by = ch -> tree.infection_time[ch])
    end

    io = IOBuffer()
    if length(roots) == 1
        r = roots[1]
        t_r = tree.infection_time[r]
        rcs = children[r]
        if isempty(rcs)
            print(io, "(", _escape_newick_label("$(prefix)$(r)"), ":")
            _write_newick_bl!(io, tip_time[r] - t_r, digits)
            print(io, ");")
        else
            c0 = rcs[1]
            tc0 = max(t_r, tree.infection_time[c0])
            print(io, "(")
            _write_newick_host!(io, c0, tc0, 1, children, tree.infection_time, tip_time, prefix, digits)
            print(io, ",")
            _write_newick_host!(io, r, tc0, 2, children, tree.infection_time, tip_time, prefix, digits)
            print(io, ");")
        end
    else
        t_root = minimum(tree.infection_time[r] for r in roots)
        print(io, "(")
        for (idx_r, r) in enumerate(roots)
            idx_r > 1 && print(io, ",")
            _write_newick_host!(io, r, t_root, 1, children, tree.infection_time, tip_time, prefix, digits)
        end
        print(io, ");")
    end
    return String(take!(io))
end

const _PHYLOTREE_BACKEND = Ref{Any}(nothing)

"""
    to_phylotree(tree::TransmissionTree; t_end = nothing, prefix = "case_")

Bridge hook specialized by `ext/SellkePhylodynamicsExt.jl` when `Phylodynamics.jl`
is loaded. Without `Phylodynamics.jl`, directs the user to load it or use `to_newick(tree)`.
"""
function to_phylotree(tree::TransmissionTree;
                      t_end::Union{Nothing, Real} = nothing,
                      prefix::String = "case_")
    fn = _PHYLOTREE_BACKEND[]
    if fn !== nothing
        return fn(tree; t_end = t_end, prefix = prefix)
    end
    throw(ArgumentError("`to_phylotree` requires `Phylodynamics.jl` to be loaded (`using Phylodynamics`). Alternatively, use `to_newick(tree)` directly."))
end
