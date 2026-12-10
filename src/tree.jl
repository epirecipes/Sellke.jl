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
    weights::Vector{Float64}      # per-slot weights
    slot_to_node::Vector{Int}     # 0 if slot is free
    node_to_slot::Dict{Int, Int}  # active node_id => slot
    free_slots::Vector{Int}
    total::Float64
end

function _FenwickPool(init_cap::Int = 64)
    cap = max(16, nextpow(2, init_cap))
    return _FenwickPool(zeros(Float64, cap), zeros(Float64, cap), zeros(Int, cap),
                        Dict{Int, Int}(), Int[], 0.0)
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
    resize!(fp.slot_to_node, new_n)
    @inbounds for i in (old_n + 1):new_n
        fp.weights[i] = 0.0
        fp.slot_to_node[i] = 0
    end
    # Rebuild Fenwick array in O(new_n)
    new_tree = zeros(Float64, new_n)
    @inbounds for i in 1:old_n
        w = fp.weights[i]
        w == 0.0 && continue
        new_tree[i] += w
        p = i + (i & -i)
        if p <= new_n
            new_tree[p] += new_tree[i]
        end
    end
    # Proper O(N) rebuild: copy weights then propagate
    fill!(new_tree, 0.0)
    @inbounds for i in 1:new_n
        new_tree[i] += fp.weights[i]
        p = i + (i & -i)
        if p <= new_n
            new_tree[p] += new_tree[i]
        end
    end
    fp.tree = new_tree
end

function _fenwick_insert!(fp::_FenwickPool, node_id::Int, weight::Float64)
    slot = if !isempty(fp.free_slots)
        pop!(fp.free_slots)
    else
        # Find next unused slot (use length(node_to_slot) + 1? No, track high-water mark cleanly)
        # Since free_slots holds recycled slots below high-water, next slot is length(node_to_slot) + 1
        s = length(fp.node_to_slot) + 1
        while s > length(fp.tree)
            _fenwick_grow!(fp)
        end
        s
    end
    fp.slot_to_node[slot] = node_id
    fp.node_to_slot[node_id] = slot
    fp.weights[slot] = weight
    _fenwick_add!(fp.tree, slot, weight)
    fp.total += weight
    return slot
end

function _fenwick_remove!(fp::_FenwickPool, node_id::Int)
    slot = get(fp.node_to_slot, node_id, 0)
    slot == 0 && return
    old_w = fp.weights[slot]
    fp.weights[slot] = 0.0
    fp.slot_to_node[slot] = 0
    delete!(fp.node_to_slot, node_id)
    push!(fp.free_slots, slot)
    _fenwick_add!(fp.tree, slot, -old_w)
    fp.total = isempty(fp.node_to_slot) ? 0.0 : max(0.0, fp.total - old_w)
end

"""
Exact O(log n) weighted sampling from `_FenwickPool` given `u ∈ (0, 1)`.
"""
function _fenwick_sample(fp::_FenwickPool, u::Float64)::Int
    (isempty(fp.node_to_slot) || fp.total <= 0.0) && return 0
    target = u * fp.total
    n = length(fp.tree)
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
    # Guard against tiny floating-point overshoot landing on an empty slot
    if fp.slot_to_node[slot] == 0
        # Scan backward for nearest occupied positive-weight slot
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
function _build_newick_host(u::Int, t_start::Float64, child_idx::Int,
                            children::Vector{Vector{Int}},
                            infection_time::Vector{Float64},
                            tip_time::Vector{Float64},
                            prefix::String)::String
    cs = children[u]
    if child_idx > length(cs)
        bl = max(0.0, tip_time[u] - t_start)
        return "$(prefix)$(u):$(round(bl; digits = 8))"
    end
    c = cs[child_idx]
    tc = max(t_start, infection_time[c])
    bl_parent = max(0.0, tc - t_start)
    left_str = _build_newick_host(c, tc, 1, children, infection_time, tip_time, prefix)
    right_str = _build_newick_host(u, tc, child_idx + 1, children, infection_time, tip_time, prefix)
    return "($(left_str),$(right_str)):$(round(bl_parent; digits = 8))"
end

function to_newick(tree::TransmissionTree;
                   t_end::Union{Nothing, Real} = nothing,
                   prefix::String = "case_")::String
    n = length(tree.node_ids)
    n == 0 && return "();"

    # Determine effective censoring horizon for still-active tips
    max_t = maximum(tree.infection_time)
    for rt in tree.recovery_time
        if isfinite(rt) && rt > max_t
            max_t = rt
        end
    end
    t_horizon = t_end === nothing ? (max_t + 1e-6) : Float64(t_end)
    tip_time = [isfinite(tree.recovery_time[i]) ? min(tree.recovery_time[i], t_horizon) : t_horizon
                for i in 1:n]

    children = [Int[] for _ in 1:n]
    roots = Int[]
    for i in 1:n
        p = tree.infector[i]
        if p == 0
            push!(roots, i)
        else
            push!(children[p], i)
        end
    end
    for i in 1:n
        sort!(children[i], by = ch -> tree.infection_time[ch])
    end

    if length(roots) == 1
        r = roots[1]
        t_r = tree.infection_time[r]
        rcs = children[r]
        if isempty(rcs)
            bl = max(0.0, tip_time[r] - t_r)
            return "($(prefix)$(r):$(round(bl; digits = 8)));"
        else
            c0 = rcs[1]
            tc0 = max(t_r, tree.infection_time[c0])
            left_s = _build_newick_host(c0, tc0, 1, children, tree.infection_time, tip_time, prefix)
            right_s = _build_newick_host(r, tc0, 2, children, tree.infection_time, tip_time, prefix)
            return "($(left_s),$(right_s));"
        end
    else
        t_root = minimum(tree.infection_time[r] for r in roots)
        parts = [_build_newick_host(r, t_root, 1, children, tree.infection_time, tip_time, prefix) for r in roots]
        return "(" * join(parts, ",") * ");"
    end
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
