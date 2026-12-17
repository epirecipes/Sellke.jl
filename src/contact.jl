# ===========================================================================
# Structured Population Contact Models (Milestone 4 — Households, Networks,
# Multi-Layer & Spatial Kernels)
# ===========================================================================

"""
    AbstractContactStructure

Abstract supertype for population contact / mixing structures in `Sellke.jl`:
- `WellMixed()`
- `NetworkContact(adj)` (and `NetworkContact(g::Graphs.AbstractGraph)` via `SellkeGraphsExt`)
- `Households(sizes; β_global = 0.0, β_local = 1.0, freq_dep_local = true)`
- `MultiLayer(N, layers; β_global = 0.0)`
- `SpatialKernel(coords, kernel; cutoff = Inf)`
"""
abstract type AbstractContactStructure end

"""
    WellMixed()

Default homogeneous/stratified well-mixed contact structure.
"""
struct WellMixed <: AbstractContactStructure end

"""
    NetworkContact(N::Int, out_neighbors::Vector{Vector{Tuple{Int, Float64}}})

Weighted directed or undirected contact network on `N` nodes.
`out_neighbors[j]` lists `(i, w_ji)` pairs where infected node `j` exerts hazard
`w_ji * β * ι_j` on susceptible node `i` (Bootsma & van Boven 2026).
"""
struct NetworkContact <: AbstractContactStructure
    N::Int
    out_neighbors::Vector{Vector{Tuple{Int, Float64}}}
    in_neighbors::Vector{Vector{Tuple{Int, Float64}}}
end

function NetworkContact(N::Int, out_neighbors::Vector{Vector{Tuple{Int, Float64}}})
    N >= 1 || throw(ArgumentError("NetworkContact requires N >= 1; got N=$N."))
    length(out_neighbors) == N ||
        throw(ArgumentError("out_neighbors length $(length(out_neighbors)) != N=$N."))
    out_copy = [Tuple{Int, Float64}[] for _ in 1:N]
    in_nb = [Tuple{Int, Float64}[] for _ in 1:N]
    seen = Set{Int}()
    for j in 1:N
        empty!(seen)
        for (i, w) in out_neighbors[j]
            (1 <= i <= N && i != j && isfinite(w) && w >= 0.0) ||
                throw(ArgumentError("Invalid edge ($j -> $i, w=$w) for N=$N (self-loops, negative, or non-finite weights are disallowed)."))
            if i in seen
                throw(ArgumentError("Duplicate directed edge ($j -> $i) in NetworkContact."))
            end
            push!(seen, i)
            if w > 0.0
                push!(out_copy[j], (i, w))
                push!(in_nb[i], (j, w))
            end
        end
    end
    return NetworkContact(N, out_copy, in_nb)
end

# Internal constructor used by discrete-time probability-mode MultiLayer lowering
# where probability-one contact edges map to exact infinite hazard `w = Inf`.
function _NetworkContact_allow_inf(N::Int, out_neighbors::Vector{Vector{Tuple{Int, Float64}}})
    N >= 1 || throw(ArgumentError("NetworkContact requires N >= 1; got N=$N."))
    length(out_neighbors) == N ||
        throw(ArgumentError("out_neighbors length $(length(out_neighbors)) != N=$N."))
    out_copy = [Tuple{Int, Float64}[] for _ in 1:N]
    in_nb = [Tuple{Int, Float64}[] for _ in 1:N]
    seen = Set{Int}()
    for j in 1:N
        empty!(seen)
        for (i, w) in out_neighbors[j]
            (1 <= i <= N && i != j && !isnan(w) && w >= 0.0) ||
                throw(ArgumentError("Invalid edge ($j -> $i, w=$w) for N=$N (self-loops, negative, or NaN weights are disallowed)."))
            if i in seen
                throw(ArgumentError("Duplicate directed edge ($j -> $i) in NetworkContact."))
            end
            push!(seen, i)
            if w > 0.0
                push!(out_copy[j], (i, w))
                push!(in_nb[i], (j, w))
            end
        end
    end
    return NetworkContact(N, out_copy, in_nb)
end

"""
    NetworkContact(A::AbstractMatrix{<:Real})

Construct a `NetworkContact` from an `N × N` weight matrix `A` where `A[j, i]` is
the transmission weight from infectious node `j` to susceptible node `i`.
"""
function NetworkContact(A::AbstractMatrix{<:Real})
    N, M = size(A)
    N == M || throw(ArgumentError("Adjacency matrix must be square; got ($N, $M)."))
    N >= 1 || throw(ArgumentError("Adjacency matrix must be non-empty."))
    out_nb = [Tuple{Int, Float64}[] for _ in 1:N]
    # Iterate column-major for cache locality; validate all entries before skipping zeros
    for i in 1:N, j in 1:N
        w = Float64(A[j, i])
        (isfinite(w) && w >= 0.0) ||
            throw(ArgumentError("Invalid adjacency weight A[$j, $i] = $w (must be finite and >= 0)."))
        if i == j
            w == 0.0 || throw(ArgumentError("Non-zero self-loop A[$j, $j] = $w is disallowed in NetworkContact."))
            continue
        end
        if w > 0.0
            push!(out_nb[j], (i, w))
        end
    end
    return NetworkContact(N, out_nb)
end

"""
    NetworkContact(N::Int, edges::AbstractVector{<:Tuple}; directed::Bool = false)

Construct a `NetworkContact` from an edge list `[(u, v), ...]` or `[(u, v, w), ...]`.
"""
function NetworkContact(N::Int, edges::AbstractVector{<:Tuple}; directed::Bool = false)
    N >= 1 || throw(ArgumentError("NetworkContact requires N >= 1; got N=$N."))
    out_nb = [Tuple{Int, Float64}[] for _ in 1:N]
    seen = Set{Tuple{Int, Int}}()
    for e in edges
        u = Int(e[1])
        v = Int(e[2])
        w = length(e) >= 3 ? Float64(e[3]) : 1.0
        (1 <= u <= N && 1 <= v <= N) ||
            throw(ArgumentError("Edge ($u, $v) out of range 1:$N."))
        u != v || throw(ArgumentError("Self-loop edge ($u, $u) is disallowed in NetworkContact."))
        (isfinite(w) && w >= 0.0) ||
            throw(ArgumentError("Invalid edge weight $w for edge ($u, $v)."))
        key = directed ? (u, v) : (u < v ? (u, v) : (v, u))
        if key in seen
            throw(ArgumentError("Duplicate edge ($u, $v) in NetworkContact edge list."))
        end
        push!(seen, key)
        if w > 0.0
            push!(out_nb[u], (v, w))
            if !directed
                push!(out_nb[v], (u, w))
            end
        end
    end
    return NetworkContact(N, out_nb)
end

"""
    complete_network(N::Int; weight::Float64 = 1.0 / N) -> NetworkContact

Build the complete undirected graph on `N` nodes with uniform edge weight `weight`.
At `weight = 1 / N`, matches well-mixed frequency-dependent SIR `(β / N) * S * I` exactly!
"""
function complete_network(N::Int; weight::Float64 = 1.0 / Float64(N))::NetworkContact
    out_nb = [[(i, weight) for i in 1:N if i != j] for j in 1:N]
    return NetworkContact(N, out_nb)
end

"""
    Households(sizes::AbstractVector{<:Integer};
               β_global::Real = 0.0,
               β_local::Real = 1.0,
               freq_dep_local::Bool = true)

Two-level Ball–Mollison–Scalia-Tomba (1997) household mixing structure:
- Population of `N = sum(sizes)` individuals partitioned into `H = length(sizes)` households.
- Individual `i` in household `h` experiences instantaneous infection hazard:
  `λ_i(t) = (β_global / N) * I_eff_total(t) + (β_local / denom_h) * I_eff_h(t)`
  where `denom_h = freq_dep_local ? sizes[h] : 1.0`.
Never expands global mixing into an `O(N^2)` complete graph!
"""
struct Households <: AbstractContactStructure
    N::Int
    sizes::Vector{Int}
    household_of::Vector{Int}
    members::Vector{Vector{Int}}
    β_global::Float64
    β_local::Float64
    freq_dep_local::Bool
end

function Households(sizes::AbstractVector{<:Integer};
                    β_global::Real = 0.0,
                    β_local::Real = 1.0,
                    freq_dep_local::Bool = true)
    sz = Int.(sizes)
    (!isempty(sz) && all(>(0), sz)) ||
        throw(ArgumentError("Households requires non-empty positive household sizes."))
    bg = Float64(β_global)
    bl = Float64(β_local)
    (isfinite(bg) && bg >= 0.0 && isfinite(bl) && bl >= 0.0) ||
        throw(ArgumentError("Household transmission rates β_global, β_local must be finite and >= 0."))
    N = sum(sz)
    hh_of = Vector{Int}(undef, N)
    members = Vector{Vector{Int}}(undef, length(sz))
    cursor = 0
    for (h, s) in enumerate(sz)
        mem = collect((cursor + 1):(cursor + s))
        members[h] = mem
        for i in mem
            hh_of[i] = h
        end
        cursor += s
    end
    return Households(N, sz, hh_of, members, bg, bl, freq_dep_local)
end

"""
    MultiLayer(N::Int, layers; β_global::Real = 0.0)

Multi-layer overlapping-group mixing structure (e.g., households + schools + workplaces + global).
Each layer is a `NamedTuple` `(groups::Vector{Vector{Int}}, β::Float64, freq_dep::Bool)`.
Individual `i`'s hazard sums the global rate plus every group containing `i`.
"""
struct MultiLayer <: AbstractContactStructure
    N::Int
    layers::Vector{NamedTuple{(:groups, :β, :freq_dep), Tuple{Vector{Vector{Int}}, Float64, Bool}}}
    node_groups::Vector{Vector{Tuple{Int, Int}}}  # for each node i: list of (layer_idx, group_idx)
    β_global::Float64
    _lock::ReentrantLock
    _cached_net::Base.RefValue{Any}
    _cached_prob_net::Base.RefValue{Any}
end

MultiLayer(N::Int, layers, node_groups, β_global::Float64) =
    MultiLayer(N, layers, node_groups, β_global, ReentrantLock(), Ref{Any}(nothing), Ref{Any}(nothing))

function MultiLayer(N::Int, raw_layers; β_global::Real = 0.0)
    N >= 1 || throw(ArgumentError("MultiLayer requires N >= 1."))
    bg = Float64(β_global)
    (isfinite(bg) && bg >= 0.0) || throw(ArgumentError("β_global must be finite and >= 0."))
    layers = NamedTuple{(:groups, :β, :freq_dep), Tuple{Vector{Vector{Int}}, Float64, Bool}}[]
    node_groups = [Tuple{Int, Int}[] for _ in 1:N]
    for (l_idx, raw) in enumerate(raw_layers)
        grps = [Int.(g) for g in raw.groups]
        β_l = Float64(raw.β)
        fd_l = Bool(get(raw, :freq_dep, true))
        (isfinite(β_l) && β_l >= 0.0) || throw(ArgumentError("Layer β must be finite and >= 0."))
        push!(layers, (groups = grps, β = β_l, freq_dep = fd_l))
        for (g_idx, g) in enumerate(grps)
            allunique(g) || throw(ArgumentError("Duplicate node in MultiLayer layer $l_idx group $g_idx."))
            for node in g
                (1 <= node <= N) || throw(ArgumentError("Node $node out of range 1:$N."))
                push!(node_groups[node], (l_idx, g_idx))
            end
        end
    end
    return MultiLayer(N, layers, node_groups, bg)
end

"""
    SpatialKernel(coords::AbstractMatrix{<:Real}, kernel::Function;
                  cutoff::Real = Inf, normalize::Bool = false)

Spatial contact structure for `N = size(coords, 2)` individuals located at columns
`coords[:, i]`, with pairwise transmission weight `w_{ji} = kernel(dist(x_j, x_i))`
truncated at Euclidean distance `cutoff`. Lowers directly to a weighted `NetworkContact`.
"""
struct SpatialKernel{K} <: AbstractContactStructure
    coords::Matrix{Float64}
    kernel::K
    cutoff::Float64
    network::NetworkContact
end

function SpatialKernel(coords::AbstractMatrix{<:Real}, kernel::Function;
                       cutoff::Real = Inf, normalize::Bool = false)
    C = Float64.(coords)
    d, N = size(C)
    d >= 1 || throw(ArgumentError("SpatialKernel requires coordinate dimension d >= 1; got 0."))
    N >= 1 || throw(ArgumentError("SpatialKernel requires at least 1 individual."))
    all(isfinite, C) || throw(ArgumentError("SpatialKernel coordinates must be finite."))
    cut = Float64(cutoff)
    (!isnan(cut) && cut >= 0.0) || throw(ArgumentError("SpatialKernel cutoff must be >= 0 (or Inf); got $cutoff."))
    @inline function _scaled_dist(j::Int, i::Int)::Float64
        m_abs = 0.0
        @inbounds for dim in 1:d
            ad = abs(C[dim, j] - C[dim, i])
            ad > m_abs && (m_abs = ad)
        end
        m_abs == 0.0 && return 0.0
        !isfinite(m_abs) && return Inf
        s2 = 0.0
        @inbounds for dim in 1:d
            q = (C[dim, j] - C[dim, i]) / m_abs
            s2 += q * q
        end
        return m_abs * sqrt(s2)
    end

    @inline function _normalize_row!(row::Vector{Tuple{Int, Float64}}, row_max::Float64)
        row_max > 0.0 || return
        scaled_sum = 0.0
        @inbounds for (_, w) in row
            scaled_sum += w / row_max
        end
        scaled_sum > 0.0 || return
        @inbounds for k in eachindex(row)
            i_k, w_k = row[k]
            row[k] = (i_k, (w_k / row_max) / scaled_sum)
        end
        return
    end

    out_nb = [Tuple{Int, Float64}[] for _ in 1:N]

    # R24-M25: Subtract per-dimension coordinate minimum before cell scaling so huge constant
    # offsets never lose cell-index precision or overflow Int.
    c_min = Vector{Float64}(undef, d)
    c_max = Vector{Float64}(undef, d)
    @inbounds for m in 1:d
        lo_m = C[m, 1]
        hi_m = lo_m
        for i in 2:N
            v = C[m, i]
            v < lo_m && (lo_m = v)
            v > hi_m && (hi_m = v)
        end
        c_min[m] = lo_m
        c_max[m] = hi_m
    end

    # R25-H6: Inflate cell width by coordinate-span subtraction ULP + division rounding bound
    # so any two points at distance <= cut are guaranteed to lie within +-1 cell in every axis.
    max_span_ulp = 0.0
    @inbounds for m in 1:d
        span_m = c_max[m] - c_min[m]
        if isfinite(span_m) && span_m > 0.0
            u_m = eps(span_m)
            u_m > max_span_ulp && (max_span_ulp = u_m)
        end
    end
    cell_w = (isfinite(cut) && cut > 0.0) ? (cut * (1.0 + 1e-6) + 4.0 * max_span_ulp) : NaN
    inv_c = (isfinite(cell_w) && cell_w > 0.0) ? (1.0 / cell_w) : NaN
    use_cell_list = isfinite(inv_c) && d <= 3 && N > 64 &&
                    all(m -> begin
                        span_m = c_max[m] - c_min[m]
                        isfinite(span_m) && isfinite(span_m * inv_c) && (span_m * inv_c) < 1e9
                    end, 1:d)
    if use_cell_list
        # Spatial grid cell-list acceleration: O(N * k_local) instead of O(N^2)
        cells = Dict{Tuple{Int, Int, Int}, Vector{Int}}()
        node_cell = Vector{Tuple{Int, Int, Int}}(undef, N)
        @inbounds for i in 1:N
            cx = floor(Int, (C[1, i] - c_min[1]) * inv_c)
            cy = d >= 2 ? floor(Int, (C[2, i] - c_min[2]) * inv_c) : 0
            cz = d >= 3 ? floor(Int, (C[3, i] - c_min[3]) * inv_c) : 0
            key = (cx, cy, cz)
            node_cell[i] = key
            push!(get!(cells, key, Int[]), i)
        end
        dy_rng = d >= 2 ? (-1:1) : (0:0)
        dz_rng = d >= 3 ? (-1:1) : (0:0)
        for j in 1:N
            cx, cy, cz = node_cell[j]
            row_max = 0.0
            for dx in -1:1, dy in dy_rng, dz in dz_rng
                bucket = get(cells, (cx + dx, cy + dy, cz + dz), nothing)
                bucket === nothing && continue
                for i in bucket
                    i == j && continue
                    dist = _scaled_dist(j, i)
                    dist <= cut || continue
                    w = Float64(kernel(dist))
                    (isfinite(w) && w >= 0.0) ||
                        throw(ArgumentError("SpatialKernel returned invalid weight $w at distance $dist."))
                    if w > 0.0
                        push!(out_nb[j], (i, w))
                        w > row_max && (row_max = w)
                    end
                end
            end
            if normalize && row_max > 0.0
                _normalize_row!(out_nb[j], row_max)
            end
        end
    else
        for j in 1:N
            row_max = 0.0
            for i in 1:N
                i == j && continue
                dist = _scaled_dist(j, i)
                dist <= cut || continue
                w = Float64(kernel(dist))
                (isfinite(w) && w >= 0.0) ||
                    throw(ArgumentError("SpatialKernel returned invalid weight $w at distance $dist."))
                if w > 0.0
                    push!(out_nb[j], (i, w))
                    w > row_max && (row_max = w)
                end
            end
            if normalize && row_max > 0.0
                _normalize_row!(out_nb[j], row_max)
            end
        end
    end
    return SpatialKernel(C, kernel, cut, NetworkContact(N, out_nb))
end
