# ===========================================================================
# Structured Population Contact Models (Milestone 4 — Households, Networks,
# Multi-Layer & Spatial Kernels)
# ===========================================================================

"""
    AbstractContactStructure

Abstract supertype for population contact / mixing structures in `Sellke.jl`:
- `WellMixed()`
- `NetworkContact(adj)` (and `NetworkContact(g::Graphs.AbstractGraph)` via `SellkeGraphsExt`)
- `Households(sizes, β_global, β_local)`
- `MultiLayer(layers)`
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
    length(out_neighbors) == N ||
        throw(ArgumentError("out_neighbors length $(length(out_neighbors)) != N=$N."))
    in_nb = [Tuple{Int, Float64}[] for _ in 1:N]
    for j in 1:N
        for (i, w) in out_neighbors[j]
            (1 <= i <= N && isfinite(w) && w >= 0.0) ||
                throw(ArgumentError("Invalid edge ($j -> $i, w=$w) for N=$N."))
            w > 0.0 && push!(in_nb[i], (j, w))
        end
    end
    return NetworkContact(N, out_neighbors, in_nb)
end

"""
    NetworkContact(A::AbstractMatrix{<:Real})

Construct a `NetworkContact` from an `N × N` weight matrix `A` where `A[j, i]` is
the transmission weight from infectious node `j` to susceptible node `i`.
"""
function NetworkContact(A::AbstractMatrix{<:Real})
    N, M = size(A)
    N == M || throw(ArgumentError("Adjacency matrix must be square; got ($N, $M)."))
    out_nb = [Tuple{Int, Float64}[] for _ in 1:N]
    for j in 1:N, i in 1:N
        i == j && continue
        w = Float64(A[j, i])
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
    out_nb = [Tuple{Int, Float64}[] for _ in 1:N]
    for e in edges
        u = Int(e[1])
        v = Int(e[2])
        w = length(e) >= 3 ? Float64(e[3]) : 1.0
        u == v && continue
        push!(out_nb[u], (v, w))
        if !directed
            push!(out_nb[v], (u, w))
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
    (bg >= 0.0 && bl >= 0.0) ||
        throw(ArgumentError("Household transmission rates β_global, β_local must be >= 0."))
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
end

function MultiLayer(N::Int, raw_layers; β_global::Real = 0.0)
    N >= 1 || throw(ArgumentError("MultiLayer requires N >= 1."))
    bg = Float64(β_global)
    bg >= 0.0 || throw(ArgumentError("β_global must be >= 0."))
    layers = NamedTuple{(:groups, :β, :freq_dep), Tuple{Vector{Vector{Int}}, Float64, Bool}}[]
    node_groups = [Tuple{Int, Int}[] for _ in 1:N]
    for (l_idx, raw) in enumerate(raw_layers)
        grps = [Int.(g) for g in raw.groups]
        β_l = Float64(raw.β)
        fd_l = Bool(get(raw, :freq_dep, true))
        β_l >= 0.0 || throw(ArgumentError("Layer β must be >= 0."))
        push!(layers, (groups = grps, β = β_l, freq_dep = fd_l))
        for (g_idx, g) in enumerate(grps)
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
    N >= 1 || throw(ArgumentError("SpatialKernel requires at least 1 individual."))
    cut = Float64(cutoff)
    out_nb = [Tuple{Int, Float64}[] for _ in 1:N]
    for j in 1:N
        row_sum = 0.0
        for i in 1:N
            i == j && continue
            dist2 = 0.0
            @inbounds for dim in 1:d
                diff = C[dim, j] - C[dim, i]
                dist2 += diff * diff
            end
            dist = sqrt(dist2)
            dist <= cut || continue
            w = Float64(kernel(dist))
            if w > 0.0
                push!(out_nb[j], (i, w))
                row_sum += w
            end
        end
        if normalize && row_sum > 0.0
            out_nb[j] = [(i, w / row_sum) for (i, w) in out_nb[j]]
        end
    end
    return SpatialKernel(C, kernel, cut, NetworkContact(N, out_nb))
end
