module SellkeGraphsExt

using Sellke
using Graphs

"""
    Sellke.NetworkContact(g::Graphs.AbstractGraph; weight = nothing) -> Sellke.NetworkContact

Construct a `Sellke.NetworkContact` directly from any `Graphs.AbstractGraph`
(undirected `SimpleGraph`, directed `SimpleDiGraph`, or weighted graph implementing
`Graphs.weights(g)`). When `weight === nothing`, uses `Graphs.weights(g)[j, i]`
(which is `1.0` for unweighted graphs); when `weight::Real` is supplied, multiplies
the graph's edge weight by `Float64(weight)`.
"""
function Sellke.NetworkContact(g::Graphs.AbstractGraph; weight::Union{Nothing, Real} = nothing)
    N = Int(Graphs.nv(g))
    scale = weight === nothing ? 1.0 : Float64(weight)
    (isfinite(scale) && scale >= 0.0) ||
        throw(ArgumentError("NetworkContact weight must be finite and >= 0; got $weight."))
    W = Graphs.weights(g)
    out_nb = [Tuple{Int, Float64}[] for _ in 1:N]
    for j in 1:N
        for i in Graphs.outneighbors(g, j)
            i == j && continue
            w_raw = Float64(W[j, i])
            (isfinite(w_raw) && w_raw >= 0.0) ||
                throw(ArgumentError("NetworkContact graph edge ($j -> $i) has invalid weight $w_raw; must be finite and >= 0."))
            wij = w_raw * scale
            isfinite(wij) ||
                throw(ArgumentError("NetworkContact scaled weight for edge ($j -> $i) overflowed ($w_raw * $scale = $wij)."))
            if wij > 0.0
                push!(out_nb[j], (Int(i), wij))
            end
        end
    end
    return Sellke.NetworkContact(N, out_nb)
end

end # module SellkeGraphsExt
