module SellkeGraphsExt

using Sellke
using Graphs

"""
    Sellke.NetworkContact(g::Graphs.AbstractGraph; weight::Real = 1.0) -> Sellke.NetworkContact

Construct a `Sellke.NetworkContact` directly from any `Graphs.AbstractGraph`
(undirected `SimpleGraph` or directed `SimpleDiGraph`), with uniform edge weight `weight`.
"""
function Sellke.NetworkContact(g::Graphs.AbstractGraph; weight::Real = 1.0)
    N = Graphs.nv(g)
    w = Float64(weight)
    out_nb = [Tuple{Int, Float64}[] for _ in 1:N]
    for j in 1:N
        for i in Graphs.outneighbors(g, j)
            i == j && continue
            push!(out_nb[j], (Int(i), w))
        end
    end
    return Sellke.NetworkContact(N, out_nb)
end

end # module SellkeGraphsExt
