module SellkePhylodynamicsExt

using Sellke
using Phylodynamics

"""
    Sellke.to_phylotree(tree::Sellke.TransmissionTree;
                        t_end::Union{Nothing, Real} = nothing,
                        prefix::String = "case_") -> Phylodynamics.PhyloTree

Convert a `Sellke.TransmissionTree` into a `Phylodynamics.PhyloTree` via exact dated
Newick serialization (`Sellke.to_newick`).

Documented sampling & ancestry assumptions (coupling-and-trees.md §4):
- Complete sampling of all recorded cases at exit/recovery time (or censoring at `t_end`).
- Zero within-host coalescent lag (internal nodes sit at exact transmission times).
- Multiple founders are joined under a zero-branch-length root polytomy.
"""
function _to_phylotree_impl(tree::Sellke.TransmissionTree;
                            t_end::Union{Nothing, Real} = nothing,
                            prefix::String = "case_")
    nwk = Sellke.to_newick(tree; t_end = t_end, prefix = prefix)
    return Phylodynamics.read_newick(nwk)
end

function __init__()
    Sellke._PHYLOTREE_BACKEND[] = _to_phylotree_impl
end

end # module SellkePhylodynamicsExt
