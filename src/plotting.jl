# ===========================================================================
# RecipesBase Plot Recipes for SellkeSolution
# ===========================================================================

RecipesBase.@recipe function f(sol::SellkeSolution; species = nothing)
    seriestype --> :steppost
    xlabel --> "Time"
    ylabel --> "Count"
    idxs = if species === nothing
        collect(1:length(sol.species_names))
    else
        [findfirst(==(Symbol(s)), sol.species_names) for s in species]
    end
    for idx in idxs
        idx === nothing && continue
        RecipesBase.@series begin
            label --> string(sol.species_names[idx])
            sol.t, [u[idx] for u in sol.u]
        end
    end
end
