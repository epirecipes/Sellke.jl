# ===========================================================================
# RecipesBase Plot Recipes for SellkeSolution
# ===========================================================================

RecipesBase.@recipe function f(sol::SellkeSolution; species = nothing)
    seriestype --> :steppost
    xlabel --> "Time"
    ylabel --> "Count"
    if species === nothing
        for idx in 1:length(sol.species_names)
            RecipesBase.@series begin
                label --> string(sol.species_names[idx])
                sol.t, [u[idx] for u in sol.u]
            end
        end
    else
        for s in species
            ys = try
                sol[s]
            catch
                nothing
            end
            ys === nothing && continue
            lbl = s isa Symbol ? string(s) :
                  s isa AbstractString ? String(s) :
                  try string(_species_symbol(s)) catch; string(s) end
            RecipesBase.@series begin
                label --> lbl
                sol.t, ys
            end
        end
    end
end
