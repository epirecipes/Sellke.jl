module SellkeReproductiveNumbersExt

using Sellke
using ReproductiveNumbers

"""
    ReproductiveNumbers.next_generation_matrix(prob::Sellke.SellkeProblem, args...; kwargs...)

Compute the next-generation matrix for the Markovian surrogate `Catalyst.ReactionSystem`
underlying `prob`.

Note (ADR-001): For `@sellke_network` models with single exits or `@branch`
(`BranchingSojourn`), the lowered Markovian surrogate matches both embedded routing
and mean sojourn so `R_0` is exact whenever within-compartment infectivity is constant.
For non-exponential `CompetingRisks` or age-dependent infectivity, verify surrogate
rates via `Sellke.surrogate_rates_competing`.
"""
function _validate_ngm_support(prob::Sellke.SellkeProblem, fname::String)
    rep = prob.report
    ad = rep.structural.adapted
    if Sellke._has_infectivity_kernels(ad)
        throw(ArgumentError("`$fname(prob::SellkeProblem)` cannot evaluate the Markovian next-generation matrix on a model with age-of-infection `@infectivity` kernels."))
    end
    if !isempty(Sellke._compile_driven_thresholds(rep))
        throw(ArgumentError("`$fname(prob::SellkeProblem)` cannot evaluate the Markovian next-generation matrix on a model with non-Exp(1) `[threshold = ...]` driven clocks."))
    end
    sus_dists, inf_dists = Sellke._get_cached_het_dists(rep)
    for (i, d) in enumerate(sus_dists)
        d === nothing && continue
        m = try Float64(Sellke.Distributions.mean(d)) catch; NaN end
        if !isfinite(m) || !isapprox(m, 1.0; rtol = 1e-9, atol = 1e-12)
            throw(ArgumentError("`$fname(prob::SellkeProblem)` requires unit-mean `[susceptibility]` heterogeneity on `$(ad.species_names[i])` (got mean=$m); normalize the distribution to mean 1."))
        end
    end
    for (i, d) in enumerate(inf_dists)
        d === nothing && continue
        m = try Float64(Sellke.Distributions.mean(d)) catch; NaN end
        if !isfinite(m) || !isapprox(m, 1.0; rtol = 1e-9, atol = 1e-12)
            throw(ArgumentError("`$fname(prob::SellkeProblem)` requires unit-mean `[infectivity]` heterogeneity on `$(ad.species_names[i])` (got mean=$m); normalize the distribution to mean 1."))
        end
    end
    return nothing
end

function ReproductiveNumbers.next_generation_matrix(prob::Sellke.SellkeProblem, args...; kwargs...)
    _validate_ngm_support(prob, "next_generation_matrix")
    return ReproductiveNumbers.next_generation_matrix(prob.system, args...; kwargs...)
end

"""
    ReproductiveNumbers.basic_reproduction_number(prob::Sellke.SellkeProblem, args...; kwargs...)

Compute `R_0` for a `SellkeProblem` via `ReproductiveNumbers.jl` on its moment-and-routing-matched
Markovian surrogate `ReactionSystem`.
"""
function ReproductiveNumbers.basic_reproduction_number(prob::Sellke.SellkeProblem, args...; kwargs...)
    _validate_ngm_support(prob, "basic_reproduction_number")
    return ReproductiveNumbers.basic_reproduction_number(prob.system, args...; kwargs...)
end

end # module SellkeReproductiveNumbersExt
