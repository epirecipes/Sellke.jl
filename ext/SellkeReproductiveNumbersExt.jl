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
function ReproductiveNumbers.next_generation_matrix(prob::Sellke.SellkeProblem, args...; kwargs...)
    return ReproductiveNumbers.next_generation_matrix(prob.system, args...; kwargs...)
end

"""
    ReproductiveNumbers.basic_reproduction_number(prob::Sellke.SellkeProblem, args...; kwargs...)

Compute `R_0` for a `SellkeProblem` via `ReproductiveNumbers.jl` on its moment-and-routing-matched
Markovian surrogate `ReactionSystem`.
"""
function ReproductiveNumbers.basic_reproduction_number(prob::Sellke.SellkeProblem, args...; kwargs...)
    return ReproductiveNumbers.basic_reproduction_number(prob.system, args...; kwargs...)
end

end # module SellkeReproductiveNumbersExt
