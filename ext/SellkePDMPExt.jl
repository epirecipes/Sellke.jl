module SellkePDMPExt

using Sellke
using PiecewiseDeterministicMarkovProcesses

"""
    to_pdmp_problem(prob::Sellke.SellkeProblem; continuous_flow = nothing)

Optional interoperability bridge converting a `SellkeProblem` (+ optional
`ContinuousFlow`) into a `PiecewiseDeterministicMarkovProcesses.PDMPProblem`
mapping cleanly onto its `(F!, R, Delta!)` API (ADR-007).
"""
function _to_pdmp_problem_impl(prob::Sellke.SellkeProblem;
                               continuous_flow::Union{Nothing, Sellke.ContinuousFlow} = nothing)
    adapted = prob.report.structural.adapted
    cp = Sellke.compile_propensities(adapted, [p => v for (p, v) in prob.report.param_values])
    n_rx = length(adapted.reactions)
    nu = zeros(Int, n_rx, length(adapted.species))
    for (r_idx, rx) in enumerate(adapted.reactions)
        for (si, dn) in rx.net
            nu[r_idx, si] = dn
        end
    end

    xc0 = continuous_flow === nothing ? [0.0] : copy(continuous_flow.u0)
    xd0 = copy(prob.u0)

    function F!(dxc, xc, xd, parms, t)
        if continuous_flow === nothing
            fill!(dxc, 0.0)
        else
            continuous_flow.f!(dxc, xc, xd, t)
        end
        return nothing
    end

    function R(rate, xc, xd, parms, t, issum::Bool)
        cp(rate, xd, t)
        if issum
            return sum(rate)
        else
            return 0.0
        end
    end

    return PiecewiseDeterministicMarkovProcesses.PDMPProblem(F!, R, nu, xc0, xd0, nothing, prob.tspan)
end

function __init__()
    Sellke._PDMP_BACKEND[] = _to_pdmp_problem_impl
end

end # module SellkePDMPExt
