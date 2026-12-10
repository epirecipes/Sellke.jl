module SellkeOrdinaryDiffEqExt

using Sellke
using OrdinaryDiffEqCore
using SciMLBase

"""
Use any SciML `OrdinaryDiffEqCore.OrdinaryDiffEqAlgorithm` (e.g., `Tsit5()`, `Vern7()`,
`Rodas5P()`) for `SellkeHybrid` ODE steps when supplied as `ode_alg` (ADR-007).
"""
function Sellke._integrate_ode_step(rhs!::Function, y0::Vector{Float64}, t0::Float64, t1::Float64,
                                    ode_alg::OrdinaryDiffEqCore.OrdinaryDiffEqAlgorithm,
                                    abstol::Float64, reltol::Float64;
                                    stop_cond = nothing)
    t1 <= t0 && return (t = t0, y = copy(y0), hit = false)
    hit_ref = Ref(false)
    f_ode = (du, u, p, t) -> rhs!(du, u, t)
    prob = SciMLBase.ODEProblem(f_ode, copy(y0), (t0, t1))
    cb = if stop_cond === nothing
        nothing
    else
        SciMLBase.ContinuousCallback(
            (u, t, integrator) -> stop_cond(u, t),
            integrator -> (hit_ref[] = true; SciMLBase.terminate!(integrator));
            rootfind = SciMLBase.LeftRootFind,
            abstol = abstol,
            reltol = reltol,
        )
    end
    sol = SciMLBase.solve(prob, ode_alg; callback = cb, abstol = abstol, reltol = reltol,
                          save_everystep = false, save_start = false)
    return (t = Float64(sol.t[end]), y = copy(sol.u[end]), hit = hit_ref[])
end

end # module SellkeOrdinaryDiffEqExt
