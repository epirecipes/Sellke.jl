module SellkeOrdinaryDiffEqExt

using Sellke
using OrdinaryDiffEqCore
using SciMLBase

"""
Use any SciML `OrdinaryDiffEqCore.OrdinaryDiffEqAlgorithm` (e.g., `Tsit5()`, `Vern7()`,
`Rodas5P()`) for `SellkeHybrid` ODE steps when supplied as `ode_alg` (ADR-007).
"""
function Sellke._integrate_ode_step(rhs!, y0::Vector{Float64}, t0::Float64, t1::Float64,
                                    ode_alg::OrdinaryDiffEqCore.OrdinaryDiffEqAlgorithm,
                                    abstol::Float64, reltol::Float64;
                                    stop_cond = nothing)
    t1 <= t0 && return (t = t0, y = copy(y0), hit = false, status = :endpoint)
    if stop_cond !== nothing && stop_cond(y0, t0) >= 0.0
        return (t = t0, y = copy(y0), hit = true, status = :hit)
    end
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
    if isempty(sol.t) || isempty(sol.u)
        return (t = t0, y = copy(y0), hit = false, status = :failed)
    end
    ok = SciMLBase.successful_retcode(sol) || sol.retcode == SciMLBase.ReturnCode.Terminated
    status = !ok ? :failed : (hit_ref[] ? :hit : :endpoint)
    return (t = Float64(sol.t[end]), y = copy(sol.u[end]), hit = hit_ref[], status = status)
end

end # module SellkeOrdinaryDiffEqExt
