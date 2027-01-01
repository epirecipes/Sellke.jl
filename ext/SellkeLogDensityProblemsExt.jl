module SellkeLogDensityProblemsExt

using Sellke
using LogDensityProblems

const _ASP = Sellke.Experimental.AbstractSellkePosterior

LogDensityProblems.capabilities(::Type{<:_ASP}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.dimension(p::_ASP) = Sellke.Experimental.posterior_dim(p)

function LogDensityProblems.logdensity(p::_ASP, x::AbstractVector)
    return Sellke.Experimental.logdensity_and_gradient(p, x).logp
end

function LogDensityProblems.logdensity_and_gradient(p::_ASP, x::AbstractVector)
    r = Sellke.Experimental.logdensity_and_gradient(p, x)
    return (r.logp, r.grad)
end

end # module SellkeLogDensityProblemsExt
