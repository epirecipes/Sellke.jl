module SellkeQuadGKExt

using Sellke
using QuadGK

function __init__()
    Sellke._QUAD_BACKEND[] = (f, a, b, abstol, reltol) ->
        first(QuadGK.quadgk(f, a, b; atol = abstol, rtol = reltol))
end

end # module SellkeQuadGKExt
