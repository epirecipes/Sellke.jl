using Test
using Sellke
using Catalyst
using Distributions
using SpecialFunctions
using SciMLBase
using Random

# Strict ForwardDiff-like Dual number omitting Base.Float64 & Base.ldexp
struct _R34Dual <: Real
    val::Float64
    der::Float64
end
_R34Dual(x::Real) = _R34Dual(Float64(x), 0.0)
_R34Dual(x::_R34Dual) = x
Base.promote_rule(::Type{_R34Dual}, ::Type{<:Real}) = _R34Dual
Base.convert(::Type{_R34Dual}, x::Real) = _R34Dual(Float64(x), 0.0)
Base.convert(::Type{_R34Dual}, x::_R34Dual) = x
Base.float(x::_R34Dual) = x
Base.zero(::Type{_R34Dual}) = _R34Dual(0.0, 0.0)
Base.one(::Type{_R34Dual}) = _R34Dual(1.0, 0.0)
Base.iszero(x::_R34Dual) = x.val == 0.0
Base.isfinite(x::_R34Dual) = isfinite(x.val)
Base.isnan(x::_R34Dual) = isnan(x.val)
Base.isinf(x::_R34Dual) = isinf(x.val)
Base.isinteger(x::_R34Dual) = isinteger(x.val)
Base.:(==)(x::_R34Dual, y::_R34Dual) = x.val == y.val
Base.:(==)(x::_R34Dual, y::Real) = x.val == y
Base.:(==)(x::Real, y::_R34Dual) = x == y.val
Base.:(<)(x::_R34Dual, y::_R34Dual) = x.val < y.val
Base.:(<)(x::_R34Dual, y::Real) = x.val < y
Base.:(<)(x::Real, y::_R34Dual) = x < y.val
Base.:(<=)(x::_R34Dual, y::_R34Dual) = x.val <= y.val
Base.:(<=)(x::_R34Dual, y::Real) = x.val <= y
Base.:(<=)(x::Real, y::_R34Dual) = x <= y.val
Base.:(+)(x::_R34Dual) = x
Base.:(-)(x::_R34Dual) = _R34Dual(-x.val, -x.der)
Base.:(+)(x::_R34Dual, y::_R34Dual) = _R34Dual(x.val + y.val, x.der + y.der)
Base.:(-)(x::_R34Dual, y::_R34Dual) = _R34Dual(x.val - y.val, x.der - y.der)
Base.:(*)(x::_R34Dual, y::_R34Dual) = _R34Dual(x.val * y.val, x.der * y.val + x.val * y.der)
Base.:(/)(x::_R34Dual, y::_R34Dual) = _R34Dual(x.val / y.val, (x.der * y.val - x.val * y.der) / (y.val * y.val))
Base.inv(x::_R34Dual) = _R34Dual(inv(x.val), -x.der / (x.val * x.val))
Base.abs(x::_R34Dual) = x.val < 0.0 ? -x : x
Base.sqrt(x::_R34Dual) = (s = sqrt(x.val); _R34Dual(s, x.der / (2.0 * s)))
Base.exp(x::_R34Dual) = (e = exp(x.val); _R34Dual(e, e * x.der))
Base.expm1(x::_R34Dual) = (e = exp(x.val); _R34Dual(expm1(x.val), e * x.der))
Base.log(x::_R34Dual) = _R34Dual(log(x.val), x.der * inv(x.val))
Base.log1p(x::_R34Dual) = _R34Dual(log1p(x.val), x.der / (1.0 + x.val))
Base.:(^)(x::_R34Dual, y::_R34Dual) = (v = x.val^y.val; _R34Dual(v, v * (y.der * log(x.val) + y.val * x.der / x.val)))
Base.:(^)(x::_R34Dual, n::Integer) = _R34Dual(x.val^n, n * x.val^(n - 1) * x.der)
SpecialFunctions.loggamma(x::_R34Dual) = _R34Dual(SpecialFunctions.loggamma(x.val), SpecialFunctions.digamma(x.val) * x.der)
SpecialFunctions.digamma(x::_R34Dual) = _R34Dual(SpecialFunctions.digamma(x.val), SpecialFunctions.trigamma(x.val) * x.der)
SpecialFunctions.erfc(x::_R34Dual) = _R34Dual(SpecialFunctions.erfc(x.val), -(2.0 / sqrt(π)) * exp(-x.val * x.val) * x.der)
SpecialFunctions.logerfc(x::_R34Dual) = (v = SpecialFunctions.logerfc(x.val); _R34Dual(v, -(2.0 / sqrt(π)) * exp(-x.val * x.val - v) * x.der))

# Multi-slot Dual mimicking ForwardDiff.Dual{Tag, Float64, N}
struct _R34Partials{N}
    values::NTuple{N, Float64}
end
Base.iterate(p::_R34Partials, s...) = iterate(p.values, s...)
Base.length(::_R34Partials{N}) where {N} = N
struct _R34MultiDual{N} <: Real
    value::Float64
    partials::_R34Partials{N}
end
_R34MultiDual{N}(x::Real) where {N} = _R34MultiDual{N}(Float64(x), _R34Partials{N}(ntuple(_ -> 0.0, N)))
_R34MultiDual{N}(x::_R34MultiDual{N}) where {N} = x
Base.promote_rule(::Type{_R34MultiDual{N}}, ::Type{<:Real}) where {N} = _R34MultiDual{N}
Base.convert(::Type{_R34MultiDual{N}}, x::Real) where {N} = _R34MultiDual{N}(Float64(x), _R34Partials{N}(ntuple(_ -> 0.0, N)))
Base.convert(::Type{_R34MultiDual{N}}, x::_R34MultiDual{N}) where {N} = x
Base.float(x::_R34MultiDual) = x
Base.zero(::Type{_R34MultiDual{N}}) where {N} = _R34MultiDual{N}(0.0, _R34Partials{N}(ntuple(_ -> 0.0, N)))
Base.one(::Type{_R34MultiDual{N}}) where {N} = _R34MultiDual{N}(1.0, _R34Partials{N}(ntuple(_ -> 0.0, N)))
Base.iszero(x::_R34MultiDual) = x.value == 0.0
Base.isfinite(x::_R34MultiDual) = isfinite(x.value)
Base.isnan(x::_R34MultiDual) = isnan(x.value)
Base.isinf(x::_R34MultiDual) = isinf(x.value)
Base.isinteger(x::_R34MultiDual) = isinteger(x.value)
Base.:(==)(x::_R34MultiDual, y::_R34MultiDual) = x.value == y.value
Base.:(==)(x::_R34MultiDual, y::Real) = x.value == y
Base.:(==)(x::Real, y::_R34MultiDual) = x == y.value
Base.:(<)(x::_R34MultiDual, y::_R34MultiDual) = x.value < y.value
Base.:(<)(x::_R34MultiDual, y::Real) = x.value < y
Base.:(<)(x::Real, y::_R34MultiDual) = x < y.value
Base.:(<=)(x::_R34MultiDual, y::_R34MultiDual) = x.value <= y.value
Base.:(<=)(x::_R34MultiDual, y::Real) = x.value <= y
Base.:(<=)(x::Real, y::_R34MultiDual) = x <= y.value
Base.:(+)(x::_R34MultiDual) = x
Base.:(-)(x::_R34MultiDual{N}) where {N} = _R34MultiDual{N}(-x.value, _R34Partials{N}(map(-, x.partials.values)))
Base.:(+)(x::_R34MultiDual{N}, y::_R34MultiDual{N}) where {N} = _R34MultiDual{N}(x.value + y.value, _R34Partials{N}(map(+, x.partials.values, y.partials.values)))
Base.:(-)(x::_R34MultiDual{N}, y::_R34MultiDual{N}) where {N} = _R34MultiDual{N}(x.value - y.value, _R34Partials{N}(map(-, x.partials.values, y.partials.values)))
Base.:(*)(x::_R34MultiDual{N}, y::_R34MultiDual{N}) where {N} = _R34MultiDual{N}(x.value * y.value, _R34Partials{N}(map((dx, dy) -> dx * y.value + x.value * dy, x.partials.values, y.partials.values)))
Base.:(/)(x::_R34MultiDual{N}, y::_R34MultiDual{N}) where {N} = _R34MultiDual{N}(x.value / y.value, _R34Partials{N}(map((dx, dy) -> (dx * y.value - x.value * dy) / (y.value * y.value), x.partials.values, y.partials.values)))
Base.inv(x::_R34MultiDual{N}) where {N} = _R34MultiDual{N}(inv(x.value), _R34Partials{N}(map(dx -> -dx / (x.value * x.value), x.partials.values)))
Base.abs(x::_R34MultiDual) = x.value < 0.0 ? -x : x
Base.sqrt(x::_R34MultiDual{N}) where {N} = (s = sqrt(x.value); _R34MultiDual{N}(s, _R34Partials{N}(map(dx -> dx / (2.0 * s), x.partials.values))))
Base.exp(x::_R34MultiDual{N}) where {N} = (e = exp(x.value); _R34MultiDual{N}(e, _R34Partials{N}(map(dx -> e * dx, x.partials.values))))
Base.expm1(x::_R34MultiDual{N}) where {N} = (e = exp(x.value); _R34MultiDual{N}(expm1(x.value), _R34Partials{N}(map(dx -> e * dx, x.partials.values))))
Base.log(x::_R34MultiDual{N}) where {N} = _R34MultiDual{N}(log(x.value), _R34Partials{N}(map(dx -> dx * inv(x.value), x.partials.values)))
Base.log1p(x::_R34MultiDual{N}) where {N} = _R34MultiDual{N}(log1p(x.value), _R34Partials{N}(map(dx -> dx / (1.0 + x.value), x.partials.values)))
SpecialFunctions.loggamma(x::_R34MultiDual{N}) where {N} = (dg = SpecialFunctions.digamma(x.value); _R34MultiDual{N}(SpecialFunctions.loggamma(x.value), _R34Partials{N}(map(dx -> dg * dx, x.partials.values))))
SpecialFunctions.digamma(x::_R34MultiDual{N}) where {N} = (tg = SpecialFunctions.trigamma(x.value); _R34MultiDual{N}(SpecialFunctions.digamma(x.value), _R34Partials{N}(map(dx -> tg * dx, x.partials.values))))
SpecialFunctions.erfc(x::_R34MultiDual{N}) where {N} = (s = -(2.0 / sqrt(π)) * exp(-x.value * x.value); _R34MultiDual{N}(SpecialFunctions.erfc(x.value), _R34Partials{N}(map(dx -> s * dx, x.partials.values))))
SpecialFunctions.logerfc(x::_R34MultiDual{N}) where {N} = (v = SpecialFunctions.logerfc(x.value); s = -(2.0 / sqrt(π)) * exp(-x.value * x.value - v); _R34MultiDual{N}(v, _R34Partials{N}(map(dx -> s * dx, x.partials.values))))

# 2nd-order nested Dual mimicking ForwardDiff.Dual{T2, Dual{T1, Float64}}
struct _R34Dual2 <: Real
    val::_R34Dual
    der::_R34Dual
end
_R34Dual2(x::Real) = _R34Dual2(_R34Dual(x), _R34Dual(0.0, 0.0))
_R34Dual2(x::_R34Dual2) = x
Base.promote_rule(::Type{_R34Dual2}, ::Type{<:Real}) = _R34Dual2
Base.convert(::Type{_R34Dual2}, x::Real) = _R34Dual2(_R34Dual(x), _R34Dual(0.0, 0.0))
Base.convert(::Type{_R34Dual2}, x::_R34Dual2) = x
Base.float(x::_R34Dual2) = x
Base.zero(::Type{_R34Dual2}) = _R34Dual2(_R34Dual(0.0, 0.0), _R34Dual(0.0, 0.0))
Base.one(::Type{_R34Dual2}) = _R34Dual2(_R34Dual(1.0, 0.0), _R34Dual(0.0, 0.0))
Base.iszero(x::_R34Dual2) = iszero(x.val)
Base.isfinite(x::_R34Dual2) = isfinite(x.val)
Base.isnan(x::_R34Dual2) = isnan(x.val)
Base.isinf(x::_R34Dual2) = isinf(x.val)
Base.:(==)(x::_R34Dual2, y::_R34Dual2) = x.val == y.val
Base.:(==)(x::_R34Dual2, y::Real) = x.val == y
Base.:(==)(x::Real, y::_R34Dual2) = x == y.val
Base.:(<)(x::_R34Dual2, y::_R34Dual2) = x.val < y.val
Base.:(<)(x::_R34Dual2, y::Real) = x.val < y
Base.:(<)(x::Real, y::_R34Dual2) = x < y.val
Base.:(<=)(x::_R34Dual2, y::_R34Dual2) = x.val <= y.val
Base.:(<=)(x::_R34Dual2, y::Real) = x.val <= y
Base.:(<=)(x::Real, y::_R34Dual2) = x <= y.val
Base.:(+)(x::_R34Dual2) = x
Base.:(-)(x::_R34Dual2) = _R34Dual2(-x.val, -x.der)
Base.:(+)(x::_R34Dual2, y::_R34Dual2) = _R34Dual2(x.val + y.val, x.der + y.der)
Base.:(-)(x::_R34Dual2, y::_R34Dual2) = _R34Dual2(x.val - y.val, x.der - y.der)
Base.:(*)(x::_R34Dual2, y::_R34Dual2) = _R34Dual2(x.val * y.val, x.der * y.val + x.val * y.der)
Base.:(/)(x::_R34Dual2, y::_R34Dual2) = x * inv(y)
Base.inv(x::_R34Dual2) = _R34Dual2(inv(x.val), -x.der / (x.val * x.val))
Base.exp(x::_R34Dual2) = (e = exp(x.val); _R34Dual2(e, e * x.der))
Base.log(x::_R34Dual2) = _R34Dual2(log(x.val), x.der / x.val)
Base.log1p(x::_R34Dual2) = _R34Dual2(log1p(x.val), x.der / (one(_R34Dual) + x.val))
SpecialFunctions.loggamma(x::_R34Dual2) = _R34Dual2(SpecialFunctions.loggamma(x.val), SpecialFunctions.digamma(x.val) * x.der)
SpecialFunctions.digamma(x::_R34Dual2) = _R34Dual2(SpecialFunctions.digamma(x.val), SpecialFunctions.trigamma(x.val) * x.der)

@testset "Round 34 Regression Fixes" begin
    @testset "R34-C1: _gamma_logq_ad large-z Stirling branch does not double-subtract log(z)" begin
        lq = Sellke._gamma_logq_ad(_R34Dual(150.0, 1.0), _R34Dual(1e12, 0.0))
        lq_ref = -1e12 + 149.0 * log(1e12) - SpecialFunctions.loggamma(150.0) +
                 log1p((149.0 / 1e12) * (1.0 + 148.0 / 1e12))
        @test isapprox(lq.val, lq_ref; rtol = 1e-13)
        @test abs(lq.val - lq_ref) < 1e-6
        @test isapprox(lq.der, log(1e12) - SpecialFunctions.digamma(150.0); rtol = 1e-10)
    end

    @testset "R34-C2: Slot-by-slot _combine_ratio_partials_2 preserves non-dominant finite partials & strips primals" begin
        # Multi-slot Weibull logpdf: x = 1e-305, λ = 1e200 (|lx - lλ| > 1100)
        xM = _R34MultiDual{2}(1e-305, _R34Partials{2}((1.0, 0.0)))
        λM = _R34MultiDual{2}(1e200, _R34Partials{2}((0.0, 1.0)))
        lpM = Sellke._logpdf_ad(Weibull(2.0, λM), xM)
        @test isfinite(lpM.partials.values[1]) && isapprox(lpM.partials.values[1], 1e305; rtol = 1e-12)
        @test isfinite(lpM.partials.values[2]) && isapprox(lpM.partials.values[2], -2e-200; rtol = 1e-12)
        # 1D Gamma logpdf with subnormal x (constant) and active θ
        d1 = Sellke._logpdf_ad(Gamma(2.0, _R34Dual(1.0, 1.0)), 1e-310)
        @test isfinite(d1.der) && isapprox(d1.der, -2.0; rtol = 1e-12)
        # Exact cancellation on joint (c*t, t) at subnormal scale
        t = _R34Dual(1e-310, 1.0)
        lc_g = Sellke._logccdf_ad(Gamma(2.0, t), _R34Dual(3.0 * 1e-310, 3.0))
        @test !isnan(lc_g.der) && abs(lc_g.der) < 1e-5
    end

    @testset "R34-H1: LogNormal Mills-ratio factorization fixes pure Float64, np==0, subnormal H & coupled (H, μ)" begin
        # Pure Float64 (1 + z/σ - H*h) no longer produces (+Inf) - (+Inf) = NaN
        rsv_f64 = remaining_susceptibility_var(MultiHitThreshold(LogNormal(-1e-320, 1e-320)), 1.0)
        @test !isnan(rsv_f64) && isinf(rsv_f64) && rsv_f64 < 0.0
        # np == 0 overflow where both t1 and t2 overflow in opposite-sign derivatives
        μM = _R34MultiDual{3}(log(1e-300) - 1.0, _R34Partials{3}((1.0, 0.0, 0.0)))
        σM = _R34MultiDual{3}(1e-300, _R34Partials{3}((0.0, 1.0, 0.0)))
        HM = _R34MultiDual{3}(1e-300, _R34Partials{3}((0.0, 0.0, 1.0)))
        rsv_np0 = remaining_susceptibility_var(MultiHitThreshold(LogNormal(μM, σM)), HM)
        @test !isnan(rsv_np0.value) && all(!isnan, rsv_np0.partials.values)
        # Subnormal H at LogNormal(-675.3, 1.0)
        μL = _R34MultiDual{3}(-675.3, _R34Partials{3}((1.0, 0.0, 0.0)))
        σL = _R34MultiDual{3}(1.0, _R34Partials{3}((0.0, 1.0, 0.0)))
        HL = _R34MultiDual{3}(1e-310, _R34Partials{3}((0.0, 0.0, 1.0)))
        rsv_sub = remaining_susceptibility_var(MultiHitThreshold(LogNormal(μL, σL)), HL)
        @test isfinite(rsv_sub.value) && all(!isnan, rsv_sub.partials.values)
        # Coupled (H, μ) = (1e-310 * exp(t), t) gives exact dh/dt = -h and drsv/dt = -2*rsv
        μ_c = _R34Dual(-675.3, 1.0)
        H_c = _R34Dual(1e-310, 1e-310) # dH/dt = H at t = 0
        h_c = effective_hazard(MultiHitThreshold(LogNormal(μ_c, 1.0)), H_c)
        @test isfinite(h_c.der) && isapprox(h_c.der, -h_c.val; rtol = 1e-12)
        r_c = remaining_susceptibility_var(MultiHitThreshold(LogNormal(μ_c, 1.0)), H_c)
        @test isfinite(r_c.der) && isapprox(r_c.der, -2.0 * r_c.val; rtol = 1e-12)
    end

    @testset "R34-H2: LogNormal _logpdf_ad & survival_laplace_deriv avoid linear z/σ overflow" begin
        μM = _R34MultiDual{3}(-1e-180, _R34Partials{3}((1.0, 0.0, 0.0)))
        σM = _R34MultiDual{3}(1e-200, _R34Partials{3}((0.0, 1.0, 0.0)))
        HM = _R34MultiDual{3}(1.0, _R34Partials{3}((0.0, 0.0, 1.0)))
        sd = survival_laplace_deriv(MultiHitThreshold(LogNormal(μM, σM)), HM)
        @test !isnan(sd.value) && all(!isnan, sd.partials.values)
        μM2 = _R34MultiDual{3}(-1e-50, _R34Partials{3}((1.0, 0.0, 0.0)))
        lp = Sellke._logpdf_ad(LogNormal(μM2, σM), HM)
        @test !isnan(lp.value) && all(!isnan, lp.partials.values)
    end

    @testset "R34-H3 & R34-M2: _logccdf_ad(Gamma) large-z cancellation-free log_mult & -expm1(lp_p)" begin
        # Exact scaled derivative at z = 1e20 (no -z - (-z) cancellation)
        d_sc = Sellke._logccdf_ad(Gamma(2.0, _R34Dual(1e-300, 1e-320)), 1e-280)
        @test isfinite(d_sc.der) && isapprox(d_sc.der, 1e-320 * 1e300 * 1e20; rtol = 1e-10)
        # Small k at zp == 0 uses -expm1(lp_p) instead of 1 - p0 cancellation
        d_m2 = Sellke._logccdf_ad(Gamma(_R34Dual(1e-14, 1.0), 1e50), 1e-310)
        @test isfinite(d_m2.der) && d_m2.der > 0.0
    end

    @testset "R34-H4: _safe_div_ad nested Dual preserves 2nd derivatives at 1e±305" begin
        u_lo = _R34Dual2(_R34Dual(1e-305, 1.0), _R34Dual(1.0, 0.0))
        q_lo = Sellke._safe_div_ad(one(u_lo), u_lo)
        @test !isnan(q_lo.der.der) && isinf(q_lo.der.der) && q_lo.der.der > 0.0
        u_sc = _R34Dual2(_R34Dual(1.0, 1.0), _R34Dual(1.0, 0.0))
        q_sc = Sellke._safe_div_ad(u_sc * convert(_R34Dual2, 1e-305),
                                   convert(_R34Dual2, 1e-305) + u_sc * convert(_R34Dual2, 1e-305))
        @test isapprox(q_sc.der.der, -0.25; rtol = 1e-12)
    end

    @testset "R34-H5 & _safe_ccdf Gamma z==0: survival_laplace(Gamma) exact value & ∂S/∂α at zp==0" begin
        s_f64 = survival_laplace(MultiHitThreshold(Gamma(1e-4, 1e50)), 1e-310)
        lp_ref = 1e-4 * (log(1e-310) - log(1e50)) - SpecialFunctions.loggamma(1.0 + 1e-4)
        @test isapprox(s_f64, -expm1(lp_ref); rtol = 1e-12)
        s_ad = survival_laplace(MultiHitThreshold(Gamma(_R34Dual(1e-4, 1.0), 1e50)), 1e-310)
        s_fd = (survival_laplace(MultiHitThreshold(Gamma(1e-4 + 1e-8, 1e50)), 1e-310) -
                survival_laplace(MultiHitThreshold(Gamma(1e-4 - 1e-8, 1e50)), 1e-310)) / 2e-8
        @test isapprox(s_ad.der, s_fd; rtol = 1e-5)
    end

    @testset "R34-H6 & R34-H10: Weibull k==1 ez==0 & _logccdf_ad ez==0 nonzero derivatives" begin
        lp_w = Sellke._logpdf_ad(Weibull(1.0, 1e200), _R34Dual(1e-310, 1.0))
        @test isapprox(lp_w.der, -1e-200; rtol = 1e-12)
        sd_w = survival_laplace_deriv(MultiHitThreshold(Weibull(1.0, 1e100)), _R34Dual(1e-310, 1.0))
        @test isapprox(sd_w.der, 1e-200; rtol = 1e-12)
        lc_w = Sellke._logccdf_ad(Weibull(2.0, 1e-150), _R34Dual(1e-315, 1.0))
        @test isapprox(lc_w.der, -2.0 * (1e-315 / 1e-300); rtol = 1e-10)
    end

    @testset "R34-H7 & R34-M3: Gamma effective_hazard & rsv include 1/Q at zp==0 and O(z) ∂/∂H at α=2" begin
        h_h7 = effective_hazard(MultiHitThreshold(Gamma(1e-5, 1e50)), 1e-300)
        lp_h7 = 1e-5 * (log(1e-300) - log(1e50)) - SpecialFunctions.loggamma(1.0 + 1e-5)
        h_ref = exp((1e-5 - 1.0) * (log(1e-300) - log(1e50)) - log(1e50) -
                    SpecialFunctions.loggamma(1e-5) - log(-expm1(lp_h7)))
        @test isapprox(h_h7, h_ref; rtol = 1e-12)
        r_h7 = remaining_susceptibility_var(MultiHitThreshold(Gamma(1e-5, 1e50)), 1e-300)
        @test isapprox(r_h7, (h_ref / 1e-300) * (1.0 - 1e-5 - 1e-300 * h_ref); rtol = 1e-10) || isinf(r_h7)
        # α = 2 (as Dual so non-integer-shortcut path is exercised) exact ∂/∂H = +2/θ^3
        αM = _R34MultiDual{2}(2.0, _R34Partials{2}((1.0, 0.0)))
        HM = _R34MultiDual{2}(1e-310, _R34Partials{2}((0.0, 1.0)))
        r_m3 = remaining_susceptibility_var(MultiHitThreshold(Gamma(αM, 1e50)), HM)
        @test isapprox(r_m3.partials.values[2], 2.0 / 1e50^3; rtol = 1e-10)
    end

    @testset "R34-H8: remaining_susceptibility_var(Weibull) joint (H, θ) at subnormal scale" begin
        t = _R34Dual(1e-320, 1.0)
        for α in (0.5, 2.0, 3.0)
            r = remaining_susceptibility_var(MultiHitThreshold(Weibull(α, t)), _R34Dual(2.0 * 1e-320, 2.0))
            @test !isnan(r.val) && !isnan(r.der)
        end
    end

    @testset "R34-H9: _gamma_logq_ad small a, subnormal z avoids (-Inf)+(+Inf)=NaN" begin
        lq = Sellke._gamma_logq_ad(_R34Dual(0.25, 0.0), _R34Dual(1e-310, 1.0))
        @test !isnan(lq.val) && !isnan(lq.der) && lq.der < 0.0
    end

    @testset "R34-H11: rare_event_final_size handles tilted LogNormal dwell underflow & -Inf RB" begin
        res = Sellke._summarize_rare_estimates([-Inf, -Inf], :importance_sampling, 0.0, 2)
        @test res.prob == 0.0 && isfinite(res.se) && res.se == 0.0
        res_hi = Sellke._summarize_rare_estimates([Inf, Inf], :importance_sampling, 0.0, 2)
        @test isinf(res_hi.prob) && res_hi.prob > 0.0
        # Extreme LogNormal dwell that underflows τ = exp(log_τ) to 0.0 does not produce NaN
        out = rare_event_final_size(10, 1, 2.0, LogNormal(-800.0, 2.0), 3;
                                    method = :rb_esscher, n_samples = 16, tilt = 0.5, seed = 34)
        @test !isnan(out.prob) && !isnan(out.se) && !isnan(out.ess)
        out2 = rare_event_final_size(10, 1, 2.0, LogNormal(-800.0, 2.0), 3;
                                     method = :stopping_is, n_samples = 16, tilt = 0.5, seed = 34)
        @test !isnan(out2.prob) && !isnan(out2.se) && !isnan(out2.ess)
    end

    @testset "R34-M1: hybrid.jl Markov carry/reactivation rate-ratio & :probability overflow-safe" begin
        rn = @reaction_network begin
            β * S * I / N, S --> I
            γ, I --> R
        end
        # Intervention switching γ from 1e-200 to 1e200 (old_rate / new_rate underflow)
        iv1 = InterventionProgram([set_param(:γ, 1e200; during = (1.0, 5.0), carry_autonomous = true)])
        prob1 = SellkeProblem(rn, [:S => 5, :I => 3, :R => 0], (0.0, 5.0),
                              [:β => 0.0, :γ => 1e-200, :N => 8.0]; interventions = iv1)
        sol1 = solve(prob1, SellkeHybrid(); seed = 34)
        @test sol1.retcode == SciMLBase.ReturnCode.Success
        @test all(isfinite, sol1.t)
        # Reverse: 1e200 -> 1e-200 (old_rate / new_rate overflows Float64)
        iv2 = InterventionProgram([set_param(:γ, 1e-200; during = (1e-201, 1.0), carry_autonomous = true)])
        prob2 = SellkeProblem(rn, [:S => 5, :I => 3, :R => 0], (0.0, 1.0),
                              [:β => 0.0, :γ => 1e200, :N => 8.0]; interventions = iv2)
        sol2 = solve(prob2, SellkeHybrid(); seed = 34)
        @test sol2.retcode == SciMLBase.ReturnCode.Success
        @test all(isfinite, sol2.t)
        # Discrete :probability carry with tiny p = 1e-300 -> 0.5 (log-domain carry)
        iv3 = InterventionProgram([set_param(:γ, 0.5; during = (2.0, 6.0), carry_autonomous = true)])
        prob3 = SellkeProblem(rn, [:S => 5, :I => 5, :R => 0], (0.0, 6.0),
                              [:β => 0.0, :γ => 1e-300, :N => 10.0]; interventions = iv3)
        sol3 = solve(prob3, SellkeDiscrete(dt = 1.0, hazard_mode = :probability); seed = 34)
        @test sol3.retcode == SciMLBase.ReturnCode.Success
        @test all(isfinite, sol3.t)
    end

    @testset "R34-M4 & NBRep 2nd-order AD: coupled (μ, ϕ) and 2nd ∂ϕ² at subnormal ϕ" begin
        t = _R34Dual(1e-320, 1.0)
        ll0 = Sellke._loglik_from_base(NegativeBinomialReporting(1.0, t), [t], [0])
        @test isfinite(ll0.der) && isapprox(ll0.der, -log(2.0); rtol = 1e-12)
        # 2nd-order nested Dual ∂²/∂ϕ² at ϕ = 1e-320 for y = 0, 1, 5, 2000
        ϕ2 = _R34Dual2(_R34Dual(1e-320, 1.0), _R34Dual(1.0, 0.0))
        for y in (0, 1, 5, 2000)
            ll2 = Sellke._logpmf_negbin_mean_disp(y, 1.0, ϕ2)
            @test !isnan(ll2.der.der)
        end
    end

    @testset "R34-M5: LogNormal _logccdf_ad & _logcdf_inclusive_ad preserve finite derivs in (-27.29, -27.0)" begin
        d_cc = Sellke._logccdf_ad(LogNormal(_R34Dual(27.1 * sqrt(2.0), 1.0), 1.0), 1.0)
        @test isfinite(d_cc.der) && d_cc.der > 0.0
        d_cf = Sellke._logcdf_inclusive_ad(LogNormal(_R34Dual(-27.1 * sqrt(2.0), 1.0), 1.0), 1.0)
        @test isfinite(d_cf.der) && d_cf.der < 0.0
    end

    @testset "R34-M6: _chain_binomial_step! huge Poisson mean & GammaLinearTraits(1e-310)" begin
        @test_throws ArgumentError GammaLinearTraits(1e-310)
        rn_open = @reaction_network begin
            μ, 0 --> S
            γ, S --> R
        end
        prob_open = SellkeProblem(rn_open, [:S => 10, :R => 0], (0.0, 2.0), [:μ => 1e25, :γ => 0.1])
        @test_throws OverflowError solve(prob_open, SellkeChainBinomial(dt = 1.0); rng = MersenneTwister(1))
    end

    @testset "R34-L1: ExponentialWaning 4-term Horner continuity at wa = 1e-4" begin
        ew = ExponentialWaning(1.0)
        @test abs(ew(1e-4 + 1e-14) - ew(1e-4 - 1e-14)) < 1e-13
        @test isapprox(ew(1e-4 - 1e-15), -expm1(-(1e-4 - 1e-15)); rtol = 1e-15)
    end

    @testset "Bonus Live-Probe Fix: weibull_mean_sd exact finite ∂λ/∂(μ,σ) at subnormal scale" begin
        μM = _R34MultiDual{2}(1e-320, _R34Partials{2}((1.0, 0.0)))
        σM = _R34MultiDual{2}(1e-320, _R34Partials{2}((0.0, 1.0)))
        w = weibull_mean_sd(μM, σM)
        k_w = Distributions.shape(w)
        λ_w = Distributions.scale(w)
        @test !any(isnan, k_w.partials.values)
        @test !any(isnan, λ_w.partials.values)
        # At cv = 1, k = 1, Γ(2) = 1, c_λ = ψ(2) ≈ 0.422784335
        c_λ = SpecialFunctions.digamma(2.0)
        @test isapprox(λ_w.partials.values[1], 1.0 + c_λ; rtol = 1e-12)
        @test isapprox(λ_w.partials.values[2], -c_λ; rtol = 1e-12)
    end
end
