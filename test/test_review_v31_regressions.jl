using Test
using Sellke
using Distributions
using Catalyst
using SciMLBase
using SpecialFunctions
using Random

# Local minimal Dual strictly matching ForwardDiff 1.5.0 semantics:
# - Does NOT define `Base.Float64(::_R31Dual)` so any accidental `Float64(::Dual)` leak throws MethodError.
# - `iszero(Dual(0.0, 1.0)) == true` and primal-only comparisons match ForwardDiff.
struct _R31Dual <: Real
    val::Float64
    der::Float64
end
_R31Dual(x::Real) = _R31Dual(Float64(x), 0.0)
_R31Dual(x::_R31Dual) = x
Base.float(x::_R31Dual) = x
Base.float(::Type{_R31Dual}) = _R31Dual
Base.promote_rule(::Type{_R31Dual}, ::Type{T}) where {T <: Real} = _R31Dual
Base.convert(::Type{_R31Dual}, x::_R31Dual) = x
Base.convert(::Type{_R31Dual}, x::Real) = _R31Dual(Float64(x), 0.0)
Base.zero(::Type{_R31Dual}) = _R31Dual(0.0, 0.0)
Base.one(::Type{_R31Dual}) = _R31Dual(1.0, 0.0)
Base.iszero(x::_R31Dual) = iszero(x.val)
Base.isfinite(x::_R31Dual) = isfinite(x.val)
Base.isinf(x::_R31Dual) = isinf(x.val)
Base.isnan(x::_R31Dual) = isnan(x.val)
Base.isinteger(x::_R31Dual) = isinteger(x.val)
Base.signbit(x::_R31Dual) = signbit(x.val)
Base.eps(::Type{_R31Dual}) = eps(Float64)
Base.eps(x::_R31Dual) = eps(x.val)
Base.:(==)(a::_R31Dual, b::_R31Dual) = a.val == b.val
Base.:(==)(a::_R31Dual, b::Real) = a.val == b
Base.:(==)(a::Real, b::_R31Dual) = a == b.val
Base.:(<)(a::_R31Dual, b::_R31Dual) = a.val < b.val
Base.:(<)(a::_R31Dual, b::Real) = a.val < b
Base.:(<)(a::Real, b::_R31Dual) = a < b.val
Base.:(<=)(a::_R31Dual, b::_R31Dual) = a.val <= b.val
Base.:(<=)(a::_R31Dual, b::Real) = a.val <= b
Base.:(<=)(a::Real, b::_R31Dual) = a <= b.val
Base.isless(a::_R31Dual, b::_R31Dual) = isless(a.val, b.val)
Base.abs(a::_R31Dual) = a.val < 0.0 ? _R31Dual(-a.val, -a.der) : _R31Dual(a.val, a.der)
Base.:(+)(a::_R31Dual, b::_R31Dual) = _R31Dual(a.val + b.val, a.der + b.der)
Base.:(-)(a::_R31Dual) = _R31Dual(-a.val, -a.der)
Base.:(-)(a::_R31Dual, b::_R31Dual) = _R31Dual(a.val - b.val, a.der - b.der)
Base.:(*)(a::_R31Dual, b::_R31Dual) = _R31Dual(a.val * b.val, a.val * b.der + a.der * b.val)
Base.:(/)(a::_R31Dual, b::Float64) = _R31Dual(a.val / b, a.der / b)
Base.:(/)(a::_R31Dual, b::_R31Dual) = _R31Dual(a.val / b.val, (a.der * b.val - a.val * b.der) / (b.val * b.val))
Base.inv(a::_R31Dual) = _R31Dual(inv(a.val), -a.der / (a.val * a.val))
Base.sqrt(a::_R31Dual) = _R31Dual(sqrt(a.val), a.der / (2.0 * sqrt(a.val)))
Base.exp(a::_R31Dual) = (e = exp(a.val); _R31Dual(e, e * a.der))
Base.expm1(a::_R31Dual) = _R31Dual(expm1(a.val), exp(a.val) * a.der)
Base.log(a::_R31Dual) = _R31Dual(log(a.val), a.der * inv(a.val))
Base.log1p(a::_R31Dual) = _R31Dual(log1p(a.val), a.der / (1.0 + a.val))
Base.ldexp(a::_R31Dual, e::Integer) = _R31Dual(ldexp(a.val, e), ldexp(a.der, e))
Base.flipsign(a::_R31Dual, b::Real) = signbit(b) ? -a : a
SpecialFunctions.loggamma(x::_R31Dual) = _R31Dual(SpecialFunctions.loggamma(x.val), SpecialFunctions.digamma(x.val) * x.der)
SpecialFunctions.digamma(x::_R31Dual) = _R31Dual(SpecialFunctions.digamma(x.val), SpecialFunctions.trigamma(x.val) * x.der)
SpecialFunctions.erfc(x::_R31Dual) = _R31Dual(SpecialFunctions.erfc(x.val), -(2.0 / sqrt(π)) * exp(-x.val * x.val) * x.der)
Sellke._primal_f64(x::_R31Dual) = x.val
Sellke._primal_val(x::_R31Dual) = x.val

@testset "Round 31 Regression Fixes" begin
    @testset "R31-H1: _safe_div_ad & _safe_inv_ad preserve exact finite partials on subnormal b" begin
        for x in (1e-320, 1e-310, 5e-324, 1e-200)
            a = _R31Dual(x, 0.0)
            b = _R31Dual(x, 1.0)
            q = Sellke._safe_div_ad(a, b)
            @test q.val == 1.0
            @test !isnan(q.der)
            @test q.der == -inv(x) || (isinf(inv(x)) && q.der == -Inf)

            # Same subnormal numerator and denominator differentiated wrt numerator
            a2 = _R31Dual(x, 1.0)
            b2 = _R31Dual(x, 0.0)
            q2 = Sellke._safe_div_ad(a2, b2)
            @test q2.val == 1.0
            @test !isnan(q2.der)
            @test q2.der == inv(x) || (isinf(inv(x)) && q2.der == Inf)

            # Diagonal a == b with identical dual perturbation -> d/dx(x/x) = 0 (not NaN!)
            ab = _R31Dual(x, 1.0)
            q3 = Sellke._safe_div_ad(ab, ab)
            @test q3.val == 1.0
            @test q3.der == 0.0

            # MultiHitThreshold Gamma/Weibull/Exponential with subnormal θ = H = 1e-320
            m_g = MultiHitThreshold(Gamma(2.0, _R31Dual(1e-320, 1.0)))
            sg = survival_laplace(m_g, 1e-320)
            @test isfinite(sg.val) && !isnan(sg.der)
            @test sg.der > 0.0
        end
        # _safe_inv_ad on subnormal does not produce NaN
        inv_sub = Sellke._safe_inv_ad(_R31Dual(1e-320, 1.0))
        @test isinf(inv_sub.val) && inv_sub.val > 0.0
        @test !isnan(inv_sub.der) && inv_sub.der < 0.0
    end

    @testset "R31-H2: Gamma zp == 0.0 uses exact -expm1(log_P) / _log1mexp_ad(log_P)" begin
        # Very small shape α = 1e-3 with underflowed z = H/θ = 0.0 (H = 1e-200, θ = 1e200):
        # P(α, z) ≈ z^α / Γ(α+1) ≈ exp(-400 * log(10) * 1e-3) ≈ 0.398, so Q = 1 - P ≈ 0.602, NOT exp(-P) ≈ 0.672!
        α = 1e-3
        H = 1e-200
        θ = 1e200
        log_P_true = α * (log(H) - log(θ)) - SpecialFunctions.loggamma(α + 1.0)
        Q_true = -expm1(log_P_true)
        logQ_true = log(-expm1(log_P_true))

        m = MultiHitThreshold(Gamma(_R31Dual(α, 1.0), θ))
        s = survival_laplace(m, H)
        @test isapprox(s.val, Q_true; rtol = 1e-12)
        # Finite-difference check on ∂Q/∂α
        h_fd = 1e-7
        lp_p = (α + h_fd) * (log(H) - log(θ)) - SpecialFunctions.loggamma(α + h_fd + 1.0)
        lp_m = (α - h_fd) * (log(H) - log(θ)) - SpecialFunctions.loggamma(α - h_fd + 1.0)
        dQ_dα_fd = ((-expm1(lp_p)) - (-expm1(lp_m))) / (2h_fd)
        @test isapprox(s.der, dQ_dα_fd; rtol = 1e-6)

        lc = Sellke._logccdf_ad(Gamma(_R31Dual(α, 1.0), θ), H)
        @test isapprox(lc.val, logQ_true; rtol = 1e-12)
        dlogQ_dα_fd = (log(-expm1(lp_p)) - log(-expm1(lp_m))) / (2h_fd)
        @test isapprox(lc.der, dlogQ_dα_fd; rtol = 1e-6)
    end

    @testset "R31-H3: MultiHitThreshold H = 0 preserves exact θ Dual partials for finite θ" begin
        # Exponential: L'(H) = -exp(-H/θ)/θ at H = 0 -> -1/θ, ∂/∂θ = +1/θ^2
        θd = _R31Dual(2.0, 1.0)
        @test isapprox(survival_laplace_deriv(MultiHitThreshold(Exponential(θd)), 0.0).der, 0.25; rtol = 1e-12)
        @test isapprox(survival_laplace_deriv(MultiHitThreshold(Exponential(θd)), _R31Dual(0.0, 0.0)).der, 0.25; rtol = 1e-12)
        # Gamma(1, θ) and Weibull(1, θ) at H = 0 with Dual H: ∂/∂θ(-1/θ) = +1/θ^2 and ∂/∂H(-1/θ * exp(-H/θ)) = +1/θ^2
        @test isapprox(survival_laplace_deriv(MultiHitThreshold(Gamma(1.0, θd)), _R31Dual(0.0, 0.0)).der, 0.25; rtol = 1e-12)
        @test isapprox(survival_laplace_deriv(MultiHitThreshold(Weibull(1.0, θd)), _R31Dual(0.0, 0.0)).der, 0.25; rtol = 1e-12)
        @test isapprox(survival_laplace_deriv(MultiHitThreshold(Gamma(1.0, 2.0)), _R31Dual(0.0, 1.0)).der, 0.25; rtol = 1e-12)
        @test isapprox(survival_laplace_deriv(MultiHitThreshold(Weibull(1.0, 2.0)), _R31Dual(0.0, 1.0)).der, 0.25; rtol = 1e-12)
        # Gamma(2, θ) at H = 0: L'(H) = -H/θ^2 exp(-H/θ) -> ∂L'/∂H = -1/θ^2 = -0.25
        @test isapprox(survival_laplace_deriv(MultiHitThreshold(Gamma(2.0, 2.0)), _R31Dual(0.0, 1.0)).der, -0.25; rtol = 1e-12)
        # Weibull(2, θ) at H = 0: L'(H) = -(2H/θ^2) exp(-(H/θ)^2) -> ∂L'/∂H = -2/θ^2 = -0.5
        @test isapprox(survival_laplace_deriv(MultiHitThreshold(Weibull(2.0, 2.0)), _R31Dual(0.0, 1.0)).der, -0.5; rtol = 1e-12)
        # remaining_susceptibility_var at H = 0 for Gamma(2, θ): -1/θ^2, ∂/∂θ = +2/θ^3 = +0.25
        @test isapprox(remaining_susceptibility_var(MultiHitThreshold(Gamma(2.0, θd)), _R31Dual(0.0, 0.0)).der, 0.25; rtol = 1e-12)
        # remaining_susceptibility_var at H = 0 for Weibull(2, θ): -2/θ^2, ∂/∂θ = +4/θ^3 = +0.5
        @test isapprox(remaining_susceptibility_var(MultiHitThreshold(Weibull(2.0, θd)), _R31Dual(0.0, 0.0)).der, 0.5; rtol = 1e-12)
    end

    @testset "R31-H4: No Float64(::Dual) MethodError in wrappers, _dist_partype, and _dist_mean_safe" begin
        θd = _R31Dual(1.0, 1.0)
        # Truncated with Dual parameters (Distributions stores Dual lower/upper bounds!)
        d_tr = truncated(Exponential(θd), 0.0, 5.0)
        @test Sellke._dist_partype(d_tr) === _R31Dual
        lc_tr = Sellke._logccdf_ad(d_tr, 1.0)
        @test isfinite(lc_tr.val) && isfinite(lc_tr.der) && lc_tr.der > 0.0
        lp_tr = Sellke._logpdf_ad(d_tr, 1.0)
        @test isfinite(lp_tr.val) && isfinite(lp_tr.der)

        # Censored with Dual parameter
        d_ce = Distributions.censored(Exponential(θd), 0.0, 5.0)
        @test Sellke._dist_partype(d_ce) === _R31Dual
        lc_ce = Sellke._logccdf_ad(d_ce, 1.0)
        @test isfinite(lc_ce.val) && isfinite(lc_ce.der)

        # LocationScale(Dirac(Dual)) and DiscreteNonParametric(Dual) where Distributions.partype returns Float64!
        d_ls = LocationScale(1.0, 2.0, Dirac(θd))
        @test Sellke._dist_partype(d_ls) === _R31Dual
        lc_ls = Sellke._logccdf_ad(d_ls, 2.0)
        @test lc_ls isa _R31Dual && lc_ls.val == 0.0 && lc_ls.der == 0.0
        lg_ls = Sellke._logsurv_ge_ad(d_ls, 3.0)
        @test lg_ls isa _R31Dual && lg_ls.val == 0.0
        lp_ls = Sellke._logpdf_ad(d_ls, 3.0)
        @test lp_ls isa _R31Dual && lp_ls.val == 0.0

        d_dnp = DiscreteNonParametric([1.0, 2.0], [_R31Dual(0.4, 1.0), _R31Dual(0.6, -1.0)])
        @test Sellke._dist_partype(d_dnp) === _R31Dual
        lc_dnp = Sellke._logccdf_ad(d_dnp, 1.0)
        @test lc_dnp isa _R31Dual && isapprox(lc_dnp.val, log(0.6); rtol = 1e-12)
        @test isapprox(lc_dnp.der, -1.0 / 0.6; rtol = 1e-12)

        # _dist_mean_safe / _dist_var_safe and remaining_susceptibility_var(MultiHitThreshold(LogNormal(Dual)))
        d_ln = LogNormal(_R31Dual(0.0, 1.0), 1.0)
        @test isfinite(Sellke._dist_mean_safe(d_ln))
        @test isfinite(Sellke._dist_var_safe(d_ln))
        rsv_ln = remaining_susceptibility_var(MultiHitThreshold(d_ln), 1.0)
        @test isfinite(rsv_ln.val) && isfinite(rsv_ln.der)
    end

    @testset "R31-H5: MultiHitThreshold AD/subnormal/tail NaN fixes (Exp/Gamma/Weibull/LogNormal)" begin
        # Subnormal θ = 1e-320 with H = 1e-320 in Exponential / Gamma(1) / Weibull(1) survival_laplace_deriv
        for d in (Exponential(_R31Dual(1e-320, 1.0)), Gamma(1.0, _R31Dual(1e-320, 1.0)), Weibull(1.0, _R31Dual(1e-320, 1.0)))
            v = survival_laplace_deriv(MultiHitThreshold(d), 1e-320)
            @test !isnan(v.val) && !isnan(v.der)
        end
        # LogNormal with extreme μ = -500, H = 1e-200 (z ≈ 39.5, lp_ln_p < -750) and H = 1e200
        for (μ, σ, H) in ((-500.0, 1.0, 1e-200), (0.0, 0.5, 1e200), (0.0, 1e-310, 1.0))
            v1 = survival_laplace_deriv(MultiHitThreshold(LogNormal(_R31Dual(μ, 1.0), σ)), H)
            v2 = survival_laplace_deriv(MultiHitThreshold(LogNormal(μ, _R31Dual(σ, 1.0))), H)
            v3 = survival_laplace_deriv(MultiHitThreshold(LogNormal(μ, σ)), _R31Dual(H, 1.0))
            @test !isnan(v1.val) && !isnan(v1.der)
            @test !isnan(v2.val) && !isnan(v2.der)
            @test !isnan(v3.val) && !isnan(v3.der)
        end
        # Weibull extreme right tail u = α * log(H/θ) = 500 * log(500) > 8.0 -> exact 0.0 without 0*Inf = NaN
        for fn in (survival_laplace, survival_laplace_deriv)
            v_α = fn(MultiHitThreshold(Weibull(_R31Dual(500.0, 1.0), 1.0)), 500.0)
            v_θ = fn(MultiHitThreshold(Weibull(500.0, _R31Dual(1.0, 1.0))), 500.0)
            v_H = fn(MultiHitThreshold(Weibull(500.0, 1.0)), _R31Dual(500.0, 1.0))
            @test v_α.val == 0.0 && v_α.der == 0.0
            @test v_θ.val == 0.0 && v_θ.der == 0.0
            @test v_H.val == 0.0 && v_H.der == 0.0
        end
    end

    @testset "R31-H6: remaining_susceptibility_var avoids 0*Inf = NaN in Gamma zp>50 & H=0 tiny θ" begin
        # Gamma zp > 50 with α = 1.0 (Dual) and tiny θ = 1e-200, H = 1e-100 (zp = 1e100 > 50, log_sc > 709)
        v_g_bigz = remaining_susceptibility_var(MultiHitThreshold(Gamma(_R31Dual(1.0, 1.0), 1e-200)), 1e-100)
        @test v_g_bigz.val == 0.0 && !isnan(v_g_bigz.der) && v_g_bigz.der < 0.0
        # Weibull(2, 1e-200) and Gamma(2, 1e-200) at H = 0 with Dual θ
        v_w2 = remaining_susceptibility_var(MultiHitThreshold(Weibull(2.0, _R31Dual(1e-200, 1.0))), 0.0)
        @test isinf(v_w2.val) && v_w2.val < 0.0 && !isnan(v_w2.der) && v_w2.der > 0.0
        v_g2 = remaining_susceptibility_var(MultiHitThreshold(Gamma(2.0, _R31Dual(1e-200, 1.0))), 0.0)
        @test isinf(v_g2.val) && v_g2.val < 0.0 && !isnan(v_g2.der) && v_g2.der > 0.0
        # Gamma(2, 1e-200) at H = 0 with Dual H
        v_g2h = remaining_susceptibility_var(MultiHitThreshold(Gamma(2.0, 1e-200)), _R31Dual(0.0, 1.0))
        @test isinf(v_g2h.val) && v_g2h.val < 0.0 && !isnan(v_g2h.der) && v_g2h.der > 0.0
    end

    @testset "R31-H7 & R31-L2: hybrid_saltation_sensitivity extreme rate0 & tiny dt_star log-domain fallback" begin
        # Case 1 (R31-H7): rate0 = β*exp(η*y0) underflows to 0.0 with k = η*a != 0 -> NO false crossing at t_star = 0.0!
        res_under = hybrid_saltation_sensitivity(1.0, 1.0, 1e-300, 1.0, 1.0, 1.0, 1.0; y0 = -500.0, T = 10.0)
        @test res_under.crossed == false
        @test res_under.t_star > 10.0
        @test res_under.dyT_dβ == 0.0 && res_under.dyT_dη == 0.0

        # Case 2 (R31-H7): rate0 = β*exp(η*y0) overflows to Inf -> crosses near t_star ≈ 0.0 without NaN
        res_over = hybrid_saltation_sensitivity(1.0, 1.0, 1e200, 1.0, 1.0, 1.0, 1.0; y0 = 600.0, T = 10.0)
        @test res_over.crossed == true
        @test isfinite(res_over.t_star) && res_over.t_star >= 0.0
        @test !isnan(res_over.dyT_dβ) && !isnan(res_over.dyT_dη)

        # Case 3 (R31-L2): dt_star_dβ underflows (< floatmin) while jump_vel = c*a - b = 1e200 is huge -> log-domain fallback gives nonzero finite dyT_dβ!
        res_l2 = hybrid_saltation_sensitivity(1.0, -1e200, 1.0, 1.0, 1.0, 0.0, 1.0; y0 = 730.0, T = 2.0)
        @test res_l2.crossed == true
        @test isfinite(res_l2.dyT_dβ) && res_l2.dyT_dβ < 0.0
        @test isfinite(res_l2.dyT_dη) && res_l2.dyT_dη < 0.0
    end

    @testset "R31-H8: classify.jl _dist_support_lo/hi handles Censored and Truncated gaps" begin
        # Competing exits from I1: I1 --> R (~ Dirac(2.0)) vs I1 --> I2 (~ d_cycle) with I2 --> I1 (~ Dirac(1.0)).
        # If d_cycle has true support strictly > 2.0, I1 --> I2 can never win -> no active cycle -> Level 1 (:final_size)!
        # If d_cycle has support < 2.0, I1 --> I2 can win -> active cycle I1 <-> I2 -> Level 2 (:trajectory)!
        # 1. Censored(Normal(0, 1), 3.0, 5.0) has true support [3.0, 5.0] > 2.0 -> :final_size
        rn_cens_hi = @sellke_network begin
            β, S + I1 --> 2I1
            ~ Dirac(2.0), I1 --> R
            ~ Distributions.censored(Normal(0.0, 1.0), 3.0, 5.0), I1 --> I2
            ~ Dirac(1.0), I2 --> I1
        end
        @test SellkeProblem(rn_cens_hi, [:S => 2, :I1 => 1, :I2 => 0, :R => 0], (0.0, 5.0), [:β => 0.1]).report.level === :final_size

        # 2. Censored(Normal(0, 1), 0.5, 1.0) has support [0.5, 1.0] strictly < 2.0 -> I1 --> I2 ALWAYS wins -> non-absorbing cycle -> :trajectory
        rn_cens_lo = @sellke_network begin
            β, S + I1 --> 2I1
            ~ Dirac(2.0), I1 --> R
            ~ Distributions.censored(Normal(0.0, 1.0), 0.5, 1.0), I1 --> I2
            ~ Dirac(1.0), I2 --> I1
        end
        @test SellkeProblem(rn_cens_lo, [:S => 2, :I1 => 1, :I2 => 0, :R => 0], (0.0, 5.0), [:β => 0.1]).report.level === :trajectory

        # 3. Truncated MixtureModel with gap: components [0.5, 1.0] and [3.0, 4.0], truncated to [0.5, 2.5] -> true max 1.0 < 2.0 -> I1 --> I2 ALWAYS wins -> :trajectory!
        # (Without R31-H8, naive hi = 2.5 > 2.0 would falsely claim I1 --> R can win and misclassify as :final_size.)
        rn_tr_gap = @sellke_network begin
            β, S + I1 --> 2I1
            ~ Dirac(2.0), I1 --> R
            ~ truncated(MixtureModel([Uniform(0.5, 1.0), Uniform(3.0, 4.0)], [0.5, 0.5]), 0.5, 2.5), I1 --> I2
            ~ Dirac(1.0), I2 --> I1
        end
        @test SellkeProblem(rn_tr_gap, [:S => 2, :I1 => 1, :I2 => 0, :R => 0], (0.0, 5.0), [:β => 0.1]).report.level === :trajectory

        # 4. Truncated DiscreteNonParametric with gap: atoms {1.0, 5.0}, truncated to [0.5, 3.0] -> true max 1.0 < 2.0 -> :trajectory
        rn_dnp_gap = @sellke_network begin
            β, S + I1 --> 2I1
            ~ Dirac(2.0), I1 --> R
            ~ truncated(DiscreteNonParametric([1.0, 5.0], [0.5, 0.5]), 0.5, 3.0), I1 --> I2
            ~ Dirac(1.0), I2 --> I1
        end
        @test SellkeProblem(rn_dnp_gap, [:S => 2, :I1 => 1, :I2 => 0, :R => 0], (0.0, 5.0), [:β => 0.1]).report.level === :trajectory

        # 5. Truncated integer lattice: Poisson(2) truncated to [0.0, 1.7] -> true max 1.0 < 2.0 -> :trajectory,
        # while truncated to [2.2, 4.7] -> true min 3.0 > 2.0 -> :final_size
        rn_pois_tr = @sellke_network begin
            β, S + I1 --> 2I1
            ~ Dirac(2.0), I1 --> R
            ~ truncated(Poisson(2.0), 2.2, 4.7), I1 --> I2
            ~ Dirac(1.0), I2 --> I1
        end
        @test SellkeProblem(rn_pois_tr, [:S => 2, :I1 => 1, :I2 => 0, :R => 0], (0.0, 5.0), [:β => 0.1]).report.level === :final_size
    end

    @testset "R31-M1 & R31-M2: Zero-hazard group & tiny-threshold CHVInversion crossings" begin
        # R31-M1: Two driven groups: Group 1 has zero hazard (β1 = 0) and tiny threshold rq = 1e-15;
        # Group 2 has positive hazard (β2 = 1.0). Group 1 must NEVER fire!
        rn_m1 = @sellke_network begin
            β1, S1 + I --> I + E1, [threshold = Dirac(1e-15)]
            β2, S2 + I --> I + E2, [threshold = Dirac(1.0)]
            ~ Dirac(5.0), I --> R
        end
        prob_m1 = SellkeProblem(rn_m1, [:S1 => 1, :S2 => 1, :I => 1, :E1 => 0, :E2 => 0, :R => 0],
                                (0.0, 3.0), [:β1 => 0.0, :β2 => 1.0])
        sp_m1 = prob_m1.report.structural.adapted.species_names
        for alg in (SellkeHybrid(CalendarTimeInversion()), SellkeHybrid(CHVInversion()))
            sol = solve(prob_m1, alg; seed = 11)
            @test sol.retcode == ReturnCode.Success
            u_end = Dict(sp_m1 .=> sol.u[end])
            # S1 must remain 1 (E1 == 0) because β1 == 0.0!
            @test u_end[:S1] == 1
            @test u_end[:E1] == 0
            # S2 must have been infected (E2 == 1) at t = 1.0!
            @test u_end[:S2] == 0
            @test u_end[:E2] == 1
        end

        # R31-M2: CHVInversion with tiny threshold rq = 1e-10 must NOT drop the crossing!
        rn_m2 = @sellke_network begin
            β, S + I --> 2I, [threshold = Dirac(1e-10)]
            ~ Dirac(2.0), I --> R
        end
        prob_m2 = SellkeProblem(rn_m2, [:S => 1, :I => 1, :R => 0], (0.0, 1.0), [:β => 1.0])
        sol_chv = solve(prob_m2, SellkeHybrid(CHVInversion()); seed = 13)
        @test sol_chv.retcode == ReturnCode.Success
        @test sol_chv.u[end][1] == 0
        @test sol_chv.u[end][2] == 2
        # Verify crossing time is near 1e-10 (not missed until t = 1.0)
        idx_inf = findfirst(u -> u[1] == 0, sol_chv.u)
        @test idx_inf !== nothing
        @test isapprox(sol_chv.t[idx_inf], 1e-10; rtol = 1e-4, atol = 1e-13)
    end

    @testset "R31-M3: Concurrent Symbolics adapter & loglikelihood_jump_path calls are thread-safe" begin
        rn = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        u0 = [:S => 10, :I => 2, :R => 0]
        ps = [:β => 0.2, :γ => 0.5]
        prob = SellkeProblem(rn, u0, (0.0, 5.0), ps)
        ad = prob.report.structural.adapted
        sol = solve(prob, SellkeHybrid(); seed = 42, save_events = true)
        errs = Channel{Any}(16)
        tasks = [Threads.@spawn begin
            try
                for _ in 1:10
                    _ = Sellke.resolve_parameters(ad, ps)
                    _ = Sellke.resolve_u0(ad, u0)
                    ll = loglikelihood_jump_path(sol, ps)
                    @assert isfinite(ll)
                end
            catch e
                put!(errs, e)
            end
        end for _ in 1:4]
        foreach(wait, tasks)
        @test isempty(errs)
    end

    @testset "R31-M4: _safe_log_ad wide window & diagnostics.jl Weibull/LogNormal subnormal AD" begin
        # Subnormal x = 1e-320 in Weibull and LogNormal _logpdf_ad / _logccdf_ad
        for d in (Weibull(2.0, _R31Dual(1e-320, 1.0)), Weibull(_R31Dual(2.0, 1.0), 1e-320))
            lp = Sellke._logpdf_ad(d, 1e-320)
            lc = Sellke._logccdf_ad(d, 1e-320)
            @test isfinite(lp.val) && !isnan(lp.der)
            @test isfinite(lc.val) && !isnan(lc.der)
        end
        d_ln = LogNormal(0.0, _R31Dual(1e-320, 1.0))
        lp_ln = Sellke._logpdf_ad(d_ln, 1.0)
        @test isfinite(lp_ln.val) && !isnan(lp_ln.der)
        # Wide window in _safe_log_ad avoids overflow on 1e-200
        l_sub = Sellke._safe_log_ad(_R31Dual(1e-200, 1.0))
        @test isapprox(l_sub.val, log(1e-200); rtol = 1e-12)
        @test isapprox(l_sub.der, 1e200; rtol = 1e-12)
    end

    @testset "R31-M5: _log_affine_mean_ad symmetric scaling avoids subnormal partial overflow" begin
        # Subnormal ρ = 1e-320 with Dual perturbation and normal sig = b = 1.0:
        # log(ρ * 1.0 + 1.0) = log(1 + ρ), ∂/∂ρ = 1 / (1 + ρ) ≈ 1.0 (NOT Inf or NaN!)
        v = Sellke._log_affine_mean_ad(_R31Dual(1e-320, 1.0), _R31Dual(1.0, 0.0), _R31Dual(1.0, 0.0))
        @test isapprox(v.val, 0.0; atol = 1e-15)
        @test isapprox(v.der, 1.0; rtol = 1e-12)
        # Subnormal sig = 1e-320 with normal ρ = 1.0 and b = 1.0 -> ∂/∂sig = 1.0
        v2 = Sellke._log_affine_mean_ad(_R31Dual(1.0, 0.0), _R31Dual(1e-320, 1.0), _R31Dual(1.0, 0.0))
        @test isapprox(v2.val, 0.0; atol = 1e-15)
        @test isapprox(v2.der, 1.0; rtol = 1e-12)
    end

    @testset "R31-M6: rare_event_exceedance_posterior sets strict_zero on underflowed positive req" begin
        # N = 1e-20, dwell = Dirac(1e308) => req = N * Q_m / 1e308 ≈ 1e-328 underflows to 0.0 while Q_m > 0!
        # Since β = 0.0 has strictly zero hazard, it cannot trigger an infection (P(β > 0) = 0.5, NOT 1.0!).
        prior = DiscreteNonParametric([0.0, 1.0], [0.5, 0.5])
        res = rare_event_exceedance_posterior(1, 1, Dirac(1e308), 1, prior;
                                              N = 1e-20, n_samples = 8, seed = 17)
        @test isapprox(res.prob, 0.5; atol = 1e-12)
    end

    @testset "R31-M7: AgeDensity(f) uses cache_key = nothing across hybrid, individual, discrete solvers" begin
        rn = @sellke_network begin
            β, S + I --> 2I
            ~ Dirac(10.0), I --> R
        end
        lo_ref = Ref(0.0)
        hi_ref = Ref(0.5)
        ic = AgeDensity(a -> (lo_ref[] <= a <= hi_ref[]) ? 1.0 : 0.0; max_age = 10.0)
        prob = SellkeProblem(rn, [:S => 0, :I => 10, :R => 0], (0.0, 5.0), [:β => 0.0];
                             initial_condition = ic)
        for alg in (SellkeHybrid(), SellkeIndividual(), SellkeDiscrete(0.1))
            lo_ref[] = 0.0; hi_ref[] = 0.5
            s1 = solve(prob, alg; seed = 5)
            @test s1.retcode == ReturnCode.Success
            @test s1.u[end][2] == 10 # ages in [0, 0.5] => residual dwell in [9.5, 10.0] > 5.0
            lo_ref[] = 9.0; hi_ref[] = 9.9
            s2 = solve(prob, alg; seed = 6)
            @test s2.retcode == ReturnCode.Success
            @test s2.u[end][2] == 0  # ages in [9.0, 9.9] => residual dwell in [0.1, 1.0] < 5.0
        end
    end

    @testset "R31-L1: Carried autonomous exit after intervention never steps sol.t backward" begin
        rn = @sellke_network begin
            β, S + I --> 2I
            ~ Exponential(1.0 / γ), I --> R
        end
        iv = ScheduledIntervention(0.3, [:γ => 2.0]; carry_autonomous = true)
        prob = SellkeProblem(rn, [:S => 1, :I => 5, :R => 0], (0.0, 1.0), [:β => 0.0, :γ => 0.5];
                             interventions = [iv])
        sol = solve(prob, SellkeHybrid(); seed = 19)
        @test sol.retcode == ReturnCode.Success
        @test all(diff(sol.t) .>= 0.0)
    end

    @testset "R31-L3: _build_tilted_dwell / _log_dwell_lr return exact 0.0 on identical Weibull/LogNormal at x = Inf" begin
        for d in (Weibull(2.0, 3.0), LogNormal(0.5, 1.2))
            dt = Sellke._build_tilted_dwell(d, 1.0, 0.0).d_tilt
            @test dt == d
            @test Sellke._log_dwell_lr(d, dt, Inf) == 0.0
            @test Sellke._log_dwell_lr(d, d, Inf) == 0.0
            # Tiny non-zero tilt where tilted parameter rounds equal to original parameter
            dt_tiny = Sellke._build_tilted_dwell(d, 1.0, 1e-300).d_tilt
            @test Sellke._log_dwell_lr(d, dt_tiny, Inf) == 0.0
        end
    end

    @testset "R31-L4: build_discrete_sir_oracle catches Int64 est_states overflow" begin
        @test_throws ArgumentError build_discrete_sir_oracle(5_000_000_000, 1, 0.3, 0.1; max_states = 100)
    end

    @testset "R31-L5: waning_endemic_equilibrium handles ultra-slow waning ω < 1e-150" begin
        res = waning_endemic_equilibrium(2.0, Exponential(1.0), ExponentialWaning(1e-200))
        @test res.endemic == true
        @test isfinite(res.I_star) && res.I_star > 0.0
        @test isfinite(res.S_eff_star) && 0.0 < res.S_eff_star < 1.0
        @test isapprox(res.S_eff_star, 0.5; rtol = 1e-6)
        # Exact analytic root c * J(c) = 2 for ExponentialWaning(ω): c = 1.5578168428806154, I* = 0.5 * c * ω
        @test isapprox(res.I_star, 7.789084214403077e-201; rtol = 1e-8)
    end
end
