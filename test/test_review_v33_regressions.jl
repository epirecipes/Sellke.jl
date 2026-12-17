using Test
using Sellke
using Catalyst
using Distributions
using SpecialFunctions
using SciMLBase
using Random

# Strict ForwardDiff-like Dual number omitting Base.Float64 & Base.ldexp,
# with ForwardDiff-matching iszero(_R33Dual(0.0, 1.0)) === true and
# log(Dual(subnormal, 0.0)) === Dual(log(v), 0.0 * inv(v)) = NaN.
struct _R33Dual <: Real
    val::Float64
    der::Float64
end
_R33Dual(x::Real) = _R33Dual(Float64(x), 0.0)
_R33Dual(x::_R33Dual) = x
Base.promote_rule(::Type{_R33Dual}, ::Type{<:Real}) = _R33Dual
Base.convert(::Type{_R33Dual}, x::Real) = _R33Dual(Float64(x), 0.0)
Base.convert(::Type{_R33Dual}, x::_R33Dual) = x
Base.float(x::_R33Dual) = x
Base.zero(::Type{_R33Dual}) = _R33Dual(0.0, 0.0)
Base.one(::Type{_R33Dual}) = _R33Dual(1.0, 0.0)
Base.iszero(x::_R33Dual) = x.val == 0.0
Base.isfinite(x::_R33Dual) = isfinite(x.val)
Base.isnan(x::_R33Dual) = isnan(x.val)
Base.isinf(x::_R33Dual) = isinf(x.val)
Base.isinteger(x::_R33Dual) = isinteger(x.val)
Base.:(==)(x::_R33Dual, y::_R33Dual) = x.val == y.val
Base.:(==)(x::_R33Dual, y::Real) = x.val == y
Base.:(==)(x::Real, y::_R33Dual) = x == y.val
Base.:(<)(x::_R33Dual, y::_R33Dual) = x.val < y.val
Base.:(<)(x::_R33Dual, y::Real) = x.val < y
Base.:(<)(x::Real, y::_R33Dual) = x < y.val
Base.:(<=)(x::_R33Dual, y::_R33Dual) = x.val <= y.val
Base.:(<=)(x::_R33Dual, y::Real) = x.val <= y
Base.:(<=)(x::Real, y::_R33Dual) = x <= y.val
Base.:(+)(x::_R33Dual) = x
Base.:(-)(x::_R33Dual) = _R33Dual(-x.val, -x.der)
Base.:(+)(x::_R33Dual, y::_R33Dual) = _R33Dual(x.val + y.val, x.der + y.der)
Base.:(-)(x::_R33Dual, y::_R33Dual) = _R33Dual(x.val - y.val, x.der - y.der)
Base.:(*)(x::_R33Dual, y::_R33Dual) = _R33Dual(x.val * y.val, x.der * y.val + x.val * y.der)
Base.:(/)(x::_R33Dual, y::_R33Dual) = _R33Dual(x.val / y.val, (x.der * y.val - x.val * y.der) / (y.val * y.val))
Base.inv(x::_R33Dual) = _R33Dual(inv(x.val), -x.der / (x.val * x.val))
Base.abs(x::_R33Dual) = x.val < 0.0 ? -x : x
Base.sqrt(x::_R33Dual) = (s = sqrt(x.val); _R33Dual(s, x.der / (2.0 * s)))
Base.exp(x::_R33Dual) = (e = exp(x.val); _R33Dual(e, e * x.der))
Base.expm1(x::_R33Dual) = (e = exp(x.val); _R33Dual(expm1(x.val), e * x.der))
Base.log(x::_R33Dual) = _R33Dual(log(x.val), x.der * inv(x.val))
Base.log1p(x::_R33Dual) = _R33Dual(log1p(x.val), x.der / (1.0 + x.val))
Base.:(^)(x::_R33Dual, y::_R33Dual) = (v = x.val^y.val; _R33Dual(v, v * (y.der * log(x.val) + y.val * x.der / x.val)))
Base.:(^)(x::_R33Dual, n::Integer) = _R33Dual(x.val^n, n * x.val^(n - 1) * x.der)
SpecialFunctions.loggamma(x::_R33Dual) = _R33Dual(SpecialFunctions.loggamma(x.val), SpecialFunctions.digamma(x.val) * x.der)
SpecialFunctions.digamma(x::_R33Dual) = _R33Dual(SpecialFunctions.digamma(x.val), SpecialFunctions.trigamma(x.val) * x.der)
SpecialFunctions.erfc(x::_R33Dual) = _R33Dual(SpecialFunctions.erfc(x.val), -(2.0 / sqrt(π)) * exp(-x.val * x.val) * x.der)
SpecialFunctions.logerfc(x::_R33Dual) = (v = SpecialFunctions.logerfc(x.val); _R33Dual(v, -(2.0 / sqrt(π)) * exp(-x.val * x.val - v) * x.der))

# 2nd-order nested Dual mimicking ForwardDiff.Dual{T2, Dual{T1, Float64}}
struct _R33Dual2 <: Real
    val::_R33Dual
    der::_R33Dual
end
_R33Dual2(x::Real) = _R33Dual2(_R33Dual(x), _R33Dual(0.0, 0.0))
_R33Dual2(x::_R33Dual2) = x
Base.promote_rule(::Type{_R33Dual2}, ::Type{<:Real}) = _R33Dual2
Base.convert(::Type{_R33Dual2}, x::Real) = _R33Dual2(_R33Dual(x), _R33Dual(0.0, 0.0))
Base.convert(::Type{_R33Dual2}, x::_R33Dual2) = x
Base.float(x::_R33Dual2) = x
Base.zero(::Type{_R33Dual2}) = _R33Dual2(_R33Dual(0.0, 0.0), _R33Dual(0.0, 0.0))
Base.one(::Type{_R33Dual2}) = _R33Dual2(_R33Dual(1.0, 0.0), _R33Dual(0.0, 0.0))
Base.:(+)(x::_R33Dual2, y::_R33Dual2) = _R33Dual2(x.val + y.val, x.der + y.der)
Base.:(-)(x::_R33Dual2, y::_R33Dual2) = _R33Dual2(x.val - y.val, x.der - y.der)
Base.:(*)(x::_R33Dual2, y::_R33Dual2) = _R33Dual2(x.val * y.val, x.der * y.val + x.val * y.der)
Base.:(/)(x::_R33Dual2, y::_R33Dual2) = _R33Dual2(x.val / y.val, (x.der * y.val - x.val * y.der) / (y.val * y.val))

@testset "Round 33 Regression Fixes" begin
    @testset "R33-H1 & R33-M1: LogNormal remaining_susceptibility_var sign, factorization, O(1) term & subnormal H" begin
        v1 = remaining_susceptibility_var(MultiHitThreshold(LogNormal(-354.0, 1.0)), exp(-354.0))
        @test isfinite(v1) && v1 > 4.0e306
        v2 = remaining_susceptibility_var(MultiHitThreshold(LogNormal(-400.0, 1.0)), exp(-400.0))
        @test isinf(v2) && v2 > 0.0
        v3 = remaining_susceptibility_var(MultiHitThreshold(LogNormal(-400.0, 1.0)), exp(-390.0))
        @test isinf(v3) && v3 > 0.0
        v4 = remaining_susceptibility_var(MultiHitThreshold(LogNormal(-675.3, 1.0)), 1e-310)
        @test isfinite(v4) && v4 < -1.0e298
        v5 = remaining_susceptibility_var(MultiHitThreshold(LogNormal(0.0, 1e-10)), exp(1.0))
        @test isapprox(v5, 2.0 / exp(2.0); rtol = 1e-10)
        v6 = remaining_susceptibility_var(MultiHitThreshold(LogNormal(0.0, 1e-200)), exp(1.0))
        @test isapprox(v6, 2.0 / exp(2.0); rtol = 1e-10)
        # Subnormal H in zp_ln > 1e9 branch
        eh = effective_hazard(MultiHitThreshold(LogNormal(-1e115, 1e100)), _R33Dual(1e-320, 1.0))
        @test !isnan(eh.der) && isinf(eh.der) && eh.der < 0.0
        rsv = remaining_susceptibility_var(MultiHitThreshold(LogNormal(-1e300, 1e290)), _R33Dual(1e-320, 1.0))
        @test !isnan(rsv.der) && isinf(rsv.der) && rsv.der < 0.0
    end

    @testset "R33-H2: Subnormal H exact O(1) derivatives in survival_laplace_deriv & effective_hazard" begin
        r1 = effective_hazard(MultiHitThreshold(Gamma(2.0, 1.0)), _R33Dual(1e-309, 1.0))
        @test isapprox(r1.der, 1.0; rtol = 1e-12)
        r2 = effective_hazard(MultiHitThreshold(Weibull(2.0, 1.0)), _R33Dual(1e-309, 1.0))
        @test isapprox(r2.der, 2.0; rtol = 1e-12)
        r3 = survival_laplace_deriv(MultiHitThreshold(Gamma(2.0, 1.0)), _R33Dual(1e-309, 1.0))
        @test isapprox(r3.der, -1.0; rtol = 1e-12)
        r4 = survival_laplace_deriv(MultiHitThreshold(Weibull(2.0, 1.0)), _R33Dual(1e-309, 1.0))
        @test isapprox(r4.der, -2.0; rtol = 1e-12)
        r5 = effective_hazard(MultiHitThreshold(Gamma(2.0001, 1.0)), _R33Dual(1e-309, 1.0))
        @test isfinite(r5.der) && isapprox(r5.der, 1.0001 * (1e-309)^0.0001 / SpecialFunctions.gamma(2.0001); rtol = 1e-10)
    end

    @testset "R33-H3: Combined linear Dual scaling eliminates (-Inf)+(+Inf)=NaN on joint (x, θ)" begin
        t = _R33Dual(1e-309, 1.0)
        lp_e = Sellke._logpdf_ad(Exponential(t), _R33Dual(2.0 * 1e-309, 2.0))
        @test isinf(lp_e.der) && lp_e.der < 0.0
        sd_e = survival_laplace_deriv(MultiHitThreshold(Exponential(t)), _R33Dual(2.0 * 1e-309, 2.0))
        @test isfinite(sd_e.val) && isinf(sd_e.der) && sd_e.der > 0.0
        lp_g = Sellke._logpdf_ad(Gamma(2.0, t), _R33Dual(3.0 * 1e-309, 3.0))
        @test isinf(lp_g.der) && lp_g.der < 0.0
        lc_w = Sellke._logccdf_ad(Weibull(2.0, t), _R33Dual(3.0 * 1e-309, 3.0))
        @test lc_w.der == 0.0
    end

    @testset "R33-H4 & R33-M4: NegativeBinomialReporting subnormal ϕ AD & huge-λ Poisson draws" begin
        ϕ_d = _R33Dual(1e-320, 1.0)
        for y in (0, 1, 5, 2000)
            ll = Sellke._loglik_from_base(NegativeBinomialReporting(1.0, ϕ_d), [1.0], [y])
            @test !isnan(ll.val) && !isnan(ll.der)
        end
        ll_r = Sellke._loglik_from_base(NegativeBinomialReporting(_R33Dual(1.0, 1.0), 1e-320), [1.0], [1])
        @test !isnan(ll_r.val) && !isnan(ll_r.der)
        ll_lm = Sellke._loglik_from_base(NegativeBinomialReporting(1e-300, ϕ_d), [1e-10], [1])
        @test !isnan(ll_lm.val) && !isnan(ll_lm.der)
        # Huge finite λ_g >= typemax(Int) saturates instead of throwing InexactError/DomainError
        c1, _ = Sellke._draw_from_base(NegativeBinomialReporting(1.0, 1.0), [1e308], MersenneTwister(1))
        @test c1[1] == typemax(Int)
        c2, _ = Sellke._draw_from_base(NegativeBinomialReporting(1.0, 1e-220; background = 1e100), [0.0], MersenneTwister(2))
        @test c2[1] >= 0
        c3, _ = Sellke._draw_from_base(PoissonReporting(1.0; background = 1e30), [0.0], MersenneTwister(3))
        @test c3[1] == typemax(Int)
    end

    @testset "R33-H5: _safe_div_ad nested Dual on subnormal b avoids 0/0 = NaN" begin
        b = _R33Dual2(_R33Dual(1e-320, 100.0), _R33Dual(100.0, 0.0))
        a = _R33Dual2(_R33Dual(2e-320, 200.0), _R33Dual(200.0, 0.0))
        q = Sellke._safe_div_ad(a, b)
        @test q.val.val == 2.0 && q.val.der == 0.0 && q.der.val == 0.0 && q.der.der == 0.0
    end

    @testset "R33-H6: LogNormal _logcdf_inclusive_ad, _logccdf_ad, _logpdf_ad & survival_laplace_deriv AD" begin
        x_sub = _R33Dual(1e-320, 1.0)
        c1 = Sellke._logcdf_inclusive_ad(LogNormal(0.0, 1.0), x_sub)
        @test !isnan(c1.der) && isinf(c1.der) && c1.der > 0.0
        c2 = Sellke._logccdf_ad(LogNormal(0.0, 1.0), x_sub)
        @test c2.val == 0.0 && c2.der == 0.0
        c3 = Sellke._logpdf_ad(LogNormal(0.0, 1.0), x_sub)
        @test !isnan(c3.der) && isinf(c3.der) && c3.der > 0.0
        c4 = Sellke._logpdf_ad(LogNormal(0.0, _R33Dual(1e-200, 1.0)), 1e-200)
        @test !isnan(c4.der)
        c5 = Sellke._logcdf_inclusive_ad(LogNormal(0.0, _R33Dual(1e-200, 1.0)), 10.0)
        @test c5.val == 0.0 && c5.der == 0.0
        c6 = Sellke._logccdf_ad(LogNormal(0.0, _R33Dual(1e-200, 1.0)), 0.1)
        @test c6.val == 0.0 && c6.der == 0.0
        sd_ln = survival_laplace_deriv(MultiHitThreshold(LogNormal(-700.0, 1.0)), x_sub)
        @test isfinite(sd_ln.val) && !isnan(sd_ln.der) && isinf(sd_ln.der) && sd_ln.der < 0.0
    end

    @testset "R33-H7 & R33-H8: Weibull _logccdf_ad tiny k & *_mean_sd normal 1e-200 AD" begin
        w1 = Sellke._logccdf_ad(Weibull(1e-320, 1e-320), _R33Dual(1e-320, 1.0))
        @test isapprox(w1.der, -1.0; rtol = 1e-12)
        w2 = Sellke._logccdf_ad(Weibull(1e-320, _R33Dual(1e-320, 1.0)), 1e-320)
        @test isapprox(w2.der, 1.0; rtol = 1e-12)
        g_sd = gamma_mean_sd(_R33Dual(1e-200, 1.0), 1e-200)
        @test isapprox(g_sd.θ.der, -1.0; rtol = 1e-12)
        w_sd = weibull_mean_sd(_R33Dual(1e-200, 1.0), 1e-200)
        @test isfinite(w_sd.θ.der)
        ln_sd1 = lognormal_mean_sd(_R33Dual(1e-200, 1.0), 1e-200)
        @test isfinite(ln_sd1.σ.der)
        ln_sd2 = lognormal_mean_sd(_R33Dual(1e-320, 1.0), 1e200)
        @test !isnan(ln_sd2.σ.der)
    end

    @testset "R33-H9, R33-H10 & R33-H12: Gamma/Exp/Weibull AD extreme tails, _gamma_logq_ad & _log1mexp_ad" begin
        # R33-H9: Gamma rsv zp=0 and k=2,3 subnormal
        r_g0 = remaining_susceptibility_var(MultiHitThreshold(Gamma(1.5, 1e200)), _R33Dual(1e-320, 1.0))
        @test isfinite(r_g0.val) && isfinite(r_g0.der)
        r_g2 = remaining_susceptibility_var(MultiHitThreshold(Gamma(2.0, _R33Dual(1e-320, 1.0))), 1e-320)
        @test !isnan(r_g2.der)
        r_g2h = remaining_susceptibility_var(MultiHitThreshold(Gamma(2.0, 0.5e-320)), _R33Dual(1e-320, 1.0))
        @test !isnan(r_g2h.der)
        # R33-H10: _gamma_logq_ad huge z=1e200, survival_laplace Exp/Gamma/Weibull, _log1mexp_ad subnormal
        lq_big = Sellke._gamma_logq_ad(_R33Dual(0.5, 0.0), _R33Dual(1e200, 1.0))
        @test isfinite(lq_big.val) && !isnan(lq_big.der)
        se = survival_laplace(MultiHitThreshold(Exponential(_R33Dual(1e-200, 1.0))), 1.0)
        @test se.val == 0.0 && se.der == 0.0
        sw = survival_laplace(MultiHitThreshold(Weibull(2.0, 1.0)), _R33Dual(1e-320, 1.0))
        @test sw.val == 1.0 && !isnan(sw.der)
        sg1 = Sellke._logccdf_ad(Gamma(0.5, 1e300), _R33Dual(1e-320, 1.0))
        @test isapprox(sg1.der, -1.0 / (sqrt(1e-320 * 1e300) * sqrt(π)); rtol = 1e-10)
        sg2 = Sellke._logccdf_ad(Gamma(176.0, 1e-320), _R33Dual(1e-320, 1.0))
        @test isapprox(sg2.der, -exp(-1.0 - SpecialFunctions.loggamma(176.0) - log(1e-320)); rtol = 1e-10)
        cdf_g = Sellke._logcdf_inclusive_ad(Gamma(0.5, _R33Dual(1e300, 1.0)), 1e-320)
        @test !isnan(cdf_g.der)
        cdf_w = Sellke._logcdf_inclusive_ad(Weibull(0.5, _R33Dual(1e300, 1.0)), 1e-320)
        @test !isnan(cdf_w.der)
        # R33-H12: effective_hazard Gamma fast paths with zero-partial Dual
        eh_g3 = effective_hazard(MultiHitThreshold(Gamma(3.0, _R33Dual(1e-310, 0.0))), 1e-200)
        @test isinf(eh_g3.val) && eh_g3.der == 0.0
        eh_g0 = effective_hazard(MultiHitThreshold(Gamma(0.5, 1.0)), _R33Dual(1e-320, 1.0))
        @test !isnan(eh_g0.der)
    end

    @testset "R33-M2, R33-M3 & R33-M5: saltation underflow, LogNormal LLR midpoint & DNP _logcdf_strict_ad" begin
        res_s1 = hybrid_saltation_sensitivity(1e-170, -1e300, 1.0, 0.0, 1.0, 0.0, 1e-170; y0 = 0.0, T = 2.0)
        @test isapprox(res_s1.dyT_dη, -5.0e-211; rtol = 1e-10)
        res_s2 = hybrid_saltation_sensitivity(nextfloat(0.0), 0.0, 1.0, 0.0, 1.0, 0.0, 1e100; y0 = 0.0, T = 1e101)
        @test isapprox(res_s2.dt_star_dη, -0.5 * (nextfloat(0.0) * 1e200); rtol = 1e-10)
        @test Sellke._log_dwell_lr(LogNormal(-1.0, 1e-320), LogNormal(1.0, 1e-320), 1.0) == 0.0
        p = _R33Dual(1e-18, 1.0)
        d_dnp = DiscreteNonParametric([1.0, 2.0], [p, 1.0 - p])
        ls = Sellke._logcdf_strict_ad(d_dnp, 2.0)
        @test isapprox(ls.val, log(1e-18); rtol = 1e-12) && isapprox(ls.der, 1e18; rtol = 1e-12)
    end

    @testset "R33-H11, R33-M7, R33-M8 & R33-M9: discrete network scale_dt, shedding, MultiLayer overflow & dwell/entry" begin
        # R33-H11: scale_dt = step_dt * κ_scale must not overflow
        rn_2b = @reaction_network begin
            β1, S + I --> 2I
            β2, S + I --> 2I
            γ, I --> R
        end
        net2 = NetworkContact(2, [[(2, 1e-312)], [(1, 1e-312)]])
        p_2b = SellkeProblem(rn_2b, [:S => 1, :I => 1, :R => 0], (0.0, 2.0), [:β1 => 1e308, :β2 => 1e308, :γ => 1.0])
        n_inf = count(seed -> solve(p_2b, SellkeDiscrete(; dt = 2.0, contact = net2); seed = seed).u[end][1] == 0, 1:20)
        @test n_inf < 20 # True step prob ~ 4e-4, NOT 1.0!

        # R33-M7: environmental shedding huge λ_shed does not crash
        rn_env = @reaction_network begin
            β, S + W --> I + W
            ρ, I --> I + W
            γ, I --> R
            c, W --> ∅
        end
        p_env = SellkeProblem(rn_env, [:S => 5, :I => 1, :R => 0, :W => 0], (0.0, Inf),
                              [:β => 1e-22, :ρ => 1e20, :γ => 1.0, :c => 1.0];
                              allow_shed_species = true)
        fs = final_size(p_env; seed = 1)
        @test fs.total_infected >= 0

        # R33-M8: overlapping MultiLayer large β_l scales cleanly instead of crashing NetworkContact
        ml = MultiLayer(2, [(groups = [[1, 2]], β = 1e308, freq_dep = false),
                            (groups = [[1, 2]], β = 1e308, freq_dep = false)])
        rn_sir = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        p_ml = SellkeProblem(rn_sir, [:S => 1, :I => 1, :R => 0], (0.0, 1.0), [:β => 1e-310, :γ => 1.0])
        sol_ml = solve(p_ml, SellkeNetwork(ml); seed = 1)
        @test sol_ml.retcode === SciMLBase.ReturnCode.Success

        # R33-M9 part 1: tiny γ with dt=0.01 carried across ScheduledIntervention recovers cleanly
        rn_rec = @reaction_network begin
            γ, I --> R
        end
        iv_rec = [ScheduledIntervention(0.05, [:γ => 1.0]; carry_autonomous = true)]
        p_rec = SellkeProblem(rn_rec, [:I => 1, :R => 0], (0.0, 10.0), [:γ => 1e-307])
        n_rec = count(seed -> solve(p_rec, SellkeDiscrete(; dt = 0.01, interventions = iv_rec); seed = seed).u[end][2] == 1, 1:10)
        @test n_rec >= 8

        # R33-M9 part 2: huge entry arrival rate hits MaxIters cleanly instead of InexactError/DomainError
        rn_birth = @reaction_network begin
            μ, ∅ --> S
        end
        p_b1 = SellkeProblem(rn_birth, [:S => 0], (0.0, 1.0), [:μ => 1e20])
        s_b1 = solve(p_b1, SellkeDiscrete(; dt = 1.0); seed = 1, maxevents = 10)
        @test s_b1.retcode === SciMLBase.ReturnCode.MaxIters
        p_b2 = SellkeProblem(rn_birth, [:S => 0], (0.0, 1e10), [:μ => 1e300])
        s_b2 = solve(p_b2, SellkeDiscrete(; dt = 1e10); seed = 1, maxevents = 10)
        @test s_b2.retcode === SciMLBase.ReturnCode.MaxIters
    end

    @testset "R33-M6 & R33-L1: thread-safe observable getindex/explain & subnormal threshold lowering" begin
        rn_obs = @sellke_network begin
            @observables begin
                N_tot ~ S + I + R
            end
            β, S + I --> 2I
            γ, I --> R
        end
        p_obs = SellkeProblem(rn_obs, [:S => 10, :I => 2, :R => 0], (0.0, 2.0), [:β => 0.2, :γ => 0.5])
        sol_obs = solve(p_obs, SellkeHybrid(); seed = 3)
        obs_sym = Sellke.ModelingToolkitBase.observed(p_obs.report.structural.adapted.system)[1].lhs
        errs = Channel{Any}(8)
        tasks = [Threads.@spawn begin
            try
                for _ in 1:6
                    v = sol_obs[obs_sym]
                    @assert length(v) == length(sol_obs.t)
                    io = IOBuffer()
                    explain(p_obs; io = io)
                    @assert occursin("N_tot", String(take!(io)))
                end
            catch e
                put!(errs, e)
            end
        end for _ in 1:4]
        foreach(wait, tasks)
        @test isempty(errs)

        rn_sub = @sellke_network begin
            (β, ~ Dirac(1e-310)), S + I --> 2I
            γ, I --> R
        end
        p_sub = SellkeProblem(rn_sub, [:S => 5, :I => 1, :R => 0], (0.0, 2.0), [:β => 0.2, :γ => 0.5])
        @test_throws ArgumentError ODEProblem(p_sub; approximate = :markov_surrogate)
    end
end
