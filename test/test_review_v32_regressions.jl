using Test
using Sellke
using Distributions
using Catalyst
using SciMLBase
using SpecialFunctions
using Random

# Strict local minimal Dual matching ForwardDiff 1.5.0 semantics:
# - Does NOT define `Base.Float64(::_R32Dual)` (catches Float64(::Dual) leaks)
# - Does NOT define `Base.ldexp(::_R32Dual, ::Integer)` (catches ldexp(::Dual, ::Int) leaks like R32-H7)
# - `iszero(_R32Dual(0.0, 1.0)) == true` (catches iszero(Dual(0, 1)) weight-dropping bugs like R32-H6)
struct _R32Dual <: Real
    val::Float64
    der::Float64
end
_R32Dual(x::Real) = _R32Dual(Float64(x), 0.0)
_R32Dual(x::_R32Dual) = x
Base.float(x::_R32Dual) = x
Base.float(::Type{_R32Dual}) = _R32Dual
Base.promote_rule(::Type{_R32Dual}, ::Type{T}) where {T <: Real} = _R32Dual
Base.convert(::Type{_R32Dual}, x::_R32Dual) = x
Base.convert(::Type{_R32Dual}, x::Real) = _R32Dual(Float64(x), 0.0)
Base.zero(::Type{_R32Dual}) = _R32Dual(0.0, 0.0)
Base.one(::Type{_R32Dual}) = _R32Dual(1.0, 0.0)
Base.iszero(x::_R32Dual) = iszero(x.val)
Base.isfinite(x::_R32Dual) = isfinite(x.val)
Base.isinf(x::_R32Dual) = isinf(x.val)
Base.isnan(x::_R32Dual) = isnan(x.val)
Base.isinteger(x::_R32Dual) = isinteger(x.val)
Base.signbit(x::_R32Dual) = signbit(x.val)
Base.eps(::Type{_R32Dual}) = eps(Float64)
Base.eps(x::_R32Dual) = eps(x.val)
Base.:(==)(a::_R32Dual, b::_R32Dual) = a.val == b.val
Base.:(==)(a::_R32Dual, b::Real) = a.val == b
Base.:(==)(a::Real, b::_R32Dual) = a == b.val
Base.:(<)(a::_R32Dual, b::_R32Dual) = a.val < b.val
Base.:(<)(a::_R32Dual, b::Real) = a.val < b
Base.:(<)(a::Real, b::_R32Dual) = a < b.val
Base.:(<=)(a::_R32Dual, b::_R32Dual) = a.val <= b.val
Base.:(<=)(a::_R32Dual, b::Real) = a.val <= b
Base.:(<=)(a::Real, b::_R32Dual) = a <= b.val
Base.isless(a::_R32Dual, b::_R32Dual) = isless(a.val, b.val)
Base.abs(a::_R32Dual) = a.val < 0.0 ? _R32Dual(-a.val, -a.der) : _R32Dual(a.val, a.der)
Base.:(+)(a::_R32Dual, b::_R32Dual) = _R32Dual(a.val + b.val, a.der + b.der)
Base.:(-)(a::_R32Dual) = _R32Dual(-a.val, -a.der)
Base.:(-)(a::_R32Dual, b::_R32Dual) = _R32Dual(a.val - b.val, a.der - b.der)
Base.:(*)(a::_R32Dual, b::_R32Dual) = _R32Dual(a.val * b.val, a.val * b.der + a.der * b.val)
Base.:(/)(a::_R32Dual, b::Float64) = _R32Dual(a.val / b, a.der / b)
Base.:(/)(a::_R32Dual, b::_R32Dual) = _R32Dual(a.val / b.val, (a.der * b.val - a.val * b.der) / (b.val * b.val))
Base.inv(a::_R32Dual) = _R32Dual(inv(a.val), -a.der / (a.val * a.val))
Base.sqrt(a::_R32Dual) = _R32Dual(sqrt(a.val), a.der / (2.0 * sqrt(a.val)))
Base.exp(a::_R32Dual) = (e = exp(a.val); _R32Dual(e, e * a.der))
Base.expm1(a::_R32Dual) = _R32Dual(expm1(a.val), exp(a.val) * a.der)
Base.log(a::_R32Dual) = _R32Dual(log(a.val), a.der * inv(a.val))
Base.log1p(a::_R32Dual) = _R32Dual(log1p(a.val), a.der / (1.0 + a.val))
Base.flipsign(a::_R32Dual, b::Real) = signbit(b) ? -a : a
SpecialFunctions.loggamma(x::_R32Dual) = _R32Dual(SpecialFunctions.loggamma(x.val), SpecialFunctions.digamma(x.val) * x.der)
SpecialFunctions.digamma(x::_R32Dual) = _R32Dual(SpecialFunctions.digamma(x.val), SpecialFunctions.trigamma(x.val) * x.der)
SpecialFunctions.erfc(x::_R32Dual) = _R32Dual(SpecialFunctions.erfc(x.val), -(2.0 / sqrt(π)) * exp(-x.val * x.val) * x.der)
Sellke._primal_f64(x::_R32Dual) = x.val
Sellke._primal_val(x::_R32Dual) = x.val

@testset "Round 32 Regression Fixes" begin
    @testset "R32-H1: _CHVStop respects negative and zero t_limit" begin
        rn = @sellke_network begin
            β, S + I --> 2I
            ~ Dirac(10.0), I --> R
        end
        for tspan in ((-10.0, -5.0), (-5.0, 0.0))
            prob = SellkeProblem(rn, [:S => 5, :I => 1, :R => 0], tspan, [:β => 0.1])
            sol = solve(prob, SellkeHybrid(CHVInversion()); seed = 7)
            @test sol.retcode == ReturnCode.Success
            @test sol.t[1] == tspan[1]
            @test isapprox(sol.t[end], tspan[2]; atol = 1e-9)
            @test all(diff(sol.t) .>= 0.0)
        end
    end

    @testset "R32-H2: _dopri5_integrate! does not drop rem_Q == 0 jump-discontinuity crossings" begin
        rn = @sellke_network begin
            β, S + I --> 2I, [threshold = Dirac(0.0)]
        end
        cf = ContinuousFlow([0.0], (dxc, xc, u, t) -> (dxc[1] = 1.0);
                            hazard_multiplier = (xc, u, rx_idx, t) -> xc[1] > 1.0 ? 1.0 : 0.0)
        prob = SellkeProblem(rn, [:S => 4, :I => 1], (0.0, 2.0), [:β => 1.0]; continuous_flow = cf)
        for alg in (SellkeHybrid(CalendarTimeInversion()), SellkeHybrid(CHVInversion()))
            sol = solve(prob, alg; seed = 3)
            @test sol.retcode == ReturnCode.Success
            @test sol.u[end][1] == 0
            @test sol.u[end][2] == 5
        end
    end

    @testset "R32-H3: waning_endemic_equilibrium brackets cleanly when μ_τ >> T_R(β)" begin
        for (β, d, w) in ((1.0 + 4e-15, Dirac(2.0^64), ExponentialWaning(1.0)),
                          (1.0 + 5e-15, Dirac(exp(46.0)), ExponentialWaning(1.0)),
                          (0.1, Exponential(1e18), ExponentialWaning(1.0)),
                          (2.0, Exponential(1e18), ExponentialWaning(1.0)))
            res = waning_endemic_equilibrium(β, d, w)
            @test res.endemic == true
            @test isfinite(res.I_star) && 0.0 < res.I_star <= 1.0
            @test isfinite(res.lambda_star) && res.lambda_star > 0.0
        end
    end

    @testset "R32-H4: Underflow guards in survival_laplace & survival_laplace_deriv avoid 0*Inf = NaN" begin
        # Weibull u in (6.613, 8.0]
        v_w = survival_laplace(MultiHitThreshold(Weibull(1.0, _R32Dual(1e-315, 1.0))), 1e-312)
        @test v_w.val == 0.0 && v_w.der == 0.0
        # Exponential / Gamma / Weibull lpp in [-750, -745.14]
        v_e = survival_laplace_deriv(MultiHitThreshold(Exponential(_R32Dual(1e-315, 1.0))), 1473e-315)
        @test v_e.val == 0.0 && v_e.der == 0.0
        v_g = survival_laplace_deriv(MultiHitThreshold(Gamma(2.0, _R32Dual(1e-315, 1.0))), 1478e-315)
        @test v_g.val == 0.0 && v_g.der == 0.0
        v_wd = survival_laplace_deriv(MultiHitThreshold(Weibull(1.0, _R32Dual(1e-315, 1.0))), 1473e-315)
        @test v_wd.val == 0.0 && v_wd.der == 0.0
    end

    @testset "R32-H5: Subnormal x/H with constant scale & Exponential _logpdf_ad & Weibull overflow" begin
        # Gamma(2, 5e-309) at mode x = 5e-309 (exact derivative 0.0, not Inf - Inf = NaN)
        v_g = Sellke._logpdf_ad(Gamma(2.0, 5e-309), _R32Dual(5e-309, 1.0))
        @test isfinite(v_g.val) && abs(v_g.der) < 1e-10
        v_gd = survival_laplace_deriv(MultiHitThreshold(Gamma(2.0, 5e-309)), _R32Dual(5e-309, 1.0))
        @test isfinite(v_gd.val) && abs(v_gd.der) < 1e-10
        # Weibull(2, 5e-309) at mode
        v_w = Sellke._logpdf_ad(Weibull(2.0, 5e-309), _R32Dual(5e-309 / sqrt(2.0), 1.0))
        @test isfinite(v_w.val) && isfinite(v_w.der)
        # Exponential _logpdf_ad at normal small θ = 1e-200 and subnormal θ = 1e-315
        for θ in (1e-200, 1e-315)
            ve = Sellke._logpdf_ad(Exponential(_R32Dual(θ, 1.0)), θ)
            @test isfinite(ve.val) && ve.der == 0.0
        end
        # Gamma(1, 1) and Weibull(1, 1) at subnormal x = 1e-320
        v_g1 = Sellke._logpdf_ad(Gamma(1.0, 1.0), _R32Dual(1e-320, 1.0))
        @test isfinite(v_g1.val) && isapprox(v_g1.der, -1.0; rtol = 1e-12)
        v_w1 = Sellke._logccdf_ad(Weibull(1.0, 1.0), _R32Dual(1e-320, 1.0))
        @test isfinite(v_w1.val) && isapprox(v_w1.der, -1.0; rtol = 1e-12)
        # Weibull overflow with zero-derivative Dual parameter does not produce NaN
        v_ov = Sellke._logccdf_ad(Weibull(_R32Dual(100.0, 0.0), 1.0), 1e10)
        @test isinf(v_ov.val) && v_ov.val < 0.0 && v_ov.der == 0.0
    end

    @testset "R32-H6: iszero(Dual(0, 1)) preserves zero-primal Dual weights in MixtureModel & DegreePGF" begin
        p0 = _R32Dual(0.0, 1.0)
        p1 = _R32Dual(1.0, -1.0)
        dmix = Sellke._logccdf_ad(MixtureModel([Exponential(1.0), Exponential(2.0)], [p0, p1]), 1.0)
        @test isapprox(dmix.val, -0.5; rtol = 1e-12)
        @test isapprox(dmix.der, exp(-0.5) - 1.0; rtol = 1e-12)

        d_eh = effective_hazard(DegreePGF(DiscreteNonParametric([0, 2], [p1, p0])), 0.5)
        @test isapprox(d_eh.der, 2.0 * exp(-1.0); rtol = 1e-12)

        d_rv = remaining_susceptibility_var(DegreePGF(DiscreteNonParametric([0, 2], [p1, p0])), 0.5)
        @test isapprox(d_rv.der, 4.0 * exp(-1.0); rtol = 1e-12)

        d_ex = excess_degree_pgf(DegreePGF(DiscreteNonParametric([1, 2], [p1, p0])), 0.5)
        @test isapprox(d_ex.der, 2.0 * exp(-0.5) - 2.0; rtol = 1e-12)
    end

    @testset "R32-H7: weibull_mean_cv works with Duals without Base.ldexp" begin
        d_w = weibull_mean_cv(_R32Dual(5.0, 1.0), 1e-5)
        @test isfinite(Distributions.shape(d_w).val) && isfinite(Distributions.shape(d_w).der)
        @test isfinite(Distributions.scale(d_w).val) && isfinite(Distributions.scale(d_w).der)
        @test isapprox(Distributions.scale(d_w).der, Distributions.scale(d_w).val / 5.0; rtol = 1e-10)
    end

    @testset "R32-H8: hybrid_saltation_sensitivity exact zero cancellation & log_t_star underflow" begin
        r_zero = hybrid_saltation_sensitivity(1e100, 0.0, 1.0, 0.0, 1e200, 0.0, 2.0; y0 = -1e100, T = 10.0)
        @test r_zero.crossed == true
        @test r_zero.dt_star_dη == 0.0
        @test r_zero.dyT_dη == 0.0

        r_under = hybrid_saltation_sensitivity(0.0, -1e300, 1e100, 0.6, 1.0, 0.0, 1.0; y0 = 1000.0, T = 2.0)
        @test r_under.crossed == true
        @test isfinite(r_under.dyT_dη) && r_under.dyT_dη < 0.0
        @test isfinite(r_under.dyT_dβ) && r_under.dyT_dβ < 0.0

        r_k0 = hybrid_saltation_sensitivity(0.0, 1e300, 1e-100, 100.0, 1.0, 0.0, 1.0; y0 = 10.0, T = 2.0)
        @test r_k0.crossed == true
        @test isfinite(r_k0.dt_star_dβ) && r_k0.dt_star_dβ < 0.0
        @test isfinite(r_k0.dyT_dη) && r_k0.dyT_dη > 0.0
    end

    @testset "R32-H9, R32-H10 & R32-M4: observations.jl subnormal Duals and extreme NB draws" begin
        # R32-H9: subnormal ρ Dual with sig = 0.0
        v_h9 = observation_loglikelihood(PoissonReporting(_R32Dual(1e-320, 1.0); background = 1.0), [0.0], [1])
        @test isfinite(v_h9.val) && v_h9.der == 0.0
        # R32-H10: NegativeBinomialReporting at subnormal ϕ (r = 1 and r = 1e-4)
        v_h10a = observation_loglikelihood(NegativeBinomialReporting(1e-160, _R32Dual(1e-320, 1.0)), [1e-160], [0])
        @test isapprox(v_h10a.der, -log(2.0) + 0.5; rtol = 1e-12)
        r_act = (1e-161 * 1e-161) / 1e-318
        v_h10b = observation_loglikelihood(NegativeBinomialReporting(1e-161, _R32Dual(1e-318, 1.0)), [1e-161], [0])
        @test isapprox(v_h10b.der, -log1p(r_act) + r_act / (1.0 + r_act); rtol = 1e-6)
        # R32-M4: _draw_from_base extreme μ/ϕ underflow & overflow
        for (ρ, ϕ) in ((1e-320, 1e5), (1e300, 1e-20))
            cnts, exps = Sellke._draw_from_base(NegativeBinomialReporting(ρ, ϕ), [1.0], Random.MersenneTwister(1))
            @test length(cnts) == 1 && cnts[1] >= 0
            @test exps[1] == ρ
        end
    end

    @testset "R32-H11: _dist_mean_safe/_dist_var_safe on Dual wrappers & DiscreteNonParametric out-of-support AD" begin
        θd = _R32Dual(1.0, 1.0)
        for d in (truncated(Exponential(θd), 0.0, 5.0),
                  truncated(Dirac(θd), 0.0, 5.0),
                  Distributions.censored(Dirac(θd), 0.0, 5.0),
                  MixtureModel([Dirac(θd), Dirac(2.0)], [0.5, 0.5]),
                  truncated(LocationScale(1.0, 2.0, Dirac(θd)), 0.0, 5.0))
            @test isfinite(Sellke._dist_mean_safe(d))
            @test isfinite(Sellke._dist_var_safe(d))
        end
        d_dnp = DiscreteNonParametric([1.0, 2.0], [_R32Dual(0.2, 0.2), _R32Dual(0.8, -0.2)])
        lc_hi = Sellke._logccdf_ad(d_dnp, 2.0)
        @test isinf(lc_hi.val) && lc_hi.val < 0.0 && !isnan(lc_hi.der)
        lp_out = Sellke._logpdf_ad(d_dnp, 0.5)
        @test isinf(lp_out.val) && lp_out.val < 0.0 && !isnan(lp_out.der)
        lg_hi = Sellke._logsurv_ge_ad(d_dnp, 3.0)
        @test isinf(lg_hi.val) && lg_hi.val < 0.0 && !isnan(lg_hi.der)
    end

    @testset "R32-H12, R32-H13 & R32-M1: MultiHitThreshold subnormal effective_hazard, LogNormal, & rsv" begin
        # R32-H12: effective_hazard Gamma/Weibull subnormal θ
        for D in (Gamma, Weibull), α in (0.5, 1.0, 2.0)
            v_θ = effective_hazard(MultiHitThreshold(D(α, _R32Dual(1e-320, 1.0))), 1e-320)
            v_H = effective_hazard(MultiHitThreshold(D(α, 1e-320)), _R32Dual(1e-320, 1.0))
            @test !isnan(v_θ.val) && !isnan(v_θ.der)
            @test !isnan(v_H.val) && !isnan(v_H.der)
        end
        # R32-H13: LogNormal subnormal H and subnormal σ
        for fn in (survival_laplace, effective_hazard, remaining_susceptibility_var)
            v_subH = fn(MultiHitThreshold(LogNormal(0.0, 1.0)), _R32Dual(1e-320, 1.0))
            @test !isnan(v_subH.val) && !isnan(v_subH.der)
            v_subσ1 = fn(MultiHitThreshold(LogNormal(0.0, _R32Dual(1e-310, 1.0))), 1.0)
            @test !isnan(v_subσ1.val) && !isnan(v_subσ1.der)
            v_subσ2 = fn(MultiHitThreshold(LogNormal(0.0, _R32Dual(1e-310, 1.0))), 2.0)
            @test !isnan(v_subσ2.val) && !isnan(v_subσ2.der)
        end
        # Exact analytic LogNormal remaining_susceptibility_var check at (0, 1, 1)
        h1_ln = sqrt(2.0 / π)
        @test isapprox(remaining_susceptibility_var(MultiHitThreshold(LogNormal(0.0, 1.0)), 1.0),
                       h1_ln * (1.0 - h1_ln); rtol = 1e-12)
        # R32-M1: Weibull α < 2 subnormal θ finite derivative & α = 1 subnormal H zero ∂/∂H
        v_m1a = remaining_susceptibility_var(MultiHitThreshold(Weibull(0.5, _R32Dual(1e-315, 1.0))), 1e200)
        @test isapprox(v_m1a.der, -0.5 * 0.25 * (1e-315)^(-0.5) * (1e200)^(-1.5) / 1e-315; rtol = 1e-10)
        v_m1b = remaining_susceptibility_var(MultiHitThreshold(Weibull(1.0, 1e200)), _R32Dual(1e-320, 1.0))
        @test v_m1b.val == 0.0 && v_m1b.der == 0.0
        v_m1c = remaining_susceptibility_var(MultiHitThreshold(Gamma(1.0, 1e200)), _R32Dual(1e-320, 1.0))
        @test v_m1c.val == 0.0 && v_m1c.der == 0.0
    end

    @testset "R32-M2: classify.jl Truncated(LocationScale) preserves exact boundary atoms" begin
        # 0.1 + 0.3 * 1.0 === 0.4 in Float64, while (0.4 - 0.1) / 0.3 > 1.0!
        # Competing I1 --> I2 with Truncated(LocationScale(0.1, 0.3, DiscreteNonParametric([0, 1], [0.5, 0.5])), 0.4, 0.5)
        # ALWAYS beats I1 --> R (~ Dirac(1.0)) -> non-absorbing cycle -> :trajectory!
        rn = @sellke_network begin
            β, S + I1 --> 2I1
            ~ Dirac(1.0), I1 --> R
            ~ truncated(LocationScale(0.1, 0.3, DiscreteNonParametric([0, 1], [0.5, 0.5])), 0.4, 0.5), I1 --> I2
            ~ Dirac(1.0), I2 --> I1
        end
        prob = SellkeProblem(rn, [:S => 2, :I1 => 1, :I2 => 0, :R => 0], (0.0, 5.0), [:β => 0.1])
        @test prob.report.level === :trajectory
    end

    @testset "R32-M3: LogNormal _logcdf_inclusive_ad & _logccdf_ad avoid NaN for z > 1e153" begin
        v_cc = Sellke._logccdf_ad(LogNormal(_R32Dual(0.0, 1.0), 1e-200), 2.0)
        @test isinf(v_cc.val) && v_cc.val < 0.0 && isinf(v_cc.der) && v_cc.der > 0.0
        v_cd = Sellke._logcdf_inclusive_ad(LogNormal(_R32Dual(0.0, 1.0), 1e-200), 0.5)
        @test isinf(v_cd.val) && v_cd.val < 0.0 && isinf(v_cd.der) && v_cd.der < 0.0
    end

    @testset "R32-M5: _log_dwell_lr LogNormal extreme σ & μ avoids NaN" begin
        @test isapprox(Sellke._log_dwell_lr(LogNormal(0.0, 1e200), LogNormal(1e200, 1e200), 1.0), 0.5; rtol = 1e-12)
        @test isapprox(Sellke._log_dwell_lr(LogNormal(0.0, 1e-200), LogNormal(1e-200, 1e-200), 1.0), 0.5; rtol = 1e-12)
        @test isapprox(Sellke._log_dwell_lr(LogNormal(1e308, 1e308), LogNormal(1.5e308, 1e308), 1.0), 0.625; rtol = 1e-12)
    end

    @testset "R32-M6 & R32-L1: _safe_div_ad q == 0 with Inf partial & nested Duals" begin
        r = Sellke._safe_div_ad(_R32Dual(0.0, 0.0), _R32Dual(1e-200, Inf))
        @test r.val == 0.0 && r.der == 0.0
    end

    @testset "R32-M7: compare_couplings handles :rtc models with :independent and :split" begin
        rn_rtc = @reaction_network begin
            k, 2X --> Y
        end
        p1 = SellkeProblem(rn_rtc, [:X => 6, :Y => 0], (0.0, 2.0), [:k => 0.2])
        p2 = SellkeProblem(rn_rtc, [:X => 6, :Y => 0], (0.0, 2.0), [:k => 0.4])
        @test p1.report.level === :rtc
        res = compare_couplings(p1, p2, u -> u[2]; couplings = [:independent, :split], n_replicates = 8, seed = 5)
        @test [r.coupling for r in res] == [:independent, :split]
        @test all(r -> isfinite(r.diff_mean) && isfinite(r.diff_se), res)
        @test_throws ArgumentError compare_couplings(p1, p2, u -> u[2]; couplings = [:order_stat], n_replicates = 4, seed = 5)
        @test_throws ArgumentError compare_couplings(p1, p2, u -> u[2]; couplings = [:individual], n_replicates = 4, seed = 5)
    end

    @testset "R32-M8: Concurrent remake, sol[sym], stratify, and discrete interventions are thread-safe" begin
        rn = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 10, :I => 2, :R => 0], (0.0, 5.0), [:β => 0.2, :γ => 0.5])
        sol = solve(prob, SellkeHybrid(); seed = 11)
        S_sym = prob.report.structural.adapted.species[1]
        errs = Channel{Any}(16)
        tasks = [Threads.@spawn begin
            try
                for _ in 1:6
                    p2 = remake(prob; u0 = [:S => 8], p = [:β => 0.3])
                    @assert p2.u0[1] == 8
                    @assert length(sol[S_sym]) == length(sol.t)
                    rn_s = stratify(rn, :age => [:young, :old])
                    @assert length(Catalyst.species(rn_s)) == 6
                end
            catch e
                put!(errs, e)
            end
        end for _ in 1:4]
        foreach(wait, tasks)
        @test isempty(errs)
    end
end
