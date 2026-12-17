using Test
using Sellke
using Distributions
using Catalyst
using Graphs
using JumpProcesses
using SciMLBase
using SpecialFunctions
using ModelingToolkitBase
using Random

# Local minimal Dual matching ForwardDiff 1.5.0 semantics (field :der inspected by _dual_abs_le / _dual_has_inf)
struct _R29Dual <: Real
    v::Float64
    der::Float64
end
_R29Dual(x::Real) = _R29Dual(Float64(x), 0.0)
_R29Dual(x::_R29Dual) = x
Base.float(x::_R29Dual) = x
Base.Float64(x::_R29Dual) = x.v
Base.promote_rule(::Type{_R29Dual}, ::Type{T}) where {T <: Real} = _R29Dual
Base.convert(::Type{_R29Dual}, x::_R29Dual) = x
Base.convert(::Type{_R29Dual}, x::Real) = _R29Dual(Float64(x), 0.0)
Base.zero(::Type{_R29Dual}) = _R29Dual(0.0, 0.0)
Base.one(::Type{_R29Dual}) = _R29Dual(1.0, 0.0)
Base.iszero(x::_R29Dual) = iszero(x.v) && iszero(x.der)
Base.isfinite(x::_R29Dual) = isfinite(x.v)
Base.isinf(x::_R29Dual) = isinf(x.v)
Base.isnan(x::_R29Dual) = isnan(x.v)
Base.isinteger(x::_R29Dual) = isinteger(x.v)
Base.:(==)(a::_R29Dual, b::_R29Dual) = a.v == b.v && a.der == b.der
Base.:(==)(a::_R29Dual, b::Real) = a.v == b && iszero(a.der)
Base.:(==)(a::Real, b::_R29Dual) = a == b.v && iszero(b.der)
Base.:(<)(a::_R29Dual, b::_R29Dual) = a.v < b.v || (a.v == b.v && a.der < b.der)
Base.:(<)(a::_R29Dual, b::Real) = a < _R29Dual(b)
Base.:(<)(a::Real, b::_R29Dual) = _R29Dual(a) < b
Base.:(<=)(a::_R29Dual, b::_R29Dual) = a < b || a == b
Base.:(<=)(a::_R29Dual, b::Real) = a <= _R29Dual(b)
Base.:(<=)(a::Real, b::_R29Dual) = _R29Dual(a) <= b
Base.abs(a::_R29Dual) = a.v < 0.0 ? _R29Dual(-a.v, -a.der) : _R29Dual(a.v, a.der)
Base.:(+)(a::_R29Dual, b::_R29Dual) = _R29Dual(a.v + b.v, a.der + b.der)
Base.:(-)(a::_R29Dual) = _R29Dual(-a.v, -a.der)
Base.:(-)(a::_R29Dual, b::_R29Dual) = _R29Dual(a.v - b.v, a.der - b.der)
Base.:(*)(a::_R29Dual, b::_R29Dual) = _R29Dual(a.v * b.v, a.v * b.der + a.der * b.v)
Base.:(/)(a::_R29Dual, b::Float64) = _R29Dual(a.v / b, a.der / b)
Base.:(/)(a::_R29Dual, b::_R29Dual) = _R29Dual(a.v / b.v, (a.der - (a.v / b.v) * b.der) / b.v)
Base.inv(a::_R29Dual) = _R29Dual(inv(a.v), -a.der / (a.v * a.v))
Base.sqrt(a::_R29Dual) = _R29Dual(sqrt(a.v), a.der / (2.0 * sqrt(a.v)))
Base.exp(a::_R29Dual) = (e = exp(a.v); _R29Dual(e, e * a.der))
Base.expm1(a::_R29Dual) = _R29Dual(expm1(a.v), exp(a.v) * a.der)
Base.log(a::_R29Dual) = _R29Dual(log(a.v), a.der / a.v)
Base.log1p(a::_R29Dual) = _R29Dual(log1p(a.v), a.der / (1.0 + a.v))
function Base.:(^)(a::_R29Dual, b::_R29Dual)
    val = a.v ^ b.v
    if a.v == 0.0 && b.v > 0.0 && b.der == 0.0
        return _R29Dual(val, b.v * (a.v ^ (b.v - 1.0)) * a.der)
    end
    return _R29Dual(val, b.v * (a.v ^ (b.v - 1.0)) * a.der + val * log(a.v) * b.der)
end
Base.:(^)(a::_R29Dual, n::Integer) = _R29Dual(a.v^n, n * a.v^(n - 1) * a.der)
Base.ldexp(a::_R29Dual, e::Integer) = _R29Dual(ldexp(a.v, e), ldexp(a.der, e))
SpecialFunctions.loggamma(x::_R29Dual) = _R29Dual(SpecialFunctions.loggamma(x.v), SpecialFunctions.digamma(x.v) * x.der)
SpecialFunctions.digamma(x::_R29Dual) = _R29Dual(SpecialFunctions.digamma(x.v), SpecialFunctions.trigamma(x.v) * x.der)
Sellke._primal_f64(x::_R29Dual) = x.v
Sellke._primal_val(x::_R29Dual) = x.v

@testset "Round 29 Regression Fixes" begin
    @testset "R29-C1: CHVInversion does not inflate underflowing heterogeneous hazards" begin
        rn = @sellke_network begin
            @species S(t) I(t) [infectivity = Dirac(1e-200)] R(t)
            β, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 50, :I => 1, :R => 0], (0.0, 5.0), [:β => 1e-140, :γ => 0.1])
        sol = solve(prob, SellkeHybrid(CHVInversion()); seed = 1)
        @test sol.retcode == ReturnCode.Success
        # True hazard is 1e-340 per susceptible per unit time => zero infections on [0, 5]
        @test sol.u[end][1] == 50
    end

    @testset "R29-C2: _fs_pressure_reaches_het handles α == Inf and λ_v == 0 with e == 0" begin
        @test Sellke._fs_pressure_reaches_het(0.5, 0, Inf, 1.0) == true
        @test Sellke._fs_pressure_reaches_het(0.5, -2000, Inf, 1e300) == true
        @test Sellke._fs_pressure_reaches_het(0.0, 0, 1.0, 0.0) == false
        @test Sellke._fs_pressure_reaches_het(0.0, 0, Inf, 0.0) == false
        @test Sellke._fs_pressure_reaches_het(0.5, -500, 1.0, 0.0) == true
    end

    @testset "R29-H1 / R29-L1 / R29-L2: waning.jl subnormal quadrature, bisection window & small-scale asymptote" begin
        # R29-H1: subnormal integrand must terminate in milliseconds, not 2^40 nodes
        t0 = time()
        val = Sellke._waning_adapt_gl4(a -> 1e-320, 0.0, 10.0)
        elapsed = time() - t0
        @test elapsed < 1.0
        @test val >= 0.0 && isfinite(val)

        # R29-L2: small positive asymptotic susceptibility (1e-14) should not be misclassified as 0
        w_tiny = CallableWaning(a -> a < 10.0 ? 0.0 : 1e-14 * (1.0 - exp(-(a - 10.0))))
        asym = Sellke._waning_asymptotic_sus(w_tiny)
        @test asym > 5e-15

        # R29-L1: steep delayed ramp where doubling/halving previously oscillated
        w_steep = CallableWaning(a -> a < 5.0 ? 0.0 : 1.0)
        eq = waning_endemic_equilibrium(2.0, Exponential(1.0), w_steep)
        @test eq.endemic
        @test isfinite(eq.lambda_star) && eq.lambda_star > 0.0
    end

    @testset "R29-H2 / R29-H3 / R29-H4 / R29-H5 / R29-M11 / R29-M12 / R29-L3: laplace.jl AD & extreme scales" begin
        # R29-H2: Weibull survival_laplace with Dual when inner exp overflows
        s_w_ov = survival_laplace(MultiHitThreshold(Weibull(2.0, 1.0)), _R29Dual(1e200, 1.0))
        @test s_w_ov.v == 0.0 && s_w_ov.der == 0.0
        s_g_ov = survival_laplace(MultiHitThreshold(Gamma(2.0, 1e-200)), _R29Dual(1e200, 1.0))
        @test s_g_ov.v == 0.0 && s_g_ov.der == 0.0

        # R29-L3: survival_laplace at H = Dual(0, 1) with 0 < α < 1 yields -Inf derivative
        s_w0 = survival_laplace(MultiHitThreshold(Weibull(0.5, 1.0)), _R29Dual(0.0, 1.0))
        @test s_w0.v == 1.0 && s_w0.der == -Inf
        s_g0 = survival_laplace(MultiHitThreshold(Gamma(0.5, 1.0)), _R29Dual(0.0, 1.0))
        @test s_g0.v == 1.0 && s_g0.der == -Inf
        # Parameter Dual at H = 0.0 float stays finite with zero tangent
        s_wa = survival_laplace(MultiHitThreshold(Weibull(_R29Dual(0.5, 1.0), 1.0)), 0.0)
        @test s_wa.v == 1.0 && s_wa.der == 0.0

        # R29-H3: remaining_susceptibility_var(Gamma) zp == 0.0 branch no longer forms (+Inf)+(-Inf) = NaN
        v_g_unf = remaining_susceptibility_var(MultiHitThreshold(Gamma(0.1, 1e20)), 1e-310)
        @test v_g_unf == Inf
        v_g_unf_d = remaining_susceptibility_var(MultiHitThreshold(Gamma(0.5, 1e20)), _R29Dual(1e-300, 1.0))
        @test !isnan(v_g_unf_d.v) && !isnan(v_g_unf_d.der)

        # R29-H4: inv(Dual(1e-200, 0.0)) safe, large-α Gamma effective_hazard cancellation-free, Weibull var overflow safe
        h_inv = effective_hazard(MultiHitThreshold(Gamma(1.0, _R29Dual(1e-200, 0.0))), 1.0)
        @test h_inv.v ≈ 1e200 && h_inv.der == 0.0
        h_big = effective_hazard(MultiHitThreshold(Gamma(1e12, 1.0)), 1e12)
        @test isfinite(h_big) && h_big > 0.0 && abs(h_big - sqrt(2.0 / (π * 1e12))) / sqrt(2.0 / (π * 1e12)) < 1e-4
        v_w_ov = remaining_susceptibility_var(MultiHitThreshold(Weibull(0.5, 1e-200)), _R29Dual(1e-200, 1.0))
        @test v_w_ov.v == Inf && !isnan(v_w_ov.der)

        # R29-H5: dwell_laplace(Weibull, s) with M == -Inf returns 0.0 (not Inf)
        dl_w = dwell_laplace(Weibull(2.0, 1e200), 1e200)
        @test dl_w == 0.0

        # R29-M11: dwell_laplace(LocationScale, s) when s * σ overflows does not throw DomainError
        dl_ls = dwell_laplace(LocationScale(0.0, 1e200, Exponential(1.0)), 1e200)
        @test isfinite(dl_ls) && dl_ls == 0.0

        # R29-M12: laplace_sellke_ode with huge β and tiny dt does not overflow β * I_eff
        ode_res = laplace_sellke_ode(HomogeneousSusceptibility(), 1e308, 1e307, (0.0, 1e-308);
                                     S0 = 0.99, I0 = 0.01, dt = 1e-310)
        @test all(isfinite, ode_res.S) && all(isfinite, ode_res.I) && ode_res.S[end] < ode_res.S[1]
    end

    @testset "R29-H6 / R29-H7 / R29-M8 / R29-M9: diagnostics.jl gamma_logq, logpdf, atom checks" begin
        # R29-H6: _gamma_logq_ad with z = Inf, z = Dual(0, 1e-200), and large-a ultra-tail
        @test Sellke._gamma_logq_ad(2.0, _R29Dual(Inf, 1.0)).v == -Inf
        q_z0 = Sellke._gamma_logq_ad(2.0, _R29Dual(0.0, 1e-200))
        @test q_z0.v == 0.0 && q_z0.der == 0.0
        q_a1_z0 = Sellke._gamma_logq_ad(1.0, _R29Dual(0.0, 1.0))
        @test q_a1_z0.v == 0.0 && q_a1_z0.der == -1.0
        q_big = Sellke._gamma_logq_ad(1e12, 1e12 + 1e8)
        @test isfinite(q_big) && q_big < 0.0

        # R29-H7: _logpdf_ad(Gamma, x) cancellation-free for large shape k
        lp_g = Sellke._logpdf_ad(Gamma(1e12, 1.0), 1e12)
        expected_lp = -0.5 * log(2π * 1e12)
        @test abs(lp_g - expected_lp) < 1e-6

        # R29-M8: _snap_discrete_x on DiscreteNonParametric with Dual support
        d_np_d = DiscreteNonParametric([_R29Dual(1.0, 0.0), _R29Dual(2.0, 0.0)], [0.5, 0.5])
        @test Sellke._snap_discrete_x(d_np_d, 1.0 + 1e-15, 1e-12) == 1.0

        # R29-M9: _is_atom_at_ad on Censored and zero-mass DiscreteUnivariateDistribution
        d_cens = censored(Uniform(1.0, 2.0), 0.0, 3.0)
        @test !Sellke._is_atom_at_ad(d_cens, 0.0)
        @test !Sellke._is_atom_at_ad(d_cens, 3.0)
        @test !Sellke._is_atom_at_ad(censored(Dirac(0.0), 1.0, 2.0), 0.0)
        @test Sellke._is_atom_at_ad(censored(Uniform(0.0, 2.0), 0.5, 1.5), 0.5)
        @test !Sellke._is_atom_at_ad(Binomial(5, 0.0), 2.0)
        @test Sellke._is_atom_at_ad(Binomial(5, 0.0), 0.0)
        @test !Sellke._is_atom_at_ad(Poisson(0.0), 1.0)
    end

    @testset "R29-H8 / R29-M10: observations.jl subnormal/underflowing AD & NB ∂/∂ϕ precision" begin
        # R29-H8: underflowing ρ*sig with Dual background produces no NaN
        ll_p_unf = Sellke._loglik_from_base(PoissonReporting(1e-200; background = _R29Dual(0.0, 1.0)), [1e-200], [1])
        @test !isnan(ll_p_unf.v) && !isnan(ll_p_unf.der) && ll_p_unf.der == Inf
        ll_nb_unf = Sellke._loglik_from_base(NegativeBinomialReporting(1e-200, 5.0; background = _R29Dual(0.0, 1.0)), [1e-200], [1])
        @test !isnan(ll_nb_unf.v) && !isnan(ll_nb_unf.der) && ll_nb_unf.der == Inf
        # Subnormal bg > 0 with y > 0
        ll_nb_sub = Sellke._loglik_from_base(NegativeBinomialReporting(1e-200, 5.0; background = _R29Dual(1e-310, 1.0)), [1e-200], [1])
        @test isfinite(ll_nb_sub.v) && !isnan(ll_nb_sub.der) && ll_nb_sub.der > 0.0
        # Exact finite bg tangent for tiny normal ρ*sig = 1e-305
        ll_p_norm = Sellke._loglik_from_base(PoissonReporting(1e-155; background = _R29Dual(0.0, 1.0)), [1e-150], [1])
        @test isfinite(ll_p_norm.der) && isapprox(ll_p_norm.der, 1e305; rtol = 1e-10)

        # R29-M10: NB ∂ll/∂ϕ when μ << ϕ is cancellation-free
        # For y = 1, μ = 1e-10, ϕ = 5.0:
        # ∂/∂ϕ [ log(μ) - log(1 + μ/ϕ) - ϕ log(1 + μ/ϕ) ] = (μ/(ϕ(ϕ+μ))) - (log(1+μ/ϕ) - μ/(ϕ+μ)) ≈ μ/ϕ^2
        ϕ0 = 5.0
        μ0 = 1e-10
        res_nb = Sellke._logpmf_negbin_mean_disp(1, μ0, _R29Dual(ϕ0, 1.0))
        exact_dϕ = μ0 / (ϕ0 * (ϕ0 + μ0)) - (μ0^2 / (2.0 * ϕ0^2))
        @test isapprox(res_nb.der, exact_dϕ; rtol = 1e-8)
    end

    @testset "R29-H9: _safe_logcdf and _safe_logcdf_strict for Weibull deep left tail" begin
        d_w = Weibull(2.0, 1e200)
        lc = Sellke._safe_logcdf(d_w, 1.0)
        lcs = Sellke._safe_logcdf_strict(d_w, 1.0)
        expected = 2.0 * (-log(1e200))
        @test isfinite(lc) && isapprox(lc, expected; rtol = 1e-12)
        @test isfinite(lcs) && isapprox(lcs, expected; rtol = 1e-12)
    end

    @testset "R29-H10 / R29-H11 / R29-M1: hybrid.jl simultaneous drain priority & AnalyticInversion terminal probe" begin
        # R29-H10: Intervention at t = 0 setting β => 0 prevents zero-threshold firing
        rn_z = @sellke_network begin
            β, S + I --> 2I, [threshold = Dirac(0.0)]
            γ, I --> R
        end
        prob_iv0 = SellkeProblem(rn_z, [:S => 10, :I => 1, :R => 0], (0.0, 5.0), [:β => 1.0, :γ => 0.5];
                                 interventions = [ScheduledIntervention(0.0, [:β => 0.0])])
        sol_iv0 = solve(prob_iv0, SellkeHybrid(CalendarTimeInversion()); seed = 1)
        @test sol_iv0.u[end][1] == 10

        # R29-H10: Zero-dwell founder I --> R ~ Dirac(0.0) prevents zero-threshold firing in hybrid
        rn_zd = @sellke_network begin
            β, S + I --> 2I, [threshold = Dirac(0.0)]
            ~ Dirac(0.0), I --> R
        end
        prob_zd = SellkeProblem(rn_zd, [:S => 10, :I => 1, :R => 0], (0.0, 5.0), [:β => 1.0])
        sol_zd_hyb = solve(prob_zd, SellkeHybrid(CalendarTimeInversion()); seed = 1)
        @test sol_zd_hyb.u[end][1] == 10

        # R29-H11: AnalyticInversion must NOT probe past t_end when t == t_end
        cum_after_tend = (u, g, a, b) -> 0.5 * (max(0.0, b - 1.0)^2 - max(0.0, a - 1.0)^2)
        prob_ai = SellkeProblem(rn_z, [:S => 5, :I => 1, :R => 0], (0.0, 1.0), [:β => 1.0, :γ => 0.0])
        sol_ai = solve(prob_ai, SellkeHybrid(AnalyticInversion(cum_after_tend)); seed = 1)
        @test sol_ai.u[end][1] == 5

        # R29-H11: AnalyticInversion drains tied agents at t == t_end when h(t) drops to 0 for t >= t_end
        rn_tie = @sellke_network begin
            β, S + I --> 2I, [threshold = Dirac(1.0)]
            γ, I --> R
        end
        cum_stop_at_1 = (u, g, a, b) -> max(0.0, min(b, 1.0) - min(a, 1.0)) * Float64(u[2])
        prob_tie = SellkeProblem(rn_tie, [:S => 2, :I => 1, :R => 0], (0.0, 1.0), [:β => 1.0, :γ => 0.0])
        sol_tie = solve(prob_tie, SellkeHybrid(AnalyticInversion(cum_stop_at_1)); seed = 1)
        @test sol_tie.u[end][1] == 0
    end

    @testset "R29-H12 / R29-H13 / R29-M2: discrete.jl MultiLayer zero-hazard, underflowed Q, tiny :probability" begin
        # R29-H12: MultiLayer with Dirac(Inf) susceptibility and I0 = 0 (or zero infectivity) must not crash or infect
        ml = MultiLayer(5, [(groups = [[1, 2, 3, 4, 5]], β = 1.0)]; β_global = 0.5)
        rn_inf = @sellke_network begin
            @species S(t) [susceptibility = Dirac(Inf)] I(t) R(t)
            β, S + I --> 2I
            γ, I --> R
        end
        prob_ml0 = SellkeProblem(rn_inf, [:S => 5, :I => 0, :R => 0], (0.0, 3.0), [:β => 1.0, :γ => 0.5])
        sol_ml0 = solve(prob_ml0, SellkeDiscrete(; dt = 1.0, contact = ml); seed = 1)
        @test sol_ml0.u[end][1] == 5

        rn_zinf = @sellke_network begin
            @species S(t) [susceptibility = Dirac(Inf)] I(t) [infectivity = Dirac(0.0)] R(t)
            β, S + I --> 2I
            γ, I --> R
        end
        prob_mlz = SellkeProblem(rn_zinf, [:S => 4, :I => 1, :R => 0], (0.0, 3.0), [:β => 1.0, :γ => 0.5])
        sol_mlz = solve(prob_mlz, SellkeDiscrete(; dt = 1.0, contact = ml, initial_infected = [1]); seed = 1)
        @test sol_mlz.u[end][1] == 4

        # R29-H13: Underflowed Q[i] = e / α == 0.0 must not bypass mantissa-exponent check
        rn_uh = @sellke_network begin
            @species S(t) [susceptibility = Dirac(1e308)] I(t) [infectivity = Dirac(1e-200)] R(t)
            β, S + I --> 2I
            ~ Dirac(10.0), I --> R
        end
        hh = Households([3, 3]; β_local = 1e-150, β_global = 0.0)
        prob_hh_u = SellkeProblem(rn_uh, [:S => 5, :I => 1, :R => 0], (0.0, 2.0), [:β => 1.0])
        sol_hh_u = solve(prob_hh_u, SellkeDiscrete(; dt = 1.0, contact = hh, initial_infected = [1]); seed = 1)
        # True dose is 1e308 * 1e-350 = 1e-42 << Exp(1) => zero infections
        @test sol_hh_u.u[end][1] == 5

        # R29-M2: Tiny :probability edge transmission (β = 1e-200, w = 1e-200 => p = 1e-400) paired with huge ι, α survives in ME
        nc2 = NetworkContact(2, [(1, 2, 1e-200)])
        rn_tp = @sellke_network begin
            @species S(t) [susceptibility = Dirac(1e250)] I(t) [infectivity = Dirac(1e200)] R(t)
            β, S + I --> 2I
            ~ Dirac(10.0), I --> R
        end
        prob_tp = SellkeProblem(rn_tp, [:S => 1, :I => 1, :R => 0], (0.0, 2.0), [:β => 1e-200])
        sol_tp = solve(prob_tp, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability, contact = nc2, initial_infected = [1]); seed = 1)
        # True dose = 1e250 * 1e200 * 1e-400 = 1e50 >> Exp(1) => must infect!
        @test sol_tp.u[end][1] == 0
    end

    @testset "R29-H14 / R29-M3 / R29-M4: individual/network zero-dwell founder, underflowed q, terminal severity" begin
        # R29-H14: Zero-dwell founder I --> R ~ Dirac(0) produces zero infections across Individual, Network, Households
        rn_zd = @sellke_network begin
            @species S(t) [susceptibility = Dirac(Inf)] I(t) R(t)
            β, S + I --> 2I
            ~ Dirac(0.0), I --> R
        end
        prob_ind = SellkeProblem(rn_zd, [:S => 10, :I => 1, :R => 0], (0.0, 5.0), [:β => 1.0])
        @test solve(prob_ind, SellkeIndividual(); seed = 1).u[end][1] == 10
        prob_net = SellkeProblem(rn_zd, [:S => 4, :I => 1, :R => 0], (0.0, 5.0), [:β => 1.0])
        @test solve(prob_net, SellkeNetwork(NetworkContact(complete_graph(5))); seed = 1).u[end][1] == 4
        prob_hh = SellkeProblem(rn_zd, [:S => 5, :I => 1, :R => 0], (0.0, 5.0), [:β => 1.0])
        @test solve(prob_hh, SellkeNetwork(Households([3, 3]; β_local = 1.0, β_global = 1.0)); seed = 1).u[end][1] == 5

        # R29-M3: Underflowed q = raw_draw / α == 0.0 placed into overflow_heaps (does not fire at t=0 under tiny hazard)
        rn_uq = @sellke_network begin
            @species S(t) [susceptibility = Dirac(1e308)] I(t) [infectivity = Dirac(1e-200)] R(t)
            β, S + I --> 2I, [threshold = Dirac(1e-20)]
            ~ Dirac(1.0), I --> R
        end
        prob_uq = SellkeProblem(rn_uq, [:S => 3, :I => 1, :R => 0], (0.0, 2.0), [:β => 1e-150])
        sol_uq = solve(prob_uq, SellkeIndividual(); seed = 1)
        @test sol_uq.u[end][1] == 3

        # R29-M4: Terminal severity update does not form 0.0 * Inf = NaN on wide finite tspan
        rn_sir = @sellke_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        prob_wide = SellkeProblem(rn_sir, [:S => 10, :I => 0, :R => 0], (-1e308, 1e308), [:β => 0.1, :γ => 0.5])
        sol_w_ind = solve(prob_wide, SellkeIndividual(); seed = 1)
        sol_w_ord = solve(prob_wide, SellkeOrderStat(); seed = 1)
        @test all(x -> !isnan(x), values(sol_w_ind.severity))
        @test all(x -> !isnan(x), values(sol_w_ord.severity))
    end

    @testset "R29-M5 / R29-M6 / R29-M7: final_size prior helpers, LocationScale support, stratify mixing t" begin
        # R29-M5: _prior_interval_mass_and_sample with degenerate LogNormal(0, 0)
        w_ln, s_ln = Sellke._prior_interval_mass_and_sample(LogNormal(0.0, 0.0), 0.5, 2.0, 0.5)
        @test w_ln == 1.0 && s_ln == 1.0

        # R29-M6: LocationScale(μ, 0.0, ρ; check_args = false) dwell does not produce NaN in classify
        rn_ls0 = @sellke_network begin
            β, S + I --> 2I
            ~ LocationScale(1.0, 0.0, Exponential(1.0); check_args = false), I --> R
        end
        prob_ls0 = SellkeProblem(rn_ls0, [:S => 5, :I => 1, :R => 0], (0.0, 5.0), [:β => 0.5])
        @test solve(prob_ls0, SellkeIndividual(); seed = 1).retcode == ReturnCode.Success

        # R29-M7: Symbolic mixing matrix containing time t does not push t into parameters
        rn_base = @sellke_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        t_iv = ModelingToolkitBase.get_iv(rn_base)
        M_t = [1.0 + 0.1 * sin(t_iv) 0.2; 0.2 1.0]
        strat = stratify(rn_base, :group => [:A, :B]; mixing = M_t)
        p_syms = Symbol.(ModelingToolkitBase.parameters(strat))
        @test !(Symbol(t_iv) in p_syms)
    end

    @testset "R29-H15 / R29-H16 / R29-H17 / R29-L4 / R29-L5 / R29-L6 / R29-L7: grad, oracle, rare, exp, ncp" begin
        # R29-H15: hybrid_saltation_sensitivity no 0*Inf or (+Inf)+(-Inf) = NaN
        r1 = hybrid_saltation_sensitivity(-1.0, 0.0, 1.0, 1000.0, 1.0, 0.0, 1e-3; y0 = 0.0, T = 2.0)
        @test !isnan(r1.dt_star_dη) && !isnan(r1.dyT_dη)
        r2 = hybrid_saltation_sensitivity(-1.0, 0.0, 1.0, 1000.0, 1.0, 0.0, 1e-3; y0 = 2.0, T = 2.0)
        @test !isnan(r2.dt_star_dη) && !isnan(r2.dyT_dη)
        r3 = hybrid_saltation_sensitivity(1.0, 1e-300, 1e200, 1.0, 1.0, 0.0, 1.0; y0 = 0.0, T = 2.0)
        @test isfinite(r3.dt_star_dη) && isfinite(r3.dt_star_dβ)

        # R29-H16: _ball_laplace_bigfloat(LocationScale) with Float64 fallback produces valid PMF
        pmf_ls = ball_final_size_exact(4, 1, 2.0, 5.0, LocationScale(0.5, 1.0, Weibull(2.0, 1.0)))
        @test isapprox(sum(pmf_ls), 1.0; atol = 1e-6)
        @test pmf_ls[end] < 0.999 # must not collapse to [0,...,0,1]

        # R29-H17: _log_dwell_lr cancellation-free for small Exponential / Gamma tilts
        θ0 = 1.0
        θ1 = 1.0 + 1e-13
        Δθ = θ1 - θ0
        lr_exp = Sellke._log_dwell_lr(Exponential(θ0), Exponential(θ1), 2.0)
        exact_exp = log1p(Δθ / θ0) - 2.0 * Δθ / (θ0 * θ1)
        @test isapprox(lr_exp, exact_exp; rtol = 1e-12)
        lr_gam = Sellke._log_dwell_lr(Gamma(3.0, θ0), Gamma(3.0, θ1), 2.0)
        exact_gam = 3.0 * log1p(Δθ / θ0) - 2.0 * Δθ / (θ0 * θ1)
        @test isapprox(lr_gam, exact_gam; rtol = 1e-12)

        # R29-L4: dsa_survival_curve does not overflow rate_scale on huge β
        spec_dsa = Sellke.Experimental.DSASpec(1e308, 1e307, 0.01)
        res_dsa = Sellke.Experimental.dsa_survival_curve(spec_dsa, [0.0, 1e-309, 1e-308]; dt_max = 1e-310)
        @test all(isfinite, res_dsa.S) && res_dsa.S[end] < res_dsa.S[1]

        # R29-L5: _extract_single_sir_params with N_dyn == 1 (1 active + inert compartment)
        rn_in = @sellke_network begin
            @species S(t) I(t) R(t) V(t)
            β / (S + I + R + V), S + I --> 2I
            γ, I --> R
        end
        prob_n1 = SellkeProblem(rn_in, [:S => 0, :I => 1, :R => 0, :V => 9], (0.0, 10.0), [:β => 2.0, :γ => 0.5])
        ep = Sellke._extract_single_sir_params(prob_n1)
        @test isapprox(ep.β, 2.0; rtol = 1e-12)

        # R29-L7: _safe_mean_sd does not overflow on extreme-scale samples
        μ_big, sd_big = Sellke._safe_mean_sd([1e200, 1e200 + 1e198, 1e200 - 1e198])
        @test isfinite(μ_big) && isfinite(sd_big) && isapprox(sd_big, 1e198; rtol = 1e-12)
    end
end
