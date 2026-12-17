using Test
using Sellke
using Distributions
using Catalyst
using Graphs
using JumpProcesses
using SciMLBase
using SpecialFunctions
using Random

# Local minimal Dual matching ForwardDiff 1.5.0 semantics (field :der inspected by _dual_abs_le)
struct _R28Dual <: Real
    v::Float64
    der::Float64
end
_R28Dual(x::Real) = _R28Dual(Float64(x), 0.0)
_R28Dual(x::_R28Dual) = x
Base.float(x::_R28Dual) = x
Base.Float64(x::_R28Dual) = x.v
Base.promote_rule(::Type{_R28Dual}, ::Type{T}) where {T <: Real} = _R28Dual
Base.convert(::Type{_R28Dual}, x::_R28Dual) = x
Base.convert(::Type{_R28Dual}, x::Real) = _R28Dual(Float64(x), 0.0)
Base.zero(::Type{_R28Dual}) = _R28Dual(0.0, 0.0)
Base.one(::Type{_R28Dual}) = _R28Dual(1.0, 0.0)
Base.iszero(x::_R28Dual) = iszero(x.v) && iszero(x.der)
Base.isfinite(x::_R28Dual) = isfinite(x.v)
Base.isinf(x::_R28Dual) = isinf(x.v)
Base.isnan(x::_R28Dual) = isnan(x.v)
Base.isinteger(x::_R28Dual) = isinteger(x.v)
Base.:(==)(a::_R28Dual, b::_R28Dual) = a.v == b.v && a.der == b.der
Base.:(==)(a::_R28Dual, b::Real) = a.v == b && iszero(a.der)
Base.:(==)(a::Real, b::_R28Dual) = a == b.v && iszero(b.der)
Base.:(<)(a::_R28Dual, b::_R28Dual) = a.v < b.v || (a.v == b.v && a.der < b.der)
Base.:(<)(a::_R28Dual, b::Real) = a < _R28Dual(b)
Base.:(<)(a::Real, b::_R28Dual) = _R28Dual(a) < b
Base.:(<=)(a::_R28Dual, b::_R28Dual) = a < b || a == b
Base.:(<=)(a::_R28Dual, b::Real) = a <= _R28Dual(b)
Base.:(<=)(a::Real, b::_R28Dual) = _R28Dual(a) <= b
Base.abs(a::_R28Dual) = a.v < 0.0 ? _R28Dual(-a.v, -a.der) : _R28Dual(a.v, a.der)
Base.:(+)(a::_R28Dual, b::_R28Dual) = _R28Dual(a.v + b.v, a.der + b.der)
Base.:(-)(a::_R28Dual) = _R28Dual(-a.v, -a.der)
Base.:(-)(a::_R28Dual, b::_R28Dual) = _R28Dual(a.v - b.v, a.der - b.der)
Base.:(*)(a::_R28Dual, b::_R28Dual) = _R28Dual(a.v * b.v, a.v * b.der + a.der * b.v)
Base.:(/)(a::_R28Dual, b::Float64) = _R28Dual(a.v / b, a.der / b)
Base.:(/)(a::_R28Dual, b::_R28Dual) = _R28Dual(a.v / b.v, (a.der - (a.v / b.v) * b.der) / b.v)
Base.inv(a::_R28Dual) = _R28Dual(inv(a.v), -a.der / (a.v * a.v))
Base.sqrt(a::_R28Dual) = _R28Dual(sqrt(a.v), a.der / (2.0 * sqrt(a.v)))
Base.exp(a::_R28Dual) = (e = exp(a.v); _R28Dual(e, e * a.der))
Base.expm1(a::_R28Dual) = _R28Dual(expm1(a.v), exp(a.v) * a.der)
Base.log(a::_R28Dual) = _R28Dual(log(a.v), a.der / a.v)
Base.log1p(a::_R28Dual) = _R28Dual(log1p(a.v), a.der / (1.0 + a.v))
Base.:(^)(a::_R28Dual, b::_R28Dual) = exp(b * log(a))
Base.:(^)(a::_R28Dual, n::Integer) = _R28Dual(a.v^n, n * a.v^(n - 1) * a.der)
Base.ldexp(a::_R28Dual, e::Integer) = _R28Dual(ldexp(a.v, e), ldexp(a.der, e))
SpecialFunctions.loggamma(x::_R28Dual) = _R28Dual(SpecialFunctions.loggamma(x.v), SpecialFunctions.digamma(x.v) * x.der)
SpecialFunctions.digamma(x::_R28Dual) = _R28Dual(SpecialFunctions.digamma(x.v), SpecialFunctions.trigamma(x.v) * x.der)
Sellke._primal_f64(x::_R28Dual) = x.v
Sellke._primal_val(x::_R28Dual) = x.v

@testset "Round 28 Regression Fixes" begin

    @testset "R28-C1 & R28-H6: _is_atom_at_ad and _snap_discrete_x dispatch order for Dirac/DiscreteNonParametric/LogNormal(μ,0)" begin
        # R28-C1: Dirac <: DiscreteUnivariateDistribution must NOT return true at non-atom points
        @test !Sellke._is_atom_at_ad(Dirac(0.0), 1.5)
        @test Sellke._is_atom_at_ad(Dirac(0.0), 0.0)
        @test !Sellke._is_atom_at_ad(Dirac(1.25), 1.0)
        @test Sellke._is_atom_at_ad(Dirac(1.25), 1.25)

        # Continuous mixture with LogNormal(μ, 0) atom + Exponential
        d_mix_c = MixtureModel(ContinuousUnivariateDistribution[LogNormal(0.0, 0.0), Exponential(1.0)], [0.1, 0.9])
        @test !Sellke._is_atom_at_ad(d_mix_c, 1.5)
        @test Sellke._is_atom_at_ad(d_mix_c, 1.0)
        @test isapprox(Sellke._logpdf_ad(d_mix_c, 1.5), log(0.9) - 1.5; rtol = 1e-12)
        @test isapprox(Sellke._logpdf_ad(d_mix_c, 1.0), log(0.1); rtol = 1e-12)

        # Discrete distributions: non-integers and out-of-support points must NOT be reported as atoms
        @test !Sellke._is_atom_at_ad(Poisson(2.0), 1.5)
        @test !Sellke._is_atom_at_ad(Poisson(2.0), -1.0)
        @test Sellke._is_atom_at_ad(Poisson(2.0), 2.0)

        # Discrete mixture of Dirac(1.25) + Poisson(2.0)
        d_mix_d = MixtureModel(DiscreteUnivariateDistribution[Dirac(1.25), Poisson(2.0)], [0.4, 0.6])
        @test Sellke._is_atom_at_ad(d_mix_d, 1.25)
        @test !Sellke._is_atom_at_ad(d_mix_d, 1.5)
        @test Sellke._is_atom_at_ad(d_mix_d, 2.0)

        # DiscreteNonParametric non-integer atoms
        d_dnp = DiscreteNonParametric([1.25, 2.75], [0.5, 0.5])
        @test Sellke._is_atom_at_ad(d_dnp, 1.25)
        @test !Sellke._is_atom_at_ad(d_dnp, 1.5)
        @test !Sellke._is_atom_at_ad(d_dnp, 2.0)

        # R28-H6: _snap_discrete_x snaps Dirac(1.25) to 1.25 (not round(x) = 1.0) and handles LogNormal(μ, 0)
        @test Sellke._snap_discrete_x(Dirac(1.25), 1.25 + 1e-14, 1e-11) == 1.25
        @test Sellke._snap_discrete_x(Dirac(1.25), 1.0 + 1e-14, 1e-11) == 1.0 + 1e-14
        @test Sellke._snap_discrete_x(LogNormal(log(3.0), 0.0), 3.0 + 1e-14, 1e-11) == exp(log(3.0))
    end

    @testset "R28-H1: ThinningInversion does not drain unconsumed pools on t == t_limit" begin
        rn = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        # Scheduled intervention at t = 0.0 with heterogeneous infectivity on driven S (so use_pools=true)
        sys = with_sellke(rn; species = [:S => SpeciesSellkeSpec(infectivity = Dirac(1.0)),
                                         :I => SpeciesSellkeSpec(infectivity = Dirac(1.0))])
        iv = ScheduledIntervention(0.0, [:β => 0.5])
        prob = SellkeProblem(sys, [:S => 50, :I => 0, :R => 0], (0.0, 2.0), [:β => 0.5, :γ => 0.2];
                             interventions = [iv])
        sol = solve(prob, SellkeHybrid(ThinningInversion((xc, u, t1, t2) -> 10.0)); seed = 1)
        @test sol.u[end][1] == 50
        @test sol.u[end][2] == 0

        # Active SIR with mid-trajectory intervention: ThinningInversion must not wipe S to 0 on t == t_limit
        iv2 = ScheduledIntervention(0.5, [:β => 0.001])
        prob2 = SellkeProblem(sys, [:S => 50, :I => 1, :R => 0], (0.0, 1.0), [:β => 0.001, :γ => 0.5];
                              interventions = [iv2])
        sol2 = solve(prob2, SellkeHybrid(ThinningInversion((xc, u, t1, t2) -> 20.0)); seed = 7)
        @test sol2.u[end][1] > 40
    end

    @testset "R28-H2: to_volterra_fclt includes binomial endpoint/interior split noise" begin
        # censored(Uniform(0.1, 1.9), 0.0, 1.0): continuous mass 0.5 on [0.1, 1.0) + exact atom 0.5 at t = 1.0!
        # All 1000 E exit during step 1 (so total exit δ_ex_i has zero variance, var_i = 0);
        # ONLY the split between interior (exits at ~0.5 -> recovers at 2.0) and endpoint (exits at 1.0 -> recovers at 2.5)
        # is stochastic, with exact Binomial(1000, 0.5) variance = 250!
        rn = @reaction_network begin
            0.0, S + E --> 2E
            1.0, E --> I
            1.0, I --> R
        end
        d_mix = censored(Uniform(0.1, 1.9), 0.0, 1.0)
        sys = with_sellke(rn; exits = [(:E => :I) => d_mix, (:I => :R) => Dirac(1.5)])
        prob = SellkeProblem(sys, [:S => 0, :E => 1000, :I => 0, :R => 0], (0.0, 2.0), Float64[])
        flln = to_volterra_flln(prob; dt = 1.0)
        @test flln.u[end][3] ≈ 500.0 atol = 1e-8
        @test flln.auto_influx_end[1, 3] ≈ 500.0 atol = 1e-8
        fclt = to_volterra_fclt(prob; dt = 1.0, n_paths = 600, seed = 1)
        @test abs(fclt[:I].mean[end] - 500.0) < 6.0
        @test 180.0 < (fclt[:I].sd[end])^2 < 340.0
    end

    @testset "R28-H3 & R28-M6: _waning_adapt_gl4 scale invariance, infectivity onset kink, and t_cross clamp" begin
        # Tiny time scale [0, 1e-12] with delayed ramp starting at 0.5e-12
        fn_tiny(t) = t > 0.5e-12 ? 1e-6 * (t - 0.5e-12) / 0.5e-12 : 0.0
        val_tiny = Sellke._waning_adapt_gl4(fn_tiny, 0.0, 1e-12)
        exact_tiny = 0.5 * 1e-6 * 0.5e-12
        @test isapprox(val_tiny, exact_tiny; rtol = 1e-8)

        # Tiny value scale on [0, 10.0]
        fn_small(t) = t > 9.999 ? 1e-20 * (t - 9.999) : 0.0
        val_small = Sellke._waning_adapt_gl4(fn_small, 0.0, 10.0)
        exact_small = 0.5 * 1e-20 * (1e-3)^2
        @test isapprox(val_small, exact_small; rtol = 1e-7)

        # Infectivity != nothing with delayed waning onset in simulate_waning
        w_delay = CallableWaning(a -> a > 0.99 ? 1.0 : 0.0)
        sol_w = simulate_waning(10, 1, 5.0, Dirac(2.0), w_delay, (0.0, 4.0);
                                infectivity = τ -> τ < 2.0 ? 1.0 : 0.0,
                                dt_max = 1.0, noise = SellkeNoise(42, 1))
        @test sol_w.retcode == SciMLBase.ReturnCode.Success
        @test all(diff(sol_w.t) .>= 0.0)
    end

    @testset "R28-H4: _lower_to_markov_system_impl retains catalyst substrates in general-rate branch" begin
        # Non-mass-action (only_use_rate = true) reaction with unexpanded catalyst C: S + C --> I + C
        rn_cat = @reaction_network begin
            k * S * C / (1 + C), S + C --> I + C, [only_use_rate = true]
            γ, I --> R
        end
        prob_cat = SellkeProblem(rn_cat, [:S => 10, :C => 1, :I => 0, :R => 0], (0.0, 5.0), [:k => 2.0, :γ => 0.5])
        low_cat = Sellke._lower_to_markov_system(prob_cat)
        rx1_low = Catalyst.reactions(low_cat.rn)[1]
        # Catalyst C must be retained in both substrates and products of the lowered reaction!
        @test length(rx1_low.substrates) == 2
        @test length(rx1_low.products) == 2

        # Erlang-expanded catalyst I (2 stages) with only_use_rate = true
        rn_exp = @reaction_network begin
            k * S * I / (1 + I), S + I --> 2I, [only_use_rate = true]
            γ, I --> R
        end
        sys_exp = with_sellke(rn_exp; exits = [(:I => :R) => Erlang(2, 1.0)])
        prob_exp = SellkeProblem(sys_exp, [:S => 10, :I => 0, :R => 0], (0.0, 5.0), [:k => 2.0, :γ => 0.5])
        jp_exp = JumpProblem(prob_exp; expand_erlang = true)
        sol_exp = solve(jp_exp, SSAStepper(); seed = 1)
        @test sol_exp.u[end][1] == 10
    end

    @testset "R28-H5, R28-M7, R28-M8, R28-M9: MultiHitThreshold Laplace / effective_hazard / remaining_susceptibility_var" begin
        # R28-M8: H < 0 returns 0 for all MultiHitThreshold distributions
        for d in (Exponential(2.0), Weibull(2.0, 1.5), Gamma(2.5, 1.0), Erlang(3, 1.0), LogNormal(0.0, 0.5))
            m = MultiHitThreshold(d)
            @test effective_hazard(m, -1.0) == 0.0
            @test remaining_susceptibility_var(m, -1.0) == 0.0
        end

        # R28-M9(a): Weibull Dual survival_laplace near scale
        mw = MultiHitThreshold(Weibull(1e16, 1e100))
        s_w = survival_laplace(mw, _R28Dual(1e100, 1.0))
        @test isapprox(s_w.v, exp(-1.0); rtol = 1e-12)
        @test isapprox(s_w.der, -exp(-1.0) * 1e-84; rtol = 1e-10)

        # R28-M9(b): Gamma(2, 1e308) at H = 1e308 avoids θ + H overflow
        mg2 = MultiHitThreshold(Gamma(2.0, 1e308))
        @test isapprox(effective_hazard(mg2, 1e308), 5e-309; rtol = 1e-12)
        @test isapprox(effective_hazard(mg2, 1.5e308), 6e-309; rtol = 1e-12)

        # R28-M9(c): remaining_susceptibility_var(Gamma(1.5, 1e200), 1e-200) handles zp == 0 in log space
        mg_u = MultiHitThreshold(Gamma(1.5, 1e200))
        v_u = remaining_susceptibility_var(mg_u, 1e-200)
        expected_u = -0.5 * exp((-0.5) * (log(1e-200) - log(1e200)) - 2.0 * log(1e200) - SpecialFunctions.loggamma(1.5))
        @test isfinite(v_u) && v_u < 0.0
        @test isapprox(v_u, expected_u; rtol = 1e-12)

        # R28-M7: θT / HT avoids inv(HT / θT) NaN tangent when z overflows or θ is tiny
        m_sm = MultiHitThreshold(Gamma(3.0, _R28Dual(1e-200, 1.0)))
        h_sm = effective_hazard(m_sm, 1e200)
        @test isfinite(h_sm.v) && !isnan(h_sm.der)
        v_sm = remaining_susceptibility_var(m_sm, 1e200)
        @test isfinite(v_sm.v) && !isnan(v_sm.der)

        # R28-H5: Asymptotic Gamma series does not prematurely break on integer Dual α
        α_d = _R28Dual(3.0, 1.0)
        H_asym = 80.0
        h_d = effective_hazard(MultiHitThreshold(Gamma(α_d, 1.0)), H_asym)
        v_d = remaining_susceptibility_var(MultiHitThreshold(Gamma(α_d, 1.0)), H_asym)
        δ = 1e-6
        h_fd = (effective_hazard(MultiHitThreshold(Gamma(3.0 + δ, 1.0)), H_asym) -
                effective_hazard(MultiHitThreshold(Gamma(3.0 - δ, 1.0)), H_asym)) / (2δ)
        v_fd = (remaining_susceptibility_var(MultiHitThreshold(Gamma(3.0 + δ, 1.0)), H_asym) -
                remaining_susceptibility_var(MultiHitThreshold(Gamma(3.0 - δ, 1.0)), H_asym)) / (2δ)
        @test isapprox(h_d.der, h_fd; rtol = 1e-7)
        @test isapprox(v_d.der, v_fd; rtol = 1e-6)
    end

    @testset "R28-H7: Degenerate LogNormal(μ, 0) consistency & near-scale Weibull _safe_cdf/_safe_logcdf" begin
        d_ln0 = LogNormal(log(3.0), 0.0)
        v0 = exp(log(3.0))
        @test Sellke._safe_cdf(d_ln0, v0) == 1.0
        @test Sellke._safe_ccdf(d_ln0, v0) == 0.0
        @test Sellke._safe_logcdf(d_ln0, v0) == 0.0
        @test Sellke._safe_logcdf(d_ln0, prevfloat(v0)) == -Inf
        @test Sellke._safe_logcdf_strict(d_ln0, v0) == -Inf
        @test Sellke._safe_logcdf_strict(d_ln0, nextfloat(v0)) == 0.0
        @test Sellke._safe_logccdf(d_ln0, v0) == -Inf
        @test Sellke._safe_logccdf(d_ln0, prevfloat(v0)) == 0.0
        @test Sellke._prob_at_inf(LogNormal(1000.0, 0.0)) == 1.0
        @test Sellke._prob_at_inf(d_ln0) == 0.0
        @test Sellke._dist_upper_cap(d_ln0) == v0
        @test Sellke._safe_quantile(d_ln0, 0.0) == v0
        @test Sellke._safe_quantile(d_ln0, 1.0) == v0
        @test Sellke._safe_quantile_right(d_ln0, 0.0) == v0
        @test Sellke._safe_quantile_right(d_ln0, 1.0) == v0
        @test Sellke._inv_logccdf_safe(d_ln0, -1.0) == v0
        @test isapprox(Sellke._integrate_exp_surv(d_ln0, 0.5), (1.0 - exp(-0.5 * v0)) / 0.5; rtol = 1e-12)
        noise = SellkeNoise(1, 1)
        @test isapprox(sample_conditional_residual(noise, d_ln0, 1.0, Sellke.LANE_INIT, UInt64(1), 1, 1), v0 - 1.0; rtol = 1e-12)
        @test_throws DomainError sample_conditional_residual(noise, d_ln0, v0, Sellke.LANE_INIT, UInt64(1), 1, 1)
        age_el = Sellke._sample_euler_lotka_single(noise, d_ln0, 0.2, UInt64(1), 1)
        @test 0.0 <= age_el < v0

        # Volterra FLLN mass conservation with LogNormal(log(3.0), 0.0) (previously I + R = 2.0!)
        rn = @reaction_network begin
            0.0, S + I --> 2I
            1.0, I --> R
        end
        sys = with_sellke(rn; exits = [(:I => :R) => d_ln0])
        prob = SellkeProblem(sys, [:S => 0, :I => 10, :R => 0], (0.0, 6.0), Float64[])
        flln = to_volterra_flln(prob; dt = 1.0)
        for row in eachindex(flln.u)
            @test isapprox(sum(flln.u[row]), 10.0; atol = 1e-10)
        end

        # Near-scale Weibull _safe_cdf + _safe_ccdf == 1.0 and finite _safe_logcdf
        dw = Weibull(1e16, 1e100)
        @test isapprox(Sellke._safe_cdf(dw, 1e100) + Sellke._safe_ccdf(dw, 1e100), 1.0; rtol = 1e-12)
        @test isapprox(Sellke._safe_logcdf(dw, 1e100), log(-expm1(-1.0)); rtol = 1e-12)
    end

    @testset "R28-H8: network_sir_message_passing handles extreme rates without RK4 dy overflow" begin
        W = [0.0 1e308; 1e308 0.0]
        sol_mp = network_sir_message_passing(W, [1e308, 1e308], [1], (0.0, 2e-308); dt = 1e-309)
        @test all(isfinite, sol_mp.expected_infected)
        @test all(isfinite, sol_mp.S)
        # Exact analytical P(node 2 infected by time t) = (W/(W+γ)) * (1 - exp(-(W+γ)*t)) = 0.5 * (1 - exp(-4))
        @test isapprox(sol_mp.expected_infected[end], 0.5 * (1.0 - exp(-4.0)); rtol = 1e-4)
    end

    @testset "R28-M1: Hybrid zero-threshold tie at t == t_limit does not fire at zero hazard" begin
        sys = @sellke_network begin
            β, S + I --> 2I, [threshold = Dirac(0.0)]
            ~ Dirac(0.5), I --> R
            ~ Dirac(0.5), R --> S
        end
        prob = SellkeProblem(sys, [:S => 0, :I => 1, :R => 0], (0.0, 2.0), [:β => 1.0])
        for inv_alg in (CalendarTimeInversion(), QuadratureInversion(),
                        AnalyticInversion((u, g, t1, t2) -> 1.0 * u[2] * (t2 - t1)))
            sol = solve(prob, SellkeHybrid(inv_alg); seed = 1)
            # At t=0.5 I->R; at t=1.0 R->S with I==0 (zero hazard); S must NOT get infected!
            @test sol.u[end] == [1, 0, 0]
        end
    end

    @testset "R28-M2: SellkeDiscrete preserves Level-1 canonical outcome selection with duplicate destinations" begin
        # Two counter-distinct infection reactions S + I -> 2I and S + I -> 2I + C (same canonical dest I)
        # Note species order in @reaction_network: S (1), I (2), C (3), R (4)
        rn = @reaction_network begin
            b1, S + I --> 2I
            b2, S + I --> 2I + C
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 40, :I => 2, :C => 0, :R => 0], (0.0, 15.0),
                             [:b1 => 0.01, :b2 => 0.03, :γ => 0.5]; counter_species = [:C])
        sol_d = solve(prob, SellkeDiscrete(dt = 0.01); seed = 17)
        @test sol_d.u[end][1] >= 0
        @test sol_d.u[end][3] > 0
        # Ensemble average of counter fraction C / (40 - S) must match b2 / (b1 + b2) = 0.75
        tot_inf = 0
        tot_c = 0
        for s in 1:60
            sd = solve(prob, SellkeDiscrete(dt = 0.1); seed = s)
            tot_inf += 40 - sd.u[end][1]
            tot_c += sd.u[end][3]
        end
        @test tot_inf > 100
        @test isapprox(tot_c / tot_inf, 0.75; atol = 0.06)
    end

    @testset "R28-M3: _step_chv! rebases Inf Λ and forwards h_exp/gh_exp cleanly" begin
        sys = @sellke_network begin
            β, S + I --> 2I, [threshold = Gamma(2.0, 1.0)]
            ~ Dirac(20.0), I --> R
        end
        prob = SellkeProblem(sys, [:S => 2, :I => 1, :R => 0], (0.0, 20.0), [:β => 1e200])
        sol = solve(prob, SellkeHybrid(CHVInversion()); seed = 3, maxevents = 200)
        @test sol.retcode == SciMLBase.ReturnCode.Success
        @test sol.u[end][1] == 0
    end

    @testset "R28-M4: SellkeDiscrete(:probability) preserves tiny mantissa-exponent step probabilities" begin
        rn = @reaction_network begin
            p * I / (1.0 + I), S --> I
            1.0, I --> R
        end
        sys = with_sellke(rn;
                          species = [:I => SpeciesSellkeSpec(infectivity = Dirac(1e-200))],
                          exits = [(:I => :R) => Dirac(5.0)])
        prob = SellkeProblem(sys, [:S => 5, :I => 1, :R => 0], (0.0, 2.0), [:p => 1e-150])
        sol = solve(prob, SellkeDiscrete(dt = 1.0, hazard_mode = :probability); seed = 1)
        @test sol.retcode == SciMLBase.ReturnCode.Success
        @test sol.u[end][1] == 5
    end

    @testset "R28-M5: continuum_sellke preserves N_dyn when N = 1" begin
        rn = @reaction_network begin
            (β / (S + I + R)), S + I --> 2I
            γ, I --> R
        end
        prob_n1 = SellkeProblem(rn, [:S => 0, :I => 1, :R => 0], (0.0, 2.0), [:β => 3.0, :γ => 1.0])
        res_n1 = continuum_sellke(prob_n1; dt = 0.1)
        @test isapprox(res_n1.β_eff, 3.0; rtol = 1e-12)
    end

    @testset "R28-M10: hybrid_saltation_sensitivity log-domain (a/k)*(t* - Q/hdot) avoids a/k overflow" begin
        res = hybrid_saltation_sensitivity(1.0, 1e-300, 1e200, 1.0, 1.0, 0.0, 1.0; y0 = 0.0, T = 2.0)
        @test isfinite(res.dt_star_dη)
        @test isfinite(res.dyT_dη)
    end

    @testset "R28-M11: score_function_gradient overflow-free LOO baseline on extreme opposite-sign payoffs" begin
        rn = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        # Large β = 100.0 => scores have small magnitude O(1/β) = O(0.01), so (±1e308 - b_loo) * score is FINITE
        # even though raw dvals = 1e308 - (-1e308) would overflow Float64!
        prob = SellkeProblem(rn, [:S => 5, :I => 1, :R => 0], (0.0, 0.05), [:β => 100.0, :γ => 1.0])
        est = score_function_gradient(prob, :β, sol -> (sol.u[end][1] <= 1 ? 1e308 : -1e308);
                                      n_replicates = 12, seed = 5, control_variate = true)
        @test isfinite(est.gradient)
        @test isfinite(est.se)
    end

    @testset "R28-M12: PoissonReporting & NegativeBinomialReporting preserve background Dual tangent at bg = 0" begin
        bg_d = _R28Dual(0.0, 1.0)
        sig = [1e-150]
        y = [2]
        # ρ * sig = 1e-305 (<= floatmin * 1e6, triggers subnormal log-mean fast path)
        obs_p = PoissonReporting(1e-155; background = bg_d)
        ll_p = Sellke._loglik_from_base(obs_p, sig, y)
        @test isfinite(ll_p.v)
        @test isapprox(ll_p.der, 2.0 / 1e-305; rtol = 1e-12)

        obs_nb = NegativeBinomialReporting(1e-155, 5.0; background = bg_d)
        ll_nb = Sellke._loglik_from_base(obs_nb, sig, y)
        @test isfinite(ll_nb.v)
        @test isapprox(ll_nb.der, 2.0 / 1e-305; rtol = 1e-12)

        # Complete underflow (ρ * sig = 1e-400 == 0.0) with bg = Dual(0, 1): must give +Inf, NOT NaN
        obs_nb_uf = NegativeBinomialReporting(1e-200, 5.0; background = bg_d)
        ll_nb_uf = Sellke._loglik_from_base(obs_nb_uf, [1e-200], y)
        @test isfinite(ll_nb_uf.v) && !isnan(ll_nb_uf.der) && ll_nb_uf.der > 0.0

        # Constant Dual(0.0, 0.0) when ρ * sig underflows completely to 0.0 must NOT yield NaN
        obs_p0 = PoissonReporting(_R28Dual(1e-200, 1.0); background = _R28Dual(0.0, 0.0))
        ll_p0 = Sellke._loglik_from_base(obs_p0, [1e-200], y)
        @test isfinite(ll_p0.v) && !isnan(ll_p0.der)
        @test isapprox(ll_p0.der, 2.0 / 1e-200; rtol = 1e-12)
    end

    @testset "R28-M13: rare_event_exceedance_posterior avoids Nf * (Q_m / cum_τ_s) premature overflow" begin
        res_hi = rare_event_exceedance_posterior(100, 2, Dirac(1e305), 5, Gamma(2.0, 1e-300);
                                                 n_samples = 20, seed = 1)
        @test isfinite(res_hi.prob) && 0.0 <= res_hi.prob <= 1.0
        res_lo = rare_event_exceedance_posterior(100, 2, Dirac(1e-300), 5, Gamma(2.0, 1e300);
                                                 n_samples = 20, seed = 1)
        @test isfinite(res_lo.prob) && 0.0 <= res_lo.prob <= 1.0
    end

    @testset "R28-M14: _safe_mh_log_alpha prevents catastrophic Float64 cancellation" begin
        @test Sellke._safe_mh_log_alpha(-1.0, -1e20, -1e20, -0.5, 0.0, 0.0) == -0.5
        @test Sellke._safe_mh_log_alpha(-1.0, -1e300, -1e300, -0.5, 0.0, 0.0) == -0.5
        @test Sellke._safe_mh_log_alpha(-10.0, -12.0, -2.0, -1.0, 0.5, 0.5) == 1.0
    end

    @testset "R28-L1: Discrete MultiLayer keeps unreached zero-threshold re-entrant in global heap" begin
        ml = MultiLayer(3, [(groups = [[1, 2]], β = 0.0)]; β_global = 0.5)
        rn = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
            δ, R --> S
        end
        sys = with_sellke(rn;
                          species = [:S => SpeciesSellkeSpec(susceptibility = Dirac(Inf))],
                          exits = [(:I => :R) => Dirac(1.0), (:R => :S) => Dirac(1.0)])
        prob = SellkeProblem(sys, [:S => 1, :I => 1, :R => 1], (0.0, 5.0), [:β => 1.0, :γ => 1.0, :δ => 1.0])
        sol = solve(prob, SellkeDiscrete(; dt = 0.5, contact = ml, initial_infected = [1, 2]); seed = 2)
        @test sol.retcode == SciMLBase.ReturnCode.Success
        @test all(u -> sum(u) == 3, sol.u)
    end

    @testset "R28-L2: Discrete Households does not infect zero-threshold re-entrant when β_global == 0" begin
        hh = Households([2, 2]; β_local = 0.0, β_global = 0.0)
        rn = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
            δ, R --> S
        end
        sys = with_sellke(rn;
                          species = [:S => SpeciesSellkeSpec(susceptibility = Dirac(Inf))],
                          exits = [(:I => :R) => Dirac(1.0), (:R => :S) => Dirac(1.0)])
        prob = SellkeProblem(sys, [:S => 2, :I => 1, :R => 1], (0.0, 4.0), [:β => 1.0, :γ => 1.0, :δ => 1.0])
        sol = solve(prob, SellkeDiscrete(; dt = 0.5, contact = hh, initial_infected = [1, 2]); seed = 1)
        @test sol.retcode == SciMLBase.ReturnCode.Success
        # With β_local == 0 and β_global == 0, after I recovers at t=1 and R->S at t=1..2,
        # NO secondary infection may occur even with Q == 0 (susceptibility = Dirac(Inf))!
        @test sol.u[end][1] == 4
        @test sol.u[end][2] == 0
    end

    @testset "R28-L3: JumpProcesses extension preserves Dual tangent at zero primal propensity" begin
        rn_z = @reaction_network begin
            k * S * I * (S - 1), S + I --> 2I, [only_use_rate = true]
            γ, I --> R
        end
        cf = ContinuousFlow([0.0], (dxc, xc, xd, t) -> (dxc[1] = 0.0))
        prob_z = SellkeProblem(rn_z, [:S => 5, :I => 1, :R => 0], (0.0, 1.0), [:k => 2.0, :γ => 0.5];
                               continuous_flow = cf)
        jp_z = JumpProblem(prob_z)
        r_val = jp_z.variable_jumps[1].rate([_R28Dual(1.0, 1.0), _R28Dual(1.0, 0.0), _R28Dual(0.0, 0.0), _R28Dual(0.0, 0.0)],
                                            jp_z.prob.p, 0.0)
        @test r_val.v == 0.0
        @test r_val.der == 2.0
    end

    @testset "R28-L4: _volterra_ineligible_reason rejects coincident LogNormal(μ, 0) & Dirac competing exits" begin
        rn = @reaction_network begin
            β, S + I --> 2I
            γ1, I --> R1
            γ2, I --> R2
        end
        sys = with_sellke(rn; exits = [
            (:I => :R1) => Dirac(2.0),
            (:I => :R2) => LogNormal(log(2.0), 0.0),
        ])
        prob = SellkeProblem(sys, [:S => 10, :I => 1, :R1 => 0, :R2 => 0], (0.0, 5.0), [:β => 0.2, :γ1 => 1.0, :γ2 => 1.0])
        @test !can_convert_volterra(prob)
        @test_throws ArgumentError to_volterra_flln(prob; dt = 0.5)
    end
end
