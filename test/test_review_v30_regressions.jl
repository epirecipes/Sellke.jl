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

# Local minimal Dual matching ForwardDiff 1.5.0 semantics (fields :val, :der inspected by _scale_partials_safe / _dual_has_inf)
struct _R30Dual <: Real
    val::Float64
    der::Float64
end
_R30Dual(x::Real) = _R30Dual(Float64(x), 0.0)
_R30Dual(x::_R30Dual) = x
Base.float(x::_R30Dual) = x
Base.Float64(x::_R30Dual) = x.val
Base.promote_rule(::Type{_R30Dual}, ::Type{T}) where {T <: Real} = _R30Dual
Base.convert(::Type{_R30Dual}, x::_R30Dual) = x
Base.convert(::Type{_R30Dual}, x::Real) = _R30Dual(Float64(x), 0.0)
Base.zero(::Type{_R30Dual}) = _R30Dual(0.0, 0.0)
Base.one(::Type{_R30Dual}) = _R30Dual(1.0, 0.0)
Base.iszero(x::_R30Dual) = iszero(x.val) && iszero(x.der)
Base.isfinite(x::_R30Dual) = isfinite(x.val)
Base.isinf(x::_R30Dual) = isinf(x.val)
Base.isnan(x::_R30Dual) = isnan(x.val)
Base.isinteger(x::_R30Dual) = isinteger(x.val)
Base.:(==)(a::_R30Dual, b::_R30Dual) = a.val == b.val && a.der == b.der
Base.:(==)(a::_R30Dual, b::Real) = a.val == b && iszero(a.der)
Base.:(==)(a::Real, b::_R30Dual) = a == b.val && iszero(b.der)
Base.:(<)(a::_R30Dual, b::_R30Dual) = a.val < b.val || (a.val == b.val && a.der < b.der)
Base.:(<)(a::_R30Dual, b::Real) = a < _R30Dual(b)
Base.:(<)(a::Real, b::_R30Dual) = _R30Dual(a) < b
Base.:(<=)(a::_R30Dual, b::_R30Dual) = a < b || a == b
Base.:(<=)(a::_R30Dual, b::Real) = a <= _R30Dual(b)
Base.:(<=)(a::Real, b::_R30Dual) = _R30Dual(a) <= b
Base.abs(a::_R30Dual) = a.val < 0.0 ? _R30Dual(-a.val, -a.der) : _R30Dual(a.val, a.der)
Base.:(+)(a::_R30Dual, b::_R30Dual) = _R30Dual(a.val + b.val, a.der + b.der)
Base.:(-)(a::_R30Dual) = _R30Dual(-a.val, -a.der)
Base.:(-)(a::_R30Dual, b::_R30Dual) = _R30Dual(a.val - b.val, a.der - b.der)
Base.:(*)(a::_R30Dual, b::_R30Dual) = _R30Dual(a.val * b.val, a.val * b.der + a.der * b.val)
Base.:(/)(a::_R30Dual, b::Float64) = _R30Dual(a.val / b, a.der / b)
Base.:(/)(a::_R30Dual, b::_R30Dual) = _R30Dual(a.val / b.val, (a.der * b.val - a.val * b.der) / (b.val * b.val))
Base.inv(a::_R30Dual) = _R30Dual(inv(a.val), -a.der / (a.val * a.val))
Base.sqrt(a::_R30Dual) = _R30Dual(sqrt(a.val), a.der / (2.0 * sqrt(a.val)))
Base.exp(a::_R30Dual) = (e = exp(a.val); _R30Dual(e, e * a.der))
Base.expm1(a::_R30Dual) = _R30Dual(expm1(a.val), exp(a.val) * a.der)
Base.log(a::_R30Dual) = _R30Dual(log(a.val), a.der * inv(a.val))
Base.log1p(a::_R30Dual) = _R30Dual(log1p(a.val), a.der / (1.0 + a.val))
Base.ldexp(a::_R30Dual, e::Integer) = _R30Dual(ldexp(a.val, e), ldexp(a.der, e))
SpecialFunctions.loggamma(x::_R30Dual) = _R30Dual(SpecialFunctions.loggamma(x.val), SpecialFunctions.digamma(x.val) * x.der)
SpecialFunctions.digamma(x::_R30Dual) = _R30Dual(SpecialFunctions.digamma(x.val), SpecialFunctions.trigamma(x.val) * x.der)
SpecialFunctions.erfc(x::_R30Dual) = _R30Dual(SpecialFunctions.erfc(x.val), -(2.0 / sqrt(π)) * exp(-x.val * x.val) * x.der)
Sellke._primal_f64(x::_R30Dual) = x.val
Sellke._primal_val(x::_R30Dual) = x.val

struct _R30MixedFallback <: ContinuousUnivariateDistribution
    inner::UnivariateDistribution
end
Distributions.cdf(d::_R30MixedFallback, x::Real) = Sellke._safe_cdf(d.inner, Float64(x))
Distributions.ccdf(d::_R30MixedFallback, x::Real) = Sellke._safe_ccdf(d.inner, Float64(x))
Distributions.logccdf(d::_R30MixedFallback, x::Real) = Sellke._safe_logccdf(d.inner, Float64(x))
Distributions.quantile(d::_R30MixedFallback, q::Real) = Sellke._safe_quantile(d.inner, Float64(q))
Distributions.minimum(d::_R30MixedFallback) = Distributions.minimum(d.inner)
Distributions.maximum(d::_R30MixedFallback) = Distributions.maximum(d.inner)
Sellke._dist_has_atoms(d::_R30MixedFallback) = true
Sellke._atom_prob_comp(d::_R30MixedFallback, t::Float64) = Sellke._atom_prob_comp(d.inner, t)
Sellke._surv_inclusive_comp(d::_R30MixedFallback, t::Float64) = Sellke._surv_inclusive_comp(d.inner, t)

@testset "Round 30 Regression Fixes" begin
    @testset "R30-C1: _NetAutoEvent 9-arg constructor preserves raw_time on partial final discrete step" begin
        # Network SIR with deterministic dwell 0.35 on tspan (0.0, 0.5) and dt = 1.0 (partial final step 0.5)
        rn = @sellke_network begin
            β, S + I --> 2I
            ~ Dirac(0.35), I --> R
        end
        g = Graphs.complete_graph(5)
        for topo in (NetworkContact(g), Households([2, 3]; β_global = 0.1, β_local = 1.0))
            prob = SellkeProblem(rn, [:S => 4, :I => 1, :R => 0], (0.0, 0.5), [:β => 0.0];
                                 contact = topo)
            sol = solve(prob, SellkeDiscrete(1.0); seed = 7)
            @test sol.retcode == ReturnCode.Success
            # Initial infected exits at raw_time = 0.35 <= t_end = 0.5 even though dt = 1.0 quantized time to 1.0!
            @test sol.u[end][2] == 0
            @test sol.u[end][3] == 1
        end
        # Also verify 9-arg constructor sets raw_time (not enter_time)
        ev = Sellke._NetAutoEvent(1.0, 1, 1, 2, 1, 1, 1, 1.0, 0.35)
        @test ev.raw_time == 0.35
        @test ev.enter_time == -Inf
    end

    @testset "R30-C2: SellkeDiscrete Households does not hang on underflowed Q or 1-ULP sum tie" begin
        rn = @sellke_network begin
            @species S(t) [susceptibility = Dirac(1e-320)] I(t) R(t)
            β, S + I --> 2I
            γ, I --> R
        end
        hh = Households([3, 3]; β_global = 0.5, β_local = 1.0)
        prob = SellkeProblem(rn, [:S => 5, :I => 1, :R => 0], (0.0, 5.0), [:β => 1.0, :γ => 0.2];
                             contact = hh)
        sol = solve(prob, SellkeDiscrete(0.5); seed = 11)
        @test sol.retcode == ReturnCode.Success
        # Underflowed susceptibility 1e-320 yields effective threshold Inf => zero secondary infections, no hang
        @test sol.u[end][1] == 5
    end

    @testset "R30-H1: Zero-dwell exits preempt positive-dwell ties across Individual, Network & OrderStat" begin
        # Two compartments E1 (positive dwell 1.0) and E2 (zero dwell Dirac(0.0)):
        # E1 exits to E2 at t = 1.0, E2 must immediately exit to R at t = 1.0 before any later-queued tie
        rn = @sellke_network begin
            β, S + I --> E1 + I
            ~ Dirac(1.0), E1 --> E2
            ~ Dirac(0.0), E2 --> R
            ~ Dirac(1.0), I --> R
        end
        prob = SellkeProblem(rn, [:S => 0, :E1 => 1, :E2 => 0, :I => 1, :R => 0], (0.0, 1.5),
                             [:β => 0.0])
        for alg in (SellkeIndividual(), SellkeOrderStat())
            sol = solve(prob, alg; seed = 3)
            @test sol.retcode == ReturnCode.Success
            @test sol.u[end][2] == 0
            @test sol.u[end][3] == 0
            @test sol.u[end][4] == 0
            @test sol.u[end][5] == 2
        end
        # Directly check heap comparator priority: zero-dwell (time <= enter_time) beats positive-dwell at equal time
        e_pos = Sellke._AutoEvent(1.0, 1, UInt64(1), 1, 2, 1, 1, 1.0, 0.0)
        e_zero = Sellke._AutoEvent(1.0, 2, UInt64(2), 2, 3, 2, 2, 1.0, 1.0)
        @test e_zero < e_pos
        @test !(e_pos < e_zero)
        ne_pos = Sellke._NetAutoEvent(1.0, 1, 1, 2, 1, 1, 1, 1.0, 1.0, 0.0)
        ne_zero = Sellke._NetAutoEvent(1.0, 2, 2, 3, 2, 2, 2, 1.0, 1.0, 1.0)
        @test ne_zero < ne_pos
        @test !(ne_pos < ne_zero)
    end

    @testset "R30-H2: SellkeNetwork and SellkeDiscrete waning route underflowed/base-absorbed Q to Inf" begin
        rn = @sellke_network begin
            @species S(t) [susceptibility = Dirac(1e-320)] I(t) R(t)
            β, S + I --> 2I
            γ, I --> R
        end
        g = Graphs.complete_graph(6)
        prob = SellkeProblem(rn, [:S => 5, :I => 1, :R => 0], (0.0, 5.0), [:β => 1.0, :γ => 0.2])
        sol = solve(prob, SellkeNetwork(NetworkContact(g)); seed = 5)
        @test sol.retcode == ReturnCode.Success
        @test sol.u[end][1] == 5
        @test Sellke._safe_q_threshold(1e-320, 1e10) == Inf
        @test Sellke._safe_q_threshold(1e-20, 1.0, 10.0) == Inf
    end

    @testset "R30-H3: Gamma/Erlang (k > 51) deep tail _safe_logccdf and Poisson (k > 50) _safe_logcdf" begin
        lc_g = Sellke._safe_logccdf(Gamma(100.0, 1.0), 1200.0)
        @test isfinite(lc_g) && lc_g < -700.0
        eh_g = effective_hazard(MultiHitThreshold(Gamma(100.0, 1.0)), 1200.0)
        @test isfinite(eh_g) && eh_g > 0.0
        lc_p = Sellke._safe_logcdf(Poisson(1000.0), 60.0)
        @test isfinite(lc_p) && lc_p < -700.0
        lc_ps = Sellke._safe_logcdf_strict(Poisson(1000.0), 61.0)
        @test isfinite(lc_ps) && isapprox(lc_ps, lc_p; rtol = 1e-12)
    end

    @testset "R30-H4 & R30-H5: Dual-safe _is_atom_at_ad(Censored) and _dist_has_atoms / _atom_prob_comp" begin
        θd = _R30Dual(1.0, 1.0)
        dc = censored(Exponential(θd), 0.5, 2.0)
        @test Sellke._is_atom_at_ad(dc, 0.5) == true
        @test Sellke._is_atom_at_ad(dc, 1.0) == false
        @test Sellke._is_atom_at_ad(dc, 2.0) == true
        dln = LogNormal(_R30Dual(0.0, 0.0), _R30Dual(0.5, 1.0))
        @test Sellke._dist_has_atoms(dln) == false
        @test Sellke._dist_has_continuous_part(dln) == true
        @test Sellke._atom_prob_comp(dln, 1.0) == 0.0
    end

    @testset "R30-H6, R30-H7, R30-H8, R30-M1, R30-M2: MultiHitThreshold AD & subnormal safety" begin
        # R30-H6: survival_laplace at H = 0 with tiny θ (α = 1) and α < 1 (no 0 * Inf = NaN)
        r_g1 = survival_laplace(MultiHitThreshold(Gamma(1.0, _R30Dual(1e-320, 1.0))), _R30Dual(0.0, 0.0))
        @test r_g1.val == 1.0 && !isnan(r_g1.der) && r_g1.der == 0.0
        r_g05 = survival_laplace(MultiHitThreshold(Gamma(_R30Dual(0.5, 1.0), 1.0)), _R30Dual(0.0, 0.0))
        @test r_g05.val == 1.0 && !isnan(r_g05.der) && r_g05.der == 0.0
        r_w2 = effective_hazard(MultiHitThreshold(Weibull(2.0, _R30Dual(1e-200, 1.0))), _R30Dual(0.0, 0.0))
        @test r_w2.val == 0.0 && !isnan(r_w2.der) && r_w2.der == 0.0
        r_exp = effective_hazard(MultiHitThreshold(Exponential(_R30Dual(1e-200, 1.0))), 1.0)
        @test isfinite(r_exp.val) && !isnan(r_exp.der)

        # R30-H7: underflowed z = H / θ preserves exact -pdf derivative
        r_u = survival_laplace(MultiHitThreshold(Gamma(0.5, 1e30)), _R30Dual(1e-300, 1.0))
        exp_u = -exp(-0.5 * (log(1e-300) + log(1e30)) - loggamma(0.5))
        @test isfinite(r_u.der) && isapprox(r_u.der, exp_u; rtol = 1e-12)
        r_lc = Sellke._logccdf_ad(Gamma(0.5, 1e30), _R30Dual(1e-300, 1.0))
        @test isfinite(r_lc.der) && isapprox(r_lc.der, exp_u; rtol = 1e-12)

        # R30-H8: subnormal _safe_log_ad, _logpdf_ad(Gamma) z == Inf for k <= 100, remaining_susceptibility_var(Gamma) at 1e-200
        sl_sub = Sellke._safe_log_ad(_R30Dual(1e-310, 0.0))
        @test isfinite(sl_sub.val) && sl_sub.der == 0.0
        lp_inf = Sellke._logpdf_ad(Gamma(2.0, 1e-200), _R30Dual(1e200, 1.0))
        @test lp_inf.val == -Inf && !isnan(lp_inf.der)
        rv_200 = remaining_susceptibility_var(MultiHitThreshold(Gamma(0.5, 1e-200)), _R30Dual(1e-200, 1.0))
        @test rv_200.val == Inf && !isnan(rv_200.der)

        # R30-M1: remaining_susceptibility_var at α = Dual(1.0, 1.0) overflow
        for D in (Weibull, Gamma)
            rv_m1 = remaining_susceptibility_var(MultiHitThreshold(D(_R30Dual(1.0, 1.0), 1e-200)), 1e-200)
            @test rv_m1.val == 0.0 && rv_m1.der == -Inf
        end

        # R30-M2: LogNormal survival_laplace at H=0 and Gamma(2,1) survival_laplace_deriv at H=0
        sl_ln = survival_laplace(MultiHitThreshold(LogNormal(0.0, 1.0)), _R30Dual(0.0, 1.0))
        @test sl_ln.val == 1.0 && sl_ln.der == 0.0
        sd_g2 = survival_laplace_deriv(MultiHitThreshold(Gamma(2.0, 1.0)), _R30Dual(0.0, 1.0))
        @test sd_g2.val == 0.0 && isapprox(sd_g2.der, -1.0; atol = 1e-14)
    end

    @testset "R30-M3: dwell_laplace(LocationScale) avoids Inf * tiny false Inf" begin
        v1 = dwell_laplace(LocationScale(720.0, 1.0, Dirac(-720.0)), -1.0)
        @test isfinite(v1) && isapprox(v1, 1.0; rtol = 1e-12)
        v2 = dwell_laplace(LocationScale(720.0, 1.0, Dirac(-700.0)), -1.0)
        @test isfinite(v2) && isapprox(v2, exp(20.0); rtol = 1e-12)
    end

    @testset "R30-M4: _logpmf_negbin_logmean avoids (+Inf)+(-Inf) NaN on infinite lμ partial" begin
        lμ_inf = _R30Dual(-2.0, Inf)
        res = Sellke._logpmf_negbin_logmean(5, lμ_inf, 2.0)
        @test isfinite(res.val) && !isnan(res.der)
    end

    @testset "R30-M5: _safe_mean_sd handles subnormals, NaN, Inf, and huge opposite-sign values" begin
        μ1, s1 = Sellke._safe_mean_sd([1e-320, 2e-320])
        @test isfinite(μ1) && isfinite(s1) && s1 > 0.0
        μ2, s2 = Sellke._safe_mean_sd([NaN, 1.0])
        @test isnan(μ2) && isnan(s2)
        μ3, s3 = Sellke._safe_mean_sd([Inf, 1.0])
        @test isinf(μ3) && isnan(s3)
        μ4, s4 = Sellke._safe_mean_sd([-1.5e308, 1.5e308, 1.5e308])
        @test isfinite(μ4) && isfinite(s4) && isapprox(s4, sqrt(3.0) * 1.0e308; rtol = 1e-12)
    end

    @testset "R30-M6: SellkeDiscrete ogh/ov_global_heap does not drop reached nodes on tied log-keys" begin
        rn = @sellke_network begin
            @species S(t) I(t) R(t)
            β, S + I --> 2I
            γ, I --> R
        end
        hh = Households([4, 4]; β_global = 0.5, β_local = 1.0)
        prob = SellkeProblem(rn, [:S => 7, :I => 1, :R => 0], (0.0, 10.0), [:β => 2.0, :γ => 0.1];
                             contact = hh)
        sol = solve(prob, SellkeDiscrete(0.5); seed = 42)
        @test sol.retcode == ReturnCode.Success
        @test sum(sol.u[end]) == 8
    end

    @testset "R30-M7: discrete_weak_derivative_gradient fallback never picks zero-weight step K" begin
        res = discrete_weak_derivative_gradient(20, 2, 0.3, 0.5, 10; param = :β, dt = 0.5,
                                                f = st -> Float64(st[3]), n_replicates = 200, seed = 9)
        @test isfinite(res.gradient) && isfinite(res.se)
        res_g = discrete_weak_derivative_gradient(20, 2, 0.3, 0.5, 10; param = :γ, dt = 0.5,
                                                  f = st -> Float64(st[3]), n_replicates = 200, seed = 9)
        @test isfinite(res_g.gradient) && isfinite(res_g.se)
    end

    @testset "R30-M8: waning_endemic_equilibrium scales to ultra-slow and ultra-fast waning" begin
        # Ultra-slow waning ω = 1e-14 (w_scale = 1e14 >> old win_cap = 1e12)
        eq_slow = waning_endemic_equilibrium(3.0, Exponential(1.0), ExponentialWaning(1e-14; max_sus = 1.0))
        @test eq_slow.endemic
        @test isfinite(eq_slow.mean_wait_R) && eq_slow.mean_wait_R > 1e6
        # Ultra-fast timescale μ_τ = 1e-8, ω = 1e8, R0 = 3.0 -> identical I_star as μ_τ = 1.0, ω = 1.0!
        eq_unit = waning_endemic_equilibrium(3.0, Exponential(1.0), ExponentialWaning(1.0; max_sus = 1.0))
        eq_fast = waning_endemic_equilibrium(3.0e8, Exponential(1e-8), ExponentialWaning(1e8; max_sus = 1.0))
        @test isapprox(eq_fast.I_star, eq_unit.I_star; rtol = 1e-5)
    end

    @testset "R30-M9: to_volterra_fclt uses per-capita hazard for Binomial variance damping" begin
        # Frequency-dependent SIR where ∂h/∂S < 0 (J_raw[S,S] < h_base)
        rn = @reaction_network begin
            β / (S + I + R), S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 900, :I => 100, :R => 0], (0.0, 1.0), [:β => 20.0, :γ => 1.0])
        fclt = to_volterra_fclt(prob; dt = 0.25, n_paths = 200, seed = 13)
        @test all(isfinite, fclt.paths)
    end

    @testset "R30-M10: _prior_interval_mass_and_sample handles atoms when cdf_lo_left > 0.5" begin
        # Custom ContinuousUnivariateDistribution with atoms at 0.5 (0.6), 1.0 (0.1), Uniform(1,2) (0.2), 2.0 (0.1)
        # hitting the generic `else` branch of _prior_interval_mass_and_sample on half-open [1.0, 2.0)
        d = let
            base = MixtureModel(ContinuousUnivariateDistribution[
                LogNormal(log(0.5), 0.0), LogNormal(log(1.0), 0.0), Uniform(1.0, 2.0), LogNormal(log(2.0), 0.0)
            ], [0.6, 0.1, 0.2, 0.1])
            truncated(base, 0.0, 3.0)
        end
        # Also test direct fallback branch via a wrapper dist (non-MixtureModel, non-Truncated)
        d_mix = MixtureModel(ContinuousUnivariateDistribution[
            LogNormal(log(0.5), 0.0), LogNormal(log(1.0), 0.0), Uniform(1.0, 2.0), LogNormal(log(2.0), 0.0)
        ], [0.6, 0.1, 0.2, 0.1])
        for dist_test in (d_mix, d, _R30MixedFallback(d_mix))
            rng = Random.Xoshiro(17)
            samples = Float64[]
            p_rep = 0.0
            for _ in 1:4000
                p_win, x = Sellke._prior_interval_mass_and_sample(dist_test, 1.0, 2.0, rand(rng))
                p_rep = p_win
                push!(samples, x)
            end
            # Half-open [1.0, 2.0): mass = 0.1 (atom at 1.0) + 0.2 (Uniform(1, 2)) = 0.3; atom at 2.0 excluded!
            @test isapprox(p_rep, 0.3; atol = 1e-12)
            @test isapprox(count(==(1.0), samples) / length(samples), 1.0 / 3.0; atol = 0.03)
            @test count(==(2.0), samples) == 0
            @test isapprox(count(x -> 1.0 < x < 2.0, samples) / length(samples), 2.0 / 3.0; atol = 0.03)
        end
    end

    @testset "R30-M11: classify filters zero-weight MixtureModel components in dwell support check" begin
        # Cycle I1 -> I2 -> I1 where both transitions have zero-weight Dirac(0.0) and weight-1 Dirac(2.0)
        # Must NOT be flagged as a zero-dwell cycle (support lo is 2.0 > 0) and should still reject L1.7 cycle!
        rn = @sellke_network begin
            β, S + I1 --> 2I1
            ~ MixtureModel([Dirac(0.0), Dirac(2.0)], [0.0, 1.0]), I1 --> I2
            ~ MixtureModel([Dirac(0.0), Dirac(2.0)], [0.0, 1.0]), I2 --> I1
        end
        prob = SellkeProblem(rn, [:S => 5, :I1 => 1, :I2 => 0], (0.0, 5.0), [:β => 0.1])
        # A closed infectious cycle without recovery must NOT qualify for Level 1 exact final-size shortcut
        @test prob.report.level1 === nothing
    end

    @testset "R30-M12: Thread-safe remake / _validate_u0_vec under concurrent tasks" begin
        rn = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 95, :I => 5, :R => 0], (0.0, 5.0), [:β => 0.01, :γ => 0.2])
        ok = Threads.Atomic{Int}(0)
        Threads.@threads for k in 1:16
            p2 = remake(prob; u0 = [:S => 90 + k, :I => 5, :R => 0], p = [:β => 0.005 + 0.001 * k])
            sol = solve(p2, SellkeOrderStat(); seed = k)
            sol.retcode == ReturnCode.Success && Threads.atomic_add!(ok, 1)
        end
        @test ok[] == 16
    end

    @testset "R30-L1: ReproductiveNumbers extension rejects @susceptibility waning kernels" begin
        rn = @sellke_network begin
            @susceptibility R(a) = 1.0 - exp(-0.1 * a)
            β, S + I --> 2I
            γ, I --> R
            β, R + I --> 2I
        end
        prob = SellkeProblem(rn, [:S => 99, :I => 1, :R => 0], (0.0, 10.0), [:β => 0.01, :γ => 0.2])
        @test Sellke._has_susceptibility_kernels(prob.report.structural.adapted) == true
        ext_src = read(joinpath(@__DIR__, "..", "ext", "SellkeReproductiveNumbersExt.jl"), String)
        @test occursin("Sellke._has_susceptibility_kernels(ad)", ext_src)
    end

    @testset "R30-L2: diagnose_frailty_vs_multihit is scale-invariant under H rescaling" begin
        H_unit = collect(range(0.0, 2.0; length = 21))
        m = MultiHitThreshold(Gamma(3.0, 1.0))
        S_unit = [survival_laplace(m, h) for h in H_unit]
        r_unit = diagnose_frailty_vs_multihit(H_unit, S_unit)
        # Rescale H by 1e6 -> heff shrinks by 1e-6; must still classify identically!
        r_big = diagnose_frailty_vs_multihit(H_unit .* 1e6, S_unit)
        @test r_unit.classification == :multihit_violation
        @test r_big.classification == :multihit_violation
    end

    @testset "R30-L3: hybrid_saltation_sensitivity handles η * a overflow without NaN" begin
        r = hybrid_saltation_sensitivity(1e200, 0.0, 1.0, 1e200, 1.0, 0.0, 1.0; y0 = 0.0, T = 2.0)
        @test r.crossed == true
        @test isfinite(r.t_star)
        @test isfinite(r.y_minus)
        @test !isnan(r.dt_star_dη) && !isnan(r.dyT_dη)
    end

    @testset "R30-L4: AgeDensity(f) does not cache stale values when closure reads mutable state" begin
        rn = @sellke_network begin
            β, S + I --> 2I
            ~ Dirac(10.0), I --> R
        end
        lo_ref = Ref(0.0)
        hi_ref = Ref(0.5)
        ic = AgeDensity(a -> (lo_ref[] <= a <= hi_ref[]) ? 1.0 : 0.0; max_age = 10.0)
        prob = SellkeProblem(rn, [:S => 0, :I => 10, :R => 0], (0.0, 5.0), [:β => 0.0];
                             initial_condition = ic)
        sol1 = solve(prob, SellkeIndividual(); seed = 1)
        @test sol1.u[end][2] == 10 # ages in [0, 0.5] => residual dwell in [9.5, 10.0] > 5.0
        lo_ref[] = 9.0
        hi_ref[] = 9.9
        sol2 = solve(prob, SellkeIndividual(); seed = 2)
        @test sol2.u[end][2] == 0  # ages in [9.0, 9.9] => residual dwell in [0.1, 1.0] < 5.0
    end
end
