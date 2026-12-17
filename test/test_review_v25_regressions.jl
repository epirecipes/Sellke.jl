using Test
using Sellke
using Distributions
using Catalyst
using Graphs
using SciMLBase
using SpecialFunctions
using Random

# Local minimal Dual matching ForwardDiff 1.5.0 semantics
struct _R25Dual <: Real
    v::Float64
    d::Float64
end
_R25Dual(x::Real) = _R25Dual(Float64(x), 0.0)
_R25Dual(x::_R25Dual) = x
Base.float(x::_R25Dual) = x
Base.Float64(x::_R25Dual) = x.v
Base.promote_rule(::Type{_R25Dual}, ::Type{T}) where {T <: Real} = _R25Dual
Base.convert(::Type{_R25Dual}, x::_R25Dual) = x
Base.convert(::Type{_R25Dual}, x::Real) = _R25Dual(Float64(x), 0.0)
Base.zero(::Type{_R25Dual}) = _R25Dual(0.0, 0.0)
Base.one(::Type{_R25Dual}) = _R25Dual(1.0, 0.0)
Base.iszero(x::_R25Dual) = iszero(x.v) && iszero(x.d)
Base.isfinite(x::_R25Dual) = isfinite(x.v)
Base.isinf(x::_R25Dual) = isinf(x.v)
Base.isnan(x::_R25Dual) = isnan(x.v)
Base.isinteger(x::_R25Dual) = isinteger(x.v)
Base.:(==)(a::_R25Dual, b::_R25Dual) = a.v == b.v && a.d == b.d
Base.:(==)(a::_R25Dual, b::Real) = a.v == b && iszero(a.d)
Base.:(==)(a::Real, b::_R25Dual) = a == b.v && iszero(b.d)
Base.:(<)(a::_R25Dual, b::_R25Dual) = a.v < b.v || (a.v == b.v && a.d < b.d)
Base.:(<)(a::_R25Dual, b::Real) = a < _R25Dual(b)
Base.:(<)(a::Real, b::_R25Dual) = _R25Dual(a) < b
Base.:(<=)(a::_R25Dual, b::_R25Dual) = a < b || a == b
Base.:(<=)(a::_R25Dual, b::Real) = a <= _R25Dual(b)
Base.:(<=)(a::Real, b::_R25Dual) = _R25Dual(a) <= b
Base.abs(a::_R25Dual) = a.v < 0.0 ? _R25Dual(-a.v, -a.d) : _R25Dual(a.v, a.d)
Base.:(+)(a::_R25Dual, b::_R25Dual) = _R25Dual(a.v + b.v, a.d + b.d)
Base.:(-)(a::_R25Dual) = _R25Dual(-a.v, -a.d)
Base.:(-)(a::_R25Dual, b::_R25Dual) = _R25Dual(a.v - b.v, a.d - b.d)
Base.:(*)(a::_R25Dual, b::_R25Dual) = _R25Dual(a.v * b.v, a.v * b.d + a.d * b.v)
Base.:(/)(a::_R25Dual, b::_R25Dual) = _R25Dual(a.v / b.v, (a.d * b.v - a.v * b.d) / (b.v * b.v))
Base.inv(a::_R25Dual) = _R25Dual(inv(a.v), -a.d / (a.v * a.v))
Base.sqrt(a::_R25Dual) = _R25Dual(sqrt(a.v), a.d / (2.0 * sqrt(a.v)))
Base.exp(a::_R25Dual) = (e = exp(a.v); _R25Dual(e, e * a.d))
Base.expm1(a::_R25Dual) = _R25Dual(expm1(a.v), exp(a.v) * a.d)
Base.log(a::_R25Dual) = _R25Dual(log(a.v), a.d / a.v)
Base.log1p(a::_R25Dual) = _R25Dual(log1p(a.v), a.d / (1.0 + a.v))
Base.:(^)(a::_R25Dual, b::_R25Dual) = exp(b * log(a))
Base.:(^)(a::_R25Dual, n::Integer) = _R25Dual(a.v^n, n * a.v^(n - 1) * a.d)
Base.ldexp(a::_R25Dual, e::Integer) = _R25Dual(ldexp(a.v, e), ldexp(a.d, e))
SpecialFunctions.loggamma(x::_R25Dual) = _R25Dual(SpecialFunctions.loggamma(x.v), SpecialFunctions.digamma(x.v) * x.d)
Sellke._primal_f64(x::_R25Dual) = x.v
Sellke._primal_val(x::_R25Dual) = x.v

@testset "Round 25 Regressions" begin

    # -----------------------------------------------------------------------
    # Batch 1: Core Mantissa-Exponent Helpers, Slice A, & Slice B Solvers
    # -----------------------------------------------------------------------
    @testset "R25-C1: _lr_me_* normalize unnormalized operands and handle Inf/NaN" begin
        v, e = Sellke._lr_me_add(0.75, 1, 1.0, 0) # 1.5 + 1.0 = 2.5
        @test isapprox(ldexp(v, e), 2.5; rtol = 1e-15)
        v2, e2 = Sellke._lr_me_add(1.0, 0, 100.0, 0)
        @test isapprox(ldexp(v2, e2), 101.0; rtol = 1e-15)

        vs, es = Sellke._lr_me_sub_nonneg(1.0, 0, 0.75, 0) # 1.0 - 0.75 = 0.25
        @test isapprox(ldexp(vs, es), 0.25; rtol = 1e-15)
        vs2, es2 = Sellke._lr_me_sub_nonneg(0.5, 2, 1.5, 0) # 2.0 - 1.5 = 0.5
        @test isapprox(ldexp(vs2, es2), 0.5; rtol = 1e-15)
        vs3, es3 = Sellke._lr_me_sub_nonneg(0.75, 1, 2.0, 0) # max(1.5 - 2.0, 0) = 0
        @test vs3 == 0.0 && es3 == 0

        @test Sellke._lr_me_gt(10.0, 0, 0.75, 1) # 10 > 1.5
        @test !Sellke._lr_me_gt(0.25, 0, 0.5, 0)
        @test Sellke._lr_me_ge_f64(10.0, 0, 9.5)
        @test !Sellke._lr_me_ge_f64(0.25, 0, 0.5)
        @test !Sellke._lr_me_small_ratio(1.0, 0, 0.5, 1) # 1.0 / 1.0 = 1.0, NOT small
        @test Sellke._lr_me_small_ratio(1e-15, 0, 1.0, 0)

        # Inf / NaN guards never throw InexactError
        vi, ei = Sellke._lr_me_norm(Inf, 5)
        @test isinf(vi) && ei == 0
        vn, en = Sellke._lr_me_norm(NaN, 5)
        @test isnan(vn) && en == 0
        @test isinf(Sellke._lr_me_add(Inf, 0, 1.0, 0)[1])
        @test isinf(Sellke._lr_me_mul(Inf, 0, 2.0, 0)[1])
    end

    @testset "R25-M11: build_epn(::MultiLayer) independent layer draws on overlapping groups" begin
        ml = MultiLayer(4, [(groups = [[1, 2], [1, 2]], β = 1.0)])
        epn = build_epn(ml, Exponential(1.0); β = 1.0, noise = SellkeNoise(2501, 1))
        @test epn isa EpidemicPercolationNetwork
        @test epn.N == 4
        # Compare empirical edge rate for 2 identical overlapping groups vs 1 group over 200 seeds:
        # Independent draws across g_idx give strictly higher P(edge) than a single group
        has_edge12(e) = 2 in e.out_nbr[e.out_ptr[1]:(e.out_ptr[2] - 1)]
        cnt_two = count(s -> has_edge12(build_epn(ml, Dirac(1.0); β = 0.5, noise = SellkeNoise(s, 1))), 1:200)
        ml_one = MultiLayer(4, [(groups = [[1, 2]], β = 1.0)])
        cnt_one = count(s -> has_edge12(build_epn(ml_one, Dirac(1.0); β = 0.5, noise = SellkeNoise(s, 1))), 1:200)
        @test cnt_two > cnt_one
    end

    @testset "R25-H3 / R25-M1 / R25-M2 / R25-M3 / R25-M13: waning.jl numerical boundaries" begin
        @test ExponentialWaning(1e-300)(Inf) == 1.0
        @test ExponentialWaning(1e-320)(Inf) == 1.0
        @test ExponentialWaning(1e-300; max_sus = 0.7)(Inf) == 0.7
        @test DelayedExponentialWaning(1.0, 1e-300)(Inf) == 1.0
        @test DelayedExponentialWaning(1.0, 0.5)(1.0 + 1e-12) > 0.0
        @test isapprox(DelayedExponentialWaning(1.0, 0.5)(1.0 + 1e-12), 0.5e-12; rtol = 1e-3)
        span_sub = Sellke._exp_waning_span(1e200, 1e-300, 1e-100, 2e-100)
        @test span_sub > 0.0 && isfinite(span_sub)
        @test isapprox(span_sub, 1.5e-300; rtol = 1e-12)
        hw = HillWaning(1.0, 2.0)
        @test isapprox(hw(1.0 + 1e-14), 0.5 + 0.5e-14; rtol = 1e-12)
        res_w = simulate_waning(20, 2, 2.0, Exponential(1.0), ExponentialWaning(1e200), (0.0, 5.0);
                                waning_rate_dist = Dirac(1e200), noise = SellkeNoise(2502, 1))
        @test all(isfinite, res_w.S_naive) && all(isfinite, res_w.I) && all(isfinite, res_w.R_waning)
    end

    @testset "R25-H1 / R25-M12: discrete_methods.jl extreme h and opposite-sign boundary loss" begin
        @test Sellke._dm_me_exp_prod(1.0, 1.0, 1e20) == (0.0, 0)
        @test Sellke._dm_me_exp_prod(1.0, 1.0, 1e300) == (0.0, 0)
        @test Sellke._dm_me_exp_prod(1.0, 1.0, 3000.0) == (0.0, 0)
        mv, me = Sellke._dm_me_exp_prod(2.0, 3.0, 1.0)
        @test isapprox(ldexp(mv, me), 6.0 * exp(-1.0); rtol = 1e-14)
        # R25-M12: opposite-sign extreme loss does not overflow (L+ - L-)
        res_bg = discrete_boundary_gradient([0.5], [1e-10], [1e308, -1e308])
        @test isfinite(res_bg.gradient)
        @test isapprox(res_bg.gradient, 2e298; rtol = 1e-12)
    end

    @testset "R25-M6: qmc_ensemble SE overflow protection" begin
        rn = @reaction_network begin
            β / 10, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 8, :I => 2, :R => 0], (0.0, 5.0), [:β => 0.5, :γ => 0.2])
        res = qmc_ensemble(prob, sol -> (sol.u[end][3] > 3 ? 1e308 : -1e308), 8;
                           n_shifts = 2, seed = 2504)
        @test isfinite(res.mean) && isfinite(res.se) && res.se >= 0.0
    end

    @testset "R25-M4 / R25-M5: convert.jl multi_branch_chains log weights & Dual ODE RHS" begin
        # R25-M4: High-order Erlang multi-branch chain with equilibrium IC does not overflow weights
        rn_mb = @reaction_network begin
            β / 20, S + I --> 2I
            γ1, I --> R1
            γ2, I --> R2
        end
        bs = BranchSpec(:I, [:b1, :b2], Union{Symbol, Nothing}[:R1, :R2],
                        Any[_ -> 0.5, _ -> 0.5],
                        Any[_ -> Erlang(50, 0.1), _ -> Erlang(50, 0.1)],
                        Symbol[], "mb_erlang50")
        rn_mb_s = with_sellke(rn_mb; branches = [bs])
        prob_mb = SellkeProblem(rn_mb_s, [:S => 18, :I => 2, :R1 => 0, :R2 => 0], (0.0, 5.0),
                                [:β => 0.5, :γ1 => 0.1, :γ2 => 0.1];
                                initial_condition = :equilibrium)
        ode_mb = to_ode_problem(prob_mb; expand_erlang = true, max_stages = 100)
        @test ode_mb !== nothing && all(isfinite, ode_mb.u0) && isapprox(sum(ode_mb.u0), 20.0; rtol = 1e-12)
        # R25-M5: _coupled_ode_rhs! accepts Dual state without InexactError
        rn_sir = @reaction_network begin
            β / 10, S + I --> 2I
            γ, I --> R
        end
        prob_sir = SellkeProblem(rn_sir, [:S => 8, :I => 2, :R => 0], (0.0, 5.0), [:β => 0.5, :γ => 0.2])
        ode_sir = to_ode_problem(prob_sir)
        du = [_R25Dual(0.0, 0.0) for _ in 1:length(ode_sir.u0)]
        u_d = [_R25Dual(Float64(x), 1.0) for x in ode_sir.u0]
        ode_sir.f(du, u_d, ode_sir.p, _R25Dual(0.5, 0.0))
        @test all(x -> isfinite(x.v) && isfinite(x.d), du)
    end

    @testset "R25-H6: SpatialKernel cell width rounding at huge coordinate spans" begin
        # coords is d x N (2 x 3)
        coords = [0.0 1e16 1.0; 0.0 0.0 0.0]
        sk = SpatialKernel(coords, d -> d <= 1.5 ? 1.0 : 0.0; cutoff = 1.5)
        @test sk.cutoff == 1.5
        @test any(p -> first(p) == 3, sk.network.out_neighbors[1])
        @test any(p -> first(p) == 1, sk.network.out_neighbors[3])
    end

    @testset "R25-L1: sol[1:2] integer-vector indexing returns state vectors" begin
        rn = @reaction_network begin
            β / 10, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 8, :I => 2, :R => 0], (0.0, 10.0), [:β => 0.8, :γ => 0.2])
        sol = solve(prob, SellkeIndividual(); seed = 2506)
        @test length(sol.t) >= 2
        @test sol[1:2] == sol.u[1:2]
        @test sol[[1, length(sol.t)]] == [sol.u[1], sol.u[end]]
    end

    @testset "R25-M7: beta_interval and rao_blackwell_posterior reject embedded @interventions" begin
        rn = @reaction_network begin
            β / 20, S + I --> 2I
            γ, I --> R
        end
        iv = InterventionProgram([scale_param(:β, 0.2; during = TimeSpan(2.0, Inf))])
        rn_iv = set_sellke_metadata(rn, SellkeSystemMetadata(; interventions = iv))
        u0 = [:S => 18, :I => 2, :R => 0]
        p = [:β => 0.5, :γ => 0.2]
        @test_throws ArgumentError beta_interval(rn_iv, u0, p, 5, SellkeNoise(2507, 1))
        @test_throws ArgumentError rao_blackwell_posterior(rn_iv, u0, p, 5, Uniform(0.1, 2.0), 10; seed = 2507)
    end

    @testset "R25-M8: MaxIters with saveat records final state across solvers" begin
        rn = @reaction_network begin
            β / 50, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 45, :I => 5, :R => 0], (0.0, 100.0), [:β => 1.5, :γ => 0.1])
        for alg in (SellkeIndividual(), SellkeOrderStat(), SellkeHybrid())
            sol = solve(prob, alg; seed = 2508, maxevents = 3, saveat = [0.0, 10.0, 50.0, 100.0])
            @test sol.retcode == SciMLBase.ReturnCode.MaxIters
            @test length(sol.t) >= 2 && sol.t[end] > 0.0
        end
        g = complete_graph(15)
        prob_net = SellkeProblem(rn, [:S => 12, :I => 3, :R => 0], (0.0, 100.0), [:β => 1.5, :γ => 0.1])
        sol_net = solve(prob_net, SellkeNetwork(NetworkContact(g)); seed = 2508, maxevents = 3, saveat = [0.0, 10.0, 50.0])
        @test sol_net.retcode == SciMLBase.ReturnCode.MaxIters
        @test length(sol_net.t) >= 2 && sol_net.t[end] > 0.0
        sol_disc = solve(prob, SellkeDiscrete(dt = 0.5); seed = 2508, maxevents = 3, saveat = [0.0, 10.0, 50.0])
        @test sol_disc.retcode == SciMLBase.ReturnCode.MaxIters
        @test length(sol_disc.t) >= 2 && sol_disc.t[end] > 0.0
    end

    @testset "R25-H5 / R25-C1: network.jl & discrete.jl extreme infectivity/household overflow & empty reset" begin
        rn = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        rn_inf = with_sellke(rn; species = [:I => SpeciesSellkeSpec(infectivity = Dirac(1e200))])
        # Households([2, 2]) -> 2 households of size 2 (N = 4)
        hh = Households([2, 2]; β_global = 1e-200, β_local = 1e-200)
        prob_hh = SellkeProblem(rn_inf, [:S => 2, :I => 2, :R => 0], (0.0, 5.0), [:β => 1.0, :γ => 1.0])
        sol_hh = solve(prob_hh, SellkeNetwork(hh); seed = 2509)
        @test sol_hh.retcode == SciMLBase.ReturnCode.Success
        @test all(x -> all(isfinite, x), sol_hh.u)

        sol_hh_d = solve(prob_hh, SellkeDiscrete(dt = 0.5; contact = hh); seed = 2509)
        @test sol_hh_d.retcode == SciMLBase.ReturnCode.Success
        @test all(x -> all(isfinite, x), sol_hh_d.u)

        g = complete_graph(4)
        prob_g = SellkeProblem(rn_inf, [:S => 1, :I => 3, :R => 0], (0.0, 5.0), [:β => 1e-200, :γ => 1.0])
        sol_g = solve(prob_g, SellkeNetwork(NetworkContact(g)); seed = 2510)
        @test sol_g.retcode == SciMLBase.ReturnCode.Success
        sol_g_d = solve(prob_g, SellkeDiscrete(dt = 0.5; contact = NetworkContact(g)); seed = 2510)
        @test sol_g_d.retcode == SciMLBase.ReturnCode.Success
    end

    @testset "R25-H4 / R25-M9 / R25-M10: hybrid.jl overflow_heaps in CHV/Thinning & zero-hazard gap" begin
        # R25-M9: CHVInversion with interior zero-hazard gap does not overshoot into post-gap pulse
        rn_tv = @reaction_network begin
            β * ifelse((t < 1.0) | (t > 5.0), 1.0, 0.0) / 20, S + I --> 2I
            γ, I --> R
        end
        prob_tv = SellkeProblem(rn_tv, [:S => 18, :I => 2, :R => 0], (0.0, 10.0), [:β => 2.0, :γ => 0.01])
        sol_chv = solve(prob_tv, SellkeHybrid(CHVInversion()); seed = 2511)
        @test sol_chv.retcode == SciMLBase.ReturnCode.Success
        for k in 2:length(sol_chv.t)
            if 1.0 + 1e-9 < sol_chv.t[k] < 5.0 - 1e-9
                @test sol_chv.u[k][1] == sol_chv.u[k-1][1]
            end
        end

        # R25-H4: CHVInversion & ThinningInversion with extreme infectivity triggering overflow_heaps
        rn_sir = @reaction_network begin
            β * (1.0 + 0.1 * sin(t)) / 10, S + I --> 2I
            γ, I --> R
        end
        rn_ov = with_sellke(rn_sir; species = [:I => SpeciesSellkeSpec(infectivity = Dirac(1e308))])
        prob_ov = SellkeProblem(rn_ov, [:S => 6, :I => 4, :R => 0], (0.0, 5.0), [:β => 1e-308, :γ => 0.2])
        sol_ov_chv = solve(prob_ov, SellkeHybrid(CHVInversion()); seed = 2512)
        @test sol_ov_chv.retcode == SciMLBase.ReturnCode.Success
        sol_ov_th = solve(prob_ov, SellkeHybrid(ThinningInversion((xc, u, t, t_lim) -> 5.0)); seed = 2512)
        @test sol_ov_th.retcode == SciMLBase.ReturnCode.Success
    end

    # -----------------------------------------------------------------------
    # Batch 2: Slice C
    # -----------------------------------------------------------------------
    @testset "R25-H7..H10 / R25-H14 / R25-M15..M30: distributions.jl" begin
        res_p = Sellke.surrogate_rates_competing([Pareto(1.2, 1.0), Pareto(1.5, 2.0)])
        @test all(isfinite, res_p.rates) && all(>=(0.0), res_p.rates)
        @test isapprox(sum(res_p.probs), 1.0; atol = 1e-12)
        res_ps = Sellke.surrogate_rates_competing([Pareto(1.2, 1.0), Pareto(1.2, 1.0)])
        @test isapprox(res_ps.probs[1], 0.5; atol = 1e-12)
        @test isapprox(res_ps.rates[1] + res_ps.rates[2], 1.4 / 2.4; rtol = 1e-12)

        # R25-H8: Exact Pareto equilibrium-age sampler via GrowthAge(0.0)
        ns = SellkeNoise(2513, 1)
        rn_p = @reaction_network begin
            γ, I --> R
        end
        rn_par = with_sellke(rn_p; exits = [(:I => :R) => Pareto(1.2, 2.0)])
        prob_par = SellkeProblem(rn_par, [:I => 10, :R => 0], (0.0, 20.0), [:γ => 1.0];
                                 initial_condition = GrowthAge(0.0))
        sol_par = solve(prob_par, SellkeIndividual(); seed = 2513)
        @test sol_par.retcode == SciMLBase.ReturnCode.Success

        # R25-H9: Narrow continuous competing clocks preserve winning probabilities
        res_nar = Sellke.surrogate_rates_competing([Normal(10.0, 1e-6), Normal(10.0, 1e-6)])
        @test isapprox(res_nar.probs[1], 0.5; atol = 1e-3)
        @test isapprox(res_nar.probs[2], 0.5; atol = 1e-3)
        res_sep = Sellke.surrogate_rates_competing([Normal(10.0, 1e-6), Normal(10.001, 1e-6)])
        @test res_sep.probs[1] > 0.999

        # R25-H10: Duplicate unresolved (source, dest) passage specs rejected
        rn_dup = @reaction_network begin
            k1, I --> R
            k2, I --> R
        end
        @test_throws ArgumentError with_sellke(rn_dup; exits = [(:I => :R) => Gamma(2.0, 1.0),
                                                                 (:I => :R) => Weibull(2.0, 1.0)])

        # R25-H14: LogNormal(μ, 0.0) treated as Dirac(exp(μ)) atom
        ln0 = LogNormal(log(3.0), 0.0)
        v_ln0 = exp(log(3.0))
        @test isapprox(exp(Sellke._log_atom_prob_comp(ln0, v_ln0)), 1.0; atol = 1e-15)
        @test Sellke._log_atom_prob_comp(ln0, 2.5) == -Inf
        @test isapprox(Sellke._safe_logccdf(ln0, 2.9), 0.0; atol = 1e-15)
        @test Sellke._safe_logccdf(ln0, v_ln0) == -Inf

        # R25-M15 / R25-M25: weibull_mean_cv Dual tiny cv & huge mean
        w_d = weibull_mean_cv(_R25Dual(2.0, 1.0), _R25Dual(1e-12, 1.0))
        @test isfinite(Distributions.shape(w_d).v) && isfinite(Distributions.shape(w_d).d)
        @test isfinite(Distributions.scale(w_d).v) && isfinite(Distributions.scale(w_d).d)
        w_big = weibull_mean_cv(1e305, 0.5)
        @test isfinite(Distributions.scale(w_big)) && Distributions.scale(w_big) > 0.0

        # R25-M18: _safe_cdf on Truncated avoids NaN/overshoot
        d_tr = truncated(Exponential(1.0), 100.0, 101.0)
        c_mid = Sellke._safe_cdf(d_tr, 100.5)
        @test isfinite(c_mid) && 0.0 < c_mid < 1.0
        @test isapprox(c_mid, (1.0 - exp(-0.5)) / (1.0 - exp(-1.0)); rtol = 1e-12)

        # R25-M23 / R25-M24: Weibull extreme shape/scale logccdf & quantile
        w_ext = Weibull(50.0, 1e-10)
        @test isfinite(Sellke._safe_logccdf(w_ext, 1e-9))
        q_ext = Sellke._safe_quantile(Weibull(1e-3, 1.0), 0.5)
        @test isfinite(q_ext) && q_ext >= 0.0

        # R25-M27: carry_conditional_residual Exp->Exp scaling
        r_exp = Sellke.carry_conditional_residual(Exponential(2.0), Exponential(4.0), 1e10, 1e10 + 1.0)
        @test isapprox(r_exp - 1e10, 2.0; rtol = 1e-12)

        # R25-M28 / R25-M29: sample_conditional_residual Weibull extreme age & inclusive censored
        r_w = Sellke.sample_conditional_residual(ns, Weibull(2.0, 1.0), 1e20, UInt64(1), UInt64(1), 1, 1)
        @test isfinite(r_w) && r_w >= 0.0
        d_c_hi = censored(Exponential(1.0), upper = 2.0)
        r_c = Sellke.sample_conditional_residual(ns, d_c_hi, 2.0, UInt64(2), UInt64(1), 1, 1; inclusive = true)
        @test r_c == 0.0

        # R25-M26: _build_misc_dwell_dist lognormal uses lognormal_mean_cv
        d_ln = Sellke._build_misc_dwell_dist((dwell = :lognormal, cv = 0.5), 0.2)
        @test isapprox(mean(d_ln), 5.0; rtol = 1e-12)
        @test isapprox(std(d_ln) / mean(d_ln), 0.5; rtol = 1e-12)
    end

    @testset "R25-H13 / R25-H14 / R25-M22: diagnostics.jl AD truncated/atom" begin
        d_tr_c = truncated(Exponential(_R25Dual(2.0, 1.0)), 1.0, 3.0)
        lc = Sellke._logccdf_ad(d_tr_c, _R25Dual(2.0, 0.0))
        @test isfinite(lc.v) && isfinite(lc.d)
        d_exp_d = Exponential(_R25Dual(2.0, 1.0))
        lstrict = Sellke._logcdf_strict_ad(d_exp_d, _R25Dual(1.0, 0.0))
        lplain = Sellke._logcdf_inclusive_ad(d_exp_d, _R25Dual(1.0, 0.0))
        @test isapprox(lstrict.v, lplain.v; atol = 1e-14)
        @test isapprox(lstrict.d, lplain.d; atol = 1e-14)
        d_tr_far = truncated(Exponential(1.0), 100.0, 102.0)
        ls_far = Sellke._logccdf_ad(d_tr_far, 100.5)
        @test isfinite(ls_far) && isapprox(exp(ls_far), (exp(-0.5) - exp(-2.0)) / (1.0 - exp(-2.0)); rtol = 1e-12)

        ln0 = LogNormal(_R25Dual(log(2.0), 0.0), _R25Dual(0.0, 0.0))
        @test Sellke._is_atom_at_ad(ln0, 2.0)
        @test Sellke._logpdf_ad(ln0, 2.0).v == 0.0
        @test Sellke._logpdf_ad(ln0, 1.5).v == -Inf
    end

    @testset "R25-H2 / R25-H15 / R25-H16 / R25-M16..M20 / R25-M42 / R25-M47..M52 / R25-L6: laplace.jl" begin
        mix_cm = MultiHitThreshold(MixtureModel([Exponential(1.0), Exponential(2.0)], [0.4, 0.6]))
        @test is_completely_monotone(mix_cm)
        mix_ncm = MultiHitThreshold(MixtureModel([Exponential(1.0), Uniform(0.0, 2.0)], [0.5, 0.5]))
        @test !is_completely_monotone(mix_ncm)

        gf = GammaFrailty(2.0; mean_a = 1.0)
        @test isfinite(Sellke.survival_laplace_deriv(gf, 1e200))
        @test Sellke.survival_laplace_deriv(gf, 1e200) <= 0.0
        tf = TweedieFrailty(0.5, 2.0; mean_active = 1.0)
        @test isfinite(Sellke.survival_laplace_deriv(tf, 1e200))

        mht = MultiHitThreshold(Erlang(3, 1.0))
        @test isfinite(Sellke.survival_laplace(mht, 1e-14))
        @test isfinite(Sellke.survival_laplace_deriv(mht, 1e-14))
        @test Sellke.survival_laplace_deriv(mht, 1e-14) <= 0.0

        fs_big = laplace_final_size(GammaFrailty(2.0), 1e305; s0 = 0.99, i0 = 0.01)
        @test isfinite(fs_big.final_size) && fs_big.final_size > 0.9
        fs_zero = laplace_final_size(GammaFrailty(2.0; mean_a = 1.0), 0.0; s0 = 0.9, i0 = 0.1)
        @test isfinite(fs_zero.final_size) && isapprox(fs_zero.final_size, 0.0; atol = 1e-12)

        bt = BivariateTraitLaplace([1.0, 2.0], [1.0, 0.5], [2.0, 2.0])
        @test isapprox(sum(bt.probs), 1.0; atol = 1e-14)

        vac = AllOrNothingVaccine(0.5, 0.8)
        @test isfinite(Sellke.remaining_susceptibility_var(vac, 100.0))

        @test isapprox(dwell_laplace(Exponential(2.0), 0.0), 1.0; atol = 1e-14)
        d_te = truncated(Exponential(1.0), 0.0, 1.0)
        @test isapprox(dwell_laplace(d_te, 1e-15), 1.0 - (1.0 - 1.0 / (ℯ - 1.0)) * 1e-15; rtol = 1e-10)
        @test isfinite(dwell_laplace(d_te, -1e-15))

        @test isfinite(dwell_laplace(Weibull(20.0, 1.0), 1.0))
        @test 0.0 < dwell_laplace(Weibull(20.0, 1.0), 1.0) < 1.0

        p_ext = branching_extinction_prob(Exponential(1.0), 2.0)
        @test isapprox(p_ext, 0.5; atol = 1e-14)
        r0_crit = 1.0 + 1e-12
        p_crit = branching_extinction_prob(Exponential(1.0), r0_crit)
        @test isapprox(p_crit, 1.0 / r0_crit; atol = 1e-15)
        @test isapprox(1.0 - p_crit, (r0_crit - 1.0) / r0_crit; rtol = 1e-6)

        @test Sellke._has_zero_mgf_radius(Pareto(2.0, 1.0))
        @test Sellke._has_zero_mgf_radius(LogNormal(0.0, 1.0))
        @test !Sellke._has_zero_mgf_radius(Gamma(2.0, 1.0))
        @test_throws DomainError euler_lotka_r(LogNormal(0.0, 1.0), 0.5)
        @test isfinite(euler_lotka_r(LogNormal(0.0, 1.0), 2.0))

        traj = laplace_renewal_trajectory(GammaFrailty(2.0), 3.0, Gamma(2.0, 0.5), (0.0, 5.0);
                                          S0 = 0.99, I0 = 0.01, dt = 0.25)
        @test all(isfinite, traj.S) && all(isfinite, traj.I) && traj.S[end] < traj.S[1]

        ode_l = laplace_sellke_ode(GammaFrailty(2.0), 2.0, 1.0, (0.0, 5.0); S0 = 0.99, I0 = 0.01, dt = 0.1)
        @test all(isfinite, ode_l.S) && all(isfinite, ode_l.I)
    end

    @testset "R25-H11 / R25-H12 / R25-M21 / R25-M55 / R25-L2: inference_ncp.jl" begin
        @test Sellke._std_norm_cdf(-100.0) > 0.0
        @test Sellke._std_norm_cdf(100.0) < 1.0

        b = Sellke._PriorBijection(-1e308, 1e308)
        @test isfinite(Sellke._from_unconstrained(b, 0.0)[1])
        @test isfinite(Sellke._from_unconstrained(b, 10.0)[1])
        @test isfinite(Sellke._from_unconstrained(b, -10.0)[1])

        xs_big = [1e200 + 1e198 * sin(i) for i in 1:100]
        ess_big = Sellke._mcmc_ess(xs_big)
        @test isfinite(ess_big) && ess_big > 0.0

        # R25-H12: _gaussian_coord enforces agent_slot <= stride on LANE_DWELL
        gnoise = GaussianSellkeNoise(zeros(20), 2, 18; class_stride = 2, n_agents = 4, n_founders = 0, n_stages = 1, n_sub_comp = 1)
        @test Sellke._gaussian_coord(gnoise, LANE_DWELL, UInt64(10), 0, 1) == 0
    end

    @testset "R25-M24 / R25-M53 / R25-M54 / R25-L3 / R25-L4: noise.jl" begin
        @test 0.0 < Sellke.van_der_corput(1, 2) < 1.0
        @test 0.0 < Sellke.van_der_corput(2, 2) < 1.0

        ns = SellkeNoise(2515, 1)
        @test_throws ArgumentError Sellke.draw_categorical(ns, [0.0], 1, 1, 1)
        @test_throws ArgumentError Sellke.draw_categorical(ns, [-1.0], 1, 1, 1)
        @test_throws ArgumentError Sellke.draw_categorical(ns, [NaN], 1, 1, 1)
        @test_throws ArgumentError Sellke.draw_categorical(ns, [Inf], 1, 1, 1)
        @test Sellke.draw_categorical(ns, [2.5], 1, 1, 1) == 1

        dn = DeterministicSellkeNoise(; threshold_mode = :midpoint, n_sus = 10^8)
        q_last = Sellke.draw_exp(dn, LANE_Q_IND, UInt64(10^8), UInt64(0), 1)
        @test isapprox(q_last, log(2.0e8); rtol = 1e-10)
    end

    @testset "R25-M32..M35: observations.jl" begin
        rn = @reaction_network begin
            β / 10, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 8, :I => 2, :R => 0], (0.0, 2.0), [:β => 0.5, :γ => 0.2])
        sol = solve(prob, SellkeIndividual(); seed = 2517, saveat = [0.0, 1.0, 2.0])
        ps = PrevalenceSurvey(10; sensitivity = 1.0 - 1e-16, specificity = 1.0)
        ll_ps = observation_loglikelihood(ps, sol, [2, 2, 2]; times = [0.0, 1.0, 2.0])
        @test isfinite(ll_ps)

        @test isfinite(Sellke._logpmf_binomial(10, 20, 0.5))
        @test isfinite(Sellke._logpmf_poisson(1, 1e-320))
        @test isapprox(Sellke._phi_log1p_ratio(2.0, 1e18), 2.0; rtol = 1e-10)
    end

    @testset "R25-L5 / R25-M14 / R25-M36: rare_events.jl" begin
        @test Sellke._logbinom_tail(5, 0, 1.0, 0.0, -Inf) == 0.0
        @test Sellke._logbinom_tail(5, 5, 1.0, 0.0, -Inf) == 0.0
        @test Sellke._logbinom_tail(5, 6, 1.0, 0.0, -Inf) == -Inf
        @test isfinite(rb_order_stat_logprob([1.0, 2.0, 3.0], 5))

        lr_w = Sellke._log_dwell_lr(Weibull(2.0, 1.0), Weibull(2.0, 1.0 + 1e-14), 1.5)
        @test isfinite(lr_w) && abs(lr_w) < 1e-12
    end

    @testset "R25-M37..M43: gradients.jl & sensitivity.jl" begin
        res_sal = hybrid_saltation_sensitivity(1.0, 0.5, 0.5, 0.2, 1.0, 0.5, 2.0; y0 = 0.0, T = 3.0)
        @test isfinite(res_sal.dt_star_dβ) && isfinite(res_sal.dyT_dβ)

        rn = @reaction_network begin
            β / 10, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 8, :I => 2, :R => 0], (0.0, 5.0), [:β => 0.5, :γ => 0.2])
        sb = sellke_sobol(prob, [:β => Uniform(0.2, 0.8), :γ => Uniform(0.1, 0.4)],
                          sol -> 1e160 * Float64(sol.u[end][3]);
                          n_samples = 16, seed = 2516)
        @test all(isfinite, sb.S1) && all(isfinite, sb.ST)

        adj = zeros(Float64, 4, 4)
        for i in 1:3
            adj[i, i + 1] = 1e-10
            adj[i + 1, i] = 1e-10
        end
        mp = network_sir_message_passing(adj, ones(4), [1], (0.0, 5.0); dt = 0.1)
        @test all(isfinite, mp.S) && all(isfinite, mp.expected_infected)
        @test mp.S[end, 2] <= mp.S[1, 2]
    end

    @testset "R25-M31 / R25-M44..M46: experimental.jl & oracles.jl" begin
        spec = Sellke.Experimental.DSASpec(5.0, 1.0, 0.01)
        ll_dsa = Sellke.Experimental.dsa_loglikelihood(spec, [0.1, 0.2, 0.5], 5.0)
        @test isfinite(ll_dsa)

        adj_big = [0.0 1e308 1e308; 1e308 0.0 1e308; 1e308 1e308 0.0]
        @test_throws ArgumentError build_network_sir_ctmc_oracle(adj_big, ones(3), [1])

        rn_stiff = @reaction_network begin
            β / 4, S + I --> 2I
            γ, I --> R
        end
        prob_stiff = SellkeProblem(rn_stiff, [:S => 3, :I => 1, :R => 0], (0.0, 0.5), [:β => 500.0, :γ => 1.0])
        oracle_stiff = build_ctmc_oracle(prob_stiff)
        p_tr = ctmc_transient(oracle_stiff, 0.5)
        @test all(x -> isfinite(x) && x >= -1e-12, p_tr)
        @test isapprox(sum(p_tr), 1.0; atol = 1e-10)
        s_tr = ctmc_sensitivity(oracle_stiff, 0.5, :β)
        @test all(isfinite, s_tr.dpmf)
        @test abs(sum(s_tr.dpmf)) < 1e-8

        pmf = ball_final_size_exact(40, 1, 1.5, 41.0, Exponential(1.0))
        @test all(x -> isfinite(x) && x >= -1e-12, pmf)
        @test isapprox(sum(pmf), 1.0; atol = 1e-10)
    end

end
