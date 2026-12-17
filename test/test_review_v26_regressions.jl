using Test
using Sellke
using Distributions
using Catalyst
using Graphs
using SciMLBase
using SpecialFunctions
using Random

# Local minimal Dual matching ForwardDiff 1.5.0 semantics (field :der inspected by _dual_abs_le)
struct _R26Dual <: Real
    v::Float64
    der::Float64
end
_R26Dual(x::Real) = _R26Dual(Float64(x), 0.0)
_R26Dual(x::_R26Dual) = x
Base.float(x::_R26Dual) = x
Base.Float64(x::_R26Dual) = x.v
Base.promote_rule(::Type{_R26Dual}, ::Type{T}) where {T <: Real} = _R26Dual
Base.convert(::Type{_R26Dual}, x::_R26Dual) = x
Base.convert(::Type{_R26Dual}, x::Real) = _R26Dual(Float64(x), 0.0)
Base.zero(::Type{_R26Dual}) = _R26Dual(0.0, 0.0)
Base.one(::Type{_R26Dual}) = _R26Dual(1.0, 0.0)
Base.iszero(x::_R26Dual) = iszero(x.v) && iszero(x.der)
Base.isfinite(x::_R26Dual) = isfinite(x.v)
Base.isinf(x::_R26Dual) = isinf(x.v)
Base.isnan(x::_R26Dual) = isnan(x.v)
Base.isinteger(x::_R26Dual) = isinteger(x.v)
Base.:(==)(a::_R26Dual, b::_R26Dual) = a.v == b.v && a.der == b.der
Base.:(==)(a::_R26Dual, b::Real) = a.v == b && iszero(a.der)
Base.:(==)(a::Real, b::_R26Dual) = a == b.v && iszero(b.der)
Base.:(<)(a::_R26Dual, b::_R26Dual) = a.v < b.v || (a.v == b.v && a.der < b.der)
Base.:(<)(a::_R26Dual, b::Real) = a < _R26Dual(b)
Base.:(<)(a::Real, b::_R26Dual) = _R26Dual(a) < b
Base.:(<=)(a::_R26Dual, b::_R26Dual) = a < b || a == b
Base.:(<=)(a::_R26Dual, b::Real) = a <= _R26Dual(b)
Base.:(<=)(a::Real, b::_R26Dual) = _R26Dual(a) <= b
Base.abs(a::_R26Dual) = a.v < 0.0 ? _R26Dual(-a.v, -a.der) : _R26Dual(a.v, a.der)
Base.:(+)(a::_R26Dual, b::_R26Dual) = _R26Dual(a.v + b.v, a.der + b.der)
Base.:(-)(a::_R26Dual) = _R26Dual(-a.v, -a.der)
Base.:(-)(a::_R26Dual, b::_R26Dual) = _R26Dual(a.v - b.v, a.der - b.der)
Base.:(*)(a::_R26Dual, b::_R26Dual) = _R26Dual(a.v * b.v, a.v * b.der + a.der * b.v)
Base.:(/)(a::_R26Dual, b::_R26Dual) = _R26Dual(a.v / b.v, (a.der * b.v - a.v * b.der) / (b.v * b.v))
Base.inv(a::_R26Dual) = _R26Dual(inv(a.v), -a.der / (a.v * a.v))
Base.sqrt(a::_R26Dual) = _R26Dual(sqrt(a.v), a.der / (2.0 * sqrt(a.v)))
Base.exp(a::_R26Dual) = (e = exp(a.v); _R26Dual(e, e * a.der))
Base.expm1(a::_R26Dual) = _R26Dual(expm1(a.v), exp(a.v) * a.der)
Base.log(a::_R26Dual) = _R26Dual(log(a.v), a.der / a.v)
Base.log1p(a::_R26Dual) = _R26Dual(log1p(a.v), a.der / (1.0 + a.v))
Base.:(^)(a::_R26Dual, b::_R26Dual) = exp(b * log(a))
Base.:(^)(a::_R26Dual, n::Integer) = _R26Dual(a.v^n, n * a.v^(n - 1) * a.der)
Base.ldexp(a::_R26Dual, e::Integer) = _R26Dual(ldexp(a.v, e), ldexp(a.der, e))
SpecialFunctions.loggamma(x::_R26Dual) = _R26Dual(SpecialFunctions.loggamma(x.v), SpecialFunctions.digamma(x.v) * x.der)
SpecialFunctions.digamma(x::_R26Dual) = _R26Dual(SpecialFunctions.digamma(x.v), SpecialFunctions.trigamma(x.v) * x.der)
Sellke._primal_f64(x::_R26Dual) = x.v
Sellke._primal_val(x::_R26Dual) = x.v

@testset "Round 26 Regressions" begin

    # -----------------------------------------------------------------------
    # Critical & High Findings
    # -----------------------------------------------------------------------
    @testset "R26-C1 & R26-H8 & R26-L1: LogNormal(μ, 0) in diagnostics AD helpers" begin
        d_fin = LogNormal(0.0, 0.0)
        d_inf = LogNormal(Inf, 0.0)
        @test Sellke._logsurv_at_inf_ad(d_fin, Float64) === -Inf
        @test Sellke._logsurv_at_inf_ad(d_inf, Float64) === 0.0
        @test Sellke._logsurv_at_inf_ad(LogNormal(_R26Dual(0.0, 1.0), _R26Dual(0.0, 0.0)), _R26Dual) == _R26Dual(-Inf, 0.0)

        @test Sellke._logsurv_ge_ad(d_fin, 1.0, 0.0) === 0.0
        @test Sellke._logsurv_ge_ad(d_fin, 0.5, 0.0) === 0.0
        @test Sellke._logsurv_ge_ad(d_fin, 1.5, 0.0) === -Inf
        @test Sellke._logsurv_ge_ad(d_inf, 10.0, 0.0) === 0.0
        @test Sellke._logccdf_ad(d_inf, 10.0, 0.0) === 0.0

        d_dual = LogNormal(_R26Dual(0.0, 1.0), _R26Dual(0.0, 0.0))
        @test Sellke._logcdf_inclusive_ad(d_dual, 1.0, 0.0) == _R26Dual(0.0, 0.0)
        @test Sellke._logcdf_inclusive_ad(d_dual, 0.5, 0.0) == _R26Dual(-Inf, 0.0)
        @test Sellke._logsurv_ge_ad(d_dual, 1.0, 0.0) == _R26Dual(0.0, 0.0)
        @test Sellke._logpdf_ad(d_fin, 1.0, 0.0) === 0.0
    end

    @testset "R26-H1: _is_memoryless_exit_dist preserves Weibull Dual shape tangent" begin
        d_dual_w = Weibull(_R26Dual(1.0, 1.0), _R26Dual(2.0, 0.0))
        @test !Sellke._is_memoryless_exit_dist(d_dual_w)
        @test Sellke._is_memoryless_exit_dist(Weibull(1.0, 2.0))

        gspec_at(kval) = (policy = :competing, rx_idxs = [1], dists = Any[Weibull(kval, 2.0)],
                          branch_rx_idxs = Int[], branch_probs = Float64[], branch_dists = Any[],
                          ext_rx_idxs = Int[], ext_dists = Any[])
        res_dual = Sellke._score_autonomous_exit(gspec_at(_R26Dual(1.0, 1.0)), 1, 5.0, 3.0, _R26Dual;
                                                 conditioned = true, Δτ_obs = 2.0)
        h = 1e-6
        fd = (Sellke._score_autonomous_exit(gspec_at(1.0 + h), 1, 5.0, 3.0, Float64; conditioned = true, Δτ_obs = 2.0) -
              Sellke._score_autonomous_exit(gspec_at(1.0 - h), 1, 5.0, 3.0, Float64; conditioned = true, Δτ_obs = 2.0)) / (2h)
        @test isapprox(res_dual.der, fd; rtol = 1e-5, atol = 1e-6)
        @test abs(res_dual.der) > 0.1
    end

    @testset "R26-H2: surrogate_rates_competing does not double-count narrow_cont atoms or infinite tails" begin
        dc = censored(Exponential(1e-8), 0.0, 1e-9)
        r1 = Sellke.surrogate_rates_competing(UnivariateDistribution[dc, Exponential(1.0)])
        @test isapprox(sum(r1.probs), 1.0; atol = 1e-12)
        @test isapprox(r1.probs[1], 1.0; atol = 1e-6)

        dn = LogNormal(0.0, 1e-9)
        r2 = Sellke.surrogate_rates_competing(UnivariateDistribution[dn, Exponential(1.0)])
        @test isapprox(r2.probs[1], exp(-1.0); rtol = 1e-4)
        @test isapprox(r2.probs[2], 1.0 - exp(-1.0); rtol = 1e-4)
    end

    @testset "R26-H3: SellkeDiscrete MultiLayer SIRS re-entry preserves global offset" begin
        sirs = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
            ω, R --> S
        end
        ml = MultiLayer(10, [(groups = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], β = 0.5, freq_dep = true)]; β_global = 2.0)
        prob = SellkeProblem(sirs, [:S => 8, :I => 2, :R => 0], (0.0, 15.0),
                             [:β => 1.0, :γ => 0.5, :ω => 1.0])
        sol_d = solve(prob, SellkeDiscrete(dt = 0.05, contact = ml); seed = 7)
        @test sol_d.retcode == SciMLBase.ReturnCode.Success
        s_late = [u[1] for (t, u) in zip(sol_d.t, sol_d.u) if t >= 5.0]
        @test mean(s_late) > 0.5

        # Exact unit-level check: node 1 re-enters S at t=2.0 when A_glob = 20.0; tiny local edge 1e-6
        # must NOT erase -A_glob=-20 offset! Over 40 seeds at t=2.02 (ΔA ≈ 0.2), P(surv) = exp(-0.2) ≈ 0.82.
        rn2 = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
            ω, R --> S
            β2, S + J --> I + J
        end
        rn2s = with_sellke(rn2; exits = [(:I => :R) => Dirac(1.0), (:R => :S) => Dirac(1.0)])
        ml2 = MultiLayer(2, [(groups = [[1, 2]], β = 1e-6, freq_dep = false)]; β_global = 20.0)
        p2 = SellkeProblem(rn2s, [:S => 0, :I => 1, :R => 0, :J => 1], (0.0, 2.02),
                           [:β => 1.0, :γ => 1.0, :ω => 1.0, :β2 => 1.0])
        n_surv = count(1:40) do sd
            s2 = solve(p2, SellkeDiscrete(dt = 0.01, contact = ml2, initial_infected = [1, 2]); seed = sd)
            s2.u[end][1] == 1
        end
        @test n_surv >= 20
    end

    @testset "R26-H4: classify treats LogNormal(μ, 0) as Dirac(exp(μ)) in reachability" begin
        cyc = @reaction_network begin
            β, S + I --> 2I
            a, I --> J
            b, I --> R
            c, J --> I
        end
        rc = with_sellke(cyc; exits = [(:I => :J) => Dirac(1.0), (:I => :R) => LogNormal(log(2.0), 0.0)])
        rep = Sellke.classify(rc, [:β => 1.0, :a => 1.0, :b => 1.0, :c => 1.0])
        @test rep.level === :trajectory
    end

    @testset "R26-H5: Counter reactions preserve Level-1 / SellkeIndividual pathwise replay" begin
        rn = @reaction_network begin
            β,  S + I --> 2I + C
            2β, S + I --> I + R
            β,  S + I --> 2I
            γ,  I --> R
        end
        p = SellkeProblem(rn, [:S => 10, :I => 1, :R => 0, :C => 0], (0.0, Inf),
                          [:β => 0.25, :γ => 1.0]; counter_species = [:C])
        @test p.report.level === :final_size
        for sd in 1:20
            fs = final_size(p; seed = sd)
            sol = solve(p, SellkeIndividual(); seed = sd)
            @test fs.total_infected == 10 - last(sol[:S])
            @test last(sol[:C]) >= 0
        end
    end

    @testset "R26-H6: beta_interval avoids premature overflow via mantissa-exponent ΔS" begin
        sir = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        rn_big = with_sellke(sir; species = [:I => SpeciesSellkeSpec(infectivity = Dirac(1e200)),
                                             :S => SpeciesSellkeSpec(susceptibility = Dirac(1e-200))],
                                  exits = [(:I => :R) => Dirac(1e200)])
        bi = beta_interval(rn_big, [:S => 2, :I => 1, :R => 0], [:β => 1.0, :γ => 1.0],
                           1, SellkeNoise(1, 1); param = :β)
        @test bi.nonempty
        @test isfinite(bi.lo) && bi.lo > 0.0
        @test isfinite(bi.hi) && bi.hi > bi.lo
    end

    @testset "R26-H7: SellkeDiscrete infinite-horizon termination checks λ_in_v > 0 for underflowed rates" begin
        sir = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        # w * ι = 1e-170 * 1e-160 = 1e-330 underflows Float64 λ_in[2] to 0.0,
        # while per-step dose = 1e-330 * dt(1e30) * sus(1e300) = 1.0 crosses in ~1-10 steps!
        rn = with_sellke(sir; species = [:I => SpeciesSellkeSpec(infectivity = Dirac(1e-160)),
                                         :S => SpeciesSellkeSpec(susceptibility = Dirac(1e300))],
                              exits = [(:I => :R) => Dirac(Inf)])
        net = NetworkContact(2, [[(2, 1e-170)], Tuple{Int, Float64}[]])
        p = SellkeProblem(rn, [:S => 1, :I => 1, :R => 0], (0.0, Inf), [:β => 1.0, :γ => 1.0])
        sol = solve(p, SellkeDiscrete(dt = 1e30, contact = net, initial_infected = [1]); seed = 1, maxevents = 200)
        @test last(sol[:S]) == 0
    end

    @testset "R26-H9 & R26-L7 & R26-L8 & R26-L9: CTMC oracle overflow fallback, validation & Ball precision" begin
        sir = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        p = SellkeProblem(sir, [:S => 2, :I => 1, :R => 0], (0.0, 1.0), [:β => 1e200, :γ => 1e200])
        oracle = build_ctmc_oracle(p)
        pmf = ctmc_transient(oracle, 1e200)
        @test all(isfinite, pmf)
        @test isapprox(sum(pmf), 1.0; atol = 1e-12)
        sens = ctmc_sensitivity(oracle, 1e200, :β)
        @test all(isfinite, sens.pmf)
        @test all(isfinite, sens.dpmf)

        p_inf = SellkeProblem(sir, [:S => 2, :I => 1, :R => 0], (0.0, 1.0), [:β => 1e308, :γ => 1e308])
        @test_throws ArgumentError build_ctmc_oracle(p_inf)

        pz = ball_final_size_exact(30, 1, 1e-10, 31.0, Exponential(1.0))
        @test all(x -> isfinite(x) && x >= 0.0, pz)
        @test isapprox(sum(pz), 1.0; atol = 1e-12)
        @test pz[2] > 0.0
    end

    @testset "R26-H10: discrete_episode_mcmc separates log-likelihood and log-prior differences" begin
        sir = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        p = SellkeProblem(sir, [:S => 10, :I => 2, :R => 0], (0.0, 4.0), [:β => 0.3, :γ => 0.5])
        sol = solve(p, SellkeDiscrete(dt = 1.0); seed = 1)
        y = [sol[:I][k] for k in eachindex(sol.t)]
        # Huge constant offset in log-likelihood cancels cleanly in (ll_prop - ll_cur)
        ll_fn(s) = 1e14 - sum((s[:I][min(k, length(s[:I]))] - y[k])^2 for k in eachindex(y))
        res = discrete_episode_mcmc(p, [:β => Gamma(2.0, 0.2)], ll_fn;
                                    dt = 1.0, n_samples = 12, burnin = 4, seed = 2)
        @test size(res.samples, 1) == 12
        @test all(isfinite, res.logliks)
    end

    @testset "R26-H11: _logpmf_binomial uses supplied small q accurately" begin
        q_tiny = 1e-18
        ll_edge = Sellke._logpmf_binomial(1000, 1000, 1.0 - q_tiny; q = q_tiny)
        @test isapprox(ll_edge, -1000.0 * q_tiny; rtol = 1e-12)
        @test ll_edge < 0.0

        n_big = 10^10
        ny = 2000
        y_big = n_big - ny
        q_small = 2e-7
        ll_st = Sellke._logpmf_binomial(y_big, n_big, 1.0 - q_small; q = q_small)
        @test isfinite(ll_st)
        @test isapprox(ll_st, -0.5 * log(2π * 2000.0); atol = 0.02)
    end

    @testset "R26-H12: _solve_laplace_fixed_point finds finite root when h_bound overflows" begin
        # MultiHitThreshold with high continuous threshold: scale_β * s0f overflows,
        # but i0f * scale_β = 1e8 has delta_phi(1e8) == 0 => exact finite fixed point h* = 1e8!
        m = MultiHitThreshold(Uniform(1e200, 2e200))
        res = Sellke._solve_laplace_fixed_point(m, 1e308, 10.0, 1e-300)
        @test isfinite(res.total_hazard)
        @test isapprox(res.total_hazard, 1e8; rtol = 1e-12)
        @test res.final_size == 0.0
    end

    # -----------------------------------------------------------------------
    # Medium & Low Findings (Batch 1, 2, 3)
    # -----------------------------------------------------------------------
    @testset "R26-M1 & R26-M2 & R26-M3: Pareto competing clocks & equilibrium sampler" begin
        r_p = Sellke.surrogate_rates_competing(UnivariateDistribution[Pareto(0.5, 1.0), Pareto(2.0, 1e250)])
        @test isfinite(r_p.mean_min) && r_p.mean_min > 0.0
        @test isapprox(sum(r_p.probs), 1.0; atol = 1e-12)

        r_big = Sellke.surrogate_rates_competing(UnivariateDistribution[Pareto(1e308, 1.0), Pareto(1e308, 1.0)])
        @test all(isfinite, r_big.probs)
        @test isapprox(r_big.probs[1], 0.5; atol = 1e-12)
        @test isapprox(r_big.probs[2], 0.5; atol = 1e-12)

        # R26-M3: Lower branch (u <= p_lo) with θ = 1e308 must not overflow θ*(α/(α-1))
        n_lo = 0
        for sd in 1:30
            u_sd = Sellke.draw_uniform(SellkeNoise(sd, 1), Sellke.LANE_INIT, UInt64(1), 1, 1)
            if u_sd <= 0.5
                a = Sellke._sample_euler_lotka_single(SellkeNoise(sd, 1), Pareto(2.0, 1e308), 0.0, UInt64(1), 1)
                @test isfinite(a) && 0.0 <= a < 1e308
                n_lo += 1
            end
        end
        @test n_lo >= 5
        # R26-M3: Upper branch (u > p_lo) with tiny θ = 1e-300 and moderate α = 1.005 stays finite
        a_hi = Sellke._sample_euler_lotka_single(SellkeNoise(1, 1), Pareto(1.005, 1e-300), 0.0, UInt64(1), 1)
        @test isfinite(a_hi) && a_hi > 0.0
    end

    @testset "R26-M4, R26-M5, R26-M6, R26-M7, R26-M8: Distributions numerical edge cases" begin
        @test isinf(Sellke.carry_conditional_residual(Exponential(1.0), Exponential(Inf), 1.0, 2.0))

        dt = truncated(Exponential(1.0), 40.0, Inf)
        x_dt = 40.0 + 1e-10
        dx_dt = x_dt - 40.0
        @test isapprox(Sellke._safe_cdf(dt, x_dt), -expm1(-dx_dt); rtol = 1e-12)

        dw = Weibull(2.0, 1e200)
        res_w = Sellke.sample_conditional_residual(SellkeNoise(1, 1), dw, 1e200, Sellke.LANE_DWELL, UInt64(1), 1, 1)
        @test isfinite(res_w) && res_w > 0.0

        dw_hi = Weibull(1e6, 1.0)
        x_w = 1.0 + 1e-12
        dx_w = x_w - 1.0
        @test isapprox(Sellke._safe_logccdf(dw_hi, x_w), -exp(1e6 * log1p(dx_w)); rtol = 1e-14)
        @test isapprox(Sellke._logccdf_ad(dw_hi, x_w), -exp(1e6 * log1p(dx_w)); rtol = 1e-14)

        dd = DiscreteNonParametric([1.0, 2.0], [0.5, 0.5])
        @test isapprox(Sellke._integrate_exp_surv(dd, 1e-20), 1.5; rtol = 1e-12)
        a_d = Sellke._sample_euler_lotka_single(SellkeNoise(1, 1), dd, 1e-20, UInt64(1), 1)
        @test isfinite(a_d) && 0.0 <= a_d < 2.0
    end

    @testset "R26-M9: _eval_auto_spec_generic preserves role-tagged @branch arms" begin
        rn_br = @reaction_network begin
            γ1, I --> R, [sellke_role = :recovery]
            γ2, I --> D, [sellke_role = :death]
        end
        bs = BranchSpec(:I, [:b_rec, :b_dth], Union{Symbol, Nothing}[:R, :D],
                        Any[_ -> 0.7, _ -> 0.3],
                        Any[_ -> Dirac(2.0), _ -> Dirac(3.0)],
                        Symbol[], "role_branch")
        rn_b = with_sellke(rn_br; branches = [bs])
        p_b = SellkeProblem(rn_b, [:I => 1, :R => 0, :D => 0], (0.0, 5.0), [:γ1 => 1.0, :γ2 => 1.0])
        sol_b = solve(p_b, SellkeIndividual(); seed = 1, save_events = true)
        ll_b = loglikelihood_sellke_path(sol_b)
        @test isfinite(ll_b)
        @test isapprox(ll_b, log(0.7); atol = 1e-12) || isapprox(ll_b, log(0.3); atol = 1e-12)
    end

    @testset "R26-M10, R26-M11, R26-M12, R26-M13, R26-M14, R26-M15: Laplace module fixes" begin
        # R26-M10: Dual shape at α=1 for MultiHitThreshold(Gamma)
        v_dual = remaining_susceptibility_var(MultiHitThreshold(Gamma(_R26Dual(1.0, 1.0), _R26Dual(2.0, 0.0))), 3.0)
        h = 1e-6
        fd_g = (remaining_susceptibility_var(MultiHitThreshold(Gamma(1.0 + h, 2.0)), 3.0) -
                remaining_susceptibility_var(MultiHitThreshold(Gamma(1.0 - h, 2.0)), 3.0)) / (2h)
        @test isapprox(v_dual.v, 0.0; atol = 1e-14)
        @test isapprox(v_dual.der, fd_g; rtol = 1e-5)
        @test abs(v_dual.der) > 1e-3

        # R26-M11: Weibull MultiHitThreshold overflow-safe & boundary H=0 / H=Inf
        @test isapprox(effective_hazard(MultiHitThreshold(Weibull(1.0, 2.0)), Inf), 0.5; rtol = 1e-14)
        @test isapprox(remaining_susceptibility_var(MultiHitThreshold(Weibull(2.0, 1e200)), 1e200), -2e-400; atol = 1e-300)
        v_w = remaining_susceptibility_var(MultiHitThreshold(Weibull(3.0, 1e150)), 1e150)
        @test isfinite(v_w) && v_w < 0.0

        # R26-M12: Erlang/Gamma remaining_susceptibility_var at tiny H
        v_e = remaining_susceptibility_var(MultiHitThreshold(Gamma(5.0, 1.0)), 1e-100)
        @test isfinite(v_e) && v_e <= 0.0
        v_e2 = remaining_susceptibility_var(MultiHitThreshold(Gamma(2.0, 2.0)), 1e-100)
        @test isapprox(v_e2, -0.25; rtol = 1e-12)

        # R26-M13: dwell_laplace(Truncated(Exponential)) overflowing Δ/θ
        d_te = truncated(Exponential(1e-200), 0.0, 1e200)
        @test isapprox(dwell_laplace(d_te, 1.0), 1.0; rtol = 1e-12)
        @test isapprox(dwell_laplace(d_te, 1e200), 0.5; rtol = 1e-12)
        @test isinf(dwell_laplace(truncated(Exponential(1.0), 0.0, 1e200), -2.0))

        # R26-M14: LogNormal(μ, 0) in dwell_laplace and _has_zero_mgf_radius
        d_ln0 = LogNormal(log(2.0), 0.0)
        @test !Sellke._has_zero_mgf_radius(d_ln0)
        @test isapprox(dwell_laplace(d_ln0, -1.0), exp(2.0); rtol = 1e-14)
        @test isapprox(dwell_laplace(d_ln0, 1.0), exp(-2.0); rtol = 1e-14)

        # R26-M15: branching_extinction_prob with tiny extinction probability
        q_ext = branching_extinction_prob(Dirac(1.0), 50.0)
        @test q_ext > 0.0
        @test isapprox(q_ext, exp(-50.0); rtol = 1e-6)
    end

    @testset "R26-M16 & R26-L2: NegativeBinomial subnormal mean & high-dispersion loglik" begin
        obs_nb = NegativeBinomialReporting(1e-160, 10.0)
        ll_sub = observation_loglikelihood(obs_nb, [1e-160], [1])
        @test isfinite(ll_sub) && ll_sub < -700.0
        ll_hi = Sellke._logpmf_negbin_mean_disp(1, 1e-20, 1e300)
        @test isapprox(ll_hi, log(1e-20) - 1e-20; rtol = 1e-12)
    end

    @testset "R26-M17 & R26-M18: sensitivity NaN propagation & subnormal scaling" begin
        @test isnan(Sellke._janon_s1([1.0, NaN, 2.0], [1.0, 2.0, 3.0]))
        @test isnan(Sellke._jansen_st([1.0, NaN], [1.0, 2.0], 0.0))
        @test isnan(Sellke._jansen_st([1.0, 2.0], [1.0, 2.0], NaN))
        z = nextfloat(0.0)
        s1_sub = Sellke._janon_s1([z, 2z, 3z, 4z], [z, 2z, 3z, 4z])
        @test isapprox(s1_sub, 1.0; rtol = 1e-12)
        ess_sub = Sellke._mcmc_ess([z * (isodd(i) ? 1.0 : 2.0) for i in 1:40])
        @test isfinite(ess_sub) && ess_sub > 0.0
    end

    @testset "R26-M19 & R26-L3 & R26-L6: RK4 subnormal/overflow & gradients" begin
        traj = laplace_sellke_ode(HomogeneousSusceptibility(), 1e300, 1.0, (0.0, 1.0);
                                  S0 = 0.9, I0 = 0.1, dt = 0.2)
        @test length(traj.t) == 6
        @test_throws ArgumentError network_sir_message_passing([0.0 1e308; 1e308 0.0], [1.0, 1.0], [1], (0.0, 1.0); dt = 0.5)
        spec_dsa = Sellke.Experimental.DSASpec(1.0, 0.5, 0.1)
        z = nextfloat(0.0)
        ll_dsa = Sellke.Experimental.dsa_loglikelihood(spec_dsa, [z], 2.0 * z)
        @test isfinite(ll_dsa)
        res_sal = hybrid_saltation_sensitivity(1e100, 0.0, 1.0, 0.0, 1e-300, 0.0, 1e150;
                                               y0 = 1e200, T = 2e150)
        @test res_sal.crossed
        @test isapprox(res_sal.dyT_dη, -0.5e200; rtol = 1e-12)
    end

    @testset "R26-M20, R26-M21, R26-L4, R26-L5: waning, tree, volterra_limits" begin
        sol_w = simulate_waning(9, 1, 1.0, Exponential(1.0), ExponentialWaning(1e-200), (0.0, 1.0);
                                noise = SellkeNoise(1, 1))
        @test isfinite(sol_w.t[end])
        fp = Sellke._FenwickPool(8)
        Sellke._fenwick_insert!(fp, 1, 1e308)
        Sellke._fenwick_insert!(fp, 2, 1e308)
        Sellke._fenwick_remove!(fp, 1)
        @test isfinite(fp.total) && isapprox(ldexp(fp.total, -fp.scale_exp), 1e308; rtol = 1e-12)
        ws = zeros(Float64, 2)
        Sellke._competing_interval_weights!(ws, UnivariateDistribution[Exponential(1.0), Exponential(2.0)], 800.0, 801.0)
        @test all(isfinite, ws)
    end

    @testset "R26-M22, R26-M23, R26-M24: discrete/network extreme hazard donor attribution & subnormal β" begin
        sir = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        # R26-M22: Local weight from node 1 = 2e308, global from each of nodes 1,2 = 4e308 =>
        # node 1 total = 6e308 (60%), node 2 total = 4e308 (40%). Previously node 1 won 100%!
        rn_ov = with_sellke(sir; species = [:I => SpeciesSellkeSpec(infectivity = Dirac(1e308))],
                                 exits = [(:I => :R) => Dirac(10.0)])
        ml_ov = MultiLayer(3, [(groups = [[1, 3]], β = 4.0, freq_dep = true)]; β_global = 12.0)
        p_ov = SellkeProblem(rn_ov, [:S => 1, :I => 2, :R => 0], (0.0, 1.0), [:β => 1.0, :γ => 1.0])
        n_from_2 = count(1:100) do sd
            sol = solve(p_ov, SellkeDiscrete(dt = 1.0, contact = ml_ov, initial_infected = [1, 2]);
                        seed = sd, save_transmission_tree = true)
            tt = sol.transmission_tree
            idx3 = findfirst(k -> tt.infector[k] > 0, eachindex(tt.infector))
            idx3 !== nothing && tt.infector[idx3] == 2
        end
        @test 20 <= n_from_2 <= 60

        # R26-M23 & R26-M24: subnormal β_global / N in Households and MultiLayer
        z_sub = 1e-320
        rn_sub = with_sellke(sir; species = [:I => SpeciesSellkeSpec(infectivity = Dirac(1e300)),
                                             :S => SpeciesSellkeSpec(susceptibility = Dirac(1e30))],
                                  exits = [(:I => :R) => Dirac(10.0)])
        hh_sub = Households([2, 2]; β_global = z_sub, β_local = 0.0)
        p_sub = SellkeProblem(rn_sub, [:S => 3, :I => 1, :R => 0], (0.0, 2.0), [:β => 1.0, :γ => 1.0])
        sol_hh_d = solve(p_sub, SellkeDiscrete(dt = 1.0, contact = hh_sub, initial_infected = [1]); seed = 1)
        @test last(sol_hh_d[:S]) == 0
        sol_hh_c = solve(p_sub, SellkeNetwork(hh_sub; initial_infected = [1]); seed = 1)
        @test last(sol_hh_c[:S]) == 0
        ml_sub = MultiLayer(4, NamedTuple[]; β_global = z_sub)
        sol_ml_c = solve(p_sub, SellkeNetwork(ml_sub; initial_infected = [1]); seed = 1)
        @test last(sol_ml_c[:S]) == 0
        sol_ml_d = solve(p_sub, SellkeDiscrete(dt = 1.0, contact = ml_sub, initial_infected = [1]); seed = 1)
        @test last(sol_ml_d[:S]) == 0
    end

    @testset "R26-M25 & R26-M26: Extreme overflowing driven hazards in Individual, OrderStat & Hybrid" begin
        sir = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        rn_ext = with_sellke(sir; species = [:I => SpeciesSellkeSpec(infectivity = Dirac(1e200)),
                                             :S => SpeciesSellkeSpec(susceptibility = Dirac(1e-200))],
                                  exits = [(:I => :R) => Dirac(10.0)])
        p_ext = SellkeProblem(rn_ext, [:S => 1, :I => 1, :R => 0], (0.0, 5.0), [:β => 1e200, :γ => 1.0])
        for alg in (SellkeIndividual(), SellkeHybrid(CalendarTimeInversion()))
            sol = solve(p_ext, alg; seed = 1)
            @test sol.retcode == SciMLBase.ReturnCode.Success
            @test last(sol[:S]) == 0
        end
        rn_ord = with_sellke(sir; species = [:I => SpeciesSellkeSpec(infectivity = Dirac(1e200))],
                                  exits = [(:I => :R) => Dirac(10.0)])
        p_ord = SellkeProblem(rn_ord, [:S => 1, :I => 1, :R => 0], (0.0, 5.0), [:β => 1e200, :γ => 1.0])
        sol_ord = solve(p_ord, SellkeOrderStat(); seed = 1)
        @test sol_ord.retcode == SciMLBase.ReturnCode.Success
        @test last(sol_ord[:S]) == 0
    end

    @testset "R26-M27: CHVInversion is invariant to saveat" begin
        rn_td = @reaction_network begin
            β * (1.0 + 0.5 * sin(t)), S + I --> 2I
            γ, I --> R
        end
        p_td = SellkeProblem(rn_td, [:S => 20, :I => 2, :R => 0], (0.0, 5.0), [:β => 0.05, :γ => 0.3])
        cflow = ContinuousFlow([0.0], (dxc, xc, xd, t) -> (dxc[1] = 0.0))
        alg_chv = SellkeHybrid(CHVInversion(); continuous_flow = cflow)
        sol_ref = solve(p_td, alg_chv; seed = 11, save_events = true)
        sol_sv  = solve(p_td, alg_chv; seed = 11, saveat = collect(0.0:0.25:5.0), save_events = true)
        @test sol_ref.n_events == sol_sv.n_events
        @test sol_ref.u[end] == sol_sv.u[end]
        @test length(sol_ref.events.times) == length(sol_sv.events.times)
        @test all(isapprox.(sol_ref.events.times, sol_sv.events.times; atol = 1e-5))
    end

    @testset "R26-M28, R26-M29, R26-L10, R26-L11, R26-L12, R26-L13: Core & RTC helpers" begin
        sir = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        p1 = SellkeProblem(sir, [:S => 9, :I => 1, :R => 0], (0.0, 5.0), [:β => 0.4, :γ => 0.2])
        p2 = SellkeProblem(sir, [:S => 9, :I => 1, :R => 0], (0.0, 5.0), [:γ => 0.2, :β => 0.4])
        @test Sellke.SymbolicIndexingInterface.parameter_values(p1) == Sellke.SymbolicIndexingInterface.parameter_values(p2)

        s_ex = Sellke._exact_sum_f64([1e308, 1e308, -1e308, -1e308, 1.5])
        @test isapprox(s_ex, 1.5; atol = 1e-12)

        cp = Sellke.compile_propensities(p1.report.structural.adapted, p1.report.param_values)
        res_cp = cp([_R26Dual(9.0, 1.0), _R26Dual(1.0, 0.0), _R26Dual(0.0, 0.0)], 0.0)
        @test eltype(res_cp) === _R26Dual
        @test isapprox(res_cp[1].der, 0.4; rtol = 1e-12)

        v_sp = Sellke._safe_scaled_prod(_R26Dual(1e200, 1.0), _R26Dual(1e200, 0.0), _R26Dual(400.0 * log(10.0), 0.0))
        @test isapprox(v_sp.v, 1.0; rtol = 1e-12)
        @test isapprox(v_sp.der, 1e-200; rtol = 1e-12)

        imm = @reaction_network begin
            λ, ∅ --> X
        end
        p_rtc = SellkeProblem(imm, [:X => 0], (-1e308, 1e308), [:λ => 1.0])
        sol_rtc = solve(p_rtc, SellkeRTC(); seed = 1, maxevents = 3)
        @test sol_rtc.retcode == SciMLBase.ReturnCode.MaxIters
        @test all(isfinite, sol_rtc.t)

        dn = DeterministicSellkeNoise(; threshold_mode = :midpoint, n_sus = typemax(Int))
        q_hi = Sellke.draw_exp(dn, Sellke.LANE_Q_ORD, 1, 0, typemax(Int) - 1)
        @test isfinite(q_hi) && q_hi > 0.0
    end
end
