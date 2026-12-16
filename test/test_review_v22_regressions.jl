using Test
using Sellke
using Catalyst
using Distributions
using SpecialFunctions
using Symbolics
using SciMLBase
using Random

# Exact ForwardDiff 1.5.0 semantics Dual (value+partials ==/iszero/isone, lexicographical <)
struct _R22Dual <: Real
    val::Float64
    der::Float64
end
_R22Dual(x::_R22Dual) = x
_R22Dual(x::Real) = _R22Dual(Float64(x), 0.0)
Base.convert(::Type{_R22Dual}, x::_R22Dual) = x
Base.convert(::Type{_R22Dual}, x::Real) = _R22Dual(Float64(x), 0.0)
Base.promote_rule(::Type{_R22Dual}, ::Type{<:Real}) = _R22Dual
Base.float(x::_R22Dual) = x
Base.Float64(x::_R22Dual) = throw(MethodError(Float64, (x,)))
Base.zero(::Type{_R22Dual}) = _R22Dual(0.0, 0.0)
Base.one(::Type{_R22Dual}) = _R22Dual(1.0, 0.0)
Base.iszero(x::_R22Dual) = iszero(x.val) && iszero(x.der)
Base.isone(x::_R22Dual) = isone(x.val) && iszero(x.der)
Base.isfinite(x::_R22Dual) = isfinite(x.val)
Base.isnan(x::_R22Dual) = isnan(x.val)
Base.isinf(x::_R22Dual) = isinf(x.val)
Base.isinteger(x::_R22Dual) = isinteger(x.val) && iszero(x.der)
Base.isless(a::_R22Dual, b::_R22Dual) = a.val < b.val || (a.val == b.val && a.der < b.der)
Base.:<(a::_R22Dual, b::_R22Dual) = isless(a, b)
Base.:<=(a::_R22Dual, b::_R22Dual) = isless(a, b) || (a.val == b.val && a.der == b.der)
Base.:(==)(a::_R22Dual, b::_R22Dual) = a.val == b.val && a.der == b.der
Base.:+(a::_R22Dual, b::_R22Dual) = _R22Dual(a.val + b.val, a.der + b.der)
Base.:-(a::_R22Dual, b::_R22Dual) = _R22Dual(a.val - b.val, a.der - b.der)
Base.:-(a::_R22Dual) = _R22Dual(-a.val, -a.der)
Base.:*(a::_R22Dual, b::_R22Dual) = _R22Dual(a.val * b.val, a.der * b.val + a.val * b.der)
Base.:/(a::_R22Dual, b::_R22Dual) = _R22Dual(a.val / b.val, (a.der * b.val - a.val * b.der) / (b.val * b.val))
Base.inv(a::_R22Dual) = _R22Dual(inv(a.val), -a.der / (a.val * a.val))
Base.abs(a::_R22Dual) = a.val >= 0.0 ? a : -a
Base.sqrt(a::_R22Dual) = _R22Dual(sqrt(a.val), a.der / (2.0 * sqrt(a.val)))
Base.exp(a::_R22Dual) = (e = exp(a.val); _R22Dual(e, e * a.der))
Base.expm1(a::_R22Dual) = _R22Dual(expm1(a.val), exp(a.val) * a.der)
Base.log(a::_R22Dual) = _R22Dual(log(a.val), a.der / a.val)
Base.log1p(a::_R22Dual) = _R22Dual(log1p(a.val), a.der / (1.0 + a.val))
Base.:^(a::_R22Dual, b::_R22Dual) = _R22Dual(a.val^b.val, a.val^b.val * (b.der * log(a.val) + b.val * a.der / a.val))
Base.:^(a::_R22Dual, n::Integer) = _R22Dual(a.val^n, n * a.val^(n - 1) * a.der)
SpecialFunctions.loggamma(a::_R22Dual) = _R22Dual(SpecialFunctions.loggamma(a.val), SpecialFunctions.digamma(a.val) * a.der)
SpecialFunctions.erfc(a::_R22Dual) = _R22Dual(SpecialFunctions.erfc(a.val), -(2.0 / sqrt(π)) * exp(-a.val * a.val) * a.der)
SpecialFunctions.logerfc(a::_R22Dual) = _R22Dual(SpecialFunctions.logerfc(a.val), -(2.0 / sqrt(π)) * exp(-a.val * a.val - SpecialFunctions.logerfc(a.val)) * a.der)

@testset "Round 22 Review Regressions" begin
    @testset "Batch 1: Slice B & Core Solvers/DSL" begin
        # R22-H1: _safe_scaled_div subnormal ratios & Dual identity partial
        @test isapprox(Sellke._safe_scaled_div(1e-315, 1e-315, 0.0), 1.0; rtol = 1e-12)
        @test isapprox(Sellke._safe_scaled_div(1e308, 1.7e308, 0.0), 1.0 / 1.7; rtol = 1e-12)
        d_sd = Sellke._safe_scaled_div(_R22Dual(1e-310, 1.0), 1.0, 0.0)
        @test d_sd.val == 1e-310 && d_sd.der == 1.0

        # R22-H2: use_l1_B binary-exponent scaling when u_eff sum overflows
        rn_l1 = @sellke_network begin
            @species I1(t) [infectivity = Dirac(1e308)]
            @species I2(t) [infectivity = Dirac(1e308)]
            1.0, S + I1 --> 2I1
            1.0, S + I2 --> 2I2
            1.0, I1 --> R
            1.0, I2 --> R
        end
        p_l1 = SellkeProblem(rn_l1, [:S => 1, :I1 => 1, :I2 => 1, :R => 0], (0.0, 1e-312), [])
        s_l1 = solve(p_l1, SellkeIndividual(); save_events = true)
        @test s_l1.retcode == SciMLBase.ReturnCode.Success
        @test isfinite(s_l1.final_pressure[:S]) && isapprox(s_l1.final_pressure[:S], 2e-4; rtol = 1e-6)

        # R22-M1: [threshold = ...] agents never infected at zero hazard in SellkeHybrid (all 4 inverters)
        rn_th_g = @sellke_network begin
            β/N, S + I --> 2I, [threshold = Gamma(0.1, 1.0)]
            γ, I --> R
        end
        p_th_g = SellkeProblem(rn_th_g, [:S => 10, :I => 0, :R => 0], (0.0, 10.0), [:β => 1.0, :γ => 0.5, :N => 10.0])
        for seed in 1:10
            s_chv = solve(p_th_g, SellkeHybrid(CHVInversion()); seed = seed)
            @test s_chv[:S][end] == 10 && s_chv[:I][end] == 0
        end
        rn_th_geo = @sellke_network begin
            β/N, S + I --> 2I, [threshold = Geometric(0.3)]
            γ, I --> R
        end
        p_th_geo = SellkeProblem(rn_th_geo, [:S => 10, :I => 0, :R => 0], (0.0, 10.0), [:β => 1.0, :γ => 0.5, :N => 10.0])
        @test solve(p_th_geo, SellkeHybrid(CalendarTimeInversion()); seed = 1)[:S][end] == 10
        @test solve(p_th_geo, SellkeHybrid(CHVInversion()); seed = 1)[:S][end] == 10
        @test solve(p_th_geo, SellkeHybrid(QuadratureInversion()); seed = 1)[:S][end] == 10
        @test solve(p_th_geo, SellkeHybrid(AnalyticInversion((u, g, a, b) -> 0.0)); seed = 1)[:S][end] == 10

        # R22-L1: typemax(Int) accepted in both positional and symbolic u0
        rn_ab = @reaction_network begin
            k, A --> B
        end
        p_tmax1 = SellkeProblem(rn_ab, [typemax(Int), 0], (0.0, 1.0), [:k => 1.0])
        p_tmax2 = SellkeProblem(rn_ab, [:A => typemax(Int), :B => 0], (0.0, 1.0), [:k => 1.0])
        @test p_tmax1.u0[1] == typemax(Int) && p_tmax2.u0[1] == typemax(Int)

        # R22-L2: discrete partial-step deferral before MaxIters, zero-duration drain MaxIters, donor pick overflow, NaN step time
        rn_dp = @sellke_network begin
            β/N, S + I --> 2I
            ~ Dirac(1.0), I --> R
            ~ Dirac(3.0), J --> R
        end
        p_dp = SellkeProblem(rn_dp, [:S => 0, :I => 1, :J => 1, :R => 0], (0.0, 2.5), [:β => 0.0, :N => 2.0])
        s_dp = solve(p_dp, SellkeDiscrete(dt = 1.0); maxevents = 1)
        @test s_dp.retcode == SciMLBase.ReturnCode.Success && s_dp.t == [0.0, 1.0, 2.0, 2.5]

        rn_zd = @sellke_network begin
            ~ Dirac(0.0), I --> R
        end
        p_zd = SellkeProblem(rn_zd, [:I => 1, :R => 0], (0.0, 3.0), [])
        s_zd = solve(p_zd, SellkeDiscrete(dt = 1.0); maxevents = 1)
        @test s_zd.retcode == SciMLBase.ReturnCode.Success && s_zd.t == [0.0, 1.0, 2.0, 3.0]

        p_huge_dt = SellkeProblem(rn_ab, [:A => 1, :B => 0], (0.0, 1.5e308), [:k => 1e-308])
        s_huge_dt = solve(p_huge_dt, SellkeDiscrete(dt = 1e308))
        @test all(isfinite, s_huge_dt.t) && s_huge_dt.t[end] == 1.5e308

        # R22-L3: @species with default value + Sellke metadata
        rn_sp_def = @sellke_network begin
            @species S(t) = 99, [susceptibility = Gamma(2.0, 0.5)]
            β/N, S + I --> 2I
            γ, I --> R
        end
        @test has_sellke_metadata(rn_sp_def)
        @test get_sellke_metadata(rn_sp_def).species_specs[:S].susceptibility(Dict{Symbol, Float64}()) == Gamma(2.0, 0.5)

        # R22-L4: RTC relative residual tolerance on large injected budgets
        rn_0x = @reaction_network begin
            k, 0 --> X
        end
        s_0x = simulate_rtc(rn_0x, [:X => 0], (0.0, 5000.0), [:k => 7.0];
                            tape = InjectedRTCTape([[28674.0, 1e9]]))
        @test s_0x.retcode === :Success && s_0x.u[end][1] == 1
    end

    @testset "Batch 2: Slice A & Converters" begin
        # R22-H3: Volterra MixtureModel sharing atom across snapped grid boundary
        d_mix_v = MixtureModel([Dirac(0.30000000000000004), LocationScale(0.0, 0.1, Dirac(3.0))], [0.5, 0.5])
        rn_mv = @reaction_network begin
            1.0, I --> R1
            1.0, I --> R2
        end
        rn_mv_s = with_sellke(rn_mv; exits = Dict((:I => :R1) => d_mix_v, (:I => :R2) => Exponential(1.0)))
        p_mv = SellkeProblem(rn_mv_s, [:I => 10, :R1 => 0, :R2 => 0], (0.0, 0.5), [])
        v_mv = to_volterra_flln(p_mv; dt = 0.1)
        @test all(u -> all(isfinite, u), v_mv.u) && isapprox(sum(v_mv.u[end]), 10.0; atol = 1e-6)

        # R22-H4: _FenwickPool preserves small weights after overflow rescale
        fp = Sellke._FenwickPool()
        Sellke._fenwick_insert!(fp, 1, 1e308)
        Sellke._fenwick_insert!(fp, 2, 1e308)
        Sellke._fenwick_insert!(fp, 3, 1e-20)
        Sellke._fenwick_remove!(fp, 1)
        Sellke._fenwick_remove!(fp, 2)
        @test Sellke._fenwick_sample(fp, 0.5) == 3

        # R22-H5 & R22-M2 & R22-M6: SellkeChainBinomial dt < eps(t0), callback=nothing, subnormal Exponential
        sir = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        p_res = SellkeProblem(sir, [:S => 5, :I => 1, :R => 0], (1e16, 1e16 + 4.0), [:β => 0.1, :γ => 0.2])
        @test_throws DomainError solve(DiscreteProblem(p_res; dt = 0.5), SellkeChainBinomial())
        @test_throws DomainError solve(DiscreteProblem(p_res; dt = 1e-16), SellkeChainBinomial())
        p_cb_ok = SellkeProblem(sir, [:S => 5, :I => 1, :R => 0], (0.0, 5.0), [:β => 0.1, :γ => 0.2])
        dp_cb_n = DiscreteProblem(p_cb_ok; dt = 1.0, callback = nothing)
        @test dp_cb_n.kwargs[:callback] !== nothing
        rn_sub_exp = with_sellke(sir; exits = Dict((:I => :R) => Exponential(1e-320)))
        p_sub_exp = SellkeProblem(rn_sub_exp, [:S => 5, :I => 1, :R => 0], (0.0, 1.0), [:β => 0.1, :γ => 0.2])
        ct_sub = convertible_types(p_sub_exp)
        @test all(c -> c.status !== :exact, ct_sub)

        # R22-H6: to_volterra_fclt stiff driven rates (both finite-h overflowing u*h AND overflowing h=Inf)
        sir_fd = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        p_stiff1 = SellkeProblem(sir_fd, [:S => 100, :I => 10, :R => 0], (0.0, 1.0), [:β => 1e307, :γ => 1.0, :N => 110.0])
        fc_stiff1 = to_volterra_fclt(p_stiff1; dt = 0.25, n_paths = 4, seed = 1)
        @test all(isfinite, fc_stiff1.paths) && all(v -> all(isfinite, v), values(fc_stiff1.mean)) && all(v -> all(isfinite, v), values(fc_stiff1.sd))
        p_stiff2 = SellkeProblem(sir_fd, [:S => 100, :I => 10, :R => 0], (0.0, 1.0), [:β => 1e308, :γ => 1.0, :N => 110.0])
        fc_stiff2 = to_volterra_fclt(p_stiff2; dt = 0.25, n_paths = 4, seed = 1)
        @test fc_stiff2.flln.u[2][1] == 0.0 && all(isfinite, fc_stiff2.paths) && all(v -> all(isfinite, v), values(fc_stiff2.mean)) && all(v -> all(isfinite, v), values(fc_stiff2.sd))

        # R22-H7 & R22-M3: lowrank_epn correlated traits overflow/underflow & Households EPN
        tr_ext = DiscreteTraitMixture([0.5, 0.5], [1e-308, 1.0], [1.0, 1e200])
        fs_ext = final_size_correlated_traits(tr_ext, 10, 2, 1e200, Dirac(1.0); noise = SellkeNoise(1, 1))
        @test fs_ext.final_size == 10
        tr_big = DiscreteTraitMixture([0.5, 0.5], [1e308, 0.0], [1e308, 0.0])
        dr_big = draw_correlated_traits(tr_big, 10; noise = SellkeNoise(1, 1))
        @test isfinite(dr_big.emp_corr) && isapprox(dr_big.emp_corr, 1.0; atol = 1e-12)
        tr_bal = DiscreteTraitMixture([1.0], [1e300], [1e-200])
        sol_bal = simulate_correlated_traits(tr_bal, 5, 1, 1e-200, Dirac(1e105), (0.0, 1e105); noise = SellkeNoise(1, 1))
        @test all(isfinite, sol_bal.t)
        hh_c = Households([2, 2]; β_local = 1e200, β_global = 1e-200)
        epn_hh = build_epn(hh_c, Dirac(1e-310); β_local = 1e110, β_global = 0.0, noise = SellkeNoise(1, 1))
        @test epn_hh.N == 4

        # R22-H8 & R22-M4: simulate_waning MaxIters, tied infections, save_events override, interval integral
        sw_ok = simulate_waning(1, 1, 1.0, Dirac(20.0), ExponentialWaning(0.1), (0.0, 10.0); maxevents = 1, noise = SellkeNoise(1, 1))
        @test sw_ok.retcode == SciMLBase.ReturnCode.Success
        a0_w, a1_w = 1e8, 1e8 + 1e-7
        @test isapprox(Sellke._waning_interval_integral(ExponentialWaning(1.0), a0_w, a1_w), a1_w - a0_w; rtol = 1e-12)
        @test Sellke._waning_interval_integral(ExponentialWaning(1.0), 5.0, 2.0) == 0.0
        rn_wan = @sellke_network begin
            @susceptibility R(a) = 1.0 - exp(-0.1 * a)
            β/N, S + I --> 2I
            γ, I --> R
        end
        p_wan = SellkeProblem(rn_wan, [:S => 5, :I => 1, :R => 0], (0.0, 5.0), [:β => 0.5, :γ => 0.2, :N => 6.0]; save_events = true)
        @test solve(p_wan, SellkeWaning(); save_events = false).retcode == SciMLBase.ReturnCode.Success
        @test solve(p_wan, DeterministicSellke(); save_events = false).retcode == SciMLBase.ReturnCode.Success

        # R22-M5: DeterministicSellke save_transmission_tree + qmc_ensemble opposite-sign & Inf
        p_sir_det = SellkeProblem(sir, [:S => 5, :I => 1, :R => 0], (0.0, 5.0), [:β => 0.3, :γ => 0.2])
        s_det_tt = deterministic_sellke(p_sir_det; save_transmission_tree = true)
        @test s_det_tt.transmission_tree !== nothing
        rn_k = @reaction_network begin
            k, A --> B
        end
        p_k = SellkeProblem(rn_k, [:A => 1, :B => 0], (0.0, 1.0), [:k => 1.0])
        qm1 = qmc_ensemble(p_k, s -> isodd(s.noise.replicate) ? 1e308 : -1e308, 4; n_shifts = 2)
        @test qm1.mean == 0.0 && all(==(0.0), qm1.shift_means) && isapprox(qm1.mc_se_equiv, 1e308 / sqrt(3.0); rtol = 1e-12)
        qm2 = qmc_ensemble(p_k, s -> s.noise.replicate == 1 ? Inf : 1.0, 4; n_shifts = 2)
        @test isinf(qm2.mean) && isnan(qm2.se) && isnan(qm2.vrf_vs_mc)

        # R22-M7: discrete_methods subnormal exp(-h), fluctuation cov dp_di, isfinite guards
        o_sub = build_discrete_sir_oracle(0, 1, 0.0, 745.0 / 1e308; dt = 1e308)
        @test isapprox(o_sub.dP[:γ][2, 1], exp(log(1e308) - 745.0); rtol = 1e-12)
        fc_d = discrete_fluctuation_covariance(0.9, 7.46e-322, 1e308, 0.1, 1; dt = 1e16)
        @test fc_d.cov[2][1, 1] >= 0.0 && isfinite(fc_d.cov[2][1, 1])
        @test_throws ArgumentError build_discrete_sir_oracle(5, 1, 0.5, 0.0; dt = Inf)
        @test_throws ArgumentError discrete_score_gradient(5, 1, 0.5, 0.0, 3; dt = Inf)
        @test_throws ArgumentError discrete_fluctuation_covariance(0.9, 0.1, 0.5, 0.0, 3; dt = Inf)
        @test_throws ArgumentError verify_discrete_dkw_coverage(5, -1, 0.5, 0.2, 3)
    end

    @testset "Batch 3: Slice C & Numerics" begin
        # R22-H9: affine strict ordering, censored mixture atom, affine discrete _logpdf_ad
        da = Distributions.AffineDistribution(1.0, 1.0, Binomial(1, 0.5))
        lo = prevfloat(2.0)
        dca = censored(da; lower = lo)
        @test Sellke._atom_prob_comp(dca, lo) == 0.5
        @test Sellke._atom_prob_comp(dca, 2.0) == 0.5
        sr_da = Sellke.surrogate_rates_competing(UnivariateDistribution[da, Dirac(lo)])
        @test isapprox(sr_da.probs, [0.5, 0.5]; atol = 1e-12)
        mix_c = MixtureModel([Exponential(1.0), Exponential(2.0)], [0.5, 0.5])
        cm_c = censored(mix_c, 1e-20, 2.0)
        @test isapprox(Sellke._atom_prob_comp(cm_c, 1e-20), 7.5e-21; rtol = 1e-12)
        atoms_cm = Float64[]
        Sellke._collect_discrete_atoms!(atoms_cm, [cm_c], 1.0)
        @test atoms_cm == [1e-20]
        @test isapprox(Sellke._logpdf_ad(cm_c, 1e-20), log(7.5e-21); rtol = 1e-12)
        @test isapprox(Sellke._logpdf_ad(1.0 + 0.1 * Poisson(3.0), 1.2), logpdf(Poisson(3.0), 2); atol = 1e-12)

        # R22-H10: competing Pareto divergent mean
        sr_par = Sellke.surrogate_rates_competing([Pareto(0.4), Pareto(0.4)])
        @test isinf(sr_par.mean_min) && sr_par.rates == [0.0, 0.0]

        # R22-H11: bounded discrete truncated Poisson(1000)
        d_tp = truncated(Poisson(1000.0), 0, 2)
        @test isapprox(Sellke._safe_logccdf(d_tp, 1.0), log(500000.0 / 501001.0); rtol = 1e-10)
        @test Sellke._safe_quantile(d_tp, 0.5) == 2.0

        # R22-H12: inference_ncp duplicate priors, monotone neglogccdf, bounded midpoint
        rn_k = @reaction_network begin
            k, A --> B
        end
        p_k = SellkeProblem(rn_k, [:A => 1, :B => 0], (0.0, 1.0), [:k => 1.0])
        @test_throws ArgumentError ncp_smc(p_k, [:k => Uniform(1.0, 2.0), :k => Uniform(3.0, 4.0)], s -> 0.0; n_particles = 16, n_rejuv = 0)
        @test Sellke._std_norm_neglogccdf(-39.0) < Sellke._std_norm_neglogccdf(-38.0)
        x_mid, lj_mid = Sellke._from_unconstrained(Sellke._make_bijection(Uniform(-1e308, 1e308)), 0.0)
        @test x_mid == 0.0 && isapprox(lj_mid, log(5e307); rtol = 1e-12)

        # R22-H13: observations integer overflow, grid-snap vs event replay, Poisson underflow, NegBin large y
        @test isapprox(observation_loglikelihood(PoissonReporting(2), [2^62], [0]), -Float64(2) * Float64(2^62); rtol = 1e-12)
        @test isapprox(observation_loglikelihood(NegativeBinomialReporting(2, 1.0), [2^62], [0]),
                       observation_loglikelihood(NegativeBinomialReporting(2.0, 1.0), [Float64(2^62)], [0]); rtol = 1e-12)
        sol_a = solve(p_k, SellkeIndividual(); save_events = true)
        t_ev = sol_a.events.times[1]
        sol_b = solve(p_k, SellkeIndividual(); save_events = true, saveat = [0.0, t_ev, 1.0])
        @test observed_signal(sol_a, [prevfloat(t_ev)]; species = :B, mode = :prevalence) == [0.0]
        @test observed_signal(sol_b, [prevfloat(t_ev)]; species = :B, mode = :prevalence) == [0.0]
        @test isapprox(observation_loglikelihood(PoissonReporting(1e-200), [1e-200], [1]), -921.0340371976183; rtol = 1e-12)
        @test isapprox(observation_loglikelihood(NegativeBinomialReporting(2.0, 2.0), [1e308], [10^18]),
                       Float64(log(big(10)^18 + 1) - 2 * log(big"1e308")); rtol = 1e-12)

        # R22-M8: diagnostics sellke_residuals overflow, net_jump a_match overflow, LocationScale partype
        rs_ov = @reaction_network begin
            b, X + Y --> 2Y
            k, X + Y --> 2Y
            g, Y --> Z
        end
        ps_ov = SellkeProblem(rs_ov, [1, 1, 0], (0.0, 1e-310), [:b => 1e308, :k => 1e308, :g => 1.0])
        ss_ov = solve(ps_ov, SellkeIndividual(); save_events = true)
        @test isapprox(sellke_residuals(ss_ov).total_hazard, ss_ov.final_pressure[:X]; rtol = 1e-10)
        s2_ov = solve(remake(ps_ov; tspan = (0.0, 1e-307)), SellkeIndividual(); save_events = true)
        @test isapprox(loglikelihood_jump_path(s2_ov; net_jump = true), loglikelihood_jump_path(s2_ov) + log(2.0); rtol = 1e-12)
        lc_aff = Sellke._logccdf_ad(Distributions.AffineDistribution(0.1, 0.1, Poisson(_R22Dual(3.0, 1.0))), 0.3)
        @test lc_aff isa _R22Dual && isapprox(lc_aff.der, Sellke._logccdf_ad(Poisson(_R22Dual(3.0, 1.0)), 1.0).der; rtol = 1e-12)

        # R22-M9: autonomous Markov rate overflow, conflicting with_sellke dest, collapsed censored residual, _integrate_exp_surv
        rd2 = @reaction_network begin
            k, A --> B
            k, A --> C
        end
        pd2 = SellkeProblem(rd2, [1, 0, 0], (0.0, 1e-320), [:k => 1e308])
        @test isempty(solve(pd2, SellkeIndividual(); save_events = true).events.times)
        @test_throws ArgumentError with_sellke(rd2; exits = Dict((:A => :B) => PassageSpec(Dirac(5.0); dest = :C)))
        @test Sellke.sample_conditional_residual(SellkeNoise(), censored(Uniform(0.0, 1.0), 2.0, 2.0), 2.0,
                                                 Sellke.LANE_DWELL, UInt64(1), 0, 1; inclusive = true) == 0.0
        @test isapprox(Sellke._integrate_exp_surv(Uniform(0.0, 1e20), 1.0), 1.0; rtol = 1e-6)

        # R22-M10: Laplace Binomial small H, DiscreteNonParametric Dual exp(705), Gamma/Tweedie overflow, Geometric, ODE I0=1e-18, DegreePGF integer check
        @test isapprox(survival_laplace(DegreePGF(Binomial(10^18, 0.5)), 1e-18), exp(-0.5); rtol = 1e-12)
        @test isapprox(survival_laplace(DegreePGF(Binomial(1, _R22Dual(0.5, 1.0); check_args = false)), 1e-18).der, -1e-18; rtol = 1e-10)
        m0_d = DegreePGF(DiscreteNonParametric([0, 1], [_R22Dual(0.0, 1.0), _R22Dual(1.0, -1.0)]; check_args = false))
        @test isapprox(effective_hazard(m0_d, 705.0).der, -exp(705.0); rtol = 1e-12)
        @test isapprox(remaining_susceptibility_var(m0_d, 705.0).der, exp(705.0); rtol = 1e-12)
        @test isapprox(survival_laplace(GammaFrailty(0.001; mean_a = 1e200), 1e200), 0.3953666200681279; rtol = 1e-12)
        @test isapprox(remaining_susceptibility_var(TweedieFrailty(0.0, 1e308; mean_active = 1e154), 1e154), 0.25; rtol = 1e-12)
        @test isapprox(survival_laplace_deriv(DegreePGF(Geometric(1e-200)), 0.0), -1e200; rtol = 1e-12)
        o_sm = laplace_sellke_ode(HomogeneousSusceptibility(), 2.0, 1.0, (0.0, 100.0); I0 = 1e-18)
        @test o_sm.I[1] == 1e-18 && o_sm.S[end] < 0.3
        @test_throws ArgumentError DegreePGF(DiscreteNonParametric([0.0, 0.5], [0.5, 0.5]))

        # R22-M11: experimental lowrank_final_size overflow & DSA tail log-likelihood
        mix_ex = Sellke.Experimental.LowRankMixing([1e200; 1e-310;;], [1e200; 0.0;;])
        @test Sellke.Experimental.lowrank_final_size(mix_ex, [1], Dirac(1e109)).final_size == 0
        ll800 = Sellke.Experimental.dsa_loglikelihood(Sellke.Experimental.DSASpec(1.0, 2.0, 1.0), [800.0], 810.0)
        ll810 = Sellke.Experimental.dsa_loglikelihood(Sellke.Experimental.DSASpec(1.0, 2.0, 1.0), [810.0], 810.0)
        @test isfinite(ll800) && isfinite(ll810) && (ll800 - ll810 >= 10.0)

        # R22-M12: gradients & sensitivity (cavity boundary T, split/aux overflow, SE & counterfactual diff/corr)
        T_cav = draw_exp(SellkeNoise(), Sellke.LANE_Q_IND, 2, 0, 1)
        cav_b = network_sir_cavity_exact([0.0 0.0; 1.0 0.0], [0.0, 0.0], [1], T_cav; n_replicates = 1)
        @test cav_b.expected_infected_indicator == 1.0 && cav_b.pathwise_identity_matches == 1
        rn_sp2 = @reaction_network begin
            k, A --> B
            k, C --> D
        end
        p_sp2 = SellkeProblem(rn_sp2, [1, 0, 1, 0], (0.0, 1e-320), [:k => 1e308])
        @test length(simulate_split_coupled(p_sp2, p_sp2; save_path = true).t) == 2
        @test coupled_fd_gradient(p_sp2, :k, u -> Float64(u[4]); coupling = :split, h = 1e305, n_replicates = 4).value == 0.0
        @test auxiliary_path_gradient(p_sp2, :k, u -> Float64(u[4]); n_replicates = 4).value == 0.0
        ge_big = Sellke._make_gradient_estimate(:k, :test, [1e200, 0.0], [1e200, 0.0], time())
        @test isapprox(ge_big.value_se, 5e199; rtol = 1e-12) && isapprox(ge_big.se, 5e199; rtol = 1e-12)
        cf_pair = Sellke._summarize_counterfactual([1e16, 1e16], [1e16, 1e16 + 2.0])
        @test cf_pair.mean_diff == 1.0 && cf_pair.se_diff == 1.0
        cf_big = Sellke._summarize_counterfactual([0.0, 1e100], [0.0, 1e100])
        @test isapprox(cf_big.corr, 1.0; atol = 1e-12)

        # R22-M13: oracles reflected Bernoulli & rare_events large n / Dirac underflow / tilted scale overflow
        d_rb = Distributions.AffineDistribution(1.0, -1.0, Binomial(1, 0.5))
        @test isapprox(ball_final_size_exact(1, 1, 1e30, 2, d_rb), [0.5, 0.5]; atol = 1e-12)
        n_rb = 10^16
        @test isapprox(rb_order_stat_prob([1.0 / n_rb, 2.0 / n_rb], n_rb),
                       1.0 - exp(-1.0) - n_rb * expm1(1.0 / n_rb) * exp(-2.0); rtol = 1e-10)
        @test isapprox(rare_event_final_size(1, 1, nextfloat(0.0), Dirac(1e308), 1).prob, 2.4703282292062323e-16; rtol = 1e-10)
        @test_throws ArgumentError rare_event_final_size(1, 1, 1e-308, Exponential(1e308), 1; tilt = 6e-309, n_samples = 10)

        # R22-L5: draw_categorical BigFloat weights
        @test draw_categorical(SellkeNoise(), [big"1e-400", big"1e-400"], 1, 0, 1) ==
              draw_categorical(SellkeNoise(), [1.0, 1.0], 1, 0, 1)
    end
end
