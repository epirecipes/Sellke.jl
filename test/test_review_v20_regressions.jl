using Test
using Sellke
using Catalyst
using Distributions
using SpecialFunctions
using Symbolics
using SciMLBase
using JumpProcesses
using Random

# Exact ForwardDiff 1.5.0 semantics Dual (value+partials == and iszero, lexicographical <)
struct _R20Dual <: Real
    val::Float64
    der::Float64
end
_R20Dual(x::_R20Dual) = x
_R20Dual(x::Real) = _R20Dual(Float64(x), 0.0)
Base.convert(::Type{_R20Dual}, x::_R20Dual) = x
Base.convert(::Type{_R20Dual}, x::Real) = _R20Dual(Float64(x), 0.0)
Base.promote_rule(::Type{_R20Dual}, ::Type{<:Real}) = _R20Dual
Base.float(x::_R20Dual) = x
Base.Float64(x::_R20Dual) = throw(MethodError(Float64, (x,)))
Base.zero(::Type{_R20Dual}) = _R20Dual(0.0, 0.0)
Base.one(::Type{_R20Dual}) = _R20Dual(1.0, 0.0)
Base.iszero(x::_R20Dual) = iszero(x.val) && iszero(x.der)
Base.isone(x::_R20Dual) = isone(x.val) && iszero(x.der)
Base.isfinite(x::_R20Dual) = isfinite(x.val)
Base.isnan(x::_R20Dual) = isnan(x.val)
Base.isinf(x::_R20Dual) = isinf(x.val)
Base.isinteger(x::_R20Dual) = isinteger(x.val) && iszero(x.der)
Base.isless(a::_R20Dual, b::_R20Dual) = a.val < b.val || (a.val == b.val && a.der < b.der)
Base.:<(a::_R20Dual, b::_R20Dual) = isless(a, b)
Base.:<=(a::_R20Dual, b::_R20Dual) = isless(a, b) || (a.val == b.val && a.der == b.der)
Base.:(==)(a::_R20Dual, b::_R20Dual) = a.val == b.val && a.der == b.der
Base.:+(a::_R20Dual, b::_R20Dual) = _R20Dual(a.val + b.val, a.der + b.der)
Base.:-(a::_R20Dual, b::_R20Dual) = _R20Dual(a.val - b.val, a.der - b.der)
Base.:-(a::_R20Dual) = _R20Dual(-a.val, -a.der)
Base.:*(a::_R20Dual, b::_R20Dual) = _R20Dual(a.val * b.val, a.der * b.val + a.val * b.der)
Base.:/(a::_R20Dual, b::_R20Dual) = _R20Dual(a.val / b.val, (a.der * b.val - a.val * b.der) / (b.val * b.val))
Base.inv(a::_R20Dual) = _R20Dual(inv(a.val), -a.der / (a.val * a.val))
Base.abs(a::_R20Dual) = a.val >= 0.0 ? a : -a
Base.sqrt(a::_R20Dual) = _R20Dual(sqrt(a.val), a.der / (2.0 * sqrt(a.val)))
Base.exp(a::_R20Dual) = (e = exp(a.val); _R20Dual(e, e * a.der))
Base.expm1(a::_R20Dual) = _R20Dual(expm1(a.val), exp(a.val) * a.der)
Base.log(a::_R20Dual) = _R20Dual(log(a.val), a.der / a.val)
Base.log1p(a::_R20Dual) = _R20Dual(log1p(a.val), a.der / (1.0 + a.val))
Base.:^(a::_R20Dual, b::_R20Dual) = _R20Dual(a.val^b.val, a.val^b.val * (b.der * log(a.val) + b.val * a.der / a.val))
Base.:^(a::_R20Dual, n::Integer) = _R20Dual(a.val^n, n * a.val^(n - 1) * a.der)
SpecialFunctions.loggamma(a::_R20Dual) = _R20Dual(SpecialFunctions.loggamma(a.val), SpecialFunctions.digamma(a.val) * a.der)
SpecialFunctions.erfc(a::_R20Dual) = _R20Dual(SpecialFunctions.erfc(a.val), -(2.0 / sqrt(π)) * exp(-a.val * a.val) * a.der)
SpecialFunctions.logerfc(a::_R20Dual) = _R20Dual(SpecialFunctions.logerfc(a.val), -(2.0 / sqrt(π)) * exp(-a.val * a.val - SpecialFunctions.logerfc(a.val)) * a.der)

@testset "Round 20 Review Regressions" begin
    @testset "Batch 1: Laplace, Diagnostics, Observations, Distributions & Rare Events" begin
        # R20-H2 & R20-D1: _log1p_ratio_safe & DegreePGF preserve Dual partials + survival_laplace docstring
        h0 = _R20Dual(0.0, 1.0)
        for (m, exp_d1, exp_d2) in (
            (GammaFrailty(2.0), -1.0, 1.5),
            (TweedieFrailty(0.5, 2.0), -0.5, 0.75),
            (DegreePGF(NegativeBinomial(2.0, 0.5)), -2.0, 8.0),
            (BivariateTraitLaplace(; sus_shape = 2.0), -1.0, 1.5),
        )
            @test isapprox(survival_laplace(m, h0).der, exp_d1; atol = 1e-12)
            @test isapprox(survival_laplace_deriv(m, h0).der, exp_d2; atol = 1e-12)
        end
        # DegreePGF boundary Dual derivatives
        p0_d = _R20Dual(0.0, 1.0)
        p1_d = _R20Dual(1.0, 1.0)
        @test isapprox(effective_hazard(DegreePGF(Binomial(3, p0_d; check_args = false)), 1.0).der, 3.0 * exp(-1.0); rtol = 1e-12)
        @test isapprox(effective_hazard(DegreePGF(Binomial(3, p1_d; check_args = false)), 1.0).der, 3.0 * exp(1.0); rtol = 1e-12)
        @test isapprox(remaining_susceptibility_var(DegreePGF(Binomial(3, p0_d; check_args = false)), 1.0).der, 3.0 * exp(-1.0); rtol = 1e-12)
        @test isapprox(remaining_susceptibility_var(DegreePGF(Binomial(3, p1_d; check_args = false)), 1.0).der, -3.0 * exp(1.0); rtol = 1e-12)
        @test isapprox(survival_laplace(DegreePGF(NegativeBinomial(2.0, p1_d; check_args = false)), 1.0).der, 2.0 * (1.0 - exp(-1.0)); rtol = 1e-12)
        eps_d = _R20Dual(0.0, 1.0)
        dnp_d = DiscreteNonParametric([1.0, 2.0], [_R20Dual(1.0, -1.0), eps_d]; check_args = false)
        @test isapprox(effective_hazard(DegreePGF(dnp_d), 1.0).der, exp(-1.0); rtol = 1e-12)
        doc_sl = string(Base.Docs.doc(Base.Docs.Binding(Sellke, :survival_laplace)))
        @test occursin("survival_laplace", doc_sl) && !occursin("No documentation found", doc_sl)

        # R20-H3: large frailty shape k avoids Inf * 0 = NaN and mean * k = Inf
        @test isapprox(Sellke._survival_laplace_d2(GammaFrailty(1e200), 0.0), 1.0; rtol = 1e-12)
        @test isapprox(Sellke._survival_laplace_d2(TweedieFrailty(0.5, 1e200), 0.0), 0.5; rtol = 1e-12)
        @test isapprox(Sellke._survival_laplace_d2(BivariateTraitLaplace(; sus_shape = 1e200), 0.0), 1.0; rtol = 1e-12)
        @test isapprox(infectivity_laplace_deriv(BivariateTraitLaplace(; sus_shape = 1e200), 0.0), -1.0; rtol = 1e-12)
        @test isapprox(effective_hazard(GammaFrailty(1e308; mean_a = 2.0), 0.0), 2.0; rtol = 1e-12)
        @test isapprox(effective_hazard(TweedieFrailty(0.5, 1e308; mean_active = 2.0), 0.0), 1.0; rtol = 1e-12)

        # R20-H4: _log_incbeta_ad & Poisson AD tail (NegativeBinomial r=1, tiny p=1e-18, large n=1e9, Poisson 1e12/1e40)
        nb_r1 = Sellke._logccdf_ad(NegativeBinomial(_R20Dual(1.0, 1.0), 0.5), 0.0)
        @test isapprox(nb_r1.val, log(0.5); atol = 1e-12) && isapprox(nb_r1.der, log(2.0); atol = 1e-12)
        b_tiny = Sellke._logccdf_ad(Binomial(5, _R20Dual(1e-18, 1.0)), 0.0)
        @test isfinite(b_tiny.val) && isapprox(b_tiny.val, log(-expm1(5.0 * log1p(-1e-18))); rtol = 1e-10)
        b_big = Sellke._logccdf_ad(Binomial(1_000_000_001, _R20Dual(0.5, 1.0)), 5e8)
        @test isapprox(b_big.val, -log(2.0); atol = 1e-10) && isfinite(b_big.der) && b_big.der > 0.0
        nb_big = Sellke._logccdf_ad(NegativeBinomial(500_000_001, _R20Dual(0.5, 1.0)), 5e8)
        @test isapprox(nb_big.val, -log(2.0); atol = 1e-10) && isfinite(nb_big.der) && nb_big.der < 0.0
        p_big = Sellke._logccdf_ad(Poisson(_R20Dual(1e12, 1.0)), 1e12)
        @test isapprox(p_big.val, logccdf(Poisson(1e12), 1e12); atol = 1e-10) && isfinite(p_big.der) && p_big.der > 0.0
        p_huge_x = Sellke._logccdf_ad(Poisson(_R20Dual(1.0, 1.0)), 1e40)
        @test !isnan(p_huge_x.val)

        # R20-H5: strict right-censoring (no snapping at tol=0.0) & exact IEEE-754 boundary atom cutoff
        ra = @sellke_network begin
            ~ Binomial(1, 1.0), I --> R
        end
        pa = SellkeProblem(ra, [:I => 1, :R => 0], (0.0, prevfloat(1.0)), [])
        for alg in (SellkeIndividual(), SellkeHybrid())
            s = solve(pa, alg; save_events = true)
            @test isapprox(loglikelihood_sellke_path(s), 0.0; atol = 1e-12)
        end
        for d in (Poisson(1.0), Geometric(0.5), NegativeBinomial(1.0, 0.5), Binomial(1, 1.0),
                  DiscreteNonParametric([1.0, 2.0], [0.5, 0.5]),
                  censored(Exponential(), 0.0, 1.0), truncated(Exponential(), 0.0, 1.0))
            @test isapprox(Sellke._logccdf_ad(d, prevfloat(1.0)), logccdf(d, prevfloat(1.0)); atol = 1e-12)
        end
        # O20-M4: tspan = (100.0, 100.3) vs (0.1, 0.3) boundary atoms sum to probability 1.0
        rd_100 = @sellke_network begin
            ~ DiscreteNonParametric([0.3, 5.0], [0.5, 0.5]), I --> R
        end
        p_100 = SellkeProblem(rd_100, [:I => 1, :R => 0], (100.0, 100.3), [])
        s_100_cens = solve(p_100, SellkeIndividual(); save_events = true, seed = 2)
        # Ensure we test both censored and exited seeds directly via _score_autonomous_censored
        gs_100 = (policy = :competing, rx_idxs = [1], dists = Any[DiscreteNonParametric([0.3, 5.0], [0.5, 0.5])],
                  branch_rx_idxs = Int[], branch_probs = Float64[], branch_dists = Any[],
                  ext_rx_idxs = Int[], ext_dists = Any[])
        @test isapprox(Sellke._score_autonomous_censored(gs_100, 100.3 - 100.0, 0.0, Float64; t_ent = 100.0, t_end = 100.3), log(0.5); atol = 1e-12)
        gs_01 = (policy = :competing, rx_idxs = [1], dists = Any[DiscreteNonParametric([0.2, 5.0], [0.5, 0.5])],
                 branch_rx_idxs = Int[], branch_probs = Float64[], branch_dists = Any[],
                 ext_rx_idxs = Int[], ext_dists = Any[])
        @test isapprox(Sellke._score_autonomous_censored(gs_01, 0.3 - 0.1, 0.0, Float64; t_ent = 0.1, t_end = 0.3), 0.0; atol = 1e-12)

        # R20-H6: _logpmf_negbin_logmean with large ϕ and overflowed ρ * sig
        ll_nb0 = observation_loglikelihood(NegativeBinomialReporting(2.0, 1e308), [1e308], [0])
        @test isfinite(ll_nb0) && isapprox(ll_nb0, -1e308 * log(3.0); rtol = 1e-12)
        ll_nb5 = Sellke._logpmf_negbin_logmean(5, log(1e200) + log(1e200), 1e200)
        @test isfinite(ll_nb5)

        # R20-M2: _safe_logcdf_strict(Truncated), _safe_quantile_right e_back & deep left tail, sample_conditional_residual(LocationScale σ<0)
        @test isapprox(Sellke._safe_logcdf_strict(truncated(Exponential(1.0), 800.0, 900.0), 801.0), log(1.0 - exp(-1.0)); rtol = 1e-10)
        d_ref = 10.0 + (-1.0) * censored(5.0 + (-1.0) * Exponential(1.0), 0.0, 4.0)
        @test isapprox(Sellke._safe_quantile(d_ref, 0.9; e = -log(0.1)), Sellke._safe_quantile(d_ref, 0.9); rtol = 1e-12)
        k_deep = Sellke._safe_quantile_right(Poisson(1000.0), 0.0; logq = -800.0)
        @test isfinite(k_deep) && k_deep < 150.0
        d_ls_tr = LocationScale(1000.0, -1.0, truncated(Exponential(1.0), 800.0, 900.0); check_args = false)
        r_ls = Sellke.sample_conditional_residual(SellkeNoise(1), d_ls_tr, 150.0, Sellke.LANE_DWELL, UInt64(1), 1, 1)
        @test isfinite(r_ls) && r_ls >= 0.0

        # R20-M3: rare_event_final_size :auto tilt overflow fallback
        re_ext = rare_event_final_size(10, 1, 1e-308, Exponential(1e308), 3; N = 11, n_samples = 20, seed = 1)
        @test isfinite(re_ext.prob) && !isnan(re_ext.prob)

        # R20-M4: loglikelihood_jump_path rejects negative rate on unfired enabled reaction
        rn_sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        p_0inf = SellkeProblem(rn_sir, [:S => 5, :I => 1, :R => 0], (0.0, 0.5), [:β => 0.0, :γ => 2.0, :N => 6.0])
        s_0inf = solve(p_0inf, SellkeIndividual(); save_events = true, seed = 1)
        @test loglikelihood_jump_path(s_0inf, [:β => -1.0, :γ => 2.0, :N => 6.0]) == -Inf

        # R20-L1: Euler-Lotka exponential initialization with large scale
        @test isapprox(Sellke._integrate_exp_surv(Exponential(1e308), 2.0), 0.5; rtol = 1e-12)
        el_s = Sellke._sample_euler_lotka_single(SellkeNoise(1), Exponential(1e308), 2.0, UInt64(1), 1)
        @test isfinite(el_s) && el_s > 0.0

        # R20-L2: _score_autonomous_exit rejects τ <= init_age when conditioned = true
        gs_d0 = (policy = :competing, rx_idxs = [1], dists = Any[DiscreteNonParametric([0.0, 2.0], [0.5, 0.5])],
                 branch_rx_idxs = Int[], branch_probs = Float64[], branch_dists = Any[],
                 ext_rx_idxs = Int[], ext_dists = Any[])
        @test Sellke._score_autonomous_exit(gs_d0, 1, 0.0, 0.0, Float64; conditioned = true) == -Inf

        # R20-L3: lognormal_mean_cv Float32 / tiny cv & lognormal_mean_sd extreme ratio
        ln_f32 = lognormal_mean_cv(1.0f0, 1.0f25)
        @test isfinite(ln_f32.μ) && isfinite(ln_f32.σ) && ln_f32.σ > 0
        ln_tiny = lognormal_mean_cv(1.0, 1e-200)
        @test isapprox(ln_tiny.σ, 1e-200; rtol = 1e-12)
        ln_sd = lognormal_mean_sd(1e-300, 1e300)
        @test isfinite(ln_sd.μ) && isfinite(ln_sd.σ) && ln_sd.σ > 0.0

        # R20-L7: gaussian_noise_dim reserves separate group for @flow reaction
        rn_fl_g = @sellke_network begin
            @flow V(t) = 1.0 => -0.1 * V
            β, S + I --> 2I
            λ * V, S --> I
            γ, I --> R
        end
        p_fl_g = SellkeProblem(rn_fl_g, [:S => 5, :I => 1, :R => 0], (0.0, 2.0), [:β => 0.0, :λ => 0.5, :γ => 0.2])
        @test gaussian_noise_dim(p_fl_g).n_groups_per_class >= 2
    end

    @testset "Batch 2: Low-Rank, Converters, Extensions, Volterra & Discrete Methods" begin
        # R20-H1: low-rank recoveries subtract balanced W_inf
        for (mode, w) in ((:single_threshold, 0.098), (:channel_exact, 0.087))
            lr = LowRankContact([0.0; 2.0^100; w * 2.0^100;;], [2.0^-100; 0.0; 0.0;;])
            s_lr = simulate_lowrank(lr, [1], Dirac(10.0), (0.0, 25.0); mode = mode)
            @test s_lr.final_size == 1
        end
        lr_sim = LowRankContact([0.0; 2.0^100;;], [2.0^-100; 0.0;;])
        d_sim = 0.41710361678126595
        s_sim = simulate_lowrank(lr_sim, [1], Dirac(d_sim), (0.0, 20.0); mode = :single_threshold)
        @test isapprox(s_sim.H[1] * 2.0^100, d_sim; rtol = 1e-12)

        # R20-M1: _balance_lowrank_factors never underflows smaller positive factor entries
        ws_u = [0.0; 1e-5; 0.0;;]
        wi_u = [1e-200; 0.0; 1e300;;]
        for mode in (:channel_exact, :single_threshold)
            @test simulate_lowrank(LowRankContact(ws_u, wi_u), [1], Dirac(1e207), (0.0, 1e207); mode = mode).final_size == 1
        end
        @test Sellke.Experimental.lowrank_final_size(Sellke.Experimental.LowRankMixing(ws_u, wi_u), [1], Dirac(1e207)).final_size == 1

        # R20-M5: ODEProblem composes validation callback with user callback; JumpProblem validates accepted steps
        rf = @sellke_network begin
            @flow V(t) = 1.0 => -1.0
            β * V, S --> I
            γ, I --> R
        end
        pf = SellkeProblem(rf, [:S => 10, :I => 0, :R => 0], (0.0, 2.0), [:β => 0.5, :γ => 0.2])
        user_cb = SciMLBase.DiscreteCallback((u, t, i) -> true, i -> nothing)
        op_cb = ODEProblem(pf; callback = user_cb)
        @test op_cb.kwargs[:callback] isa SciMLBase.CallbackSet
        @test_throws DomainError op_cb.kwargs[:callback].discrete_callbacks[1].affect!((u = [10.0, 0.0, 0.0, -1.0], t = 2.0))
        jp_cb = JumpProblem(pf, Direct())
        @test haskey(jp_cb.kwargs, :callback)
        @test_throws DomainError jp_cb.kwargs[:callback].affect!((u = [10.0, 0.0, 0.0, -1.0], t = 2.0))

        # R20-M6: _chain_binomial_step! handles shortened steps & skips partial step in :probability mode
        rn_dec = @reaction_network begin
            γ, I --> ∅
        end
        p_dec = SellkeProblem(rn_dec, [:I => 1000], (0.0, 1.5), [:γ => 1.0])
        dp_prob = DiscreteProblem(p_dec; dt = 1.0, hazard_mode = :probability)
        u_out = zeros(Int, 1)
        dp_prob.f(u_out, [1000], dp_prob.p, 1.0)
        u_after_full = copy(u_out)
        dp_prob.f(u_out, u_after_full, dp_prob.p, 1.5)
        @test u_out == u_after_full

        # R20-M7: discrete_fluctuation_covariance & discrete_weak_derivative_gradient extreme β * dt
        r_cov = discrete_fluctuation_covariance(0.5, 1e-308, 1e308, 0.0, 1; dt = 2.0)
        @test isapprox(r_cov.H[end], 2.0; rtol = 1e-12) && isapprox(r_cov.s[end], 0.5 * exp(-2.0); rtol = 1e-12)
        r_cov0 = discrete_fluctuation_covariance(0.5, 0.0, 1e308, 0.0, 1; dt = 2.0)
        @test all(==(0.0), r_cov0.cov[end])
        r_wd = discrete_weak_derivative_gradient(4, 4, 2e-308, 0.0, 1; dt = 1e308, n_replicates = 1)
        @test isfinite(r_wd.gradient) && r_wd.gradient > 0.0

        # R20-L4: DiscreteProblem rejects non-PRNG noise when rng === nothing
        rn_s = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        p_qmc = SellkeProblem(rn_s, [:S => 10, :I => 1, :R => 0], (0.0, 5.0), [:β => 0.4, :γ => 0.2, :N => 11.0];
                              noise = QMCSellkeNoise(1, 42))
        @test_throws ArgumentError DiscreteProblem(p_qmc)
        @test solve(p_qmc, SellkeChainBinomial(dt = 1.0); seed = 7).retcode == SciMLBase.ReturnCode.Success

        # R20-L5: _is_exact_erlang does not throw InexactError on large Gamma shape
        @test !Sellke._is_exact_erlang(gamma_mean_cv(5.0, 1e-10)).ok

        # R20-L6: Volterra competing-exit routing preserves atom at snapped step edge
        rn_vc = @sellke_network begin
            ~ LocationScale(0.0, 0.1, Poisson(3.0)), I --> R1
            ~ Exponential(1.0), I --> R2
        end
        p_vc = SellkeProblem(rn_vc, [:I => 100, :R1 => 0, :R2 => 0], (0.0, 0.3), [])
        v_sol = to_volterra_flln(p_vc; dt = 0.1)
        @test isapprox(v_sol.u[end][1] + v_sol.u[end][2] + v_sol.u[end][3], 100.0; atol = 1e-6)
        @test v_sol.u[2][2] > 10.0  # atom at 0.1 routed to R1, not lost to R2!

        # R20-D2: JumpProcessesExt transmission-tree error does NOT recommend SellkeOrderStat()
        p_tt = SellkeProblem(rn_s, [:S => 10, :I => 1, :R => 0], (0.0, 5.0), [:β => 0.4, :γ => 0.2, :N => 11.0])
        err_tt = try solve(p_tt, Direct(); save_transmission_tree = true); nothing catch e; e end
        @test err_tt isa ArgumentError && !occursin("SellkeOrderStat", err_tt.msg)
    end

    @testset "Batch 3: Solvers, Classify, DSL, Interventions, Stratify & Adapter" begin
        # R20-H7: CHVInversion with phantom_rate > 0 preserves small-rate events
        rc = @reaction_network begin
            b, S + I --> R + I
            g, I --> R
        end
        tiny = SellkeProblem(rc, [:S => 2, :I => 1, :R => 0], (0.0, 1e19), [:b => 1e-20, :g => 0.0])
        s_chv = solve(tiny, SellkeHybrid(CHVInversion(; phantom_rate = 1e-21)); save_events = true)
        @test length(s_chv.events.times) >= 1

        # R20-M8: Hybrid CalendarTimeInversion & QuadratureInversion subunit horizon
        pt = SellkeProblem(rc, [:S => 2, :I => 1, :R => 0], (0.0, 1e-18), [:b => 1e20, :g => 1.0])
        t_ind = solve(pt, SellkeIndividual(); save_events = true).events.times
        t_cal = solve(pt, SellkeHybrid(CalendarTimeInversion(; abstol = 1e-30, reltol = 1e-12)); save_events = true).events.times
        t_q = solve(pt, SellkeHybrid(QuadratureInversion(; abstol = 1e-30, reltol = 1e-12)); save_events = true).events.times
        @test isapprox(t_cal[1], t_ind[1]; rtol = 1e-8) && isapprox(t_q[1], t_ind[1]; rtol = 1e-8)

        # R20-M9: @branch Catalyst surrogate rates: extreme mixed scales, infinite mean, & Symbolics 7 derivative
        rn_br = @sellke_network begin
            @branch I begin
                w1, ~ Exponential(m1), I --> R1
                w2, ~ Exponential(m2), I --> R2
            end
        end
        ad_br = adapt_reaction_system(rn_br)
        f_w0 = compile_propensities(ad_br, [:w1 => 1.0, :w2 => 0.0, :m1 => 1e-100, :m2 => 1e250])
        @test isapprox(f_w0([1.0, 0.0, 0.0], 0.0)[1], 1e100; rtol = 1e-12)
        f_w310 = compile_propensities(ad_br, [:w1 => 1.0, :w2 => 1e-310, :m1 => 1e-100, :m2 => 1e250])
        r_310 = f_w310([1.0, 0.0, 0.0], 0.0)
        @test isapprox(r_310[1], 1e60; rtol = 1e-10) && isapprox(r_310[2], 1e-250; rtol = 1e-10)
        @test isapprox(Sellke._safe_scaled_div(1.0, 1.0, Inf), 0.0; atol = 0.0)
        @variables a_s b_s
        @test !occursin("Differential", string(Symbolics.derivative(Sellke._safe_div(a_s, b_s), a_s)))

        # R20-M10: _prior_interval_mass_and_sample exact binary search on collapsed lattice
        d_ls1 = LocationScale(1.0, 1e-18, Binomial(300, 0.5))
        w1, s1 = Sellke._prior_interval_mass_and_sample(d_ls1, 1.0, nextfloat(1.0), 0.5)
        @test isapprox(w1, cdf(Binomial(300, 0.5), 111); rtol = 1e-12) && 1.0 <= s1 < nextfloat(1.0)
        d_ls2 = LocationScale(1.0, -1e-20, Binomial(100, 0.5); check_args = false)
        w2, s2 = Sellke._prior_interval_mass_and_sample(d_ls2, 1.0, 2.0, 0.5)
        @test isapprox(w2, 1.0; atol = 1e-12) && 1.0 <= s2 < 2.0

        # R20-M11: final_size pressure avoids intermediate ι * τ overflow
        rp = @sellke_network begin
            @species I(t) [infectivity = Dirac(1e159)]
            β, S + I --> 2I
            ~ Dirac(1e150), I --> R
        end
        pp = SellkeProblem(rp, [:S => 1, :I => 1, :R => 0], (0.0, 2e150), [:β => 1e-310]; seed = 1)
        fs_p = final_size(pp)
        @test fs_p.total_infected == 0 && isapprox(fs_p.total_pressure[:S], 0.1; rtol = 1e-12)

        # R20-M12: overflowing finite hazard sums & OrderStat product & normalized contact weights
        rn2 = @reaction_network begin
            a, S + I --> 2I
            b, S + I --> R + I
            g, I --> R
        end
        pb0 = SellkeProblem(rn2, [:S => 1, :I => 1, :R => 0], (0.0, 0.0), [:a => 1e308, :b => 1e308, :g => 0.1])
        @test pb0.report.level1 === nothing
        pb_t = remake(pb0; tspan = (0.0, 1e-310))
        net2 = complete_network(2; weight = 1.0)
        for alg in (SellkeIndividual(), SellkeOrderStat(), SellkeNetwork(net2),
                    SellkeDiscrete(), SellkeDiscrete(1e-310; contact = net2), SellkeRTC())
            @test solve(pb_t, alg)[:S][end] == 1
        end
        pc0 = SellkeProblem(rc, [:S => 2, :I => 1, :R => 0], (0.0, 0.0), [:b => 1e308, :g => 1.0])
        @test solve(pc0, SellkeOrderStat())[:S][end] == 2
        hh2 = Households([2]; β_local = 100.0, freq_dep_local = false)
        ml2 = MultiLayer(2, [(groups = [[1, 2]], β = 100.0, freq_dep = false)])
        for c in (hh2, ml2), alg in (SellkeNetwork(c), SellkeDiscrete(; contact = c))
            z1 = remake(pb0; tspan = (0.0, 1.0), p = [:a => 1.0, :b => 1.0, :g => 1e-5])
            z2 = remake(pb0; tspan = (0.0, 1.0), p = [:a => 1e308, :b => 1e308, :g => 1e-5])
            @test solve(z1, alg)[:S][end] == solve(z2, alg)[:S][end]
        end

        # R20-M13: graph :probability validates all candidates before returning Inf
        p2_bad = SellkeProblem(rn2, [:S => 1, :I => 1, :R => 0], (0.0, 1.0), [:a => 1.0, :b => 2.0, :g => 0.1])
        @test_throws DomainError solve(p2_bad, SellkeDiscrete(; hazard_mode = :probability, contact = net2))

        # R20-M14 & R20-M15: discrete saveat strict pre-step + maxevents budget respected
        q_disc = remake(p2_bad; p = [:b => 0.0])
        ml1 = MultiLayer(2, [(groups = [[1, 2]], β = 1.0, freq_dep = false)])
        for c in (WellMixed(), net2, Households([2]; β_local = 2.0), ml1)
            a_d = SellkeDiscrete(; hazard_mode = :probability, contact = c)
            @test solve(q_disc, a_d; saveat = [prevfloat(1.0), 1.0])[:S] == [1, 0]
            for lim in (0, 1)
                s_lim = solve(q_disc, a_d; maxevents = lim)
                @test s_lim.n_events <= lim && s_lim.retcode == SciMLBase.ReturnCode.MaxIters
            end
        end
        @test solve(q_disc, SellkeChainBinomial(; hazard_mode = :probability); saveat = [prevfloat(1.0), 1.0]).u == [[1, 1, 0], [0, 2, 0]]
        s_h0 = solve(remake(q_disc; tspan = (0.0, 100.0)), SellkeHybrid(); maxevents = 0)
        @test s_h0.n_events == 0 && s_h0.retcode == SciMLBase.ReturnCode.MaxIters

        # R20-M16 & R20-L8: signed-zero pulse dedup & exponent-scaled composed scale_param
        iv_z = InterventionProgram([pulse_pop(:S, 1; at = 0.0), pulse_pop(:S, 1; at = -0.0)])
        @test length(compile_interventions(iv_z, Dict(:β => 1.0))) == 1
        @test length(compile_interventions(iv_z, Dict(:β => 1.0))[1].state_pulses) == 2
        iv_sc = InterventionProgram([scale_param(:β, 1e-200; during = (1, 2)),
                                     scale_param(:β, 1e-200; during = (1, 2))])
        @test isapprox(compile_interventions(iv_sc, Dict(:β => 1e300))[1].updates[1].second, 1e-100; rtol = 1e-12)

        # R20-M17: stratify drops transitive observables referencing dropped split-param observables
        ro = @sellke_network begin
            @observables begin
                Foo ~ β * I
                Bar ~ Foo + I
            end
            β, I --> R
        end
        rs = stratify(ro, :age => [:a, :b]; split_params = [:β])
        @test isempty(Catalyst.observed(rs))

        # R20-M18: ThinningInversion bound 0.0 rejects small positive hazards
        @test_throws DomainError solve(remake(tiny; tspan = (0.0, 1e21)),
                                       SellkeHybrid(ThinningInversion((xc, xd, t, u) -> 0.0)))

        # R20-L9: rao_blackwell_posterior ESS under tiny equal weights
        rn_rb = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        p_rb = SellkeProblem(rn_rb, [:S => 10, :I => 1, :R => 0], (0.0, 10.0), [:β => 1.0, :N => 11.0, :γ => 1.0])
        r_rb = rao_blackwell_posterior(rn_rb, p_rb.u0, p_rb.p, 10,
                                       DiscreteNonParametric([0.0, 1e10], [1.0, 1e-200]), 2)
        @test isapprox(r_rb.ess, 2.0; rtol = 1e-12)

        # R20-L10: large finite N does not throw InexactError in population-consistency warning
        pn_big = remake(p_rb; p = [:N => 1e30])
        for alg in (SellkeIndividual(), SellkeRTC())
            @test solve(pn_big, alg).retcode == SciMLBase.ReturnCode.Success
        end

        # R20-L11: Dict{Any, Float64} with Symbol keys works & NaN values are rejected in compile_propensities
        ad_rb = p_rb.report.structural.adapted
        m_any = Dict{Any, Float64}(:β => 2.0, :γ => 1.0, :N => 11.0)
        u_any = Dict{Any, Float64}(:S => 10.0, :I => 1.0, :R => 0.0)
        @test remake(p_rb; p = m_any) isa SellkeProblem
        @test remake(p_rb; u0 = u_any) isa SellkeProblem
        @test Sellke.resolve_u0(ad_rb, u_any) == [10, 1, 0]
        @test isapprox(compile_propensities(ad_rb, m_any)(p_rb.u0, 0.0)[1], 20.0 / 11.0; rtol = 1e-12)
        bad_p = copy(p_rb.report.param_values)
        bad_p[ad_rb.parameters[1]] = NaN
        @test_throws Sellke.AdapterError compile_propensities(ad_rb, bad_p)

        # R20-D3: AbstractContactStructure docstring documents real keyword signatures
        doc_c = string(Base.Docs.doc(Base.Docs.Binding(Sellke, :AbstractContactStructure)))
        @test occursin("Households(sizes; β_global", doc_c) && occursin("MultiLayer(N, layers", doc_c)
    end
end
