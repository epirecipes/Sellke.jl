using Test
using Catalyst
using Distributions
using Random
using SciMLBase
using Sellke

# Minimal local forward-mode dual number (no ForwardDiff dependency in test env)
struct _R17Dual <: Real
    val::Float64
    der::Float64
end
_R17Dual(d::_R17Dual) = d
_R17Dual(x::Real) = _R17Dual(Float64(x), 0.0)
Base.float(d::_R17Dual) = d
Base.Float64(d::_R17Dual) = d.val
Base.promote_rule(::Type{_R17Dual}, ::Type{T}) where {T <: Real} = _R17Dual
Base.convert(::Type{_R17Dual}, x::Real) = _R17Dual(Float64(x), 0.0)
Base.convert(::Type{_R17Dual}, d::_R17Dual) = d
Base.zero(::Type{_R17Dual}) = _R17Dual(0.0, 0.0)
Base.one(::Type{_R17Dual}) = _R17Dual(1.0, 0.0)
Base.iszero(d::_R17Dual) = iszero(d.val) && iszero(d.der)
Base.isfinite(d::_R17Dual) = isfinite(d.val) && isfinite(d.der)
Base.isinf(d::_R17Dual) = isinf(d.val)
Base.isnan(d::_R17Dual) = isnan(d.val) || isnan(d.der)
Base.abs(d::_R17Dual) = d.val >= 0.0 ? d : _R17Dual(-d.val, -d.der)
Base.:-(d::_R17Dual) = _R17Dual(-d.val, -d.der)
Base.:+(a::_R17Dual, b::_R17Dual) = _R17Dual(a.val + b.val, a.der + b.der)
Base.:-(a::_R17Dual, b::_R17Dual) = _R17Dual(a.val - b.val, a.der - b.der)
Base.:*(a::_R17Dual, b::_R17Dual) = _R17Dual(a.val * b.val, a.val * b.der + a.der * b.val)
Base.:/(a::_R17Dual, b::_R17Dual) = _R17Dual(a.val / b.val, (a.der * b.val - a.val * b.der) / (b.val * b.val))
Base.:^(a::_R17Dual, b::_R17Dual) = _R17Dual(a.val^b.val, a.val^b.val * (b.der * log(a.val) + b.val * a.der / a.val))
Base.:^(a::_R17Dual, n::Integer) = _R17Dual(a.val^n, n == 0 ? 0.0 : Float64(n) * a.val^(n - 1) * a.der)
Base.exp(d::_R17Dual) = (e = exp(d.val); _R17Dual(e, e * d.der))
Base.expm1(d::_R17Dual) = _R17Dual(expm1(d.val), exp(d.val) * d.der)
Base.log(d::_R17Dual) = _R17Dual(log(d.val), d.der / d.val)
Base.log1p(d::_R17Dual) = _R17Dual(log1p(d.val), d.der / (1.0 + d.val))
Base.sqrt(d::_R17Dual) = (s = sqrt(d.val); _R17Dual(s, d.der / (2.0 * s)))
Base.inv(d::_R17Dual) = _R17Dual(inv(d.val), -d.der / (d.val * d.val))
Base.:<(a::_R17Dual, b::_R17Dual) = a.val < b.val
Base.:<=(a::_R17Dual, b::_R17Dual) = a.val <= b.val
Base.:(==)(a::_R17Dual, b::_R17Dual) = a.val == b.val
Sellke._primal_f64(d::_R17Dual) = d.val

@testset "Round 17 Regressions & Composition Fuzz Suite" begin
    # =========================================================================
    # Batch 1 — Unified Distribution Wrapper & Noise Core
    # =========================================================================
    @testset "R17-Batch1: Distribution Wrappers & Noise" begin
        # R17-H1: _prob_at_inf on Truncated wrappers
        @test Sellke._prob_at_inf(truncated(Exponential(Inf), 1.0, Inf)) == 1.0
        @test Sellke._prob_at_inf(truncated(Exponential(Inf), 1.0, 5.0)) == 0.0
        d_mix_inf = MixtureModel([Exponential(Inf), Exponential(1.0)], [0.4, 0.6])
        p_inf_tr = Sellke._prob_at_inf(truncated(d_mix_inf, 2.0, Inf))
        p_exp_gt2 = 0.6 * exp(-2.0)
        @test isapprox(p_inf_tr, 0.4 / (0.4 + p_exp_gt2); rtol = 1e-12)

        # R17-H2: sample_conditional_residual on Censored (inclusive=true), LocationScale, far-tail Truncated
        ns_r = SellkeNoise(1701, 1)
        d_cens0 = censored(Normal(0.0, 1.0), lower = 0.0)
        draws_inc = [Sellke.sample_conditional_residual(ns_r, d_cens0, 0.0, Sellke.LANE_DWELL, UInt64(k), 0, 1; inclusive = true) for k in 1:400]
        @test count(==(0.0), draws_inc) > 120  # ~50% atom at 0
        draws_str = [Sellke.sample_conditional_residual(ns_r, d_cens0, 0.0, Sellke.LANE_DWELL, UInt64(k), 0, 2; inclusive = false) for k in 1:200]
        @test all(>(0.0), draws_str)

        # Scaled discrete LocationScale preserves fractional lattice (no integer rounding)
        d_ls_disc = LocationScale(2.0, 0.5, Binomial(4, 0.5))
        r_ls = [Sellke.sample_conditional_residual(ns_r, d_ls_disc, 2.25, Sellke.LANE_DWELL, UInt64(k), 0, 3) for k in 1:200]
        @test all(x -> any(isapprox(x, t - 2.25; atol = 1e-12) for t in (2.5, 3.0, 3.5, 4.0)), r_ls)

        # Negative-scale LocationScale
        d_neg = 3.0 + (-0.5) * Uniform(0.0, 4.0)  # support [1.0, 3.0]
        @test isapprox(Sellke._safe_ccdf(d_neg, 1.5), 0.75; atol = 1e-12)
        r_neg = [Sellke.sample_conditional_residual(ns_r, d_neg, 1.5, Sellke.LANE_DWELL, UInt64(k), 0, 4) for k in 1:100]
        @test all(x -> 0.0 <= x <= 1.5 + 1e-12, r_neg)

        # LocationScale with age_sub < 0 (age < μ)
        d_shift = LocationScale(5.0, 1.0, Exponential(2.0))
        r_sh = Sellke.sample_conditional_residual(ns_r, d_shift, 2.0, Sellke.LANE_DWELL, UInt64(1), 0, 5)
        @test isfinite(r_sh) && r_sh >= 3.0 - 1e-12

        # Far-tail Truncated{LocationScale{Geometric}}
        d_ft = truncated(LocationScale(0.0, 0.25, Geometric(0.5)), 20.0, 22.0)
        r_ft = [Sellke.sample_conditional_residual(ns_r, d_ft, 20.5, Sellke.LANE_DWELL, UInt64(k), 0, 6) for k in 1:50]
        @test all(x -> isfinite(x) && 0.0 <= x <= 1.5 + 1e-12, r_ft)

        # R17-H3: _inv_dwell on discrete MixtureModel, Truncated{<:Discrete}, far-tail Truncated{<:Continuous}
        dm = MixtureModel([Poisson(2.0), Geometric(0.4)], [0.5, 0.5])
        q_dm = Sellke._inv_dwell(dm, -log(0.3), 0.7)
        @test isfinite(q_dm) && isinteger(q_dm)
        dt_disc = truncated(Geometric(0.5), 2, 6)
        @test Sellke._inv_dwell(dt_disc, log(2.0), 0.5) in (2.0, 3.0, 4.0, 5.0, 6.0)
        dt_far = truncated(Exponential(1.0), 100.0, Inf)
        q_far = Sellke._inv_dwell(dt_far, log(2.0), 0.5)
        @test isfinite(q_far) && isapprox(q_far, 100.0 + log(2.0); rtol = 1e-10)

        # draw_categorical overflow-free on [1e308, 1e308]
        ns = SellkeNoise(17, 1)
        idx_cat = Sellke.draw_categorical(ns, [1e308, 1e308], 1, 0, 1)
        @test idx_cat in (1, 2)

        # R17-H4: _safe_logccdf MixtureModel & Truncated & carry_conditional_residual Exponential(Inf)
        dm_far = MixtureModel([Exponential(1.0), Exponential(2.0)], [0.5, 0.5])
        @test isapprox(Sellke._safe_logccdf(dm_far, 800.0), log(0.5) - 400.0; rtol = 1e-10)
        @test Sellke._safe_ccdf(dt_far, 102.0) ≈ exp(-2.0)
        @test Sellke.carry_conditional_residual(Exponential(Inf), Exponential(2.0), 5.0, 10.0; u_carry = 0.5) < Inf

        # R17-M1: with_sellke rejects unmatched specs
        rn_s = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        @test_throws ArgumentError with_sellke(rn_s; exits = [(:E => :I) => Gamma(2.0, 1.0)])
    end

    # =========================================================================
    # Batch 2 — Core Solvers & Classification
    # =========================================================================
    @testset "R17-Batch2: Solvers & Classification" begin
        # R17-H5: SellkeOrderStat distinct entity IDs across sibling driven groups (independent dwell draws!)
        rn_2g = @sellke_network begin
            β1 / N, S + I --> E1 + I
            β2 / N, S + I --> E2 + I
            ~ Gamma(3.0, 1.0), E1 --> R
            ~ Gamma(3.0, 1.0), E2 --> R
            ~ Exponential(2.0), I --> R
        end
        p_2g = SellkeProblem(rn_2g, [:S => 40, :I => 4, :E1 => 0, :E2 => 0, :R => 0], (0.0, 30.0),
                             [:β1 => 0.4, :β2 => 0.4, :N => 44.0]; seed = 1702)
        sol_os = solve(p_2g, SellkeOrderStat(); save_events = true)
        @test sol_os.retcode === SciMLBase.ReturnCode.Success
        # First E1 entry & exit dwell must NOT equal first E2 entry & exit dwell (previously collided on rank_g=1!)
        k_e1_in  = findfirst(==(1), sol_os.events.reaction_ids)
        k_e2_in  = findfirst(==(2), sol_os.events.reaction_ids)
        k_e1_out = findfirst(==(3), sol_os.events.reaction_ids)
        k_e2_out = findfirst(==(4), sol_os.events.reaction_ids)
        @test k_e1_in !== nothing && k_e2_in !== nothing && k_e1_out !== nothing && k_e2_out !== nothing
        @test !isapprox(sol_os.events.times[k_e1_out] - sol_os.events.times[k_e1_in],
                        sol_os.events.times[k_e2_out] - sol_os.events.times[k_e2_in]; atol = 1e-12)

        # R17-H6: pure counter increment classified as :entry; ifelse step not misclassified as linear
        rn_cnt = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            r_t, I --> I + Tests
        end
        rep_cnt = classify(rn_cnt, [:β => 0.3, :γ => 0.1, :r_t => 0.2, :N => 100.0])
        @test rep_cnt.structural.reaction_kinds[3] === :entry

        rn_step = @reaction_network begin
            ifelse(I > 0, β, 0.0) * S / N, S + I => 2I
            γ, I --> R
        end
        rep_step = classify(rn_step, [:β => 0.3, :γ => 0.1, :N => 100.0])
        @test rep_step.level !== :final_size

        # R17-H7: AnalyticInversion rejects [infectivity]
        rn_het = @sellke_network begin
            @species S(t)
            @species I(t) [infectivity = Gamma(0.5, 2.0)]
            @species R(t)
            β / N, S + I --> 2I
            γ, I --> R
        end
        p_het = SellkeProblem(rn_het, [:S => 30, :I => 3, :R => 0], (0.0, 20.0), [:β => 0.4, :γ => 0.2, :N => 33.0])
        @test_throws ArgumentError solve(p_het, SellkeHybrid(AnalyticInversion((u, t0, t1) -> t1 - t0)))

        # R17-H8: SellkeDiscrete zero-duration Dirac(0.0) founder drain before t0 save on Network & Households
        rn_d0 = @sellke_network begin
            β, S + I --> 2I
            ~ Dirac(0.0), I --> R
        end
        net4 = NetworkContact(4, [[(2, 1.0)], [(1, 1.0), (3, 1.0)], [(2, 1.0), (4, 1.0)], [(3, 1.0)]])
        p_d0 = SellkeProblem(rn_d0, [:S => 3, :I => 1, :R => 0], (0.0, 5.0), [:β => 0.5]; seed = 1703)
        sol_dn = solve(p_d0, SellkeDiscrete(; dt = 1.0, contact = net4))
        @test sol_dn[:I][1] == 0 && sol_dn[:R][1] == 1
        hh4 = Households([2, 2]; β_local = 0.5, β_global = 0.1)
        sol_dh = solve(p_d0, SellkeDiscrete(; dt = 1.0, contact = hh4))
        @test sol_dh[:I][1] == 0 && sol_dh[:R][1] == 1

        # R17-H9: SellkeNetwork β=0 fallback & final_size transient severity with closed non-infectious cycle
        p_b0 = SellkeProblem(rn_d0, [:S => 3, :I => 1, :R => 0], (0.0, 5.0), [:β => 0.0]; seed = 1704)
        sol_nb0 = solve(p_b0, SellkeNetwork(net4))
        @test sol_nb0.retcode === SciMLBase.ReturnCode.Success
        @test sol_nb0[:S][end] == 3

        rn_cyc = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> H
            δ, H --> R1
            r12, R1 --> R2
            r21, R2 --> R1
        end
        p_cyc = SellkeProblem(rn_cyc, [:S => 20, :I => 2, :H => 0, :R1 => 0, :R2 => 0], (0.0, Inf),
                              [:β => 0.5, :γ => 0.2, :δ => 0.5, :r12 => 0.1, :r21 => 0.1, :N => 22.0]; seed = 1705)
        fs_cyc = final_size(p_cyc)
        @test isfinite(fs_cyc.severity[:H]) && fs_cyc.severity[:H] > 0.0
        @test isinf(fs_cyc.severity[:R1]) && isinf(fs_cyc.severity[:R2])
    end

    # =========================================================================
    # Batch 3 — Laplace, Diagnostics, Oracles & Observations
    # =========================================================================
    @testset "R17-Batch3: Laplace, Diagnostics, Oracles & Observations" begin
        # R17-H10: Dual promotion, H=Inf limits, BivariateTraitLaplace max-scale, Erlang(1) CM
        @test is_completely_monotone(MultiHitThreshold(Erlang(1, 2.0)))
        @test !is_completely_monotone(MultiHitThreshold(Erlang(2, 1.0)))
        btl = BivariateTraitLaplace([1e308, 1e308], [0.0, 2.0], [1.0, 3.0])
        @test isapprox(sum(btl.probs), 1.0; atol = 1e-12)
        @test survival_laplace(btl, Inf) == 0.5
        @test survival_laplace_deriv(btl, Inf) == 0.0
        @test infectivity_laplace(btl, Inf) == 0.5

        # Dual derivatives on LeakyVaccine, AllOrNothingVaccine, InverseGaussianFrailty, TweedieFrailty
        c_d = _R17Dual(0.6, 1.0)
        e_d = _R17Dual(0.7, 0.0)
        lv_d = LeakyVaccine(c_d, e_d)
        h_lv = effective_hazard(lv_d, 1.5)
        eps_fd = 1e-6
        fd_lv = (effective_hazard(LeakyVaccine(0.6 + eps_fd, 0.7), 1.5) -
                 effective_hazard(LeakyVaccine(0.6 - eps_fd, 0.7), 1.5)) / (2 * eps_fd)
        @test isapprox(h_lv.der, fd_lv; rtol = 1e-5)

        # LeakyVaccine efficacy == 1.0 Dual derivative w.r.t. efficacy at H = 2.0
        lv_e1 = LeakyVaccine(_R17Dual(0.5, 0.0), _R17Dual(1.0, 1.0))
        @test isapprox(survival_laplace(lv_e1, 2.0).der, 0.5 * 2.0; rtol = 1e-10)
        @test effective_hazard(LeakyVaccine(0.5, 0.5), Inf) == 0.5
        @test remaining_susceptibility_var(LeakyVaccine(0.5, 0.5), Inf) == 0.0

        # InverseGaussianFrailty at H = 0 (Dual param) and H = Inf
        ig_d = InverseGaussianFrailty(_R17Dual(0.5, 0.0); mean_a = _R17Dual(1.2, 1.0))
        @test survival_laplace_deriv(ig_d, 0.0).der == -1.0
        @test survival_laplace(InverseGaussianFrailty(0.5), Inf) == 0.0
        @test effective_hazard(InverseGaussianFrailty(0.5), Inf) == 0.0
        @test remaining_susceptibility_var(InverseGaussianFrailty(0.5), Inf) == 0.0

        # TweedieFrailty exact large-H & p_immune = 0 parity with GammaFrailty
        tw0 = TweedieFrailty(0.0, 2.0; mean_active = 1.5)
        gf = GammaFrailty(2.0; mean_a = 1.5)
        @test isapprox(effective_hazard(tw0, 1e6), effective_hazard(gf, 1e6); rtol = 1e-12)
        @test isapprox(remaining_susceptibility_var(tw0, 1e6), remaining_susceptibility_var(gf, 1e6); rtol = 1e-12)

        # MultiHitThreshold Weibull(3) derivative at H = 0 and Censored atom at H = 0
        m_w3 = MultiHitThreshold(Weibull(3.0, 2.0))
        @test isapprox(remaining_susceptibility_var(m_w3, _R17Dual(0.0, 1.0)).der, -6.0 / 8.0; rtol = 1e-12)
        m_c0 = MultiHitThreshold(censored(Normal(0.0, 1.0), lower = 0.0))
        @test isapprox(survival_laplace(m_c0, 0.0), 0.5; atol = 1e-12)

        # DegreePGF H = Inf & small-H precision
        dp_dnp = DegreePGF(DiscreteNonParametric([0, 1, 2], [0.2, 0.5, 0.3]))
        @test isapprox(survival_laplace(dp_dnp, Inf), 0.2; atol = 1e-12)
        @test isapprox(excess_degree_pgf(dp_dnp, Inf), 0.5 / mean_susceptibility(dp_dnp); atol = 1e-12)
        dp_pos = DegreePGF(DiscreteNonParametric([1, 3], [0.4, 0.6]))
        @test effective_hazard(dp_pos, Inf) == 1.0
        @test remaining_susceptibility_var(dp_pos, Inf) == 0.0

        # dwell_laplace fixes (Binomial p=1, Censored, LocationScale 0*Inf, Pareto s>0)
        @test isapprox(dwell_laplace(Binomial(3, 1.0), 0.5), exp(-1.5); rtol = 1e-12)
        @test isapprox(dwell_laplace(censored(Normal(0.0, 1.0), lower = 0.0), 1.0),
                       0.5 + exp(0.5) * ccdf(Normal(0.0, 1.0), 1.0); rtol = 1e-10)
        ls_cancel = LocationScale(-1000.0, 1.0, Uniform(1000.0, 1001.0))
        @test isapprox(dwell_laplace(ls_cancel, 1.0), 1.0 - exp(-1.0); rtol = 1e-8)
        lp_par = dwell_laplace(Pareto(0.1, 1.0), 1.0)
        @test isfinite(lp_par) && 0.0 < lp_par < 1.0

        # R17-H11: diagnostics.jl Censored tol_lo/tol_hi, lo==hi, LocationScale atom Jacobian, MixtureModel, _logsumexp_weighted
        d_c_wide = censored(Exponential(1.0), 0.0, 1e6)
        @test isapprox(Sellke._logpdf_ad(d_c_wide, 1e-10), -1e-10; atol = 1e-9)  # NOT snapped to lo=0!
        d_c_deg = censored(Exponential(1.0), 2.0, 2.0)
        @test Sellke._logpdf_ad(d_c_deg, 2.0) == 0.0
        @test Sellke._logccdf_ad(d_c_deg, 1.0) == 0.0
        @test Sellke._logccdf_ad(d_c_deg, 2.0) == -Inf
        # LocationScale wrapping Dirac / discrete: NO -log(σ) Jacobian!
        @test Sellke._logpdf_ad(LocationScale(1.0, 3.0, Dirac(2.0)), 7.0) == 0.0
        @test isapprox(Sellke._logpdf_ad(LocationScale(1.0, 2.0, Bernoulli(0.3)), 3.0), log(0.3); atol = 1e-12)
        # Mixed continuous + atomic MixtureModel: at atom, point mass only!
        d_mix_a = MixtureModel([censored(Normal(0.0, 1.0), 1.0, 1.0), Exponential(1.0)], [0.4, 0.6])
        @test isapprox(Sellke._logpdf_ad(d_mix_a, 1.0), log(0.4); atol = 1e-12)
        @test isapprox(Sellke._logpdf_ad(d_mix_a, 2.0), log(0.6) - 2.0; atol = 1e-12)
        # _logsumexp_weighted with zero-primal Dual
        w_dual = [_R17Dual(0.0, 1.0), _R17Dual(1.0, -1.0)]
        l_dual = [_R17Dual(-5.0, 0.0), _R17Dual(-10.0, 0.0)]
        lse = Sellke._logsumexp_weighted(w_dual, l_dual, _R17Dual)
        @test isapprox(lse.val, -10.0; atol = 1e-12)
        @test isapprox(lse.der, exp(5.0) - 1.0; rtol = 1e-10)
        # _logsurv_at_inf_ad(LocationScale) with σ == 0
        @test Sellke._logsurv_at_inf_ad(LocationScale(1.0, 0.0, Exponential(Inf); check_args = false), Float64) == -Inf

        # R17-M2: ball_final_size_exact InverseGaussian & docstring attachment
        pmf_ig = ball_final_size_exact(5, 1, 1.2, 6.0, InverseGaussian(2.0, 1e-4))
        @test isapprox(sum(pmf_ig), 1.0; atol = 1e-10) && all(>=(0.0), pmf_ig)

        # R17-M3: observations.jl integer feasibility, 1e308 overflow-free, default :prevalence / :incidence
        @test Sellke._logpmf_binomial(Int64(2)^53 + 1, Int64(2)^53, 0.5) == -Inf
        @test isfinite(Sellke._logpmf_poisson(1e308, 1e308))
        @test isfinite(Sellke._logpmf_negbin_mean_disp(1e308, 1e308, 1e308))
        @test BinomialReporting(_R17Dual(0.5, 1.0)).ρ.val == 0.5
        @test PrevalenceSurvey(10; sensitivity = _R17Dual(0.9, 1.0), specificity = _R17Dual(0.95, 0.0)).sensitivity.val == 0.9
        # Default :incidence rejects S with births (inflow)
        rn_open = @reaction_network begin
            μ * N, ∅ --> S
            β / N, S + I --> 2I
            γ, I --> R
        end
        p_open = SellkeProblem(rn_open, [:S => 20, :I => 2, :R => 0], (0.0, 5.0),
                               [:β => 0.4, :γ => 0.2, :μ => 0.05, :N => 22.0]; seed = 1706)
        sol_open = solve(p_open, SellkeIndividual())
        @test_throws ArgumentError observed_signal(sol_open, [0.0, 5.0]; mode = :incidence)
    end

    # =========================================================================
    # Batch 4 — Sensitivity, Inference, Rare Events, Deterministic, Volterra, Waning, LowRank
    # =========================================================================
    @testset "R17-Batch4: Sensitivity, Inference, Rare Events & Theory Modules" begin
        # R17-H12: retrospective_counterfactual structured rejection + per-species carry tracking
        rn_sir = @sellke_network begin
            β / N, S + I --> 2I
            ~ Gamma(3.0, 1.0 / (3.0 * γ)), I --> R
        end
        p_sir = SellkeProblem(rn_sir, [:S => 40, :I => 5, :R => 0], (0.0, 20.0),
                              [:β => 0.4, :γ => 0.2, :N => 45.0]; seed = 1707)
        sol_disc = solve(p_sir, SellkeDiscrete(; dt = 1.0))
        @test_throws ArgumentError retrospective_counterfactual(p_sir, sol_disc, 5.0, nothing, s -> Float64(s[:R][end]); n_replicates = 2)

        # Unrelated carry_autonomous=false on :β alongside carry_autonomous=true on :γ MUST SUCCEED
        ivs_ok = [
            ScheduledIntervention(2.0, :β => 0.2; carry_autonomous = false),
            ScheduledIntervention(3.0, :γ => 0.4; carry_autonomous = true),
        ]
        p_ok = remake(p_sir; interventions = ivs_ok)
        sol_ok = solve(p_ok, SellkeHybrid(); save_events = true)
        rc_ok = retrospective_counterfactual(p_ok, sol_ok, 4.0, nothing, s -> Float64(s[:R][end]); n_replicates = 3)
        @test isfinite(rc_ok.observed_summary)

        # Absorbing -> non-Markovian reactivation MUST REJECT unless allow_approximate_ages = true
        rn_re = @sellke_network begin
            β / N, S + I --> 2I
            ~ Weibull(2.0, 1.0 / γ), I --> R
        end
        p_re = SellkeProblem(rn_re, [:S => 20, :I => 4, :R => 0], (0.0, 20.0),
                             [:β => 0.3, :γ => 0.0, :N => 24.0];
                             interventions = [ScheduledIntervention(2.0, :γ => 0.2; carry_autonomous = true)],
                             seed = 1708)
        sol_re = solve(p_re, SellkeHybrid(); save_events = true)
        @test_throws ArgumentError retrospective_counterfactual(p_re, sol_re, 4.0, nothing, s -> Float64(s[:R][end]); n_replicates = 2)

        # R17-H13: _make_bijection rejects interior atomic MixtureModel
        @test_throws ArgumentError Sellke._make_bijection(MixtureModel([censored(Normal(0.0, 1.0), 0.5, 0.5), Gamma(2.0, 1.0)], [0.3, 0.7]))

        # R17-H14: rare_event_exceedance_posterior strict β > 0 under Dirac(Inf) & inert N_inert in continuum_sellke
        prior_z0 = DiscreteNonParametric([0.0, 1.0], [0.5, 0.5])
        re_inf = rare_event_exceedance_posterior(10, 1, Dirac(Inf), 3, prior_z0; N = 11.0, n_samples = 20, seed = 1709)
        @test isapprox(re_inf.prob, 0.5; atol = 1e-12)

        rn_inert = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            0.0, V --> R
        end
        p_in = SellkeProblem(rn_inert, [:S => 40, :I => 10, :R => 0, :V => 50], (0.0, 20.0),
                             [:β => 0.5, :γ => 0.2, :N => 100.0])
        cs_in = continuum_sellke(p_in; dt = 0.2)
        @test isapprox(cs_in.R[1], 0.0; atol = 1e-12)

        # R17-M4: score_function_gradient rejects non-Markovian :equilibrium
        p_eq = remake(p_sir; initial_condition = :equilibrium)
        @test_throws ArgumentError score_function_gradient(p_eq, :β, s -> Float64(s[:R][end]); n_replicates = 5)

        # Volterra rejects @infectivity on driven species & detects LocationScale(..., 0, ...) atoms
        @test Sellke._is_purely_discrete_dist(LocationScale(2.0, 0.0, Normal(); check_args = false))
        @test Sellke._has_discrete_atoms_dist(truncated(censored(Normal(), lower = 0.0), 0.0, 5.0))
        rn_drv_ik = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
            @infectivity S(a) = exp(-a)
        end
        p_dik = SellkeProblem(rn_drv_ik, [:S => 20, :I => 2, :R => 0], (0.0, 10.0), [:β => 0.4, :γ => 0.2, :N => 22.0])
        @test !can_convert_volterra(p_dik)

        # Waning & LowRank drain Dirac(0.0) founders before t0 save
        sol_w0 = simulate_waning(10, 2, 0.5, Dirac(0.0), ExponentialWaning(0.1), (0.0, 5.0); noise = SellkeNoise(17, 2))
        @test sol_w0.I[1] == 0 && sol_w0.R_waning[1] == 2
        lr1 = LowRankContact(ones(4, 1), fill(0.5, 4, 1))
        sol_lr0 = simulate_lowrank(lr1, [1], Dirac(0.0), (0.0, 5.0); noise = SellkeNoise(17, 3))
        @test sol_lr0.I[1] == 0 && sol_lr0.R[1] == 1
        # DelayedExponentialWaning exact integral in waning_flln
        wf_step = waning_flln(0.5, Exponential(2.0), DelayedExponentialWaning(1.0, 0.5), (0.0, 5.0); S0 = 0.9, I0 = 0.1, dt = 0.5)
        @test all(isfinite, wf_step.S_naive) && all(>=(0.0), wf_step.S_naive)
        # final_size_correlated_traits validation
        @test_throws ArgumentError final_size_correlated_traits(GammaLinearTraits(2.0), -1, 1, 0.5, Exponential(1.0))
    end

    # =========================================================================
    # Batch 5 — Converters, Adapter, Stratify, DSL & Metadata
    # =========================================================================
    @testset "R17-Batch5: Converters, Adapter, Stratify, DSL & Metadata" begin
        # R17-H15: SellkeChainBinomial t1==t0, exact 49/49==1.0, save_events rejected
        rn_cb = @reaction_network begin
            p1, I --> R1
            p2, I --> R2
        end
        p_cb = SellkeProblem(rn_cb, [:I => 49, :R1 => 0, :R2 => 0], (0.0, 1.0), [:p1 => 1.0, :p2 => 0.5]; seed = 1710)
        sol_cb = solve(p_cb, SellkeChainBinomial(; dt = 1.0, hazard_mode = :probability))
        @test sol_cb.u[end][2] == 49 && sol_cb.u[end][3] == 0  # p1=1 dominates p2=0.5!
        p_t0 = remake(p_cb; tspan = (10.0, 10.0))
        sol_t0 = solve(p_t0, SellkeChainBinomial(; dt = 1.0))
        @test length(sol_t0.t) == 1 && sol_t0.t[1] == 10.0
        @test_throws ArgumentError solve(p_cb, SellkeChainBinomial(; dt = 1.0); save_events = true)

        # ~ Dist(t) rejected even under approximate = :markov_surrogate / :erlang
        rn_td = @sellke_network begin
            β / N, S + I --> 2I
            ~ Exponential(1.0 + 0.1 * t), I --> R
        end
        p_td = SellkeProblem(rn_td, [:S => 20, :I => 2, :R => 0], (0.0, 10.0), [:β => 0.4, :N => 22.0])
        @test_throws ArgumentError ODEProblem(p_td; approximate = :markov_surrogate)
        @test_throws ArgumentError ODEProblem(p_td; approximate = :erlang)

        # R17-M5: adapter boundary vanishing with exp(0), array species naming, stratify stoich>1 & noise_scaling, :Ø, metadata
        rn_exp0 = @reaction_network begin
            S * (1 - exp(-β * I / N)), S + I => 2I
            γ, I --> R
        end
        @test adapt_reaction_system(rn_exp0) isa Sellke.AdaptedSystem
        @test Sellke._species_symbol("(S(t))[1]") == Symbol("S[1]")
        @test Sellke._species_symbol("(S(t))[2]") == Symbol("S[2]")
        @test Sellke._species_symbol("S(t)") == :S

        rn_s2 = @reaction_network begin
            k, 2I --> I + R
        end
        @test_throws ArgumentError stratify(rn_s2, :age => [:y, :o])

        rn_ns = @reaction_network begin
            @parameters β γ N η
            β / N, S + I --> 2I, [noise_scaling = η]
            γ, I --> R
        end
        rn_ns_st = stratify(rn_ns, :age => [:y, :o])
        @test any(rx -> any(pr -> first(pr) === :noise_scaling, rx.metadata), Catalyst.reactions(rn_ns_st))

        # :Ø treated as empty species in @sellke_network (same error as :∅ on ~ Dist)
        @test_throws Exception eval(:(@sellke_network begin
            ~ Gamma(3.0, 2.0), Ø --> I
        end))

        # _sellke_spec_equal distinguishes BranchSpecs with different weights
        b1 = Sellke.BranchSpec(:I, [:r1, :r2], Union{Symbol, Nothing}[:H, :R], Any[0.2, 0.8],
                               Any[Gamma(2.0, 1.0), Gamma(2.0, 1.0)], Symbol[], "br")
        b2 = Sellke.BranchSpec(:I, [:r1, :r2], Union{Symbol, Nothing}[:H, :R], Any[0.5, 0.5],
                               Any[Gamma(2.0, 1.0), Gamma(2.0, 1.0)], Symbol[], "br")
        @test !Sellke._sellke_spec_equal(b1, b2)
    end

    # =========================================================================
    # Automated Composition / AD / Extreme-Scale Fuzz Harness
    # =========================================================================
    @testset "R17-Fuzz: Composed Distribution Wrapper & Dual-vs-FD Invariants" begin
        rng = MersenneTwister(20260417)
        wrappers = UnivariateDistribution[
            Exponential(2.0),
            Gamma(3.0, 0.5),
            Weibull(2.5, 1.2),
            Dirac(1.5),
            Dirac(0.0),
            Poisson(2.0),
            Binomial(5, 0.4),
            Geometric(0.35),
            DiscreteNonParametric([0.0, 1.25, 3.5], [0.2, 0.5, 0.3]),
            censored(Normal(0.0, 1.0), lower = 0.0),
            censored(Exponential(1.0), 0.5, 3.0),
            censored(Binomial(4, 0.5), 1, 3),
            truncated(Exponential(1.0), 1.0, 5.0),
            truncated(Exponential(1.0), 80.0, Inf),
            truncated(Geometric(0.4), 2, 8),
            LocationScale(1.0, 0.5, Binomial(4, 0.5)),
            LocationScale(0.5, 2.0, Exponential(1.0)),
            LocationScale(2.0, 0.0, Normal(0.0, 1.0); check_args = false),
            3.0 + (-0.5) * Uniform(0.0, 4.0),
            MixtureModel([censored(Normal(0.0, 1.0), 1.0, 1.0), Exponential(1.5)], [0.35, 0.65]),
            MixtureModel([Poisson(1.0), Geometric(0.5)], [0.4, 0.6]),
            MixtureModel([censored(Normal(0.0, 1.0), lower = 0.0), Gamma(2.0, 1.0)], [0.5, 0.5]),
            truncated(LocationScale(0.0, 0.25, Geometric(0.5)), 10.0, 14.0),
            censored(LocationScale(0.5, 0.5, Binomial(4, 0.5)), 1.0, 2.0),
        ]

        ns_fuzz = SellkeNoise(20260417, 1)
        for (di, d) in enumerate(wrappers)
            # Survival monotonicity, probability bounds, and inclusive >= strict
            pts = Float64[-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 5.0, 81.0]
            prev_s = 1.0
            for x in pts
                s = Sellke._safe_ccdf(d, x)
                ls = Sellke._safe_logccdf(d, x)
                sg = Sellke._surv_inclusive_comp(d, x)
                @test isfinite(s) && 0.0 <= s <= 1.0
                @test !isnan(ls) && ls <= 1e-12
                @test isfinite(sg) && sg >= s - 1e-12 && sg <= 1.0 + 1e-12
                @test s <= prev_s + 1e-12
                prev_s = s
                # AD logccdf / logsurv_ge consistency with _safe_logccdf / _surv_inclusive_comp
                if x >= 0.0
                    lc_ad = Sellke._logccdf_ad(d, x)
                    lg_ad = Sellke._logsurv_ge_ad(d, x)
                    @test !isnan(lc_ad) && !isnan(lg_ad)
                    @test lg_ad >= lc_ad - 1e-9
                    if isfinite(ls) && ls > -600.0
                        @test isapprox(lc_ad, ls; atol = 1e-6, rtol = 1e-5)
                    end
                end
            end

            # Quantile / _inv_dwell & dwell_laplace sanity
            for u in (0.05, 0.5, 0.95)
                q = Sellke._inv_dwell(d, -log1p(-u), u)
                @test isfinite(q) && q >= -1e-12
            end
            dl = dwell_laplace(d, 0.7)
            @test isfinite(dl) && 0.0 <= dl <= 1.0 + 1e-10

            # Conditional residual draws stay nonnegative & finite whenever survival > 0
            for (ai, age) in enumerate((0.0, 0.5, 1.0))
                if Sellke._safe_ccdf(d, age) > 1e-6
                    r = Sellke.sample_conditional_residual(ns_fuzz, d, age, Sellke.LANE_DWELL, UInt64(di), ai, 1; inclusive = false)
                    @test isfinite(r) && r >= 0.0
                end
                if Sellke._surv_inclusive_comp(d, age) > 1e-6
                    r_inc = Sellke.sample_conditional_residual(ns_fuzz, d, age, Sellke.LANE_DWELL, UInt64(di), ai, 2; inclusive = true)
                    @test isfinite(r_inc) && r_inc >= 0.0
                end
            end
        end

        # Dual vs FD across all parametric susceptibility maps
        h_test = 1.3
        δ = 1e-6
        maps_fd = [
            (x -> GammaFrailty(x; mean_a = 1.2), 2.5),
            (x -> InverseGaussianFrailty(x; mean_a = 1.1), 0.7),
            (x -> TweedieFrailty(x, 2.0; mean_active = 1.3), 0.25),
            (x -> AllOrNothingVaccine(x, 0.8), 0.6),
            (x -> LeakyVaccine(0.7, x), 0.55),
        ]
        for (maker, x0) in maps_fd
            for fn in (survival_laplace, survival_laplace_deriv, effective_hazard, remaining_susceptibility_var)
                val_d = fn(maker(_R17Dual(x0, 1.0)), h_test)
                fd = (fn(maker(x0 + δ), h_test) - fn(maker(x0 - δ), h_test)) / (2 * δ)
                @test isapprox(val_d.der, fd; rtol = 1e-5, atol = 1e-7)
            end
        end
    end
end
