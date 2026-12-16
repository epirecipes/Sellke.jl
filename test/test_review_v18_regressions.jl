using Test
using Sellke
using Catalyst
using Distributions
using JumpProcesses
using Random
using Statistics
using LinearAlgebra
using SciMLBase
using SpecialFunctions

# Exact ForwardDiff 1.5.0 lexicographical tie-breaking dual number (no ForwardDiff test dep needed)
struct _R18Dual <: Real
    val::Float64
    der::Float64
end
_R18Dual(x::Real) = _R18Dual(Float64(x), 0.0)
_R18Dual(d::_R18Dual) = d
Base.float(d::_R18Dual) = d
Base.Float64(d::_R18Dual) = d.val
Base.promote_rule(::Type{_R18Dual}, ::Type{T}) where {T <: Real} = _R18Dual
Base.convert(::Type{_R18Dual}, x::Real) = _R18Dual(Float64(x), 0.0)
Base.convert(::Type{_R18Dual}, d::_R18Dual) = d
Base.zero(::Type{_R18Dual}) = _R18Dual(0.0, 0.0)
Base.one(::Type{_R18Dual}) = _R18Dual(1.0, 0.0)
Base.zero(::_R18Dual) = _R18Dual(0.0, 0.0)
Base.one(::_R18Dual) = _R18Dual(1.0, 0.0)
Base.isfinite(d::_R18Dual) = isfinite(d.val) && isfinite(d.der)
Base.isinf(d::_R18Dual) = isinf(d.val)
Base.isnan(d::_R18Dual) = isnan(d.val) || isnan(d.der)
Base.isinteger(d::_R18Dual) = isinteger(d.val)
Base.iszero(d::_R18Dual) = iszero(d.val) && iszero(d.der)
Base.:-(d::_R18Dual) = _R18Dual(-d.val, -d.der)
Base.:+(a::_R18Dual, b::_R18Dual) = _R18Dual(a.val + b.val, a.der + b.der)
Base.:-(a::_R18Dual, b::_R18Dual) = _R18Dual(a.val - b.val, a.der - b.der)
Base.:*(a::_R18Dual, b::_R18Dual) = _R18Dual(a.val * b.val, a.der * b.val + a.val * b.der)
Base.:/(a::_R18Dual, b::_R18Dual) = _R18Dual(a.val / b.val, (a.der * b.val - a.val * b.der) / (b.val * b.val))
Base.:^(a::_R18Dual, b::_R18Dual) = _R18Dual(a.val^b.val, a.val^b.val * (b.der * log(a.val) + b.val * a.der / a.val))
Base.:^(a::_R18Dual, n::Integer) = _R18Dual(a.val^n, n * a.val^(n - 1) * a.der)
Base.inv(d::_R18Dual) = _R18Dual(inv(d.val), -d.der / (d.val * d.val))
Base.abs(d::_R18Dual) = d.val >= 0 ? d : -d
Base.exp(d::_R18Dual) = (e = exp(d.val); _R18Dual(e, e * d.der))
Base.expm1(d::_R18Dual) = _R18Dual(expm1(d.val), exp(d.val) * d.der)
Base.log(d::_R18Dual) = _R18Dual(log(d.val), d.der / d.val)
Base.log1p(d::_R18Dual) = _R18Dual(log1p(d.val), d.der / (1.0 + d.val))
Base.sqrt(d::_R18Dual) = (s = sqrt(d.val); _R18Dual(s, 0.5 * d.der / s))
SpecialFunctions.loggamma(d::_R18Dual) = _R18Dual(SpecialFunctions.loggamma(d.val), SpecialFunctions.digamma(d.val) * d.der)
SpecialFunctions.erfc(d::_R18Dual) = _R18Dual(SpecialFunctions.erfc(d.val), -(2.0 / sqrt(π)) * exp(-d.val^2) * d.der)
# Exact ForwardDiff 1.5.0 lexicographical tie-breaking: Dual(1.0, 1.0) > 1.0!
Base.:(==)(a::_R18Dual, b::_R18Dual) = a.val == b.val && a.der == b.der
Base.:<(a::_R18Dual, b::_R18Dual) = (a.val < b.val) || (a.val == b.val && a.der < b.der)
Base.:<=(a::_R18Dual, b::_R18Dual) = (a.val < b.val) || (a.val == b.val && a.der <= b.der)
Sellke._primal_f64(d::_R18Dual) = d.val

@testset "Round 18 Regressions (40 Confirmed Fixes)" begin

    @testset "R18-C1 & R18-C2: Critical Regressions" begin
        # R18-C1: driven species with @infectivity kernel solves cleanly in Hybrid & Discrete
        rn_dik = @sellke_network begin
            @infectivity S(a) = exp(-a)
            β, S + I --> 2I
            γ, I --> R
        end
        p_dik = SellkeProblem(rn_dik, [:S => 20, :I => 2, :R => 0], (0.0, 5.0), [:β => 0.05, :γ => 0.2])
        s_hyb = solve(p_dik, SellkeHybrid(); seed = 1)
        @test s_hyb.retcode == SciMLBase.ReturnCode.Success
        s_dis = solve(p_dik, SellkeDiscrete(; dt = 0.25); seed = 1)
        @test s_dis.retcode == SciMLBase.ReturnCode.Success

        # R18-C2: pure counter-increment reaction classifies & solves without MethodError
        rn_cnt = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            θ, I --> I + Tests
        end
        p_cnt = SellkeProblem(rn_cnt, [:S => 20, :I => 2, :R => 0, :Tests => 0], (0.0, 5.0),
                              [:β => 0.5, :γ => 0.2, :θ => 0.5, :N => 22.0];
                              counter_species = [:Tests])
        @test p_cnt.report.level === :trajectory
        s_cnt = solve(p_cnt, SellkeIndividual(); seed = 1)
        @test s_cnt.retcode == SciMLBase.ReturnCode.Success
        @test s_cnt[:Tests][end] >= 0
    end

    @testset "R18-H1, H2, H3, H4: Time-dep Exits, JumpProcesses/QMC, Grouped Labels & Int Overflow" begin
        # R18-H1: time-dependent Markov exit `1 + t, I --> R` classified driven and accepted everywhere
        rn_tdm = @reaction_network begin
            1 + t, I --> R
        end
        p_tdm = SellkeProblem(rn_tdm, [:I => 5, :R => 0], (0.0, 1.0), [])
        @test p_tdm.report.level === :trajectory
        @test convertible_types(p_tdm) isa Sellke.ConversionReport
        @test ODEProblem(p_tdm) isa SciMLBase.ODEProblem
        rn_tdm2 = @reaction_network begin
            0.1, S + I --> 2I
            1 + t, I --> R
        end
        p_tdm2 = SellkeProblem(rn_tdm2, [:S => 5, :I => 2, :R => 0], (0.0, 1.0), [])
        @test SDEProblem(p_tdm2) isa SciMLBase.SDEProblem
        @test DiscreteProblem(p_tdm) isa SciMLBase.DiscreteProblem
        @test to_jump_problem(p_tdm) isa JumpProcesses.JumpProblem
        @test can_convert_volterra(p_tdm) isa Bool
        @test solve(p_tdm, SellkeHybrid(); seed = 1).retcode == SciMLBase.ReturnCode.Success
        @test solve(p_tdm, SellkeDiscrete(; dt = 0.1); seed = 1).retcode == SciMLBase.ReturnCode.Success

        # R18-H2: JumpProcesses rejects unsupported solve-time interventions/noise & problem-level save_events
        rn_si = @reaction_network begin
            β, S + I --> 2I
        end
        p_si = SellkeProblem(rn_si, [:S => 3, :I => 1], (0.0, 1.0), [:β => 1.0])
        @test_throws ArgumentError solve(p_si, Direct(); seed = 1,
                                         interventions = [ScheduledIntervention(0.0, [:β => 0.0])])
        @test_throws ArgumentError solve(p_si, Direct(); noise = QMCSellkeNoise(1))
        @test_throws ArgumentError qmc_ensemble(p_si, s -> s.t[end], 8; alg = Direct(), n_shifts = 2)
        p_si_ev = SellkeProblem(rn_si, [:S => 3, :I => 1], (0.0, 1.0), [:β => 1.0]; save_events = true)
        @test_throws ArgumentError solve(p_si_ev, Direct())
        @test_throws ArgumentError solve(DiscreteProblem(p_si), SellkeChainBinomial(); save_events = true)
        @test_throws ArgumentError solve(DiscreteProblem(p_si), SellkeChainBinomial(); save_transmission_tree = true)

        # R18-H3: grouped_map registers all members + sibling solvers sample fired_rx + GaussianSellkeNoise sub_id=2
        rn_2d = @sellke_network begin
            β1 / N, S + I1 --> I1 + I2
            β2 / N, S + I2 --> 2I2
            γ1, I1 --> R
            γ2, I2 --> R
        end
        p_2d = SellkeProblem(rn_2d, [:S => 20, :I1 => 0, :I2 => 3, :R => 0], (0.0, 15.0),
                             [:β1 => 0.8, :β2 => 0.8, :γ1 => 0.2, :γ2 => 0.2, :N => 23.0])
        for alg_2d in (SellkeIndividual(), SellkeOrderStat(), SellkeHybrid(), SellkeDiscrete(; dt = 0.2))
            s2 = solve(p_2d, alg_2d; save_events = true, seed = 4)
            # Reaction 1 (S + I1 --> I1 + I2) has 0 rate because I1 == 0; must never be logged!
            @test !(1 in s2.events.reaction_ids)
        end
        p_2d_both = SellkeProblem(rn_2d, [:S => 15, :I1 => 2, :I2 => 2, :R => 0], (0.0, 10.0),
                                  [:β1 => 0.6, :β2 => 0.6, :γ1 => 0.2, :γ2 => 0.2, :N => 19.0])
        s2h = solve(p_2d_both, SellkeHybrid(); save_events = true, seed = 3)
        ll_s2h_rx = loglikelihood_jump_path(s2h)
        ll_s2h_net = loglikelihood_jump_path(s2h; net_jump = true)
        @test isfinite(ll_s2h_rx) && isfinite(ll_s2h_net) && ll_s2h_rx < ll_s2h_net
        p_2d_alt = [:β1 => 0.9, :β2 => 0.3, :γ1 => 0.25, :γ2 => 0.15, :N => 19.0]
        @test isapprox(loglikelihood_jump_path(s2h, p_2d_alt) - ll_s2h_rx,
                       loglikelihood_sellke_path(s2h, p_2d_alt) - loglikelihood_sellke_path(s2h);
                       atol = 1e-10)
        # GaussianSellkeNoise maps LANE_BRANCH sub_id = 2 without unmapped lane error
        dims2 = gaussian_noise_dim(p_2d_both)
        gn2 = GaussianSellkeNoise(zeros(dims2.total_dim), dims2)
        cw2 = Sellke._CensusNoiseWrapper(gn2)
        s2_gn = solve(p_2d_both, SellkeHybrid(); noise = cw2, save_events = true)
        @test !(Sellke.LANE_BRANCH in cw2.unmapped_lanes)
        @test isempty(cw2.collisions)

        # R18-H4: integer propensity overflow prevented in CompiledPropensities / DiscreteProblem / loglikelihood_jump_path
        p_ov = SellkeProblem(rn_si, [:S => 4_000_000_000, :I => 4_000_000_000], (0.0, 1.0), [:β => 1e-7])
        dp_ov = DiscreteProblem(p_ov)
        @test dp_ov.p.cp(dp_ov.u0, 0.0)[1] ≈ 1.6e12
        sol_ov = solve(remake(p_ov; tspan = (0.0, 1e-12)), SellkeRTC(); save_events = true, seed = 1)
        if isempty(sol_ov.events.times)
            @test loglikelihood_jump_path(sol_ov) ≈ -1.6 atol = 1e-10
            @test loglikelihood_jump_path(sol_ov; net_jump = true) ≈ -1.6 atol = 1e-10
        end
    end

    @testset "R18-H5, H6, H7, H8, H9: Converters, Volterra, Waning & Extreme Weights" begin
        # R18-H5: fluid heterogeneity lowering accounts for repeated donor factors (catalyst + rate_expr)
        rn_rep = @sellke_network begin
            @species S(t) I(t) [infectivity = Dirac(2.0)] R(t)
            I, S + I --> 2I
            1.0, I --> R
        end
        p_rep = SellkeProblem(rn_rep, [:S => 1, :I => 2, :R => 0], (0.0, 1.0), [])
        op_rep = ODEProblem(p_rep; allow_heterogeneity = true)
        du_rep = zeros(3)
        op_rep.f(du_rep, Float64.(op_rep.u0), op_rep.p, 0.0)
        @test du_rep ≈ [-16.0, 14.0, 2.0]

        # R18-H6: slow Erlang branches (1e16 vs 1e18) do NOT collapse into shared chain
        rn_slow = @sellke_network begin
            @branch I begin
                0.5, ~ Gamma(2.0, 1e16), I --> R
                0.5, ~ Gamma(2.0, 1e18), I --> D
            end
        end
        p_slow = SellkeProblem(rn_slow, [:I => 1, :R => 0, :D => 0], (0.0, 1e17), [])
        ct_slow = convertible_types(p_slow)
        @test ct_slow[JumpProcesses.JumpProblem].status === :unsupported

        # R18-H7: Volterra right-endpoint Dirac(1.0) arrival does NOT leak before t = 1.0
        rn_dir1 = @sellke_network begin
            ~ Dirac(1.0), A --> S
            100.0, S + X --> R + X
        end
        p_dir1 = SellkeProblem(rn_dir1, [:A => 100, :S => 0, :X => 1, :R => 0], (0.0, 1.0), [])
        flln_dir1 = to_volterra_flln(p_dir1; dt = 0.1)
        @test flln_dir1[:R][end] == 0.0
        @test flln_dir1[:S][end] ≈ 100.0
        fclt_dir1 = to_volterra_fclt(p_dir1; dt = 0.1, n_paths = 8, seed = 1)
        @test fclt_dir1[:R].sd[end] == 0.0

        # R18-H8: SellkeWaning rejects @infectivity declared on a non-infectious species
        rn_wbad = @sellke_network begin
            @susceptibility R(a) = 1.0 - exp(-a)
            @infectivity R(a) = 0.0
            100.0, S + I --> 2I
            0.001, I --> R
        end
        p_wbad = SellkeProblem(rn_wbad, [:S => 10, :I => 1, :R => 0], (0.0, 1.0), [])
        @test_throws ArgumentError solve(p_wbad, SellkeWaning())

        # R18-H9: subnormal & huge finite weights in draw_categorical, DiscreteTraitMixture, @branch
        n1 = SellkeNoise(1, 1)
        @test Sellke.draw_categorical(n1, [1e-310, 1e-310], 1, 0, 1) ==
              Sellke.draw_categorical(n1, [1.0, 1.0], 1, 0, 1)
        dtm_big = DiscreteTraitMixture([1e308, 1e308], [1.0, 2.0], [1.0, 2.0])
        @test dtm_big.probs ≈ [0.5, 0.5]
        rn_bigbr = @sellke_network begin
            @branch I begin
                p1, ~ Exponential(1.0), I --> R
                p2, ~ Exponential(2.0), I --> D
            end
        end
        p_bigbr = SellkeProblem(rn_bigbr, [:I => 1, :R => 0, :D => 0], (0.0, 1.0),
                                [:p1 => 1e308, :p2 => 1e308])
        flln_bb = to_volterra_flln(p_bigbr; dt = 0.25)
        @test flln_bb.u[1] ≈ [1.0, 0.0, 0.0]
    end

    @testset "R18-H10, H11, H12, H13, H14, H15, L1: FinalSize, Dust, Donor Linearity & Interventions" begin
        # R18-H10: transient cycle {A, B} with escape to closed sink {C, D} gets finite severity for A, B
        rn_tc = @reaction_network begin
            1.0, S + I --> 2I
            1.0, I --> A
            1.0, A --> B
            1.0, B --> A
            1.0, B --> C
            1.0, C --> D
            1.0, D --> C
        end
        p_tc = SellkeProblem(rn_tc, [:S => 0, :I => 1, :A => 0, :B => 0, :C => 0, :D => 0], (0.0, 10.0), [])
        fs_tc = final_size(p_tc; seed = 1)
        @test isfinite(fs_tc.severity[:A]) && isfinite(fs_tc.severity[:B])
        @test isinf(fs_tc.severity[:C]) && isinf(fs_tc.severity[:D])

        # R18-H11: _prior_interval_mass_and_sample LocationScale, Truncated, MixtureModel, Censored
        f_pm = Sellke._prior_interval_mass_and_sample
        d_ls_dnp = 0.0 + 2.0 * DiscreteNonParametric([0.0, 1.0], [0.5, 0.5])
        w_ls, s_ls = f_pm(d_ls_dnp, 0.0, 2.0, 0.75)
        @test w_ls ≈ 0.5 && s_ls == 0.0
        # No infinite loop at 2e17!
        w_big, _ = f_pm(0.0 + 2.0 * Poisson(1.0), 2e17, Inf, 0.5)
        @test w_big == 0.0
        # Truncated far-tail mass != 1.0
        w_tf, s_tf = f_pm(truncated(Exponential(1.0); lower = 500.0), 500.0, 501.0, 0.5)
        @test isapprox(w_tf, 1.0 - exp(-1.0); rtol = 1e-10)
        @test 500.0 <= s_tf <= 501.0
        # Tiny mixture & censored tail quantiles
        _, s_mf = f_pm(MixtureModel([Exponential(1.0)], [1.0]), 700.0, Inf, 0.5)
        _, s_cf = f_pm(censored(Exponential(1.0); lower = 1.0), 700.0, Inf, 0.5)
        @test isapprox(s_mf, 700.0 + log(2.0); rtol = 1e-10)
        @test isapprox(s_cf, 700.0 + log(2.0); rtol = 1e-10)

        # R18-H12: floating-point dust with zero-infectivity individual does not trigger phantom infections
        rn_dust = @sellke_network begin
            @species S(t) I(t) [infectivity = DiscreteNonParametric([0.0, 0.1, 0.2], [0.5, 0.25, 0.25])] R(t)
            0.5, S + I --> 2I
            1.0, I --> R
        end
        p_dust = SellkeProblem(rn_dust, [:S => 5, :I => 3, :R => 0], (0.0, 10.0), [])
        for alg_d in (SellkeIndividual(), SellkeOrderStat(), SellkeHybrid(), SellkeDiscrete(; dt = 0.25))
            @test solve(p_dust, alg_d; seed = 7).retcode == SciMLBase.ReturnCode.Success
        end

        # R18-H13: _analyze_donor_linearity rejects driven progression leaving inf_dest_species under :role
        rn_dp = @sellke_network begin
            β1, S + I --> E + I
            β2, E + I --> 2I
            σ, E --> I
            γ, I --> R
        end
        p_dp = SellkeProblem(rn_dp, [:S => 20, :E => 0, :I => 2, :R => 0], (0.0, 10.0),
                             [:β1 => 0.02, :β2 => 0.01, :σ => 0.5, :γ => 0.2])
        plan_dp = Sellke._get_cached_driven_plan(p_dp.report, :role)
        @test !Sellke._get_cached_donor_linearity(p_dp.report, plan_dp.groups, :role)[1]
        s_dp = solve(p_dp, SellkeIndividual(); save_transmission_tree = true, seed = 1)
        @test s_dp.transmission_tree === nothing

        # R18-H14: composite rate with intervention-touched zero param reclassifies S as driven
        rn_comp = @sellke_network begin
            β_imp + β * I, S --> I
            γ, I --> R
        end
        p_comp = SellkeProblem(rn_comp, [:S => 40, :I => 5, :R => 0], (0.0, 15.0),
                               [:β_imp => 0.0001, :β => 0.0, :γ => 0.1])
        iv_on = [ScheduledIntervention(2.0, [:β => 0.2])]
        s_ch = solve(p_comp, SellkeHybrid(; interventions = iv_on); seed = 2)
        s_cd = solve(p_comp, SellkeDiscrete(; dt = 0.2, interventions = iv_on); seed = 2)
        @test s_ch[:S][end] < 20
        @test s_cd[:S][end] < 20

        # R18-L1: beta_interval inverts final_size under :labelled
        rn_sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        p_u = [:β => 1.0, :γ => 0.2, :N => 30.0]
        rep_lab = classify(rn_sir, p_u; equivalence = :labelled)
        ns_lab = SellkeNoise(42, 1)
        iv_lab = beta_interval(rep_lab, [:S => 28, :I => 2, :R => 0], 10, ns_lab)
        if iv_lab.nonempty && isfinite(iv_lab.hi)
            β_mid = 0.5 * (iv_lab.lo + iv_lab.hi)
            fs_lab = final_size(classify(rn_sir, [:β => β_mid, :γ => 0.2, :N => 30.0]; equivalence = :labelled),
                                [:S => 28, :I => 2, :R => 0]; noise = ns_lab)
            @test fs_lab.total_infected == 10
        end
    end

    @testset "R18-M1..M15 & L2..L7: Split, Censored, ForwardDiff Duals, Affine, Quantile, Observations & Discrete" begin
        # R18-M1: simulate_split_coupled at total extinction (0/0 disabled propensity)
        rn_ext = @reaction_network begin
            β / (S + I), S + I --> 2I
            γ, I --> D
        end
        p_ext = SellkeProblem(rn_ext, [:S => 0, :I => 1, :D => 0], (0.0, 20.0), [:β => 0.5, :γ => 2.0])
        sc_ext = simulate_split_coupled(p_ext, remake(p_ext; p = [:β => 0.8]); seed = 1)
        @test sc_ext.u_base == [0, 0, 1]

        # R18-M2: _inv_dwell on discrete Censored clamps negative draw before validation
        d_cd = censored(Poisson(5.0) - 2.0; lower = 0.0)
        @test Sellke._inv_dwell(d_cd, -log1p(-0.01), 0.01) == 0.0

        # R18-M3: exact ForwardDiff lexicographical dual boundary checks & discrete/gamma CDF AD
        d_one = _R18Dual(1.0, 1.0)
        ll_bin = observation_loglikelihood(BinomialReporting(d_one), [5.0], [5])
        @test ll_bin.val == 0.0 && ll_bin.der ≈ 5.0
        ll_ps = observation_loglikelihood(PrevalenceSurvey(100; sensitivity = 0.9, specificity = d_one), [0.0], [0])
        @test ll_ps.val == 0.0 && ll_ps.der ≈ 100.0
        lv_ad = survival_laplace(LeakyVaccine(0.5, d_one), 2.0)
        @test isfinite(lv_ad.val) && lv_ad.der ≈ 1.0
        @test isfinite(survival_laplace(AllOrNothingVaccine(0.5, d_one), 2.0).val)
        @test isfinite(survival_laplace(TweedieFrailty(_R18Dual(0.0, 1.0), 1.0), 2.0).val)
        # Poisson / Gamma dual parameter loglikelihood_sellke_path
        rn_pois = @sellke_network begin
            ~ Poisson(λ), I --> R
        end
        p_pois = SellkeProblem(rn_pois, [:I => 1, :R => 0], (0.0, 0.5), [:λ => 3.0])
        s_pois = solve(p_pois, SellkeIndividual(); save_events = true, seed = 2)
        ll_pois_ad = loglikelihood_sellke_path(s_pois, [:λ => _R18Dual(3.0, 1.0)])
        @test isfinite(ll_pois_ad.val) && isfinite(ll_pois_ad.der)

        # R18-M4: affine discrete dwell snapped `(1.2 - 1.0) / 0.1 == 2.0`
        d_aff = 1.0 + 0.1 * Poisson(3.0)
        @test isapprox(Sellke._safe_ccdf(d_aff, 1.2), ccdf(Poisson(3.0), 2); rtol = 1e-12)

        # R18-M5 & M6: discrete mixtures in LocationScale/Truncated/Censored + _safe_quantile
        rn_dmix = @sellke_network begin
            ~ (1.0 + MixtureModel([Poisson(2.0), Poisson(6.0)])), I --> R
        end
        p_dmix = SellkeProblem(rn_dmix, [:I => 5, :R => 0], (0.0, 30.0), [])
        s_dmix = solve(p_dmix, SellkeIndividual(); save_events = true, seed = 1)
        @test isfinite(loglikelihood_sellke_path(s_dmix))
        @test isapprox(dwell_laplace(truncated(Poisson(3.0); lower = 1), 0.5),
                       sum(pdf(Poisson(3.0), k) * exp(-0.5 * k) for k in 1:40) / (1.0 - exp(-3.0)); rtol = 1e-6)
        @test isfinite(dwell_laplace(censored(MixtureModel([Poisson(2.0), Poisson(5.0)]); lower = 1), 0.5))
        @test dwell_laplace(truncated(Gamma(2.0, 1.0); lower = 50.0), 0.1) > 1e-3
        q_g1 = Sellke._inv_dwell(truncated(Geometric(0.5), 60, 70), -log1p(-0.1), 0.1)
        @test 60.0 <= q_g1 < 70.0
        q_e1 = Sellke._inv_dwell(1.0 + truncated(Exponential(1.0), 40.0, 60.0), -log1p(-0.1), 0.1)
        @test 41.0 <= q_e1 < 61.0

        # R18-M7: _prob_at_inf for infinite-scale Gamma, Erlang, Weibull
        @test Sellke._prob_at_inf(Gamma(2.0, Inf)) == 1.0
        @test Sellke._prob_at_inf(Erlang(2, Inf)) == 1.0
        @test Sellke._prob_at_inf(Weibull(2.0, Inf)) == 1.0

        # R18-M8: observations.jl default :prevalence ambiguity & alg.interventions guard
        rn_pdr = @reaction_network begin
            β / N, S + I --> 2I
            γ * (1 + 0.3 * cos(0.1 * t)), I --> R
        end
        p_pdr = SellkeProblem(rn_pdr, [:S => 20, :I => 2, :R => 0], (0.0, 5.0), [:β => 0.5, :γ => 0.2, :N => 22.0])
        s_pdr = solve(p_pdr, SellkeHybrid(); seed = 1)
        @test_throws ArgumentError observed_signal(s_pdr, [0.0, 2.5, 5.0]; mode = :prevalence)
        @test length(observed_signal(s_pdr, [0.0, 2.5, 5.0]; mode = :prevalence, species = :I)) == 3
        rn_v = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            0.0, S --> V
        end
        p_v = SellkeProblem(rn_v, [:S => 30, :I => 2, :R => 0, :V => 0], (0.0, 10.0), [:β => 0.4, :γ => 0.2, :N => 32.0])
        s_v = solve(p_v, SellkeHybrid(CalendarTimeInversion();
                    interventions = [ScheduledIntervention(5.0, Pair{Symbol, Float64}[];
                                                           state_pulses = [StatePulse(:transfer, :S, :V, 10, true)])]); seed = 1)
        @test_throws ArgumentError observed_signal(s_v, [0.0, 4.0, 6.0, 10.0])

        # R18-M9: convertible_types blocks ~ Dist(t) on ALL 5 targets
        rn_td_a = @sellke_network begin
            ~ Exponential(1.0 + 0.1 * t), I --> R
        end
        p_td_a = SellkeProblem(rn_td_a, [:I => 2, :R => 0], (0.0, 2.0), [])
        ct_td_a = convertible_types(p_td_a)
        @test !can_convert(p_td_a, SciMLBase.ODEProblem)
        @test !can_convert(p_td_a, SciMLBase.SDEProblem)
        @test all(c -> c.status === :unsupported, ct_td_a.candidates)

        # R18-M10 / R19-H1: negative initial declarative @flow multiplier throws DomainError in ODE & Jump
        rn_nf = @sellke_network begin
            @flow begin
                W(t) = -1.0 => 0.0
            end
            W, S --> I
        end
        p_nf = SellkeProblem(rn_nf, [:S => 2, :I => 0], (0.0, 1.0), [])
        @test_throws DomainError ODEProblem(p_nf)
        @test_throws DomainError to_jump_problem(p_nf)

        # R18-M11: large dt executes 1 partial step of duration 1.0 instead of skipping horizon
        rn_ldt = @reaction_network begin
            β, S + I --> 2I
        end
        p_ldt = SellkeProblem(rn_ldt, [:S => 3, :I => 1], (0.0, 1.0), [:β => 100.0])
        s_cb_ldt = solve(DiscreteProblem(p_ldt; dt = 1e13), SellkeChainBinomial(); seed = 1)
        s_sd_ldt = solve(p_ldt, SellkeDiscrete(; dt = 1e13); seed = 1)
        @test s_cb_ldt.t[end] == 1.0 && s_cb_ldt.u[end][1] == 0
        @test s_sd_ldt.t[end] == 1.0 && s_sd_ldt.u[end][1] == 0

        # R18-M12 & M13: simultaneous waning recoveries obey maxevents & waning_flln instantaneous Seff
        ws_me = simulate_waning(0, 3, 0.0, Dirac(1.0), ExponentialWaning(1.0), (0.0, 2.0); maxevents = 1)
        @test ws_me.retcode == SciMLBase.ReturnCode.MaxIters && ws_me.I[end] == 2
        wf_inst = waning_flln(0.0, Dirac(1.0), ExponentialWaning(1.0), (0.0, 1.0); S0 = 0, I0 = 1, dt = 1.0)
        @test wf_inst.S_eff[end] == 0.0

        # R18-M14 & L4, L5, L6: discrete_methods subnormal oracle grad, fluctuation tail, DKW, truncated exp
        o_sub = build_discrete_sir_oracle(1, 1, 1e-310, 1.0)
        @test isapprox(discrete_oracle_propagate(o_sub, 1; param = :β, f = st -> 1 - st[1]).gradient, 0.5; rtol = 1e-6)
        fc_tail = discrete_fluctuation_covariance(0.5, 0.5, 80.0, 0.0, 1)
        @test isapprox(fc_tail.s[2], 0.5 * exp(-40.0); rtol = 1e-12)
        @test fc_tail.cov[2][1, 1] > 0.0
        @test isfinite(discrete_dkw_band(1000; alpha = 1e-310))
        @test draw_truncated_exp(1e16, Inf, Random.Xoshiro(1)) > 1e16

        # R18-M15: shared _NON_INFECTION_ROLES consistency (:mortality rejected in Level 1 under susceptibility het)
        rn_mort = @sellke_network begin
            @species S(t) [susceptibility = Gamma(2.0, 0.5)] I(t) R(t)
            β, S + I --> 2I
            μ, S + I --> I, [misc = (sellke_role = :mortality,)]
            γ, I --> R
        end
        @test classify(rn_mort, [:β => 0.1, :μ => 0.05, :γ => 0.2]).level === :trajectory

        # R18-L2: censoring right at Dirac atom scores 0.0 (not -Inf)
        rn_dir_c = @sellke_network begin
            ~ Dirac(0.2), I --> R
        end
        p_dc = SellkeProblem(rn_dir_c, [:I => 1, :R => 0], (0.1, 0.3), [])
        s_dc = solve(p_dc, SellkeIndividual(); save_events = true, seed = 1)
        @test isfinite(loglikelihood_sellke_path(s_dc))

        # R18-L3: BivariateTraitLaplace extreme H and large sus_shape
        @test remaining_susceptibility_var(BivariateTraitLaplace([1.0], [1.0], [1.0]), 400.0) == 0.0
        @test effective_hazard(BivariateTraitLaplace([0.5, 0.5], [1.0, 2.0], [1.0, 1.0]), 800.0) ≈ 1.0
        @test isapprox(survival_laplace(BivariateTraitLaplace(; sus_shape = 1e12, inf_mean = 0.5, corr = 1.0), 1.0), exp(-1.0); rtol = 1e-11)

        # R18-L7: :Ø excluded as empty species in @sellke_network
        rn_osh = @sellke_network begin
            μ, I --> Ø
        end
        @test !(:Ø in Symbol.(Catalyst.species(rn_osh)))
    end
end
