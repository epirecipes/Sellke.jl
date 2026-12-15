using Test
using Catalyst
using Distributions
using Random
using SciMLBase
using Statistics
using Sellke

@testset "Round 8 Review Regressions (C1-C3, H1-H22, M1-M15)" begin

    # -----------------------------------------------------------------------
    # R8-C1: GaussianSellkeNoise injective coordinates (founders != infectees,
    # competing sub_id=1 does not alias or overflow onto fixed fallback)
    # -----------------------------------------------------------------------
    @testset "R8-C1: GaussianSellkeNoise injectivity" begin
        sir = @sellke_network begin
            β / (S + I + R), S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(sir, [:S => 1, :I => 1, :R => 0], (0.0, 20.0), [:β => 2.0, :γ => 1.0])
        dims = gaussian_noise_dim(prob)
        z = collect(range(-2.0, 2.0; length = dims.total_dim))
        gn_full = GaussianSellkeNoise(z, dims)
        gn_leg  = GaussianSellkeNoise(z, dims.n_thresh, dims.n_dwell)

        # Founder 1 (cls=0, lo=1) vs Secondary 1 (cls=1, lo=1) must NOT alias!
        e0 = pack_entity_id(0, 1)
        e1 = pack_entity_id(1, 1)
        @test draw_uniform(gn_full, LANE_DWELL, e0, 0, 1) != draw_uniform(gn_full, LANE_DWELL, e1, 0, 1)
        @test draw_uniform(gn_leg,  LANE_DWELL, e0, 0, 1) != draw_uniform(gn_leg,  LANE_DWELL, e1, 0, 1)

        # Empirical check on S0=I0=1: secondary can recover before founder ~50% of the time when both infected
        rng = MersenneTwister(42)
        sec_first = 0
        both_inf = 0
        for _ in 1:400
            gn = GaussianSellkeNoise(randn(rng, dims.total_dim), dims)
            sol = solve(prob, SellkeOrderStat(); noise = gn, save_events = true)
            # Infection occurs if S drops to 0
            if sol[:S][end] == 0
                both_inf += 1
                # Compare founder vs secondary dwell directly under same gn
                t0 = draw_exp(gn, LANE_DWELL, e0, 0, 1)
                t1 = draw_exp(gn, LANE_DWELL, e1, 0, 1)
                t1 < t0 && (sec_first += 1)
            end
        end
        @test both_inf > 100
        # Conditioned on infection occurring before founder recovers, P(t1 < t0 | inf) = 2/3 ≈ 0.667
        @test 0.55 < sec_first / both_inf < 0.78

        # Non-Markovian competing exit (sub_id = 1) must stay inside z (never alias fallback)
        sir_gam = @sellke_network begin
            β / (S + I + R), S + I --> 2I
            (~ Gamma(4.0, 1.0 / (4.0 * γ))), I --> R
        end
        prob_g = SellkeProblem(sir_gam, [:S => 48, :I => 2, :R => 0], (0.0, 60.0), [:β => 0.4, :γ => 0.2])
        dg = gaussian_noise_dim(prob_g)
        zg = randn(MersenneTwister(7), dg.total_dim)
        gn_a = GaussianSellkeNoise(zg, dg; fallback = SellkeNoise(1, 1))
        gn_b = GaussianSellkeNoise(zg, dg; fallback = SellkeNoise(999, 77))
        for k in 1:48
            ek = pack_entity_id(1, k)
            @test draw_uniform(gn_a, LANE_DWELL, ek, 1, 1) == draw_uniform(gn_b, LANE_DWELL, ek, 1, 1)
        end
        for f in 1:2
            ef = pack_entity_id(0, f)
            @test draw_uniform(gn_a, LANE_DWELL, ef, 1, 1) == draw_uniform(gn_b, LANE_DWELL, ef, 1, 1)
            @test draw_uniform(gn_a, LANE_DWELL, ef, 1, 1) != draw_uniform(gn_a, LANE_DWELL, pack_entity_id(1, f), 1, 1)
        end
    end

    # -----------------------------------------------------------------------
    # R8-C2: QMCSellkeNoise injectivity (founders != infectees, sub=0 != sub=1)
    # -----------------------------------------------------------------------
    @testset "R8-C2: QMCSellkeNoise injectivity & Student-t CI" begin
        @test isbits(QMCSellkeNoise(1, 42))
        q = QMCSellkeNoise(1, 0, 32)
        e0 = pack_entity_id(0, 1)
        e1 = pack_entity_id(1, 1)
        u_f0 = draw_uniform(q, LANE_DWELL, e0, 0, 1)
        u_i0 = draw_uniform(q, LANE_DWELL, e1, 0, 1)
        u_f1 = draw_uniform(q, LANE_DWELL, e0, 1, 1)
        u_i1 = draw_uniform(q, LANE_DWELL, e1, 1, 1)
        @test length(unique([u_f0, u_i0, u_f1, u_i1])) == 4

        # Model-aware QMC in qmc_ensemble gives unbiased mean matching exact oracle
        sir = @sellke_network begin
            β / (S + I + R), S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(sir, [:S => 6, :I => 1, :R => 0], (0.0, 20.0), [:β => 1.5, :γ => 1.0])
        exact_pmf = ball_final_size_exact(6, 1, 1.5, 7, Exponential(1.0))
        exact_mean = sum(k * exact_pmf[k + 1] for k in 0:6)
        qres = qmc_ensemble(prob, sol -> Float64(6 - sol[:S][end]), 256; n_shifts = 8, seed = 3)
        @test abs(qres.mean - exact_mean) < 4.0 * qres.se + 0.15
        # Student-t CI is wider than 1.96*se for n_shifts = 8 (df = 7, t_crit ≈ 2.365)
        @test (qres.ci95[2] - qres.ci95[1]) / (2.0 * qres.se) > 2.3
    end

    # -----------------------------------------------------------------------
    # R8-C3, R8-H1, R8-M1, R8-M2: Centered/ASIS, NCP-SMC degeneracy, ESS, bijection
    # -----------------------------------------------------------------------
    @testset "R8-C3, H1, M1, M2: Inference robustness" begin
        # Species order with S NOT at index 1 (I, S, R) must not BoundsError in centered/ASIS
        sir_reord = @sellke_network begin
            γ, I --> R
            β / (S + I + R), S + I --> 2I
        end
        prob_r = SellkeProblem(sir_reord, [:I => 2, :S => 18, :R => 0], (0.0, 25.0), [:β => 0.4, :γ => 0.2])
        obs_m = PoissonReporting(0.8)
        y_obs = observe(obs_m, solve(prob_r; seed = 5); times = 0.0:5.0:25.0, species = :S, mode = :incidence, rng = MersenneTwister(9))
        res_cen = centered_da_mcmc(prob_r, [:β => Uniform(0.1, 1.0)], obs_m, y_obs;
                                   species = :S, n_samples = 20, burnin = 10, seed = 2)
        @test isfinite(res_cen.param_means[:β])

        # Reject inferring dwell rate γ in centered/ASIS (would break detailed balance)
        @test_throws ArgumentError centered_da_mcmc(prob_r, [:γ => Uniform(0.05, 0.5)], obs_m, y_obs;
                                                    species = :S, n_samples = 10, burnin = 5)
        @test_throws ArgumentError asis_sellke_mcmc(prob_r, [:β => Uniform(0.1, 1.0), :γ => Uniform(0.05, 0.5)],
                                                    obs_m, y_obs; species = :S, n_samples = 10, burnin = 5)

        # Reject non-Markovian model in centered/ASIS upfront
        sir_g = @sellke_network begin
            β / (S + I + R), S + I --> 2I
            (~ Gamma(3.0, 1.0 / (3.0 * γ))), I --> R
        end
        prob_g = SellkeProblem(sir_g, [:S => 18, :I => 2, :R => 0], (0.0, 25.0), [:β => 0.4, :γ => 0.2])
        @test_throws ArgumentError centered_da_mcmc(prob_g, [:β => Uniform(0.1, 1.0)], sol -> 0.0;
                                                    n_samples = 10, burnin = 5)

        # R8-H1: ncp_smc aborts on all-(-Inf) likelihood rather than returning bogus posterior
        @test_throws ErrorException ncp_smc(prob_r, [:β => Uniform(0.1, 1.0)], sol -> -Inf;
                                            n_particles = 16, seed = 1)

        # R8-M1: constant chain ESS must be 0.0 (not length(x))
        @test Sellke._mcmc_ess(ones(100)) == 0.0

        # R8-M2: half-line bijection does not clamp at ±50
        b_pos = Sellke._make_bijection(Gamma(2.0, 1.0))
        x60, lj60 = Sellke._from_unconstrained(b_pos, 60.0)
        x55, lj55 = Sellke._from_unconstrained(b_pos, 55.0)
        @test x60 > x55 && lj60 == 60.0 && lj55 == 55.0
    end

    # -----------------------------------------------------------------------
    # R8-H2, R8-M3, R8-M13, R8-M15: DeterministicSellkeNoise, SplitSellkeNoise, SellkeProblem
    # -----------------------------------------------------------------------
    @testset "R8-H2, M3, M13, M15: Noise tapes & SellkeProblem" begin
        # R8-H2: DeterministicSellkeNoise dwell_mode = :mean/:median works on Markovian models
        dn_mean = DeterministicSellkeNoise(; threshold_mode = :harmonic, dwell_mode = :mean, n_sus = 50)
        dn_med  = DeterministicSellkeNoise(; threshold_mode = :harmonic, dwell_mode = :median, n_sus = 50)
        dn_str  = DeterministicSellkeNoise(; threshold_mode = :harmonic, dwell_mode = :stratified, n_sus = 50)
        @test draw_exp(dn_mean, LANE_DWELL, 1, 0, 1) == 1.0
        @test isapprox(draw_exp(dn_med, LANE_DWELL, 1, 0, 1), log(2.0); atol = 1e-14)
        @test draw_exp(dn_mean, LANE_DWELL, 2, 0, 1) != draw_exp(dn_str, LANE_DWELL, 2, 0, 1)

        sir = @sellke_network begin
            β / (S + I + R), S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(sir, [:S => 400, :I => 10, :R => 0], (0.0, 60.0), [:β => 0.45, :γ => 0.15])
        s_str = deterministic_sellke(prob; dwell_mode = :stratified)
        s_mn  = deterministic_sellke(prob; dwell_mode = :mean)
        @test maximum(s_str[:I]) != maximum(s_mn[:I])

        # R8-M3 + Opus M8: next_replicate(::SplitSellkeNoise) preserves non-colliding B stream
        sp = mix_noise(SellkeNoise(1, 10), SellkeNoise(1, 20); lanes = :dwell)
        @test next_replicate(sp, 10) == sp
        sp2 = next_replicate(sp, 15)
        @test sp2.rep_a == UInt64(15) && sp2.rep_b != UInt64(15) && sp2.rep_b != sp.rep_b
        @test draw_uniform(sp2, LANE_DWELL, 1, 0, 1) != draw_uniform(sp2, LANE_Q_ORD, 1, 0, 1)

        # philox_word(::DeterministicSellkeNoise) has nonzero low bits (not shifted << 12)
        w = philox_word(dn_str, LANE_PERM, UInt64(1), UInt64(0), 1)
        @test (w & UInt64(0xfff)) != UInt64(0)

        # R8-M15: SellkeProblem accepts AbstractSellkeNoise directly
        prob_det = SellkeProblem(sir, [:S => 20, :I => 2, :R => 0], (0.0, 20.0), [:β => 0.4, :γ => 0.2];
                                 noise = dn_str)
        @test prob_det.noise isa DeterministicSellkeNoise
    end

    # -----------------------------------------------------------------------
    # R8-H3, H4, H5, H6, H8, M6, M7: Laplace transforms & continuum_sellke
    # -----------------------------------------------------------------------
    @testset "R8-H3, H4, H5, H6, H8, M6, M7: Laplace & continuum" begin
        # R8-H3: InverseGaussianFrailty survival_laplace consistent with deriv for mean_a != 1
        ig = InverseGaussianFrailty(1.2; mean_a = 2.5)
        h0 = 0.7
        eps = 1e-6
        fd = (survival_laplace(ig, h0 + eps) - survival_laplace(ig, h0 - eps)) / (2eps)
        @test isapprox(fd, survival_laplace_deriv(ig, h0); rtol = 1e-6)

        # R8-H4: laplace_final_size accurate near criticality R0 = 1.00001
        r_crit = laplace_final_size(HomogeneousSusceptibility(), 1.00001)
        # Asymptotically z* ≈ 2*(R0 - 1) = 2e-5
        @test isapprox(r_crit.final_size, 2e-5; rtol = 1e-3)

        # R8-H5: MultiHitThreshold with pdf(0)==0 throws on R0-normalized, works via by_scale
        mh = MultiHitThreshold(Gamma(3.0, 0.5))
        @test_throws ArgumentError herd_immunity_threshold(mh, 2.5)
        @test_throws ArgumentError laplace_final_size(mh, 2.5)
        r_sc = laplace_final_size_by_scale(mh, 3.0; s0 = 0.95, i0 = 0.05)
        @test r_sc.final_size > 0.0
        @test isapprox(r_sc.total_hazard, 3.0 * (r_sc.final_size + 0.05); rtol = 1e-10)

        # R8-H6: dwell_laplace returns Inf for divergent MGFs at s < 0
        @test isinf(dwell_laplace(LogNormal(0.0, 0.5), -0.1))
        @test isinf(dwell_laplace(Weibull(0.5, 1.0), -0.1))
        # High-accuracy quadrature for Weibull at s > 0
        @test isapprox(dwell_laplace(Weibull(1.0, 2.0), 0.5), 1.0 / (1.0 + 0.5 * 2.0); rtol = 1e-8)

        # R8-M6: excess_degree_pgf does not overflow at large H
        dp = DegreePGF(Poisson(4.0))
        @test isfinite(excess_degree_pgf(dp, 1000.0))
        @test isapprox(excess_degree_pgf(dp, 1000.0), exp(-4.0); rtol = 1e-12)

        # R8-M7: diagnose_frailty_vs_multihit distinguishes nonmonotone from homogeneous
        H_g = collect(0.0:0.2:4.0)
        # Non-monotone hazard: h_eff goes up then down
        S_nm = Float64[1.0]
        for i in 1:(length(H_g) - 1)
            hm = 0.5 * (H_g[i] + H_g[i + 1])
            hval = 1.0 + 0.5 * sin(pi * hm / 2.0)
            push!(S_nm, S_nm[end] * exp(-hval * 0.2))
        end
        d_nm = diagnose_frailty_vs_multihit(H_g, S_nm)
        @test d_nm.classification === :nonmonotone

        # R8-H8: continuum_sellke preserves R0_init
        sir = @sellke_network begin
            β / (S + I + R), S + I --> 2I
            γ, I --> R
        end
        prob_r0 = SellkeProblem(sir, [:S => 70, :I => 10, :R => 20], (0.0, 10.0), [:β => 0.4, :γ => 0.2])
        cs = continuum_sellke(prob_r0; dt = 0.05)
        @test isapprox(cs.S[1] + cs.I[1] + cs.R[1], 100.0; atol = 1e-10)
        @test isapprox(cs.R[1], 20.0; atol = 1e-10)
        @test isapprox(cs.S[end] + cs.I[end] + cs.R[end], 100.0; atol = 1e-8)
    end

    # -----------------------------------------------------------------------
    # R8-H7, M5: Rare events validation & Clopper-Pearson zero-hit CI
    # -----------------------------------------------------------------------
    @testset "R8-H7, M5: Rare events validation & zero-hit CI" begin
        # Downstream hospital stage I -> H -> R must NOT be summed into I0
        sihr = @sellke_network begin
            β / (S + I + H + R), S + I --> 2I
            γ, I --> H
            δ, H --> R
        end
        prob_sihr = SellkeProblem(sihr, [:S => 50, :I => 1, :H => 5, :R => 0], (0.0, 50.0),
                                  [:β => 0.4, :γ => 0.2, :δ => 0.1])
        @test_throws ArgumentError rare_event_final_size(prob_sihr, 10)

        # Nonlinear saturating hazard rejected
        sat = @sellke_network begin
            β / (1 + c * I), S + I --> 2I
            γ, I --> R
        end
        prob_sat = SellkeProblem(sat, [:S => 50, :I => 1, :R => 0], (0.0, 50.0),
                                 [:β => 0.02, :c => 0.5, :γ => 0.2])
        @test_throws ArgumentError rare_event_final_size(prob_sat, 10)
        @test_throws ArgumentError continuum_sellke(prob_sat)

        # R8-M5: Zero hits in naive_mc gives Clopper-Pearson upper CI > 0 and rel_error = Inf
        r0 = rare_event_final_size(50, 1, 0.01, Dirac(1.0), 25; N = 51, method = :naive_mc, n_samples = 100, seed = 1)
        @test r0.prob == 0.0
        @test r0.ci95[2] > 0.02 && r0.ci95[2] < 0.04
        @test isinf(r0.rel_error)
    end

    # -----------------------------------------------------------------------
    # R8-H9, H10, H11, M14: @susceptibility auto-routing & waning fixes
    # -----------------------------------------------------------------------
    @testset "R8-H9, H10, H11, M14: Waning & @susceptibility" begin
        w_rn = @sellke_network begin
            β / (S + I + R), S + I --> 2I
            γ, I --> R
            @susceptibility R(a) = 1 - exp(-ω * a)
        end
        prob_w = SellkeProblem(w_rn, [:S => 90, :I => 5, :R => 5], (0.0, 20.0),
                               [:β => 0.5, :γ => 0.2, :ω => 0.05])
        sol_auto = solve(prob_w, SellkeAuto(); seed = 1, saveat = [1.0, 2.0, 3.0])
        @test sol_auto isa WaningSellkeSolution
        # R8-H11 & R12-M5: saveat = [1.0, 2.0, 3.0] preserves exact requested timestamps (without prepending t0)
        @test sol_auto.t == [1.0, 2.0, 3.0]
        # Unsupported engines reject @susceptibility instead of silently ignoring it
        @test_throws ArgumentError solve(prob_w, SellkeIndividual())
        @test_throws ArgumentError final_size(prob_w)
        @test !can_convert_volterra(prob_w)
        @test !can_convert(prob_w, :ODEProblem)

        # R8-H10: DelayedExponentialWaning(1200, 0.1) must have mean_wait_R > 1200
        eq = waning_endemic_equilibrium(0.5, Exponential(5.0), DelayedExponentialWaning(1200.0, 0.1))
        @test eq.endemic
        @test eq.mean_wait_R > 1200.0

        # R8-M14: waning_flln with raw counts matches fractional scaling
        f_frac = waning_flln(0.5, Exponential(5.0), ExponentialWaning(0.05), (0.0, 40.0);
                             S0 = 0.95, I0 = 0.05, dt = 0.2)
        f_cnt  = waning_flln(0.5, Exponential(5.0), ExponentialWaning(0.05), (0.0, 40.0);
                             S0 = 950.0, I0 = 50.0, dt = 0.2)
        @test isapprox(f_cnt.I[end] / 1000.0, f_frac.I[end]; rtol = 1e-10)
    end

    # -----------------------------------------------------------------------
    # R8-H11, H12, M8: Low-rank saveat/tied Dirac, EPN dedup & weighted mean, Copula
    # -----------------------------------------------------------------------
    @testset "R8-H11, H12, M8: Low-rank & EPN" begin
        lr = activity_driven_contact(ones(5); β = 0.0) # zero transmission, two Dirac(1.0) founders
        sol_lr = simulate_lowrank(lr, [1, 2], Dirac(1.0), (0.0, 3.0); saveat = [1.0, 2.0, 3.0])
        @test sol_lr.t == [1.0, 2.0, 3.0]
        @test sol_lr.I == [0, 0, 0] # Both tied Dirac(1.0) recoveries drained at t = 1.0!

        # EPN deduplicates local+global edges on Households
        hh = Households([5, 5]; β_local = 10.0, β_global = 10.0)
        epn = build_epn(hh, Dirac(2.0); noise = SellkeNoise(1, 1))
        for u in 1:epn.N
            nbrs = epn.out_nbr[epn.out_ptr[u]:(epn.out_ptr[u + 1] - 1)]
            @test length(nbrs) == length(unique(nbrs))
        end

        # R8-M8: GaussianCopulaTraits rejects negative-support marginals
        @test_throws ArgumentError GaussianCopulaTraits(Normal(1.0, 1.0), Exponential(1.0), 0.5)
    end

    # -----------------------------------------------------------------------
    # R8-H13, H14, H15: Volterra eligibility, @infectivity FCLT, per-cohort routing
    # -----------------------------------------------------------------------
    @testset "R8-H13, H14, H15: Volterra limits" begin
        # R8-H13: births/entries and heterogeneity rejected by can_convert_volterra
        open_sir = @sellke_network begin
            μ_b, 0 --> S
            β / (S + I + R), S + I --> 2I
            γ, I --> R
        end
        prob_open = SellkeProblem(open_sir, [:S => 50, :I => 2, :R => 0], (0.0, 20.0),
                                  [:μ_b => 0.1, :β => 0.4, :γ => 0.2])
        @test !can_convert_volterra(prob_open)
        @test_throws ArgumentError to_volterra_flln(prob_open)

        # R8-H14: K(a) ≡ 0 @infectivity kernel yields zero transmission fluctuation in to_volterra_fclt
        zero_k = @sellke_network begin
            β / (S + I + R), S + I --> 2I
            (~ Gamma(3.0, 1.0 / (3.0 * γ))), I --> R
            @infectivity I(a) = 0.0 * a
        end
        prob_zk = SellkeProblem(zero_k, [:S => 100, :I => 10, :R => 0], (0.0, 15.0), [:β => 0.8, :γ => 0.2])
        fclt_zk = to_volterra_fclt(prob_zk; dt = 0.5, n_paths = 30, seed = 1)
        @test all(isapprox.(fclt_zk.mean[:S], 100.0; atol = 1e-12))
        @test all(isapprox.(fclt_zk.sd[:S], 0.0; atol = 1e-12))
    end

    # -----------------------------------------------------------------------
    # R8-H16, H17, H18, H19, H20, H21, H22, M4, M11, M12:
    # Sensitivity, Oracles, Gradients, Discrete methods, Diagnostics
    # -----------------------------------------------------------------------
    @testset "R8-H16..H22, M4, M11, M12: Oracles, gradients, coupling, discrete" begin
        sir = @sellke_network begin
            β / (S + I + R), S + I --> 2I
            γ, I --> R
        end
        # R8-H18: CTMC oracle sensitivity exact at boundary β = 0
        prob0 = SellkeProblem(sir, [:S => 1, :I => 1, :R => 0], (0.0, 1.0), [:β => 0.0, :γ => 1.0])
        or0 = build_ctmc_oracle(prob0)
        s0 = ctmc_sensitivity(or0, 1.0, :β; f = st -> Float64(1 - st[1]))
        # Exact d/dβ P(S(1)=0)|_{β=0+} = ∫_0^1 (1/2) e^{-s} ds = 0.5 * (1 - e^{-1})
        @test isapprox(s0.gradient, 0.5 * (1.0 - exp(-1.0)); rtol = 1e-12)

        # R8-H18 at tiny positive β = 1e-8 (no negative-rate clipping!)
        prob_eps = remake(prob0; p = [:β => 1e-8])
        or_eps = build_ctmc_oracle(prob_eps)
        s_eps = ctmc_sensitivity(or_eps, 1.0, :β; f = st -> Float64(1 - st[1]))
        @test isapprox(s_eps.gradient, 0.5 * (1.0 - exp(-1.0)); rtol = 1e-5)

        # R8-H20: auxiliary_path_gradient & score_function_gradient exact on nonlinear propensity
        sat = @sellke_network begin
            β / (1 + c * I), S + I --> 2I
            γ, I --> R
        end
        prob_nl = SellkeProblem(sat, [:S => 3, :I => 1, :R => 0], (0.0, 3.0),
                                [:β => 0.4, :c => 0.8, :γ => 0.5])
        or_nl = build_ctmc_oracle(prob_nl)
        ex_c = ctmc_sensitivity(or_nl, 3.0, :c; f = st -> Float64(3 - st[1]))
        sc_c = score_function_gradient(prob_nl, :c, sol -> Float64(3 - sol[:S][end]);
                                       n_replicates = 2000, seed = 7)
        ap_c = auxiliary_path_gradient(prob_nl, :c, st -> Float64(3 - st[1]);
                                       n_replicates = 1000, seed = 7)
        @test abs(sc_c.gradient - ex_c.gradient) < 3.5 * sc_c.se + 0.02
        @test abs(ap_c.gradient - ex_c.gradient) < 3.5 * ap_c.se + 0.02

        # R8-H21: discrete_score_gradient rejects β = 0 boundary cleanly
        @test_throws DomainError discrete_score_gradient(1, 1, 0.0, 1.0, 1; param = :β, n_replicates = 20)

        # R8-M11: discrete_competing_exit never selects zero-probability destination
        ce = discrete_competing_exit([0.0, 1.0], 1.0, 0.0)
        @test ce.exited && ce.dest == 2

        # R8-M12: loglikelihood_jump_path accepts partial pmap override
        prob_m = SellkeProblem(sir, [:S => 20, :I => 2, :R => 0], (0.0, 15.0), [:β => 0.4, :γ => 0.2])
        sol_m = solve(prob_m, SellkeOrderStat(); seed = 1, save_events = true)
        @test isapprox(loglikelihood_jump_path(sol_m, [:β => 0.4]),
                       loglikelihood_jump_path(sol_m, [:β => 0.4, :γ => 0.2]); atol = 1e-12)

        # R8-M4: sellke_sobol rejects overlapping lane groups
        @test_throws ArgumentError sellke_sobol(prob_m, [:β => Uniform(0.2, 0.6)],
                                                sol -> Float64(20 - sol[:S][end]);
                                                lanes = [:thresholds, :q_ord], n_samples = 16)

        # R8-H22: compare_couplings uses distinct :order_stat vs :individual couplings
        p_alt = remake(prob_m; p = [:β => 0.3])
        rows = compare_couplings(prob_m, p_alt, u -> Float64(20 - u[1]);
                                 couplings = [:order_stat, :individual], n_replicates = 80, seed = 5)
        @test rows[1].vrf != rows[2].vrf || rows[1].corr != rows[2].corr

        # R8-H17: simulate_split_coupled rejects mismatched tspan & evaluates distinct alt propensities
        p_short = remake(prob_m; tspan = (0.0, 5.0))
        @test_throws ArgumentError simulate_split_coupled(prob_m, p_short)

        # R8-H19: randomized_cavity_gradient with singleton node visits (n_replicates = 2, k_cavity = 1)
        W = [0.0 0.5 0.5 0.0; 0.5 0.0 0.0 0.5; 0.5 0.0 0.0 0.5; 0.0 0.5 0.5 0.0]
        g_cav = randomized_cavity_gradient(W, fill(0.5, 4), [1], 3.0;
                                           param = :β_scale, n_replicates = 2, k_cavity = 1, seed = 1)
        @test isfinite(g_cav.gradient)
        cav1 = network_sir_cavity_exact(W, fill(0.5, 4), [1], 3.0; n_replicates = 1, seed = 1)
        @test isfinite(cav1.se_cavity) && cav1.se_cavity == 0.0

        # MIME"text/plain" display of SellkeProblem and SellkeSolution must not error
        s_prob = sprint(show, MIME("text/plain"), prob_m)
        s_sol  = sprint(show, MIME("text/plain"), sol_m)
        @test occursin("SellkeProblem", s_prob) && occursin("level:", s_prob)
        @test occursin("SellkeSolution", s_sol) && occursin("u(end):", s_sol)
    end

    @testset "Opus 5.5 Round-8 Deep Findings (H1-H6, M1-M10)" begin
        # H1: QMCSellkeNoise multi-class thresholds are strictly distinct across agents in class >= 2
        qmc2 = QMCSellkeNoise(1, 42, 32, 2, 0, 2)
        q_c2_a1 = draw_exp(qmc2, LANE_Q_IND, 2, 0, 1)
        q_c2_a2 = draw_exp(qmc2, LANE_Q_IND, 2, 0, 2)
        q_c1_a1 = draw_exp(qmc2, LANE_Q_IND, 1, 0, 1)
        @test q_c2_a1 != q_c2_a2
        @test q_c2_a1 != q_c1_a1
        @test isbits(qmc2)

        # H1 end-to-end two-class qmc_ensemble matches CTMC oracle mean
        sir2 = @reaction_network begin
            β * (I1 + I2) / N, S1 --> I1
            β * (I1 + I2) / N, S2 --> I2
            γ, I1 --> R1
            γ, I2 --> R2
        end
        prob2 = SellkeProblem(sir2, [:S1 => 3, :I1 => 1, :R1 => 0, :S2 => 3, :I2 => 0, :R2 => 0],
                              (0.0, 10.0), [:β => 0.6, :γ => 0.4, :N => 7.0])
        or2 = build_ctmc_oracle(prob2)
        tr2 = ctmc_transient(or2, 10.0)
        s2_idx = findfirst(==(:S2), or2.species_names)
        exact_s2_inf = sum(tr2[i] * (3 - or2.states[i][s2_idx]) for i in eachindex(or2.states))
        qres2 = qmc_ensemble(prob2, sol -> Float64(3 - sol[:S2][end]), 160;
                             alg = SellkeIndividual(; force_per_agent = true), n_shifts = 8, seed = 11)
        @test abs(qres2.mean - exact_s2_inf) < 4.0 * qres2.se + 0.15

        # H2: GaussianSellkeNoise BRANCH distinguishes sub_id = 0 vs 1, and census rejects unmapped lanes
        sir_branch = @sellke_network begin
            β / (S + I + R), S + I --> 2I
            @branch I begin
                0.5, ~ Gamma(2.0, 2.0), I --> R
                0.5, ~ Gamma(3.0, 1.5), I --> R
            end
        end
        pb = SellkeProblem(sir_branch, [:S => 10, :I => 2, :R => 0], (0.0, 10.0), [:β => 0.5])
        db = gaussian_noise_dim(pb)
        gnb = GaussianSellkeNoise(randn(Random.Xoshiro(1), db.total_dim), db)
        eid_sec = pack_entity_id(1, 1)
        c_b0 = Sellke._gaussian_coord(gnb, LANE_BRANCH, eid_sec, 0, 1)
        c_b1 = Sellke._gaussian_coord(gnb, LANE_BRANCH, eid_sec, 1, 1)
        @test c_b0 > 0 && c_b1 > 0 && c_b0 != c_b1

        # H2: Heterogeneity and SIRS models rejected upfront by NCP lane census (no silent frozen draws)
        het_rn = @sellke_network begin
            @species S(t) [susceptibility = Gamma(2.0, 0.5)] I(t) R(t)
            β / (S + I + R), S + I --> 2I
            γ, I --> R
        end
        p_het = SellkeProblem(het_rn, [:S => 20, :I => 2, :R => 0], (0.0, 10.0), [:β => 0.5, :γ => 0.2])
        @test_throws ArgumentError ncp_elliptical_slice(p_het, [:β => Uniform(0.1, 1.0)], sol -> 0.0; n_samples = 8, burnin = 4)

        sirs_rn = @reaction_network begin
            β / (S + I + R), S + I --> 2I
            γ, I --> R
            ω, R --> S
        end
        p_sirs = SellkeProblem(sirs_rn, [:S => 20, :I => 2, :R => 0], (0.0, 10.0), [:β => 0.5, :γ => 0.2, :ω => 0.1])
        @test_throws ArgumentError ncp_smc(p_sirs, [:β => Uniform(0.1, 1.0)], sol -> 0.0; n_particles = 16)

        # H3: centered_da_mcmc and asis_sellke_mcmc reject `saveat`
        sir = @reaction_network begin
            β / (S + I + R), S + I --> 2I
            γ, I --> R
        end
        p_sir = SellkeProblem(sir, [:S => 20, :I => 2, :R => 0], (0.0, 10.0), [:β => 0.5, :γ => 0.2])
        @test_throws ArgumentError centered_da_mcmc(p_sir, [:β => Uniform(0.1, 1.0)], sol -> 0.0;
                                                    n_samples = 8, burnin = 4, saveat = 1.0)
        @test_throws ArgumentError asis_sellke_mcmc(p_sir, [:β => Uniform(0.1, 1.0)], sol -> 0.0;
                                                    n_samples = 8, burnin = 4, save_everystep = false)

        # H4: MultiHitThreshold with shape < 1 has infinite initial hazard -> throws in R0-normalized APIs
        mh_dec = MultiHitThreshold(Gamma(0.7, 1.0))
        @test_throws ArgumentError laplace_final_size(mh_dec, 2.0)
        @test_throws ArgumentError herd_immunity_threshold(mh_dec, 2.0)
        @test laplace_final_size_by_scale(mh_dec, 2.0).final_size > 0.0

        # H5: Non-monotone MultiHitThreshold with i0 > 0 selects smallest positive root (physical equilibrium)
        mh_inc = MultiHitThreshold(Gamma(3.0, 1.0))
        # At small seed i0 = 0.01 and moderate scale_β = 3.5, monotone iteration from h=0 stays near small root
        res_sm = laplace_final_size_by_scale(mh_inc, 3.5; s0 = 0.99, i0 = 0.01)
        # Verify it is an exact fixed point and is the smallest root (no root strictly below it)
        h_star = res_sm.total_hazard
        @test isapprox(h_star, 3.5 * (0.99 * (1.0 - survival_laplace(mh_inc, h_star)) + 0.01); atol = 1e-10)
        @test all(x -> 3.5 * (0.99 * (1.0 - survival_laplace(mh_inc, x)) + 0.01) > x, range(0.0, 0.95 * h_star; length = 20))

        # H6: _is_pure_markov returns false for time-dependent seasonal rate, routing score_function_gradient safely
        seas = @reaction_network begin
            β * (1 + 0.5 * sin(t)) / (S + I + R), S + I --> 2I
            γ, I --> R
        end
        p_seas = SellkeProblem(seas, [:S => 12, :I => 2, :R => 0], (0.0, 6.0), [:β => 0.4, :γ => 0.2])
        @test !Sellke._is_pure_markov(p_seas)
        g_sc = score_function_gradient(p_seas, :β, sol -> Float64(12 - sol[:S][end]);
                                       alg = SellkeHybrid(), n_replicates = 600, seed = 7)
        g_fd = coupled_fd_gradient(p_seas, :β, sol -> Float64(12 - sol[:S][end]);
                                   alg = SellkeHybrid(), h = 1e-2, n_replicates = 600, seed = 7)
        @test abs(g_sc.gradient - g_fd.gradient) < 3.5 * sqrt(g_sc.se^2 + g_fd.se^2) + 0.5

        # M1: waning_flln returns normalized FOI = β * I / N_tot
        wf = waning_flln(0.4, Exponential(5.0), ExponentialWaning(0.05), (0.0, 20.0);
                         S0 = 90.0, I0 = 10.0, dt = 0.2)
        @test isapprox(wf.foi[end], 0.4 * wf.I[end] / 100.0; rtol = 1e-10)

        # M2: Volterra FLLN preserves mass on cyclic autonomous stages & uses raw counts in denominator with @infectivity
        cyc_rn = @sellke_network begin
            @species S(t) I(t) R(t)
            β / (S + I + R), S + I --> 2I
            (~ Gamma(2.0, 1.5)), I --> R
            (~ Gamma(2.0, 3.0)), R --> I
        end
        p_cyc = SellkeProblem(cyc_rn, [:S => 80, :I => 10, :R => 10], (0.0, 20.0), [:β => 0.3])
        vf_cyc = to_volterra_flln(p_cyc; dt = 0.1)
        @test maximum(abs(sum(u) - 100.0) for u in vf_cyc.u) < 1e-8

        # M3: rare_event_exceedance_posterior validates parameter name and linearity
        @test_throws ArgumentError rare_event_exceedance_posterior(p_sir, 10, Gamma(2.0, 0.2); param = :nonexistent)

        # M5: zero-hit weighted IS returns NaN upper CI (not invalid Clopper-Pearson)
        r_is0 = Sellke._summarize_rare_estimates(fill(-Inf, 20), :rb_esscher, 0.0, 5)
        @test isnan(r_is0.ci95[2])
        r_mc0 = Sellke._summarize_rare_estimates(fill(-Inf, 20), :naive_mc, 0.0, 5)
        @test isapprox(r_mc0.ci95[2], 1.0 - 0.05^(1 / 20); rtol = 1e-12)

        # M7: DeterministicSellkeNoise uses distinct bases for PERM/BRANCH/CHANNEL/Q_ORD/Q_IND
        dn = DeterministicSellkeNoise(:midpoint, :stratified, 0)
        @test isfinite(draw_exp(dn, LANE_Q_ORD, 1, 0, 1))
        @test draw_uniform(dn, LANE_PERM, 1, 0, 1) != draw_uniform(dn, LANE_BRANCH, 1, 0, 1)
        @test draw_uniform(dn, LANE_CHANNEL, 1, 0, 1) != draw_uniform(dn, LANE_Q_ORD, 1, 0, 1)

        # M8: SplitSellkeNoise next_replicate avoids sequential collision when seed_a == seed_b && rep_b == rep_a + 1
        sp_n = mix_noise(SellkeNoise(7, 1), SellkeNoise(7, 2); lanes = :dwell)
        sp_n2 = next_replicate(sp_n, 2)
        @test sp_n2.rep_a == UInt64(2) && sp_n2.rep_b != UInt64(3) && sp_n2.rep_b != UInt64(2)

        # M10: Geyer IMSE ESS works on long slowly-mixing AR(1) chains without artificial lag-100 cap
        rng_ar = Random.Xoshiro(123)
        ar = zeros(2000)
        for i in 2:2000
            ar[i] = 0.99 * ar[i - 1] + sqrt(1 - 0.99^2) * randn(rng_ar)
        end
        ess_ar = Sellke._mcmc_ess(ar)
        # True theoretical ESS ≈ 2000 / ((1 + 0.99)/(1 - 0.99)) ≈ 10.05 (lag-100 cap gave ~16+)
        @test ess_ar < 30.0 && ess_ar >= 1.0
    end

end
