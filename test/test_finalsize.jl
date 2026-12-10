using Test
using Catalyst
using Distributions
using Statistics
using Sellke

@isdefined(ModelFixture) || include("fixtures/models_t1_t20.jl")

@testset "Milestone 2 — SellkeFinalSize, Exact Oracles, beta_interval & Rao–Blackwell" begin

    @testset "1. Exact DP SIR oracle across (N, m, R0) grid" begin
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        M = 20_000
        grid = [
            (10, 1, 0.8),
            (10, 1, 1.5),
            (10, 1, 3.0),
            (50, 1, 1.5),
            (50, 5, 2.5),
        ]
        for (N, m, R0) in grid
            @testset "N=$N m=$m R0=$R0" begin
                n = N - m
                γ = 0.2
                β = R0 * γ
                rep = classify(sir, [:β => β, :γ => γ, :N => Float64(N)])
                u0 = [n, m, 0]
                pz_exact = sir_final_size_exact_dp(n, m, R0)
                counts = zeros(Int, n + 1)
                for r in 1:M
                    res = final_size(rep, u0; noise = SellkeNoise(1001, r))
                    counts[res.total_infected + 1] += 1
                end
                gof = pooled_chisq_gof(counts, pz_exact)
                @test gof.pval > 1e-3
                @test gof.tv < 0.025
            end
        end
    end

    @testset "2. Exact Rational{BigInt} & 1024-bit BigFloat Ball (1986) oracles (Gamma & Dirac)" begin
        M = 25_000
        n, m = 15, 1
        N = n + m

        # 2a. Integer-shape Gamma(3, 1/(3γ)) vs exact Rational{BigInt} Ball oracle
        sir_gamma = @sellke_network begin
            @parameters β γ k N
            β / N, S + I --> 2I
            ~ Gamma(k, 1 / (k * γ)), I --> R
        end
        β_rat, γ_rat = 9//20, 1//5  # β = 0.45, γ = 0.2, R0 = 2.25
        pz_rat, pz_exact = ball_final_size_exact_rational(n, m, β_rat, Rational{BigInt}(N), 3, γ_rat)
        @test sum(pz_exact) == 1//1

        rep_g = classify(sir_gamma, [:β => Float64(β_rat), :γ => Float64(γ_rat), :k => 3.0, :N => Float64(N)])
        counts_g = zeros(Int, n + 1)
        for r in 1:M
            res = final_size(rep_g, [n, m, 0]; noise = SellkeNoise(2001, r))
            counts_g[res.total_infected + 1] += 1
        end
        gof_g = pooled_chisq_gof(counts_g, pz_rat)
        @test gof_g.pval > 1e-3
        @test gof_g.tv < 0.02

        # 2b. Deterministic Dirac(1/γ) infectious period vs 1024-bit BigFloat Ball oracle
        sir_dirac = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> 2I
            ~ Dirac(1 / γ), I --> R
        end
        β_d, γ_d = 0.45, 0.2
        τ_bf = BigFloat(1) / BigFloat(γ_d)
        pz_dirac = ball_final_size_exact_bigfloat(n, m, β_d, N, θ -> exp(-θ * τ_bf))

        rep_d = classify(sir_dirac, [:β => β_d, :γ => γ_d, :N => Float64(N)])
        counts_d = zeros(Int, n + 1)
        for r in 1:M
            res = final_size(rep_d, [n, m, 0]; noise = SellkeNoise(2002, r))
            counts_d[res.total_infected + 1] += 1
        end
        gof_d = pooled_chisq_gof(counts_d, pz_dirac)
        @test gof_d.pval > 1e-3
        @test gof_d.tv < 0.02
    end

    @testset "3. Ball invariance of SEIR final size across latent rate σ" begin
        seir = @reaction_network begin
            β / N, S + I --> E + I
            σ, E --> I
            γ, I --> R
        end
        u0 = [:S => 45, :E => 0, :I => 5, :R => 0]
        # Under fixed SellkeNoise, varying σ ONLY scales E sojourn (non-infectious), so Z is
        # pathwise IDENTICAL across σ ∈ {0.01, 1.0, 100.0}!
        for r in 1:30
            tape = SellkeNoise(3001, r)
            z1 = final_size(seir, u0, [:β => 0.4, :σ => 0.01, :γ => 0.2, :N => 50.0]; noise = tape).total_infected
            z2 = final_size(seir, u0, [:β => 0.4, :σ => 1.0,  :γ => 0.2, :N => 50.0]; noise = tape).total_infected
            z3 = final_size(seir, u0, [:β => 0.4, :σ => 100.0,:γ => 0.2, :N => 50.0]; noise = tape).total_infected
            @test z1 == z2 == z3
        end
    end

    @testset "4. Exponential CompetingRisks == total-rate BranchingSojourn (ADR-003)" begin
        # CompetingRisks: I -> R at rate q1, I -> D at rate q2 (total rate q = q1 + q2)
        # BranchingSojourn: p1 = q1/q, p2 = q2/q, BOTH branches have dwell Exp(1/q)!
        q1, q2 = 0.18, 0.07
        q_tot = q1 + q2
        β = 0.55
        N, n, m = 20, 18, 2

        rn_comp = @sellke_network begin
            @parameters β q1 q2 N
            β / N, S + I --> 2I
            ~ Exponential(1 / q1), I --> R
            ~ Exponential(1 / q2), I --> D
        end
        rn_br = @sellke_network begin
            @parameters β q1 q2 N
            β / N, S + I --> 2I
            @branch I begin
                q1, ~ Exponential(1 / (q1 + q2)), I --> R
                q2, ~ Exponential(1 / (q1 + q2)), I --> D
            end
        end

        pmap = [:β => β, :q1 => q1, :q2 => q2, :N => Float64(N)]
        u0 = [:S => n, :I => m, :R => 0, :D => 0]
        rep_c = classify(rn_comp, pmap)
        rep_b = classify(rn_br, pmap)
        M = 20_000
        c_comp = zeros(Int, n + 1)
        c_br   = zeros(Int, n + 1)
        for r in 1:M
            c_comp[final_size(rep_c, u0; noise = SellkeNoise(4001, r)).total_infected + 1] += 1
            c_br[final_size(rep_b, u0; noise = SellkeNoise(4002, r)).total_infected + 1] += 1
        end
        res = two_sample_chisq(c_comp, c_br)
        @test res.pval > 1e-3
        @test res.tv < 0.025
    end

    @testset "5. Monotonicity coupling Z(β1) <= Z(β2) across T2, T4, T8" begin
        fixs = build_t1_t20_fixtures()
        by_id = Dict(f.id => f for f in fixs)

        # T2 SIR
        f2 = by_id[:T2]
        for r in 1:50
            tape = SellkeNoise(5001, r)
            z_lo = final_size(f2.rn, [:S => 45, :I => 5, :R => 0], [:β => 0.2, :γ => 0.2, :N => 50.0]; noise = tape).total_infected
            z_hi = final_size(f2.rn, [:S => 45, :I => 5, :R => 0], [:β => 0.5, :γ => 0.2, :N => 50.0]; noise = tape).total_infected
            @test z_lo <= z_hi
        end

        # T4 SEIR
        f4 = by_id[:T4]
        for r in 1:50
            tape = SellkeNoise(5002, r)
            z_lo = final_size(f4.rn, [:S => 45, :E => 0, :I1 => 3, :I2 => 0, :R => 0],
                              [:β => 0.2, :σ => 0.5, :γ => 0.2, :N => 48.0]; noise = tape).total_infected
            z_hi = final_size(f4.rn, [:S => 45, :E => 0, :I1 => 3, :I2 => 0, :R => 0],
                              [:β => 0.6, :σ => 0.5, :γ => 0.2, :N => 48.0]; noise = tape).total_infected
            @test z_lo <= z_hi
        end

        # T8 Two age classes
        f8 = by_id[:T8]
        for r in 1:50
            tape = SellkeNoise(5003, r)
            u0_8 = [:S1 => 25, :S2 => 25, :I1 => 2, :I2 => 0, :R1 => 0, :R2 => 0]
            z_lo = final_size(f8.rn, u0_8, [:β11 => 0.2, :β12 => 0.1, :β21 => 0.1, :β22 => 0.2, :γ => 0.2, :N => 52.0]; noise = tape).total_infected
            z_hi = final_size(f8.rn, u0_8, [:β11 => 0.5, :β12 => 0.25, :β21 => 0.25, :β22 => 0.5, :γ => 0.2, :N => 52.0]; noise = tape).total_infected
            @test z_lo <= z_hi
        end
    end

    @testset "6. Closed-form beta_interval exact containment, breakpoints & Rao–Blackwellised evidence" begin
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        n, m = 12, 1
        N = n + m
        u0 = [:S => n, :I => m, :R => 0]
        p_base = [:β => 0.4, :γ => 0.2, :N => Float64(N)]

        # 6a. Exact containment & endpoint tests across z_obs ∈ {0, 5, 12}
        for z_obs in (0, 5, n)
            nonempty_seen = 0
            for r in 1:40
                tape = SellkeNoise(6001 + z_obs, r)
                iv = beta_interval(sir, u0, p_base, z_obs, tape; param = :β)
                if iv.nonempty
                    nonempty_seen += 1
                    β_mid = isfinite(iv.hi) ? 0.5 * (iv.lo + iv.hi) : max(iv.lo + 1.0, 2.0 * iv.lo)
                    @test final_size(sir, u0, [:β => β_mid, :γ => 0.2, :N => Float64(N)]; noise = tape).total_infected == z_obs
                    # Left endpoint included (<= crossing rule) when shifted slightly right of ULP
                    if iv.lo > 0.0
                        @test final_size(sir, u0, [:β => iv.lo * (1.0 - 1e-7), :γ => 0.2, :N => Float64(N)]; noise = tape).total_infected < z_obs
                        @test final_size(sir, u0, [:β => iv.lo * (1.0 + 1e-12), :γ => 0.2, :N => Float64(N)]; noise = tape).total_infected == z_obs
                    end
                    if isfinite(iv.hi)
                        @test final_size(sir, u0, [:β => iv.hi * (1.0 + 1e-7), :γ => 0.2, :N => Float64(N)]; noise = tape).total_infected > z_obs
                    end
                end
            end
            @test nonempty_seen > 0
        end

        # 6b. Zero founder pressure edge case
        u0_zero = [:S => 10, :I => 0, :R => 0]
        @test final_size(sir, u0_zero, p_base; noise = SellkeNoise(6010, 1)).total_infected == 0
        iv_z0 = beta_interval(sir, u0_zero, p_base, 0, SellkeNoise(6010, 1))
        @test iv_z0.nonempty && iv_z0.lo == 0.0 && isinf(iv_z0.hi)
        iv_z3 = beta_interval(sir, u0_zero, p_base, 3, SellkeNoise(6010, 1))
        @test !iv_z3.nonempty

        # 6c. Exact Rao–Blackwellised marginal evidence P(Z = z_obs) vs independent DP quadrature!
        # Prior: β ~ Uniform(0.05, 1.0), γ = 0.2, N = 11 (n = 10, m = 1), z_obs = 6
        prior = Uniform(0.05, 1.0)
        z_obs_rb = 6
        n_rb, m_rb = 10, 1
        N_rb = n_rb + m_rb
        γ_rb = 0.2
        # Compute exact marginal evidence ∫ P_DP(Z = z_obs | β/γ) π(β) dβ via 200-point midpoint rule
        grid_n = 400
        a_p, b_p = 0.05, 1.0
        h_p = (b_p - a_p) / grid_n
        exact_evidence = sum(
            sir_final_size_exact_dp(n_rb, m_rb, (a_p + (i - 0.5) * h_p) / γ_rb)[z_obs_rb + 1] * h_p / (b_p - a_p)
            for i in 1:grid_n
        )

        rb = rao_blackwell_posterior(sir, [:S => n_rb, :I => m_rb, :R => 0],
                                     [:β => 0.4, :γ => γ_rb, :N => Float64(N_rb)],
                                     z_obs_rb, prior, 6_000; seed = 6020, param = :β)
        @test abs(rb.evidence_mean - exact_evidence) < 3.5 * rb.evidence_se
        @test rb.ess > 500.0
        @test rb.n_nonempty > 500

        # 6d. Multitype scalar-multiplier beta_interval via monotone bisection
        rn_mt = @reaction_network begin
            β * 1.0 / N, S1 + I1 --> 2I1
            β * 0.5 / N, S1 + I2 --> I1 + I2
            β * 0.5 / N, S2 + I1 --> I2 + I1
            β * 1.0 / N, S2 + I2 --> 2I2
            γ, I1 --> R1
            γ, I2 --> R2
        end
        u0_mt = [:S1 => 8, :S2 => 8, :I1 => 1, :I2 => 0, :R1 => 0, :R2 => 0]
        p_mt = [:β => 0.4, :γ => 0.2, :N => 17.0]
        tape_mt = SellkeNoise(6030, 3)
        z_ref = final_size(rn_mt, u0_mt, p_mt; noise = tape_mt).total_infected
        iv_mt = beta_interval(rn_mt, u0_mt, p_mt, z_ref, tape_mt; param = :β)
        @test iv_mt.nonempty
        @test iv_mt.lo <= 0.4 <= iv_mt.hi
    end

    @testset "7. O(Z) large-N scaling (N = 10^6, R0 < 1) & Level-2 rejection" begin
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        N_big = 1_000_000
        rep_big = classify(sir, [:β => 0.1, :γ => 0.2, :N => Float64(N_big)])  # R0 = 0.5
        u0_big = [N_big - 1, 1, 0]
        # Warm up
        final_size(rep_big, u0_big; noise = SellkeNoise(7001, 1))
        t_start = time()
        tot_z = 0
        for r in 1:100
            tot_z += final_size(rep_big, u0_big; noise = SellkeNoise(7001, r)).total_infected
        end
        elapsed = time() - t_start
        # 100 replicates at N=10^6 with R0=0.5 must run in well under 1 second (O(Z) not O(N))!
        @test elapsed < 1.0
        @test tot_z < 5_000

        # Non-Level-1 models explicitly rejected
        fixs = build_t1_t20_fixtures()
        by_id = Dict(f.id => f for f in fixs)
        for bad_id in (:T7b, :T10, :T12, :T13, :T15, :T16, :T20)
            f = by_id[bad_id]
            rep_b = classify(f.rn, f.p)
            @test_throws ArgumentError final_size(rep_b, zeros(Int, length(rep_b.structural.adapted.species)))
        end
    end

end
