# ===========================================================================
# S2: Keyed First-Report Marks & Cohort Multinomial Allocation Tests (ADR-011)
# ===========================================================================

using Test
using Catalyst
using LinearAlgebra
using SciMLBase
using Sellke

@testset "S2: First-Report Marks, Cohort Allocation & Observation Sub-Lanes" begin
    @testset "Observation lane isolation & DelayedReporting contract preserved" begin
        # Lanes 24..29 are strictly disjoint from lanes 1..23
        obs_lanes = (LANE_OBS_CAPTURE, LANE_OBS_DELAY, LANE_OBS_LINKAGE,
                     LANE_OBS_REVISION, LANE_OBS_AVAIL, LANE_OBS_TEST)
        @test collect(obs_lanes) == UInt64.(24:29)
        @test SELLKE_LANE_GROUPS[:obs] == obs_lanes

        # Existing DelayedReporting rejection of BinomialReporting & PrevalenceSurvey intact
        @test_throws ArgumentError DelayedReporting(BinomialReporting(0.5), [0.5, 0.5])
        @test_throws ArgumentError DelayedReporting(PrevalenceSurvey(10), [0.5, 0.5])

        # Adding observation marking changes zero epidemic draws in passive worlds
        rn_sir = @sellke_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        noise_base = SellkeNoise(52001, 1)
        prob = SellkeProblem(rn_sir, [:S => 20, :I => 2, :R => 0], (0.0, 10.0),
                             [:β => 0.5, :γ => 0.2, :N => 22.0]; noise = noise_base)
        sol_a = solve(prob, SellkeDiscrete(; dt = 1.0); save_transmission_tree = true)
        # Draw observation marks on the same SellkeNoise
        eps = each_episode(sol_a)
        marks = [mark_first_report(noise_base, Int(round(ep.entry_time)), 0.7, [0.25, 0.5, 0.25];
                                   entity_id = ep.case_id) for ep in eps]
        sol_b = solve(prob, SellkeDiscrete(; dt = 1.0); save_transmission_tree = true)
        @test sol_a.t == sol_b.t && sol_a.u == sol_b.u
        @test length(marks) == length(eps)

        # mix_noise with :obs keeps epidemic identical while changing observation draws
        noise_alt_obs = mix_noise(noise_base, SellkeNoise(99999, 1); lanes = :obs)
        sol_c = solve(remake(prob; noise = noise_alt_obs), SellkeDiscrete(; dt = 1.0))
        @test sol_c.t == sol_a.t && sol_c.u == sol_a.u
        @test draw_uniform(noise_base, LANE_OBS_CAPTURE, 1, 1, 1) !=
              draw_uniform(noise_alt_obs, LANE_OBS_CAPTURE, 1, 1, 1)
        @test draw_uniform(noise_base, LANE_Q_ORD, 1, 1, 1) ==
              draw_uniform(noise_alt_obs, LANE_Q_ORD, 1, 1, 1)
    end

    @testset "Three equivalent individual first-report methods match exact defective law" begin
        α = 0.75
        h = [0.25, 0.50, 0.25]
        expected_probs = [α * h[1], α * h[2], α * h[3], 1.0 - α]  # lag 0, 1, 2, never
        M = 20_000

        for meth in (:two_draw, :one_draw, :hazard)
            counts = zeros(Int, 4)
            all_valid = true
            for rep in 1:M
                m = mark_first_report(SellkeNoise(52010, rep), 5, α, h;
                                      entity_id = 42, episode_id = 1, attempt = 1,
                                      method = meth)
                if m.captured
                    all_valid &= (m.status === :reported && m.visible && m.report_step == 5 + m.delay)
                    counts[m.delay + 1] += 1
                else
                    all_valid &= (m.status === :never && !m.visible && m.delay === nothing && m.report_step === nothing)
                    counts[4] += 1
                end
            end
            @test all_valid
            for k in 1:4
                p_hat = counts[k] / M
                p_true = expected_probs[k]
                se = sqrt(p_true * (1.0 - p_true) / M)
                @test abs(p_hat - p_true) <= 4.0 * se + 1e-3
            end
        end

        # Two-draw coupling property: increasing α keeps delay identical for every already-captured case
        noise = SellkeNoise(52011, 1)
        all_preserved = true
        for id in 1:500
            m_lo = mark_first_report(noise, 3, 0.4, h; entity_id = id, method = :two_draw)
            m_hi = mark_first_report(noise, 3, 0.8, h; entity_id = id, method = :two_draw)
            if m_lo.captured
                all_preserved &= (m_hi.captured && m_hi.delay == m_lo.delay)
            end
        end
        @test all_preserved

        # Cutoff separates :reported, :late, and :never cleanly
        n_rep = 0; n_late = 0; n_never = 0
        for id in 1:200
            m = mark_first_report(noise, 5, 0.8, [0.2, 0.3, 0.5];
                                  entity_id = id, cutoff = 6, method = :two_draw)
            if m.status === :reported
                @test m.captured && m.visible && m.report_step <= 6
                n_rep += 1
            elseif m.status === :late
                @test m.captured && !m.visible && m.report_step > 6
                n_late += 1
            else
                @test m.status === :never && !m.captured && !m.visible
                n_never += 1
            end
        end
        @test n_rep > 0 && n_late > 0 && n_never > 0

        # Boundary cases: α = 0 always :never; α = 1 always captured; tail_prob produces :tail
        for meth in (:two_draw, :one_draw, :hazard)
            m0 = mark_first_report(noise, 1, 0.0, h; entity_id = 7, method = meth)
            @test !m0.captured && m0.status === :never
            m1 = mark_first_report(noise, 1, 1.0, [0.0, 1.0]; entity_id = 7, method = meth)
            @test m1.captured && m1.delay == 1 && m1.report_step == 2
        end
        @test any(mark_first_report(noise, 1, 1.0, [0.2, 0.3]; tail_prob = 0.5,
                                    entity_id = id, method = :hazard).status === :tail for id in 1:50)

        # Direct time-varying reporting hazard matches product survival Π(1 - r_j)
        r_haz = [0.2, 0.5, 0.25]
        p_h_true = [0.2, 0.8 * 0.5, 0.8 * 0.5 * 0.25, 0.8 * 0.5 * 0.75]
        cnt_h = zeros(Int, 4)
        for rep in 1:M
            m = mark_first_report_hazard(SellkeNoise(52012, rep), 2, r_haz; entity_id = 1)
            cnt_h[m.captured ? (m.delay + 1) : 4] += 1
        end
        for k in 1:4
            se = sqrt(p_h_true[k] * (1.0 - p_h_true[k]) / M)
            @test abs(cnt_h[k] / M - p_h_true[k]) <= 4.0 * se + 1e-3
        end
        # Absorbing r = 1.0 guarantees capture at that lag
        m_abs = mark_first_report_hazard(noise, 4, [0.0, 1.0, 0.5]; entity_id = 99)
        @test m_abs.captured && m_abs.delay == 1 && m_abs.report_step == 5
    end

    @testset "Cohort multinomial allocation: exact conservation, covariance & P2 reference check" begin
        # Exact Section 9.2 / 5.4 fixture: 2 entrants with probabilities (1/4, 1/2, 1/4)
        # α = 3/4, delay_pmf = [1/3, 2/3] -> cell probs (1/4, 1/2, never=1/4)
        α = 0.75
        h = [1 / 3, 2 / 3]
        M = 25_000
        Z = zeros(Float64, 3, M)  # rows: lag 0, lag 1, never
        all_conserved = true
        for rep in 1:M
            a = allocate_first_reports(SellkeNoise(52020, rep), 1, 2, α, h)
            all_conserved &= (sum(a.lag_counts) + a.tail_count + a.never_count == 2)
            all_conserved &= (sum(a.lag_counts) <= 2) # two entrants can NEVER generate 3 reports
            Z[1, rep] = a.lag_counts[1]
            Z[2, rep] = a.lag_counts[2]
            Z[3, rep] = a.never_count
        end
        @test all_conserved

        # Conditional means = 2 * [1/4, 1/2, 1/4] = [0.5, 1.0, 0.5]
        μ_hat = vec(sum(Z; dims = 2)) ./ M
        @test μ_hat ≈ [0.5, 1.0, 0.5] atol = 0.02

        # Exact conditional covariance: 2 * (diag(p) - p p')
        # Off-diagonal Cov(Z_0, Z_1) = -2 * (1/4) * (1/2) = -1/4 = -0.25
        p_vec = [0.25, 0.50, 0.25]
        Σ_exact = 2.0 * (Diagonal(p_vec) - p_vec * p_vec')
        Zc = Z .- μ_hat
        Σ_hat = (Zc * Zc') ./ (M - 1)
        @test Σ_hat[1, 2] ≈ -0.25 atol = 0.02
        @test maximum(abs, Σ_hat .- Σ_exact) < 0.025

        # Explicit tail_prob + cutoff + calendar aggregation
        noise = SellkeNoise(52021, 1)
        a1 = allocate_first_reports(noise, 1, 100, 0.8, [0.2, 0.5]; tail_prob = 0.3, cutoff = 2)
        @test sum(a1.lag_counts) + a1.tail_count + a1.never_count == 100
        @test a1.visible_counts == a1.lag_counts  # lags 0,1 from step 1 land on steps 1,2 <= 2
        @test a1.late_count == 0
        @test a1.tail_count > 0

        a2 = allocate_first_reports(noise, 2, 100, 0.8, [0.2, 0.5]; tail_prob = 0.3, cutoff = 2)
        @test a2.visible_counts[1] == a2.lag_counts[1]  # step 2 <= 2
        @test a2.visible_counts[2] == 0                 # step 3 > 2 is late
        @test a2.late_count == a2.lag_counts[2]

        tot_vis = aggregate_report_totals([a1, a2], 1:3; visible_only = true)
        @test tot_vis == [a1.lag_counts[1], a1.lag_counts[2] + a2.lag_counts[1], 0]
        tot_all = aggregate_report_totals([a1, a2], 1:3; visible_only = false)
        @test tot_all == [a1.lag_counts[1], a1.lag_counts[2] + a2.lag_counts[1], a2.lag_counts[2]]

        # Row-order invariance: permuting cohort order gives identical results
        cohorts = [(1, 12), (2, 25), (3, 7), (4, 18)]
        fwd = Dict(c => allocate_first_reports(noise, c, n, 0.6, [0.25, 0.5, 0.25]) for (c, n) in cohorts)
        rev = Dict(c => allocate_first_reports(noise, c, n, 0.6, [0.25, 0.5, 0.25]) for (c, n) in reverse(cohorts))
        for (c, _) in cohorts
            @test fwd[c].lag_counts == rev[c].lag_counts
            @test fwd[c].never_count == rev[c].never_count
        end

        # Input validation
        @test_throws DomainError mark_first_report(noise, 1, 1.2, [1.0]; entity_id = 1)
        @test_throws DomainError mark_first_report(noise, 1, 0.5, [0.5, 0.2]; entity_id = 1)
        @test_throws ArgumentError mark_first_report(noise, 1, 0.5, [1.0]; entity_id = 1, method = :bogus)
        @test_throws DomainError allocate_first_reports(noise, 1, -1, 0.5, [1.0])
    end

    @testset "Codex ADR-011 audit regressions (E01, E12, E13, E17)" begin
        # E01: Non-1-based AbstractVector inputs (e.g., Base.Slice(0:1)) work safely
        h_slice = Base.Slice(0:1)  # values [0, 1], axes (0:1,)
        m_sl = mark_first_report(SellkeNoise(1, 1), 0, 1.0, h_slice; entity_id = 1)
        @test m_sl.captured && m_sl.delay == 1 && m_sl.report_step == 1
        m_hz = mark_first_report_hazard(SellkeNoise(1, 1), 0, h_slice; entity_id = 1)
        @test m_hz.captured && m_hz.delay == 1 && m_hz.report_step == 1
        a_sl = allocate_first_reports(SellkeNoise(1, 1), 0, 10, 1.0, h_slice)
        @test a_sl.lag_counts == [0, 10] && a_sl.never_count == 0

        # E12: DeterministicSellkeNoise cohort draws match exact multinomial marginals & covariance
        dn = DeterministicSellkeNoise()
        z_det = [allocate_first_reports(dn, k, 1, 0.75, [1 / 3, 2 / 3]) for k in 1:20_000]
        @test abs(sum(a -> a.lag_counts[1], z_det) / 20_000 - 0.25) < 0.01
        @test abs(sum(a -> a.lag_counts[2], z_det) / 20_000 - 0.50) < 0.01
        @test abs(sum(a -> a.never_count, z_det) / 20_000 - 0.25) < 0.01

        z10 = [allocate_first_reports(dn, k, 10, 0.8, [0.2, 0.5, 0.3]) for k in 1:10_000]
        x0 = Float64[a.lag_counts[1] for a in z10]
        x1 = Float64[a.lag_counts[2] for a in z10]
        μ0 = sum(x0) / length(x0); μ1 = sum(x1) / length(x1)
        cov01 = sum((x0 .- μ0) .* (x1 .- μ1)) / (length(x0) - 1)
        # Target Cov(Z0, Z1) = -10 * 0.16 * 0.40 = -0.64
        @test abs(cov01 - (-0.64)) < 0.05

        # E13: Accepted PMF rounding residual within 1e-9 NEVER produces :never when α == 1.0
        h_res = [0.3, 0.6999999995]
        a_res = allocate_first_reports(SellkeNoise(1, 529723), 1, 10_000, 1.0, h_res)
        @test a_res.never_count == 0
        @test sum(a_res.lag_counts) == 10_000
        @test all(mark_first_report(SellkeNoise(1, r), 0, 1.0, h_res;
                                    entity_id = 1, method = :hazard).captured for r in 1:500)

        # E17: Large valid UInt32 stream_id = 2^31 works on DeterministicSellkeNoise & QMCSellkeNoise
        for tape in (DeterministicSellkeNoise(), QMCSellkeNoise(7))
            a_big = allocate_first_reports(tape, -1, 12, 0.75, [0.2, 0.3];
                                           tail_prob = 0.5, stream_id = 2^31)
            @test sum(a_big.lag_counts) + a_big.tail_count + a_big.never_count == 12
        end

        # F08: DeterministicSellkeNoise preserves negative cohort indices and packed entity classes
        f_det(k) = draw_uniform(dn, LANE_OBS_DELAY, reinterpret(UInt64, Int64(k)),
                                (UInt64(1) << 32) | UInt64(1), 1)
        @test length(unique(f_det.(-1000:-1))) == 1000
        @test length(unique(f_det.(1:1000))) == 1000
        @test f_det(-1) != f_det(0)

        n_cap_neg = sum(allocate_first_reports(dn, k, 1, 0.01, [1.0]).lag_counts[1] for k in -20_000:-1)
        @test 170 <= n_cap_neg <= 230  # exact target 200

        z_neg10 = [allocate_first_reports(dn, k, 10, 0.8, [0.2, 0.5, 0.3]) for k in -10_000:-1]
        xn0 = Float64[a.lag_counts[1] for a in z_neg10]
        xn1 = Float64[a.lag_counts[2] for a in z_neg10]
        μn0 = sum(xn0) / length(xn0); μn1 = sum(xn1) / length(xn1)
        cov_neg = sum((xn0 .- μn0) .* (xn1 .- μn1)) / (length(xn0) - 1)
        @test abs(cov_neg - (-0.64)) < 0.05

        cls_draws = [draw_uniform(dn, LANE_OBS_DELAY, pack_entity_id(c, 1), 1, 1)
                     for c in (0, 1, 2, 20000)]
        @test length(unique(cls_draws)) == 4
    end
end
