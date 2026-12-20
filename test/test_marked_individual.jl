using Test
using Sellke
using Sellke.Experimental
using Distributions
using SciMLBase
using Statistics

const SE = Sellke.Experimental

@testset "MarkedPopulationProblem & Integrated Clocks (ADR-009 / SK-01 & SK-02)" begin

    @testset "SK-01: UInt64 lane masks, marked lanes, draw_normal & LineageKey" begin
        # Backwards-compatible UInt32 mask & new lanes 16..23
        nA = SellkeNoise(101, 1)
        nB = SellkeNoise(202, 1)
        sn_legacy = SplitSellkeNoise(UInt64(101), UInt64(1), UInt64(202), UInt64(1), UInt32(1 << Int(LANE_DWELL)))
        @test sn_legacy.lane_mask == (UInt64(1) << Int(LANE_DWELL))
        @test draw_uniform(sn_legacy, LANE_DWELL, 1, 0, 1) == draw_uniform(nB, LANE_DWELL, 1, 0, 1)
        @test draw_uniform(sn_legacy, LANE_Q_ORD, 1, 0, 1) == draw_uniform(nA, LANE_Q_ORD, 1, 0, 1)

        sn_mark = mix_noise(nA, nB; lanes = :mark_mutation)
        @test draw_normal(sn_mark, LANE_MARK_MUTATION, 7, 3, 1) == draw_normal(nB, LANE_MARK_MUTATION, 7, 3, 1)
        @test draw_exp(sn_mark, LANE_MARK_BIRTH, 7, 3, 1) == draw_exp(nA, LANE_MARK_BIRTH, 7, 3, 1)
        sn_all_marked = mix_noise(nA, nB; lanes = :marked)
        for lane in (LANE_MARK_BIRTH, LANE_MARK_DEATH_INTRINSIC, LANE_MARK_DEATH_CROWDING,
                     LANE_MARK_MUTATION, LANE_MARK_SEGREGATION, LANE_MARK_MATE,
                     LANE_MARK_ENV, LANE_MARK_OBS)
            @test draw_uniform(sn_all_marked, lane, 1, 2, 3) == draw_uniform(nB, lane, 1, 2, 3)
        end
        @test draw_uniform(sn_all_marked, LANE_DWELL, 1, 2, 3) == draw_uniform(nA, LANE_DWELL, 1, 2, 3)

        # draw_normal produces both positive and negative signed values without throwing
        zs = [draw_normal(nA, LANE_MARK_MUTATION, founder_lineage_key(1), k) for k in 1:200]
        @test any(<(0.0), zs) && any(>(0.0), zs)
        @test abs(mean(zs)) < 0.3

        # LineageKey determinism, founder ordering, disjointness & deep-pedigree collision freedom
        f1 = founder_lineage_key(1)
        f2 = founder_lineage_key(2)
        @test f1 < f2
        @test f1.hi == UInt64(0) && f1.lo == UInt64(1)
        c11 = child_lineage_key(f1, 1)
        c12 = child_lineage_key(f1, 2)
        c21 = child_lineage_key(f2, 1)
        @test c11.hi != UInt64(0)
        @test length(unique([f1, f2, c11, c12, c21])) == 5
        @test child_lineage_key(f1, 1) === c11
        # Deep 50-generation lineage remains O(1) and distinct at every step
        chain = LineageKey[f1]
        cur = f1
        for d in 1:50
            cur = child_lineage_key(cur, 1)
            push!(chain, cur)
        end
        @test length(unique(chain)) == 51
        @test_throws ArgumentError founder_lineage_key(0)
        @test_throws ArgumentError child_lineage_key(f1, 0)
    end

    @testset "SK-01: supports() validation contract" begin
        founders = [founder_individual(i, 0.0) for i in 1:5]
        opt = ramp_hold_optimum(; initial = 0.0, speed = 0.1, stop = 10.0)
        haz = QuadraticRampHazard(; b = 0.5, r = 0.2, w = 3.0, optimum = opt)
        p_sep = MarkedPopulationProblem(
            initial_individuals = founders,
            tspan = (0.0, 10.0),
            birth_rate = (p, s, t) -> 0.5,
            offspring_mark = (p, m, s, t, d) -> p.mark + 0.1 * draw_mutation_normal(d),
            intrinsic_hazard = haz,
            crowding_rate = LinearCrowdingRate(100.0),
            noise = SellkeNoise(1, 1),
            clock_structure = SeparableClock(),
        )
        @test supports(p_sep, MarkedHeapSolver()).supported
        @test supports(p_sep, MarkedScanSolver()).supported
        @test !supports(p_sep, MarkedHeapSolver(), :bogus_equiv).supported

        # GeneralClock rejected by MarkedHeapSolver, accepted by MarkedScanSolver
        p_gen = MarkedPopulationProblem(
            initial_individuals = founders,
            tspan = (0.0, 10.0),
            birth_rate = (p, s, t) -> 0.5 / (1.0 + s.n_alive / 50.0),
            offspring_mark = (p, m, s, t, d) -> p.mark,
            clock_structure = GeneralClock(),
        )
        @test !supports(p_gen, MarkedHeapSolver()).supported
        @test supports(p_gen, MarkedScanSolver()).supported
        @test_throws ArgumentError solve(p_gen, MarkedHeapSolver())

        # Uncertified noise tapes rejected
        p_det = MarkedPopulationProblem(
            initial_individuals = founders,
            tspan = (0.0, 10.0),
            birth_rate = (p, s, t) -> 0.5,
            offspring_mark = (p, m, s, t, d) -> p.mark,
            noise = DeterministicSellkeNoise(),
        )
        @test !supports(p_det, MarkedHeapSolver()).supported
        @test !supports(p_det, MarkedScanSolver()).supported
        @test_throws ArgumentError solve(p_det, MarkedScanSolver())

        # Invalid b < max(r, 0) rejected
        @test_throws ArgumentError QuadraticRampHazard(; b = 0.3, r = 0.4, w = 3.0, optimum = opt)
    end

    @testset "Section 11.3 #1: Exact ramp intrinsic hazard integral & cubic inversion" begin
        opt = ramp_hold_optimum(; initial = 0.5, speed = 0.12, stop = 20.0)
        haz = QuadraticRampHazard(; b = 0.7, r = 0.4, w = 3.0, optimum = opt)
        z = 1.2

        # Exact independent targets from Section 11.3 #1
        H1 = hazard_integral(haz, z, 0.0, 12.0, nothing)
        H2 = hazard_integral(haz, z, 14.0, 24.0, nothing)
        H3 = hazard_integral(haz, z, 22.0, 40.0, nothing)
        @test isapprox(H1, 3.9464; atol = 1e-12, rtol = 1e-12)
        @test isapprox(H2, 6.765466666666667; atol = 1e-12, rtol = 1e-12)
        @test isapprox(H3, 14.07; atol = 1e-12, rtol = 1e-12)

        # Cross-check against independent composite Simpson numerical quadrature
        function simpson_int(f, a, b, n = 4000)
            h = (b - a) / n
            s = f(a) + f(b)
            for i in 1:(n - 1)
                s += (isodd(i) ? 4.0 : 2.0) * f(a + i * h)
            end
            return s * h / 3.0
        end
        rate_fn(t) = (0.7 - 0.4) + (z - opt(t))^2 / (2.0 * 3.0)
        @test isapprox(H1, simpson_int(rate_fn, 0.0, 12.0); atol = 1e-10)
        @test isapprox(H2, simpson_int(rate_fn, 14.0, 20.0) + simpson_int(rate_fn, 20.0, 24.0); atol = 1e-10)
        @test isapprox(H3, simpson_int(rate_fn, 22.0, 40.0); atol = 1e-10)

        # Round-trip inversion across single segment, knot-spanning segment, and constant tail
        for (a, b_t, target) in ((0.0, 12.0, 1.5), (0.0, 12.0, 3.5),
                                 (14.0, 24.0, 2.0), (14.0, 24.0, 5.0),
                                 (22.0, 40.0, 7.25))
            hit, t_star = invert_hazard(haz, z, a, b_t, target, nothing)
            @test hit
            @test a <= t_star <= b_t
            @test isapprox(hazard_integral(haz, z, a, t_star, nothing), target; atol = 1e-12, rtol = 1e-12)
        end
        # Unreached target returns (false, H_total)
        hit_no, H_rem = invert_hazard(haz, z, 0.0, 12.0, 10.0, nothing)
        @test !hit_no && isapprox(H_rem, 3.9464; atol = 1e-12)

        # Rate-zero case (b == r == 0, constant θ == z) does not cross
        haz_zero = QuadraticRampHazard(; b = 0.0, r = 0.0, w = 3.0,
                                       optimum = ramp_hold_optimum(; initial = 1.2, speed = 0.0, stop = 10.0))
        hit_z, val_z = invert_hazard(haz_zero, 1.2, 0.0, 10.0, 0.5, nothing)
        @test !hit_z && val_z == 0.0

        # Generic user-supplied monotone callable inversion via Roots.Brent
        custom_h(mark, t0, t1, env) = 0.5 * (t1^2 - t0^2) + 0.1 * (t1 - t0)
        hit_c, t_c = invert_hazard(custom_h, 0.0, 1.0, 5.0, 4.0, nothing)
        @test hit_c && isapprox(custom_h(0.0, 1.0, t_c, nothing), 4.0; atol = 1e-11)
    end

    @testset "Section 11.3 #2: Shared crowding clock C(t) and newborn non-inheritance" begin
        # Exact analytical fixture: K = 100, N = 40 on [0, 2], N = 10 thereafter => C(2) = 0.8
        # Choose noise tape, read exact crowding threshold E_f for founder 1 and E_c for introduced child at t = 2
        noise = SellkeNoise(77, 1)
        founders = [founder_individual(i, 0.0) for i in 1:40]
        # At t = 2.0, cull founders 10..40 (leaving 9) and introduce 1 newborn (total N = 10)
        # Keep founder 1 alive at t = 2.0 (if it survived), or force zero birth & zero intrinsic death
        # and verify exact analytical crossing times from known Philox thresholds!
        cull_intro = MarkedAction(2.0, ctx -> begin
            cull!(ctx, rec -> rec.lineage.lo >= 10)
            introduce!(ctx, 1.0; founder_id = 100)
        end; id = :cull_and_intro, invalidates = :none, can_introduce = true)

        # First verify using a single founder + dummy 39 immortal companions? Wait: all 40 experience crowding.
        # To test the exact deterministic N=40 on [0,2] then N=10 thereafter scenario cleanly,
        # use a time-dependent crowding_rate(state, t) = (t < 2.0 ? 40.0 : 10.0) / 100.0 with 1 founder + 1 intro at t=2!
        # Wait: even cleaner — use a piecewise crowding rate controlled by environment + action at t = 2.0!
        f1_only = [founder_individual(1, 0.0)]
        k1 = founder_lineage_key(1)
        k_new = founder_lineage_key(100)
        E_f1 = draw_exp(noise, LANE_MARK_DEATH_CROWDING, k1, 1)
        E_new = draw_exp(noise, LANE_MARK_DEATH_CROWDING, k_new, 1)
        # Expected exact crossing times for c = 0.4 on [0, 2] (C(2) = 0.8) and c = 0.1 on [2, ∞):
        t_exp_f1 = E_f1 <= 0.8 ? (E_f1 / 0.4) : (2.0 + (E_f1 - 0.8) / 0.1)
        t_exp_new = 2.0 + E_new / 0.1 # Newborn MUST NOT inherit C(2) = 0.8!

        act_step = MarkedAction(2.0, ctx -> begin
            set_environment!(ctx, (c = 0.1,))
            introduce!(ctx, 1.0; founder_id = 100)
        end; id = :step_c, invalidates = :crowding, can_introduce = true)

        prob_c = MarkedPopulationProblem(
            initial_individuals = f1_only,
            tspan = (0.0, max(t_exp_f1, t_exp_new) + 5.0),
            birth_rate = (p, s, t) -> 0.0,
            offspring_mark = (p, m, s, t, d) -> p.mark,
            intrinsic_hazard = ConstantHazard(0.0),
            crowding_rate = (s, t) -> s.environment.c,
            actions = [act_step],
            environment = (c = 0.4,),
            noise = noise,
            clock_structure = SeparableClock(),
        )
        sol_scan = solve(prob_c, MarkedScanSolver(); save_events = true)
        sol_heap = solve(prob_c, MarkedHeapSolver(); save_events = true)

        deaths_scan = Dict(e.subject_id => e.time for e in sol_scan.events if e.kind === :death_crowding)
        deaths_heap = Dict(e.subject_id => e.time for e in sol_heap.events if e.kind === :death_crowding)
        @test isapprox(deaths_scan[k1], t_exp_f1; atol = 1e-12)
        @test isapprox(deaths_scan[k_new], t_exp_new; atol = 1e-12)
        @test isapprox(deaths_heap[k1], t_exp_f1; atol = 1e-12)
        @test isapprox(deaths_heap[k_new], t_exp_new; atol = 1e-12)
    end

    @testset "Section 11.3 #3 & #4: Exact linear birth–death, pure death & pure birth laws" begin
        # Critical linear birth-death: b = d = λ => P(N_1 = 0) = λ / (1 + λ)
        n_reps = 2000
        for (λ, n0, p_exact) in ((0.25, 1, 0.2), (1.0, 1, 0.5), (1.0, 3, 0.125))
            ext_count = 0
            for rep in 1:n_reps
                prob = MarkedPopulationProblem(
                    initial_individuals = [founder_individual(i, 0.0) for i in 1:n0],
                    tspan = (0.0, 1.0),
                    birth_rate = (p, s, t) -> λ,
                    offspring_mark = (p, m, s, t, d) -> p.mark,
                    intrinsic_hazard = ConstantHazard(λ),
                    crowding_rate = ZeroCrowdingRate(),
                    noise = SellkeNoise(500 + Int(round(100 * λ)) + n0, rep),
                    clock_structure = SeparableClock(),
                )
                sol = solve(prob, MarkedHeapSolver())
                sol.n[end] == 0 && (ext_count += 1)
            end
            p_hat = ext_count / n_reps
            se = sqrt(p_exact * (1.0 - p_exact) / n_reps)
            @test abs(p_hat - p_exact) <= 4.0 * se
        end

        # Pure death: binomial survival exp(-d * t)
        n_d = 1500
        d_rate = 0.5
        n0_d = 20
        tot_surv = 0
        for rep in 1:n_d
            prob = MarkedPopulationProblem(
                initial_individuals = [founder_individual(i, 0.0) for i in 1:n0_d],
                tspan = (0.0, 1.0),
                birth_rate = ConstantBirthRate(0.0),
                offspring_mark = (p, m, s, t, d) -> p.mark,
                intrinsic_hazard = ConstantHazard(d_rate),
                noise = SellkeNoise(901, rep),
            )
            tot_surv += solve(prob, MarkedHeapSolver()).n[end]
        end
        p_surv_hat = tot_surv / (n_d * n0_d)
        p_surv_exact = exp(-d_rate)
        @test abs(p_surv_hat - p_surv_exact) <= 4.0 * sqrt(p_surv_exact * (1.0 - p_surv_exact) / (n_d * n0_d))

        # Pure birth: E[N_t] = N0 * exp(b * t), Var(N_t) = N0 * exp(b*t) * (exp(b*t) - 1)
        n_b = 1500
        b_rate = 0.4
        n0_b = 10
        ns_b = Vector{Float64}(undef, n_b)
        for rep in 1:n_b
            prob = MarkedPopulationProblem(
                initial_individuals = [founder_individual(i, 0.0) for i in 1:n0_b],
                tspan = (0.0, 1.0),
                birth_rate = ConstantBirthRate(b_rate),
                offspring_mark = (p, m, s, t, d) -> p.mark,
                intrinsic_hazard = ConstantHazard(0.0),
                noise = SellkeNoise(902, rep),
            )
            ns_b[rep] = solve(prob, MarkedHeapSolver()).n[end]
        end
        m_exact = n0_b * exp(b_rate)
        v_exact = n0_b * exp(b_rate) * (exp(b_rate) - 1.0)
        @test abs(mean(ns_b) - m_exact) <= 4.0 * sqrt(v_exact / n_b)
    end

    @testset "Section 11.3 #5: Exact local generator A X_g and predictable covariance Γ(X_g, X_k)" begin
        b = 0.7; r = 0.4; w = 3.0; K = 100.0; VM = 0.05; θ0 = 0.5
        s_mut = sqrt(VM / b)
        z0 = vcat(fill(-0.5, 32), fill(2.0, 8))
        N0 = length(z0)
        founders = [founder_individual(i, z0[i]) for i in 1:N0]
        opt = ramp_hold_optimum(; initial = θ0, speed = 0.0, stop = 1.0)
        haz = QuadraticRampHazard(; b = b, r = r, w = w, optimum = opt)

        # Analytical generator A X_g and covariance rate Γ(X_g, X_k) for g, k in {1, z, z^2} (Section 5.2 & 11.3 #5)
        A_exact = zeros(3)
        Γ_exact = zeros(3, 3)
        s2 = s_mut^2
        for z in z0
            di = (b - r) + (z - θ0)^2 / (2.0 * w) + N0 / K
            Eg = (1.0, z, z^2 + s2)
            gz = (1.0, z, z^2)
            # Raw 3rd & 4th moments of Z' ~ N(z, s^2)
            Ez3 = z^3 + 3.0 * z * s2
            Ez4 = z^4 + 6.0 * z^2 * s2 + 3.0 * s2^2
            Egk = (
                (1.0, z, z^2 + s2),
                (z, z^2 + s2, Ez3),
                (z^2 + s2, Ez3, Ez4),
            )
            for a in 1:3
                A_exact[a] += b * Eg[a] - di * gz[a]
                for c in 1:3
                    Γ_exact[a, c] += b * Egk[a][c] + di * gz[a] * gz[c]
                end
            end
        end

        Δt = 0.002
        M_reps = 4000
        dX = Matrix{Float64}(undef, 3, M_reps)
        X0 = Float64[N0, sum(z0), sum(abs2, z0)]
        for rep in 1:M_reps
            prob = MarkedPopulationProblem(
                initial_individuals = founders,
                tspan = (0.0, Δt),
                birth_rate = (p, s, t) -> b,
                offspring_mark = (p, m, s, t, d) -> p.mark + s_mut * draw_mutation_normal(d),
                intrinsic_hazard = haz,
                crowding_rate = LinearCrowdingRate(K),
                noise = SellkeNoise(1135, rep),
                clock_structure = SeparableClock(),
            )
            sol = solve(prob, MarkedHeapSolver())
            zs_end = Float64[rec.mark for rec in sol.individuals]
            dX[1, rep] = length(zs_end) - X0[1]
            dX[2, rep] = sum(zs_end) - X0[2]
            dX[3, rep] = sum(abs2, zs_end) - X0[3]
        end
        A_hat = vec(mean(dX; dims = 2)) ./ Δt
        Γ_hat = cov(dX; dims = 2, corrected = true) ./ Δt
        for a in 1:3
            se_A = sqrt(Γ_exact[a, a] / (Δt * M_reps))
            @test abs(A_hat[a] - A_exact[a]) <= 4.5 * se_A + 0.05 * abs(A_exact[a])
        end
        for a in 1:3, c in 1:3
            @test isapprox(Γ_hat[a, c], Γ_exact[a, c]; rtol = 0.15, atol = 1.5)
        end
    end

    @testset "Section 8.5: Scan vs Heap event-by-event identity, reordering & saveat invariance" begin
        opt = ramp_hold_optimum(; initial = 0.5, speed = 0.12, stop = 10.0)
        haz = QuadraticRampHazard(; b = 0.7, r = 0.4, w = 3.0, optimum = nothing)
        env0 = (b = 0.7, r = 0.4, w = 3.0, optimum = opt)
        env1 = (b = 0.9, r = 0.5, w = 2.5, optimum = ramp_hold_optimum(; initial = 1.5, speed = 0.05, stop = 15.0, t0 = 5.0))
        act_shift = MarkedAction(5.0, ctx -> begin
            set_environment!(ctx, env1)
            cull!(ctx, rec -> rec.mark < -0.8)
            introduce!(ctx, 1.5)
        end; id = :policy_shift, invalidates = :all, can_introduce = true)

        founders = [founder_individual(i, i <= 12 ? -0.5 : 1.8) for i in 1:18]
        census_fn(st) = (n = st.n_alive, m = st.n_alive == 0 ? NaN : mean(r.mark for r in st.individuals))

        prob = MarkedPopulationProblem(
            initial_individuals = founders,
            tspan = (0.0, 12.0),
            birth_rate = (p, s, t) -> s.environment.b,
            offspring_mark = (p, m, s, t, d) -> p.mark + sqrt(0.01 / s.environment.b) * draw_mutation_normal(d),
            intrinsic_hazard = haz,
            crowding_rate = LinearCrowdingRate(80.0),
            actions = [act_shift],
            environment = env0,
            census_fn = census_fn,
            noise = SellkeNoise(2026, 7),
            clock_structure = SeparableClock(),
        )

        sol_scan = solve(prob, MarkedScanSolver(); saveat = 0.0:2.0:12.0, save_events = true, save_pedigree = true, track_lineage_paths = true)
        sol_heap = solve(prob, MarkedHeapSolver(); saveat = 0.0:2.0:12.0, save_events = true, save_pedigree = true, track_lineage_paths = true)

        @test sol_scan.retcode == SciMLBase.ReturnCode.Success
        @test sol_heap.retcode == SciMLBase.ReturnCode.Success
        @test sol_scan.n_events == sol_heap.n_events
        @test length(sol_scan.events) == length(sol_heap.events)
        @test sol_scan.n == sol_heap.n
        @test length(sol_scan.individuals) == length(sol_heap.individuals)
        for (es, eh) in zip(sol_scan.events, sol_heap.events)
            @test es.kind == eh.kind
            @test es.subject_id == eh.subject_id
            @test es.parent1_id == eh.parent1_id
            @test es.parent2_id == eh.parent2_id
            @test es.local_ordinal == eh.local_ordinal
            @test isapprox(es.time, eh.time; atol = 1e-11, rtol = 1e-11)
        end
        for (rs, rh) in zip(sol_scan.individuals, sol_heap.individuals)
            @test rs.lineage == rh.lineage
            @test isapprox(rs.mark, rh.mark; atol = 1e-12)
            @test rs.lineage_path == rh.lineage_path
        end

        # Reordering invariance: reversed founder input produces identical events & final marks
        prob_rev = MarkedPopulationProblem(
            initial_individuals = reverse(founders),
            tspan = (0.0, 12.0),
            birth_rate = (p, s, t) -> s.environment.b,
            offspring_mark = (p, m, s, t, d) -> p.mark + sqrt(0.01 / s.environment.b) * draw_mutation_normal(d),
            intrinsic_hazard = haz,
            crowding_rate = LinearCrowdingRate(80.0),
            actions = [act_shift],
            environment = env0,
            census_fn = census_fn,
            noise = SellkeNoise(2026, 7),
            clock_structure = SeparableClock(),
        )
        sol_rev = solve(prob_rev, MarkedHeapSolver(); saveat = 0.0:2.0:12.0, save_events = true)
        @test sol_rev.n == sol_heap.n
        @test [e.subject_id for e in sol_rev.events] == [e.subject_id for e in sol_heap.events]
        @test [r.mark for r in sol_rev.individuals] == [r.mark for r in sol_heap.individuals]

        # saveat & save_events/save_pedigree toggle invariance
        sol_sparse = solve(prob, MarkedHeapSolver(); saveat = nothing, save_events = false, save_pedigree = false)
        @test sol_sparse.events === nothing && sol_sparse.pedigree === nothing
        @test sol_sparse.n_events == sol_heap.n_events
        @test [r.lineage for r in sol_sparse.individuals] == [r.lineage for r in sol_heap.individuals]
        @test [r.mark for r in sol_sparse.individuals] == [r.mark for r in sol_heap.individuals]

        # Identical regime replay yields zero paired discordance
        sol_rep = solve(prob, MarkedHeapSolver(); saveat = 0.0:2.0:12.0)
        @test sol_rep.n == sol_heap.n
    end

    @testset "Section 8.5: Shared-lineage mark coupling under unrelated births & thinning" begin
        founders_A = [founder_individual(i, 0.0) for i in 1:10]
        founders_B = vcat(founders_A, [founder_individual(99, 0.5)]) # Unrelated extra founder
        opt = ramp_hold_optimum(; initial = 0.0, speed = 0.0, stop = 10.0)
        haz = QuadraticRampHazard(; b = 0.8, r = 0.3, w = 5.0, optimum = opt)

        mk_fn(p, m, s, t, d) = p.mark + 0.2 * draw_mutation_normal(d)
        prob_A = MarkedPopulationProblem(
            initial_individuals = founders_A, tspan = (0.0, 5.0),
            birth_rate = ConstantBirthRate(0.8), offspring_mark = mk_fn,
            intrinsic_hazard = haz, crowding_rate = LinearCrowdingRate(50.0),
            noise = SellkeNoise(31415, 1),
        )
        prob_B = MarkedPopulationProblem(
            initial_individuals = founders_B, tspan = (0.0, 5.0),
            birth_rate = ConstantBirthRate(0.8), offspring_mark = mk_fn,
            intrinsic_hazard = haz, crowding_rate = LinearCrowdingRate(50.0),
            noise = SellkeNoise(31415, 1),
        )
        sol_A = solve(prob_A, MarkedHeapSolver(); save_events = true)
        sol_B = solve(prob_B, MarkedHeapSolver(); save_events = true)

        marks_A = Dict(e.subject_id => e.mark for e in sol_A.events if e.kind === :birth)
        marks_B = Dict(e.subject_id => e.mark for e in sol_B.events if e.kind === :birth)
        shared_ids = intersect(keys(marks_A), keys(marks_B))
        @test !isempty(shared_ids)
        for id in shared_ids
            @test marks_A[id] == marks_B[id]
        end

        # Birth thinning: rejecting even-numbered opportunities keeps odd-numbered child marks identical
        mk_thin(p, m, s, t, d) = iseven(d.opportunity) ? nothing : (p.mark + 0.2 * draw_mutation_normal(d))
        prob_T = MarkedPopulationProblem(
            initial_individuals = founders_A, tspan = (0.0, 5.0),
            birth_rate = ConstantBirthRate(0.8), offspring_mark = mk_thin,
            intrinsic_hazard = haz, crowding_rate = LinearCrowdingRate(50.0),
            noise = SellkeNoise(31415, 1), coupling_guarantee = :shared_candidates,
        )
        sol_T = solve(prob_T, MarkedHeapSolver(); save_events = true)
        marks_T = Dict(e.subject_id => e.mark for e in sol_T.events if e.kind === :birth)
        shared_AT = intersect(keys(marks_A), keys(marks_T))
        @test !isempty(shared_AT)
        for id in shared_AT
            @test marks_A[id] == marks_T[id]
        end
    end

    @testset "Section 8.2 & 8.3: Two-parent pedigree DAG, absorbing zero, reintroduction & max_events" begin
        # Two-parent sexual model with mate selection conditioned on canonical LineageKey-sorted pool
        founders = [founder_individual(i, Float64(i)) for i in 1:8]
        mate_sel(parent, eligible, state, t, draws) = begin
            idx = clamp(floor(Int, draw_mate_uniform(draws) * length(eligible)) + 1, 1, length(eligible))
            eligible[idx]
        end
        sexual_mark(p1, p2, state, t, draws) = 0.5 * (p1.mark + p2.mark) + 0.1 * draw_segregation_normal(draws)

        prob_sex = MarkedPopulationProblem(
            initial_individuals = founders, tspan = (0.0, 3.0),
            birth_rate = ConstantBirthRate(0.6),
            offspring_mark = sexual_mark,
            mate_selector = mate_sel,
            intrinsic_hazard = ConstantHazard(0.2),
            crowding_rate = LinearCrowdingRate(40.0),
            noise = SellkeNoise(808, 1),
        )
        sol_s = solve(prob_sex, MarkedScanSolver(); save_pedigree = true, save_events = true)
        sol_h = solve(prob_sex, MarkedHeapSolver(); save_pedigree = true, save_events = true)
        @test !isempty(sol_h.pedigree)
        @test all(e -> e.parent1_id !== nothing && e.parent2_id !== nothing, sol_h.pedigree)
        @test length(sol_s.pedigree) == length(sol_h.pedigree)
        @test [e.parent2_id for e in sol_s.pedigree] == [e.parent2_id for e in sol_h.pedigree]

        # Extinction followed by scheduled reintroduction preserves original first_extinction_time
        act_cull = MarkedAction(1.0, ctx -> cull!(ctx, _ -> true); id = :wipeout, invalidates = :none, can_introduce = false)
        act_reintro = MarkedAction(3.0, ctx -> introduce!(ctx, 0.0; founder_id = 50);
                                   id = :reintro, invalidates = :none, can_introduce = true)
        prob_re = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 5.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, m, s, t, d) -> p.mark,
            intrinsic_hazard = ConstantHazard(0.0),
            actions = [act_cull, act_reintro],
            noise = SellkeNoise(12, 1),
        )
        sol_re_s = solve(prob_re, MarkedScanSolver(); saveat = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], census_timing = :post_action)
        sol_re_h = solve(prob_re, MarkedHeapSolver(); saveat = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], census_timing = :post_action)
        @test sol_re_s.first_extinction_time == 1.0
        @test sol_re_h.first_extinction_time == 1.0
        @test sol_re_s.n == [1, 0, 0, 1, 1, 1]
        @test sol_re_h.n == [1, 0, 0, 1, 1, 1]

        # Action violating b >= max(r, 0) mid-run raises DomainError
        opt = ramp_hold_optimum(; initial = 0.0, speed = 0.0, stop = 5.0)
        act_bad = MarkedAction(1.0, ctx -> set_environment!(ctx, (b = 0.2, r = 0.5, w = 3.0, optimum = opt));
                               id = :bad_epoch, invalidates = :all)
        prob_bad = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 3.0),
            birth_rate = (p, s, t) -> s.environment.b,
            offspring_mark = (p, m, s, t, d) -> p.mark,
            intrinsic_hazard = QuadraticRampHazard(; b = 0.5, r = 0.2, w = 3.0, optimum = nothing),
            actions = [act_bad],
            environment = (b = 0.5, r = 0.2, w = 3.0, optimum = opt),
            noise = SellkeNoise(1, 1),
            clock_structure = SeparableClock(),
        )
        @test_throws DomainError solve(prob_bad, MarkedHeapSolver())
        @test_throws DomainError solve(prob_bad, MarkedScanSolver())

        # Event budget exhaustion returns MaxIters
        prob_many = MarkedPopulationProblem(
            initial_individuals = [founder_individual(i, 0.0) for i in 1:10],
            tspan = (0.0, 10.0),
            birth_rate = ConstantBirthRate(2.0),
            offspring_mark = (p, m, s, t, d) -> p.mark,
            intrinsic_hazard = ConstantHazard(2.0),
            noise = SellkeNoise(44, 1),
        )
        sol_lim = solve(prob_many, MarkedHeapSolver(; max_events = 5))
        @test sol_lim.retcode == SciMLBase.ReturnCode.MaxIters
        @test sol_lim.n_events == 5

        # GeneralClock state-dependent birth rate works cleanly on MarkedScanSolver
        prob_gen = MarkedPopulationProblem(
            initial_individuals = [founder_individual(i, 0.0) for i in 1:5],
            tspan = (0.0, 5.0),
            birth_rate = (p, s, t) -> 1.0 / (1.0 + s.n_alive / 20.0),
            offspring_mark = (p, m, s, t, d) -> p.mark,
            intrinsic_hazard = ConstantHazard(0.3),
            noise = SellkeNoise(77, 1),
            clock_structure = GeneralClock(),
        )
        sol_gen = solve(prob_gen, MarkedScanSolver(); save_events = true)
        @test sol_gen.retcode == SciMLBase.ReturnCode.Success
        @test sol_gen.n_events > 0
    end
end
