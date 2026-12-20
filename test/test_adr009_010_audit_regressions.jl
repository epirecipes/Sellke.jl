using Test
using Sellke
using Catalyst
using Distributions
using SciMLBase
using Sellke.Experimental

@testset "Codex GPT-6.3 Astra Audit & Verification Regressions (F01–F39 & V01–V40)" begin
    @testset "F01–F05 & V01–V07: Extended-exponent hazards, bit-bisection & targets" begin
        inv_seg = Sellke.Experimental._invert_quad_ramp_seg
        int_seg = Sellke.Experimental._quad_ramp_seg_integral
        rate_seg = Sellke.Experimental._quad_ramp_seg_rate

        # F01: extreme tiny-v, tiny-w, tiny-target roots
        hit1, u1 = inv_seg(1.0, 1.0, 1e-20, 0.0, 1.0, 1e-16)
        @test hit1 && isapprox(u1, 2e-16; rtol = 1e-12)

        hit2, u2 = inv_seg(1.0, 1.0, 1e-20, 1.0, 1.0, 1e-16)
        @test hit2 && isapprox(u2, 2e-16 / 3.0; rtol = 1e-12)

        hit3, u3 = inv_seg(1.0, 1.0, 1.0, 1.0, 1e-15, 0.1)
        @test hit3 && isapprox(int_seg(u3, 1.0, 1.0, 1.0, 1e-15), 0.1; rtol = 1e-14)

        hit4, u4 = inv_seg(1.0, 1.0, 1.0, 0.0, 1e-310, 0.1)
        @test hit4 && isapprox(u4, 2e-311; rtol = 1e-11)
        # Subnormal u4 ≈ 2e-311 has ~42-bit mantissa; verify certified leftmost IEEE crossing
        @test int_seg(prevfloat(u4), 1.0, 1.0, 0.0, 1e-310) < 0.1 <= int_seg(u4, 1.0, 1.0, 0.0, 1e-310)
        @test isapprox(int_seg(u4, 1.0, 1.0, 0.0, 1e-310), 0.1; rtol = 1e-11)

        # V01: extreme exponent cubic (v = ±1e200, w = 1e-200) converges to exact (6e-600)^(1/3)
        u_v01_exact = cbrt(6.0) * 1e-200
        for sgn in (1.0, -1.0)
            hit_v1, u_v1 = inv_seg(1.0, 0.0, sgn * 1e200, 0.0, 1e-200, 1.0)
            @test hit_v1 && isapprox(u_v1, u_v01_exact; rtol = 1e-14)
            @test isapprox(int_seg(u_v1, 0.0, sgn * 1e200, 0.0, 1e-200), 1.0; rtol = 1e-13)
        end

        # V02: constant-rate underflow & mixed (a + x^2/(2w)) overflow preserve exact representable roots
        hit_v2a, u_v2a = inv_seg(1e308, 1e-165, 0.0, 0.0, 1.0, 1e-24)
        @test hit_v2a && isapprox(u_v2a, 2e306; rtol = 1e-14)

        hit_v2b, u_v2b = inv_seg(1.0, 1.5e154, 0.0, 1e308, 1.0, 1.0)
        @test hit_v2b && isapprox(u_v2b, (1.0 / 2.125) * 1e-308; rtol = 1e-14)
        @test isapprox(int_seg(u_v2b, 1.5e154, 0.0, 1e308, 1.0), 1.0; rtol = 1e-14)

        # V03: products & differences (v*u, b-r) scale before overflowing
        @test isapprox(int_seg(2.0, 0.0, 1e308, 0.0, 1.7e308), (4.0 / (3.0 * 1.7)) * 1e308; rtol = 1e-14)
        @test isapprox(rate_seg(2.0, 1e308, 1e308, 0.0, 1.7e308), (1.0 / 3.4) * 1e308; rtol = 1e-14)
        h_br = QuadraticRampHazard(; b = 1e308, r = -1e308, w = 1.0, optimum = ramp_hold_optimum())
        @test isapprox(hazard_integral(h_br, 0.0, 0.0, 1e-300, nothing), 2e8; rtol = 1e-14)

        # V04: extreme knot arrays & ramp_hold_optimum(stop = NaN)
        @test_throws ArgumentError ramp_hold_optimum(; stop = NaN)
        opt_tiny = PiecewiseLinearOptimum([0.0, 1e-310], [0.0, 1.0])
        h_tiny = QuadraticRampHazard(; b = 0.0, r = 0.0, w = 1.0, optimum = opt_tiny)
        @test isapprox(hazard_integral(h_tiny, 0.0, 0.0, 1e-310, nothing), 1e-310 / 6.0; rtol = 1e-12)
        hit_tiny, _ = invert_hazard(h_tiny, 0.0, 0.0, 1e-310, 1e-310, nothing)
        @test !hit_tiny

        opt_wide = PiecewiseLinearOptimum([0.0, 1e160], [0.0, 1e-165])
        h_wide = QuadraticRampHazard(; b = 0.0, r = 0.0, w = 1.0, optimum = opt_wide)
        @test isapprox(hazard_integral(h_wide, 0.0, 0.0, 1e160, nothing), 1e-170 / 6.0; rtol = 1e-12)

        # F02: overflow/underflow-safe integral & inversion
        hit5, u5 = inv_seg(1.0, 1e154, 0.0, 0.0, 1e308, 0.1)
        @test hit5 && isapprox(u5, 0.2; rtol = 1e-14)
        hit6, u6 = inv_seg(1.0, 1.0, 1.0, 1.0, 1e308, 0.1)
        @test hit6 && isfinite(u6) && isapprox(u6, 0.1; rtol = 1e-14)
        @test int_seg(1.0, 0.0, 0.0, 1.0, 1e-310) == 1.0

        # F03 & V05: 8 unit segments of 0.1 sum to exact 0.8 (redundant knot invariance & compensated sum)
        opt_8 = PiecewiseLinearOptimum(collect(0.0:8.0), zeros(9))
        h8 = QuadraticRampHazard(; b = 0.1, r = 0.0, w = 1.0, optimum = opt_8)
        @test hazard_integral(h8, 0.0, 0.0, 8.0, nothing) == 0.8
        hit_8, t_8 = invert_hazard(h8, 0.0, 0.0, 8.0, 0.8, nothing)
        @test hit_8 && t_8 == 8.0

        # F04 & V06: generic generalized inverse returns exact leftmost crossing down to 1e-40
        h_plat40 = (z, a, b, env) -> min(b, 1e-40) - min(a, 1e-40)
        hit_p40, tp40 = invert_hazard(h_plat40, 0.0, 0.0, 1.0, 1e-40, nothing)
        @test hit_p40 && tp40 == 1e-40

        prob_plat = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 2.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            intrinsic_hazard = (z, a, b, e) -> 1.602561400444967 * (min(b, 1.0) - min(a, 1.0)),
            actions = [MarkedAction(1.0, ctx -> nothing; invalidates = :none)],
            noise = SellkeNoise(1, 1),
            clock_structure = SeparableClock(),
        )
        sp_s = solve(prob_plat, MarkedScanSolver(); save_events = true)
        sp_h = solve(prob_plat, MarkedHeapSolver(); save_events = true)
        @test length(sp_s.events) == length(sp_h.events)
        d_s = [e.time for e in sp_s.events if e.kind === :death_intrinsic]
        d_h = [e.time for e in sp_h.events if e.kind === :death_intrinsic]
        @test length(d_s) == 1 && length(d_h) == 1 && isapprox(d_s[1], 1.0; atol = 1e-12) && d_s[1] == d_h[1]

        # V07: NaN targets throw DomainError; Inf targets never cross on finite intervals
        @test_throws DomainError invert_hazard(ConstantHazard(1.0), 0.0, 0.0, 1.0, NaN, nothing)
        @test_throws DomainError invert_hazard(h8, 0.0, 0.0, 1.0, NaN, nothing)
        @test_throws DomainError invert_hazard(h_plat40, 0.0, 0.0, 1.0, NaN, nothing)
        hit_inf_c, _ = invert_hazard(ConstantHazard(1e308), 0.0, 0.0, 2.0, Inf, nothing)
        @test !hit_inf_c
        hit_inf_q, _ = invert_hazard(h8, 0.0, 0.0, 8.0, Inf, nothing)
        @test !hit_inf_q
        hit_inf_g, _ = invert_hazard(h_plat40, 0.0, 0.0, 1.0, Inf, nothing)
        @test !hit_inf_g

        # F05: non-finite env overrides fail supports & solve
        h_env = QuadraticRampHazard(; b = 1.0, r = 0.0, w = 1.0, optimum = nothing)
        prob_infw = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 1.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(1.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            intrinsic_hazard = h_env,
            environment = (optimum = ramp_hold_optimum(speed = 1.0), b = 3.0, r = 0.0, w = Inf),
        )
        @test !supports(prob_infw, MarkedHeapSolver()).supported
        @test_throws ArgumentError solve(prob_infw, MarkedHeapSolver())
    end

    @testset "F06–F20 & V08–V23, V40: Integrated clocks, solver parity, relative clock & isolation" begin
        noise1 = SellkeNoise(1, 1)
        B1 = draw_exp(noise1, LANE_MARK_BIRTH, founder_lineage_key(1), 1)
        B2 = draw_exp(noise1, LANE_MARK_BIRTH, founder_lineage_key(2), 1)
        C2 = draw_exp(noise1, LANE_MARK_DEATH_CROWDING, founder_lineage_key(2), 1)

        # V08: Integrated birth_hazard (intensity 2t -> H(a,b)=b^2-a^2) & crowding_integral
        prob_bh = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_hazard = (rec, s, a, b) -> b^2 - a^2,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        sbh_s = solve(prob_bh, MarkedScanSolver(); save_events = true)
        sbh_h = solve(prob_bh, MarkedHeapSolver(); save_events = true)
        @test length(sbh_s.events) == length(sbh_h.events) >= 1
        @test isapprox(sbh_s.events[1].time, sqrt(B1); rtol = 1e-14)
        @test sbh_s.events[1].time == sbh_h.events[1].time

        prob_ci = MarkedPopulationProblem(
            initial_individuals = [founder_individual(2, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            crowding_integral = (s, a, b) -> b^2 - a^2,
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        sci_s = solve(prob_ci, MarkedScanSolver(); save_events = true)
        sci_h = solve(prob_ci, MarkedHeapSolver(); save_events = true)
        @test length(sci_s.events) == length(sci_h.events) == 1
        @test isapprox(sci_s.events[1].time, sqrt(C2); rtol = 1e-14)
        @test sci_s.events[1].time == sci_h.events[1].time

        # V09: Coincident action + knot at 0.5 does NOT suppress knot; exhausted clock at knot fires
        prob_coinc = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> t < 0.5 ? 0.0 : 2.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            hazard_knots_fn = env -> (0.5,),
            actions = [MarkedAction(0.5, ctx -> nothing; invalidates = :none)],
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        sc_s = solve(prob_coinc, MarkedScanSolver(); save_events = true)
        sc_h = solve(prob_coinc, MarkedHeapSolver(); save_events = true)
        b_coinc_s = [e.time for e in sc_s.events if e.kind === :birth]
        b_coinc_h = [e.time for e in sc_h.events if e.kind === :birth]
        @test length(b_coinc_s) >= 1 && isapprox(b_coinc_s[1], 0.5 + B1 / 2.0; rtol = 1e-14)
        @test b_coinc_s == b_coinc_h

        prob_exh = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.5),
            birth_rate = (p, s, t) -> t < 1.0 ? B1 : 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            hazard_knots_fn = env -> (1.0,),
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        sexh_s = solve(prob_exh, MarkedScanSolver(); save_events = true)
        sexh_h = solve(prob_exh, MarkedHeapSolver(); save_events = true)
        @test sexh_s.n[end] == 2 && sexh_h.n[end] == 2
        @test sexh_s.events[1].time == 1.0 && sexh_h.events[1].time == 1.0

        # V10 / F08: Custom state-dependent closure defaults to GeneralClock() and gives exact N = 2
        prob_dep = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> s.n_alive == 1 ? 2.0 : 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = noise1,
        )
        @test prob_dep.clock_structure isa GeneralClock
        @test !supports(prob_dep, MarkedHeapSolver()).supported
        @test solve(prob_dep).n[end] == 2
        @test solve(prob_dep, MarkedScanSolver()).n[end] == 2

        # V11: Nonzero epoch t0=0.01 exact Scan == Heap parity (both survive at 22.893734292070956 where H < E_i by 1 ULP,
        # and both die at nextfloat where H >= E_i)
        prob_v11 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.01, 0.08),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            intrinsic_hazard = ConstantHazard(22.893734292070956),
            actions = [MarkedAction(0.02, ctx -> nothing; invalidates = :none)],
            noise = noise1,
        )
        sv11_s = solve(prob_v11, MarkedScanSolver(); save_events = true)
        sv11_h = solve(prob_v11, MarkedHeapSolver(); save_events = true)
        @test sv11_s.n[end] == sv11_h.n[end] == 1
        @test [e.time for e in sv11_s.events] == [e.time for e in sv11_h.events]

        prob_v11_hit = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.01, 0.08),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            intrinsic_hazard = ConstantHazard(nextfloat(22.893734292070956)),
            actions = [MarkedAction(0.02, ctx -> nothing; invalidates = :none)],
            noise = noise1,
        )
        sv11h_s = solve(prob_v11_hit, MarkedScanSolver(); save_events = true)
        sv11h_h = solve(prob_v11_hit, MarkedHeapSolver(); save_events = true)
        @test sv11h_s.n[end] == sv11h_h.n[end] == 0
        @test [e.time for e in sv11h_s.events] == [e.time for e in sv11h_h.events]

        # V12: Redundant knots do not alter ConstantBirthRate Scan vs Heap
        prob_v12 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, B1),
            birth_rate = ConstantBirthRate(1.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            hazard_knots_fn = env -> (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        sv12_s = solve(prob_v12, MarkedScanSolver(); save_events = true)
        sv12_h = solve(prob_v12, MarkedHeapSolver(); save_events = true)
        @test sv12_s.n_events == sv12_h.n_events == 1

        # V13: Heap compaction at endpoint preserves simultaneous endpoint births
        f_v13 = [founder_individual(i, draw_exp(noise1, LANE_MARK_BIRTH, founder_lineage_key(i), 1)) for i in 1:130]
        e_i1 = draw_exp(noise1, LANE_MARK_DEATH_INTRINSIC, founder_lineage_key(1), 1)
        prob_v13 = MarkedPopulationProblem(
            initial_individuals = f_v13,
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> Float64(p.mark),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            intrinsic_hazard = (z, a, b, e) -> (z == f_v13[1].mark ? e_i1 * (b - a) : 0.0),
            actions = [MarkedAction(1.0, c -> cull!(c, r -> r.lineage >= founder_lineage_key(4)); invalidates = :none)],
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        sv13_s = solve(prob_v13, MarkedScanSolver(); census_timing = :post_action, save_events = true)
        sv13_h = solve(prob_v13, MarkedHeapSolver(); census_timing = :post_action, save_events = true)
        @test sv13_s.n_events == sv13_h.n_events == 3
        @test sv13_s.n[end] == sv13_h.n[end] == 4
        @test length(sv13_s.individuals) == length(sv13_h.individuals) == 4

        # V14: Large absolute time tspan = (1e16, 1e16 + 2.0) produces exact 3 births & crowding clock 0.002
        prob_v14 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 1.0)],
            tspan = (1e16, 1e16 + 2.0),
            birth_rate = (p, s, t) -> Float64(p.mark),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            crowding_rate = (s, t) -> 0.001,
            census_fn = s -> s.crowding_clock,
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        sv14_s = solve(prob_v14, MarkedScanSolver(); save_events = true)
        sv14_h = solve(prob_v14, MarkedHeapSolver(); save_events = true)
        @test count(e -> e.kind === :birth, sv14_s.events) == 3
        @test count(e -> e.kind === :birth, sv14_h.events) == 3
        @test isapprox(sv14_s.census[end], 0.002; rtol = 1e-14)
        @test isapprox(sv14_h.census[end], 0.002; rtol = 1e-14)

        # V15: Nonzero tie_tol is monotone (no backward time) and identical between Scan & Heap
        prob_v15 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, B1), founder_individual(2, B2 / 0.99)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> Float64(p.mark),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        sv15_s = solve(prob_v15, MarkedScanSolver(; tie_tol = 0.02); save_events = true)
        sv15_h = solve(prob_v15, MarkedHeapSolver(; tie_tol = 0.02); save_events = true)
        ts_s = [e.time for e in sv15_s.events]
        ts_h = [e.time for e in sv15_h.events]
        @test issorted(ts_s) && issorted(ts_h)
        @test ts_s == ts_h
        @test [e.subject_id for e in sv15_s.events] == [e.subject_id for e in sv15_h.events]

        # V16: Ordinary birth colliding with pre-existing biological identity throws ArgumentError
        k_dup = child_lineage_key(founder_lineage_key(1), 1)
        prob_v16 = MarkedPopulationProblem(
            initial_individuals = [
                founder_individual(1, 1.0),
                IndividualRecord(k_dup, k_dup, 0.0; birth_time = 0.0, alive = true),
            ],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> Float64(p.mark),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        @test_throws ArgumentError solve(prob_v16, MarkedScanSolver())
        @test_throws ArgumentError solve(prob_v16, MarkedHeapSolver())

        # V17: Historical environment snapshots are isolated from subsequent in-place mutations
        prob_v17 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            environment = [0],
            census_fn = s -> s.environment,
            actions = [MarkedAction(0.5, c -> (c.environment[1] += 1))],
        )
        @test solve(prob_v17, MarkedScanSolver()).census == [[0], [1]]
        @test solve(prob_v17, MarkedHeapSolver()).census == [[0], [1]]

        # V18: Shared crowding clock continues integrating during extinction for custom crowding_rate
        prob_v18 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            crowding_rate = (s, t) -> 1.0,
            census_fn = s -> s.crowding_clock,
            actions = [MarkedAction(0.25, c -> cull!(c, _ -> true))],
            clock_structure = SeparableClock(),
        )
        @test isapprox(solve(prob_v18, MarkedScanSolver(); saveat = 0.25).census, [0.0, 0.25, 0.5, 0.75, 1.0]; atol = 1e-12)
        @test isapprox(solve(prob_v18, MarkedHeapSolver(); saveat = 0.25).census, [0.0, 0.25, 0.5, 0.75, 1.0]; atol = 1e-12)

        # V19: Tied action introducing then culling removes the just-introduced individual
        prob_v19 = MarkedPopulationProblem(
            initial_individuals = IndividualRecord{LineageKey, Float64}[],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            actions = [
                MarkedAction(0.0, c -> introduce!(c, 1.0); can_introduce = true),
                MarkedAction(0.0, c -> cull!(c, _ -> true)),
            ],
        )
        @test solve(prob_v19, MarkedScanSolver()).n[end] == 0
        @test solve(prob_v19, MarkedHeapSolver()).n[end] == 0

        # V20: Zero-duration initial & intermediate environments are not prematurely validated/evaluated
        prob_v20a = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> Float64(s.environment),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            environment = nothing,
            actions = [MarkedAction(0.0, c -> set_environment!(c, 0.0))],
            clock_structure = SeparableClock(),
        )
        @test solve(prob_v20a, MarkedScanSolver()).n[end] == 1
        @test solve(prob_v20a, MarkedHeapSolver()).n[end] == 1

        env_q = (b = 0.5, r = 0.2, w = 2.0, optimum = ramp_hold_optimum())
        prob_v20b = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            intrinsic_hazard = QuadraticRampHazard(; b = 0.5, r = 0.2, w = 2.0, optimum = nothing),
            environment = env_q,
            actions = [
                MarkedAction(0.5, c -> set_environment!(c, nothing)),
                MarkedAction(0.5, c -> set_environment!(c, env_q)),
            ],
        )
        @test solve(prob_v20b, MarkedScanSolver()).retcode == SciMLBase.ReturnCode.Success
        @test solve(prob_v20b, MarkedHeapSolver()).retcode == SciMLBase.ReturnCode.Success

        # V21: Short-scale scalar saveat preserves 2e-15
        ts_v21 = Sellke.Experimental._resolve_saveat(1e-15, 0.0, 2.25e-15)
        @test length(ts_v21) == 4 && isapprox(ts_v21[3], 2e-15; rtol = 1e-14)

        # V22: Replacement mutable environment is deep-copied for replay isolation
        m_ext = [0]
        prob_v22 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            environment = [0],
            census_fn = s -> s.environment[1],
            actions = [
                MarkedAction(0.1, c -> set_environment!(c, m_ext)),
                MarkedAction(0.5, c -> (c.environment[1] += 1)),
            ],
        )
        @test solve(prob_v22, MarkedHeapSolver()).census == [0, 1]
        @test solve(prob_v22, MarkedHeapSolver()).census == [0, 1]
        @test m_ext == [0]

        # V23: High UInt64 IDs (UInt64(1) << 63) solve cleanly without InexactError
        id_hi = UInt64(1) << 63
        r_hi = IndividualRecord(id_hi, founder_lineage_key(1), 0.0; birth_time = 0.0, alive = true)
        prob_v23 = MarkedPopulationProblem(
            initial_individuals = [r_hi],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(1.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = noise1,
        )
        @test supports(prob_v23, MarkedHeapSolver()).supported
        sv23 = solve(prob_v23, MarkedHeapSolver())
        @test length(sv23.individuals) == 2 && any(r -> r.id == id_hi + UInt64(1), sv23.individuals)

        # V40: Unrepresentable elapsed span (-1e308, 1e308) rejected cleanly
        @test_throws ArgumentError MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0; birth_time = -1e308)],
            tspan = (-1e308, 1e308),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
        )

        # F09 (upgraded with mathematical oracle: exact 2 births, V39)
        prob_ulp = MarkedPopulationProblem(
            initial_individuals = [founder_individual(i, 1.0) for i in 1:2],
            tspan = (0.0, 0.1917054951670151),
            birth_rate = (p, s, t) -> Float64(p.mark),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = SellkeNoise(1, 29),
            clock_structure = SeparableClock(),
        )
        su_s = solve(prob_ulp, MarkedScanSolver(); census_timing = :post_action, save_events = true)
        su_h = solve(prob_ulp, MarkedHeapSolver(); census_timing = :post_action, save_events = true)
        @test su_s.n_events == 2 && su_h.n_events == 2 && su_s.n == su_h.n == [2, 4]
    end

    @testset "F21–F29 & V24–V28, V37: Marked rules, authoritative mating, pedigree & MaxIters" begin
        # V24: Repeated offspring parent tag X:(p, p) rejected by @marked_rules
        @test_throws ArgumentError begin
            @marked_rules begin
                1.0, X:p + X:q --> X:p + X:q + X:(p, p)
            end
        end

        # V25: Mate validation resolves authoritative living record (defeats forged marks & mutated eligible)
        f1 = founder_individual(1, 0.0)
        f2 = founder_individual(2, 0.0)
        bip_r = @marked_rules begin
            2.0, X:p1 + X:p2 --> X:p1 + X:p2 + X:(p1, p2)
            ConstantHazard(0.0), X:p --> ∅
        end
        forged_f2 = IndividualRecord(f2.id, f2.lineage, 99.0; birth_time = 0.0, alive = false)
        prob_forge = MarkedPopulationProblem(
            bip_r;
            initial_individuals = [f1, f2],
            tspan = (0.0, 1.0),
            offspring_mark = (p1, p2, s, t, d) -> p2.mark,
            mate_selector = (p, elig, s, t, d) -> forged_f2,
            noise = SellkeNoise(1, 1),
        )
        sf_h = solve(prob_forge, MarkedHeapSolver(); save_events = true)
        @test all(e.mark == 0.0 for e in sf_h.events if e.kind === :birth)

        prob_mutelig = MarkedPopulationProblem(
            bip_r;
            initial_individuals = [f1, f2],
            tspan = (0.0, 1.0),
            offspring_mark = (p1, p2, s, t, d) -> 0.0,
            mate_selector = (p, elig, s, t, d) -> begin
                fake = founder_individual(999, 0.0)
                push!(elig, fake)
                return fake
            end,
            noise = SellkeNoise(1, 1),
        )
        @test_throws ArgumentError solve(prob_mutelig, MarkedScanSolver())
        @test_throws ArgumentError solve(prob_mutelig, MarkedHeapSolver())

        # V26 & F24 (real introduction test with save_pedigree=true, save_events=false!)
        prob_v26 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            actions = [
                MarkedAction(0.2, c -> introduce!(c, 1.0; founder_id = 2); can_introduce = true),
                MarkedAction(0.8, c -> cull!(c, r -> r.lineage == founder_lineage_key(2))),
            ],
        )
        sv26 = solve(prob_v26, MarkedHeapSolver(); save_pedigree = true, save_events = false)
        nodes26 = Sellke.Experimental._reconstruct_pedigree_nodes(sv26)
        nd2 = first(nd for nd in nodes26 if nd.id == founder_lineage_key(2))
        @test nd2.birth_time == 0.2 && nd2.death_time == 0.8
        # At t_end = 0.5, BOTH ind_1 and ind_2 were alive!
        nwk_v26 = to_newick(sv26; t_end = 0.5, extant_only = true)
        @test occursin("ind_1:", nwk_v26) && occursin("ind_2:", nwk_v26)

        # Historical query with NEITHER save_pedigree NOR save_events throws ArgumentError
        sv26_none = solve(prob_v26, MarkedHeapSolver(); save_pedigree = false, save_events = false)
        @test_throws ArgumentError to_newick(sv26_none; t_end = 0.5, extant_only = true)
        @test_throws ArgumentError to_newick(sv26_none; t_end = 0.5, extant_only = false)

        # V27: Singleton self-parent cycle & dangling parent rejected cleanly
        cyc_rec = IndividualRecord(1, founder_lineage_key(1), 0.0; parent1 = 1, birth_time = 0.0, alive = true)
        sol_cyc = MarkedPopulationSolution{Int, Float64, Int}(
            [0.0, 1.0], [1, 1], [1, 1], nothing, [cyc_rec], nothing,
            SciMLBase.ReturnCode.Success, nothing, 0, :lineage_keyed, (0.0, 1.0), [cyc_rec],
        )
        @test_throws ArgumentError pedigree_summary(sol_cyc)
        @test_throws ArgumentError to_newick(sol_cyc)

        dang_rec = IndividualRecord(2, child_lineage_key(founder_lineage_key(1), 1), 0.0; parent1 = 1, birth_time = 0.5, alive = true)
        sol_dang = MarkedPopulationSolution{Int, Float64, Int}(
            [0.0, 1.0], [1, 1], [1, 1], nothing, [dang_rec], nothing,
            SciMLBase.ReturnCode.Success, nothing, 0, :lineage_keyed, (0.0, 1.0), [dang_rec],
        )
        @test_throws ArgumentError pedigree_summary(sol_dang)
        @test_throws ArgumentError offspring_counts(sol_dang)

        # V28: Initial non-founder folded key preserves nothing path instead of fabricating founder path
        k_child = child_lineage_key(founder_lineage_key(1), 1)
        r_nonf = IndividualRecord(k_child, k_child, 0.0; birth_time = 0.0, alive = true)
        prob_v28 = MarkedPopulationProblem(
            initial_individuals = [r_nonf],
            tspan = (0.0, 0.5),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
        )
        sv28 = solve(prob_v28, MarkedHeapSolver(); track_lineage_paths = true)
        @test sv28.individuals[1].lineage_path === nothing

        # V37: MaxIters-truncated solve records exact t_reached and refuses future t_end queries
        prob_v37 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 10.0),
            birth_rate = ConstantBirthRate(1.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = SellkeNoise(1, 1),
        )
        sv37 = solve(prob_v37, MarkedHeapSolver(; max_events = 1); save_pedigree = true, save_events = true)
        @test sv37.retcode == SciMLBase.ReturnCode.MaxIters
        @test sv37.n_events == 1
        @test isapprox(sv37.t_reached, sv37.events[1].time; atol = 1e-14)
        @test_throws ArgumentError to_newick(sv37; t_end = 10.0)
        nwk_v37 = to_newick(sv37; extant_only = true)
        @test occursin("ind_2:0.0", nwk_v37)
    end

    @testset "F32–F39 & V30–V33, V38–V39: Structural hashing, @sellke_component, stratify & donor guards" begin
        # V38: Structural hashing for both LineageAtom and LineageRule
        _, lr1 = parse_lineage_reaction(:(S + I:p --> I:p + E:p); rx_tag = :inf)
        _, lr2 = parse_lineage_reaction(:(S + I:p --> I:p + E:p); rx_tag = :inf)
        @test lr1 == lr2 && isequal(lr1, lr2) && hash(lr1) == hash(lr2) && haskey(Dict(lr1 => 42), lr2)

        # V30: Cross-stratum donor species-changing continuations & ambiguous untagged replacements rejected
        rn_swap_strat = @sellke_network begin
            β, S:s + I:p --> I:s + E:p
            γ, I --> R
        end
        @test_throws ArgumentError stratify(rn_swap_strat, :age => [:c, :a]; mixing = [1.0 1.0; 1.0 1.0])

        rn_ambig_strat = @sellke_network begin
            β, S:s + I --> I:s + E
            γ, I --> R
        end
        @test_throws ArgumentError stratify(rn_ambig_strat, :age => [:c, :a]; mixing = [1.0 1.0; 1.0 1.0])

        # V31: @sellke_component + complete(sellke_extend(c1, c2)) retains full reaction-level sellke_rx linkage
        comp_inf = @sellke_component begin
            β, S + I:p + M --> I:p + I:p + M
        end
        comp_rec = @sellke_component begin
            γ, I:p --> R:p
            μ, M --> ∅
        end
        rn_ext = complete(sellke_extend(comp_inf, comp_rec))
        ad_ext = adapt_reaction_system(rn_ext)
        @test length(get_lineage_rules(rn_ext)) == 2
        @test count(rx -> rx.misc isa NamedTuple && haskey(rx.misc, :sellke_rx), ad_ext.reactions) == 2
        sol_ext = solve(SellkeProblem(rn_ext, [:S => 30, :I => 2, :R => 0, :M => 3], (0.0, 10.0),
                                      [:β => 0.01, :γ => 0.2, :μ => 0.05]; noise = SellkeNoise(1, 1)),
                        SellkeIndividual(); save_transmission_tree = true)
        @test sol_ext.transmission_tree !== nothing
        # Also verify stratification preserves lifted lineage rules from sellke_extend composition
        comp_inf2 = @sellke_component begin
            β, S + I:p --> I:p + E:p
        end
        comp_rec2 = @sellke_component begin
            δ, E:p --> I:p
            γ, I:p --> R:p
        end
        rn_ext2 = complete(sellke_extend(comp_inf2, comp_rec2))
        rn_ext2_age = stratify(rn_ext2, :age => [:child, :adult]; mixing = [1.0 0.5; 0.5 1.0])
        @test length(get_lineage_rules(rn_ext2_age)) == 8

        # V32: Identity-swapping catalyst continuations rejected by TransmissionTree
        rn_swap_id = @sellke_network begin
            β, S + I:p + M:q --> M:p + I:q + E:p
            γ, I --> R
            δ, E --> I
            μ, M --> ∅
        end
        p_sw = SellkeProblem(rn_swap_id, [:S => 20, :E => 0, :I => 2, :R => 0, :M => 3], (0.0, 5.0),
                             [:β => 0.01, :γ => 0.2, :δ => 0.5, :μ => 0.05]; noise = SellkeNoise(1, 1))
        s_sw = @test_logs (:warn, r"identity-changing continuation") solve(p_sw, SellkeIndividual(); save_transmission_tree = true)
        @test s_sw.transmission_tree === nothing

        # V33: Non-infection [sellke_role = :birth] with biparental rule rejected by TransmissionTree
        rn_role_bip = @sellke_network begin
            β, S:s + I:p --> I:p + I:(s, p), [sellke_role = :birth]
            α, A + I --> 2I
            γ, I --> R
        end
        p_rb = SellkeProblem(rn_role_bip, [:S => 5, :I => 2, :A => 1, :R => 0], (0.0, 1.0),
                             [:β => 10.0, :α => 1e-8, :γ => 0.1]; noise = SellkeNoise(1, 1))
        s_rb = @test_logs (:warn, r"does not support LineageRule") solve(p_rb, SellkeIndividual(); save_transmission_tree = true)
        @test s_rb.transmission_tree === nothing

        # F35 (upgraded with indexed S[g]/I[g] and explicit metadata check, V39)
        rn_symfor = @sellke_network begin
            @for g in (:child, :adult) begin
                β, S[g] + I[g]:g --> I[g]:g + I[g]:g
                γ, I[g]:g --> R[g]:g
            end
        end
        lrs_sf = collect(values(get_lineage_rules(rn_symfor)))
        @test length(lrs_sf) == 4
        @test any(lr -> lr.donor_species == :I_child && lr.resources == [:S_child], lrs_sf)
        @test any(lr -> lr.donor_species == :I_adult && lr.resources == [:S_adult], lrs_sf)
    end
end
