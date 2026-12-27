using Test
using Sellke
using Catalyst
using Distributions
using SciMLBase
using Sellke.Experimental

@testset "Codex GPT-6.3 Astra Audit & Verification Regressions (F01–F39, V01–V40, W01–W33 & X01–X24)" begin
    @testset "F01–F05, V01–V07, W01–W05 & X01, X06–X10, X23: Extended-exponent hazards, BigFloat/Rational certification & targets" begin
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
        @test int_seg(prevfloat(u4), 1.0, 1.0, 0.0, 1e-310) < 0.1 <= int_seg(u4, 1.0, 1.0, 0.0, 1e-310)

        # V01: extreme exponent cubic (v = ±1e200, w = 1e-200)
        u_v01_exact = cbrt(6.0) * 1e-200
        for sgn in (1.0, -1.0)
            hit_v1, u_v1 = inv_seg(1.0, 0.0, sgn * 1e200, 0.0, 1e-200, 1.0)
            @test hit_v1 && isapprox(u_v1, u_v01_exact; rtol = 1e-14)
            @test isapprox(int_seg(u_v1, 0.0, sgn * 1e200, 0.0, 1e-200), 1.0; rtol = 1e-13)
        end

        # W01: stationary-point cubic H(u) = 1.5*(1 - (1-u)^3) == 1.5 has exact unique root u = 1.0
        hit_w1, u_w1 = inv_seg(2.0, 3.0, 3.0, 0.0, 1.0, 1.5)
        @test hit_w1 && u_w1 == 1.0

        # W02: ConstantHazard & QuadraticRampHazard absolute inversion never overflows dt or returns zero-exposure crossing
        hw2a, tw2a = invert_hazard(ConstantHazard(0.5), 0.0, -1e308, 1e308, 9.5e307, nothing)
        @test hw2a && isapprox(tw2a, 9e307; rtol = 1e-14)
        hw2b, tw2b = invert_hazard(ConstantHazard(2.0), 0.0, 0.0, 1.0, nextfloat(0.0), nothing)
        @test hw2b && tw2b == nextfloat(0.0)
        hw2c, tw2c = invert_hazard(ConstantHazard(1.0), 0.0, 1e16, 1e16 + 2.0, 1.0, nothing)
        @test hw2c && tw2c == 1e16 + 2.0
        hq_const = QuadraticRampHazard(; b = 1.0, r = 0.0, w = 1.0, optimum = ramp_hold_optimum())
        hw2d, tw2d = invert_hazard(hq_const, 0.0, 1e16, 1e16 + 2.0, 1.0, nothing)
        @test hw2d && tw2d == 1e16 + 2.0

        # W03: interpolation cancellation & ramp_hold_optimum extreme endpoints
        opt_a = PiecewiseLinearOptimum([-1e16, 1.0], [-1e16, 1.0])
        opt_b = PiecewiseLinearOptimum([-1e16, 0.0, 1.0], [-1e16, 0.0, 1.0])
        ha = QuadraticRampHazard(; b = 0.0, r = 0.0, w = 1.0, optimum = opt_a)
        hb = QuadraticRampHazard(; b = 0.0, r = 0.0, w = 1.0, optimum = opt_b)
        @test isapprox(hazard_integral(ha, 0.0, 0.5, 1.0, nothing), 7.0 / 48.0; rtol = 1e-14)
        @test hazard_integral(ha, 0.0, 0.5, 1.0, nothing) == hazard_integral(hb, 0.0, 0.5, 1.0, nothing)

        opt_big_init = ramp_hold_optimum(; initial = 1e16, speed = 1.0, stop = 1.0)
        h_bi = QuadraticRampHazard(; b = 0.0, r = 0.0, w = 1.0, optimum = opt_big_init)
        @test isapprox(hazard_integral(h_bi, 1e16, 0.0, 1.0, nothing), 1.0 / 6.0; rtol = 1e-14)

        opt_huge_span = ramp_hold_optimum(; t0 = -1e308, stop = 1e308, speed = 0.1)
        @test isapprox(opt_huge_span.values[2], 2e307; rtol = 1e-14)

        # W04: signed zero -0.0 canonicalized consistently in knots & actions
        opt_sz = PiecewiseLinearOptimum([-1.0, 0.0, 1.0], [0.0, 0.0, 1.0])
        h_sz = QuadraticRampHazard(; b = 0.0, r = 0.0, w = 1.0, optimum = opt_sz)
        @test isapprox(hazard_integral(h_sz, 0.0, -0.0, 1.0, nothing), 1.0 / 6.0; rtol = 1e-14)
        @test hazard_integral(h_sz, 0.0, -0.0, 1.0, nothing) == hazard_integral(h_sz, 0.0, 0.0, 1.0, nothing)
        prob_sz = MarkedPopulationProblem(
            initial_individuals = IndividualRecord{LineageKey, Float64}[],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            actions = [
                MarkedAction(0.0, c -> introduce!(c, 1.0); can_introduce = true),
                MarkedAction(-0.0, c -> cull!(c, _ -> true)),
            ],
        )
        @test solve(prob_sz, MarkedScanSolver()).n[end] == 0
        @test solve(prob_sz, MarkedHeapSolver()).n[end] == 0

        # W05: single-segment exact 122.5 AND non-collinear two-segment exact 3.0 (W33 non-collinear test!)
        opt_15 = PiecewiseLinearOptimum([0.0, 15.0], [0.0, 7.0])
        h_15 = QuadraticRampHazard(; b = 0.0, r = 0.0, w = 1.0, optimum = opt_15)
        @test hazard_integral(h_15, 0.0, 0.0, 15.0, nothing) == 122.5
        hit_15, t_15 = invert_hazard(h_15, 0.0, 0.0, 15.0, 122.5, nothing)
        @test hit_15 && t_15 == 15.0

        opt_2s = PiecewiseLinearOptimum([0.0, 1.0, 2.0], [0.0, 15.0, 12.0])
        h_2s = QuadraticRampHazard(; b = 0.0, r = 0.0, w = 43.0, optimum = opt_2s)
        @test hazard_integral(h_2s, 0.0, 0.0, 2.0, nothing) == 3.0
        hit_2s, t_2s = invert_hazard(h_2s, 0.0, 0.0, 2.0, 3.0, nothing)
        @test hit_2s && t_2s == 2.0

        # V02–V07
        hit_v2a, u_v2a = inv_seg(1e308, 1e-165, 0.0, 0.0, 1.0, 1e-24)
        @test hit_v2a && isapprox(u_v2a, 2e306; rtol = 1e-14)
        hit_v2b, u_v2b = inv_seg(1.0, 1.5e154, 0.0, 1e308, 1.0, 1.0)
        @test hit_v2b && isapprox(u_v2b, (1.0 / 2.125) * 1e-308; rtol = 1e-14)
        @test isapprox(int_seg(2.0, 0.0, 1e308, 0.0, 1.7e308), (4.0 / (3.0 * 1.7)) * 1e308; rtol = 1e-14)
        @test isapprox(rate_seg(2.0, 1e308, 1e308, 0.0, 1.7e308), (1.0 / 3.4) * 1e308; rtol = 1e-14)
        h_br = QuadraticRampHazard(; b = 1e308, r = -1e308, w = 1.0, optimum = ramp_hold_optimum())
        @test isapprox(hazard_integral(h_br, 0.0, 0.0, 1e-300, nothing), 2e8; rtol = 1e-14)
        @test_throws ArgumentError ramp_hold_optimum(; stop = NaN)
        opt_tiny = PiecewiseLinearOptimum([0.0, 1e-310], [0.0, 1.0])
        h_tiny = QuadraticRampHazard(; b = 0.0, r = 0.0, w = 1.0, optimum = opt_tiny)
        @test isapprox(hazard_integral(h_tiny, 0.0, 0.0, 1e-310, nothing), 1e-310 / 6.0; rtol = 1e-12)
        @test !invert_hazard(h_tiny, 0.0, 0.0, 1e-310, 1e-310, nothing)[1]
        opt_wide = PiecewiseLinearOptimum([0.0, 1e160], [0.0, 1e-165])
        h_wide = QuadraticRampHazard(; b = 0.0, r = 0.0, w = 1.0, optimum = opt_wide)
        @test isapprox(hazard_integral(h_wide, 0.0, 0.0, 1e160, nothing), 1e-170 / 6.0; rtol = 1e-12)

        h_plat40 = (z, a, b, env) -> min(b, 1e-40) - min(a, 1e-40)
        hit_p40, tp40 = invert_hazard(h_plat40, 0.0, 0.0, 1.0, 1e-40, nothing)
        @test hit_p40 && tp40 == 1e-40
        @test_throws DomainError invert_hazard(ConstantHazard(1.0), 0.0, 0.0, 1.0, NaN, nothing)
        @test_throws DomainError invert_hazard(h_2s, 0.0, 0.0, 2.0, NaN, nothing)
        @test_throws DomainError invert_hazard(h_plat40, 0.0, 0.0, 1.0, NaN, nothing)
        @test !invert_hazard(ConstantHazard(1e308), 0.0, 0.0, 2.0, Inf, nothing)[1]
        @test !invert_hazard(h_2s, 0.0, 0.0, 2.0, Inf, nothing)[1]
        @test !invert_hazard(h_plat40, 0.0, 0.0, 1.0, Inf, nothing)[1]

        # X01: ConstantHazard crossing at 0.0 on [-1.0, 1.0] terminates immediately (no 4e18 prevfloat walk)
        hx1, tx1 = invert_hazard(ConstantHazard(1.0), 0.0, -1.0, 1.0, 1.0, nothing)
        @test hx1 && tx1 == 0.0 && !signbit(tx1)

        # X06: Rational-slope stationary inversion H(u) = 1 - (1 - u/3)^3 == 1 has exact root u = 3.0
        h_x06 = QuadraticRampHazard(; b = 0.0, r = 0.0, w = 0.5,
                                    optimum = PiecewiseLinearOptimum([0.0, 6.0], [0.0, 2.0]))
        hx6, tx6 = invert_hazard(h_x06, 1.0, 0.0, 6.0, 1.0, nothing)
        @test hx6 && tx6 == 3.0

        # X07: Exact integer endpoint H(19) = 19 * 45^2 / 3 == 12825.0 certified via Rational{BigInt}
        h_x07 = QuadraticRampHazard(; b = 0.0, r = 0.0, w = 0.5,
                                    optimum = PiecewiseLinearOptimum([0.0, 19.0], [0.0, 45.0]))
        @test hazard_integral(h_x07, 0.0, 0.0, 19.0, nothing) == 12825.0
        hx7, tx7 = invert_hazard(h_x07, 0.0, 0.0, 19.0, 12825.0, nothing)
        @test hx7 && tx7 == 19.0

        # X08: Hold phase preserves exact ramp displacement (initial=1e16, speed=1, stop=1 => hold at 1e16+1)
        h_x08 = QuadraticRampHazard(; b = 0.0, r = 0.0, w = 1.0,
                                    optimum = ramp_hold_optimum(; initial = 1e16, speed = 1.0, stop = 1.0))
        @test isapprox(hazard_integral(h_x08, 1e16, 1.0, 2.0, nothing), 0.5; rtol = 1e-14)
        @test isapprox(hazard_integral(h_x08, 1e16, 0.0, 2.0, nothing), 2.0 / 3.0; rtol = 1e-14)

        # X09: Quadratic absolute fast path certifies candidate >= target (matches ConstantHazard bit-for-bit)
        hx9q, tx9q = invert_hazard(QuadraticRampHazard(; b = 1.0, r = 0.0, w = 1.0, optimum = ramp_hold_optimum()),
                                   0.0, 1.0, 2.0, 1.25 * eps(1.0), nothing)
        hx9c, tx9c = invert_hazard(ConstantHazard(1.0), 0.0, 1.0, 2.0, 1.25 * eps(1.0), nothing)
        @test hx9q && hx9c && tx9q == tx9c && tx9q == nextfloat(nextfloat(1.0))

        # X10: ConstantHazard rejects strictly insufficient exposure 1.0 * (1e16 - 1.0) < 1e16
        @test !invert_hazard(ConstantHazard(1.0), 0.0, 1.0, 1e16, 1e16, nothing)[1]

        # X23: Public generic birth_hazard_integral / invert_birth_hazard / crowding_* canonicalize -0.0
        f_sz = founder_individual(1, 0.0)
        st_sz = MarkedPopulationState([f_sz], 1, 0.0, 0.0, nothing)
        bh_sz = (p, s, a, b) -> searchsortedlast([0.0], a) * (b - a)
        ci_sz = (s, a, b) -> searchsortedlast([0.0], a) * (b - a)
        @test birth_hazard_integral(bh_sz, f_sz, st_sz, -0.0, 1.0) == 1.0
        @test invert_birth_hazard(bh_sz, f_sz, st_sz, -0.0, 1.0, 0.5) == (true, 0.5)
        @test crowding_hazard_integral(ci_sz, st_sz, -0.0, 1.0) == 1.0
        @test invert_crowding_hazard(ci_sz, st_sz, -0.0, 1.0, 0.5) == (true, 0.5)
    end

    @testset "F06–F20, V08–V23, V40 & W06–W23: Integrated clocks, compensated relative clock, parity & isolation" begin
        noise1 = SellkeNoise(1, 1)
        B1 = draw_exp(noise1, LANE_MARK_BIRTH, founder_lineage_key(1), 1)
        B2 = draw_exp(noise1, LANE_MARK_BIRTH, founder_lineage_key(2), 1)
        B3 = draw_exp(noise1, LANE_MARK_BIRTH, founder_lineage_key(3), 1)
        B9 = draw_exp(noise1, LANE_MARK_BIRTH, founder_lineage_key(9), 1)
        C2 = draw_exp(noise1, LANE_MARK_DEATH_CROWDING, founder_lineage_key(2), 1)
        C19 = draw_exp(noise1, LANE_MARK_DEATH_CROWDING, founder_lineage_key(19), 1)

        # V08: Integrated birth_hazard (intensity 2t) & crowding_integral (intensity 2t)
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

        # W06: Relative QuadraticRampHazard at [1e16, 1e16+2] produces EXACT 3 birth opportunities & birth before death;
        # raw absolute-time callable on [1e16, 1e16+2] rejected by supports()
        hq1 = QuadraticRampHazard(; b = 1.0, r = 0.0, w = 1.0, optimum = ramp_hold_optimum())
        prob_w6q = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (1e16, 1e16 + 2.0),
            birth_hazard = hq1,
            offspring_mark = (p, q, s, t, d) -> nothing,
            noise = noise1,
        )
        @test solve(prob_w6q, MarkedScanSolver()).n_events == 3
        @test solve(prob_w6q, MarkedHeapSolver()).n_events == 3

        hq2 = QuadraticRampHazard(; b = 2.0, r = 0.0, w = 1.0, optimum = ramp_hold_optimum())
        prob_w6ord = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (1e16, 1e16 + 2.0),
            birth_rate = ConstantBirthRate(1.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            intrinsic_hazard = hq2,
            noise = noise1,
        )
        sw6_s = solve(prob_w6ord, MarkedScanSolver(); save_events = true)
        sw6_h = solve(prob_w6ord, MarkedHeapSolver(); save_events = true)
        @test sw6_s.events[1].kind === :birth && sw6_h.events[1].kind === :birth

        prob_w6bad = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (1e16, 1e16 + 2.0),
            birth_hazard = (rec, s, a, b) -> b - a,
            offspring_mark = (p, q, s, t, d) -> nothing,
            noise = noise1,
        )
        @test !supports(prob_w6bad, MarkedScanSolver()).supported

        # W07: Large elapsed clock (0, 1e16+2) with intro at 1e16 -> exact 2 births; terminal intro at t_end -> 0 births
        prob_w7a = MarkedPopulationProblem(
            initial_individuals = IndividualRecord{LineageKey, Float64}[],
            tspan = (0.0, 1e16 + 2.0),
            birth_rate = (p, s, t) -> Float64(p.mark),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            actions = [MarkedAction(1e16, c -> introduce!(c, 1.0; founder_id = 2); can_introduce = true)],
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        @test solve(prob_w7a, MarkedScanSolver()).n_events == 2
        @test solve(prob_w7a, MarkedHeapSolver()).n_events == 2

        prob_w7b = MarkedPopulationProblem(
            initial_individuals = IndividualRecord{LineageKey, Float64}[],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(1e20),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            actions = [MarkedAction(1.0, c -> introduce!(c, 0.0; founder_id = 1); can_introduce = true)],
            noise = noise1,
        )
        @test solve(prob_w7b, MarkedScanSolver()).n_events == 0
        @test solve(prob_w7b, MarkedHeapSolver()).n_events == 0

        # W08: Exact scheduled knot/action timestamp (0.05 + (0.21-0.05) != 0.21) & distinct actions on (-1e16, 1.0)
        prob_w8a = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.05, 1.0),
            birth_rate = (p, s, t) -> t < 0.21 ? 0.0 : 1.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            hazard_knots_fn = env -> (0.21,),
            actions = [MarkedAction(0.21, ctx -> nothing; invalidates = :none)],
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        sw8_s = solve(prob_w8a, MarkedScanSolver(); save_events = true)
        sw8_h = solve(prob_w8a, MarkedHeapSolver(); save_events = true)
        @test any(e -> e.kind === :birth && isapprox(e.time, 0.21 + B1; rtol = 1e-14), sw8_s.events)
        @test [e.time for e in sw8_s.events] == [e.time for e in sw8_h.events]

        prob_w8b = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0; birth_time = -1e16)],
            tspan = (-1e16, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            actions = [
                MarkedAction(0.0, c -> nothing; id = :noop0, invalidates = :none),
                MarkedAction(1.0, c -> cull!(c, _ -> true); id = :cull1, invalidates = :none),
            ],
        )
        sw8b_s = solve(prob_w8b, MarkedScanSolver(); saveat = [0.0, 1.0], census_timing = :post_action)
        sw8b_h = solve(prob_w8b, MarkedHeapSolver(); saveat = [0.0, 1.0], census_timing = :post_action)
        @test sw8b_s.n == [1, 0] && sw8b_h.n == [1, 0]

        # W09: Redundant knots invariant across ConstantHazard, GeneralClock ConstantBirthRate, and crowding;
        # ConstantBirthRate(2.7) and ConstantHazard(2.7) agree at horizon B1/2.7
        prob_w9a = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, B1),
            birth_hazard = ConstantHazard(1.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            hazard_knots_fn = env -> (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        @test solve(prob_w9a, MarkedScanSolver()).n_events == 1
        @test solve(prob_w9a, MarkedHeapSolver()).n_events == 1

        prob_w9b = MarkedPopulationProblem(
            initial_individuals = [founder_individual(9, 0.0)],
            tspan = (0.0, B9),
            birth_rate = ConstantBirthRate(1.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            hazard_knots_fn = env -> (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
            noise = noise1,
        )
        @test solve(prob_w9b, MarkedScanSolver()).n_events == 1

        prob_w9c = MarkedPopulationProblem(
            initial_individuals = [founder_individual(19, 0.0)],
            tspan = (0.0, C19),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            crowding_rate = LinearCrowdingRate(1.0),
            hazard_knots_fn = env -> (C19 / 3.0,),
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        sw9c_s = solve(prob_w9c, MarkedScanSolver(); census_timing = :post_action)
        sw9c_h = solve(prob_w9c, MarkedHeapSolver(); census_timing = :post_action)
        @test sw9c_s.n_events == 1 && sw9c_s.n[end] == 0 && isempty(sw9c_s.individuals)
        @test sw9c_h.n_events == 1 && sw9c_h.n[end] == 0 && isempty(sw9c_h.individuals)

        # X10 & X24: Exact independent mathematical oracle for r = 2.7 and r = 1.1 at horizon B1 / r
        for r_ex in (2.7, 1.1)
            T_ex = B1 / r_ex
            expected_n = setprecision(BigFloat, 256) do
                BigFloat(r_ex) * BigFloat(T_ex) >= BigFloat(B1) ? 1 : 0
            end
            p_ex_r = MarkedPopulationProblem(
                initial_individuals = [founder_individual(1, 0.0)],
                tspan = (0.0, T_ex),
                birth_rate = ConstantBirthRate(r_ex),
                offspring_mark = (p, q, s, t, d) -> 0.0,
                noise = noise1,
            )
            p_ex_h = MarkedPopulationProblem(
                initial_individuals = [founder_individual(1, 0.0)],
                tspan = (0.0, T_ex),
                birth_hazard = ConstantHazard(r_ex),
                offspring_mark = (p, q, s, t, d) -> 0.0,
                noise = noise1,
            )
            p_ex_q = MarkedPopulationProblem(
                initial_individuals = [founder_individual(1, 0.0)],
                tspan = (0.0, T_ex),
                birth_hazard = QuadraticRampHazard(; b = r_ex, r = 0.0, w = 1.0, optimum = ramp_hold_optimum()),
                offspring_mark = (p, q, s, t, d) -> 0.0,
                noise = noise1,
            )
            @test solve(p_ex_r, MarkedScanSolver()).n_events == expected_n
            @test solve(p_ex_r, MarkedHeapSolver()).n_events == expected_n
            @test solve(p_ex_h, MarkedScanSolver()).n_events == expected_n
            @test solve(p_ex_h, MarkedHeapSolver()).n_events == expected_n
            @test solve(p_ex_q, MarkedHeapSolver()).n_events == expected_n
        end

        # X02: Epoch-origin rebasing preserves exact 3 opportunities on (-1e16, nextfloat(1.0)) after intro at 1.0
        prob_x02 = MarkedPopulationProblem(
            initial_individuals = IndividualRecord{LineageKey, Float64}[],
            tspan = (-1e16, nextfloat(1.0)),
            birth_rate = ConstantBirthRate(1e16),
            offspring_mark = (p, q, s, t, d) -> nothing,
            actions = [MarkedAction(1.0, c -> introduce!(c, 0.0; founder_id = 1); can_introduce = true)],
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        @test solve(prob_x02, MarkedScanSolver()).n_events == 3
        @test solve(prob_x02, MarkedHeapSolver()).n_events == 3

        # X03: Exponent-aware relative inversion keeps birth (rate 1e60) ahead of intrinsic death (1e50) on [1e16, 1e16+2]
        prob_x03 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (1e16, 1e16 + 2.0),
            birth_hazard = QuadraticRampHazard(; b = 1e60, r = 0.0, w = 1.0, optimum = ramp_hold_optimum()),
            intrinsic_hazard = ConstantHazard(1e50),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        sx03_s = solve(prob_x03, MarkedScanSolver(; max_events = 1); save_events = true)
        sx03_h = solve(prob_x03, MarkedHeapSolver(; max_events = 1); save_events = true)
        @test sx03_s.events[1].kind === :birth && sx03_h.events[1].kind === :birth

        # X04: Late introduction at 1e16 on (0, 1e16+2) uses relative quadratic path (exact 2 opportunities) & rejects raw callable
        act_x04 = MarkedAction(1e16, c -> introduce!(c, 0.0; founder_id = 2); can_introduce = true)
        prob_x04q = MarkedPopulationProblem(
            initial_individuals = IndividualRecord{LineageKey, Float64}[],
            tspan = (0.0, 1e16 + 2.0),
            birth_hazard = QuadraticRampHazard(; b = 1.0, r = 0.0, w = 1.0, optimum = ramp_hold_optimum()),
            offspring_mark = (p, q, s, t, d) -> nothing,
            actions = [act_x04],
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        @test solve(prob_x04q, MarkedScanSolver()).n_events == 2
        @test solve(prob_x04q, MarkedHeapSolver()).n_events == 2
        prob_x04bad = MarkedPopulationProblem(
            initial_individuals = IndividualRecord{LineageKey, Float64}[],
            tspan = (0.0, 1e16 + 2.0),
            birth_hazard = (p, s, a, b) -> b - a,
            offspring_mark = (p, q, s, t, d) -> nothing,
            actions = [act_x04],
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        @test !supports(prob_x04bad, MarkedScanSolver()).supported

        # X05: Integrated callback receives compensated exact endpoint 0.21 on (0.05, 0.21)
        prob_x05 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.05, 0.21),
            birth_hazard = (p, s, a, b) -> max(0.0, b - max(a, prevfloat(0.21))) / eps(0.21),
            offspring_mark = (p, q, s, t, d) -> nothing,
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        @test solve(prob_x05, MarkedScanSolver()).n_events == 1
        @test solve(prob_x05, MarkedHeapSolver()).n_events == 1

        # X11: Redundant knot in GeneralClock AND default :all no-op actions in SeparableClock preserve exact endpoint birth
        prob_x11g = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(B1),
            offspring_mark = (p, q, s, t, d) -> nothing,
            hazard_knots_fn = e -> (0.07,),
            noise = noise1,
            clock_structure = GeneralClock(),
        )
        @test solve(prob_x11g, MarkedScanSolver()).n_events == 1

        prob_x11s = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, B1),
            birth_rate = ConstantBirthRate(1.0),
            offspring_mark = (p, q, s, t, d) -> nothing,
            actions = [MarkedAction(i / 10, c -> nothing) for i in 1:7],
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        @test solve(prob_x11s, MarkedScanSolver()).n_events == 1
        @test solve(prob_x11s, MarkedHeapSolver()).n_events == 1

        # X12: Frozen simultaneous batch excludes newly scheduled future opportunities AND stays symmetric in GeneralClock
        prob_x12a = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 2.0),
            birth_rate = ConstantBirthRate(1.0),
            offspring_mark = (p, q, s, t, d) -> nothing,
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        @test solve(prob_x12a, MarkedScanSolver(; tie_tol = 1.0)).n_events == 3
        @test solve(prob_x12a, MarkedHeapSolver(; tie_tol = 1.0)).n_events == 3

        prob_x12g = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, B1 / 0.99), founder_individual(2, B2)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> s.n_alive == 2 ? Float64(p.mark) : 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = noise1,
            clock_structure = GeneralClock(),
        )
        @test solve(prob_x12g, MarkedScanSolver(; tie_tol = 0.02)).n_events == 2

        # X15: Terminal action clearing env does NOT invoke crowding_rate on zero-duration terminal instant
        prob_x15 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> nothing,
            environment = 0.0,
            crowding_rate = (s, t) -> Float64(s.environment),
            actions = [MarkedAction(1.0, c -> set_environment!(c, nothing))],
            clock_structure = SeparableClock(),
        )
        @test solve(prob_x15, MarkedScanSolver()).retcode == SciMLBase.ReturnCode.Success
        @test solve(prob_x15, MarkedHeapSolver()).retcode == SciMLBase.ReturnCode.Success

        # X16: FMA scalar saveat grid preserves exact -1.0 on (-1e16, 1.0) with step 3333333333333333.0
        @test Sellke.Experimental._resolve_saveat(3333333333333333.0, -1e16, 1.0) ==
              [-1e16, -6666666666666667.0, -3333333333333334.0, -1.0, 1.0]

        # X17: MaxIters at completed t_reached_complete == true flushes pending post_action census at t_reached
        prob_x17 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 2.0),
            birth_rate = ConstantBirthRate(1.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        sx17_s = solve(prob_x17, MarkedScanSolver(; max_events = 1); saveat = [0.0, B1, 2.0], census_timing = :post_action)
        sx17_h = solve(prob_x17, MarkedHeapSolver(; max_events = 1); saveat = [0.0, B1, 2.0], census_timing = :post_action)
        @test sx17_s.retcode == SciMLBase.ReturnCode.MaxIters && sx17_s.t_reached_complete && sx17_s.t == [0.0, B1] && sx17_s.n == [1, 2]
        @test sx17_h.retcode == SciMLBase.ReturnCode.MaxIters && sx17_h.t_reached_complete && sx17_h.t == [0.0, B1] && sx17_h.n == [1, 2]

        # X18 & X19: Integrated birth_hazard receives detached rec AND offspring_mark env mutation cannot corrupt next scheduling
        prob_x18 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_hazard = (p, s, a, b) -> (p.alive = false; b - a),
            offspring_mark = (p, q, s, t, d) -> nothing,
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        @test solve(prob_x18, MarkedScanSolver()).individuals[1].alive == true
        @test solve(prob_x18, MarkedHeapSolver()).individuals[1].alive == true

        prob_x19 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 2.0),
            environment = [1.0],
            birth_hazard = (p, s, a, b) -> s.environment[1] * (b - a),
            offspring_mark = (p, q, s, t, d) -> (s.environment[1] = 0.0; nothing),
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        @test solve(prob_x19, MarkedScanSolver()).n_events == 3
        @test solve(prob_x19, MarkedHeapSolver()).n_events == 3

        # X20: Abstract integer ID type rejected by supports()
        r_abs_id = IndividualRecord{Integer, Float64}(1, founder_lineage_key(1), nothing, nothing, 0.0, 0.0, 0, true, nothing)
        prob_x20 = MarkedPopulationProblem(
            initial_individuals = [r_abs_id],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(1.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
        )
        @test !supports(prob_x20, MarkedScanSolver()).supported
        @test !supports(prob_x20, MarkedHeapSolver()).supported

        # Y21: Genuine heap compaction trigger (186 founders populate birth_heap & intr_heap; 185 die rapidly so length(birth_heap) > max(128, 4*n_alive))
        prob_comp = MarkedPopulationProblem(
            initial_individuals = [founder_individual(i, i == 186 ? 0.0 : 100.0) for i in 1:186],
            tspan = (0.0, 1.0),
            birth_rate = (r, s, t) -> draw_exp(noise1, LANE_MARK_BIRTH, r.lineage, 1) * (r.mark == 0.0 ? 2.0 : 1.0),
            offspring_mark = (p, q, s, t, d) -> nothing,
            intrinsic_hazard = (z, a, b, e) -> z * (b - a),
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        sc_s = solve(prob_comp, MarkedScanSolver(); save_events = true)
        sc_h = solve(prob_comp, MarkedHeapSolver(); save_events = true)
        # Independent oracle: founders 1..185 die at E_i/100 < 0.064 < 1.0 (0 births); founder 186 has 1st birth at 0.5 and 2nd > 2.25
        @test sc_s.n_events == 186 && sc_h.n_events == 186
        @test sc_s.n[end] == 1 && sc_h.n[end] == 1
        @test sc_s.individuals[1].birth_count == 1 && sc_h.individuals[1].birth_count == 1
        @test [e.time for e in sc_s.events] == [e.time for e in sc_h.events]
        @test [e.kind for e in sc_s.events] == [e.kind for e in sc_h.events]

        prob_def_gc = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> s.n_alive == 1 ? 1.0 : 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = noise1,
        )
        @test prob_def_gc.clock_structure isa GeneralClock
        @test solve(prob_def_gc).n_events == solve(prob_def_gc, MarkedScanSolver()).n_events

        env_hist = [1.0]
        prob_env_iso = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            environment = env_hist,
            census_fn = st -> st.environment,
            actions = [MarkedAction(0.5, c -> (c.environment[1] = 2.0))],
            noise = noise1,
        )
        s_eiso = solve(prob_env_iso, MarkedHeapSolver(); saveat = [0.0, 0.5, 1.0], census_timing = :post_action)
        @test env_hist == [1.0] && s_eiso.census[1] == [1.0] && s_eiso.census[2] == [2.0] && s_eiso.census[3] == [2.0]

        # W10: Huge pre-introduction crowding exposure C = 5e19 does NOT kill newly introduced founder 2
        prob_w10 = MarkedPopulationProblem(
            initial_individuals = IndividualRecord{LineageKey, Float64}[],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            crowding_rate = (s, t) -> s.n_alive == 0 ? 1e20 : 0.0,
            actions = [MarkedAction(0.5, c -> introduce!(c, 0.0; founder_id = 2); can_introduce = true)],
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        @test solve(prob_w10, MarkedScanSolver()).n[end] == 1
        @test solve(prob_w10, MarkedHeapSolver()).n[end] == 1

        # W11: Tied intro -> cull -> intro at 0.1 never duplicates heap birth entries
        prob_w11 = MarkedPopulationProblem(
            initial_individuals = IndividualRecord{LineageKey, Float64}[],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(B3 / 0.8),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            actions = [
                MarkedAction(0.1, c -> introduce!(c, 0.0; founder_id = 2); invalidates = :none, can_introduce = true),
                MarkedAction(0.1, c -> cull!(c, _ -> true); invalidates = :none),
                MarkedAction(0.1, c -> introduce!(c, 0.0; founder_id = 3); invalidates = :none, can_introduce = true),
            ],
            noise = noise1,
        )
        sw11_s = solve(prob_w11, MarkedScanSolver(); save_events = true)
        sw11_h = solve(prob_w11, MarkedHeapSolver(); save_events = true)
        @test count(e -> e.kind === :birth, sw11_s.events) == 1
        @test count(e -> e.kind === :birth, sw11_h.events) == 1
        @test sw11_s.n[end] == sw11_h.n[end] == 2

        # W12: Zero-tolerance crowding tie selects identical biological winner (Founder 1) in Scan & Heap
        prob_w12 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0), founder_individual(2, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            crowding_integral = (s, a, b) -> 1e18 * max(0.0, b - max(a, 0.5)),
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        sw12_s = solve(prob_w12, MarkedScanSolver(); save_events = true)
        sw12_h = solve(prob_w12, MarkedHeapSolver(); save_events = true)
        @test [e.subject_id for e in sw12_s.events] == [founder_lineage_key(1), founder_lineage_key(2)]
        @test [e.subject_id for e in sw12_h.events] == [founder_lineage_key(1), founder_lineage_key(2)]

        # W13: Positive tie_tol = 1e-20 never drops the sole crowding death in Heap
        prob_w13 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(2, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            crowding_rate = (s, t) -> 5.3,
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        sw13_s = solve(prob_w13, MarkedScanSolver(; tie_tol = 1e-20); save_events = true)
        sw13_h = solve(prob_w13, MarkedHeapSolver(; tie_tol = 1e-20); save_events = true)
        @test sw13_s.n_events == 1 && sw13_h.n_events == 1
        @test sw13_s.n[end] == 0 && sw13_h.n[end] == 0

        # W14 & V15 (non-vacuous!): Persistent anchored simultaneous batch is symmetric across lineage orderings
        for (r1, r2) in ((B1, B2 / 0.99), (B1 / 0.99, B2))
            prob_w14 = MarkedPopulationProblem(
                initial_individuals = [founder_individual(1, r1), founder_individual(2, r2)],
                tspan = (0.0, 1.0),
                birth_rate = (p, s, t) -> Float64(p.mark),
                offspring_mark = (p, q, s, t, d) -> 0.0,
                noise = noise1,
                clock_structure = SeparableClock(),
            )
            sw14_s = solve(prob_w14, MarkedScanSolver(; tie_tol = 0.02); save_events = true)
            sw14_h = solve(prob_w14, MarkedHeapSolver(; tie_tol = 0.02); save_events = true)
            ts_s = [e.time for e in sw14_s.events]
            ts_h = [e.time for e in sw14_h.events]
            @test length(ts_s) == 2 && length(ts_h) == 2
            @test ts_s == [0.99, 0.99] && ts_h == [0.99, 0.99]
            @test [e.subject_id for e in sw14_s.events] == [e.subject_id for e in sw14_h.events]
        end

        # W15: Zero-duration environments (knot lookup at t0 action, terminal action at t1, zero-length t0==t1)
        prob_w15a = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            environment = nothing,
            hazard_knots_fn = e -> e.knots,
            actions = [MarkedAction(0.0, c -> set_environment!(c, (knots = Float64[],)))],
            clock_structure = SeparableClock(),
        )
        @test solve(prob_w15a, MarkedScanSolver()).retcode == SciMLBase.ReturnCode.Success
        @test solve(prob_w15a, MarkedHeapSolver()).retcode == SciMLBase.ReturnCode.Success

        env_q = (b = 0.5, r = 0.2, w = 2.0, optimum = ramp_hold_optimum(), knots = Float64[])
        prob_w15b = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            intrinsic_hazard = QuadraticRampHazard(; b = 0.5, r = 0.2, w = 2.0, optimum = nothing),
            environment = env_q,
            hazard_knots_fn = e -> e.knots,
            actions = [MarkedAction(1.0, c -> set_environment!(c, nothing))],
            clock_structure = SeparableClock(),
        )
        @test solve(prob_w15b, MarkedScanSolver()).retcode == SciMLBase.ReturnCode.Success
        @test solve(prob_w15b, MarkedHeapSolver()).retcode == SciMLBase.ReturnCode.Success

        prob_w15c = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (1.0, 1.0),
            birth_rate = (p, s, t) -> Float64(s.environment),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            environment = nothing,
            clock_structure = SeparableClock(),
        )
        @test solve(prob_w15c, MarkedScanSolver()).n == [1]
        @test solve(prob_w15c, MarkedHeapSolver()).n == [1]

        # W16 & F17: Scalar saveat preserves all representable points across tiny, huge, and nextfloat grids
        @test Sellke.Experimental._resolve_saveat(2.0, 1e16, 1e16 + 8.0) == [1e16, 1e16 + 2.0, 1e16 + 4.0, 1e16 + 6.0, 1e16 + 8.0]
        @test Sellke.Experimental._resolve_saveat(1.0, 0.0, nextfloat(1.0)) == [0.0, 1.0, nextfloat(1.0)]
        @test length(Sellke.Experimental._resolve_saveat(0.25, 1e12, 1e12 + 2.0)) == 9
        @test length(Sellke.Experimental._resolve_saveat(1e-15, 0.0, 2.25e-15)) == 4

        # W17: supports validates QuadraticRampHazard on birth_hazard & crowding_integral too
        hq_noenv = QuadraticRampHazard(; b = 1.0, r = 0.0, w = 1.0, optimum = nothing)
        p_w17b = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_hazard = hq_noenv,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            environment = nothing,
        )
        p_w17c = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            crowding_integral = hq_noenv,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            environment = nothing,
        )
        @test !supports(p_w17b, MarkedHeapSolver()).supported
        @test !supports(p_w17c, MarkedHeapSolver()).supported

        # W18: BigInt IDs work without MethodError on typemax; birth_count == typemax(Int) throws OverflowError
        r_big = IndividualRecord(big(1), founder_lineage_key(1), 0.0; birth_time = 0.0, alive = true)
        p_big = MarkedPopulationProblem(
            initial_individuals = [r_big],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(1.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = noise1,
        )
        @test length(solve(p_big, MarkedHeapSolver()).individuals) == 2
        @test length(solve(p_big, MarkedScanSolver()).individuals) == 2

        r_maxbc = IndividualRecord(1, founder_lineage_key(1), 0.0; birth_time = 0.0, birth_count = typemax(Int), alive = true)
        p_maxbc = MarkedPopulationProblem(
            initial_individuals = [r_maxbc],
            tspan = (0.0, 10.0),
            birth_rate = ConstantBirthRate(5.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = noise1,
        )
        @test_throws OverflowError solve(p_maxbc, MarkedHeapSolver())
        @test_throws OverflowError solve(p_maxbc, MarkedScanSolver())

        # W19: LineageKey(0, 0) does NOT fabricate founder path (0, Int[])
        r_zkey = IndividualRecord(1, LineageKey(UInt64(0), UInt64(0)), 0.0; birth_time = 0.0, alive = true)
        p_zkey = MarkedPopulationProblem(
            initial_individuals = [r_zkey],
            tspan = (0.0, 0.5),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
        )
        @test solve(p_zkey, MarkedHeapSolver(); track_lineage_paths = true).individuals[1].lineage_path === nothing

        # W20–W22: Pre-event birth_count == 0 in offspring_mark; mate_selector mutation isolated from offspring_mark;
        # cull predicate mutation cannot corrupt authoritative living state
        p_w20 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(1.0),
            offspring_mark = (p, m, s, t, d) -> Float64(s.individuals[1].birth_count),
            noise = noise1,
        )
        sw20_s = solve(p_w20, MarkedScanSolver(); save_events = true)
        sw20_h = solve(p_w20, MarkedHeapSolver(); save_events = true)
        @test sw20_s.events[1].mark == 0.0 && sw20_h.events[1].mark == 0.0

        p_w21 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 1.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(1.0),
            mate_selector = (p, l, s, t, d) -> (l[1].mark = 99.0; l[1]),
            offspring_mark = (p, m, s, t, d) -> s.individuals[1].mark,
            noise = noise1,
        )
        sw21_s = solve(p_w21, MarkedScanSolver(); save_events = true)
        sw21_h = solve(p_w21, MarkedHeapSolver(); save_events = true)
        @test length(sw21_s.events) >= 1 && sw21_s.events[1].mark == 1.0 && sw21_h.events[1].mark == 1.0

        p_w22 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 1.0)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, m, s, t, d) -> 0.0,
            actions = [MarkedAction(0.2, c -> cull!(c, r -> (r.alive = false; false)))],
        )
        sw22_h = solve(p_w22, MarkedHeapSolver())
        @test sw22_h.n[end] == 1 && sw22_h.individuals[1].alive == true

        # W23: Unrelated preceding no-op action with distinct id does NOT perturb automatic introduction key
        p_w23a = MarkedPopulationProblem(
            initial_individuals = IndividualRecord{LineageKey, Float64}[],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(1.0),
            offspring_mark = (p, m, s, t, d) -> 0.0,
            actions = [MarkedAction(0.5, c -> introduce!(c, 0.0); id = :seed, can_introduce = true)],
            noise = noise1,
        )
        p_w23b = MarkedPopulationProblem(
            initial_individuals = IndividualRecord{LineageKey, Float64}[],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(1.0),
            offspring_mark = (p, m, s, t, d) -> 0.0,
            actions = [
                MarkedAction(0.1, c -> nothing; id = :noop, invalidates = :none),
                MarkedAction(0.5, c -> introduce!(c, 0.0); id = :seed, can_introduce = true),
            ],
            noise = noise1,
        )
        sw23a = solve(p_w23a, MarkedHeapSolver(); save_events = true)
        sw23b = solve(p_w23b, MarkedHeapSolver(); save_events = true)
        @test sw23a.individuals[1].lineage == sw23b.individuals[1].lineage
        @test sw23a.n_events == sw23b.n_events

        # Restored F10 / F11 / F18 / F20 direct regressions (W33)
        prob_zero = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 1.0)],
            tspan = (1e16, 1e16),
            birth_rate = ConstantBirthRate(1.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = noise1,
        )
        @test solve(prob_zero, MarkedScanSolver()).n_events == 0
        @test solve(prob_zero, MarkedHeapSolver()).n_events == 0

        prob_1e16 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(i, 0.0) for i in 1:2],
            tspan = (1e16, 1e16 + 4.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            crowding_rate = LinearCrowdingRate(0.5),
            noise = noise1,
        )
        s16_s = solve(prob_1e16, MarkedScanSolver(); save_events = true)
        s16_h = solve(prob_1e16, MarkedHeapSolver(); save_events = true)
        @test [e.subject_id for e in s16_s.events] == [e.subject_id for e in s16_h.events]
        @test s16_s.events[1].subject_id == founder_lineage_key(2)
    end

    @testset "F21–F29, V24–V28, V37 & W24–W27, W32: Pedigree validation, deep chains & MaxIters" begin
        noise1 = SellkeNoise(1, 1)
        B1 = draw_exp(noise1, LANE_MARK_BIRTH, founder_lineage_key(1), 1)
        B2 = draw_exp(noise1, LANE_MARK_BIRTH, founder_lineage_key(2), 1)

        # W32: Malformed biparental rule X:p --> X:p + X:(p, p) throws ArgumentError (not BoundsError!)
        @test_throws ArgumentError begin
            @marked_rules begin
                1.0, X:p --> X:p + X:(p, p)
            end
        end
        @test_throws ArgumentError begin
            @marked_rules begin
                1.0, X:p + X:q --> X:p + X:q + X:(p, p)
            end
        end

        # V25 (non-vacuous: assert >= 1 birth occurred and every child got true mark 0.0, W33)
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
            noise = noise1,
        )
        sf_h = solve(prob_forge, MarkedHeapSolver(); save_events = true)
        births_f = [e for e in sf_h.events if e.kind === :birth]
        @test !isempty(births_f) && all(e -> e.mark == 0.0, births_f)

        # W24: Dangling parent rejected BOTH with save_events=false AND save_events=true
        r_orphan = IndividualRecord(2, child_lineage_key(founder_lineage_key(1), 1), 0.0;
                                    parent1 = 1, birth_time = 0.0, alive = true)
        prob_w24 = MarkedPopulationProblem(
            initial_individuals = [r_orphan],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            actions = [MarkedAction(0.1, c -> cull!(c, _ -> true))],
        )
        s24_noev = solve(prob_w24, MarkedHeapSolver(); save_pedigree = true, save_events = false)
        s24_ev   = solve(prob_w24, MarkedHeapSolver(); save_pedigree = true, save_events = true)
        @test_throws ArgumentError pedigree_summary(s24_noev)
        @test_throws ArgumentError pedigree_summary(s24_ev)
        @test_throws ArgumentError to_newick(s24_ev)

        # W25: parent1 === nothing && parent2 !== nothing rejected; child born before parent rejected
        @test_throws ArgumentError IndividualRecord(2, founder_lineage_key(2), 0.0; parent1 = nothing, parent2 = 1)
        f_p = IndividualRecord(1, founder_lineage_key(1), 0.0; birth_time = 0.0, alive = true)
        c_early = IndividualRecord(2, child_lineage_key(founder_lineage_key(1), 1), 0.0;
                                   parent1 = 1, birth_time = -1.0, alive = true)
        sol_chron = MarkedPopulationSolution{Int, Float64, Int}(
            [0.0, 1.0], [2, 2], [2, 2], nothing, [f_p, c_early], nothing,
            SciMLBase.ReturnCode.Success, nothing, 0, :lineage_keyed, (0.0, 1.0), [f_p, c_early],
        )
        @test_throws ArgumentError pedigree_summary(sol_chron)
        @test_throws ArgumentError to_newick(sol_chron)

        # W26: Empty reconstructed pedigree still enforces t_end > t_reached and missing historical lifecycle guards
        prob_w26 = MarkedPopulationProblem(
            initial_individuals = IndividualRecord{LineageKey, Float64}[],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            actions = [
                MarkedAction(0.1, c -> introduce!(c, 0.0); can_introduce = true),
                MarkedAction(0.8, c -> cull!(c, _ -> true)),
            ],
        )
        s26_none = solve(prob_w26, MarkedHeapSolver(); save_pedigree = false, save_events = false)
        @test_throws ArgumentError to_newick(s26_none; t_end = 0.5, extant_only = true)
        @test_throws ArgumentError to_newick(s26_none; t_end = 2.0)
        s26_ped = solve(prob_w26, MarkedHeapSolver(); save_pedigree = true, save_events = false)
        @test occursin("ind_1:0.4", to_newick(s26_ped; t_end = 0.5, extant_only = true))

        # W27: Interrupted simultaneous batch at t = 1.0 with max_events = 1 sets t_reached_complete == false
        prob_w27 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, B1), founder_individual(2, B2)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> Float64(p.mark),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        sw27_s = solve(prob_w27, MarkedScanSolver(; max_events = 1); save_pedigree = true)
        sw27_h = solve(prob_w27, MarkedHeapSolver(; max_events = 1); save_pedigree = true)
        @test sw27_s.retcode == SciMLBase.ReturnCode.MaxIters && !sw27_s.t_reached_complete
        @test sw27_h.retcode == SciMLBase.ReturnCode.MaxIters && !sw27_h.t_reached_complete
        @test_throws ArgumentError to_newick(sw27_s; t_end = 1.0)
        @test_throws ArgumentError to_newick(sw27_h; t_end = 1.0)

        # X14: Historical to_newick(s; t_end=1e16, extant_only=true) excludes children born after 1e16 whose Float64 birth_time rounded to 1e16
        prob_x14 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 1.0; birth_time = 1e16)],
            tspan = (1e16, 1e16 + 2.0),
            birth_rate = (p, s, t) -> Float64(p.mark),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = noise1,
            clock_structure = SeparableClock(),
        )
        sx14_s = solve(prob_x14, MarkedScanSolver(); save_pedigree = true, save_events = true, census_timing = :post_action)
        sx14_h = solve(prob_x14, MarkedHeapSolver(); save_pedigree = true, save_events = true, census_timing = :post_action)
        @test sx14_s.n == [1, 4] && sx14_h.n == [1, 4]
        @test to_newick(sx14_s; t_end = 1e16, extant_only = true) == "(ind_1:0.0);"
        @test to_newick(sx14_h; t_end = 1e16, extant_only = true) == "(ind_1:0.0);"

        # X21: Removal-created placeholder with birth_authoritative == false rejected by to_newick
        ev_x21 = EventRecord{Int, Float64}(0.9, :cull, 1, nothing, nothing, 0, 2, 1, :cull, 0.0)
        rc_x21 = IndividualRecord(2, founder_lineage_key(2), 0.0; parent1 = 1, birth_time = 0.3)
        sol_x21 = MarkedPopulationSolution{Int, Float64, Int}(
            [0.0, 1.0], [2, 1], [2, 1], [ev_x21], [rc_x21], nothing,
            SciMLBase.ReturnCode.Success, nothing, 1, :lineage_keyed,
        )
        @test_throws ArgumentError to_newick(sol_x21; t_end = 0.1, extant_only = true)

        # X22: Initially dead founder (alive=false at t0) with unknown death date rejected by to_newick
        prob_x22 = MarkedPopulationProblem(
            initial_individuals = [IndividualRecord(1, founder_lineage_key(1), 0.0; alive = false)],
            tspan = (0.0, 1.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
        )
        sx22 = solve(prob_x22, MarkedHeapSolver(); save_pedigree = true)
        @test sx22.n == [0, 0]
        @test_throws ArgumentError to_newick(sx22)

        # Restored F28 + Y21: Deep 25,000-node extant clonal chain succeeds without StackOverflowError AND matches exact 25,000-tip multiset
        N_deep = 25_000
        deep_inds = Vector{IndividualRecord{Int, Float64}}(undef, N_deep)
        k_cur = founder_lineage_key(1)
        deep_inds[1] = IndividualRecord(1, k_cur, 0.0; birth_time = 0.0, alive = true)
        for j in 2:N_deep
            k_cur = child_lineage_key(k_cur, 1)
            deep_inds[j] = IndividualRecord(j, k_cur, 0.0; parent1 = j - 1, birth_time = Float64(j - 1) / N_deep, alive = true)
        end
        sol_deep = MarkedPopulationSolution{Int, Float64, Int}(
            [0.0, 2.0], [1, N_deep], [1, N_deep], nothing, deep_inds, nothing,
            SciMLBase.ReturnCode.Success, nothing, N_deep - 1, :lineage_keyed, (0.0, 2.0), [deep_inds[1]],
        )
        nwk_deep = to_newick(sol_deep; extant_only = true)
        deep_label_vec = [m.captures[1] for m in eachmatch(r"(ind_\d+):", nwk_deep)]
        @test endswith(nwk_deep, ";") && count(==('('), nwk_deep) == count(==(')'), nwk_deep)
        @test length(deep_label_vec) == N_deep && Set(deep_label_vec) == Set("ind_$j" for j in 1:N_deep)
    end

    @testset "F32–F39, V30–V33, V38, W28–W31 & X13: Composition, stratify & TransmissionTree guards" begin
        # V38: Structural hashing for LineageAtom & LineageRule
        _, lr1 = parse_lineage_reaction(:(S + I:p --> I:p + E:p); rx_tag = :inf)
        _, lr2 = parse_lineage_reaction(:(S + I:p --> I:p + E:p); rx_tag = :inf)
        @test lr1 == lr2 && isequal(lr1, lr2) && hash(lr1) == hash(lr2) && haskey(Dict(lr1 => 42), lr2)

        # W28: Conflicting LineageRules on structurally identical Catalyst reactions rejected in BOTH orders
        c_uni = @sellke_component begin
            β, S + I:p --> I:p + E:p
        end
        c_bip = @sellke_component begin
            β, S:s + I:p --> I:p + E:(s, p)
        end
        @test_throws ArgumentError sellke_extend(c_uni, c_bip)
        @test_throws ArgumentError sellke_extend(c_bip, c_uni)

        # X13: Duplicate structurally identical reactions inside ONE component with conflicting rules rejected in BOTH orders
        c_dup_conflict = @sellke_component begin
            β, S + I:p --> I:p + E:p
            β, S:s + I:p --> I:p + E:(s, p)
        end
        @test_throws ArgumentError sellke_extend(c_dup_conflict, c_bip)
        @test_throws ArgumentError sellke_extend(c_bip, c_dup_conflict)

        # X24: Identical LineageRules deduplicate to 1-to-1 reaction-linked rule + distinct component stratify linkage
        c_uni2 = @sellke_component begin
            β, S + I:p --> I:p + E:p
        end
        m_same = complete(sellke_extend(c_uni, c_uni2))
        lrs_same = get_lineage_rules(m_same)
        @test length(lrs_same) == 1
        rx_tags_same = [Sellke._rx_sellke_tag(rx) for rx in Catalyst.reactions(m_same)]
        @test length(rx_tags_same) == 1 && rx_tags_same[1] !== nothing && haskey(lrs_same, rx_tags_same[1])

        c_prog = @sellke_component begin
            σ, E:p --> I:p
            γ, I:p --> R:p
        end
        m_comp = complete(sellke_extend(c_uni, c_prog))
        strat_comp = stratify(m_comp, :age => [:y, :o]; mixing = :all)
        lrs_strat = get_lineage_rules(strat_comp)
        @test count(lr -> lr.role === :transmission, values(lrs_strat)) == 4
        strat_rx_tags = Set(filter(!isnothing, [Sellke._rx_sellke_tag(rx) for rx in Catalyst.reactions(strat_comp)]))
        @test all(tg -> tg in strat_rx_tags, keys(lrs_strat))

        # W29: Net-entry biparental & catalyst-swap reactions rejected by TransmissionTree
        rn_w29a = @sellke_network begin
            β, I:p + M:q --> I:p + M:q + I:(p, q), [sellke_role = :birth]
            γ, I --> R
            μ, M --> ∅
        end
        p_w29a = SellkeProblem(rn_w29a, [:I => 2, :M => 1, :R => 0], (0.0, 0.8),
                               [:β => 5.0, :γ => 0.1, :μ => 0.1]; noise = SellkeNoise(1, 1))
        s_w29a = @test_logs (:warn, r"net-entry reaction") solve(p_w29a, SellkeIndividual(); save_transmission_tree = true)
        @test s_w29a.transmission_tree === nothing

        rn_w29b = @sellke_network begin
            β, I:p + M:q --> M:p + I:q + E:p, [sellke_role = :birth]
            δ, E:p --> I:p
            γ, I --> R
            μ, M --> ∅
        end
        p_w29b = SellkeProblem(rn_w29b, [:E => 0, :I => 2, :M => 1, :R => 0], (0.0, 0.8),
                               [:β => 5.0, :δ => 2.0, :γ => 0.1, :μ => 0.1]; noise = SellkeNoise(1, 1))
        s_w29b = @test_logs (:warn, r"net-entry reaction") solve(p_w29b, SellkeIndividual(); save_transmission_tree = true)
        @test s_w29b.transmission_tree === nothing

        # W30: Autonomous removal transition `E:p --> I` inside infectious subsystem rejected by TransmissionTree
        rn_w30 = @sellke_network begin
            β, S + I:p --> I:p + E:p
            δ, E:p --> I
            γ, I --> R
        end
        p_w30 = SellkeProblem(rn_w30, [:S => 5, :I => 1, :E => 3, :R => 0], (0.0, 0.5),
                              [:β => 1.0, :δ => 10.0, :γ => 0.1]; noise = SellkeNoise(1, 1))
        s_w30 = @test_logs (:warn, r"autonomous transition") solve(p_w30, SellkeIndividual(); save_transmission_tree = true)
        @test s_w30.transmission_tree === nothing

        # W31: Explicit source-removal `S:s + I:p --> I:p + I:p` accepted cleanly by TransmissionTree
        rn_w31 = @sellke_network begin
            β, S:s + I:p --> I:p + I:p
            γ, I --> R
        end
        p_w31 = SellkeProblem(rn_w31, [:S => 20, :I => 2, :R => 0], (0.0, 5.0),
                              [:β => 0.05, :γ => 0.2]; noise = SellkeNoise(1, 1))
        s_w31 = solve(p_w31, SellkeIndividual(); save_transmission_tree = true)
        @test s_w31.transmission_tree !== nothing
        @test any(>(0), s_w31.transmission_tree.infector)

        # W33 / F35: Indexed @for verifies exact substituted lineage tags (:child, :adult)
        rn_symfor = @sellke_network begin
            @for g in (:child, :adult) begin
                β, S[g] + I[g]:g --> I[g]:g + I[g]:g
                γ, I[g]:g --> R[g]:g
            end
        end
        lrs_sf = collect(values(get_lineage_rules(rn_symfor)))
        @test length(lrs_sf) == 4
        lr_ch = first(lr for lr in lrs_sf if lr.donor_species == :I_child)
        lr_ad = first(lr for lr in lrs_sf if lr.donor_species == :I_adult)
        @test lr_ch.resources == [:S_child] && lr_ch.offspring[1].first == [:child] && lr_ch.offspring[1].second == LineageAtom(:I_child, [:child])
        @test lr_ad.resources == [:S_adult] && lr_ad.offspring[1].first == [:adult] && lr_ad.offspring[1].second == LineageAtom(:I_adult, [:adult])
    end

    @testset "Pass 4 Audit Regressions (Y01–Y20)" begin
        noise_y = SellkeNoise(1, 1)
        B_y(i = 1, j = 1) = draw_exp(noise_y, LANE_MARK_BIRTH, founder_lineage_key(i), j)
        D_y = draw_exp(noise_y, LANE_MARK_DEATH_INTRINSIC, founder_lineage_key(1), 1)
        C_y = draw_exp(noise_y, LANE_MARK_DEATH_CROWDING, founder_lineage_key(1), 1)
        Q_y(opt = ramp_hold_optimum(), b = 0.0, w = 1.0) = QuadraticRampHazard(b = b, r = 0.0, w = w, optimum = opt)

        # Y01: Scalar saveat with sub-ULP dt terminates immediately via BigInt jump without Int overflow
        @test Sellke.Experimental._resolve_saveat(1e-20, 1e16, 1e16 + 2.0) == [1e16, 1e16 + 2.0]
        @test Sellke.Experimental._resolve_saveat(1e-20, 1e16, 1e16 + 6.0) == [1e16, 1e16 + 2.0, 1e16 + 4.0, 1e16 + 6.0]

        # Y02: Relative fast path preserves sub-ULP event ordering on ordinary span (1.0, 3.0)
        p_y02 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (1.0, 3.0),
            birth_hazard = Q_y(ramp_hold_optimum(), 1e60),
            intrinsic_hazard = ConstantHazard(1e50),
            offspring_mark = (args...) -> 0.0,
            clock_structure = SeparableClock(),
            noise = noise_y,
        )
        s_y02_s = solve(p_y02, MarkedScanSolver(max_events = 1); save_events = true)
        s_y02_h = solve(p_y02, MarkedHeapSolver(max_events = 1); save_events = true)
        @test s_y02_s.events[1].kind === :birth && s_y02_h.events[1].kind === :birth

        # Y03: Extreme cubic slope (speed=1e150) converges accurately in relative inversion (birth u_b ~ 1.64e-100 < death u_d ~ 1.60e-50)
        o_y03 = ramp_hold_optimum(initial = 1.0, speed = 1e150, t0 = 1e16)
        p_y03 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (1e16, 1e16 + 2.0),
            birth_hazard = Q_y(o_y03),
            intrinsic_hazard = ConstantHazard(1e50),
            offspring_mark = (args...) -> 0.0,
            clock_structure = SeparableClock(),
            noise = noise_y,
        )
        s_y03_s = solve(p_y03, MarkedScanSolver(max_events = 1); save_events = true)
        s_y03_h = solve(p_y03, MarkedHeapSolver(max_events = 1); save_events = true)
        @test s_y03_s.events[1].kind === :birth && s_y03_h.events[1].kind === :birth

        # Y04: Positive newborn waits below 106-bit dd resolution trigger local BigFloat sub-rebase and preserve birth-before-death
        p_y04 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> p.mark == 0.0 ? 1.1 : 1e60,
            offspring_mark = (args...) -> 1.0,
            intrinsic_hazard = QuadraticRampHazard(b = 0.0, r = 0.0, w = 1.0, optimum = ramp_hold_optimum(), trait_of = x -> x * 1e25),
            clock_structure = SeparableClock(),
            noise = noise_y,
        )
        s_y04_s = solve(p_y04, MarkedScanSolver(max_events = 2); save_events = true)
        s_y04_h = solve(p_y04, MarkedHeapSolver(max_events = 2); save_events = true)
        @test [e.kind for e in s_y04_s.events] == [:birth, :birth]
        @test [e.kind for e in s_y04_h.events] == [:birth, :birth]
        # Same for GeneralClock!
        p_y04_g = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> p.mark == 0.0 ? 1.1 : 1e60,
            offspring_mark = (args...) -> 1.0,
            intrinsic_hazard = QuadraticRampHazard(b = 0.0, r = 0.0, w = 1.0, optimum = ramp_hold_optimum(), trait_of = x -> x * 1e25),
            clock_structure = GeneralClock(),
            noise = noise_y,
        )
        s_y04_g = solve(p_y04_g, MarkedScanSolver(max_events = 2); save_events = true)
        @test [e.kind for e in s_y04_g.events] == [:birth, :birth]

        # Y05 / Z15: Heap compaction during frozen tie batch never resurrects captured birth opportunity,
        # AND verify frozen batch truly captured all 185 deaths + 1 rejected birth at t_min_expected in canonical order
        t_min_y05 = minimum(draw_exp(noise_y, LANE_MARK_DEATH_INTRINSIC, founder_lineage_key(i), 1) / 100.0 for i in 1:185)
        for alg_y05 in (MarkedScanSolver(tie_tol = 0.6), MarkedHeapSolver(tie_tol = 0.6))
            cb_times = Float64[]
            p_y05 = MarkedPopulationProblem(
                initial_individuals = [founder_individual(i, i == 186 ? 0.0 : 100.0) for i in 1:186],
                tspan = (0.0, 1.0),
                birth_rate = (r, s, t) -> B_y(Int(r.lineage.lo)) * (r.mark == 0.0 ? 2.0 : 1.0),
                offspring_mark = (p1, p2, st, t, dr) -> (push!(cb_times, t); nothing),
                intrinsic_hazard = (z, a, b, e) -> z * (b - a),
                clock_structure = SeparableClock(),
                noise = noise_y,
            )
            s_y05 = solve(p_y05, alg_y05; save_events = true)
            @test s_y05.n_events == 186
            @test s_y05.individuals[1].birth_count == 1
            @test length(s_y05.events) == 185
            @test all(e -> e.kind === :death_intrinsic, s_y05.events)
            @test [e.subject_id for e in s_y05.events] == [founder_lineage_key(i) for i in 1:185]
            @test all(e -> isapprox(e.time, t_min_y05; rtol = 1e-14, atol = 1e-15), s_y05.events)
            @test length(unique(e.time for e in s_y05.events)) == 1
            @test length(cb_times) == 1 && isapprox(cb_times[1], t_min_y05; rtol = 1e-14, atol = 1e-15)
        end

        # Y06: Terminal action at t=1.0 preserves tied birth deadline in BOTH Scan and Heap
        p_y06a = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_hazard = Q_y(ramp_hold_optimum(), B_y()),
            offspring_mark = (args...) -> 0.0,
            actions = [MarkedAction(1.0, c -> nothing)],
            clock_structure = SeparableClock(),
            noise = noise_y,
        )
        s_y06a_s = solve(p_y06a, MarkedScanSolver(); save_events = true, census_timing = :post_action)
        s_y06a_h = solve(p_y06a, MarkedHeapSolver(); save_events = true, census_timing = :post_action)
        @test [e.kind for e in s_y06a_s.events] == [:action, :birth]
        @test [e.kind for e in s_y06a_h.events] == [:action, :birth]
        @test s_y06a_s.n == [1, 2] && s_y06a_h.n == [1, 2]

        p_y06b = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = (r, s, t) -> B_y(),
            offspring_mark = (args...) -> 0.0,
            actions = [MarkedAction(1.0, c -> nothing)],
            clock_structure = SeparableClock(),
            noise = noise_y,
        )
        s_y06b_s = solve(p_y06b, MarkedScanSolver(); save_events = true, census_timing = :post_action)
        s_y06b_h = solve(p_y06b, MarkedHeapSolver(); save_events = true, census_timing = :post_action)
        @test [e.kind for e in s_y06b_s.events] == [:action, :birth]
        @test [e.kind for e in s_y06b_h.events] == [:action, :birth]

        # Y07: Integrated residuals across redundant knots match exact knot-free results
        p_y07a = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_hazard = Q_y(ramp_hold_optimum(), B_y()),
            offspring_mark = (args...) -> nothing,
            hazard_knots_fn = e -> (0.01,),
            clock_structure = SeparableClock(),
            noise = noise_y,
        )
        @test solve(p_y07a, MarkedScanSolver()).n_events == 1
        @test solve(p_y07a, MarkedHeapSolver()).n_events == 1

        p_y07b = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            crowding_integral = ConstantHazard(C_y),
            offspring_mark = (args...) -> nothing,
            hazard_knots_fn = e -> (0.01,),
            clock_structure = SeparableClock(),
            noise = noise_y,
        )
        @test solve(p_y07b, MarkedScanSolver()).n_events == 1
        @test solve(p_y07b, MarkedHeapSolver()).n_events == 1

        p_y07c = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, C_y / 1.1),
            crowding_integral = ConstantHazard(1.1),
            offspring_mark = (args...) -> nothing,
            hazard_knots_fn = e -> (0.01,),
            clock_structure = SeparableClock(),
            noise = noise_y,
        )
        @test solve(p_y07c, MarkedScanSolver()).n_events == 0
        @test solve(p_y07c, MarkedHeapSolver()).n_events == 0

        p_y07d = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            intrinsic_hazard = ConstantHazard(D_y),
            offspring_mark = (args...) -> nothing,
            hazard_knots_fn = e -> (0.09,),
            clock_structure = GeneralClock(),
            noise = noise_y,
        )
        @test solve(p_y07d, MarkedScanSolver()).n_events == 1

        # Y08: User hazard knots included in supports() AND runtime validation for raw absolute-time callables
        p_y08 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(2, 0.0)],
            tspan = (0.0, 1e16 + 2.0),
            birth_hazard = (p, s, a, b) -> max(0.0, b - max(a, 1e16)),
            offspring_mark = (args...) -> nothing,
            hazard_knots_fn = e -> (1e16,),
            clock_structure = SeparableClock(),
            noise = noise_y,
        )
        @test !supports(p_y08, MarkedScanSolver()).supported
        @test !supports(p_y08, MarkedHeapSolver()).supported
        # Also runtime-rejected when a t0 action introduces the ill-resolved user knot dynamically
        p_y08_dyn = MarkedPopulationProblem(
            initial_individuals = [founder_individual(2, 0.0)],
            tspan = (0.0, 1e16 + 2.0),
            birth_hazard = (p, s, a, b) -> max(0.0, b - max(a, 1e16)),
            offspring_mark = (args...) -> nothing,
            environment = false,
            hazard_knots_fn = e -> e ? (1e16,) : (),
            actions = [MarkedAction(0.0, c -> set_environment!(c, true))],
            clock_structure = SeparableClock(),
            noise = noise_y,
        )
        @test_throws ArgumentError solve(p_y08_dyn, MarkedScanSolver())
        @test_throws ArgumentError solve(p_y08_dyn, MarkedHeapSolver())

        # Y09: Direct trait-relative displacement preserves exact integral & stationary crossing
        h_y09a = Q_y(ramp_hold_optimum(initial = 1.0, speed = 2.0^-54), 0.0, 2.0^-109)
        @test hazard_integral(h_y09a, 1.0, 1.0, 4.0, nothing) == 21.0
        @test invert_hazard(h_y09a, 1.0, 1.0, 4.0, 21.0, nothing) == (true, 4.0)
        h_y09b = Q_y(ramp_hold_optimum(initial = 1.0, speed = eps(1.0)), 0.0, eps(1.0)^2 / 2)
        @test invert_hazard(h_y09b, nextfloat(1.0, 3), 1.5, 3.0, 1.125, nothing) == (true, 3.0)

        # Y10: Adaptive precision prevents cancellation from inventing a crossing at 1e100 scale
        h_y10 = Q_y(ramp_hold_optimum(initial = -1e100, t0 = -1e100, speed = 1.0))
        hit_y10, val_y10 = invert_hazard(h_y10, 1.5, 1.0, 2.0, 0.1, nothing)
        @test !hit_y10 && isapprox(val_y10, 1 / 24; rtol = 1e-14)

        # Y11: Exact rational hold decomposition preserves unit displacement atop 1e100
        o_y11 = ramp_hold_optimum(initial = 1e100, speed = 1.0, stop = 1.0)
        @test o_y11.has_value_lo && o_y11.value_lo == [0.0, 1.0]
        @test hazard_integral(Q_y(o_y11), 1e100, 1.0, 2.0, nothing) == 0.5
        @test invert_hazard(Q_y(o_y11), 1e100, 1.0, 2.0, 0.5, nothing) == (true, 2.0)

        # Y12: Symmetric exact rational boundary check rejects insufficient exposure b=B/2, r=1e-100 on relative path
        h_y12 = QuadraticRampHazard(b = B_y() / 2, r = 1e-100, w = 1.0, optimum = ramp_hold_optimum())
        p_y12 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (1e16, 1e16 + 2.0),
            birth_hazard = h_y12,
            offspring_mark = (args...) -> nothing,
            clock_structure = SeparableClock(),
            noise = noise_y,
        )
        @test solve(p_y12, MarkedScanSolver()).n_events == 0
        @test solve(p_y12, MarkedHeapSolver()).n_events == 0

        # Y13: Compensated removal timestamp overrides rounded Float64 removal in to_newick
        p_y13 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0; birth_time = 1e16)],
            tspan = (1e16, 1e16 + 2.0),
            intrinsic_hazard = ConstantHazard(4.0),
            offspring_mark = (args...) -> nothing,
            clock_structure = SeparableClock(),
            noise = noise_y,
        )
        for alg in (MarkedScanSolver(), MarkedHeapSolver())
            s_y13 = solve(p_y13, alg; save_pedigree = true, census_timing = :post_action)
            @test s_y13.n == [1, 0]
            @test to_newick(s_y13; t_end = 1e16, extant_only = true) == "(ind_1:0.0);"
            nwk_full = to_newick(s_y13)
            m_bl = match(r"ind_1:([^):;]+)", nwk_full)
            @test m_bl !== nothing && isapprox(parse(Float64, m_bl.captures[1]), D_y / 4.0; rtol = 1e-12)
        end

        # Y14: Epoch-origin-preserving _ExactTS distinguishes post-introduction sub-ULP births and exact lifetimes
        a_y14 = MarkedAction(1.0, c -> introduce!(c, 0.0; founder_id = 1); can_introduce = true)
        p_y14a = MarkedPopulationProblem(
            initial_individuals = IndividualRecord{LineageKey, Float64}[],
            tspan = (-1e16, nextfloat(1.0)),
            birth_rate = ConstantBirthRate(1e16),
            offspring_mark = (args...) -> 0.0,
            actions = [a_y14],
            clock_structure = SeparableClock(),
            noise = noise_y,
        )
        for alg in (MarkedScanSolver(), MarkedHeapSolver())
            s_y14a = solve(p_y14a, alg; saveat = [1.0, nextfloat(1.0)], save_pedigree = true, census_timing = :post_action)
            @test s_y14a.n[1] == 1 && s_y14a.n[2] > 1
            @test to_newick(s_y14a; t_end = 1.0, extant_only = true) == "(ind_1:0.0);"
        end
        p_y14b = MarkedPopulationProblem(
            initial_individuals = IndividualRecord{LineageKey, Float64}[],
            tspan = (-1e16, 2.0),
            birth_rate = ConstantBirthRate(0.0),
            offspring_mark = (args...) -> 0.0,
            actions = [a_y14],
            clock_structure = SeparableClock(),
            noise = noise_y,
        )
        for alg in (MarkedScanSolver(), MarkedHeapSolver())
            s_y14b = solve(p_y14b, alg; save_pedigree = true)
            @test to_newick(s_y14b) == "(ind_1:1.0);"
        end

        # Y15: Default to_newick preserves completed birth at truncated MaxIters horizon on shifted scale
        p_y15 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0; birth_time = 1e16)],
            tspan = (1e16, 1e16 + 2.0),
            birth_rate = ConstantBirthRate(1.0),
            offspring_mark = (args...) -> 0.0,
            clock_structure = SeparableClock(),
            noise = noise_y,
        )
        for alg in (MarkedScanSolver(max_events = 1), MarkedHeapSolver(max_events = 1))
            s_y15 = solve(p_y15, alg; save_pedigree = true)
            @test length(s_y15.individuals) == 2 && s_y15.t_reached_complete
            nwk_y15 = to_newick(s_y15; extant_only = true)
            @test occursin("ind_1:", nwk_y15) && occursin("ind_2:", nwk_y15)
        end

        # Y16: Terminal user hazard knot never invokes future birth_rate callback
        p_y16 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = (r, s, t) -> t == 1.0 ? error("terminal") : 0.0,
            offspring_mark = (args...) -> nothing,
            hazard_knots_fn = e -> (1.0,),
            clock_structure = SeparableClock(),
            noise = noise_y,
        )
        @test solve(p_y16, MarkedScanSolver()).n == [1, 1]
        @test solve(p_y16, MarkedHeapSolver()).n == [1, 1]

        # Y17: QuadraticRampHazard trait_of receives detached mark and cannot mutate authoritative mark
        p_y17 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, [0.0])],
            tspan = (0.0, 1.0),
            birth_hazard = QuadraticRampHazard(b = 0.0, r = 0.0, w = 1.0, optimum = ramp_hold_optimum(), trait_of = x -> (x[1] = 7.0; 0.0)),
            offspring_mark = (args...) -> nothing,
            clock_structure = SeparableClock(),
            noise = noise_y,
        )
        @test solve(p_y17, MarkedScanSolver()).individuals[1].mark == [0.0]
        @test solve(p_y17, MarkedHeapSolver()).individuals[1].mark == [0.0]

        # Y18: Duplicate lineage rules pruned on composition with metadata-free Catalyst component in BOTH orders
        c_y18_dup = @sellke_component begin
            β, S + I:p --> I:p + E:p
            β, S + I:p --> I:p + E:p
        end
        c_y18_plain = Catalyst.@network_component begin
            γ, I --> R
        end
        for m_y18 in (complete(sellke_extend(c_y18_dup, c_y18_plain)), complete(sellke_extend(c_y18_plain, c_y18_dup)))
            lrs_y18 = get_lineage_rules(m_y18)
            tags_y18 = Set(filter(!isnothing, [Sellke._rx_sellke_tag(r) for r in Catalyst.reactions(m_y18)]))
            @test length(lrs_y18) == 1 && keys(lrs_y18) == tags_y18
        end

        # Y19: Tagged/untagged duplicate composition rejected symmetrically in BOTH argument orders
        c_y19_tag = @sellke_component begin
            β, S + I:p --> I:p + E:p
        end
        c_y19_untag = @sellke_component begin
            β, S + I --> I + E
        end
        @test_throws ArgumentError sellke_extend(c_y19_tag, c_y19_untag)
        @test_throws ArgumentError sellke_extend(c_y19_untag, c_y19_tag)

        # Y20: Metadata-free Catalyst composition with fractional stoichiometry succeeds cleanly
        c_y20_frac = Catalyst.@network_component begin
            k0, 0.5Xx --> Yy
        end
        m_y20 = sellke_extend(c_y20_frac, c_y18_plain)
        @test length(Catalyst.reactions(m_y20)) == 2
    end
end

struct _Z11UserHazard <: Sellke.Experimental.AbstractIntrinsicHazard end
(h::_Z11UserHazard)(m, a, b, e) = b - a

@testset "Pass 5 Verification Audit Regressions (Z01-Z14)" begin
    noise_z = SellkeNoise(1, 1)
    Ez(lane, i = 1, j = 1) = draw_exp(noise_z, lane, founder_lineage_key(i), j)
    Bz = Ez(LANE_MARK_BIRTH)
    Dz = Ez(LANE_MARK_DEATH_INTRINSIC)
    Cz = Ez(LANE_MARK_DEATH_CROWDING)
    Qz(b) = QuadraticRampHazard(b = b, r = 0.0, w = 1.0, optimum = ramp_hold_optimum())
    Pz(; m = 0.0, kw...) = MarkedPopulationProblem(;
        initial_individuals = [IndividualRecord(1, founder_lineage_key(1), m)],
        tspan = (0.0, 1.0),
        offspring_mark = (args...) -> 0.0,
        noise = noise_z,
        kw...,
    )
    both_z = (MarkedScanSolver(), MarkedHeapSolver())

    # Z01: Scan/Heap exact parity at environment-changing action where birth threshold is exactly exhausted
    z01_val = 4 * Ez(LANE_MARK_BIRTH, 25)
    p_z01 = Pz(
        initial_individuals = [founder_individual(25, z01_val)],
        birth_hazard = QuadraticRampHazard(b = 0.0, r = 0.0, w = z01_val),
        environment = (optimum = ramp_hold_optimum(),),
        offspring_mark = (args...) -> z01_val,
        actions = [MarkedAction(0.5, c -> set_environment!(c, (optimum = ramp_hold_optimum(initial = z01_val),)))],
    )
    for tol in (0.0, 0.01)
        for alg in (MarkedScanSolver(tie_tol = tol), MarkedHeapSolver(tie_tol = tol))
            s = solve(p_z01, alg; save_events = true, saveat = 0.5, census_timing = :post_action)
            @test s.n == [1, 2, 2]
            @test [(e.kind, e.time) for e in s.events] == [(:action, 0.5), (:birth, 0.5)]
        end
    end

    # Z02: Equivalent QuadraticRampHazard and ConstantHazard preserve exact simultaneous tie order & historical extancy
    b10 = Ez(LANE_MARK_BIRTH, 10)
    d10 = Ez(LANE_MARK_DEATH_INTRINSIC, 10)
    @test fma(3.0, b10, -3 * b10) == 0.0
    @test fma(3.0, d10, -3 * d10) == 0.0
    for h in (Qz(3 * b10), ConstantHazard(3 * b10)), alg in both_z
        p_z02 = Pz(
            initial_individuals = [founder_individual(10, 0.0)],
            birth_hazard = h,
            intrinsic_hazard = ConstantHazard(3 * d10),
        )
        s = solve(p_z02, alg; save_events = true)
        @test [e.kind for e in s.events] == [:death_intrinsic]
    end
    for h in (Qz(5.0), ConstantHazard(5.0)), alg in both_z
        s = solve(Pz(intrinsic_hazard = h), alg; save_pedigree = true, saveat = [Dz / 5], census_timing = :post_action)
        @test s.n == [1]
        @test to_newick(s; t_end = Dz / 5, extant_only = true) == "(ind_1:$(Dz / 5));"
    end

    # Z03: Redundant knots & no-op actions preserve exact endpoint events for callbacks and built-ins
    for ks in ((), (0.17,), (0.01,))
        for cs in (SeparableClock(), GeneralClock())
            algs = cs isa SeparableClock ? both_z : (MarkedScanSolver(),)
            p_b = Pz(birth_rate = (r, s, t) -> Bz, hazard_knots_fn = e -> ks, clock_structure = cs)
            p_c = Pz(crowding_rate = (s, t) -> Cz, hazard_knots_fn = e -> ks, clock_structure = cs)
            for alg in algs
                @test solve(p_b, alg).n_events == 1
                @test solve(p_c, alg).n_events == 1
            end
        end
    end
    for acts in (MarkedAction[], [MarkedAction(0.01, c -> nothing)], [MarkedAction(0.01, c -> nothing; invalidates = :none)])
        for cs in (SeparableClock(), GeneralClock())
            algs = cs isa SeparableClock ? both_z : (MarkedScanSolver(),)
            p_qi = Pz(intrinsic_hazard = Qz(Dz), actions = acts, clock_structure = cs)
            p_ci = Pz(crowding_integral = ConstantHazard(Cz), actions = acts, clock_structure = cs)
            for alg in algs
                @test solve(p_qi, alg).n_events == 1
                @test solve(p_ci, alg).n_events == 1
            end
        end
    end

    # Z04: GeneralClock never crashes on state === nothing at terminal knots or terminal actions
    for mode in (:plain, :knot, :action)
        p_z04 = Pz(
            birth_hazard = QuadraticRampHazard(b = 0.0, r = 0.0, w = 1.0),
            environment = (optimum = ramp_hold_optimum(),),
            hazard_knots_fn = e -> mode === :knot ? (1.0,) : (),
            actions = mode === :action ? [MarkedAction(1.0, c -> nothing; invalidates = :none)] : MarkedAction[],
        )
        @test solve(p_z04).n == [1, 1]
    end

    # Z05: Immutable mark containers holding mutable arrays cannot mutate authoritative marks
    h_z05_q = QuadraticRampHazard(b = 0.0, r = 0.0, w = 1.0, optimum = ramp_hold_optimum(),
                                  trait_of = m -> (m.x[1] = 7.0; 0.0))
    for alg in both_z
        p1 = Pz(m = (x = [1.0],), intrinsic_hazard = h_z05_q, offspring_mark = (args...) -> (x = [0.0],))
        @test solve(p1, alg).individuals[1].mark == (x = [1.0],)
        p2 = Pz(m = (x = [1.0],), intrinsic_hazard = (m, a, b, e) -> (m.x[1] = 7.0; 0.0),
                offspring_mark = (args...) -> (x = [0.0],), clock_structure = SeparableClock())
        @test solve(p2, alg).individuals[1].mark == (x = [1.0],)
    end

    # Z06: Observational callbacks & supports() cannot mutate authoritative environment
    p_z06a = Pz(environment = [1], intrinsic_hazard = (m, a, b, e) -> (e[1] = 9; 0.0),
                census_fn = s -> s.environment[1])
    @test solve(p_z06a).census == [1, 1]
    @test p_z06a.environment == [1]

    p_z06b = Pz(environment = [1], intrinsic_hazard = (m, a, b, e) -> 0.0,
                hazard_knots_fn = e -> (e[1] += 1; ()))
    @test supports(p_z06b, MarkedScanSolver()).supported
    @test p_z06b.environment == [1]

    # Z07: Independent callbacks receive isolated detached snapshots (no cross-callback mutation leakage)
    for cs in (GeneralClock(), SeparableClock())
        algs = cs isa SeparableClock ? both_z : (MarkedScanSolver(),)
        p_z07 = Pz(
            environment = [0.0],
            crowding_rate = (s, t) -> (s.environment[1] = 1.0; 0.0),
            birth_rate = (r, s, t) -> s.environment[1],
            clock_structure = cs,
        )
        for alg in algs
            @test solve(p_z07, alg).n == [1, 1]
        end
    end
    # Multi-founder birth_rate callback isolation in SeparableClock initialization
    p_z07_mf = MarkedPopulationProblem(
        initial_individuals = [founder_individual(1, 0.0), founder_individual(2, 0.0)],
        tspan = (0.0, 1.0),
        environment = [0.0],
        birth_rate = (r, s, t) -> begin
            v = s.environment[1]
            s.environment[1] = 5.0
            v
        end,
        offspring_mark = (args...) -> 0.0,
        clock_structure = SeparableClock(),
        noise = noise_z,
    )
    for alg in both_z
        @test solve(p_z07_mf, alg).n == [2, 2]
    end

    # Z08: Default extant Newick preserves completed living child even without save_pedigree / save_events
    p_z08 = Pz(birth_rate = ConstantBirthRate(5.0))
    for alg in (MarkedScanSolver(max_events = 1), MarkedHeapSolver(max_events = 1))
        s_plain = solve(p_z08, alg)
        s_ped = solve(p_z08, alg; save_pedigree = true)
        @test s_plain.retcode == SciMLBase.ReturnCode.MaxIters && s_plain.t_reached_complete
        @test length(s_plain.individuals) == 2
        @test to_newick(s_plain; extant_only = true) == to_newick(s_ped; extant_only = true) == "(ind_2:0.0,ind_1:0.0);"
    end

    # Z09: Never fabricate removal date for dead lineages without history; always enforce biparental guard
    p_z09a = Pz(actions = [MarkedAction(0.25, c -> cull!(c, r -> true))])
    for alg in both_z
        s_nohist = solve(p_z09a, alg)
        s_hist = solve(p_z09a, alg; save_pedigree = true)
        @test_throws ArgumentError to_newick(s_nohist; extant_only = false)
        @test to_newick(s_nohist; extant_only = true) == "();"
        @test to_newick(s_hist; extant_only = false) == "(ind_1:0.25);"
    end
    p_z09b = Pz(
        birth_rate = ConstantBirthRate(2 * Bz),
        mate_selector = (p, l, s, t, d) -> p,
        require_mate = true,
        actions = [MarkedAction(0.75, c -> cull!(c, r -> r.parent2 !== nothing))],
    )
    for alg in both_z
        s_bp = solve(p_z09b, alg)
        @test s_bp.n_events == 1
        @test pedigree_summary(s_bp).is_biparental == true
        @test_throws ArgumentError to_newick(s_bp)
        @test_throws ArgumentError to_newick(s_bp; extant_only = true)
    end

    # Z10: Numerically equivalent Catalyst stoichiometries/rates rejected symmetrically in BOTH argument orders
    c_z10_tag1 = @sellke_component begin
        β, S + I:p --> I:p + E:p
    end
    c_z10_plain1 = Catalyst.@network_component begin
        β, 1.0S + I --> I + E
    end
    @test_throws ArgumentError sellke_extend(c_z10_tag1, c_z10_plain1)
    @test_throws ArgumentError sellke_extend(c_z10_plain1, c_z10_tag1)

    c_z10_tag2 = @sellke_component begin
        1, S + I:p --> I:p + E:p
    end
    c_z10_plain2 = Catalyst.@network_component begin
        1.0, S + I --> I + E
    end
    @test_throws ArgumentError sellke_extend(c_z10_tag2, c_z10_plain2)
    @test_throws ArgumentError sellke_extend(c_z10_plain2, c_z10_tag2)

    # Z11: Custom AbstractIntrinsicHazard subtypes without compensated relative-time capability obey resolution guard
    for h in (_Z11UserHazard(), (m, a, b, e) -> b - a)
        p_z11 = Pz(tspan = (500000.0, 500003.0), intrinsic_hazard = h,
                   hazard_knots_fn = e -> (500000.5, 500000.50001))
        @test !supports(p_z11, MarkedScanSolver()).supported
    end

    # Z12: Future inactive environment knots beyond next action do NOT cause false rejection
    p_z12a = Pz(
        tspan = (500000.0, 500003.0),
        intrinsic_hazard = (m, a, b, e) -> 0.0,
        environment = true,
        hazard_knots_fn = e -> e ? (500002.0, 500002.00001) : (),
        actions = [MarkedAction(500001.0, c -> set_environment!(c, false))],
    )
    @test supports(p_z12a, MarkedScanSolver()).supported
    @test solve(p_z12a).n == [1, 1]

    p_z12b = Pz(
        tspan = (500000.0, 500003.0),
        intrinsic_hazard = (m, a, b, e) -> 0.0,
        environment = false,
        hazard_knots_fn = e -> e ? (500002.0, 500002.00001) : (),
        actions = [
            MarkedAction(500000.0, c -> set_environment!(c, true)),
            MarkedAction(500001.0, c -> set_environment!(c, false)),
        ],
    )
    @test supports(p_z12b, MarkedScanSolver()).supported
    @test solve(p_z12b).n == [1, 1]

    # Z13: supports() and solve() revalidate founder identity & lineage uniqueness even after mutation
    p_z13 = Pz()
    push!(p_z13.initial_individuals, deepcopy(p_z13.initial_individuals[1]))
    @test !supports(p_z13, MarkedHeapSolver()).supported
    @test !supports(p_z13, MarkedScanSolver()).supported
    @test_throws ArgumentError solve(p_z13)

    # Z14: 16-argument MarkedPopulationSolution positional constructor compatibility
    s_z14 = solve(Pz())
    old16 = ntuple(i -> getfield(s_z14, i), 16)
    s_z14_re = typeof(s_z14)(old16...)
    @test s_z14_re.n == s_z14.n && s_z14_re.t_reached == s_z14.t_reached
    @test s_z14_re.has_biparental == false
end

mutable struct _A04Env
    b::Float64
    optimum::PiecewiseLinearOptimum
end

@testset "Pass 6 Verification Audit Regressions (A01-A10)" begin
    noise_a = SellkeNoise(1, 1)
    Fa(i) = IndividualRecord(i, founder_lineage_key(i), 0.0)
    Ea(l, i = 1) = draw_exp(noise_a, l, founder_lineage_key(i), 1)
    Ba(i) = Ea(LANE_MARK_BIRTH, i)
    Da(i) = Ea(LANE_MARK_DEATH_INTRINSIC, i)
    Ca = Ea(LANE_MARK_DEATH_CROWDING)
    Qa(b = 0.0; kw...) = QuadraticRampHazard(; b = b, r = 0.0, w = 1.0, optimum = ramp_hold_optimum(), kw...)
    Pa(; kw...) = MarkedPopulationProblem(;
        initial_individuals = [Fa(1)],
        tspan = (0.0, 1.0),
        offspring_mark = (args...) -> 0.0,
        noise = noise_a,
        clock_structure = SeparableClock(),
        kw...,
    )
    Sa, Ha = MarkedScanSolver(), MarkedHeapSolver()
    ev_kinds(p, a = Sa) = [(e.kind, e.time) for e in solve(p, a; save_events = true).events]

    # A01: Equivalent constant quadratic hazards preserve exact tie order after introduction (all engines & variants)
    b10a, d10a = Ba(10), Da(10)
    @test fma(5.0, b10a, -5 * b10a) == 0.0
    @test fma(5.0, d10a, -5 * d10a) == 0.0
    act_a01 = MarkedAction(0.1, c -> begin
        cull!(c, r -> true)
        introduce!(c, 10 * b10a; founder_id = 10)
    end; can_introduce = true)
    for h in (Qa(w = 10 * b10a), Qa(10 * b10a; r = 5 * b10a, trait_of = x -> 0.0), ConstantHazard(5 * b10a))
        for cs in (SeparableClock(), GeneralClock())
            algs = cs isa SeparableClock ? (Sa, Ha) : (Sa,)
            p = Pa(tspan = (0.0, 0.31), actions = [act_a01], birth_hazard = h,
                   intrinsic_hazard = ConstantHazard(5 * d10a), clock_structure = cs)
            for a in algs
                evs = [e.kind for e in solve(p, a; save_events = true).events]
                @test evs == [:cull, :introduction, :action, :death_intrinsic]
            end
        end
    end

    # A02: Moving quadratic ramp preserves exact 1/3 simultaneous tie with ConstantHazard across all engines & redundant knot
    b22a, d22a = Ba(22), Da(22)
    @test fma(9.0, b22a, -9 * b22a) == 0.0
    @test fma(3.0, d22a, -3 * d22a) == 0.0
    for ks in ((), (nextfloat(1 / 3),))
        for cs in (SeparableClock(), GeneralClock())
            algs = cs isa SeparableClock ? (MarkedScanSolver(max_events = 2), MarkedHeapSolver(max_events = 2)) :
                                           (MarkedScanSolver(max_events = 2),)
            p = Pa(
                initial_individuals = [Fa(22)],
                birth_hazard = Qa(w = b22a / 2, optimum = ramp_hold_optimum(speed = 9 * b22a)),
                intrinsic_hazard = ConstantHazard(3 * d22a),
                hazard_knots_fn = isempty(ks) ? nothing : (e -> ks),
                clock_structure = cs,
            )
            for a in algs
                @test [e.kind for e in solve(p, a; save_events = true).events] == [:death_intrinsic]
            end
        end
    end

    # A03: No-effect cull and intro+immediate-cull preserve exact crowding exhaustion (with & without terminal knot)
    act_noop_cull = [MarkedAction(0.01, c -> cull!(c, r -> false))]
    act_intro_cull = [
        MarkedAction(0.01, c -> introduce!(c, 0.0; founder_id = 99); can_introduce = true),
        MarkedAction(0.01, c -> cull!(c, r -> r.lineage == founder_lineage_key(99))),
    ]
    for acts in (act_noop_cull, act_intro_cull)
        for ks in ((), (1.0,))
            for mod_kw in (
                (crowding_integral = ConstantHazard(Ca),),
                (crowding_rate = (s, t) -> Ca,),
                (crowding_integral = Qa(Ca; trait_of = x -> 0.0),),
            )
                for cs in (SeparableClock(), GeneralClock())
                    algs = cs isa SeparableClock ? (Sa, Ha) : (Sa,)
                    p = Pa(; mod_kw..., actions = acts, hazard_knots_fn = e -> ks, clock_structure = cs)
                    for a in algs
                        @test solve(p, a).n_events == 1
                    end
                end
            end
        end
    end

    # A04: In-place mutable environment mutation inside MarkedAction never aliases old_env
    t_exp_a04 = 0.5 + Da(1) / 4.0
    for cs in (SeparableClock(), GeneralClock())
        algs = cs isa SeparableClock ? (Sa, Ha) : (Sa,)
        for a in algs
            p = Pa(
                clock_structure = cs,
                intrinsic_hazard = Qa(optimum = nothing),
                environment = _A04Env(0.0, ramp_hold_optimum()),
                actions = [MarkedAction(0.5, c -> (c.environment.b = 4.0))],
            )
            evs = ev_kinds(p, a)
            @test length(evs) == 2 && evs[1] == (:action, 0.5) && evs[2][1] === :death_intrinsic
            @test isapprox(evs[2][2], t_exp_a04; rtol = 1e-14, atol = 1e-15)
        end
    end
    # In-place mutation zeroing hazard right at exhaustion preserves exact death in all engines (both intrinsic & crowding)
    for cs in (SeparableClock(), GeneralClock())
        algs = cs isa SeparableClock ? (Sa, Ha) : (Sa,)
        for a in algs
            p_i = Pa(
                clock_structure = cs,
                intrinsic_hazard = Qa(optimum = nothing),
                environment = _A04Env(2 * Da(1), ramp_hold_optimum()),
                actions = [MarkedAction(0.5, c -> (c.environment.b = 0.0))],
            )
            @test ev_kinds(p_i, a) == [(:action, 0.5), (:death_intrinsic, 0.5)]
            p_c = Pa(
                clock_structure = cs,
                crowding_integral = Qa(optimum = nothing, trait_of = x -> 0.0),
                environment = _A04Env(2 * Ca, ramp_hold_optimum()),
                actions = [MarkedAction(0.5, c -> (c.environment.b = 0.0))],
            )
            @test ev_kinds(p_c, a) == [(:action, 0.5), (:death_crowding, 0.5)]
        end
    end

    # A05: Quadratic t0 initialization from env=nothing and terminal clearing to env=nothing with invalidates=:none
    env_a05 = (optimum = ramp_hold_optimum(),)
    for (t_act, e0, e_new, inv) in ((0.0, nothing, env_a05, :all), (1.0, env_a05, nothing, :none))
        for cs in (SeparableClock(), GeneralClock())
            algs = cs isa SeparableClock ? (Sa, Ha) : (Sa,)
            p = Pa(
                clock_structure = cs,
                intrinsic_hazard = Qa(optimum = nothing),
                environment = e0,
                actions = [MarkedAction(t_act, c -> set_environment!(c, e_new); invalidates = inv)],
            )
            for a in algs
                @test supports(p, a).supported
                @test solve(p, a).n == [1, 1]
            end
        end
    end

    # A06: Per-probe snapshot/mark isolation across founders, census, and bisection probes
    ci_mut(s, x, y) = (v = s.environment[1]; s.environment[1] = 4.0; v * (y - x))
    for cs in (SeparableClock(), GeneralClock())
        algs = cs isa SeparableClock ? (Sa, Ha) : (Sa,)
        p = Pa(initial_individuals = Fa.([1, 2]), environment = [0.0],
               crowding_integral = ci_mut, census_fn = s -> s.crowding_clock, clock_structure = cs)
        for a in algs
            s = solve(p, a; save_events = true)
            @test isempty(s.events)
            @test s.census == [0.0, 0.0]
        end
    end
    # Repeated bisection probe isolation on mutating intrinsic_hazard callback
    ih_mut(m, a, b, e) = (v = m[1]; m[1] = 4.0; v * (b - a))
    p_a06_ih = MarkedPopulationProblem(
        initial_individuals = [IndividualRecord(1, founder_lineage_key(1), [2 * Da(1)])],
        tspan = (0.0, 1.0),
        intrinsic_hazard = ih_mut,
        offspring_mark = (args...) -> [0.0],
        clock_structure = SeparableClock(),
        noise = noise_a,
    )
    for a in (Sa, Ha)
        evs = ev_kinds(p_a06_ih, a)
        @test length(evs) == 1 && evs[1][1] === :death_intrinsic
        @test isapprox(evs[1][2], 0.5; rtol = 1e-14, atol = 1e-15)
    end

    # A07: Multiple cull! predicates in one action receive independent detached records
    for cs in (SeparableClock(), GeneralClock())
        algs = cs isa SeparableClock ? (Sa, Ha) : (Sa,)
        p = MarkedPopulationProblem(
            initial_individuals = [IndividualRecord(1, founder_lineage_key(1), (x = [1],))],
            tspan = (0.0, 1.0),
            offspring_mark = (args...) -> (x = [0],),
            actions = [MarkedAction(0.5, c -> begin
                cull!(c, r -> (r.mark.x[1] = 9; false))
                cull!(c, r -> r.mark.x[1] == 9)
            end)],
            clock_structure = cs,
            noise = noise_a,
        )
        for a in algs
            evs = ev_kinds(p, a)
            @test evs == [(:action, 0.5)]
            @test solve(p, a).individuals[1].mark == (x = [1],)
        end
    end

    # A08: Reject complete export when unsaved child was removed; reject extant export with clear message on missing extinct ancestor
    p_a08a = Pa(
        birth_rate = ConstantBirthRate(2 * Ba(1)),
        actions = [MarkedAction(0.75, c -> cull!(c, r -> r.parent1 !== nothing))],
    )
    for a in (Sa, Ha)
        s_plain = solve(p_a08a, a)
        s_ped = solve(p_a08a, a; save_pedigree = true)
        @test s_plain.has_unrecorded_removals == true
        @test_throws ArgumentError to_newick(s_plain; extant_only = false)
        @test to_newick(s_plain; extant_only = true) == "(ind_1:1.0);"
        @test to_newick(s_ped; extant_only = false) == "(ind_2:0.25,ind_1:0.5);"
    end
    p_a08b = Pa(
        birth_rate = (r, s, t) -> r.mark < 2 ? 4 * draw_exp(noise_a, LANE_MARK_BIRTH, r.lineage, 1) : 0.0,
        offspring_mark = (r, args...) -> r.mark + 1,
        actions = [MarkedAction(0.51, c -> cull!(c, r -> r.mark == 1))],
    )
    for a in (MarkedScanSolver(max_events = 2), MarkedHeapSolver(max_events = 2))
        s_nohist = solve(p_a08b, a)
        s_hist = solve(p_a08b, a; save_pedigree = true)
        @test_throws ArgumentError to_newick(s_nohist; extant_only = true)
        @test to_newick(s_hist; extant_only = true) == "(ind_3:0.26,ind_1:0.26);"
    end

    # A09: Numeric equivalence inside symbolic rates (2β vs 2.0β, β+1 vs β+1.0, β^2 vs β^2.0, β+0.5 vs β+1//2)
    sym_pairs = (
        (@sellke_component(begin 2β, S + I:p --> I:p + E:p end),
         Catalyst.@network_component(begin 2.0β, S + I --> I + E end)),
        (@sellke_component(begin β + 1, S + I:p --> I:p + E:p end),
         Catalyst.@network_component(begin β + 1.0, S + I --> I + E end)),
        (@sellke_component(begin β^2, S + I:p --> I:p + E:p end),
         Catalyst.@network_component(begin β^2.0, S + I --> I + E end)),
        (@sellke_component(begin β + 0.5, S + I:p --> I:p + E:p end),
         Catalyst.@network_component(begin β + (1//2), S + I --> I + E end)),
    )
    for (ct, cp) in sym_pairs
        @test_throws ArgumentError sellke_extend(ct, cp)
        @test_throws ArgumentError sellke_extend(cp, ct)
    end
    # Identically annotated symbolic equivalent reactions deduplicate cleanly in BOTH orders
    c_a09_t1 = @sellke_component begin 2β, S + I:p --> I:p + E:p end
    c_a09_t2 = @sellke_component begin 2.0β, S + I:p --> I:p + E:p end
    for m_eq in (complete(sellke_extend(c_a09_t1, c_a09_t2)), complete(sellke_extend(c_a09_t2, c_a09_t1)))
        @test length(Catalyst.reactions(m_eq)) == 1
        @test length(get_lineage_rules(m_eq)) == 1
    end

    # A10: Type-inferred outer constructors MarkedPopulationSolution(args...) work for 16-, 17-, and 18-arg arities
    s_a10 = solve(Pa())
    for n_args in (16, 17, 18)
        args_n = ntuple(i -> i == 16 ? nothing : getfield(s_a10, i), n_args)
        @test applicable(typeof(s_a10), args_n...)
        @test applicable(MarkedPopulationSolution, args_n...)
        s_re = MarkedPopulationSolution(args_n...)
        @test s_re isa typeof(s_a10) && s_re.n == s_a10.n && s_re.t_reached == s_a10.t_reached
    end
end

@testset "Pass 7 Verification Audit Regressions (B01-B07)" begin
    noise_b = SellkeNoise(1, 1)
    Fb(i) = IndividualRecord(i, founder_lineage_key(i), 0.0)
    Eb(l, i = 1) = draw_exp(noise_b, l, founder_lineage_key(i), 1)
    Bb(i) = Eb(LANE_MARK_BIRTH, i)
    Db(i) = Eb(LANE_MARK_DEATH_INTRINSIC, i)
    Cb(i) = Eb(LANE_MARK_DEATH_CROWDING, i)
    Qb(b = 0.0; kw...) = QuadraticRampHazard(; b = b, r = 0.0, w = 1.0, optimum = ramp_hold_optimum(), kw...)
    Pb(i = 1; kw...) = MarkedPopulationProblem(;
        initial_individuals = [Fb(i)],
        tspan = (0.0, 1.0),
        offspring_mark = (args...) -> 0.0,
        noise = noise_b,
        clock_structure = SeparableClock(),
        kw...,
    )
    swap_b(t, i) = MarkedAction(t, c -> begin
        cull!(c, r -> true)
        introduce!(c, 0.0; founder_id = i)
    end; can_introduce = true)
    configs_b = (
        (SeparableClock(), MarkedScanSolver),
        (SeparableClock(), MarkedHeapSolver),
        (GeneralClock(), MarkedScanSolver),
    )

    # B01: Replacement individuals initialize crowding thresholds relative to actual current C_rel (never 0 while C_rel != 0)
    for (cs, Alg) in configs_b
        s1 = solve(Pb(actions = [swap_b(1.0, 2)], crowding_integral = ConstantHazard(1.0), clock_structure = cs),
                   Alg(max_events = 2); save_events = true)
        @test [(e.kind, e.time) for e in s1.events] == [(:cull, 1.0), (:introduction, 1.0), (:action, 1.0)]
        @test s1.n[end] == 1

        s2 = solve(Pb(actions = [swap_b(0.5, 2)], crowding_integral = (s, x, y) -> y - x, clock_structure = cs),
                   Alg(max_events = 2); save_events = true)
        @test [e.kind for e in s2.events] == [:cull, :introduction, :action, :death_crowding]
        @test isapprox(s2.events[end].time, 0.5 + Cb(2); rtol = 1e-14, atol = 1e-15)

        # Consecutive same-time cull! then introduce! actions
        acts_split = [
            MarkedAction(0.5, c -> cull!(c, r -> true)),
            MarkedAction(0.5, c -> introduce!(c, 0.0; founder_id = 2); can_introduce = true),
        ]
        for ci in (ConstantHazard(1.0), (s, x, y) -> y - x)
            s3 = solve(Pb(actions = acts_split, crowding_integral = ci, clock_structure = cs),
                       Alg(max_events = 2); save_events = true)
            @test [e.kind for e in s3.events] == [:cull, :action, :introduction, :action, :death_crowding]
            @test isapprox(s3.events[end].time, 0.5 + Cb(2); rtol = 1e-14, atol = 1e-15)
        end

        # Separated extinction at 0.25 then re-introduction at 0.5
        acts_sep = [
            MarkedAction(0.25, c -> cull!(c, r -> true)),
            MarkedAction(0.5, c -> introduce!(c, 0.0; founder_id = 2); can_introduce = true),
        ]
        s4 = solve(Pb(actions = acts_sep, crowding_integral = ConstantHazard(1.0), clock_structure = cs),
                   Alg(max_events = 2); save_events = true)
        @test [e.kind for e in s4.events] == [:cull, :action, :introduction, :action, :death_crowding]
        @test isapprox(s4.events[end].time, 0.5 + Cb(2); rtol = 1e-14, atol = 1e-15)
    end

    # B02: Persistent introduction preserves exact crowding exhaustion (both invariant and genuinely changing rates)
    act_b02 = MarkedAction(0.01, c -> introduce!(c, 0.0; founder_id = 6); can_introduce = true)
    for ks in ((), (1.0,))
        for mod_kw in (
            (crowding_integral = ConstantHazard(Cb(1)),),
            (crowding_rate = (s, t) -> Cb(1),),
            (crowding_integral = Qb(Cb(1); trait_of = x -> 0.0),),
        )
            for (cs, Alg) in configs_b
                p = Pb(; mod_kw..., actions = [act_b02], hazard_knots_fn = e -> ks, clock_structure = cs)
                s = solve(p, Alg(max_events = 2); save_events = true)
                @test s.n_events == 1
                @test s.events[end].kind === :death_crowding && s.events[end].time == 1.0
            end
        end
    end
    # Genuinely changing crowding rate at 0.0625 (2*C(1) -> C(1)) still hits exact terminal t1 = 0.9375
    act_b02_bin = MarkedAction(0.0625, c -> introduce!(c, 0.0; founder_id = 6); can_introduce = true)
    for (cs, Alg) in configs_b
        p = Pb(tspan = (0.0, 0.9375), actions = [act_b02_bin],
               crowding_rate = (s, t) -> s.n_alive == 1 ? 2 * Cb(1) : Cb(1), clock_structure = cs)
        s = solve(p, Alg(max_events = 2); save_events = true)
        @test s.n_events == 1
        @test s.events[end].kind === :death_crowding && s.events[end].time == 0.9375
    end

    # B03: Exact near-tie certification preserves rational exposure history across introductions and proportional rate changes
    for tol in (0.0, 1e-10)
        for (cs, Alg) in configs_b
            p = Pb(actions = [swap_b(0.01, 8)], birth_hazard = ConstantHazard(2 * Bb(8)),
                   crowding_integral = ConstantHazard(2 * Cb(8)), clock_structure = cs)
            s = solve(p, Alg(max_events = 2, tie_tol = tol); save_events = true)
            @test [e.kind for e in s.events] == [:cull, :introduction, :action, :death_crowding]
            @test isapprox(s.events[end].time, 0.51; rtol = 1e-14, atol = 1e-15)
        end
    end
    for mode in (:mutate, :replace), (t_act_b03, t1_b03, t_exp_b03) in ((0.01, 1.0, 0.99), (0.0625, 0.9375, 0.9375))
        for (cs, Alg) in configs_b
            act_r = mode === :mutate ?
                MarkedAction(t_act_b03, c -> (c.environment.b = Db(1))) :
                MarkedAction(t_act_b03, c -> set_environment!(c, _A04Env(Db(1), ramp_hold_optimum())))
            p = Pb(
                tspan = (0.0, t1_b03),
                environment = _A04Env(2 * Db(1), ramp_hold_optimum()),
                intrinsic_hazard = Qb(optimum = nothing),
                birth_rate = (r, s, t) -> s.environment.b == 2 * Db(1) ? 2 * Bb(1) : Bb(1),
                actions = [act_r],
                clock_structure = cs,
            )
            s = solve(p, Alg(max_events = 2); save_events = true)
            @test [(e.kind, e.time) for e in s.events] == [(:action, t_act_b03), (:death_intrinsic, t_exp_b03)]
        end
    end

    # B04: Stationary moving-ramp crossings preserve biological and deterministic action precedence (plus non-stationary action precedence)
    b22_b = Bb(22)
    @test fma(3.0, b22_b, -3 * b22_b) == 0.0
    @test fma(6.0, b22_b, -6 * b22_b) == 0.0
    @test fma(12.0, b22_b, -12 * b22_b) == 0.0
    h_stat_b04 = Qb(w = 3 * b22_b, trait_of = x -> 6 * b22_b, optimum = ramp_hold_optimum(speed = 12 * b22_b))
    for (cs, Alg) in configs_b
        p_tie = Pb(22; birth_hazard = h_stat_b04, intrinsic_hazard = Qb(2 * Db(22)), clock_structure = cs)
        s_tie = solve(p_tie, Alg(max_events = 2); save_events = true)
        @test [(e.kind, e.time) for e in s_tie.events] == [(:death_intrinsic, 0.5)]

        for tol in (0.0, 1e-10)
            p_act = Pb(22; birth_hazard = h_stat_b04, actions = [MarkedAction(0.5, c -> cull!(c, r -> true))], clock_structure = cs)
            s_act = solve(p_act, Alg(max_events = 2, tie_tol = tol); save_events = true)
            @test [(e.kind, e.time) for e in s_act.events] == [(:cull, 0.5), (:action, 0.5)]

            # Strict-before non-stationary control (Float64(1/3) < 1//3) + exact representable non-stationary tie at 0.5 (C06)
            h_ns_pre = Qb(w = b22_b / 2, optimum = ramp_hold_optimum(speed = 9 * b22_b))
            p_ns_pre = Pb(22; birth_hazard = h_ns_pre, actions = [MarkedAction(1 / 3, c -> cull!(c, r -> true))], clock_structure = cs)
            s_ns_pre = solve(p_ns_pre, Alg(max_events = 2, tie_tol = tol); save_events = true)
            @test [e.kind for e in s_ns_pre.events] == [:cull, :action]

            h_ns_exact = Qb(w = 3 * b22_b, trait_of = x -> 0.0, optimum = ramp_hold_optimum(speed = 12 * b22_b))
            p_ns_exact = Pb(22; birth_hazard = h_ns_exact, actions = [MarkedAction(0.5, c -> cull!(c, r -> true))], clock_structure = cs)
            s_ns_exact = solve(p_ns_exact, Alg(max_events = 2, tie_tol = tol); save_events = true)
            @test [(e.kind, e.time) for e in s_ns_exact.events] == [(:cull, 0.5), (:action, 0.5)]
        end
    end

    # B05: Canonically equivalent symbolic rates (β/2 vs 0.5β, β/2+1 vs 0.5β+1.0, -(β/2) vs -0.5β) deduplicate to 1 reaction + 1 rule
    eq_pairs_b05 = (
        (@sellke_component(begin β / 2, S + I:p --> I:p + E:p end),
         @sellke_component(begin 0.5β, S + I:p --> I:p + E:p end)),
        (@sellke_component(begin β / 2 + 1, S + I:p --> I:p + E:p end),
         @sellke_component(begin 0.5β + 1.0, S + I:p --> I:p + E:p end)),
        (@sellke_component(begin -(β / 2), S + I:p --> I:p + E:p end),
         @sellke_component(begin -0.5β, S + I:p --> I:p + E:p end)),
    )
    for (cx, cy) in eq_pairs_b05
        for (u, v) in ((cx, cy), (cy, cx))
            m = complete(sellke_extend(u, v))
            rxs_m = Catalyst.reactions(m)
            lrs_m = get_lineage_rules(m)
            @test length(rxs_m) == 1
            @test length(lrs_m) == 1
            surv_tag = Catalyst.getmisc(rxs_m[1]).sellke_rx
            @test haskey(lrs_m, surv_tag)
        end
    end
    c_b05_conflict = @sellke_component begin 0.5β, S:p + I --> I:p + E end
    c_b05_untagged = Catalyst.@network_component begin 0.5β, S + I --> I + E end
    @test_throws ArgumentError sellke_extend(eq_pairs_b05[1][1], c_b05_conflict)
    @test_throws ArgumentError sellke_extend(c_b05_conflict, eq_pairs_b05[1][1])
    @test_throws ArgumentError sellke_extend(eq_pairs_b05[1][1], c_b05_untagged)
    @test_throws ArgumentError sellke_extend(c_b05_untagged, eq_pairs_b05[1][1])

    # B06: Legacy < 19-arg MarkedPopulationSolution constructors conservatively guard complete export when no history was saved
    p_b06a = Pb(actions = [
        MarkedAction(0.25, c -> introduce!(c, 0.0; founder_id = 2); can_introduce = true),
        MarkedAction(0.75, c -> cull!(c, r -> r.id == 2)),
    ])
    s_b06a = solve(p_b06a; saveat = [0.0, 0.5, 1.0])
    s_b06a_hist = solve(p_b06a; save_pedigree = true)
    p_b06b = Pb(birth_rate = ConstantBirthRate(2 * Bb(1)),
                actions = [MarkedAction(0.75, c -> cull!(c, r -> r.parent1 !== nothing))])
    s_b06b = solve(p_b06b)
    for s_nohist in (s_b06a, s_b06b)
        @test s_nohist.has_unrecorded_removals == true
        for n_args in (16, 17, 18)
            args_n = ntuple(i -> getfield(s_nohist, i), n_args)
            for r in (MarkedPopulationSolution(args_n...), typeof(s_nohist)(args_n...))
                @test r.has_unrecorded_removals == true
                @test_throws ArgumentError to_newick(r; extant_only = false)
            end
        end
    end
    for n_args in (16, 17, 18)
        args_h = ntuple(i -> getfield(s_b06a_hist, i), n_args)
        r_h = MarkedPopulationSolution(args_h...)
        @test r_h.has_unrecorded_removals == false
        @test to_newick(r_h; extant_only = false) == "(ind_1:1.0,ind_2:0.75);"
    end

    # B07: Extinct introduced founder requires saved history for extant_only Newick and reports initial_founders requirement
    p_b07 = Pb(
        birth_rate = (r, s, t) -> r.mark == 1.0 ? 4 * Bb(2) : 0.0,
        actions = [
            MarkedAction(0.25, c -> introduce!(c, 1.0; founder_id = 2); can_introduce = true),
            MarkedAction(0.51, c -> cull!(c, r -> r.mark == 1.0)),
        ],
    )
    s_b07_nohist = solve(p_b07; save_events = false)
    s_b07_ev = solve(p_b07; save_events = true)
    s_b07_ped = solve(p_b07; save_pedigree = true)
    @test to_newick(s_b07_ev; extant_only = true) == "(ind_1:1.0,ind_3:1.0);"
    @test to_newick(s_b07_ped; extant_only = true) == "(ind_1:1.0,ind_3:1.0);"
    err_b07 = try
        to_newick(s_b07_nohist; extant_only = true)
        nothing
    catch ex
        ex
    end
    @test err_b07 isa ArgumentError
    @test occursin("initial_founders", sprint(showerror, err_b07))
end

@testset "Pass 8 Verification Audit Regressions (C01-C07)" begin
    noise_c = SellkeNoise(1, 1)
    Fc(i) = IndividualRecord(i, founder_lineage_key(i), 0.0)
    Ec(l, i = 1) = draw_exp(noise_c, l, founder_lineage_key(i), 1)
    Bc(i) = Ec(LANE_MARK_BIRTH, i)
    Dc(i) = Ec(LANE_MARK_DEATH_INTRINSIC, i)
    Cc(i) = Ec(LANE_MARK_DEATH_CROWDING, i)
    Pc(i = 1; kw...) = MarkedPopulationProblem(;
        initial_individuals = [Fc(i)],
        tspan = (0.0, 1.0),
        offspring_mark = (args...) -> 0.0,
        noise = noise_c,
        clock_structure = SeparableClock(),
        kw...,
    )
    configs_c = (
        (SeparableClock(), MarkedScanSolver),
        (SeparableClock(), MarkedHeapSolver),
        (GeneralClock(), MarkedScanSolver),
    )

    # C01: Exact crowding horizon recovery in Heap batch collection (no BoundsError, exact death at 1.0)
    add_c01 = MarkedAction(0.15, c -> introduce!(c, 0.0; founder_id = 2); can_introduce = true)
    cr_c01(s, t) = s.n_alive == 1 ? 1.0 : (t < 0.3 ? 2 * Cc(2) : Cc(2))
    for (cs, Alg) in configs_c, tol in (0.0, 1e-10)
        s = solve(Pc(actions = [add_c01], crowding_rate = cr_c01, hazard_knots_fn = e -> (0.3,), clock_structure = cs),
                  Alg(max_events = 2, tie_tol = tol); save_events = true)
        @test [(e.kind, e.time) for e in s.events] == [(:introduction, 0.15), (:action, 0.15), (:death_crowding, 1.0)]
    end

    # C02: Deterministic knots preserve exact exhaustion (terminal knot, zero-rate nonterminal knot, and intrinsic vs birth tie)
    for (cs, Alg) in configs_c, tol in (0.0, 1e-10)
        s_term = solve(Pc(actions = [add_c01], crowding_rate = cr_c01, hazard_knots_fn = e -> (0.3, 1.0), clock_structure = cs),
                       Alg(max_events = 2, tie_tol = tol); save_events = true)
        @test [(e.kind, e.time) for e in s_term.events] == [(:introduction, 0.15), (:action, 0.15), (:death_crowding, 1.0)]

        cr_zero(s, t) = s.n_alive == 1 ? 1.0 : (t < 0.3 ? 2 * Cc(2) : (t < 1.0 ? Cc(2) : 0.0))
        s_zero = solve(Pc(tspan = (0.0, 1.5), actions = [add_c01], crowding_rate = cr_zero,
                          hazard_knots_fn = e -> (0.3, 1.0), clock_structure = cs),
                       Alg(max_events = 2, tie_tol = tol); save_events = true)
        @test [(e.kind, e.time) for e in s_zero.events] == [(:introduction, 0.15), (:action, 0.15), (:death_crowding, 1.0)]
    end

    env_c02(a) = (b = a * Dc(1), optimum = ramp_hold_optimum())
    chg_c02(t, a) = MarkedAction(t, c -> set_environment!(c, env_c02(a)))
    for (cs, Alg) in configs_c, tol in (0.0, 1e-10)
        s = solve(Pc(
            environment = env_c02(2),
            actions = [chg_c02(0.01, 0), chg_c02(0.02, 1)],
            intrinsic_hazard = QuadraticRampHazard(b = 0.0, r = 0.0, w = 1.0, optimum = nothing),
            birth_rate = (r, s, t) -> s.environment.b == 0 ? 0.0 : (s.environment.b == Dc(1) ? Bc(1) : 2 * Bc(1)),
            hazard_knots_fn = e -> (1.0,),
            clock_structure = cs,
        ), Alg(max_events = 2, tie_tol = tol); save_events = true)
        @test [(e.kind, e.time) for e in s.events] == [(:action, 0.01), (:action, 0.02), (:death_intrinsic, 1.0)]
    end

    # C03: Heap birth deadlines rebuilt at rate knots preserve exact terminal crossings (with & without terminal knot)
    for ks in ((0.01, 0.02), (0.01, 0.02, 1.0))
        for (cs, Alg) in configs_c, tol in (0.0, 1e-10)
            s = solve(Pc(2; birth_rate = (r, s, t) -> t < 0.01 ? 2 * Bc(2) : (t < 0.02 ? 0.0 : Bc(2)),
                         hazard_knots_fn = e -> ks, clock_structure = cs),
                      Alg(max_events = 2, tie_tol = tol); save_events = true)
            @test [(e.kind, e.time) for e in s.events] == [(:birth, 1.0)]
        end
    end

    # C04: Restarted stationary moving ramp preserves exact root (0.5) and both biological and deterministic action precedence
    b22_c = Bc(22)
    opt_c04(t_stop) = (optimum = ramp_hold_optimum(speed = 12 * b22_c, stop = t_stop),)
    h_c04 = QuadraticRampHazard(b = 0.0, r = 0.0, w = 3 * b22_c, trait_of = x -> 6 * b22_c, optimum = nothing)
    a_c04 = MarkedAction(0.03, c -> set_environment!(c, opt_c04(1.0)))
    for (cs, Alg) in configs_c, tol in (0.0, 1e-10)
        s_tie = solve(Pc(22; environment = opt_c04(2.0), birth_hazard = h_c04, actions = [a_c04],
                         intrinsic_hazard = ConstantHazard(2 * Dc(22)), clock_structure = cs),
                      Alg(max_events = 2, tie_tol = tol); save_events = true)
        @test [(e.kind, e.time) for e in s_tie.events] == [(:action, 0.03), (:death_intrinsic, 0.5)]

        s_act = solve(Pc(22; environment = opt_c04(2.0), birth_hazard = h_c04,
                         actions = [a_c04, MarkedAction(0.5, c -> cull!(c, r -> true))], clock_structure = cs),
                      Alg(max_events = 2, tie_tol = tol); save_events = true)
        @test [(e.kind, e.time) for e in s_act.events] == [(:action, 0.03), (:cull, 0.5), (:action, 0.5)]
    end

    # C05: Legacy arity 10, 12, 14 constructors do not certify MaxIters truncated solutions as complete
    p_c05 = Pc(initial_individuals = [Fc(1), Fc(2)], birth_rate = (r, s, t) -> Bc(r.id))
    s_c05 = solve(p_c05, MarkedScanSolver(max_events = 1); save_events = true)
    @test s_c05.retcode == SciMLBase.ReturnCode.MaxIters && !s_c05.t_reached_complete
    @test_throws ArgumentError to_newick(s_c05)
    for n_args in (10, 12, 14)
        args_n = ntuple(i -> getfield(s_c05, i), n_args)
        for r in (MarkedPopulationSolution(args_n...), typeof(s_c05)(args_n...))
            @test !r.t_reached_complete
            @test_throws ArgumentError to_newick(r)
        end
    end

    # C07: Conservative legacy rejection distinguishes unverified history from known removals
    s_c07 = solve(Pc())
    r_c07 = MarkedPopulationSolution(ntuple(i -> getfield(s_c07, i), 18)...)
    @test s_c07.has_unrecorded_removals == false && r_c07.has_unrecorded_removals == true
    err_c07 = try
        to_newick(r_c07)
        nothing
    catch ex
        ex
    end
    @test err_c07 isa ArgumentError
    @test occursin("cannot be ruled out", sprint(showerror, err_c07))
end

@testset "Pass 9 Verification Audit Regressions (D01-D05)" begin
    noise_d = SellkeNoise(1, 1)
    Fd(i, z = 0.0) = IndividualRecord(i, founder_lineage_key(i), z)
    Ed(l, i = 1) = draw_exp(noise_d, l, founder_lineage_key(i), 1)
    Bd(i) = Ed(LANE_MARK_BIRTH, i)
    Cd(i) = Ed(LANE_MARK_DEATH_CROWDING, i)
    Dd(i) = Ed(LANE_MARK_DEATH_INTRINSIC, i)
    Pd(fs; kw...) = MarkedPopulationProblem(;
        initial_individuals = fs,
        noise = noise_d,
        tspan = (0.0, 1.0),
        clock_structure = SeparableClock(),
        offspring_mark = (args...) -> 0.0,
        kw...,
    )
    configs_d = (
        (SeparableClock(), MarkedScanSolver),
        (SeparableClock(), MarkedHeapSolver),
        (GeneralClock(), MarkedScanSolver),
    )

    # D01-A: Stationary crowding ramp interrupted by stochastic birth (372-bit rational denominator) dies at exact 0.5 across all configs & horizons
    ramp_d(b, opt) = QuadraticRampHazard(b = 0.0, r = 0.0, w = 3 * b, trait_of = x -> 6 * b, optimum = opt)
    for T_d01 in (0.5, 1.0), has_k in (false, true)
        for (cs, Alg) in configs_d, tol in (0.0, 1e-10)
            p = Pd(
                [Fd(7, 1.0)];
                tspan = (0.0, T_d01),
                birth_rate = (r, s, t) -> 7 * r.mark,
                crowding_integral = ramp_d(Cd(7), ramp_hold_optimum(speed = 12 * Cd(7), stop = 0.5)),
                hazard_knots_fn = has_k ? (e -> (0.5,)) : nothing,
                clock_structure = cs,
            )
            sv = T_d01 == 0.5 ? [0.0, 0.5] : [0.0, 0.5, 1.0]
            s = solve(p, Alg(tie_tol = tol); save_events = true, saveat = sv, census_timing = :post_action)
            @test length(s.events) == 2
            @test s.events[1].kind === :birth && s.events[2].kind === :death_crowding && s.events[2].time == 0.5
            @test s.n == (T_d01 == 0.5 ? [1, 1] : [1, 1, 1])
        end
    end

    # D01-B: Early environment replacement at 1e-6 (260/262-bit denominators) preserves stationary birth & intrinsic action precedence
    opt_d01(b, t_stop) = (optimum = ramp_hold_optimum(speed = 12 * b, stop = t_stop),)
    for (cs, Alg) in configs_d, tol in (0.0, 1e-10)
        b22 = Bd(22)
        ab = MarkedAction(1e-6, c -> set_environment!(c, opt_d01(b22, 0.5)))
        sb = solve(Pd([Fd(22)]; environment = opt_d01(b22, 2.0), birth_hazard = ramp_d(b22, nothing),
                      actions = [ab], clock_structure = cs), Alg(tie_tol = tol); save_events = true)
        @test [(e.kind, e.time) for e in sb.events] == [(:action, 1e-6), (:birth, 0.5)]

        d22 = Dd(22)
        ad = MarkedAction(1e-6, c -> set_environment!(c, opt_d01(d22, 0.5)))
        sd = solve(Pd([Fd(22)]; environment = opt_d01(d22, 2.0), intrinsic_hazard = ramp_d(d22, nothing),
                      actions = [ad, MarkedAction(0.5, c -> cull!(c, r -> true))], clock_structure = cs),
                   Alg(tie_tol = tol); save_events = true)
        @test [(e.kind, e.time) for e in sd.events] == [(:action, 1e-6), (:cull, 0.5), (:action, 0.5)]
    end

    # D02: Successful scalar deadlines reconcile exact crossing coordinates across census boundaries & historical Newick
    d02_cases = (
        (:birth, 4, 0.04, 1.0, :pre_action, [1, 1], "(ind_2:0.0,ind_1:0.0);"),
        (:crowd, 1, 0.015, 1.0, :pre_action, [1, 1], "(ind_1:1.0);"),
        (:birth, 7, 0.05, 1.01, :post_action, [1, 2], "(ind_2:0.0,ind_1:0.0);"),
    )
    for (chan, fid, x, T_end, ctim, exp_n, exp_nwk) in d02_cases
        v = chan === :birth ? Bd(fid) : Cd(fid)
        rate_fn = t -> t < x ? 2 * v : (t < 2 * x ? 0.0 : v)
        ks = T_end == 1.0 ? [x, 2 * x] : [x, 2 * x, 1.0]
        kw_ch = chan === :birth ? (; birth_rate = (r, s, t) -> rate_fn(t)) : (; crowding_rate = (s, t) -> rate_fn(t))
        for (cs, Alg) in configs_d, tol in (0.0, 1e-10)
            p = Pd([Fd(fid)]; tspan = (0.0, T_end), hazard_knots_fn = e -> ks, clock_structure = cs, kw_ch...)
            s = solve(p, Alg(tie_tol = tol); saveat = [0.0, 1.0], save_events = true, save_pedigree = true, census_timing = ctim)
            @test length(s.events) == 1 && s.events[1].time == 1.0
            @test s.n == exp_n
            @test to_newick(s; t_end = 1.0) == exp_nwk
        end
    end

    # D03: Legacy arity-12 constructor on MaxIters truncated solve does not fabricate t_reached = tspan[2]
    p_d03 = Pd([Fd(1), Fd(2)]; birth_rate = (r, s, t) -> 2 * Bd(r.id))
    s_d03 = solve(p_d03, MarkedScanSolver(max_events = 1); save_events = true)
    @test s_d03.retcode == SciMLBase.ReturnCode.MaxIters && s_d03.t_reached == 0.5 && !s_d03.t_reached_complete
    args12 = ntuple(i -> getfield(s_d03, i), 12)
    for z in (MarkedPopulationSolution(args12...), typeof(s_d03)(args12...))
        @test z.t_reached == 0.5 && !z.t_reached_complete
        @test_throws ArgumentError to_newick(z)
        @test_throws ArgumentError to_newick(z; t_end = 0.5)
        @test_throws ArgumentError to_newick(z; t_end = 0.75)
        @test to_newick(z; t_end = 0.25) == "(ind_1:0.25,ind_2:0.25);"
    end

    # D04: Legacy arity-10 constructor on sparse saveat does not silently truncate recorded later births
    s_d04 = solve(Pd([Fd(1)]; birth_rate = (r, s, t) -> Bd(1)), MarkedScanSolver(); saveat = [0.0, 0.5], save_events = true)
    args10 = ntuple(i -> getfield(s_d04, i), 10)
    for z in (MarkedPopulationSolution(args10...), typeof(s_d04)(args10...))
        @test z.t_reached == 1.0 && !z.t_reached_complete
        @test_throws ArgumentError to_newick(z)
        @test to_newick(z; t_end = 0.5) == "(ind_1:0.5);"
    end

    # D05: Conservative completion rejection uses uncertainty-aware diagnostic wording
    p_d05 = Pd([Fd(1), Fd(2)]; birth_rate = (r, s, t) -> r.id == 1 ? 2 * Bd(1) : Bd(2))
    s_d05 = solve(p_d05, MarkedScanSolver(max_events = 1); saveat = [0.0, 0.5, 1.0], save_events = true)
    @test s_d05.retcode == SciMLBase.ReturnCode.MaxIters && s_d05.t_reached == 0.5 && s_d05.t_reached_complete
    for n_args in (10, 12, 14)
        args_n = ntuple(i -> getfield(s_d05, i), n_args)
        for z in (MarkedPopulationSolution(args_n...), typeof(s_d05)(args_n...))
            err_d05 = try
                to_newick(z)
                nothing
            catch ex
                ex
            end
            @test err_d05 isa ArgumentError
            msg_d05 = sprint(showerror, err_d05)
            @test occursin("not certified", msg_d05)
            @test !occursin("before completing simultaneous events", msg_d05)
        end
    end
end
