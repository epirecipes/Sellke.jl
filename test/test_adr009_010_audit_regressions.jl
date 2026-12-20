using Test
using Sellke
using Catalyst
using Distributions
using SciMLBase
using Sellke.Experimental

@testset "Codex GPT-6.3 Astra Audit Regressions (ADR-009 & ADR-010: F01–F39)" begin
    @testset "F01–F05: Integrated hazards & numerical inversion" begin
        # F01: extreme tiny-v, tiny-w, tiny-target roots
        inv_seg = Sellke.Experimental._invert_quad_ramp_seg
        int_seg = Sellke.Experimental._quad_ramp_seg_integral

        hit1, u1 = inv_seg(1.0, 1.0, 1e-20, 0.0, 1.0, 1e-16)
        @test hit1 && isapprox(u1, 2e-16; rtol = 1e-6)

        hit2, u2 = inv_seg(1.0, 1.0, 1e-20, 1.0, 1.0, 1e-16)
        @test hit2 && isapprox(u2, 2e-16 / 3.0; rtol = 1e-6)

        hit3, u3 = inv_seg(1.0, 1.0, 1.0, 1.0, 1e-15, 0.1)
        @test hit3 && isapprox(int_seg(u3, 1.0, 1.0, 1.0, 1e-15), 0.1; rtol = 1e-11)

        hit4, u4 = inv_seg(1.0, 1.0, 1.0, 0.0, 1e-310, 0.1)
        @test hit4 && isapprox(u4, 2e-311; rtol = 1e-6)
        @test isapprox(int_seg(u4, 1.0, 1.0, 0.0, 1e-310), 0.1; rtol = 1e-11)

        # F02: overflow/underflow-safe integral & inversion (never Inf*0=NaN or (true, NaN))
        hit5, u5 = inv_seg(1.0, 1e154, 0.0, 0.0, 1e308, 0.1)
        @test hit5 && isapprox(u5, 0.2; rtol = 1e-12)

        hit6, u6 = inv_seg(1.0, 1.0, 1.0, 1.0, 1e308, 0.1)
        @test hit6 && isfinite(u6) && isapprox(u6, 0.1; rtol = 1e-12)

        @test int_seg(1.0, 0.0, 0.0, 1.0, 1e-310) == 1.0

        # F03: multi-knot endpoint crossing consistency with hazard_integral
        opt_k = PiecewiseLinearOptimum(collect(0.0:4.0), zeros(5))
        hk = QuadraticRampHazard(; b = 0.05, r = 0.0, w = 1.0, optimum = opt_k)
        H4 = hazard_integral(hk, 0.0, 0.0, 4.0, nothing)
        hit_k, tk = invert_hazard(hk, 0.0, 0.0, 4.0, H4, nothing)
        @test hit_k && isapprox(tk, 4.0; atol = 1e-12)

        # F04: leftmost crossing on hazard plateau (and Scan == Heap parity)
        h_plat = (z, a, b, env) -> min(b, 1.0) - min(a, 1.0)
        hit_p, tp = invert_hazard(h_plat, 0.0, 0.0, 2.0, 1.0, nothing)
        @test hit_p && isapprox(tp, 1.0; atol = 1e-12)

        prob_plat = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 2.0),
            birth_rate = (p, s, t) -> 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            intrinsic_hazard = (z, a, b, e) -> 1.602561400444967 * (min(b, 1.0) - min(a, 1.0)),
            actions = [MarkedAction(1.0, ctx -> nothing; invalidates = :none)],
            noise = SellkeNoise(1, 1),
        )
        sp_s = solve(prob_plat, MarkedScanSolver(); save_events = true)
        sp_h = solve(prob_plat, MarkedHeapSolver(); save_events = true)
        @test length(sp_s.events) == length(sp_h.events)
        d_s = [e.time for e in sp_s.events if e.kind === :death_intrinsic]
        d_h = [e.time for e in sp_h.events if e.kind === :death_intrinsic]
        @test length(d_s) == 1 && length(d_h) == 1 && isapprox(d_s[1], 1.0; atol = 1e-9) && isapprox(d_h[1], 1.0; atol = 1e-9)

        # F05: non-finite env overrides fail supports & _resolve_quad_params
        h_env = QuadraticRampHazard(; b = 1.0, r = 0.0, w = 1.0, optimum = nothing)
        prob_infw = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 1.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> p.mark,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            intrinsic_hazard = h_env,
            environment = (optimum = ramp_hold_optimum(speed = 1.0), b = 3.0, r = 0.0, w = Inf),
        )
        @test !supports(prob_infw, MarkedHeapSolver()).supported
        @test_throws ArgumentError solve(prob_infw, MarkedHeapSolver())
    end

    @testset "F06–F20: Marked solver clock semantics, parity & replay" begin
        # F06: hazard_knots_fn step birth rate changing from 0 -> 2 at t = 0.5
        prob_knot = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.5),
            birth_rate = (p, s, t) -> t < 0.5 ? 0.0 : 2.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            hazard_knots_fn = env -> (0.5,),
            noise = SellkeNoise(1, 1),
        )
        sk_s = solve(prob_knot, MarkedScanSolver(); save_events = true)
        sk_h = solve(prob_knot, MarkedHeapSolver(); save_events = true)
        @test sk_s.n[end] > 1 && sk_s.n == sk_h.n && sk_s.n_events == sk_h.n_events

        # F07: Heap callbacks receive valid living state.individuals (never empty_indivs)
        prob_cb = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 1.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> Float64(p.mark),
            offspring_mark = (p, q, s, t, d) -> isempty(s.individuals) ? nothing : 0.0,
            crowding_rate = (s, t) -> 0.5 * length(s.individuals),
            noise = SellkeNoise(1, 1),
        )
        scb_s = solve(prob_cb, MarkedScanSolver(); save_events = true)
        scb_h = solve(prob_cb, MarkedHeapSolver(); save_events = true)
        @test scb_s.n == scb_h.n && scb_s.n_events == scb_h.n_events && scb_h.n_events > 0

        # F09: 1-ULP horizon exact Scan == Heap parity
        prob_ulp = MarkedPopulationProblem(
            initial_individuals = [founder_individual(i, 1.0) for i in 1:2],
            tspan = (0.0, 0.1917054951670151),
            birth_rate = (p, s, t) -> Float64(p.mark),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = SellkeNoise(1, 29),
        )
        su_s = solve(prob_ulp, MarkedScanSolver(); census_timing = :post_action, save_events = true)
        su_h = solve(prob_ulp, MarkedHeapSolver(); census_timing = :post_action, save_events = true)
        @test su_s.n == su_h.n && su_s.n_events == su_h.n_events

        # F10: zero-length interval at t = 1e16 produces ZERO stochastic events
        prob_zero = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 1.0)],
            tspan = (1e16, 1e16),
            birth_rate = (p, s, t) -> Float64(p.mark),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = SellkeNoise(1, 1),
        )
        sz_s = solve(prob_zero, MarkedScanSolver(); save_events = true)
        sz_h = solve(prob_zero, MarkedHeapSolver(); save_events = true)
        @test sz_s.n_events == 0 && sz_h.n_events == 0

        # F11: crowding tie-breaking at t = 1e16 agrees between Scan and Heap (Founder 2 dies first)
        prob_1e16 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(i, 0.0) for i in 1:2],
            tspan = (1e16, 1e16 + 4.0),
            birth_rate = (p, s, t) -> 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            crowding_rate = LinearCrowdingRate(0.5),
            noise = SellkeNoise(1, 1),
        )
        s16_s = solve(prob_1e16, MarkedScanSolver(); save_events = true)
        s16_h = solve(prob_1e16, MarkedHeapSolver(); save_events = true)
        @test [e.subject_id for e in s16_s.events] == [e.subject_id for e in s16_h.events]
        @test s16_s.events[1].subject_id == founder_lineage_key(2)

        # F12: duplicate founder_id introduction rejected
        prob_dup = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 1.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            actions = [MarkedAction(0.0, c -> introduce!(c, 1.0; founder_id = 1); can_introduce = true)],
        )
        @test_throws ArgumentError solve(prob_dup, MarkedScanSolver())
        @test_throws ArgumentError solve(prob_dup, MarkedHeapSolver())

        # F13: historical census crowding_clock & detached individual snapshots
        prob_cclk = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            crowding_rate = LinearCrowdingRate(1.0),
            census_fn = s -> s.crowding_clock,
            noise = SellkeNoise(1, 2),
        )
        # Pick a noise seed where founder survives past 1.0, or use huge K=100
        prob_cclk2 = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            crowding_rate = LinearCrowdingRate(100.0),
            census_fn = s -> (c = s.crowding_clock, indivs = s.individuals),
            actions = [MarkedAction(0.75, ctx -> cull!(ctx, r -> true))],
            noise = SellkeNoise(1, 1),
        )
        sc_s = solve(prob_cclk2, MarkedScanSolver(); saveat = 0.5)
        sc_h = solve(prob_cclk2, MarkedHeapSolver(); saveat = 0.5)
        @test isapprox(sc_s.census[1].c, 0.0; atol = 1e-12) && isapprox(sc_s.census[2].c, 0.005; atol = 1e-12)
        @test isapprox(sc_h.census[2].c, 0.005; atol = 1e-12)
        # Historical snapshot at t=0.0 must remain alive==true even after cull at t=0.75!
        @test sc_s.census[1].indivs[1].alive == true
        @test sc_h.census[1].indivs[1].alive == true

        # F14: post-extinction scheduled actions still execute & can_introduce=false enforced
        prob_extact = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            environment = 0,
            census_fn = s -> s.environment,
            actions = [
                MarkedAction(0.5, c -> cull!(c, r -> true)),
                MarkedAction(0.75, c -> set_environment!(c, 1)),
            ],
        )
        se_s = solve(prob_extact, MarkedScanSolver(); save_events = true)
        se_h = solve(prob_extact, MarkedHeapSolver(); save_events = true)
        @test se_s.census[end] == 1 && se_h.census[end] == 1
        @test count(e -> e.kind === :action, se_s.events) == 2
        @test count(e -> e.kind === :action, se_h.events) == 2

        prob_badintro = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            actions = [MarkedAction(0.5, c -> introduce!(c, 1.0); can_introduce = false)],
        )
        @test_throws ArgumentError solve(prob_badintro, MarkedScanSolver())
        @test_throws ArgumentError solve(prob_badintro, MarkedHeapSolver())

        # F15: tied actions introducing individual before env update succeed in Heap & Scan
        prob_tied = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> p.mark == 0.0 ? 0.0 : Float64(s.environment),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            environment = nothing,
            actions = [
                MarkedAction(0.0, c -> introduce!(c, 1.0); can_introduce = true),
                MarkedAction(0.0, c -> set_environment!(c, 0.0)),
            ],
        )
        st_s = solve(prob_tied, MarkedScanSolver())
        st_h = solve(prob_tied, MarkedHeapSolver())
        @test st_s.n[end] == 2 && st_h.n[end] == 2

        # F16: simultaneous events at t=1.0 with post_action census match final population
        noise_sim = SellkeNoise(1, 1)
        e1 = draw_exp(noise_sim, LANE_MARK_BIRTH, founder_lineage_key(1), 1)
        e2 = draw_exp(noise_sim, LANE_MARK_BIRTH, founder_lineage_key(2), 1)
        prob_sim = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, e1), founder_individual(2, e2)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> Float64(p.mark),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            noise = noise_sim,
        )
        ssim_s = solve(prob_sim, MarkedScanSolver(); census_timing = :post_action)
        ssim_h = solve(prob_sim, MarkedHeapSolver(); census_timing = :post_action)
        @test ssim_s.n[end] == length(ssim_s.individuals) == 4
        @test ssim_h.n[end] == length(ssim_h.individuals) == 4

        # F17: scalar saveat on large t0 preserves all 9 points
        ts_big = Sellke.Experimental._resolve_saveat(0.25, 1e12, 1e12 + 2.0)
        @test length(ts_big) == 9

        # F18: mutable environment isolated across repeat solves
        prob_mutenv = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            environment = [0],
            census_fn = s -> s.environment[1],
            actions = [MarkedAction(0.5, c -> (c.environment[1] += 1))],
        )
        @test solve(prob_mutenv, MarkedHeapSolver()).census == [0, 1]
        @test solve(prob_mutenv, MarkedHeapSolver()).census == [0, 1]

        # F19: LinearCrowdingRate(1e-310) overflow validated consistently in both solvers
        prob_ovf = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            crowding_rate = LinearCrowdingRate(1e-310),
        )
        @test_throws DomainError solve(prob_ovf, MarkedScanSolver())
        @test_throws DomainError solve(prob_ovf, MarkedHeapSolver())

        # F20: supports checks coupling_guarantee vs equivalence & rejects future-born living founders
        prob_marg = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            coupling_guarantee = :marginal_only,
        )
        @test !supports(prob_marg, MarkedHeapSolver(), :lineage_replay).supported
        @test supports(prob_marg, MarkedHeapSolver(), :marginal).supported
        @test_throws ArgumentError MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0; birth_time = 5.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
        )
    end

    @testset "F21–F29: Marked rules, biparental enforcement, pedigree & iterative Newick" begin
        # F21: @marked_rules rejects mismatched stoichiometry / stray untagged atoms
        @test_throws ArgumentError begin
            @marked_rules begin
                1.0, X:p --> X
            end
        end
        @test_throws ArgumentError begin
            @marked_rules begin
                1.0, X:p --> X:p + X:p + X
            end
        end
        @test_throws ArgumentError begin
            @marked_rules begin
                1.0, X:p + X:q --> X:p + X:q + X:p
            end
        end

        # F22: biparental rules abort when mate_selector returns nothing & reject non-living mate
        bip_r = @marked_rules begin
            2.0, X:p1 + X:p2 --> X:p1 + X:p2 + X:(p1, p2)
            ConstantHazard(0.0), X:p --> ∅
        end
        prob_nomate = MarkedPopulationProblem(
            bip_r;
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 2.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            mate_selector = (args...) -> nothing,
            noise = SellkeNoise(1, 1),
        )
        snm_s = solve(prob_nomate, MarkedScanSolver(); save_pedigree = true)
        snm_h = solve(prob_nomate, MarkedHeapSolver(); save_pedigree = true)
        @test snm_s.n[end] == 1 && snm_h.n[end] == 1 && isempty(snm_h.pedigree)

        ghost = founder_individual(999, 0.0)
        prob_ghost = MarkedPopulationProblem(
            bip_r;
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 2.0),
            offspring_mark = (p, q, s, t, d) -> 0.0,
            mate_selector = (args...) -> ghost,
            noise = SellkeNoise(1, 1),
        )
        @test_throws ArgumentError solve(prob_ghost, MarkedScanSolver())
        @test_throws ArgumentError solve(prob_ghost, MarkedHeapSolver())

        # F23: culls logged as :cull events and recovered in pedigree_summary
        prob_cull = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            actions = [MarkedAction(0.5, c -> cull!(c, r -> true))],
        )
        scull = solve(prob_cull, MarkedHeapSolver(); save_events = true, save_pedigree = true)
        @test any(e -> e.kind === :cull && e.subject_id == founder_lineage_key(1), scull.events)
        @test pedigree_summary(scull).n_total == 1
        @test pedigree_summary(scull).n_extinct == 1

        # F24 & F25: founder birth_time independent of saveat, authoritative intro time, historical guard
        prob_saveat = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 10.0),
            birth_rate = (p, s, t) -> 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            intrinsic_hazard = ConstantHazard(1.0),
            noise = SellkeNoise(1, 1),
        )
        s_late = solve(prob_saveat, MarkedHeapSolver(); saveat = [5.0, 10.0], save_events = true)
        nodes_late = Sellke.Experimental._reconstruct_pedigree_nodes(s_late)
        @test nodes_late[1].birth_time == 0.0 && nodes_late[1].death_time < 5.0

        # F25 historical extant_only without save_events rejects cleanly
        prob_hist = MarkedPopulationProblem(
            initial_individuals = [founder_individual(1, 0.0)],
            tspan = (0.0, 5.0),
            birth_rate = (p, s, t) -> 0.8,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            intrinsic_hazard = ConstantHazard(0.5),
            noise = SellkeNoise(12, 1),
        )
        s_noev = solve(prob_hist, MarkedHeapSolver(); save_pedigree = true, save_events = false)
        if pedigree_summary(s_noev).n_extinct > 0
            @test_throws ArgumentError to_newick(s_noev; t_end = 2.0, extant_only = true)
        end

        # F26: non-birth-time topological sort handles equal-timestamp parent/child (ID 3 parent of ID 2)
        f1 = IndividualRecord(1, founder_lineage_key(1), 0.0; birth_time = 0.0, alive = false)
        r2 = IndividualRecord(2, child_lineage_key(child_lineage_key(founder_lineage_key(1), 1), 1), 0.0;
                              parent1 = 3, birth_time = 1.0, alive = true)
        ped_tie = [
            PedigreeEdge{Int}(3, 1, nothing, 1.0, 1),
            PedigreeEdge{Int}(2, 3, nothing, 1.0, 1),
        ]
        sol_tie = MarkedPopulationSolution{Int, Float64, Int}(
            [0.0, 2.0], [1, 1], [1, 1], nothing, [r2], ped_tie,
            SciMLBase.ReturnCode.Success, nothing, 2, :lineage_keyed, (0.0, 2.0), [f1],
        )
        @test pedigree_summary(sol_tie).max_depth == 2
        nwk_tie = to_newick(sol_tie; extant_only = true)
        @test nwk_tie != "();" && occursin("ind_", nwk_tie)

        # F27: selfing counts +2 parental contributions
        f_self = IndividualRecord(1, founder_lineage_key(1), 0.0; birth_time = 0.0, alive = true)
        c_self = IndividualRecord(2, child_lineage_key(founder_lineage_key(1), 1), 0.0;
                                  parent1 = 1, parent2 = 1, birth_time = 0.5, alive = true)
        sol_self = MarkedPopulationSolution{Int, Float64, Int}(
            [0.0, 1.0], [1, 2], [1, 2], nothing, [f_self, c_self],
            [PedigreeEdge{Int}(2, 1, 1, 0.5, 1)],
            SciMLBase.ReturnCode.Success, nothing, 1, :lineage_keyed, (0.0, 1.0), [f_self],
        )
        @test offspring_counts(sol_self)[1] == 2
        @test pedigree_summary(sol_self).mean_offspring == 1.0

        # F28: deep 25,000-node extant clonal chain succeeds without StackOverflowError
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
        @test endswith(nwk_deep, ";") && count(==('('), nwk_deep) == count(==(')'), nwk_deep)

        # F29: explicit founder_id introduction path is (Int128(fid), Int[]) & high UInt64 founder works
        big_fid = UInt64(1) << 63
        f_big = founder_individual(big_fid, 0.0; track_path = true)
        @test f_big.lineage_path == (Int128(big_fid), Int[])
        prob_path = MarkedPopulationProblem(
            initial_individuals = [f_big],
            tspan = (0.0, 1.0),
            birth_rate = (p, s, t) -> 0.0,
            offspring_mark = (p, q, s, t, d) -> 0.0,
            actions = [MarkedAction(0.5, c -> introduce!(c, 0.0; founder_id = 3); can_introduce = true)],
        )
        spath = solve(prob_path, MarkedHeapSolver(); track_lineage_paths = true)
        intro_rec = first(r for r in spath.individuals if r.lineage == founder_lineage_key(3))
        @test intro_rec.lineage_path == (Int128(3), Int[])
    end

    @testset "F32–F39: Structural hashing, stratification, DSL & donor guards" begin
        # F32: LineageAtom structural hashing matches equality; stratified RHS matches Catalyst
        a1 = LineageAtom(:I, [:p])
        a2 = LineageAtom(:I, [:p])
        @test isequal(a1, a2) && hash(a1) == hash(a2) && haskey(Dict(a1 => 1), a2)

        rn_seir = @sellke_network begin
            β, S + I:p --> I:p + E:p
            γ, I:p --> R:p
        end
        rn_age = stratify(rn_seir, :age => [:child, :adult]; mixing = [1.0 1.0; 1.0 1.0])
        cross_lr = first(lr for lr in values(get_lineage_rules(rn_age))
                         if lr.role == :transmission && lr.resources == [:S_child] && lr.donor_species == :I_adult)
        @test cross_lr.lhs == [LineageAtom(:S_child, Symbol[]), LineageAtom(:I_adult, [:p])]
        @test cross_lr.rhs == [LineageAtom(:I_adult, [:p]), LineageAtom(:E_child, [:p])]

        # F33: untagged catalyst S:s + I --> E:s + I lifts I to I_adult on both LHS & RHS
        rn_uncat = @sellke_network begin
            β, S:s + I --> E:s + I
            γ, I --> R
        end
        rn_uncat_age = stratify(rn_uncat, :age => [:child, :adult]; mixing = [1.0 1.0; 1.0 1.0])
        cross_u = first(lr for lr in values(get_lineage_rules(rn_uncat_age))
                        if any(a -> a.species == :S_child, lr.lhs) && any(a -> a.species == :I_adult, lr.lhs))
        @test any(a -> a.species == :I_adult && isempty(a.tags), cross_u.rhs)
        @test any(a -> a.species == :E_child && a.tags == [:s], cross_u.rhs)

        # F34: unconsumed catalysts excluded from resources
        _, r_mod = parse_lineage_reaction(:(S + I:p + M --> I:p + I:p + M))
        @test r_mod.resources == [:S] && r_mod.role == :transmission
        _, r_bmod = parse_lineage_reaction(:(X:p + M --> X:p + X:p + M))
        @test isempty(r_bmod.resources) && r_bmod.role == :birth

        # F35: symbol-valued @for variables work as lineage tags
        rn_symfor = @sellke_network begin
            @for g in (:child, :adult) begin
                β, S_g + I_g:g --> I_g:g + I_g:g
                γ, I_g:g --> R_g:g
            end
        end
        @test length(get_lineage_rules(rn_symfor)) == 4

        # F37: driven modifier M still rejected by TransmissionTree even with tagged donor I:p
        rn_drv = @sellke_network begin
            β, S + I:p + M --> I:p + I:p + M
            γ, I:p --> R:p
            δ, M + I --> R + I
        end
        p_drv = SellkeProblem(rn_drv, [:S => 20, :I => 2, :R => 0, :M => 3], (0.0, 5.0),
                              [:β => 0.01, :γ => 0.3, :δ => 0.01]; noise = SellkeNoise(1, 1))
        s_drv = @test_logs (:warn, r"driven infectious donor") solve(p_drv, SellkeIndividual(); save_transmission_tree = true)
        @test s_drv.transmission_tree === nothing

        # F38: mismatched offspring species rejected by TransmissionTree
        rn_mis = @sellke_network begin
            β, S + I:p + M:q --> I:p + M:p + I:q
            γ, I --> R
            μ, M --> ∅
        end
        p_mis = SellkeProblem(rn_mis, [:S => 20, :I => 2, :R => 0, :M => 3], (0.0, 5.0),
                              [:β => 0.01, :γ => 0.3, :μ => 0.1]; noise = SellkeNoise(1, 1))
        s_mis = @test_logs (:warn, r"does not match net infection destination") solve(p_mis, SellkeIndividual(); save_transmission_tree = true)
        @test s_mis.transmission_tree === nothing

        # F39: biparental infection rule rejected by TransmissionTree (no silent single-donor fallthrough)
        rn_bipinf = @sellke_network begin
            β, S:s + I:p --> I:p + I:(s, p)
            γ, I --> R
        end
        p_bi = SellkeProblem(rn_bipinf, [:S => 20, :I => 2, :R => 0], (0.0, 5.0),
                             [:β => 0.01, :γ => 0.3]; noise = SellkeNoise(1, 1))
        s_bi = @test_logs (:warn, r"requires a uniparental donor") solve(p_bi, SellkeIndividual(); save_transmission_tree = true)
        @test s_bi.transmission_tree === nothing
    end
end
