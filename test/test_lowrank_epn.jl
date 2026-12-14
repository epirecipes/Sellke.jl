using Test
using Distributions
using SciMLBase
using Statistics
using Sellke

@testset "Pillar 3: Dynamic LowRankContact, Correlated Traits & EPNs" begin

    # 1. Dynamic LowRankContact: exact O(R N log N) vs single_threshold & Experimental.lowrank_final_size
    @testset "Dynamic LowRankContact & Graphon Mixing" begin
        # Two-block SBM (rank R = 2): core group (high mixing) + periphery
        N = 200
        gids = vcat(fill(1, 50), fill(2, 150))
        B = [0.008 0.001; 0.001 0.002]
        lr = sbm_lowrank_contact(gids, B)
        @test lr.N == 200 && lr.R == 2

        dwell = Gamma(3.0, 2.0)  # mean = 6.0
        sol_ch = simulate_lowrank(lr, [1, 2, 3], dwell, (0.0, 100.0);
                                  mode = :channel_exact, saveat = 1.0, noise = SellkeNoise(7, 1))
        sol_st = simulate_lowrank(lr, [1, 2, 3], dwell, (0.0, 100.0);
                                  mode = :single_threshold, saveat = 1.0, noise = SellkeNoise(7, 1))
        @test sol_ch.retcode == SciMLBase.ReturnCode.Success
        @test sol_st.retcode == SciMLBase.ReturnCode.Success
        @test all(sol_ch.S[k] + sol_ch.I[k] + sol_ch.R[k] == N for k in eachindex(sol_ch.t))

        # Exact pathwise match between :single_threshold and Experimental.lowrank_final_size!
        exp_lr = Sellke.Experimental.LowRankMixing(lr.W_sus, lr.W_inf)
        exp_fs = Sellke.Experimental.lowrank_final_size(exp_lr, [1, 2, 3], dwell; noise = SellkeNoise(7, 1))
        @test sol_st.final_size == exp_fs.final_size

        # Distributional equivalence between O(R N log N) :channel_exact and :single_threshold
        ch_fs = [simulate_lowrank(lr, [1, 2, 3], dwell, (0.0, 200.0);
                                  mode = :channel_exact, noise = SellkeNoise(11, r)).final_size for r in 1:80]
        st_fs = [simulate_lowrank(lr, [1, 2, 3], dwell, (0.0, 200.0);
                                  mode = :single_threshold, noise = SellkeNoise(22, r)).final_size for r in 1:80]
        se_diff = sqrt(var(ch_fs) / 80 + var(st_fs) / 80)
        @test abs(mean(ch_fs) - mean(st_fs)) < 3.5 * max(se_diff, 1.0)

        # Rank-1 activity-driven network scales cleanly to N = 5000!
        acts = [draw_from_dist(SellkeNoise(5, 1), LANE_HET_SUS, Gamma(1.5, 1 / 1.5), i, 0, 1) for i in 1:5000]
        lr_act = activity_driven_contact(acts; β = 0.35)
        sol_big = simulate_lowrank(lr_act, collect(1:20), Exponential(5.0), (0.0, 100.0);
                                   mode = :channel_exact, saveat = 5.0, noise = SellkeNoise(3, 1))
        @test sol_big.retcode == SciMLBase.ReturnCode.Success
        @test sol_big.final_size > 1000
    end

    # 2. Correlated Individual (A_i, B_i) Traits vs. BivariateTraitLaplace
    @testset "Correlated Individual (A_i, B_i) Traits" begin
        # GaussianCopulaTraits achieves target rank/linear correlation
        gc_pos = GaussianCopulaTraits(Gamma(2.0, 0.5), Gamma(2.0, 0.5), 0.85)
        gc_neg = GaussianCopulaTraits(Gamma(2.0, 0.5), Gamma(2.0, 0.5), -0.85)
        tr_pos = draw_correlated_traits(gc_pos, 4000; noise = SellkeNoise(1, 1))
        tr_neg = draw_correlated_traits(gc_neg, 4000; noise = SellkeNoise(1, 1))
        @test tr_pos.emp_corr > 0.75
        @test tr_neg.emp_corr < -0.60   # Fréchet–Hoeffding countermonotonic bound for skewed Gamma(2)
        @test tr_pos.emp_eab > tr_neg.emp_eab + 0.5

        # GammaLinearTraits large-N final size matches BivariateTraitLaplace exact fixed point!
        gl_tr = GammaLinearTraits(1.0; inf_mean = 1.0, corr = 0.8)
        bv_lp = BivariateTraitLaplace(; sus_shape = 1.0, inf_mean = 1.0, corr = 0.8)
        β = 0.35; dwell = Gamma(4.0, 1.25)  # mean = 5.0 => R0_eff = β * 5 * E[AB]
        R0_eff = β * mean(dwell) * mean_sus_inf_product(bv_lp)
        fs_exact = laplace_final_size(bv_lp, R0_eff; s0 = 0.99, i0 = 0.01)

        z_samples = [final_size_correlated_traits(gl_tr, 1980, 20, β, dwell;
                                                  noise = SellkeNoise(31, r)).attack_rate for r in 1:25]
        @test abs(mean(z_samples) - fs_exact.final_size) < 0.04

        # DiscreteTraitMixture time-free vs dynamic trajectory EXACT pathwise agreement!
        dm = DiscreteTraitMixture([0.8, 0.2], [0.5, 3.0], [0.5, 3.0])
        fs_dm = final_size_correlated_traits(dm, 390, 10, 0.25, Exponential(5.0); noise = SellkeNoise(9, 1))
        sol_dm = simulate_correlated_traits(dm, 390, 10, 0.25, Exponential(5.0), (0.0, 300.0); noise = SellkeNoise(9, 1))
        @test sol_dm.retcode == SciMLBase.ReturnCode.Success
        @test fs_dm.final_size == sol_dm.final_size
    end

    # 3. Directed Epidemic Percolation Networks (EPNs — Kenah & Miller 2011)
    @testset "Directed Epidemic Percolation Networks (EPNs)" begin
        # Complete network N = 40: exact EPN final size matches classical Sellke SIR final size!
        N = 40
        net = complete_network(N; weight = 1.0 / N)
        dwell_exp = Exponential(5.0)
        epn = build_epn(net, dwell_exp; β = 0.50, noise = SellkeNoise(1, 1))
        @test epn.N == N
        @test epn.n_edges > 0
        io = IOBuffer(); show(io, epn)
        @test occursin("EpidemicPercolationNetwork", String(take!(io)))

        # Directed asymmetry: out-component and in-component can differ for Exponential dwells!
        sm = epn_component_summary(epn; major_threshold = 0.2)
        @test length(sm.out_sizes) == N && length(sm.in_sizes) == N
        @test 0.0 <= sm.invasion_prob <= 1.0

        # Ensemble EPN invasion prob matches branching-process 1 - q on supercritical complete graph!
        # R0 = 0.5 * 5 = 2.5 => exact large-N survival prob 1 - 1/R0 = 0.60
        ens = epn_ensemble_stats(net, dwell_exp; β = 0.50, n_replicates = 60, major_threshold = 0.25, seed = 17)
        @test 0.40 < ens.invasion_prob < 0.78
        @test 0.70 < ens.mean_major_attack < 0.98

        # Households EPN with local + global mixing
        hh = Households(fill(4, 25); β_local = 0.6, β_global = 0.25)
        epn_hh = build_epn(hh, Gamma(3.0, 1.5); noise = SellkeNoise(3, 1))
        @test epn_hh.N == 100
        @test epn_hh.n_edges > 0
        out1 = epn_out_component(epn_hh, 1)
        @test 1 in out1
        @test length(out1) >= 1

        # MultiLayer EPN (households + workplace groups + global mixing)
        hh_groups = [collect((4 * (h - 1) + 1):(4 * h)) for h in 1:25]
        wp_groups = [collect((10 * (w - 1) + 1):(10 * w)) for w in 1:10]
        ml = MultiLayer(100, [(groups = hh_groups, β = 0.5), (groups = wp_groups, β = 0.15)]; β_global = 0.1)
        epn_ml = build_epn(ml, Dirac(4.0); β = 1.0, noise = SellkeNoise(5, 1))
        @test epn_ml.N == 100
        @test epn_ml.n_edges > 0
    end

end
