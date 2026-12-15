using Test
using Catalyst
using Distributions
using JumpProcesses
using Random
using SciMLBase
using Statistics
using Sellke

@testset "Round 14 Review Regressions" begin

    @testset "R14-H1: Infinite-scale exits & absorbing_occ epoch reactivation/carry" begin
        # 1. Exponential(1/γ) at γ = 0 starts inactive, wakes up when γ becomes positive
        rn_infexp = @sellke_network begin
            β / N, S + I --> 2I
            ~ Exponential(1.0 / γ), I --> R
        end
        iv_wake = ScheduledIntervention(2.0, [:γ => 2.0]; carry_autonomous = true)
        prob_infexp = SellkeProblem(rn_infexp, [:S => 0, :I => 20, :R => 0], (0.0, 20.0),
                                    [:β => 0.0, :γ => 0.0, :N => 20.0]; interventions = [iv_wake])
        sol_h = solve(prob_infexp, SellkeHybrid(CalendarTimeInversion()); seed = 1401)
        @test sol_h[:R][end] == 20
        sol_d = solve(prob_infexp, SellkeDiscrete(; dt = 0.25); seed = 1401)
        @test sol_d[:R][end] == 20

        # 2. Competing chronic Dirac(Inf) + treatment exit γ=0 -> γ=1 under carry_autonomous=true
        rn_chr_base = @reaction_network begin
            β / N, S + I --> 2I
            γ_r, I --> R
            γ, I --> T
        end
        rn_chr = with_sellke(rn_chr_base; exits = [(:I => :R) => Dirac(Inf)])
        iv_t = ScheduledIntervention(5.0, [:γ => 1.0]; carry_autonomous = true)
        prob_chr = SellkeProblem(rn_chr, [:S => 0, :I => 20, :R => 0, :T => 0], (0.0, 20.0),
                                 [:β => 0.0, :γ_r => 1.0, :γ => 0.0, :N => 20.0]; interventions = [iv_t])
        sol_ch = solve(prob_chr, SellkeHybrid(CalendarTimeInversion()); seed = 1402)
        @test sol_ch[:T][end] == 20
        @test sol_ch[:R][end] == 0
        sol_cd = solve(prob_chr, SellkeDiscrete(; dt = 0.25); seed = 1402)
        @test sol_cd[:T][end] == 20

        # 3. Unrelated intervention must NOT resample chronic branch occupants
        rn_br_chr = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        rn_br_chr_s = with_sellke(rn_br_chr; exits = [(:I => :R) => DiscreteNonParametric([0.5, Inf], [0.5, 0.5])])
        iv_unrel = ScheduledIntervention(2.0, [:β => 0.5]; carry_autonomous = true)
        prob_unrel = SellkeProblem(rn_br_chr_s, [:S => 0, :I => 40, :R => 0], (0.0, 10.0),
                                   [:β => 0.0, :γ => 1.0, :N => 40.0]; interventions = [iv_unrel])
        sol_noiv = solve(remake(prob_unrel; interventions = nothing), SellkeHybrid(CalendarTimeInversion()); seed = 1403)
        sol_iv = solve(prob_unrel, SellkeHybrid(CalendarTimeInversion()); seed = 1403)
        @test sol_iv[:I][end] == sol_noiv[:I][end]
        @test sol_iv[:I][end] > 0
    end

    @testset "R14-H2, H3, H4, M7: Volterra FLLN/FCLT zero-atom, cyclic p_init0, competing weights & grid" begin
        # R14-H4: Competing exits with zero atom + positive atom (no double counting of zero atom)
        rn_c0 = @reaction_network begin
            β / N, S + I --> 2I
            γ1, I --> R
            γ2, I --> D
        end
        rn_c0_s = with_sellke(rn_c0; exits = [
            (:I => :R) => DiscreteNonParametric([0.0, 2.0], [0.5, 0.5]),
            (:I => :D) => Dirac(0.05),
        ])
        prob_c0 = SellkeProblem(rn_c0_s, [:S => 0, :I => 100, :R => 0, :D => 0], (0.0, 0.2),
                                [:β => 0.0, :γ1 => 1.0, :γ2 => 1.0, :N => 100.0])
        flln_c0 = to_volterra_flln(prob_c0; dt = 0.1)
        @test isapprox(flln_c0[:R][2], 50.0; atol = 1e-6)
        @test isapprox(flln_c0[:D][2], 50.0; atol = 1e-6)
        @test isapprox(flln_c0[:I][2], 0.0; atol = 1e-6)

        # R14-H3: Cyclic autonomous graph with Dirac(0) cascade preserves 100% mass
        rn_cyc = @reaction_network begin
            β / N, S + I1 --> 2I1
            k12, I1 --> I2
            k21, I2 --> I1
            γ1, I1 --> R
        end
        rn_cyc_s = with_sellke(rn_cyc; exits = [
            (:I1 => :I2) => Dirac(2.0),
            (:I2 => :I1) => Dirac(0.0),
            (:I1 => :R)  => Dirac(0.0),
        ])
        prob_cyc = SellkeProblem(rn_cyc_s, [:S => 0, :I1 => 0, :I2 => 100, :R => 0], (0.0, 0.2),
                                 [:β => 0.0, :k12 => 1.0, :k21 => 1.0, :γ1 => 1.0, :N => 100.0])
        flln_cyc = to_volterra_flln(prob_cyc; dt = 0.1)
        @test isapprox(flln_cyc[:R][1], 100.0; atol = 1e-6)
        @test isapprox(flln_cyc[:R][2], 100.0; atol = 1e-6)
        @test isapprox(flln_cyc[:I1][2] + flln_cyc[:I2][2], 0.0; atol = 1e-6)

        # Singular probability-1 zero-time cycle rejected cleanly
        rn_sing = @reaction_network begin
            β / N, S + I1 --> 2I1
            k12, I1 --> I2
            k21, I2 --> I1
        end
        rn_sing_s = with_sellke(rn_sing; exits = [(:I1 => :I2) => Dirac(0.0), (:I2 => :I1) => Dirac(0.0)])
        prob_sing = SellkeProblem(rn_sing_s, [:S => 0, :I1 => 10, :I2 => 0], (0.0, 0.2),
                                  [:β => 0.0, :k12 => 1.0, :k21 => 1.0, :N => 10.0])
        @test_throws ArgumentError to_volterra_flln(prob_sing; dt = 0.1)

        # R14-H2: FCLT matches post-p_init0 initial state and has positive zero-atom binomial variance
        rn_f0 = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        rn_f0_s = with_sellke(rn_f0; exits = [(:I => :R) => DiscreteNonParametric([0.0, 2.0], [0.5, 0.5])])
        prob_f0 = SellkeProblem(rn_f0_s, [:S => 0, :I => 100, :R => 0], (0.0, 1.0),
                                [:β => 0.0, :γ => 1.0, :N => 100.0])
        fclt_f0 = to_volterra_fclt(prob_f0; dt = 0.1, n_paths = 200, seed = 1404)
        @test isapprox(fclt_f0.flln[:I][1], 50.0; atol = 1e-6)
        @test isapprox(fclt_f0.flln[:R][1], 50.0; atol = 1e-6)
        i_sp = findfirst(==(:I), fclt_f0.species_names)
        r_sp = findfirst(==(:R), fclt_f0.species_names)
        @test var(fclt_f0.paths[1, i_sp, :]) > 5.0   # exact variance is 100 * 0.5 * 0.5 = 25
        @test all(m -> isapprox(fclt_f0.paths[1, i_sp, m] + fclt_f0.paths[1, r_sp, m], 100.0; atol = 1e-9), 1:200)

        # R14-M7: FCLT grid consistency (dt = 0.0205 => 49 steps, no BoundsError)
        rn_sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_sir = SellkeProblem(rn_sir, [:S => 90, :I => 10, :R => 0], (0.0, 1.0),
                                 [:β => 0.5, :γ => 0.2, :N => 100.0])
        fclt_49 = to_volterra_fclt(prob_sir; dt = 0.0205, n_paths = 20, seed = 1405)
        @test length(fclt_49.t) == 50
    end

    @testset "R14-H5: Discrete network I1 -> I2 recompute skips j (no double-counting)" begin
        rn_i12 = @sellke_network begin
            β1, S + I1 --> I1 + I1
            β2, S + I2 --> I2 + I2
            ~ Dirac(1.0), I1 --> I2
            ~ Dirac(10.0), I2 --> R
        end
        net = NetworkContact(2, [(1, 2)])
        prob = SellkeProblem(rn_i12, [:S => 1, :I1 => 1, :I2 => 0, :R => 0], (0.0, 2.0),
                             [:β1 => 1.0, :β2 => 0.05])
        # Under probability mode with β1 = 1.0 (Inf hazard), I1 -> I2 at t = 1 triggers fallback recompute;
        # node 2 should NOT receive 2 * (-log1p(-0.05)) hazard!
        # Verify statistically over many replicates at step 2 with β1 = 0.0? Better: β1 = 1.0 on edge (1->2)
        # infects at step 1, so put I1 on node 1 with a 3-node graph: 1(I1) -> 2(S) with weight 1.0,
        # but I1 -> I2 at t = 1 while node 2 had Q > 0 and node 3(I1) has β1=1.0 -> use exp_survival with β1=1e-12 -> 0?
        # Even cleaner: β1 = 1.0 (p = 1.0 => Inf) on edge (1->3) and (1->2) with S(2) having susceptibility=0?
        # Use 2 steps with β1 = 1e-15 (finite) vs Inf: p_base = 1.0 on I1 -> 2, but 2 starts susceptible and I1 exits at t=0?
        # With Dirac(0.0) on I1 -> I2, node 1 transitions I1 -> I2 before step 1 with β1 = 1.0 (Inf) and β2 = 0.1!
        rn_i12_base = @reaction_network begin
            β1, S + I1 --> 2I1
            β2, S + I2 --> 2I2
            k12, I1 --> I2
            γ2, I2 --> R
        end
        rn_i12_0 = with_sellke(rn_i12_base; exits = [(:I1 => :I2) => Dirac(0.0), (:I2 => :R) => Dirac(10.0)])
        prob0 = SellkeProblem(rn_i12_0, [:S => 1, :I1 => 1, :I2 => 0, :R => 0], (0.0, 1.0),
                              [:β1 => 1.0, :β2 => 0.2, :k12 => 1.0, :γ2 => 0.1])
        # Exact infection probability in step 1 is 0.2 (not 1 - 0.8^2 = 0.36!)
        n_inf = count(r -> solve(prob0, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability,
                                                       contact = net, initial_infected = [1]);
                                 seed = 1406, replicate = r)[:S][end] == 0, 1:1000)
        @test 0.16 < n_inf / 1000 < 0.24
    end

    @testset "R14-H6: Discrete probability mode validation of mixed & explicit Markov exits" begin
        rn_mix = @sellke_network begin
            β, S + I --> 2I
            ~ Dirac(5.0), I --> R
            γ, I --> R
        end
        prob_mix = SellkeProblem(rn_mix, [:S => 0, :I => 10, :R => 0], (0.0, 1.0), [:β => 0.1, :γ => 1.0])
        @test_throws ArgumentError solve(prob_mix, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability))

        # All-zero @branch + external ~ Exponential(0.5) compiles to :markov with PassageSpec -> must throw in :probability mode
        rn_zb2 = @sellke_network begin
            p_inf / N, S + I --> 2I
            @branch I begin
                w1, ~ Gamma(2.0, 1.0), I --> R
            end
            ~ Exponential(0.5), I --> D
        end
        prob_zb2 = SellkeProblem(rn_zb2, [:S => 0, :I => 10, :R => 0, :D => 0], (0.0, 5.0),
                                 [:p_inf => 0.1, :w1 => 0.0, :N => 10.0])
        @test_throws ArgumentError solve(prob_zb2, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability))
    end

    @testset "R14-H7: build_ctmc_oracle rejects with_sellke rate overrides" begin
        rn = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        rn_ov = with_sellke(rn; exits = [(:I => :R) => Exponential(10.0)])
        prob_ov = SellkeProblem(rn_ov, [:S => 4, :I => 1, :R => 0], (0.0, 10.0),
                                [:β => 0.3, :γ => 1.0, :N => 5.0])
        @test_throws ArgumentError build_ctmc_oracle(prob_ov)
    end

    @testset "R14-H8: Inactive autonomous founders preserve AgeDensity initial ages" begin
        rn = @sellke_network begin
            β / N, S + I --> 2I
            @infectivity I(a) = a > 1.0 ? 2.0 : 0.0
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 10, :I => 1, :R => 0], (0.0, 0.5),
                             [:β => 10.0, :γ => 0.0, :N => 11.0];
                             initial_condition = AgeDensity(Dirac(2.0)))
        # With age = 2.0 > 1.0, infectivity kernel = 2.0 => rapid infections; if age were 0.0, kernel = 0.0 => 0 infections!
        sol_h = solve(prob, SellkeHybrid(CalendarTimeInversion()); seed = 1408)
        @test sol_h[:S][end] < 10
        sol_d = solve(prob, SellkeDiscrete(; dt = 0.1); seed = 1408)
        @test sol_d[:S][end] < 10
    end

    @testset "R14-H9: Infinite latent dwell stops progression in final_size" begin
        rn = @reaction_network begin
            β, S + I --> E + I
            k, E --> I
            γ, I --> R
        end
        r = with_sellke(rn; exits = [(:E => :I) => Dirac(Inf)])
        p = SellkeProblem(r, [:S => 5, :E => 1, :I => 0, :R => 0], (0.0, 5.0), [:β => 1e5, :k => 1.0, :γ => 1.0])
        fs = final_size(p; seed = 1409)
        @test fs.total_infected == 0
        @test fs.final_susceptible[:S] == 5
    end

    @testset "R14-H10: L1.7 rejects closed infectious cycle with impossible competing escape" begin
        rn = @sellke_network begin
            β / N, S + I1 --> 2I1
            ~ Dirac(1.0), I1 --> I2
            ~ Dirac(1.0), I2 --> I1
            ~ Dirac(2.0), I1 --> R
        end
        rep = classify(rn, [:β => 0.5, :N => 10.0])
        @test rep.level !== :final_size

        # Tie-breaking: Dirac(1.0) earlier beats Dirac(1.0) later => also closed!
        rn_tie = @sellke_network begin
            β / N, S + I1 --> 2I1
            ~ Dirac(1.0), I1 --> I2
            ~ Dirac(1.0), I2 --> I1
            ~ Dirac(1.0), I1 --> R
        end
        @test classify(rn_tie, [:β => 0.5, :N => 10.0]).level !== :final_size

        # Reversed order: Dirac(1.0) escape listed FIRST wins ties => valid :final_size!
        rn_win = @sellke_network begin
            β / N, S + I1 --> 2I1
            ~ Dirac(1.0), I1 --> R
            ~ Dirac(1.0), I1 --> I2
            ~ Dirac(1.0), I2 --> I1
        end
        @test classify(rn_win, [:β => 0.5, :N => 10.0]).level === :final_size
    end

    @testset "R14-H11, H12, M6: beta_interval read-tracker, exponent bracketing & max_beta validation" begin
        rn = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        # H11: Closure reading :β outside probe points {1, 2, 3}
        rn_sneaky = with_sellke(rn; exits = [(:I => :R) => p -> (p[:β] > 10.0 ? Gamma(5.0, 1.0) : Gamma(1.0, 1.0))])
        @test_throws ArgumentError beta_interval(rn_sneaky, [:S => 5, :I => 1, :R => 0],
                                                 [:β => 1.0, :γ => 1.0, :N => 6.0], 2, SellkeNoise(1, 1))
        # Valid closure reading only :γ still works
        rn_ok = with_sellke(rn; exits = [(:I => :R) => p -> Gamma(2.0, 1.0 / p[:γ])])
        bi_ok = beta_interval(rn_ok, [:S => 5, :I => 1, :R => 0],
                              [:β => 1.0, :γ => 1.0, :N => 6.0], 2, SellkeNoise(1, 1))
        @test bi_ok.lo >= 0.0

        # H12 & M6: Multitype tiny crossing (< 2^-120) and max_beta = 0 validation
        rn2 = @reaction_network begin
            β * 1e60, S1 + I --> 2I
            β * 1e60, S2 + I --> 2I
            γ, I --> R
        end
        @test_throws ArgumentError beta_interval(rn2, [:S1 => 1, :S2 => 1, :I => 1, :R => 0],
                                                 [:β => 1.0, :γ => 1.0], 0, SellkeNoise(1, 1); max_beta = 0.0)
        bi_tiny0 = beta_interval(rn2, [:S1 => 1, :S2 => 1, :I => 1, :R => 0],
                                 [:β => 1.0, :γ => 1.0], 0, SellkeNoise(14, 1); tol = 1e-12)
        @test bi_tiny0.nonempty
        @test bi_tiny0.lo == 0.0 && bi_tiny0.hi > 0.0 && bi_tiny0.hi < 1e-50
        bi_tiny2 = beta_interval(rn2, [:S1 => 1, :S2 => 1, :I => 1, :R => 0],
                                 [:β => 1.0, :γ => 1.0], 2, SellkeNoise(14, 1); tol = 1e-12)
        @test bi_tiny2.nonempty
        @test bi_tiny2.lo > 0.0 && bi_tiny2.lo < 1e-50 && bi_tiny2.hi == Inf
    end

    @testset "R14-H13, M2, M13: Multi-scale age quadrature, Dirac(0)/Inf guards & discrete reverse survival" begin
        # H13: Multi-scale age table integrates 1 on [0, 1e12] with scale_hint = 1.0 accurately
        tbl = Sellke._build_age_density_table(x -> 1.0, 1e12, 1.0)
        @test isapprox(tbl.total_mass, 1e12; rtol = 1e-12)

        # H13: Composite branch Dirac(1) + Dirac(1e12) with external Dirac(2e12)
        rn_comp = @sellke_network begin
            β / N, S + I --> 2I
            @branch I begin
                0.5, ~ Dirac(1.0), I --> R1
                0.5, ~ Dirac(1e12), I --> R2
            end
            ~ Dirac(2e12), I --> D
        end
        rep_comp = classify(rn_comp, [:β => 0.0, :N => 10.0])
        ae_comp = Sellke._get_cached_auto_exits_vec(rep_comp)
        i_idx = findfirst(==(:I), rep_comp.structural.adapted.species_names)
        ages = [Sellke._sample_initial_autonomous_hop_with_age(SellkeNoise(11, r), ae_comp[i_idx], :equilibrium, :I, 1, UInt64(r), 0.0)[4] for r in 1:200]
        @test 3e11 < mean(ages) < 7e11

        # M2: Dirac(0.0), Dirac(Inf), infinite DiscreteNonParametric at r = 0 rejected
        @test_throws ArgumentError Sellke._sample_euler_lotka_single(SellkeNoise(1, 1), Dirac(0.0), 0.0, UInt64(1), 0)
        @test_throws ArgumentError Sellke._sample_euler_lotka_single(SellkeNoise(1, 1), Dirac(0.0), 0.1, UInt64(1), 0)
        @test_throws ArgumentError Sellke._sample_euler_lotka_single(SellkeNoise(1, 1), Dirac(Inf), 0.0, UInt64(1), 0)
        d_inf_np = DiscreteNonParametric([1.0, Inf], [0.5, 0.5])
        @test_throws ArgumentError Sellke._sample_euler_lotka_single(SellkeNoise(1, 1), d_inf_np, 0.0, UInt64(1), 0)

        # M13: DiscreteNonParametric tiny tail mass preserved via reverse cumulative sum
        d_tail = DiscreteNonParametric([1.0, 1e18], [1.0, 1e-18])
        max_a = maximum(Sellke._sample_euler_lotka_single(SellkeNoise(11, 1), d_tail, 0.0, UInt64(i), 0) for i in 1:100)
        @test max_a > 1e15
    end

    @testset "R14-H14: Network probability mode competing transmission reactions" begin
        rn_2inf = @reaction_network begin
            p1, S + I --> 2I
            p2, S + I --> I + E
            γ, I --> R
            σ, E --> I
        end
        net = NetworkContact(2, [(1, 2)])
        prob = SellkeProblem(rn_2inf, [:S => 1, :I => 1, :E => 0, :R => 0], (0.0, 1.0),
                             [:p1 => 0.6, :p2 => 0.6, :γ => 1.0, :σ => 1.0])
        # Combined transmission prob = 1 - (1 - 0.6)^2 = 0.84 (no DomainError!)
        n_inf = count(r -> solve(prob, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability,
                                                      contact = net, initial_infected = [1]);
                                 seed = 1414, replicate = r)[:S][end] == 0, 1:500)
        @test 0.78 < n_inf / 500 < 0.90
    end

    @testset "R14-H15 & L6: Negative-binomial & Poisson large-count log-PMF (never positive)" begin
        ll1 = observation_loglikelihood(NegativeBinomialReporting(1.0, 1e20), [1e15], [10^15])
        @test isfinite(ll1) && ll1 < 0.0
        @test isapprox(ll1, -18.188331730635; atol = 1e-9)

        ll2 = Sellke._logpmf_negbin_mean_disp(10^16, 1e16, 1e23)
        @test isfinite(ll2) && ll2 < 0.0
        @test isapprox(ll2, -19.33961928; atol = 1e-6)

        ll_pois = Sellke._logpmf_poisson(10^15, 1e15)
        @test isfinite(ll_pois) && ll_pois < 0.0
        @test isapprox(ll_pois, -0.5 * log(2π * 1e15); atol = 1e-9)

        # L6: y = 0, μ = 1e300, ϕ = 1e-20
        ll0 = Sellke._logpmf_negbin_mean_disp(0, 1e300, 1e-20)
        @test isfinite(ll0) && ll0 < 0.0
        @test isapprox(ll0, -7.36827229758e-18; rtol = 1e-6)
    end

    @testset "R14-H16: Zero-weight @branch reactions suppressed during conversion" begin
        rn = @reaction_network begin
            β / N, S + I --> 2I
            γ1, I --> R1
            γ2, I --> R2
        end
        bs = BranchSpec(:I, [:br1, :br2], Union{Nothing, Symbol}[:R1, :R2],
                        Any[p -> 0.0, p -> 1.0], Any[p -> Exponential(1.0), p -> Exponential(1.0)],
                        Symbol[], "zero_branch_test")
        rn_s = with_sellke(rn; branches = bs)
        prob = SellkeProblem(rn_s, [:S => 0, :I => 50, :R1 => 0, :R2 => 0], (0.0, 20.0),
                             [:β => 0.0, :γ1 => 10.0, :γ2 => 1.0, :N => 50.0])
        jprob = JumpProblem(prob; expand_erlang = true)
        sol_j = solve(jprob, SSAStepper())
        # R1 has weight 0 so it must NEVER fire even though Catalyst γ1 = 10.0!
        @test sol_j.u[end][3] == 0
        @test sol_j.u[end][4] == 50
        dprob = DiscreteProblem(prob; dt = 0.5, expand_erlang = true)
        sol_d = solve(dprob, SellkeChainBinomial(); rng = Xoshiro(1416))
        @test sol_d.u[end][3] == 0  # R1 == 0
        @test sol_d.u[end][4] == 50 # R2 == 50
    end

    @testset "R14-M1, M14, M15: Laplace transforms, IG frailty & Euler-Lotka" begin
        # M1: IG Euler-Lotka extreme scale + Pareto(1,1) at R0 = 1
        r_ig = euler_lotka_r(InverseGaussian(1e150, 1e150), 2.0)
        @test isapprox(r_ig, 1.08211104947e-150; rtol = 1e-6)
        @test_throws DomainError euler_lotka_r(Pareto(1.0, 1.0), 1.0)

        # M14: InverseGaussianFrailty extreme scales & H = 0
        ig1 = InverseGaussianFrailty(1.0; mean_a = 1e308)
        @test isapprox(survival_laplace(ig1, 1e-308), exp(-1.0); rtol = 1e-12)
        ig2 = InverseGaussianFrailty(1e308; mean_a = 0.1)
        @test survival_laplace(ig2, 0.0) == 1.0
        @test survival_laplace_deriv(ig2, 0.0) == -0.1
        @test effective_hazard(ig2, 0.0) == 0.1
        @test remaining_susceptibility_var(ig2, 0.0) == 1e308
        ig3 = InverseGaussianFrailty(1e308; mean_a = 1e102)
        @test isapprox(effective_hazard(ig3, 1.0), 1.0 / (10.0 * sqrt(2.0)); rtol = 1e-12)
        @test isfinite(remaining_susceptibility_var(ig3, 1.0)) && remaining_susceptibility_var(ig3, 1.0) > 0.0

        # M15: Discrete & generic continuous dwell_laplace
        @test isapprox(dwell_laplace(Geometric(1e-20), 1e-20), 0.5; rtol = 1e-12)
        @test isapprox(dwell_laplace(NegativeBinomial(2.0, 1e-20), 1e-20), 0.25; rtol = 1e-12)
        @test isapprox(dwell_laplace(Binomial(10^18, 0.5), 1e-18), exp(-0.5); rtol = 1e-12)
        @test isapprox(dwell_laplace(Beta(1.0, 1.0), 1e12), 1e-12; rtol = 1e-6)
    end

    @testset "R14-M3 & L5: SpatialKernel boundary cells, scaled distance & row-max normalization" begin
        # L5: Scaled distance avoids 1e200^2 = Inf <= Inf
        sk1 = SpatialKernel([0.0 2e200], x -> 1.0; cutoff = 1e200)
        @test isempty(sk1.network.out_neighbors[1])
        @test isempty(sk1.network.out_neighbors[2])
        # L5: Row-max normalization avoids 1e308 + 1e308 = Inf
        sk2 = SpatialKernel([0.0 1.0 2.0], x -> 1e308; normalize = true)
        @test all(e -> isapprox(e[2], 0.5; atol = 1e-12), sk2.network.out_neighbors[1])
        # M3: Cell-list (N > 64) retains exact cutoff boundary edges
        coords = zeros(1, 70)
        coords[1, 1] = 0.0
        coords[1, 2] = 1.0
        for i in 3:70
            coords[1, i] = 100.0 + i
        end
        sk3 = SpatialKernel(coords, x -> 1.0; cutoff = 1.0)
        @test any(e -> e[1] == 2, sk3.network.out_neighbors[1])
    end

    @testset "R14-M4 & M16: Saltation sensitivity overflow & message-passing RK4 stability" begin
        # M4: k * Q overflow avoided
        res_salt = hybrid_saltation_sensitivity(1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1e308; T = 400.0)
        @test res_salt.crossed
        @test isapprox(res_salt.t_star, 0.5 * (log(2.0) + log(1e308)); rtol = 1e-10)

        # M16: Stiff network_sir_message_passing subdivides RK4 instead of clamping instability
        mp = network_sir_message_passing([0.0 0.0; 200.0 0.0], [0.0, 0.0], [1], (0.0, 0.02))
        @test isapprox(mp.S[end, 2], exp(-4.0); rtol = 1e-4)
    end

    @testset "R14-M5: continuum_sellke & rare_event reject :general_rtc" begin
        rn_gen = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            κ, 2R --> R
        end
        prob_gen = SellkeProblem(rn_gen, [:S => 10, :I => 1, :R => 4], (0.0, 5.0),
                                 [:β => 0.5, :γ => 0.2, :κ => 0.1, :N => 15.0])
        @test_throws ArgumentError continuum_sellke(prob_gen)
        @test_throws ArgumentError rare_event_exceedance_posterior(prob_gen, 3, Exponential(1.0))
    end

    @testset "R14-M8, M9, M10, M11, L7: Short-horizon interventions, discrete tol, partial step, Dirac(0) founder & Inf stop" begin
        rn = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        # M8: Short-horizon hybrid interventions do not merge
        iv1 = ScheduledIntervention(1e-14, Pair{Symbol, Float64}[]; state_pulses = [StatePulse(:add, nothing, :I, 1, false)])
        iv2 = ScheduledIntervention(8e-14, Pair{Symbol, Float64}[]; state_pulses = [StatePulse(:add, nothing, :I, 1, false)])
        prob_iv = SellkeProblem(rn, [:S => 1, :I => 1, :R => 0], (0.0, 1e-13), [:β => 1.0, :γ => 1.0];
                                interventions = [iv1, iv2])
        sol_iv = solve(prob_iv, SellkeHybrid(CalendarTimeInversion()); saveat = [0.0, 4e-14, 1e-13], seed = 1418)
        @test sol_iv[:I] == [1, 2, 3]

        # M9: Small-scale discrete horizon not skipped & future exit not drained past t_end
        prob_tiny = SellkeProblem(rn, [:S => 1, :I => 1, :R => 0], (0.0, 1e-13), [:β => 1e16, :γ => 1e15])
        sol_tiny = solve(prob_tiny, SellkeDiscrete(; dt = 1e-12); seed = 1419)
        @test length(sol_tiny.t) == 2 && sol_tiny.t[end] == 1e-13
        prob_no_rec = SellkeProblem(rn, [:S => 0, :I => 1, :R => 0], (0.0, 7.6e-15), [:β => 0.0, :γ => 1.0])
        sol_no_rec = solve(prob_no_rec, SellkeDiscrete(; dt = 1e-14, hazard_mode = :probability); seed = 1419)
        @test sol_no_rec[:I][end] == 1 && sol_no_rec[:R][end] == 0

        # M10: Partial final step parity between SellkeDiscrete and SellkeChainBinomial
        prob_part = SellkeProblem(rn, [:S => 1, :I => 1, :R => 0], (0.0, 0.5), [:β => 100.0, :γ => 100.0])
        sol_sd = solve(prob_part, SellkeDiscrete(; dt = 1.0); seed = 1420)
        dprob_part = DiscreteProblem(prob_part; dt = 1.0)
        sol_cb = solve(dprob_part, SellkeChainBinomial(); rng = Xoshiro(1420))
        @test sol_sd[:R][end] == 1
        @test sol_cb.u[end][3] == 1

        # M11: Zero-duration infectious founder exits before transmitting
        rn_d0 = with_sellke(rn; exits = [(:I => :R) => Dirac(0.0)])
        prob_d0 = SellkeProblem(rn_d0, [:S => 1, :I => 1, :R => 0], (0.0, 1.0), [:β => 1.0, :γ => 1.0])
        sol_d0 = solve(prob_d0, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability); seed = 1421)
        @test sol_d0.u[end] == [1, 0, 1]

        # L7: Network & Households discrete solvers stop with Success on (0, Inf) when all remaining S are immune (α = 0)
        rn_imm = @sellke_network begin
            @species S(t) [susceptibility = Dirac(0.0)]
            β, S + I --> 2I
            γ, I --> R
        end
        prob_imm = SellkeProblem(rn_imm, [:S => 3, :I => 1, :R => 0], (0.0, Inf), [:β => 0.5, :γ => 0.0])
        sol_net_inf = solve(prob_imm, SellkeDiscrete(; dt = 1.0, contact = NetworkContact(4, [(1, 2), (1, 3), (1, 4)]),
                                                     initial_infected = [1]); maxevents = 50, seed = 1422)
        @test sol_net_inf.retcode == SciMLBase.ReturnCode.Success
        hh_imm = Households([2, 2]; β_global = 0.5, β_local = 0.5)
        sol_hh_inf = solve(prob_imm, SellkeDiscrete(; dt = 1.0, contact = hh_imm,
                                                    initial_infected = [1]); maxevents = 50, seed = 1422)
        @test sol_hh_inf.retcode == SciMLBase.ReturnCode.Success
    end

    @testset "R14-M12 & L8: ncp_smc narrow uniform / Beta(1, 0.01) & infinite-mean prior fallback" begin
        rn = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn, [:S => 1, :I => 1, :R => 0], (0.0, 2.0), [:β => 1.0, :γ => 1.0])
        res_u = ncp_smc(prob, [:β => Uniform(0.0, 1e-310)], sol -> 0.0; n_particles = 16, n_rejuv = 0, seed = 1423)
        @test length(unique(res_u.samples[:, 1])) > 1

        res_b = ncp_smc(prob, [:β => Beta(1.0, 0.01)], sol -> 0.0; n_particles = 32, n_rejuv = 0, seed = 1424)
        @test all(isfinite, res_b.logpriors)

        # L8: Cauchy / Pareto(1, 1) prior init point does not crash
        @test isfinite(Sellke._prior_init_point(Cauchy(0.0, 1.0)))
        @test isfinite(Sellke._prior_init_point(Pareto(1.0, 1.0)))
    end

    @testset "R14-M17 & L4: waning_flln short horizon, initial S_eff & a_max validation" begin
        res_tiny = waning_flln(0.1, Dirac(0.0), ExponentialWaning(1.0), (0.0, 1e-18))
        @test length(res_tiny.t) == 2
        res_seff = waning_flln(0.1, Dirac(0.0), ExponentialWaning(100.0), (0.0, 1.0); S0 = 0.0, I0 = 100.0)
        @test res_seff.S_eff[1] == 0.0
        @test_throws ArgumentError waning_flln(0.1, Exponential(1.0), ExponentialWaning(1.0), (0.0, 1.0); a_max = 0.0)
        @test_throws ArgumentError waning_flln(0.1, Exponential(1.0), ExponentialWaning(1.0), (0.0, 1.0); a_max = Inf)
    end

    @testset "R14-M18: Multi-donor [infectivity] denominator preservation & truncated Gamma dwell" begin
        # Multi-donor frequency-dependent transmission preserves raw counts in denominator
        rn_md = @sellke_network begin
            @species I1(t) [infectivity = Dirac(5.0)]
            @species I2(t) [infectivity = Dirac(3.0)]
            (β1 * I1 + β2 * I2) / (S + I1 + I2 + R), S --> I1
            γ1, I1 --> R
            γ2, I2 --> R
        end
        prob_md = SellkeProblem(rn_md, [:S => 10, :I1 => 2, :I2 => 2, :R => 6], (0.0, 1.0),
                                [:β1 => 1.0, :β2 => 2.0, :γ1 => 0.0, :γ2 => 0.0])
        plan_md = Sellke._get_cached_driven_plan(prob_md.report, :role)
        h_buf = zeros(Float64, length(plan_md.driven_rx_list))
        h_alt = zeros(Float64, length(plan_md.driven_rx_list))
        u_counts = Float64[10, 2, 2, 6]
        # Note species order in adapted system:
        sps_md = prob_md.report.structural.adapted.species_names
        uc = zeros(Float64, length(sps_md))
        ue = zeros(Float64, length(sps_md))
        for (i, nm) in enumerate(sps_md)
            if nm === :S; uc[i] = 10.0; ue[i] = 10.0
            elseif nm === :I1; uc[i] = 2.0; ue[i] = 10.0
            elseif nm === :I2; uc[i] = 2.0; ue[i] = 6.0
            elseif nm === :R; uc[i] = 6.0; ue[i] = 6.0
            end
        end
        Sellke._eval_driven_hazards_het!(h_buf, h_alt, plan_md.driven_h_eval, plan_md.driven_het_base_eval,
                                         plan_md.het_rx_mode, uc, ue, 0.0)
        # True hazard = (1 * 10 + 2 * 6) / (10 + 2 + 2 + 6) = 22 / 20 = 1.1 (NOT 22 / (10 + 10 + 6 + 6) = 22/32!)
        @test isapprox(h_buf[1], 1.1; rtol = 1e-12)

        # Truncated Gamma dwell compiles & classifies cleanly without MethodError in mean(d)
        rn_tr = @sellke_network begin
            β / N, S + I --> 2I
            ~ truncated(Gamma(2.0, 1.0), 0.0, 5.0), I --> R
        end
        prob_tr = SellkeProblem(rn_tr, [:S => 10, :I => 2, :R => 0], (0.0, 5.0), [:β => 0.5, :N => 12.0])
        @test prob_tr.report.level === :final_size
        sol_tr = solve(prob_tr, SellkeIndividual(); seed = 1425)
        @test sol_tr.retcode == SciMLBase.ReturnCode.Success
    end

    @testset "R14-L1, L2, L3, L9: Domain checks, DSA overflow, with_sellke reaction matching" begin
        # L1: rare_event_exceedance_posterior validation & discrete inclusive upper tail
        @test_throws ArgumentError rare_event_exceedance_posterior(-1, 1, Dirac(1.0), 1, Exponential(1.0))
        @test_throws ArgumentError rare_event_exceedance_posterior(1, 1, Dirac(1.0), 1, Exponential(1.0); N = 0.0)
        @test_throws ArgumentError rare_event_exceedance_posterior(1, 1, Dirac(1.0), 1, Exponential(1.0); n_samples = 0)
        # Compute exact β_crit for seed=1, rep=1: S0=1, I0=1, N=2, τ=1.0 => β_crit = 2 * Q_1
        q1 = Sellke.draw_exp(SellkeNoise(1, 1), Sellke.LANE_Q_ORD, 1, 0, 1)
        β_crit_exact = 2.0 * q1
        res_rb = rare_event_exceedance_posterior(1, 1, Dirac(1.0), 1, Dirac(β_crit_exact); n_samples = 1, seed = 1)
        @test res_rb.prob == 1.0

        # L2: build_network_sir_ctmc_oracle & ctmc_transient/sensitivity validation
        @test_throws ArgumentError build_network_sir_ctmc_oracle([0.0 -1.0; 0.0 0.0], [1.0, 1.0], [1])
        @test_throws ArgumentError build_network_sir_ctmc_oracle([0.0 1.0; 0.0 0.0], [1.0, -1.0], [1])
        @test_throws ArgumentError build_network_sir_ctmc_oracle([0.0 Inf; 0.0 0.0], [1.0, 1.0], [1])
        orc = build_network_sir_ctmc_oracle([0.0 0.0; 1.0 0.0], [1.0, 1.0], [1])
        @test_throws ArgumentError ctmc_transient(orc, Inf)
        @test_throws ArgumentError ctmc_sensitivity(orc, Inf, :β_scale)

        # L3: dsa_loglikelihood empty & tiny T_obs
        dsa_sp = Sellke.Experimental.DSASpec(1.0, 1.0, 1.0)
        @test Sellke.Experimental.dsa_loglikelihood(dsa_sp, Float64[], 1.0) == 0.0
        ll_dsa = Sellke.Experimental.dsa_loglikelihood(dsa_sp, [1e-310], 1e-310)
        @test isfinite(ll_dsa) && isapprox(ll_dsa, -log(1e-310); rtol = 1e-3)

        # L9: with_sellke rejects nonexistent exit reaction
        rn_plain = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        @test_throws ArgumentError with_sellke(rn_plain; exits = [(:R => :I) => Dirac(1.0)])
        @test_throws ArgumentError with_sellke(rn_plain; branches = BranchSpec(:I, [:bad], Union{Nothing, Symbol}[:S], Any[1.0], Any[Dirac(1.0)], Symbol[], "bad"))
    end

end
