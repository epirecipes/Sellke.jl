using Test
using Catalyst
using Distributions
using SciMLBase
using Statistics
using Sellke

@isdefined(ModelFixture) || include("fixtures/models_t1_t20.jl")

@testset "Milestone 2b — OrderStat, [misc], Non-Fresh ICs, Trees, Residuals & Shedding" begin

    @testset "1. Zero-macro [misc = (dwell = ...)] tier & strict conflict rules" begin
        M = 20_000
        n, m = 12, 1
        N = n + m

        # 1a. [misc = (dwell = :gamma, shape = 3.0)] matches exact Rational{BigInt} Ball oracle
        rn_mg = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R, [misc = (dwell = :gamma, shape = 3.0)]
        end
        β_r, γ_r = 9//20, 1//5
        pz_rat, _ = ball_final_size_exact_rational(n, m, β_r, Rational{BigInt}(N), 3, γ_r)
        rep_mg = classify(rn_mg, [:β => Float64(β_r), :γ => Float64(γ_r), :N => Float64(N)])
        @test rep_mg.level === :final_size
        counts_mg = zeros(Int, n + 1)
        for r in 1:M
            counts_mg[final_size(rep_mg, [n, m, 0]; noise = SellkeNoise(21001, r)).total_infected + 1] += 1
        end
        gof_mg = pooled_chisq_gof(counts_mg, pz_rat)
        @test gof_mg.pval > 1e-3
        @test gof_mg.tv < 0.025

        # 1b. [misc = (dwell = :fixed,)] matches 1024-bit BigFloat Dirac Ball oracle
        rn_mf = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R, [misc = (dwell = :fixed,)]
        end
        pz_dirac = ball_final_size_exact_bigfloat(n, m, Float64(β_r), N, θ -> exp(-θ * (BigFloat(1) / BigFloat(Float64(γ_r)))))
        rep_mf = classify(rn_mf, [:β => Float64(β_r), :γ => Float64(γ_r), :N => Float64(N)])
        counts_mf = zeros(Int, n + 1)
        for r in 1:M
            counts_mf[final_size(rep_mf, [n, m, 0]; noise = SellkeNoise(21002, r)).total_infected + 1] += 1
        end
        gof_mf = pooled_chisq_gof(counts_mf, pz_dirac)
        @test gof_mf.pval > 1e-3
        @test gof_mf.tv < 0.025

        # 1c. :weibull and :lognormal preserve exact mean 1/r
        rn_mw = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R, [misc = (dwell = :weibull, shape = 2.0)]
        end
        ex_mw = compile_autonomous_exits(classify(rn_mw, [:β => 0.4, :γ => 0.25, :N => 50.0]))
        @test isapprox(mean(ex_mw[2].branch_dists[1]), 4.0; rtol = 1e-12)

        rn_mln = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R, [misc = (dwell = :lognormal, cv = 0.5)]
        end
        ex_mln = compile_autonomous_exits(classify(rn_mln, [:β => 0.4, :γ => 0.25, :N => 50.0]))
        d_ln = ex_mln[2].branch_dists[1]
        @test isapprox(mean(d_ln), 4.0; rtol = 1e-12)
        @test isapprox(std(d_ln) / mean(d_ln), 0.5; rtol = 1e-12)

        # 1d. Multi-exit identical [misc] -> BranchingSojourn with p_k = r_k / sum(r) and mean 1 / sum(r)
        rn_m2 = @reaction_network begin
            β / N, S + I --> 2I
            q1, I --> H, [misc = (dwell = :gamma, shape = 2.0)]
            q2, I --> R, [misc = (dwell = :gamma, shape = 2.0)]
        end
        ex_m2 = compile_autonomous_exits(classify(rn_m2, [:β => 0.4, :q1 => 0.1, :q2 => 0.3, :N => 50.0]))
        @test ex_m2[2].policy === :branching
        @test isapprox(ex_m2[2].branch_probs, [0.25, 0.75]; rtol = 1e-12)
        @test isapprox(mean(ex_m2[2].branch_dists[1]), 1.0 / 0.4; rtol = 1e-12)

        # 1e. Strict errors: disagreeing [misc], missing [misc] on sibling, mixed-tier conflict, driven [misc], SellkeRTC
        rn_disagree = @reaction_network begin
            β / N, S + I --> 2I
            q1, I --> H, [misc = (dwell = :gamma, shape = 2.0)]
            q2, I --> R, [misc = (dwell = :fixed,)]
        end
        @test_throws ArgumentError compile_autonomous_exits(classify(rn_disagree, [:β => 0.4, :q1 => 0.1, :q2 => 0.3, :N => 50.0]))

        rn_partial = @reaction_network begin
            β / N, S + I --> 2I
            q1, I --> H, [misc = (dwell = :gamma, shape = 2.0)]
            q2, I --> R
        end
        @test_throws ArgumentError compile_autonomous_exits(classify(rn_partial, [:β => 0.4, :q1 => 0.1, :q2 => 0.3, :N => 50.0]))

        rn_mixed = with_sellke(rn_mg; exits = [(:I => :R) => Weibull(2.0, 5.0)])
        @test_throws ArgumentError compile_autonomous_exits(classify(rn_mixed, [:β => 0.4, :γ => 0.2, :N => 50.0]))

        rn_drv_misc = @reaction_network begin
            β / N, S + I --> 2I
            ν, S --> V, [misc = (dwell = :fixed,)]
            γ, I --> R
        end
        @test_throws ArgumentError compile_autonomous_exits(classify(rn_drv_misc, [:β => 0.4, :ν => 0.1, :γ => 0.2, :N => 50.0]))

        @test_throws ArgumentError simulate_rtc(rn_mg, [:S => 10, :I => 1, :R => 0], (0.0, 10.0),
                                                [:β => 0.4, :γ => 0.2, :N => 11.0])
    end

    @testset "2. Non-:fresh initial conditions (InitialHistory, :equilibrium, GrowthAge, AgeDensity)" begin
        M = 20_000

        # 2a. Exact analytic Weibull residual life G(a+t)/G(a) under InitialHistory
        d_w = Weibull(2.5, 4.0)
        age_w = 2.0
        res_w = [sample_conditional_residual(SellkeNoise(22001, r), d_w, age_w, LANE_DWELL, UInt64(1), 0, 1)
                 for r in 1:M]
        sort!(res_w)
        # Empirical survival vs exact ccdf(d_w, age_w + t) / ccdf(d_w, age_w)
        max_err = maximum(abs((1.0 - (i - 0.5) / M) - ccdf(d_w, age_w + res_w[i]) / ccdf(d_w, age_w))
                          for i in 1:20:M)
        @test max_err < 0.015

        # 2b. Impossible ages throw DomainError
        @test_throws DomainError sample_conditional_residual(SellkeNoise(1, 1), Dirac(3.0), 3.0, LANE_DWELL, UInt64(1), 0, 1)
        @test_throws DomainError sample_conditional_residual(SellkeNoise(1, 1), Uniform(0.0, 4.0), 4.5, LANE_DWELL, UInt64(1), 0, 1)

        # 2c. Dirac(τ) under :equilibrium -> Uniform(0, τ); under GrowthAge(r) -> exact Euler-Lotka residual
        rn_dirac = @sellke_network begin
            @parameters β τ N
            β / N, S + I --> 2I
            ~ Dirac(τ), I --> R
        end
        rep_d = classify(rn_dirac, [:β => 0.4, :τ => 6.0, :N => 50.0])
        spec_d = compile_autonomous_exits(rep_d)[2]

        eq_draws = [sample_initial_autonomous_hop(SellkeNoise(22002, r), spec_d, :equilibrium, :I, 1, pack_entity_id(0, 1))[1]
                    for r in 1:M]
        @test abs(mean(eq_draws) - 3.0) < 0.06
        @test abs(var(eq_draws) - 3.0) < 0.12

        r_grow = 0.4
        τ_val = 6.0
        gr_draws = [sample_initial_autonomous_hop(SellkeNoise(22003, r), spec_d, GrowthAge(r_grow), :I, 1, pack_entity_id(0, 1))[1]
                    for r in 1:M]
        # Exact E[τ - A] where A has density ∝ exp(-r*a) on [0, τ]:
        # E[A] = 1/r - τ * exp(-r*τ) / (1 - exp(-r*τ)) -> E[τ - A] = τ - E[A]
        exact_e_age = 1.0 / r_grow - τ_val * exp(-r_grow * τ_val) / (1.0 - exp(-r_grow * τ_val))
        @test abs(mean(gr_draws) - (τ_val - exact_e_age)) < 0.06

        # 2d. BranchingSojourn under :equilibrium weights branches by p_k * E[D_k] (not p_k!)
        rn_br = @sellke_network begin
            @parameters β p1 N
            β / N, S + I --> 2I
            @branch I begin
                p1,     ~ Dirac(2.0), I --> H
                1 - p1, ~ Dirac(8.0), I --> R
            end
        end
        rep_br = classify(rn_br, [:β => 0.4, :p1 => 0.5, :N => 50.0])
        spec_br = compile_autonomous_exits(rep_br)[2]
        # Equilibrium prob of branch 1 = (0.5*2) / (0.5*2 + 0.5*8) = 1/5 = 0.2!
        h_idx = findfirst(==(:H), rep_br.structural.adapted.species_names)
        n_br1 = count(1:M) do r
            _, dest, _ = sample_initial_autonomous_hop(SellkeNoise(22004, r), spec_br, :equilibrium, :I, 1, pack_entity_id(0, 1))
            dest == h_idx
        end
        @test abs(n_br1 / M - 0.2) < 0.015

        # 2e. Pathwise Level-1 == Level-2 identity preserved under non-:fresh ICs (InitialHistory, GrowthAge, :equilibrium, AgeDensity)
        rn_comp = @sellke_network begin
            @parameters β p_H μ_H σ_H k_R γ_R μ_D N
            β / N, S + I --> 2I
            @branch I begin
                p_H,     ~ LogNormal(μ_H, σ_H),          I --> H
                1 - p_H, ~ Gamma(k_R, 1 / (k_R * γ_R)),  I --> R
            end
            ~ Exponential(1 / μ_D), I --> ∅
        end
        p_c = [:β => 0.45, :p_H => 0.3, :μ_H => 1.2, :σ_H => 0.4,
               :k_R => 3.0, :γ_R => 0.25, :μ_D => 0.05, :N => 27.0]
        u0_c = [:S => 25, :I => 2, :H => 0, :R => 0]
        for ic in (InitialHistory([:I => [1.0, 2.5]]), GrowthAge(0.15), :equilibrium, AgeDensity(Exponential(1.0)))
            prob = SellkeProblem(rn_comp, u0_c, (0.0, Inf), p_c; initial_condition = ic, equivalence = :coupled)
            for r in 1:15
                tape = SellkeNoise(22010, r)
                fs = final_size(prob; noise = tape)
                sol = solve(prob, SellkeIndividual(); noise = tape)
                if fs.min_margin > 1e-11
                    @test (prob.u0[1] - sol.u[end][1]) == fs.final_size[:S]
                    @test isapprox(sol.severity[:I], fs.severity[:I]; rtol = 1e-10, atol = 1e-10)
                end
            end
        end
    end

    @testset "3. SellkeOrderStat (:counts-contract O(1)-memory optimization)" begin
        fixs = build_t1_t20_fixtures()
        by_id = Dict(f.id => f for f in fixs)

        # 3a. Strict contract & homogeneity enforcement (never silently downgrades!)
        f2 = by_id[:T2]
        prob_lab = SellkeProblem(f2.rn, f2.u0, (0.0, 10.0), f2.p; equivalence = :labelled)
        prob_cpl = SellkeProblem(f2.rn, f2.u0, (0.0, 10.0), f2.p; equivalence = :coupled)
        @test_throws ArgumentError solve(prob_lab, SellkeOrderStat())
        @test_throws ArgumentError solve(prob_cpl, SellkeOrderStat())

        rn_het = @sellke_network begin
            @parameters β γ k_s N
            @species S(t) [susceptibility = Gamma(k_s, 1 / k_s)]
            @species I(t)
            @species R(t)
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_het = SellkeProblem(rn_het, [:S => 20, :I => 2, :R => 0], (0.0, 10.0),
                                 [:β => 0.4, :γ => 0.2, :k_s => 2.0, :N => 22.0]; equivalence = :counts)
        @test_throws ArgumentError solve(prob_het, SellkeOrderStat())

        # 3b. Statistical parity vs SellkeIndividual on T2, T10 (SIRS), T13 (competing vaccination), T21 (non-exp SEIR)
        M = 15_000
        rn_t21 = @sellke_network begin
            @parameters β σ k_E α_I λ_I N
            β / N, S + I --> E + I
            ~ Gamma(k_E, 1 / (k_E * σ)), E --> I
            ~ Weibull(α_I, λ_I), I --> R
        end
        os_cases = [
            (:T2,  f2.rn,  [:S => 25, :I => 3, :R => 0], [:β => 0.45, :γ => 0.2, :N => 28.0], 8.0, 1, 28),
            (:T10, by_id[:T10].rn, [:S => 25, :I => 3, :R => 0], [:β => 0.45, :γ => 0.2, :ω => 0.1, :N => 28.0], 10.0, 2, 28),
            (:T13, by_id[:T13].rn, [:S => 25, :I => 3, :R => 0, :V => 0], [:β => 0.45, :γ => 0.2, :ν => 0.08, :N => 28.0], 8.0, 4, 28),
            (:T21, rn_t21, [:S => 25, :E => 1, :I => 2, :R => 0],
                           [:β => 0.5, :σ => 0.3, :k_E => 3.0, :α_I => 2.0, :λ_I => 4.0, :N => 28.0], 10.0, 1, 28),
        ]
        pvals = Float64[]
        for (idx_c, (label, rn, u0, p, t_obs, obs_idx, max_val)) in enumerate(os_cases)
            prob = SellkeProblem(rn, u0, (0.0, t_obs), p; equivalence = :counts)
            c_os = zeros(Int, max_val + 1)
            c_in = zeros(Int, max_val + 1)
            for r in 1:M
                s1 = solve(prob, SellkeOrderStat(); noise = SellkeNoise(23000 + 2 * idx_c, r), saveat = [t_obs])
                s2 = solve(prob, SellkeIndividual(); noise = SellkeNoise(23001 + 2 * idx_c, r), saveat = [t_obs])
                c_os[min(s1.u[end][obs_idx], max_val) + 1] += 1
                c_in[min(s2.u[end][obs_idx], max_val) + 1] += 1
            end
            res = two_sample_chisq(c_os, c_in)
            cdf_diff = maximum(abs.(cumsum(c_os ./ M) .- cumsum(c_in ./ M)))
            push!(pvals, res.pval)
            @test cdf_diff < 0.025
        end
        sorted_p = sort(pvals)
        holm_min = minimum(min(1.0, sorted_p[k] * (length(sorted_p) - k + 1)) for k in eachindex(sorted_p))
        @test holm_min > 1e-3

        # 3c. O(1) threshold memory at N = 10^7 on T13 (subcritical SIR + very slow vaccination)
        N_huge = 10_000_000
        prob_huge = SellkeProblem(by_id[:T13].rn,
                                  [:S => N_huge - 1, :I => 1, :R => 0, :V => 0],
                                  (0.0, 100.0),
                                  [:β => 0.1, :γ => 0.25, :ν => 1e-9, :N => Float64(N_huge)];
                                  equivalence = :counts)
        solve(prob_huge, SellkeOrderStat(); noise = SellkeNoise(23050, 1)) # warm up
        t0_wall = time()
        for r in 1:50
            sol_h = solve(prob_huge, SellkeOrderStat(); noise = SellkeNoise(23050, r))
            @test sol_h.retcode == SciMLBase.ReturnCode.Success
        end
        @test (time() - t0_wall) < 1.0
    end

    @testset "4. Proved Shed-Species Level-1 extension (T19 environmental shedding)" begin
        fixs = build_t1_t20_fixtures()
        f19 = first(filter(f -> f.id == :T19, fixs))

        # Default: T19 stays :trajectory
        @test classify(f19.rn, f19.p).level === :trajectory

        # Opt-in allow_shed_species = true certifies :final_size with SheddingSpec!
        p19 = [:ξ => 0.8, :δ => 0.5, :β => 0.025, :γ => 0.25]
        u0_19 = [:S => 13, :I => 2, :R => 0, :W => 1]
        rep19 = classify(f19.rn, p19; allow_shed_species = true)
        @test rep19.level === :final_size
        @test rep19.level1.shedding !== nothing

        # Exact finite-N final-size distribution parity vs SellkeRTC!
        M = 15_000
        c_l1  = zeros(Int, 14)
        c_rtc = zeros(Int, 14)
        rep19_rtc = classify(f19.rn, p19; allow_shed_species = false)
        u0_vec = resolve_u0(rep19.structural.adapted, u0_19)
        s_idx = findfirst(==(:S), rep19.structural.adapted.species_names)
        for r in 1:M
            z_l1 = final_size(rep19, u0_vec; noise = SellkeNoise(24001, r)).total_infected
            sol_rtc = simulate_rtc(rep19_rtc, u0_vec, (0.0, 200.0);
                                   tape = SellkeNoise(24002, r), saveat = [200.0])
            z_rtc = u0_vec[s_idx] - sol_rtc.u[end][s_idx]
            c_l1[z_l1 + 1] += 1
            c_rtc[z_rtc + 1] += 1
        end
        res = two_sample_chisq(c_l1, c_rtc)
        @test res.pval > 1e-3
        @test res.tv < 0.025
    end

    @testset "5. TransmissionTree (Fenwick), cause-conditioned donor, Newick & ext hooks" begin
        fixs = build_t1_t20_fixtures()
        by_id = Dict(f.id => f for f in fixs)

        # 5a. Trajectory bit-for-bit invariance when save_transmission_tree = true vs false!
        f2 = by_id[:T2]
        prob_sir = SellkeProblem(f2.rn, [:S => 45, :I => 3, :R => 0], (0.0, Inf),
                                 [:β => 0.5, :γ => 0.2, :N => 48.0]; seed = 25001)
        sol_no = solve(prob_sir, SellkeIndividual(); save_events = true)
        sol_tr = solve(prob_sir, SellkeIndividual(); save_events = true, save_transmission_tree = true)
        @test sol_no.t == sol_tr.t
        @test sol_no.u == sol_tr.u
        @test sol_no.events.times == sol_tr.events.times
        @test sol_no.events.reaction_ids == sol_tr.events.reaction_ids

        tree = sol_tr.transmission_tree
        @test tree isa TransmissionTree
        n_total_cases = 3 + (45 - sol_tr[:S][end])
        @test length(tree) == n_total_cases
        @test count(==(0), tree.infector) == 3  # 3 initial founders
        @test sum(secondary_cases(tree)) == n_total_cases - 3
        for i in 1:length(tree)
            p = tree.infector[i]
            if p > 0
                @test tree.infection_time[p] <= tree.infection_time[i] <= tree.recovery_time[p]
            end
        end

        # Valid Newick export with exact 1-to-1 tip bijection and balanced parentheses
        nwk = to_newick(tree)
        @test endswith(nwk, ";")
        @test count(==('('), nwk) == count(==(')'), nwk)
        tip_ids = sort!([parse(Int, m.captures[1]) for m in eachmatch(r"case_(\d+):", nwk)])
        @test tip_ids == collect(1:length(tree))

        # 5b. Cause-conditioned donor attribution on T15 (two strains):
        # E1 infections MUST have I1 donor; E2 infections MUST have I2 donor!
        f15 = by_id[:T15]
        prob_15 = SellkeProblem(f15.rn, f15.u0, (0.0, 20.0), f15.p; seed = 25002)
        sol_15 = solve(prob_15, SellkeIndividual(); save_transmission_tree = true)
        tr15 = sol_15.transmission_tree
        @test tr15 !== nothing
        @test length(tr15) > 15
        for i in 1:length(tr15)
            tr15.infector[i] == 0 && continue
            if tr15.compartment[i] === :E1
                @test tr15.donor_compartment[i] === :I1
            elseif tr15.compartment[i] === :E2
                @test tr15.donor_compartment[i] === :I2
            end
        end

        # 5c. Size-biased infectivity weighting via Fenwick tree on HetSIR
        rn_hi = @sellke_network begin
            @parameters β γ k_i N
            @species I(t) [infectivity = Gamma(k_i, 1 / k_i)]
            β / N, S + I --> 2I
            ~ Dirac(5.0), I --> R
        end
        prob_hi = SellkeProblem(rn_hi, [:S => 120, :I => 20, :R => 0], (0.0, 5.0),
                                [:β => 0.35, :γ => 0.2, :k_i => 0.5, :N => 140.0]; seed = 25003)
        # With k_i = 0.5, Gamma(0.5, 2.0) has E[ι] = 1 and Var(ι) = 2 -> high-ι founders cause more cases!
        sol_hi = solve(prob_hi, SellkeIndividual(); save_transmission_tree = true)
        tr_hi = sol_hi.transmission_tree
        sc_hi = secondary_cases(tr_hi)
        # Recover founder ι values from LANE_HET_INF and verify positive correlation with secondary cases
        i_sp = findfirst(==(:I), prob_hi.report.structural.adapted.species_names)
        founder_ι = [draw_from_dist(prob_hi.noise, LANE_HET_INF, Gamma(0.5, 2.0), tr_hi.entity_ids[k], i_sp, 1)
                     for k in 1:20]
        founder_sc = Float64.(sc_hi[1:20])
        @test cor(founder_ι, founder_sc) > 0.3

        # 5d. Nonlinear incidence (T12) returns transmission_tree === nothing cleanly
        f12 = by_id[:T12]
        prob_12 = SellkeProblem(f12.rn, f12.u0, (0.0, 10.0), f12.p; seed = 25004)
        sol_12 = @test_logs (:warn, r"TransmissionTree disabled") solve(prob_12, SellkeIndividual(); save_transmission_tree = true)
        @test sol_12.transmission_tree === nothing

        # 5e. Extension bridge hook & syntax check on ext/ files
        @test_throws ArgumentError to_phylotree(tree)
        for extfile in ("ext/SellkePhylodynamicsExt.jl", "ext/SellkeReproductiveNumbersExt.jl")
            fullpath = joinpath(dirname(@__DIR__), extfile)
            @test isfile(fullpath)
            ex = Meta.parseall(read(fullpath, String))
            @test ex.head === :toplevel
        end
    end

    @testset "6. Right-censored sellke_residuals & exact CTMC loglikelihood_jump_path" begin
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(sir, [:S => 45, :I => 5, :R => 0], (0.0, 15.0),
                             [:β => 0.4, :γ => 0.2, :N => 50.0])

        # 6a. Right-censored martingale calibration across 400 independent SIR trajectories:
        # E[D - ∑ Q_i] == 0 identically (counting-process martingale)!
        scores = Float64[]
        tot_events = 0
        km_errs = Float64[]
        for r in 1:400
            sol = solve(prob, SellkeIndividual(); noise = SellkeNoise(26001, r))
            rr = sellke_residuals(sol)
            @test length(rr.residuals) == 45
            @test rr.n_events + rr.n_censored == 45
            @test count(!, rr.censored) == rr.n_events
            push!(scores, rr.martingale_score)
            tot_events += rr.n_events
            push!(km_errs, rr.km_max_error)
        end
        # Pooled Z = ∑(D_r - ∑ Q_{r,i}) / sqrt(∑ D_r) ~ N(0, 1)
        pooled_z = sum(scores) / sqrt(Float64(tot_events))
        @test abs(pooled_z) < 3.0
        @test mean(km_errs) < 0.25

        # 6b. Exact CTMC jump-path log-likelihood on hand-worked deterministic trace
        rn_bd = @reaction_network begin
            λ, ∅ --> X
            μ, X --> ∅
        end
        # X0 = 1, λ = 1.0, μ = 2.0, tspan = (0, 1):
        # Event 1: death at t=0.2 (X: 1->0), total rate on [0,0.2] = 1+2 = 3, event rate = 2
        # Event 2: birth at t=0.6 (X: 0->1), total rate on [0.2,0.6] = 1+0 = 1, event rate = 1
        # Event 3: death at t=0.85 (X: 1->0), total rate on [0.6,0.85] = 1+2 = 3, event rate = 2
        # Final [0.85, 1.0]: X = 0, total rate = 1, dt = 0.15
        # Exact ll = log(2) + log(1) + log(2) - (3*0.2 + 1*0.4 + 3*0.25 + 1*0.15) = log(4) - 1.9
        prob_bd = SellkeProblem(rn_bd, [:X => 1], (0.0, 1.0), [:λ => 1.0, :μ => 2.0])
        tape_bd = InjectedRTCTape([[0.6, 10.0], [0.4, 0.5, 10.0]])
        rtc_bd = simulate_rtc(prob_bd.report, prob_bd.u0, prob_bd.tspan; tape = tape_bd, save_events = true)
        sol_bd = SellkeSolution(rtc_bd.t, rtc_bd.u, prob_bd, SellkeRTC(), SciMLBase.ReturnCode.Success,
                                rtc_bd.species_names, rtc_bd.events, rtc_bd.n_events,
                                0, Inf, Dict{Symbol, Float64}(), Dict{Symbol, Float64}(),
                                SellkeNoise(1, 1), prob_bd.report, nothing)
        ll_exact = log(4.0) - 1.9
        @test isapprox(loglikelihood_jump_path(sol_bd), ll_exact; atol = 1e-12)
        @test isapprox(loglikelihood_jump_path(sol_bd; net_jump = true), ll_exact; atol = 1e-12)

        # Rejects non-exponential @sellke_network models
        rn_ne = @sellke_network begin
            β / N, S + I --> 2I
            ~ Gamma(3.0, 1 / (3 * γ)), I --> R
        end
        prob_ne = SellkeProblem(rn_ne, [:S => 10, :I => 1, :R => 0], (0.0, 10.0), [:β => 0.4, :γ => 0.2, :N => 11.0])
        sol_ne = solve(prob_ne, SellkeIndividual(); save_events = true)
        @test_throws ArgumentError loglikelihood_jump_path(sol_ne)
    end

end
