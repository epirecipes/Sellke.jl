using Test
using Catalyst
using Distributions
using JumpProcesses
using Random
using SciMLBase
using Statistics
using Sellke

@testset "Code Review Regressions & API Hardening" begin

    @testset "CRIT-1: Scale-free Level-1 rank-1 routing check at large N" begin
        rn_2strain = @reaction_network begin
            β1 / N, S + I1 --> 2I1
            β2 / N, S + I2 --> 2I2
            γ, I1 --> R
            γ, I2 --> R
        end
        # At N = 1e7, β/N = 1e-7 so unnormalized 2x2 minors are ~1e-14 (must NOT pass as rank-1!)
        rep = classify(rn_2strain, [:β1 => 0.5, :β2 => 0.4, :γ => 0.2, :N => 1e7])
        @test rep.level === :trajectory
        @test rep.level1 === nothing
    end

    @testset "CRIT-2: SEIR Households (continuous & discrete) — no global_heap double-fire" begin
        seir = @reaction_network begin
            β, S + I --> E + I
            σ, E --> I
            γ, I --> R
        end
        hh = Households([3, 3]; β_global = 0.25, β_local = 1.2, freq_dep_local = true)
        prob_seir = SellkeProblem(seir, [:S => 5, :E => 0, :I => 1, :R => 0], (0.0, Inf),
                                  [:β => 1.0, :σ => 0.6, :γ => 0.3])

        # Exact equivalent weighted 6-node graph oracle
        W = zeros(Float64, 6, 6)
        for j in 1:6, i in 1:6
            i == j && continue
            same = (j <= 3) == (i <= 3)
            W[j, i] = 0.25 / 6.0 + (same ? 1.2 / 3.0 : 0.0)
        end
        net_eq = NetworkContact(W)

        M = 4_000
        c_hh = zeros(Int, 6)
        c_net = zeros(Int, 6)
        for r in 1:M
            s1 = solve(prob_seir, SellkeNetwork(hh; initial_infected = [1]); noise = SellkeNoise(71001, r))
            s2 = solve(prob_seir, SellkeNetwork(net_eq; initial_infected = [1]); noise = SellkeNoise(71002, r))
            @test sum(s1.u[end]) == 6
            c_hh[(5 - s1.u[end][1]) + 1] += 1
            c_net[(5 - s2.u[end][1]) + 1] += 1
        end
        res = two_sample_chisq(c_hh, c_net)
        @test res.pval > 1e-3
        @test res.tv < 0.03

        # Discrete SEIR Households conservation & no double-fire
        for r in 1:200
            sd = solve(prob_seir, SellkeDiscrete(; dt = 0.25, contact = hh, initial_infected = [1]);
                       noise = SellkeNoise(71003, r))
            @test all(st -> sum(st) == 6 && all(>=(0), st), sd.u)
        end
    end

    @testset "CRIT-3: TransmissionTree on SIRS, SI (absorbing), imports & deep iterative Newick" begin
        # 3a. SIRS: recovery time is I->R, NOT R->S; R0 founders are NOT infected nodes
        sirs = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            ω, R --> S
        end
        prob_sirs = SellkeProblem(sirs, [:S => 15, :I => 2, :R => 5], (0.0, 20.0),
                                  [:β => 0.8, :γ => 0.5, :ω => 0.05, :N => 22.0]; seed = 72001)
        sol_sirs = solve(prob_sirs, SellkeIndividual(); save_events = true, save_transmission_tree = true)
        tr_sirs = sol_sirs.transmission_tree
        @test tr_sirs !== nothing
        # Exactly 2 founders (the I0=2 individuals, NOT the R0=5 recovered individuals!)
        @test count(==(0), tr_sirs.infector) == 2
        # Every finite recovery time must match an I->R event (rx 2), NOT R->S (rx 3)!
        rec_ev_times = Set(t for (t, r) in zip(sol_sirs.events.times, sol_sirs.events.reaction_ids) if r == 2)
        for rt in tr_sirs.recovery_time
            if isfinite(rt)
                @test rt in rec_ev_times
            end
        end

        # 3b. SI (absorbing I): founders & infecteds ARE in tree and serve as donors!
        si = @reaction_network begin
            β / N, S + I --> 2I
        end
        prob_si = SellkeProblem(si, [:S => 10, :I => 2], (0.0, 10.0), [:β => 1.0, :N => 12.0]; seed = 72002)
        sol_si = solve(prob_si, SellkeIndividual(); save_transmission_tree = true)
        tr_si = sol_si.transmission_tree
        @test tr_si !== nothing
        @test length(tr_si) == 2 + (10 - sol_si[:S][end])
        @test count(==(0), tr_si.infector) == 2
        @test all(i -> tr_si.infector[i] > 0, 3:length(tr_si))

        # 3c. SIR with spontaneous imports (∅ --> I): imports enter tree with infector == 0
        imp_sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            η, ∅ --> I
        end
        prob_imp = SellkeProblem(imp_sir, [:S => 20, :I => 0, :R => 0], (0.0, 10.0),
                                 [:β => 1.2, :γ => 0.2, :η => 0.5, :N => 20.0]; seed = 72003)
        sol_imp = solve(prob_imp, SellkeIndividual(); save_transmission_tree = true)
        tr_imp = sol_imp.transmission_tree
        @test tr_imp !== nothing
        @test length(tr_imp) > 0
        @test any(==(0), tr_imp.infector)
        # Downstream infections triggered by imported cases have valid positive donor IDs
        @test any(>(0), tr_imp.infector)

        # 3d. Deep 10,000-node chain Newick serialization (iterative, zero stack overflow)
        n_deep = 10_000
        deep_tr = TransmissionTree(
            collect(1:n_deep),
            vcat(0, collect(1:(n_deep - 1))),
            Float64.(0:(n_deep - 1)),
            Float64.(1:n_deep),
            fill(:I, n_deep),
            Union{Symbol, Nothing}[nothing; fill(:I, n_deep - 1)],
            UInt64.(1:n_deep),
            String[],
        )
        nwk = to_newick(deep_tr)
        @test endswith(nwk, ";")
        @test occursin("case_10000:", nwk)
    end

    @testset "CRIT-4: :labelled contract applies drawn permutation to entity IDs" begin
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_lab = SellkeProblem(sir, [:S => 20, :I => 3, :R => 0], (0.0, 30.0),
                                 [:β => 1.2, :γ => 0.2, :N => 23.0];
                                 equivalence = :labelled, seed = 73001)
        sol_lab = solve(prob_lab, SellkeIndividual(); save_transmission_tree = true)
        tr = sol_lab.transmission_tree
        # Extract permuted labels (low 48 bits of entity_id) for non-founder cases
        labels = [Int(eid & 0x0000ffffffffffff) for (inf, eid) in zip(tr.infector, tr.entity_ids) if inf > 0]
        @test length(labels) >= 5
        @test allunique(labels)
        # Must NOT be trivially sequential 1, 2, 3, ...
        @test labels != collect(1:length(labels))
    end

    @testset "HIGH-1: beta_interval & rao_blackwell_posterior hardening" begin
        # 1a. Reject parameter that also enters recovery rate
        bad_rn = @reaction_network begin
            α / N, S + I --> 2I
            α, I --> R
        end
        @test_throws ArgumentError beta_interval(bad_rn, [:S => 20, :I => 2, :R => 0],
                                                 [:α => 0.5, :N => 22.0], 10, SellkeNoise(74000, 1);
                                                 param = :α)

        # 1b. Thread initial_condition = :equilibrium into beta_interval
        g3_sir = @sellke_network begin
            @parameters β γ N
            β / N, S + I --> 2I
            ~ Gamma(3.0, 1 / (3 * γ)), I --> R
        end
        bi_fresh = beta_interval(g3_sir, [:S => 30, :I => 5, :R => 0],
                                 [:β => 0.4, :γ => 0.2, :N => 35.0], 15, SellkeNoise(74001, 1);
                                 param = :β, initial_condition = :fresh)
        bi_eq = beta_interval(g3_sir, [:S => 30, :I => 5, :R => 0],
                              [:β => 0.4, :γ => 0.2, :N => 35.0], 15, SellkeNoise(74001, 1);
                              param = :β, initial_condition = :equilibrium)
        @test bi_fresh.lo != bi_eq.lo

        # 1c. Discrete prior atom support & threads=true in rao_blackwell_posterior
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        disc_prior = DiscreteNonParametric([0.2, 0.4, 0.8], [0.3, 0.4, 0.3])
        rb = rao_blackwell_posterior(sir, [:S => 15, :I => 2, :R => 0],
                                     [:β => 0.4, :γ => 0.2, :N => 17.0],
                                     8, disc_prior, 200; param = :β, seed = 74002, threads = true)
        @test rb.ess > 0
        pos_samples = [s for (s, w) in zip(rb.samples, rb.weights) if w > 0.0]
        @test !isempty(pos_samples)
        @test all(x -> x in (0.2, 0.4, 0.8), pos_samples)
    end

    @testset "HIGH-2: Thread-safe SellkeChainBinomial & ODEProblem ContinuousFlow" begin
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(sir, [:S => 100, :I => 5, :R => 0], (0.0, 20.5),
                             [:β => 0.4, :γ => 0.2, :N => 105.0]; seed = 75001)
        dprob = DiscreteProblem(prob; dt = 1.0)
        # Verify partial final step (20.5 with dt = 1.0 -> t[end] == 20.5)
        sol_cb = solve(dprob, SellkeChainBinomial())
        @test sol_cb.t[end] == 20.5

        # Concurrent solve on shared dprob produces valid, reproducible trajectories
        n_rep = 24
        results = Vector{Vector{Int}}(undef, n_rep)
        Threads.@threads for i in 1:n_rep
            s = solve(dprob, SellkeChainBinomial(); rng = Xoshiro(75000 + i))
            results[i] = s.u[end]
        end
        for i in 1:n_rep
            @test sum(results[i]) == 105
            @test all(>=(0), results[i])
        end
    end

    @testset "HIGH-3 & HIGH-5: SellkeHybrid CHV zero-start, DOPRI5 failure, guards & initial age" begin
        # 3a. CHVInversion(phantom_rate = 0.0) on λ(t) = 0.5 * t (starts at 0!)
        rn_ramp = @reaction_network begin
            a * t, ∅ --> X
        end
        prob_ramp = SellkeProblem(rn_ramp, [:X => 0], (0.0, 4.0), [:a => 1.0])
        # Exact mean = ∫_0^4 t dt = 8.0
        xs = [solve(prob_ramp, SellkeHybrid(CHVInversion(phantom_rate = 0.0));
                    noise = SellkeNoise(76001, r), saveat = [4.0]).u[end][1] for r in 1:400]
        @test 6.5 < mean(xs) < 9.5

        # 3b. Unknown ode_alg throws ArgumentError (no silent fallback)
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_sir = SellkeProblem(sir, [:S => 20, :I => 2, :R => 0], (0.0, 5.0),
                                 [:β => 0.4, :γ => 0.2, :N => 22.0])
        @test_throws ArgumentError solve(prob_sir, SellkeHybrid(CalendarTimeInversion(ode_alg = :not_a_solver)))

        # 3c. DOPRI5 NaN failure returns ReturnCode.Failure instead of silent Success
        bad_cf = ContinuousFlow([1.0], (dxc, xc, xd, t) -> (dxc[1] = NaN))
        sol_fail = solve(prob_sir, SellkeHybrid(CalendarTimeInversion(); continuous_flow = bad_cf))
        @test sol_fail.retcode == SciMLBase.ReturnCode.Failure

        # 3d. AnalyticInversion & QuadratureInversion reject :entry / ContinuousFlow
        @test_throws ArgumentError solve(prob_ramp, SellkeHybrid(QuadratureInversion()))
        @test_throws ArgumentError solve(prob_ramp, SellkeHybrid(AnalyticInversion((u, g, a, b) -> 0.0)))
        ok_cf = ContinuousFlow([1.0], (dxc, xc, xd, t) -> (dxc[1] = -0.1 * xc[1]))
        @test_throws ArgumentError solve(prob_sir, SellkeHybrid(AnalyticInversion((u, g, a, b) -> 0.0); continuous_flow = ok_cf))

        # 3e. CHV & Thinning reject [susceptibility = ...] and Thinning rejects :coupled + bad zero bound
        het_s = @sellke_network begin
            @species S(t) [susceptibility = Gamma(2.0, 0.5)] I(t) R(t)
            @parameters β γ N
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_hs = SellkeProblem(het_s, [:S => 20, :I => 2, :R => 0], (0.0, 5.0), [:β => 0.4, :γ => 0.2, :N => 22.0])
        @test_throws ArgumentError solve(prob_hs, SellkeHybrid(CHVInversion(phantom_rate = 0.1)))
        @test_throws ArgumentError solve(prob_hs, SellkeHybrid(ThinningInversion((xc, u, a, b) -> 10.0)))

        prob_cpl = SellkeProblem(sir, [:S => 20, :I => 2, :R => 0], (0.0, 5.0),
                                 [:β => 0.4, :γ => 0.2, :N => 22.0]; equivalence = :coupled)
        @test_throws ArgumentError solve(prob_cpl, SellkeHybrid(ThinningInversion((xc, u, a, b) -> 10.0)))
        @test_throws DomainError solve(prob_sir, SellkeHybrid(ThinningInversion((xc, u, a, b) -> 0.0)))

        # 3f. ScheduledIntervention at t <= t0 applies immediately, and changing γ takes effect
        iv_t0 = ScheduledIntervention(0.0, [:β => 0.0])
        sol_t0 = solve(prob_sir, SellkeHybrid(CalendarTimeInversion(); interventions = [iv_t0]);
                       noise = SellkeNoise(76002, 1))
        @test sol_t0[:S][end] == 20
        @test sol_t0.hybrid_metadata.n_interventions == 1
        @test sol_t0.severity[:I] > 0.0
    end

    @testset "HIGH-4: Households multi-strain, SIRS re-entry, discrete p=1.0 & tree guard" begin
        # 4a. Multi-strain Households: only strain 2 present -> zero strain 1 infections!
        rn_2s = @reaction_network begin
            β1, S + I1 --> 2I1
            β2, S + I2 --> 2I2
            γ, I1 --> R
            γ, I2 --> R
        end
        hh = Households([4, 4]; β_global = 0.2, β_local = 1.0)
        prob_2s = SellkeProblem(rn_2s, [:S => 7, :I1 => 0, :I2 => 1, :R => 0], (0.0, 50.0),
                                [:β1 => 1.0, :β2 => 1.0, :γ => 0.25]; seed = 77001)
        sol_c = solve(prob_2s, SellkeNetwork(hh; initial_infected = [1]))
        @test all(==(0), sol_c[:I1])
        @test any(>(1), sol_c[:I2]) || sol_c[:R][end] >= 1

        sol_d = solve(prob_2s, SellkeDiscrete(; dt = 0.5, contact = hh, initial_infected = [1]))
        @test all(==(0), sol_d[:I1])

        # Continuous Households rejects save_transmission_tree = true
        @test_throws ArgumentError solve(prob_2s, SellkeNetwork(hh; initial_infected = [1]);
                                         save_transmission_tree = true)

        # 4b. SIRS re-entry on Households (continuous & discrete) conserves N and re-infects
        sirs = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
            ω, R --> S
        end
        prob_hh_sirs = SellkeProblem(sirs, [:S => 7, :I => 1, :R => 0], (0.0, 40.0),
                                     [:β => 1.0, :γ => 0.4, :ω => 0.5]; seed = 77002)
        sc_sirs = solve(prob_hh_sirs, SellkeNetwork(hh; initial_infected = [1]))
        sd_sirs = solve(prob_hh_sirs, SellkeDiscrete(; dt = 0.5, contact = hh, initial_infected = [1]))
        @test all(st -> sum(st) == 8, sc_sirs.u)
        @test all(st -> sum(st) == 8, sd_sirs.u)

        # 4c. Discrete Households with p_local = 1.0 (β_local = size) has zero NaN/heap corruption
        sir_p1 = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        hh_p1 = Households([3, 3]; β_global = 0.0, β_local = 3.0, freq_dep_local = true)
        prob_p1 = SellkeProblem(sir_p1, [:S => 5, :I => 1, :R => 0], (0.0, 5.0),
                                [:β => 1.0, :γ => 1.0]; seed = 77003)
        sol_p1 = solve(prob_p1, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability,
                                               contact = hh_p1, initial_infected = [1]))
        @test sol_p1[:S][end] == 3 # entire household 1 infected in step 1, household 2 untouched
        @test sol_p1[:R][end] == 3
    end

    @testset "HIGH-6: Infectivity heterogeneity does not leak into births, vaccination, or denominators" begin
        # Deterministic extreme infectivity ι = 100.0 (Dirac(100.0)) so any leak is massive!
        rn_leak = @sellke_network begin
            @species S(t) I(t) [infectivity = Dirac(100.0)] R(t)
            @parameters β γ μ
            β / (S + I + R), S + I --> 2I
            γ, I --> R
            μ * (S + I + R), ∅ --> S
        end
        # With β = 0.0, μ = 0.1, N0 = 10 (S=5, I=5, R=0), true birth rate is 0.1 * 10 = 1.0 (NOT 0.1 * 505 = 50.5!)
        prob_leak = SellkeProblem(rn_leak, [:S => 5, :I => 5, :R => 0], (0.0, 1.0),
                                  [:β => 0.0, :γ => 0.0, :μ => 0.1])
        births = [solve(prob_leak, SellkeIndividual(); noise = SellkeNoise(78001, r)).u[end][1] - 5 for r in 1:400]
        @test 0.7 < mean(births) < 1.3
    end

    @testset "HIGH-7 & DSL: `gamma` parameter name, `=>`, multi-line blocks, no Distributions import" begin
        rn_dsl = @sellke_network begin
            @parameters begin
                beta
                gamma
                N
            end
            @species begin
                S(t) = 95
                I(t) = 5
                R(t) = 0
            end
            beta * S * I / N, S => I
            ~ Weibull(2.0, 1 / gamma), I --> R
        end
        # Uses default u0 from @species and parameter literally named `gamma`!
        prob_dsl = SellkeProblem(rn_dsl, Pair{Symbol, Int}[], (0.0, 30.0),
                                 [:beta => 0.4, :gamma => 0.2, :N => 100.0]; seed = 79001)
        sol_dsl = solve(prob_dsl, SellkeIndividual())
        @test sol_dsl.retcode == SciMLBase.ReturnCode.Success
        @test sum(sol_dsl.u[1]) == 100
        @test !isdefined(Sellke, :gamma) || !(:gamma in names(Sellke))
    end

    @testset "HIGH-8 & HIGH-10: Erlang ContinuousFlow projection & competing-exit equilibrium" begin
        g3_death = @sellke_network begin
            @parameters β γ μ N
            β / N, S + I --> 2I
            ~ Gamma(3.0, 1 / (3 * γ)), I --> R
            μ, I --> ∅
        end
        # Equilibrium stage weights with r = 3*0.2 = 0.6 and μ = 0.6 => ρ = 0.5 => [4/7, 2/7, 1/7]
        prob_eq = SellkeProblem(g3_death, [:S => 90, :I => 7, :R => 0], (0.0, 20.0),
                                [:β => 0.4, :γ => 0.2, :μ => 0.6, :N => 97.0];
                                initial_condition = :equilibrium)
        op_eq = ODEProblem(prob_eq; expand_erlang = true)
        @test isapprox(op_eq.u0[2:4], [4.0, 2.0, 1.0]; atol = 1e-12)

        # Erlang-expanded ODEProblem + ContinuousFlow projects I_1+I_2+I_3 back to xd[2]!
        cf = ContinuousFlow([0.0], (dxc, xc, xd, t) -> (dxc[1] = Float64(xd[2])))
        op_cf = ODEProblem(prob_eq; expand_erlang = true, continuous_flow = cf)
        du = zeros(length(op_cf.u0))
        op_cf.f(du, op_cf.u0, op_cf.p, 0.0)
        # xd[2] = sum(I_1 + I_2 + I_3) == 7.0 (NOT just I_1 == 4.0!)
        @test isapprox(du[end], 7.0; atol = 1e-12)

        # jump_affect! + expand_erlang = true is rejected cleanly
        cf_ja = ContinuousFlow([0.0], (dxc, xc, xd, t) -> (dxc[1] = 0.0);
                               jump_affect! = (xc, xd, rx, t) -> (xc[1] += 1.0))
        @test_throws ArgumentError ODEProblem(prob_eq; expand_erlang = true, continuous_flow = cf_ja)
    end

    @testset "HIGH-9: sellke_residuals competing-exit censoring & strict guards" begin
        sir_vac = @reaction_network begin
            β / N, S + I --> 2I
            ν, S --> R
            γ, I --> R
        end
        prob_v = SellkeProblem(sir_vac, [:S => 40, :I => 5, :R => 0], (0.0, 20.0),
                               [:β => 0.5, :ν => 0.1, :γ => 0.2, :N => 45.0]; seed = 80001)
        # Without save_events = true, competing exits must error!
        sol_noev = solve(prob_v, SellkeIndividual())
        @test_throws ArgumentError sellke_residuals(sol_noev)
        # With saveat coarsening, must error!
        sol_sav = solve(prob_v, SellkeIndividual(); saveat = 0.0:1.0:20.0, save_events = true)
        @test_throws ArgumentError sellke_residuals(sol_sav)
        # With save_events = true, vaccinated susceptibles are right-censored and martingale score centers at 0
        m_scores = [begin
            s = solve(prob_v, SellkeIndividual(); noise = SellkeNoise(80002, r), save_events = true)
            sellke_residuals(s).martingale_score
        end for r in 1:400]
        @test abs(mean(m_scores)) < 1.0
    end

    @testset "API & Hygiene: negative seeds, partial remake, EnsembleProblem default, explain, contact checks" begin
        @test SellkeNoise(-42, 1) isa SellkeNoise
        @test KeyedRTCStream(-42, 1) isa KeyedRTCStream
        @test draw_dwell(SellkeNoise(1, 1), Poisson(3.0), UInt64(1), 0, 1) >= 0.0
        @test_throws DomainError draw_dwell(SellkeNoise(1, 1), Dirac(-2.0), UInt64(1), 0, 1)

        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(sir, [:S => 30, :I => 3, :R => 0], (0.0, 20.0),
                             [:β => 0.4, :γ => 0.2, :N => 33.0]; seed = -7)
        # Partial remake merges updated parameter only
        prob2 = remake(prob; p = [:β => 0.8])
        ad2 = prob2.report.structural.adapted
        idx_β = findfirst(==(:β), ad2.parameter_names)
        idx_γ = findfirst(==(:γ), ad2.parameter_names)
        @test prob2.report.param_values[ad2.parameters[idx_β]] == 0.8
        @test prob2.report.param_values[ad2.parameters[idx_γ]] == 0.2

        # Unknown solve kwarg rejected
        @test_throws ArgumentError solve(prob, SellkeIndividual(); save_event = true)

        # Default EnsembleProblem(prob) generates independent trajectories without explicit prob_func!
        ep = EnsembleProblem(prob)
        esol = solve(ep, SellkeIndividual(), EnsembleSerial(); trajectories = 10)
        @test length(unique([s[:S][end] for s in esol.u])) > 1

        # Vector indexing sol[[:S, :I]] and explain(prob)
        sol = solve(prob, SellkeIndividual())
        si_traj = sol[[:S, :I]]
        @test length(si_traj) == length(sol.t)
        @test si_traj[1] == [30, 3]
        io = IOBuffer()
        explain(prob; io = io)
        txt = String(take!(io))
        @test occursin("Classification level", txt)
        @test occursin("SellkeIndividual", txt)

        # Contact structure validation & MultiLayer O(N) global scaling
        @test_throws ArgumentError NetworkContact(3, [(1, 1)])
        @test_throws ArgumentError NetworkContact(3, [(1, 2), (2, 1)]; directed = false)
        @test_throws ArgumentError NetworkContact([0.0 -1.0; 0.0 0.0])
        @test_throws ArgumentError MultiLayer(4, [(groups = [[1, 1, 2], [3, 4]], β = 0.5, freq_dep = true)])
        # MultiLayer with N = 1,000 and β_global > 0 completes quickly without O(N^2) expansion!
        ml_big = MultiLayer(1_000, [(groups = [collect((4k - 3):(4k)) for k in 1:250], β = 0.5, freq_dep = true)];
                            β_global = 0.2)
        rn_ml = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        prob_ml = SellkeProblem(rn_ml, [:S => 999, :I => 1, :R => 0], (0.0, 20.0), [:β => 1.0, :γ => 0.3]; seed = 81001)
        s_ml = solve(prob_ml, SellkeNetwork(ml_big; initial_infected = [1]))
        @test s_ml.retcode == SciMLBase.ReturnCode.Success
        @test sum(s_ml.u[end]) == 1_000
    end

end
