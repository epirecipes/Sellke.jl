using Test
using Sellke
using Catalyst
using Distributions
using SciMLBase
using Statistics

# Exact analytical Reed–Frost final-size PMF via dynamic programming on (S, I)
function _exact_reed_frost_pmf(S0::Int, I0::Int, p::Float64)::Vector{Float64}
    # state prob[(s, i)] = probability of reaching (S = s, I = i)
    q = 1.0 - p
    cur = Dict{Tuple{Int, Int}, Float64}((S0, I0) => 1.0)
    final_z = zeros(Float64, S0 + 1) # index z+1 => Z = z infected out of S0
    while !isempty(cur)
        nxt = Dict{Tuple{Int, Int}, Float64}()
        for ((s, i), prob) in cur
            if i == 0 || s == 0
                z = S0 - s
                final_z[z + 1] += prob
            else
                p_inf = 1.0 - q^i
                d = Binomial(s, p_inf)
                for k in 0:s
                    pk = pdf(d, k)
                    pk > 0.0 || continue
                    key = (s - k, k)
                    nxt[key] = get(nxt, key, 0.0) + prob * pk
                end
            end
        end
        cur = nxt
    end
    return final_z
end

@testset "Discrete-Time Sellke Construction (SellkeDiscrete)" begin
    @testset "Constructor Validation & reed_frost_rate" begin
        @test reed_frost_rate(0.0) == 0.0
        @test isapprox(reed_frost_rate(0.25), -log(0.75); atol = 1e-15)
        @test reed_frost_rate(1.0) == Inf
        @test_throws DomainError reed_frost_rate(-0.01)
        @test_throws DomainError reed_frost_rate(1.01)

        @test_throws ArgumentError SellkeDiscrete(; dt = 0.0)
        @test_throws ArgumentError SellkeDiscrete(; dt = -1.0)
        @test_throws ArgumentError SellkeDiscrete(; hazard_mode = :bad)
        @test_throws ArgumentError SellkeDiscrete(; within_step = :bad)
        @test_throws ArgumentError SellkeDiscrete(; dwell_rounding = :bad)

        alg_alias = SellkeDiscrete(0.5; hazard_mode = :rate)
        @test alg_alias.dt == 0.5
        @test alg_alias.hazard_mode === :exp_survival
    end

    @testset "Exact Reed–Frost Chain-Binomial Distribution & Pathwise Parity" begin
        S0, I0, p_rf = 5, 1, 0.25
        exact_pmf = _exact_reed_frost_pmf(S0, I0, p_rf)
        @test isapprox(sum(exact_pmf), 1.0; atol = 1e-12)

        # Model parameterized directly by per-contact probability p
        rn_prob = @sellke_network begin
            p_c, S + I --> 2I
            ~ Dirac(1.0), I --> R
        end
        prob_p = SellkeProblem(rn_prob, [:S => S0, :I => I0, :R => 0], (0.0, 20.0),
                               [:p_c => p_rf]; seed = 31001)

        # Equivalent model parameterized by log-survival hazard rate reed_frost_rate(p)
        rn_rate = @sellke_network begin
            β, S + I --> 2I
            ~ Dirac(1.0), I --> R
        end
        prob_r = SellkeProblem(rn_rate, [:S => S0, :I => I0, :R => 0], (0.0, 20.0),
                               [:β => reed_frost_rate(p_rf)]; seed = 31001)

        # 1. Exact pathwise identity between :probability mode, :exp_survival mode, and SellkeFinalSize!
        for rep in 1:100
            sp = solve(prob_p, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability); replicate = rep)
            sr = solve(prob_r, SellkeDiscrete(; dt = 1.0, hazard_mode = :exp_survival); replicate = rep)
            fs = final_size(prob_r; replicate = rep)
            @test sp.u == sr.u
            @test (S0 - sp[:S][end]) == fs.total_infected
            @test all(all(>=(0), st) for st in sp.u)
        end

        # 2. Exact Monte Carlo match against analytical Reed–Frost PMF (M = 8,000)
        M = 8_000
        counts = zeros(Int, S0 + 1)
        for rep in 1:M
            sol = solve(prob_p, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability);
                        replicate = rep, saveat = [20.0])
            z = S0 - sol[:S][end]
            counts[z + 1] += 1
        end
        expected = exact_pmf .* M
        chi2 = sum((counts[k] - expected[k])^2 / expected[k] for k in eachindex(counts))
        pval = ccdf(Chisq(S0), chi2)
        @test pval > 0.01
        @test maximum(abs.(counts ./ M .- exact_pmf)) < 0.015
    end

    @testset "Strict Non-Negativity Guarantee & Domain Validation" begin
        # Extreme rates + large dt in :exp_survival mode: populations MUST stay >= 0!
        rn_ext = @reaction_network begin
            β / N, S + I --> 2I
            μ, S --> 0
            ν, S --> V
            γ, I --> R
        end
        prob_ext = SellkeProblem(rn_ext, [:S => 50, :I => 5, :R => 0, :V => 0], (0.0, 20.0),
                                 [:β => 200.0, :N => 55.0, :μ => 10.0, :ν => 10.0, :γ => 5.0];
                                 seed = 31002)
        for ws in (:substep, :ordered)
            for rep in 1:30
                sol = solve(prob_ext, SellkeDiscrete(; dt = 2.0, within_step = ws); replicate = rep)
                @test all(all(>=(0), st) for st in sol.u)
                # Total living + dead cannot exceed initial population
                @test all(sum(st) <= 55 for st in sol.u)
            end
        end

        # Deterministic p = 1.0 in :probability mode: infects every susceptible cleanly in step 1
        rn_p1 = @sellke_network begin
            p_c, S + I --> 2I
            ~ Dirac(1.0), I --> R
        end
        prob_p1 = SellkeProblem(rn_p1, [:S => 40, :I => 1, :R => 0], (0.0, 5.0),
                                [:p_c => 1.0]; seed = 31003)
        sol_p1 = solve(prob_p1, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability))
        @test sol_p1[:S][2] == 0
        @test sol_p1[:I][2] == 40
        @test sol_p1[:R][2] == 1
        @test sol_p1[:I][3] == 0
        @test sol_p1[:R][3] == 41
        @test all(all(>=(0), st) for st in sol_p1.u)

        # Invalid probability > 1.0 raises DomainError in :probability mode
        prob_bad = remake(prob_p1; p = [:p_c => 1.2])
        @test_throws DomainError solve(prob_bad, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability))

        # Invalid Markov exit probability > 1.0 raises DomainError in :probability mode
        rn_bad_rec = @reaction_network begin
            p_c, S + I --> 2I
            p_r, I --> R
        end
        prob_bad_rec = SellkeProblem(rn_bad_rec, [:S => 20, :I => 2, :R => 0], (0.0, 5.0),
                                     [:p_c => 0.1, :p_r => 1.5]; seed = 31004)
        @test_throws DomainError solve(prob_bad_rec, SellkeDiscrete(; dt = 1.0, hazard_mode = :probability))
    end

    @testset "Discrete Non-Parametric Dwells & Continuous-Time Limit (dt -> 0)" begin
        # General discrete infectious duration: exact pathwise identity with SellkeFinalSize!
        rn_dnp = @sellke_network begin
            β / N, S + I --> 2I
            ~ DiscreteNonParametric([1.0, 2.0, 3.0], [0.2, 0.5, 0.3]), I --> R
        end
        prob_dnp = SellkeProblem(rn_dnp, [:S => 50, :I => 2, :R => 0], (0.0, Inf),
                                 [:β => 0.9, :N => 52.0]; seed = 31005)
        for rep in 1:50
            sol = solve(prob_dnp, SellkeDiscrete(; dt = 1.0); replicate = rep)
            fs = final_size(prob_dnp; replicate = rep)
            @test (50 - sol[:S][end]) == fs.total_infected
        end

        # Markov SIR: SellkeDiscrete converges to continuous-time SellkeIndividual as dt -> 0
        rn_sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_sir = SellkeProblem(rn_sir, [:S => 75, :I => 5, :R => 0], (0.0, 60.0),
                                 [:β => 0.5, :γ => 0.2, :N => 80.0]; seed = 31006)
        M = 500
        mean_cont = mean(75 - solve(prob_sir, SellkeIndividual(); replicate = r, saveat = [60.0])[:S][end] for r in 1:M)
        mean_dt05 = mean(75 - solve(prob_sir, SellkeDiscrete(; dt = 0.05); replicate = r, saveat = [60.0])[:S][end] for r in 1:M)
        @test abs(mean_dt05 - mean_cont) < 2.0

        # Non-exponential Gamma(3) SIR with small dt matches continuous-time SellkeIndividual
        rn_gam = @sellke_network begin
            β / N, S + I --> 2I
            ~ Gamma(3.0, 5.0 / 3.0), I --> R
        end
        prob_gam = SellkeProblem(rn_gam, [:S => 75, :I => 5, :R => 0], (0.0, 60.0),
                                 [:β => 0.5, :N => 80.0]; seed = 31007)
        mean_gc = mean(75 - solve(prob_gam, SellkeIndividual(); replicate = r, saveat = [60.0])[:S][end] for r in 1:300)
        mean_gd = mean(75 - solve(prob_gam, SellkeDiscrete(; dt = 0.05); replicate = r, saveat = [60.0])[:S][end] for r in 1:300)
        @test abs(mean_gd - mean_gc) < 2.5
    end

    @testset "Open Populations (Births, Deaths, SIRS) & Periodic Rebasing" begin
        rn_open = @sellke_network begin
            μ * N0,              0 --> S
            β / (S + I + R),     S + I --> 2I
            μ,                   S --> 0
            ~ Gamma(3.0, 5.0 / 3.0), I --> R
            μ,                   I --> 0
            μ,                   R --> 0
        end
        prob_open = SellkeProblem(rn_open, [:S => 80, :I => 10, :R => 10], (0.0, 120.0),
                                  [:β => 0.6, :μ => 0.02, :N0 => 100.0]; seed = 31008)
        sol_open = solve(prob_open, SellkeDiscrete(; dt = 0.5, rebase_interval = 50))
        @test sol_open.retcode == SciMLBase.ReturnCode.Success
        @test all(all(>=(0), st) for st in sol_open.u)
        @test sol_open.rebase_count > 0
        @test sol_open.t[end] == 120.0

        # Endemic SIRS: exact conservation and agreement with SellkeIndividual at small dt
        rn_sirs = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            ω, R --> S
        end
        prob_sirs = SellkeProblem(rn_sirs, [:S => 80, :I => 15, :R => 5], (0.0, 50.0),
                                  [:β => 0.5, :γ => 0.2, :ω => 0.08, :N => 100.0]; seed = 31009)
        sol_sirs = solve(prob_sirs, SellkeDiscrete(; dt = 0.25, rebase_interval = 100))
        @test all(sum(st) == 100 && all(>=(0), st) for st in sol_sirs.u)
        m_c = mean(solve(prob_sirs, SellkeIndividual(); replicate = r, saveat = [50.0])[:I][end] for r in 1:250)
        m_d = mean(solve(prob_sirs, SellkeDiscrete(; dt = 0.05); replicate = r, saveat = [50.0])[:I][end] for r in 1:250)
        @test abs(m_d - m_c) < 3.0
    end

    @testset "Renewal (@infectivity), Seasonal Hazards, Interventions, WAIFW, Heterogeneity & Tree" begin
        # 1. Discrete Kermack–McKendrick renewal kernel
        rn_ren = @sellke_network begin
            β / N, S + I --> 2I
            ~ Dirac(8.0), I --> R
            @infectivity I(τ) = (τ / 2.0) * exp(1.0 - τ / 2.0)
        end
        prob_ren_lo = SellkeProblem(rn_ren, [:S => 95, :I => 5, :R => 0], (0.0, 40.0),
                                    [:β => 0.15, :N => 100.0]; seed = 31010)
        prob_ren_hi = remake(prob_ren_lo; p = [:β => 0.55, :N => 100.0])
        m_lo = mean(95 - solve(prob_ren_lo, SellkeDiscrete(; dt = 0.5); replicate = r, saveat = [40.0])[:S][end] for r in 1:50)
        m_hi = mean(95 - solve(prob_ren_hi, SellkeDiscrete(; dt = 0.5); replicate = r, saveat = [40.0])[:S][end] for r in 1:50)
        @test m_hi > m_lo + 20.0

        # 2. Time-varying seasonal forcing vs SellkeHybrid
        @variables t
        rn_seas = @reaction_network begin
            (β / N) * (1 + ε * cos(ν * t)), S + I --> 2I
            γ, I --> R
        end
        prob_seas = SellkeProblem(rn_seas, [:S => 90, :I => 10, :R => 0], (0.0, 15.0),
                                  [:β => 0.45, :ε => 0.5, :ν => 2π / 10.0, :γ => 0.2, :N => 100.0];
                                  seed = 31011)
        ms_h = mean(90 - solve(prob_seas, SellkeHybrid(CalendarTimeInversion()); replicate = r, saveat = [15.0])[:S][end] for r in 1:200)
        ms_d = mean(90 - solve(prob_seas, SellkeDiscrete(; dt = 0.05); replicate = r, saveat = [15.0])[:S][end] for r in 1:200)
        @test abs(ms_d - ms_h) < 3.0

        # 3. ScheduledIntervention reduces outbreak size monotonically on shared noise
        rn_iv = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob_iv = SellkeProblem(rn_iv, [:S => 190, :I => 10, :R => 0], (0.0, 40.0),
                                [:β => 0.6, :γ => 0.2, :N => 200.0]; seed = 31012)
        iv = [ScheduledIntervention(4.0, :β => 0.05)]
        for rep in 1:20
            s_base = solve(prob_iv, SellkeDiscrete(; dt = 0.5); replicate = rep)
            s_int  = solve(prob_iv, SellkeDiscrete(; dt = 0.5, interventions = iv); replicate = rep)
            @test s_int[:S][end] >= s_base[:S][end]
        end

        # 4. Individual susceptibility + infectivity heterogeneity & TransmissionTree invariance
        rn_het = @sellke_network begin
            @species S(t) [susceptibility = Gamma(0.8, 1.0 / 0.8)]
            @species I(t) [infectivity = Gamma(0.5, 1.0 / 0.5)]
            β / N, S + I --> 2I
            ~ Gamma(3.0, 5.0 / 3.0), I --> R
        end
        prob_het = SellkeProblem(rn_het, [:S => 95, :I => 5, :R => 0], (0.0, 50.0),
                                 [:β => 0.6, :N => 100.0]; seed = 31013)
        s_notree = solve(prob_het, SellkeDiscrete(; dt = 1.0); save_transmission_tree = false)
        s_tree   = solve(prob_het, SellkeDiscrete(; dt = 1.0); save_transmission_tree = true)
        @test s_notree.t == s_tree.t
        @test s_notree.u == s_tree.u
        tr = s_tree.transmission_tree
        @test tr !== nothing
        @test length(tr.node_ids) == 5 + (95 - s_tree[:S][end])
        # Strictly positive discrete generation time: child always infected strictly after parent!
        for k in eachindex(tr.node_ids)
            p_id = tr.infector[k]
            if p_id > 0
                @test tr.infection_time[k] > tr.infection_time[p_id]
                @test tr.infection_time[k] <= tr.recovery_time[p_id] + 1e-12
            end
        end
        @test !isempty(to_newick(tr))
    end

    @testset "Discrete-Time Structured Populations (NetworkContact, Households, MultiLayer, SpatialKernel)" begin
        # 1. Complete graph with SellkeDiscrete(hazard_mode=:probability) matches exact Reed–Frost PMF!
        S0, I0, p_rf = 5, 1, 0.25
        exact_pmf = _exact_reed_frost_pmf(S0, I0, p_rf)
        net_k6 = complete_network(S0 + I0; weight = 1.0)
        rn_net = @sellke_network begin
            p_c, S + I --> 2I
            ~ Dirac(1.0), I --> R
        end
        prob_net = SellkeProblem(rn_net, [:S => S0, :I => I0, :R => 0], (0.0, 20.0),
                                 [:p_c => p_rf]; seed = 31014)
        alg_net = SellkeDiscrete(; dt = 1.0, hazard_mode = :probability, contact = net_k6)
        M = 5_000
        counts = zeros(Int, S0 + 1)
        for rep in 1:M
            sol = solve(prob_net, alg_net; replicate = rep, saveat = [20.0])
            counts[(S0 - sol[:S][end]) + 1] += 1
        end
        expected = exact_pmf .* M
        chi2 = sum((counts[k] - expected[k])^2 / expected[k] for k in eachindex(counts))
        @test ccdf(Chisq(S0), chi2) > 0.01

        # 2. Network with TransmissionTree + SIRS re-entry
        N_ring = 40
        out_nb = [[(mod1(i + 1, N_ring), 1.0), (mod1(i - 1, N_ring), 1.0),
                   (mod1(i + 2, N_ring), 1.0), (mod1(i - 2, N_ring), 1.0)] for i in 1:N_ring]
        net_ring = NetworkContact(N_ring, out_nb)
        rn_sirs_net = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
            ω, R --> S
        end
        prob_rn = SellkeProblem(rn_sirs_net, [:S => 38, :I => 2, :R => 0], (0.0, 30.0),
                                [:β => 0.25, :γ => 0.2, :ω => 0.1]; seed = 31015)
        sol_rn = solve(prob_rn, SellkeDiscrete(; dt = 0.5, contact = net_ring);
                       save_transmission_tree = true)
        @test all(sum(st) == N_ring && all(>=(0), st) for st in sol_rn.u)
        @test sol_rn.transmission_tree !== nothing
        for k in eachindex(sol_rn.transmission_tree.node_ids)
            pid = sol_rn.transmission_tree.infector[k]
            if pid > 0
                @test sol_rn.transmission_tree.infection_time[k] > sol_rn.transmission_tree.infection_time[pid]
            end
        end

        # 3. Two-level Households, MultiLayer, and SpatialKernel
        hh = Households(fill(4, 25); β_local = 0.8, β_global = 0.15)
        rn_hh = @sellke_network begin
            β, S + I --> 2I
            ~ Gamma(3.0, 4.0 / 3.0), I --> R
        end
        prob_hh = SellkeProblem(rn_hh, [:S => 98, :I => 2, :R => 0], (0.0, 40.0),
                                [:β => 1.0]; seed = 31016)
        sol_hh = solve(prob_hh, SellkeDiscrete(; dt = 0.5, contact = hh))
        @test all(sum(st) == 100 && all(>=(0), st) for st in sol_hh.u)
        @test sol_hh[:S][end] < 98

        ml = MultiLayer(40, [
            (groups = [collect((4*(h-1)+1):(4*h)) for h in 1:10], β = 0.5, freq_dep = true),
            (groups = [collect((8*(w-1)+1):(8*w)) for w in 1:5],  β = 0.3, freq_dep = true),
        ]; β_global = 0.05)
        prob_ml = SellkeProblem(rn_hh, [:S => 38, :I => 2, :R => 0], (0.0, 40.0),
                                [:β => 1.0]; seed = 31017)
        sol_ml = solve(prob_ml, SellkeDiscrete(; dt = 0.5, contact = ml))
        @test all(sum(st) == 40 && all(>=(0), st) for st in sol_ml.u)

        coords = Matrix{Float64}(undef, 2, 25)
        for i in 1:25
            coords[1, i] = Float64(mod(i - 1, 5))
            coords[2, i] = Float64(div(i - 1, 5))
        end
        sk = SpatialKernel(coords, d -> 0.4 * exp(-d))
        prob_sk = SellkeProblem(rn_hh, [:S => 23, :I => 2, :R => 0], (0.0, 30.0),
                                [:β => 1.0]; seed = 31018)
        sol_sk = solve(prob_sk, SellkeDiscrete(; dt = 0.5, contact = sk);
                       save_transmission_tree = true)
        @test all(sum(st) == 25 && all(>=(0), st) for st in sol_sk.u)
        @test sol_sk.transmission_tree !== nothing
    end

    @testset "Ensemble Thread-Invariance & saveat Invariance" begin
        rn = @sellke_network begin
            β / N, S + I --> 2I
            ~ Gamma(3.0, 5.0 / 3.0), I --> R
        end
        prob = SellkeProblem(rn, [:S => 95, :I => 5, :R => 0], (0.0, 40.0),
                             [:β => 0.45, :N => 100.0]; seed = 31019)
        ep = EnsembleProblem(prob; prob_func = sellke_ensemble_prob_func)
        alg = SellkeDiscrete(; dt = 0.5)
        ens_s = solve(ep, alg, EnsembleSerial(); trajectories = 16)
        ens_t = solve(ep, alg, EnsembleThreads(); trajectories = 16)
        for k in 1:16
            @test ens_s[k].t == ens_t[k].t
            @test ens_s[k].u == ens_t[k].u
        end

        grid = [0.0, 5.0, 10.0, 20.0, 40.0]
        s_full = solve(prob, alg)
        s_grid = solve(prob, alg; saveat = grid)
        @test s_grid.t == grid
        for (idx, tg) in enumerate(grid)
            @test s_grid.u[idx] == s_full(tg)
        end
    end
end
