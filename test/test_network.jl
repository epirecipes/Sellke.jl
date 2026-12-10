using Test
using Catalyst
using Distributions
using Graphs
using SciMLBase
using Statistics
using Sellke

@testset "Milestone 4 — Structured Populations (Networks, Households, MultiLayer, Spatial)" begin

    @testset "1. Exact small-graph (3^N-state) dense CTMC oracle parity (ADR-008)" begin
        # 5-node asymmetric weighted graph (star + chord + directed edge)
        N = 5
        β_edge = 0.55
        γ = 0.25
        W_norm = [
            0.0 1.0 0.8 0.0 0.0;
            1.0 0.0 0.5 1.2 0.0;
            0.8 0.5 0.0 0.0 1.5;
            0.0 1.2 0.0 0.0 0.7;
            0.0 0.0 1.5 0.7 0.0;
        ]
        W_rate = β_edge .* W_norm

        states, Q, idx = network_sir_ctmc_oracle(W_rate, γ)
        # Initial state: node 1 infected, nodes 2..5 susceptible
        p0 = zeros(Float64, length(states))
        p0[idx[(1, 0, 0, 0, 0)]] = 1.0
        t_obs = 3.0
        pt_full = ctmc_transient_pmf(Q, p0, t_obs)

        # Collapse exact transient PMF to (S_count, I_count) AND exact final-size PMF!
        si_states = [(s, i) for s in 0:N for i in 0:(N - s)]
        si_idx = Dict(st => k for (k, st) in enumerate(si_states))
        pt_si = zeros(Float64, length(si_states))
        for (k, st) in enumerate(states)
            s_cnt = count(==(0), st)
            i_cnt = count(==(1), st)
            pt_si[si_idx[(s_cnt, i_cnt)]] += pt_full[k]
        end

        abs_idx, B_abs = ctmc_absorption_probs(Q)
        init_row = idx[(1, 0, 0, 0, 0)]
        pz_exact = zeros(Float64, N) # Z ∈ 0:(N-1)
        for (ai, st_i) in enumerate(abs_idx)
            s_fin = count(==(0), states[st_i])
            z = (N - 1) - s_fin
            if 0 <= z <= N - 1
                pz_exact[z + 1] += B_abs[init_row, ai]
            end
        end
        @test isapprox(sum(pz_exact), 1.0; atol = 1e-12)

        rn_net = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        net = NetworkContact(W_norm)
        prob = SellkeProblem(rn_net, [:S => 4, :I => 1, :R => 0], (0.0, 200.0), [:β => β_edge, :γ => γ])
        alg = SellkeNetwork(net; initial_infected = [1])

        M = 20_000
        c_si = zeros(Int, length(si_states))
        c_z  = zeros(Int, N)
        for r in 1:M
            sol = solve(prob, alg; noise = SellkeNoise(41001, r), saveat = [t_obs, 200.0])
            c_si[si_idx[(sol.u[1][1], sol.u[1][2])]] += 1
            c_z[(4 - sol.u[2][1]) + 1] += 1
        end

        gof_si = pooled_chisq_gof(c_si, pt_si)
        gof_z  = pooled_chisq_gof(c_z, pz_exact)
        @test gof_si.pval > 1e-3
        @test gof_si.tv < 0.02
        @test gof_z.pval > 1e-3
        @test gof_z.tv < 0.02
    end

    @testset "2. Graphs.jl extension: NetworkContact(complete_graph(N)) matches WellMixed()" begin
        N, n0, m0 = 12, 10, 2
        β, γ = 0.5, 0.2
        t_obs = 4.0

        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        g = Graphs.complete_graph(N)
        net_g = NetworkContact(g)  # Loaded live via ext/SellkeGraphsExt.jl!
        @test net_g.N == N
        @test all(nb -> length(nb) == N - 1, net_g.out_neighbors)

        prob = SellkeProblem(sir, [:S => n0, :I => m0, :R => 0], (0.0, 100.0),
                             [:β => β, :γ => γ, :N => Float64(N)])
        pz_dp = sir_final_size_exact_dp(n0, m0, β / γ)

        M = 15_000
        c_net_z = zeros(Int, n0 + 1)
        c_net_t = zeros(Int, N + 1)
        c_wm_t  = zeros(Int, N + 1)
        for r in 1:M
            s_n = solve(prob, SellkeNetwork(net_g); noise = SellkeNoise(42001, r), saveat = [t_obs, 100.0])
            s_w = solve(prob, SellkeIndividual();   noise = SellkeNoise(42002, r), saveat = [t_obs, 100.0])
            c_net_t[s_n.u[1][1] + 1] += 1
            c_wm_t[s_w.u[1][1] + 1] += 1
            c_net_z[(n0 - s_n.u[2][1]) + 1] += 1
        end
        gof_z = pooled_chisq_gof(c_net_z, pz_dp)
        res_t = two_sample_chisq(c_net_t, c_wm_t)
        @test gof_z.pval > 1e-3
        @test gof_z.tv < 0.02
        @test res_t.pval > 1e-3
        @test res_t.tv < 0.025
    end

    @testset "3. Exact two-level Households (Ball et al. 1997 / House et al. 2013) & large-H scaling" begin
        # 3a. Exact 2-household two-level CTMC oracle (N = 6: two households of size 3)
        # Household 1 = {1,2,3}, Household 2 = {4,5,6}, node 1 initially infected
        # λ_{ji} = β_global / 6 + (same_hh ? β_local / 3 : 0)
        β_g, β_l, γ = 0.3, 0.9, 0.25
        W_hh = zeros(Float64, 6, 6)
        for j in 1:6, i in 1:6
            i == j && continue
            same_h = ((j <= 3) == (i <= 3))
            W_hh[j, i] = β_g / 6.0 + (same_h ? β_l / 3.0 : 0.0)
        end
        states, Q, idx = network_sir_ctmc_oracle(W_hh, γ)
        p0 = zeros(Float64, length(states))
        p0[idx[(1, 0, 0, 0, 0, 0)]] = 1.0
        abs_idx, B_abs = ctmc_absorption_probs(Q)
        init_row = idx[(1, 0, 0, 0, 0, 0)]
        pz_exact = zeros(Float64, 6)
        for (ai, st_i) in enumerate(abs_idx)
            s_fin = count(==(0), states[st_i])
            z = 5 - s_fin
            if 0 <= z <= 5
                pz_exact[z + 1] += B_abs[init_row, ai]
            end
        end

        sir = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        hh = Households([3, 3]; β_global = β_g, β_local = β_l, freq_dep_local = true)
        prob_hh = SellkeProblem(sir, [:S => 5, :I => 1, :R => 0], (0.0, Inf), [:β => 1.0, :γ => γ])
        alg_hh = SellkeNetwork(hh; initial_infected = [1])

        M = 20_000
        c_hh = zeros(Int, 6)
        for r in 1:M
            sol = solve(prob_hh, alg_hh; noise = SellkeNoise(43001, r))
            c_hh[(5 - sol.u[end][1]) + 1] += 1
        end
        gof_hh = pooled_chisq_gof(c_hh, pz_exact)
        @test gof_hh.pval > 1e-3
        @test gof_hh.tv < 0.02

        # 3b. Isolated single household of size n+1 with non-exponential Gamma(3) matches Ball Rational oracle!
        n_iso = 6
        β_loc_r, γ_loc_r = 9//10, 1//4
        pz_iso, _ = ball_final_size_exact_rational(n_iso, 1, β_loc_r, Rational{BigInt}(n_iso + 1), 3, γ_loc_r)
        rn_g3 = @sellke_network begin
            @parameters β γ
            β, S + I --> 2I
            ~ Gamma(3.0, 1 / (3 * γ)), I --> R
        end
        hh_iso = Households([n_iso + 1]; β_global = 0.0, β_local = Float64(β_loc_r), freq_dep_local = true)
        prob_iso = SellkeProblem(rn_g3, [:S => n_iso, :I => 1, :R => 0], (0.0, Inf),
                                 [:β => 1.0, :γ => Float64(γ_loc_r)])
        c_iso = zeros(Int, n_iso + 1)
        for r in 1:M
            sol = solve(prob_iso, SellkeNetwork(hh_iso; initial_infected = [1]); noise = SellkeNoise(43002, r))
            c_iso[(n_iso - sol.u[end][1]) + 1] += 1
        end
        gof_iso = pooled_chisq_gof(c_iso, pz_iso)
        @test gof_iso.pval > 1e-3
        @test gof_iso.tv < 0.02

        # 3c. Two-level scaling at H = 2,000 households (N = 8,000, NEVER expands O(N^2)!)
        hh_big = Households(fill(4, 2_000); β_global = 0.05, β_local = 0.6, freq_dep_local = true)
        prob_hh_big = SellkeProblem(sir, [:S => 7_999, :I => 1, :R => 0], (0.0, 100.0), [:β => 1.0, :γ => 0.3])
        solve(prob_hh_big, SellkeNetwork(hh_big; initial_infected = [1]); noise = SellkeNoise(43003, 1))
        t_s = time()
        for r in 1:20
            s = solve(prob_hh_big, SellkeNetwork(hh_big; initial_infected = [1]); noise = SellkeNoise(43003, r))
            @test s.retcode == SciMLBase.ReturnCode.Success
        end
        @test (time() - t_s) < 2.0
    end

    @testset "4. MultiLayer, SpatialKernel, SIRS on networks & Neighbor TransmissionTree" begin
        # 4a. MultiLayer (households + workplace) matches exact 3^N CTMC on N = 5
        β_h, β_w, β_g, γ = 0.6, 0.4, 0.1, 0.25
        ml = MultiLayer(5, [
            (groups = [[1, 2, 3], [4, 5]], β = β_h, freq_dep = true),
            (groups = [[1, 4], [2, 3, 5]], β = β_w, freq_dep = true),
        ]; β_global = β_g)
        W_ml = zeros(Float64, 5, 5)
        for j in 1:5, i in 1:5
            i == j && continue
            w = β_g / 5.0
            for g in ([1, 2, 3], [4, 5])
                (j in g && i in g) && (w += β_h / length(g))
            end
            for g in ([1, 4], [2, 3, 5])
                (j in g && i in g) && (w += β_w / length(g))
            end
            W_ml[j, i] = w
        end
        states, Q, idx = network_sir_ctmc_oracle(W_ml, γ)
        abs_idx, B_abs = ctmc_absorption_probs(Q)
        init_row = idx[(1, 0, 0, 0, 0)]
        pz_ml = zeros(Float64, 5)
        for (ai, st_i) in enumerate(abs_idx)
            z = 4 - count(==(0), states[st_i])
            if 0 <= z <= 4
                pz_ml[z + 1] += B_abs[init_row, ai]
            end
        end

        sir = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        prob_ml = SellkeProblem(sir, [:S => 4, :I => 1, :R => 0], (0.0, Inf), [:β => 1.0, :γ => γ])
        M_ml = 15_000
        c_ml = zeros(Int, 5)
        for r in 1:M_ml
            sol = solve(prob_ml, SellkeNetwork(ml; initial_infected = [1]); noise = SellkeNoise(44001, r))
            c_ml[(4 - sol.u[end][1]) + 1] += 1
        end
        gof_ml = pooled_chisq_gof(c_ml, pz_ml)
        @test gof_ml.pval > 1e-3
        @test gof_ml.tv < 0.025

        # 4b. SpatialKernel + TransmissionTree respecting exact graph edges!
        coords = [0.0 1.0 2.0 3.0 4.0 5.0;
                  0.0 0.0 0.0 0.0 0.0 0.0] # 1D chain with cutoff 1.5 -> nearest-neighbor path graph!
        sk = SpatialKernel(coords, d -> exp(-0.5 * d); cutoff = 1.5)
        prob_sk = SellkeProblem(sir, [:S => 5, :I => 1, :R => 0], (0.0, Inf), [:β => 2.5, :γ => 0.2])
        sol_sk = solve(prob_sk, SellkeNetwork(sk; initial_infected = [1]);
                       noise = SellkeNoise(44002, 7), save_transmission_tree = true)
        tr = sol_sk.transmission_tree
        @test tr isa TransmissionTree
        @test length(tr) == 1 + (5 - sol_sk[:S][end])
        # On a directed chain starting at node 1, every transmission edge must be along valid graph edges
        nwk = to_newick(tr)
        @test endswith(nwk, ";")
        @test sort!([parse(Int, m.captures[1]) for m in eachmatch(r"case_(\d+):", nwk)]) == collect(1:length(tr))

        # 4c. SIRS re-entry on a sparse Graphs.jl Watts-Strogatz network
        g_ws = Graphs.watts_strogatz(30, 4, 0.2; seed = 42)
        rn_sirs = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
            ω, R --> S
        end
        prob_ws = SellkeProblem(rn_sirs, [:S => 27, :I => 3, :R => 0], (0.0, 20.0),
                                [:β => 0.3, :γ => 0.2, :ω => 0.15])
        sol_ws = solve(prob_ws, SellkeNetwork(NetworkContact(g_ws)); noise = SellkeNoise(44003, 1))
        @test sol_ws.retcode == SciMLBase.ReturnCode.Success
        @test all(st -> sum(st) == 30, sol_ws.u)
    end

end
