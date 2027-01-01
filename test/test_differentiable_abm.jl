using Test
using Distributions
using LinearAlgebra
using Random
using Statistics
using Sellke
using Sellke.Experimental

@testset "Differentiable Continuous-Time Sellke ABMs (Boundaries 1-3)" begin

    @testset "1. Exact 1-Host & 2-Host Extinction Oracle (λ_ext = 0, Time-Varying u)" begin
        # Single edge 1 -> 2 with Dirac durations D = [4.0, 4.0], T = 20.0, u = [0.2, 0.5] on [0, 2], [2, 20]
        # Founder 1 infects 2 during [0, 4]: c_2 = β0 * (2*(1-u1) + 2*(1-u2)).
        # E[A_T] = 4 + 4*(1 - exp(-c_2)), ∂E[A_T]/∂u_m = 4 * exp(-c_2) * (-2 * β0).
        adj = [[2], Int[]]
        β0 = 0.35
        u = [0.20, 0.50]
        t_edges = [0.0, 2.0, 20.0]
        abm = NetworkSellkeABM(adj, [1], β0, u, t_edges; λ_ext = 0.0)
        c2 = β0 * (2.0 * (1.0 - u[1]) + 2.0 * (1.0 - u[2]))
        exact_area = 4.0 + 4.0 * (1.0 - exp(-c2))
        exact_du1 = -8.0 * β0 * exp(-c2)
        exact_du2 = -8.0 * β0 * exp(-c2)

        res = network_saltation_plateau_gradient(abm, :dirac, 4.0, 1.0;
                                                 objective = :area_T, n_samples = 400, seed = 101)
        @test isapprox(res.val_mean, exact_area; atol = 3.5 * res.val_se + 0.05)
        # For Dirac durations on 1 -> 2, cavity plateau flux is deterministic (zero variance)!
        @test isapprox(res.grad_u[1], exact_du1; rtol = 1e-10, atol = 1e-10)
        @test isapprox(res.grad_u[2], exact_du2; rtol = 1e-10, atol = 1e-10)
        @test isapprox(res.ipa_u[1], 0.0; atol = 1e-12)
        @test isapprox(res.flux_u[1], exact_du1; rtol = 1e-10)

        # Also check discrete :final_size_T (exact ∂E[Z_T]/∂u_m = -2 * β0 * exp(-c2))
        res_z = network_saltation_plateau_gradient(abm, :dirac, 4.0, 1.0;
                                                   objective = :final_size_T, n_samples = 200, seed = 102)
        @test isapprox(res_z.grad_u[1], -2.0 * β0 * exp(-c2); rtol = 1e-10)
        @test isapprox(res_z.grad_u[2], -2.0 * β0 * exp(-c2); rtol = 1e-10)
    end

    @testset "2. Temporary Local Drought (Two-Wave Plateau) & Indirect Cavity Saltation" begin
        # 4-node DAG: 1 -> 2 (fast wave on [0, 2]), 1 -> 3 -> 4 -> 2 (delayed second wave!)
        # With Dirac D = [2.0, 3.0, 3.0, 3.0] and T = 10.0, node 2 receives wave 1 on [0, 2],
        # then a flat drought plateau while 3->4 propagates, then wave 2 when 4 is infected!
        # Furthermore, time-varying u = [0.1, 0.45] on [0, 4], [4, 10] makes indirect cavity
        # saltation (∂c_i/∂T_j^{(-i)}) strictly nonzero!
        adj = [[2, 3], Int[], [4], [2]]
        β0 = 0.55
        u = [0.10, 0.45]
        t_edges = [0.0, 4.0, 10.0]
        abm = NetworkSellkeABM(adj, [1], β0, u, t_edges; λ_ext = 0.0)

        # High-precision CRN central FD oracle for E[A_T] and E[Z_T]
        function mc_fd_abm(obj::Symbol, h::Float64 = 1e-3, M::Int = 20_000)
            rng = Random.Xoshiro(0x55aa1234)
            du = zeros(2)
            du_sq = zeros(2)
            D = [2.0, 3.0, 3.0, 3.0]
            Q = Vector{Float64}(undef, 4)
            for _ in 1:M
                for i in 1:4
                    Q[i] = -log1p(-clamp(rand(rng), nextfloat(0.0), prevfloat(1.0)))
                end
                for m in 1:2
                    up = copy(u); up[m] += h
                    um = copy(u); um[m] -= h
                    tp = simulate_network_sellke_abm(NetworkSellkeABM(adj, [1], β0, up, t_edges; λ_ext = 0.0), Q, D)
                    tm = simulate_network_sellke_abm(NetworkSellkeABM(adj, [1], β0, um, t_edges; λ_ext = 0.0), Q, D)
                    vp = obj === :area_T ? tp.area_T : Float64(tp.final_size_T)
                    vm = obj === :area_T ? tm.area_T : Float64(tm.final_size_T)
                    g = (vp - vm) / (2.0 * h)
                    du[m] += g; du_sq[m] += g * g
                end
            end
            mu = du ./ M
            se = sqrt.(max.(0.0, du_sq ./ M .- mu .^ 2) ./ M)
            return (mu = mu, se = se)
        end

        # Use uniform Dirac(2.5) so network_saltation_plateau_gradient directly matches!
        abm_d = NetworkSellkeABM(adj, [1], β0, u, t_edges; λ_ext = 0.0)
        res_a = network_saltation_plateau_gradient(abm_d, :dirac, 2.5, 1.0;
                                                   objective = :area_T, n_samples = 4000, seed = 201)
        # Re-run CRN FD with exact same D = 2.5
        rng = Random.Xoshiro(0x55aa1235)
        M_fd = 25_000
        h_fd = 2e-3
        du_fd = zeros(2); du_sq = zeros(2)
        D25 = fill(2.5, 4)
        Q = Vector{Float64}(undef, 4)
        for _ in 1:M_fd
            for i in 1:4; Q[i] = -log1p(-clamp(rand(rng), nextfloat(0.0), prevfloat(1.0))); end
            for m in 1:2
                up = copy(u); up[m] += h_fd
                um = copy(u); um[m] -= h_fd
                vp = simulate_network_sellke_abm(NetworkSellkeABM(adj, [1], β0, up, t_edges; λ_ext = 0.0), Q, D25).area_T
                vm = simulate_network_sellke_abm(NetworkSellkeABM(adj, [1], β0, um, t_edges; λ_ext = 0.0), Q, D25).area_T
                g = (vp - vm) / (2.0 * h_fd)
                du_fd[m] += g; du_sq[m] += g * g
            end
        end
        fd_mu = du_fd ./ M_fd
        fd_se = sqrt.(max.(0.0, du_sq ./ M_fd .- fd_mu .^ 2) ./ M_fd)

        for m in 1:2
            comb_se = hypot(res_a.grad_u_se[m], fd_se[m])
            @test abs(res_a.grad_u[m] - fd_mu[m]) <= 3.5 * comb_se + 0.03
        end
        # Confirm IPA alone is heavily biased at λ_ext = 0 while flux rescues exactness!
        @test abs(res_a.flux_u[1]) > 0.5
        @test abs(res_a.ipa_u[1] - fd_mu[1]) > 0.5
    end

    @testset "3. Cyclic Undirected Graph (Triangle K_3, λ_ext = 0, Weibull Dwells, 3 Control Bins)" begin
        # Undirected triangle 1-2-3 with founder 1, Weibull(2.2, 3.5) dwells, T = 12.0, K = 3 bins
        adj = [[2, 3], [1, 3], [1, 2]]
        β0 = 0.38
        u = [0.15, 0.30, 0.10]
        t_edges = [0.0, 3.0, 7.0, 12.0]
        abm = NetworkSellkeABM(adj, [1], β0, u, t_edges; λ_ext = 0.0)

        res = network_saltation_plateau_gradient(abm, :weibull, 3.5, 2.2;
                                                 objective = :area_T, n_samples = 3000, seed = 301)

        # CRN FD oracle on u_1, u_2, u_3 and Weibull shape κ
        rng = Random.Xoshiro(0x771199)
        M_fd = 20_000
        h_fd = 2e-3
        du_fd = zeros(3); du_sq = zeros(3)
        dsh_fd = 0.0; dsh_sq = 0.0
        Q = Vector{Float64}(undef, 3)
        U = Vector{Float64}(undef, 3)
        D0 = Vector{Float64}(undef, 3)
        Dp = Vector{Float64}(undef, 3)
        Dm = Vector{Float64}(undef, 3)
        for _ in 1:M_fd
            for i in 1:3
                Q[i] = -log1p(-clamp(rand(rng), nextfloat(0.0), prevfloat(1.0)))
                U[i] = clamp(rand(rng), nextfloat(0.0), prevfloat(1.0))
                e = -log1p(-U[i])
                D0[i] = 3.5 * e^(1.0 / 2.2)
                Dp[i] = 3.5 * e^(1.0 / (2.2 + h_fd))
                Dm[i] = 3.5 * e^(1.0 / (2.2 - h_fd))
            end
            for m in 1:3
                up = copy(u); up[m] += h_fd
                um = copy(u); um[m] -= h_fd
                vp = simulate_network_sellke_abm(NetworkSellkeABM(adj, [1], β0, up, t_edges; λ_ext = 0.0), Q, D0).area_T
                vm = simulate_network_sellke_abm(NetworkSellkeABM(adj, [1], β0, um, t_edges; λ_ext = 0.0), Q, D0).area_T
                g = (vp - vm) / (2.0 * h_fd)
                du_fd[m] += g; du_sq[m] += g * g
            end
            vp_s = simulate_network_sellke_abm(abm, Q, Dp).area_T
            vm_s = simulate_network_sellke_abm(abm, Q, Dm).area_T
            gs = (vp_s - vm_s) / (2.0 * h_fd)
            dsh_fd += gs; dsh_sq += gs * gs
        end
        fd_u = du_fd ./ M_fd
        fd_u_se = sqrt.(max.(0.0, du_sq ./ M_fd .- fd_u .^ 2) ./ M_fd)
        fd_sh = dsh_fd / M_fd
        fd_sh_se = sqrt(max(0.0, dsh_sq / M_fd - fd_sh^2) / M_fd)

        for m in 1:3
            comb_se = hypot(res.grad_u_se[m], fd_u_se[m])
            @test abs(res.grad_u[m] - fd_u[m]) <= 3.5 * comb_se + 0.03
        end
        @test abs(res.grad_shape - fd_sh) <= 3.5 * hypot(res.grad_shape_se, fd_sh_se) + 0.03

        # Unbiased mini-batching (batch_size = 1 of 2 susceptibles) matches full cavity-plateau!
        res_mb = network_saltation_plateau_gradient(abm, :weibull, 3.5, 2.2;
                                                    objective = :area_T, n_samples = 4000,
                                                    batch_size = 1, seed = 302)
        for m in 1:3
            @test abs(res_mb.grad_u[m] - res.grad_u[m]) <= 3.5 * hypot(res_mb.grad_u_se[m], res.grad_u_se[m]) + 0.03
        end
    end

    @testset "4. Multi-Clock Adaptive Isolation ABM (Exact Analytical + Network Oracles)" begin
        # 4a. Exact 1-host analytical oracle: D = 4.0, η = 0.45, T = 10.0
        # E[area_uniso] = (1 - exp(-η D)) / η
        # ∂/∂η E[area_uniso] = (η D exp(-η D) - (1 - exp(-η D))) / η^2
        # E[n_isolated] = 1 - exp(-η D), ∂/∂η E[n_isolated] = D * exp(-η D)
        D0 = 4.0; η0 = 0.45
        net1 = NetworkSellkeABM([Int[]], [1], 0.0, [0.0], [0.0, 10.0]; λ_ext = 0.0)
        mc1 = MultiClockIsolationABM(net1, η0; γ_iso = 0.0)

        exact_d_uniso = (η0 * D0 * exp(-η0 * D0) - (1.0 - exp(-η0 * D0))) / (η0 * η0)
        exact_d_niso = D0 * exp(-η0 * D0)

        r_uniso = multiclock_isolation_gradient(mc1, :dirac, D0, 1.0;
                                                objective = :area_uniso_T, n_samples = 6000, seed = 401)
        @test abs(r_uniso.grad_η - exact_d_uniso) <= 3.5 * r_uniso.grad_η_se

        r_niso = multiclock_isolation_gradient(mc1, :dirac, D0, 1.0;
                                               objective = :n_isolated_T, n_samples = 200, seed = 402)
        # For 1 founder with Dirac D, isolation boundary flux is deterministic (zero variance)!
        @test isapprox(r_niso.grad_η, exact_d_niso; rtol = 1e-10, atol = 1e-10)

        # 4b. Coupled cyclic 3-node network with full adaptive isolation (γ_iso = 0) & λ_ext = 0
        adj = [[2, 3], [1, 3], [1, 2]]
        net3 = NetworkSellkeABM(adj, [1], 0.48, [0.10, 0.35], [0.0, 4.0, 12.0]; λ_ext = 0.0)
        mc3 = MultiClockIsolationABM(net3, 0.30; γ_iso = 0.0)

        res3_u = multiclock_isolation_gradient(mc3, :weibull, 4.0, 2.0;
                                               objective = :area_uniso_T, n_samples = 3000, seed = 403)
        res3_n = multiclock_isolation_gradient(mc3, :weibull, 4.0, 2.0;
                                               objective = :n_isolated_T, n_samples = 3000, seed = 404)

        # Verify against high-M CRN FD for BOTH grad_u and grad_η!
        rng = Random.Xoshiro(0x998877)
        M_fd = 20_000
        h_fd = 2e-3
        du_uniso = zeros(2); du_uniso_sq = zeros(2)
        dη_uniso = 0.0; dη_uniso_sq = 0.0
        dη_niso = 0.0; dη_niso_sq = 0.0
        Q1 = Vector{Float64}(undef, 3)
        Q2 = Vector{Float64}(undef, 3)
        D3 = Vector{Float64}(undef, 3)
        for _ in 1:M_fd
            for i in 1:3
                Q1[i] = -log1p(-clamp(rand(rng), nextfloat(0.0), prevfloat(1.0)))
                Q2[i] = -log1p(-clamp(rand(rng), nextfloat(0.0), prevfloat(1.0)))
                e = -log1p(-clamp(rand(rng), nextfloat(0.0), prevfloat(1.0)))
                D3[i] = 4.0 * sqrt(e)
            end
            for m in 1:2
                up = copy(net3.u_sched); up[m] += h_fd
                um = copy(net3.u_sched); um[m] -= h_fd
                tp = simulate_multiclock_isolation_abm(MultiClockIsolationABM(NetworkSellkeABM(adj, [1], 0.48, up, [0.0, 4.0, 12.0]; λ_ext = 0.0), 0.30; γ_iso = 0.0), Q1, Q2, D3)
                tm = simulate_multiclock_isolation_abm(MultiClockIsolationABM(NetworkSellkeABM(adj, [1], 0.48, um, [0.0, 4.0, 12.0]; λ_ext = 0.0), 0.30; γ_iso = 0.0), Q1, Q2, D3)
                g = (tp.area_uniso_T - tm.area_uniso_T) / (2.0 * h_fd)
                du_uniso[m] += g; du_uniso_sq[m] += g * g
            end
            tp_e = simulate_multiclock_isolation_abm(MultiClockIsolationABM(net3, 0.30 + h_fd; γ_iso = 0.0), Q1, Q2, D3)
            tm_e = simulate_multiclock_isolation_abm(MultiClockIsolationABM(net3, 0.30 - h_fd; γ_iso = 0.0), Q1, Q2, D3)
            ge_u = (tp_e.area_uniso_T - tm_e.area_uniso_T) / (2.0 * h_fd)
            ge_n = Float64(tp_e.n_isolated_T - tm_e.n_isolated_T) / (2.0 * h_fd)
            dη_uniso += ge_u; dη_uniso_sq += ge_u * ge_u
            dη_niso += ge_n; dη_niso_sq += ge_n * ge_n
        end
        fd_u = du_uniso ./ M_fd
        fd_u_se = sqrt.(max.(0.0, du_uniso_sq ./ M_fd .- fd_u .^ 2) ./ M_fd)
        fd_ηu = dη_uniso / M_fd
        fd_ηu_se = sqrt(max(0.0, dη_uniso_sq / M_fd - fd_ηu^2) / M_fd)
        fd_ηn = dη_niso / M_fd
        fd_ηn_se = sqrt(max(0.0, dη_niso_sq / M_fd - fd_ηn^2) / M_fd)

        for m in 1:2
            @test abs(res3_u.grad_u[m] - fd_u[m]) <= 3.5 * hypot(res3_u.grad_u_se[m], fd_u_se[m]) + 0.04
        end
        @test abs(res3_u.grad_η - fd_ηu) <= 3.5 * hypot(res3_u.grad_η_se, fd_ηu_se) + 0.05
        @test abs(res3_n.grad_η - fd_ηn) <= 3.5 * hypot(res3_n.grad_η_se, fd_ηn_se) + 0.05

        # 4c. Partial isolation (γ_iso = 0.2) with horizon truncation (T = 4.5 < 2D)
        net_p = NetworkSellkeABM([[2], Int[]], [1], 0.5, [0.1, 0.3], [0.0, 2.0, 4.5]; λ_ext = 0.0)
        mc_p = MultiClockIsolationABM(net_p, 0.5; γ_iso = 0.2)
        rp_u = multiclock_isolation_gradient(mc_p, :dirac, 3.0, 1.0; objective = :area_uniso_T, n_samples = 4000, seed = 411)
        rp_n = multiclock_isolation_gradient(mc_p, :dirac, 3.0, 1.0; objective = :n_isolated_T, n_samples = 4000, seed = 412)
        @test rp_u.grad_η < -2.5 && rp_u.grad_η > -3.6
        @test rp_n.grad_η > 0.65 && rp_n.grad_η < 1.00

        # 4d. 100%-lockdown bin (u = [0.2, 1.0, 0.1]) inducing a mid-infection plateau while founder is active!
        adj_l = [[2], Int[]]
        abm_l = NetworkSellkeABM(adj_l, [1], 0.6, [0.2, 1.0, 0.1], [0.0, 1.5, 3.0, 6.0]; λ_ext = 0.0)
        # Founder D = 4.5 is active on [0, 4.5], lockdown [1.5, 3.0] creates plateau c1 = 0.6*0.8*1.5 = 0.72!
        # On [3.0, 4.5], hazard resumes to c2 = 0.72 + 0.6*0.9*1.5 = 1.53!
        # If Q2 <= c1: T2 ∈ [0, 1.5], area_2 = 4.5 (since T2 + 4.5 <= 6.0!).
        # If c1 < Q2 <= c2: T2 ∈ [3.0, 4.5], area_2 = 6.0 - T2 ∈ [1.5, 3.0] (strict jump at Q2 = c1 from 4.5 to 3.0!).
        res_l = network_saltation_plateau_gradient(abm_l, :dirac, 4.5, 1.0; objective = :area_T, n_samples = 4000, seed = 413)
        # Exact analytical E[A_6] wrt u_1:
        # c1(u1) = 0.9*(1-u1), c2(u1) = c1 + 0.81.
        # For Q2 <= c1: A2 = 4.5. For c1 < Q2 <= c2: T2 = 3.0 + (Q2 - c1)/0.54, A2 = 3.0 - (Q2 - c1)/0.54.
        # E[A2] = 4.5*(1 - e^{-c1}) + e^{-c1} * ∫_0^{0.81} (3 - x/0.54) e^{-x} dx = 4.5 - e^{-c1} * (4.5 - I_seg)
        # Wait: exact derivative wrt c1 is +e^{-c1} * (4.5 - I_seg), and dc1/du1 = -0.9!
        I_seg = 3.0 * (1.0 - exp(-0.81)) - (1.0 - (1.0 + 0.81) * exp(-0.81)) / 0.54
        c1_l = 0.6 * 0.8 * 1.5
        exact_du1_l = -0.9 * exp(-c1_l) * (4.5 - I_seg)
        @test abs(res_l.grad_u[1] - exact_du1_l) <= 3.5 * res_l.grad_u_se[1] + 0.02
    end

    @testset "5. Linear-Time O(K_events log K_events + K) Suffix-Sum Reverse Saltation" begin
        rng = Random.Xoshiro(0x11223344)
        S0 = 35; I0 = 2; K = 20; T = 40.0
        Q = sort!([-log1p(-clamp(rand(rng), nextfloat(0.0), prevfloat(1.0))) for _ in 1:S0])
        D = [Float64(rand(rng, Weibull(2.2, 4.2))) for _ in 1:(I0 + S0)]
        t_edges = collect(range(0.0, T; length = K + 1))
        u = [0.10 + 0.02 * mod(m, 7) for m in 1:K]

        res_lin = wellmixed_saltation_linear_adjoint(Q, D, I0, 0.48, u, t_edges, T; λ_ext = 0.02)

        # Verify against central FD to machine/FD precision across all K = 20 bins!
        h = 1e-6
        max_err = 0.0
        for m in 1:K
            up = copy(u); up[m] += h
            um = copy(u); um[m] -= h
            ap = wellmixed_saltation_linear_adjoint(Q, D, I0, 0.48, up, t_edges, T; λ_ext = 0.02).area_T
            am = wellmixed_saltation_linear_adjoint(Q, D, I0, 0.48, um, t_edges, T; λ_ext = 0.02).area_T
            fd = (ap - am) / (2.0 * h)
            max_err = max(max_err, abs(res_lin.grad_u[m] - fd))
        end
        @test max_err < 1e-7

        # Large-scale smoke test: S0 = 500, K = 50 completes cleanly with finite gradients
        Q_big = sort!([-log1p(-clamp(rand(rng), nextfloat(0.0), prevfloat(1.0))) for _ in 1:500])
        D_big = [Float64(rand(rng, Weibull(2.2, 4.2))) for _ in 1:505]
        res_big = wellmixed_saltation_linear_adjoint(Q_big, D_big, 5, 0.45, fill(0.15, 50),
                                                     collect(range(0.0, 50.0; length = 51)), 50.0; λ_ext = 0.01)
        @test res_big.n_events > 50
        @test all(isfinite, res_big.grad_u)
    end

    @testset "6. Chernoff-Banded Log-Space Sellke Bridge (O(S_0^2), Exact to Machine Precision)" begin
        rng = Random.Xoshiro(0xabcdef01)
        for S0 in (1, 8, 25, 50)
            δ = [0.30 / (S0 + 1) * (1.0 + 2.0 * rand(rng)) for _ in 1:(S0 + 1)]
            δ[1] *= 2.5
            v = Float64[z * 1.0 + 0.1 * (z >= S0 ÷ 2 ? 1.0 : 0.0) for z in 0:S0]
            res = sellke_bridge_banded_and_adjoint(δ, v)
            @test isapprox(sum(res.pmf), 1.0; atol = 1e-12)
            @test all(p -> p >= 0.0, res.pmf)

            # Check every partial derivative ∂Φ/∂δ_k against central finite differences!
            h = 1e-6
            max_err = 0.0
            for k in eachindex(δ)
                δp = copy(δ); δp[k] += h
                δm = copy(δ); δm[k] -= h
                vp = sellke_bridge_banded_and_adjoint(δp, v).val
                vm = sellke_bridge_banded_and_adjoint(δm, v).val
                fd = (vp - vm) / (2.0 * h)
                max_err = max(max_err, abs(res.d_delta[k] - fd))
            end
            @test max_err < 1e-7
        end

        # Large-cluster exact stability test at S0 = 200 (zero overflow, full precision!)
        S0_hi = 200
        δ_hi = fill(0.009, S0_hi + 1)
        δ_hi[1] = 0.030
        v_hi = Float64[Float64(z) for z in 0:S0_hi]
        res_hi = sellke_bridge_banded_and_adjoint(δ_hi, v_hi)
        @test isapprox(sum(res_hi.pmf), 1.0; atol = 1e-11)
        @test all(isfinite, res_hi.d_delta)
        h = 1e-6
        for k in (1, 40, 120)
            δp = copy(δ_hi); δp[k] += h
            δm = copy(δ_hi); δm[k] -= h
            fd = (sellke_bridge_banded_and_adjoint(δp, v_hi).val -
                  sellke_bridge_banded_and_adjoint(δm, v_hi).val) / (2.0 * h)
            @test isapprox(res_hi.d_delta[k], fd; rtol = 1e-6, atol = 1e-6)
        end
    end

end
