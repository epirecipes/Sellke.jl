using Test
using Sellke
using Catalyst
using Distributions
using Graphs
using JumpProcesses
using RecipesBase
using SciMLBase
using Statistics

# Lightweight Dual number for forward-mode AD testing (no ForwardDiff dep needed in test env)
struct _DualV4{T <: AbstractFloat} <: Real
    val::T
    der::T
end
_DualV4(x::Real, d::Real) = _DualV4(float(x), float(d))
_DualV4(x::Real) = _DualV4(float(x), zero(float(x)))
_DualV4{T}(x::_DualV4{T}) where {T <: AbstractFloat} = x
_DualV4{T}(x::Real) where {T <: AbstractFloat} = _DualV4{T}(T(x), zero(T))
Base.float(d::_DualV4) = d
Base.convert(::Type{_DualV4{T}}, x::Real) where {T} = _DualV4{T}(T(x), zero(T))
Base.convert(::Type{_DualV4{T}}, d::_DualV4{T}) where {T} = d
Base.promote_rule(::Type{_DualV4{T}}, ::Type{S}) where {T, S <: Real} = _DualV4{promote_type(T, float(S))}
Base.zero(::Type{_DualV4{T}}) where {T} = _DualV4{T}(zero(T), zero(T))
Base.one(::Type{_DualV4{T}}) where {T} = _DualV4{T}(one(T), zero(T))
Base.isfinite(d::_DualV4) = isfinite(d.val) && isfinite(d.der)
Base.isnan(d::_DualV4) = isnan(d.val) || isnan(d.der)
Base.isinf(d::_DualV4) = isinf(d.val)
Base.abs(d::_DualV4) = d.val >= 0 ? d : _DualV4(-d.val, -d.der)
Base.:+(a::_DualV4, b::_DualV4) = _DualV4(a.val + b.val, a.der + b.der)
Base.:-(a::_DualV4, b::_DualV4) = _DualV4(a.val - b.val, a.der - b.der)
Base.:-(a::_DualV4) = _DualV4(-a.val, -a.der)
Base.:*(a::_DualV4, b::_DualV4) = _DualV4(a.val * b.val, a.der * b.val + a.val * b.der)
Base.:/(a::_DualV4, b::_DualV4) = _DualV4(a.val / b.val, (a.der * b.val - a.val * b.der) / (b.val * b.val))
Base.inv(a::_DualV4) = _DualV4(inv(a.val), -a.der / (a.val * a.val))
Base.log(a::_DualV4) = _DualV4(log(a.val), a.der / a.val)
Base.log1p(a::_DualV4) = _DualV4(log1p(a.val), a.der / (1 + a.val))
Base.exp(a::_DualV4) = (e = exp(a.val); _DualV4(e, e * a.der))
Base.:<(a::_DualV4, b::_DualV4) = a.val < b.val
Base.:<=(a::_DualV4, b::_DualV4) = a.val <= b.val
Base.:(==)(a::_DualV4, b::_DualV4) = a.val == b.val
Sellke._primal_f64(d::_DualV4) = Float64(d.val)
Sellke._dual_abs_le(d::_DualV4, tol::Float64) = abs(d.val) <= tol && abs(d.der) <= tol
Sellke.SpecialFunctions.loggamma(a::_DualV4) =
    _DualV4(Sellke.SpecialFunctions.loggamma(a.val),
            Sellke.SpecialFunctions.digamma(a.val) * a.der)

@testset "Code Review v4 Hardening & Regression Suite" begin

    # ------------------------------------------------------------------
    # C1. Multithreaded Cache Lock Ordering (No AB-BA Deadlock / Data Race)
    # ------------------------------------------------------------------
    @testset "C1: Multithreaded cache lock ordering & MultiLayer thread safety" begin
        rn_obs = @sellke_network begin
            @species S(t) I(t) R(t)
            @parameters β γ
            @observables begin
                Active ~ I
                Total ~ S + I + R
            end
            β / 100.0, S + I --> 2I
            γ, I --> R
        end
        ivs = [ScheduledIntervention(5.0, [:β => 0.2]), ScheduledIntervention(10.0, [:β => 0.4])]
        prob = SellkeProblem(rn_obs, [:S => 95, :I => 5, :R => 0], (0.0, 20.0), [:β => 0.6, :γ => 0.2];
                             interventions = ivs)

        ens = EnsembleProblem(prob)
        sol_ser = solve(ens, SellkeHybrid(), EnsembleSerial(); trajectories = 16)
        sol_thr = solve(ens, SellkeHybrid(), EnsembleThreads(); trajectories = 16)
        for i in 1:16
            @test sol_ser[i].u[end] == sol_thr[i].u[end]
            @test sol_ser[i][:Active][end] == sol_thr[i][:Active][end]
        end

        # MultiLayer shared across threads (M9 thread-safe lazy cache + deterministic neighbor order)
        rn_ml = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        ml = MultiLayer(60, [
            (groups = [collect((3*(h-1)+1):(3*h)) for h in 1:20], β = 0.4, freq_dep = true),
            (groups = [collect((10*(w-1)+1):(10*w)) for w in 1:6], β = 0.2, freq_dep = true),
        ]; β_global = 0.1)
        prob_ml = SellkeProblem(rn_ml, [:S => 55, :I => 5, :R => 0], (0.0, 20.0), [:β => 1.0, :γ => 0.2])
        ens_ml = EnsembleProblem(prob_ml)
        res_ml_ser = solve(ens_ml, SellkeNetwork(ml), EnsembleSerial(); trajectories = 12)
        res_ml_thr = solve(ens_ml, SellkeNetwork(ml), EnsembleThreads(); trajectories = 12)
        for i in 1:12
            @test res_ml_ser[i].u[end] == res_ml_thr[i].u[end]
        end
    end

    # ------------------------------------------------------------------
    # C2. Zero-Pruned Pass-1 Driven Species Promoted to level1.autonomous
    # ------------------------------------------------------------------
    @testset "C2: Zero-pruned Pass-1 driven species progresses normally in all solvers" begin
        rn_zp = @reaction_network begin
            β1, S1 + I --> 2I
            β2, S2 + I --> 2I
            σ,  I --> S2
            v2, S2 --> R
        end
        prob_zp = SellkeProblem(rn_zp, [:S1 => 40, :S2 => 0, :I => 5, :R => 0], (0.0, 200.0),
                                [:β1 => 0.01, :β2 => 0.0, :σ => 0.5, :v2 => 0.3])
        @test prob_zp.report.level === :final_size

        for (name, alg) in [
            ("SellkeIndividual", SellkeIndividual()),
            ("SellkeHybrid", SellkeHybrid()),
            ("SellkeDiscrete", SellkeDiscrete(dt = 0.5)),
            ("SellkeOrderStat", SellkeOrderStat()),
        ]
            sol = solve(prob_zp, alg; seed = 7)
            @test sol[:R][end] >= 5
            @test sol[:S2][end] == 0
            @test sol[:I][end] == 0
            @test haskey(sol.severity, :S2)
            @test sol.severity[:S2] > 0.0
        end
    end

    # ------------------------------------------------------------------
    # C3. Discrete Markov Carry De-Quantization (No Zero-Probability Step Gaps)
    # ------------------------------------------------------------------
    @testset "C3: SellkeDiscrete carry_autonomous exact next-step geometric probability" begin
        rn_rec = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end

        # Witness 1: hazard_mode = :probability, p: 0.75 -> 0.5 at t = 1.0 (dt = 1.0)
        iv_p = [ScheduledIntervention(1.0, [:γ => 0.5]; carry_autonomous = true)]
        prob_p = SellkeProblem(rn_rec, [:S => 0, :I => 2000, :R => 0], (0.0, 3.0),
                               [:β => 0.0, :γ => 0.75]; interventions = iv_p)
        sol_p = solve(prob_p, SellkeDiscrete(dt = 1.0, hazard_mode = :probability); seed = 42)
        alive_at_1 = sol_p[:I][2]   # t = 1.0
        alive_at_2 = sol_p[:I][3]   # t = 2.0
        @test alive_at_1 > 300
        emp_p_step = (alive_at_1 - alive_at_2) / alive_at_1
        @test abs(emp_p_step - 0.5) < 0.06  # previously 0.0!

        # Witness 2: hazard_mode = :exp_survival, γ: 0.5 -> 0.25 at t = 1.0 (dt = 1.0)
        iv_r = [ScheduledIntervention(1.0, [:γ => 0.25]; carry_autonomous = true)]
        prob_r = SellkeProblem(rn_rec, [:S => 0, :I => 2000, :R => 0], (0.0, 3.0),
                               [:β => 0.0, :γ => 0.5]; interventions = iv_r)
        sol_r = solve(prob_r, SellkeDiscrete(dt = 1.0, hazard_mode = :exp_survival); seed = 43)
        alive_r1 = sol_r[:I][2]
        alive_r2 = sol_r[:I][3]
        @test alive_r1 > 800
        emp_r_step = (alive_r1 - alive_r2) / alive_r1
        expected_r_step = 1.0 - exp(-0.25)
        @test abs(emp_r_step - expected_r_step) < 0.04  # previously 0.0!
    end

    # ------------------------------------------------------------------
    # C4. _gamma_logq_ad Large-Shape Accuracy & AD Derivatives
    # ------------------------------------------------------------------
    @testset "C4: _gamma_logq_ad large shape (a=350, 625, 1e6) primal & AD accuracy" begin
        for (a_val, z_val) in [(350.0, 351.0), (625.0, 626.0), (1e4, 1e4), (1e6, 1e6), (1e6, 1e6 + 500.0)]
            ref = Distributions.logccdf(Gamma(a_val, 1.0), z_val)
            # Differentiate w.r.t. z
            res_z = Sellke._gamma_logq_ad(a_val, _DualV4(z_val, 1.0))
            @test isapprox(res_z.val, ref; rtol = 1e-11, atol = 1e-12)
            eps_z = 1e-4 * max(1.0, sqrt(a_val))
            fd_z = (Distributions.logccdf(Gamma(a_val, 1.0), z_val + eps_z) -
                    Distributions.logccdf(Gamma(a_val, 1.0), z_val - eps_z)) / (2 * eps_z)
            @test isapprox(res_z.der, fd_z; rtol = 1e-6, atol = 1e-8)

            # Differentiate w.r.t. a
            res_a = Sellke._gamma_logq_ad(_DualV4(a_val, 1.0), z_val)
            @test isapprox(res_a.val, ref; rtol = 1e-11, atol = 1e-12)
            eps_a = 1e-4 * max(1.0, sqrt(a_val))
            fd_a = (Distributions.logccdf(Gamma(a_val + eps_a, 1.0), z_val) -
                    Distributions.logccdf(Gamma(a_val - eps_a, 1.0), z_val)) / (2 * eps_a)
            @test isapprox(res_a.der, fd_a; rtol = 1e-6, atol = 1e-8)
        end
        # Extreme right tail where Float64 gamma_inc underflows (a = 600, z = 2500)
        res_tail = Sellke._gamma_logq_ad(_DualV4(600.0, 1.0), 2500.0)
        @test isfinite(res_tail.val) && res_tail.val < -800.0
        @test isfinite(res_tail.der) && res_tail.der > 0.0
    end

    # ------------------------------------------------------------------
    # H1. Philox4x64 Counter Independence on Reactivation & transfer_pop
    # ------------------------------------------------------------------
    @testset "H1: Reactivation & autonomous transfer_pop draw independent RNG streams" begin
        rn_tog = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        ivs_tog = [
            ScheduledIntervention(1.0, [:γ => 0.0]; carry_autonomous = true),
            ScheduledIntervention(2.0, [:γ => 1.0]; carry_autonomous = true),
        ]
        prob_tog = SellkeProblem(rn_tog, [:S => 0, :I => 1000, :R => 0], (0.0, 3.0),
                                 [:β => 0.0, :γ => 1.0]; interventions = ivs_tog)
        for alg in (SellkeHybrid(), SellkeDiscrete(dt = 0.05))
            sol = solve(prob_tog, alg; seed = 99, saveat = [0.0, 1.0, 2.0, 3.0])
            alive_2 = sol[:I][3]
            alive_3 = sol[:I][4]
            @test alive_2 > 250
            frac_exit = (alive_2 - alive_3) / alive_2
            @test abs(frac_exit - (1.0 - exp(-1.0))) < 0.08  # previously 0.0!
        end

        # Autonomous transfer_pop E -> I with identical dwell distribution must not duplicate draws
        rn_tr = @reaction_network begin
            γ, E --> R
            γ, I --> R
        end
        iv_tr = [ScheduledIntervention(0.0, Pair{Symbol, Float64}[];
                                       state_pulses = [StatePulse(:transfer, :E, :I, 20, true)])]
        prob_tr = SellkeProblem(rn_tr, [:E => 20, :I => 0, :R => 0], (0.0, 10.0), [:γ => 1.0];
                                interventions = iv_tr)
        sol_tr = solve(prob_tr, SellkeHybrid(); seed = 5, save_events = true)
        @test sol_tr[:R][end] == 20
    end

    # ------------------------------------------------------------------
    # H2. :markov Short-Circuit Preserves Initial Ages for @infectivity
    # ------------------------------------------------------------------
    @testset "H2: Markov exit preserves InitialHistory ages for @infectivity kernels" begin
        rn_inf = @sellke_network begin
            @species S(t) I(t) R(t)
            @parameters β γ
            @infectivity I(τ) = τ >= 2.0 ? 10.0 : 0.0
            β / 100.0, S + I --> 2I
            γ, I --> R
        end
        prob_inf = SellkeProblem(rn_inf, [:S => 90, :I => 10, :R => 0], (0.0, 1.5),
                                 [:β => 0.5, :γ => 0.1];
                                 initial_condition = InitialHistory(:I => fill(3.0, 10)))
        for alg in (SellkeHybrid(), SellkeDiscrete(dt = 0.1))
            sol = solve(prob_inf, alg; seed = 11)
            # With age=3.0 >= 2.0, infectivity=10.0 -> strong transmission on [0, 1.5]!
            @test sol[:S][end] < 80
        end
    end

    # ------------------------------------------------------------------
    # H3. SellkeDiscrete(hazard_mode = :probability) Fixes
    # ------------------------------------------------------------------
    @testset "H3: SellkeDiscrete(:probability) non-fresh IC, het infectivity, MultiLayer parity" begin
        # 1. Non-fresh IC with p_rec = 1.0 recovers deterministically in 1 step
        rn_rf = @reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end
        prob_rf = SellkeProblem(rn_rf, [:S => 0, :I => 20, :R => 0], (0.0, 2.0), [:β => 0.0, :γ => 1.0];
                                initial_condition = InitialHistory(:I => zeros(20)))
        sol_rf = solve(prob_rf, SellkeDiscrete(dt = 1.0, hazard_mode = :probability); seed = 3)
        @test sol_rf[:I][2] == 0 && sol_rf[:R][2] == 20

        # 2. Households vs MultiLayer parity with fractional rel_κ = 0.5 and β_global/N = 0.5
        rn_2i = @reaction_network begin
            β1, S + I1 --> I1 + I1
            β2, S + I2 --> I2 + I2
            γ,  I1 --> R
            γ,  I2 --> R
        end
        N_p = 400
        hh_p = Households(fill(1, N_p); β_global = 0.5 * N_p, β_local = 0.0)
        ml_p = MultiLayer(N_p, NamedTuple[]; β_global = 0.5 * N_p)
        prob_2i = SellkeProblem(rn_2i, [:S => N_p - 1, :I1 => 1, :I2 => 0, :R => 0], (0.0, 1.0),
                                [:β1 => 0.5, :β2 => 1.0, :γ => 1.0])
        sol_hh = solve(prob_2i, SellkeDiscrete(dt = 1.0, hazard_mode = :probability, contact = hh_p); seed = 7)
        sol_ml = solve(prob_2i, SellkeDiscrete(dt = 1.0, hazard_mode = :probability, contact = ml_p); seed = 7)
        p_hh = (N_p - 1 - sol_hh[:S][end]) / (N_p - 1)
        p_ml = (N_p - 1 - sol_ml[:S][end]) / (N_p - 1)
        p_exact = 1.0 - sqrt(0.5)  # ≈ 0.2929
        @test abs(p_hh - p_exact) < 0.06
        @test abs(p_ml - p_exact) < 0.06

        # 3. Unbounded [infectivity = Gamma(2, 0.5)] on NetworkContact does not throw DomainError
        rn_hi = @sellke_network begin
            @species S(t) I(t) [infectivity = Gamma(2.0, 0.5)] R(t)
            @parameters β γ
            β, S + I --> 2I
            γ, I --> R
        end
        g_kn = complete_network(25)
        prob_hi = SellkeProblem(rn_hi, [:S => 20, :I => 5, :R => 0], (0.0, 3.0), [:β => 0.4, :γ => 0.5])
        sol_hi = solve(prob_hi, SellkeDiscrete(dt = 1.0, hazard_mode = :probability, contact = g_kn); seed = 13)
        @test sol_hi.retcode == SciMLBase.ReturnCode.Success

        # 4. Overlapping MultiLayer layers with p1=0.6, p2=0.6 (freq_dep=false) combine multiplicatively!
        ml_ov = MultiLayer(2, [
            (groups = [[1, 2]], β = 0.6, freq_dep = false),
            (groups = [[1, 2]], β = 0.6, freq_dep = false),
        ]; β_global = 0.0)
        prob_ov = SellkeProblem(rn_rf, [:S => 1, :I => 1, :R => 0], (0.0, 1.0), [:β => 1.0, :γ => 1.0])
        hits = 0
        for rep in 1:600
            s = solve(prob_ov, SellkeDiscrete(dt = 1.0, hazard_mode = :probability, contact = ml_ov);
                      seed = 1, replicate = rep)
            hits += (s[:S][end] == 0 ? 1 : 0)
        end
        @test abs(hits / 600 - (1.0 - 0.4^2)) < 0.05
    end

    # ------------------------------------------------------------------
    # H4. SellkeRTC Rejects Heterogeneity
    # ------------------------------------------------------------------
    @testset "H4: SellkeRTC rejects [susceptibility] and [infectivity] heterogeneity" begin
        rn_hs = @sellke_network begin
            @species S(t) [susceptibility = Gamma(1.0, 5.0)] I(t) R(t)
            @parameters β γ
            β / 50.0, S + I --> 2I
            γ, I --> R
        end
        prob_hs = SellkeProblem(rn_hs, [:S => 45, :I => 5, :R => 0], (0.0, 10.0), [:β => 0.3, :γ => 0.2])
        @test_throws ArgumentError solve(prob_hs, SellkeRTC())
    end

    # ------------------------------------------------------------------
    # H5. beta_interval Symbolic Linear Scaling Verification
    # ------------------------------------------------------------------
    @testset "H5: beta_interval rejects polynomial-collocation nonlinear scaling" begin
        rn_nl = @reaction_network begin
            b * (1 + ((b - 1) * (b - 2) * (b - 3))^2), S + I --> 2I
            γ, I --> R
        end
        @test_throws ArgumentError beta_interval(
            rn_nl, [:S => 20, :I => 2, :R => 0], [:b => 0.1, :γ => 0.5], 10, SellkeNoise(1, 1);
            param = :b
        )
    end

    # ------------------------------------------------------------------
    # H6. Converters: ODEProblem(@flow + Erlang + :equilibrium) & @branch u0 > 0
    # ------------------------------------------------------------------
    @testset "H6: Converter fixes for @flow+Erlang+:equilibrium and @branch u0 > 0" begin
        rn_fe = @sellke_network begin
            @species S(t) I(t) R(t)
            @parameters β δ ρ
            @flow V(t) = 0.0 => ρ * I - δ * V
            β * V, S --> I
            ~ Gamma(2, 1.0), I --> R
        end
        prob_fe = SellkeProblem(rn_fe, [:S => 99, :I => 1, :R => 0], (0.0, 10.0),
                                [:β => 0.02, :δ => 0.5, :ρ => 1.0];
                                initial_condition = :equilibrium)
        ode_fe = ODEProblem(prob_fe; expand_erlang = true)
        @test sum(ode_fe.u0[1:4]) ≈ 100.0

        rn_br = @sellke_network begin
            @species S(t) I(t) R(t) H(t)
            @parameters β
            β / 100.0, S + I --> 2I
            @branch I begin
                0.2, ~ Weibull(2.0, 3.0), I --> R
                0.8, ~ Weibull(3.0, 5.0), I --> H
            end
        end
        prob_br = SellkeProblem(rn_br, [:S => 90, :I => 10, :R => 0, :H => 0], (0.0, 10.0), [:β => 0.3])
        jp_br = JumpProblem(prob_br; approximate = :erlang)
        @test sum(jp_br.prob.u0) == 100
        @test jp_br.prob.u0[1] == 90
        dp_br = DiscreteProblem(prob_br; dt = 0.5, approximate = :erlang)
        @test sum(dp_br.u0) == 100
        @test dp_br.u0[1] == 90
    end

    # ------------------------------------------------------------------
    # H7 & H8. Likelihood Parity (SellkeIndividual absorbing_occ, grouped_map, saveat)
    # ------------------------------------------------------------------
    @testset "H7 & H8: loglikelihood_sellke_path & loglikelihood_jump_path hardening" begin
        # H7: SellkeIndividual matches SellkeHybrid when simulated at boundary γ = 0.0
        rn_bd = @reaction_network begin
            β / 50.0, S + I --> 2I
            γ, I --> R
        end
        prob_bd = SellkeProblem(rn_bd, [:S => 45, :I => 5, :R => 0], (0.0, 5.0), [:β => 0.2, :γ => 0.0])
        sol_i = solve(prob_bd, SellkeIndividual(); seed = 4, save_events = true)
        sol_h = solve(prob_bd, SellkeHybrid(); seed = 4, save_events = true)
        ll_i = loglikelihood_sellke_path(sol_i, [:β => 0.2, :γ => 0.5])
        ll_h = loglikelihood_sellke_path(sol_h, [:β => 0.2, :γ => 0.5])
        @test isfinite(ll_i) && isapprox(ll_i, ll_h; rtol = 1e-10)

        # H8a: Zero-pruned same-stoich reaction included in grouped_map
        rn_g = @reaction_network begin
            β1 / 50.0, S + I1 --> I1 + I1
            β2 / 50.0, S + I2 --> I1 + I2
            γ, I1 --> R
            γ, I2 --> R
        end
        prob_g = SellkeProblem(rn_g, [:S => 40, :I1 => 5, :I2 => 5, :R => 0], (0.0, 4.0),
                               [:β1 => 0.4, :β2 => 0.0, :γ => 0.1])
        sol_g = solve(prob_g, SellkeIndividual(); seed = 8, save_events = true)
        ll_zero = loglikelihood_sellke_path(sol_g, [:β1 => 0.4, :β2 => 0.0, :γ => 0.1])
        ll_pos = loglikelihood_sellke_path(sol_g, [:β1 => 0.4, :β2 => 0.4, :γ => 0.1])
        # Scoring with β2=0.4 must differ from a naive ungrouped sum (events occur at rate r1+r2, not r1!)
        @test isfinite(ll_zero) && isfinite(ll_pos) && ll_pos != ll_zero

        # H8b: loglikelihood_jump_path with single-point saveat does not return 0.0
        prob_sv = SellkeProblem(rn_bd, [:S => 45, :I => 5, :R => 0], (0.0, 8.0), [:β => 0.5, :γ => 0.2])
        sol_full = solve(prob_sv, SellkeIndividual(); seed = 12, save_events = true)
        sol_one = solve(prob_sv, SellkeIndividual(); seed = 12, save_events = true, saveat = [8.0])
        @test length(sol_one.t) == 1
        @test isapprox(loglikelihood_jump_path(sol_one), loglikelihood_jump_path(sol_full); rtol = 1e-12)
    end

    # ------------------------------------------------------------------
    # H10. Zero-weight @branch, Infinite-Mean L1.7, Shedding Guards
    # ------------------------------------------------------------------
    @testset "H10: Classification guards (zero-weight @branch, Pareto mean, shedding)" begin
        rn_zbr = @sellke_network begin
            @species S(t) I(t) R(t) H(t)
            @parameters β p1 p2
            β / 50.0, S + I --> 2I
            @branch I begin
                p1, ~ Gamma(2, 1.0), I --> R
                p2, ~ Gamma(3, 1.0), I --> H
            end
        end
        rep_zbr = classify(rn_zbr, [:β => 0.3, :p1 => 0.0, :p2 => 0.0])
        @test rep_zbr.level !== :final_size
        @test !any(isnan, Float64[v for v in values(rep_zbr.param_values)])

        # Infinite mean Pareto(1.0, 1.0) must not certify :final_size
        rn_infm = @sellke_network begin
            @species S(t) I(t) R(t)
            @parameters β
            β / 50.0, S + I --> 2I
            ~ Pareto(1.0, 1.0), I --> R
        end
        rep_infm = classify(rn_infm, [:β => 0.3])
        @test rep_infm.level !== :final_size

        # Multi-stage shedding W1 -> W2 rejected from Level-1
        rn_sh2 = @reaction_network begin
            β / 50.0, S + W2 --> I + W2
            γ, I --> R
            ρ1 * I, ∅ --> W1
            ρ2 * W1, ∅ --> W2
            δ, W1 --> ∅
            δ, W2 --> ∅
        end
        rep_sh2 = classify(rn_sh2, [:β => 0.4, :γ => 0.2, :ρ1 => 1.0, :ρ2 => 1.0, :δ => 0.5];
                           allow_shed_species = true)
        @test rep_sh2.level !== :final_size

        # Shed species W with [infectivity] rejected from Level-1
        rn_sh_het = @sellke_network begin
            @species S(t) I(t) R(t) W(t) [infectivity = Gamma(2.0, 0.5)]
            @parameters β γ ρ δ
            β / 50.0, S + W --> I + W
            γ, I --> R
            ρ * I, ∅ --> W
            δ, W --> ∅
        end
        rep_sh_het = classify(rn_sh_het, [:β => 0.4, :γ => 0.2, :ρ => 1.0, :δ => 0.5];
                              allow_shed_species = true)
        @test rep_sh_het.level !== :final_size
    end

    # ------------------------------------------------------------------
    # H11. Pure @flow infection scales by [susceptibility]; epoch report preserves allow_shed_species
    # ------------------------------------------------------------------
    @testset "H11: Pure @flow infection scales by [susceptibility]" begin
        rn_fsus = @sellke_network begin
            @species S(t) [susceptibility = Dirac(10.0)] I(t) R(t)
            @parameters β γ ρ δ
            @flow V(t) = 1.0 => ρ * I - δ * V
            β * V, S --> I
            γ, I --> R
        end
        prob_fsus = SellkeProblem(rn_fsus, [:S => 50, :I => 0, :R => 0], (0.0, 2.0),
                                  [:β => 0.1, :γ => 0.1, :ρ => 0.0, :δ => 0.0])
        plan_fsus = Sellke._get_cached_driven_plan(prob_fsus.report, :role)
        @test plan_fsus.groups[1].is_infection_group == true
        sol_fsus = solve(prob_fsus, SellkeHybrid(); seed = 1)
        # Rate per S is 10 * 0.1 * 1.0 = 1.0 over t=2 => ~86% infected (with α=1 it would be ~18%)
        @test sol_fsus[:S][end] < 20
    end

    # ------------------------------------------------------------------
    # H12. Discrete-Distribution Upper-Atom Carry
    # ------------------------------------------------------------------
    @testset "H12: carry_conditional_residual carries discrete upper support atom" begin
        d_old = DiscreteNonParametric([2.0, 5.0], [0.5, 0.5])
        d_new = DiscreteNonParametric([10.0, 20.0], [0.5, 0.5])
        τ_carried = carry_conditional_residual(d_old, d_new, 1.0, 5.0; u_carry = 0.5)
        @test τ_carried >= 10.0  # previously stuck at 5.0!
    end

    # ------------------------------------------------------------------
    # M3–M10 & L1–L4. Misc Hardening Checks
    # ------------------------------------------------------------------
    @testset "M3–M10 & L1–L4: Edge cases across solvers, stratify, tree, graphs, plotting" begin
        # M3: sample_initial_autonomous_hop returns nothing for sink (not 0)
        rn_sk = @reaction_network begin
            γ, I --> ∅
        end
        rep_sk = classify(rn_sk, [:γ => 0.5])
        spec_sk = Sellke._get_cached_auto_exits_vec(rep_sk)[1]
        _, dest_sk, _ = sample_initial_autonomous_hop(SellkeNoise(1, 1), spec_sk, :fresh, :I, 1, UInt64(1))
        @test dest_sk === nothing

        # M5a: _extract_donor_factor rejects nonlinear remaining factor β * I * exp(-c * I)
        rn_nl_h = @sellke_network begin
            @species S(t) I(t) [infectivity = Gamma(2.0, 0.5)] R(t)
            @parameters β c γ
            β * I * exp(-c * I), S --> I
            γ, I --> R
        end
        rep_nl_h = classify(rn_nl_h, [:β => 0.1, :c => 0.05, :γ => 0.2])
        plan_nl_h = Sellke._get_cached_driven_plan(rep_nl_h, :role)
        @test plan_nl_h.het_rx_mode[1] == -1  # falls back to evaluating whole expression on u_eff

        # M5b: _het_mean_scale_for_rx does not scale mortality by susceptibility mean
        rn_hm = @sellke_network begin
            @species S(t) [susceptibility = Dirac(3.0)] I(t) R(t)
            @parameters β γ μ
            β / 100.0, S + I --> 2I
            μ, S --> ∅
            γ, I --> R
        end
        prob_hm = SellkeProblem(rn_hm, [:S => 100, :I => 0, :R => 0], (0.0, 5.0),
                                [:β => 0.3, :γ => 0.2, :μ => 0.1])
        ode_hm = ODEProblem(prob_hm; allow_heterogeneity = true)
        du_hm = zeros(3)
        ode_hm.f(du_hm, [100.0, 0.0, 0.0], ode_hm.p, 0.0)
        @test isapprox(du_hm[1], -10.0; rtol = 1e-10)  # -μ*S = -10, NOT -30!

        # M6: stratify rejects only_use_rate = true bimolecular => reactions
        rn_our = @reaction_network begin
            β * S * I, S + I => 2I
            γ, I --> R
        end
        @test_throws ArgumentError stratify(rn_our, :age => [:y, :o])

        # M7: ODEProblem rejects ContinuousFlow with jump_affect! even when !expanded
        rn_sir = @reaction_network begin
            β / 50.0, S + I --> 2I
            γ, I --> R
        end
        cf_ja = ContinuousFlow([1.0], (dxc, xc, xd, t) -> (dxc[1] = -0.1 * xc[1]);
                               jump_affect! = (xc, xd, r, t) -> (xc[1] += 0.1))
        prob_ja = SellkeProblem(rn_sir, [:S => 45, :I => 5, :R => 0], (0.0, 5.0), [:β => 0.3, :γ => 0.2];
                                continuous_flow = cf_ja)
        @test_throws ArgumentError ODEProblem(prob_ja)

        # M8: multitype beta_interval returns hi == Inf when remaining class is unreachable
        rn_mt = @reaction_network begin
            β, S1 + I --> 2I
            β * 0.0, S2 + I --> 2I
            γ, I --> R
        end
        bi_mt = beta_interval(rn_mt, [:S1 => 3, :S2 => 3, :I => 1, :R => 0], [:β => 0.5, :γ => 0.5],
                              3, SellkeNoise(1, 1); param = :β)
        @test bi_mt.hi == Inf

        # M10a: MaxIters in SellkeDiscrete does not flush future saveat points
        prob_mi = SellkeProblem(rn_sir, [:S => 45, :I => 5, :R => 0], (0.0, 50.0), [:β => 1.5, :γ => 0.1])
        sol_mi = solve(prob_mi, SellkeDiscrete(dt = 0.5); seed = 1, maxevents = 3, saveat = 0.0:1.0:50.0)
        @test sol_mi.retcode == SciMLBase.ReturnCode.MaxIters
        @test sol_mi.t[end] < 50.0

        # M10b: to_newick prunes transmissions occurring strictly after t_end
        tree_pr = TransmissionTree([1, 2], [0, 1], [0.0, 5.0], [Inf, Inf], [:I, :I], [nothing, :I], UInt64[1, 2], String[])
        nwk_2 = to_newick(tree_pr; t_end = 2.0)
        @test occursin("case_1", nwk_2) && !occursin("case_2", nwk_2)

        # L1: Plot recipe supports symbolic species and @observables
        rn_pl = @sellke_network begin
            @species S(t) I(t) R(t)
            @parameters β γ
            @observables begin
                Total ~ S + I + R
            end
            β / 50.0, S + I --> 2I
            γ, I --> R
        end
        prob_pl = SellkeProblem(rn_pl, [:S => 45, :I => 5, :R => 0], (0.0, 5.0), [:β => 0.3, :γ => 0.2])
        sol_pl = solve(prob_pl, SellkeIndividual(); seed = 1)
        @unpack S = rn_pl
        if !hasmethod(RecipesBase.is_key_supported, Tuple{Symbol})
            @eval RecipesBase is_key_supported(::Symbol) = true
        end
        sd_pl = RecipesBase.apply_recipe(Dict{Symbol, Any}(:species => Any[S, :Total]), sol_pl)
        @test length(sd_pl) == 2

        # L2: Experimental isfinite guards + @infectivity unknown/duplicate rejection
        @test_throws ArgumentError Sellke.Experimental.LowRankMixing([Inf 1.0; 1.0 1.0], ones(2, 2))
        @test_throws ArgumentError Sellke.Experimental.DSASpec(Inf, 0.2, 0.1)
        @test_throws LoadError @eval @sellke_network begin
            @species S(t) I(t) R(t)
            @parameters β γ
            @infectivity Ghost(τ) = 1.0
            β / 50.0, S + I --> 2I
            γ, I --> R
        end
        @test_throws LoadError @eval @sellke_network begin
            @species S(t) I(t) R(t)
            @parameters β γ
            @infectivity I(τ) = 1.0
            @infectivity I(τ) = 2.0
            β / 50.0, S + I --> 2I
            γ, I --> R
        end

        # L3: _logccdf_ad(Dirac(0.0), 0.0) == -Inf
        @test Sellke._logccdf_ad(Dirac(0.0), 0.0) == -Inf

        # L4: SellkeGraphsExt rejects negative / NaN edge weights
        struct _BadWGraph <: Graphs.AbstractGraph{Int} end
        Graphs.nv(::_BadWGraph) = 2
        Graphs.outneighbors(::_BadWGraph, j::Integer) = j == 1 ? [2] : Int[]
        Graphs.weights(::_BadWGraph) = [0.0 NaN; 0.0 0.0]
        @test_throws ArgumentError NetworkContact(_BadWGraph())
    end
end
