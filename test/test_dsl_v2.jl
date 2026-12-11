using Test
using Sellke
using Catalyst
using SciMLBase
using Distributions
using Random
using SpecialFunctions

# Tiny self-contained Dual number to verify generic Real / ForwardDiff-style AD
# on `observation_loglikelihood` without extra test dependencies.
struct _TestDual <: Real
    val::Float64
    der::Float64
end
Base.convert(::Type{_TestDual}, x::Real) = _TestDual(Float64(x), 0.0)
Base.convert(::Type{_TestDual}, x::_TestDual) = x
Base.promote_rule(::Type{_TestDual}, ::Type{<:Real}) = _TestDual
Base.zero(::Type{_TestDual}) = _TestDual(0.0, 0.0)
Base.one(::Type{_TestDual}) = _TestDual(1.0, 0.0)
Base.isless(a::_TestDual, b::_TestDual) = isless(a.val, b.val)
Base.:<(a::_TestDual, b::_TestDual) = a.val < b.val
Base.:(==)(a::_TestDual, b::_TestDual) = a.val == b.val
Base.:+(a::_TestDual, b::_TestDual) = _TestDual(a.val + b.val, a.der + b.der)
Base.:-(a::_TestDual, b::_TestDual) = _TestDual(a.val - b.val, a.der - b.der)
Base.:-(a::_TestDual) = _TestDual(-a.val, -a.der)
Base.:*(a::_TestDual, b::_TestDual) = _TestDual(a.val * b.val, a.val * b.der + a.der * b.val)
Base.:/(a::_TestDual, b::_TestDual) = _TestDual(a.val / b.val, (a.der * b.val - a.val * b.der) / (b.val * b.val))
Base.log(a::_TestDual) = _TestDual(log(a.val), a.der / a.val)
Base.log1p(a::_TestDual) = _TestDual(log1p(a.val), a.der / (1.0 + a.val))
SpecialFunctions.loggamma(a::_TestDual) = _TestDual(SpecialFunctions.loggamma(a.val), a.der * SpecialFunctions.digamma(a.val))

@testset "DSL v2, Interventions, Stratification & Observations" begin

    # -----------------------------------------------------------------------
    # 1. @for loops, @description, [bounds = ...], @observables
    # -----------------------------------------------------------------------
    @testset "@for indexed loops, @description, param bounds, @observables" begin
        # 1a. 2D @for with Symbol strata + @description + [bounds] + @observables
        rn_age = @sellke_network begin
            @description "Two-group SIR with WAIFW mixing and parameter bounds"
            @parameters β [bounds = (0.0, 5.0)] γ [bounds = (0.01, 10.0)] N [bounds = (1.0, 1e9)]
            @for g in (:child, :adult) begin
                γ, I[g] --> R[g]
            end
            @for i in (:child, :adult), j in (:child, :adult) begin
                β / N, S[i] + I[j] --> I[i] + I[j]
            end
            @observables begin
                I_tot ~ I_child + I_adult
                N_tot ~ S_child + S_adult + I_child + I_adult + R_child + R_adult
            end
        end

        ad = adapt_reaction_system(rn_age)
        @test Set(ad.species_names) == Set([:S_child, :S_adult, :I_child, :I_adult, :R_child, :R_adult])
        @test length(ad.reactions) == 6
        @test get_sellke_metadata(rn_age).description == "Two-group SIR with WAIFW mixing and parameter bounds"
        @test get_sellke_metadata(rn_age).param_bounds[:β] == (0.0, 5.0)
        @test get_sellke_metadata(rn_age).param_bounds[:γ] == (0.01, 10.0)

        u0_age = [:S_child => 40, :S_adult => 50, :I_child => 5, :I_adult => 5, :R_child => 0, :R_adult => 0]
        p_age = [:β => 0.6, :γ => 0.2, :N => 100.0]
        prob_age = SellkeProblem(rn_age, u0_age, (0.0, 40.0), p_age; seed = 42)
        sol_age = solve(prob_age)

        @test sol_age[:N_tot] == fill(100.0, length(sol_age.t))
        @test sol_age[:I_tot] == Float64.(sol_age[:I_child] .+ sol_age[:I_adult])

        # Out-of-bounds parameter raises DomainError in SellkeProblem & remake
        @test_throws DomainError SellkeProblem(rn_age, u0_age, (0.0, 40.0), [:β => -0.1, :γ => 0.2, :N => 100.0])
        @test_throws DomainError SellkeProblem(rn_age, u0_age, (0.0, 40.0), [:β => 6.0, :γ => 0.2, :N => 100.0])
        @test_throws DomainError remake(prob_age; p = [:γ => 0.001])

        # explain(prob) surfaces description, observables, and parameter bounds
        buf = IOBuffer()
        explain(prob_age; io = buf)
        ex_str = String(take!(buf))
        @test occursin("Two-group SIR with WAIFW mixing", ex_str)
        @test occursin("Observables", ex_str)
        @test occursin("I_tot", ex_str)
        @test occursin("Parameter bounds", ex_str)

        # 1b. Integer range @for 1:3 with indexed parameters
        rn_ring = @sellke_network begin
            @for i in 1:3 begin
                β[i] / N, S[i] + I[i] --> 2I[i]
                (~ Gamma(2.0, 1.0)), I[i] --> R[i]
            end
        end
        ad_ring = adapt_reaction_system(rn_ring)
        @test Set(ad_ring.species_names) == Set([:S_1, :S_2, :S_3, :I_1, :I_2, :I_3, :R_1, :R_2, :R_3])
        @test Set(ad_ring.parameter_names) == Set([:β_1, :β_2, :β_3, :N])
        prob_ring = SellkeProblem(
            rn_ring,
            [:S_1 => 20, :I_1 => 2, :R_1 => 0, :S_2 => 20, :I_2 => 2, :R_2 => 0, :S_3 => 20, :I_3 => 2, :R_3 => 0],
            (0.0, 20.0),
            [:β_1 => 0.5, :β_2 => 0.6, :β_3 => 0.7, :N => 22.0];
            seed = 7,
        )
        sol_ring = solve(prob_ring)
        @test sol_ring[:S_1][end] + sol_ring[:I_1][end] + sol_ring[:R_1][end] == 22
    end

    # -----------------------------------------------------------------------
    # 2. Declarative @flow + unified (rate, ~ Dist) physiological clocks
    # -----------------------------------------------------------------------
    @testset "Declarative @flow & unified (rate, ~ Dist) syntax" begin
        # 2a. Behavioral-feedback SIR via @flow vs manual ContinuousFlow
        rn_beh = @sellke_network begin
            @description "Behavioral feedback SIR with continuous caution flow"
            @flow c(t) = 0.0 => α * I / N - δ * c
            β * (1 - c) / N, S + I --> 2I
            γ, I --> R
        end
        p_beh = [:β => 0.8, :γ => 0.2, :N => 100.0, :α => 0.4, :δ => 0.1]
        u0_beh = [:S => 90, :I => 10, :R => 0]
        prob_beh = SellkeProblem(rn_beh, u0_beh, (0.0, 30.0), p_beh; seed = 101)

        # Level-1 disqualified by @flow, SellkeAuto() routes to SellkeHybrid
        @test prob_beh.report.level === :trajectory
        sol_beh = solve(prob_beh)
        @test sol_beh.alg isa SellkeHybrid
        @test sol_beh.hybrid_metadata !== nothing
        c_traj = sol_beh[:c]
        @test length(c_traj) == length(sol_beh.t)
        @test c_traj[1] == 0.0
        @test maximum(c_traj) > 0.0

        # Compare pathwise against manual ContinuousFlow on equivalent plain SIR!
        rn_plain = @reaction_network begin
            1.0, S + I --> 2I
            γ, I --> R
        end
        prob_plain = SellkeProblem(rn_plain, u0_beh, (0.0, 30.0), [:γ => 0.2]; seed = 101)
        g_inf = driven_group_id(prob_plain, :S => :I)
        i_idx = findfirst(==(:I), prob_plain.report.structural.adapted.species_names)
        cf_man = ContinuousFlow(
            [0.0],
            (dxc, xc, xd, t) -> (dxc[1] = 0.4 * xd[i_idx] / 100.0 - 0.1 * xc[1]);
            hazard_multiplier = (xc, xd, g_id, t) -> g_id == g_inf ? (0.8 * (1.0 - xc[1]) / 100.0) : 1.0,
        )
        sol_man = solve(prob_plain, SellkeHybrid(CalendarTimeInversion(); continuous_flow = cf_man))
        @test length(sol_beh.t) == length(sol_man.t)
        @test maximum(abs.(sol_beh.t .- sol_man.t)) < 1e-7
        @test sol_beh[:S] == sol_man[:S]
        @test sol_beh[:I] == sol_man[:I]

        # QuadratureInversion rejects @flow cleanly
        @test_throws ArgumentError solve(prob_beh, SellkeHybrid(QuadratureInversion()))
        # SellkeIndividual rejects @flow cleanly (never silently ignores it!)
        @test_throws ArgumentError solve(prob_beh, SellkeIndividual())

        # 2b. Declarative Damselfly (Nisbet–Gurney Type 5) with @flow + (rate, ~ Dirac(m))
        rn_damsel = @sellke_network begin
            @flow f(t) = f0 => r * f * (1 - f / K) - Af * f / (Kf + f) * L
            (eps * Af * f / (Kf + f), ~ Dirac(m)), L --> A
            μL, L --> ∅
            μA, A --> ∅
            ρ, A --> A + L
        end
        p_d1 = [:f0 => 2.5, :r => 0.8, :K => 10.0, :Af => 1.2, :Kf => 1.5,
                :eps => 0.6, :m => 2.0, :μL => 0.0, :μA => 0.0, :ρ => 0.0]
        prob_d1 = SellkeProblem(rn_damsel, [:L => 1, :A => 0], (0.0, 20.0), p_d1; seed = 9)

        for inv in (CalendarTimeInversion(), CHVInversion(; phantom_rate = 0.2))
            sol_d = solve(prob_d1, SellkeHybrid(inv))
            @test sol_d[:L][end] == 0 && sol_d[:A][end] == 1
            mat_idx = findfirst(==(1), sol_d[:A])
            t_mat = sol_d.t[mat_idx]
            # Exact physiological integral along f(t) up to t_mat must equal m = 2.0
            xc_t = sol_d.hybrid_metadata.xc_t
            xc_v = sol_d.hybrid_metadata.xc
            # High-accuracy check via independent fine-grid ODE integration of (f, Φ)
            f_val = 2.5
            phi_val = 0.0
            n_sub = 4000
            h_sub = t_mat / n_sub
            for _ in 1:n_sub
                g1 = 0.8 * f_val * (1.0 - f_val / 10.0) - 1.2 * f_val / (1.5 + f_val)
                p1 = 0.6 * 1.2 * f_val / (1.5 + f_val)
                f_mid = f_val + 0.5 * h_sub * g1
                g2 = 0.8 * f_mid * (1.0 - f_mid / 10.0) - 1.2 * f_mid / (1.5 + f_mid)
                p2 = 0.6 * 1.2 * f_mid / (1.5 + f_mid)
                f_val += h_sub * g2
                phi_val += h_sub * p2
            end
            @test isapprox(phi_val, 2.0; rtol = 1e-4)
        end
    end

    # -----------------------------------------------------------------------
    # 3. Composable Categorical-Style Interventions & StatePulses
    # -----------------------------------------------------------------------
    @testset "Composable @interventions, conflict checking & StatePulses" begin
        # 3a. Algebraic overlap composition & baseline restoration
        prog_a = @interventions begin
            lockdown = scale_param(:β, 0.5; during = (10.0, 30.0))
        end
        prog_b = @interventions begin
            masks = scale_param(:β, 0.8; during = (20.0, 40.0))
        end
        prog_ab = compose_interventions(prog_a, prog_b)
        compiled = compile_interventions(prog_ab, Dict(:β => 1.0))
        @test [iv.time for iv in compiled] == [10.0, 20.0, 30.0, 40.0]
        @test compiled[1].updates == [:β => 0.5]
        @test isapprox(compiled[2].updates[1].second, 0.4; atol = 1e-12)
        @test isapprox(compiled[3].updates[1].second, 0.8; atol = 1e-12)
        @test isapprox(compiled[4].updates[1].second, 1.0; atol = 1e-12)  # baseline restored!

        # 3b. Conflict detection under :algebra vs resolution under :latest_wins
        p_set1 = InterventionProgram([set_param(:β, 0.2; during = (5.0, 20.0), id = :s1)])
        p_set2 = InterventionProgram([set_param(:β, 0.3; during = (10.0, 25.0), id = :s2)])
        @test_throws InterventionConflictError compose_interventions(p_set1, p_set2)

        p_latest = compose_interventions(p_set1, p_set2; conflict_policy = :latest_wins)
        c_latest = compile_interventions(p_latest, Dict(:β => 1.0))
        @test c_latest[1].updates == [:β => 0.2]  # [5, 10)
        @test c_latest[2].updates == [:β => 0.3]  # [10, 20) latest wins
        @test c_latest[3].updates == [:β => 0.3]  # [20, 25)
        @test c_latest[4].updates == [:β => 1.0]  # [25, ∞)

        # Non-commuting Scale + Add conflict
        @test_throws InterventionConflictError InterventionProgram([
            scale_param(:β, 0.5; during = (0.0, 10.0)),
            add_param(:β, 0.1; during = (5.0, 15.0)),
        ])

        # cap_param and floor_param
        p_cf = InterventionProgram([
            scale_param(:β, 3.0; during = (5.0, 10.0)),
            cap_param(:β, 2.0; during = (5.0, 10.0)),
            floor_param(:β, 0.5; during = (10.0, 15.0)),
            scale_param(:β, 0.1; during = (10.0, 15.0)),
        ])
        c_cf = compile_interventions(p_cf, Dict(:β => 1.0))
        @test c_cf[1].updates == [:β => 2.0]   # min(3.0, 2.0)
        @test c_cf[2].updates == [:β => 0.5]   # max(0.1, 0.5)
        @test c_cf[3].updates == [:β => 1.0]   # baseline restored

        # explain(prog)
        io_p = IOBuffer()
        explain(prog_ab; io = io_p)
        @test occursin("lockdown", String(take!(io_p)))

        # 3c. StatePulses: transfer_pop (vaccination) & pulse_pop (importation) in SellkeHybrid & SellkeDiscrete
        rn_sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        # Pure vaccination pulse on disease-free population -> exact deterministic transfer
        vax_prog = @interventions begin
            vax = transfer_pop(:S => :R, 30; at = 5.0)
        end
        prob_vax = SellkeProblem(rn_sir, [:S => 100, :I => 0, :R => 0], (0.0, 10.0),
                                 [:β => 0.5, :γ => 0.2, :N => 100.0];
                                 interventions = vax_prog, seed = 1)
        for alg in (SellkeAuto(), SellkeDiscrete(; dt = 0.5))
            sol_v = solve(prob_vax, alg)
            @test sol_v(4.0) == [100, 0, 0]
            @test sol_v(5.0) == [70, 0, 30]
            @test sol_v(10.0) == [70, 0, 30]
        end

        # Non-strict clamping vs strict DomainError
        vax_over = InterventionProgram([transfer_pop(:S => :R, 150; at = 2.0)])
        sol_clamp = solve(remake(prob_vax; interventions = vax_over))
        @test sol_clamp(5.0) == [0, 0, 100]

        vax_strict = InterventionProgram([transfer_pop(:S => :R, 150; at = 2.0, strict = true)])
        @test_throws DomainError solve(remake(prob_vax; interventions = vax_strict))

        # Active epidemic vaccination preserves total N across both Hybrid and Discrete
        prob_epi_vax = SellkeProblem(rn_sir, [:S => 95, :I => 5, :R => 0], (0.0, 30.0),
                                     [:β => 0.6, :γ => 0.2, :N => 100.0];
                                     interventions = vax_prog, seed = 17)
        for alg in (SellkeHybrid(CalendarTimeInversion()), SellkeDiscrete(; dt = 0.25))
            sol_ev = solve(prob_epi_vax, alg)
            @test all(st -> sum(st) == 100, sol_ev.u)
        end

        # pulse_pop importation sparks outbreak from I0 = 0
        imp_prog = @interventions begin
            import_cases = pulse_pop(:I, 5; at = 3.0)
        end
        prob_imp = SellkeProblem(rn_sir, [:S => 100, :I => 0, :R => 0], (0.0, 35.0),
                                 [:β => 0.8, :γ => 0.2, :N => 100.0];
                                 interventions = imp_prog, seed = 55)
        for alg in (SellkeAuto(), SellkeDiscrete(; dt = 0.25))
            sol_imp = solve(prob_imp, alg)
            @test sol_imp(2.0) == [100, 0, 0]
            @test sol_imp(3.0)[2] >= 1
            @test sol_imp[:R][end] > 5  # epidemic took off!
        end

        # 3d. Embedded @interventions inside @sellke_network + carry_autonomous = true
        rn_emb = @sellke_network begin
            β / N, S + I --> 2I
            (~ Gamma(4.0, μ_I / 4.0)), I --> R
            @interventions begin
                antiviral = set_param(:μ_I, 1.0; during = (2.0, 20.0), carry_autonomous = true)
            end
        end
        prob_emb = SellkeProblem(rn_emb, [:S => 0, :I => 200, :R => 0], (0.0, 30.0),
                                 [:β => 0.0, :N => 200.0, :μ_I => 10.0]; seed = 33)
        sol_with_av = solve(prob_emb)
        sol_no_av = solve(remake(prob_emb; interventions = nothing))
        # With antiviral (μ_I = 1.0 from t=2 with quantile carry), far more recovered by t=5
        @test sol_with_av(5.0)[3] > sol_no_av(5.0)[3] + 100
    end

    # -----------------------------------------------------------------------
    # 4. Programmatic Stratification + lift_interventions
    # -----------------------------------------------------------------------
    @testset "Programmatic stratify & lift_interventions" begin
        # 4a. Stratify Gamma-SEIR with @branch + param_bounds
        rn_base = @sellke_network begin
            @description "Gamma-SEIR with branching outcome"
            @parameters β [bounds = (0.0, 5.0)] N [bounds = (1.0, 1e9)] μ_E μ_I p_hosp
            β / N, S + I --> E + I
            (~ Gamma(3.0, μ_E / 3.0)), E --> I
            @branch I begin
                p_hosp,     ~ Gamma(2.0, μ_I / 2.0), I --> H
                1 - p_hosp, ~ Gamma(2.0, μ_I / 2.0), I --> R
            end
            0.2, H --> R
        end

        C_mat = [2.5 0.8; 0.8 1.5]
        rn_age = stratify(rn_base, :age => [:child, :adult];
                          mixing = C_mat, split_params = [:p_hosp])
        ad_a = adapt_reaction_system(rn_age)
        @test Set(ad_a.species_names) == Set([
            :S_child, :S_adult, :E_child, :E_adult,
            :I_child, :I_adult, :H_child, :H_adult, :R_child, :R_adult
        ])
        @test :p_hosp_child in ad_a.parameter_names
        @test :p_hosp_adult in ad_a.parameter_names
        @test !(:p_hosp in ad_a.parameter_names)
        @test get_sellke_metadata(rn_age).param_bounds[:β] == (0.0, 5.0)

        u0_a = [
            :S_child => 45, :E_child => 0, :I_child => 5, :H_child => 0, :R_child => 0,
            :S_adult => 50, :E_adult => 0, :I_adult => 0, :H_adult => 0, :R_adult => 0,
        ]
        p_a = [:β => 0.4, :N => 100.0, :μ_E => 2.0, :μ_I => 4.0,
               :p_hosp_child => 0.05, :p_hosp_adult => 0.4]
        prob_a = SellkeProblem(rn_age, u0_a, (0.0, 60.0), p_a; seed = 21)
        sol_a = solve(prob_a)
        # Per-stratum conservation holds identically!
        @test sol_a[:S_child][end] + sol_a[:E_child][end] + sol_a[:I_child][end] + sol_a[:H_child][end] + sol_a[:R_child][end] == 50
        @test sol_a[:S_adult][end] + sol_a[:E_adult][end] + sol_a[:I_adult][end] + sol_a[:H_adult][end] + sol_a[:R_adult][end] == 50
        # Cross-stratum transmission occurs from child -> adult
        @test sol_a[:S_adult][end] < 50

        # 4b. Symbolic mixing matrix `mixing = :C` + lift_interventions
        rn_sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        rn_sym = stratify(rn_sir, :patch => [:north, :south]; mixing = :C, split_params = [:γ])
        smap = stratify_map(rn_sir, :patch => [:north, :south]; split_params = [:γ])
        @test smap[:S] == [:S_north, :S_south]
        @test smap[:γ] == [:γ_north, :γ_south]

        base_prog = @interventions begin
            lockdown = scale_param(:β, 0.4; during = (5.0, 15.0))
            vax = transfer_pop(:S => :R, 20; at = 4.0)
        end
        lifted_split = lift_interventions(base_prog, smap; split_counts = true)
        @test length(lifted_split.atoms) == 3  # β shared (1 atom), S=>R lifted to 2 strata (10 each)
        vax_atoms = [a for a in lifted_split.atoms if a.kind === :state]
        @test sum(a.effect.amount for a in vax_atoms) == 20

        prob_sym = SellkeProblem(
            rn_sym,
            [:S_north => 50, :I_north => 5, :R_north => 0, :S_south => 50, :I_south => 0, :R_south => 0],
            (0.0, 30.0),
            [:β => 0.6, :N => 105.0, :γ_north => 0.2, :γ_south => 0.25,
             :C_north_north => 2.0, :C_north_south => 0.5, :C_south_north => 0.5, :C_south_south => 2.0];
            interventions = lifted_split, seed = 88,
        )
        sol_sym = solve(prob_sym)
        @test sol_sym[:S_north][end] + sol_sym[:I_north][end] + sol_sym[:R_north][end] == 55
        @test sol_sym[:S_south][end] + sol_sym[:I_south][end] + sol_sym[:R_south][end] == 50
    end

    # -----------------------------------------------------------------------
    # 5. Declarative Observation Models (observe & AD-safe observation_loglikelihood)
    # -----------------------------------------------------------------------
    @testset "Observation models: observe & AD-safe observation_loglikelihood" begin
        rn_sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        prob = SellkeProblem(rn_sir, [:S => 180, :I => 20, :R => 0], (0.0, 25.0),
                             [:β => 0.6, :γ => 0.2, :N => 200.0]; seed = 123)
        sol = solve(prob; save_events = true)
        ts = collect(0.0:2.5:25.0)

        # Reaction-pair counting matches susceptible depletion identically!
        o_dep = observe(BinomialReporting(1.0), sol; times = ts, species = :S, rng = MersenneTwister(1))
        o_rx  = observe(BinomialReporting(1.0), sol; times = ts, species = :S => :I, rng = MersenneTwister(1))
        @test o_dep.true_signal == o_rx.true_signal
        @test sum(o_dep.true_signal) == sol[:S][1] - sol(25.0)[1]

        # 5a. BinomialReporting: empirical mean + exact logpdf + AD derivative
        obs_bin = BinomialReporting(0.4)
        rng = MersenneTwister(11)
        mc_sum = zeros(Float64, length(ts) - 1)
        n_mc = 1500
        for _ in 1:n_mc
            mc_sum .+= observe(obs_bin, sol; times = ts, rng = rng).counts
        end
        @test isapprox(mc_sum ./ n_mc, 0.4 .* o_dep.true_signal; atol = 0.6, rtol = 0.08)

        y_bin = observe(obs_bin, sol; times = ts, rng = MersenneTwister(7)).counts
        ll_bin = observation_loglikelihood(obs_bin, sol, y_bin; times = ts)
        ll_ref_bin = sum(logpdf(Binomial(round(Int, o_dep.true_signal[k]), 0.4), y_bin[k]) for k in eachindex(y_bin))
        @test isapprox(ll_bin, ll_ref_bin; atol = 1e-10)

        # AD derivative w.r.t. ρ matches central finite difference!
        ρ0 = 0.4
        eps_fd = 1e-6
        fd_bin = (observation_loglikelihood(BinomialReporting(ρ0 + eps_fd), sol, y_bin; times = ts) -
                  observation_loglikelihood(BinomialReporting(ρ0 - eps_fd), sol, y_bin; times = ts)) / (2 * eps_fd)
        ad_bin = observation_loglikelihood(BinomialReporting(_TestDual(ρ0, 1.0)), sol, y_bin; times = ts)
        @test isapprox(ad_bin.val, ll_bin; atol = 1e-12)
        @test isapprox(ad_bin.der, fd_bin; rtol = 1e-6)

        # 5b. PoissonReporting: exact logpdf + AD derivative
        obs_pois = PoissonReporting(0.5; background = 1.0)
        y_pois = observe(obs_pois, sol; times = ts, rng = MersenneTwister(9)).counts
        ll_pois = observation_loglikelihood(obs_pois, sol, y_pois; times = ts)
        ll_ref_pois = sum(logpdf(Poisson(0.5 * o_dep.true_signal[k] + 1.0), y_pois[k]) for k in eachindex(y_pois))
        @test isapprox(ll_pois, ll_ref_pois; atol = 1e-10)

        fd_pois = (observation_loglikelihood(PoissonReporting(0.5 + eps_fd; background = 1.0), sol, y_pois; times = ts) -
                   observation_loglikelihood(PoissonReporting(0.5 - eps_fd; background = 1.0), sol, y_pois; times = ts)) / (2 * eps_fd)
        ad_pois = observation_loglikelihood(PoissonReporting(_TestDual(0.5, 1.0); background = 1.0), sol, y_pois; times = ts)
        @test isapprox(ad_pois.der, fd_pois; rtol = 1e-6)

        # 5c. NegativeBinomialReporting: exact logpdf, Poisson limit, AD w.r.t. ϕ
        obs_nb = NegativeBinomialReporting(0.6, 5.0; background = 0.5)
        y_nb = observe(obs_nb, sol; times = ts, rng = MersenneTwister(13)).counts
        ll_nb = observation_loglikelihood(obs_nb, sol, y_nb; times = ts)
        ll_ref_nb = sum(begin
            μ = 0.6 * o_dep.true_signal[k] + 0.5
            logpdf(NegativeBinomial(5.0, 5.0 / (5.0 + μ)), y_nb[k])
        end for k in eachindex(y_nb))
        @test isapprox(ll_nb, ll_ref_nb; atol = 1e-10)
        # Large-ϕ limit converges to PoissonReporting
        ll_nb_big = observation_loglikelihood(NegativeBinomialReporting(0.5, 1e7; background = 1.0), sol, y_pois; times = ts)
        @test isapprox(ll_nb_big, ll_pois; rtol = 1e-5)

        fd_nb_phi = (observation_loglikelihood(NegativeBinomialReporting(0.6, 5.0 + eps_fd; background = 0.5), sol, y_nb; times = ts) -
                     observation_loglikelihood(NegativeBinomialReporting(0.6, 5.0 - eps_fd; background = 0.5), sol, y_nb; times = ts)) / (2 * eps_fd)
        ad_nb_phi = observation_loglikelihood(NegativeBinomialReporting(0.6, _TestDual(5.0, 1.0); background = 0.5), sol, y_nb; times = ts)
        @test isapprox(ad_nb_phi.der, fd_nb_phi; rtol = 1e-6)

        # 5d. PrevalenceSurvey with imperfect sensitivity & specificity
        obs_surv = PrevalenceSurvey(50; species = :I, sensitivity = 0.85, specificity = 0.95)
        res_surv = observe(obs_surv, sol; times = ts, rng = MersenneTwister(19))
        @test length(res_surv.counts) == length(ts)
        ll_surv = observation_loglikelihood(obs_surv, sol, res_surv.counts; times = ts)
        ll_ref_surv = sum(begin
            p_true = sol(ts[k])[2] / 200.0
            p_pos = 0.85 * p_true + 0.05 * (1.0 - p_true)
            logpdf(Binomial(50, p_pos), res_surv.counts[k])
        end for k in eachindex(ts))
        @test isapprox(ll_surv, ll_ref_surv; atol = 1e-10)

        # 5e. DelayedReporting convolution
        obs_del = DelayedReporting(PoissonReporting(0.7; background = 0.2), [0.2, 0.5, 0.3])
        res_del = observe(obs_del, sol; times = ts, rng = MersenneTwister(23))
        @test length(res_del.counts) == length(ts) - 1
        ll_del = observation_loglikelihood(obs_del, sol, res_del.counts; times = ts)
        @test isfinite(ll_del)
        # Expected signal is exact discrete convolution
        w = [0.2, 0.5, 0.3]
        raw = o_dep.true_signal
        conv_ref = [sum(w[l + 1] * raw[k - l] for l in 0:min(k - 1, 2)) for k in eachindex(raw)]
        @test isapprox(res_del.expected, 0.7 .* conv_ref .+ 0.2; atol = 1e-12)
    end

end
