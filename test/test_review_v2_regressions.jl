using Test
using Sellke
using Catalyst
using Distributions
using Random
using Statistics
using SciMLBase
using JumpProcesses

# Minimal ForwardDiff-like Dual for zero-dependency AD derivative verification
struct _V2Dual <: Real
    value::Float64
    d::Float64
end
Base.convert(::Type{_V2Dual}, x::Real) = _V2Dual(Float64(x), 0.0)
Base.convert(::Type{_V2Dual}, x::_V2Dual) = x
Base.promote_rule(::Type{_V2Dual}, ::Type{T}) where {T <: Real} = _V2Dual
Base.float(x::_V2Dual) = x
Base.isfinite(x::_V2Dual) = isfinite(x.value) && isfinite(x.d)
Base.isnan(x::_V2Dual) = isnan(x.value) || isnan(x.d)
Base.isless(a::_V2Dual, b::_V2Dual) = isless(a.value, b.value)
Base.:<(a::_V2Dual, b::_V2Dual) = a.value < b.value
Base.:<=(a::_V2Dual, b::_V2Dual) = a.value <= b.value
Base.:(==)(a::_V2Dual, b::_V2Dual) = a.value == b.value
Base.zero(::Type{_V2Dual}) = _V2Dual(0.0, 0.0)
Base.one(::Type{_V2Dual}) = _V2Dual(1.0, 0.0)
Base.abs(x::_V2Dual) = x.value < 0 ? _V2Dual(-x.value, -x.d) : x
Base.:-(x::_V2Dual) = _V2Dual(-x.value, -x.d)
Base.:+(a::_V2Dual, b::_V2Dual) = _V2Dual(a.value + b.value, a.d + b.d)
Base.:-(a::_V2Dual, b::_V2Dual) = _V2Dual(a.value - b.value, a.d - b.d)
Base.:*(a::_V2Dual, b::_V2Dual) = _V2Dual(a.value * b.value, a.d * b.value + a.value * b.d)
Base.:/(a::_V2Dual, b::_V2Dual) = _V2Dual(a.value / b.value, (a.d * b.value - a.value * b.d) / (b.value * b.value))
Base.inv(x::_V2Dual) = _V2Dual(1.0 / x.value, -x.d / (x.value * x.value))
Base.sqrt(x::_V2Dual) = _V2Dual(sqrt(x.value), x.d / (2.0 * sqrt(x.value)))
Base.exp(x::_V2Dual) = (ex = exp(x.value); _V2Dual(ex, ex * x.d))
Base.log(x::_V2Dual) = _V2Dual(log(x.value), x.d / x.value)
Base.log1p(x::_V2Dual) = _V2Dual(log1p(x.value), x.d / (1.0 + x.value))
Base.:^(a::_V2Dual, b::_V2Dual) = exp(b * log(a))
Base.:^(a::_V2Dual, n::Integer) = _V2Dual(a.value^n, n * a.value^(n - 1) * a.d)
import SpecialFunctions
SpecialFunctions.gamma(x::_V2Dual) = (g = SpecialFunctions.gamma(x.value); _V2Dual(g, g * SpecialFunctions.digamma(x.value) * x.d))
SpecialFunctions.loggamma(x::_V2Dual) = _V2Dual(SpecialFunctions.loggamma(x.value), SpecialFunctions.digamma(x.value) * x.d)
SpecialFunctions.digamma(x::_V2Dual) = _V2Dual(SpecialFunctions.digamma(x.value), SpecialFunctions.trigamma(x.value) * x.d)
SpecialFunctions.erfc(x::_V2Dual) = _V2Dual(SpecialFunctions.erfc(x.value), -2.0 / sqrt(pi) * exp(-x.value^2) * x.d)

@testset "Code Review v2 Regressions & Optimizations" begin

    @testset "CRIT-1 & HIGH-2: SellkeDiscrete StatePulses non-negativity & TransmissionTree" begin
        sir = @sellke_network begin
            β * I / N, S --> I
            γ,         I --> R
        end
        ivs = @interventions begin
            vax = transfer_pop(:S => :R, 50; at = 5.0)
            imp = pulse_pop(:I, 3; at = 8.0)
        end
        prob = SellkeProblem(sir, [:S => 60, :I => 10, :R => 0], (0.0, 25.0),
                             [:β => 0.6, :γ => 0.1, :N => 70.0];
                             interventions = ivs)
        for seed in 1:15
            sol = solve(prob, SellkeDiscrete(dt = 0.25); seed = seed, save_transmission_tree = true)
            @test all(st -> all(>=(0), st), sol.u)
            # Conservation: 70 before t=8, 73 from t=8 onward
            for (tk, st) in zip(sol.t, sol.u)
                expected_tot = tk < 8.0 - 1e-12 ? 70 : 73
                @test sum(st) == expected_tot
            end
            tree = sol.transmission_tree
            @test tree !== nothing
            @test length(tree.infector) >= 13  # 10 founders + 3 imported
            @test count(==(0), tree.infector) >= 13
        end
    end

    @testset "CRIT-2: @flow & interventions respected by converters, final_size & conflict checks" begin
        behav_sir = @sellke_network begin
            @parameters β [bounds = (0.0, 2.0)] γ [bounds = (0.0, 2.0)] N α κ
            @flow begin
                W(t) = 0.0 => α * I - κ * W
            end
            β * exp(-0.08 * W) * I / N, S --> I
            γ,                          I --> R
        end
        prob_f = SellkeProblem(behav_sir, [:S => 180, :I => 20, :R => 0], (0.0, 10.0),
                               [:β => 0.8, :γ => 0.1, :N => 200.0, :α => 0.5, :κ => 0.1])

        # ODEProblem must include continuous flow variable W (4 states, not 3)
        ode_f = ODEProblem(prob_f)
        @test length(ode_f.u0) == 4
        # Compare W-coupled ODE RHS at W = 20 vs W = 0 (must strongly suppress infection rate)
        du0 = zeros(4); du_w = zeros(4)
        ode_f.f(du0, [180.0, 20.0, 0.0, 0.0], ode_f.p, 0.0)
        ode_f.f(du_w, [180.0, 20.0, 0.0, 20.0], ode_f.p, 0.0)
        @test abs(du_w[1]) < 0.25 * abs(du0[1])

        # JumpProcesses SSAStepper must reject @flow model
        @test_throws ArgumentError solve(prob_f, JumpProcesses.Direct(); stepper = JumpProcesses.SSAStepper())
        jprob_f = JumpProcesses.JumpProblem(prob_f, JumpProcesses.Direct())
        @test jprob_f.prob isa SciMLBase.ODEProblem
        @test length(jprob_f.prob.u0) == 6  # 3 species + W flow + 2 VRJ cumulative hazards

        # final_size must reject @flow model
        @test_throws ArgumentError final_size(prob_f)

        # Interventions must block all converters & final_size
        sir = @sellke_network begin
            @parameters β [bounds = (0.0, 2.0)] γ [bounds = (0.0, 2.0)] N
            β * I / N, S --> I
            γ,         I --> R
        end
        prog = @interventions begin
            lock = scale_param(:β, 0.5; during = (5.0, 15.0))
        end
        prob_iv = SellkeProblem(sir, [:S => 90, :I => 10, :R => 0], (0.0, 20.0),
                                [:β => 0.4, :γ => 0.1, :N => 100.0];
                                interventions = prog)
        crep = convertible_types(prob_iv)
        @test all(c -> c.status === :unsupported, crep.candidates)
        @test_throws ArgumentError ODEProblem(prob_iv)
        @test_throws ArgumentError SDEProblem(prob_iv)
        @test_throws ArgumentError DiscreteProblem(prob_iv)
        @test_throws ArgumentError JumpProcesses.JumpProblem(prob_iv, JumpProcesses.Direct())
        @test_throws ArgumentError final_size(prob_iv)

        # Conflict between prob.interventions and alg.interventions
        @test_throws ArgumentError solve(prob_iv, SellkeHybrid(; interventions = [ScheduledIntervention(5.0, :β => 0.2)]))

        # Upfront param_bounds check on intervention values
        prog_oob = @interventions begin
            bad = set_param(:β, 5.0; during = (2.0, 4.0))
        end
        prob_oob = SellkeProblem(sir, [:S => 90, :I => 10, :R => 0], (0.0, 10.0),
                                 [:β => 0.4, :γ => 0.1, :N => 100.0];
                                 interventions = prog_oob)
        @test_throws DomainError solve(prob_oob, SellkeAuto())
    end

    @testset "CRIT-3: Diagnostics guards for @flow, interventions & ThresholdSpec" begin
        behav_sir = @sellke_network begin
            @flow begin
                W(t) = 0.0 => 0.1 * I - 0.1 * W
            end
            β * exp(-0.05 * W) * I / N, S --> I
            γ,                          I --> R
        end
        prob_f = SellkeProblem(behav_sir, [:S => 40, :I => 5, :R => 0], (0.0, 10.0),
                               [:β => 0.5, :γ => 0.1, :N => 45.0])
        sol_f = solve(prob_f, SellkeAuto(); seed = 1, save_events = true)
        @test_throws ArgumentError sellke_residuals(sol_f)
        @test_throws ArgumentError loglikelihood_jump_path(sol_f)
        @test_throws ArgumentError loglikelihood_sellke_path(sol_f)

        thresh_sir = @sellke_network begin
            (β * I / N, ~ Gamma(3.0, 1.0 / 3.0)), S --> I
            γ,                                     I --> R
        end
        prob_t = SellkeProblem(thresh_sir, [:S => 40, :I => 5, :R => 0], (0.0, 15.0),
                               [:β => 0.5, :γ => 0.2, :N => 45.0])
        sol_t = solve(prob_t, SellkeIndividual(); seed = 1, save_events = true)
        @test_throws ArgumentError sellke_residuals(sol_t)
        @test_throws ArgumentError loglikelihood_sellke_path(sol_t)
    end

    @testset "CRIT-4: Multi-exit & Dirac quantile-carry under carry_autonomous = true" begin
        # 1. Dirac -> Exponential scales by scale(d_new)
        t_car = carry_conditional_residual(Dirac(5.0), Exponential(2.0), 1.0, 5.0)
        @test isapprox(t_car, 1.0 + 2.0 * (-log(0.8)); rtol = 1e-12)

        # 2. Extreme tail inversion in carry_conditional_residual (logccdf < -50)
        t_tail = carry_conditional_residual(Gamma(2.0, 1.0), Gamma(2.0, 2.0), 5.0, 60.0)
        @test isfinite(t_tail) && t_tail > 60.0
        @test isapprox(logccdf(Gamma(2.0, 2.0), t_tail) - logccdf(Gamma(2.0, 2.0), 5.0),
                       logccdf(Gamma(2.0, 1.0), 60.0) - logccdf(Gamma(2.0, 1.0), 5.0); rtol = 1e-5)

        # 3. Multi-exit :markov I -> {R, D}: switching γ from 0.01 to 4.0 shifts exit share to ~4.0/4.2
        sird = @sellke_network begin
            γ, I --> R
            μ, I --> D
        end
        iv_markov = ScheduledIntervention(0.5, [:γ => 4.0, :μ => 0.2]; carry_autonomous = true)
        prob_m = SellkeProblem(sird, [:I => 600, :R => 0, :D => 0], (0.0, 10.0),
                               [:γ => 0.01, :μ => 0.01]; interventions = [iv_markov])
        sol_m = solve(prob_m, SellkeHybrid(); seed = 42)
        @test sol_m[:I][end] == 0
        r_frac = sol_m[:R][end] / (sol_m[:R][end] + sol_m[:D][end])
        @test 0.90 < r_frac < 0.99

        # 4. Multi-exit :competing: initially slow D clock sped up at t=1.0 wins exits
        sird_comp = @sellke_network begin
            ~ Gamma(2.0, 5.0), I --> R
            ~ Gamma(2.0, θ_D), I --> D
        end
        iv_comp = ScheduledIntervention(1.0, [:θ_D => 0.2]; carry_autonomous = true)
        prob_c = SellkeProblem(sird_comp, [:I => 400, :R => 0, :D => 0], (0.0, 20.0),
                               [:θ_D => 20.0]; interventions = [iv_comp])
        sol_c = solve(prob_c, SellkeHybrid(); seed = 7)
        @test sol_c[:D][end] > 0.75 * 400

        # 5. Zeroed exit dropped cleanly at intervention
        iv_zero = ScheduledIntervention(0.5, [:γ => 0.0, :μ => 2.0]; carry_autonomous = true)
        prob_z = SellkeProblem(sird, [:I => 200, :R => 0, :D => 0], (0.0, 10.0),
                               [:γ => 0.01, :μ => 0.01]; interventions = [iv_zero])
        sol_z = solve(prob_z, SellkeHybrid(); seed = 11, save_events = true)
        r_after = count(k -> sol_z.events.times[k] > 0.5 + 1e-12 &&
                             sol_z.report.structural.reaction_dests[sol_z.events.reaction_ids[k]] == 2,
                        eachindex(sol_z.events.times))
        @test r_after == 0
    end

    @testset "CRIT-5: Zero-to-nonzero parameter activation & mid-run zeroing under [infectivity]" begin
        # 1. Vaccination ν = 0 -> 0.5 at t = 5
        sirv = @sellke_network begin
            β * I / N, S --> I
            ν,         S --> V
            γ,         I --> R
        end
        prog_v = @interventions begin
            start_vax = set_param(:ν, 0.5; at = 5.0)
        end
        prob_v = SellkeProblem(sirv, [:S => 100, :I => 0, :R => 0, :V => 0], (0.0, 15.0),
                               [:β => 0.3, :ν => 0.0, :γ => 0.1, :N => 100.0];
                               interventions = prog_v)
        sol_vh = solve(prob_v, SellkeHybrid(); seed = 1)
        sol_vd = solve(prob_v, SellkeDiscrete(dt = 0.25); seed = 1)
        @test sol_vh[:V][end] > 80
        @test sol_vd[:V][end] > 80

        # 2. Initially absorbing R (ω = 0 -> 0.8 at t = 5) schedules existing R occupants
        sirs = @sellke_network begin
            β * I / N, S --> I
            γ,         I --> R
            ω,         R --> S
        end
        prog_w = @interventions begin
            wane = set_param(:ω, 0.8; at = 5.0)
        end
        prob_w = SellkeProblem(sirs, [:S => 0, :I => 0, :R => 100], (0.0, 15.0),
                               [:β => 0.3, :γ => 0.1, :ω => 0.0, :N => 100.0];
                               interventions = prog_w)
        sol_wh = solve(prob_w, SellkeHybrid(); seed = 2)
        sol_wd = solve(prob_w, SellkeDiscrete(dt = 0.25); seed = 2)
        @test sol_wh[:S][end] > 90
        @test sol_wd[:S][end] > 90

        # 3. Mid-run zeroing under [infectivity = Gamma(2, 0.5)] does not crash
        het_sir = @sellke_network begin
            @species S(t) I(t) [infectivity = Gamma(2.0, 0.5)] R(t)
            β * I / N, S --> I
            γ,         I --> R
        end
        prog_z = @interventions begin
            halt = set_param(:β, 0.0; at = 3.0)
        end
        prob_hz = SellkeProblem(het_sir, [:S => 80, :I => 10, :R => 0], (0.0, 12.0),
                                [:β => 0.4, :γ => 0.2, :N => 90.0];
                                interventions = prog_z)
        sol_hz = solve(prob_hz, SellkeHybrid(); seed = 3)
        @test sol_hz.retcode == SciMLBase.ReturnCode.Success
    end

    @testset "CRIT-6, HIGH-7, MED-1, MED-2, LOW-5: Observation models & exact AD boundaries" begin
        @test_throws ArgumentError DelayedReporting(BinomialReporting(0.5), [0.5, 0.5])
        @test_throws ArgumentError DelayedReporting(PrevalenceSurvey(50), [0.5, 0.5])

        # Auto-flatten nested DelayedReporting
        nested = DelayedReporting(DelayedReporting(PoissonReporting(0.5), [0.5, 0.5]), [0.5, 0.5])
        @test nested.base isa PoissonReporting
        @test isapprox(nested.delay_weights, [0.25, 0.5, 0.25]; atol = 1e-12)

        sir = @sellke_network begin
            β * I / N, S --> I
            γ,         I --> R
        end
        prob = SellkeProblem(sir, [:S => 180, :I => 20, :R => 0], (0.0, 20.0),
                             [:β => 0.5, :γ => 0.15, :N => 200.0])
        sol = solve(prob, SellkeIndividual(); seed = 4, save_events = true)
        times = 0.0:2.0:20.0

        # DelayedReporting observe & observation_loglikelihood coherence
        obs_d = DelayedReporting(PoissonReporting(0.5; background = 1.0), [0.2, 0.5, 0.3])
        rng = Xoshiro(99)
        mean_counts = zeros(length(times) - 1)
        exp_ref = nothing
        for _ in 1:400
            r = observe(obs_d, sol; times = times, species = :S, rng = rng)
            mean_counts .+= r.counts
            exp_ref = r.expected
        end
        mean_counts ./= 400
        @test all(abs.(mean_counts .- exp_ref) .< 1.5)

        # observed_signal + signal-based observation_loglikelihood
        sig = observed_signal(sol, times; species = :S)
        r1 = observe(obs_d, sol; times = times, species = :S, rng = Xoshiro(7))
        @test isapprox(observation_loglikelihood(obs_d, sol, r1.counts; times = times, species = :S),
                       observation_loglikelihood(obs_d, sig, r1.counts); atol = 1e-12)

        # Fractional observations return -Inf (MED-2)
        @test observation_loglikelihood(PoissonReporting(0.5), [10.0], [0.5]) == -Inf
        @test observation_loglikelihood(BinomialReporting(0.5), [10.0], [0.5]) == -Inf
        @test observation_loglikelihood(NegativeBinomialReporting(0.5, 2.0), [10.0], [0.5]) == -Inf

        # Exact boundary AD derivatives at y = 0 (HIGH-7)
        d_bin = observation_loglikelihood(BinomialReporting(_V2Dual(0.0, 1.0)), [10.0], [0])
        @test isapprox(d_bin.value, 0.0; atol = 1e-12)
        @test isapprox(d_bin.d, -10.0; atol = 1e-12)

        d_poi = observation_loglikelihood(PoissonReporting(_V2Dual(0.0, 1.0)), [10.0], [0])
        @test isapprox(d_poi.value, 0.0; atol = 1e-12)
        @test isapprox(d_poi.d, -10.0; atol = 1e-12)

        d_nb = observation_loglikelihood(NegativeBinomialReporting(_V2Dual(0.0, 1.0), 5.0), [10.0], [0])
        @test isapprox(d_nb.value, 0.0; atol = 1e-12)
        @test isapprox(d_nb.d, -10.0; atol = 1e-12)

        # Vector n_tested in PrevalenceSurvey (LOW-5)
        ps_vec = PrevalenceSurvey(fill(40, length(times)); species = :I)
        pr = observe(ps_vec, sol; times = times, rng = Xoshiro(12))
        @test length(pr.counts) == length(times)
        @test isfinite(observation_loglikelihood(ps_vec, sol, pr.counts; times = times))

        # Reaction-pair binning half-open (lo, hi] consistency (MED-2)
        sig_sp = observed_signal(sol, times; species = :S)
        sig_pr = observed_signal(sol, times; species = :S => :I)
        @test sig_sp == sig_pr
    end

    @testset "CRIT-7, CRIT-8, MED-6: LANE_THRESH, [susceptibility] on ThresholdSpec & @flow guards" begin
        @test LANE_THRESH != LANE_DWELL
        @test LANE_CARRY != LANE_DWELL
        @test LANE_THRESH != LANE_CARRY

        # @flow on ∅ --> I rejected at macro expansion
        @test_throws Exception @eval @sellke_network begin
            @flow begin
                W(t) = 0.0 => -W
            end
            1.0 + W, ∅ --> I
        end

        # ThresholdSpec + [susceptibility = Dirac(2.0)] doubles effective hazard (halves threshold)
        t_base = @sellke_network begin
            (β * I / N, ~ Dirac(4.0)), S --> I
            γ,                         I --> R
        end
        t_sus = @sellke_network begin
            @species S(t) [susceptibility = Dirac(2.0)] I(t) R(t)
            (β * I / N, ~ Dirac(4.0)), S --> I
            γ,                         I --> R
        end
        sol_tb = solve(SellkeProblem(t_base, [:S => 1, :I => 1, :R => 0], (0.0, 20.0),
                                     [:β => 1.0, :γ => 0.0, :N => 1.0]),
                       SellkeIndividual(); seed = 1, save_events = true)
        sol_ts = solve(SellkeProblem(t_sus, [:S => 1, :I => 1, :R => 0], (0.0, 20.0),
                                     [:β => 1.0, :γ => 0.0, :N => 1.0]),
                       SellkeIndividual(); seed = 1, save_events = true)
        @test isapprox(sol_tb.events.times[1], 4.0; atol = 1e-9)
        @test isapprox(sol_ts.events.times[1], 2.0; atol = 1e-9)
    end

    @testset "CRIT-9, HIGH-5, HIGH-6, MED-13: stratify & lift_interventions fixes" begin
        # 1. @infectivity kernel preserved with correct key & species
        ren = @sellke_network begin
            @infectivity I(τ) = 2.0 * exp(-τ)
            β * I / N, S --> I
            γ,         I --> R
        end
        ren_s = stratify(ren, :age => [:c, :a]; mixing = [1.0 0.5; 0.5 1.0])
        meta_s = get_sellke_metadata(ren_s)
        @test haskey(meta_s.species_specs, :infectivity_kernel_I_c)
        @test haskey(meta_s.species_specs, :infectivity_kernel_I_a)
        @test meta_s.species_specs[:infectivity_kernel_I_c].species === :I_c
        prob_rs = SellkeProblem(ren_s, [:S_c => 50, :S_a => 50, :I_c => 2, :I_a => 2, :R_c => 0, :R_a => 0],
                                (0.0, 5.0), [:β => 0.5, :γ => 0.2, :N => 104.0])
        sol_rs = solve(prob_rs, SellkeHybrid(); seed = 1)
        @test sol_rs.retcode == SciMLBase.ReturnCode.Success

        # 2. Cross-stratum ThresholdSpec rejected for K > 1
        th_rn = @sellke_network begin
            (β * I / N, ~ Gamma(3.0, 1.0 / 3.0)), S --> I
            γ,                                     I --> R
        end
        @test_throws ArgumentError stratify(th_rn, :age => [:c, :a])

        # 3. Ambiguous frequency-dependent denominator rejected
        fd_rn = @sellke_network begin
            β * I / (S + I + R), S --> I
            γ,                   I --> R
        end
        @test_throws ArgumentError stratify(fd_rn, :age => [:c, :a])

        # 4. Untagged with_sellke PassageSpec + @observables + split_counts = true default
        base_sir = @sellke_network begin
            @observables begin
                I_obs ~ I
            end
            @interventions begin
                vax = transfer_pop(:S => :R, 20; at = 2.0)
            end
            β * I / N, S --> I
            γ,         I --> R
        end
        base_ws = with_sellke(base_sir; exits = [(:I => :R) => Gamma(3.0, 1.0)])
        strat_ws = stratify(base_ws, :age => [:c, :a]; mixing = [1.0 0.2; 0.2 1.0])
        m_ws = get_sellke_metadata(strat_ws)
        @test length([v for v in values(m_ws.reaction_specs) if v isa PassageSpec]) == 2
        # Embedded transfer_pop(20) split into 10 + 10 = 20 total
        @test sum(a.effect.amount for a in m_ws.interventions.atoms) == 20
        prob_sws = SellkeProblem(strat_ws, [:S_c => 50, :S_a => 50, :I_c => 5, :I_a => 5, :R_c => 0, :R_a => 0],
                                 (0.0, 8.0), [:β => 0.3, :γ => 0.2, :N => 110.0])
        sol_sws = solve(prob_sws, SellkeHybrid(); seed = 5)
        @test sol_sws[:I_obs] == Float64.(sol_sws[:I_c] .+ sol_sws[:I_a])

        # 5. lift_interventions rejects mismatched TransferEffect destination arity
        p_tr = InterventionProgram([transfer_pop(:S => :R, 10; at = 1.0)])
        @test_throws ArgumentError lift_interventions(p_tr, Dict(:S => [:S_1, :S_2], :R => [:R_1, :R_2, :R_3]))
    end

    @testset "HIGH-1, HIGH-3, HIGH-4, HIGH-8, HIGH-9, HIGH-10: Cross-cutting fixes" begin
        # HIGH-1: SellkeNetwork evaluates ~ Dist(t) at actual entry time t
        td_net = @sellke_network begin
            β,                     S + I --> 2I
            ~ Dirac(1.0 + 0.5 * t), I --> R
        end
        g = complete_network(5)
        sol_net = solve(SellkeProblem(td_net, [:S => 4, :I => 1, :R => 0], (2.0, 20.0), [:β => 0.5]),
                        SellkeNetwork(g); seed = 1, save_events = true)
        # Founder at t0 = 2.0 has dwell 1 + 0.5*2 = 2.0 -> exits at t = 4.0 (not 3.0)
        rec_times = [sol_net.events.times[k] for k in eachindex(sol_net.events.times)
                     if sol_net.report.structural.reaction_sources[sol_net.events.reaction_ids[k]] == 2]
        @test any(t -> isapprox(t, 4.0; atol = 1e-9), rec_times)

        # HIGH-3: with_sellke preserves metadata fields & time_dependent
        rich = @sellke_network begin
            @description "Rich model"
            @parameters β [bounds = (0.0, 2.0)] γ
            β * I, S --> I
            γ,     I --> R
        end
        rich2 = with_sellke(rich; exits = [(:I => :R) => Gamma(2.0, 1.0)])
        m2 = get_sellke_metadata(rich2)
        @test m2.description == "Rich model"
        @test haskey(m2.param_bounds, :β)

        # HIGH-4: ThresholdSpec surrogate scales rate by 1 / mean(M)
        th_sir = @sellke_network begin
            (β * I / N, ~ Gamma(2.0, 2.0)), S --> I   # mean threshold = 4.0
            γ,                              I --> R
        end
        prob_th = SellkeProblem(th_sir, [:S => 90, :I => 10, :R => 0], (0.0, 5.0),
                                [:β => 0.8, :γ => 0.2, :N => 100.0])
        ode_th = ODEProblem(prob_th; approximate = :markov_surrogate)
        du_th = zeros(3)
        ode_th.f(du_th, [90.0, 10.0, 0.0], ode_th.p, 0.0)
        # Rate should be (0.8 / 4.0) * 90 * 10 / 100 = 1.8 (not 7.2!)
        @test isapprox(du_th[1], -1.8; rtol = 1e-10)

        # HIGH-8: t0 != 0.0 founder dwell in SellkeIndividual, SellkeHybrid, SellkeDiscrete
        td_sir = @sellke_network begin
            ~ Dirac(1.0 + 0.1 * t), I --> R
        end
        prob_t10 = SellkeProblem(td_sir, [:I => 1, :R => 0], (10.0, 20.0), Pair{Symbol, Float64}[])
        for alg in (SellkeIndividual(), SellkeHybrid(), SellkeDiscrete(dt = 0.1))
            s = solve(prob_t10, alg; seed = 1)
            idx_rec = findfirst(==(1), s[:R])
            @test idx_rec !== nothing
            @test isapprox(s.t[idx_rec], 12.0; atol = 0.15)
        end

        # HIGH-9 & LOW-3: weibull_mean_cv AD & small cv = 1e-6
        d_w = weibull_mean_cv(_V2Dual(5.0, 1.0), 0.3)
        eps_fd = 1e-6
        w_p = weibull_mean_cv(5.0 + eps_fd, 0.3)
        w_m = weibull_mean_cv(5.0 - eps_fd, 0.3)
        @test isapprox(Distributions.scale(d_w).d, (Distributions.scale(w_p) - Distributions.scale(w_m)) / (2 * eps_fd); rtol = 1e-6)
        w_tiny = weibull_mean_cv(5.0, 1e-6)
        @test isapprox(mean(w_tiny), 5.0; rtol = 1e-4)

        # HIGH-10 & LOW-2: Bimolecular threshold + nested @for + E[i+1] + if filter
        bi_th = @sellke_network begin
            (β / N, ~ Gamma(3.0, 1.0 / 3.0)), S + I --> 2I
            γ,                                I --> R
        end
        sol_bi = solve(SellkeProblem(bi_th, [:S => 40, :I => 5, :R => 0], (0.0, 10.0),
                                     [:β => 0.6, :γ => 0.2, :N => 45.0]),
                       SellkeIndividual(); seed = 1)
        @test sol_bi.retcode == SciMLBase.ReturnCode.Success

        nested_for = @sellke_network begin
            @for i in 1:2 begin
                @for j in 1:2 begin
                    if i != j
                        m[i, j], I[i] --> I[j]
                    end
                end
            end
        end
        ad_nf = adapt_reaction_system(nested_for)
        @test length(ad_nf.reactions) == 2
        @test :m_1_2 in ad_nf.parameter_names && :m_2_1 in ad_nf.parameter_names
        @test !(:m_1_1 in ad_nf.parameter_names)

        chain_for = @sellke_network begin
            @for i in 1:2 begin
                σ, E[i] --> E[i + 1]
            end
        end
        ad_cf = adapt_reaction_system(chain_for)
        @test Set(ad_cf.species_names) == Set([:E_1, :E_2, :E_3])
    end

    @testset "MED-3, MED-4, MED-7, MED-8, MED-9, MED-10, MED-11, LOW-1: Hygiene & edge cases" begin
        # MED-3 & LOW-1: Floor > Cap conflict, duplicate ID, compose_interventions mismatch, empty & policy macro
        @test_throws InterventionConflictError InterventionProgram([
            floor_param(:β, 0.8; during = (0.0, 10.0)),
            cap_param(:β, 0.4; during = (5.0, 15.0)),
        ])
        @test_throws ArgumentError InterventionProgram([
            scale_param(:β, 0.5; during = (0.0, 5.0), id = :dup),
            scale_param(:β, 0.8; during = (6.0, 10.0), id = :dup),
        ])
        p_alg = InterventionProgram([scale_param(:β, 0.5; during = (0.0, 5.0))]; conflict_policy = :algebra)
        p_lw  = InterventionProgram([set_param(:β, 0.2; during = (0.0, 5.0))]; conflict_policy = :latest_wins)
        @test_throws ArgumentError compose_interventions(p_alg, p_lw)
        @test compose_interventions(p_alg, p_lw; conflict_policy = :latest_wins).conflict_policy === :latest_wins

        p_empty = @interventions begin end
        @test isempty(p_empty.atoms)
        p_pol = @interventions :latest_wins begin
            a = set_param(:β, 0.3; during = (1.0, 5.0))
            b = set_param(:β, 0.1; during = (2.0, 4.0))
        end
        @test p_pol.conflict_policy === :latest_wins

        # MED-4: StatePulse at t < t0 ignored; StatePulse at t == t0 executes
        sir = @sellke_network begin
            β * I / N, S --> I
            γ,         I --> R
        end
        prog_t0 = @interventions begin
            past = pulse_pop(:I, 50; at = 1.0)
            now  = pulse_pop(:I, 5; at = 5.0)
        end
        sol_t0 = solve(SellkeProblem(sir, [:S => 50, :I => 0, :R => 0], (5.0, 10.0),
                                     [:β => 0.0, :γ => 0.0, :N => 50.0];
                                     interventions = prog_t0),
                       SellkeHybrid(); seed = 1)
        @test sol_t0[:I][end] == 5

        # MED-7: loglikelihood_sellke_path with with_sellke BranchSpec & saveat
        br_base = @sellke_network begin
            γ_r, I --> R
            γ_d, I --> D
        end
        br_ws = with_sellke(br_base; branches = BranchSpec(
            :I, [:br1, :br2], [:R, :D], [0.7, 0.3], [Gamma(2.0, 1.0), Gamma(3.0, 1.0)], Symbol[], ""
        ))
        sol_br = solve(SellkeProblem(br_ws, [:I => 10, :R => 0, :D => 0], (0.0, 1.0), [:γ_r => 0.5, :γ_d => 0.5]),
                       SellkeIndividual(); seed = 1, save_events = true, saveat = 0.0:0.5:1.0)
        ll_br = loglikelihood_sellke_path(sol_br)
        @test isfinite(ll_br)

        # MED-8: AnalyticInversion rejects parameter interventions
        ai = AnalyticInversion((u, g, t0, t1) -> 0.1 * (t1 - t0))
        iv_p = ScheduledIntervention(2.0, [:β => 0.1])
        @test_throws ArgumentError solve(SellkeProblem(sir, [:S => 20, :I => 2, :R => 0], (0.0, 5.0),
                                                       [:β => 0.3, :γ => 0.1, :N => 22.0];
                                                       interventions = [iv_p]),
                                         SellkeHybrid(ai))

        # MED-9: @flow saveat accuracy without discrete jumps
        pure_flow = @sellke_network begin
            @flow begin
                W(t) = 1.0 => -0.5 * W
            end
            β * I / N, S --> I
            γ,         I --> R
        end
        sol_pf = solve(SellkeProblem(pure_flow, [:S => 50, :I => 0, :R => 0], (0.0, 4.0),
                                     [:β => 0.3, :γ => 0.1, :N => 50.0]),
                       SellkeHybrid(); saveat = 0.0:1.0:4.0)
        @test all(isapprox.(sol_pf[:W], exp.(-0.5 .* collect(0.0:1.0:4.0)); rtol = 1e-4))

        # MED-10: Comma-separated @parameters bounds & invalid bounds rejection
        comma_rn = @sellke_network begin
            @parameters β [bounds = (0.0, 2.0)], γ [bounds = (0.0, 1.0)]
            β * I, S --> I
            γ,     I --> R
        end
        cm = get_sellke_metadata(comma_rn)
        @test cm.param_bounds[:β] == (0.0, 2.0)
        @test cm.param_bounds[:γ] == (0.0, 1.0)
        @test_throws Exception @eval @sellke_network begin
            @parameters β [bounds = (2.0, 1.0)]
            β, S --> I
        end

        # MED-11: sellke_extend rejects conflicting bounds and composes interventions
        nc_a = @network_component nc_a begin
            β, S --> I
        end
        nc_b = @network_component nc_b begin
            γ, I --> R
        end
        iv_a = @interventions begin
            a1 = scale_param(:β, 0.5; during = (1.0, 5.0))
        end
        iv_c = @interventions begin
            a2 = scale_param(:β, 0.8; during = (1.0, 5.0))
        end
        rn_a = set_sellke_metadata(nc_a, SellkeSystemMetadata(param_bounds = Dict(:β => (0.0, 2.0)), interventions = iv_a))
        rn_b = set_sellke_metadata(nc_b, SellkeSystemMetadata(param_bounds = Dict(:β => (0.0, 1.0))))
        @test_throws ArgumentError sellke_extend(rn_a, rn_b)
        rn_c = set_sellke_metadata(nc_b, SellkeSystemMetadata(param_bounds = Dict(:β => (0.0, 2.0)), interventions = iv_c))
        rn_ac = sellke_extend(rn_a, rn_c)
        @test length(get_sellke_metadata(rn_ac).interventions.atoms) == 2
    end

end
