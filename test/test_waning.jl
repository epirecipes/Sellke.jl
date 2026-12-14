using Test
using Catalyst
using Distributions
using SciMLBase
using Statistics
using Sellke

@testset "Pillar 1: Continuous Waning Immunity (@susceptibility & SellkeWaning)" begin
    # 1. Waning curves & exact integrals
    ew = ExponentialWaning(0.05; max_sus = 0.8)
    @test ew(0.0) == 0.0
    @test isapprox(ew(20.0), 0.8 * (1 - exp(-1.0)); atol = 1e-14)
    @test isapprox(Sellke._waning_interval_integral(ew, 0.0, 10.0),
                   0.8 * (10.0 - (1 - exp(-0.5)) / 0.05); atol = 1e-12)

    hw = HillWaning(30.0, 3.0; max_sus = 1.0)
    @test hw(0.0) == 0.0
    @test isapprox(hw(30.0), 0.5; atol = 1e-14)
    @test hw(1000.0) > 0.99

    dw = DelayedExponentialWaning(15.0, 0.1; max_sus = 0.9)
    @test dw(10.0) == 0.0
    @test dw(15.0) == 0.0
    @test isapprox(dw(25.0), 0.9 * (1 - exp(-1.0)); atol = 1e-14)

    # 2. Exact endemic equilibrium (Forien, Pang, Pardoux & Zotsa-Ngoufack 2025)
    # Check against standard Markovian SIRS (immediate discrete jump R -> S at rate ω):
    # Wait: continuous waning σ(a) = 1 - exp(-ω a) has slightly slower reinfection than
    # immediate jump R -> S at rate ω (which has mean wait 1/ω + 1/λ), and strictly positive I* for R0 > 1.
    eq_sub = waning_endemic_equilibrium(0.10, Exponential(5.0), ExponentialWaning(0.05))
    @test !eq_sub.endemic
    @test eq_sub.I_star == 0.0

    # Partial permanent immunity: max_sus = 0.3, R0 = 2.5 => R0_reinf = 0.75 <= 1 => no endemic equilibrium!
    eq_perm = waning_endemic_equilibrium(0.50, Exponential(5.0), ExponentialWaning(0.05; max_sus = 0.3))
    @test eq_perm.R0 == 2.5
    @test isapprox(eq_perm.R0_reinf, 0.75; atol = 1e-12)
    @test !eq_perm.endemic

    # Endemic regime: β = 0.5, mean dwell = 5.0 (R0 = 2.5), ω = 0.05
    eq_end = waning_endemic_equilibrium(0.50, Gamma(4.0, 1.25), ExponentialWaning(0.05))
    @test eq_end.endemic
    @test 0.0 < eq_end.I_star < 1.0
    @test isapprox(eq_end.I_star + eq_end.R_star, 1.0; atol = 1e-12)
    @test isapprox(eq_end.S_eff_star, 1.0 / 2.5; atol = 1e-12)

    # 3. FLLN PDE/Volterra solver conserves mass to machine precision & converges to endemic equilibrium!
    flln = waning_flln(0.50, Gamma(4.0, 1.25), ExponentialWaning(0.05), (0.0, 400.0);
                       S0 = 0.98, I0 = 0.02, dt = 0.25)
    totals = flln.S_naive .+ flln.I .+ flln.R_waning
    @test maximum(abs.(totals .- 1.0)) < 1e-11
    # Endemic prevalence & effective susceptibility converge closely to exact equilibrium
    @test abs(flln.I[end] - eq_end.I_star) < 5e-3
    @test abs(flln.S_eff[end] - eq_end.S_eff_star) < 1e-2

    # 4. Individual-based SellkeWaning simulation matches FLLN & endemic equilibrium!
    sol_w1 = simulate_waning(480, 20, 0.50, Gamma(4.0, 1.25), ExponentialWaning(0.05),
                             (0.0, 250.0); dt_max = 0.5, saveat = 1.0, noise = SellkeNoise(11, 1))
    sol_w2 = simulate_waning(480, 20, 0.50, Gamma(4.0, 1.25), ExponentialWaning(0.05),
                             (0.0, 250.0); dt_max = 0.5, saveat = 1.0, noise = SellkeNoise(11, 1))
    @test sol_w1.I == sol_w2.I
    @test sol_w1.total_reinfections > 0
    @test all(sol_w1.S_naive[k] + sol_w1.I[k] + sol_w1.R_waning[k] == 500 for k in eachindex(sol_w1.t))
    # Late-time average I/N tracks exact endemic equilibrium I*
    late_I = mean(sol_w1.I[150:end]) / 500.0
    @test abs(late_I - eq_end.I_star) < 0.04

    # Repeat-infection immune boosting reduces reinfections strictly under shared SellkeNoise!
    sol_boost = simulate_waning(480, 20, 0.50, Gamma(4.0, 1.25), ExponentialWaning(0.05),
                                (0.0, 200.0); dt_max = 0.5, boost_factor = 0.4,
                                noise = SellkeNoise(11, 1))
    sol_nobst = simulate_waning(480, 20, 0.50, Gamma(4.0, 1.25), ExponentialWaning(0.05),
                                (0.0, 200.0); dt_max = 0.5, boost_factor = 1.0,
                                noise = SellkeNoise(11, 1))
    @test sol_boost.total_reinfections < sol_nobst.total_reinfections

    # Stochastic per-individual waning rates + age-of-infection infectivity kernel
    sol_stoch_w = simulate_waning(200, 10, 0.45, Weibull(2.0, 5.0), HillWaning(25.0, 3.0),
                                  (0.0, 120.0); dt_max = 0.5,
                                  waning_rate_dist = Gamma(2.0, 0.5),
                                  infectivity = a -> 1.5 * exp(-0.15 * a),
                                  noise = SellkeNoise(7, 1))
    @test sol_stoch_w.retcode == SciMLBase.ReturnCode.Success
    @test sol_stoch_w.total_infections >= 10

    # 5. @susceptibility R(a) = ... inside @sellke_network + solve(prob, SellkeWaning())
    waning_rn = @sellke_network begin
        @parameters β γ ω
        β / (S + I + R), S + I --> 2I
        (~ Gamma(3.0, 1.0 / (3.0 * γ))), I --> R
        @susceptibility R(a) = 1 - exp(-ω * a)
    end
    prob_w = SellkeProblem(waning_rn, [:S => 280, :I => 20, :R => 0], (0.0, 150.0),
                           [:β => 0.45, :γ => 0.20, :ω => 0.05])
    sol_dsl = solve(prob_w, SellkeWaning(; dt_max = 0.5); seed = 21, saveat = 1.0)
    @test sol_dsl isa WaningSellkeSolution
    @test sol_dsl.retcode == SciMLBase.ReturnCode.Success
    @test sol_dsl.total_reinfections > 0
    @test all(sol_dsl.S_naive[k] + sol_dsl.I[k] + sol_dsl.R_waning[k] == 300 for k in eachindex(sol_dsl.t))

    # Pretty print check
    io = IOBuffer()
    show(io, sol_dsl)
    @test occursin("WaningSellkeSolution", String(take!(io)))
end
