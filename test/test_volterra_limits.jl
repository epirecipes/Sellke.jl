using Test
using Catalyst
using Distributions
using SciMLBase
using Statistics
using Sellke

@testset "Pillar 4: Non-Markovian Volterra FLLN & Stochastic Volterra FCLT" begin

    # 1. Markovian SIR: to_volterra_flln matches exact ODE to high accuracy & conserves mass!
    sir = @reaction_network begin
        β / (S + I + R), S + I --> 2I
        γ, I --> R
    end
    N = 1000
    prob_sir = SellkeProblem(sir, [:S => N - 20, :I => 20, :R => 0], (0.0, 80.0),
                             [:β => 0.35, :γ => 0.14])
    @test can_convert_volterra(prob_sir)
    flln_sir = to_volterra_flln(prob_sir; dt = 0.05)
    @test flln_sir isa VolterraFLLNSolution
    totals = flln_sir[:S] .+ flln_sir[:I] .+ flln_sir[:R]
    @test maximum(abs.(totals .- N)) < 1e-9

    ode = laplace_sellke_ode(HomogeneousSusceptibility(), 0.35, 0.14, (0.0, 80.0);
                             S0 = (N - 20) / N, I0 = 20 / N, dt = 0.05)
    @test maximum(abs.(flln_sir[:S] ./ N .- ode.S)) < 3e-3
    @test maximum(abs.(flln_sir[:I] ./ N .- ode.I)) < 3e-3

    # 2. Multi-compartment non-Markovian Gamma SEIR + @branch: exact mass conservation & ensemble match!
    seir_br = @sellke_network begin
        β_a / (S + E + Ia + Is + R), S + Ia --> E + Ia
        β_s / (S + E + Ia + Is + R), S + Is --> E + Is
        @branch E begin
            p_a,     ~ Gamma(3.0, 1.0), E --> Ia
            1 - p_a, ~ Gamma(3.0, 1.0), E --> Is
        end
        (~ Gamma(4.0, 1.25)),  Ia --> R
        (~ Weibull(2.0, 6.0)), Is --> R
    end
    prob_seir = SellkeProblem(seir_br, [:S => 960, :E => 0, :Ia => 20, :Is => 20, :R => 0],
                              (0.0, 90.0), [:β_a => 0.20, :β_s => 0.45, :p_a => 0.4])
    @test can_convert_volterra(prob_seir)
    flln_seir = to_volterra_flln(prob_seir; dt = 0.2)
    tot_seir = flln_seir[:S] .+ flln_seir[:E] .+ flln_seir[:Ia] .+ flln_seir[:Is] .+ flln_seir[:R]
    @test maximum(abs.(tot_seir .- 1000.0)) < 1e-8

    # Compare against stochastic SellkeIndividual ensemble (N = 1000)
    ens_S = [solve(prob_seir, SellkeIndividual(); seed = 10, replicate = r)[:S][end] for r in 1:30]
    @test abs(mean(ens_S) - flln_seir[:S][end]) / 1000.0 < 0.03

    # 3. Non-Markovian @infectivity kernel FLLN matches stochastic SellkeHybrid ensemble!
    ren_sir = @sellke_network begin
        @parameters β N_tot
        β / N_tot, S + I --> 2I
        (~ Gamma(4.0, 1.25)), I --> R
        @infectivity I(τ) = 2.0 * (τ / 4.0) * exp(1.0 - τ / 4.0)
    end
    prob_ren = SellkeProblem(ren_sir, [:S => 480, :I => 20, :R => 0], (0.0, 60.0),
                             [:β => 0.25, :N_tot => 500.0])
    @test can_convert_volterra(prob_ren)
    flln_ren = to_volterra_flln(prob_ren; dt = 0.2)
    @test maximum(abs.(flln_ren[:S] .+ flln_ren[:I] .+ flln_ren[:R] .- 500.0)) < 1e-8
    @test flln_ren[:S][end] < 350.0  # outbreak takes off

    # 4. Stochastic Volterra FCLT matches SellkeIndividual empirical fluctuations (Dirac & Gamma)!
    sir_dirac = @sellke_network begin
        β / (S + I + R), S + I --> 2I
        (~ Dirac(5.0)), I --> R
    end
    prob_dir = SellkeProblem(sir_dirac, [:S => 960, :I => 40, :R => 0], (0.0, 60.0),
                             [:β => 0.45])
    fclt_dir = to_volterra_fclt(prob_dir; dt = 0.5, n_paths = 250, seed = 7)
    @test fclt_dir isa VolterraFCLTSolution
    # Mean of FCLT paths matches deterministic FLLN closely
    @test maximum(abs.(fclt_dir[:S].mean .- fclt_dir.flln[:S])) < 15.0
    @test all(fclt_dir[:I].sd .>= 0.0)
    @test maximum(fclt_dir[:I].sd) > 2.0

    # Compare FCLT SD at t = 15 & t = 60 against direct SellkeOrderStat ensemble!
    t_check = 15.0
    ti_c = argmin(abs.(fclt_dir.t .- t_check))
    sim_I15 = [solve(prob_dir, SellkeOrderStat(); seed = 21, replicate = r)(t_check)[2] for r in 1:150]
    sim_S60 = [solve(prob_dir, SellkeOrderStat(); seed = 21, replicate = r)[:S][end] for r in 1:150]
    @test abs(mean(sim_I15) - fclt_dir[:I].mean[ti_c]) / 1000.0 < 0.03
    @test abs(mean(sim_S60) - fclt_dir[:S].mean[end]) / 1000.0 < 0.03
    # FCLT SD is within a reasonable factor of the empirical stochastic SD
    @test 0.5 < (fclt_dir[:S].sd[end] / std(sim_S60)) < 2.0

    # Multi-stage Gamma SEIR FCLT runs cleanly and preserves exact zero-sum mass fluctuations!
    fclt_seir = to_volterra_fclt(prob_seir; dt = 0.5, n_paths = 100, seed = 13)
    path1_tot = vec(sum(fclt_seir.paths[:, :, 1]; dims = 2))
    @test maximum(abs.(path1_tot .- 1000.0)) < 1e-7

    io = IOBuffer(); show(io, flln_sir); show(io, fclt_dir)
    s_io = String(take!(io))
    @test occursin("VolterraFLLNSolution", s_io) && occursin("VolterraFCLTSolution", s_io)
end
