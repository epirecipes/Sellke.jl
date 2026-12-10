# ===========================================================================
# Canonical T1–T20 Classification Corpus (Distinct T7a / T7b) + Adversarial Fixtures
# Matches lab/wiki/roadmap/verification-matrix.md (ADR-008)
# ===========================================================================

using Catalyst

struct ModelFixture
    id::Symbol
    description::String
    rn::ReactionSystem
    p::Vector{Pair{Symbol, Float64}}
    u0::Vector{Pair{Symbol, Int}}
    expected_level::Symbol
    expected_classic::Bool
    reason_substrings::Vector{String}  # substrings that MUST appear in report.reasons
end

function build_t1_t20_fixtures()
    fixtures = ModelFixture[]

    # T1: SIR density-dependent -> L1
    push!(fixtures, ModelFixture(
        :T1, "SIR density-dependent",
        (@reaction_network begin
            β, S + I --> 2I
            γ, I --> R
        end),
        [:β => 0.003, :γ => 0.1],
        [:S => 90, :I => 10, :R => 0],
        :final_size, true, String[],
    ))

    # T2: SIR frequency-dependent -> L1
    push!(fixtures, ModelFixture(
        :T2, "SIR frequency-dependent",
        (@reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end),
        [:β => 0.3, :γ => 0.1, :N => 100.0],
        [:S => 90, :I => 10, :R => 0],
        :final_size, true, String[],
    ))

    # T3: Custom rate linear in I (not mass action, still linear) -> L1
    push!(fixtures, ModelFixture(
        :T3, "Custom linear rate (not mass action)",
        (@reaction_network begin
            β * I / N, S --> I
            γ, I --> R
        end),
        [:β => 0.3, :γ => 0.1, :N => 100.0],
        [:S => 90, :I => 10, :R => 0],
        :final_size, true, String[],
    ))

    # T4: SEIR with Erlang(2) infectious period -> L1
    push!(fixtures, ModelFixture(
        :T4, "SEIR with Erlang(2) infectious period",
        (@reaction_network begin
            β / N, S + I1 --> E + I1
            β / N, S + I2 --> E + I2
            σ, E --> I1
            2γ, I1 --> I2
            2γ, I2 --> R
        end),
        [:β => 0.4, :σ => 0.5, :γ => 0.2, :N => 100.0],
        [:S => 95, :E => 0, :I1 => 5, :I2 => 0, :R => 0],
        :final_size, true, String[],
    ))

    # T5: Infectious latent stage -> L1
    push!(fixtures, ModelFixture(
        :T5, "Infectious latent stage",
        (@reaction_network begin
            βE / N, S + E --> 2E
            βI / N, S + I --> E + I
            σ, E --> I
            γ, I --> R
        end),
        [:βE => 0.1, :βI => 0.4, :σ => 0.5, :γ => 0.2, :N => 100.0],
        [:S => 95, :E => 5, :I => 0, :R => 0],
        :final_size, true, String[],
    ))

    # T6: Asymptomatic/symptomatic split after latency -> L1
    push!(fixtures, ModelFixture(
        :T6, "Asymptomatic/symptomatic split after latency",
        (@reaction_network begin
            κ * β / N, S + Ia --> E + Ia
            β / N, S + Is --> E + Is
            p * σ, E --> Ia
            (1 - p) * σ, E --> Is
            γ, Ia --> R
            γ, Is --> R
        end),
        [:β => 0.4, :κ => 0.5, :p => 0.3, :σ => 0.5, :γ => 0.2, :N => 100.0],
        [:S => 95, :E => 0, :Ia => 2, :Is => 3, :R => 0],
        :final_size, true, String[],
    ))

    # T7a: Split at infection, independent of infector -> L1 (rank 1 K_S)
    push!(fixtures, ModelFixture(
        :T7a, "Split at infection, independent of infector (rank 1)",
        (@reaction_network begin
            p * β / N, S + I --> A + I
            (1 - p) * β / N, S + I --> 2I
            p * κ * β / N, S + A --> 2A
            (1 - p) * κ * β / N, S + A --> I + A
            γ, I --> R
            γ, A --> R
        end),
        [:β => 0.4, :κ => 0.5, :p => 0.4, :γ => 0.2, :N => 100.0],
        [:S => 95, :I => 3, :A => 2, :R => 0],
        :final_size, true, String[],
    ))

    # T7b: Split at infection, dependent on infector -> L2 (L1.5 fails: rank 2)
    push!(fixtures, ModelFixture(
        :T7b, "Split at infection, dependent on infector (rank 2)",
        (@reaction_network begin
            p * β / N, S + I --> A + I
            (1 - p) * β / N, S + I --> 2I
            κ * β / N, S + A --> 2A
            γ, I --> R
            γ, A --> R
        end),
        [:β => 0.4, :κ => 0.5, :p => 0.4, :γ => 0.2, :N => 100.0],
        [:S => 95, :I => 3, :A => 2, :R => 0],
        :trajectory, true, ["L1.5"],
    ))

    # T8: Two age classes with WAIFW mixing matrix -> L1
    push!(fixtures, ModelFixture(
        :T8, "Two age classes with WAIFW mixing",
        (@reaction_network begin
            β11 / N, S1 + I1 --> 2I1
            β12 / N, S1 + I2 --> I1 + I2
            β21 / N, S2 + I1 --> I2 + I1
            β22 / N, S2 + I2 --> 2I2
            γ, I1 --> R1
            γ, I2 --> R2
        end),
        [:β11 => 0.4, :β12 => 0.2, :β21 => 0.15, :β22 => 0.35, :γ => 0.2, :N => 100.0],
        [:S1 => 48, :I1 => 2, :R1 => 0, :S2 => 48, :I2 => 2, :R2 => 0],
        :final_size, true, String[],
    ))

    # T9: Closed host-vector with infected-vector death (sink exit!) -> L1
    push!(fixtures, ModelFixture(
        :T9, "Closed host-vector with infected-vector death",
        (@reaction_network begin
            βhv / Nh, Sh + Iv --> Ih + Iv
            βvh / Nh, Sv + Ih --> Iv + Ih
            γ, Ih --> Rh
            μ, Iv --> ∅
        end),
        [:βhv => 0.3, :βvh => 0.4, :Nh => 50.0, :γ => 0.15, :μ => 0.2],
        [:Sh => 48, :Ih => 2, :Rh => 0, :Sv => 100, :Iv => 5],
        :final_size, true, String[],
    ))

    # T10: SIRS -> L2 (L1.3 fails: re-entry)
    push!(fixtures, ModelFixture(
        :T10, "SIRS with waning immunity",
        (@reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            ω, R --> S
        end),
        [:β => 0.4, :γ => 0.2, :ω => 0.05, :N => 100.0],
        [:S => 90, :I => 10, :R => 0],
        :trajectory, true, ["L1.3"],
    ))

    # T11: Seasonal forcing (classify-only at M1; simulated at M3) -> L2 (L1.4 t-dep)
    push!(fixtures, ModelFixture(
        :T11, "Seasonal forcing",
        (@reaction_network begin
            β * (1 + ε * cos(ν * t)) / N, S + I --> 2I
            γ, I --> R
        end),
        [:β => 0.4, :ε => 0.2, :ν => 0.1, :γ => 0.2, :N => 100.0],
        [:S => 90, :I => 10, :R => 0],
        :trajectory, true, ["L1.4", "time"],
    ))

    # T12: Saturating incidence -> L2 (L1.4 nonlinear in I)
    push!(fixtures, ModelFixture(
        :T12, "Saturating incidence",
        (@reaction_network begin
            β * I / (1 + α * I), S --> I
            γ, I --> R
        end),
        [:β => 0.05, :α => 0.1, :γ => 0.2],
        [:S => 90, :I => 10, :R => 0],
        :trajectory, true, ["L1.4"],
    ))

    # T13: Competing vaccination -> L2 (L1.1/L1.4 spontaneous exit from D)
    push!(fixtures, ModelFixture(
        :T13, "Competing vaccination",
        (@reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
            ν, S --> V
        end),
        [:β => 0.4, :γ => 0.2, :ν => 0.05, :N => 100.0],
        [:S => 90, :I => 10, :R => 0, :V => 0],
        :trajectory, true, ["L1.1/L1.4"],
    ))

    # T14: Births and deaths with dynamic frequency dependence -> L2, classic=false (h_S = β*I/(S+I+R) depends on S ∈ D)
    push!(fixtures, ModelFixture(
        :T14, "Births and deaths with frequency dependence",
        (@reaction_network begin
            μ * (S + I + R), ∅ --> S
            β / (S + I + R), S + I --> 2I
            γ, I --> R
            μ, S --> ∅
            μ, I --> ∅
            μ, R --> ∅
        end),
        [:β => 0.4, :γ => 0.2, :μ => 0.01],
        [:S => 90, :I => 10, :R => 0],
        :trajectory, false, ["L1.1"],
    ))

    # T15: Two strains with strain-specific latent compartments -> L2 (L1.5 rank 2)
    push!(fixtures, ModelFixture(
        :T15, "Two strains with strain-specific latent compartments",
        (@reaction_network begin
            β1 / N, S + I1 --> E1 + I1
            β2 / N, S + I2 --> E2 + I2
            σ, E1 --> I1
            σ, E2 --> I2
            γ, I1 --> R
            γ, I2 --> R
        end),
        [:β1 => 0.4, :β2 => 0.3, :σ => 0.5, :γ => 0.2, :N => 100.0],
        [:S => 90, :E1 => 0, :E2 => 0, :I1 => 5, :I2 => 5, :R => 0],
        :trajectory, true, ["L1.5"],
    ))

    # T16: Treatment capacity -> L2, classic=false
    push!(fixtures, ModelFixture(
        :T16, "Treatment capacity (state-dependent recovery)",
        (@reaction_network begin
            β / N, S + I --> 2I
            γ * K / (K + I), I --> R
        end),
        [:β => 0.4, :γ => 0.2, :K => 10.0, :N => 100.0],
        [:S => 90, :I => 10, :R => 0],
        :trajectory, false, ["L1.4"],
    ))

    # T17: Pair formation -> :rtc under :counts, :unsupported under :labelled
    push!(fixtures, ModelFixture(
        :T17, "Pair formation (multi-individual consumption)",
        (@reaction_network begin
            κ, S + I --> P
        end),
        [:κ => 0.05],
        [:S => 10, :I => 10, :P => 0],
        :rtc, false, ["L2.1"],
    ))

    # T18: Dimerisation -> :rtc under :counts, :unsupported under :labelled
    push!(fixtures, ModelFixture(
        :T18, "Dimerisation (2X --> Y)",
        (@reaction_network begin
            k, 2X --> Y
        end),
        [:k => 0.05],
        [:X => 20, :Y => 0],
        :rtc, false, ["L2.1"],
    ))

    # T19: Environmental shedding (base classifier -> :trajectory due to entry)
    push!(fixtures, ModelFixture(
        :T19, "Environmental shedding (base classifier)",
        (@reaction_network begin
            ξ, I --> I + W
            δ, W --> ∅
            β, S + W --> I + W
            γ, I --> R
        end),
        [:ξ => 1.0, :δ => 0.5, :β => 0.01, :γ => 0.2],
        [:S => 90, :I => 10, :W => 0, :R => 0],
        :trajectory, true, ["L1.1"],
    ))

    # T20: Absorbing infectious compartment -> L2 (L1.7 closed SCC)
    push!(fixtures, ModelFixture(
        :T20, "Absorbing infectious compartment (infinite pressure)",
        (@reaction_network begin
            β / N, S + I --> 2I
        end),
        [:β => 0.4, :N => 100.0],
        [:S => 90, :I => 10],
        :trajectory, true, ["L1.7"],
    ))

    return fixtures
end
