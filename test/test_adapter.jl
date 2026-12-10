using Test
using Catalyst
using ModelingToolkitBase
using JumpProcesses
using Sellke

"""
Evaluate the exact runtime propensities and net updates produced by Catalyst's own
`JumpProblem` at state `u` and time `t` (independent reference oracle for M0 parity).
"""
function catalyst_jump_reference(rn::ReactionSystem, u0_map, p_map, u_test::Vector{Int}, t::Float64 = 0.0)
    jprob = JumpProblem(rn, u0_map, (0.0, 1.0), p_map)
    agg = jprob.discrete_jump_aggregation
    rates = Float64[]
    nets  = Vector{Vector{Pair{Int, Int}}}()

    # 1. Mass-action jumps
    if hasproperty(agg, :ma_jumps) && agg.ma_jumps !== nothing
        maj = agg.ma_jumps
        n_ma = JumpProcesses.get_num_majumps(maj)
        scaled = maj.scaled_rates
        if scaled === nothing
            scaled = Vector{Float64}(undef, n_ma)
            maj.param_mapper(scaled, maj, jprob.prob.p)
        end
        for i in 1:n_ma
            push!(rates, Float64(JumpProcesses.evalrxrate(u_test, i, maj, scaled)))
            net_sorted = sort([Int(k) => Int(v) for (k, v) in maj.net_stoch[i] if v != 0]; by = first)
            push!(nets, net_sorted)
        end
    end

    # 2. Constant-rate jumps (custom / only_use_rate / non-mass-action)
    if jprob.constant_jumps !== nothing
        for cj in jprob.constant_jumps
            push!(rates, Float64(cj.rate(u_test, jprob.prob.p, t)))
            u_copy = copy(u_test)
            mock_int = (u = u_copy, p = jprob.prob.p, t = t)
            cj.affect!(mock_int)
            diff = [i => (u_copy[i] - u_test[i]) for i in eachindex(u_test) if u_copy[i] != u_test[i]]
            push!(nets, diff)
        end
    end

    return sort!(collect(zip(nets, rates)); by = x -> (x[1], round(x[2]; sigdigits = 12)))
end

function adapter_jump_summary(rn::ReactionSystem, p_map, u_test::Vector{Int}, t::Float64 = 0.0)
    adapted = adapt_reaction_system(rn)
    cp = compile_propensities(adapted, p_map)
    rates = cp(u_test, t)
    nets = [rx.net for rx in adapted.reactions]
    return sort!(collect(zip(nets, rates)); by = x -> (x[1], round(x[2]; sigdigits = 12)))
end

function assert_jump_parity(rn::ReactionSystem, u0_map, p_map, test_states::Vector{Vector{Int}}; t::Float64 = 0.0)
    for u_test in test_states
        ref = catalyst_jump_reference(rn, u0_map, p_map, u_test, t)
        got = adapter_jump_summary(rn, p_map, u_test, t)
        @test length(got) == length(ref)
        for ((net_g, r_g), (net_r, r_r)) in zip(got, ref)
            @test net_g == net_r
            @test isapprox(r_g, r_r; atol = 1e-12, rtol = 1e-12)
        end
    end
end

@testset "Milestone 0 — Catalyst Adapter Parity & Rejection" begin

    @testset "1. SIR mass-action & boundary states" begin
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        u0 = [:S => 10, :I => 2, :R => 0]
        p  = [:β => 0.4, :γ => 0.1, :N => 12]
        states = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [3, 2, 1], [10, 2, 0]]
        assert_jump_parity(sir, u0, p, states)

        adapted = adapt_reaction_system(sir)
        @test adapted.combinatoric_ratelaws == true
        @test adapted.species_names == [:S, :I, :R]
        @test adapted.reactions[1].catalysts == [2 => 1]  # I is a catalyst with multiplicity 1
        @test isempty(adapted.reactions[2].catalysts)
        @test adapted.is_autonomous == true
    end

    @testset "2. Higher-order combinatorics (2A, 3B, repeated reactants, catalysts)" begin
        # combinatoric_ratelaws = true (default): 2A -> k*A*(A-1)/2, 3B -> k*B*(B-1)*(B-2)/6
        rn_comb = @reaction_network begin
            k1, 2A --> B
            k2, 3B --> C
            k3, A + 2B --> C + 2B
            k4, 2A --> A + B
        end
        u0 = [:A => 5, :B => 5, :C => 0]
        p  = [:k1 => 0.15, :k2 => 0.25, :k3 => 0.35, :k4 => 0.45]
        boundary_states = [
            [0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0],
            [0, 1, 0], [0, 2, 0], [0, 3, 0],
            [1, 1, 0], [1, 2, 0], [2, 2, 0], [3, 3, 1],
        ]
        assert_jump_parity(rn_comb, u0, p, boundary_states)

        # combinatoric_ratelaws = false: falling factorial WITHOUT dividing by s!
        rn_nocomb = @reaction_network begin
            @combinatoric_ratelaws false
            k1, 2A --> B
            k2, 3B --> C
            k3, A + 2B --> C + 2B
        end
        p_nc = [:k1 => 0.15, :k2 => 0.25, :k3 => 0.35]
        assert_jump_parity(rn_nocomb, u0, p_nc, boundary_states)

        adapted_nc = adapt_reaction_system(rn_nocomb)
        @test adapted_nc.combinatoric_ratelaws == false
        cp_nc = compile_propensities(adapted_nc, p_nc)
        # Verify falling factorial 2A at A=2 is k1 * 2 * 1 = 0.30 (NOT ODE k1 * 2^2 = 0.60, NOT k1 * 1 = 0.15)
        @test cp_nc([2, 0, 0], 0.0)[1] ≈ 0.15 * 2 * 1
        # Verify 3B at B=3 is k2 * 3 * 2 * 1 = 1.50
        @test cp_nc([0, 3, 0], 0.0)[2] ≈ 0.25 * 3 * 2 * 1
        # Verify 3B at B=2 vanishes
        @test cp_nc([0, 2, 0], 0.0)[2] == 0.0
    end

    @testset "3. Custom full-rate (`only_use_rate` / `=>`) & nonlinear incidence" begin
        rn_custom = @reaction_network begin
            β * S * I / (1 + α * I), S => I
            γ, I --> R
        end
        u0 = [:S => 10, :I => 2, :R => 0]
        p  = [:β => 0.5, :α => 0.2, :γ => 0.1]
        states = [[0, 0, 0], [0, 3, 0], [1, 0, 0], [1, 1, 0], [3, 2, 1]]
        assert_jump_parity(rn_custom, u0, p, states)

        adapted = adapt_reaction_system(rn_custom)
        @test adapted.reactions[1].only_use_rate == true
        @test adapted.reactions[2].only_use_rate == false
    end

    @testset "4. Namespaced hierarchical subsystem flattening" begin
        sub = @network_component sub begin
            γ, I --> R
        end
        parent = @network_component parent begin
            β / N, S + I --> 2I
        end
        composed = complete(compose(parent, [sub]))
        adapted = adapt_reaction_system(composed)
        @test length(adapted.reactions) == 2
        @test :S in adapted.species_names
        @test :sub₊I in adapted.species_names
        @test :sub₊R in adapted.species_names

        u0 = [adapted.species[i] => (i == 1 ? 10 : i == 2 ? 2 : i == 3 ? 3 : 0)
              for i in eachindex(adapted.species)]
        p  = [adapted.parameters[1] => 0.4, adapted.parameters[2] => 12.0, adapted.parameters[3] => 0.1]
        u_vec = resolve_u0(adapted, u0)
        assert_jump_parity(composed, u0, p, [u_vec, [0, 0, 0, 0], [1, 1, 2, 0]])
    end

    @testset "5. Metadata survival spike (ADR-001)" begin
        nc1 = @network_component nc1 begin
            β / N, S + I --> 2I, [misc = (tag = :infection,)]
        end
        nc2 = @network_component nc2 begin
            γ, I --> R, [misc = (tag = :recovery,)]
        end

        # Reaction-level [misc] metadata survives complete, flatten, extend, and compose
        for sys in [
            complete(nc1),
            Catalyst.flatten(nc1),
            extend(nc2, nc1),
            extend(nc1, nc2),
            Catalyst.flatten(compose(nc1, [nc2])),
            Catalyst.flatten(compose(nc2, [nc1])),
        ]
            adapted = adapt_reaction_system(sys)
            tags = Set(rx.misc.tag for rx in adapted.reactions)
            @test :infection in tags
            length(adapted.reactions) == 2 && @test :recovery in tags
        end

        # System-level metadata survives complete, flatten, and sellke_extend
        m1 = SellkeSystemMetadata(notes = ["from_nc1"])
        m2 = SellkeSystemMetadata(notes = ["from_nc2"])
        nc1_m = set_sellke_metadata(nc1, m1)
        nc2_m = set_sellke_metadata(nc2, m2)
        @test has_sellke_metadata(complete(nc1_m))
        @test get_sellke_metadata(complete(nc1_m)).notes == ["from_nc1"]
        @test get_sellke_metadata(Catalyst.flatten(nc1_m)).notes == ["from_nc1"]
        ext = sellke_extend(nc1_m, nc2_m)
        @test Set(get_sellke_metadata(ext).notes) == Set(["from_nc1", "from_nc2"])
    end

    @testset "6. Structured rejection diagnostics" begin
        # 6a. Positive-at-zero only_use_rate propensity (ill-defined model)
        rn_bad_rate = @reaction_network begin
            k, A => B
        end
        err = try
            adapt_reaction_system(rn_bad_rate)
            nothing
        catch e
            e
        end
        @test err isa AdapterError
        @test any(r -> occursin("Boundary feasibility violation", r), err.reasons)

        # 6b. Non-reaction ODE equation present
        rn_ode = @reaction_network begin
            k, A --> B
            @variables V(t)
            @equations D(V) ~ -V
        end
        err_ode = try
            adapt_reaction_system(rn_ode)
            nothing
        catch e
            e
        end
        @test err_ode isa AdapterError
        @test any(r -> occursin("non-reaction equation", r), err_ode.reasons)

        # 6c. Non-integer stoichiometry
        t = default_t()
        @species X(t) Y(t)
        @parameters k
        rx_float = Reaction(k, [X], [Y], [1.5], [1.5])
        @named rn_float = ReactionSystem([rx_float], t)
        err_float = try
            adapt_reaction_system(complete(rn_float))
            nothing
        catch e
            e
        end
        @test err_float isa AdapterError
        @test any(r -> occursin("non-integer", r), err_float.reasons)

        # 6d. Missing parameter & negative u0
        sir = @reaction_network begin
            β / N, S + I --> 2I
            γ, I --> R
        end
        adapted = adapt_reaction_system(sir)
        @test_throws AdapterError resolve_parameters(adapted, [:β => 0.4, :γ => 0.1])
        @test_throws AdapterError resolve_u0(adapted, [:S => -1, :I => 1, :R => 0])
    end

end
