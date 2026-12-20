using Test
using Sellke
using Catalyst
using Distributions
using SciMLBase
using Sellke.Experimental

@testset "ADR-010: ReMASTER-Style :tag Parent-Child Lineage Syntax" begin
    @testset "1. parse_lineage_reaction — unparenthesized, parenthesized & error cases" begin
        # Unparenthesized ReMASTER notation (Julia parses `+` tighter than `:`)
        clean1, r1 = parse_lineage_reaction(:(S + I:1 --> I:1 + I:1); rx_tag = :inf1)
        @test r1.rx_tag == :inf1
        @test r1.lhs == [LineageAtom(:S, Symbol[]), LineageAtom(:I, [Symbol("1")])]
        @test r1.rhs == [LineageAtom(:I, [Symbol("1")]), LineageAtom(:I, [Symbol("1")])]
        @test r1.continuations == [LineageAtom(:I, [Symbol("1")]) => LineageAtom(:I, [Symbol("1")])]
        @test r1.offspring == [[Symbol("1")] => LineageAtom(:I, [Symbol("1")])]
        @test isempty(r1.removals)
        @test r1.resources == [:S]
        @test r1.donor_species == :I
        @test r1.role == :transmission
        @test clean1 == :(S + I --> I + I)

        # Parenthesized form must parse identically
        clean1p, r1p = parse_lineage_reaction(:(S + (I:1) --> (I:1) + (I:1)); rx_tag = :inf1)
        @test r1p == r1
        @test clean1p == clean1

        # SEIR transmission with same-species continuation preference (both RHS orders)
        clean2, r2 = parse_lineage_reaction(:(S + I:p --> I:p + E:p); rx_tag = :seir_inf)
        clean2_rev, r2_rev = parse_lineage_reaction(:(S + I:p --> E:p + I:p); rx_tag = :seir_inf)
        @test clean2 == :(S + I --> I + E)
        @test clean2_rev == :(S + I --> E + I)
        @test r2.continuations == [LineageAtom(:I, [:p]) => LineageAtom(:I, [:p])]
        @test r2.offspring == [[:p] => LineageAtom(:E, [:p])]
        @test r2_rev.continuations == [LineageAtom(:I, [:p]) => LineageAtom(:I, [:p])]
        @test r2_rev.offspring == [[:p] => LineageAtom(:E, [:p])]
        @test r2.donor_species == :I
        @test r2_rev.donor_species == :I
        @test r2.role == :transmission

        # Transition (I:p --> R:p)
        clean3, r3 = parse_lineage_reaction(:(I:p --> R:p); rx_tag = :rec)
        @test clean3 == :(I --> R)
        @test r3.continuations == [LineageAtom(:I, [:p]) => LineageAtom(:R, [:p])]
        @test isempty(r3.offspring)
        @test isempty(r3.removals)
        @test r3.donor_species === nothing
        @test r3.role == :transition

        # Clonal birth (X:p --> X:p + X:p)
        clean4, r4 = parse_lineage_reaction(:(X:p --> X:p + X:p); rx_tag = :birth)
        @test clean4 == :(X --> X + X)
        @test r4.continuations == [LineageAtom(:X, [:p]) => LineageAtom(:X, [:p])]
        @test r4.offspring == [[:p] => LineageAtom(:X, [:p])]
        @test r4.donor_species == :X
        @test r4.role == :birth

        # Biparental sexual birth (X:p1 + X:p2 --> X:p1 + X:p2 + X:(p1, p2))
        clean5, r5 = parse_lineage_reaction(:(X:p1 + X:p2 --> X:p1 + X:p2 + X:(p1, p2)); rx_tag = :sex)
        @test clean5 == :(X + X --> X + X + X)
        @test r5.continuations == [
            LineageAtom(:X, [:p1]) => LineageAtom(:X, [:p1]),
            LineageAtom(:X, [:p2]) => LineageAtom(:X, [:p2]),
        ]
        @test r5.offspring == [[:p1, :p2] => LineageAtom(:X, [:p1, :p2])]
        @test isempty(r5.removals)
        @test r5.donor_species === nothing
        @test r5.role == :biparental_birth

        # Death (X:p --> 0 and X:p --> ∅)
        clean6, r6 = parse_lineage_reaction(:(X:p --> 0); rx_tag = :death)
        @test clean6 == :(X --> 0)
        @test isempty(r6.continuations)
        @test isempty(r6.offspring)
        @test r6.removals == [LineageAtom(:X, [:p])]
        @test r6.role == :death
        clean6b, r6b = parse_lineage_reaction(:(X:p --> ∅); rx_tag = :death)
        @test clean6b == :(X --> ∅)
        @test r6b == r6

        # Mixed untagged stoichiometric multiplier + tagged atom
        clean7, r7 = parse_lineage_reaction(:(2S + I:p --> I:p + I:p + S); rx_tag = :mix)
        @test r7.resources == [:S, :S]
        @test r7.donor_species == :I
        @test r7.role == :transmission
        @test clean7 == :(2S + I --> I + I + S)

        # Unicode forward arrows
        clean8, r8 = parse_lineage_reaction(:(S + I:p → I:p + I:p); rx_tag = :uni)
        @test r8.donor_species == :I
        @test r8.role == :transmission

        # Error cases
        @test_throws ArgumentError parse_lineage_reaction(:(S + I:p --> 2I:p))
        @test_throws ArgumentError parse_lineage_reaction(:(2I:p --> I:p))
        @test_throws ArgumentError parse_lineage_reaction(:(I:p + I:p --> I:p))
        @test_throws ArgumentError parse_lineage_reaction(:(S + I:p --> I:p + E:q))
        @test_throws ArgumentError parse_lineage_reaction(:(X:(p1, p2) --> X:p1))
        @test_throws ArgumentError parse_lineage_reaction(:(S + I:p <--> I:p + I:p))
        @test_throws ArgumentError parse_lineage_reaction(:(I:p <-- S))
        @test_throws ArgumentError parse_lineage_reaction(:(∅:p --> I:p))
        @test_throws ArgumentError parse_lineage_reaction(:(X:p --> X:()))
    end

    @testset "2. @sellke_network integration (plain, ~ Dist, [threshold], @branch, @for, sellke_extend)" begin
        rn_sir_tagged = @sellke_network begin
            β, S + I:1 --> I:1 + I:1
            γ, I:1 --> R:1
        end
        rn_sir_plain = @sellke_network begin
            β, S + I --> 2I
            γ, I --> R
        end

        ad_t = adapt_reaction_system(rn_sir_tagged)
        ad_p = adapt_reaction_system(rn_sir_plain)
        @test Set(ad_t.species_names) == Set([:S, :I, :R])
        @test Set(ad_t.parameter_names) == Set([:β, :γ])
        lrules = get_lineage_rules(rn_sir_tagged)
        @test length(lrules) == 2
        @test any(lr -> lr.role == :transmission && lr.donor_species == :I, values(lrules))
        @test any(lr -> lr.role == :transition && lr.continuations == [LineageAtom(:I, [Symbol("1")]) => LineageAtom(:R, [Symbol("1")])], values(lrules))
        for (k, v) in lrules
            @test lineage_rule(rn_sir_tagged, k) == v
        end
        @test isempty(get_lineage_rules(rn_sir_plain))

        # Identical trajectories and transmission trees under same noise seed
        u0 = [:S => 60, :I => 3, :R => 0]
        p = [:β => 0.025, :γ => 0.4]
        noise = SellkeNoise(42, 1)
        sol_t = solve(SellkeProblem(rn_sir_tagged, u0, (0.0, 20.0), p; noise = noise),
                      SellkeIndividual(); save_transmission_tree = true)
        sol_p = solve(SellkeProblem(rn_sir_plain, u0, (0.0, 20.0), p; noise = noise),
                      SellkeIndividual(); save_transmission_tree = true)
        @test sol_t.u[end] == sol_p.u[end]
        @test sol_t.transmission_tree !== nothing
        @test length(sol_t.transmission_tree.infector) == length(sol_p.transmission_tree.infector)

        # Non-Markovian SEIRD with ~ Dist + @branch + :tag
        rn_seird = @sellke_network begin
            β, S + I:p --> I:p + E:p
            ~ Gamma(4.0, 0.5), E:p --> I:p
            @branch I begin
                p_r, ~ Weibull(2.0, 3.0), I:p --> R:p
                1 - p_r, ~ Gamma(3.0, 1.0), I:p --> D:p
            end
        end
        lr_seird = get_lineage_rules(rn_seird)
        @test length(lr_seird) == 4
        @test count(lr -> lr.role == :transmission && lr.donor_species == :I, values(lr_seird)) == 1
        @test count(lr -> lr.role == :transition, values(lr_seird)) == 3
        ad_seird = adapt_reaction_system(rn_seird)
        @test !(:p in ad_seird.species_names)
        @test !(:p in ad_seird.parameter_names)
        sol_seird = solve(
            SellkeProblem(rn_seird, [:S => 40, :E => 0, :I => 2, :R => 0, :D => 0], (0.0, 25.0),
                          [:β => 0.03, :p_r => 0.8]; noise = SellkeNoise(7, 1)),
            SellkeIndividual(); save_transmission_tree = true
        )
        @test sol_seird.retcode == SciMLBase.ReturnCode.Success
        @test sol_seird.transmission_tree !== nothing

        # Threshold reaction with :tag + with_sellke preserves lineage_rules
        rn_thresh = @sellke_network begin
            (β, ~ Gamma(2.0, 0.5)), S + I:p --> I:p + I:p
            γ, I:p --> R:p
        end
        @test length(get_lineage_rules(rn_thresh)) == 2
        rn_thresh2 = with_sellke(rn_thresh; notes = ["kept"])
        @test get_lineage_rules(rn_thresh2) == get_lineage_rules(rn_thresh)

        # @for loop with :tag
        rn_for = @sellke_network begin
            @for g in 1:2 begin
                β, S_g + I_g:p --> I_g:p + I_g:p
                γ, I_g:p --> R_g:p
            end
        end
        @test length(get_lineage_rules(rn_for)) == 4
        @test Set(adapt_reaction_system(rn_for).parameter_names) == Set([:β, :γ])

        # sellke_extend merges lineage_rules cleanly (on incomplete @network_component systems)
        nc1 = @network_component begin
            β, S + I --> 2I
        end
        nc2 = @network_component begin
            γ, I --> R
        end
        _, r_inf = parse_lineage_reaction(:(S + I:p --> I:p + I:p); rx_tag = :inf_rx)
        _, r_rec = parse_lineage_reaction(:(I:p --> R:p); rx_tag = :rec_rx)
        nc1_m = set_sellke_metadata(nc1, SellkeSystemMetadata(lineage_rules = Dict(:inf_rx => r_inf)))
        nc2_m = set_sellke_metadata(nc2, SellkeSystemMetadata(lineage_rules = Dict(:rec_rx => r_rec)))
        rn_merged = sellke_extend(nc1_m, nc2_m)
        @test length(get_lineage_rules(rn_merged)) == 2
        @test lineage_rule(rn_merged, :inf_rx) == r_inf
        @test lineage_rule(rn_merged, :rec_rx) == r_rec
        # Conflicting lineage rule for identical rx_tag must error
        _, r_alt = parse_lineage_reaction(:(S + I:p --> I:p + E:p); rx_tag = :inf_rx)
        nc2_conflict = set_sellke_metadata(nc2, SellkeSystemMetadata(lineage_rules = Dict(:inf_rx => r_alt)))
        @test_throws ErrorException sellke_extend(nc1_m, nc2_conflict)
    end

    @testset "3. SellkeIndividual TransmissionTree disambiguation via LineageRule.donor_species" begin
        # Multi-catalyst reaction where autonomous modifier M modulates transmission rate
        # without being the pathogen donor.
        rn_untagged = @sellke_network begin
            β, S + I + M --> 2I + M
            γ, I --> R
            μ, M --> ∅
        end
        rn_tagged = @sellke_network begin
            β, S + I:p + M --> I:p + I:p + M
            γ, I:p --> R:p
            μ, M --> ∅
        end

        u0 = [:S => 50, :I => 3, :R => 0, :M => 4]
        p = [:β => 0.008, :γ => 0.3, :μ => 0.05]
        tspan = (0.0, 25.0)
        noise = SellkeNoise(123, 1)

        # Untagged multi-catalyst reaction cannot disambiguate donor species (disables TransmissionTree)
        prob_un = SellkeProblem(rn_untagged, u0, tspan, p; noise = noise)
        sol_un = @test_logs (:warn, r"mixes multiple donor species") solve(prob_un, SellkeIndividual(); save_transmission_tree = true)
        @test sol_un.transmission_tree === nothing

        # ReMASTER-tagged reaction explicitly declares `I` as donor and succeeds!
        prob_tg = SellkeProblem(rn_tagged, u0, tspan, p; noise = noise)
        sol_tg = solve(prob_tg, SellkeIndividual(); save_transmission_tree = true)
        @test sol_tg.retcode == SciMLBase.ReturnCode.Success
        @test sol_tg.transmission_tree !== nothing
        # Check tree integrity: root nodes (3 initial I) have infector == 0; secondary cases have infector > 0
        tree = sol_tg.transmission_tree
        n_roots = count(==(0), tree.infector)
        @test n_roots == 3
        n_secondary = count(>(0), tree.infector)
        # Conservation: S(0) - S(end) == n_secondary
        s_idx = findfirst(==(:S), sol_tg.species_names)
        @test u0[1].second - sol_tg.u[end][s_idx] == n_secondary
        @test n_secondary > 0
        # Every secondary case's infector must be a valid earlier node in the I-lineage (never M!)
        for i in eachindex(tree.infector)
            inf_id = tree.infector[i]
            if inf_id > 0
                @test inf_id < i
                @test tree.infection_time[inf_id] <= tree.infection_time[i]
                @test tree.donor_compartment[i] == :I
            end
        end
        # Also verify exact stochastic-law agreement with SellkeRTC across ensemble
        n_rep = 200
        s_ind = zeros(Float64, n_rep)
        s_rtc = zeros(Float64, n_rep)
        for rep in 1:n_rep
            sol_i = solve(SellkeProblem(rn_tagged, u0, (0.0, 10.0), p; noise = SellkeNoise(500, rep)),
                          SellkeIndividual(); save_transmission_tree = true)
            sol_r = solve(SellkeProblem(rn_tagged, u0, (0.0, 10.0), p; noise = SellkeNoise(600, rep)),
                          SellkeRTC())
            s_ind[rep] = sol_i.u[end][s_idx]
            s_rtc[rep] = sol_r.u[end][s_idx]
        end
        se = sqrt(var(s_ind) / n_rep + var(s_rtc) / n_rep)
        @test abs(mean(s_ind) - mean(s_rtc)) <= 4.0 * max(se, 0.5)

        # Negative guard: nonlinear dependence on declared donor is still rejected (disables TransmissionTree)
        rn_nonlin = @sellke_network begin
            β * I, S + I:p --> I:p + I:p
            γ, I:p --> R:p
        end
        prob_nl = SellkeProblem(rn_nonlin, [:S => 20, :I => 2, :R => 0], (0.0, 5.0), [:β => 0.01, :γ => 0.5])
        sol_nl = @test_logs (:warn, r"nonlinear dependence on declared donor") solve(prob_nl, SellkeIndividual(); save_transmission_tree = true)
        @test sol_nl.transmission_tree === nothing
    end

    @testset "4. Sellke.Experimental.@marked_rules (clonal & biparental MarkedPopulationProblem)" begin
        # 4a. Clonal birth-death with ConstantHazard & LinearCrowdingRate auto-detected
        b_rate = 0.65
        d_haz = ConstantHazard(0.25)
        c_rate = LinearCrowdingRate(50.0)
        clonal_rules = @marked_rules begin
            b_rate, X:p --> X:p + X:p
            d_haz, X:p --> ∅
            c_rate, X:p --> ∅
        end
        @test clonal_rules isa MarkedRuleSet
        @test clonal_rules.species == :X
        @test !clonal_rules.is_biparental
        @test clonal_rules.birth_rule !== nothing
        @test clonal_rules.death_intrinsic_rule !== nothing
        @test clonal_rules.death_crowding_rule !== nothing

        founders = [founder_individual(i, 0.1 * i) for i in 1:6]
        off_clonal(p1, p2, state, t, draws) = p1.mark + 0.05 * draw_mutation_normal(draws, 1)

        prob_rules = MarkedPopulationProblem(
            clonal_rules;
            initial_individuals = founders,
            tspan = (0.0, 5.0),
            offspring_mark = off_clonal,
            noise = SellkeNoise(77, 1),
        )
        prob_direct = MarkedPopulationProblem(
            initial_individuals = founders,
            tspan = (0.0, 5.0),
            birth_rate = (_, _, _) -> b_rate,
            offspring_mark = off_clonal,
            intrinsic_hazard = d_haz,
            crowding_rate = c_rate,
            noise = SellkeNoise(77, 1),
        )
        sol_r_heap = solve(prob_rules, MarkedHeapSolver(); save_events = true, save_pedigree = true)
        sol_d_heap = solve(prob_direct, MarkedHeapSolver(); save_events = true, save_pedigree = true)
        sol_r_scan = solve(prob_rules, MarkedScanSolver(); save_events = true, save_pedigree = true)
        @test !isempty(sol_r_heap.pedigree)
        @test sol_r_heap.n == sol_d_heap.n == sol_r_scan.n
        @test sol_r_heap.n_events == sol_d_heap.n_events == sol_r_scan.n_events
        @test sol_r_heap.pedigree == sol_d_heap.pedigree
        @test length(sol_r_heap.pedigree) == length(sol_r_scan.pedigree)
        @test all(zip(sol_r_heap.pedigree, sol_r_scan.pedigree)) do (eh, es)
            eh.child_id == es.child_id && eh.parent1_id == es.parent1_id &&
                eh.parent2_id == es.parent2_id && eh.local_ordinal == es.local_ordinal &&
                isapprox(eh.birth_time, es.birth_time; atol = 1e-12)
        end
        @test all(e -> e.parent2_id === nothing, sol_r_heap.pedigree)

        # 4b. Scalar rates with explicit [channel = :crowding] (c = 1/K = 0.02 -> K = 50.0)
        scalar_rules = @marked_rules begin
            0.65, X:p --> X:p + X:p
            0.25, X:p --> ∅
            0.02, X:p --> ∅, [channel = :crowding]
        end
        prob_sc = MarkedPopulationProblem(
            scalar_rules;
            initial_individuals = founders,
            tspan = (0.0, 5.0),
            offspring_mark = off_clonal,
            noise = SellkeNoise(77, 1),
        )
        sol_sc = solve(prob_sc, MarkedHeapSolver(); save_events = true, save_pedigree = true)
        @test sol_sc.n == sol_r_heap.n
        @test sol_sc.pedigree == sol_r_heap.pedigree

        # Guard: clonal rules reject mate_selector
        uniform_mate = function (p1, candidates, state, t, draws)
            eligible = [r for r in candidates if r.id != p1.id]
            isempty(eligible) && return nothing
            u = draw_mate_uniform(draws, 1)
            idx = clamp(floor(Int, u * length(eligible)) + 1, 1, length(eligible))
            return eligible[idx]
        end
        @test_throws ArgumentError MarkedPopulationProblem(
            clonal_rules;
            initial_individuals = founders,
            tspan = (0.0, 5.0),
            offspring_mark = off_clonal,
            mate_selector = uniform_mate,
        )

        # 4c. Biparental sexual rules: X:p1 + X:p2 --> X:p1 + X:p2 + X:(p1, p2)
        biparental_rules = @marked_rules begin
            0.7, X:p1 + X:p2 --> X:p1 + X:p2 + X:(p1, p2)
            ConstantHazard(0.2), X:p --> ∅
            LinearCrowdingRate(50.0), X:p --> ∅
        end
        @test biparental_rules.is_biparental
        @test biparental_rules.birth_rule.rule.offspring == [[:p1, :p2] => LineageAtom(:X, [:p1, :p2])]

        # Guard: biparental rules require mate_selector
        off_biparental(p1, p2, state, t, draws) =
            0.5 * (p1.mark + (p2 === nothing ? p1.mark : p2.mark)) +
            0.1 * draw_segregation_normal(draws, 1)
        @test_throws ArgumentError MarkedPopulationProblem(
            biparental_rules;
            initial_individuals = founders,
            tspan = (0.0, 5.0),
            offspring_mark = off_biparental,
        )

        prob_bip = MarkedPopulationProblem(
            biparental_rules;
            initial_individuals = founders,
            tspan = (0.0, 5.0),
            offspring_mark = off_biparental,
            mate_selector = uniform_mate,
            noise = SellkeNoise(88, 1),
        )
        sol_bip_heap = solve(prob_bip, MarkedHeapSolver(); save_events = true, save_pedigree = true)
        sol_bip_scan = solve(prob_bip, MarkedScanSolver(); save_events = true, save_pedigree = true)
        @test sol_bip_heap.n == sol_bip_scan.n
        @test sol_bip_heap.n_events == sol_bip_scan.n_events
        @test length(sol_bip_heap.pedigree) == length(sol_bip_scan.pedigree)
        @test all(zip(sol_bip_heap.pedigree, sol_bip_scan.pedigree)) do (eh, es)
            eh.child_id == es.child_id && eh.parent1_id == es.parent1_id &&
                eh.parent2_id == es.parent2_id && eh.local_ordinal == es.local_ordinal &&
                isapprox(eh.birth_time, es.birth_time; atol = 1e-12)
        end
        @test !isempty(sol_bip_heap.pedigree)
        @test all(e -> e.parent2_id !== nothing && e.parent1_id != e.parent2_id, sol_bip_heap.pedigree)

        # Error checks on @marked_rules
        @test_throws ArgumentError begin
            @marked_rules begin
                0.5, X:p --> X:p + X:p
                0.2, Y:p --> ∅
            end
        end
        @test_throws ArgumentError begin
            @marked_rules begin
                0.5, X:p --> X:p + X:p
                0.3, X:p --> X:p + X:p
            end
        end
        @test_throws ArgumentError begin
            @marked_rules begin
                0.2, X:p --> ∅
                0.1, X:p --> ∅
            end
        end
    end
end
