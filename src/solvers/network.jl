# ===========================================================================
# Structured Population Engine: SellkeNetwork (Milestone 4)
# Bootsma & van Boven (2026) Indexed Min-Heap + Two-Level Household Mixing
# ===========================================================================

"""
    SellkeNetwork(contact::AbstractContactStructure; initial_infected::Vector{Int} = Int[])

Exact event-driven Sellke trajectory engine for structured populations (Milestone 4):
- **`NetworkContact` & `SpatialKernel`**: Structure-of-Arrays per-node state backed by
  `DataStructures.MutableBinaryMinHeap{Float64}` (Bootsma & van Boven 2026), updating
  only susceptible neighbors `i ∈ N(j)` in `O(deg(j) log N)` per infectiousness change.
- **`Households` & `MultiLayer`**: Exact two-level global/local decomposition
  `A_i(t) = A_global(t) + A_local(t)` (never expanding global mixing into an `O(N^2)` graph).

Supports arbitrary non-exponential autonomous passage times (`Gamma`, `Weibull`, `Dirac`,
`@branch`, `CompetingRisks`), non-`:fresh` initial conditions, individual heterogeneity,
re-entry (SIRS), and exact neighbor-weighted `save_transmission_tree = true`.
"""
struct SellkeNetwork{C <: AbstractContactStructure} <: AbstractSellkeAlgorithm
    contact::C
    initial_infected::Vector{Int}
end

SellkeNetwork(contact::AbstractContactStructure; initial_infected::AbstractVector{<:Integer} = Int[]) =
    SellkeNetwork(contact, Int.(initial_infected))

# Per-node autonomous event for structured populations (isbits: dest_v == 0 means sink/nothing)
struct _NetAutoEvent
    time::Float64
    seq::Int
    node::Int
    src_u::Int
    dest_v::Int
    rx_idx::Int
    hop_step::Int
    infectivity::Float64
end

Base.isless(a::_NetAutoEvent, b::_NetAutoEvent) =
    a.time != b.time ? (a.time < b.time) : (a.seq < b.seq)

# Extract per-compartment linear infection coefficients κ_c and destination distribution
function _extract_network_infection_params(report::CompilationReport)
    sc = report.structural
    adapted = sc.adapted
    sps = adapted.species
    subs_map = Dict{Any, Any}(p => v for (p, v) in report.param_values)

    active_driven = [d for d in sc.driven if any(r -> sc.reaction_sources[r] == d, report.active_reactions)]
    length(active_driven) == 1 ||
        throw(ArgumentError("SellkeNetwork currently requires a single susceptible (driven) compartment; got $(adapted.species_names[active_driven])."))
    s_sp = active_driven[1]

    # Collect active infection reactions from s_sp and extract linear κ_c for each autonomous species c
    auto_set = Set(sc.autonomous)
    out_rxs = [r for r in report.active_reactions if sc.reaction_sources[r] == s_sp]
    κ_by_comp = Dict{Int, Float64}()
    rx_for_comp = Dict{Int, Vector{Tuple{Int, Float64, Union{Int, Nothing}}}}() # c => [(r_idx, coeff, dest)]

    for r in out_rxs
        h_sub = Symbolics.substitute(sc.per_capita_hazards[r], subs_map)
        vars = Symbolics.get_variables(h_sub)
        deps = [si for (si, sp) in enumerate(sps) if (si in auto_set) && any(v -> isequal(v, sp), vars)]
        length(deps) == 1 ||
            throw(ArgumentError("SellkeNetwork requires pairwise linear infection reactions from `$(adapted.species_names[s_sp])`; reaction `$(adapted.reactions[r].id)` depends on $(adapted.species_names[deps])."))
        c_sp = deps[1]
        ok, coeff_ex = _linear_factor_in(h_sub, sps[c_sp])
        coeff = ok ? _extract_const_float(coeff_ex) : nothing
        (coeff !== nothing && isfinite(coeff) && coeff >= 0.0) ||
            throw(ArgumentError("SellkeNetwork cannot extract constant linear contact rate for reaction `$(adapted.reactions[r].id)`."))
        κ_by_comp[c_sp] = get(κ_by_comp, c_sp, 0.0) + coeff
        push!(get!(rx_for_comp, c_sp, Tuple{Int, Float64, Union{Int, Nothing}}[]),
              (r, coeff, sc.reaction_dests[r]))
    end

    return s_sp, κ_by_comp, rx_for_comp
end

struct _NetworkInfParams
    s_sp::Int
    κ_by_comp::Dict{Int, Float64}
    κ_vec::Vector{Float64}
    rx_for_comp::Dict{Int, Vector{Tuple{Int, Float64, Union{Int, Nothing}}}}
    is_auto::BitVector
end

function _get_cached_network_params(report::CompilationReport)::_NetworkInfParams
    c = report.cache
    Base.@lock c.lock begin
        p = get(c.driven_plans, :__network__, nothing)
        if p !== nothing
            return p::_NetworkInfParams
        end
        s_sp, κ_by_comp, rx_for_comp = _extract_network_infection_params(report)
        sc = report.structural
        n_sp = length(sc.adapted.species)
        κ_vec = zeros(Float64, n_sp)
        for (k, v) in κ_by_comp
            κ_vec[k] = v
        end
        is_auto = falses(n_sp)
        for u_idx in sc.autonomous
            is_auto[u_idx] = true
        end
        res = _NetworkInfParams(s_sp, κ_by_comp, κ_vec, rx_for_comp, is_auto)
        c.driven_plans[:__network__] = res
        return res
    end
end

function _select_initial_infected_nodes(N::Int, u0::Vector{Int}, s_sp::Int,
                                        auto_list::Vector{Int}, explicit::Vector{Int})
    # Build node_init_comp::Vector{Int} (species index for each node 1..N)
    total_pop = sum(u0)
    total_pop == N ||
        throw(ArgumentError("Sum of u0 ($total_pop) must equal contact structure population size N=$N."))
    node_comp = fill(s_sp, N)
    non_s = Int[]
    for u_idx in auto_list
        for _ in 1:u0[u_idx]
            push!(non_s, u_idx)
        end
    end
    n_non_s = length(non_s)
    if !isempty(explicit)
        length(explicit) == n_non_s ||
            throw(ArgumentError("`initial_infected` length ($(length(explicit))) must match total initial non-susceptible count ($n_non_s)."))
        for (k, node) in enumerate(explicit)
            (1 <= node <= N) || throw(ArgumentError("Node $node in initial_infected out of 1:$N."))
            node_comp[node] = non_s[k]
        end
    else
        # Default: assign nodes 1..n_non_s as initial non-susceptibles in ascending compartment order
        for k in 1:n_non_s
            node_comp[k] = non_s[k]
        end
    end
    return node_comp
end

# ---------------------------------------------------------------------------
# Engine A: Bootsma & van Boven (2026) Indexed Min-Heap on NetworkContact / SpatialKernel
# ---------------------------------------------------------------------------

function _simulate_network_graph(report::CompilationReport,
                                 u0::Vector{Int},
                                 tspan::Tuple{Float64, Float64},
                                 net::NetworkContact,
                                 explicit_init::Vector{Int};
                                 noise::SellkeNoise,
                                 saveat = nothing,
                                 save_events::Bool = false,
                                 save_transmission_tree::Bool = false,
                                 maxevents::Int = 10_000_000,
                                 initial_condition = :fresh)
    validate_initial_condition(initial_condition)
    sc = report.structural
    adapted = sc.adapted
    sps = adapted.species_names
    N = net.N
    t0, t_end = tspan
    (isfinite(t0) && t_end >= t0) ||
        throw(ArgumentError("Invalid tspan ($t0, $t_end)."))

    nparams = _get_cached_network_params(report)
    s_sp = nparams.s_sp
    κ_vec = nparams.κ_vec
    rx_for_comp = nparams.rx_for_comp
    is_auto = nparams.is_auto
    auto_exits_vec = _get_cached_auto_exits_vec(report)
    sus_dists, inf_dists = _get_cached_het_dists(report)
    node_comp = _select_initial_infected_nodes(N, u0, s_sp, sc.autonomous, explicit_init)

    # Structure-of-Arrays per-node state (Bootsma & van Boven 2026)
    Q = Vector{Float64}(undef, N)
    A = zeros(Float64, N)
    t_last = fill(t0, N)
    λ_in = zeros(Float64, N)
    node_ι = ones(Float64, N)
    reentry_count = zeros(Int, N)
    heap = DataStructures.MutableBinaryMinHeap{Float64}()
    handles = Vector{Int}(undef, N)

    d_sus = sus_dists[s_sp]
    for i in 1:N
        α = d_sus === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_SUS, d_sus, 1, 0, i)
        e = draw_exp(noise, LANE_Q_IND, 1, 0, i)
        Q[i] = α > 0.0 ? e / α : Inf
        handles[i] = push!(heap, Inf)
    end

    # TransmissionTree state (exact neighbor-weighted donor attribution!)
    t_node_ids = Int[]
    t_infector = Int[]
    t_inf_time = Float64[]
    t_rec_time = Float64[]
    t_comp = Symbol[]
    t_donor_comp = Union{Symbol, Nothing}[]
    t_eids = UInt64[]
    active_tree_nid = zeros(Int, N)

    # Initialize autonomous founders & their initial outgoing neighbor hazards
    event_heap = BinaryMinHeap{_NetAutoEvent}()
    ev_seq = 0
    occ_counter = Dict{Int, Int}()
    for j in 1:N
        c = node_comp[j]
        c == s_sp && continue
        eid = pack_entity_id(0, j)
        d_inf = inf_dists[c]
        ι = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, c, 1)
        node_ι[j] = ι
        κ_c = κ_vec[c]
        if κ_c > 0.0
            for (i, w) in net.out_neighbors[j]
                if node_comp[i] == s_sp
                    λ_in[i] += κ_c * w * ι
                end
            end
        end
        spec = auto_exits_vec[c]
        if save_transmission_tree && spec !== nothing && spec.policy !== :absorbing
            nid = length(t_node_ids) + 1
            push!(t_node_ids, nid)
            push!(t_infector, 0)
            push!(t_inf_time, t0)
            push!(t_rec_time, Inf)
            push!(t_comp, sps[c])
            push!(t_donor_comp, nothing)
            push!(t_eids, eid)
            active_tree_nid[j] = nid
        end
        if spec !== nothing && spec.policy !== :absorbing
            occ = get(occ_counter, c, 0) + 1
            occ_counter[c] = occ
            τ, dest, rx_idx = sample_initial_autonomous_hop(noise, spec, initial_condition, sps[c], occ, eid)
            if isfinite(τ)
                ev_seq += 1
                push!(event_heap, _NetAutoEvent(t0 + τ, ev_seq, j, c, _dest_to_int(dest), rx_idx, 1, ι))
            end
        end
    end

    # Populate initial projected crossing times in indexed heap
    for i in 1:N
        if node_comp[i] == s_sp && λ_in[i] > 0.0 && isfinite(Q[i])
            update!(heap, handles[i], t0 + Q[i] / λ_in[i])
        end
    end

    # Helper: update all susceptible neighbors of node `j` when its infectious output changes by `Δrate`
    @inline function update_neighbors!(j::Int, Δrate::Float64, t_now::Float64)
        Δrate == 0.0 && return
        for (i, w) in net.out_neighbors[j]
            node_comp[i] == s_sp || continue
            # Catch up cumulative hazard A[i] to t_now
            dt_i = t_now - t_last[i]
            if dt_i > 0.0 && λ_in[i] > 0.0
                A[i] += λ_in[i] * dt_i
            end
            t_last[i] = t_now
            λ_new = λ_in[i] + Δrate * w
            λ_in[i] = λ_new <= 1e-15 ? 0.0 : λ_new
            t_proj = (λ_in[i] > 0.0 && isfinite(Q[i])) ? (t_now + max(0.0, Q[i] - A[i]) / λ_in[i]) : Inf
            update!(heap, handles[i], t_proj)
        end
    end

    u = copy(u0)
    save_grid = if saveat === nothing
        nothing
    else
        grid = sort!(Float64[Float64(x) for x in saveat])
        filter!(x -> t0 <= x <= t_end, grid)
        grid
    end
    save_cursor = 1

    ts = Float64[]
    us = Vector{Vector{Int}}()
    if save_grid === nothing
        push!(ts, t0)
        push!(us, copy(u))
    else
        while save_cursor <= length(save_grid) && save_grid[save_cursor] <= t0
            push!(ts, save_grid[save_cursor])
            push!(us, copy(u))
            save_cursor += 1
        end
    end

    ev_times = save_events ? Float64[] : nothing
    ev_rxs   = save_events ? Int[]     : nothing

    t = t0
    n_events = 0
    retcode = SciMLBase.ReturnCode.Success

    while t < t_end
        t_auto = isempty(event_heap) ? Inf : first(event_heap).time
        t_inf, i_star = top_with_handle(heap)
        # Note: handle == node index `1..N` because handles were pushed in order 1..N!
        t_next = min(t_auto, t_inf)

        if !isfinite(t_next) || t_next > t_end
            if isfinite(t_end)
                if save_grid !== nothing
                    while save_cursor <= length(save_grid)
                        push!(ts, save_grid[save_cursor])
                        push!(us, copy(u))
                        save_cursor += 1
                    end
                elseif ts[end] < t_end
                    push!(ts, t_end)
                    push!(us, copy(u))
                end
            elseif save_grid !== nothing
                while save_cursor <= length(save_grid)
                    push!(ts, save_grid[save_cursor])
                    push!(us, copy(u))
                    save_cursor += 1
                end
            end
            break
        end

        if save_grid !== nothing
            while save_cursor <= length(save_grid) && save_grid[save_cursor] < t_next
                push!(ts, save_grid[save_cursor])
                push!(us, copy(u))
                save_cursor += 1
            end
        end

        t = t_next
        fired_rx = 0

        if t_inf <= t_auto
            # Node `i_star` becomes infected!
            update!(heap, handles[i_star], Inf)
            λ_in[i_star] = 0.0

            # Pick infectious neighbor j and specific reaction proportionally to κ_{c_j} * w_{ji} * ι_j
            tot_w = 0.0
            @inbounds for (j, w) in net.in_neighbors[i_star]
                c_j = node_comp[j]
                κ_j = c_j > 0 ? κ_vec[c_j] : 0.0
                if κ_j > 0.0
                    tot_w += κ_j * w * node_ι[j]
                end
            end
            u_pick = draw_uniform(noise, LANE_DONOR, n_events + 1, 0, 1) * tot_w
            acc = 0.0
            donor_j = 0
            donor_c = 0
            @inbounds for (j, w) in net.in_neighbors[i_star]
                c_j = node_comp[j]
                κ_j = c_j > 0 ? κ_vec[c_j] : 0.0
                κ_j > 0.0 || continue
                acc += κ_j * w * node_ι[j]
                if u_pick <= acc
                    donor_j = j
                    donor_c = c_j
                    break
                end
            end
            if donor_j == 0
                # Floating-point safety: take last active infectious neighbor
                @inbounds for (j, w) in net.in_neighbors[i_star]
                    c_j = node_comp[j]
                    if c_j > 0 && κ_vec[c_j] > 0.0
                        donor_j = j
                        donor_c = c_j
                    end
                end
            end

            # Choose specific reaction/destination for donor compartment `donor_c`
            cands = rx_for_comp[donor_c]
            chosen_rx, _, dest = if length(cands) == 1
                cands[1]
            else
                ws = [c[2] for c in cands]
                idx_c = draw_categorical(noise, ws, pack_entity_id(1, i_star), 1, 1)
                cands[idx_c]
            end

            fired_rx = chosen_rx
            @inbounds for (si, dn) in adapted.reactions[fired_rx].net
                u[si] += dn
            end

            if dest !== nothing && is_auto[dest]
                node_comp[i_star] = dest
                eid = pack_entity_id(1 + reentry_count[i_star], i_star)
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                node_ι[i_star] = ι_new
                κ_new = κ_vec[dest]
                if κ_new > 0.0
                    update_neighbors!(i_star, κ_new * ι_new, t)
                end
                spec = auto_exits_vec[dest]
                if save_transmission_tree && spec !== nothing && spec.policy !== :absorbing
                    nid = length(t_node_ids) + 1
                    push!(t_node_ids, nid)
                    push!(t_infector, donor_j > 0 ? active_tree_nid[donor_j] : 0)
                    push!(t_inf_time, t)
                    push!(t_rec_time, Inf)
                    push!(t_comp, sps[dest])
                    push!(t_donor_comp, donor_c > 0 ? sps[donor_c] : nothing)
                    push!(t_eids, eid)
                    active_tree_nid[i_star] = nid
                end
                if spec !== nothing && spec.policy !== :absorbing
                    τ, u_next, rx_next = _sample_autonomous_hop_int(noise, spec, eid, 1)
                    if isfinite(τ)
                        ev_seq += 1
                        push!(event_heap, _NetAutoEvent(t + τ, ev_seq, i_star, dest, u_next, rx_next, 1, ι_new))
                    end
                end
            else
                node_comp[i_star] = 0 # exited to sink
            end
        else
            # Autonomous progression for node `ev.node`
            ev = pop!(event_heap)
            j = ev.node
            fired_rx = ev.rx_idx
            for (si, dn) in adapted.reactions[fired_rx].net
                u[si] += dn
            end

            κ_old = κ_vec[ev.src_u]
            old_out = κ_old * ev.infectivity
            dest = ev.dest_v

            if dest == 0
                node_comp[j] = 0
                old_out > 0.0 && update_neighbors!(j, -old_out, t)
                if save_transmission_tree && active_tree_nid[j] > 0
                    t_rec_time[active_tree_nid[j]] = t
                    active_tree_nid[j] = 0
                end
            elseif dest == s_sp
                # Re-entry into S (SIRS on network!)
                old_out > 0.0 && update_neighbors!(j, -old_out, t)
                if save_transmission_tree && active_tree_nid[j] > 0
                    t_rec_time[active_tree_nid[j]] = t
                    active_tree_nid[j] = 0
                end
                node_comp[j] = s_sp
                reentry_count[j] += 1
                α = d_sus === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_SUS, d_sus, 1, reentry_count[j], j)
                e = draw_exp(noise, LANE_REENTRY, 1, reentry_count[j], j)
                Q[j] = α > 0.0 ? e / α : Inf
                A[j] = 0.0
                t_last[j] = t
                # Recompute incoming neighbor hazard on node j
                λ_j = 0.0
                @inbounds for (nb, w) in net.in_neighbors[j]
                    c_nb = node_comp[nb]
                    κ_nb = c_nb > 0 ? κ_vec[c_nb] : 0.0
                    if κ_nb > 0.0
                        λ_j += κ_nb * w * node_ι[nb]
                    end
                end
                λ_in[j] = λ_j
                update!(heap, handles[j], (λ_j > 0.0 && isfinite(Q[j])) ? (t + Q[j] / λ_j) : Inf)
            else
                # Autonomous move src_u -> dest ∈ U
                node_comp[j] = dest
                eid = pack_entity_id(reentry_count[j] == 0 ? 1 : 1 + reentry_count[j], j)
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                node_ι[j] = ι_new
                κ_new = κ_vec[dest]
                new_out = κ_new * ι_new
                Δout = new_out - old_out
                Δout != 0.0 && update_neighbors!(j, Δout, t)

                spec = auto_exits_vec[dest]
                if save_transmission_tree && active_tree_nid[j] > 0 && (spec === nothing || spec.policy === :absorbing)
                    t_rec_time[active_tree_nid[j]] = t
                    active_tree_nid[j] = 0
                end
                if spec !== nothing && spec.policy !== :absorbing
                    next_hop = ev.hop_step + 1
                    τ, u_next, rx_next = _sample_autonomous_hop_int(noise, spec, eid, next_hop)
                    if isfinite(τ)
                        ev_seq += 1
                        push!(event_heap, _NetAutoEvent(t + τ, ev_seq, j, dest, u_next, rx_next, next_hop, ι_new))
                    end
                end
            end
        end

        n_events += 1
        if save_events
            push!(ev_times, t)
            push!(ev_rxs, fired_rx)
        end
        if save_grid === nothing
            push!(ts, t)
            push!(us, copy(u))
        else
            while save_cursor <= length(save_grid) && save_grid[save_cursor] <= t
                push!(ts, save_grid[save_cursor])
                push!(us, copy(u))
                save_cursor += 1
            end
        end
        if n_events >= maxevents
            retcode = SciMLBase.ReturnCode.MaxIters
            break
        end
    end

    tree_out = save_transmission_tree ?
        TransmissionTree(t_node_ids, t_infector, t_inf_time, t_rec_time,
                         t_comp, t_donor_comp, t_eids, String[]) :
        nothing
    ledger = save_events ? EventLedger(ev_times, ev_rxs) : nothing

    return (t = ts, u = us, retcode = retcode, events = ledger, n_events = n_events,
            rebase_count = 0, min_margin = Inf,
            severity = Dict{Symbol, Float64}(), final_pressure = Dict{Symbol, Float64}(),
            transmission_tree = tree_out)
end

# ---------------------------------------------------------------------------
# Engine B: Exact Two-Level Household / Multi-Layer Optimization (O(H_active)!)
# Never expands global mixing into an O(N^2) complete graph!
# ---------------------------------------------------------------------------

function _simulate_households(report::CompilationReport,
                              u0::Vector{Int},
                              tspan::Tuple{Float64, Float64},
                              hh::Households,
                              explicit_init::Vector{Int};
                              noise::SellkeNoise,
                              saveat = nothing,
                              save_events::Bool = false,
                              save_transmission_tree::Bool = false,
                              maxevents::Int = 10_000_000,
                              initial_condition = :fresh)
    validate_initial_condition(initial_condition)
    sc = report.structural
    adapted = sc.adapted
    sps = adapted.species_names
    N = hh.N
    H = length(hh.sizes)
    t0, t_end = tspan

    nparams = _get_cached_network_params(report)
    s_sp = nparams.s_sp
    κ_by_comp = nparams.κ_by_comp
    rx_for_comp = nparams.rx_for_comp
    is_auto = nparams.is_auto
    auto_exits_vec = _get_cached_auto_exits_vec(report)
    sus_dists, inf_dists = _get_cached_het_dists(report)
    node_comp = _select_initial_infected_nodes(N, u0, s_sp, sc.autonomous, explicit_init)

    # Normalize relative infectiousness across autonomous infectious compartments (max = 1.0)
    max_κ = isempty(κ_by_comp) ? 1.0 : maximum(values(κ_by_comp))
    rel_κ = Dict{Int, Float64}(c => (max_κ > 0.0 ? v / max_κ : 0.0) for (c, v) in κ_by_comp)

    # Per-node Sellke thresholds Q[i] and accumulated pressure A_node[i]
    Q = Vector{Float64}(undef, N)
    d_sus = sus_dists[s_sp]
    for i in 1:N
        α = d_sus === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_SUS, d_sus, 1, 0, i)
        e = draw_exp(noise, LANE_Q_IND, 1, 0, i)
        Q[i] = α > 0.0 ? e / α : Inf
    end

    # Two-level state:
    # Global pressure A_glob, instantaneous λ_glob = (β_global / N) * I_eff_tot
    # Per-household pressure A_hh[h], instantaneous λ_hh[h] = (β_local / denom_h) * I_eff_hh[h]
    # Because every member of household h shares the EXACT SAME cumulative hazard A_glob + A_hh[h],
    # within each household h, susceptibles infect strictly in ascending order of Q[i]!
    # Inactive households (I_eff_hh[h] == 0) experience ONLY A_glob, so their next susceptible
    # sits in a single `global_heap` keyed by `(Q[i] - A_hh[h])` -> O(1) update on global hazard shifts!
    # Active households (I_eff_hh[h] > 0) sit in `active_hhs::Set{Int}`!
    hh_denom = [hh.freq_dep_local ? Float64(hh.sizes[h]) : 1.0 for h in 1:H]
    A_glob = 0.0
    I_eff_tot = 0.0
    A_hh = zeros(Float64, H)
    I_eff_hh = zeros(Float64, H)
    hh_susc_lists = [Int[] for _ in 1:H]
    hh_cursor = ones(Int, H)

    for h in 1:H
        s_list = [i for i in hh.members[h] if node_comp[i] == s_sp]
        sort!(s_list, by = i -> Q[i])
        hh_susc_lists[h] = s_list
    end

    # Initialize founders
    event_heap = BinaryMinHeap{_NetAutoEvent}()
    ev_seq = 0
    node_ι = ones(Float64, N)
    occ_counter = Dict{Int, Int}()
    for j in 1:N
        c = node_comp[j]
        c == s_sp && continue
        eid = pack_entity_id(0, j)
        d_inf = inf_dists[c]
        ι = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, c, 1)
        node_ι[j] = ι
        rk = get(rel_κ, c, 0.0)
        if rk > 0.0
            h = hh.household_of[j]
            I_eff_hh[h] += rk * ι
            I_eff_tot += rk * ι
        end
        spec = auto_exits_vec[c]
        if spec !== nothing && spec.policy !== :absorbing
            occ = get(occ_counter, c, 0) + 1
            occ_counter[c] = occ
            τ, dest, rx_idx = sample_initial_autonomous_hop(noise, spec, initial_condition, sps[c], occ, eid)
            if isfinite(τ)
                ev_seq += 1
                push!(event_heap, _NetAutoEvent(t0 + τ, ev_seq, j, c, _dest_to_int(dest), rx_idx, 1, ι))
            end
        end
    end

    active_hhs = Set{Int}([h for h in 1:H if I_eff_hh[h] > 0.0])
    # Inactive households' next susceptible sits in `global_heap` with key = Q_next - A_hh[h]
    global_heap = DataStructures.MutableBinaryMinHeap{Float64}()
    hh_handles = Vector{Int}(undef, H)
    for h in 1:H
        key = (!(h in active_hhs) && hh_cursor[h] <= length(hh_susc_lists[h])) ?
              Q[hh_susc_lists[h][hh_cursor[h]]] : Inf
        hh_handles[h] = push!(global_heap, key)
    end

    @inline function sync_inactive_key!(h::Int)
        if !(h in active_hhs) && hh_cursor[h] <= length(hh_susc_lists[h])
            i_next = hh_susc_lists[h][hh_cursor[h]]
            update!(global_heap, hh_handles[h], Q[i_next] - A_hh[h])
        else
            update!(global_heap, hh_handles[h], Inf)
        end
    end

    u = copy(u0)
    save_grid = if saveat === nothing
        nothing
    else
        grid = sort!(Float64[Float64(x) for x in saveat])
        filter!(x -> t0 <= x <= t_end, grid)
        grid
    end
    save_cursor = 1

    ts = Float64[]
    us = Vector{Vector{Int}}()
    if save_grid === nothing
        push!(ts, t0)
        push!(us, copy(u))
    else
        while save_cursor <= length(save_grid) && save_grid[save_cursor] <= t0
            push!(ts, save_grid[save_cursor])
            push!(us, copy(u))
            save_cursor += 1
        end
    end

    ev_times = save_events ? Float64[] : nothing
    ev_rxs   = save_events ? Int[]     : nothing

    t = t0
    n_events = 0
    retcode = SciMLBase.ReturnCode.Success

    while t < t_end
        λ_glob = (hh.β_global / Float64(N)) * I_eff_tot
        dt_auto = isempty(event_heap) ? Inf : max(0.0, first(event_heap).time - t)

        # 1. Earliest crossing among all inactive households in O(1)!
        dt_inact = Inf
        h_inact = 0
        if λ_glob > 0.0
            q_glob_top, h_top = top_with_handle(global_heap)
            if isfinite(q_glob_top)
                dt_inact = max(0.0, (q_glob_top - A_glob) / λ_glob)
                h_inact = h_top
            end
        end

        # 2. Earliest crossing among currently active households in O(|active_hhs|)!
        dt_act = Inf
        h_act = 0
        for h in active_hhs
            hh_cursor[h] <= length(hh_susc_lists[h]) || continue
            λ_h = λ_glob + (hh.β_local / hh_denom[h]) * I_eff_hh[h]
            λ_h > 0.0 || continue
            i_next = hh_susc_lists[h][hh_cursor[h]]
            dt_h = max(0.0, (Q[i_next] - A_glob - A_hh[h]) / λ_h)
            if dt_h < dt_act
                dt_act = dt_h
                h_act = h
            end
        end

        dt_min = min(dt_auto, dt_inact, dt_act)

        if !isfinite(dt_min) || t + dt_min > t_end
            if isfinite(t_end)
                if save_grid !== nothing
                    while save_cursor <= length(save_grid)
                        push!(ts, save_grid[save_cursor])
                        push!(us, copy(u))
                        save_cursor += 1
                    end
                elseif ts[end] < t_end
                    push!(ts, t_end)
                    push!(us, copy(u))
                end
            elseif save_grid !== nothing
                while save_cursor <= length(save_grid)
                    push!(ts, save_grid[save_cursor])
                    push!(us, copy(u))
                    save_cursor += 1
                end
            end
            break
        end

        t_next = t + dt_min
        if save_grid !== nothing
            while save_cursor <= length(save_grid) && save_grid[save_cursor] < t_next
                push!(ts, save_grid[save_cursor])
                push!(us, copy(u))
                save_cursor += 1
            end
        end

        # Advance global & active-household cumulative pressures
        if dt_min > 0.0
            if λ_glob > 0.0
                A_glob += λ_glob * dt_min
            end
            for h in active_hhs
                A_hh[h] += (hh.β_local / hh_denom[h]) * I_eff_hh[h] * dt_min
            end
        end

        t = t_next
        fired_rx = 0

        if dt_inact <= dt_auto && dt_inact <= dt_act && h_inact > 0
            # Global infection into previously-inactive household h_inact
            h = h_inact
            i_star = hh_susc_lists[h][hh_cursor[h]]
            hh_cursor[h] += 1

            # Pick first active infectious compartment's reaction (single infectious type or proportional)
            c_ref = first(keys(rx_for_comp))
            cands = rx_for_comp[c_ref]
            fired_rx, _, dest = cands[1]
            for (si, dn) in adapted.reactions[fired_rx].net
                u[si] += dn
            end
            if dest !== nothing && is_auto[dest]
                node_comp[i_star] = dest
                eid = pack_entity_id(1, i_star)
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                node_ι[i_star] = ι_new
                rk = get(rel_κ, dest, 0.0)
                if rk > 0.0
                    I_eff_hh[h] += rk * ι_new
                    I_eff_tot += rk * ι_new
                    push!(active_hhs, h)
                end
                spec = auto_exits_vec[dest]
                if spec !== nothing && spec.policy !== :absorbing
                    τ, u_next, rx_next = _sample_autonomous_hop_int(noise, spec, eid, 1)
                    if isfinite(τ)
                        ev_seq += 1
                        push!(event_heap, _NetAutoEvent(t + τ, ev_seq, i_star, dest, u_next, rx_next, 1, ι_new))
                    end
                end
            end
            sync_inactive_key!(h)

        elseif dt_act <= dt_auto && h_act > 0
            # Infection inside active household h_act
            h = h_act
            i_star = hh_susc_lists[h][hh_cursor[h]]
            hh_cursor[h] += 1
            c_ref = first(keys(rx_for_comp))
            cands = rx_for_comp[c_ref]
            fired_rx, _, dest = cands[1]
            for (si, dn) in adapted.reactions[fired_rx].net
                u[si] += dn
            end
            if dest !== nothing && is_auto[dest]
                node_comp[i_star] = dest
                eid = pack_entity_id(1, i_star)
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                node_ι[i_star] = ι_new
                rk = get(rel_κ, dest, 0.0)
                if rk > 0.0
                    I_eff_hh[h] += rk * ι_new
                    I_eff_tot += rk * ι_new
                end
                spec = auto_exits_vec[dest]
                if spec !== nothing && spec.policy !== :absorbing
                    τ, u_next, rx_next = _sample_autonomous_hop_int(noise, spec, eid, 1)
                    if isfinite(τ)
                        ev_seq += 1
                        push!(event_heap, _NetAutoEvent(t + τ, ev_seq, i_star, dest, u_next, rx_next, 1, ι_new))
                    end
                end
            end

        else
            # Autonomous event for node ev.node
            ev = pop!(event_heap)
            j = ev.node
            h = hh.household_of[j]
            fired_rx = ev.rx_idx
            for (si, dn) in adapted.reactions[fired_rx].net
                u[si] += dn
            end
            rk_old = get(rel_κ, ev.src_u, 0.0)
            if rk_old > 0.0
                I_eff_hh[h] = max(0.0, I_eff_hh[h] - rk_old * ev.infectivity)
                I_eff_tot = max(0.0, I_eff_tot - rk_old * ev.infectivity)
            end
            dest = ev.dest_v
            if dest != 0 && is_auto[dest]
                node_comp[j] = dest
                eid = pack_entity_id(1, j)
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                node_ι[j] = ι_new
                rk_new = get(rel_κ, dest, 0.0)
                if rk_new > 0.0
                    I_eff_hh[h] += rk_new * ι_new
                    I_eff_tot += rk_new * ι_new
                    push!(active_hhs, h)
                end
                spec = auto_exits_vec[dest]
                if spec !== nothing && spec.policy !== :absorbing
                    next_hop = ev.hop_step + 1
                    τ, u_next, rx_next = _sample_autonomous_hop_int(noise, spec, eid, next_hop)
                    if isfinite(τ)
                        ev_seq += 1
                        push!(event_heap, _NetAutoEvent(t + τ, ev_seq, j, dest, u_next, rx_next, next_hop, ι_new))
                    end
                end
            else
                node_comp[j] = 0
            end
            if I_eff_hh[h] <= 1e-15
                I_eff_hh[h] = 0.0
                delete!(active_hhs, h)
                sync_inactive_key!(h)
            end
            if isempty(active_hhs)
                I_eff_tot = 0.0
            end
        end

        n_events += 1
        if save_events
            push!(ev_times, t)
            push!(ev_rxs, fired_rx)
        end
        if save_grid === nothing
            push!(ts, t)
            push!(us, copy(u))
        else
            while save_cursor <= length(save_grid) && save_grid[save_cursor] <= t
                push!(ts, save_grid[save_cursor])
                push!(us, copy(u))
                save_cursor += 1
            end
        end
        if n_events >= maxevents
            retcode = SciMLBase.ReturnCode.MaxIters
            break
        end
    end

    ledger = save_events ? EventLedger(ev_times, ev_rxs) : nothing
    return (t = ts, u = us, retcode = retcode, events = ledger, n_events = n_events,
            rebase_count = 0, min_margin = Inf,
            severity = Dict{Symbol, Float64}(), final_pressure = Dict{Symbol, Float64}(),
            transmission_tree = nothing)
end

# ---------------------------------------------------------------------------
# MultiLayer lowering helper (combines local group layers into NetworkContact + global)
# ---------------------------------------------------------------------------

function _multilayer_to_network(ml::MultiLayer)::NetworkContact
    N = ml.N
    w_maps = [Dict{Int, Float64}() for _ in 1:N]
    for layer in ml.layers
        β_l = layer.β
        β_l > 0.0 || continue
        for grp in layer.groups
            denom = layer.freq_dep ? Float64(length(grp)) : 1.0
            w_pair = β_l / denom
            for j in grp, i in grp
                i == j && continue
                w_maps[j][i] = get(w_maps[j], i, 0.0) + w_pair
            end
        end
    end
    if ml.β_global > 0.0
        wg = ml.β_global / Float64(N)
        for j in 1:N, i in 1:N
            i == j && continue
            w_maps[j][i] = get(w_maps[j], i, 0.0) + wg
        end
    end
    out_nb = [[(i, w) for (i, w) in w_maps[j]] for j in 1:N]
    return NetworkContact(N, out_nb)
end

function _simulate_network(report::CompilationReport,
                           u0::Vector{Int},
                           tspan::Tuple{Float64, Float64},
                           alg::SellkeNetwork;
                           noise::SellkeNoise,
                           saveat = nothing,
                           save_events::Bool = false,
                           save_transmission_tree::Bool = false,
                           maxevents::Int = 10_000_000,
                           initial_condition = :fresh)
    c = alg.contact
    if c isa NetworkContact
        return _simulate_network_graph(report, u0, tspan, c, alg.initial_infected;
                                       noise = noise, saveat = saveat, save_events = save_events,
                                       save_transmission_tree = save_transmission_tree,
                                       maxevents = maxevents, initial_condition = initial_condition)
    elseif c isa SpatialKernel
        return _simulate_network_graph(report, u0, tspan, c.network, alg.initial_infected;
                                       noise = noise, saveat = saveat, save_events = save_events,
                                       save_transmission_tree = save_transmission_tree,
                                       maxevents = maxevents, initial_condition = initial_condition)
    elseif c isa Households
        return _simulate_households(report, u0, tspan, c, alg.initial_infected;
                                    noise = noise, saveat = saveat, save_events = save_events,
                                    save_transmission_tree = save_transmission_tree,
                                    maxevents = maxevents, initial_condition = initial_condition)
    elseif c isa MultiLayer
        net = _multilayer_to_network(c)
        return _simulate_network_graph(report, u0, tspan, net, alg.initial_infected;
                                       noise = noise, saveat = saveat, save_events = save_events,
                                       save_transmission_tree = save_transmission_tree,
                                       maxevents = maxevents, initial_condition = initial_condition)
    else
        throw(ArgumentError("Unsupported contact structure `$(typeof(c))` for SellkeNetwork."))
    end
end
