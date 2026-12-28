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
re-entry (SIRS), and exact neighbor-weighted `save_transmission_tree = true` (supported for
`NetworkContact`, `SpatialKernel`, and `MultiLayer`; `Households` does not record a
transmission tree).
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
    raw_time::Float64
    enter_time::Float64
end

_NetAutoEvent(time::Float64, seq::Int, node::Int, src_u::Int, dest_v::Int, rx_idx::Int, hop_step::Int, infectivity::Float64) =
    _NetAutoEvent(time, seq, node, src_u, dest_v, rx_idx, hop_step, infectivity, time, -Inf)

_NetAutoEvent(time::Float64, seq::Int, node::Int, src_u::Int, dest_v::Int, rx_idx::Int, hop_step::Int, infectivity::Float64, raw_time::Float64) =
    _NetAutoEvent(time, seq, node, src_u, dest_v, rx_idx, hop_step, infectivity, raw_time, -Inf)

function Base.isless(a::_NetAutoEvent, b::_NetAutoEvent)
    a.time != b.time && return a.time < b.time
    za = a.time <= a.enter_time
    zb = b.time <= b.enter_time
    za != zb && return za
    return a.seq < b.seq
end

@inline function _safe_q_threshold(e::Float64, α::Float64, base::Float64 = 0.0)::Float64
    α > 0.0 || return Inf
    q_raw = e / α
    (isfinite(q_raw) && !(q_raw == 0.0 && e > 0.0 && isfinite(α))) || return Inf
    base == 0.0 && return q_raw
    isfinite(base) || return Inf
    q_tot = base + q_raw
    return (isfinite(q_tot) && (e == 0.0 || q_tot > base)) ? q_tot : Inf
end

@inline function _pack_node_visit_eid(visit::Int, node_id::Int)::UInt64
    if 0 <= visit <= 0xffff && 0 <= node_id <= 0x0000_ffff_ffff_ffff
        return pack_entity_id(visit, node_id)
    end
    z = (UInt64(visit) * 0x9e3779b97f4a7c15) ⊻ (UInt64(node_id) * 0xbf58476d1ce4e5b9)
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

# Extract per-compartment linear infection coefficients κ_c and destination distribution
function _extract_network_infection_params(report::CompilationReport)
    sc = report.structural
    adapted = sc.adapted
    sps = adapted.species
    subs_map = Dict{Any, Any}(p => v for (p, v) in report.param_values)

    if report.level === :rtc || report.level === :unsupported ||
       any(r -> sc.reaction_kinds[r] === :general_rtc, report.active_reactions)
        throw(ArgumentError("SellkeNetwork does not support multi-body / higher-order reactions (`:rtc` level); use `SellkeRTC()` for well-mixed higher-order models."))
    end

    if !adapted.is_autonomous || any(rx -> rx.time_dependent, adapted.reactions)
        throw(ArgumentError("SellkeNetwork supports autonomous models only (no explicit time-dependent hazards)."))
    end
    if any(r -> sc.reaction_kinds[r] === :entry, report.active_reactions)
        throw(ArgumentError("SellkeNetwork does not support open-population spontaneous entry channels (`∅ --> X`); use `SellkeIndividual()` or `SellkeDiscrete()` for well-mixed open populations."))
    end
    if _get_cached_infectivity_kernels(report) !== nothing
        throw(ArgumentError("SellkeNetwork does not support `@infectivity` age-of-infection renewal kernels; use `SellkeHybrid()` or `SellkeDiscrete()`."))
    end
    if !isempty(_compile_driven_thresholds(report))
        throw(ArgumentError("SellkeNetwork does not support generalized `[threshold = Dist]` clocks; use `SellkeIndividual()` or `SellkeHybrid()`."))
    end

    active_driven = [d for d in sc.driven if any(r -> sc.reaction_sources[r] == d, report.active_reactions)]
    if isempty(active_driven) && length(sc.driven) == 1
        active_driven = [sc.driven[1]]
    end
    length(active_driven) == 1 ||
        throw(ArgumentError("SellkeNetwork currently requires a single susceptible (driven) compartment; got $(adapted.species_names[active_driven])."))
    s_sp = active_driven[1]

    # Collect active infection reactions from s_sp and extract linear κ_c for each autonomous species c
    auto_set = Set(sc.autonomous)
    out_rxs = [r for r in report.active_reactions if sc.reaction_sources[r] == s_sp]
    κ_by_comp = Dict{Int, Float64}()
    rx_for_comp = Dict{Int, Vector{Tuple{Int, Float64, Union{Int, Nothing}}}}() # c => [(r_idx, coeff, dest)]

    for r in out_rxs
        # G06: Identify donor species from structural symbolic hazard BEFORE numerical substitution
        # so zero-valued touched transmission parameters (β = 0) preserve donor & candidate metadata.
        h_raw = sc.per_capita_hazards[r]
        raw_vars = Symbolics.get_variables(h_raw)
        deps = [si for (si, sp) in enumerate(sps) if (si in auto_set) && any(v -> isequal(v, sp), raw_vars)]
        length(deps) == 1 ||
            throw(ArgumentError("SellkeNetwork requires pairwise linear infection reactions from `$(adapted.species_names[s_sp])`; reaction `$(adapted.reactions[r].id)` depends on $(adapted.species_names[deps])."))
        c_sp = deps[1]
        h_sub = Symbolics.substitute(h_raw, subs_map)
        coeff = if _is_symbolically_zero(h_sub)
            0.0
        else
            ok, coeff_ex = _linear_factor_in(h_sub, sps[c_sp])
            ok ? _extract_const_float(coeff_ex) : nothing
        end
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
    p = Base.@lock c.lock get(c.driven_plans, :__network__, nothing)
    p !== nothing && return p::_NetworkInfParams
    return Base.@lock _SYMBOLICS_LOCK begin
        p2 = Base.@lock c.lock get(c.driven_plans, :__network__, nothing)
        p2 !== nothing && return p2::_NetworkInfParams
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
        Base.@lock c.lock begin
            c.driven_plans[:__network__] = res
        end
        res
    end
end

function _select_initial_infected_nodes(N::Int, u0::Vector{Int}, s_sp::Int,
                                        auto_list::Vector{Int}, explicit::Vector{Int},
                                        counter_indices::Vector{Int} = Int[])
    # Build node_init_comp::Vector{Int} (species index for each node 1..N)
    counter_set = isempty(counter_indices) ? nothing : Set(counter_indices)
    total_pop = counter_set === nothing ? sum(u0) :
                sum(u0[i] for i in eachindex(u0) if !(i in counter_set); init = 0)
    total_pop == N ||
        throw(ArgumentError("Sum of non-counter u0 ($total_pop) must equal contact structure population size N=$N."))
    node_comp = fill(s_sp, N)
    non_s = Int[]
    seen_non_s = falses(length(u0))
    for u_idx in auto_list
        (u_idx == s_sp || (counter_set !== nothing && u_idx in counter_set)) && continue
        seen_non_s[u_idx] = true
        for _ in 1:u0[u_idx]
            push!(non_s, u_idx)
        end
    end
    for u_idx in eachindex(u0)
        (u_idx == s_sp || seen_non_s[u_idx] || (counter_set !== nothing && u_idx in counter_set)) && continue
        for _ in 1:u0[u_idx]
            push!(non_s, u_idx)
        end
    end
    n_non_s = length(non_s)
    if !isempty(explicit)
        length(explicit) == n_non_s ||
            throw(ArgumentError("`initial_infected` length ($(length(explicit))) must match total initial non-susceptible count ($n_non_s)."))
        allunique(explicit) ||
            throw(ArgumentError("`initial_infected` contains duplicate node indices."))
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

function _compute_network_inf_subsystem(sc::StructuralClassification,
                                        auto_exits_vec::Vector{Union{Nothing, CompiledAutonomousExit}},
                                        κ_by_comp::Dict{Int, Float64};
                                        active_rxs::Union{Nothing, AbstractVector{Int}} = nothing,
                                        include_zero_donors::Bool = false)::BitVector
    n_sp = length(sc.adapted.species)
    in_sub = falses(n_sp)
    queue = Int[]
    for (sp, v) in κ_by_comp
        if (v > 0.0 || include_zero_donors) && !in_sub[sp]
            in_sub[sp] = true
            push!(queue, sp)
        end
    end
    rev_adj = [Int[] for _ in 1:n_sp]
    for u_idx in sc.autonomous
        spec = auto_exits_vec[u_idx]
        spec === nothing && continue
        for r_idx in spec.rx_idxs
            d = sc.reaction_dests[r_idx]
            if d !== nothing && d != u_idx
                push!(rev_adj[d], u_idx)
            end
        end
        for r_idx in spec.branch_rx_idxs
            d = sc.reaction_dests[r_idx]
            if d !== nothing && d != u_idx
                push!(rev_adj[d], u_idx)
            end
        end
        for r_idx in spec.ext_rx_idxs
            d = sc.reaction_dests[r_idx]
            if d !== nothing && d != u_idx
                push!(rev_adj[d], u_idx)
            end
        end
    end
    # G07: When scheduled parameter interventions may activate currently-zero autonomous
    # progression reactions (e.g. σ: 0 -> 1 in SEIR), include all active_rxs edges in reachability.
    if active_rxs !== nothing
        auto_set = Set(sc.autonomous)
        for r_idx in active_rxs
            src = sc.reaction_sources[r_idx]
            dst = sc.reaction_dests[r_idx]
            if src !== nothing && dst !== nothing && (src in auto_set) && dst != src
                push!(rev_adj[dst], src)
            end
        end
    end
    head = 1
    while head <= length(queue)
        cur = queue[head]
        head += 1
        for prev in rev_adj[cur]
            if !in_sub[prev]
                in_sub[prev] = true
                push!(queue, prev)
            end
        end
    end
    return in_sub
end

# ---------------------------------------------------------------------------
# Engine A: Bootsma & van Boven (2026) Indexed Min-Heap on NetworkContact / SpatialKernel
# Also supports optional O(N) two-level global mixing (`β_global > 0`) for MultiLayer!
# ---------------------------------------------------------------------------

# Overflow-safe max-scaled relative compartment infectivities for Households/MultiLayer/normalized contact
function _compute_rel_κ_vec(rx_for_comp::Dict{Int, Vector{Tuple{Int, Float64, Union{Int, Nothing}}}}, n_sp::Int)::Vector{Float64}
    rel_κ = zeros(Float64, n_sp)
    max_coeff = 0.0
    for cands in values(rx_for_comp)
        for (_, coeff, _) in cands
            coeff > max_coeff && (max_coeff = coeff)
        end
    end
    max_coeff > 0.0 || return rel_κ
    max_scaled = 0.0
    for (c, cands) in rx_for_comp
        s = 0.0
        for (_, coeff, _) in cands
            coeff > 0.0 && (s += coeff / max_coeff)
        end
        rel_κ[c] = s
        s > max_scaled && (max_scaled = s)
    end
    if max_scaled > 0.0
        @inbounds for i in 1:n_sp
            rel_κ[i] /= max_scaled
        end
    end
    return rel_κ
end

@inline function _draw_weighted_cand(noise::AbstractSellkeNoise,
                                     cands::Vector{Tuple{Int, Float64, Union{Int, Nothing}}},
                                     eid::UInt64, sub_id::Integer, step::Integer)
    n = length(cands)
    n == 1 && return @inbounds cands[1]
    w_max = 0.0
    @inbounds for k in 1:n
        wk = cands[k][2]
        wk > w_max && (w_max = wk)
    end
    w_max > 0.0 || error("Weighted candidate draw requires strictly positive weight sum.")
    tot = 0.0
    @inbounds for k in 1:n
        wk = cands[k][2]
        wk > 0.0 && (tot += wk / w_max)
    end
    tot > 0.0 || error("Weighted candidate draw requires strictly positive weight sum.")
    u = draw_uniform(noise, LANE_BRANCH, eid, sub_id, step) * tot
    acc = 0.0
    last_pos = 1
    @inbounds for k in 1:n
        wk = cands[k][2]
        if wk > 0.0
            last_pos = k
            acc += wk / w_max
            if u <= acc
                return cands[k]
            end
        end
    end
    return @inbounds cands[last_pos]
end

function _founder_occ_order(N::Int, node_comp::Vector{Int}, s_sp::Int, explicit_init::Vector{Int})::Vector{Int}
    occ_of_node = zeros(Int, N)
    occ_cnt = Dict{Int, Int}()
    if !isempty(explicit_init)
        for j in explicit_init
            c = node_comp[j]
            c == s_sp && continue
            occ = get(occ_cnt, c, 0) + 1
            occ_cnt[c] = occ
            occ_of_node[j] = occ
        end
    end
    for j in 1:N
        occ_of_node[j] > 0 && continue
        c = node_comp[j]
        c == s_sp && continue
        occ = get(occ_cnt, c, 0) + 1
        occ_cnt[c] = occ
        occ_of_node[j] = occ
    end
    return occ_of_node
end

function _simulate_network_graph(report::CompilationReport,
                                 u0::Vector{Int},
                                 tspan::Tuple{Float64, Float64},
                                 net::NetworkContact,
                                 explicit_init::Vector{Int};
                                 noise::AbstractSellkeNoise,
                                 saveat = nothing,
                                 save_events::Bool = false,
                                 save_transmission_tree::Bool = false,
                                 maxevents::Int = 10_000_000,
                                 initial_condition = :fresh,
                                 β_global::Float64 = 0.0,
                                 normalize_κ::Bool = false,
                                 local_w_exp::Int = 0)
    sc = report.structural
    adapted = sc.adapted
    validate_initial_history(initial_condition, adapted, u0)
    sps = adapted.species_names
    n_sp = length(sps)
    N = net.N
    t0, t_end = tspan
    (isfinite(t0) && t_end >= t0) ||
        throw(ArgumentError("Invalid tspan ($t0, $t_end)."))

    nparams = _get_cached_network_params(report)
    s_sp = nparams.s_sp
    κ_scale = 1.0
    κ_vec = if normalize_κ
        _compute_rel_κ_vec(nparams.rx_for_comp, n_sp)
    elseif any(!isfinite, nparams.κ_vec)
        max_c = 0.0
        for cands in values(nparams.rx_for_comp)
            for (_, coeff, _) in cands
                coeff > max_c && (max_c = coeff)
            end
        end
        if max_c > 0.0
            κ_scale = max_c
            kv = zeros(Float64, n_sp)
            for (c, cands) in nparams.rx_for_comp
                s = 0.0
                for (_, coeff, _) in cands
                    coeff > 0.0 && (s += coeff / max_c)
                end
                kv[c] = s
            end
            kv
        else
            nparams.κ_vec
        end
    else
        nparams.κ_vec
    end
    rx_for_comp = nparams.rx_for_comp
    is_auto = nparams.is_auto
    auto_exits_vec = _get_cached_auto_exits_vec(report)
    sus_dists, inf_dists = _get_cached_het_dists(report)
    node_comp = _select_initial_infected_nodes(N, u0, s_sp, sc.autonomous, explicit_init, sc.counter_indices)
    in_inf_sub = _compute_network_inf_subsystem(sc, auto_exits_vec, nparams.κ_by_comp)

    has_global = β_global > 0.0
    bg_per_N_v, bg_per_N_e = if has_global
        mβ, eβ = frexp(β_global)
        mN, eN = frexp(Float64(N))
        _lr_me_norm(mβ / mN, eβ - eN)
    else
        (0.0, 0)
    end

    # Structure-of-Arrays per-node state (Bootsma & van Boven 2026)
    Q = Vector{Float64}(undef, N)
    A = zeros(Float64, N)              # local accumulated hazard (plus global when !has_global)
    t_last = fill(t0, N)
    λ_in = zeros(Float64, N)
    λ_in_v = zeros(Float64, N)
    λ_in_e = zeros(Int, N)
    λ_in_peak_v = zeros(Float64, N)
    λ_in_peak_e = zeros(Int, N)
    inf_nb_count = zeros(Int, N)       # exact count of active infectious in-neighbors (eliminates 1e-15 clamp!)
    node_ι = ones(Float64, N)
    node_eid = Vector{UInt64}(undef, N)
    reentry_count = zeros(Int, N)

    # For !has_global: single indexed heap of projected crossing times t_proj[i]
    # For has_global: inactive local nodes (inf_nb_count[i] == 0) sit in `heap` keyed by Q[i] - A[i];
    # active local nodes (inf_nb_count[i] > 0) sit in dense swap-remove `active_local_nodes`!
    heap = DataStructures.MutableBinaryMinHeap{Float64}()
    handles = Vector{Int}(undef, N)
    ov_glob_heap = has_global ? DataStructures.MutableBinaryMinHeap{Float64}() : nothing
    ov_glob_handles = has_global ? Vector{Int}(undef, N) : Int[]
    active_local_nodes = Int[]
    active_local_pos = zeros(Int, N)

    @inline function _add_active_local!(i::Int)
        if active_local_pos[i] == 0
            push!(active_local_nodes, i)
            active_local_pos[i] = length(active_local_nodes)
            update!(heap, handles[i], Inf)
            if has_global
                update!(ov_glob_heap::DataStructures.MutableBinaryMinHeap{Float64}, ov_glob_handles[i], Inf)
            end
        end
    end

    @inline function _rem_active_local!(i::Int)
        pos = active_local_pos[i]
        if pos > 0
            last_node = active_local_nodes[end]
            if pos != length(active_local_nodes)
                active_local_nodes[pos] = last_node
                active_local_pos[last_node] = pos
            end
            pop!(active_local_nodes)
            active_local_pos[i] = 0
        end
    end

    # Global infectious node tracking (used only when has_global): O(log I) via _FenwickPool!
    # R24-H3 & R24-H15: Mantissa-exponent A_glob and I_glob_tot prevent overflow & stuck-Inf totals.
    A_glob = 0.0
    A_glob_v_ref = Ref(0.0)
    A_glob_e_ref = Ref(0)
    I_glob_v_ref = Ref(0.0)
    I_glob_e_ref = Ref(0)
    I_glob_peak_v_ref = Ref(0.0)
    I_glob_peak_e_ref = Ref(0)
    inf_nodes = Int[]
    inf_node_pos = zeros(Int, N)
    inf_node_wv = zeros(Float64, N)
    inf_node_we = zeros(Int, N)
    glob_fenwick = has_global ? _FenwickPool(max(16, min(N, 256))) : nothing

    @inline function _rebuild_glob_tot!()
        tv, te = 0.0, 0
        @inbounds for j_g in inf_nodes
            wv_j = inf_node_wv[j_g]
            if wv_j > 0.0
                tv, te = _lr_me_add(tv, te, wv_j, inf_node_we[j_g])
            end
        end
        I_glob_v_ref[] = tv
        I_glob_e_ref[] = te
        I_glob_peak_v_ref[] = tv
        I_glob_peak_e_ref[] = te
        return nothing
    end

    @inline function _set_glob_inf!(j::Int, wv_new::Float64, we_new::Int)
        has_global || return
        wv_old = inf_node_wv[j]
        we_old = inf_node_we[j]
        inf_node_wv[j] = wv_new
        inf_node_we[j] = we_new
        pos = inf_node_pos[j]
        if wv_new > 0.0
            if pos == 0
                push!(inf_nodes, j)
                inf_node_pos[j] = length(inf_nodes)
            end
            w_f = _lr_me_to_f64(wv_new, we_new)
            _fenwick_insert!(glob_fenwick::_FenwickPool, j, isfinite(w_f) ? w_f : Inf)
        elseif pos > 0
            last_j = inf_nodes[end]
            if pos != length(inf_nodes)
                inf_nodes[pos] = last_j
                inf_node_pos[last_j] = pos
            end
            pop!(inf_nodes)
            inf_node_pos[j] = 0
            _fenwick_remove!(glob_fenwick::_FenwickPool, j)
        end
        if isempty(inf_nodes)
            I_glob_v_ref[] = 0.0; I_glob_e_ref[] = 0
            I_glob_peak_v_ref[] = 0.0; I_glob_peak_e_ref[] = 0
        else
            tv, te = I_glob_v_ref[], I_glob_e_ref[]
            if wv_old > 0.0
                tv, te = _lr_me_sub_nonneg(tv, te, wv_old, we_old)
            end
            if wv_new > 0.0
                tv, te = _lr_me_add(tv, te, wv_new, we_new)
            end
            I_glob_v_ref[] = tv; I_glob_e_ref[] = te
            if _lr_me_gt(tv, te, I_glob_peak_v_ref[], I_glob_peak_e_ref[])
                I_glob_peak_v_ref[] = tv; I_glob_peak_e_ref[] = te
            elseif wv_old > 0.0 && _lr_me_small_ratio(tv, te, I_glob_peak_v_ref[], I_glob_peak_e_ref[])
                _rebuild_glob_tot!()
            end
        end
    end

    d_sus = sus_dists[s_sp]
    node_α = ones(Float64, N)
    node_e = zeros(Float64, N)
    A_val = zeros(Float64, N)
    A_exp = zeros(Int, N)
    A_glob_base_v = has_global ? zeros(Float64, N) : Float64[]
    A_glob_base_e = has_global ? zeros(Int, N) : Int[]
    for i in 1:N
        α = d_sus === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_SUS, d_sus, 1, 0, i)
        e = draw_exp(noise, LANE_Q_IND, 1, 0, i)
        node_α[i] = α
        node_e[i] = e
        Q[i] = _safe_q_threshold(e, α)
        handles[i] = push!(heap, Inf)
        if has_global
            ov_glob_handles[i] = push!(ov_glob_heap::DataStructures.MutableBinaryMinHeap{Float64}, Inf)
        end
        node_eid[i] = pack_entity_id(0, i)
    end
    @inline function _ov_glob_key(i::Int)::Float64
        (node_α[i] > 0.0 && isfinite(node_e[i])) || return Inf
        acc_loc = A_val[i] == 0.0 ? 0.0 : _fs_safe_prod3_exp(node_α[i], A_val[i], 1.0, A_exp[i])
        e_left = max(0.0, node_e[i] - acc_loc)
        inc_v, inc_e = if e_left > 0.0
            me, ee = frexp(e_left); mα, eα = frexp(node_α[i])
            _lr_me_norm(me / mα, ee - eα)
        else
            (0.0, 0)
        end
        tv, te = _lr_me_add(A_glob_base_v[i], A_glob_base_e[i], inc_v, inc_e)
        return tv > 0.0 ? (log(tv) + Float64(te) * log(2.0)) : -Inf
    end
    @inline function _node_dt_from_hazard(i::Int, λ_v::Float64, λ_e::Int, use_glob::Bool = false)::Float64
        λ_v > 0.0 || return Inf
        if isfinite(Q[i])
            rem_q = if use_glob
                dg = A_glob - _lr_me_to_f64(A_glob_base_v[i], A_glob_base_e[i])
                max(0.0, (Q[i] - (A_glob_base_v[i] > 0.0 ? _lr_me_to_f64(A_glob_base_v[i], A_glob_base_e[i]) : 0.0)) - dg - A[i])
            else
                max(0.0, Q[i] - A[i])
            end
            rem_q == 0.0 && return 0.0
            rv, re = _lr_me_mul(λ_v, λ_e, κ_scale, 0)
            return _lr_me_div_rate(rem_q, rv, re)
        elseif node_α[i] > 0.0 && isfinite(node_e[i])
            acc_loc = A_val[i] == 0.0 ? 0.0 : _fs_safe_prod3_exp(node_α[i], A_val[i], 1.0, A_exp[i])
            acc_glob = if use_glob && A_glob_v_ref[] > 0.0
                dgv, dge = _lr_me_sub_nonneg(A_glob_v_ref[], A_glob_e_ref[], A_glob_base_v[i], A_glob_base_e[i])
                dgv > 0.0 ? _fs_safe_prod3_exp(node_α[i], dgv, 1.0, dge) : 0.0
            else
                0.0
            end
            e_rem = max(0.0, node_e[i] - acc_loc - acc_glob)
            e_rem == 0.0 && return 0.0
            rv, re = _lr_me_mul(λ_v, λ_e, κ_scale, 0)
            rv, re = _lr_me_mul(rv, re, node_α[i], 0)
            return _lr_me_div_rate(e_rem, rv, re)
        end
        return Inf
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
    occ_of_node = _founder_occ_order(N, node_comp, s_sp, explicit_init)
    for j in 1:N
        c = node_comp[j]
        c == s_sp && continue
        eid = pack_entity_id(0, j)
        node_eid[j] = eid
        d_inf = inf_dists[c]
        ι = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, c, 1)
        node_ι[j] = ι
        κ_c = κ_vec[c]
        if κ_c > 0.0 && ι > 0.0
            gwv, gwe = _lr_me_mul(κ_c, 0, ι, 0)
            _set_glob_inf!(j, gwv, gwe)
            for (i, w) in net.out_neighbors[j]
                if node_comp[i] == s_sp && w > 0.0
                    ewv, ewe = _lr_me_mul(gwv, gwe, w, local_w_exp)
                    lv, le = _lr_me_add(λ_in_v[i], λ_in_e[i], ewv, ewe)
                    λ_in_v[i] = lv; λ_in_e[i] = le
                    λ_in[i] = _lr_me_to_f64(lv, le)
                    if _lr_me_gt(lv, le, λ_in_peak_v[i], λ_in_peak_e[i])
                        λ_in_peak_v[i] = lv; λ_in_peak_e[i] = le
                    end
                    inf_nb_count[i] += 1
                end
            end
        end
        spec = auto_exits_vec[c]
        if save_transmission_tree && in_inf_sub[c]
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
            occ = occ_of_node[j]
            τ, dest, rx_idx = sample_initial_autonomous_hop(noise, spec, initial_condition, sps[c], occ, eid, t0)
            if isfinite(τ)
                ev_seq += 1
                push!(event_heap, _NetAutoEvent(t0 + τ, ev_seq, j, c, _dest_to_int(dest), rx_idx, 1, ι, t0 + τ, t0))
            end
        end
    end

    # Populate initial heap / active_local_nodes
    if !has_global
        for i in 1:N
            if node_comp[i] == s_sp && λ_in_v[i] > 0.0 && (isfinite(Q[i]) || (node_α[i] > 0.0 && isfinite(node_e[i])))
                dt_i = _node_dt_from_hazard(i, λ_in_v[i], λ_in_e[i], false)
                update!(heap, handles[i], t0 + dt_i)
            end
        end
    else
        for i in 1:N
            if node_comp[i] == s_sp && (isfinite(Q[i]) || (node_α[i] > 0.0 && isfinite(node_e[i])))
                if inf_nb_count[i] > 0 && λ_in_v[i] > 0.0
                    _add_active_local!(i)
                elseif isfinite(Q[i])
                    update!(heap, handles[i], Q[i])
                else
                    update!(ov_glob_heap::DataStructures.MutableBinaryMinHeap{Float64}, ov_glob_handles[i], _ov_glob_key(i))
                end
            end
        end
    end

    @inline function _recompute_λ_in_me(i::Int)::Tuple{Float64, Int}
        sv, se = 0.0, 0
        @inbounds for (nb, w) in net.in_neighbors[i]
            c_nb = node_comp[nb]
            if c_nb > 0
                κ_nb = κ_vec[c_nb]
                ι_nb = node_ι[nb]
                if κ_nb > 0.0 && ι_nb > 0.0 && w > 0.0
                    ev, ee = _lr_me_mul(κ_nb, 0, ι_nb, 0)
                    ev, ee = _lr_me_mul(ev, ee, w, local_w_exp)
                    sv, se = _lr_me_add(sv, se, ev, ee)
                end
            end
        end
        return (sv, se)
    end

    # Helper: update all susceptible neighbors of node `j` using mantissa-exponent arithmetic (no overflow/underflow!)
    @inline function update_neighbors!(j::Int, κ_old::Float64, ι_old::Float64,
                                       κ_new::Float64, ι_new::Float64, Δcnt::Int, t_now::Float64)
        has_old = (κ_old > 0.0 && ι_old > 0.0)
        has_new = (κ_new > 0.0 && ι_new > 0.0)
        (!has_old && !has_new && Δcnt == 0) && return
        ov_base, oe_base = has_old ? _lr_me_mul(κ_old, 0, ι_old, 0) : (0.0, 0)
        nv_base, ne_base = has_new ? _lr_me_mul(κ_new, 0, ι_new, 0) : (0.0, 0)
        for (i, w) in net.out_neighbors[j]
            node_comp[i] == s_sp || continue
            if !has_global
                dt_i = t_now - t_last[i]
                if dt_i > 0.0 && λ_in_v[i] > 0.0
                    dav, dae = _lr_me_mul(λ_in_v[i], λ_in_e[i], κ_scale, 0)
                    dav, dae = _lr_me_mul(dav, dae, dt_i, 0)
                    A_val[i], A_exp[i] = _lr_me_add(A_val[i], A_exp[i], dav, dae)
                    A[i] = _lr_me_to_f64(A_val[i], A_exp[i])
                end
                t_last[i] = t_now
            end
            inf_nb_count[i] += Δcnt
            if inf_nb_count[i] <= 0
                inf_nb_count[i] = 0
                λ_in_v[i] = 0.0; λ_in_e[i] = 0
                λ_in_peak_v[i] = 0.0; λ_in_peak_e[i] = 0
                λ_in[i] = 0.0
            else
                lv, le = λ_in_v[i], λ_in_e[i]
                if has_old && w > 0.0
                    wov, woe = _lr_me_mul(ov_base, oe_base, w, local_w_exp)
                    lv, le = _lr_me_sub_nonneg(lv, le, wov, woe)
                end
                if has_new && w > 0.0
                    wnv, wne = _lr_me_mul(nv_base, ne_base, w, local_w_exp)
                    lv, le = _lr_me_add(lv, le, wnv, wne)
                end
                if _lr_me_gt(lv, le, λ_in_peak_v[i], λ_in_peak_e[i])
                    λ_in_peak_v[i] = lv; λ_in_peak_e[i] = le
                elseif has_old && _lr_me_small_ratio(lv, le, λ_in_peak_v[i], λ_in_peak_e[i])
                    lv, le = _recompute_λ_in_me(i)
                    λ_in_peak_v[i] = lv; λ_in_peak_e[i] = le
                end
                λ_in_v[i] = lv; λ_in_e[i] = le
                λ_in[i] = _lr_me_to_f64(lv, le)
            end
            if !has_global
                t_proj = if λ_in_v[i] > 0.0 && (isfinite(Q[i]) || (node_α[i] > 0.0 && isfinite(node_e[i])))
                    t_now + _node_dt_from_hazard(i, λ_in_v[i], λ_in_e[i], false)
                else
                    Inf
                end
                update!(heap, handles[i], t_proj)
            else
                if inf_nb_count[i] > 0 && λ_in_v[i] > 0.0
                    _add_active_local!(i)
                else
                    _rem_active_local!(i)
                    if isfinite(Q[i])
                        update!(heap, handles[i], Q[i] - A[i])
                        update!(ov_glob_heap::DataStructures.MutableBinaryMinHeap{Float64}, ov_glob_handles[i], Inf)
                    elseif node_α[i] > 0.0 && isfinite(node_e[i])
                        update!(heap, handles[i], Inf)
                        update!(ov_glob_heap::DataStructures.MutableBinaryMinHeap{Float64}, ov_glob_handles[i], _ov_glob_key(i))
                    else
                        update!(heap, handles[i], Inf)
                        update!(ov_glob_heap::DataStructures.MutableBinaryMinHeap{Float64}, ov_glob_handles[i], Inf)
                    end
                end
            end
        end
    end

    u = copy(u0)
    save_grid = _build_save_grid(saveat, t0, t_end)
    save_cursor = 1

    ts = Float64[]
    us = Vector{Vector{Int}}()
    if save_grid === nothing
        push!(ts, t0)
        push!(us, copy(u))
    end

    ev_times = save_events ? Float64[] : nothing
    ev_rxs   = save_events ? Int[]     : nothing

    t = t0
    n_events = 0
    retcode = SciMLBase.ReturnCode.Success

    while t <= t_end
        t_auto = isempty(event_heap) ? Inf : first(event_heap).time
        λ_glob_v, λ_glob_e = (has_global && I_glob_v_ref[] > 0.0) ?
                             _lr_me_mul(bg_per_N_v, bg_per_N_e, I_glob_v_ref[], I_glob_e_ref[]) : (0.0, 0)
        λ_glob = _lr_me_to_f64(λ_glob_v, λ_glob_e)

        t_inf = Inf
        i_star = 0
        if !has_global
            t_inf, i_star = top_with_handle(heap)
        else
            # 1. Earliest crossing among inactive-local susceptibles in O(1) (both finite and overflow heaps!)
            if λ_glob_v > 0.0
                q_top, i_top = top_with_handle(heap)
                if isfinite(q_top)
                    rem_g = max(0.0, q_top - A_glob)
                    rv, re = _lr_me_mul(λ_glob_v, λ_glob_e, κ_scale, 0)
                    t_inf = t + _lr_me_div_rate(rem_g, rv, re)
                    i_star = i_top
                end
                ov_top, i_ov = top_with_handle(ov_glob_heap::DataStructures.MutableBinaryMinHeap{Float64})
                if isfinite(ov_top)
                    t_ov = t + _node_dt_from_hazard(i_ov, λ_glob_v, λ_glob_e, true)
                    if t_ov < t_inf
                        t_inf = t_ov
                        i_star = i_ov
                    end
                end
            end
            # 2. Earliest crossing among active-local susceptibles in O(|active_local_nodes|)
            @inbounds for idx_l in eachindex(active_local_nodes)
                i_l = active_local_nodes[idx_l]
                λ_iv, λ_ie = _lr_me_add(λ_glob_v, λ_glob_e, λ_in_v[i_l], λ_in_e[i_l])
                if λ_iv > 0.0 && (isfinite(Q[i_l]) || (node_α[i_l] > 0.0 && isfinite(node_e[i_l])))
                    t_l = t + _node_dt_from_hazard(i_l, λ_iv, λ_ie, true)
                    if t_l < t_inf
                        t_inf = t_l
                        i_star = i_l
                    end
                end
            end
        end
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

        if n_events >= maxevents
            if save_grid !== nothing
                while save_cursor <= length(save_grid) && save_grid[save_cursor] <= t
                    push!(ts, save_grid[save_cursor])
                    push!(us, copy(u))
                    save_cursor += 1
                end
                if isempty(ts) || ts[end] < t
                    push!(ts, t)
                    push!(us, copy(u))
                end
            end
            retcode = SciMLBase.ReturnCode.MaxIters
            break
        end

        if save_grid !== nothing
            while save_cursor <= length(save_grid) && save_grid[save_cursor] < t_next
                push!(ts, save_grid[save_cursor])
                push!(us, copy(u))
                save_cursor += 1
            end
        end

        if has_global
            dt_step = t_next - t
            if dt_step > 0.0
                if λ_glob_v > 0.0
                    dgv, dge = _lr_me_mul(λ_glob_v, λ_glob_e, κ_scale, 0)
                    dgv, dge = _lr_me_mul(dgv, dge, dt_step, 0)
                    A_glob_v_ref[], A_glob_e_ref[] = _lr_me_add(A_glob_v_ref[], A_glob_e_ref[], dgv, dge)
                    A_glob = _lr_me_to_f64(A_glob_v_ref[], A_glob_e_ref[])
                end
                @inbounds for idx_l in eachindex(active_local_nodes)
                    i_l = active_local_nodes[idx_l]
                    if λ_in_v[i_l] > 0.0
                        dav, dae = _lr_me_mul(λ_in_v[i_l], λ_in_e[i_l], κ_scale, 0)
                        dav, dae = _lr_me_mul(dav, dae, dt_step, 0)
                        A_val[i_l], A_exp[i_l] = _lr_me_add(A_val[i_l], A_exp[i_l], dav, dae)
                        A[i_l] = _lr_me_to_f64(A_val[i_l], A_exp[i_l])
                    end
                end
            end
        end

        t = t_next
        fired_rx = 0

        auto_zero_dwell = !isempty(event_heap) && t_auto <= t && first(event_heap).time <= first(event_heap).enter_time
        if !auto_zero_dwell && t_inf <= t_auto && i_star > 0
            # Node `i_star` becomes infected!
            update!(heap, handles[i_star], Inf)
            if has_global
                update!(ov_glob_heap::DataStructures.MutableBinaryMinHeap{Float64}, ov_glob_handles[i_star], Inf)
                _rem_active_local!(i_star)
            end
            λ_in[i_star] = 0.0
            λ_in_v[i_star] = 0.0
            λ_in_e[i_star] = 0
            λ_in_peak_v[i_star] = 0.0
            λ_in_peak_e[i_star] = 0
            inf_nb_count[i_star] = 0

            # Pick infectious donor j and specific reaction proportionally to local + global hazard
            # R25-H5: Mantissa-exponent local/global split prevents Float64 overflow bias.
            loc_v, loc_e = 0.0, 0
            @inbounds for (j, w) in net.in_neighbors[i_star]
                c_j = node_comp[j]
                κ_j = c_j > 0 ? κ_vec[c_j] : 0.0
                ι_j = node_ι[j]
                if κ_j > 0.0 && ι_j > 0.0 && w > 0.0
                    ev, ee = _lr_me_mul(κ_j, 0, ι_j, 0)
                    ev, ee = _lr_me_mul(ev, ee, w, local_w_exp)
                    loc_v, loc_e = _lr_me_add(loc_v, loc_e, ev, ee)
                end
            end
            tot_v, tot_e = _lr_me_add(loc_v, loc_e, λ_glob_v, λ_glob_e)
            donor_j = 0
            donor_c = 0
            if tot_v > 0.0
                u_raw = draw_uniform(noise, LANE_DONOR, n_events + 1, 0, 1)
                p_loc = loc_v > 0.0 ? clamp(ldexp(loc_v / tot_v, loc_e - tot_e), 0.0, 1.0) : 0.0
                if u_raw < p_loc && loc_v > 0.0
                    u_loc = (u_raw / p_loc) * loc_v
                    acc = 0.0
                    @inbounds for (j, w) in net.in_neighbors[i_star]
                        c_j = node_comp[j]
                        κ_j = c_j > 0 ? κ_vec[c_j] : 0.0
                        ι_j = node_ι[j]
                        (κ_j > 0.0 && ι_j > 0.0 && w > 0.0) || continue
                        ev, ee = _lr_me_mul(κ_j, 0, ι_j, 0)
                        ev, ee = _lr_me_mul(ev, ee, w, local_w_exp)
                        acc += ldexp(ev, ee - loc_e)
                        if u_loc <= acc
                            donor_j = j
                            donor_c = c_j
                            break
                        end
                    end
                elseif has_global && !isempty(inf_nodes) && λ_glob_v > 0.0
                    u_g = p_loc < 1.0 ? clamp((u_raw - p_loc) / (1.0 - p_loc), 0.0, prevfloat(1.0)) : 0.0
                    gf = glob_fenwick::_FenwickPool
                    if isfinite(gf.total) && gf.total > 0.0
                        j_g = _fenwick_sample(gf, u_g)
                        if j_g > 0
                            donor_j = j_g
                            donor_c = node_comp[j_g]
                        end
                    else
                        # Mantissa-exponent fallback when Fenwick pool weights overflowed Float64
                        ig_v, ig_e = I_glob_v_ref[], I_glob_e_ref[]
                        target_g = u_g * ig_v
                        acc_g = 0.0
                        @inbounds for j_g in inf_nodes
                            wv_j = inf_node_wv[j_g]
                            wv_j > 0.0 || continue
                            acc_g += ldexp(wv_j, inf_node_we[j_g] - ig_e)
                            if target_g <= acc_g
                                donor_j = j_g
                                donor_c = node_comp[j_g]
                                break
                            end
                        end
                    end
                end
            end
            if donor_j == 0
                # Floating-point safety fallback
                @inbounds for (j, w) in net.in_neighbors[i_star]
                    c_j = node_comp[j]
                    if c_j > 0 && κ_vec[c_j] > 0.0
                        donor_j = j
                        donor_c = c_j
                    end
                end
                if donor_j == 0 && has_global && !isempty(inf_nodes)
                    donor_j = inf_nodes[end]
                    donor_c = node_comp[donor_j]
                end
            end
            donor_c > 0 || error("Internal SellkeNetwork error: zero total hazard on infecting node $i_star at t=$t.")

            # Choose specific reaction/destination for donor compartment `donor_c` (zero-allocation)
            cands = rx_for_comp[donor_c]
            eid = _pack_node_visit_eid(1 + reentry_count[i_star], i_star)
            chosen_rx, _, dest = _draw_weighted_cand(noise, cands, eid, 1, 1)

            fired_rx = chosen_rx
            _checked_apply_net!(u, adapted.reactions[fired_rx].net)

            if dest !== nothing && is_auto[dest]
                node_comp[i_star] = dest
                node_eid[i_star] = eid
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                node_ι[i_star] = ι_new
                κ_new = κ_vec[dest]
                if κ_new > 0.0 && ι_new > 0.0
                    nwv, nwe = _lr_me_mul(κ_new, 0, ι_new, 0)
                    _set_glob_inf!(i_star, nwv, nwe)
                    update_neighbors!(i_star, 0.0, 0.0, κ_new, ι_new, 1, t)
                end
                spec = auto_exits_vec[dest]
                if save_transmission_tree && in_inf_sub[dest]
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
                    τ, u_next, rx_next = _sample_autonomous_hop_at(noise, spec, eid, 1, t)
                    if isfinite(τ)
                        ev_seq += 1
                        push!(event_heap, _NetAutoEvent(t + τ, ev_seq, i_star, dest, u_next, rx_next, 1, ι_new, t + τ, t))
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
            _checked_apply_net!(u, adapted.reactions[fired_rx].net)

            κ_old = κ_vec[ev.src_u]
            was_inf = (κ_old > 0.0 && ev.infectivity > 0.0)
            dest = ev.dest_v

            if dest == 0
                node_comp[j] = 0
                if was_inf
                    _set_glob_inf!(j, 0.0, 0)
                    update_neighbors!(j, κ_old, ev.infectivity, 0.0, 0.0, -1, t)
                end
                if save_transmission_tree && active_tree_nid[j] > 0
                    t_rec_time[active_tree_nid[j]] = t
                    active_tree_nid[j] = 0
                end
            elseif dest == s_sp
                # Re-entry into S (SIRS on network!)
                node_comp[j] = s_sp
                if was_inf
                    _set_glob_inf!(j, 0.0, 0)
                    update_neighbors!(j, κ_old, ev.infectivity, 0.0, 0.0, -1, t)
                end
                if save_transmission_tree && active_tree_nid[j] > 0
                    t_rec_time[active_tree_nid[j]] = t
                    active_tree_nid[j] = 0
                end
                reentry_count[j] += 1
                α = d_sus === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_SUS, d_sus, 1, reentry_count[j], j)
                e = draw_exp(noise, LANE_REENTRY, 1, reentry_count[j], j)
                node_α[j] = α
                node_e[j] = e
                Q[j] = _safe_q_threshold(e, α, has_global ? A_glob : 0.0)
                A[j] = 0.0
                A_val[j] = 0.0
                A_exp[j] = 0
                if has_global
                    A_glob_base_v[j] = A_glob_v_ref[]
                    A_glob_base_e[j] = A_glob_e_ref[]
                end
                t_last[j] = t
                # Recompute incoming neighbor hazard & active infectious neighbor count on node j
                λ_jv, λ_je = 0.0, 0
                cnt_j = 0
                @inbounds for (nb, w) in net.in_neighbors[j]
                    c_nb = node_comp[nb]
                    κ_nb = c_nb > 0 ? κ_vec[c_nb] : 0.0
                    ι_nb = node_ι[nb]
                    if κ_nb > 0.0 && w > 0.0 && ι_nb > 0.0
                        ev, ee = _lr_me_mul(κ_nb, 0, ι_nb, 0)
                        ev, ee = _lr_me_mul(ev, ee, w, local_w_exp)
                        λ_jv, λ_je = _lr_me_add(λ_jv, λ_je, ev, ee)
                        cnt_j += 1
                    end
                end
                λ_in_v[j] = λ_jv; λ_in_e[j] = λ_je
                λ_in_peak_v[j] = λ_jv; λ_in_peak_e[j] = λ_je
                λ_in[j] = _lr_me_to_f64(λ_jv, λ_je)
                inf_nb_count[j] = cnt_j
                if !has_global
                    t_re = (λ_jv > 0.0 && (isfinite(Q[j]) || (α > 0.0 && isfinite(e)))) ? (t + _node_dt_from_hazard(j, λ_jv, λ_je, false)) : Inf
                    update!(heap, handles[j], t_re)
                else
                    if cnt_j > 0 && λ_jv > 0.0 && (isfinite(Q[j]) || (α > 0.0 && isfinite(e)))
                        _add_active_local!(j)
                    else
                        _rem_active_local!(j)
                        if isfinite(Q[j])
                            update!(heap, handles[j], Q[j])
                            update!(ov_glob_heap::DataStructures.MutableBinaryMinHeap{Float64}, ov_glob_handles[j], Inf)
                        elseif α > 0.0 && isfinite(e)
                            update!(heap, handles[j], Inf)
                            update!(ov_glob_heap::DataStructures.MutableBinaryMinHeap{Float64}, ov_glob_handles[j], _ov_glob_key(j))
                        else
                            update!(heap, handles[j], Inf)
                            update!(ov_glob_heap::DataStructures.MutableBinaryMinHeap{Float64}, ov_glob_handles[j], Inf)
                        end
                    end
                end
            else
                # Autonomous move src_u -> dest ∈ U
                node_comp[j] = dest
                eid = node_eid[j]
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                node_ι[j] = ι_new
                κ_new = κ_vec[dest]
                now_inf = (κ_new > 0.0 && ι_new > 0.0)
                Δcnt = (now_inf ? 1 : 0) - (was_inf ? 1 : 0)
                if was_inf || now_inf
                    nwv, nwe = now_inf ? _lr_me_mul(κ_new, 0, ι_new, 0) : (0.0, 0)
                    _set_glob_inf!(j, nwv, nwe)
                    update_neighbors!(j, κ_old, ev.infectivity, κ_new, ι_new, Δcnt, t)
                end

                spec = auto_exits_vec[dest]
                if save_transmission_tree && active_tree_nid[j] > 0 && !in_inf_sub[dest]
                    t_rec_time[active_tree_nid[j]] = t
                    active_tree_nid[j] = 0
                end
                if spec !== nothing && spec.policy !== :absorbing
                    next_hop = ev.hop_step + 1
                    τ, u_next, rx_next = _sample_autonomous_hop_at(noise, spec, eid, next_hop, t)
                    if isfinite(τ)
                        ev_seq += 1
                        push!(event_heap, _NetAutoEvent(t + τ, ev_seq, j, dest, u_next, rx_next, next_hop, ι_new, t + τ, t))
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
                              noise::AbstractSellkeNoise,
                              saveat = nothing,
                              save_events::Bool = false,
                              save_transmission_tree::Bool = false,
                              maxevents::Int = 10_000_000,
                              initial_condition = :fresh)
    save_transmission_tree &&
        throw(ArgumentError("`save_transmission_tree = true` is not supported on two-level `Households` in `SellkeNetwork`; use `NetworkContact` or `MultiLayer`."))
    sc = report.structural
    adapted = sc.adapted
    validate_initial_history(initial_condition, adapted, u0)
    sps = adapted.species_names
    n_sp = length(sps)
    N = hh.N
    H = length(hh.sizes)
    t0, t_end = tspan
    (isfinite(t0) && t_end >= t0) ||
        throw(ArgumentError("Invalid tspan ($t0, $t_end)."))

    nparams = _get_cached_network_params(report)
    s_sp = nparams.s_sp
    κ_by_comp = nparams.κ_by_comp
    rx_for_comp = nparams.rx_for_comp
    is_auto = nparams.is_auto
    auto_exits_vec = _get_cached_auto_exits_vec(report)
    sus_dists, inf_dists = _get_cached_het_dists(report)
    node_comp = _select_initial_infected_nodes(N, u0, s_sp, sc.autonomous, explicit_init, sc.counter_indices)

    # Sorted deterministic infectious compartment list & relative infectivity weights
    inf_comps = sort!(collect(keys(rx_for_comp)))
    n_inf_c = length(inf_comps)
    comp_to_inf_idx = zeros(Int, n_sp)
    for (ci, c_sp) in enumerate(inf_comps)
        comp_to_inf_idx[c_sp] = ci
    end
    rel_κ_vec = _compute_rel_κ_vec(rx_for_comp, n_sp)

    # Per-node Sellke thresholds Q[i], entity IDs, and re-entry counts
    Q = Vector{Float64}(undef, N)
    node_eid = Vector{UInt64}(undef, N)
    reentry_count = zeros(Int, N)
    d_sus = sus_dists[s_sp]
    # R24-H10 & R24-H15: Track raw (e, α), sort keys, and mantissa-exponent hazards/totals in households
    node_α = ones(Float64, N)
    node_e = zeros(Float64, N)
    node_sort_key = fill(Inf, N)
    node_base_glob_v = zeros(Float64, N)
    node_base_glob_e = zeros(Int, N)
    node_base_hh_v = zeros(Float64, N)
    node_base_hh_e = zeros(Int, N)
    for i in 1:N
        α = d_sus === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_SUS, d_sus, 1, 0, i)
        e = draw_exp(noise, LANE_Q_IND, 1, 0, i)
        node_α[i] = α
        node_e[i] = e
        Q[i] = _safe_q_threshold(e, α)
        node_sort_key[i] = α > 0.0 ? (e > 0.0 ? (log(e) - log(α)) : -Inf) : Inf
        node_eid[i] = pack_entity_id(0, i)
    end

    hh_denom = Float64[hh.freq_dep_local ? Float64(hh.sizes[h]) : 1.0 for h in 1:H]
    A_glob = 0.0
    A_glob_v = 0.0; A_glob_e = 0
    I_eff_tot_v = 0.0; I_eff_tot_e = 0
    I_eff_tot_peak_v = 0.0; I_eff_tot_peak_e = 0
    I_eff_tot_by_c_v = zeros(Float64, n_inf_c)
    I_eff_tot_by_c_e = zeros(Int, n_inf_c)
    I_eff_tot_by_c_pv = zeros(Float64, n_inf_c)
    I_eff_tot_by_c_pe = zeros(Int, n_inf_c)
    A_hh = zeros(Float64, H)
    A_hh_v = zeros(Float64, H); A_hh_e = zeros(Int, H)
    I_eff_hh_v = zeros(Float64, H); I_eff_hh_e = zeros(Int, H)
    I_eff_hh_peak_v = zeros(Float64, H); I_eff_hh_peak_e = zeros(Int, H)
    I_eff_hh_by_c_v = zeros(Float64, n_inf_c, H)
    I_eff_hh_by_c_e = zeros(Int, n_inf_c, H)
    I_eff_hh_by_c_pv = zeros(Float64, n_inf_c, H)
    I_eff_hh_by_c_pe = zeros(Int, n_inf_c, H)
    inf_cnt_hh = zeros(Int, H)
    hh_susc_lists = [Int[] for _ in 1:H]
    hh_cursor = ones(Int, H)

    for h in 1:H
        s_list = [i for i in hh.members[h] if node_comp[i] == s_sp]
        sort!(s_list, by = i -> node_sort_key[i])
        hh_susc_lists[h] = s_list
    end

    # Dense swap-remove active households list (O(1) add/remove, contiguous scan)
    active_hhs_vec = Int[]
    active_hh_pos = zeros(Int, H)

    # Inactive households' next susceptible sits in `global_heap` (finite) or `ov_global_heap` (overflow)
    global_heap = DataStructures.MutableBinaryMinHeap{Float64}()
    ov_global_heap = DataStructures.MutableBinaryMinHeap{Float64}()
    hh_handles = Vector{Int}(undef, H)
    hh_ov_handles = Vector{Int}(undef, H)
    for h in 1:H
        hh_handles[h] = push!(global_heap, Inf)
        hh_ov_handles[h] = push!(ov_global_heap, Inf)
    end

    @inline function _hh_ov_glob_key(h::Int, i::Int)::Float64
        (node_α[i] > 0.0 && isfinite(node_e[i])) || return Inf
        dhv, dhe = _lr_me_sub_nonneg(A_hh_v[h], A_hh_e[h], node_base_hh_v[i], node_base_hh_e[i])
        acc_hh = dhv > 0.0 ? _fs_safe_prod3_exp(node_α[i], dhv, 1.0, dhe) : 0.0
        e_left = max(0.0, node_e[i] - acc_hh)
        inc_v, inc_e = if e_left > 0.0
            me, ee = frexp(e_left); mα, eα = frexp(node_α[i])
            _lr_me_norm(me / mα, ee - eα)
        else
            (0.0, 0)
        end
        tv, te = _lr_me_add(node_base_glob_v[i], node_base_glob_e[i], inc_v, inc_e)
        return tv > 0.0 ? (log(tv) + Float64(te) * log(2.0)) : -Inf
    end

    @inline function _hh_node_dt(h::Int, i::Int, λ_v::Float64, λ_e::Int)::Float64
        λ_v > 0.0 || return Inf
        if isfinite(Q[i])
            rem_q = max(0.0, Q[i] - A_glob - A_hh[h])
            return _lr_me_div_rate(rem_q, λ_v, λ_e)
        elseif node_α[i] > 0.0 && isfinite(node_e[i])
            dgv, dge = _lr_me_sub_nonneg(A_glob_v, A_glob_e, node_base_glob_v[i], node_base_glob_e[i])
            dhv, dhe = _lr_me_sub_nonneg(A_hh_v[h], A_hh_e[h], node_base_hh_v[i], node_base_hh_e[i])
            acc_g = dgv > 0.0 ? _fs_safe_prod3_exp(node_α[i], dgv, 1.0, dge) : 0.0
            acc_h = dhv > 0.0 ? _fs_safe_prod3_exp(node_α[i], dhv, 1.0, dhe) : 0.0
            e_rem = max(0.0, node_e[i] - acc_g - acc_h)
            e_rem == 0.0 && return 0.0
            rv, re = _lr_me_mul(λ_v, λ_e, node_α[i], 0)
            return _lr_me_div_rate(e_rem, rv, re)
        end
        return Inf
    end

    @inline function sync_inactive_key!(h::Int)
        if active_hh_pos[h] == 0 && hh_cursor[h] <= length(hh_susc_lists[h])
            i_next = hh_susc_lists[h][hh_cursor[h]]
            q_i = Q[i_next]
            if isfinite(q_i)
                update!(global_heap, hh_handles[h], q_i - A_hh[h])
                update!(ov_global_heap, hh_ov_handles[h], Inf)
            elseif node_α[i_next] > 0.0 && isfinite(node_e[i_next])
                update!(global_heap, hh_handles[h], Inf)
                update!(ov_global_heap, hh_ov_handles[h], _hh_ov_glob_key(h, i_next))
            else
                update!(global_heap, hh_handles[h], Inf)
                update!(ov_global_heap, hh_ov_handles[h], Inf)
            end
        else
            update!(global_heap, hh_handles[h], Inf)
            update!(ov_global_heap, hh_ov_handles[h], Inf)
        end
    end

    @inline function _activate_hh!(h::Int)
        if active_hh_pos[h] == 0
            push!(active_hhs_vec, h)
            active_hh_pos[h] = length(active_hhs_vec)
            update!(global_heap, hh_handles[h], Inf)
            update!(ov_global_heap, hh_ov_handles[h], Inf)
        end
    end

    @inline function _deactivate_hh!(h::Int)
        pos = active_hh_pos[h]
        if pos > 0
            last_h = active_hhs_vec[end]
            if pos != length(active_hhs_vec)
                active_hhs_vec[pos] = last_h
                active_hh_pos[last_h] = pos
            end
            pop!(active_hhs_vec)
            active_hh_pos[h] = 0
        end
        sync_inactive_key!(h)
    end

    @inline function _insert_hh_reentrant!(h::Int, j::Int)
        list = hh_susc_lists[h]
        cur = hh_cursor[h]
        if cur > 64
            deleteat!(list, 1:(cur - 1))
            hh_cursor[h] = 1
            cur = 1
        end
        kj = node_sort_key[j]
        lo = cur
        hi = length(list) + 1
        while lo < hi
            mid = (lo + hi) >>> 1
            if node_sort_key[list[mid]] <= kj
                lo = mid + 1
            else
                hi = mid
            end
        end
        insert!(list, lo, j)
        sync_inactive_key!(h)
    end

    # Initialize founders
    event_heap = BinaryMinHeap{_NetAutoEvent}()
    ev_seq = 0
    node_ι = ones(Float64, N)
    occ_of_node = _founder_occ_order(N, node_comp, s_sp, explicit_init)
    for j in 1:N
        c = node_comp[j]
        c == s_sp && continue
        eid = pack_entity_id(0, j)
        node_eid[j] = eid
        d_inf = inf_dists[c]
        ι = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, c, 1)
        node_ι[j] = ι
        rk = rel_κ_vec[c]
        if rk > 0.0
            h = hh.household_of[j]
            ci = comp_to_inf_idx[c]
            wv, we = _lr_me_mul(rk, 0, ι, 0)
            hcv, hce = _lr_me_add(I_eff_hh_by_c_v[ci, h], I_eff_hh_by_c_e[ci, h], wv, we)
            I_eff_hh_by_c_v[ci, h] = hcv; I_eff_hh_by_c_e[ci, h] = hce
            if _lr_me_gt(hcv, hce, I_eff_hh_by_c_pv[ci, h], I_eff_hh_by_c_pe[ci, h])
                I_eff_hh_by_c_pv[ci, h] = hcv; I_eff_hh_by_c_pe[ci, h] = hce
            end
            tcv, tce = _lr_me_add(I_eff_tot_by_c_v[ci], I_eff_tot_by_c_e[ci], wv, we)
            I_eff_tot_by_c_v[ci] = tcv; I_eff_tot_by_c_e[ci] = tce
            if _lr_me_gt(tcv, tce, I_eff_tot_by_c_pv[ci], I_eff_tot_by_c_pe[ci])
                I_eff_tot_by_c_pv[ci] = tcv; I_eff_tot_by_c_pe[ci] = tce
            end
            I_eff_hh_v[h], I_eff_hh_e[h] = _lr_me_add(I_eff_hh_v[h], I_eff_hh_e[h], wv, we)
            if _lr_me_gt(I_eff_hh_v[h], I_eff_hh_e[h], I_eff_hh_peak_v[h], I_eff_hh_peak_e[h])
                I_eff_hh_peak_v[h] = I_eff_hh_v[h]; I_eff_hh_peak_e[h] = I_eff_hh_e[h]
            end
            I_eff_tot_v, I_eff_tot_e = _lr_me_add(I_eff_tot_v, I_eff_tot_e, wv, we)
            if _lr_me_gt(I_eff_tot_v, I_eff_tot_e, I_eff_tot_peak_v, I_eff_tot_peak_e)
                I_eff_tot_peak_v = I_eff_tot_v; I_eff_tot_peak_e = I_eff_tot_e
            end
            inf_cnt_hh[h] += 1
            _activate_hh!(h)
        end
        spec = auto_exits_vec[c]
        if spec !== nothing && spec.policy !== :absorbing
            occ = occ_of_node[j]
            τ, dest, rx_idx = sample_initial_autonomous_hop(noise, spec, initial_condition, sps[c], occ, eid, t0)
            if isfinite(τ)
                ev_seq += 1
                push!(event_heap, _NetAutoEvent(t0 + τ, ev_seq, j, c, _dest_to_int(dest), rx_idx, 1, ι, t0 + τ, t0))
            end
        end
    end

    for h in 1:H
        sync_inactive_key!(h)
    end

    comp_w_buf = Vector{Float64}(undef, max(1, n_inf_c))
    @inline function _pick_hh_infection_rx(h::Int, eid::UInt64, ev_num::Int)
        c_chosen = if n_inf_c == 1
            inf_comps[1]
        else
            bg_v, bg_e = if hh.β_global > 0.0
                mβ, eβ = frexp(hh.β_global); mN, eN = frexp(Float64(N))
                _lr_me_norm(mβ / mN, eβ - eN)
            else
                (0.0, 0)
            end
            bl_v, bl_e = if hh.β_local > 0.0
                mβ, eβ = frexp(hh.β_local); md, ed = frexp(hh_denom[h])
                _lr_me_norm(mβ / md, eβ - ed)
            else
                (0.0, 0)
            end
            max_exp = typemin(Int)
            @inbounds for ci in 1:n_inf_c
                wg_v, wg_e = (bg_v > 0.0 && I_eff_tot_by_c_v[ci] > 0.0) ?
                             _lr_me_mul(bg_v, bg_e, I_eff_tot_by_c_v[ci], I_eff_tot_by_c_e[ci]) : (0.0, 0)
                wl_v, wl_e = (bl_v > 0.0 && I_eff_hh_by_c_v[ci, h] > 0.0) ?
                             _lr_me_mul(bl_v, bl_e, I_eff_hh_by_c_v[ci, h], I_eff_hh_by_c_e[ci, h]) : (0.0, 0)
                wv, we = _lr_me_add(wg_v, wg_e, wl_v, wl_e)
                if wv > 0.0 && we > max_exp
                    max_exp = we
                end
            end
            if max_exp > typemin(Int)
                tot_w = 0.0
                @inbounds for ci in 1:n_inf_c
                    wg_v, wg_e = (bg_v > 0.0 && I_eff_tot_by_c_v[ci] > 0.0) ?
                                 _lr_me_mul(bg_v, bg_e, I_eff_tot_by_c_v[ci], I_eff_tot_by_c_e[ci]) : (0.0, 0)
                    wl_v, wl_e = (bl_v > 0.0 && I_eff_hh_by_c_v[ci, h] > 0.0) ?
                                 _lr_me_mul(bl_v, bl_e, I_eff_hh_by_c_v[ci, h], I_eff_hh_by_c_e[ci, h]) : (0.0, 0)
                    wv, we = _lr_me_add(wg_v, wg_e, wl_v, wl_e)
                    ws = wv > 0.0 ? ldexp(wv, we - max_exp) : 0.0
                    comp_w_buf[ci] = ws
                    tot_w += ws
                end
                u_p = draw_uniform(noise, LANE_DONOR, ev_num, 0, 1) * tot_w
                acc = 0.0
                picked_ci = n_inf_c
                @inbounds for ci in 1:n_inf_c
                    comp_w_buf[ci] > 0.0 || continue
                    acc += comp_w_buf[ci]
                    if u_p <= acc
                        picked_ci = ci
                        break
                    end
                end
                inf_comps[picked_ci]
            else
                inf_comps[1]
            end
        end
        cands = rx_for_comp[c_chosen]
        return _draw_weighted_cand(noise, cands, eid, 1, 1)
    end

    u = copy(u0)
    save_grid = _build_save_grid(saveat, t0, t_end)
    save_cursor = 1

    ts = Float64[]
    us = Vector{Vector{Int}}()
    if save_grid === nothing
        push!(ts, t0)
        push!(us, copy(u))
    end

    ev_times = save_events ? Float64[] : nothing
    ev_rxs   = save_events ? Int[]     : nothing

    t = t0
    n_events = 0
    retcode = SciMLBase.ReturnCode.Success

    inv_N_hh = 1.0 / Float64(N)
    while t <= t_end
        λ_glob_v, λ_glob_e = if hh.β_global > 0.0 && I_eff_tot_v > 0.0
            gv, ge = _lr_me_mul(hh.β_global, 0, inv_N_hh, 0)
            _lr_me_mul(gv, ge, I_eff_tot_v, I_eff_tot_e)
        else
            (0.0, 0)
        end
        t_auto = isempty(event_heap) ? Inf : first(event_heap).time
        dt_auto = isfinite(t_auto) ? max(0.0, t_auto - t) : Inf

        # 1. Earliest crossing among all inactive households in O(1) (both finite and overflow heaps!)
        dt_inact = Inf
        h_inact = 0
        if λ_glob_v > 0.0
            q_glob_top, h_top = top_with_handle(global_heap)
            if isfinite(q_glob_top)
                rem_g = max(0.0, q_glob_top - A_glob)
                dt_inact = _lr_me_div_rate(rem_g, λ_glob_v, λ_glob_e)
                h_inact = h_top
            end
            ov_glob_top, h_ov_top = top_with_handle(ov_global_heap)
            if isfinite(ov_glob_top)
                i_ov = hh_susc_lists[h_ov_top][hh_cursor[h_ov_top]]
                dt_ov = _hh_node_dt(h_ov_top, i_ov, λ_glob_v, λ_glob_e)
                if dt_ov < dt_inact
                    dt_inact = dt_ov
                    h_inact = h_ov_top
                end
            end
        end

        # 2. Earliest crossing among currently active households in O(|active_hhs|)!
        dt_act = Inf
        h_act = 0
        @inbounds for idx_a in eachindex(active_hhs_vec)
            h = active_hhs_vec[idx_a]
            cur_h = hh_cursor[h]
            cur_h <= length(hh_susc_lists[h]) || continue
            λ_loc_v, λ_loc_e = if hh.β_local > 0.0 && I_eff_hh_v[h] > 0.0
                lv, le = _lr_me_mul(hh.β_local, 0, 1.0 / hh_denom[h], 0)
                _lr_me_mul(lv, le, I_eff_hh_v[h], I_eff_hh_e[h])
            else
                (0.0, 0)
            end
            λ_hv, λ_he = _lr_me_add(λ_glob_v, λ_glob_e, λ_loc_v, λ_loc_e)
            λ_hv > 0.0 || continue
            i_next = hh_susc_lists[h][cur_h]
            (isfinite(Q[i_next]) || (node_α[i_next] > 0.0 && isfinite(node_e[i_next]))) || continue
            dt_h = _hh_node_dt(h, i_next, λ_hv, λ_he)
            if dt_h < dt_act
                dt_act = dt_h
                h_act = h
            end
        end

        dt_min = min(dt_auto, dt_inact, dt_act)
        auto_zero_dwell_hh = !isempty(event_heap) && dt_auto == 0.0 && first(event_heap).time <= first(event_heap).enter_time
        hh_inf_wins = !auto_zero_dwell_hh &&
                      ((dt_inact <= dt_auto && dt_inact <= dt_act && h_inact > 0) ||
                       (dt_act <= dt_auto && h_act > 0))
        is_auto_win_hh = !hh_inf_wins
        t_cand = is_auto_win_hh && isfinite(t_auto) ? max(t, t_auto) : (t + dt_min)

        if !isfinite(dt_min) || t_cand > t_end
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

        t_next = t_cand
        if n_events >= maxevents
            if save_grid !== nothing
                while save_cursor <= length(save_grid) && save_grid[save_cursor] <= t
                    push!(ts, save_grid[save_cursor])
                    push!(us, copy(u))
                    save_cursor += 1
                end
                if isempty(ts) || ts[end] < t
                    push!(ts, t)
                    push!(us, copy(u))
                end
            end
            retcode = SciMLBase.ReturnCode.MaxIters
            break
        end
        if save_grid !== nothing
            while save_cursor <= length(save_grid) && save_grid[save_cursor] < t_next
                push!(ts, save_grid[save_cursor])
                push!(us, copy(u))
                save_cursor += 1
            end
        end

        # Advance global & active-household cumulative pressures in mantissa-exponent form
        if dt_min > 0.0
            if λ_glob_v > 0.0
                dgv, dge = _lr_me_mul(λ_glob_v, λ_glob_e, dt_min, 0)
                A_glob_v, A_glob_e = _lr_me_add(A_glob_v, A_glob_e, dgv, dge)
                A_glob = _lr_me_to_f64(A_glob_v, A_glob_e)
            end
            @inbounds for idx_a in eachindex(active_hhs_vec)
                h = active_hhs_vec[idx_a]
                if hh.β_local > 0.0 && I_eff_hh_v[h] > 0.0
                    lv, le = _lr_me_mul(hh.β_local, 0, 1.0 / hh_denom[h], 0)
                    lv, le = _lr_me_mul(lv, le, I_eff_hh_v[h], I_eff_hh_e[h])
                    lv, le = _lr_me_mul(lv, le, dt_min, 0)
                    A_hh_v[h], A_hh_e[h] = _lr_me_add(A_hh_v[h], A_hh_e[h], lv, le)
                    A_hh[h] = _lr_me_to_f64(A_hh_v[h], A_hh_e[h])
                end
            end
        end

        t = t_next
        fired_rx = 0

        if hh_inf_wins
            is_inact = (dt_inact <= dt_act && h_inact > 0)
            h = is_inact ? h_inact : h_act
            i_star = hh_susc_lists[h][hh_cursor[h]]
            hh_cursor[h] += 1

            eid = _pack_node_visit_eid(1 + reentry_count[i_star], i_star)
            fired_rx, _, dest = _pick_hh_infection_rx(h, eid, n_events + 1)
            _checked_apply_net!(u, adapted.reactions[fired_rx].net)
            if dest !== nothing && is_auto[dest]
                node_comp[i_star] = dest
                node_eid[i_star] = eid
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                node_ι[i_star] = ι_new
                rk = rel_κ_vec[dest]
                if rk > 0.0
                    ci = comp_to_inf_idx[dest]
                    wv, we = _lr_me_mul(rk, 0, ι_new, 0)
                    hcv, hce = _lr_me_add(I_eff_hh_by_c_v[ci, h], I_eff_hh_by_c_e[ci, h], wv, we)
                    I_eff_hh_by_c_v[ci, h] = hcv; I_eff_hh_by_c_e[ci, h] = hce
                    if _lr_me_gt(hcv, hce, I_eff_hh_by_c_pv[ci, h], I_eff_hh_by_c_pe[ci, h])
                        I_eff_hh_by_c_pv[ci, h] = hcv; I_eff_hh_by_c_pe[ci, h] = hce
                    end
                    tcv, tce = _lr_me_add(I_eff_tot_by_c_v[ci], I_eff_tot_by_c_e[ci], wv, we)
                    I_eff_tot_by_c_v[ci] = tcv; I_eff_tot_by_c_e[ci] = tce
                    if _lr_me_gt(tcv, tce, I_eff_tot_by_c_pv[ci], I_eff_tot_by_c_pe[ci])
                        I_eff_tot_by_c_pv[ci] = tcv; I_eff_tot_by_c_pe[ci] = tce
                    end
                    I_eff_hh_v[h], I_eff_hh_e[h] = _lr_me_add(I_eff_hh_v[h], I_eff_hh_e[h], wv, we)
                    if _lr_me_gt(I_eff_hh_v[h], I_eff_hh_e[h], I_eff_hh_peak_v[h], I_eff_hh_peak_e[h])
                        I_eff_hh_peak_v[h] = I_eff_hh_v[h]; I_eff_hh_peak_e[h] = I_eff_hh_e[h]
                    end
                    I_eff_tot_v, I_eff_tot_e = _lr_me_add(I_eff_tot_v, I_eff_tot_e, wv, we)
                    if _lr_me_gt(I_eff_tot_v, I_eff_tot_e, I_eff_tot_peak_v, I_eff_tot_peak_e)
                        I_eff_tot_peak_v = I_eff_tot_v; I_eff_tot_peak_e = I_eff_tot_e
                    end
                    inf_cnt_hh[h] += 1
                    _activate_hh!(h)
                end
                spec = auto_exits_vec[dest]
                if spec !== nothing && spec.policy !== :absorbing
                    τ, u_next, rx_next = _sample_autonomous_hop_at(noise, spec, eid, 1, t)
                    if isfinite(τ)
                        ev_seq += 1
                        push!(event_heap, _NetAutoEvent(t + τ, ev_seq, i_star, dest, u_next, rx_next, 1, ι_new, t + τ, t))
                    end
                end
            else
                node_comp[i_star] = 0
            end
            is_inact && sync_inactive_key!(h)

        else
            # Autonomous event for node ev.node
            ev = pop!(event_heap)
            j = ev.node
            h = hh.household_of[j]
            fired_rx = ev.rx_idx
            _checked_apply_net!(u, adapted.reactions[fired_rx].net)
            rk_old = rel_κ_vec[ev.src_u]
            if rk_old > 0.0
                ci_old = comp_to_inf_idx[ev.src_u]
                wsv, wse = _lr_me_mul(rk_old, 0, ev.infectivity, 0)
                hcv, hce = _lr_me_sub_nonneg(I_eff_hh_by_c_v[ci_old, h], I_eff_hh_by_c_e[ci_old, h], wsv, wse)
                if _lr_me_small_ratio(hcv, hce, I_eff_hh_by_c_pv[ci_old, h], I_eff_hh_by_c_pe[ci_old, h])
                    hcv, hce = 0.0, 0
                    for j_m in hh.members[h]
                        if j_m != j && node_comp[j_m] == ev.src_u
                            mv, me = _lr_me_mul(rk_old, 0, node_ι[j_m], 0)
                            hcv, hce = _lr_me_add(hcv, hce, mv, me)
                        end
                    end
                    I_eff_hh_by_c_pv[ci_old, h] = hcv; I_eff_hh_by_c_pe[ci_old, h] = hce
                end
                I_eff_hh_by_c_v[ci_old, h] = hcv; I_eff_hh_by_c_e[ci_old, h] = hce
                tcv, tce = _lr_me_sub_nonneg(I_eff_tot_by_c_v[ci_old], I_eff_tot_by_c_e[ci_old], wsv, wse)
                if _lr_me_small_ratio(tcv, tce, I_eff_tot_by_c_pv[ci_old], I_eff_tot_by_c_pe[ci_old])
                    tcv, tce = 0.0, 0
                    for ha in active_hhs_vec
                        if I_eff_hh_by_c_v[ci_old, ha] > 0.0
                            tcv, tce = _lr_me_add(tcv, tce, I_eff_hh_by_c_v[ci_old, ha], I_eff_hh_by_c_e[ci_old, ha])
                        end
                    end
                    I_eff_tot_by_c_pv[ci_old] = tcv; I_eff_tot_by_c_pe[ci_old] = tce
                end
                I_eff_tot_by_c_v[ci_old] = tcv; I_eff_tot_by_c_e[ci_old] = tce
                I_eff_hh_v[h], I_eff_hh_e[h] = _lr_me_sub_nonneg(I_eff_hh_v[h], I_eff_hh_e[h], wsv, wse)
                if _lr_me_small_ratio(I_eff_hh_v[h], I_eff_hh_e[h], I_eff_hh_peak_v[h], I_eff_hh_peak_e[h])
                    hv, he = 0.0, 0
                    for j_m in hh.members[h]
                        j_m == j && continue
                        cm = node_comp[j_m]
                        if cm > 0 && rel_κ_vec[cm] > 0.0
                            mv, me = _lr_me_mul(rel_κ_vec[cm], 0, node_ι[j_m], 0)
                            hv, he = _lr_me_add(hv, he, mv, me)
                        end
                    end
                    I_eff_hh_v[h] = hv; I_eff_hh_e[h] = he
                    I_eff_hh_peak_v[h] = hv; I_eff_hh_peak_e[h] = he
                end
                I_eff_tot_v, I_eff_tot_e = _lr_me_sub_nonneg(I_eff_tot_v, I_eff_tot_e, wsv, wse)
                if _lr_me_small_ratio(I_eff_tot_v, I_eff_tot_e, I_eff_tot_peak_v, I_eff_tot_peak_e)
                    tv, te = 0.0, 0
                    for ha in active_hhs_vec
                        if I_eff_hh_v[ha] > 0.0
                            tv, te = _lr_me_add(tv, te, I_eff_hh_v[ha], I_eff_hh_e[ha])
                        end
                    end
                    I_eff_tot_v = tv; I_eff_tot_e = te
                    I_eff_tot_peak_v = tv; I_eff_tot_peak_e = te
                end
                inf_cnt_hh[h] -= 1
            end
            dest = ev.dest_v
            if dest != 0 && is_auto[dest]
                node_comp[j] = dest
                eid = node_eid[j]
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                node_ι[j] = ι_new
                rk_new = rel_κ_vec[dest]
                if rk_new > 0.0
                    ci_new = comp_to_inf_idx[dest]
                    wv, we = _lr_me_mul(rk_new, 0, ι_new, 0)
                    hcv, hce = _lr_me_add(I_eff_hh_by_c_v[ci_new, h], I_eff_hh_by_c_e[ci_new, h], wv, we)
                    I_eff_hh_by_c_v[ci_new, h] = hcv; I_eff_hh_by_c_e[ci_new, h] = hce
                    if _lr_me_gt(hcv, hce, I_eff_hh_by_c_pv[ci_new, h], I_eff_hh_by_c_pe[ci_new, h])
                        I_eff_hh_by_c_pv[ci_new, h] = hcv; I_eff_hh_by_c_pe[ci_new, h] = hce
                    end
                    tcv, tce = _lr_me_add(I_eff_tot_by_c_v[ci_new], I_eff_tot_by_c_e[ci_new], wv, we)
                    I_eff_tot_by_c_v[ci_new] = tcv; I_eff_tot_by_c_e[ci_new] = tce
                    if _lr_me_gt(tcv, tce, I_eff_tot_by_c_pv[ci_new], I_eff_tot_by_c_pe[ci_new])
                        I_eff_tot_by_c_pv[ci_new] = tcv; I_eff_tot_by_c_pe[ci_new] = tce
                    end
                    I_eff_hh_v[h], I_eff_hh_e[h] = _lr_me_add(I_eff_hh_v[h], I_eff_hh_e[h], wv, we)
                    if _lr_me_gt(I_eff_hh_v[h], I_eff_hh_e[h], I_eff_hh_peak_v[h], I_eff_hh_peak_e[h])
                        I_eff_hh_peak_v[h] = I_eff_hh_v[h]; I_eff_hh_peak_e[h] = I_eff_hh_e[h]
                    end
                    I_eff_tot_v, I_eff_tot_e = _lr_me_add(I_eff_tot_v, I_eff_tot_e, wv, we)
                    if _lr_me_gt(I_eff_tot_v, I_eff_tot_e, I_eff_tot_peak_v, I_eff_tot_peak_e)
                        I_eff_tot_peak_v = I_eff_tot_v; I_eff_tot_peak_e = I_eff_tot_e
                    end
                    inf_cnt_hh[h] += 1
                    _activate_hh!(h)
                end
                spec = auto_exits_vec[dest]
                if spec !== nothing && spec.policy !== :absorbing
                    next_hop = ev.hop_step + 1
                    τ, u_next, rx_next = _sample_autonomous_hop_at(noise, spec, eid, next_hop, t)
                    if isfinite(τ)
                        ev_seq += 1
                        push!(event_heap, _NetAutoEvent(t + τ, ev_seq, j, dest, u_next, rx_next, next_hop, ι_new, t + τ, t))
                    end
                end
            elseif dest == s_sp
                # SIRS re-entry into susceptible pool of household h!
                node_comp[j] = s_sp
                reentry_count[j] += 1
                α = d_sus === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_SUS, d_sus, 1, reentry_count[j], j)
                e = draw_exp(noise, LANE_REENTRY, 1, reentry_count[j], j)
                node_α[j] = α
                node_e[j] = e
                node_base_glob_v[j] = A_glob_v; node_base_glob_e[j] = A_glob_e
                node_base_hh_v[j] = A_hh_v[h]; node_base_hh_e[j] = A_hh_e[h]
                Q[j] = _safe_q_threshold(e, α, A_glob + A_hh[h])
                if α > 0.0 && isfinite(e)
                    inc_v, inc_e = if e > 0.0
                        me, ee = frexp(e); mα, eα = frexp(α)
                        _lr_me_norm(me / mα, ee - eα)
                    else
                        (0.0, 0)
                    end
                    bv, be = _lr_me_add(A_glob_v, A_glob_e, A_hh_v[h], A_hh_e[h])
                    tv, te = _lr_me_add(bv, be, inc_v, inc_e)
                    node_sort_key[j] = tv > 0.0 ? (log(tv) + Float64(te) * log(2.0)) : -Inf
                else
                    node_sort_key[j] = Inf
                end
                _insert_hh_reentrant!(h, j)
            else
                node_comp[j] = 0
            end
            if inf_cnt_hh[h] <= 0
                inf_cnt_hh[h] = 0
                I_eff_hh_v[h] = 0.0; I_eff_hh_e[h] = 0
                I_eff_hh_peak_v[h] = 0.0; I_eff_hh_peak_e[h] = 0
                @inbounds for ci in 1:n_inf_c
                    I_eff_hh_by_c_v[ci, h] = 0.0; I_eff_hh_by_c_e[ci, h] = 0
                    I_eff_hh_by_c_pv[ci, h] = 0.0; I_eff_hh_by_c_pe[ci, h] = 0
                end
                _deactivate_hh!(h)
            end
            if isempty(active_hhs_vec)
                I_eff_tot_v = 0.0; I_eff_tot_e = 0
                I_eff_tot_peak_v = 0.0; I_eff_tot_peak_e = 0
                fill!(I_eff_tot_by_c_v, 0.0); fill!(I_eff_tot_by_c_e, 0)
                fill!(I_eff_tot_by_c_pv, 0.0); fill!(I_eff_tot_by_c_pe, 0)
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
        end
    end

    ledger = save_events ? EventLedger(ev_times, ev_rxs) : nothing
    return (t = ts, u = us, retcode = retcode, events = ledger, n_events = n_events,
            rebase_count = 0, min_margin = Inf,
            severity = Dict{Symbol, Float64}(), final_pressure = Dict{Symbol, Float64}(),
            transmission_tree = nothing)
end

# ---------------------------------------------------------------------------
# MultiLayer lowering helper (sparse local graph; global mixing handled in O(N)!)
# ---------------------------------------------------------------------------

function _multilayer_to_network(ml::MultiLayer; include_global::Bool = false)::NetworkContact
    N = ml.N
    w_maps = [Dict{Int, Float64}() for _ in 1:N]
    for layer in ml.layers
        β_l = layer.β
        β_l > 0.0 || continue
        for grp in layer.groups
            length(grp) < 2 && continue
            denom = layer.freq_dep ? Float64(length(grp)) : 1.0
            w_pair = β_l / denom
            for j in grp, i in grp
                i == j && continue
                w_maps[j][i] = get(w_maps[j], i, 0.0) + w_pair
            end
        end
    end
    if include_global && ml.β_global > 0.0
        wg = ml.β_global / Float64(N)
        for j in 1:N, i in 1:N
            i == j && continue
            w_maps[j][i] = get(w_maps[j], i, 0.0) + wg
        end
    end
    out_nb = [sort!(Tuple{Int, Float64}[(i, w) for (i, w) in w_maps[j]]; by = first) for j in 1:N]
    return NetworkContact(N, out_nb)
end

function _multilayer_to_prob_network(ml::MultiLayer)::NetworkContact
    N = ml.N
    h_maps = [Dict{Int, Float64}() for _ in 1:N]
    for layer in ml.layers
        β_l = layer.β
        β_l > 0.0 || continue
        for grp in layer.groups
            length(grp) < 2 && continue
            denom = layer.freq_dep ? Float64(length(grp)) : 1.0
            p_pair = β_l / denom
            (0.0 <= p_pair <= 1.0) ||
                throw(DomainError(p_pair, "SellkeDiscrete(hazard_mode=:probability): MultiLayer per-layer edge probability must lie in [0, 1]; got $p_pair."))
            h_pair = p_pair == 1.0 ? Inf : -log1p(-p_pair)
            for j in grp, i in grp
                i == j && continue
                h_maps[j][i] = get(h_maps[j], i, 0.0) + h_pair
            end
        end
    end
    out_nb = [sort!(Tuple{Int, Float64}[(i, h) for (i, h) in h_maps[j]]; by = first) for j in 1:N]
    return _NetworkContact_allow_inf(N, out_nb)
end

function _get_cached_multilayer_net(ml::MultiLayer; prob_mode::Bool = false)::NetworkContact
    ref = prob_mode ? ml._cached_prob_net : ml._cached_net
    net = Base.@lock ml._lock ref[]
    net !== nothing && return net::NetworkContact
    return Base.@lock ml._lock begin
        net2 = ref[]
        if net2 === nothing
            net2 = prob_mode ? _multilayer_to_prob_network(ml) : _multilayer_to_network(ml; include_global = false)
            ref[] = net2
        end
        net2::NetworkContact
    end
end

# R27-L16: Scale subnormal/underflowing MultiLayer pair weights by a shared power-of-two exponent
# so tiny `β_l / length(grp)` never rounds to 0 and drops active edges.
function _get_multilayer_net_scaled(ml::MultiLayer; prob_mode::Bool = false)::Tuple{NetworkContact, Int}
    needs_scale = false
    e_min = typemax(Int)
    e_max = typemin(Int)
    for layer in ml.layers
        β_l = layer.β
        β_l > 0.0 || continue
        mβ, eβ = frexp(β_l)
        for grp in layer.groups
            length(grp) < 2 && continue
            denom = layer.freq_dep ? Float64(length(grp)) : 1.0
            w_raw = β_l / denom
            _, ed = frexp(denom)
            et = eβ - ed
            if w_raw < floatmin(Float64) || (!prob_mode && et > 900)
                needs_scale = true
            end
            et < e_min && (e_min = et)
            et > e_max && (e_max = et)
        end
    end
    if !needs_scale
        return (_get_cached_multilayer_net(ml; prob_mode = prob_mode), 0)
    end
    local_w_exp = (!prob_mode && e_max > 900) ? (e_max - 900) : min(0, max(e_min, e_max - 900))
    N = ml.N
    w_maps = [Dict{Int, Float64}() for _ in 1:N]
    for layer in ml.layers
        β_l = layer.β
        β_l > 0.0 || continue
        mβ, eβ = frexp(β_l)
        for grp in layer.groups
            length(grp) < 2 && continue
            denom = layer.freq_dep ? Float64(length(grp)) : 1.0
            md, ed = frexp(denom)
            w_pair = if prob_mode
                p_raw = β_l / denom
                (0.0 <= p_raw <= 1.0) ||
                    throw(DomainError(p_raw, "SellkeDiscrete(hazard_mode=:probability): MultiLayer per-layer edge probability must lie in [0, 1]; got $p_raw."))
                if p_raw < floatmin(Float64)
                    ldexp(mβ / md, (eβ - ed) - local_w_exp)
                elseif p_raw == 1.0
                    Inf
                else
                    ldexp(-log1p(-p_raw), -local_w_exp)
                end
            else
                ldexp(mβ / md, (eβ - ed) - local_w_exp)
            end
            for j in grp, i in grp
                i == j && continue
                w_maps[j][i] = get(w_maps[j], i, 0.0) + w_pair
            end
        end
    end
    out_nb = [sort!(Tuple{Int, Float64}[(i, w) for (i, w) in w_maps[j]]; by = first) for j in 1:N]
    net = prob_mode ? _NetworkContact_allow_inf(N, out_nb) : NetworkContact(N, out_nb)
    return (net, local_w_exp)
end

function _simulate_network(report::CompilationReport,
                           u0::Vector{Int},
                           tspan::Tuple{Float64, Float64},
                           alg::SellkeNetwork;
                           noise::AbstractSellkeNoise,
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
        net, local_w_exp = _get_multilayer_net_scaled(c; prob_mode = false)
        return _simulate_network_graph(report, u0, tspan, net, alg.initial_infected;
                                       noise = noise, saveat = saveat, save_events = save_events,
                                       save_transmission_tree = save_transmission_tree,
                                       maxevents = maxevents, initial_condition = initial_condition,
                                       β_global = c.β_global, normalize_κ = true,
                                       local_w_exp = local_w_exp)
    else
        throw(ArgumentError("Unsupported contact structure `$(typeof(c))` for SellkeNetwork."))
    end
end
