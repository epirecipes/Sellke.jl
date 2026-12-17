# ===========================================================================
# O(1)-Threshold-Memory Count-Law Trajectory Engine: SellkeOrderStat (ADR-002)
# ===========================================================================

"""
    SellkeOrderStat(; rebase_interval::Int = 10_000)

Specialized `:counts`-contract Sellke trajectory engine (ADR-002).
Maintains `O(1)` threshold state per homogeneous driven compartment even at
`N = 10^7` and even in the presence of species-independent competing exits
(e.g., constant-rate vaccination `S --> V`, background mortality `S --> ∅`)
or re-entry (SIRS / births).

Strictly enforces `equivalence === :counts` (rejecting `:labelled` and `:coupled`
contracts without silent downgrading) and homogeneous susceptibility on all
driven compartments.
"""
struct SellkeOrderStat <: AbstractSellkeAlgorithm
    rebase_interval::Int
end

SellkeOrderStat(; rebase_interval::Int = 10_000) = SellkeOrderStat(rebase_interval)

function _order_stat_inner_loop!(
    driven_h_eval::_CompiledHazards{FH},
    driven_het_base_eval::_CompiledHazards{FB},
    entry_eval::_CompiledHazards{FE},
    adapted::AdaptedSystem,
    sc::StructuralClassification,
    plan::_DrivenPlan,
    auto_exits_vec::Vector{Union{Nothing, CompiledAutonomousExit}},
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
    has_het_inf::Bool,
    event_heap::BinaryMinHeap{_AutoEvent},
    noise::AbstractSellkeNoise,
    u::Vector{Int},
    u_counts::Vector{Float64},
    u_eff::Vector{Float64},
    chronic_u_eff::Vector{Float64},
    raw_sev::Vector{Float64},
    eff_sev::Vector{Float64},
    group_B::Vector{Float64},
    group_fire_idx::Vector{Int},
    group_noise_cls::Vector{Int},
    group_h::Vector{Float64},
    group_Λ::Vector{Float64},
    h_buf::Vector{Float64},
    h_alt_buf::Vector{Float64},
    entry_rates::Vector{Float64},
    entry_residuals::Vector{Float64},
    entry_fire_idx::Vector{Int},
    outcome_w::Vector{Float64},
    ts::Vector{Float64},
    us::Vector{Vector{Int}},
    save_grid::Union{Nothing, Vector{Float64}},
    save_cursor::Int,
    save_events::Bool,
    ev_times::Union{Nothing, Vector{Float64}},
    ev_rxs::Union{Nothing, Vector{Int}},
    t::Float64,
    t_end::Float64,
    ev_seq::Int,
    maxevents::Int,
    rebase_every::Int,
    u_eff_exp::Vector{Int},
    chronic_u_eff_exp::Vector{Int}
) where {FH, FB, FE}
    n_sp = length(u)
    groups = plan.groups
    driven_rx_list = plan.driven_rx_list
    grp_rx_pos = plan.grp_rx_pos
    het_rx_mode = plan.het_rx_mode
    entry_rxs = plan.entry_rxs
    is_auto = plan.is_auto
    auto_list = plan.active_auto
    nG = length(groups)
    class_fire_idx = ones(Int, length(plan.active_driven))
    has_driven_rxs = !isempty(driven_rx_list)
    has_entries = !isempty(entry_rxs)
    reactions = adapted.reactions
    const_tol = 1e-12

    n_events = 0
    rebase_count = 0
    retcode = SciMLBase.ReturnCode.Success
    entry_agent_seq = 0
    group_h_exp = zeros(Int, nG)
    h_exp_buf = zeros(Int, length(h_buf))

    while t <= t_end
        if !has_het_inf
            @inbounds for i in 1:n_sp
                fv = Float64(u[i])
                u_counts[i] = fv
                u_eff[i] = fv
            end
        else
            @inbounds for i in 1:n_sp
                fv = Float64(u[i])
                u_counts[i] = fv
                if u[i] == 0
                    u_eff[i] = 0.0
                    u_eff_exp[i] = 0
                elseif inf_dists[i] === nothing
                    u_eff[i] = fv
                    u_eff_exp[i] = 0
                end
            end
        end

        if has_driven_rxs
            if !has_het_inf
                driven_h_eval.eval!(h_buf, u_counts, t)
                fill!(h_exp_buf, 0)
            else
                _eval_driven_hazards_het!(h_buf, h_alt_buf, driven_h_eval,
                                          driven_het_base_eval, het_rx_mode,
                                          u_counts, u_eff, t, u_eff_exp, h_exp_buf)
            end
        end
        @inbounds for g_id in 1:nG
            grp = groups[g_id]
            if u[grp.src_sp] == 0
                group_h[g_id] = 0.0
                group_h_exp[g_id] = 0
            else
                gv = 0.0
                ge = 0
                rpos = grp_rx_pos[g_id]
                for k in eachindex(rpos)
                    idx_r = rpos[k]
                    hr = h_buf[idx_r]
                    if !isfinite(hr) || hr < -const_tol
                        error("Invalid per-capita hazard $hr for reaction #$(grp.rx_idxs[k]) at t=$t, u=$u.")
                    end
                    if hr > 0.0
                        gv, ge = _lr_me_add(gv, ge, hr, h_exp_buf[idx_r])
                    end
                end
                group_h[g_id] = gv
                group_h_exp[g_id] = ge
            end
        end

        if has_entries
            entry_eval.eval!(entry_rates, u_counts, t)
        end

        t_auto = isempty(event_heap) ? Inf : first(event_heap).time
        dt_auto = isfinite(t_auto) ? max(0.0, t_auto - t) : Inf

        dt_drv = Inf
        g_star = 0
        @inbounds for g_id in 1:nG
            na = u[groups[g_id].src_sp]
            hg = group_h[g_id]
            (na > 0 && hg > 0.0) || continue
            if !isfinite(group_B[g_id])
                grp_l = groups[g_id]
                group_B[g_id] = draw_exp(noise, LANE_Q_ORD, group_noise_cls[g_id], grp_l.group_local - 1, group_fire_idx[g_id])
            end
            he = group_h_exp[g_id]
            dt_g = if he == 0
                (group_B[g_id] / Float64(na)) / hg
            else
                dv, de = _lr_me_mul(Float64(na), 0, hg, he)
                _lr_me_div_rate(group_B[g_id], dv, de)
            end
            if dt_g < dt_drv
                dt_drv = dt_g
                g_star = g_id
            end
        end

        dt_ent = Inf
        e_star = 0
        if has_entries
            @inbounds for k in eachindex(entry_rxs)
                rk = entry_rates[k]
                if !isfinite(rk) || rk < -const_tol
                    error("Invalid entry rate $rk for reaction #$(entry_rxs[k]) at t=$t, u=$u.")
                end
                if rk > 0.0
                    dt_k = entry_residuals[k] / rk
                    if dt_k < dt_ent
                        dt_ent = dt_k
                        e_star = k
                    end
                end
            end
        end

        dt_min = min(dt_auto, dt_drv, dt_ent)
        auto_zero_dwell = !isempty(event_heap) && dt_auto == 0.0 && first(event_heap).time <= first(event_heap).enter_time
        drv_wins = !auto_zero_dwell && g_star != 0 && dt_drv <= dt_auto && dt_drv <= dt_ent
        is_auto_win = !drv_wins && (dt_auto <= dt_ent && !isempty(event_heap))
        t_cand = is_auto_win ? max(t, t_auto) : (t + dt_min)

        if !isfinite(dt_min) || t_cand > t_end
            if isfinite(t_end)
                dt_rem = t_end - t
                if dt_rem > 0.0
                    @inbounds for g_id in 1:nG
                        hg = group_h[g_id]
                        if hg > 0.0
                            he = group_h_exp[g_id]
                            group_Λ[g_id] += he == 0 ? (hg * dt_rem) : _scaled_prod_exp(dt_rem, hg, he)
                        end
                    end
                    @inbounds for u_idx in auto_list
                        if u[u_idx] > 0
                            raw_sev[u_idx] += Float64(u[u_idx]) * dt_rem
                            eff_sev[u_idx] += _scaled_prod_exp(dt_rem, u_eff[u_idx], u_eff_exp[u_idx])
                        end
                    end
                end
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
                t = t_end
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

        if dt_min > 0.0
            @inbounds for g_id in 1:nG
                hg = group_h[g_id]
                if hg > 0.0
                    he = group_h_exp[g_id]
                    dΛ_g = he == 0 ? (hg * dt_min) : _scaled_prod_exp(dt_min, hg, he)
                    group_Λ[g_id] += dΛ_g
                    na = u[groups[g_id].src_sp]
                    if na > 0 && isfinite(group_B[g_id])
                        val = group_B[g_id] - Float64(na) * dΛ_g
                        group_B[g_id] = val < 0.0 ? 0.0 : val
                    end
                end
            end
            @inbounds for u_idx in auto_list
                if u[u_idx] > 0
                    raw_sev[u_idx] += Float64(u[u_idx]) * dt_min
                    eff_sev[u_idx] += _scaled_prod_exp(dt_min, u_eff[u_idx], u_eff_exp[u_idx])
                end
            end
            if has_entries
                @inbounds for k in eachindex(entry_rxs)
                    rk = entry_rates[k]
                    if rk > 0.0
                        val = entry_residuals[k] - rk * dt_min
                        entry_residuals[k] = val < 0.0 ? 0.0 : val
                    end
                end
            end
        end

        t = t_next
        fired_rx = 0

        if drv_wins
            grp = groups[g_star]
            group_fire_idx[g_star] += 1
            cls_rank = class_fire_idx[grp.class_idx]
            class_fire_idx[grp.class_idx] += 1
            eid = pack_entity_id(group_noise_cls[g_star], cls_rank)

            n_out = length(grp.outcome_nets)
            out_idx = 1
            if n_out > 1
                rpos = grp_rx_pos[g_star]
                max_he = typemin(Int)
                for oi in 1:n_out
                    for local_ri in grp.outcome_rx_groups[oi]
                        idx_r = rpos[local_ri]
                        hv = h_buf[idx_r]
                        if hv > 0.0
                            _, ev = frexp(hv)
                            ef = ev + h_exp_buf[idx_r]
                            ef > max_he && (max_he = ef)
                        end
                    end
                end
                for oi in 1:n_out
                    w = 0.0
                    if max_he > typemin(Int)
                        for local_ri in grp.outcome_rx_groups[oi]
                            idx_r = rpos[local_ri]
                            hv = h_buf[idx_r]
                            if hv > 0.0
                                mv, ev = frexp(hv)
                                w += ldexp(mv, ev + h_exp_buf[idx_r] - max_he)
                            end
                        end
                    end
                    outcome_w[oi] = w
                end
                out_idx = draw_categorical(noise, @view(outcome_w[1:n_out]), eid, 1, 1)
            end

            rxs_oi = grp.outcome_rx_groups[out_idx]
            fired_rx = (save_events && length(rxs_oi) > 1) ?
                       _pick_fired_rx(noise, grp, rxs_oi, grp_rx_pos[g_star], h_buf, eid, out_idx, h_exp_buf) :
                       grp.rx_idxs[rxs_oi[1]]
            net = grp.outcome_nets[out_idx]
            dest = grp.outcome_dests[out_idx]
            _checked_apply_net!(u, net)
            # Draw next Rényi spacing only while susceptible pool remains non-empty
            if u[grp.src_sp] > 0
                group_B[g_star] = draw_exp(noise, LANE_Q_ORD, group_noise_cls[g_star], grp.group_local - 1, group_fire_idx[g_star])
            else
                group_B[g_star] = Inf
            end

            if dest !== nothing && is_auto[dest]
                spec = auto_exits_vec[dest]
                if !has_het_inf
                    ι = 1.0
                else
                    d_inf = inf_dists[dest]
                    if d_inf === nothing
                        ι = 1.0
                    else
                        ι = draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                        _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι)
                    end
                end
                if spec !== nothing && spec.policy !== :absorbing
                    τ, u_next, rx_next = _sample_autonomous_hop_at(noise, spec, eid, 1, t)
                    if isfinite(τ)
                        ev_seq += 1
                        push!(event_heap, _AutoEvent(t + τ, ev_seq, eid, dest, u_next, rx_next, 1, ι, t))
                    elseif has_het_inf && inf_dists[dest] !== nothing
                        _add_u_eff_scaled!(chronic_u_eff, chronic_u_eff_exp, dest, ι)
                    end
                end
            end

        elseif dt_auto <= dt_ent && !isempty(event_heap)
            ev = pop!(event_heap)
            fired_rx = ev.rx_idx
            rx = reactions[fired_rx]
            _checked_apply_net!(u, rx.net)
            if has_het_inf && inf_dists[ev.src_u] !== nothing
                _sub_u_eff_exact!(u_eff, ev.src_u, u[ev.src_u], ev.infectivity, event_heap, chronic_u_eff, nothing, nothing, nothing, u_eff_exp, chronic_u_eff_exp)
            end
            dest = ev.dest_v
            if dest != 0 && is_auto[dest]
                spec = auto_exits_vec[dest]
                if !has_het_inf
                    ι = 1.0
                else
                    d_inf = inf_dists[dest]
                    if d_inf === nothing
                        ι = 1.0
                    else
                        ι = draw_from_dist(noise, LANE_HET_INF, d_inf, ev.entity_id, dest, 1)
                        _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι)
                    end
                end
                if spec !== nothing && spec.policy !== :absorbing
                    next_hop = ev.hop_step + 1
                    τ, u_next, rx_next = _sample_autonomous_hop_at(noise, spec, ev.entity_id, next_hop, t)
                    if isfinite(τ)
                        ev_seq += 1
                        push!(event_heap, _AutoEvent(t + τ, ev_seq, ev.entity_id, dest, u_next, rx_next, next_hop, ι, t))
                    elseif has_het_inf && inf_dists[dest] !== nothing
                        _add_u_eff_scaled!(chronic_u_eff, chronic_u_eff_exp, dest, ι)
                    end
                end
            end
        else
            r_idx = entry_rxs[e_star]
            fired_rx = r_idx
            rx = reactions[r_idx]
            _checked_apply_net!(u, rx.net)
            entry_fire_idx[e_star] += 1
            entry_residuals[e_star] = draw_exp(noise, LANE_CHANNEL, r_idx, 0, entry_fire_idx[e_star])
            dest = sc.reaction_dests[r_idx]
            if dest !== nothing && is_auto[dest]
                entry_agent_seq += 1
                eid = pack_entity_id(20000, entry_agent_seq)
                spec = auto_exits_vec[dest]
                if !has_het_inf
                    ι = 1.0
                else
                    d_inf = inf_dists[dest]
                    if d_inf === nothing
                        ι = 1.0
                    else
                        ι = draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                        _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι)
                    end
                end
                if spec !== nothing && spec.policy !== :absorbing
                    τ, u_next, rx_next = _sample_autonomous_hop_at(noise, spec, eid, 1, t)
                    if isfinite(τ)
                        ev_seq += 1
                        push!(event_heap, _AutoEvent(t + τ, ev_seq, eid, dest, u_next, rx_next, 1, ι, t))
                    elseif has_het_inf && inf_dists[dest] !== nothing
                        _add_u_eff_scaled!(chronic_u_eff, chronic_u_eff_exp, dest, ι)
                    end
                end
            end
        end

        n_events += 1
        if has_het_inf && rebase_every < typemax(Int) && (n_events % rebase_every == 0)
            @inbounds for u_idx in auto_list
                spec = auto_exits_vec[u_idx]
                if inf_dists[u_idx] !== nothing && spec !== nothing && spec.policy !== :absorbing
                    u_eff[u_idx] = 0.0
                    u_eff_exp[u_idx] = 0
                    _add_u_eff_scaled_pair!(u_eff, u_eff_exp, u_idx, chronic_u_eff[u_idx], chronic_u_eff_exp[u_idx])
                end
            end
            @inbounds for ev_h in event_heap.valtree
                spec = auto_exits_vec[ev_h.src_u]
                if inf_dists[ev_h.src_u] !== nothing && spec !== nothing && spec.policy !== :absorbing
                    _add_u_eff_scaled!(u_eff, u_eff_exp, ev_h.src_u, ev_h.infectivity)
                end
            end
            rebase_count += 1
        end
        if save_events
            push!(ev_times::Vector{Float64}, t)
            push!(ev_rxs::Vector{Int}, fired_rx)
        end
        if save_grid === nothing
            push!(ts, t)
            push!(us, copy(u))
        end
    end

    return (n_events = n_events, rebase_count = rebase_count, retcode = retcode)
end

function _simulate_order_stat(report::CompilationReport,
                              u0::Vector{Int},
                              tspan::Tuple{Float64, Float64},
                              alg::SellkeOrderStat;
                              noise::AbstractSellkeNoise,
                              saveat = nothing,
                              save_events::Bool = false,
                              maxevents::Int = 10_000_000,
                              initial_condition = :fresh,
                              exit_grouping::Symbol = :role)
    sc = report.structural
    adapted = sc.adapted
    validate_initial_history(initial_condition, adapted, u0)
    if report.equivalence !== :counts
        throw(ArgumentError("SellkeOrderStat is strictly a `:counts`-contract optimization; got `equivalence = :$(report.equivalence)`. Use `SellkeIndividual()` for `:labelled` or `:coupled` contracts."))
    end

    if !adapted.is_autonomous || any(rx -> rx.time_dependent, adapted.reactions)
        throw(ArgumentError("SellkeOrderStat supports autonomous models only; use `SellkeHybrid()` for time-dependent hazards."))
    end
    if _has_infectivity_kernels(adapted)
        throw(ArgumentError("SellkeOrderStat does not support age-of-infection `@infectivity` kernels; use `SellkeHybrid()` / `SellkeRenewal()` or `SellkeDiscrete()`."))
    end
    if report.level === :rtc || report.level === :unsupported
        throw(ArgumentError("SellkeOrderStat requires a `:final_size` or `:trajectory` model; got `:$(report.level)`."))
    end

    sus_dists, inf_dists = _get_cached_het_dists(report)
    has_het_inf = any(!isnothing, inf_dists)
    plan = _get_cached_driven_plan(report, exit_grouping)
    active_driven = plan.active_driven
    groups = plan.groups
    driven_rx_list = plan.driven_rx_list
    entry_rxs = plan.entry_rxs

    for d_sp in active_driven
        if sus_dists[d_sp] !== nothing
            throw(ArgumentError("SellkeOrderStat requires homogeneous susceptibility on driven compartment `$(adapted.species_names[d_sp])`; use `SellkeIndividual()` for heterogeneous susceptibility."))
        end
        if inf_dists[d_sp] !== nothing
            throw(ArgumentError("SellkeOrderStat does not support `[infectivity]` heterogeneity on driven compartment `$(adapted.species_names[d_sp])`; use `SellkeIndividual()` or `SellkeHybrid()`."))
        end
    end
    for grp in groups
        if grp.threshold_dist !== nothing
            throw(ArgumentError("SellkeOrderStat requires exponential Sellke thresholds; use `SellkeIndividual()` or `SellkeHybrid()` for generalized `[threshold = ...]` reactions."))
        end
    end

    t0, t_end = tspan
    (isfinite(t0) && t_end >= t0) ||
        throw(ArgumentError("Invalid tspan ($t0, $t_end): requires finite t0 and t_end >= t0."))

    n_sp = length(adapted.species)
    length(u0) == n_sp || throw(ArgumentError("u0 length mismatch."))
    all(>=(0), u0) || throw(ArgumentError("Initial species counts must be non-negative integers."))

    auto_exits_vec = _get_cached_auto_exits_vec(report)

    h_buf = Vector{Float64}(undef, length(driven_rx_list))
    h_alt_buf = has_het_inf ? Vector{Float64}(undef, length(driven_rx_list)) : Float64[]
    u_counts = Vector{Float64}(undef, n_sp)
    entry_rates = Vector{Float64}(undef, length(entry_rxs))
    entry_residuals = isempty(entry_rxs) ? Float64[] :
        Float64[draw_exp(noise, LANE_CHANNEL, entry_rxs[k], 0, 1) for k in eachindex(entry_rxs)]
    entry_fire_idx = isempty(entry_rxs) ? Int[] : ones(Int, length(entry_rxs))

    nG = length(groups)
    group_noise_cls = Int[something(findfirst(==(groups[g].src_sp), sc.driven), groups[g].class_idx) for g in 1:nG]
    group_B = Float64[u0[groups[g].src_sp] > 0 ?
        draw_exp(noise, LANE_Q_ORD, group_noise_cls[g], groups[g].group_local - 1, 1) : Inf for g in 1:nG]
    group_fire_idx = ones(Int, nG)
    group_h = zeros(Float64, nG)
    group_Λ = zeros(Float64, nG)

    u = copy(u0)
    u_eff = Vector{Float64}(undef, n_sp)
    u_eff_exp = zeros(Int, n_sp)
    chronic_u_eff = zeros(Float64, n_sp)
    chronic_u_eff_exp = zeros(Int, n_sp)
    @inbounds for i in 1:n_sp
        u_eff[i] = Float64(u0[i])
    end
    if has_het_inf
        for u_idx in plan.active_auto
            if inf_dists[u_idx] !== nothing
                u_eff[u_idx] = 0.0
            end
        end
    end
    raw_sev = zeros(Float64, n_sp)
    eff_sev = zeros(Float64, n_sp)

    # Initialize autonomous founders (supporting all ADR-006 initial conditions!)
    struct_driven_set = Set(sc.driven)
    event_heap = BinaryMinHeap{_AutoEvent}()
    ev_seq = 0
    founder_seq = 0
    auto_init_order = plan.active_auto
    for u_idx in auto_init_order
        spec = auto_exits_vec[u_idx]
        if (u_idx in struct_driven_set) && (spec === nothing || spec.policy === :absorbing) &&
           (!has_het_inf || inf_dists[u_idx] === nothing)
            continue
        end
        d_inf_u = has_het_inf ? inf_dists[u_idx] : nothing
        if (spec === nothing || spec.policy === :absorbing) && d_inf_u === nothing
            founder_seq += u0[u_idx]
            continue
        end
        for occ_idx in 1:u0[u_idx]
            founder_seq += 1
            eid = pack_entity_id(0, founder_seq)
            d_inf = has_het_inf ? inf_dists[u_idx] : nothing
            ι = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, u_idx, 1)
            if d_inf !== nothing
                _add_u_eff_scaled!(u_eff, u_eff_exp, u_idx, ι)
            end
            if spec !== nothing && spec.policy !== :absorbing
                τ, u_next, rx_idx = sample_initial_autonomous_hop(
                    noise, spec, initial_condition, adapted.species_names[u_idx], occ_idx, eid, t0
                )
                if isfinite(τ)
                    ev_seq += 1
                    push!(event_heap, _AutoEvent(t0 + τ, ev_seq, eid, u_idx, _dest_to_int(u_next), rx_idx, 1, ι, t0))
                elseif d_inf !== nothing
                    _add_u_eff_scaled!(chronic_u_eff, chronic_u_eff_exp, u_idx, ι)
                end
            end
        end
    end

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
    rebase_every = alg.rebase_interval > 0 ? alg.rebase_interval : typemax(Int)
    outcome_w = Vector{Float64}(undef, plan.max_outcomes)

    res = _order_stat_inner_loop!(
        plan.driven_h_eval, plan.driven_het_base_eval, plan.entry_eval,
        adapted, sc, plan, auto_exits_vec, inf_dists, has_het_inf,
        event_heap, noise, u, u_counts, u_eff, chronic_u_eff, raw_sev, eff_sev,
        group_B, group_fire_idx, group_noise_cls, group_h, group_Λ,
        h_buf, h_alt_buf, entry_rates, entry_residuals, entry_fire_idx,
        outcome_w, ts, us, save_grid, save_cursor, save_events, ev_times, ev_rxs,
        t0, t_end, ev_seq, maxevents, rebase_every, u_eff_exp, chronic_u_eff_exp
    )

    sps_names = adapted.species_names
    final_Λ = Dict{Symbol, Float64}()
    for (g_id, grp) in enumerate(groups)
        key = grp.group_local == 1 ? sps_names[grp.src_sp] :
              Symbol(sps_names[grp.src_sp], :_g, grp.group_local)
        final_Λ[key] = group_Λ[g_id]
    end
    sev_dict = Dict{Symbol, Float64}(sps_names[u_idx] => raw_sev[u_idx] for u_idx in plan.active_auto)
    ledger = save_events ? EventLedger(ev_times, ev_rxs) : nothing

    return (t = ts, u = us, retcode = res.retcode, events = ledger, n_events = res.n_events,
            rebase_count = res.rebase_count, min_margin = Inf, severity = sev_dict, final_pressure = final_Λ)
end
