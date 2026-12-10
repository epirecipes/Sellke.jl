# ===========================================================================
# Discrete-Time Sellke Construction: SellkeDiscrete
# (Reed–Frost / Chain-Binomial, Discrete Renewal, Open Demography & Networks)
# ===========================================================================

"""
    reed_frost_rate(p::Real) -> Float64

Convert a Reed–Frost per-contact (or per-step) transmission probability `p ∈ [0, 1]`
into the exact equivalent log-survival hazard rate `-log(1 - p)` (returning `Inf` at
`p == 1`).

Under `SellkeDiscrete(; dt = 1.0, hazard_mode = :exp_survival)` (or `SellkeFinalSize()`
with `Dirac(1.0)` infectious period), setting `β = reed_frost_rate(p) * N` reproduces
the exact Reed–Frost chain-binomial law `q_t = (1 - p)^I_t`.
"""
function reed_frost_rate(p::Real)::Float64
    pf = Float64(p)
    (isfinite(pf) && 0.0 <= pf <= 1.0) ||
        throw(DomainError(pf, "reed_frost_rate requires probability p ∈ [0, 1]; got $p."))
    return pf == 1.0 ? Inf : -log1p(-pf)
end

"""
    SellkeDiscrete(; dt = 1.0,
                     hazard_mode = :exp_survival,
                     within_step = :substep,
                     dwell_rounding = :ceil,
                     contact = WellMixed(),
                     initial_infected = Int[],
                     interventions = ScheduledIntervention[],
                     rebase_interval = 10_000)

Exact discrete-time Sellke simulation engine supporting:
- **Guaranteed nonnegative populations (`u(t) >= 0` always)** under both hazard modes:
  - `hazard_mode = :exp_survival` *(default; alias `:rate`)*: maps per-capita hazard
    expressions `h(u, t) >= 0` through the exact exponential survival link
    `p_step = 1 - exp(-h(u, t) * dt) ∈ [0, 1)` (incremental pressure `ΔΛ = h * dt`).
    Never produces negative populations for any `dt > 0` and converges pathwise to
    continuous-time `SellkeIndividual()` as `dt -> 0`.
  - `hazard_mode = :probability`: interprets reaction parameters directly as per-contact
    or per-step probabilities `p ∈ [0, 1]` (Reed–Frost `q_t = (1 - p)^I_t`,
    `ΔΛ = -log(1 - p) * I_t`), throwing `DomainError` if any probability lies outside `[0, 1]`.
- **Within-step competing exits** (`within_step = :substep` for piecewise-constant
  competing hazards via fractional crossing times, or `:ordered` for group-priority order).
- **Non-exponential & discrete dwell times** (`Dirac`, `DiscreteNonParametric`, `Geometric`,
  `Gamma`, `Weibull`, `@branch`, `CompetingRisks`), `@infectivity` discrete renewal kernels,
  time-varying hazards, `ScheduledIntervention`, open populations (births/deaths/SIRS),
  individual susceptibility/infectivity heterogeneity, `save_transmission_tree = true`,
  and structured contact populations (`NetworkContact`, `Households`, `MultiLayer`, `SpatialKernel`).
"""
struct SellkeDiscrete{C <: AbstractContactStructure} <: AbstractSellkeAlgorithm
    dt::Float64
    hazard_mode::Symbol
    within_step::Symbol
    dwell_rounding::Symbol
    contact::C
    initial_infected::Vector{Int}
    interventions::Vector{ScheduledIntervention}
    rebase_interval::Int
end

function SellkeDiscrete(; dt::Real = 1.0,
                        hazard_mode::Symbol = :exp_survival,
                        within_step::Symbol = :substep,
                        dwell_rounding::Symbol = :ceil,
                        contact::AbstractContactStructure = WellMixed(),
                        initial_infected::AbstractVector{<:Integer} = Int[],
                        interventions::AbstractVector{ScheduledIntervention} = ScheduledIntervention[],
                        rebase_interval::Int = 10_000)
    dtf = Float64(dt)
    (isfinite(dtf) && dtf > 0.0) ||
        throw(ArgumentError("SellkeDiscrete requires finite dt > 0; got $dt."))
    hm = hazard_mode === :rate ? :exp_survival : hazard_mode
    (hm === :exp_survival || hm === :probability) ||
        throw(ArgumentError("SellkeDiscrete `hazard_mode` must be `:exp_survival` (or `:rate`) or `:probability`; got `:$hazard_mode`."))
    (within_step === :substep || within_step === :ordered) ||
        throw(ArgumentError("SellkeDiscrete `within_step` must be `:substep` or `:ordered`; got `:$within_step`."))
    (dwell_rounding === :ceil || dwell_rounding === :round) ||
        throw(ArgumentError("SellkeDiscrete `dwell_rounding` must be `:ceil` or `:round`; got `:$dwell_rounding`."))
    ivs = sort(collect(interventions); by = iv -> iv.time)
    return SellkeDiscrete(dtf, hm, within_step, dwell_rounding, contact,
                          Int.(initial_infected), ivs, rebase_interval)
end

SellkeDiscrete(dt::Real; kwargs...) = SellkeDiscrete(; dt = dt, kwargs...)

# ---------------------------------------------------------------------------
# Cached per-reaction linear probability metadata (for hazard_mode = :probability)
# ---------------------------------------------------------------------------

struct _DiscreteProbRxInfo
    is_linear_pairwise::Bool
    donor_sp::Int          # > 0 if h_r(u) = coeff * u[donor_sp]
    coeff::Float64         # constant per-contact probability p ∈ [0, 1]
    log_escape::Float64    # -log1p(-coeff) (or Inf if coeff == 1.0)
end

function _build_discrete_prob_info(adapted::AdaptedSystem, sc::StructuralClassification,
                                   driven_rx_list::Vector{Int},
                                   param_values::Dict{Any, Float64})::Vector{_DiscreteProbRxInfo}
    sps = adapted.species
    auto_set = Set(sc.autonomous)
    subs_map = Dict{Any, Any}(p => v for (p, v) in param_values)
    infos = Vector{_DiscreteProbRxInfo}(undef, length(driven_rx_list))
    for (k, r_idx) in enumerate(driven_rx_list)
        h_sub = Symbolics.substitute(sc.per_capita_hazards[r_idx], subs_map)
        vars = Symbolics.get_variables(h_sub)
        deps = [si for (si, sp) in enumerate(sps) if (si in auto_set) && any(v -> isequal(v, sp), vars)]
        matched = false
        if length(deps) == 1 && !adapted.reactions[r_idx].time_dependent
            c_sp = deps[1]
            ok, coeff_ex = _linear_factor_in(h_sub, sps[c_sp])
            coeff = ok ? _extract_const_float(coeff_ex) : nothing
            if coeff !== nothing && isfinite(coeff)
                (0.0 <= coeff <= 1.0) ||
                    throw(DomainError(coeff, "SellkeDiscrete(hazard_mode=:probability): per-contact probability for reaction `$(adapted.reactions[r_idx].id)` must lie in [0, 1]; got $coeff."))
                infos[k] = _DiscreteProbRxInfo(true, c_sp, coeff, reed_frost_rate(coeff))
                matched = true
            end
        end
        if !matched
            infos[k] = _DiscreteProbRxInfo(false, 0, 0.0, 0.0)
        end
    end
    return infos
end

function _get_cached_discrete_prob_info(report::CompilationReport, plan::_DrivenPlan)::Vector{_DiscreteProbRxInfo}
    c = report.cache
    Base.@lock c.lock begin
        v = get(c.driven_plans, :__discrete_prob__, nothing)
        if v !== nothing
            return v::Vector{_DiscreteProbRxInfo}
        end
        info = _build_discrete_prob_info(report.structural.adapted, report.structural,
                                         plan.driven_rx_list, report.param_values)
        c.driven_plans[:__discrete_prob__] = info
        return info
    end
end

# ---------------------------------------------------------------------------
# Discrete dwell quantization & sampling (exact geometric / quantized non-exp)
# ---------------------------------------------------------------------------

@inline function _quantize_dwell_to_grid(τ::Float64, dt::Float64, rounding::Symbol)::Float64
    !isfinite(τ) && return Inf
    τ <= 0.0 && return 0.0
    steps = if rounding === :ceil
        max(1, ceil(Int, τ / dt - 1e-12))
    else
        max(1, round(Int, τ / dt))
    end
    return Float64(steps) * dt
end

@inline function _sample_discrete_hop_int(noise::SellkeNoise, spec::CompiledAutonomousExit,
                                          entity_id::UInt64, hop_step::Int,
                                          dt::Float64, hazard_mode::Symbol,
                                          dwell_rounding::Symbol)::Tuple{Float64, Int, Int}
    pol = spec.policy
    if pol === :absorbing
        return (Inf, 0, 0)
    elseif pol === :markov
        if hazard_mode === :probability
            # Each spec.rates[j] is a per-step exit probability p_j ∈ [0, 1]
            K = length(spec.rates)
            if K == 1
                p = @inbounds spec.rates[1]
                (0.0 <= p <= 1.0) || throw(DomainError(p, "SellkeDiscrete(hazard_mode=:probability): exit probability must lie in [0, 1]; got $p."))
                p == 0.0 && return (Inf, 0, 0)
                if p == 1.0
                    @inbounds return (dt, _dest_to_int(spec.dest_idxs[1]), spec.rx_idxs[1])
                end
                e = draw_exp(noise, LANE_DWELL, entity_id, 0, hop_step)
                λ = -log1p(-p)
                steps = max(1, ceil(Int, e / λ - 1e-12))
                @inbounds return (Float64(steps) * dt, _dest_to_int(spec.dest_idxs[1]), spec.rx_idxs[1])
            else
                # Multiple competing Markov exits with per-step probabilities p_j ∈ [0, 1]
                # Exact log-survival decomposition: total escape = ∏ (1 - p_j)
                any_one = 0
                λ_tot = 0.0
                @inbounds for j in 1:K
                    pj = spec.rates[j]
                    (0.0 <= pj <= 1.0) || throw(DomainError(pj, "SellkeDiscrete(hazard_mode=:probability): exit probability must lie in [0, 1]; got $pj."))
                    if pj == 1.0 && any_one == 0
                        any_one = j
                    elseif pj > 0.0
                        λ_tot += -log1p(-pj)
                    end
                end
                if any_one > 0
                    @inbounds return (dt, _dest_to_int(spec.dest_idxs[any_one]), spec.rx_idxs[any_one])
                end
                λ_tot <= 0.0 && return (Inf, 0, 0)
                e = draw_exp(noise, LANE_DWELL, entity_id, 0, hop_step)
                steps = max(1, ceil(Int, e / λ_tot - 1e-12))
                # Pick destination proportionally to -log(1 - p_j)
                u_pick = draw_uniform(noise, LANE_BRANCH, entity_id, 0, hop_step) * λ_tot
                acc = 0.0
                chosen = K
                @inbounds for j in 1:K
                    pj = spec.rates[j]
                    pj > 0.0 || continue
                    acc += -log1p(-pj)
                    if u_pick <= acc
                        chosen = j
                        break
                    end
                end
                @inbounds return (Float64(steps) * dt, _dest_to_int(spec.dest_idxs[chosen]), spec.rx_idxs[chosen])
            end
        else
            # Exact discrete-time geometric sojourn with p_step = 1 - exp(-total_rate * dt)
            # Coupled monotonically to continuous-time dwell e / total_rate!
            e = draw_exp(noise, LANE_DWELL, entity_id, 0, hop_step)
            τ_cont = e / spec.total_rate
            steps = max(1, ceil(Int, τ_cont / dt - 1e-12))
            k = length(spec.rx_idxs) == 1 ? 1 :
                draw_categorical(noise, spec.rates, entity_id, 0, hop_step)
            @inbounds return (Float64(steps) * dt, _dest_to_int(spec.dest_idxs[k]), spec.rx_idxs[k])
        end
    else
        τ_raw, d_int, rx = _sample_autonomous_hop_int(noise, spec, entity_id, hop_step)
        return (_quantize_dwell_to_grid(τ_raw, dt, dwell_rounding), d_int, rx)
    end
end

# ---------------------------------------------------------------------------
# Well-Mixed / Multi-Type / Renewal / Open-Population Discrete Engine
# ---------------------------------------------------------------------------

function _eval_discrete_step_hazards!(
    ΔΛ::Vector{Float64},
    h_buf::Vector{Float64},
    entry_rates::Vector{Float64},
    u_eff::Vector{Float64},
    u::Vector{Int},
    t::Float64,
    step_dt::Float64,
    hazard_mode::Symbol,
    prob_info::Union{Nothing, Vector{_DiscreteProbRxInfo}},
    driven_h_eval::_CompiledHazards{FH},
    entry_eval::_CompiledHazards{FE},
    plan::_DrivenPlan,
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
    has_het_inf::Bool,
    kernels::K,
    active_inf_map::AM,
    l1::L1
) where {FH, FE, K, AM, L1 <: Union{Nothing, Level1Data}}
    _update_kernel_u_eff!(u_eff, u, inf_dists, has_het_inf, kernels, active_inf_map, t)
    groups = plan.groups
    grp_rx_pos = plan.grp_rx_pos
    nG = length(groups)
    has_driven_rxs = !isempty(plan.driven_rx_list)
    has_entries = !isempty(plan.entry_rxs)

    if hazard_mode === :exp_survival && L1 !== Nothing && K === Nothing
        # Fast Level-1 B-matrix path (exact parity with SellkeFinalSize!)
        l1_classes = l1.classes
        l1_inf = l1.infectious
        l1_B = l1.B
        n_inf = length(l1_inf)
        @inbounds for a in 1:nG
            if u[l1_classes[a]] == 0
                ΔΛ[a] = 0.0
            else
                acc = 0.0
                for c_col in 1:n_inf
                    acc += l1_B[a, c_col] * u_eff[l1_inf[c_col]]
                end
                ΔΛ[a] = acc > 0.0 ? acc * step_dt : 0.0
            end
        end
    elseif hazard_mode === :exp_survival
        if has_driven_rxs
            driven_h_eval.eval!(h_buf, u_eff, t)
        end
        @inbounds for g_id in 1:nG
            grp = groups[g_id]
            if u[grp.src_sp] == 0
                ΔΛ[g_id] = 0.0
            else
                acc = 0.0
                rpos = grp_rx_pos[g_id]
                for k in eachindex(rpos)
                    hr = h_buf[rpos[k]]
                    if !isfinite(hr) || hr < -1e-12
                        error("Invalid per-capita hazard $hr for reaction #$(grp.rx_idxs[k]) at t=$t, u=$u.")
                    end
                    if hr > 0.0
                        acc += hr
                    end
                end
                ΔΛ[g_id] = acc * step_dt
            end
        end
    else
        # hazard_mode === :probability (strictly guarantees p ∈ [0, 1] and u >= 0!)
        pinfo = prob_info::Vector{_DiscreteProbRxInfo}
        need_eval = false
        @inbounds for k in eachindex(pinfo)
            if !pinfo[k].is_linear_pairwise
                need_eval = true
                break
            end
        end
        if need_eval && has_driven_rxs
            driven_h_eval.eval!(h_buf, u_eff, t)
        end
        # Store per-reaction log-escape hazard in h_buf for multi-outcome weighting
        @inbounds for k in eachindex(pinfo)
            pi = pinfo[k]
            if pi.is_linear_pairwise
                ue = u_eff[pi.donor_sp]
                h_buf[k] = ue > 0.0 ? (pi.coeff == 1.0 ? Inf : pi.log_escape * ue) : 0.0
            else
                pk = h_buf[k]
                if !isfinite(pk) || pk < -1e-12 || pk > 1.0 + 1e-12
                    throw(DomainError(pk, "SellkeDiscrete(hazard_mode=:probability): step probability must lie in [0, 1]; got $pk at t=$t, u=$u."))
                end
                pk_c = clamp(pk, 0.0, 1.0)
                h_buf[k] = pk_c == 1.0 ? Inf : (pk_c > 0.0 ? -log1p(-pk_c) : 0.0)
            end
        end
        @inbounds for g_id in 1:nG
            grp = groups[g_id]
            if u[grp.src_sp] == 0
                ΔΛ[g_id] = 0.0
            else
                acc = 0.0
                rpos = grp_rx_pos[g_id]
                for k in eachindex(rpos)
                    acc += h_buf[rpos[k]]
                end
                ΔΛ[g_id] = acc
            end
        end
    end

    if has_entries
        entry_eval.eval!(entry_rates, u_eff, t)
        @inbounds for k in eachindex(entry_rates)
            rk = entry_rates[k]
            if !isfinite(rk) || rk < -1e-12
                error("Invalid entry rate $rk at t=$t, u=$u.")
            end
            if rk < 0.0
                entry_rates[k] = 0.0
            end
        end
    end
    return nothing
end

function _simulate_discrete_wellmixed(report::CompilationReport,
                                      u0::Vector{Int},
                                      tspan::Tuple{Float64, Float64},
                                      alg::SellkeDiscrete;
                                      noise::SellkeNoise,
                                      saveat = nothing,
                                      save_events::Bool = false,
                                      save_transmission_tree::Bool = false,
                                      maxevents::Int = 10_000_000,
                                      initial_condition = :fresh,
                                      exit_grouping::Symbol = :role)
    validate_initial_condition(initial_condition)
    sc = report.structural
    adapted = sc.adapted

    if report.level === :rtc || report.level === :unsupported
        throw(ArgumentError("SellkeDiscrete requires a `:final_size` or `:trajectory` model; got `:$(report.level)`. Reasons: $(join(report.reasons, "; "))"))
    end

    t0, t_end = tspan
    (isfinite(t0) && t_end >= t0) ||
        throw(ArgumentError("Invalid tspan ($t0, $t_end): requires finite t0 and t_end >= t0."))

    n_sp = length(adapted.species)
    length(u0) == n_sp || throw(ArgumentError("u0 length mismatch."))
    all(>=(0), u0) || throw(ArgumentError("Initial species counts must be non-negative integers."))

    dt = alg.dt
    hazard_mode = alg.hazard_mode
    within_step = alg.within_step
    dwell_rounding = alg.dwell_rounding
    rebase_every = alg.rebase_interval > 0 ? alg.rebase_interval : typemax(Int)

    auto_exits_vec = _get_cached_auto_exits_vec(report)
    sus_dists, inf_dists = _get_cached_het_dists(report)
    has_het_inf = any(!isnothing, inf_dists)
    kernels = _get_cached_infectivity_kernels(report)
    plan = _get_cached_driven_plan(report, exit_grouping)

    active_driven = plan.active_driven
    groups = plan.groups
    groups_by_class = plan.groups_by_class
    driven_to_class_vec = plan.driven_to_class_vec
    driven_rx_list = plan.driven_rx_list
    grp_rx_pos = plan.grp_rx_pos
    entry_rxs = plan.entry_rxs
    is_auto = plan.is_auto
    reactions = adapted.reactions
    species_names = adapted.species_names

    prob_info = hazard_mode === :probability ? _get_cached_discrete_prob_info(report, plan) : nothing
    driven_h_eval = plan.driven_h_eval
    entry_eval = plan.entry_eval

    h_buf = Vector{Float64}(undef, length(driven_rx_list))
    entry_rates = Vector{Float64}(undef, length(entry_rxs))

    # State vectors
    u = copy(u0)
    u_eff = Vector{Float64}(undef, n_sp)
    @inbounds for i in 1:n_sp
        u_eff[i] = Float64(u0[i])
    end
    if has_het_inf || kernels !== nothing
        for u_idx in sc.autonomous
            if inf_dists[u_idx] !== nothing || (kernels !== nothing && haskey(kernels, u_idx))
                u_eff[u_idx] = 0.0
            end
        end
    end
    active_inf_map = kernels === nothing ? nothing : Dict{UInt64, _ActiveInfective}()
    raw_sev = zeros(Float64, n_sp)

    # Driven class pools
    nD = length(active_driven)
    nG = length(groups)
    Λ = zeros(Float64, nG)
    total_Λ = zeros(Float64, nG)
    ΔΛ = zeros(Float64, nG)
    Λ_old = zeros(Float64, nG)
    pools = Vector{_DrivenClassPool}(undef, nD)

    for c_idx in 1:nD
        d_sp = active_driven[c_idx]
        g_ids = groups_by_class[c_idx]
        na = u0[d_sp]
        d_sus = sus_dists[d_sp]
        if length(g_ids) == 1 && d_sus === nothing
            q1 = na > 0 ? draw_exp(noise, LANE_Q_ORD, c_idx, 0, 1) / Float64(na) : Inf
            pools[c_idx] = _DrivenClassPool(
                c_idx, d_sp, :lazy_ord, nothing,
                na, 0, q1, BinaryMinHeap{Tuple{Float64, Int}}(), 0,
                0, nothing, BinaryMinHeap{Tuple{Float64, Int}}[]
            )
            if report.equivalence === :labelled && na > 0
                _ = draw_permutation(noise, c_idx, na)
            end
        else
            active_ag = Dict{Int, Float64}()
            g_heaps = [BinaryMinHeap{Tuple{Float64, Int}}() for _ in eachindex(g_ids)]
            for ag in 1:na
                α = d_sus === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_SUS, d_sus, c_idx, 0, ag)
                active_ag[ag] = α
                for g_loc in eachindex(g_ids)
                    e = draw_exp(noise, LANE_Q_IND, c_idx, g_loc - 1, ag)
                    q = g_loc == 1 ? (α > 0.0 ? e / α : Inf) : e
                    push!(g_heaps[g_loc], (q, ag))
                end
            end
            pools[c_idx] = _DrivenClassPool(
                c_idx, d_sp, :per_agent, d_sus,
                na, 0, Inf, BinaryMinHeap{Tuple{Float64, Int}}(), 0,
                na, active_ag, g_heaps
            )
        end
    end

    # Optional TransmissionTree tracking (allocated only when requested)
    tree = nothing
    if save_transmission_tree
        ok_lin, rx_donor_sp, why = _analyze_donor_linearity(report, groups)
        if ok_lin
            fenwick_pools = Dict{Int, _FenwickPool}()
            for u_idx in sc.autonomous
                fenwick_pools[u_idx] = _FenwickPool(max(16, u0[u_idx] + 16))
            end
            tree = _TreeTracker(
                rx_donor_sp, String[], fenwick_pools, Dict{UInt64, Int}(),
                Int[], Int[], Float64[], Float64[], Symbol[], Union{Symbol, Nothing}[], UInt64[]
            )
        else
            @warn "TransmissionTree disabled (returning `nothing`): $why"
        end
    end

    # Initialize autonomous founders
    event_heap = BinaryMinHeap{_AutoEvent}()
    ev_seq = 0
    founder_seq = 0
    auto_init_order = (report.level === :final_size && report.level1 !== nothing) ?
                      report.level1.autonomous : sc.autonomous
    for u_idx in auto_init_order
        spec = auto_exits_vec[u_idx]
        has_k = kernels !== nothing && haskey(kernels, u_idx)
        for occ_idx in 1:u0[u_idx]
            founder_seq += 1
            eid = pack_entity_id(0, founder_seq)
            d_inf = has_het_inf ? inf_dists[u_idx] : nothing
            ι = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, u_idx, 1)
            if d_inf !== nothing && !has_k
                u_eff[u_idx] += ι
            end
            if has_k
                init_age = (initial_condition isa InitialHistory &&
                            haskey(initial_condition.ages, species_names[u_idx]) &&
                            occ_idx <= length(initial_condition.ages[species_names[u_idx]])) ?
                           initial_condition.ages[species_names[u_idx]][occ_idx] : 0.0
                active_inf_map[eid] = _ActiveInfective(eid, u_idx, t0, init_age, ι)
            end
            if tree !== nothing && spec !== nothing && spec.policy !== :absorbing
                nid = length(tree.t_node_ids) + 1
                push!(tree.t_node_ids, nid)
                push!(tree.t_infector, 0)
                push!(tree.t_inf_time, t0)
                push!(tree.t_rec_time, Inf)
                push!(tree.t_comp, species_names[u_idx])
                push!(tree.t_donor_comp, nothing)
                push!(tree.t_eids, eid)
                tree.node_of_eid[eid] = nid
                _fenwick_insert!(tree.fenwick_pools[u_idx], nid, ι)
            end
            if spec !== nothing && spec.policy !== :absorbing
                τ_disc, d_int, rx_idx = if initial_condition === :fresh
                    _sample_discrete_hop_int(noise, spec, eid, 1, dt, hazard_mode, dwell_rounding)
                else
                    τ_raw, u_next_r, rx_r = sample_initial_autonomous_hop(
                        noise, spec, initial_condition, species_names[u_idx], occ_idx, eid
                    )
                    (_quantize_dwell_to_grid(τ_raw, dt, dwell_rounding), _dest_to_int(u_next_r), rx_r)
                end
                if isfinite(τ_disc)
                    ev_seq += 1
                    push!(event_heap, _AutoEvent(t0 + τ_disc, ev_seq, eid, u_idx, d_int, rx_idx, 1, ι, t0))
                end
            end
        end
    end

    use_l1_B = (report.level === :final_size && report.level1 !== nothing &&
                exit_grouping === :role && nG == nD && hazard_mode === :exp_survival &&
                kernels === nothing && isempty(alg.interventions))
    l1_arg = use_l1_B ? report.level1 : nothing

    # Saveat grid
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
    outcome_w = Vector{Float64}(undef, plan.max_outcomes)

    ivs = isempty(alg.interventions) ? ScheduledIntervention[] :
          ScheduledIntervention[iv for iv in alg.interventions if t0 < iv.time <= t_end]
    iv_cursor = 1
    cur_pvals = nothing
    driven_h_exprs = nothing
    entry_p_exprs = nothing

    # Scratch buffers for synchronous step transitions
    crossed_map = Dict{Int, Tuple{Float64, Int, Int}}()   # ag => (score, g_loc, g_id)
    crossed_list = Tuple{Float64, Int, Int, Int}[]        # (score, ag, g_loc, g_id)
    pending_tree_inserts = Tuple{Int, Int, Float64}[]     # (dest, nid, ι)
    pending_auto_events = _AutoEvent[]
    pending_reentries = Int[]                             # dest_c

    t = t0
    step_idx = 0
    n_events = 0
    rebase_count = 0
    min_margin = Inf
    entry_agent_seq = 0
    retcode = SciMLBase.ReturnCode.Success
    has_entries = !isempty(entry_rxs)

    while t < t_end - 1e-12
        step_idx += 1
        step_dt = isfinite(t_end) ? min(dt, t_end - t) : dt
        t_next = isfinite(t_end) ? min(t_end, t0 + Float64(step_idx) * dt) : (t0 + Float64(step_idx) * dt)
        if t_next <= t
            break
        end

        # 1. Evaluate start-of-step hazards ΔΛ[1..nG] and entry rates at (u, u_eff, t)
        _eval_discrete_step_hazards!(
            ΔΛ, h_buf, entry_rates, u_eff, u, t, step_dt,
            hazard_mode, prob_info, driven_h_eval, entry_eval,
            plan, inf_dists, has_het_inf, kernels, active_inf_map, l1_arg
        )
        if use_l1_B && tree !== nothing && !isempty(driven_rx_list)
            driven_h_eval.eval!(h_buf, u_eff, t)
        end

        # Check extinction under t_end == Inf (no active hazards, no autonomous events, no entries)
        if !isfinite(t_end) && isempty(event_heap) && !has_entries
            any_pos = false
            @inbounds for g_id in 1:nG
                if ΔΛ[g_id] > 0.0
                    any_pos = true
                    break
                end
            end
            if !any_pos && iv_cursor > length(ivs)
                break
            end
        end

        # Accumulate start-of-step severities over [t, t_next]
        @inbounds for u_idx in sc.autonomous
            if u[u_idx] > 0
                raw_sev[u_idx] += Float64(u[u_idx]) * step_dt
            end
        end

        # Flush saveat strictly before t_next
        if save_grid !== nothing
            while save_cursor <= length(save_grid) && save_grid[save_cursor] < t_next
                push!(ts, save_grid[save_cursor])
                push!(us, copy(u))
                save_cursor += 1
            end
        end

        # Advance cumulative pressures Λ_old -> Λ (keep Λ finite if ΔΛ == Inf so future newborns remain valid)
        @inbounds for g_id in 1:nG
            Λ_old[g_id] = Λ[g_id]
            if ΔΛ[g_id] > 0.0 && isfinite(ΔΛ[g_id])
                Λ[g_id] += ΔΛ[g_id]
            end
        end

        empty!(pending_tree_inserts)
        empty!(pending_auto_events)
        empty!(pending_reentries)
        step_events = 0

        # 2. Driven threshold crossings during step [t, t_next]
        # Note: donors are attributed BEFORE autonomous exits at t_next remove them from fenwick_pools!
        for c_idx in 1:nD
            pool = pools[c_idx]
            gids = groups_by_class[c_idx]
            if pool.mode === :lazy_ord
                g_id = gids[1]
                ΔΛ[g_id] > 0.0 || continue
                grp = groups[g_id]
                Λ_lim = isfinite(ΔΛ[g_id]) ? Λ[g_id] : Inf
                while true
                    q_top = _peek_group_threshold(pool, 1)
                    (isfinite(q_top) && q_top <= Λ_lim) || break
                    _, eid = _pop_group_individual!(pool, 1, noise)
                    n_out = length(grp.outcome_nets)
                    out_idx = 1
                    if n_out > 1
                        if use_l1_B
                            u_entry = _choose_entry_compartment(noise, @view(l1_arg.P[grp.class_idx, :]), l1_arg.autonomous, eid)
                            found_o = findfirst(==(u_entry), grp.outcome_dests)
                            out_idx = found_o === nothing ? 1 : found_o
                        else
                            rpos = grp_rx_pos[g_id]
                            for oi in 1:n_out
                                w = 0.0
                                for local_ri in grp.outcome_rx_groups[oi]
                                    w += max(0.0, h_buf[rpos[local_ri]])
                                end
                                outcome_w[oi] = w
                            end
                            out_idx = draw_categorical(noise, @view(outcome_w[1:n_out]), eid, 1, 1)
                        end
                    end
                    fired_rx = grp.rx_idxs[grp.outcome_rx_groups[out_idx][1]]
                    net = grp.outcome_nets[out_idx]
                    dest = grp.outcome_dests[out_idx]

                    # Optional cause-conditioned donor attribution (start-of-step pool!)
                    donor_nid = 0
                    donor_sp = 0
                    if tree !== nothing && grp.is_infection_group && dest !== nothing && is_auto[dest]
                        rx_cands = grp.outcome_rx_groups[out_idx]
                        rpos = grp_rx_pos[g_id]
                        chosen_r = if length(rx_cands) == 1
                            grp.rx_idxs[rx_cands[1]]
                        else
                            tot_w = 0.0
                            for local_ri in rx_cands
                                tot_w += max(0.0, h_buf[rpos[local_ri]])
                            end
                            u_r = draw_uniform(noise, LANE_DONOR, n_events + 1, 0, 1) * tot_w
                            acc_w = 0.0
                            picked = grp.rx_idxs[rx_cands[end]]
                            for local_ri in rx_cands
                                acc_w += max(0.0, h_buf[rpos[local_ri]])
                                if u_r <= acc_w
                                    picked = grp.rx_idxs[local_ri]
                                    break
                                end
                            end
                            picked
                        end
                        donor_sp = get(tree.rx_donor_sp, chosen_r, 0)
                        if donor_sp > 0 && haskey(tree.fenwick_pools, donor_sp)
                            u_d = draw_uniform(noise, LANE_DONOR, n_events + 1, 1, 1)
                            donor_nid = _fenwick_sample(tree.fenwick_pools[donor_sp], u_d)
                        end
                    end

                    @inbounds for (si, dn) in net
                        u[si] += dn
                    end
                    n_events += 1
                    step_events += 1
                    if save_events
                        push!(ev_times::Vector{Float64}, t_next)
                        push!(ev_rxs::Vector{Int}, fired_rx)
                    end

                    if dest !== nothing
                        if is_auto[dest]
                            spec = auto_exits_vec[dest]
                            has_k_dest = kernels !== nothing && haskey(kernels, dest)
                            ι = (!has_het_inf || inf_dists[dest] === nothing) ? 1.0 :
                                draw_from_dist(noise, LANE_HET_INF, inf_dists[dest], eid, dest, 1)
                            if has_het_inf && inf_dists[dest] !== nothing && !has_k_dest
                                u_eff[dest] += ι
                            end
                            if has_k_dest
                                active_inf_map[eid] = _ActiveInfective(eid, dest, t_next, 0.0, ι)
                            end
                            if tree !== nothing && grp.is_infection_group && spec !== nothing && spec.policy !== :absorbing
                                nid = length(tree.t_node_ids) + 1
                                push!(tree.t_node_ids, nid)
                                push!(tree.t_infector, donor_nid)
                                push!(tree.t_inf_time, t_next)
                                push!(tree.t_rec_time, Inf)
                                push!(tree.t_comp, species_names[dest])
                                push!(tree.t_donor_comp, donor_sp > 0 ? species_names[donor_sp] : nothing)
                                push!(tree.t_eids, eid)
                                tree.node_of_eid[eid] = nid
                                push!(pending_tree_inserts, (dest, nid, ι))
                            end
                            if spec !== nothing && spec.policy !== :absorbing
                                τ_d, u_next, rx_next = _sample_discrete_hop_int(noise, spec, eid, 1, dt, hazard_mode, dwell_rounding)
                                if isfinite(τ_d)
                                    ev_seq += 1
                                    push!(pending_auto_events, _AutoEvent(t_next + τ_d, ev_seq, eid, dest, u_next, rx_next, 1, ι, t_next))
                                end
                            end
                        else
                            dest_c = driven_to_class_vec[dest]
                            if dest_c != 0
                                push!(pending_reentries, dest_c)
                            end
                        end
                    end
                end
            else
                # :per_agent pool (heterogeneous susceptibility and/or multi-exit driven class)
                empty!(crossed_map)
                active = pool.active_agents::Dict{Int, Float64}
                for g_loc in eachindex(gids)
                    g_id = gids[g_loc]
                    Δg = ΔΛ[g_id]
                    Δg > 0.0 || continue
                    Λ_lim = isfinite(Δg) ? Λ[g_id] : Inf
                    h_g = pool.group_heaps[g_loc]
                    while !isempty(h_g)
                        q_top, ag = first(h_g)
                        if !haskey(active, ag)
                            pop!(h_g)
                            continue
                        end
                        (isfinite(q_top) && q_top <= Λ_lim) || break
                        pop!(h_g)
                        score = if within_step === :substep
                            isfinite(Δg) ? clamp((q_top - Λ_old[g_id]) / Δg, 0.0, 1.0) : 0.0
                        else
                            Float64(g_loc)
                        end
                        prev = get(crossed_map, ag, nothing)
                        if prev === nothing || score < prev[1] || (score == prev[1] && g_loc < prev[2])
                            crossed_map[ag] = (score, g_loc, g_id)
                        end
                    end
                end

                if !isempty(crossed_map)
                    empty!(crossed_list)
                    for (ag, (score, g_loc, g_id)) in crossed_map
                        delete!(active, ag)
                        push!(crossed_list, (score, ag, g_loc, g_id))
                    end
                    sort!(crossed_list)  # deterministic ordering across all competing winners

                    for (_, ag, _, g_id) in crossed_list
                        grp = groups[g_id]
                        eid = pack_entity_id(c_idx, ag)
                        n_out = length(grp.outcome_nets)
                        out_idx = 1
                        if n_out > 1
                            rpos = grp_rx_pos[g_id]
                            for oi in 1:n_out
                                w = 0.0
                                for local_ri in grp.outcome_rx_groups[oi]
                                    w += max(0.0, h_buf[rpos[local_ri]])
                                end
                                outcome_w[oi] = w
                            end
                            out_idx = draw_categorical(noise, @view(outcome_w[1:n_out]), eid, 1, 1)
                        end
                        fired_rx = grp.rx_idxs[grp.outcome_rx_groups[out_idx][1]]
                        net = grp.outcome_nets[out_idx]
                        dest = grp.outcome_dests[out_idx]

                        donor_nid = 0
                        donor_sp = 0
                        if tree !== nothing && grp.is_infection_group && dest !== nothing && is_auto[dest]
                            rx_cands = grp.outcome_rx_groups[out_idx]
                            rpos = grp_rx_pos[g_id]
                            chosen_r = if length(rx_cands) == 1
                                grp.rx_idxs[rx_cands[1]]
                            else
                                tot_w = 0.0
                                for local_ri in rx_cands
                                    tot_w += max(0.0, h_buf[rpos[local_ri]])
                                end
                                u_r = draw_uniform(noise, LANE_DONOR, n_events + 1, 0, 1) * tot_w
                                acc_w = 0.0
                                picked = grp.rx_idxs[rx_cands[end]]
                                for local_ri in rx_cands
                                    acc_w += max(0.0, h_buf[rpos[local_ri]])
                                    if u_r <= acc_w
                                        picked = grp.rx_idxs[local_ri]
                                        break
                                    end
                                end
                                picked
                            end
                            donor_sp = get(tree.rx_donor_sp, chosen_r, 0)
                            if donor_sp > 0 && haskey(tree.fenwick_pools, donor_sp)
                                u_d = draw_uniform(noise, LANE_DONOR, n_events + 1, 1, 1)
                                donor_nid = _fenwick_sample(tree.fenwick_pools[donor_sp], u_d)
                            end
                        end

                        @inbounds for (si, dn) in net
                            u[si] += dn
                        end
                        n_events += 1
                        step_events += 1
                        if save_events
                            push!(ev_times::Vector{Float64}, t_next)
                            push!(ev_rxs::Vector{Int}, fired_rx)
                        end

                        if dest !== nothing
                            if is_auto[dest]
                                spec = auto_exits_vec[dest]
                                has_k_dest = kernels !== nothing && haskey(kernels, dest)
                                ι = (!has_het_inf || inf_dists[dest] === nothing) ? 1.0 :
                                    draw_from_dist(noise, LANE_HET_INF, inf_dists[dest], eid, dest, 1)
                                if has_het_inf && inf_dists[dest] !== nothing && !has_k_dest
                                    u_eff[dest] += ι
                                end
                                if has_k_dest
                                    active_inf_map[eid] = _ActiveInfective(eid, dest, t_next, 0.0, ι)
                                end
                                if tree !== nothing && grp.is_infection_group && spec !== nothing && spec.policy !== :absorbing
                                    nid = length(tree.t_node_ids) + 1
                                    push!(tree.t_node_ids, nid)
                                    push!(tree.t_infector, donor_nid)
                                    push!(tree.t_inf_time, t_next)
                                    push!(tree.t_rec_time, Inf)
                                    push!(tree.t_comp, species_names[dest])
                                    push!(tree.t_donor_comp, donor_sp > 0 ? species_names[donor_sp] : nothing)
                                    push!(tree.t_eids, eid)
                                    tree.node_of_eid[eid] = nid
                                    push!(pending_tree_inserts, (dest, nid, ι))
                                end
                                if spec !== nothing && spec.policy !== :absorbing
                                    τ_d, u_next, rx_next = _sample_discrete_hop_int(noise, spec, eid, 1, dt, hazard_mode, dwell_rounding)
                                    if isfinite(τ_d)
                                        ev_seq += 1
                                        push!(pending_auto_events, _AutoEvent(t_next + τ_d, ev_seq, eid, dest, u_next, rx_next, 1, ι, t_next))
                                    end
                                end
                            else
                                dest_c = driven_to_class_vec[dest]
                                if dest_c != 0
                                    push!(pending_reentries, dest_c)
                                end
                            end
                        end
                    end
                end
            end
        end

        # 3. Autonomous exits scheduled to complete on or before t_next
        while !isempty(event_heap) && first(event_heap).time <= t_next + 1e-12
            ev = pop!(event_heap)
            fired_rx = ev.rx_idx
            rx = reactions[fired_rx]
            @inbounds for (si, dn) in rx.net
                u[si] += dn
            end
            n_events += 1
            step_events += 1
            if save_events
                push!(ev_times::Vector{Float64}, t_next)
                push!(ev_rxs::Vector{Int}, fired_rx)
            end
            if has_het_inf && inf_dists[ev.src_u] !== nothing && !(kernels !== nothing && haskey(kernels, ev.src_u))
                u_eff[ev.src_u] = u[ev.src_u] == 0 ? 0.0 : max(0.0, u_eff[ev.src_u] - ev.infectivity)
            end
            if kernels !== nothing
                delete!(active_inf_map, ev.entity_id)
            end

            ev_nid = 0
            if tree !== nothing
                ev_nid = get(tree.node_of_eid, ev.entity_id, 0)
                if ev_nid > 0 && haskey(tree.fenwick_pools, ev.src_u)
                    _fenwick_remove!(tree.fenwick_pools[ev.src_u], ev_nid)
                end
            end

            dest = ev.dest_v
            if dest != 0
                if is_auto[dest]
                    spec = auto_exits_vec[dest]
                    has_k_dest = kernels !== nothing && haskey(kernels, dest)
                    ι = (!has_het_inf || inf_dists[dest] === nothing) ? 1.0 :
                        draw_from_dist(noise, LANE_HET_INF, inf_dists[dest], ev.entity_id, dest, 1)
                    if has_het_inf && inf_dists[dest] !== nothing && !has_k_dest
                        u_eff[dest] += ι
                    end
                    if has_k_dest
                        active_inf_map[ev.entity_id] = _ActiveInfective(ev.entity_id, dest, t_next, 0.0, ι)
                    end
                    if tree !== nothing && ev_nid > 0
                        if spec !== nothing && spec.policy !== :absorbing
                            push!(pending_tree_inserts, (dest, ev_nid, ι))
                        else
                            tree.t_rec_time[ev_nid] = t_next
                            delete!(tree.node_of_eid, ev.entity_id)
                        end
                    end
                    if spec !== nothing && spec.policy !== :absorbing
                        next_hop = ev.hop_step + 1
                        τ_d, u_next, rx_next = _sample_discrete_hop_int(noise, spec, ev.entity_id, next_hop, dt, hazard_mode, dwell_rounding)
                        if isfinite(τ_d)
                            ev_seq += 1
                            push!(pending_auto_events, _AutoEvent(t_next + τ_d, ev_seq, ev.entity_id, dest, u_next, rx_next, next_hop, ι, t_next))
                        end
                    end
                else
                    dest_c = driven_to_class_vec[dest]
                    if dest_c != 0
                        if tree !== nothing && ev_nid > 0
                            tree.t_rec_time[ev_nid] = t_next
                            delete!(tree.node_of_eid, ev.entity_id)
                        end
                        push!(pending_reentries, dest_c)
                    end
                end
            else
                if tree !== nothing && ev_nid > 0
                    tree.t_rec_time[ev_nid] = t_next
                    delete!(tree.node_of_eid, ev.entity_id)
                end
            end
        end

        # 4. Entry arrivals (∅ --> X, e.g., births / immigration) via Poisson(r_e * step_dt)
        if has_entries
            for k in eachindex(entry_rxs)
                rk = entry_rates[k]
                rk > 0.0 || continue
                r_idx = entry_rxs[k]
                λ_e = rk * step_dt
                m_arr = round(Int, draw_from_dist(noise, LANE_CHANNEL, Poisson(λ_e), r_idx, 0, step_idx))
                m_arr > 0 || continue
                rx = reactions[r_idx]
                dest = sc.reaction_dests[r_idx]
                for _ in 1:m_arr
                    @inbounds for (si, dn) in rx.net
                        u[si] += dn
                    end
                    n_events += 1
                    step_events += 1
                    if save_events
                        push!(ev_times::Vector{Float64}, t_next)
                        push!(ev_rxs::Vector{Int}, r_idx)
                    end
                    if dest !== nothing
                        dest_c = driven_to_class_vec[dest]
                        if dest_c != 0
                            push!(pending_reentries, dest_c)
                        elseif is_auto[dest]
                            entry_agent_seq += 1
                            eid = pack_entity_id(20000, entry_agent_seq)
                            spec = auto_exits_vec[dest]
                            has_k_dest = kernels !== nothing && haskey(kernels, dest)
                            ι = (!has_het_inf || inf_dists[dest] === nothing) ? 1.0 :
                                draw_from_dist(noise, LANE_HET_INF, inf_dists[dest], eid, dest, 1)
                            if has_het_inf && inf_dists[dest] !== nothing && !has_k_dest
                                u_eff[dest] += ι
                            end
                            if has_k_dest
                                active_inf_map[eid] = _ActiveInfective(eid, dest, t_next, 0.0, ι)
                            end
                            if spec !== nothing && spec.policy !== :absorbing
                                τ_d, u_next, rx_next = _sample_discrete_hop_int(noise, spec, eid, 1, dt, hazard_mode, dwell_rounding)
                                if isfinite(τ_d)
                                    ev_seq += 1
                                    push!(pending_auto_events, _AutoEvent(t_next + τ_d, ev_seq, eid, dest, u_next, rx_next, 1, ι, t_next))
                                end
                            end
                        end
                    end
                end
            end
        end

        # 5. Commit synchronous end-of-step additions (autonomous events, tree inserts, driven re-entries)
        for ev_new in pending_auto_events
            push!(event_heap, ev_new)
        end
        if tree !== nothing
            for (dest_sp, nid, ι) in pending_tree_inserts
                _fenwick_insert!(tree.fenwick_pools[dest_sp], nid, ι)
            end
        end
        for dest_c in pending_reentries
            _insert_reentrant!(pools[dest_c], Λ, groups_by_class[dest_c], noise)
        end

        t = t_next

        # Apply any ScheduledIntervention occurring on (t_prev, t]
        while iv_cursor <= length(ivs) && ivs[iv_cursor].time <= t + 1e-12
            iv = ivs[iv_cursor]
            iv_cursor += 1
            if cur_pvals === nothing
                cur_pvals = copy(report.param_values)
                driven_h_exprs = Any[sc.per_capita_hazards[r] for r in driven_rx_list]
                entry_p_exprs = Any[adapted.reactions[r].propensity_expr for r in entry_rxs]
            end
            for (psym, pval) in iv.updates
                p_idx = findfirst(==(psym), adapted.parameter_names)
                p_idx === nothing && throw(ArgumentError("ScheduledIntervention parameter `:$psym` not found in system."))
                cur_pvals[adapted.parameters[p_idx]] = pval
            end
            driven_h_eval = _compile_hazard_functions(adapted, driven_h_exprs, cur_pvals)
            entry_eval = _compile_hazard_functions(adapted, entry_p_exprs, cur_pvals)
            if hazard_mode === :probability
                prob_info = _build_discrete_prob_info(adapted, sc, driven_rx_list, cur_pvals)
            end
            k_new = _compile_infectivity_kernels(adapted, cur_pvals)
            kernels = isempty(k_new) ? nothing : k_new
            if kernels !== nothing && active_inf_map === nothing
                active_inf_map = Dict{UInt64, _ActiveInfective}()
            end
        end

        # Record step state
        if save_grid === nothing
            push!(ts, t)
            push!(us, copy(u))
        else
            while save_cursor <= length(save_grid) && save_grid[save_cursor] <= t + 1e-12
                push!(ts, save_grid[save_cursor])
                push!(us, copy(u))
                save_cursor += 1
            end
        end

        # Periodic hazard rebasing for indefinite Float64 precision on endemic runs
        if step_events > 0 && div(n_events, rebase_every) > rebase_count
            _rebase_pools!(pools, groups, groups_by_class, Λ, total_Λ)
            rebase_count = div(n_events, rebase_every)
        end

        if n_events >= maxevents
            retcode = SciMLBase.ReturnCode.MaxIters
            break
        end
    end

    # Flush any remaining saveat points
    if save_grid !== nothing
        while save_cursor <= length(save_grid)
            push!(ts, save_grid[save_cursor])
            push!(us, copy(u))
            save_cursor += 1
        end
    end

    for (g_id, grp) in enumerate(groups)
        q_next = _peek_group_threshold(pools[grp.class_idx], grp.group_local)
        if isfinite(q_next)
            min_margin = min(min_margin, abs(q_next - Λ[g_id]))
        end
    end

    final_Λ = Dict{Symbol, Float64}()
    for (g_id, grp) in enumerate(groups)
        key = grp.group_local == 1 ? species_names[grp.src_sp] :
              Symbol(species_names[grp.src_sp], :_g, grp.group_local)
        final_Λ[key] = total_Λ[g_id] + Λ[g_id]
    end
    sev_dict = Dict{Symbol, Float64}(species_names[u_idx] => raw_sev[u_idx] for u_idx in sc.autonomous)
    ledger = save_events ? EventLedger(ev_times, ev_rxs) : nothing
    tree_out = tree !== nothing ?
        TransmissionTree(tree.t_node_ids, tree.t_infector, tree.t_inf_time, tree.t_rec_time,
                         tree.t_comp, tree.t_donor_comp, tree.t_eids, tree.tree_notes) :
        nothing

    return (t = ts, u = us, retcode = retcode, events = ledger, n_events = n_events,
            rebase_count = rebase_count, min_margin = min_margin,
            severity = sev_dict, final_pressure = final_Λ,
            transmission_tree = tree_out)
end

# ---------------------------------------------------------------------------
# Discrete-Time Structured Populations: NetworkContact / SpatialKernel / MultiLayer
# ---------------------------------------------------------------------------

function _simulate_discrete_network_graph(report::CompilationReport,
                                          u0::Vector{Int},
                                          tspan::Tuple{Float64, Float64},
                                          net::NetworkContact,
                                          alg::SellkeDiscrete;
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

    dt = alg.dt
    hazard_mode = alg.hazard_mode
    dwell_rounding = alg.dwell_rounding

    nparams = _get_cached_network_params(report)
    s_sp = nparams.s_sp
    κ_vec = nparams.κ_vec
    rx_for_comp = nparams.rx_for_comp
    is_auto = nparams.is_auto
    auto_exits_vec = _get_cached_auto_exits_vec(report)
    sus_dists, inf_dists = _get_cached_het_dists(report)
    node_comp = _select_initial_infected_nodes(N, u0, s_sp, sc.autonomous, alg.initial_infected)

    # Per-node Sellke thresholds & incoming step hazards
    Q = Vector{Float64}(undef, N)
    A = zeros(Float64, N)
    λ_in = zeros(Float64, N)
    node_ι = ones(Float64, N)
    reentry_count = zeros(Int, N)
    d_sus = sus_dists[s_sp]
    for i in 1:N
        α = d_sus === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_SUS, d_sus, 1, 0, i)
        e = draw_exp(noise, LANE_Q_IND, 1, 0, i)
        Q[i] = α > 0.0 ? e / α : Inf
    end

    @inline function edge_step_hazard(κ_c::Float64, w::Float64, ι::Float64)::Float64
        val = κ_c * w * ι
        if hazard_mode === :probability
            (0.0 <= val <= 1.0) ||
                throw(DomainError(val, "SellkeDiscrete(hazard_mode=:probability): edge transmission probability must lie in [0, 1]; got $val."))
            return val == 1.0 ? Inf : (val > 0.0 ? -log1p(-val) : 0.0)
        else
            return val
        end
    end

    # Track currently exposed susceptibles (λ_in[i] > 0) for O(|exposed|) steps
    in_exposed = falses(N)
    exposed_nodes = Int[]

    # TransmissionTree state
    t_node_ids = Int[]
    t_infector = Int[]
    t_inf_time = Float64[]
    t_rec_time = Float64[]
    t_comp = Symbol[]
    t_donor_comp = Union{Symbol, Nothing}[]
    t_eids = UInt64[]
    active_tree_nid = zeros(Int, N)

    # Initialize founders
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
                    h_ji = edge_step_hazard(κ_c, w, ι)
                    if h_ji > 0.0
                        λ_in[i] += h_ji
                        if !in_exposed[i]
                            in_exposed[i] = true
                            push!(exposed_nodes, i)
                        end
                    end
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
            τ_disc, d_int, rx_idx = if initial_condition === :fresh
                _sample_discrete_hop_int(noise, spec, eid, 1, dt, hazard_mode, dwell_rounding)
            else
                τ_raw, dest_r, rx_r = sample_initial_autonomous_hop(noise, spec, initial_condition, sps[c], occ, eid)
                (_quantize_dwell_to_grid(τ_raw, dt, dwell_rounding), _dest_to_int(dest_r), rx_r)
            end
            if isfinite(τ_disc)
                ev_seq += 1
                push!(event_heap, _NetAutoEvent(t0 + τ_disc, ev_seq, j, c, d_int, rx_idx, 1, ι))
            end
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

    newly_infected = Int[]
    pending_inf_updates = Tuple{Int, Int, Float64}[]     # (node, new_comp, ι_new)
    pending_auto_events = _NetAutoEvent[]
    pending_tree_nids = Tuple{Int, Int}[]                # (node, nid)

    t = t0
    step_idx = 0
    n_events = 0
    retcode = SciMLBase.ReturnCode.Success

    while t < t_end - 1e-12
        if !isfinite(t_end) && isempty(event_heap) && isempty(exposed_nodes)
            break
        end
        step_idx += 1
        step_dt = isfinite(t_end) ? min(dt, t_end - t) : dt
        t_next = isfinite(t_end) ? min(t_end, t0 + Float64(step_idx) * dt) : (t0 + Float64(step_idx) * dt)
        t_next <= t && break

        if save_grid !== nothing
            while save_cursor <= length(save_grid) && save_grid[save_cursor] < t_next
                push!(ts, save_grid[save_cursor])
                push!(us, copy(u))
                save_cursor += 1
            end
        end

        empty!(newly_infected)
        empty!(pending_inf_updates)
        empty!(pending_auto_events)
        empty!(pending_tree_nids)

        # 1. Advance pressure on all exposed susceptibles; collect those crossing Q[i]
        scale_dt = hazard_mode === :probability ? 1.0 : step_dt
        w_idx = 1
        while w_idx <= length(exposed_nodes)
            i = exposed_nodes[w_idx]
            if node_comp[i] != s_sp || λ_in[i] <= 0.0
                in_exposed[i] = false
                exposed_nodes[w_idx] = exposed_nodes[end]
                pop!(exposed_nodes)
                continue
            end
            A[i] += λ_in[i] * scale_dt
            if isfinite(Q[i]) && A[i] >= Q[i]
                push!(newly_infected, i)
                in_exposed[i] = false
                exposed_nodes[w_idx] = exposed_nodes[end]
                pop!(exposed_nodes)
            else
                w_idx += 1
            end
        end
        sort!(newly_infected)  # deterministic node-index order for donor draws

        # 2. Attribute donors & apply new infections using start-of-step node_comp / active_tree_nid
        for i_star in newly_infected
            tot_w = 0.0
            @inbounds for (j, w) in net.in_neighbors[i_star]
                c_j = node_comp[j]
                κ_j = c_j > 0 ? κ_vec[c_j] : 0.0
                if κ_j > 0.0
                    tot_w += edge_step_hazard(κ_j, w, node_ι[j])
                end
            end
            donor_j = 0
            donor_c = 0
            if isfinite(tot_w) && tot_w > 0.0
                u_pick = draw_uniform(noise, LANE_DONOR, n_events + 1, 0, 1) * tot_w
                acc = 0.0
                @inbounds for (j, w) in net.in_neighbors[i_star]
                    c_j = node_comp[j]
                    κ_j = c_j > 0 ? κ_vec[c_j] : 0.0
                    κ_j > 0.0 || continue
                    acc += edge_step_hazard(κ_j, w, node_ι[j])
                    if u_pick <= acc
                        donor_j = j
                        donor_c = c_j
                        break
                    end
                end
            end
            if donor_j == 0
                @inbounds for (j, w) in net.in_neighbors[i_star]
                    c_j = node_comp[j]
                    if c_j > 0 && κ_vec[c_j] > 0.0
                        donor_j = j
                        donor_c = c_j
                        break
                    end
                end
            end

            cands = rx_for_comp[donor_c]
            chosen_rx, _, dest = if length(cands) == 1
                cands[1]
            else
                ws = Float64[c[2] for c in cands]
                idx_c = draw_categorical(noise, ws, pack_entity_id(1, i_star), 1, 1)
                cands[idx_c]
            end

            @inbounds for (si, dn) in adapted.reactions[chosen_rx].net
                u[si] += dn
            end
            n_events += 1
            if save_events
                push!(ev_times::Vector{Float64}, t_next)
                push!(ev_rxs::Vector{Int}, chosen_rx)
            end

            if dest !== nothing && is_auto[dest]
                eid = pack_entity_id(1 + reentry_count[i_star], i_star)
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                push!(pending_inf_updates, (i_star, dest, ι_new))
                spec = auto_exits_vec[dest]
                if save_transmission_tree && spec !== nothing && spec.policy !== :absorbing
                    nid = length(t_node_ids) + 1
                    push!(t_node_ids, nid)
                    push!(t_infector, donor_j > 0 ? active_tree_nid[donor_j] : 0)
                    push!(t_inf_time, t_next)
                    push!(t_rec_time, Inf)
                    push!(t_comp, sps[dest])
                    push!(t_donor_comp, donor_c > 0 ? sps[donor_c] : nothing)
                    push!(t_eids, eid)
                    push!(pending_tree_nids, (i_star, nid))
                end
                if spec !== nothing && spec.policy !== :absorbing
                    τ_d, u_next, rx_next = _sample_discrete_hop_int(noise, spec, eid, 1, dt, hazard_mode, dwell_rounding)
                    if isfinite(τ_d)
                        ev_seq += 1
                        push!(pending_auto_events, _NetAutoEvent(t_next + τ_d, ev_seq, i_star, dest, u_next, rx_next, 1, ι_new))
                    end
                end
            else
                push!(pending_inf_updates, (i_star, 0, 0.0))
            end
        end

        # 3. Process autonomous exits due on or before t_next
        while !isempty(event_heap) && first(event_heap).time <= t_next + 1e-12
            ev = pop!(event_heap)
            j = ev.node
            fired_rx = ev.rx_idx
            @inbounds for (si, dn) in adapted.reactions[fired_rx].net
                u[si] += dn
            end
            n_events += 1
            if save_events
                push!(ev_times::Vector{Float64}, t_next)
                push!(ev_rxs::Vector{Int}, fired_rx)
            end

            κ_old = κ_vec[ev.src_u]
            dest = ev.dest_v
            if dest == 0
                node_comp[j] = 0
                if save_transmission_tree && active_tree_nid[j] > 0
                    t_rec_time[active_tree_nid[j]] = t_next
                    active_tree_nid[j] = 0
                end
            elseif dest == s_sp
                if save_transmission_tree && active_tree_nid[j] > 0
                    t_rec_time[active_tree_nid[j]] = t_next
                    active_tree_nid[j] = 0
                end
                node_comp[j] = s_sp
                reentry_count[j] += 1
                α = d_sus === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_SUS, d_sus, 1, reentry_count[j], j)
                e = draw_exp(noise, LANE_REENTRY, 1, reentry_count[j], j)
                Q[j] = α > 0.0 ? e / α : Inf
                A[j] = 0.0
            else
                node_comp[j] = dest
                eid = pack_entity_id(reentry_count[j] == 0 ? 1 : 1 + reentry_count[j], j)
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                node_ι[j] = ι_new
                spec = auto_exits_vec[dest]
                if save_transmission_tree && active_tree_nid[j] > 0 && (spec === nothing || spec.policy === :absorbing)
                    t_rec_time[active_tree_nid[j]] = t_next
                    active_tree_nid[j] = 0
                end
                if spec !== nothing && spec.policy !== :absorbing
                    next_hop = ev.hop_step + 1
                    τ_d, u_next, rx_next = _sample_discrete_hop_int(noise, spec, eid, next_hop, dt, hazard_mode, dwell_rounding)
                    if isfinite(τ_d)
                        ev_seq += 1
                        push!(pending_auto_events, _NetAutoEvent(t_next + τ_d, ev_seq, j, dest, u_next, rx_next, next_hop, ι_new))
                    end
                end
            end

            # Remove outgoing hazard from j if it left an infectious compartment (recompute neighbors cleanly
            # below if any edge had Inf probability, otherwise subtract exact delta)
            if κ_old > 0.0
                for (nb, w) in net.out_neighbors[j]
                    node_comp[nb] == s_sp || continue
                    h_old = edge_step_hazard(κ_old, w, ev.infectivity)
                    if isfinite(λ_in[nb]) && isfinite(h_old)
                        λ_new = λ_in[nb] - h_old
                        λ_in[nb] = λ_new <= 1e-15 ? 0.0 : λ_new
                    else
                        # Exact recompute for Inf-hazard neighbor
                        acc = 0.0
                        for (src_nb, w_nb) in net.in_neighbors[nb]
                            cs = node_comp[src_nb]
                            ks = cs > 0 ? κ_vec[cs] : 0.0
                            ks > 0.0 && (acc += edge_step_hazard(ks, w_nb, node_ι[src_nb]))
                        end
                        λ_in[nb] = acc
                    end
                end
            end
            # Add outgoing hazard if j moved into another infectious compartment
            if dest != 0 && dest != s_sp && κ_vec[dest] > 0.0
                κ_new = κ_vec[dest]
                ι_j = node_ι[j]
                for (nb, w) in net.out_neighbors[j]
                    node_comp[nb] == s_sp || continue
                    h_new = edge_step_hazard(κ_new, w, ι_j)
                    if h_new > 0.0
                        λ_in[nb] += h_new
                        if !in_exposed[nb]
                            in_exposed[nb] = true
                            push!(exposed_nodes, nb)
                        end
                    end
                end
            end
            # Recompute incoming hazard on j if j re-entered S
            if dest == s_sp
                acc = 0.0
                for (src_nb, w_nb) in net.in_neighbors[j]
                    cs = node_comp[src_nb]
                    ks = cs > 0 ? κ_vec[cs] : 0.0
                    ks > 0.0 && (acc += edge_step_hazard(ks, w_nb, node_ι[src_nb]))
                end
                λ_in[j] = acc
                if acc > 0.0 && !in_exposed[j]
                    in_exposed[j] = true
                    push!(exposed_nodes, j)
                end
            end
        end

        # 4. Commit newly infected node states, outgoing hazards, tree nids, and autonomous events
        for (i_star, dest, ι_new) in pending_inf_updates
            node_comp[i_star] = dest
            node_ι[i_star] = ι_new
            λ_in[i_star] = 0.0
            if dest > 0 && κ_vec[dest] > 0.0
                κ_new = κ_vec[dest]
                for (nb, w) in net.out_neighbors[i_star]
                    node_comp[nb] == s_sp || continue
                    h_new = edge_step_hazard(κ_new, w, ι_new)
                    if h_new > 0.0
                        λ_in[nb] += h_new
                        if !in_exposed[nb]
                            in_exposed[nb] = true
                            push!(exposed_nodes, nb)
                        end
                    end
                end
            end
        end
        for (i_star, nid) in pending_tree_nids
            active_tree_nid[i_star] = nid
        end
        for ev_new in pending_auto_events
            push!(event_heap, ev_new)
        end

        t = t_next
        if save_grid === nothing
            push!(ts, t)
            push!(us, copy(u))
        else
            while save_cursor <= length(save_grid) && save_grid[save_cursor] <= t + 1e-12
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

    if save_grid !== nothing
        while save_cursor <= length(save_grid)
            push!(ts, save_grid[save_cursor])
            push!(us, copy(u))
            save_cursor += 1
        end
    end

    ledger = save_events ? EventLedger(ev_times, ev_rxs) : nothing
    tree_out = save_transmission_tree ?
        TransmissionTree(t_node_ids, t_infector, t_inf_time, t_rec_time,
                         t_comp, t_donor_comp, t_eids, String[]) :
        nothing

    return (t = ts, u = us, retcode = retcode, events = ledger, n_events = n_events,
            rebase_count = 0, min_margin = Inf,
            severity = Dict{Symbol, Float64}(), final_pressure = Dict{Symbol, Float64}(),
            transmission_tree = tree_out)
end

# ---------------------------------------------------------------------------
# Discrete-Time Two-Level Households Engine (exact O(active_hhs + infections))
# ---------------------------------------------------------------------------

function _simulate_discrete_households(report::CompilationReport,
                                       u0::Vector{Int},
                                       tspan::Tuple{Float64, Float64},
                                       hh::Households,
                                       alg::SellkeDiscrete;
                                       noise::SellkeNoise,
                                       saveat = nothing,
                                       save_events::Bool = false,
                                       maxevents::Int = 10_000_000,
                                       initial_condition = :fresh)
    validate_initial_condition(initial_condition)
    sc = report.structural
    adapted = sc.adapted
    sps = adapted.species_names
    N = hh.N
    H = length(hh.sizes)
    t0, t_end = tspan
    (isfinite(t0) && t_end >= t0) ||
        throw(ArgumentError("Invalid tspan ($t0, $t_end)."))

    dt = alg.dt
    hazard_mode = alg.hazard_mode
    dwell_rounding = alg.dwell_rounding

    nparams = _get_cached_network_params(report)
    s_sp = nparams.s_sp
    κ_by_comp = nparams.κ_by_comp
    rx_for_comp = nparams.rx_for_comp
    is_auto = nparams.is_auto
    auto_exits_vec = _get_cached_auto_exits_vec(report)
    sus_dists, inf_dists = _get_cached_het_dists(report)
    node_comp = _select_initial_infected_nodes(N, u0, s_sp, sc.autonomous, alg.initial_infected)

    max_κ = isempty(κ_by_comp) ? 1.0 : maximum(values(κ_by_comp))
    rel_κ = Dict{Int, Float64}(c => (max_κ > 0.0 ? v / max_κ : 0.0) for (c, v) in κ_by_comp)

    Q = Vector{Float64}(undef, N)
    d_sus = sus_dists[s_sp]
    for i in 1:N
        α = d_sus === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_SUS, d_sus, 1, 0, i)
        e = draw_exp(noise, LANE_Q_IND, 1, 0, i)
        Q[i] = α > 0.0 ? e / α : Inf
    end

    hh_denom = Float64[hh.freq_dep_local ? Float64(hh.sizes[h]) : 1.0 for h in 1:H]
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
            τ_disc, d_int, rx_idx = if initial_condition === :fresh
                _sample_discrete_hop_int(noise, spec, eid, 1, dt, hazard_mode, dwell_rounding)
            else
                τ_raw, dest_r, rx_r = sample_initial_autonomous_hop(noise, spec, initial_condition, sps[c], occ, eid)
                (_quantize_dwell_to_grid(τ_raw, dt, dwell_rounding), _dest_to_int(dest_r), rx_r)
            end
            if isfinite(τ_disc)
                ev_seq += 1
                push!(event_heap, _NetAutoEvent(t0 + τ_disc, ev_seq, j, c, d_int, rx_idx, 1, ι))
            end
        end
    end

    active_hhs = Set{Int}([h for h in 1:H if I_eff_hh[h] > 0.0])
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

    c_ref = first(keys(rx_for_comp))
    inf_rx, _, inf_dest = rx_for_comp[c_ref][1]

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
    pending_inf = Tuple{Int, Int}[]            # (h, i_star)
    pending_auto_events = _NetAutoEvent[]

    t = t0
    step_idx = 0
    n_events = 0
    retcode = SciMLBase.ReturnCode.Success

    while t < t_end - 1e-12
        if !isfinite(t_end) && isempty(event_heap) && I_eff_tot <= 0.0
            break
        end
        step_idx += 1
        step_dt = isfinite(t_end) ? min(dt, t_end - t) : dt
        t_next = isfinite(t_end) ? min(t_end, t0 + Float64(step_idx) * dt) : (t0 + Float64(step_idx) * dt)
        t_next <= t && break

        if save_grid !== nothing
            while save_cursor <= length(save_grid) && save_grid[save_cursor] < t_next
                push!(ts, save_grid[save_cursor])
                push!(us, copy(u))
                save_cursor += 1
            end
        end

        # 1. Advance global and active-household pressures for step [t, t_next]
        if I_eff_tot > 0.0
            if hazard_mode === :probability
                p_g = hh.β_global / Float64(N)
                (0.0 <= p_g <= 1.0) || throw(DomainError(p_g, "Global per-contact probability must lie in [0, 1]; got $p_g."))
                A_glob += (p_g == 1.0 ? Inf : -log1p(-p_g)) * I_eff_tot
            else
                A_glob += (hh.β_global / Float64(N)) * I_eff_tot * step_dt
            end
        end
        for h in active_hhs
            if hazard_mode === :probability
                p_l = hh.β_local / hh_denom[h]
                (0.0 <= p_l <= 1.0) || throw(DomainError(p_l, "Local per-contact probability must lie in [0, 1]; got $p_l."))
                A_hh[h] += (p_l == 1.0 ? Inf : -log1p(-p_l)) * I_eff_hh[h]
            else
                A_hh[h] += (hh.β_local / hh_denom[h]) * I_eff_hh[h] * step_dt
            end
        end

        empty!(pending_inf)
        empty!(pending_auto_events)

        # 2. Collect all susceptibles in inactive households crossing A_glob
        while !isempty(global_heap)
            val_top, h_inact = DataStructures.top_with_handle(global_heap)
            (isfinite(val_top) && val_top <= A_glob) || break
            s_list = hh_susc_lists[h_inact]
            while hh_cursor[h_inact] <= length(s_list)
                q_s = Q[s_list[hh_cursor[h_inact]]]
                (isfinite(q_s) && q_s <= A_glob + A_hh[h_inact]) || break
                push!(pending_inf, (h_inact, s_list[hh_cursor[h_inact]]))
                hh_cursor[h_inact] += 1
            end
            sync_inactive_key!(h_inact)
        end

        # 3. Collect all susceptibles in active households crossing A_glob + A_hh[h]
        for h in active_hhs
            s_list = hh_susc_lists[h]
            lim = A_glob + A_hh[h]
            while hh_cursor[h] <= length(s_list)
                q_s = Q[s_list[hh_cursor[h]]]
                (isfinite(q_s) && q_s <= lim) || break
                push!(pending_inf, (h, s_list[hh_cursor[h]]))
                hh_cursor[h] += 1
            end
        end

        # 4. Process autonomous exits scheduled on or before t_next
        while !isempty(event_heap) && first(event_heap).time <= t_next + 1e-12
            ev = pop!(event_heap)
            j = ev.node
            h = hh.household_of[j]
            fired_rx = ev.rx_idx
            @inbounds for (si, dn) in adapted.reactions[fired_rx].net
                u[si] += dn
            end
            n_events += 1
            if save_events
                push!(ev_times::Vector{Float64}, t_next)
                push!(ev_rxs::Vector{Int}, fired_rx)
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
                    τ_d, u_next, rx_next = _sample_discrete_hop_int(noise, spec, eid, next_hop, dt, hazard_mode, dwell_rounding)
                    if isfinite(τ_d)
                        ev_seq += 1
                        push!(pending_auto_events, _NetAutoEvent(t_next + τ_d, ev_seq, j, dest, u_next, rx_next, next_hop, ι_new))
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
        end

        # 5. Apply new infections at t_next
        for (h, i_star) in pending_inf
            @inbounds for (si, dn) in adapted.reactions[inf_rx].net
                u[si] += dn
            end
            n_events += 1
            if save_events
                push!(ev_times::Vector{Float64}, t_next)
                push!(ev_rxs::Vector{Int}, inf_rx)
            end
            if inf_dest !== nothing && is_auto[inf_dest]
                node_comp[i_star] = inf_dest
                eid = pack_entity_id(1, i_star)
                d_inf = inf_dists[inf_dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, inf_dest, 1)
                node_ι[i_star] = ι_new
                rk = get(rel_κ, inf_dest, 0.0)
                if rk > 0.0
                    I_eff_hh[h] += rk * ι_new
                    I_eff_tot += rk * ι_new
                    push!(active_hhs, h)
                    sync_inactive_key!(h)
                end
                spec = auto_exits_vec[inf_dest]
                if spec !== nothing && spec.policy !== :absorbing
                    τ_d, u_next, rx_next = _sample_discrete_hop_int(noise, spec, eid, 1, dt, hazard_mode, dwell_rounding)
                    if isfinite(τ_d)
                        ev_seq += 1
                        push!(pending_auto_events, _NetAutoEvent(t_next + τ_d, ev_seq, i_star, inf_dest, u_next, rx_next, 1, ι_new))
                    end
                end
            end
        end

        if isempty(active_hhs)
            I_eff_tot = 0.0
        end
        for ev_new in pending_auto_events
            push!(event_heap, ev_new)
        end

        t = t_next
        if save_grid === nothing
            push!(ts, t)
            push!(us, copy(u))
        else
            while save_cursor <= length(save_grid) && save_grid[save_cursor] <= t + 1e-12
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

    if save_grid !== nothing
        while save_cursor <= length(save_grid)
            push!(ts, save_grid[save_cursor])
            push!(us, copy(u))
            save_cursor += 1
        end
    end

    ledger = save_events ? EventLedger(ev_times, ev_rxs) : nothing
    return (t = ts, u = us, retcode = retcode, events = ledger, n_events = n_events,
            rebase_count = 0, min_margin = Inf,
            severity = Dict{Symbol, Float64}(), final_pressure = Dict{Symbol, Float64}(),
            transmission_tree = nothing)
end

# ---------------------------------------------------------------------------
# Unified Discrete Dispatch
# ---------------------------------------------------------------------------

function _simulate_discrete(report::CompilationReport,
                            u0::Vector{Int},
                            tspan::Tuple{Float64, Float64},
                            alg::SellkeDiscrete;
                            noise::SellkeNoise,
                            saveat = nothing,
                            save_events::Bool = false,
                            save_transmission_tree::Bool = false,
                            maxevents::Int = 10_000_000,
                            initial_condition = :fresh,
                            exit_grouping::Symbol = :role)
    c = alg.contact
    if c isa WellMixed
        return _simulate_discrete_wellmixed(report, u0, tspan, alg;
                                            noise = noise, saveat = saveat,
                                            save_events = save_events,
                                            save_transmission_tree = save_transmission_tree,
                                            maxevents = maxevents,
                                            initial_condition = initial_condition,
                                            exit_grouping = exit_grouping)
    elseif c isa NetworkContact
        return _simulate_discrete_network_graph(report, u0, tspan, c, alg;
                                                noise = noise, saveat = saveat,
                                                save_events = save_events,
                                                save_transmission_tree = save_transmission_tree,
                                                maxevents = maxevents,
                                                initial_condition = initial_condition)
    elseif c isa SpatialKernel
        return _simulate_discrete_network_graph(report, u0, tspan, c.network, alg;
                                                noise = noise, saveat = saveat,
                                                save_events = save_events,
                                                save_transmission_tree = save_transmission_tree,
                                                maxevents = maxevents,
                                                initial_condition = initial_condition)
    elseif c isa MultiLayer
        net = _multilayer_to_network(c)
        return _simulate_discrete_network_graph(report, u0, tspan, net, alg;
                                                noise = noise, saveat = saveat,
                                                save_events = save_events,
                                                save_transmission_tree = save_transmission_tree,
                                                maxevents = maxevents,
                                                initial_condition = initial_condition)
    elseif c isa Households
        save_transmission_tree &&
            throw(ArgumentError("`save_transmission_tree = true` is not supported on two-level `Households` in `SellkeDiscrete`; use `NetworkContact` or `MultiLayer`."))
        return _simulate_discrete_households(report, u0, tspan, c, alg;
                                             noise = noise, saveat = saveat,
                                             save_events = save_events,
                                             maxevents = maxevents,
                                             initial_condition = initial_condition)
    else
        throw(ArgumentError("Unsupported contact structure `$(typeof(c))` for `SellkeDiscrete`."))
    end
end
