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

@inline function _build_discrete_step_range(t0::Float64, dt::Float64, t_end::Float64)
    if isfinite(t_end)
        span = t_end - t0
        if isfinite(span) && span >= 0.0 && (span / dt) < 9.0e15
            return t0:dt:t_end
        end
    end
    return nothing
end

@inline function _discrete_step_time(step_range, t0::Float64, dt::Float64, step_idx::Int, t_end::Float64)::Float64
    if step_range !== nothing && step_idx + 1 <= length(step_range)
        return min(t_end, Float64(step_range[step_idx + 1]))
    end
    t_cand = Float64(range(t0; step = dt, length = step_idx + 1)[end])
    return isfinite(t_end) ? (isfinite(t_cand) ? min(t_end, t_cand) : t_end) : t_cand
end

"""
    SellkeDiscrete(; dt = 1.0,
                     hazard_mode = :exp_survival,
                     within_step = :substep,
                     dwell_rounding = :ceil,
                     contact = WellMixed(),
                     initial_infected = Int[],
                     interventions = ScheduledIntervention[],
                     contact_interventions = ContactIntervention[],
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
  time-varying hazards, `ScheduledIntervention` (parameter updates on all contacts; `StatePulse`
  on `WellMixed`), `ContactIntervention` (channel-specific edge/layer/global/local control on
  structured contacts), open populations (births/deaths/SIRS), individual susceptibility/infectivity
  heterogeneity, `save_transmission_tree = true` (supported for `WellMixed`, `NetworkContact`,
  `SpatialKernel`, `MultiLayer`, and `Households`), and structured contact populations
  (`NetworkContact`, `Households`, `MultiLayer`, `SpatialKernel`).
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
    contact_interventions::Vector{ContactIntervention}
end

SellkeDiscrete(dt::Float64, hazard_mode::Symbol, within_step::Symbol, dwell_rounding::Symbol,
               contact::C, initial_infected::Vector{Int},
               interventions::Vector{ScheduledIntervention},
               rebase_interval::Int) where {C <: AbstractContactStructure} =
    SellkeDiscrete{C}(dt, hazard_mode, within_step, dwell_rounding, contact,
                      initial_infected, interventions, rebase_interval, ContactIntervention[])

function SellkeDiscrete(; dt::Real = 1.0,
                        hazard_mode::Symbol = :exp_survival,
                        within_step::Symbol = :substep,
                        dwell_rounding::Symbol = :ceil,
                        contact::AbstractContactStructure = WellMixed(),
                        initial_infected::AbstractVector{<:Integer} = Int[],
                        interventions::AbstractVector{ScheduledIntervention} = ScheduledIntervention[],
                        contact_interventions::AbstractVector{ContactIntervention} = ContactIntervention[],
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
    civs = sort(collect(contact_interventions); by = civ -> civ.time)
    return SellkeDiscrete(dtf, hm, within_step, dwell_rounding, contact,
                          Int.(initial_infected), ivs, rebase_interval, civs)
end

SellkeDiscrete(dt::Real; kwargs...) = SellkeDiscrete(; dt = dt, kwargs...)

structured_discrete_capabilities(alg::SellkeDiscrete) = structured_discrete_capabilities(alg.contact)

# ---------------------------------------------------------------------------
# Cached per-reaction linear probability metadata (for hazard_mode = :probability)
# ---------------------------------------------------------------------------

struct _DiscreteProbRxInfo
    is_linear_pairwise::Bool
    donor_sps::Vector{Int}          # non-source donor species indices for linear sum Σ p_j(t) * u_eff[donor_sps[j]]
    coeffs::Vector{Float64}         # constant per-contact probabilities (when !time_dep)
    log_escapes::Vector{Float64}    # -log1p(-coeffs[j]) (or Inf if coeffs[j] == 1.0)
    time_dep::Bool
    coeff_fns::Vector{Any}          # scalar t -> p_j(t) functions (when time_dep)
end

function _build_discrete_prob_info(adapted::AdaptedSystem, sc::StructuralClassification,
                                   driven_rx_list::Vector{Int},
                                   param_values::Dict{Any, Float64})::Vector{_DiscreteProbRxInfo}
    sps = adapted.species
    subs_map = Dict{Any, Any}(p => v for (p, v) in param_values)
    zero_sp_map = Dict{Any, Any}(sp => 0 for sp in sps)
    infos = Vector{_DiscreteProbRxInfo}(undef, length(driven_rx_list))
    for (k, r_idx) in enumerate(driven_rx_list)
        src_sp = sc.reaction_sources[r_idx]
        h_expr = sc.per_capita_hazards[r_idx]
        if src_sp === nothing
            rx_r = adapted.reactions[r_idx]
            consumed = Int[si for (si, dn) in rx_r.net if dn < 0]
            if isempty(consumed)
                # Zero-source entry/production reaction (sampled via Poisson in chain-binomial, not probability)
                infos[k] = _DiscreteProbRxInfo(false, Int[], Float64[], Float64[], false, Any[])
                continue
            elseif length(consumed) == 1
                src_sp = consumed[1]
                ok_lin, h_lin = _linear_factor_in(rx_r.propensity_expr, sps[src_sp])
                if ok_lin
                    h_expr = h_lin
                else
                    infos[k] = _DiscreteProbRxInfo(false, Int[], Float64[], Float64[], false, Any[])
                    continue
                end
            else
                infos[k] = _DiscreteProbRxInfo(false, Int[], Float64[], Float64[], false, Any[])
                continue
            end
        end
        h_sub = Symbolics.substitute(h_expr, subs_map)
        vars = Symbolics.get_variables(h_sub)
        deps = [si for (si, sp) in enumerate(sps) if si != src_sp && any(v -> isequal(v, sp), vars)]
        depends_on_src = src_sp !== nothing && any(v -> isequal(v, sps[src_sp]), vars)
        matched = false
        if !isempty(deps) && !depends_on_src
            h_zero = Symbolics.substitute(h_sub, zero_sp_map)
            if _is_symbolically_zero(h_zero)
                is_td = adapted.reactions[r_idx].time_dependent
                all_lin = true
                donor_sps = Int[]
                coeffs = Float64[]
                log_escs = Float64[]
                coeff_fns = Any[]
                for c_sp in deps
                    dc = Symbolics.derivative(h_sub, sps[c_sp])
                    dvars = Symbolics.get_variables(dc)
                    if any(sp -> any(v -> isequal(v, sp), dvars), sps)
                        all_lin = false
                        break
                    end
                    if !is_td
                        cv = _extract_const_float(dc)
                        if cv === nothing || !isfinite(cv)
                            all_lin = false
                            break
                        end
                        (0.0 <= cv <= 1.0) ||
                            throw(DomainError(cv, "SellkeDiscrete(hazard_mode=:probability): per-contact probability for reaction `$(adapted.reactions[r_idx].id)` must lie in [0, 1]; got $cv."))
                        push!(donor_sps, c_sp)
                        push!(coeffs, cv)
                        push!(log_escs, reed_frost_rate(cv))
                    else
                        fn_t = Symbolics.build_function(dc, adapted.iv; expression = Val(false))
                        push!(donor_sps, c_sp)
                        push!(coeff_fns, fn_t)
                    end
                end
                if all_lin
                    recon = sum(Symbolics.derivative(h_sub, sps[c_sp]) * sps[c_sp] for c_sp in donor_sps)
                    if _is_symbolically_zero(Symbolics.expand(h_sub - recon))
                        infos[k] = _DiscreteProbRxInfo(true, donor_sps, coeffs, log_escs, is_td, coeff_fns)
                        matched = true
                    end
                end
            end
        end
        if !matched
            infos[k] = _DiscreteProbRxInfo(false, Int[], Float64[], Float64[], false, Any[])
        end
    end
    return infos
end

function _get_cached_discrete_prob_info(report::CompilationReport, plan::_DrivenPlan,
                                        exit_grouping::Symbol)::Vector{_DiscreteProbRxInfo}
    c = report.cache
    key = Symbol(:__discrete_prob__, :_, exit_grouping)
    v = Base.@lock c.lock get(c.driven_plans, key, nothing)
    v !== nothing && return v::Vector{_DiscreteProbRxInfo}
    return Base.@lock _SYMBOLICS_LOCK begin
        v2 = Base.@lock c.lock get(c.driven_plans, key, nothing)
        v2 !== nothing && return v2::Vector{_DiscreteProbRxInfo}
        info = _build_discrete_prob_info(report.structural.adapted, report.structural,
                                         plan.driven_rx_list, report.param_values)
        Base.@lock c.lock begin
            c.driven_plans[key] = info
        end
        info
    end
end

# ---------------------------------------------------------------------------
# Discrete dwell quantization & sampling (exact geometric / quantized non-exp)
# ---------------------------------------------------------------------------

@inline function _quantize_dwell_to_grid(τ::Float64, dt::Float64, rounding::Symbol)::Float64
    !isfinite(τ) && return Inf
    τ <= 0.0 && return 0.0
    q_raw = τ / dt
    if !isfinite(q_raw) || q_raw >= ldexp(1.0, 53)
        return τ
    end
    steps = if rounding === :ceil
        tol_q = max(1e-12, 16.0 * eps(max(1.0, q_raw)))
        max(1.0, ceil(q_raw - tol_q))
    else
        max(1.0, round(q_raw))
    end
    return steps * dt
end

@inline function _sample_discrete_hop_with_raw(noise::AbstractSellkeNoise, spec::CompiledAutonomousExit,
                                               entity_id::UInt64, hop_step::Int,
                                               dt::Float64, hazard_mode::Symbol,
                                               dwell_rounding::Symbol,
                                               t_enter::Float64 = 0.0)::Tuple{Float64, Float64, Int, Int}
    pol = spec.policy
    if pol === :absorbing
        return (Inf, Inf, 0, 0)
    elseif pol === :markov
        if hazard_mode === :probability
            # Each spec.rates[j] is a per-step exit probability p_j ∈ [0, 1]
            K = length(spec.rates)
            if K == 1
                p = @inbounds spec.rates[1]
                (0.0 <= p <= 1.0) || throw(DomainError(p, "SellkeDiscrete(hazard_mode=:probability): exit probability must lie in [0, 1]; got $p."))
                p == 0.0 && return (Inf, Inf, 0, 0)
                if p == 1.0
                    @inbounds return (dt, dt, _dest_to_int(spec.dest_idxs[1]), spec.rx_idxs[1])
                end
                e = draw_exp(noise, LANE_DWELL, entity_id, 0, hop_step)
                λ = -log1p(-p)
                q_raw = e / λ
                τ_raw = isfinite(q_raw) ? (q_raw * dt) : (isfinite(e) ? exp(log(e) - log(λ) + log(dt)) : Inf)
                τ_d = (isfinite(q_raw) && q_raw < ldexp(1.0, 53)) ? (max(1.0, ceil(q_raw - 1e-12)) * dt) : τ_raw
                isfinite(τ_d) || (τ_d = τ_raw)
                @inbounds return (τ_d, τ_raw, _dest_to_int(spec.dest_idxs[1]), spec.rx_idxs[1])
            else
                # Multiple competing Markov exits with per-step probabilities p_j ∈ [0, 1]
                # Exact log-survival decomposition: total escape = ∏ (1 - p_j)
                n_ones = 0
                λ_tot = 0.0
                @inbounds for j in 1:K
                    pj = spec.rates[j]
                    (0.0 <= pj <= 1.0) || throw(DomainError(pj, "SellkeDiscrete(hazard_mode=:probability): exit probability must lie in [0, 1]; got $pj."))
                    if pj == 1.0
                        n_ones += 1
                    elseif pj > 0.0
                        λ_tot += -log1p(-pj)
                    end
                end
                if n_ones > 0
                    chosen_one = 0
                    if n_ones == 1
                        @inbounds for j in 1:K
                            if spec.rates[j] == 1.0
                                chosen_one = j
                                break
                            end
                        end
                    else
                        pick_idx = floor(Int, draw_uniform(noise, LANE_BRANCH, entity_id, 0, hop_step) * n_ones) + 1
                        pick_idx = min(pick_idx, n_ones)
                        seen_one = 0
                        @inbounds for j in 1:K
                            if spec.rates[j] == 1.0
                                seen_one += 1
                                if seen_one == pick_idx
                                    chosen_one = j
                                    break
                                end
                            end
                        end
                    end
                    @inbounds return (dt, dt, _dest_to_int(spec.dest_idxs[chosen_one]), spec.rx_idxs[chosen_one])
                end
                λ_tot <= 0.0 && return (Inf, Inf, 0, 0)
                e = draw_exp(noise, LANE_DWELL, entity_id, 0, hop_step)
                q_raw = e / λ_tot
                τ_raw = isfinite(q_raw) ? (q_raw * dt) : (isfinite(e) ? exp(log(e) - log(λ_tot) + log(dt)) : Inf)
                τ_d = (isfinite(q_raw) && q_raw < ldexp(1.0, 53)) ? (max(1.0, ceil(q_raw - 1e-12)) * dt) : τ_raw
                isfinite(τ_d) || (τ_d = τ_raw)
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
                @inbounds return (τ_d, τ_raw, _dest_to_int(spec.dest_idxs[chosen]), spec.rx_idxs[chosen])
            end
        else
            # Exact discrete-time geometric sojourn with p_step = 1 - exp(-total_rate * dt)
            # Coupled monotonically to continuous-time dwell e / total_rate!
            e = draw_exp(noise, LANE_DWELL, entity_id, 0, hop_step)
            τ_cont = _div_total_rate(e, spec)
            τ_d = τ_cont <= 0.0 ? dt : _quantize_dwell_to_grid(τ_cont, dt, :ceil)
            k = length(spec.rx_idxs) == 1 ? 1 :
                draw_categorical(noise, spec.rates, entity_id, 0, hop_step)
            @inbounds return (τ_d, τ_cont, _dest_to_int(spec.dest_idxs[k]), spec.rx_idxs[k])
        end
    else
        τ_raw, d_int, rx = _sample_autonomous_hop_at(noise, spec, entity_id, hop_step, t_enter)
        return (_quantize_dwell_to_grid(τ_raw, dt, dwell_rounding), τ_raw, d_int, rx)
    end
end

@inline function _sample_discrete_hop_int(noise::AbstractSellkeNoise, spec::CompiledAutonomousExit,
                                          entity_id::UInt64, hop_step::Int,
                                          dt::Float64, hazard_mode::Symbol,
                                          dwell_rounding::Symbol,
                                          t_enter::Float64 = 0.0)::Tuple{Float64, Int, Int}
    τ_d, _, d_int, rx = _sample_discrete_hop_with_raw(noise, spec, entity_id, hop_step, dt, hazard_mode, dwell_rounding, t_enter)
    return (τ_d, d_int, rx)
end

@inline function _sample_discrete_initial_hop_with_age_raw(noise::AbstractSellkeNoise, spec::CompiledAutonomousExit,
                                                           ic, comp_name::Symbol, occ_idx::Int,
                                                           entity_id::UInt64, dt::Float64,
                                                           hazard_mode::Symbol, dwell_rounding::Symbol,
                                                           t0::Float64)
    if ic === :fresh
        τ_d, τ_raw, d_int, rx_idx = _sample_discrete_hop_with_raw(noise, spec, entity_id, 1, dt, hazard_mode, dwell_rounding, t0)
        return (τ_d, τ_raw, d_int, rx_idx, 0.0)
    end
    if hazard_mode === :probability && spec.policy === :markov
        τ_d, τ_raw, d_int, rx_idx = _sample_discrete_hop_with_raw(noise, spec, entity_id, 1, dt, :probability, dwell_rounding, t0)
        sampled_age = if ic isa InitialHistory
            ages_vec = get(ic.ages, comp_name, nothing)
            if ages_vec === nothing
                0.0
            else
                occ_idx <= length(ages_vec) ||
                    throw(ArgumentError("InitialHistory for `$comp_name` provided $(length(ages_vec)) ages, but compartment has at least $occ_idx initial occupants."))
                ages_vec[occ_idx]
            end
        elseif ic === :equilibrium || ic isa GrowthAge
            r = ic === :equilibrium ? 0.0 : ic.r
            has_one = any(>=(1.0), spec.rates)
            if has_one
                0.0
            else
                λ_step = 0.0
                for pj in spec.rates
                    pj > 0.0 && (λ_step += -log1p(-pj))
                end
                λ_age = r + λ_step / dt
                λ_age > 0.0 ? (draw_exp(noise, LANE_INIT, entity_id, 0, 1) / λ_age) : 0.0
            end
        elseif ic isa AgeDensity
            if ic.source isa UnivariateDistribution
                d_age = isfinite(ic.max_age) ? Distributions.truncated(ic.source, 0.0, ic.max_age) : ic.source
                draw_from_dist(noise, LANE_INIT, d_age, entity_id, 0, 1)
            else
                u_panels = isfinite(ic.max_age) ? 32 : 0
                _sample_age_from_density(noise, x -> Float64(ic.source(x)), ic.max_age, dt, entity_id, 0;
                                         cache_key = nothing,
                                         uniform_panels = u_panels)
            end
        else
            throw(ArgumentError("Unsupported initial condition `$ic`."))
        end
        return (τ_d, τ_raw, d_int, rx_idx, sampled_age)
    end
    τ_raw, u_next_r, rx_r, sampled_age = _sample_initial_autonomous_hop_with_age(
        noise, spec, ic, comp_name, occ_idx, entity_id, t0
    )
    eff_rounding = spec.policy === :markov ? :ceil : dwell_rounding
    return (_quantize_dwell_to_grid(τ_raw, dt, eff_rounding), τ_raw, _dest_to_int(u_next_r), rx_r, sampled_age)
end

@inline function _sample_discrete_initial_hop_with_age(noise::AbstractSellkeNoise, spec::CompiledAutonomousExit,
                                                       ic, comp_name::Symbol, occ_idx::Int,
                                                       entity_id::UInt64, dt::Float64,
                                                       hazard_mode::Symbol, dwell_rounding::Symbol,
                                                       t0::Float64)
    τ_d, _, d_int, rx_idx, sampled_age = _sample_discrete_initial_hop_with_age_raw(
        noise, spec, ic, comp_name, occ_idx, entity_id, dt, hazard_mode, dwell_rounding, t0
    )
    return (τ_d, d_int, rx_idx, sampled_age)
end

# ---------------------------------------------------------------------------
# Well-Mixed / Multi-Type / Renewal / Open-Population Discrete Engine
# ---------------------------------------------------------------------------

function _eval_discrete_step_hazards!(
    ΔΛ::Vector{Float64},
    h_buf::Vector{Float64},
    h_alt_buf::Vector{Float64},
    entry_rates::Vector{Float64},
    u_counts::Vector{Float64},
    u_eff::Vector{Float64},
    u::Vector{Int},
    t::Float64,
    step_dt::Float64,
    hazard_mode::Symbol,
    prob_info::Union{Nothing, Vector{_DiscreteProbRxInfo}},
    driven_h_eval::_CompiledHazards{FH},
    driven_het_base_eval::_CompiledHazards{FB},
    entry_eval::_CompiledHazards{FE},
    plan::_DrivenPlan,
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
    has_het_inf::Bool,
    kernels::K,
    active_inf_map::AM,
    l1::L1,
    het_rx_mode::Vector{Int} = plan.het_rx_mode,
    u_eff_exp::Union{Nothing, Vector{Int}} = nothing,
    ΔΛ_val::Union{Nothing, Vector{Float64}} = nothing,
    ΔΛ_exp::Union{Nothing, Vector{Int}} = nothing,
    h_exp::Union{Nothing, Vector{Int}} = nothing
) where {FH, FB, FE, K, AM, L1 <: Union{Nothing, Level1Data}}
    _update_kernel_u_eff!(u_counts, u_eff, u, inf_dists, has_het_inf, kernels, active_inf_map, t)
    if u_eff_exp !== nothing
        @inbounds for i in eachindex(u)
            if u[i] == 0 || inf_dists[i] === nothing
                u_eff_exp[i] = 0
            end
        end
    end
    if ΔΛ_val !== nothing && ΔΛ_exp !== nothing
        fill!(ΔΛ_val, 0.0)
        fill!(ΔΛ_exp, 0)
    end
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
                    sp_c = l1_inf[c_col]
                    bc = l1_B[a, c_col]
                    ue = u_eff[sp_c]
                    ue_e = u_eff_exp === nothing ? 0 : u_eff_exp[sp_c]
                    if bc > 0.0 && ue > 0.0 && step_dt > 0.0
                        acc += _fs_safe_prod3_exp(bc, step_dt, ue, ue_e)
                        if ΔΛ_val !== nothing && ΔΛ_exp !== nothing
                            if isinf(bc) || isinf(step_dt) || isinf(ue)
                                _fs_add_scaled!(ΔΛ_val, ΔΛ_exp, a, Inf, 0)
                            else
                                mb, eb = frexp(bc)
                                mdt, edt = frexp(step_dt)
                                mu, eu = frexp(ue)
                                mp, ep = frexp((mb * mdt) * mu)
                                _fs_add_scaled!(ΔΛ_val, ΔΛ_exp, a, mp, eb + edt + eu + ue_e + ep)
                            end
                        end
                    end
                end
                ΔΛ[a] = acc > 0.0 ? acc : 0.0
            end
        end
    elseif hazard_mode === :exp_survival
        if has_driven_rxs
            if !has_het_inf && K === Nothing
                driven_h_eval.eval!(h_buf, u_counts, t)
                h_exp !== nothing && fill!(h_exp, 0)
            else
                _eval_driven_hazards_het!(h_buf, h_alt_buf, driven_h_eval,
                                          driven_het_base_eval, het_rx_mode,
                                          u_counts, u_eff, t, u_eff_exp, h_exp)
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
                    idx_r = rpos[k]
                    hr = h_buf[idx_r]
                    he = h_exp === nothing ? 0 : h_exp[idx_r]
                    if isnan(hr) || hr < -1e-12 || (isinf(hr) && he == 0)
                        error("Invalid per-capita hazard $hr for reaction #$(grp.rx_idxs[k]) at t=$t, u=$u.")
                    end
                    if hr > 0.0
                        if he == 0
                            acc += hr * step_dt
                            if ΔΛ_val !== nothing && ΔΛ_exp !== nothing
                                _fs_add_prod4!(ΔΛ_val, ΔΛ_exp, g_id, hr, step_dt, 1.0, 1.0)
                            end
                        else
                            acc += _fs_safe_prod3_exp(hr, step_dt, 1.0, he)
                            if ΔΛ_val !== nothing && ΔΛ_exp !== nothing && step_dt > 0.0
                                if isinf(hr) || isinf(step_dt)
                                    _fs_add_scaled!(ΔΛ_val, ΔΛ_exp, g_id, Inf, 0)
                                else
                                    mh, eh = frexp(hr)
                                    mdt, edt = frexp(step_dt)
                                    mp, ep = frexp(mh * mdt)
                                    _fs_add_scaled!(ΔΛ_val, ΔΛ_exp, g_id, mp, eh + he + edt + ep)
                                end
                            end
                        end
                    end
                end
                ΔΛ[g_id] = acc
            end
        end
    else
        # hazard_mode === :probability (strictly guarantees p ∈ [0, 1] and u >= 0!)
        h_exp !== nothing && fill!(h_exp, 0)
        pinfo = prob_info::Vector{_DiscreteProbRxInfo}
        need_eval = false
        @inbounds for k in eachindex(pinfo)
            if !pinfo[k].is_linear_pairwise
                need_eval = true
                break
            end
        end
        if need_eval && has_driven_rxs
            if !has_het_inf && K === Nothing
                driven_h_eval.eval!(h_buf, u_counts, t)
            else
                _eval_driven_hazards_het!(h_buf, h_alt_buf, driven_h_eval,
                                          driven_het_base_eval, het_rx_mode,
                                          u_counts, u_eff, t, u_eff_exp, h_exp)
            end
        end
        # Store per-reaction log-escape hazard in h_buf for multi-outcome weighting
        # Only validate/use reactions belonging to currently populated source compartments (u[src_sp] > 0)
        @inbounds for g_id in 1:nG
            grp = groups[g_id]
            if u[grp.src_sp] == 0
                ΔΛ[g_id] = 0.0
            else
                acc = 0.0
                rpos = grp_rx_pos[g_id]
                for rk_i in eachindex(rpos)
                    k = rpos[rk_i]
                    pi = pinfo[k]
                    hk_e = 0
                    hk = if pi.is_linear_pairwise
                        acc_lin = 0.0
                        acc_v, acc_e = 0.0, 0
                        if !pi.time_dep
                            for j in eachindex(pi.donor_sps)
                                sp_j = pi.donor_sps[j]
                                ue = u_eff[sp_j]
                                if ue > 0.0
                                    ue_e = u_eff_exp === nothing ? 0 : u_eff_exp[sp_j]
                                    if pi.coeffs[j] == 1.0
                                        acc_lin = Inf
                                        acc_v = Inf; acc_e = 0
                                        if ΔΛ_val !== nothing && ΔΛ_exp !== nothing
                                            _fs_add_scaled!(ΔΛ_val, ΔΛ_exp, g_id, Inf, 0)
                                        end
                                    else
                                        le_j = pi.log_escapes[j]
                                        acc_lin += _fs_safe_prod3_exp(le_j, 1.0, ue, ue_e)
                                        if le_j > 0.0
                                            if isinf(le_j) || isinf(ue)
                                                acc_v = Inf; acc_e = 0
                                                if ΔΛ_val !== nothing && ΔΛ_exp !== nothing
                                                    _fs_add_scaled!(ΔΛ_val, ΔΛ_exp, g_id, Inf, 0)
                                                end
                                            else
                                                ml, el = frexp(le_j)
                                                mu, eu = frexp(ue)
                                                mp, ep = frexp(ml * mu)
                                                pv, pe = mp, el + eu + ue_e + ep
                                                if !isinf(acc_v)
                                                    acc_v, acc_e = _lr_me_add(acc_v, acc_e, pv, pe)
                                                end
                                                if ΔΛ_val !== nothing && ΔΛ_exp !== nothing
                                                    _fs_add_scaled!(ΔΛ_val, ΔΛ_exp, g_id, pv, pe)
                                                end
                                            end
                                        end
                                    end
                                end
                            end
                        else
                            for j in eachindex(pi.donor_sps)
                                sp_j = pi.donor_sps[j]
                                ue = u_eff[sp_j]
                                ue > 0.0 || continue
                                ue_e = u_eff_exp === nothing ? 0 : u_eff_exp[sp_j]
                                pj = Float64(pi.coeff_fns[j](t))
                                if !isfinite(pj) || pj < -1e-12 || pj > 1.0 + 1e-12
                                    throw(DomainError(pj, "SellkeDiscrete(hazard_mode=:probability): time-varying per-contact probability must lie in [0, 1]; got $pj at t=$t."))
                                end
                                pj_c = clamp(pj, 0.0, 1.0)
                                if pj_c == 1.0
                                    acc_lin = Inf
                                    acc_v = Inf; acc_e = 0
                                    if ΔΛ_val !== nothing && ΔΛ_exp !== nothing
                                        _fs_add_scaled!(ΔΛ_val, ΔΛ_exp, g_id, Inf, 0)
                                    end
                                elseif pj_c > 0.0
                                    le_j = -log1p(-pj_c)
                                    acc_lin += _fs_safe_prod3_exp(le_j, 1.0, ue, ue_e)
                                    if isinf(le_j) || isinf(ue)
                                        acc_v = Inf; acc_e = 0
                                        if ΔΛ_val !== nothing && ΔΛ_exp !== nothing
                                            _fs_add_scaled!(ΔΛ_val, ΔΛ_exp, g_id, Inf, 0)
                                        end
                                    else
                                        ml, el = frexp(le_j)
                                        mu, eu = frexp(ue)
                                        mp, ep = frexp(ml * mu)
                                        pv, pe = mp, el + eu + ue_e + ep
                                        if !isinf(acc_v)
                                            acc_v, acc_e = _lr_me_add(acc_v, acc_e, pv, pe)
                                        end
                                        if ΔΛ_val !== nothing && ΔΛ_exp !== nothing
                                            _fs_add_scaled!(ΔΛ_val, ΔΛ_exp, g_id, pv, pe)
                                        end
                                    end
                                end
                            end
                        end
                        if h_exp !== nothing && !isinf(acc_v) && acc_v > 0.0 && (isinf(acc_lin) || acc_lin == 0.0)
                            hk_e = acc_e
                            acc_v
                        else
                            acc_lin
                        end
                    else
                        pk_raw = h_buf[k]
                        pke = h_exp === nothing ? 0 : h_exp[k]
                        if pke != 0 && pk_raw > 0.0 && isfinite(pk_raw)
                            mpk, epk = frexp(pk_raw)
                            etot = epk + pke
                            if etot < -100
                                # Tiny step probability p = mpk * 2^etot << 1: -log1p(-p) == p to full Float64 precision
                                hk_e = etot
                                if ΔΛ_val !== nothing && ΔΛ_exp !== nothing
                                    _fs_add_scaled!(ΔΛ_val, ΔΛ_exp, g_id, mpk, etot)
                                end
                                mpk
                            else
                                pk = _lr_me_to_f64(mpk, etot)
                                if !isfinite(pk) || pk < -1e-12 || pk > 1.0 + 1e-12
                                    throw(DomainError(pk, "SellkeDiscrete(hazard_mode=:probability): step probability must lie in [0, 1]; got $pk at t=$t, u=$u."))
                                end
                                pk_c = clamp(pk, 0.0, 1.0)
                                hk_val = pk_c == 1.0 ? Inf : (pk_c > 0.0 ? -log1p(-pk_c) : 0.0)
                                if ΔΛ_val !== nothing && ΔΛ_exp !== nothing && hk_val > 0.0
                                    _fs_add_prod4!(ΔΛ_val, ΔΛ_exp, g_id, hk_val, 1.0, 1.0, 1.0)
                                end
                                hk_val
                            end
                        else
                            pk = pke != 0 ? _lr_me_to_f64(pk_raw, pke) : pk_raw
                            if !isfinite(pk) || pk < -1e-12 || pk > 1.0 + 1e-12
                                throw(DomainError(pk, "SellkeDiscrete(hazard_mode=:probability): step probability must lie in [0, 1]; got $pk at t=$t, u=$u."))
                            end
                            pk_c = clamp(pk, 0.0, 1.0)
                            hk_val = pk_c == 1.0 ? Inf : (pk_c > 0.0 ? -log1p(-pk_c) : 0.0)
                            if ΔΛ_val !== nothing && ΔΛ_exp !== nothing && hk_val > 0.0
                                _fs_add_prod4!(ΔΛ_val, ΔΛ_exp, g_id, hk_val, 1.0, 1.0, 1.0)
                            end
                            hk_val
                        end
                    end
                    h_buf[k] = hk
                    h_exp !== nothing && (h_exp[k] = hk_e)
                    acc += hk_e == 0 ? hk : _lr_me_to_f64(hk, hk_e)
                end
                ΔΛ[g_id] = acc
            end
        end
    end

    if has_entries
        entry_eval.eval!(entry_rates, u_counts, t)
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

@inline function _select_outcome_weights!(outcome_w::Vector{Float64}, grp::_DrivenExitGroup,
                                          rpos::Vector{Int}, h_buf::Vector{Float64},
                                          h_exp::Union{Nothing, Vector{Int}} = nothing)
    n_out = length(grp.outcome_nets)
    has_inf = false
    max_he = typemin(Int)
    @inbounds for oi in 1:n_out
        for local_ri in grp.outcome_rx_groups[oi]
            idx_k = rpos[local_ri]
            hv = h_buf[idx_k]
            if isinf(hv) && hv > 0.0
                has_inf = true
                break
            elseif hv > 0.0
                _, eh = frexp(hv)
                et = eh + (h_exp === nothing ? 0 : h_exp[idx_k])
                et > max_he && (max_he = et)
            end
        end
        has_inf && break
    end
    @inbounds for oi in 1:n_out
        w = 0.0
        if has_inf
            for local_ri in grp.outcome_rx_groups[oi]
                hv = h_buf[rpos[local_ri]]
                if isinf(hv) && hv > 0.0
                    w = 1.0
                    break
                end
            end
        elseif max_he > typemin(Int)
            for local_ri in grp.outcome_rx_groups[oi]
                idx_k = rpos[local_ri]
                hv = h_buf[idx_k]
                if hv > 0.0
                    mh, eh = frexp(hv)
                    sh = (eh + (h_exp === nothing ? 0 : h_exp[idx_k])) - max_he
                    sh >= -1074 && (w += ldexp(mh, sh))
                end
            end
        end
        outcome_w[oi] = w
    end
    return n_out
end

@inline function _pick_donor_rx_from_cands(noise::AbstractSellkeNoise, grp::_DrivenExitGroup,
                                           rx_cands::Vector{Int}, rpos::Vector{Int},
                                           h_buf::Vector{Float64}, ev_num::Int,
                                           h_exp::Union{Nothing, Vector{Int}} = nothing)::Int
    length(rx_cands) == 1 && return grp.rx_idxs[rx_cands[1]]
    n_inf = 0
    max_he = typemin(Int)
    @inbounds for local_ri in rx_cands
        idx_k = rpos[local_ri]
        hv = h_buf[idx_k]
        if isinf(hv) && hv > 0.0
            n_inf += 1
        elseif hv > 0.0
            _, eh = frexp(hv)
            et = eh + (h_exp === nothing ? 0 : h_exp[idx_k])
            et > max_he && (max_he = et)
        end
    end
    if n_inf > 0
        pick_k = min(n_inf, floor(Int, draw_uniform(noise, LANE_DONOR, ev_num, 0, 1) * n_inf) + 1)
        seen = 0
        @inbounds for local_ri in rx_cands
            hv = h_buf[rpos[local_ri]]
            if isinf(hv) && hv > 0.0
                seen += 1
                seen == pick_k && return grp.rx_idxs[local_ri]
            end
        end
    end
    max_he > typemin(Int) || return grp.rx_idxs[rx_cands[end]]
    tot_w = 0.0
    @inbounds for local_ri in rx_cands
        idx_k = rpos[local_ri]
        hv = h_buf[idx_k]
        if hv > 0.0
            mh, eh = frexp(hv)
            sh = (eh + (h_exp === nothing ? 0 : h_exp[idx_k])) - max_he
            sh >= -1074 && (tot_w += ldexp(mh, sh))
        end
    end
    u_r = draw_uniform(noise, LANE_DONOR, ev_num, 0, 1) * tot_w
    acc_w = 0.0
    picked = grp.rx_idxs[rx_cands[end]]
    if tot_w > 0.0
        @inbounds for local_ri in rx_cands
            idx_k = rpos[local_ri]
            hv = h_buf[idx_k]
            hv > 0.0 || continue
            mh, eh = frexp(hv)
            sh = (eh + (h_exp === nothing ? 0 : h_exp[idx_k])) - max_he
            w_i = sh >= -1074 ? ldexp(mh, sh) : 0.0
            w_i > 0.0 || continue
            acc_w += w_i
            if u_r <= acc_w
                picked = grp.rx_idxs[local_ri]
                break
            end
        end
    end
    return picked
end

mutable struct _DiscreteLoopState
    t::Float64
    step_idx::Int
    ev_seq::Int
    entry_agent_seq::Int
    save_cursor::Int
    iv_cursor::Int
    n_events::Int
    rebase_count::Int
    retcode::SciMLBase.ReturnCode.T
    cur_epoch::Int
    extinct::Bool
end

_DiscreteLoopState(t::Float64, step_idx::Int, ev_seq::Int, entry_agent_seq::Int,
                   save_cursor::Int, iv_cursor::Int, n_events::Int, rebase_count::Int,
                   retcode::SciMLBase.ReturnCode.T, cur_epoch::Int) =
    _DiscreteLoopState(t, step_idx, ev_seq, entry_agent_seq, save_cursor, iv_cursor,
                       n_events, rebase_count, retcode, cur_epoch, false)

function _apply_discrete_state_pulses!(
    pulses::Vector{StatePulse},
    t_cur::Float64,
    adapted::AdaptedSystem,
    plan::_DrivenPlan,
    auto_exits_vec::Vector{Union{Nothing, CompiledAutonomousExit}},
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
    has_het_inf::Bool,
    kernel_vec,
    active_inf_pool,
    pools::Vector{_DrivenClassPool},
    Λ::Vector{Float64},
    event_heap::BinaryMinHeap{_AutoEvent},
    absorbing_occ::Vector{Vector{Tuple{UInt64, Float64, Float64, Float64, Int, Int}}},
    track_absorbing::BitVector,
    tree::Union{Nothing, _TreeTracker},
    u::Vector{Int},
    u_counts::Vector{Float64},
    u_eff::Vector{Float64},
    dt::Float64,
    hazard_mode::Symbol,
    dwell_rounding::Symbol,
    noise::AbstractSellkeNoise,
    st::_DiscreteLoopState,
    driven_inf_weights::Vector{Dict{UInt64, Float64}},
    u_eff_exp::Union{Nothing, Vector{Int}} = nothing,
    total_Λ::Union{Nothing, Vector{Float64}} = nothing,
    Λ_val::Union{Nothing, Vector{Float64}} = nothing,
    Λ_exp::Union{Nothing, Vector{Int}} = nothing
)::BinaryMinHeap{_AutoEvent}
    isempty(pulses) && return event_heap
    is_auto = plan.is_auto
    driven_to_class_vec = plan.driven_to_class_vec
    groups_by_class = plan.groups_by_class
    species_names = adapted.species_names

    for p in pulses
        if p.kind === :transfer
            src = findfirst(==(p.source), species_names)
            dst = findfirst(==(p.dest), species_names)
            src === nothing && throw(ArgumentError("StatePulse references unknown source species `:$(p.source)`."))
            dst === nothing && throw(ArgumentError("StatePulse references unknown destination species `:$(p.dest)`."))
            avail = u[src]
            n_move = if p.strict
                avail >= p.amount ? p.amount :
                    throw(DomainError(p.amount, "Strict transfer_pop(:$(p.source) => :$(p.dest), $(p.amount)) at t=$t_cur exceeds available count $avail."))
            else
                min(p.amount, avail)
            end
            (n_move <= 0 || src == dst) && continue

            u[src] -= n_move
            u_counts[src] = Float64(u[src])
            removed_occ = Tuple{UInt64, Float64, Float64, Float64, Int}[]
            removed_nids = Int[]
            if is_auto[src]
                st.entry_agent_seq += 1
                removed_occ, event_heap = _remove_auto_occupants_random!(
                    event_heap, absorbing_occ[src], src, n_move, noise, st.entry_agent_seq
                )
                has_k_src = _has_kernel(kernel_vec, src)
                dst_in_inf = tree !== nothing && is_auto[dst] && tree.in_inf_subsystem[dst]
                w_rem_tot = 0.0
                for (rem_eid, rem_ι, _, _, _) in removed_occ
                    w_rem_tot += rem_ι
                    if has_k_src && active_inf_pool !== nothing
                        _remove_active_infective!(active_inf_pool, rem_eid)
                    end
                    ev_nid = 0
                    if tree !== nothing
                        ev_nid = get(tree.node_of_eid, rem_eid, 0)
                        if ev_nid > 0
                            if haskey(tree.fenwick_pools, src)
                                _fenwick_remove!(tree.fenwick_pools[src], ev_nid)
                            end
                            if !dst_in_inf
                                tree.t_rec_time[ev_nid] = t_cur
                                delete!(tree.node_of_eid, rem_eid)
                                ev_nid = 0
                            end
                        end
                    end
                    push!(removed_nids, ev_nid)
                end
                if has_het_inf && inf_dists[src] !== nothing && !has_k_src
                    _sub_u_eff_exact!(u_eff, src, u[src], w_rem_tot, event_heap, absorbing_occ, driven_inf_weights, nothing, nothing, u_eff_exp)
                elseif (!has_het_inf || inf_dists[src] === nothing) && !has_k_src
                    u_eff[src] = Float64(u[src])
                end
            else
                src_c = driven_to_class_vec[src]
                has_k_src = _has_kernel(kernel_vec, src)
                has_d_inf_src = has_het_inf && inf_dists[src] !== nothing
                if src_c != 0
                    for _ in 1:n_move
                        st.entry_agent_seq += 1
                        rem_eid = _pop_random_active!(pools[src_c], noise, st.entry_agent_seq, 1)
                        if has_d_inf_src && !has_k_src
                            w_old = pop!(driven_inf_weights[src], rem_eid, 1.0)
                            _sub_u_eff_exact!(u_eff, src, u[src], w_old, event_heap, absorbing_occ, driven_inf_weights, nothing, nothing, u_eff_exp)
                        end
                        if has_k_src && active_inf_pool !== nothing
                            _remove_active_infective!(active_inf_pool, rem_eid)
                            pop!(driven_inf_weights[src], rem_eid, 1.0)
                        end
                    end
                end
                if !has_d_inf_src && !has_k_src
                    u_eff[src] = Float64(u[src])
                end
            end

            u[dst] = Base.Checked.checked_add(u[dst], n_move)
            u_counts[dst] = Float64(u[dst])
            if is_auto[dst]
                spec = auto_exits_vec[dst]
                has_k_dst = _has_kernel(kernel_vec, dst)
                same_inf_dist = is_auto[src] && has_het_inf &&
                                inf_dists[src] !== nothing && inf_dists[dst] == inf_dists[src]
                for m_idx in 1:n_move
                    reused_occ = is_auto[src] && m_idx <= length(removed_occ)
                    eid = if reused_occ
                        removed_occ[m_idx][1]
                    else
                        st.entry_agent_seq += 1
                        pack_entity_id(30000, st.entry_agent_seq)
                    end
                    next_hop = reused_occ ? (removed_occ[m_idx][5] + 1) : 1
                    d_inf = has_het_inf ? inf_dists[dst] : nothing
                    ι = if d_inf === nothing
                        1.0
                    elseif same_inf_dist && reused_occ
                        removed_occ[m_idx][2]
                    else
                        draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dst, next_hop)
                    end
                    if d_inf !== nothing && !has_k_dst
                        if u_eff_exp !== nothing
                            _add_u_eff_scaled!(u_eff, u_eff_exp, dst, ι)
                        else
                            u_eff[dst] += ι
                        end
                    elseif !has_k_dst
                        u_eff[dst] += 1.0
                    end
                    if has_k_dst && active_inf_pool !== nothing
                        _add_active_infective!(active_inf_pool, eid, dst, t_cur, 0.0, ι)
                    end
                    if tree !== nothing && tree.in_inf_subsystem[dst]
                        prev_nid = m_idx <= length(removed_nids) ? removed_nids[m_idx] : 0
                        if prev_nid > 0
                            _fenwick_insert!(tree.fenwick_pools[dst], prev_nid, ι)
                        else
                            nid = length(tree.t_node_ids) + 1
                            push!(tree.t_node_ids, nid)
                            push!(tree.t_infector, 0)
                            push!(tree.t_inf_time, t_cur)
                            push!(tree.t_rec_time, Inf)
                            push!(tree.t_comp, species_names[dst])
                            push!(tree.t_donor_comp, nothing)
                            push!(tree.t_eids, eid)
                            tree.node_of_eid[eid] = nid
                            _fenwick_insert!(tree.fenwick_pools[dst], nid, ι)
                        end
                    end
                    if !_is_auto_spec_inactive(spec)
                        τ_d, τ_raw, u_next, rx_next = _sample_discrete_hop_with_raw(noise, spec, eid, next_hop, dt, hazard_mode, dwell_rounding, t_cur)
                        if isfinite(τ_d)
                            st.ev_seq += 1
                            push!(event_heap, _AutoEvent(t_cur + τ_d, st.ev_seq, eid, dst, u_next, rx_next, next_hop, ι, t_cur, 0.0, t_cur + τ_raw, st.cur_epoch))
                        elseif track_absorbing[dst]
                            push!(absorbing_occ[dst], (eid, ι, t_cur, 0.0, next_hop, st.cur_epoch))
                        end
                    elseif track_absorbing[dst]
                        push!(absorbing_occ[dst], (eid, ι, t_cur, 0.0, next_hop, st.cur_epoch))
                    end
                end
            else
                dst_c = driven_to_class_vec[dst]
                has_k_dst = _has_kernel(kernel_vec, dst)
                d_inf_dst = has_het_inf ? inf_dists[dst] : nothing
                if dst_c != 0
                    for _ in 1:n_move
                        eid_d = _insert_reentrant!(pools[dst_c], Λ, groups_by_class[dst_c], noise;
                                                   total_Λ = total_Λ, Λ_val = Λ_val, Λ_exp = Λ_exp)
                        if d_inf_dst !== nothing || has_k_dst
                            ι_d = d_inf_dst === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf_dst, eid_d, dst, 1)
                            driven_inf_weights[dst][eid_d] = ι_d
                            if d_inf_dst !== nothing && !has_k_dst
                                if u_eff_exp !== nothing
                                    _add_u_eff_scaled!(u_eff, u_eff_exp, dst, ι_d)
                                else
                                    u_eff[dst] += ι_d
                                end
                            end
                            if has_k_dst && active_inf_pool !== nothing
                                _add_active_infective!(active_inf_pool, eid_d, dst, t_cur, 0.0, ι_d)
                            end
                        end
                    end
                end
                if d_inf_dst === nothing && !has_k_dst
                    u_eff[dst] = Float64(u[dst])
                end
            end

        elseif p.kind === :add
            dst = findfirst(==(p.dest), species_names)
            dst === nothing && throw(ArgumentError("StatePulse references unknown destination species `:$(p.dest)`."))
            n_add = p.amount
            n_add <= 0 && continue
            u[dst] = Base.Checked.checked_add(u[dst], n_add)
            u_counts[dst] = Float64(u[dst])
            if is_auto[dst]
                spec = auto_exits_vec[dst]
                has_k_dst = _has_kernel(kernel_vec, dst)
                for _ in 1:n_add
                    st.entry_agent_seq += 1
                    eid = pack_entity_id(30000, st.entry_agent_seq)
                    d_inf = has_het_inf ? inf_dists[dst] : nothing
                    ι = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dst, 1)
                    if d_inf !== nothing && !has_k_dst
                        if u_eff_exp !== nothing
                            _add_u_eff_scaled!(u_eff, u_eff_exp, dst, ι)
                        else
                            u_eff[dst] += ι
                        end
                    elseif !has_k_dst
                        u_eff[dst] += 1.0
                    end
                    if has_k_dst && active_inf_pool !== nothing
                        _add_active_infective!(active_inf_pool, eid, dst, t_cur, 0.0, ι)
                    end
                    if tree !== nothing && tree.in_inf_subsystem[dst]
                        nid = length(tree.t_node_ids) + 1
                        push!(tree.t_node_ids, nid)
                        push!(tree.t_infector, 0)
                        push!(tree.t_inf_time, t_cur)
                        push!(tree.t_rec_time, Inf)
                        push!(tree.t_comp, species_names[dst])
                        push!(tree.t_donor_comp, nothing)
                        push!(tree.t_eids, eid)
                        tree.node_of_eid[eid] = nid
                        _fenwick_insert!(tree.fenwick_pools[dst], nid, ι)
                    end
                    if !_is_auto_spec_inactive(spec)
                        τ_d, τ_raw, u_next, rx_next = _sample_discrete_hop_with_raw(noise, spec, eid, 1, dt, hazard_mode, dwell_rounding, t_cur)
                        if isfinite(τ_d)
                            st.ev_seq += 1
                            push!(event_heap, _AutoEvent(t_cur + τ_d, st.ev_seq, eid, dst, u_next, rx_next, 1, ι, t_cur, 0.0, t_cur + τ_raw, st.cur_epoch))
                        elseif track_absorbing[dst]
                            push!(absorbing_occ[dst], (eid, ι, t_cur, 0.0, 1, st.cur_epoch))
                        end
                    elseif track_absorbing[dst]
                        push!(absorbing_occ[dst], (eid, ι, t_cur, 0.0, 1, st.cur_epoch))
                    end
                end
            else
                dst_c = driven_to_class_vec[dst]
                has_k_dst = _has_kernel(kernel_vec, dst)
                d_inf_dst = has_het_inf ? inf_dists[dst] : nothing
                if dst_c != 0
                    for _ in 1:n_add
                        eid_d = _insert_reentrant!(pools[dst_c], Λ, groups_by_class[dst_c], noise;
                                                   total_Λ = total_Λ, Λ_val = Λ_val, Λ_exp = Λ_exp)
                        if d_inf_dst !== nothing || has_k_dst
                            ι_d = d_inf_dst === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf_dst, eid_d, dst, 1)
                            driven_inf_weights[dst][eid_d] = ι_d
                            if d_inf_dst !== nothing && !has_k_dst
                                if u_eff_exp !== nothing
                                    _add_u_eff_scaled!(u_eff, u_eff_exp, dst, ι_d)
                                else
                                    u_eff[dst] += ι_d
                                end
                            end
                            if has_k_dst && active_inf_pool !== nothing
                                _add_active_infective!(active_inf_pool, eid_d, dst, t_cur, 0.0, ι_d)
                            end
                        end
                    end
                end
                if d_inf_dst === nothing && !has_k_dst
                    u_eff[dst] = Float64(u[dst])
                end
            end
        end
    end
    return event_heap
end

function _drain_discrete_zero_exits!(
    event_heap::BinaryMinHeap{_AutoEvent},
    t_now::Float64, tol_t::Float64, require_same_enter::Bool,
    reactions, is_auto, driven_to_class_vec, groups_by_class,
    auto_exits_vec, inf_dists, has_het_inf::Bool, kernel_vec, active_inf_pool,
    pools, Λ, absorbing_occ, track_absorbing, tree, noise,
    u::Vector{Int}, u_counts::Vector{Float64}, u_eff::Vector{Float64},
    driven_inf_weights::Vector{Dict{UInt64, Float64}},
    dt::Float64, hazard_mode::Symbol, dwell_rounding::Symbol,
    save_events::Bool, ev_times, ev_rxs, maxevents::Int, st::_DiscreteLoopState,
    u_eff_exp::Union{Nothing, Vector{Int}} = nothing,
    total_Λ::Union{Nothing, Vector{Float64}} = nothing,
    Λ_val::Union{Nothing, Vector{Float64}} = nothing,
    Λ_exp::Union{Nothing, Vector{Int}} = nothing
)::Int
    drained = 0
    zero_hops = Dict{UInt64, Int}()
    while !isempty(event_heap) && first(event_heap).time <= t_now + tol_t &&
          (!require_same_enter || first(event_heap).enter_time >= t_now - tol_t)
        if st.n_events >= maxevents
            st.retcode = SciMLBase.ReturnCode.MaxIters
            break
        end
        ev = pop!(event_heap)
        zh = get(zero_hops, ev.entity_id, 0) + 1
        zh > 10_000 && error("SellkeDiscrete: per-entity zero-duration autonomous exit cascade exceeded 10,000 consecutive hops at t=$t_now (possible zero-sojourn cycle).")
        zero_hops[ev.entity_id] = zh
        fired_rx = ev.rx_idx
        rx = reactions[fired_rx]
        _checked_apply_net!(u, rx.net)
        @inbounds for (si, _) in rx.net
            u_counts[si] = Float64(u[si])
        end
        st.n_events += 1
        drained += 1
        if save_events
            push!(ev_times::Vector{Float64}, t_now)
            push!(ev_rxs::Vector{Int}, fired_rx)
        end
        if has_het_inf && inf_dists[ev.src_u] !== nothing && !_has_kernel(kernel_vec, ev.src_u)
            _sub_u_eff_exact!(u_eff, ev.src_u, u[ev.src_u], ev.infectivity, event_heap, absorbing_occ, driven_inf_weights, nothing, nothing, u_eff_exp)
        end
        if active_inf_pool !== nothing
            _remove_active_infective!(active_inf_pool, ev.entity_id)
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
                has_k_dest = _has_kernel(kernel_vec, dest)
                ι = (!has_het_inf || inf_dists[dest] === nothing) ? 1.0 :
                    draw_from_dist(noise, LANE_HET_INF, inf_dists[dest], ev.entity_id, dest, 1)
                if has_het_inf && inf_dists[dest] !== nothing && !has_k_dest
                    if u_eff_exp !== nothing
                        _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι)
                    else
                        u_eff[dest] += ι
                    end
                elseif !has_k_dest
                    u_eff[dest] = Float64(u[dest])
                end
                if has_k_dest && active_inf_pool !== nothing
                    _add_active_infective!(active_inf_pool, ev.entity_id, dest, t_now, 0.0, ι)
                end
                if tree !== nothing && ev_nid > 0
                    if tree.in_inf_subsystem[dest]
                        _fenwick_insert!(tree.fenwick_pools[dest], ev_nid, ι)
                    else
                        tree.t_rec_time[ev_nid] = t_now
                        delete!(tree.node_of_eid, ev.entity_id)
                    end
                end
                if !_is_auto_spec_inactive(spec)
                    next_hop = ev.hop_step + 1
                    τ_d, τ_raw, u_next, rx_next = _sample_discrete_hop_with_raw(noise, spec, ev.entity_id, next_hop, dt, hazard_mode, dwell_rounding, t_now)
                    if isfinite(τ_d)
                        st.ev_seq += 1
                        push!(event_heap, _AutoEvent(t_now + τ_d, st.ev_seq, ev.entity_id, dest, u_next, rx_next, next_hop, ι, t_now, 0.0, t_now + τ_raw, st.cur_epoch))
                    elseif track_absorbing[dest]
                        push!(absorbing_occ[dest], (ev.entity_id, ι, t_now, 0.0, next_hop, st.cur_epoch))
                    end
                elseif track_absorbing[dest]
                    push!(absorbing_occ[dest], (ev.entity_id, ι, t_now, 0.0, ev.hop_step + 1, st.cur_epoch))
                end
            else
                if tree !== nothing && ev_nid > 0
                    tree.t_rec_time[ev_nid] = t_now
                    delete!(tree.node_of_eid, ev.entity_id)
                end
                dest_c = driven_to_class_vec[dest]
                if dest_c != 0
                    eid_d = _insert_reentrant!(pools[dest_c], Λ, groups_by_class[dest_c], noise;
                                               total_Λ = total_Λ, Λ_val = Λ_val, Λ_exp = Λ_exp)
                    has_k_d = _has_kernel(kernel_vec, dest)
                    d_inf_d = has_het_inf ? inf_dists[dest] : nothing
                    if d_inf_d !== nothing || has_k_d
                        ι_d = d_inf_d === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf_d, eid_d, dest, 1)
                        driven_inf_weights[dest][eid_d] = ι_d
                        if d_inf_d !== nothing && !has_k_d
                            if u_eff_exp !== nothing
                                _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι_d)
                            else
                                u_eff[dest] += ι_d
                            end
                        end
                        if has_k_d && active_inf_pool !== nothing
                            _add_active_infective!(active_inf_pool, eid_d, dest, t_now, 0.0, ι_d)
                        end
                    else
                        u_eff[dest] = Float64(u[dest])
                    end
                else
                    u_eff[dest] = Float64(u[dest])
                end
            end
        elseif tree !== nothing && ev_nid > 0
            tree.t_rec_time[ev_nid] = t_now
            delete!(tree.node_of_eid, ev.entity_id)
        end
    end
    return drained
end

function _rx_has_explicit_passage_spec(adapted::AdaptedSystem, sc::StructuralClassification,
                                       r_idx::Int, all_rx_tags::Set{Symbol})::Bool
    meta = adapted.system_metadata
    meta === nothing && return false
    rx = adapted.reactions[r_idx]
    tag = _extract_rx_sellke_tag(rx.misc)
    src_i = sc.reaction_sources[r_idx]
    dst_i = sc.reaction_dests[r_idx]
    src_nm = src_i === nothing ? nothing : adapted.species_names[src_i]
    dst_nm = dst_i === nothing ? nothing : adapted.species_names[dst_i]
    for (_, v) in meta.reaction_specs
        if v isa PassageSpec
            if tag !== nothing && v.rx_tag === tag
                return true
            end
        end
    end
    for (_, v) in meta.reaction_specs
        if v isa PassageSpec
            if v.source !== :_ && !(v.rx_tag in all_rx_tags) &&
               v.source === src_nm && v.dest === dst_nm
                return true
            end
        end
    end
    return false
end

function _rx_has_explicit_dwell(adapted::AdaptedSystem, sc::StructuralClassification, r_idx::Int,
                                all_rx_tags::Union{Nothing, Set{Symbol}} = nothing)::Bool
    rx = adapted.reactions[r_idx]
    _extract_misc_dwell_spec(rx.misc) !== nothing && return true
    tags = if all_rx_tags !== nothing
        all_rx_tags
    else
        s = Set{Symbol}()
        for rx_i in adapted.reactions
            t = _extract_rx_sellke_tag(rx_i.misc)
            t !== nothing && push!(s, t)
        end
        s
    end
    return _rx_has_explicit_passage_spec(adapted, sc, r_idx, tags)
end

function _validate_discrete_prob_auto_exits(adapted::AdaptedSystem, sc::StructuralClassification,
                                            auto_exits_vec::Vector{Union{Nothing, CompiledAutonomousExit}},
                                            hazard_mode::Symbol)
    hazard_mode === :probability || return nothing
    all_rx_tags = Set{Symbol}()
    for rx in adapted.reactions
        t = _extract_rx_sellke_tag(rx.misc)
        t !== nothing && push!(all_rx_tags, t)
    end
    for spec in auto_exits_vec
        spec === nothing && continue
        pol = spec.policy
        if pol === :markov
            for r_idx in spec.rx_idxs
                if _rx_has_explicit_passage_spec(adapted, sc, r_idx, all_rx_tags)
                    throw(ArgumentError("`SellkeDiscrete(; hazard_mode = :probability)` does not support explicit continuous-time `~ Exponential(...)` / `PassageSpec` exits (which specify rates rather than per-step probabilities); specify an explicit discrete distribution (e.g. `~ Geometric(...)`) or use `hazard_mode = :exp_survival`."))
                end
            end
        elseif pol === :competing || pol === :composite
            check_rxs = pol === :competing ? spec.rx_idxs : spec.ext_rx_idxs
            for r_idx in check_rxs
                if !_rx_has_explicit_dwell(adapted, sc, r_idx, all_rx_tags)
                    throw(ArgumentError("`SellkeDiscrete(; hazard_mode = :probability)` does not support mixing rate-specified Markovian exits with non-exponential `~ Dist`/`@branch` exits on the same autonomous compartment; specify explicit discrete distributions (e.g. `~ Geometric(...)` or `~ Dirac(...)`) or use `hazard_mode = :exp_survival`."))
                end
            end
        end
    end
    return nothing
end

@inline function _discrete_time_tol(t_ref::Float64, dt::Float64, span_ref::Float64 = dt)::Float64
    s_eff = (isfinite(span_ref) && span_ref > 0.0) ? min(dt, span_ref) : dt
    return min(0.25 * s_eff, max(16.0 * eps(max(abs(t_ref), s_eff)), 1e-12 * s_eff))
end

# Shared rebase-accounting helper so initialization, scheduled interventions,
# completed steps, and immediate dynamic drains rebase identically (E14 / F09)
@inline function _maybe_rebase_discrete!(pools, plan::_DrivenPlan,
                                         Λ, total_Λ, Λ_val, Λ_exp,
                                         rebase_every::Int, st::_DiscreteLoopState)
    if div(st.n_events, rebase_every) > st.rebase_count
        _rebase_pools!(pools, plan.groups, plan.groups_by_class, Λ, total_Λ, Λ_val, Λ_exp)
        st.rebase_count = div(st.n_events, rebase_every)
    end
    return nothing
end

function _discrete_wellmixed_inner_loop!(
    driven_h_eval::_CompiledHazards{FH},
    driven_het_base_eval::_CompiledHazards{FB},
    entry_eval::_CompiledHazards{FE},
    kernel_vec::K,
    active_inf_pool::AM,
    l1_arg::L1,
    prob_info::Union{Nothing, Vector{_DiscreteProbRxInfo}},
    adapted::AdaptedSystem,
    sc::StructuralClassification,
    plan::_DrivenPlan,
    auto_exits_vec::Vector{Union{Nothing, CompiledAutonomousExit}},
    epoch_specs::Vector{Vector{Union{Nothing, CompiledAutonomousExit}}},
    inf_dists::Vector{Union{Nothing, UnivariateDistribution}},
    has_het_inf::Bool,
    has_time_dep::Bool,
    pools::Vector{_DrivenClassPool},
    event_heap::BinaryMinHeap{_AutoEvent},
    absorbing_occ::Vector{Vector{Tuple{UInt64, Float64, Float64, Float64, Int, Int}}},
    track_absorbing::BitVector,
    tree::Union{Nothing, _TreeTracker},
    noise::AbstractSellkeNoise,
    u::Vector{Int},
    u_counts::Vector{Float64},
    u_eff::Vector{Float64},
    raw_sev::Vector{Float64},
    Λ::Vector{Float64},
    total_Λ::Vector{Float64},
    ΔΛ::Vector{Float64},
    Λ_old::Vector{Float64},
    h_buf::Vector{Float64},
    h_alt_buf::Vector{Float64},
    entry_rates::Vector{Float64},
    outcome_w::Vector{Float64},
    crossed_map::Dict{Int, Tuple{Float64, Int, Int}},
    crossed_list::Vector{Tuple{Float64, Int, Int, Int}},
    pending_tree_inserts::Vector{Tuple{Int, Int, Float64}},
    pending_auto_events::Vector{_AutoEvent},
    pending_reentries::Vector{Int},
    ts::Vector{Float64},
    us::Vector{Vector{Int}},
    save_grid::Union{Nothing, Vector{Float64}},
    save_events::Bool,
    ev_times::Union{Nothing, Vector{Float64}},
    ev_rxs::Union{Nothing, Vector{Int}},
    ivs::Vector{ScheduledIntervention},
    t0::Float64,
    t_end::Float64,
    dt::Float64,
    hazard_mode::Symbol,
    within_step::Symbol,
    dwell_rounding::Symbol,
    rebase_every::Int,
    maxevents::Int,
    st::_DiscreteLoopState,
    het_rx_mode::Vector{Int},
    driven_inf_weights::Vector{Dict{UInt64, Float64}},
    u_eff_exp::Vector{Int},
    Λ_val::Vector{Float64},
    Λ_exp::Vector{Int},
    ΔΛ_val::Vector{Float64},
    ΔΛ_exp::Vector{Int},
    h_exp_buf::Vector{Int},
    stop_time::Float64 = t_end
)::Bool where {FH, FB, FE, K, AM, L1 <: Union{Nothing, Level1Data}}
    groups = plan.groups
    groups_by_class = plan.groups_by_class
    driven_to_class_vec = plan.driven_to_class_vec
    driven_rx_list = plan.driven_rx_list
    grp_rx_pos = plan.grp_rx_pos
    entry_rxs = plan.entry_rxs
    is_auto = plan.is_auto
    reactions = adapted.reactions
    species_names = adapted.species_names
    nD = length(plan.active_driven)
    nG = length(groups)
    has_entries = !isempty(entry_rxs)
    use_l1_B = L1 !== Nothing
    l1_has_dup_dests = use_l1_B && any(g -> !allunique(g.outcome_dests), groups)

    horizon_ref = isfinite(t_end) ? max(0.0, t_end - t0) : dt
    step_range_wm = _build_discrete_step_range(t0, dt, t_end)
    stop_lim = min(t_end, stop_time)
    while st.t < stop_lim - _discrete_time_tol(max(abs(st.t), abs(t0)), dt, horizon_ref)
        t = st.t
        if stop_lim < t_end
            t_peek = _discrete_step_time(step_range_wm, t0, dt, st.step_idx + 1, t_end)
            tol_peek = _discrete_time_tol(max(abs(t_peek), abs(t0)), dt, horizon_ref)
            if t_peek > stop_lim + tol_peek
                return false
            end
        end
        # 0. Drain any instantaneous (zero-duration) autonomous exits already due at t before evaluating hazards
        _drain_discrete_zero_exits!(
            event_heap, t, 0.0, false,
            reactions, is_auto, driven_to_class_vec, groups_by_class,
            auto_exits_vec, inf_dists, has_het_inf, kernel_vec, active_inf_pool,
            pools, Λ, absorbing_occ, track_absorbing, tree, noise,
            u, u_counts, u_eff, driven_inf_weights,
            dt, hazard_mode, dwell_rounding,
            save_events, ev_times, ev_rxs, maxevents, st,
            u_eff_exp, total_Λ, Λ_val, Λ_exp
        )
        if st.retcode == SciMLBase.ReturnCode.MaxIters
            return false
        end

        next_step = st.step_idx + 1
        step_dt = isfinite(t_end) ? min(dt, t_end - t) : dt
        t_next = _discrete_step_time(step_range_wm, t0, dt, next_step, t_end)
        if t_next <= t
            throw(DomainError(dt, "SellkeDiscrete time step dt=$dt is below Float64 resolution at t=$t (t_next == t); cannot advance toward t_end=$t_end."))
        end
        tol_t_step = _discrete_time_tol(max(abs(t_next), abs(t0)), dt, horizon_ref)
        is_partial_final = isfinite(t_end) && (step_range_wm !== nothing ? (next_step + 1 > length(step_range_wm)) : (step_dt < dt - tol_t_step))
        # In :probability (discrete-generation) mode, a partial remainder < dt before the next
        # generation tick does not fire a full generation transition; advance time holding state constant,
        # accumulate severity, flush strictly intermediate saveat points, and let outer loop record t_end!
        if is_partial_final && hazard_mode === :probability
            st.step_idx = next_step
            @inbounds for si in eachindex(u)
                raw_sev[si] += Float64(u[si]) * step_dt
            end
            if save_grid !== nothing
                while st.save_cursor <= length(save_grid) && save_grid[st.save_cursor] < t_next
                    push!(ts, save_grid[st.save_cursor])
                    push!(us, copy(u))
                    st.save_cursor += 1
                end
            end
            st.t = t_next
            return true
        end

        # 1. Evaluate start-of-step hazards ΔΛ[1..nG] and entry rates at (u, u_eff, t)
        _eval_discrete_step_hazards!(
            ΔΛ, h_buf, h_alt_buf, entry_rates, u_counts, u_eff, u, t, step_dt,
            hazard_mode, prob_info, driven_h_eval, driven_het_base_eval, entry_eval,
            plan, inf_dists, has_het_inf, kernel_vec, active_inf_pool, l1_arg, het_rx_mode,
            u_eff_exp, ΔΛ_val, ΔΛ_exp, h_exp_buf
        )
        if use_l1_B && (tree !== nothing || save_events || l1_has_dup_dests) && !isempty(driven_rx_list)
            if !has_het_inf && K === Nothing
                driven_h_eval.eval!(h_buf, u_counts, t)
                fill!(h_exp_buf, 0)
            else
                _eval_driven_hazards_het!(h_buf, h_alt_buf, driven_h_eval,
                                          driven_het_base_eval, het_rx_mode,
                                          u_counts, u_eff, t, u_eff_exp, h_exp_buf)
            end
        end

        # Extinction check applies strictly on unbounded advances (stop_lim == Inf) so finite
        # reviews can still schedule future activations; unbounded step-budget check (F05)
        # applies whenever !isfinite(t_end) so finite reviews never bypass maxevents!
        if !isfinite(stop_lim)
            if isempty(event_heap) && !has_entries && !has_time_dep &&
               (AM === Nothing || isempty(active_inf_pool.eids))
                any_pos = false
                @inbounds for g_id in 1:nG
                    if ΔΛ[g_id] > 0.0 || ΔΛ_val[g_id] > 0.0
                        grp_chk = groups[g_id]
                        if isfinite(_peek_group_threshold(pools[grp_chk.class_idx], grp_chk.group_local)) ||
                           _peek_overflow_agent(pools[grp_chk.class_idx], grp_chk.group_local)[1] != 0
                            any_pos = true
                            break
                        end
                    end
                end
                if !any_pos && st.iv_cursor > length(ivs)
                    st.extinct = true
                    return false
                end
            end
        end
        if !isfinite(t_end) && next_step > maxevents
            st.retcode = SciMLBase.ReturnCode.MaxIters
            return false
        end

        st.extinct = false
        step_idx = next_step

        # Accumulate start-of-step severities over [t, t_next]
        @inbounds for u_idx in plan.active_auto
            if u[u_idx] > 0
                raw_sev[u_idx] += Float64(u[u_idx]) * step_dt
            end
        end

        # Flush saveat strictly before t_next (exact comparison against transition timestamp)
        if save_grid !== nothing
            while st.save_cursor <= length(save_grid) && save_grid[st.save_cursor] < t_next
                push!(ts, save_grid[st.save_cursor])
                push!(us, copy(u))
                st.save_cursor += 1
            end
        end

        # Advance cumulative pressures Λ_old -> Λ (keep Λ finite if ΔΛ == Inf so future newborns remain valid,
        # while recording the Inf increment in diagnostic `total_Λ`; similarly keep (Λ_val, Λ_exp) finite
        # when ΔΛ_val == Inf from probability-1 steps)
        @inbounds for g_id in 1:nG
            Λ_old[g_id] = Λ[g_id]
            dg = ΔΛ[g_id]
            if dg > 0.0
                if isfinite(dg)
                    Λ[g_id] += dg
                else
                    total_Λ[g_id] = Inf
                end
            end
            if ΔΛ_val[g_id] > 0.0
                if isfinite(ΔΛ_val[g_id])
                    _fs_add_scaled!(Λ_val, Λ_exp, g_id, ΔΛ_val[g_id], ΔΛ_exp[g_id])
                else
                    total_Λ[g_id] = Inf
                end
            elseif dg > 0.0 && isfinite(dg)
                _fs_add_prod4!(Λ_val, Λ_exp, g_id, dg, 1.0, 1.0, 1.0)
            end
        end

        empty!(pending_tree_inserts)
        empty!(pending_auto_events)
        empty!(pending_reentries)
        step_events = 0

        # 2. Driven threshold crossings during step [t, t_next]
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
                    if st.n_events >= maxevents
                        st.retcode = SciMLBase.ReturnCode.MaxIters
                        break
                    end
                    _, eid = _pop_group_individual!(pool, 1, noise)
                    if has_het_inf && inf_dists[grp.src_sp] !== nothing && !_has_kernel(kernel_vec, grp.src_sp)
                        w_old = pop!(driven_inf_weights[grp.src_sp], eid, 1.0)
                        _sub_u_eff_exact!(u_eff, grp.src_sp, u[grp.src_sp] - 1, w_old, event_heap, absorbing_occ, driven_inf_weights, pending_auto_events, nothing, u_eff_exp)
                    end
                    if AM !== Nothing && _has_kernel(kernel_vec, grp.src_sp)
                        _remove_active_infective!(active_inf_pool, eid)
                        pop!(driven_inf_weights[grp.src_sp], eid, 1.0)
                    end
                    n_out = length(grp.outcome_nets)
                    out_idx = 1
                    if n_out > 1
                        if use_l1_B
                            u_entry = _choose_entry_compartment(noise, @view(l1_arg.P[grp.class_idx, :]), l1_arg.autonomous, eid)
                            n_match = 0
                            first_match = 0
                            for oi in 1:n_out
                                if grp.outcome_dests[oi] == u_entry
                                    n_match += 1
                                    first_match == 0 && (first_match = oi)
                                end
                            end
                            if n_match == 1
                                out_idx = first_match
                            elseif n_match > 1
                                rpos = grp_rx_pos[g_id]
                                max_e_o = typemin(Int)
                                for oi in 1:n_out
                                    grp.outcome_dests[oi] == u_entry || continue
                                    for local_ri in grp.outcome_rx_groups[oi]
                                        idx_k = rpos[local_ri]
                                        hv = h_buf[idx_k]
                                        if hv > 0.0
                                            _, eh = frexp(hv)
                                            et = eh + h_exp_buf[idx_k]
                                            et > max_e_o && (max_e_o = et)
                                        end
                                    end
                                end
                                for oi in 1:n_out
                                    if grp.outcome_dests[oi] != u_entry
                                        outcome_w[oi] = 0.0
                                        continue
                                    end
                                    w = 0.0
                                    if max_e_o > typemin(Int)
                                        for local_ri in grp.outcome_rx_groups[oi]
                                            idx_k = rpos[local_ri]
                                            hv = h_buf[idx_k]
                                            if hv > 0.0
                                                mh, eh = frexp(hv)
                                                sh = (eh + h_exp_buf[idx_k]) - max_e_o
                                                sh >= -1074 && (w += ldexp(mh, sh))
                                            end
                                        end
                                    end
                                    outcome_w[oi] = w
                                end
                                out_idx = sum(@view(outcome_w[1:n_out])) > 0.0 ?
                                          draw_categorical(noise, @view(outcome_w[1:n_out]), eid, 3, 1) : first_match
                            else
                                out_idx = 1
                            end
                        else
                            rpos = grp_rx_pos[g_id]
                            _select_outcome_weights!(outcome_w, grp, rpos, h_buf, h_exp_buf)
                            out_idx = draw_categorical(noise, @view(outcome_w[1:n_out]), eid, 1, 1)
                        end
                    end
                    rxs_oi = grp.outcome_rx_groups[out_idx]
                    fired_rx = grp.rx_idxs[rxs_oi[1]]
                    net = grp.outcome_nets[out_idx]
                    dest = grp.outcome_dests[out_idx]

                    donor_nid = 0
                    donor_sp = 0
                    is_inf_out = false
                    rx_picked_by_tree = false
                    if tree !== nothing && dest !== nothing && is_auto[dest] && tree.in_inf_subsystem[dest]
                        rx_cands = rxs_oi
                        if grp.is_infection_group || any(li -> haskey(tree.rx_donor_sp, grp.rx_idxs[li]), rx_cands)
                            rpos = grp_rx_pos[g_id]
                            chosen_r = _pick_donor_rx_from_cands(noise, grp, rx_cands, rpos, h_buf, st.n_events + 1, h_exp_buf)
                            fired_rx = chosen_r
                            rx_picked_by_tree = true
                            if grp.is_infection_group || haskey(tree.rx_donor_sp, chosen_r)
                                is_inf_out = true
                                donor_sp = get(tree.rx_donor_sp, chosen_r, 0)
                                if donor_sp > 0 && haskey(tree.fenwick_pools, donor_sp)
                                    u_d = draw_uniform(noise, LANE_DONOR, st.n_events + 1, 1, 1)
                                    donor_nid = _fenwick_sample(tree.fenwick_pools[donor_sp], u_d)
                                end
                            end
                        end
                    end
                    if save_events && !rx_picked_by_tree && length(rxs_oi) > 1
                        fired_rx = _pick_fired_rx(noise, grp, rxs_oi, grp_rx_pos[g_id], h_buf, eid, out_idx, h_exp_buf)
                    end

                    _checked_apply_net!(u, net)
                    st.n_events += 1
                    step_events += 1
                    if save_events
                        push!(ev_times::Vector{Float64}, t_next)
                        push!(ev_rxs::Vector{Int}, fired_rx)
                    end

                    if dest !== nothing
                        if is_auto[dest]
                            spec = auto_exits_vec[dest]
                            has_k_dest = _has_kernel(kernel_vec, dest)
                            ι = (!has_het_inf || inf_dists[dest] === nothing) ? 1.0 :
                                draw_from_dist(noise, LANE_HET_INF, inf_dists[dest], eid, dest, 1)
                            if has_het_inf && inf_dists[dest] !== nothing && !has_k_dest
                                _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι)
                            end
                            if has_k_dest && AM !== Nothing
                                _add_active_infective!(active_inf_pool, eid, dest, t_next, 0.0, ι)
                            end
                            if tree !== nothing && is_inf_out && tree.in_inf_subsystem[dest]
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
                            if !_is_auto_spec_inactive(spec)
                                τ_d, τ_raw, u_next, rx_next = _sample_discrete_hop_with_raw(noise, spec, eid, 1, dt, hazard_mode, dwell_rounding, t_next)
                                if isfinite(τ_d)
                                    st.ev_seq += 1
                                    push!(pending_auto_events, _AutoEvent(t_next + τ_d, st.ev_seq, eid, dest, u_next, rx_next, 1, ι, t_next, 0.0, t_next + τ_raw, st.cur_epoch))
                                elseif track_absorbing[dest]
                                    push!(absorbing_occ[dest], (eid, ι, t_next, 0.0, 1, st.cur_epoch))
                                end
                            elseif track_absorbing[dest]
                                push!(absorbing_occ[dest], (eid, ι, t_next, 0.0, 1, st.cur_epoch))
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
                empty!(crossed_map)
                mask = pool.active_mask
                for g_loc in eachindex(gids)
                    g_id = gids[g_loc]
                    Δg = ΔΛ[g_id]
                    (Δg > 0.0 || ΔΛ_val[g_id] > 0.0) || continue
                    Λ_lim = isfinite(Δg) ? Λ[g_id] : Inf
                    h_g = pool.group_heaps[g_loc]
                    while !isempty(h_g)
                        q_top, ag = first(h_g)
                        if ag > length(mask) || !mask[ag]
                            pop!(h_g)
                            continue
                        end
                        (isfinite(q_top) && q_top <= Λ_lim) || break
                        pop!(h_g)
                        score = if within_step === :substep
                            isfinite(Δg) ? clamp((q_top - Λ_old[g_id]) / Δg, 0.0, 1.0) :
                                           -draw_uniform(noise, LANE_Q_IND, pack_entity_id(pool.class_idx, ag), g_loc, step_idx + 1)
                        else
                            Float64(g_loc)
                        end
                        prev = get(crossed_map, ag, nothing)
                        if prev === nothing || score < prev[1] || (score == prev[1] && g_loc < prev[2])
                            crossed_map[ag] = (score, g_loc, g_id)
                        end
                    end
                    if !isempty(pool.overflow_heaps)
                        oh_g = pool.overflow_heaps[g_loc]
                        od_g = pool.overflow_draw[g_loc]
                        inf_prob_step = !isfinite(ΔΛ_val[g_id]) || (!isfinite(Δg) && ΔΛ_val[g_id] == 0.0)
                        while !isempty(oh_g)
                            _, ag_ov = first(oh_g)
                            if ag_ov > length(mask) || !(@inbounds mask[ag_ov])
                                pop!(oh_g)
                                delete!(od_g, ag_ov)
                                continue
                            end
                            e_ov, α_ov = od_g[ag_ov]
                            ((inf_prob_step && α_ov > 0.0 && isfinite(e_ov)) ||
                             _fs_pressure_reaches_het(Λ_val[g_id], Λ_exp[g_id], α_ov, e_ov)) || break
                            pop!(oh_g)
                            delete!(od_g, ag_ov)
                            score_ov = within_step === :substep ? 0.5 : Float64(g_loc)
                            prev = get(crossed_map, ag_ov, nothing)
                            if prev === nothing || score_ov < prev[1] || (score_ov == prev[1] && g_loc < prev[2])
                                crossed_map[ag_ov] = (score_ov, g_loc, g_id)
                            end
                        end
                    end
                end

                if !isempty(crossed_map)
                    empty!(crossed_list)
                    for (ag, (score, g_loc, g_id)) in crossed_map
                        @inbounds mask[ag] = false
                        _pool_track_remove!(pool, ag)
                        push!(crossed_list, (score, ag, g_loc, g_id))
                    end
                    sort!(crossed_list)

                    for (_, ag, _, g_id) in crossed_list
                        if st.n_events >= maxevents
                            st.retcode = SciMLBase.ReturnCode.MaxIters
                            break
                        end
                        grp = groups[g_id]
                        eid = pack_entity_id(pool.class_idx, ag)
                        if has_het_inf && inf_dists[grp.src_sp] !== nothing && !_has_kernel(kernel_vec, grp.src_sp)
                            w_old = pop!(driven_inf_weights[grp.src_sp], eid, 1.0)
                            _sub_u_eff_exact!(u_eff, grp.src_sp, u[grp.src_sp] - 1, w_old, event_heap, absorbing_occ, driven_inf_weights, pending_auto_events, nothing, u_eff_exp)
                        end
                        if AM !== Nothing && _has_kernel(kernel_vec, grp.src_sp)
                            _remove_active_infective!(active_inf_pool, eid)
                            pop!(driven_inf_weights[grp.src_sp], eid, 1.0)
                        end
                        n_out = length(grp.outcome_nets)
                        out_idx = 1
                        if n_out > 1
                            if use_l1_B
                                u_entry = _choose_entry_compartment(noise, @view(l1_arg.P[grp.class_idx, :]), l1_arg.autonomous, eid)
                                n_match = 0
                                first_match = 0
                                for oi in 1:n_out
                                    if grp.outcome_dests[oi] == u_entry
                                        n_match += 1
                                        first_match == 0 && (first_match = oi)
                                    end
                                end
                                if n_match == 1
                                    out_idx = first_match
                                elseif n_match > 1
                                    rpos = grp_rx_pos[g_id]
                                    max_e_o = typemin(Int)
                                    for oi in 1:n_out
                                        grp.outcome_dests[oi] == u_entry || continue
                                        for local_ri in grp.outcome_rx_groups[oi]
                                            idx_k = rpos[local_ri]
                                            hv = h_buf[idx_k]
                                            if hv > 0.0
                                                _, eh = frexp(hv)
                                                et = eh + h_exp_buf[idx_k]
                                                et > max_e_o && (max_e_o = et)
                                            end
                                        end
                                    end
                                    for oi in 1:n_out
                                        if grp.outcome_dests[oi] != u_entry
                                            outcome_w[oi] = 0.0
                                            continue
                                        end
                                        w = 0.0
                                        if max_e_o > typemin(Int)
                                            for local_ri in grp.outcome_rx_groups[oi]
                                                idx_k = rpos[local_ri]
                                                hv = h_buf[idx_k]
                                                if hv > 0.0
                                                    mh, eh = frexp(hv)
                                                    sh = (eh + h_exp_buf[idx_k]) - max_e_o
                                                    sh >= -1074 && (w += ldexp(mh, sh))
                                                end
                                            end
                                        end
                                        outcome_w[oi] = w
                                    end
                                    out_idx = sum(@view(outcome_w[1:n_out])) > 0.0 ?
                                              draw_categorical(noise, @view(outcome_w[1:n_out]), eid, 3, 1) : first_match
                                else
                                    out_idx = 1
                                end
                            else
                                rpos = grp_rx_pos[g_id]
                                _select_outcome_weights!(outcome_w, grp, rpos, h_buf, h_exp_buf)
                                out_idx = draw_categorical(noise, @view(outcome_w[1:n_out]), eid, 1, 1)
                            end
                        end
                        rxs_oi = grp.outcome_rx_groups[out_idx]
                        fired_rx = grp.rx_idxs[rxs_oi[1]]
                        net = grp.outcome_nets[out_idx]
                        dest = grp.outcome_dests[out_idx]

                        donor_nid = 0
                        donor_sp = 0
                        is_inf_out2 = false
                        rx_picked_by_tree2 = false
                        if tree !== nothing && dest !== nothing && is_auto[dest] && tree.in_inf_subsystem[dest]
                            rx_cands = rxs_oi
                            if grp.is_infection_group || any(li -> haskey(tree.rx_donor_sp, grp.rx_idxs[li]), rx_cands)
                                rpos = grp_rx_pos[g_id]
                                chosen_r = _pick_donor_rx_from_cands(noise, grp, rx_cands, rpos, h_buf, st.n_events + 1, h_exp_buf)
                                fired_rx = chosen_r
                                rx_picked_by_tree2 = true
                                if grp.is_infection_group || haskey(tree.rx_donor_sp, chosen_r)
                                    is_inf_out2 = true
                                    donor_sp = get(tree.rx_donor_sp, chosen_r, 0)
                                    if donor_sp > 0 && haskey(tree.fenwick_pools, donor_sp)
                                        u_d = draw_uniform(noise, LANE_DONOR, st.n_events + 1, 1, 1)
                                        donor_nid = _fenwick_sample(tree.fenwick_pools[donor_sp], u_d)
                                    end
                                end
                            end
                        end
                        if save_events && !rx_picked_by_tree2 && length(rxs_oi) > 1
                            fired_rx = _pick_fired_rx(noise, grp, rxs_oi, grp_rx_pos[g_id], h_buf, eid, out_idx, h_exp_buf)
                        end

                        _checked_apply_net!(u, net)
                        st.n_events += 1
                        step_events += 1
                        if save_events
                            push!(ev_times::Vector{Float64}, t_next)
                            push!(ev_rxs::Vector{Int}, fired_rx)
                        end

                        if dest !== nothing
                            if is_auto[dest]
                                spec = auto_exits_vec[dest]
                                has_k_dest = _has_kernel(kernel_vec, dest)
                                ι = (!has_het_inf || inf_dists[dest] === nothing) ? 1.0 :
                                    draw_from_dist(noise, LANE_HET_INF, inf_dists[dest], eid, dest, 1)
                                if has_het_inf && inf_dists[dest] !== nothing && !has_k_dest
                                    _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι)
                                end
                                if has_k_dest && AM !== Nothing
                                    _add_active_infective!(active_inf_pool, eid, dest, t_next, 0.0, ι)
                                end
                                if tree !== nothing && is_inf_out2 && tree.in_inf_subsystem[dest]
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
                                if !_is_auto_spec_inactive(spec)
                                    τ_d, τ_raw, u_next, rx_next = _sample_discrete_hop_with_raw(noise, spec, eid, 1, dt, hazard_mode, dwell_rounding, t_next)
                                    if isfinite(τ_d)
                                        st.ev_seq += 1
                                        push!(pending_auto_events, _AutoEvent(t_next + τ_d, st.ev_seq, eid, dest, u_next, rx_next, 1, ι, t_next, 0.0, t_next + τ_raw, st.cur_epoch))
                                    elseif track_absorbing[dest]
                                        push!(absorbing_occ[dest], (eid, ι, t_next, 0.0, 1, st.cur_epoch))
                                    end
                                elseif track_absorbing[dest]
                                    push!(absorbing_occ[dest], (eid, ι, t_next, 0.0, 1, st.cur_epoch))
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
        drain_lim = is_partial_final ? (t + dt + tol_t_step) : (t_next + tol_t_step)
        deferred_partial = is_partial_final ? _AutoEvent[] : nothing
        while !isempty(event_heap) && first(event_heap).time <= drain_lim
            ev = pop!(event_heap)
            if is_partial_final && ev.time > t_next + tol_t_step
                if !(ev.raw_time <= t_end + tol_t_step)
                    push!(deferred_partial::Vector{_AutoEvent}, ev)
                    continue
                end
            end
            if st.n_events >= maxevents
                push!(event_heap, ev)
                st.retcode = SciMLBase.ReturnCode.MaxIters
                break
            end
            fired_rx = ev.rx_idx
            rx = reactions[fired_rx]
            _checked_apply_net!(u, rx.net)
            st.n_events += 1
            step_events += 1
            if save_events
                push!(ev_times::Vector{Float64}, t_next)
                push!(ev_rxs::Vector{Int}, fired_rx)
            end
            if has_het_inf && inf_dists[ev.src_u] !== nothing && !_has_kernel(kernel_vec, ev.src_u)
                _sub_u_eff_exact!(u_eff, ev.src_u, u[ev.src_u], ev.infectivity, event_heap, absorbing_occ, driven_inf_weights, pending_auto_events, deferred_partial, u_eff_exp)
            end
            if AM !== Nothing
                _remove_active_infective!(active_inf_pool, ev.entity_id)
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
                    has_k_dest = _has_kernel(kernel_vec, dest)
                    ι = (!has_het_inf || inf_dists[dest] === nothing) ? 1.0 :
                        draw_from_dist(noise, LANE_HET_INF, inf_dists[dest], ev.entity_id, dest, 1)
                    if has_het_inf && inf_dists[dest] !== nothing && !has_k_dest
                        _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι)
                    end
                    if has_k_dest && AM !== Nothing
                        _add_active_infective!(active_inf_pool, ev.entity_id, dest, t_next, 0.0, ι)
                    end
                    if tree !== nothing && ev_nid > 0
                        if tree.in_inf_subsystem[dest]
                            push!(pending_tree_inserts, (dest, ev_nid, ι))
                        else
                            tree.t_rec_time[ev_nid] = t_next
                            delete!(tree.node_of_eid, ev.entity_id)
                        end
                    end
                    if !_is_auto_spec_inactive(spec)
                        next_hop = ev.hop_step + 1
                        τ_d, τ_raw, u_next, rx_next = _sample_discrete_hop_with_raw(noise, spec, ev.entity_id, next_hop, dt, hazard_mode, dwell_rounding, t_next)
                        if isfinite(τ_d)
                            st.ev_seq += 1
                            push!(pending_auto_events, _AutoEvent(t_next + τ_d, st.ev_seq, ev.entity_id, dest, u_next, rx_next, next_hop, ι, t_next, 0.0, t_next + τ_raw, st.cur_epoch))
                        elseif track_absorbing[dest]
                            push!(absorbing_occ[dest], (ev.entity_id, ι, t_next, 0.0, next_hop, st.cur_epoch))
                        end
                    elseif track_absorbing[dest]
                        push!(absorbing_occ[dest], (ev.entity_id, ι, t_next, 0.0, ev.hop_step + 1, st.cur_epoch))
                    end
                else
                    if tree !== nothing && ev_nid > 0
                        tree.t_rec_time[ev_nid] = t_next
                        delete!(tree.node_of_eid, ev.entity_id)
                    end
                    dest_c = driven_to_class_vec[dest]
                    if dest_c != 0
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
        if deferred_partial !== nothing
            for ev_def in deferred_partial
                push!(event_heap, ev_def)
            end
        end

        # 4. Entry arrivals (∅ --> X, e.g., births / immigration) via Poisson(r_e * step_dt)
        if has_entries
            for k in eachindex(entry_rxs)
                rk = entry_rates[k]
                rk > 0.0 || continue
                r_idx = entry_rxs[k]
                λ_e = rk * step_dt
                m_arr = if !isfinite(λ_e) || λ_e >= 1e15
                    rem_ev = maxevents - st.n_events
                    rem_ev <= 0 ? 1 : (rem_ev < typemax(Int) ? rem_ev + 1 : typemax(Int))
                else
                    round(Int, draw_from_dist(noise, LANE_CHANNEL, Poisson(λ_e), r_idx, 0, step_idx))
                end
                m_arr > 0 || continue
                rx = reactions[r_idx]
                dest = sc.reaction_dests[r_idx]
                for _ in 1:m_arr
                    if st.n_events >= maxevents
                        st.retcode = SciMLBase.ReturnCode.MaxIters
                        break
                    end
                    _checked_apply_net!(u, rx.net)
                    st.n_events += 1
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
                            st.entry_agent_seq += 1
                            eid = pack_entity_id(20000, st.entry_agent_seq)
                            spec = auto_exits_vec[dest]
                            has_k_dest = _has_kernel(kernel_vec, dest)
                            ι = (!has_het_inf || inf_dists[dest] === nothing) ? 1.0 :
                                draw_from_dist(noise, LANE_HET_INF, inf_dists[dest], eid, dest, 1)
                            if has_het_inf && inf_dists[dest] !== nothing && !has_k_dest
                                _add_u_eff_scaled!(u_eff, u_eff_exp, dest, ι)
                            end
                            if has_k_dest && AM !== Nothing
                                _add_active_infective!(active_inf_pool, eid, dest, t_next, 0.0, ι)
                            end
                            if tree !== nothing && tree.in_inf_subsystem[dest]
                                nid = length(tree.t_node_ids) + 1
                                push!(tree.t_node_ids, nid)
                                push!(tree.t_infector, 0)
                                push!(tree.t_inf_time, t_next)
                                push!(tree.t_rec_time, Inf)
                                push!(tree.t_comp, species_names[dest])
                                push!(tree.t_donor_comp, nothing)
                                push!(tree.t_eids, eid)
                                tree.node_of_eid[eid] = nid
                                push!(pending_tree_inserts, (dest, nid, ι))
                            end
                            if !_is_auto_spec_inactive(spec)
                                τ_d, τ_raw, u_next, rx_next = _sample_discrete_hop_with_raw(noise, spec, eid, 1, dt, hazard_mode, dwell_rounding, t_next)
                                if isfinite(τ_d)
                                    st.ev_seq += 1
                                    push!(pending_auto_events, _AutoEvent(t_next + τ_d, st.ev_seq, eid, dest, u_next, rx_next, 1, ι, t_next, 0.0, t_next + τ_raw, st.cur_epoch))
                                elseif track_absorbing[dest]
                                    push!(absorbing_occ[dest], (eid, ι, t_next, 0.0, 1, st.cur_epoch))
                                end
                            elseif track_absorbing[dest]
                                push!(absorbing_occ[dest], (eid, ι, t_next, 0.0, 1, st.cur_epoch))
                            end
                        end
                    end
                end
            end
        end

        # 5. Commit synchronous end-of-step additions
        for ev_new in pending_auto_events
            push!(event_heap, ev_new)
        end
        if tree !== nothing
            for (dest_sp, nid, ι) in pending_tree_inserts
                _fenwick_insert!(tree.fenwick_pools[dest_sp], nid, ι)
            end
        end
        # R24-H4: Rebase any group whose cumulative Float64 pressure overflowed before inserting re-entrants
        @inbounds for g_id in 1:nG
            if !isfinite(Λ[g_id]) || (!isfinite(ΔΛ[g_id]) && isfinite(ΔΛ_val[g_id]) && ΔΛ_val[g_id] > 0.0)
                grp_rb = groups[g_id]
                _rebase_pool_group!(pools[grp_rb.class_idx], grp_rb.group_local, g_id, Λ, total_Λ, Λ_val, Λ_exp)
            end
        end
        for dest_c in pending_reentries
            eid_d = _insert_reentrant!(pools[dest_c], Λ, groups_by_class[dest_c], noise;
                                       total_Λ = total_Λ, Λ_val = Λ_val, Λ_exp = Λ_exp)
            dest_sp = pools[dest_c].src_sp
            has_k_d = _has_kernel(kernel_vec, dest_sp)
            d_inf_d = has_het_inf ? inf_dists[dest_sp] : nothing
            if d_inf_d !== nothing || has_k_d
                ι_d = d_inf_d === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf_d, eid_d, dest_sp, 1)
                driven_inf_weights[dest_sp][eid_d] = ι_d
                if d_inf_d !== nothing && !has_k_d
                    _add_u_eff_scaled!(u_eff, u_eff_exp, dest_sp, ι_d)
                end
                if has_k_d && AM !== Nothing
                    _add_active_infective!(active_inf_pool, eid_d, dest_sp, t_next, 0.0, ι_d)
                end
            end
        end

        # 5b. Drain newly committed instantaneous zero-duration exits (e.g. Dirac(0.0)) at t_next immediately
        step_events += _drain_discrete_zero_exits!(
            event_heap, t_next, tol_t_step, true,
            reactions, is_auto, driven_to_class_vec, groups_by_class,
            auto_exits_vec, inf_dists, has_het_inf, kernel_vec, active_inf_pool,
            pools, Λ, absorbing_occ, track_absorbing, tree, noise,
            u, u_counts, u_eff, driven_inf_weights,
            dt, hazard_mode, dwell_rounding,
            save_events, ev_times, ev_rxs, maxevents, st,
            u_eff_exp, total_Λ, Λ_val, Λ_exp
        )

        if st.retcode == SciMLBase.ReturnCode.MaxIters
            if step_events > 0
                st.step_idx = step_idx
                st.t = t_next
                if save_grid === nothing
                    push!(ts, t_next)
                    push!(us, copy(u))
                else
                    while st.save_cursor <= length(save_grid) && save_grid[st.save_cursor] <= t_next
                        push!(ts, save_grid[st.save_cursor])
                        push!(us, copy(u))
                        st.save_cursor += 1
                    end
                end
            end
            return false
        end
        st.step_idx = step_idx
        st.t = t_next

        # Periodic hazard rebasing runs at the same deterministic phase of every completed step
        # before any intervention pause check so pre-scheduled and dynamically scheduled reviews match (E14)
        if step_events > 0
            _maybe_rebase_discrete!(pools, plan, Λ, total_Λ, Λ_val, Λ_exp, rebase_every, st)
        end

        # Pause for any ScheduledIntervention occurring on (t_prev, t_next]
        if st.iv_cursor <= length(ivs) && ivs[st.iv_cursor].time <= t_next + tol_t_step
            return true
        end

        # Record step state
        if save_grid === nothing
            push!(ts, t_next)
            push!(us, copy(u))
        else
            while st.save_cursor <= length(save_grid) && save_grid[st.save_cursor] <= t_next
                push!(ts, save_grid[st.save_cursor])
                push!(us, copy(u))
                st.save_cursor += 1
            end
        end

        if st.retcode == SciMLBase.ReturnCode.MaxIters
            return false
        end
    end
    return false
end

function _simulate_discrete_wellmixed(report::CompilationReport,
                                      u0::Vector{Int},
                                      tspan::Tuple{Float64, Float64},
                                      alg::SellkeDiscrete;
                                      noise::AbstractSellkeNoise,
                                      saveat = nothing,
                                      save_events::Bool = false,
                                      save_transmission_tree::Bool = false,
                                      maxevents::Int = 10_000_000,
                                      initial_condition = :fresh,
                                      exit_grouping::Symbol = :role)
    sc = report.structural
    adapted = sc.adapted
    validate_initial_history(initial_condition, adapted, u0)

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

    # Partition interventions identically to SellkeHybrid:
    # pre-apply strictly pre-t0 (iv.time < t0) parameter updates before founder sampling;
    # keep iv.time == t0 in `ivs` so it executes right after founders (honoring carry_autonomous
    # and applying t == t0 StatePulses cleanly before recording initial state).
    ivs_init = isempty(alg.interventions) ? ScheduledIntervention[] :
               ScheduledIntervention[iv for iv in alg.interventions if iv.time < t0]
    ivs = isempty(alg.interventions) ? ScheduledIntervention[] :
          ScheduledIntervention[iv for iv in alg.interventions if t0 <= iv.time <= t_end]
    iv_touched_params = Set{Symbol}()
    for iv in alg.interventions
        for (psym, _) in iv.updates
            push!(iv_touched_params, psym)
        end
    end
    active_report = report
    cur_pvals = nothing
    if !isempty(ivs_init) && any(iv -> !isempty(iv.updates), ivs_init)
        cur_pvals = copy(report.param_values)
        for iv in ivs_init
            for (psym, pval) in iv.updates
                p_idx = findfirst(==(psym), adapted.parameter_names)
                p_idx === nothing && throw(ArgumentError("ScheduledIntervention parameter `:$psym` not found in system."))
                cur_pvals[adapted.parameters[p_idx]] = pval
            end
        end
        active_report = _get_cached_iv_epoch_report(report, cur_pvals, iv_touched_params)
    elseif !isempty(iv_touched_params)
        active_report = _get_cached_iv_epoch_report(report, report.param_values, iv_touched_params)
    end
    if active_report.level === :rtc || active_report.level === :unsupported
        throw(ArgumentError("SellkeDiscrete requires a `:final_size` or `:trajectory` model after applying intervention-touched parameters; got `:$(active_report.level)`."))
    end

    auto_exits_vec = _get_cached_auto_exits_vec(active_report)
    _validate_discrete_prob_auto_exits(adapted, sc, auto_exits_vec, hazard_mode)
    sus_dists, inf_dists = _get_cached_het_dists(active_report)
    has_het_inf = any(!isnothing, inf_dists)
    kernels = _get_cached_infectivity_kernels(active_report)
    kernel_vec = _kernels_to_vec(kernels, n_sp)
    plan = _get_cached_driven_plan(active_report, exit_grouping)

    active_driven = plan.active_driven
    groups = plan.groups
    groups_by_class = plan.groups_by_class
    driven_rx_list = plan.driven_rx_list
    entry_rxs = plan.entry_rxs
    species_names = adapted.species_names

    prob_info = hazard_mode === :probability ? _get_cached_discrete_prob_info(active_report, plan, exit_grouping) : nothing
    driven_h_eval = plan.driven_h_eval
    driven_het_base_eval = plan.driven_het_base_eval
    entry_eval = plan.entry_eval

    h_buf = Vector{Float64}(undef, length(driven_rx_list))
    h_exp_buf = zeros(Int, length(driven_rx_list))
    h_alt_buf = (has_het_inf || kernel_vec !== nothing) ? Vector{Float64}(undef, length(driven_rx_list)) : Float64[]
    entry_rates = Vector{Float64}(undef, length(entry_rxs))

    # State vectors
    u = copy(u0)
    u_counts = Vector{Float64}(undef, n_sp)
    u_eff = Vector{Float64}(undef, n_sp)
    u_eff_exp = zeros(Int, n_sp)
    @inbounds for i in 1:n_sp
        fv = Float64(u0[i])
        u_counts[i] = fv
        u_eff[i] = fv
    end
    if has_het_inf || kernel_vec !== nothing
        for u_idx in 1:n_sp
            if inf_dists[u_idx] !== nothing || _has_kernel(kernel_vec, u_idx)
                u_eff[u_idx] = 0.0
            end
        end
    end
    active_inf_pool = kernel_vec === nothing ? nothing : _ActiveInfectivePool()
    raw_sev = zeros(Float64, n_sp)
    het_rx_mode = copy(plan.het_rx_mode)

    # Driven class pools (force :per_agent on driven species carrying [infectivity]/@infectivity)
    nD = length(active_driven)
    nG = length(groups)
    Λ = zeros(Float64, nG)
    total_Λ = zeros(Float64, nG)
    ΔΛ = zeros(Float64, nG)
    Λ_old = zeros(Float64, nG)
    Λ_val = zeros(Float64, nG)
    Λ_exp = zeros(Int, nG)
    ΔΛ_val = zeros(Float64, nG)
    ΔΛ_exp = zeros(Int, nG)
    all_pulse_ivs = ivs
    transfer_srcs = _collect_transfer_source_species(all_pulse_ivs, adapted)
    track_absorbing = falses(n_sp)
    for r in eachindex(adapted.reactions)
        s_r = sc.reaction_sources[r]
        if s_r !== nothing
            track_absorbing[s_r] = true
        end
    end
    for ts_idx in transfer_srcs
        track_absorbing[ts_idx] = true
    end
    fpa_disc = copy(transfer_srcs)
    driven_inf_weights = [Dict{UInt64, Float64}() for _ in 1:n_sp]
    for d_sp in active_driven
        if (has_het_inf && inf_dists[d_sp] !== nothing) || _has_kernel(kernel_vec, d_sp)
            push!(fpa_disc, d_sp)
        end
    end
    pools = _init_driven_pools(active_driven, groups, groups_by_class, u0, sus_dists, noise, report.equivalence;
                               force_per_agent_species = fpa_disc,
                               struct_driven = sc.driven)
    if has_het_inf || kernel_vec !== nothing
        for c_idx in 1:nD
            d_sp = active_driven[c_idx]
            has_k_d = _has_kernel(kernel_vec, d_sp)
            d_inf_d = has_het_inf ? inf_dists[d_sp] : nothing
            (d_inf_d !== nothing || has_k_d) || continue
            nc_p = pools[c_idx].class_idx
            for ag in 1:u0[d_sp]
                eid_ag = pack_entity_id(nc_p, ag)
                ι_ag = d_inf_d === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf_d, eid_ag, d_sp, 1)
                driven_inf_weights[d_sp][eid_ag] = ι_ag
                if d_inf_d !== nothing && !has_k_d
                    _add_u_eff_scaled!(u_eff, u_eff_exp, d_sp, ι_ag)
                end
                if has_k_d
                    a_init_d = _sample_inactive_initial_age(noise, initial_condition, adapted.species_names[d_sp], ag, eid_ag)
                    _add_active_infective!(active_inf_pool, eid_ag, d_sp, t0, a_init_d, ι_ag)
                end
            end
        end
    end

    # Optional TransmissionTree tracking (allocated only when requested)
    tree = nothing
    if save_transmission_tree
        if kernel_vec !== nothing
            @warn "TransmissionTree disabled (returning `nothing`): age-of-infection @infectivity kernels are not yet supported by TransmissionTree donor attribution."
        else
            ok_lin, rx_donor_sp_raw, why = _get_cached_donor_linearity(active_report, groups, exit_grouping)
            if ok_lin
                rx_donor_sp = copy(rx_donor_sp_raw)
                in_inf_sub = _compute_infectious_subsystem(sc, auto_exits_vec, groups, entry_rxs, rx_donor_sp, plan.active_auto)
                for grp in groups
                    in_inf_sub[grp.src_sp] && continue
                    for r_idx in grp.rx_idxs
                        haskey(rx_donor_sp, r_idx) && continue
                        d_r = sc.reaction_dests[r_idx]
                        if d_r !== nothing && in_inf_sub[d_r]
                            rx_donor_sp[r_idx] = 0
                        end
                    end
                end
                fenwick_pools = Dict{Int, _FenwickPool}()
                for u_idx in plan.active_auto
                    if in_inf_sub[u_idx]
                        fenwick_pools[u_idx] = _FenwickPool(max(16, u0[u_idx] + 16))
                    end
                end
                tree = _TreeTracker(
                    rx_donor_sp, in_inf_sub, String[], fenwick_pools, Dict{UInt64, Int}(),
                    Int[], Int[], Float64[], Float64[], Symbol[], Union{Symbol, Nothing}[], UInt64[]
                )
            else
                @warn "TransmissionTree disabled (returning `nothing`): $why"
            end
        end
    end

    # Initialize autonomous founders
    struct_driven_set = Set(sc.driven)
    event_heap = BinaryMinHeap{_AutoEvent}()
    absorbing_occ = [Tuple{UInt64, Float64, Float64, Float64, Int, Int}[] for _ in 1:n_sp]
    ev_seq = 0
    founder_seq = 0
    auto_init_order = plan.active_auto
    for u_idx in auto_init_order
        spec = auto_exits_vec[u_idx]
        has_k = _has_kernel(kernel_vec, u_idx)
        if _should_skip_pruned_driven_founder(u_idx, struct_driven_set, spec, (has_het_inf && inf_dists[u_idx] !== nothing) || has_k)
            if (track_absorbing[u_idx] && (!isempty(ivs) || tree !== nothing)) ||
               (tree !== nothing && tree.in_inf_subsystem[u_idx])
                s_cls = something(findfirst(==(u_idx), sc.driven), 1)
                for occ_idx in 1:u0[u_idx]
                    eid_pd = pack_entity_id(s_cls, occ_idx)
                    if track_absorbing[u_idx] && (!isempty(ivs) || tree !== nothing)
                        push!(absorbing_occ[u_idx], (eid_pd, 1.0, t0, 0.0, 1, 1))
                    end
                    if tree !== nothing && tree.in_inf_subsystem[u_idx]
                        nid = length(tree.t_node_ids) + 1
                        push!(tree.t_node_ids, nid)
                        push!(tree.t_infector, 0)
                        push!(tree.t_inf_time, t0)
                        push!(tree.t_rec_time, Inf)
                        push!(tree.t_comp, species_names[u_idx])
                        push!(tree.t_donor_comp, nothing)
                        push!(tree.t_eids, eid_pd)
                        tree.node_of_eid[eid_pd] = nid
                        _fenwick_insert!(tree.fenwick_pools[u_idx], nid, 1.0)
                    end
                end
            end
            continue
        end
        d_inf_u = has_het_inf ? inf_dists[u_idx] : nothing
        if _is_auto_spec_inactive(spec) && d_inf_u === nothing && !has_k && !track_absorbing[u_idx] &&
           (tree === nothing || !tree.in_inf_subsystem[u_idx])
            founder_seq += u0[u_idx]
            continue
        end
        for occ_idx in 1:u0[u_idx]
            founder_seq += 1
            eid = pack_entity_id(0, founder_seq)
            d_inf = has_het_inf ? inf_dists[u_idx] : nothing
            ι = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, u_idx, 1)
            if d_inf !== nothing && !has_k
                _add_u_eff_scaled!(u_eff, u_eff_exp, u_idx, ι)
            end
            sampled_age = 0.0
            if tree !== nothing && tree.in_inf_subsystem[u_idx]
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
            if !_is_auto_spec_inactive(spec)
                τ_disc, τ_raw, d_int, rx_idx, sampled_age = _sample_discrete_initial_hop_with_age_raw(
                    noise, spec, initial_condition, species_names[u_idx], occ_idx, eid,
                    dt, hazard_mode, dwell_rounding, t0
                )
                if isfinite(τ_disc)
                    ev_seq += 1
                    push!(event_heap, _AutoEvent(t0 + τ_disc, ev_seq, eid, u_idx, d_int, rx_idx, 1, ι, t0, sampled_age, t0 + τ_raw))
                elseif track_absorbing[u_idx]
                    push!(absorbing_occ[u_idx], (eid, ι, t0, sampled_age, 1, 1))
                end
            else
                sampled_age = _sample_inactive_initial_age(noise, initial_condition, species_names[u_idx], occ_idx, eid)
                if track_absorbing[u_idx]
                    push!(absorbing_occ[u_idx], (eid, ι, t0, sampled_age, 1, 1))
                end
            end
            if has_k
                _add_active_infective!(active_inf_pool, eid, u_idx, t0, sampled_age, ι)
            end
        end
    end

    st = _DiscreteLoopState(t0, 0, ev_seq, 0, 1, 1, 0, 0, SciMLBase.ReturnCode.Success, 1)
    epoch_specs = Vector{Vector{Union{Nothing, CompiledAutonomousExit}}}([auto_exits_vec])
    epoch_times = Float64[t0]

    ev_times = save_events ? Float64[] : nothing
    ev_rxs   = save_events ? Int[]     : nothing
    outcome_w = Vector{Float64}(undef, plan.max_outcomes)

    driven_h_exprs = nothing
    entry_p_exprs = nothing
    entry_key = isempty(entry_rxs) ? nothing : Int[-r for r in entry_rxs]
    has_time_dep = !adapted.is_autonomous || any(rx -> rx.time_dependent, adapted.reactions)
    l1_arg = (active_report.level === :final_size && active_report.level1 !== nothing &&
              exit_grouping === :role && nG == nD && hazard_mode === :exp_survival &&
              kernel_vec === nothing && size(active_report.level1.B, 1) == nD &&
              active_report.level1.classes == active_driven) ? active_report.level1 : nothing

    # Helper to drain all ScheduledInterventions up to `t_cur` (used both at `t0` and after steps)
    function _apply_due_ivs!(t_cur::Float64, tol_t_cur::Float64)
        while st.iv_cursor <= length(ivs) && ivs[st.iv_cursor].time <= t_cur + tol_t_cur
            iv = ivs[st.iv_cursor]
            st.iv_cursor += 1
            if !isempty(iv.updates)
                if cur_pvals === nothing
                    cur_pvals = copy(active_report.param_values)
                end
                if driven_h_exprs === nothing
                    driven_h_exprs = Any[sc.per_capita_hazards[r] for r in driven_rx_list]
                    entry_p_exprs = Any[adapted.reactions[r].propensity_expr for r in entry_rxs]
                end
                for (psym, pval) in iv.updates
                    p_idx = findfirst(==(psym), adapted.parameter_names)
                    p_idx === nothing && throw(ArgumentError("ScheduledIntervention parameter `:$psym` not found in system."))
                    cur_pvals[adapted.parameters[p_idx]] = pval
                end
                driven_h_eval = _compile_hazard_functions(adapted, driven_h_exprs, cur_pvals; cache_key = driven_rx_list)
                entry_eval = _compile_hazard_functions(adapted, entry_p_exprs, cur_pvals; cache_key = entry_key)
                iv_rep = _get_cached_iv_epoch_report(report, cur_pvals, iv_touched_params)
                auto_exits_vec = _get_cached_auto_exits_vec(iv_rep)
                _validate_discrete_prob_auto_exits(adapted, sc, auto_exits_vec, hazard_mode)
                push!(epoch_specs, auto_exits_vec)
                push!(epoch_times, t_cur)
                st.cur_epoch = length(epoch_specs)
                sus_dists, inf_dists = _get_cached_het_dists(iv_rep)
                has_het_inf = any(!isnothing, inf_dists)
                if !isempty(pools)
                    iv_thresh_map = _compile_driven_thresholds(iv_rep)
                    for (c_idx, pc) in enumerate(pools)
                        pc.sus_dist = sus_dists[pc.src_sp]
                        if !isempty(iv_thresh_map)
                            for (gl, gid) in enumerate(groups_by_class[c_idx])
                                grp = groups[gid]
                                if length(grp.rx_idxs) == 1 && haskey(iv_thresh_map, grp.rx_idxs[1])
                                    pc.group_thresh_dists[gl] = iv_thresh_map[grp.rx_idxs[1]]
                                end
                            end
                        end
                    end
                end
                if iv.carry_autonomous && !isempty(event_heap)
                    event_heap, dropped_occ = _carry_event_heap(
                        event_heap, epoch_specs, st.cur_epoch, t_cur, noise, st.iv_cursor;
                        dt = dt, dwell_rounding = dwell_rounding, hazard_mode = hazard_mode,
                        epoch_times = epoch_times
                    )
                    for (src_u, eid_d, ι_d, t_ent_d, init_a_d, hop_d, occ_ep_d) in dropped_occ
                        if track_absorbing[src_u]
                            push!(absorbing_occ[src_u], (eid_d, ι_d, t_ent_d, init_a_d, hop_d, occ_ep_d))
                        end
                    end
                end
                _reactivate_or_carry_absorbing_occ!(
                    absorbing_occ, event_heap, epoch_specs, plan.active_auto,
                    st.cur_epoch, t_cur, iv.carry_autonomous, noise, st.iv_cursor, st;
                    dt = dt, dwell_rounding = dwell_rounding, hazard_mode = hazard_mode
                )
                iv_plan_cached = nothing
                if hazard_mode === :probability
                    iv_plan_cached = _get_cached_driven_plan(iv_rep, exit_grouping)
                    prob_info = if iv_plan_cached.driven_rx_list == driven_rx_list
                        _get_cached_discrete_prob_info(iv_rep, iv_plan_cached, exit_grouping)
                    else
                        Base.@lock _SYMBOLICS_LOCK _build_discrete_prob_info(adapted, sc, driven_rx_list, cur_pvals)
                    end
                end
                if tree !== nothing
                    ok_t_iv, rxd_iv, _ = _get_cached_donor_linearity(iv_rep, groups, exit_grouping)
                    if ok_t_iv
                        merge!(tree.rx_donor_sp, rxd_iv)
                    end
                end
                k_new = _get_cached_infectivity_kernels(iv_rep)
                kernel_vec = _kernels_to_vec(k_new, n_sp)
                if kernel_vec !== nothing && active_inf_pool === nothing
                    active_inf_pool = _ActiveInfectivePool()
                end
                if has_het_inf || kernel_vec !== nothing
                    iv_plan = iv_plan_cached !== nothing ? iv_plan_cached : _get_cached_driven_plan(iv_rep, exit_grouping)
                    if iv_plan.driven_rx_list == driven_rx_list
                        driven_het_base_eval = iv_plan.driven_het_base_eval
                        copyto!(het_rx_mode, iv_plan.het_rx_mode)
                    else
                        driven_het_base_eval, new_hrm = _compile_het_base_for_rx_list(
                            adapted, sc, driven_rx_list, cur_pvals, inf_dists, kernel_vec
                        )
                        copyto!(het_rx_mode, new_hrm)
                    end
                    if length(h_alt_buf) < length(driven_rx_list)
                        resize!(h_alt_buf, length(driven_rx_list))
                    end
                else
                    driven_het_base_eval = driven_h_eval
                    fill!(het_rx_mode, 0)
                end
                active_report = iv_rep
                l1_arg = (iv_rep.level === :final_size && iv_rep.level1 !== nothing &&
                          exit_grouping === :role && nG == nD && hazard_mode === :exp_survival &&
                          kernel_vec === nothing && size(iv_rep.level1.B, 1) == nD &&
                          iv_rep.level1.classes == active_driven) ? iv_rep.level1 : nothing
            end
            if !isempty(iv.state_pulses)
                event_heap = _apply_discrete_state_pulses!(
                    iv.state_pulses, t_cur, adapted, plan, auto_exits_vec,
                    inf_dists, has_het_inf, kernel_vec, active_inf_pool,
                    pools, Λ, event_heap, absorbing_occ, track_absorbing, tree,
                    u, u_counts, u_eff, dt, hazard_mode, dwell_rounding, noise, st,
                    driven_inf_weights, u_eff_exp, total_Λ, Λ_val, Λ_exp
                )
            end
        end
    end

    # Apply any t == t0 interventions (after founders!) and drain zero-duration exits BEFORE initial save
    horizon_outer = isfinite(t_end) ? max(0.0, t_end - t0) : dt
    tol_t0 = _discrete_time_tol(abs(t0), dt, horizon_outer)
    if st.iv_cursor <= length(ivs) && ivs[st.iv_cursor].time <= t0 + tol_t0
        _apply_due_ivs!(t0, tol_t0)
    end
    n_dr_t0 = _drain_discrete_zero_exits!(
        event_heap, t0, tol_t0, false,
        adapted.reactions, plan.is_auto, plan.driven_to_class_vec, plan.groups_by_class,
        auto_exits_vec, inf_dists, has_het_inf, kernel_vec, active_inf_pool,
        pools, Λ, absorbing_occ, track_absorbing, tree, noise,
        u, u_counts, u_eff, driven_inf_weights,
        dt, hazard_mode, dwell_rounding,
        save_events, ev_times, ev_rxs, maxevents, st,
        u_eff_exp, total_Λ, Λ_val, Λ_exp
    )
    if n_dr_t0 > 0
        _maybe_rebase_discrete!(pools, plan, Λ, total_Λ, Λ_val, Λ_exp, rebase_every, st)
    end

    # Saveat grid
    save_grid = _build_save_grid(saveat, t0, t_end)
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
    st.save_cursor = save_cursor

    # Scratch buffers for synchronous step transitions
    crossed_map = Dict{Int, Tuple{Float64, Int, Int}}()
    crossed_list = Tuple{Float64, Int, Int, Int}[]
    pending_tree_inserts = Tuple{Int, Int, Float64}[]
    pending_auto_events = _AutoEvent[]
    pending_reentries = Int[]

    while st.retcode != SciMLBase.ReturnCode.MaxIters
        paused_iv = _discrete_wellmixed_inner_loop!(
            driven_h_eval, driven_het_base_eval, entry_eval, kernel_vec, active_inf_pool,
            l1_arg, prob_info, adapted, sc, plan, auto_exits_vec, epoch_specs, inf_dists, has_het_inf, has_time_dep,
            pools, event_heap, absorbing_occ, track_absorbing, tree, noise,
            u, u_counts, u_eff, raw_sev, Λ, total_Λ, ΔΛ, Λ_old,
            h_buf, h_alt_buf, entry_rates, outcome_w,
            crossed_map, crossed_list, pending_tree_inserts, pending_auto_events, pending_reentries,
            ts, us, save_grid, save_events, ev_times, ev_rxs,
            ivs, t0, t_end, dt, hazard_mode, within_step, dwell_rounding, rebase_every, maxevents, st,
            het_rx_mode, driven_inf_weights, u_eff_exp, Λ_val, Λ_exp, ΔΛ_val, ΔΛ_exp, h_exp_buf
        )
        paused_iv || break

        t_cur = st.t
        # Apply any ScheduledIntervention occurring on (t_prev, t_cur] and drain any newly scheduled zero-duration exits
        tol_t_cur = _discrete_time_tol(max(abs(t_cur), abs(t0)), dt, horizon_outer)
        _apply_due_ivs!(t_cur, tol_t_cur)
        n_dr_iv = _drain_discrete_zero_exits!(
            event_heap, t_cur, tol_t_cur, false,
            adapted.reactions, plan.is_auto, plan.driven_to_class_vec, plan.groups_by_class,
            auto_exits_vec, inf_dists, has_het_inf, kernel_vec, active_inf_pool,
            pools, Λ, absorbing_occ, track_absorbing, tree, noise,
            u, u_counts, u_eff, driven_inf_weights,
            dt, hazard_mode, dwell_rounding,
            save_events, ev_times, ev_rxs, maxevents, st,
            u_eff_exp, total_Λ, Λ_val, Λ_exp
        )
        if n_dr_iv > 0
            _maybe_rebase_discrete!(pools, plan, Λ, total_Λ, Λ_val, Λ_exp, rebase_every, st)
        end

        # Record step state after applying end-of-step interventions and zero-duration drains
        if save_grid === nothing
            push!(ts, t_cur)
            push!(us, copy(u))
        else
            while st.save_cursor <= length(save_grid) && save_grid[st.save_cursor] <= t_cur
                push!(ts, save_grid[st.save_cursor])
                push!(us, copy(u))
                st.save_cursor += 1
            end
        end

        if st.retcode == SciMLBase.ReturnCode.MaxIters
            break
        end
        if isfinite(t_end) && t_cur >= t_end - tol_t_cur
            break
        end
    end

    # Flush any remaining saveat points on Success; on MaxIters record last valid state (st.t, u)
    if save_grid !== nothing
        if st.retcode != SciMLBase.ReturnCode.MaxIters
            while st.save_cursor <= length(save_grid)
                push!(ts, save_grid[st.save_cursor])
                push!(us, copy(u))
                st.save_cursor += 1
            end
        elseif isempty(ts) || ts[end] < st.t
            push!(ts, st.t)
            push!(us, copy(u))
        end
    end

    min_margin = Inf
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
    sev_dict = Dict{Symbol, Float64}(species_names[u_idx] => raw_sev[u_idx] for u_idx in plan.active_auto)
    ledger = save_events ? EventLedger(ev_times, ev_rxs) : nothing
    tree_out = tree !== nothing ?
        TransmissionTree(tree.t_node_ids, tree.t_infector, tree.t_inf_time, tree.t_rec_time,
                         tree.t_comp, tree.t_donor_comp, tree.t_eids, tree.tree_notes) :
        nothing

    return (t = ts, u = us, retcode = st.retcode, events = ledger, n_events = st.n_events,
            rebase_count = st.rebase_count, min_margin = min_margin,
            severity = sev_dict, final_pressure = final_Λ,
            transmission_tree = tree_out, attained_time = st.t)
end

# ---------------------------------------------------------------------------
# Discrete-Time Structured Populations: NetworkContact / SpatialKernel / MultiLayer
# ---------------------------------------------------------------------------

function _simulate_discrete_network_graph(report::CompilationReport,
                                          u0::Vector{Int},
                                          tspan::Tuple{Float64, Float64},
                                          net_init::NetworkContact,
                                          alg::SellkeDiscrete;
                                          noise::AbstractSellkeNoise,
                                          saveat = nothing,
                                          save_events::Bool = false,
                                          save_transmission_tree::Bool = false,
                                          maxevents::Int = 10_000_000,
                                          initial_condition = :fresh,
                                          β_global::Float64 = 0.0,
                                          normalize_κ::Bool = false,
                                          preconverted_local_hazards::Bool = false,
                                          local_w_exp::Int = 0,
                                          ml_source::Union{Nothing, MultiLayer} = nothing)
    sc = report.structural
    adapted = sc.adapted
    validate_initial_history(initial_condition, adapted, u0)
    sps = adapted.species_names
    net = net_init
    N = net.N
    t0, t_end = tspan
    (isfinite(t0) && t_end >= t0) ||
        throw(ArgumentError("Invalid tspan ($t0, $t_end)."))

    dt = alg.dt
    hazard_mode = alg.hazard_mode
    dwell_rounding = alg.dwell_rounding
    n_sp = length(sps)

    # Partition ScheduledInterventions & ContactInterventions identically to well-mixed SellkeDiscrete
    horizon_net = isfinite(t_end) ? max(0.0, t_end - t0) : dt
    tol_t0_net = _discrete_time_tol(abs(t0), dt, horizon_net)
    ivs_init = isempty(alg.interventions) ? ScheduledIntervention[] :
               ScheduledIntervention[iv for iv in alg.interventions if iv.time < t0]
    ivs = isempty(alg.interventions) ? ScheduledIntervention[] :
          ScheduledIntervention[iv for iv in alg.interventions if t0 <= iv.time <= t_end]
    # G17: Apply both pre-t0 and t == t0 ContactInterventions before constructing initial hazards
    civs_init = isempty(alg.contact_interventions) ? ContactIntervention[] :
                ContactIntervention[civ for civ in alg.contact_interventions if civ.time <= t0 + tol_t0_net]
    civs = isempty(alg.contact_interventions) ? ContactIntervention[] :
           ContactIntervention[civ for civ in alg.contact_interventions if t0 + tol_t0_net < civ.time <= t_end]

    # G05: Validate all scheduled parameter names, but only mark parameters touched within (-Inf, t_end]
    for iv in alg.interventions
        for (psym, _) in iv.updates
            p_idx = findfirst(==(psym), adapted.parameter_names)
            p_idx === nothing && throw(ArgumentError("ScheduledIntervention parameter `:$psym` not found in system."))
        end
    end
    iv_touched_params = Set{Symbol}()
    for iv in ivs_init
        for (psym, _) in iv.updates
            push!(iv_touched_params, psym)
        end
    end
    for iv in ivs
        for (psym, _) in iv.updates
            push!(iv_touched_params, psym)
        end
    end

    # Anchor normalized-κ baseline before pre-t0 interventions (G05: summed per donor compartment)
    base_nparams = _get_cached_network_params(report)
    base_κ_max = _compute_base_κ_max(base_nparams.rx_for_comp)
    has_param_ivs = !isempty(iv_touched_params)

    cur_pvals = has_param_ivs ? copy(report.param_values) : nothing
    if !isempty(ivs_init)
        for iv in ivs_init
            for (psym, pval) in iv.updates
                p_idx = findfirst(==(psym), adapted.parameter_names)
                cur_pvals[adapted.parameters[p_idx]] = pval
            end
        end
    end
    active_report = has_param_ivs ?
        _get_cached_iv_epoch_report(report, cur_pvals, iv_touched_params) : report

    cur_edge_scale = 1.0
    cur_β_global = β_global
    cur_layer_scales = ml_source !== nothing ? ones(Float64, length(ml_source.layers)) : Float64[]
    if !isempty(civs_init)
        layers_changed_init = false
        for civ in civs_init
            civ.edge_scale !== nothing && (cur_edge_scale = civ.edge_scale)
            civ.β_global !== nothing && (cur_β_global = civ.β_global)
            if civ.layer_scales !== nothing
                copyto!(cur_layer_scales, civ.layer_scales)
                layers_changed_init = true
            end
        end
        if layers_changed_init && ml_source !== nothing
            ml_eff = _multilayer_with_scales(ml_source, cur_layer_scales, cur_β_global)
            net, local_w_exp = _get_multilayer_net_scaled(ml_eff; prob_mode = (hazard_mode === :probability))
        end
    end

    nparams = _get_cached_network_params(active_report)
    s_sp = nparams.s_sp
    rx_for_comp = nparams.rx_for_comp
    κ_scale = 1.0
    function _compute_net_κ(np)
        rfc = np.rx_for_comp
        kv_raw = np.κ_vec
        if normalize_κ
            kv = has_param_ivs ?
                _compute_scaled_rel_κ_vec(rfc, n_sp, base_κ_max, "MultiLayer") :
                _compute_rel_κ_vec(rfc, n_sp)
            return (kv, 1.0)
        elseif hazard_mode !== :probability && any(!isfinite, kv_raw)
            max_c = 0.0
            for cands in values(rfc)
                for (_, coeff, _) in cands
                    coeff > max_c && (max_c = coeff)
                end
            end
            if max_c > 0.0
                kv = zeros(Float64, n_sp)
                for (c, cands) in rfc
                    s = 0.0
                    for (_, coeff, _) in cands
                        coeff > 0.0 && (s += coeff / max_c)
                    end
                    kv[c] = s
                end
                return (kv, max_c)
            end
        end
        return (kv_raw, 1.0)
    end
    κ_vec, κ_scale = _compute_net_κ(nparams)
    cands_by_comp = [get(rx_for_comp, ci, Tuple{Int, Float64, Union{Int, Nothing}}[]) for ci in 1:n_sp]
    is_auto = nparams.is_auto
    auto_exits_vec = _get_cached_auto_exits_vec(active_report)
    _validate_discrete_prob_auto_exits(adapted, sc, auto_exits_vec, hazard_mode)
    sus_dists, inf_dists = _get_cached_het_dists(active_report)
    node_comp = _select_initial_infected_nodes(N, u0, s_sp, sc.autonomous, alg.initial_infected,
                                               sc.counter_indices)
    # G07: Include schedule-relevant progression & zero-baseline donor pathways in infectious subsystem
    in_inf_sub = _compute_network_inf_subsystem(sc, auto_exits_vec, nparams.κ_by_comp;
                                                active_rxs = has_param_ivs ? active_report.active_reactions : nothing,
                                                include_zero_donors = has_param_ivs)

    has_glob = (cur_β_global > 0.0) || any(civ -> civ.β_global !== nothing && civ.β_global > 0.0, civs)
    function _compute_glob_base(bg::Float64)
        if bg <= 0.0
            return (0.0, 0, false)
        elseif hazard_mode === :probability
            mβ, eβ = frexp(bg)
            mN, eN = frexp(Float64(N))
            wg_v, wg_e = _lr_me_norm(mβ / mN, eβ - eN)
            (wg_v >= 0.0 && !_lr_me_gt(wg_v, wg_e, 1.0, 0)) ||
                throw(DomainError(_lr_me_to_f64(wg_v, wg_e), "SellkeDiscrete(hazard_mode=:probability): global per-contact probability must lie in [0, 1]; got $(_lr_me_to_f64(wg_v, wg_e))."))
            w_glob = _lr_me_to_f64(wg_v, wg_e)
            if w_glob == 1.0
                return (Inf, 0, true)
            elseif w_glob > 0.0
                hv_p, he_p = _lr_me_norm(-log1p(-w_glob), 0)
                return (hv_p, he_p, false)
            else
                return (wg_v, wg_e, false)
            end
        else
            mβ, eβ = frexp(bg)
            mN, eN = frexp(Float64(N))
            wg_v, wg_e = _lr_me_norm(mβ / mN, eβ - eN)
            return (wg_v, wg_e, false)
        end
    end
    h_glob_base_v, h_glob_base_e, h_glob_base_is_inf = _compute_glob_base(cur_β_global)
    λ_glob_tot_ref = Ref(0.0)
    λ_glob_v_ref = Ref(0.0)
    λ_glob_e_ref = Ref(0)
    λ_glob_peak_v_ref = Ref(0.0)
    λ_glob_peak_e_ref = Ref(0)
    inf_glob_count_ref = Ref(0)
    inf_glob_inf_count_ref = Ref(0)
    glob_ov_count_ref = Ref(0)
    glob_fenwick = has_glob ? _FenwickPool(max(16, min(N, 256))) : nothing
    glob_donor_w_v = has_glob ? zeros(Float64, N) : Float64[]
    glob_donor_w_e = has_glob ? zeros(Int, N) : Int[]
    glob_donor_ov = has_glob ? falses(N) : falses(0)
    glob_inf_nodes = Int[]
    glob_inf_pos = has_glob ? zeros(Int, N) : Int[]

    @inline function _glob_donor_add!(j::Int, hv::Float64, he::Int)
        if isinf(hv)
            if glob_inf_pos[j] == 0
                push!(glob_inf_nodes, j)
                glob_inf_pos[j] = length(glob_inf_nodes)
                inf_glob_inf_count_ref[] += 1
                inf_glob_count_ref[] += 1
            end
        elseif hv > 0.0
            glob_donor_w_v[j] = hv
            glob_donor_w_e[j] = he
            hg_f = _lr_me_to_f64(hv, he)
            if isfinite(hg_f) && hg_f > 0.0
                _fenwick_insert!(glob_fenwick::_FenwickPool, j, hg_f)
                glob_donor_ov[j] = false
            else
                glob_donor_ov[j] = true
                glob_ov_count_ref[] += 1
            end
            tv, te = _lr_me_add(λ_glob_v_ref[], λ_glob_e_ref[], hv, he)
            λ_glob_v_ref[] = tv; λ_glob_e_ref[] = te
            if _lr_me_gt(tv, te, λ_glob_peak_v_ref[], λ_glob_peak_e_ref[])
                λ_glob_peak_v_ref[] = tv; λ_glob_peak_e_ref[] = te
            end
            λ_glob_tot_ref[] = _lr_me_to_f64(tv, te)
            inf_glob_count_ref[] += 1
        end
    end

    @inline function _glob_donor_remove!(j::Int, hv_old::Float64, he_old::Int)
        if isinf(hv_old)
            pos = glob_inf_pos[j]
            if pos > 0
                last_j = glob_inf_nodes[end]
                if pos != length(glob_inf_nodes)
                    glob_inf_nodes[pos] = last_j
                    glob_inf_pos[last_j] = pos
                end
                pop!(glob_inf_nodes)
                glob_inf_pos[j] = 0
                inf_glob_inf_count_ref[] = max(0, inf_glob_inf_count_ref[] - 1)
                inf_glob_count_ref[] = max(0, inf_glob_count_ref[] - 1)
            end
        elseif hv_old > 0.0
            if glob_donor_ov[j]
                glob_donor_ov[j] = false
                glob_ov_count_ref[] = max(0, glob_ov_count_ref[] - 1)
            else
                _fenwick_remove!(glob_fenwick::_FenwickPool, j)
            end
            glob_donor_w_v[j] = 0.0
            glob_donor_w_e[j] = 0
            c_new = max(0, inf_glob_count_ref[] - 1)
            inf_glob_count_ref[] = c_new
            if c_new == 0
                λ_glob_v_ref[] = 0.0; λ_glob_e_ref[] = 0
                λ_glob_peak_v_ref[] = 0.0; λ_glob_peak_e_ref[] = 0
                λ_glob_tot_ref[] = 0.0
            else
                tv, te = _lr_me_sub_nonneg(λ_glob_v_ref[], λ_glob_e_ref[], hv_old, he_old)
                if _lr_me_small_ratio(tv, te, λ_glob_peak_v_ref[], λ_glob_peak_e_ref[])
                    tv = 0.0; te = 0
                    @inbounds for k_g in 1:N
                        wv_k = glob_donor_w_v[k_g]
                        wv_k > 0.0 && ((tv, te) = _lr_me_add(tv, te, wv_k, glob_donor_w_e[k_g]))
                    end
                    λ_glob_peak_v_ref[] = tv; λ_glob_peak_e_ref[] = te
                end
                λ_glob_v_ref[] = tv; λ_glob_e_ref[] = te
                λ_glob_tot_ref[] = _lr_me_to_f64(tv, te)
            end
        end
    end

    # Per-node Sellke thresholds & incoming step hazards (R24-H10: retain raw (e, α) and mantissa-exponent A)
    Q = Vector{Float64}(undef, N)
    A = zeros(Float64, N)
    A_val = zeros(Float64, N)
    A_exp = zeros(Int, N)
    node_α = ones(Float64, N)
    node_e = ones(Float64, N)
    A_glob_base_v = zeros(Float64, N)
    A_glob_base_e = zeros(Int, N)
    λ_in = zeros(Float64, N)
    λ_in_v = zeros(Float64, N)
    λ_in_e = zeros(Int, N)
    λ_in_peak_v = zeros(Float64, N)
    λ_in_peak_e = zeros(Int, N)
    inf_edge_cnt = zeros(Int, N)
    inf_nb_count = zeros(Int, N)
    node_ι = ones(Float64, N)
    node_eid = Vector{UInt64}(undef, N)
    reentry_count = zeros(Int, N)
    d_sus = sus_dists[s_sp]
    for i in 1:N
        α = d_sus === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_SUS, d_sus, 1, 0, i)
        e = draw_exp(noise, LANE_Q_IND, 1, 0, i)
        node_α[i] = α
        node_e[i] = e
        Q[i] = _safe_q_threshold(e, α)
        node_eid[i] = pack_entity_id(0, i)
    end

    @inline function edge_step_hazard_me(c_sp::Int, w_raw::Float64, ι::Float64)::Tuple{Float64, Int}
        κ_c = c_sp > 0 ? κ_vec[c_sp] : 0.0
        w = cur_edge_scale == 1.0 ? w_raw : (w_raw * cur_edge_scale)
        (κ_c <= 0.0 || w <= 0.0 || ι <= 0.0) && return (0.0, 0)
        if hazard_mode === :probability
            if preconverted_local_hazards
                isinf(w) && return (Inf, 0)
                ev, ee = _lr_me_mul(κ_c, 0, ι, 0)
                return _lr_me_mul(ev, ee, w, local_w_exp)
            else
                cands = cands_by_comp[c_sp]
                if length(cands) == 1
                    pv, pe = _lr_me_mul(cands[1][2], 0, w, local_w_exp)
                    if pv == 0.0
                        return (0.0, 0)
                    elseif pv > 0.0 && isfinite(pv) && pe < -100
                        return _lr_me_mul(ι, 0, pv, pe)
                    else
                        p_base = _lr_me_to_f64(pv, pe)
                        (0.0 <= p_base <= 1.0) ||
                            throw(DomainError(p_base, "SellkeDiscrete(hazard_mode=:probability): edge transmission probability must lie in [0, 1]; got $p_base."))
                        p_base == 1.0 && return (Inf, 0)
                        return _lr_me_mul(ι, 0, -log1p(-p_base), 0)
                    end
                end
                hv, he = 0.0, 0
                has_one = false
                @inbounds for (_, coeff_r, _) in cands
                    pv, pe = _lr_me_mul(coeff_r, 0, w, local_w_exp)
                    if pv == 0.0
                        continue
                    elseif pv > 0.0 && isfinite(pv) && pe < -100
                        if !has_one
                            hv, he = _lr_me_add(hv, he, pv, pe)
                        end
                    else
                        p_r = _lr_me_to_f64(pv, pe)
                        (0.0 <= p_r <= 1.0) ||
                            throw(DomainError(p_r, "SellkeDiscrete(hazard_mode=:probability): edge transmission probability must lie in [0, 1]; got $p_r."))
                        if p_r == 1.0
                            has_one = true
                        elseif p_r > 0.0 && !has_one
                            hv, he = _lr_me_add(hv, he, -log1p(-p_r), 0)
                        end
                    end
                end
                return has_one ? (Inf, 0) : _lr_me_mul(ι, 0, hv, he)
            end
        else
            ev, ee = _lr_me_mul(κ_c, 0, w, local_w_exp)
            return _lr_me_mul(ev, ee, ι, 0)
        end
    end

    @inline function _recompute_disc_λ_in!(nb::Int, exclude_j::Int)
        sv, se = 0.0, 0
        icnt = 0
        cnt = 0
        @inbounds for (src_nb, w_nb) in net.in_neighbors[nb]
            src_nb == exclude_j && continue
            cs = node_comp[src_nb]
            if cs > 0 && κ_vec[cs] > 0.0
                hv, he = edge_step_hazard_me(cs, w_nb, node_ι[src_nb])
                if isinf(hv)
                    icnt += 1
                    cnt += 1
                elseif hv > 0.0
                    sv, se = _lr_me_add(sv, se, hv, he)
                    cnt += 1
                end
            end
        end
        λ_in_v[nb] = sv; λ_in_e[nb] = se
        λ_in_peak_v[nb] = sv; λ_in_peak_e[nb] = se
        inf_edge_cnt[nb] = icnt
        inf_nb_count[nb] = cnt
        λ_in[nb] = icnt > 0 ? Inf : _lr_me_to_f64(sv, se)
        return nothing
    end

    @inline function _add_disc_λ_in!(nb::Int, hv::Float64, he::Int)
        if isinf(hv)
            inf_edge_cnt[nb] += 1
            inf_nb_count[nb] += 1
            λ_in[nb] = Inf
        elseif hv > 0.0
            lv, le = _lr_me_add(λ_in_v[nb], λ_in_e[nb], hv, he)
            λ_in_v[nb] = lv; λ_in_e[nb] = le
            if _lr_me_gt(lv, le, λ_in_peak_v[nb], λ_in_peak_e[nb])
                λ_in_peak_v[nb] = lv; λ_in_peak_e[nb] = le
            end
            inf_nb_count[nb] += 1
            λ_in[nb] = inf_edge_cnt[nb] > 0 ? Inf : _lr_me_to_f64(lv, le)
        end
        return nothing
    end

    @inline function _sub_disc_λ_in!(nb::Int, hv::Float64, he::Int, exclude_j::Int)
        if isinf(hv)
            inf_edge_cnt[nb] = max(0, inf_edge_cnt[nb] - 1)
            inf_nb_count[nb] = max(0, inf_nb_count[nb] - 1)
            if inf_nb_count[nb] == 0
                λ_in_v[nb] = 0.0; λ_in_e[nb] = 0
                λ_in_peak_v[nb] = 0.0; λ_in_peak_e[nb] = 0
                λ_in[nb] = 0.0
            else
                λ_in[nb] = inf_edge_cnt[nb] > 0 ? Inf : _lr_me_to_f64(λ_in_v[nb], λ_in_e[nb])
            end
        elseif hv > 0.0
            inf_nb_count[nb] = max(0, inf_nb_count[nb] - 1)
            if inf_nb_count[nb] == 0
                λ_in_v[nb] = 0.0; λ_in_e[nb] = 0
                λ_in_peak_v[nb] = 0.0; λ_in_peak_e[nb] = 0
                inf_edge_cnt[nb] = 0
                λ_in[nb] = 0.0
            else
                lv, le = _lr_me_sub_nonneg(λ_in_v[nb], λ_in_e[nb], hv, he)
                if _lr_me_small_ratio(lv, le, λ_in_peak_v[nb], λ_in_peak_e[nb])
                    _recompute_disc_λ_in!(nb, exclude_j)
                else
                    λ_in_v[nb] = lv; λ_in_e[nb] = le
                    λ_in[nb] = inf_edge_cnt[nb] > 0 ? Inf : _lr_me_to_f64(lv, le)
                end
            end
        end
        return nothing
    end

    @inline function _pick_net_cand(cands::Vector{Tuple{Int, Float64, Union{Int, Nothing}}},
                                    donor_w_raw::Float64, eid::UInt64)
        donor_w = cur_edge_scale == 1.0 ? donor_w_raw : (donor_w_raw * cur_edge_scale)
        if hazard_mode === :probability && !preconverted_local_hazards &&
           length(cands) > 1 && isfinite(donor_w) && donor_w > 0.0
            n_ones = 0
            h_tot = 0.0
            @inbounds for (_, coeff_r, _) in cands
                p_r = coeff_r * donor_w
                (0.0 <= p_r <= 1.0) ||
                    throw(DomainError(p_r, "SellkeDiscrete(hazard_mode=:probability): edge transmission probability must lie in [0, 1]; got $p_r."))
                if p_r == 1.0
                    n_ones += 1
                elseif p_r > 0.0
                    h_tot += -log1p(-p_r)
                end
            end
            if n_ones > 0
                pick_k = min(n_ones, floor(Int, draw_uniform(noise, LANE_BRANCH, eid, 1, 1) * n_ones) + 1)
                seen = 0
                @inbounds for cand in cands
                    if cand[2] * donor_w == 1.0
                        seen += 1
                        seen == pick_k && return cand
                    end
                end
            end
            if h_tot > 0.0
                u_p = draw_uniform(noise, LANE_BRANCH, eid, 1, 1) * h_tot
                acc = 0.0
                @inbounds for cand in cands
                    p_r = cand[2] * donor_w
                    p_r > 0.0 || continue
                    acc += -log1p(-p_r)
                    u_p <= acc && return cand
                end
                return cands[end]
            end
        end
        return _draw_weighted_cand(noise, cands, eid, 1, 1)
    end

    @inline function glob_step_hazard_me(κ_c::Float64, ι::Float64)::Tuple{Float64, Int}
        (κ_c <= 0.0 || (!h_glob_base_is_inf && h_glob_base_v <= 0.0) || ι <= 0.0) && return (0.0, 0)
        h_glob_base_is_inf && return (Inf, 0)
        kv, ke = _lr_me_mul(κ_c, 0, ι, 0)
        return _lr_me_mul(kv, ke, h_glob_base_v, h_glob_base_e)
    end

    @inline function _sample_glob_donor_me(u_g::Float64, gv::Float64, ge::Int)::Int
        if glob_ov_count_ref[] == 0
            return _fenwick_sample(glob_fenwick::_FenwickPool, u_g)
        end
        target = u_g * gv
        acc = 0.0
        last_j = 0
        @inbounds for k_g in 1:N
            wv = glob_donor_w_v[k_g]
            wv > 0.0 || continue
            last_j = k_g
            acc += ldexp(wv, glob_donor_w_e[k_g] - ge)
            target <= acc && return k_g
        end
        return last_j
    end

    # Track currently exposed susceptibles (λ_in[i] > 0) for O(|exposed|) local steps,
    # plus an O(log N) global-exposure threshold heap when `has_glob` is active (eliminates O(N) per-step scans!)
    in_exposed = falses(N)
    exposed_nodes = Int[]
    A_glob = 0.0
    A_glob_v_ref = Ref(0.0)
    A_glob_e_ref = Ref(0)
    glob_heap = has_glob ? MutableBinaryMinHeap{Float64}() : nothing
    ov_glob_heap = has_glob ? MutableBinaryMinHeap{Float64}() : nothing

    @inline function _net_ov_glob_key(i::Int)::Float64
        (node_α[i] > 0.0 && isfinite(node_e[i])) || return Inf
        acc_loc = A_val[i] > 0.0 ? _fs_safe_prod3_exp(node_α[i], A_val[i], 1.0, A_exp[i]) : 0.0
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

    @inline function _net_disc_reached(i::Int, force_inf::Bool)::Bool
        if force_inf
            return isfinite(Q[i]) || (node_α[i] > 0.0 && isfinite(node_e[i]))
        end
        q_underflowed = (Q[i] == 0.0 && node_e[i] > 0.0 && isfinite(node_α[i]))
        if !q_underflowed && isfinite(Q[i]) && isfinite(A[i]) && (!has_glob || isfinite(A_glob))
            return (has_glob ? A_glob : 0.0) + A[i] >= Q[i]
        elseif node_α[i] > 0.0 && isfinite(node_e[i])
            dgv, dge = has_glob ? _lr_me_sub_nonneg(A_glob_v_ref[], A_glob_e_ref[], A_glob_base_v[i], A_glob_base_e[i]) : (0.0, 0)
            dtv, dte = _lr_me_add(dgv, dge, A_val[i], A_exp[i])
            return _fs_pressure_reaches_het(dtv, dte, node_α[i], node_e[i])
        end
        return false
    end

    @inline function _net_set_reentrant!(j::Int)
        reentry_count[j] += 1
        α = d_sus === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_SUS, d_sus, 1, reentry_count[j], j)
        e = draw_exp(noise, LANE_REENTRY, 1, reentry_count[j], j)
        node_α[j] = α
        node_e[j] = e
        Q[j] = _safe_q_threshold(e, α)
        A[j] = has_glob ? -A_glob : 0.0
        A_val[j] = 0.0; A_exp[j] = 0
        A_glob_base_v[j] = A_glob_v_ref[]; A_glob_base_e[j] = A_glob_e_ref[]
        if has_glob
            gh = glob_heap::MutableBinaryMinHeap{Float64}
            ogh = ov_glob_heap::MutableBinaryMinHeap{Float64}
            if isfinite(Q[j]) && isfinite(A[j]) && isfinite(Q[j] - A[j])
                update!(gh, j, Q[j] - A[j])
                update!(ogh, j, Inf)
            elseif α > 0.0 && isfinite(e)
                update!(gh, j, Inf)
                update!(ogh, j, _net_ov_glob_key(j))
            else
                update!(gh, j, Inf)
                update!(ogh, j, Inf)
            end
        end
    end

    if has_glob
        gh = glob_heap::MutableBinaryMinHeap{Float64}
        ogh = ov_glob_heap::MutableBinaryMinHeap{Float64}
        for i in 1:N
            if node_comp[i] == s_sp
                if isfinite(Q[i])
                    push!(gh, Q[i])
                    push!(ogh, Inf)
                elseif node_α[i] > 0.0 && isfinite(node_e[i])
                    push!(gh, Inf)
                    push!(ogh, _net_ov_glob_key(i))
                else
                    push!(gh, Inf)
                    push!(ogh, Inf)
                end
            else
                push!(gh, Inf)
                push!(ogh, Inf)
            end
        end
    end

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
    ev_seq_ref = Ref(0)
    node_enter_time = fill(t0, N)
    node_init_age = zeros(Float64, N)
    node_hop_step = ones(Int, N)
    node_spec_epoch = ones(Int, N)
    absorbing_occ = [Tuple{UInt64, Float64, Float64, Float64, Int, Int}[] for _ in 1:n_sp]
    epoch_specs = Vector{Vector{Union{Nothing, CompiledAutonomousExit}}}([auto_exits_vec])
    epoch_times = Float64[t0]
    cur_epoch = 1
    iv_cursor = 1
    civ_cursor = 1
    has_t0_param_iv = iv_cursor <= length(ivs) && ivs[iv_cursor].time <= t0 + tol_t0_net
    occ_of_node = _founder_occ_order(N, node_comp, s_sp, alg.initial_infected)
    for j in 1:N
        c = node_comp[j]
        c == s_sp && continue
        eid = pack_entity_id(0, j)
        node_eid[j] = eid
        d_inf = inf_dists[c]
        ι = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, c, 1)
        node_ι[j] = ι
        if !has_t0_param_iv
            κ_c = κ_vec[c]
            if κ_c > 0.0
                if has_glob
                    hgv, hge = glob_step_hazard_me(κ_c, ι)
                    _glob_donor_add!(j, hgv, hge)
                end
                for (i, w) in net.out_neighbors[j]
                    if node_comp[i] == s_sp
                        hv, he = edge_step_hazard_me(c, w, ι)
                        if hv > 0.0
                            _add_disc_λ_in!(i, hv, he)
                            if !in_exposed[i]
                                in_exposed[i] = true
                                push!(exposed_nodes, i)
                            end
                        end
                    end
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
            τ_disc, τ_raw, d_int, rx_idx, sampled_age = _sample_discrete_initial_hop_with_age_raw(
                noise, spec, initial_condition, sps[c], occ, eid,
                dt, hazard_mode, dwell_rounding, t0
            )
            node_enter_time[j] = t0
            node_init_age[j] = sampled_age
            node_hop_step[j] = 1
            node_spec_epoch[j] = cur_epoch
            if isfinite(τ_disc)
                ev_seq += 1
                push!(event_heap, _NetAutoEvent(t0 + τ_disc, ev_seq, j, c, d_int, rx_idx, 1, ι, t0 + τ_raw, t0))
            elseif has_param_ivs
                push!(absorbing_occ[c], (eid, ι, t0, sampled_age, 1, cur_epoch))
            end
        elseif has_param_ivs && is_auto[c]
            node_enter_time[j] = t0
            node_init_age[j] = 0.0
            node_hop_step[j] = 1
            node_spec_epoch[j] = cur_epoch
            push!(absorbing_occ[c], (eid, ι, t0, 0.0, 1, cur_epoch))
        end
    end

    function _rebuild_net_hazards!()
        _validate_net_prob_bounds(net, cands_by_comp, cur_edge_scale, local_w_exp,
                                  preconverted_local_hazards, hazard_mode)
        fill!(λ_in, 0.0); fill!(λ_in_v, 0.0); fill!(λ_in_e, 0)
        fill!(λ_in_peak_v, 0.0); fill!(λ_in_peak_e, 0)
        fill!(inf_edge_cnt, 0); fill!(inf_nb_count, 0)
        fill!(in_exposed, false); empty!(exposed_nodes)
        if has_glob
            gf = glob_fenwick::_FenwickPool
            @inbounds for j_g in 1:N
                if glob_donor_w_v[j_g] > 0.0 && !glob_donor_ov[j_g]
                    _fenwick_remove!(gf, j_g)
                end
            end
            fill!(glob_donor_w_v, 0.0); fill!(glob_donor_w_e, 0)
            fill!(glob_donor_ov, false)
            empty!(glob_inf_nodes); fill!(glob_inf_pos, 0)
            λ_glob_tot_ref[] = 0.0; λ_glob_v_ref[] = 0.0; λ_glob_e_ref[] = 0
            λ_glob_peak_v_ref[] = 0.0; λ_glob_peak_e_ref[] = 0
            inf_glob_count_ref[] = 0; inf_glob_inf_count_ref[] = 0; glob_ov_count_ref[] = 0
        end
        for j in 1:N
            c = node_comp[j]
            (c > 0 && c != s_sp) || continue
            κ_c = κ_vec[c]
            κ_c > 0.0 || continue
            ι = node_ι[j]
            if has_glob
                hgv, hge = glob_step_hazard_me(κ_c, ι)
                _glob_donor_add!(j, hgv, hge)
            end
            for (nb, w) in net.out_neighbors[j]
                node_comp[nb] == s_sp || continue
                hv, he = edge_step_hazard_me(c, w, ι)
                if hv > 0.0
                    _add_disc_λ_in!(nb, hv, he)
                    if !in_exposed[nb]
                        in_exposed[nb] = true
                        push!(exposed_nodes, nb)
                    end
                end
            end
        end
        return nothing
    end

    function _apply_net_due_ivs!(t_cur::Float64, tol_t_cur::Float64)
        changed_any = false
        while iv_cursor <= length(ivs) && ivs[iv_cursor].time <= t_cur + tol_t_cur
            iv = ivs[iv_cursor]
            iv_cursor += 1
            if !isempty(iv.updates)
                if cur_pvals === nothing
                    cur_pvals = copy(active_report.param_values)
                end
                for (psym, pval) in iv.updates
                    p_idx = findfirst(==(psym), adapted.parameter_names)
                    p_idx === nothing && throw(ArgumentError("ScheduledIntervention parameter `:$psym` not found in system."))
                    cur_pvals[adapted.parameters[p_idx]] = pval
                end
                iv_rep = _get_cached_iv_epoch_report(report, cur_pvals, iv_touched_params)
                nparams_iv = _get_cached_network_params(iv_rep)
                rx_for_comp = nparams_iv.rx_for_comp
                κ_vec, κ_scale = _compute_net_κ(nparams_iv)
                cands_by_comp = [get(rx_for_comp, ci, Tuple{Int, Float64, Union{Int, Nothing}}[]) for ci in 1:n_sp]
                auto_exits_vec = _get_cached_auto_exits_vec(iv_rep)
                _validate_discrete_prob_auto_exits(adapted, sc, auto_exits_vec, hazard_mode)
                sus_dists, inf_dists = _get_cached_het_dists(iv_rep)
                d_sus = sus_dists[s_sp]
                push!(epoch_specs, auto_exits_vec)
                push!(epoch_times, t_cur)
                cur_epoch = length(epoch_specs)
                ev_seq_ref[] = ev_seq
                _carry_net_event_heap!(
                    event_heap, absorbing_occ, sc.autonomous, node_eid, node_comp, node_ι,
                    node_enter_time, node_init_age, node_hop_step, node_spec_epoch,
                    epoch_specs, cur_epoch, t_cur, iv.carry_autonomous, noise, iv_cursor, ev_seq_ref;
                    dt = dt, dwell_rounding = dwell_rounding, hazard_mode = hazard_mode,
                    epoch_times = epoch_times
                )
                ev_seq = ev_seq_ref[]
                active_report = iv_rep
                changed_any = true
            end
        end
        layers_changed = false
        while civ_cursor <= length(civs) && civs[civ_cursor].time <= t_cur + tol_t_cur
            civ = civs[civ_cursor]
            civ_cursor += 1
            if civ.edge_scale !== nothing
                cur_edge_scale = civ.edge_scale
                changed_any = true
            end
            if civ.β_global !== nothing
                cur_β_global = civ.β_global
                h_glob_base_v, h_glob_base_e, h_glob_base_is_inf = _compute_glob_base(cur_β_global)
                changed_any = true
            end
            if civ.layer_scales !== nothing
                copyto!(cur_layer_scales, civ.layer_scales)
                layers_changed = true
                changed_any = true
            end
        end
        if layers_changed && ml_source !== nothing
            ml_eff = _multilayer_with_scales(ml_source, cur_layer_scales, cur_β_global)
            net, local_w_exp = _get_multilayer_net_scaled(ml_eff; prob_mode = (hazard_mode === :probability))
        end
        changed_any && _rebuild_net_hazards!()
        return changed_any
    end

    u = copy(u0)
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

    function _drain_net_due!(t_cur::Float64)
        zero_hops_n = Dict{Int, Int}()
        while !isempty(event_heap) && first(event_heap).time <= t_cur
            if n_events >= maxevents
                retcode = SciMLBase.ReturnCode.MaxIters
                break
            end
            ev = pop!(event_heap)
            j = ev.node
            zh = get(zero_hops_n, j, 0) + 1
            zh > 10_000 && error("SellkeDiscrete(Network): per-entity zero-duration exit cascade exceeded 10,000 consecutive hops at t=$t_cur.")
            zero_hops_n[j] = zh
            fired_rx = ev.rx_idx
            _checked_apply_net!(u, adapted.reactions[fired_rx].net)
            n_events += 1
            if save_events
                push!(ev_times::Vector{Float64}, t_cur)
                push!(ev_rxs::Vector{Int}, fired_rx)
            end
            κ_old = κ_vec[ev.src_u]
            dest = ev.dest_v
            if dest == 0
                node_comp[j] = 0
                if save_transmission_tree && active_tree_nid[j] > 0
                    t_rec_time[active_tree_nid[j]] = t_cur
                    active_tree_nid[j] = 0
                end
            elseif dest == s_sp
                if save_transmission_tree && active_tree_nid[j] > 0
                    t_rec_time[active_tree_nid[j]] = t_cur
                    active_tree_nid[j] = 0
                end
                node_comp[j] = s_sp
                _net_set_reentrant!(j)
            else
                node_comp[j] = dest
                eid = node_eid[j]
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                node_ι[j] = ι_new
                spec = auto_exits_vec[dest]
                if save_transmission_tree && active_tree_nid[j] > 0 && !in_inf_sub[dest]
                    t_rec_time[active_tree_nid[j]] = t_cur
                    active_tree_nid[j] = 0
                end
                if spec !== nothing && spec.policy !== :absorbing
                    next_hop = ev.hop_step + 1
                    τ_d, τ_raw, u_next, rx_next = _sample_discrete_hop_with_raw(noise, spec, eid, next_hop, dt, hazard_mode, dwell_rounding, t_cur)
                    node_enter_time[j] = t_cur
                    node_init_age[j] = 0.0
                    node_hop_step[j] = next_hop
                    node_spec_epoch[j] = cur_epoch
                    if isfinite(τ_d)
                        ev_seq += 1
                        push!(event_heap, _NetAutoEvent(t_cur + τ_d, ev_seq, j, dest, u_next, rx_next, next_hop, ι_new, t_cur + τ_raw, t_cur))
                    elseif has_param_ivs
                        push!(absorbing_occ[dest], (eid, ι_new, t_cur, 0.0, next_hop, cur_epoch))
                    end
                elseif has_param_ivs && is_auto[dest]
                    node_enter_time[j] = t_cur
                    node_init_age[j] = 0.0
                    node_hop_step[j] = ev.hop_step + 1
                    node_spec_epoch[j] = cur_epoch
                    push!(absorbing_occ[dest], (eid, ι_new, t_cur, 0.0, ev.hop_step + 1, cur_epoch))
                end
            end
            if κ_old > 0.0
                if has_glob
                    hgv_o, hge_o = glob_step_hazard_me(κ_old, ev.infectivity)
                    _glob_donor_remove!(j, hgv_o, hge_o)
                end
                for (nb, w) in net.out_neighbors[j]
                    node_comp[nb] == s_sp || continue
                    hv_old, he_old = edge_step_hazard_me(ev.src_u, w, ev.infectivity)
                    _sub_disc_λ_in!(nb, hv_old, he_old, j)
                end
            end
            if dest != 0 && dest != s_sp && κ_vec[dest] > 0.0
                κ_new = κ_vec[dest]
                ι_j = node_ι[j]
                if has_glob
                    hgv_n, hge_n = glob_step_hazard_me(κ_new, ι_j)
                    _glob_donor_add!(j, hgv_n, hge_n)
                end
                for (nb, w) in net.out_neighbors[j]
                    node_comp[nb] == s_sp || continue
                    hv_new, he_new = edge_step_hazard_me(dest, w, ι_j)
                    if hv_new > 0.0
                        _add_disc_λ_in!(nb, hv_new, he_new)
                        if !in_exposed[nb]
                            in_exposed[nb] = true
                            push!(exposed_nodes, nb)
                        end
                    end
                end
            end
            if dest == s_sp
                _recompute_disc_λ_in!(j, 0)
                if (λ_in_v[j] > 0.0 || inf_edge_cnt[j] > 0) && !in_exposed[j]
                    in_exposed[j] = true
                    push!(exposed_nodes, j)
                end
            end
        end
    end

    # Apply any t == t0 interventions (after founders!) and validate initial probability bounds (G17)
    if has_t0_param_iv
        _apply_net_due_ivs!(t0, tol_t0_net)
    else
        _validate_net_prob_bounds(net, cands_by_comp, cur_edge_scale, local_w_exp,
                                  preconverted_local_hazards, hazard_mode)
    end
    _drain_net_due!(t0)

    save_grid = _build_save_grid(saveat, t0, t_end)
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

    step_range_net = _build_discrete_step_range(t0, dt, t_end)
    while retcode == SciMLBase.ReturnCode.Success && t < t_end - _discrete_time_tol(max(abs(t), abs(t0)), dt, horizon_net)
        # 0. Drain any instantaneous (zero-duration) autonomous exits already due at t before evaluating hazards
        _drain_net_due!(t)
        retcode == SciMLBase.ReturnCode.MaxIters && break

        if !isfinite(t_end)
            if isempty(event_heap) && iv_cursor > length(ivs) && civ_cursor > length(civs)
                if u[s_sp] == 0
                    break
                end
                can_local = any(i -> node_comp[i] == s_sp && (λ_in_v[i] > 0.0 || inf_edge_cnt[i] > 0) &&
                                     (isfinite(Q[i]) || (node_α[i] > 0.0 && isfinite(node_e[i]))), exposed_nodes)
                can_global = has_glob && inf_glob_count_ref[] > 0 &&
                             ((!isempty(glob_heap::MutableBinaryMinHeap{Float64}) &&
                               isfinite(first(glob_heap::MutableBinaryMinHeap{Float64}))) ||
                              (!isempty(ov_glob_heap::MutableBinaryMinHeap{Float64}) &&
                               isfinite(first(ov_glob_heap::MutableBinaryMinHeap{Float64}))))
                if !can_local && !can_global
                    break
                end
            end
            if step_idx >= maxevents
                retcode = SciMLBase.ReturnCode.MaxIters
                break
            end
        end
        n_events_step_start_net = n_events
        step_idx += 1
        step_dt = isfinite(t_end) ? min(dt, t_end - t) : dt
        t_next = _discrete_step_time(step_range_net, t0, dt, step_idx, t_end)
        if t_next <= t
            throw(DomainError(dt, "SellkeDiscrete time step dt=$dt is below Float64 resolution at t=$t (t_next == t); cannot advance toward t_end=$t_end."))
        end

        tol_sv_net = _discrete_time_tol(max(abs(t_next), abs(t0)), dt, horizon_net)
        is_partial_final_net = isfinite(t_end) && (step_range_net !== nothing ? (step_idx + 1 > length(step_range_net)) : (step_dt < dt - tol_sv_net))
        if is_partial_final_net && hazard_mode === :probability
            # G10: Hold regular generation transitions over incomplete probability step,
            # but apply due interventions and drain instantaneous exits before final endpoint save!
            if save_grid !== nothing
                while save_cursor <= length(save_grid) && save_grid[save_cursor] < t_next
                    push!(ts, save_grid[save_cursor])
                    push!(us, copy(u))
                    save_cursor += 1
                end
            end
            if (iv_cursor <= length(ivs) && ivs[iv_cursor].time <= t_next + tol_sv_net) ||
               (civ_cursor <= length(civs) && civs[civ_cursor].time <= t_next + tol_sv_net)
                _apply_net_due_ivs!(t_next, tol_sv_net)
                _drain_net_due!(t_next)
            end
            if save_grid !== nothing
                while save_cursor <= length(save_grid) && save_grid[save_cursor] <= t_next
                    push!(ts, save_grid[save_cursor])
                    push!(us, copy(u))
                    save_cursor += 1
                end
            elseif isempty(ts) || ts[end] < t_next
                push!(ts, t_next)
                push!(us, copy(u))
            end
            t = t_next
            break
        end
        ts_len_before_net = length(ts)
        save_cursor_before_net = save_cursor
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
        scale_dt_v, scale_dt_e = hazard_mode === :probability ? (1.0, 0) : _lr_me_mul(step_dt, 0, κ_scale, 0)
        λ_glob_cur = λ_glob_tot_ref[]
        λ_glob_v_cur = λ_glob_v_ref[]
        λ_glob_e_cur = λ_glob_e_ref[]
        inf_glob_inf_cur = inf_glob_inf_count_ref[]
        if has_glob
            gh = glob_heap::MutableBinaryMinHeap{Float64}
            ogh = ov_glob_heap::MutableBinaryMinHeap{Float64}
            if inf_glob_inf_cur > 0
                # Probability-one global infectious donor: infect every susceptible with finite threshold or positive α
                while !isempty(gh)
                    q_top, i_top = top_with_handle(gh)
                    isfinite(q_top) || break
                    update!(gh, i_top, Inf)
                    update!(ogh, i_top, Inf)
                    if node_comp[i_top] == s_sp && isfinite(Q[i_top])
                        push!(newly_infected, i_top)
                    end
                end
                while !isempty(ogh)
                    ov_top, i_top = top_with_handle(ogh)
                    isfinite(ov_top) || break
                    update!(ogh, i_top, Inf)
                    update!(gh, i_top, Inf)
                    if node_comp[i_top] == s_sp && node_α[i_top] > 0.0 && isfinite(node_e[i_top])
                        push!(newly_infected, i_top)
                    end
                end
                sort!(newly_infected)
            else
                if λ_glob_v_cur > 0.0
                    dgv, dge = _lr_me_mul(λ_glob_v_cur, λ_glob_e_cur, scale_dt_v, scale_dt_e)
                    agv, age = _lr_me_add(A_glob_v_ref[], A_glob_e_ref[], dgv, dge)
                    A_glob_v_ref[] = agv; A_glob_e_ref[] = age
                    A_glob = _lr_me_to_f64(agv, age)
                end
                A_glob_log = A_glob_v_ref[] > 0.0 ? (log(A_glob_v_ref[]) + Float64(A_glob_e_ref[]) * log(2.0)) : -Inf
                # Advance local-neighbor exposure only for exposed_nodes in O(|exposed| log N)
                w_idx = 1
                while w_idx <= length(exposed_nodes)
                    i = exposed_nodes[w_idx]
                    if node_comp[i] != s_sp || (λ_in_v[i] <= 0.0 && inf_edge_cnt[i] == 0)
                        in_exposed[i] = false
                        exposed_nodes[w_idx] = exposed_nodes[end]
                        pop!(exposed_nodes)
                        continue
                    end
                    force_inf_i = inf_edge_cnt[i] > 0
                    if force_inf_i
                        if isfinite(Q[i]) || (node_α[i] > 0.0 && isfinite(node_e[i]))
                            update!(gh, i, Inf)
                            update!(ogh, i, Inf)
                            push!(newly_infected, i)
                            in_exposed[i] = false
                            exposed_nodes[w_idx] = exposed_nodes[end]
                            pop!(exposed_nodes)
                            continue
                        end
                    else
                        dlv, dle = _lr_me_mul(λ_in_v[i], λ_in_e[i], scale_dt_v, scale_dt_e)
                        A_val[i], A_exp[i] = _lr_me_add(A_val[i], A_exp[i], dlv, dle)
                        A[i] = A_glob_base_v[i] > 0.0 ?
                               (_lr_me_to_f64(A_val[i], A_exp[i]) - _lr_me_to_f64(A_glob_base_v[i], A_glob_base_e[i])) :
                               _lr_me_to_f64(A_val[i], A_exp[i])
                        if _net_disc_reached(i, false)
                            update!(gh, i, Inf)
                            update!(ogh, i, Inf)
                            push!(newly_infected, i)
                            in_exposed[i] = false
                            exposed_nodes[w_idx] = exposed_nodes[end]
                            pop!(exposed_nodes)
                            continue
                        elseif !(Q[i] == 0.0 && node_e[i] > 0.0 && isfinite(node_α[i])) && isfinite(Q[i]) && isfinite(A[i]) && isfinite(Q[i] - A[i]) && isfinite(A_glob)
                            update!(gh, i, Q[i] - A[i])
                        elseif node_α[i] > 0.0 && isfinite(node_e[i])
                            update!(gh, i, Inf)
                            update!(ogh, i, _net_ov_glob_key(i))
                        end
                    end
                    w_idx += 1
                end
                # Pop all susceptibles whose total exposure reaches Q[i] via positive global hazard
                if λ_glob_v_cur > 0.0
                    while !isempty(gh)
                        q_top, i_top = top_with_handle(gh)
                        (q_top < Inf && q_top <= A_glob) || break
                        if node_comp[i_top] != s_sp
                            update!(gh, i_top, Inf)
                            update!(ogh, i_top, Inf)
                            continue
                        end
                        if _net_disc_reached(i_top, false)
                            update!(gh, i_top, Inf)
                            update!(ogh, i_top, Inf)
                            push!(newly_infected, i_top)
                        elseif node_α[i_top] > 0.0 && isfinite(node_e[i_top])
                            update!(gh, i_top, Inf)
                            update!(ogh, i_top, _net_ov_glob_key(i_top))
                        else
                            update!(gh, i_top, nextfloat(A_glob))
                        end
                    end
                    skipped_ov = Tuple{Int, Float64}[]
                    while !isempty(ogh)
                        ov_top, i_top = top_with_handle(ogh)
                        (ov_top < Inf && ov_top <= A_glob_log + 1e-12) || break
                        if node_comp[i_top] != s_sp
                            update!(ogh, i_top, Inf)
                            continue
                        end
                        if !_net_disc_reached(i_top, false)
                            update!(ogh, i_top, Inf)
                            push!(skipped_ov, (i_top, ov_top))
                            continue
                        end
                        update!(ogh, i_top, Inf)
                        update!(gh, i_top, Inf)
                        push!(newly_infected, i_top)
                    end
                    @inbounds for (i_sk, k_sk) in skipped_ov
                        update!(ogh, i_sk, k_sk)
                    end
                end
                sort!(newly_infected)
            end
        else
            w_idx = 1
            while w_idx <= length(exposed_nodes)
                i = exposed_nodes[w_idx]
                if node_comp[i] != s_sp || (λ_in_v[i] <= 0.0 && inf_edge_cnt[i] == 0)
                    in_exposed[i] = false
                    exposed_nodes[w_idx] = exposed_nodes[end]
                    pop!(exposed_nodes)
                    continue
                end
                force_inf_i = inf_edge_cnt[i] > 0
                if !force_inf_i
                    dlv, dle = _lr_me_mul(λ_in_v[i], λ_in_e[i], scale_dt_v, scale_dt_e)
                    A_val[i], A_exp[i] = _lr_me_add(A_val[i], A_exp[i], dlv, dle)
                    A[i] = _lr_me_to_f64(A_val[i], A_exp[i])
                end
                if _net_disc_reached(i, force_inf_i)
                    push!(newly_infected, i)
                    in_exposed[i] = false
                    exposed_nodes[w_idx] = exposed_nodes[end]
                    pop!(exposed_nodes)
                else
                    w_idx += 1
                end
            end
            sort!(newly_infected)  # deterministic node-index order for donor draws
        end

        # 2. Attribute donors & apply new infections using start-of-step node_comp / active_tree_nid
        for i_star in newly_infected
            loc_v, loc_e = 0.0, 0
            n_inf_nbs = 0
            @inbounds for (j, w) in net.in_neighbors[i_star]
                c_j = node_comp[j]
                κ_j = c_j > 0 ? κ_vec[c_j] : 0.0
                if κ_j > 0.0
                    hv_ji, he_ji = edge_step_hazard_me(c_j, w, node_ι[j])
                    if isinf(hv_ji)
                        n_inf_nbs += 1
                    elseif hv_ji > 0.0
                        loc_v, loc_e = _lr_me_add(loc_v, loc_e, hv_ji, he_ji)
                    end
                end
            end
            n_glob_inf = has_glob ? inf_glob_inf_cur : 0
            gv, ge = has_glob ? (λ_glob_v_cur, λ_glob_e_cur) : (0.0, 0)
            n_inf_all = n_inf_nbs + n_glob_inf
            tv, te = _lr_me_add(loc_v, loc_e, gv, ge)
            donor_j = 0
            donor_c = 0
            donor_w = NaN
            if n_inf_all > 0
                pick_k = min(n_inf_all, floor(Int, draw_uniform(noise, LANE_DONOR, n_events + 1, 0, 1) * n_inf_all) + 1)
                if pick_k <= n_inf_nbs
                    seen_k = 0
                    @inbounds for (j, w) in net.in_neighbors[i_star]
                        c_j = node_comp[j]
                        κ_j = c_j > 0 ? κ_vec[c_j] : 0.0
                        κ_j > 0.0 || continue
                        hv_ji, _ = edge_step_hazard_me(c_j, w, node_ι[j])
                        if isinf(hv_ji)
                            seen_k += 1
                            if seen_k == pick_k
                                donor_j = j
                                donor_c = c_j
                                donor_w = w
                                break
                            end
                        end
                    end
                else
                    target_g = pick_k - n_inf_nbs
                    if 1 <= target_g <= length(glob_inf_nodes)
                        j_g = glob_inf_nodes[target_g]
                        donor_j = j_g
                        donor_c = node_comp[j_g]
                    end
                end
            elseif tv > 0.0
                tot_w = _lr_me_to_f64(loc_v, loc_e)
                tot_w_glob = has_glob ? λ_glob_cur : 0.0
                tot_w_all = tot_w + tot_w_glob
                if isfinite(tot_w_all) && tot_w_all > 0.0 && (loc_v == 0.0 || tot_w > 0.0) &&
                   (gv == 0.0 || tot_w_glob > 0.0) && glob_ov_count_ref[] == 0
                    u_pick = draw_uniform(noise, LANE_DONOR, n_events + 1, 0, 1) * tot_w_all
                    if u_pick <= tot_w && loc_v > 0.0
                        u_loc = (u_pick / tot_w) * loc_v
                        acc = 0.0
                        @inbounds for (j, w) in net.in_neighbors[i_star]
                            c_j = node_comp[j]
                            κ_j = c_j > 0 ? κ_vec[c_j] : 0.0
                            κ_j > 0.0 || continue
                            hv_ji, he_ji = edge_step_hazard_me(c_j, w, node_ι[j])
                            (isfinite(hv_ji) && hv_ji > 0.0) || continue
                            acc += ldexp(hv_ji, he_ji - loc_e)
                            if u_loc <= acc
                                donor_j = j
                                donor_c = c_j
                                donor_w = w
                                break
                            end
                        end
                    elseif tot_w_glob > 0.0
                        u_g = clamp((u_pick - tot_w) / tot_w_glob, 0.0, prevfloat(1.0))
                        j_g = _fenwick_sample(glob_fenwick::_FenwickPool, u_g)
                        if j_g > 0
                            donor_j = j_g
                            donor_c = node_comp[j_g]
                        end
                    end
                else
                    # Overflow/underflow-safe mantissa-exponent split between local and global finite donors
                    p_loc = loc_v > 0.0 ? clamp(ldexp(loc_v / tv, loc_e - te), 0.0, 1.0) : 0.0
                    u_raw = draw_uniform(noise, LANE_DONOR, n_events + 1, 0, 1)
                    if u_raw < p_loc && loc_v > 0.0
                        u_loc = (u_raw / p_loc) * loc_v
                        acc_l = 0.0
                        @inbounds for (j, w) in net.in_neighbors[i_star]
                            c_j = node_comp[j]
                            κ_j = c_j > 0 ? κ_vec[c_j] : 0.0
                            κ_j > 0.0 || continue
                            hv_ji, he_ji = edge_step_hazard_me(c_j, w, node_ι[j])
                            (isfinite(hv_ji) && hv_ji > 0.0) || continue
                            acc_l += ldexp(hv_ji, he_ji - loc_e)
                            if u_loc <= acc_l
                                donor_j = j
                                donor_c = c_j
                                donor_w = w
                                break
                            end
                        end
                    elseif gv > 0.0
                        u_g = p_loc < 1.0 ? clamp((u_raw - p_loc) / (1.0 - p_loc), 0.0, prevfloat(1.0)) : 0.0
                        j_g = _sample_glob_donor_me(u_g, gv, ge)
                        if j_g > 0
                            donor_j = j_g
                            donor_c = node_comp[j_g]
                        end
                    end
                end
            end
            if donor_j == 0
                @inbounds for (j, w) in net.in_neighbors[i_star]
                    c_j = node_comp[j]
                    if c_j > 0 && κ_vec[c_j] > 0.0
                        donor_j = j
                        donor_c = c_j
                        donor_w = w
                        break
                    end
                end
            end
            if donor_j == 0 && has_glob
                @inbounds for j in 1:N
                    c_j = node_comp[j]
                    if c_j > 0 && κ_vec[c_j] > 0.0
                        donor_j = j
                        donor_c = c_j
                        break
                    end
                end
            end
            (donor_c > 0 && !isempty(cands_by_comp[donor_c])) ||
                throw(ArgumentError("Internal error: failed to attribute an active infectious donor for node $i_star at t=$t_next."))

            cands = cands_by_comp[donor_c]
            eid = _pack_node_visit_eid(1 + reentry_count[i_star], i_star)
            chosen_rx, _, dest = _pick_net_cand(cands, donor_w, eid)

            if n_events >= maxevents
                retcode = SciMLBase.ReturnCode.MaxIters
                break
            end
            _checked_apply_net!(u, adapted.reactions[chosen_rx].net)
            n_events += 1
            if save_events
                push!(ev_times::Vector{Float64}, t_next)
                push!(ev_rxs::Vector{Int}, chosen_rx)
            end

            if dest !== nothing && is_auto[dest]
                node_eid[i_star] = eid
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                push!(pending_inf_updates, (i_star, dest, ι_new))
                spec = auto_exits_vec[dest]
                if save_transmission_tree && in_inf_sub[dest]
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
                    τ_d, τ_raw, u_next, rx_next = _sample_discrete_hop_with_raw(noise, spec, eid, 1, dt, hazard_mode, dwell_rounding, t_next)
                    node_enter_time[i_star] = t_next
                    node_init_age[i_star] = 0.0
                    node_hop_step[i_star] = 1
                    node_spec_epoch[i_star] = cur_epoch
                    if isfinite(τ_d)
                        ev_seq += 1
                        push!(pending_auto_events, _NetAutoEvent(t_next + τ_d, ev_seq, i_star, dest, u_next, rx_next, 1, ι_new, t_next + τ_raw, t_next))
                    elseif has_param_ivs
                        push!(absorbing_occ[dest], (eid, ι_new, t_next, 0.0, 1, cur_epoch))
                    end
                elseif has_param_ivs
                    node_enter_time[i_star] = t_next
                    node_init_age[i_star] = 0.0
                    node_hop_step[i_star] = 1
                    node_spec_epoch[i_star] = cur_epoch
                    push!(absorbing_occ[dest], (eid, ι_new, t_next, 0.0, 1, cur_epoch))
                end
            else
                push!(pending_inf_updates, (i_star, 0, 0.0))
            end
        end

        # 3. Process autonomous exits due on or before t_next
        tol_t_net = tol_sv_net
        drain_lim_net = is_partial_final_net ? (t + dt + tol_t_net) : (t_next + tol_t_net)
        deferred_partial_net = is_partial_final_net ? _NetAutoEvent[] : nothing
        while !isempty(event_heap) && first(event_heap).time <= drain_lim_net
            ev = pop!(event_heap)
            if is_partial_final_net && ev.time > t_next + tol_t_net
                if !(ev.raw_time <= t_end + tol_t_net)
                    push!(deferred_partial_net::Vector{_NetAutoEvent}, ev)
                    continue
                end
            end
            if n_events >= maxevents
                push!(event_heap, ev)
                retcode = SciMLBase.ReturnCode.MaxIters
                break
            end
            j = ev.node
            fired_rx = ev.rx_idx
            _checked_apply_net!(u, adapted.reactions[fired_rx].net)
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
                _net_set_reentrant!(j)
            else
                node_comp[j] = dest
                eid = node_eid[j]
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                node_ι[j] = ι_new
                spec = auto_exits_vec[dest]
                if save_transmission_tree && active_tree_nid[j] > 0 && !in_inf_sub[dest]
                    t_rec_time[active_tree_nid[j]] = t_next
                    active_tree_nid[j] = 0
                end
                if spec !== nothing && spec.policy !== :absorbing
                    next_hop = ev.hop_step + 1
                    τ_d, τ_raw, u_next, rx_next = _sample_discrete_hop_with_raw(noise, spec, eid, next_hop, dt, hazard_mode, dwell_rounding, t_next)
                    node_enter_time[j] = t_next
                    node_init_age[j] = 0.0
                    node_hop_step[j] = next_hop
                    node_spec_epoch[j] = cur_epoch
                    if isfinite(τ_d)
                        ev_seq += 1
                        push!(pending_auto_events, _NetAutoEvent(t_next + τ_d, ev_seq, j, dest, u_next, rx_next, next_hop, ι_new, t_next + τ_raw, t_next))
                    elseif has_param_ivs
                        push!(absorbing_occ[dest], (eid, ι_new, t_next, 0.0, next_hop, cur_epoch))
                    end
                elseif has_param_ivs && is_auto[dest]
                    node_enter_time[j] = t_next
                    node_init_age[j] = 0.0
                    node_hop_step[j] = ev.hop_step + 1
                    node_spec_epoch[j] = cur_epoch
                    push!(absorbing_occ[dest], (eid, ι_new, t_next, 0.0, ev.hop_step + 1, cur_epoch))
                end
            end

            # Remove outgoing hazard from j if it left an infectious compartment
            if κ_old > 0.0
                if has_glob
                    hgv_o, hge_o = glob_step_hazard_me(κ_old, ev.infectivity)
                    _glob_donor_remove!(j, hgv_o, hge_o)
                end
                for (nb, w) in net.out_neighbors[j]
                    node_comp[nb] == s_sp || continue
                    hv_old, he_old = edge_step_hazard_me(ev.src_u, w, ev.infectivity)
                    _sub_disc_λ_in!(nb, hv_old, he_old, j)
                end
            end
            # Add outgoing hazard if j moved into another infectious compartment
            if dest != 0 && dest != s_sp && κ_vec[dest] > 0.0
                κ_new = κ_vec[dest]
                ι_j = node_ι[j]
                if has_glob
                    hgv_n, hge_n = glob_step_hazard_me(κ_new, ι_j)
                    _glob_donor_add!(j, hgv_n, hge_n)
                end
                for (nb, w) in net.out_neighbors[j]
                    node_comp[nb] == s_sp || continue
                    hv_new, he_new = edge_step_hazard_me(dest, w, ι_j)
                    if hv_new > 0.0
                        _add_disc_λ_in!(nb, hv_new, he_new)
                        if !in_exposed[nb]
                            in_exposed[nb] = true
                            push!(exposed_nodes, nb)
                        end
                    end
                end
            end
            # Recompute incoming hazard on j if j re-entered S
            if dest == s_sp
                _recompute_disc_λ_in!(j, 0)
                if (λ_in_v[j] > 0.0 || inf_edge_cnt[j] > 0) && !in_exposed[j]
                    in_exposed[j] = true
                    push!(exposed_nodes, j)
                end
            end
        end
        if deferred_partial_net !== nothing
            for ev_def in deferred_partial_net
                push!(event_heap, ev_def)
            end
        end

        # 4. Commit newly infected node states, outgoing hazards, tree nids, and autonomous events
        for (i_star, dest, ι_new) in pending_inf_updates
            node_comp[i_star] = dest
            node_ι[i_star] = ι_new
            λ_in[i_star] = 0.0
            λ_in_v[i_star] = 0.0; λ_in_e[i_star] = 0
            λ_in_peak_v[i_star] = 0.0; λ_in_peak_e[i_star] = 0
            inf_edge_cnt[i_star] = 0
            inf_nb_count[i_star] = 0
            if dest > 0 && κ_vec[dest] > 0.0
                κ_new = κ_vec[dest]
                if has_glob
                    hgv_n, hge_n = glob_step_hazard_me(κ_new, ι_new)
                    _glob_donor_add!(i_star, hgv_n, hge_n)
                end
                for (nb, w) in net.out_neighbors[i_star]
                    node_comp[nb] == s_sp || continue
                    hv_new, he_new = edge_step_hazard_me(dest, w, ι_new)
                    if hv_new > 0.0
                        _add_disc_λ_in!(nb, hv_new, he_new)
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
        # Drain newly scheduled zero-duration exits (e.g. Dirac(0.0)) at t_next immediately
        zero_hops_end_n = Dict{Int, Int}()
        while !isempty(event_heap) && first(event_heap).time <= t_next + tol_t_net &&
              first(event_heap).raw_time <= t_next + tol_t_net
            if n_events >= maxevents
                retcode = SciMLBase.ReturnCode.MaxIters
                break
            end
            ev = pop!(event_heap)
            j = ev.node
            zh = get(zero_hops_end_n, j, 0) + 1
            zh > 10_000 && error("SellkeDiscrete(Network): per-entity zero-duration exit cascade exceeded 10,000 consecutive hops at t=$t_next.")
            zero_hops_end_n[j] = zh
            fired_rx = ev.rx_idx
            _checked_apply_net!(u, adapted.reactions[fired_rx].net)
            n_events += 1
            if save_events
                push!(ev_times::Vector{Float64}, t_next)
                push!(ev_rxs::Vector{Int}, fired_rx)
            end
            dest = ev.dest_v
            if dest != 0 && is_auto[dest]
                node_comp[j] = dest
                eid_j = node_eid[j]
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid_j, dest, 1)
                node_ι[j] = ι_new
                if save_transmission_tree && active_tree_nid[j] > 0 && !in_inf_sub[dest]
                    t_rec_time[active_tree_nid[j]] = t_next
                    active_tree_nid[j] = 0
                end
                spec = auto_exits_vec[dest]
                if spec !== nothing && spec.policy !== :absorbing
                    next_hop = ev.hop_step + 1
                    τ_d, τ_raw, u_next, rx_next = _sample_discrete_hop_with_raw(noise, spec, eid_j, next_hop, dt, hazard_mode, dwell_rounding, t_next)
                    node_enter_time[j] = t_next
                    node_init_age[j] = 0.0
                    node_hop_step[j] = next_hop
                    node_spec_epoch[j] = cur_epoch
                    if isfinite(τ_d)
                        ev_seq += 1
                        push!(event_heap, _NetAutoEvent(t_next + τ_d, ev_seq, j, dest, u_next, rx_next, next_hop, ι_new, t_next + τ_raw, t_next))
                    elseif has_param_ivs
                        push!(absorbing_occ[dest], (eid_j, ι_new, t_next, 0.0, next_hop, cur_epoch))
                    end
                elseif has_param_ivs && is_auto[dest]
                    node_enter_time[j] = t_next
                    node_init_age[j] = 0.0
                    node_hop_step[j] = ev.hop_step + 1
                    node_spec_epoch[j] = cur_epoch
                    push!(absorbing_occ[dest], (eid_j, ι_new, t_next, 0.0, ev.hop_step + 1, cur_epoch))
                end
            else
                if save_transmission_tree && active_tree_nid[j] > 0
                    t_rec_time[active_tree_nid[j]] = t_next
                    active_tree_nid[j] = 0
                end
                if dest == s_sp
                    node_comp[j] = s_sp
                    _net_set_reentrant!(j)
                else
                    node_comp[j] = 0
                end
            end
            # Remove outgoing hazard from j if it left an infectious compartment
            κ_old = κ_vec[ev.src_u]
            if κ_old > 0.0
                if has_glob
                    hgv_o, hge_o = glob_step_hazard_me(κ_old, ev.infectivity)
                    _glob_donor_remove!(j, hgv_o, hge_o)
                end
                for (nb, w_edge) in net.out_neighbors[j]
                    node_comp[nb] == s_sp || continue
                    hv_old, he_old = edge_step_hazard_me(ev.src_u, w_edge, ev.infectivity)
                    _sub_disc_λ_in!(nb, hv_old, he_old, j)
                end
            end
            # Add outgoing hazard if j moved into another infectious compartment
            if dest != 0 && dest != s_sp && κ_vec[dest] > 0.0
                κ_new = κ_vec[dest]
                ι_j = node_ι[j]
                if has_glob
                    hgv_n, hge_n = glob_step_hazard_me(κ_new, ι_j)
                    _glob_donor_add!(j, hgv_n, hge_n)
                end
                for (nb, w_edge) in net.out_neighbors[j]
                    node_comp[nb] == s_sp || continue
                    hv_new, he_new = edge_step_hazard_me(dest, w_edge, ι_j)
                    if hv_new > 0.0
                        _add_disc_λ_in!(nb, hv_new, he_new)
                        if !in_exposed[nb]
                            in_exposed[nb] = true
                            push!(exposed_nodes, nb)
                        end
                    end
                end
            end
            # Recompute incoming hazard on j if j re-entered S
            if dest == s_sp
                _recompute_disc_λ_in!(j, 0)
                if (λ_in_v[j] > 0.0 || inf_edge_cnt[j] > 0) && !in_exposed[j]
                    in_exposed[j] = true
                    push!(exposed_nodes, j)
                end
            end
        end

        if retcode == SciMLBase.ReturnCode.MaxIters && n_events == n_events_step_start_net
            # G16: Roll back uncommitted intermediate saveat points beyond attained_time
            resize!(ts, ts_len_before_net)
            resize!(us, ts_len_before_net)
            save_cursor = save_cursor_before_net
            break
        end
        # Apply end-of-step ScheduledInterventions & ContactInterventions due in (t, t_next] BEFORE saving
        if retcode != SciMLBase.ReturnCode.MaxIters &&
           ((iv_cursor <= length(ivs) && ivs[iv_cursor].time <= t_next + tol_sv_net) ||
            (civ_cursor <= length(civs) && civs[civ_cursor].time <= t_next + tol_sv_net))
            _apply_net_due_ivs!(t_next, tol_sv_net)
            _drain_net_due!(t_next)
        end
        t = t_next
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

        if retcode == SciMLBase.ReturnCode.MaxIters
            break
        end
    end

    if save_grid !== nothing
        if retcode != SciMLBase.ReturnCode.MaxIters
            while save_cursor <= length(save_grid)
                push!(ts, save_grid[save_cursor])
                push!(us, copy(u))
                save_cursor += 1
            end
        elseif isempty(ts) || ts[end] < t
            push!(ts, t)
            push!(us, copy(u))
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
            transmission_tree = tree_out, attained_time = t)
end

# ---------------------------------------------------------------------------
# Discrete-Time Two-Level Households Engine (exact O(active_hhs + infections))
# ---------------------------------------------------------------------------

function _simulate_discrete_households(report::CompilationReport,
                                       u0::Vector{Int},
                                       tspan::Tuple{Float64, Float64},
                                       hh::Households,
                                       alg::SellkeDiscrete;
                                       noise::AbstractSellkeNoise,
                                       saveat = nothing,
                                       save_events::Bool = false,
                                       save_transmission_tree::Bool = false,
                                       maxevents::Int = 10_000_000,
                                       initial_condition = :fresh)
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

    dt = alg.dt
    hazard_mode = alg.hazard_mode
    dwell_rounding = alg.dwell_rounding

    # Partition ScheduledInterventions & ContactInterventions identically to well-mixed SellkeDiscrete
    horizon_hh = isfinite(t_end) ? max(0.0, t_end - t0) : dt
    tol_t0_hh = _discrete_time_tol(abs(t0), dt, horizon_hh)
    ivs_init = isempty(alg.interventions) ? ScheduledIntervention[] :
               ScheduledIntervention[iv for iv in alg.interventions if iv.time < t0]
    ivs = isempty(alg.interventions) ? ScheduledIntervention[] :
          ScheduledIntervention[iv for iv in alg.interventions if t0 <= iv.time <= t_end]
    # G17: Apply both pre-t0 and t == t0 ContactInterventions before constructing initial hazards
    civs_init = isempty(alg.contact_interventions) ? ContactIntervention[] :
                ContactIntervention[civ for civ in alg.contact_interventions if civ.time <= t0 + tol_t0_hh]
    civs = isempty(alg.contact_interventions) ? ContactIntervention[] :
           ContactIntervention[civ for civ in alg.contact_interventions if t0 + tol_t0_hh < civ.time <= t_end]

    # G05: Validate all scheduled parameter names, but only mark parameters touched within (-Inf, t_end]
    for iv in alg.interventions
        for (psym, _) in iv.updates
            p_idx = findfirst(==(psym), adapted.parameter_names)
            p_idx === nothing && throw(ArgumentError("ScheduledIntervention parameter `:$psym` not found in system."))
        end
    end
    iv_touched_params = Set{Symbol}()
    for iv in ivs_init
        for (psym, _) in iv.updates
            push!(iv_touched_params, psym)
        end
    end
    for iv in ivs
        for (psym, _) in iv.updates
            push!(iv_touched_params, psym)
        end
    end

    base_nparams = _get_cached_network_params(report)
    base_κ_max = _compute_base_κ_max(base_nparams.rx_for_comp)
    has_param_ivs = !isempty(iv_touched_params)

    cur_pvals = has_param_ivs ? copy(report.param_values) : nothing
    if !isempty(ivs_init)
        for iv in ivs_init
            for (psym, pval) in iv.updates
                p_idx = findfirst(==(psym), adapted.parameter_names)
                cur_pvals[adapted.parameters[p_idx]] = pval
            end
        end
    end
    active_report = has_param_ivs ?
        _get_cached_iv_epoch_report(report, cur_pvals, iv_touched_params) : report

    cur_β_global = hh.β_global
    cur_β_local = hh.β_local
    for civ in civs_init
        civ.β_global !== nothing && (cur_β_global = civ.β_global)
        civ.β_local !== nothing && (cur_β_local = civ.β_local)
    end

    nparams = _get_cached_network_params(active_report)
    s_sp = nparams.s_sp
    κ_by_comp = nparams.κ_by_comp
    rx_for_comp = nparams.rx_for_comp
    cands_by_comp = [get(rx_for_comp, ci, Tuple{Int, Float64, Union{Int, Nothing}}[]) for ci in 1:n_sp]
    is_auto = nparams.is_auto
    auto_exits_vec = _get_cached_auto_exits_vec(active_report)
    _validate_discrete_prob_auto_exits(adapted, sc, auto_exits_vec, hazard_mode)
    sus_dists, inf_dists = _get_cached_het_dists(active_report)
    node_comp = _select_initial_infected_nodes(N, u0, s_sp, sc.autonomous, alg.initial_infected,
                                               sc.counter_indices)
    # G07: Include schedule-relevant progression & zero-baseline donor pathways in infectious subsystem
    in_inf_sub = _compute_network_inf_subsystem(sc, auto_exits_vec, κ_by_comp;
                                                active_rxs = has_param_ivs ? active_report.active_reactions : nothing,
                                                include_zero_donors = has_param_ivs)

    inf_comps = sort!(collect(keys(rx_for_comp)))
    n_inf_c = length(inf_comps)
    comp_to_inf_idx = zeros(Int, n_sp)
    for (ci, c_sp) in enumerate(inf_comps)
        comp_to_inf_idx[c_sp] = ci
    end
    rel_κ_vec = has_param_ivs ?
        _compute_scaled_rel_κ_vec(rx_for_comp, n_sp, base_κ_max, "Households") :
        _compute_rel_κ_vec(rx_for_comp, n_sp)

    Q = Vector{Float64}(undef, N)
    node_α = ones(Float64, N)
    node_e = zeros(Float64, N)
    node_sort_key = fill(Inf, N)
    node_base_glob_v = zeros(Float64, N)
    node_base_glob_e = zeros(Int, N)
    node_base_hh_v = zeros(Float64, N)
    node_base_hh_e = zeros(Int, N)
    node_eid = Vector{UInt64}(undef, N)
    reentry_count = zeros(Int, N)
    d_sus = sus_dists[s_sp]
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
    A_glob_v_ref = Ref(0.0)
    A_glob_e_ref = Ref(0)
    I_eff_tot_v_ref = Ref(0.0)
    I_eff_tot_e_ref = Ref(0)
    I_eff_tot_peak_v_ref = Ref(0.0)
    I_eff_tot_peak_e_ref = Ref(0)
    I_eff_tot_by_c_v = zeros(Float64, n_inf_c)
    I_eff_tot_by_c_e = zeros(Int, n_inf_c)
    I_eff_tot_by_c_pv = zeros(Float64, n_inf_c)
    I_eff_tot_by_c_pe = zeros(Int, n_inf_c)
    inf_cnt_tot_by_c = zeros(Int, n_inf_c)
    A_hh = zeros(Float64, H)
    A_hh_v = zeros(Float64, H)
    A_hh_e = zeros(Int, H)
    I_eff_hh_v = zeros(Float64, H)
    I_eff_hh_e = zeros(Int, H)
    I_eff_hh_peak_v = zeros(Float64, H)
    I_eff_hh_peak_e = zeros(Int, H)
    I_eff_hh_by_c_v = zeros(Float64, n_inf_c, H)
    I_eff_hh_by_c_e = zeros(Int, n_inf_c, H)
    I_eff_hh_by_c_pv = zeros(Float64, n_inf_c, H)
    I_eff_hh_by_c_pe = zeros(Int, n_inf_c, H)
    inf_cnt_hh_by_c = zeros(Int, n_inf_c, H)
    inf_cnt_hh = zeros(Int, H)
    hh_susc_lists = [Int[] for _ in 1:H]
    hh_cursor = ones(Int, H)

    for h in 1:H
        s_list = [i for i in hh.members[h] if node_comp[i] == s_sp]
        sort!(s_list, by = i -> node_sort_key[i])
        hh_susc_lists[h] = s_list
    end

    active_hhs_vec = Int[]
    active_hh_pos = zeros(Int, H)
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

    @inline function _hh_disc_reached(h::Int, i::Int, force_inf::Bool)::Bool
        if force_inf
            return isfinite(Q[i]) || (node_α[i] > 0.0 && isfinite(node_e[i]))
        end
        qi = Q[i]
        q_underflowed = (qi == 0.0 && node_e[i] > 0.0 && isfinite(node_α[i]))
        if !q_underflowed && isfinite(qi) && isfinite(A_glob) && isfinite(A_hh[h])
            return qi <= A_glob + A_hh[h]
        elseif node_α[i] > 0.0 && isfinite(node_e[i])
            dgv, dge = _lr_me_sub_nonneg(A_glob_v_ref[], A_glob_e_ref[], node_base_glob_v[i], node_base_glob_e[i])
            dhv, dhe = _lr_me_sub_nonneg(A_hh_v[h], A_hh_e[h], node_base_hh_v[i], node_base_hh_e[i])
            dtv, dte = _lr_me_add(dgv, dge, dhv, dhe)
            return _fs_pressure_reaches_het(dtv, dte, node_α[i], node_e[i])
        end
        return false
    end

    @inline function sync_inactive_key!(h::Int)
        if active_hh_pos[h] == 0 && hh_cursor[h] <= length(hh_susc_lists[h])
            i_next = hh_susc_lists[h][hh_cursor[h]]
            q_i = Q[i_next]
            q_unf_i = (q_i == 0.0 && node_e[i_next] > 0.0 && isfinite(node_α[i_next]))
            if !q_unf_i && isfinite(q_i) && isfinite(A_hh[h]) && isfinite(q_i - A_hh[h])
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

    @inline function _hh_set_reentrant!(h::Int, j::Int)
        reentry_count[j] += 1
        α = d_sus === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_SUS, d_sus, 1, reentry_count[j], j)
        e = draw_exp(noise, LANE_REENTRY, 1, reentry_count[j], j)
        node_α[j] = α
        node_e[j] = e
        agv, age = A_glob_v_ref[], A_glob_e_ref[]
        node_base_glob_v[j] = agv; node_base_glob_e[j] = age
        node_base_hh_v[j] = A_hh_v[h]; node_base_hh_e[j] = A_hh_e[h]
        Q[j] = _safe_q_threshold(e, α, A_glob + A_hh[h])
        if α > 0.0 && isfinite(e)
            inc_v, inc_e = if e > 0.0
                me, ee = frexp(e); mα, eα = frexp(α)
                _lr_me_norm(me / mα, ee - eα)
            else
                (0.0, 0)
            end
            bv, be = _lr_me_add(agv, age, A_hh_v[h], A_hh_e[h])
            tv, te = _lr_me_add(bv, be, inc_v, inc_e)
            node_sort_key[j] = tv > 0.0 ? (log(tv) + Float64(te) * log(2.0)) : -Inf
        else
            node_sort_key[j] = Inf
        end
        _insert_hh_reentrant!(h, j)
    end

    @inline function _hh_add_inf!(h::Int, c_sp::Int, ι::Float64)
        rk = rel_κ_vec[c_sp]
        rk > 0.0 || return
        ci = comp_to_inf_idx[c_sp]
        inf_cnt_hh_by_c[ci, h] += 1
        inf_cnt_tot_by_c[ci] += 1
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
        hv, he = _lr_me_add(I_eff_hh_v[h], I_eff_hh_e[h], wv, we)
        I_eff_hh_v[h] = hv; I_eff_hh_e[h] = he
        if _lr_me_gt(hv, he, I_eff_hh_peak_v[h], I_eff_hh_peak_e[h])
            I_eff_hh_peak_v[h] = hv; I_eff_hh_peak_e[h] = he
        end
        tv, te = _lr_me_add(I_eff_tot_v_ref[], I_eff_tot_e_ref[], wv, we)
        I_eff_tot_v_ref[] = tv; I_eff_tot_e_ref[] = te
        if _lr_me_gt(tv, te, I_eff_tot_peak_v_ref[], I_eff_tot_peak_e_ref[])
            I_eff_tot_peak_v_ref[] = tv; I_eff_tot_peak_e_ref[] = te
        end
        inf_cnt_hh[h] += 1
        _activate_hh!(h)
    end

    @inline function _hh_sub_inf!(h::Int, src_u::Int, ι_old::Float64, exclude_j::Int)
        rk_old = rel_κ_vec[src_u]
        rk_old > 0.0 || return
        ci_old = comp_to_inf_idx[src_u]
        wv, we = _lr_me_mul(rk_old, 0, ι_old, 0)
        inf_cnt_hh_by_c[ci_old, h] = max(0, inf_cnt_hh_by_c[ci_old, h] - 1)
        inf_cnt_tot_by_c[ci_old] = max(0, inf_cnt_tot_by_c[ci_old] - 1)
        if inf_cnt_hh_by_c[ci_old, h] == 0
            I_eff_hh_by_c_v[ci_old, h] = 0.0; I_eff_hh_by_c_e[ci_old, h] = 0
            I_eff_hh_by_c_pv[ci_old, h] = 0.0; I_eff_hh_by_c_pe[ci_old, h] = 0
        else
            hcv, hce = _lr_me_sub_nonneg(I_eff_hh_by_c_v[ci_old, h], I_eff_hh_by_c_e[ci_old, h], wv, we)
            if _lr_me_small_ratio(hcv, hce, I_eff_hh_by_c_pv[ci_old, h], I_eff_hh_by_c_pe[ci_old, h])
                hcv = 0.0; hce = 0
                for j_m in hh.members[h]
                    if j_m != exclude_j && node_comp[j_m] == src_u
                        mv, me = _lr_me_mul(rk_old, 0, node_ι[j_m], 0)
                        hcv, hce = _lr_me_add(hcv, hce, mv, me)
                    end
                end
                I_eff_hh_by_c_pv[ci_old, h] = hcv; I_eff_hh_by_c_pe[ci_old, h] = hce
            end
            I_eff_hh_by_c_v[ci_old, h] = hcv; I_eff_hh_by_c_e[ci_old, h] = hce
        end
        if inf_cnt_tot_by_c[ci_old] == 0
            I_eff_tot_by_c_v[ci_old] = 0.0; I_eff_tot_by_c_e[ci_old] = 0
            I_eff_tot_by_c_pv[ci_old] = 0.0; I_eff_tot_by_c_pe[ci_old] = 0
        else
            tcv, tce = _lr_me_sub_nonneg(I_eff_tot_by_c_v[ci_old], I_eff_tot_by_c_e[ci_old], wv, we)
            if _lr_me_small_ratio(tcv, tce, I_eff_tot_by_c_pv[ci_old], I_eff_tot_by_c_pe[ci_old])
                tcv = 0.0; tce = 0
                for ha in active_hhs_vec
                    if I_eff_hh_by_c_v[ci_old, ha] > 0.0
                        tcv, tce = _lr_me_add(tcv, tce, I_eff_hh_by_c_v[ci_old, ha], I_eff_hh_by_c_e[ci_old, ha])
                    end
                end
                I_eff_tot_by_c_pv[ci_old] = tcv; I_eff_tot_by_c_pe[ci_old] = tce
            end
            I_eff_tot_by_c_v[ci_old] = tcv; I_eff_tot_by_c_e[ci_old] = tce
        end
        hv, he = _lr_me_sub_nonneg(I_eff_hh_v[h], I_eff_hh_e[h], wv, we)
        if _lr_me_small_ratio(hv, he, I_eff_hh_peak_v[h], I_eff_hh_peak_e[h])
            hv = 0.0; he = 0
            for j_m in hh.members[h]
                j_m == exclude_j && continue
                cm = node_comp[j_m]
                if cm > 0 && rel_κ_vec[cm] > 0.0
                    mjv, mje = _lr_me_mul(rel_κ_vec[cm], 0, node_ι[j_m], 0)
                    hv, he = _lr_me_add(hv, he, mjv, mje)
                end
            end
            I_eff_hh_peak_v[h] = hv; I_eff_hh_peak_e[h] = he
        end
        I_eff_hh_v[h] = hv; I_eff_hh_e[h] = he
        tv, te = _lr_me_sub_nonneg(I_eff_tot_v_ref[], I_eff_tot_e_ref[], wv, we)
        if _lr_me_small_ratio(tv, te, I_eff_tot_peak_v_ref[], I_eff_tot_peak_e_ref[])
            tv = 0.0; te = 0
            for ha in active_hhs_vec
                I_eff_hh_v[ha] > 0.0 && ((tv, te) = _lr_me_add(tv, te, I_eff_hh_v[ha], I_eff_hh_e[ha]))
            end
            I_eff_tot_peak_v_ref[] = tv; I_eff_tot_peak_e_ref[] = te
        end
        I_eff_tot_v_ref[] = tv; I_eff_tot_e_ref[] = te
        inf_cnt_hh[h] -= 1
    end

    # TransmissionTree & cause-conditioned donor tracking for Households (S5)
    t_node_ids = Int[]
    t_infector = Int[]
    t_inf_time = Float64[]
    t_rec_time = Float64[]
    t_comp = Symbol[]
    t_donor_comp = Union{Symbol, Nothing}[]
    t_eids = UInt64[]
    active_tree_nid = save_transmission_tree ? zeros(Int, N) : Int[]
    hh_glob_fenwick_by_c = save_transmission_tree ?
        [_FenwickPool(max(16, min(N, 256))) for _ in 1:max(1, n_inf_c)] : _FenwickPool[]
    hh_active_inf_by_c = save_transmission_tree ?
        [[Int[] for _ in 1:H] for _ in 1:max(1, n_inf_c)] : Vector{Vector{Int}}[]
    hh_donor_pos = save_transmission_tree ? zeros(Int, N) : Int[]
    hh_in_donor_ci = save_transmission_tree ? zeros(Int, N) : Int[]
    hh_donor_ι = save_transmission_tree ? zeros(Float64, N) : Float64[]

    @inline function _hh_donor_remove!(j::Int, h::Int)
        save_transmission_tree || return
        ci = hh_in_donor_ci[j]
        ci == 0 && return
        _fenwick_remove!(hh_glob_fenwick_by_c[ci], j)
        pos = hh_donor_pos[j]
        lst = hh_active_inf_by_c[ci][h]
        if pos > 0
            last_j = lst[end]
            if pos != length(lst)
                lst[pos] = last_j
                hh_donor_pos[last_j] = pos
            end
            pop!(lst)
            hh_donor_pos[j] = 0
        end
        hh_in_donor_ci[j] = 0
        hh_donor_ι[j] = 0.0
        return
    end

    @inline function _hh_donor_add!(j::Int, h::Int, c_sp::Int, ι::Float64)
        save_transmission_tree || return
        _hh_donor_remove!(j, h)
        (c_sp > 0 && rel_κ_vec[c_sp] > 0.0 && ι > 0.0) || return
        ci = comp_to_inf_idx[c_sp]
        ci > 0 || return
        _fenwick_insert!(hh_glob_fenwick_by_c[ci], j, ι)
        lst = hh_active_inf_by_c[ci][h]
        push!(lst, j)
        hh_donor_pos[j] = length(lst)
        hh_in_donor_ci[j] = ci
        hh_donor_ι[j] = ι
        return
    end

    @inline function _hh_sample_donor_node(h::Int, c_chosen::Int, ev_num::Int,
                                           g_rate_v::Float64, g_rate_e::Int, g_rate_inf::Bool,
                                           l_rate_v::Float64, l_rate_e::Int, l_rate_inf::Bool)::Int
        ci = comp_to_inf_idx[c_chosen]
        ci > 0 || return 0
        loc_list = hh_active_inf_by_c[ci][h]
        it_v, it_e = step_I_tot_c_v[ci], step_I_tot_c_e[ci]
        ih_v, ih_e = step_I_hh_c_v[ci, h], step_I_hh_c_e[ci, h]
        has_loc_inf = l_rate_inf && !isempty(loc_list)
        has_glob_inf = g_rate_inf && it_v > 0.0
        u_pick = draw_uniform(noise, LANE_DONOR, ev_num, 1, 1)

        use_local = if has_loc_inf || has_glob_inf
            if has_loc_inf && !has_glob_inf
                true
            elseif !has_loc_inf && has_glob_inf
                false
            else
                n_loc = length(loc_list)
                n_glob = length(hh_glob_fenwick_by_c[ci].node_to_slot)
                u_pick < Float64(n_loc) / Float64(max(1, n_loc + n_glob))
            end
        else
            wl_v, wl_e = (ih_v > 0.0 && l_rate_v > 0.0) ? _lr_me_mul(l_rate_v, l_rate_e, ih_v, ih_e) : (0.0, 0)
            wg_v, wg_e = (it_v > 0.0 && g_rate_v > 0.0) ? _lr_me_mul(g_rate_v, g_rate_e, it_v, it_e) : (0.0, 0)
            wt_v, wt_e = _lr_me_add(wl_v, wl_e, wg_v, wg_e)
            if wt_v <= 0.0
                !isempty(loc_list)
            else
                p_loc = wl_v > 0.0 ? clamp(ldexp(wl_v / wt_v, wl_e - wt_e), 0.0, 1.0) : 0.0
                u_pick < p_loc && !isempty(loc_list)
            end
        end

        u_sub = draw_uniform(noise, LANE_DONOR, ev_num, 2, 1)
        if use_local && !isempty(loc_list)
            tot_ι = 0.0
            @inbounds for j_l in loc_list
                tot_ι += hh_donor_ι[j_l]
            end
            if tot_ι > 0.0
                target = u_sub * tot_ι
                acc = 0.0
                @inbounds for j_l in loc_list
                    acc += hh_donor_ι[j_l]
                    target <= acc && return j_l
                end
            end
            return loc_list[end]
        end
        j_g = _fenwick_sample(hh_glob_fenwick_by_c[ci], clamp(u_sub, 0.0, prevfloat(1.0)))
        if j_g > 0
            return j_g
        end
        return isempty(loc_list) ? 0 : loc_list[1]
    end

    event_heap = BinaryMinHeap{_NetAutoEvent}()
    ev_seq = 0
    ev_seq_ref = Ref(0)
    node_enter_time = fill(t0, N)
    node_init_age = zeros(Float64, N)
    node_hop_step = ones(Int, N)
    node_spec_epoch = ones(Int, N)
    absorbing_occ = [Tuple{UInt64, Float64, Float64, Float64, Int, Int}[] for _ in 1:n_sp]
    epoch_specs = Vector{Vector{Union{Nothing, CompiledAutonomousExit}}}([auto_exits_vec])
    epoch_times = Float64[t0]
    cur_epoch = 1
    iv_cursor = 1
    civ_cursor = 1
    node_ι = ones(Float64, N)
    occ_of_node = _founder_occ_order(N, node_comp, s_sp, alg.initial_infected)
    for j in 1:N
        c = node_comp[j]
        c == s_sp && continue
        eid = pack_entity_id(0, j)
        node_eid[j] = eid
        d_inf = inf_dists[c]
        ι = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, c, 1)
        node_ι[j] = ι
        h_j = hh.household_of[j]
        _hh_add_inf!(h_j, c, ι)
        _hh_donor_add!(j, h_j, c, ι)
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
        spec = auto_exits_vec[c]
        if spec !== nothing && spec.policy !== :absorbing
            occ = occ_of_node[j]
            τ_disc, τ_raw, d_int, rx_idx, sampled_age = _sample_discrete_initial_hop_with_age_raw(
                noise, spec, initial_condition, sps[c], occ, eid,
                dt, hazard_mode, dwell_rounding, t0
            )
            node_enter_time[j] = t0
            node_init_age[j] = sampled_age
            node_hop_step[j] = 1
            node_spec_epoch[j] = cur_epoch
            if isfinite(τ_disc)
                ev_seq += 1
                push!(event_heap, _NetAutoEvent(t0 + τ_disc, ev_seq, j, c, d_int, rx_idx, 1, ι, t0 + τ_raw, t0))
            elseif has_param_ivs
                push!(absorbing_occ[c], (eid, ι, t0, sampled_age, 1, cur_epoch))
            end
        elseif has_param_ivs && is_auto[c]
            node_enter_time[j] = t0
            node_init_age[j] = 0.0
            node_hop_step[j] = 1
            node_spec_epoch[j] = cur_epoch
            push!(absorbing_occ[c], (eid, ι, t0, 0.0, 1, cur_epoch))
        end
    end

    function _rebuild_hh_infectiousness!()
        # Reset household & global effective infectiousness cleanly from node_comp, node_ι, rel_κ_vec
        for h in 1:H
            if active_hh_pos[h] > 0
                _deactivate_hh!(h)
            end
        end
        I_eff_tot_v_ref[] = 0.0; I_eff_tot_e_ref[] = 0
        I_eff_tot_peak_v_ref[] = 0.0; I_eff_tot_peak_e_ref[] = 0
        fill!(I_eff_tot_by_c_v, 0.0); fill!(I_eff_tot_by_c_e, 0)
        fill!(I_eff_tot_by_c_pv, 0.0); fill!(I_eff_tot_by_c_pe, 0)
        fill!(inf_cnt_tot_by_c, 0)
        fill!(I_eff_hh_v, 0.0); fill!(I_eff_hh_e, 0)
        fill!(I_eff_hh_peak_v, 0.0); fill!(I_eff_hh_peak_e, 0)
        fill!(I_eff_hh_by_c_v, 0.0); fill!(I_eff_hh_by_c_e, 0)
        fill!(I_eff_hh_by_c_pv, 0.0); fill!(I_eff_hh_by_c_pe, 0)
        fill!(inf_cnt_hh_by_c, 0); fill!(inf_cnt_hh, 0)
        if save_transmission_tree
            for j in 1:N
                _hh_donor_remove!(j, hh.household_of[j])
            end
        end
        for j in 1:N
            c = node_comp[j]
            (c > 0 && c != s_sp) || continue
            if rel_κ_vec[c] > 0.0
                h_j = hh.household_of[j]
                _hh_add_inf!(h_j, c, node_ι[j])
                _hh_donor_add!(j, h_j, c, node_ι[j])
            end
        end
        for h in 1:H
            sync_inactive_key!(h)
        end
        return nothing
    end

    function _apply_hh_due_ivs!(t_cur::Float64, tol_t_cur::Float64)
        param_changed = false
        while iv_cursor <= length(ivs) && ivs[iv_cursor].time <= t_cur + tol_t_cur
            iv = ivs[iv_cursor]
            iv_cursor += 1
            if !isempty(iv.updates)
                if cur_pvals === nothing
                    cur_pvals = copy(active_report.param_values)
                end
                for (psym, pval) in iv.updates
                    p_idx = findfirst(==(psym), adapted.parameter_names)
                    p_idx === nothing && throw(ArgumentError("ScheduledIntervention parameter `:$psym` not found in system."))
                    cur_pvals[adapted.parameters[p_idx]] = pval
                end
                iv_rep = _get_cached_iv_epoch_report(report, cur_pvals, iv_touched_params)
                nparams_iv = _get_cached_network_params(iv_rep)
                rx_for_comp = nparams_iv.rx_for_comp
                cands_by_comp = [get(rx_for_comp, ci, Tuple{Int, Float64, Union{Int, Nothing}}[]) for ci in 1:n_sp]
                rel_κ_vec = _compute_scaled_rel_κ_vec(rx_for_comp, n_sp, base_κ_max, "Households")
                auto_exits_vec = _get_cached_auto_exits_vec(iv_rep)
                _validate_discrete_prob_auto_exits(adapted, sc, auto_exits_vec, hazard_mode)
                sus_dists, inf_dists = _get_cached_het_dists(iv_rep)
                d_sus = sus_dists[s_sp]
                push!(epoch_specs, auto_exits_vec)
                push!(epoch_times, t_cur)
                cur_epoch = length(epoch_specs)
                ev_seq_ref[] = ev_seq
                _carry_net_event_heap!(
                    event_heap, absorbing_occ, sc.autonomous, node_eid, node_comp, node_ι,
                    node_enter_time, node_init_age, node_hop_step, node_spec_epoch,
                    epoch_specs, cur_epoch, t_cur, iv.carry_autonomous, noise, iv_cursor, ev_seq_ref;
                    dt = dt, dwell_rounding = dwell_rounding, hazard_mode = hazard_mode,
                    epoch_times = epoch_times
                )
                ev_seq = ev_seq_ref[]
                active_report = iv_rep
                param_changed = true
            end
        end
        civ_changed = false
        while civ_cursor <= length(civs) && civs[civ_cursor].time <= t_cur + tol_t_cur
            civ = civs[civ_cursor]
            civ_cursor += 1
            civ.β_global !== nothing && (cur_β_global = civ.β_global; civ_changed = true)
            civ.β_local !== nothing && (cur_β_local = civ.β_local; civ_changed = true)
        end
        (param_changed || civ_changed) && _validate_hh_prob_bounds(cur_β_global, cur_β_local, N, hh_denom, hazard_mode)
        param_changed && _rebuild_hh_infectiousness!()
        return param_changed || civ_changed
    end

    for h in 1:H
        sync_inactive_key!(h)
    end

    comp_w_buf = Vector{Float64}(undef, max(1, n_inf_c))
    comp_inf_mult_buf = Vector{Int}(undef, max(1, n_inf_c))
    step_I_tot_c_v = zeros(Float64, max(1, n_inf_c))
    step_I_tot_c_e = zeros(Int, max(1, n_inf_c))
    step_I_hh_c_v = zeros(Float64, max(1, n_inf_c), H)
    step_I_hh_c_e = zeros(Int, max(1, n_inf_c), H)
    step_inf_cnt_tot_c = zeros(Int, max(1, n_inf_c))
    step_inf_cnt_hh_c = zeros(Int, max(1, n_inf_c), H)

    @inline function _pick_disc_hh_infection_rx(h::Int, eid::UInt64, ev_num::Int,
                                                g_rate_v::Float64, g_rate_e::Int, g_rate_inf::Bool,
                                                l_rate_v::Float64, l_rate_e::Int, l_rate_inf::Bool)
        c_chosen = if n_inf_c == 1
            inf_comps[1]
        else
            tot_inf_mult = 0
            max_exp = typemin(Int)
            @inbounds for ci in 1:n_inf_c
                it_v, it_e = step_I_tot_c_v[ci], step_I_tot_c_e[ci]
                ih_v, ih_e = step_I_hh_c_v[ci, h], step_I_hh_c_e[ci, h]
                # G09: Weight probability-one ties by eligible donor-contact multiplicity (matching MultiLayer/NetworkContact)
                m_ci = (g_rate_inf && it_v > 0.0 ? step_inf_cnt_tot_c[ci] : 0) +
                       (l_rate_inf && ih_v > 0.0 ? step_inf_cnt_hh_c[ci, h] : 0)
                comp_inf_mult_buf[ci] = m_ci
                if m_ci > 0
                    tot_inf_mult += m_ci
                    comp_w_buf[ci] = Inf
                else
                    wg_v, wg_e = (it_v > 0.0 && g_rate_v > 0.0) ? _lr_me_mul(g_rate_v, g_rate_e, it_v, it_e) : (0.0, 0)
                    wl_v, wl_e = (ih_v > 0.0 && l_rate_v > 0.0) ? _lr_me_mul(l_rate_v, l_rate_e, ih_v, ih_e) : (0.0, 0)
                    wv, we = _lr_me_add(wg_v, wg_e, wl_v, wl_e)
                    if wv > 0.0
                        we > max_exp && (max_exp = we)
                    end
                    comp_w_buf[ci] = 0.0
                end
            end
            if tot_inf_mult > 0
                pick_k = min(tot_inf_mult, floor(Int, draw_uniform(noise, LANE_DONOR, ev_num, 0, 1) * tot_inf_mult) + 1)
                seen_k = 0
                picked_ci = 1
                @inbounds for ci in 1:n_inf_c
                    m_ci = comp_inf_mult_buf[ci]
                    m_ci > 0 || continue
                    seen_k += m_ci
                    if pick_k <= seen_k
                        picked_ci = ci
                        break
                    end
                end
                inf_comps[picked_ci]
            elseif max_exp > typemin(Int)
                tot_w = 0.0
                @inbounds for ci in 1:n_inf_c
                    it_v, it_e = step_I_tot_c_v[ci], step_I_tot_c_e[ci]
                    ih_v, ih_e = step_I_hh_c_v[ci, h], step_I_hh_c_e[ci, h]
                    wg_v, wg_e = (it_v > 0.0 && g_rate_v > 0.0) ? _lr_me_mul(g_rate_v, g_rate_e, it_v, it_e) : (0.0, 0)
                    wl_v, wl_e = (ih_v > 0.0 && l_rate_v > 0.0) ? _lr_me_mul(l_rate_v, l_rate_e, ih_v, ih_e) : (0.0, 0)
                    wv, we = _lr_me_add(wg_v, wg_e, wl_v, wl_e)
                    ws = wv > 0.0 ? ldexp(wv, we - max_exp) : 0.0
                    comp_w_buf[ci] = ws
                    tot_w += ws
                end
                u_p = draw_uniform(noise, LANE_DONOR, ev_num, 0, 1) * tot_w
                acc = 0.0
                picked_ci = n_inf_c
                @inbounds for ci in 1:n_inf_c
                    acc += comp_w_buf[ci]
                    if u_p <= acc && comp_w_buf[ci] > 0.0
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
        rx_c, w_c, dest_c = _draw_weighted_cand(noise, cands, eid, 1, 1)
        return (rx_c, w_c, dest_c, c_chosen)
    end

    u = copy(u0)
    ev_times = save_events ? Float64[] : nothing
    ev_rxs   = save_events ? Int[]     : nothing
    pending_inf = Tuple{Int, Int}[]            # (h, i_star)
    pending_auto_events = _NetAutoEvent[]
    pending_hh_reentries = Tuple{Int, Int}[]   # (h, j)
    step4_donor_updates = Tuple{Int, Int, Int, Float64, Bool}[]
    step5_new_donors = Tuple{Int, Int, Int, Float64, Int}[]

    t = t0
    step_idx = 0
    n_events = 0
    retcode = SciMLBase.ReturnCode.Success

    function _drain_hh_due!(t_cur::Float64)
        zero_hops_h = Dict{Int, Int}()
        while !isempty(event_heap) && first(event_heap).time <= t_cur
            if n_events >= maxevents
                retcode = SciMLBase.ReturnCode.MaxIters
                break
            end
            ev = pop!(event_heap)
            j = ev.node
            zh = get(zero_hops_h, j, 0) + 1
            zh > 10_000 && error("SellkeDiscrete(Households): per-entity zero-duration exit cascade exceeded 10,000 consecutive hops at t=$t_cur.")
            zero_hops_h[j] = zh
            h = hh.household_of[j]
            fired_rx = ev.rx_idx
            _checked_apply_net!(u, adapted.reactions[fired_rx].net)
            n_events += 1
            if save_events
                push!(ev_times::Vector{Float64}, t_cur)
                push!(ev_rxs::Vector{Int}, fired_rx)
            end
            _hh_sub_inf!(h, ev.src_u, ev.infectivity, j)
            _hh_donor_remove!(j, h)
            dest = ev.dest_v
            if dest != 0 && is_auto[dest]
                node_comp[j] = dest
                eid = node_eid[j]
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                node_ι[j] = ι_new
                _hh_add_inf!(h, dest, ι_new)
                _hh_donor_add!(j, h, dest, ι_new)
                if save_transmission_tree && active_tree_nid[j] > 0 && !in_inf_sub[dest]
                    t_rec_time[active_tree_nid[j]] = t_cur
                    active_tree_nid[j] = 0
                end
                spec = auto_exits_vec[dest]
                if spec !== nothing && spec.policy !== :absorbing
                    next_hop = ev.hop_step + 1
                    τ_d, τ_raw, u_next, rx_next = _sample_discrete_hop_with_raw(noise, spec, eid, next_hop, dt, hazard_mode, dwell_rounding, t_cur)
                    node_enter_time[j] = t_cur
                    node_init_age[j] = 0.0
                    node_hop_step[j] = next_hop
                    node_spec_epoch[j] = cur_epoch
                    if isfinite(τ_d)
                        ev_seq += 1
                        push!(event_heap, _NetAutoEvent(t_cur + τ_d, ev_seq, j, dest, u_next, rx_next, next_hop, ι_new, t_cur + τ_raw, t_cur))
                    elseif has_param_ivs
                        push!(absorbing_occ[dest], (eid, ι_new, t_cur, 0.0, next_hop, cur_epoch))
                    end
                elseif has_param_ivs && is_auto[dest]
                    node_enter_time[j] = t_cur
                    node_init_age[j] = 0.0
                    node_hop_step[j] = ev.hop_step + 1
                    node_spec_epoch[j] = cur_epoch
                    push!(absorbing_occ[dest], (eid, ι_new, t_cur, 0.0, ev.hop_step + 1, cur_epoch))
                end
            elseif dest == s_sp
                if save_transmission_tree && active_tree_nid[j] > 0
                    t_rec_time[active_tree_nid[j]] = t_cur
                    active_tree_nid[j] = 0
                end
                node_comp[j] = s_sp
                _hh_set_reentrant!(h, j)
            else
                if save_transmission_tree && active_tree_nid[j] > 0
                    t_rec_time[active_tree_nid[j]] = t_cur
                    active_tree_nid[j] = 0
                end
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
                I_eff_tot_v_ref[] = 0.0; I_eff_tot_e_ref[] = 0
                I_eff_tot_peak_v_ref[] = 0.0; I_eff_tot_peak_e_ref[] = 0
                fill!(I_eff_tot_by_c_v, 0.0); fill!(I_eff_tot_by_c_e, 0)
                fill!(I_eff_tot_by_c_pv, 0.0); fill!(I_eff_tot_by_c_pe, 0)
            end
        end
    end

    # Apply any t == t0 interventions (after founders!), validate probability bounds (G17) & drain zero exits
    if iv_cursor <= length(ivs) && ivs[iv_cursor].time <= t0 + tol_t0_hh
        _apply_hh_due_ivs!(t0, tol_t0_hh)
    else
        _validate_hh_prob_bounds(cur_β_global, cur_β_local, N, hh_denom, hazard_mode)
    end
    _drain_hh_due!(t0)

    save_grid = _build_save_grid(saveat, t0, t_end)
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

    step_range_hh = _build_discrete_step_range(t0, dt, t_end)
    while retcode == SciMLBase.ReturnCode.Success && t < t_end - _discrete_time_tol(max(abs(t), abs(t0)), dt, horizon_hh)
        # 0. Drain any instantaneous (zero-duration) autonomous exits already due at t before evaluating hazards
        _drain_hh_due!(t)
        retcode == SciMLBase.ReturnCode.MaxIters && break

        if !isfinite(t_end)
            if isempty(event_heap) && iv_cursor > length(ivs) && civ_cursor > length(civs)
                if I_eff_tot_v_ref[] <= 0.0 || u[s_sp] == 0
                    break
                end
                can_glob_hh = (cur_β_global > 0.0 && I_eff_tot_v_ref[] > 0.0) &&
                              ((!isempty(global_heap) && isfinite(first(global_heap))) ||
                               (!isempty(ov_global_heap) && isfinite(first(ov_global_heap))) ||
                               any(h -> hh_cursor[h] <= length(hh_susc_lists[h]) && begin
                                   i_h = hh_susc_lists[h][hh_cursor[h]]
                                   isfinite(Q[i_h]) || (node_α[i_h] > 0.0 && isfinite(node_e[i_h]))
                               end, active_hhs_vec))
                can_loc_hh = (cur_β_local > 0.0) &&
                             any(h -> I_eff_hh_v[h] > 0.0 && hh_cursor[h] <= length(hh_susc_lists[h]) && begin
                                 i_h = hh_susc_lists[h][hh_cursor[h]]
                                 isfinite(Q[i_h]) || (node_α[i_h] > 0.0 && isfinite(node_e[i_h]))
                             end, active_hhs_vec)
                if !can_glob_hh && !can_loc_hh
                    break
                end
            end
            if step_idx >= maxevents
                retcode = SciMLBase.ReturnCode.MaxIters
                break
            end
        end
        n_events_step_start_hh = n_events
        step_idx += 1
        step_dt = isfinite(t_end) ? min(dt, t_end - t) : dt
        t_next = _discrete_step_time(step_range_hh, t0, dt, step_idx, t_end)
        if t_next <= t
            throw(DomainError(dt, "SellkeDiscrete time step dt=$dt is below Float64 resolution at t=$t (t_next == t); cannot advance toward t_end=$t_end."))
        end

        tol_sv_hh = _discrete_time_tol(max(abs(t_next), abs(t0)), dt, horizon_hh)
        is_partial_final_hh = isfinite(t_end) && (step_range_hh !== nothing ? (step_idx + 1 > length(step_range_hh)) : (step_dt < dt - tol_sv_hh))
        if is_partial_final_hh && hazard_mode === :probability
            # G10: Hold regular generation transitions over incomplete probability step,
            # but apply due interventions and drain instantaneous exits before final endpoint save!
            if save_grid !== nothing
                while save_cursor <= length(save_grid) && save_grid[save_cursor] < t_next
                    push!(ts, save_grid[save_cursor])
                    push!(us, copy(u))
                    save_cursor += 1
                end
            end
            if (iv_cursor <= length(ivs) && ivs[iv_cursor].time <= t_next + tol_sv_hh) ||
               (civ_cursor <= length(civs) && civs[civ_cursor].time <= t_next + tol_sv_hh)
                _apply_hh_due_ivs!(t_next, tol_sv_hh)
                _drain_hh_due!(t_next)
            end
            if save_grid !== nothing
                while save_cursor <= length(save_grid) && save_grid[save_cursor] <= t_next
                    push!(ts, save_grid[save_cursor])
                    push!(us, copy(u))
                    save_cursor += 1
                end
            elseif isempty(ts) || ts[end] < t_next
                push!(ts, t_next)
                push!(us, copy(u))
            end
            t = t_next
            break
        end
        ts_len_before_hh = length(ts)
        save_cursor_before_hh = save_cursor
        if save_grid !== nothing
            while save_cursor <= length(save_grid) && save_grid[save_cursor] < t_next
                push!(ts, save_grid[save_cursor])
                push!(us, copy(u))
                save_cursor += 1
            end
        end

        # Snapshot start-of-step per-compartment infectiousness & donor counts for multi-strain / tree selection
        if n_inf_c > 1 || save_transmission_tree
            copyto!(step_I_tot_c_v, I_eff_tot_by_c_v)
            copyto!(step_I_tot_c_e, I_eff_tot_by_c_e)
            copyto!(step_I_hh_c_v, I_eff_hh_by_c_v)
            copyto!(step_I_hh_c_e, I_eff_hh_by_c_e)
            copyto!(step_inf_cnt_tot_c, inf_cnt_tot_by_c)
            copyto!(step_inf_cnt_hh_c, inf_cnt_hh_by_c)
        end

        # 1. Advance global and active-household pressures (mantissa-exponent + finite Float64 shadow)
        step_inf_glob = false
        glob_advanced = false
        g_rate_v, g_rate_e = 0.0, 0
        if I_eff_tot_v_ref[] > 0.0 && cur_β_global > 0.0
            mβg, eβg = frexp(cur_β_global)
            mNg, eNg = frexp(Float64(N))
            pg_v, pg_e = _lr_me_norm(mβg / mNg, eβg - eNg)
            if hazard_mode === :probability
                (pg_v >= 0.0 && !_lr_me_gt(pg_v, pg_e, 1.0, 0)) ||
                    throw(DomainError(_lr_me_to_f64(pg_v, pg_e), "Global per-contact probability must lie in [0, 1]; got $(_lr_me_to_f64(pg_v, pg_e))."))
                p_g = _lr_me_to_f64(pg_v, pg_e)
                if p_g == 1.0
                    step_inf_glob = true
                else
                    g_rate_v, g_rate_e = p_g > 0.0 ? _lr_me_norm(-log1p(-p_g), 0) : (pg_v, pg_e)
                    dgv, dge = _lr_me_mul(g_rate_v, g_rate_e, I_eff_tot_v_ref[], I_eff_tot_e_ref[])
                    agv, age = _lr_me_add(A_glob_v_ref[], A_glob_e_ref[], dgv, dge)
                    A_glob_v_ref[] = agv; A_glob_e_ref[] = age
                    A_glob = _lr_me_to_f64(agv, age)
                    glob_advanced = dgv > 0.0
                end
            else
                g_rate_v, g_rate_e = _lr_me_mul(pg_v, pg_e, step_dt, 0)
                dgv, dge = _lr_me_mul(g_rate_v, g_rate_e, I_eff_tot_v_ref[], I_eff_tot_e_ref[])
                agv, age = _lr_me_add(A_glob_v_ref[], A_glob_e_ref[], dgv, dge)
                A_glob_v_ref[] = agv; A_glob_e_ref[] = age
                A_glob = _lr_me_to_f64(agv, age)
                glob_advanced = dgv > 0.0
            end
        end
        A_glob_log = A_glob_v_ref[] > 0.0 ? (log(A_glob_v_ref[]) + Float64(A_glob_e_ref[]) * log(2.0)) : -Inf

        empty!(pending_inf)
        empty!(pending_auto_events)
        empty!(pending_hh_reentries)
        empty!(step4_donor_updates)
        empty!(step5_new_donors)

        # 2. Collect all susceptibles in inactive households crossing A_glob (or ALL if step_inf_glob!)
        if step_inf_glob
            for h in 1:H
                active_hh_pos[h] == 0 || continue
                s_list = hh_susc_lists[h]
                while hh_cursor[h] <= length(s_list)
                    i_s = s_list[hh_cursor[h]]
                    _hh_disc_reached(h, i_s, true) || break
                    push!(pending_inf, (h, i_s))
                    hh_cursor[h] += 1
                end
                sync_inactive_key!(h)
            end
        elseif glob_advanced
            while !isempty(global_heap)
                val_top, h_inact = DataStructures.top_with_handle(global_heap)
                (isfinite(val_top) && val_top <= A_glob) || break
                s_list = hh_susc_lists[h_inact]
                prev_cursor = hh_cursor[h_inact]
                while hh_cursor[h_inact] <= length(s_list)
                    i_s = s_list[hh_cursor[h_inact]]
                    _hh_disc_reached(h_inact, i_s, false) || break
                    push!(pending_inf, (h_inact, i_s))
                    hh_cursor[h_inact] += 1
                end
                if hh_cursor[h_inact] == prev_cursor && hh_cursor[h_inact] <= length(s_list)
                    i_s = s_list[hh_cursor[h_inact]]
                    nf = nextfloat(A_glob)
                    if isfinite(nf) && isfinite(Q[i_s]) && !(Q[i_s] == 0.0 && node_e[i_s] > 0.0 && isfinite(node_α[i_s])) && isfinite(A_hh[h_inact])
                        update!(global_heap, hh_handles[h_inact], nf)
                    else
                        update!(global_heap, hh_handles[h_inact], Inf)
                        if node_α[i_s] > 0.0 && isfinite(node_e[i_s])
                            update!(ov_global_heap, hh_ov_handles[h_inact], _hh_ov_glob_key(h_inact, i_s))
                        end
                    end
                else
                    sync_inactive_key!(h_inact)
                end
            end
            skipped_ov_hh = Tuple{Int, Float64}[]
            while !isempty(ov_global_heap)
                ov_top, h_ov = DataStructures.top_with_handle(ov_global_heap)
                (isfinite(ov_top) && ov_top <= A_glob_log + 1e-12) || break
                s_list = hh_susc_lists[h_ov]
                if hh_cursor[h_ov] > length(s_list)
                    update!(ov_global_heap, hh_ov_handles[h_ov], Inf)
                    continue
                end
                if !_hh_disc_reached(h_ov, s_list[hh_cursor[h_ov]], false)
                    update!(ov_global_heap, hh_ov_handles[h_ov], Inf)
                    push!(skipped_ov_hh, (h_ov, ov_top))
                    continue
                end
                while hh_cursor[h_ov] <= length(s_list)
                    i_s = s_list[hh_cursor[h_ov]]
                    _hh_disc_reached(h_ov, i_s, false) || break
                    push!(pending_inf, (h_ov, i_s))
                    hh_cursor[h_ov] += 1
                end
                sync_inactive_key!(h_ov)
            end
            @inbounds for (h_sk, k_sk) in skipped_ov_hh
                update!(ov_global_heap, hh_ov_handles[h_sk], k_sk)
            end
        end

        # 3. Advance active-household pressures & collect all crossing susceptibles
        @inbounds for idx_a in eachindex(active_hhs_vec)
            h = active_hhs_vec[idx_a]
            step_inf_h = step_inf_glob
            hh_advanced = glob_advanced || step_inf_glob
            if hazard_mode === :probability
                if cur_β_local > 0.0
                    mβl, eβl = frexp(cur_β_local); mdl, edl = frexp(hh_denom[h])
                    pl_v, pl_e = _lr_me_norm(mβl / mdl, eβl - edl)
                    (pl_v >= 0.0 && !_lr_me_gt(pl_v, pl_e, 1.0, 0)) ||
                        throw(DomainError(_lr_me_to_f64(pl_v, pl_e), "Local per-contact probability must lie in [0, 1]; got $(_lr_me_to_f64(pl_v, pl_e))."))
                    if I_eff_hh_v[h] > 0.0
                        p_l = _lr_me_to_f64(pl_v, pl_e)
                        if p_l == 1.0
                            step_inf_h = true
                            hh_advanced = true
                        else
                            lrv, lre = p_l > 0.0 ? _lr_me_norm(-log1p(-p_l), 0) : (pl_v, pl_e)
                            dhv, dhe = _lr_me_mul(lrv, lre, I_eff_hh_v[h], I_eff_hh_e[h])
                            A_hh_v[h], A_hh_e[h] = _lr_me_add(A_hh_v[h], A_hh_e[h], dhv, dhe)
                            A_hh[h] = _lr_me_to_f64(A_hh_v[h], A_hh_e[h])
                            dhv > 0.0 && (hh_advanced = true)
                        end
                    end
                end
            else
                if I_eff_hh_v[h] > 0.0 && cur_β_local > 0.0
                    mβl, eβl = frexp(cur_β_local); mdl, edl = frexp(hh_denom[h])
                    pl_v, pl_e = _lr_me_norm(mβl / mdl, eβl - edl)
                    lrv, lre = _lr_me_mul(pl_v, pl_e, step_dt, 0)
                    dhv, dhe = _lr_me_mul(lrv, lre, I_eff_hh_v[h], I_eff_hh_e[h])
                    A_hh_v[h], A_hh_e[h] = _lr_me_add(A_hh_v[h], A_hh_e[h], dhv, dhe)
                    A_hh[h] = _lr_me_to_f64(A_hh_v[h], A_hh_e[h])
                    dhv > 0.0 && (hh_advanced = true)
                end
            end
            if hh_advanced
                s_list = hh_susc_lists[h]
                while hh_cursor[h] <= length(s_list)
                    i_s = s_list[hh_cursor[h]]
                    _hh_disc_reached(h, i_s, step_inf_h) || break
                    push!(pending_inf, (h, i_s))
                    hh_cursor[h] += 1
                end
            end
        end

        # 4. Process autonomous exits scheduled on or before t_next
        tol_t_hh = _discrete_time_tol(max(abs(t_next), abs(t0)), dt, horizon_hh)
        is_partial_final_hh = isfinite(t_end) && step_dt < dt - tol_t_hh
        drain_lim_hh = is_partial_final_hh ? (t + dt + tol_t_hh) : (t_next + tol_t_hh)
        deferred_partial_hh = is_partial_final_hh ? _NetAutoEvent[] : nothing
        while !isempty(event_heap) && first(event_heap).time <= drain_lim_hh
            ev = pop!(event_heap)
            if is_partial_final_hh && ev.time > t_next + tol_t_hh
                if !(ev.raw_time <= t_end + tol_t_hh)
                    push!(deferred_partial_hh::Vector{_NetAutoEvent}, ev)
                    continue
                end
            end
            if n_events >= maxevents
                push!(event_heap, ev)
                retcode = SciMLBase.ReturnCode.MaxIters
                break
            end
            j = ev.node
            h = hh.household_of[j]
            fired_rx = ev.rx_idx
            _checked_apply_net!(u, adapted.reactions[fired_rx].net)
            n_events += 1
            if save_events
                push!(ev_times::Vector{Float64}, t_next)
                push!(ev_rxs::Vector{Int}, fired_rx)
            end
            _hh_sub_inf!(h, ev.src_u, ev.infectivity, j)
            dest = ev.dest_v
            if dest != 0 && is_auto[dest]
                node_comp[j] = dest
                eid = node_eid[j]
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, dest, 1)
                node_ι[j] = ι_new
                _hh_add_inf!(h, dest, ι_new)
                if save_transmission_tree
                    exited_sub = active_tree_nid[j] > 0 && !in_inf_sub[dest]
                    exited_sub && (t_rec_time[active_tree_nid[j]] = t_next)
                    push!(step4_donor_updates, (j, h, dest, ι_new, exited_sub))
                end
                spec = auto_exits_vec[dest]
                if spec !== nothing && spec.policy !== :absorbing
                    next_hop = ev.hop_step + 1
                    τ_d, τ_raw, u_next, rx_next = _sample_discrete_hop_with_raw(noise, spec, eid, next_hop, dt, hazard_mode, dwell_rounding, t_next)
                    node_enter_time[j] = t_next
                    node_init_age[j] = 0.0
                    node_hop_step[j] = next_hop
                    node_spec_epoch[j] = cur_epoch
                    if isfinite(τ_d)
                        ev_seq += 1
                        push!(pending_auto_events, _NetAutoEvent(t_next + τ_d, ev_seq, j, dest, u_next, rx_next, next_hop, ι_new, t_next + τ_raw, t_next))
                    elseif has_param_ivs
                        push!(absorbing_occ[dest], (eid, ι_new, t_next, 0.0, next_hop, cur_epoch))
                    end
                elseif has_param_ivs && is_auto[dest]
                    node_enter_time[j] = t_next
                    node_init_age[j] = 0.0
                    node_hop_step[j] = ev.hop_step + 1
                    node_spec_epoch[j] = cur_epoch
                    push!(absorbing_occ[dest], (eid, ι_new, t_next, 0.0, ev.hop_step + 1, cur_epoch))
                end
            elseif dest == s_sp
                if save_transmission_tree
                    active_tree_nid[j] > 0 && (t_rec_time[active_tree_nid[j]] = t_next)
                    push!(step4_donor_updates, (j, h, 0, 0.0, true))
                end
                node_comp[j] = s_sp
                push!(pending_hh_reentries, (h, j))
            else
                if save_transmission_tree
                    active_tree_nid[j] > 0 && (t_rec_time[active_tree_nid[j]] = t_next)
                    push!(step4_donor_updates, (j, h, 0, 0.0, true))
                end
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
        end
        if deferred_partial_hh !== nothing
            for ev_def in deferred_partial_hh
                push!(event_heap, ev_def)
            end
        end

        # 5. Apply new infections at t_next (choosing exact donor compartment & reaction)
        for (h, i_star) in pending_inf
            if n_events >= maxevents
                retcode = SciMLBase.ReturnCode.MaxIters
                break
            end
            eid = _pack_node_visit_eid(1 + reentry_count[i_star], i_star)
            l_rate_v, l_rate_e, l_rate_inf = if cur_β_local <= 0.0
                (0.0, 0, false)
            else
                mβl, eβl = frexp(cur_β_local); mdl, edl = frexp(hh_denom[h])
                pl_v, pl_e = _lr_me_norm(mβl / mdl, eβl - edl)
                if hazard_mode === :probability
                    p_l = _lr_me_to_f64(pl_v, pl_e)
                    if p_l == 1.0
                        (Inf, 0, true)
                    elseif p_l > 0.0
                        lrv, lre = _lr_me_norm(-log1p(-p_l), 0)
                        (lrv, lre, false)
                    else
                        (pl_v, pl_e, false)
                    end
                else
                    lrv, lre = _lr_me_mul(pl_v, pl_e, step_dt, 0)
                    (lrv, lre, false)
                end
            end
            inf_rx, _, inf_dest, c_chosen = _pick_disc_hh_infection_rx(
                h, eid, n_events + 1,
                g_rate_v, g_rate_e, step_inf_glob,
                l_rate_v, l_rate_e, l_rate_inf
            )
            donor_j = save_transmission_tree ?
                _hh_sample_donor_node(h, c_chosen, n_events + 1,
                                      g_rate_v, g_rate_e, step_inf_glob,
                                      l_rate_v, l_rate_e, l_rate_inf) : 0
            _checked_apply_net!(u, adapted.reactions[inf_rx].net)
            n_events += 1
            if save_events
                push!(ev_times::Vector{Float64}, t_next)
                push!(ev_rxs::Vector{Int}, inf_rx)
            end
            if inf_dest !== nothing && is_auto[inf_dest]
                node_comp[i_star] = inf_dest
                node_eid[i_star] = eid
                d_inf = inf_dists[inf_dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid, inf_dest, 1)
                node_ι[i_star] = ι_new
                _hh_add_inf!(h, inf_dest, ι_new)
                if save_transmission_tree
                    nid = 0
                    if in_inf_sub[inf_dest]
                        nid = length(t_node_ids) + 1
                        push!(t_node_ids, nid)
                        push!(t_infector, donor_j > 0 ? active_tree_nid[donor_j] : 0)
                        push!(t_inf_time, t_next)
                        push!(t_rec_time, Inf)
                        push!(t_comp, sps[inf_dest])
                        push!(t_donor_comp, c_chosen > 0 ? sps[c_chosen] : nothing)
                        push!(t_eids, eid)
                    end
                    push!(step5_new_donors, (i_star, h, inf_dest, ι_new, nid))
                end
                spec = auto_exits_vec[inf_dest]
                if spec !== nothing && spec.policy !== :absorbing
                    τ_d, τ_raw, u_next, rx_next = _sample_discrete_hop_with_raw(noise, spec, eid, 1, dt, hazard_mode, dwell_rounding, t_next)
                    node_enter_time[i_star] = t_next
                    node_init_age[i_star] = 0.0
                    node_hop_step[i_star] = 1
                    node_spec_epoch[i_star] = cur_epoch
                    if isfinite(τ_d)
                        ev_seq += 1
                        push!(pending_auto_events, _NetAutoEvent(t_next + τ_d, ev_seq, i_star, inf_dest, u_next, rx_next, 1, ι_new, t_next + τ_raw, t_next))
                    elseif has_param_ivs
                        push!(absorbing_occ[inf_dest], (eid, ι_new, t_next, 0.0, 1, cur_epoch))
                    end
                elseif has_param_ivs
                    node_enter_time[i_star] = t_next
                    node_init_age[i_star] = 0.0
                    node_hop_step[i_star] = 1
                    node_spec_epoch[i_star] = cur_epoch
                    push!(absorbing_occ[inf_dest], (eid, ι_new, t_next, 0.0, 1, cur_epoch))
                end
            else
                node_comp[i_star] = 0
            end
        end

        # Commit deferred donor-pool & active_tree_nid updates now that Step 5 attribution is complete
        if save_transmission_tree
            for (j_u, h_u, new_c, new_ι, exited_sub) in step4_donor_updates
                _hh_donor_remove!(j_u, h_u)
                new_c > 0 && _hh_donor_add!(j_u, h_u, new_c, new_ι)
                exited_sub && (active_tree_nid[j_u] = 0)
            end
            for (i_new, h_new, d_new, ι_n, nid_n) in step5_new_donors
                nid_n > 0 && (active_tree_nid[i_new] = nid_n)
                _hh_donor_add!(i_new, h_new, d_new, ι_n)
            end
        end

        # 6. Commit SIRS re-entries at end of step (so waned individuals don't cross in same step)
        for (h, j) in pending_hh_reentries
            _hh_set_reentrant!(h, j)
        end

        if isempty(active_hhs_vec)
            I_eff_tot_v_ref[] = 0.0; I_eff_tot_e_ref[] = 0
            I_eff_tot_peak_v_ref[] = 0.0; I_eff_tot_peak_e_ref[] = 0
            fill!(I_eff_tot_by_c_v, 0.0); fill!(I_eff_tot_by_c_e, 0)
            fill!(I_eff_tot_by_c_pv, 0.0); fill!(I_eff_tot_by_c_pe, 0)
        end
        for ev_new in pending_auto_events
            push!(event_heap, ev_new)
        end
        # Drain newly scheduled zero-duration exits (e.g. Dirac(0.0)) at t_next immediately
        zero_hops_end_h = Dict{Int, Int}()
        while !isempty(event_heap) && first(event_heap).time <= t_next + tol_t_hh &&
              first(event_heap).raw_time <= t_next + tol_t_hh
            if n_events >= maxevents
                retcode = SciMLBase.ReturnCode.MaxIters
                break
            end
            ev = pop!(event_heap)
            j = ev.node
            zh = get(zero_hops_end_h, j, 0) + 1
            zh > 10_000 && error("SellkeDiscrete(Households): per-entity zero-duration exit cascade exceeded 10,000 consecutive hops at t=$t_next.")
            zero_hops_end_h[j] = zh
            h = hh.household_of[j]
            fired_rx = ev.rx_idx
            _checked_apply_net!(u, adapted.reactions[fired_rx].net)
            n_events += 1
            if save_events
                push!(ev_times::Vector{Float64}, t_next)
                push!(ev_rxs::Vector{Int}, fired_rx)
            end
            _hh_sub_inf!(h, ev.src_u, ev.infectivity, j)
            _hh_donor_remove!(j, h)
            dest = ev.dest_v
            if dest != 0 && is_auto[dest]
                node_comp[j] = dest
                eid_j = node_eid[j]
                d_inf = inf_dists[dest]
                ι_new = d_inf === nothing ? 1.0 : draw_from_dist(noise, LANE_HET_INF, d_inf, eid_j, dest, 1)
                node_ι[j] = ι_new
                _hh_add_inf!(h, dest, ι_new)
                _hh_donor_add!(j, h, dest, ι_new)
                if save_transmission_tree && active_tree_nid[j] > 0 && !in_inf_sub[dest]
                    t_rec_time[active_tree_nid[j]] = t_next
                    active_tree_nid[j] = 0
                end
                spec = auto_exits_vec[dest]
                if spec !== nothing && spec.policy !== :absorbing
                    next_hop = ev.hop_step + 1
                    τ_d, τ_raw, u_next, rx_next = _sample_discrete_hop_with_raw(noise, spec, eid_j, next_hop, dt, hazard_mode, dwell_rounding, t_next)
                    node_enter_time[j] = t_next
                    node_init_age[j] = 0.0
                    node_hop_step[j] = next_hop
                    node_spec_epoch[j] = cur_epoch
                    if isfinite(τ_d)
                        ev_seq += 1
                        push!(event_heap, _NetAutoEvent(t_next + τ_d, ev_seq, j, dest, u_next, rx_next, next_hop, ι_new, t_next + τ_raw, t_next))
                    elseif has_param_ivs
                        push!(absorbing_occ[dest], (eid_j, ι_new, t_next, 0.0, next_hop, cur_epoch))
                    end
                elseif has_param_ivs && is_auto[dest]
                    node_enter_time[j] = t_next
                    node_init_age[j] = 0.0
                    node_hop_step[j] = ev.hop_step + 1
                    node_spec_epoch[j] = cur_epoch
                    push!(absorbing_occ[dest], (eid_j, ι_new, t_next, 0.0, ev.hop_step + 1, cur_epoch))
                end
            elseif dest == s_sp
                if save_transmission_tree && active_tree_nid[j] > 0
                    t_rec_time[active_tree_nid[j]] = t_next
                    active_tree_nid[j] = 0
                end
                node_comp[j] = s_sp
                _hh_set_reentrant!(h, j)
            else
                if save_transmission_tree && active_tree_nid[j] > 0
                    t_rec_time[active_tree_nid[j]] = t_next
                    active_tree_nid[j] = 0
                end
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
                I_eff_tot_v_ref[] = 0.0; I_eff_tot_e_ref[] = 0
                I_eff_tot_peak_v_ref[] = 0.0; I_eff_tot_peak_e_ref[] = 0
                fill!(I_eff_tot_by_c_v, 0.0); fill!(I_eff_tot_by_c_e, 0)
                fill!(I_eff_tot_by_c_pv, 0.0); fill!(I_eff_tot_by_c_pe, 0)
            end
        end

        if retcode == SciMLBase.ReturnCode.MaxIters && n_events == n_events_step_start_hh
            # G16: Roll back uncommitted intermediate saveat points beyond attained_time
            resize!(ts, ts_len_before_hh)
            resize!(us, ts_len_before_hh)
            save_cursor = save_cursor_before_hh
            break
        end
        # Apply end-of-step ScheduledInterventions & ContactInterventions due in (t, t_next] BEFORE saving
        if retcode != SciMLBase.ReturnCode.MaxIters &&
           ((iv_cursor <= length(ivs) && ivs[iv_cursor].time <= t_next + tol_sv_hh) ||
            (civ_cursor <= length(civs) && civs[civ_cursor].time <= t_next + tol_sv_hh))
            _apply_hh_due_ivs!(t_next, tol_sv_hh)
            _drain_hh_due!(t_next)
        end
        t = t_next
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
        if retcode == SciMLBase.ReturnCode.MaxIters
            break
        end
    end

    if save_grid !== nothing
        if retcode != SciMLBase.ReturnCode.MaxIters
            while save_cursor <= length(save_grid)
                push!(ts, save_grid[save_cursor])
                push!(us, copy(u))
                save_cursor += 1
            end
        elseif isempty(ts) || ts[end] < t
            push!(ts, t)
            push!(us, copy(u))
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
            transmission_tree = tree_out, attained_time = t)
end

# ---------------------------------------------------------------------------
# Unified Discrete Dispatch
# ---------------------------------------------------------------------------

function _simulate_discrete(report::CompilationReport,
                            u0::Vector{Int},
                            tspan::Tuple{Float64, Float64},
                            alg::SellkeDiscrete;
                            noise::AbstractSellkeNoise,
                            saveat = nothing,
                            save_events::Bool = false,
                            save_transmission_tree::Bool = false,
                            maxevents::Int = 10_000_000,
                            initial_condition = :fresh,
                            exit_grouping::Symbol = :role)
    c = alg.contact
    _validate_structured_discrete_interventions(c, alg.interventions, alg.contact_interventions)
    if c isa WellMixed
        return _simulate_discrete_wellmixed(report, u0, tspan, alg;
                                            noise = noise, saveat = saveat,
                                            save_events = save_events,
                                            save_transmission_tree = save_transmission_tree,
                                            maxevents = maxevents,
                                            initial_condition = initial_condition,
                                            exit_grouping = exit_grouping)
    end
    # Structured discrete-time engines (NetworkContact, SpatialKernel, MultiLayer, Households)
    !isempty(_compile_driven_thresholds(report)) &&
        throw(ArgumentError("`SellkeDiscrete` with structured contact `$(typeof(c))` does not yet support generalized `[threshold = Dist]` clocks; use well-mixed `SellkeIndividual()` or `SellkeHybrid()`."))
    if c isa NetworkContact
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
        is_prob = alg.hazard_mode === :probability
        net, local_w_exp = _get_multilayer_net_scaled(c; prob_mode = is_prob)
        return _simulate_discrete_network_graph(report, u0, tspan, net, alg;
                                                noise = noise, saveat = saveat,
                                                save_events = save_events,
                                                save_transmission_tree = save_transmission_tree,
                                                maxevents = maxevents,
                                                initial_condition = initial_condition,
                                                β_global = c.β_global,
                                                normalize_κ = true,
                                                preconverted_local_hazards = is_prob,
                                                local_w_exp = local_w_exp,
                                                ml_source = c)
    elseif c isa Households
        return _simulate_discrete_households(report, u0, tspan, c, alg;
                                             noise = noise, saveat = saveat,
                                             save_events = save_events,
                                             save_transmission_tree = save_transmission_tree,
                                             maxevents = maxevents,
                                             initial_condition = initial_condition)
    else
        throw(ArgumentError("Unsupported contact structure `$(typeof(c))` for `SellkeDiscrete`."))
    end
end
